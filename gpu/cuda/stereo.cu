// 다시점 스테레오 보정(GPU). arm/src/stereo.rs 에 있던 CPU 판과 같은 식 · 같은 순서(FMA 묶기 끔, docs/gpu.md).
//
// - 지난 사진(반 · 1/4 해상도 회색)은 GPU 링 버퍼 HIST 칸에 둔다: 사진마다 올리는 건 RGB 한 장뿐.
// - 한 프레임 = CUDA 그래프 하나(처음 부를 때 잡아 두고 매번 재생): 인자 · RGB · 모델 깊이 올리기 → 커널 → 고친 깊이 내리기.
//   바뀌는 값(현재 칸, 이웃 칸 · 상대 자세, 카메라)은 고정(pinned) 인자 블록 하나로 넘긴다.
// - 면 나누기는 union-find(잠금 없는 CAS), 칸 중앙값은 공유 메모리 비토닉 정렬, 전체 · 면 중앙값은 cub 기수 정렬.
#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <cstdint>
#include <cstring>
#include <cmath>

namespace {

constexpr int NB = 4;
constexpr float ZLO = 0.45f, ZHI = 1.3f;
constexpr int STEPS = 61;
constexpr int HIST = 60;
constexpr int CELL = 16;
constexpr int SAMP = 48;
constexpr int RW = 2;
constexpr float BW = 0.03f;
constexpr float PGAP = 0.03f;
constexpr float SEG_T = 0.015f;
constexpr float SNAP = 0.025f;
constexpr double DESK_Z = -0.015;
constexpr int TPB = 256;

struct Params {
    int cur, nb;
    int slot[NB];
    float rel[NB][12];  // 이웃 카메라 좌표 = A x + b (A 행 우선 9, b 3)
    double r[9], p[3];  // 현재 카메라(세계 ← 카메라, MuJoCo 틀) 행 우선
    float kh[4], kq[4], kf[4];  // (f, fy, cx, cy): 반 · 1/4 · 원 해상도(평면용)
};

__device__ __forceinline__ float hyp(float z0, float t) {
    float a = 1.0f / (z0 * ZHI), b = 1.0f / (z0 * ZLO);
    return 1.0f / (a + (b - a) * t);
}

__device__ __forceinline__ bool bil(const float* g, int w, int h, float x, float y, float* out) {
    if (!(x >= 0.0f && y >= 0.0f && x < (float)(w - 1) && y < (float)(h - 1))) return false;
    int x0 = (int)x, y0 = (int)y;
    float tx = x - (float)x0, ty = y - (float)y0;
    int i = y0 * w + x0;
    *out = (g[i] * (1.0f - tx) + g[i + 1] * tx) * (1.0f - ty) + (g[i + w] * (1.0f - tx) + g[i + w + 1] * tx) * ty;
    return true;
}

// 광선이 책상 평면에 닿는 광축 거리(f64, CPU plane_half 와 같은 식). 안 닿으면 0
__device__ __forceinline__ float plane_at(const Params& P, const float* k, int u, int v) {
    double rx = (double)(((float)u - k[2]) / k[0]);
    double ry = (double)(-((float)v - k[3]) / k[1]);
    double dz = P.r[6] * rx + P.r[7] * ry + P.r[8] * -1.0;
    if (dz < -1e-3) {
        double t = (DESK_Z - P.p[2]) / dz;
        if (t > 0.05) return (float)t;
    }
    return 0.0f;
}

// RGB → 반 해상도 회색(2 × 2 평균)
__global__ void k_gray_half(const uint8_t* rgb, int w, int hw, int hh, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hw * hh) return;
    int x = i % hw, y = i / hw;
    float s = 0.0f;
    const int dd[4][2] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    for (int k = 0; k < 4; k++) {
        int j = ((2 * y + dd[k][0]) * w + 2 * x + dd[k][1]) * 3;
        s += 0.299f * (float)rgb[j] + 0.587f * (float)rgb[j + 1] + 0.114f * (float)rgb[j + 2];
    }
    out[i] = s * 0.25f;
}

// 2 × 2 평균으로 반 줄이기
__global__ void k_half(const float* g, int w, int hw, int hh, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hw * hh) return;
    int x = 2 * (i % hw), y = 2 * (i / hw);
    out[i] = 0.25f * (g[y * w + x] + g[y * w + x + 1] + g[(y + 1) * w + x] + g[(y + 1) * w + x + 1]);
}

// 반 해상도 모델 깊이 · 평면
__global__ void k_prep(const Params* P, const float* d, int w, int hw, int hh, float* z0h, float* pm) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hw * hh) return;
    int x = i % hw, y = i / hw;
    z0h[i] = fmaxf(d[(2 * y) * w + 2 * x], d[(2 * y + 1) * w + 2 * x + 1]);
    pm[i] = plane_at(*P, P->kh, x, y);
}
// 1/4 해상도 모델 깊이 · 평면
__global__ void k_prep_q(const Params* P, const float* z0h, int hw, int qw, int qh, float* z0q, float* pq) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= qw * qh) return;
    int x = 2 * (i % qw), y = 2 * (i / qw);
    z0q[i] = fmaxf(z0h[y * hw + x], z0h[(y + 1) * hw + x + 1]);
    pq[i] = plane_at(*P, P->kq, i % qw, i / qw);
}

struct Score {
    const float* p;  // 기준 조각(평균 뺀 25)
    float v;
    float rx, ry;
    int x, y, w, h;
    const Params* P;
    const float* ring;
    float f, fy, cx, cy;

    __device__ float operator()(float z) const {
        const int R = 2;
        const float np = 25.0f;
        float xc[3] = {rx * z, ry * z, -z};
        float sc[NB];
        int cnt = 0;
        for (int k = 0; k < P->nb; k++) {
            const float* a = P->rel[k];
            float xn[3];
            for (int i = 0; i < 3; i++) xn[i] = a[3 * i] * xc[0] + a[3 * i + 1] * xc[1] + a[3 * i + 2] * xc[2] + a[9 + i];
            if (xn[2] > -0.03f) continue;
            float un = cx + f * xn[0] / -xn[2];
            float vn = cy - fy * xn[1] / -xn[2];
            const float* gn = ring + (size_t)P->slot[k] * w * h;
            float q[25];
            bool ok = true;
            float mq = 0.0f;
            int idx = 0;
            for (int dy = -R; dy <= R && ok; dy++)
                for (int dx = -R; dx <= R; dx++) {
                    float s;
                    if (!bil(gn, w, h, un + (float)dx, vn + (float)dy, &s)) {
                        ok = false;
                        break;
                    }
                    q[idx++] = s;
                    mq += s;
                }
            if (!ok) continue;
            mq /= np;
            float sxy = 0.0f, syy = 0.0f;
            for (int i = 0; i < 25; i++) {
                float t = q[i] - mq;
                sxy += p[i] * t;
                syy += t * t;
            }
            sc[cnt++] = sxy / sqrtf(v * syy + 1e-6f);
        }
        if (cnt < 2) return -2.0f;
        // 내림차순(안정) 뒤 앞 k 개 합 — CPU 와 같은 순서
        for (int i = 1; i < cnt; i++) {
            float t = sc[i];
            int j = i - 1;
            while (j >= 0 && sc[j] < t) {
                sc[j + 1] = sc[j];
                j--;
            }
            sc[j + 1] = t;
        }
        int kk = cnt >= 3 ? cnt - 1 : cnt;
        float s = 0.0f;
        for (int i = 0; i < kk; i++) s += sc[i];
        return s / (float)kk;
    }
};

// 평면 쓸기 한 단(크기 w × h, lvl 0 = 반, 1 = 1/4): 맞는 깊이와 믿음
__global__ void k_search(const Params* P, const float* ring, int lvl, const float* z0m, const float* pm, int w, int h,
                         float var_min, float ncc_min, float gap, float* oz, uint8_t* ook) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= w * h) return;
    const float* k = lvl == 0 ? P->kh : P->kq;
    int x = i % w, y = i / w;
    oz[i] = 0.0f;
    ook[i] = 0;
    float z0 = z0m[i];
    if (!(z0 > 0.05f) || x < 3 || y < 3 || x + 3 >= w || y + 3 >= h) return;
    const float* g = ring + (size_t)P->cur * w * h;
    const int R = 2;
    const float np = 25.0f;
    float p[25];
    float m = 0.0f, v = 0.0f;
    int idx = 0;
    for (int dy = -R; dy <= R; dy++)
        for (int dx = -R; dx <= R; dx++) {
            p[idx] = g[(y + dy) * w + (x + dx)];
            m += p[idx];
            idx++;
        }
    m /= np;
    for (int j = 0; j < 25; j++) {
        p[j] -= m;
        v += p[j] * p[j];
    }
    if (v / np < var_min) return;
    Score score{p, v, (float(x) - k[2]) / k[0], -(float(y) - k[3]) / k[1], x, y, w, h, P, ring, k[0], k[1], k[2], k[3]};
    float costs[STEPS];
    for (int si = 0; si < STEPS; si++) costs[si] = score(hyp(z0, (float)si / (float)(STEPS - 1)));
    int bi = 0;
    float bc = -3.0f;
    for (int j = 0; j < STEPS; j++)
        if (costs[j] > bc) {
            bc = costs[j];
            bi = j;
        }
    if (bc < ncc_min || bi == 0 || bi == STEPS - 1) return;
    float second = -3.0f;
    for (int j = 0; j < STEPS; j++)
        if (abs(j - bi) > 3) second = fmaxf(second, costs[j]);
    if (second > bc - gap) return;
    float cm = costs[bi - 1], cp = costs[bi + 1];
    float den = cm - 2.0f * bc + cp;
    float off = den < -1e-6f ? 0.5f * (cm - cp) / den : 0.0f;
    float s = ((float)bi + fminf(fmaxf(off, -0.5f), 0.5f)) / (float)(STEPS - 1);
    float zb = hyp(z0, s);
    float pz = pm[i];
    if (pz > 0.0f) {
        if (zb > pz * 1.01f) return;
        if (fabsf(zb / pz - 1.0f) > 0.005f && score(pz) >= bc - PGAP) {
            oz[i] = pz;
            ook[i] = 1;
            return;
        }
    }
    oz[i] = zb;
    ook[i] = 1;
}

// 못 잰 반 해상도 화소는 1/4 해상도 답을 넘겨받고(같은 면일 때), 믿을 화소의 비(스테레오 / 모델)를 모은다
__global__ void k_merge(const float* z0h, const float* z0q, const float* rqz, const uint8_t* rqok, int hw, int hh, int qw, int qh,
                        float* rz, uint8_t* rok, float* keys, int* n_ok) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hw * hh) return;
    int x = i % hw, y = i / hw;
    if (!rok[i] && x / 2 < qw && y / 2 < qh) {
        int j = (y / 2) * qw + x / 2;
        if (rqok[j] && z0h[i] > 0.0f && fabsf(z0q[j] / z0h[i] - 1.0f) < 0.03f) {
            rz[i] = rqz[j] * z0h[i] / z0q[j];
            rok[i] = 1;
        }
    }
    if (rok[i]) {
        keys[i] = rz[i] / z0h[i];
        atomicAdd(n_ok, 1);
    } else {
        keys[i] = INFINITY;
    }
}

// 칸마다(16 × 16 = 블록 하나): 믿을 화소 비의 중앙값(8 개 이상), 표본(모델 깊이, 비) 최대 SAMP 개(행 우선 순서에서 고른 간격)
__global__ void k_cells(const float* z0h, const float* rz, const uint8_t* rok, int hw, int hh, int gw, float* sc, float* samp_z, float* samp_r,
                        int* samp_n) {
    __shared__ float sv[256];
    __shared__ float sz[256];
    __shared__ int pos[256];
    int cell = blockIdx.x, t = threadIdx.x;
    int cx = cell % gw, cy = cell / gw;
    int x = cx * CELL + t % CELL, y = cy * CELL + t / CELL;
    bool in = x < hw && y < hh;
    int i = y * hw + x;
    bool ok = in && rok[i];
    float r = ok ? rz[i] / z0h[i] : INFINITY;
    // 순서 있는 압축(행 우선 = CPU 가 넣는 순서)
    pos[t] = ok ? 1 : 0;
    __syncthreads();
    for (int o = 1; o < 256; o <<= 1) {
        int a = t >= o ? pos[t - o] : 0;
        __syncthreads();
        pos[t] += a;
        __syncthreads();
    }
    int n = pos[255];
    if (ok) {
        sv[pos[t] - 1] = r;
        sz[pos[t] - 1] = z0h[i];
    }
    __syncthreads();
    // 표본: 많으면 c[(k as f32 * step) as usize]
    if (t < SAMP) {
        float* oz = samp_z + (size_t)cell * SAMP;
        float* orr = samp_r + (size_t)cell * SAMP;
        if (n > SAMP) {
            float step = (float)n / (float)SAMP;
            int j = (int)((float)t * step);
            oz[t] = sz[j];
            orr[t] = sv[j];
        } else if (t < n) {
            oz[t] = sz[t];
            orr[t] = sv[t];
        }
    }
    if (t == 0) samp_n[cell] = n < SAMP ? n : SAMP;
    __syncthreads();
    // 중앙값: 비토닉 정렬(빈 자리 +inf)
    if (t >= n) sv[t] = INFINITY;
    __syncthreads();
    for (int k = 2; k <= 256; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            int ixj = t ^ j;
            if (ixj > t) {
                bool up = (t & k) == 0;
                float a = sv[t], b = sv[ixj];
                if ((a > b) == up) {
                    sv[t] = b;
                    sv[ixj] = a;
                }
            }
            __syncthreads();
        }
    if (t == 0) sc[cell] = n >= 8 ? sv[n / 2] : NAN;
}

// 빈 칸 채우기(이웃 평균 반복, 끝까지 비면 전체 중앙값) — 블록 하나
__global__ void k_fill_cells(float* sc, int gw, int gh, const float* sorted_all, const int* n_ok) {
    __shared__ float prev[1024];
    __shared__ int any;
    int t = threadIdx.x, n = gw * gh;
    for (int it = 0; it < (gw > gh ? gw : gh); it++) {
        if (t < n) prev[t] = sc[t];
        if (t == 0) any = 0;
        __syncthreads();
        if (t < n && isnan(prev[t])) {
            int gx = t % gw, gy = t / gw;
            float s = 0.0f, c = 0.0f;
            const int dd[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
            for (int k = 0; k < 4; k++) {
                int yy = gy + dd[k][0], xx = gx + dd[k][1];
                if (yy >= 0 && xx >= 0 && yy < gh && xx < gw) {
                    float v = prev[yy * gw + xx];
                    if (!isnan(v)) {
                        s += v;
                        c += 1.0f;
                    }
                }
            }
            if (c > 0.0f)
                sc[t] = s / c;
            else
                any = 1;
        }
        __syncthreads();
        if (!any) break;
        __syncthreads();
    }
    if (t < n && isnan(sc[t])) sc[t] = sorted_all[*n_ok / 2];
}

// ---- 면 나누기(union-find) ----
__device__ int find_root(int* parent, int i) {
    int p = parent[i];
    while (p != i) {
        int gp = parent[p];
        if (gp != p) parent[i] = gp;  // 경로 반 줄이기
        i = p;
        p = parent[i];
    }
    return i;
}
__global__ void k_uf_init(const float* z0h, int n, int* parent) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) parent[i] = z0h[i] > 0.0f ? i : -1;
}
__device__ void uf_union(int* parent, int a, int b) {
    while (true) {
        a = find_root(parent, a);
        b = find_root(parent, b);
        if (a == b) return;
        if (a > b) {
            int t = a;
            a = b;
            b = t;
        }
        // 큰 뿌리를 작은 뿌리 밑으로
        if (atomicCAS(&parent[b], b, a) == b) return;
    }
}
__global__ void k_uf_hook(const float* z0h, int hw, int hh, int* parent) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hw * hh) return;
    float zi = z0h[i];
    if (!(zi > 0.0f)) return;
    int x = i % hw, y = i / hw;
    // 오른쪽 · 아래 이웃(양쪽 어느 쪽에서 봐도 같은 면이면 잇는다)
    const int nbx[2] = {1, 0}, nby[2] = {0, 1};
    for (int k = 0; k < 2; k++) {
        int xx = x + nbx[k], yy = y + nby[k];
        if (xx >= hw || yy >= hh) continue;
        int j = yy * hw + xx;
        float zj = z0h[j];
        if (zj > 0.0f && (fabsf(zj - zi) < SEG_T * zi || fabsf(zi - zj) < SEG_T * zj)) uf_union(parent, i, j);
    }
}
__global__ void k_uf_flat(int n, int* parent) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && parent[i] >= 0) parent[i] = find_root(parent, i);
}

// 면별 정렬 열쇠(면 << 32 | 비 비트), 표본 수 · 모델 깊이 범위
__global__ void k_seg_keys(const int* parent, const float* z0h, const float* rz, const uint8_t* rok, int n, unsigned long long* key, int* seg_n,
                           int* seg_lo, int* seg_hi) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int l = parent[i];
    if (l < 0 || !rok[i]) {
        key[i] = ~0ull;
        return;
    }
    float r = rz[i] / z0h[i];
    key[i] = ((unsigned long long)l << 32) | __float_as_uint(r);
    atomicAdd(&seg_n[l], 1);
    atomicMin(&seg_lo[l], __float_as_int(z0h[i]));
    atomicMax(&seg_hi[l], __float_as_int(z0h[i]));
}
__global__ void k_seg_start(const unsigned long long* key, int n, int* seg_start) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || key[i] == ~0ull) return;
    int l = (int)(key[i] >> 32);
    if (i == 0 || (int)(key[i - 1] >> 32) != l) seg_start[l] = i;
}
// 면마다 시작 값: a = 비 중앙값, b = 0. 상태: 0 = 맞춤 중, 1 = 멈춤(값 유지), -1 = 없음
__global__ void k_seg_init(const unsigned long long* key, const int* seg_n, const int* seg_start, int n, float* a, float* b, int* state) {
    int l = blockIdx.x * blockDim.x + threadIdx.x;
    if (l >= n) return;
    if (seg_n[l] < 40) {
        state[l] = -1;
        return;
    }
    a[l] = __uint_as_float((unsigned)(key[seg_start[l] + seg_n[l] / 2] & 0xffffffffu));
    b[l] = 0.0f;
    state[l] = 0;
}
__global__ void k_seg_acc(const int* parent, const float* z0h, const float* rz, const uint8_t* rok, int n, const float* a, const float* b,
                          const int* state, double* acc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !rok[i]) return;
    int l = parent[i];
    if (l < 0 || state[l] != 0) return;
    float x = z0h[i], y = rz[i];
    if (fabsf((a[l] * x + b[l]) - y) < 0.02f * y) {
        double X = x, Y = y;
        double* s = acc + (size_t)l * 5;
        atomicAdd(s + 0, X);
        atomicAdd(s + 1, Y);
        atomicAdd(s + 2, X * X);
        atomicAdd(s + 3, X * Y);
        atomicAdd(s + 4, 1.0);
    }
}
__global__ void k_seg_solve(int n, const int* seg_lo, const int* seg_hi, const double* acc, float* a, float* b, int* state, int last) {
    int l = blockIdx.x * blockDim.x + threadIdx.x;
    if (l >= n || state[l] < 0) return;
    if (state[l] == 0) {
        const double* s = acc + (size_t)l * 5;
        double sx = s[0], sy = s[1], sxx = s[2], sxy = s[3], c = s[4];
        if (c < 20.0) {
            state[l] = -1;
            return;
        }
        float lo = __int_as_float(seg_lo[l]), hi = __int_as_float(seg_hi[l]);
        bool wide = hi - lo > 0.15f * lo;
        if (wide) {
            double den = c * sxx - sx * sx;
            if (fabs(den) < 1e-12) {
                state[l] = 1;
            } else {
                a[l] = (float)((c * sxy - sx * sy) / den);
                b[l] = (float)((sy - (double)a[l] * sx) / c);
            }
        } else {
            a[l] = (float)(sxy / sxx);
            b[l] = 0.0f;
        }
    }
    if (last && !(a[l] > 0.5f && a[l] < 2.0f)) state[l] = -1;
}

// 반 해상도 배율: 둘레 5 × 5 칸 표본 가운데 모델 깊이가 비슷한 것만 가중 평균
__global__ void k_rh(const float* z0h, int hw, int hh, int gw, int gh, const float* samp_z, const float* samp_r, const int* samp_n, float* rh) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hw * hh) return;
    int x = i % hw, y = i / hw;
    float z = z0h[i];
    int cx0 = x / CELL, cy0 = y / CELL;
    float sw = 0.0f, sv = 0.0f;
    for (int gy = cy0 > RW ? cy0 - RW : 0; gy < (cy0 + RW + 1 < gh ? cy0 + RW + 1 : gh); gy++)
        for (int gx = cx0 > RW ? cx0 - RW : 0; gx < (cx0 + RW + 1 < gw ? cx0 + RW + 1 : gw); gx++) {
            int c = gy * gw + gx;
            for (int k = 0; k < samp_n[c]; k++) {
                float t = (samp_z[c * SAMP + k] - z) / (BW * z);
                float wt = expf(-t * t);
                sw += wt;
                sv += wt * samp_r[c * SAMP + k];
            }
        }
    rh[i] = sw > 2.0f ? sv / sw : NAN;
}

// 원 해상도: 잰 화소는 그 값, 나머지는 배율 · 면 맞춤 · 칸 배율, 그 뒤 책상 평면 조건
__global__ void k_final(const Params* P, float* d, int w, int h, int hw, int hh, int gw, int gh, const float* rz, const uint8_t* rok, const float* rh,
                        const int* parent, const float* sa, const float* sb, const int* state, const float* sc, const int* n_ok) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= w * h || *n_ok < 200) return;
    int u = i % w, v = i / w;
    float dm = d[i];
    if (dm <= 0.0f) return;
    float di = dm;
    int hi = min(v / 2, hh - 1) * hw + min(u / 2, hw - 1);
    bool meas = false;
    if (rok[hi]) {
        di = rz[hi];
        meas = true;
    } else if (!isnan(rh[hi])) {
        di *= rh[hi];
    } else if (parent[hi] >= 0 && state[parent[hi]] >= 0) {
        int l = parent[hi];
        di = sa[l] * di + sb[l];
    } else {
        float fx = fminf(fmaxf(((float)u * 0.5f) / (float)CELL - 0.5f, 0.0f), (float)(gw - 1));
        float fyy = fminf(fmaxf(((float)v * 0.5f) / (float)CELL - 0.5f, 0.0f), (float)(gh - 1));
        int x0 = (int)fx, y0 = (int)fyy;
        int x1 = min(x0 + 1, gw - 1), y1 = min(y0 + 1, gh - 1);
        float tx = fx - (float)x0, ty = fyy - (float)y0;
        float s = (sc[y0 * gw + x0] * (1.0f - tx) + sc[y0 * gw + x1] * tx) * (1.0f - ty) + (sc[y1 * gw + x0] * (1.0f - tx) + sc[y1 * gw + x1] * tx) * ty;
        di *= s;
    }
    float pz = plane_at(*P, P->kf, u, v);
    if (pz > 0.0f && di > 0.0f) {
        if (di > pz * 1.01f || (!meas && (fabsf(di / pz - 1.0f) < SNAP || fabsf(dm / pz - 1.0f) < SNAP))) di = pz;
    }
    d[i] = di;
}

inline unsigned nblk(int n) { return (unsigned)((n + TPB - 1) / TPB); }

}  // namespace

struct PamStereo {
    int w, h, hw, hh, qw, qh, gw, gh, nh;
    cudaStream_t st;
    cudaGraphExec_t g_refine = nullptr, g_observe = nullptr;
    Params* hp;
    uint8_t* h_rgb;
    float* h_d;
    Params* dp;
    uint8_t* rgb;
    float* d;
    float *ring, *ringq;
    float *z0h, *pm, *z0q, *pq;
    float *rz, *rqz;
    uint8_t *rok, *rqok;
    float *keys, *keys_s;
    int* n_ok;
    float *sc, *samp_z, *samp_r;
    int* samp_n;
    int* parent;
    unsigned long long *skey, *skey_s;
    int *seg_n, *seg_start, *seg_lo, *seg_hi, *seg_state;
    float *seg_a, *seg_b;
    double* seg_acc;
    float* rh;
    void* tmp;
    size_t tmp_n;
};

static void enqueue_observe(PamStereo* c) {
    cudaMemcpyAsync(c->dp, c->hp, sizeof(Params), cudaMemcpyHostToDevice, c->st);
    cudaMemcpyAsync(c->rgb, c->h_rgb, (size_t)c->w * c->h * 3, cudaMemcpyHostToDevice, c->st);
    // 현재 칸 위치는 인자 블록에 있으니 링 전체 포인터 + 칸 번호를 커널이 읽게 하면 그래프가 칸마다 같다
    // → 회색은 작업 칸(HIST 번째)에 쓰고, 끝에 링 칸으로 옮긴다
    float* gw = c->ring + (size_t)HIST * c->nh;
    float* gq = c->ringq + (size_t)HIST * c->qw * c->qh;
    k_gray_half<<<nblk(c->nh), TPB, 0, c->st>>>(c->rgb, c->w, c->hw, c->hh, gw);
    k_half<<<nblk(c->qw * c->qh), TPB, 0, c->st>>>(gw, c->hw, c->qw, c->qh, gq);
}

extern "C" {

PamStereo* pam_stereo_create(int w, int h) {
    PamStereo* c = new PamStereo();
    c->w = w;
    c->h = h;
    c->hw = w / 2;
    c->hh = h / 2;
    c->qw = c->hw / 2;
    c->qh = c->hh / 2;
    c->gw = (c->hw + CELL - 1) / CELL;
    c->gh = (c->hh + CELL - 1) / CELL;
    c->nh = c->hw * c->hh;
    int nh = c->nh, nq = c->qw * c->qh, nc = c->gw * c->gh;
    if (nc > 1024 || cudaStreamCreateWithFlags(&c->st, cudaStreamNonBlocking) != cudaSuccess) {
        delete c;
        return nullptr;
    }
    cudaHostAlloc(&c->hp, sizeof(Params), cudaHostAllocDefault);
    cudaHostAlloc(&c->h_rgb, (size_t)w * h * 3, cudaHostAllocDefault);
    cudaHostAlloc(&c->h_d, (size_t)w * h * 4, cudaHostAllocDefault);
    memset(c->hp, 0, sizeof(Params));
    cudaMalloc(&c->dp, sizeof(Params));
    cudaMalloc(&c->rgb, (size_t)w * h * 3);
    cudaMalloc(&c->d, (size_t)w * h * 4);
    // 링: HIST 칸 + 작업 칸 하나
    cudaMalloc(&c->ring, (size_t)(HIST + 1) * nh * 4);
    cudaMalloc(&c->ringq, (size_t)(HIST + 1) * nq * 4);
    cudaMalloc(&c->z0h, nh * 4);
    cudaMalloc(&c->pm, nh * 4);
    cudaMalloc(&c->z0q, nq * 4);
    cudaMalloc(&c->pq, nq * 4);
    cudaMalloc(&c->rz, nh * 4);
    cudaMalloc(&c->rqz, nq * 4);
    cudaMalloc(&c->rok, nh);
    cudaMalloc(&c->rqok, nq);
    cudaMalloc(&c->keys, nh * 4);
    cudaMalloc(&c->keys_s, nh * 4);
    cudaMalloc(&c->n_ok, 4);
    cudaMalloc(&c->sc, nc * 4);
    cudaMalloc(&c->samp_z, (size_t)nc * SAMP * 4);
    cudaMalloc(&c->samp_r, (size_t)nc * SAMP * 4);
    cudaMalloc(&c->samp_n, nc * 4);
    cudaMalloc(&c->parent, nh * 4);
    cudaMalloc(&c->skey, nh * 8);
    cudaMalloc(&c->skey_s, nh * 8);
    cudaMalloc(&c->seg_n, nh * 4);
    cudaMalloc(&c->seg_start, nh * 4);
    cudaMalloc(&c->seg_lo, nh * 4);
    cudaMalloc(&c->seg_hi, nh * 4);
    cudaMalloc(&c->seg_state, nh * 4);
    cudaMalloc(&c->seg_a, nh * 4);
    cudaMalloc(&c->seg_b, nh * 4);
    cudaMalloc(&c->seg_acc, (size_t)nh * 5 * 8);
    cudaMalloc(&c->rh, nh * 4);
    size_t t1 = 0, t2 = 0;
    cub::DeviceRadixSort::SortKeys(nullptr, t1, c->keys, c->keys_s, nh, 0, 32, c->st);
    cub::DeviceRadixSort::SortKeys(nullptr, t2, c->skey, c->skey_s, nh, 0, 64, c->st);
    c->tmp_n = t1 > t2 ? t1 : t2;
    cudaMalloc(&c->tmp, c->tmp_n);
    cudaMemsetAsync(c->ring, 0, (size_t)(HIST + 1) * nh * 4, c->st);
    cudaMemsetAsync(c->ringq, 0, (size_t)(HIST + 1) * nq * 4, c->st);
    if (cudaStreamSynchronize(c->st) != cudaSuccess) return nullptr;
    // 그래프 1: 기록만(회색 → 작업 칸)
    cudaGraph_t g;
    cudaStreamBeginCapture(c->st, cudaStreamCaptureModeThreadLocal);
    enqueue_observe(c);
    cudaStreamEndCapture(c->st, &g);
    cudaGraphInstantiate(&c->g_observe, g, 0);
    cudaGraphDestroy(g);
    // 그래프 2: 보정 한 프레임
    cudaStreamBeginCapture(c->st, cudaStreamCaptureModeThreadLocal);
    enqueue_observe(c);
    cudaMemcpyAsync(c->d, c->h_d, (size_t)w * h * 4, cudaMemcpyHostToDevice, c->st);
    // 현재 사진(작업 칸)을 링의 cur 칸으로 보는 대신, 커널은 cur = HIST(작업 칸)를 쓴다: Params.cur 는 호스트가 HIST 로 둔다
    k_prep<<<nblk(nh), TPB, 0, c->st>>>(c->dp, c->d, w, c->hw, c->hh, c->z0h, c->pm);
    k_prep_q<<<nblk(nq), TPB, 0, c->st>>>(c->dp, c->z0h, c->hw, c->qw, c->qh, c->z0q, c->pq);
    k_search<<<nblk(nh), TPB, 0, c->st>>>(c->dp, c->ring, 0, c->z0h, c->pm, c->hw, c->hh, 2.0f, 0.85f, 0.05f, c->rz, c->rok);
    k_search<<<nblk(nq), TPB, 0, c->st>>>(c->dp, c->ringq, 1, c->z0q, c->pq, c->qw, c->qh, 0.5f, 0.85f, 0.05f, c->rqz, c->rqok);
    cudaMemsetAsync(c->n_ok, 0, 4, c->st);
    k_merge<<<nblk(nh), TPB, 0, c->st>>>(c->z0h, c->z0q, c->rqz, c->rqok, c->hw, c->hh, c->qw, c->qh, c->rz, c->rok, c->keys, c->n_ok);
    cub::DeviceRadixSort::SortKeys(c->tmp, c->tmp_n, c->keys, c->keys_s, nh, 0, 32, c->st);
    k_cells<<<nc, 256, 0, c->st>>>(c->z0h, c->rz, c->rok, c->hw, c->hh, c->gw, c->sc, c->samp_z, c->samp_r, c->samp_n);
    k_fill_cells<<<1, 1024, 0, c->st>>>(c->sc, c->gw, c->gh, c->keys_s, c->n_ok);
    // 면 나누기 · 면 맞춤
    k_uf_init<<<nblk(nh), TPB, 0, c->st>>>(c->z0h, nh, c->parent);
    k_uf_hook<<<nblk(nh), TPB, 0, c->st>>>(c->z0h, c->hw, c->hh, c->parent);
    k_uf_flat<<<nblk(nh), TPB, 0, c->st>>>(nh, c->parent);
    cudaMemsetAsync(c->seg_n, 0, nh * 4, c->st);
    cudaMemsetAsync(c->seg_lo, 0x7f, nh * 4, c->st);
    cudaMemsetAsync(c->seg_hi, 0, nh * 4, c->st);
    k_seg_keys<<<nblk(nh), TPB, 0, c->st>>>(c->parent, c->z0h, c->rz, c->rok, nh, c->skey, c->seg_n, c->seg_lo, c->seg_hi);
    cub::DeviceRadixSort::SortKeys(c->tmp, c->tmp_n, c->skey, c->skey_s, nh, 0, 64, c->st);
    k_seg_start<<<nblk(nh), TPB, 0, c->st>>>(c->skey_s, nh, c->seg_start);
    k_seg_init<<<nblk(nh), TPB, 0, c->st>>>(c->skey_s, c->seg_n, c->seg_start, nh, c->seg_a, c->seg_b, c->seg_state);
    for (int it = 0; it < 3; it++) {
        cudaMemsetAsync(c->seg_acc, 0, (size_t)nh * 5 * 8, c->st);
        k_seg_acc<<<nblk(nh), TPB, 0, c->st>>>(c->parent, c->z0h, c->rz, c->rok, nh, c->seg_a, c->seg_b, c->seg_state, c->seg_acc);
        k_seg_solve<<<nblk(nh), TPB, 0, c->st>>>(nh, c->seg_lo, c->seg_hi, c->seg_acc, c->seg_a, c->seg_b, c->seg_state, it == 2);
    }
    k_rh<<<nblk(nh), TPB, 0, c->st>>>(c->z0h, c->hw, c->hh, c->gw, c->gh, c->samp_z, c->samp_r, c->samp_n, c->rh);
    k_final<<<nblk(w * h), TPB, 0, c->st>>>(c->dp, c->d, w, h, c->hw, c->hh, c->gw, c->gh, c->rz, c->rok, c->rh, c->parent, c->seg_a, c->seg_b,
                                           c->seg_state, c->sc, c->n_ok);
    cudaMemcpyAsync(c->h_d, c->d, (size_t)w * h * 4, cudaMemcpyDeviceToHost, c->st);
    cudaStreamEndCapture(c->st, &g);
    if (cudaGraphInstantiate(&c->g_refine, g, 0) != cudaSuccess) return nullptr;
    cudaGraphDestroy(g);
    return c;
}

// 고정 호스트 버퍼: 호출 전 여기에 RGB(w × h × 3) · 모델 깊이(m, w × h)를 쓰고, refine 뒤 깊이를 읽는다
uint8_t* pam_stereo_rgb(PamStereo* c) { return c->h_rgb; }
float* pam_stereo_depth(PamStereo* c) { return c->h_d; }

// 작업 칸 → 링 slot 칸(기록)
static int keep(PamStereo* c, int slot) {
    cudaMemcpyAsync(c->ring + (size_t)slot * c->nh, c->ring + (size_t)HIST * c->nh, (size_t)c->nh * 4, cudaMemcpyDeviceToDevice, c->st);
    cudaMemcpyAsync(c->ringq + (size_t)slot * c->qw * c->qh, c->ringq + (size_t)HIST * c->qw * c->qh, (size_t)c->qw * c->qh * 4, cudaMemcpyDeviceToDevice,
                    c->st);
    return cudaStreamSynchronize(c->st) == cudaSuccess ? 0 : -1;
}

// 사진 하나를 링 slot 칸에 기록(깊이 없이)
int pam_stereo_observe(PamStereo* c, int slot) {
    if (cudaGraphLaunch(c->g_observe, c->st) != cudaSuccess) return -1;
    return keep(c, slot);
}

// 보정: nb 개 이웃(링 칸 · 상대 자세 A|b 12 개씩), 카메라 r(9) p(3) f64, 내부 값 kh · kq · kf(4 개씩). 그 뒤 사진을 slot 칸에 기록
int pam_stereo_refine(PamStereo* c, int slot, int nb, const int* slots, const float* rel, const double* r, const double* p, const float* kh,
                      const float* kq, const float* kf) {
    Params* P = c->hp;
    P->cur = HIST;
    P->nb = nb > NB ? NB : nb;
    for (int k = 0; k < P->nb; k++) {
        P->slot[k] = slots[k];
        memcpy(P->rel[k], rel + 12 * k, 48);
    }
    memcpy(P->r, r, 72);
    memcpy(P->p, p, 24);
    memcpy(P->kh, kh, 16);
    memcpy(P->kq, kq, 16);
    memcpy(P->kf, kf, 16);
    if (cudaGraphLaunch(c->g_refine, c->st) != cudaSuccess) return -1;
    return keep(c, slot);
}

const char* pam_stereo_error() { return cudaGetErrorString(cudaGetLastError()); }

void pam_stereo_destroy(PamStereo* c) {
    if (!c) return;
    cudaStreamSynchronize(c->st);
    cudaGraphExecDestroy(c->g_refine);
    cudaGraphExecDestroy(c->g_observe);
    cudaFreeHost(c->hp);
    cudaFreeHost(c->h_rgb);
    cudaFreeHost(c->h_d);
    void* ds[] = {c->dp, c->rgb, c->d, c->ring, c->ringq, c->z0h, c->pm, c->z0q, c->pq, c->rz, c->rqz, c->rok, c->rqok, c->keys, c->keys_s, c->n_ok,
                  c->sc, c->samp_z, c->samp_r, c->samp_n, c->parent, c->skey, c->skey_s, c->seg_n, c->seg_start, c->seg_lo, c->seg_hi, c->seg_state,
                  c->seg_a, c->seg_b, c->seg_acc, c->rh, c->tmp};
    for (void* x : ds) cudaFree(x);
    cudaStreamDestroy(c->st);
    delete c;
}

}  // extern "C"
