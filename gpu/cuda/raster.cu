// 시뮬 손목 카메라 렌더러(GPU): 책상 · 질감 메쉬 물체 · 팔 메쉬를 그려 RGB 와 정답 깊이(mm)를 낸다.
//
// - 삼각형 · 텍스처는 장면을 올릴 때 한 번 GPU 로(텍스처는 풀리는 대로 칸마다 따로). 프레임마다 바뀌는 건 카메라와 팔 메쉬 자세뿐(고정 인자 블록 하나).
// - 가시성 버퍼: 화소마다 64 비트 열쇠 (깊이 f32 비트 << 32 | 삼각형 번호)를 atomicMin. 같은 깊이면 먼저 그린 삼각형이 이긴다.
//   그 뒤 화소마다 이긴 삼각형으로 색을 한 번만 계산한다.
// - 작은 삼각형은 설정 스레드가 바로 그리고, 큰 삼각형(책상 등)은 블록 하나가 화소를 나눠 그린다.
// - 좌표 · 무게 계산은 f64(CPU 판과 같은 식), 색은 f32.
// - 한 장 = CUDA 그래프 하나. 호스트 칸 둘을 번갈아 써 다음 장을 GPU 에 올려 두고 앞 장을 CPU 가 처리한다.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

constexpr int MAXS = 64;  // 팔 메쉬 자세 칸
constexpr int MAXO = 64;  // 물체 움직임 칸(물체마다 하나, 텍스처 번호와 같다)
constexpr double NEAR = 0.01;
constexpr int SMALL = 64;  // 경계 상자 화소 수가 이 이하면 설정 스레드가 바로 그린다
constexpr int TILE = 32;   // 큰 삼각형은 32 × 32 타일로 나눠 타일마다 블록 하나
constexpr int BIG_BLOCKS = 2048;
constexpr int CAP = 1 << 20;  // 타일 작업 칸

struct Tri {
    double v[3][3];  // 세계(물체 · 책상) 또는 메쉬 틀(팔)
    float uv[3][2];
    int mat;  // 0 = 책상, 1 + t = 텍스처 t, -1 - s = 팔 자세 칸 s(단색)
    int pad;
};

struct Tex {
    const uint8_t* p;  // 텍스처마다 따로 올린 RGB8
    int w, h;
};

struct Params {
    double r[9], p[3];  // 카메라(세계 ← 카메라, MuJoCo 틀) 행 우선
    double f, fy, cx, cy;
    double pose[MAXS][12];  // 팔 메쉬: R(9) · p(3)
    float col[MAXS][3];
    double opose[MAXO][12];  // 움직인 물체: 놓인 자리 → 지금 자리 변환 R(9) · p(3)
    int omov[MAXO];          // 1 = 움직임(변환을 씀), 0 = 놓인 자리 그대로
};

// 자른 뒤 삼각형 하나(삼각형마다 두 칸)
struct Rec {
    double s[3][3];  // 화소 x, y, 1/앞 거리
    double area;
    double a[3][2];  // 책상: 세계 x, y / 텍스처: uv
    int mat;         // -100 = 비었음
    float shade;
};

__device__ __forceinline__ void tri_world(const Params& P, const Tri& t, double w[3][3]) {
    if (t.mat >= 1 && t.mat <= MAXO && P.omov[t.mat - 1]) {
        const double* q = P.opose[t.mat - 1];
        for (int i = 0; i < 3; ++i)
            for (int k = 0; k < 3; ++k) w[i][k] = q[9 + k] + (q[3 * k] * t.v[i][0] + q[3 * k + 1] * t.v[i][1] + q[3 * k + 2] * t.v[i][2]);
    } else if (t.mat >= 0) {
        for (int i = 0; i < 3; ++i)
            for (int k = 0; k < 3; ++k) w[i][k] = t.v[i][k];
    } else {
        const double* q = P.pose[-1 - t.mat];
        for (int i = 0; i < 3; ++i)
            for (int k = 0; k < 3; ++k) w[i][k] = q[9 + k] + (q[3 * k] * t.v[i][0] + q[3 * k + 1] * t.v[i][1] + q[3 * k + 2] * t.v[i][2]);
    }
}

__device__ void raster_px(const double (*s)[3], double area, int x, int y, unsigned long long id, int W, unsigned long long* key) {
    const double px = x + 0.5, py = y + 0.5;
    const double e0 = (s[2][0] - s[1][0]) * (py - s[1][1]) - (s[2][1] - s[1][1]) * (px - s[1][0]);
    const double e1 = (s[0][0] - s[2][0]) * (py - s[2][1]) - (s[0][1] - s[2][1]) * (px - s[2][0]);
    const double e2 = (s[1][0] - s[0][0]) * (py - s[0][1]) - (s[1][1] - s[0][1]) * (px - s[0][0]);
    // 밖은 넓이와 부호만 비교해 나눗셈 없이 버린다(화면 좌표라 몫이 0 으로 줄어들 일이 없어 아래 판정과 같다)
    if (area > 0.0 && area < 1e300) {
        if (e0 < 0.0 || e1 < 0.0 || e2 < 0.0) return;
    } else if (area < 0.0 && area > -1e300) {
        if (e0 > 0.0 || e1 > 0.0 || e2 > 0.0) return;
    }
    const double w0 = e0 / area, w1 = e1 / area, w2 = e2 / area;
    if (w0 < 0.0 || w1 < 0.0 || w2 < 0.0) return;
    const double iz = w0 * s[0][2] + w1 * s[1][2] + w2 * s[2][2];
    // 이미 확실히 더 가까운 점이 있으면 1/iz 나눗셈 없이 끝(여유 1e-6 이라 float 로 반올림해도 진다). 깊이 열쇠는 줄기만 해서 낡은 값도 안전
    const float zk = __uint_as_float(unsigned(key[y * W + x] >> 32));
    if (iz > 0.0 && zk > 0.f && zk < 1e30f && iz * double(zk) < 0.999999) return;
    const float z = float(1.0 / iz);
    const unsigned long long k = (static_cast<unsigned long long>(__float_as_uint(z)) << 32) | id;
    atomicMin(&key[y * W + x], k);
}

// f32 밖 거르기: 원점 화소 (ox, oy) 에서 f64 로 잰 변 함수를 dx, dy(0…63)만큼 f32 로 옮겨 본다.
// 허용 오차 tol 은 f32 · f64 반올림 합(수 ε × 크기)보다 훨씬 커서, e < −tol 이면 raster_px 의 f64 e 도 넓이와 반대 부호(밖)
struct EdgeF {
    float e, A, B, tol;
};

__device__ void edge_f(const Rec& r, int j, int ox, int oy, EdgeF& f) {
    const double sg = (r.area > 0.0 && r.area < 1e300) ? 1.0 : (r.area < 0.0 && r.area > -1e300) ? -1.0 : 0.0;
    const int a = (j + 1) % 3, b = (j + 2) % 3;
    const double A = r.s[b][0] - r.s[a][0], B = r.s[b][1] - r.s[a][1];
    const double u = A * (oy + 0.5 - r.s[a][1]), v = B * (ox + 0.5 - r.s[a][0]);
    const double tol = 1e-5 * (fabs(u - v) + fabs(u) + fabs(v) + 64.0 * (fabs(A) + fabs(B)));
    // 넓이가 이상하거나 f32 로 못 담으면 거르지 않는다(tol = 무한)
    const bool ok = sg != 0.0 && tol < 1e30;
    f.e = ok ? float(sg * (u - v)) : 0.f;
    f.A = ok ? float(sg * A) : 0.f;
    f.B = ok ? float(sg * B) : 0.f;
    f.tol = ok ? float(tol) : __int_as_float(0x7f800000);
}

__device__ __forceinline__ bool out_f(const EdgeF* f, int dx, int dy) {
    for (int j = 0; j < 3; ++j)
        if (f[j].e + f[j].A * float(dy) - f[j].B * float(dx) < -f[j].tol) return true;
    return false;
}

__device__ __forceinline__ void bbox(const Rec& r, int W, int H, int& x0, int& x1, int& y0, int& y1) {
    const double mnx = fmin(fmin(r.s[0][0], r.s[1][0]), r.s[2][0]), mxx = fmax(fmax(r.s[0][0], r.s[1][0]), r.s[2][0]);
    const double mny = fmin(fmin(r.s[0][1], r.s[1][1]), r.s[2][1]), mxy = fmax(fmax(r.s[0][1], r.s[1][1]), r.s[2][1]);
    x0 = int(fmax(floor(mnx), 0.0)), x1 = int(fmin(ceil(mxx), double(W)));
    y0 = int(fmax(floor(mny), 0.0)), y1 = int(fmin(ceil(mxy), double(H)));
}

// 작은 삼각형 하나(워프가 함께 그릴 칸): 화면 좌표 · 넓이 · f32 거르기 · 경계 상자
struct Small {
    double s[3][3];
    double area;
    EdgeF ef[3];
    int id, x0, y0, bw, n;
};

// 삼각형 t 하나: 카메라 틀 → 가까운 면 자르기 → 화면 설정. 크면 큰 목록에, 작은 첫 조각은 sm 에 담아 true(워프가 함께 그림),
// 작은 둘째 조각(가까운 면에 잘린 경우만)은 바로 그린다
__device__ __forceinline__ bool setup_tri(const Params& P, const Tri* __restrict__ tris, int t, int W, int H, Rec* recs, unsigned long long* key,
                                          int4* big, int* nbig, Small& sm) {
    bool has = false;
    const Tri& tr = tris[t];
    recs[2 * t].mat = recs[2 * t + 1].mat = -100;
    double w[3][3];
    tri_world(P, tr, w);
    // 카메라 틀: c = Rᵀ (w − p)
    double cv[3][3], at[3][2];
    for (int i = 0; i < 3; ++i) {
        const double d[3] = {w[i][0] - P.p[0], w[i][1] - P.p[1], w[i][2] - P.p[2]};
        for (int k = 0; k < 3; ++k) cv[i][k] = P.r[k] * d[0] + P.r[3 + k] * d[1] + P.r[6 + k] * d[2];
    }
    if (-cv[0][2] < NEAR && -cv[1][2] < NEAR && -cv[2][2] < NEAR) return false;
    // 화면 밖(세 꼭짓점이 모두 가까운 면 앞이고 한쪽 화면 가장자리 밖)이면 그릴 화소가 없다
    if (-cv[0][2] >= NEAR && -cv[1][2] >= NEAR && -cv[2][2] >= NEAR) {
        bool l = true, rr = true, tp = true, bt = true;
        for (int i = 0; i < 3; ++i) {
            const double z = -cv[i][2];
            const double sx = P.cx + P.f * cv[i][0] / z, sy = P.cy - P.fy * cv[i][1] / z;
            l = l && sx <= 0.0, rr = rr && sx >= W, tp = tp && sy <= 0.0, bt = bt && sy >= H;
        }
        if (l || rr || tp || bt) return false;
    }
    // 빛: 면 법선 · 빛 방향
    double e1[3], e2[3], nn[3];
    for (int k = 0; k < 3; ++k) e1[k] = w[1][k] - w[0][k], e2[k] = w[2][k] - w[0][k];
    nn[0] = e1[1] * e2[2] - e1[2] * e2[1], nn[1] = e1[2] * e2[0] - e1[0] * e2[2], nn[2] = e1[0] * e2[1] - e1[1] * e2[0];
    const double nl = sqrt(nn[0] * nn[0] + nn[1] * nn[1] + nn[2] * nn[2]);
    const double L[3] = {0.29, 0.19, 0.94};
    const double ll = sqrt(L[0] * L[0] + L[1] * L[1] + L[2] * L[2]);
    const double lam = fabs((nn[0] / nl) * (L[0] / ll) + (nn[1] / nl) * (L[1] / ll) + (nn[2] / nl) * (L[2] / ll));
    float shade = float(0.45 + 0.55 * lam);
    if (tr.mat >= 1) shade = 0.75f + 0.25f * shade;
    for (int i = 0; i < 3; ++i) {
        if (tr.mat == 0)
            at[i][0] = w[i][0], at[i][1] = w[i][1];
        else
            at[i][0] = tr.uv[i][0], at[i][1] = tr.uv[i][1];
    }
    double poly[4][3], pa[4][2];
    int np = 0;
    for (int i = 0; i < 3; ++i) {
        const int j = (i + 1) % 3;
        const bool ia = -cv[i][2] >= NEAR, ib = -cv[j][2] >= NEAR;
        if (ia) {
            for (int k = 0; k < 3; ++k) poly[np][k] = cv[i][k];
            pa[np][0] = at[i][0], pa[np][1] = at[i][1];
            ++np;
        }
        if (ia != ib) {
            const double tt = (NEAR - -cv[i][2]) / (-cv[j][2] - -cv[i][2]);
            for (int k = 0; k < 3; ++k) poly[np][k] = cv[i][k] + tt * (cv[j][k] - cv[i][k]);
            if (tr.mat == 0) {
                for (int k = 0; k < 2; ++k) pa[np][k] = at[i][k] + tt * (at[j][k] - at[i][k]);
            } else {
                const float tf = float(tt);
                for (int k = 0; k < 2; ++k) pa[np][k] = double(float(at[i][k]) + tf * (float(at[j][k]) - float(at[i][k])));
            }
            ++np;
        }
    }
    for (int k = 1; k + 1 < np && k <= 2; ++k) {
        Rec r;
        const int idx[3] = {0, k, k + 1};
        for (int i = 0; i < 3; ++i) {
            const double* p = poly[idx[i]];
            const double z = -p[2];
            r.s[i][0] = P.cx + P.f * p[0] / z;
            r.s[i][1] = P.cy - P.fy * p[1] / z;
            r.s[i][2] = 1.0 / z;
            r.a[i][0] = pa[idx[i]][0], r.a[i][1] = pa[idx[i]][1];
        }
        r.area = (r.s[1][0] - r.s[0][0]) * (r.s[2][1] - r.s[0][1]) - (r.s[2][0] - r.s[0][0]) * (r.s[1][1] - r.s[0][1]);
        if (fabs(r.area) < 1e-12) continue;
        int x0, x1, y0, y1;
        bbox(r, W, H, x0, x1, y0, y1);
        if (x0 >= x1 || y0 >= y1) continue;
        r.mat = tr.mat;
        r.shade = shade;
        const int id = 2 * t + (k - 1);
        recs[id] = r;
        if ((x1 - x0) * (y1 - y0) <= SMALL) {
            EdgeF ef[3];
            for (int j = 0; j < 3; ++j) edge_f(r, j, x0, y0, ef[j]);
            if (!has) {
                for (int i = 0; i < 3; ++i)
                    for (int c = 0; c < 3; ++c) sm.s[i][c] = r.s[i][c];
                sm.area = r.area;
                for (int j = 0; j < 3; ++j) sm.ef[j] = ef[j];
                sm.id = id, sm.x0 = x0, sm.y0 = y0, sm.bw = x1 - x0, sm.n = (x1 - x0) * (y1 - y0);
                has = true;
            } else {
                for (int y = y0; y < y1; ++y)
                    for (int x = x0; x < x1; ++x)
                        if (!out_f(ef, x - x0, y - y0)) raster_px(r.s, r.area, x, y, id, W, key);
            }
        } else {
            const int tx = (x1 - x0 + TILE - 1) / TILE, ty = (y1 - y0 + TILE - 1) / TILE;
            const int b = atomicAdd(nbig, tx * ty);
            for (int j = 0; j < tx * ty && b + j < CAP; ++j) big[b + j] = make_int4(id, x0 + (j % tx) * TILE, y0 + (j / tx) * TILE, 0);
        }
    }
    return has;
}

constexpr int SETUP_T = 128;

// 삼각형마다 설정하고, 작은 삼각형은 워프가 f32 로 거른 화소를 목록에 모아 32 개씩 f64 로 함께 그린다(f64 단위가 쉬는 칸 없이)
__global__ void k_setup(const Params* __restrict__ PP, const Tri* __restrict__ tris, int n, int W, int H, Rec* recs, unsigned long long* key,
                        int4* big, int* nbig) {
    __shared__ Small sms[SETUP_T];
    __shared__ int cq[SETUP_T / 32][64];
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x % 32, base = threadIdx.x - lane;
    const bool has = t < n && setup_tri(*PP, tris, t, W, H, recs, key, big, nbig, sms[threadIdx.x]);
    unsigned m = __ballot_sync(0xffffffffu, has);
    __syncwarp();
    int* q = cq[threadIdx.x / 32];
    int nc = 0;
    const auto draw = [&](int e) {
        const Small& R = sms[base + (e >> 8)];
        const int p = e & 255;
        raster_px(R.s, R.area, R.x0 + p % R.bw, R.y0 + p / R.bw, R.id, W, key);
    };
    while (m) {
        const int sl = __ffs(m) - 1;
        m &= m - 1;
        const Small& R = sms[base + sl];
        for (int p0 = 0; p0 < R.n; p0 += 32) {
            const int p = p0 + lane;
            const bool in = p < R.n && !out_f(R.ef, p % R.bw, p / R.bw);
            const unsigned b = __ballot_sync(0xffffffffu, in);
            if (in) q[nc + __popc(b & ((1u << lane) - 1))] = (sl << 8) | p;
            nc += __popc(b);
            if (nc >= 32) {
                __syncwarp();
                draw(q[lane]);
                const int rest = nc - 32;
                const int v = lane < rest ? q[32 + lane] : 0;
                __syncwarp();
                if (lane < rest) q[lane] = v;
                __syncwarp();
                nc = rest;
            }
        }
    }
    __syncwarp();
    if (lane < nc) draw(q[lane]);
}

// 큰 삼각형의 타일: 워프 하나가 32 × 32 타일 하나(블록 안 워프들이 서로 다른 타일을 맡아 준비 지연을 서로 가린다).
// 밖은 f32 로 먼저 거른다
constexpr int BIG_WARPS = 8;
__global__ void k_big(const Rec* __restrict__ recs, const int4* big, const int* nbig, int W, int H, unsigned long long* key) {
    const int n = min(*nbig, CAP);
    __shared__ Rec rs[BIG_WARPS];
    __shared__ EdgeF efs[BIG_WARPS][3];
    __shared__ int bxy[BIG_WARPS][2];
    __shared__ unsigned short cand[BIG_WARPS][TILE * TILE];
    const int lane = threadIdx.x % 32, wi = threadIdx.x / 32;
    Rec& r = rs[wi];
    for (int b = blockIdx.x * BIG_WARPS + wi; b < n; b += gridDim.x * BIG_WARPS) {
        const int4 it = big[b];
        __syncwarp();
        // 삼각형 기록을 워프가 함께 옮긴다
        const int* src = reinterpret_cast<const int*>(recs + it.x);
        int* dst = reinterpret_cast<int*>(&r);
        for (int k = lane; k < int(sizeof(Rec) / 4); k += 32) dst[k] = src[k];
        __syncwarp();
        if (lane == 0) {
            int x0, x1, y0, y1;
            bbox(r, W, H, x0, x1, y0, y1);
            bxy[wi][0] = x1, bxy[wi][1] = y1;
        } else if (lane < 4) {
            edge_f(r, lane - 1, it.y, it.z, efs[wi][lane - 1]);
        }
        __syncwarp();
        const int bx1 = bxy[wi][0], by1 = bxy[wi][1];
        // f32 로 걸러 남은 화소만 워프 목록에 모은 뒤 32 개씩 f64 로 그린다(f64 단위가 쉬는 칸 없이 돈다)
        int nc = 0;
        for (int dy = 0; dy < TILE; ++dy) {
            const int x = it.y + lane, y = it.z + dy;
            const bool in = x < bx1 && y < by1 && !out_f(efs[wi], lane, dy);
            const unsigned m = __ballot_sync(0xffffffffu, in);
            if (in) cand[wi][nc + __popc(m & ((1u << lane) - 1))] = (unsigned short)(dy * TILE + lane);
            nc += __popc(m);
        }
        __syncwarp();
        for (int j = lane; j < nc; j += 32) {
            const int i = cand[wi][j];
            raster_px(r.s, r.area, it.y + i % TILE, it.z + i / TILE, it.x, W, key);
        }
    }
}

__device__ double hash(long long i, long long j) {
    unsigned long long h = (static_cast<unsigned long long>(i) * 374761393ULL) ^ (static_cast<unsigned long long>(j) * 668265263ULL);
    h = (h ^ (h >> 13)) * 1274126177ULL;
    return double((h ^ (h >> 16)) & 0xffff) / 65535.0;
}
__device__ double noise(double x, double y) {
    const long long i = (long long)floor(x), j = (long long)floor(y);
    const double fx = x - floor(x), fy = y - floor(y);
    const double ux = fx * fx * (3.0 - 2.0 * fx), uy = fy * fy * (3.0 - 2.0 * fy);
    const double a = hash(i, j) + ux * (hash(i + 1, j) - hash(i, j));
    const double b = hash(i, j + 1) + ux * (hash(i + 1, j + 1) - hash(i, j + 1));
    return a + uy * (b - a);
}

// 화소마다 이긴 삼각형으로 색 · 깊이
__global__ void k_resolve(const Params* __restrict__ PP, const Rec* __restrict__ recs, const unsigned long long* key, const Tex* __restrict__ texs, int W, int H, uint8_t* rgb, uint16_t* dmm) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= W * H) return;
    const unsigned long long k = key[i];
    float c[3] = {0.25f, 0.25f, 0.27f};
    uint16_t dz = 0;
    if (k != ~0ull) {
        const Rec& r = recs[k & 0xffffffffu];
        const float z = __uint_as_float(unsigned(k >> 32));
        dz = uint16_t(fminf(fmaxf(roundf(z * 1000.0f), 0.f), 65535.f));
        const double px = i % W + 0.5, py = i / W + 0.5;
        const double(*s)[3] = r.s;
        const double w0 = ((s[2][0] - s[1][0]) * (py - s[1][1]) - (s[2][1] - s[1][1]) * (px - s[1][0])) / r.area;
        const double w1 = ((s[0][0] - s[2][0]) * (py - s[2][1]) - (s[0][1] - s[2][1]) * (px - s[2][0])) / r.area;
        const double w2 = ((s[1][0] - s[0][0]) * (py - s[0][1]) - (s[1][1] - s[0][1]) * (px - s[0][0])) / r.area;
        const double iz = w0 * s[0][2] + w1 * s[1][2] + w2 * s[2][2];
        const double kk[3] = {w0 * s[0][2] / iz, w1 * s[1][2] / iz, w2 * s[2][2] / iz};
        float base[3];
        if (r.mat == 0) {
            const double x = kk[0] * r.a[0][0] + kk[1] * r.a[1][0] + kk[2] * r.a[2][0];
            const double y = kk[0] * r.a[0][1] + kk[1] * r.a[1][1] + kk[2] * r.a[2][1];
            const double g = sin(x * 90.0 + 6.0 * noise(x * 8.0, y * 3.0) + 2.0 * noise(x * 40.0, y * 2.0)) * 0.5 + 0.5;
            const double fine = noise(x * 300.0, y * 25.0);
            const float t = float(0.75 * g + 0.25 * fine);
            base[0] = 0.78f - 0.12f * t, base[1] = 0.62f - 0.12f * t, base[2] = 0.45f - 0.10f * t;
        } else if (r.mat > 0) {
            const float kf[3] = {float(kk[0]), float(kk[1]), float(kk[2])};
            const float u = kf[0] * float(r.a[0][0]) + kf[1] * float(r.a[1][0]) + kf[2] * float(r.a[2][0]);
            const float v = kf[0] * float(r.a[0][1]) + kf[1] * float(r.a[1][1]) + kf[2] * float(r.a[2][1]);
            const Tex& t = texs[r.mat - 1];
            const int x = int((u - floorf(u)) * float(t.w)) % t.w;
            const int y = min(int((1.0f - (v - floorf(v))) * float(t.h)), t.h - 1);
            const uint8_t* p = t.p + (int64_t(y) * t.w + x) * 3;
            for (int ch = 0; ch < 3; ++ch) base[ch] = float(p[ch]) / 255.0f;
        } else {
            const float* cc = PP->col[-1 - r.mat];
            base[0] = cc[0], base[1] = cc[1], base[2] = cc[2];
        }
        for (int ch = 0; ch < 3; ++ch) c[ch] = base[ch] * r.shade;
    }
    for (int ch = 0; ch < 3; ++ch) rgb[i * 3 + ch] = uint8_t(fminf(fmaxf(c[ch], 0.f), 1.f) * 255.0f + 0.5f);
    dmm[i] = dz;
}

}  // namespace

struct PamRaster {
    int w, h, n;
    cudaStream_t st;
    // 호스트 쪽 칸 둘(인자 · 내려받은 RGB · 깊이)과 칸마다 그래프 · 끝 표시: 다음 장을 올려 두고 앞 장을 읽는다
    cudaGraphExec_t graph[2] = {};
    cudaEvent_t ev[2] = {};
    bool busy[2] = {};
    Params* hp[2] = {};
    Params* dp = nullptr;
    Tri* tris = nullptr;
    Rec* recs = nullptr;
    unsigned long long* key = nullptr;
    int4* big = nullptr;
    int* nbig = nullptr;
    int ntex = 0;
    Tex* texs = nullptr;
    std::vector<Tex> th;  // 호스트 쪽 텍스처 표(장치 버퍼 주소)
    uint8_t *rgb = nullptr, *h_rgb[2] = {};
    uint16_t *dmm = nullptr, *h_d[2] = {};

    void enqueue(int b) {
        const int np = w * h;
        cudaMemcpyAsync(dp, hp[b], sizeof(Params), cudaMemcpyHostToDevice, st);
        cudaMemsetAsync(key, 0xff, size_t(np) * 8, st);
        cudaMemsetAsync(nbig, 0, 4, st);
        k_setup<<<(n + SETUP_T - 1) / SETUP_T, SETUP_T, 0, st>>>(dp, tris, n, w, h, recs, key, big, nbig);
        k_big<<<BIG_BLOCKS, 32 * BIG_WARPS, 0, st>>>(recs, big, nbig, w, h, key);
        k_resolve<<<(np + 255) / 256, 256, 0, st>>>(dp, recs, key, texs, w, h, rgb, dmm);
        cudaMemcpyAsync(h_rgb[b], rgb, size_t(np) * 3, cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(h_d[b], dmm, size_t(np) * 2, cudaMemcpyDeviceToHost, st);
    }
};

extern "C" {

// CUDA 문맥을 미리 만든다(다른 스레드에서 불러 장면 읽기와 겹침)
int pam_cuda_init() { return cudaFree(nullptr) == cudaSuccess ? 0 : -1; }

// 삼각형(Tri 배열, 그리는 순서)과 텍스처 칸 수로 만든다. 텍스처는 pam_raster_tex 로 칸마다 따로 올린다
PamRaster* pam_raster_create(int w, int h, const void* tris, int n, int ntex) {
    PamRaster* r = new PamRaster();
    r->w = w, r->h = h, r->n = n, r->ntex = ntex;
    if (cudaStreamCreateWithFlags(&r->st, cudaStreamNonBlocking) != cudaSuccess) {
        delete r;
        return nullptr;
    }
    for (int b = 0; b < 2; ++b) {
        cudaHostAlloc(&r->hp[b], sizeof(Params), cudaHostAllocDefault);
        std::memset(r->hp[b], 0, sizeof(Params));
        cudaHostAlloc(&r->h_rgb[b], size_t(w) * h * 3, cudaHostAllocDefault);
        cudaHostAlloc(&r->h_d[b], size_t(w) * h * 2, cudaHostAllocDefault);
        cudaEventCreateWithFlags(&r->ev[b], cudaEventDisableTiming);
    }
    cudaMalloc(&r->dp, sizeof(Params));
    cudaMalloc(&r->tris, sizeof(Tri) * size_t(n));
    cudaMalloc(&r->recs, sizeof(Rec) * size_t(2 * n));
    cudaMalloc(&r->key, size_t(w) * h * 8);
    cudaMalloc(&r->big, sizeof(int4) * size_t(CAP));
    cudaMalloc(&r->nbig, sizeof(int));
    r->th.assign(ntex > 0 ? ntex : 1, Tex{nullptr, 0, 0});
    cudaMalloc(&r->texs, sizeof(Tex) * r->th.size());
    cudaMalloc(&r->rgb, size_t(w) * h * 3);
    cudaMalloc(&r->dmm, size_t(w) * h * 2);
    cudaMemcpy(r->tris, tris, sizeof(Tri) * size_t(n), cudaMemcpyHostToDevice);
    cudaMemcpy(r->texs, r->th.data(), sizeof(Tex) * r->th.size(), cudaMemcpyHostToDevice);
    if (cudaGetLastError() != cudaSuccess) return nullptr;
    for (int b = 0; b < 2; ++b) {
        cudaGraph_t g;
        cudaStreamBeginCapture(r->st, cudaStreamCaptureModeThreadLocal);
        r->enqueue(b);
        cudaStreamEndCapture(r->st, &g);
        if (cudaGraphInstantiate(&r->graph[b], g, 0) != cudaSuccess) return nullptr;
        cudaGraphDestroy(g);
    }
    return r;
}

// 텍스처 칸 i 에 RGB8(w × h) 을 올린다
int pam_raster_tex(PamRaster* r, int i, int w, int h, const uint8_t* rgb) {
    if (i < 0 || i >= r->ntex || r->th[i].p) return -2;
    uint8_t* p = nullptr;
    if (cudaMalloc(&p, size_t(w) * h * 3) != cudaSuccess) return -1;
    cudaMemcpy(p, rgb, size_t(w) * h * 3, cudaMemcpyHostToDevice);
    r->th[i] = Tex{p, w, h};
    cudaMemcpy(r->texs + i, &r->th[i], sizeof(Tex), cudaMemcpyHostToDevice);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// 칸 b 로 한 장을 올린다(기다리지 않음). 프레임 인자: 카메라 r(9) p(3), 내부 값 (f, fy, cx, cy), 팔 자세 ns 개(12 씩) · 색(3 씩),
// 물체 no 개의 움직임(12 씩, omov[i] = 0 이면 놓인 자리 그대로)
int pam_raster_submit_objs(PamRaster* r, int b, const double* cam_r, const double* cam_p, const double* k, int ns, const double* poses, const float* cols,
                           int no, const double* opose, const int* omov) {
    if (b < 0 || b > 1 || ns > MAXS || no < 0 || no > MAXO) return -2;
    // 그 칸의 앞 장이 아직 돌면 끝나길 기다린 뒤 인자를 덮는다
    if (r->busy[b] && cudaEventSynchronize(r->ev[b]) != cudaSuccess) return -1;
    Params* P = r->hp[b];
    std::memcpy(P->r, cam_r, 72);
    std::memcpy(P->p, cam_p, 24);
    P->f = k[0], P->fy = k[1], P->cx = k[2], P->cy = k[3];
    std::memcpy(P->pose, poses, size_t(ns) * 96);
    std::memcpy(P->col, cols, size_t(ns) * 12);
    std::memset(P->omov, 0, sizeof(P->omov));
    if (no > 0) {
        std::memcpy(P->opose, opose, size_t(no) * 96);
        std::memcpy(P->omov, omov, size_t(no) * 4);
    }
    if (cudaGraphLaunch(r->graph[b], r->st) != cudaSuccess) return -1;
    if (cudaEventRecord(r->ev[b], r->st) != cudaSuccess) return -1;
    r->busy[b] = true;
    return 0;
}

int pam_raster_submit(PamRaster* r, int b, const double* cam_r, const double* cam_p, const double* k, int ns, const double* poses, const float* cols) {
    return pam_raster_submit_objs(r, b, cam_r, cam_p, k, ns, poses, cols, 0, nullptr, nullptr);
}

// 칸 b 의 장이 끝나길 기다린다. 그 뒤 pam_raster_rgb / pam_raster_depth(b) 가 그 장
int pam_raster_wait(PamRaster* r, int b) {
    if (b < 0 || b > 1) return -2;
    r->busy[b] = false;
    return cudaEventSynchronize(r->ev[b]) == cudaSuccess ? 0 : -1;
}

uint8_t* pam_raster_rgb(PamRaster* r, int b) { return r->h_rgb[b]; }
uint16_t* pam_raster_depth(PamRaster* r, int b) { return r->h_d[b]; }
int pam_raster_tri_size() { return int(sizeof(Tri)); }

void pam_raster_destroy(PamRaster* r) {
    if (!r) return;
    cudaStreamSynchronize(r->st);
    for (int b = 0; b < 2; ++b) {
        if (r->graph[b]) cudaGraphExecDestroy(r->graph[b]);
        if (r->ev[b]) cudaEventDestroy(r->ev[b]);
        cudaFreeHost(r->hp[b]);
        cudaFreeHost(r->h_rgb[b]);
        cudaFreeHost(r->h_d[b]);
    }
    void* ds[] = {r->dp, r->tris, r->recs, r->key, r->big, r->nbig, r->texs, r->rgb, r->dmm};
    for (void* p : ds) cudaFree(p);
    for (const Tex& t : r->th) cudaFree(const_cast<uint8_t*>(t.p));
    cudaStreamDestroy(r->st);
    delete r;
}

}  // extern "C"
