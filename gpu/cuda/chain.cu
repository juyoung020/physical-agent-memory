// 깊이 한 장을 GPU 안에서 끝까지: (MoGe-2 | 올린 모델 깊이) → 책상 평면 맞춤 → (다시점 스테레오) → mm u16.
//
// - 한 장 = CUDA 그래프 하나(사진 올리기 → 모델 → 맞춤 → 스테레오 → mm 내리기). 단계 사이 깊이는 장치 메모리에 머물고,
//   GPU 를 다른 프로세스와 나눠 써도 그래프 사이에서 자리를 내주지 않는다. 그래프는 쓰는 경우(스테레오 없음 · 기록만 · 보정)마다 처음에 한 번 잡는다.
// - 책상 평면 맞춤의 배율은 arm/src/depth.rs 에 있던 CPU 판과 같은 식 · 같은 순서(비트 동일), affine 은 배율 쪽으로 당긴 능형 회귀(합은 블록 순서가 정해진 트리 합).
//   맞추지 못한 장은 깊이를 비우고, 맞췄는지는 pam_depth_aligned 로 알린다.
#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <cstdint>
#include <cstring>
#include <cmath>

struct PamMoge;
struct PamStereo;
extern "C" {
uint8_t* pam_moge_dev_rgb(PamMoge* m);
float* pam_moge_dev_depth(PamMoge* m);
void pam_moge_enqueue(PamMoge* m, cudaStream_t st);
uint8_t* pam_stereo_dev_rgb(PamStereo* c);
float* pam_stereo_dev_depth(PamStereo* c);
void pam_stereo_set(PamStereo* c, int slot, int nb, const int* slots, const float* rel, const double* r, const double* p, const float* kh,
                    const float* kq, const float* kf);
void pam_stereo_enqueue(PamStereo* c, cudaStream_t st, int refine);
}

namespace {

constexpr int TPB = 256;
constexpr int ABLK = 120;  // affine 합 블록 수(고정: 합 순서가 늘 같다)
constexpr int NOPE = 0x7f7f7f7f;
// affine 을 배율 쪽으로 당기는 세기: 기울기 벌점 = AFF_RIDGE · n · x̄²(깊이 폭/평균 ρ 에서 배율과의 차를 ρ² / (ρ² + AFF_RIDGE) 만 남김)
constexpr double AFF_RIDGE = 0.0025;
// 평면 화소 깊이 폭(표준편차 / 평균)이 이보다 작으면 배율만(고른 분포로 폭 15 %)
constexpr double AFF_SPREAD = 0.043;

// 맞춤 방식: depth.rs Align 과 같은 번호
enum { kRaw = 0, kScale = 1, kAffine = 2, kAffineInv = 3 };

struct AP {
    double r[9], p[3];  // 세계 ← 카메라(행 우선), 위치
    double f, fy, cx, cy, desk_z;
    int mode;
};

struct St {
    int cnt, best, ok, stop;
    double s, a, b;
};

// 광선이 책상 평면에 닿는 광축 거리(m), 안 닿거나 0.12 m 안이면 0 (depth.rs plane_depth 와 같은 식)
__device__ double plane(const AP& P, int u, int v) {
    const double r0 = ((double)u + 0.5 - P.cx) / P.f;
    const double r1 = -((double)v + 0.5 - P.cy) / P.fy;
    const double dz = P.r[6] * r0 + P.r[7] * r1 + P.r[8] * -1.0;
    if (dz > -1e-3) return 0.0;
    const double t = (P.desk_z - P.p[2]) / dz;
    return t > 0.12 ? t : 0.0;
}

// 표본 화소(4 개마다 하나)의 평면 깊이 / 모델 깊이, 못 쓰는 화소는 +inf(정렬 뒤 끝으로)
__global__ void k_ratio(const AP* P, const float* d, int w, int n, double* key, St* S) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j * 4 >= n) return;
    const int i = j * 4;
    const double pd = P->mode == kRaw ? 0.0 : plane(*P, i % w, i / w);
    const float z = d[i];
    if (z > 0.0f && pd > 0.0) {
        key[j] = pd / (double)z;
        atomicAdd(&S->cnt, 1);
    } else {
        key[j] = INFINITY;
    }
}

// 정렬된 r[lo, hi) 에서 x 보다 큰 첫 자리
__device__ int upper(const double* r, int lo, int hi, double x) {
    while (lo < hi) {
        const int m = (lo + hi) >> 1;
        if (r[m] <= x) lo = m + 1;
        else hi = m;
    }
    return lo;
}

// 촘촘한 구간(r[lo] × 1.06 안에 need 개 이상)이 시작하는 가장 작은 lo
__global__ void k_win(const double* r, St* S) {
    const int lo = blockIdx.x * blockDim.x + threadIdx.x;
    const int cnt = S->cnt;
    if (lo >= cnt || cnt < 500) return;
    const int need = (int)fmax((double)cnt * 0.08, 300.0);
    if (upper(r, lo, cnt, r[lo] * 1.06) - lo >= need) atomicMin(&S->best, lo);
}

// 배율: 구간 가운데 값에서 시작해 ±5 % 안 값의 중앙값으로 두 번(depth.rs plane_scale)
__global__ void k_scale(const AP* P, const double* r, St* S) {
    S->ok = 0;
    const int cnt = S->cnt;
    if (P->mode == kRaw || cnt < 500 || S->best == NOPE) return;
    const int lo = S->best;
    double s = r[(lo + upper(r, lo, cnt, r[lo] * 1.06)) / 2];
    for (int k = 0; k < 2; ++k) {
        // |x / s − 1| < 0.05 인 x 는 정렬된 r 에서 이어진 구간
        int a = 0, b = cnt;
        while (a < b) {
            const int m = (a + b) >> 1;
            if (!(r[m] / s - 1.0 > -0.05)) a = m + 1;
            else b = m;
        }
        const int l2 = a;
        b = cnt;
        while (a < b) {
            const int m = (a + b) >> 1;
            if (r[m] / s - 1.0 < 0.05) a = m + 1;
            else b = m;
        }
        const int c = a - l2;
        if (c < 300) return;
        s = r[l2 + c / 2];
    }
    S->ok = 1;
    S->s = s;
    const bool inv = P->mode == kAffineInv;
    S->a = inv ? 1.0 / s : s;
    S->b = 0.0;
    S->stop = 0;
}

// affine 한 번: 평면 화소(맞춘 깊이가 평면과 tol 안, 3 개마다 하나)의 합 sx sy sxx sxy n 을 블록마다
__global__ void k_aff_acc(const AP* P, const float* d, int w, int n, double tol, const St* S, double* part) {
    __shared__ double sh[5][TPB];
    double acc[5] = {0, 0, 0, 0, 0};
    const bool on = S->ok && !S->stop && P->mode >= kAffine;
    if (on) {
        const bool inv = P->mode == kAffineInv;
        const double a = S->a, b = S->b;
        for (int j = blockIdx.x * TPB + threadIdx.x; j * 3 < n; j += ABLK * TPB) {
            const int i = j * 3;
            const double z = (double)d[i], p = plane(*P, i % w, i / w);
            if (!(z > 0.0 && p > 0.0)) continue;
            const double fit = inv ? 1.0 / (a / z + b) : a * z + b;
            if (fabs(fit - p) < tol * p) {
                const double x = inv ? 1.0 / z : z, y = inv ? 1.0 / p : p;
                acc[0] += x, acc[1] += y, acc[2] += x * x, acc[3] += x * y, acc[4] += 1.0;
            }
        }
    }
    for (int k = 0; k < 5; ++k) sh[k][threadIdx.x] = acc[k];
    __syncthreads();
    for (int s = TPB / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s)
            for (int k = 0; k < 5; ++k) sh[k][threadIdx.x] += sh[k][threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        for (int k = 0; k < 5; ++k) part[blockIdx.x * 5 + k] = sh[k][0];
}

// affine 풀기: y = a x + b. 기울기는 배율 a0 쪽으로 당긴 능형 회귀(평면 화소 깊이 폭이 좁으면 기울기 · 이동이 함께 흔들려
// 평면 밖 물체로 늘이면 수 cm 어긋났다)로 a0 의 0.8–1.25 배 안, 폭이 AFF_SPREAD 아래면 배율만. n < 300 이면 거기서 멈춘다
__global__ void k_aff_solve(const AP* P, const double* part, St* S) {
    if (!S->ok || S->stop || P->mode < kAffine) return;
    double v[5] = {0, 0, 0, 0, 0};
    for (int bk = 0; bk < ABLK; ++bk)
        for (int k = 0; k < 5; ++k) v[k] += part[bk * 5 + k];
    const double sx = v[0], sy = v[1], sxx = v[2], sxy = v[3], n = v[4];
    if (n < 300.0) {
        S->stop = 1;
        return;
    }
    const double a0 = P->mode == kAffineInv ? 1.0 / S->s : S->s;
    const double xm = sx / n, cxx = sxx - sx * sx / n, cxy = sxy - sx * sy / n;
    if (!(sqrt(fmax(cxx / n, 0.0)) >= AFF_SPREAD * xm)) {
        S->a = a0, S->b = 0.0, S->stop = 1;
        return;
    }
    const double lam = AFF_RIDGE * n * xm * xm;
    const double a = fmin(fmax((cxy + lam * a0) / (cxx + lam), 0.8 * a0), 1.25 * a0);
    S->a = a;
    S->b = (sy - a * sx) / n;
}

// 책상 맞춤이 됐는지(1) 안 됐는지(0)를 호스트에 알린다
__global__ void k_fin(const AP* P, const St* S, int* out) { *out = P->mode != kRaw && S->ok; }

__global__ void k_apply(const AP* P, const float* d, int n, const St* S, float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float z = d[i];
    if (P->mode == kRaw) {
        out[i] = z;
    } else if (!S->ok) {
        // 책상에 못 맞춘 모델 깊이는 배율이 장마다 0.3–0.8 배로 달라 쓸 수 없다: 깊이 없음
        out[i] = 0.0f;
    } else if (P->mode == kScale) {
        out[i] = z * (float)S->s;
    } else {
        const double x = (double)z;
        out[i] = x <= 0.0 ? 0.0f : P->mode == kAffineInv ? (float)(1.0 / fmax(S->a / x + S->b, 1e-3)) : (float)(S->a * x + S->b);
    }
}

__global__ void k_u16(const float* d, int n, uint16_t* o) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float z = d[i];
    o[i] = (isfinite(z) && z > 0.0f) ? (uint16_t)fminf(roundf(z * 1000.0f), 65535.0f) : 0;
}

// 4 바이트씩 복사(장치 ↔ 장치 · 고정 호스트 메모리). 복사 엔진 대신 커널로: 그래프 안에서 엔진이 바뀔 때마다 GPU 를 나눠 쓰는 다른 프로세스에 자리를 내준다
__global__ void k_copy(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) dst[i] = src[i];
}

inline unsigned nblk(int n) { return (unsigned)((n + TPB - 1) / TPB); }

}  // namespace

// 고정 호스트 메모리(장치에서 바로 보이는 주소) 할당
extern "C" void* pam_host_alloc(size_t bytes) {
    void* p = nullptr;
    if (cudaHostAlloc(&p, bytes, cudaHostAllocMapped) != cudaSuccess) return nullptr;
    void* d = nullptr;
    cudaHostGetDevicePointer(&d, p, 0);
    return d == p ? p : nullptr;  // 64 비트 통합 주소: 호스트 주소 = 장치 주소
}

// bytes(4 의 배수) 복사를 스트림 st 에 올린다(장치 · 고정 호스트 메모리 어느 쪽이든)
extern "C" void pam_copy(void* dst, const void* src, size_t bytes, cudaStream_t st) {
    const size_t n = bytes / 4;
    const unsigned b = (unsigned)((n + TPB - 1) / TPB);
    k_copy<<<b < 1024 ? b : 1024, TPB, 0, st>>>((const uint32_t*)src, (uint32_t*)dst, n);
}

struct PamDepth {
    int w, h, n, nr;
    cudaStream_t st;
    PamMoge* m;
    PamStereo* s;
    // 0 = 스테레오 없음, 1 = 기록만, 2 = 보정 + 기록, 3 = 사진 기록만(깊이 없이)
    cudaGraphExec_t g[4] = {};
    // 고정 호스트 버퍼
    uint8_t* h_rgb;
    float* h_d;
    uint16_t* h_out;
    AP* hp;
    int* h_al;
    // 장치 버퍼
    AP* dp;
    St* ds;
    float *din, *dout;
    double *key, *key_s, *part;
    void* tmp;
    size_t tmp_n = 0;
};

namespace {

void enqueue_align(PamDepth* c) {
    pam_copy(c->dp, c->hp, sizeof(AP), c->st);
    cudaMemsetAsync(c->ds, 0, sizeof(St), c->st);
    cudaMemsetAsync(&c->ds->best, 0x7f, 4, c->st);
    k_ratio<<<nblk(c->nr), TPB, 0, c->st>>>(c->dp, c->din, c->w, c->n, c->key, c->ds);
    cub::DeviceRadixSort::SortKeys(c->tmp, c->tmp_n, c->key, c->key_s, c->nr, 0, 64, c->st);
    k_win<<<nblk(c->nr), TPB, 0, c->st>>>(c->key_s, c->ds);
    k_scale<<<1, 1, 0, c->st>>>(c->dp, c->key_s, c->ds);
    for (double tol : {0.08, 0.04, 0.02, 0.02}) {
        k_aff_acc<<<ABLK, TPB, 0, c->st>>>(c->dp, c->din, c->w, c->n, tol, c->ds, c->part);
        k_aff_solve<<<1, 1, 0, c->st>>>(c->dp, c->part, c->ds);
    }
    k_fin<<<1, 1, 0, c->st>>>(c->dp, c->ds, c->h_al);
    k_apply<<<nblk(c->n), TPB, 0, c->st>>>(c->dp, c->din, c->n, c->ds, c->dout);
}

// 경우 v 의 한 장
void enqueue_frame(PamDepth* c, int v) {
    const size_t nb3 = size_t(c->n) * 3, nb4 = size_t(c->n) * 4;
    if (v == 3) {
        pam_copy(pam_stereo_dev_rgb(c->s), c->h_rgb, nb3, c->st);
        pam_stereo_enqueue(c->s, c->st, 0);
        return;
    }
    if (c->m) {
        pam_copy(pam_moge_dev_rgb(c->m), c->h_rgb, nb3, c->st);
        pam_moge_enqueue(c->m, c->st);
        pam_copy(c->din, pam_moge_dev_depth(c->m), nb4, c->st);
    } else {
        pam_copy(c->din, c->h_d, nb4, c->st);
    }
    enqueue_align(c);
    const float* res = c->dout;
    if (v >= 1) {
        if (c->m) pam_copy(pam_stereo_dev_rgb(c->s), pam_moge_dev_rgb(c->m), nb3, c->st);
        else pam_copy(pam_stereo_dev_rgb(c->s), c->h_rgb, nb3, c->st);
        if (v == 2) {
            pam_copy(pam_stereo_dev_depth(c->s), c->dout, nb4, c->st);
            res = pam_stereo_dev_depth(c->s);
        }
        pam_stereo_enqueue(c->s, c->st, v == 2);
    }
    k_u16<<<nblk(c->n), TPB, 0, c->st>>>(res, c->n, c->h_out);
}

const char* g_err = "";

// 경우 v 그래프를 (처음이면 잡고) 재생한 뒤 기다린다
int launch(PamDepth* c, int v) {
    if (!c->g[v]) {
        cudaGraph_t g;
        cudaStreamBeginCapture(c->st, cudaStreamCaptureModeThreadLocal);
        enqueue_frame(c, v);
        if (cudaStreamEndCapture(c->st, &g) != cudaSuccess || cudaGraphInstantiate(&c->g[v], g, 0) != cudaSuccess) {
            g_err = "그래프 만들기 실패";
            return -1;
        }
        cudaGraphDestroy(g);
    }
    if (cudaGraphLaunch(c->g[v], c->st) != cudaSuccess) return -1;
    return cudaStreamSynchronize(c->st) == cudaSuccess ? 0 : -1;
}

}  // namespace

extern "C" {

// moge · stereo 는 없어도 된다(null). 둘 다 이 객체보다 오래 살아야 한다
PamDepth* pam_depth_create(int w, int h, PamMoge* m, PamStereo* s) {
    PamDepth* c = new PamDepth();
    c->w = w, c->h = h, c->n = w * h, c->nr = (w * h + 3) / 4, c->m = m, c->s = s;
    if (cudaStreamCreateWithFlags(&c->st, cudaStreamNonBlocking) != cudaSuccess) {
        delete c;
        return nullptr;
    }
    c->h_rgb = (uint8_t*)pam_host_alloc(size_t(c->n) * 3);
    c->h_d = (float*)pam_host_alloc(size_t(c->n) * 4);
    c->h_out = (uint16_t*)pam_host_alloc(size_t(c->n) * 2);
    c->hp = (AP*)pam_host_alloc(sizeof(AP));
    c->h_al = (int*)pam_host_alloc(sizeof(int));
    if (!c->h_rgb || !c->h_d || !c->h_out || !c->hp || !c->h_al) {
        g_err = "고정 메모리 할당 실패";
        return nullptr;
    }
    memset(c->hp, 0, sizeof(AP));
    cudaMalloc(&c->dp, sizeof(AP));
    cudaMalloc(&c->ds, sizeof(St));
    *c->h_al = 0;
    cudaMalloc(&c->din, size_t(c->n) * 4);
    cudaMalloc(&c->dout, size_t(c->n) * 4);
    cudaMalloc(&c->key, size_t(c->nr) * 8);
    cudaMalloc(&c->key_s, size_t(c->nr) * 8);
    cudaMalloc(&c->part, size_t(ABLK) * 5 * 8);
    cub::DeviceRadixSort::SortKeys(nullptr, c->tmp_n, c->key, c->key_s, c->nr, 0, 64, c->st);
    cudaMalloc(&c->tmp, c->tmp_n);
    return c;
}

// 고정 호스트 버퍼: 사진 RGB(w × h × 3) · 모델 깊이(m, MoGe 가 없을 때) · 결과 깊이(mm)
uint8_t* pam_depth_rgb(PamDepth* c) { return c->h_rgb; }
float* pam_depth_model(PamDepth* c) { return c->h_d; }
uint16_t* pam_depth_out(PamDepth* c) { return c->h_out; }

// 한 장: mode = 맞춤 방식, cam r(9) p(3), k = (f, fy, cx, cy), desk_z.
// 스테레오가 있으면 slot 칸에 사진을 기록하고, nb > 0 이면 그 이웃들로 깊이를 고친다(kh kq kf 는 반 · 1/4 · 원 해상도 내부 값)
int pam_depth_run(PamDepth* c, int mode, const double* r, const double* p, const double* k, double desk_z, int slot, int nb, const int* slots,
                  const float* rel, const float* kh, const float* kq, const float* kf) {
    AP* P = c->hp;
    memcpy(P->r, r, 72);
    memcpy(P->p, p, 24);
    P->f = k[0], P->fy = k[1], P->cx = k[2], P->cy = k[3], P->desk_z = desk_z, P->mode = mode;
    if (c->s) pam_stereo_set(c->s, slot, nb, slots, rel, r, p, kh, kq, kf);
    return launch(c, !c->s ? 0 : nb > 0 ? 2 : 1);
}

// 깊이 없이 사진만 스테레오 링 slot 칸에 기록
int pam_depth_observe(PamDepth* c, int slot) {
    if (!c->s) return 0;
    const double z[12] = {};
    const float k[4] = {};
    pam_stereo_set(c->s, slot, 0, nullptr, nullptr, z, z, k, k, k);
    return launch(c, 3);
}

// 마지막 pam_depth_run 이 책상 평면에 맞췄으면 1, 못 맞춰 깊이를 비웠거나 맞춤 없음(raw)이면 0
int pam_depth_aligned(PamDepth* c) { return *c->h_al; }

const char* pam_depth_error() {
    const cudaError_t e = cudaGetLastError();
    return e != cudaSuccess ? cudaGetErrorString(e) : g_err;
}

void pam_depth_destroy(PamDepth* c) {
    if (!c) return;
    cudaStreamSynchronize(c->st);
    for (cudaGraphExec_t e : c->g)
        if (e) cudaGraphExecDestroy(e);
    cudaFreeHost(c->h_rgb);
    cudaFreeHost(c->h_d);
    cudaFreeHost(c->h_out);
    cudaFreeHost(c->hp);
    cudaFreeHost(c->h_al);
    void* ds[] = {c->dp, c->ds, c->din, c->dout, c->key, c->key_s, c->part, c->tmp};
    for (void* q : ds) cudaFree(q);
    cudaStreamDestroy(c->st);
    delete c;
}

}  // extern "C"
