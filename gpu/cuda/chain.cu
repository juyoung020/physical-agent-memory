// 모델 깊이 한 장의 책상 평면 맞춤을 GPU 안에서: 올린 모델 깊이 → 배율 → mm u16.
//
// - 한 장 = CUDA 그래프 하나(깊이 올리기 → 맞춤 → mm 내리기). 처음에 한 번 잡는다.
// - 맞추지 못한 장은 깊이를 비우고, 맞췄는지는 pam_depth_aligned 로 알린다.
#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <cstdint>
#include <cstring>
#include <cmath>

namespace {

constexpr int TPB = 256;
constexpr int NOPE = 0x7f7f7f7f;
// 맞춤 방식: lib.rs Align 과 같은 번호
enum { kRaw = 0, kScale = 1 };

struct AP {
    double r[9], p[3];  // 세계 ← 카메라(행 우선), 위치
    double f, fy, cx, cy, desk_z;
    int mode;
};

struct St {
    int cnt, best, ok;
    double s;
};

// 광선이 책상 평면에 닿는 광축 거리(m), 안 닿거나 0.12 m 안이면 0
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

// 배율: 구간 가운데 값에서 시작해 ±5 % 안 값의 중앙값으로 두 번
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
    } else {
        out[i] = z * (float)S->s;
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
    cudaGraphExec_t g = nullptr;
    // 고정 호스트 버퍼
    float* h_d;
    uint16_t* h_out;
    AP* hp;
    int* h_al;
    // 장치 버퍼
    AP* dp;
    St* ds;
    float *din, *dout;
    double *key, *key_s;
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
    k_fin<<<1, 1, 0, c->st>>>(c->dp, c->ds, c->h_al);
    k_apply<<<nblk(c->n), TPB, 0, c->st>>>(c->dp, c->din, c->n, c->ds, c->dout);
}

const char* g_err = "";

// 그래프를 (처음이면 잡고) 재생한 뒤 기다린다
int launch(PamDepth* c) {
    if (!c->g) {
        cudaGraph_t g;
        cudaStreamBeginCapture(c->st, cudaStreamCaptureModeThreadLocal);
        pam_copy(c->din, c->h_d, size_t(c->n) * 4, c->st);
        enqueue_align(c);
        k_u16<<<nblk(c->n), TPB, 0, c->st>>>(c->dout, c->n, c->h_out);
        if (cudaStreamEndCapture(c->st, &g) != cudaSuccess || cudaGraphInstantiate(&c->g, g, 0) != cudaSuccess) {
            g_err = "그래프 만들기 실패";
            return -1;
        }
        cudaGraphDestroy(g);
    }
    if (cudaGraphLaunch(c->g, c->st) != cudaSuccess) return -1;
    return cudaStreamSynchronize(c->st) == cudaSuccess ? 0 : -1;
}

}  // namespace

extern "C" {

PamDepth* pam_depth_create(int w, int h) {
    PamDepth* c = new PamDepth();
    c->w = w, c->h = h, c->n = w * h, c->nr = (w * h + 3) / 4;
    if (cudaStreamCreateWithFlags(&c->st, cudaStreamNonBlocking) != cudaSuccess) {
        delete c;
        return nullptr;
    }
    c->h_d = (float*)pam_host_alloc(size_t(c->n) * 4);
    c->h_out = (uint16_t*)pam_host_alloc(size_t(c->n) * 2);
    c->hp = (AP*)pam_host_alloc(sizeof(AP));
    c->h_al = (int*)pam_host_alloc(sizeof(int));
    if (!c->h_d || !c->h_out || !c->hp || !c->h_al) {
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
    cub::DeviceRadixSort::SortKeys(nullptr, c->tmp_n, c->key, c->key_s, c->nr, 0, 64, c->st);
    cudaMalloc(&c->tmp, c->tmp_n);
    return c;
}

// 고정 호스트 버퍼: 모델 깊이(m) · 결과 깊이(mm)
float* pam_depth_model(PamDepth* c) { return c->h_d; }
uint16_t* pam_depth_out(PamDepth* c) { return c->h_out; }

// 한 장: mode = 맞춤 방식, cam r(9) p(3), k = (f, fy, cx, cy), desk_z.
int pam_depth_run(PamDepth* c, int mode, const double* r, const double* p, const double* k, double desk_z) {
    AP* P = c->hp;
    memcpy(P->r, r, 72);
    memcpy(P->p, p, 24);
    P->f = k[0], P->fy = k[1], P->cx = k[2], P->cy = k[3], P->desk_z = desk_z, P->mode = mode;
    return launch(c);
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
    if (c->g) cudaGraphExecDestroy(c->g);
    cudaFreeHost(c->h_d);
    cudaFreeHost(c->h_out);
    cudaFreeHost(c->hp);
    cudaFreeHost(c->h_al);
    void* ds[] = {c->dp, c->ds, c->din, c->dout, c->key, c->key_s, c->tmp};
    for (void* q : ds) cudaFree(q);
    cudaStreamDestroy(c->st);
    delete c;
}

}  // extern "C"
