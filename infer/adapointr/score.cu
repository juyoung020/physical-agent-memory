// 완성 가설 채점(AdaPoinTr 공급자): 가설 h = (물체 o, 정준 → 세계 s·M, t). 모델 출력 y[h] 를 세계로 옮겨
//   fit[h]  = 관측 점마다 가장 가까운 완성 점까지 거리의 평균(m)
//   viol[h] = 완성 점 중 본 빈 곳(어느 시점의 잰 깊이 d 보다 margin + mrel·d 넘게 카메라 쪽) 또는 책상 아래(margin 넘게)인 비율
// 점수는 부른 쪽이 1000·fit + 40·viol 로(shape-complete eval 과 같은 식).
#include <cfloat>
#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr int NOUT = 16384;

// y [H][NOUT][3] → yw [H][NOUT][3](세계)
__global__ void k_to_world(const float* __restrict__ y, const float* __restrict__ xf, float* __restrict__ yw, int H) {
    const int64_t e = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= (int64_t)H * NOUT) return;
    const int h = int(e / NOUT);
    const float* a = xf + h * 12;
    const float x = y[e * 3], yy = y[e * 3 + 1], z = y[e * 3 + 2];
    yw[e * 3] = a[0] * x + a[1] * yy + a[2] * z + a[9];
    yw[e * 3 + 1] = a[3] * x + a[4] * yy + a[5] * z + a[10];
    yw[e * 3 + 2] = a[6] * x + a[7] * yy + a[8] * z + a[11];
}

// 블록 = 가설 하나 × 관측 점 128 개(스레드마다 하나), 완성 점을 1024 개씩 공유 메모리로. 결과는 가설마다 합(원자 더하기)
__global__ void __launch_bounds__(128) k_fit(const float* __restrict__ yw, const float* __restrict__ obs, const int* __restrict__ nobs,
                                             const int* __restrict__ hobj, int maxobs, float* __restrict__ fit) {
    __shared__ float sp[1024][3];
    const int h = blockIdx.y, o = hobj[h], n = nobs[o];
    const int i = blockIdx.x * 128 + threadIdx.x;
    if (blockIdx.x * 128 >= n) return;
    const bool ok = i < n;
    float px = 0, py = 0, pz = 0;
    if (ok) {
        const float* p = obs + ((int64_t)o * maxobs + i) * 3;
        px = p[0];
        py = p[1];
        pz = p[2];
    }
    float best = FLT_MAX;
    const float* yb = yw + (int64_t)h * NOUT * 3;
    for (int j0 = 0; j0 < NOUT; j0 += 1024) {
        __syncthreads();
        for (int e = threadIdx.x; e < 1024 * 3; e += 128) sp[e / 3][e % 3] = yb[(int64_t)j0 * 3 + e];
        __syncthreads();
#pragma unroll 8
        for (int j = 0; j < 1024; ++j) {
            const float dx = sp[j][0] - px, dy = sp[j][1] - py, dz = sp[j][2] - pz;
            best = fminf(best, dx * dx + dy * dy + dz * dz);
        }
    }
    float v = ok ? sqrtf(best) : 0.f;
    for (int s = 16; s; s >>= 1) v += __shfl_xor_sync(0xffffffff, v, s);
    if ((threadIdx.x & 31) == 0) atomicAdd(&fit[h], v / n);
}

// 시점 v: [0..9) 세계 → 카메라 회전(행 우선, 카메라 = R (p − c)), [9..12) 카메라 중심 c, [12..16) fx fy cx cy(깊이 칸 기준), 깊이 [dh][dw] m(0 = 없음)
__global__ void k_viol(const float* __restrict__ yw, const int* __restrict__ hobj, const int* __restrict__ ov, const float* __restrict__ vp,
                       const float* __restrict__ depth, int dw, int dh, float desk_z, float margin, float mrel, int H, float* __restrict__ viol,
                       uint8_t* __restrict__ bad) {
    const int64_t e = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    float v = 0.f;
    if (e < (int64_t)H * NOUT) {
        const int h = int(e / NOUT), o = hobj[h];
        const float x = yw[e * 3], y = yw[e * 3 + 1], z = yw[e * 3 + 2];
        bool b = z < desk_z - margin;
        for (int k = ov[o * 2]; k < ov[o * 2 + 1] && !b; ++k) {
            const float* p = vp + k * 16;
            const float dx = x - p[9], dy = y - p[10], dz = z - p[11];
            const float cx = p[0] * dx + p[1] * dy + p[2] * dz;
            const float cy = p[3] * dx + p[4] * dy + p[5] * dz;
            const float cz = p[6] * dx + p[7] * dy + p[8] * dz;
            if (cz <= 0.01f) continue;
            const int u = __float2int_rn(p[12] * cx / cz + p[14]), w = __float2int_rn(p[13] * cy / cz + p[15]);
            if (u < 0 || w < 0 || u >= dw || w >= dh) continue;
            const float d = depth[((int64_t)k * dh + w) * dw + u];
            if (d > 0.f && cz < d - margin - mrel * d) b = true;
        }
        v = b ? 1.f : 0.f;
        if (bad) bad[e] = b;
    }
    for (int s = 16; s; s >>= 1) v += __shfl_xor_sync(0xffffffff, v, s);
    if ((threadIdx.x & 31) == 0 && e < (int64_t)H * NOUT && v > 0.f) atomicAdd(&viol[e / NOUT], v / NOUT);
}

}  // namespace

extern "C" {

struct PiScore {
    int max_h, max_o, max_obs, max_v, dw, dh;
    float *yw = nullptr, *xf = nullptr, *obs = nullptr, *vp = nullptr, *depth = nullptr, *out = nullptr;
    int *nobs = nullptr, *hobj = nullptr, *ov = nullptr;
    uint8_t* bad = nullptr;
};

PiScore* pi_score_create(int max_h, int max_o, int max_obs, int max_v, int dw, int dh) {
    auto* s = new PiScore{max_h, max_o, max_obs, max_v, dw, dh};
    bool ok = cudaMalloc(&s->yw, sizeof(float) * max_h * NOUT * 3) == cudaSuccess && cudaMalloc(&s->xf, sizeof(float) * max_h * 12) == cudaSuccess &&
              cudaMalloc(&s->obs, sizeof(float) * max_o * max_obs * 3) == cudaSuccess && cudaMalloc(&s->vp, sizeof(float) * max_v * 16) == cudaSuccess &&
              cudaMalloc(&s->depth, sizeof(float) * max_v * dw * dh) == cudaSuccess && cudaMalloc(&s->out, sizeof(float) * max_h * 2) == cudaSuccess &&
              cudaMalloc(&s->nobs, sizeof(int) * max_o) == cudaSuccess && cudaMalloc(&s->hobj, sizeof(int) * max_h) == cudaSuccess &&
              cudaMalloc(&s->ov, sizeof(int) * max_o * 2) == cudaSuccess && cudaMalloc(&s->bad, max_h * NOUT) == cudaSuccess;
    if (!ok) {
        delete s;
        return nullptr;
    }
    return s;
}

// 시점 깊이 · 자세(물체마다 한 번 올림). 이어진 순서로 views 번째부터 n 개
void pi_score_views(PiScore* s, void* stream, int at, int n, const float* vp, const float* depth) {
    auto st = (cudaStream_t)stream;
    cudaMemcpyAsync(s->vp + at * 16, vp, sizeof(float) * 16 * n, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(s->depth + (int64_t)at * s->dw * s->dh, depth, sizeof(float) * n * s->dw * s->dh, cudaMemcpyHostToDevice, st);
}

// 채점: y(장치) 의 가설 H 개. 입력은 고정 메모리에서 비동기로 올리고 결과 out_host [H][2](fit, viol)도 비동기로 내림. 부른 쪽이 스트림을 기다림
void pi_score_run(PiScore* s, void* stream, const float* y, int H, const float* xf, const int* hobj, int O, const float* obs, const int* nobs,
                  const int* ov, float desk_z, float margin, float mrel, float* out_host) {
    auto st = (cudaStream_t)stream;
    cudaMemcpyAsync(s->xf, xf, sizeof(float) * 12 * H, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(s->hobj, hobj, sizeof(int) * H, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(s->obs, obs, sizeof(float) * 3 * O * s->max_obs, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(s->nobs, nobs, sizeof(int) * O, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(s->ov, ov, sizeof(int) * 2 * O, cudaMemcpyHostToDevice, st);
    cudaMemsetAsync(s->out, 0, sizeof(float) * 2 * H, st);
    const int64_t n = (int64_t)H * NOUT;
    k_to_world<<<int((n + 255) / 256), 256, 0, st>>>(y, s->xf, s->yw, H);
    dim3 g((s->max_obs + 127) / 128, H);
    k_fit<<<g, 128, 0, st>>>(s->yw, s->obs, s->nobs, s->hobj, s->max_obs, s->out);
    k_viol<<<int((n + 255) / 256), 256, 0, st>>>(s->yw, s->hobj, s->ov, s->vp, s->depth, s->dw, s->dh, desk_z, margin, mrel, H, s->out + H, s->bad);
    cudaMemcpyAsync(out_host, s->out, sizeof(float) * 2 * H, cudaMemcpyDeviceToHost, st);
}

// 고른 가설 h 의 세계 점과 빈 곳 표시를 내림(비동기)
void pi_score_take(PiScore* s, void* stream, int h, float* pts_host, uint8_t* bad_host) {
    auto st = (cudaStream_t)stream;
    cudaMemcpyAsync(pts_host, s->yw + (int64_t)h * NOUT * 3, sizeof(float) * NOUT * 3, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(bad_host, s->bad + (int64_t)h * NOUT, NOUT, cudaMemcpyDeviceToHost, st);
}

void pi_score_destroy(PiScore* s) {
    if (!s) return;
    for (void* p : {(void*)s->yw, (void*)s->xf, (void*)s->obs, (void*)s->vp, (void*)s->depth, (void*)s->out, (void*)s->nobs, (void*)s->hobj, (void*)s->ov,
                    (void*)s->bad})
        cudaFree(p);
    delete s;
}

// 고정(pinned) 호스트 메모리 · 복사 · 기다리기
void* pi_host_alloc(size_t bytes) {
    void* p = nullptr;
    return cudaHostAlloc(&p, bytes, cudaHostAllocDefault) == cudaSuccess ? p : nullptr;
}
void pi_host_free(void* p) { cudaFreeHost(p); }
int pi_h2d(void* dst, const void* src, size_t bytes, void* stream) {
    return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, (cudaStream_t)stream) == cudaSuccess;
}
int pi_d2h(void* dst, const void* src, size_t bytes, void* stream) {
    return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, (cudaStream_t)stream) == cudaSuccess;
}
int pi_sync(void* stream) { return cudaStreamSynchronize((cudaStream_t)stream) == cudaSuccess; }
const char* pi_last_error() { return cudaGetErrorString(cudaGetLastError()); }
// 이 프로세스가 본 장치 메모리(MB): 전체 사용 = total − free
void pi_mem(double* used_mb, double* total_mb) {
    size_t f = 0, t = 0;
    cudaMemGetInfo(&f, &t);
    *used_mb = double(t - f) / 1048576.0;
    *total_mb = double(t) / 1048576.0;
}

}  // extern "C"
