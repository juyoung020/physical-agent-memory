// 마스크 풀링(SigLIP2 MAP 머리, fp32): RADIO siglip2-g 패치 머리 출력(장치) → 마스크마다 SigLIP2-giant 사진 벡터.
// 탐침 질의 하나라 키 투영은 머리마다 벡터 하나로 접혀 있다(kq [NH][D], 호스트가 만듦): 로짓 L[t][h] = kq[h] · x_t.
// 마스크 m · 머리 h 마다 무게 a_t = 덮인 몫 · exp(L - 최대) 로 가중 평균 X[m][h] → 값 투영(머리 h 줄) → 출력 투영 → LN → fc1 → GELU(tanh) → fc2, 잔차.
// 길이 1 맞추기는 호스트가. 식 · 순서는 pipeline embed::region::Map::pool 과 같다(합 차례만 다름).
#include <cuda_runtime.h>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int D = 1536, NH = 16, HD = D / NH, FF = 6144;
constexpr int T = 32;  // GEMM 칸

// 로짓: 패치 하나 = 블록 하나, 머리마다 워프 하나
__global__ void k_logits(const float* __restrict__ x, const float* __restrict__ kq, int np, float* __restrict__ L) {
    const int t = blockIdx.x, h = threadIdx.x / 32, ln = threadIdx.x % 32;
    if (t >= np) return;
    const float* xr = x + size_t(t) * D;
    const float* q = kq + size_t(h) * D;
    float s = 0.f;
    for (int k = ln; k < D; k += 32) s += xr[k] * q[k];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (ln == 0) L[size_t(t) * NH + h] = s;
}

// 마스크 m · 머리 h 마다 가중 평균 X[m][h][D]: 블록 하나, 스레드마다 D / 256 칸
__global__ void k_mean(const float* __restrict__ x, const float* __restrict__ L, const int* __restrict__ off, const int* __restrict__ idx,
                       const float* __restrict__ cw, float* __restrict__ X) {
    const int m = blockIdx.x, h = blockIdx.y;
    const int a = off[m], b = off[m + 1];
    __shared__ float red[256];
    __shared__ float mx, z;
    float v = -INFINITY;
    for (int i = a + threadIdx.x; i < b; i += blockDim.x) v = fmaxf(v, L[size_t(idx[i]) * NH + h]);
    red[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
        __syncthreads();
    }
    if (threadIdx.x == 0) mx = red[0];
    __syncthreads();
    float zz = 0.f;
    for (int i = a + threadIdx.x; i < b; i += blockDim.x) zz += cw[i] * expf(L[size_t(idx[i]) * NH + h] - mx);
    red[threadIdx.x] = zz;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) z = red[0];
    __syncthreads();
    float acc[D / 256];
    for (int j = 0; j < D / 256; ++j) acc[j] = 0.f;
    for (int i = a; i < b; ++i) {
        const int p = idx[i];
        const float w = cw[i] * expf(L[size_t(p) * NH + h] - mx);
        const float* xr = x + size_t(p) * D;
        for (int j = 0; j < D / 256; ++j) acc[j] += w * xr[threadIdx.x + j * 256];
    }
    float* o = X + (size_t(m) * NH + h) * D;
    for (int j = 0; j < D / 256; ++j) o[threadIdx.x + j * 256] = z > 0.f ? acc[j] / z : 0.f;
}

// C[m][n] = A(m, n) · W[n] + b[n] (W [N][K] 행 우선). hd > 0 이면 A(m, n) = A + m·lda + (n / hd)·K (머리마다 다른 입력), 아니면 A + m·lda.
// gelu 면 GELU(tanh). T × T 칸, K 를 T 씩
__global__ void k_gemm(const float* __restrict__ A, int lda, int hd, const float* __restrict__ W, const float* __restrict__ b, float* __restrict__ C,
                       int M, int N, int K, int gelu) {
    __shared__ float sa[T][T + 1], sw[T][T + 1];
    const int tx = threadIdx.x % T, ty = threadIdx.x / T;  // 블록 T × 8 스레드, 스레드마다 4 줄
    const int m0 = blockIdx.y * T, n0 = blockIdx.x * T;
    const float* Ab = A + (hd > 0 ? size_t(n0 / hd) * K : 0);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k0 = 0; k0 < K; k0 += T) {
        for (int r = ty; r < T; r += 8) {
            const int m = m0 + r, n = n0 + r, k = k0 + tx;
            sa[r][tx] = (m < M && k < K) ? Ab[size_t(m) * lda + k] : 0.f;
            sw[r][tx] = (n < N && k < K) ? W[size_t(n) * K + k] : 0.f;
        }
        __syncthreads();
        for (int kk = 0; kk < T; ++kk) {
            const float w = sw[tx][kk];
            for (int q = 0; q < 4; ++q) acc[q] += sa[ty + q * 8][kk] * w;
        }
        __syncthreads();
    }
    const int n = n0 + tx;
    if (n >= N) return;
    for (int q = 0; q < 4; ++q) {
        const int m = m0 + ty + q * 8;
        if (m >= M) continue;
        float v = acc[q] + b[n];
        if (gelu) v = 0.5f * v * (1.f + tanhf(0.7978846f * (v + 0.044715f * v * v * v)));
        C[size_t(m) * N + n] = v;
    }
}

// 줄마다 LayerNorm(eps 1e-6): y = (x - μ) / σ · g + b
__global__ void k_ln(const float* __restrict__ x, const float* __restrict__ g, const float* __restrict__ b, float* __restrict__ y) {
    const int m = blockIdx.x;
    const float* xr = x + size_t(m) * D;
    __shared__ float red[256];
    __shared__ float mu, rs;
    float s = 0.f;
    for (int k = threadIdx.x; k < D; k += 256) s += xr[k];
    red[threadIdx.x] = s;
    __syncthreads();
    for (int t = 128; t > 0; t >>= 1) {
        if (threadIdx.x < t) red[threadIdx.x] += red[threadIdx.x + t];
        __syncthreads();
    }
    if (threadIdx.x == 0) mu = red[0] / D;
    __syncthreads();
    s = 0.f;
    for (int k = threadIdx.x; k < D; k += 256) s += (xr[k] - mu) * (xr[k] - mu);
    red[threadIdx.x] = s;
    __syncthreads();
    for (int t = 128; t > 0; t >>= 1) {
        if (threadIdx.x < t) red[threadIdx.x] += red[threadIdx.x + t];
        __syncthreads();
    }
    if (threadIdx.x == 0) rs = 1.f / sqrtf(red[0] / D + 1e-6f);
    __syncthreads();
    for (int k = threadIdx.x; k < D; k += 256) y[size_t(m) * D + k] = (xr[k] - mu) * rs * g[k] + b[k];
}

__global__ void k_add(float* __restrict__ y, const float* __restrict__ o, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += o[i];
}

}  // namespace

struct PamSig {
    float *kq, *wv, *bv, *wo, *bo, *lnw, *lnb, *w1, *b1, *w2, *b2;
    float *L = nullptr, *X = nullptr, *att = nullptr, *o = nullptr, *n = nullptr, *h = nullptr, *y = nullptr, *cw = nullptr;
    int *off = nullptr, *idx = nullptr;
    int cap_np = 0, cap_m = 0, cap_i = 0;
    cudaStream_t st;
    std::string err;
};

namespace {
float* up(const float* h, size_t n) {
    float* d = nullptr;
    if (cudaMalloc(&d, n * 4) != cudaSuccess) return nullptr;
    cudaMemcpy(d, h, n * 4, cudaMemcpyHostToDevice);
    return d;
}
// 장치 자리를 n 바이트로 다시 잡는다. 못 잡으면 비워 둔다(풀린 주소를 들고 있지 않게)
template <class P>
bool renew(P*& p, size_t n) {
    if (p) cudaFree(p);
    p = nullptr;
    if (cudaMalloc(&p, n) == cudaSuccess) return true;
    p = nullptr;
    return false;
}
// 자리가 need 보다 작으면 다시 잡는다(all: 이 자리를 쓰는 버퍼를 모두 renew). 하나라도 못 잡으면 cap = 0 이라 다음 장면이 처음부터 다시 잡는다
template <class F>
bool grow(int& cap, int need, F all) {
    if (need <= cap) return true;
    cap = 0;
    if (!all(size_t(need))) return false;
    cap = need;
    return true;
}
int fail(PamSig* s, const char* m) {
    s->err = m;
    return 1;
}
}  // namespace

extern "C" {

// 가중치(호스트 f32): kq [NH][D] · wv [D][D] · bv [D] · wo [D][D] · bo · lnw · lnb [D] · w1 [FF][D] · b1 [FF] · w2 [D][FF] · b2 [D]. 실패면 null
PamSig* pam_sig_create(const float* kq, const float* wv, const float* bv, const float* wo, const float* bo, const float* lnw, const float* lnb,
                       const float* w1, const float* b1, const float* w2, const float* b2) {
    auto* s = new PamSig();
    s->kq = up(kq, size_t(NH) * D), s->wv = up(wv, size_t(D) * D), s->bv = up(bv, D), s->wo = up(wo, size_t(D) * D), s->bo = up(bo, D);
    s->lnw = up(lnw, D), s->lnb = up(lnb, D), s->w1 = up(w1, size_t(FF) * D), s->b1 = up(b1, FF), s->w2 = up(w2, size_t(D) * FF), s->b2 = up(b2, D);
    if (!s->kq || !s->wv || !s->bv || !s->wo || !s->bo || !s->lnw || !s->lnb || !s->w1 || !s->b1 || !s->w2 || !s->b2 || cudaStreamCreate(&s->st) != cudaSuccess) {
        delete s;
        return nullptr;
    }
    return s;
}

const char* pam_sig_error(PamSig* s) { return s->err.c_str(); }

// x = 장치 패치 특징 [np][D](RADIO siglip2-g 머리 출력). 마스크 M 개: 패치 목록 idx[off[m] .. off[m+1]) · 덮인 몫 cw(빈 마스크 없음).
// out(호스트) [M][D] = 잔차까지(길이 1 전)
int pam_sig_run(PamSig* s, const float* x, int np, int M, const int* off, const int* idx, const float* cw, float* out) {
    if (M <= 0) return 0;
    const int ni = off[M];
    const bool room = grow(s->cap_np, np, [&](size_t n) { return renew(s->L, n * NH * 4); }) &&
        grow(s->cap_m, M, [&](size_t n) {
            return renew(s->X, n * NH * D * 4) && renew(s->att, n * D * 4) && renew(s->o, n * D * 4) && renew(s->n, n * D * 4) && renew(s->h, n * FF * 4) &&
                renew(s->y, n * D * 4) && renew(s->off, (n + 1) * 4);
        }) &&
        grow(s->cap_i, ni, [&](size_t n) { return renew(s->idx, n * 4) && renew(s->cw, n * 4); });
    if (!room) return fail(s, "out of GPU memory");
    cudaMemcpyAsync(s->off, off, size_t(M + 1) * 4, cudaMemcpyHostToDevice, s->st);
    cudaMemcpyAsync(s->idx, idx, size_t(ni) * 4, cudaMemcpyHostToDevice, s->st);
    cudaMemcpyAsync(s->cw, cw, size_t(ni) * 4, cudaMemcpyHostToDevice, s->st);
    k_logits<<<np, NH * 32, 0, s->st>>>(x, s->kq, np, s->L);
    k_mean<<<dim3(M, NH), 256, 0, s->st>>>(x, s->L, s->off, s->idx, s->cw, s->X);
    const dim3 blk(T * 8);
    // 값 투영: 줄 n 은 머리 n / HD 의 평균에 곱함(입력 줄 간격 NH · D)
    k_gemm<<<dim3((D + T - 1) / T, (M + T - 1) / T), blk, 0, s->st>>>(s->X, NH * D, HD, s->wv, s->bv, s->att, M, D, D, 0);
    k_gemm<<<dim3((D + T - 1) / T, (M + T - 1) / T), blk, 0, s->st>>>(s->att, D, 0, s->wo, s->bo, s->o, M, D, D, 0);
    k_ln<<<M, 256, 0, s->st>>>(s->o, s->lnw, s->lnb, s->n);
    k_gemm<<<dim3((FF + T - 1) / T, (M + T - 1) / T), blk, 0, s->st>>>(s->n, D, 0, s->w1, s->b1, s->h, M, FF, D, 1);
    k_gemm<<<dim3((D + T - 1) / T, (M + T - 1) / T), blk, 0, s->st>>>(s->h, FF, 0, s->w2, s->b2, s->y, M, D, FF, 0);
    k_add<<<(M * D + 255) / 256, 256, 0, s->st>>>(s->y, s->o, M * D);
    cudaMemcpyAsync(out, s->y, size_t(M) * D * 4, cudaMemcpyDeviceToHost, s->st);
    if (cudaStreamSynchronize(s->st) != cudaSuccess) return fail(s, cudaGetErrorString(cudaGetLastError()));
    return 0;
}

void pam_sig_destroy(PamSig* s) {
    if (!s) return;
    cudaStreamSynchronize(s->st);
    for (float* p : {s->kq, s->wv, s->bv, s->wo, s->bo, s->lnw, s->lnb, s->w1, s->b1, s->w2, s->b2, s->L, s->X, s->att, s->o, s->n, s->h, s->y, s->cw}) {
        if (p) cudaFree(p);
    }
    if (s->off) cudaFree(s->off);
    if (s->idx) cudaFree(s->idx);
    cudaStreamDestroy(s->st);
    delete s;
}

}  // extern "C"
