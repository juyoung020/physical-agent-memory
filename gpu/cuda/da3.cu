// Depth Anything 3(any-view, ViT-L) 깊이 추론: 여러 장(지난 사진들) + 카메라 자세 조건 → 기준 장(0 번)의 깊이.
// 가중치는 safetensors 를 Rust 가 읽어 넘긴다(gpu/src/da3.rs). 구조는 DA3 원본(depth_anything_3/model) 그대로:
//
// - 카메라 인코더: 자세 부호(이동 3 · 사원수 4 · 시야각 2) → MLP → 블록 4 개(장 사이 주의) → 장마다 카메라 토큰 하나
// - 등뼈: DINOv2 ViT-L/14(24 층). 8 층부터 홀수 층은 모든 장의 토큰을 한꺼번에 보는 전역 주의, 짝수 층은 장마다(지역) 주의,
//   QK LayerNorm · 2D RoPE(지역 = 패치 격자 위치, 전역 = 상수 위치). 8 층에서 장마다 cls 자리를 카메라 토큰으로 바꾼다.
// - 머리: 11 · 15 · 19 · 23 층 출력(지역 + 정규화한 전역 이어붙임, 2048) → DPT(주 머리만, 보조 광선 머리 뺌) → exp → 깊이.
//   머리는 장마다 따로라 기준 장 하나만 계산한다.
//
// 활성값 fp16(NHWC), 잔차 흐름 · LayerNorm 통계 · softmax · 출력은 fp32. 처리 크기는 DA3 기본(긴 변 504): 640 × 480 → 504 × 378.
// 사진 → 패치 행은 장을 기록할 때 한 번(링 칸), 깊이 한 번은 칸 번호 목록 + 자세 부호만 받는다.
// 앞 8 층은 장마다 따로(지역 주의만, 자세와 무관)라 칸마다 한 번 계산해 두고(early) 다음 깊이부터 다시 쓴다.
// 마지막 층(전역)은 기준 장 행만 출력한다(다른 장은 키 · 값만 쓰인다). 결과는 모든 장을 매번 다 돌린 것과 비트까지 같다.
#include <cmath>
#include <cstring>
#include <algorithm>
#include <map>
#include <string>
#include <vector>

#include "gemm.cuh"

using namespace pam;

namespace {

constexpr int C0 = 1024, HEADS = 16, MLP = 4096, PK = 592, DEPTH = 24;
constexpr int IW = 504, IH = 378, PW = 36, PH = 27, NP = PW * PH, T = NP + 1;
constexpr int MAXV = 8, ALT = 8, FEAT = 256;
const int OUTL[4] = {11, 15, 19, 23};
const int OC[4] = {256, 512, 1024, 1024};
// 머리 단 크기(패치 격자 27 × 36 기준 ×4, ×2, ×1, /2)
const int LH[4] = {108, 54, 27, 14}, LW[4] = {144, 72, 36, 18};
constexpr int H1 = 216, W1 = 288;  // refinenet1 출력

constexpr int kT = 256;
inline unsigned nb(int64_t n) { return unsigned((n + kT - 1) / kT); }

__device__ __forceinline__ float h2f(half x) { return __half2float(x); }

__device__ __forceinline__ float block_sum(float v, float* sh) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < int(blockDim.x >> 5); ++i) t += sh[i];
    return t;
}

// cv2 INTER_AREA(축소) 탭: 출력 칸마다 원본 칸 3 개까지(색인 · 무게)
void area_tab(int ssize, int dsize, std::vector<int>& idx, std::vector<float>& wt) {
    const double scale = double(ssize) / dsize;
    idx.assign(size_t(dsize) * 3, 0);
    wt.assign(size_t(dsize) * 3, 0.f);
    for (int dx = 0; dx < dsize; ++dx) {
        const double fsx1 = dx * scale, fsx2 = fsx1 + scale;
        const double cell = std::min(scale, ssize - fsx1);
        int sx1 = int(std::ceil(fsx1)), sx2 = int(std::floor(fsx2));
        sx2 = std::min(sx2, ssize - 1);
        sx1 = std::min(sx1, sx2);
        int k = 0;
        auto put = [&](int s, double a) {
            if (k < 3) idx[dx * 3 + k] = s, wt[dx * 3 + k] = float(a), ++k;
        };
        if (sx1 - fsx1 > 1e-3) put(sx1 - 1, (sx1 - fsx1) / cell);
        for (int sx = sx1; sx < sx2; ++sx) put(sx, 1.0 / cell);
        if (fsx2 - sx2 > 1e-3) put(sx2, std::min(std::min(fsx2 - sx2, 1.0), cell) / cell);
    }
}

// 사진(u8 HWC, w × h) → INTER_AREA 504 × 378(u8 로 반올림) → ImageNet 정규화 → 14×14 패치 행 [NP][592]
__global__ void k_patches(const uint8_t* rgb, int w, const int* iy, const float* wy, const int* ix, const float* wx, half* y) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= int64_t(NP) * PK) return;
    const int col = int(i % PK);
    const int p = int(i / PK);
    if (col >= 588) {
        y[i] = __float2half_rn(0.f);
        return;
    }
    const int c = col % 3, kk = col / 3, ky = kk / 14, kx = kk % 14;
    const int Y = (p / PW) * 14 + ky, X = (p % PW) * 14 + kx;
    float v = 0.f;
    for (int a = 0; a < 3; ++a) {
        const float ga = wy[Y * 3 + a];
        if (ga == 0.f) continue;
        float row = 0.f;
        for (int b = 0; b < 3; ++b) row += wx[X * 3 + b] * float(rgb[(iy[Y * 3 + a] * w + ix[X * 3 + b]) * 3 + c]);
        v += ga * row;
    }
    v = fminf(fmaxf(rintf(v), 0.f), 255.f) * (1.f / 255.f);
    const float mean[3] = {0.485f, 0.456f, 0.406f}, stdv[3] = {0.229f, 0.224f, 0.225f};
    y[i] = __float2half_rn((v - mean[c]) / stdv[c]);
}

// 장(토큰 tv 개) V 개: 토큰 0 = cls + 위치 0, 나머지(패치 GEMM 결과 + bias)에 위치를 더한다
__global__ void k_pos(float* x, const float* cls, const float* pos, int V, int tv) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= int64_t(V) * tv * C0) return;
    const int64_t r = i % (int64_t(tv) * C0);
    x[i] = (r < C0 ? cls[r] : x[i]) + pos[r];
}

__global__ void k_f2h(const float* a, half* b, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = __float2half_rn(a[i]);
}

// 장마다 토큰 0 을 카메라 토큰으로
__global__ void k_camtok(float* x, const float* cam, int V) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= V * C0) return;
    x[int64_t(i / C0) * T * C0 + i % C0] = cam[i];
}

// LayerNorm(행마다 블록 하나, 길이 C): fp32 → fp16(ldy 간격) 또는 fp32
__global__ void k_ln(const float* x, int C, half* yh, float* yf, int ldy, const float* g, const float* b, float eps) {
    __shared__ float sh[32];
    const float* a = x + int64_t(blockIdx.x) * C;
    float s = 0.f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) s += a[i];
    const float mean = block_sum(s, sh) / C;
    float v = 0.f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        const float d = a[i] - mean;
        v += d * d;
    }
    const float rstd = rsqrtf(block_sum(v, sh) / C + eps);
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        const float o = (a[i] - mean) * rstd * g[i] + b[i];
        if (yh) yh[int64_t(blockIdx.x) * ldy + i] = __float2half_rn(o);
        else yf[int64_t(blockIdx.x) * ldy + i] = o;
    }
}

// qkv [NT][3·C](bias 포함) → Q, K, V [머리][NT][64]. 한 워프 = (토큰, 머리, q|k|v), 줄마다 2 개.
// qg 가 있으면 q · k 를 머리 차원 LayerNorm(eps 1e-5), rope = 1(지역: 패치 격자 + 1) · 2(전역: 패치 (1, 1)), 토큰 0 은 (0, 0)
__global__ void k_qkv(const half* qkv, int NT, int rope, const float* qg, const float* qb, const float* kg, const float* kb, half* Q, half* K, half* V) {
    const int64_t wid = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid >= int64_t(NT) * HEADS * 3) return;
    const int which = int(wid % 3), h = int((wid / 3) % HEADS);
    const int64_t t = wid / 3 / HEADS;
    const half2 s = reinterpret_cast<const half2*>(qkv + t * 3 * C0 + which * C0 + h * 64)[lane];
    float a = __low2float(s), b = __high2float(s);
    if (which < 2 && qg) {
        float m = a + b;
        for (int o = 16; o; o >>= 1) m += __shfl_xor_sync(0xffffffffu, m, o);
        m *= (1.f / 64.f);
        float v = (a - m) * (a - m) + (b - m) * (b - m);
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        const float r = rsqrtf(v * (1.f / 64.f) + 1e-5f);
        const float* g = which == 0 ? qg : kg;
        const float* bb = which == 0 ? qb : kb;
        a = (a - m) * r * g[2 * lane] + bb[2 * lane];
        b = (b - m) * r * g[2 * lane + 1] + bb[2 * lane + 1];
    }
    if (which < 2 && rope) {
        const int tt = int(t % T);
        int py = 0, px = 0;
        if (tt > 0) {
            if (rope == 1) py = (tt - 1) / PW + 1, px = (tt - 1) % PW + 1;
            else py = 1, px = 1;
        }
        const int d0 = 2 * lane;
        const float pos = float(d0 < 32 ? py : px);
        const int j0 = d0 % 16, j1 = (d0 + 1) % 16;
        const float f0 = 1.f / powf(100.f, float(2 * j0) / 32.f), f1 = 1.f / powf(100.f, float(2 * j1) / 32.f);
        const float a0 = pos * f0, a1 = pos * f1;
        const float pa = __shfl_xor_sync(0xffffffffu, a, 8), pb = __shfl_xor_sync(0xffffffffu, b, 8);
        const float sg = (d0 % 32) < 16 ? -1.f : 1.f;
        a = a * cosf(a0) + sg * pa * sinf(a0);
        b = b * cosf(a1) + sg * pb * sinf(a1);
    }
    half* d = (which == 0 ? Q : which == 1 ? K : V) + (int64_t(h) * NT + t) * 64;
    reinterpret_cast<half2*>(d)[lane] = __floats2half2_rn(a, b);
}

// ---- 융합 주의(FA2 식, mma.sync, 머리 차원 64): 블록 = 128 질의 × 머리 하나 × 묶음 하나(blockIdx.z).
// 묶음 z 는 행 [z·N, (z+1)·N) 끼리만 본다(지역 = 장마다, 전역 = 묶음 하나에 N = 모든 토큰). 질의는 묶음 앞 nq 행만
constexpr int FQ = 128, FKV = 64, FLD = 72, FW = 8;
__device__ __forceinline__ uint32_t s_u32(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cpa16(void* s, const void* g, bool pred) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s_u32(s)), "l"(g), "r"(pred ? 16 : 0));
}
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s_u32(p)));
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s_u32(p)));
}
__device__ __forceinline__ void mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack2(float a, float b) {
    half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}

__global__ void __launch_bounds__(FW * 32) k_flash(const half* __restrict__ Q, const half* __restrict__ K, const half* __restrict__ V,
                                                   half* __restrict__ O, int NT, int N, int nq, float sl2) {
    extern __shared__ __align__(16) unsigned char smraw[];
    half* sQ = reinterpret_cast<half*>(smraw);
    half* sK = sQ + FQ * FLD;
    half* sV = sK + 2 * FKV * FLD;
    const int h = blockIdx.y, q0 = blockIdx.x * FQ;
    const int64_t base = int64_t(blockIdx.z) * N;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const half* Qb = Q + (int64_t(h) * NT + base) * 64;
    const half* Kb = K + (int64_t(h) * NT + base) * 64;
    const half* Vb = V + (int64_t(h) * NT + base) * 64;
    for (int i = tid; i < FQ * 8; i += FW * 32) {
        const int r = i >> 3, c = (i & 7) * 8;
        const bool ok = q0 + r < nq;
        cpa16(sQ + r * FLD + c, ok ? Qb + int64_t(q0 + r) * 64 + c : Qb, ok);
    }
    auto load_kv = [&](int buf, int k0) {
        for (int i = tid; i < FKV * 8; i += FW * 32) {
            const int r = i >> 3, c = (i & 7) * 8;
            const bool ok = k0 + r < N;
            cpa16(sK + (buf * FKV + r) * FLD + c, ok ? Kb + int64_t(k0 + r) * 64 + c : Kb, ok);
            cpa16(sV + (buf * FKV + r) * FLD + c, ok ? Vb + int64_t(k0 + r) * 64 + c : Vb, ok);
        }
    };
    load_kv(0, 0);
    asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
    uint32_t qf[4][4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) ldsm4(qf[kk], sQ + (w * 16 + (lane & 15)) * FLD + kk * 16 + (lane >> 4) * 8);
    float o[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float mrow[2] = {-INFINITY, -INFINITY}, lrow[2] = {0.f, 0.f};
    const int nt = (N + FKV - 1) / FKV;
    for (int t = 0; t < nt; ++t) {
        const int buf = t & 1;
        if (t + 1 < nt) load_kv(buf ^ 1, (t + 1) * FKV);
        asm volatile("cp.async.commit_group;\n" ::);
        const half* k = sK + buf * FKV * FLD;
        const half* v = sV + buf * FKV * FLD;
        float s[8][4];
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t b[4];
                ldsm4(b, k + (j * 16 + (lane & 7) + ((lane >> 4) << 3)) * FLD + kk * 16 + ((lane >> 3) & 1) * 8);
                mma(s[2 * j], qf[kk], b[0], b[1]);
                mma(s[2 * j + 1], qf[kk], b[2], b[3]);
            }
        const int kbase = t * FKV + (lane & 3) * 2;
        float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const bool ok = kbase + j * 8 + (e & 1) < N;
                s[j][e] = ok ? s[j][e] * sl2 : -INFINITY;
                mx[e >> 1] = fmaxf(mx[e >> 1], s[j][e]);
            }
        float alpha[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 1));
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 2));
            const float mn = fmaxf(mrow[r], mx[r]);
            alpha[r] = exp2f(mrow[r] - mn);
            mrow[r] = mn;
            lrow[r] *= alpha[r];
        }
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float p = exp2f(s[j][e] - mrow[e >> 1]);
                s[j][e] = p;
                lrow[e >> 1] += p;
                o[j][e] *= alpha[e >> 1];
            }
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t a[4] = {pack2(s[2 * kk][0], s[2 * kk][1]), pack2(s[2 * kk][2], s[2 * kk][3]), pack2(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                             pack2(s[2 * kk + 1][2], s[2 * kk + 1][3])};
#pragma unroll
            for (int jn = 0; jn < 4; ++jn) {
                uint32_t b[4];
                ldsm4t(b, v + (kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * FLD + jn * 16 + (lane >> 4) * 8);
                mma(o[2 * jn], a, b[0], b[1]);
                mma(o[2 * jn + 1], a, b[2], b[3]);
            }
        }
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        lrow[r] += __shfl_xor_sync(0xffffffffu, lrow[r], 1);
        lrow[r] += __shfl_xor_sync(0xffffffffu, lrow[r], 2);
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int qi = q0 + w * 16 + (lane >> 2) + r * 8;
        if (qi >= nq) continue;
        const float inv = 1.f / lrow[r];
        half* op = O + (base + qi) * C0 + h * 64 + (lane & 3) * 2;
#pragma unroll
        for (int j = 0; j < 8; ++j) *reinterpret_cast<half2*>(op + j * 8) = __floats2half2_rn(o[j][r * 2] * inv, o[j][r * 2 + 1] * inv);
    }
}

// 머리 입력 한 행: [지역 출력(정규화 안 함) | 등뼈 norm(전역 출력)] 2048 → 머리 LayerNorm → fp16
__global__ void k_catln(const float* loc, const float* x, const float* ng, const float* nbias, const float* hg, const float* hb, half* out) {
    __shared__ float sh[32];
    __shared__ float buf[2 * C0];
    const float* a = loc + int64_t(blockIdx.x) * C0;
    const float* b = x + int64_t(blockIdx.x) * C0;
    float s = 0.f;
    for (int i = threadIdx.x; i < C0; i += blockDim.x) s += b[i];
    float mean = block_sum(s, sh) / C0;
    float v = 0.f;
    for (int i = threadIdx.x; i < C0; i += blockDim.x) {
        const float d = b[i] - mean;
        v += d * d;
    }
    float rstd = rsqrtf(block_sum(v, sh) / C0 + 1e-5f);
    for (int i = threadIdx.x; i < C0; i += blockDim.x) buf[i] = a[i], buf[C0 + i] = (b[i] - mean) * rstd * ng[i] + nbias[i];
    __syncthreads();
    s = 0.f;
    for (int i = threadIdx.x; i < 2 * C0; i += blockDim.x) s += buf[i];
    mean = block_sum(s, sh) / (2 * C0);
    v = 0.f;
    for (int i = threadIdx.x; i < 2 * C0; i += blockDim.x) {
        const float d = buf[i] - mean;
        v += d * d;
    }
    rstd = rsqrtf(block_sum(v, sh) / (2 * C0) + 1e-5f);
    half* o = out + int64_t(blockIdx.x) * 2 * C0;
    for (int i = threadIdx.x; i < 2 * C0; i += blockDim.x) o[i] = __float2half_rn((buf[i] - mean) * rstd * hg[i] + hb[i]);
}

// 겹치지 않는 ConvTranspose2d(k = s): in [ph·pw][k·k·C] → out [k·ph][k·pw][C] + bias
__global__ void k_shuffle(const half* in, const float* bias, half* out, int ph, int pw, int C, int k) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int W = pw * k;
    if (i >= int64_t(ph) * k * W * C) return;
    const int c = int(i % C);
    const int64_t pix = i / C;
    const int y = int(pix / W), x = int(pix % W);
    const float v = h2f(in[(int64_t(y / k) * pw + (x / k)) * k * k * C + ((y % k) * k + (x % k)) * C + c]) + bias[c];
    out[i] = __float2half_rn(v);
}

// 3×3 stride 2 · 0 패딩 1 을 위한 im2col: x [H][W][C] → [Ho·Wo][9·C] ((ky·3 + kx)·C + c)
__global__ void k_im2col_s2(const half* x, int H, int W, int C, int Ho, int Wo, half* y) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= int64_t(Ho) * Wo * 9 * C) return;
    const int c = int(i % C);
    const int64_t r = i / C;
    const int kk = int(r % 9);
    const int64_t pix = r / 9;
    const int oy = int(pix / Wo), ox = int(pix % Wo);
    const int iy = oy * 2 - 1 + kk / 3, ix = ox * 2 - 1 + kk % 3;
    y[i] = (iy >= 0 && iy < H && ix >= 0 && ix < W) ? x[(int64_t(iy) * W + ix) * C + c] : __float2half_rn(0.f);
}

// 양선형(align_corners = True): x [H][W][C] → y [Ho][Wo][C] (+ add [Ho·Wo][C])
__global__ void k_up_ac(const half* x, int H, int W, int C, int Ho, int Wo, const half* add, half* y) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= int64_t(Ho) * Wo * C) return;
    const int c = int(i % C);
    const int64_t pix = i / C;
    const int oy = int(pix / Wo), ox = int(pix % Wo);
    const float fy = Ho > 1 ? oy * float(H - 1) / float(Ho - 1) : 0.f, fx = Wo > 1 ? ox * float(W - 1) / float(Wo - 1) : 0.f;
    const int y0 = int(fy), x0 = int(fx), y1 = min(y0 + 1, H - 1), x1 = min(x0 + 1, W - 1);
    const float ty = fy - y0, tx = fx - x0;
    auto g = [&](int yy, int xx) { return h2f(x[(int64_t(yy) * W + xx) * C + c]); };
    float v = (g(y0, x0) * (1.f - tx) + g(y0, x1) * tx) * (1.f - ty) + (g(y1, x0) * (1.f - tx) + g(y1, x1) * tx) * ty;
    if (add) v += h2f(add[i]);
    y[i] = __float2half_rn(v);
}

// y = a + b
__global__ void k_add(const half* a, const half* b, int64_t n, half* y) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = __float2half_rn(h2f(a[i]) + h2f(b[i]));
}

// 마지막 1×1(32 → 2) 결과 [IH·IW][2] → 깊이 exp(z) (처리 크기)
__global__ void k_exp(const float* lg, float* d) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= IH * IW) return;
    d[i] = expf(lg[2 * i]);
}

// 처리 크기 깊이 → 사진 크기: 양선형(cv2 INTER_LINEAR, half_pixel) 깊이, 가장 가까운 칸의 불연속 표시(3×3 최대/최소 비 > 1 + th)와
// 믿음 로짓 c(DA3 믿음 = 1 + exp(c))
__global__ void k_out(const float* z, const float* lg, float th, float* d, uint8_t* edge, float* lc, int w, int h) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= w * h) return;
    const int oy = i / w, ox = i % w;
    float fy = (oy + 0.5f) * float(IH) / h - 0.5f, fx = (ox + 0.5f) * float(IW) / w - 0.5f;
    int y0 = int(floorf(fy)), x0 = int(floorf(fx));
    fy -= y0, fx -= x0;
    if (y0 < 0) y0 = 0, fy = 0.f;
    if (x0 < 0) x0 = 0, fx = 0.f;
    if (y0 >= IH - 1) y0 = IH - 1, fy = 0.f;
    if (x0 >= IW - 1) x0 = IW - 1, fx = 0.f;
    const int y1 = min(y0 + 1, IH - 1), x1 = min(x0 + 1, IW - 1);
    d[i] = (z[y0 * IW + x0] * (1.f - fx) + z[y0 * IW + x1] * fx) * (1.f - fy) + (z[y1 * IW + x0] * (1.f - fx) + z[y1 * IW + x1] * fx) * fy;
    const int sy = min(oy * IH / h, IH - 1), sx = min(ox * IW / w, IW - 1);
    float mx = 0.f, mn = 1e30f;
    for (int a = -1; a <= 1; ++a)
        for (int b = -1; b <= 1; ++b) {
            const int yy = sy + a, xx = sx + b;
            if (yy < 0 || yy >= IH || xx < 0 || xx >= IW) continue;
            const float v = z[yy * IW + xx];
            mx = fmaxf(mx, v), mn = fminf(mn, v);
        }
    edge[i] = th > 0.f && mx / fmaxf(mn, 1e-6f) > 1.f + th;
    lc[i] = lg[2 * (sy * IW + sx) + 1];
}

// PyTorch upsample_bicubic2d(align_corners=False, A = -0.75, 좌표 배율 sy · sx 직접): pos [M][M][C] → [h0][w0][C] (호스트)
std::vector<float> bicubic(const float* src, int M, int C, int h0, int w0, double sy, double sx) {
    auto cub = [](float t, float* c) {
        const float A = -0.75f;
        auto c1 = [&](float x) { return ((A + 2) * x - (A + 3)) * x * x + 1; };
        auto c2 = [&](float x) { return ((A * x - 5 * A) * x + 8 * A) * x - 4 * A; };
        c[0] = c2(t + 1), c[1] = c1(t), c[2] = c1(1 - t), c[3] = c2(2 - t);
    };
    std::vector<float> out(size_t(h0) * w0 * C, 0.f);
    for (int oy = 0; oy < h0; ++oy) {
        const float ry = float((oy + 0.5) * sy - 0.5);
        const int iy = int(std::floor(ry));
        float cy[4];
        cub(ry - iy, cy);
        for (int ox = 0; ox < w0; ++ox) {
            const float rx = float((ox + 0.5) * sx - 0.5);
            const int ix = int(std::floor(rx));
            float cx[4];
            cub(rx - ix, cx);
            float* o = &out[(size_t(oy) * w0 + ox) * C];
            for (int a = 0; a < 4; ++a) {
                const int yy = std::min(std::max(iy - 1 + a, 0), M - 1);
                for (int b = 0; b < 4; ++b) {
                    const int xx = std::min(std::max(ix - 1 + b, 0), M - 1);
                    const float wgt = cy[a] * cx[b];
                    const float* s = src + (size_t(yy) * M + xx) * C;
                    for (int c = 0; c < C; ++c) o[c] += wgt * s[c];
                }
            }
        }
    }
    return out;
}

// DPT 머리 UV 위치 부호(create_uv_grid + position_grid_to_embed, ×0.1): [H·W][C]
std::vector<float> uv_embed(int W, int H, int C) {
    const double ar = double(IW) / IH, diag = std::sqrt(ar * ar + 1.0);
    const double sx = ar / diag, sy = 1.0 / diag;
    const double lx = -sx * (W - 1) / W, rx = sx * (W - 1) / W, ty = -sy * (H - 1) / H, by = sy * (H - 1) / H;
    std::vector<float> out(size_t(H) * W * C);
    const int D = C / 2, Q4 = D / 2;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const float u = float(W > 1 ? lx + (rx - lx) * x / (W - 1) : lx), v = float(H > 1 ? ty + (by - ty) * y / (H - 1) : ty);
            float* o = &out[(size_t(y) * W + x) * C];
            for (int k = 0; k < Q4; ++k) {
                const float om = 1.f / std::pow(100.f, float(k) / float(Q4));
                o[k] = std::sin(u * om) * 0.1f, o[Q4 + k] = std::cos(u * om) * 0.1f;
                o[D + k] = std::sin(v * om) * 0.1f, o[D + Q4 + k] = std::cos(v * om) * 0.1f;
            }
        }
    return out;
}

struct HostT {
    std::vector<int64_t> dims;
    std::vector<float> v;
};

struct Blk {
    float *n1g, *n1b, *qkvb, *projb, *ls1, *n2g, *n2b, *fc1b, *fc2b, *ls2;
    float *qg = nullptr, *qb = nullptr, *kg = nullptr, *kb = nullptr;
    half *qkv, *proj, *fc1, *fc2;
};

struct Rcu {
    half *w1, *w2;
    float *b1, *b2;
};
struct Fuse {
    Rcu r1, r2;
    bool res;
    half* wo;
    float* bo;
};

}  // namespace

struct PamDa3 {
    int w, h, slots;
    cudaStream_t st;
    std::map<std::string, HostT> host;
    std::vector<void*> allocs;
    // 가중치: 등뼈
    half* patch_w;
    float *patch_b, *cls, *pos;
    Blk blk[DEPTH];
    float *norm_g, *norm_b;
    // 카메라 인코더
    half *ce_fc1, *ce_fc2;
    float *ce_fc1b, *ce_fc2b, *ce_tng, *ce_tnb, *ce_trg, *ce_trb;
    Blk ce[4];
    // 머리
    float *hn_g, *hn_b;
    half* prj[4];
    float* prjb[4];
    half* pe[4];      // 투영 뒤 UV 위치(27 × 36 × OC)
    half* pe_out;     // 출력 직전 UV 위치(378 × 504 × 128)
    half *rs0, *rs1, *rs3;  // ConvTranspose 4 · 2 , 3×3 stride 2
    float *rs0b, *rs1b, *rs3b;
    half* lrn[4];
    Fuse fu[4];  // refinenet1..4
    half *oc1, *oc2a, *oc2b;
    float *oc1b, *oc2ab, *oc2bb;
    // 사진 → 패치 탭
    int *tiy, *tix;
    float *twy, *twx;
    // 작업 버퍼
    uint8_t* rgb;
    half* ring;  // [slots][NP][PK]
    // 장마다 앞 8 층(장마다 따로인 지역 주의만, 자세와 무관) 출력 [slots][T][C0]. 칸에 새 사진이 들어오면 무효
    float* early;
    std::vector<char> early_ok;
    float *x, *loc, *cam, *pose;
    half *pose_h, *ln, *qkv, *Q, *K, *V, *att, *hid, *ce_h;
    half* feat;
    half *pj[4], *rz[4], *tmp, *col;
    half *l[4], *lr[4], *ta, *tb, *ysum, *yy, *yr, *zz, *zo, *up[4];
    half *o1, *o1u, *o2;
    float *lg, *dz, *dout, *cout;
    uint8_t* edge;
    // 호스트(고정)
    float* h_out = nullptr;
    float* h_conf = nullptr;
    uint8_t* h_edge = nullptr;
    float* h_pose = nullptr;
    const char* err = "";

    template <class T>
    T* dev(size_t n) {
        void* p = nullptr;
        if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) throw std::string("cudaMalloc");
        allocs.push_back(p);
        return static_cast<T*>(p);
    }
    const HostT& get(const std::string& k) {
        auto it = host.find(k);
        if (it == host.end()) throw "가중치 없음: " + k;
        return it->second;
    }
    float* upf(const std::vector<float>& v) {
        float* p = dev<float>(v.size());
        cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice);
        return p;
    }
    half* uph(const std::vector<float>& v) {
        std::vector<half> t(v.size());
        for (size_t i = 0; i < v.size(); ++i) t[i] = __float2half_rn(v[i]);
        half* p = dev<half>(v.size());
        cudaMemcpy(p, t.data(), t.size() * 2, cudaMemcpyHostToDevice);
        return p;
    }
    float* f(const std::string& k) { return upf(get(k).v); }
    // Linear [N][K] · 1×1 conv [N][K][1][1] 그대로
    half* lin(const std::string& k) { return uph(get(k).v); }
    // 3×3 conv [Co][Ci][3][3] → [Co][3][3][Ci]
    half* c3(const std::string& k) {
        const HostT& t = get(k);
        const int Co = int(t.dims[0]), Ci = int(t.dims[1]);
        std::vector<float> o(t.v.size());
        for (int a = 0; a < Co; ++a)
            for (int c = 0; c < Ci; ++c)
                for (int r = 0; r < 9; ++r) o[(size_t(a) * 9 + r) * Ci + c] = t.v[(size_t(a) * Ci + c) * 9 + r];
        return uph(o);
    }
    // ConvTranspose k×k [Ci][Co][k][k] → [(ky·k + kx)·Co + co][Ci]
    half* ct(const std::string& k, int kk) {
        const HostT& t = get(k);
        const int Ci = int(t.dims[0]), Co = int(t.dims[1]), R = kk * kk;
        std::vector<float> o(t.v.size());
        for (int c = 0; c < Ci; ++c)
            for (int a = 0; a < Co; ++a)
                for (int r = 0; r < R; ++r) o[(size_t(r) * Co + a) * Ci + c] = t.v[(size_t(c) * Co + a) * R + r];
        return uph(o);
    }
    Blk block(const std::string& b, bool qk) {
        Blk k;
        k.n1g = f(b + "norm1.weight"), k.n1b = f(b + "norm1.bias");
        k.qkv = lin(b + "attn.qkv.weight"), k.qkvb = f(b + "attn.qkv.bias");
        k.proj = lin(b + "attn.proj.weight"), k.projb = f(b + "attn.proj.bias");
        k.ls1 = f(b + "ls1.gamma");
        k.n2g = f(b + "norm2.weight"), k.n2b = f(b + "norm2.bias");
        k.fc1 = lin(b + "mlp.fc1.weight"), k.fc1b = f(b + "mlp.fc1.bias");
        k.fc2 = lin(b + "mlp.fc2.weight"), k.fc2b = f(b + "mlp.fc2.bias");
        k.ls2 = f(b + "ls2.gamma");
        if (qk) {
            k.qg = f(b + "attn.q_norm.weight"), k.qb = f(b + "attn.q_norm.bias");
            k.kg = f(b + "attn.k_norm.weight"), k.kb = f(b + "attn.k_norm.bias");
        }
        return k;
    }
    Rcu rcu(const std::string& p) {
        return Rcu{c3(p + ".conv1.weight"), c3(p + ".conv2.weight"), f(p + ".conv1.bias"), f(p + ".conv2.bias")};
    }

    void load() {
        const std::string B = "model.backbone.pretrained.";
        {
            const HostT& t = get(B + "patch_embed.proj.weight");
            if (t.dims[0] != C0 || !host.count(B + "blocks.23.norm1.weight") || host.count(B + "blocks.24.norm1.weight"))
                throw std::string("DA3 ViT-L(1024 채널 · 24 층) 가중치만 돈다");
            std::vector<float> o(size_t(C0) * PK, 0.f);
            for (int a = 0; a < C0; ++a)
                for (int c = 0; c < 3; ++c)
                    for (int r = 0; r < 196; ++r) o[size_t(a) * PK + r * 3 + c] = t.v[(size_t(a) * 3 + c) * 196 + r];
            patch_w = uph(o);
        }
        patch_b = f(B + "patch_embed.proj.bias");
        cls = f(B + "cls_token");
        {
            // 위치: cls 위치 + 패치 위치(37 × 37 → 27 × 36 쌍삼차, scale_factor = (n + 0.1) / 37)
            const HostT& pe0 = get(B + "pos_embed");
            const int M = int(std::lround(std::sqrt(double(pe0.dims[1] - 1))));
            std::vector<float> all(pe0.v.begin(), pe0.v.begin() + C0);
            std::vector<float> ip = bicubic(pe0.v.data() + C0, M, C0, PH, PW, double(M) / (PH + 0.1), double(M) / (PW + 0.1));
            all.insert(all.end(), ip.begin(), ip.end());
            pos = upf(all);
        }
        for (int i = 0; i < DEPTH; ++i) blk[i] = block(B + "blocks." + std::to_string(i) + ".", i >= ALT);
        norm_g = f(B + "norm.weight"), norm_b = f(B + "norm.bias");
        // 카메라 인코더: fc1 [512][9] → [512][16](0 채움)
        {
            const HostT& t = get("model.cam_enc.pose_branch.fc1.weight");
            std::vector<float> o(512 * 16, 0.f);
            for (int a = 0; a < 512; ++a)
                for (int c = 0; c < 9; ++c) o[a * 16 + c] = t.v[a * 9 + c];
            ce_fc1 = uph(o);
        }
        ce_fc1b = f("model.cam_enc.pose_branch.fc1.bias");
        ce_fc2 = lin("model.cam_enc.pose_branch.fc2.weight"), ce_fc2b = f("model.cam_enc.pose_branch.fc2.bias");
        ce_tng = f("model.cam_enc.token_norm.weight"), ce_tnb = f("model.cam_enc.token_norm.bias");
        ce_trg = f("model.cam_enc.trunk_norm.weight"), ce_trb = f("model.cam_enc.trunk_norm.bias");
        for (int i = 0; i < 4; ++i) ce[i] = block("model.cam_enc.trunk." + std::to_string(i) + ".", false);
        // 머리
        const std::string Hh = "model.head.";
        hn_g = f(Hh + "norm.weight"), hn_b = f(Hh + "norm.bias");
        for (int s = 0; s < 4; ++s) {
            prj[s] = lin(Hh + "projects." + std::to_string(s) + ".weight");
            prjb[s] = f(Hh + "projects." + std::to_string(s) + ".bias");
            pe[s] = uph(uv_embed(PW, PH, OC[s]));
        }
        pe_out = uph(uv_embed(IW, IH, 128));
        rs0 = ct(Hh + "resize_layers.0.weight", 4), rs0b = f(Hh + "resize_layers.0.bias");
        rs1 = ct(Hh + "resize_layers.1.weight", 2), rs1b = f(Hh + "resize_layers.1.bias");
        rs3 = c3(Hh + "resize_layers.3.weight"), rs3b = f(Hh + "resize_layers.3.bias");
        for (int s = 0; s < 4; ++s) lrn[s] = c3(Hh + "scratch.layer" + std::to_string(s + 1) + "_rn.weight");
        for (int s = 0; s < 4; ++s) {
            const std::string r = Hh + "scratch.refinenet" + std::to_string(s + 1);
            fu[s].res = s < 3;
            if (fu[s].res) fu[s].r1 = rcu(r + ".resConfUnit1");
            fu[s].r2 = rcu(r + ".resConfUnit2");
            fu[s].wo = lin(r + ".out_conv.weight"), fu[s].bo = f(r + ".out_conv.bias");
        }
        oc1 = c3(Hh + "scratch.output_conv1.weight"), oc1b = f(Hh + "scratch.output_conv1.bias");
        oc2a = c3(Hh + "scratch.output_conv2.0.weight"), oc2ab = f(Hh + "scratch.output_conv2.0.bias");
        oc2b = lin(Hh + "scratch.output_conv2.2.weight"), oc2bb = f(Hh + "scratch.output_conv2.2.bias");
        // 사진 탭(cv2 INTER_AREA)
        {
            std::vector<int> iy, ix;
            std::vector<float> wy, wx;
            area_tab(h, IH, iy, wy);
            area_tab(w, IW, ix, wx);
            tiy = dev<int>(iy.size()), tix = dev<int>(ix.size());
            cudaMemcpy(tiy, iy.data(), iy.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(tix, ix.data(), ix.size() * 4, cudaMemcpyHostToDevice);
            twy = upf(wy), twx = upf(wx);
        }
        host.clear();
    }

    void buffers() {
        const size_t NT = size_t(MAXV) * T;
        rgb = dev<uint8_t>(size_t(w) * h * 3);
        ring = dev<half>(size_t(slots) * NP * PK);
        early = dev<float>(size_t(slots) * T * C0);
        early_ok.assign(slots, 0);
        x = dev<float>(NT * C0);
        loc = dev<float>(size_t(4) * NP * C0);
        cam = dev<float>(size_t(MAXV) * C0);
        pose = dev<float>(size_t(MAXV) * 16);
        pose_h = dev<half>(size_t(MAXV) * 16);
        ce_h = dev<half>(size_t(MAXV) * 512);
        ln = dev<half>(NT * C0);
        qkv = dev<half>(NT * 3 * C0);
        Q = dev<half>(NT * C0), K = dev<half>(NT * C0), V = dev<half>(NT * C0);
        att = dev<half>(NT * C0);
        hid = dev<half>(NT * MLP);
        feat = dev<half>(size_t(NP) * 2 * C0);
        for (int s = 0; s < 4; ++s) {
            pj[s] = dev<half>(size_t(NP) * OC[s]);
            rz[s] = dev<half>(size_t(LH[s]) * LW[s] * OC[s]);
            l[s] = dev<half>(size_t(LH[s]) * LW[s] * FEAT);
            lr[s] = dev<half>(size_t(LH[s]) * LW[s] * FEAT);
            up[s] = dev<half>(size_t(s ? LH[s - 1] * LW[s - 1] : H1 * W1) * FEAT);
        }
        tmp = dev<half>(size_t(NP) * 16 * 256);
        col = dev<half>(size_t(LH[3]) * LW[3] * 9 * 1024);
        const size_t mx = size_t(LH[0]) * LW[0] * FEAT;
        ta = dev<half>(mx), tb = dev<half>(mx), ysum = dev<half>(mx), yy = dev<half>(mx), yr = dev<half>(mx), zz = dev<half>(mx), zo = dev<half>(mx);
        o1 = dev<half>(size_t(H1) * W1 * 128);
        o1u = dev<half>(size_t(IH) * IW * 128);
        o2 = dev<half>(size_t(IH) * IW * 32);
        lg = dev<float>(size_t(IH) * IW * 2);
        dz = dev<float>(size_t(IH) * IW);
        cout = dev<float>(size_t(w) * h);
        dout = dev<float>(size_t(w) * h);
        edge = dev<uint8_t>(size_t(w) * h);
        if (cudaHostAlloc(&h_out, size_t(w) * h * 4, 0) != cudaSuccess || cudaHostAlloc(&h_conf, size_t(w) * h * 4, 0) != cudaSuccess || cudaHostAlloc(&h_edge, size_t(w) * h, 0) != cudaSuccess ||
            cudaHostAlloc(&h_pose, MAXV * 16 * 4, 0) != cudaSuccess)
            throw std::string("고정 메모리 할당 실패");
    }

    // 트랜스포머 블록 하나: x [n][C](fp32 잔차), 장마다 T 토큰(카메라 인코더는 장마다 1 토큰, 전역만). glob: 모든 토큰끼리, 아니면 장마다 주의.
    // last: 장 0 행만 출력(마지막 층: 나머지 장은 키 · 값만 내면 된다)
    void tblock(const Blk& k, int n, bool glob, int rope, bool last = false) {
        const int fsm = (FQ + 4 * FKV) * FLD * int(sizeof(half));
        const float eps = rope >= 0 ? 1e-6f : 1e-5f, sl2 = 0.125f * 1.4426950408889634f;
        const int nq = last ? T : n;
        k_ln<<<n, 256, 0, st>>>(x, C0, ln, nullptr, C0, k.n1g, k.n1b, eps);
        Epi e1;
        e1.bias = k.qkvb, e1.yh = qkv, e1.ldy = 3 * C0;
        gemm(ln, C0, k.qkv, C0, n, 3 * C0, C0, e1, st);
        k_qkv<<<nb(int64_t(n) * HEADS * 3 * 32), kT, 0, st>>>(qkv, n, rope < 0 ? 0 : rope, k.qg, k.qb, k.kg, k.kb, Q, K, V);
        if (glob)
            k_flash<<<dim3(cdiv(nq, FQ), HEADS, 1), FW * 32, fsm, st>>>(Q, K, V, att, n, n, nq, sl2);
        else
            k_flash<<<dim3(cdiv(T, FQ), HEADS, n / T), FW * 32, fsm, st>>>(Q, K, V, att, n, T, T, sl2);
        Epi e2;
        e2.bias = k.projb, e2.gamma = k.ls1, e2.yf = x, e2.ldy = C0;
        gemm(att, C0, k.proj, C0, nq, C0, C0, e2, st);
        k_ln<<<nq, 256, 0, st>>>(x, C0, ln, nullptr, C0, k.n2g, k.n2b, eps);
        Epi e3;
        e3.bias = k.fc1b, e3.act = kGelu, e3.yh = hid, e3.ldy = MLP;
        gemm(ln, C0, k.fc1, C0, nq, MLP, C0, e3, st);
        Epi e4;
        e4.bias = k.fc2b, e4.gamma = k.ls2, e4.yf = x, e4.ldy = C0;
        gemm(hid, MLP, k.fc2, MLP, nq, C0, MLP, e4, st);
    }

    // 잔차 합성곱 단위: out = conv2(relu(conv1(relu(in)))) + add. rin = relu(in)
    void rcu_run(const Rcu& r, int H, int W, const half* rin, const half* add, half* out, half* outr) {
        Epi a;
        a.bias = r.b1, a.act = kRelu, a.yh = ta, a.ldy = FEAT;
        conv3x3({H, W, FEAT, FEAT, false}, rin, r.w1, a, st);
        Epi b;
        b.bias = r.b2, b.add = add, b.yh = out, b.yr = outr, b.ldy = FEAT;
        conv3x3({H, W, FEAT, FEAT, false}, ta, r.w2, b, st);
    }

    // 융합 블록 s(refinenet s+1): top(같은 크기, 없으면 null) + 옆 l[s] → (Ho × Wo, FEAT)
    void fuse(int s, const half* top, int Ho, int Wo, half* out) {
        const int H = LH[s], W = LW[s];
        const half* y = l[s];
        const half* ry = lr[s];
        if (fu[s].res) {
            k_add<<<nb(int64_t(H) * W * FEAT), kT, 0, st>>>(l[s], top, int64_t(H) * W * FEAT, ysum);
            rcu_run(fu[s].r1, H, W, lr[s], ysum, yy, yr);
            y = yy, ry = yr;
        }
        rcu_run(fu[s].r2, H, W, ry, y, zz, tb);
        // 1×1 은 양선형과 순서를 바꿔도 같다: 작은 크기에서 먼저
        Epi e;
        e.bias = fu[s].bo, e.yh = zo, e.ldy = FEAT;
        gemm(zz, FEAT, fu[s].wo, FEAT, int64_t(H) * W, FEAT, FEAT, e, st);
        k_up_ac<<<nb(int64_t(Ho) * Wo * FEAT), kT, 0, st>>>(zo, H, W, FEAT, Ho, Wo, nullptr, out);
    }

    // 카메라 인코더: 자세 부호 h_pose [V][16] → 장마다 카메라 토큰 cam [V][C0]
    void camenc(int V) {
        pam_copy_f(pose, h_pose, V * 16);
        k_f2h<<<nb(V * 16), kT, 0, st>>>(pose, pose_h, V * 16);
        Epi a;
        a.bias = ce_fc1b, a.act = kGelu, a.yh = ce_h, a.ldy = 512;
        gemm(pose_h, 16, ce_fc1, 16, V, 512, 16, a, st);
        Epi b;
        b.bias = ce_fc2b, b.yf = cam, b.ldy = C0;
        gemm(ce_h, 512, ce_fc2, 512, V, C0, 512, b, st);
        k_ln<<<V, 256, 0, st>>>(cam, C0, nullptr, x, C0, ce_tng, ce_tnb, 1e-5f);
        for (int i = 0; i < 4; ++i) tblock(ce[i], V, true, -1);
        k_ln<<<V, 256, 0, st>>>(x, C0, nullptr, cam, C0, ce_trg, ce_trb, 1e-5f);
    }

    // 장 하나(칸 slot)의 패치 토큰 → x 의 장 자리 v, 위치 더함
    void tokens(int slot, int v) {
        Epi e;
        e.bias = patch_b, e.yf = x + (int64_t(v) * T + 1) * C0, e.ldy = C0;
        gemm(ring + size_t(slot) * NP * PK, PK, patch_w, PK, NP, C0, PK, e, st);
        k_pos<<<nb(int64_t(T) * C0), kT, 0, st>>>(x + int64_t(v) * T * C0, cls, pos, 1, T);
    }

    // 8 층부터: 장 0 의 머리 입력(11 · 15 · 19 · 23 층 출력)을 모으며 n 토큰을 돌린다
    void late(int n) {
        int s = 0;
        for (int i = ALT; i < DEPTH; ++i) {
            const bool glob = i & 1;
            tblock(blk[i], n, glob, glob ? 2 : 1, i == DEPTH - 1);
            if (s < 4 && i == OUTL[s] - 1) pam_copy_f(loc + size_t(s) * NP * C0, x + C0, NP * C0);  // 장 0 지역 출력
            if (s < 4 && i == OUTL[s]) {
                k_catln<<<NP, 256, 0, st>>>(loc + size_t(s) * NP * C0, x + C0, norm_g, norm_b, hn_g, hn_b, feat);
                Epi e;
                e.bias = prjb[s], e.add = pe[s], e.yh = pj[s], e.ldy = OC[s];
                gemm(feat, 2 * C0, prj[s], 2 * C0, NP, OC[s], 2 * C0, e, st);
                ++s;
            }
        }
    }

    // V 장: 칸 sl[0..V)(0 번 = 깊이를 낼 장), 자세 부호 h_pose [V][16]
    void forward(const int* sl, int V, float th) {
        camenc(V);
        const int n = V * T;
        // 앞 8 층은 장마다 따로라 칸마다 한 번만 계산해 둔다(early). 아직 없는 칸만 앞에 모아 함께 돌린다
        std::vector<int> fresh;
        for (int v = 0; v < V; ++v)
            if (!early_ok[sl[v]] && std::find(fresh.begin(), fresh.end(), sl[v]) == fresh.end()) fresh.push_back(sl[v]);
        const int nf = int(fresh.size());
        for (int k = 0; k < nf; ++k) tokens(fresh[k], k);
        for (int i = 0; i < ALT; ++i) tblock(blk[i], nf * T, false, 0);
        for (int k = 0; k < nf; ++k) {
            pam_copy_f(early + size_t(fresh[k]) * T * C0, x + size_t(k) * T * C0, size_t(T) * C0);
            early_ok[fresh[k]] = 1;
        }
        for (int v = 0; v < V; ++v) pam_copy_f(x + size_t(v) * T * C0, early + size_t(sl[v]) * T * C0, size_t(T) * C0);
        k_camtok<<<nb(V * C0), kT, 0, st>>>(x, cam, V);
        late(n);
        head(th);
    }

    // DPT 머리(장 0) → 사진 크기 깊이 · 불연속 · 믿음(호스트로)
    void head(float th) {
        // 크기 맞추기
        {
            Epi e;
            e.yh = tmp, e.ldy = 16 * 256;
            gemm(pj[0], 256, rs0, 256, NP, 16 * 256, 256, e, st);
            k_shuffle<<<nb(int64_t(LH[0]) * LW[0] * 256), kT, 0, st>>>(tmp, rs0b, rz[0], PH, PW, 256, 4);
            Epi e1;
            e1.yh = tmp, e1.ldy = 4 * 512;
            gemm(pj[1], 512, rs1, 512, NP, 4 * 512, 512, e1, st);
            k_shuffle<<<nb(int64_t(LH[1]) * LW[1] * 512), kT, 0, st>>>(tmp, rs1b, rz[1], PH, PW, 512, 2);
            k_im2col_s2<<<nb(int64_t(LH[3]) * LW[3] * 9 * 1024), kT, 0, st>>>(pj[3], PH, PW, 1024, LH[3], LW[3], col);
            Epi e3;
            e3.bias = rs3b, e3.yh = rz[3], e3.ldy = 1024;
            gemm(col, 9 * 1024, rs3, 9 * 1024, int64_t(LH[3]) * LW[3], 1024, 9 * 1024, e3, st);
        }
        const half* src[4] = {rz[0], rz[1], pj[2], rz[3]};
        for (int q = 0; q < 4; ++q) {
            Epi e;
            e.yh = l[q], e.yr = lr[q], e.ldy = FEAT;
            conv3x3({LH[q], LW[q], OC[q], FEAT, false}, src[q], lrn[q], e, st);
        }
        fuse(3, nullptr, LH[2], LW[2], up[3]);
        fuse(2, up[3], LH[1], LW[1], up[2]);
        fuse(1, up[2], LH[0], LW[0], up[1]);
        fuse(0, up[1], H1, W1, up[0]);
        {
            Epi e;
            e.bias = oc1b, e.yh = o1, e.ldy = 128;
            conv3x3({H1, W1, FEAT, 128, false}, up[0], oc1, e, st);
            k_up_ac<<<nb(int64_t(IH) * IW * 128), kT, 0, st>>>(o1, H1, W1, 128, IH, IW, pe_out, o1u);
            Epi a;
            a.bias = oc2ab, a.act = kRelu, a.yh = o2, a.ldy = 32;
            conv3x3({IH, IW, 128, 32, false}, o1u, oc2a, a, st);
            Epi b;
            b.bias = oc2bb, b.yf = lg, b.ldy = 2;
            gemm(o2, 32, oc2b, 32, int64_t(IH) * IW, 2, 32, b, st);
        }
        k_exp<<<nb(IH * IW), kT, 0, st>>>(lg, dz);
        k_out<<<nb(int64_t(w) * h), kT, 0, st>>>(dz, lg, th, dout, edge, cout, w, h);
        cudaMemcpyAsync(h_out, dout, size_t(w) * h * 4, cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(h_edge, edge, size_t(w) * h, cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(h_conf, cout, size_t(w) * h * 4, cudaMemcpyDeviceToHost, st);
    }

    void pam_copy_f(float* d, const float* s, size_t n) { cudaMemcpyAsync(d, s, n * 4, cudaMemcpyDefault, st); }
};

extern "C" {

// 사진 w × h, 지난 사진 링 칸 수로 만든다. 그 뒤 pam_da3_weight 로 가중치를 다 넣고 pam_da3_ready
PamDa3* pam_da3_create(int w, int h, int slots) {
    PamDa3* m = new PamDa3();
    m->w = w, m->h = h, m->slots = slots;
    if (cudaStreamCreateWithFlags(&m->st, cudaStreamNonBlocking) != cudaSuccess) {
        delete m;
        return nullptr;
    }
    return m;
}

void pam_da3_weight(PamDa3* m, const char* name, int nd, const int64_t* dims, const float* data) {
    HostT t;
    t.dims.assign(dims, dims + nd);
    size_t n = 1;
    for (int i = 0; i < nd; ++i) n *= size_t(dims[i]);
    t.v.assign(data, data + n);
    m->host[name] = std::move(t);
}

static int fail(PamDa3* m, const std::string& e) {
    static std::string keep;
    keep = e;
    m->err = keep.c_str();
    return -1;
}

// 가중치를 GPU 로 옮기고 두 장으로 한 번 돌려 본다. 0 = 성공
int pam_da3_ready(PamDa3* m) {
    try {
        m->load();
        m->buffers();
        cudaFuncSetAttribute(k_flash, cudaFuncAttributeMaxDynamicSharedMemorySize, (FQ + 4 * FKV) * FLD * int(sizeof(half)));
        cudaMemsetAsync(m->ring, 0, size_t(2) * NP * PK * 2, m->st);
        memset(m->h_pose, 0, MAXV * 16 * 4);
        const int sl[2] = {0, 1};
        m->forward(sl, 2, 0.f);
        if (cudaStreamSynchronize(m->st) != cudaSuccess) throw std::string(cudaGetErrorString(cudaGetLastError()));
        m->early_ok.assign(m->slots, 0);
    } catch (const std::string& e) {
        return fail(m, e);
    } catch (const char* e) {
        return fail(m, e);
    }
    return 0;
}

const char* pam_da3_error(PamDa3* m) { return m->err; }

// 사진(호스트 RGB8 w × h)을 링 slot 칸의 패치 행으로 기록
int pam_da3_put(PamDa3* m, int slot, const uint8_t* rgb) {
    if (slot < 0 || slot >= m->slots) return fail(m, "칸 번호");
    cudaMemcpyAsync(m->rgb, rgb, size_t(m->w) * m->h * 3, cudaMemcpyHostToDevice, m->st);
    k_patches<<<nb(int64_t(NP) * PK), kT, 0, m->st>>>(m->rgb, m->w, m->tiy, m->twy, m->tix, m->twx, m->ring + size_t(slot) * NP * PK);
    m->early_ok[slot] = 0;
    if (cudaStreamSynchronize(m->st) != cudaSuccess) return fail(m, cudaGetErrorString(cudaGetLastError()));
    return 0;
}

// 깊이 한 번: 칸 sl[0..v)(0 번 = 깊이를 낼 장), 자세 부호 pose [v][9], 불연속 문턱 th(0 = 표시 안 함).
// 결과는 pam_da3_out(모델 깊이, 사진 크기) · pam_da3_edge(불연속 1) · pam_da3_conf(믿음 로짓)
int pam_da3_run(PamDa3* m, const int* sl, int v, const float* pose, float th) {
    if (v < 1 || v > MAXV) return fail(m, "장 수(1–8)");
    for (int i = 0; i < v; ++i) {
        if (sl[i] < 0 || sl[i] >= m->slots) return fail(m, "칸 번호");
        for (int k = 0; k < 16; ++k) m->h_pose[i * 16 + k] = k < 9 ? pose[i * 9 + k] : 0.f;
    }
    m->forward(sl, v, th);
    if (cudaStreamSynchronize(m->st) != cudaSuccess) return fail(m, cudaGetErrorString(cudaGetLastError()));
    return 0;
}

float* pam_da3_out(PamDa3* m) { return m->h_out; }
uint8_t* pam_da3_edge(PamDa3* m) { return m->h_edge; }
float* pam_da3_conf(PamDa3* m) { return m->h_conf; }

void pam_da3_destroy(PamDa3* m) {
    if (!m) return;
    cudaStreamSynchronize(m->st);
    for (void* p : m->allocs) cudaFree(p);
    if (m->h_out) cudaFreeHost(m->h_out);
    if (m->h_edge) cudaFreeHost(m->h_edge);
    if (m->h_conf) cudaFreeHost(m->h_conf);
    if (m->h_pose) cudaFreeHost(m->h_pose);
    cudaStreamDestroy(m->st);
    delete m;
}

}  // extern "C"
