// ViT 특징 모델(radio.cu)의 커널: 융합 주의(머리 차원 D, 16 의 배수로 채운 것)와 번호 잇기(패치 이웃 코사인 위 K).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace pam {
namespace vit {

using half = __half;

// ---- 융합 주의(FA2 식, mma.sync): 블록 = 96 질의(워프 6) × 머리 하나, 레지스터 · 공유 메모리가 SM 마다 블록 둘이 들어가는 크기. 토큰 N 개가 서로 다 본다.
// QKV [N][3 · ldo](행마다 Q · K · V 를 이어 놓은 투영 결과, 머리 h = 각각의 h · hd 칸부터 hd 칸, hd 는 8 의 배수)를 바로 읽고, 공유 메모리에서만
// D(16 의 배수)로 0 채움. 출력 O [N][ldo] 의 머리 자리 h · hd
constexpr int FQ = 96, FKV = 64, FW = 6;
template <int D>
constexpr int fsm() {
    return 4 * FKV * (D + 8) * int(sizeof(half));
}
__device__ __forceinline__ uint32_t s_u32(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cpa16(void* s, const void* g, bool pred) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s_u32(s)), "l"(g), "r"(pred ? 16 : 0));
}
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s_u32(p)));
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s_u32(p)));
}
// f16 누적 mma: c 두 칸 = half2
__device__ __forceinline__ void mmah(uint32_t* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float2 h2f2(uint32_t u) { return __half22float2(*reinterpret_cast<const half2*>(&u)); }
__device__ __forceinline__ uint32_t pack2(float a, float b) {
    half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}

// 곱 누적은 f16(GeForce 텐서 코어에서 f32 누적의 두 배 속도): Q·Kᵀ 는 f16 로 누적해 f32 로, P·V 는 키 묶음(64)마다 f16 로 누적해 f32 출력에 더함
template <int D, int HDIM>
__global__ void __launch_bounds__(FW * 32) k_flash(const half* __restrict__ QKV, half* __restrict__ O, int N, int ldo, float sl2) {
    constexpr int LD = D + 8, KD = D / 16, ND = D / 8, hd = HDIM, CH = hd / 8;
    extern __shared__ __align__(16) unsigned char smraw[];
    half* sQ = reinterpret_cast<half*>(smraw);
    half* sK = sQ;  // Q 는 레지스터로 옮긴 뒤 K 자리를 비워 줌
    half* sV = sK + 2 * FKV * LD;
    const int h = blockIdx.y, q0 = blockIdx.x * FQ;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int64_t ld = 3 * int64_t(ldo);
    const half* Qb = QKV + h * hd;
    const half* Kb = Qb + ldo;
    const half* Vb = Kb + ldo;
    // 0 채움 칸(hd .. D)은 한 번만: 뒤의 타일 읽기가 건드리지 않음
    for (int i = tid; i < 4 * FKV * (D - hd); i += FW * 32) sQ[i / (D - hd) * LD + hd + i % (D - hd)] = __float2half_rn(0.f);
    for (int i = tid; i < FQ * CH; i += FW * 32) {
        const int r = i / CH, c = (i % CH) * 8;
        const bool ok = q0 + r < N;
        cpa16(sQ + r * LD + c, ok ? Qb + (q0 + r) * ld + c : Qb, ok);
    }
    auto load_kv = [&](int buf, int k0) {
        for (int i = tid; i < FKV * CH; i += FW * 32) {
            const int r = i / CH, c = (i % CH) * 8;
            const bool ok = k0 + r < N;
            cpa16(sK + (buf * FKV + r) * LD + c, ok ? Kb + (k0 + r) * ld + c : Kb, ok);
            cpa16(sV + (buf * FKV + r) * LD + c, ok ? Vb + (k0 + r) * ld + c : Vb, ok);
        }
    };
    asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
    uint32_t qf[KD][4];
#pragma unroll
    for (int kk = 0; kk < KD; ++kk) ldsm4(qf[kk], sQ + (w * 16 + (lane & 15)) * LD + kk * 16 + (lane >> 4) * 8);
    __syncthreads();
    load_kv(0, 0);
    asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
    float o[ND][4];
#pragma unroll
    for (int j = 0; j < ND; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float mrow[2] = {-INFINITY, -INFINITY}, lrow[2] = {0.f, 0.f};
    const int nt = (N + FKV - 1) / FKV;
    for (int t = 0; t < nt; ++t) {
        const int buf = t & 1;
        if (t + 1 < nt) load_kv(buf ^ 1, (t + 1) * FKV);
        asm volatile("cp.async.commit_group;\n" ::);
        const half* k = sK + buf * FKV * LD;
        const half* v = sV + buf * FKV * LD;
        float s[8][4];
        uint32_t sh[8][2];
#pragma unroll
        for (int j = 0; j < 8; ++j) sh[j][0] = sh[j][1] = 0u;
#pragma unroll
        for (int kk = 0; kk < KD; ++kk)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t b[4];
                ldsm4(b, k + (j * 16 + (lane & 7) + ((lane >> 4) << 3)) * LD + kk * 16 + ((lane >> 3) & 1) * 8);
                mmah(sh[2 * j], qf[kk], b[0], b[1]);
                mmah(sh[2 * j + 1], qf[kk], b[2], b[3]);
            }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 a = h2f2(sh[j][0]), c = h2f2(sh[j][1]);
            s[j][0] = a.x, s[j][1] = a.y, s[j][2] = c.x, s[j][3] = c.y;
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
            }
#pragma unroll
        for (int j = 0; j < ND; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) o[j][e] *= alpha[e >> 1];
        uint32_t oh[ND][2];
#pragma unroll
        for (int j = 0; j < ND; ++j) oh[j][0] = oh[j][1] = 0u;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t a[4] = {pack2(s[2 * kk][0], s[2 * kk][1]), pack2(s[2 * kk][2], s[2 * kk][3]), pack2(s[2 * kk + 1][0], s[2 * kk + 1][1]), pack2(s[2 * kk + 1][2], s[2 * kk + 1][3])};
#pragma unroll
            for (int jn = 0; jn < KD; ++jn) {
                uint32_t b[4];
                ldsm4t(b, v + (kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * LD + jn * 16 + (lane >> 4) * 8);
                mmah(oh[2 * jn], a, b[0], b[1]);
                mmah(oh[2 * jn + 1], a, b[2], b[3]);
            }
        }
#pragma unroll
        for (int j = 0; j < ND; ++j) {
            const float2 a = h2f2(oh[j][0]), c = h2f2(oh[j][1]);
            o[j][0] += a.x, o[j][1] += a.y, o[j][2] += c.x, o[j][3] += c.y;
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
        if (qi >= N) continue;
        const float inv = 1.f / lrow[r];
        half* op = O + int64_t(qi) * ldo + h * hd + (lane & 3) * 2;
#pragma unroll
        for (int j = 0; j < ND; ++j)
            if (j * 8 + (lane & 3) * 2 < hd) *reinterpret_cast<half2*>(op + j * 8) = __floats2half2_rn(o[j][r * 2] * inv, o[j][r * 2 + 1] * inv);
    }
}

// 번호 잇기: 지금 패치 하나(블록 하나)와 기준 칸 nref 개의 반경 r(패치) 원 안 패치의 코사인(특징 길이 1, 차원 C, fp16 으로 둔 것) → 위 TOPK 개
// (칸 · np + 패치, 코사인). 없으면 −1. 읽기가 시간의 대부분이라 특징 · 기준 칸은 fp16(half2 로 읽음), 곱은 fp32 로 더함
constexpr int TOPK = 5, PT = 128, PMAXC = 4096;
static __global__ void __launch_bounds__(PT) k_prop(const half* cur, const half* ring, int C, int nref, int pw, int ph, int r, int* oi, float* os) {
    __shared__ float2 q[PMAXC / 2];
    __shared__ float cs[PT * TOPK];
    __shared__ int ci[PT * TOPK];
    const int p = blockIdx.x, np = pw * ph, C2 = C / 2;
    const half2* cq = reinterpret_cast<const half2*>(cur + int64_t(p) * C);
    for (int i = threadIdx.x; i < C2; i += PT) q[i] = __half22float2(cq[i]);
    __syncthreads();
    const int py = p / pw, px = p % pw, side = 2 * r + 1;
    float bs[TOPK];
    int bi[TOPK];
    for (int k = 0; k < TOPK; ++k) bs[k] = -INFINITY, bi[k] = -1;
    const int ncand = nref * side * side;
    for (int c = threadIdx.x; c < ncand; c += PT) {
        const int s = c / (side * side), o = c % (side * side);
        const int dy = o / side - r, dx = o % side - r;
        const int y = py + dy, x = px + dx;
        if (y < 0 || y >= ph || x < 0 || x >= pw || dy * dy + dx * dx > r * r) continue;
        const int ref = s * np + y * pw + x;
        const half2* f = reinterpret_cast<const half2*>(ring + int64_t(ref) * C);
        float d = 0.f;
        for (int i = 0; i < C2; ++i) {
            const float2 a = __half22float2(f[i]);
            d += q[i].x * a.x + q[i].y * a.y;
        }
        if (d > bs[TOPK - 1]) {
            int k = TOPK - 1;
            while (k > 0 && bs[k - 1] < d) bs[k] = bs[k - 1], bi[k] = bi[k - 1], --k;
            bs[k] = d, bi[k] = ref;
        }
    }
    for (int k = 0; k < TOPK; ++k) cs[threadIdx.x * TOPK + k] = bs[k], ci[threadIdx.x * TOPK + k] = bi[k];
    __syncthreads();
    if (threadIdx.x == 0) {
        // 위 TOPK 를 차례로 고름(같은 값은 앞 번호 먼저: 결과가 늘 같게)
        for (int k = 0; k < TOPK; ++k) {
            int best = -1;
            for (int j = 0; j < PT * TOPK; ++j) {
                if (ci[j] < 0) continue;
                if (best < 0 || cs[j] > cs[best] || (cs[j] == cs[best] && ci[j] < ci[best])) best = j;
            }
            oi[p * TOPK + k] = best < 0 ? -1 : ci[best];
            os[p * TOPK + k] = best < 0 ? 0.f : cs[best];
            if (best >= 0) ci[best] = -1;
        }
    }
}

// 행마다 길이 1 로(블록 하나 = 행 하나): x [n][C] → y [n][C]
static __global__ void k_unit(const float* x, int C, float* y) {
    __shared__ float sh[32];
    const float* a = x + int64_t(blockIdx.x) * C;
    float n = 0.f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) n += a[i] * a[i];
    for (int o = 16; o; o >>= 1) n += __shfl_xor_sync(0xffffffffu, n, o);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (l == 0) sh[w] = n;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < int(blockDim.x >> 5); ++i) t += sh[i];
    const float inv = 1.f / fmaxf(sqrtf(t), 1e-12f);
    for (int i = threadIdx.x; i < C; i += blockDim.x) y[int64_t(blockIdx.x) * C + i] = a[i] * inv;
}

}  // namespace vit
}  // namespace pam
