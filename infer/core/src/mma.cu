// core 빠른 판(API.md §4 의 ops::gemm · gemm_ls · attention_strided 가 조건이 맞으면 부름). infer/sam3 의 커널을 core 로 올린 것:
//  - GEMM: mma.sync m16n8k16(F16 입력 · F32 누산), 128×128×32 타일, cp.async 3단 파이프라인, ldmatrix
//  - 주의: FA2 식(Q·S·P·O 레지스터, ldmatrix.trans 로 V), 블록 = 4 워프 × 16 질의, 키 타일 64, 가산 bias(F32 [H,Nq,Nk])
// 시그니처 · 결과 의미는 ops.hpp 그대로(바깥에서 보이는 차이 없음, 누산 순서만 다름).
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>

#include "pam/common.hpp"
#include "pam/ops.hpp"

namespace pam::ops::fast {

namespace {

__device__ __forceinline__ float actf(float v, int a) {
  switch (a) {
    case 1: return 0.5f * v * (1.f + erff(v * 0.70710678f));
    case 2: return 0.5f * v * (1.f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
    case 3: return v / (1.f + __expf(-v));
    case 4: return fmaxf(v, 0.f);
    default: return v;
  }
}

__device__ __forceinline__ void cp16(void* s, const void* g, bool ok, const void* fb) {
  const unsigned sa = static_cast<unsigned>(__cvta_generic_to_shared(s));
  const int n = ok ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(ok ? g : fb), "r"(n));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
  const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldsm4t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
  const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma16816(float* c, const unsigned* a, unsigned b0, unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// ---- GEMM ----
constexpr int GBM = 128, GBN = 128, GBK = 32, GST = 3, GLD = GBK + 8;
constexpr int GSMEM = GST * (GBM + GBN) * GLD * 2;

struct Ep {
  void* c;
  int64_t ldc;
  bool f32;
  const float* bias;
  const float* colscale;
  const __half* res;
  int act;
  __device__ __forceinline__ float val(int m, int n, float v) const {
    v += bias ? bias[n] : 0.f;
    v = actf(v, act);
    if (colscale) v *= colscale[n];
    return v;
  }
  // 두 열: half 출력이면 half2 로(잔차도 half2 로 읽음)
  __device__ __forceinline__ void put2(int m, int n, float v0, float v1) const {
    const int64_t o = int64_t(m) * ldc + n;
    v0 = val(m, n, v0), v1 = val(m, n + 1, v1);
    if (res) {
      const float2 r = __half22float2(*reinterpret_cast<const __half2*>(res + o));
      v0 += r.x, v1 += r.y;
    }
    if (f32) *reinterpret_cast<float2*>(static_cast<float*>(c) + o) = make_float2(v0, v1);
    else *reinterpret_cast<__half2*>(static_cast<__half*>(c) + o) = __floats2half2_rn(v0, v1);
  }
  __device__ __forceinline__ void put(int m, int n, float v) const {
    v += bias ? bias[n] : 0.f;
    v = actf(v, act);
    if (colscale) v *= colscale[n];
    const int64_t o = int64_t(m) * ldc + n;
    if (res) v += __half2float(res[o]);
    if (f32) static_cast<float*>(c)[o] = v;
    else static_cast<__half*>(c)[o] = __float2half_rn(v);
  }
};

__global__ void __launch_bounds__(256) k_gemm(int M, int N, int K, const __half* A, int64_t lda, const __half* B, Ep ep) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  __half* As = reinterpret_cast<__half*>(smem_raw);
  __half* Bs = As + GST * GBM * GLD;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp >> 2, wn = warp & 3;
  const int bm = blockIdx.y * GBM, bn = blockIdx.x * GBN;
  const int nk = (K + GBK - 1) / GBK;
  auto load = [&](int st, int kt) {
    const int k0 = kt * GBK;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int c = tid + i * 256, r = c >> 2, kc = (c & 3) * 8;
      const int m = bm + r, k = k0 + kc, n = bn + r;
      const bool oka = m < M && k < K, okb = n < N && k < K;
      cp16(As + (st * GBM + r) * GLD + kc, oka ? A + int64_t(m) * lda + k : nullptr, oka, B);
      cp16(Bs + (st * GBN + r) * GLD + kc, okb ? B + int64_t(n) * K + k : nullptr, okb, B);
    }
  };
  float acc[4][4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.f;
#pragma unroll
  for (int s = 0; s < GST - 1; ++s) {
    if (s < nk) load(s, s);
    cp_commit();
  }
  for (int kt = 0; kt < nk; ++kt) {
    cp_wait<GST - 2>();
    __syncthreads();
    const int nx = kt + GST - 1;
    if (nx < nk) load(nx % GST, nx);
    cp_commit();
    const int st = kt % GST;
    const __half* as = As + st * GBM * GLD;
    const __half* bs = Bs + st * GBN * GLD;
#pragma unroll
    for (int ks = 0; ks < GBK; ks += 16) {
      unsigned a[4][4], b[4][2];
#pragma unroll
      for (int mt = 0; mt < 4; ++mt)
        ldsm4(a[mt][0], a[mt][1], a[mt][2], a[mt][3], as + (wm * 64 + mt * 16 + (lane & 15)) * GLD + ks + (lane >> 4) * 8);
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        const int nr = wn * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3);
        ldsm4(b[np * 2][0], b[np * 2][1], b[np * 2 + 1][0], b[np * 2 + 1][1], bs + nr * GLD + ks + ((lane >> 3) & 1) * 8);
      }
#pragma unroll
      for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) mma16816(acc[mt][nt], a[mt], b[nt][0], b[nt][1]);
    }
  }
  cp_wait<0>();
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int mt = 0; mt < 4; ++mt)
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int n = bn + wn * 32 + nt * 8 + 2 * t;
      if (n >= N) continue;
      const int m0 = bm + wm * 64 + mt * 16 + g;
      const bool v2 = n + 1 < N && !(ep.ldc & 1);
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int m = m0 + hh * 8;
        if (m >= M) continue;
        if (v2) ep.put2(m, n, acc[mt][nt][2 * hh], acc[mt][nt][2 * hh + 1]);
        else {
          ep.put(m, n, acc[mt][nt][2 * hh]);
          if (n + 1 < N) ep.put(m, n + 1, acc[mt][nt][2 * hh + 1]);
        }
      }
    }
}

// ---- 주의(FA2) ----
struct AttnP {
  const __half *q, *k, *v;
  __half* o;
  Strides sq, sk, sv, so;
  int H, Nq, Nk;
  float scale_log2;
  const float* bias;  // [H, Nq, Nk] 자연로그 척도
};

template <int D, int BC>
__global__ void __launch_bounds__(128) k_fa2(AttnP p) {
  constexpr int NW = 4, BR = 16 * NW, NT = NW * 32, LD = D + 8;
  extern __shared__ __align__(16) unsigned char sm[];
  __half* Qs = reinterpret_cast<__half*>(sm);
  __half* Ks = Qs + BR * LD;
  __half* Vs = Ks + BC * LD;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
  const int qt = blockIdx.x, bh = blockIdx.y, b = bh / p.H, h = bh % p.H;
  const __half* Q = p.q + b * p.sq.b + h * p.sq.h;
  const __half* K = p.k + b * p.sk.b + h * p.sk.h;
  const __half* V = p.v + b * p.sv.b + h * p.sv.h;
  const int q0 = qt * BR;
  constexpr int CH = D / 8;
  for (int c = tid; c < BR * CH; c += NT) {
    const int r = c / CH, d = (c % CH) * 8, qi = q0 + r;
    cp16(Qs + r * LD + d, Q + int64_t(qi) * p.sq.n + d, qi < p.Nq, p.q);
  }
  cp_commit();
  float o[D / 8][4];
#pragma unroll
  for (int i = 0; i < D / 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  float mrow[2] = {-INFINITY, -INFINITY}, lrow[2] = {0.f, 0.f};
  const int qr0 = q0 + w * 16 + g, qr1 = qr0 + 8;
  const float* bias0 = p.bias ? p.bias + (int64_t(h) * p.Nq + min(qr0, p.Nq - 1)) * p.Nk : nullptr;
  const float* bias1 = p.bias ? p.bias + (int64_t(h) * p.Nq + min(qr1, p.Nq - 1)) * p.Nk : nullptr;
  const int nkt = (p.Nk + BC - 1) / BC;
  for (int kt = 0; kt < nkt; ++kt) {
    const int k0 = kt * BC;
    for (int c = tid; c < BC * CH; c += NT) {
      const int r = c / CH, d = (c % CH) * 8, ki = k0 + r;
      cp16(Ks + r * LD + d, K + int64_t(ki) * p.sk.n + d, ki < p.Nk, p.k);
      cp16(Vs + r * LD + d, V + int64_t(ki) * p.sv.n + d, ki < p.Nk, p.v);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();
    float s[BC / 8][4];
#pragma unroll
    for (int j = 0; j < BC / 8; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < D / 16; ++kk) {
      unsigned a[4];
      ldsm4(a[0], a[1], a[2], a[3], Qs + (w * 16 + (lane & 15)) * LD + kk * 16 + (lane >> 4) * 8);
#pragma unroll
      for (int j = 0; j < BC / 8; j += 2) {
        unsigned b0, b1, b2, b3;
        ldsm4(b0, b1, b2, b3, Ks + (j * 8 + (lane & 7) + ((lane >> 4) << 3)) * LD + kk * 16 + ((lane >> 3) & 1) * 8);
        mma16816(s[j], a, b0, b1);
        mma16816(s[j + 1], a, b2, b3);
      }
    }
    float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int j = 0; j < BC / 8; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int ki = k0 + j * 8 + 2 * t + (e & 1);
        float v = s[j][e] * p.scale_log2;
        if (ki >= p.Nk) v = -INFINITY;
        else if (p.bias) v += (e < 2 ? bias0 : bias1)[ki] * 1.4426950408889634f;
        s[j][e] = v;
        mx[e >> 1] = fmaxf(mx[e >> 1], v);
      }
    float alpha[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffff, mx[r], 1));
      mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffff, mx[r], 2));
      const float mn = fmaxf(mrow[r], mx[r]);
      const float mu = mn == -INFINITY ? 0.f : mn;
      alpha[r] = exp2f(mrow[r] - mu);
      mrow[r] = mn;
      mx[r] = mu;
    }
    float ls[2] = {0.f, 0.f};
#pragma unroll
    for (int j = 0; j < BC / 8; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float pv = exp2f(s[j][e] - mx[e >> 1]);
        s[j][e] = pv;
        ls[e >> 1] += pv;
      }
    lrow[0] = lrow[0] * alpha[0] + ls[0];
    lrow[1] = lrow[1] * alpha[1] + ls[1];
#pragma unroll
    for (int i = 0; i < D / 8; ++i) {
      o[i][0] *= alpha[0];
      o[i][1] *= alpha[0];
      o[i][2] *= alpha[1];
      o[i][3] *= alpha[1];
    }
#pragma unroll
    for (int kb = 0; kb < BC / 16; ++kb) {
      unsigned a[4];
      __half2 h0 = __floats2half2_rn(s[2 * kb][0], s[2 * kb][1]), h1 = __floats2half2_rn(s[2 * kb][2], s[2 * kb][3]);
      __half2 h2 = __floats2half2_rn(s[2 * kb + 1][0], s[2 * kb + 1][1]), h3 = __floats2half2_rn(s[2 * kb + 1][2], s[2 * kb + 1][3]);
      a[0] = *reinterpret_cast<unsigned*>(&h0);
      a[1] = *reinterpret_cast<unsigned*>(&h1);
      a[2] = *reinterpret_cast<unsigned*>(&h2);
      a[3] = *reinterpret_cast<unsigned*>(&h3);
#pragma unroll
      for (int n = 0; n < D / 8; n += 2) {
        unsigned b0, b1, b2, b3;
        ldsm4t(b0, b1, b2, b3, Vs + (kb * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * LD + n * 8 + (lane >> 4) * 8);
        mma16816(o[n], a, b0, b1);
        mma16816(o[n + 1], a, b2, b3);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    lrow[r] += __shfl_xor_sync(0xffffffff, lrow[r], 1);
    lrow[r] += __shfl_xor_sync(0xffffffff, lrow[r], 2);
    lrow[r] = lrow[r] > 0.f ? 1.f / lrow[r] : 0.f;
  }
  __half* O = p.o + b * p.so.b + h * p.so.h;
#pragma unroll
  for (int n = 0; n < D / 8; ++n) {
    const int d = n * 8 + 2 * t;
    if (qr0 < p.Nq) *reinterpret_cast<__half2*>(O + int64_t(qr0) * p.so.n + d) = __floats2half2_rn(o[n][0] * lrow[0], o[n][1] * lrow[0]);
    if (qr1 < p.Nq) *reinterpret_cast<__half2*>(O + int64_t(qr1) * p.so.n + d) = __floats2half2_rn(o[n][2] * lrow[1], o[n][3] * lrow[1]);
  }
}

template <int D, int BC>
void launch_fa2(const AttnP& p, int B, cudaStream_t s) {
  constexpr int smem = (64 * (D + 8) + 2 * BC * (D + 8)) * 2;
  static bool once = (cudaFuncSetAttribute(k_fa2<D, BC>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem), true);
  (void)once;
  dim3 grid((p.Nq + 63) / 64, B * p.H);
  k_fa2<D, BC><<<grid, 128, smem, s>>>(p);
}

bool al16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; }
bool off() {
  static const bool o = getenv("PAM_OPS_SLOW") != nullptr;  // 비교용: 예전 커널로
  return o;
}

}  // namespace

bool gemm(const __half* A, int lda, const __half* W, const float* bias, const float* colscale, void* C, int ldc, bool out_f32, const __half* res,
          int M, int N, int K, Act a, cudaStream_t s) {
  if (off() || K % 8 || lda % 8 || !al16(A) || !al16(W) || (reinterpret_cast<uintptr_t>(C) & 7) || (res && (reinterpret_cast<uintptr_t>(res) & 3))) return false;
  // 128×128 타일이 SM 수(70)의 두 배보다 적으면 예전 64×64 판이 더 빠름(작은 M · N)
  if (int64_t((M + GBM - 1) / GBM) * ((N + GBN - 1) / GBN) < 140) return false;
  static bool once = (cudaFuncSetAttribute(k_gemm, cudaFuncAttributeMaxDynamicSharedMemorySize, GSMEM), true);
  (void)once;
  Ep ep{C, ldc, out_f32, bias, colscale, res, int(a)};
  dim3 grid((N + GBN - 1) / GBN, (M + GBM - 1) / GBM);
  k_gemm<<<grid, 256, GSMEM, s>>>(M, N, K, A, lda, W, ep);
  return true;
}

bool attention(const __half* q, Strides sq, const __half* k, Strides sk, const __half* v, Strides sv, __half* o, Strides so, int B, int H, int Nq,
               int Nk, int D, float scale, const float* bias, cudaStream_t s) {
  if (off()) return false;
  auto m8 = [](const Strides& x) { return x.b % 8 == 0 && x.h % 8 == 0 && x.n % 8 == 0; };
  if (!m8(sq) || !m8(sk) || !m8(sv) || so.n % 2 || so.h % 2 || so.b % 2 || !al16(q) || !al16(k) || !al16(v)) return false;
  AttnP p{q, k, v, o, sq, sk, sv, so, H, Nq, Nk, scale * 1.4426950408889634f, bias};
  switch (D) {
    case 16: launch_fa2<16, 64>(p, B, s); return true;
    case 32: launch_fa2<32, 64>(p, B, s); return true;
    case 64: launch_fa2<64, 64>(p, B, s); return true;
    case 80: launch_fa2<80, 64>(p, B, s); return true;
    case 128: launch_fa2<128, 64>(p, B, s); return true;
    default: return false;
  }
}

}  // namespace pam::ops::fast
