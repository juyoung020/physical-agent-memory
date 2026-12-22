// 텐서코어 GEMM(mma.sync m16n8k16, f16 입력 · f32 누산, cp.async 3단 파이프라인).
// C[z][m][n] = Σ_k A[z][m][k] · B[z][n][k]  (B = 가중치 [out, in] 행 우선)
// A 적재기(행 우선 / NHWC 합성곱 암묵 im2col)와 출력 처리기(편향 · 활성 · 잔차 · 픽셀 섞기)는 템플릿.
#pragma once
#include <cuda_fp16.h>

#include <cstdint>

#include "kern.hpp"

namespace sam3 {

__device__ __forceinline__ float act_apply(float v, int a) {
  if (a == ACT_RELU) return v > 0.f ? v : 0.f;
  if (a == ACT_GELU) return 0.5f * v * (1.f + erff(v * 0.70710678118654752f));
  return v;
}

// ---- A 적재기: 16바이트(8 half) 조각 주소. k 는 8 의 배수 ----
struct ARow {
  const __half* p;
  int64_t ld, zs;
  __device__ __forceinline__ const __half* at(int z, int m, int k) const { return p + z * zs + int64_t(m) * ld + k; }
};
// NHWC 입력의 KxK 합성곱(암묵 im2col). k = (ky*KW + kx)*C + c, C 는 8 의 배수
struct AConv {
  const __half* in;
  int H, W, C, KW, stride, pad, OW;
  int64_t zs;
  __device__ __forceinline__ const __half* at(int z, int m, int k) const {
    const int oy = m / OW, ox = m - oy * OW;
    const int tap = k / C, c = k - tap * C;
    const int ky = tap / KW, kx = tap - ky * KW;
    const int iy = oy * stride - pad + ky, ix = ox * stride - pad + kx;
    if (iy < 0 || iy >= H || ix < 0 || ix >= W) return nullptr;
    return in + z * zs + (int64_t(iy) * W + ix) * C + c;
  }
};

// ---- 출력 처리기 ----
// 일반: v = α·acc + bias[n] → 활성 → (+ res) → C(half 또는 float)
template <class OutT>
struct EStd {
  OutT* c;
  int64_t ldc, zc;
  const float* bias;
  int act;
  const float* res;  // f32 잔차(없으면 null). res == c(float) 면 제자리 더하기
  int64_t ldr, zr;
  float alpha;
  __device__ __forceinline__ void put(int z, int m, int n, float v) const {
    v = v * alpha + (bias ? bias[n] : 0.f);
    v = act_apply(v, act);
    if (res) v += res[z * zr + int64_t(m) * ldr + n];
    c[z * zc + int64_t(m) * ldc + n] = OutT(v);
  }
  __device__ __forceinline__ void operator()(int z, int m, int n, float v0, float v1, bool two) const {
    put(z, m, n, v0);
    if (two) put(z, m, n + 1, v1);
  }
};
template <>
__device__ __forceinline__ void EStd<__half>::put(int z, int m, int n, float v) const {
  v = v * alpha + (bias ? bias[n] : 0.f);
  v = act_apply(v, act);
  if (res) v += res[z * zr + int64_t(m) * ldr + n];
  c[z * zc + int64_t(m) * ldc + n] = __float2half_rn(v);
}
// half 출력: 두 열을 한 번에(half2) 씀
template <>
__device__ __forceinline__ void EStd<__half>::operator()(int z, int m, int n, float v0, float v1, bool two) const {
  if (!two || (ldc & 1) || res) {
    put(z, m, n, v0);
    if (two) put(z, m, n + 1, v1);
    return;
  }
  v0 = v0 * alpha + (bias ? bias[n] : 0.f);
  v1 = v1 * alpha + (bias ? bias[n + 1] : 0.f);
  v0 = act_apply(v0, act), v1 = act_apply(v1, act);
  *reinterpret_cast<__half2*>(c + z * zc + int64_t(m) * ldc + n) = __floats2half2_rn(v0, v1);
}
// 2x2 보폭 2 역합성곱: m = y*W + x, n = (dy*2+dx)*Co + co → out[(2y+dy)*2W + 2x+dx][co] (NHWC half)
// + bias[co] (+ skip NHWC half) → 활성
struct EDeconv {
  __half* out;
  int W, Co;
  int64_t zo;
  const float* bias;
  const __half* skip;
  int64_t zs;  // skip 배치 간격(0 = 모든 배치에 같은 skip)
  int act;
  __device__ __forceinline__ void put(int z, int m, int n, float v) const {
    const int y = m / W, x = m - y * W;
    const int t = n / Co, co = n - t * Co, dy = t >> 1, dx = t & 1;
    const int64_t o = (int64_t(2 * y + dy) * (2 * W) + 2 * x + dx) * Co + co;
    v += bias[co];
    if (skip) v += __half2float(skip[z * zs + o]);
    out[z * zo + o] = __float2half_rn(act_apply(v, act));
  }
  __device__ __forceinline__ void operator()(int z, int m, int n, float v0, float v1, bool two) const {
    put(z, m, n, v0);
    if (two) put(z, m, n + 1, v1);
  }
};

// 2× 올림 합성곱(출력 32 채널)의 결과를 쓰지 않고 바로 마스크로: 출력 화소마다 v = f16(act(acc + 편향 + skip)) 32 채널을
// 하이퍼네트워크 벡터 hyper[z][k][32](k = k0..3)와 내적해 masks[z][k][화소](f32)에 씀. 타일 열(GBN 128) = 하위 화소 4 × 채널 32 라
// 워프 하나가 하위 화소 하나의 32 채널을 다 들고 있고, 한 행의 32 채널은 같은 g 의 레인 4 개에 나뉘어 있어 그 넷만 더하면 됨
struct EDeconvMask {
  float* masks;
  int W;
  int64_t zm;  // masks 배치 간격
  const float* bias;
  const __half* skip;
  int64_t zs;
  int act;
  const __half* hyper;  // [z][4][32]
  int k0;
};
template <class EP>
struct IsRowDot {
  static constexpr bool value = false;
};
template <>
struct IsRowDot<EDeconvMask> {
  static constexpr bool value = true;
};

// ---- 커널 ----
constexpr int GBM = 128, GBN = 128, GBK = 32, GST = 3, GPAD = 8, GLD = GBK + GPAD;
constexpr int GSMEM = GST * (GBM + GBN) * GLD * 2;

// ok 가 아니면 0 으로 채움(fb = 읽지 않는 유효 전역 주소)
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
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldsm4t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
  const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma16816(float* c, const unsigned* a, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma16816h(unsigned* c, const unsigned* a, unsigned b0, unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(c[0]), "+r"(c[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// ACC16: F16 누산(빠르지만 공식과 차이가 커짐, 선택 옵션)
template <class AL, class EP, bool ACC16 = false>
__global__ void __launch_bounds__(256) k_gemm(int M, int N, int K, AL A, const __half* B, int64_t ldb, int64_t zb, EP ep) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  __half* As = reinterpret_cast<__half*>(smem_raw);
  __half* Bs = As + GST * GBM * GLD;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp >> 2, wn = warp & 3;
  const int bm = blockIdx.y * GBM, bn = blockIdx.x * GBN, z = blockIdx.z;
  const __half* Bz = B + z * zb;
  const int nk = (K + GBK - 1) / GBK;

  auto load = [&](int st, int kt) {
    const int k0 = kt * GBK;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int c = tid + i * 256, r = c >> 2, kc = (c & 3) * 8;
      const int m = bm + r, k = k0 + kc;
      const __half* src = (m < M && k < K) ? A.at(z, m, k) : nullptr;
      cp16(As + (st * GBM + r) * GLD + kc, src, src != nullptr, B);
      const int n = bn + r;
      const bool okb = n < N && k < K;
      cp16(Bs + (st * GBN + r) * GLD + kc, okb ? Bz + int64_t(n) * ldb + k : nullptr, okb, B);
    }
  };

  float acc[4][4][4];
  unsigned acch[4][4][2];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.f;
      acch[i][j][0] = acch[i][j][1] = 0u;
    }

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
        for (int nt = 0; nt < 4; ++nt) {
          if constexpr (ACC16)
            mma16816h(acch[mt][nt], a[mt], b[nt][0], b[nt][1]);
          else
            mma16816(acc[mt][nt], a[mt], b[nt][0], b[nt][1]);
        }
    }
  }
  cp_wait<0>();
  if constexpr (ACC16) {
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const float2 lo = __half22float2(*reinterpret_cast<__half2*>(&acch[mt][nt][0]));
        const float2 hi = __half22float2(*reinterpret_cast<__half2*>(&acch[mt][nt][1]));
        acc[mt][nt][0] = lo.x, acc[mt][nt][1] = lo.y, acc[mt][nt][2] = hi.x, acc[mt][nt][3] = hi.y;
      }
  }
  const int g = lane >> 2, t = lane & 3;
  if constexpr (IsRowDot<EP>::value) {
    // 워프 wn = 하위 화소(dy, dx), 레인 (g, t) 가 행 g · g + 8 의 채널 nt·8 + 2t + {0, 1} 을 들고 있음
    const int dy = wn >> 1, dx = wn & 1;
    const __half* hy = ep.hyper + int64_t(z) * 128;
    const int64_t A = int64_t(4) * M;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        const int m = bm + wm * 64 + mt * 16 + g + hr * 8;
        const int y = m / ep.W, x = m - (m / ep.W) * ep.W;
        const int64_t px = int64_t(2 * y + dy) * (2 * ep.W) + 2 * x + dx;
        float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            const int co = nt * 8 + 2 * t + q;
            float v = acc[mt][nt][hr * 2 + q] + ep.bias[co];
            if (ep.skip && m < M) v += __half2float(ep.skip[z * ep.zs + px * 32 + co]);
            const float u = __half2float(__float2half_rn(act_apply(v, ep.act)));
#pragma unroll
            for (int k = 0; k < 4; ++k)
              if (k >= ep.k0) d[k] += __half2float(hy[k * 32 + co]) * u;
          }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          d[k] += __shfl_xor_sync(0xffffffffu, d[k], 1);
          d[k] += __shfl_xor_sync(0xffffffffu, d[k], 2);
        }
        if (t == 0 && m < M)
          for (int k = ep.k0; k < 4; ++k) ep.masks[z * ep.zm + k * A + px] = d[k];
      }
  } else {
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int n = bn + wn * 32 + nt * 8 + 2 * t;
        if (n >= N) continue;
        const bool two = n + 1 < N;
        const int m0 = bm + wm * 64 + mt * 16 + g;
        if (m0 < M) ep(z, m0, n, acc[mt][nt][0], acc[mt][nt][1], two);
        if (m0 + 8 < M) ep(z, m0 + 8, n, acc[mt][nt][2], acc[mt][nt][3], two);
      }
  }
}

extern bool g_acc16;  // F16 누산 옵션(Sam3::Options::f16_accum)
template <class AL, class EP>
void gemm_launch(cudaStream_t s, int M, int N, int K, int batch, const AL& a, const __half* B, int64_t ldb, int64_t zb, const EP& ep) {
  static bool once = [] {
    cudaFuncSetAttribute(k_gemm<AL, EP, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, GSMEM);
    cudaFuncSetAttribute(k_gemm<AL, EP, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, GSMEM);
    return true;
  }();
  (void)once;
  dim3 grid((N + GBN - 1) / GBN, (M + GBM - 1) / GBM, batch);
  if (g_acc16 && K >= 64)
    k_gemm<AL, EP, true><<<grid, 256, GSMEM, s>>>(M, N, K, a, B, ldb, zb, ep);
  else
    k_gemm<AL, EP, false><<<grid, 256, GSMEM, s>>>(M, N, K, a, B, ldb, zb, ep);
}

}  // namespace sam3
