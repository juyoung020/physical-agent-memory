// 점 격자 전용 마스크 디코더 커널. 점마다 따로인 사진 토큰 [B][5184][256] 을 읽고 쓰는 횟수가 시간을 정하므로, 사진 토큰을 Q · K · V 로 투영해
// 쓰는 대신 토큰 쪽 행렬을 사진 토큰 차원(256)으로 옮겨 곱한다(점마다 토큰 8 개 × 머리 8 개 = 64 행뿐):
//   토큰 → 사진: 점수 = q·(Wk (x + 위치) + bk) = (Wkᵀ q)·x + q·T,  T = Wk 위치 + bk (모델마다 한 번).  Σ p·(Wv x + bv) = Wv (Σ p·x) + bv
//   사진 → 토큰: 점수 = (Wqᵀ k)·x + k·T,  출력 = Σ p·(Wo v) + bo
// 사진 하나에 점 여럿이 함께 읽는 표(T · 첫 층 입력 · 올림 skip)는 같은 화소 행의 블록들이 이어 돌게(격자 x = 점) 해 L2 에서 읽는다.
// 행: 머리 h · 토큰 j → h·8 + j
#include <algorithm>
#include <cmath>

#include "gemm.cuh"
#include "kern.hpp"

namespace sam3 {
namespace {

constexpr int NP = 5184, C = 256, HJ = 64, DI = 128, HD = 16;

// 사진 토큰 256 + 표 128 을 이어 붙인 A 행(384 칸)
struct ACat {
  const __half* x;
  int64_t zs;
  const __half* t;
  __device__ __forceinline__ const __half* at(int z, int m, int k) const { return k < C ? x + z * zs + int64_t(m) * C + k : t + int64_t(m) * DI + (k - C); }
};

// 곱 누적은 k 32 칸마다 f16(GeForce 텐서 코어에서 f32 누적의 두 배 속도), 그 합은 f32
__device__ __forceinline__ void add_h(float* c, const unsigned* h) {
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&h[0])), b = __half22float2(*reinterpret_cast<const __half2*>(&h[1]));
  c[0] += a.x, c[1] += a.y, c[2] += b.x, c[3] += b.y;
}

// 타일은 레지스터 · 공유 메모리가 SM 마다 블록 둘이 들어가는 크기로 고른다(한 블록이 읽기 · 장벽을 기다릴 때 다른 블록이 곱함).
// 텐서 코어 곱(블록 BM 행 × BN 열, 8 워프, K 32 칸씩 NS 단): 워프가 맡은 행 = wm·(BM/WM) + mt·16 + {g, g + 8}, 열 = wn·32 + nt·8 + 2t + {0, 1}
template <int BM, int BN>
struct Tile {
  static constexpr int WN = BN / 32, WM = 8 / WN, WR = BM / WM, MT = WR / 16;
};
template <int BM, int BN>
constexpr int tile_smem(int ns) { return ns * (BM + BN) * GLD * 2; }
template <int BM, int BN, int NS, class AL>
__device__ __forceinline__ void tile_acc(float (&acc)[Tile<BM, BN>::MT][4][4], __half* As, const AL& A, int z, int bm, int M, const __half* B, int64_t ldb,
                                         int bn, int N, int K) {
  using TL = Tile<BM, BN>;
  constexpr int MT = TL::MT;
  __half* Bs = As + NS * BM * GLD;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp / TL::WN, wn = warp % TL::WN;
  const int nk = (K + GBK - 1) / GBK;
  auto load = [&](int st, int kt) {
    const int k0 = kt * GBK;
    for (int c = tid; c < BM * 4; c += 256) {
      const int r = c >> 2, kc = (c & 3) * 8, m = bm + r, k = k0 + kc;
      const bool ok = m < M && k < K;
      cp16(As + (st * BM + r) * GLD + kc, ok ? A.at(z, m, k) : nullptr, ok, B);
    }
    for (int c = tid; c < BN * 4; c += 256) {
      const int r = c >> 2, kc = (c & 3) * 8, n = bn + r, k = k0 + kc;
      const bool ok = n < N && k < K;
      cp16(Bs + (st * BN + r) * GLD + kc, ok ? B + int64_t(n) * ldb + k : nullptr, ok, B);
    }
  };
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.f;
#pragma unroll
  for (int s = 0; s < NS - 1; ++s) {
    if (s < nk) load(s, s);
    cp_commit();
  }
  for (int kt = 0; kt < nk; ++kt) {
    cp_wait<NS - 2>();
    __syncthreads();
    const int nx = kt + NS - 1;
    if (nx < nk) load(nx % NS, nx);
    cp_commit();
    const __half* as = As + (kt % NS) * BM * GLD;
    const __half* bs = Bs + (kt % NS) * BN * GLD;
    unsigned h[MT][4][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) h[mt][nt][0] = h[mt][nt][1] = 0u;
#pragma unroll
    for (int ks = 0; ks < GBK; ks += 16) {
      unsigned a[MT][4], b[4][2];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
        ldsm4(a[mt][0], a[mt][1], a[mt][2], a[mt][3], as + (wm * TL::WR + mt * 16 + (lane & 15)) * GLD + ks + (lane >> 4) * 8);
#pragma unroll
      for (int np = 0; np < 2; ++np)
        ldsm4(b[np * 2][0], b[np * 2][1], b[np * 2 + 1][0], b[np * 2 + 1][1],
              bs + (wn * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3)) * GLD + ks + ((lane >> 3) & 1) * 8);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) mma16816h(h[mt][nt], a[mt], b[nt][0], b[nt][1]);
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) add_h(acc[mt][nt], h[mt][nt]);
  }
  cp_wait<0>();
}

// 사진 → 토큰 주의의 확률: 화소마다 머리 8 개 × 토큰 8 개. A · Bᵀ(열 h·8 + j) → 머리마다 8 칸 softmax → P [점][5184][64] f16.
// SHARED(A 가 모든 점에 같음): 열을 점 여럿(N = 64·B)으로 이어 한 번에
template <int BN, bool SHARED, class AL>
__global__ void __launch_bounds__(256) k_prob(AL A, const __half* Q, int K, int B, float sc, __half* P) {
  extern __shared__ __align__(16) unsigned char sm[];
  using TL = Tile<128, BN>;
  const int z = SHARED ? 0 : blockIdx.x, bn = SHARED ? blockIdx.x * BN : 0, bm = blockIdx.y * 128, N = SHARED ? HJ * B : HJ;
  float acc[TL::MT][4][4];
  tile_acc<128, BN, 3>(acc, reinterpret_cast<__half*>(sm), A, z, bm, NP, SHARED ? Q : Q + int64_t(z) * HJ * K, K, bn, N, K);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int wm = warp / TL::WN, wn = warp % TL::WN;
#pragma unroll
  for (int mt = 0; mt < TL::MT; ++mt)
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int m = bm + wm * TL::WR + mt * 16 + g + hr * 8;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int n = bn + wn * 32 + nt * 8 + 2 * t;
        float a = acc[mt][nt][hr * 2] * sc, b = acc[mt][nt][hr * 2 + 1] * sc, mx = fmaxf(a, b);
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        a = exp2f(a - mx), b = exp2f(b - mx);
        float s = a + b;
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        s = 1.f / s;
        if (m < NP && n < N)
          *reinterpret_cast<__half2*>(P + (int64_t(z + n / HJ) * NP + m) * HJ + n % HJ) = __floats2half2_rn(a * s, b * s);
      }
    }
}

// 행 합(열이 워프 여럿에 나뉨): 워프마다 자기 몫을 공유 메모리에 적고 함께 더함
template <int NW>
__device__ __forceinline__ float row_total(const float* sh) {
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < NW; ++i) s += sh[i];
  return s;
}

// 사진 → 토큰 주의의 뒷부분을 한 번에: y = LN(P · VO + bo + 잔차). VO [점][256][64] = Wo · v. 블록 = 화소 32 행 × 256 열 전부
template <class R>
__global__ void __launch_bounds__(256) k_prob_out(const __half* P, const __half* VO, const float* bias, const R* res, int64_t zr, const float* lg,
                                                  const float* lb, float eps, __half* y) {
  extern __shared__ __align__(16) unsigned char sm[];
  __shared__ float sh[32][8];
  const int z = blockIdx.x, bm = blockIdx.y * 32;
  float acc[2][4][4];
  tile_acc<32, 256, 2>(acc, reinterpret_cast<__half*>(sm), ARow{P, HJ, int64_t(NP) * HJ}, z, bm, NP, VO + int64_t(z) * C * HJ, HJ, 0, C, HJ);
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const R* rz = res + z * zr;
  __half* yz = y + int64_t(z) * NP * C;
  float mean[2][2];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int r = mt * 16 + g + hr * 8;
      float s = 0.f;
      if (bm + r < NP) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int n = w * 32 + nt * 8 + 2 * t;
          const R* p = rz + int64_t(bm + r) * C + n;
          float2 v;
          if constexpr (sizeof(R) == 2)
            v = __half22float2(*reinterpret_cast<const __half2*>(p));
          else
            v = *reinterpret_cast<const float2*>(p);
          acc[mt][nt][hr * 2] = acc[mt][nt][hr * 2] + bias[n] + v.x;
          acc[mt][nt][hr * 2 + 1] = acc[mt][nt][hr * 2 + 1] + bias[n + 1] + v.y;
          s += acc[mt][nt][hr * 2] + acc[mt][nt][hr * 2 + 1];
        }
      }
      s += __shfl_xor_sync(0xffffffffu, s, 1);
      s += __shfl_xor_sync(0xffffffffu, s, 2);
      if (t == 0) sh[r][w] = s;
    }
  __syncthreads();
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) mean[mt][hr] = row_total<8>(sh[mt * 16 + g + hr * 8]) / C;
  __syncthreads();
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      float s = 0.f;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const float a = acc[mt][nt][hr * 2] - mean[mt][hr], b = acc[mt][nt][hr * 2 + 1] - mean[mt][hr];
        s += a * a + b * b;
      }
      s += __shfl_xor_sync(0xffffffffu, s, 1);
      s += __shfl_xor_sync(0xffffffffu, s, 2);
      if (t == 0) sh[mt * 16 + g + hr * 8][w] = s;
    }
  __syncthreads();
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int r = mt * 16 + g + hr * 8;
      if (bm + r >= NP) continue;
      const float inv = rsqrtf(row_total<8>(sh[r]) / C + eps);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int n = w * 32 + nt * 8 + 2 * t;
        *reinterpret_cast<__half2*>(yz + int64_t(bm + r) * C + n) =
            __floats2half2_rn((acc[mt][nt][hr * 2] - mean[mt][hr]) * inv * lg[n] + lb[n], (acc[mt][nt][hr * 2 + 1] - mean[mt][hr]) * inv * lg[n + 1] + lb[n + 1]);
      }
    }
}

// 토큰 → 사진 주의(flash): 블록 = 점 하나의 64 행 × 화소 구간 하나(키 32 개씩, 두 겹으로 미리 부름). 키 = 값 = 사진 토큰(256) + 표(머리 둘 몫 32 칸).
// 구간마다 (최대 점수, 확률 합, Σ p·x)를 남기고 k_look_out 이 합침
constexpr int LKB = 32, LKL = C + DI + 8;
constexpr int LKS = 2 * LKB * LKL * 2;
__global__ void __launch_bounds__(128) k_look(const __half* X, int64_t zx, const __half* T, const __half* Q, float sc, int seg, float* O, float* ML) {
  extern __shared__ __align__(16) unsigned char smr[];
  __half* sm = reinterpret_cast<__half*>(smr);
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
  const int z = blockIdx.x, sg = blockIdx.y;
  const int nt_all = NP / LKB, c0 = nt_all * sg / seg, c1 = nt_all * (sg + 1) / seg;
  const __half* x = X + z * zx;
  // 질의 [64][384] → 레지스터: 앞 256 칸 + 이 워프의 머리 둘(2w, 2w + 1) 몫 표 칸 32
  constexpr int QC = 36, QL = C + 32 + 8;
  const __half* q = Q + int64_t(z) * HJ * (C + DI);
  for (int c = tid; c < HJ * QC; c += 128) {
    const int r = c / QC, d = (c % QC) * 8;
    cp16(sm + r * QL + d, q + int64_t(r) * (C + DI) + (d < C ? d : d + (r >> 4) * 32), true, Q);
  }
  cp_commit();
  cp_wait<0>();
  __syncthreads();
  unsigned qa[18][4];
#pragma unroll
  for (int kk = 0; kk < 18; ++kk) ldsm4(qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], sm + (w * 16 + (lane & 15)) * QL + kk * 16 + (lane >> 4) * 8);
  __syncthreads();
  auto load = [&](int buf, int kt) {
    __half* s = sm + buf * LKB * LKL;
    for (int c = tid; c < LKB * 48; c += 128) {
      const int r = c / 48, d = (c % 48) * 8, m = kt * LKB + r;
      cp16(s + r * LKL + d, d < C ? x + int64_t(m) * C + d : T + int64_t(m) * DI + (d - C), true, Q);
    }
  };
  float o[C / 8][4];
#pragma unroll
  for (int i = 0; i < C / 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  float mrow[2] = {-INFINITY, -INFINITY}, lrow[2] = {0.f, 0.f};
  load(0, c0);
  cp_commit();
  for (int kt = c0; kt < c1; ++kt) {
    const int bi = (kt - c0) & 1;
    if (kt + 1 < c1) load(bi ^ 1, kt + 1);
    cp_commit();
    cp_wait<1>();
    __syncthreads();
    const __half* k = sm + bi * LKB * LKL;
    float s[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < 18; ++kk) {
      const int kc = kk < 16 ? kk * 16 : C + w * 32 + (kk - 16) * 16;
#pragma unroll
      for (int j = 0; j < 4; j += 2) {
        unsigned b0, b1, b2, b3;
        ldsm4(b0, b1, b2, b3, k + (j * 8 + (lane & 7) + ((lane >> 4) << 3)) * LKL + kc + ((lane >> 3) & 1) * 8);
        mma16816(s[j], qa[kk], b0, b1);
        mma16816(s[j + 1], qa[kk], b2, b3);
      }
    }
    float mx[2] = {-INFINITY, -INFINITY}, alpha[2], ls[2] = {0.f, 0.f};
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) s[j][e] *= sc, mx[e >> 1] = fmaxf(mx[e >> 1], s[j][e]);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 1));
      mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 2));
      mx[r] = fmaxf(mrow[r], mx[r]);
      alpha[r] = exp2f(mrow[r] - mx[r]);
      mrow[r] = mx[r];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) s[j][e] = exp2f(s[j][e] - mx[e >> 1]), ls[e >> 1] += s[j][e];
    lrow[0] = lrow[0] * alpha[0] + ls[0], lrow[1] = lrow[1] * alpha[1] + ls[1];
#pragma unroll
    for (int i = 0; i < C / 8; ++i) o[i][0] *= alpha[0], o[i][1] *= alpha[0], o[i][2] *= alpha[1], o[i][3] *= alpha[1];
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      unsigned a[4];
      __half2 h0 = __floats2half2_rn(s[2 * kb][0], s[2 * kb][1]), h1 = __floats2half2_rn(s[2 * kb][2], s[2 * kb][3]);
      __half2 h2 = __floats2half2_rn(s[2 * kb + 1][0], s[2 * kb + 1][1]), h3 = __floats2half2_rn(s[2 * kb + 1][2], s[2 * kb + 1][3]);
      a[0] = *reinterpret_cast<unsigned*>(&h0), a[1] = *reinterpret_cast<unsigned*>(&h1);
      a[2] = *reinterpret_cast<unsigned*>(&h2), a[3] = *reinterpret_cast<unsigned*>(&h3);
#pragma unroll
      for (int n = 0; n < C / 8; n += 2) {
        unsigned b0, b1, b2, b3;
        ldsm4t(b0, b1, b2, b3, k + (kb * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * LKL + n * 8 + (lane >> 4) * 8);
        mma16816(o[n], a, b0, b1);
        mma16816(o[n + 1], a, b2, b3);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    lrow[r] += __shfl_xor_sync(0xffffffffu, lrow[r], 1);
    lrow[r] += __shfl_xor_sync(0xffffffffu, lrow[r], 2);
    const int64_t row = (int64_t(z) * seg + sg) * HJ + w * 16 + g + r * 8;
    if (t == 0) ML[row * 2] = mrow[r], ML[row * 2 + 1] = lrow[r];
#pragma unroll
    for (int n = 0; n < C / 8; ++n) *reinterpret_cast<float2*>(O + row * C + n * 8 + 2 * t) = make_float2(o[n][r * 2], o[n][r * 2 + 1]);
  }
}
// 구간 합치기 + 값 투영: 블록 = (점, 행 h·8 + j). out [점·8 + j][h·16 + d] = Wv (Σ p·x / Σ p) + bv
__global__ void k_look_out(const float* O, const float* ML, int seg, const __half* Wv, const float* bv, __half* out) {
  __shared__ float sh[8][HD];
  const int z = blockIdx.y, r = blockIdx.x, h = r >> 3, j = r & 7, c = threadIdx.x, w = c >> 5;
  float mx = -INFINITY, l = 0.f, a = 0.f;
  for (int s = 0; s < seg; ++s) mx = fmaxf(mx, ML[((int64_t(z) * seg + s) * HJ + r) * 2]);
  for (int s = 0; s < seg; ++s) {
    const int64_t row = (int64_t(z) * seg + s) * HJ + r;
    const float f = exp2f(ML[row * 2] - mx);
    l += f * ML[row * 2 + 1];
    a += f * O[row * C + c];
  }
  a /= l;
#pragma unroll
  for (int d = 0; d < HD; ++d) {
    float v = a * __half2float(Wv[(h * HD + d) * C + c]);
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((c & 31) == 0) sh[w][d] = v;
  }
  __syncthreads();
  if (c < HD) {
    float v = bv[h * HD + c];
    for (int i = 0; i < 8; ++i) v += sh[i][c];
    out[(int64_t(z) * 8 + j) * DI + h * HD + c] = __float2half_rn(v);
  }
}

// 토큰 쪽 행(q 또는 k) [점·8 + j][128] → [점][h·8 + j][W 가 있으면 256 칸 Wᵀ·q_h][128 칸: 머리 h 자리만 q_h, 나머지 0]
__global__ void k_lift(const __half* q, const __half* W, int64_t n, __half* out) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= n) return;
  const int L = W ? C + DI : DI;
  const int c = int(i % L);
  const int64_t row = i / L;
  const int j = int(row & 7), h = int((row >> 3) & 7);
  const __half* qr = q + (row / HJ * 8 + j) * DI;
  const int d = c - (L - DI);
  if (d >= 0) {
    out[i] = d / HD == h ? qr[d] : __float2half_rn(0.f);
    return;
  }
  float v = 0.f;
#pragma unroll
  for (int e = 0; e < HD; ++e) v += __half2float(qr[h * HD + e]) * __half2float(W[(h * HD + e) * C + c]);
  out[i] = __float2half_rn(v);
}
// VO [점][256][h·8 + j] = Σ_d Wo[c][h·16 + d] · v[점·8 + j][h·16 + d]
__global__ void k_lift_v(const __half* v, const __half* Wo, int64_t n, __half* out) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= n) return;
  const int hj = int(i % HJ), h = hj >> 3, j = hj & 7, c = int(i / HJ % C);
  const int64_t z = i / (HJ * C);
  float a = 0.f;
#pragma unroll
  for (int e = 0; e < HD; ++e) a += __half2float(v[(z * 8 + j) * DI + h * HD + e]) * __half2float(Wo[c * DI + h * HD + e]);
  out[i] = __float2half_rn(a);
}

// 예측 IoU 로짓이 문턱을 넘는 마스크(1–3)가 하나라도 있는 점만 앞으로 모음: sel[0..n) = 묶음 안 점 번호, sel[B] = n
__global__ void k_gate(const float* iou, float thr, int B, int* sel) {
  if (threadIdx.x) return;
  int n = 0;
  for (int b = 0; b < B; ++b)
    if (iou[b * 4 + 1] > thr || iou[b * 4 + 2] > thr || iou[b * 4 + 3] > thr) sel[n++] = b;
  sel[B] = n;
}

// 첫 2× 올림(256 → 64 채널) + skip + LN + GELU 를 한 번에: x [점][5184][256] → y [칸][144·144][64]. 칸 = sel 차례(없는 칸의 블록은 바로 끝)
__global__ void __launch_bounds__(256) k_up1(const __half* x, const int* sel, int B, const __half* W, const float* bias, const __half* skip,
                                             const float* lg, const float* lb, float eps, __half* y) {
  extern __shared__ __align__(16) unsigned char sm[];
  __shared__ float sh[2][64][2];
  const int slot = blockIdx.x;
  if (slot >= sel[B]) return;
  const int z = sel[slot], bm = blockIdx.y * 64, bn = blockIdx.z * 128;
  float acc[2][4][4];
  tile_acc<64, 128, 3>(acc, reinterpret_cast<__half*>(sm), ARow{x, C, int64_t(NP) * C}, z, bm, NP, W, C, bn, C, C);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, wm = warp >> 2, wn = warp & 3;
  const int tap = (bn + wn * 32) / 64, dy = tap >> 1, dx = tap & 1, half = wn & 1, c0 = half * 32 + 2 * t;
  __half* yz = y + int64_t(slot) * 4 * NP * 64;
  auto px = [&](int m) { return (int64_t(2 * (m / 72) + dy) * 144 + 2 * (m % 72) + dx) * 64; };
  float mean[2][2];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int r = wm * 32 + mt * 16 + g + hr * 8, m = bm + r;
      float s = 0.f;
      if (m < NP) {
        const int64_t o = px(m) + c0;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int co = c0 + nt * 8;
          const float2 k = __half22float2(*reinterpret_cast<const __half2*>(skip + o + nt * 8));
          const float2 v = __half22float2(__floats2half2_rn(acc[mt][nt][hr * 2] + bias[co] + k.x, acc[mt][nt][hr * 2 + 1] + bias[co + 1] + k.y));
          acc[mt][nt][hr * 2] = v.x, acc[mt][nt][hr * 2 + 1] = v.y;
          s += v.x + v.y;
        }
      }
      s += __shfl_xor_sync(0xffffffffu, s, 1);
      s += __shfl_xor_sync(0xffffffffu, s, 2);
      if (t == 0) sh[wn >> 1][r][half] = s;
    }
  __syncthreads();
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) mean[mt][hr] = row_total<2>(sh[wn >> 1][wm * 32 + mt * 16 + g + hr * 8]) / 64.f;
  __syncthreads();
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      float s = 0.f;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const float a = acc[mt][nt][hr * 2] - mean[mt][hr], b = acc[mt][nt][hr * 2 + 1] - mean[mt][hr];
        s += a * a + b * b;
      }
      s += __shfl_xor_sync(0xffffffffu, s, 1);
      s += __shfl_xor_sync(0xffffffffu, s, 2);
      if (t == 0) sh[wn >> 1][wm * 32 + mt * 16 + g + hr * 8][half] = s;
    }
  __syncthreads();
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int r = wm * 32 + mt * 16 + g + hr * 8, m = bm + r;
      if (m >= NP) continue;
      const float inv = rsqrtf(row_total<2>(sh[wn >> 1][r]) / 64.f + eps);
      const int64_t o = px(m) + c0;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int co = c0 + nt * 8;
        const float2 v = __half22float2(__floats2half2_rn((acc[mt][nt][hr * 2] - mean[mt][hr]) * inv * lg[co] + lb[co],
                                                          (acc[mt][nt][hr * 2 + 1] - mean[mt][hr]) * inv * lg[co + 1] + lb[co + 1]));
        *reinterpret_cast<__half2*>(yz + o + nt * 8) = __floats2half2_rn(act_apply(v.x, ACT_GELU), act_apply(v.y, ACT_GELU));
      }
    }
}

// 두 번째 2× 올림(64 → 32 채널) + skip + GELU 를 쓰지 않고 바로 마스크로: 화소마다 32 채널을 하이퍼네트워크 벡터(마스크 1–3)와 내적.
// 타일 열(128) = 하위 화소 4 × 채널 32: 워프 하나가 하위 화소 하나의 32 채널을 다 들고 있음. masks [칸][4][288²]
__global__ void __launch_bounds__(256) k_up2_mask(const __half* x, const int* sel, int B, const __half* W, const float* bias, const __half* skip,
                                                  const __half* hyper, float* masks) {
  extern __shared__ __align__(16) unsigned char sm[];
  constexpr int M = 4 * NP;
  const int slot = blockIdx.x;
  if (slot >= sel[B]) return;
  const int bm = blockIdx.y * 64;
  const __half* hy = hyper + int64_t(sel[slot]) * 128;
  float acc[2][4][4];
  tile_acc<64, 128, 3>(acc, reinterpret_cast<__half*>(sm), ARow{x, 64, int64_t(M) * 64}, slot, bm, M, W, 64, 0, 128, 64);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, wm = warp >> 2, dy = (warp & 3) >> 1, dx = warp & 1;
  float hk[3][4][2], bi[4][2];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt)
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      bi[nt][q] = bias[nt * 8 + 2 * t + q];
#pragma unroll
      for (int k = 0; k < 3; ++k) hk[k][nt][q] = __half2float(hy[(k + 1) * 32 + nt * 8 + 2 * t + q]);
    }
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int m = bm + wm * 32 + mt * 16 + g + hr * 8;
      const int64_t px = int64_t(2 * (m / 144) + dy) * 288 + 2 * (m % 144) + dx;
      float d[3] = {0.f, 0.f, 0.f};
      if (m < M) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const float2 s = __half22float2(*reinterpret_cast<const __half2*>(skip + px * 32 + nt * 8 + 2 * t));
          const float2 u = __half22float2(__floats2half2_rn(act_apply(acc[mt][nt][hr * 2] + bi[nt][0] + s.x, ACT_GELU),
                                                            act_apply(acc[mt][nt][hr * 2 + 1] + bi[nt][1] + s.y, ACT_GELU)));
#pragma unroll
          for (int k = 0; k < 3; ++k) d[k] += hk[k][nt][0] * u.x + hk[k][nt][1] * u.y;
        }
      }
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        d[k] += __shfl_xor_sync(0xffffffffu, d[k], 1);
        d[k] += __shfl_xor_sync(0xffffffffu, d[k], 2);
        if (t == 0 && m < M) masks[(int64_t(slot) * 4 + k + 1) * 82944 + px] = d[k];
      }
    }
}

template <class F>
void smem_once(F f, int bytes) {
  static const bool once = [&] {
    S3_CUDA(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    return true;
  }();
  (void)once;
}
constexpr float kSc = 0.25f * 1.4426950408889634f;  // 1/√16 · log2 e
constexpr int kRows = (NP + 127) / 128;
inline int nblk(int64_t n) { return int((n + 255) / 256); }

}  // namespace

void pt_lift(cudaStream_t s, const __half* q, const __half* W, int B, __half* out) {
  count_launch();
  const int64_t n = int64_t(B) * HJ * (W ? C + DI : DI);
  k_lift<<<nblk(n), 256, 0, s>>>(q, W, n, out);
}
void pt_lift_v(cudaStream_t s, const __half* v, const __half* Wo, int B, __half* out) {
  count_launch();
  const int64_t n = int64_t(B) * HJ * C;
  k_lift_v<<<nblk(n), 256, 0, s>>>(v, Wo, n, out);
}
void pt_prob_shared(cudaStream_t s, const __half* q, const __half* k, int B, __half* P) {
  constexpr int sm = tile_smem<128, 128>(3);
  smem_once(k_prob<128, true, ARow>, sm);
  count_launch();
  k_prob<128, true, ARow><<<dim3((B * HJ + 127) / 128, kRows), 256, sm, s>>>(ARow{q, DI, 0}, k, DI, B, kSc, P);
}
void pt_prob(cudaStream_t s, const __half* x, const __half* T, const __half* k, int B, __half* P) {
  constexpr int sm = tile_smem<128, 64>(3);
  smem_once(k_prob<64, false, ACat>, sm);
  count_launch();
  k_prob<64, false, ACat><<<dim3(B, kRows), 256, sm, s>>>(ACat{x, int64_t(NP) * C, T}, k, C + DI, B, kSc, P);
}
template <class R>
void pt_prob_out(cudaStream_t s, const __half* P, const __half* VO, const float* bias, const R* res, bool shared, const float* lg, const float* lb,
                 float eps, int B, __half* y) {
  constexpr int sm = tile_smem<32, 256>(2);
  smem_once(k_prob_out<R>, sm);
  count_launch();
  k_prob_out<R><<<dim3(B, NP / 32), 256, sm, s>>>(P, VO, bias, res, shared ? 0 : int64_t(NP) * C, lg, lb, eps, y);
}
template void pt_prob_out<float>(cudaStream_t, const __half*, const __half*, const float*, const float*, bool, const float*, const float*, float, int, __half*);
template void pt_prob_out<__half>(cudaStream_t, const __half*, const __half*, const float*, const __half*, bool, const float*, const float*, float, int, __half*);
void pt_look(cudaStream_t s, const __half* x, const __half* T, const __half* q, const __half* Wv, const float* bv, int B, float* tmp, __half* out) {
  smem_once(k_look, LKS);
  count_launch(2);
  float* ml = tmp + int64_t(B) * kLookSeg * HJ * C;
  k_look<<<dim3(B, kLookSeg), 128, LKS, s>>>(x, int64_t(NP) * C, T, q, kSc, kLookSeg, tmp, ml);
  k_look_out<<<dim3(HJ, B), 256, 0, s>>>(tmp, ml, kLookSeg, Wv, bv, out);
}
void pt_gate(cudaStream_t s, const float* iou, float thr, int B, int* sel) {
  count_launch();
  k_gate<<<1, 1, 0, s>>>(iou, thr, B, sel);
}
void pt_up1(cudaStream_t s, const __half* x, const int* sel, int B, const __half* W, const float* bias, const __half* skip, const float* lg,
            const float* lb, float eps, __half* y) {
  constexpr int sm = tile_smem<64, 128>(3);
  smem_once(k_up1, sm);
  count_launch();
  k_up1<<<dim3(B, NP / 64, 2), 256, sm, s>>>(x, sel, B, W, bias, skip, lg, lb, eps, y);
}
void pt_up2_mask(cudaStream_t s, const __half* x, const int* sel, int B, const __half* W, const float* bias, const __half* skip, const __half* hyper,
                 float* masks) {
  constexpr int sm = tile_smem<64, 128>(3);
  smem_once(k_up2_mask, sm);
  count_launch();
  k_up2_mask<<<dim3(B, 4 * NP / 64), 256, sm, s>>>(x, sel, B, W, bias, skip, hyper, masks);
}

}  // namespace sam3
