// flash 식 주의(FA2 방식, mma.sync m16n8k16): 블록 = 4 워프 × 16 질의 행, 키 타일 Bc 씩 온라인 softmax.
// 임의 간격(qkv 한 덩어리 직접 읽기), 가산 bias(임의 간격, 0 간격으로 넓힘), 인과 가림, Nk 아무 길이. D ∈ {16, 32, 64, 256}
#include <cstdlib>

#include "gemm.cuh"
#include "kern.hpp"

namespace sam3 {

template <int D, int DV, int BC, int NW = 4>
__global__ void __launch_bounds__(NW * 32) k_flash(AttnP p) {
  constexpr int BR = 16 * NW, NT = NW * 32;
  constexpr int LD = D + 8, LV = DV + 8;  // ldmatrix 은행 충돌 피하기
  extern __shared__ __align__(16) unsigned char sm[];
  __half* Qs = reinterpret_cast<__half*>(sm);
  __half* Ks = Qs + BR * LD;
  __half* Vs = Ks + BC * LD;  // [BC][LV]
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
  const int qt = blockIdx.x, h = blockIdx.y, b = blockIdx.z;
  const __half* Q = p.q + b * p.qb + h * p.qh;
  const __half* K = p.k + b * p.kb + h * p.kh;
  const __half* V = p.v + b * p.vb + h * p.vh;
  const int q0 = qt * BR;
  constexpr int CH = D / 8;  // 행당 16바이트 조각 수
  for (int c = tid; c < BR * CH; c += NT) {
    const int r = c / CH, d = (c % CH) * 8, qi = q0 + r;
    cp16(Qs + r * LD + d, Q + int64_t(qi) * p.qn + d, qi < p.Nq, p.q);
  }
  cp_commit();

  float o[DV / 8][4];
#pragma unroll
  for (int i = 0; i < DV / 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  float mrow[2] = {-INFINITY, -INFINITY}, lrow[2] = {0.f, 0.f};
  const int qr0 = q0 + w * 16 + g, qr1 = qr0 + 8;
  const __half* bias0 = p.bias ? p.bias + b * p.bb + h * p.bh + int64_t(min(qr0, p.Nq - 1)) * p.bq : nullptr;
  const __half* bias1 = p.bias ? p.bias + b * p.bb + h * p.bh + int64_t(min(qr1, p.Nq - 1)) * p.bq : nullptr;
  const int nkt = (p.Nk + BC - 1) / BC;
  const int kt_end = p.causal ? min(nkt, (q0 + BR + BC - 1) / BC) : nkt;

  for (int kt = 0; kt < kt_end; ++kt) {
    const int k0 = kt * BC;
    for (int c = tid; c < BC * CH; c += NT) {
      const int r = c / CH, d = (c % CH) * 8, ki = k0 + r;
      cp16(Ks + r * LD + d, K + int64_t(ki) * p.kn + d, ki < p.Nk, p.k);
    }
    constexpr int CV = DV / 8;
    for (int c = tid; c < BC * CV; c += NT) {
      const int r = c / CV, d = (c % CV) * 8, ki = k0 + r;
      cp16(Vs + r * LV + d, V + int64_t(ki) * p.vn + d, ki < p.Nk, p.v);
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
    // 점수 → log2 척도, bias · 가림
    float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int j = 0; j < BC / 8; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int ki = k0 + j * 8 + 2 * t + (e & 1);
        const int qi = e < 2 ? qr0 : qr1;
        float v = s[j][e] * p.scale_log2;
        if (ki >= p.Nk || (p.causal && ki > qi)) {
          v = -INFINITY;
        } else if (p.bias) {
          v += __half2float((e < 2 ? bias0 : bias1)[int64_t(ki) * p.bk]) * 1.4426950408889634f;
        }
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
    for (int i = 0; i < DV / 8; ++i) {
      o[i][0] *= alpha[0];
      o[i][1] *= alpha[0];
      o[i][2] *= alpha[1];
      o[i][3] *= alpha[1];
    }
    // O += P · V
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
      for (int n = 0; n < DV / 8; n += 2) {
        unsigned b0, b1, b2, b3;
        ldsm4t(b0, b1, b2, b3, Vs + (kb * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * LV + n * 8 + (lane >> 4) * 8);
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
  __half* O = p.o + b * p.ob + h * p.oh;
#pragma unroll
  for (int n = 0; n < DV / 8; ++n) {
    const int d = n * 8 + 2 * t;
    if (qr0 < p.Nq) *reinterpret_cast<__half2*>(O + int64_t(qr0) * p.on + d) = __floats2half2_rn(o[n][0] * lrow[0], o[n][1] * lrow[0]);
    if (qr1 < p.Nq) *reinterpret_cast<__half2*>(O + int64_t(qr1) * p.on + d) = __floats2half2_rn(o[n][2] * lrow[1], o[n][3] * lrow[1]);
  }
}

// 큰 머리 차원(D=256) 판: Q 조각을 레지스터에 두고 K/V 타일을 두 겹으로 미리 불러 계산과 겹침(공유 메모리 작게 → SM 당 블록 2 개)
template <int D, int DV, int BC>
__global__ void __launch_bounds__(128) k_flash_q(AttnP p) {
  constexpr int LD = D + 8, LV = DV + 8;
  static_assert(2 * BC >= 64, "Q must fit in the double K buffer");
  extern __shared__ __align__(16) unsigned char sm[];
  __half* Kb = reinterpret_cast<__half*>(sm);  // [2][BC][LD]
  __half* Vb = Kb + 2 * BC * LD;               // [2][BC][LV]
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
  const int qt = blockIdx.x, h = blockIdx.y, b = blockIdx.z;
  const __half* Q = p.q + b * p.qb + h * p.qh;
  const __half* K = p.k + b * p.kb + h * p.kh;
  const __half* V = p.v + b * p.vb + h * p.vh;
  const int q0 = qt * 64;
  constexpr int CH = D / 8, CV = DV / 8;
  for (int c = tid; c < 64 * CH; c += 128) {
    const int r = c / CH, d = (c % CH) * 8, qi = q0 + r;
    cp16(Kb + r * LD + d, Q + int64_t(qi) * p.qn + d, qi < p.Nq, p.q);
  }
  cp_commit();
  cp_wait<0>();
  __syncthreads();
  unsigned qa[D / 16][4];
#pragma unroll
  for (int kk = 0; kk < D / 16; ++kk) ldsm4(qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], Kb + (w * 16 + (lane & 15)) * LD + kk * 16 + (lane >> 4) * 8);
  __syncthreads();

  const int nkt = (p.Nk + BC - 1) / BC;
  auto load = [&](int buf, int kt) {
    const int k0 = kt * BC;
    __half* ks = Kb + buf * BC * LD;
    __half* vs = Vb + buf * BC * LV;
    for (int c = tid; c < BC * CH; c += 128) {
      const int r = c / CH, d = (c % CH) * 8, ki = k0 + r;
      cp16(ks + r * LD + d, K + int64_t(ki) * p.kn + d, ki < p.Nk, p.k);
    }
    for (int c = tid; c < BC * CV; c += 128) {
      const int r = c / CV, d = (c % CV) * 8, ki = k0 + r;
      cp16(vs + r * LV + d, V + int64_t(ki) * p.vn + d, ki < p.Nk, p.v);
    }
  };
  float o[DV / 8][4];
#pragma unroll
  for (int i = 0; i < DV / 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  float mrow[2] = {-INFINITY, -INFINITY}, lrow[2] = {0.f, 0.f};
  const int qr0 = q0 + w * 16 + g, qr1 = qr0 + 8;
  load(0, 0);
  cp_commit();
  for (int kt = 0; kt < nkt; ++kt) {
    if (kt + 1 < nkt) load((kt + 1) & 1, kt + 1);
    cp_commit();
    cp_wait<1>();
    __syncthreads();
    const __half* Ks = Kb + (kt & 1) * BC * LD;
    const __half* Vs = Vb + (kt & 1) * BC * LV;
    const int k0 = kt * BC;
    float s[BC / 8][4];
#pragma unroll
    for (int j = 0; j < BC / 8; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < D / 16; ++kk) {
#pragma unroll
      for (int j = 0; j < BC / 8; j += 2) {
        unsigned b0, b1, b2, b3;
        ldsm4(b0, b1, b2, b3, Ks + (j * 8 + (lane & 7) + ((lane >> 4) << 3)) * LD + kk * 16 + ((lane >> 3) & 1) * 8);
        mma16816(s[j], qa[kk], b0, b1);
        mma16816(s[j + 1], qa[kk], b2, b3);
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
    for (int i = 0; i < DV / 8; ++i) {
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
      for (int n = 0; n < DV / 8; n += 2) {
        unsigned b0, b1, b2, b3;
        ldsm4t(b0, b1, b2, b3, Vs + (kb * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * LV + n * 8 + (lane >> 4) * 8);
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
  __half* O = p.o + b * p.ob + h * p.oh;
#pragma unroll
  for (int n = 0; n < DV / 8; ++n) {
    const int d = n * 8 + 2 * t;
    if (qr0 < p.Nq) *reinterpret_cast<__half2*>(O + int64_t(qr0) * p.on + d) = __floats2half2_rn(o[n][0] * lrow[0], o[n][1] * lrow[0]);
    if (qr1 < p.Nq) *reinterpret_cast<__half2*>(O + int64_t(qr1) * p.on + d) = __floats2half2_rn(o[n][2] * lrow[1], o[n][3] * lrow[1]);
  }
}

template <int D, int DV, int BC>
static void launch_q(const AttnP& p, int B, int H, cudaStream_t s) {
  S3_CHECK(!p.bias && !p.causal, "k_flash_q: no bias/causal");
  static constexpr int smem = 2 * BC * ((D + 8) + (DV + 8)) * 2;
  static bool once = [] {
    cudaFuncSetAttribute(k_flash_q<D, DV, BC>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    return true;
  }();
  (void)once;
  dim3 grid((p.Nq + 63) / 64, H, B);
  k_flash_q<D, DV, BC><<<grid, 128, smem, s>>>(p);
}

template <int D, int DV, int BC, int NW = 4>
static void launch(const AttnP& p, int B, int H, cudaStream_t s) {
  constexpr int BR = 16 * NW;
  static constexpr int smem = ((BR + BC) * (D + 8) + BC * (DV + 8)) * 2;
  static bool once = [] {
    cudaFuncSetAttribute(k_flash<D, DV, BC, NW>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    return true;
  }();
  (void)once;
  dim3 grid((p.Nq + BR - 1) / BR, H, B);
  k_flash<D, DV, BC, NW><<<grid, NW * 32, smem, s>>>(p);
}

AttnP attn_tok(const __half* q, int64_t ldq, int64_t zq, const __half* k, int64_t ldk, int64_t zk, const __half* v, int64_t ldv, int64_t zv,
               __half* o, int64_t ldo, int64_t zo, int D, int Nq, int Nk, float scale) {
  AttnP p{};
  p.q = q, p.k = k, p.v = v, p.o = o;
  p.qb = zq, p.qh = D, p.qn = ldq;
  p.kb = zk, p.kh = D, p.kn = ldk;
  p.vb = zv, p.vh = D, p.vn = ldv;
  p.ob = zo, p.oh = D, p.on = ldo;
  p.Nq = Nq, p.Nk = Nk;
  p.scale_log2 = scale * 1.4426950408889634f;
  return p;
}

void attention(const AttnP& p, int B, int H, int D, cudaStream_t s, int DV) {
  count_launch();
  if (DV <= 0) DV = D;
  if (D == 16 && DV == 16) launch<16, 16, 64>(p, B, H, s);
  else if (D == 32 && DV == 32) launch<32, 32, 64>(p, B, H, s);
  else if (D == 64 && DV == 64) launch<64, 64, 64>(p, B, H, s);
  else if (D == 256 && DV == 256) launch<256, 256, 32>(p, B, H, s);
  else if (D == 256 && DV == 64 && !p.bias && !p.causal) launch_q<256, 64, 32>(p, B, H, s);
  else if (D == 256 && DV == 64) launch<256, 64, 64>(p, B, H, s);
  else S3_CHECK(false, "attention: unsupported head dims %d/%d", D, DV);
}

}  // namespace sam3
