// FA2 식 주의(D = 64, F16, mma.sync m16n8k16): 블록 = 질의 64 · 워프 4(워프마다 16 행), 키 · 값 64 개씩 공유 메모리
// S = Q·Kᵀ 누적 조각을 그대로 P(A 조각)로 써서 O += P·V. 행 최대 · 합은 쿼드(4 스레드) 셔플
#include <cuda_fp16.h>

#include "attn.cuh"

namespace s3dnn {

namespace {
constexpr int D = 64, BQ = 64, BK = 64, PADH = 8;

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ uint32_t pack2(float x, float y) {
  __half2 h = __floats2half2_rn(x, y);
  return *reinterpret_cast<uint32_t*>(&h);
}

__global__ void __launch_bounds__(128) k_fa(const __half* __restrict__ q, AStr sq, const __half* __restrict__ k, AStr sk,
                                            const __half* __restrict__ v, AStr sv, __half* o, AStr so, int H, int Nq, int Nk, float scale) {
  __shared__ __align__(16) __half Ks[BK][D + PADH];
  __shared__ __align__(16) __half Vt[D][BK + PADH];
  const int bh = blockIdx.y, b = bh / H, h = bh % H;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int q0 = blockIdx.x * BQ + warp * 16;
  const int r = lane / 4, cq = (lane % 4) * 2;
  // Q 조각(16 × 64) → A 레지스터 4 k 묶음
  uint32_t qa[4][4];
  {
    const __half* qb = q + b * sq.b + h * sq.h;
    auto ld = [&](int row, int col) -> uint32_t {
      if (row >= Nq) return 0u;
      return *reinterpret_cast<const uint32_t*>(qb + int64_t(row) * sq.n + col);
    };
    for (int kb = 0; kb < 4; kb++) {
      qa[kb][0] = ld(q0 + r, kb * 16 + cq);
      qa[kb][1] = ld(q0 + r + 8, kb * 16 + cq);
      qa[kb][2] = ld(q0 + r, kb * 16 + cq + 8);
      qa[kb][3] = ld(q0 + r + 8, kb * 16 + cq + 8);
    }
  }
  float oacc[8][4];
  for (int i = 0; i < 8; i++) oacc[i][0] = oacc[i][1] = oacc[i][2] = oacc[i][3] = 0.f;
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
  const float sl2 = scale * 1.4426950408889634f;  // exp2 쓰기
  const __half* kb_ = k + b * sk.b + h * sk.h;
  const __half* vb_ = v + b * sv.b + h * sv.h;
  for (int j0 = 0; j0 < Nk; j0 += BK) {
    __syncthreads();
    // K [64 키][64] · V 전치 [64 d][64 키]
    for (int e = threadIdx.x; e < BK * D / 8; e += 128) {
      const int rr = e / (D / 8), c = (e % (D / 8)) * 8;
      uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
      if (j0 + rr < Nk) {
        kv = *reinterpret_cast<const uint4*>(kb_ + int64_t(j0 + rr) * sk.n + c);
        vv = *reinterpret_cast<const uint4*>(vb_ + int64_t(j0 + rr) * sv.n + c);
      }
      *reinterpret_cast<uint4*>(&Ks[rr][c]) = kv;
      const __half* vh = reinterpret_cast<const __half*>(&vv);
      for (int t = 0; t < 8; t++) Vt[c + t][rr] = vh[t];
    }
    __syncthreads();
    // S = Q Kᵀ: 키 8 개씩 8 조각
    float s[8][4];
    for (int nt = 0; nt < 8; nt++) {
      s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
      for (int kb = 0; kb < 4; kb++) {
        uint32_t bb[2];
        bb[0] = *reinterpret_cast<const uint32_t*>(&Ks[nt * 8 + r][kb * 16 + cq]);
        bb[1] = *reinterpret_cast<const uint32_t*>(&Ks[nt * 8 + r][kb * 16 + cq + 8]);
        mma16816(s[nt], qa[kb], bb);
      }
    }
    // 가리기 · 행 최대
    float mx0 = -1e30f, mx1 = -1e30f;
    for (int nt = 0; nt < 8; nt++)
      for (int e = 0; e < 4; e++) {
        const int key = j0 + nt * 8 + cq + (e & 1);
        float x = key < Nk ? s[nt][e] * sl2 : -1e30f;
        s[nt][e] = x;
        if (e < 2) mx0 = fmaxf(mx0, x);
        else mx1 = fmaxf(mx1, x);
      }
    for (int off = 1; off < 4; off <<= 1) {
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, off));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, off));
    }
    const float nm0 = fmaxf(m0, mx0), nm1 = fmaxf(m1, mx1);
    const float c0 = exp2f(m0 - nm0), c1 = exp2f(m1 - nm1);
    m0 = nm0, m1 = nm1;
    float ps0 = 0.f, ps1 = 0.f;
    for (int nt = 0; nt < 8; nt++) {
      s[nt][0] = exp2f(s[nt][0] - m0), s[nt][1] = exp2f(s[nt][1] - m0);
      s[nt][2] = exp2f(s[nt][2] - m1), s[nt][3] = exp2f(s[nt][3] - m1);
      ps0 += s[nt][0] + s[nt][1], ps1 += s[nt][2] + s[nt][3];
    }
    l0 = l0 * c0 + ps0, l1 = l1 * c1 + ps1;  // 쿼드 합은 끝에서
    for (int i = 0; i < 8; i++) oacc[i][0] *= c0, oacc[i][1] *= c0, oacc[i][2] *= c1, oacc[i][3] *= c1;
    // O += P V: 키 16 개씩 4 묶음, d 8 개씩 8 조각
    for (int kb = 0; kb < 4; kb++) {
      uint32_t pa[4];
      pa[0] = pack2(s[2 * kb][0], s[2 * kb][1]);
      pa[1] = pack2(s[2 * kb][2], s[2 * kb][3]);
      pa[2] = pack2(s[2 * kb + 1][0], s[2 * kb + 1][1]);
      pa[3] = pack2(s[2 * kb + 1][2], s[2 * kb + 1][3]);
      for (int nt = 0; nt < 8; nt++) {
        uint32_t bb[2];
        bb[0] = *reinterpret_cast<const uint32_t*>(&Vt[nt * 8 + r][kb * 16 + cq]);
        bb[1] = *reinterpret_cast<const uint32_t*>(&Vt[nt * 8 + r][kb * 16 + cq + 8]);
        mma16816(oacc[nt], pa, bb);
      }
    }
  }
  for (int off = 1; off < 4; off <<= 1) {
    l0 += __shfl_xor_sync(0xffffffffu, l0, off);
    l1 += __shfl_xor_sync(0xffffffffu, l1, off);
  }
  const float i0 = 1.f / l0, i1 = 1.f / l1;
  __half* ob = o + b * so.b + h * so.h;
  for (int nt = 0; nt < 8; nt++) {
    const int col = nt * 8 + cq;
    if (q0 + r < Nq) *reinterpret_cast<__half2*>(ob + int64_t(q0 + r) * so.n + col) = __floats2half2_rn(oacc[nt][0] * i0, oacc[nt][1] * i0);
    if (q0 + r + 8 < Nq)
      *reinterpret_cast<__half2*>(ob + int64_t(q0 + r + 8) * so.n + col) = __floats2half2_rn(oacc[nt][2] * i1, oacc[nt][3] * i1);
  }
}
}  // namespace

void flash_attn64(const __half* q, AStr sq, const __half* k, AStr sk, const __half* v, AStr sv, __half* o, AStr so, int B, int H, int Nq, int Nk,
                  float scale, cudaStream_t s) {
  if (Nq <= 0 || Nk <= 0) return;
  dim3 g((Nq + BQ - 1) / BQ, B * H);
  k_fa<<<g, 128, 0, s>>>(q, sq, k, sk, v, sv, o, so, H, Nq, Nk, scale);
}

}  // namespace s3dnn
