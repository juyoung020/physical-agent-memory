// 텐서 코어 GEMM(mma.sync m16n8k16, fp16 입력 · fp32 누적, cp.async 3 단 파이프라인) + 3×3 conv(암묵 GEMM, NHWC).
// Y[M,N] = epi(A[M,K] · W[N,K]ᵀ). K 는 8 의 배수, 행 간격도 8 의 배수(16 B 정렬).
#pragma once
#include "common.h"

namespace d3 {

enum Act { kNone = 0, kRelu = 1, kGelu = 2 };

// 에필로그: v = acc + bias[n];  v = act(v)
//   out_h  : Yh[m·ldy + n] = v                       (fp16)
//   out_f  : Yf[m·ldy + n] = v                       (fp32)
//   add    : (fp16 출력) v += add[m·ldy + n]
//   resid  : Yf[m·ldy + n] += gamma[n] · v           (fp32 잔차 흐름에 LayerScale 로 더함)
struct Epi {
  const float* bias = nullptr;
  Act act = kNone;
  const float* gamma = nullptr;  // 있으면 resid
  half* yh = nullptr;
  float* yf = nullptr;
  int ldy = 0;
  const half* add = nullptr;  // 있으면 act 뒤에 add[m·ldy + n] 을 더함(fp16 출력만)
};

void gemm(const half* A, int lda, const half* W, int ldw, int64_t M, int N, int K, const Epi& e, cudaStream_t st);

// 3×3 conv, 패딩 1, stride 1|2: x [N][H][W][C] (C 는 32 의 배수), w KRSC [Co][3][3][C] → Epi(ldy = Co)
struct Conv3 {
  int N, H, W, C, Co, stride;
  __host__ __device__ int P() const { return (H + 2 - 3) / stride + 1; }
  __host__ __device__ int Q() const { return (W + 2 - 3) / stride + 1; }
};
void conv3x3(const Conv3& g, const half* x, const half* w, const Epi& e, cudaStream_t st);

}  // namespace d3
