// 텐서 코어 GEMM(mma.sync m16n8k16, fp16 입력 · fp32 누적, cp.async 4 단) + 3×3 conv(암묵 GEMM, NHWC).
// Y[M,N] = epi(A[M,K] · W[N,K]ᵀ). K · 행 간격은 8 의 배수(16 B 정렬).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace pam {

using half = __half;
enum Act { kNone = 0, kRelu = 1, kGelu = 2 };

// 에필로그: v = act(acc + bias[n]) (+ add[m·ldy + n])
//   gamma 가 있으면 yf[o] += gamma[n] · v (fp32 잔차), 아니면 yf[o] = v 또는 yh[o] = v(fp16)
//   yr 가 있으면 relu(v) 도 fp16 으로 쓴다(다음 층이 relu 를 먼저 거칠 때)
struct Epi {
    const float* bias = nullptr;
    Act act = kNone;
    const float* gamma = nullptr;
    half* yh = nullptr;
    float* yf = nullptr;
    int ldy = 0;
    const half* add = nullptr;
    half* yr = nullptr;
    // 곱 누적을 k 32 칸마다 f16 으로(GeForce 텐서 코어 두 배 속도), 그 합은 f32
    bool acc16 = false;
};

void gemm(const half* A, int lda, const half* W, int ldw, int64_t M, int N, int K, const Epi& e, cudaStream_t st);

// 3×3 conv, stride 1, 패딩 1(edge 면 가장자리 복제, 아니면 0): x [H][W][C] (C 는 32 의 배수), w [Co][3][3][C] → Epi(ldy = Co)
struct Conv3 {
    int H, W, C, Co;
    bool edge;
};
void conv3x3(const Conv3& g, const half* x, const half* w, const Epi& e, cudaStream_t st);

inline int cdiv(int64_t a, int64_t b) { return int((a + b - 1) / b); }

}  // namespace pam
