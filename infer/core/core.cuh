// pam-infer 공용 커널(FP32): GEMM · LayerNorm · 어텐션 · 토큰 최댓값 · 점 연산(FPS · kNN · 모으기).
// 모든 텐서는 행 우선 [행][열], 행 간격(ld)은 원소 수. 배치는 행을 이어 붙여(B × T 행) 한 번에 돈다.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace pi {

enum Act { kNone = 0, kGelu = 1, kLeaky = 2, kRelu = 3, kSigmoid = 4 };

// Y[m·ldy + n] (=|+=) act(Σ_k A[m·lda + k] · W[n·ldw + k] + bias[n])   (W 는 PyTorch Linear 가중치 [N][K] 그대로)
void gemm(const float* A, int lda, const float* W, int ldw, const float* bias, float* Y, int ldy, int M, int N, int K, Act act, bool acc,
          cudaStream_t st);

// 행마다 LayerNorm(편향 분산): y = (x − 평균)/√(분산 + eps) · g + b
void layernorm(const float* x, int ldx, float* y, int ldy, const float* g, const float* b, int rows, int C, float eps, cudaStream_t st);

// 다중 머리 어텐션(머리 차원 64): O[b,i,h] = softmax(Q·Kᵀ·scale) V. Q [B][Tq] (ldq), K · V [B][Tk] (ldk · ldv), 머리 h 는 열 h·64 부터
void attention(const float* Q, int ldq, const float* K, int ldk, const float* V, int ldv, float* O, int ldo, int B, int Tq, int Tk, int H,
               float scale, cudaStream_t st);

// 토큰 최댓값: y[b][c] = max_t x[b·T + t][c]
void max_tokens(const float* x, int ldx, float* y, int ldy, int B, int T, int C, cudaStream_t st);

// 가장 먼 점 표본(FPS, 시작 0, 같은 거리면 앞 번호): xyz [B][N][3] → idx [B][M]
void fps(const float* xyz, int N, int M, int B, int* idx, cudaStream_t st);

// kNN: q [B][Nq][3] 마다 k [B][Nk][3] 가장 가까운 K 개(K ≤ 16, 순서 없음) → idx [B][Nq][K] (거리 = −2 q·k + |q|² + |k|², PyTorch square_distance 와 같은 식)
void knn(const float* q, int Nq, const float* k, int Nk, int K, int B, int* idx, cudaStream_t st);

// 행 모으기: y[b·M + i][:C] = x[b·N + idx[b·M + i]][:C]
void gather(const float* x, int ldx, int N, const int* idx, int M, float* y, int ldy, int C, int B, cudaStream_t st);

// 그래프 특징 최댓값(이웃 K 개): out[b,i,c] = leaky(max_k P[b·Nk + idx[b,i,k]][c] + Q[b·Nq + i][c], 0.2)
void graph_max(const float* P, int ldp, int Nk, const float* Q, int ldq, const int* idx, int Nq, int K, float* out, int ldo, int C, int B,
               cudaStream_t st);

// DGCNN 층(Conv2d 1×1 → GroupNorm(G) → LeakyReLU 0.2 → 이웃 최댓값):
// 이웃 값 y_k = P[b·Nk + idx[b,i,k]][c] + Q[b·Nq + i][c] 의 그룹 평균 · 분산(배치마다)을 재고, 그 뒤 단조 함수라 최댓값 · 최솟값만으로 끝낸다.
// st2: 배치 × G × 2 double 작업 칸(호출 앞에서 0 으로)
void graph_gn(const float* P, int Nk, const float* Q, const int* idx, int Nq, int K, int C, int G, const float* gamma, const float* beta,
              float eps, float* out, int B, double* stats, float* work, cudaStream_t st);

}  // namespace pi
