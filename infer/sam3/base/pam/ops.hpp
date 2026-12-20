// pam-infer core: 직접 짠 CUDA 연산(API.md §4). 모두 장치 포인터 · 비동기(stream), 할당 없음(출력 버퍼는 호출자가 미리)
// 자료는 F16 이 기본(연산 · 누적은 F32), 바이어스 · 감마는 F32.
#pragma once
#include <cuda_fp16.h>

#include "pam/safetensors.hpp"
#include "pam/tensor.hpp"

namespace pam::ops {

enum class Act { None, Gelu, GeluTanh, Silu, Relu };

// C[M,N] = act(A[M,K] · W[N,K]ᵀ + bias[N]) (+ res[M,N]) — 텐서 코어(WMMA 16×16×16, F16 입력 · F32 누적).
// A 행 간격 lda(원소), C · res 행 간격 ldc. K 는 8 의 배수. out 은 F16(half*) 또는 F32(float*, out_f32 참)
void gemm(const __half* A, int lda, const __half* W, const float* bias, void* C, int ldc, bool out_f32, const __half* res, int M, int N, int K,
          Act act, cudaStream_t s);

// 위와 같고 잔차 전에 열마다 곱함(LayerScale): C = colscale ⊙ act(A·Wᵀ + bias) (+ res)
void gemm_ls(const __half* A, int lda, const __half* W, const float* bias, const float* colscale, void* C, int ldc, bool out_f32, const __half* res,
             int M, int N, int K, Act act, cudaStream_t s);

// 주의(flash 식, 온라인 softmax): q [B,H,Nq,D] · k,v [B,H,Nk,D] (F16, 행 간격 D) → o [B,H,Nq,D]. D ≤ 128, 8 의 배수
// 간격이 다른 배치(예: qkv 가 [B,N,3,H,D] 로 한 덩어리)는 stride 판(아래)을 씀
void attention(const __half* q, const __half* k, const __half* v, __half* o, int B, int H, int Nq, int Nk, int D, float scale, cudaStream_t s);
// 일반 간격판: 원소 (b,h,n,d) 의 위치 = b·sb + h·sh + n·sn + d
struct Strides {
  int64_t b, h, n;
};
void attention_strided(const __half* q, Strides sq, const __half* k, Strides sk, const __half* v, Strides sv, __half* o, Strides so, int B,
                       int H, int Nq, int Nk, int D, float scale, const float* bias_hnn, cudaStream_t s);

// y = LN(x (+ res)) · g + b, 행 rows × dim. res 가 있으면 x+res 를 res_out 에도 씀(잔차 흐름). rms 참이면 RMSNorm(b 무시)
void layernorm(const __half* x, const __half* res, __half* res_out, const float* g, const float* b, __half* y, int rows, int dim, float eps,
               bool rms, cudaStream_t s);
// 제자리 RoPE: x 원소 (row, h, d) 위치 = row·ld + h·D + d, row = 토큰(n), 표 cos/sin [N, D/2] F32
void rope(__half* x, int64_t ld, int rows, int H, int D, const float* cos, const float* sin, bool interleaved, int row_offset, cudaStream_t s);
// 조각 묻기: NCHW 사진(F16) → 조각 행 [B·(H/p)·(W/p), 3·p·p] (합성곱 가중치 [out, 3, p, p] 와 같은 순서) — 뒤에 gemm
void patchify(const __half* img, int B, int C, int Hh, int Ww, int p, __half* out, cudaStream_t s);
void add(const __half* a, const __half* b, __half* y, int64_t n, cudaStream_t s);
void scale_add(__half* y, const __half* x, float a, int64_t n, cudaStream_t s);   // y += a·x
void act(__half* x, int64_t n, Act a, cudaStream_t s);
void l2norm(float* x, int rows, int dim, cudaStream_t s);
void to_f32(const __half* x, float* y, int64_t n, cudaStream_t s);
void to_f16(const float* x, __half* y, int64_t n, cudaStream_t s);
// 행 모으기 · 붙이기: y[r] = x[idx[r]] (행 길이 dim)
void gather_rows(const __half* x, const int* idx, __half* y, int rows, int dim, cudaStream_t s);
void copy2d(const void* src, int64_t sld, void* dst, int64_t dld, int64_t row_bytes, int rows, cudaStream_t s);

// 가중치: safetensors → 장치 F16(행렬) · F32(벡터). 모델이 시작할 때 한 번
struct Weights {
  Tensor h(const std::string& name);   // F16
  Tensor f(const std::string& name);   // F32
  const pam::SafeTensors* st;
  Stream* s;
};

}  // namespace pam::ops
