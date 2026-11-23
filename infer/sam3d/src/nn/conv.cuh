// 3D 합성곱(조밀 · 희소 공통): 이웃 표 nbr[N, T](없으면 −1)로 모아 텐서 코어 GEMM
#pragma once
#include "nn.cuh"

namespace s3dnn {

// out[p, co] = bias[co] + Σ_t Σ_ci W[co, t·Cin + ci] · x[nbr[p, t], ci]  (+ res[p, co])
// x [Nin, Cin] F16 (Cin 8 의 배수), W [Cout, T·Cin] F16
void gconv(const __half* x, int Cin, const int* nbr, int T, int N, const __half* Wt, const float* bias, int Cout, __half* out, int ldo,
           const __half* res, cudaStream_t s);

// 조밀 격자 n³(x 가 가장 느린 축) 3×3×3 이웃 표(패딩 1): nbr [n³, 27], 탭 순서 (dx, dy, dz) 각 −1..1, dz 가 가장 빠름
void dense_nbr(int n, int* nbr, cudaStream_t s);
// 희소: 좌표 coords [N,3] (x,y,z), 격자 한 변 res, 색인 부피 vol[res³](미리 −1) → 3×3×3 이웃 표 nbr[N, 27]
void sparse_index(const int* coords, int N, int res, int* vol, cudaStream_t s);
void sparse_clear(const int* coords, int N, int res, int* vol, cudaStream_t s);
void sparse_nbr(const int* coords, int N, int res, const int* vol, int* nbr, cudaStream_t s);

// 합성곱 가중치: [Cout, Cin, 3,3,3](조밀, PyTorch) 또는 [Cout, 3,3,3, Cin](spconv) → [Cout, 27·Cin](탭 순서 dense_nbr 와 같음)
struct Conv3 {
  Tensor w, b;
  int cin = 0, cout = 0, taps = 27;
  void load_dense(const W& w_, const std::string& name);    // nn.Conv3d
  void load_sparse(const W& w_, const std::string& name);   // spconv SubMConv3d
  void operator()(const __half* x, const int* nbr, int N, __half* out, cudaStream_t s, const __half* res = nullptr) const {
    gconv(x, cin, nbr, taps, N, H(w), b.data() ? F(b) : nullptr, cout, out, cout, res, s);
  }
};

}  // namespace s3dnn
