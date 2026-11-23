// 희소 구조 복호기: 모양 잠재 [4096, 8](토큰 = 16³ 칸) → 점유 로짓 64³(x 가 가장 느린 축)
#pragma once
#include "conv.cuh"

namespace s3dnn {

class SSDec {
 public:
  SSDec(const W& w, Stream& s);
  void forward(const float* latent, float* logits, cudaStream_t s);

 private:
  struct Res {
    Tensor n1g, n1b, n2g, n2b;
    Conv3 c1, c2;
    void load(const W& w, const std::string& p);
  };
  void res(const Res& r, __half* x, int n, int C, const int* nbr, cudaStream_t s);
  Conv3 in_, up1_, up2_, out_;
  Res mid_[2], r512_[2], r128_[2], r32_[2];
  Tensor og_, ob_;
  Tensor nbr_[3], a_, b_, c_, in16_;
};

}  // namespace s3dnn
