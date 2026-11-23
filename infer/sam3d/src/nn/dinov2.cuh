// DINOv2 ViT-L/14 등록 4 (조건 인코더, SS · SLAT 같은 가중치)
#pragma once
#include "nn.cuh"

namespace s3dnn {

class Dinov2 {
 public:
  static constexpr int S_ = 518, G_ = 37, N_ = 1374, C_ = 1024, L_ = 24, Kp_ = 592;
  Dinov2(const W& w, int max_batch, bool resident, Stream& s);
  size_t device_bytes() const { return pack_.device_bytes(); }
  // img [B,3,518,518] F16(정규화) → out_norm [B,1370,1024](정규화 CLS + 조각, NULL 가능), out_prenorm [B,1374,1024](아핀 없는 LN, NULL 가능)
  void forward(const __half* img, int B, __half* out_norm, __half* out_prenorm, cudaStream_t s);

 private:
  struct Block {
    Tensor n1g, n1b, n2g, n2b, ls1, ls2;
    Linear qkv, proj, fc1, fc2;
  };
  int maxb_;
  Linear patch_;
  Tensor cls_, reg_, pos_, ng_, nb_;
  std::vector<Block> bl_;
  Packed pack_;
  Tensor patches_, tok_, x_, h_, qkv_, att_, mlp_;
};

}  // namespace s3dnn
