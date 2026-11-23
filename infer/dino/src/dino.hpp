// DINOv3 ViT-B/16 (timm 가중치): 같은 물체 알아보기용 특징(CLS 768, 길이 1) — 직접 CUDA 연산
#pragma once
#include "pam/ops.hpp"
#include "pam/registry.hpp"

namespace pam::dino {

class Dino : public Model {
 public:
  Dino(const std::string& dir, int max_batch = 16, int img = 224);
  int dim() override { return C_; }
  void encode(const __half* img, int B, float* out, Stream& s);   // [B,3,img,img] F16 정규화된 사진 → [B,768] F32 길이 1
  int embed_images(int n, const uint8_t* const* rgb, const int* w, const int* h, float* out, int dim) override;
  int embed_boxes(Frame& f, int n, const int* boxes, int use_masks, float* out, int dim) override;
  const Tensor& last_tokens() const { return xn_; }
  Stream& stream() { return s_; }
  int img() const { return img_size_; }

 private:
  struct Block {
    Tensor ln1g, ln1b, qkvW, projW, projb, g1, ln2g, ln2b, fc1W, fc1b, fc2W, fc2b, g2;
  };
  int C_ = 768, L_ = 12, Hh_ = 12, mlp_n_ = 3072, patch_ = 16, prefix_ = 5, maxb_, img_size_;
  float eps_ = 1e-5f;
  Stream s_;
  SafeTensors st_;
  Tensor patchW_, patchb_, cls_, reg_, norm_g_, norm_b_, rope_;
  std::vector<Block> bl_;
  Tensor img_, patches_, tok_, x_, h_, qkv_, att_, mlp_, xn_, out_;
  Graph g_;
};

}  // namespace pam::dino
