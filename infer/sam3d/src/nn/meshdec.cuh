// SLAT 메쉬 복호기: 64³ 칸 SLAT 8 → 768 · 창 주의 변환기 12(창 8, 홀수 블록 4 밀기) → 둘로 나누기 ×2(128³ 192, 256³ 96) → 101 채널
// 101 = sdf 8 · 변형 8×3 · 가중치 21 · 색 8×6 (256³ 칸마다, 꼭짓점 순서 utils_cube.cube_corners)
#pragma once
#include "conv.cuh"

namespace s3dnn {

class MeshDec {
 public:
  static constexpr int C = 768, L = 12, Hh = 12, D = 64, OUT = 101;
  MeshDec(const W& w, int max_n64, Stream& s);
  // coords64 [N,3] 호스트(x,y,z), feats [N,8] 장치 F32(정규화 풀린 SLAT) → out [N·64, 101] F32 장치, coords256 [N·64, 3] 호스트
  void forward(const std::vector<int>& coords64, const float* feats, cudaStream_t s);
  const float* out() const { return F(out_); }
  const std::vector<int>& coords256() const { return c256_; }
  int n256() const { return int(c256_.size() / 3); }

 private:
  struct Block {
    Linear qkv, out, fc1, fc2;
  };
  struct Up {
    Tensor ag, ab, g2, b2;  // GroupNorm32 (act_layers.0 · out_layers.1)
    Conv3 c1, c2;
    Linear skip;
    int cin = 0, cout = 0;
  };
  void ensure(int n, Stream& s);   // 칸 n 개 버퍼(모자라면 다시 잡음)
 public:
  void release();                    // 칸 버퍼 풀기(다음 호출에서 다시 잡음)
 private:
  int cap_ = 0;
  Stream* ens_ = nullptr;
  void group_norm_silu(const __half* x, int N, int Cc, const float* g, const float* b, __half* y, cudaStream_t s);
  int maxn_;
  Linear in_, outl_;
  std::vector<Block> bl_;
  Up up_[2];
  Tensor x_, h_, qkv_, att_, mlp_, perm_, win_off_, gstat_, big_a_, big_b_, big_c_, nbr_, vol_, coords_dev_, in16_, out_, pos_;
  std::vector<int> c256_;
};

}  // namespace s3dnn
