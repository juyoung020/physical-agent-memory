// 조건 토큰: DINOv2(사진 · 마스크, 잘라낸 것 · 전체) + 점 지도 조각 묻기 → 투영(LN + SwiGLU) + 자리 묶음 묻기
#pragma once
#include "dinov2.cuh"

namespace s3dnn {

// 투영망: LN(아핀) → w2(silu(w1 x) ⊙ w3 x)
struct Proj {
  Tensor lg, lb;
  Linear w1, w2, w3;
  int in = 0, hid = 0;
  void load(const W& w, const std::string& p);
  // x [rows, in] → y [rows, 1024] (행 간격 ldy), + idx 벡터(F32, NULL 가능)
  void operator()(const __half* x, int rows, __half* y, int ldy, const float* add, __half* tmp_ln, __half* tmp_a, __half* tmp_b, cudaStream_t s) const;
};

// 점 지도 조각 묻기(PointPatchEmbed, 512): 256² 점 지도 → 8×8 창 32² 개, 창마다 [cls + 64] 한 블록 → cls + 자리
class PointEmbed {
 public:
  static constexpr int R = 256, P = 8, Gw = 32, C = 512, T = 65, CH = 256;
  PointEmbed(const W& w, int max_batch, Stream& s);
  // pm [B,3,518,518] F32(정규화, NaN = 무효) → out [B,1024,512] F16
  void forward(const float* pm, int B, __half* out, cudaStream_t s);

 private:
  int maxb_;
  Tensor proj_w_, proj_b_, invalid_, pos_, posw_, cls_;
  Tensor n1g_, n1b_, n2g_, n2b_;
  Linear qkv_, aproj_, fc1_, fc2_;
  Tensor x_, h_, qkv_buf_, att_, mlp_;
};

// SS 조건: 7528 토큰 = [사진 잘림 1370, 사진 전체 1370, 마스크 잘림 1370, 마스크 전체 1370, 점 지도 잘림 1024, 점 지도 전체 1024]
// SLAT 조건: 5496 토큰 = [사진 잘림 1374, 사진 전체 1374, 마스크 잘림 1374, 마스크 전체 1374]
class Cond {
 public:
  static constexpr int SS_N = 1370 * 4 + 1024 * 2, SLAT_N = 1374 * 4, C = 1024;
  Cond(const W& dino, const W& ss_cond, const W& ss_pm, const W& slat_cond, bool resident, Stream& s);
  // img4: [4,3,518,518] F16 정규화(사진 잘림, 사진 전체, 마스크 잘림, 마스크 전체), pm2: [2,3,518,518] F32
  void forward(const __half* img4, const float* pm2, __half* ss_out, __half* slat_out, cudaStream_t s);

 private:
  Dinov2 dino_;
  PointEmbed pm_;
  Proj ssp_[3], slp_[2];
  Tensor ss_idx_, sl_idx_;
  Tensor dn_, dp_, pmo_, ln_, ta_, tb_;
};

}  // namespace s3dnn
