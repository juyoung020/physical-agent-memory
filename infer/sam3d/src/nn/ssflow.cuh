// 희소 구조 흐름(MOT, 24 블록, 1024): 모양 잠재 16³×8(4096 토큰) + 자세 토큰 4(6D 회전 · 이동 · 크기 · 이동 크기)
#pragma once
#include "nn.cuh"

namespace s3dnn {

class SSFlow {
 public:
  static constexpr int C = 1024, NS = 4096, NP = 4, NT = NS + NP, L = 24, Hh = 16, D = 64;
  SSFlow(const W& w, int max_batch, int n_cond, bool resident, Stream& s);
  size_t device_bytes() const { return pack_.device_bytes(); }
  // 교차 주의 KV 캐시 버퍼(바깥 소유, kv_bytes() 이상, NULL = 끔): 조건이 같은 동안 단계 사이 재사용
  void set_kv_cache(__half* buf);
  size_t kv_bytes() const { return size_t(L) * ncond_ * 2 * C * 2; }
  // x: 배치마다 [자세 4 토큰 입력(6+3+3+1 = 13 F32) , 모양 4096×8 F32] → v 같은 모양.
  // 잠재 배치 b 의 조건 cond + b·n_cond·C (uncond[b] 이면 조건 0 = 바이어스만)
  // shape_in [B,4096,8] F32, pose_in [B,13] F32 → shape_out, pose_out
  void forward(const float* shape_in, const float* pose_in, int B, const bool* uncond, float t, float d, const __half* cond, float* shape_out,
               float* pose_out, cudaStream_t s);

 private:
  struct Stream2 {  // 0 = 자세(6drotation_normalized), 1 = 모양
    Tensor n2g, n2b, qg, kg;
    Linear qkv, out, cq, ckv, cout, fc1, fc2;
    Tensor uncond_cross;  // [C] F32: 조건 0 일 때 교차 주의 출력
  };
  struct Block {
    Linear ada;
    Stream2 st[2];
  };
  int maxb_, ncond_;
  Linear t1_, t2_, d1_, d2_;
  Linear in_shape_, out_shape_, in_pose_[4], out_pose_[4];
  Tensor pos_shape_, pos_pose_;  // [4096, C], [4, C] F32
  std::vector<Block> bl_;
  Packed pack_;
  __half* kvc_ = nullptr;
  Tensor condT_, qp_, sco_, prob_, csum_;
  const __half* cond_seen_ = nullptr;
  bool kv_valid_ = false;
  Tensor x_, h_, qkv_, att_, mlp_, q_, kv_, mod_, temb_, tf_, ta_, tsilu_, small_in_, small_out_, tmpf_;
};

}  // namespace s3dnn
