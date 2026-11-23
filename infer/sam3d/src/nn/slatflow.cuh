// 구조 잠재 흐름(SLAT): 64³ 희소 칸 N 개 × 8 → 128(희소 합성곱 잔차) → 32³ 로 줄여 1024 × 블록 24 → 되살려 8
#pragma once
#include "conv.cuh"

namespace s3dnn {

// 희소 구조: 64³ 칸 좌표(호스트에서 만든 이웃 표 · 줄임 표)
struct SlatGeom {
  int N = 0, M = 0;                 // 64³ 칸 수, 32³ 칸 수
  Tensor c64, c32;                  // [N,3] · [M,3] I32
  Tensor nbr64, nbr32, nbr64p;      // [N,27] · [M,27] · [N,27](이웃의 32³ 부모)
  Tensor parent;                    // [N] → 32³ 칸 번호
  Tensor cnt;                       // [M] F32 자식 수
  Tensor pos32;                     // [M, 1024] F32 자리 묻기
  int cap = 0;
  void reserve(int n, Stream& s);                            // 칸 n 개 버퍼(실패하면 예외)
  void build(const std::vector<int>& coords64, Stream& s);   // x,y,z 순(행 우선), 64 해상도. 예약 안에서 올리기만
};

class SlatFlow {
 public:
  static constexpr int C = 1024, IO = 128, L = 24, Hh = 16, D = 64;
  SlatFlow(const W& w, int max_n, int n_cond, bool resident, Stream& s);
  size_t device_bytes() const { return pack_.device_bytes(); }
  // 교차 주의 KV 캐시 버퍼(바깥 소유, kv_bytes() 이상, NULL = 끔)
  void set_kv_cache(__half* buf);
  size_t kv_bytes() const { return size_t(L) * ncond_ * 2 * C * 2; }
  void ensure(int n);   // 칸 n 개 버퍼 미리 잡기(실패하면 예외, 기존 그대로)
  void release();   // 칸 버퍼 풀기
  // x [N,8] F32 → v [N,8] F32. uncond 이면 조건 0
  void forward(const SlatGeom& g, const float* x, float t, bool uncond, const __half* cond, float* v, cudaStream_t s);

 private:
  struct Res {
    Tensor n1g, n1b;
    Linear emb, skip;
    Conv3 c1, c2;
    int cin = 0, cout = 0;
    bool has_skip = false;
    void load(const W& w, const std::string& p);
  };
  struct Block {
    Linear ada, qkv, out, cq, ckv, cout, fc1, fc2;
    Tensor n2g, n2b, qg, kg, uncond_cross;
  };
  __half* kvc_ = nullptr;
  const __half* cond_seen_ = nullptr;
  bool kv_valid_ = false;
  int cap_ = 0;
  Stream* ens_ = nullptr;
  int maxn_, ncond_;
  Linear t1_, t2_, in_, out_;
  Res inb_[2], outb_[2];
  std::vector<Block> bl_;
  Packed pack_;
  Tensor temb_, tf_, ta_, tsilu_, mod_, emb_;
  Tensor x64_, a64_, b64_, skip0_, cat64_, up_, x32_, h32_, qkv_, att_, q_, kv_, mlp_, pool_, in16_, cat32_;
};

}  // namespace s3dnn
