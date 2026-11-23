// PE-Core L14-336 (Meta Perception Encoder, timm/open_clip 가중치) — 직접 CUDA 연산으로
#pragma once
#include "pam/ops.hpp"
#include "pam/registry.hpp"

namespace pam::pe {

struct Config {
  int img = 336, patch = 14, width = 1024, layers = 24, heads = 16, mlp = 4096;
  int pool_heads = 8;
  int ctx = 32, vocab = 49408, twidth = 1024, tlayers = 24, theads = 16, tmlp = 4096;
  int embed = 1024;
  float eps = 1e-5f;
};

class PeCore : public Model {
 public:
  PeCore(const std::string& dir, int max_batch = 16);
  int dim() override { return cfg_.embed; }
  // 이미 정규화된 사진 묶음 [B, 3, 336, 336] F16(장치) → [B, embed] F32 길이 1
  void encode_images(const __half* img, int B, float* out, Stream& s);
  // 토큰 id [B, 32](장치 int32) → [B, embed] F32 길이 1
  void encode_tokens(const int* ids, int B, float* out, Stream& s);
  int embed_images(int n, const uint8_t* const* rgb, const int* w, const int* h, float* out, int dim) override;
  int embed_boxes(Frame& f, int n, const int* boxes, int use_masks, float* out, int dim) override;
  int embed_token_ids(int n, const int32_t* ids, int ctx, float* out, int dim) override;
  // 중간값 확인용: 마지막 encode_images 의 토큰(최종 LN 뒤) [B, 577, 1024]
  const Tensor& last_tokens() const { return xn_; }
  Stream& stream() { return s_; }

 private:
  struct Block {
    Tensor ln1g, ln1b, qkvW, qkvb, projW, projb, ln2g, ln2b, fc1W, fc1b, fc2W, fc2b;
  };
  Block load_block(ops::Weights& w, const std::string& p, bool text);
  void blocks(std::vector<Block>& bl, __half* x, int rows, int B, int N, int H, int D, int mlp, bool vision, const float* bias, Stream& s);
  Config cfg_;
  int maxb_;
  Stream s_;
  SafeTensors st_;
  // 사진
  Tensor patchW_, cls_, pos_, npre_g_, npre_b_, norm_g_, norm_b_, rope_;
  std::vector<Block> vb_;
  Tensor pool_q_, pool_kvW_, pool_kvb_, pool_projW_, pool_projb_, pool_ng_, pool_nb_, pool_fc1W_, pool_fc1b_, pool_fc2W_, pool_fc2b_, headW_, headb_;
  // 글
  Tensor tok_, tpos_, lnf_g_, lnf_b_, tprojT_, causal_;
  std::vector<Block> tb_;
  // 작업 버퍼(시작할 때 한 번)
  Tensor img_, patches_, x_, h_, qkv_, att_, mlp_, xn_, kv_, pooled_, ph_, pm_, emb_, tx_, tids_, tsel_;
  Graph g_img_, g_txt_;
};

}  // namespace pam::pe
