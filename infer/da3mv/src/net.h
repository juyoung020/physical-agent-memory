// Depth Anything 3 any-view(DA3-LARGE · DA3-GIANT) 신경망: 여러 시점 + 카메라 조건 → 시점마다 깊이 · 신뢰도 + 카메라 복호.
// DINOv2(지역/전역 교대 주의, QK-norm, 2D RoPE, 카메라 토큰) + DualDPT 깊이 가지 + CameraEnc · CameraDec.
// 활성값 fp16, 잔차 흐름 fp32. 한 번에 B ≤ max_views 장(같은 크기 H × W, 14 의 배수).
#pragma once
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "gemm.cuh"
#include "kernels.cuh"
#include "st.h"

namespace d3 {

constexpr int kPK = 592;  // 조각 묻기 K(14·14·3 = 588 을 8 의 배수로)

struct Config {
  std::string name;  // "vitl" | "vitg"
  int C = 1024, heads = 16, depth = 24, hid = 4096;
  bool swiglu = false;
  int alt_start = 8, qknorm_start = 8, rope_start = 8;
  int out_layers[4] = {11, 15, 19, 23};
  int cam_heads = 16;
};

class Net {
 public:
  ~Net();
  void release();  // 장치 메모리 반납(스트림이 살아 있을 때)
  // dir: config.json + model.safetensors. H, W: 처리 크기(14 의 배수). max_views: 한 번에 넣을 최대 장 수.
  void init(const std::string& dir, int H, int W, int max_views, cudaStream_t st, const Allocator& al = default_allocator());
  // 장치 입력: img_ fp16 [B][H][W][3](preprocess 결과), pose_in_ [B][9](cam=true 일 때)
  // 장치 출력: depth_, conf_ [B][H][W], pose_out_ [B][9](원시 t · q · fov 로짓 전, bias 미포함: decode_pose 참고)
  void forward(int B, bool cam);
  // 둘로 나눈 실행: forward_pre = 조각 묻기 + 시점별 블록 [0, alt_start)(카메라 · 다른 시점과 무관, 키프레임마다 한 번이면 됨) →
  // x_ [B][T][C]. forward_from = 카메라 토큰 + 블록 [alt_start, depth) + 앞 nhead 장의 머리 + 카메라 복호기(전 시점)
  void forward_pre(int B);
  void forward_from(int B, bool cam, int nhead);
  int tokens() const { return T_; }
  // pose_out_ 를 받아 bias · relu 를 붙인 pose_enc [B][9] (t xyz, q xyzw, fov_h, fov_w)
  void decode_pose(int B, std::vector<float>& enc);

  const Config& cfg() const { return cfg_; }
  int H() const { return H_; }
  int W() const { return W_; }
  size_t bytes() const { return mem_.bytes; }
  size_t weight_bytes() const { return wbytes_; }  // 상주 가중치(fp16 행렬 + fp32 bias · LN)
  half* img_ = nullptr;
  float* pose_in_ = nullptr;
  float *depth_ = nullptr, *conf_ = nullptr, *pose_out_ = nullptr;
  // 비교용 덤프: 출력 층 특징 F[4] [B][T][2C](머리 LayerNorm 뒤), 카메라 토큰 cam_tok_ [B][C]
  half* F_[4] = {};
  float* cam_tok_ = nullptr;
  float* x_ = nullptr;  // 잔차 흐름 [B][T][C]

 private:
  struct Blk {
    float *n1g, *n1b, *n2g, *n2b, *qkvb, *projb, *fc1b, *fc2b, *ls1, *ls2;
    float *qng = nullptr, *qnb = nullptr, *kng = nullptr, *knb = nullptr;
    half *qkv, *proj, *fc1, *fc2;
    int hid;
    bool swiglu;
  };
  struct Rcu {
    half *c1 = nullptr, *c2 = nullptr;
    float *b1 = nullptr, *b2 = nullptr;
  };
  struct Fus {
    Rcu rcu[2];
    half* out;
    float* outb;
  };
  enum Mode { kLocal, kGlobal, kSmall };

  half* upW(const std::vector<float>& v);
  half* upW(const std::string& k) { return upW(w_->f32(k)); }
  float* upF(const std::string& k);
  float* upF(const std::vector<float>& v);
  half* upConv(const std::string& k);
  Blk load_block(const std::string& p, int C, bool qknorm, bool swiglu, int hid);
  void block(float* x, int B, int T, int C, int heads, const Blk& b, Mode mode, bool rope, float eps, int pw);
  void cam_enc(int B);
  void head(int v);
  void rcu(int hh, int ww, const Rcu& u, const half* x, half* out);
  std::vector<float> interp_pos(const std::vector<float>& src, int ph, int pw) const;

  Config cfg_;
  cudaStream_t st_ = nullptr;
  std::unique_ptr<SafeTensors> st_w_;
  SafeTensors* w_ = nullptr;
  Arena mem_;
  size_t wbytes_ = 0;
  int H_ = 0, W_ = 0, ph_ = 0, pw_ = 0, np_ = 0, T_ = 0, maxB_ = 0;

  // 등뼈
  half* pe_w_ = nullptr;
  float *pe_b_ = nullptr, *cls_ = nullptr, *pos_ = nullptr, *norm_g_ = nullptr, *norm_b_ = nullptr, *ones_ = nullptr;
  float* cam_token_ = nullptr;  // 학습된 카메라 토큰 [2][C](조건 없을 때)
  std::vector<Blk> blk_;
  // 카메라 부호기
  half *ce_fc1_ = nullptr, *ce_fc2_ = nullptr;
  float *ce_fc1b_, *ce_fc2b_, *ce_tng_, *ce_tnb_, *ce_trg_, *ce_trb_;
  std::vector<Blk> ce_blk_;
  // 카메라 복호기
  half *cd_w0_, *cd_w2_, *cd_t_, *cd_q_, *cd_f_;
  float *cd_b0_, *cd_b2_;
  std::vector<float> cd_tb_, cd_qb_, cd_fb_;
  // 머리
  float *hn_g_, *hn_b_;
  half* proj_w_[4];
  float* proj_b_[4];
  half* rs_w_[2];
  float* rs_b_[2];
  half* rs3_w_;
  float* rs3_b_;
  half* rn_w_[4];
  Fus fus_[4];
  half* oc1_w_;
  float* oc1_b_;
  half *oc2_w_, *oc3_w_;
  float* oc2_b_;
  float oc3_b_[2];

  // 작업 버퍼
  half *patches_, *h_, *qkv_, *q_, *k_, *v_, *mlp_, *mlp2_;
  float *tmpf_, *lbuf_, *xn_;
  half *t0_, *t1_, *fa_, *fb_, *fc_, *fo_, *r0_, *r1_, *l_[4], *rn_[4];
  half *pe_t_[3] = {}, *pe_f_ = nullptr;  // UV 위치 인코딩 표: [np][256 · 512 · 1024], [H·W][128]
  // 카메라 작은 버퍼
  float *ce_x_, *ce_tmp_;
  half *ce_h_, *ce_qkv_, *ce_mlp_, *cd_in_, *cd_h_;
};

}  // namespace d3
