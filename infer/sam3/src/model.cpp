#include "model.hpp"

#include <cmath>
#include <algorithm>
#include <cstring>

namespace sam3 {

static constexpr double kPi = 3.14159265358979323846;  // M_PI(MSVC 에는 없음)

static const std::string V = "detector_model.vision_encoder.backbone.";
static const std::string TX = "detector_model.text_encoder.text_model.";
static const std::string DE = "detector_model.detr_encoder.layers.";
static const std::string DD = "detector_model.detr_decoder.";
static const std::string MD = "detector_model.mask_decoder.";
static const std::string TM = "tracker_model.";

std::vector<float> sine_pos(int H, int W, int F) {
  std::vector<float> o(size_t(H) * W * 2 * F);
  const double two_pi = 2 * kPi;
  for (int r = 0; r < H; ++r)
    for (int c = 0; c < W; ++c) {
      const double ye = (r + 1) / (H + 1e-6) * two_pi, xe = (c + 1) / (W + 1e-6) * two_pi;
      float* p = &o[(size_t(r) * W + c) * 2 * F];
      for (int j = 0; j < F; ++j) {
        const double dt = std::pow(10000.0, 2.0 * (j / 2) / F);
        p[j] = float((j & 1) ? std::cos(ye / dt) : std::sin(ye / dt));
        p[F + j] = float((j & 1) ? std::cos(xe / dt) : std::sin(xe / dt));
      }
    }
  return o;
}

// ---------------- 가중치 ----------------
const __half* Net::up16(const std::vector<float>& v) {
  std::vector<uint16_t> h(v.size());
  for (size_t i = 0; i < v.size(); ++i) h[i] = f2h(v[i]);
  __half* d = wts_.get<__half>(v.size());
  S3_CUDA(cudaMemcpyAsync(d, h.data(), h.size() * 2, cudaMemcpyHostToDevice, s_));
  return d;
}
const float* Net::up32(const std::vector<float>& v) {
  float* d = wts_.get<float>(v.size());
  S3_CUDA(cudaMemcpyAsync(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice, s_));
  return d;
}
const __half* Net::h(const std::string& n) {
  auto it = cache_.find("h:" + n);
  if (it != cache_.end()) return static_cast<const __half*>(it->second);
  auto p = up16(st_->to_f32(n));
  cache_["h:" + n] = p;
  return p;
}
const float* Net::f(const std::string& n) {
  auto it = cache_.find("f:" + n);
  if (it != cache_.end()) return static_cast<const float*>(it->second);
  auto p = up32(st_->to_f32(n));
  cache_["f:" + n] = p;
  return p;
}
const __half* Net::hcat(const std::vector<std::string>& ns) {
  std::string key = "hc:";
  for (auto& n : ns) key += n + "|";
  auto it = cache_.find(key);
  if (it != cache_.end()) return static_cast<const __half*>(it->second);
  std::vector<float> all;
  for (auto& n : ns) {
    auto v = st_->to_f32(n);
    all.insert(all.end(), v.begin(), v.end());
  }
  auto p = up16(all);
  cache_[key] = p;
  return p;
}
const float* Net::fcat(const std::vector<std::string>& ns) {
  std::string key = "fc:";
  for (auto& n : ns) key += n + "|";
  auto it = cache_.find(key);
  if (it != cache_.end()) return static_cast<const float*>(it->second);
  std::vector<float> all;
  for (auto& n : ns) {
    auto v = st_->to_f32(n);
    all.insert(all.end(), v.begin(), v.end());
  }
  auto p = up32(all);
  cache_[key] = p;
  return p;
}
static std::vector<float> perm_conv(const pam::SafeTensors& st, const std::string& n, int cpad) {
  const auto& e = st.at(n);
  const int Co = int(e.shape[0]), Ci = int(e.shape[1]), kh = int(e.shape[2]), kw = int(e.shape[3]);
  const int Cp = std::max(Ci, cpad);
  auto w = st.to_f32(n);
  std::vector<float> o(size_t(Co) * kh * kw * Cp, 0.f);
  for (int co = 0; co < Co; ++co)
    for (int ci = 0; ci < Ci; ++ci)
      for (int y = 0; y < kh; ++y)
        for (int x = 0; x < kw; ++x) o[((size_t(co) * kh + y) * kw + x) * Cp + ci] = w[((size_t(co) * Ci + ci) * kh + y) * kw + x];
  return o;
}
const __half* Net::hconv(const std::string& n, int cpad) {
  auto it = cache_.find("hv:" + n);
  if (it != cache_.end()) return static_cast<const __half*>(it->second);
  auto p = up16(perm_conv(*st_, n, cpad));
  cache_["hv:" + n] = p;
  return p;
}
const float* Net::fconv(const std::string& n) {
  auto it = cache_.find("fv:" + n);
  if (it != cache_.end()) return static_cast<const float*>(it->second);
  auto p = up32(perm_conv(*st_, n, 0));
  cache_["fv:" + n] = p;
  return p;
}
const __half* Net::hdeconv(const std::string& n) {
  auto it = cache_.find("hd:" + n);
  if (it != cache_.end()) return static_cast<const __half*>(it->second);
  const auto& e = st_->at(n);
  const int Ci = int(e.shape[0]), Co = int(e.shape[1]);
  auto w = st_->to_f32(n);
  std::vector<float> o(size_t(4) * Co * Ci);
  for (int ci = 0; ci < Ci; ++ci)
    for (int co = 0; co < Co; ++co)
      for (int t = 0; t < 4; ++t) o[(size_t(t) * Co + co) * Ci + ci] = w[(size_t(ci) * Co + co) * 4 + t];
  auto p = up16(o);
  cache_["hd:" + n] = p;
  return p;
}

// ---------------- 만들기 ----------------
Net::Net(const std::string& dir, const NetOpts& o, pam::Stream& s) : o_(o), s_(s.get()) {
  S3_CHECK(o.img % 336 == 0 && o.img >= 336 && o.img <= 1008, "image size %d: 336, 672 or 1008", o.img);
  IMG_ = o.img, G_ = o.img / 14, N_ = G_ * G_, S1_ = 2 * G_, S0_ = 4 * G_;
  st_ = std::make_unique<pam::SafeTensors>(pam::SafeTensors::open(dir + "/model.safetensors"));
  wts_.init(size_t(64) << 20, s, true);
  // --- 상수 ---
  {
    auto p = sine_pos(G_, G_, 128);
    pos_ = up16(p);
    p = sine_pos(72, 72, 128);
    for (auto& v : p) v *= 0.1f;
    pos01_ = up16(p);
    maskmem_pos = const_cast<__half*>(up16(sine_pos(72, 72, 32)));
  }
  {
    auto G = st_->to_f32(TM + "shared_image_embedding.positional_embedding");  // [2,128]
    std::vector<float> pe(size_t(kTok) * 256);
    for (int r = 0; r < 72; ++r)
      for (int c = 0; c < 72; ++c) {
        const float cx = 2.f * (c + 0.5f) / 72.f - 1.f, cy = 2.f * (r + 0.5f) / 72.f - 1.f;
        for (int j = 0; j < 128; ++j) {
          const double v = 2 * kPi * (cx * G[j] + cy * G[128 + j]);
          pe[(size_t(r) * 72 + c) * 256 + j] = float(std::sin(v));
          pe[(size_t(r) * 72 + c) * 256 + 128 + j] = float(std::cos(v));
        }
      }
    img_pe_ = up16(pe);
    std::vector<float> tok;
    for (auto n : {"mask_decoder.obj_score_token.weight", "mask_decoder.iou_token.weight", "mask_decoder.mask_tokens.weight",
                   "prompt_encoder.not_a_point_embed.weight", "prompt_encoder.not_a_point_embed.weight"}) {
      auto v = st_->to_f32(TM + n);
      tok.insert(tok.end(), v.begin(), v.end());
    }
    tok_ = up16(tok);
    tok_host_ = tok;
    pt_g_ = st_->to_f32(TM + "prompt_encoder.shared_embedding.positional_embedding");  // [2,128]
    auto pt = st_->to_f32(TM + "prompt_encoder.point_embed.weight");                   // [4,256]: 0 음성 · 1 양성 · 2 · 3 상자 모서리
    pt_pos_.assign(pt.begin() + 256, pt.begin() + 512);
    pt_pad_ = st_->to_f32(TM + "prompt_encoder.not_a_point_embed.weight");
    no_mem_ = up16(st_->to_f32(TM + "no_memory_embedding"));
    {
      // 기하 토큰 첫 값(상자 · 점이 없으면 cls 하나뿐): LN(final_proj(cls)), LayerNorm eps 1e-5
      const std::string GE = "detector_model.geometry_encoder.";
      auto cls = st_->to_f32(GE + "cls_embed.weight"), w = st_->to_f32(GE + "final_proj.weight"), b = st_->to_f32(GE + "final_proj.bias");
      auto g = st_->to_f32(GE + "prompt_layer_norm.weight"), be = st_->to_f32(GE + "prompt_layer_norm.bias");
      std::vector<float> y(256);
      for (int o = 0; o < 256; ++o) {
        double a = b[o];
        for (int i = 0; i < 256; ++i) a += double(w[size_t(o) * 256 + i]) * cls[i];
        y[o] = float(a);
      }
      double mu = 0, var = 0;
      for (float v : y) mu += v;
      mu /= 256;
      for (float v : y) var += (v - mu) * (v - mu);
      var /= 256;
      for (int o = 0; o < 256; ++o) y[o] = float((y[o] - mu) / std::sqrt(var + 1e-5)) * g[o] + be[o];
      geo0_ = up32(y);
    }
    no_mask_ = up16(st_->to_f32(TM + "prompt_encoder.no_mask_embed.weight"));
    occ_ = up16(st_->to_f32(TM + "occlusion_spatial_embedding_parameter"));
    mem_tpos = st_->to_f32(TM + "memory_temporal_positional_encoding");
    no_obj_ptr = st_->to_f32(TM + "no_object_pointer");
    tpos_proj_w = st_->to_f32(TM + "temporal_positional_encoding_projection_layer.weight");
    tpos_proj_b = st_->to_f32(TM + "temporal_positional_encoding_projection_layer.bias");
  }
  {
    auto pt = st_->to_f32(DD + "presence_token.weight"), qe = st_->to_f32(DD + "query_embed.weight");
    pt.insert(pt.end(), qe.begin(), qe.end());
    dec_init_ = up32(pt);
    auto rp = st_->to_f32(DD + "reference_points.weight");
    for (auto& v : rp) v = 1.f / (1.f + std::exp(-v));
    box_init_ = up32(rp);
  }
  {
    // ViT RoPE: 짝 p<16 → 열, p≥16 → 행. 창(24x24, 척도 1) · 전역(72x72 를 창 순서로, 척도 1/3)
    std::vector<float> cw(576 * 32), sw(576 * 32), cg(size_t(N_) * 32), sg(size_t(N_) * 32);
    auto fill = [](float* c, float* s, double col, double row) {
      for (int p = 0; p < 32; ++p) {
        const double inv = std::pow(10000.0, -2.0 * (p % 16) / 32.0);
        const double a = (p < 16 ? col : row) * inv;
        c[p] = float(std::cos(a));
        s[p] = float(std::sin(a));
      }
    };
    for (int t = 0; t < 576; ++t) fill(&cw[t * 32], &sw[t * 32], t % 24, t / 24);
    const int nw = G_ / 24;
    for (int t = 0; t < N_; ++t) {
      const int wi = t / 576, l = t % 576, row = (wi / nw) * 24 + l / 24, col = (wi % nw) * 24 + l % 24;
      fill(&cg[size_t(t) * 32], &sg[size_t(t) * 32], col * 24.0 / G_, row * 24.0 / G_);
    }
    vcos_w_ = up32(cw), vsin_w_ = up32(sw), vcos_g_ = up32(cg), vsin_g_ = up32(sg);
    // 메모리 주의 RoPE(머리 차원 256, 래스터 72x72): 짝 p<64 → 열, p≥64 → 행
    qcos.resize(size_t(kTok) * 128), qsin.resize(size_t(kTok) * 128);
    for (int t = 0; t < kTok; ++t)
      for (int p = 0; p < 128; ++p) {
        const double inv = std::pow(10000.0, -2.0 * (p % 64) / 128.0);
        const double a = (p < 64 ? t % 72 : t / 72) * inv;
        qcos[size_t(t) * 128 + p] = float(std::cos(a));
        qsin[size_t(t) * 128 + p] = float(std::sin(a));
      }
    qcos_d_ = up32(qcos), qsin_d_ = up32(qsin);
  }
  tok_emb_pos_ = st_->to_f32(TX + "embeddings.position_embedding.weight");

  // --- 가중치 미리 올리기(첫 프레임에서 올리지 않게) ---
  hconv(V + "embeddings.patch_embeddings.projection.weight", 8);
  h(V + "embeddings.position_embeddings");
  for (int i = 0; i < 32; ++i) {
    const std::string L = V + "layers." + std::to_string(i) + ".";
    hcat({L + "attention.q_proj.weight", L + "attention.k_proj.weight", L + "attention.v_proj.weight"});
    fcat({L + "attention.q_proj.bias", L + "attention.k_proj.bias", L + "attention.v_proj.bias"});
    h(L + "attention.o_proj.weight"), h(L + "mlp.fc1.weight"), h(L + "mlp.fc2.weight");
  }

  // --- 오래 사는 버퍼 ---
  work_.init((o.work_mb ? o.work_mb : size_t(std::max(300 + 60 * o.max_prompts, 120 + 80 * o.max_objs))) << 20, s);
  // 검출 목 · 픽셀 디코더 자리는 글 프롬프트가 있을 때만(점 격자는 추적 목만 씀)
  const size_t det = o.max_prompts > 0;
  det0 = work_.get<__half>(det * S0_ * S0_ * 256);
  det1 = work_.get<__half>(det * S1_ * S1_ * 256);
  det2 = work_.get<__half>(det * N_ * 256);
  trk_s0 = work_.get<__half>(size_t(288 * 288) * 32);
  trk_s1 = work_.get<__half>(size_t(144 * 144) * 64);
  trk2 = work_.get<__half>(size_t(kTok) * 256);
  const int NP = o.max_prompts, OB = o.max_objs;
  dlogits_ = work_.get<float>(NP * 200);
  dpres_ = work_.get<float>(NP);
  dbox_ = work_.get<float>(NP * 800);
  dmembed_ = work_.get<__half>(size_t(NP) * 200 * 256);
  dinst_ = work_.get<__half>(det * S0_ * S0_ * 256);
  denc_ = work_.get<float>(size_t(NP) * N_ * 256);
  dec_masks_ = work_.get<float>(size_t(OB) * 4 * 82944);
  dec_iou_ = work_.get<float>(OB * 4);
  dec_obj_ = work_.get<float>(OB);
  dec_ptr_ = work_.get<float>(OB * 4 * 256);
  pt_x0_ = work_.get<float>(size_t(kTok) * 256);
  for (__half** t : {&pt_k0_, &pt_v0_, &pt_q0_, &pt_tk1_, &pt_tq1_, &pt_tkf_}) *t = work_.get<__half>(size_t(kTok) * 128);
  S3_CUDA(cudaStreamSynchronize(s_));
}
Net::~Net() = default;

// ---------------- 비전 ----------------
void Net::neck(const std::string& p, const __half* x, __half* l0, __half* l1, __half* l2) {
  const size_t mk = work_.mark();
  __half* t1 = work_.get<__half>(size_t(S1_) * S1_ * 512);
  __half* t2 = work_.get<__half>(size_t(S0_) * S0_ * 256);
  __half* t3 = work_.get<__half>(size_t(S0_) * S0_ * 256);
  const std::string F = p + "fpn_layers.";
  deconv2(s_, x, 1, G_, G_, 1024, hdeconv(F + "0.scale_layers.0.weight"), f(F + "0.scale_layers.0.bias"), 512, t1, nullptr, ACT_GELU);
  deconv2(s_, t1, 1, S1_, S1_, 512, hdeconv(F + "0.scale_layers.2.weight"), f(F + "0.scale_layers.2.bias"), 256, t2);
  conv(s_, t2, 1, S0_, S0_, 256, hconv(F + "0.proj1.weight"), f(F + "0.proj1.bias"), 256, 1, 1, 0, t3);
  conv(s_, t3, 1, S0_, S0_, 256, hconv(F + "0.proj2.weight"), f(F + "0.proj2.bias"), 256, 3, 1, 1, l0);
  deconv2(s_, x, 1, G_, G_, 1024, hdeconv(F + "1.scale_layers.0.weight"), f(F + "1.scale_layers.0.bias"), 512, t1);
  conv(s_, t1, 1, S1_, S1_, 512, hconv(F + "1.proj1.weight"), f(F + "1.proj1.bias"), 256, 1, 1, 0, t3);
  conv(s_, t3, 1, S1_, S1_, 256, hconv(F + "1.proj2.weight"), f(F + "1.proj2.bias"), 256, 3, 1, 1, l1);
  conv(s_, x, 1, G_, G_, 1024, hconv(F + "2.proj1.weight"), f(F + "2.proj1.bias"), 256, 1, 1, 0, t3);
  conv(s_, t3, 1, G_, G_, 256, hconv(F + "2.proj2.weight"), f(F + "2.proj2.bias"), 256, 3, 1, 1, l2);
  work_.reset(mk);
}

void Net::prepare_resize(int w, int h_) {
  if (rtab_.count({w, h_})) return;
  auto mk_tab = [&](int in) {
    std::vector<int> st;
    std::vector<short> wt;
    ResizeTab t;
    t.prec = resize_tab_host(in, IMG_, st, wt);
    int* ds = wts_.get<int>(st.size());
    short* dw = wts_.get<short>(wt.size());
    S3_CUDA(cudaMemcpyAsync(ds, st.data(), st.size() * 4, cudaMemcpyHostToDevice, s_));
    S3_CUDA(cudaMemcpyAsync(dw, wt.data(), wt.size() * 2, cudaMemcpyHostToDevice, s_));
    S3_CUDA(cudaStreamSynchronize(s_));
    t.start = ds, t.w = dw;
    return t;
  };
  rtab_.emplace(std::make_pair(w, h_), std::make_pair(mk_tab(w), mk_tab(h_)));
}

void Net::vision(const uint8_t* rgb, int w, int h_, float* pix_dbg, float* vit_dbg, bool det, bool trk) {
  const size_t mk = work_.mark();
  const int N = N_, C = 1024;
  __half* P = work_.get<__half>(size_t(N) * 1568);
  __half* t16 = work_.get<__half>(size_t(N) * C);
  float* x = work_.get<float>(size_t(N) * C);
  __half* qkv = work_.get<__half>(size_t(N) * 3 * C);
  __half* ao = work_.get<__half>(size_t(N) * C);
  __half* m = work_.get<__half>(size_t(N) * 4736);
  if (pix_override) {
    patch_rows_pix(s_, pix_override, P);
  } else {
    prepare_resize(w, h_);
    auto it = rtab_.find({w, h_});
    uint8_t* tmp = work_.get<uint8_t>(size_t(h_) * IMG_ * 3);
    patch_rows(s_, rgb, w, h_, it->second.first, it->second.second, tmp, P, pix_dbg, IMG_);
  }
  linear(s_, P, N, 1568, hconv(V + "embeddings.patch_embeddings.projection.weight", 8), nullptr, C, t16);
  to_f32(s_, t16, x, int64_t(N) * C, h(V + "embeddings.position_embeddings"), 576 * C);
  layernorm(s_, x, t16, f(V + "layer_norm.weight"), f(V + "layer_norm.bias"), N, C, 1e-6f);
  to_f32(s_, t16, x, int64_t(N) * C);
  if (vit_hook) vit_hook(-1, x);
  for (int i = 0; i < 32; ++i) {
    const std::string L = V + "layers." + std::to_string(i) + ".";
    const bool glob = i == 7 || i == 15 || i == 23 || i == 31;
    layernorm(s_, x, t16, f(L + "layer_norm1.weight"), f(L + "layer_norm1.bias"), N, C, 1e-6f);
    linear(s_, t16, N, C, hcat({L + "attention.q_proj.weight", L + "attention.k_proj.weight", L + "attention.v_proj.weight"}),
           fcat({L + "attention.q_proj.bias", L + "attention.k_proj.bias", L + "attention.v_proj.bias"}), 3 * C, qkv);
    rope(s_, qkv, 3 * C, N, 32, 64, glob ? vcos_g_ : vcos_w_, glob ? vsin_g_ : vsin_w_, glob ? 0 : 576);
    const int n = glob ? N : 576;
    AttnP p = attn_tok(qkv, 3 * C, int64_t(n) * 3 * C, qkv + C, 3 * C, int64_t(n) * 3 * C, qkv + 2 * C, 3 * C, int64_t(n) * 3 * C, ao, C,
                       int64_t(n) * C, 64, n, n, 0.125f);
    attention(p, N / n, 16, 64, s_);
    linear_res(s_, ao, N, C, h(L + "attention.o_proj.weight"), f(L + "attention.o_proj.bias"), C, x);
    layernorm(s_, x, t16, f(L + "layer_norm2.weight"), f(L + "layer_norm2.bias"), N, C, 1e-6f);
    linear(s_, t16, N, C, h(L + "mlp.fc1.weight"), f(L + "mlp.fc1.bias"), 4736, m, ACT_GELU);
    linear_res(s_, m, N, 4736, h(L + "mlp.fc2.weight"), f(L + "mlp.fc2.bias"), C, x);
    if (vit_hook) vit_hook(i, x);
  }
  win_to_raster(s_, x, t16, C, G_);
  if (vit_dbg) to_f32(s_, t16, vit_dbg, int64_t(N) * C);
  neck_from(t16, det, trk);
  work_.reset(mk);
}

void Net::neck_from(const __half* t16, bool det, bool trk) {
  const size_t mk = work_.mark();
  if (det) neck("detector_model.vision_encoder.neck.", t16, det0, det1, det2);
  if (trk && G_ == 72) {
    __half* a0 = work_.get<__half>(size_t(288 * 288) * 256);
    __half* a1 = work_.get<__half>(size_t(144 * 144) * 256);
    neck("tracker_neck.", t16, a0, a1, trk2);
    conv(s_, a0, 1, 288, 288, 256, hconv(TM + "mask_decoder.conv_s0.weight"), f(TM + "mask_decoder.conv_s0.bias"), 32, 1, 1, 0, trk_s0);
    conv(s_, a1, 1, 144, 144, 256, hconv(TM + "mask_decoder.conv_s1.weight"), f(TM + "mask_decoder.conv_s1.bias"), 64, 1, 1, 0, trk_s1);
  }
  work_.reset(mk);
}

void Net::neck_from_f32(const float* feat, bool det, bool trk) {
  const size_t mk = work_.mark();
  __half* t16 = work_.get<__half>(size_t(N_) * 1024);
  to_f16(s_, feat, t16, int64_t(N_) * 1024);
  neck_from(t16, det, trk);
  work_.reset(mk);
}

// ---------------- 글 ----------------
void Net::text(int n, const int* ids, __half* out) {
  const size_t mk = work_.mark();
  const int R = n * kT, C = 1024;
  const auto& te = st_->at(TX + "embeddings.token_embedding.weight");
  S3_CHECK(te.dtype == pam::DType::F32, "token embedding dtype");
  const float* tab = static_cast<const float*>(te.host);
  std::vector<float> xh(size_t(R) * C);
  for (int r = 0; r < R; ++r)
    for (int c = 0; c < C; ++c) xh[size_t(r) * C + c] = tab[size_t(ids[r]) * C + c] + tok_emb_pos_[size_t(r % kT) * C + c];
  float* x = work_.get<float>(size_t(R) * C);
  __half* t16 = work_.get<__half>(size_t(R) * C);
  __half* qkv = work_.get<__half>(size_t(R) * 3 * C);
  __half* ao = work_.get<__half>(size_t(R) * C);
  __half* m = work_.get<__half>(size_t(R) * 4096);
  S3_CUDA(cudaMemcpyAsync(x, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice, s_));
  for (int i = 0; i < 24; ++i) {
    const std::string L = TX + "encoder.layers." + std::to_string(i) + ".";
    layernorm(s_, x, t16, f(L + "layer_norm1.weight"), f(L + "layer_norm1.bias"), R, C, 1e-5f);
    linear(s_, t16, R, C, hcat({L + "self_attn.q_proj.weight", L + "self_attn.k_proj.weight", L + "self_attn.v_proj.weight"}),
           fcat({L + "self_attn.q_proj.bias", L + "self_attn.k_proj.bias", L + "self_attn.v_proj.bias"}), 3 * C, qkv);
    AttnP p = attn_tok(qkv, 3 * C, int64_t(kT) * 3 * C, qkv + C, 3 * C, int64_t(kT) * 3 * C, qkv + 2 * C, 3 * C, int64_t(kT) * 3 * C, ao, C,
                       int64_t(kT) * C, 64, kT, kT, 0.125f);
    p.causal = 1;
    attention(p, n, 16, 64, s_);
    linear_res(s_, ao, R, C, h(L + "self_attn.out_proj.weight"), f(L + "self_attn.out_proj.bias"), C, x);
    layernorm(s_, x, t16, f(L + "layer_norm2.weight"), f(L + "layer_norm2.bias"), R, C, 1e-5f);
    linear(s_, t16, R, C, h(L + "mlp.fc1.weight"), f(L + "mlp.fc1.bias"), 4096, m, ACT_GELU);
    linear_res(s_, m, R, 4096, h(L + "mlp.fc2.weight"), f(L + "mlp.fc2.bias"), C, x);
  }
  layernorm(s_, x, t16, f(TX + "final_layer_norm.weight"), f(TX + "final_layer_norm.bias"), R, C, 1e-5f);
  linear(s_, t16, R, C, h("detector_model.text_projection.weight"), f("detector_model.text_projection.bias"), 256, out);
  S3_CUDA(cudaStreamSynchronize(s_));  // xh 수명
  work_.reset(mk);
}

// 작은 MLP(ReLU 사이): layers 이름 목록, 마지막은 선형
void Net::mlp3(const std::string& p, const __half* x, int64_t lda, int64_t za, int M, int batch, int out_dim, void* y, bool y_f32,
               int64_t ldy, int64_t zy, bool) {
  // p 는 "a|b|c" 처럼 층 접두사들
  std::vector<std::string> L;
  for (size_t i = 0, j; i < p.size(); i = j + 1) {
    j = p.find('|', i);
    if (j == std::string::npos) j = p.size();
    L.push_back(p.substr(i, j - i));
  }
  const size_t mk = work_.mark();
  const __half* in = x;
  int64_t ld = lda, z = za;
  for (size_t k = 0; k < L.size(); ++k) {
    const auto& e = st_->at(L[k] + ".weight");
    const int No = int(e.shape[0]), Ki = int(e.shape[1]);
    const bool last = k + 1 == L.size();
    Gemm g{in, ld, z, h(L[k] + ".weight"), Ki, 0, nullptr, 0, 0};
    g.bias = f(L[k] + ".bias");
    if (last) {
      S3_CHECK(No == out_dim, "%s out %d != %d", L[k].c_str(), No, out_dim);
      g.c = y, g.ldc = ldy, g.zc = zy, g.c_f32 = y_f32;
    } else {
      __half* t = work_.get<__half>(size_t(M) * batch * No);
      g.c = t, g.ldc = No, g.zc = int64_t(M) * No, g.act = ACT_RELU;
      in = t, ld = No, z = int64_t(M) * No;
    }
    gemm(s_, M, No, Ki, batch, g);
  }
  work_.reset(mk);
}

// ---------------- 검출기 ----------------
// 기하 인코더(공식 SequenceGeometryEncoder, 상자 · 점 없음): geo0_ → 3 층(앞 LN, 자기 주의 · 사진 교차 주의(키 = det2 + 위치) · ReLU MLP) → 끝 LN
void Net::geo_token(__half* out) {
  const size_t mk = work_.mark();
  const int N = N_, C = 256;
  const std::string GE = "detector_model.geometry_encoder.";
  float* x = work_.get<float>(C);
  __half* h16 = work_.get<__half>(C);
  __half* m16 = work_.get<__half>(2048);
  __half* kp = work_.get<__half>(size_t(N) * C);
  S3_CUDA(cudaMemcpyAsync(x, geo0_, C * 4, cudaMemcpyDeviceToDevice, s_));
  add_f16(s_, det2, pos_, kp, int64_t(N) * C);
  for (int l = 0; l < 3; ++l) {
    const std::string L = GE + "layers." + std::to_string(l) + ".";
    layernorm(s_, x, h16, f(L + "layer_norm1.weight"), f(L + "layer_norm1.bias"), 1, C, 1e-5f);
    tattn(L + "self_attn", h16, 1, h16, h16, 1, 1, x, true);
    layernorm(s_, x, h16, f(L + "layer_norm2.weight"), f(L + "layer_norm2.bias"), 1, C, 1e-5f);
    tattn(L + "cross_attn", h16, 1, kp, det2, N, 1, x, true);
    layernorm(s_, x, h16, f(L + "layer_norm3.weight"), f(L + "layer_norm3.bias"), 1, C, 1e-5f);
    linear(s_, h16, 1, C, h(L + "mlp.fc1.weight"), f(L + "mlp.fc1.bias"), 2048, m16, ACT_RELU);
    linear_res(s_, m16, 1, 2048, h(L + "mlp.fc2.weight"), f(L + "mlp.fc2.bias"), C, x);
  }
  layernorm(s_, x, out, f(GE + "output_layer_norm.weight"), f(GE + "output_layer_norm.bias"), 1, C, 1e-5f);
  work_.reset(mk);
}

DetOut Net::detect(int n, const __half* text, const __half* tbias, const float* tvalid) {
  S3_CHECK(n >= 1 && n <= o_.max_prompts, "detect: n=%d (max %d)", n, o_.max_prompts);
  const size_t mk = work_.mark();
  const int N = N_, C = 256, R = n * N, T = 201;
  const float sc = 1.f / std::sqrt(32.f);
  float* x = work_.get<float>(size_t(R) * C);
  __half* h16 = work_.get<__half>(size_t(R) * C);
  __half* hp = work_.get<__half>(size_t(R) * C);
  __half* qk = work_.get<__half>(size_t(R) * 2 * C);
  __half* v16 = work_.get<__half>(size_t(R) * C);
  __half* ao = work_.get<__half>(size_t(R) * C);
  __half* m16 = work_.get<__half>(size_t(R) * 2048);
  __half* kv = work_.get<__half>(size_t(n) * kP * 2 * C);
  auto tattn_bias = [&](AttnP& p) {
    p.bias = tbias, p.bb = kP, p.bh = 0, p.bq = 0, p.bk = 1;
  };
  // --- 인코더 ---
  auto enc_self = [&](const std::string& L, int b) {
    layernorm(s_, x, h16, f(L + "layer_norm1.weight"), f(L + "layer_norm1.bias"), b * N, C, 1e-5f, pos_, N, hp);
    linear(s_, hp, b * N, C, hcat({L + "self_attn.q_proj.weight", L + "self_attn.k_proj.weight"}),
           fcat({L + "self_attn.q_proj.bias", L + "self_attn.k_proj.bias"}), 2 * C, qk);
    linear(s_, h16, b * N, C, h(L + "self_attn.v_proj.weight"), f(L + "self_attn.v_proj.bias"), C, v16);
    AttnP p = attn_tok(qk, 2 * C, int64_t(N) * 2 * C, qk + C, 2 * C, int64_t(N) * 2 * C, v16, C, int64_t(N) * C, ao, C, int64_t(N) * C, 32, N, N, sc);
    attention(p, b, 8, 32, s_);
    linear_res(s_, ao, b * N, C, h(L + "self_attn.o_proj.weight"), f(L + "self_attn.o_proj.bias"), C, x);
  };
  // 0 층 자기 주의는 모든 프롬프트가 같은 입력(사진) → 한 번 돌리고 n 번 복제
  to_f32(s_, det2, x, int64_t(N) * C);
  enc_self(DE + "0.", 1);
  repeat_rows(s_, x, int64_t(N) * C * 4, x + size_t(N) * C, n - 1);
  for (int l = 0; l < 6; ++l) {
    const std::string L = DE + std::to_string(l) + ".";
    if (l > 0) enc_self(L, n);
    AttnP p;
    layernorm(s_, x, h16, f(L + "layer_norm2.weight"), f(L + "layer_norm2.bias"), R, C, 1e-5f);
    linear(s_, h16, R, C, h(L + "cross_attn.q_proj.weight"), f(L + "cross_attn.q_proj.bias"), C, hp);
    linear(s_, text, n * kP, C, hcat({L + "cross_attn.k_proj.weight", L + "cross_attn.v_proj.weight"}),
           fcat({L + "cross_attn.k_proj.bias", L + "cross_attn.v_proj.bias"}), 2 * C, kv);
    p = attn_tok(hp, C, int64_t(N) * C, kv, 2 * C, int64_t(kP) * 2 * C, kv + C, 2 * C, int64_t(kP) * 2 * C, ao, C, int64_t(N) * C, 32, N, kP, sc);
    tattn_bias(p);
    attention(p, n, 8, 32, s_);
    linear_res(s_, ao, R, C, h(L + "cross_attn.o_proj.weight"), f(L + "cross_attn.o_proj.bias"), C, x);
    layernorm(s_, x, h16, f(L + "layer_norm3.weight"), f(L + "layer_norm3.bias"), R, C, 1e-5f);
    linear(s_, h16, R, C, h(L + "mlp.fc1.weight"), f(L + "mlp.fc1.bias"), 2048, m16, ACT_RELU);
    linear_res(s_, m16, R, 2048, h(L + "mlp.fc2.weight"), f(L + "mlp.fc2.bias"), C, x);
  }
  __half* enc = work_.get<__half>(size_t(R) * C);
  __half* kpos = work_.get<__half>(size_t(R) * C);
  to_f16(s_, x, enc, int64_t(R) * C);
  add_f16(s_, enc, pos_, kpos, int64_t(R) * C, int64_t(N) * C);

  // --- 디코더 ---
  const int RT = n * T;
  float* t32 = work_.get<float>(size_t(RT) * C);
  __half* d16 = work_.get<__half>(size_t(RT) * C);
  __half* dq = work_.get<__half>(size_t(RT) * C);
  __half* qpos = work_.get<__half>(size_t(RT) * C);
  __half* on = work_.get<__half>(size_t(RT) * C);
  __half* qse = work_.get<__half>(size_t(n) * kQ * 512);
  __half* rp = work_.get<__half>(size_t(n) * kQ * C);
  __half* rpb = work_.get<__half>(size_t(n) * 8 * T * N);
  float* tx = work_.get<float>(size_t(n) * kQ * G_ * 8);
  float* ty = work_.get<float>(size_t(n) * kQ * G_ * 8);
  float* delta = work_.get<float>(size_t(n) * kQ * 4);
  float* box = dbox_;
  for (int b = 0; b < n; ++b) {
    S3_CUDA(cudaMemcpyAsync(t32 + size_t(b) * T * C, dec_init_, size_t(T) * C * 4, cudaMemcpyDeviceToDevice, s_));
    S3_CUDA(cudaMemcpyAsync(box + size_t(b) * kQ * 4, box_init_, size_t(kQ) * 16, cudaMemcpyDeviceToDevice, s_));
  }
  to_f16(s_, t32, d16, int64_t(RT) * C);
  S3_CUDA(cudaMemsetAsync(qpos, 0, size_t(RT) * C * 2, s_));
  for (int l = 0; l < 6; ++l) {
    const std::string L = DD + "layers." + std::to_string(l) + ".";
    box_sine(s_, box, qse, n * kQ);
    linear(s_, qse, n * kQ, 512, h(DD + "ref_point_head.layer1.weight"), f(DD + "ref_point_head.layer1.bias"), C, rp, ACT_RELU);
    {
      Gemm g{rp, C, int64_t(kQ) * C, h(DD + "ref_point_head.layer2.weight"), C, 0, qpos + C, C, int64_t(T) * C};
      g.bias = f(DD + "ref_point_head.layer2.bias");
      gemm(s_, kQ, C, C, n, g);
    }
    box_rpb(s_, box, n, kQ, f(DD + "box_rpb_embed_x.layer1.weight"), f(DD + "box_rpb_embed_x.layer1.bias"), f(DD + "box_rpb_embed_x.layer2.weight"),
            f(DD + "box_rpb_embed_x.layer2.bias"), f(DD + "box_rpb_embed_y.layer1.weight"), f(DD + "box_rpb_embed_y.layer1.bias"),
            f(DD + "box_rpb_embed_y.layer2.weight"), f(DD + "box_rpb_embed_y.layer2.bias"), tx, ty, rpb, G_);
    // 자기 주의
    add_f16(s_, d16, qpos, dq, int64_t(RT) * C);
    linear(s_, dq, RT, C, hcat({L + "self_attn.q_proj.weight", L + "self_attn.k_proj.weight"}),
           fcat({L + "self_attn.q_proj.bias", L + "self_attn.k_proj.bias"}), 2 * C, qk);
    linear(s_, d16, RT, C, h(L + "self_attn.v_proj.weight"), f(L + "self_attn.v_proj.bias"), C, v16);
    AttnP p = attn_tok(qk, 2 * C, int64_t(T) * 2 * C, qk + C, 2 * C, int64_t(T) * 2 * C, v16, C, int64_t(T) * C, ao, C, int64_t(T) * C, 32, T, T, sc);
    attention(p, n, 8, 32, s_);
    to_f32(s_, d16, t32, int64_t(RT) * C);
    linear_res(s_, ao, RT, C, h(L + "self_attn.o_proj.weight"), f(L + "self_attn.o_proj.bias"), C, t32);
    layernorm(s_, t32, d16, f(L + "self_attn_layer_norm.weight"), f(L + "self_attn_layer_norm.bias"), RT, C, 1e-5f);
    // 글 교차 주의
    add_f16(s_, d16, qpos, dq, int64_t(RT) * C);
    linear(s_, dq, RT, C, h(L + "text_cross_attn.q_proj.weight"), f(L + "text_cross_attn.q_proj.bias"), C, hp);
    linear(s_, text, n * kP, C, hcat({L + "text_cross_attn.k_proj.weight", L + "text_cross_attn.v_proj.weight"}),
           fcat({L + "text_cross_attn.k_proj.bias", L + "text_cross_attn.v_proj.bias"}), 2 * C, kv);
    p = attn_tok(hp, C, int64_t(T) * C, kv, 2 * C, int64_t(kP) * 2 * C, kv + C, 2 * C, int64_t(kP) * 2 * C, ao, C, int64_t(T) * C, 32, T, kP, sc);
    tattn_bias(p);
    attention(p, n, 8, 32, s_);
    to_f32(s_, d16, t32, int64_t(RT) * C);
    linear_res(s_, ao, RT, C, h(L + "text_cross_attn.o_proj.weight"), f(L + "text_cross_attn.o_proj.bias"), C, t32);
    layernorm(s_, t32, d16, f(L + "text_cross_attn_layer_norm.weight"), f(L + "text_cross_attn_layer_norm.bias"), RT, C, 1e-5f);
    // 비전 교차 주의(상자 bias)
    add_f16(s_, d16, qpos, dq, int64_t(RT) * C);
    linear(s_, dq, RT, C, h(L + "vision_cross_attn.q_proj.weight"), f(L + "vision_cross_attn.q_proj.bias"), C, hp);
    linear(s_, kpos, R, C, h(L + "vision_cross_attn.k_proj.weight"), f(L + "vision_cross_attn.k_proj.bias"), C, qk);
    linear(s_, enc, R, C, h(L + "vision_cross_attn.v_proj.weight"), f(L + "vision_cross_attn.v_proj.bias"), C, v16);
    p = attn_tok(hp, C, int64_t(T) * C, qk, C, int64_t(N) * C, v16, C, int64_t(N) * C, ao, C, int64_t(T) * C, 32, T, N, sc);
    p.bias = rpb, p.bb = int64_t(8) * T * N, p.bh = int64_t(T) * N, p.bq = N, p.bk = 1;
    attention(p, n, 8, 32, s_);
    to_f32(s_, d16, t32, int64_t(RT) * C);
    linear_res(s_, ao, RT, C, h(L + "vision_cross_attn.o_proj.weight"), f(L + "vision_cross_attn.o_proj.bias"), C, t32);
    layernorm(s_, t32, d16, f(L + "vision_cross_attn_layer_norm.weight"), f(L + "vision_cross_attn_layer_norm.bias"), RT, C, 1e-5f);
    // MLP
    linear(s_, d16, RT, C, h(L + "mlp.fc1.weight"), f(L + "mlp.fc1.bias"), 2048, m16, ACT_RELU);
    to_f32(s_, d16, t32, int64_t(RT) * C);
    linear_res(s_, m16, RT, 2048, h(L + "mlp.fc2.weight"), f(L + "mlp.fc2.bias"), C, t32);
    layernorm(s_, t32, d16, f(L + "mlp_layer_norm.weight"), f(L + "mlp_layer_norm.bias"), RT, C, 1e-5f);
    // 상자 다듬기
    layernorm(s_, d16, on, f(DD + "output_layer_norm.weight"), f(DD + "output_layer_norm.bias"), RT, C, 1e-5f);
    mlp3(DD + "box_head.layer1|" + DD + "box_head.layer2|" + DD + "box_head.layer3", on + C, C, int64_t(T) * C, kQ, n, 4, delta, true, 4, kQ * 4);
    box_refine(s_, box, delta, n * kQ * 4);
  }
  // 존재 점수
  layernorm(s_, d16, dq, f(DD + "presence_layer_norm.weight"), f(DD + "presence_layer_norm.bias"), RT, C, 1e-5f);
  mlp3(DD + "presence_head.layer1|" + DD + "presence_head.layer2|" + DD + "presence_head.layer3", dq, C, int64_t(T) * C, 1, n, 1, dpres_, true, 1, 1);
  // 점수(질의 · 글 내적)
  {
    const std::string S = "detector_model.dot_product_scoring.";
    __half* tm = work_.get<__half>(size_t(n) * kP * 2048);
    float* tt = work_.get<float>(size_t(n) * kP * C);
    __half* tn = work_.get<__half>(size_t(n) * kP * C);
    __half* pooled = work_.get<__half>(size_t(n) * C);
    __half* tp = work_.get<__half>(size_t(n) * C);
    linear(s_, text, n * kP, C, h(S + "text_mlp.layer1.weight"), f(S + "text_mlp.layer1.bias"), 2048, tm, ACT_RELU);
    to_f32(s_, text, tt, int64_t(n) * kP * C);
    linear_res(s_, tm, n * kP, 2048, h(S + "text_mlp.layer2.weight"), f(S + "text_mlp.layer2.bias"), C, tt);
    layernorm(s_, tt, tn, f(S + "text_mlp_out_norm.weight"), f(S + "text_mlp_out_norm.bias"), n * kP, C, 1e-5f);
    masked_mean(s_, tn, tvalid, pooled, n, kP, C);
    linear(s_, pooled, n, C, h(S + "text_proj.weight"), f(S + "text_proj.bias"), C, tp);
    Gemm g{on + C, C, int64_t(T) * C, h(S + "query_proj.weight"), C, 0, rp, C, int64_t(kQ) * C};
    g.bias = f(S + "query_proj.bias");
    gemm(s_, kQ, C, C, n, g);
    Gemm g2{rp, C, int64_t(kQ) * C, tp, C, C, dlogits_, 1, kQ};
    g2.c_f32 = true;
    g2.alpha = 1.f / 16.f;
    gemm(s_, kQ, 1, C, n, g2);
  }
  mlp3(MD + "mask_embedder.layers.0|" + MD + "mask_embedder.layers.1|" + MD + "mask_embedder.layers.2", on + C, C, int64_t(T) * C, kQ, n, C,
       dmembed_, false, C, int64_t(kQ) * C);
  // 인코더 출력(잔차 f32)은 마스크 단계가 쓰도록 남김
  S3_CUDA(cudaMemcpyAsync(denc_, x, size_t(R) * C * 4, cudaMemcpyDeviceToDevice, s_));
  work_.reset(mk);
  return {dlogits_, dpres_, dbox_, dmembed_, dinst_};
}

// 마스크 단계(검출이 있는 프롬프트만): 인코더 출력 + 프롬프트 교차 주의 → 픽셀 디코더 → inst [288*288,256]
void Net::detect_masks(int p, const __half* text, const __half* tbias) {
  const size_t mk = work_.mark();
  const int N = N_, C = 256;
  const float sc = 1.f / std::sqrt(32.f);
  text += size_t(p) * kP * C;
  tbias += size_t(p) * kP;
  float* x = work_.get<float>(size_t(N) * C);
  __half* h16 = work_.get<__half>(size_t(N) * C);
  __half* hp = work_.get<__half>(size_t(N) * C);
  __half* ao = work_.get<__half>(size_t(N) * C);
  __half* kv = work_.get<__half>(size_t(kP) * 2 * C);
  double* gnacc = work_.get<double>(16);
  S3_CUDA(cudaMemcpyAsync(x, denc_ + size_t(p) * N * C, size_t(N) * C * 4, cudaMemcpyDeviceToDevice, s_));
  layernorm(s_, x, h16, f(MD + "prompt_cross_attn_norm.weight"), f(MD + "prompt_cross_attn_norm.bias"), N, C, 1e-5f);
  linear(s_, h16, N, C, h(MD + "prompt_cross_attn.q_proj.weight"), f(MD + "prompt_cross_attn.q_proj.bias"), C, hp);
  linear(s_, text, kP, C, hcat({MD + "prompt_cross_attn.k_proj.weight", MD + "prompt_cross_attn.v_proj.weight"}),
         fcat({MD + "prompt_cross_attn.k_proj.bias", MD + "prompt_cross_attn.v_proj.bias"}), 2 * C, kv);
  AttnP pa = attn_tok(hp, C, 0, kv, 2 * C, 0, kv + C, 2 * C, 0, ao, C, 0, 32, N, kP, sc);
  pa.bias = tbias, pa.bb = 0, pa.bh = 0, pa.bq = 0, pa.bk = 1;
  attention(pa, 1, 8, 32, s_);
  linear_res(s_, ao, N, C, h(MD + "prompt_cross_attn.o_proj.weight"), f(MD + "prompt_cross_attn.o_proj.bias"), C, x);
  __half* enc = h16;
  to_f16(s_, x, enc, int64_t(N) * C);
  __half* p144 = work_.get<__half>(size_t(S1_) * S1_ * C);
  __half* c144 = work_.get<__half>(size_t(S1_) * S1_ * C);
  up2_add(s_, enc, det1, p144, 1, G_, G_, C);
  conv(s_, p144, 1, S1_, S1_, C, hconv(MD + "pixel_decoder.conv_layers.0.weight"), f(MD + "pixel_decoder.conv_layers.0.bias"), C, 3, 1, 1, c144);
  groupnorm_relu(s_, c144, p144, f(MD + "pixel_decoder.norms.0.weight"), f(MD + "pixel_decoder.norms.0.bias"), 1, S1_ * S1_, C, 8, 1e-5f, gnacc);
  __half* p288 = work_.get<__half>(size_t(S0_) * S0_ * C);
  __half* c288 = work_.get<__half>(size_t(S0_) * S0_ * C);
  up2_add(s_, p144, det0, p288, 1, S1_, S1_, C);
  conv(s_, p288, 1, S0_, S0_, C, hconv(MD + "pixel_decoder.conv_layers.1.weight"), f(MD + "pixel_decoder.conv_layers.1.bias"), C, 3, 1, 1, c288);
  groupnorm_relu(s_, c288, p288, f(MD + "pixel_decoder.norms.1.weight"), f(MD + "pixel_decoder.norms.1.bias"), 1, S0_ * S0_, C, 8, 1e-5f, gnacc);
  conv(s_, p288, 1, S0_, S0_, C, hconv(MD + "instance_projection.weight"), f(MD + "instance_projection.bias"), C, 1, 1, 0, dinst_);
  work_.reset(mk);
}

void Net::mask_logits(const __half* rows, int k, const __half* inst_p, float* out) {
  Gemm g{rows, 256, 0, inst_p, 256, 0, out, S0_ * S0_, 0};
  g.c_f32 = true;
  gemm(s_, k, S0_ * S0_, 256, 1, g);
}

// ---------------- 추적기 ----------------
// 값 투영과 출력 투영을 하나로: o_proj(v_proj(m)) = (Wo·Wv) m + (Wo·bv + bo) — 주의 가중합은 64 차원 m 위에서
const __half* Net::fused_vo(const std::string& L, const float** bias) {
  const std::string key = "vo:" + L;
  auto it = cache_.find(key);
  if (it == cache_.end()) {
    auto wv = st_->to_f32(L + "v_proj.weight"), bv = st_->to_f32(L + "v_proj.bias");  // [256,64], [256]
    auto wo = st_->to_f32(L + "o_proj.weight"), bo = st_->to_f32(L + "o_proj.bias");  // [256,256], [256]
    std::vector<float> w(256 * 64), b(256);
    for (int i = 0; i < 256; ++i) {
      double bb = bo[i];
      for (int k = 0; k < 256; ++k) bb += double(wo[i * 256 + k]) * bv[k];
      b[i] = float(bb);
      for (int j = 0; j < 64; ++j) {
        double a = 0;
        for (int k = 0; k < 256; ++k) a += double(wo[i * 256 + k]) * wv[k * 64 + j];
        w[i * 64 + j] = float(a);
      }
    }
    cache_[key] = up16(w);
    cache_[key + "|b"] = up32(b);
  }
  *bias = static_cast<const float*>(cache_[key + "|b"]);
  return static_cast<const __half*>(cache_[key]);
}

void Net::mem_attention(int B, int Nk, int F, const __half* mem, const __half* mpos, __half* out) {
  const size_t mk = work_.mark();
  const int N = kTok, C = 256, R = B * N;
  const std::string A = TM + "memory_attention.";
  float* x = work_.get<float>(size_t(R) * C);
  __half* h16 = work_.get<__half>(size_t(R) * C);
  __half* qkv = work_.get<__half>(size_t(R) * 3 * C);
  __half* ao = work_.get<__half>(size_t(R) * C);
  __half* m16 = work_.get<__half>(size_t(R) * 2048);
  __half* kin = work_.get<__half>(size_t(B) * Nk * 64);
  __half* k16 = work_.get<__half>(size_t(B) * Nk * C);
  add_f16(s_, mem, mpos, kin, int64_t(B) * Nk * 64);
  auto self_attn = [&](const std::string& L, int b) {  // b 배치에 자기 주의(잔차 x 에 더함)
    layernorm(s_, x, h16, f(L + "layer_norm1.weight"), f(L + "layer_norm1.bias"), b * N, C, 1e-5f);
    linear(s_, h16, b * N, C, hcat({L + "self_attn.q_proj.weight", L + "self_attn.k_proj.weight", L + "self_attn.v_proj.weight"}),
           fcat({L + "self_attn.q_proj.bias", L + "self_attn.k_proj.bias", L + "self_attn.v_proj.bias"}), 3 * C, qkv);
    rope(s_, qkv, 3 * C, b * N, 2, 256, qcos_d_, qsin_d_, N);
    AttnP p = attn_tok(qkv, 3 * C, int64_t(N) * 3 * C, qkv + C, 3 * C, int64_t(N) * 3 * C, qkv + 2 * C, 3 * C, int64_t(N) * 3 * C, ao, C,
                       int64_t(N) * C, 256, N, N, 1.f / 16.f);
    attention(p, b, 1, 256, s_);
    linear_res(s_, ao, b * N, C, h(L + "self_attn.o_proj.weight"), f(L + "self_attn.o_proj.bias"), C, x);
  };
  // 0 층 자기 주의는 모든 물체가 같은 입력(현재 프레임) → 한 번만 돌리고 B 번 복제
  to_f32(s_, trk2, x, int64_t(N) * C, pos01_, 0);
  self_attn(A + "layers.0.", 1);
  repeat_rows(s_, x, int64_t(N) * C * 4, x + size_t(N) * C, B - 1);
  for (int l = 0; l < 4; ++l) {
    const std::string L = A + "layers." + std::to_string(l) + ".";
    if (l > 0) self_attn(L, B);
    layernorm(s_, x, h16, f(L + "layer_norm2.weight"), f(L + "layer_norm2.bias"), R, C, 1e-5f);
    linear(s_, h16, R, C, h(L + "cross_attn_image.q_proj.weight"), f(L + "cross_attn_image.q_proj.bias"), C, qkv);
    rope(s_, qkv, C, R, 1, 256, qcos_d_, qsin_d_, N);
    linear(s_, kin, B * Nk, 64, h(L + "cross_attn_image.k_proj.weight"), f(L + "cross_attn_image.k_proj.bias"), C, k16);
    rope_keys(s_, k16, C, B * Nk, 256, qcos_d_, qsin_d_, N, Nk, F * N);
    // 값은 64 차원 메모리 그대로(가중합 뒤에 합친 투영)
    AttnP p = attn_tok(qkv, C, int64_t(N) * C, k16, C, int64_t(Nk) * C, mem, 64, int64_t(Nk) * 64, ao, 64, int64_t(N) * 64, 256, N, Nk, 1.f / 16.f);
    attention(p, B, 1, 256, s_, 64);
    const float* bvo;
    const __half* wvo = fused_vo(L + "cross_attn_image.", &bvo);
    linear_res(s_, ao, R, 64, wvo, bvo, C, x);
    layernorm(s_, x, h16, f(L + "layer_norm3.weight"), f(L + "layer_norm3.bias"), R, C, 1e-5f);
    linear(s_, h16, R, C, h(L + "linear1.weight"), f(L + "linear1.bias"), 2048, m16, ACT_RELU);
    linear_res(s_, m16, R, 2048, h(L + "linear2.weight"), f(L + "linear2.bias"), C, x);
  }
  layernorm(s_, x, out, f(A + "layer_norm.weight"), f(A + "layer_norm.bias"), R, C, 1e-5f);
  work_.reset(mk);
}

// 두 갈래 주의 하나: res(f32) (+)= o_proj(attn(q_proj(q), k_proj(k), v_proj(v)))
void Net::tattn(const std::string& p, const __half* q, int Nq, const __half* k, const __half* v, int Nk, int B, float* res, bool add_res,
                bool shared_q, bool shared_kv) {
  const size_t mk = work_.mark();
  const int Di = int(st_->at(p + ".q_proj.weight").shape[0]), D = Di / 8;
  const int Bq = shared_q ? 1 : B, Bk = shared_kv ? 1 : B;
  __half* q16 = work_.get<__half>(size_t(Bq) * Nq * Di);
  __half* k16 = work_.get<__half>(size_t(Bk) * Nk * Di);
  __half* v16 = work_.get<__half>(size_t(Bk) * Nk * Di);
  __half* ao = work_.get<__half>(size_t(B) * Nq * Di);
  linear(s_, q, Bq * Nq, 256, h(p + ".q_proj.weight"), f(p + ".q_proj.bias"), Di, q16);
  linear(s_, k, Bk * Nk, 256, h(p + ".k_proj.weight"), f(p + ".k_proj.bias"), Di, k16);
  linear(s_, v, Bk * Nk, 256, h(p + ".v_proj.weight"), f(p + ".v_proj.bias"), Di, v16);
  // 같은 입력이면 배치 간격 0(모든 배치가 한 벌을 읽음)
  const int64_t zq = shared_q ? 0 : int64_t(Nq) * Di, zk = shared_kv ? 0 : int64_t(Nk) * Di;
  AttnP a = attn_tok(q16, Di, zq, k16, Di, zk, v16, Di, zk, ao, Di, int64_t(Nq) * Di, D, Nq, Nk, 1.f / std::sqrt(float(D)));
  attention(a, B, 8, D, s_);
  Gemm g{ao, Di, 0, h(p + ".o_proj.weight"), Di, 0, res, 256, 0};
  g.c_f32 = true;
  g.bias = f(p + ".o_proj.bias");
  if (add_res) g.res = res, g.ldr = 256;
  gemm(s_, B * Nq, 256, Di, 1, g);
  work_.reset(mk);
}

// 점 토큰(SAM 2 PromptEncoder._embed_points): (좌표 + 0.5) / 판 크기 → [-1, 1] → 무작위 푸리에 위치(sin · cos) + 양성 점 임베딩,
// 상자가 없으니 빈 점(위치 0 + not_a_point) 하나를 덧붙임. 출력 토큰 6 개(물체 · IoU · 마스크 4) 뒤에
void Net::point_tokens(int B, const float* xy, __half* out) {
  const int C = 256;
  std::vector<uint16_t> t(size_t(B) * 8 * C);
  for (int b = 0; b < B; ++b) {
    uint16_t* d = &t[size_t(b) * 8 * C];
    for (int i = 0; i < 6 * C; ++i) d[i] = f2h(tok_host_[i]);
    const float cx = 2.f * (xy[2 * b] + 0.5f) / float(IMG_) - 1.f, cy = 2.f * (xy[2 * b + 1] + 0.5f) / float(IMG_) - 1.f;
    for (int j = 0; j < 128; ++j) {
      const double v = 2 * kPi * (cx * pt_g_[j] + cy * pt_g_[128 + j]);
      d[6 * C + j] = f2h(float(std::sin(v)) + pt_pos_[j]);
      d[6 * C + 128 + j] = f2h(float(std::cos(v)) + pt_pos_[128 + j]);
    }
    for (int j = 0; j < C; ++j) d[7 * C + j] = f2h(pt_pad_[j]);
  }
  S3_CUDA(cudaMemcpyAsync(out, t.data(), t.size() * 2, cudaMemcpyHostToDevice, s_));
  S3_CUDA(cudaStreamSynchronize(s_));  // t 는 이 함수 안에서만 삶
}

void Net::sam1_embed(__half* out) { add_f16(s_, trk2, no_mem_, out, int64_t(N_) * 256, 256); }

// 하이퍼네트워크: 마스크 토큰 m0..3 → [B][4][32]
void Net::hypernet(const __half* q16, int B, int m0, __half* hyper) {
  for (int i = m0; i < 4; ++i) {
    const std::string H = TM + "mask_decoder.output_hypernetworks_mlps." + std::to_string(i) + ".";
    mlp3(H + "proj_in|" + H + "layers.0|" + H + "proj_out", q16 + (2 + i) * 256, 256, 8 * 256, 1, B, 32, hyper + i * 32, false, 32, 128);
  }
}

DecOut Net::sam_decode(int B, const __half* emb, const __half* dense, const __half* tokens, bool emb_one) {
  S3_CHECK(B >= 1 && B <= o_.max_objs, "sam_decode: B=%d", B);
  const size_t mk = work_.mark();
  const int N = kTok, C = 256, R = B * N;
  const std::string M = TM + "mask_decoder.", X = M + "transformer.";
  float* keys32 = work_.get<float>(size_t(R) * C);
  __half* keys = work_.get<__half>(size_t(R) * C);
  __half* kp = work_.get<__half>(size_t(R) * C);
  float* q32 = work_.get<float>(size_t(B) * 8 * C);
  __half* q16 = work_.get<__half>(size_t(B) * 8 * C);
  __half* qp = work_.get<__half>(size_t(B) * 8 * C);
  __half* m16 = work_.get<__half>(size_t(B) * 8 * 2048);
  // 사진 쪽이 B 개 모두 같으면(dense 없음): 첫 층 토큰→사진 주의의 키 · 값과 사진→토큰 주의의 질의를 한 벌만 투영(결과 같음)
  const bool one = !dense && (!emb || emb_one);
  if (one) {
    to_f32(s_, emb ? emb : trk2, keys32, int64_t(N) * C, no_mask_, C);
    to_f16(s_, keys32, keys, int64_t(N) * C);
    add_f16(s_, keys, img_pe_, kp, int64_t(N) * C);
    if (B > 1) repeat_rows(s_, keys32, int64_t(N) * C * 4, keys32 + size_t(N) * C, B - 1);  // 사진→토큰 주의가 배치마다 더함
  } else {
    if (!emb) {
      repeat_rows(s_, trk2, int64_t(N) * C * 2, keys, B);
      emb = keys;
    }
    to_f32(s_, emb, keys32, int64_t(R) * C, dense ? dense : no_mask_, dense ? 0 : C);
    to_f16(s_, keys32, keys, int64_t(R) * C);
    add_f16(s_, keys, img_pe_, kp, int64_t(R) * C, int64_t(N) * C);
  }
  // 질의 토큰: 점 프롬프트가 있으면 B 개 따로, 없으면 tok_ 를 B 번. 토큰은 질의 위치로도 더함
  const __half* tq = tokens ? tokens : tok_;
  const int64_t tper = tokens ? int64_t(B) * 8 * C : 8 * C;
  if (tokens)
    S3_CUDA(cudaMemcpyAsync(q16, tokens, size_t(B) * 8 * C * 2, cudaMemcpyDeviceToDevice, s_));
  else
    repeat_rows(s_, tok_, 8 * C * 2, q16, B);
  for (int l = 0; l < 2; ++l) {
    const std::string L = X + "layers." + std::to_string(l) + ".";
    if (l == 0) {
      tattn(L + "self_attn", q16, 8, q16, q16, 8, B, q32, false);
    } else {
      add_f16(s_, q16, tq, qp, int64_t(B) * 8 * C, tper);
      to_f32(s_, q16, q32, int64_t(B) * 8 * C);
      tattn(L + "self_attn", qp, 8, qp, q16, 8, B, q32, true);
    }
    layernorm(s_, q32, q16, f(L + "layer_norm1.weight"), f(L + "layer_norm1.bias"), B * 8, C, 1e-5f);
    add_f16(s_, q16, tq, qp, int64_t(B) * 8 * C, tper);
    to_f32(s_, q16, q32, int64_t(B) * 8 * C);
    tattn(L + "cross_attn_token_to_image", qp, 8, kp, keys, N, B, q32, true, false, one && l == 0);
    layernorm(s_, q32, q16, f(L + "layer_norm2.weight"), f(L + "layer_norm2.bias"), B * 8, C, 1e-5f);
    linear(s_, q16, B * 8, C, h(L + "mlp.proj_in.weight"), f(L + "mlp.proj_in.bias"), 2048, m16, ACT_RELU);
    to_f32(s_, q16, q32, int64_t(B) * 8 * C);
    linear_res(s_, m16, B * 8, 2048, h(L + "mlp.proj_out.weight"), f(L + "mlp.proj_out.bias"), C, q32);
    layernorm(s_, q32, q16, f(L + "layer_norm3.weight"), f(L + "layer_norm3.bias"), B * 8, C, 1e-5f);
    add_f16(s_, q16, tq, qp, int64_t(B) * 8 * C, tper);
    tattn(L + "cross_attn_image_to_token", kp, N, qp, q16, 8, B, keys32, true, one && l == 0, false);
    // 층 정규화 · f32 잔차 · 위치 더하기를 한 커널로(따로 돌린 것과 비트까지 같음)
    layernorm_keys(s_, keys32, keys, f(L + "layer_norm4.weight"), f(L + "layer_norm4.bias"), R, C, 1e-5f, img_pe_, N, keys32, kp);
  }
  add_f16(s_, q16, tq, qp, int64_t(B) * 8 * C, tper);
  to_f32(s_, q16, q32, int64_t(B) * 8 * C);
  tattn(X + "final_attn_token_to_image", qp, 8, kp, keys, N, B, q32, true);
  layernorm(s_, q32, q16, f(X + "layer_norm_final_attn.weight"), f(X + "layer_norm_final_attn.bias"), B * 8, C, 1e-5f);
  // 올림 + 마스크
  __half* u1 = work_.get<__half>(size_t(B) * 144 * 144 * 64);
  __half* u1b = work_.get<__half>(size_t(B) * 144 * 144 * 64);
  __half* u2 = work_.get<__half>(size_t(B) * 82944 * 32);
  __half* hyper = work_.get<__half>(size_t(B) * 4 * 32);
  hypernet(q16, B, 0, hyper);
  deconv2(s_, keys, B, 72, 72, C, hdeconv(M + "upscale_conv1.weight"), f(M + "upscale_conv1.bias"), 64, u1, trk_s1, ACT_NONE, true);
  layernorm_gelu(s_, u1, u1b, f(M + "upscale_layer_norm.weight"), f(M + "upscale_layer_norm.bias"), B * 144 * 144, 64, 1e-6f);
  deconv2(s_, u1b, B, 144, 144, 64, hdeconv(M + "upscale_conv2.weight"), f(M + "upscale_conv2.bias"), 32, u2, trk_s0, ACT_GELU, true);
  Gemm g{hyper, 32, 128, u2, 32, int64_t(82944) * 32, dec_masks_, 82944, int64_t(4) * 82944};
  g.c_f32 = true;
  gemm(s_, 4, 82944, 32, B, g);
  mlp3(M + "iou_prediction_head.proj_in|" + M + "iou_prediction_head.layers.0|" + M + "iou_prediction_head.proj_out", q16 + C, C, 8 * C, 1, B, 4,
       dec_iou_, true, 4, 4);
  mlp3(M + "pred_obj_score_head.proj_in|" + M + "pred_obj_score_head.layers.0|" + M + "pred_obj_score_head.proj_out", q16, C, 8 * C, 1, B, 1,
       dec_obj_, true, 1, 1);
  mlp3(TM + "object_pointer_proj.proj_in|" + TM + "object_pointer_proj.layers.0|" + TM + "object_pointer_proj.proj_out", q16 + 2 * C, C, 8 * C, 4,
       B, C, dec_ptr_, true, C, 4 * C);
  work_.reset(mk);
  return {dec_masks_, dec_iou_, dec_obj_, dec_ptr_};
}

void Net::points_image(const __half* emb) {
  const int N = kTok, C = 256, D = 128;
  const std::string X = TM + "mask_decoder.transformer.", T0 = X + "layers.0.cross_attn_token_to_image.", I0 = X + "layers.0.cross_attn_image_to_token.";
  const size_t mk = work_.mark();
  if (!pt_tab_) {
    auto tab = [&](const std::string& p, __half* t) { linear(s_, img_pe_, N, C, h(p + ".weight"), f(p + ".bias"), D, t); };
    tab(X + "layers.1.cross_attn_token_to_image.k_proj", pt_tk1_);
    tab(X + "layers.1.cross_attn_image_to_token.q_proj", pt_tq1_);
    tab(X + "final_attn_token_to_image.k_proj", pt_tkf_);
    pt_tab_ = true;
  }
  __half* x = work_.get<__half>(size_t(N) * C);
  __half* xp = work_.get<__half>(size_t(N) * C);
  to_f32(s_, emb, pt_x0_, int64_t(N) * C, no_mask_, C);
  to_f16(s_, pt_x0_, x, int64_t(N) * C);
  add_f16(s_, x, img_pe_, xp, int64_t(N) * C);
  linear(s_, xp, N, C, h(T0 + "k_proj.weight"), f(T0 + "k_proj.bias"), D, pt_k0_);
  linear(s_, x, N, C, h(T0 + "v_proj.weight"), f(T0 + "v_proj.bias"), D, pt_v0_);
  linear(s_, xp, N, C, h(I0 + "q_proj.weight"), f(I0 + "q_proj.bias"), D, pt_q0_);
  work_.reset(mk);
}

// sam_decode 와 같은 식을 points.cu 의 순서로(사진 토큰의 투영을 쓰지 않음): 결과는 반올림 차이까지 같음
DecOut Net::points_decode(int B, const __half* tq, float iou_logit, int* sel) {
  S3_CHECK(B >= 1 && B <= o_.max_objs, "points_decode: B=%d", B);
  const size_t mk = work_.mark();
  const int N = kTok, C = 256, D = 128, Q = B * 8;
  const std::string M = TM + "mask_decoder.", X = M + "transformer.";
  __half* x = work_.get<__half>(size_t(B) * N * C);    // 사진 토큰
  __half* P = work_.get<__half>(size_t(B) * N * 64);   // 사진 → 토큰 확률
  __half* VO = work_.get<__half>(size_t(B) * C * 64);
  __half* QL = work_.get<__half>(size_t(B) * 64 * (C + D));
  float* look = work_.get<float>(size_t(B) * kLookTmp);
  float* q32 = work_.get<float>(size_t(Q) * C);
  __half* q16 = work_.get<__half>(size_t(Q) * C);
  __half* qp = work_.get<__half>(size_t(Q) * C);
  __half* m16 = work_.get<__half>(size_t(Q) * 2048);
  __half* pa = work_.get<__half>(size_t(Q) * D);
  __half* pb = work_.get<__half>(size_t(Q) * D);
  auto proj = [&](const std::string& p, const __half* in, __half* out) { linear(s_, in, Q, C, h(p + ".weight"), f(p + ".bias"), D, out); };
  auto norm = [&](const std::string& p) { layernorm(s_, q32, q16, f(p + ".weight"), f(p + ".bias"), Q, C, 1e-5f); };
  auto look1 = [&](const std::string& p, const __half* T) {  // 토큰 → 사진(x), 잔차 q32 에 더함
    proj(p + ".q_proj", qp, pa);
    pt_lift(s_, pa, h(p + ".k_proj.weight"), B, QL);
    pt_look(s_, x, T, QL, h(p + ".v_proj.weight"), f(p + ".v_proj.bias"), B, look, pb);
    linear_res(s_, pb, Q, D, h(p + ".o_proj.weight"), f(p + ".o_proj.bias"), C, q32);
  };
  S3_CUDA(cudaMemcpyAsync(q16, tq, size_t(Q) * C * 2, cudaMemcpyDeviceToDevice, s_));
  for (int l = 0; l < 2; ++l) {
    const std::string L = X + "layers." + std::to_string(l) + ".", T2I = L + "cross_attn_token_to_image", I2T = L + "cross_attn_image_to_token";
    if (l == 0) {
      tattn(L + "self_attn", q16, 8, q16, q16, 8, B, q32, false);
    } else {
      add_f16(s_, q16, tq, qp, int64_t(Q) * C);
      to_f32(s_, q16, q32, int64_t(Q) * C);
      tattn(L + "self_attn", qp, 8, qp, q16, 8, B, q32, true);
    }
    norm(L + "layer_norm1");
    add_f16(s_, q16, tq, qp, int64_t(Q) * C);
    to_f32(s_, q16, q32, int64_t(Q) * C);
    if (l == 0) {
      // 키 · 값이 모든 점에 같음: 점 B 개의 토큰을 질의 8·B 개로 이어 한 번에
      proj(T2I + ".q_proj", qp, pa);
      attention(attn_tok(pa, D, 0, pt_k0_, D, 0, pt_v0_, D, 0, pb, D, 0, 16, Q, N, 0.25f), 1, 8, 16, s_);
      linear_res(s_, pb, Q, D, h(T2I + ".o_proj.weight"), f(T2I + ".o_proj.bias"), C, q32);
    } else {
      look1(T2I, pt_tk1_);
    }
    norm(L + "layer_norm2");
    linear(s_, q16, Q, C, h(L + "mlp.proj_in.weight"), f(L + "mlp.proj_in.bias"), 2048, m16, ACT_RELU);
    to_f32(s_, q16, q32, int64_t(Q) * C);
    linear_res(s_, m16, Q, 2048, h(L + "mlp.proj_out.weight"), f(L + "mlp.proj_out.bias"), C, q32);
    norm(L + "layer_norm3");
    add_f16(s_, q16, tq, qp, int64_t(Q) * C);
    proj(I2T + ".k_proj", qp, pa);
    proj(I2T + ".v_proj", q16, pb);
    pt_lift_v(s_, pb, h(I2T + ".o_proj.weight"), B, VO);
    const float *bo = f(I2T + ".o_proj.bias"), *lg = f(L + "layer_norm4.weight"), *lb = f(L + "layer_norm4.bias");
    if (l == 0) {
      pt_lift(s_, pa, nullptr, B, QL);
      pt_prob_shared(s_, pt_q0_, QL, B, P);
      pt_prob_out(s_, P, VO, bo, pt_x0_, true, lg, lb, 1e-5f, B, x);
    } else {
      pt_lift(s_, pa, h(I2T + ".q_proj.weight"), B, QL);
      pt_prob(s_, x, pt_tq1_, QL, B, P);
      pt_prob_out(s_, P, VO, bo, static_cast<const __half*>(x), false, lg, lb, 1e-5f, B, x);
    }
  }
  add_f16(s_, q16, tq, qp, int64_t(Q) * C);
  to_f32(s_, q16, q32, int64_t(Q) * C);
  look1(X + "final_attn_token_to_image", pt_tkf_);
  norm(X + "layer_norm_final_attn");
  // 예측 IoU 는 토큰만으로 나옴: 문턱을 넘는 점만 올림 · 마스크를 만듦
  mlp3(M + "iou_prediction_head.proj_in|" + M + "iou_prediction_head.layers.0|" + M + "iou_prediction_head.proj_out", q16 + C, C, 8 * C, 1, B, 4,
       dec_iou_, true, 4, 4);
  pt_gate(s_, dec_iou_, iou_logit, B, sel);
  __half* hyper = work_.get<__half>(size_t(B) * 4 * 32);
  hypernet(q16, B, 1, hyper);
  __half* u1 = work_.get<__half>(size_t(B) * 144 * 144 * 64);
  pt_up1(s_, x, sel, B, hdeconv(M + "upscale_conv1.weight"), f(M + "upscale_conv1.bias"), trk_s1, f(M + "upscale_layer_norm.weight"),
         f(M + "upscale_layer_norm.bias"), 1e-6f, u1);
  pt_up2_mask(s_, u1, sel, B, hdeconv(M + "upscale_conv2.weight"), f(M + "upscale_conv2.bias"), trk_s0, hyper, dec_masks_);
  work_.reset(mk);
  return {dec_masks_, dec_iou_, nullptr, nullptr};
}

void Net::mask_prompt(int B, const float* m1008, __half* dense) {
  const size_t mk = work_.mark();
  const std::string E = TM + "prompt_encoder.mask_embed.";
  __half* md = work_.get<__half>(size_t(B) * 252 * 252);
  float* md32 = work_.get<float>(size_t(B) * 252 * 252);
  float* m288 = work_.get<float>(size_t(B) * 82944);
  __half* c1 = work_.get<__half>(size_t(B) * 144 * 144 * 4);
  __half* c1b = work_.get<__half>(size_t(B) * 144 * 144 * 4);
  __half* c2 = work_.get<__half>(size_t(B) * 5184 * 16);
  __half* c2b = work_.get<__half>(size_t(B) * 5184 * 16);
  conv1_f32in(s_, m1008, B, 1008, 1008, fconv(TM + "mask_downsample.weight"), f(TM + "mask_downsample.bias"), 1, 4, 4, 0, md, 252, 252);
  to_f32(s_, md, md32, int64_t(B) * 252 * 252);
  resize_bilinear(s_, md32, B, 252, 252, m288, 288, 288);
  conv1_f32in(s_, m288, B, 288, 288, fconv(E + "conv1.weight"), f(E + "conv1.bias"), 4, 2, 2, 0, c1, 144, 144);
  layernorm(s_, c1, c1b, f(E + "layer_norm1.weight"), f(E + "layer_norm1.bias"), B * 144 * 144, 4, 1e-6f);
  gelu_inplace(s_, c1b, int64_t(B) * 144 * 144 * 4);
  conv_small(s_, c1b, B, 144, 144, 4, fconv(E + "conv2.weight"), f(E + "conv2.bias"), 16, 2, 2, 0, c2, 72, 72);
  layernorm(s_, c2, c2b, f(E + "layer_norm2.weight"), f(E + "layer_norm2.bias"), B * 5184, 16, 1e-6f);
  gelu_inplace(s_, c2b, int64_t(B) * 5184 * 16);
  conv(s_, c2b, B, 72, 72, 16, hconv(E + "conv3.weight"), f(E + "conv3.bias"), 256, 1, 1, 0, dense);
  work_.reset(mk);
}

void Net::mem_encode(int B, const float* m1152, const int* noobj, __half* mem) {
  const size_t mk = work_.mark();
  const std::string E = TM + "memory_encoder.", D = E + "mask_downsampler.layers.";
  const int C = 256;
  __half* a = work_.get<__half>(size_t(B) * 576 * 576 * 4);
  __half* ab = work_.get<__half>(size_t(B) * 576 * 576 * 4);
  conv1_f32in(s_, m1152, B, 1152, 1152, fconv(D + "0.conv.weight"), f(D + "0.conv.bias"), 4, 3, 2, 1, a, 576, 576);
  layernorm(s_, a, ab, f(D + "0.layer_norm.weight"), f(D + "0.layer_norm.bias"), B * 576 * 576, 4, 1e-6f);
  gelu_inplace(s_, ab, int64_t(B) * 576 * 576 * 4);
  __half* c = work_.get<__half>(size_t(B) * 82944 * 16);
  __half* cb = work_.get<__half>(size_t(B) * 82944 * 16);
  conv_small(s_, ab, B, 576, 576, 4, fconv(D + "1.conv.weight"), f(D + "1.conv.bias"), 16, 3, 2, 1, c, 288, 288);
  layernorm(s_, c, cb, f(D + "1.layer_norm.weight"), f(D + "1.layer_norm.bias"), B * 82944, 16, 1e-6f);
  gelu_inplace(s_, cb, int64_t(B) * 82944 * 16);
  __half* d = work_.get<__half>(size_t(B) * 144 * 144 * 64);
  __half* db = work_.get<__half>(size_t(B) * 144 * 144 * 64);
  conv(s_, cb, B, 288, 288, 16, hconv(D + "2.conv.weight"), f(D + "2.conv.bias"), 64, 3, 2, 1, d);
  layernorm(s_, d, db, f(D + "2.layer_norm.weight"), f(D + "2.layer_norm.bias"), B * 144 * 144, 64, 1e-6f);
  gelu_inplace(s_, db, int64_t(B) * 144 * 144 * 64);
  __half* e = work_.get<__half>(size_t(B) * kTok * C);
  __half* eb = work_.get<__half>(size_t(B) * kTok * C);
  conv(s_, db, B, 144, 144, 64, hconv(D + "3.conv.weight"), f(D + "3.conv.bias"), C, 3, 2, 1, e);
  layernorm(s_, e, eb, f(D + "3.layer_norm.weight"), f(D + "3.layer_norm.bias"), B * kTok, C, 1e-6f);
  gelu_inplace(s_, eb, int64_t(B) * kTok * C);
  conv(s_, eb, B, 72, 72, C, hconv(E + "mask_downsampler.final_conv.weight"), f(E + "mask_downsampler.final_conv.bias"), C, 1, 1, 0, e);
  __half* fp = work_.get<__half>(size_t(kTok) * C);
  conv(s_, trk2, 1, 72, 72, C, hconv(E + "feature_projection.weight"), f(E + "feature_projection.bias"), C, 1, 1, 0, fp);
  __half* x = work_.get<__half>(size_t(B) * kTok * C);
  add_f16(s_, e, fp, x, int64_t(B) * kTok * C, int64_t(kTok) * C);
  __half* m16 = work_.get<__half>(size_t(B) * kTok * 1024);
  for (int l = 0; l < 2; ++l) {
    const std::string F = E + "memory_fuser.layers." + std::to_string(l) + ".";
    dwconv7(s_, x, fconv(F + "depthwise_conv.weight"), f(F + "depthwise_conv.bias"), e, B, 72, 72, C);
    layernorm(s_, e, eb, f(F + "layer_norm.weight"), f(F + "layer_norm.bias"), B * kTok, C, 1e-6f);
    linear(s_, eb, B * kTok, C, h(F + "pointwise_conv1.weight"), f(F + "pointwise_conv1.bias"), 1024, m16, ACT_GELU);
    linear(s_, m16, B * kTok, 1024, h(F + "pointwise_conv2.weight"), f(F + "pointwise_conv2.bias"), C, e);
    axpy_cols(s_, x, e, f(F + "scale"), C, int64_t(B) * kTok * C);
  }
  conv(s_, x, B, 72, 72, C, hconv(E + "projection.weight"), f(E + "projection.bias"), 64, 1, 1, 0, mem);
  add_rows_flagged(s_, mem, occ_, noobj, B, kTok, 64);
  work_.reset(mk);
}

}  // namespace sam3
