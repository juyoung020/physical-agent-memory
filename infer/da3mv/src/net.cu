#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>

#include "net.h"

namespace d3 {

namespace {
std::string read_file(const std::string& p) {
  std::ifstream f(p);
  D3_CHECK(f, "open %s", p.c_str());
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}
}  // namespace

Net::~Net() { release(); }
void Net::release() { mem_.free_all(); }

half* Net::upW(const std::vector<float>& v) {
  std::vector<half> h(v.size());
  for (size_t i = 0; i < v.size(); ++i) h[i] = __float2half_rn(v[i]);
  half* d = mem_.get<half>(v.size());
  D3_CUDA(cudaMemcpy(d, h.data(), h.size() * sizeof(half), cudaMemcpyHostToDevice));
  return d;
}
float* Net::upF(const std::vector<float>& v) {
  float* d = mem_.get<float>(v.size());
  D3_CUDA(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
  return d;
}
float* Net::upF(const std::string& k) { return upF(w_->f32(k)); }
half* Net::upConv(const std::string& k) {  // KCRS -> KRSC
  const auto& e = w_->at(k);
  const auto v = w_->f32(k);
  const int64_t K = e.shape[0], C = e.shape[1], R = e.shape[2], S = e.shape[3];
  std::vector<float> r(v.size());
  for (int64_t o = 0; o < K; ++o)
    for (int64_t c = 0; c < C; ++c)
      for (int64_t y = 0; y < R; ++y)
        for (int64_t x = 0; x < S; ++x) r[((o * R + y) * S + x) * C + c] = v[((o * C + c) * R + y) * S + x];
  return upW(r);
}

Net::Blk Net::load_block(const std::string& p, int C, bool qknorm, bool swiglu, int hid) {
  Blk b;
  b.n1g = upF(p + "norm1.weight"), b.n1b = upF(p + "norm1.bias");
  b.n2g = upF(p + "norm2.weight"), b.n2b = upF(p + "norm2.bias");
  b.qkv = upW(p + "attn.qkv.weight"), b.qkvb = upF(p + "attn.qkv.bias");
  b.proj = upW(p + "attn.proj.weight"), b.projb = upF(p + "attn.proj.bias");
  if (qknorm) {
    b.qng = upF(p + "attn.q_norm.weight"), b.qnb = upF(p + "attn.q_norm.bias");
    b.kng = upF(p + "attn.k_norm.weight"), b.knb = upF(p + "attn.k_norm.bias");
  }
  b.swiglu = swiglu;
  b.hid = hid;
  if (swiglu) {
    b.fc1 = upW(p + "mlp.w12.weight"), b.fc1b = upF(p + "mlp.w12.bias");
    b.fc2 = upW(p + "mlp.w3.weight"), b.fc2b = upF(p + "mlp.w3.bias");
  } else {
    b.fc1 = upW(p + "mlp.fc1.weight"), b.fc1b = upF(p + "mlp.fc1.bias");
    b.fc2 = upW(p + "mlp.fc2.weight"), b.fc2b = upF(p + "mlp.fc2.bias");
  }
  b.ls1 = upF(p + "ls1.gamma"), b.ls2 = upF(p + "ls2.gamma");
  (void)C;
  return b;
}

// PyTorch F.interpolate(bicubic, align_corners=False, scale_factor=((ph+0.1)/M, (pw+0.1)/M)) of the M×M grid.
std::vector<float> Net::interp_pos(const std::vector<float>& src, int ph, int pw) const {
  const int C = cfg_.C;
  const int M = int(std::lround(std::sqrt(double(src.size() / C - 1))));
  std::vector<float> out(size_t(ph * pw + 1) * C);
  std::memcpy(out.data(), src.data(), C * 4);
  const double sy = (ph + 0.1) / M, sx = (pw + 0.1) / M;
  auto cubic = [](double t, double w[4]) {
    const double a = -0.75;
    auto c1 = [&](double x) { return ((a + 2) * x - (a + 3)) * x * x + 1; };
    auto c2 = [&](double x) { return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a; };
    w[0] = c2(t + 1), w[1] = c1(t), w[2] = c1(1 - t), w[3] = c2(2 - t);
  };
  for (int oy = 0; oy < ph; ++oy)
    for (int ox = 0; ox < pw; ++ox) {
      const double fy = (oy + 0.5) / sy - 0.5, fx = (ox + 0.5) / sx - 0.5;
      const int iy = int(std::floor(fy)), ix = int(std::floor(fx));
      double wy[4], wx[4];
      cubic(fy - iy, wy), cubic(fx - ix, wx);
      float* o = &out[size_t(1 + oy * pw + ox) * C];
      for (int c = 0; c < C; ++c) {
        double acc = 0;
        for (int a = 0; a < 4; ++a) {
          const int yy = std::min(std::max(iy - 1 + a, 0), M - 1);
          double row = 0;
          for (int b = 0; b < 4; ++b) {
            const int xx = std::min(std::max(ix - 1 + b, 0), M - 1);
            row += wx[b] * src[size_t(1 + yy * M + xx) * C + c];
          }
          acc += wy[a] * row;
        }
        o[c] = float(acc);
      }
    }
  return out;
}

void Net::init(const std::string& dir, int H, int W, int max_views, cudaStream_t st, const Allocator& al) {
  mem_.al = al;
  mem_.st = st;
  D3_CHECK(H % 14 == 0 && W % 14 == 0, "size %dx%d not multiple of 14", H, W);
  st_ = st;
  H_ = H, W_ = W, ph_ = H / 14, pw_ = W / 14, np_ = ph_ * pw_, T_ = np_ + 1, maxB_ = max_views;
  const std::string cj = read_file(dir + "/config.json");
  if (cj.find("\"vitg\"") != std::string::npos) {
    cfg_.name = "vitg", cfg_.C = 1536, cfg_.heads = 24, cfg_.depth = 40, cfg_.swiglu = true, cfg_.hid = 4096;
    cfg_.alt_start = cfg_.qknorm_start = cfg_.rope_start = 13;
    const int ol[4] = {19, 27, 33, 39};
    std::copy(ol, ol + 4, cfg_.out_layers);
  } else {
    D3_CHECK(cj.find("\"vitl\"") != std::string::npos, "%s: only vitl / vitg any-view models", dir.c_str());
    cfg_.name = "vitl";
  }
  D3_CHECK(cfg_.alt_start > 0 && cfg_.out_layers[0] > cfg_.alt_start, "out layers must follow alt_start");
  D3_CHECK(cj.find("\"cam_enc\"") != std::string::npos, "%s: model has no camera encoder", dir.c_str());
  st_w_ = std::make_unique<SafeTensors>(dir + "/model.safetensors");
  w_ = st_w_.get();
  const int C = cfg_.C;
  const std::string bb = "model.backbone.pretrained.";
  {
    const auto& e = w_->at(bb + "patch_embed.proj.weight");
    const auto w = w_->f32(bb + "patch_embed.proj.weight");
    D3_CHECK(e.shape[0] == C, "patch embed dim");
    std::vector<float> r(size_t(C) * kPK, 0.f);  // [C][592]: (ky·14 + kx)·3 + c, 뒤 4 칸 0
    for (int o = 0; o < C; ++o)
      for (int c = 0; c < 3; ++c)
        for (int y = 0; y < 14; ++y)
          for (int x = 0; x < 14; ++x) r[size_t(o) * kPK + (y * 14 + x) * 3 + c] = w[((size_t(o) * 3 + c) * 14 + y) * 14 + x];
    pe_w_ = upW(r);
  }
  pe_b_ = upF(bb + "patch_embed.proj.bias");
  cls_ = upF(bb + "cls_token");
  cam_token_ = upF(bb + "camera_token");
  pos_ = upF(interp_pos(w_->f32(bb + "pos_embed"), ph_, pw_));
  norm_g_ = upF(bb + "norm.weight"), norm_b_ = upF(bb + "norm.bias");
  ones_ = upF(std::vector<float>(std::max(C, 2 * C), 1.f));
  for (int i = 0; i < cfg_.depth; ++i)
    blk_.push_back(load_block(bb + "blocks." + std::to_string(i) + ".", C, i >= cfg_.qknorm_start, cfg_.swiglu, cfg_.hid));
  // 카메라 부호기 · 복호기
  const std::string ce = "model.cam_enc.";
  {  // [C/2][9] -> [C/2][16]
    const auto w = w_->f32(ce + "pose_branch.fc1.weight");
    std::vector<float> r(size_t(C / 2) * 16, 0.f);
    for (int o = 0; o < C / 2; ++o)
      for (int i = 0; i < 9; ++i) r[size_t(o) * 16 + i] = w[size_t(o) * 9 + i];
    ce_fc1_ = upW(r);
  }
  ce_fc1b_ = upF(ce + "pose_branch.fc1.bias");
  ce_fc2_ = upW(ce + "pose_branch.fc2.weight"), ce_fc2b_ = upF(ce + "pose_branch.fc2.bias");
  ce_tng_ = upF(ce + "token_norm.weight"), ce_tnb_ = upF(ce + "token_norm.bias");
  ce_trg_ = upF(ce + "trunk_norm.weight"), ce_trb_ = upF(ce + "trunk_norm.bias");
  for (int i = 0; i < 4; ++i) ce_blk_.push_back(load_block(ce + "trunk." + std::to_string(i) + ".", C, false, false, 4 * C));
  const std::string cd = "model.cam_dec.";
  cd_w0_ = upW(cd + "backbone.0.weight"), cd_b0_ = upF(cd + "backbone.0.bias");
  cd_w2_ = upW(cd + "backbone.2.weight"), cd_b2_ = upF(cd + "backbone.2.bias");
  cd_t_ = upW(cd + "fc_t.weight"), cd_tb_ = w_->f32(cd + "fc_t.bias");
  cd_q_ = upW(cd + "fc_qvec.weight"), cd_qb_ = w_->f32(cd + "fc_qvec.bias");
  cd_f_ = upW(cd + "fc_fov.0.weight"), cd_fb_ = w_->f32(cd + "fc_fov.0.bias");
  // 머리(DualDPT 깊이 가지)
  const std::string hd = "model.head.";
  hn_g_ = upF(hd + "norm.weight"), hn_b_ = upF(hd + "norm.bias");
  const int oc[4] = {256, 512, 1024, 1024};
  for (int s = 0; s < 4; ++s) {
    proj_w_[s] = upW(hd + "projects." + std::to_string(s) + ".weight");
    proj_b_[s] = upF(hd + "projects." + std::to_string(s) + ".bias");
  }
  for (int s = 0; s < 2; ++s) {  // ConvTranspose (C, C, k, k) -> rows [(ky*k+kx)*C + co][ci]
    const int Cs = oc[s], k = s == 0 ? 4 : 2;
    const auto w = w_->f32(hd + "resize_layers." + std::to_string(s) + ".weight");
    std::vector<float> r(w.size());
    for (int ci = 0; ci < Cs; ++ci)
      for (int co = 0; co < Cs; ++co)
        for (int y = 0; y < k; ++y)
          for (int x = 0; x < k; ++x) r[(size_t(y * k + x) * Cs + co) * Cs + ci] = w[((size_t(ci) * Cs + co) * k + y) * k + x];
    rs_w_[s] = upW(r);
    rs_b_[s] = upF(hd + "resize_layers." + std::to_string(s) + ".bias");
  }
  rs3_w_ = upConv(hd + "resize_layers.3.weight"), rs3_b_ = upF(hd + "resize_layers.3.bias");
  for (int s = 0; s < 4; ++s) rn_w_[s] = upConv(hd + "scratch.layer" + std::to_string(s + 1) + "_rn.weight");
  for (int r = 0; r < 4; ++r) {
    const std::string p = hd + "scratch.refinenet" + std::to_string(r + 1) + ".";
    Fus& f = fus_[r];
    for (int u = 0; u < 2; ++u) {
      const std::string q = p + "resConfUnit" + std::to_string(u + 1) + ".";
      if (!w_->has(q + "conv1.weight")) continue;
      f.rcu[u].c1 = upConv(q + "conv1.weight"), f.rcu[u].b1 = upF(q + "conv1.bias");
      f.rcu[u].c2 = upConv(q + "conv2.weight"), f.rcu[u].b2 = upF(q + "conv2.bias");
    }
    f.out = upW(p + "out_conv.weight"), f.outb = upF(p + "out_conv.bias");
  }
  oc1_w_ = upConv(hd + "scratch.output_conv1.weight"), oc1_b_ = upF(hd + "scratch.output_conv1.bias");
  oc2_w_ = upConv(hd + "scratch.output_conv2.0.weight"), oc2_b_ = upF(hd + "scratch.output_conv2.0.bias");
  oc3_w_ = upW(hd + "scratch.output_conv2.2.weight");
  {
    const auto b = w_->f32(hd + "scratch.output_conv2.2.bias");
    oc3_b_[0] = b[0], oc3_b_[1] = b[1];
  }
  st_w_.reset();
  w_ = nullptr;

  wbytes_ = mem_.bytes;
  // ---- 작업 버퍼
  const int64_t R = int64_t(maxB_) * T_;
  const int mlpw = cfg_.swiglu ? 2 * cfg_.hid : cfg_.hid;
  img_ = mem_.get<half>(int64_t(maxB_) * H * W * 3);
  pose_in_ = mem_.get<float>(maxB_ * 9);
  pose_out_ = mem_.get<float>(maxB_ * 9);
  depth_ = mem_.get<float>(int64_t(maxB_) * H * W);
  conf_ = mem_.get<float>(int64_t(maxB_) * H * W);
  patches_ = mem_.get<half>(int64_t(maxB_) * np_ * kPK);
  x_ = mem_.get<float>(R * C);
  tmpf_ = mem_.get<float>(R * C);
  lbuf_ = mem_.get<float>(R * C);
  xn_ = mem_.get<float>(R * C);
  h_ = mem_.get<half>(R * C);
  qkv_ = mem_.get<half>(R * 3 * C);
  q_ = mem_.get<half>(R * C), k_ = mem_.get<half>(R * C), v_ = mem_.get<half>(R * C);
  mlp_ = mem_.get<half>(R * mlpw);
  mlp2_ = cfg_.swiglu ? mem_.get<half>(R * cfg_.hid) : nullptr;
  for (int s = 0; s < 4; ++s) F_[s] = mem_.get<half>(R * 2 * C);
  cam_tok_ = mem_.get<float>(maxB_ * C);
  ce_x_ = mem_.get<float>(maxB_ * C);
  ce_tmp_ = mem_.get<float>(maxB_ * C);
  ce_h_ = mem_.get<half>(maxB_ * 16);
  D3_CUDA(cudaMemset(ce_h_, 0, maxB_ * 16 * sizeof(half)));
  cd_in_ = mem_.get<half>(maxB_ * 2 * C);
  cd_h_ = mem_.get<half>(maxB_ * 2 * C);
  // 머리(한 장씩)
  const int64_t px = int64_t(H) * W, l1 = int64_t(np_) * 16 * 256;
  l_[0] = mem_.get<half>(l1), l_[1] = mem_.get<half>(int64_t(np_) * 4 * 512), l_[2] = mem_.get<half>(int64_t(np_) * 1024);
  l_[3] = mem_.get<half>(int64_t(np_) * 1024);
  for (int i = 0; i < 4; ++i) rn_[i] = mem_.get<half>(l1);
  const int64_t big = std::max<int64_t>(px * 128, int64_t(np_) * 64 * 256);
  t0_ = mem_.get<half>(std::max<int64_t>(big, int64_t(np_) * 1024));
  t1_ = mem_.get<half>(std::max<int64_t>(l1, px * 2));
  fa_ = mem_.get<half>(big), fb_ = mem_.get<half>(big), fc_ = mem_.get<half>(big), fo_ = mem_.get<half>(big);
  r0_ = mem_.get<half>(big), r1_ = mem_.get<half>(big);
  // UV 위치 인코딩 표(0.1 배 포함)
  const float asp = float(W) / float(H);
  const int pc[3] = {256, 512, 1024};
  for (int i = 0; i < 3; ++i) {
    pe_t_[i] = mem_.get<half>(int64_t(np_) * pc[i]);
    D3_CUDA(cudaMemset(pe_t_[i], 0, size_t(np_) * pc[i] * sizeof(half)));
    add_uv_pe(pe_t_[i], 1, ph_, pw_, pc[i], asp, st_);
  }
  pe_f_ = mem_.get<half>(px * 128);
  D3_CUDA(cudaMemset(pe_f_, 0, size_t(px) * 128 * sizeof(half)));
  add_uv_pe(pe_f_, 1, H, W, 128, asp, st_);
  D3_CUDA(cudaDeviceSynchronize());
}

namespace {
Epi eh(half* y, int ldy, const float* bias = nullptr, Act act = kNone, const half* add = nullptr) {
  Epi e;
  e.yh = y, e.ldy = ldy, e.bias = bias, e.act = act, e.add = add;
  return e;
}
Epi ef(float* y, int ldy, const float* bias = nullptr) {
  Epi e;
  e.yf = y, e.ldy = ldy, e.bias = bias;
  return e;
}
Epi eres(float* y, int ldy, const float* bias, const float* gamma) {
  Epi e;
  e.yf = y, e.ldy = ldy, e.bias = bias, e.gamma = gamma;
  return e;
}
}  // namespace

void Net::block(float* x, int B, int T, int C, int heads, const Blk& b, Mode mode, bool rope, float eps, int pw) {
  const int64_t rows = int64_t(B) * T;
  layer_norm<half>(x, C, C, nullptr, 0, 0, h_, C, rows, b.n1g, b.n1b, eps, st_);
  gemm(h_, C, b.qkv, C, rows, 3 * C, C, eh(qkv_, 3 * C, b.qkvb), st_);
  if (mode == kSmall) {
    small_attn(qkv_, h_, int(rows), heads, C / heads, st_);
  } else {
    const bool g = mode == kGlobal;
    qkv_prep(qkv_, nullptr, b.qng, b.qnb, b.kng, b.knb, rope, g, B, T, pw, heads, q_, k_, v_, st_);
    flash_attn(q_, k_, v_, h_, g ? 1 : B, heads, g ? int(rows) : T, C, 0.125f, st_);
  }
  gemm(h_, C, b.proj, C, rows, C, C, eres(x, C, b.projb, b.ls1), st_);
  layer_norm<half>(x, C, C, nullptr, 0, 0, h_, C, rows, b.n2g, b.n2b, eps, st_);
  if (b.swiglu) {
    gemm(h_, C, b.fc1, C, rows, 2 * b.hid, C, eh(mlp_, 2 * b.hid, b.fc1b), st_);
    swiglu(mlp_, nullptr, mlp2_, rows, b.hid, st_);
    gemm(mlp2_, b.hid, b.fc2, b.hid, rows, C, b.hid, eres(x, C, b.fc2b, b.ls2), st_);
  } else {
    gemm(h_, C, b.fc1, C, rows, b.hid, C, eh(mlp_, b.hid, b.fc1b, kGelu), st_);
    gemm(mlp_, b.hid, b.fc2, b.hid, rows, C, b.hid, eres(x, C, b.fc2b, b.ls2), st_);
  }
}

void Net::cam_enc(int B) {
  const int C = cfg_.C;
  f2h(pose_in_, 9, ce_h_, 16, B, 9, st_);  // 뒤 7 칸은 0(init 에서)
  gemm(ce_h_, 16, ce_fc1_, 16, B, C / 2, 16, eh(h_, C / 2, ce_fc1b_, kGelu), st_);
  gemm(h_, C / 2, ce_fc2_, C / 2, B, C, C / 2, ef(ce_tmp_, C, ce_fc2b_), st_);
  layer_norm<float>(ce_tmp_, C, C, nullptr, 0, 0, ce_x_, C, B, ce_tng_, ce_tnb_, 1e-5f, st_);
  for (const Blk& b : ce_blk_) block(ce_x_, 1, B, C, cfg_.cam_heads, b, kSmall, false, 1e-5f, 0);
  layer_norm<float>(ce_x_, C, C, nullptr, 0, 0, cam_tok_, C, B, ce_trg_, ce_trb_, 1e-5f, st_);
}

// ResidualConvUnit: out = conv2(relu(conv1(relu(x)) + b1)) + b2 + x
void Net::rcu(int hh, int ww, const Rcu& u, const half* x, half* out) {
  const int64_t rows = int64_t(hh) * ww;
  const Conv3 g{1, hh, ww, 256, 256, 1};
  bias_act(x, r0_, rows, 256, nullptr, kRelu, st_);
  conv3x3(g, r0_, u.c1, eh(r1_, 256, u.b1, kRelu), st_);
  conv3x3(g, r1_, u.c2, eh(r0_, 256, u.b2), st_);
  add2(r0_, x, out, rows * 256, st_);
}

void Net::head(int v) {
  const int C2 = 2 * cfg_.C, ph = ph_, pw = pw_, np = np_, H = H_, W = W_;
  const int H1 = ph * 4, W1 = pw * 4, H2 = ph * 2, W2 = pw * 2, H4 = (ph + 1) / 2, W4 = (pw + 1) / 2;
  auto feat = [&](int s) { return F_[s] + (int64_t(v) * T_ + 1) * C2; };
  // stage 0: project 256 -> pe -> convT x4
  gemm(feat(0), C2, proj_w_[0], C2, np, 256, C2, eh(t0_, 256, proj_b_[0], kNone, pe_t_[0]), st_);
  gemm(t0_, 256, rs_w_[0], 256, np, 16 * 256, 256, eh(t1_, 16 * 256), st_);
  pixel_shuffle_bias(t1_, rs_b_[0], l_[0], 1, ph, pw, 4, 256, st_);
  // stage 1: project 512 -> pe -> convT x2
  gemm(feat(1), C2, proj_w_[1], C2, np, 512, C2, eh(t0_, 512, proj_b_[1], kNone, pe_t_[1]), st_);
  gemm(t0_, 512, rs_w_[1], 512, np, 4 * 512, 512, eh(t1_, 4 * 512), st_);
  pixel_shuffle_bias(t1_, rs_b_[1], l_[1], 1, ph, pw, 2, 512, st_);
  // stage 2: project 1024 -> pe
  gemm(feat(2), C2, proj_w_[2], C2, np, 1024, C2, eh(l_[2], 1024, proj_b_[2], kNone, pe_t_[2]), st_);
  // stage 3: project 1024 -> pe -> conv3x3 s2
  gemm(feat(3), C2, proj_w_[3], C2, np, 1024, C2, eh(t0_, 1024, proj_b_[3], kNone, pe_t_[2]), st_);
  conv3x3(Conv3{1, ph, pw, 1024, 1024, 2}, t0_, rs3_w_, eh(l_[3], 1024, rs3_b_), st_);
  const int Hs[4] = {H1, H2, ph, H4}, Ws[4] = {W1, W2, pw, W4}, Cs[4] = {256, 512, 1024, 1024};
  for (int s = 0; s < 4; ++s) conv3x3(Conv3{1, Hs[s], Ws[s], Cs[s], 256, 1}, l_[s], rn_w_[s], eh(rn_[s], 256), st_);
  half *fa = fa_, *fb = fb_, *fc = fc_, *fo = fo_;
  half* cur = nullptr;
  for (int r = 3; r >= 0; --r) {
    const int hh = Hs[r], ww = Ws[r];
    const int64_t n = int64_t(hh) * ww * 256;
    const half* in = rn_[3];
    if (r < 3) {
      rcu(hh, ww, fus_[r].rcu[0], rn_[r], fb);
      add2(cur, fb, fa, n, st_);
      in = fa;
    }
    rcu(hh, ww, fus_[r].rcu[1], in, fb);
    const int oh = r > 0 ? Hs[r - 1] : hh * 2, ow = r > 0 ? Ws[r - 1] : ww * 2;
    resize_bilinear_ac(fb, 1, hh, ww, 256, fa, oh, ow, st_);
    gemm(fa, 256, fus_[r].out, 256, int64_t(oh) * ow, 256, 256, eh(fc, 256, fus_[r].outb), st_);
    std::swap(fc, fo);
    cur = fo;
  }
  // output_conv1 (256->128) at (2*H1, 2*W1) -> bilinear(ac) to (H, W) -> pe -> conv3x3 128->32 relu -> 1x1 32->2
  conv3x3(Conv3{1, 2 * H1, 2 * W1, 256, 128, 1}, cur, oc1_w_, eh(t0_, 128, oc1_b_), st_);
  resize_bilinear_ac(t0_, 1, 2 * H1, 2 * W1, 128, fa, H, W, st_, pe_f_);
  conv3x3(Conv3{1, H, W, 128, 32, 1}, fa, oc2_w_, eh(fb, 32, oc2_b_, kRelu), st_);
  gemm(fb, 32, oc3_w_, 32, int64_t(H) * W, 2, 32, eh(t1_, 2), st_);
  head_out(t1_, oc3_b_[0], oc3_b_[1], depth_ + int64_t(v) * H * W, conf_ + int64_t(v) * H * W, int64_t(H) * W, st_);
}

void Net::forward_pre(int B) {
  D3_CHECK(B >= 1 && B <= maxB_, "views %d (max %d)", B, maxB_);
  const int C = cfg_.C;
  patchify(img_, B, H_, W_, patches_, st_);
  gemm(patches_, kPK, pe_w_, kPK, int64_t(B) * np_, C, kPK, ef(tmpf_, C), st_);
  tokens_init(tmpf_, pe_b_, cls_, pos_, x_, B, np_, C, st_);
  for (int i = 0; i < cfg_.alt_start; ++i)
    block(x_, B, T_, C, cfg_.heads, blk_[i], kLocal, cfg_.rope_start >= 0 && i >= cfg_.rope_start, 1e-6f, pw_);
}

void Net::forward_from(int B, bool cam, int nhead) {
  D3_CHECK(B >= 1 && B <= maxB_, "views %d (max %d)", B, maxB_);
  const int C = cfg_.C, T = T_;
  const int64_t R = int64_t(B) * T;
  if (cam) {
    cam_enc(B);
  } else {
    D3_CUDA(cudaMemcpyAsync(cam_tok_, cam_token_, C * 4, cudaMemcpyDeviceToDevice, st_));
    for (int b = 1; b < B; ++b)
      D3_CUDA(cudaMemcpyAsync(cam_tok_ + int64_t(b) * C, cam_token_ + C, C * 4, cudaMemcpyDeviceToDevice, st_));
  }
  auto is_out = [&](int i) {
    for (int s = 0; s < 4; ++s)
      if (cfg_.out_layers[s] == i) return s;
    return -1;
  };
  for (int i = cfg_.alt_start; i < cfg_.depth; ++i) {
    if (i == cfg_.alt_start) set_token0(x_, cam_tok_, B, T, C, st_);
    const bool global = i % 2 == 1;
    const bool rope = cfg_.rope_start >= 0 && i >= cfg_.rope_start;
    block(x_, B, T, C, cfg_.heads, blk_[i], global ? kGlobal : kLocal, rope, 1e-6f, pw_);
    if (!global && (is_out(i) >= 0 || is_out(i + 1) >= 0))
      D3_CUDA(cudaMemcpyAsync(lbuf_, x_, size_t(R) * C * 4, cudaMemcpyDeviceToDevice, st_));
    const int s = is_out(i);
    if (s >= 0) {
      // 머리는 앞 nhead 장만: 그 행만 정규화
      const int64_t Rh = int64_t(nhead) * T;
      layer_norm<float>(x_, C, C, nullptr, 0, 0, xn_, C, Rh, norm_g_, norm_b_, 1e-5f, st_);
      layer_norm<half>(lbuf_, C, C, xn_, C, C, F_[s], 2 * C, Rh, hn_g_, hn_b_, 1e-5f, st_);
      if (s == 3) {
        f2h(lbuf_, T * C, cd_in_, 2 * C, B, C, st_);
        f2h(x_, T * C, cd_in_ + C, 2 * C, B, C, st_);
      }
    }
  }
  for (int v = 0; v < nhead; ++v) head(v);
  // 카메라 복호기(bias 는 decode_pose 에서)
  gemm(cd_in_, 2 * C, cd_w0_, 2 * C, B, 2 * C, 2 * C, eh(cd_h_, 2 * C, cd_b0_, kRelu), st_);
  gemm(cd_h_, 2 * C, cd_w2_, 2 * C, B, 2 * C, 2 * C, eh(cd_in_, 2 * C, cd_b2_, kRelu), st_);
  gemm(cd_in_, 2 * C, cd_t_, 2 * C, B, 3, 2 * C, ef(pose_out_, 9), st_);
  gemm(cd_in_, 2 * C, cd_q_, 2 * C, B, 4, 2 * C, ef(pose_out_ + 3, 9), st_);
  gemm(cd_in_, 2 * C, cd_f_, 2 * C, B, 2, 2 * C, ef(pose_out_ + 7, 9), st_);
}

void Net::forward(int B, bool cam) {
  forward_pre(B);
  forward_from(B, cam, B);
}

void Net::decode_pose(int B, std::vector<float>& enc) {
  enc.resize(size_t(B) * 9);
  D3_CUDA(cudaMemcpyAsync(enc.data(), pose_out_, enc.size() * 4, cudaMemcpyDeviceToHost, st_));
  D3_CUDA(cudaStreamSynchronize(st_));
  for (int b = 0; b < B; ++b) {
    float* e = &enc[size_t(b) * 9];
    for (int i = 0; i < 3; ++i) e[i] += cd_tb_[i];
    for (int i = 0; i < 4; ++i) e[3 + i] += cd_qb_[i];
    for (int i = 0; i < 2; ++i) e[7 + i] = std::max(0.f, e[7 + i] + cd_fb_[i]);
  }
}

}  // namespace d3
