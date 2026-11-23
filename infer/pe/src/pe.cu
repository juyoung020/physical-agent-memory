// PE-Core L14-336: ViT-L/14(2D RoPE · 절대 위치 · MAP 풀링) + 글 변환기(인과 · EOT 풀링). 직접 CUDA 연산
#include <cmath>
#include <cstring>

#include "pam/kernels.cuh"
#include "pe.hpp"

namespace pam::pe {

namespace {
inline __half* H(const Tensor& t) { return static_cast<__half*>(t.data()); }
inline float* F(const Tensor& t) { return static_cast<float*>(t.data()); }
inline int nb(int64_t n) { return int((n + 255) / 256); }

// 토큰 모으기: x[b,0] = cls + pos[0], x[b,1+p] = patch[b,p] + pos[1+p]
__global__ void k_assemble(const __half* patch, const float* cls, const float* pos, __half* x, int N, int C, int64_t total) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= total) return;
  const int c = int(i % C), n = int((i / C) % N), b = int(i / (int64_t(N) * C));
  const float v = n == 0 ? cls[c] : __half2float(patch[(int64_t(b) * (N - 1) + n - 1) * C + c]);
  x[i] = __float2half(v + pos[int64_t(n) * C + c]);
}
// qkv [B·N, 3C] 의 q · k 에 2D RoPE(접두 토큰 1 개 빼고, 쌍 (2p, 2p+1) 교차), 표 cs [2, N-1, D/2]
__global__ void k_rope_qk(__half* qkv, int N, int C, int H, int D, const float* cs, int64_t total) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;  // (b, n≥1, which∈{q,k}, h, pair)
  if (i >= total) return;
  const int half = D / 2;
  const int p = int(i % half), h = int((i / half) % H), w = int((i / (int64_t(half) * H)) % 2);
  const int64_t bn = i / (int64_t(half) * H * 2);
  const int n = int(bn % (N - 1)) + 1, b = int(bn / (N - 1));
  __half* x = qkv + (int64_t(b) * N + n) * 3 * C + int64_t(w) * C + int64_t(h) * D + 2 * p;
  const int r = n - 1, P = N - 1;
  const float c = cs[int64_t(r) * half + p], s = cs[int64_t(P) * half + int64_t(r) * half + p];
  const float a = __half2float(x[0]), bb = __half2float(x[1]);
  x[0] = __float2half(a * c - bb * s);
  x[1] = __float2half(bb * c + a * s);
}
__global__ void k_embed_tokens(const int* ids, const __half* tok, const float* pos, __half* x, int T, int C, int64_t total) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= total) return;
  const int c = int(i % C), t = int((i / C) % T);
  const int64_t row = i / C;
  x[i] = __float2half(__half2float(tok[int64_t(ids[row]) * C + c]) + pos[int64_t(t) * C + c]);
}
// 글 끝(EOT = 가장 큰 id) 토큰 행 고르기
__global__ void k_select_eot(const int* ids, const __half* x, __half* y, int T, int C) {
  const int b = blockIdx.x;
  __shared__ int at;
  if (threadIdx.x == 0) {
    int best = 0;
    for (int t = 1; t < T; ++t)
      if (ids[b * T + t] > ids[b * T + best]) best = t;
    at = best;
  }
  __syncthreads();
  for (int c = threadIdx.x; c < C; c += blockDim.x) y[int64_t(b) * C + c] = x[(int64_t(b) * T + at) * C + c];
}
}  // namespace

PeCore::Block PeCore::load_block(ops::Weights& w, const std::string& p, bool text) {
  Block b;
  if (!text) {
    b.ln1g = w.f(p + ".norm1.weight"), b.ln1b = w.f(p + ".norm1.bias");
    b.qkvW = w.h(p + ".attn.qkv.weight"), b.qkvb = w.f(p + ".attn.qkv.bias");
    b.projW = w.h(p + ".attn.proj.weight"), b.projb = w.f(p + ".attn.proj.bias");
    b.ln2g = w.f(p + ".norm2.weight"), b.ln2b = w.f(p + ".norm2.bias");
    b.fc1W = w.h(p + ".mlp.fc1.weight"), b.fc1b = w.f(p + ".mlp.fc1.bias");
    b.fc2W = w.h(p + ".mlp.fc2.weight"), b.fc2b = w.f(p + ".mlp.fc2.bias");
  } else {
    b.ln1g = w.f(p + ".ln_1.weight"), b.ln1b = w.f(p + ".ln_1.bias");
    b.qkvW = w.h(p + ".attn.in_proj_weight"), b.qkvb = w.f(p + ".attn.in_proj_bias");
    b.projW = w.h(p + ".attn.out_proj.weight"), b.projb = w.f(p + ".attn.out_proj.bias");
    b.ln2g = w.f(p + ".ln_2.weight"), b.ln2b = w.f(p + ".ln_2.bias");
    b.fc1W = w.h(p + ".mlp.c_fc.weight"), b.fc1b = w.f(p + ".mlp.c_fc.bias");
    b.fc2W = w.h(p + ".mlp.c_proj.weight"), b.fc2b = w.f(p + ".mlp.c_proj.bias");
  }
  return b;
}

PeCore::PeCore(const std::string& dir, int max_batch) : maxb_(max_batch), st_(SafeTensors::open(dir + "/open_clip_model.safetensors")) {
  ops::Weights w{&st_, &s_};
  const auto& c = cfg_;
  const int G = c.img / c.patch, N = G * G + 1;
  // 조각 묻기 가중치 [1024, 3, 14, 14] → [1024, 588](patchify 순서와 같음, 588 은 8 의 배수 아님 → 592 로 0 채움)
  {
    auto v = st_.to_f32("visual.trunk.patch_embed.proj.weight");
    const int K = 3 * c.patch * c.patch, Kp = (K + 7) / 8 * 8;
    std::vector<uint16_t> hw(size_t(c.width) * Kp, 0);
    for (int o = 0; o < c.width; ++o)
      for (int k = 0; k < K; ++k) hw[size_t(o) * Kp + k] = f32_to_f16(v[size_t(o) * K + k]);
    patchW_ = Tensor::empty(Shape{c.width, Kp}, DType::F16, s_);
    patchW_.upload(hw.data(), s_);
  }
  cls_ = w.f("visual.trunk.cls_token"), pos_ = w.f("visual.trunk.pos_embed");
  npre_g_ = w.f("visual.trunk.norm_pre.weight"), npre_b_ = w.f("visual.trunk.norm_pre.bias");
  norm_g_ = w.f("visual.trunk.norm.weight"), norm_b_ = w.f("visual.trunk.norm.bias");
  for (int l = 0; l < c.layers; ++l) vb_.push_back(load_block(w, "visual.trunk.blocks." + std::to_string(l), false));
  // 2D RoPE 표: 쌍 p < 16 → x(열) + 1, p ≥ 16 → y(행) + 1, 주파수 10000^(−(p mod 16)/16) (timm RotaryEmbeddingCat, grid offset 1, 'xy')
  {
    const int D = c.width / c.heads, half = D / 2, nb4 = D / 4, P = G * G;
    std::vector<float> t(size_t(2) * P * half);
    for (int n = 0; n < P; ++n)
      for (int p = 0; p < half; ++p) {
        const int ax = p < nb4 ? (n % G) : (n / G), k = p % nb4;
        const double f = std::pow(10000.0, -double(k) / nb4), a = (ax + 1) * f;
        t[size_t(n) * half + p] = float(std::cos(a));
        t[size_t(P) * half + size_t(n) * half + p] = float(std::sin(a));
      }
    rope_ = Tensor::empty(Shape{2, P, half}, DType::F32, s_);
    rope_.upload(t.data(), s_);
  }
  // MAP 풀링: 고정 질의 q = latent·Wqᵀ + bq 는 미리 계산(F16 [1, 1024])
  {
    auto lat = st_.to_f32("visual.trunk.attn_pool.latent"), Wq = st_.to_f32("visual.trunk.attn_pool.q.weight"),
         bq = st_.to_f32("visual.trunk.attn_pool.q.bias");
    std::vector<uint16_t> q(c.width);
    for (int o = 0; o < c.width; ++o) {
      double a = bq[o];
      for (int k = 0; k < c.width; ++k) a += double(lat[k]) * Wq[size_t(o) * c.width + k];
      q[o] = f32_to_f16(float(a));
    }
    pool_q_ = Tensor::empty(Shape{1, c.width}, DType::F16, s_);
    pool_q_.upload(q.data(), s_);
  }
  pool_kvW_ = w.h("visual.trunk.attn_pool.kv.weight"), pool_kvb_ = w.f("visual.trunk.attn_pool.kv.bias");
  pool_projW_ = w.h("visual.trunk.attn_pool.proj.weight"), pool_projb_ = w.f("visual.trunk.attn_pool.proj.bias");
  pool_ng_ = w.f("visual.trunk.attn_pool.norm.weight"), pool_nb_ = w.f("visual.trunk.attn_pool.norm.bias");
  pool_fc1W_ = w.h("visual.trunk.attn_pool.mlp.fc1.weight"), pool_fc1b_ = w.f("visual.trunk.attn_pool.mlp.fc1.bias");
  pool_fc2W_ = w.h("visual.trunk.attn_pool.mlp.fc2.weight"), pool_fc2b_ = w.f("visual.trunk.attn_pool.mlp.fc2.bias");
  headW_ = w.h("visual.trunk.head.weight"), headb_ = w.f("visual.trunk.head.bias");
  // 글
  tok_ = w.h("text.token_embedding.weight"), tpos_ = w.f("text.positional_embedding");
  lnf_g_ = w.f("text.ln_final.weight"), lnf_b_ = w.f("text.ln_final.bias");
  for (int l = 0; l < c.tlayers; ++l) tb_.push_back(load_block(w, "text.transformer.resblocks." + std::to_string(l), true));
  {
    auto P = st_.to_f32("text.text_projection");  // x · P, P [width, embed] → gemm 꼴 W = Pᵀ [embed, width]
    std::vector<uint16_t> t(size_t(c.embed) * c.twidth);
    for (int i = 0; i < c.twidth; ++i)
      for (int o = 0; o < c.embed; ++o) t[size_t(o) * c.twidth + i] = f32_to_f16(P[size_t(i) * c.embed + o]);
    tprojT_ = Tensor::empty(Shape{c.embed, c.twidth}, DType::F16, s_);
    tprojT_.upload(t.data(), s_);
    std::vector<float> m(size_t(c.theads) * c.ctx * c.ctx);
    for (int h = 0; h < c.theads; ++h)
      for (int i = 0; i < c.ctx; ++i)
        for (int j = 0; j < c.ctx; ++j) m[(size_t(h) * c.ctx + i) * c.ctx + j] = j > i ? -1e9f : 0.f;
    causal_ = Tensor::empty(Shape{c.theads, c.ctx, c.ctx}, DType::F32, s_);
    causal_.upload(m.data(), s_);
  }
  // 작업 버퍼(최대 묶음)
  const int Kp = (3 * c.patch * c.patch + 7) / 8 * 8, R = maxb_ * N;
  img_ = Tensor::empty(Shape{maxb_, 3, c.img, c.img}, DType::F16, s_);
  patches_ = Tensor::empty(Shape{maxb_ * (N - 1), Kp}, DType::F16, s_);
  cudaMemsetAsync(patches_.data(), 0, patches_.bytes(), s_.get());
  x_ = Tensor::empty(Shape{R, c.width}, DType::F16, s_);
  h_ = Tensor::empty(Shape{R, c.width}, DType::F16, s_);
  qkv_ = Tensor::empty(Shape{R, 3 * c.width}, DType::F16, s_);
  att_ = Tensor::empty(Shape{R, c.width}, DType::F16, s_);
  mlp_ = Tensor::empty(Shape{R, c.mlp}, DType::F16, s_);
  xn_ = Tensor::empty(Shape{maxb_, N, c.width}, DType::F16, s_);
  kv_ = Tensor::empty(Shape{R, 2 * c.width}, DType::F16, s_);
  pooled_ = Tensor::empty(Shape{maxb_, c.width}, DType::F16, s_);
  ph_ = Tensor::empty(Shape{maxb_, c.width}, DType::F16, s_);
  pm_ = Tensor::empty(Shape{maxb_, c.mlp}, DType::F16, s_);
  emb_ = Tensor::empty(Shape{maxb_, c.embed}, DType::F32, s_);
  tx_ = Tensor::empty(Shape{maxb_ * c.ctx, c.twidth}, DType::F16, s_);
  tids_ = Tensor::empty(Shape{maxb_, c.ctx}, DType::I32, s_);
  tsel_ = Tensor::empty(Shape{maxb_, c.twidth}, DType::F16, s_);
  s_.sync();
}

void PeCore::blocks(std::vector<Block>& bl, __half* x, int rows, int B, int N, int Hh, int D, int mlp, bool vision, const float* bias, Stream& s) {
  const int C = Hh * D;
  const float sc = 1.f / std::sqrt(float(D));
  const cudaStream_t st = s.get();
  for (auto& b : bl) {
    ops::layernorm(x, nullptr, nullptr, F(b.ln1g), F(b.ln1b), H(h_), rows, C, cfg_.eps, false, st);
    ops::gemm(H(h_), C, H(b.qkvW), F(b.qkvb), H(qkv_), 3 * C, false, nullptr, rows, 3 * C, C, ops::Act::None, st);
    if (vision) {
      const int64_t tot = int64_t(B) * (N - 1) * 2 * Hh * (D / 2);
      k_rope_qk<<<nb(tot), 256, 0, st>>>(H(qkv_), N, C, Hh, D, F(rope_), tot);
      prof().launch();
    }
    ops::Strides sq{int64_t(N) * 3 * C, D, 3 * C}, so{int64_t(N) * C, D, C};
    ops::attention_strided(H(qkv_), sq, H(qkv_) + C, sq, H(qkv_) + 2 * C, sq, H(att_), so, B, Hh, N, N, D, sc, bias, st);
    ops::gemm(H(att_), C, H(b.projW), F(b.projb), x, C, false, x, rows, C, C, ops::Act::None, st);
    ops::layernorm(x, nullptr, nullptr, F(b.ln2g), F(b.ln2b), H(h_), rows, C, cfg_.eps, false, st);
    ops::gemm(H(h_), C, H(b.fc1W), F(b.fc1b), H(mlp_), mlp, false, nullptr, rows, mlp, C, ops::Act::Gelu, st);
    ops::gemm(H(mlp_), mlp, H(b.fc2W), F(b.fc2b), x, C, false, x, rows, C, mlp, ops::Act::None, st);
  }
}

void PeCore::encode_images(const __half* img, int B, float* out, Stream& s) {
  PAM_CHECK(B <= maxb_, "batch %d > %d", B, maxb_);
  const auto& c = cfg_;
  const int G = c.img / c.patch, N = G * G + 1, C = c.width, rows = B * N, D = C / c.heads;
  const int K = 3 * c.patch * c.patch, Kp = (K + 7) / 8 * 8;
  const cudaStream_t st = s.get();
  auto work = [&] {
    // 조각 묻기: patchify 는 [rows, K] 로 쓰므로 Kp 간격 버퍼에 2D 복사 없이 맞추려 K 간격 임시(att_) 에 쓰고 옮김
    ops::patchify(img, B, 3, c.img, c.img, c.patch, H(att_), st);
    ops::copy2d(H(att_), int64_t(K) * 2, H(patches_), int64_t(Kp) * 2, int64_t(K) * 2, B * (N - 1), st);
    ops::gemm(H(patches_), Kp, H(patchW_), nullptr, H(h_), C, false, nullptr, B * (N - 1), C, Kp, ops::Act::None, st);
    const int64_t tot = int64_t(B) * N * C;
    k_assemble<<<nb(tot), 256, 0, st>>>(H(h_), F(cls_), F(pos_), H(x_), N, C, tot);
    prof().launch();
    ops::layernorm(H(x_), nullptr, nullptr, F(npre_g_), F(npre_b_), H(x_), rows, C, c.eps, false, st);
    blocks(vb_, H(x_), rows, B, N, c.heads, D, c.mlp, true, nullptr, s);
    ops::layernorm(H(x_), nullptr, nullptr, F(norm_g_), F(norm_b_), H(xn_), rows, C, c.eps, false, st);
    // MAP 풀링: 고정 질의 하나가 토큰 전체를 봄(머리 8, D 128)
    const int PH = c.pool_heads, PD = C / PH;
    ops::gemm(H(xn_), C, H(pool_kvW_), F(pool_kvb_), H(kv_), 2 * C, false, nullptr, rows, 2 * C, C, ops::Act::None, st);
    ops::Strides sq{0, PD, C}, sk{int64_t(N) * 2 * C, PD, 2 * C}, so{C, PD, C};
    ops::attention_strided(H(pool_q_), sq, H(kv_), sk, H(kv_) + C, sk, H(pooled_), so, B, PH, 1, N, PD, 1.f / std::sqrt(float(PD)), nullptr, st);
    ops::gemm(H(pooled_), C, H(pool_projW_), F(pool_projb_), H(ph_), C, false, nullptr, B, C, C, ops::Act::None, st);
    ops::layernorm(H(ph_), nullptr, nullptr, F(pool_ng_), F(pool_nb_), H(pooled_), B, C, c.eps, false, st);
    ops::gemm(H(pooled_), C, H(pool_fc1W_), F(pool_fc1b_), H(pm_), c.mlp, false, nullptr, B, c.mlp, C, ops::Act::Gelu, st);
    ops::gemm(H(pm_), c.mlp, H(pool_fc2W_), F(pool_fc2b_), H(ph_), C, false, H(ph_), B, C, c.mlp, ops::Act::None, st);
    ops::gemm(H(ph_), C, H(headW_), F(headb_), out, c.embed, true, nullptr, B, c.embed, C, ops::Act::None, st);
    ops::l2norm(out, B, c.embed, st);
  };
  g_img_.run("img" + std::to_string(B) + ":" + std::to_string(reinterpret_cast<uintptr_t>(img)) + ":" + std::to_string(reinterpret_cast<uintptr_t>(out)), s, work);
}

void PeCore::encode_tokens(const int* ids, int B, float* out, Stream& s) {
  PAM_CHECK(B <= maxb_, "batch %d > %d", B, maxb_);
  const auto& c = cfg_;
  const int T = c.ctx, C = c.twidth, rows = B * T, D = C / c.theads;
  const cudaStream_t st = s.get();
  auto work = [&] {
    const int64_t tot = int64_t(rows) * C;
    k_embed_tokens<<<nb(tot), 256, 0, st>>>(ids, H(tok_), F(tpos_), H(tx_), T, C, tot);
    prof().launch();
    blocks(tb_, H(tx_), rows, B, T, c.theads, D, c.tmlp, false, F(causal_), s);
    ops::layernorm(H(tx_), nullptr, nullptr, F(lnf_g_), F(lnf_b_), H(tx_), rows, C, c.eps, false, st);
    k_select_eot<<<B, 256, 0, st>>>(ids, H(tx_), H(tsel_), T, C);
    prof().launch();
    ops::gemm(H(tsel_), C, H(tprojT_), nullptr, out, c.embed, true, nullptr, B, c.embed, C, ops::Act::None, st);
    ops::l2norm(out, B, c.embed, st);
  };
  g_txt_.run("txt" + std::to_string(B) + ":" + std::to_string(reinterpret_cast<uintptr_t>(ids)) + ":" + std::to_string(reinterpret_cast<uintptr_t>(out)), s, work);
}

int PeCore::embed_images(int n, const uint8_t* const* rgb, const int* w, const int* h, float* out, int dim) {
  PAM_CHECK(dim == cfg_.embed, "dim %d != %d", dim, cfg_.embed);
  const float mean[3] = {0.5f, 0.5f, 0.5f}, sd[3] = {0.5f, 0.5f, 0.5f};
  for (int b0 = 0; b0 < n; b0 += maxb_) {
    const int B = std::min(maxb_, n - b0);
    for (int i = 0; i < B; ++i) {
      Tensor raw = Tensor::empty(Shape{h[b0 + i], w[b0 + i], 3}, DType::U8, s_);
      raw.upload(rgb[b0 + i], s_);
      preprocess(static_cast<const uint8_t*>(raw.data()), w[b0 + i], h[b0 + i], 0, 0, w[b0 + i], h[b0 + i], cfg_.img, cfg_.img, Resize::Bicubic, mean, sd,
                 1.f / 255.f, DType::F16, H(img_) + size_t(i) * 3 * cfg_.img * cfg_.img, s_.get());
    }
    encode_images(H(img_), B, F(emb_), s_);
    Tensor v = Tensor::view(emb_.data(), Shape{B, cfg_.embed}, DType::F32);
    v.download(out + size_t(b0) * dim, s_);
    s_.sync();
  }
  return 0;
}

int PeCore::embed_boxes(Frame& f, int n, const int* bx, int, float* out, int dim) {
  PAM_CHECK(dim == cfg_.embed, "dim %d != %d", dim, cfg_.embed);
  const float mean[3] = {0.5f, 0.5f, 0.5f}, sd[3] = {0.5f, 0.5f, 0.5f};
  f.wait_on(s_.get());
  prof().begin(s_.get());
  for (int b0 = 0; b0 < n; b0 += maxb_) {
    const int B = std::min(maxb_, n - b0);
    for (int i = 0; i < B; ++i) {
      const int* b = bx + 4 * (b0 + i);
      preprocess(static_cast<const uint8_t*>(f.rgb.data()), f.w, f.h, b[0], b[1], b[2] - b[0], b[3] - b[1], cfg_.img, cfg_.img, Resize::Bicubic, mean, sd,
                 1.f / 255.f, DType::F16, H(img_) + size_t(i) * 3 * cfg_.img * cfg_.img, s_.get());
      prof().launch();
    }
    encode_images(H(img_), B, F(emb_), s_);
    Tensor v = Tensor::view(emb_.data(), Shape{B, cfg_.embed}, DType::F32);
    v.download(out + size_t(b0) * dim, s_);
  }
  last_prof = prof().end(s_.get());
  return 0;
}

int PeCore::embed_token_ids(int n, const int32_t* ids, int ctx, float* out, int dim) {
  PAM_CHECK(ctx == cfg_.ctx && dim == cfg_.embed, "ctx %d / dim %d", ctx, dim);
  for (int b0 = 0; b0 < n; b0 += maxb_) {
    const int B = std::min(maxb_, n - b0);
    Tensor v = Tensor::view(tids_.data(), Shape{B, ctx}, DType::I32);
    v.upload(ids + size_t(b0) * ctx, s_);
    encode_tokens(static_cast<const int*>(tids_.data()), B, F(emb_), s_);
    Tensor e = Tensor::view(emb_.data(), Shape{B, cfg_.embed}, DType::F32);
    e.download(out + size_t(b0) * dim, s_);
    s_.sync();
  }
  return 0;
}

static bool reg = register_model("pe-core", [](const std::string& dir, const pam_opts&) { return std::make_unique<PeCore>(dir); });

}  // namespace pam::pe
