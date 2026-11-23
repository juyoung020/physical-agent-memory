// DINOv3 ViT-B/16: 조각 묻기(바이어스) → [CLS, 등록 4, 조각] → 블록 12(LN · qkv(바이어스 없음) · 2D RoPE(조각만, 반 회전) · LayerScale) → LN → CLS
#include <cmath>
#include <cstring>

#include "dino.hpp"
#include "pam/kernels.cuh"

namespace pam::dino {

namespace {
inline __half* H(const Tensor& t) { return static_cast<__half*>(t.data()); }
inline float* F(const Tensor& t) { return static_cast<float*>(t.data()); }
inline int nb(int64_t n) { return int((n + 255) / 256); }

// x[b,0] = cls, x[b,1..4] = reg, x[b,5+p] = patch[b,p]
__global__ void k_assemble(const __half* patch, const float* cls, const float* reg, __half* x, int N, int P, int C, int64_t total) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= total) return;
  const int c = int(i % C), n = int((i / C) % N), b = int(i / (int64_t(N) * C));
  float v;
  if (n == 0) v = cls[c];
  else if (n < P) v = reg[(n - 1) * C + c];
  else v = __half2float(patch[(int64_t(b) * (N - P) + n - P) * C + c]);
  x[i] = __float2half(v);
}
// qkv [B·N, 3C] 의 q · k 에 RoPE(반 회전: 쌍 (p, p + D/2)), 접두 P 개 빼고, 표 cs [2, N-P, D/2]
__global__ void k_rope_qk(__half* qkv, int N, int P, int C, int Hh, int D, const float* cs, int64_t total) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= total) return;
  const int half = D / 2;
  const int p = int(i % half), h = int((i / half) % Hh), w = int((i / (int64_t(half) * Hh)) % 2);
  const int64_t bn = i / (int64_t(half) * Hh * 2);
  const int G = N - P, n = int(bn % G) + P, b = int(bn / G);
  __half* x = qkv + (int64_t(b) * N + n) * 3 * C + int64_t(w) * C + int64_t(h) * D;
  const int r = n - P;
  const float c = cs[int64_t(r) * half + p], s = cs[int64_t(G) * half + int64_t(r) * half + p];
  const float a = __half2float(x[p]), bb = __half2float(x[p + half]);
  x[p] = __float2half(a * c - bb * s);
  x[p + half] = __float2half(bb * c + a * s);
}
__global__ void k_take_cls(const __half* x, float* out, int N, int C) {
  const int b = blockIdx.x;
  for (int c = threadIdx.x; c < C; c += blockDim.x) out[int64_t(b) * C + c] = __half2float(x[int64_t(b) * N * C + c]);
}
}  // namespace

Dino::Dino(const std::string& dir, int max_batch, int img) : maxb_(max_batch), img_size_(img), st_(SafeTensors::open(dir + "/model.safetensors")) {
  ops::Weights w{&st_, &s_};
  const int K = 3 * patch_ * patch_;  // 768: 8 의 배수
  {
    auto v = st_.to_f32("patch_embed.proj.weight");
    std::vector<uint16_t> hw(v.size());
    for (size_t i = 0; i < v.size(); ++i) hw[i] = f32_to_f16(v[i]);
    patchW_ = Tensor::empty(Shape{C_, K}, DType::F16, s_);
    patchW_.upload(hw.data(), s_);
  }
  patchb_ = w.f("patch_embed.proj.bias"), cls_ = w.f("cls_token"), reg_ = w.f("reg_token");
  norm_g_ = w.f("norm.weight"), norm_b_ = w.f("norm.bias");
  for (int l = 0; l < L_; ++l) {
    const std::string p = "blocks." + std::to_string(l);
    Block b;
    b.ln1g = w.f(p + ".norm1.weight"), b.ln1b = w.f(p + ".norm1.bias"), b.qkvW = w.h(p + ".attn.qkv.weight");
    b.projW = w.h(p + ".attn.proj.weight"), b.projb = w.f(p + ".attn.proj.bias"), b.g1 = w.f(p + ".gamma_1");
    b.ln2g = w.f(p + ".norm2.weight"), b.ln2b = w.f(p + ".norm2.bias");
    b.fc1W = w.h(p + ".mlp.fc1.weight"), b.fc1b = w.f(p + ".mlp.fc1.bias"), b.fc2W = w.h(p + ".mlp.fc2.weight"), b.fc2b = w.f(p + ".mlp.fc2.bias");
    b.g2 = w.f(p + ".gamma_2");
    bl_.push_back(std::move(b));
  }
  // RoPE(DINOv3): 좌표 = ((i + 0.5)/G)·2 − 1 (축마다), 각 = 2π·좌표 / 100^(k/16), 쌍 k < 16 → y, ≥ 16 → x
  {
    const int G = img_size_ / patch_, D = C_ / Hh_, half = D / 2, q = D / 4, Pn = G * G;
    std::vector<float> t(size_t(2) * Pn * half);
    for (int n = 0; n < Pn; ++n)
      for (int p = 0; p < half; ++p) {
        const int ax = p < q ? n / G : n % G, k = p % q;
        const double coord = (ax + 0.5) / G * 2.0 - 1.0, a = 2.0 * M_PI * coord / std::pow(100.0, double(k) / q);
        t[size_t(n) * half + p] = float(std::cos(a));
        t[size_t(Pn) * half + size_t(n) * half + p] = float(std::sin(a));
      }
    rope_ = Tensor::empty(Shape{2, Pn, half}, DType::F32, s_);
    rope_.upload(t.data(), s_);
  }
  const int G = img_size_ / patch_, N = G * G + prefix_, R = maxb_ * N;
  img_ = Tensor::empty(Shape{maxb_, 3, img_size_, img_size_}, DType::F16, s_);
  patches_ = Tensor::empty(Shape{maxb_ * G * G, K}, DType::F16, s_);
  tok_ = Tensor::empty(Shape{maxb_ * G * G, C_}, DType::F16, s_);
  x_ = Tensor::empty(Shape{R, C_}, DType::F16, s_);
  h_ = Tensor::empty(Shape{R, C_}, DType::F16, s_);
  qkv_ = Tensor::empty(Shape{R, 3 * C_}, DType::F16, s_);
  att_ = Tensor::empty(Shape{R, C_}, DType::F16, s_);
  mlp_ = Tensor::empty(Shape{R, mlp_n_}, DType::F16, s_);
  xn_ = Tensor::empty(Shape{maxb_, N, C_}, DType::F16, s_);
  out_ = Tensor::empty(Shape{maxb_, C_}, DType::F32, s_);
  s_.sync();
}

void Dino::encode(const __half* img, int B, float* out, Stream& s) {
  PAM_CHECK(B <= maxb_, "batch %d > %d", B, maxb_);
  const int G = img_size_ / patch_, N = G * G + prefix_, rows = B * N, D = C_ / Hh_, K = 3 * patch_ * patch_;
  const cudaStream_t st = s.get();
  auto work = [&] {
    ops::patchify(img, B, 3, img_size_, img_size_, patch_, H(patches_), st);
    ops::gemm(H(patches_), K, H(patchW_), F(patchb_), H(tok_), C_, false, nullptr, B * G * G, C_, K, ops::Act::None, st);
    const int64_t tot = int64_t(B) * N * C_;
    k_assemble<<<nb(tot), 256, 0, st>>>(H(tok_), F(cls_), F(reg_), H(x_), N, prefix_, C_, tot);
    prof().launch();
    const float sc = 1.f / std::sqrt(float(D));
    for (auto& b : bl_) {
      ops::layernorm(H(x_), nullptr, nullptr, F(b.ln1g), F(b.ln1b), H(h_), rows, C_, eps_, false, st);
      ops::gemm(H(h_), C_, H(b.qkvW), nullptr, H(qkv_), 3 * C_, false, nullptr, rows, 3 * C_, C_, ops::Act::None, st);
      const int64_t rt = int64_t(B) * (N - prefix_) * 2 * Hh_ * (D / 2);
      k_rope_qk<<<nb(rt), 256, 0, st>>>(H(qkv_), N, prefix_, C_, Hh_, D, F(rope_), rt);
      prof().launch();
      ops::Strides sq{int64_t(N) * 3 * C_, D, 3 * C_}, so{int64_t(N) * C_, D, C_};
      ops::attention_strided(H(qkv_), sq, H(qkv_) + C_, sq, H(qkv_) + 2 * C_, sq, H(att_), so, B, Hh_, N, N, D, sc, nullptr, st);
      ops::gemm_ls(H(att_), C_, H(b.projW), F(b.projb), F(b.g1), H(x_), C_, false, H(x_), rows, C_, C_, ops::Act::None, st);
      ops::layernorm(H(x_), nullptr, nullptr, F(b.ln2g), F(b.ln2b), H(h_), rows, C_, eps_, false, st);
      ops::gemm(H(h_), C_, H(b.fc1W), F(b.fc1b), H(mlp_), mlp_n_, false, nullptr, rows, mlp_n_, C_, ops::Act::Gelu, st);
      ops::gemm_ls(H(mlp_), mlp_n_, H(b.fc2W), F(b.fc2b), F(b.g2), H(x_), C_, false, H(x_), rows, C_, mlp_n_, ops::Act::None, st);
    }
    ops::layernorm(H(x_), nullptr, nullptr, F(norm_g_), F(norm_b_), H(xn_), rows, C_, eps_, false, st);
    k_take_cls<<<B, 256, 0, st>>>(H(xn_), out, N, C_);
    prof().launch();
    ops::l2norm(out, B, C_, st);
  };
  g_.run("d" + std::to_string(B) + ":" + std::to_string(reinterpret_cast<uintptr_t>(img)) + ":" + std::to_string(reinterpret_cast<uintptr_t>(out)), s, work);
}

static const float MEAN[3] = {0.485f, 0.456f, 0.406f}, STD[3] = {0.229f, 0.224f, 0.225f};

int Dino::embed_images(int n, const uint8_t* const* rgb, const int* w, const int* h, float* out, int dim) {
  PAM_CHECK(dim == C_, "dim %d != %d", dim, C_);
  for (int b0 = 0; b0 < n; b0 += maxb_) {
    const int B = std::min(maxb_, n - b0);
    for (int i = 0; i < B; ++i) {
      Tensor raw = Tensor::empty(Shape{h[b0 + i], w[b0 + i], 3}, DType::U8, s_);
      raw.upload(rgb[b0 + i], s_);
      preprocess(static_cast<const uint8_t*>(raw.data()), w[b0 + i], h[b0 + i], 0, 0, w[b0 + i], h[b0 + i], img_size_, img_size_, Resize::Bicubic, MEAN,
                 STD, 1.f / 255.f, DType::F16, H(img_) + size_t(i) * 3 * img_size_ * img_size_, s_.get());
    }
    encode(H(img_), B, F(out_), s_);
    Tensor v = Tensor::view(out_.data(), Shape{B, C_}, DType::F32);
    v.download(out + size_t(b0) * dim, s_);
    s_.sync();
  }
  return 0;
}

int Dino::embed_boxes(Frame& f, int n, const int* bx, int, float* out, int dim) {
  PAM_CHECK(dim == C_, "dim %d != %d", dim, C_);
  f.wait_on(s_.get());
  prof().begin(s_.get());
  for (int b0 = 0; b0 < n; b0 += maxb_) {
    const int B = std::min(maxb_, n - b0);
    for (int i = 0; i < B; ++i) {
      const int* b = bx + 4 * (b0 + i);
      preprocess(static_cast<const uint8_t*>(f.rgb.data()), f.w, f.h, b[0], b[1], b[2] - b[0], b[3] - b[1], img_size_, img_size_, Resize::Bicubic, MEAN, STD,
                 1.f / 255.f, DType::F16, H(img_) + size_t(i) * 3 * img_size_ * img_size_, s_.get());
      prof().launch();
    }
    encode(H(img_), B, F(out_), s_);
    Tensor v = Tensor::view(out_.data(), Shape{B, C_}, DType::F32);
    v.download(out + size_t(b0) * dim, s_);
  }
  last_prof = prof().end(s_.get());
  return 0;
}

static bool reg = register_model("dinov3", [](const std::string& dir, const pam_opts&) { return std::make_unique<Dino>(dir); });

}  // namespace pam::dino
