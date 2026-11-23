// 희소 구조 복호기(조밀 3D 합성곱): 잠재 8×16³ → 점유 로짓 64³. 채널 마지막 배치 [격자, C]
#include "ssdec.cuh"

namespace s3dnn {

namespace {
// 3D 픽셀 섞기(배수 2): in [n³, C·8] (채널 c·8 + s1·4 + s2·2 + s3) → out [(2n)³, C]
__global__ void k_shuffle(const __half* in, int n, int C, __half* out, int64_t total) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= total) return;
  const int c = int(i % C);
  const int64_t p = i / C;
  const int m = 2 * n;
  const int X = int(p / (int64_t(m) * m)), Y = int((p / m) % m), Z = int(p % m);
  const int64_t q = (int64_t(X / 2) * n + Y / 2) * n + Z / 2;
  const int ch = c * 8 + (X % 2) * 4 + (Y % 2) * 2 + Z % 2;
  out[i] = in[q * C * 8 + ch];
}
// [4096,8] 토큰(x·256 + y·16 + z) → 채널 마지막 격자 F16 은 같은 배치(토큰 = 격자 칸)
}  // namespace

void SSDec::Res::load(const W& w, const std::string& p) {
  n1g = w.f(p + ".norm1.weight"), n1b = w.f(p + ".norm1.bias"), n2g = w.f(p + ".norm2.weight"), n2b = w.f(p + ".norm2.bias");
  c1.load_dense(w, p + ".conv1"), c2.load_dense(w, p + ".conv2");
}

SSDec::SSDec(const W& w, Stream& s) {
  in_.load_dense(w, "input_layer");
  for (int i = 0; i < 2; i++) mid_[i].load(w, "middle_block." + std::to_string(i));
  // blocks: 0,1 Res512 · 2 Up(512→128) · 3,4 Res128 · 5 Up(128→32) · 6,7 Res32
  r512_[0].load(w, "blocks.0"), r512_[1].load(w, "blocks.1");
  up1_.load_dense(w, "blocks.2.conv");
  r128_[0].load(w, "blocks.3"), r128_[1].load(w, "blocks.4");
  up2_.load_dense(w, "blocks.5.conv");
  r32_[0].load(w, "blocks.6"), r32_[1].load(w, "blocks.7");
  og_ = w.f("out_layer.0.weight"), ob_ = w.f("out_layer.0.bias");
  out_.load_dense(w, "out_layer.2");
  for (int k = 0; k < 3; k++) {
    const int n = 16 << k;
    nbr_[k] = Tensor::empty(Shape{int64_t(n) * n * n, 27}, DType::I32, s);
    dense_nbr(n, I(nbr_[k]), s.get());
  }
  const int64_t big = int64_t(64) * 64 * 64 * 32;  // 가장 큰 활성(16³·1024 = 4M 과 64³·32 = 8M)
  a_ = Tensor::empty(Shape{big}, DType::F16, s);
  b_ = Tensor::empty(Shape{big}, DType::F16, s);
  c_ = Tensor::empty(Shape{big}, DType::F16, s);
  in16_ = Tensor::empty(Shape{4096, 8}, DType::F16, s);
}

void SSDec::res(const Res& r, __half* x, int n, int C, const int* nbr, cudaStream_t st) {
  const int N = n * n * n;
  modln(x, C, H(b_), C, N, C, F(r.n1g), F(r.n1b), nullptr, 0, 0, 0, 1, 1e-5f, st);
  ops::act(H(b_), int64_t(N) * C, ops::Act::Silu, st);
  r.c1(H(b_), nbr, N, H(c_), st);
  modln(H(c_), C, H(b_), C, N, C, F(r.n2g), F(r.n2b), nullptr, 0, 0, 0, 1, 1e-5f, st);
  ops::act(H(b_), int64_t(N) * C, ops::Act::Silu, st);
  r.c2(H(b_), nbr, N, x, st, x);
}

void SSDec::forward(const float* latent, float* logits, cudaStream_t st) {
  f32_to_f16(latent, H(in16_), 4096 * 8, st);
  in_(H(in16_), I(nbr_[0]), 4096, H(a_), st);
  __half* x = H(a_);
  for (auto& r : mid_) res(r, x, 16, 512, I(nbr_[0]), st);
  for (auto& r : r512_) res(r, x, 16, 512, I(nbr_[0]), st);
  up1_(x, I(nbr_[0]), 4096, H(c_), st);  // [16³, 1024]
  int64_t t = int64_t(32 * 32 * 32) * 128;
  k_shuffle<<<nblk(t), 256, 0, st>>>(H(c_), 16, 128, x, t);
  for (auto& r : r128_) res(r, x, 32, 128, I(nbr_[1]), st);
  up2_(x, I(nbr_[1]), 32768, H(c_), st);  // [32³, 256]
  t = int64_t(64 * 64 * 64) * 32;
  k_shuffle<<<nblk(t), 256, 0, st>>>(H(c_), 32, 32, x, t);
  for (auto& r : r32_) res(r, x, 64, 32, I(nbr_[2]), st);
  const int N = 64 * 64 * 64;
  modln(x, 32, H(b_), 32, N, 32, F(og_), F(ob_), nullptr, 0, 0, 0, 1, 1e-5f, st);
  ops::act(H(b_), int64_t(N) * 32, ops::Act::Silu, st);
  // 마지막 합성곱 32 → 1: 출력 열 1 개(F16) 뒤 F32 로
  out_(H(b_), I(nbr_[2]), N, H(c_), st);
  f16_to_f32(H(c_), logits, N, st);
}

}  // namespace s3dnn
