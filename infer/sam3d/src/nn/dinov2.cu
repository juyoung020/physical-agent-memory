// DINOv2 ViT-L/14 + 등록 4(dinov2_vitl14_reg): 518² → [CLS, 등록 4, 조각 37²] 1374 토큰, 블록 24(LN · qkv · LayerScale · GELU)
// 출력 두 가지: 정규화한 [CLS, 조각](1370, SS 조건) · 마지막 LN 앞 전체를 아핀 없는 LN(1374, SLAT 조건)
#include <cmath>

#include "dinov2.cuh"

namespace s3dnn {

namespace {
// NCHW F16 사진 → 조각 행 [B·G², Kp] (Kp = 3·14·14 = 588 → 592 로 0 채움)
__global__ void k_patch14(const __half* img, int B, int S, int G, int Kp, __half* out, int64_t total) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= total) return;
  const int k = int(i % Kp);
  const int64_t row = i / Kp;
  const int p = int(row % (G * G)), b = int(row / (G * G));
  __half v = __float2half(0.f);
  if (k < 588) {
    const int c = k / 196, r = (k % 196) / 14, q = k % 14;
    const int y = (p / G) * 14 + r, x = (p % G) * 14 + q;
    v = img[((int64_t(b) * 3 + c) * S + y) * S + x];
  }
  out[i] = v;
}
// x[b, n] = n==0: cls + pos[0], 1..4: reg, 5..: tok + pos[n-4]
__global__ void k_assemble(const __half* tok, const float* cls, const float* reg, const float* pos, __half* x, int N, int C, int64_t total) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= total) return;
  const int c = int(i % C), n = int((i / C) % N), b = int(i / (int64_t(N) * C));
  float v;
  if (n == 0) v = cls[c] + pos[c];
  else if (n < 5) v = reg[(n - 1) * C + c];
  else v = __half2float(tok[(int64_t(b) * (N - 5) + n - 5) * C + c]) + pos[int64_t(n - 4) * C + c];
  x[i] = __float2half(v);
}
// [CLS, 조각] 고르기: y[b, m] = x[b, m==0 ? 0 : m+4]
__global__ void k_pick(const __half* x, __half* y, int N, int C, int64_t total) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= total) return;
  const int c = int(i % C), m = int((i / C) % (N - 4)), b = int(i / (int64_t(N - 4) * C));
  const int n = m == 0 ? 0 : m + 4;
  y[i] = x[(int64_t(b) * N + n) * C + c];
}
}  // namespace

Dinov2::Dinov2(const W& w, int max_batch, bool resident, Stream& s) : maxb_(max_batch) {
  patch_.load(w, "patch_embed.proj");
  cls_ = w.f("cls_token");
  reg_ = w.f("register_tokens");
  pos_ = w.f("pos_embed");
  ng_ = w.f("norm.weight"), nb_ = w.f("norm.bias");
  bl_.resize(L_);
  for (int l = 0; l < L_; ++l) {
    const W b = w.sub("blocks." + std::to_string(l) + ".");
    Block& k = bl_[l];
    k.n1g = b.f("norm1.weight"), k.n1b = b.f("norm1.bias"), k.n2g = b.f("norm2.weight"), k.n2b = b.f("norm2.bias");
    k.qkv.load_packed(b, "attn.qkv", pack_, l), k.proj.load_packed(b, "attn.proj", pack_, l);
    k.fc1.load_packed(b, "mlp.fc1", pack_, l), k.fc2.load_packed(b, "mlp.fc2", pack_, l);
    k.ls1 = b.f("ls1.gamma"), k.ls2 = b.f("ls2.gamma");
  }
  pack_.finish(resident, s);
  const int R = maxb_ * N_;
  patches_ = Tensor::empty(Shape{maxb_ * G_ * G_, Kp_}, DType::F16, s);
  tok_ = Tensor::empty(Shape{maxb_ * G_ * G_, C_}, DType::F16, s);
  x_ = Tensor::empty(Shape{R, C_}, DType::F16, s);
  h_ = Tensor::empty(Shape{R, C_}, DType::F16, s);
  qkv_ = Tensor::empty(Shape{R, 3 * C_}, DType::F16, s);
  att_ = Tensor::empty(Shape{R, C_}, DType::F16, s);
  mlp_ = Tensor::empty(Shape{R, 4 * C_}, DType::F16, s);
}

void Dinov2::forward(const __half* img, int B, __half* out_norm, __half* out_prenorm, cudaStream_t st) {
  PAM_CHECK(B <= maxb_, "dinov2 배치 %d > %d", B, maxb_);
  const int P = G_ * G_, rows = B * N_, D = 64, Hh = C_ / D;
  int64_t t = int64_t(B) * P * Kp_;
  k_patch14<<<nblk(t), 256, 0, st>>>(img, B, S_, G_, Kp_, H(patches_), t);
  patch_(H(patches_), Kp_, H(tok_), C_, B * P, st);
  t = int64_t(rows) * C_;
  k_assemble<<<nblk(t), 256, 0, st>>>(H(tok_), F(cls_), F(reg_), F(pos_), H(x_), N_, C_, t);
  const float sc = 1.f / 8.f;
  pack_.begin(st);
  for (int l = 0; l < L_; ++l) {
    auto& b = bl_[l];
    pack_.use(l, st);
    modln(H(x_), C_, H(h_), C_, rows, C_, F(b.n1g), F(b.n1b), nullptr, 0, 0, 0, 1, 1e-6f, st);
    b.qkv(H(h_), C_, H(qkv_), 3 * C_, rows, st);
    ops::Strides sq{int64_t(N_) * 3 * C_, D, 3 * C_}, so{int64_t(N_) * C_, D, C_};
    ops::attention_strided(H(qkv_), sq, H(qkv_) + C_, sq, H(qkv_) + 2 * C_, sq, H(att_), so, B, Hh, N_, N_, D, sc, nullptr, st);
    b.proj(H(att_), C_, H(x_), C_, rows, st, ops::Act::None, H(x_), false, F(b.ls1));
    modln(H(x_), C_, H(h_), C_, rows, C_, F(b.n2g), F(b.n2b), nullptr, 0, 0, 0, 1, 1e-6f, st);
    b.fc1(H(h_), C_, H(mlp_), 4 * C_, rows, st, ops::Act::Gelu);
    b.fc2(H(mlp_), 4 * C_, H(x_), C_, rows, st, ops::Act::None, H(x_), false, F(b.ls2));
    pack_.done(l, st);
  }
  if (out_prenorm) modln(H(x_), C_, out_prenorm, C_, rows, C_, nullptr, nullptr, nullptr, 0, 0, 0, 1, 1e-5f, st);
  if (out_norm) {
    modln(H(x_), C_, H(h_), C_, rows, C_, F(ng_), F(nb_), nullptr, 0, 0, 0, 1, 1e-6f, st);
    t = int64_t(B) * (N_ - 4) * C_;
    k_pick<<<nblk(t), 256, 0, st>>>(H(h_), out_norm, N_, C_, t);
  }
}

}  // namespace s3dnn
