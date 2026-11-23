// 조건 토큰(SS · SLAT)
#include "cond.cuh"

namespace s3dnn {

void Proj::load(const W& w, const std::string& p) {
  lg = w.f(p + ".0.weight"), lb = w.f(p + ".0.bias");
  w1.load(w, p + ".1.w1", false), w2.load(w, p + ".1.w2", false), w3.load(w, p + ".1.w3", false);
  in = w1.in, hid = w1.out;
}

void Proj::operator()(const __half* x, int rows, __half* y, int ldy, const float* add, __half* tln, __half* ta, __half* tb, cudaStream_t s) const {
  modln(x, in, tln, in, rows, in, F(lg), F(lb), nullptr, 0, 0, 0, 1, 1e-5f, s);
  w1(tln, in, ta, hid, rows, s);
  w3(tln, in, tb, hid, rows, s);
  swiglu(ta, hid, tb, hid, ta, hid, rows, hid, s);
  w2(ta, hid, y, ldy, rows, s);
  if (add) add_row(y, ldy, add, rows, w2.out, s);
}

namespace {
// 가장 가까운 화소로 518 → 256, 무효(NaN) 표시, point_proj(3 → 512) + 무효 토큰, 창 순서로 [B·1024, 65, 512] 의 1..64 자리에
// 0 자리는 cls, 모든 자리에 pos_embed_window 더함
__global__ void k_pm_tokens(const float* pm, int B, const float* pw, const float* pb, const float* inv, const float* cls, const float* posw,
                            __half* x, int64_t total, int win0) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= total) return;
  constexpr int C = 512, T = 65, Gw = 32, P = 8, R = 256, S = 518;
  const int c = int(i % C), t = int((i / C) % T);
  const int64_t win = i / (int64_t(C) * T) + win0;
  const int b = int(win / (Gw * Gw)), wy = int((win % (Gw * Gw)) / Gw), wx = int(win % Gw);
  float v;
  if (t == 0) {
    v = cls[c];
  } else {
    const int py = wy * P + (t - 1) / P, px = wx * P + (t - 1) % P;
    const int sy = min(int(floorf(py * (float(S) / R))), S - 1), sx = min(int(floorf(px * (float(S) / R))), S - 1);
    const float* q = pm + int64_t(b) * 3 * S * S;
    const float X = q[int64_t(sy) * S + sx], Y = q[int64_t(S) * S + int64_t(sy) * S + sx], Z = q[2 * int64_t(S) * S + int64_t(sy) * S + sx];
    if (isfinite(X) && isfinite(Y) && isfinite(Z)) v = pw[c * 3] * X + pw[c * 3 + 1] * Y + pw[c * 3 + 2] * Z + pb[c];
    else v = inv[c];
  }
  x[i] = __float2half(v + posw[t * C + c]);
}
// 창 cls 고르기 + pos_embed[c, wy, wx]
__global__ void k_pm_out(const __half* x, const float* pos, __half* out, int64_t total, int win0) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= total) return;
  constexpr int C = 512, T = 65, NW = 1024;
  const int c = int(i % C);
  const int64_t lw = i / C, win = lw + win0;
  const int w = int(win % NW);
  out[win * C + c] = __float2half(__half2float(x[lw * T * C + c]) + pos[int64_t(c) * NW + w]);
}
}  // namespace

PointEmbed::PointEmbed(const W& w, int max_batch, Stream& s) : maxb_(max_batch) {
  proj_w_ = w.f("point_proj.weight"), proj_b_ = w.f("point_proj.bias"), invalid_ = w.f("invalid_xyz_token");
  pos_ = w.f("pos_embed"), posw_ = w.f("pos_embed_window"), cls_ = w.f("cls_token");
  const W b = w.sub("blocks.0.");
  n1g_ = b.f("norm1.weight"), n1b_ = b.f("norm1.bias"), n2g_ = b.f("norm2.weight"), n2b_ = b.f("norm2.bias");
  qkv_.load(b, "attn.qkv"), aproj_.load(b, "attn.proj"), fc1_.load(b, "mlp.fc1"), fc2_.load(b, "mlp.fc2");
  const int rows = CH * T;
  x_ = Tensor::empty(Shape{rows, C}, DType::F16, s);
  h_ = Tensor::empty(Shape{rows, C}, DType::F16, s);
  qkv_buf_ = Tensor::empty(Shape{rows, 3 * C}, DType::F16, s);
  att_ = Tensor::empty(Shape{rows, C}, DType::F16, s);
  mlp_ = Tensor::empty(Shape{rows, 2 * C}, DType::F16, s);
}

void PointEmbed::forward(const float* pm, int B, __half* out, cudaStream_t st) {
  PAM_CHECK(B <= maxb_, "pointmap 배치");
  const int D = 32, Hh = C / D;
  for (int w0 = 0; w0 < B * Gw * Gw; w0 += CH) {  // 창 CH 개씩
  const int NW = CH, rows = NW * T;
  int64_t t = int64_t(rows) * C;
  k_pm_tokens<<<nblk(t), 256, 0, st>>>(pm, B, F(proj_w_), F(proj_b_), F(invalid_), F(cls_), F(posw_), H(x_), t, w0);
  modln(H(x_), C, H(h_), C, rows, C, F(n1g_), F(n1b_), nullptr, 0, 0, 0, 1, 1e-6f, st);
  qkv_(H(h_), C, H(qkv_buf_), 3 * C, rows, st);
  ops::Strides sq{int64_t(T) * 3 * C, D, 3 * C}, so{int64_t(T) * C, D, C};
  ops::attention_strided(H(qkv_buf_), sq, H(qkv_buf_) + C, sq, H(qkv_buf_) + 2 * C, sq, H(att_), so, NW, Hh, T, T, D, 1.f / sqrtf(float(D)), nullptr,
                         st);
  aproj_(H(att_), C, H(x_), C, rows, st, ops::Act::None, H(x_));
  modln(H(x_), C, H(h_), C, rows, C, F(n2g_), F(n2b_), nullptr, 0, 0, 0, 1, 1e-6f, st);
  fc1_(H(h_), C, H(mlp_), 2 * C, rows, st, ops::Act::Gelu);
  fc2_(H(mlp_), 2 * C, H(x_), C, rows, st, ops::Act::None, H(x_));
  t = int64_t(NW) * C;
  k_pm_out<<<nblk(t), 256, 0, st>>>(H(x_), F(pos_), out, t, w0);
  }
}

Cond::Cond(const W& dino, const W& ssc, const W& sspm, const W& slc, bool resident, Stream& s) : dino_(dino, 4, resident, s), pm_(sspm, 2, s) {
  for (int i = 0; i < 3; i++) ssp_[i].load(ssc, "projection_nets." + std::to_string(i));
  for (int i = 0; i < 2; i++) slp_[i].load(slc, "projection_nets." + std::to_string(i));
  ss_idx_ = ssc.f("idx_emb"), sl_idx_ = slc.f("idx_emb");
  dn_ = Tensor::empty(Shape{4, 1370, C}, DType::F16, s);
  dp_ = Tensor::empty(Shape{4, 1374, C}, DType::F16, s);
  pmo_ = Tensor::empty(Shape{2, 1024, 512}, DType::F16, s);
  ln_ = Tensor::empty(Shape{2 * 1374, C}, DType::F16, s);
  ta_ = Tensor::empty(Shape{2 * 1374, 2816}, DType::F16, s);
  tb_ = Tensor::empty(Shape{2 * 1374, 2816}, DType::F16, s);
}

void Cond::forward(const __half* img4, const float* pm2, __half* ss, __half* sl, cudaStream_t st) {
  dino_.forward(img4, 4, ss ? H(dn_) : nullptr, sl ? H(dp_) : nullptr, st);
  // idx_emb: 잘림 = 0, 전체 = 1
  if (ss) {
    for (int k = 0; k < 4; k++) {  // 사진 잘림 · 전체 → 투영 0, 마스크 → 투영 1
      const Proj& p = ssp_[k / 2];
      p(H(dn_) + int64_t(k) * 1370 * C, 1370, ss + int64_t(k) * 1370 * C, C, F(ss_idx_) + (k % 2) * C, H(ln_), H(ta_), H(tb_), st);
    }
    pm_.forward(pm2, 2, H(pmo_), st);
    for (int k = 0; k < 2; k++)
      ssp_[2](H(pmo_) + int64_t(k) * 1024 * 512, 1024, ss + (int64_t(4) * 1370 + int64_t(k) * 1024) * C, C, F(ss_idx_) + k * C, H(ln_), H(ta_),
              H(tb_), st);
  }
  if (sl) {
    for (int k = 0; k < 4; k++)
      slp_[k / 2](H(dp_) + int64_t(k) * 1374 * C, 1374, sl + int64_t(k) * 1374 * C, C, F(sl_idx_) + (k % 2) * C, H(ln_), H(ta_), H(tb_), st);
  }
}

}  // namespace s3dnn
