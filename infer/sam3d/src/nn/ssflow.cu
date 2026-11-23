// 희소 구조 흐름(MOT): 자세 토큰 4 + 모양 4096, 블록 24(adaLN 공유, 흐름마다 qkv · 교차 · MLP 가중치)
// 자세 흐름 주의는 [자세 4, 모양 4096] 키를 봄, 모양 흐름은 모양만. 버퍼 배치마다 행 = [자세 4, 모양 4096]
#include <climits>
#include <cmath>

#include "ssflow.cuh"

namespace s3dnn {

namespace {
__global__ void k_pack_pose(const float* pose, int B, __half* out) {  // pose [B,13] → [B,4,8] (6 | 3 | 3 | 1, 0 채움)
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= B * 32) return;
  const int b = i / 32, j = (i / 8) % 4, k = i % 8;
  const int off[4] = {0, 6, 9, 12}, n[4] = {6, 3, 3, 1};
  out[i] = __float2half(k < n[j] ? pose[b * 13 + off[j] + k] : 0.f);
}
__global__ void k_unpack_pose(const float* in, int B, float* pose) {  // [B,4,8] → [B,13]
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= B * 13) return;
  const int b = i / 13, c = i % 13;
  const int j = c < 6 ? 0 : c < 9 ? 1 : c < 12 ? 2 : 3, off[4] = {0, 6, 9, 12};
  pose[i] = in[(b * 4 + j) * 8 + c - off[j]];
}
// 자세 흐름 교차 주의 접기: q'[t·H + h, c] = Σ_d q[t, h·D + d] · Wk[h·D + d, c]
__global__ void k_qproj(const __half* q, int ldq, const __half* wk, __half* qp, int T, int Hh, int D, int C) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x, th = blockIdx.y;
  if (c >= C) return;
  const int t = th / Hh, h = th % Hh;
  float a = 0.f;
  for (int d = 0; d < D; d++) a += __half2float(q[int64_t(t) * ldq + h * D + d]) * __half2float(wk[int64_t(h * D + d) * C + c]);
  qp[int64_t(th) * C + c] = __float2half(a);
}
// 행 softmax(배율 sc): F32 [R, N] → F16
__global__ void k_softmax(const float* x, int N, float sc, __half* y) {
  __shared__ float sh[32];
  const int r = blockIdx.x;
  const float* xr = x + int64_t(r) * N;
  float m = -1e30f;
  for (int i = threadIdx.x; i < N; i += blockDim.x) m = fmaxf(m, xr[i] * sc);
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if (threadIdx.x % 32 == 0) sh[threadIdx.x / 32] = m;
  __syncthreads();
  m = -1e30f;
  for (int i = 0; i < blockDim.x / 32; i++) m = fmaxf(m, sh[i]);
  __syncthreads();
  float s = 0.f;
  for (int i = threadIdx.x; i < N; i += blockDim.x) s += __expf(xr[i] * sc - m);
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if (threadIdx.x % 32 == 0) sh[threadIdx.x / 32] = s;
  __syncthreads();
  s = 0.f;
  for (int i = 0; i < blockDim.x / 32; i++) s += sh[i];
  const float inv = 1.f / s;
  for (int i = threadIdx.x; i < N; i += blockDim.x) y[int64_t(r) * N + i] = __float2half(__expf(xr[i] * sc - m) * inv);
}
// out[t, h·D + d] = Σ_c Wv[h·D + d, c] · cs[t·H + h, c] + bv[h·D + d]
__global__ void k_vproj(const float* cs, const __half* wv, const float* bv, __half* out, int ldo, int Hh, int D, int C) {
  const int t = blockIdx.y, o = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, l = threadIdx.x % 32;
  if (o >= C) return;
  const int h = o / D;
  const float* c = cs + int64_t(t * Hh + h) * C;
  const __half* w = wv + int64_t(o) * C;
  float a = 0.f;
  for (int i = l; i < C; i += 32) a += __half2float(w[i]) * c[i];
  for (int k = 16; k; k >>= 1) a += __shfl_xor_sync(0xffffffffu, a, k);
  if (l == 0) out[int64_t(t) * ldo + o] = __float2half(a + bv[o]);
}
__global__ void k_transpose(const __half* x, int R, int Cc, __half* y) {  // y[c, r] = x[r, c]
  __shared__ __half tl[32][33];
  const int bx = blockIdx.x * 32, by = blockIdx.y * 32;
  for (int i = threadIdx.y; i < 32; i += blockDim.y) {
    const int r = by + i, c = bx + threadIdx.x;
    if (r < R && c < Cc) tl[i][threadIdx.x] = x[int64_t(r) * Cc + c];
  }
  __syncthreads();
  for (int i = threadIdx.y; i < 32; i += blockDim.y) {
    const int c = bx + i, r = by + threadIdx.x;
    if (r < R && c < Cc) y[int64_t(c) * R + r] = tl[threadIdx.x][i];
  }
}
std::vector<float> tsin(float t) {  // TimestepEmbedder: [cos, sin], 주파수 exp(-ln(1e4)·k/128)
  std::vector<float> e(256);
  for (int k = 0; k < 128; k++) {
    const double f = std::exp(-std::log(10000.0) * k / 128.0), a = double(t) * f;
    e[k] = float(std::cos(a)), e[128 + k] = float(std::sin(a));
  }
  return e;
}
}  // namespace

SSFlow::SSFlow(const W& w, int max_batch, int n_cond, bool resident, Stream& s) : maxb_(max_batch), ncond_(n_cond) {
  t1_.load(w, "t_embedder.mlp.0"), t2_.load(w, "t_embedder.mlp.2"), d1_.load(w, "d_embedder.mlp.0"), d2_.load(w, "d_embedder.mlp.2");
  const W lm = w.sub("latent_mapping.");
  in_shape_.load(lm, "shape.input_layer"), out_shape_.load(lm, "shape.out_layer");
  const char* pn[4] = {"6drotation_normalized", "translation", "scale", "translation_scale"};
  std::vector<float> pp;
  for (int j = 0; j < 4; j++) {
    in_pose_[j].load(lm, std::string(pn[j]) + ".input_layer"), out_pose_[j].load(lm, std::string(pn[j]) + ".out_layer");
    auto v = lm.host(std::string(pn[j]) + ".pos_emb");
    pp.insert(pp.end(), v.begin(), v.end());
  }
  pos_shape_ = lm.f("shape.pos_emb");
  pos_pose_ = Tensor::empty(Shape{4, C}, DType::F32, s);
  pos_pose_.upload(pp.data(), s);
  const char* sn[2] = {"6drotation_normalized", "shape"};
  bl_.resize(L);
  for (int l = 0; l < L; l++) {
    const W b = w.sub("blocks." + std::to_string(l) + ".");
    Block& k = bl_[l];
    k.ada.load_packed(b, "adaLN_modulation.1", pack_, l);
    for (int j = 0; j < 2; j++) {
      const std::string n = sn[j];
      auto& st = k.st[j];
      st.n2g = b.f("norm2." + n + ".weight"), st.n2b = b.f("norm2." + n + ".bias");
      st.qg = b.f("self_attn.q_rms_norm." + n + ".gamma"), st.kg = b.f("self_attn.k_rms_norm." + n + ".gamma");
      st.qkv.load_packed(b, "self_attn.to_qkv." + n, pack_, l), st.out.load_packed(b, "self_attn.to_out." + n, pack_, l);
      st.cq.load_packed(b, "cross_attn." + n + ".to_q", pack_, l), st.ckv.load_packed(b, "cross_attn." + n + ".to_kv", pack_, l);
      st.cout.load_packed(b, "cross_attn." + n + ".to_out", pack_, l);
      st.fc1.load_packed(b, "mlp." + n + ".mlp.0", pack_, l), st.fc2.load_packed(b, "mlp." + n + ".mlp.2", pack_, l);
      // 조건 0: 키가 모두 같아 주의 = 값 바이어스 → to_out
      auto kvb = b.host("cross_attn." + n + ".to_kv.bias");
      auto ow = b.host("cross_attn." + n + ".to_out.weight");
      auto ob = b.host("cross_attn." + n + ".to_out.bias");
      std::vector<float> u(C);
      for (int o = 0; o < C; o++) {
        double a = ob[o];
        for (int i = 0; i < C; i++) a += double(ow[size_t(o) * C + i]) * kvb[C + i];
        u[o] = float(a);
      }
      st.uncond_cross = Tensor::empty(Shape{C}, DType::F32, s);
      st.uncond_cross.upload(u.data(), s);
    }
  }
  pack_.finish(resident, s);
  const int R = maxb_ * NT;
  x_ = Tensor::empty(Shape{R, C}, DType::F16, s);
  h_ = Tensor::empty(Shape{R, C}, DType::F16, s);
  qkv_ = Tensor::empty(Shape{R, 3 * C}, DType::F16, s);
  att_ = Tensor::empty(Shape{R, C}, DType::F16, s);
  q_ = Tensor::empty(Shape{R, C}, DType::F16, s);
  mlp_ = Tensor::empty(Shape{R, 4 * C}, DType::F16, s);
  kv_ = Tensor::empty(Shape{ncond_, 2 * C}, DType::F16, s);
  condT_ = Tensor::empty(Shape{C, ncond_}, DType::F16, s);
  qp_ = Tensor::empty(Shape{NP * Hh, C}, DType::F16, s);
  sco_ = Tensor::empty(Shape{NP * Hh, ncond_}, DType::F32, s);
  prob_ = Tensor::empty(Shape{NP * Hh, ncond_}, DType::F16, s);
  csum_ = Tensor::empty(Shape{NP * Hh, C}, DType::F32, s);
  mod_ = Tensor::empty(Shape{L, 6 * C}, DType::F32, s);
  temb_ = Tensor::empty(Shape{2, 256}, DType::F16, s);
  tf_ = Tensor::empty(Shape{2, C}, DType::F16, s);
  ta_ = Tensor::empty(Shape{2, C}, DType::F32, s);
  tsilu_ = Tensor::empty(Shape{1, C}, DType::F16, s);
  small_in_ = Tensor::empty(Shape{maxb_ * NS, 8}, DType::F16, s);
  small_out_ = Tensor::empty(Shape{maxb_ * NS, 8}, DType::F32, s);
  tmpf_ = Tensor::empty(Shape{maxb_ * 4, 8}, DType::F32, s);
}

void SSFlow::forward(const float* shape_in, const float* pose_in, int B, const bool* uncond, float t, float d, const __half* cond, float* shape_out,
                     float* pose_out, cudaStream_t st) {
  PAM_CHECK(B <= maxb_, "ssflow 배치 %d > %d", B, maxb_);
  // 시간 묻기: t_emb = t2(silu(t1(sin t))) + d2(silu(d1(sin d)))
  {
    auto a = tsin(t), b = tsin(d);
    std::vector<uint16_t> h(512);
    for (int i = 0; i < 256; i++) h[i] = pam::f32_to_f16(a[i]), h[256 + i] = pam::f32_to_f16(b[i]);
    PAM_CUDA(cudaMemcpyAsync(temb_.data(), h.data(), 1024, cudaMemcpyHostToDevice, st));
    t1_(H(temb_), 256, H(tf_), C, 1, st, ops::Act::Silu);
    t2_(H(tf_), C, F(ta_), C, 1, st, ops::Act::None, nullptr, true);
    d1_(H(temb_) + 256, 256, H(tf_) + C, C, 1, st, ops::Act::Silu);
    d2_(H(tf_) + C, C, F(ta_) + C, C, 1, st, ops::Act::None, nullptr, true);
    axpby_f32(F(ta_) + C, 1.f, F(ta_), 1.f, C, st);
    silu_f32(F(ta_), F(ta_) + C, C, st);
    f32_to_f16(F(ta_) + C, H(tsilu_), C, st);
  }
  // 입력 투영
  f32_to_f16(shape_in, H(small_in_), int64_t(B) * NS * 8, st);
  for (int b = 0; b < B; b++) {
    __half* xs = H(x_) + (int64_t(b) * NT + NP) * C;
    in_shape_(H(small_in_) + int64_t(b) * NS * 8, 8, xs, C, NS, st);
    add_table(xs, C, F(pos_shape_), NS, C, NS, st);
  }
  k_pack_pose<<<nblk(B * 32), 256, 0, st>>>(pose_in, B, H(small_in_));
  for (int j = 0; j < 4; j++) in_pose_[j](H(small_in_) + j * 8, 32, H(x_) + int64_t(j) * C, NT * C, B, st);
  for (int b = 0; b < B; b++) add_table(H(x_) + int64_t(b) * NT * C, C, F(pos_pose_), NP, C, NP, st);

  const int R = B * NT;
  const float sc = 1.f / 8.f;
  if (cond != cond_seen_) {  // 새 조건: 전치 · KV 캐시 다시
    dim3 tb(32, 8), tg((C + 31) / 32, (ncond_ + 31) / 32);
    k_transpose<<<tg, tb, 0, st>>>(cond, ncond_, C, H(condT_));
    cond_seen_ = cond;
    kv_valid_ = false;
  }
  pack_.begin(st);
  for (int l = 0; l < L; l++) {
    Block& k = bl_[l];
    pack_.use(l, st);
    k.ada(H(tsilu_), C, F(mod_) + int64_t(l) * 6 * C, 6 * C, 1, st, ops::Act::None, nullptr, true);
    const float* m = F(mod_) + int64_t(l) * 6 * C;
    // 자기 주의
    modln(H(x_), C, H(h_), C, R, C, nullptr, nullptr, m, 0, 0, C, INT_MAX, 1e-6f, st);
    for (int b = 0; b < B; b++) {
      const int64_t r0 = int64_t(b) * NT;
      k.st[0].qkv(H(h_) + r0 * C, C, H(qkv_) + r0 * 3 * C, 3 * C, NP, st);
      k.st[1].qkv(H(h_) + (r0 + NP) * C, C, H(qkv_) + (r0 + NP) * 3 * C, 3 * C, NS, st);
      for (int j = 0; j < 2; j++) {
        const int64_t rr = r0 + (j ? NP : 0);
        const int n = j ? NS : NP;
        head_rms(H(qkv_) + rr * 3 * C, 3 * C, n, Hh, D, F(k.st[j].qg), st);
        head_rms(H(qkv_) + rr * 3 * C + C, 3 * C, n, Hh, D, F(k.st[j].kg), st);
      }
    }
    {
      ops::Strides sq{int64_t(NT) * 3 * C, D, 3 * C}, so{int64_t(NT) * C, D, C};
      const __half* Q = H(qkv_);
      // 모양: 모양 키만
      attn(Q + NP * 3 * C, sq, Q + NP * 3 * C + C, sq, Q + NP * 3 * C + 2 * C, sq, H(att_) + NP * C, so, B, Hh, NS, NS, D, sc,
                             nullptr, st);
      // 자세: [자세, 모양] 키
      attn(Q, sq, Q + C, sq, Q + 2 * C, sq, H(att_), so, B, Hh, NP, NT, D, sc, nullptr, st);
    }
    for (int b = 0; b < B; b++) {
      const int64_t r0 = int64_t(b) * NT;
      k.st[0].out(H(att_) + r0 * C, C, H(x_) + r0 * C, C, NP, st, ops::Act::None, H(x_) + r0 * C, false, m + 2 * C);
      k.st[1].out(H(att_) + (r0 + NP) * C, C, H(x_) + (r0 + NP) * C, C, NS, st, ops::Act::None, H(x_) + (r0 + NP) * C, false, m + 2 * C);
    }
    // 교차 주의(흐름마다 LN 아핀)
    for (int b = 0; b < B; b++) {
      const int64_t r0 = int64_t(b) * NT;
      for (int j = 0; j < 2; j++) {
        auto& s2 = k.st[j];
        const int64_t rr = r0 + (j ? NP : 0);
        const int n = j ? NS : NP;
        if (uncond && uncond[b]) {
          add_row(H(x_) + rr * C, C, F(s2.uncond_cross), n, C, st);
          continue;
        }
        modln(H(x_) + rr * C, C, H(h_) + rr * C, C, n, C, F(s2.n2g), F(s2.n2b), nullptr, 0, 0, 0, 1, 1e-6f, st);
        s2.cq(H(h_) + rr * C, C, H(q_) + rr * C, C, n, st);
        if (j == 0) {
          // 자세 토큰 4: K · V 투영 없이 접어서(점수 = (Wkᵀq)·cond, 출력 = Wv·(Σ p cond) + bv)
          k_qproj<<<dim3((C + 255) / 256, NP * Hh), 256, 0, st>>>(H(q_) + rr * C, C, s2.ckv.wp, H(qp_), NP, Hh, D, C);
          ops::gemm(H(qp_), C, cond, nullptr, F(sco_), ncond_, true, nullptr, NP * Hh, ncond_, C, ops::Act::None, st);
          k_softmax<<<NP * Hh, 256, 0, st>>>(F(sco_), ncond_, sc, H(prob_));
          ops::gemm(H(prob_), ncond_, H(condT_), nullptr, F(csum_), C, true, nullptr, NP * Hh, C, ncond_, ops::Act::None, st);
          k_vproj<<<dim3(C / 8, NP), 256, 0, st>>>(F(csum_), s2.ckv.wp + int64_t(C) * C, F(s2.ckv.b) + C, H(att_) + rr * C, C, Hh, D, C);
        } else {
          const __half* kv = H(kv_);
          if (kvc_.data()) {
            kv = H(kvc_) + int64_t(l) * ncond_ * 2 * C;
            if (!kv_valid_) s2.ckv(cond, C, H(kvc_) + int64_t(l) * ncond_ * 2 * C, 2 * C, ncond_, st);
          } else {
            s2.ckv(cond, C, H(kv_), 2 * C, ncond_, st);
          }
          ops::Strides sq{0, D, C}, sk{0, D, 2 * C};
          attn(H(q_) + rr * C, sq, kv, sk, kv + C, sk, H(att_) + rr * C, sq, 1, Hh, n, ncond_, D, sc, nullptr, st);
        }
        s2.cout(H(att_) + rr * C, C, H(x_) + rr * C, C, n, st, ops::Act::None, H(x_) + rr * C);
      }
    }
    // MLP
    modln(H(x_), C, H(h_), C, R, C, nullptr, nullptr, m, 0, 3 * C, 4 * C, INT_MAX, 1e-6f, st);
    for (int b = 0; b < B; b++) {
      const int64_t r0 = int64_t(b) * NT;
      for (int j = 0; j < 2; j++) {
        auto& s2 = k.st[j];
        const int64_t rr = r0 + (j ? NP : 0);
        const int n = j ? NS : NP;
        s2.fc1(H(h_) + rr * C, C, H(mlp_) + rr * 4 * C, 4 * C, n, st, ops::Act::GeluTanh);
        s2.fc2(H(mlp_) + rr * 4 * C, 4 * C, H(x_) + rr * C, C, n, st, ops::Act::None, H(x_) + rr * C, false, m + 5 * C);
      }
    }
    pack_.done(l, st);
  }
  // 출력: LN(아핀 없음, eps 1e-5) → out_layer
  modln(H(x_), C, H(h_), C, R, C, nullptr, nullptr, nullptr, 0, 0, 0, 1, 1e-5f, st);
  for (int b = 0; b < B; b++) {
    const int64_t r0 = int64_t(b) * NT;
    out_shape_(H(h_) + (r0 + NP) * C, C, shape_out + int64_t(b) * NS * 8, 8, NS, st, ops::Act::None, nullptr, true);
    for (int j = 0; j < 4; j++) out_pose_[j](H(h_) + (r0 + j) * C, C, F(tmpf_) + (b * 4 + j) * 8, 8, 1, st, ops::Act::None, nullptr, true);
  }
  k_unpack_pose<<<nblk(B * 13), 256, 0, st>>>(F(tmpf_), B, pose_out);
  if (kvc_.data()) kv_valid_ = true;
}

void SSFlow::cache_kv(bool on, Stream& s) {
  if (on && !kvc_.data()) kvc_ = Tensor::empty(Shape{int64_t(L) * ncond_ * 2 * C}, DType::F16, s);
  if (!on) kvc_ = Tensor();
  kv_valid_ = false;
  cond_seen_ = nullptr;
}

}  // namespace s3dnn
