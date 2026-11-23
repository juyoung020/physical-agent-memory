// SLAT 흐름: 입력 잔차 2(64³ 128 → 32³ 1024, 평균 줄임) · 변환기 24(전체 주의, 교차 주의) · 출력 잔차 2(되살림 + 건너뜀 잇기)
// 되살림은 칸을 복사하지 않고 64³ 이웃 표를 32³ 부모 행으로 바꿔 바로 모음
#include <climits>
#include <cmath>
#include <map>

#include "slatflow.cuh"

namespace s3dnn {

namespace {
std::vector<float> tsin(float t) {
  std::vector<float> e(256);
  for (int k = 0; k < 128; k++) {
    const double f = std::exp(-std::log(10000.0) * k / 128.0), a = double(t) * f;
    e[k] = float(std::cos(a)), e[128 + k] = float(std::sin(a));
  }
  return e;
}
// 평균 줄임: out[parent[i]] += x[i] / cnt
__global__ void k_pool(const __half* x, const int* parent, const float* cnt, float* acc, int C, int64_t total) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= total) return;
  const int c = int(i % C), r = int(i / C), p = parent[r];
  atomicAdd(&acc[int64_t(p) * C + c], __half2float(x[i]) / (cnt[p] + 1.f));  // scatter_reduce(mean, include_self=True): 0 도 셈
}
// y[i] += gather(src, parent)[i]
__global__ void k_add_gather(__half* y, int ldy, const __half* src, int lds, const int* parent, int C, int64_t total) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= total) return;
  const int c = int(i % C), r = int(i / C);
  __half* p = y + int64_t(r) * ldy + c;
  *p = __float2half(__half2float(*p) + __half2float(src[int64_t(parent[r]) * lds + c]));
}
}  // namespace

void SlatGeom::reserve(int n, Stream& s) {
  Tensor t[8];
  t[0] = Tensor::empty(Shape{n, 3}, DType::I32, s);
  t[1] = Tensor::empty(Shape{n, 3}, DType::I32, s);
  t[2] = Tensor::empty(Shape{n, 27}, DType::I32, s);
  t[3] = Tensor::empty(Shape{n, 27}, DType::I32, s);
  t[4] = Tensor::empty(Shape{n, 27}, DType::I32, s);
  t[5] = Tensor::empty(Shape{n}, DType::I32, s);
  t[6] = Tensor::empty(Shape{n}, DType::F32, s);
  t[7] = Tensor::empty(Shape{n, 1024}, DType::F32, s);
  c64 = std::move(t[0]), c32 = std::move(t[1]), nbr64 = std::move(t[2]), nbr32 = std::move(t[3]), nbr64p = std::move(t[4]);
  parent = std::move(t[5]), cnt = std::move(t[6]), pos32 = std::move(t[7]);
  cap = n;
}

void SlatGeom::build(const std::vector<int>& co, Stream& s) {
  N = int(co.size() / 3);
  std::vector<int> vol(64 * 64 * 64, -1);
  for (int i = 0; i < N; i++) vol[(co[3 * i] * 64 + co[3 * i + 1]) * 64 + co[3 * i + 2]] = i;
  // 줄임: code 정렬(x 가 가장 느림) 순 = torch.unique
  std::map<int, int> code;
  for (int i = 0; i < N; i++) code[((co[3 * i] / 2) * 32 + co[3 * i + 1] / 2) * 32 + co[3 * i + 2] / 2] = 0;
  M = 0;
  std::vector<int> cc32;
  for (auto& [k, v] : code) {
    v = M++;
    cc32.push_back(k / 1024), cc32.push_back((k / 32) % 32), cc32.push_back(k % 32);
  }
  std::vector<int> par(N), n64(size_t(N) * 27), n32(size_t(M) * 27);
  std::vector<float> cntv(M, 0.f);
  for (int i = 0; i < N; i++) {
    par[i] = code[((co[3 * i] / 2) * 32 + co[3 * i + 1] / 2) * 32 + co[3 * i + 2] / 2];
    cntv[par[i]] += 1.f;
    for (int t = 0; t < 27; t++) {
      const int x = co[3 * i] + t / 9 - 1, y = co[3 * i + 1] + (t / 3) % 3 - 1, z = co[3 * i + 2] + t % 3 - 1;
      n64[size_t(i) * 27 + t] = (x < 0 || y < 0 || z < 0 || x >= 64 || y >= 64 || z >= 64) ? -1 : vol[(x * 64 + y) * 64 + z];
    }
  }
  std::vector<int> v32(32 * 32 * 32, -1);
  for (int j = 0; j < M; j++) v32[(cc32[3 * j] * 32 + cc32[3 * j + 1]) * 32 + cc32[3 * j + 2]] = j;
  for (int j = 0; j < M; j++)
    for (int t = 0; t < 27; t++) {
      const int x = cc32[3 * j] + t / 9 - 1, y = cc32[3 * j + 1] + (t / 3) % 3 - 1, z = cc32[3 * j + 2] + t % 3 - 1;
      n32[size_t(j) * 27 + t] = (x < 0 || y < 0 || z < 0 || x >= 32 || y >= 32 || z >= 32) ? -1 : v32[(x * 32 + y) * 32 + z];
    }
  // 자리 묻기(APE): 축마다 [sin(c·f) 170, cos(c·f) 170], f = 1/1e4^(k/170), 남는 4 칸 0
  std::vector<float> pe(size_t(M) * 1024, 0.f);
  for (int j = 0; j < M; j++)
    for (int a = 0; a < 3; a++)
      for (int k = 0; k < 170; k++) {
        const double f = 1.0 / std::pow(10000.0, double(k) / 170), v = cc32[3 * j + a] * f;
        pe[size_t(j) * 1024 + a * 340 + k] = float(std::sin(v));
        pe[size_t(j) * 1024 + a * 340 + 170 + k] = float(std::cos(v));
      }
  if (cap == 0) reserve(N, s);  // 시험 도구 편의: 처음 한 번
  PAM_CHECK(N <= cap, "slat 칸 %d > 예약 %d", N, cap);
  auto up = [&](Tensor& t, const void* p, Shape sh, DType dt) {
    PAM_CUDA(cudaMemcpyAsync(t.data(), p, size_t(sh.numel()) * pam::dtype_size(dt), cudaMemcpyHostToDevice, s.get()));
  };
  up(c64, co.data(), Shape{N, 3}, DType::I32);
  up(c32, cc32.data(), Shape{M, 3}, DType::I32);
  up(nbr64, n64.data(), Shape{N, 27}, DType::I32);
  up(nbr32, n32.data(), Shape{M, 27}, DType::I32);
  up(parent, par.data(), Shape{N}, DType::I32);
  up(cnt, cntv.data(), Shape{M}, DType::F32);
  up(pos32, pe.data(), Shape{M, 1024}, DType::F32);
  // 되살림 합성곱용: 64³ 이웃 → 부모 32³ 행
  std::vector<int> np(size_t(N) * 27);
  for (size_t k = 0; k < np.size(); k++) np[k] = n64[k] < 0 ? -1 : par[n64[k]];
  up(nbr64p, np.data(), Shape{N, 27}, DType::I32);
  s.sync();
}

void SlatFlow::Res::load(const W& w, const std::string& p) {
  n1g = w.f(p + ".norm1.weight"), n1b = w.f(p + ".norm1.bias");
  emb.load(w, p + ".emb_layers.1");
  c1.load_sparse(w, p + ".conv1.conv"), c2.load_sparse(w, p + ".conv2.conv");
  cin = c1.cin, cout = c1.cout;
  has_skip = w.has(p + ".skip_connection.weight");
  if (has_skip) skip.load(w, p + ".skip_connection");
}

SlatFlow::SlatFlow(const W& w, int max_n, int n_cond, bool resident, Stream& s) : maxn_(max_n), ncond_(n_cond) {
  t1_.load(w, "t_embedder.mlp.0"), t2_.load(w, "t_embedder.mlp.2");
  in_.load(w, "input_layer"), out_.load(w, "out_layer");
  inb_[0].load(w, "input_blocks.0"), inb_[1].load(w, "input_blocks.1");
  outb_[0].load(w, "out_blocks.0"), outb_[1].load(w, "out_blocks.1");
  bl_.resize(L);
  for (int l = 0; l < L; l++) {
    const W b = w.sub("blocks." + std::to_string(l) + ".");
    Block& k = bl_[l];
    k.ada.load_packed(b, "adaLN_modulation.1", pack_, l);
    k.qkv.load_packed(b, "self_attn.to_qkv", pack_, l), k.out.load_packed(b, "self_attn.to_out", pack_, l);
    k.qg = b.f("self_attn.q_rms_norm.gamma"), k.kg = b.f("self_attn.k_rms_norm.gamma");
    k.n2g = b.f("norm2.weight"), k.n2b = b.f("norm2.bias");
    k.cq.load_packed(b, "cross_attn.to_q", pack_, l), k.ckv.load_packed(b, "cross_attn.to_kv", pack_, l);
    k.cout.load_packed(b, "cross_attn.to_out", pack_, l);
    k.fc1.load_packed(b, "mlp.mlp.0", pack_, l), k.fc2.load_packed(b, "mlp.mlp.2", pack_, l);
    auto kvb = b.host("cross_attn.to_kv.bias");
    auto ow = b.host("cross_attn.to_out.weight");
    auto ob = b.host("cross_attn.to_out.bias");
    std::vector<float> u(C);
    for (int o = 0; o < C; o++) {
      double a = ob[o];
      for (int i = 0; i < C; i++) a += double(ow[size_t(o) * C + i]) * kvb[C + i];
      u[o] = float(a);
    }
    k.uncond_cross = Tensor::empty(Shape{C}, DType::F32, s);
    k.uncond_cross.upload(u.data(), s);
  }
  pack_.finish(resident, s);
  temb_ = Tensor::empty(Shape{256}, DType::F16, s);
  tf_ = Tensor::empty(Shape{C}, DType::F16, s);
  ta_ = Tensor::empty(Shape{2, C}, DType::F32, s);
  tsilu_ = Tensor::empty(Shape{C}, DType::F16, s);
  mod_ = Tensor::empty(Shape{L, 6 * C}, DType::F32, s);
  emb_ = Tensor::empty(Shape{4, 2 * C}, DType::F32, s);
  kv_ = Tensor::empty(Shape{ncond_, 2 * C}, DType::F16, s);
  ens_ = &s;
  ensure(max_n);
}

void SlatFlow::release() {
  for (Tensor* t : {&in16_, &x64_, &a64_, &b64_, &skip0_, &cat64_, &pool_, &x32_, &h32_, &cat32_, &up_, &qkv_, &att_, &q_, &mlp_}) *t = Tensor();
  cap_ = 0;
}

void SlatFlow::ensure(int N) {
  if (N <= cap_) return;
  Stream& s = *ens_;
  // 모두 잡은 뒤에만 바꿈(중간에 실패하면 예외, 기존 버퍼 · cap_ 그대로)
  Tensor t[15];
  const Shape sh[15] = {Shape{N, 8},      Shape{N, IO},     Shape{N, IO},     Shape{N, IO},     Shape{N, IO},
                        Shape{N, 2 * IO}, Shape{N, IO},     Shape{N, C},      Shape{N, C},      Shape{N, 2 * C},
                        Shape{N, 2 * C},  Shape{N, 3 * C},  Shape{N, C},      Shape{N, C},      Shape{N, 4 * C}};
  for (int i = 0; i < 15; i++) t[i] = Tensor::empty(sh[i], i == 6 ? DType::F32 : DType::F16, s);
  Tensor* dst[15] = {&in16_, &x64_, &a64_, &b64_, &skip0_, &cat64_, &pool_, &x32_, &h32_, &cat32_, &up_, &qkv_, &att_, &q_, &mlp_};
  for (int i = 0; i < 15; i++) *dst[i] = std::move(t[i]);
  cap_ = N;
}

void SlatFlow::forward(const SlatGeom& g, const float* x, float t, bool uncond, const __half* cond, float* v, cudaStream_t st) {
  const int N = g.N, M = g.M;
  PAM_CHECK(N <= cap_, "slat 칸 %d > 예약 %d", N, cap_);
  {
    auto e = tsin(t);
    std::vector<uint16_t> h(256);
    for (int i = 0; i < 256; i++) h[i] = pam::f32_to_f16(e[i]);
    PAM_CUDA(cudaMemcpyAsync(temb_.data(), h.data(), 512, cudaMemcpyHostToDevice, st));
    t1_(H(temb_), 256, H(tf_), C, 1, st, ops::Act::Silu);
    t2_(H(tf_), C, F(ta_), C, 1, st, ops::Act::None, nullptr, true);
    silu_f32(F(ta_), F(ta_) + C, C, st);
    f32_to_f16(F(ta_) + C, H(tsilu_), C, st);
    const Res* rs[4] = {&inb_[0], &inb_[1], &outb_[0], &outb_[1]};
    for (int k = 0; k < 4; k++) rs[k]->emb(H(tsilu_), C, F(emb_) + k * 2 * C, 2 * C, 1, st, ops::Act::None, nullptr, true);
  }
  const float* emb = F(emb_);
  const int* n64 = I(g.nbr64);
  const int* n32 = I(g.nbr32);
  const int* par = I(g.parent);
  // 입력
  f32_to_f16(x, H(in16_), int64_t(N) * 8, st);
  in_(H(in16_), 8, H(x64_), IO, N, st);
  // 입력 잔차 0 (64³, 128 → 128)
  {
    const Res& r = inb_[0];
    modln(H(x64_), IO, H(a64_), IO, N, IO, F(r.n1g), F(r.n1b), nullptr, 0, 0, 0, 1, 1e-6f, st);
    ops::act(H(a64_), int64_t(N) * IO, ops::Act::Silu, st);
    r.c1(H(a64_), n64, N, H(b64_), st);
    modln(H(b64_), IO, H(a64_), IO, N, IO, nullptr, nullptr, emb, 0, IO, 0, INT_MAX, 1e-6f, st);
    ops::act(H(a64_), int64_t(N) * IO, ops::Act::Silu, st);
    r.c2(H(a64_), n64, N, H(skip0_), st, H(x64_));  // skip0 = h0
    dbg_dump("in0", skip0_.data(), int64_t(N) * IO, st);
  }
  // 입력 잔차 1: 평균 줄임 32³ → (128 → 1024)
  {
    const Res& r = inb_[1];
    PAM_CUDA(cudaMemsetAsync(pool_.data(), 0, size_t(M) * IO * 4, st));
    const int64_t tt = int64_t(N) * IO;
    k_pool<<<nblk(tt), 256, 0, st>>>(H(skip0_), par, F(g.cnt), F(pool_), IO, tt);
    f32_to_f16(F(pool_), H(a64_), int64_t(M) * IO, st);  // a64 = 줄인 x [M,128]
    modln(H(a64_), IO, H(b64_), IO, M, IO, F(r.n1g), F(r.n1b), nullptr, 0, 0, 0, 1, 1e-6f, st);
    ops::act(H(b64_), int64_t(M) * IO, ops::Act::Silu, st);
    r.c1(H(b64_), n32, M, H(h32_), st);
    modln(H(h32_), C, H(q_), C, M, C, nullptr, nullptr, emb + 2 * C, 0, C, 0, INT_MAX, 1e-6f, st);
    ops::act(H(q_), int64_t(M) * C, ops::Act::Silu, st);
    r.skip(H(a64_), IO, H(x32_), C, M, st);
    r.c2(H(q_), n32, M, H(x32_), st, H(x32_));  // x32 = skip1 = h1
    dbg_dump("in1", x32_.data(), int64_t(M) * C, st);
  }
  // 자리 묻기 → h (cat32 의 앞 절반), 건너뜀 1 은 cat32 뒤 절반
  copy_rows(H(x32_), C, H(cat32_) + C, 2 * C, M, C, st);
  __half* h = H(h32_);
  copy_rows(H(x32_), C, h, C, M, C, st);
  {  // h += pos32 (F32 [M,C])
    // add_table 의 주기 = M(표 전체)
    add_table(h, C, F(g.pos32), M, C, M, st);
  }
  const float sc = 1.f / 8.f;
  if (cond != cond_seen_) cond_seen_ = cond, kv_valid_ = false;
  bool used_cond = false;
  pack_.begin(st);
  for (int l = 0; l < L; l++) {
    Block& k = bl_[l];
    pack_.use(l, st);
    k.ada(H(tsilu_), C, F(mod_) + int64_t(l) * 6 * C, 6 * C, 1, st, ops::Act::None, nullptr, true);
    const float* m = F(mod_) + int64_t(l) * 6 * C;
    modln(h, C, H(q_), C, M, C, nullptr, nullptr, m, 0, 0, C, INT_MAX, 1e-6f, st);
    k.qkv(H(q_), C, H(qkv_), 3 * C, M, st);
    head_rms(H(qkv_), 3 * C, M, Hh, D, F(k.qg), st);
    head_rms(H(qkv_) + C, 3 * C, M, Hh, D, F(k.kg), st);
    ops::Strides sq{0, D, 3 * C}, so{0, D, C};
    attn(H(qkv_), sq, H(qkv_) + C, sq, H(qkv_) + 2 * C, sq, H(att_), so, 1, Hh, M, M, D, sc, nullptr, st);
    k.out(H(att_), C, h, C, M, st, ops::Act::None, h, false, m + 2 * C);
    if (uncond) {
      add_row(h, C, F(k.uncond_cross), M, C, st);
    } else {
      used_cond = true;
      modln(h, C, H(q_), C, M, C, F(k.n2g), F(k.n2b), nullptr, 0, 0, 0, 1, 1e-6f, st);
      k.cq(H(q_), C, H(att_), C, M, st);
      const __half* kv = H(kv_);
      if (kvc_) {
        kv = kvc_ + int64_t(l) * ncond_ * 2 * C;
        if (!kv_valid_) k.ckv(cond, C, kvc_ + int64_t(l) * ncond_ * 2 * C, 2 * C, ncond_, st);
      } else {
        k.ckv(cond, C, H(kv_), 2 * C, ncond_, st);
      }
      ops::Strides sq2{0, D, C}, sk{0, D, 2 * C};
      attn(H(att_), sq2, kv, sk, kv + C, sk, H(q_), sq2, 1, Hh, M, ncond_, D, sc, nullptr, st);
      k.cout(H(q_), C, h, C, M, st, ops::Act::None, h);
    }
    modln(h, C, H(q_), C, M, C, nullptr, nullptr, m, 0, 3 * C, 4 * C, INT_MAX, 1e-6f, st);
    k.fc1(H(q_), C, H(mlp_), 4 * C, M, st, ops::Act::GeluTanh);
    k.fc2(H(mlp_), 4 * C, h, C, M, st, ops::Act::None, h, false, m + 5 * C);
    pack_.done(l, st);
  }
  dbg_dump("blocks", h, int64_t(M) * C, st);
  if (used_cond && kvc_) kv_valid_ = true;
  // 출력 잔차 0: x = 되살림(cat(h, skip1)) [N, 2048] → (2048 → 128). 32³ 에서 LN · silu 하고 부모 이웃 표로 모음
  copy_rows(h, C, H(cat32_), 2 * C, M, C, st);
  {
    const Res& r = outb_[0];
    modln(H(cat32_), 2 * C, H(up_), 2 * C, M, 2 * C, F(r.n1g), F(r.n1b), nullptr, 0, 0, 0, 1, 1e-6f, st);
    ops::act(H(up_), int64_t(M) * 2 * C, ops::Act::Silu, st);
    r.c1(H(up_), I(g.nbr64p), N, H(b64_), st);
    modln(H(b64_), IO, H(a64_), IO, N, IO, nullptr, nullptr, emb + 4 * C, 0, IO, 0, INT_MAX, 1e-6f, st);
    ops::act(H(a64_), int64_t(N) * IO, ops::Act::Silu, st);
    r.skip(H(cat32_), 2 * C, H(q_), IO, M, st);  // skip 을 32³ 에서 계산
    r.c2(H(a64_), n64, N, H(cat64_), st);        // cat64 앞 128 = h
    // cat64 는 행 간격 256 이어야 함 → 따로 씀
    const int64_t tt = int64_t(N) * IO;
    k_add_gather<<<nblk(tt), 256, 0, st>>>(H(cat64_), IO, H(q_), IO, par, IO, tt);
    copy_rows(H(cat64_), IO, H(x64_), IO, N, IO, st);  // x64 = 출력 잔차 0 결과
    dbg_dump("out0", x64_.data(), int64_t(N) * IO, st);
  }
  // 출력 잔차 1: cat(h, skip0) [N, 256] → 128
  copy_rows(H(x64_), IO, H(cat64_), 2 * IO, N, IO, st);
  copy_rows(H(skip0_), IO, H(cat64_) + IO, 2 * IO, N, IO, st);
  {
    const Res& r = outb_[1];
    modln(H(cat64_), 2 * IO, H(up_), 2 * IO, N, 2 * IO, F(r.n1g), F(r.n1b), nullptr, 0, 0, 0, 1, 1e-6f, st);
    ops::act(H(up_), int64_t(N) * 2 * IO, ops::Act::Silu, st);
    r.c1(H(up_), n64, N, H(b64_), st);
    modln(H(b64_), IO, H(a64_), IO, N, IO, nullptr, nullptr, emb + 6 * C, 0, IO, 0, INT_MAX, 1e-6f, st);
    ops::act(H(a64_), int64_t(N) * IO, ops::Act::Silu, st);
    r.skip(H(cat64_), 2 * IO, H(x64_), IO, N, st);
    r.c2(H(a64_), n64, N, H(x64_), st, H(x64_));
  }
  // 출력: LN(아핀 없음, 1e-5) → 8
  modln(H(x64_), IO, H(a64_), IO, N, IO, nullptr, nullptr, nullptr, 0, 0, 0, 1, 1e-5f, st);
  out_(H(a64_), IO, v, 8, N, st, ops::Act::None, nullptr, true);
}

void SlatFlow::set_kv_cache(__half* buf) {
  kvc_ = buf;
  kv_valid_ = false;
  cond_seen_ = nullptr;
}

}  // namespace s3dnn
