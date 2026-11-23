// SLAT 메쉬 복호기(창 주의 변환기 + 나누기 합성곱)
#include <algorithm>
#include <cmath>
#include <map>
#include <cstdio>
#include <cstdlib>

#include "meshdec.cuh"

namespace s3dnn {

namespace {
// 창 주의: 조각 = (창 시작, 길이, 질의 시작) · 머리. 스레드 하나 = 질의 하나, 키 · 값 64 개씩 공유 메모리
// 토큰 순서 ord(창마다 이어짐), qkv [N, 3C] 원래 순서
__global__ void __launch_bounds__(64) k_win_attn(const __half* qkv, const int* ord, const int4* tiles, int C, float scale, __half* out) {
  constexpr int Dd = 64, T = 64;
  __shared__ __half Ks[T][Dd];
  __shared__ __half Vs[T][Dd];
  const int4 tl = tiles[blockIdx.x];  // x = 창 시작, y = 길이, z = 질의 시작(창 안)
  const int h = blockIdx.y;
  const int qi = tl.z + threadIdx.x;
  const bool live = qi < tl.y;
  float qr[Dd], acc[Dd];
  int tok = 0;
  if (live) {
    tok = ord[tl.x + qi];
    const __half* qp = qkv + int64_t(tok) * 3 * C + h * Dd;
    for (int d = 0; d < Dd; d++) qr[d] = __half2float(qp[d]) * scale, acc[d] = 0.f;
  }
  float m = -1e30f, l = 0.f;
  for (int j0 = 0; j0 < tl.y; j0 += T) {
    const int nt = min(T, tl.y - j0);
    for (int e = threadIdx.x; e < T * Dd / 8; e += T) {
      const int r = e / (Dd / 8), c = (e % (Dd / 8)) * 8;
      uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
      if (r < nt) {
        const int kt = ord[tl.x + j0 + r];
        kv = *reinterpret_cast<const uint4*>(qkv + int64_t(kt) * 3 * C + C + h * Dd + c);
        vv = *reinterpret_cast<const uint4*>(qkv + int64_t(kt) * 3 * C + 2 * C + h * Dd + c);
      }
      *reinterpret_cast<uint4*>(&Ks[r][c]) = kv;
      *reinterpret_cast<uint4*>(&Vs[r][c]) = vv;
    }
    __syncthreads();
    if (live) {
      for (int j = 0; j < nt; j++) {
        float s = 0.f;
#pragma unroll
        for (int d = 0; d < Dd; d += 2) {
          const float2 kk = __half22float2(*reinterpret_cast<const __half2*>(&Ks[j][d]));
          s += qr[d] * kk.x + qr[d + 1] * kk.y;
        }
        const float mn = fmaxf(m, s), c = __expf(m - mn), p = __expf(s - mn);
        l = l * c + p;
#pragma unroll
        for (int d = 0; d < Dd; d += 2) {
          const float2 vv = __half22float2(*reinterpret_cast<const __half2*>(&Vs[j][d]));
          acc[d] = acc[d] * c + p * vv.x;
          acc[d + 1] = acc[d + 1] * c + p * vv.y;
        }
        m = mn;
      }
    }
    __syncthreads();
  }
  if (live) {
    __half* op = out + int64_t(tok) * C + h * Dd;
    const float inv = 1.f / l;
    for (int d = 0; d < Dd; d++) op[d] = __float2half(acc[d] * inv);
  }
}
// 그룹 정규화 통계: 그룹 32 개, 그룹마다 (합, 제곱합) double
__global__ void k_gn_stat(const __half* x, int N, int Cc, double* st) {
  __shared__ double sh[32][2];
  if (threadIdx.x < 32) sh[threadIdx.x][0] = sh[threadIdx.x][1] = 0.0;
  __syncthreads();
  const int gs = Cc / 32;
  const int64_t total = int64_t(N) * Cc;
  for (int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; i < total; i += int64_t(gridDim.x) * blockDim.x) {
    const int c = int(i % Cc), g = c / gs;
    const double v = __half2float(x[i]);
    atomicAdd(&sh[g][0], v);
    atomicAdd(&sh[g][1], v * v);
  }
  __syncthreads();
  if (threadIdx.x < 32) atomicAdd(&st[2 * threadIdx.x], sh[threadIdx.x][0]), atomicAdd(&st[2 * threadIdx.x + 1], sh[threadIdx.x][1]);
}
__global__ void k_gn_apply(const __half* x, int N, int Cc, const double* st, const float* g, const float* b, __half* y, int64_t total) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= total) return;
  const int c = int(i % Cc), gi = c / (Cc / 32);
  const double n = double(N) * (Cc / 32);
  const double mean = st[2 * gi] / n, var = st[2 * gi + 1] / n - mean * mean;
  float v = float((__half2float(x[i]) - mean) / sqrt(var + 1e-5)) * g[c] + b[c];
  v = v / (1.f + __expf(-v));
  y[i] = __float2half(v);
}
// 부모 행으로 바꾼 이웃: np[i] = nb[i] < 0 ? -1 : nb[i] / 8
__global__ void k_parent_nbr(const int* nb, int* np, int64_t total) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i < total) np[i] = nb[i] < 0 ? -1 : nb[i] / 8;
}
// y[c, :] += s[c / 8, :]
__global__ void k_add_parent(__half* y, const __half* s, int Cc, int64_t total) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= total) return;
  const int c = int(i % Cc);
  const int64_t r = i / Cc;
  y[i] = __float2half(__half2float(y[i]) + __half2float(s[(r / 8) * Cc + c]));
}
}  // namespace

MeshDec::MeshDec(const W& w, int max_n64, Stream& s) : ens_(&s), maxn_(max_n64) {
  in_.load(w, "input_layer"), outl_.load(w, "out_layer");
  bl_.resize(L);
  for (int l = 0; l < L; l++) {
    const W b = w.sub("blocks." + std::to_string(l) + ".");
    bl_[l].qkv.load(b, "attn.to_qkv"), bl_[l].out.load(b, "attn.to_out");
    bl_[l].fc1.load(b, "mlp.mlp.0"), bl_[l].fc2.load(b, "mlp.mlp.2");
  }
  for (int k = 0; k < 2; k++) {
    const W u = w.sub("upsample." + std::to_string(k) + ".");
    Up& up = up_[k];
    up.ag = u.f("act_layers.0.weight"), up.ab = u.f("act_layers.0.bias");
    up.g2 = u.f("out_layers.1.weight"), up.b2 = u.f("out_layers.1.bias");
    up.c1.load_sparse(u, "out_layers.0.conv"), up.c2.load_sparse(u, "out_layers.3.conv");
    {  // spconv 1×1: features @ weight.view(in, out) — 메모리를 [in, out] 으로 읽어 [out, in] 으로
      auto v = u.host("skip_connection.conv.weight");
      Shape sh = u.shape("skip_connection.conv.weight");
      const int co = int(sh.d[0]), ci = int(sh.numel() / sh.d[0]);
      std::vector<uint16_t> h(v.size());
      for (int o = 0; o < co; o++)
        for (int i = 0; i < ci; i++) h[size_t(o) * ci + i] = pam::f32_to_f16(v[size_t(i) * co + o]);
      up.skip.w = Tensor::empty(Shape{co, ci}, DType::F16, s);
      up.skip.w.upload(h.data(), s);
      s.sync();
      up.skip.wp = H(up.skip.w);
      up.skip.in = ci, up.skip.out = co, up.skip.kpad = ci;
      up.skip.b = u.f("skip_connection.conv.bias");
    }
    up.cin = up.c1.cin, up.cout = up.c1.cout;
  }
  ensure(max_n64, s);
}

void MeshDec::release() {
  for (Tensor* t : {&x_, &h_, &qkv_, &att_, &mlp_, &in16_, &pos_, &perm_, &win_off_, &big_a_, &big_b_, &big_c_, &nbr_, &coords_dev_, &out_}) *t = Tensor();
  cap_ = 0;
}

void MeshDec::ensure(int n, Stream& s) {
  if (n <= cap_) return;
  const int64_t N = n, N1 = N * 8, N2 = N * 64, BIG = std::max(N1 * 192, N2 * 96);
  // 모두 잡은 뒤에만 바꿈(중간에 실패하면 예외, 기존 버퍼 · cap_ 그대로)
  struct A { Tensor* dst; Shape sh; DType dt; };
  const A list[] = {{&x_, Shape{N, C}, DType::F16},        {&h_, Shape{N, C}, DType::F16},         {&qkv_, Shape{N, 3 * C}, DType::F16},
                    {&att_, Shape{N, C}, DType::F16},      {&mlp_, Shape{N, 4 * C}, DType::F16},   {&in16_, Shape{N, 8}, DType::F16},
                    {&pos_, Shape{N, C}, DType::F32},      {&gstat_, Shape{128}, DType::F32},      {&perm_, Shape{2 * N}, DType::I32},
                    {&win_off_, Shape{2 * N * 8}, DType::I32}, {&big_a_, Shape{BIG}, DType::F16},  {&big_b_, Shape{BIG}, DType::F16},
                    {&big_c_, Shape{BIG}, DType::F16},     {&nbr_, Shape{2 * N2 * 27}, DType::I32}, {&coords_dev_, Shape{N2 * 3}, DType::I32},
                    {&out_, Shape{N2, OUT}, DType::F32}};
  const int K = int(sizeof(list) / sizeof(list[0]));
  std::vector<Tensor> t(K + 1);
  for (int i = 0; i < K; i++) t[i] = Tensor::empty(list[i].sh, list[i].dt, s);
  if (!vol_.data()) {
    t[K] = Tensor::empty(Shape{int64_t(256) * 256 * 256}, DType::I32, s);
    PAM_CUDA(cudaMemsetAsync(t[K].data(), 0xff, t[K].bytes(), s.get()));
    vol_ = std::move(t[K]);
  }
  for (int i = 0; i < K; i++) *list[i].dst = std::move(t[i]);
  cap_ = n;
}

void MeshDec::group_norm_silu(const __half* x, int N, int Cc, const float* g, const float* b, __half* y, cudaStream_t st) {
  PAM_CUDA(cudaMemsetAsync(gstat_.data(), 0, 64 * sizeof(double), st));
  k_gn_stat<<<512, 256, 0, st>>>(x, N, Cc, reinterpret_cast<double*>(gstat_.data()));
  const int64_t t = int64_t(N) * Cc;
  k_gn_apply<<<nblk(t), 256, 0, st>>>(x, N, Cc, reinterpret_cast<const double*>(gstat_.data()), g, b, y, t);
}

void MeshDec::forward(const std::vector<int>& co, const float* feats, cudaStream_t st) {
  const int N = int(co.size() / 3);
  PAM_CHECK(N > 0 && N <= cap_, "메쉬 복호 칸 %d > 예약 %d", N, cap_);
  // 입력 + 자리 묻기(축마다 sin 128 · cos 128)
  {
    std::vector<float> pe(size_t(N) * C);
    for (int i = 0; i < N; i++)
      for (int a = 0; a < 3; a++)
        for (int k = 0; k < 128; k++) {
          const double f = 1.0 / std::pow(10000.0, double(k) / 128), v = co[3 * i + a] * f;
          pe[size_t(i) * C + a * 256 + k] = float(std::sin(v));
          pe[size_t(i) * C + a * 256 + 128 + k] = float(std::cos(v));
        }
    PAM_CUDA(cudaMemcpyAsync(pos_.data(), pe.data(), pe.size() * 4, cudaMemcpyHostToDevice, st));
    PAM_CUDA(cudaStreamSynchronize(st));
  }
  f32_to_f16(feats, H(in16_), int64_t(N) * 8, st);
  in_(H(in16_), 8, H(x_), C, N, st);
  add_table(H(x_), C, F(pos_), N, C, N, st);
  // 창 나누기 두 가지(밀기 0 · 4): 순서 · 조각 표
  std::vector<int> ord[2];
  std::vector<int4> tiles[2];
  for (int sh = 0; sh < 2; sh++) {
    const int shift = sh * 4;
    int mx[3] = {0, 0, 0};
    for (int i = 0; i < N; i++)
      for (int a = 0; a < 3; a++) mx[a] = std::max(mx[a], co[3 * i + a] + shift);
    const int nw[3] = {(mx[0] + 1 + 7) / 8, (mx[1] + 1 + 7) / 8, (mx[2] + 1 + 7) / 8};
    std::vector<std::pair<int64_t, int>> key(N);
    for (int i = 0; i < N; i++) {
      const int64_t wx = (co[3 * i] + shift) / 8, wy = (co[3 * i + 1] + shift) / 8, wz = (co[3 * i + 2] + shift) / 8;
      key[i] = {(wx * nw[1] + wy) * nw[2] + wz, i};
    }
    std::sort(key.begin(), key.end());
    for (int i = 0; i < N;) {
      int j = i;
      while (j < N && key[j].first == key[i].first) j++;
      for (int q = 0; q < j - i; q += 64) tiles[sh].push_back(make_int4(i, j - i, q, 0));
      i = j;
    }
    for (auto& k : key) ord[sh].push_back(k.second);
  }
  {
    std::vector<int> o(ord[0]);
    o.insert(o.end(), ord[1].begin(), ord[1].end());
    PAM_CUDA(cudaMemcpyAsync(perm_.data(), o.data(), o.size() * 4, cudaMemcpyHostToDevice, st));
    std::vector<int4> t(tiles[0]);
    t.insert(t.end(), tiles[1].begin(), tiles[1].end());
    PAM_CHECK(t.size() * 4 <= size_t(win_off_.shape().numel()), "창 조각 수 %zu", t.size());
    PAM_CUDA(cudaMemcpyAsync(win_off_.data(), t.data(), t.size() * 16, cudaMemcpyHostToDevice, st));
    PAM_CUDA(cudaStreamSynchronize(st));
  }
  const int nt0 = int(tiles[0].size()), nt1 = int(tiles[1].size());
  for (int l = 0; l < L; l++) {
    auto& b = bl_[l];
    const int sh = l % 2;
    modln(H(x_), C, H(h_), C, N, C, nullptr, nullptr, nullptr, 0, 0, 0, 1, 1e-6f, st);
    b.qkv(H(h_), C, H(qkv_), 3 * C, N, st);
    dim3 g(sh ? nt1 : nt0, Hh);
    k_win_attn<<<g, 64, 0, st>>>(H(qkv_), I(perm_) + sh * N, reinterpret_cast<const int4*>(win_off_.data()) + (sh ? nt0 : 0), C, 0.125f, H(att_));
    b.out(H(att_), C, H(x_), C, N, st, ops::Act::None, H(x_));
    modln(H(x_), C, H(h_), C, N, C, nullptr, nullptr, nullptr, 0, 0, 0, 1, 1e-6f, st);
    b.fc1(H(h_), C, H(mlp_), 4 * C, N, st, ops::Act::GeluTanh);
    b.fc2(H(mlp_), 4 * C, H(x_), C, N, st, ops::Act::None, H(x_));
  }
  dbg_dump("md_blocks", x_.data(), int64_t(N) * C, st);
  // 나누기 두 번: 자식 좌표(부모 i → 8i + j, j = (dx,dy,dz) z 가 가장 빠름)
  std::vector<int> cur(co), nxt;
  const int64_t N1 = int64_t(N) * 8, N2 = N1 * 8;
  const __half* X = H(x_);
  int n = N, res = 64;
  for (int k = 0; k < 2; k++) {
    Up& up = up_[k];
    nxt.resize(size_t(n) * 8 * 3);
    for (int i = 0; i < n; i++)
      for (int j = 0; j < 8; j++) {
        nxt[(size_t(i) * 8 + j) * 3 + 0] = cur[3 * i] * 2 + (j >> 2);
        nxt[(size_t(i) * 8 + j) * 3 + 1] = cur[3 * i + 1] * 2 + ((j >> 1) & 1);
        nxt[(size_t(i) * 8 + j) * 3 + 2] = cur[3 * i + 2] * 2 + (j & 1);
      }
    res *= 2;
    const int nc = n * 8;
    PAM_CUDA(cudaMemcpyAsync(coords_dev_.data(), nxt.data(), nxt.size() * 4, cudaMemcpyHostToDevice, st));
    int* nb = I(nbr_);
    int* nbp = I(nbr_) + int64_t(nc) * 27;
    sparse_index(I(coords_dev_), nc, res, I(vol_), st);
    sparse_nbr(I(coords_dev_), nc, res, I(vol_), nb, st);
    sparse_clear(I(coords_dev_), nc, res, I(vol_), st);
    const int64_t tn = int64_t(nc) * 27;
    k_parent_nbr<<<nblk(tn), 256, 0, st>>>(nb, nbp, tn);
    __half* S = k == 0 ? H(att_) : H(h_);           // 건너뜀(부모 해상도)
    __half* A = k == 0 ? H(h_) : H(big_b_);          // GN(X)
    up.skip(X, up.cin, S, up.cout, n, st);
    dbg_dump(k == 0 ? "md_s1" : "md_s2", S, int64_t(n) * up.cout, st);
    group_norm_silu(X, n, up.cin, F(up.ag), F(up.ab), A, st);
    dbg_dump(k == 0 ? "md_a1" : "md_a2", A, int64_t(n) * up.cin, st);
    // 첫 합성곱: 부모 행으로 바꾼 이웃 표
    __half* B1 = k == 0 ? H(big_b_) : H(big_c_);
    gconv(A, up.cin, nbp, 27, nc, H(up.c1.w), F(up.c1.b), up.cout, B1, up.cout, nullptr, st);
    dbg_dump(k == 0 ? "md_b1" : "md_b2", B1, int64_t(nc) * up.cout, st);
    __half* B2 = k == 0 ? H(big_c_) : H(big_b_);
    group_norm_silu(B1, nc, up.cout, F(up.g2), F(up.b2), B2, st);
    dbg_dump(k == 0 ? "md_c1" : "md_c2", B2, int64_t(nc) * up.cout, st);
    __half* Y = H(big_a_);
    gconv(B2, up.cout, nb, 27, nc, H(up.c2.w), F(up.c2.b), up.cout, Y, up.cout, nullptr, st);
    const int64_t ty = int64_t(nc) * up.cout;
    k_add_parent<<<nblk(ty), 256, 0, st>>>(Y, S, up.cout, ty);
    dbg_dump(k == 0 ? "md_11" : "md_12", Y, int64_t(nc) * up.cout, st);
    X = Y;
    n = nc;
    cur.swap(nxt);
    PAM_CUDA(cudaStreamSynchronize(st));  // nxt 호스트 버퍼 재사용 전
  }
  (void)N2;
  c256_ = cur;
  outl_(X, 96, F(out_), OUT, n, st, ops::Act::None, nullptr, true);
}

}  // namespace s3dnn
