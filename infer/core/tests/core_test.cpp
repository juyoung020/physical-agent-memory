// core 확인: safetensors 왕복 · TRT 층(linear · layernorm · attention · rope) 대 CPU 기준 · 커널
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>

#include "pam/frame.hpp"
#include "pam/kernels.cuh"
#include "pam/parity.hpp"
#include "pam/ops.hpp"
#include "pam/safetensors.hpp"

using namespace pam;

static void write_st(const std::string& p, const std::map<std::string, std::pair<std::vector<int64_t>, std::vector<float>>>& t) {
  std::string h = "{";
  size_t off = 0;
  std::string body;
  bool first = true;
  for (auto& [k, v] : t) {
    if (!first) h += ",";
    first = false;
    h += "\"" + k + "\":{\"dtype\":\"F32\",\"shape\":[";
    for (size_t i = 0; i < v.first.size(); ++i) h += (i ? "," : "") + std::to_string(v.first[i]);
    h += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + v.second.size() * 4) + "]}";
    body.append(reinterpret_cast<const char*>(v.second.data()), v.second.size() * 4);
    off += v.second.size() * 4;
  }
  h += "}";
  while (h.size() % 8) h += ' ';
  std::ofstream f(p, std::ios::binary);
  uint64_t hl = h.size();
  f.write(reinterpret_cast<const char*>(&hl), 8);
  f.write(h.data(), h.size());
  f.write(body.data(), body.size());
}

int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);
  std::mt19937 rng(1);
  std::normal_distribution<float> nd(0, 1);
  auto rnd = [&](size_t n) {
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng);
    return v;
  };
  const int N = 50, C = 64, H = 4, D = C / H;
  auto W = rnd(C * C), b = rnd(C), g = rnd(C), bb = rnd(C), X = rnd(N * C);
  const std::string p = "/tmp/pam_core_test.safetensors";
  write_st(p, {{"l.weight", {{C, C}, W}}, {"l.bias", {{C}, b}}, {"n.weight", {{C}, g}}, {"n.bias", {{C}, bb}}});
  auto st = SafeTensors::open(p);
  PAM_CHECK(st.at("l.weight").shape == (Shape{C, C}), "shape");
  auto w2 = st.to_f32("l.weight");
  PAM_CHECK(w2 == W, "safetensors round trip");
  printf("safetensors: ok (%zu tensors)\n", st.names().size());

  // CPU 기준: y = LN(x·Wᵀ + b), 머리 H 로 나눠 RoPE 후 자기 주의
  std::vector<float> y(N * C);
  for (int i = 0; i < N; ++i)
    for (int o = 0; o < C; ++o) {
      double s = b[o];
      for (int k = 0; k < C; ++k) s += X[i * C + k] * W[o * C + k];
      y[i * C + o] = float(s);
    }
  for (int i = 0; i < N; ++i) {
    double m = 0, v = 0;
    for (int k = 0; k < C; ++k) m += y[i * C + k];
    m /= C;
    for (int k = 0; k < C; ++k) v += (y[i * C + k] - m) * (y[i * C + k] - m);
    v /= C;
    for (int k = 0; k < C; ++k) y[i * C + k] = float((y[i * C + k] - m) / std::sqrt(v + 1e-6) * g[k] + bb[k]);
  }
  auto rt = rope_table_1d(N, D, 10000.f);
  std::vector<float> q(H * N * D);  // [H, N, D]
  for (int h = 0; h < H; ++h)
    for (int i = 0; i < N; ++i)
      for (int d = 0; d < D; ++d) q[(h * N + i) * D + d] = y[i * C + h * D + d];
  for (int h = 0; h < H; ++h)
    for (int i = 0; i < N; ++i)
      for (int k = 0; k < D / 2; ++k) {
        float c = rt[i * D / 2 + k], s = rt[N * D / 2 + i * D / 2 + k];
        float& a = q[(h * N + i) * D + k];
        float& bq = q[(h * N + i) * D + k + D / 2];
        float a0 = a, b0 = bq;
        a = a0 * c - b0 * s;
        bq = b0 * c + a0 * s;
      }
  std::vector<float> ref(H * N * D);
  const float sc = 1.f / std::sqrt(float(D));
  for (int h = 0; h < H; ++h)
    for (int i = 0; i < N; ++i) {
      std::vector<double> e(N);
      double mx = -1e30, sum = 0;
      for (int j = 0; j < N; ++j) {
        double s = 0;
        for (int d = 0; d < D; ++d) s += q[(h * N + i) * D + d] * q[(h * N + j) * D + d];
        e[j] = s * sc;
        mx = std::max(mx, e[j]);
      }
      for (int j = 0; j < N; ++j) sum += (e[j] = std::exp(e[j] - mx));
      for (int d = 0; d < D; ++d) {
        double a = 0;
        for (int j = 0; j < N; ++j) a += e[j] * q[(h * N + j) * D + d];
        ref[(h * N + i) * D + d] = float(a / sum);
      }
    }

  // 직접 연산(F16): linear(gemm) → LN → 머리 나눔 → RoPE → flash 주의 — CPU 기준과 비교, 그리고 CUDA 그래프로 다시
  {
    Stream s;
    ops::Weights w{&st, &s};
    Tensor Wd = w.h("l.weight"), bd = w.f("l.bias"), gd = w.f("n.weight"), bnd = w.f("n.bias");
    std::vector<__half> xh(N * C);
    for (int i = 0; i < N * C; ++i) xh[i] = __float2half(X[i]);
    Tensor xd = Tensor::empty(Shape{N, C}, DType::F16, s), yd = Tensor::empty(Shape{N, C}, DType::F16, s), zd = Tensor::empty(Shape{N, C}, DType::F16, s);
    Tensor q4 = Tensor::empty(Shape{1, H, N, D}, DType::F16, s), od = Tensor::empty(Shape{1, H, N, D}, DType::F16, s);
    Tensor cs = Tensor::empty(Shape{2, N, D / 2}, DType::F32, s);
    cs.upload(rt.data(), s);
    xd.upload(xh.data(), s);
    auto h = [](const Tensor& t) { return static_cast<__half*>(t.data()); };
    auto f = [](const Tensor& t) { return static_cast<float*>(t.data()); };
    auto run = [&] {
      ops::gemm(h(xd), C, h(Wd), f(bd), yd.data(), C, false, nullptr, N, C, C, ops::Act::None, s.get());
      ops::layernorm(h(yd), nullptr, nullptr, f(gd), f(bnd), h(zd), N, C, 1e-6f, false, s.get());
      // [N, H·D] 을 그대로 두고 간격판 주의(머리 h 의 원소 (n,d) = n·C + h·D + d), RoPE 도 제자리
      ops::rope(h(zd), C, N, H, D, f(cs), f(cs) + N * D / 2, false, 0, s.get());
      ops::Strides st{int64_t(N) * C, D, C}, so{int64_t(H) * N * D, int64_t(N) * D, D};
      ops::attention_strided(h(zd), st, h(zd), st, h(zd), st, h(od), so, 1, H, N, N, D, sc, nullptr, s.get());
    };
    Graph gr;
    prof().begin(s.get());
    for (int k = 0; k < 3; ++k) gr.run("t", s, run);
    auto pr = prof().end(s.get());
    std::vector<__half> oh(H * N * D);
    od.download(oh.data(), s);
    s.sync();
    std::vector<float> got(H * N * D);
    for (size_t i = 0; i < got.size(); ++i) got[i] = __half2float(oh[i]);
    Diff d = compare(got, ref);
    printf("ops f16: gemm+layernorm+rope+flash attention max|d| %.2e cos %.7f (3 runs, %d launches counted, gpu %.3f ms)\n", d.max_abs, d.cos, pr.launches, pr.gpu_ms);
    PAM_CHECK(d.cos > 0.9999, "ops mismatch");
    // 큰 GEMM 속도(PE-L MLP 크기: 577×1024 · 4096×1024)
    const int M2 = 577, K2 = 1024, N2 = 4096;
    Tensor a2 = Tensor::empty(Shape{M2, K2}, DType::F16, s), w2 = Tensor::empty(Shape{N2, K2}, DType::F16, s), c2 = Tensor::empty(Shape{M2, N2}, DType::F16, s);
    cudaMemsetAsync(a2.data(), 0, a2.bytes(), s.get());
    cudaMemsetAsync(w2.data(), 0, w2.bytes(), s.get());
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0, s.get());
    for (int k = 0; k < 20; ++k) ops::gemm(h(a2), K2, h(w2), nullptr, c2.data(), N2, false, nullptr, M2, N2, K2, ops::Act::Gelu, s.get());
    cudaEventRecord(e1, s.get());
    cudaEventSynchronize(e1);
    float ms;
    cudaEventElapsedTime(&ms, e0, e1);
    printf("gemm 577x4096x1024 +gelu: %.3f ms, %.1f TFLOPS\n", ms / 20, 2.0 * M2 * N2 * K2 / (ms / 20 * 1e-3) / 1e12);
  }
  // 커널: 기준 주의 · RoPE
  {
    Stream s;
    Tensor qd = Tensor::empty(Shape{1, H, N, D}, DType::F32, s), od = Tensor::empty(Shape{1, H, N, D}, DType::F32, s);
    std::vector<float> q0(H * N * D);
    for (int h = 0; h < H; ++h)
      for (int i = 0; i < N; ++i)
        for (int d = 0; d < D; ++d) q0[(h * N + i) * D + d] = y[i * C + h * D + d];
    qd.upload(q0.data(), s);
    Tensor cd = Tensor::empty(Shape{2, N, D / 2}, DType::F32, s);
    cd.upload(rt.data(), s);
    rope_apply(static_cast<float*>(qd.data()), static_cast<float*>(cd.data()), static_cast<float*>(cd.data()) + N * D / 2, 1, H, N, D, false, s.get());
    attention_ref(static_cast<float*>(qd.data()), static_cast<float*>(qd.data()), static_cast<float*>(qd.data()), static_cast<float*>(od.data()), 1, H, N, N, D, sc, s.get());
    std::vector<float> got(H * N * D);
    od.download(got.data(), s);
    s.sync();
    Diff d = compare(got, ref);
    printf("kernels: rope+attention_ref max|d| %.2e cos %.7f\n", d.max_abs, d.cos);
    PAM_CHECK(d.max_abs < 1e-3, "kernel mismatch");
  }
  // 프레임: JPEG(있으면) → 장치 RGB, 측정
  {
    const char* jp = "/home/juyoung/skillarm/vla/data/real_demo/eraser_1123/ep_000003/rgb_0080.jpg";
    std::ifstream f(jp, std::ios::binary);
    if (f) {
      std::vector<uint8_t> b((std::istreambuf_iterator<char>(f)), {});
      Stream s;
      prof().begin(s.get());
      auto fr = frame_from_jpeg(b.data(), b.size());
      fr->wait_on(s.get());
      std::vector<uint8_t> px(3);
      Tensor one = Tensor::view(static_cast<uint8_t*>(fr->rgb.data()) + (size_t(240) * fr->w + 320) * 3, Shape{3}, DType::U8);
      one.download(px.data(), s);
      auto r = prof().end(s.get());
      printf("frame: %dx%d jpeg %zu B, center rgb %d %d %d, h2d %lld d2h %lld, gpu %.2f ms wall %.2f ms\n", fr->w, fr->h, b.size(), px[0], px[1], px[2], r.h2d, r.d2h, r.gpu_ms, r.wall_ms);
    }
  }
  printf("core_test: all ok, GPU memory in use %zu bytes\n", memory_in_use());
  return 0;
}
