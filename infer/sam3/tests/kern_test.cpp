// 직접 커널 단위 확인: GEMM · 합성곱 · 주의를 CPU 기준과 견줌
#include <cmath>
#include <cstdio>
#include <random>
#include <tuple>
#include <vector>

#include "kern.hpp"

using namespace sam3;

static std::vector<uint16_t> rnd(size_t n, std::mt19937& g, float s = 1.f) {
  std::normal_distribution<float> d(0.f, s);
  std::vector<uint16_t> v(n);
  for (auto& x : v) x = f2h(d(g));
  return v;
}
template <class T>
static T* up(const std::vector<T>& v) {
  T* d;
  cudaMalloc(&d, v.size() * sizeof(T));
  cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
  return d;
}
static void cmp(const char* n, const std::vector<float>& g, const std::vector<float>& r) {
  double mx = 0, gg = 0, rr = 0, gr = 0;
  for (size_t i = 0; i < g.size(); ++i) {
    mx = std::max(mx, std::fabs(double(g[i]) - r[i]));
    gg += double(g[i]) * g[i], rr += double(r[i]) * r[i], gr += double(g[i]) * r[i];
  }
  printf("%-28s cos %.7f max %.4g\n", n, gr / std::sqrt(gg * rr + 1e-30), mx);
}
int main() {
  std::mt19937 g(1);
  cudaStream_t s = 0;
  for (auto t : std::vector<std::tuple<int, int, int>>{{200, 136, 40}, {5184, 1024, 1568}, {300, 77, 256}, {1, 4, 256}}) {
    auto [M, N, K] = t;
    auto A = rnd(size_t(M) * K, g), B = rnd(size_t(N) * K, g);
    std::vector<float> bias(N);
    for (auto& b : bias) b = 0.1f;
    float* C;
    cudaMalloc(&C, size_t(M) * N * 4);
    Gemm gm{reinterpret_cast<__half*>(up(A)), K, 0, reinterpret_cast<__half*>(up(B)), K, 0, C, N, 0};
    gm.c_f32 = true;
    gm.bias = up(bias);
    gemm(s, M, N, K, 1, gm);
    std::vector<float> got(size_t(M) * N), ref(size_t(M) * N);
    cudaMemcpy(got.data(), C, got.size() * 4, cudaMemcpyDeviceToHost);
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < N; ++n) {
        double a = 0.1;
        for (int k = 0; k < K; ++k) a += double(h2f(A[size_t(m) * K + k])) * h2f(B[size_t(n) * K + k]);
        ref[size_t(m) * N + n] = float(a);
      }
    char nm[64];
    snprintf(nm, 64, "gemm %dx%dx%d", M, N, K);
    cmp(nm, got, ref);
  }
  // 주의: B=2,H=3,N=100/77,D=64 + bias, 인과
  for (int D : {16, 32, 64, 256}) {
    const int B = 2, H = 2, Nq = D <= 64 ? 2100 : 100, Nk = 77;
    auto q = rnd(size_t(B) * Nq * H * D, g), k = rnd(size_t(B) * Nk * H * D, g), v = rnd(size_t(B) * Nk * H * D, g);
    auto bias = rnd(size_t(B) * H * Nq * Nk, g);
    __half* o;
    cudaMalloc(&o, size_t(B) * Nq * H * D * 2);
    const float sc = 1.f / std::sqrt(float(D));
    for (int causal = 0; causal < 2; ++causal) {
      AttnP p = attn_tok(reinterpret_cast<__half*>(up(q)), H * D, int64_t(Nq) * H * D, reinterpret_cast<__half*>(up(k)), H * D,
                         int64_t(Nk) * H * D, reinterpret_cast<__half*>(up(v)), H * D, int64_t(Nk) * H * D, o, H * D, int64_t(Nq) * H * D, D, Nq,
                         Nk, sc);
      p.bias = reinterpret_cast<__half*>(up(bias));
      p.bb = int64_t(H) * Nq * Nk, p.bh = int64_t(Nq) * Nk, p.bq = Nk, p.bk = 1;
      p.causal = causal;
      attention(p, B, H, D, s);
      std::vector<uint16_t> oh(size_t(B) * Nq * H * D);
      cudaMemcpy(oh.data(), o, oh.size() * 2, cudaMemcpyDeviceToHost);
      std::vector<float> got(oh.size()), ref(oh.size());
      for (size_t i = 0; i < oh.size(); ++i) got[i] = h2f(oh[i]);
      for (int b = 0; b < B; ++b)
        for (int h = 0; h < H; ++h)
          for (int i = 0; i < Nq; ++i) {
            std::vector<double> sc2(Nk);
            double mx = -1e30;
            for (int j = 0; j < Nk; ++j) {
              double a = 0;
              for (int d = 0; d < D; ++d) a += double(h2f(q[((size_t(b) * Nq + i) * H + h) * D + d])) * h2f(k[((size_t(b) * Nk + j) * H + h) * D + d]);
              a = a * sc + h2f(bias[((size_t(b) * H + h) * Nq + i) * Nk + j]);
              if (causal && j > i) a = -1e30;
              sc2[j] = a, mx = std::max(mx, a);
            }
            double den = 0;
            for (auto& x : sc2) den += (x = std::exp(x - mx));
            for (int d = 0; d < D; ++d) {
              double a = 0;
              for (int j = 0; j < Nk; ++j) a += sc2[j] * h2f(v[((size_t(b) * Nk + j) * H + h) * D + d]);
              ref[((size_t(b) * Nq + i) * H + h) * D + d] = float(a / den);
            }
          }
      char nm[64];
      snprintf(nm, 64, "attn D=%d causal=%d", D, causal);
      cmp(nm, got, ref);
    }
  }
  {  // D=256, DV=64(메모리 주의 꼴, bias 없음)
    const int Nq = 150, Nk = 333, D = 256, DV = 64;
    auto q = rnd(size_t(Nq) * D, g), k = rnd(size_t(Nk) * D, g), v = rnd(size_t(Nk) * DV, g);
    __half* o;
    cudaMalloc(&o, size_t(Nq) * DV * 2);
    AttnP p = attn_tok(reinterpret_cast<__half*>(up(q)), D, 0, reinterpret_cast<__half*>(up(k)), D, 0, reinterpret_cast<__half*>(up(v)), DV, 0, o, DV,
                       0, D, Nq, Nk, 0.0625f);
    attention(p, 1, 1, D, s, DV);
    std::vector<uint16_t> oh(size_t(Nq) * DV);
    cudaMemcpy(oh.data(), o, oh.size() * 2, cudaMemcpyDeviceToHost);
    std::vector<float> got(oh.size()), ref(oh.size());
    for (size_t i = 0; i < oh.size(); ++i) got[i] = h2f(oh[i]);
    for (int i = 0; i < Nq; ++i) {
      std::vector<double> sc2(Nk);
      double mx = -1e30, den = 0;
      for (int j = 0; j < Nk; ++j) {
        double a = 0;
        for (int d = 0; d < D; ++d) a += double(h2f(q[size_t(i) * D + d])) * h2f(k[size_t(j) * D + d]);
        sc2[j] = a * 0.0625, mx = std::max(mx, sc2[j]);
      }
      for (auto& x : sc2) den += (x = std::exp(x - mx));
      for (int d = 0; d < DV; ++d) {
        double a = 0;
        for (int j = 0; j < Nk; ++j) a += sc2[j] * h2f(v[size_t(j) * DV + d]);
        ref[size_t(i) * DV + d] = float(a / den);
      }
    }
    cmp("attn D=256 DV=64", got, ref);
  }
  // 속도: ViT 모양
  {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0), cudaEventCreate(&e1);
    for (auto t : std::vector<std::tuple<int, int, int>>{{5184, 3072, 1024}, {5184, 4736, 1024}, {5184, 1024, 4736}, {5184, 1024, 1024}, {82944, 256, 2304}}) {
      auto [M, N, K] = t;
      __half *A, *B, *C;
      cudaMalloc(&A, size_t(M) * K * 2), cudaMalloc(&B, size_t(N) * K * 2), cudaMalloc(&C, size_t(M) * N * 2);
      cudaMemset(A, 0, size_t(M) * K * 2), cudaMemset(B, 0, size_t(N) * K * 2);
      Gemm gm{A, K, 0, B, K, 0, C, N, 0};
      for (int acc16 = 0; acc16 < 2; ++acc16) {
        g_acc16 = acc16;
        for (int i = 0; i < 3; ++i) gemm(s, M, N, K, 1, gm);
        cudaEventRecord(e0);
        for (int i = 0; i < 20; ++i) gemm(s, M, N, K, 1, gm);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms;
        cudaEventElapsedTime(&ms, e0, e1);
        printf("gemm %dx%dx%d acc%s: %.3f ms  %.1f TFLOPS\n", M, N, K, acc16 ? "16" : "32", ms / 20, 2.0 * M * N * K / (ms / 20) / 1e9);
      }
      g_acc16 = false;
      cudaFree(A), cudaFree(B), cudaFree(C);
    }
    for (auto t : std::vector<std::tuple<int, int, int, int>>{{9, 16, 576, 64}, {1, 16, 5184, 64}, {1, 8, 5184, 32}, {1, 1, 5184, 256}}) {
      auto [B, H, N, D] = t;
      __half *q, *o;
      cudaMalloc(&q, size_t(B) * N * H * D * 2), cudaMalloc(&o, size_t(B) * N * H * D * 2);
      cudaMemset(q, 0, size_t(B) * N * H * D * 2);
      AttnP p = attn_tok(q, H * D, int64_t(N) * H * D, q, H * D, int64_t(N) * H * D, q, H * D, int64_t(N) * H * D, o, H * D, int64_t(N) * H * D, D, N, N, 0.1f);
      attention(p, B, H, D, s);
      cudaEventRecord(e0);
      for (int i = 0; i < 10; ++i) attention(p, B, H, D, s);
      cudaEventRecord(e1);
      cudaEventSynchronize(e1);
      float ms;
      cudaEventElapsedTime(&ms, e0, e1);
      printf("attn B%d H%d N%d D%d: %.3f ms  %.1f TFLOPS\n", B, H, N, D, ms / 10, 4.0 * B * H * N * N * D / (ms / 10) / 1e9);
      cudaFree(q), cudaFree(o);
    }
    {  // 메모리 주의 교차: Nq 5184, Nk 7*5184+64, D 256, DV 64
      const int N = 5184, Nk = 7 * 5184 + 64;
      __half *q, *k, *v, *o;
      cudaMalloc(&q, size_t(N) * 256 * 2), cudaMalloc(&k, size_t(Nk) * 256 * 2), cudaMalloc(&v, size_t(Nk) * 64 * 2), cudaMalloc(&o, size_t(N) * 64 * 2);
      cudaMemset(q, 0, size_t(N) * 256 * 2), cudaMemset(k, 0, size_t(Nk) * 256 * 2), cudaMemset(v, 0, size_t(Nk) * 64 * 2);
      AttnP p = attn_tok(q, 256, 0, k, 256, 0, v, 64, 0, o, 64, 0, 256, N, Nk, 0.0625f);
      attention(p, 1, 1, 256, s, 64);
      cudaEventRecord(e0);
      for (int i = 0; i < 10; ++i) attention(p, 1, 1, 256, s, 64);
      cudaEventRecord(e1);
      cudaEventSynchronize(e1);
      float ms;
      cudaEventElapsedTime(&ms, e0, e1);
      printf("memattn cross 5184x%d D256/64: %.3f ms  %.1f TFLOPS\n", Nk, ms / 10, 2.0 * N * Nk * (256 + 64) / (ms / 10) / 1e9);
    }
  }
  return 0;
}
