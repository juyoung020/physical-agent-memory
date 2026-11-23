// 커널 단위 속도(TFLOPS): gemm · conv3x3 · 융합 주의. usage: da3mv_kbench
#include <cstdio>
#include <vector>

#include "kernels.cuh"

using namespace d3;

template <class F>
float time_ms(F&& f, int it = 20) {
  cudaEvent_t a, b;
  cudaEventCreate(&a), cudaEventCreate(&b);
  f();
  cudaDeviceSynchronize();
  float best = 1e9;
  for (int i = 0; i < it; ++i) {
    cudaEventRecord(a);
    f();
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms;
    cudaEventElapsedTime(&ms, a, b);
    best = std::min(best, ms);
  }
  return best;
}

int main() {
  Arena m;
  const int64_t big = int64_t(64) << 20;
  half* A = m.get<half>(big);
  half* W = m.get<half>(big);
  half* Y = m.get<half>(big);
  float* Yf = m.get<float>(big);
  cudaMemset(A, 0, big * 2), cudaMemset(W, 0, big * 2);
  struct G {
    int64_t M;
    int N, K;
  } gs[] = {{7784, 3072, 1024}, {7784, 4096, 1024}, {7784, 1024, 4096}, {7784, 1024, 1024}, {972, 256, 2048}, {972, 4096, 256}};
  for (auto g : gs) {
    Epi e;
    e.yh = Y, e.ldy = g.N;
    const float ms = time_ms([&] { gemm(A, g.K, W, g.K, g.M, g.N, g.K, e, 0); });
    std::printf("gemm %5ld x %5d x %5d: %.3f ms  %.1f TFLOPS\n", long(g.M), g.N, g.K, ms, 2.0 * g.M * g.N * g.K / ms / 1e9);
  }
  struct C {
    int H, W, C, Co, s;
  } cs[] = {{108, 144, 256, 256, 1}, {216, 288, 256, 128, 1}, {378, 504, 128, 32, 1}, {27, 36, 1024, 1024, 2}};
  for (auto c : cs) {
    Epi e;
    e.yh = Y, e.ldy = c.Co;
    Conv3 g{1, c.H, c.W, c.C, c.Co, c.s};
    const float ms = time_ms([&] { conv3x3(g, A, W, e, 0); });
    std::printf("conv %3dx%3d %4d->%4d s%d: %.3f ms  %.1f TFLOPS\n", c.H, c.W, c.C, c.Co, c.s, ms,
                2.0 * g.P() * g.Q() * c.Co * 9 * c.C / ms / 1e9);
  }
  for (int N : {7784, 973}) {
    const int seqs = N == 973 ? 8 : 1;
    const float ms = time_ms([&] { flash_attn(A, W, Y, Y + big / 2, seqs, 16, N, 1024, 0.125f, 0); });
    std::printf("attn seqs %d N %d: %.3f ms  %.1f TFLOPS\n", seqs, N, ms, 4.0 * seqs * 16 * double(N) * N * 64 / ms / 1e9);
  }
  return 0;
}
