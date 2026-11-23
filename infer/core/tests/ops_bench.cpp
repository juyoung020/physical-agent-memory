// core ops 빠른 판 vs 예전 판: 결과 차이 · TFLOPS (ops_bench). PAM_OPS_SLOW 는 프로세스 시작 때 한 번만 읽으므로 두 번 돌려 비교
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "pam/ops.hpp"
#include "pam/tensor.hpp"

using namespace pam;

static __half* rnd(size_t n, float sc, std::mt19937& g) {
  std::vector<__half> h(n);
  std::normal_distribution<float> d(0.f, sc);
  for (auto& x : h) x = __float2half(d(g));
  __half* p;
  cudaMalloc(&p, n * 2);
  cudaMemcpy(p, h.data(), n * 2, cudaMemcpyHostToDevice);
  return p;
}
template <class F>
static float time_ms(F f, cudaStream_t s, int it = 20) {
  float best = 1e9;
  for (int rep = 0; rep < 5; ++rep) {
  f();
  cudaEvent_t a, b;
  cudaEventCreate(&a), cudaEventCreate(&b);
  cudaEventRecord(a, s);
  for (int i = 0; i < it; ++i) f();
  cudaEventRecord(b, s);
  cudaEventSynchronize(b);
  float ms;
  cudaEventElapsedTime(&ms, a, b);
  best = fminf(best, ms / it);
  }
  return best;  // 5 번 중 가장 빠른 것(GPU 를 다른 학습과 함께 써서)
}
static void dump(const char* path, const __half* d, size_t n) {
  std::vector<__half> h(n);
  cudaMemcpy(h.data(), d, n * 2, cudaMemcpyDeviceToHost);
  FILE* f = fopen(path, "wb");
  fwrite(h.data(), 2, n, f);
  fclose(f);
}

int main(int argc, char** argv) {
  const char* tag = argc > 1 ? argv[1] : "run";
  std::mt19937 g(1);
  Stream st;
  cudaStream_t s = st.get();
  // GEMM: 토큰 4096 × 폭 1024 → 4096(MLP 위), qkv 3072
  struct G { int M, N, K; } gs[] = {{4096, 4096, 1024}, {4096, 1024, 4096}, {7784, 3072, 1024}, {577, 1024, 1024}};
  for (auto& x : gs) {
    __half *A = rnd(size_t(x.M) * x.K, 1.f, g), *W = rnd(size_t(x.N) * x.K, 0.03f, g), *C;
    cudaMalloc(&C, size_t(x.M) * x.N * 2);
    float ms = time_ms([&] { ops::gemm(A, x.K, W, nullptr, C, x.N, false, nullptr, x.M, x.N, x.K, ops::Act::Gelu, s); }, s);
    printf("%s gemm %5d x %5d x %5d  %7.3f ms  %6.1f TFLOPS\n", tag, x.M, x.N, x.K, ms, 2.0 * x.M * x.N * x.K / ms / 1e9);
    char p[128];
    snprintf(p, sizeof p, "/tmp/claude-1000/ob_%s_g%d.bin", tag, x.M + x.N);
    dump(p, C, size_t(x.M) * x.N);
    cudaFree(A), cudaFree(W), cudaFree(C);
  }
  // 주의: B 1, H 16, D 64, Nq · Nk (SAM 3D 꼴 4096 × 4096 · 7528, PE 577)
  struct A_ { int H, Nq, Nk, D; } as[] = {{16, 4096, 4096, 64}, {16, 4096, 7528, 64}, {16, 577, 577, 64}, {16, 1024, 1024, 128}};
  for (auto& x : as) {
    size_t nq = size_t(x.H) * x.Nq * x.D, nk = size_t(x.H) * x.Nk * x.D;
    __half *q = rnd(nq, 1.f, g), *k = rnd(nk, 1.f, g), *v = rnd(nk, 1.f, g), *o;
    cudaMalloc(&o, nq * 2);
    float ms = time_ms([&] { ops::attention(q, k, v, o, 1, x.H, x.Nq, x.Nk, x.D, 1.f / sqrtf(float(x.D)), s); }, s);
    printf("%s attn H%d Nq %5d Nk %5d D %3d  %7.3f ms  %6.1f TFLOPS\n", tag, x.H, x.Nq, x.Nk, x.D, ms, 4.0 * x.H * x.Nq * x.Nk * x.D / ms / 1e9);
    char p[128];
    snprintf(p, sizeof p, "/tmp/claude-1000/ob_%s_a%d_%d.bin", tag, x.Nk, x.D);
    dump(p, o, nq);
    cudaFree(q), cudaFree(k), cudaFree(v), cudaFree(o);
  }
  return 0;
}
