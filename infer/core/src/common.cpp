#include "pam/common.hpp"

namespace pam {

void log(Level l, const char* f, ...) {
  char b[2048];
  va_list a;
  va_start(a, f);
  vsnprintf(b, sizeof b, f, a);
  va_end(a);
  fprintf(stderr, "[pam-infer%s] %s\n", l == Level::Info ? "" : l == Level::Warn ? " warn" : " error", b);
}

}  // namespace pam

#include <chrono>

namespace pam {
static double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
void Prof::launch(int n) { launches_ += n; }
void Prof::h2d(size_t b) { h2d_ += (long long)b; }
void Prof::d2h(size_t b) { d2h_ += (long long)b; }
void Prof::begin(cudaStream_t s) {
  if (!e0_) {
    cudaEventCreate(&e0_);
    cudaEventCreate(&e1_);
  }
  launches_ = 0;
  h2d_ = d2h_ = 0;
  t0_ = now_ms();
  cudaEventRecord(e0_, s);
}
ProfResult Prof::end(cudaStream_t s) {
  cudaEventRecord(e1_, s);
  cudaEventSynchronize(e1_);
  float g = 0;
  cudaEventElapsedTime(&g, e0_, e1_);
  return {launches_, h2d_, d2h_, g, float(now_ms() - t0_)};
}
Prof& prof() {
  static thread_local Prof p;
  return p;
}
}  // namespace pam
