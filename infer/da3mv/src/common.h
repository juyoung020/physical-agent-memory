// da3mv 공통: 오류 검사(예외), 장치 버퍼, fp16 도우미.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace d3 {

inline std::string strf(const char* f, ...) {
  char b[1024];
  va_list a;
  va_start(a, f);
  vsnprintf(b, sizeof b, f, a);
  va_end(a);
  return b;
}

#define D3_CHECK(c, ...)                                                                                    \
  do {                                                                                                     \
    if (!(c)) throw std::runtime_error(::d3::strf("%s:%d: ", __FILE__, __LINE__) + ::d3::strf(__VA_ARGS__)); \
  } while (0)
#define D3_CUDA(x)                                                                                          \
  do {                                                                                                     \
    cudaError_t e_ = (x);                                                                                  \
    D3_CHECK(e_ == cudaSuccess, "%s: %s", #x, cudaGetErrorString(e_));                                     \
  } while (0)
using half = __half;

// 장치 메모리 장부: 모델이 잡은 바이트(가중치 · 작업 버퍼)
struct Arena {
  size_t bytes = 0;
  std::vector<void*> ptrs;
  void* alloc(size_t n) {
    void* p = nullptr;
    n = (n + 255) & ~size_t(255);
    D3_CUDA(cudaMalloc(&p, n));
    bytes += n;
    ptrs.push_back(p);
    return p;
  }
  template <class T> T* get(size_t n) { return static_cast<T*>(alloc(n * sizeof(T))); }
  void free_all() {
    for (void* p : ptrs) cudaFree(p);
    ptrs.clear();
    bytes = 0;
  }
};

inline int cdiv(int64_t a, int64_t b) { return int((a + b - 1) / b); }

}  // namespace d3
