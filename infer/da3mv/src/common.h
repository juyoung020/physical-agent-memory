// da3mv 공통: 오류 검사(예외), 장치 버퍼, fp16 도우미.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdarg>
#include <functional>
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
// 장치 메모리 할당기. 기본은 프로세스 기본 풀(cudaMallocAsync); pam-infer 안에서는 core 풀(메모리 상한 셈)로 바꿔 끼운다.
struct Allocator {
  std::function<void*(size_t, cudaStream_t)> alloc;
  std::function<void(void*, cudaStream_t)> free;
};
inline Allocator& default_allocator() {
  static Allocator a{[](size_t n, cudaStream_t s) {
                       void* p = nullptr;
                       D3_CUDA(cudaMallocAsync(&p, n, s));
                       return p;
                     },
                     [](void* p, cudaStream_t s) { cudaFreeAsync(p, s); }};
  return a;
}

// 장치 메모리 장부: 시작할 때만 잡는다(프레임 중 할당 없음). 잡은 뒤 스트림을 기다려 어느 스트림에서나 바로 쓴다.
struct Arena {
  size_t bytes = 0;
  std::vector<void*> ptrs;
  Allocator al = default_allocator();
  cudaStream_t st = nullptr;
  void* alloc(size_t n) {
    n = (n + 255) & ~size_t(255);
    void* p = al.alloc(n, st);
    D3_CHECK(p, "device allocation of %zu MB failed", n >> 20);
    D3_CUDA(cudaStreamSynchronize(st));
    bytes += n;
    ptrs.push_back(p);
    return p;
  }
  template <class T> T* get(size_t n) { return static_cast<T*>(alloc(n * sizeof(T))); }
  void free_all() {
    for (void* p : ptrs) al.free(p, st);
    if (!ptrs.empty()) cudaStreamSynchronize(st);
    ptrs.clear();
    bytes = 0;
  }
};

inline int cdiv(int64_t a, int64_t b) { return int((a + b - 1) / b); }

}  // namespace d3
