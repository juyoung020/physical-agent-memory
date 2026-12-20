// SAM 3 추론 공통: 오류 검사 · 장치 메모리 판(arena) · safetensors(mmap) · 텐서 보기
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "pam/tensor.hpp"

namespace sam3 {

struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};
std::string strf(const char* f, ...);

#define S3_CHECK(c, ...) \
  do { \
    if (!(c)) throw ::sam3::Error(::sam3::strf("%s:%d: ", __FILE__, __LINE__) + ::sam3::strf(__VA_ARGS__)); \
  } while (0)
#define S3_CUDA(x) \
  do { \
    cudaError_t e_ = (x); \
    if (e_ != cudaSuccess) throw ::sam3::Error(::sam3::strf("%s:%d: %s: %s", __FILE__, __LINE__, #x, cudaGetErrorString(e_))); \
  } while (0)

using half = __half;

// 시작 때 잡는 장치 메모리 판(core 프로세스 풀 = pam::Tensor, set_memory_limit 상한에 들어감). 프레임 중에는 cudaMalloc 없이
// 여기서만 나눠 씀. mark()/reset(mark) 로 단계별 임시 버퍼를 되돌림. grow 판(가중치)은 모자라면 덩어리를 더 잡음(시작 때만).
class Arena {
 public:
  Arena() = default;
  void init(size_t bytes, pam::Stream& s, bool grow = false);
  void* alloc(size_t bytes);
  template <class T>
  T* get(size_t n) { return static_cast<T*>(alloc(n * sizeof(T))); }
  size_t mark() const { return off_; }
  void reset(size_t m) { off_ = m; }
  size_t used() const { return done_ + off_; }
  size_t peak() const { return peak_; }
  size_t cap() const;

 private:
  std::vector<pam::Tensor> blocks_;
  pam::Stream* s_ = nullptr;
  bool grow_ = false;
  size_t blk_ = 0, off_ = 0, peak_ = 0, done_ = 0;
};

float h2f(uint16_t h);
uint16_t f2h(float f);

}  // namespace sam3
