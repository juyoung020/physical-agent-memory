// pam-infer core: 공통(오류 · 자료형 · 로그). API.md §1
#pragma once
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>

namespace pam {

struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

inline std::string fmt(const char* f, ...) {
  char b[2048];
  va_list a;
  va_start(a, f);
  vsnprintf(b, sizeof b, f, a);
  va_end(a);
  return b;
}

#define PAM_CHECK(cond, ...)                                                                           \
  do {                                                                                                 \
    if (!(cond)) throw ::pam::Error(::pam::fmt("%s:%d: ", __FILE__, __LINE__) + ::pam::fmt(__VA_ARGS__)); \
  } while (0)
#define PAM_CUDA(call)                                                                                   \
  do {                                                                                                   \
    cudaError_t e_ = (call);                                                                             \
    if (e_ != cudaSuccess) throw ::pam::Error(::pam::fmt("%s:%d: %s: %s", __FILE__, __LINE__, #call, cudaGetErrorString(e_))); \
  } while (0)

enum class DType : int { F32 = 0, F16 = 1, BF16 = 2, I64 = 3, I32 = 4, U8 = 5 };
inline size_t dtype_size(DType t) {
  switch (t) {
    case DType::F32: case DType::I32: return 4;
    case DType::F16: case DType::BF16: return 2;
    case DType::I64: return 8;
    case DType::U8: return 1;
  }
  return 0;
}
inline const char* dtype_name(DType t) {
  static const char* n[] = {"F32", "F16", "BF16", "I64", "I32", "U8"};
  return n[int(t)];
}

enum class Level { Info, Warn, Error };
void log(Level, const char* fmt, ...);

}  // namespace pam
