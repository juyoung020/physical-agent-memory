#include "common.hpp"

#include <cstdarg>
#include <algorithm>
#include <cstring>

namespace sam3 {

std::string strf(const char* f, ...) {
  char b[2048];
  va_list a;
  va_start(a, f);
  vsnprintf(b, sizeof b, f, a);
  va_end(a);
  return b;
}

void Arena::init(size_t bytes, pam::Stream& s, bool grow) {
  S3_CHECK(blocks_.empty(), "arena already initialised");
  s_ = &s;
  grow_ = grow;
  blk_ = bytes;
  blocks_.push_back(pam::Tensor::empty(pam::Shape{int64_t(bytes)}, pam::DType::U8, s));
}
size_t Arena::cap() const {
  size_t c = 0;
  for (auto& b : blocks_) c += b.bytes();
  return c;
}
void* Arena::alloc(size_t bytes) {
  size_t a = (off_ + 255) & ~size_t(255);
  if (a + bytes > blocks_.back().bytes()) {
    S3_CHECK(grow_, "arena out of memory: need %zu MB more (cap %zu MB)", (a + bytes - blocks_.back().bytes()) >> 20, cap() >> 20);
    done_ += off_;
    blocks_.push_back(pam::Tensor::empty(pam::Shape{int64_t(std::max(bytes, blk_))}, pam::DType::U8, *s_));
    a = 0;
  }
  off_ = a + bytes;
  if (done_ + off_ > peak_) peak_ = done_ + off_;
  return static_cast<char*>(blocks_.back().data()) + a;
}

float h2f(uint16_t h) { return __half2float(*reinterpret_cast<const __half*>(&h)); }
uint16_t f2h(float f) {
  __half x = __float2half_rn(f);
  return *reinterpret_cast<uint16_t*>(&x);
}

}  // namespace sam3
