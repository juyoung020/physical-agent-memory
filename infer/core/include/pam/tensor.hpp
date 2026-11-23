// pam-infer core: GPU 텐서 · 스트림 · 메모리 상한. API.md §2
#pragma once
#include <vector>

#include "pam/common.hpp"

namespace pam {

struct Shape {
  std::vector<int64_t> d;
  Shape() = default;
  Shape(std::initializer_list<int64_t> l) : d(l) {}
  explicit Shape(std::vector<int64_t> v) : d(std::move(v)) {}
  int64_t numel() const {
    int64_t n = 1;
    for (auto x : d) n *= x;
    return n;
  }
  size_t rank() const { return d.size(); }
  int64_t operator[](size_t i) const { return d[i]; }
  bool operator==(const Shape& o) const { return d == o.d; }
  std::string str() const;
};

class Stream {
 public:
  Stream();
  ~Stream();
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;
  cudaStream_t get() const { return s_; }
  void sync();

 private:
  cudaStream_t s_ = nullptr;
};

class Tensor {
 public:
  Tensor() = default;
  ~Tensor();
  Tensor(Tensor&&) noexcept;
  Tensor& operator=(Tensor&&) noexcept;
  Tensor(const Tensor&) = delete;
  Tensor& operator=(const Tensor&) = delete;

  static Tensor empty(Shape, DType, Stream&);
  static Tensor view(void* dev, Shape, DType);
  void* data() const { return p_; }
  const Shape& shape() const { return shape_; }
  DType dtype() const { return dt_; }
  size_t bytes() const { return size_t(shape_.numel()) * dtype_size(dt_); }
  bool empty_() const { return p_ == nullptr; }
  void upload(const void* host, Stream&);
  void download(void* host, Stream&) const;
  Tensor to(DType, Stream&) const;
  // 같은 바이트 수 안에서 모양만 바꿈(복사 없음, 소유권 유지)
  void reshape(Shape s);

 private:
  void* p_ = nullptr;
  Shape shape_;
  DType dt_ = DType::F32;
  bool owned_ = false;
  cudaStream_t s_ = nullptr;
};

// 프로세스 GPU 메모리 풀 상한(바이트). 기본 4 GB. 넘으면 Tensor::empty 가 Error
void set_memory_limit(size_t bytes);
size_t memory_in_use();

}  // namespace pam
