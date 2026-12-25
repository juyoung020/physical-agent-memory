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
size_t memory_limit();  // 지금 상한(바이트)
size_t memory_in_use();
// 시작할 때 풀을 미리 채움(이후 cudaMallocAsync 는 OS 할당 없이 풀에서). 풀은 해제 문턱을 무한으로 둬 돌려주지 않음
void reserve(size_t bytes, Stream&);

// 프레임 일을 CUDA 그래프로: key 가 같으면 처음 잡은 그래프를 띄우기만(모양 · 주소가 같아야 함)
class Graph {
 public:
  ~Graph();
  template <class F>
  void run(const std::string& key, Stream& s, F&& work) {
    if (exec_ && key == key_) {
      PAM_CUDA(cudaGraphLaunch(exec_, s.get()));
      return;
    }
    if (key != seen_) {  // 처음 보는 모양: 한 번 그냥 돌려 데움(TensorRT · cuBLAS 초기화는 잡지 않음)
      seen_ = key;
      work();
      return;
    }
    capture(s, work);
    key_ = key;
    PAM_CUDA(cudaGraphLaunch(exec_, s.get()));
  }

 private:
  template <class F>
  void capture(Stream& s, F& work) {
    reset();
    cudaGraph_t g;
    PAM_CUDA(cudaStreamBeginCapture(s.get(), cudaStreamCaptureModeThreadLocal));
    try {
      work();
    } catch (...) {  // 잡는 채로 두면 이 스트림의 다음 사진들도 모두 실패
      if (cudaStreamEndCapture(s.get(), &g) == cudaSuccess && g) cudaGraphDestroy(g);
      throw;
    }
    PAM_CUDA(cudaStreamEndCapture(s.get(), &g));
    const cudaError_t e = cudaGraphInstantiate(&exec_, g, 0);
    cudaGraphDestroy(g);
    if (e != cudaSuccess) exec_ = nullptr;
    PAM_CUDA(e);
  }
  void reset();
  cudaGraphExec_t exec_ = nullptr;
  std::string key_, seen_;
};

}  // namespace pam
