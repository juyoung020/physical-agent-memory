#include <atomic>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "pam/kernels.cuh"
#include "pam/tensor.hpp"

namespace pam {

static std::atomic<size_t> g_used{0};
static std::atomic<size_t> g_limit{size_t(4) << 30};

void set_memory_limit(size_t b) { g_limit = b; }
size_t memory_in_use() { return g_used; }

std::string Shape::str() const {
  std::string s = "[";
  for (size_t i = 0; i < d.size(); ++i) s += (i ? "," : "") + std::to_string(d[i]);
  return s + "]";
}

Stream::Stream() { PAM_CUDA(cudaStreamCreateWithFlags(&s_, cudaStreamNonBlocking)); }
Stream::~Stream() {
  if (s_) cudaStreamDestroy(s_);
}
void Stream::sync() { PAM_CUDA(cudaStreamSynchronize(s_)); }

// 할당한 스트림이 먼저 없어졌으면(cudaFreeAsync 실패) 동기 해제로
static void release(void* p, cudaStream_t s) {
  if (cudaFreeAsync(p, s) != cudaSuccess) {
    cudaGetLastError();
    cudaDeviceSynchronize();
    cudaFree(p);
    cudaGetLastError();
  }
}
Tensor::~Tensor() {
  if (owned_ && p_) {
    release(p_, s_);
    g_used -= bytes();
  }
}
Tensor::Tensor(Tensor&& o) noexcept { *this = std::move(o); }
Tensor& Tensor::operator=(Tensor&& o) noexcept {
  if (this != &o) {
    if (owned_ && p_) {
      release(p_, s_);
      g_used -= bytes();
    }
    p_ = o.p_;
    shape_ = std::move(o.shape_);
    dt_ = o.dt_;
    owned_ = o.owned_;
    s_ = o.s_;
    o.p_ = nullptr;
    o.owned_ = false;
  }
  return *this;
}

Tensor Tensor::empty(Shape s, DType t, Stream& st) {
  Tensor x;
  x.shape_ = std::move(s);
  x.dt_ = t;
  x.s_ = st.get();
  const size_t b = x.bytes();
  PAM_CHECK(g_used + b <= g_limit, "GPU memory limit %zu MB reached (in use %zu MB, asked %zu MB)", size_t(g_limit) >> 20,
            size_t(g_used) >> 20, b >> 20);
  if (b) PAM_CUDA(cudaMallocAsync(&x.p_, b, x.s_));
  g_used += b;
  x.owned_ = true;
  return x;
}

Tensor Tensor::view(void* dev, Shape s, DType t) {
  Tensor x;
  x.p_ = dev;
  x.shape_ = std::move(s);
  x.dt_ = t;
  x.owned_ = false;
  return x;
}

void Tensor::upload(const void* host, Stream& s) { PAM_CUDA(cudaMemcpyAsync(p_, host, bytes(), cudaMemcpyHostToDevice, s.get())); }
void Tensor::download(void* host, Stream& s) const {
  PAM_CUDA(cudaMemcpyAsync(host, p_, bytes(), cudaMemcpyDeviceToHost, s.get()));
}
void Tensor::reshape(Shape s) {
  PAM_CHECK(s.numel() == shape_.numel(), "reshape %s -> %s", shape_.str().c_str(), s.str().c_str());
  shape_ = std::move(s);
}
Tensor Tensor::to(DType t, Stream& s) const {
  Tensor y = Tensor::empty(shape_, t, s);
  cast(p_, dt_, y.p_, t, shape_.numel(), s.get());
  return y;
}

}  // namespace pam
