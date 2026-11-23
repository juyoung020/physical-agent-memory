#include <atomic>
#include <mutex>
#include <set>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstring>

#include "pam/frame.hpp"
#include "pam/kernels.cuh"
#include "pam/tensor.hpp"

namespace pam {

static std::atomic<size_t> g_used{0};
static std::atomic<size_t> g_limit{size_t(4) << 30};

void set_memory_limit(size_t b) { g_limit = b; }
size_t memory_limit() { return g_limit; }
size_t memory_in_use() { return g_used; }

std::string Shape::str() const {
  std::string s = "[";
  for (size_t i = 0; i < d.size(); ++i) s += (i ? "," : "") + std::to_string(d[i]);
  return s + "]";
}

// 살아 있는 스트림(텐서가 자기 스트림이 먼저 없어졌는지 알도록)
static std::mutex g_mu;
static std::set<cudaStream_t>& alive() {
  static std::set<cudaStream_t> a;
  return a;
}
Stream::Stream() {
  PAM_CUDA(cudaStreamCreateWithFlags(&s_, cudaStreamNonBlocking));
  std::lock_guard<std::mutex> l(g_mu);
  alive().insert(s_);
}
Stream::~Stream() {
  if (s_) {
    {
      std::lock_guard<std::mutex> l(g_mu);
      alive().erase(s_);
    }
    cudaStreamSynchronize(s_);
    cudaStreamDestroy(s_);
  }
}
void Stream::sync() { PAM_CUDA(cudaStreamSynchronize(s_)); }

// 할당한 스트림이 먼저 없어졌으면(cudaFreeAsync 실패) 동기 해제로
static void release(void* p, cudaStream_t s) {
  bool live;
  {
    std::lock_guard<std::mutex> l(g_mu);
    live = s && alive().count(s);
  }
  if (!live || cudaFreeAsync(p, s) != cudaSuccess) {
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
  if (b) {
    const cudaError_t e = cudaMallocAsync(&x.p_, b, x.s_);
    if (e != cudaSuccess) {
      cudaGetLastError();  // 할당 실패는 sticky 가 아님: 지우고 이 작업만 실패로(뒤 커널은 돌지 않음)
      PAM_CHECK(false, "cudaMallocAsync %zu MB: %s", b >> 20, cudaGetErrorString(e));
    }
  }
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

void Tensor::upload(const void* host, Stream& s) {
  PAM_CUDA(cudaMemcpyAsync(p_, host, bytes(), cudaMemcpyHostToDevice, s.get()));
  prof().h2d(bytes());
}
void Tensor::download(void* host, Stream& s) const {
  PAM_CUDA(cudaMemcpyAsync(host, p_, bytes(), cudaMemcpyDeviceToHost, s.get()));
  prof().d2h(bytes());
}
void reserve(size_t b, Stream& s) {
  int dev = 0;
  cudaGetDevice(&dev);
  cudaMemPool_t pool;
  PAM_CUDA(cudaDeviceGetDefaultMemPool(&pool, dev));
  uint64_t thr = UINT64_MAX;
  PAM_CUDA(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &thr));
  void* p = nullptr;
  PAM_CUDA(cudaMallocAsync(&p, b, s.get()));
  PAM_CUDA(cudaFreeAsync(p, s.get()));
  s.sync();
}
Graph::~Graph() { reset(); }
void Graph::reset() {
  if (exec_) cudaGraphExecDestroy(exec_);
  exec_ = nullptr;
}
Frame::~Frame() {
  if (ready) cudaEventDestroy(ready);
}
std::unique_ptr<Frame> frame_from_jpeg(const uint8_t* jpg, size_t n) {
  auto f = std::make_unique<Frame>();
  // 핀드 스테이징(스레드마다 하나, 커지면 다시 잡음) → 장치 바이트 → nvJPEG(호스트 바이트를 읽으므로 핀드 그대로 넘김)
  static thread_local uint8_t* pinned = nullptr;
  static thread_local size_t cap = 0;
  if (n > cap) {
    if (pinned) cudaFreeHost(pinned);
    cap = n * 2;
    PAM_CUDA(cudaMallocHost(&pinned, cap));
  }
  memcpy(pinned, jpg, n);
  prof().h2d(n);
  decode_jpeg(pinned, n, f->rgb, f->stream);
  f->h = int(f->rgb.shape()[0]);
  f->w = int(f->rgb.shape()[1]);
  PAM_CUDA(cudaEventCreateWithFlags(&f->ready, cudaEventDisableTiming));
  PAM_CUDA(cudaEventRecord(f->ready, f->stream.get()));
  // 다음 프레임이 핀드 버퍼를 덮기 전에 nvJPEG 가 읽기를 끝내야 함
  PAM_CUDA(cudaEventSynchronize(f->ready));
  return f;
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
