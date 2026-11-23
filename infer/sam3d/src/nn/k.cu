// sam3d 공통 커널 · 가중치 읽기
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>

#include "nn.cuh"

namespace s3dnn {

Tensor W::h(const std::string& n) const {
  auto& e = st->at(prefix + n);
  return st->to_device(prefix + n, DType::F16, *s);
  (void)e;
}
Tensor W::f(const std::string& n) const { return st->to_device(prefix + n, DType::F32, *s); }

static std::vector<uint16_t> host_f16(const W& w_, const std::string& name, int& out, int& in, int& kpad) {
  Shape sh = w_.shape(name + ".weight");
  out = int(sh.d[0]);
  in = int(sh.numel() / sh.d[0]);
  kpad = (in + 7) / 8 * 8;
  std::vector<uint16_t> hw(size_t(out) * kpad, 0);
  auto& e = w_.st->at(w_.prefix + name + ".weight");
  if (e.dtype == DType::F16 && kpad == in) {
    memcpy(hw.data(), e.host, hw.size() * 2);
  } else {
    auto v = w_.host(name + ".weight");
    for (int o = 0; o < out; o++)
      for (int i = 0; i < in; i++) hw[size_t(o) * kpad + i] = pam::f32_to_f16(v[size_t(o) * in + i]);
  }
  return hw;
}

void Linear::load(const W& w_, const std::string& name, bool bias) {
  auto hw = host_f16(w_, name, out, in, kpad);
  w = Tensor::empty(Shape{out, kpad}, DType::F16, *w_.s);
  w.upload(hw.data(), *w_.s);
  w_.s->sync();
  wp = H(w);
  if (bias && w_.has(name + ".bias")) b = w_.f(name + ".bias");
}

void Linear::load_packed(const W& w_, const std::string& name, Packed& p, int block, bool bias) {
  auto hw = host_f16(w_, name, out, in, kpad);
  p.add(block, this, std::move(hw));
  if (bias && w_.has(name + ".bias")) b = w_.f(name + ".bias");
}

// ---------- 블록 묶음 ----------
Packed::~Packed() {
  if (pinned_) cudaFreeHost(pinned_);
  for (int i = 0; i < 2; i++) {
    if (ev_copy_[i]) cudaEventDestroy(ev_copy_[i]);
    if (ev_used_[i]) cudaEventDestroy(ev_used_[i]);
  }
  if (cs_) cudaStreamDestroy(cs_);
}
void Packed::add(int block, Linear* l, std::vector<uint16_t>&& w) {
  if (int(items_.size()) <= block) items_.resize(block + 1), tmp_.resize(block + 1);
  size_t off = tmp_[block].size();
  off = (off + 127) / 128 * 128;  // 256 바이트 정렬
  tmp_[block].resize(off);
  tmp_[block].insert(tmp_[block].end(), w.begin(), w.end());
  items_[block].push_back({l, off});
}
void Packed::finish(bool resident, Stream& s) {
  resident_ = resident;
  const int nb = int(items_.size());
  boff_.resize(nb), bsize_.resize(nb);
  total_ = 0;
  for (int b = 0; b < nb; b++) {
    boff_[b] = total_;
    bsize_[b] = (tmp_[b].size() + 127) / 128 * 128;
    total_ += bsize_[b];
    slot_ = std::max(slot_, bsize_[b]);
  }
  PAM_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&pinned_), total_ * 2, cudaHostAllocDefault));
  for (int b = 0; b < nb; b++) {
    memcpy(pinned_ + boff_[b], tmp_[b].data(), tmp_[b].size() * 2);
    std::vector<uint16_t>().swap(tmp_[b]);
  }
  if (resident_) {
    dev_ = Tensor::empty(Shape{int64_t(total_)}, DType::F16, s);
    dev_.upload(pinned_, s);
    s.sync();
    dev_bytes_ = total_ * 2;
    for (int b = 0; b < nb; b++)
      for (auto& it : items_[b]) it.l->wp = H(dev_) + boff_[b] + it.off;
    cudaFreeHost(pinned_);
    pinned_ = nullptr;
  } else {
    dev_ = Tensor::empty(Shape{int64_t(2 * slot_)}, DType::F16, s);
    dev_bytes_ = 2 * slot_ * 2;
    PAM_CUDA(cudaStreamCreateWithFlags(&cs_, cudaStreamNonBlocking));
    for (int i = 0; i < 2; i++) {
      PAM_CUDA(cudaEventCreateWithFlags(&ev_copy_[i], cudaEventDisableTiming));
      PAM_CUDA(cudaEventCreateWithFlags(&ev_used_[i], cudaEventDisableTiming));
    }
  }
}
void Packed::copy(int b, cudaStream_t s) {
  const int k = b % 2;
  // 이 칸을 쓰던 블록(b−2)의 계산이 끝난 뒤
  PAM_CUDA(cudaStreamWaitEvent(cs_, ev_used_[k], 0));
  PAM_CUDA(cudaMemcpyAsync(H(dev_) + k * slot_, pinned_ + boff_[b], bsize_[b] * 2, cudaMemcpyHostToDevice, cs_));
  PAM_CUDA(cudaEventRecord(ev_copy_[k], cs_));
  (void)s;
}
void Packed::begin(cudaStream_t s) {
  if (resident_) return;
  // 이전 사용이 다 끝났음을 표시(처음엔 기다릴 것 없음)
  for (int i = 0; i < 2; i++) PAM_CUDA(cudaEventRecord(ev_used_[i], s));
  copy(0, s);
}
void Packed::use(int b, cudaStream_t s) {
  if (resident_) return;
  const int k = b % 2;
  PAM_CUDA(cudaStreamWaitEvent(s, ev_copy_[k], 0));
  for (auto& it : items_[b]) it.l->wp = H(dev_) + k * slot_ + it.off;
  if (b + 1 < int(items_.size())) copy(b + 1, s);
}
void Packed::done(int b, cudaStream_t s) {
  if (resident_) return;
  PAM_CUDA(cudaEventRecord(ev_used_[b % 2], s));
}

void Linear::operator()(const __half* x, int ldx, void* y, int ldy, int rows, cudaStream_t s, ops::Act a, const __half* res, bool out_f32,
                        const float* colscale) const {
  const float* bb = b.data() ? F(b) : nullptr;
  if (colscale)
    ops::gemm_ls(x, ldx, wp, bb, colscale, y, ldy, out_f32, res, rows, out, kpad, a, s);
  else
    ops::gemm(x, ldx, wp, bb, y, ldy, out_f32, res, rows, out, kpad, a, s);
}

void dbg_dump(const char* name, const void* p, int64_t n, cudaStream_t s) {
  const char* d = getenv("S3D_DUMPDIR");
  if (!d) return;
  std::vector<uint16_t> h(n);
  PAM_CUDA(cudaMemcpyAsync(h.data(), p, n * 2, cudaMemcpyDeviceToHost, s));
  PAM_CUDA(cudaStreamSynchronize(s));
  FILE* f = fopen((std::string(d) + "/" + name + ".bin").c_str(), "wb");
  fwrite(h.data(), 2, n, f);
  fclose(f);
}

namespace {

__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ float block_sum(float v, float* sh) {
  v = warp_sum(v);
  const int w = threadIdx.x / 32, l = threadIdx.x % 32;
  if (l == 0) sh[w] = v;
  __syncthreads();
  const int nw = blockDim.x / 32;
  v = threadIdx.x < nw ? sh[threadIdx.x] : 0.f;
  if (w == 0) v = warp_sum(v);
  if (threadIdx.x == 0) sh[32] = v;
  __syncthreads();
  v = sh[32];
  __syncthreads();
  return v;
}

__global__ void k_modln(const __half* x, int ldx, __half* y, int ldy, int C, const float* g, const float* b, const float* mod, int mod_ld,
                        int sh_off, int sc_off, int rpb, float eps) {
  __shared__ float sh[33];
  const int r = blockIdx.x;
  const __half* xr = x + int64_t(r) * ldx;
  float s = 0.f;
  for (int c = threadIdx.x; c < C; c += blockDim.x) s += __half2float(xr[c]);
  const float mean = block_sum(s, sh) / C;
  float v = 0.f;
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    const float d = __half2float(xr[c]) - mean;
    v += d * d;
  }
  const float inv = rsqrtf(block_sum(v, sh) / C + eps);
  const float* m = mod ? mod + int64_t(r / rpb) * mod_ld : nullptr;
  __half* yr = y + int64_t(r) * ldy;
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    float o = (__half2float(xr[c]) - mean) * inv;
    if (g) o = o * g[c] + (b ? b[c] : 0.f);
    if (m) o = o * (1.f + m[sc_off + c]) + m[sh_off + c];
    yr[c] = __float2half(o);
  }
}

// 블록 = (row), 워프 하나가 머리 하나(D ≤ 128)
__global__ void k_head_rms(__half* x, int64_t ld, int H, int D, const float* gamma) {
  const int r = blockIdx.x, w = threadIdx.x / 32, l = threadIdx.x % 32;
  const float sc = sqrtf(float(D));
  for (int h = w; h < H; h += blockDim.x / 32) {
    __half* p = x + int64_t(r) * ld + int64_t(h) * D;
    float s = 0.f;
    for (int d = l; d < D; d += 32) {
      const float v = __half2float(p[d]);
      s += v * v;
    }
    s = warp_sum(s);
    const float inv = 1.f / fmaxf(sqrtf(s), 1e-12f);
    for (int d = l; d < D; d += 32) p[d] = __float2half(__half2float(p[d]) * inv * gamma[h * D + d] * sc);
  }
}

__global__ void k_gate_add(__half* x, int ldx, const __half* h, int ldh, const float* gate, int gate_ld, int C, int rpb, int64_t total) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= total) return;
  const int c = int(i % C), r = int(i / C);
  const float g = gate[int64_t(r / rpb) * gate_ld + c];
  __half* p = x + int64_t(r) * ldx + c;
  *p = __float2half(__half2float(*p) + g * __half2float(h[int64_t(r) * ldh + c]));
}

__global__ void k_swiglu(const __half* a, int lda, const __half* b, int ldb, __half* y, int ldy, int C, int64_t total) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= total) return;
  const int c = int(i % C), r = int(i / C);
  const float av = __half2float(a[int64_t(r) * lda + c]), bv = __half2float(b[int64_t(r) * ldb + c]);
  y[int64_t(r) * ldy + c] = __float2half(av / (1.f + __expf(-av)) * bv);
}

__global__ void k_add_row(__half* x, int ld, const float* v, int C, int64_t total) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= total) return;
  const int c = int(i % C), r = int(i / C);
  __half* p = x + int64_t(r) * ld + c;
  *p = __float2half(__half2float(*p) + v[c]);
}
__global__ void k_add_table(__half* x, int ld, const float* t, int C, int period, int64_t total) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= total) return;
  const int c = int(i % C), r = int(i / C);
  __half* p = x + int64_t(r) * ld + c;
  *p = __float2half(__half2float(*p) + t[int64_t(r % period) * C + c]);
}
__global__ void k_silu_f32(const float* x, float* y, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = x[i] / (1.f + __expf(-x[i]));
}
__global__ void k_f2h(const float* x, __half* y, int64_t n) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i < n) y[i] = __float2half(x[i]);
}
__global__ void k_h2f(const __half* x, float* y, int64_t n) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i < n) y[i] = __half2float(x[i]);
}
__global__ void k_copy_rows(const __half* x, int ldx, __half* y, int ldy, int C, int64_t total) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= total) return;
  const int c = int(i % C), r = int(i / C);
  y[int64_t(r) * ldy + c] = x[int64_t(r) * ldx + c];
}
__global__ void k_axpby(const float* x, float a, float* y, float b, int64_t n) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i < n) y[i] = a * x[i] + b * y[i];
}
__global__ void k_cfg(float* c, const float* u, float s, int64_t n) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i < n) c[i] = (1.f + s) * c[i] - s * u[i];
}

}  // namespace

void modln(const __half* x, int ldx, __half* y, int ldy, int rows, int C, const float* g, const float* b, const float* mod, int mod_ld, int sh_off,
           int sc_off, int rpb, float eps, cudaStream_t s) {
  if (rows <= 0) return;
  k_modln<<<rows, 256, 0, s>>>(x, ldx, y, ldy, C, g, b, mod, mod_ld, sh_off, sc_off, rpb, eps);
}
void head_rms(__half* x, int64_t ld, int rows, int H, int D, const float* gamma, cudaStream_t s) {
  if (rows <= 0) return;
  k_head_rms<<<rows, 256, 0, s>>>(x, ld, H, D, gamma);
}
void gate_add(__half* x, int ldx, const __half* h, int ldh, const float* gate, int gate_ld, int rows, int C, int rpb, cudaStream_t s) {
  const int64_t t = int64_t(rows) * C;
  if (t > 0) k_gate_add<<<nblk(t), 256, 0, s>>>(x, ldx, h, ldh, gate, gate_ld, C, rpb, t);
}
void swiglu(const __half* a, int lda, const __half* b, int ldb, __half* y, int ldy, int rows, int C, cudaStream_t s) {
  const int64_t t = int64_t(rows) * C;
  if (t > 0) k_swiglu<<<nblk(t), 256, 0, s>>>(a, lda, b, ldb, y, ldy, C, t);
}
void add_row(__half* x, int ld, const float* v, int rows, int C, cudaStream_t s) {
  const int64_t t = int64_t(rows) * C;
  if (t > 0) k_add_row<<<nblk(t), 256, 0, s>>>(x, ld, v, C, t);
}
void add_table(__half* x, int ld, const float* tb, int rows, int C, int period, cudaStream_t s) {
  const int64_t t = int64_t(rows) * C;
  if (t > 0) k_add_table<<<nblk(t), 256, 0, s>>>(x, ld, tb, C, period, t);
}
void silu_f32(const float* x, float* y, int n, cudaStream_t s) { k_silu_f32<<<nblk(n), 256, 0, s>>>(x, y, n); }
void f32_to_f16(const float* x, __half* y, int64_t n, cudaStream_t s) {
  if (n > 0) k_f2h<<<nblk(n), 256, 0, s>>>(x, y, n);
}
void f16_to_f32(const __half* x, float* y, int64_t n, cudaStream_t s) {
  if (n > 0) k_h2f<<<nblk(n), 256, 0, s>>>(x, y, n);
}
void copy_rows(const __half* x, int ldx, __half* y, int ldy, int rows, int C, cudaStream_t s) {
  const int64_t t = int64_t(rows) * C;
  if (t > 0) k_copy_rows<<<nblk(t), 256, 0, s>>>(x, ldx, y, ldy, C, t);
}
void axpby_f32(const float* x, float a, float* y, float b, int64_t n, cudaStream_t s) {
  if (n > 0) k_axpby<<<nblk(n), 256, 0, s>>>(x, a, y, b, n);
}
void cfg_mix(float* cond, const float* uncond, float st, int64_t n, cudaStream_t s) {
  if (n > 0) k_cfg<<<nblk(n), 256, 0, s>>>(cond, uncond, st, n);
}

}  // namespace s3dnn
