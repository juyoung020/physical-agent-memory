// pam-infer core 커널: 전 · 후처리와 비교용 기준 구현
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <nvjpeg.h>

#include "pam/kernels.cuh"

namespace pam {

namespace {
__device__ __forceinline__ float ld(const void* p, int64_t i, DType t) {
  switch (t) {
    case DType::F32: return static_cast<const float*>(p)[i];
    case DType::F16: return __half2float(static_cast<const __half*>(p)[i]);
    case DType::BF16: return __bfloat162float(static_cast<const __nv_bfloat16*>(p)[i]);
    case DType::I64: return float(static_cast<const int64_t*>(p)[i]);
    case DType::I32: return float(static_cast<const int32_t*>(p)[i]);
    default: return float(static_cast<const uint8_t*>(p)[i]);
  }
}
__device__ __forceinline__ void st(void* p, int64_t i, DType t, float v) {
  switch (t) {
    case DType::F32: static_cast<float*>(p)[i] = v; break;
    case DType::F16: static_cast<__half*>(p)[i] = __float2half(v); break;
    case DType::BF16: static_cast<__nv_bfloat16*>(p)[i] = __float2bfloat16(v); break;
    case DType::I64: static_cast<int64_t*>(p)[i] = int64_t(v); break;
    case DType::I32: static_cast<int32_t*>(p)[i] = int32_t(v); break;
    default: static_cast<uint8_t*>(p)[i] = uint8_t(fminf(fmaxf(v + 0.5f, 0.f), 255.f));
  }
}
inline int blocks(int64_t n, int t = 256) { return int((n + t - 1) / t); }

__device__ float cubic_w(float x) {  // a = −0.75 (OpenCV · PIL bicubic)
  const float a = -0.75f;
  x = fabsf(x);
  if (x <= 1.f) return ((a + 2.f) * x - (a + 3.f)) * x * x + 1.f;
  if (x < 2.f) return ((a * x - 5.f * a) * x + 8.f * a) * x - 4.f * a;
  return 0.f;
}

struct Norm {
  float mean[3], stdv[3], scale;
};

__global__ void k_preprocess(const uint8_t* rgb, int w, int h, int x0, int y0, int cw, int ch, int ow, int oh, int rs, Norm nm,
                             DType ot, void* out) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= ow || y >= oh) return;
  const float sx = float(cw) / ow, sy = float(ch) / oh;
  const float fx = x0 + (x + 0.5f) * sx - 0.5f, fy = y0 + (y + 0.5f) * sy - 0.5f;
  float acc[3] = {0, 0, 0};
  auto px = [&](int xx, int yy, int c) {
    xx = min(max(xx, 0), w - 1);
    yy = min(max(yy, 0), h - 1);
    return float(rgb[(yy * w + xx) * 3 + c]);
  };
  if (rs == int(Resize::Area) && (sx > 1.f || sy > 1.f)) {
    const float ax = x0 + x * sx, ay = y0 + y * sy;
    int n = 0;
    for (int yy = int(ay); yy < int(ceilf(ay + sy)); ++yy)
      for (int xx = int(ax); xx < int(ceilf(ax + sx)); ++xx) {
        for (int c = 0; c < 3; ++c) acc[c] += px(xx, yy, c);
        n++;
      }
    for (int c = 0; c < 3; ++c) acc[c] /= fmaxf(n, 1);
  } else if (rs == int(Resize::Bicubic)) {
    const int ix = int(floorf(fx)), iy = int(floorf(fy));
    float wsum = 0;
    for (int j = -1; j <= 2; ++j)
      for (int i = -1; i <= 2; ++i) {
        const float wt = cubic_w(fx - (ix + i)) * cubic_w(fy - (iy + j));
        for (int c = 0; c < 3; ++c) acc[c] += wt * px(ix + i, iy + j, c);
        wsum += wt;
      }
    for (int c = 0; c < 3; ++c) acc[c] = fminf(fmaxf(acc[c] / wsum, 0.f), 255.f);
  } else {
    const float cx = fminf(fmaxf(fx, 0.f), w - 1.f), cy = fminf(fmaxf(fy, 0.f), h - 1.f);
    const int ix = int(cx), iy = int(cy);
    const float dx = cx - ix, dy = cy - iy;
    for (int c = 0; c < 3; ++c)
      acc[c] = (px(ix, iy, c) * (1 - dx) + px(ix + 1, iy, c) * dx) * (1 - dy) + (px(ix, iy + 1, c) * (1 - dx) + px(ix + 1, iy + 1, c) * dx) * dy;
  }
  for (int c = 0; c < 3; ++c) st(out, (int64_t(c) * oh + y) * ow + x, ot, (acc[c] * nm.scale - nm.mean[c]) / nm.stdv[c]);
}

__global__ void k_fill(void* out, int64_t n, DType t, float v) {
  int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i < n) st(out, i, t, v);
}

__global__ void k_cast(const void* x, DType a, void* y, DType b, int64_t n) {
  int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i < n) st(y, i, b, ld(x, i, a));
}

// 한 행 = 한 블록(256 스레드), 통계는 f32
__global__ void k_layernorm(const void* x, const float* g, const float* bb, void* y, int dim, float eps, DType t, int rms) {
  const int64_t r = blockIdx.x;
  __shared__ float s1[256], s2[256];
  float a = 0, q = 0;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    float v = ld(x, r * dim + i, t);
    a += v;
    q += v * v;
  }
  s1[threadIdx.x] = a;
  s2[threadIdx.x] = q;
  __syncthreads();
  for (int o = blockDim.x / 2; o; o >>= 1) {
    if (threadIdx.x < o) {
      s1[threadIdx.x] += s1[threadIdx.x + o];
      s2[threadIdx.x] += s2[threadIdx.x + o];
    }
    __syncthreads();
  }
  const float mean = rms ? 0.f : s1[0] / dim, var = s2[0] / dim - mean * mean;
  const float inv = rsqrtf(var + eps);
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    float v = (ld(x, r * dim + i, t) - mean) * inv * (g ? g[i] : 1.f) + (bb ? bb[i] : 0.f);
    st(y, r * dim + i, t, v);
  }
}

__global__ void k_gelu(void* x, int64_t n, int tanh_, DType t) {
  int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= n) return;
  float v = ld(x, i, t);
  v = tanh_ ? 0.5f * v * (1.f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v))) : 0.5f * v * (1.f + erff(v * 0.70710678f));
  st(x, i, t, v);
}

__global__ void k_softmax(void* x, int dim, DType t) {
  const int64_t r = blockIdx.x;
  __shared__ float sm[256];
  float m = -1e30f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) m = fmaxf(m, ld(x, r * dim + i, t));
  sm[threadIdx.x] = m;
  __syncthreads();
  for (int o = blockDim.x / 2; o; o >>= 1) {
    if (threadIdx.x < o) sm[threadIdx.x] = fmaxf(sm[threadIdx.x], sm[threadIdx.x + o]);
    __syncthreads();
  }
  m = sm[0];
  __syncthreads();
  float s = 0;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) s += expf(ld(x, r * dim + i, t) - m);
  sm[threadIdx.x] = s;
  __syncthreads();
  for (int o = blockDim.x / 2; o; o >>= 1) {
    if (threadIdx.x < o) sm[threadIdx.x] += sm[threadIdx.x + o];
    __syncthreads();
  }
  s = sm[0];
  for (int i = threadIdx.x; i < dim; i += blockDim.x) st(x, r * dim + i, t, expf(ld(x, r * dim + i, t) - m) / s);
}

__global__ void k_l2(float* x, int dim) {
  const int64_t r = blockIdx.x;
  __shared__ float sm[256];
  float s = 0;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) s += x[r * dim + i] * x[r * dim + i];
  sm[threadIdx.x] = s;
  __syncthreads();
  for (int o = blockDim.x / 2; o; o >>= 1) {
    if (threadIdx.x < o) sm[threadIdx.x] += sm[threadIdx.x + o];
    __syncthreads();
  }
  const float inv = rsqrtf(fmaxf(sm[0], 1e-24f));
  for (int i = threadIdx.x; i < dim; i += blockDim.x) x[r * dim + i] *= inv;
}

// 기준 주의: 블록 = (b·h, 질의 하나), 점수는 공유 메모리 없이 두 번 훑음
__global__ void k_attn(const float* q, const float* k, const float* v, float* o, int Nq, int Nk, int D, float scale) {
  const int bh = blockIdx.y, i = blockIdx.x;
  const float* qi = q + (int64_t(bh) * Nq + i) * D;
  const float* kb = k + int64_t(bh) * Nk * D;
  const float* vb = v + int64_t(bh) * Nk * D;
  extern __shared__ float sc[];
  for (int j = threadIdx.x; j < Nk; j += blockDim.x) {
    float s = 0;
    for (int d = 0; d < D; ++d) s += qi[d] * kb[int64_t(j) * D + d];
    sc[j] = s * scale;
  }
  __syncthreads();
  __shared__ float mx, sum;
  if (threadIdx.x == 0) {
    mx = -1e30f;
    for (int j = 0; j < Nk; ++j) mx = fmaxf(mx, sc[j]);
    sum = 0;
    for (int j = 0; j < Nk; ++j) {
      sc[j] = expf(sc[j] - mx);
      sum += sc[j];
    }
  }
  __syncthreads();
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float a = 0;
    for (int j = 0; j < Nk; ++j) a += sc[j] * vb[int64_t(j) * D + d];
    o[(int64_t(bh) * Nq + i) * D + d] = a / sum;
  }
}

__global__ void k_rope(float* x, const float* c, const float* s, int N, int D, int inter, int64_t total) {
  int64_t idx = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;  // (bhn, pair)
  const int half = D / 2;
  if (idx >= total) return;
  const int p = int(idx % half);
  const int64_t row = idx / half;
  const int n = int(row % N);
  float* xr = x + row * D;
  const int i0 = inter ? 2 * p : p, i1 = inter ? 2 * p + 1 : p + half;
  const float a = xr[i0], b = xr[i1], cc = c[n * half + p], ss = s[n * half + p];
  xr[i0] = a * cc - b * ss;
  xr[i1] = b * cc + a * ss;
}

__global__ void k_mask_up(const float* lg, int lw, int lh, int ow, int oh, float thr, uint8_t* out) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= ow || y >= oh) return;
  const float fx = fminf(fmaxf((x + 0.5f) * lw / ow - 0.5f, 0.f), lw - 1.f), fy = fminf(fmaxf((y + 0.5f) * lh / oh - 0.5f, 0.f), lh - 1.f);
  const int ix = int(fx), iy = int(fy), jx = min(ix + 1, lw - 1), jy = min(iy + 1, lh - 1);
  const float dx = fx - ix, dy = fy - iy;
  const float v = (lg[iy * lw + ix] * (1 - dx) + lg[iy * lw + jx] * dx) * (1 - dy) + (lg[jy * lw + ix] * (1 - dx) + lg[jy * lw + jx] * dx) * dy;
  out[y * ow + x] = v > thr;
}
}  // namespace

void preprocess(const uint8_t* rgb, int w, int h, int x0, int y0, int cw, int ch, int ow, int oh, Resize rs, const float mean[3],
                const float stdv[3], float scale, DType ot, void* out, cudaStream_t s) {
  Norm nm{{mean[0], mean[1], mean[2]}, {stdv[0], stdv[1], stdv[2]}, scale};
  dim3 b(16, 16), g((ow + 15) / 16, (oh + 15) / 16);
  k_preprocess<<<g, b, 0, s>>>(rgb, w, h, x0, y0, cw, ch, ow, oh, int(rs), nm, ot, out);
  PAM_CUDA(cudaGetLastError());
}

void letterbox(const uint8_t* rgb, int w, int h, int out, const float mean[3], const float stdv[3], float scale, float fill, DType ot,
               void* dst, float* used_scale, int* pad_x, int* pad_y, cudaStream_t s) {
  const float r = fminf(float(out) / w, float(out) / h);
  const int nw = int(lroundf(w * r)), nh = int(lroundf(h * r)), px = (out - nw) / 2, py = (out - nh) / 2;
  for (int c = 0; c < 3; ++c) {
    const float v = (fill * scale - mean[c]) / stdv[c];
    const size_t es = dtype_size(ot);
    k_fill<<<blocks(int64_t(out) * out), 256, 0, s>>>(static_cast<char*>(dst) + size_t(c) * out * out * es, int64_t(out) * out, ot, v);
  }
  // 안쪽 영역: 행마다 같은 출력 폭이라 한 번에(출력 NCHW 의 부분 사각형으로 쓰려고 ow=out 으로 불러 x 를 옮김)
  Norm nm{{mean[0], mean[1], mean[2]}, {stdv[0], stdv[1], stdv[2]}, scale};
  // 부분 사각형 쓰기: 임시 버퍼 없이 — 출력 포인터를 (py, px) 로 옮기고 행 간격을 out 으로 두는 대신, 간단히 전체를 다시 그림
  (void)nm;
  float* tmp = nullptr;
  PAM_CUDA(cudaMallocAsync(&tmp, size_t(3) * nw * nh * sizeof(float), s));
  preprocess(rgb, w, h, 0, 0, w, h, nw, nh, Resize::Bilinear, mean, stdv, scale, DType::F32, tmp, s);
  for (int c = 0; c < 3; ++c)
    for (int y = 0; y < 1; ++y) {
      // 행 묶음 복사: 2D 복사로 tmp[c] (nw×nh) → dst[c] (py, px) 시작, 행 간격 out
      if (ot == DType::F32)
        PAM_CUDA(cudaMemcpy2DAsync(static_cast<float*>(dst) + (size_t(c) * out + py) * out + px, out * 4, tmp + size_t(c) * nw * nh, nw * 4,
                                   nw * 4, nh, cudaMemcpyDeviceToDevice, s));
      else {
        __half* hd = nullptr;
        PAM_CUDA(cudaMallocAsync(&hd, size_t(nw) * nh * 2, s));
        k_cast<<<blocks(int64_t(nw) * nh), 256, 0, s>>>(tmp + size_t(c) * nw * nh, DType::F32, hd, DType::F16, int64_t(nw) * nh);
        PAM_CUDA(cudaMemcpy2DAsync(static_cast<__half*>(dst) + (size_t(c) * out + py) * out + px, out * 2, hd, nw * 2, nw * 2, nh,
                                   cudaMemcpyDeviceToDevice, s));
        cudaFreeAsync(hd, s);
      }
    }
  cudaFreeAsync(tmp, s);
  if (used_scale) *used_scale = r;
  if (pad_x) *pad_x = px;
  if (pad_y) *pad_y = py;
}

void decode_jpeg(const uint8_t* jpg, size_t n, Tensor& rgb, Stream& s) {
  static thread_local nvjpegHandle_t hd = nullptr;
  static thread_local nvjpegJpegState_t js = nullptr;
  if (!hd) {
    PAM_CHECK(nvjpegCreateSimple(&hd) == NVJPEG_STATUS_SUCCESS, "nvjpeg create");
    PAM_CHECK(nvjpegJpegStateCreate(hd, &js) == NVJPEG_STATUS_SUCCESS, "nvjpeg state");
  }
  int nc;
  nvjpegChromaSubsampling_t sub;
  int ws[NVJPEG_MAX_COMPONENT], hs[NVJPEG_MAX_COMPONENT];
  PAM_CHECK(nvjpegGetImageInfo(hd, jpg, n, &nc, &sub, ws, hs) == NVJPEG_STATUS_SUCCESS, "nvjpeg info");
  const int w = ws[0], h = hs[0];
  if (rgb.empty_() || !(rgb.shape() == Shape{h, w, 3})) rgb = Tensor::empty(Shape{h, w, 3}, DType::U8, s);
  nvjpegImage_t im{};
  im.channel[0] = static_cast<unsigned char*>(rgb.data());
  im.pitch[0] = size_t(w) * 3;
  PAM_CHECK(nvjpegDecode(hd, js, jpg, n, NVJPEG_OUTPUT_RGBI, &im, s.get()) == NVJPEG_STATUS_SUCCESS, "nvjpeg decode");
}

void layernorm(const void* x, const float* g, const float* b, void* y, int rows, int dim, float eps, DType t, cudaStream_t s) {
  k_layernorm<<<rows, 256, 0, s>>>(x, g, b, y, dim, eps, t, 0);
  PAM_CUDA(cudaGetLastError());
}
void rmsnorm(const void* x, const float* g, void* y, int rows, int dim, float eps, DType t, cudaStream_t s) {
  k_layernorm<<<rows, 256, 0, s>>>(x, g, nullptr, y, dim, eps, t, 1);
  PAM_CUDA(cudaGetLastError());
}
void gelu(void* x, int64_t n, bool tanh_approx, DType t, cudaStream_t s) {
  k_gelu<<<blocks(n), 256, 0, s>>>(x, n, tanh_approx, t);
  PAM_CUDA(cudaGetLastError());
}
void softmax_lastdim(void* x, int rows, int dim, DType t, cudaStream_t s) {
  k_softmax<<<rows, 256, 0, s>>>(x, dim, t);
  PAM_CUDA(cudaGetLastError());
}
void l2norm_rows(float* x, int rows, int dim, cudaStream_t s) {
  k_l2<<<rows, 256, 0, s>>>(x, dim);
  PAM_CUDA(cudaGetLastError());
}
void cast(const void* x, DType a, void* y, DType b, int64_t n, cudaStream_t s) {
  k_cast<<<blocks(n), 256, 0, s>>>(x, a, y, b, n);
  PAM_CUDA(cudaGetLastError());
}
void attention_ref(const float* q, const float* k, const float* v, float* out, int B, int H, int Nq, int Nk, int D, float scale,
                   cudaStream_t s) {
  dim3 g(Nq, B * H);
  k_attn<<<g, 128, size_t(Nk) * 4, s>>>(q, k, v, out, Nq, Nk, D, scale);
  PAM_CUDA(cudaGetLastError());
}
void rope_apply(float* x, const float* c, const float* sn, int B, int H, int N, int D, bool inter, cudaStream_t s) {
  const int64_t total = int64_t(B) * H * N * (D / 2);
  k_rope<<<blocks(total), 256, 0, s>>>(x, c, sn, N, D, inter, total);
  PAM_CUDA(cudaGetLastError());
}
void mask_upsample_threshold(const float* lg, int lw, int lh, int ow, int oh, float thr, uint8_t* out, cudaStream_t s) {
  dim3 b(16, 16), g((ow + 15) / 16, (oh + 15) / 16);
  k_mask_up<<<g, b, 0, s>>>(lg, lw, lh, ow, oh, thr, out);
  PAM_CUDA(cudaGetLastError());
}

}  // namespace pam

#include <cmath>
namespace pam {
std::vector<float> rope_table_1d(int n, int dim, float theta) {
  const int h = dim / 2;
  std::vector<float> o(size_t(2) * n * h);
  for (int p = 0; p < n; ++p)
    for (int i = 0; i < h; ++i) {
      const double f = p / std::pow(double(theta), 2.0 * i / dim);
      o[size_t(p) * h + i] = float(std::cos(f));
      o[size_t(n) * h + size_t(p) * h + i] = float(std::sin(f));
    }
  return o;
}
std::vector<float> rope_table_2d(int hh, int ww, int dim, float theta) {
  const int h = dim / 2, q = h / 2, n = hh * ww;
  std::vector<float> o(size_t(2) * n * h);
  for (int y = 0; y < hh; ++y)
    for (int x = 0; x < ww; ++x) {
      const int p = y * ww + x;
      for (int i = 0; i < h; ++i) {
        const int pos = i < q ? y : x, k = i < q ? i : i - q;
        const double f = pos / std::pow(double(theta), 2.0 * k / (dim / 2));
        o[size_t(p) * h + i] = float(std::cos(f));
        o[size_t(n) * h + size_t(p) * h + i] = float(std::sin(f));
      }
    }
  return o;
}
}  // namespace pam
