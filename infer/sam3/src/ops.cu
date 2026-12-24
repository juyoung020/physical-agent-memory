// SAM 3 직접 CUDA 연산(GEMM · 주의 밖의 것): 정규화 · RoPE · 합성곱(작은 것) · 사진/마스크 · 검출기 도우미
#include <algorithm>
#include <cmath>
#include <cstdlib>

#include "kern.hpp"
#include "pam/common.hpp"

namespace sam3 {

void count_launch(int n) {
  pam::prof().launch(n);
  static const bool dbg = getenv("SAM3_DEBUG") != nullptr;
  if (dbg) {  // 앞 커널의 실패를 바로 잡음(느림)
    cudaError_t e = cudaDeviceSynchronize();
    if (e == cudaSuccess) e = cudaGetLastError();
    S3_CHECK(e == cudaSuccess, "kernel failed: %s", cudaGetErrorString(e));
  }
}

static inline int nblk(int64_t n, int t = 256) { return int((n + t - 1) / t); }

// ---------------- LayerNorm: 워프 하나 = 행 하나 ----------------
template <class T>
__device__ __forceinline__ float ldf(const T* p);
template <>
__device__ __forceinline__ float ldf<float>(const float* p) { return *p; }
template <>
__device__ __forceinline__ float ldf<__half>(const __half* p) { return __half2float(*p); }

template <class T>
__global__ void k_ln(const T* x, __half* y, const float* g, const float* b, int rows, int dim, float eps, const __half* add, int per,
                     __half* y2) {
  const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (r >= rows) return;
  const T* xr = x + int64_t(r) * dim;
  float s = 0.f, ss = 0.f;
  for (int c = lane; c < dim; c += 32) s += ldf(xr + c);
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
  const float mean = s / dim;
  for (int c = lane; c < dim; c += 32) {
    const float d = ldf(xr + c) - mean;
    ss += d * d;
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
  const float inv = rsqrtf(ss / dim + eps);
  __half* yr = y + int64_t(r) * dim;
  const __half* ar = add ? add + int64_t(per ? r % per : r) * dim : nullptr;
  __half* y2r = y2 ? y2 + int64_t(r) * dim : nullptr;
  for (int c = lane; c < dim; c += 32) {
    const float v = (ldf(xr + c) - mean) * inv * g[c] + b[c];
    yr[c] = __float2half_rn(v);
    if (ar) y2r[c] = __float2half_rn(v + __half2float(ar[c]));
  }
}
void layernorm(cudaStream_t s, const float* x, __half* y, const float* g, const float* b, int rows, int dim, float eps, const __half* add,
               int per, __half* y2) {
  count_launch();
  k_ln<float><<<(rows + 7) / 8, 256, 0, s>>>(x, y, g, b, rows, dim, eps, add, per, y2);
}
void layernorm(cudaStream_t s, const __half* x, __half* y, const float* g, const float* b, int rows, int dim, float eps, const __half* add,
               int per, __half* y2) {
  count_launch();
  k_ln<__half><<<(rows + 7) / 8, 256, 0, s>>>(x, y, g, b, rows, dim, eps, add, per, y2);
}

// 층 정규화 뒤 원소 일을 한 번에(따로 돌린 결과와 비트까지 같음):
// MODE 1 = y(f16) · y32 = f32(y) · y2 = f16(f32(y) + add[r % per]) (layernorm → to_f32 → add_f16),
// MODE 2 = y = f16(gelu(f32(f16(v)))) (layernorm → gelu_inplace)
template <class T, int MODE>
__global__ void k_ln_ew(const T* x, __half* y, const float* g, const float* b, int rows, int dim, float eps, const __half* add, int per,
                        float* y32, __half* y2) {
  const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (r >= rows) return;
  const T* xr = x + int64_t(r) * dim;
  float s = 0.f, ss = 0.f;
  for (int c = lane; c < dim; c += 32) s += ldf(xr + c);
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
  const float mean = s / dim;
  for (int c = lane; c < dim; c += 32) {
    const float d = ldf(xr + c) - mean;
    ss += d * d;
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
  const float inv = rsqrtf(ss / dim + eps);
  __half* yr = y + int64_t(r) * dim;
  for (int c = lane; c < dim; c += 32) {
    const float v = (ldf(xr + c) - mean) * inv * g[c] + b[c];
    const __half h = __float2half_rn(v);
    if constexpr (MODE == 1) {
      yr[c] = h;
      const float f = __half2float(h);
      y32[int64_t(r) * dim + c] = f;
      y2[int64_t(r) * dim + c] = __float2half_rn(f + __half2float(add[int64_t(r % per) * dim + c]));
    } else {
      const float f = __half2float(h);
      yr[c] = __float2half_rn(0.5f * f * (1.f + erff(f * 0.70710678118654752f)));
    }
  }
}
void layernorm_keys(cudaStream_t s, const float* x, __half* y, const float* g, const float* b, int rows, int dim, float eps, const __half* add,
                    int per, float* y32, __half* y2) {
  count_launch();
  k_ln_ew<float, 1><<<(rows + 7) / 8, 256, 0, s>>>(x, y, g, b, rows, dim, eps, add, per, y32, y2);
}
void layernorm_gelu(cudaStream_t s, const __half* x, __half* y, const float* g, const float* b, int rows, int dim, float eps) {
  count_launch();
  k_ln_ew<__half, 2><<<(rows + 7) / 8, 256, 0, s>>>(x, y, g, b, rows, dim, eps, nullptr, 1, nullptr, nullptr);
}

// ---------------- 원소 ----------------
__global__ void k_to_f32(const __half* x, float* y, int64_t n, const __half* add, int64_t per) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= n) return;
  float v = __half2float(x[i]);
  if (add) v += __half2float(add[per ? i % per : i]);
  y[i] = v;
}
void to_f32(cudaStream_t s, const __half* x, float* y, int64_t n, const __half* add, int64_t per) {
  count_launch();
  k_to_f32<<<nblk(n), 256, 0, s>>>(x, y, n, add, per);
}
__global__ void k_to_f16(const float* x, __half* y, int64_t n) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i < n) y[i] = __float2half_rn(x[i]);
}
void to_f16(cudaStream_t s, const float* x, __half* y, int64_t n) {
  count_launch();
  k_to_f16<<<nblk(n), 256, 0, s>>>(x, y, n);
}
__global__ void k_add16(const __half* a, const __half* b, __half* y, int64_t n, int64_t per) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i < n) y[i] = __float2half_rn(__half2float(a[i]) + __half2float(b[per ? i % per : i]));
}
void add_f16(cudaStream_t s, const __half* a, const __half* b, __half* y, int64_t n, int64_t per) {
  count_launch();
  k_add16<<<nblk(n), 256, 0, s>>>(a, b, y, n, per);
}
__global__ void k_gelu(__half* x, int64_t n) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i < n) {
    const float v = __half2float(x[i]);
    x[i] = __float2half_rn(0.5f * v * (1.f + erff(v * 0.70710678118654752f)));
  }
}
void gelu_inplace(cudaStream_t s, __half* x, int64_t n) {
  count_launch();
  k_gelu<<<nblk(n), 256, 0, s>>>(x, n);
}
__global__ void k_scale_cols(__half* x, const float* sc, int64_t n, int C) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i < n) x[i] = __float2half_rn(__half2float(x[i]) * sc[i % C]);
}
void scale_cols(cudaStream_t s, __half* x, const float* sc, int64_t rows, int C) {
  count_launch();
  k_scale_cols<<<nblk(rows * C), 256, 0, s>>>(x, sc, rows * C, C);
}

// ---------------- RoPE(짝 회전) ----------------
__global__ void k_rope(__half* x, int64_t ld, int rows, int H, int D, const float* cs, const float* sn, int per) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  const int P = D / 2;
  const int64_t tot = int64_t(rows) * H * P;
  if (i >= tot) return;
  const int p = int(i % P);
  const int64_t rh = i / P;
  const int h = int(rh % H), r = int(rh / H);
  const int tr = per ? r % per : r;
  const float c = cs[int64_t(tr) * P + p], sv = sn[int64_t(tr) * P + p];
  __half2* q = reinterpret_cast<__half2*>(x + int64_t(r) * ld + h * D + 2 * p);
  const float2 v = __half22float2(*q);
  *q = __floats2half2_rn(v.x * c - v.y * sv, v.y * c + v.x * sv);
}
// 키 판: 배치마다 Nk 행, 앞 rot 행만 회전(표 행 = (r % Nk) % per), 나머지(물체 포인터)는 그대로
__global__ void k_rope_keys(__half* x, int64_t ld, int rows, int D, const float* cs, const float* sn, int per, int Nk, int rot) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  const int P = D / 2;
  if (i >= int64_t(rows) * P) return;
  const int p = int(i % P), r = int(i / P), rk = r % Nk;
  if (rk >= rot) return;
  const int tr = rk % per;
  const float c = cs[int64_t(tr) * P + p], sv = sn[int64_t(tr) * P + p];
  __half2* q = reinterpret_cast<__half2*>(x + int64_t(r) * ld + 2 * p);
  const float2 v = __half22float2(*q);
  *q = __floats2half2_rn(v.x * c - v.y * sv, v.y * c + v.x * sv);
}
void rope_keys(cudaStream_t s, __half* x, int64_t ld, int rows, int D, const float* cos, const float* sin, int per, int Nk, int rot) {
  count_launch();
  k_rope_keys<<<nblk(int64_t(rows) * D / 2), 256, 0, s>>>(x, ld, rows, D, cos, sin, per, Nk, rot);
}
void rope(cudaStream_t s, __half* x, int64_t ld, int rows, int H, int D, const float* cos, const float* sin, int per) {
  count_launch();
  k_rope<<<nblk(int64_t(rows) * H * D / 2), 256, 0, s>>>(x, ld, rows, H, D, cos, sin, per);
}

// ---------------- GroupNorm(NHWC) + ReLU ----------------
// 1) 많은 블록이 (배치, 무리) 별 합 · 제곱합을 원자적으로 더함(f64) 2) 원소마다 정규화
__global__ void k_gn_stats(const __half* x, double* acc, int HW, int C, int G, int64_t per_b) {
  const int b = blockIdx.y, cg = C / G;
  const __half* xb = x + int64_t(b) * per_b;
  float s[8] = {0, 0, 0, 0, 0, 0, 0, 0}, ss[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  // 스레드는 (화소, 8 채널 묶음) 을 맡음: C 가 8 의 배수이고 G ≤ 8 · cg 가 8 의 배수
  const int64_t nvec = int64_t(HW) * (C / 8);
  for (int64_t v = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; v < nvec; v += int64_t(gridDim.x) * blockDim.x) {
    const int c8 = int(v % (C / 8)) * 8;
    const int g = c8 / cg;
    const uint4 raw = *reinterpret_cast<const uint4*>(xb + v * 8);
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f = __half22float2(h2[k]);
      s[g] += f.x + f.y;
      ss[g] += f.x * f.x + f.y * f.y;
    }
  }
  for (int g = 0; g < G; ++g) {
    float a = s[g], q = ss[g];
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) a += __shfl_xor_sync(0xffffffff, a, o2), q += __shfl_xor_sync(0xffffffff, q, o2);
    if ((threadIdx.x & 31) == 0) {
      atomicAdd(&acc[(b * G + g) * 2], double(a));
      atomicAdd(&acc[(b * G + g) * 2 + 1], double(q));
    }
  }
}
__global__ void k_gn_apply(const __half* x, __half* y, const double* acc, const float* g, const float* bb, int HW, int C, int G, float eps,
                           int64_t n) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= n) return;
  const int c = int(i % C), b = int(i / (int64_t(HW) * C)), gi = c / (C / G);
  const double cnt = double(HW) * (C / G);
  const double mean = acc[(b * G + gi) * 2] / cnt, var = fmax(acc[(b * G + gi) * 2 + 1] / cnt - mean * mean, 0.0);
  const float v = float((__half2float(x[i]) - mean) * rsqrt(var + eps)) * g[c] + bb[c];
  y[i] = __float2half_rn(fmaxf(v, 0.f));
}
void groupnorm_relu(cudaStream_t s, const __half* x, __half* y, const float* g, const float* b, int B, int HW, int C, int G, float eps,
                    double* acc) {
  S3_CHECK(G <= 8 && C % 8 == 0 && (C / G) % 8 == 0, "groupnorm: C=%d G=%d", C, G);
  count_launch(3);
  S3_CUDA(cudaMemsetAsync(acc, 0, sizeof(double) * 2 * B * G, s));
  k_gn_stats<<<dim3(256, B), 256, 0, s>>>(x, acc, HW, C, G, int64_t(HW) * C);
  const int64_t n = int64_t(B) * HW * C;
  k_gn_apply<<<nblk(n), 256, 0, s>>>(x, y, acc, g, b, HW, C, G, eps, n);
}

__global__ void k_up2_add(const __half* in, const __half* skip, __half* out, int H, int W, int C, int64_t n, int64_t sper) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= n) return;
  const int c = int(i % C);
  int64_t p = i / C;
  const int OW = 2 * W, OH = 2 * H;
  const int x = int(p % OW);
  p /= OW;
  const int y = int(p % OH), b = int(p / OH);
  const float v = __half2float(in[((int64_t(b) * H + y / 2) * W + x / 2) * C + c]) + __half2float(skip[i % sper]);
  out[i] = __float2half_rn(v);
}
void up2_add(cudaStream_t s, const __half* in, const __half* skip, __half* out, int B, int H, int W, int C) {
  count_launch();
  const int64_t n = int64_t(B) * 4 * H * W * C;
  k_up2_add<<<nblk(n), 256, 0, s>>>(in, skip, out, H, W, C, n, int64_t(4) * H * W * C);
}
// 창 순서([wy][wx][ly][lx], 창 24) f32 → 래스터 NHWC f16 (72x72)
__global__ void k_win2ras(const float* x, __half* y, int C, int G, int64_t n) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= n) return;
  const int c = int(i % C), p = int(i / C), py = p / G, px = p % G;
  const int t = (((py / 24) * (G / 24) + px / 24) * 24 + py % 24) * 24 + px % 24;
  y[i] = __float2half_rn(x[int64_t(t) * C + c]);
}
void win_to_raster(cudaStream_t s, const float* x, __half* y, int C, int G) {
  count_launch();
  const int64_t n = int64_t(G) * G * C;
  k_win2ras<<<nblk(n), 256, 0, s>>>(x, y, C, G, n);
}
// x[i] += y[i]·sc[i % C]
__global__ void k_axpy_cols(__half* x, const __half* y, const float* sc, int C, int64_t n) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i < n) x[i] = __float2half_rn(__half2float(x[i]) + __half2float(y[i]) * sc[i % C]);
}
void axpy_cols(cudaStream_t s, __half* x, const __half* y, const float* sc, int C, int64_t n) {
  count_launch();
  k_axpy_cols<<<nblk(n), 256, 0, s>>>(x, y, sc, C, n);
}

__global__ void k_dw7(const __half* in, const float* w, const float* b, __half* out, int H, int W, int C, int64_t n) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= n) return;
  const int c = int(i % C);
  int64_t p = i / C;
  const int x = int(p % W);
  p /= W;
  const int y = int(p % H), bb = int(p / H);
  float acc = b[c];
  for (int ky = 0; ky < 7; ++ky) {
    const int iy = y + ky - 3;
    if (iy < 0 || iy >= H) continue;
    for (int kx = 0; kx < 7; ++kx) {
      const int ix = x + kx - 3;
      if (ix < 0 || ix >= W) continue;
      acc += __half2float(in[((int64_t(bb) * H + iy) * W + ix) * C + c]) * w[c * 49 + ky * 7 + kx];
    }
  }
  out[i] = __float2half_rn(acc);
}
void dwconv7(cudaStream_t s, const __half* in, const float* w, const float* b, __half* out, int B, int H, int W, int C) {
  count_launch();
  const int64_t n = int64_t(B) * H * W * C;
  k_dw7<<<nblk(n), 256, 0, s>>>(in, w, b, out, H, W, C, n);
}

template <class T>
__global__ void k_conv_small(const T* in, int H, int W, int Ci, const float* w, const float* b, int Co, int k, int st, int pad, __half* out,
                             int OH, int OW, int64_t n) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= n) return;
  const int co = int(i % Co);
  int64_t p = i / Co;
  const int ox = int(p % OW);
  p /= OW;
  const int oy = int(p % OH), bb = int(p / OH);
  float acc = b ? b[co] : 0.f;
  for (int ky = 0; ky < k; ++ky) {
    const int iy = oy * st - pad + ky;
    if (iy < 0 || iy >= H) continue;
    for (int kx = 0; kx < k; ++kx) {
      const int ix = ox * st - pad + kx;
      if (ix < 0 || ix >= W) continue;
      const T* ip = in + ((int64_t(bb) * H + iy) * W + ix) * Ci;
      const float* wp = w + ((int64_t(co) * k + ky) * k + kx) * Ci;
      for (int c = 0; c < Ci; ++c) acc += ldf(ip + c) * wp[c];
    }
  }
  out[i] = __float2half_rn(acc);
}
void conv_small(cudaStream_t s, const __half* in, int B, int H, int W, int Ci, const float* w, const float* b, int Co, int k, int stride,
                int pad, __half* out, int OH, int OW) {
  count_launch();
  const int64_t n = int64_t(B) * OH * OW * Co;
  k_conv_small<__half><<<nblk(n), 256, 0, s>>>(in, H, W, Ci, w, b, Co, k, stride, pad, out, OH, OW, n);
}
void conv1_f32in(cudaStream_t s, const float* in, int B, int H, int W, const float* w, const float* b, int Co, int k, int stride, int pad,
                 __half* out, int OH, int OW) {
  count_launch();
  const int64_t n = int64_t(B) * OH * OW * Co;
  k_conv_small<float><<<nblk(n), 256, 0, s>>>(in, H, W, 1, w, b, Co, k, stride, pad, out, OH, OW, n);
}

// ---------------- 사진 → 조각 행 ----------------
// torchvision(uint8, antialias) 크기 바꿈을 그대로: 가로 → 세로 두 번, 고정소수 int16 가중치, 중간 uint8 반올림.
// 가중치 표: 출력마다 (시작, 탭 4개), 정밀도 비트는 축마다
__global__ void k_resize_h_u8(const uint8_t* in, int w, int h, uint8_t* out, int ow, const int* xmin, const short* wt, int prec) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;  // (y, x, c)
  if (i >= int64_t(h) * ow * 3) return;
  const int c = int(i % 3), x = int((i / 3) % ow), y = int(i / (3 * ow));
  int acc = 1 << (prec - 1);
  const int x0 = xmin[x];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int xx = x0 + j;
    if (xx < w) acc += int(in[(int64_t(y) * w + xx) * 3 + c]) * wt[x * 4 + j];
  }
  out[i] = uint8_t(min(max(acc >> prec, 0), 255));
}
__global__ void k_resize_v_patch(const uint8_t* in, int h, __half* out, const int* ymin, const short* wt, int prec, float* dbg, int IMG) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;  // (y, x) 화소
  if (i >= int64_t(IMG) * IMG) return;
  const int y = int(i / IMG), x = int(i % IMG), NW = IMG / 336;
  const int py = y / 14, px = x / 14, ky = y % 14, kx = x % 14;
  const int t = (((py / 24) * NW + px / 24) * 24 + py % 24) * 24 + px % 24;  // 창 순서 행
  __half* o = out + int64_t(t) * (14 * 14 * 8) + (ky * 14 + kx) * 8;
  const int y0 = ymin[y];
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    int acc = 1 << (prec - 1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int yy = y0 + j;
      if (yy < h) acc += int(in[(int64_t(yy) * IMG + x) * 3 + c]) * wt[y * 4 + j];
    }
    const float u = float(min(max(acc >> prec, 0), 255));
    const float v = (u * 0.00392156862745098f - 0.5f) / 0.5f;
    o[c] = __float2half_rn(v);
    if (dbg) dbg[int64_t(c) * IMG * IMG + i] = v;
  }
#pragma unroll
  for (int c = 3; c < 8; ++c) o[c] = __float2half_rn(0.f);
}
void patch_rows(cudaStream_t s, const uint8_t* rgb, int w, int h, const ResizeTab& tx, const ResizeTab& ty, uint8_t* tmp, __half* out,
                float* dbg, int IMG) {
  count_launch(2);
  k_resize_h_u8<<<nblk(int64_t(h) * IMG * 3), 256, 0, s>>>(rgb, w, h, tmp, IMG, tx.start, tx.w, tx.prec);
  k_resize_v_patch<<<nblk(int64_t(IMG) * IMG), 256, 0, s>>>(tmp, h, out, ty.start, ty.w, ty.prec, dbg, IMG);
}

// 이미 정규화된 사진(f32 CHW 1008²) → 조각 행(일치 확인용)
__global__ void k_patch_pix(const float* pix, __half* out) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= 1008 * 1008) return;
  const int y = int(i / 1008), x = int(i % 1008);
  const int py = y / 14, px = x / 14, ky = y % 14, kx = x % 14;
  const int t = (((py / 24) * 3 + px / 24) * 24 + py % 24) * 24 + px % 24;
  __half* o = out + int64_t(t) * (14 * 14 * 8) + (ky * 14 + kx) * 8;
  for (int c = 0; c < 8; ++c) o[c] = __float2half_rn(c < 3 ? pix[int64_t(c) * 1008 * 1008 + i] : 0.f);
}
void patch_rows_pix(cudaStream_t s, const float* pix, __half* out) {
  count_launch();
  k_patch_pix<<<nblk(1008 * 1008), 256, 0, s>>>(pix, out);
}
int resize_tab_host(int in, int out, std::vector<int>& start, std::vector<short>& wt) {
  const double scale = double(in) / out, support = scale >= 1.0 ? scale : 1.0, inv = scale >= 1.0 ? 1.0 / scale : 1.0;
  std::vector<double> wd(size_t(out) * 4, 0.0);
  start.assign(out, 0);
  double wmax = 0.0;
  for (int i = 0; i < out; ++i) {
    const double center = scale * (i + 0.5);
    const int64_t xmin = std::max<int64_t>(int64_t(center - support + 0.5), 0);
    const int64_t xsize = std::min<int64_t>(int64_t(center + support + 0.5), in) - xmin;
    S3_CHECK(xsize <= 4, "resize %d->%d needs %lld taps", in, out, (long long)xsize);
    double tot = 0.0;
    for (int64_t j = 0; j < xsize; ++j) {
      const double x = std::fabs((j + xmin - center + 0.5) * inv);
      const double v = x < 1.0 ? 1.0 - x : 0.0;
      wd[size_t(i) * 4 + j] = v;
      tot += v;
    }
    for (int64_t j = 0; j < xsize; ++j) {
      if (tot != 0.0) wd[size_t(i) * 4 + j] /= tot;
      wmax = std::max(wmax, wd[size_t(i) * 4 + j]);
    }
    start[i] = int(xmin);
  }
  int prec = 0;
  for (; prec < 15; ++prec) {
    const int next = int(0.5 + wmax * (1 << (prec + 1)));
    if (next >= (1 << 15)) break;
  }
  wt.resize(wd.size());
  for (size_t k = 0; k < wd.size(); ++k) {
    const double v = wd[k] * (1 << prec);
    wt[k] = short(v < 0 ? int(-0.5 + v) : int(0.5 + v));
  }
  return prec;
}

// ---------------- 마스크 ----------------
__device__ __forceinline__ float bil(const float* m, int hi, int wi, float sy, float sx) {
  sy = fmaxf(sy, 0.f);
  sx = fmaxf(sx, 0.f);
  const int y0 = min(int(sy), hi - 1), x0 = min(int(sx), wi - 1), y1 = min(y0 + 1, hi - 1), x1 = min(x0 + 1, wi - 1);
  const float fy = sy - y0, fx = sx - x0;
  return (m[y0 * wi + x0] * (1 - fx) + m[y0 * wi + x1] * fx) * (1 - fy) + (m[y1 * wi + x0] * (1 - fx) + m[y1 * wi + x1] * fx) * fy;
}
__global__ void k_resize(const float* in, int hi, int wi, float* out, int ho, int wo, int64_t n) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= n) return;
  const int x = int(i % wo);
  const int64_t r = i / wo;
  const int y = int(r % ho), b = int(r / ho);
  out[i] = bil(in + int64_t(b) * hi * wi, hi, wi, (y + 0.5f) * float(hi) / ho - 0.5f, (x + 0.5f) * float(wi) / wo - 0.5f);
}
void resize_bilinear(cudaStream_t s, const float* in, int B, int hi, int wi, float* out, int ho, int wo) {
  count_launch();
  const int64_t n = int64_t(B) * ho * wo;
  k_resize<<<nblk(n), 256, 0, s>>>(in, hi, wi, out, ho, wo, n);
}
// 시그모이드 먼저(HF 후처리 순서), 이웃 4점에서
__global__ void k_mask_out(const float* lg, int hi, int wi, uint8_t* out, int ho, int wo, int64_t n) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= n) return;
  const int x = int(i % wo);
  const int64_t r = i / wo;
  const int y = int(r % ho), b = int(r / ho);
  const float* m = lg + int64_t(b) * hi * wi;
  const float sy = fmaxf((y + 0.5f) * float(hi) / ho - 0.5f, 0.f), sx = fmaxf((x + 0.5f) * float(wi) / wo - 0.5f, 0.f);
  const int y0 = min(int(sy), hi - 1), x0 = min(int(sx), wi - 1), y1 = min(y0 + 1, hi - 1), x1 = min(x0 + 1, wi - 1);
  const float fy = sy - y0, fx = sx - x0;
  auto sg = [](float v) { return 1.f / (1.f + __expf(-v)); };
  const float v = (sg(m[y0 * wi + x0]) * (1 - fx) + sg(m[y0 * wi + x1]) * fx) * (1 - fy) +
                  (sg(m[y1 * wi + x0]) * (1 - fx) + sg(m[y1 * wi + x1]) * fx) * fy;
  out[i] = v > 0.5f ? 1 : 0;
}
void mask_out(cudaStream_t s, const float* logits, int B, int hi, int wi, uint8_t* out, int ho, int wo) {
  count_launch();
  const int64_t n = int64_t(B) * ho * wo;
  k_mask_out<<<nblk(n), 256, 0, s>>>(logits, hi, wi, out, ho, wo, n);
}
__global__ void k_amg_init(int* st, int B, int ho, int wo) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= B) return;
  int* s = st + b * 6;
  s[0] = 0, s[1] = 0, s[2] = wo, s[3] = ho, s[4] = 0, s[5] = 0;
}
// 마스크 lg[칸·4 + k] 의 판정을 st[점·4 + k] 에: 점 = sel[칸](칸 ≥ sel[B] 이면 끝)
__global__ void k_amg_stats(const float* lg, const float* iou, const int* sel, int B, float iou_logit, int hi, int wi, int ho, int wo, float off, int* st) {
  const int slot = blockIdx.y >> 2, k = blockIdx.y & 3;
  if (k == 0 || slot >= sel[B]) return;  // 블록 전체가 같은 마스크: 함께 빠짐
  const int b = sel[slot] * 4 + k;
  if (!(iou[b] > iou_logit)) return;
  const float* m = lg + int64_t(slot * 4 + k) * hi * wi;
  int nh = 0, nl = 0, x0 = wo, y0 = ho, x1 = 0, y1 = 0;
  for (int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; i < int64_t(ho) * wo; i += int64_t(gridDim.x) * blockDim.x) {
    const int x = int(i % wo), y = int(i / wo);
    const float sy = fmaxf((y + 0.5f) * float(hi) / ho - 0.5f, 0.f), sx = fmaxf((x + 0.5f) * float(wi) / wo - 0.5f, 0.f);
    const int ya = min(int(sy), hi - 1), xa = min(int(sx), wi - 1), yb = min(ya + 1, hi - 1), xb = min(xa + 1, wi - 1);
    const float fy = sy - ya, fx = sx - xa;
    const float v = (m[ya * wi + xa] * (1 - fx) + m[ya * wi + xb] * fx) * (1 - fy) + (m[yb * wi + xa] * (1 - fx) + m[yb * wi + xb] * fx) * fy;
    nh += v > off, nl += v > -off;
    if (v > 0.f) x0 = min(x0, x), y0 = min(y0, y), x1 = max(x1, x + 1), y1 = max(y1, y + 1);
  }
  nh = __reduce_add_sync(0xffffffffu, nh), nl = __reduce_add_sync(0xffffffffu, nl);
  x0 = __reduce_min_sync(0xffffffffu, x0), y0 = __reduce_min_sync(0xffffffffu, y0);
  x1 = __reduce_max_sync(0xffffffffu, x1), y1 = __reduce_max_sync(0xffffffffu, y1);
  if ((threadIdx.x & 31) == 0) {
    int* s = st + b * 6;
    atomicAdd(&s[0], nh), atomicAdd(&s[1], nl), atomicMin(&s[2], x0), atomicMin(&s[3], y0), atomicMax(&s[4], x1), atomicMax(&s[5], y1);
  }
}
void pt_stats(cudaStream_t s, const float* masks, const float* iou, const int* sel, float iou_logit, int B, int ho, int wo, float off, int* st) {
  count_launch(2);
  k_amg_init<<<(B * 4 + 255) / 256, 256, 0, s>>>(st, B * 4, ho, wo);
  k_amg_stats<<<dim3(64, B * 4), 256, 0, s>>>(masks, iou, sel, B, iou_logit, 288, 288, ho, wo, off, st);
}
__global__ void k_memprep(float* x, int64_t n, int mode) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= n) return;
  const float v = x[i];
  x[i] = mode == 0 ? 20.f / (1.f + expf(-v)) - 10.f : mode == 1 ? (v > 0.f ? 10.f : -10.f) : (v > 0.5f ? 10.f : -10.f);
}
void mem_mask_prep(cudaStream_t s, float* x, int64_t n, int mode) {
  count_launch();
  k_memprep<<<nblk(n), 256, 0, s>>>(x, n, mode);
}
__global__ void k_fill(float* x, float v, int64_t n) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i < n) x[i] = v;
}
void fill_f32(cudaStream_t s, float* x, float v, int64_t n) {
  count_launch();
  k_fill<<<nblk(n), 256, 0, s>>>(x, v, n);
}
__global__ void k_add_flag(__half* x, const __half* v, const int* flag, int R, int C, int64_t n) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= n) return;
  const int b = int(i / (int64_t(R) * C));
  if (flag[b]) x[i] = __float2half_rn(__half2float(x[i]) + __half2float(v[i % C]));
}
void add_rows_flagged(cudaStream_t s, __half* x, const __half* v, const int* flag, int B, int R, int C) {
  count_launch();
  const int64_t n = int64_t(B) * R * C;
  k_add_flag<<<nblk(n), 256, 0, s>>>(x, v, flag, R, C, n);
}
__global__ void k_mask_u8(const float* x, uint8_t* y, int64_t n) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i < n) y[i] = x[i] > 0.f ? 1 : 0;
}
void to_mask_u8(cudaStream_t s, const float* x, uint8_t* y, int64_t n) {
  count_launch();
  k_mask_u8<<<nblk(n), 256, 0, s>>>(x, y, n);
}
__global__ void k_bin(const float* x, float* y, int64_t n) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i < n) y[i] = x[i] > 0.f ? 1.f : 0.f;
}
void binarize(cudaStream_t s, const float* x, float* y, int64_t n) {
  count_launch();
  k_bin<<<nblk(n), 256, 0, s>>>(x, y, n);
}

// ---------------- 검출기 도우미 ----------------
__global__ void k_box_sine(const float* box, __half* out, int BQ) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;  // (bq, 512)
  if (i >= BQ * 512) return;
  const int bq = i / 512, f = i % 512, part = f / 128, j = f % 128;
  const int coord = part == 0 ? 1 : part == 1 ? 0 : part;  // y, x, w, h
  const float v = box[bq * 4 + coord] * 6.283185307179586f;
  const float dt = powf(10000.f, float(2 * (j / 2)) / 128.f);
  const float a = v / dt;
  out[i] = __float2half_rn((j & 1) ? cosf(a) : sinf(a));
}
void box_sine(cudaStream_t s, const float* box, __half* out, int BQ) {
  count_launch();
  k_box_sine<<<nblk(int64_t(BQ) * 512), 256, 0, s>>>(box, out, BQ);
}

// tmp[bq][j][h]: 좌표 j(72) 의 2값(상자 가장자리까지 로그 거리) → MLP(2→256 relu→8). 스레드 하나 = (bq, j, 머리 h), 가중치는 공유 메모리
__global__ void k_rpb_mlp(const float* box, int BQ, int axis, const float* w1, const float* b1, const float* w2, const float* b2, float* tmp, int G) {
  __shared__ float sw1[512], sb1[256], sw2[2048], sb2[8];
  for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
    sw2[i] = w2[i];
    if (i < 512) sw1[i] = w1[i];
    if (i < 256) sb1[i] = b1[i];
    if (i < 8) sb2[i] = b2[i];
  }
  __syncthreads();
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= int64_t(BQ) * G * 8) return;
  const int hh = int(i % 8), j = int((i / 8) % G), bq = int(i / (8 * G));
  const float* bx = box + bq * 4;
  const float lo = axis == 0 ? bx[0] - 0.5f * bx[2] : bx[1] - 0.5f * bx[3], hi = axis == 0 ? bx[0] + 0.5f * bx[2] : bx[1] + 0.5f * bx[3];
  const float c = j / float(G);
  float d0 = (c - lo) * 8.f, d1 = (c - hi) * 8.f;
  d0 = copysignf(log2f(fabsf(d0) + 1.f) / 3.f, d0);
  d1 = copysignf(log2f(fabsf(d1) + 1.f) / 3.f, d1);
  float acc = sb2[hh];
  const float* w2r = sw2 + hh * 256;
#pragma unroll 8
  for (int k = 0; k < 256; ++k) acc += w2r[k] * fmaxf(sw1[2 * k] * d0 + sw1[2 * k + 1] * d1 + sb1[k], 0.f);
  tmp[i] = acc;
}
__global__ void k_rpb_sum(const float* tx, const float* ty, __half* bias, int Q, int G, int64_t n) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;  // [b][h][1+Q][5184]
  if (i >= n) return;
  const int pix = int(i % (G * G));
  int64_t r = i / (G * G);
  const int q1 = int(r % (Q + 1));
  r /= (Q + 1);
  const int h = int(r % 8), b = int(r / 8);
  float v = 0.f;
  if (q1 > 0) {
    const int64_t bq = int64_t(b) * Q + q1 - 1;
    v = ty[(bq * G + pix / G) * 8 + h] + tx[(bq * G + pix % G) * 8 + h];
  }
  bias[i] = __float2half_rn(v);
}
void box_rpb(cudaStream_t s, const float* box, int B, int Q, const float* wx1, const float* bx1, const float* wx2, const float* bx2,
             const float* wy1, const float* by1, const float* wy2, const float* by2, float* tmpx, float* tmpy, __half* bias, int G) {
  count_launch(3);
  const int64_t nt = int64_t(B) * Q * G * 8;
  k_rpb_mlp<<<nblk(nt), 256, 0, s>>>(box, B * Q, 0, wx1, bx1, wx2, bx2, tmpx, G);
  k_rpb_mlp<<<nblk(nt), 256, 0, s>>>(box, B * Q, 1, wy1, by1, wy2, by2, tmpy, G);
  const int64_t n = int64_t(B) * 8 * (Q + 1) * G * G;
  k_rpb_sum<<<nblk(n), 256, 0, s>>>(tmpx, tmpy, bias, Q, G, n);
}
__global__ void k_box_refine(float* box, const float* delta, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float x = fminf(fmaxf(box[i], 0.f), 1.f);
  const float inv = logf(fmaxf(x, 1e-3f) / fmaxf(1.f - x, 1e-3f));
  box[i] = 1.f / (1.f + expf(-(delta[i] + inv)));
}
void box_refine(cudaStream_t s, float* box, const float* delta, int n) {
  count_launch();
  k_box_refine<<<nblk(n), 256, 0, s>>>(box, delta, n);
}
__global__ void k_mmean(const __half* x, const float* valid, __half* out, int T, int C) {
  const int b = blockIdx.x, c = threadIdx.x;
  if (c >= C) return;
  float s = 0.f, n = 0.f;
  for (int t = 0; t < T; ++t) {
    const float v = valid[b * T + t];
    s += v * __half2float(x[(int64_t(b) * T + t) * C + c]);
    n += v;
  }
  out[b * C + c] = __float2half_rn(s / fmaxf(n, 1.f));
}
void masked_mean(cudaStream_t s, const __half* x, const float* valid, __half* out, int B, int T, int C) {
  count_launch();
  k_mmean<<<B, C, 0, s>>>(x, valid, out, T, C);
}
void repeat_rows(cudaStream_t s, const void* src, int64_t bytes, void* dst, int n) {
  for (int i = 0; i < n; ++i) S3_CUDA(cudaMemcpyAsync(static_cast<char*>(dst) + i * bytes, src, bytes, cudaMemcpyDeviceToDevice, s));
}

}  // namespace sam3
