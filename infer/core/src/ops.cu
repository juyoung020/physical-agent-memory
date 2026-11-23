// pam-infer core 직접 연산: 텐서 코어 GEMM(WMMA), flash 식 주의, 퓨즈드 LN · RoPE, 조각 묻기 등
#include <mma.h>

#include "pam/ops.hpp"
#include "pam/safetensors.hpp"

namespace pam::ops {

using namespace nvcuda;

namespace {
constexpr int BM = 64, BN = 64, BK = 32, PAD = 8;

__device__ __forceinline__ float act_f(float v, int a) {
  switch (a) {
    case 1: return 0.5f * v * (1.f + erff(v * 0.70710678f));
    case 2: return 0.5f * v * (1.f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
    case 3: return v / (1.f + __expf(-v));
    case 4: return fmaxf(v, 0.f);
    default: return v;
  }
}

// 블록 = C 의 64×64 칸, 워프 4 개(2×2), 워프마다 32×32 = 16×16 조각 2×2
__global__ void __launch_bounds__(128) k_gemm(const __half* __restrict__ A, int lda, const __half* __restrict__ W, const float* __restrict__ bias,
                                              void* C, int ldc, int out_f32, const __half* __restrict__ res, int M, int N, int K, int act,
                                              const float* __restrict__ colscale) {
  __shared__ __align__(32) __half As[BM][BK + PAD];
  __shared__ __align__(32) __half Ws[BN][BK + PAD];
  __shared__ __align__(32) float Cs[BM][BN + 4];
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int tid = threadIdx.x, warp = tid / 32, wm = warp / 2, wn = warp % 2;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.f);
  for (int k0 = 0; k0 < K; k0 += BK) {
    // 타일 읽기: 64 행 × 32 열 = 행마다 8 원소 묶음 4 개 → 스레드 128 개가 2 묶음씩
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * 128, r = idx / 4, c = (idx % 4) * 8;
      uint4 va = make_uint4(0, 0, 0, 0), vw = make_uint4(0, 0, 0, 0);
      const int gr = m0 + r, gk = k0 + c, gn = n0 + r;
      if (gr < M && gk + 8 <= K) va = *reinterpret_cast<const uint4*>(A + int64_t(gr) * lda + gk);
      if (gn < N && gk + 8 <= K) vw = *reinterpret_cast<const uint4*>(W + int64_t(gn) * K + gk);
      *reinterpret_cast<uint4*>(&As[r][c]) = va;
      *reinterpret_cast<uint4*>(&Ws[r][c]) = vw;
    }
    __syncthreads();
    for (int kk = 0; kk < BK; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb[2];
      for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(fa[i], &As[wm * 32 + i * 16][kk], BK + PAD);
      for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(fb[j], &Ws[wn * 32 + j * 16][kk], BK + PAD);
      for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
    }
    __syncthreads();
  }
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j) wmma::store_matrix_sync(&Cs[wm * 32 + i * 16][wn * 32 + j * 16], acc[i][j], BN + 4, wmma::mem_row_major);
  __syncthreads();
  for (int e = tid; e < BM * BN; e += 128) {
    const int r = e / BN, c = e % BN, gr = m0 + r, gc = n0 + c;
    if (gr >= M || gc >= N) continue;
    float v = Cs[r][c] + (bias ? bias[gc] : 0.f);
    v = act_f(v, act);
    if (colscale) v *= colscale[gc];
    if (res) v += __half2float(res[int64_t(gr) * ldc + gc]);
    if (out_f32) static_cast<float*>(C)[int64_t(gr) * ldc + gc] = v;
    else static_cast<__half*>(C)[int64_t(gr) * ldc + gc] = __float2half(v);
  }
}

// flash 식 주의: 블록 = (질의 64 개, b·h), 스레드 하나 = 질의 하나. 키 · 값 64 개씩 공유 메모리로, 온라인 softmax(F32)
template <int D>
__global__ void __launch_bounds__(64) k_attn(const __half* __restrict__ q, Strides sq, const __half* __restrict__ k, Strides sk,
                                             const __half* __restrict__ v, Strides sv, __half* o, Strides so, int H, int Nq, int Nk, float scale,
                                             const float* __restrict__ bias) {
  constexpr int T = 64;
  __shared__ __half Ks[T][D];
  __shared__ __half Vs[T][D];
  const int bh = blockIdx.y, b = bh / H, h = bh % H;
  const int i = blockIdx.x * T + threadIdx.x;
  float qr[D], acc[D];
  const bool live = i < Nq;
  if (live) {
    const __half* qp = q + b * sq.b + h * sq.h + int64_t(i) * sq.n;
    for (int d = 0; d < D; ++d) {
      qr[d] = __half2float(qp[d]) * scale;
      acc[d] = 0.f;
    }
  }
  float m = -1e30f, l = 0.f;
  for (int j0 = 0; j0 < Nk; j0 += T) {
    const int nt = min(T, Nk - j0);
    for (int e = threadIdx.x; e < T * D / 8; e += T) {
      const int r = e / (D / 8), c = (e % (D / 8)) * 8;
      uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
      if (r < nt) {
        kv = *reinterpret_cast<const uint4*>(k + b * sk.b + h * sk.h + int64_t(j0 + r) * sk.n + c);
        vv = *reinterpret_cast<const uint4*>(v + b * sv.b + h * sv.h + int64_t(j0 + r) * sv.n + c);
      }
      *reinterpret_cast<uint4*>(&Ks[r][c]) = kv;
      *reinterpret_cast<uint4*>(&Vs[r][c]) = vv;
    }
    __syncthreads();
    if (live) {
      for (int j = 0; j < nt; ++j) {
        float s = 0.f;
#pragma unroll
        for (int d = 0; d < D; d += 2) {
          const float2 kk = __half22float2(*reinterpret_cast<const __half2*>(&Ks[j][d]));
          s += qr[d] * kk.x + qr[d + 1] * kk.y;
        }
        if (bias) s += bias[(int64_t(h) * Nq + i) * Nk + j0 + j];
        const float mn = fmaxf(m, s), c = __expf(m - mn), p = __expf(s - mn);
        l = l * c + p;
#pragma unroll
        for (int d = 0; d < D; d += 2) {
          const float2 vv = __half22float2(*reinterpret_cast<const __half2*>(&Vs[j][d]));
          acc[d] = acc[d] * c + p * vv.x;
          acc[d + 1] = acc[d + 1] * c + p * vv.y;
        }
        m = mn;
      }
    }
    __syncthreads();
  }
  if (live) {
    __half* op = o + b * so.b + h * so.h + int64_t(i) * so.n;
    const float inv = 1.f / l;
    for (int d = 0; d < D; ++d) op[d] = __float2half(acc[d] * inv);
  }
}

__global__ void k_ln(const __half* x, const __half* res, __half* res_out, const float* g, const float* bb, __half* y, int dim, float eps, int rms) {
  const int64_t r = blockIdx.x;
  __shared__ float s1[256], s2[256];
  float a = 0, q = 0;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    float v = __half2float(x[r * dim + i]) + (res ? __half2float(res[r * dim + i]) : 0.f);
    if (res_out) res_out[r * dim + i] = __float2half(v);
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
  const float mean = rms ? 0.f : s1[0] / dim, inv = rsqrtf(s2[0] / dim - mean * mean + eps);
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    float v = __half2float(x[r * dim + i]) + (res ? __half2float(res[r * dim + i]) : 0.f);
    v = (v - mean) * inv * g[i] + (bb && !rms ? bb[i] : 0.f);
    y[r * dim + i] = __float2half(v);
  }
}

__global__ void k_rope(__half* x, int64_t ld, int rows, int H, int D, const float* c, const float* sn, int inter, int off) {
  const int half = D / 2;
  const int64_t idx = blockIdx.x * int64_t(blockDim.x) + threadIdx.x, total = int64_t(rows) * H * half;
  if (idx >= total) return;
  const int p = int(idx % half), h = int((idx / half) % H), r = int(idx / (int64_t(half) * H));
  __half* xr = x + int64_t(r) * ld + int64_t(h) * D;
  const int i0 = inter ? 2 * p : p, i1 = inter ? 2 * p + 1 : p + half;
  const float a = __half2float(xr[i0]), b = __half2float(xr[i1]), cc = c[(r + off) * half + p], ss = sn[(r + off) * half + p];
  xr[i0] = __float2half(a * cc - b * ss);
  xr[i1] = __float2half(b * cc + a * ss);
}

__global__ void k_patch(const __half* img, int C, int Hh, int Ww, int p, __half* out, int64_t total) {
  const int64_t idx = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (idx >= total) return;
  const int K = C * p * p, gw = Ww / p, gh = Hh / p;
  const int kk = int(idx % K);
  const int64_t row = idx / K;
  const int px = int(row % gw), py = int((row / gw) % gh), b = int(row / (int64_t(gw) * gh));
  const int c = kk / (p * p), yy = (kk / p) % p, xx = kk % p;
  out[idx] = img[((int64_t(b) * C + c) * Hh + py * p + yy) * Ww + px * p + xx];
}
__global__ void k_add(const __half* a, const __half* b, __half* y, int64_t n) {
  int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i < n) y[i] = __float2half(__half2float(a[i]) + __half2float(b[i]));
}
__global__ void k_axpy(__half* y, const __half* x, float a, int64_t n) {
  int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i < n) y[i] = __float2half(__half2float(y[i]) + a * __half2float(x[i]));
}
__global__ void k_act(__half* x, int64_t n, int a) {
  int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i < n) x[i] = __float2half(act_f(__half2float(x[i]), a));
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
__global__ void k_h2f(const __half* x, float* y, int64_t n) {
  int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i < n) y[i] = __half2float(x[i]);
}
__global__ void k_f2h(const float* x, __half* y, int64_t n) {
  int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i < n) y[i] = __float2half(x[i]);
}
__global__ void k_gather(const __half* x, const int* idx, __half* y, int dim) {
  const int r = blockIdx.x;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) y[int64_t(r) * dim + i] = x[int64_t(idx[r]) * dim + i];
}
inline int nb(int64_t n) { return int((n + 255) / 256); }
}  // namespace

void gemm(const __half* A, int lda, const __half* W, const float* bias, void* C, int ldc, bool out_f32, const __half* res, int M, int N, int K,
          Act a, cudaStream_t s) {
  PAM_CHECK(K % 8 == 0, "gemm: K=%d must be a multiple of 8", K);
  dim3 g((N + BN - 1) / BN, (M + BM - 1) / BM);
  k_gemm<<<g, 128, 0, s>>>(A, lda, W, bias, C, ldc, out_f32, res, M, N, K, int(a), nullptr);
  prof().launch();
}
void gemm_ls(const __half* A, int lda, const __half* W, const float* bias, const float* colscale, void* C, int ldc, bool out_f32, const __half* res,
             int M, int N, int K, Act a, cudaStream_t s) {
  PAM_CHECK(K % 8 == 0, "gemm: K=%d must be a multiple of 8", K);
  dim3 g((N + BN - 1) / BN, (M + BM - 1) / BM);
  k_gemm<<<g, 128, 0, s>>>(A, lda, W, bias, C, ldc, out_f32, res, M, N, K, int(a), colscale);
  prof().launch();
}
void attention_strided(const __half* q, Strides sq, const __half* k, Strides sk, const __half* v, Strides sv, __half* o, Strides so, int B, int H,
                       int Nq, int Nk, int D, float scale, const float* bias, cudaStream_t s) {
  dim3 g((Nq + 63) / 64, B * H);
  switch (D) {
    case 16: k_attn<16><<<g, 64, 0, s>>>(q, sq, k, sk, v, sv, o, so, H, Nq, Nk, scale, bias); break;
    case 32: k_attn<32><<<g, 64, 0, s>>>(q, sq, k, sk, v, sv, o, so, H, Nq, Nk, scale, bias); break;
    case 64: k_attn<64><<<g, 64, 0, s>>>(q, sq, k, sk, v, sv, o, so, H, Nq, Nk, scale, bias); break;
    case 80: k_attn<80><<<g, 64, 0, s>>>(q, sq, k, sk, v, sv, o, so, H, Nq, Nk, scale, bias); break;
    case 128: k_attn<128><<<g, 64, 0, s>>>(q, sq, k, sk, v, sv, o, so, H, Nq, Nk, scale, bias); break;
    default: PAM_CHECK(false, "attention: head dim %d not compiled (16/32/64/80/128)", D);
  }
  prof().launch();
}
void attention(const __half* q, const __half* k, const __half* v, __half* o, int B, int H, int Nq, int Nk, int D, float scale, cudaStream_t s) {
  Strides sq{int64_t(H) * Nq * D, int64_t(Nq) * D, D}, sk{int64_t(H) * Nk * D, int64_t(Nk) * D, D};
  attention_strided(q, sq, k, sk, v, sk, o, sq, B, H, Nq, Nk, D, scale, nullptr, s);
}
void layernorm(const __half* x, const __half* res, __half* res_out, const float* g, const float* b, __half* y, int rows, int dim, float eps, bool rms,
               cudaStream_t s) {
  k_ln<<<rows, 256, 0, s>>>(x, res, res_out, g, b, y, dim, eps, rms);
  prof().launch();
}
void rope(__half* x, int64_t ld, int rows, int H, int D, const float* c, const float* sn, bool inter, int off, cudaStream_t s) {
  const int64_t total = int64_t(rows) * H * (D / 2);
  k_rope<<<nb(total), 256, 0, s>>>(x, ld, rows, H, D, c, sn, inter, off);
  prof().launch();
}
void patchify(const __half* img, int B, int C, int Hh, int Ww, int p, __half* out, cudaStream_t s) {
  const int64_t total = int64_t(B) * (Hh / p) * (Ww / p) * C * p * p;
  k_patch<<<nb(total), 256, 0, s>>>(img, C, Hh, Ww, p, out, total);
  prof().launch();
}
void add(const __half* a, const __half* b, __half* y, int64_t n, cudaStream_t s) {
  k_add<<<nb(n), 256, 0, s>>>(a, b, y, n);
  prof().launch();
}
void scale_add(__half* y, const __half* x, float a, int64_t n, cudaStream_t s) {
  k_axpy<<<nb(n), 256, 0, s>>>(y, x, a, n);
  prof().launch();
}
void act(__half* x, int64_t n, Act a, cudaStream_t s) {
  k_act<<<nb(n), 256, 0, s>>>(x, n, int(a));
  prof().launch();
}
void l2norm(float* x, int rows, int dim, cudaStream_t s) {
  k_l2<<<rows, 256, 0, s>>>(x, dim);
  prof().launch();
}
void to_f32(const __half* x, float* y, int64_t n, cudaStream_t s) {
  k_h2f<<<nb(n), 256, 0, s>>>(x, y, n);
  prof().launch();
}
void to_f16(const float* x, __half* y, int64_t n, cudaStream_t s) {
  k_f2h<<<nb(n), 256, 0, s>>>(x, y, n);
  prof().launch();
}
void gather_rows(const __half* x, const int* idx, __half* y, int rows, int dim, cudaStream_t s) {
  k_gather<<<rows, 256, 0, s>>>(x, idx, y, dim);
  prof().launch();
}
void copy2d(const void* src, int64_t sld, void* dst, int64_t dld, int64_t row_bytes, int rows, cudaStream_t s) {
  PAM_CUDA(cudaMemcpy2DAsync(dst, dld, src, sld, row_bytes, rows, cudaMemcpyDeviceToDevice, s));
}

Tensor Weights::h(const std::string& name) { return st->to_device(name, DType::F16, *s); }
Tensor Weights::f(const std::string& name) { return st->to_device(name, DType::F32, *s); }

}  // namespace pam::ops
