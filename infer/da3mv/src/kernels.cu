
#include <cfloat>

#include "kernels.cuh"

namespace d3 {
namespace {

constexpr int kT = 256;
inline int nb(int64_t n, int t = kT) { return int((n + t - 1) / t); }

__device__ __forceinline__ float h2f(half x) { return __half2float(x); }
template <class T> __device__ __forceinline__ T f2(float x);
template <> __device__ __forceinline__ float f2<float>(float x) { return x; }
template <> __device__ __forceinline__ half f2<half>(float x) { return __float2half_rn(x); }

__device__ __forceinline__ float block_sum(float v, float* sh) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads();
  if (l == 0) sh[w] = v;
  __syncthreads();
  float t = 0.f;
  const int nw = blockDim.x >> 5;
  for (int i = 0; i < nw; ++i) t += sh[i];
  return t;
}

// ---------------------------------------------------------------- 전처리
// OpenCV INTER_AREA(비정수 배율) 가중치: 출력 칸 d 가 덮는 입력 [d·s, (d+1)·s)
struct AreaTab {
  int i0, n;
  float w[4];
};
__device__ AreaTab area_tab(int d, double scale, int ssize) {
  AreaTab t{};
  const double fs1 = d * scale, fs2 = fs1 + scale;
  int s1 = int(ceil(fs1)), s2 = int(floor(fs2));
  s2 = min(s2, ssize - 1);
  s1 = min(s1, s2);
  const double cw = fmin(scale, ssize - fs1);
  t.n = 0;
  t.i0 = s1;
  if (s1 - fs1 > 1e-3) {
    t.i0 = s1 - 1;
    t.w[t.n++] = float((s1 - fs1) / cw);
  }
  for (int s = s1; s < s2; ++s) t.w[t.n++] = float(1.0 / cw);
  if (fs2 - s2 > 1e-3) t.w[t.n++] = float(fmin(fmin(fs2 - s2, 1.0), cw) / cw);
  return t;
}

__global__ void k_preprocess(const uint8_t* rgb, int w, int h, half* out, int W, int H) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= W * H) return;
  const int ox = i % W, oy = i / W;
  const AreaTab tx = area_tab(ox, double(w) / W, w), ty = area_tab(oy, double(h) / H, h);
  const float mean[3] = {0.485f, 0.456f, 0.406f}, stdv[3] = {0.229f, 0.224f, 0.225f};
  for (int c = 0; c < 3; ++c) {
    float acc = 0.f;
    for (int a = 0; a < ty.n; ++a) {
      float row = 0.f;
      const uint8_t* p = rgb + (size_t(ty.i0 + a) * w + tx.i0) * 3 + c;
      for (int b = 0; b < tx.n; ++b) row += tx.w[b] * float(p[b * 3]);
      acc += ty.w[a] * row;
    }
    const int u8 = min(max(__float2int_rn(acc), 0), 255);
    out[size_t(i) * 3 + c] = __float2half_rn((float(u8) / 255.f - mean[c]) / stdv[c]);
  }
}

// OpenCV INTER_CUBIC(a = -0.75, 가장자리 복제) → u8 반올림 → 정규화
__global__ void k_preprocess_cubic(const uint8_t* rgb, int w, int h, half* out, int W, int H) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= W * H) return;
  const int ox = i % W, oy = i / W;
  const float fx = (ox + 0.5f) * float(w) / W - 0.5f, fy = (oy + 0.5f) * float(h) / H - 0.5f;
  const int ix = int(floorf(fx)), iy = int(floorf(fy));
  auto cw = [](float t, float* c) {
    const float A = -0.75f;
    c[0] = ((A * (t + 1) - 5 * A) * (t + 1) + 8 * A) * (t + 1) - 4 * A;
    c[1] = ((A + 2) * t - (A + 3)) * t * t + 1;
    c[2] = ((A + 2) * (1 - t) - (A + 3)) * (1 - t) * (1 - t) + 1;
    c[3] = 1.f - c[0] - c[1] - c[2];
  };
  float cx[4], cy[4];
  cw(fx - ix, cx), cw(fy - iy, cy);
  const float mean[3] = {0.485f, 0.456f, 0.406f}, stdv[3] = {0.229f, 0.224f, 0.225f};
  for (int c = 0; c < 3; ++c) {
    float acc = 0.f;
    for (int a = 0; a < 4; ++a) {
      const int yy = min(max(iy - 1 + a, 0), h - 1);
      float row = 0.f;
      for (int b = 0; b < 4; ++b) row += cx[b] * float(rgb[(size_t(yy) * w + min(max(ix - 1 + b, 0), w - 1)) * 3 + c]);
      acc += cy[a] * row;
    }
    const int u8 = min(max(__float2int_rn(acc), 0), 255);
    out[size_t(i) * 3 + c] = __float2half_rn((float(u8) / 255.f - mean[c]) / stdv[c]);
  }
}

__global__ void k_patchify(const half* x, int B, int H, int W, half* y) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int ph = H / 14, pw = W / 14, K = 592;
  if (i >= int64_t(B) * ph * pw * K) return;
  const int col = int(i % K);
  const int64_t row = i / K;
  if (col >= 588) {
    y[i] = __float2half_rn(0.f);
    return;
  }
  const int b = int(row / (ph * pw)), p = int(row % (ph * pw));
  const int py = p / pw, px = p % pw;
  const int c = col % 3, kk = col / 3, ky = kk / 14, kx = kk % 14;
  y[i] = x[((int64_t(b) * H + py * 14 + ky) * W + px * 14 + kx) * 3 + c];
}

__global__ void k_tokens_init(const float* p, const float* bias, const float* cls, const float* pos, float* x, int B,
                              int np, int C) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t per = int64_t(np + 1) * C;
  if (i >= B * per) return;
  const int b = int(i / per);
  const int64_t j = i % per;
  const int r = int(j / C), c = int(j % C);
  x[i] = (r == 0 ? cls[c] : p[(int64_t(b) * np + r - 1) * C + c] + bias[c]) + pos[j];
}

__global__ void k_set_token0(float* x, const float* tok, int B, int T, int C) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= B * C) return;
  const int b = i / C, c = i % C;
  x[int64_t(b) * T * C + c] = tok[i];
}

// ---------------------------------------------------------------- LayerNorm(행마다 블록 하나)
template <class TO>
__global__ void k_ln(const float* x1, int ld1, int C1, const float* x2, int ld2, int C2, TO* y, int ldy, const float* g,
                     const float* b, float eps) {
  __shared__ float sh[32];
  const int64_t r = blockIdx.x;
  const float* a = x1 + r * ld1;
  const float* c = x2 ? x2 + r * ld2 : nullptr;
  const int C = C1 + C2;
  float s = 0.f;
  for (int i = threadIdx.x; i < C; i += blockDim.x) s += i < C1 ? a[i] : c[i - C1];
  const float mean = block_sum(s, sh) / C;
  float v = 0.f;
  for (int i = threadIdx.x; i < C; i += blockDim.x) {
    const float d = (i < C1 ? a[i] : c[i - C1]) - mean;
    v += d * d;
  }
  const float rstd = rsqrtf(block_sum(v, sh) / C + eps);
  TO* o = y + r * ldy;
  for (int i = threadIdx.x; i < C; i += blockDim.x) o[i] = f2<TO>(((i < C1 ? a[i] : c[i - C1]) - mean) * rstd * g[i] + b[i]);
}

__global__ void k_ln_h(const half* x, half* y, int C, const float* g, const float* b, float eps) {
  __shared__ float sh[32];
  const int64_t r = blockIdx.x;
  const half* a = x + r * C;
  float s = 0.f;
  for (int i = threadIdx.x; i < C; i += blockDim.x) s += h2f(a[i]);
  const float mean = block_sum(s, sh) / C;
  float v = 0.f;
  for (int i = threadIdx.x; i < C; i += blockDim.x) {
    const float d = h2f(a[i]) - mean;
    v += d * d;
  }
  const float rstd = rsqrtf(block_sum(v, sh) / C + eps);
  for (int i = threadIdx.x; i < C; i += blockDim.x) y[r * C + i] = __float2half_rn((h2f(a[i]) - mean) * rstd * g[i] + b[i]);
}

__device__ __forceinline__ float gelu(float x) { return 0.5f * x * (1.f + erff(x * 0.70710678118654752f)); }

__global__ void k_bias_act(const half* x, half* y, int64_t n, int C, const float* bias, int act) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v = h2f(x[i]) + (bias ? bias[i % C] : 0.f);
  if (act == kRelu) v = fmaxf(v, 0.f);
  else if (act == kGelu) v = gelu(v);
  y[i] = __float2half_rn(v);
}

__global__ void k_swiglu(const half* h, const float* bias, half* y, int64_t rows, int hid) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= rows * hid) return;
  const int64_t r = i / hid;
  const int c = int(i % hid);
  const float a = h2f(h[r * 2 * hid + c]) + (bias ? bias[c] : 0.f), b = h2f(h[r * 2 * hid + hid + c]) + (bias ? bias[hid + c] : 0.f);
  y[i] = __float2half_rn(a / (1.f + __expf(-a)) * b);
}

__global__ void k_res_add(float* r, const float* x, const float* bias, const float* gamma, int64_t n, int C) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int c = int(i % C);
  r[i] += gamma[c] * (x[i] + bias[c]);
}

__global__ void k_f2h(const float* x, int ldx, half* y, int ldy, int64_t rows, int C) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= rows * C) return;
  const int64_t r = i / C;
  const int c = int(i % C);
  y[r * ldy + c] = __float2half_rn(x[r * ldx + c]);
}

// ---------------------------------------------------------------- q/k 준비: 한 워프 = (토큰, 머리, q|k|v)
__global__ void k_qkv_prep(const half* qkv, const float* bias, const float* qg, const float* qb, const float* kg,
                           const float* kb, int rope, int global, int B, int T, int pw, int heads, half* Q, half* K,
                           half* V) {
  const int64_t wid = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t rows = int64_t(B) * T;
  if (wid >= rows * heads * 3) return;
  const int which = int(wid % 3);
  const int h = int((wid / 3) % heads);
  const int64_t row = wid / 3 / heads;
  const int C = heads * 64;
  const half* src = qkv + row * 3 * C + which * C + h * 64;
  const float* bs = bias ? bias + which * C + h * 64 : nullptr;
  float v0 = h2f(src[lane]) + (bs ? bs[lane] : 0.f), v1 = h2f(src[lane + 32]) + (bs ? bs[lane + 32] : 0.f);
  if (which < 2) {
    const float* g = which == 0 ? qg : kg;
    const float* bb = which == 0 ? qb : kb;
    if (g) {
      float s = v0 + v1;
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
      const float mean = s / 64.f;
      const float d0 = v0 - mean, d1 = v1 - mean;
      float q = d0 * d0 + d1 * d1;
      for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
      const float rstd = rsqrtf(q / 64.f + 1e-5f);
      v0 = d0 * rstd * g[lane] + bb[lane];
      v1 = d1 * rstd * g[lane + 32] + bb[lane + 32];
    }
    if (rope) {
      // 앞 32 = 세로(pos y), 뒤 32 = 가로(pos x). 각 32 안에서 j<16 은 (-x2, x1) 회전 짝 j+16
      const int t = int(row % T);
      int py = 0, px = 0;
      if (t > 0) {
        if (global) py = px = 1;
        else py = (t - 1) / pw + 1, px = (t - 1) % pw + 1;
      }
      // lane 은 dim lane(세로 절반) 과 lane+32(가로 절반)를 든다. 짝: 같은 절반 안 (lane ^ 16)
      const int j = lane & 15;
      const float inv = powf(100.f, -float(2 * j) / 32.f);
      const float a0 = float(py) * inv, a1 = float(px) * inv;
      const float p0 = __shfl_xor_sync(0xffffffffu, v0, 16), p1 = __shfl_xor_sync(0xffffffffu, v1, 16);
      const float sg = lane < 16 ? -1.f : 1.f;
      v0 = v0 * cosf(a0) + sg * p0 * sinf(a0);
      v1 = v1 * cosf(a1) + sg * p1 * sinf(a1);
    }
  }
  int64_t seq, ts, N;
  if (global) seq = 0, ts = row, N = rows;
  else seq = row / T, ts = row % T, N = T;
  half* dst = (which == 0 ? Q : which == 1 ? K : V) + ((seq * heads + h) * N + ts) * 64;
  dst[lane] = __float2half_rn(v0);
  dst[lane + 32] = __float2half_rn(v1);
}

// ---------------------------------------------------------------- 융합 주의(FA2 식, mma.sync m16n8k16, 머리 차원 64)
// 블록 = 128 질의 × 머리 하나(8 워프, 워프당 16 질의). K/V 64 열 타일을 cp.async 로 두 겹 버퍼. 점수 · P · O 는 레지스터.
constexpr int FQ = 128, FKV = 64, FLD = 72, FW = 8;
__device__ __forceinline__ uint32_t s_u32(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cpa16(void* s, const void* g, bool pred) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s_u32(s)), "l"(g), "r"(pred ? 16 : 0));
}
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(s_u32(p)));
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(s_u32(p)));
}
__device__ __forceinline__ void mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack2(float a, float b) {
  half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}

__global__ void __launch_bounds__(FW * 32) k_flash(const half* __restrict__ Q, const half* __restrict__ K,
                                                   const half* __restrict__ V, half* __restrict__ O, int heads, int N,
                                                   int ldo, float sl2) {
  extern __shared__ __align__(16) unsigned char smraw[];
  half* sQ = reinterpret_cast<half*>(smraw);
  half* sK = sQ + FQ * FLD;      // [2][64][FLD]
  half* sV = sK + 2 * FKV * FLD;  // [2][64][FLD]
  const int bh = blockIdx.y, q0 = blockIdx.x * FQ;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  const half* Qb = Q + int64_t(bh) * N * 64;
  const half* Kb = K + int64_t(bh) * N * 64;
  const half* Vb = V + int64_t(bh) * N * 64;
  for (int i = tid; i < FQ * 8; i += FW * 32) {
    const int r = i >> 3, c = (i & 7) * 8;
    const bool ok = q0 + r < N;
    cpa16(sQ + r * FLD + c, ok ? Qb + int64_t(q0 + r) * 64 + c : Qb, ok);
  }
  auto load_kv = [&](int buf, int k0) {
    for (int i = tid; i < FKV * 8; i += FW * 32) {
      const int r = i >> 3, c = (i & 7) * 8;
      const bool ok = k0 + r < N;
      cpa16(sK + (buf * FKV + r) * FLD + c, ok ? Kb + int64_t(k0 + r) * 64 + c : Kb, ok);
      cpa16(sV + (buf * FKV + r) * FLD + c, ok ? Vb + int64_t(k0 + r) * 64 + c : Vb, ok);
    }
  };
  load_kv(0, 0);
  asm volatile("cp.async.commit_group;\n" ::);
  asm volatile("cp.async.wait_group 0;\n" ::);
  __syncthreads();
  uint32_t qf[4][4];
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) ldsm4(qf[kk], sQ + (w * 16 + (lane & 15)) * FLD + kk * 16 + (lane >> 4) * 8);
  float o[8][4];
#pragma unroll
  for (int j = 0; j < 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
  float mrow[2] = {-INFINITY, -INFINITY}, lrow[2] = {0.f, 0.f};
  const int nt = (N + FKV - 1) / FKV;
  for (int t = 0; t < nt; ++t) {
    const int buf = t & 1;
    if (t + 1 < nt) load_kv(buf ^ 1, (t + 1) * FKV);
    asm volatile("cp.async.commit_group;\n" ::);
    const half* k = sK + buf * FKV * FLD;
    const half* v = sV + buf * FKV * FLD;
    float s[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t b[4];
        ldsm4(b, k + (j * 16 + (lane & 7) + ((lane >> 4) << 3)) * FLD + kk * 16 + ((lane >> 3) & 1) * 8);
        mma(s[2 * j], qf[kk], b[0], b[1]);
        mma(s[2 * j + 1], qf[kk], b[2], b[3]);
      }
    const int kbase = t * FKV + (lane & 3) * 2;
    float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const bool ok = kbase + j * 8 + (e & 1) < N;
        s[j][e] = ok ? s[j][e] * sl2 : -INFINITY;
        mx[e >> 1] = fmaxf(mx[e >> 1], s[j][e]);
      }
    float alpha[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 1));
      mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 2));
      const float mn = fmaxf(mrow[r], mx[r]);
      alpha[r] = exp2f(mrow[r] - mn);
      mrow[r] = mn;
      lrow[r] *= alpha[r];
    }
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float p = exp2f(s[j][e] - mrow[e >> 1]);
        s[j][e] = p;
        lrow[e >> 1] += p;
        o[j][e] *= alpha[e >> 1];
      }
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      uint32_t a[4] = {pack2(s[2 * kk][0], s[2 * kk][1]), pack2(s[2 * kk][2], s[2 * kk][3]),
                       pack2(s[2 * kk + 1][0], s[2 * kk + 1][1]), pack2(s[2 * kk + 1][2], s[2 * kk + 1][3])};
#pragma unroll
      for (int jn = 0; jn < 4; ++jn) {
        uint32_t b[4];
        ldsm4t(b, v + (kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * FLD + jn * 16 + (lane >> 4) * 8);
        mma(o[2 * jn], a, b[0], b[1]);
        mma(o[2 * jn + 1], a, b[2], b[3]);
      }
    }
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    lrow[r] += __shfl_xor_sync(0xffffffffu, lrow[r], 1);
    lrow[r] += __shfl_xor_sync(0xffffffffu, lrow[r], 2);
  }
  const int seq = bh / heads, h = bh % heads;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int qi = q0 + w * 16 + (lane >> 2) + r * 8;
    if (qi >= N) continue;
    const float inv = 1.f / lrow[r];
    half* op = O + (int64_t(seq) * N + qi) * ldo + h * 64 + (lane & 3) * 2;
#pragma unroll
    for (int j = 0; j < 8; ++j) *reinterpret_cast<half2*>(op + j * 8) = __floats2half2_rn(o[j][r * 2] * inv, o[j][r * 2 + 1] * inv);
  }
}

// 작은 주의: 블록 = (질의, 머리)
__global__ void k_small_attn(const half* qkv, half* o, int n, int heads, int D) {
  __shared__ float p[64];
  const int qi = blockIdx.x, h = blockIdx.y;
  const int C = heads * D;
  const float sc = rsqrtf(float(D));
  if (threadIdx.x < n) {
    const half* q = qkv + int64_t(qi) * 3 * C + h * D;
    const half* k = qkv + int64_t(threadIdx.x) * 3 * C + C + h * D;
    float s = 0.f;
    for (int d = 0; d < D; ++d) s += h2f(q[d]) * h2f(k[d]);
    p[threadIdx.x] = s * sc;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float m = -INFINITY, t = 0.f;
    for (int j = 0; j < n; ++j) m = fmaxf(m, p[j]);
    for (int j = 0; j < n; ++j) t += (p[j] = expf(p[j] - m));
    for (int j = 0; j < n; ++j) p[j] /= t;
  }
  __syncthreads();
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float a = 0.f;
    for (int j = 0; j < n; ++j) a += p[j] * h2f(qkv[int64_t(j) * 3 * C + 2 * C + h * D + d]);
    o[int64_t(qi) * C + h * D + d] = __float2half_rn(a);
  }
}

// ---------------------------------------------------------------- DPT
__global__ void k_pixel_shuffle(const half* in, const float* bias, half* out, int B, int ph, int pw, int k, int C) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int W = pw * k, H = ph * k;
  const int64_t n = int64_t(B) * H * W * C;
  if (i >= n) return;
  const int c = int(i % C);
  const int64_t pix = i / C;
  const int b = int(pix / (int64_t(H) * W));
  const int yx = int(pix % (int64_t(H) * W));
  const int y = yx / W, x = yx % W;
  const int py = y / k, ky = y % k, px = x / k, kx = x % k;
  const float v = h2f(in[((int64_t(b) * ph + py) * pw + px) * (k * k * C) + (ky * k + kx) * C + c]) + bias[c];
  out[i] = __float2half_rn(v);
}

__global__ void k_resize_ac(const half* x, int B, int Hi, int Wi, int C, half* y, int Ho, int Wo, const half* add) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(B) * Ho * Wo * C) return;
  const int c = int(i % C);
  const int64_t pix = i / C;
  const int b = int(pix / (int64_t(Ho) * Wo));
  const int oyx = int(pix % (int64_t(Ho) * Wo));
  const int oy = oyx / Wo, ox = oyx % Wo;
  const float sy = Ho > 1 ? float(Hi - 1) / float(Ho - 1) : 0.f;
  const float sx = Wo > 1 ? float(Wi - 1) / float(Wo - 1) : 0.f;
  const float fy = oy * sy, fx = ox * sx;
  const int y0 = min(int(fy), Hi - 1), x0 = min(int(fx), Wi - 1);
  const int y1 = min(y0 + 1, Hi - 1), x1 = min(x0 + 1, Wi - 1);
  const float ly = fy - y0, lx = fx - x0;
  const half* xb = x + int64_t(b) * Hi * Wi * C;
  auto at = [&](int yy, int xx) { return h2f(xb[(int64_t(yy) * Wi + xx) * C + c]); };
  const float v = (1 - ly) * ((1 - lx) * at(y0, x0) + lx * at(y0, x1)) + ly * ((1 - lx) * at(y1, x0) + lx * at(y1, x1));
  y[i] = __float2half_rn(add ? v + h2f(add[int64_t(oyx) * C + c]) : v);
}

__global__ void k_add2(const half* a, const half* b, half* y, int64_t n) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) y[i] = __float2half_rn(h2f(a[i]) + h2f(b[i]));
}

// create_uv_grid + position_grid_to_embed(omega_0 = 100) · 0.1
__global__ void k_uv_pe(half* x, int B, int h, int w, int C, float aspect) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(B) * h * w * C) return;
  const int c = int(i % C);
  const int64_t pix = i / C;
  const int yx = int(pix % (int64_t(h) * w));
  const int yy = yx / w, xx = yx % w;
  const float diag = sqrtf(aspect * aspect + 1.f);
  const float spx = aspect / diag, spy = 1.f / diag;
  const float lx = -spx * (w - 1) / w, rx = spx * (w - 1) / w;
  const float ty = -spy * (h - 1) / h, by = spy * (h - 1) / h;
  const float u = w > 1 ? lx + (rx - lx) * xx / float(w - 1) : lx;
  const float v = h > 1 ? ty + (by - ty) * yy / float(h - 1) : ty;
  const int D = C / 2, half_ = D / 2;
  const float pos = c < D ? u : v;
  const int j = c % D;
  const int k = j % half_;
  const float omega = 1.f / powf(100.f, float(k) / float(half_));
  const float e = j < half_ ? sinf(pos * omega) : cosf(pos * omega);
  x[i] = __float2half_rn(h2f(x[i]) + 0.1f * e);
}

__global__ void k_head_out(const half* x, float b0, float b1, float* depth, float* conf, int64_t n) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  depth[i] = expf(h2f(x[2 * i]) + b0);
  if (conf) conf[i] = expf(h2f(x[2 * i + 1]) + b1) + 1.f;
}

__global__ void k_resize_out(const float* s, int B, int hi, int wi, float* d, int ho, int wo, float scale) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(B) * ho * wo) return;
  const int b = int(i / (int64_t(ho) * wo));
  const int yx = int(i % (int64_t(ho) * wo));
  const int oy = yx / wo, ox = yx % wo;
  const float fy = fmaxf((oy + 0.5f) * hi / ho - 0.5f, 0.f), fx = fmaxf((ox + 0.5f) * wi / wo - 0.5f, 0.f);
  const int y0 = min(int(fy), hi - 1), x0 = min(int(fx), wi - 1);
  const int y1 = min(y0 + 1, hi - 1), x1 = min(x0 + 1, wi - 1);
  const float ly = fy - y0, lx = fx - x0;
  const float* sb = s + int64_t(b) * hi * wi;
  const float v = (1 - ly) * ((1 - lx) * sb[y0 * wi + x0] + lx * sb[y0 * wi + x1]) +
                  ly * ((1 - lx) * sb[y1 * wi + x0] + lx * sb[y1 * wi + x1]);
  d[i] = v * scale;
}

__global__ void k_unproject(const float* depth, int B, int h, int w, const float* K, const float* T, float* pts) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(B) * h * w) return;
  const int b = int(i / (int64_t(h) * w));
  const int yx = int(i % (int64_t(h) * w));
  const float u = yx % w + 0.5f, v = yx / w + 0.5f;
  const float* k = K + b * 9;
  const float* t = T + b * 16;
  const float z = depth[i];
  const float xc = (u - k[2]) / k[0] * z, yc = (v - k[5]) / k[4] * z;
  for (int r = 0; r < 3; ++r) pts[i * 3 + r] = t[r * 4] * xc + t[r * 4 + 1] * yc + t[r * 4 + 2] * z + t[r * 4 + 3];
}

}  // namespace

void preprocess(const uint8_t* rgb, int w, int h, half* out, int W, int H, cudaStream_t st) {
  if (w >= W && h >= H) k_preprocess<<<nb(W * H), kT, 0, st>>>(rgb, w, h, out, W, H);
  else k_preprocess_cubic<<<nb(W * H), kT, 0, st>>>(rgb, w, h, out, W, H);
}
void patchify(const half* x, int B, int H, int W, half* y, cudaStream_t st) {
  k_patchify<<<nb(int64_t(B) * (H / 14) * (W / 14) * 592), kT, 0, st>>>(x, B, H, W, y);
}
void tokens_init(const float* p, const float* bias, const float* cls, const float* pos, float* x, int B, int np, int C,
                 cudaStream_t st) {
  k_tokens_init<<<nb(int64_t(B) * (np + 1) * C), kT, 0, st>>>(p, bias, cls, pos, x, B, np, C);
}
void set_token0(float* x, const float* tok, int B, int T, int C, cudaStream_t st) {
  k_set_token0<<<nb(B * C), kT, 0, st>>>(x, tok, B, T, C);
}
template <class TO>
void layer_norm(const float* x1, int ld1, int C1, const float* x2, int ld2, int C2, TO* y, int ldy, int64_t rows,
                const float* g, const float* b, float eps, cudaStream_t st) {
  if (rows) k_ln<TO><<<unsigned(rows), 256, 0, st>>>(x1, ld1, C1, x2, ld2, C2, y, ldy, g, b, eps);
}
template void layer_norm<float>(const float*, int, int, const float*, int, int, float*, int, int64_t, const float*,
                                const float*, float, cudaStream_t);
template void layer_norm<half>(const float*, int, int, const float*, int, int, half*, int, int64_t, const float*,
                               const float*, float, cudaStream_t);
void layer_norm_h(const half* x, half* y, int64_t rows, int C, const float* g, const float* b, float eps, cudaStream_t st) {
  if (rows) k_ln_h<<<unsigned(rows), 128, 0, st>>>(x, y, C, g, b, eps);
}
void bias_act(const half* x, half* y, int64_t rows, int C, const float* bias, Act act, cudaStream_t st) {
  k_bias_act<<<nb(rows * C), kT, 0, st>>>(x, y, rows * C, C, bias, int(act));
}
void swiglu(const half* h, const float* bias, half* y, int64_t rows, int hid, cudaStream_t st) {
  k_swiglu<<<nb(rows * hid), kT, 0, st>>>(h, bias, y, rows, hid);
}
void res_add(float* r, const float* x, const float* bias, const float* gamma, int64_t rows, int C, cudaStream_t st) {
  k_res_add<<<nb(rows * C), kT, 0, st>>>(r, x, bias, gamma, rows * C, C);
}
void f2h(const float* x, int ldx, half* y, int ldy, int64_t rows, int C, cudaStream_t st) {
  k_f2h<<<nb(rows * C), kT, 0, st>>>(x, ldx, y, ldy, rows, C);
}
void qkv_prep(const half* qkv, const float* bias, const float* qn_g, const float* qn_b, const float* kn_g,
              const float* kn_b, bool rope, bool global, int B, int T, int pw, int heads, half* Q, half* K, half* V,
              cudaStream_t st) {
  const int64_t warps = int64_t(B) * T * heads * 3;
  k_qkv_prep<<<nb(warps * 32), kT, 0, st>>>(qkv, bias, qn_g, qn_b, kn_g, kn_b, rope, global, B, T, pw, heads, Q, K, V);
}
void flash_attn(const half* Q, const half* K, const half* V, half* O, int seqs, int heads, int N, int ldo, float scale,
                cudaStream_t st) {
  static bool attr = false;
  const int sm = (FQ + 4 * FKV) * FLD * int(sizeof(half));
  if (!attr) {
    D3_CUDA(cudaFuncSetAttribute(k_flash, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
    attr = true;
  }
  dim3 g(cdiv(N, FQ), seqs * heads);
  k_flash<<<g, FW * 32, sm, st>>>(Q, K, V, O, heads, N, ldo, scale * 1.4426950408889634f);
}
void small_attn(const half* qkv, half* o, int n, int heads, int D, cudaStream_t st) {
  D3_CHECK(n <= 64, "small_attn n=%d", n);
  k_small_attn<<<dim3(n, heads), 64, 0, st>>>(qkv, o, n, heads, D);
}
void pixel_shuffle_bias(const half* in, const float* bias, half* out, int B, int ph, int pw, int k, int C, cudaStream_t st) {
  k_pixel_shuffle<<<nb(int64_t(B) * ph * k * pw * k * C), kT, 0, st>>>(in, bias, out, B, ph, pw, k, C);
}
void resize_bilinear_ac(const half* x, int B, int Hi, int Wi, int C, half* y, int Ho, int Wo, cudaStream_t st,
                        const half* add) {
  k_resize_ac<<<nb(int64_t(B) * Ho * Wo * C), kT, 0, st>>>(x, B, Hi, Wi, C, y, Ho, Wo, add);
}
void add2(const half* a, const half* b, half* y, int64_t n, cudaStream_t st) { k_add2<<<nb(n), kT, 0, st>>>(a, b, y, n); }
void add_uv_pe(half* x, int B, int h, int w, int C, float aspect, cudaStream_t st) {
  k_uv_pe<<<nb(int64_t(B) * h * w * C), kT, 0, st>>>(x, B, h, w, C, aspect);
}
void head_out(const half* x, float b0, float b1, float* depth, float* conf, int64_t n, cudaStream_t st) {
  k_head_out<<<nb(n), kT, 0, st>>>(x, b0, b1, depth, conf, n);
}
void resize_out(const float* src, int B, int hi, int wi, float* dst, int ho, int wo, float scale, cudaStream_t st) {
  k_resize_out<<<nb(int64_t(B) * ho * wo), kT, 0, st>>>(src, B, hi, wi, dst, ho, wo, scale);
}
void unproject(const float* depth, int B, int h, int w, const float* K, const float* Twc, float* pts, cudaStream_t st) {
  k_unproject<<<nb(int64_t(B) * h * w), kT, 0, st>>>(depth, B, h, w, K, Twc, pts);
}

}  // namespace d3
