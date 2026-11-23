// 모아 곱하는 3D 합성곱(텐서 코어 WMMA) · 이웃 표
#include <mma.h>
#include <cstdlib>

#include "conv.cuh"

namespace s3dnn {

using namespace nvcuda;

namespace {
constexpr int BM = 64, BN = 64, BK = 32, PADK = 8;

// 블록 = 출력 64 행 × 64 열, 워프 4(2×2), 워프마다 32×32
__global__ void __launch_bounds__(128) k_gconv(const __half* __restrict__ x, int Cin, const int* __restrict__ nbr, int T, int N,
                                               const __half* __restrict__ Wt, const float* __restrict__ bias, int Cout, __half* out, int ldo,
                                               const __half* __restrict__ res) {
  __shared__ __align__(32) __half As[BM][BK + PADK];
  __shared__ __align__(32) __half Ws[BN][BK + PADK];
  __shared__ __align__(32) float Cs[BM][BN + 4];
  __shared__ int nb[BM];
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int tid = threadIdx.x, warp = tid / 32, wm = warp / 2, wn = warp % 2;
  const int K = T * Cin;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.f);
  int cur_tap = -1;
  for (int k0 = 0; k0 < K; k0 += BK) {
    // 탭이 바뀌면 이웃 색인 다시(Cin ≥ 32 면 BK 조각 하나가 한 탭 안)
    const int tap0 = k0 / Cin;
    if (Cin >= BK && tap0 != cur_tap) {
      __syncthreads();
      if (tid < BM) nb[tid] = (m0 + tid < N) ? nbr[int64_t(m0 + tid) * T + tap0] : -1;
      __syncthreads();
      cur_tap = tap0;
    }
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * 128, r = idx / 4, c = (idx % 4) * 8;
      uint4 va = make_uint4(0, 0, 0, 0), vw = make_uint4(0, 0, 0, 0);
      const int gk = k0 + c;
      if (gk < K) {
        int src, ci;
        if (Cin >= BK) {
          src = nb[r];
          ci = gk - tap0 * Cin;
        } else {
          const int tp = gk / Cin;
          ci = gk - tp * Cin;
          src = (m0 + r < N) ? nbr[int64_t(m0 + r) * T + tp] : -1;
        }
        if (src >= 0) va = *reinterpret_cast<const uint4*>(x + int64_t(src) * Cin + ci);
        const int gn = n0 + r;
        if (gn < Cout) vw = *reinterpret_cast<const uint4*>(Wt + int64_t(gn) * K + gk);
      }
      *reinterpret_cast<uint4*>(&As[r][c]) = va;
      *reinterpret_cast<uint4*>(&Ws[r][c]) = vw;
    }
    __syncthreads();
    for (int kk = 0; kk < BK; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb[2];
      for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(fa[i], &As[wm * 32 + i * 16][kk], BK + PADK);
      for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(fb[j], &Ws[wn * 32 + j * 16][kk], BK + PADK);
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
    if (gr >= N || gc >= Cout) continue;
    float v = Cs[r][c] + (bias ? bias[gc] : 0.f);
    if (res) v += __half2float(res[int64_t(gr) * ldo + gc]);
    out[int64_t(gr) * ldo + gc] = __float2half(v);
  }
}

__global__ void k_dense_nbr(int n, int* nbr, int64_t total) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= total) return;
  const int t = int(i % 27);
  const int64_t p = i / 27;
  const int x = int(p / (n * n)), y = int((p / n) % n), z = int(p % n);
  const int ax = x + t / 9 - 1, ay = y + (t / 3) % 3 - 1, az = z + t % 3 - 1;
  nbr[i] = (ax < 0 || ay < 0 || az < 0 || ax >= n || ay >= n || az >= n) ? -1 : (ax * n + ay) * n + az;
}
__global__ void k_sp_index(const int* c, int N, int res, int* vol, int val) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  vol[(int64_t(c[3 * i]) * res + c[3 * i + 1]) * res + c[3 * i + 2]] = val < 0 ? -1 : i;
}
__global__ void k_sp_nbr(const int* c, int N, int res, const int* vol, int* nbr, int64_t total) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= total) return;
  const int t = int(i % 27), p = int(i / 27);
  const int ax = c[3 * p] + t / 9 - 1, ay = c[3 * p + 1] + (t / 3) % 3 - 1, az = c[3 * p + 2] + t % 3 - 1;
  nbr[i] = (ax < 0 || ay < 0 || az < 0 || ax >= res || ay >= res || az >= res) ? -1 : vol[(int64_t(ax) * res + ay) * res + az];
}
}  // namespace

void gconv(const __half* x, int Cin, const int* nbr, int T, int N, const __half* Wt, const float* bias, int Cout, __half* out, int ldo,
           const __half* res, cudaStream_t s) {
  if (N <= 0) return;
  PAM_CHECK(Cin % 8 == 0 && (Cin >= BK ? Cin % BK == 0 : true), "gconv: Cin=%d", Cin);
  dim3 g((Cout + BN - 1) / BN, (N + BM - 1) / BM);
  k_gconv<<<g, 128, 0, s>>>(x, Cin, nbr, T, N, Wt, bias, Cout, out, ldo, res);
}
void dense_nbr(int n, int* nbr, cudaStream_t s) {
  const int64_t t = int64_t(n) * n * n * 27;
  k_dense_nbr<<<nblk(t), 256, 0, s>>>(n, nbr, t);
}
void sparse_index(const int* c, int N, int res, int* vol, cudaStream_t s) {
  if (N > 0) k_sp_index<<<nblk(N), 256, 0, s>>>(c, N, res, vol, 0);
}
void sparse_clear(const int* c, int N, int res, int* vol, cudaStream_t s) {
  if (N > 0) k_sp_index<<<nblk(N), 256, 0, s>>>(c, N, res, vol, -1);
}
void sparse_nbr(const int* c, int N, int res, const int* vol, int* nbr, cudaStream_t s) {
  const int64_t t = int64_t(N) * 27;
  if (t > 0) k_sp_nbr<<<nblk(t), 256, 0, s>>>(c, N, res, vol, nbr, t);
}

void Conv3::load_dense(const W& w_, const std::string& name) {
  Shape sh = w_.shape(name + ".weight");  // [co, ci, k, k, k]
  cout = int(sh.d[0]), cin = int(sh.d[1]);
  const int k = int(sh.d[2]);
  taps = k * k * k;
  auto v = w_.host(name + ".weight");
  std::vector<uint16_t> h(size_t(cout) * taps * cin);
  for (int o = 0; o < cout; o++)
    for (int i = 0; i < cin; i++)
      for (int t = 0; t < taps; t++) h[(size_t(o) * taps + t) * cin + i] = pam::f32_to_f16(v[(size_t(o) * cin + i) * taps + t]);
  w = Tensor::empty(Shape{cout, taps * cin}, DType::F16, *w_.s);
  w.upload(h.data(), *w_.s);
  if (w_.has(name + ".bias")) b = w_.f(name + ".bias");
}
void Conv3::load_sparse(const W& w_, const std::string& name) {
  Shape sh = w_.shape(name + ".weight");  // [co, k, k, k, ci] — 그대로 [co, 탭·ci]
  cout = int(sh.d[0]), cin = int(sh.d[4]);
  taps = int(sh.d[1] * sh.d[2] * sh.d[3]);
  w = w_.h(name + ".weight");
  if (w_.has(name + ".bias")) b = w_.f(name + ".bias");
}

}  // namespace s3dnn
