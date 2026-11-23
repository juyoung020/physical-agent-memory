// mapstereo: 지도용 여러 시점 스테레오(원해상도). include/mapstereo.h 의 C ABI 구현.
//
// 한 장면 = CUDA 그래프 하나(모양이 같으면 띄우기만):
//   [사진 · 맞출 깊이 올림(호스트 입력일 때만)] → 회색 + 참조 광선(왜곡 풂) → 평면 쓸기(시점 × 평면 무리, 9×9 ZNCC)
//   → 합치기(시점마다 NCC · 둘째 후보 차, 이웃 깊이로 좌우 되돌림 검사, 깊이가 맞는 시점 min_views 장 이상)
//   → 짝 뽑기(스테레오 깊이 ↔ 맞출 깊이) → 키 링에 넣기 → 작은 결과(개수 · 짝)만 호스트로.
// 장면마다 바뀌는 값(자세 · 이웃 칸 · 문턱 · 장치 포인터)은 장치 파라미터 블록 하나에 두고 그래프 안에서 한 번 올린다.
// 메모리는 열 때 core 풀(pam::Tensor::empty)에서 모두 잡는다.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "mapstereo.h"
#include "pam/common.hpp"
#include "pam/tensor.hpp"

namespace {

constexpr int MAXV = 6;   // 이웃 최대
constexpr int TS = 16;    // 출력 타일
constexpr int RW = 4;     // 창 반지름(9×9)
constexpr int SS = TS + 2 * RW;
constexpr int MAXP = 256; // 무리당 평면 최대

struct Cam {
  float R[9];  // 세계 → 카메라
  float t[3];
  float fx, fy, cx, cy, k[5], rmax2;
};

struct Params {
  int w, h;
  Cam ref;
  float Rwc[9], C[3];  // 참조 카메라 → 세계
  int nv;
  int slot[MAXV];
  Cam nb[MAXV];
  float Rrel[MAXV][9], trel[MAXV][3];  // 참조 카메라 → 이웃 카메라
  float zmin, zmax;
  int nd;
  float desk_z, hmax;
  int nh;
  float ncc_min, margin_min, rel_tol, geo_px, geo_rel, min_std;
  int min_views;
  float smooth_tol;
  int stride, max_pairs;
  int kf_slot;  // 이 장면을 넣을 칸(-1 = 안 넣음)
  const unsigned char* rgb;  // 장치 RGB
  const float* zref;         // 장치 맞출 깊이(NULL = 없음)
};

__device__ __forceinline__ void distort(const Cam& c, float& x, float& y) {
  float r2 = x * x + y * y;
  float s = 1.f;
  if (r2 > c.rmax2) {
    s = sqrtf(c.rmax2 / r2);
    x *= s;
    y *= s;
    r2 = c.rmax2;
  }
  const float rad = 1.f + r2 * (c.k[0] + r2 * (c.k[1] + r2 * c.k[4]));
  const float xd = x * rad + 2.f * c.k[2] * x * y + c.k[3] * (r2 + 2.f * x * x);
  const float yd = y * rad + c.k[2] * (r2 + 2.f * y * y) + 2.f * c.k[3] * x * y;
  x = xd / s;
  y = yd / s;
}

__device__ __forceinline__ void undistort(const Cam& c, float u, float v, float& x, float& y) {
  const float xd = (u - c.cx) / c.fx, yd = (v - c.cy) / c.fy;
  x = xd;
  y = yd;
  for (int i = 0; i < 8; i++) {
    float a = x, b = y;
    distort(c, a, b);
    x -= a - xd;
    y -= b - yd;
  }
}

// 카메라 틀 점 → 화소(앞 0.02 m 안쪽은 false)
__device__ __forceinline__ bool project(const Cam& c, float X, float Y, float Z, float& u, float& v) {
  if (Z < 0.02f) return false;
  float x = X / Z, y = Y / Z;
  distort(c, x, y);
  u = c.cx + c.fx * x;
  v = c.cy + c.fy * y;
  return true;
}

__device__ __forceinline__ float bilin(const float* img, int w, int h, float u, float v) {
  if (!(u >= 0.f && v >= 0.f && u <= w - 1.001f && v <= h - 1.001f)) return -1.f;
  const int x0 = int(u), y0 = int(v);
  const float a = u - x0, b = v - y0;
  const float* p = img + y0 * w + x0;
  return (1 - b) * ((1 - a) * __ldg(p) + a * __ldg(p + 1)) + b * ((1 - a) * __ldg(p + w) + a * __ldg(p + w + 1));
}

// 회색 + 참조 광선(z = 1 정규 좌표)
__global__ void k_prep(const Params* P, float* gray, float2* ray) {
  const int w = P->w, h = P->h;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= w * h) return;
  const unsigned char* c = P->rgb + 3 * i;
  gray[i] = 0.299f * c[0] + 0.587f * c[1] + 0.114f * c[2];
  float x, y;
  undistort(P->ref, float(i % w), float(i / w), x, y);
  ray[i] = make_float2(x, y);
}

__device__ __forceinline__ float plane_lambda(const Params& p, int fam, float pv, float2 r) {
  if (fam == 0) return 1.f / pv;  // 깊이 평면: pv = 역깊이
  // 높이 평면: 세계 z = pv, C.z + λ (Rwc[6..8] · (x, y, 1)) = pv
  const float dz = p.Rwc[6] * r.x + p.Rwc[7] * r.y + p.Rwc[8];
  if (dz > -1e-3f) return -1.f;
  return (pv - p.C[2]) / dz;
}

__device__ __forceinline__ float plane_value(const Params& p, int fam, float i) {
  if (fam == 0) return 1.f / p.zmax + (1.f / p.zmin - 1.f / p.zmax) * i / float(max(p.nd - 1, 1));
  return p.desk_z + p.hmax * i / float(max(p.nh - 1, 1));
}

// 평면 쓸기: 블록 = 16×16 출력 타일 · (이웃, 평면 무리). 시점마다 결과(깊이 · NCC · 둘째 후보 차)
__global__ void __launch_bounds__(256) k_sweep(const Params* __restrict__ PP, const float* __restrict__ gray, const float2* __restrict__ ray,
                                               const float* __restrict__ ring, float* lam, float* ncc, float* mar) {
  const Params& P = *PP;
  const int v = blockIdx.z >> 1, fam = blockIdx.z & 1;
  if (v >= P.nv) return;
  const int np = fam == 0 ? P.nd : P.nh;
  if (np <= 1) return;
  const int w = P.w, h = P.h;
  const float* J0 = ring + size_t(P.slot[v]) * w * h;
  const Cam& nc = P.nb[v];
  const float* Rr = P.Rrel[v];
  const float* tr = P.trel[v];

  __shared__ float sI[SS][SS];
  __shared__ float sJ[SS][SS];
  __shared__ float2 sR[SS][SS];
  __shared__ float hJ[SS][TS], hJ2[SS][TS], hIJ[SS][TS], hB[SS][TS];

  const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * TS + tx;
  const int x0 = blockIdx.x * TS - RW, y0 = blockIdx.y * TS - RW;
  for (int k = tid; k < SS * SS; k += 256) {
    const int sy = k / SS, sx = k % SS;
    const int gx = x0 + sx, gy = y0 + sy;
    const bool in = gx >= 0 && gy >= 0 && gx < w && gy < h;
    sI[sy][sx] = in ? gray[gy * w + gx] : -1.f;
    sR[sy][sx] = in ? ray[gy * w + gx] : make_float2(0.f, 0.f);
  }
  __syncthreads();
  // 참조 창 통계
  float sIm = 0.f, sI2 = 0.f;
  bool okI = true;
  for (int dy = 0; dy < 9; dy++)
    for (int dx = 0; dx < 9; dx++) {
      const float a = sI[ty + dy][tx + dx];
      okI &= a >= 0.f;
      sIm += a;
      sI2 += a * a;
    }
  const float n = 81.f;
  const float varI = sI2 - sIm * sIm / n;
  okI &= varI > P.min_std * P.min_std * n;
  const float2 rc = sR[ty + RW][tx + RW];

  float b1 = -2.f, b2 = -2.f, bm = -2.f, bp = -2.f, prev = -2.f;
  int i1 = -10;
  for (int i = 0; i < np; i++) {
    const float pv = plane_value(P, fam, float(i));
    __syncthreads();
    for (int k = tid; k < SS * SS; k += 256) {
      const int sy = k / SS, sx = k % SS;
      float val = -1.f;
      if (sI[sy][sx] >= 0.f) {
        const float2 r = sR[sy][sx];
        const float l = plane_lambda(P, fam, pv, r);
        if (l >= P.zmin && l <= P.zmax) {
          const float X = l * r.x, Y = l * r.y, Z = l;
          const float Xn = Rr[0] * X + Rr[1] * Y + Rr[2] * Z + tr[0];
          const float Yn = Rr[3] * X + Rr[4] * Y + Rr[5] * Z + tr[1];
          const float Zn = Rr[6] * X + Rr[7] * Y + Rr[8] * Z + tr[2];
          float u, vv;
          if (project(nc, Xn, Yn, Zn, u, vv)) val = bilin(J0, w, h, u, vv);
        }
      }
      sJ[sy][sx] = val;
    }
    __syncthreads();
    for (int k = tid; k < SS * TS; k += 256) {
      const int sy = k / TS, sx = k % TS;
      float a = 0.f, a2 = 0.f, aI = 0.f, bad = 0.f;
#pragma unroll
      for (int d = 0; d < 9; d++) {
        const float j = sJ[sy][sx + d];
        const float ii = sI[sy][sx + d];
        bad += j < 0.f ? 1.f : 0.f;
        a += j;
        a2 += j * j;
        aI += j * ii;
      }
      hJ[sy][sx] = a;
      hJ2[sy][sx] = a2;
      hIJ[sy][sx] = aI;
      hB[sy][sx] = bad;
    }
    __syncthreads();
    float sJm = 0.f, sJ2 = 0.f, sIJ = 0.f, bad = 0.f;
#pragma unroll
    for (int d = 0; d < 9; d++) {
      sJm += hJ[ty + d][tx];
      sJ2 += hJ2[ty + d][tx];
      sIJ += hIJ[ty + d][tx];
      bad += hB[ty + d][tx];
    }
    float c = -2.f;
    if (okI && bad == 0.f) {
      const float varJ = sJ2 - sJm * sJm / n;
      if (varJ > 1e-3f) c = (sIJ - sIm * sJm / n) * rsqrtf(varI * varJ);
    }
    if (c > b1) {
      if (i - i1 > 2) b2 = fmaxf(b2, b1);
      b1 = c;
      i1 = i;
      bm = prev;
      bp = -2.f;
    } else {
      if (i == i1 + 1) bp = c;
      if (i - i1 > 2) b2 = fmaxf(b2, c);
    }
    prev = c;
  }
  const int gx = blockIdx.x * TS + tx, gy = blockIdx.y * TS + ty;
  if (gx >= w || gy >= h) return;
  const size_t o = (size_t(blockIdx.z) * h + gy) * w + gx;
  float l = -1.f;
  if (b1 > -1.5f) {
    float d = 0.f;
    if (bm > -1.5f && bp > -1.5f) {
      const float den = bm - 2.f * b1 + bp;
      if (den < -1e-6f) d = fminf(fmaxf(0.5f * (bm - bp) / den, -0.5f), 0.5f);
    }
    l = plane_lambda(P, fam, plane_value(P, fam, float(i1) + d), rc);
  }
  lam[o] = l;
  ncc[o] = b1;
  mar[o] = b1 - b2;
}

// 합치기: 시점마다 후보(NCC · 차 · 좌우 되돌림) → 깊이가 맞는 시점 min_views 장 이상이면 받아들임
__global__ void k_fuse(const Params* __restrict__ PP, const float2* __restrict__ ray, const float* __restrict__ ringd, const float* lam,
                       const float* ncc, const float* mar, float* depth, float* conf, int* counters) {
  const Params& P = *PP;
  const int w = P.w, h = P.h;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= w * h) return;
  const float2 r = ray[i];
  const float u0 = float(i % w), v0 = float(i / w);
  float cl[MAXV], cn[MAXV];
  int m = 0;
  for (int v = 0; v < P.nv; v++) {
    float bl = -1.f, bn = -2.f, bmg = 0.f;
    for (int f = 0; f < 2; f++) {
      const size_t o = size_t(2 * v + f) * w * h + i;
      if ((f == 0 ? P.nd : P.nh) <= 1) continue;
      const float l = lam[o], c = ncc[o];
      if (l > 0.f && c > bn) {
        bl = l;
        bn = c;
        bmg = mar[o];
      }
    }
    if (bl <= 0.f || bn < P.ncc_min || bmg < P.margin_min) continue;
    // 좌우 되돌림: 이웃 자기 스테레오 깊이가 있으면 그 점을 참조로 되돌려 화소 · 깊이 차 검사
    const float* Rr = P.Rrel[v];
    const float* tr = P.trel[v];
    const float X = bl * r.x, Y = bl * r.y, Z = bl;
    const float Xn = Rr[0] * X + Rr[1] * Y + Rr[2] * Z + tr[0];
    const float Yn = Rr[3] * X + Rr[4] * Y + Rr[5] * Z + tr[1];
    const float Zn = Rr[6] * X + Rr[7] * Y + Rr[8] * Z + tr[2];
    float un, vn;
    if (!project(P.nb[v], Xn, Yn, Zn, un, vn)) continue;
    const int iu = __float2int_rn(un), iv = __float2int_rn(vn);
    if (iu >= 0 && iv >= 0 && iu < w && iv < h) {
      const float dn = ringd[size_t(P.slot[v]) * w * h + iv * w + iu];
      if (dn > 0.f) {
        float xn, yn;
        undistort(P.nb[v], float(iu), float(iv), xn, yn);
        const float A = dn * xn - tr[0], B = dn * yn - tr[1], Cc = dn - tr[2];
        // Rrel^T
        const float Xr = Rr[0] * A + Rr[3] * B + Rr[6] * Cc;
        const float Yr = Rr[1] * A + Rr[4] * B + Rr[7] * Cc;
        const float Zr = Rr[2] * A + Rr[5] * B + Rr[8] * Cc;
        float ur, vr;
        if (!project(P.ref, Xr, Yr, Zr, ur, vr)) continue;
        const float e = hypotf(ur - u0, vr - v0);
        if (e > P.geo_px + 0.75f || fabsf(Zr - bl) > P.geo_rel * bl) continue;
      }
    }
    cl[m] = bl;
    cn[m] = bn;
    m++;
  }
  float best_l = 0.f, best_c = 0.f;
  int best_k = 0;
  for (int a = 0; a < m; a++) {
    int k = 0;
    float sl = 0.f, sc = 0.f;
    for (int b = 0; b < m; b++)
      if (fabsf(cl[b] - cl[a]) <= P.rel_tol * cl[a]) {
        k++;
        sl += cl[b];
        sc += cn[b];
      }
    if (k > best_k || (k == best_k && sc / k > best_c)) {
      best_k = k;
      best_l = sl / k;
      best_c = sc / k;
    }
  }
  if (best_k >= P.min_views) {
    depth[i] = best_l;
    conf[i] = best_c;
    atomicAdd(&counters[0], 1);
  } else {
    depth[i] = 0.f;
    conf[i] = 0.f;
  }
}

// 짝: 스테레오 깊이 ↔ 맞출 깊이(맞출 깊이가 ±4 화소 이웃과 매끈한 곳)
__global__ void k_pairs(const Params* __restrict__ PP, const float* depth, float* pairs, int* counters) {
  const Params& P = *PP;
  if (!P.zref) return;
  const int s = max(P.stride, 1);
  const int gw = (P.w + s - 1) / s, gh = (P.h + s - 1) / s;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= gw * gh) return;
  const int u = (i % gw) * s + s / 2, v = (i / gw) * s + s / 2;
  if (u < 4 || v < 4 || u + 4 >= P.w || v + 4 >= P.h) return;
  const int o = v * P.w + u;
  const float d = depth[o], z = P.zref[o];
  if (!(d > 0.f && z > 0.05f)) return;
  const int off[4] = {4, -4, 4 * P.w, -4 * P.w};
  for (int k = 0; k < 4; k++)
    if (!(fabsf(P.zref[o + off[k]] - z) < P.smooth_tol * z)) return;
  const int k = atomicAdd(&counters[1], 1);
  if (k < P.max_pairs) {
    pairs[4 * k] = float(u);
    pairs[4 * k + 1] = float(v);
    pairs[4 * k + 2] = d;
    pairs[4 * k + 3] = z;
  }
}

// 키 링에 넣기(회색 + 자기 스테레오 깊이)
__global__ void k_keyins(const Params* __restrict__ PP, const float* gray, const float* depth, float* ring, float* ringd) {
  const Params& P = *PP;
  if (P.kf_slot < 0) return;
  const int n = P.w * P.h;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  ring[size_t(P.kf_slot) * n + i] = gray[i];
  ringd[size_t(P.kf_slot) * n + i] = depth[i];
}

struct Pose {
  double R[9], C[3];  // 카메라 → 세계
};

}  // namespace

struct mst_ctx {
  int w = 0, h = 0, nring = 0;
  std::string err;
  pam::Stream own;
  cudaStream_t run = nullptr;
  pam::Tensor gray, ray, ring, ringd, lam, ncc, mar, depth, conf, pairs, counters, params, rgb, zref;
  // 핀드 호스트: 파라미터 · 사진 · 맞출 깊이 · 내릴 결과
  Params* hp = nullptr;
  unsigned char* hrgb = nullptr;
  float* hz = nullptr;
  float* hpairs = nullptr;
  int* hcnt = nullptr;
  int max_pairs = 8192;
  // 키 링(호스트 쪽 자세)
  std::vector<Pose> keys;
  std::vector<Cam> key_cam;
  std::vector<bool> used;
  int next = 0;
  // 그래프(모양 열쇠마다 하나)
  cudaGraphExec_t exec[2][3] = {};
  cudaEvent_t e0 = nullptr, e1 = nullptr;
  int launches = 0;
  ~mst_ctx() {
    for (auto& a : exec)
      for (auto& g : a)
        if (g) cudaGraphExecDestroy(g);
    if (hp) cudaFreeHost(hp);
    if (hrgb) cudaFreeHost(hrgb);
    if (hz) cudaFreeHost(hz);
    if (hpairs) cudaFreeHost(hpairs);
    if (hcnt) cudaFreeHost(hcnt);
    if (e0) cudaEventDestroy(e0);
    if (e1) cudaEventDestroy(e1);
  }
};

namespace {

Cam make_cam(const mst_intr& K, const Pose& p, int w, int h) {
  Cam c{};
  // 세계 → 카메라: R = Rwc^T, t = -R C
  for (int r = 0; r < 3; r++)
    for (int k = 0; k < 3; k++) c.R[r * 3 + k] = float(p.R[k * 3 + r]);
  for (int r = 0; r < 3; r++) c.t[r] = -(c.R[r * 3] * float(p.C[0]) + c.R[r * 3 + 1] * float(p.C[1]) + c.R[r * 3 + 2] * float(p.C[2]));
  c.fx = K.fx;
  c.fy = K.fy;
  c.cx = K.cx;
  c.cy = K.cy;
  for (int k = 0; k < 5; k++) c.k[k] = K.dist[k];
  const float a = w / 2.f / K.fx, b = h / 2.f / K.fy;
  c.rmax2 = 2.25f * (a * a + b * b);
  return c;
}

double angle_deg(const Pose& a, const Pose& b) {
  // 광축(z 열) 사이 각
  const double d = a.R[2] * b.R[2] + a.R[5] * b.R[5] + a.R[8] * b.R[8];
  return std::acos(std::max(-1.0, std::min(1.0, d))) * 180.0 / M_PI;
}
double dist(const Pose& a, const Pose& b) {
  return std::sqrt((a.C[0] - b.C[0]) * (a.C[0] - b.C[0]) + (a.C[1] - b.C[1]) * (a.C[1] - b.C[1]) + (a.C[2] - b.C[2]) * (a.C[2] - b.C[2]));
}

void record(mst_ctx* c, bool host_rgb, int zmode) {
  const int n = c->w * c->h;
  cudaStream_t s = c->own.get();
  c->launches = 0;
  PAM_CUDA(cudaMemcpyAsync(c->params.data(), c->hp, sizeof(Params), cudaMemcpyHostToDevice, s));
  if (host_rgb) PAM_CUDA(cudaMemcpyAsync(c->rgb.data(), c->hrgb, size_t(n) * 3, cudaMemcpyHostToDevice, s));
  if (zmode == 1) PAM_CUDA(cudaMemcpyAsync(c->zref.data(), c->hz, size_t(n) * 4, cudaMemcpyHostToDevice, s));
  PAM_CUDA(cudaMemsetAsync(c->counters.data(), 0, 16, s));
  const Params* P = static_cast<const Params*>(c->params.data());
  k_prep<<<(n + 255) / 256, 256, 0, s>>>(P, (float*)c->gray.data(), (float2*)c->ray.data());
  dim3 g((c->w + TS - 1) / TS, (c->h + TS - 1) / TS, 2 * MAXV);
  k_sweep<<<g, dim3(TS, TS), 0, s>>>(P, (const float*)c->gray.data(), (const float2*)c->ray.data(), (const float*)c->ring.data(), (float*)c->lam.data(),
                                     (float*)c->ncc.data(), (float*)c->mar.data());
  k_fuse<<<(n + 255) / 256, 256, 0, s>>>(P, (const float2*)c->ray.data(), (const float*)c->ringd.data(), (const float*)c->lam.data(),
                                         (const float*)c->ncc.data(), (const float*)c->mar.data(), (float*)c->depth.data(), (float*)c->conf.data(),
                                         (int*)c->counters.data());
  k_pairs<<<(n + 255) / 256, 256, 0, s>>>(P, (const float*)c->depth.data(), (float*)c->pairs.data(), (int*)c->counters.data());
  k_keyins<<<(n + 255) / 256, 256, 0, s>>>(P, (const float*)c->gray.data(), (const float*)c->depth.data(), (float*)c->ring.data(), (float*)c->ringd.data());
  c->launches = 5;
  PAM_CUDA(cudaMemcpyAsync(c->hcnt, c->counters.data(), 16, cudaMemcpyDeviceToHost, s));
  PAM_CUDA(cudaMemcpyAsync(c->hpairs, c->pairs.data(), size_t(c->max_pairs) * 16, cudaMemcpyDeviceToHost, s));
}

}  // namespace

extern "C" {

void mst_default_opts(mst_opts* o) {
  o->zmin = 0.08f;
  o->zmax = 1.2f;
  o->n_depth = 192;
  o->desk_z = -0.015f;
  o->hmax = 0.25f;
  o->n_height = 128;
  o->ncc_min = 0.8f;
  o->margin_min = 0.05f;
  o->bmin = 0.02f;
  o->bmax = 0.15f;
  o->max_angle_deg = 30.f;
  o->max_views = 4;
  o->min_views = 3;
  o->rel_tol = 0.01f;
  o->geo_px = 1.0f;
  o->geo_rel = 0.01f;
  o->kf_dist = 0.01f;
  o->kf_angle_deg = 3.f;
  o->min_std = 4.f;
}

mst_ctx* mst_open(int w, int h, int ring, void* stream, char* err, size_t errlen) {
  try {
    auto c = std::make_unique<mst_ctx>();
    c->w = w;
    c->h = h;
    c->nring = std::max(4, ring);
    c->run = stream ? static_cast<cudaStream_t>(stream) : c->own.get();
    const int64_t n = int64_t(w) * h;
    auto& s = c->own;
    using pam::DType;
    using pam::Tensor;
    c->gray = Tensor::empty({n}, DType::F32, s);
    c->ray = Tensor::empty({n, 2}, DType::F32, s);
    c->ring = Tensor::empty({int64_t(c->nring), n}, DType::F32, s);
    c->ringd = Tensor::empty({int64_t(c->nring), n}, DType::F32, s);
    c->lam = Tensor::empty({2 * MAXV, n}, DType::F32, s);
    c->ncc = Tensor::empty({2 * MAXV, n}, DType::F32, s);
    c->mar = Tensor::empty({2 * MAXV, n}, DType::F32, s);
    c->depth = Tensor::empty({n}, DType::F32, s);
    c->conf = Tensor::empty({n}, DType::F32, s);
    c->pairs = Tensor::empty({int64_t(c->max_pairs), 4}, DType::F32, s);
    c->counters = Tensor::empty({4}, DType::I32, s);
    c->params = Tensor::empty({int64_t(sizeof(Params))}, DType::U8, s);
    c->rgb = Tensor::empty({n, 3}, DType::U8, s);
    c->zref = Tensor::empty({n}, DType::F32, s);
    PAM_CUDA(cudaMemsetAsync(c->depth.data(), 0, n * 4, s.get()));
    PAM_CUDA(cudaMemsetAsync(c->ringd.data(), 0, c->ringd.bytes(), s.get()));
    PAM_CUDA(cudaMallocHost(&c->hp, sizeof(Params)));
    PAM_CUDA(cudaMallocHost(&c->hrgb, n * 3));
    PAM_CUDA(cudaMallocHost(&c->hz, n * 4));
    PAM_CUDA(cudaMallocHost(&c->hpairs, size_t(c->max_pairs) * 16));
    PAM_CUDA(cudaMallocHost(&c->hcnt, 16));
    PAM_CUDA(cudaEventCreate(&c->e0));
    PAM_CUDA(cudaEventCreate(&c->e1));
    c->keys.resize(c->nring);
    c->key_cam.resize(c->nring);
    c->used.assign(c->nring, false);
    s.sync();
    return c.release();
  } catch (const std::exception& e) {
    if (err && errlen) snprintf(err, errlen, "%s", e.what());
    return nullptr;
  }
}

void mst_close(mst_ctx* c) { delete c; }
const char* mst_last_error(mst_ctx* c) { return c ? c->err.c_str() : "null"; }

int mst_reset(mst_ctx* c) {
  c->used.assign(c->nring, false);
  c->next = 0;
  return 0;
}

int mst_step(mst_ctx* c, const uint8_t* rgb_host, const void* rgb_dev, const mst_intr* K, const float* T, const mst_opts* o, const float* zref,
             int zref_dev, float smooth_tol, int pair_stride, float* pairs, int max_pairs, mst_info* info) {
  try {
    const auto t0 = std::chrono::steady_clock::now();
    PAM_CHECK((rgb_host != nullptr) != (rgb_dev != nullptr), "rgb_host 와 rgb_dev 가운데 하나만");
    PAM_CHECK(o->n_depth <= MAXP && o->n_height <= MAXP, "평면 수 %d/%d > %d", o->n_depth, o->n_height, MAXP);
    const int w = c->w, h = c->h, n = w * h;
    Pose cur;
    for (int r = 0; r < 3; r++) {
      for (int k = 0; k < 3; k++) cur.R[r * 3 + k] = T[r * 4 + k];
      cur.C[r] = T[r * 4 + 3];
    }
    const Cam cc = make_cam(*K, cur, w, h);
    // 이웃: 기선 · 광축 각 안에서, 가운데 기선에 가까운 것부터, 서로 떨어진 것을 고름
    std::vector<int> cand;
    for (int k = 0; k < c->nring; k++) {
      if (!c->used[k]) continue;
      const double b = dist(cur, c->keys[k]);
      if (b >= o->bmin && b <= o->bmax && angle_deg(cur, c->keys[k]) <= o->max_angle_deg) cand.push_back(k);
    }
    const double mid = 0.5 * (o->bmin + o->bmax);
    std::sort(cand.begin(), cand.end(), [&](int a, int b) { return std::fabs(dist(cur, c->keys[a]) - mid) < std::fabs(dist(cur, c->keys[b]) - mid); });
    std::vector<int> pick;
    const int maxv = std::min(o->max_views, MAXV);
    while (int(pick.size()) < maxv && !cand.empty()) {
      int bi = 0;
      if (!pick.empty()) {
        double bd = -1;
        for (int i = 0; i < int(cand.size()); i++) {
          double md = 1e9;
          for (int p : pick) md = std::min(md, dist(c->keys[cand[i]], c->keys[p]));
          if (md > bd) {
            bd = md;
            bi = i;
          }
        }
      }
      pick.push_back(cand[bi]);
      cand.erase(cand.begin() + bi);
    }
    // 키프레임: 링의 모든 키와 떨어졌으면
    bool kf = true;
    for (int k = 0; k < c->nring; k++)
      if (c->used[k] && dist(cur, c->keys[k]) < o->kf_dist && angle_deg(cur, c->keys[k]) < o->kf_angle_deg) kf = false;
    // 파라미터 블록
    Params& P = *c->hp;
    std::memset(&P, 0, sizeof(Params));
    P.w = w;
    P.h = h;
    P.ref = cc;
    for (int k = 0; k < 9; k++) P.Rwc[k] = float(cur.R[k]);
    for (int k = 0; k < 3; k++) P.C[k] = float(cur.C[k]);
    P.nv = int(pick.size());
    for (int v = 0; v < P.nv; v++) {
      const int k = pick[v];
      P.slot[v] = k;
      P.nb[v] = c->key_cam[k];
      // 참조 카메라 → 이웃 카메라: Rn_cw · Rwc, Rn_cw · C + tn
      const Cam& nc = c->key_cam[k];
      for (int r = 0; r < 3; r++) {
        for (int q = 0; q < 3; q++) {
          double a = 0;
          for (int m = 0; m < 3; m++) a += double(nc.R[r * 3 + m]) * cur.R[m * 3 + q];
          P.Rrel[v][r * 3 + q] = float(a);
        }
        double tt = nc.t[r];
        for (int m = 0; m < 3; m++) tt += double(nc.R[r * 3 + m]) * cur.C[m];
        P.trel[v][r] = float(tt);
      }
    }
    P.zmin = o->zmin;
    P.zmax = o->zmax;
    P.nd = o->n_depth;
    P.desk_z = o->desk_z;
    P.hmax = o->hmax;
    P.nh = o->n_height;
    P.ncc_min = o->ncc_min;
    P.margin_min = o->margin_min;
    P.rel_tol = o->rel_tol;
    P.geo_px = o->geo_px;
    P.geo_rel = o->geo_rel;
    P.min_std = o->min_std;
    P.min_views = o->min_views;
    P.smooth_tol = smooth_tol;
    P.stride = std::max(1, pair_stride);
    P.max_pairs = std::min(max_pairs, c->max_pairs);
    int slot = -1;
    if (kf) {
      slot = c->next;
      for (int k = 0; k < c->nring; k++)
        if (!c->used[k]) {
          slot = k;
          break;
        }
      if (slot == c->next) c->next = (c->next + 1) % c->nring;
    }
    P.kf_slot = slot;
    const bool host_rgb = rgb_host != nullptr;
    if (host_rgb) std::memcpy(c->hrgb, rgb_host, size_t(n) * 3);
    P.rgb = host_rgb ? static_cast<const unsigned char*>(c->rgb.data()) : static_cast<const unsigned char*>(rgb_dev);
    int zmode = 0;
    if (zref && zref_dev) {
      zmode = 2;
      P.zref = zref;
    } else if (zref) {
      zmode = 1;
      std::memcpy(c->hz, zref, size_t(n) * 4);
      P.zref = static_cast<const float*>(c->zref.data());
    }
    // 그래프: 모양(사진 · 맞출 깊이 경로)마다 한 번 잡고 이후 띄우기만
    cudaGraphExec_t& ex = c->exec[host_rgb][zmode];
    if (!ex) {
      cudaGraph_t g;
      PAM_CUDA(cudaStreamBeginCapture(c->own.get(), cudaStreamCaptureModeThreadLocal));
      record(c, host_rgb, zmode);
      PAM_CUDA(cudaStreamEndCapture(c->own.get(), &g));
      PAM_CUDA(cudaGraphInstantiate(&ex, g, 0));
      cudaGraphDestroy(g);
    }
    PAM_CUDA(cudaEventRecord(c->e0, c->run));
    PAM_CUDA(cudaGraphLaunch(ex, c->run));
    PAM_CUDA(cudaEventRecord(c->e1, c->run));
    PAM_CUDA(cudaEventSynchronize(c->e1));
    if (slot >= 0) {
      c->keys[slot] = cur;
      c->key_cam[slot] = cc;
      c->used[slot] = true;
    }
    const int np = std::min(c->hcnt[1], P.max_pairs);
    if (pairs && np > 0) std::memcpy(pairs, c->hpairs, size_t(np) * 16);
    if (info) {
      float ms = 0;
      cudaEventElapsedTime(&ms, c->e0, c->e1);
      info->views = P.nv;
      info->n_valid = c->hcnt[0];
      info->n_pairs = np;
      info->keyframe = slot >= 0;
      info->ring = int(std::count(c->used.begin(), c->used.end(), true));
      info->launches = c->launches;
      info->h2d = sizeof(Params) + (host_rgb ? n * 3 : 0) + (zmode == 1 ? n * 4 : 0);
      info->d2h = 16 + size_t(c->max_pairs) * 16;
      info->gpu_ms = ms;
      info->wall_ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return 0;
  } catch (const std::exception& e) {
    c->err = e.what();
    return -1;
  }
}

const float* mst_depth_dev(mst_ctx* c) { return static_cast<const float*>(c->depth.data()); }
const float* mst_conf_dev(mst_ctx* c) { return static_cast<const float*>(c->conf.data()); }

int mst_download(mst_ctx* c, float* depth, float* conf) {
  try {
    const size_t b = size_t(c->w) * c->h * 4;
    if (depth) PAM_CUDA(cudaMemcpyAsync(depth, c->depth.data(), b, cudaMemcpyDeviceToHost, c->run));
    if (conf) PAM_CUDA(cudaMemcpyAsync(conf, c->conf.data(), b, cudaMemcpyDeviceToHost, c->run));
    PAM_CUDA(cudaStreamSynchronize(c->run));
    return 0;
  } catch (const std::exception& e) {
    c->err = e.what();
    return -1;
  }
}

}  // extern "C"
