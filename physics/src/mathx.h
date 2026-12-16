// MuJoCo mju_* / mji_* 수학 (덧셈 순서를 libmujoco(AVX 빌드)와 같게). 호스트 · 장치 공용.
#pragma once
#include <cmath>
#include "gsincos.h"

#ifdef __CUDACC__
#define PP_HD __host__ __device__ inline
#else
#define PP_HD inline
#endif

#ifndef PP_REAL
#error "PP_REAL (double|float) 와 PP_NS 를 정의하고 포함한다"
#endif

namespace pp {
namespace PP_NS {
using real = PP_REAL;

constexpr real kMinVal = 1e-15;
constexpr real kMaxVal = 1e10;
constexpr real kPi = 3.14159265358979323846;
constexpr real kMinImp = 0.0001;
constexpr real kMaxImp = 0.9999;

// sin · cos 를 따로 부른다 (같은 인자의 sin/cos 가 sincos 로 합쳐지면 glibc 에서 cos 가 1ulp 다르다)
#ifdef __CUDACC__
__host__ __device__ __noinline__ inline double psin_d(double x) {
#ifdef __CUDA_ARCH__
  return gl::sin(x);
#else
  volatile double v = x;
  return std::sin(v);
#endif
}
__host__ __device__ __noinline__ inline double pcos_d(double x) {
#ifdef __CUDA_ARCH__
  return gl::cos(x);
#else
  volatile double v = x;
  return std::cos(v);
#endif
}
#else
#ifdef _MSC_VER
#define PP_NOINLINE __declspec(noinline)
#else
#define PP_NOINLINE __attribute__((noinline))
#endif
PP_NOINLINE inline double psin_d(double x) {
  volatile double v = x;
  return std::sin(v);
}
PP_NOINLINE inline double pcos_d(double x) {
  volatile double v = x;
  return std::cos(v);
}
#endif

// FP64: glibc 와 같은 값. FP32(GPU): CUDA sinf/cosf
PP_HD real psin(real x) {
  if constexpr (sizeof(real) == 4) return sinf(x); else return psin_d(x);
}
PP_HD real pcos(real x) {
  if constexpr (sizeof(real) == 4) return cosf(x); else return pcos_d(x);
}

PP_HD real mmax(real a, real b) { return a >= b ? a : b; }
PP_HD real mmin(real a, real b) { return a <= b ? a : b; }
PP_HD real clip(real x, real lo, real hi) { return x < lo ? lo : (x > hi ? hi : x); }
PP_HD bool isbad(real x) { return x != x || x > kMaxVal || x < -kMaxVal; }

PP_HD void copy3(real* r, const real* a) { r[0] = a[0]; r[1] = a[1]; r[2] = a[2]; }
PP_HD void copy4(real* r, const real* a) { r[0] = a[0]; r[1] = a[1]; r[2] = a[2]; r[3] = a[3]; }
PP_HD void copy9(real* r, const real* a) { for (int i = 0; i < 9; i++) r[i] = a[i]; }
PP_HD void sub3(real* r, const real* a, const real* b) {
  r[0] = a[0] - b[0]; r[1] = a[1] - b[1]; r[2] = a[2] - b[2];
}
PP_HD void addto3(real* r, const real* a) { r[0] += a[0]; r[1] += a[1]; r[2] += a[2]; }
PP_HD void addtoscl3(real* r, const real* a, real s) {
  r[0] += a[0] * s; r[1] += a[1] * s; r[2] += a[2] * s;
}
PP_HD real dot3(const real* a, const real* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
PP_HD real norm3(const real* a) { return sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); }
PP_HD real dist3(const real* a, const real* b) {
  real d[3] = {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
  return sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
}
PP_HD real normalize3(real* v) {
  real n = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  if (n < kMinVal) { v[0] = 1; v[1] = 0; v[2] = 0; }
  else { real inv = 1 / n; v[0] *= inv; v[1] *= inv; v[2] *= inv; }
  return n;
}
PP_HD void cross(real* r, const real* a, const real* b) {
  real t0 = a[1] * b[2] - a[2] * b[1], t1 = a[2] * b[0] - a[0] * b[2], t2 = a[0] * b[1] - a[1] * b[0];
  r[0] = t0; r[1] = t1; r[2] = t2;
}
PP_HD void mulmatvec3(real* r, const real* m, const real* v) {
  real t0 = m[0] * v[0] + m[1] * v[1] + m[2] * v[2];
  real t1 = m[3] * v[0] + m[4] * v[1] + m[5] * v[2];
  real t2 = m[6] * v[0] + m[7] * v[1] + m[8] * v[2];
  r[0] = t0; r[1] = t1; r[2] = t2;
}
PP_HD void mulmattvec3(real* r, const real* m, const real* v) {
  real t0 = m[0] * v[0] + m[3] * v[1] + m[6] * v[2];
  real t1 = m[1] * v[0] + m[4] * v[1] + m[7] * v[2];
  real t2 = m[2] * v[0] + m[5] * v[1] + m[8] * v[2];
  r[0] = t0; r[1] = t1; r[2] = t2;
}
PP_HD void mulmatmat3(real* r, const real* a, const real* b) {
  real t[9];
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) t[3 * i + j] = a[3 * i] * b[j] + a[3 * i + 1] * b[3 + j] + a[3 * i + 2] * b[6 + j];
  copy9(r, t);
}
PP_HD void mulmattmat3(real* r, const real* a, const real* b) {
  real t[9];
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) t[3 * i + j] = a[i] * b[j] + a[3 + i] * b[3 + j] + a[6 + i] * b[6 + j];
  copy9(r, t);
}

PP_HD real normalize4(real* v) {
  real n = sqrt((v[0] * v[0] + v[1] * v[1]) + (v[2] * v[2] + v[3] * v[3]));
  if (n < kMinVal) { v[0] = 1; v[1] = 0; v[2] = 0; v[3] = 0; }
  else if (fabs(n - 1) > kMinVal) {
    real inv = 1 / n; v[0] *= inv; v[1] *= inv; v[2] *= inv; v[3] *= inv;
  }
  return n;
}
PP_HD void mulquat(real* r, const real* a, const real* b) {
  real t0 = (a[0] * b[0] - a[1] * b[1]) + (-a[2] * b[2] - a[3] * b[3]);
  real t1 = (a[0] * b[1] + a[1] * b[0]) + (a[2] * b[3] - a[3] * b[2]);
  real t2 = (a[0] * b[2] - a[1] * b[3]) + (a[2] * b[0] + a[3] * b[1]);
  real t3 = (a[0] * b[3] + a[1] * b[2]) + (-a[2] * b[1] + a[3] * b[0]);
  r[0] = t0; r[1] = t1; r[2] = t2; r[3] = t3;
}
// mji_rotVecQuat
PP_HD void rotvecquat(real* r, const real* v, const real* q) {
  if (q[0] == 1 && q[1] == 0 && q[2] == 0 && q[3] == 0) { copy3(r, v); return; }
  real t[3] = {q[0] * v[0] + q[2] * v[2] - q[3] * v[1], q[0] * v[1] + q[3] * v[0] - q[1] * v[2],
                 q[0] * v[2] + q[1] * v[1] - q[2] * v[0]};
  real r0 = v[0] + 2 * (q[2] * t[2] - q[3] * t[1]);
  real r1 = v[1] + 2 * (q[3] * t[0] - q[1] * t[2]);
  real r2 = v[2] + 2 * (q[1] * t[1] - q[2] * t[0]);
  r[0] = r0; r[1] = r1; r[2] = r2;
}
PP_HD void axisangle2quat(real* r, const real* axis, real angle) {
  if (angle == 0) { r[0] = 1; r[1] = 0; r[2] = 0; r[3] = 0; return; }
  real s = psin(angle * real(0.5));
  r[0] = pcos(angle * real(0.5)); r[1] = axis[0] * s; r[2] = axis[1] * s; r[3] = axis[2] * s;
}
PP_HD void quat2mat(real* r, const real* q) {
  if (q[0] == 1 && q[1] == 0 && q[2] == 0 && q[3] == 0) {
    r[0] = 1; r[1] = 0; r[2] = 0; r[3] = 0; r[4] = 1; r[5] = 0; r[6] = 0; r[7] = 0; r[8] = 1;
    return;
  }
  real q00 = q[0] * q[0], q01 = q[0] * q[1], q02 = q[0] * q[2], q03 = q[0] * q[3];
  real q11 = q[1] * q[1], q12 = q[1] * q[2], q13 = q[1] * q[3];
  real q22 = q[2] * q[2], q23 = q[2] * q[3], q33 = q[3] * q[3];
  r[0] = (q00 - q22) + (q11 - q33);
  r[4] = (q00 + q22) - (q11 + q33);
  r[8] = (q00 - q22) - (q11 - q33);
  r[1] = 2 * (q12 - q03);
  r[2] = 2 * (q13 + q02);
  r[3] = 2 * (q12 + q03);
  r[5] = 2 * (q23 - q01);
  r[6] = 2 * (q13 - q02);
  r[7] = 2 * (q23 + q01);
}
PP_HD void quatintegrate(real* quat, const real* vel, real scale) {
  real t[3] = {vel[0], vel[1], vel[2]}, qrot[4];
  real angle = scale * normalize3(t);
  axisangle2quat(qrot, t, angle);
  normalize4(quat);
  mulquat(quat, quat, qrot);
}

PP_HD void crossmotion(real* r, const real* vel, const real* v) {
  r[0] = -vel[2] * v[1] + vel[1] * v[2];
  r[1] = vel[2] * v[0] - vel[0] * v[2];
  r[2] = -vel[1] * v[0] + vel[0] * v[1];
  r[3] = -vel[2] * v[4] + vel[1] * v[5];
  r[4] = vel[2] * v[3] - vel[0] * v[5];
  r[5] = -vel[1] * v[3] + vel[0] * v[4];
  r[3] += -vel[5] * v[1] + vel[4] * v[2];
  r[4] += vel[5] * v[0] - vel[3] * v[2];
  r[5] += -vel[4] * v[0] + vel[3] * v[1];
}
PP_HD void crossforce(real* r, const real* vel, const real* f) {
  r[0] = -vel[2] * f[1] + vel[1] * f[2];
  r[1] = vel[2] * f[0] - vel[0] * f[2];
  r[2] = -vel[1] * f[0] + vel[0] * f[1];
  r[3] = -vel[2] * f[4] + vel[1] * f[5];
  r[4] = vel[2] * f[3] - vel[0] * f[5];
  r[5] = -vel[1] * f[3] + vel[0] * f[4];
  r[0] += -vel[5] * f[4] + vel[4] * f[5];
  r[1] += vel[5] * f[3] - vel[3] * f[5];
  r[2] += -vel[4] * f[3] + vel[3] * f[4];
}
PP_HD void inertcom(real* res, const real* inert, const real* mat, const real* dif, real mass) {
  real t[9] = {mat[0] * inert[0], mat[3] * inert[0], mat[6] * inert[0], mat[1] * inert[1], mat[4] * inert[1],
                 mat[7] * inert[1], mat[2] * inert[2], mat[5] * inert[2], mat[8] * inert[2]};
  res[0] = mat[0] * t[0] + mat[1] * t[3] + mat[2] * t[6];
  res[1] = mat[3] * t[1] + mat[4] * t[4] + mat[5] * t[7];
  res[2] = mat[6] * t[2] + mat[7] * t[5] + mat[8] * t[8];
  res[3] = mat[0] * t[1] + mat[1] * t[4] + mat[2] * t[7];
  res[4] = mat[0] * t[2] + mat[1] * t[5] + mat[2] * t[8];
  res[5] = mat[3] * t[2] + mat[4] * t[5] + mat[5] * t[8];
  res[0] += mass * (dif[1] * dif[1] + dif[2] * dif[2]);
  res[1] += mass * (dif[0] * dif[0] + dif[2] * dif[2]);
  res[2] += mass * (dif[0] * dif[0] + dif[1] * dif[1]);
  res[3] -= mass * dif[0] * dif[1];
  res[4] -= mass * dif[0] * dif[2];
  res[5] -= mass * dif[1] * dif[2];
  res[6] = mass * dif[0];
  res[7] = mass * dif[1];
  res[8] = mass * dif[2];
  res[9] = mass;
}
PP_HD void mulinertvec(real* r, const real* i, const real* v) {
  r[0] = i[0] * v[0] + i[3] * v[1] + i[4] * v[2] - i[8] * v[4] + i[7] * v[5];
  r[1] = i[3] * v[0] + i[1] * v[1] + i[5] * v[2] + i[8] * v[3] - i[6] * v[5];
  r[2] = i[4] * v[0] + i[5] * v[1] + i[2] * v[2] - i[7] * v[3] + i[6] * v[4];
  r[3] = i[8] * v[1] - i[7] * v[2] + i[9] * v[3];
  r[4] = i[6] * v[2] - i[8] * v[0] + i[9] * v[4];
  r[5] = i[7] * v[0] - i[6] * v[1] + i[9] * v[5];
}
PP_HD real dot6(const real* a, const real* b) {
  return ((a[0] * b[0] + a[2] * b[2]) + (a[1] * b[1] + a[3] * b[3])) + (a[4] * b[4] + a[5] * b[5]);
}
// mju_dot (AVX 판과 같은 순서)
PP_HD real dotn(const real* a, const real* b, int n) {
  int i = 0;
  real r0 = 0, r1 = 0, r2 = 0, r3 = 0;
  for (; i + 4 <= n; i += 4) {
    r0 += a[i] * b[i]; r1 += a[i + 1] * b[i + 1]; r2 += a[i + 2] * b[i + 2]; r3 += a[i + 3] * b[i + 3];
  }
  real r = (r0 + r2) + (r1 + r3);
  int k = n - i;
  if (k == 3) r += a[i] * b[i] + a[i + 1] * b[i + 1] + a[i + 2] * b[i + 2];
  else if (k == 2) r += a[i] * b[i] + a[i + 1] * b[i + 1];
  else if (k == 1) r += a[i] * b[i];
  return r;
}
PP_HD real normn(const real* a, int n) { return sqrt(dotn(a, a, n)); }
// mju_dotSparse
PP_HD real dotsparse(const real* v1, const real* v2, int nnz, const int* ind) {
  int i = 0;
  real r0 = 0, r1 = 0, r2 = 0, r3 = 0;
  for (; i + 4 <= nnz; i += 4) {
    r0 += v1[i] * v2[ind[i]]; r1 += v1[i + 1] * v2[ind[i + 1]];
    r2 += v1[i + 2] * v2[ind[i + 2]]; r3 += v1[i + 3] * v2[ind[i + 3]];
  }
  real r = (r0 + r2) + (r1 + r3);
  for (; i < nnz; i++) r += v1[i] * v2[ind[i]];
  return r;
}
// mju_makeFrame
PP_HD void makeframe(real* f) {
  normalize3(f);
  if (dot3(f + 3, f + 3) < 0.25) {
    f[3] = f[4] = f[5] = 0;
    if (f[1] < 0.5 && f[1] > -0.5) f[4] = 1; else f[5] = 1;
  }
  real d = dot3(f, f + 3), t[3] = {f[0] * d, f[1] * d, f[2] * d};
  f[3] -= t[0]; f[4] -= t[1]; f[5] -= t[2];
  normalize3(f + 3);
  cross(f + 6, f, f + 3);
}

}  // namespace PP_NS
}  // namespace pp
