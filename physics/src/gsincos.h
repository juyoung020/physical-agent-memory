// glibc 2.35 의 sin/cos (sysdeps/ieee754/dbl-64/s_sin.c, x86_64 FMA 판 __sin_fma/__cos_fma) 를 그대로 옮겼다.
// MuJoCo(libmujoco) 는 이 glibc 함수를 부르므로, GPU 에서 같은 값을 내려면 같은 알고리즘 · 같은 FMA 위치가
// 필요하다 (FMA 위치는 libm 의 기계어에서 확인). |x| < 105414350 만 (큰 인자의 branred 는 없음).
// LGPL-2.1 (IBM Accurate Mathematical Library) 에서 옮긴 부분.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include "sincostab.h"

#ifdef __CUDACC__
#define PG_HD __host__ __device__ inline
#else
#define PG_HD inline
#endif

namespace pp {
namespace gl {

PG_HD double bits(uint64_t u) {
  double d;
  memcpy(&d, &u, 8);
  return d;
}
PG_HD uint64_t ubits(double d) {
  uint64_t u;
  memcpy(&u, &d, 8);
  return u;
}
PG_HD double tab(int k) { return bits(kSinCosTab[k]); }
PG_HD double F(double a, double b, double c) { return fma(a, b, c); }

constexpr double s1 = -0x1.5555555555555p-3, s2 = 0x1.1111111110ECEp-7, s3 = -0x1.A01A019DB08B8p-13,
                 s4 = 0x1.71DE27B9A7ED9p-19, s5 = -0x1.ADDFFC2FCDF59p-26;
constexpr double big = 0x1.8000000000000p45, hp0 = 0x1.921FB54442D18p0, hp1 = 0x1.1A62633145C07p-54;
constexpr double mp1 = 0x1.921FB58000000p0, mp2 = -0x1.DDE973C000000p-27, pp3 = -0x1.CB3B398000000p-55,
                 pp4 = -0x1.d747f23e32ed7p-83, hpinv = 0x1.45F306DC9C883p-1, toint = 0x1.8000000000000p52;
constexpr double sn3 = -1.66666666666664880952546298448555E-01, sn5 = 8.33333214285722277379541354343671E-03,
                 cs2 = 4.99999999999999999999950396842453E-01, cs4 = -4.16666666666664434524222570944589E-02,
                 cs6 = 1.38888874007937613028114285595617E-03;

PG_HD double taylor_sin(double xx, double x, double dx) {
  double poly = F(F(F(F(s5, xx, s4), xx, s3), xx, s2), xx, s1);
  double t = F(F(poly, x, -(0.5 * dx)), xx, dx);
  return x + t;
}

PG_HD double do_cos(double x, double dx) {
  if (x < 0) dx = -dx;
  double ux = big + fabs(x);
  x = fabs(x) - (ux - big) + dx;
  double xx = x * x;
  double s = F(x * xx, F(xx, sn5, sn3), x);
  double c = xx * F(xx, F(xx, cs6, cs4), cs2);
  int k = (int)(uint32_t)ubits(ux) << 2;
  double sn = tab(k), ssn = tab(k + 1), cs = tab(k + 2), ccs = tab(k + 3);
  double cor = F(-sn, s, F(-cs, c, F(-s, ssn, ccs)));
  return cs + cor;
}

PG_HD double do_sin(double x, double dx) {
  double xold = x;
  if (fabs(x) < 0.126) return taylor_sin(x * x, x, dx);
  if (x <= 0) dx = -dx;
  double ux = big + fabs(x);
  x = fabs(x) - (ux - big);
  double xx = x * x;
  double s = x + F(x * xx, F(xx, sn5, sn3), dx);
  double c = F(x, dx, xx * F(xx, F(xx, cs6, cs4), cs2));
  int k = (int)(uint32_t)ubits(ux) << 2;
  double sn = tab(k), ssn = tab(k + 1), cs = tab(k + 2), ccs = tab(k + 3);
  double cor = F(s, cs, F(-c, sn, F(s, ccs, ssn)));
  return copysign(sn + cor, xold);
}

PG_HD int reduce_sincos(double x, double* a, double* da) {
  double t = F(x, hpinv, toint);
  double xn = t - toint;
  double y = F(-xn, mp2, F(-xn, mp1, x));
  int n = (int)(uint32_t)ubits(t) & 3;
  double t2 = F(-xn, pp3, y);
  double db = F(-pp3, xn, y - t2);
  double b = F(-xn, pp4, t2);
  db += F(-xn, pp4, t2 - b);
  *a = b;
  *da = db;
  return n;
}

PG_HD double do_sincos(double a, double da, int n) {
  double r = (n & 1) ? do_cos(a, da) : do_sin(a, da);
  return (n & 2) ? -r : r;
}

PG_HD double sin(double x) {
  uint32_t k = (uint32_t)(ubits(x) >> 32) & 0x7fffffff;
  if (k < 0x3e500000) return x;
  if (k < 0x3feb6000) return do_sin(x, 0);
  if (k < 0x400368fd) return copysign(do_cos(hp0 - fabs(x), hp1), x);
  if (k < 0x419921FB) {
    double a, da;
    int n = reduce_sincos(x, &a, &da);
    return do_sincos(a, da, n);
  }
  return ::sin(x);
}

PG_HD double cos(double x) {
  uint32_t k = (uint32_t)(ubits(x) >> 32) & 0x7fffffff;
  if (k < 0x3e400000) return 1.0;
  if (k < 0x3feb6000) return do_cos(x, 0);
  if (k < 0x400368fd) {
    double y = hp0 - fabs(x), a = y + hp1, da = (y - a) + hp1;
    return do_sin(a, da);
  }
  if (k < 0x419921FB) {
    double a, da;
    int n = reduce_sincos(x, &a, &da);
    return do_sincos(a, da, n + 1);
  }
  return ::cos(x);
}

}  // namespace gl
}  // namespace pp
