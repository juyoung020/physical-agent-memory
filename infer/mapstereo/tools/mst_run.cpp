// mst_run <덤프 폴더> [깊이 저장할 장면 번호…]: `pam mapeval stdump` 가 남긴 장면(사진 · 내부 · 자세 · DA3 깊이)을 차례로
// mapstereo 에 넣고 장면마다 시간 · 받아들인 화소 · 짝 · 스테레오/DA3 비율 · 선형 맞춤(RANSAC) 성공을 적는다.
// 덤프 형식: frames.txt 한 줄 = 번호 w h fx fy cx cy k1 k2 p1 p2 k3 T_wc(16, 행 우선, OpenCV), rgb_<번호>.raw(u8 RGB), z_<번호>.f32
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "mapstereo.h"

static std::vector<char> slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  return std::vector<char>((std::istreambuf_iterator<char>(f)), {});
}

static double env(const char* k, double d) {
  const char* s = getenv(k);
  return s ? atof(s) : d;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "mst_run <dump> [save idx...]\n");
    return 2;
  }
  const std::string dir = argv[1];
  std::set<int> save;
  for (int i = 2; i < argc; i++) save.insert(atoi(argv[i]));
  std::ifstream ft(dir + "/frames.txt");
  std::string line;
  mst_ctx* c = nullptr;
  mst_opts o;
  mst_default_opts(&o);
  o.ncc_min = env("MST_NCC", o.ncc_min);
  o.margin_min = env("MST_MARGIN", o.margin_min);
  o.min_views = int(env("MST_MINV", o.min_views));
  o.max_views = int(env("MST_MAXV", o.max_views));
  o.n_depth = int(env("MST_ND", o.n_depth));
  o.n_height = int(env("MST_NH", o.n_height));
  o.bmin = env("MST_BMIN", o.bmin);
  o.bmax = env("MST_BMAX", o.bmax);
  o.geo_rel = env("MST_GEO", o.geo_rel);
  o.rel_tol = env("MST_TOL", o.rel_tol);
  const int ring = int(env("MST_RING", 12));
  std::vector<float> pairs(8192 * 4);
  int nf = 0, nfit = 0;
  std::vector<double> gpu, a_all, valid_all;
  while (std::getline(ft, line)) {
    std::istringstream is(line);
    int idx, w, h;
    mst_intr K;
    float T[16];
    is >> idx >> w >> h >> K.fx >> K.fy >> K.cx >> K.cy;
    for (float& d : K.dist) is >> d;
    for (float& t : T) is >> t;
    if (!c) {
      char err[256] = {0};
      c = mst_open(w, h, ring, nullptr, err, sizeof err);
      if (!c) {
        fprintf(stderr, "open: %s\n", err);
        return 1;
      }
    }
    char b[64];
    snprintf(b, sizeof b, "/rgb_%04d.raw", idx);
    auto rgb = slurp(dir + b);
    snprintf(b, sizeof b, "/z_%04d.f32", idx);
    auto zb = slurp(dir + b);
    const float* z = zb.size() == size_t(w) * h * 4 ? reinterpret_cast<const float*>(zb.data()) : nullptr;
    mst_info info{};
    if (mst_step(c, reinterpret_cast<const uint8_t*>(rgb.data()), nullptr, &K, T, &o, z, 0, 0.02f, 4, pairs.data(), 8192, &info) != 0) {
      fprintf(stderr, "step: %s\n", mst_last_error(c));
      return 1;
    }
    nf++;
    if (nf > 3) gpu.push_back(info.gpu_ms);
    valid_all.push_back(info.n_valid);
    // 비율 · RANSAC 선형 맞춤(depth.rs stereo_fit 과 같은 문턱)
    std::vector<double> r;
    for (int k = 0; k < info.n_pairs; k++) r.push_back(pairs[4 * k + 2] / pairs[4 * k + 3]);
    std::sort(r.begin(), r.end());
    auto q = [&](double f) { return r.empty() ? NAN : r[size_t(f * (r.size() - 1))]; };
    double fa = NAN, fb = 0;
    int best = 0;
    if (info.n_pairs >= 30) {
      unsigned s = 12345;
      auto rnd = [&](int m) { s = s * 1103515245u + 12345u; return int((s >> 8) % m); };
      auto inl = [&](double a, double bb, int k) { double zz = pairs[4 * k + 3], d = pairs[4 * k + 2]; return std::fabs(a * zz + bb - d) < 0.015 * d + 0.002; };
      double ba = 1, bb = 0;
      for (int it = 0; it < 200; it++) {
        int i = rnd(info.n_pairs), j = rnd(info.n_pairs);
        double z1 = pairs[4 * i + 3], d1 = pairs[4 * i + 2], z2 = pairs[4 * j + 3], d2 = pairs[4 * j + 2];
        double a, bq;
        if (std::fabs(z1 - z2) < 0.01) { a = d1 / z1; bq = 0; } else { a = (d1 - d2) / (z1 - z2); bq = d1 - a * z1; }
        int cnt = 0;
        for (int k = 0; k < info.n_pairs; k++) cnt += inl(a, bq, k);
        if (cnt > best) { best = cnt; ba = a; bb = bq; }
      }
      if (best >= 30 && best * 2 >= info.n_pairs && ba > 0.4 && ba < 2.5) {
        fa = ba;
        fb = bb;
        nfit++;
        a_all.push_back(ba);
      }
    }
    printf("%4d views %d kf %d ring %d valid %6d pairs %5d ratio p10/50/90 %.3f %.3f %.3f fit a %.3f b %.4f inl %d gpu %.1f ms wall %.1f ms\n", idx, info.views,
           info.keyframe, info.ring, info.n_valid, info.n_pairs, q(0.1), q(0.5), q(0.9), fa, fb, best, info.gpu_ms, info.wall_ms);
    if (getenv("MST_HSTAT") && nf % 15 == 0) {
      // 세계 높이 분포(왜곡 없는 덤프용): 받아들인 화소와 DA3 깊이 둘 다
      std::vector<float> d(size_t(w) * h);
      mst_download(c, d.data(), nullptr);
      std::vector<float> hs, hz;
      for (int v = 0; v < h; v += 2)
        for (int u = 0; u < w; u += 2) {
          const float x = (u - K.cx) / K.fx, y = (v - K.cy) / K.fy;
          auto wz = [&](float l) { return T[11] + l * (T[8] * x + T[9] * y + T[10]); };
          const float dd = d[v * w + u];
          if (dd > 0) hs.push_back(wz(dd));
          if (z && z[v * w + u] > 0) hz.push_back(wz(z[v * w + u]));
        }
      std::sort(hs.begin(), hs.end());
      std::sort(hz.begin(), hz.end());
      auto p = [](std::vector<float>& a, double f) { return a.empty() ? NAN : a[size_t(f * (a.size() - 1))]; };
      printf("   height stereo p10/25/50/75/90 %.3f %.3f %.3f %.3f %.3f | da3 %.3f %.3f %.3f %.3f %.3f\n", p(hs, .1), p(hs, .25), p(hs, .5), p(hs, .75),
             p(hs, .9), p(hz, .1), p(hz, .25), p(hz, .5), p(hz, .75), p(hz, .9));
    }
    if (save.count(idx)) {
      std::vector<float> d(size_t(w) * h), cf(size_t(w) * h);
      mst_download(c, d.data(), cf.data());
      snprintf(b, sizeof b, "/st_%04d.f32", idx);
      std::ofstream(dir + b, std::ios::binary).write(reinterpret_cast<char*>(d.data()), d.size() * 4);
      snprintf(b, sizeof b, "/stc_%04d.f32", idx);
      std::ofstream(dir + b, std::ios::binary).write(reinterpret_cast<char*>(cf.data()), cf.size() * 4);
    }
  }
  std::sort(gpu.begin(), gpu.end());
  std::sort(a_all.begin(), a_all.end());
  std::sort(valid_all.begin(), valid_all.end());
  printf("frames %d fit_ok %d a p10/50/90 %.3f %.3f %.3f valid p50 %.0f gpu p50 %.1f p95 %.1f ms\n", nf, nfit,
         a_all.empty() ? NAN : a_all[a_all.size() / 10], a_all.empty() ? NAN : a_all[a_all.size() / 2], a_all.empty() ? NAN : a_all[a_all.size() * 9 / 10],
         valid_all.empty() ? 0 : valid_all[valid_all.size() / 2], gpu.empty() ? NAN : gpu[gpu.size() / 2], gpu.empty() ? NAN : gpu[gpu.size() * 95 / 100]);
  mst_close(c);
}
