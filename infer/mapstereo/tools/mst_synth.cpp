// mst_synth: 합성 확인. 결이 있는 책상 평면(z = desk_z) + 상자(높이 4 cm)를 여러 자세에서 그려 mapstereo 에 넣고
// 참 깊이와의 차(중앙값 · p90 상대 오차)와 받아들인 비율을 적는다. 커널 기하(투영 · 평면 · 되돌림) 확인용.
#include <cmath>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cstdlib>

#include "mapstereo.h"

static float tex(float x, float y) {
  float v = 0;
  for (int k = 0; k < 6; k++) {
    const float f = 40.f * (k + 1) * 1.7f;
    v += std::sin(f * x + 1.3f * k) * std::cos(f * 0.8f * y + 0.7f * k) / (k + 1);
  }
  return 128.f + 90.f * v / 2.5f;
}

int main() {
  const int w = 640, h = 480;
  const float dz = -0.015f, bh = 0.04f;
  mst_intr K{600, 600, 319.5f, 239.5f, {0, 0, 0, 0, 0}};
  char err[256];
  mst_ctx* c = mst_open(w, h, 12, nullptr, err, sizeof err);
  if (!c) { printf("open %s\n", err); return 1; }
  mst_opts o;
  mst_default_opts(&o);
  auto env = [](const char* k, double dd) { const char* s = getenv(k); return s ? atof(s) : dd; };
  o.ncc_min = env("MST_NCC", o.ncc_min);
  o.margin_min = env("MST_MARGIN", o.margin_min);
  o.min_views = int(env("MST_MINV", o.min_views));
  o.geo_rel = env("MST_GEO", o.geo_rel);
  o.n_depth = int(env("MST_ND", o.n_depth));
  o.n_height = int(env("MST_NH", o.n_height));
  std::vector<uint8_t> rgb(w * h * 3);
  std::vector<float> ztrue(w * h), d(w * h);
  for (int f = 0; f < 10; f++) {
    // 카메라: (cx, cy, 0.35) 에서 아래를 봄(조금 기울임)
    const float px = 0.2f + 0.012f * f, py = 0.01f * std::sin(f * 0.9f), pz = 0.33f;
    const float tilt = 0.25f + 0.06f * std::sin(1.7f * f);  // x 축 둘레 기울기(장면마다 바뀜)
    // OpenCV 카메라 → 세계: 열 = 카메라 x, y, z 축
    float R[9] = {1, 0, 0, 0, -std::cos(tilt), -std::sin(tilt), 0, std::sin(tilt), -std::cos(tilt)};
    // z 열 = (0, -sin, -cos): 아래 + 앞으로 기움; y 열 = (0, -cos, sin)
    R[1] = 0; R[4] = -std::cos(tilt); R[7] = std::sin(tilt);
    R[2] = 0; R[5] = -std::sin(tilt); R[8] = -std::cos(tilt);
    {  // 세계 z 둘레 돌림(장면마다)
      const float a = 0.08f * std::cos(1.3f * f), ca = std::cos(a), sa = std::sin(a);
      float Q[9];
      for (int k = 0; k < 3; k++) {
        Q[k] = ca * R[k] - sa * R[3 + k];
        Q[3 + k] = sa * R[k] + ca * R[3 + k];
        Q[6 + k] = R[6 + k];
      }
      for (int k = 0; k < 9; k++) R[k] = Q[k];
    }
    float T[16] = {R[0], R[1], R[2], px, R[3], R[4], R[5], py, R[6], R[7], R[8], pz, 0, 0, 0, 1};
    for (int v = 0; v < h; v++)
      for (int u = 0; u < w; u++) {
        const float x = (u - K.cx) / K.fx, y = (v - K.cy) / K.fy;
        const float dx = R[0] * x + R[1] * y + R[2], dy = R[3] * x + R[4] * y + R[5], dzz = R[6] * x + R[7] * y + R[8];
        // 상자 윗면(0.25..0.32, -0.04..0.04) 먼저
        float l = (dz + bh - pz) / dzz;
        float X = px + l * dx, Y = py + l * dy;
        if (!(X > 0.25f && X < 0.32f && Y > -0.04f && Y < 0.04f)) {
          l = (dz - pz) / dzz;
          X = px + l * dx;
          Y = py + l * dy;
        }
        ztrue[v * w + u] = l;
        const uint8_t g = uint8_t(std::min(255.f, std::max(0.f, tex(X, Y))));
        for (int k = 0; k < 3; k++) rgb[(v * w + u) * 3 + k] = g;
      }
    mst_info info{};
    std::vector<float> pairs(8192 * 4);
    mst_step(c, rgb.data(), nullptr, &K, T, &o, ztrue.data(), 0, 0.5f, 4, pairs.data(), 8192, &info);
    mst_download(c, d.data(), nullptr);
    std::vector<float> e;
    for (int i = 0; i < w * h; i++)
      if (d[i] > 0) e.push_back(std::fabs(d[i] - ztrue[i]) / ztrue[i]);
    std::sort(e.begin(), e.end());
    printf("frame %d views %d valid %d (%.1f%%) rel err p50 %.4f p90 %.4f gpu %.1f ms\n", f, info.views, info.n_valid, 100.0 * info.n_valid / (w * h),
           e.empty() ? NAN : e[e.size() / 2], e.empty() ? NAN : e[e.size() * 9 / 10], info.gpu_ms);
  }
  mst_close(c);
}
