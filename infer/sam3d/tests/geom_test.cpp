// 기하 단계 시험: 합성 지우개(72×27×12 mm)로 닫기 · 간소화 · 볼록 분해 · 미터 맞춤 · 여러 시점 다듬기 · 접촉
// 생성 메쉬 흉내 = 두께를 틀리게 추정한(16 mm 비율) 모델 단위 상자 + 잡음
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "pam/sam3d.h"

struct M {
  std::vector<float> v;
  std::vector<int> f;
  pam_s3d_mesh c() { return {(int)v.size() / 3, (int)f.size() / 3, v.data(), f.data(), nullptr, nullptr}; }
};

// 면마다 n×n 으로 나눈 상자(꼭짓점 공유)
static M box(float sx, float sy, float sz, int n) {
  M m;
  auto idx = [&](int i, int j, int k) { return i + (n + 1) * (j + (n + 1) * k); };
  std::vector<int> map((n + 1) * (n + 1) * (n + 1), -1);
  auto vid = [&](int i, int j, int k) {
    int& r = map[idx(i, j, k)];
    if (r < 0) {
      r = (int)m.v.size() / 3;
      m.v.push_back(sx * ((float)i / n - 0.5f));
      m.v.push_back(sy * ((float)j / n - 0.5f));
      m.v.push_back(sz * ((float)k / n - 0.5f));
    }
    return r;
  };
  for (int ax = 0; ax < 3; ax++)
    for (int side = 0; side < 2; side++)
      for (int a = 0; a < n; a++)
        for (int b = 0; b < n; b++) {
          int q[4][3];
          int uv[4][2] = {{a, b}, {a + 1, b}, {a + 1, b + 1}, {a, b + 1}};
          for (int t = 0; t < 4; t++) {
            int c[3];
            c[ax] = side * n;
            c[(ax + 1) % 3] = uv[t][0];
            c[(ax + 2) % 3] = uv[t][1];
            memcpy(q[t], c, sizeof c);
          }
          int i0 = vid(q[0][0], q[0][1], q[0][2]), i1 = vid(q[1][0], q[1][1], q[1][2]), i2 = vid(q[2][0], q[2][1], q[2][2]),
              i3 = vid(q[3][0], q[3][1], q[3][2]);
          if (side == 1) m.f.insert(m.f.end(), {i0, i1, i2, i0, i2, i3});
          else m.f.insert(m.f.end(), {i0, i2, i1, i0, i3, i2});
        }
  return m;
}

static void rot(float ax, float ay, float az, float R[9]) {
  float cx = cosf(ax), sx = sinf(ax), cy = cosf(ay), sy = sinf(ay), cz = cosf(az), sz = sinf(az);
  float Rx[9] = {1, 0, 0, 0, cx, -sx, 0, sx, cx}, Ry[9] = {cy, 0, sy, 0, 1, 0, -sy, 0, cy}, Rz[9] = {cz, -sz, 0, sz, cz, 0, 0, 0, 1};
  float T[9];
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) {
      T[i * 3 + j] = 0;
      for (int k = 0; k < 3; k++) T[i * 3 + j] += Ry[i * 3 + k] * Rx[k * 3 + j];
    }
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) {
      R[i * 3 + j] = 0;
      for (int k = 0; k < 3; k++) R[i * 3 + j] += Rz[i * 3 + k] * T[k * 3 + j];
    }
}
static void mkT(const float R[9], float tx, float ty, float tz, float T[16]) {
  memset(T, 0, 64);
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) T[i * 4 + j] = R[i * 3 + j];
  T[3] = tx, T[7] = ty, T[11] = tz, T[15] = 1;
}

// 참 상자를 T(물체 → 카메라)로 두고 깊이를 광선 추적
static std::vector<float> render_depth(M& truth, const float T[16], const float K[9], int w, int h) {
  std::vector<float> P(truth.v.size());
  for (size_t i = 0; i < truth.v.size() / 3; i++)
    for (int r = 0; r < 3; r++)
      P[3 * i + r] = T[r * 4] * truth.v[3 * i] + T[r * 4 + 1] * truth.v[3 * i + 1] + T[r * 4 + 2] * truth.v[3 * i + 2] + T[r * 4 + 3];
  std::vector<float> d((size_t)w * h, 0.f);
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++) {
      float dir[3] = {(x - K[2]) / K[0], (y - K[5]) / K[4], 1};
      float best = 1e9f;
      for (size_t f = 0; f < truth.f.size() / 3; f++) {
        float* a = &P[3 * truth.f[3 * f]];
        float* b = &P[3 * truth.f[3 * f + 1]];
        float* c = &P[3 * truth.f[3 * f + 2]];
        float e1[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, e2[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
        float pv[3] = {dir[1] * e2[2] - dir[2] * e2[1], dir[2] * e2[0] - dir[0] * e2[2], dir[0] * e2[1] - dir[1] * e2[0]};
        float det = e1[0] * pv[0] + e1[1] * pv[1] + e1[2] * pv[2];
        if (fabsf(det) < 1e-12f) continue;
        float tv[3] = {-a[0], -a[1], -a[2]};
        float u = (tv[0] * pv[0] + tv[1] * pv[1] + tv[2] * pv[2]) / det;
        if (u < 0 || u > 1) continue;
        float qv[3] = {tv[1] * e1[2] - tv[2] * e1[1], tv[2] * e1[0] - tv[0] * e1[2], tv[0] * e1[1] - tv[1] * e1[0]};
        float v = (dir[0] * qv[0] + dir[1] * qv[1] + dir[2] * qv[2]) / det;
        if (v < 0 || u + v > 1) continue;
        float t = (e2[0] * qv[0] + e2[1] * qv[1] + e2[2] * qv[2]) / det;
        if (t > 0 && t < best) best = t;
      }
      if (best < 1e8f) d[(size_t)y * w + x] = best;  // dir.z = 1 이므로 t = 깊이
    }
  return d;
}

#define CK(x)                                                         \
  do {                                                                \
    if ((x) != 0) {                                                   \
      fprintf(stderr, "실패 %s: %s\n", #x, pam_s3d_last_error()); \
      return 1;                                                       \
    }                                                                 \
  } while (0)

static double ms_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  const char* outdir = argc > 1 ? argv[1] : nullptr;
  int fails = 0;
  auto expect = [&](bool ok, const char* what) {
    printf("  [%s] %s\n", ok ? "통과" : "실패", what);
    fails += !ok;
  };
  // 생성 메쉬 흉내: 모델 단위(긴 변 1), 두께 16/72 로 틀림, 잡음
  M gen = box(1.f, 27.f / 72, 16.f / 72, 24);
  std::mt19937 rng(3);
  std::normal_distribution<float> N(0, 0.003f);
  for (auto& x : gen.v) x += N(rng);
  pam_s3d_mesh g = gen.c();
  auto t0 = std::chrono::steady_clock::now();
  pam_s3d_mesh wt{}, simp{};
  CK(pam_s3d_watertight(&g, 64, &wt));
  double t_wt = ms_since(t0);
  printf("닫기: %d 꼭짓점 %d 면, 닫힘 %d, 부피 %.4f(원래 %.4f), %.1f ms\n", wt.nv, wt.nf, pam_s3d_is_watertight(&wt),
         pam_s3d_volume(&wt), pam_s3d_volume(&g), t_wt);
  expect(pam_s3d_is_watertight(&wt) == 1, "닫기 결과가 닫힌 다양체");
  t0 = std::chrono::steady_clock::now();
  CK(pam_s3d_simplify(&wt, 2000, &simp));
  printf("간소화: %d 면, 닫힘 %d, 부피 %.4f, %.1f ms\n", simp.nf, pam_s3d_is_watertight(&simp), pam_s3d_volume(&simp), ms_since(t0));
  expect(simp.nf <= 2000 && pam_s3d_is_watertight(&simp) == 1, "간소화 ≤ 2000 면, 닫힘 유지");
  expect(fabs(pam_s3d_volume(&simp) / pam_s3d_volume(&wt) - 1) < 0.02, "간소화 부피 차 < 2%");

  // 카메라 · 참 물체
  const int W = 640, H = 480;
  float K[9] = {600, 0, 320, 0, 600, 240, 0, 0, 1};
  M truth = box(0.072f, 0.027f, 0.012f, 1);
  float R[9], Ttrue[16];
  rot(-1.0f, 0.35f, 0.4f, R);
  mkT(R, 0.01f, -0.005f, 0.22f, Ttrue);
  auto depth = render_depth(truth, Ttrue, K, W, H);
  float* pts;
  int npts;
  CK(pam_s3d_depth_points(depth.data(), nullptr, W, H, K, 2, &pts, &npts));
  // 초기값: 회전 8° 어긋남, 위치 1 cm, 크기 30% 틀림(모델 단위 1 → 0.072 m 가 참)
  float R0[9], T0[16];
  rot(-1.0f + 0.1f, 0.35f - 0.08f, 0.4f + 0.05f, R0);
  mkT(R0, 0.02f, 0.0f, 0.23f, T0);
  float scale = 0.072f * 1.3f;
  pam_s3d_fit fit{};
  t0 = std::chrono::steady_clock::now();
  CK(pam_s3d_align(&simp, pts, npts, K, W, H, 0, T0, &scale, &fit));
  double t_al = ms_since(t0);
  double terr = sqrt(pow(T0[3] - Ttrue[3], 2) + pow(T0[7] - Ttrue[7], 2) + pow(T0[11] - Ttrue[11], 2));
  printf("맞춤: 관측 %d 점, rms %.2f mm, 중앙 %.2f mm, 짝 %.2f, 반복 %d, 크기 %.4f(참 0.072), 위치 차 %.2f mm, %.1f ms\n", npts,
         fit.rms * 1e3, fit.median * 1e3, fit.inlier, fit.iters, scale, terr * 1e3, t_al);
  expect(fit.rms < 1.5e-3 && fabs(scale / 0.072 - 1) < 0.05, "맞춤 rms < 1.5 mm, 크기 차 < 5%");

  // 미터로 굽고 여러 시점 다듬기
  pam_s3d_mesh met{};
  {
    std::vector<float> v(simp.verts, simp.verts + simp.nv * 3);
    std::vector<int> f(simp.faces, simp.faces + simp.nf * 3);
    met.nv = simp.nv, met.nf = simp.nf;
    met.verts = (float*)malloc(v.size() * 4), met.faces = (int*)malloc(f.size() * 4);
    memcpy(met.verts, v.data(), v.size() * 4), memcpy(met.faces, f.data(), f.size() * 4);
  }
  pam_s3d_bake_scale(&met, scale);
  float ext[3];
  pam_s3d_extents(&met, ext);
  printf("맞춤 뒤 크기: %.1f × %.1f × %.1f mm\n", ext[0] * 1e3, ext[1] * 1e3, ext[2] * 1e3);
  // 시점: 첫 시점(맞춘 자세) + 참 물체를 다르게 돌린 두 시점(자세는 FK 로 안다고 봄: 맞춘 자세 기준 상대 회전)
  std::vector<std::vector<float>> depths;
  std::vector<pam_s3d_view> views;
  float Tfit[16];
  memcpy(Tfit, T0, 64);
  float angles[4][3] = {{0, 0, 0}, {1.1f, 0.0f, 0.3f}, {-0.5f, 1.2f, 0}, {3.14159f, 0, 0}};
  for (auto& a : angles) {
    // 참: Ttrue · Ra(물체 틀 회전), 추정: Tfit · Ra
    float Ra[9];
    rot(a[0], a[1], a[2], Ra);
    float Tt[16], Tf[16];
    auto compose = [&](const float* A, float* out) {
      memset(out, 0, 64);
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++)
          for (int k = 0; k < 3; k++) out[i * 4 + j] += A[i * 4 + k] * Ra[k * 3 + j];
        out[i * 4 + 3] = A[i * 4 + 3];
      }
      out[15] = 1;
    };
    compose(Ttrue, Tt);
    // 추정 자세 = 참 자세 · (첫 맞춤의 물체 틀 오차 E = Ttrue⁻¹·Tfit) — FK 로 카메라가 움직여도 E 는 그대로
    float E[16], Ti[16];
    memset(Ti, 0, 64);
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) Ti[i * 4 + j] = Ttrue[j * 4 + i];
      Ti[i * 4 + 3] = -(Ttrue[0 * 4 + i] * Ttrue[3] + Ttrue[1 * 4 + i] * Ttrue[7] + Ttrue[2 * 4 + i] * Ttrue[11]);
    }
    Ti[15] = 1;
    auto mul = [](const float* A, const float* B, float* C) {
      for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) {
          C[i * 4 + j] = 0;
          for (int k = 0; k < 4; k++) C[i * 4 + j] += A[i * 4 + k] * B[k * 4 + j];
        }
    };
    mul(Ti, Tfit, E);
    mul(Tt, E, Tf);
    depths.push_back(render_depth(truth, Tt, K, W, H));
    pam_s3d_view vw{};
    vw.depth = depths.back().data();
    vw.w = W, vw.h = H;
    memcpy(vw.K, K, 36);
    memcpy(vw.T_cam_obj, Tf, 64);
    views.push_back(vw);
  }
  pam_s3d_view_report vr{};
  t0 = std::chrono::steady_clock::now();
  pam_s3d_mesh r1{}, r4{}, r4s{};
  CK(pam_s3d_refine_views(&met, 1, views.data(), 64, 0.f, &r1, &vr));
  pam_s3d_extents(&r1, ext);
  printf("한 시점 다듬기: 잰 꼭짓점 %d/%d → %.1f × %.1f × %.1f mm, 닫힘 %d, %.1f ms\n", vr.n_measured, r1.nv, ext[0] * 1e3,
         ext[1] * 1e3, ext[2] * 1e3, pam_s3d_is_watertight(&r1), ms_since(t0));
  t0 = std::chrono::steady_clock::now();
  CK(pam_s3d_refine_views(&met, 4, views.data(), 64, 0.f, &r4, &vr));
  double t_rv = ms_since(t0);
  CK(pam_s3d_simplify(&r4, 2000, &r4s));
  pam_s3d_free_mesh(&met);
  met = r4s;
  pam_s3d_extents(&met, ext);
  printf("네 시점 다듬기: 잰 꼭짓점 %d/%d → 간소화 %d 면 %.1f × %.1f × %.1f mm, 닫힘 %d, %.1f ms\n", vr.n_measured, r4.nv, met.nf,  ext[0] * 1e3, ext[1] * 1e3,
         ext[2] * 1e3, pam_s3d_is_watertight(&met), t_rv);
  expect(fabs(ext[0] - 0.072) < 2.5e-3 && fabs(ext[1] - 0.027) < 2.5e-3 && fabs(ext[2] - 0.012) < 2.5e-3,
         "네 시점 뒤 크기 ±2.5 mm");
  if (outdir) {
    char p[512];
    snprintf(p, sizeof p, "%s/eraser_views.obj", outdir);
    pam_s3d_write_obj(&met, p);
  }

  // 접촉만으로(시점 다듬기 전 메쉬): 두께 축을 따라 12 mm 로 집음
  pam_s3d_mesh met2{};
  CK(pam_s3d_watertight(&simp, 64, &met2));  // 새 복사본
  pam_s3d_free_mesh(&met2);
  {
    met2.nv = simp.nv, met2.nf = simp.nf;
    met2.verts = (float*)malloc(simp.nv * 12), met2.faces = (int*)malloc(simp.nf * 12);
    memcpy(met2.verts, simp.verts, simp.nv * 12), memcpy(met2.faces, simp.faces, simp.nf * 12);
  }
  pam_s3d_bake_scale(&met2, scale);
  pam_s3d_extents(&met2, ext);
  float before_thick = ext[2];
  pam_s3d_contact ct{{0.002f, 0.001f, -0.010f}, {0.002f, 0.001f, 0.010f}, 0.012f};
  pam_s3d_contact_report cr{};
  CK(pam_s3d_refine_contact(&met2, 1, &ct, &cr));
  pam_s3d_extents(&met2, ext);
  printf("접촉: 축 두께 %.2f → %.2f mm(폭 12), s %.3f, 주축 크기 %.1f × %.1f × %.1f mm(전 두께 %.1f)\n", cr.before * 1e3,
         cr.after * 1e3, cr.s, ext[0] * 1e3, ext[1] * 1e3, ext[2] * 1e3, before_thick * 1e3);
  expect(fabs(cr.after - 0.012) < 0.5e-3, "접촉 뒤 축 두께 = 폭 ±0.5 mm");
  int nc = 0;
  for (int i = 0; i < met2.nv; i++) nc += met2.vlabel[i] == PAM_S3D_CONTACT;
  expect(nc > 0, "접촉 꼭짓점 표지");

  // 볼록 분해: 지우개(볼록) + L 자 물체(오목)
  pam_s3d_mesh* hulls;
  int nh;
  t0 = std::chrono::steady_clock::now();
  CK(pam_s3d_convex_decomp(&met, 48, 16, 64, 0.03f, &hulls, &nh));
  double hv = 0;
  int maxv = 0;
  for (int i = 0; i < nh; i++) hv += pam_s3d_volume(&hulls[i]), maxv = std::max(maxv, hulls[i].nv);
  printf("볼록 분해(지우개): %d 개, 껍질 부피 합 / 메쉬 %.3f, 최대 꼭짓점 %d, %.1f ms\n", nh, hv / pam_s3d_volume(&met), maxv,
         ms_since(t0));
  expect(nh >= 1 && nh <= 2 && maxv <= 64, "지우개는 껍질 1–2 개");
  pam_s3d_free_meshes(hulls, nh);
  // L 자: 두 상자 합집합을 닫기로 만든 뒤 분해
  M a = box(0.08f, 0.02f, 0.02f, 8), b = box(0.02f, 0.08f, 0.02f, 8);
  for (size_t i = 0; i < a.v.size(); i += 3) a.v[i] += 0.03f;
  for (size_t i = 1; i < b.v.size(); i += 3) b.v[i] += 0.03f;
  int off = (int)a.v.size() / 3;
  a.v.insert(a.v.end(), b.v.begin(), b.v.end());
  for (int x : b.f) a.f.push_back(x + off);
  pam_s3d_mesh lc = a.c(), lw{};
  {
    pam_s3d_mesh lw0{};
    CK(pam_s3d_watertight(&lc, 64, &lw0));
    CK(pam_s3d_simplify(&lw0, 2000, &lw));
    pam_s3d_free_mesh(&lw0);
  }
  t0 = std::chrono::steady_clock::now();
  CK(pam_s3d_convex_decomp(&lw, 48, 16, 64, 0.03f, &hulls, &nh));
  hv = 0;
  for (int i = 0; i < nh; i++) hv += pam_s3d_volume(&hulls[i]);
  printf("볼록 분해(L 자): %d 개, 껍질 부피 합 / 메쉬 %.3f, 닫힘 %d, %.1f ms\n", nh, hv / pam_s3d_volume(&lw), pam_s3d_is_watertight(&lw),
         ms_since(t0));
  expect(nh >= 2 && hv / pam_s3d_volume(&lw) < 1.15, "L 자는 껍질 2 개 이상, 부피 초과 < 15%");
  if (outdir) {
    char p[512];
    for (int i = 0; i < nh; i++) {
      snprintf(p, sizeof p, "%s/L_hull%d.obj", outdir, i);
      pam_s3d_write_obj(&hulls[i], p);
    }
  }
  pam_s3d_free_meshes(hulls, nh);
  printf(fails ? "실패 %d\n" : "모두 통과\n", fails);
  return fails ? 1 : 0;
}
