// 밀기 · 점 지도 확인: 지우개를 앞으로 밀기 (빈 길 / 물체가 막은 길 / 점 지도만 있는 장애물), 점 지도로 막힌 놓을 자리,
// 시작 자세에서 이미 겹친 점 지도 칸.
//   pp_push_test [xml]
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>
#include "pamphys/plan.h"
#include "default_model.h"
using clk = std::chrono::steady_clock;
int main(int argc, char** argv) {
  std::string dxml = pp_default_xml();
  const char* xml = argc > 1 ? argv[1] : dxml.c_str();
  char err[512];
  pp_planner* p = pp_planner_create(xml, 3, err, sizeof err);
  if (!p) { fprintf(stderr, "%s\n", err); return 1; }
  double q[4] = {1, 0, 0, 0}, half[3] = {0.036, 0.0135, 0.006}, pos[3] = {0.20, 0.0, 0.006};
  // 점 지도: 지우개 자체 + (0.29, 0.0) 에 지름 3 cm 높이 4 cm 원기둥 (기억 물체엔 없는 장애물)
  std::vector<float> pts;
  for (double x = -0.036; x <= 0.036; x += 0.003)
    for (double y = -0.0135; y <= 0.0135; y += 0.003) { pts.push_back(0.20 + x); pts.push_back(y); pts.push_back(0.012); }
  for (double a = 0; a < 6.28; a += 0.2)
    for (double r = 0; r <= 0.015; r += 0.003) { pts.push_back(0.32 + r * cos(a)); pts.push_back(r * sin(a)); pts.push_back(0.04); }
  for (double a = 0; a < 6.28; a += 0.2)
    for (double r = 0; r <= 0.015; r += 0.003) { pts.push_back(0.20 + r * cos(a)); pts.push_back(-0.12 + r * sin(a)); pts.push_back(0.04); }
  auto run = [&](const char* what, double gx, bool map) {
    pp_scene_clear(p);
    int o = pp_scene_add_box(p, "eraser", half, pos, q);
    if (map) pp_scene_set_points(p, pts.data(), (int)pts.size() / 3, 0.005);
    else pp_scene_set_heightmap(p, nullptr, 0, 0, 0, 0, 0);
    double s[3] = {0.20 - 0.036 - 0.012, 0.0, 0.008}, g[3] = {gx, 0.0, 0.008};
    pp_push_result r;
    auto t = clk::now();
    pp_push(p, o, s, g, nullptr, &r);
    double us = std::chrono::duration<double, std::micro>(clk::now() - t).count();
    printf("밀기 %-32s %s, 경로 %d 점, 물체 끝 (%.3f, %.3f), %.0f µs\n", what, r.reason, r.npath, r.object_end[0], r.object_end[1], us);
  };
  run("5 cm, 점 지도 없음", 0.202, false);
  run("5 cm, 점 지도 (원기둥 0.32)", 0.202, true);
  run("10 cm, 점 지도 (원기둥 0.32 에 닿음)", 0.282, true);
  // 먼 밀기 (수직이면 IK 실패 → 자동 기울임)
  for (double x : {0.32, 0.371}) {
    pp_scene_clear(p);
    double ps[3] = {x, 0.03, 0.006};
    int o2 = pp_scene_add_box(p, "far", half, ps, q);
    pp_scene_set_heightmap(p, nullptr, 0, 0, 0, 0, 0);
    double s[3] = {x - 0.048, 0.03, 0.008}, g[3] = {x - 0.048, 0.06, 0.008};
    pp_push_result r;
    auto t = clk::now();
    pp_push(p, o2, s, g, nullptr, &r);
    printf("밀기 (%.3f, 0.03) 옆으로 3 cm: %s, 기울임 %.0f 도, %.0f µs\n", x, r.reason, r.tilt_deg,
           std::chrono::duration<double, std::micro>(clk::now() - t).count());
  }
  // 잡음 점 (책상 위 0~5 mm, 칸마다 1~2 개) 이 섞인 점 지도
  {
    std::vector<float> noisy = pts;
    unsigned sd = 7;
    for (int i = 0; i < 200000; i++) {
      sd = sd * 1664525u + 1013904223u; float x = 0.1f + 0.3f * (sd >> 8) / 16777216.0f;
      sd = sd * 1664525u + 1013904223u; float y = -0.2f + 0.4f * (sd >> 8) / 16777216.0f;
      sd = sd * 1664525u + 1013904223u; float zz = 0.005f * (sd >> 8) / 16777216.0f;
      if (i % 5000 == 0) zz = 0.03f;  // 드문 튀는 점
      noisy.push_back(x); noisy.push_back(y); noisy.push_back(zz);
    }
    pp_scene_clear(p);
    int o3 = pp_scene_add_box(p, "eraser", half, pos, q);
    pp_candidate c3 = {o3, {0.20, 0.0, 0.006}, {0, 0, -1}, {0, 1, 0}, 0.037, PP_TCP_CONTACT_CENTER};
    double pf[3] = {0.20, 0.12, 0.006};
    pp_plan_result r;
    pp_scene_set_points(p, noisy.data(), (int)noisy.size() / 3, 0.005);
    pp_plan(p, &c3, 1, pf, nullptr, &r);
    printf("잡음 점 지도, 기본 (2 mm, 1 점): %s\n", r.reason);
    pp_scene_set_points_ex(p, noisy.data(), (int)noisy.size() / 3, 0.005, 0.008, 3);
    pp_plan(p, &c3, 1, pf, nullptr, &r);
    printf("잡음 점 지도, 8 mm · 3 점: %s\n", r.reason);
  }
  // 놓을 자리가 점 지도 원기둥 위
  pp_scene_clear(p);
  int o = pp_scene_add_box(p, "eraser", half, pos, q);
  pp_scene_set_points(p, pts.data(), (int)pts.size() / 3, 0.005);
  pp_candidate c = {o, {0.20, 0.0, 0.006}, {0, 0, -1}, {0, 1, 0}, 0.037, PP_TCP_CONTACT_CENTER};
  double place_free[3] = {0.20, 0.12, 0.006}, place_blk[3] = {0.20, -0.12, 0.006};
  pp_plan_result r;
  for (int i = 0; i < 20; i++) pp_plan(p, &c, 1, place_free, nullptr, &r);
  auto t = clk::now();
  pp_plan(p, &c, 1, place_free, nullptr, &r);
  printf("집기 · 빈 자리에 놓기: %s (%.0f µs)\n", r.reason, std::chrono::duration<double, std::micro>(clk::now() - t).count());
  t = clk::now();
  pp_plan(p, &c, 1, place_blk, nullptr, &r);
  printf("집기 · 점 지도 원기둥 위에 놓기: %s (%.0f µs)\n", r.reason, std::chrono::duration<double, std::micro>(clk::now() - t).count());
  // 쉬는 자세의 집게 · 받침이 점 지도에 찍힌 채로 쉬는 자세에서 시작 (시작 자세에서 겹친 칸은 빠져나올 때까지 무시)
  {
    pp_planner_set_desk_z(p, -0.015);
    pp_scene_clear(p);
    double rest[6] = {-0.0092, -1.790, 1.6736, 1.1397, 0.0015, -0.1638}, bp[3] = {0.24, -0.06, -0.009};
    int ob = pp_scene_add_box(p, "eraser", half, bp, q);
    std::vector<float> blob;
    for (double x = 0.12; x < 0.20; x += 0.004)
      for (double y = -0.04; y < 0.04; y += 0.004)
        for (double z = -0.01; z < 0.03; z += 0.005) { blob.push_back(x); blob.push_back(y); blob.push_back(z); }
    pp_scene_set_points(p, blob.data(), (int)blob.size() / 3, 0.005);
    pp_candidate cr = {ob, {0.24, -0.06, -0.009}, {0, 0, -1}, {0, 1, 0}, 0.03, PP_TCP_CONTACT_CENTER};
    pp_plan(p, &cr, 1, bp, rest, &r);
    printf("쉬는 집게가 찍힌 점 지도, 쉬는 자세에서 시작: %s\n", r.reason);
  }
  pp_planner_destroy(p);
}
