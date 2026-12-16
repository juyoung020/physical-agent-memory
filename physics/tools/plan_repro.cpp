// pp_plan ik_fail 원인 확인: 지우개 상자(72x27x12 mm)를 여러 자리 · 입력 규약으로 계획해 판정을 찍는다.
//   pp_plan_repro [xml]
#include <cstdio>
#include <string>
#include "pamphys/plan.h"
#include "default_model.h"
int main(int argc, char** argv) {
  std::string dxml = pp_default_xml();
  const char* xml = argc > 1 ? argv[1] : dxml.c_str();
  char err[512];
  pp_planner* p = pp_planner_create(xml, 3, err, sizeof err);
  if (!p) { fprintf(stderr, "%s\n", err); return 1; }
  double half[3] = {0.036, 0.0135, 0.006}, q[4] = {1, 0, 0, 0}, place[3] = {0.20, 0.14, 0.006};
  struct Case { const char* what; double z; double app[3]; int tcp; };
  Case cases[] = {
      {"접촉점 가운데, 접근 (0,0,-1)", 0.006, {0, 0, -1}, PP_TCP_CONTACT_CENTER},
      {"gripperframe, 접근 (0,0,-1)", 0.006, {0, 0, -1}, PP_TCP_GRIPPERFRAME},
      {"접촉점 가운데, 접근을 바깥 법선 (0,0,+1) 로", 0.006, {0, 0, 1}, PP_TCP_CONTACT_CENTER},
      {"접촉점 가운데, 책상 z 변환 빠짐 (z-0.015)", 0.006 - 0.015, {0, 0, -1}, PP_TCP_CONTACT_CENTER},
  };
  double xy[][2] = {{0.15, 0.0}, {0.22, 0.0}, {0.30, 0.0}, {0.20, 0.15}, {0.20, -0.15}, {0.35, 0.10}};
  for (auto& c : cases) {
    printf("== %s\n", c.what);
    for (auto& t : xy) {
      pp_scene_clear(p);
      double pos[3] = {t[0], t[1], 0.006};
      pp_scene_add_box(p, "eraser", half, pos, q);
      pp_candidate cand = {0, {t[0], t[1], c.z}, {c.app[0], c.app[1], c.app[2]}, {0, 1, 0}, 0.037, c.tcp};
      pp_plan_result r;
      pp_plan(p, &cand, 1, place, nullptr, &r);
      printf("  물체 (%.2f, %.2f): %s\n", t[0], t[1], r.reason);
    }
  }
  pp_planner_destroy(p);
}
