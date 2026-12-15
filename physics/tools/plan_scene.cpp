// PAM 기억 장면(tests/pam_desk/scene.txt)의 실제 후보로 계획: 물체마다 후보 3개의 판정 · 거리 · IK 오차 · 기울임.
//   pp_plan_scene [scene.txt] [xml]   — 기울임 끔 / 켬 두 번 돌려 통과 수를 비교한다.
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include "pamphys/plan.h"
#include "default_model.h"

struct Obj { std::string name; double pos[3], half[3], yaw; };
struct Target { std::string name; std::vector<pp_candidate> cand; };

int main(int argc, char** argv) {
  std::string path = argc > 1 ? argv[1] : "tests/pam_desk/scene.txt";
  std::string dxml = pp_default_xml();
  const char* xml = argc > 2 ? argv[2] : dxml.c_str();
  const double dz = 0.0;  // 좌표는 그대로, 책상 높이를 계획기에 준다 (pp_planner_set_desk_z)
  std::ifstream f(path);
  std::string line;
  std::vector<double> q;
  std::vector<Obj> objs;
  std::vector<Target> tg;
  while (std::getline(f, line)) {
    std::istringstream is(line);
    std::string k;
    is >> k;
    if (k == "q") { double v; while (is >> v) q.push_back(v); }
    else if (k == "obj") {
      Obj o;
      is >> o.name >> o.pos[0] >> o.pos[1] >> o.pos[2] >> o.half[0] >> o.half[1] >> o.half[2] >> o.yaw;
      o.pos[2] += dz;
      objs.push_back(o);
    } else if (k == "target") { Target t; is >> t.name; tg.push_back(t); }
    else if (k == "cand") {
      pp_candidate c{};
      double w[3];
      is >> c.pos[0] >> c.pos[1] >> c.pos[2] >> c.approach[0] >> c.approach[1] >> c.approach[2] >> w[0] >> w[1] >> w[2] >> c.width;
      c.pos[2] += dz;
      double n = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
      for (int i = 0; i < 3; i++) c.width_dir[i] = n > 0 ? w[i] / n : (i == 1);
      c.tcp = PP_TCP_CONTACT_CENTER;
      tg.back().cand.push_back(c);
    }
  }
  char err[512];
  pp_planner* p = pp_planner_create(xml, 3, err, sizeof err);
  if (!p) { fprintf(stderr, "%s\n", err); return 1; }
  pp_planner_set_desk_z(p, -0.015);
  const char* st[] = {"통과", "IK 실패", "충돌", "추종", "입력", "닿지 않음"};
  for (int pass = 0; pass < 2; pass++) {
    double tilts[4] = {15, 30, 45, 60};
    pp_planner_set_tilts(p, tilts, pass ? 4 : 0);
    printf("\n### 기울임 %s\n\n| 물체 | 거리 | 후보 0 | 후보 1 | 후보 2 |\n|---|---|---|---|---|\n", pass ? "켬 (15/30/45/60 도)" : "끔 (위에서 수직만)");
    int npass = 0, nobj = 0;
    for (auto& t : tg) {
      pp_scene_clear(p);
      int ti = -1;
      for (auto& o : objs) {
        double qq[4] = {std::cos(o.yaw / 2), 0, 0, std::sin(o.yaw / 2)};
        int id = pp_scene_add_box(p, o.name.c_str(), o.half, o.pos, qq);
        if (o.name == t.name) ti = id;
      }
      if (ti < 0) continue;
      for (auto& c : t.cand) c.object = ti;
      double place[3] = {objs[ti].pos[0], objs[ti].pos[1], objs[ti].pos[2]};
      std::vector<pp_plan_result> out(t.cand.size());
      int best = pp_plan(p, t.cand.data(), (int)t.cand.size(), place, q.empty() ? nullptr : q.data(), out.data());
      nobj++;
      npass += best >= 0;
      printf("| %s | %.0f mm |", t.name.c_str(), std::hypot(t.cand[0].pos[0], t.cand[0].pos[1]) * 1e3);
      for (auto& r : out) {
        if (r.status == PP_OK) printf(" 통과%s |", r.tilt_deg ? (" (기울임 " + std::to_string((int)r.tilt_deg) + "°)").c_str() : "");
        else if (r.status == PP_IK_FAIL || r.status == PP_UNREACHABLE)
          printf(" %s: 경유점 %d, 위치 %.1f mm, 방향 %.1f° |", st[r.status], r.detail, r.ik_pos_err * 1e3, r.ik_ori_err * 57.3);
        else printf(" %s |", r.reason);
      }
      printf("\n");
    }
    printf("\n물체 %d 개 중 통과 %d 개\n", nobj, npass);
  }
  pp_planner_destroy(p);
}
