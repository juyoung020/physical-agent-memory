// 계획 벤치 (C ABI pamphys/plan.h 사용): 대상(지우개 상자 72x27x12 mm) + 물체 N 개, 잡기 후보 3개.
//   pp_plan_bench [nobj...] [r=반복] [xml=로봇 모델]
// 각 단계(IK · 스윕 · 롤아웃)는 후보 3개 중 가장 느린 것의 p50, 합계는 pp_plan 한 번의 벽시계 p50/p99.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>
#include "pamphys/plan.h"

using clk = std::chrono::steady_clock;

static double pct(std::vector<double> v, double p) {
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, (size_t)(p * v.size()))];
}

// 대상 + 물체 N-1 개를 책상 위에 놓는다 (대상 · 놓을 자리에서 7 cm 넘게)
static void scene(pp_planner* p, int nobj, unsigned seed) {
  pp_scene_clear(p);
  double half[3] = {0.036, 0.0135, 0.006}, pos[3] = {0.22, 0.0, 0.006}, q[4] = {1, 0, 0, 0};
  pp_scene_add_box(p, "target", half, pos, q);
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> U(0, 1);
  for (int i = 1; i < nobj; i++) {
    double x, y;
    for (;;) {
      double r = 0.12 + 0.23 * U(rng), a = -1.3 + 2.6 * U(rng);
      x = r * std::cos(a);
      y = r * std::sin(a);
      if (std::hypot(x - 0.22, y) > 0.07 && std::hypot(x - 0.20, y - 0.14) > 0.07 && x > 0.06) break;
    }
    std::string nm = "obj" + std::to_string(i);
    if (i % 2) {
      double h[3] = {0.01 + 0.012 * U(rng), 0.01 + 0.012 * U(rng), 0.01 + 0.02 * U(rng)};
      double ps[3] = {x, y, h[2]};
      pp_scene_add_box(p, nm.c_str(), h, ps, q);
    } else {
      // 볼록 조각 2 개 (원기둥 모양 몸통 + 손잡이 상자) — 볼록 분해 입력 예
      std::vector<float> v;
      double hh = 0.02 + 0.04 * U(rng);
      for (int k = 0; k < 24; k++) {
        double a = 2 * M_PI * k / 12, r = 0.01 + 0.008 * U(rng);
        v.push_back(r * std::cos(a)); v.push_back(r * std::sin(a)); v.push_back(k < 12 ? 0 : hh);
      }
      for (int k = 0; k < 8; k++) {
        v.push_back(0.018 + (k & 1 ? 0.01 : 0)); v.push_back(k & 2 ? 0.003 : -0.003); v.push_back(k & 4 ? hh * 0.8 : hh * 0.3);
      }
      int pn[2] = {24, 8};
      double ps[3] = {x, y, 0};
      pp_scene_add_convex(p, nm.c_str(), v.data(), pn, 2, ps, q);
    }
  }
}

int main(int argc, char** argv) {
  std::vector<int> nobjs;
  int reps = 300;
  std::string xml = "/home/juyoung/skillarm/models/so101/real_desk.xml";
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a.rfind("r=", 0) == 0) reps = atoi(argv[i] + 2);
    else if (a.rfind("xml=", 0) == 0) xml = a.substr(4);
    else nobjs.push_back(atoi(argv[i]));
  }
  if (nobjs.empty()) nobjs = {1, 10, 30};
  char err[512];
  pp_planner* p = pp_planner_create(xml.c_str(), 3, err, sizeof err);
  if (!p) { fprintf(stderr, "%s\n", err); return 1; }
  pp_candidate cand[3] = {
      {0, {0.22, 0.0, 0.006}, {0, 0, -1}, {0, 1, 0}, 0.037, PP_TCP_CONTACT_CENTER},
      {0, {0.22, 0.0, 0.006}, {0, 0, -1}, {1, 0, 0}, 0.082, PP_TCP_CONTACT_CENTER},
      {0, {0.22, 0.0, 0.006}, {0.5, 0, -0.866}, {0, 1, 0}, 0.037, PP_TCP_CONTACT_CENTER},
  };
  double place[3] = {0.20, 0.14, 0.006};
  printf("후보 3 개 병렬 (상주 스레드 3), 반복 %d\n\n", reps);
  printf("| 물체 | ① IK | ② 스윕 | ③ 롤아웃 | 합계 p50 | 합계 p99 | 판정 (후보 0 / 1 / 2) | 고른 후보 |\n|---|---|---|---|---|---|---|---|\n");
  for (int nobj : nobjs) {
    scene(p, nobj, 7);
    std::vector<double> tot, t0, t1, t2;
    pp_plan_result res[3];
    int best = -1;
    for (int rep = 0; rep < reps + 10; rep++) {
      auto a = clk::now();
      best = pp_plan(p, cand, 3, place, nullptr, res);
      double us = std::chrono::duration<double, std::micro>(clk::now() - a).count();
      if (rep < 10) continue;
      tot.push_back(us);
      double m0 = 0, m1 = 0, m2 = 0;
      for (auto& r : res) { m0 = std::max(m0, r.time_us[0]); m1 = std::max(m1, r.time_us[1]); m2 = std::max(m2, r.time_us[2]); }
      t0.push_back(m0); t1.push_back(m1); t2.push_back(m2);
    }
    std::string v;
    for (int k = 0; k < 3; k++) v += (k ? " / " : "") + std::string(res[k].reason);
    printf("| %d | %.0f µs | %.0f µs | %.0f µs | %.0f µs | %.0f µs | %s | %d |\n", nobj, pct(t0, 0.5), pct(t1, 0.5),
           pct(t2, 0.5), pct(tot, 0.5), pct(tot, 0.99), v.c_str(), best);
  }
  pp_planner_destroy(p);
}
