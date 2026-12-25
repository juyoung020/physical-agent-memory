// 세계 C ABI 가 곤란할 때 어떻게 하나: 작업 메모리 부족, 깨진 상태, 스레드마다 다른 관절 마찰.
//   pp_world_guard        (모델 파일이 필요 없다)
#include <mujoco/mujoco.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#include "pamphys/sim.h"

// 관절 하나 + 서로 겹친 상자 n 개. memory = 작업 메모리 크기
static std::string scene(int n, const char* memory) {
  std::string s = std::string("<mujoco><size memory=\"") + memory +
                  "\"/><option timestep=\"0.002\" integrator=\"implicitfast\" cone=\"elliptic\"/><worldbody>"
                  "<geom type=\"plane\" size=\"0 0 1\"/><body pos=\"1 0 1\"><joint name=\"j\" axis=\"0 1 0\" frictionloss=\"0.1\"/>"
                  "<geom type=\"capsule\" size=\".02\" fromto=\"0 0 0 .3 0 0\" contype=\"0\" conaffinity=\"0\"/></body>";
  for (int i = 0; i < n; i++) {
    char b[200];
    snprintf(b, sizeof b, "<body pos=\"%.3f %.3f %.3f\"><freejoint/><geom type=\"box\" size=\".05 .05 .05\" condim=\"6\"/></body>",
             0.02 * (i % 3), 0.02 * (i / 3 % 3), 0.05 + 0.03 * (i / 9));
    s += b;
  }
  return s + "</worldbody><actuator><position joint=\"j\" kp=\"5\"/></actuator></mujoco>";
}

static pp_world* open(const std::string& xml) {
  char e[500] = "";
  pp_world* w = pp_world_load_string(xml.c_str(), nullptr, e, sizeof e);
  if (!w) { fprintf(stderr, "%s\n", e); std::exit(1); }
  return w;
}
static std::vector<double> state(const pp_world* w) {
  std::vector<double> x(pp_world_size(w, 0) + pp_world_size(w, 1));
  pp_world_qpos(w, x.data());
  pp_world_qvel(w, x.data() + pp_world_size(w, 0));
  return x;
}
static int g_bad = 0;
static void check(const char* what, bool ok) {
  printf("%s: %s\n", ok ? "맞음" : "틀림", what);
  g_bad += !ok;
}

int main() {
  remove("MUJOCO_LOG.TXT");
  {
    // 작업 메모리가 모자라면 늘려서 같은 걸음을 다시 한다: 처음부터 넉넉한 세계와 비트까지 같고 경고가 없다
    pp_world *a = open(scene(27, "300K")), *b = open(scene(27, "200M"));
    bool same = true;
    int warn = 0;
    for (int i = 0; i < 300; i++) {
      warn += pp_world_step(a, nullptr, 1) + pp_world_step(b, nullptr, 1);
      same = same && state(a) == state(b);
    }
    check("작업 메모리가 모자란 세계 = 넉넉한 세계", same && warn == 0);
    pp_world_destroy(a);
    pp_world_destroy(b);
  }
  {
    pp_world* w = open(scene(3, "10M"));
    std::vector<double> q(pp_world_size(w, 0));
    bool told = true;
    for (int i = 0; i < 2; i++) {
      pp_world_qpos(w, q.data());
      q[8] = NAN;
      pp_world_set_state(w, q.data(), nullptr, nullptr);
      told = told && pp_world_step(w, nullptr, 1) > 0;
      told = told && pp_world_step(w, nullptr, 1) == 0;
    }
    check("깨진 상태는 깨질 때마다 알린다", told);
    pp_world_destroy(w);
  }
  {
    pp_world* src = open(scene(9, "10M"));
    const double ctrl = 1;
    auto go = [&](int k, std::vector<double>& out) {
      pp_world* w = pp_world_copy(src, nullptr, 0);
      pp_world_set_dof_frictionloss(w, 0, 0.1 + 0.05 * k);
      pp_world_step(w, &ctrl, 300);
      out = state(w);
      pp_world_destroy(w);
    };
    std::vector<double> one[8], all[8];
    std::vector<std::thread> th;
    for (int k = 0; k < 8; k++) go(k, one[k]);
    for (int k = 0; k < 8; k++) th.emplace_back(go, k, std::ref(all[k]));
    for (auto& t : th) t.join();
    bool same = true;
    for (int k = 0; k < 8; k++) same = same && one[k] == all[k] && (k == 0 || one[k][0] != one[0][0]);
    check("관절 마찰이 다른 여덟 세계를 함께 돌려도 하나씩 돌린 것과 같다", same);
    pp_world_destroy(src);
  }
  FILE* f = fopen("MUJOCO_LOG.TXT", "r");
  check("걸음의 경고를 파일에 쓰지 않는다", !f);
  if (f) fclose(f);
  return g_bad != 0;
}
