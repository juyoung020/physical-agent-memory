// 세계 C ABI 가 곤란할 때 어떻게 하나: 작업 메모리 부족, 깨진 상태, 스레드마다 다른 관절 마찰. 이 ABI 가 mj_step 에 아무것도 보태지 않나.
// 그리고 경로 검사(sweep.h)의 거리가 MuJoCo 의 mj_geomDistance 와 같나.
//   pp_world_guard        (모델 파일이 필요 없다)
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include "pamphys/sim.h"
#include "pamphys/sweep.h"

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

// 관절 하나인 손(상자 패드 둘과 볼록 메쉬) 옆의 무작위 볼록 덩어리: 경로 검사가 낸 간격 = 한 모델에 담아 mj_geomDistance 로 잰 것
static void distances() {
  std::mt19937 rng(1);
  auto u = [&](double a, double b) { return a + (b - a) * (rng() / 4294967296.0); };
  auto cloud = [&](double r) {
    std::vector<float> v;
    for (int i = 0; i < 72; i++) v.push_back((float)u(-r, r));
    return v;
  };
  auto text = [](const std::vector<float>& v) {
    std::string s;
    for (float x : v) { char b[32]; snprintf(b, sizeof b, "%.9g ", x); s += b; }
    return s;
  };
  const char *file = "pp_guard_hand.xml", *hand[] = {"fixed_jaw_pad", "moving_jaw_pad", "palm"};
  double worst = 0;
  int apart = 0, near = 0, wrong = 0;
  for (int k = 0; k < 300; k++) {
    const auto palm = cloud(0.05), thing = cloud(0.04);
    double pos[3] = {u(-0.15, 0.15), u(-0.15, 0.15), u(-0.1, 0.1)}, quat[4] = {u(-1, 1), u(-1, 1), u(-1, 1), u(-1, 1)}, q[2];
    q[0] = q[1] = u(-1, 1);
    mju_normalize4(quat);
    char at[200];
    snprintf(at, sizeof at, "pos=\"%.17g %.17g %.17g\" quat=\"%.17g %.17g %.17g %.17g\"", pos[0], pos[1], pos[2], quat[0], quat[1], quat[2], quat[3]);
    const std::string xml =
        "<mujoco><asset><mesh name=\"h\" vertex=\"" + text(palm) + "\"/><mesh name=\"t\" vertex=\"" + text(thing) +
        "\"/></asset><worldbody><body><joint axis=\"0 0 1\"/><inertial pos=\"0 0 0\" mass=\"1\" diaginertia=\"1 1 1\"/><site name=\"gripperframe\"/>"
        "<geom name=\"fixed_jaw_pad\" type=\"box\" size=\".01 .02 .03\" pos=\".08 0 0\"/><geom name=\"moving_jaw_pad\" type=\"box\" size=\".01 .02 .03\" pos=\".12 0 0\"/>"
        "<geom name=\"palm\" type=\"mesh\" mesh=\"h\"/></body><geom name=\"thing\" type=\"mesh\" mesh=\"t\" " + at + "/></worldbody></mujoco>";
    FILE* f = fopen(file, "w");
    if (f) { fputs(xml.c_str(), f); fclose(f); }
    char e[500] = "";
    pp_planner* p = pp_planner_create(file, 1, e, sizeof e);  // 손만 본다: 월드에 붙은 thing 은 팔이 아니다
    mjModel* m = mj_loadXML(file, nullptr, e, sizeof e);
    remove(file);
    if (!p || !m) { fprintf(stderr, "%s\n", e); check("손 모델 열기", false); return; }
    const int n = (int)thing.size() / 3;
    pp_planner_set_desk_z(p, -10);
    pp_scene_add_convex(p, thing.data(), &n, 1, pos, quat);
    // 같은 자세 둘로 된 길은 그 자세의 간격을 낸다. 5 mm 안에서 시작한 물체는 빼고 그 수를 센다
    const pp_path path{2, q, nullptr, nullptr, nullptr, 0};
    pp_sweep_result r;
    pp_sweep(p, &path, 1, &r);
    mjData* d = mj_makeData(m);
    d->qpos[0] = q[0];
    mj_kinematics(m, d);
    double want = 1;
    for (const char* g : hand) want = std::min(want, (double)mj_geomDistance(m, d, mj_name2id(m, mjOBJ_GEOM, g), mj_name2id(m, mjOBJ_GEOM, "thing"), 1, nullptr));
    if (r.start_overlap != (want <= 0.005)) wrong++;
    else if (r.start_overlap) near++;
    else { apart++; worst = std::max(worst, std::fabs(want - r.min_clearance)); }
    mj_deleteData(d);
    mj_deleteModel(m);
    pp_planner_destroy(p);
  }
  printf("  떨어진 %d · 가까운 %d 자세, 가장 큰 차이 %.1e mm\n", apart, near, worst * 1e3);
  check("경로 검사의 거리 = mj_geomDistance", wrong == 0 && worst < 1e-7 && apart > 50 && near > 50);
}

int main() {
  remove("MUJOCO_LOG.TXT");
  distances();
  {
    // 같은 장면을 mj_step 으로 곧바로 돌린 것과 상태 · 접촉이 비트까지 같다
    const std::string xml = scene(9, "10M");
    pp_world* w = open(xml);
    mjVFS vfs;
    mj_defaultVFS(&vfs);
    mj_addBufferVFS(&vfs, "scene.xml", xml.data(), (int)xml.size());
    mjModel* m = mj_loadXML("scene.xml", &vfs, nullptr, 0);
    mj_deleteVFS(&vfs);
    mjData* d = mj_makeData(m);
    bool same = true;
    for (int i = 0; i < 500; i++) {
      const double ctrl = std::sin(0.01 * i);
      d->ctrl[0] = ctrl;
      mj_step(m, d);
      same = same && pp_world_step(w, &ctrl, 1) == 0 && pp_world_ncon(w) == d->ncon;
      std::vector<double> x(d->qpos, d->qpos + m->nq);
      x.insert(x.end(), d->qvel, d->qvel + m->nv);
      same = same && state(w) == x;
      for (int c = 0; same && c < d->ncon; c++) {
        int g[2];
        double dist, pos[3], nrm[3];
        pp_world_contact(w, c, g, &dist, pos, nrm);
        same = g[0] == d->contact[c].geom[0] && g[1] == d->contact[c].geom[1] && dist == d->contact[c].dist && !memcmp(pos, d->contact[c].pos, 24);
      }
    }
    check("세계 = mj_step 을 곧바로 부른 것", same && d->ncon > 0);
    pp_world_destroy(w);
    mj_deleteData(d);
    mj_deleteModel(m);
  }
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
