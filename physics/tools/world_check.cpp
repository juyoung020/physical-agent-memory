// 세계 C ABI 검사: 팔 + 책상(z = -0.015) + 머그(손잡이 달린 컵의 볼록 메시, freejoint) 장면을 문자열 MJCF 로 열고,
// 계획기(pp_plan)의 경유점으로 집게를 내려 머그를 쥐고 들어 올린다. 같은 장면을 MuJoCo C(mj_step)로도 돌려
// 매 구간 qpos · qvel · 몸체 자세 · 접촉을 비트 단위로 비교하고, 머그가 들렸는지 본다.
//   pp_world_check <so101 모델 폴더> [출력 폴더]
// 출력 폴더를 주면 같은 장면(mug.xml)과 pp_check 시나리오(mug.txt)를 써서 모든 배열 비교(CPU · GPU)를 할 수 있게 한다:
//   pp_check <출력>/mug.xml <출력>/mug.txt
#include <mujoco/mujoco.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "pamphys/plan.h"
#include "pamphys/sim.h"

static const double kDeskZ = -0.015;
static const double kMugX = 0.20, kMugY = 0.0;
static const double kMugR = 0.026, kMugH = 0.085;

// 머그: 원통(16 각) + 손잡이(+x 쪽 고리)의 점. MuJoCo 가 볼록 껍질로 만든다. 바닥 중심이 원점
static std::string mug_vertices() {
  std::string s;
  char b[96];
  for (int k = 0; k < 16; k++) {
    double a = 2 * M_PI * k / 16, x = kMugR * cos(a), y = kMugR * sin(a);
    snprintf(b, sizeof b, "%.6f %.6f 0 %.6f %.6f %.6f ", x, y, x, y, kMugH);
    s += b;
  }
  const double hx[] = {kMugR + 0.018, kMugR + 0.018}, hz[] = {0.022, 0.065};
  for (int i = 0; i < 2; i++)
    for (double y : {-0.006, 0.006}) {
      snprintf(b, sizeof b, "%.6f %.6f %.6f ", hx[i], y, hz[i]);
      s += b;
    }
  return s;
}

static std::string scene_xml(const std::string& include) {
  char pos[64];
  snprintf(pos, sizeof pos, "%.4f %.4f %.4f", kMugX, kMugY, kDeskZ + 0.0005);
  return std::string("<mujoco model=\"pp_world_mug\">\n  <include file=\"") + include +
         "\"/>\n"
         "  <option timestep=\"0.002\" integrator=\"implicitfast\" cone=\"elliptic\" impratio=\"10\"/>\n"
         "  <asset><mesh name=\"mug\" vertex=\"" + mug_vertices() + "\"/></asset>\n"
         "  <worldbody>\n"
         "    <geom name=\"desk\" type=\"plane\" pos=\"0 0 -0.015\" size=\"0 0 0.05\" contype=\"1\" conaffinity=\"1\" "
         "friction=\"1 0.005 0.0001\"/>\n"
         "    <body name=\"mug\" pos=\"" + pos + "\">\n"
         "      <freejoint name=\"mug\"/>\n"
         "      <geom name=\"mug\" type=\"mesh\" mesh=\"mug\" mass=\"0.12\" contype=\"1\" conaffinity=\"1\" condim=\"4\" "
         "friction=\"1.0 0.01 0.0001\"/>\n"
         "    </body>\n"
         "  </worldbody>\n</mujoco>\n";
}

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "pp_world_check <so101 모델 폴더> [출력 폴더]\n"); return 2; }
  std::string dir = argv[1];
  char err[1000] = "";
  if (pp_sim_abi_version() != PP_SIM_ABI_VERSION) { fprintf(stderr, "ABI 버전 다름\n"); return 1; }
  std::string xml = scene_xml("so101_task_robot.xml");
  pp_world* w = pp_world_load_string(xml.c_str(), dir.c_str(), err, sizeof err);
  if (!w) { fprintf(stderr, "pp_world_load_string: %s\n", err); return 1; }
  // 같은 장면을 MuJoCo C 로
  mjVFS vfs;
  mj_defaultVFS(&vfs);
  std::string vname = dir + "/pp_world_scene.xml";
  mj_addBufferVFS(&vfs, vname.c_str(), xml.data(), (int)xml.size());
  mjModel* m = mj_loadXML(vname.c_str(), &vfs, err, sizeof err);
  mj_deleteVFS(&vfs);
  if (!m) { fprintf(stderr, "mj_loadXML: %s\n", err); return 1; }
  mjData* d = mj_makeData(m);
  int nq = pp_world_size(w, 0), nv = pp_world_size(w, 1), nu = pp_world_size(w, 2), nb = pp_world_size(w, 3);
  int mug = pp_world_id(w, 0, "mug");
  printf("장면: nq %d nv %d nu %d nbody %d, 머그 몸체 %d\n", nq, nv, nu, nb, mug);

  std::vector<double> q(nq), v(nv), c(nu, 0.0), xp(3 * nb), xq(4 * nb);
  long nstep = 0, nbad = 0;
  int warn = 0;
  FILE* sc = nullptr;
  if (argc > 2) {
    std::string out = argv[2];
    std::string inc = dir + "/so101_task_robot.xml";
    std::string fx = scene_xml(inc);
    // 메시 폴더를 절대 경로로 (include 한 로봇의 meshdir 는 장면 파일 폴더 기준이므로)
    std::string comp = "  <compiler meshdir=\"" + dir + "/assets\"/>\n";
    fx.insert(fx.find("  <option"), comp);
    FILE* f = fopen((out + "/mug.xml").c_str(), "w");
    if (f) { fputs(fx.c_str(), f); fclose(f); }
    sc = fopen((out + "/mug.txt").c_str(), "w");
    if (sc) fprintf(sc, "# 집게가 머그를 쥐고 들어 올린다 (pp_world_check 가 만듦)\nforward\ndump\n");
  }
  // 구간 하나: ctrl 을 넣고 n 단계, 두 쪽 비교
  auto run = [&](int n) {
    for (int i = 0; i < nu; i++) d->ctrl[i] = c[i];
    for (int k = 0; k < n; k++) mj_step(m, d);
    warn += pp_world_step(w, c.data(), n);
    nstep += n;
    if (sc) {
      for (int i = 0; i < nu; i++) fprintf(sc, "ctrl %d %.17g\n", i, c[i]);
      fprintf(sc, "step %d\n", n);
    }
    pp_world_qpos(w, q.data());
    pp_world_qvel(w, v.data());
    bool same = !memcmp(q.data(), d->qpos, 8 * nq) && !memcmp(v.data(), d->qvel, 8 * nv);
    for (int b = 0; b < nb; b++) {
      double p[3], qu[4];
      pp_world_body_pose(w, b, p, qu);
      same = same && !memcmp(p, d->xpos + 3 * b, 24) && !memcmp(qu, d->xquat + 4 * b, 32);
    }
    same = same && pp_world_ncon(w) == d->ncon;
    for (int i = 0; same && i < d->ncon; i++) {
      int g[2];
      double dist, pos[3], nrm[3];
      pp_world_contact(w, i, g, &dist, pos, nrm);
      same = g[0] == d->contact[i].geom[0] && g[1] == d->contact[i].geom[1] && !memcmp(&dist, &d->contact[i].dist, 8) &&
             !memcmp(pos, d->contact[i].pos, 24) && !memcmp(nrm, d->contact[i].frame, 24);
    }
    if (!same) nbad++;
  };
  auto mug_z = [&]() { double p[3]; pp_world_body_pose(w, mug, p, nullptr); return p[2]; };

  // 머그가 책상에 자리 잡게
  for (int k = 0; k < 25; k++) run(10);
  double z0 = mug_z();
  double mp[3], mq[4];
  pp_world_body_pose(w, mug, mp, mq);
  printf("자리 잡은 머그: %.4f %.4f %.4f (접촉 %d)\n", mp[0], mp[1], mp[2], pp_world_ncon(w));

  // 계획: 머그 껍질 점을 몸체 기준으로 넘기고 위에서 집는다 (턱 축 = y, 손잡이는 +x)
  pp_planner* pl = pp_planner_create((dir + "/real_desk.xml").c_str(), 1, err, sizeof err);
  if (!pl) { fprintf(stderr, "planner: %s\n", err); return 1; }
  pp_planner_set_desk_z(pl, kDeskZ);
  {
    int gid = mj_name2id(m, mjOBJ_GEOM, "mug"), mid = m->geom_dataid[gid];
    int nvert = m->mesh_vertnum[mid];
    const float* mv = m->mesh_vert + 3 * m->mesh_vertadr[mid];
    std::vector<float> pts(3 * nvert);
    const double *gp = d->geom_xpos + 3 * gid, *gm = d->geom_xmat + 9 * gid;
    for (int i = 0; i < nvert; i++)
      for (int r = 0; r < 3; r++)
        pts[3 * i + r] = (float)(gp[r] - mp[r] + gm[3 * r] * mv[3 * i] + gm[3 * r + 1] * mv[3 * i + 1] + gm[3 * r + 2] * mv[3 * i + 2]);
    double q0[4] = {1, 0, 0, 0};
    pp_scene_add_convex(pl, "mug", pts.data(), &nvert, 1, mp, q0);
  }
  pp_candidate cand{};
  cand.object = 0;
  cand.pos[0] = mp[0]; cand.pos[1] = mp[1]; cand.pos[2] = kDeskZ + 0.045;
  cand.approach[2] = -1;
  cand.width_dir[1] = 1;
  cand.width = 2 * kMugR + 0.015;
  std::vector<double> qs(6);
  pp_world_qpos(w, q.data());
  for (int i = 0; i < 6; i++) qs[i] = q[i];
  pp_plan_result res;
  // 놓을 자리: 닿는 곳을 차례로 (들기까지만 쓰지만 계획기는 옮기기 · 놓기도 풀어야 통과시킨다)
  int best = -1;
  const double off[][2] = {{0, 0.06}, {0, -0.06}, {0.04, 0}, {-0.04, 0}};
  for (int k = 0; k < 4 && best != 0; k++) {
    double place[3] = {mp[0] + off[k][0], mp[1] + off[k][1], mp[2]};
    best = pp_plan(pl, &cand, 1, place, qs.data(), &res);
    printf("  놓기 %.3f %.3f: status %d %s\n", place[0], place[1], res.status, res.reason);
  }
  printf("계획: %s (status %d, %s), 기울임 %.0f 도\n", best == 0 ? "통과" : "실패", res.status, res.reason, res.tilt_deg);
  if (best != 0) return 1;

  // 경유점 0(시작) → 1(위) → 2(내리기) → 3(닫기) → 4(들기), 경유점 사이는 ctrl 을 선형 보간 (10 단계마다)
  const int seg_steps[] = {0, 400, 400, 250, 400};
  for (int s = 1; s <= 4; s++) {
    int n = seg_steps[s];
    for (int k = 10; k <= n; k += 10) {
      double t = (double)k / n;
      for (int i = 0; i < 6; i++) c[i] = res.waypoint[s - 1][i] + (res.waypoint[s][i] - res.waypoint[s - 1][i]) * t;
      run(10);
    }
    if (s == 3) for (int k = 0; k < 10; k++) run(10);  // 쥐고 잠깐 기다림
    if (sc) fprintf(sc, "dump\n");
  }
  for (int k = 0; k < 25; k++) run(10);  // 든 채로
  double z1 = mug_z();
  printf("머그 높이: 처음 %.4f → 끝 %.4f (%.1f mm 들림), 접촉 %d\n", z0, z1, (z1 - z0) * 1e3, pp_world_ncon(w));
  printf("%ld 단계, 경고 %d, MuJoCo 와 다른 구간 %ld\n", nstep, warn, nbad);
  if (sc) { fprintf(sc, "dump\n"); fclose(sc); }
  pp_planner_destroy(pl);
  pp_world_destroy(w);
  mj_deleteData(d);
  mj_deleteModel(m);
  bool ok = nbad == 0 && warn == 0 && z1 - z0 > 0.02;
  printf("%s\n", ok ? "통과" : "실패");
  return ok ? 0 : 1;
}
