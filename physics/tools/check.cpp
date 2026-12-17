// 검증: 같은 시나리오를 MuJoCo C(mj_step), 엔진 CPU 경로, 엔진 GPU 경로로 돌려 비교한다.
//   pp_check <xml> <scenario> [csv] [nworld]
// 시나리오 명령(한 줄에 하나): qpos i v | qvel i v | ctrl i v | step n | forward | dump | dumpevery n
//   dump: 그 시점의 배열을 비교해 찍는다. dumpevery n: 이후 step 중 n 단계마다 qpos/qvel 오차를 csv 에 적는다.
// GPU 는 nworld 개 세계에 같은 상태를 넣고 0 번 세계를 비교한다 (나머지는 0 번과 비트 단위로 같아야 한다).
// 환경변수: PP_DUMP=파일 (dump 마다 모든 세계의 배열을 원본 바이트로 저장, 비트 비교용), PP_VARY=1 (세계마다 ctrl 을 조금씩 다르게)
#include <mujoco/mujoco.h>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "pamphys/pamphys.h"
#define PP_REAL double
#define PP_NS d64
#include "../src/fields.h"
using namespace pp::d64;

static std::vector<double> mjfield(const mjModel* m, const mjData* d, const std::string& n) {
  auto D = [](const double* p, size_t k) { return std::vector<double>(p, p + k); };
  auto I = [](const int* p, size_t k) { return std::vector<double>(p, p + k); };
  size_t nv = m->nv, nb = m->nbody, ne = d->nefc;
  if (n == "qpos") return D(d->qpos, m->nq);
  if (n == "qvel") return D(d->qvel, nv);
  if (n == "qacc") return D(d->qacc, nv);
  if (n == "qacc_warmstart") return D(d->qacc_warmstart, nv);
  if (n == "xpos") return D(d->xpos, 3 * nb);
  if (n == "xquat") return D(d->xquat, 4 * nb);
  if (n == "xmat") return D(d->xmat, 9 * nb);
  if (n == "xipos") return D(d->xipos, 3 * nb);
  if (n == "ximat") return D(d->ximat, 9 * nb);
  if (n == "xanchor") return D(d->xanchor, 3 * m->njnt);
  if (n == "xaxis") return D(d->xaxis, 3 * m->njnt);
  if (n == "geom_xpos") return D(d->geom_xpos, 3 * m->ngeom);
  if (n == "geom_xmat") return D(d->geom_xmat, 9 * m->ngeom);
  if (n == "site_xpos") return D(d->site_xpos, 3 * m->nsite);
  if (n == "site_xmat") return D(d->site_xmat, 9 * m->nsite);
  if (n == "subtree_com") return D(d->subtree_com, 3 * nb);
  if (n == "cdof") return D(d->cdof, 6 * nv);
  if (n == "cinert") return D(d->cinert, 10 * nb);
  if (n == "crb") return D(d->crb, 10 * nb);
  if (n == "M") return D(d->M, m->nC);
  if (n == "qLD") return D(d->qLD, m->nC);
  if (n == "qLDiagInv") return D(d->qLDiagInv, nv);
  if (n == "actuator_length") return D(d->actuator_length, m->nu);
  if (n == "actuator_velocity") return D(d->actuator_velocity, m->nu);
  if (n == "actuator_force") return D(d->actuator_force, m->nu);
  if (n == "cvel") return D(d->cvel, 6 * nb);
  if (n == "cdof_dot") return D(d->cdof_dot, 6 * nv);
  if (n == "qfrc_bias") return D(d->qfrc_bias, nv);
  if (n == "qfrc_passive") return D(d->qfrc_passive, nv);
  if (n == "qfrc_actuator") return D(d->qfrc_actuator, nv);
  if (n == "qfrc_smooth") return D(d->qfrc_smooth, nv);
  if (n == "qacc_smooth") return D(d->qacc_smooth, nv);
  if (n == "qfrc_constraint") return D(d->qfrc_constraint, nv);
  if (n == "efc_type") return I(d->efc_type, ne);
  if (n == "efc_id") return I(d->efc_id, ne);
  if (n == "efc_J") return mj_isSparse(m) ? std::vector<double>() : D(d->efc_J, ne * nv);
  if (n == "efc_pos") return D(d->efc_pos, ne);
  if (n == "efc_margin") return D(d->efc_margin, ne);
  if (n == "efc_diagA") return D(d->efc_diagA, ne);
  if (n == "efc_KBIP") return D(d->efc_KBIP, 4 * ne);
  if (n == "efc_D") return D(d->efc_D, ne);
  if (n == "efc_R") return D(d->efc_R, ne);
  if (n == "efc_vel") return D(d->efc_vel, ne);
  if (n == "efc_aref") return D(d->efc_aref, ne);
  if (n == "efc_b") return D(d->efc_b, ne);
  if (n == "efc_state") return I(d->efc_state, ne);
  if (n == "efc_force") return D(d->efc_force, ne);
  if (n == "contact") {
    std::vector<double> c;
    for (int i = 0; i < d->ncon; i++) {
      const mjContact& k = d->contact[i];
      c.push_back(k.dist);
      for (int j = 0; j < 3; j++) c.push_back(k.pos[j]);
      for (int j = 0; j < 9; j++) c.push_back(k.frame[j]);
      c.push_back(k.includemargin);
      for (int j = 0; j < 5; j++) c.push_back(k.friction[j]);
      for (int j = 0; j < 2; j++) c.push_back(k.solref[j]);
      for (int j = 0; j < 2; j++) c.push_back(k.solreffriction[j]);
      for (int j = 0; j < 5; j++) c.push_back(k.solimp[j]);
      c.push_back(k.mu);
      c.push_back(k.dim); c.push_back(k.geom[0]); c.push_back(k.geom[1]);
      c.push_back(k.exclude); c.push_back(k.efc_address);
    }
    return c;
  }
  return {};
}

struct Err { double abs = 0, rel = 0; bool len = false; };
static Err cmp(const std::vector<double>& a, const std::vector<double>& b, double floor) {
  Err e;
  if (a.size() != b.size()) { e.len = true; return e; }
  for (size_t i = 0; i < a.size(); i++) {
    double d = std::fabs(a[i] - b[i]);
    e.abs = std::fmax(e.abs, d);
    e.rel = std::fmax(e.rel, d / std::fmax(std::fabs(b[i]), floor));
  }
  return e;
}

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "pp_check <xml> <scenario> [csv] [nworld]\n"); return 2; }
  char err[1000] = "";
  mjModel* m = mj_loadXML(argv[1], nullptr, err, sizeof err);
  if (!m) { fprintf(stderr, "load: %s\n", err); return 1; }
  mjData* d = mj_makeData(m);
  int nworld = argc > 4 ? atoi(argv[4]) : 4;
  pp::HostModel hm(m);
  pp::CpuWorld cpu(hm);
  pp::BatchOptions bo;
  bo.nworld = nworld;
  pp::Batch gpu(hm, bo);
  FILE* csv = argc > 3 ? fopen(argv[3], "w") : nullptr;
  if (csv) fprintf(csv, "step,cpu_qpos_rel,cpu_qvel_rel,gpu_qpos_rel,gpu_qvel_rel\n");
  int every = 0, nstep = 0, ndump = 0;
  double worst_cpu = 0, worst_gpu = 0, worst_gpu_qpos = 0;
  // 판정: CPU 는 모든 배열이 MuJoCo 와 비트 동일, GPU(FP32)는 qpos 절대 오차 GPU_QPOS_TOL 이하 · 세계끼리 같음. 어긋나면 끝 코드 1
  const double GPU_QPOS_TOL = 1e-5;
  int cpu_bad = 0, worlds_bad = 0;
  // PP_VARY: 세계마다 ctrl 을 조금씩 다르게 (세계별 배치 검사용, 0 번 세계는 그대로)
  bool vary = getenv("PP_VARY") != nullptr;
  // PP_DUMP=파일: dump 마다 모든 세계의 모든 배열을 원본 바이트(double)로 덧붙인다
  FILE* raw = getenv("PP_DUMP") ? fopen(getenv("PP_DUMP"), "wb") : nullptr;
  auto push_gpu = [&]() {
    for (int w = 0; w < nworld; w++) {
      std::vector<double> c(cpu.ctrl(), cpu.ctrl() + m->nu);
      if (vary && w > 0)
        for (int i = 0; i < m->nu; i++) c[i] += 0.002 * ((w * 7 + i * 3) % 11 - 5);
      gpu.set_state(w, cpu.qpos(), cpu.qvel(), c.data());
    }
  };
  auto dump_raw = [&]() {
    if (!raw) return;
    auto names = pp::d64::field_names();
    names.push_back("time");
    for (int w = 0; w < nworld; w++) {
      auto cn = gpu.counts(w);
      fwrite(cn.data(), sizeof(int), cn.size(), raw);
      for (auto& n : names) {
        auto v = gpu.get(w, n);
        int k = (int)v.size();
        fwrite(&k, sizeof k, 1, raw);
        fwrite(v.data(), sizeof(double), v.size(), raw);
      }
    }
  };
  auto drift = [&]() {
    auto mq = mjfield(m, d, "qpos"), mv = mjfield(m, d, "qvel");
    Err cq = cmp(cpu.get("qpos"), mq, 1e-9), cv = cmp(cpu.get("qvel"), mv, 1e-9);
    Err gq = cmp(gpu.get(0, "qpos"), mq, 1e-9), gv = cmp(gpu.get(0, "qvel"), mv, 1e-9);
    if (csv) fprintf(csv, "%d,%.3e,%.3e,%.3e,%.3e\n", nstep, cq.rel, cv.rel, gq.rel, gv.rel);
  };
  std::ifstream sc(argv[2]);
  std::string line;
  bool pushed = false;
  while (std::getline(sc, line)) {
    std::istringstream is(line);
    std::string c;
    is >> c;
    if (c.empty() || c[0] == '#') continue;
    if (c == "qpos" || c == "qvel" || c == "ctrl") {
      int i; double v; is >> i >> v;
      if (c == "qpos") { d->qpos[i] = v; cpu.qpos()[i] = v; }
      if (c == "qvel") { d->qvel[i] = v; cpu.qvel()[i] = v; }
      if (c == "ctrl") { d->ctrl[i] = v; cpu.ctrl()[i] = v; }
      pushed = false;
    } else if (c == "dumpevery") {
      is >> every;
    } else if (c == "step" || c == "forward") {
      int n = 0;
      if (c == "step") is >> n;
      if (!pushed) { push_gpu(); pushed = true; }
      if (c == "forward") { mj_forward(m, d); cpu.forward(); gpu.forward(); continue; }
      if (every > 0) {
        for (int k = 0; k < n; k += every) {
          int s = std::min(every, n - k);
          for (int j = 0; j < s; j++) mj_step(m, d);
          cpu.step(s);
          gpu.step(s);
          nstep += s;
          drift();
        }
      } else {
        for (int j = 0; j < n; j++) mj_step(m, d);
        cpu.step(n);
        gpu.step(n);
        nstep += n;
      }
    } else if (c == "dump") {
      gpu.sync();
      ndump++;
      auto ccnt = cpu.counts(), gcnt = gpu.counts(0);
      printf("dump %d (step %d) ncon mj=%d cpu=%d gpu=%d  nefc mj=%d cpu=%d gpu=%d  niter mj=%d cpu=%d gpu=%d\n", ndump,
             nstep, d->ncon, ccnt[pp::d64::C_NCON], gcnt[pp::d64::C_NCON], d->nefc, ccnt[pp::d64::C_NEFC], gcnt[pp::d64::C_NEFC],
             d->solver_niter[0], ccnt[pp::d64::C_NITER], gcnt[pp::d64::C_NITER]);
      for (auto& n : pp::d64::field_names()) {
        auto ref = mjfield(m, d, n);
        if (ref.empty() && n == "efc_J") continue;
        Err a = cmp(cpu.get(n), ref, 1e-9), b = cmp(gpu.get(0, n), ref, 1e-9);
        if (n == "qpos" || n == "qvel") { worst_cpu = std::fmax(worst_cpu, a.rel); worst_gpu = std::fmax(worst_gpu, b.rel); }
        if (n == "qpos") worst_gpu_qpos = std::fmax(worst_gpu_qpos, b.len ? INFINITY : b.abs);
        if (a.len || a.abs) cpu_bad++;
        if (a.len || b.len || a.abs || b.abs)
          printf("  %-18s cpu %s abs %.2e rel %.2e | gpu %s abs %.2e rel %.2e\n", n.c_str(), a.len ? "길이" : "", a.abs,
                 a.rel, b.len ? "길이" : "", b.abs, b.rel);
      }
      // 세계끼리 같은가
      auto q0 = gpu.get(0, "qpos");
      if (!vary)
        for (int w = 1; w < nworld; w++)
          if (gpu.get(w, "qpos") != q0) { printf("  !! 세계 %d 가 0 번과 다름\n", w); worlds_bad++; }
      dump_raw();
    } else {
      fprintf(stderr, "명령 %s\n", c.c_str());
      return 1;
    }
  }
  printf("최대 상대오차 qpos/qvel: cpu %.3e  gpu %.3e, gpu qpos 절대오차 %.3e\n", worst_cpu, worst_gpu, worst_gpu_qpos);
  bool pass = ndump > 0 && cpu_bad == 0 && worlds_bad == 0 && worst_gpu_qpos <= GPU_QPOS_TOL;
  printf("%s: dump %d, CPU 어긋난 배열 %d, 다른 세계 %d, GPU qpos %.3e (한도 %.0e)\n", pass ? "PASS" : "FAIL", ndump, cpu_bad, worlds_bad,
         worst_gpu_qpos, GPU_QPOS_TOL);
  if (csv) fclose(csv);
  if (raw) fclose(raw);
  mj_deleteData(d);
  mj_deleteModel(m);
  return pass ? 0 : 1;
}
