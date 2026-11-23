// 속도: CPU 경로(세계 하나)와 GPU 배치(세계 N 개, 한 커널에 nstep 단계).
//   pp_bench <xml> [nstep=1500] [nworld...]
#include <mujoco/mujoco.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "pamphys/pamphys.h"
using clk = std::chrono::steady_clock;
static double sec(clk::time_point a) { return std::chrono::duration<double>(clk::now() - a).count(); }
int main(int argc, char** argv) {
  char err[1000] = "";
  mjModel* m = mj_loadXML(argv[1], nullptr, err, sizeof err);
  if (!m) { fprintf(stderr, "%s\n", err); return 1; }
  int nstep = argc > 2 ? atoi(argv[2]) : 1500;
  std::vector<int> nw;
  for (int i = 3; i < argc; i++) nw.push_back(atoi(argv[i]));
  if (nw.empty()) nw = {1, 64, 512, 2048, 8192};
  std::vector<double> ctrl(m->nu);
  for (int i = 0; i < m->nu; i++) ctrl[i] = 0.5 * (m->actuator_ctrlrange[2 * i] + m->actuator_ctrlrange[2 * i + 1]) + 0.3;
  // MuJoCo C
  mjData* d = mj_makeData(m);
  for (int i = 0; i < m->nu; i++) d->ctrl[i] = ctrl[i];
  auto t = clk::now();
  for (int s = 0; s < nstep; s++) mj_step(m, d);
  double tmj = sec(t);
  pp::HostModel hm(m);
  pp::CpuWorld cw(hm);
  for (int i = 0; i < m->nu; i++) cw.ctrl()[i] = ctrl[i];
  t = clk::now();
  cw.step(nstep);
  double tcpu = sec(t);
  printf("nv=%d  %d 단계: MuJoCo C %.2f µs/step, 엔진 CPU %.2f µs/step\n", m->nv, nstep, tmj * 1e6 / nstep, tcpu * 1e6 / nstep);
  if (getenv("PP_PROF")) {
    pp::BatchOptions bo;
    if (getenv("PP_NCON")) bo.ncon = atoi(getenv("PP_NCON"));
    pp::Batch b(hm, bo);
    b.set_state(0, nullptr, nullptr, ctrl.data());
    b.profile(200);
  }
  for (int n : nw) {
    pp::BatchOptions bo;
    if (getenv("PP_NCON")) bo.ncon = atoi(getenv("PP_NCON"));
    bo.nworld = n;
    pp::Batch b(hm, bo);
    for (int w = 0; w < n; w++) b.set_state(w, nullptr, nullptr, ctrl.data());
    b.step(1);
    b.sync();
    b.reset();
    for (int w = 0; w < n; w++) b.set_state(w, nullptr, nullptr, ctrl.data());
    b.sync();
    t = clk::now();
    b.step(nstep);
    b.sync();
    double tg = sec(t);
    printf("GPU 세계 %5d: 커널 %.1f ms (%d 단계), 세계당 %.2f µs/step, 처리량 %.2f M step/s\n", n, tg * 1e3, nstep,
           tg * 1e6 / nstep, n * (double)nstep / tg * 1e-6);
  }
}
