// 시험 전용 기준 덤프: MuJoCo 4.0.1 C 로 모델을 컴파일 · 시뮬레이션하고 배열을 텍스트로 쓴다.
// 줄 형식: "<이름> <개수> v0 v1 ..." (%.17g). pam-physics 의 verify 가 같은 시나리오를 돌려 비교한다.
//   refdump model <xml> <out>             컴파일된 mjModel 배열 전부
//   refdump sim <xml> <scenario> <out>    시나리오 실행, "dump" 마다 mjData 배열 전부
// 시나리오 명령(한 줄에 하나): qpos i v | qvel i v | ctrl i v | step n | forward | dump
#include <mujoco/mujoco.h>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static FILE* out;
template <class T> static void put(const char* name, const T* p, long n) {
  fprintf(out, "%s %ld", name, n);
  for (long i = 0; i < n; i++) fprintf(out, " %.17g", (double)p[i]);
  fputc('\n', out);
}
static void put(const char* name, const char* p, long n) { put(name, (const signed char*)p, n); }
static void put(const char*, const uintptr_t*, long) {}
static void put(const char*, const mjContact*, long) {}

static void dump_model(const mjModel* m) {
  fprintf(out, "#model\n");
#define X(name) { long v = (long)m->name; put("size." #name, &v, 1); }
  MJMODEL_SIZES
#undef X
#define X(type, name, n) put("opt." #name, &m->opt.name, 1);
#define XVEC(type, name, n) put("opt." #name, m->opt.name, n);
  MJOPTION_FIELDS
#undef X
#undef XVEC
  MJMODEL_POINTERS_PREAMBLE(m)
#define X(type, name, nr, nc) put(#name, m->name, (long)(m->nr) * (long)(nc));
  MJMODEL_POINTERS
#undef X
}

static void dump_data(const mjModel* m, const mjData* d) {
  fprintf(out, "#data\n");
  put("time", &d->time, 1);
  long sc[] = {d->ncon, d->ne, d->nf, d->nl, d->nefc, d->nisland};
  put("counts", sc, 6);
#define X(name) long name = (long)m->name; (void)name;
  MJMODEL_SIZES
#undef X
#define X(type, name, nr, nc) put(#name, d->name, (long)(nr) * (long)(nc));
  MJDATA_POINTERS
#undef X
  int ncon = d->ncon, nefc = d->nefc;
#define X(type, name, nr, nc) put(#name, d->name, (long)(nr) * (long)(nc));
  { long nJ = d->nJ; (void)nJ;
    MJDATA_ARENA_POINTERS_SOLVER }
#undef X
  // 접촉: dist pos frame includemargin friction solref solreffriction solimp mu dim g1 g2 exclude efc_address
  std::vector<double> c;
  for (int i = 0; i < ncon; i++) {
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
  put("contact", c.data(), (long)c.size());
  put("solver_niter", d->solver_niter, 1);
  (void)nefc;
}

int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: refdump model|sim xml [scenario] out\n"); return 2; }
  char err[1000] = "";
  mjModel* m = mj_loadXML(argv[2], nullptr, err, sizeof err);
  if (!m) { fprintf(stderr, "load: %s\n", err); return 1; }
  std::string mode = argv[1];
  out = fopen(argv[mode == "sim" ? 4 : 3], "w");
  if (mode == "model") { dump_model(m); fclose(out); return 0; }
  mjData* d = mj_makeData(m);
  std::ifstream sc(argv[3]);
  std::string line;
  while (std::getline(sc, line)) {
    std::istringstream is(line);
    std::string cmd; is >> cmd;
    if (cmd.empty() || cmd[0] == '#') continue;
    if (cmd == "qpos") { int i; double v; is >> i >> v; d->qpos[i] = v; }
    else if (cmd == "qvel") { int i; double v; is >> i >> v; d->qvel[i] = v; }
    else if (cmd == "ctrl") { int i; double v; is >> i >> v; d->ctrl[i] = v; }
    else if (cmd == "step") { int n; is >> n; for (int k = 0; k < n; k++) mj_step(m, d); }
    else if (cmd == "forward") mj_forward(m, d);
    else if (cmd == "dump") dump_data(m, d);
    else if (cmd == "dumpmodel") dump_model(m);
    else { fprintf(stderr, "bad cmd %s\n", cmd.c_str()); return 1; }
  }
  fclose(out);
  mj_deleteData(d); mj_deleteModel(m);
  return 0;
}
