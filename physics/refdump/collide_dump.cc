// 시험 전용: MuJoCo C 로 kinematics + collision 만 돌려 접촉을 덤프한다.
//   collide_dump <xml> <scenario> <out>
// 시나리오: qpos i v | kin | dump  (dump 줄: "ncon n" 다음 접촉마다 한 줄)
// 접촉 줄: g1 g2 dim exclude dist pos[3] frame[9] includemargin friction[5] solref[2] solreffriction[2] solimp[5]
#include <mujoco/mujoco.h>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: collide_dump xml scenario out\n"); return 2; }
  char err[1000] = "";
  mjModel* m = mj_loadXML(argv[1], nullptr, err, sizeof err);
  if (!m) { fprintf(stderr, "load: %s\n", err); return 1; }
  mjData* d = mj_makeData(m);
  FILE* out = fopen(argv[3], "w");
  std::ifstream sc(argv[2]);
  std::string line;
  while (std::getline(sc, line)) {
    std::istringstream is(line);
    std::string cmd; is >> cmd;
    if (cmd.empty() || cmd[0] == '#') continue;
    if (cmd == "qpos") { int i; double v; is >> i >> v; d->qpos[i] = v; }
    else if (cmd == "kin") { mj_kinematics(m, d); mj_collision(m, d); }
    else if (cmd == "dump") {
      fprintf(out, "ncon %d\n", d->ncon);
      for (int i = 0; i < d->ncon; i++) {
        const mjContact& c = d->contact[i];
        fprintf(out, "%d %d %d %d %.17g", c.geom[0], c.geom[1], c.dim, c.exclude, c.dist);
        for (int k = 0; k < 3; k++) fprintf(out, " %.17g", c.pos[k]);
        for (int k = 0; k < 9; k++) fprintf(out, " %.17g", c.frame[k]);
        fprintf(out, " %.17g", c.includemargin);
        for (int k = 0; k < 5; k++) fprintf(out, " %.17g", c.friction[k]);
        for (int k = 0; k < 2; k++) fprintf(out, " %.17g", c.solref[k]);
        for (int k = 0; k < 2; k++) fprintf(out, " %.17g", c.solreffriction[k]);
        for (int k = 0; k < 5; k++) fprintf(out, " %.17g", c.solimp[k]);
        fputc('\n', out);
      }
    } else { fprintf(stderr, "bad cmd %s\n", cmd.c_str()); return 1; }
  }
  fclose(out);
  mj_deleteData(d); mj_deleteModel(m);
  return 0;
}
