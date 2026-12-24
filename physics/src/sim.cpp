// 세계 C ABI (include/pamphys/sim.h): MJCF 장면 하나를 CPU 경로(FP64)로 돌린다.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#define PP_REAL double
#define PP_NS d64
#include "pamphys/pamphys.h"
#include "pamphys/sim.h"
#include "engine.h"

using namespace pp;
using namespace pp::d64;

// 접촉 용량: 팔 + 책상 + 물체 여러 개에도 넘치지 않게 넉넉히 (CPU 메모리라 부담 없음)
static constexpr int kWorldNcon = 256;

// 컴파일된 모델은 수십 MB(팔 메쉬), 세계의 상태는 1 MB 쯤이라 모델은 읽기만 하며 복사한 세계들이 함께 쓴다.
// 세계마다 바뀌는 모델 값(dof_frictionloss · actuator_forcerange)만 세계가 따로 갖는다
using Model = std::shared_ptr<const mjModel>;
static Model own(mjModel* m) { return Model(m, [](const mjModel* p) { mj_deleteModel(const_cast<mjModel*>(p)); }); }

struct pp_world {
  Model m;
  std::vector<double> frictionloss, forcerange;
  std::unique_ptr<HostModel> hm;
  std::vector<double> buf;
  W w;
  Caps cap;
};

static void put_err(char* err, int errlen, const std::string& s) {
  if (err && errlen > 0) snprintf(err, (size_t)errlen, "%s", s.c_str());
}

static pp_world* make_world(Model m, char* err, int errlen) {
  auto* w = new pp_world;
  w->m = std::move(m);
  try {
    w->hm = std::make_unique<HostModel>(w->m.get());
    w->frictionloss.assign(w->m->dof_frictionloss, w->m->dof_frictionloss + w->m->nv);
    w->hm->use_frictionloss(w->frictionloss.data());
    w->forcerange.assign(w->m->actuator_forcerange, w->m->actuator_forcerange + 2 * w->m->nu);
    w->hm->use_forcerange(w->forcerange.data());
  } catch (const std::exception& e) {
    put_err(err, errlen, e.what());
    delete w;
    return nullptr;
  }
  const GModel& g = w->hm->g();
  w->cap.ncon = kWorldNcon;
  w->cap.nefc = g.nv + 2 * g.njnt + 6 * kWorldNcon;
  size_t n = bind(w->w, nullptr, g, w->cap);
  w->buf.assign(n / 8 + 1, 0.0);
  bind(w->w, (char*)w->buf.data(), g, w->cap);
  pp_world_reset(w);
  return w;
}

extern "C" {

int pp_sim_abi_version(void) { return PP_SIM_ABI_VERSION; }

pp_world* pp_world_load(const char* xml_path, char* err, int errlen) {
  char e[1000] = "";
  mjModel* m = xml_path ? mj_loadXML(xml_path, nullptr, e, sizeof e) : nullptr;
  if (!m) { put_err(err, errlen, xml_path ? e : "xml_path 가 NULL"); return nullptr; }
  return make_world(own(m), err, errlen);
}

pp_world* pp_world_load_string(const char* xml, const char* dir, char* err, int errlen) {
  if (!xml) { put_err(err, errlen, "xml 이 NULL"); return nullptr; }
  // 가상 파일을 dir 안에 둔다: include · meshdir 의 상대 경로가 dir 기준으로 풀리고, 나머지 파일은 디스크에서 읽는다
  std::string name = dir && *dir ? std::string(dir) + "/pp_world_scene.xml" : std::string("pp_world_scene.xml");
  mjVFS vfs;
  mj_defaultVFS(&vfs);
  if (mj_addBufferVFS(&vfs, name.c_str(), xml, (int)strlen(xml)) != 0) {
    mj_deleteVFS(&vfs);
    put_err(err, errlen, "가상 파일 추가 실패");
    return nullptr;
  }
  char e[1000] = "";
  mjModel* m = mj_loadXML(name.c_str(), &vfs, e, sizeof e);
  mj_deleteVFS(&vfs);
  if (!m) { put_err(err, errlen, e); return nullptr; }
  return make_world(own(m), err, errlen);
}

// 같은 모델의 세계를 하나 더 (모델은 함께 쓰고 정지 마찰은 src 의 지금 값). 상태는 모델 초기 상태
pp_world* pp_world_copy(const pp_world* src, char* err, int errlen) {
  if (!src) { put_err(err, errlen, "src 가 NULL"); return nullptr; }
  pp_world* w = make_world(src->m, err, errlen);
  if (w) {
    std::copy(src->frictionloss.begin(), src->frictionloss.end(), w->frictionloss.begin());
    std::copy(src->forcerange.begin(), src->forcerange.end(), w->forcerange.begin());
  }
  return w;
}

// 모델 값을 곱해 바꾼 세계 (섭동 세계): 모델 복사 → 칸마다 × k → 질량 · 관성에 딸린 상수(subtreemass · invweight0 · acc0 ·
// meaninertia)를 mj_setConst 로 다시 → 초기 상태. XML 을 다시 읽지 않는다
pp_world* pp_world_copy_scaled(const pp_world* src, int n, const int* field, const int* id, const double* k, char* err,
                               int errlen) {
  if (!src || (n > 0 && (!field || !id || !k))) { put_err(err, errlen, "인자가 NULL"); return nullptr; }
  mjModel* m = mj_copyModel(nullptr, src->m.get());
  if (!m) { put_err(err, errlen, "모델 복사 실패"); return nullptr; }
  std::copy(src->frictionloss.begin(), src->frictionloss.end(), m->dof_frictionloss);
  std::copy(src->forcerange.begin(), src->forcerange.end(), m->actuator_forcerange);
  for (int i = 0; i < n; i++) {
    const int f = field[i], j = id[i];
    const double s = k[i];
    const int count[] = {m->nbody, m->ngeom, m->nu, m->nv, m->nu};
    if (f < 0 || f > 4 || j < 0 || j >= count[f] || !(s > 0)) {
      mj_deleteModel(m);
      put_err(err, errlen, "섭동 칸이 틀림 (field " + std::to_string(f) + ", id " + std::to_string(j) + ")");
      return nullptr;
    }
    switch (f) {
      case 0:  // 몸체 질량 · 관성 (모양이 같으면 함께 k 배)
        m->body_mass[j] *= s;
        for (int a = 0; a < 3; a++) m->body_inertia[3 * j + a] *= s;
        break;
      case 1:  // 미끄럼 마찰 (접촉 마찰 = 두 geom 가운데 큰 값)
        m->geom_friction[3 * j] *= s;
        break;
      case 2:  // 위치 구동기 kp: gain kp, bias -kp
        if (m->actuator_biastype[j] != mjBIAS_AFFINE) {
          mj_deleteModel(m);
          put_err(err, errlen, "kp 는 위치 구동기(bias affine)만");
          return nullptr;
        }
        m->actuator_gainprm[mjNGAIN * j] *= s;
        m->actuator_biasprm[mjNBIAS * j + 1] *= s;
        break;
      case 3:  // 자유도 정지 마찰
        m->dof_frictionloss[j] *= s;
        break;
      case 4:  // 구동기 힘 한계
        m->actuator_forcerange[2 * j] *= s;
        m->actuator_forcerange[2 * j + 1] *= s;
        break;
    }
  }
  mjData* d = mj_makeData(m);
  if (!d) { mj_deleteModel(m); put_err(err, errlen, "mjData 만들기 실패"); return nullptr; }
  mj_setConst(m, d);
  mj_deleteData(d);
  return make_world(own(m), err, errlen);
}

void pp_world_destroy(pp_world* w) { delete w; }

int pp_world_size(const pp_world* w, int which) {
  const mjModel* m = w->m.get();
  switch (which) {
    case 0: return m->nq;
    case 1: return m->nv;
    case 2: return m->nu;
    case 3: return m->nbody;
    case 4: return m->ngeom;
    case 5: return m->njnt;
  }
  return -1;
}

int pp_world_id(const pp_world* w, int kind, const char* name) {
  static const int types[] = {mjOBJ_BODY, mjOBJ_JOINT, mjOBJ_GEOM, mjOBJ_ACTUATOR};
  if (kind < 0 || kind > 3 || !name) return -1;
  return mj_name2id(w->m.get(), types[kind], name);
}

int pp_world_joint_qposadr(const pp_world* w, int joint) {
  return joint >= 0 && joint < w->m->njnt ? w->m->jnt_qposadr[joint] : -1;
}
int pp_world_joint_dofadr(const pp_world* w, int joint) {
  return joint >= 0 && joint < w->m->njnt ? w->m->jnt_dofadr[joint] : -1;
}

void pp_world_reset(pp_world* w) {
  std::fill(w->buf.begin(), w->buf.end(), 0.0);
  reset_state(w->hm->g(), w->w);
}

void pp_world_set_state(pp_world* w, const double* qpos, const double* qvel, const double* ctrl) {
  const mjModel* m = w->m.get();
  if (qpos) std::memcpy(w->w.qpos, qpos, sizeof(double) * m->nq);
  if (qvel) std::memcpy(w->w.qvel, qvel, sizeof(double) * m->nv);
  if (ctrl) std::memcpy(w->w.ctrl, ctrl, sizeof(double) * m->nu);
}

int pp_world_step(pp_world* w, const double* ctrl, int nstep) {
  if (ctrl) std::memcpy(w->w.ctrl, ctrl, sizeof(double) * w->m->nu);
  int before = w->w.cnt[C_WARN] + w->w.cnt[C_OVERFLOW];
  for (int i = 0; i < nstep; i++) step(w->hm->g(), w->w, w->cap);
  return w->w.cnt[C_WARN] + w->w.cnt[C_OVERFLOW] - before;
}

void pp_world_forward(pp_world* w) { forward(w->hm->g(), w->w, w->cap); }

static int copy_out(double* out, const double* src, int n) {
  if (out) std::memcpy(out, src, sizeof(double) * n);
  return n;
}
int pp_world_qpos(const pp_world* w, double* out) { return copy_out(out, w->w.qpos, w->m->nq); }
int pp_world_qvel(const pp_world* w, double* out) { return copy_out(out, w->w.qvel, w->m->nv); }
int pp_world_ctrl(const pp_world* w, double* out) { return copy_out(out, w->w.ctrl, w->m->nu); }
double pp_world_time(const pp_world* w) { return w->w.time[0]; }

int pp_world_body_pose(const pp_world* w, int body, double pos[3], double quat[4]) {
  if (body < 0 || body >= w->m->nbody) return -1;
  if (pos) for (int k = 0; k < 3; k++) pos[k] = w->w.xpos[3 * body + k];
  if (quat) for (int k = 0; k < 4; k++) quat[k] = w->w.xquat[4 * body + k];
  return 0;
}

int pp_world_ncon(const pp_world* w) { return w->w.cnt[C_NCON]; }

int pp_world_contact(const pp_world* w, int i, int geom[2], double* dist, double pos[3], double normal[3]) {
  if (i < 0 || i >= w->w.cnt[C_NCON]) return -1;
  const Contact& c = w->w.contact[i];
  if (geom) { geom[0] = c.geom[0]; geom[1] = c.geom[1]; }
  if (dist) *dist = c.dist;
  if (pos) for (int k = 0; k < 3; k++) pos[k] = c.pos[k];
  if (normal) for (int k = 0; k < 3; k++) normal[k] = c.frame[k];
  return 0;
}

// 접촉 틀 힘(mj_contactForce 와 같은 풀이): 타원 원뿔 · 마찰 없음은 힘 행이 곧 틀 성분, 피라미드는 모서리 힘을 틀 성분으로 바꾼다.
// 세계 틀 = 법선 · 접선 두 축(frame 0..8)에 성분을 곱해 더한 것
int pp_world_contact_force(const pp_world* w, int i, double force[3], double* normal_force) {
  if (i < 0 || i >= w->w.cnt[C_NCON]) return -1;
  const Contact& c = w->w.contact[i];
  double f[6] = {0, 0, 0, 0, 0, 0};
  const int a = c.efc_address;
  if (!c.exclude && a >= 0 && a < w->w.cnt[C_NEFC]) {
    const double* e = w->w.efc_force + a;
    if (c.dim == 1 || w->w.efc_type[a] == CNSTR_CONTACT_ELLIPTIC || w->w.efc_type[a] == CNSTR_CONTACT_FRICTIONLESS) {
      for (int k = 0; k < c.dim; k++) f[k] = e[k];
    } else {
      for (int k = 0; k < c.dim - 1; k++) {
        f[0] += e[2 * k] + e[2 * k + 1];
        f[k + 1] = (e[2 * k] - e[2 * k + 1]) * c.friction[k];
      }
    }
  }
  if (force) for (int k = 0; k < 3; k++) force[k] = f[0] * c.frame[k] + f[1] * c.frame[3 + k] + f[2] * c.frame[6 + k];
  if (normal_force) *normal_force = f[0];
  return 0;
}

int pp_world_actuator_force(const pp_world* w, double* out) { return copy_out(out, w->w.actuator_force, w->m->nu); }

int pp_world_set_dof_frictionloss(pp_world* w, int dof, double v) {
  if (dof < 0 || dof >= w->m->nv || !(v > 0)) return -1;
  // 엔진은 이 세계의 배열을 가리킨다(make_world): 다음 단계부터 이 값. 0 이 아닌 값끼리만 바꿔 구속 행 수는 그대로
  if (w->frictionloss[dof] == 0) return -1;
  w->frictionloss[dof] = v;
  return 0;
}

int pp_world_set_force_limit(pp_world* w, int act, double v) {
  if (act < 0 || act >= w->m->nu || !(v > 0)) return -1;
  w->forcerange[2 * act] = -v;
  w->forcerange[2 * act + 1] = v;
  return 0;
}

int pp_world_set_applied(pp_world* w, const double* qfrc) {
  const int nv = w->m->nv;
  for (int i = 0; i < nv; i++) w->w.qfrc_applied[i] = qfrc[i];
  return nv;
}

int pp_world_geom(const pp_world* w, int geom, double pos[3], double mat[9], double aabb[6], int* body) {
  const mjModel* m = w->m.get();
  if (geom < 0 || geom >= m->ngeom) return -1;
  if (pos) for (int k = 0; k < 3; k++) pos[k] = w->w.geom_xpos[3 * geom + k];
  if (mat) for (int k = 0; k < 9; k++) mat[k] = w->w.geom_xmat[9 * geom + k];
  if (aabb) for (int k = 0; k < 6; k++) aabb[k] = m->geom_aabb[6 * geom + k];
  if (body) *body = m->geom_bodyid[geom];
  return 0;
}

int pp_world_name(const pp_world* w, int kind, int id, char* buf, int len) {
  static const int types[] = {mjOBJ_BODY, mjOBJ_JOINT, mjOBJ_GEOM, mjOBJ_ACTUATOR};
  if (kind < 0 || kind > 3 || id < 0) return -1;
  const int n[] = {w->m->nbody, w->m->njnt, w->m->ngeom, w->m->nu};
  if (id >= n[kind]) return -1;
  const char* s = mj_id2name(w->m.get(), types[kind], id);
  if (!s) s = "";
  if (buf && len > 0) snprintf(buf, (size_t)len, "%s", s);
  return (int)strlen(s);
}

}  // extern "C"
