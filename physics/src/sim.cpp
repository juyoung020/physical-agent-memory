// 세계 C ABI (include/pamphys/sim.h): MJCF 장면 하나를 원본 MuJoCo(mj_step)로 돌린다.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <atomic>
#include <csetjmp>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include "pamphys/sim.h"

// ------------------------------------------------------------------ MuJoCo 의 오류 · 경고
// MuJoCo 는 오류(작업 메모리 부족 등)가 나면 기본으로 exit() 한다. 팔을 붙들고 도는 프로세스가 통째로 죽지 않게,
// 이 파일이 부른 셈에서 난 오류는 그 자리로 되돌아와(setjmp · longjmp) 그 세계의 경고로 센다.
// 처리기는 프로세스에 하나지만 되돌아갈 자리는 스레드마다 있다: 여기서 부르지 않은 MuJoCo 는 원래 처리기로 간다
namespace {

struct Trap {
  std::jmp_buf back;
  Trap* outer;
};
thread_local Trap* t_trap = nullptr;
thread_local char t_error[256] = "";
mjfLogHandler g_other = nullptr;

// 오류 · 경고는 프로세스에서 처음 몇 줄만 stderr 에 적는다. 기본 처리기는 줄마다 MUJOCO_LOG.TXT 를 열어 쓰므로 2 ms 걸음 안에서는 느리다
constexpr int kWarnLines = 20;
std::atomic<int> g_warn_lines{0};
bool may_say() { return g_warn_lines.load(std::memory_order_relaxed) < kWarnLines && g_warn_lines.fetch_add(1, std::memory_order_relaxed) < kWarnLines; }

extern "C" void pp_mj_log(const mjLogMessage* msg) {
  if (!t_trap) {
    if (g_other) g_other(msg);
    return;
  }
  if (msg->level == mjLOG_ERROR) {
    snprintf(t_error, sizeof t_error, "%.*s", (int)sizeof t_error - 1, msg->subject);
    std::longjmp(t_trap->back, 1);
  }
  if (msg->level == mjLOG_WARNING && may_say()) fprintf(stderr, "MuJoCo 경고: %s\n", msg->subject);
}

void install_log() {
  static std::once_flag once;
  std::call_once(once, [] {
    g_other = mju_setLogHandler(nullptr);  // 앞 처리기를 먼저 받아 둔 다음 바꾼다
    mju_setLogHandler(pp_mj_log);
  });
}

// f(a) 를 돌린다. MuJoCo 오류로 되돌아왔으면 false (까닭은 t_error).
// f 안에는 소멸자가 있는 지역 변수를 두지 않는다: longjmp 는 소멸자를 부르지 않는다
bool guarded(void (*f)(void*), void* a) {
  Trap t;
  t.outer = t_trap;
  t_trap = &t;
  if (setjmp(t.back) == 0) {
    f(a);
    t_trap = t.outer;
    return true;
  }
  t_trap = t.outer;
  return false;
}

}  // namespace

// ------------------------------------------------------------------ 세계
// 컴파일된 모델은 수십 MB(팔 메쉬)라 읽기만 하며 복사한 세계들이 함께 쓴다.
// 세계마다 바뀌는 모델 값(dof_frictionloss)만 세계가 따로 갖는다: view 는 mjModel 구조체만 얕게 복사해 그 포인터 하나를 돌린 것.
// view 는 메모리를 갖지 않으므로 mj_deleteModel 에 넘기지 않는다
using Model = std::shared_ptr<const mjModel>;
static Model own(mjModel* m) { return Model(m, [](const mjModel* p) { mj_deleteModel(const_cast<mjModel*>(p)); }); }

static constexpr int kState = mjSTATE_INTEGRATION;

struct pp_world {
  Model m;
  std::vector<double> frictionloss;
  mjModel view;
  mjData* d = nullptr;
  int pending = 0;  // forward 에서 난 경고: 다음 step 의 반환값에 더한다
  std::vector<double> keep;  // 이번 걸음을 시작할 때의 상태
  pp_world() = default;
  pp_world(const pp_world&) = delete;
  pp_world& operator=(const pp_world&) = delete;
  ~pp_world() { mj_deleteData(d); }
};

static void put_err(char* err, int errlen, const std::string& s) {
  if (err && errlen > 0) snprintf(err, (size_t)errlen, "%s", s.c_str());
}

// 이 ABI 가 나르는 상태는 qpos · qvel · ctrl 뿐이다. 그 밖의 상태를 갖는 모델은 set_state 로 되돌아가지 않으므로 받지 않는다
static const char* refuse(const mjModel* m) {
  if (m->na) return "구동기 내부 상태(act)는 미지원";
  if (m->nmocap) return "mocap 미지원";
  if (m->nplugin) return "plugin 미지원";
  if (m->nhistory) return "지연(history) 미지원";
  if (m->nflex || m->nplastic) return "flex 미지원";
  if (m->opt.enableflags & mjENBL_SLEEP) return "sleep 미지원";
  if (m->nactuator != m->nu || m->nout != m->nu) return "구동기 하나에 입력 · 힘 하나만 지원";
  return nullptr;
}

static void do_make(void* a) {
  auto* w = (pp_world*)a;
  w->d = mj_makeData(&w->view);
}

static pp_world* make_world(Model m, char* err, int errlen) {
  install_log();
  if (const char* why = refuse(m.get())) { put_err(err, errlen, why); return nullptr; }
  auto w = std::make_unique<pp_world>();
  w->m = std::move(m);
  w->frictionloss.assign(w->m->dof_frictionloss, w->m->dof_frictionloss + w->m->nv);
  w->view = *w->m;
  w->view.dof_frictionloss = w->frictionloss.data();
  if (!guarded(do_make, w.get()) || !w->d) {
    put_err(err, errlen, std::string("mjData 만들기 실패: ") + t_error);
    return nullptr;
  }
  w->keep.resize(mj_stateSize(&w->view, kState));
  return w.release();
}

// 모델 복사 · 상수 다시 계산 (오류를 받는 자리에서)
struct CopyJob {
  const mjModel* src;
  mjModel* m;
  mjData* d;
};
static void do_copy(void* a) {
  auto* j = (CopyJob*)a;
  j->m = mj_copyModel(nullptr, j->src);
}
static void do_const(void* a) {
  auto* j = (CopyJob*)a;
  j->d = mj_makeData(j->m);
  if (j->d) mj_setConst(j->m, j->d);
}

static void do_step(void* a) { mj_step(&((pp_world*)a)->view, ((pp_world*)a)->d); }
static void do_forward(void* a) { mj_forward(&((pp_world*)a)->view, ((pp_world*)a)->d); }

// 작업 메모리(접촉 · 구속 행 · 셈 자리)의 상한. 모델이 정한 크기(물체 20 개에 19 MB)는 보통 장면이 3 % 쯤 쓰지만, 오목한 물체 여럿이
// 한데 겹치면 넘는다. 넘으면 MuJoCo 는 남는 접촉을 버리거나 오류를 낸다. 쓴 쪽만 실제 메모리가 된다
static constexpr mjtSize kMaxArena = (mjtSize)1 << 30;

// 작업 메모리를 네 배로 늘린 mjData 로 바꾸고 상태를 keep 으로. 상한이거나 메모리를 못 얻으면 false
static bool grow(pp_world* w) {
  const mjtSize was = w->view.narena;
  if (was >= kMaxArena) return false;
  mjData* old = w->d;
  w->view.narena = std::min(kMaxArena, 4 * was);
  if (!guarded(do_make, w) || !w->d || w->d == old) {
    w->view.narena = was;
    w->d = old;
    return false;
  }
  mj_deleteData(old);
  mj_setState(&w->view, w->d, w->keep.data(), kState);
  return true;
}

// f 를 한 번 돌리고 늘어난 경고 수를 준다. 작업 메모리가 모자랐으면 늘려서 같은 상태에서 다시 하고, 그래도 오류면 이 세계만 처음으로 되돌린다
static int run(pp_world* w, void (*f)(void*)) {
  mj_getState(&w->view, w->d, w->keep.data(), kState);
  for (;;) {
    // 상태가 깨지면 mj_step 은 처음 상태로 되돌리며 경고 수도 지우고 그 경고 하나만 남긴다: 앞 값과 빼면 0 이 될 수 있어 0 에서 센다
    for (auto& x : w->d->warning) x.number = 0;
    const bool ok = guarded(f, w);
    const bool full = !ok || w->d->warning[mjWARN_CONTACTFULL].number || w->d->warning[mjWARN_CNSTRFULL].number;
    if (full && grow(w)) continue;
    if (ok) {
      int n = 0;
      for (const auto& x : w->d->warning) n += x.number;
      return n;
    }
    // 중간에 끊긴 mjData 는 mj_resetData 만이 되살린다(그 함수는 오류를 내지 않는다)
    if (may_say()) fprintf(stderr, "MuJoCo 오류(이 세계만 처음으로 되돌림): %s\n", t_error);
    mj_resetData(&w->view, w->d);
    return 1;
  }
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
  if (w) std::copy(src->frictionloss.begin(), src->frictionloss.end(), w->frictionloss.begin());
  return w;
}

// 모델 값을 곱해 바꾼 세계 (섭동 세계): 모델 복사 → 칸마다 × k → 질량 · 관성에 딸린 상수(subtreemass · invweight0 · acc0 ·
// meaninertia)를 mj_setConst 로 다시 → 초기 상태. XML 을 다시 읽지 않는다
pp_world* pp_world_copy_scaled(const pp_world* src, int n, const int* field, const int* id, const double* k, char* err,
                               int errlen) {
  if (!src || (n > 0 && (!field || !id || !k))) { put_err(err, errlen, "인자가 NULL"); return nullptr; }
  CopyJob job{src->m.get(), nullptr, nullptr};
  if (!guarded(do_copy, &job) || !job.m) {
    put_err(err, errlen, std::string("모델 복사 실패: ") + t_error);
    return nullptr;
  }
  Model keep = own(job.m);  // 아래에서 그만두어도 지워진다
  mjModel* m = job.m;
  std::copy(src->frictionloss.begin(), src->frictionloss.end(), m->dof_frictionloss);
  for (int i = 0; i < n; i++) {
    const int f = field[i], j = id[i];
    const double s = k[i];
    const int count[] = {(int)m->nbody, (int)m->ngeom, (int)m->nu, (int)m->nv, (int)m->nu};
    if (f < 0 || f > 4 || j < 0 || j >= count[f] || !(s > 0)) {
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
  const bool ok = guarded(do_const, &job) && job.d;
  mj_deleteData(job.d);
  if (!ok) { put_err(err, errlen, std::string("모델 상수 계산 실패: ") + t_error); return nullptr; }
  return make_world(std::move(keep), err, errlen);
}

void pp_world_destroy(pp_world* w) { delete w; }

int pp_world_size(const pp_world* w, int which) {
  const mjModel* m = w->m.get();
  switch (which) {
    case 0: return (int)m->nq;
    case 1: return (int)m->nv;
    case 2: return (int)m->nu;
    case 3: return (int)m->nbody;
    case 4: return (int)m->ngeom;
    case 5: return (int)m->njnt;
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
  mj_resetData(&w->view, w->d);
  w->pending = 0;
}

void pp_world_set_state(pp_world* w, const double* qpos, const double* qvel, const double* ctrl) {
  const mjModel* m = w->m.get();
  if (qpos) std::memcpy(w->d->qpos, qpos, sizeof(double) * m->nq);
  if (qvel) std::memcpy(w->d->qvel, qvel, sizeof(double) * m->nv);
  if (ctrl) std::memcpy(w->d->ctrl, ctrl, sizeof(double) * m->nu);
}

int pp_world_step(pp_world* w, const double* ctrl, int nstep) {
  mjData* d = w->d;
  if (ctrl) std::memcpy(d->ctrl, ctrl, sizeof(double) * w->m->nu);
  int n = w->pending;
  w->pending = 0;
  for (int i = 0; i < nstep; i++) n += run(w, do_step);
  return n;
}

void pp_world_forward(pp_world* w) { w->pending += run(w, do_forward); }

static int copy_out(double* out, const double* src, int n) {
  if (out) std::memcpy(out, src, sizeof(double) * n);
  return n;
}
int pp_world_qpos(const pp_world* w, double* out) { return copy_out(out, w->d->qpos, (int)w->m->nq); }
int pp_world_qvel(const pp_world* w, double* out) { return copy_out(out, w->d->qvel, (int)w->m->nv); }
int pp_world_ctrl(const pp_world* w, double* out) { return copy_out(out, w->d->ctrl, (int)w->m->nu); }
double pp_world_time(const pp_world* w) { return w->d->time; }

int pp_world_body_pose(const pp_world* w, int body, double pos[3], double quat[4]) {
  if (body < 0 || body >= w->m->nbody) return -1;
  if (pos) for (int k = 0; k < 3; k++) pos[k] = w->d->xpos[3 * body + k];
  if (quat) for (int k = 0; k < 4; k++) quat[k] = w->d->xquat[4 * body + k];
  return 0;
}

int pp_world_ncon(const pp_world* w) { return w->d->ncon; }

int pp_world_contact(const pp_world* w, int i, int geom[2], double* dist, double pos[3], double normal[3]) {
  if (i < 0 || i >= w->d->ncon) return -1;
  const mjContact& c = w->d->contact[i];
  if (geom) { geom[0] = c.geom[0]; geom[1] = c.geom[1]; }
  if (dist) *dist = c.dist;
  if (pos) for (int k = 0; k < 3; k++) pos[k] = c.pos[k];
  if (normal) for (int k = 0; k < 3; k++) normal[k] = c.frame[k];
  return 0;
}

// mj_contactForce 는 접촉 틀 성분(법선 · 접선 둘 · 비틀림 · 구름 둘)을 준다. 세계 틀 = 틀의 세 축(frame 0..8)에 앞 세 성분을 곱해 더한 것
int pp_world_contact_force(const pp_world* w, int i, double force[3], double* normal_force) {
  if (i < 0 || i >= w->d->ncon) return -1;
  const double* r = w->d->contact[i].frame;
  double f[6];
  mj_contactForce(&w->view, w->d, i, f);
  if (force) for (int k = 0; k < 3; k++) force[k] = f[0] * r[k] + f[1] * r[3 + k] + f[2] * r[6 + k];
  if (normal_force) *normal_force = f[0];
  return 0;
}

int pp_world_actuator_force(const pp_world* w, double* out) { return copy_out(out, w->d->actuator_force, (int)w->m->nu); }

int pp_world_bias(const pp_world* w, double* out) { return copy_out(out, w->d->qfrc_bias, (int)w->m->nv); }

int pp_world_set_dof_frictionloss(pp_world* w, int dof, double v) {
  if (dof < 0 || dof >= w->m->nv || !(v > 0)) return -1;
  // view 가 이 배열을 가리킨다(make_world): 다음 단계부터 이 값. 0 이 아닌 값끼리만 바꿔 구속 행 수는 그대로
  if (w->frictionloss[dof] == 0) return -1;
  w->frictionloss[dof] = v;
  return 0;
}

int pp_world_set_applied(pp_world* w, const double* qfrc) { return copy_out(w->d->qfrc_applied, qfrc, (int)w->m->nv); }

int pp_world_geom(const pp_world* w, int geom, double pos[3], double mat[9], double aabb[6], int* body) {
  const mjModel* m = w->m.get();
  if (geom < 0 || geom >= m->ngeom) return -1;
  if (pos) for (int k = 0; k < 3; k++) pos[k] = w->d->geom_xpos[3 * geom + k];
  if (mat) for (int k = 0; k < 9; k++) mat[k] = w->d->geom_xmat[9 * geom + k];
  if (aabb) for (int k = 0; k < 6; k++) aabb[k] = m->geom_aabb[6 * geom + k];
  if (body) *body = m->geom_bodyid[geom];
  return 0;
}

int pp_world_name(const pp_world* w, int kind, int id, char* buf, int len) {
  static const int types[] = {mjOBJ_BODY, mjOBJ_JOINT, mjOBJ_GEOM, mjOBJ_ACTUATOR};
  if (kind < 0 || kind > 3 || id < 0) return -1;
  const int n[] = {(int)w->m->nbody, (int)w->m->njnt, (int)w->m->ngeom, (int)w->m->nu};
  if (id >= n[kind]) return -1;
  const char* s = mj_id2name(w->m.get(), types[kind], id);
  if (!s) s = "";
  if (buf && len > 0) snprintf(buf, (size_t)len, "%s", s);
  return (int)strlen(s);
}

}  // extern "C"
