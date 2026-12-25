// 호스트: mjModel → GModel (포인터는 mjModel 배열을 그대로 가리킨다), CPU 경로, 이름으로 배열 읽기.
#include <cstring>
#define PP_REAL double
#define PP_NS d64
#include <stdexcept>
#include "pamphys/pamphys.h"
#include "engine.h"
#include "fields.h"

namespace pp {
using namespace d64;

HostModel::HostModel(const mjModel* m) : m_(m) {
  GModel& g = g_;
  g.nq = m->nq; g.nv = m->nv; g.nu = m->nu; g.nbody = m->nbody; g.njnt = m->njnt; g.ngeom = m->ngeom;
  g.nsite = m->nsite; g.ncam = m->ncam; g.nmesh = m->nmesh; g.ntree = m->ntree; g.nC = m->nC; g.nD = m->nD;
  g.npolygonmax = m->npolygonmax; g.nmeshdegmax = m->nmeshdegmax;
  g.timestep = m->opt.timestep; g.impratio = m->opt.impratio; g.tolerance = m->opt.tolerance;
  g.ls_tolerance = m->opt.ls_tolerance; g.ccd_tolerance = m->opt.ccd_tolerance;
  for (int k = 0; k < 3; k++) g.gravity[k] = m->opt.gravity[k];
  g.integrator = m->opt.integrator; g.cone = m->opt.cone; g.iterations = m->opt.iterations;
  g.ls_iterations = m->opt.ls_iterations; g.ccd_iterations = m->opt.ccd_iterations;
  g.disableflags = m->opt.disableflags; g.enableflags = m->opt.enableflags;
  g.meaninertia = m->stat.meaninertia;
  // 지원 범위 확인
  if (m->opt.integrator != mjINT_EULER && m->opt.integrator != mjINT_IMPLICITFAST)
    throw std::runtime_error("integrator: Euler 와 implicitfast 만 지원");
  if (m->opt.solver != mjSOL_NEWTON) throw std::runtime_error("solver: Newton 만 지원");
  if (m->opt.noslip_iterations) throw std::runtime_error("noslip 미지원");
  if (m->neq || m->ntendon || m->nflex || m->npair || m->na || m->nmocap)
    throw std::runtime_error("equality/tendon/flex/pair/act/mocap 미지원");
  if (m->opt.enableflags & (mjENBL_SLEEP | mjENBL_OVERRIDE | mjENBL_DIAGEXACT | mjENBL_SPECULATIVE))
    throw std::runtime_error("sleep/override/diagexact/speculative 미지원");
  if (m->opt.disableflags & mjDSBL_NATIVECCD) throw std::runtime_error("nativeccd 끄기 미지원");
  if (m->opt.disableactuator) throw std::runtime_error("구동기 묶음 끄기 미지원");
  if (m->flg_surfacevel || m->nhistory) throw std::runtime_error("surfacevel/delay 미지원");
  for (int i = 0; i < m->ngeom; i++) {
    if (m->geom_adhesion[i]) throw std::runtime_error("adhesion 미지원");
    if ((m->geom_type[i] == mjGEOM_HFIELD || m->geom_type[i] == mjGEOM_SDF) && (m->geom_contype[i] || m->geom_conaffinity[i]))
      throw std::runtime_error("hfield/sdf 충돌 미지원");
  }
  for (int i = 0; i < m->nv * mjNPOLY; i++)
    if (m->dof_dampingpoly[i]) throw std::runtime_error("dampingpoly 미지원");
  if (m->opt.density || m->opt.viscosity) throw std::runtime_error("유체 힘 미지원");
  for (int i = 0; i < m->nu; i++) {
    if (m->actuator_trntype[i] != mjTRN_JOINT || m->actuator_dyntype[i] != mjDYN_NONE ||
        m->actuator_gaintype[i] != mjGAIN_FIXED || (m->actuator_biastype[i] != mjBIAS_NONE && m->actuator_biastype[i] != mjBIAS_AFFINE))
      throw std::runtime_error("구동기: 관절 전달 · gain 고정 · bias affine 만 지원");
    int j = m->actuator_trnid[2 * i];
    if (m->jnt_type[j] != mjJNT_HINGE && m->jnt_type[j] != mjJNT_SLIDE) throw std::runtime_error("구동기 관절: hinge/slide 만");
    if (m->actuator_damping[i] || m->actuator_armature[i]) throw std::runtime_error("구동기 damping/armature 미지원");
  }
  for (int j = 0; j < m->njnt; j++)
    if (m->jnt_actfrclimited[j] || m->jnt_springyield[j] || m->jnt_stiffnesspoly[mjNPOLY * j] || m->jnt_stiffnesspoly[mjNPOLY * j + 1])
      throw std::runtime_error("actuatorfrcrange/springyield/stiffnesspoly 미지원");
  for (int j = 0; j < m->njnt; j++)
    if (m->jnt_type[j] == mjJNT_BALL || (m->jnt_type[j] == mjJNT_FREE && m->jnt_stiffness[j]))
      throw std::runtime_error("ball 관절 · free 스프링 미지원");
  for (int i = 0; i < m->nbody; i++)
    if (m->body_gravcomp[i]) throw std::runtime_error("gravcomp 미지원");
#define P(f) g.f = m->f;
  P(qpos0) P(qpos_spring)
  P(body_parentid) P(body_rootid) P(body_weldid) P(body_jntnum) P(body_jntadr) P(body_dofnum) P(body_dofadr)
  P(body_treeid) P(body_geomnum) P(body_geomadr) P(body_contype) P(body_conaffinity) P(body_simple)
  P(body_sameframe) P(body_pos) P(body_quat) P(body_ipos) P(body_iquat) P(body_mass) P(body_subtreemass)
  P(body_inertia) P(body_invweight0) P(body_margin)
  P(jnt_type) P(jnt_qposadr) P(jnt_dofadr) P(jnt_bodyid) P(jnt_limited) P(jnt_solref) P(jnt_solimp) P(jnt_pos)
  P(jnt_axis) P(jnt_stiffness) P(jnt_range) P(jnt_margin)
  P(dof_bodyid) P(dof_jntid) P(dof_parentid) P(dof_treeid) P(dof_simplenum) P(dof_solref) P(dof_solimp)
  P(dof_frictionloss) P(dof_armature) P(dof_damping) P(dof_invweight0) P(dof_M0)
  P(tree_dofadr) P(tree_dofnum) P(M_rownnz) P(M_rowadr) P(M_colind)
  P(geom_type) P(geom_contype) P(geom_conaffinity) P(geom_condim) P(geom_bodyid) P(geom_dataid) P(geom_priority)
  P(geom_sameframe) P(geom_solmix) P(geom_solref) P(geom_solimp) P(geom_size) P(geom_aabb) P(geom_rbound)
  P(geom_pos) P(geom_quat) P(geom_friction) P(geom_margin) P(geom_gap)
  P(site_bodyid) P(site_sameframe) P(site_pos) P(site_quat)
  P(mesh_vertadr) P(mesh_vertnum) P(mesh_graphadr) P(mesh_extrema) P(mesh_graph) P(mesh_polynum) P(mesh_polyadr)
  P(mesh_polyvertadr) P(mesh_polyvertnum) P(mesh_polyvert) P(mesh_polymapadr) P(mesh_polymapnum) P(mesh_polymap)
  P(mesh_vert) P(mesh_polynormal)
  P(actuator_trnid) P(actuator_biastype) P(actuator_gaintype) P(actuator_dyntype) P(actuator_trntype)
  P(actuator_ctrllimited) P(actuator_forcelimited) P(actuator_gainprm) P(actuator_biasprm) P(actuator_ctrlrange)
  P(actuator_forcerange) P(actuator_gear)
#undef P
  g.nexclude = m->nexclude;
  g.exclude_signature = m->exclude_signature;
}

// ------------------------------------------------------------------ CPU 경로
struct CpuWorld::Impl {
  W w;
  Caps cap;
};

static Caps default_caps(const GModel& g, int nefc, int ncon) {
  Caps c;
  c.ncon = ncon;
  c.nefc = nefc > 0 ? nefc : g.nv + 2 * g.njnt + 6 * ncon;
  return c;
}

CpuWorld::CpuWorld(const HostModel& hm, int nefc, int ncon) : hm_(hm), impl_(std::make_shared<Impl>()) {
  impl_->cap = default_caps(hm.g(), nefc, ncon);
  size_t n = bind(impl_->w, nullptr, hm.g(), impl_->cap);
  buf_.assign(n / 8 + 1, 0.0);
  bind(impl_->w, (char*)buf_.data(), hm.g(), impl_->cap);
  reset();
}
void CpuWorld::reset() {
  std::fill(buf_.begin(), buf_.end(), 0.0);
  reset_state(hm_.g(), impl_->w);
}
void CpuWorld::step(int n) { for (int i = 0; i < n; i++) pp::step(hm_.g(), impl_->w, impl_->cap); }
void CpuWorld::forward() { pp::forward(hm_.g(), impl_->w, impl_->cap); }
double* CpuWorld::qpos() { return impl_->w.qpos; }
double* CpuWorld::qvel() { return impl_->w.qvel; }
double* CpuWorld::ctrl() { return impl_->w.ctrl; }
std::vector<double> CpuWorld::get(const std::string& name) const { return field(hm_.g(), impl_->w, name); }
std::vector<int> CpuWorld::counts() const { return std::vector<int>(impl_->w.cnt, impl_->w.cnt + C_SIZE); }

}  // namespace pp
