// 세계(world) 하나의 상태 · 작업 배열. 연속 메모리 한 덩어리를 오프셋으로 나눈다.
// 같은 배치(layout)로 CPU 경로와 GPU 경로(세계 = 블록) 모두 쓴다.
#pragma once
#include <cstddef>
#include "pamphys/model.h"
#include "mathx.h"

namespace pp {
namespace PP_NS {
using GModel = GModelT<real>;


struct Contact {
  real dist, pos[3], frame[9], includemargin, friction[5], solref[2], solreffriction[2], solimp[5], mu;
  int dim, geom[2], exclude, efc_address;
};

enum {
  CNSTR_EQUALITY = 0, CNSTR_FRICTION_DOF, CNSTR_FRICTION_TENDON, CNSTR_LIMIT_JOINT, CNSTR_LIMIT_TENDON,
  CNSTR_CONTACT_FRICTIONLESS, CNSTR_CONTACT_PYRAMIDAL, CNSTR_CONTACT_ELLIPTIC
};
enum { ST_SATISFIED = 0, ST_QUADRATIC, ST_LINEARNEG, ST_LINEARPOS, ST_CONE };

// 용량
struct Caps {
  int nefc;  // 구속 행 최대
  int ncon;  // 접촉 최대
};

// 세계 하나를 가리키는 포인터 묶음 (값 복사로 넘긴다)
struct W {
  // 상태 · 입력
  real *qpos, *qvel, *ctrl, *qacc, *qacc_warmstart, *qfrc_applied, *time;
  // 위치 단계
  real *xpos, *xquat, *xmat, *xipos, *xiquat, *ximat, *xanchor, *xaxis, *geom_xpos, *geom_xmat, *site_xpos,
      *site_xmat, *subtree_com, *cdof, *cinert, *crb, *M, *qLD, *qLDiagInv, *qH, *qHDiagInv, *qDeriv;
  // 속도 · 힘
  real *actuator_length, *actuator_velocity, *actuator_force, *cvel, *cdof_dot, *qfrc_bias, *qfrc_passive,
      *qfrc_actuator, *qfrc_smooth, *qacc_smooth, *qfrc_constraint;
  // 접촉 · 구속
  Contact* contact;
  int* cnt;  // [ncon, ne, nf, nl, nefc, nisland, solver_niter, warnings, overflow]
  int *efc_type, *efc_id, *efc_state;
  real *efc_J, *efc_pos, *efc_margin, *efc_frictionloss, *efc_diagA, *efc_KBIP, *efc_D, *efc_R, *efc_vel,
      *efc_aref, *efc_b, *efc_force;
  // 섬
  int *isl_i;   // nidof, island_nv[20], island_idofadr[20], island_ne/nf/nefc/iefcadr[20]...
  int *dof_island, *map_dof2idof, *map_idof2dof, *efc_island, *map_efc2iefc, *map_iefc2efc, *tree_island,
      *dsu, *efc_tree;
  // 풀이 작업
  real *s_dof;  // 여러 nv 벡터
  real *s_efc;  // 여러 nefc 벡터
  real *s_L, *s_Lcone, *s_J, *s_Mblk, *s_qld, *s_coneH, *s_quad, *s_ltj;
  int *s_Mcol, *s_Mnnz, *s_Madr, *s_iefc, *s_oldstate, *s_dofs, *s_efcs, *s_state;
  real* s_tmp;   // 범용 32*nv (구속 Jacobian 작업)
  real* s_body;  // 12*nbody (RNE)
  // 충돌 작업
  char* s_col;   // kColBytes (좁은 단계: GJK/EPA 다면체 등)
  real* s_colr;  // 넓은 단계 실수 (몸체 상자 6*nbody + SAP 끝점 값 2*nbody)
  int* s_coli;   // 넓은 단계 정수 (col_isize)
};

// 섬 정수 배열 안 위치
// isl_i = [nidof, 그 뒤 필드별 ntree 칸: nv, idofadr, ne, nf, nefc, iefcadr, niter]
enum { ISL_NV = 0, ISL_IDOFADR, ISL_NE, ISL_NF, ISL_NEFC, ISL_IEFCADR, ISL_NITER, ISL_NFIELD };
#define ISL(m, f, k) (1 + (f) * (m).ntree + (k))
enum { C_NCON = 0, C_NE, C_NF, C_NL, C_NEFC, C_NISLAND, C_NITER, C_WARN, C_OVERFLOW, C_SIZE };

constexpr int kDofVecs = 16;  // s_dof 안의 nv 벡터 수
constexpr int kEfcVecs = 12;  // s_efc 안의 nefc 벡터 수
// 좁은 단계 작업 공간 (세계마다): CcdScratch 크기 (FP32 40 068, FP64 65 536 바이트, collide_gjk.h 의 static_assert 가 지킨다)
constexpr int kColBytes = sizeof(real) == 4 ? 40 * 1024 : 64 * 1024;

// 넓은 단계 정수 작업 크기: 몸체 쌍 2*(2*nb*nb) + SAP 끝점 2*nb + 활성 nb + 몸체 번호 nb + 몸체 쌍 하나의 geom 쌍 2*kColCand
// (bind 는 장치 포인터 모델로도 불리므로 크기만 쓴다)
constexpr int kColCand = 256;
PP_HD size_t col_isize(const GModel& m) {
  size_t nb = m.nbody;
  return 4 * nb * nb + 4 * nb + 2 * kColCand;
}

// 포인터를 base 에서 차례로 잡는다. 세계 하나의 바이트 수를 돌려준다 (base=null 이면 세기만).
// col 을 주면 s_col 은 그 자리를 쓰고 세계 안에 잡지 않는다 (GPU 지역 메모리 세계: 충돌 작업 공간만 전역에)
PP_HD size_t bind(W& w, char* base, const GModel& m, const Caps& c, char* col = nullptr) {
  size_t o = 0;
  auto D = [&](real*& p, size_t n) { p = (real*)(base + o); o += (sizeof(real) * n + 7) / 8 * 8; };
  auto I = [&](int*& p, size_t n) { p = (int*)(base + o); o += 8 * ((4 * n + 7) / 8); };
  size_t nv = m.nv, nb = m.nbody, nj = m.njnt, ng = m.ngeom, ns = m.nsite, nu = m.nu, nC = m.nC;
  size_t ne = c.nefc, nc = c.ncon;
  D(w.time, 1); D(w.qpos, m.nq); D(w.qvel, nv); D(w.ctrl, nu); D(w.qacc, nv); D(w.qacc_warmstart, nv);
  D(w.qfrc_applied, nv);
  D(w.xpos, 3 * nb); D(w.xquat, 4 * nb); D(w.xmat, 9 * nb); D(w.xipos, 3 * nb); D(w.xiquat, 4 * nb);
  D(w.ximat, 9 * nb); D(w.xanchor, 3 * nj); D(w.xaxis, 3 * nj); D(w.geom_xpos, 3 * ng); D(w.geom_xmat, 9 * ng);
  D(w.site_xpos, 3 * ns); D(w.site_xmat, 9 * ns); D(w.subtree_com, 3 * nb); D(w.cdof, 6 * nv);
  D(w.cinert, 10 * nb); D(w.crb, 10 * nb); D(w.M, nC); D(w.qLD, nC); D(w.qLDiagInv, nv); D(w.qH, nC);
  D(w.qHDiagInv, nv); D(w.qDeriv, nv);
  D(w.actuator_length, nu); D(w.actuator_velocity, nu); D(w.actuator_force, nu); D(w.cvel, 6 * nb);
  D(w.cdof_dot, 6 * nv); D(w.qfrc_bias, nv); D(w.qfrc_passive, nv); D(w.qfrc_actuator, nv);
  D(w.qfrc_smooth, nv); D(w.qacc_smooth, nv); D(w.qfrc_constraint, nv);
  { real* p; D(p, (sizeof(Contact) * nc + sizeof(real) - 1) / sizeof(real)); w.contact = (Contact*)p; }
  I(w.cnt, C_SIZE);
  I(w.efc_type, ne); I(w.efc_id, ne); I(w.efc_state, ne);
  D(w.efc_J, ne * nv); D(w.efc_pos, ne); D(w.efc_margin, ne); D(w.efc_frictionloss, ne); D(w.efc_diagA, ne);
  D(w.efc_KBIP, 4 * ne); D(w.efc_D, ne); D(w.efc_R, ne); D(w.efc_vel, ne); D(w.efc_aref, ne); D(w.efc_b, ne);
  D(w.efc_force, ne);
  I(w.isl_i, 1 + ISL_NFIELD * m.ntree); I(w.dof_island, nv); I(w.map_dof2idof, nv); I(w.map_idof2dof, nv);
  I(w.efc_island, ne); I(w.map_efc2iefc, ne); I(w.map_iefc2efc, ne); I(w.tree_island, m.ntree);
  I(w.dsu, m.ntree); I(w.efc_tree, ne);
  D(w.s_dof, kDofVecs * nv); D(w.s_efc, kEfcVecs * ne); D(w.s_L, nv * nv); D(w.s_Lcone, nv * nv);
  D(w.s_J, ne * nv); D(w.s_Mblk, nC); D(w.s_qld, nC); D(w.s_coneH, 36 * nc); D(w.s_quad, 3 * ne + 8);
  D(w.s_ltj, 6 * nv); D(w.s_tmp, 32 * nv); D(w.s_body, 12 * nb);
  I(w.s_Mcol, nC); I(w.s_Mnnz, nv); I(w.s_Madr, nv); I(w.s_iefc, ne); I(w.s_oldstate, ne); I(w.s_dofs, nv);
  I(w.s_efcs, ne); I(w.s_state, ne);
  if (col) w.s_col = col;
  else { real* p; D(p, (kColBytes + sizeof(real) - 1) / sizeof(real)); w.s_col = (char*)p; }
  D(w.s_colr, 8 * nb); I(w.s_coli, col_isize(m));
  return o;
}

}  // namespace PP_NS
}  // namespace pp
