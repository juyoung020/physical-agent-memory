// 엔진이 읽는 모델 (MuJoCo mjModel 의 필요한 배열만). 호스트에서 mj_loadXML 로 컴파일한 mjModel 을
// 그대로 옮긴다. 같은 구조체를 호스트 포인터(CPU 경로)와 장치 포인터(GPU 경로)로 쓴다.
#pragma once
#include <cstddef>

namespace pp {

template <class R>
struct GModelT {
  // 크기
  int nq, nv, nu, nbody, njnt, ngeom, nsite, ncam, nmesh, ntree, nC, nD;
  int npolygonmax, nmeshdegmax;
  // 선택 사항
  R timestep, impratio, tolerance, ls_tolerance, ccd_tolerance;
  R gravity[3];
  int integrator, cone, iterations, ls_iterations, ccd_iterations;
  int disableflags, enableflags;
  R meaninertia;

  const R* qpos0;
  const R* qpos_spring;
  // body
  const int *body_parentid, *body_rootid, *body_weldid, *body_jntnum, *body_jntadr, *body_dofnum,
      *body_dofadr, *body_treeid, *body_geomnum, *body_geomadr, *body_contype, *body_conaffinity;
  const unsigned char *body_simple, *body_sameframe;
  const R *body_pos, *body_quat, *body_ipos, *body_iquat, *body_mass, *body_subtreemass,
      *body_inertia, *body_invweight0, *body_margin;
  // joint
  const int *jnt_type, *jnt_qposadr, *jnt_dofadr, *jnt_bodyid;
  const bool* jnt_limited;
  const R *jnt_solref, *jnt_solimp, *jnt_pos, *jnt_axis, *jnt_stiffness, *jnt_range, *jnt_margin;
  // dof
  const int *dof_bodyid, *dof_jntid, *dof_parentid, *dof_treeid, *dof_simplenum;
  const R *dof_solref, *dof_solimp, *dof_frictionloss, *dof_armature, *dof_damping,
      *dof_invweight0, *dof_M0;
  // tree
  const int *tree_dofadr, *tree_dofnum;
  // M 희소 구조 (하삼각)
  const int *M_rownnz, *M_rowadr, *M_colind;
  // geom
  const int *geom_type, *geom_contype, *geom_conaffinity, *geom_condim, *geom_bodyid, *geom_dataid,
      *geom_priority;
  const unsigned char* geom_sameframe;
  const R *geom_solmix, *geom_solref, *geom_solimp, *geom_size, *geom_aabb, *geom_rbound,
      *geom_pos, *geom_quat, *geom_friction, *geom_margin, *geom_gap;
  // site
  const int* site_bodyid;
  const unsigned char* site_sameframe;
  const R *site_pos, *site_quat;
  // mesh
  const int *mesh_vertadr, *mesh_vertnum, *mesh_graphadr, *mesh_extrema, *mesh_graph, *mesh_polynum,
      *mesh_polyadr, *mesh_polyvertadr, *mesh_polyvertnum, *mesh_polyvert, *mesh_polymapadr,
      *mesh_polymapnum, *mesh_polymap;
  const float* mesh_vert;
  const R* mesh_polynormal;
  // actuator (관절 전달, gain 고정 + bias affine)
  const int *actuator_trnid, *actuator_biastype, *actuator_gaintype, *actuator_dyntype,
      *actuator_trntype;
  const bool *actuator_ctrllimited, *actuator_forcelimited;
  const R *actuator_gainprm, *actuator_biasprm, *actuator_ctrlrange, *actuator_forcerange,
      *actuator_gear;
  // 충돌 제외 (body1<<16 | body2), 정렬
  int nexclude;
  const int* exclude_signature;
};

}  // namespace pp
