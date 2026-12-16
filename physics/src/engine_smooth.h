// 매끄러운 동역학: 운동학, CoM 관성, CRB, M 분해, RNE, 전달, 수동 힘 (MuJoCo engine_core_smooth.c ·
// engine_passive.c 순서 그대로, 수면 없음). 호스트 · 장치 공용, 세계 하나를 스레드 하나가 계산.
#pragma once
#include "world.h"

namespace pp {
namespace PP_NS {

enum { JNT_FREE = 0, JNT_BALL, JNT_SLIDE, JNT_HINGE };
enum { SF_NONE = 0, SF_BODY, SF_INERTIA, SF_BODYROT, SF_INERTIAROT };
enum {
  DSBL_CONSTRAINT = 1 << 0, DSBL_EQUALITY = 1 << 1, DSBL_FRICTIONLOSS = 1 << 2, DSBL_LIMIT = 1 << 3,
  DSBL_CONTACT = 1 << 4, DSBL_SPRING = 1 << 5, DSBL_DAMPER = 1 << 6, DSBL_GRAVITY = 1 << 7,
  DSBL_CLAMPCTRL = 1 << 8, DSBL_WARMSTART = 1 << 9, DSBL_FILTERPARENT = 1 << 10, DSBL_ACTUATION = 1 << 11,
  DSBL_REFSAFE = 1 << 12, DSBL_MIDPHASE = 1 << 14, DSBL_EULERDAMP = 1 << 15, DSBL_AUTORESET = 1 << 16,
  DSBL_NATIVECCD = 1 << 17, DSBL_ISLAND = 1 << 18, DSBL_MULTICCD = 1 << 19
};
PP_HD bool disabled(const GModel& m, int f) { return (m.disableflags & f) != 0; }

// mj_local2GlobalQuat
PP_HD void local2global(const W& d, real* xpos, real* xquat, real* xmat, const real* pos,
                        const real* quat, int body, int sf) {
  if (sf == SF_BODY) copy3(xpos, d.xpos + 3 * body);
  else if (sf == SF_INERTIA) copy3(xpos, d.xipos + 3 * body);
  else { mulmatvec3(xpos, d.xmat + 9 * body, pos); addto3(xpos, d.xpos + 3 * body); }
  if (sf == SF_NONE) {
    real q[4];
    mulquat(q, d.xquat + 4 * body, quat);
    if (xquat) copy4(xquat, q);
    quat2mat(xmat, q);
  } else if (sf == SF_BODY || sf == SF_BODYROT) {
    if (xquat) copy4(xquat, d.xquat + 4 * body);
    copy9(xmat, d.xmat + 9 * body);
  } else {
    if (xquat) copy4(xquat, d.xiquat + 4 * body);
    copy9(xmat, d.ximat + 9 * body);
  }
}

PP_HD void kinematics_bodies(const GModel& m, W& d) {
  d.xpos[0] = d.xpos[1] = d.xpos[2] = 0;
  d.xquat[0] = 1; d.xquat[1] = d.xquat[2] = d.xquat[3] = 0;
  d.xipos[0] = d.xipos[1] = d.xipos[2] = 0;
  d.xiquat[0] = 1; d.xiquat[1] = d.xiquat[2] = d.xiquat[3] = 0;
  for (int k = 0; k < 9; k++) d.xmat[k] = d.ximat[k] = (k % 4 == 0) ? 1 : 0;
  for (int i = 1; i < m.nbody; i++) {
    real xpos[3], xquat[4];
    int ja = m.body_jntadr[i], jn = m.body_jntnum[i];
    if (jn == 1 && m.jnt_type[ja] == JNT_FREE) {
      int q = m.jnt_qposadr[ja];
      copy3(xpos, d.qpos + q);
      copy4(xquat, d.qpos + q + 3);
      normalize4(xquat);
      copy3(d.xanchor + 3 * ja, xpos);
      copy3(d.xaxis + 3 * ja, m.jnt_axis + 3 * ja);
    } else {
      int pid = m.body_parentid[i];
      const real *bp = m.body_pos + 3 * i, *bq = m.body_quat + 4 * i;
      if (pid) {
        mulmatvec3(xpos, d.xmat + 9 * pid, bp);
        addto3(xpos, d.xpos + 3 * pid);
        mulquat(xquat, d.xquat + 4 * pid, bq);
      } else { copy3(xpos, bp); copy4(xquat, bq); }
      for (int jj = 0; jj < jn; jj++) {
        int j = ja + jj, qa = m.jnt_qposadr[j], jt = m.jnt_type[j];
        real xaxis[3], xanchor[3];
        rotvecquat(xaxis, m.jnt_axis + 3 * j, xquat);
        rotvecquat(xanchor, m.jnt_pos + 3 * j, xquat);
        addto3(xanchor, xpos);
        if (jt == JNT_SLIDE) {
          addtoscl3(xpos, xaxis, d.qpos[qa] - m.qpos0[qa]);
        } else if (jt == JNT_BALL || jt == JNT_HINGE) {
          real qloc[4];
          if (jt == JNT_BALL) { copy4(qloc, d.qpos + qa); normalize4(qloc); }
          else axisangle2quat(qloc, m.jnt_axis + 3 * j, d.qpos[qa] - m.qpos0[qa]);
          mulquat(xquat, xquat, qloc);
          real v[3];
          rotvecquat(v, m.jnt_pos + 3 * j, xquat);
          sub3(xpos, xanchor, v);
        }
        copy3(d.xanchor + 3 * j, xanchor);
        copy3(d.xaxis + 3 * j, xaxis);
      }
    }
    normalize4(xquat);
    copy4(d.xquat + 4 * i, xquat);
    copy3(d.xpos + 3 * i, xpos);
    quat2mat(d.xmat + 9 * i, xquat);
  }
}

// geom 하나 / site 하나의 전역 자세 (몸체 운동학 뒤)
PP_HD void kinematics_geom(const GModel& m, W& d, int g) {
  local2global(d, d.geom_xpos + 3 * g, nullptr, d.geom_xmat + 9 * g, m.geom_pos + 3 * g, m.geom_quat + 4 * g,
               m.geom_bodyid[g], m.geom_sameframe[g]);
}
PP_HD void kinematics_site(const GModel& m, W& d, int s) {
  local2global(d, d.site_xpos + 3 * s, nullptr, d.site_xmat + 9 * s, m.site_pos + 3 * s, m.site_quat + 4 * s,
               m.site_bodyid[s], m.site_sameframe[s]);
}

PP_HD void kinematics(const GModel& m, W& d) {
  kinematics_bodies(m, d);
  for (int i = 1; i < m.nbody; i++)
    local2global(d, d.xipos + 3 * i, d.xiquat + 4 * i, d.ximat + 9 * i, m.body_ipos + 3 * i, m.body_iquat + 4 * i,
                 i, m.body_sameframe[i]);
  for (int g = 0; g < m.ngeom; g++)
    local2global(d, d.geom_xpos + 3 * g, nullptr, d.geom_xmat + 9 * g, m.geom_pos + 3 * g, m.geom_quat + 4 * g,
                 m.geom_bodyid[g], m.geom_sameframe[g]);
  for (int s = 0; s < m.nsite; s++)
    local2global(d, d.site_xpos + 3 * s, nullptr, d.site_xmat + 9 * s, m.site_pos + 3 * s, m.site_quat + 4 * s,
                 m.site_bodyid[s], m.site_sameframe[s]);
}

PP_HD void dofcom(real* res, const real* axis, const real* offset) {
  if (offset) { copy3(res, axis); cross(res + 3, axis, offset); }
  else { res[0] = res[1] = res[2] = 0; copy3(res + 3, axis); }
}

PP_HD void compos(const GModel& m, W& d) {
  int nb = m.nbody;
  for (int i = 0; i < nb; i++)
    for (int k = 0; k < 3; k++) d.subtree_com[3 * i + k] = d.xipos[3 * i + k] * m.body_mass[i];
  for (int i = nb - 1; i > 0; i--) addto3(d.subtree_com + 3 * m.body_parentid[i], d.subtree_com + 3 * i);
  for (int i = 0; i < nb; i++) {
    if (m.body_subtreemass[i] < kMinVal) copy3(d.subtree_com + 3 * i, d.xipos + 3 * i);
    else {
      real s = real(1) / m.body_subtreemass[i];
      for (int k = 0; k < 3; k++) d.subtree_com[3 * i + k] *= s;
    }
  }
  for (int k = 0; k < 10; k++) d.cinert[k] = 0;
  for (int i = 1; i < nb; i++) {
    real off[3];
    sub3(off, d.xipos + 3 * i, d.subtree_com + 3 * m.body_rootid[i]);
    inertcom(d.cinert + 10 * i, m.body_inertia + 3 * i, d.ximat + 9 * i, off, m.body_mass[i]);
  }
  for (int i = 1; i < nb; i++) {
    int jn = m.body_jntnum[i];
    if (!jn) continue;
    for (int j = m.body_jntadr[i]; j < m.body_jntadr[i] + jn; j++) {
      int da = 6 * m.jnt_dofadr[j];
      real off[3], axis[3];
      sub3(off, d.subtree_com + 3 * m.body_rootid[i], d.xanchor + 3 * j);
      int t = m.jnt_type[j], skip = 0;
      if (t == JNT_FREE) {
        for (int k = 0; k < 18; k++) d.cdof[da + k] = 0;
        d.cdof[da + 3] = d.cdof[da + 10] = d.cdof[da + 17] = 1;
        skip = 18;
      }
      if (t == JNT_FREE || t == JNT_BALL) {
        for (int k = 0; k < 3; k++) {
          axis[0] = d.xmat[9 * i + k]; axis[1] = d.xmat[9 * i + k + 3]; axis[2] = d.xmat[9 * i + k + 6];
          dofcom(d.cdof + da + skip + 6 * k, axis, off);
        }
      } else if (t == JNT_SLIDE) dofcom(d.cdof + da, d.xaxis + 3 * j, nullptr);
      else dofcom(d.cdof + da, d.xaxis + 3 * j, off);
    }
  }
}

PP_HD void crb(const GModel& m, W& d) {
  for (int k = 0; k < 10 * m.nbody; k++) d.crb[k] = d.cinert[k];
  for (int i = m.nbody - 1; i >= 0; i--) {
    int p = m.body_parentid[i];
    if (p > 0) for (int k = 0; k < 10; k++) d.crb[10 * p + k] += d.crb[10 * i + k];
  }
  for (int k = 0; k < m.nC; k++) d.M[k] = 0;
  for (int i = 0; i < m.nv; i++) {
    int adr = m.M_rowadr[i];
    if (m.dof_simplenum[i]) { d.M[adr] = m.dof_M0[i]; continue; }
    int ma = adr + m.M_rownnz[i] - 1;
    d.M[ma] = m.dof_armature[i];
    real buf[6];
    mulinertvec(buf, d.crb + 10 * m.dof_bodyid[i], d.cdof + 6 * i);
    for (int j = i; j >= 0; j = m.dof_parentid[j]) d.M[ma--] += dot6(d.cdof + 6 * j, buf);
  }
}

// mj_factorI: 희소 L'DL. 고정한 피벗이 있으면 그 dof
PP_HD int factor_i(const int* rownnz, const int* rowadr, const int* colind, real* mat, real* diaginv, int nv) {
  int clamped = -1;
  for (int k = nv - 1; k >= 0; k--) {
    int start = rowadr[k], diag = rownnz[k] - 1, end = start + diag;
    if (mat[end] < kMinVal) { mat[end] = kMinVal; if (clamped < 0) clamped = k; }
    real inv = 1 / mat[end];
    diaginv[k] = inv;
    for (int adr = end - 1; adr >= start; adr--) {
      int i = colind[adr];
      real s = -mat[adr] * inv;
      real* ri = mat + rowadr[i];
      for (int t = 0; t < rownnz[i]; t++) ri[t] += mat[start + t] * s;
    }
    for (int t = 0; t < diag; t++) mat[start + t] *= inv;
  }
  return clamped;
}

// mj_solveLD (벡터 하나)
PP_HD void solve_ld(real* x, const real* ld, const real* dinv, int nv, const int* rownnz, const int* rowadr,
                    const int* colind) {
  for (int i = nv - 1; i >= 0; i--) {
    if (rownnz[i] == 1) continue;
    real xi = x[i];
    if (xi != 0) {
      int st = rowadr[i], en = st + rownnz[i] - 1;
      for (int a = st; a < en; a++) x[colind[a]] -= ld[a] * xi;
    }
  }
  for (int i = 0; i < nv; i++) x[i] *= dinv[i];
  for (int i = 0; i < nv; i++) {
    if (rownnz[i] == 1) continue;
    int dn = rownnz[i] - 1;
    if (dn > 0) {
      int a = rowadr[i];
      x[i] -= dotsparse(ld + a, x, dn, colind + a);
    }
  }
}

PP_HD void factor_m(const GModel& m, W& d) {
  for (int k = 0; k < m.nC; k++) d.qLD[k] = d.M[k];
  if (factor_i(m.M_rownnz, m.M_rowadr, m.M_colind, d.qLD, d.qLDiagInv, m.nv) >= 0) d.cnt[C_WARN]++;
}

// mj_jac (조밀 3 x nv)
PP_HD void jac(const GModel& m, const W& d, real* jacp, real* jacr, const real* point, int body) {
  int nv = m.nv;
  real off[3] = {0, 0, 0};
  if (jacp) { for (int k = 0; k < 3 * nv; k++) jacp[k] = 0; sub3(off, point, d.subtree_com + 3 * m.body_rootid[body]); }
  if (jacr) for (int k = 0; k < 3 * nv; k++) jacr[k] = 0;
  int b = m.body_weldid[body];
  if (m.body_dofnum[b] == 0) return;
  for (int i = m.body_dofadr[b] + m.body_dofnum[b] - 1; i >= 0; i = m.dof_parentid[i]) {
    const real* cd = d.cdof + 6 * i;
    if (jacr) { jacr[i] = cd[0]; jacr[i + nv] = cd[1]; jacr[i + 2 * nv] = cd[2]; }
    if (jacp) {
      real t[3];
      cross(t, cd, off);
      jacp[i] = cd[3] + t[0]; jacp[i + nv] = cd[4] + t[1]; jacp[i + 2 * nv] = cd[5] + t[2];
    }
  }
}

// mju_mulDofVec
PP_HD void muldofvec(real* r, const real* dof, const real* vec, int n) {
  for (int k = 0; k < 6; k++) r[k] = 0;
  if (n == 1) { for (int k = 0; k < 6; k++) r[k] = dof[k] * vec[0]; }
  else if (n > 1) {
    for (int j = 0; j < n; j++) {
      real t = vec[j];
      if (t != 0) for (int k = 0; k < 6; k++) r[k] += dof[6 * j + k] * t;
    }
  }
}

PP_HD void comvel(const GModel& m, W& d) {
  for (int k = 0; k < 6; k++) d.cvel[k] = 0;
  for (int i = 1; i < m.nbody; i++) {
    real cvel[6], cdd[36], t[6];
    for (int k = 0; k < 6; k++) cvel[k] = d.cvel[6 * m.body_parentid[i] + k];
    int dn = m.body_dofnum[i], bda = m.body_dofadr[i];
    for (int j = 0; j < dn;) {
      int jt = m.jnt_type[m.dof_jntid[bda + j]];
      if (jt == JNT_FREE) {
        for (int k = 0; k < 18; k++) cdd[k] = 0;
        muldofvec(t, d.cdof + 6 * bda, d.qvel + bda, 3);
        for (int k = 0; k < 6; k++) cvel[k] += t[k];
        j += 3;
      }
      if (jt == JNT_FREE || jt == JNT_BALL) {
        for (int k = 0; k < 3; k++) crossmotion(cdd + 6 * (j + k), cvel, d.cdof + 6 * (bda + j + k));
        muldofvec(t, d.cdof + 6 * (bda + j), d.qvel + bda + j, 3);
        for (int k = 0; k < 6; k++) cvel[k] += t[k];
        j += 3;
      } else {
        crossmotion(cdd + 6 * j, cvel, d.cdof + 6 * (bda + j));
        muldofvec(t, d.cdof + 6 * (bda + j), d.qvel + bda + j, 1);
        for (int k = 0; k < 6; k++) cvel[k] += t[k];
        j += 1;
      }
    }
    for (int k = 0; k < 6; k++) d.cvel[6 * i + k] = cvel[k];
    for (int k = 0; k < 6 * dn; k++) d.cdof_dot[6 * bda + k] = cdd[k];
  }
}

// mj_rne (가속도 없이) → qfrc_bias. 작업 공간: s_tmp 아님, 별도 6*nbody*2 가 필요해 s_efc 를 쓰지 않도록 호출자가 준다
PP_HD void rne_bias(const GModel& m, W& d, real* cacc, real* cfrc) {
  int nb = m.nbody;
  for (int k = 0; k < 6; k++) cacc[k] = 0;
  if (!disabled(m, DSBL_GRAVITY)) for (int k = 0; k < 3; k++) cacc[3 + k] = m.gravity[k] * -1;
  for (int i = 1; i < nb; i++) {
    int bda = m.body_dofadr[i];
    real t[6], t1[6], f[6];
    muldofvec(t, bda >= 0 ? d.cdof_dot + 6 * bda : nullptr, bda >= 0 ? d.qvel + bda : nullptr, m.body_dofnum[i]);
    int p = m.body_parentid[i];
    for (int k = 0; k < 6; k++) cacc[6 * i + k] = cacc[6 * p + k] + t[k];
    mulinertvec(f, d.cinert + 10 * i, cacc + 6 * i);
    mulinertvec(t, d.cinert + 10 * i, d.cvel + 6 * i);
    crossforce(t1, d.cvel + 6 * i, t);
    for (int k = 0; k < 6; k++) cfrc[6 * i + k] = f[k] + t1[k];
  }
  for (int k = 0; k < 6; k++) cfrc[k] = 0;
  for (int i = nb - 1; i > 0; i--) {
    int j = m.body_parentid[i];
    if (j) for (int k = 0; k < 6; k++) cfrc[6 * j + k] += cfrc[6 * i + k];
  }
  for (int v = 0; v < m.nv; v++) d.qfrc_bias[v] = dot6(d.cdof + 6 * v, cfrc + 6 * m.dof_bodyid[v]);
}

PP_HD void transmission(const GModel& m, W& d) {
  for (int i = 0; i < m.nu; i++)
    d.actuator_length[i] = d.qpos[m.jnt_qposadr[m.actuator_trnid[2 * i]]] * m.actuator_gear[6 * i];
}

PP_HD void actuator_velocity(const GModel& m, W& d) {
  for (int i = 0; i < m.nu; i++)
    d.actuator_velocity[i] = 0 + m.actuator_gear[6 * i] * d.qvel[m.jnt_dofadr[m.actuator_trnid[2 * i]]];
}

// mj_passive: 관절 스프링(hinge/slide) · dof 감쇠
PP_HD void passive(const GModel& m, W& d, real* spring, real* damper) {
  int nv = m.nv;
  for (int i = 0; i < nv; i++) { spring[i] = damper[i] = d.qfrc_passive[i] = 0; }
  if (disabled(m, DSBL_SPRING) && disabled(m, DSBL_DAMPER)) return;
  if (!disabled(m, DSBL_SPRING)) {
    for (int j = 0; j < m.njnt; j++) {
      real k = m.jnt_stiffness[j];
      if (k == 0) continue;
      int t = m.jnt_type[j], pa = m.jnt_qposadr[j], da = m.jnt_dofadr[j];
      if (t == JNT_SLIDE || t == JNT_HINGE) spring[da] = -(d.qpos[pa] - m.qpos_spring[pa]) * k;
    }
  }
  if (!disabled(m, DSBL_DAMPER))
    for (int i = 0; i < nv; i++)
      if (m.dof_damping[i] != 0) damper[i] = -d.qvel[i] * m.dof_damping[i];
  for (int i = 0; i < nv; i++) d.qfrc_passive[i] = spring[i] + damper[i];
}

}  // namespace PP_NS
}  // namespace pp
