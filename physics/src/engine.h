// 전방 동역학 + 적분 (MuJoCo engine_forward.c: mj_forward, mj_step 의 Euler · implicitfast).
// 충돌은 engine_collision.h 의 collision() (접촉 없는 단계에서는 비어 있다).
#pragma once
#include "engine_solver.h"
#include "engine_collision.h"

namespace pp {
namespace PP_NS {

PP_HD void fwd_position(const GModel& m, W& d, const Caps& cap) {
  kinematics(m, d);
  compos(m, d);
  crb(m, d);
  factor_m(m, d);
  collision(m, d, cap.ncon);
  make_constraint(m, d, cap.nefc, d.s_tmp);
  island(m, d);
  transmission(m, d);
}

PP_HD void fwd_velocity(const GModel& m, W& d) {
  if (!disabled(m, DSBL_ACTUATION)) actuator_velocity(m, d);
  else for (int i = 0; i < m.nu; i++) d.actuator_velocity[i] = 0;
  comvel(m, d);
  passive(m, d, d.s_dof + 13 * m.nv, d.s_dof + 14 * m.nv);
  reference_constraint(m, d);
  rne_bias(m, d, d.s_body, d.s_body + 6 * m.nbody);
}

PP_HD void fwd_actuation(const GModel& m, W& d) {
  int nu = m.nu;
  for (int i = 0; i < nu; i++) d.actuator_force[i] = 0;
  if (nu == 0 || disabled(m, DSBL_ACTUATION)) { for (int i = 0; i < m.nv; i++) d.qfrc_actuator[i] = 0; return; }
  bool bad = false;
  real* ctrl = d.s_tmp;  // nu <= 32*nv
  for (int i = 0; i < nu; i++) {
    ctrl[i] = d.ctrl[i];
    if (!disabled(m, DSBL_CLAMPCTRL) && m.actuator_ctrllimited[i])
      ctrl[i] = clip(ctrl[i], m.actuator_ctrlrange[2 * i], m.actuator_ctrlrange[2 * i + 1]);
    if (isbad(ctrl[i])) bad = true;
  }
  if (bad) { d.cnt[C_WARN]++; for (int i = 0; i < nu; i++) ctrl[i] = 0; }
  for (int i = 0; i < nu; i++) {
    real f = m.actuator_gainprm[10 * i] * ctrl[i];
    const real* bp = m.actuator_biasprm + 10 * i;
    real bias = m.actuator_biastype[i] == 1 ? bp[0] + bp[1] * d.actuator_length[i] + bp[2] * d.actuator_velocity[i] : 0;
    d.actuator_force[i] = f + bias;
  }
  for (int i = 0; i < nu; i++)
    if (m.actuator_forcelimited[i])
      d.actuator_force[i] = clip(d.actuator_force[i], m.actuator_forcerange[2 * i], m.actuator_forcerange[2 * i + 1]);
  for (int i = 0; i < m.nv; i++) d.qfrc_actuator[i] = 0;
  for (int i = 0; i < nu; i++) {
    real s = d.actuator_force[i];
    if (s == 0) continue;
    d.qfrc_actuator[m.jnt_dofadr[m.actuator_trnid[2 * i]]] += m.actuator_gear[6 * i] * s;
  }
}

PP_HD void fwd_acceleration(const GModel& m, W& d) {
  int nv = m.nv;
  for (int i = 0; i < nv; i++) d.qfrc_smooth[i] = d.qfrc_passive[i] - d.qfrc_bias[i];
  for (int i = 0; i < nv; i++) d.qfrc_smooth[i] += d.qfrc_applied[i];
  for (int i = 0; i < nv; i++) d.qfrc_smooth[i] += d.qfrc_actuator[i];
  for (int i = 0; i < nv; i++) d.qacc_smooth[i] = d.qfrc_smooth[i];
  solve_ld(d.qacc_smooth, d.qLD, d.qLDiagInv, nv, m.M_rownnz, m.M_rowadr, m.M_colind);
}

PP_HD void forward(const GModel& m, W& d, const Caps& cap) {
  fwd_position(m, d, cap);
  fwd_velocity(m, d);
  fwd_actuation(m, d);
  fwd_acceleration(m, d);
  fwd_constraint(m, d);
}

PP_HD void advance(const GModel& m, W& d, const real* qacc) {
  real h = m.timestep;
  for (int i = 0; i < m.nv; i++) d.qvel[i] += qacc[i] * h;
  for (int b = 1; b < m.nbody; b++) {
    for (int j = m.body_jntadr[b]; j < m.body_jntadr[b] + m.body_jntnum[b]; j++) {
      int pa = m.jnt_qposadr[j], va = m.jnt_dofadr[j], t = m.jnt_type[j];
      if (t == JNT_FREE) {
        for (int i = 0; i < 3; i++) d.qpos[pa + i] += h * d.qvel[va + i];
        quatintegrate(d.qpos + pa + 3, d.qvel + va + 3, h);
      } else if (t == JNT_BALL) quatintegrate(d.qpos + pa, d.qvel + va, h);
      else d.qpos[pa] += h * d.qvel[va];
    }
  }
  d.time[0] += h;
  for (int i = 0; i < m.nv; i++) d.qacc_warmstart[i] = d.qacc[i];
}

PP_HD bool is_free_body(const GModel& m, int body) {
  if (m.body_jntnum[body] != 1 || m.jnt_type[m.body_jntadr[body]] != JNT_FREE) return false;
  int adr = m.jnt_dofadr[m.body_jntadr[body]];
  return m.tree_dofnum[m.dof_treeid[adr]] == 6;
}

// mjd_freeMhat (implicit 계열)
PP_HD void free_mhat(const GModel& m, const W& d, int jnt, real h, real* A) {
  int body = m.jnt_bodyid[jnt], adr = m.jnt_dofadr[jnt];
  for (int k = 0; k < 36; k++) A[k] = 0;
  for (int r = 0; r < 6; r++) {
    int ra = m.M_rowadr[adr + r];
    for (int k = 0; k < m.M_rownnz[adr + r]; k++) {
      int c = m.M_colind[ra + k] - adr;
      A[6 * r + c] = A[6 * c + r] = d.M[ra + k];
    }
  }
  for (int r = 0; r < 6; r++)
    for (int c = 0; c < 6; c++) A[6 * r + c] -= h * (r == c ? d.qDeriv[adr + r] : real(0));
  const real* cr = d.crb + 10 * body;
  real mass = cr[9];
  real Iw[9] = {cr[0], cr[3], cr[4], cr[3], cr[1], cr[5], cr[4], cr[5], cr[2]};
  real s[3], w[3], ws[3], Iww[3];
  sub3(s, d.subtree_com + 3 * body, d.xpos + 3 * body);
  const real* R = d.xmat + 9 * body;
  mulmatvec3(w, R, d.qvel + adr + 3);
  cross(ws, w, s);
  mulmatvec3(Iww, Iw, w);
  real wds = w[0] * s[0] + w[1] * s[1] + w[2] * s[2];
  real K[9] = {s[0] * w[0] - wds, s[0] * w[1] - ws[2], s[0] * w[2] + ws[1],
                 s[1] * w[0] + ws[2], s[1] * w[1] - wds, s[1] * w[2] - ws[0],
                 s[2] * w[0] - ws[1], s[2] * w[1] + ws[0], s[2] * w[2] - wds};
  real lin[9], C[9], tmp[9], rot[9];
  mulmatmat3(lin, K, R);
  for (int c = 0; c < 3; c++) {
    real sk0 = s[1] * K[6 + c] - s[2] * K[3 + c], sk1 = s[2] * K[c] - s[0] * K[6 + c], sk2 = s[0] * K[3 + c] - s[1] * K[c];
    real wi0 = w[1] * Iw[6 + c] - w[2] * Iw[3 + c], wi1 = w[2] * Iw[c] - w[0] * Iw[6 + c], wi2 = w[0] * Iw[3 + c] - w[1] * Iw[c];
    C[c] = -mass * sk0 + wi0 + (c == 1 ? Iww[2] : (c == 2 ? -Iww[1] : 0));
    C[3 + c] = -mass * sk1 + wi1 + (c == 0 ? -Iww[2] : (c == 2 ? Iww[0] : 0));
    C[6 + c] = -mass * sk2 + wi2 + (c == 0 ? Iww[1] : (c == 1 ? -Iww[0] : 0));
  }
  mulmattmat3(tmp, R, C);
  mulmatmat3(rot, tmp, R);
  real B[36];
  for (int k = 0; k < 36; k++) B[k] = 0;
  for (int r = 0; r < 3; r++)
    for (int c = 0; c < 3; c++) { B[6 * r + 3 + c] = -mass * lin[3 * r + c]; B[6 * (r + 3) + 3 + c] = rot[3 * r + c]; }
  for (int k = 0; k < 36; k++) A[k] += B[k] * h;
}

PP_HD bool factor_lu6(real* A, int* piv) {
  for (int k = 0; k < 6; k++) {
    piv[k] = k;
    real mx = fabs(A[k * 6 + k]);
    int mr = k;
    for (int i = k + 1; i < 6; i++) { real v = fabs(A[i * 6 + k]); if (v > mx) { mx = v; mr = i; } }
    if (mx < kMinVal) return false;
    if (mr != k) { piv[k] = mr; for (int j = 0; j < 6; j++) { real t = A[k * 6 + j]; A[k * 6 + j] = A[mr * 6 + j]; A[mr * 6 + j] = t; } }
    real di = real(1) / A[k * 6 + k];
    for (int i = k + 1; i < 6; i++) {
      A[i * 6 + k] *= di;
      real aik = A[i * 6 + k];
      for (int j = k + 1; j < 6; j++) A[i * 6 + j] -= aik * A[k * 6 + j];
    }
  }
  return true;
}
PP_HD void solve_lu6(real* x, const real* LU, const real* b, const int* piv) {
  for (int i = 0; i < 6; i++) x[i] = b[i];
  for (int i = 0; i < 6; i++) {
    if (piv[i] != i) { real t = x[i]; x[i] = x[piv[i]]; x[piv[i]] = t; }
    for (int j = 0; j < i; j++) x[i] -= LU[i * 6 + j] * x[j];
  }
  for (int i = 5; i >= 0; i--) {
    for (int j = i + 1; j < 6; j++) x[i] -= LU[i * 6 + j] * x[j];
    x[i] /= LU[i * 6 + i];
  }
}

PP_HD void step_euler(const GModel& m, W& d) {
  int nv = m.nv;
  bool damping = false;
  if (!disabled(m, DSBL_EULERDAMP) && !disabled(m, DSBL_DAMPER))
    for (int i = 0; i < nv; i++) if (m.dof_damping[i] > 0) { damping = true; break; }
  real* qacc = d.s_dof + 15 * nv;
  if (!damping) { for (int i = 0; i < nv; i++) qacc[i] = d.qacc[i]; advance(m, d, qacc); return; }
  for (int k = 0; k < m.nC; k++) d.qH[k] = d.M[k];
  for (int i = 0; i < nv; i++) d.qH[m.M_rowadr[i] + m.M_rownnz[i] - 1] += m.timestep * m.dof_damping[i];
  if (factor_i(m.M_rownnz, m.M_rowadr, m.M_colind, d.qH, d.qHDiagInv, nv) >= 0) d.cnt[C_WARN]++;
  for (int i = 0; i < nv; i++) qacc[i] = d.qfrc_smooth[i] + d.qfrc_constraint[i];
  solve_ld(qacc, d.qH, d.qHDiagInv, nv, m.M_rownnz, m.M_rowadr, m.M_colind);
  advance(m, d, qacc);
}

PP_HD void step_implicitfast(const GModel& m, W& d) {
  int nv = m.nv;
  real h = m.timestep;
  real *qfrc = d.s_dof + 13 * nv, *qacc = d.s_dof + 15 * nv;
  for (int i = 0; i < nv; i++) qfrc[i] = d.qfrc_smooth[i] + d.qfrc_constraint[i];
  for (int i = 0; i < nv; i++) d.qDeriv[i] = 0;
  if (!disabled(m, DSBL_ACTUATION))
    for (int i = 0; i < m.nu; i++) {
      if (m.actuator_forcelimited[i]) {
        real f = d.actuator_force[i];
        if (f <= m.actuator_forcerange[2 * i] || f >= m.actuator_forcerange[2 * i + 1]) continue;
      }
      real bv = m.actuator_biastype[i] == 1 ? m.actuator_biasprm[10 * i + 2] : 0;
      if (bv != 0) {
        int dof = m.jnt_dofadr[m.actuator_trnid[2 * i]];
        real g = m.actuator_gear[6 * i];
        d.qDeriv[dof] += g * (g * bv);
      }
    }
  if (!(disabled(m, DSBL_SPRING) && disabled(m, DSBL_DAMPER)) && !disabled(m, DSBL_DAMPER))
    for (int i = 0; i < nv; i++) d.qDeriv[i] -= m.dof_damping[i];
  for (int i = 0; i < nv; i++) {
    int a = m.M_rowadr[i], n = m.M_rownnz[i];
    for (int k = 0; k < n; k++) d.qH[a + k] = d.M[a + k] + (k == n - 1 ? d.qDeriv[i] : real(0)) * -h;
  }
  for (int j = 0; j < m.njnt; j++) {
    if (m.jnt_type[j] != JNT_FREE || !is_free_body(m, m.jnt_bodyid[j])) continue;
    int adr = m.jnt_dofadr[j];
    for (int r = 0; r < 6; r++) {
      int a = m.M_rowadr[adr + r];
      for (int k = 0; k < m.M_rownnz[adr + r]; k++) d.qH[a + k] = d.M[a + k];
    }
  }
  if (factor_i(m.M_rownnz, m.M_rowadr, m.M_colind, d.qH, d.qHDiagInv, nv) >= 0) d.cnt[C_WARN]++;
  for (int i = 0; i < nv; i++) qacc[i] = qfrc[i];
  solve_ld(qacc, d.qH, d.qHDiagInv, nv, m.M_rownnz, m.M_rowadr, m.M_colind);
  for (int j = 0; j < m.njnt; j++) {
    if (m.jnt_type[j] != JNT_FREE || !is_free_body(m, m.jnt_bodyid[j])) continue;
    real A[36];
    int piv[6];
    free_mhat(m, d, j, h, A);
    if (factor_lu6(A, piv)) {
      int adr = m.jnt_dofadr[j];
      real x[6];
      solve_lu6(x, A, qfrc + adr, piv);
      for (int k = 0; k < 6; k++) qacc[adr + k] = x[k];
    }
  }
  advance(m, d, qacc);
}

PP_HD bool bad_state(const real* v, int n) {
  for (int i = 0; i < n; i++) if (isbad(v[i])) return true;
  return false;
}

// mj_resetData 의 상태 부분
PP_HD void reset_state(const GModel& m, W& d) {
  for (int i = 0; i < m.nq; i++) d.qpos[i] = m.qpos0[i];
  for (int i = 0; i < m.nv; i++) d.qvel[i] = d.qacc[i] = d.qacc_warmstart[i] = d.qfrc_applied[i] = 0;
  d.time[0] = 0;
}

// mj_step
PP_HD void step(const GModel& m, W& d, const Caps& cap) {
  if (bad_state(d.qpos, m.nq) || bad_state(d.qvel, m.nv)) {
    d.cnt[C_WARN]++;
    if (!disabled(m, DSBL_AUTORESET)) reset_state(m, d);
  }
  forward(m, d, cap);
  if (bad_state(d.qacc, m.nv)) {
    d.cnt[C_WARN]++;
    if (!disabled(m, DSBL_AUTORESET)) { reset_state(m, d); forward(m, d, cap); }
  }
  if (m.integrator == 3) step_implicitfast(m, d);
  else step_euler(m, d);
}

}  // namespace PP_NS
}  // namespace pp
