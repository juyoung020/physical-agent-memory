// 구속 만들기 (MuJoCo engine_core_constraint.c): dof 마찰 손실, 관절 한계, 접촉(피라미드 · 타원 원뿔),
// diagApprox, 임피던스(K·B·I·P, R, D), 기준 가속도 aref. Jacobian 은 조밀(nefc x nv).
#pragma once
#include "engine_smooth.h"

namespace pp {
namespace PP_NS {

struct EfcAdd {
  const GModel& m;
  W& d;
  int cap;
  // mj_addConstraint (조밀): 접촉이 아닌데 Jacobian 이 0 이면 버린다
  PP_HD void operator()(const real* jac, const real* pos, const real* margin, real floss, int size, int typ,
                        int id) {
    int nv = m.nv, n = d.cnt[C_NEFC];
    bool contact = typ == CNSTR_CONTACT_FRICTIONLESS || typ == CNSTR_CONTACT_PYRAMIDAL || typ == CNSTR_CONTACT_ELLIPTIC;
    if (!contact) {
      bool empty = true;
      for (int i = 0; i < size * nv; i++) if (jac[i] != 0) { empty = false; break; }
      if (empty) return;
    }
    if (n + size > cap) { d.cnt[C_OVERFLOW]++; return; }
    for (int i = 0; i < size * nv; i++) d.efc_J[n * nv + i] = jac[i];
    for (int i = 0; i < size; i++) {
      d.efc_pos[n + i] = pos ? pos[i] : 0;
      d.efc_margin[n + i] = margin ? margin[i] : 0;
      d.efc_frictionloss[n + i] = floss;
      d.efc_type[n + i] = typ;
      d.efc_id[n + i] = id;
    }
    d.cnt[C_NEFC] += size;
    if (typ == CNSTR_EQUALITY) d.cnt[C_NE] += size;
    else if (typ == CNSTR_FRICTION_DOF || typ == CNSTR_FRICTION_TENDON) d.cnt[C_NF] += size;
    else if (typ == CNSTR_LIMIT_JOINT || typ == CNSTR_LIMIT_TENDON) d.cnt[C_NL] += size;
  }
};

// mju_mulMatMat
PP_HD void mulmatmat(real* res, const real* a, const real* b, int r1, int c1, int c2) {
  for (int i = 0; i < r1 * c2; i++) res[i] = 0;
  for (int i = 0; i < r1; i++)
    for (int k = 0; k < c1; k++) {
      real t = a[i * c1 + k];
      if (t != 0) for (int j = 0; j < c2; j++) res[i * c2 + j] += b[k * c2 + j] * t;
    }
}

// 작업: jac 6*nv, j1p j2p j1r j2r jdp jdr 각 3*nv (s_efc 가 아닌 별도 버퍼, 호출자가 준다)
PP_HD void instantiate_contact(const GModel& m, W& d, EfcAdd& add, real* buf) {
  int nv = m.nv, ncon = d.cnt[C_NCON];
  if (disabled(m, DSBL_CONTACT) || ncon == 0 || nv == 0) return;
  bool pyramid = m.cone == 0;
  real *jacm = buf, *j1p = buf + 6 * nv, *j2p = j1p + 3 * nv, *j1r = j2p + 3 * nv, *j2r = j1r + 3 * nv,
         *jdp = j2r + 3 * nv, *jdr = jdp + 3 * nv, *pair = jdr + 3 * nv;
  for (int i = 0; i < ncon; i++) {
    Contact& con = d.contact[i];
    if (con.exclude) continue;
    int dim = con.dim;
    con.efc_address = d.cnt[C_NEFC];
    int b1 = m.geom_bodyid[con.geom[0]], b2 = m.geom_bodyid[con.geom[1]];
    int w1 = m.body_treeid[b1] >= 0 ? m.body_weldid[b1] : 0;
    int w2 = m.body_treeid[b2] >= 0 ? m.body_weldid[b2] : 0;
    if (w1 == w2) { con.efc_address = -1; con.exclude = 3; continue; }
    if (dim > 3) {
      jac(m, d, j1p, j1r, con.pos, b1);
      jac(m, d, j2p, j2r, con.pos, b2);
      for (int k = 0; k < 3 * nv; k++) jdr[k] = j2r[k] - j1r[k];
    } else {
      jac(m, d, j1p, nullptr, con.pos, b1);
      jac(m, d, j2p, nullptr, con.pos, b2);
    }
    for (int k = 0; k < 3 * nv; k++) jdp[k] = j2p[k] - j1p[k];
    mulmatmat(jacm, con.frame, jdp, dim > 1 ? 3 : 1, 3, nv);
    if (dim > 3) mulmatmat(jacm + 3 * nv, con.frame, jdr, dim - 3, 3, nv);
    if (dim == 1) {
      add(jacm, &con.dist, &con.includemargin, 0, 1, CNSTR_CONTACT_FRICTIONLESS, i);
    } else if (pyramid) {
      real cpos[2] = {con.dist, con.dist}, cm[2] = {con.includemargin, con.includemargin};
      for (int k = 1; k < dim; k++) {
        real f = con.friction[k - 1];
        for (int c = 0; c < nv; c++) {
          pair[c] = jacm[c] + jacm[k * nv + c] * f;
          pair[nv + c] = jacm[c] + jacm[k * nv + c] * -f;
        }
        add(pair, cpos, cm, 0, 2, CNSTR_CONTACT_PYRAMIDAL, i);
      }
    } else {
      real cpos[6] = {con.dist, 0, 0, 0, 0, 0}, cm[6] = {con.includemargin, 0, 0, 0, 0, 0};
      add(jacm, cpos, cm, 0, dim, CNSTR_CONTACT_ELLIPTIC, i);
    }
  }
}

PP_HD void diag_approx(const GModel& m, W& d) {
  int n = d.cnt[C_NEFC];
  for (int i = 0; i < n; i++) {
    int id = d.efc_id[i], t = d.efc_type[i];
    if (t == CNSTR_FRICTION_DOF) d.efc_diagA[i] = m.dof_invweight0[id];
    else if (t == CNSTR_LIMIT_JOINT) d.efc_diagA[i] = m.dof_invweight0[m.jnt_dofadr[id]];
    else if (t >= CNSTR_CONTACT_FRICTIONLESS) {
      const Contact& con = d.contact[id];
      int dim = con.dim;
      real tran = 0, rot = 0;
      for (int s = 0; s < 2; s++) {
        int b = m.geom_bodyid[con.geom[s]];
        tran += m.body_invweight0[2 * b] * real(1);
        rot += m.body_invweight0[2 * b + 1] * real(1);
      }
      if (t == CNSTR_CONTACT_FRICTIONLESS) d.efc_diagA[i] = tran;
      else if (t == CNSTR_CONTACT_ELLIPTIC) {
        for (int j = 0; j < dim; j++) d.efc_diagA[i + j] = j < 3 ? tran : rot;
        i += dim - 1;
      } else {
        for (int j = 0; j < dim - 1; j++) {
          real fri = con.friction[j];
          d.efc_diagA[i + 2 * j] = d.efc_diagA[i + 2 * j + 1] = tran + fri * fri * (j < 2 ? tran : rot);
        }
        i += 2 * dim - 3;
      }
    }
  }
}

PP_HD void getsolparam(const GModel& m, const W& d, int i, real* sr, real* srf, real* si) {
  int id = d.efc_id[i];
  srf[0] = srf[1] = 0;
  int t = d.efc_type[i];
  if (t == CNSTR_LIMIT_JOINT) {
    sr[0] = m.jnt_solref[2 * id]; sr[1] = m.jnt_solref[2 * id + 1];
    for (int k = 0; k < 5; k++) si[k] = m.jnt_solimp[5 * id + k];
  } else if (t == CNSTR_FRICTION_DOF) {
    sr[0] = m.dof_solref[2 * id]; sr[1] = m.dof_solref[2 * id + 1];
    for (int k = 0; k < 5; k++) si[k] = m.dof_solimp[5 * id + k];
  } else {
    const Contact& c = d.contact[id];
    sr[0] = c.solref[0]; sr[1] = c.solref[1]; srf[0] = c.solreffriction[0]; srf[1] = c.solreffriction[1];
    for (int k = 0; k < 5; k++) si[k] = c.solimp[k];
  }
  if ((sr[0] > 0) ^ (sr[1] > 0)) { sr[0] = 0.02; sr[1] = 1; }
  if (!disabled(m, DSBL_REFSAFE) && sr[0] > 0) sr[0] = mmax(sr[0], 2 * m.timestep);
  if ((srf[0] > 0) ^ (srf[1] > 0)) { srf[0] = srf[1] = 0; }
  if (!disabled(m, DSBL_REFSAFE) && srf[0] > 0) srf[0] = mmax(srf[0], 2 * m.timestep);
  si[0] = mmin(kMaxImp, mmax(kMinImp, si[0]));
  si[1] = mmin(kMaxImp, mmax(kMinImp, si[1]));
  si[2] = mmax(0, si[2]);
  si[3] = mmin(kMaxImp, mmax(kMinImp, si[3]));
  si[4] = mmax(1, si[4]);
}

PP_HD real ppower(real a, real b) { return b == 1 ? a : (b == 2 ? a * a : pow(a, b)); }

PP_HD void getimpedance(const real* si, real pos, real margin, real* imp, real* impP) {
  if (si[0] == si[1] || si[2] <= kMinVal) { *imp = real(0.5) * (si[0] + si[1]); *impP = 0; return; }
  real x = (pos - margin) / si[2], sgn = 1;
  if (x < 0) { x = -x; sgn = -1; }
  if (x >= 1 || x <= 0) { *imp = x >= 1 ? si[1] : si[0]; *impP = 0; return; }
  real y, yP;
  if (si[4] == 1) { y = x; yP = 1; }
  else if (x <= si[3]) {
    real a = 1 / ppower(si[3], si[4] - 1);
    y = a * ppower(x, si[4]);
    yP = si[4] * a * ppower(x, si[4] - 1);
  } else {
    real b = 1 / ppower(1 - si[3], si[4] - 1);
    y = 1 - b * ppower(1 - x, si[4]);
    yP = si[4] * b * ppower(1 - x, si[4] - 1);
  }
  *imp = si[0] + y * (si[1] - si[0]);
  *impP = yP * sgn * (si[1] - si[0]) / si[2];
}

PP_HD void make_impedance(const GModel& m, W& d) {
  int n = d.cnt[C_NEFC];
  for (int i = 0; i < n;) {
    real sr[2], srf[2], si[5], imp, impP;
    getsolparam(m, d, i, sr, srf, si);
    int id = d.efc_id[i], t = d.efc_type[i];
    int dim = t == CNSTR_CONTACT_ELLIPTIC ? d.contact[id].dim : (t == CNSTR_CONTACT_PYRAMIDAL ? 2 * (d.contact[id].dim - 1) : 1);
    getimpedance(si, d.efc_pos[i], d.efc_margin[i], &imp, &impP);
    for (int j = 0; j < dim; j++) {
      d.efc_R[i + j] = mmax(kMinVal, (1 - imp) * d.efc_diagA[i + j] / imp);
      int tp = d.efc_type[i + j];
      bool ef = tp == CNSTR_CONTACT_ELLIPTIC && j > 0;
      const real* r = ef && (srf[0] != 0 || srf[1] != 0) ? srf : sr;
      real* k = d.efc_KBIP + 4 * (i + j);
      if (tp == CNSTR_FRICTION_DOF || tp == CNSTR_FRICTION_TENDON || ef) k[0] = 0;
      else if (r[0] > 0) k[0] = 1 / mmax(kMinVal, si[1] * si[1] * r[0] * r[0] * r[1] * r[1]);
      else k[0] = -r[0] / mmax(kMinVal, si[1] * si[1]);
      if (r[1] > 0) k[1] = 2 / mmax(kMinVal, si[1] * r[0]);
      else k[1] = -r[1] / mmax(kMinVal, si[1]);
      k[2] = imp;
      k[3] = impP;
    }
    i += dim;
  }
  for (int i = d.cnt[C_NE] + d.cnt[C_NF]; i < n; i++) {
    int t = d.efc_type[i];
    if (t == CNSTR_CONTACT_PYRAMIDAL || t == CNSTR_CONTACT_ELLIPTIC) {
      Contact& c = d.contact[d.efc_id[i]];
      int dim = c.dim;
      const real* fr = c.friction;
      d.efc_R[i + 1] = d.efc_R[i] / mmax(kMinVal, m.impratio);
      c.mu = fr[0] * sqrt(d.efc_R[i + 1] / d.efc_R[i]);
      if (t == CNSTR_CONTACT_ELLIPTIC) {
        for (int j = 1; j < dim - 1; j++) d.efc_R[i + j + 1] = d.efc_R[i + 1] * fr[0] * fr[0] / (fr[j] * fr[j]);
        i += dim - 1;
      } else {
        real rpy = 2 * c.mu * c.mu * d.efc_R[i];
        for (int j = 0; j < 2 * (dim - 1); j++) d.efc_R[i + j] = rpy;
        i += 2 * (dim - 1) - 1;
      }
    }
  }
  for (int i = 0; i < n; i++) d.efc_D[i] = 1 / d.efc_R[i];
  for (int i = 0; i < n; i++) d.efc_diagA[i] = d.efc_R[i] * d.efc_KBIP[4 * i + 2] / (1 - d.efc_KBIP[4 * i + 2]);
}

// mj_makeConstraint. buf: 14*nv 이상
PP_HD void make_constraint(const GModel& m, W& d, int cap, real* buf) {
  d.cnt[C_NE] = d.cnt[C_NF] = d.cnt[C_NL] = d.cnt[C_NEFC] = 0;
  if (disabled(m, DSBL_CONSTRAINT)) return;
  int nv = m.nv;
  EfcAdd add{m, d, cap};
  real* jacv = buf;
  if (!disabled(m, DSBL_FRICTIONLOSS)) {
    for (int i = 0; i < nv; i++) {
      if (m.dof_frictionloss[i] == 0) continue;
      for (int k = 0; k < nv; k++) jacv[k] = 0;
      jacv[i] = 1;
      add(jacv, nullptr, nullptr, m.dof_frictionloss[i], 1, CNSTR_FRICTION_DOF, i);
    }
  }
  if (!disabled(m, DSBL_LIMIT)) {
    for (int i = 0; i < m.njnt; i++) {
      if (!m.jnt_limited[i]) continue;
      real margin = m.jnt_margin[i];
      int t = m.jnt_type[i];
      if (t == JNT_SLIDE || t == JNT_HINGE) {
        real value = d.qpos[m.jnt_qposadr[i]];
        for (int side = -1; side <= 1; side += 2) {
          real dist = side * (m.jnt_range[2 * i + (side + 1) / 2] - value);
          if (dist < margin) {
            for (int k = 0; k < nv; k++) jacv[k] = 0;
            jacv[m.jnt_dofadr[i]] = -(real)side;
            add(jacv, &dist, &margin, 0, 1, CNSTR_LIMIT_JOINT, i);
          }
        }
      }
    }
  }
  instantiate_contact(m, d, add, buf);
  if (d.cnt[C_NEFC]) { diag_approx(m, d); make_impedance(m, d); }
}

PP_HD void reference_constraint(const GModel& m, W& d) {
  int n = d.cnt[C_NEFC], nv = m.nv;
  for (int i = 0; i < n; i++) d.efc_vel[i] = dotn(d.efc_J + i * nv, d.qvel, nv);
  for (int i = 0; i < n; i++) {
    const real* k = d.efc_KBIP + 4 * i;
    d.efc_aref[i] = -k[1] * d.efc_vel[i] - k[0] * k[2] * (d.efc_pos[i] - d.efc_margin[i] + real(0) * d.efc_vel[i]);
  }
}

}  // namespace PP_NS
}  // namespace pp
