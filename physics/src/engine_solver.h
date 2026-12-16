// 구속 풀이: 섬 찾기 · warmstart · Newton (MuJoCo engine_island.c, fwdConstraint, mj_solPrimal,
// mj_constraintUpdate). 조밀 Jacobian 경로. 섬마다 지역 배열로 모아 풀고 되돌린다.
#pragma once
#include "engine_constraint.h"

namespace pp {
namespace PP_NS {

// ------------------------------------------------------------------ mj_island
PP_HD int dsu_root(int* parent, int tree) {
  int root = tree;
  while (parent[root] != root) root = parent[root];
  while (parent[tree] != tree) { int nx = parent[tree]; parent[tree] = root; tree = nx; }
  return root;
}
PP_HD void dsu_merge(int* parent, int t1, int t2) {
  if (t1 == -1 && t2 == -1) return;
  if (t1 == -1) t1 = t2;
  if (t2 == -1) t2 = t1;
  if (parent[t1] == -1) parent[t1] = t1;
  if (parent[t2] == -1) parent[t2] = t2;
  if (parent[t1] == parent[t2]) return;
  int r1 = dsu_root(parent, t1), r2 = dsu_root(parent, t2);
  if (r1 < r2) parent[r2] = r1;
  else if (r2 < r1) parent[r1] = r2;
}

PP_HD void island(const GModel& m, W& d) {
  int nv = m.nv, nefc = d.cnt[C_NEFC], ntree = m.ntree;
  int* I = d.isl_i;
  I[0] = 0;
  d.cnt[C_NISLAND] = 0;
  if (disabled(m, DSBL_ISLAND) || nefc == 0) return;
  int* efc_tree = d.efc_tree;
  int* parent = d.dsu;
  for (int t = 0; t < ntree; t++) parent[t] = -1;
  int ptype = -1, pid = -1;
  for (int i = 0; i < nefc; i++) {
    efc_tree[i] = -1;
    if (i > 0 && ptype == d.efc_type[i] && pid == d.efc_id[i]) { efc_tree[i] = efc_tree[i - 1]; continue; }
    ptype = d.efc_type[i];
    pid = d.efc_id[i];
    if (ptype >= CNSTR_CONTACT_FRICTIONLESS) {
      const Contact& c = d.contact[pid];
      int t1 = m.body_treeid[m.geom_bodyid[c.geom[0]]], t2 = m.body_treeid[m.geom_bodyid[c.geom[1]]];
      if (t1 < 0) { t1 = t2; t2 = -1; }
      if (t1 >= 0) dsu_merge(parent, t1, t2);
      efc_tree[i] = t1;
      continue;
    }
    int t1 = -1;
    if (ptype == CNSTR_FRICTION_DOF) t1 = m.dof_treeid[pid];
    else if (ptype == CNSTR_LIMIT_JOINT) t1 = m.dof_treeid[m.jnt_dofadr[pid]];
    else {
      // 일반: 조밀 행을 훑는다 (이 모델들에는 없음)
      const real* row = d.efc_J + i * nv;
      int prev = -1, first = -1, ntr = 0;
      for (int j = 0; j < nv; j++) {
        if (row[j] != 0) {
          int tj = m.dof_treeid[j];
          if (tj != prev) {
            if (ntr == 0) first = tj; else dsu_merge(parent, prev, tj);
            prev = tj; ntr++;
            continue;
          }
          j = m.tree_dofadr[tj] + m.tree_dofnum[tj] - 1;
        }
      }
      if (ntr == 0) continue;
      efc_tree[i] = first;
      if (ntr == 1) dsu_merge(parent, first, -1);
      continue;
    }
    efc_tree[i] = t1;
    dsu_merge(parent, t1, -1);
  }
  int nisland = 0, nidof = 0;
  int* tree_island = d.tree_island;
  for (int t = 0; t < ntree; t++) {
    if (parent[t] == -1) { tree_island[t] = -1; continue; }
    if (parent[t] == t) tree_island[t] = nisland++;
    else { parent[t] = parent[parent[t]]; tree_island[t] = tree_island[parent[t]]; }
    nidof += m.tree_dofnum[t];
  }
  d.cnt[C_NISLAND] = nisland;
  if (!nisland) return;
  I[0] = nidof;
  int ni = nisland;
  for (int k = 0; k < ni; k++) I[ISL(m, ISL_NV, k)] = I[ISL(m, ISL_NE, k)] = I[ISL(m, ISL_NF, k)] = I[ISL(m, ISL_NEFC, k)] = 0;
  for (int i = 0; i < nv; i++) {
    int is = tree_island[m.dof_treeid[i]];
    d.dof_island[i] = is;
    if (is >= 0) I[ISL(m, ISL_NV, is)]++;
  }
  I[ISL(m, ISL_IDOFADR, 0)] = 0;
  for (int k = 1; k < ni; k++) I[ISL(m, ISL_IDOFADR, k)] = I[ISL(m, ISL_IDOFADR, k - 1)] + I[ISL(m, ISL_NV, k - 1)];
  int* cnt = d.efc_tree + nefc;  // 임시: 아래에서 efc_tree 를 다 쓴 뒤가 아니라 별도 칸이 필요 → dsu 재사용
  cnt = parent;  // parent 는 tree_island 계산 뒤 필요 없다 (ntree >= nisland+1 이 아닐 수 있어 아래에서 확인)
  for (int k = 0; k <= ni && k < ntree; k++) cnt[k] = 0;
  int cnt_out = 0;
  for (int dof = 0; dof < nv; dof++) {
    int is = d.dof_island[dof], idof;
    if (is >= 0) idof = I[ISL(m, ISL_IDOFADR, is)] + cnt[is]++;
    else idof = nidof + cnt_out++;
    d.map_dof2idof[dof] = idof;
    d.map_idof2dof[idof] = dof;
  }
  for (int i = 0; i < nefc; i++) {
    int is = tree_island[efc_tree[i]];
    d.efc_island[i] = is;
    I[ISL(m, ISL_NEFC, is)]++;
    int t = d.efc_type[i];
    if (t == CNSTR_EQUALITY) I[ISL(m, ISL_NE, is)]++;
    else if (t == CNSTR_FRICTION_DOF || t == CNSTR_FRICTION_TENDON) I[ISL(m, ISL_NF, is)]++;
  }
  I[ISL(m, ISL_IEFCADR, 0)] = 0;
  for (int k = 1; k < ni; k++) I[ISL(m, ISL_IEFCADR, k)] = I[ISL(m, ISL_IEFCADR, k - 1)] + I[ISL(m, ISL_NEFC, k - 1)];
  for (int k = 0; k < ni; k++) cnt[k] = 0;
  for (int c = 0; c < nefc; c++) {
    int is = d.efc_island[c], ic = I[ISL(m, ISL_IEFCADR, is)] + cnt[is]++;
    d.map_efc2iefc[c] = ic;
    d.map_iefc2efc[ic] = c;
  }
}

// ------------------------------------------------------------------ 작은 선형대수
PP_HD void mulmatvec(real* r, const real* mat, const real* v, int nr, int nc) {
  for (int i = 0; i < nr; i++) r[i] = dotn(mat + i * nc, v, nc);
}
PP_HD void mulmattvec(real* r, const real* mat, const real* v, int nr, int nc) {
  for (int k = 0; k < nc; k++) r[k] = 0;
  for (int i = 0; i < nr; i++) {
    real t = v[i];
    if (t != 0) for (int k = 0; k < nc; k++) r[k] += mat[i * nc + k] * t;
  }
}
// mju_mulSymVecSparse
PP_HD void mulsymvecsparse(real* r, const real* mat, const real* v, int n, const int* nnz, const int* adr,
                           const int* col) {
  for (int i = 0; i < n; i++) r[i] = 0;
  for (int i = 0; i < n; i++) {
    int a = adr[i], dg = nnz[i] - 1;
    r[i] = mat[a + dg] * v[i];
    for (int k = dg - 1; k >= 0; k--) {
      int j = col[a + k];
      real x = mat[a + k];
      r[i] += x * v[j];
      r[j] += x * v[i];
    }
  }
}
PP_HD int cholfactor(real* mat, int n, real mindiag) {
  int rank = n;
  for (int j = 0; j < n; j++) {
    real tmp = mat[j * (n + 1)];
    if (j) tmp -= dotn(mat + j * n, mat + j * n, j);
    bool def = !(tmp >= mindiag);
    if (def) { tmp = mindiag; rank--; }
    mat[j * (n + 1)] = sqrt(tmp);
    if (def) { for (int i = j + 1; i < n; i++) mat[i * n + j] = 0; }
    else {
      real t = 1 / mat[j * (n + 1)];
      for (int i = j + 1; i < n; i++) mat[i * n + j] = (mat[i * n + j] - dotn(mat + i * n, mat + j * n, j)) * t;
    }
  }
  return rank;
}
PP_HD void cholsolve(real* res, const real* mat, const real* v, int n) {
  for (int i = 0; i < n; i++) res[i] = v[i];
  for (int i = 0; i < n; i++) {
    if (i) res[i] -= dotn(mat + i * n, res, i);
    res[i] /= mat[i * (n + 1)];
  }
  for (int i = n - 1; i >= 0; i--) {
    res[i] /= mat[i * (n + 1)];
    if (i > 0 && res[i] != 0) {
      real s = -res[i];
      for (int k = 0; k < i; k++) res[k] += mat[i * n + k] * s;
    }
  }
}
PP_HD int cholupdate(real* mat, real* x, int n, bool plus) {
  int rank = n;
  for (int k = 0; k < n; k++) {
    if (x[k] != 0) {
      real lkk = mat[k * (n + 1)];
      real tmp = lkk * lkk + (plus ? x[k] * x[k] : -x[k] * x[k]);
      if (!(tmp >= kMinVal)) { tmp = kMinVal; rank--; }
      real r = sqrt(tmp), c = r / lkk, cinv = 1 / c, s = x[k] / lkk;
      mat[k * (n + 1)] = r;
      real ss = plus ? s : -s;
      for (int i = k + 1; i < n; i++) {
        real mm = (mat[i * n + k] + ss * x[i]) * cinv;
        mat[i * n + k] = mm;
        x[i] = c * x[i] - s * mm;
      }
    }
  }
  return rank;
}

// ------------------------------------------------------------------ mj_constraintUpdate
// coneH: 접촉 번호별 36 칸 (null 이면 계산 안 함)
PP_HD void constraint_update_impl(int ne, int nf, int nefc, const real* D, const real* R, const real* floss,
                                  const real* jar, const int* typ, const int* id, Contact* contact, int* state,
                                  real* force, real* cost, real* coneH) {
  real s = 0;
  bool want = cost != nullptr;
  if (nefc == 0) { if (cost) *cost = 0; return; }
  for (int i = 0; i < nefc; i++) force[i] = -D[i] * jar[i];
  for (int i = 0; i < nefc;) {
    if (i < ne) { if (want) s += real(0.5) * D[i] * jar[i] * jar[i]; state[i] = ST_QUADRATIC; i++; continue; }
    if (i < ne + nf) {
      if (jar[i] <= -R[i] * floss[i]) {
        if (want) s += real(-0.5) * R[i] * floss[i] * floss[i] - floss[i] * jar[i];
        force[i] = floss[i]; state[i] = ST_LINEARNEG;
      } else if (jar[i] >= R[i] * floss[i]) {
        if (want) s += real(-0.5) * R[i] * floss[i] * floss[i] + floss[i] * jar[i];
        force[i] = -floss[i]; state[i] = ST_LINEARPOS;
      } else {
        if (want) s += real(0.5) * D[i] * jar[i] * jar[i];
        state[i] = ST_QUADRATIC;
      }
      i++; continue;
    }
    if (typ[i] != CNSTR_CONTACT_ELLIPTIC) {
      if (jar[i] >= 0) { force[i] = 0; state[i] = ST_SATISFIED; }
      else { if (want) s += real(0.5) * D[i] * jar[i] * jar[i]; state[i] = ST_QUADRATIC; }
      i++; continue;
    }
    int cid = id[i];
    const Contact& con = contact[cid];
    real mu = con.mu;
    const real* fr = con.friction;
    int dim = con.dim;
    real u[6];
    u[0] = jar[i] * mu;
    for (int j = 1; j < dim; j++) u[j] = jar[i + j] * fr[j - 1];
    real n = u[0], t = normn(u + 1, dim - 1);
    if (n >= mu * t || (t <= 0 && n >= 0)) {
      for (int j = 0; j < dim; j++) force[i + j] = 0;
      state[i] = ST_SATISFIED;
    } else if (mu * n + t <= 0 || (t <= 0 && n < 0)) {
      if (want) for (int j = 0; j < dim; j++) s += real(0.5) * D[i + j] * jar[i + j] * jar[i + j];
      state[i] = ST_QUADRATIC;
    } else {
      real dm = D[i] / (mu * mu * (1 + mu * mu)), nmt = n - mu * t;
      if (want) s += real(0.5) * dm * nmt * nmt;
      real uh[5];
      for (int j = 1; j < dim; j++) uh[j - 1] = u[j] / t;
      force[i] = -dm * nmt * mu;
      for (int j = 1; j < dim; j++) force[i + j] = -force[i] * uh[j - 1] * fr[j - 1];
      state[i] = ST_CONE;
      if (coneH) {
        real* h = coneH + 36 * cid;
        h[0] = 1;
        for (int j = 1; j < dim; j++) h[j] = -mu * uh[j - 1];
        real scl = mu * (n / t);
        for (int k = 1; k < dim; k++)
          for (int j = k; j < dim; j++) h[k * dim + j] = scl * uh[j - 1] * uh[k - 1];
        scl = mu * mu - scl;
        for (int j = 1; j < dim; j++) h[j * (dim + 1)] += scl;
        for (int k = 0; k < dim; k++) {
          real sc = dm * (k == 0 ? mu : fr[k - 1]);
          for (int j = k; j < dim; j++) h[k * dim + j] *= sc * (j == 0 ? mu : fr[j - 1]);
        }
        for (int k = 0; k < dim; k++)
          for (int j = k + 1; j < dim; j++) h[j * dim + k] = h[k * dim + j];
      }
    }
    for (int j = 1; j < dim; j++) state[i + j] = state[i];
    i += dim;
  }
  if (cost) *cost = s;
}

// ------------------------------------------------------------------ Newton
struct Pnt { real alpha, cost, deriv[2]; };

struct Primal {
  int nv, ne, nf, nefc;
  bool elliptic;
  Contact* contact;
  real* coneH;
  real *qfrc_smooth, *qacc_smooth, *qacc, *qfrc_constraint, *Ma, *Mv, *grad, *Mgrad, *search, *cholupd, *qldinv;
  const int *Mnnz, *Madr, *Mcol;
  const real *Mm, *qld;
  real *D, *R, *floss, *aref, *force, *jaref, *jv, *dvec, *quad, *J, *L, *Lcone, *ltj;
  int *id, *typ, *state, *oldstate;
  real cost, quad_gauss[3], scale;
  int nactive, ncone, nupdate, lsiter;

  PP_HD void update_constraint(bool flg_cone) {
    real c = 0;
    constraint_update_impl(ne, nf, nefc, D, R, floss, jaref, typ, id, contact, state, force, &c,
                           flg_cone ? coneH : nullptr);
    cost = c;
    mulmattvec(qfrc_constraint, J, force, nefc, nv);
    nactive = ncone = 0;
    for (int i = 0; i < nefc; i++) { nactive += state[i] != ST_SATISFIED; ncone += state[i] == ST_CONE; }
    real g = 0;
    for (int i = 0; i < nv; i++) g += real(0.5) * (Ma[i] - qfrc_smooth[i]) * (qacc[i] - qacc_smooth[i]);
    quad_gauss[0] = g;
    cost += g;
  }
  PP_HD void update_grad() { for (int i = 0; i < nv; i++) grad[i] = Ma[i] - qfrc_smooth[i] - qfrc_constraint[i]; }
  PP_HD void update_mgrad(bool newton) {
    if (newton) cholsolve(Mgrad, ncone ? Lcone : L, grad, nv);
    else { for (int i = 0; i < nv; i++) Mgrad[i] = grad[i]; solve_ld(Mgrad, qld, qldinv, nv, Mnnz, Madr, Mcol); }
  }
  PP_HD void build_h() {
    for (int i = 0; i < nv * nv; i++) L[i] = 0;
    for (int jr = 0; jr < nefc; jr++) {
      real dj = dvec[jr];
      if (dj == 0) continue;
      const real* row = J + jr * nv;
      for (int i = 0; i < nv; i++) {
        real t = row[i];
        if (t != 0) { real s = t * dj; for (int k = 0; k <= i; k++) L[i * nv + k] += row[k] * s; }
      }
    }
    for (int i = 0; i < nv; i++)
      for (int a = Madr[i]; a < Madr[i] + Mnnz[i]; a++) L[i * nv + Mcol[a]] += Mm[a];
  }
  PP_HD void make_hessian() {
    for (int i = 0; i < nefc; i++) dvec[i] = state[i] == ST_QUADRATIC ? D[i] : 0;
    build_h();
  }
  PP_HD void hessian_cone() {
    for (int i = 0; i < nv * nv; i++) Lcone[i] = L[i];
    for (int i = 0; i < nefc;) {
      if (state[i] == ST_CONE) {
        int cid = id[i], dim = contact[cid].dim;
        real loc[36];
        for (int k = 0; k < dim * dim; k++) loc[k] = coneH[36 * cid + k];
        cholfactor(loc, dim, kMinVal);
        for (int k = 0; k < dim * nv; k++) ltj[k] = 0;
        for (int r = 0; r < dim; r++)
          for (int c = 0; c <= r; c++) {
            real s = loc[r * dim + c];
            for (int k = 0; k < nv; k++) ltj[c * nv + k] += J[(i + r) * nv + k] * s;
          }
        for (int r = 0; r < dim; r++) cholupdate(Lcone, ltj + r * nv, nv, true);
        nupdate += dim;
        i += dim;
      } else i++;
    }
  }
  PP_HD void factorize_hessian(bool recompute) {
    if (recompute) make_hessian();
    cholfactor(L, nv, kMinVal);
    if (ncone) hessian_cone();
    nupdate = nefc;
  }
  PP_HD void hessian_incremental() {
    nupdate = 0;
    for (int i = 0; i < nefc; i++) {
      int o = oldstate[i], n = state[i];
      int flag = (o != ST_QUADRATIC && n == ST_QUADRATIC) ? 1 : ((o == ST_QUADRATIC && n != ST_QUADRATIC) ? 0 : -1);
      if (flag != -1) {
        real s = sqrt(D[i]);
        for (int k = 0; k < nv; k++) cholupd[k] = J[i * nv + k] * s;
        int rank = cholupdate(L, cholupd, nv, flag == 1);
        nupdate++;
        if (rank < nv) { factorize_hessian(true); return; }
      }
    }
    if (ncone) hessian_cone();
  }
  PP_HD void prepare() {
    const real* v = search;
    quad_gauss[1] = dotn(v, Ma, nv) - dotn(qfrc_smooth, v, nv);
    quad_gauss[2] = real(0.5) * dotn(v, Mv, nv);
    for (int i = 0; i < nefc;) {
      const real *dd = D + i, *jvv = jv + i, *ja = jaref + i;
      real* q = quad + 3 * i;
      real dj0 = dd[0] * ja[0];
      q[0] = ja[0] * dj0;
      q[1] = jvv[0] * dj0;
      q[2] = jvv[0] * dd[0] * jvv[0];
      int step = 1;
      if (typ[i] == CNSTR_CONTACT_ELLIPTIC) {
        const Contact& con = contact[id[i]];
        int dim = con.dim;
        real mu = con.mu, uu = 0;
        for (int j = 1; j < dim; j++) {
          real djj = dd[j] * ja[j];
          q[0] += ja[j] * djj;
          q[1] += jvv[j] * djj;
          q[2] += jvv[j] * dd[j] * jvv[j];
          real uj = ja[j] * con.friction[j - 1];
          uu += uj * uj;
        }
        q[3] = ja[0] * mu;
        q[4] = jvv[0] * mu;
        q[5] = sqrt(uu);
        q[6] = dd[0] / ((mu * mu) * (1 + (mu * mu)));
        step = dim;
      }
      q[0] *= real(0.5);
      q[2] *= real(0.5);
      i += step;
    }
  }
  static PP_HD real fcost(real x, real f, real rf, real d) {
    if (-rf < x && x < rf) return real(0.5) * d * x * x;
    if (x <= -rf) return f * (real(-0.5) * rf - x);
    return f * (real(-0.5) * rf + x);
  }
  static PP_HD real fcostdif(real st, real x, real f, real rf, real d) {
    int ss = (-rf < st && st < rf) ? 0 : (st <= -rf ? -1 : 1);
    int sx = (-rf < x && x < rf) ? 0 : (x <= -rf ? -1 : 1);
    if (ss == 0 && sx == 0) return real(0.5) * d * (x - st) * (x + st);
    if (ss == -1 && sx == -1) return f * (st - x);
    if (ss == 1 && sx == 1) return f * (x - st);
    return fcost(x, f, rf, d) - fcost(st, f, rf, d);
  }
  static PP_HD int zone(real u, real t, real mu) {
    if (t <= 0) return u < 0 ? 2 : 1;
    if (u >= mu * t) return 1;
    if (mu * u + t <= 0) return 2;
    return 3;
  }
  static PP_HD real ecostdif(const real* q, real alpha, real mu, real n, real t, real tsd) {
    real u0 = q[3], v0 = q[4], t0 = q[5], dm = q[6];
    int z0 = zone(u0, t0, mu), za = (t <= 0) ? (n < 0 ? 2 : 1) : (n >= mu * t ? 1 : (mu * n + t <= 0 ? 2 : 3));
    if (z0 == 1 && za == 1) return 0;
    if (z0 == 2 && za == 2) return alpha * alpha * q[2] + alpha * q[1];
    if (z0 == 3 && za == 3) {
      real td = tsd / (t + t0), rd = alpha * v0 - mu * td, r0 = u0 - mu * t0;
      return real(0.5) * dm * rd * (2 * r0 + rd);
    }
    if (z0 == 3 && za == 2) { real dq = alpha * (alpha * q[2] + q[1]), b0 = mu * u0 + t0; return dq + real(0.5) * dm * b0 * b0; }
    if (z0 == 2 && za == 3) { real dq = alpha * (alpha * q[2] + q[1]), b = mu * n + t; return dq - real(0.5) * dm * b * b; }
    if (z0 == 1 && za == 2) return alpha * alpha * q[2] + alpha * q[1] + q[0];
    if (z0 == 1 && za == 3) { real r = n - mu * t; return real(0.5) * dm * r * r; }
    if (z0 == 3 && za == 1) { real r0 = u0 - mu * t0; return real(-0.5) * dm * r0 * r0; }
    if (z0 == 2 && za == 1) return -q[0];
    return 0;
  }
  PP_HD void eval(Pnt& p) {
    real alpha = p.alpha, cost_ = 0, d0 = 0, d1 = 0;
    real qt[3] = {0, quad_gauss[1], quad_gauss[2]};
    for (int i = 0; i < nefc;) {
      if (i < ne) { qt[1] += quad[3 * i + 1]; qt[2] += quad[3 * i + 2]; i++; continue; }
      if (i < ne + nf) {
        real st = jaref[i], dir = jv[i], x = st + alpha * dir, f = floss[i], dd = D[i], rf = R[i] * f;
        cost_ += fcostdif(st, x, f, rf, dd);
        if (-rf < x && x < rf) { d0 += dd * x * dir; d1 += dd * dir * dir; }
        else if (x <= -rf) d0 += -f * dir;
        else d0 += f * dir;
        i++; continue;
      }
      if (typ[i] == CNSTR_CONTACT_ELLIPTIC) {
        const Contact& con = contact[id[i]];
        const real* fr = con.friction;
        int dim = con.dim;
        real mu = con.mu;
        const real* q = quad + 3 * i;
        real u0 = q[3], v0 = q[4], dm = q[6], n = u0 + alpha * v0;
        real vv[5], ww[5], tsqr = 0, wv = 0, tsd = 0;
        for (int j = 0; j < dim - 1; j++) {
          real uj = jaref[i + j + 1] * fr[j], vj = jv[i + j + 1] * fr[j], wj = uj + alpha * vj;
          vv[j] = vj; ww[j] = wj; tsqr += wj * wj; wv += wj * vj; tsd += alpha * vj * (uj + wj);
        }
        real t = sqrt(tsqr);
        cost_ += ecostdif(q, alpha, mu, n, t, tsd);
        if (tsqr <= 0) {
          if (n < 0) { d0 += 2 * alpha * q[2] + q[1]; d1 += 2 * q[2]; }
        } else if (n >= mu * t) {
        } else if (mu * n + t <= 0) {
          d0 += 2 * alpha * q[2] + q[1]; d1 += 2 * q[2];
        } else {
          real wh[5], det = 0;
          for (int j = 0; j < dim - 1; j++) wh[j] = ww[j] / t;
          for (int j = 0; j < dim - 1; j++)
            for (int k = j + 1; k < dim - 1; k++) { real djk = wh[j] * vv[k] - wh[k] * vv[j]; det += djk * djk; }
          real n1 = v0, t1 = wv / t;
          d0 += dm * (n - mu * t) * (n1 - mu * t1);
          d1 += dm * ((n1 - mu * t1) * (n1 - mu * t1) + (n / t - mu) * (-mu * det));
        }
        i += dim;
      } else {
        real st = jaref[i], x = st + alpha * jv[i], c0 = st < 0 ? quad[3 * i] : 0;
        if (x < 0) { qt[0] += quad[3 * i] - c0; qt[1] += quad[3 * i + 1]; qt[2] += quad[3 * i + 2]; }
        else cost_ -= c0;
        i++;
      }
    }
    cost_ += alpha * alpha * qt[2] + alpha * qt[1] + qt[0];
    d0 += 2 * alpha * qt[2] + qt[1];
    d1 += 2 * qt[2];
    if (d1 <= 0) d1 = kMinVal;
    p.cost = cost_; p.deriv[0] = d0; p.deriv[1] = d1;
    lsiter++;
  }
  PP_HD int update_bracket(Pnt& p, const Pnt* cand, Pnt& pnext) {
    int flag = 0;
    for (int k = 0; k < 3; k++) {
      const Pnt& c = cand[k];
      if (p.deriv[0] < 0 && c.deriv[0] < 0 && p.deriv[0] < c.deriv[0]) { p = c; flag = 1; }
      else if (p.deriv[0] > 0 && c.deriv[0] > 0 && p.deriv[0] > c.deriv[0]) { p = c; flag = 2; }
    }
    if (flag) { pnext.alpha = p.alpha - p.deriv[0] / p.deriv[1]; eval(pnext); }
    return flag;
  }
  PP_HD void linesearch(real tol, int lsmax, real* alpha_out, real* impr) {
    lsiter = 0;
    real snorm = normn(search, nv);
    if (snorm < kMinVal) { *alpha_out = 0; *impr = 0; return; }
    real gtol = tol * snorm / scale;
    mulsymvecsparse(Mv, Mm, search, nv, Mnnz, Madr, Mcol);
    mulmatvec(jv, J, search, nefc, nv);
    prepare();
    Pnt p0{0, 0, {0, 0}};
    eval(p0);
    Pnt p1{p0.alpha - p0.deriv[0] / p0.deriv[1], 0, {0, 0}};
    eval(p1);
    if (fabs(p1.deriv[0]) < gtol && (p1.alpha == 0 || p1.cost < 0)) { *alpha_out = p1.alpha; *impr = -p1.cost; return; }
    real dir = p1.deriv[0] < 0 ? 1 : -1;
    Pnt p2 = p0;
    while (p1.deriv[0] * dir <= -gtol && lsiter < lsmax) {
      p2 = p1;
      p1.alpha -= p1.deriv[0] / p1.deriv[1];
      eval(p1);
      if (fabs(p1.deriv[0]) < gtol && p1.cost < 0) { *alpha_out = p1.alpha; *impr = -p1.cost; return; }
    }
    if (lsiter >= lsmax) { *alpha_out = p1.alpha; *impr = -p1.cost; return; }
    Pnt p2next = p1;
    Pnt p1next{p1.alpha - p1.deriv[0] / p1.deriv[1], 0, {0, 0}};
    eval(p1next);
    while (lsiter < lsmax) {
      Pnt pmid{real(0.5) * (p1.alpha + p2.alpha), 0, {0, 0}};
      eval(pmid);
      Pnt cand[3] = {p1next, p2next, pmid};
      real best = 0;
      int bi = -1;
      for (int k = 0; k < 3; k++)
        if (fabs(cand[k].deriv[0]) < gtol && (bi == -1 || cand[k].cost < best)) { best = cand[k].cost; bi = k; }
      if (bi >= 0) { *alpha_out = cand[bi].alpha; *impr = -cand[bi].cost; return; }
      int b1 = update_bracket(p1, cand, p1next);
      int b2 = update_bracket(p2, cand, p2next);
      if (!b1 && !b2) { *alpha_out = pmid.alpha; *impr = -pmid.cost; return; }
    }
    if (p1.cost <= p2.cost && p1.cost < 0) { *alpha_out = p1.alpha; *impr = -p1.cost; }
    else if (p2.cost <= p1.cost && p2.cost < 0) { *alpha_out = p2.alpha; *impr = -p2.cost; }
    else { *alpha_out = 0; *impr = 0; }
  }
};

// mj_solPrimal (Newton). island < 0 이면 전체. 반복 수.
PP_HD int sol_newton(const GModel& m, W& d, int island, int maxiter) {
  int nvall = m.nv, *I = d.isl_i;
  int nv, ne, nf, nefc;
  int *dofs = d.s_dofs, *efcs = d.s_efcs;
  if (island < 0) {
    nv = nvall; ne = d.cnt[C_NE]; nf = d.cnt[C_NF]; nefc = d.cnt[C_NEFC];
    for (int k = 0; k < nv; k++) dofs[k] = k;
    for (int k = 0; k < nefc; k++) efcs[k] = k;
  } else {
    nv = I[ISL(m, ISL_NV, island)]; ne = I[ISL(m, ISL_NE, island)]; nf = I[ISL(m, ISL_NF, island)]; nefc = I[ISL(m, ISL_NEFC, island)];
    int da = I[ISL(m, ISL_IDOFADR, island)], ea = I[ISL(m, ISL_IEFCADR, island)];
    for (int k = 0; k < nv; k++) dofs[k] = d.map_idof2dof[da + k];
    for (int k = 0; k < nefc; k++) efcs[k] = d.map_iefc2efc[ea + k];
  }
  // M 블록 (열 = 섬 안 번호): map_dof2idof - idofadr
  int* loc = d.s_iefc;  // 임시 아님: dof→지역 (nv 칸이면 충분하지 않을 수 있어 아래에서 직접)
  (void)loc;
  int a = 0;
  for (int r = 0; r < nv; r++) {
    int g = dofs[r], n = m.M_rownnz[g], ga = m.M_rowadr[g];
    d.s_Mnnz[r] = n;
    d.s_Madr[r] = a;
    for (int k = 0; k < n; k++) {
      int gc = m.M_colind[ga + k];
      int lc = island < 0 ? gc : d.map_dof2idof[gc] - I[ISL(m, ISL_IDOFADR, island)];
      d.s_Mcol[a] = lc;
      d.s_Mblk[a] = d.M[ga + k];
      d.s_qld[a] = d.qLD[ga + k];
      a++;
    }
  }
  for (int r = 0; r < nefc; r++)
    for (int c = 0; c < nv; c++) d.s_J[r * nv + c] = d.efc_J[efcs[r] * nvall + dofs[c]];
  real* V = d.s_dof;
  real* E = d.s_efc;
  Primal c;
  c.nv = nv; c.ne = ne; c.nf = nf; c.nefc = nefc;
  c.elliptic = m.cone == 1;
  c.contact = d.contact;
  c.coneH = d.s_coneH;
  c.qfrc_smooth = V; c.qacc_smooth = V + nv; c.qacc = V + 2 * nv; c.qfrc_constraint = V + 3 * nv;
  c.Ma = V + 4 * nv; c.Mv = V + 5 * nv; c.grad = V + 6 * nv; c.Mgrad = V + 7 * nv; c.search = V + 8 * nv;
  c.cholupd = V + 9 * nv; c.qldinv = V + 10 * nv;
  c.Mnnz = d.s_Mnnz; c.Madr = d.s_Madr; c.Mcol = d.s_Mcol; c.Mm = d.s_Mblk; c.qld = d.s_qld;
  c.D = E; c.R = E + nefc; c.floss = E + 2 * nefc; c.aref = E + 3 * nefc; c.force = E + 4 * nefc;
  c.jaref = E + 5 * nefc; c.jv = E + 6 * nefc; c.dvec = E + 7 * nefc;
  c.quad = d.s_quad; c.J = d.s_J; c.L = d.s_L; c.Lcone = d.s_Lcone; c.ltj = d.s_ltj;
  c.id = d.s_iefc; c.typ = d.s_oldstate + 0;  // 아래에서 다시 잡는다
  // 정수 efc 배열: id, typ, state, oldstate
  c.id = d.s_iefc; c.state = d.s_state; c.oldstate = d.s_oldstate;
  int* typbuf = (int*)(E + 8 * nefc);  // nefc 정수 = nefc/2 real 칸
  c.typ = typbuf;
  for (int k = 0; k < nv; k++) {
    int g = dofs[k];
    c.qfrc_smooth[k] = d.qfrc_smooth[g]; c.qacc_smooth[k] = d.qacc_smooth[g]; c.qacc[k] = d.qacc[g];
    c.qfrc_constraint[k] = 0; c.qldinv[k] = d.qLDiagInv[g];
  }
  for (int k = 0; k < nefc; k++) {
    int e = efcs[k];
    c.D[k] = d.efc_D[e]; c.R[k] = d.efc_R[e]; c.floss[k] = d.efc_frictionloss[e]; c.aref[k] = d.efc_aref[e];
    c.force[k] = d.efc_force[e]; c.id[k] = d.efc_id[e]; c.typ[k] = d.efc_type[e]; c.state[k] = d.efc_state[e];
  }
  int iter = 0;
  if (island >= 0 && nefc == 0) {
    for (int k = 0; k < nv; k++) c.qacc[k] = c.qacc_smooth[k];
  } else {
    real tol = m.tolerance;
    mulsymvecsparse(c.Ma, c.Mm, c.qacc, nv, c.Mnnz, c.Madr, c.Mcol);
    mulmatvec(c.jaref, c.J, c.qacc, nefc, nv);
    for (int i = 0; i < nefc; i++) c.jaref[i] -= c.aref[i];
    c.update_constraint(c.elliptic);
    c.update_grad();
    real trace = 0;
    for (int k = 0; k < nv; k++) { int g = dofs[k]; trace += d.M[m.M_rowadr[g] + m.M_rownnz[g] - 1]; }
    c.scale = 1 / mmax(kMinVal, trace);
    real scale = c.scale;
    c.update_mgrad(false);
    bool flg_gap = mmax(real(0.5) * scale * dotn(c.grad, c.Mgrad, nv), 0) < tol;
    bool flg_grad = scale * normn(c.grad, nv) < tol;
    bool done = flg_gap && flg_grad;
    if (!done) {
      c.make_hessian();
      c.factorize_hessian(false);
      c.update_mgrad(true);
      done = flg_grad && mmax(real(0.5) * scale * dotn(c.grad, c.Mgrad, nv), 0) < tol;
    }
    if (!done) for (int i = 0; i < nv; i++) c.search[i] = c.Mgrad[i] * -1;
    while (!done && iter < maxiter) {
      real alpha, impr;
      c.linesearch(tol * m.ls_tolerance, m.ls_iterations, &alpha, &impr);
      if (alpha == 0) break;
      for (int i = 0; i < nv; i++) c.qacc[i] += c.search[i] * alpha;
      for (int i = 0; i < nv; i++) c.Ma[i] += c.Mv[i] * alpha;
      for (int i = 0; i < nefc; i++) c.jaref[i] += c.jv[i] * alpha;
      for (int i = 0; i < nefc; i++) c.oldstate[i] = c.state[i];
      c.update_constraint(c.elliptic);
      c.hessian_incremental();
      c.update_grad();
      c.update_mgrad(true);
      real improvement = scale * impr, gradient = scale * normn(c.grad, nv);
      real decrement = mmax(real(0.5) * scale * dotn(c.grad, c.Mgrad, nv), 0);
      iter++;
      if ((improvement > 0 && improvement < tol) || gradient < tol || decrement < tol) break;
      for (int i = 0; i < nv; i++) c.search[i] = c.Mgrad[i] * -1;
    }
  }
  for (int k = 0; k < nv; k++) { int g = dofs[k]; d.qacc[g] = c.qacc[k]; d.qfrc_constraint[g] = c.qfrc_constraint[k]; }
  for (int k = 0; k < nefc; k++) {
    int e = efcs[k];
    d.efc_force[e] = c.force[k];
    if (island < 0) d.efc_state[e] = c.state[k];  // 섬 풀이는 efc_state 를 되돌리지 않는다 (MuJoCo 와 같음)
  }
  return iter;
}

// warmstart 의 mj_constraintUpdate (전체)
PP_HD real constraint_update_all(const GModel& m, W& d, const real* jar) {
  real cost = 0;
  constraint_update_impl(d.cnt[C_NE], d.cnt[C_NF], d.cnt[C_NEFC], d.efc_D, d.efc_R, d.efc_frictionloss, jar,
                         d.efc_type, d.efc_id, d.contact, d.efc_state, d.efc_force, &cost, nullptr);
  mulmattvec(d.qfrc_constraint, d.efc_J, d.efc_force, d.cnt[C_NEFC], m.nv);
  return cost;
}

PP_HD void fwd_constraint(const GModel& m, W& d) {
  int nv = m.nv, nefc = d.cnt[C_NEFC];
  for (int i = 0; i < nv; i++) d.qfrc_constraint[i] = 0;
  for (int k = 0; k < m.ntree; k++) d.isl_i[ISL(m, ISL_NITER, k)] = 0;
  d.cnt[C_NITER] = 0;
  if (!nefc) { for (int i = 0; i < nv; i++) d.qacc[i] = d.qacc_smooth[i]; return; }
  mulmatvec(d.efc_b, d.efc_J, d.qacc_smooth, nefc, nv);
  for (int i = 0; i < nefc; i++) d.efc_b[i] -= d.efc_aref[i];
  // warmstart
  if (!disabled(m, DSBL_WARMSTART)) {
    real *jar = d.s_efc + 9 * nefc, *da = d.s_dof + 11 * nv, *Mda = d.s_dof + 12 * nv;
    for (int i = 0; i < nv; i++) d.qacc[i] = d.qacc_warmstart[i];
    mulmatvec(jar, d.efc_J, d.qacc_warmstart, nefc, nv);
    for (int i = 0; i < nefc; i++) jar[i] -= d.efc_aref[i];
    real cws = constraint_update_all(m, d, jar);
    for (int i = 0; i < nv; i++) da[i] = d.qacc_warmstart[i] - d.qacc_smooth[i];
    mulsymvecsparse(Mda, d.M, da, nv, m.M_rownnz, m.M_rowadr, m.M_colind);
    cws += real(0.5) * dotn(da, Mda, nv);
    real csm = constraint_update_all(m, d, d.efc_b);
    if (cws > csm) for (int i = 0; i < nv; i++) d.qacc[i] = d.qacc_smooth[i];
    if (d.cnt[C_NISLAND] > 0)
      for (int i = d.isl_i[0]; i < nv; i++) { int g = d.map_idof2dof[i]; d.qacc[g] = d.qacc_smooth[g]; }
  } else {
    for (int i = 0; i < nv; i++) d.qacc[i] = d.qacc_smooth[i];
    for (int i = 0; i < nefc; i++) d.efc_force[i] = 0;
  }
  int nis = d.cnt[C_NISLAND];
  if (!disabled(m, DSBL_ISLAND) && nis > 0) {
    for (int is = 0; is < nis; is++) d.isl_i[ISL(m, ISL_NITER, is)] += sol_newton(m, d, is, m.iterations);
  } else {
    d.isl_i[ISL(m, ISL_NITER, 0)] += sol_newton(m, d, -1, m.iterations);
  }
  d.cnt[C_NITER] = d.isl_i[ISL(m, ISL_NITER, 0)];
}

}  // namespace PP_NS
}  // namespace pp
