// 볼록 충돌 (MuJoCo engine_collision_convex.c): mjc_Convex (nativeccd GJK/EPA + 다점),
// mjc_PlaneConvex (평면-메시: 가장 깊은 꼭짓점 + 그 다각형 면을 4점으로).
// 작업 공간은 세계의 s_col (CcdScratch).
#pragma once
#include "collide_gjk.h"

namespace pp {
namespace PP_NS {

// mjc_penetration (nativeccd). con[0..n) 에 쓰고 n 을 돌려준다.
PP_HD int cx_penetration(const GModel& m, CcdScratch& s, CcdObj& o1, CcdObj& o2, PreContact* con, int nconmax,
                         real margin) {
  CcdConfig cfg;
  // ccd_iterations 는 kCcdMaxIter 로 자른다 (다면체 용량)
  cfg.max_iterations = m.ccd_iterations < kCcdMaxIter ? m.ccd_iterations : kCcdMaxIter;
  cfg.tolerance = m.ccd_tolerance;
  cfg.max_contacts = nconmax;
  cfg.dist_cutoff = 0;
  CcdStatus& st = s.st;
  cx_status_init(st);
  real dist = cx_ccd(cfg, s, o1, o2);
  if (dist < 0) {
    for (int i = 0; i < st.nx; i++) {
      const real* x1 = st.x1 + 3 * i;
      const real* x2 = st.x2 + 3 * i;
      PreContact& c = con[i];
      cx_V pos = cx_add3(x1, x2);
      c.pos[0] = pos.x[0] * (real)0.5; c.pos[1] = pos.x[1] * (real)0.5; c.pos[2] = pos.x[2] * (real)0.5;
      cx_set(c.normal, cx_sub3(x1, x2));
      normalize3(c.normal);
      c.dist = margin + st.dist[i];
      c.tangent[0] = 0; c.tangent[1] = 0; c.tangent[2] = 0;
    }
    return st.nx;
  }
  return 0;
}

// origin 둘레로 틀을 돌린다
PP_HD void cx_rotate_frame(const real* origin, const real* rot, real* xmat, real* xpos) {
  mulmatmat3(xmat, rot, xmat);
  real rel[3], v[3];
  sub3(rel, origin, xpos);
  mulmatvec3(v, rot, rel);
  v[0] -= rel[0]; v[1] -= rel[1]; v[2] -= rel[2];
  xpos[0] -= v[0]; xpos[1] -= v[1]; xpos[2] -= v[2];
}

PP_HD int cx_max_contacts(const GModel& m, int t1, int t2) {
  if (t1 == GEOM_BOX && t2 == GEOM_BOX) return 8;
  if (disabled(m, DSBL_MULTICCD)) return 1;
  bool f1 = t1 == GEOM_BOX || t1 == GEOM_MESH || t1 == GEOM_CYLINDER;
  bool f2 = t2 == GEOM_BOX || t2 == GEOM_MESH || t2 == GEOM_CYLINDER;
  bool e1 = t1 == GEOM_CAPSULE;
  bool e2 = t2 == GEOM_CAPSULE;
  if (f1 && f2) return 4;
  if ((e1 && f2) || (f1 && e2) || (e1 && e2)) return 2;
  return 1;
}

// mjc_Convex
PP_HD int convex(const GModel& m, const W& d, PreContact* con, int g1, int g2, real margin) {
  CcdScratch& s = *(CcdScratch*)d.s_col;
  CcdObj o1, o2;
  cx_init_obj(o1, m, d, g1, margin);
  cx_init_obj(o2, m, d, g2, margin);
  int maxc = cx_max_contacts(m, o1.geom_type, o2.geom_type);
  bool ell1 = o1.geom_type == GEOM_ELLIPSOID || o1.geom_type == GEOM_SPHERE;
  bool ell2 = o2.geom_type == GEOM_ELLIPSOID || o2.geom_type == GEOM_SPHERE;
  int ncon = cx_penetration(m, s, o1, o2, con, maxc, margin);
  if (maxc > 1 || ell1 || ell2) return ncon;
  if (ncon == 1 && !disabled(m, DSBL_MULTICCD)) {
    // 접촉 법선에 수직인 두 축으로 조금씩 돌려 접촉을 더 찾는다
    real tolerance = (real)1e-3 * mmin(m.geom_rbound[g1], m.geom_rbound[g2]);
    real frame[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    copy3(frame, con[0].normal);
    makeframe(frame);
    const real angles[2] = {(real)-1e-3, (real)1e-3};
    for (int ia = 0; ia < 2; ia++) {
      const real* axis = frame + 3 + 3 * ia;
      for (int ja = 0; ja < 2; ja++) {
        real q[4], rot[9], inv[9], p0[3];
        axisangle2quat(q, axis, angles[ja]);
        quat2mat(rot, q);
        copy3(p0, con[0].pos);
        cx_rotate_frame(p0, rot, o1.mat, o1.pos);
        inv[0] = rot[0]; inv[1] = rot[3]; inv[2] = rot[6];
        inv[3] = rot[1]; inv[4] = rot[4]; inv[5] = rot[7];
        inv[6] = rot[2]; inv[7] = rot[5]; inv[8] = rot[8];
        cx_rotate_frame(p0, inv, o2.mat, o2.pos);
        int n = cx_penetration(m, s, o1, o2, con + ncon, 1, margin);
        if (n > 0) {
          const real* last = con[ncon].pos;
          bool distinct = true;
          for (int i = 0; i < ncon; i++) {
            if (!(dist3(con[i].pos, last) > tolerance)) {
              distinct = false;
              break;
            }
          }
          if (distinct) {
            con[ncon].dist = con[0].dist;
            ncon++;
          }
        }
        copy3(o1.pos, d.geom_xpos + 3 * g1);
        copy9(o1.mat, d.geom_xmat + 9 * g1);
        copy3(o2.pos, d.geom_xpos + 3 * g2);
        copy9(o2.mat, d.geom_xmat + 9 * g2);
      }
    }
  }
  return ncon;
}

PP_HD real cx_area4f(const float* hull, const int* idx, int a, int b, int c, int dd) {
  real pa[3] = {(real)hull[3 * idx[a]], (real)hull[3 * idx[a] + 1], (real)hull[3 * idx[a] + 2]};
  real pb[3] = {(real)hull[3 * idx[b]], (real)hull[3 * idx[b] + 1], (real)hull[3 * idx[b] + 2]};
  real pc[3] = {(real)hull[3 * idx[c]], (real)hull[3 * idx[c] + 1], (real)hull[3 * idx[c] + 2]};
  real pd[3] = {(real)hull[3 * idx[dd]], (real)hull[3 * idx[dd] + 1], (real)hull[3 * idx[dd] + 2]};
  cx_V ca = cx_sub3(pa, pc);
  cx_V db = cx_sub3(pb, pd);
  cx_V cr = cx_cross3(ca.x, db.x);
  return (real)0.5 * norm3(cr.x);
}

// 꼭짓점 a 를 포함하는 넓이가 큰 사각형 (다각형 꼭짓점 번호 4 개)
PP_HD int cx_hull4f(int* res, const float* hull, const int* idx, int n, int a) {
  int b = (a + 1) % n, c = (a + 2) % n, dd = (a + 3) % n;
  res[0] = a; res[1] = b; res[2] = c; res[3] = dd;
  if (n <= 4) return n;
  real mm = cx_area4f(hull, idx, a, b, c, dd);
  for (;;) {
    int dn = (dd + 1) % n;
    real mn = cx_area4f(hull, idx, a, b, c, dn);
    if (mn <= mm) break;
    dd = dn;
    mm = mn;
    res[0] = a; res[1] = b; res[2] = c; res[3] = dd;
    for (;;) {
      int cn = (c + 1) % n;
      real mn2 = cx_area4f(hull, idx, a, b, cn, dd);
      if (mn2 <= mm) break;
      c = cn;
      mm = mn2;
      res[0] = a; res[1] = b; res[2] = c; res[3] = dd;
    }
    for (;;) {
      int bn = (b + 1) % n;
      real mn2 = cx_area4f(hull, idx, a, bn, c, dd);
      if (mn2 <= mm) break;
      b = bn;
      mm = mn2;
      res[0] = a; res[1] = b; res[2] = c; res[3] = dd;
    }
  }
  return 4;
}

// mjc_PlaneConvex
PP_HD int plane_convex(const GModel& m, const W& d, PreContact* con, int g1, int g2, real margin) {
  const real* pos1 = d.geom_xpos + 3 * g1;
  const real* mat1 = d.geom_xmat + 9 * g1;
  const real* pos2 = d.geom_xpos + 3 * g2;
  const real* mat2 = d.geom_xmat + 9 * g2;
  real normal[3] = {mat1[2], mat1[5], mat1[8]};
  CcdObj obj;
  cx_init_obj(obj, m, d, g2, 0);
  real dir[3] = {-mat1[2], -mat1[5], -mat1[8]};
  real v[3];
  cx_obj_support(v, obj, dir);
  real diff[3];
  sub3(diff, v, pos1);
  real dist = dot3(normal, diff);
  if (dist > margin) return 0;
  {
    PreContact& c = con[0];
    copy3(c.pos, v);
    addtoscl3(c.pos, normal, (real)-0.5 * dist);
    c.dist = dist;
    copy3(c.normal, normal);
    c.tangent[0] = 0; c.tangent[1] = 0; c.tangent[2] = 0;
  }
  int did = m.geom_dataid[g2];
  if (did == -1 || (obj.has_mesh ? obj.mesh.polynum : 0) == 0 || obj.vertindex < 0) return 1;
  int vertadr = m.mesh_vertadr[did];
  int polyadr = m.mesh_polyadr[did];
  int pmadr = m.mesh_polymapadr[vertadr + obj.vertindex];
  int pmnum = m.mesh_polymapnum[vertadr + obj.vertindex];
  int best_poly = -1;
  real best_dot = 1;
  real ln[3];
  mulmattvec3(ln, mat2, normal);
  for (int i = 0; i < pmnum; i++) {
    int idx = m.mesh_polymap[pmadr + i];
    const real* pn = m.mesh_polynormal + 3 * (polyadr + idx);
    real nd = pn[0] * ln[0] + pn[1] * ln[1] + pn[2] * ln[2];
    if (nd < best_dot) {
      best_dot = nd;
      best_poly = idx;
    }
  }
  if (best_poly < 0) return 1;
  int fva = m.mesh_polyvertadr[polyadr + best_poly];
  int fvn = m.mesh_polyvertnum[polyadr + best_poly];
  const float* vd = m.mesh_vert + 3 * vertadr;
  const int* fpv = m.mesh_polyvert + fva;
  int a = 0;
  for (int i = 0; i < fvn; i++) {
    if (fpv[i] == obj.vertindex) {
      a = i;
      break;
    }
  }
  int ind[4] = {0, 0, 0, 0};
  int n = cx_hull4f(ind, vd, fpv, fvn, a);
  int ncon = 1;
  for (int i = 1; i < n; i++) {
    int k = fpv[ind[i]];
    real lv[3] = {(real)vd[3 * k], (real)vd[3 * k + 1], (real)vd[3 * k + 2]};
    real pnt[3];
    mulmatvec3(pnt, mat2, lv);
    addto3(pnt, pos2);
    real df[3];
    sub3(df, pnt, pos1);
    real vdist = dot3(normal, df);
    real df2[3];
    sub3(df2, pnt, pos2);
    if (vdist > margin || dot3(normal, df2) > 0) continue;
    PreContact& c = con[ncon];
    copy3(c.pos, pnt);
    addtoscl3(c.pos, normal, (real)-0.5 * vdist);
    c.dist = vdist;
    copy3(c.normal, normal);
    c.tangent[0] = 0; c.tangent[1] = 0; c.tangent[2] = 0;
    ncon++;
  }
  return ncon;
}

}  // namespace PP_NS
}  // namespace pp
