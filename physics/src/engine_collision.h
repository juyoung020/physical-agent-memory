// 충돌 검출 (MuJoCo engine_collision_driver.c): 넓은 단계(SAP) → 몸체 쌍 거르기 → 중간 단계 → 좁은 단계.
// 접촉 순서 · 매개변수는 mj_collision 과 같다.
//
// 중간 단계: MuJoCo 는 몸체 BVH 를 내려가며 잎(geom) 쌍을 고른 뒤 (g1, g2) 순으로 정렬한다.
// 내부 노드 상자는 자식 상자를 감싸므로 잎 시험(경계구 + OBB)을 통과한 쌍은 내부 노드에서 걸러지지 않는다.
// 그래서 모든 충돌 geom 쌍에 잎 시험을 직접 하고 같은 키로 정렬한다 (같은 쌍 집합, 같은 순서).
#pragma once
#include "collide_common.h"
#include "collide_prim.h"
#if __has_include("collide_convex.h")
#include "collide_convex.h"
#else
// 볼록 쌍(GJK/EPA · 평면-메시)은 collide_convex.h 가 들어오면 켜진다. 그 전에는 접촉 없음.
namespace pp {
namespace PP_NS {
PP_HD int convex(const GModel&, const W&, PreContact*, int, int, real) { return 0; }
PP_HD int plane_convex(const GModel&, const W&, PreContact*, int, int, real) { return 0; }
}  // namespace PP_NS
}  // namespace pp
#endif

namespace pp {
namespace PP_NS {

// mjCOLLISIONFUNC 표 (t1 <= t2). 0 = 없음
enum {
  CF_NONE = 0, CF_PLANE_SPHERE, CF_PLANE_CAPSULE, CF_PLANE_CYLINDER, CF_PLANE_BOX, CF_PLANE_CONVEX,
  CF_SPHERE_SPHERE, CF_SPHERE_CAPSULE, CF_SPHERE_CYLINDER, CF_SPHERE_BOX, CF_CAPSULE_CAPSULE, CF_CAPSULE_BOX,
  CF_BOX_BOX, CF_CONVEX
};

PP_HD int collision_func(int t1, int t2) {
  switch (t1) {
    case GEOM_PLANE:
      switch (t2) {
        case GEOM_SPHERE: return CF_PLANE_SPHERE;
        case GEOM_CAPSULE: return CF_PLANE_CAPSULE;
        case GEOM_ELLIPSOID: return CF_PLANE_CONVEX;
        case GEOM_CYLINDER: return CF_PLANE_CYLINDER;
        case GEOM_BOX: return CF_PLANE_BOX;
        case GEOM_MESH: return CF_PLANE_CONVEX;
      }
      return CF_NONE;
    case GEOM_SPHERE:
      switch (t2) {
        case GEOM_SPHERE: return CF_SPHERE_SPHERE;
        case GEOM_CAPSULE: return CF_SPHERE_CAPSULE;
        case GEOM_ELLIPSOID: return CF_CONVEX;
        case GEOM_CYLINDER: return CF_SPHERE_CYLINDER;
        case GEOM_BOX: return CF_SPHERE_BOX;
        case GEOM_MESH: return CF_CONVEX;
      }
      return CF_NONE;
    case GEOM_CAPSULE:
      switch (t2) {
        case GEOM_CAPSULE: return CF_CAPSULE_CAPSULE;
        case GEOM_ELLIPSOID: return CF_CONVEX;
        case GEOM_CYLINDER: return CF_CONVEX;
        case GEOM_BOX: return CF_CAPSULE_BOX;
        case GEOM_MESH: return CF_CONVEX;
      }
      return CF_NONE;
    case GEOM_ELLIPSOID:
      return (t2 == GEOM_ELLIPSOID || t2 == GEOM_CYLINDER || t2 == GEOM_BOX || t2 == GEOM_MESH) ? CF_CONVEX : CF_NONE;
    case GEOM_CYLINDER:
      return (t2 == GEOM_CYLINDER || t2 == GEOM_BOX || t2 == GEOM_MESH) ? CF_CONVEX : CF_NONE;
    case GEOM_BOX:
      if (t2 == GEOM_BOX) return CF_BOX_BOX;
      return t2 == GEOM_MESH ? CF_CONVEX : CF_NONE;
    case GEOM_MESH:
      return t2 == GEOM_MESH ? CF_CONVEX : CF_NONE;
  }
  return CF_NONE;
}

PP_HD int narrow(int f, const GModel& m, const W& d, PreContact* con, int g1, int g2, real margin) {
  switch (f) {
    case CF_PLANE_SPHERE: return plane_sphere(m, d, con, g1, g2, margin);
    case CF_PLANE_CAPSULE: return plane_capsule(m, d, con, g1, g2, margin);
    case CF_PLANE_CYLINDER: return plane_cylinder(m, d, con, g1, g2, margin);
    case CF_PLANE_BOX: return plane_box(m, d, con, g1, g2, margin);
    case CF_PLANE_CONVEX: return plane_convex(m, d, con, g1, g2, margin);
    case CF_SPHERE_SPHERE: return sphere_sphere(m, d, con, g1, g2, margin);
    case CF_SPHERE_CAPSULE: return sphere_capsule(m, d, con, g1, g2, margin);
    case CF_SPHERE_CYLINDER: return sphere_cylinder(m, d, con, g1, g2, margin);
    case CF_SPHERE_BOX: return sphere_box(m, d, con, g1, g2, margin);
    case CF_CAPSULE_CAPSULE: return capsule_capsule(m, d, con, g1, g2, margin);
    case CF_CAPSULE_BOX: return capsule_box(m, d, con, g1, g2, margin);
    case CF_BOX_BOX: return box_box(m, d, con, g1, g2, margin);
    case CF_CONVEX: return convex(m, d, con, g1, g2, margin);
  }
  return 0;
}

PP_HD bool filter_bitmask(int ct1, int ca1, int ct2, int ca2) { return (ct1 & ca2) == 0 && (ct2 & ca1) == 0; }

PP_HD real plane_geom_dist(const W& d, int g1, int g2) {
  const real* mat1 = gmat(d, g1);
  real norm[3] = {mat1[2], mat1[5], mat1[8]}, dif[3];
  sub3(dif, gpos(d, g2), gpos(d, g1));
  return dot3(dif, norm);
}

// mj_filterSphere: true 면 버린다
PP_HD bool filter_sphere(const GModel& m, const W& d, int g1, int g2, real margin) {
  if (m.geom_rbound[g1] > 0 && m.geom_rbound[g2] > 0) {
    real bound = m.geom_rbound[g1] + m.geom_rbound[g2] + margin;
    const real *p1 = gpos(d, g1), *p2 = gpos(d, g2);
    real diff[3] = {p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]};
    return diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2] > bound * bound;
  }
  if (m.geom_type[g1] == GEOM_PLANE && m.geom_rbound[g2] > 0 && plane_geom_dist(d, g1, g2) > margin + m.geom_rbound[g2])
    return true;
  if (m.geom_type[g2] == GEOM_PLANE && m.geom_rbound[g1] > 0 && plane_geom_dist(d, g2, g1) > margin + m.geom_rbound[g1])
    return true;
  return false;
}

// filterCollisionPair: 남기면 true
PP_HD bool keep_pair(const GModel& m, const W& d, int g1, int g2) {
  if (filter_bitmask(m.geom_contype[g1], m.geom_conaffinity[g1], m.geom_contype[g2], m.geom_conaffinity[g2])) return false;
  real margin = m.geom_margin[g1] + m.geom_margin[g2];
  real gap = m.geom_gap[g1] + m.geom_gap[g2];
  if (filter_sphere(m, d, g1, g2, margin + gap)) return false;
  int ta = m.geom_type[g1], tb = m.geom_type[g2];
  return collision_func(ta < tb ? ta : tb, ta < tb ? tb : ta) != CF_NONE;
}

// mj_collideOBB: 겹치면 true
PP_HD bool collide_obb(const real* aabb1, const real* aabb2, const real* xpos1, const real* xmat1, const real* xpos2,
                       const real* xmat2, real margin) {
  bool inf1[3] = {aabb1[3] >= kMaxVal, aabb1[4] >= kMaxVal, aabb1[5] >= kMaxVal};
  bool inf2[3] = {aabb2[3] >= kMaxVal, aabb2[4] >= kMaxVal, aabb2[5] >= kMaxVal};
  if ((inf1[0] && inf1[1] && inf1[2]) || (inf2[0] && inf2[1] && inf2[2])) return true;
  const real* aabb[2] = {aabb1, aabb2};
  const real* xmat[2] = {xmat1, xmat2};
  const real* xpos[2] = {xpos1, xpos2};
  bool infinite[2] = {inf1[0] || inf1[1] || inf1[2], inf2[0] || inf2[1] || inf2[2]};
  real xcenter[2][3], normal[2][3][3];
  for (int i = 0; i < 2; i++) {
    mulmatvec3(xcenter[i], xmat[i], aabb[i]);
    addto3(xcenter[i], xpos[i]);
    for (int j = 0; j < 3; j++)
      for (int k = 0; k < 3; k++) normal[i][j][k] = xmat[i][3 * k + j];
  }
  for (int j = 0; j < 2; j++) {
    if (infinite[1 - j]) continue;
    for (int k = 0; k < 3; k++) {
      real proj[2], radius[2];
      for (int i = 0; i < 2; i++) {
        proj[i] = dot3(xcenter[i], normal[j][k]);
        radius[i] = fabs(aabb[i][3] * dot3(normal[i][0], normal[j][k])) +
                    fabs(aabb[i][4] * dot3(normal[i][1], normal[j][k])) +
                    fabs(aabb[i][5] * dot3(normal[i][2], normal[j][k]));
      }
      if (radius[0] + radius[1] + margin < fabs(proj[1] - proj[0])) return false;
    }
  }
  return true;
}

PP_HD bool can_collide(const GModel& m, int b) { return m.body_contype[b] != 0 || m.body_conaffinity[b] != 0; }

PP_HD bool has_plane(const GModel& m, int b) {
  for (int i = 0; i < m.body_geomnum[b]; i++)
    if (m.geom_type[m.body_geomadr[b] + i] == GEOM_PLANE) return true;
  return false;
}

// filterBodyPair: 버리면 true
PP_HD bool filter_body_pair(const GModel& m, int w1, int pw1, int n1, int w2, int pw2, int n2) {
  if (w1 == w2) return true;
  if (n1 == 0 && n2 == 0) return true;
  return !disabled(m, DSBL_FILTERPARENT) && w1 != 0 && w2 != 0 && (w1 == pw2 || w2 == pw1);
}

PP_HD void add_pair(const GModel& m, int b1, int b2, int* pairs, int& np, int cap) {
  int ct1 = 0, ca1 = 0, ct2 = 0, ca2 = 0;
  for (int i = 0; i < m.body_geomnum[b1]; i++) {
    ct1 |= m.geom_contype[m.body_geomadr[b1] + i];
    ca1 |= m.geom_conaffinity[m.body_geomadr[b1] + i];
  }
  for (int i = 0; i < m.body_geomnum[b2]; i++) {
    ct2 |= m.geom_contype[m.body_geomadr[b2] + i];
    ca2 |= m.geom_conaffinity[m.body_geomadr[b2] + i];
  }
  if ((ct1 & ca2) == 0 && (ct2 & ca1) == 0) return;
  if (np >= cap) return;
  pairs[2 * np] = b1 < b2 ? b1 : b2;
  pairs[2 * np + 1] = b1 < b2 ? b2 : b1;
  np++;
}

// makeAAMM: 몸체의 geom 들을 frame 축에 투영한 상자
PP_HD void make_aamm(const GModel& m, const W& d, int b, const real* frame, real* aamm) {
  for (int i = 0; i < m.body_geomnum[b]; i++) {
    int g = m.body_geomadr[b] + i;
    real margin = m.geom_margin[g] + m.geom_gap[g];
    const real* aabb = m.geom_aabb + 6 * g;
    const real* size = m.geom_aabb + 6 * g + 3;
    const real *xpos = gpos(d, g), *xmat = gmat(d, g);
    real pos[3];
    mulmatvec3(pos, xmat, aabb);
    addto3(pos, xpos);
    real axis[9];
    for (int r = 0; r < 3; r++)
      for (int c = 0; c < 3; c++) axis[3 * r + c] = xmat[3 * c + r];
    real r_half = m.geom_rbound[g];
    real a[6];
    for (int j = 0; j < 3; j++) {
      const real* fj = frame + 3 * j;
      real cen = dot3(pos, fj);
      real half = fabs(size[0] * dot3(axis, fj)) + fabs(size[1] * dot3(axis + 3, fj)) + fabs(size[2] * dot3(axis + 6, fj)) + 0;
      real rc = dot3(xpos, fj);
      real lo = mmax(rc - r_half, cen - half);
      real hi = mmin(rc + r_half, cen + half);
      a[j] = lo - margin;
      a[j + 3] = hi + margin;
    }
    if (i == 0) {
      for (int j = 0; j < 6; j++) aamm[j] = a[j];
    } else {
      for (int j = 0; j < 3; j++) {
        aamm[j] = mmin(aamm[j], a[j]);
        aamm[j + 3] = mmax(aamm[j + 3], a[j + 3]);
      }
    }
  }
}

// mju_eig3: 대칭 3x3 의 고유값(내림차순) · 고유벡터(열) · 쿼터니언
PP_HD int eig3(real* eigval, real* eigvec, real* quat, const real* mat, real reltol) {
  const real kEigTol = 4e-15, kEigEps = 1e-12;
  real scale = 0;
  for (int i = 0; i < 9; i++)
    if (fabs(mat[i]) > scale) scale = fabs(mat[i]);
  real eff = reltol > kEigTol ? reltol : kEigTol;
  real tol = scale * eff;
  quat[0] = 1; quat[1] = 0; quat[2] = 0; quat[3] = 0;
  int iter = 0;
  while (iter < 500) {
    real tmp[9], D[9];
    quat2mat(eigvec, quat);
    mulmattmat3(tmp, eigvec, mat);
    mulmatmat3(D, tmp, eigvec);
    eigval[0] = D[0]; eigval[1] = D[4]; eigval[2] = D[8];
    int rk, ck, rotk;
    if (fabs(D[1]) > fabs(D[2]) && fabs(D[1]) > fabs(D[5])) { rk = 0; ck = 1; rotk = 2; }
    else if (fabs(D[2]) > fabs(D[5])) { rk = 0; ck = 2; rotk = 1; }
    else { rk = 1; ck = 2; rotk = 0; }
    if (fabs(D[3 * rk + ck]) <= tol) break;
    real tau = (D[4 * ck] - D[4 * rk]) / (2 * D[3 * rk + ck]);
    real t = tau >= 0 ? 1 / (tau + sqrt(1 + tau * tau)) : -1 / (-tau + sqrt(1 + tau * tau));
    real h = t / (1 + sqrt(1 + t * t));
    real r[4] = {0, 0, 0, 0}, q2[4];
    r[0] = 1 / sqrt(1 + h * h);
    r[rotk + 1] = (rotk == 1 ? h : -h) * r[0];
    mulquat(q2, quat, r);
    copy4(quat, q2);
    normalize4(quat);
    iter++;
  }
  real eps = scale * kEigEps;
  for (int j = 0; j < 3; j++) {
    int j1 = j % 2;
    if (eigval[j1] + eps < eigval[j1 + 1]) {
      real t = eigval[j1]; eigval[j1] = eigval[j1 + 1]; eigval[j1 + 1] = t;
      real r[4] = {0, 0, 0, 0}, q2[4];
      r[0] = 0.707106781186548;
      r[(j1 + 2) % 3 + 1] = r[0];
      mulquat(q2, quat, r);
      copy4(quat, q2);
      normalize4(quat);
    }
  }
  quat2mat(eigvec, quat);
  return iter;
}

// mj_broadphase: 정렬된 몸체 쌍 (중복 가능). pairs 에 2 칸씩, 돌려주는 값 = 쌍 수
PP_HD int broadphase(const GModel& m, const W& d, int* pairs, int cap, int* sbid, int* active, int* bfid, real* aamm,
                     real* sbval) {
  int nbody = m.nbody, np = 0;
  for (int b1 = 0; b1 < nbody; b1++) {
    if (!can_collide(m, b1)) continue;
    int w1 = m.body_weldid[b1];
    if ((b1 == 0 && m.body_geomnum[b1] > 0) || (m.body_dofnum[w1] == 0 && has_plane(m, b1))) {
      int pw1 = m.body_weldid[m.body_parentid[w1]];
      int n1 = m.body_dofnum[w1];
      for (int b2 = 0; b2 < nbody; b2++) {
        if (!can_collide(m, b2)) continue;
        int w2 = m.body_weldid[b2];
        int pw2 = m.body_weldid[m.body_parentid[w2]];
        if (filter_body_pair(m, w1, pw1, n1, w2, pw2, m.body_dofnum[w2])) continue;
        add_pair(m, b1, b2, pairs, np, cap);
      }
    }
  }
  // world 몸체가 아닌 geom 들의 중심 · 공분산
  real cen[3] = {0, 0, 0};
  int cnt = 0;
  for (int i = 0; i < m.ngeom; i++)
    if (m.geom_bodyid[i] != 0) { addto3(cen, gpos(d, i)); cnt++; }
  if (cnt > 0) {
    real ic = real(1) / cnt;
    cen[0] = cen[0] * ic; cen[1] = cen[1] * ic; cen[2] = cen[2] * ic;
    real cov[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i < m.ngeom; i++)
      if (m.geom_bodyid[i] != 0) {
        const real* v = gpos(d, i);
        real dif[3] = {v[0] - cen[0], v[1] - cen[1], v[2] - cen[2]};
        real d00 = dif[0] * dif[0], d01 = dif[0] * dif[1], d02 = dif[0] * dif[2];
        real d11 = dif[1] * dif[1], d12 = dif[1] * dif[2], d22 = dif[2] * dif[2];
        cov[0] += d00; cov[1] += d01; cov[2] += d02;
        cov[3] += d01; cov[4] += d11; cov[5] += d12;
        cov[6] += d02; cov[7] += d12; cov[8] += d22;
      }
    for (int i = 0; i < 9; i++) cov[i] *= ic;
    real ev[3], evec[9], q[4], frame[9];
    eig3(ev, evec, q, cov, real(1e-3));
    for (int r = 0; r < 3; r++)
      for (int c = 0; c < 3; c++) frame[3 * r + c] = evec[3 * c + r];
    int nbf = 0;
    for (int i = 1; i < nbody; i++)
      if (can_collide(m, i)) bfid[nbf++] = i;
    if (nbf > 1) {
      for (int i = 0; i < nbf; i++) make_aamm(m, d, bfid[i], frame, aamm + 6 * i);
      // mj_SAP (축 0): float 값으로 정렬(같으면 min 먼저, 안정), 나머지 두 축으로 거른다
      int ns = 0;
      for (int i = 0; i < nbf; i++) {
        sbval[ns] = (float)aamm[6 * i]; sbid[ns++] = i;
        sbval[ns] = (float)aamm[6 * i + 3]; sbid[ns++] = i + 0x10000;
      }
      for (int i = 1; i < ns; i++) {
        real v = sbval[i];
        int id = sbid[i], j = i - 1;
        while (j >= 0 && (sbval[j] > v || (sbval[j] == v && (sbid[j] & 0x10000) > (id & 0x10000)))) {
          sbval[j + 1] = sbval[j]; sbid[j + 1] = sbid[j]; j--;
        }
        sbval[j + 1] = v; sbid[j + 1] = id;
      }
      int nact = 0;
      for (int s = 0; s < ns; s++) {
        int idm = sbid[s];
        if ((idm & 0x10000) == 0) {
          int id2 = idm;
          for (int a = 0; a < nact; a++) {
            int id1 = active[a];
            const real *p = aamm + 6 * id1, *q2 = aamm + 6 * id2;
            if (p[1] > q2[4] || q2[1] > p[4] || p[2] > q2[5] || q2[2] > p[5]) continue;
            int b1 = bfid[id1], b2 = bfid[id2];
            int w1 = m.body_weldid[b1], w2 = m.body_weldid[b2];
            int pw1 = m.body_weldid[m.body_parentid[w1]], pw2 = m.body_weldid[m.body_parentid[w2]];
            if (filter_body_pair(m, w1, pw1, m.body_dofnum[w1], w2, pw2, m.body_dofnum[w2])) continue;
            add_pair(m, b1, b2, pairs, np, cap);
          }
          active[nact++] = idm;
        } else {
          int r = idm & 0xFFFF;
          for (int a = 0; a < nact; a++)
            if (active[a] == r) {
              for (int k = a; k + 1 < nact; k++) active[k] = active[k + 1];
              nact--;
              break;
            }
        }
      }
    }
  }
  // (b1, b2) 순 정렬
  for (int i = 1; i < np; i++) {
    int a = pairs[2 * i], b = pairs[2 * i + 1], j = i - 1;
    while (j >= 0 && (pairs[2 * j] > a || (pairs[2 * j] == a && pairs[2 * j + 1] > b))) {
      pairs[2 * j + 2] = pairs[2 * j]; pairs[2 * j + 3] = pairs[2 * j + 1]; j--;
    }
    pairs[2 * j + 2] = a; pairs[2 * j + 3] = b;
  }
  return np;
}

// mj_contactParam (geom 쌍)
PP_HD void contact_param(const GModel& m, int g1, int g2, int& condim, real* solref, real* solimp, real* friction) {
  int p1 = m.geom_priority[g1], p2 = m.geom_priority[g2];
  real fri[3];
  if (p1 != p2) {
    int g = p1 > p2 ? g1 : g2;
    condim = m.geom_condim[g];
    for (int i = 0; i < 2; i++) solref[i] = m.geom_solref[2 * g + i];
    for (int i = 0; i < 5; i++) solimp[i] = m.geom_solimp[5 * g + i];
    for (int i = 0; i < 3; i++) fri[i] = m.geom_friction[3 * g + i];
  } else {
    condim = m.geom_condim[g1] > m.geom_condim[g2] ? m.geom_condim[g1] : m.geom_condim[g2];
    real s1 = m.geom_solmix[g1], s2 = m.geom_solmix[g2], mix;
    if (s1 >= kMinVal && s2 >= kMinVal) mix = s1 / (s1 + s2);
    else if (s1 < kMinVal && s2 < kMinVal) mix = 0.5;
    else if (s1 < kMinVal) mix = 0;
    else mix = 1;
    const real *r1 = m.geom_solref + 2 * g1, *r2 = m.geom_solref + 2 * g2;
    if (r1[0] > 0 && r2[0] > 0) {
      for (int i = 0; i < 2; i++) solref[i] = mix * r1[i] + (1 - mix) * r2[i];
    } else {
      for (int i = 0; i < 2; i++) solref[i] = mmin(r1[i], r2[i]);
    }
    for (int i = 0; i < 5; i++) solimp[i] = mix * m.geom_solimp[5 * g1 + i] + (1 - mix) * m.geom_solimp[5 * g2 + i];
    for (int i = 0; i < 3; i++) fri[i] = mmax(m.geom_friction[3 * g1 + i], m.geom_friction[3 * g2 + i]);
  }
  friction[0] = fri[0]; friction[1] = fri[0]; friction[2] = fri[1]; friction[3] = fri[2]; friction[4] = fri[2];
}

// 좁은 단계 하나: (g1, g2) 는 형 순서. 접촉을 d.contact 에 더한다
PP_HD void collide_geoms(const GModel& m, W& d, int g1, int g2, int cap) {
  int f = collision_func(m.geom_type[g1], m.geom_type[g2]);
  real margin = m.geom_margin[g1] + m.geom_margin[g2];
  real gap = m.geom_gap[g1] + m.geom_gap[g2];
  PreContact buf[kMaxConPair];
  int n = narrow(f, m, d, buf, g1, g2, margin + gap);
  if (n == 0) return;
  int condim;
  real solref[2], solimp[5], friction[5];
  contact_param(m, g1, g2, condim, solref, solimp, friction);
  for (int k = 0; k < n; k++) {
    int nc = d.cnt[C_NCON];
    if (nc >= cap) { d.cnt[C_OVERFLOW]++; return; }
    Contact& c = d.contact[nc];
    c.dist = buf[k].dist;
    copy3(c.pos, buf[k].pos);
    copy3(c.frame, buf[k].normal);
    copy3(c.frame + 3, buf[k].tangent);
    c.frame[6] = 0; c.frame[7] = 0; c.frame[8] = 0;
    c.geom[0] = g1; c.geom[1] = g2;
    c.dim = condim;
    c.includemargin = margin;
    for (int i = 0; i < 2; i++) c.solref[i] = solref[i];
    for (int i = 0; i < 5; i++) c.solimp[i] = solimp[i];
    for (int i = 0; i < 5; i++) c.friction[i] = mmax(kMinMu, friction[i]);
    c.solreffriction[0] = 0; c.solreffriction[1] = 0;
    c.exclude = c.dist >= margin ? 1 : 0;
    makeframe(c.frame);
    c.efc_address = -1;
    c.mu = 0;
    d.cnt[C_NCON] = nc + 1;
  }
}

// mj_collision: d.contact 를 채운다
PP_HD void collision(const GModel& m, W& d, int cap) {
  d.cnt[C_NCON] = 0;
  if (disabled(m, DSBL_CONSTRAINT) || disabled(m, DSBL_CONTACT) || m.nbody < 2 || cap <= 0) return;
  int nb = m.nbody;
  int* pairs = d.s_coli;
  int pcap = 2 * nb * nb;
  int* sbid = pairs + 2 * pcap;
  int* active = sbid + 2 * nb;
  int* bfid = active + nb;
  int* cand = bfid + nb;
  real* aamm = d.s_colr;
  real* sbval = aamm + 6 * nb;
  int np = broadphase(m, d, pairs, pcap, sbid, active, bfid, aamm, sbval);
  int exadr = 0, lb1 = -1, lb2 = -1;
  for (int p = 0; p < np; p++) {
    int b1 = pairs[2 * p], b2 = pairs[2 * p + 1];
    if (b1 == lb1 && b2 == lb2) continue;
    lb1 = b1; lb2 = b2;
    if (filter_bitmask(m.body_contype[b1], m.body_conaffinity[b1], m.body_contype[b2], m.body_conaffinity[b2])) continue;
    int sig = (b1 << 16) + b2;
    while (exadr < m.nexclude && m.exclude_signature[exadr] < sig) exadr++;
    if (exadr < m.nexclude && m.exclude_signature[exadr] == sig) continue;
    int a1 = m.body_geomadr[b1], a2 = m.body_geomadr[b2];
    int n1 = m.body_geomnum[b1], n2 = m.body_geomnum[b2];
    int nc = 0;
    if (n1 == 1 && n2 == 1) {
      if (keep_pair(m, d, a1, a2)) { cand[0] = a1; cand[1] = a2; nc = 1; }
    } else {
      bool mid = !disabled(m, DSBL_MIDPHASE);
      for (int g1 = a1; g1 < a1 + n1; g1++) {
        if (mid && m.geom_contype[g1] == 0 && m.geom_conaffinity[g1] == 0) continue;
        for (int g2 = a2; g2 < a2 + n2; g2++) {
          if (mid) {
            if (m.geom_contype[g2] == 0 && m.geom_conaffinity[g2] == 0) continue;
            real margin = m.geom_margin[g1] + m.geom_margin[g2];
            real gap = m.geom_gap[g1] + m.geom_gap[g2];
            if (filter_sphere(m, d, g1, g2, margin + gap)) continue;
            if (!collide_obb(m.geom_aabb + 6 * g1, m.geom_aabb + 6 * g2, gpos(d, g1), gmat(d, g1), gpos(d, g2),
                             gmat(d, g2), margin + gap))
              continue;
          }
          if (keep_pair(m, d, g1, g2) && nc < kColCand) { cand[2 * nc] = g1; cand[2 * nc + 1] = g2; nc++; }
        }
      }
    }
    // 형 순서로 바꾼 뒤 (중간 단계에서는) (g1, g2) 순 정렬
    for (int i = 0; i < nc; i++)
      if (m.geom_type[cand[2 * i]] > m.geom_type[cand[2 * i + 1]]) {
        int t = cand[2 * i]; cand[2 * i] = cand[2 * i + 1]; cand[2 * i + 1] = t;
      }
    if (!(n1 == 1 && n2 == 1) && !disabled(m, DSBL_MIDPHASE))
      for (int i = 1; i < nc; i++) {
        int a = cand[2 * i], b = cand[2 * i + 1], j = i - 1;
        while (j >= 0 && (cand[2 * j] > a || (cand[2 * j] == a && cand[2 * j + 1] > b))) {
          cand[2 * j + 2] = cand[2 * j]; cand[2 * j + 3] = cand[2 * j + 1]; j--;
        }
        cand[2 * j + 2] = a; cand[2 * j + 3] = b;
      }
    for (int i = 0; i < nc; i++) collide_geoms(m, d, cand[2 * i], cand[2 * i + 1], cap);
  }
}
}  // namespace PP_NS
}  // namespace pp
