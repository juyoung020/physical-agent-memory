// 원시 도형 · 상자 좁은 단계 (MuJoCo engine_collision_primitive.c / engine_collision_box.c).
// 평면 · 구 · 캡슐 · 원기둥 · 상자. 연산 순서는 archive/rust/src/collision/{primitive,boxes}.rs 와 같다.
// raw_* 는 con 이 가리키는 칸부터 쓰고 접촉 수를 돌려준다 (부르는 쪽이 con + n 을 넘긴다).
#pragma once
#include "collide_common.h"

namespace pp {
namespace PP_NS {

// ---------------------------------------------------------------- 작은 벡터 도우미 (Rust math.rs 와 같은 순서)
PP_HD void cp_add3(real* r, const real* a, const real* b) {
  r[0] = a[0] + b[0]; r[1] = a[1] + b[1]; r[2] = a[2] + b[2];
}
PP_HD void cp_scl3(real* r, const real* a, real s) { r[0] = a[0] * s; r[1] = a[1] * s; r[2] = a[2] * s; }
PP_HD void cp_subfrom3(real* r, const real* a) { r[0] -= a[0]; r[1] -= a[1]; r[2] -= a[2]; }
// a + s*b (mju_addScl3: s*b 순서)
PP_HD void cp_addscl3(real* r, const real* a, const real* b, real s) {
  r[0] = a[0] + s * b[0]; r[1] = a[1] + s * b[1]; r[2] = a[2] + s * b[2];
}
PP_HD void cp_zero3(real* r) { r[0] = 0; r[1] = 0; r[2] = 0; }
// 접촉 한 칸 쓰기 (접선은 0)
PP_HD void cp_put(PreContact* c, real dist, const real* pos, const real* normal) {
  c->dist = dist;
  copy3(c->pos, pos);
  copy3(c->normal, normal);
  cp_zero3(c->tangent);
}

// ================================================================ 평면
PP_HD int raw_plane_sphere(PreContact* con, real margin, const real* pos1, const real* mat1, const real* pos2,
                           const real* size2) {
  real normal[3] = {mat1[2], mat1[5], mat1[8]};
  real tmp[3];
  sub3(tmp, pos2, pos1);
  real cdist = dot3(tmp, normal);
  if (cdist > margin + size2[0]) return 0;
  real dist = cdist - size2[0];
  real t[3], pos[3];
  cp_scl3(t, normal, -dist / 2 - size2[0]);
  cp_add3(pos, pos2, t);
  cp_put(con, dist, pos, normal);
  return 1;
}

PP_HD int plane_sphere(const GModel& m, const W& d, PreContact* con, int g1, int g2, real margin) {
  return raw_plane_sphere(con, margin, gpos(d, g1), gmat(d, g1), gpos(d, g2), gsize(m, g2));
}

PP_HD int plane_capsule(const GModel& m, const W& d, PreContact* con, int g1, int g2, real margin) {
  const real *p1 = gpos(d, g1), *m1 = gmat(d, g1);
  const real *p2 = gpos(d, g2), *m2 = gmat(d, g2), *s2 = gsize(m, g2);
  real axis[3] = {m2[2], m2[5], m2[8]};
  real seg[3] = {s2[1] * axis[0], s2[1] * axis[1], s2[1] * axis[2]};
  real e1[3], e2[3];
  cp_add3(e1, p2, seg);
  int n1 = raw_plane_sphere(con, margin, p1, m1, e1, s2);
  sub3(e2, p2, seg);
  int n2 = raw_plane_sphere(con + n1, margin, p1, m1, e2, s2);
  if (n1 > 0) copy3(con[0].tangent, axis);
  if (n2 > 0) copy3(con[n1].tangent, axis);
  return n1 + n2;
}

PP_HD int plane_cylinder(const GModel& m, const W& d, PreContact* con, int g1, int g2, real margin) {
  const real *p1 = gpos(d, g1), *m1 = gmat(d, g1);
  const real *p2 = gpos(d, g2), *m2 = gmat(d, g2), *s2 = gsize(m, g2);
  real normal[3] = {m1[2], m1[5], m1[8]};
  real axis[3] = {m2[2], m2[5], m2[8]};
  real prjaxis = dot3(normal, axis);
  if (prjaxis > 0) {
    cp_scl3(axis, axis, real(-1));
    prjaxis = -prjaxis;
  }
  real vec[3];
  sub3(vec, p2, p1);
  real dist0 = dot3(vec, normal);
  cp_scl3(vec, axis, prjaxis);
  cp_subfrom3(vec, normal);
  real len_sqr = dot3(vec, vec);
  if (len_sqr >= kMinVal * kMinVal) {
    real scl = s2[0] / sqrt(len_sqr);
    vec[0] *= scl; vec[1] *= scl; vec[2] *= scl;
  } else {
    vec[0] = m2[0] * s2[0]; vec[1] = m2[3] * s2[0]; vec[2] = m2[6] * s2[0];
  }
  real prjvec = dot3(vec, normal);
  cp_scl3(axis, axis, s2[1]);
  prjaxis *= s2[1];
  int cnt = 0;
  real pos[3];
  if (dist0 + prjaxis + prjvec <= margin) {
    real dist = dist0 + prjaxis + prjvec;
    cp_add3(pos, p2, vec);
    addto3(pos, axis);
    addtoscl3(pos, normal, -dist * real(0.5));
    cp_put(con + cnt, dist, pos, normal);
    cnt += 1;
  } else {
    return 0;
  }
  if (dist0 - prjaxis + prjvec <= margin) {
    real dist = dist0 - prjaxis + prjvec;
    cp_add3(pos, p2, vec);
    cp_subfrom3(pos, axis);
    addtoscl3(pos, normal, -dist * real(0.5));
    cp_put(con + cnt, dist, pos, normal);
    cnt += 1;
  }
  real prjvec1 = -prjvec * real(0.5);
  if (dist0 + prjaxis + prjvec1 <= margin) {
    real vec1[3];
    cross(vec1, vec, axis);
    normalize3(vec1);
    cp_scl3(vec1, vec1, s2[0] * sqrt(real(3)) / 2);
    real dist = dist0 + prjaxis + prjvec1;
    cp_add3(pos, p2, vec1);
    addto3(pos, axis);
    addtoscl3(pos, vec, real(-0.5));
    addtoscl3(pos, normal, -dist * real(0.5));
    cp_put(con + cnt, dist, pos, normal);
    sub3(pos, p2, vec1);
    addto3(pos, axis);
    addtoscl3(pos, vec, real(-0.5));
    addtoscl3(pos, normal, -dist * real(0.5));
    cp_put(con + cnt + 1, dist, pos, normal);
    cnt += 2;
  }
  return cnt;
}

PP_HD int plane_box(const GModel& m, const W& d, PreContact* con, int g1, int g2, real margin) {
  const real *p1 = gpos(d, g1), *m1 = gmat(d, g1);
  const real *p2 = gpos(d, g2), *m2 = gmat(d, g2), *s2 = gsize(m, g2);
  real norm[3] = {m1[2], m1[5], m1[8]};
  real dif[3];
  sub3(dif, p2, p1);
  real dist = dot3(dif, norm);
  int cnt = 0;
  for (int i = 0; i < 8; i++) {
    real vec[3] = {(i & 1) ? s2[0] : -s2[0], (i & 2) ? s2[1] : -s2[1], (i & 4) ? s2[2] : -s2[2]};
    real corner[3];
    mulmatvec3(corner, m2, vec);
    real ldist = dot3(norm, corner);
    if (dist + ldist > margin || ldist > 0) continue;
    real cd = dist + ldist;
    addto3(corner, p2);
    real v[3], pos[3];
    cp_scl3(v, norm, -cd / 2);
    cp_add3(pos, corner, v);
    cp_put(con + cnt, cd, pos, norm);
    cnt += 1;
    if (cnt >= 4) return 4;
  }
  return cnt;
}

// ================================================================ 구 · 캡슐 · 원기둥
PP_HD int raw_sphere_sphere(PreContact* con, real margin, const real* pos1, const real* mat1, const real* size1,
                            const real* pos2, const real* mat2, const real* size2) {
  real dif[3];
  sub3(dif, pos1, pos2);
  real cdist_sqr = dot3(dif, dif);
  real min_dist = margin + size1[0] + size2[0];
  if (cdist_sqr > min_dist * min_dist) return 0;
  real dist = sqrt(cdist_sqr) - size1[0] - size2[0];
  real normal[3];
  sub3(normal, pos2, pos1);
  real len = normalize3(normal);
  if (len < kMinVal) {
    real a1[3] = {mat1[2], mat1[5], mat1[8]};
    real a2[3] = {mat2[2], mat2[5], mat2[8]};
    cross(normal, a1, a2);
    normalize3(normal);
  }
  real pos[3];
  cp_scl3(pos, normal, size1[0] + dist / 2);
  addto3(pos, pos1);
  cp_put(con, dist, pos, normal);
  return 1;
}

PP_HD int sphere_sphere(const GModel& m, const W& d, PreContact* con, int g1, int g2, real margin) {
  return raw_sphere_sphere(con, margin, gpos(d, g1), gmat(d, g1), gsize(m, g1), gpos(d, g2), gmat(d, g2),
                           gsize(m, g2));
}

PP_HD int raw_sphere_capsule(PreContact* con, real margin, const real* pos1, const real* mat1, const real* size1,
                             const real* pos2, const real* mat2, const real* size2) {
  real len = size2[1];
  real axis[3] = {mat2[2], mat2[5], mat2[8]};
  real vec[3];
  sub3(vec, pos1, pos2);
  real x = clip(dot3(axis, vec), -len, len);
  real v[3];
  cp_scl3(v, axis, x);
  addto3(v, pos2);
  return raw_sphere_sphere(con, margin, pos1, mat1, size1, v, mat2, size2);
}

PP_HD int sphere_capsule(const GModel& m, const W& d, PreContact* con, int g1, int g2, real margin) {
  return raw_sphere_capsule(con, margin, gpos(d, g1), gmat(d, g1), gsize(m, g1), gpos(d, g2), gmat(d, g2),
                            gsize(m, g2));
}

PP_HD int sphere_cylinder(const GModel& m, const W& d, PreContact* con, int g1, int g2, real margin) {
  const real *p1 = gpos(d, g1), *m1 = gmat(d, g1), *s1 = gsize(m, g1);
  const real *p2 = gpos(d, g2), *m2 = gmat(d, g2), *s2 = gsize(m, g2);
  real radius = s2[0];
  real height = s2[1];
  real axis[3] = {m2[2], m2[5], m2[8]};
  real vec[3];
  sub3(vec, p1, p2);
  real x = dot3(axis, vec);
  real a_proj[3], p_proj[3];
  cp_scl3(a_proj, axis, x);
  sub3(p_proj, vec, a_proj);
  real p_proj_sqr = dot3(p_proj, p_proj);
  bool side = fabs(x) < height;
  bool cap = p_proj_sqr < radius * radius;
  if (side && cap) {
    real dist_cap = height - fabs(x);
    real dist_radius = radius - sqrt(p_proj_sqr);
    if (dist_cap < dist_radius) side = false;
    else cap = false;
  }
  if (side) {
    addto3(a_proj, p2);
    return raw_sphere_sphere(con, margin, p1, m1, s1, a_proj, m2, s2);
  }
  if (cap) {
    real flip[9] = {-m2[0], m2[1], -m2[2], -m2[3], m2[4], -m2[5], -m2[6], m2[7], -m2[8]};
    real pos_cap[3];
    const real* mat_cap;
    if (x > 0) {
      cp_addscl3(pos_cap, p2, axis, height);
      mat_cap = m2;
    } else {
      cp_addscl3(pos_cap, p2, axis, -height);
      mat_cap = flip;
    }
    int n = raw_plane_sphere(con, margin, pos_cap, mat_cap, p1, s1);
    if (n > 0) cp_scl3(con[0].normal, con[0].normal, real(-1));
    return n;
  }
  cp_scl3(p_proj, p_proj, s2[0] / sqrt(p_proj_sqr));
  cp_scl3(vec, axis, x > 0 ? height : -height);
  addto3(vec, p_proj);
  addto3(vec, p2);
  real zero[1] = {0};
  return raw_sphere_sphere(con, margin, p1, m1, s1, vec, m2, zero);
}

// seg_weights 안의 끝 자르기 (Rust 의 closure)
PP_HD void cp_seg_clamp(real* w, real s, real t, real s0, real s1) {
  if (t < 0) {
    w[0] = clip(s0, 0, 1);
    w[1] = 0;
  } else if (t > 1) {
    w[0] = clip(s1, 0, 1);
    w[1] = 1;
  } else {
    w[0] = s;
    w[1] = t;
  }
}

// mjc_segWeights: 두 선분 a-b, c-dd 의 가장 가까운 점 무게 w[4] (평행이면 2 쌍). 쌍 수를 돌려준다.
PP_HD int seg_weights(real* w, const real* a, const real* b, const real* c, const real* dd) {
  const real sin2 = real(1e-8);
  real ab[3], cd[3], ca[3];
  sub3(ab, b, a);
  sub3(cd, dd, c);
  sub3(ca, a, c);
  real dot1 = dot3(ab, ab);
  real dot2 = dot3(cd, cd);
  real dot3_ = dot3(cd, ca);
  real dot4 = dot3(ab, ca);
  real dot5 = dot3(ab, cd);
  if (dot1 <= kMinVal && dot2 <= kMinVal) {
    w[0] = 0;
    w[1] = 0;
    return 1;
  }
  if (dot1 <= kMinVal) {
    w[0] = 0;
    w[1] = clip(dot3_ / dot2, 0, 1);
    return 1;
  }
  if (dot2 <= kMinVal) {
    w[0] = clip(-dot4 / dot1, 0, 1);
    w[1] = 0;
    return 1;
  }
  real s0 = -dot4 / dot1;
  real s1 = (dot5 - dot4) / dot1;
  real cr[3];
  cross(cr, ab, cd);
  real det = dot3(cr, cr);
  if (det > sin2 * dot1 * dot2) {
    real cca[3];
    cross(cca, cd, ca);
    real s = clip(dot3(cr, cca) / det, 0, 1);
    cp_seg_clamp(w, s, (dot5 * s + dot3_) / dot2, s0, s1);
    return 1;
  }
  cp_seg_clamp(w, 0, dot3_ / dot2, s0, s1);
  cp_seg_clamp(w + 2, 1, (dot5 + dot3_) / dot2, s0, s1);
  return 2;
}

PP_HD int capsule_capsule(const GModel& m, const W& d, PreContact* con, int g1, int g2, real margin) {
  const real *pos1 = gpos(d, g1), *mat1 = gmat(d, g1), *size1 = gsize(m, g1);
  const real *pos2 = gpos(d, g2), *mat2 = gmat(d, g2), *size2 = gsize(m, g2);
  real a1[3] = {mat1[2] * size1[1], mat1[5] * size1[1], mat1[8] * size1[1]};
  real a2[3] = {mat2[2] * size2[1], mat2[5] * size2[1], mat2[8] * size2[1]};
  real p1[3], p2[3], q1[3], q2[3];
  sub3(p1, pos1, a1);
  cp_add3(p2, pos1, a1);
  sub3(q1, pos2, a2);
  cp_add3(q2, pos2, a2);
  real w[4] = {0, 0, 0, 0};
  int n = seg_weights(w, p1, p2, q1, q2);
  int ncon = 0;
  for (int i = 0; i < n; i++) {
    real v1[3], v2[3];
    for (int k = 0; k < 3; k++) {
      v1[k] = p1[k] + w[2 * i] * (p2[k] - p1[k]);
      v2[k] = q1[k] + w[2 * i + 1] * (q2[k] - q1[k]);
    }
    ncon += raw_sphere_sphere(con + ncon, margin, v1, mat1, size1, v2, mat2, size2);
  }
  return ncon;
}

// ================================================================ 상자
PP_HD int raw_sphere_box(PreContact* con, real margin, const real* pos1, const real* size1, const real* pos2,
                         const real* mat2, const real* size2) {
  real tmp[3], center[3], clamped[3], deepest[3], t[3];
  sub3(tmp, pos1, pos2);
  mulmattvec3(center, mat2, tmp);
  copy3(clamped, center);
  for (int i = 0; i < 3; i++)
    if (size2[i] > 0) clamped[i] = clip(clamped[i], -size2[i], size2[i]);
  copy3(deepest, center);
  sub3(t, clamped, center);
  real dist = normalize3(t);
  if (dist - size1[0] > margin) return 0;
  real pos[3], normal[3];
  if (dist <= kMinVal) {
    real closest = (size2[0] + size2[1] + size2[2]) * 2;
    int k = 0;
    for (int i = 0; i < 6; i++) {
      real v = fabs(((i % 2) ? real(1) : real(-1)) * size2[i / 2] - center[i / 2]);
      if (closest > v) {
        closest = v;
        k = i;
      }
    }
    real nearest[3] = {0, 0, 0};
    nearest[k / 2] = (k % 2) ? real(-1) : real(1);
    copy3(pos, center);
    addtoscl3(pos, nearest, (size1[0] - closest) / 2);
    mulmatvec3(normal, mat2, nearest);
    dist = -closest;
  } else {
    addtoscl3(deepest, t, size1[0]);
    cp_zero3(pos);
    addtoscl3(pos, clamped, real(0.5));
    addtoscl3(pos, deepest, real(0.5));
    mulmatvec3(normal, mat2, t);
  }
  real tt[3], wpos[3];
  mulmatvec3(tt, mat2, pos);
  cp_add3(wpos, tt, pos2);
  cp_put(con, dist - size1[0], wpos, normal);
  return 1;
}

PP_HD int sphere_box(const GModel& m, const W& d, PreContact* con, int g1, int g2, real margin) {
  return raw_sphere_box(con, margin, gpos(d, g1), gsize(m, g1), gpos(d, g2), gmat(d, g2), gsize(m, g2));
}

// mjraw_CapsuleBox (C 코드의 분기를 그대로)
PP_HD int capsule_box(const GModel& m, const W& d, PreContact* con, int g1, int g2, real margin) {
  const real *pos1 = gpos(d, g1), *mat1 = gmat(d, g1), *size1 = gsize(m, g1);
  const real *pos2 = gpos(d, g2), *mat2 = gmat(d, g2), *size2 = gsize(m, g2);
  real halflength = size1[1];
  real secondpos = -4;
  real t[3], pos[3], axis[3], halfaxis[3];
  sub3(t, pos1, pos2);
  mulmattvec3(pos, mat2, t);
  real ax[3] = {mat1[2], mat1[5], mat1[8]};
  mulmattvec3(axis, mat2, ax);
  cp_scl3(halfaxis, axis, halflength);
  int axisdir = 0;
  if (halfaxis[0] > 0) axisdir += 1;
  if (halfaxis[1] > 0) axisdir += 2;
  if (halfaxis[2] > 0) axisdir += 4;
  real bestdistmax = margin + 2 * (size1[0] + halflength + size2[0] + size2[1] + size2[2]);
  bestdistmax *= bestdistmax;
  real bestdist = bestdistmax;
  real bestsegmentpos = 0;
  int cltype = -4, clface = 0, clcorner = 0, cledge = 0;
  real bestboxpos = 0;

  // 캡슐 끝점 ↔ 상자 면
  for (int i = -1; i <= 1; i += 2) {
    real tmp1[3], tmp2[3];
    copy3(tmp1, pos);
    addtoscl3(tmp1, halfaxis, real(i));
    copy3(tmp2, tmp1);
    int c1 = 0, c2 = -1;
    for (int j = 0; j < 3; j++) {
      if (tmp1[j] < -size2[j]) {
        c1 += 1;
        c2 = j;
        tmp1[j] = -size2[j];
      } else if (tmp1[j] > size2[j]) {
        c1 += 1;
        c2 = j;
        tmp1[j] = size2[j];
      }
    }
    if (c1 <= 1) {
      cp_subfrom3(tmp1, tmp2);
      real dist = dot3(tmp1, tmp1);
      if (dist < bestdist) {
        bestdist = dist;
        bestsegmentpos = real(i);
        cltype = -2 + i;
        clface = c2;
      }
    }
  }

  // 캡슐 축 ↔ 상자 모서리 12 개
  for (int j = 0; j < 3; j++) {
    for (int i = 0; i < 8; i++) {
      if ((i & (1 << j)) != 0) continue;
      real tmp3[3] = {((i & 1) ? real(1) : real(-1)) * size2[0], ((i & 2) ? real(1) : real(-1)) * size2[1],
                      ((i & 4) ? real(1) : real(-1)) * size2[2]};
      tmp3[j] = 0;
      real dif[3];
      sub3(dif, tmp3, pos);
      real ma = size2[j] * size2[j];
      real mb = -size2[j] * halfaxis[j];
      real mc = size1[1] * size1[1];
      real u = -size2[j] * dif[j];
      real v = dot3(halfaxis, dif);
      real det = ma * mc - mb * mb;
      if (fabs(det) < kMinVal) continue;
      real idet = 1 / det;
      real x1 = (mc * u - mb * v) * idet;
      real x2 = (ma * v - mb * u) * idet;
      int s1 = 1, s2 = 1;
      if (x1 > 1) {
        x1 = 1;
        s1 = 2;
        x2 = (v - mb) * (1 / mc);
      } else if (x1 < -1) {
        x1 = -1;
        s1 = 0;
        x2 = (v + mb) * (1 / mc);
      }
      if (x2 > 1) {
        x2 = 1;
        s2 = 2;
        x1 = (u - mb) * (1 / ma);
        if (x1 > 1) {
          x1 = 1;
          s1 = 2;
        } else if (x1 < -1) {
          x1 = -1;
          s1 = 0;
        }
      } else if (x2 < -1) {
        x2 = -1;
        s2 = 0;
        x1 = (u + mb) * (1 / ma);
        if (x1 > 1) {
          x1 = 1;
          s1 = 2;
        } else if (x1 < -1) {
          x1 = -1;
          s1 = 0;
        }
      }
      sub3(dif, tmp3, pos);
      addtoscl3(dif, halfaxis, -x2);
      dif[j] += size2[j] * x1;
      real dd = dot3(dif, dif);
      int c1 = s1 * 3 + s2;
      if (dd < bestdist - kMinVal) {
        bestdist = dd;
        bestsegmentpos = x2;
        bestboxpos = x1;
        int c2 = c1 / 6;
        clcorner = i + (1 << j) * c2;
        cledge = j;
        cltype = c1;
      }
    }
  }

  if (cltype == -4) return 0;

  // 둘째 접촉 위치 (Rust 의 'skip 블록: break 로 빠져나간다)
  do {
    if (cltype >= 0 && cltype / 3 != 1) {
      int c1 = axisdir ^ clcorner;
      if (c1 == 0 || c1 == 7) break;
      real mul = 0, de = 0, dp = 0;
      if (c1 == 1 || c1 == 2 || c1 == 4) {
        mul = 1;
        de = 1 - bestsegmentpos;
        dp = 1 + bestsegmentpos;
      }
      if (c1 == 3 || c1 == 5 || c1 == 6) {
        mul = -1;
        c1 = 7 - c1;
        dp = 1 - bestsegmentpos;
        de = 1 + bestsegmentpos;
      }
      int ax_, ax1, ax2;
      if (c1 == 1) { ax_ = 0; ax1 = 1; ax2 = 2; }
      else if (c1 == 2) { ax_ = 1; ax1 = 2; ax2 = 0; }
      else { ax_ = 2; ax1 = 0; ax2 = 1; }
      if (axis[ax_] * axis[ax_] > real(0.5)) {
        secondpos = de;
        real e1 = 2 * size2[ax_] / fabs(halfaxis[ax_]);
        if (e1 < secondpos) secondpos = e1;
        secondpos *= mul;
      } else {
        secondpos = dp;
        real e1 = 2 * size2[ax1] / fabs(halfaxis[ax1]);
        if (e1 < secondpos) secondpos = e1;
        e1 = 2 * size2[ax2] / fabs(halfaxis[ax2]);
        if (e1 < secondpos) secondpos = e1;
        secondpos *= -mul;
      }
    } else if (cltype >= 0 && cltype / 3 == 1) {
      int c1 = axisdir ^ clcorner;
      c1 &= 7 - (1 << cledge);
      if (c1 != 1 && c1 != 2 && c1 != 4) break;
      int ax1, ax2;
      if (cledge == 0) { ax1 = 1; ax2 = 2; }
      else if (cledge == 1) { ax1 = 2; ax2 = 0; }
      else { ax1 = 0; ax2 = 1; }
      int ax_ = cledge;
      if (fabs(axis[ax1]) > fabs(axis[ax2])) ax1 = ax2;
      ax2 = 3 - ax_ - ax1;
      real mul;
      if (c1 & (1 << ax2)) {
        mul = 1;
        secondpos = 1 - bestsegmentpos;
      } else {
        mul = -1;
        secondpos = 1 + bestsegmentpos;
      }
      real e1 = 2 * size2[ax2] / fabs(halfaxis[ax2]);
      if (e1 < secondpos) secondpos = e1;
      real e2 = (((axisdir & (1 << ax_)) != 0) == ((c1 & (1 << ax2)) != 0)) ? 1 - bestboxpos : 1 + bestboxpos;
      e1 = size2[ax_] * e2 / fabs(halfaxis[ax_]);
      if (e1 < secondpos) secondpos = e1;
      secondpos *= mul;
    } else if (cltype < 0) {
      if (clface == -1) break;
      real mul = (cltype == -3) ? real(1) : real(-1);
      secondpos = 2;
      real tmp1[3];
      copy3(tmp1, pos);
      addtoscl3(tmp1, halfaxis, -mul);
      for (int i = 0; i < 3; i++) {
        if (i != clface) {
          real e1 = (size2[i] - tmp1[i]) / halfaxis[i] * mul;
          if (e1 > 0 && e1 < secondpos) secondpos = e1;
          e1 = (-size2[i] - tmp1[i]) / halfaxis[i] * mul;
          if (e1 > 0 && e1 < secondpos) secondpos = e1;
        }
      }
      secondpos *= mul;
    }
  } while (0);

  real tmp1[3], tmp2[3];
  copy3(tmp1, pos);
  addtoscl3(tmp1, halfaxis, bestsegmentpos);
  mulmatvec3(tmp2, mat2, tmp1);
  addto3(tmp2, pos2);
  int n = raw_sphere_box(con, margin, tmp2, size1, pos2, mat2, size2);
  if (secondpos > -3) {
    copy3(tmp1, pos);
    addtoscl3(tmp1, halfaxis, secondpos + bestsegmentpos);
    mulmatvec3(tmp2, mat2, tmp1);
    addto3(tmp2, pos2);
    n += raw_sphere_box(con + n, margin, tmp2, size1, pos2, mat2, size2);
  }
  return n;
}

// ---------------------------------------------------------------- 상자-상자
constexpr real kBoxSepEps = 1e-13;
constexpr real kBoxParEps = 1e-16;
constexpr real kBoxSgnEps = 1e-9;
constexpr real kBoxDupEps = 1e-14;
constexpr real kBoxEdgeBias = 1e-6;
constexpr int kBoxMaxVert = 12;

// clipHalfPlane: sign*p[coord] <= limit 쪽만 남긴다. 모두 안이면 그대로. 꼭짓점 수(n)를 고친다.
PP_HD void cp_clip_half_plane(real (*poly)[3], int& n, int coord, real sign, real limit) {
  real dd[kBoxMaxVert];
  bool all_in = true;
  for (int k = 0; k < n; k++) {
    dd[k] = sign * poly[k][coord] - limit;
    if (!(dd[k] <= 0)) all_in = false;
  }
  if (all_in) return;
  real out[kBoxMaxVert][3];
  int no = 0;
  for (int k = 0; k < n; k++) {
    const real* p = poly[k];
    int k1 = (k + 1 == n) ? 0 : k + 1;
    real dp = dd[k], dq = dd[k1];
    if (dp <= 0 && no < kBoxMaxVert) {
      copy3(out[no], p);
      no++;
    }
    if (((dp < 0 && dq > 0) || (dp > 0 && dq < 0)) && no < kBoxMaxVert) {
      const real* q = poly[k1];
      real t = dp / (dp - dq);
      out[no][0] = p[0] + t * (q[0] - p[0]);
      out[no][1] = p[1] + t * (q[1] - p[1]);
      out[no][2] = p[2] + t * (q[2] - p[2]);
      no++;
    }
  }
  for (int k = 0; k < no; k++) copy3(poly[k], out[k]);
  n = no;
}

PP_HD int box_box(const GModel& m, const W& d, PreContact* con, int g1, int g2, real margin) {
  const real *pos1 = gpos(d, g1), *mat1 = gmat(d, g1), *size1 = gsize(m, g1);
  const real *pos2 = gpos(d, g2), *mat2 = gmat(d, g2), *size2 = gsize(m, g2);
  real t[3], pos21[3], pos12[3], rot[9], rotabs[9];
  sub3(t, pos2, pos1);
  mulmattvec3(pos21, mat1, t);
  sub3(t, pos1, pos2);
  mulmattvec3(pos12, mat2, t);
  mulmattmat3(rot, mat1, mat2);
  for (int k = 0; k < 9; k++) rotabs[k] = fabs(rot[k]);
  real septol = margin + kBoxSepEps * (size1[0] + size1[1] + size1[2] + size2[0] + size2[1] + size2[2]);
  real sep_best = -kMaxVal;
  int code = -1;
  // 면 법선 축 (상자 1)
  for (int i = 0; i < 3; i++) {
    real r2 = rotabs[3 * i] * size2[0] + rotabs[3 * i + 1] * size2[1] + rotabs[3 * i + 2] * size2[2];
    real sep = fabs(pos21[i]) - size1[i] - r2;
    if (sep > septol) return 0;
    if (sep > sep_best) {
      sep_best = sep;
      code = i;
    }
  }
  // 면 법선 축 (상자 2)
  for (int j = 0; j < 3; j++) {
    real r1 = rotabs[j] * size1[0] + rotabs[3 + j] * size1[1] + rotabs[6 + j] * size1[2];
    real sep = fabs(pos12[j]) - size2[j] - r1;
    if (sep > septol) return 0;
    if (sep > sep_best) {
      sep_best = sep;
      code = 3 + j;
    }
  }
  real sep_face = sep_best;
  int code_face = code;
  // 모서리 × 모서리 축
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      int i1 = (i + 1) % 3, i2 = (i + 2) % 3;
      real ax1 = -rot[3 * i2 + j];
      real ax2 = rot[3 * i1 + j];
      real norm2 = ax1 * ax1 + ax2 * ax2;
      if (norm2 < kBoxParEps) continue;
      real inv = 1 / sqrt(norm2);
      ax1 *= inv;
      ax2 *= inv;
      real r1 = size1[i1] * fabs(ax1) + size1[i2] * fabs(ax2);
      int j1 = (j + 1) % 3, j2 = (j + 2) % 3;
      real a21 = ax1 * rot[3 * i1 + j1] + ax2 * rot[3 * i2 + j1];
      real a22 = ax1 * rot[3 * i1 + j2] + ax2 * rot[3 * i2 + j2];
      real r2 = size2[j1] * fabs(a21) + size2[j2] * fabs(a22);
      real sep = fabs(ax1 * pos21[i1] + ax2 * pos21[i2]) - r1 - r2;
      if (sep > septol) return 0;
      if (sep - kBoxEdgeBias * fabs(sep) > sep_best && sep > sep_face) {
        sep_best = sep;
        code = 6 + 3 * i + j;
      }
    }
  }
  if (code < 0) return 0;
  if (code >= 6) {
    int i = (code - 6) / 3, j = (code - 6) % 3;
    int i1 = (i + 1) % 3, i2 = (i + 2) % 3;
    real axis[3] = {0, 0, 0};
    axis[i1] = -rot[3 * i2 + j];
    axis[i2] = rot[3 * i1 + j];
    normalize3(axis);
    real face_dot;
    if (code_face < 3) {
      face_dot = fabs(axis[code_face]);
    } else {
      int f = code_face - 3;
      face_dot = fabs(axis[0] * rot[f] + axis[1] * rot[3 + f] + axis[2] * rot[6 + f]);
    }
    if (face_dot > real(0.99) && sep_best < sep_face + real(0.05) * fabs(sep_face) + kMinVal) {
      code = code_face;
      sep_best = sep_face;
    }
  }

  if (code >= 6) {
    // 모서리-모서리 접촉 1 개
    int i = (code - 6) / 3, j = (code - 6) % 3;
    int i1 = (i + 1) % 3, i2 = (i + 2) % 3;
    int j1 = (j + 1) % 3, j2 = (j + 2) % 3;
    real axis[3] = {0, 0, 0};
    axis[i1] = -rot[3 * i2 + j];
    axis[i2] = rot[3 * i1 + j];
    normalize3(axis);
    if (dot3(axis, pos21) < 0) {
      axis[0] = -axis[0]; axis[1] = -axis[1]; axis[2] = -axis[2];
    }
    real a2[3] = {axis[0] * rot[0] + axis[1] * rot[3] + axis[2] * rot[6],
                  axis[0] * rot[1] + axis[1] * rot[4] + axis[2] * rot[7],
                  axis[0] * rot[2] + axis[1] * rot[5] + axis[2] * rot[8]};
    int amb1 = -1, amb2 = -1;
    if (fabs(axis[i1]) < kBoxSgnEps) amb1 = i1;
    else if (fabs(axis[i2]) < kBoxSgnEps) amb1 = i2;
    if (fabs(a2[j1]) < kBoxSgnEps) amb2 = j1;
    else if (fabs(a2[j2]) < kBoxSgnEps) amb2 = j2;
    real d2[3] = {rot[j], rot[3 + j], rot[6 + j]};
    real b = d2[i];
    real denom = 1 - b * b;
    real w1[3] = {0, 0, 0}, w2[3] = {0, 0, 0};
    real best_d2 = kMaxVal;
    int nv1 = amb1 >= 0 ? 2 : 1, nv2 = amb2 >= 0 ? 2 : 1;
    for (int v1 = 0; v1 < nv1; v1++) {
      for (int v2 = 0; v2 < nv2; v2++) {
        real c1[3] = {0, 0, 0};
        c1[i1] = axis[i1] >= 0 ? size1[i1] : -size1[i1];
        c1[i2] = axis[i2] >= 0 ? size1[i2] : -size1[i2];
        if (amb1 >= 0 && v1 != 0) c1[amb1] = -c1[amb1];
        real cc[3] = {0, 0, 0};
        cc[j1] = a2[j1] >= 0 ? -size2[j1] : size2[j1];
        cc[j2] = a2[j2] >= 0 ? -size2[j2] : size2[j2];
        if (amb2 >= 0 && v2 != 0) cc[amb2] = -cc[amb2];
        real c2[3], e[3];
        mulmatvec3(c2, rot, cc);
        addto3(c2, pos21);
        sub3(e, c2, c1);
        real d1e = e[i];
        real d2e = dot3(d2, e);
        real s = denom < kMinVal ? real(0) : (d1e - b * d2e) / denom;
        s = clip(s, -size1[i], size1[i]);
        real tt = clip(b * s - d2e, -size2[j], size2[j]);
        s = clip(d1e + b * tt, -size1[i], size1[i]);
        real p1[3], p2[3], gap[3];
        copy3(p1, c1);
        p1[i] += s;
        copy3(p2, c2);
        addtoscl3(p2, d2, tt);
        sub3(gap, p2, p1);
        real gap2 = dot3(gap, gap);
        if (gap2 < best_d2) {
          best_d2 = gap2;
          copy3(w1, p1);
          copy3(w2, p2);
        }
      }
    }
    real gap[3];
    sub3(gap, w2, w1);
    real dist = dot3(gap, axis);
    if (dist > septol) return 0;
    real mid[3] = {real(0.5) * (w1[0] + w2[0]), real(0.5) * (w1[1] + w2[1]), real(0.5) * (w1[2] + w2[2])};
    real tw[3], wpos[3], wnormal[3];
    mulmatvec3(tw, mat1, mid);
    cp_add3(wpos, tw, pos1);
    mulmatvec3(wnormal, mat1, axis);
    cp_put(con, dist, wpos, wnormal);
    return 1;
  }

  // 면 접촉: 기준 면(ref)에 상대 면(inc)을 잘라 넣는다
  bool ref1 = code < 3;
  int a = ref1 ? code : code - 3;
  const real* sizeref = ref1 ? size1 : size2;
  const real* sizeinc = ref1 ? size2 : size1;
  const real* posref = ref1 ? pos1 : pos2;
  const real* matref = ref1 ? mat1 : mat2;
  const real* posoi = ref1 ? pos21 : pos12;
  real rinc[9];
  if (ref1) {
    copy9(rinc, rot);
  } else {
    rinc[0] = rot[0]; rinc[1] = rot[3]; rinc[2] = rot[6];
    rinc[3] = rot[1]; rinc[4] = rot[4]; rinc[5] = rot[7];
    rinc[6] = rot[2]; rinc[7] = rot[5]; rinc[8] = rot[8];
  }
  real sgn = posoi[a] >= 0 ? real(1) : real(-1);
  int binc = 0;
  for (int k = 1; k < 3; k++)
    if (fabs(rinc[3 * a + k]) > fabs(rinc[3 * a + binc])) binc = k;
  real tinc = sgn * rinc[3 * a + binc] > 0 ? real(-1) : real(1);
  int ax = (a + 1) % 3, ay = (a + 2) % 3;
  int bu = (binc + 1) % 3, bv = (binc + 2) % 3;
  real cx[3], du[3], dv[3];
  for (int r = 0; r < 3; r++) {
    int c = r == 0 ? ax : (r == 1 ? ay : a);
    cx[r] = posoi[c] + tinc * sizeinc[binc] * rinc[3 * c + binc];
    du[r] = sizeinc[bu] * rinc[3 * c + bu];
    dv[r] = sizeinc[bv] * rinc[3 * c + bv];
  }
  cx[2] = sgn * cx[2] - sizeref[a];
  du[2] *= sgn;
  dv[2] *= sgn;
  real poly[kBoxMaxVert][3];
  int npoly = 0;
  for (int k = 0; k < 4; k++) {
    // 꼭짓점 부호 (+,+) (-,+) (-,-) (+,-)
    real su = (k == 0 || k == 3) ? real(1) : real(-1);
    real sv = (k < 2) ? real(1) : real(-1);
    poly[npoly][0] = cx[0] + su * du[0] + sv * dv[0];
    poly[npoly][1] = cx[1] + su * du[1] + sv * dv[1];
    poly[npoly][2] = cx[2] + su * du[2] + sv * dv[2];
    npoly++;
  }
  cp_clip_half_plane(poly, npoly, 0, real(1), sizeref[ax]);
  cp_clip_half_plane(poly, npoly, 0, real(-1), sizeref[ax]);
  cp_clip_half_plane(poly, npoly, 1, real(1), sizeref[ay]);
  cp_clip_half_plane(poly, npoly, 1, real(-1), sizeref[ay]);
  real acc[kBoxMaxVert][3];
  int nacc = 0;
  real dupe2 = kBoxDupEps * (sizeref[ax] * sizeref[ax] + sizeref[ay] * sizeref[ay]);
  for (int k = 0; k < npoly; k++) {
    const real* v = poly[k];
    if (v[2] > margin) continue;
    bool dupe = false;
    for (int q = 0; q < nacc; q++) {
      real dx = acc[q][0] - v[0];
      real dy = acc[q][1] - v[1];
      if (dx * dx + dy * dy < dupe2) {
        dupe = true;
        break;
      }
    }
    if (!dupe) {
      copy3(acc[nacc], v);
      nacc++;
    }
  }
  if (nacc == 0) return 0;
  real nsign = ref1 ? sgn : -sgn;
  real normal[3] = {nsign * matref[a], nsign * matref[3 + a], nsign * matref[6 + a]};
  for (int k = 0; k < nacc; k++) {
    const real* v = acc[k];
    real posc[3] = {0, 0, 0};
    posc[ax] = v[0];
    posc[ay] = v[1];
    posc[a] = sgn * (sizeref[a] + real(0.5) * v[2]);
    real tw[3], wpos[3];
    mulmatvec3(tw, matref, posc);
    cp_add3(wpos, tw, posref);
    cp_put(con + k, v[2], wpos, normal);
  }
  return nacc;
}

}  // namespace PP_NS
}  // namespace pp
