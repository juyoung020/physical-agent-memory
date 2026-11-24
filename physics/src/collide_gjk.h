// MuJoCo nativeccd (engine_collision_gjk.c): GJK 거리, EPA 침투 깊이, 다각형 자르기 다점 접촉.
// CcdObj(mjCCDObj) 와 geom 지지 함수(engine_collision_convex.c 앞부분)도 여기에 둔다.
// 쓰는 쪽은 collide_convex.h 를 포함한다.
// 연산 순서는 MuJoCo 4.0.1 과 같다 (FP64 에서 접촉이 비트 단위로 같다).
#pragma once
#include <cfloat>
#include <limits>
#include "collide_common.h"

namespace pp {
namespace PP_NS {

// ------------------------------------------------------------------ 용량 · 상수
constexpr int kCcdMaxIter = 64;                    // ccd_iterations 상한 (모델 값을 여기로 자른다)
constexpr int kCcdMaxVerts = 6 + kCcdMaxIter;      // 다면체 꼭짓점: 5 + N (MuJoCo) + polytope2 의 임시 1 개
constexpr int kCcdMaxFaces = 6 * kCcdMaxIter;      // 다면체 면: 6 * N (MuJoCo)
constexpr int kCcdMaxHorizon = 24 + (kCcdMaxIter > 35 ? kCcdMaxIter - 35 : 0);  // 지평선 모서리 (MuJoCo)
constexpr int kCcdMaxPoly = 128;                   // 메시 다각형 꼭짓점 상한 (npolygonmax, SO-101 모델은 80)
constexpr int kCcdMaxDeg = 64;                     // 메시 꼭짓점에 붙은 면 수 상한 (nmeshdegmax, SO-101 모델은 50)
constexpr int kCcdMaxClip = 2 * kCcdMaxPoly;       // 자른 다각형 꼭짓점: 2 * npolygonmax (MuJoCo)

// FP32 는 MuJoCo mjUSESINGLE 의 값
constexpr real kCxMaxLimit = std::numeric_limits<real>::max();            // mjMAX_LIMIT
constexpr real kCxMinVal2 = kMinVal * kMinVal;                            // mjMINVAL2
constexpr real kCxMinDist2 = sizeof(real) == 4 ? (real)1e-17 : kCxMinVal2;  // mjMINDIST2/3/4
constexpr real kCxMinEpaTol = sizeof(real) == 4 ? (real)1e-7 : kMinVal;   // mjMINEPATOL
constexpr real kCxMinEpaTol2 = kCxMinEpaTol * kCxMinEpaTol;
constexpr real kCxFaceTol = 0.996;
constexpr real kCxEdgeTol = 0.0888;
constexpr int kCxHillclimbMin = 10;                // mjMESH_HILLCLIMB_MIN

enum { EPA_NOCONTACT = -1 };
// 다면체 만들기 사이의 넘김 (MuJoCo 의 서로 부르기를 반복문으로 푼다)
enum { CX_GO_P2 = 100, CX_GO_P3 = 101, CX_GO_P3_ALLOW = 102 };

enum {
  SUPP_SPHERE = 0, SUPP_CAPSULE, SUPP_ELLIPSOID, SUPP_CYLINDER, SUPP_BOX, SUPP_MESH, SUPP_HILL, SUPP_POINT,
  SUPP_LINE, SUPP_NONE
};

// ------------------------------------------------------------------ CcdObj (mjCCDObj)
// 메시 자료 (모델 배열의 조각)
struct CcdMesh {
  int nvert, polynum;
  const float* vert;         // 꼭짓점 (메시 기준)
  const int* polymapadr;     // 꼭짓점 기준
  const int* polymapnum;
  const int* polymap;        // 모델 전체
  const int* polyvertadr;    // 메시의 다각형 기준
  const int* polyvertnum;
  const int* polyvert;       // 모델 전체
  const real* polynormal;    // 메시의 다각형 기준
  const int* graph;          // 언덕 오르기 그래프 (없으면 null)
  const int* extrema;        // 27 칸
};

struct CcdObj {
  int geom, geom_type;
  real size[4], pos[3], mat[9];
  int vertindex, meshindex;
  real margin;
  real suppvert[12];
  int suppind[4];
  int nsupp;
  bool has_mesh;
  CcdMesh mesh;
  int support;
};

// mjc_initCCDObj
PP_HD void cx_init_obj(CcdObj& o, const GModel& m, const W& d, int g, real margin) {
  int gt = m.geom_type[g];
  const real* s = m.geom_size + 3 * g;
  o.geom = g;
  o.geom_type = gt;
  o.size[0] = s[0]; o.size[1] = s[1]; o.size[2] = s[2]; o.size[3] = 0;
  copy3(o.pos, d.geom_xpos + 3 * g);
  copy9(o.mat, d.geom_xmat + 9 * g);
  o.vertindex = -1;
  o.meshindex = -1;
  o.margin = margin;
  for (int i = 0; i < 12; i++) o.suppvert[i] = 0;
  for (int i = 0; i < 4; i++) o.suppind[i] = 0;
  o.nsupp = 0;
  o.has_mesh = false;
  o.mesh.nvert = 0; o.mesh.polynum = 0;
  o.mesh.vert = nullptr; o.mesh.polymapadr = nullptr; o.mesh.polymapnum = nullptr; o.mesh.polymap = nullptr;
  o.mesh.polyvertadr = nullptr; o.mesh.polyvertnum = nullptr; o.mesh.polyvert = nullptr;
  o.mesh.polynormal = nullptr; o.mesh.graph = nullptr; o.mesh.extrema = nullptr;
  o.support = SUPP_NONE;
  switch (gt) {
    case GEOM_ELLIPSOID: o.support = SUPP_ELLIPSOID; break;
    case GEOM_SPHERE: o.support = SUPP_SPHERE; break;
    case GEOM_CAPSULE: o.support = SUPP_CAPSULE; break;
    case GEOM_CYLINDER: o.support = SUPP_CYLINDER; break;
    case GEOM_BOX: o.support = SUPP_BOX; break;
    case GEOM_MESH: {
      int id = m.geom_dataid[g];
      if (id < 0) {
        o.support = SUPP_NONE;
      } else {
        int va = m.mesh_vertadr[id];
        int nv = m.mesh_vertnum[id];
        int pa = m.mesh_polyadr[id];
        int ga = m.mesh_graphadr[id];
        bool hill = ga >= 0 && m.mesh_vertnum[id] >= kCxHillclimbMin;
        o.has_mesh = true;
        o.mesh.nvert = nv;
        o.mesh.polynum = m.mesh_polynum[id];
        o.mesh.vert = m.mesh_vert + 3 * va;
        o.mesh.polymapadr = m.mesh_polymapadr + va;
        o.mesh.polymapnum = m.mesh_polymapnum + va;
        o.mesh.polymap = m.mesh_polymap;
        o.mesh.polyvertadr = m.mesh_polyvertadr + pa;
        o.mesh.polyvertnum = m.mesh_polyvertnum + pa;
        o.mesh.polyvert = m.mesh_polyvert;
        o.mesh.polynormal = m.mesh_polynormal + 3 * pa;
        o.mesh.graph = hill ? m.mesh_graph + ga : nullptr;
        o.mesh.extrema = m.mesh_extrema + 27 * id;
        o.support = hill ? SUPP_HILL : SUPP_MESH;
      }
      break;
    }
    default: o.support = SUPP_NONE; break;
  }
}

// 지역 → 전역
PP_HD void cx_ltg(real* res, const real* mat, const real* pos, const real* l) {
  real r0 = mat[0] * l[0] + mat[1] * l[1] + mat[2] * l[2] + pos[0];
  real r1 = mat[3] * l[0] + mat[4] * l[1] + mat[5] * l[2] + pos[1];
  real r2 = mat[6] * l[0] + mat[7] * l[1] + mat[8] * l[2] + pos[2];
  res[0] = r0; res[1] = r1; res[2] = r2;
}
// 방향을 지역으로
PP_HD void cx_ld(real* l, const real* mat, const real* dir) {
  l[0] = mat[0] * dir[0] + mat[3] * dir[1] + mat[6] * dir[2];
  l[1] = mat[1] * dir[0] + mat[4] * dir[1] + mat[7] * dir[2];
  l[2] = mat[2] * dir[0] + mat[5] * dir[1] + mat[8] * dir[2];
}
PP_HD real cx_dot3f(const real* l, const float* vt, int i) {
  return l[0] * (real)vt[3 * i] + l[1] * (real)vt[3 * i + 1] + l[2] * (real)vt[3 * i + 2];
}

// 지지점 (geom 지지 함수, margin 제외). res 는 dir 과 다른 곳.
PP_HD void cx_obj_support(real* res, CcdObj& o, const real* dir) {
  const real* mat = o.mat;
  const real* pos = o.pos;
  switch (o.support) {
    case SUPP_POINT:
      res[0] = pos[0]; res[1] = pos[1]; res[2] = pos[2];
      return;
    case SUPP_SPHERE: {
      real r = o.size[0];
      res[0] = r * dir[0] + pos[0]; res[1] = r * dir[1] + pos[1]; res[2] = r * dir[2] + pos[2];
      return;
    }
    case SUPP_LINE: {
      real dot = mat[2] * dir[0] + mat[5] * dir[1] + mat[8] * dir[2];
      real scl = dot >= 0 ? o.size[1] : -o.size[1];
      res[0] = mat[2] * scl + pos[0]; res[1] = mat[5] * scl + pos[1]; res[2] = mat[8] * scl + pos[2];
      return;
    }
    case SUPP_CAPSULE: {
      real l[3];
      cx_ld(l, mat, dir);
      real r = o.size[0];
      real s[3] = {l[0] * r, l[1] * r, l[2] * r};
      s[2] += l[2] >= 0 ? o.size[1] : -o.size[1];
      cx_ltg(res, mat, pos, s);
      return;
    }
    case SUPP_ELLIPSOID: {
      real l[3];
      cx_ld(l, mat, dir);
      const real* sz = o.size;
      real s[3] = {l[0] * sz[0], l[1] * sz[1], l[2] * sz[2]};
      real n2 = s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
      if (n2 < kMinVal * kMinVal) {
        res[0] = mat[0] * sz[0] + pos[0]; res[1] = mat[3] * sz[0] + pos[1]; res[2] = mat[6] * sz[0] + pos[2];
        return;
      }
      real inv = 1 / sqrt(n2);
      s[0] *= inv * sz[0];
      s[1] *= inv * sz[1];
      s[2] *= inv * sz[2];
      cx_ltg(res, mat, pos, s);
      return;
    }
    case SUPP_CYLINDER: {
      real l[3];
      cx_ld(l, mat, dir);
      real n2 = l[0] * l[0] + l[1] * l[1];
      real scl = n2 >= kMinVal * kMinVal ? o.size[0] / sqrt(n2) : (real)0;
      real s[3] = {scl * l[0], scl * l[1], l[2] >= 0 ? o.size[1] : -o.size[1]};
      o.vertindex = l[2] >= 0 ? 0 : 1;
      cx_ltg(res, mat, pos, s);
      return;
    }
    case SUPP_BOX: {
      real l[3];
      cx_ld(l, mat, dir);
      const real* sz = o.size;
      real s[3] = {l[0] >= 0 ? sz[0] : -sz[0], l[1] >= 0 ? sz[1] : -sz[1], l[2] >= 0 ? sz[2] : -sz[2]};
      o.vertindex = (s[0] > 0 ? 1 : 0) | (s[1] > 0 ? 2 : 0) | (s[2] > 0 ? 4 : 0);
      cx_ltg(res, mat, pos, s);
      return;
    }
    case SUPP_MESH: {
      real l[3];
      cx_ld(l, mat, dir);
      const float* vt = o.mesh.vert;
      real max = -(real)FLT_MAX;
      int imax = 0;
      if (o.vertindex >= 0) {
        imax = o.vertindex;
        max = cx_dot3f(l, vt, imax);
      }
      for (int i = 0; i < o.mesh.nvert; i++) {
        real v = cx_dot3f(l, vt, i);
        if (v > max) {
          max = v;
          imax = i;
        }
      }
      o.vertindex = imax;
      real s[3] = {(real)vt[3 * imax], (real)vt[3 * imax + 1], (real)vt[3 * imax + 2]};
      cx_ltg(res, mat, pos, s);
      return;
    }
    case SUPP_HILL: {
      const int* g = o.mesh.graph;
      int nv = g[0];
      const int* edgeadr = g + 2;
      const int* gid = g + 2 + nv;
      const int* eloc = g + 2 + 2 * nv;
      const float* vt = o.mesh.vert;
      real l[3];
      cx_ld(l, mat, dir);
      int cx = (l[0] > (real)0.4 ? 1 : 0) + 1 - (l[0] < (real)-0.4 ? 1 : 0);
      int cy = (l[1] > (real)0.4 ? 1 : 0) + 1 - (l[1] < (real)-0.4 ? 1 : 0);
      int cz = (l[2] > (real)0.4 ? 1 : 0) + 1 - (l[2] < (real)-0.4 ? 1 : 0);
      int grid = o.mesh.extrema[cx * 9 + cy * 3 + cz];
      int imax;
      if (o.meshindex >= 0) {
        real cached = cx_dot3f(l, vt, gid[o.meshindex]);
        real seed = cx_dot3f(l, vt, gid[grid]);
        imax = seed > cached ? grid : o.meshindex;
      } else {
        imax = grid;
      }
      real max = cx_dot3f(l, vt, gid[imax]);
      int prev = -1;
      while (imax != prev) {
        prev = imax;
        int i = edgeadr[imax];
        for (;;) {
          int sub = eloc[i];
          if (sub < 0) break;
          real v = cx_dot3f(l, vt, gid[sub]);
          if (v > max) {
            max = v;
            imax = sub;
          }
          i++;
        }
      }
      o.meshindex = imax;
      int gi = gid[imax];
      o.vertindex = gi;
      real s[3] = {(real)vt[3 * gi], (real)vt[3 * gi + 1], (real)vt[3 * gi + 2]};
      cx_ltg(res, mat, pos, s);
      return;
    }
    default:
      res[0] = 0; res[1] = 0; res[2] = 0;
      return;
  }
}

// ------------------------------------------------------------------ 상태 · 작업 공간
struct CcdConfig {
  int max_iterations;
  real tolerance;
  int max_contacts;
  real dist_cutoff;
};

// mjCCDStatus
struct CcdStatus {
  bool separated;
  real dist[kMaxConPair];
  real x1[3 * kMaxConPair];
  real x2[3 * kMaxConPair];
  int nx;
  int max_iterations;
  real tolerance;
  int max_contacts;
  real dist_cutoff;
  int gjk_iterations, epa_iterations, epa_status;
};

struct CcdVertex {
  real vert[3], vert1[3], vert2[3];
  int index1, index2;
};

struct CcdFace {
  int verts[3], adj[3];
  real v[3], dist2;
  int index;
};

// 지평선 찾기의 스택 한 칸 (MuJoCo horizonRec 의 재귀를 푼 것)
struct CcdFrame {
  short fi;
  signed char e, k, ret;
};

// 세계마다 하나 (W::s_col): 상태 + EPA 다면체 + 다점 접촉 작업 배열
struct CcdScratch {
  CcdStatus st;
  // 다면체
  CcdVertex verts[kCcdMaxVerts];
  CcdFace faces[kCcdMaxFaces];
  int map[kCcdMaxFaces];
  int hz_idx[kCcdMaxHorizon], hz_edge[kCcdMaxHorizon];
  CcdFrame stack[kCcdMaxFaces + 1];
  int nverts, nfaces, nmap, maxfaces, hz_n, hz_max;
  real center[3], hz_w[3];
  // 다점 접촉
  int idx1[kCcdMaxDeg], idx2[kCcdMaxDeg];
  real n1[3 * kCcdMaxDeg], n2[3 * kCcdMaxDeg], edge[3 * kCcdMaxDeg], endverts[3 * kCcdMaxDeg];
  real face1[3 * kCcdMaxPoly], face2[3 * kCcdMaxPoly];
  real polygon[3 * kCcdMaxClip], clipped[3 * kCcdMaxClip], pn[3 * kCcdMaxPoly];
};
static_assert(sizeof(CcdScratch) <= (size_t)kColBytes, "CcdScratch 가 s_col 보다 크다");

PP_HD void cx_status_init(CcdStatus& st) {
  st.separated = false;
  for (int i = 0; i < kMaxConPair; i++) st.dist[i] = 0;
  for (int i = 0; i < 3 * kMaxConPair; i++) { st.x1[i] = 0; st.x2[i] = 0; }
  st.nx = 0;
  st.max_iterations = 0;
  st.tolerance = 0;
  st.max_contacts = 0;
  st.dist_cutoff = 0;
  st.gjk_iterations = 0;
  st.epa_iterations = 0;
  st.epa_status = EPA_NOCONTACT;
}

// ------------------------------------------------------------------ 벡터 도우미 (값으로 돌려준다)
struct cx_V {
  real x[3];
};
PP_HD cx_V cx_v(const real* a) { cx_V r; r.x[0] = a[0]; r.x[1] = a[1]; r.x[2] = a[2]; return r; }
PP_HD cx_V cx_v(real a, real b, real c) { cx_V r; r.x[0] = a; r.x[1] = b; r.x[2] = c; return r; }
PP_HD void cx_set(real* d, const cx_V& a) { d[0] = a.x[0]; d[1] = a.x[1]; d[2] = a.x[2]; }
PP_HD cx_V cx_add3(const real* a, const real* b) { return cx_v(a[0] + b[0], a[1] + b[1], a[2] + b[2]); }
PP_HD cx_V cx_sub3(const real* a, const real* b) { return cx_v(a[0] - b[0], a[1] - b[1], a[2] - b[2]); }
PP_HD cx_V cx_scl3(const real* a, real s) { return cx_v(s * a[0], s * a[1], s * a[2]); }
PP_HD cx_V cx_addscl3(const real* a, const real* b, real s) {
  return cx_v(a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2]);
}
PP_HD cx_V cx_cross3(const real* a, const real* b) {
  return cx_v(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]);
}
PP_HD real cx_det3(const real* v1, const real* v2, const real* v3) {
  return v1[0] * (v2[1] * v3[2] - v2[2] * v3[1]) + v1[1] * (v2[2] * v3[0] - v2[0] * v3[2]) +
         v1[2] * (v2[0] * v3[1] - v2[1] * v3[0]);
}

PP_HD bool cx_discrete_geom(const CcdObj& o) {
  if (o.margin != 0) return false;
  if (o.support == SUPP_POINT || o.support == SUPP_LINE) return true;
  return o.geom_type == GEOM_MESH || o.geom_type == GEOM_BOX;
}

// Minkowski 차 지지점
PP_HD void cx_support(CcdVertex& v, CcdObj& o1, CcdObj& o2, const real* dir, const real* dir_neg) {
  real v1[3], v2[3];
  cx_obj_support(v1, o1, dir);
  if (o1.margin > 0 && o1.geom >= 0) {
    real mg = (real)0.5 * o1.margin;
    v1[0] += dir[0] * mg;
    v1[1] += dir[1] * mg;
    v1[2] += dir[2] * mg;
  }
  cx_obj_support(v2, o2, dir_neg);
  if (o2.margin > 0 && o2.geom >= 0) {
    real mg = (real)0.5 * o2.margin;
    v2[0] += dir_neg[0] * mg;
    v2[1] += dir_neg[1] * mg;
    v2[2] += dir_neg[2] * mg;
  }
  cx_set(v.vert, cx_sub3(v1, v2));
  copy3(v.vert1, v1);
  copy3(v.vert2, v2);
  v.index1 = o1.vertindex;
  v.index2 = o2.vertindex;
}

PP_HD void cx_gjk_support(CcdVertex& v, CcdObj& o1, CcdObj& o2, const real* x, real xn) {
  cx_V dir_neg = cx_scl3(x, 1 / xn);
  cx_V dir = cx_scl3(dir_neg.x, -1);
  cx_support(v, o1, o2, dir.x, dir_neg.x);
}

PP_HD cx_V cx_lincomb(const real* c, int n, const real* v1, const real* v2, const real* v3, const real* v4) {
  switch (n) {
    case 1: return cx_v(c[0] * v1[0], c[0] * v1[1], c[0] * v1[2]);
    case 2:
      return cx_v(c[0] * v1[0] + c[1] * v2[0], c[0] * v1[1] + c[1] * v2[1], c[0] * v1[2] + c[1] * v2[2]);
    case 3:
      return cx_v(c[0] * v1[0] + c[1] * v2[0] + c[2] * v3[0], c[0] * v1[1] + c[1] * v2[1] + c[2] * v3[1],
                  c[0] * v1[2] + c[1] * v2[2] + c[2] * v3[2]);
    case 4:
      return cx_v(c[0] * v1[0] + c[1] * v2[0] + c[2] * v3[0] + c[3] * v4[0],
                  c[0] * v1[1] + c[1] * v2[1] + c[2] * v3[1] + c[3] * v4[1],
                  c[0] * v1[2] + c[1] * v2[2] + c[2] * v3[2] + c[3] * v4[2]);
    default: return cx_v(0, 0, 0);
  }
}

// 원점을 평면에 내린다. true 면 실패.
PP_HD bool cx_project_origin_plane(real* res, const real* v1, const real* v2, const real* v3) {
  cx_V d21 = cx_sub3(v2, v1);
  cx_V d31 = cx_sub3(v3, v1);
  cx_V d32 = cx_sub3(v3, v2);
  cx_V n = cx_cross3(d32.x, d21.x);
  real nv = dot3(n.x, v2);
  real nn = dot3(n.x, n.x);
  if (nn == 0) return true;
  if (nv != 0 && nn > kMinVal) {
    cx_set(res, cx_scl3(n.x, nv / nn));
    return false;
  }
  n = cx_cross3(d21.x, d31.x);
  nv = dot3(n.x, v1);
  nn = dot3(n.x, n.x);
  if (nn == 0) return true;
  if (nv != 0 && nn > kMinVal) {
    cx_set(res, cx_scl3(n.x, nv / nn));
    return false;
  }
  n = cx_cross3(d31.x, d32.x);
  nv = dot3(n.x, v3);
  nn = dot3(n.x, n.x);
  if (nn == 0) return true;
  cx_set(res, cx_scl3(n.x, nv / nn));
  return false;
}

// 원점을 직선에 내린다. true 면 실패.
PP_HD bool cx_project_origin_line(real* res, const real* v1, const real* v2) {
  cx_V diff = cx_sub3(v2, v1);
  real dd = dot3(diff.x, diff.x);
  if (dd < kCxMinVal2) return true;
  real scl = -(dot3(v2, diff.x) / dd);
  real r0 = v2[0] + scl * diff.x[0], r1 = v2[1] + scl * diff.x[1], r2 = v2[2] + scl * diff.x[2];
  res[0] = r0; res[1] = r1; res[2] = r2;
  return false;
}

PP_HD int cx_same_sign2(real a, real b) {
  if (a > 0 && b > 0) return 1;
  if (a < 0 && b < 0) return -1;
  return 0;
}

PP_HD void cx_s1d(real* lambda, const real* s1, const real* s2) {
  real p_o[3] = {0, 0, 0};
  if (cx_project_origin_line(p_o, s1, s2)) {
    lambda[0] = 0; lambda[1] = 1;
    return;
  }
  real mu = s1[0] - s2[0];
  real mu_max = mu;
  int index = 0;
  mu = s1[1] - s2[1];
  if (fabs(mu) >= fabs(mu_max)) {
    mu_max = mu;
    index = 1;
  }
  mu = s1[2] - s2[2];
  if (fabs(mu) >= fabs(mu_max)) {
    mu_max = mu;
    index = 2;
  }
  real c1 = p_o[index] - s2[index];
  real c2 = s1[index] - p_o[index];
  int comp1 = cx_same_sign2(mu_max, c1);
  int comp2 = cx_same_sign2(mu_max, c2);
  if (comp1 != 0 && comp2 != 0) {
    lambda[0] = c1 / mu_max; lambda[1] = c2 / mu_max;
  } else if (comp1 != 0) {
    lambda[0] = 1; lambda[1] = 0;
  } else {
    lambda[0] = 0; lambda[1] = 1;
  }
}

PP_HD void cx_s2d(real* lambda, const real* s1, const real* s2, const real* s3) {
  int comp1 = 0, comp2 = 0, comp3 = 0;
  real p_o[3] = {0, 0, 0};
  if (!cx_project_origin_plane(p_o, s1, s2, s3)) {
    cx_V d21 = cx_sub3(s2, s1);
    cx_V d31 = cx_sub3(s3, s1);
    real m14 = d21.x[1] * d31.x[2] - d21.x[2] * d31.x[1];
    real m24 = d21.x[0] * d31.x[2] - d21.x[2] * d31.x[0];
    real m34 = d21.x[0] * d31.x[1] - d21.x[1] * d31.x[0];
    real mu1 = fabs(m14), mu2 = fabs(m24), mu3 = fabs(m34);
    real mmax;
    int x, y;
    if (mu1 >= mu2 && mu1 >= mu3) {
      mmax = m14; x = 1; y = 2;
    } else if (mu2 >= mu3) {
      mmax = m24; x = 0; y = 2;
    } else {
      mmax = m34; x = 0; y = 1;
    }
    real d1[2] = {s1[x] - p_o[x], s1[y] - p_o[y]};
    real d2[2] = {s2[x] - p_o[x], s2[y] - p_o[y]};
    real d3[2] = {s3[x] - p_o[x], s3[y] - p_o[y]};
    real c31 = d2[0] * d3[1] - d3[0] * d2[1];
    real c32 = d3[0] * d1[1] - d1[0] * d3[1];
    real c33 = d1[0] * d2[1] - d2[0] * d1[1];
    comp1 = cx_same_sign2(mmax, c31);
    comp2 = cx_same_sign2(mmax, c32);
    comp3 = cx_same_sign2(mmax, c33);
    if (comp1 != 0 && comp2 != 0 && comp3 != 0) {
      real m_det = c31 + c32 + c33;
      lambda[0] = c31 / m_det; lambda[1] = c32 / m_det; lambda[2] = c33 / m_det;
      return;
    }
  }
  real dmin = kCxMaxLimit;
  const real z3[3] = {0, 0, 0};
  if (comp1 == 0) {
    real l[2] = {0, 0};
    cx_s1d(l, s2, s3);
    cx_V x = cx_lincomb(l, 2, s2, s3, z3, z3);
    real d = dot3(x.x, x.x);
    lambda[0] = 0; lambda[1] = l[0]; lambda[2] = l[1];
    dmin = d;
  }
  if (comp2 == 0) {
    real l[2] = {0, 0};
    cx_s1d(l, s1, s3);
    cx_V x = cx_lincomb(l, 2, s1, s3, z3, z3);
    real d = dot3(x.x, x.x);
    if (d < dmin) {
      lambda[0] = l[0]; lambda[1] = 0; lambda[2] = l[1];
      dmin = d;
    }
  }
  if (comp3 == 0) {
    real l[2] = {0, 0};
    cx_s1d(l, s1, s2);
    cx_V x = cx_lincomb(l, 2, s1, s2, z3, z3);
    real d = dot3(x.x, x.x);
    if (d < dmin) {
      lambda[0] = l[0]; lambda[1] = l[1]; lambda[2] = 0;
    }
  }
}

PP_HD void cx_s3d(real* lambda, const real* s1, const real* s2, const real* s3, const real* s4) {
  real c41 = -cx_det3(s2, s3, s4);
  real c42 = cx_det3(s1, s3, s4);
  real c43 = -cx_det3(s1, s2, s4);
  real c44 = cx_det3(s1, s2, s3);
  real m_det = c41 + c42 + c43 + c44;
  int comp1 = cx_same_sign2(m_det, c41);
  int comp2 = cx_same_sign2(m_det, c42);
  int comp3 = cx_same_sign2(m_det, c43);
  int comp4 = cx_same_sign2(m_det, c44);
  if (comp1 != 0 && comp2 != 0 && comp3 != 0 && comp4 != 0) {
    lambda[0] = c41 / m_det; lambda[1] = c42 / m_det; lambda[2] = c43 / m_det; lambda[3] = c44 / m_det;
    return;
  }
  real dmin = kCxMaxLimit;
  const real z3[3] = {0, 0, 0};
  if (comp1 == 0) {
    real l[3] = {0, 0, 0};
    cx_s2d(l, s2, s3, s4);
    cx_V x = cx_lincomb(l, 3, s2, s3, s4, z3);
    real d = dot3(x.x, x.x);
    lambda[0] = 0; lambda[1] = l[0]; lambda[2] = l[1]; lambda[3] = l[2];
    dmin = d;
  }
  if (comp2 == 0) {
    real l[3] = {0, 0, 0};
    cx_s2d(l, s1, s3, s4);
    cx_V x = cx_lincomb(l, 3, s1, s3, s4, z3);
    real d = dot3(x.x, x.x);
    if (d < dmin) {
      lambda[0] = l[0]; lambda[1] = 0; lambda[2] = l[1]; lambda[3] = l[2];
      dmin = d;
    }
  }
  if (comp3 == 0) {
    real l[3] = {0, 0, 0};
    cx_s2d(l, s1, s2, s4);
    cx_V x = cx_lincomb(l, 3, s1, s2, s4, z3);
    real d = dot3(x.x, x.x);
    if (d < dmin) {
      lambda[0] = l[0]; lambda[1] = l[1]; lambda[2] = 0; lambda[3] = l[2];
      dmin = d;
    }
  }
  if (comp4 == 0) {
    real l[3] = {0, 0, 0};
    cx_s2d(l, s1, s2, s3);
    cx_V x = cx_lincomb(l, 3, s1, s2, s3, z3);
    real d = dot3(x.x, x.x);
    if (d < dmin) {
      lambda[0] = l[0]; lambda[1] = l[1]; lambda[2] = l[2]; lambda[3] = 0;
    }
  }
}

PP_HD void cx_subdistance(real* lambda, int n, const real* s) {
  lambda[0] = 0; lambda[1] = 0; lambda[2] = 0; lambda[3] = 0;
  if (n == 4) {
    cx_s3d(lambda, s, s + 3, s + 6, s + 9);
  } else if (n == 3) {
    real l[3] = {0, 0, 0};
    cx_s2d(l, s, s + 3, s + 6);
    lambda[0] = l[0]; lambda[1] = l[1]; lambda[2] = l[2];
  } else if (n == 2) {
    real l[2] = {0, 0};
    cx_s1d(l, s, s + 3);
    lambda[0] = l[0]; lambda[1] = l[1];
  } else {
    lambda[0] = 1;
  }
}

// ------------------------------------------------------------------ GJK
PP_HD void cx_gjk(CcdStatus& st, CcdObj& o1, CcdObj& o2) {
  bool get_dist = st.dist_cutoff > 0;
  real simplex[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  int n = 0;
  int k = 0;
  int kmax = st.max_iterations;
  real x_k[3];
  real lambda[4] = {0, 0, 0, 0};
  real tol2 = st.tolerance * st.tolerance;
  st.separated = false;
  o1.nsupp = 0;
  o2.nsupp = 0;
  bool discrete = cx_discrete_geom(o1) && cx_discrete_geom(o2);
  real epsilon = discrete ? (real)0 : (real)0.5 * tol2;
  real min_norm = (discrete || get_dist) ? kMinVal : st.tolerance;
  cx_set(x_k, cx_sub3(st.x1, st.x2));
  real x_norm = norm3(x_k);
  if (x_norm < kMinVal) {
    x_k[0] = 1; x_k[1] = 0; x_k[2] = 0;
    x_norm = 1;
  }
  CcdVertex v;
  while (k < kmax) {
    cx_gjk_support(v, o1, o2, x_k, x_norm);
    copy3(simplex + 3 * n, v.vert);
    copy3(o1.suppvert + 3 * n, v.vert1);
    copy3(o2.suppvert + 3 * n, v.vert2);
    o1.suppind[n] = v.index1;
    o2.suppind[n] = v.index2;
    const real* s_k = v.vert;
    real lower = dot3(x_k, s_k);
    if (!get_dist) {
      if (lower > 0) {
        st.separated = true;
        st.gjk_iterations = k;
        st.nx = 0;
        st.dist[0] = kCxMaxLimit;
        return;
      }
    } else if (lower > 0) {
      st.separated = true;
      if (st.dist_cutoff < kCxMaxLimit && lower >= st.dist_cutoff * x_norm) {
        st.gjk_iterations = k;
        st.nx = 0;
        st.dist[0] = kCxMaxLimit;
        return;
      }
    }
    if (k > 0) {
      cx_V diff = cx_sub3(x_k, s_k);
      if (dot3(x_k, diff.x) < epsilon) break;
    }
    cx_subdistance(lambda, n + 1, simplex);
    n = 0;
    for (int i = 0; i < 4; i++) {
      if (lambda[i] == 0) continue;
      if (n != i) {
        copy3(simplex + 3 * n, simplex + 3 * i);
        copy3(o1.suppvert + 3 * n, o1.suppvert + 3 * i);
        copy3(o2.suppvert + 3 * n, o2.suppvert + 3 * i);
        o1.suppind[n] = o1.suppind[i];
        o2.suppind[n] = o2.suppind[i];
      }
      lambda[n] = lambda[i];
      n++;
    }
    if (n < 1) {
      st.gjk_iterations = k;
      st.nx = 0;
      st.dist[0] = kCxMaxLimit;
      st.separated = true;
      return;
    }
    if (n == 4) {
      if (!st.separated) x_norm = 0;
      break;
    }
    real x_next[3] = {0, 0, 0};
    bool fallback = true;
    if (n == 3) {
      fallback = cx_project_origin_plane(x_next, simplex, simplex + 3, simplex + 6);
    } else if (n == 2) {
      fallback = cx_project_origin_line(x_next, simplex, simplex + 3);
    }
    if (fallback) cx_set(x_next, cx_lincomb(lambda, n, simplex, simplex + 3, simplex + 6, simplex + 9));
    real xnn = norm3(x_next);
    real tol = n > 1 ? min_norm : kMinVal;
    if (xnn < tol || (k > 0 && fabs(xnn - x_norm) < kMinVal)) {
      copy3(x_k, x_next);
      x_norm = xnn;
      break;
    }
    copy3(x_k, x_next);
    x_norm = xnn;
    k++;
  }
  if (n > 0) {
    const real* s1 = o1.suppvert;
    const real* s2 = o2.suppvert;
    cx_V a = cx_lincomb(lambda, n, s1, s1 + 3, s1 + 6, s1 + 9);
    cx_V b = cx_lincomb(lambda, n, s2, s2 + 3, s2 + 6, s2 + 9);
    cx_set(st.x1, a);
    cx_set(st.x2, b);
  }
  if (!st.separated && n < 4 && x_norm >= kMinVal) {
    CcdVertex t;
    cx_gjk_support(t, o1, o2, x_k, x_norm);
    if (dot3(x_k, t.vert) > 0) st.separated = true;
  }
  st.nx = 1;
  st.gjk_iterations = k;
  o1.nsupp = n;
  o2.nsupp = n;
  st.dist[0] = x_norm;
}

// ------------------------------------------------------------------ EPA 다면체
PP_HD int cx_insert_vertex(CcdScratch& pt, const CcdObj& o1, const CcdObj& o2, int i) {
  CcdVertex& v = pt.verts[pt.nverts];
  copy3(v.vert1, o1.suppvert + 3 * i);
  copy3(v.vert2, o2.suppvert + 3 * i);
  cx_set(v.vert, cx_sub3(v.vert1, v.vert2));
  v.index1 = o1.suppind[i];
  v.index2 = o2.suppind[i];
  return pt.nverts++;
}

PP_HD void cx_pt_reset(CcdScratch& pt) {
  pt.nfaces = 0;
  pt.nverts = 0;
  pt.nmap = 0;
}

PP_HD real cx_attach_face(CcdScratch& pt, int v1, int v2, int v3, int a1, int a2, int a3) {
  CcdFace& f = pt.faces[pt.nfaces++];
  f.verts[0] = v1; f.verts[1] = v2; f.verts[2] = v3;
  f.adj[0] = a1; f.adj[1] = a2; f.adj[2] = a3;
  f.v[0] = 0; f.v[1] = 0; f.v[2] = 0;
  f.dist2 = 0;
  f.index = -1;
  bool fail = cx_project_origin_plane(f.v, pt.verts[v3].vert, pt.verts[v2].vert, pt.verts[v1].vert);
  if (fail) return 0;
  cx_V outward = cx_sub3(pt.verts[v1].vert, pt.center);
  if (dot3(f.v, outward.x) < 0) cx_set(f.v, cx_scl3(f.v, -1));
  f.dist2 = dot3(f.v, f.v);
  f.index = -1;
  return f.dist2;
}

PP_HD void cx_delete_face(CcdScratch& pt, int fi) {
  int idx = pt.faces[fi].index;
  if (idx >= 0) {
    int last = pt.map[--pt.nmap];
    if (idx < pt.nmap) {
      pt.map[idx] = last;
      pt.faces[last].index = idx;
    }
  }
  pt.faces[fi].index = -2;
}

PP_HD bool cx_add_edge(CcdScratch& pt, int index, int edge) {
  int i = pt.hz_n;
  pt.hz_n++;
  if (i < pt.hz_max) {
    pt.hz_edge[i] = edge;
    pt.hz_idx[i] = index;
    return true;
  }
  return false;
}

PP_HD int cx_get_edge(const CcdScratch& pt, int fi, int vertex) {
  const int* v = pt.faces[fi].verts;
  if (v[0] == vertex) return 0;
  if (v[1] == vertex) return 1;
  return 2;
}

// horizonRec: 재귀를 명시적 스택으로 (방문 순서는 같다)
PP_HD int cx_horizon_rec(CcdScratch& pt, int fi0, int e0) {
  CcdFrame* stk = pt.stack;
  int sp = 0;
  stk[0].fi = (short)fi0; stk[0].e = (signed char)e0; stk[0].k = 0; stk[0].ret = 0;
  bool returning = false;
  int r = 0;
  for (;;) {
    CcdFrame& f = stk[sp];
    const CcdFace& fc = pt.faces[f.fi];
    bool done = false;
    if (!returning) {
      // 들어옴: 보이는 면인가
      real tol = kCxMinEpaTol * sqrt(fc.dist2);
      real vis_tol = tol > kMinVal ? tol : kMinVal;
      if (dot3(fc.v, pt.hz_w) - fc.dist2 > vis_tol) {
        cx_delete_face(pt, f.fi);
        f.ret = 1;
        f.k = 1;
      } else {
        r = 0;
        done = true;
      }
    } else {
      // 자식에서 돌아옴
      int i = (f.e + f.k) % 3;
      int adj = fc.adj[i];
      int ae = cx_get_edge(pt, adj, fc.verts[(i + 1) % 3]);
      if (r < 0 || (r == 0 && !cx_add_edge(pt, adj, ae))) f.ret = -1;
      f.k++;
      returning = false;
    }
    if (!done) {
      bool descend = false;
      while (f.k < 3) {
        int i = (f.e + f.k) % 3;
        int adj = fc.adj[i];
        if (pt.faces[adj].index > -2) {
          int ae = cx_get_edge(pt, adj, fc.verts[(i + 1) % 3]);
          sp++;
          stk[sp].fi = (short)adj; stk[sp].e = (signed char)ae; stk[sp].k = 0; stk[sp].ret = 0;
          descend = true;
          break;
        }
        f.k++;
      }
      if (descend) continue;
      r = f.ret;
    }
    if (sp == 0) return r;
    sp--;
    returning = true;
  }
}

PP_HD int cx_horizon(CcdScratch& pt, int fi) {
  cx_delete_face(pt, fi);
  const int* verts = pt.faces[fi].verts;
  int ret = 0;
  for (int i = 0; i < 3; i++) {
    int adj = pt.faces[fi].adj[i];
    if (pt.faces[adj].index > -2) {
      int ae = cx_get_edge(pt, adj, verts[(i + 1) % 3]);
      int r = cx_horizon_rec(pt, adj, ae);
      if (r < 0 || (r == 0 && !cx_add_edge(pt, adj, ae))) ret = -1;
    }
  }
  return ret;
}

PP_HD void cx_populate_map(CcdScratch& pt) {
  pt.nmap = 0;
  for (int i = 0; i < pt.nfaces; i++) {
    pt.map[pt.nmap++] = i;
    pt.faces[i].index = i;
  }
}

PP_HD int cx_epa_support(CcdScratch& pt, CcdObj& o1, CcdObj& o2, const real* d, real dnorm) {
  real dir[3] = {1, 0, 0};
  real dir_neg[3] = {-1, 0, 0};
  if (dnorm > kMinVal) {
    dir[0] = d[0] / dnorm; dir[1] = d[1] / dnorm; dir[2] = d[2] / dnorm;
    cx_set(dir_neg, cx_scl3(dir, -1));
  }
  cx_support(pt.verts[pt.nverts], o1, o2, dir, dir_neg);
  return pt.nverts++;
}

PP_HD void cx_replace_simplex(CcdScratch& pt, CcdObj& o1, CcdObj& o2, const int* vi, int n) {
  o1.nsupp = n;
  o2.nsupp = n;
  for (int j = 0; j < n; j++) {
    const CcdVertex& v = pt.verts[vi[j]];
    copy3(o1.suppvert + 3 * j, v.vert1);
    copy3(o2.suppvert + 3 * j, v.vert2);
    o1.suppind[j] = v.index1;
    o2.suppind[j] = v.index2;
  }
  cx_pt_reset(pt);
}
PP_HD void cx_replace_simplex2(CcdScratch& pt, CcdObj& o1, CcdObj& o2, int v1, int v2) {
  int vi[2] = {v1, v2};
  cx_replace_simplex(pt, o1, o2, vi, 2);
}
PP_HD void cx_replace_simplex3(CcdScratch& pt, CcdObj& o1, CcdObj& o2, int v1, int v2, int v3) {
  int vi[3] = {v1, v2, v3};
  cx_replace_simplex(pt, o1, o2, vi, 3);
}

PP_HD bool cx_origin_on_edge(const real* v1, const real* v2) {
  real p[3] = {0, 0, 0};
  if (dot3(v1, v2) < 0 && !cx_project_origin_line(p, v1, v2)) return dot3(p, p) < kCxMinEpaTol2;
  return false;
}

PP_HD void cx_replace_best_simplex3(CcdScratch& pt, CcdObj& o1, CcdObj& o2, int v1i, int v2i, int vai, int vbi) {
  cx_V v1 = cx_v(pt.verts[v1i].vert);
  cx_V v2 = cx_v(pt.verts[v2i].vert);
  cx_V va = cx_v(pt.verts[vai].vert);
  cx_V vb = cx_v(pt.verts[vbi].vert);
  cx_V n1 = cx_cross3(cx_sub3(va.x, v1.x).x, cx_sub3(vb.x, v1.x).x);
  real nn1 = dot3(n1.x, n1.x);
  cx_V n2 = cx_cross3(cx_sub3(vb.x, v2.x).x, cx_sub3(va.x, v2.x).x);
  real nn2 = dot3(n2.x, n2.x);
  if (nn1 < kMinVal && nn2 >= kMinVal) {
    cx_replace_simplex3(pt, o1, o2, v2i, vbi, vai);
    return;
  }
  if (nn2 < kMinVal && nn1 >= kMinVal) {
    cx_replace_simplex3(pt, o1, o2, v1i, vai, vbi);
    return;
  }
  const real z3[3] = {0, 0, 0};
  real l1[3] = {0, 0, 0};
  cx_s2d(l1, v1.x, va.x, vb.x);
  cx_V p1 = cx_lincomb(l1, 3, v1.x, va.x, vb.x, z3);
  real d1 = dot3(p1.x, p1.x);
  real l2[3] = {0, 0, 0};
  cx_s2d(l2, v2.x, vb.x, va.x);
  cx_V p2 = cx_lincomb(l2, 3, v2.x, vb.x, va.x, z3);
  real d2 = dot3(p2.x, p2.x);
  if (d2 < d1) {
    cx_replace_simplex3(pt, o1, o2, v2i, vbi, vai);
  } else {
    cx_replace_simplex3(pt, o1, o2, v1i, vai, vbi);
  }
}

PP_HD bool cx_same_side(const real* p0, const real* p1, const real* p2, const real* p3) {
  cx_V n = cx_cross3(cx_sub3(p1, p0).x, cx_sub3(p2, p0).x);
  real dot1 = dot3(n.x, cx_sub3(p3, p0).x);
  real dot2 = dot3(n.x, cx_scl3(p0, -1).x);
  return (dot1 > 0 && dot2 > 0) || (dot1 < 0 && dot2 < 0);
}

PP_HD bool cx_test_tetra(const real* p0, const real* p1, const real* p2, const real* p3) {
  return cx_same_side(p0, p1, p2, p3) && cx_same_side(p1, p2, p3, p0) && cx_same_side(p2, p3, p0, p1) &&
         cx_same_side(p3, p0, p1, p2);
}

// 축 둘레 120 도 회전
PP_HD void cx_rotmat(real* R, const real* axis) {
  real n = norm3(axis);
  real u1 = axis[0] / n, u2 = axis[1] / n, u3 = axis[2] / n;
  const real s = 0.86602540378;
  const real c = -0.5;
  R[0] = c + u1 * u1 * (1 - c);
  R[1] = u1 * u2 * (1 - c) - u3 * s;
  R[2] = u1 * u3 * (1 - c) + u2 * s;
  R[3] = u2 * u1 * (1 - c) + u3 * s;
  R[4] = c + u2 * u2 * (1 - c);
  R[5] = u2 * u3 * (1 - c) - u1 * s;
  R[6] = u1 * u3 * (1 - c) - u2 * s;
  R[7] = u2 * u3 * (1 - c) + u1 * s;
  R[8] = c + u3 * u3 * (1 - c);
}

PP_HD int cx_ray_triangle(real* det, const real* v1, const real* v2, const real* v3, const real* v4,
                          const real* v5, real tol) {
  cx_V d12 = cx_sub3(v2, v1);
  cx_V d13 = cx_sub3(v3, v1);
  cx_V d14 = cx_sub3(v4, v1);
  cx_V d15 = cx_sub3(v5, v1);
  det[0] = cx_det3(d13.x, d14.x, d12.x);
  det[1] = cx_det3(d14.x, d15.x, d12.x);
  det[2] = cx_det3(d15.x, d13.x, d12.x);
  if (det[0] >= tol && det[1] >= tol && det[2] >= tol) return 1;
  if (det[0] <= -tol && det[1] <= -tol && det[2] <= -tol) return -1;
  return 0;
}

// 선분 simplex 에서 다면체 (육면체). CX_GO_P3 이면 polytope3(allow_p2 = false) 로.
PP_HD int cx_polytope2(CcdScratch& pt, CcdObj& o1, CcdObj& o2) {
  int v1i = cx_insert_vertex(pt, o1, o2, 0);
  int v2i = cx_insert_vertex(pt, o1, o2, 1);
  cx_V v1 = cx_v(pt.verts[v1i].vert);
  cx_V v2 = cx_v(pt.verts[v2i].vert);
  cx_V diff = cx_sub3(v2.x, v1.x);
  real value = kCxMaxLimit;
  int index = 0;
  for (int i = 0; i < 3; i++) {
    if (fabs(diff.x[i]) < value) {
      value = fabs(diff.x[i]);
      index = i;
    }
  }
  real e[3] = {0, 0, 0};
  e[index] = 1;
  cx_V d1 = cx_cross3(e, diff.x);
  real R[9];
  cx_rotmat(R, diff.x);
  real d2[3], d3[3];
  mulmatvec3(d2, R, d1.x);
  mulmatvec3(d3, R, d2);
  int v3i = cx_epa_support(pt, o1, o2, d1.x, norm3(d1.x));
  int v4i = cx_epa_support(pt, o1, o2, d2, norm3(d2));
  int v5i = cx_epa_support(pt, o1, o2, d3, norm3(d3));
  real det[3] = {0, 0, 0};
  real diff2 = dot3(diff.x, diff.x);
  real tol = kMinVal * diff2 * sqrt(diff2);
  {
    cx_V v3 = cx_v(pt.verts[v3i].vert), v4 = cx_v(pt.verts[v4i].vert), v5 = cx_v(pt.verts[v5i].vert);
    if (cx_ray_triangle(det, v1.x, v2.x, v3.x, v4.x, v5.x, tol) == 0) {
      int vai = v5i, vbi = v3i, vci = v4i;
      if (det[0] <= det[1] && det[0] <= det[2]) {
        vai = v3i; vbi = v4i; vci = v5i;
      } else if (det[1] <= det[0] && det[1] <= det[2]) {
        vai = v4i; vbi = v5i; vci = v3i;
      }
      cx_V va = cx_v(pt.verts[vai].vert);
      cx_V vb = cx_v(pt.verts[vbi].vert);
      cx_V vc = cx_v(pt.verts[vci].vert);
      cx_V edge = cx_sub3(vb.x, va.x);
      cx_V d1c = cx_sub3(vc.x, v1.x);
      cx_V d4 = cx_cross3(edge.x, diff.x);
      real sign = dot3(d1c.x, diff.x) >= (real)0.5 * diff2 ? (real)1e-3 : (real)-1e-3;
      d4 = cx_addscl3(d4.x, diff.x, sign * norm3(edge.x));
      cx_epa_support(pt, o1, o2, d4.x, norm3(d4.x));
      CcdVertex v6 = pt.verts[--pt.nverts];
      real dd[3] = {0, 0, 0};
      if (cx_ray_triangle(dd, v1.x, v2.x, v6.vert, vb.x, vc.x, tol) != 0) {
        pt.verts[vai] = v6;
      } else if (cx_ray_triangle(dd, v1.x, v2.x, va.x, v6.vert, vc.x, tol) != 0) {
        pt.verts[vbi] = v6;
      } else if (cx_ray_triangle(dd, v1.x, v2.x, va.x, vb.x, v6.vert, tol) != 0) {
        pt.verts[vci] = v6;
      }
    }
  }
  cx_V v3 = cx_v(pt.verts[v3i].vert), v4 = cx_v(pt.verts[v4i].vert), v5 = cx_v(pt.verts[v5i].vert);
  for (int i = 0; i < 3; i++) pt.center[i] = (real)0.2 * (v1.x[i] + v2.x[i] + v3.x[i] + v4.x[i] + v5.x[i]);
  if (cx_attach_face(pt, v1i, v3i, v4i, 1, 3, 2) < kCxMinDist2) {
    cx_replace_best_simplex3(pt, o1, o2, v1i, v2i, v3i, v4i);
    return CX_GO_P3;
  }
  if (cx_attach_face(pt, v1i, v5i, v3i, 2, 4, 0) < kCxMinDist2) {
    cx_replace_best_simplex3(pt, o1, o2, v1i, v2i, v5i, v3i);
    return CX_GO_P3;
  }
  if (cx_attach_face(pt, v1i, v4i, v5i, 0, 5, 1) < kCxMinDist2) {
    cx_replace_best_simplex3(pt, o1, o2, v1i, v2i, v4i, v5i);
    return CX_GO_P3;
  }
  if (cx_attach_face(pt, v2i, v4i, v3i, 5, 0, 4) < kCxMinDist2) {
    cx_replace_best_simplex3(pt, o1, o2, v1i, v2i, v3i, v4i);
    return CX_GO_P3;
  }
  if (cx_attach_face(pt, v2i, v3i, v5i, 3, 1, 5) < kCxMinDist2) {
    cx_replace_best_simplex3(pt, o1, o2, v1i, v2i, v5i, v3i);
    return CX_GO_P3;
  }
  if (cx_attach_face(pt, v2i, v5i, v4i, 4, 2, 3) < kCxMinDist2) {
    cx_replace_best_simplex3(pt, o1, o2, v1i, v2i, v4i, v5i);
    return CX_GO_P3;
  }
  real dd[3] = {0, 0, 0};
  if (cx_ray_triangle(dd, v1.x, v2.x, v3.x, v4.x, v5.x, 0) == 0) {
    for (int i = 0; i < 6; i++) {
      if (pt.faces[i].dist2 < kCxMinEpaTol2) {
        int vai = i % 3 == 0 ? v3i : (i % 3 == 1 ? v5i : v4i);
        int vbi = i % 3 == 0 ? v4i : (i % 3 == 1 ? v3i : v5i);
        cx_replace_best_simplex3(pt, o1, o2, v1i, v2i, vai, vbi);
        return CX_GO_P3;
      }
    }
    return 2;  // mjEPA_P2_NONCONVEX
  }
  cx_populate_map(pt);
  return 0;
}

PP_HD void cx_tri_affine_coord(real* l, const real* v1, const real* v2, const real* v3, const real* p) {
  cx_V d21 = cx_sub3(v2, v1);
  cx_V d31 = cx_sub3(v3, v1);
  real m14 = d21.x[1] * d31.x[2] - d21.x[2] * d31.x[1];
  real m24 = d21.x[0] * d31.x[2] - d21.x[2] * d31.x[0];
  real m34 = d21.x[0] * d31.x[1] - d21.x[1] * d31.x[0];
  real mu1 = fabs(m14), mu2 = fabs(m24), mu3 = fabs(m34);
  int x, y;
  if (mu1 >= mu2 && mu1 >= mu3) {
    x = 1; y = 2;
  } else if (mu2 >= mu3) {
    x = 0; y = 2;
  } else {
    x = 0; y = 1;
  }
  real d1[2] = {v1[x] - p[x], v1[y] - p[y]};
  real d2[2] = {v2[x] - p[x], v2[y] - p[y]};
  real d3[2] = {v3[x] - p[x], v3[y] - p[y]};
  real c31 = d2[0] * d3[1] - d3[0] * d2[1];
  real c32 = d3[0] * d1[1] - d1[0] * d3[1];
  real c33 = d1[0] * d2[1] - d2[0] * d1[1];
  real m_det = c31 + c32 + c33;
  l[0] = c31 / m_det; l[1] = c32 / m_det; l[2] = c33 / m_det;
}

PP_HD bool cx_tri_point_intersect(const real* v1, const real* v2, const real* v3, const real* p) {
  real l[3];
  cx_tri_affine_coord(l, v1, v2, v3, p);
  if (l[0] < 0 || l[1] < 0 || l[2] < 0) return false;
  real pr[3] = {v1[0] * l[0] + v2[0] * l[1] + v3[0] * l[2], v1[1] * l[0] + v2[1] * l[1] + v3[1] * l[2],
                v1[2] * l[0] + v2[2] * l[1] + v3[2] * l[2]};
  return norm3(cx_sub3(pr, p).x) < kMinVal;
}

PP_HD bool cx_recover_hexa(int* idx, const real* det) {
  int i1 = idx[0], i2 = idx[1], i3 = idx[2], i4 = idx[3], i5 = idx[4];
  if (det[0] > 0 && det[1] < -kMinVal && det[2] < -kMinVal) {
    idx[0] = i3; idx[1] = i5; idx[2] = i4; idx[3] = i1; idx[4] = i2;
    return true;
  }
  if (det[1] > 0 && det[2] < -kMinVal && det[0] < -kMinVal) {
    idx[0] = i1; idx[1] = i5; idx[2] = i4; idx[3] = i2; idx[4] = i3;
    return true;
  }
  if (det[2] > 0 && det[0] < -kMinVal && det[1] < -kMinVal) {
    idx[0] = i2; idx[1] = i5; idx[2] = i4; idx[3] = i3; idx[4] = i1;
    return true;
  }
  if (det[0] <= det[1] && det[0] <= det[2]) {
    idx[0] = i1; idx[1] = i2;
  } else if (det[1] <= det[0] && det[1] <= det[2]) {
    idx[0] = i2; idx[1] = i3;
  } else {
    idx[0] = i3; idx[1] = i1;
  }
  return false;
}

// 삼각형 simplex 에서 다면체. CX_GO_P2 이면 polytope2 로.
PP_HD int cx_polytope3(CcdScratch& pt, const CcdStatus& st, CcdObj& o1, CcdObj& o2, bool allow_p2) {
  int v1i = cx_insert_vertex(pt, o1, o2, 0);
  int v2i = cx_insert_vertex(pt, o1, o2, 1);
  int v3i = cx_insert_vertex(pt, o1, o2, 2);
  cx_V v1 = cx_v(pt.verts[v1i].vert), v2 = cx_v(pt.verts[v2i].vert), v3 = cx_v(pt.verts[v3i].vert);
  cx_V n = cx_cross3(cx_sub3(v2.x, v1.x).x, cx_sub3(v3.x, v1.x).x);
  real n_norm = norm3(n.x);
  if (n_norm < kMinVal) return 4;  // mjEPA_P3_BAD_NORMAL
  cx_V n_neg = cx_scl3(n.x, -1);
  int v5i = cx_epa_support(pt, o1, o2, n_neg.x, n_norm);
  int v4i = cx_epa_support(pt, o1, o2, n.x, n_norm);
  cx_V v4 = cx_v(pt.verts[v4i].vert);
  cx_V v5 = cx_v(pt.verts[v5i].vert);
  if (cx_tri_point_intersect(v1.x, v2.x, v3.x, v4.x)) return 5;
  if (cx_tri_point_intersect(v1.x, v2.x, v3.x, v5.x)) return 6;
  cx_V d4 = cx_sub3(v4.x, v1.x);
  cx_V d5 = cx_sub3(v5.x, v1.x);
  if (dot3(n.x, d4.x) < kCxMinEpaTol * n_norm || dot3(n_neg.x, d5.x) < kCxMinEpaTol * n_norm) {
    return 8;  // mjEPA_P3_ORIGIN_ON_FACE
  }
  real det[3] = {0, 0, 0};
  int idx[5] = {v1i, v2i, v3i, v4i, v5i};
  bool is_hexa = true;
  if (cx_ray_triangle(det, v4.x, v5.x, v1.x, v2.x, v3.x, 0) == 0) {
    is_hexa = cx_recover_hexa(idx, det);
    v1 = cx_v(pt.verts[idx[0]].vert);
    v2 = cx_v(pt.verts[idx[1]].vert);
    v3 = cx_v(pt.verts[idx[2]].vert);
    v4 = cx_v(pt.verts[idx[3]].vert);
    v5 = cx_v(pt.verts[idx[4]].vert);
  }
  real d0, d1, d2, d3, d4_ = kCxMaxLimit, d5_ = kCxMaxLimit;
  if (is_hexa) {
    for (int i = 0; i < 3; i++) pt.center[i] = (real)0.2 * (v1.x[i] + v2.x[i] + v3.x[i] + v4.x[i] + v5.x[i]);
    d0 = cx_attach_face(pt, idx[3], idx[0], idx[1], 1, 3, 2);
    d1 = cx_attach_face(pt, idx[3], idx[2], idx[0], 2, 4, 0);
    d2 = cx_attach_face(pt, idx[3], idx[1], idx[2], 0, 5, 1);
    d3 = cx_attach_face(pt, idx[4], idx[1], idx[0], 5, 0, 4);
    d4_ = cx_attach_face(pt, idx[4], idx[0], idx[2], 3, 1, 5);
    d5_ = cx_attach_face(pt, idx[4], idx[2], idx[1], 4, 2, 3);
  } else {
    cx_V c = cx_add3(cx_add3(cx_add3(v1.x, v2.x).x, v4.x).x, v5.x);
    cx_set(pt.center, cx_scl3(c.x, (real)0.25));
    d0 = cx_attach_face(pt, idx[0], idx[1], idx[3], 1, 3, 2);
    d1 = cx_attach_face(pt, idx[0], idx[4], idx[1], 2, 3, 0);
    d2 = cx_attach_face(pt, idx[0], idx[3], idx[4], 0, 3, 1);
    d3 = cx_attach_face(pt, idx[4], idx[3], idx[1], 2, 0, 1);
  }
  if (d0 < kCxMinDist2 || d1 < kCxMinDist2 || d2 < kCxMinDist2 || d3 < kCxMinDist2 || d4_ < kCxMinDist2 ||
      d5_ < kCxMinDist2) {
    if (allow_p2) {
      cx_V a = cx_v(pt.verts[v1i].vert), b = cx_v(pt.verts[v2i].vert), c = cx_v(pt.verts[v3i].vert);
      if (cx_origin_on_edge(a.x, b.x)) {
        cx_replace_simplex2(pt, o1, o2, v1i, v2i);
        return CX_GO_P2;
      }
      if (cx_origin_on_edge(b.x, c.x)) {
        cx_replace_simplex2(pt, o1, o2, v2i, v3i);
        return CX_GO_P2;
      }
      if (cx_origin_on_edge(c.x, a.x)) {
        cx_replace_simplex2(pt, o1, o2, v3i, v1i);
        return CX_GO_P2;
      }
    }
    return 8;
  }
  real tol2 = st.tolerance * st.tolerance;
  if (is_hexa) {
    if ((!cx_same_side(v4.x, v1.x, v2.x, v3.x) && d0 >= tol2) ||
        (!cx_same_side(v4.x, v3.x, v1.x, v2.x) && d1 >= tol2) ||
        (!cx_same_side(v4.x, v2.x, v3.x, v1.x) && d2 >= tol2) ||
        (!cx_same_side(v5.x, v2.x, v1.x, v3.x) && d3 >= tol2) ||
        (!cx_same_side(v5.x, v1.x, v3.x, v2.x) && d4_ >= tol2) ||
        (!cx_same_side(v5.x, v3.x, v2.x, v1.x) && d5_ >= tol2)) {
      return 7;
    }
  } else if ((!cx_same_side(v1.x, v2.x, v4.x, v5.x) && d0 >= tol2) ||
             (!cx_same_side(v1.x, v5.x, v2.x, v4.x) && d1 >= tol2) ||
             (!cx_same_side(v1.x, v4.x, v5.x, v2.x) && d2 >= tol2) ||
             (!cx_same_side(v5.x, v4.x, v2.x, v1.x) && d3 >= tol2)) {
    return 7;
  }
  cx_populate_map(pt);
  return 0;
}

// 사면체 simplex 에서 다면체. CX_GO_P3_ALLOW 이면 polytope3(allow_p2 = true) 로.
PP_HD int cx_polytope4(CcdScratch& pt, CcdObj& o1, CcdObj& o2) {
  int v1 = cx_insert_vertex(pt, o1, o2, 0);
  int v2 = cx_insert_vertex(pt, o1, o2, 1);
  int v3 = cx_insert_vertex(pt, o1, o2, 2);
  int v4 = cx_insert_vertex(pt, o1, o2, 3);
  cx_V c = cx_add3(cx_add3(cx_add3(pt.verts[v1].vert, pt.verts[v2].vert).x, pt.verts[v3].vert).x,
                   pt.verts[v4].vert);
  cx_set(pt.center, cx_scl3(c.x, (real)0.25));
  real dist0 = cx_attach_face(pt, v1, v2, v3, 1, 3, 2);
  if (dist0 < kCxMinDist2) {
    cx_replace_simplex3(pt, o1, o2, v1, v2, v3);
    return CX_GO_P3_ALLOW;
  }
  real dist1 = cx_attach_face(pt, v1, v4, v2, 2, 3, 0);
  if (dist1 < kCxMinDist2) {
    cx_replace_simplex3(pt, o1, o2, v1, v4, v2);
    return CX_GO_P3_ALLOW;
  }
  real dist2 = cx_attach_face(pt, v1, v3, v4, 0, 3, 1);
  if (dist2 < kCxMinDist2) {
    cx_replace_simplex3(pt, o1, o2, v1, v3, v4);
    return CX_GO_P3_ALLOW;
  }
  real dist3 = cx_attach_face(pt, v4, v3, v2, 2, 0, 1);
  if (dist3 < kCxMinDist2) {
    cx_replace_simplex3(pt, o1, o2, v4, v3, v2);
    return CX_GO_P3_ALLOW;
  }
  if (!cx_test_tetra(pt.verts[v1].vert, pt.verts[v2].vert, pt.verts[v3].vert, pt.verts[v4].vert)) {
    real dmin = dist0;
    int t1 = v1, t2 = v2, t3 = v3;
    if (dist1 < dmin) {
      dmin = dist1;
      t1 = v1; t2 = v4; t3 = v2;
    }
    if (dist2 < dmin) {
      dmin = dist2;
      t1 = v1; t2 = v3; t3 = v4;
    }
    if (dist3 < dmin) {
      dmin = dist3;
      t1 = v4; t2 = v3; t3 = v2;
    }
    if (dmin < kCxMinEpaTol2) {
      cx_replace_simplex3(pt, o1, o2, t1, t2, t3);
      return CX_GO_P3_ALLOW;
    }
    return 9;
  }
  cx_populate_map(pt);
  return 0;
}

PP_HD real cx_epa_witness(const CcdScratch& pt, int fi, real* x1, real* x2) {
  const CcdFace& f = pt.faces[fi];
  const CcdVertex& a = pt.verts[f.verts[0]];
  const CcdVertex& b = pt.verts[f.verts[1]];
  const CcdVertex& c = pt.verts[f.verts[2]];
  real l[3];
  cx_tri_affine_coord(l, a.vert, b.vert, c.vert, f.v);
  const real z3[3] = {0, 0, 0};
  cx_V p1 = cx_lincomb(l, 3, a.vert1, b.vert1, c.vert1, z3);
  cx_V p2 = cx_lincomb(l, 3, a.vert2, b.vert2, c.vert2, z3);
  cx_set(x1, p1);
  cx_set(x2, p2);
  return -sqrt(f.dist2);
}

// EPA. 돌려주는 값: 가장 가까운 면 번호 (없으면 -1)
PP_HD int cx_epa(CcdStatus& st, CcdScratch& pt, CcdObj& o1, CcdObj& o2) {
  real upper = kCxMaxLimit;
  real upper2 = kCxMaxLimit;
  int face = -1;
  bool discrete = cx_discrete_geom(o1) && cx_discrete_geom(o2);
  real tolerance = discrete ? kCxMinEpaTol : st.tolerance;
  int kmax = st.max_iterations < 1000 ? st.max_iterations : 1000;
  int k = 0;
  while (k < kmax) {
    int pface = face;
    real lower2 = kCxMaxLimit;
    for (int q = 0; q < pt.nmap; q++) {
      int fi = pt.map[q];
      if (pt.faces[fi].dist2 < lower2) {
        face = fi;
        lower2 = pt.faces[fi].dist2;
      }
    }
    if (lower2 > upper2 || face < 0) {
      face = pface;
      break;
    }
    int fi = face;
    if (lower2 <= 0) break;
    real lower = sqrt(lower2);
    cx_V fv = cx_v(pt.faces[fi].v);
    int wi = cx_epa_support(pt, o1, o2, fv.x, lower);
    CcdVertex w = pt.verts[wi];
    real upper_k = dot3(fv.x, w.vert) / lower;
    if (upper_k < upper) {
      upper = upper_k;
      upper2 = upper * upper;
    }
    if (upper_k - lower < tolerance) {
      if (k == 0 && upper < lower - tolerance) {
        face = -1;
        st.epa_status = EPA_NOCONTACT;
      }
      break;
    }
    if (discrete) {
      int nverts = pt.nverts - 1;
      bool rep = false;
      for (int i = 0; i < nverts; i++) {
        if (w.index1 == pt.verts[i].index1 && w.index2 == pt.verts[i].index2) {
          rep = true;
          break;
        }
      }
      if (rep) break;
    }
    copy3(pt.hz_w, w.vert);
    if (cx_horizon(pt, fi) < 0) {
      face = -1;
      break;
    }
    if (pt.hz_n < 3) {
      face = -1;
      break;
    }
    int nfaces = pt.nfaces;
    int nedges = pt.hz_n;
    if (nedges > pt.maxfaces - nfaces) break;
    {
      int hi = pt.hz_idx[0];
      int he = pt.hz_edge[0];
      int v1 = pt.faces[hi].verts[he], v2 = pt.faces[hi].verts[(he + 1) % 3];
      pt.faces[hi].adj[he] = nfaces;
      real dist2 = cx_attach_face(pt, wi, v2, v1, nfaces + nedges - 1, hi, nfaces + 1);
      if (dist2 == 0) break;
      if (dist2 >= lower2 && dist2 <= upper2) {
        int l = pt.nfaces - 1;
        pt.faces[l].index = pt.nmap;
        pt.map[pt.nmap++] = l;
      }
    }
    for (int i = 1; i < nedges; i++) {
      int cur = nfaces + i;
      int next = nfaces + (i + 1) % nedges;
      int hi = pt.hz_idx[i];
      int he = pt.hz_edge[i];
      int v1 = pt.faces[hi].verts[he], v2 = pt.faces[hi].verts[(he + 1) % 3];
      pt.faces[hi].adj[he] = cur;
      real dist2 = cx_attach_face(pt, wi, v2, v1, cur - 1, hi, next);
      if (dist2 == 0) {
        pt.nmap = 0;
        break;
      }
      if (dist2 >= lower2 && dist2 <= upper2) {
        int l = pt.nfaces - 1;
        pt.faces[l].index = pt.nmap;
        pt.map[pt.nmap++] = l;
      }
    }
    pt.hz_n = 0;
    if (pt.nmap == 0) break;
    k++;
  }
  st.epa_iterations = k;
  if (face >= 0) {
    real a[3], b[3];
    st.dist[0] = cx_epa_witness(pt, face, a, b);
    copy3(st.x1, a);
    copy3(st.x2, b);
    st.nx = 1;
    const int* fv = pt.faces[face].verts;
    o1.nsupp = 3;
    o2.nsupp = 3;
    for (int i = 0; i < 3; i++) {
      const CcdVertex& v = pt.verts[fv[i]];
      copy3(o1.suppvert + 3 * i, v.vert1);
      copy3(o2.suppvert + 3 * i, v.vert2);
      o1.suppind[i] = v.index1;
      o2.suppind[i] = v.index2;
    }
  } else {
    st.nx = 0;
    st.dist[0] = 0;
  }
  return face;
}

// ------------------------------------------------------------------ 다점 (MultiCCD)
PP_HD real cx_area4(const real* h, int a, int b, int c, int d) {
  cx_V ca = cx_sub3(h + 3 * a, h + 3 * c);
  cx_V db = cx_sub3(h + 3 * b, h + 3 * d);
  return (real)0.5 * norm3(cx_cross3(ca.x, db.x).x);
}

// 넓이가 가장 큰 사각형 (꼭짓점 4 개)
PP_HD void cx_hull4(int* res, const real* h, int n) {
  int a = 0, b = 1, c = 2, d = 3;
  res[0] = 0; res[1] = 1; res[2] = 2; res[3] = 3;
  real m = cx_area4(h, a, b, c, d);
  while (a < n) {
    for (;;) {
      int dn = (d + 1) % n;
      real mn = cx_area4(h, a, b, c, dn);
      if (mn <= m) break;
      d = dn;
      m = mn;
      res[0] = a; res[1] = b; res[2] = c; res[3] = d;
      for (;;) {
        int cn = (c + 1) % n;
        real mn2 = cx_area4(h, a, b, cn, d);
        if (mn2 <= m) break;
        c = cn;
        m = mn2;
        res[0] = a; res[1] = b; res[2] = c; res[3] = d;
      }
      for (;;) {
        int bn = (b + 1) % n;
        real mn2 = cx_area4(h, a, bn, c, d);
        if (mn2 <= m) break;
        b = bn;
        m = mn2;
        res[0] = a; res[1] = b; res[2] = c; res[3] = d;
      }
    }
    if (b == a) {
      b = (b + 1) % n;
      if (c == b) {
        c = (c + 1) % n;
        if (d == c) d = (d + 1) % n;
      }
    }
    a++;
  }
}

PP_HD real cx_plane_normal(real* res, const real* v1, const real* v2, const real* n) {
  cx_V v3 = cx_add3(v1, n);
  cx_V d1 = cx_sub3(v2, v1);
  cx_V d2 = cx_sub3(v3.x, v1);
  cx_V r = cx_cross3(d1.x, d2.x);
  normalize3(r.x);
  cx_set(res, r);
  return dot3(r.x, v1);
}

PP_HD bool cx_halfspace(const real* a, const real* n, const real* p) {
  real diff[3] = {p[0] - a[0], p[1] - a[1], p[2] - a[2]};
  return dot3(diff, n) > -kMinVal;
}

PP_HD real cx_witness_on_face(real* w1, real* w2, const real* v, const real* p, const real* n, const real* dir) {
  real d[3] = {v[0] - p[0], v[1] - p[1], v[2] - p[2]};
  cx_V a = cx_addscl3(v, n, -dot3(d, n));
  cx_set(w1, a);
  cx_V d2 = cx_sub3(a.x, v);
  real dist = dot3(d2.x, dir);
  cx_V b = cx_addscl3(a.x, dir, -dist);
  cx_set(w2, b);
  return dist;
}

// face2 를 face1 의 옆면들로 자른다. 돌려주는 값: 쓴 접촉 수
PP_HD int cx_polygon_clip(CcdScratch& s, real* x1, real* x2, real* dist, int nconmax, const real* face1,
                          int nface1, const real* face2, int nface2, const real* n, const real* dir,
                          real margin) {
  if (nface1 != 0 && nface1 < 3) return 0;
  real* pn = s.pn;
  if (nface1 > 0) {
    for (int i = 0; i < nface1 - 1; i++) cx_plane_normal(pn + 3 * i, face1 + 3 * i, face1 + 3 * i + 3, n);
    cx_plane_normal(pn + 3 * (nface1 - 1), face1 + 3 * (nface1 - 1), face1, n);
  }
  real* polygon = s.polygon;
  real* clipped = s.clipped;
  int np = nface2;
  for (int i = 0; i < 3 * nface2; i++) polygon[i] = face2[i];
  int nc = 0;
  for (int e = 0; e < 3 * nface1; e += 3) {
    for (int i = 0; i < np; i++) {
      cx_V p = cx_v(polygon + 3 * i);
      cx_V q = i < np - 1 ? cx_v(polygon + 3 * (i + 1)) : cx_v(polygon);
      cx_V pq = cx_sub3(q.x, p.x);
      bool in1 = cx_halfspace(face1 + e, pn + e, p.x);
      bool in2 = cx_halfspace(face1 + e, pn + e, q.x);
      if (!in1 && !in2) continue;
      if (in1 && in2) {
        // 용량(kCcdMaxClip)을 넘는 꼭짓점은 버린다 (MuJoCo 는 2 * npolygonmax 칸)
        if (nc < kCcdMaxClip) cx_set(clipped + 3 * nc++, q);
        continue;
      }
      real dp[3] = {p.x[0] - face1[e], p.x[1] - face1[e + 1], p.x[2] - face1[e + 2]};
      real dq[3] = {q.x[0] - face1[e], q.x[1] - face1[e + 1], q.x[2] - face1[e + 2]};
      real distp = dot3(dp, pn + e);
      real distq = dot3(dq, pn + e);
      real denom = distp - distq;
      if (denom != 0) {
        real t = distp / denom;
        if (t >= 0 && t <= 1) {
          if (nc < kCcdMaxClip) cx_set(clipped + 3 * nc++, cx_addscl3(p.x, pq.x, t));
        }
      }
      if (in2) {
        if (nc < kCcdMaxClip) cx_set(clipped + 3 * nc++, q);
      }
    }
    real* tmp = polygon;
    polygon = clipped;
    clipped = tmp;
    np = nc;
    nc = 0;
  }
  // margin 안쪽 점만 남긴다
  {
    int w = 0;
    for (int i = 0; i < np; i++) {
      cx_V p = cx_v(polygon + 3 * i);
      cx_V diff = cx_sub3(p.x, face1);
      if (dot3(diff.x, n) <= margin) cx_set(polygon + 3 * w++, p);
    }
    np = w;
  }
  if (np < 1) return 0;
  if (nconmax < 5 && np > 4) {
    int idx[4] = {0, 0, 0, 0};
    cx_hull4(idx, polygon, np);
    for (int i = 0; i < 4; i++) {
      dist[i] = cx_witness_on_face(x1 + 3 * i, x2 + 3 * i, polygon + 3 * idx[i], face1, n, dir);
    }
    return 4;
  }
  if (nface2 == 2 && np > 2) {
    int b1 = 0, b2 = 1;
    real dd = 0;
    for (int i = 0; i < np; i++) {
      for (int j = i + 1; j < np; j++) {
        cx_V df = cx_sub3(polygon + 3 * j, polygon + 3 * i);
        real d2 = dot3(df.x, df.x);
        if (d2 > dd) {
          dd = d2;
          b1 = i;
          b2 = j;
        }
      }
    }
    dist[0] = cx_witness_on_face(x1, x2, polygon + 3 * b1, face1, n, dir);
    dist[1] = cx_witness_on_face(x1 + 3, x2 + 3, polygon + 3 * b2, face1, n, dir);
    return 2;
  }
  if (np > nconmax) np = nconmax;
  for (int i = 0; i < np; i++) {
    dist[i] = cx_witness_on_face(x1 + 3 * i, x2 + 3 * i, polygon + 3 * i, face1, n, dir);
  }
  return np;
}

// 지역 좌표 → 전역 (pos 가 null 이면 회전만)
PP_HD void cx_globalcoord(real* res, const real* mat, const real* pos, real l1, real l2, real l3) {
  real r0 = mat[0] * l1 + mat[1] * l2 + mat[2] * l3;
  real r1 = mat[3] * l1 + mat[4] * l2 + mat[5] * l3;
  real r2 = mat[6] * l1 + mat[7] * l2 + mat[8] * l3;
  if (pos) {
    r0 += pos[0];
    r1 += pos[1];
    r2 += pos[2];
  }
  res[0] = r0; res[1] = r1; res[2] = r2;
}

// 두 정수 목록의 공통 원소 (최대 2 개)
PP_HD int cx_intersect(int* res, const int* a1, int n1, const int* a2, int n2) {
  int c = 0;
  for (int i = 0; i < n1; i++) {
    for (int j = 0; j < n2; j++) {
      if (a1[i] == a2[j]) {
        res[c] = a1[i];
        c++;
        if (c == 2) return 2;
      }
    }
  }
  return c;
}

PP_HD void cx_mesh_push_normal(real* res, int* resind, int k, const CcdObj& o, int idx) {
  const real* nn = o.mesh.polynormal + 3 * idx;
  cx_globalcoord(res + 3 * k, o.mat, nullptr, nn[0], nn[1], nn[2]);
  resind[k] = idx;
}

// 메시: simplex 꼭짓점들이 함께 속한 면의 법선
PP_HD int cx_mesh_normals(real* res, int* resind, int dim, const CcdObj& o, const int* vi) {
  const CcdMesh& me = o.mesh;
  if (dim == 3) {
    int edge[2] = {0, 0};
    int n = cx_intersect(edge, me.polymap + me.polymapadr[vi[0]], me.polymapnum[vi[0]],
                         me.polymap + me.polymapadr[vi[1]], me.polymapnum[vi[1]]);
    if (n == 0) return 0;
    int face[2] = {0, 0};
    n = cx_intersect(face, edge, n, me.polymap + me.polymapadr[vi[2]], me.polymapnum[vi[2]]);
    if (n == 0) return 0;
    cx_mesh_push_normal(res, resind, 0, o, face[0]);
    return 1;
  }
  if (dim == 2) {
    int edge[2] = {0, 0};
    int n = cx_intersect(edge, me.polymap + me.polymapadr[vi[0]], me.polymapnum[vi[0]],
                         me.polymap + me.polymapadr[vi[1]], me.polymapnum[vi[1]]);
    for (int k = 0; k < n; k++) cx_mesh_push_normal(res, resind, k, o, edge[k]);
    return n;
  }
  if (dim == 1) {
    const int* l = me.polymap + me.polymapadr[vi[0]];
    int n = me.polymapnum[vi[0]];
    if (n > kCcdMaxDeg) n = kCcdMaxDeg;  // 용량을 넘는 면은 버린다 (nmeshdegmax <= kCcdMaxDeg 이면 그대로)
    for (int k = 0; k < n; k++) cx_mesh_push_normal(res, resind, k, o, l[k]);
    return n;
  }
  return 0;
}

PP_HD void cx_mesh_vert_global(real* res, const CcdObj& o, int k) {
  const float* vt = o.mesh.vert;
  cx_globalcoord(res, o.mat, o.pos, (real)vt[3 * k], (real)vt[3 * k + 1], (real)vt[3 * k + 2]);
}

// 메시: simplex 꼭짓점에서 나가는 모서리 방향
PP_HD int cx_mesh_edge_normals(real* res, real* endverts, int dim, const CcdObj& o, real* v, const int* vi) {
  const CcdMesh& me = o.mesh;
  real v1[3];
  cx_mesh_vert_global(v1, o, vi[0]);
  copy3(v, v1);
  if (dim == 2) {
    real v2[3];
    cx_mesh_vert_global(v2, o, vi[1]);
    copy3(v + 3, v2);
    copy3(endverts, v2);
    cx_V r = cx_sub3(v2, v1);
    normalize3(r.x);
    cx_set(res, r);
    return 1;
  }
  if (dim == 1) {
    int a = me.polymapadr[vi[0]];
    int n = me.polymapnum[vi[0]];
    if (n > kCcdMaxDeg) n = kCcdMaxDeg;  // 용량을 넘는 모서리는 버린다
    for (int i = 0; i < n; i++) {
      int idx = me.polymap[a + i];
      int adr = me.polyvertadr[idx];
      int nv = me.polyvertnum[idx];
      bool found = false;
      for (int j = 0; j < nv; j++) {
        if (me.polyvert[adr + j] == vi[0]) {
          int k = j == 0 ? nv - 1 : j - 1;
          real ev[3];
          cx_mesh_vert_global(ev, o, me.polyvert[adr + k]);
          copy3(endverts + 3 * i, ev);
          cx_V r = cx_sub3(ev, v1);
          normalize3(r.x);
          cx_set(res + 3 * i, r);
          found = true;
          break;
        }
      }
      if (!found) {
        endverts[3 * i] = 0; endverts[3 * i + 1] = 0; endverts[3 * i + 2] = 0;
        res[3 * i] = 0; res[3 * i + 1] = 0; res[3 * i + 2] = 0;
      }
    }
    return n;
  }
  return 0;
}

// 상자: dir 에 맞는 면 법선 하나 (없으면 0)
PP_HD int cx_box_normals2(real* res, int* resind, const real* mat, const real* n) {
  real l[3] = {mat[0] * n[0] + mat[3] * n[1] + mat[6] * n[2], mat[1] * n[0] + mat[4] * n[1] + mat[7] * n[2],
               mat[2] * n[0] + mat[5] * n[1] + mat[8] * n[2]};
  cx_set(l, cx_scl3(l, 1 / sqrt(dot3(l, l))));
  for (int i = 0; i < 6; i++) {
    real nn[3] = {0, 0, 0};
    nn[i / 2] = (i & 1) ? (real)-1 : (real)1;
    if (dot3(l, nn) > kCxFaceTol) {
      cx_globalcoord(res, mat, nullptr, nn[0], nn[1], nn[2]);
      resind[0] = i;
      return 1;
    }
  }
  return 0;
}

PP_HD int cx_box_normals(real* res, int* resind, int dim, const CcdObj& o, const int* vi, const real* dir) {
  int v1 = vi[0], v2 = vi[1], v3 = vi[2];
  const real* mat = o.mat;
  if (dim == 3) {
    int x = (((v1 & 1) && (v2 & 1) && (v3 & 1)) ? 1 : 0) - ((!(v1 & 1) && !(v2 & 1) && !(v3 & 1)) ? 1 : 0);
    int y = (((v1 & 2) && (v2 & 2) && (v3 & 2)) ? 1 : 0) - ((!(v1 & 2) && !(v2 & 2) && !(v3 & 2)) ? 1 : 0);
    int z = (((v1 & 4) && (v2 & 4) && (v3 & 4)) ? 1 : 0) - ((!(v1 & 4) && !(v2 & 4) && !(v3 & 4)) ? 1 : 0);
    cx_globalcoord(res, mat, nullptr, (real)x, (real)y, (real)z);
    int sgn = x + y + z;
    int c = 0;
    int ri[3] = {0, 0, 0};
    if (x != 0) ri[c++] = 0;
    if (y != 0) ri[c++] = 2;
    if (z != 0) ri[c++] = 4;
    if (sgn == -1) ri[0] += 1;
    resind[0] = ri[0];
    if (c == 1) return 1;
    return cx_box_normals2(res, resind, mat, dir);
  }
  if (dim == 2) {
    int x = (((v1 & 1) && (v2 & 1)) ? 1 : 0) - ((!(v1 & 1) && !(v2 & 1)) ? 1 : 0);
    int y = (((v1 & 2) && (v2 & 2)) ? 1 : 0) - ((!(v1 & 2) && !(v2 & 2)) ? 1 : 0);
    int z = (((v1 & 4) && (v2 & 4)) ? 1 : 0) - ((!(v1 & 4) && !(v2 & 4)) ? 1 : 0);
    int c = 0;
    if (x != 0) {
      cx_globalcoord(res + 3 * c, mat, nullptr, (real)x, 0, 0);
      resind[c] = x > 0 ? 0 : 1;
      c++;
    }
    if (y != 0) {
      cx_globalcoord(res + 3 * c, mat, nullptr, 0, (real)y, 0);
      resind[c] = y > 0 ? 2 : 3;
      c++;
    }
    if (z != 0) {
      cx_globalcoord(res + 3 * c, mat, nullptr, 0, 0, (real)z);
      resind[c] = z > 0 ? 4 : 5;
      c++;
    }
    if (c > 0) return c;
    return cx_box_normals2(res, resind, mat, dir);
  }
  if (dim == 1) {
    real x = (v1 & 1) ? (real)1 : (real)-1;
    real y = (v1 & 2) ? (real)1 : (real)-1;
    real z = (v1 & 4) ? (real)1 : (real)-1;
    cx_globalcoord(res, mat, nullptr, x, 0, 0);
    cx_globalcoord(res + 3, mat, nullptr, 0, y, 0);
    cx_globalcoord(res + 6, mat, nullptr, 0, 0, z);
    resind[0] = x > 0 ? 0 : 1;
    resind[1] = y > 0 ? 2 : 3;
    resind[2] = z > 0 ? 4 : 5;
    return 3;
  }
  return 0;
}

PP_HD int cx_box_edge_normals(real* res, real* endverts, int dim, const CcdObj& o, real* v, const int* vi) {
  const real* mat = o.mat;
  const real* pos = o.pos;
  const real* s = o.size;
  real x = (vi[0] & 1) ? s[0] : -s[0];
  real y = (vi[0] & 2) ? s[1] : -s[1];
  real z = (vi[0] & 4) ? s[2] : -s[2];
  real v1[3];
  cx_globalcoord(v1, mat, pos, x, y, z);
  copy3(v, v1);
  if (dim == 2) {
    real x2 = (vi[1] & 1) ? s[0] : -s[0];
    real y2 = (vi[1] & 2) ? s[1] : -s[1];
    real z2 = (vi[1] & 4) ? s[2] : -s[2];
    real v2[3];
    cx_globalcoord(v2, mat, pos, x2, y2, z2);
    copy3(v + 3, v2);
    copy3(endverts, v2);
    cx_V r = cx_sub3(v2, v1);
    normalize3(r.x);
    cx_set(res, r);
    return 1;
  }
  if (dim == 1) {
    for (int k = 0; k < 3; k++) {
      real e[3];
      cx_globalcoord(e, mat, pos, k == 0 ? -x : x, k == 1 ? -y : y, k == 2 ? -z : z);
      copy3(endverts + 3 * k, e);
      cx_V r = cx_sub3(e, v1);
      normalize3(r.x);
      cx_set(res + 3 * k, r);
    }
    return 3;
  }
  return 0;
}

// 원기둥 옆면의 선분 (법선 반대쪽)
PP_HD int cx_cylinder_edge(real* res, const CcdObj& o, const real* normal) {
  real radius = o.size[0];
  real halflen = o.size[1];
  real axis[3] = {o.mat[2], o.mat[5], o.mat[8]};
  cx_V proj = cx_addscl3(normal, axis, -dot3(normal, axis));
  real n = norm3(proj.x);
  if (n < kMinVal) return 0;
  real scl = -radius / n;
  cx_V center = cx_addscl3(o.pos, proj.x, scl);
  cx_set(res, cx_addscl3(center.x, axis, -halflen));
  cx_set(res + 3, cx_addscl3(center.x, axis, halflen));
  return 2;
}

PP_HD int cx_capsule_edge_normals(real* res, real* endverts, const CcdObj& o, real* v, const real* w) {
  real r[3] = {o.mat[2], o.mat[5], o.mat[8]};
  cx_V tmp = cx_sub3(w, o.pos);
  real pr = dot3(tmp.x, r);
  real length = o.size[1];
  cx_V a = cx_addscl3(w, r, -pr - length);
  cx_V b = cx_addscl3(w, r, -pr + length);
  cx_set(v, a);
  cx_set(endverts, b);
  copy3(res, r);
  return 1;
}

// 원기둥 뚜껑을 16 각형으로
PP_HD int cx_cylinder_face(real* res, const CcdObj& o, int idx) {
  const real c16[16] = {1.000000000000000,  0.923879532511287,  0.707106781186548,  0.382683432365090,
                        0.000000000000000,  -0.382683432365090, -0.707106781186547, -0.923879532511287,
                        -1.000000000000000, -0.923879532511287, -0.707106781186548, -0.382683432365090,
                        0.000000000000000,  0.382683432365090,  0.707106781186547,  0.923879532511287};
  const real s16[16] = {0.000000000000000,  0.382683432365090,  0.707106781186547,  0.923879532511287,
                        1.000000000000000,  0.923879532511287,  0.707106781186548,  0.382683432365090,
                        0.000000000000000,  -0.382683432365090, -0.707106781186547, -0.923879532511287,
                        -1.000000000000000, -0.923879532511287, -0.707106781186548, -0.382683432365090};
  real sgn = idx != 0 ? (real)-1 : (real)1;
  for (int i = 0; i < 16; i++) {
    real x = c16[i] * o.size[0];
    real y = -s16[i] * o.size[0] * sgn;
    cx_globalcoord(res + 3 * i, o.mat, o.pos, x, y, sgn * o.size[1]);
  }
  return 16;
}

PP_HD int cx_box_face(real* res, const CcdObj& o, int idx) {
  const real* s = o.size;
  // 면마다 꼭짓점 4 개의 부호 (x, y, z)
  const signed char sg[6][4][3] = {
      {{1, 1, 1}, {1, 1, -1}, {1, -1, -1}, {1, -1, 1}},     {{-1, 1, -1}, {-1, 1, 1}, {-1, -1, 1}, {-1, -1, -1}},
      {{-1, 1, -1}, {1, 1, -1}, {1, 1, 1}, {-1, 1, 1}},     {{-1, -1, 1}, {1, -1, 1}, {1, -1, -1}, {-1, -1, -1}},
      {{-1, 1, 1}, {1, 1, 1}, {1, -1, 1}, {-1, -1, 1}},     {{1, 1, -1}, {-1, 1, -1}, {-1, -1, -1}, {1, -1, -1}}};
  if (idx < 0 || idx > 5) return 0;
  for (int k = 0; k < 4; k++) {
    real x = sg[idx][k][0] > 0 ? s[0] : -s[0];
    real y = sg[idx][k][1] > 0 ? s[1] : -s[1];
    real z = sg[idx][k][2] > 0 ? s[2] : -s[2];
    cx_globalcoord(res + 3 * k, o.mat, o.pos, x, y, z);
  }
  return 4;
}

PP_HD int cx_mesh_face(real* res, const CcdObj& o, int idx) {
  const CcdMesh& me = o.mesh;
  int adr = me.polyvertadr[idx];
  int nv = me.polyvertnum[idx];
  int w = 0;
  for (int i = nv - 1; i >= 0; i--) {
    if (w >= kCcdMaxPoly) break;  // 용량을 넘는 꼭짓점은 버린다 (npolygonmax <= kCcdMaxPoly 이면 그대로)
    cx_mesh_vert_global(res + 3 * w, o, me.polyvert[adr + i]);
    w++;
  }
  return w;
}

PP_HD bool cx_aligned_faces(int* res, const real* v, int nv, const real* w, int nw, const real* dir,
                            real face_tol) {
  bool found = false;
  real best = -face_tol;
  real dir_tol = kCxEdgeTol * norm3(dir);
  for (int i = 0; i < nv; i++) {
    if (dot3(v + 3 * i, dir) >= -dir_tol) continue;
    for (int j = 0; j < nw; j++) {
      if (dot3(w + 3 * j, dir) <= dir_tol) continue;
      real t = dot3(v + 3 * i, w + 3 * j);
      if (t < best) {
        best = t;
        res[0] = i; res[1] = j;
        found = true;
      }
    }
  }
  return found;
}

PP_HD bool cx_aligned_face_edge(int* res, const real* edge, int nedge, const real* face, int nface,
                                const real* dir) {
  for (int i = 0; i < nface; i++) {
    if (dot3(face + 3 * i, dir) <= kMinVal) continue;
    for (int j = 0; j < nedge; j++) {
      if (fabs(dot3(edge + 3 * j, face + 3 * i)) < kCxEdgeTol) {
        res[0] = j; res[1] = i;
        return true;
      }
    }
  }
  return false;
}

PP_HD int cx_simplex_dim(int* vi, real* v) {
  if (vi[0] != vi[1]) return (vi[2] == vi[0] || vi[2] == vi[1]) ? 2 : 3;
  if (vi[0] != vi[2]) {
    vi[1] = vi[2];
    copy3(v + 3, v + 6);
    return 2;
  }
  return 1;
}

// margin 만큼 접촉점을 민다. normal 이 null 이면 x2 - x1 방향.
PP_HD void cx_inflate(int nx, real* x1, real* x2, real* dist, real m1, real m2, const real* normal) {
  if (m1 == 0 && m2 == 0) return;
  real n[3];
  if (normal) {
    copy3(n, normal);
  } else {
    cx_set(n, cx_sub3(x2, x1));
    normalize3(n);
  }
  for (int i = 0; i < nx; i++) {
    if (m1 != 0) cx_set(x1 + 3 * i, cx_addscl3(x1 + 3 * i, n, m1));
    if (m2 != 0) cx_set(x2 + 3 * i, cx_addscl3(x2 + 3 * i, n, -m2));
    dist[i] -= m1 + m2;
  }
}

PP_HD int cx_geom_edge_normals(real* res, real* endverts, int dim, const CcdObj& o, real* tri, const int* trii,
                               const real* x) {
  switch (o.geom_type) {
    case GEOM_BOX: return cx_box_edge_normals(res, endverts, dim, o, tri, trii);
    case GEOM_MESH: return cx_mesh_edge_normals(res, endverts, dim, o, tri, trii);
    case GEOM_CYLINDER:
      if (dim == 1 || dim == 2) {
        res[0] = o.mat[2]; res[1] = o.mat[5]; res[2] = o.mat[8];
        return 1;
      }
      return 0;
    case GEOM_CAPSULE: return cx_capsule_edge_normals(res, endverts, o, tri, x);
    default: return 0;
  }
}

PP_HD int cx_face_normals(const CcdObj& o, real* n, int* idx, int nface, const int* tri, const real* dir) {
  switch (o.geom_type) {
    case GEOM_BOX: return cx_box_normals(n, idx, nface, o, tri, dir);
    case GEOM_MESH: return cx_mesh_normals(n, idx, nface, o, tri);
    case GEOM_CYLINDER:
      if (nface == 1) {
        cx_globalcoord(n, o.mat, nullptr, 0, 0, tri[0] != 0 ? (real)-1 : (real)1);
        idx[0] = tri[0];
        return 1;
      }
      return 0;
    default: return 0;
  }
}

PP_HD int cx_geom_face(real* res, const CcdObj& o, int ind) {
  switch (o.geom_type) {
    case GEOM_BOX: return cx_box_face(res, o, ind);
    case GEOM_MESH: return cx_mesh_face(res, o, ind);
    case GEOM_CYLINDER: return cx_cylinder_face(res, o, ind);
    default: return 0;
  }
}

PP_HD int cx_tri(const CcdObj& o, int* ti, real* t) {
  int s1 = o.nsupp > 1 ? 1 : 0;
  int s2 = o.nsupp > 2 ? 2 : 0;
  ti[0] = o.suppind[0]; ti[1] = o.suppind[s1]; ti[2] = o.suppind[s2];
  copy3(t, o.suppvert);
  copy3(t + 3, o.suppvert + 3 * s1);
  copy3(t + 6, o.suppvert + 3 * s2);
  return cx_simplex_dim(ti, t);
}

// mjc_multicontact (평면 obj 는 쓰지 않는다). x1/x2/dist 의 첫 접촉에서 시작해 접촉 수를 돌려준다.
PP_HD int cx_multicontact(CcdScratch& s, CcdObj& o1, CcdObj& o2, real* x1, real* x2, real* dist, int nconmax) {
  if (o1.nsupp < 1 || o2.nsupp < 1) return 1;
  if (o1.geom_type == GEOM_MESH && (o1.has_mesh ? o1.mesh.polynum : 0) == 0) return 1;
  if (o2.geom_type == GEOM_MESH && (o2.has_mesh ? o2.mesh.polynum : 0) == 0) return 1;
  int t1i[3], t2i[3];
  real t1[9], t2[9];
  int nface1 = cx_tri(o1, t1i, t1);
  int nface2 = cx_tri(o2, t2i, t2);
  cx_V dir = cx_sub3(x2, x1);
  cx_V dir_neg = cx_sub3(x1, x2);
  real* n1 = s.n1;
  real* n2 = s.n2;
  int* idx1 = s.idx1;
  int* idx2 = s.idx2;
  real* edge = s.edge;
  real* endverts = s.endverts;
  int nn1 = cx_face_normals(o1, n1, idx1, nface1, t1i, dir_neg.x);
  int nn2 = cx_face_normals(o2, n2, idx2, nface2, t2i, dir.x);
  int res[2] = {0, 0};
  bool ec1 = false, ec2 = false;
  if (!cx_aligned_faces(res, n1, nn1, n2, nn2, dir.x, kCxFaceTol)) {
    int order[2] = {1, 2};
    if ((nface2 < nface1 || nn2 == 0) && nface2 < 3 && nn1 > 0) {
      order[0] = 2; order[1] = 1;
    }
    for (int q = 0; q < 2; q++) {
      int k = order[q];
      if (k == 1 && nface1 < 3 && nn2 > 0) {
        int ne = cx_geom_edge_normals(edge, endverts, nface1, o1, t1, t1i, x1);
        if (cx_aligned_face_edge(res, edge, ne, n2, nn2, dir.x)) {
          ec1 = true;
          break;
        }
      } else if (k == 2 && nface2 < 3 && nn1 > 0) {
        int ne = cx_geom_edge_normals(edge, endverts, nface2, o2, t2, t2i, x2);
        if (cx_aligned_face_edge(res, edge, ne, n1, nn1, dir_neg.x)) {
          ec2 = true;
          break;
        }
      }
    }
    if (!ec1 && !ec2) return 1;
  }
  int i = res[0], j = res[1];
  real* face1 = s.face1;
  real* face2 = s.face2;
  if (ec1) {
    if (o1.geom_type == GEOM_CYLINDER) {
      nface1 = cx_cylinder_edge(face1, o1, n2 + 3 * j);
      if (nface1 == 0) return 1;
    } else {
      nface1 = 2;
      copy3(face1, t1);
      copy3(face1 + 3, endverts + 3 * i);
    }
  } else {
    int ind = ec2 ? idx1[j] : idx1[i];
    nface1 = cx_geom_face(face1, o1, ind);
  }
  if (ec2) {
    if (o2.geom_type == GEOM_CYLINDER) {
      nface2 = cx_cylinder_edge(face2, o2, n1 + 3 * j);
      if (nface2 == 0) return 1;
    } else {
      nface2 = 2;
      copy3(face2, t2);
      copy3(face2 + 3, endverts + 3 * i);
    }
  } else {
    nface2 = cx_geom_face(face2, o2, idx2[j]);
  }
  real m1 = (o1.geom >= 0 && o1.geom_type != GEOM_CAPSULE) ? (real)0.5 * o1.margin : (real)0;
  real m2 = (o2.geom >= 0 && o2.geom_type != GEOM_CAPSULE) ? (real)0.5 * o2.margin : (real)0;
  real margin = m1 + m2;
  int nx;
  real normal[3];
  if (ec1) {
    cx_V wd = cx_scl3(n2 + 3 * j, -1);
    copy3(normal, wd.x);
    nx = cx_polygon_clip(s, x2, x1, dist, nconmax, face2, nface2, face1, nface1, n2 + 3 * j, wd.x, margin);
  } else if (ec2) {
    int ind = j;
    cx_V wd = cx_scl3(n1 + 3 * ind, -1);
    copy3(normal, n1 + 3 * ind);
    nx = cx_polygon_clip(s, x1, x2, dist, nconmax, face1, nface1, face2, nface2, n1 + 3 * ind, wd.x, margin);
  } else {
    cx_V wd = cx_v(n2 + 3 * j);
    cx_set(normal, cx_scl3(wd.x, -1));
    nx = cx_polygon_clip(s, x1, x2, dist, nconmax, face1, nface1, face2, nface2, n1 + 3 * i, wd.x, margin);
  }
  if (nx > 0) {
    cx_inflate(nx, x1, x2, dist, m1, m2, normal);
    return nx;
  }
  return 1;
}

// ------------------------------------------------------------------ mjc_ccd
// 양수 = 거리, 음수 = 침투. 결과는 s.st 에.
PP_HD real cx_ccd(const CcdConfig& cfg, CcdScratch& s, CcdObj& o1, CcdObj& o2) {
  CcdStatus& st = s.st;
  copy3(st.x1, o1.pos);
  copy3(st.x2, o2.pos);
  st.gjk_iterations = 0;
  st.epa_iterations = 0;
  st.epa_status = EPA_NOCONTACT;
  st.tolerance = cfg.tolerance;
  st.max_iterations = cfg.max_iterations;
  st.max_contacts = cfg.max_contacts < kMaxConPair ? cfg.max_contacts : kMaxConPair;
  st.dist_cutoff = cfg.dist_cutoff;

  if (o1.geom_type == GEOM_SPHERE || o2.geom_type == GEOM_SPHERE || o1.geom_type == GEOM_CAPSULE ||
      o2.geom_type == GEOM_CAPSULE || (o1.geom >= 0 && o2.geom >= 0 && (o1.margin > 0 || o2.margin > 0))) {
    int sup1 = o1.support, sup2 = o2.support;
    real fm1 = 0, fm2 = 0;
    real mg1 = o1.margin, mg2 = o2.margin;
    if (o1.geom >= 0) {
      fm1 = (real)0.5 * mg1;
      o1.margin = 0;
    }
    if (o1.geom_type == GEOM_SPHERE) {
      fm1 += o1.size[0];
      o1.support = SUPP_POINT;
    } else if (o1.geom_type == GEOM_CAPSULE) {
      fm1 += o1.size[0];
      o1.support = SUPP_LINE;
    }
    if (o2.geom >= 0) {
      fm2 = (real)0.5 * mg2;
      o2.margin = 0;
    }
    if (o2.geom_type == GEOM_SPHERE) {
      fm2 += o2.size[0];
      o2.support = SUPP_POINT;
    } else if (o2.geom_type == GEOM_CAPSULE) {
      fm2 += o2.size[0];
      o2.support = SUPP_LINE;
    }
    st.dist_cutoff += fm1 + fm2;
    cx_gjk(st, o1, o2);
    st.dist_cutoff = cfg.dist_cutoff;
    o1.margin = mg1;
    o2.margin = mg2;
    o1.support = sup1;
    o2.support = sup2;
    if (st.dist[0] > st.tolerance) {
      cx_inflate(st.nx, st.x1, st.x2, st.dist, fm1, fm2, nullptr);
      if (st.dist[0] > st.dist_cutoff) {
        st.dist[0] = kCxMaxLimit;
      } else if (cfg.max_contacts > 1 && st.dist[0] < 0 && o1.nsupp > 0) {
        st.nx = cx_multicontact(s, o1, o2, st.x1, st.x2, st.dist, st.max_contacts);
        real md = st.dist[0];
        for (int i = 1; i < st.nx; i++)
          if (st.dist[i] < md) md = st.dist[i];
        return md;
      }
      return st.dist[0];
    }
    if (cfg.max_contacts == 0) {
      st.nx = 0;
      st.dist[0] = 0;
      return 0;
    }
    st.gjk_iterations = 0;
    copy3(st.x1, o1.pos);
    copy3(st.x2, o2.pos);
  }
  cx_gjk(st, o1, o2);
  if (cfg.max_contacts == 0) return st.dist[0];
  if (st.dist[0] <= cfg.tolerance && o1.nsupp > 1 && !st.separated) {
    real gjk_dist = st.dist[0];
    st.dist[0] = 0;
    int n = cfg.max_iterations > 0 ? cfg.max_iterations : 0;
    s.nverts = 0;
    s.nfaces = 0;
    s.nmap = 0;
    s.maxfaces = 6 * n;
    s.center[0] = 0; s.center[1] = 0; s.center[2] = 0;
    s.hz_n = 0;
    s.hz_max = 24 + (n > 35 ? n - 35 : 0);
    s.hz_w[0] = 0; s.hz_w[1] = 0; s.hz_w[2] = 0;
    // polytope2/3/4 는 MuJoCo 에서 서로 부른다 (4 → 3 → 2 → 3). 여기서는 반복문으로.
    int mode = o1.nsupp == 2 ? 2 : (o1.nsupp == 3 ? 3 : 4);
    bool allow_p2 = true;
    int ret;
    for (;;) {
      if (mode == 2) ret = cx_polytope2(s, o1, o2);
      else if (mode == 3) ret = cx_polytope3(s, st, o1, o2, allow_p2);
      else ret = cx_polytope4(s, o1, o2);
      if (ret == CX_GO_P2) {
        mode = 2;
      } else if (ret == CX_GO_P3) {
        mode = 3;
        allow_p2 = false;
      } else if (ret == CX_GO_P3_ALLOW) {
        mode = 3;
        allow_p2 = true;
      } else {
        break;
      }
    }
    st.epa_status = ret;
    if (ret == 0) {
      int face = cx_epa(st, s, o1, o2);
      if (cfg.max_contacts > 1 && face >= 0) {
        st.nx = cx_multicontact(s, o1, o2, st.x1, st.x2, st.dist, st.max_contacts);
      }
      if (face < 0 && cfg.dist_cutoff > 0 && st.epa_status == EPA_NOCONTACT) {
        st.nx = 1;
        st.dist[0] = gjk_dist;
      }
    }
  }
  real md = st.dist[0];
  for (int i = 1; i < st.nx; i++)
    if (st.dist[i] < md) md = st.dist[i];
  return md;
}

}  // namespace PP_NS
}  // namespace pp
