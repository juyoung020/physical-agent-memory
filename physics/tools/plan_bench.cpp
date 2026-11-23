// 끝-끝 계획 벤치 (CPU 엔진 FP64): 물체 자세 + 잡기 후보 3개 → ① IK(경유점 7) ② 경로 충돌 스윕(200점,
// 브로드페이즈 + 볼록 거리 GJK) ③ 물리 롤아웃(접촉 구간만 정밀) ④ 판정. 후보 3개는 스레드로 병렬.
//   pp_plan_bench [nobj...] [반복=200]
// 장면: real_desk.xml(SO-101 + 책상) + 정적 물체 N 개(상자 · 볼록 메시 반반)를 mjSpec 으로 붙여 컴파일.
// ③ 은 접촉(C2)이 아직 없어 "접촉 없는 동역학 + ② 의 충돌 검사"로 대신한다 (표에 표시).
#include <mujoco/mujoco.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <atomic>
#include <functional>
#include <vector>
#define PP_REAL double
#define PP_NS d64
#include "pamphys/pamphys.h"
#include "../src/engine.h"

using namespace pp::d64;
using clk = std::chrono::steady_clock;
static double ms(clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

struct V3 { double x, y, z; };
static V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static V3 operator*(V3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
static double dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static V3 crs(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static double nrm(V3 a) { return std::sqrt(dot(a, a)); }
static V3 unit(V3 a) { double n = nrm(a); return n > 0 ? a * (1 / n) : a; }

// ------------------------------------------------------------------ 볼록 도형 (지역 점들) + GJK 거리
struct Shape {
  std::vector<V3> pts;               // 지역 좌표 껍질 꼭짓점 (상자는 8 점)
  std::vector<std::vector<int>> adj;  // 껍질 꼭짓점 이웃 (언덕 오르기 지지 함수)
  double rbound = 0;
};
struct Posed {
  const Shape* s;
  V3 pos;
  const double* R;  // 행 우선 3x3, 지역→전역
};
static V3 support(const Posed& p, V3 dir, int* hint = nullptr) {
  // 지역 방향 = R' dir
  V3 ld{p.R[0] * dir.x + p.R[3] * dir.y + p.R[6] * dir.z, p.R[1] * dir.x + p.R[4] * dir.y + p.R[7] * dir.z,
        p.R[2] * dir.x + p.R[5] * dir.y + p.R[8] * dir.z};
  const std::vector<V3>& P = p.s->pts;
  int bi = 0;
  if (!p.s->adj.empty() && hint) {
    // 언덕 오르기: 이웃 중 더 먼 꼭짓점으로 (볼록이라 전역 최대)
    bi = *hint;
    double bv = dot(P[bi], ld);
    for (bool moved = true; moved;) {
      moved = false;
      for (int j : p.s->adj[bi]) {
        double v = dot(P[j], ld);
        if (v > bv) { bv = v; bi = j; moved = true; }
      }
    }
    *hint = bi;
  } else {
    double bv = dot(P[0], ld);
    for (int k = 1; k < (int)P.size(); k++) {
      double v = dot(P[k], ld);
      if (v > bv) { bv = v; bi = k; }
    }
  }
  V3 l = P[bi];
  return V3{p.R[0] * l.x + p.R[1] * l.y + p.R[2] * l.z, p.R[3] * l.x + p.R[4] * l.y + p.R[5] * l.z,
            p.R[6] * l.x + p.R[7] * l.y + p.R[8] * l.z} + p.pos;
}

// 단체(simplex)에서 원점에 가장 가까운 점, 단체를 줄인다 (Ericson, Real-Time Collision Detection 9.5)
static V3 closest_segment(V3* s, int& n) {
  V3 a = s[1], b = s[0];  // a = 최신
  V3 ab = b - a;
  double t = -dot(a, ab) / std::max(dot(ab, ab), 1e-300);
  if (t <= 0) { s[0] = a; n = 1; return a; }
  if (t >= 1) { n = 1; return b; }
  return a + ab * t;
}
static V3 closest_triangle(V3* s, int& n) {
  V3 a = s[2], b = s[1], c = s[0];
  V3 ab = b - a, ac = c - a, ap = a * -1;
  double d1 = dot(ab, ap), d2 = dot(ac, ap);
  if (d1 <= 0 && d2 <= 0) { s[0] = a; n = 1; return a; }
  V3 bp = b * -1;
  double d3 = dot(ab, bp), d4 = dot(ac, bp);
  if (d3 >= 0 && d4 <= d3) { s[0] = b; n = 1; return b; }
  double vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) { double v = d1 / (d1 - d3); s[0] = b; s[1] = a; n = 2; return a + ab * v; }
  V3 cp = c * -1;
  double d5 = dot(ab, cp), d6 = dot(ac, cp);
  if (d6 >= 0 && d5 <= d6) { s[0] = c; n = 1; return c; }
  double vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) { double w = d2 / (d2 - d6); s[0] = c; s[1] = a; n = 2; return a + ac * w; }
  double va = d3 * d6 - d5 * d4;
  if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
    double w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
    s[0] = c; s[1] = b; n = 2;
    return b + (c - b) * w;
  }
  double den = 1 / (va + vb + vc), v = vb * den, w = vc * den;
  return a + ab * v + ac * w;
}
static V3 closest_tetra(V3* s, int& n) {
  // 원점이 각 면 바깥이면 그 면으로, 모두 안쪽이면 교차
  V3 a = s[3], b = s[2], c = s[1], d = s[0];
  V3 best{0, 0, 0};
  double bd = 1e300;
  bool inside = true;
  V3 faces[3][3] = {{a, b, c}, {a, c, d}, {a, d, b}};
  V3 opp[3] = {d, b, c};
  V3 bs[3];
  int bn = 0;
  for (int f = 0; f < 3; f++) {
    V3 p = faces[f][0], q = faces[f][1], r = faces[f][2];
    V3 nn = crs(q - p, r - p);
    double so = dot(p * -1, nn), sd = dot(opp[f] - p, nn);
    if (so * sd < 0) {
      inside = false;
      V3 t[3] = {r, q, p};
      int tn = 3;
      V3 cp = closest_triangle(t, tn);
      double dd = dot(cp, cp);
      if (dd < bd) { bd = dd; best = cp; bn = tn; for (int k = 0; k < tn; k++) bs[k] = t[k]; }
    }
  }
  if (inside) { n = 4; return V3{0, 0, 0}; }
  n = bn;
  for (int k = 0; k < bn; k++) s[k] = bs[k];
  return best;
}
// 두 볼록 도형 사이 거리 (겹치면 0)
static double gjk_dist(const Posed& A, const Posed& B, int* ha, int* hb) {
  V3 s[4];
  int n = 0;
  V3 v = A.pos - B.pos;
  if (dot(v, v) < 1e-24) v = {1, 0, 0};
  for (int it = 0; it < 64; it++) {
    V3 w = support(A, v * -1, ha) - support(B, v, hb);
    double vv = dot(v, v);
    if (n > 0 && vv - dot(v, w) <= 1e-10 * vv + 1e-14) break;
    s[n++] = w;
    V3 c;
    if (n == 1) c = w;
    else if (n == 2) c = closest_segment(s, n);
    else if (n == 3) c = closest_triangle(s, n);
    else c = closest_tetra(s, n);
    if (n == 4 || dot(c, c) < 1e-20) return 0;
    v = c;
  }
  return nrm(v);
}

// ------------------------------------------------------------------ 장면
struct Scene {
  mjModel* m = nullptr;
  std::vector<Shape> shapes;  // geom 별 (충돌 도형 아니면 비어 있음)
  std::vector<int> arm_geoms, obj_geoms;
  int desk = -1, site = -1, target_geom = -1;
  V3 target_pos{}, place_pos{};
  int pad1 = -1, pad2 = -1;
};

static Scene build(int nobj, unsigned seed) {
  Scene sc;
  char err[1000] = "";
  mjSpec* spec = mj_parseXML("/home/juyoung/skillarm/models/so101/real_desk.xml", nullptr, err, sizeof err);
  if (!spec) { fprintf(stderr, "%s\n", err); exit(1); }
  mjsBody* world = mjs_findBody(spec, "world");
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> U(0, 1);
  sc.target_pos = {0.22, 0.0, 0.006};
  sc.place_pos = {0.20, 0.14, 0.006};
  // 대상: 지우개 모양 상자 72x27x12 mm
  for (int i = 0; i <= nobj; i++) {
    if (i == nobj && nobj > 0) break;
    bool target = i == 0;
    mjsBody* b = mjs_addBody(world, nullptr);
    std::string nm = target ? "target" : "obj" + std::to_string(i);
    mjs_setName(b->element, nm.c_str());
    double x, y;
    if (target) { x = sc.target_pos.x; y = sc.target_pos.y; }
    else {
      // 대상 · 놓을 자리에서 6 cm 넘게 떨어진 곳
      for (;;) {
        double r = 0.12 + 0.23 * U(rng), a = -1.3 + 2.6 * U(rng);
        x = r * std::cos(a); y = r * std::sin(a);
        if (std::hypot(x - sc.target_pos.x, y - sc.target_pos.y) > 0.07 &&
            std::hypot(x - sc.place_pos.x, y - sc.place_pos.y) > 0.07 && x > 0.06) break;
      }
    }
    mjsGeom* g = mjs_addGeom(b, nullptr);
    g->contype = 1;
    g->conaffinity = 1;
    if (target) {
      g->type = mjGEOM_BOX;
      g->size[0] = 0.036; g->size[1] = 0.0135; g->size[2] = 0.006;
      b->pos[0] = x; b->pos[1] = y; b->pos[2] = 0.006;
    } else if (i % 2) {
      g->type = mjGEOM_BOX;
      g->size[0] = 0.01 + 0.012 * U(rng); g->size[1] = 0.01 + 0.012 * U(rng); g->size[2] = 0.01 + 0.02 * U(rng);
      b->pos[0] = x; b->pos[1] = y; b->pos[2] = g->size[2];
    } else {
      std::vector<float> v;
      double h = 0.02 + 0.04 * U(rng);
      for (int k = 0; k < 24; k++) {
        double a = 2 * M_PI * k / 12, r = 0.01 + 0.008 * U(rng);
        v.push_back(r * std::cos(a)); v.push_back(r * std::sin(a)); v.push_back(k < 12 ? 0 : h);
      }
      mjsMesh* me = mjs_addMesh(spec, nullptr);
      std::string mn = "m" + std::to_string(i);
      mjs_setName(me->element, mn.c_str());
      mjs_setFloat(me->uservert, v.data(), (int)v.size());
      g->type = mjGEOM_MESH;
      mjs_setString(g->meshname, mn.c_str());
      b->pos[0] = x; b->pos[1] = y; b->pos[2] = 0;
    }
  }
  sc.m = mj_compile(spec, nullptr);
  if (!sc.m) { fprintf(stderr, "compile: %s\n", mjs_getError(spec)); exit(1); }
  mj_deleteSpec(spec);
  const mjModel* m = sc.m;
  sc.shapes.resize(m->ngeom);
  for (int g = 0; g < m->ngeom; g++) {
    if (!m->geom_contype[g] && !m->geom_conaffinity[g]) continue;
    Shape& s = sc.shapes[g];
    s.rbound = m->geom_rbound[g];
    if (m->geom_type[g] == mjGEOM_BOX) {
      const double* h = m->geom_size + 3 * g;
      for (int k = 0; k < 8; k++) s.pts.push_back({k & 1 ? h[0] : -h[0], k & 2 ? h[1] : -h[1], k & 4 ? h[2] : -h[2]});
    } else if (m->geom_type[g] == mjGEOM_MESH) {
      int id = m->geom_dataid[g], ga = m->mesh_graphadr[id];
      const float* vert = m->mesh_vert + 3 * m->mesh_vertadr[id];
      if (ga >= 0) {
        int nv = m->mesh_graph[ga];
        for (int k = 0; k < nv; k++) {
          int gi = m->mesh_graph[ga + 2 + nv + k];
          s.pts.push_back({vert[3 * gi], vert[3 * gi + 1], vert[3 * gi + 2]});
        }
        s.adj.resize(nv);
        const int* eadr = m->mesh_graph + ga + 2;
        const int* eloc = m->mesh_graph + ga + 2 + 2 * nv;
        for (int k = 0; k < nv; k++)
          for (int e = eadr[k]; eloc[e] >= 0; e++) s.adj[k].push_back(eloc[e]);
      } else
        for (int k = 0; k < m->mesh_vertnum[id]; k++) s.pts.push_back({vert[3 * k], vert[3 * k + 1], vert[3 * k + 2]});
    }
    int b = m->geom_bodyid[g];
    if (m->geom_type[g] == mjGEOM_PLANE) sc.desk = g;
    else if (b >= 1 && m->body_dofnum[m->body_weldid[b]] > 0) sc.arm_geoms.push_back(g);
    else if (b > 1) sc.obj_geoms.push_back(g);
  }
  sc.site = mj_name2id(m, mjOBJ_SITE, "gripperframe");
  sc.target_geom = m->body_geomadr[mj_name2id(m, mjOBJ_BODY, "target")];
  sc.pad1 = mj_name2id(m, mjOBJ_GEOM, "fixed_jaw_pad");
  sc.pad2 = mj_name2id(m, mjOBJ_GEOM, "moving_jaw_pad");
  return sc;
}

// ------------------------------------------------------------------ 후보 하나의 계획
struct Cand { V3 approach, width_dir; double width; };
struct Result {
  double t_ik = 0, t_sweep = 0, t_roll = 0;
  bool ik_ok = false, sweep_ok = false, roll_ok = false;
  double min_clear = 1e9, track_err = 0;
  int npairs = 0, nstep = 0, nsample = 0;
  std::vector<std::vector<double>> wp;
};

struct Ctx {
  const Scene* sc;
  pp::HostModel* hm;
  std::vector<double> buf;
  W w;
  Caps cap;
  // 사이트 축: 접근 축과 집게 벌림 축 (사이트 좌표)
  int ax_app = 0, ax_wid = 1;
  double sg_app = 1, sg_wid = 1;
  Ctx(const Scene* s, pp::HostModel* h) : sc(s), hm(h) {
    cap = Caps{h->g().nv + 2 * h->g().njnt + 8, 8};
    size_t n = bind(w, nullptr, h->g(), cap);
    buf.assign(n / 8 + 1, 0);
    bind(w, (char*)buf.data(), h->g(), cap);
    reset_state(h->g(), w);
    kinematics(h->g(), w);  // 정적 물체 geom 자세는 한 번만
    hint.assign((size_t)h->g().ngeom * h->g().ngeom * 2 + 2 * h->g().ngeom, 0);
  }
  std::vector<int> hint;  // 지지 함수 언덕 오르기 시작점 (쌍 · 책상별, 앞 자세에서 이어서)
  const GModel& g() const { return hm->g(); }
  // 몸체 + 관성틀 + 사이트만 (IK / 롤아웃 준비)
  void kin(const double* q) {
    const GModel& m = g();
    for (int i = 0; i < m.nq; i++) w.qpos[i] = q[i];
    kinematics_bodies(m, w);
    for (int i = 1; i < m.nbody; i++)
      local2global(w, w.xipos + 3 * i, w.xiquat + 4 * i, w.ximat + 9 * i, m.body_ipos + 3 * i, m.body_iquat + 4 * i, i,
                   m.body_sameframe[i]);
    kinematics_site(m, w, sc->site);
  }
  // 팔 충돌 geom 만
  void kin_arm() {
    for (int ga : sc->arm_geoms) kinematics_geom(g(), w, ga);
  }
  const double* site_pos() { return w.site_xpos + 3 * sc->site; }
  const double* site_mat() { return w.site_xmat + 9 * sc->site; }
  V3 axis(int k, double sg) { const double* R = site_mat(); return V3{R[k], R[3 + k], R[6 + k]} * sg; }
};

// 사이트 축 정하기: 그리퍼 몸체 원점 → 사이트 방향 = 접근 축, 두 패드 사이 = 벌림 축
static void find_axes(Ctx& c) {
  std::vector<double> q(c.g().nq, 0.0);
  c.kin(q.data());
  compos(c.g(), c.w);
  const double* R = c.site_mat();
  int gb = c.sc->m->site_bodyid[c.sc->site];
  V3 d = V3{c.site_pos()[0], c.site_pos()[1], c.site_pos()[2]} - V3{c.w.xpos[3 * gb], c.w.xpos[3 * gb + 1], c.w.xpos[3 * gb + 2]};
  V3 p1{c.w.geom_xpos[3 * c.sc->pad1], c.w.geom_xpos[3 * c.sc->pad1 + 1], c.w.geom_xpos[3 * c.sc->pad1 + 2]};
  V3 p2{c.w.geom_xpos[3 * c.sc->pad2], c.w.geom_xpos[3 * c.sc->pad2 + 1], c.w.geom_xpos[3 * c.sc->pad2 + 2]};
  V3 e = p2 - p1;
  double best = 0, bw = 0;
  for (int k = 0; k < 3; k++) {
    V3 ax{R[k], R[3 + k], R[6 + k]};
    double a = dot(ax, unit(d)), b = dot(ax, unit(e));
    if (std::fabs(a) > best) { best = std::fabs(a); c.ax_app = k; c.sg_app = a > 0 ? 1 : -1; }
    if (std::fabs(b) > bw) { bw = std::fabs(b); c.ax_wid = k; c.sg_wid = b > 0 ? 1 : -1; }
  }
}

// 감쇠 최소제곱 IK: 사이트 위치 + 접근 축 + 벌림 축 (팔 관절 5개). 성공 여부
static bool ik(Ctx& c, double* q, V3 pos, V3 app, V3 wid, int iters = 60) {
  const GModel& g = c.g();
  int nv = g.nv;
  std::vector<double> jp(3 * nv), jr(3 * nv);
  for (int it = 0; it < iters; it++) {
    c.kin(q);
    compos(g, c.w);
    V3 sp{c.site_pos()[0], c.site_pos()[1], c.site_pos()[2]};
    V3 ep = pos - sp;
    V3 er = crs(c.axis(c.ax_app, c.sg_app), app) + crs(c.axis(c.ax_wid, c.sg_wid), wid) * 0.5;
    if (nrm(ep) < 5e-4 && nrm(er) < 1e-2) return true;
    jac(g, c.w, jp.data(), jr.data(), c.site_pos(), c.sc->m->site_bodyid[c.sc->site]);
    // J (6x5), e (6): dq = J' (J J' + l I)^-1 e
    double J[6][5], e[6] = {ep.x, ep.y, ep.z, er.x * 0.1, er.y * 0.1, er.z * 0.1};
    for (int j = 0; j < 5; j++)
      for (int r = 0; r < 3; r++) { J[r][j] = jp[r * nv + j]; J[3 + r][j] = jr[r * nv + j] * 0.1; }
    double A[6][7];
    for (int r = 0; r < 6; r++) {
      for (int s = 0; s < 6; s++) {
        double v = 0;
        for (int j = 0; j < 5; j++) v += J[r][j] * J[s][j];
        A[r][s] = v + (r == s ? 1e-4 : 0);
      }
      A[r][6] = e[r];
    }
    for (int k = 0; k < 6; k++) {  // 가우스 소거 (대칭 양정치)
      for (int r = k + 1; r < 6; r++) {
        double f = A[r][k] / A[k][k];
        for (int s = k; s < 7; s++) A[r][s] -= f * A[k][s];
      }
    }
    double y[6];
    for (int k = 5; k >= 0; k--) {
      double v = A[k][6];
      for (int s = k + 1; s < 6; s++) v -= A[k][s] * y[s];
      y[k] = v / A[k][k];
    }
    for (int j = 0; j < 5; j++) {
      double dq = 0;
      for (int r = 0; r < 6; r++) dq += J[r][j] * y[r];
      q[j] = std::clamp(q[j] + dq, c.sc->m->jnt_range[2 * j], c.sc->m->jnt_range[2 * j + 1]);
    }
  }
  return false;
}

// 한 자세에서 팔 geom 과 (책상 · 다른 물체) 사이 최소 거리. allow: 대상과 닿아도 되는가
static double clearance(Ctx& c, bool allow_target, int* npairs) {
  const Scene& sc = *c.sc;
  const double* X = c.w.geom_xpos;
  const double* R = c.w.geom_xmat;
  double best = 1e9;
  for (int ga : sc.arm_geoms) {
    Posed A{&sc.shapes[ga], {X[3 * ga], X[3 * ga + 1], X[3 * ga + 2]}, R + 9 * ga};
    // 책상: 경계 구로 하한, 가까울 때만 지지점의 z
    if (A.pos.z - sc.shapes[ga].rbound < best) {
      V3 s = support(A, V3{0, 0, -1}, &c.hint[2 * ga]);
      best = std::min(best, s.z);
    }
    for (int go : sc.obj_geoms) {
      if (allow_target && go == sc.target_geom) continue;
      V3 B0{X[3 * go], X[3 * go + 1], X[3 * go + 2]};
      double cd = nrm(A.pos - B0) - sc.shapes[ga].rbound - sc.shapes[go].rbound;
      if (cd > 0.01 || cd > best) continue;  // 브로드페이즈: 경계 구 하한이 이미 더 멀다
      Posed B{&sc.shapes[go], B0, R + 9 * go};
      (*npairs)++;
      size_t hp = 2 * (size_t)c.g().ngeom + 2 * ((size_t)ga * c.g().ngeom + go);
      best = std::min(best, gjk_dist(A, B, &c.hint[hp], &c.hint[hp + 1]));
    }
  }
  return best;
}

static Result plan_one(Ctx& c, const Cand& cd) {
  Result r;
  const Scene& sc = *c.sc;
  const GModel& g = c.g();
  int nq = g.nq;
  auto t0 = clk::now();
  // ① 경유점 7: 위 · 내리기 · 닫기 · 들기 · 옮기기 · 놓기 · 빼기
  V3 tp = sc.target_pos + V3{0, 0, 0.004}, pp = sc.place_pos + V3{0, 0, 0.004};
  V3 app = unit(cd.approach), wid = unit(cd.width_dir);
  wid = unit(wid - app * dot(wid, app));
  double open = std::clamp(cd.width / 0.06 * 1.2, 0.2, 1.7), closed = -0.1;
  std::vector<std::vector<double>> wp(8, std::vector<double>(nq, 0.0));
  wp[0][1] = -0.8; wp[0][2] = 0.8;  // 시작 자세
  struct Goal { V3 p; double grip; };
  Goal goals[7] = {{tp - app * 0.06, open}, {tp, open}, {tp, closed}, {tp + V3{0, 0, 0.06}, closed},
                   {pp + V3{0, 0, 0.06}, closed}, {pp, open}, {pp - app * 0.06, open}};
  r.ik_ok = true;
  for (int k = 0; k < 7; k++) {
    wp[k + 1] = wp[k];
    bool ok = ik(c, wp[k + 1].data(), goals[k].p, app, wid);
    wp[k + 1][5] = goals[k].grip;
    r.ik_ok = r.ik_ok && ok;
  }
  r.wp = wp;
  auto t1 = clk::now();
  // ② 스윕: 경유점 사이 보간 200 점 (구간마다 약 29 점). 보수적 전진: 한 점의 간격 d 가 다음 점들까지의
  // 최대 이동량(관절 변화 x 팔 길이 0.5 m) 보다 크면 그 점들은 검사 없이 넘긴다
  r.sweep_ok = true;
  std::vector<double> q(nq);
  r.nsample = 0;
  for (int k = 0; k < 7; k++) {
    int n = 29;
    bool allow = k >= 1 && k <= 5;  // 내리기 ~ 놓기 동안 대상과 닿아도 된다
    double dstep = 0;
    for (int i = 0; i < 5; i++) dstep += std::fabs(wp[k + 1][i] - wp[k][i]) / n;
    dstep = dstep * 0.5 + std::fabs(wp[k + 1][5] - wp[k][5]) / n * 0.1;
    double budget = 0;
    for (int s = 1; s <= n; s++) {
      budget -= dstep;
      if (budget > 0 && s < n) continue;
      double t = s / (double)n;
      for (int i = 0; i < nq; i++) q[i] = wp[k][i] + (wp[k + 1][i] - wp[k][i]) * t;
      c.kin(q.data());
      c.kin_arm();
      double cl = clearance(c, allow, &r.npairs);
      r.nsample++;
      r.min_clear = std::min(r.min_clear, cl);
      budget = cl;
    }
  }
  r.sweep_ok = r.min_clear > 0;
  auto t2 = clk::now();
  // ③ 롤아웃: 접촉 구간만 동역학 (닫기 0.2 s · 들기 0.2 s · 놓기 0.3 s), 나머지는 경유점으로 건너뛴다
  reset_state(g, c.w);
  for (int i = 0; i < nq; i++) c.w.qpos[i] = wp[1][i];
  int precise[3] = {2, 3, 5};
  double dur[3] = {0.2, 0.2, 0.3};
  r.roll_ok = true;
  r.nstep = 0;
  for (int pi = 0; pi < 3; pi++) {
    int k = precise[pi];
    int nseg = (int)(dur[pi] / g.timestep + 0.5);
    r.nstep += nseg;
    for (int i = 0; i < nq; i++) c.w.qpos[i] = wp[k][i], c.w.qvel[i] = 0;
    for (int s = 0; s < nseg; s++) {
      double t = std::min(1.0, (s + 1) / (0.8 * nseg));
      for (int i = 0; i < g.nu; i++) c.w.ctrl[i] = wp[k][i] + (wp[k + 1][i] - wp[k][i]) * t;
      step(g, c.w, c.cap);
    }
    double e = 0;
    for (int i = 0; i < 5; i++) e = std::max(e, std::fabs(c.w.qpos[i] - wp[k + 1][i]));
    r.track_err = std::max(r.track_err, e);
  }
  r.roll_ok = r.track_err < 0.05;
  auto t3 = clk::now();
  r.t_ik = ms(t0, t1);
  r.t_sweep = ms(t1, t2);
  r.t_roll = ms(t2, t3);
  return r;
}

static double pct(std::vector<double> v, double p) {
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, (size_t)(p * v.size()))];
}

// 상주 일꾼 3개: 바쁜 대기로 깨워 스레드 생성 비용 없이 후보를 나눠 돈다
struct Pool {
  std::atomic<int> gen{0}, done{0};
  std::atomic<bool> stop{false};
  std::vector<std::thread> th;
  std::function<void(int)> job;
  explicit Pool(int n) {
    for (int k = 0; k < n; k++)
      th.emplace_back([this, k] {
        int seen = 0;
        for (;;) {
          int g;
          while ((g = gen.load(std::memory_order_acquire)) == seen && !stop) {}
          if (stop) return;
          seen = g;
          job(k);
          done.fetch_add(1, std::memory_order_acq_rel);
        }
      });
  }
  void run(std::function<void(int)> f) {
    job = std::move(f);
    done = 0;
    gen.fetch_add(1, std::memory_order_acq_rel);
    while (done.load(std::memory_order_acquire) < (int)th.size()) {}
  }
  ~Pool() { stop = true; for (auto& t : th) t.join(); }
};

// MuJoCo C 로 같은 롤아웃 (같은 장면 · dt · 경유점 · 단계). nocontact: 접촉 끄기 (엔진과 같은 조건)
static double mujoco_roll_us(mjModel* m, const std::vector<std::vector<double>>& wp, bool nocontact) {
  int save = m->opt.disableflags;
  if (nocontact) m->opt.disableflags |= mjDSBL_CONTACT;
  mjData* d = mj_makeData(m);
  int precise[3] = {2, 3, 5};
  double dur[3] = {0.2, 0.2, 0.3};
  double best = 1e300;
  for (int rep = 0; rep < 20; rep++) {
    auto a = clk::now();
    for (int pi = 0; pi < 3; pi++) {
      int k = precise[pi], nseg = (int)(dur[pi] / m->opt.timestep + 0.5);
      for (int i = 0; i < m->nq; i++) d->qpos[i] = wp[k][i], d->qvel[i] = 0;
      for (int s = 0; s < nseg; s++) {
        double t = std::min(1.0, (s + 1) / (0.8 * nseg));
        for (int i = 0; i < m->nu; i++) d->ctrl[i] = wp[k][i] + (wp[k + 1][i] - wp[k][i]) * t;
        mj_step(m, d);
      }
    }
    best = std::min(best, ms(a, clk::now()) * 1e3);
  }
  mj_deleteData(d);
  m->opt.disableflags = save;
  return best;
}

int main(int argc, char** argv) {
  std::vector<int> nobjs;
  int reps = 300;
  double dt = 0.004;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a.rfind("r=", 0) == 0) reps = atoi(argv[i] + 2);
    else if (a.rfind("dt=", 0) == 0) dt = atof(argv[i] + 3);
    else nobjs.push_back(atoi(argv[i]));
  }
  if (nobjs.empty()) nobjs = {0, 10, 30};
  Cand cands[3] = {{{0, 0, -1}, {0, 1, 0}, 0.037},
                   {{0, 0, -1}, {1, 0, 0}, 0.082},
                   {unit({0.5, 0, -0.866}), {0, 1, 0}, 0.037}};
  printf("dt = %.1f ms, 반복 %d, 후보 3 개 병렬 (상주 스레드 3)\n\n", dt * 1e3, reps);
  printf("| 물체 | ① IK | ② 스윕 | ③ 롤아웃 (단계) | MuJoCo C 롤아웃 (접촉 끔 / 켬) | 합계 p50 | 합계 p99 | 판정 (후보 0 / 1 / 2) |\n");
  printf("|---|---|---|---|---|---|---|---|\n");
  for (int nobj : nobjs) {
    Scene sc = build(nobj, 7);
    sc.m->opt.timestep = dt;
    pp::HostModel hm(sc.m);
    std::vector<Ctx> ctx;
    for (int k = 0; k < 3; k++) ctx.emplace_back(&sc, &hm);
    for (auto& c : ctx) find_axes(c);
    std::vector<double> tot, tik, tsw, trl;
    Result last[3];
    Pool pool(3);
    for (int rep = 0; rep < reps + 10; rep++) {
      Result res[3];
      auto a = clk::now();
      pool.run([&](int k) { res[k] = plan_one(ctx[k], cands[k]); });
      auto b = clk::now();
      if (rep < 10) continue;  // 데우기
      tot.push_back(ms(a, b) * 1e3);
      double mi = 0, mw = 0, mr = 0;
      for (int k = 0; k < 3; k++) {
        mi = std::max(mi, res[k].t_ik); mw = std::max(mw, res[k].t_sweep); mr = std::max(mr, res[k].t_roll);
        last[k] = res[k];
      }
      tik.push_back(mi * 1e3); tsw.push_back(mw * 1e3); trl.push_back(mr * 1e3);
    }
    double mj_nc = mujoco_roll_us(sc.m, last[0].wp, true), mj_c = mujoco_roll_us(sc.m, last[0].wp, false);
    std::string verdict;
    for (int k = 0; k < 3; k++) {
      char b[128];
      snprintf(b, sizeof b, "%s%s (IK %s, 간격 %.1f mm, 추종 %.0f mrad)", k ? " / " : "",
               last[k].ik_ok && last[k].sweep_ok && last[k].roll_ok ? "통과" : "거부", last[k].ik_ok ? "o" : "x",
               last[k].min_clear * 1e3, last[k].track_err * 1e3);
      verdict += b;
    }
    printf("| %d | %.0f µs | %.0f µs (점 %d, GJK %d) | %.0f µs (%d) | %.0f / %.0f µs | %.0f µs | %.0f µs | %s |\n", nobj,
           pct(tik, 0.5), pct(tsw, 0.5), last[0].nsample, last[0].npairs, pct(trl, 0.5), last[0].nstep, mj_nc, mj_c,
           pct(tot, 0.5), pct(tot, 0.99), verdict.c_str());
    mj_deleteModel(sc.m);
  }
}
