// 계획 (C ABI, include/pamphys/plan.h): ① IK(경유점 7) ② 경로 충돌 스윕(200점: 경계 구 하한 · 보수적 전진 ·
// GJK 거리) ③ 접촉 구간 롤아웃(CPU 엔진 FP64, 닫기 · 들기 · 놓기) ④ 판정. 물체는 모델 밖의 정적 볼록 조각이라
// 장면이 바뀌어도 다시 컴파일하지 않는다. ③ 은 접촉(C2) 전까지 "접촉 없는 동역학 + ② 의 충돌 검사".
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
#include <condition_variable>
#include <memory>
#include <mutex>
#include <vector>
#define PP_REAL double
#define PP_NS d64
#include "pamphys/pamphys.h"
#include "pamphys/plan.h"
#include "engine.h"

using namespace pp::d64;
namespace {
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


// ------------------------------------------------------------------ 장면 물체
struct Object {
  std::string name;
  std::vector<Shape> pieces;
  V3 pos{};
  double quat[4] = {1, 0, 0, 0};
  double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  std::vector<V3> center;  // 조각별 전역 중심 (경계 구)
  void update() {
    quat2mat(R, quat);
    center.clear();
    for (const Shape& s : pieces) {
      V3 c{0, 0, 0};
      for (const V3& q : s.pts) c = c + q;
      c = c * (1.0 / s.pts.size());
      center.push_back(V3{R[0] * c.x + R[1] * c.y + R[2] * c.z, R[3] * c.x + R[4] * c.y + R[5] * c.z,
                          R[6] * c.x + R[7] * c.y + R[8] * c.z} + pos);
    }
  }
};

// 조각의 점들을 중심 기준 경계 구 반지름과 함께
static Shape make_piece(const float* v, int n) {
  Shape s;
  V3 c{0, 0, 0};
  for (int i = 0; i < n; i++) { s.pts.push_back({v[3 * i], v[3 * i + 1], v[3 * i + 2]}); c = c + s.pts.back(); }
  c = c * (1.0 / std::max(n, 1));
  for (const V3& q : s.pts) s.rbound = std::max(s.rbound, nrm(q - c));
  return s;
}

// ------------------------------------------------------------------ 상주 일꾼
// 일이 없으면 잠들고 (condition_variable), 깨면 잠깐 바쁜 대기로 다음 일을 기다린다
struct Pool {
  std::mutex mu;
  std::condition_variable cv;
  std::atomic<int> gen{0}, done{0};
  std::atomic<bool> stop{false};
  std::vector<std::thread> th;
  std::function<void(int)> job;
  explicit Pool(int n) {
    for (int k = 0; k < n; k++)
      th.emplace_back([this, k] {
        int seen = 0;
        for (;;) {
          int g = seen;
          for (int spin = 0; spin < 20000 && (g = gen.load(std::memory_order_acquire)) == seen && !stop; spin++) {}
          if (g == seen && !stop) {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return (g = gen.load()) != seen || stop; });
          }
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
    {
      std::lock_guard<std::mutex> lk(mu);
      gen.fetch_add(1, std::memory_order_acq_rel);
    }
    cv.notify_all();
    while (done.load(std::memory_order_acquire) < (int)th.size()) {}
  }
  ~Pool() {
    {
      std::lock_guard<std::mutex> lk(mu);
      stop = true;
    }
    cv.notify_all();
    for (auto& t : th) t.join();
  }
};

// ------------------------------------------------------------------ 팔 모델 + 작업 공간 (스레드마다 하나)
struct Arm {
  mjModel* m = nullptr;
  std::unique_ptr<pp::HostModel> hm;
  std::vector<Shape> shapes;  // geom 별 (팔 충돌 geom 만 채움)
  std::vector<int> arm_geoms;
  int site = -1, pad1 = -1, pad2 = -1;
};

struct Ctx {
  const Arm* arm;
  std::vector<double> buf;
  W w;
  Caps cap;
  int ax_app = 0, ax_wid = 1;
  double sg_app = 1, sg_wid = 1;
  std::vector<int> hint;  // 지지 함수 언덕 오르기 시작점 (팔 geom 별)
  explicit Ctx(const Arm* a) : arm(a) {
    const GModel& g = a->hm->g();
    cap = Caps{g.nv + 2 * g.njnt + 8, 8};
    size_t n = bind(w, nullptr, g, cap);
    buf.assign(n / 8 + 1, 0);
    bind(w, (char*)buf.data(), g, cap);
    reset_state(g, w);
    kinematics(g, w);
    hint.assign(g.ngeom, 0);
  }
  const GModel& g() const { return arm->hm->g(); }
  void kin(const double* q) {
    const GModel& m = g();
    for (int i = 0; i < m.nq; i++) w.qpos[i] = q[i];
    kinematics_bodies(m, w);
    for (int i = 1; i < m.nbody; i++)
      local2global(w, w.xipos + 3 * i, w.xiquat + 4 * i, w.ximat + 9 * i, m.body_ipos + 3 * i, m.body_iquat + 4 * i, i,
                   m.body_sameframe[i]);
    kinematics_site(m, w, arm->site);
  }
  void kin_arm() {
    for (int ga : arm->arm_geoms) kinematics_geom(g(), w, ga);
  }
  const double* site_pos() { return w.site_xpos + 3 * arm->site; }
  const double* site_mat() { return w.site_xmat + 9 * arm->site; }
  V3 axis(int k, double sg) {
    const double* R = site_mat();
    return V3{R[k], R[3 + k], R[6 + k]} * sg;
  }
};

// 사이트 축: 그리퍼 몸체 원점 → 사이트 = 접근 축, 두 패드 사이 = 벌림 축
static void find_axes(Ctx& c) {
  std::vector<double> q(c.g().nq, 0.0);
  c.kin(q.data());
  c.kin_arm();
  kinematics(c.g(), c.w);
  const double* R = c.site_mat();
  int gb = c.arm->m->site_bodyid[c.arm->site];
  V3 d = V3{c.site_pos()[0], c.site_pos()[1], c.site_pos()[2]} - V3{c.w.xpos[3 * gb], c.w.xpos[3 * gb + 1], c.w.xpos[3 * gb + 2]};
  const double* X = c.w.geom_xpos;
  V3 e = V3{X[3 * c.arm->pad2], X[3 * c.arm->pad2 + 1], X[3 * c.arm->pad2 + 2]} -
         V3{X[3 * c.arm->pad1], X[3 * c.arm->pad1 + 1], X[3 * c.arm->pad1 + 2]};
  double best = 0, bw = 0;
  for (int k = 0; k < 3; k++) {
    V3 ax{R[k], R[3 + k], R[6 + k]};
    double a = dot(ax, unit(d)), b = dot(ax, unit(e));
    if (std::fabs(a) > best) { best = std::fabs(a); c.ax_app = k; c.sg_app = a > 0 ? 1 : -1; }
    if (std::fabs(b) > bw) { bw = std::fabs(b); c.ax_wid = k; c.sg_wid = b > 0 ? 1 : -1; }
  }
}

// 감쇠 최소제곱 IK: 사이트 위치 + 접근 축 + 벌림 축 (팔 관절 앞 5개)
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
    jac(g, c.w, jp.data(), jr.data(), c.site_pos(), c.arm->m->site_bodyid[c.arm->site]);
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
    for (int k = 0; k < 6; k++)
      for (int r = k + 1; r < 6; r++) {
        double f = A[r][k] / A[k][k];
        for (int s = k; s < 7; s++) A[r][s] -= f * A[k][s];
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
      q[j] = std::clamp(q[j] + dq, c.arm->m->jnt_range[2 * j], c.arm->m->jnt_range[2 * j + 1]);
    }
  }
  return false;
}

// 한 자세의 최소 간격: 팔 충돌 geom ↔ (책상 z=0, 물체 조각). skip: 이 물체는 뺀다. who: 가장 가까운 것 (-1 책상)
static double clearance(Ctx& c, const std::vector<Object>& objs, int skip, int* who) {
  const Arm& arm = *c.arm;
  const double* X = c.w.geom_xpos;
  const double* R = c.w.geom_xmat;
  double best = 1e9;
  for (int ga : arm.arm_geoms) {
    const Shape& sa = arm.shapes[ga];
    Posed A{&sa, {X[3 * ga], X[3 * ga + 1], X[3 * ga + 2]}, R + 9 * ga};
    if (A.pos.z - sa.rbound < best) {
      V3 s = support(A, V3{0, 0, -1}, &c.hint[ga]);
      if (s.z < best) { best = s.z; *who = -1; }
    }
    for (int o = 0; o < (int)objs.size(); o++) {
      if (o == skip) continue;
      const Object& ob = objs[o];
      for (size_t k = 0; k < ob.pieces.size(); k++) {
        double cd = nrm(A.pos - ob.center[k]) - sa.rbound - ob.pieces[k].rbound;
        if (cd > best) continue;
        Posed B{&ob.pieces[k], ob.pos, ob.R};
        int hb = 0;
        double dd = gjk_dist(A, B, &c.hint[ga], &hb);
        if (dd < best) { best = dd; *who = o; }
      }
    }
  }
  return best;
}

static void plan_one(Ctx& c, const std::vector<Object>& objs, const pp_candidate& cd, const double place[3],
                     const double* q_start, pp_plan_result& r) {
  const GModel& g = c.g();
  int nq = g.nq;
  memset(&r, 0, sizeof r);
  r.nq = nq;
  if (cd.object < 0 || cd.object >= (int)objs.size() || nq > PP_MAXQ) {
    r.status = PP_BAD_INPUT;
    snprintf(r.reason, sizeof r.reason, "잘못된 입력 (object %d)", cd.object);
    return;
  }
  auto t0 = clk::now();
  const Object& ob = objs[cd.object];
  V3 tp{cd.pos[0], cd.pos[1], cd.pos[2]};
  V3 pp = tp + (V3{place[0], place[1], place[2]} - ob.pos);  // 같은 잡기 상대 위치로 옮긴다
  V3 app = unit({cd.approach[0], cd.approach[1], cd.approach[2]});
  V3 wid = unit({cd.width_dir[0], cd.width_dir[1], cd.width_dir[2]});
  wid = unit(wid - app * dot(wid, app));
  double open = std::clamp(cd.width / 0.06 * 1.2, 0.2, 1.7), closed = -0.1;
  std::vector<std::vector<double>> wp(PP_NWAYPOINT, std::vector<double>(nq, 0.0));
  if (q_start) for (int i = 0; i < nq; i++) wp[0][i] = q_start[i];
  else { wp[0][1] = -0.8; wp[0][2] = 0.8; }
  struct Goal { V3 p; double grip; };
  Goal goals[7] = {{tp - app * 0.06, open}, {tp, open}, {tp, closed}, {tp + V3{0, 0, 0.06}, closed},
                   {pp + V3{0, 0, 0.06}, closed}, {pp, open}, {pp - app * 0.06, open}};
  r.status = PP_OK;
  for (int k = 0; k < 7; k++) {
    wp[k + 1] = wp[k];
    bool ok = ik(c, wp[k + 1].data(), goals[k].p, app, wid);
    wp[k + 1][5] = goals[k].grip;
    if (!ok && r.status == PP_OK) { r.status = PP_IK_FAIL; r.detail = k + 1; }
  }
  for (int k = 0; k < PP_NWAYPOINT; k++)
    for (int i = 0; i < nq; i++) r.waypoint[k][i] = wp[k][i];
  auto t1 = clk::now();
  // ② 스윕: 구간마다 29 점, 보수적 전진 (간격 > 다음 점들까지의 최대 이동량이면 건너뜀)
  r.min_clearance = 1e9;
  int who_min = -1;
  std::vector<double> q(nq);
  for (int k = 0; k < 7; k++) {
    int n = 29;
    int skip = (k >= 1 && k <= 5) ? cd.object : -1;  // 내리기 ~ 놓기 동안 대상과 닿아도 된다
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
      int who = -2;
      double cl = clearance(c, objs, skip, &who);
      if (cl < r.min_clearance) { r.min_clearance = cl; who_min = who; }
      budget = cl;
    }
  }
  if (r.status == PP_OK && r.min_clearance <= 0) { r.status = PP_COLLISION; r.detail = who_min; }
  auto t2 = clk::now();
  // ③ 롤아웃: 닫기 0.2 s · 들기 0.2 s · 놓기 0.3 s 만 동역학
  int precise[3] = {2, 3, 5};
  double dur[3] = {0.2, 0.2, 0.3};
  reset_state(g, c.w);
  for (int pi = 0; pi < 3; pi++) {
    int k = precise[pi], nseg = (int)(dur[pi] / g.timestep + 0.5);
    for (int i = 0; i < nq; i++) c.w.qpos[i] = wp[k][i], c.w.qvel[i] = 0;
    for (int s = 0; s < nseg; s++) {
      double t = std::min(1.0, (s + 1) / (0.8 * nseg));
      for (int i = 0; i < g.nu; i++) c.w.ctrl[i] = wp[k][i] + (wp[k + 1][i] - wp[k][i]) * t;
      step(g, c.w, c.cap);
    }
    for (int i = 0; i < 5; i++) r.track_error = std::max(r.track_error, std::fabs(c.w.qpos[i] - wp[k + 1][i]));
  }
  if (r.status == PP_OK && r.track_error > 0.05) r.status = PP_TRACKING;
  auto t3 = clk::now();
  r.time_us[0] = ms(t0, t1) * 1e3;
  r.time_us[1] = ms(t1, t2) * 1e3;
  r.time_us[2] = ms(t2, t3) * 1e3;
  switch (r.status) {
    case PP_OK: snprintf(r.reason, sizeof r.reason, "통과 (최소 간격 %.1f mm)", r.min_clearance * 1e3); break;
    case PP_IK_FAIL: snprintf(r.reason, sizeof r.reason, "IK 실패: 경유점 %d", r.detail); break;
    case PP_COLLISION:
      snprintf(r.reason, sizeof r.reason, "충돌: %s (%.1f mm)", r.detail < 0 ? "책상" : objs[r.detail].name.c_str(),
               r.min_clearance * 1e3);
      break;
    case PP_TRACKING: snprintf(r.reason, sizeof r.reason, "추종 오차 %.0f mrad", r.track_error * 1e3); break;
  }
}

}  // namespace

// ------------------------------------------------------------------ C ABI
struct pp_planner {
  Arm arm;
  std::vector<Ctx> ctx;
  std::unique_ptr<Pool> pool;
  std::vector<Object> objs;
};

extern "C" pp_planner* pp_planner_create(const char* robot_xml, int nthread, char* err, int errlen) {
  char e[1000] = "";
  mjModel* m = mj_loadXML(robot_xml, nullptr, e, sizeof e);
  if (!m) {
    if (err) snprintf(err, errlen, "%s", e);
    return nullptr;
  }
  auto* p = new pp_planner;
  try {
    p->arm.m = m;
    m->opt.timestep = std::max(m->opt.timestep, 0.004);  // 롤아웃 dt (implicitfast 에서 안정 확인)
    p->arm.hm = std::make_unique<pp::HostModel>(m);
  } catch (const std::exception& ex) {
    if (err) snprintf(err, errlen, "%s", ex.what());
    mj_deleteModel(m);
    delete p;
    return nullptr;
  }
  Arm& a = p->arm;
  a.shapes.resize(m->ngeom);
  for (int g = 0; g < m->ngeom; g++) {
    int b = m->geom_bodyid[g];
    if ((!m->geom_contype[g] && !m->geom_conaffinity[g]) || b < 1 || m->body_dofnum[m->body_weldid[b]] == 0) continue;
    Shape& s = a.shapes[g];
    s.rbound = m->geom_rbound[g];
    if (m->geom_type[g] == mjGEOM_BOX) {
      const double* h = m->geom_size + 3 * g;
      for (int k = 0; k < 8; k++) s.pts.push_back({k & 1 ? h[0] : -h[0], k & 2 ? h[1] : -h[1], k & 4 ? h[2] : -h[2]});
    } else if (m->geom_type[g] == mjGEOM_MESH) {
      int id = m->geom_dataid[g], ga = m->mesh_graphadr[id];
      const float* vert = m->mesh_vert + 3 * m->mesh_vertadr[id];
      if (ga < 0) continue;
      int nv = m->mesh_graph[ga];
      for (int k = 0; k < nv; k++) {
        int gi = m->mesh_graph[ga + 2 + nv + k];
        s.pts.push_back({vert[3 * gi], vert[3 * gi + 1], vert[3 * gi + 2]});
      }
      s.adj.resize(nv);
      const int* eadr = m->mesh_graph + ga + 2;
      const int* eloc = m->mesh_graph + ga + 2 + 2 * nv;
      for (int k = 0; k < nv; k++)
        for (int q = eadr[k]; eloc[q] >= 0; q++) s.adj[k].push_back(eloc[q]);
    } else continue;
    a.arm_geoms.push_back(g);
  }
  a.site = mj_name2id(m, mjOBJ_SITE, "gripperframe");
  a.pad1 = mj_name2id(m, mjOBJ_GEOM, "fixed_jaw_pad");
  a.pad2 = mj_name2id(m, mjOBJ_GEOM, "moving_jaw_pad");
  if (a.site < 0 || a.pad1 < 0 || a.pad2 < 0) {
    if (err) snprintf(err, errlen, "gripperframe site / jaw pad geom 이 없음");
    pp_planner_destroy(p);
    return nullptr;
  }
  int nt = nthread > 0 ? nthread : 3;
  p->ctx.reserve(nt);
  for (int k = 0; k < nt; k++) p->ctx.emplace_back(&p->arm);
  for (auto& c : p->ctx) find_axes(c);
  p->pool = std::make_unique<Pool>(nt);
  return p;
}

extern "C" void pp_planner_destroy(pp_planner* p) {
  if (!p) return;
  p->pool.reset();
  p->ctx.clear();
  p->arm.hm.reset();
  if (p->arm.m) mj_deleteModel(p->arm.m);
  delete p;
}

extern "C" void pp_scene_clear(pp_planner* p) { p->objs.clear(); }

extern "C" int pp_scene_add_convex(pp_planner* p, const char* name, const float* verts, const int* piece_nvert,
                                   int npiece, const double pos[3], const double quat[4]) {
  if (npiece <= 0) return -1;
  Object o;
  o.name = name ? name : "obj" + std::to_string(p->objs.size());
  int off = 0;
  for (int k = 0; k < npiece; k++) {
    if (piece_nvert[k] < 1) return -1;
    o.pieces.push_back(make_piece(verts + 3 * off, piece_nvert[k]));
    off += piece_nvert[k];
  }
  o.pos = {pos[0], pos[1], pos[2]};
  for (int i = 0; i < 4; i++) o.quat[i] = quat ? quat[i] : (i == 0);
  normalize4(o.quat);
  o.update();
  p->objs.push_back(std::move(o));
  return (int)p->objs.size() - 1;
}

extern "C" int pp_scene_add_box(pp_planner* p, const char* name, const double half[3], const double pos[3],
                                const double quat[4]) {
  float v[24];
  for (int k = 0; k < 8; k++) {
    v[3 * k] = (float)(k & 1 ? half[0] : -half[0]);
    v[3 * k + 1] = (float)(k & 2 ? half[1] : -half[1]);
    v[3 * k + 2] = (float)(k & 4 ? half[2] : -half[2]);
  }
  int n = 8;
  return pp_scene_add_convex(p, name, v, &n, 1, pos, quat);
}

extern "C" int pp_scene_set_pose(pp_planner* p, int object, const double pos[3], const double quat[4]) {
  if (object < 0 || object >= (int)p->objs.size()) return -1;
  Object& o = p->objs[object];
  o.pos = {pos[0], pos[1], pos[2]};
  if (quat) {
    for (int i = 0; i < 4; i++) o.quat[i] = quat[i];
    normalize4(o.quat);
  }
  o.update();
  return 0;
}

extern "C" int pp_plan(pp_planner* p, const pp_candidate* cand, int n, const double place[3], const double* q_start,
                       pp_plan_result* out) {
  int nt = (int)p->ctx.size();
  for (int base = 0; base < n; base += nt) {
    int cnt = std::min(nt, n - base);
    p->pool->run([&](int k) {
      if (k < cnt) plan_one(p->ctx[k], p->objs, cand[base + k], place, q_start, out[base + k]);
    });
  }
  int best = -1;
  for (int i = 0; i < n; i++)
    if (out[i].status == PP_OK && (best < 0 || out[i].min_clearance > out[best].min_clearance)) best = i;
  return best;
}
