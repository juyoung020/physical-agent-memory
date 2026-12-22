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

// 점 지도 높이 격자: 칸마다 위 면의 z (로봇 기준), NaN = 비었음. 8x8 칸 묶음 최댓값으로 빨리 거른다
struct HeightMap {
  int nx = 0, ny = 0;
  double x0 = 0, y0 = 0, cell = 0.005, zmax = -1e9;
  std::vector<float> h, bmax;  // bmax: 8x8 묶음별 최댓값
  bool valid() const { return nx > 0; }
  int bx() const { return (nx + 7) / 8; }
  void build() {
    bmax.assign((size_t)bx() * ((ny + 7) / 8), -1e9f);
    zmax = -1e9;
    for (int j = 0; j < ny; j++)
      for (int i = 0; i < nx; i++) {
        float v = h[(size_t)j * nx + i];
        if (v != v) continue;
        float& b = bmax[(size_t)(j / 8) * bx() + i / 8];
        b = std::max(b, v);
        zmax = std::max(zmax, (double)v);
      }
  }
  // (x, y) 칸의 높이, 밖이거나 비었으면 NaN
  int index(double x, double y) const {
    int i = (int)std::floor((x - x0) / cell), j = (int)std::floor((y - y0) / cell);
    return (i < 0 || j < 0 || i >= nx || j >= ny) ? -1 : j * nx + i;
  }
  float at(double x, double y) const {
    int i = (int)std::floor((x - x0) / cell), j = (int)std::floor((y - y0) / cell);
    if (i < 0 || j < 0 || i >= nx || j >= ny) return std::nanf("");
    if (bmax[(size_t)(j / 8) * bx() + i / 8] < -1e8f) return std::nanf("");
    return h[(size_t)j * nx + i];
  }
};

// 점 지도에서 뺄 원 (대상 물체가 지도에도 찍혀 있으므로)
struct Mask { double x = 0, y = 0, r = -1; };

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
  std::vector<std::vector<V3>> samples;  // geom 별 점 지도 검사점 (껍질 꼭짓점 + 상자는 면 · 모서리 가운데)
  double desk_z = 0;  // 책상 평면 높이 (로봇 원점 기준)
  double pan_xy[2] = {0, 0};  // 어깨 회전축(shoulder_pan)의 xy: 앞쪽 기울임 방향의 기준
  std::vector<std::pair<double, double>> gap;  // (그리퍼 관절값, 두 패드 안쪽 면 사이 틈) 표, 관절값 오름차순
  // 틈 w 가 되는 그리퍼 관절값 (표를 선형 보간, 범위 밖이면 끝값)
  double grip_for(double w) const {
    if (gap.empty()) return 0;
    for (size_t i = 1; i < gap.size(); i++) {
      double g0 = gap[i - 1].second, g1 = gap[i].second;
      if ((w - g0) * (w - g1) <= 0 && g1 != g0) return gap[i - 1].first + (gap[i].first - gap[i - 1].first) * (w - g0) / (g1 - g0);
    }
    return w < gap.front().second ? gap.front().first : gap.back().first;
  }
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
  const HeightMap* hm = nullptr;  // 점 지도 (없으면 null)
  Mask mask;                      // 지금 검사에서 점 지도에서 뺄 원
  mutable double hm_hit[5] = {0, 0, 0, 0, 0};  // 디버그: 마지막으로 가장 가까웠던 점 지도 칸 x, y, 칸 높이, 검사점 z, 칸 수
  std::vector<uint8_t> ign;  // 점 지도 칸 무시 표시 (시작 자세에서 이미 팔이 들어가 있던 칸: 쉬는 집게 / 받침이 찍힌 것)
  std::vector<int> ign_list;
  void clear_ignored() {
    for (int i : ign_list) ign[i] = 0;
    ign_list.clear();
  }
  int mark_start_ignored(const double* q) {
    clear_ignored();
    kin(q);
    kin_arm();
    return mark_ignored_here();
  }
  // 지금 기구학 자세에서 팔 검사점 아래(옆 칸 포함)에 있는, 검사점보다 2 cm 아래까지 올라온 칸을 무시 표시.
  // 돌려주는 값: 검사점이 실제로 칸 높이 아래에 있는 (겹친) 점 수
  int mark_ignored_here() {
    if (!hm || !hm->valid()) return 0;
    if (ign.size() != hm->h.size()) ign.assign(hm->h.size(), 0);
    int over = 0;
    for (int ga : arm->arm_geoms) {
      const double* R = w.geom_xmat + 9 * ga;
      V3 P{w.geom_xpos[3 * ga], w.geom_xpos[3 * ga + 1], w.geom_xpos[3 * ga + 2]};
      for (const V3& l : arm->samples[ga]) {
        V3 p = V3{R[0] * l.x + R[1] * l.y + R[2] * l.z, R[3] * l.x + R[4] * l.y + R[5] * l.z, R[6] * l.x + R[7] * l.y + R[8] * l.z} + P;
        { float t0 = hm->at(p.x, p.y); if (t0 == t0 && t0 > p.z) over++; }
        for (int dj = -1; dj <= 1; dj++)
          for (int di = -1; di <= 1; di++) {
            int id = hm->index(p.x + di * hm->cell, p.y + dj * hm->cell);
            if (id < 0 || ign[id]) continue;
            float t = hm->h[id];
            if (t == t && t > p.z - 0.02) { ign[id] = 1; ign_list.push_back(id); }
          }
      }
    }
    return over;
  }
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
// 기준점(tcp)의 전역 위치와 위치 Jacobian (3 x nv): 사이트, 또는 두 패드 중심의 가운데
static V3 tcp_point(Ctx& c, int tcp, double* jp, double* tmp) {
  const GModel& g = c.g();
  const Arm& a = *c.arm;
  int nv = g.nv;
  if (tcp == PP_TCP_GRIPPERFRAME) {
    if (jp) jac(g, c.w, jp, nullptr, c.site_pos(), a.m->site_bodyid[a.site]);
    return V3{c.site_pos()[0], c.site_pos()[1], c.site_pos()[2]};
  }
  // 패드마다 접근 축에 가장 가까운 상자 축 방향으로 반치수만큼 나간 면 중심 (= 턱 끝)
  V3 ax = c.axis(c.ax_app, c.sg_app);
  double tips[2][3];
  int pads[2] = {a.pad1, a.pad2};
  for (int s = 0; s < 2; s++) {
    int gp = pads[s];
    kinematics_geom(g, c.w, gp);
    const double* R = c.w.geom_xmat + 9 * gp;
    int bj = 0;
    double bd = 0;
    for (int j = 0; j < 3; j++) {
      double dd = R[j] * ax.x + R[3 + j] * ax.y + R[6 + j] * ax.z;
      if (std::fabs(dd) > std::fabs(bd)) { bd = dd; bj = j; }
    }
    double hlen = a.m->geom_size[3 * gp + bj] * (bd > 0 ? 1 : -1);
    for (int k = 0; k < 3; k++) tips[s][k] = c.w.geom_xpos[3 * gp + k] + R[3 * k + bj] * hlen;
  }
  const double *p1 = tips[0], *p2 = tips[1];
  if (jp) {
    jac(g, c.w, jp, nullptr, p1, a.m->geom_bodyid[a.pad1]);
    jac(g, c.w, tmp, nullptr, p2, a.m->geom_bodyid[a.pad2]);
    for (int k = 0; k < 3 * nv; k++) jp[k] = 0.5 * (jp[k] + tmp[k]);
  }
  return V3{0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1]), 0.5 * (p1[2] + p2[2])};
}

// 감쇠 최소제곱 IK: 기준점 위치 + 접근 축 + 벌림 축 (팔 관절 앞 5개, 그리퍼 관절 q[5] 는 그대로). 남은 오차를 *res 에
// IK 남은 오차: 위치(m)와 방향(rad)
struct IkRes { double pos = 1e9, ori = 1e9; };

// IK 오차 벡터 (위치 m, 방향 0.1 m/rad 가중; posonly 면 방향 0) 와 Jacobian. 수렴하면 -1, 아니면 제곱합
static double ik_err(Ctx& c, const double* q, V3 pos, V3 app, V3 wid, int tcp, bool posonly, double* e, double J[6][5],
                     IkRes* out) {
  const GModel& g = c.g();
  int nv = g.nv;
  double wo = posonly ? 0.0 : 0.1;
  c.kin(q);
  compos(g, c.w);
  V3 sp = tcp_point(c, tcp, nullptr, nullptr);
  V3 ep = pos - sp;
  V3 er = crs(c.axis(c.ax_app, c.sg_app), app) + crs(c.axis(c.ax_wid, c.sg_wid), wid) * 0.5;
  e[0] = ep.x; e[1] = ep.y; e[2] = ep.z; e[3] = er.x * wo; e[4] = er.y * wo; e[5] = er.z * wo;
  out->pos = nrm(ep);
  out->ori = std::asin(std::min(1.0, nrm(er)));
  if (J) {
    double jp[3 * 16], jr[3 * 16], tmp[3 * 16];
    tcp_point(c, tcp, jp, tmp);
    jac(g, c.w, nullptr, jr, c.site_pos(), c.arm->m->site_bodyid[c.arm->site]);
    for (int j = 0; j < 5; j++)
      for (int r = 0; r < 3; r++) { J[r][j] = jp[r * nv + j]; J[3 + r][j] = jr[r * nv + j] * wo; }
  }
  // 수렴: 위치 1 mm, 방향 5 도 (gripper 몸체가 팔 평면에서 약 2.8 도 기울어 있어 수직 접근 + 임의 벌림 축은 정확히 안 된다)
  if (out->pos < 1e-3 && (posonly || out->ori < 0.087)) return -1;
  double s = 0;
  for (int k = 0; k < 6; k++) s += e[k] * e[k];
  return s;
}

// Levenberg-Marquardt 한 번 (관절 한계 안으로 자름). 수렴하면 true
static bool ik_lm(Ctx& c, double* q, V3 pos, V3 app, V3 wid, int tcp, bool posonly, IkRes* res, int iters) {
  const mjModel* m = c.arm->m;
  double e[6], J[6][5], lam = 1e-3;
  double cur = ik_err(c, q, pos, app, wid, tcp, posonly, e, J, res);
  for (int it = 0; it < iters && cur >= 0; it++) {
    double A[5][6];
    for (int a = 0; a < 5; a++) {
      for (int b = 0; b < 5; b++) {
        double v = 0;
        for (int r = 0; r < 6; r++) v += J[r][a] * J[r][b];
        A[a][b] = v + (a == b ? lam * (v + 1e-6) : 0);
      }
      double v = 0;
      for (int r = 0; r < 6; r++) v += J[r][a] * e[r];
      A[a][5] = v;
    }
    for (int k = 0; k < 5; k++)
      for (int r = k + 1; r < 5; r++) {
        double f = A[r][k] / A[k][k];
        for (int s = k; s < 6; s++) A[r][s] -= f * A[k][s];
      }
    double dq[5];
    for (int k = 4; k >= 0; k--) {
      double v = A[k][5];
      for (int s = k + 1; s < 5; s++) v -= A[k][s] * dq[s];
      dq[k] = v / A[k][k];
    }
    double qn[PP_MAXQ];
    for (int j = 0; j < c.g().nq; j++) qn[j] = q[j];
    for (int j = 0; j < 5; j++) qn[j] = std::clamp(q[j] + dq[j], m->jnt_range[2 * j], m->jnt_range[2 * j + 1]);
    double en[6], Jn[6][5];
    IkRes rn;
    double nw = ik_err(c, qn, pos, app, wid, tcp, posonly, en, Jn, &rn);
    if (nw < 0 || nw < cur) {
      for (int j = 0; j < 5; j++) q[j] = qn[j];
      for (int r = 0; r < 6; r++) e[r] = en[r];
      memcpy(J, Jn, sizeof Jn);
      *res = rn;
      cur = nw;
      lam = std::max(lam * 0.3, 1e-7);
    } else {
      lam *= 5;
      if (lam > 1e6) break;
    }
  }
  return cur < 0;
}

// IK: 앞 경유점에서 시작, 안 되면 여러 시작 자세(물체 쪽으로 돌린 팔 굽힘 몇 가지)에서 다시.
// posonly: 위치만 (닿는 거리 판정용)
static bool ik(Ctx& c, double* q, V3 pos, V3 app, V3 wid, int tcp, IkRes* res = nullptr, int iters = 80,
               bool posonly = false) {
  IkRes r0;
  if (!res) res = &r0;
  int nq = c.g().nq;
  std::vector<double> q0(q, q + nq), best(q, q + nq);
  if (ik_lm(c, q, pos, app, wid, tcp, posonly, res, iters)) return true;
  IkRes bres = *res;
  best.assign(q, q + nq);
  const double seeds[][3] = {{-0.5, 0.8, 0.9}, {0.0, 0.3, 1.2}, {-1.0, 1.3, 0.5}, {0.3, -0.3, 1.5}, {0.6, -0.8, 1.2}};
  double pan = std::atan2(pos.y, pos.x);
  for (auto& s : seeds) {
    std::vector<double> qs = q0;
    qs[0] = pan; qs[1] = s[0]; qs[2] = s[1]; qs[3] = s[2]; qs[4] = 0;
    if (ik_lm(c, qs.data(), pos, app, wid, tcp, posonly, res, iters)) {
      std::copy(qs.begin(), qs.end(), q);
      return true;
    }
    if (res->pos + 0.1 * res->ori < bres.pos + 0.1 * bres.ori) { bres = *res; best = qs; }
  }
  if (const char* ns = getenv("PP_IK_SEEDS")) {  // 실험: 무작위 시작 자세
    static unsigned seed = 1;
    const mjModel* m = c.arm->m;
    for (int t = 0; t < atoi(ns); t++) {
      std::vector<double> qs = q0;
      for (int j = 0; j < 5; j++) {
        seed = seed * 1664525u + 1013904223u;
        double u = (seed >> 8) / 16777216.0;
        qs[j] = m->jnt_range[2 * j] + u * (m->jnt_range[2 * j + 1] - m->jnt_range[2 * j]);
      }
      if (ik_lm(c, qs.data(), pos, app, wid, tcp, posonly, res, iters)) {
        std::copy(qs.begin(), qs.end(), q);
        return true;
      }
      if (res->pos + 0.1 * res->ori < bres.pos + 0.1 * bres.ori) { bres = *res; best = qs; }
    }
  }
  std::copy(best.begin(), best.end(), q);
  *res = bres;
  return false;
}
// 한 자세의 최소 간격: 팔 충돌 geom ↔ (책상 z=0, 물체 조각). skip: 이 물체는 뺀다. who: 가장 가까운 것 (-1 책상)
// 팔 geom 하나와 점 지도 사이 간격 (검사점 z - 그 칸 높이 의 최솟값). 하한이 이미 best 보다 크면 best
static double hm_dist(const Ctx& c, int ga, const Posed& A, double rb, double best) {
  const HeightMap& hm = *c.hm;
  if (A.pos.z - rb - hm.zmax >= best) return best;
  // 경계 구가 덮는 8x8 칸 묶음들의 최댓값으로 한 번 더 거른다
  {
    double bs = hm.cell * 8, lmax = -1e9;
    int bi0 = (int)std::floor((A.pos.x - rb - hm.x0) / bs), bi1 = (int)std::floor((A.pos.x + rb - hm.x0) / bs);
    int bj0 = (int)std::floor((A.pos.y - rb - hm.y0) / bs), bj1 = (int)std::floor((A.pos.y + rb - hm.y0) / bs);
    int nbx = hm.bx(), nby = (hm.ny + 7) / 8;
    for (int bj = std::max(bj0, 0); bj <= std::min(bj1, nby - 1); bj++)
      for (int bi = std::max(bi0, 0); bi <= std::min(bi1, nbx - 1); bi++) lmax = std::max(lmax, (double)hm.bmax[(size_t)bj * nbx + bi]);
    if (A.pos.z - rb - lmax >= best) return best;
  }
  const double* R = A.R;
  for (const V3& l : c.arm->samples[ga]) {
    V3 p = V3{R[0] * l.x + R[1] * l.y + R[2] * l.z, R[3] * l.x + R[4] * l.y + R[5] * l.z, R[6] * l.x + R[7] * l.y + R[8] * l.z} + A.pos;
    if (p.z - hm.zmax >= best) continue;
    if (c.mask.r > 0 && std::hypot(p.x - c.mask.x, p.y - c.mask.y) < c.mask.r) continue;
    int id = hm.index(p.x, p.y);
    if (id >= 0 && !c.ign.empty() && c.ign[id]) continue;
    float t = hm.at(p.x, p.y);
    if (t == t && p.z - t < best) {
      best = p.z - t;
      c.hm_hit[0] = p.x; c.hm_hit[1] = p.y; c.hm_hit[2] = t; c.hm_hit[3] = p.z;
    }
  }
  return best;
}

// skip2 · off: 더 뺄 물체 (off[o] != 0), pad_allow: 두 턱 패드는 책상 아래로 이만큼 들어가도 된다 (쥐기 · 놓기에서 패드가 책상을 스침)
static double clearance(Ctx& c, const std::vector<Object>& objs, int skip, int* who, int* arm_who = nullptr, int skip2 = -1,
                        double pad_allow = 0, const char* off = nullptr) {
  const Arm& arm = *c.arm;
  const double* X = c.w.geom_xpos;
  const double* R = c.w.geom_xmat;
  double best = 1e9;
  for (int ga : arm.arm_geoms) {
    const Shape& sa = arm.shapes[ga];
    Posed A{&sa, {X[3 * ga], X[3 * ga + 1], X[3 * ga + 2]}, R + 9 * ga};
    double dz = arm.desk_z - ((ga == arm.pad1 || ga == arm.pad2) ? pad_allow : 0);
    if (A.pos.z - sa.rbound - dz < best) {
      V3 s = support(A, V3{0, 0, -1}, &c.hint[ga]);
      if (s.z - dz < best) { best = s.z - dz; *who = -1; if (arm_who) *arm_who = ga; }
    }
    for (int o = 0; o < (int)objs.size(); o++) {
      if (o == skip || o == skip2 || (off && off[o])) continue;
      const Object& ob = objs[o];
      for (size_t k = 0; k < ob.pieces.size(); k++) {
        double cd = nrm(A.pos - ob.center[k]) - sa.rbound - ob.pieces[k].rbound;
        if (cd > best) continue;
        Posed B{&ob.pieces[k], ob.pos, ob.R};
        int hb = 0;
        double dd = gjk_dist(A, B, &c.hint[ga], &hb);
        if (dd < best) { best = dd; *who = o; if (arm_who) *arm_who = ga; }
      }
    }
    if (c.hm && c.hm->valid()) {
      double d = hm_dist(c, ga, A, sa.rbound, best);
      if (d < best) { best = d; *who = -2; if (arm_who) *arm_who = ga; }
    }
  }
  return best;
}

// 물체의 바닥 원 (점 지도에서 뺄 범위): 조각 경계 구를 다 덮는 원 + 1 cm
static Mask obj_mask(const Object& ob) {
  Mask m{ob.pos.x, ob.pos.y, 0};
  for (size_t k = 0; k < ob.pieces.size(); k++)
    m.r = std::max(m.r, std::hypot(ob.center[k].x - ob.pos.x, ob.center[k].y - ob.pos.y) + ob.pieces[k].rbound);
  m.r += 0.01;
  return m;
}

// 물체를 (pos, R) 에 놓았을 때 다른 물체 · 점 지도와 겹치는가. 겹치면 그 물체 번호(-2 = 점 지도), 아니면 -100
static int place_blocked(const Ctx& c, const std::vector<Object>& objs, int self, const Object& ob, V3 pos, const double* R) {
  // 처음 자리에서 이미 겹쳐 있던 물체(기억 상자끼리 겹침)는 뺀다
  auto overlap0 = [&](int o) {
    for (size_t k = 0; k < ob.pieces.size(); k++)
      for (size_t j = 0; j < objs[o].pieces.size(); j++) {
        Posed A{&ob.pieces[k], ob.pos, ob.R}, B{&objs[o].pieces[j], objs[o].pos, objs[o].R};
        int ha = 0, hb = 0;
        if (gjk_dist(A, B, &ha, &hb) <= 0) return true;
      }
    return false;
  };
  for (size_t k = 0; k < ob.pieces.size(); k++) {
    Posed A{&ob.pieces[k], pos, R};
    for (int o = 0; o < (int)objs.size(); o++) {
      if (o == self) continue;
      for (size_t j = 0; j < objs[o].pieces.size(); j++) {
        Posed B{&objs[o].pieces[j], objs[o].pos, objs[o].R};
        int ha = 0, hb = 0;
        if (gjk_dist(A, B, &ha, &hb) <= 0 && !overlap0(o)) return o;
      }
    }
    if (c.hm && c.hm->valid()) {
      // 조각이 덮는 칸들: 칸 중심을 조각 좌표로 옮겨 조각의 지역 상자(xy) 안이면, 그 칸 높이가 조각 바닥 + 3 mm 위면 막힘
      const HeightMap& hm = *c.hm;
      double lo[3] = {1e9, 1e9, 1e9}, hi[3] = {-1e9, -1e9, -1e9}, wlo[2] = {1e9, 1e9}, whi[2] = {-1e9, -1e9}, zb = 1e9;
      for (const V3& l : ob.pieces[k].pts) {
        double lv[3] = {l.x, l.y, l.z};
        for (int a = 0; a < 3; a++) { lo[a] = std::min(lo[a], lv[a]); hi[a] = std::max(hi[a], lv[a]); }
        V3 p = V3{R[0] * l.x + R[1] * l.y + R[2] * l.z, R[3] * l.x + R[4] * l.y + R[5] * l.z, R[6] * l.x + R[7] * l.y + R[8] * l.z} + pos;
        wlo[0] = std::min(wlo[0], p.x); whi[0] = std::max(whi[0], p.x);
        wlo[1] = std::min(wlo[1], p.y); whi[1] = std::max(whi[1], p.y);
        zb = std::min(zb, p.z);
      }
      int i0 = std::max(0, (int)std::floor((wlo[0] - hm.x0) / hm.cell)), i1 = std::min(hm.nx - 1, (int)std::floor((whi[0] - hm.x0) / hm.cell));
      int j0 = std::max(0, (int)std::floor((wlo[1] - hm.y0) / hm.cell)), j1 = std::min(hm.ny - 1, (int)std::floor((whi[1] - hm.y0) / hm.cell));
      for (int j = j0; j <= j1; j++)
        for (int i = i0; i <= i1; i++) {
          float t = hm.h[(size_t)j * hm.nx + i];
          if (!(t > zb + 0.003)) continue;
          if (!c.ign.empty() && c.ign[(size_t)j * hm.nx + i]) continue;
          double cx = hm.x0 + (i + 0.5) * hm.cell, cy = hm.y0 + (j + 0.5) * hm.cell;
          if (c.mask.r > 0 && std::hypot(cx - c.mask.x, cy - c.mask.y) < c.mask.r) continue;
          double dx = cx - pos.x, dy = cy - pos.y, dz = t - pos.z;
          double lx = R[0] * dx + R[3] * dy + R[6] * dz, ly = R[1] * dx + R[4] * dy + R[7] * dz;
          if (lx >= lo[0] && lx <= hi[0] && ly >= lo[1] && ly <= hi[1]) return -2;
        }
    }
  }
  return -100;
}

static void plan_one(Ctx& c, const std::vector<Object>& objs, const pp_candidate& cd, const double place[3],
                     const double* q_start, pp_plan_result& r) {
  const GModel& g = c.g();
  int nq = g.nq;
  memset(&r, 0, sizeof r);
  for (double& v : r.object_end) v = std::nan("");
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
  // 벌림: width (패드 안쪽 틈), 닫음: width - 18 mm 까지 (패드 틈 표에서; PAM 의 open = 접촉 폭 + 약 15 mm)
  double open = c.arm->grip_for(cd.width), closed = c.arm->grip_for(std::max(cd.width - 0.018, 0.0));
  std::vector<std::vector<double>> wp(PP_NWAYPOINT, std::vector<double>(nq, 0.0));
  if (q_start) for (int i = 0; i < nq; i++) wp[0][i] = q_start[i];
  else { wp[0][1] = -0.8; wp[0][2] = 0.8; }
  struct Goal { V3 p; double grip; };
  Goal goals[7] = {{tp - app * 0.06, open}, {tp, open}, {tp, closed}, {tp + V3{0, 0, 0.06}, closed},
                   {pp + V3{0, 0, 0.06}, closed}, {pp, open}, {pp - app * 0.06, open}};
  r.status = PP_OK;
  for (int i = 0; i < 3; i++) r.approach_used[i] = (&app.x)[i];
  r.reach = std::hypot(tp.x, tp.y);
  for (int k = 0; k < 7; k++) {
    wp[k + 1] = wp[k];
    // 기준점(턱 끝 가운데)은 그리퍼 각에 따라 움직인다: 모든 경유점을 벌린 각에서 풀어, 닫기 · 놓기에서 팔이 그대로 있게
    wp[k + 1][5] = open;
    IkRes res;
    bool ok = ik(c, wp[k + 1].data(), goals[k].p, app, wid, cd.tcp, &res);
    // 내리기 · 닫기 · 놓기: 가장 낮은 팔 지점이 책상 위 1 mm 아래면 접근 반대로 들어 올려 다시 (얇은 물체)
    if (ok && (k == 1 || k == 2 || k == 5)) {
      for (int pass = 0; pass < 3; pass++) {
        // 벌린 각과 닫은 각 둘 다 (닫는 턱이 원호로 내려간다)
        double low = 1e9;
        std::vector<double> qg = wp[k + 1];
        for (double gq : {open, closed}) {
          qg[5] = gq;
          c.kin(qg.data());
          c.kin_arm();
          for (int ga : c.arm->arm_geoms) {
            Posed A{&c.arm->shapes[ga], {c.w.geom_xpos[3 * ga], c.w.geom_xpos[3 * ga + 1], c.w.geom_xpos[3 * ga + 2]}, c.w.geom_xmat + 9 * ga};
            low = std::min(low, support(A, V3{0, 0, -1}, &c.hint[ga]).z - c.arm->desk_z);
          }
        }
        if (low >= 0.001) break;
        double up = (0.001 - low) / std::max(-app.z, 0.3);
        for (int j = k; j < 7 && (j == k || (k == 1 && j == 2)); j++) goals[j].p = goals[j].p - app * up;
        if (k == 1) goals[3].p = goals[3].p - app * up;
        ok = ik(c, wp[k + 1].data(), goals[k].p, app, wid, cd.tcp, &res);
        r.grasp_raise += up;
      }
    }
    wp[k + 1][5] = goals[k].grip;
    // 쥔 뒤(닫기)에는 실제로 이룬 접근 · 벌림 축을 이후 목표로: 허용 오차(5 도) 안에서 손목이 돌아 물체가 돌지 않게
    if (ok && k == 2) {
      std::vector<double> qo = wp[k + 1];
      qo[5] = open;
      c.kin(qo.data());
      app = c.axis(c.ax_app, c.sg_app);
      V3 aw = c.axis(c.ax_wid, c.sg_wid);
      wid = dot(aw, wid) >= 0 ? aw : aw * -1;
    }
    if (!ok) {
      // 위치만 풀어 본다: 그래도 안 되면 닿지 않는 것, 되면 그 방향으로만 안 되는 것
      std::vector<double> qp = wp[k + 1];
      IkRes rp;
      bool reach = ik(c, qp.data(), goals[k].p, app, wid, cd.tcp, &rp, 80, true);
      r.status = reach ? PP_IK_FAIL : PP_UNREACHABLE;
      r.detail = k + 1;
      r.ik_pos_err = res.pos;
      r.ik_ori_err = res.ori;
      for (int j = k + 1; j < PP_NWAYPOINT; j++) wp[j] = wp[k + 1];
      break;
    }
  }
  for (int k = 0; k < PP_NWAYPOINT; k++)
    for (int i = 0; i < nq; i++) r.waypoint[k][i] = wp[k][i];
  auto t1 = clk::now();
  if (r.status != PP_OK) {
    r.time_us[0] = ms(t0, t1) * 1e3;
    if (r.status == PP_UNREACHABLE)
      snprintf(r.reason, sizeof r.reason, "닿지 않음: 경유점 %d (수평 거리 %.0f mm, 위치 오차 %.1f mm)", r.detail, r.reach * 1e3,
               r.ik_pos_err * 1e3);
    else
      snprintf(r.reason, sizeof r.reason, "IK 실패: 경유점 %d (위치 %.1f mm, 방향 %.1f 도 남음)", r.detail, r.ik_pos_err * 1e3,
               r.ik_ori_err * 57.2958);
    return;
  }
  // 시작 자세에서 이미 팔이 들어가 있던 점 지도 칸 (쉬는 집게 · 받침이 찍힌 것) 은 빼고, 구간 0 에서 팔이 그 덩어리를
  // 빠져나올 때까지 지나는 칸도 뺀다
  bool escaping = c.mark_start_ignored(wp[0].data()) > 0;
  if (getenv("PP_DEBUG")) fprintf(stderr, "  시작 자세에서 겹친 점 지도 칸 %zu 개 무시\n", c.ign_list.size());
  // ② 스윕: 구간마다 29 점, 보수적 전진 (간격 > 다음 점들까지의 최대 이동량이면 건너뜀)
  r.min_clearance = 1e9;
  int who_min = -1;
  std::vector<double> q(nq);
  for (int k = 0; k < 7; k++) {
    int n = 29;
    int skip = (k >= 1 && k <= 5) ? cd.object : -1;  // 내리기 ~ 놓기 동안 대상과 닿아도 된다
    c.mask = k >= 1 ? obj_mask(ob) : Mask{};  // 내리기부터: 점 지도에 찍힌 대상 자리는 뺀다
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
      if (escaping) escaping = k == 0 && c.mark_ignored_here() > 0;
      int who = -2, aw = -1;
      double cl = clearance(c, objs, skip, &who, &aw);
      if (cl < r.min_clearance) { r.min_clearance = cl; who_min = who; }
      if (cl <= 0 && getenv("PP_DEBUG"))
      {
        const char* gn = mj_id2name(c.arm->m, mjOBJ_GEOM, aw) ? mj_id2name(c.arm->m, mjOBJ_GEOM, aw) : "";
        const double* gp = c.w.geom_xpos + 3 * (aw < 0 ? 0 : aw);
        fprintf(stderr, "  [구간 %d 점 %d] 팔 geom %d (%s, 중심 %.3f %.3f %.3f) 이 %s 와 %.1f mm", k, s, aw, gn, gp[0], gp[1], gp[2],
                who == -1 ? "책상" : who == -2 ? "점 지도" : objs[who].name.c_str(), cl * 1e3);
        if (who == -2)
          fprintf(stderr, " — 칸 (%.3f, %.3f) 높이 %.3f, 검사점 z %.3f, 대상 빼는 원 (%.3f, %.3f) r %.3f", c.hm_hit[0], c.hm_hit[1],
                  c.hm_hit[2], c.hm_hit[3], c.mask.x, c.mask.y, c.mask.r);
        if (who == -1) fprintf(stderr, " (책상 z %.3f)", c.arm->desk_z);
        fprintf(stderr, "\n");
      }
      budget = escaping ? 0 : cl;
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
  if (r.status == PP_OK) {
    // 물체 끝 자세 (기구학 추정): T_end = T_grip(놓기) T_grip(닫기)^-1 T_obj
    int gb = c.arm->m->site_bodyid[c.arm->site];
    double pc[3], Rc[9], pe[3], Re[9];
    c.kin(wp[3].data());
    for (int i = 0; i < 3; i++) pc[i] = c.w.xpos[3 * gb + i];
    for (int i = 0; i < 9; i++) Rc[i] = c.w.xmat[9 * gb + i];
    c.kin(wp[6].data());
    for (int i = 0; i < 3; i++) pe[i] = c.w.xpos[3 * gb + i];
    for (int i = 0; i < 9; i++) Re[i] = c.w.xmat[9 * gb + i];
    double d[3] = {ob.pos.x - pc[0], ob.pos.y - pc[1], ob.pos.z - pc[2]}, l[3], M[9], Ro[9];
    for (int i = 0; i < 3; i++) l[i] = Rc[i] * d[0] + Rc[3 + i] * d[1] + Rc[6 + i] * d[2];  // Rc' d
    for (int i = 0; i < 3; i++) r.object_end[i] = pe[i] + Re[3 * i] * l[0] + Re[3 * i + 1] * l[1] + Re[3 * i + 2] * l[2];
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++) M[3 * i + j] = Re[3 * i] * Rc[3 * j] + Re[3 * i + 1] * Rc[3 * j + 1] + Re[3 * i + 2] * Rc[3 * j + 2];
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++) Ro[3 * i + j] = M[3 * i] * ob.R[j] + M[3 * i + 1] * ob.R[3 + j] + M[3 * i + 2] * ob.R[6 + j];
    r.object_end[3] = std::atan2(Ro[3], Ro[0]);
    // 놓을 자리: 놓인 물체가 다른 물체나 점 지도(대상 원래 자리는 빼고)와 겹치면 막힘
    V3 pend{r.object_end[0], r.object_end[1], r.object_end[2]};
    c.mask = obj_mask(ob);
    int blk = place_blocked(c, objs, cd.object, ob, pend, Ro);
    if (getenv("PP_DEBUG")) fprintf(stderr, "  놓을 자리 (%.3f %.3f %.3f) 검사 %d, 점 지도 %d, 그 칸 %.3f\n", pend.x, pend.y, pend.z, blk, c.hm && c.hm->valid(), c.hm ? c.hm->at(pend.x, pend.y) : -1.0f);
    if (blk != -100) {
      r.status = PP_COLLISION;
      r.detail = blk;
      for (double& v : r.object_end) v = std::nan("");
    }
  }
  auto t3 = clk::now();
  r.time_us[0] = ms(t0, t1) * 1e3;
  r.time_us[1] = ms(t1, t2) * 1e3;
  r.time_us[2] = ms(t2, t3) * 1e3;
  switch (r.status) {
    case PP_OK: snprintf(r.reason, sizeof r.reason, "통과 (최소 간격 %.1f mm)", r.min_clearance * 1e3); break;
    case PP_COLLISION: {
      const char* nm = r.detail == -1 ? "책상" : r.detail == -2 ? "점 지도" : objs[r.detail].name.c_str();
      if (r.min_clearance > 0) snprintf(r.reason, sizeof r.reason, "놓을 자리 막힘: %s", nm);
      else snprintf(r.reason, sizeof r.reason, "충돌: %s (%.1f mm)", nm, r.min_clearance * 1e3);
      break;
    }
    case PP_TRACKING: snprintf(r.reason, sizeof r.reason, "추종 오차 %.0f mrad", r.track_error * 1e3); break;
  }
}

// 판정 순위 (작을수록 성공에 가깝다)
static int rank(int s) {
  switch (s) {
    case PP_OK: return 0;
    case PP_COLLISION: case PP_TRACKING: return 1;
    case PP_IK_FAIL: return 2;
    case PP_UNREACHABLE: return 3;
  }
  return 4;
}

// 수직에 가까운 접근이 실패하면 앞쪽(로봇 → 물체 방향)으로 기울인 접근을 차례로
static void plan_tilted(Ctx& c, const std::vector<Object>& objs, const pp_candidate& cd, const double place[3],
                        const double* q_start, const std::vector<double>& tilts, pp_plan_result& r) {
  plan_one(c, objs, cd, place, q_start, r);
  r.tilt_deg = 0;
  V3 app = unit({cd.approach[0], cd.approach[1], cd.approach[2]});
  if (r.status == PP_OK || r.status == PP_BAD_INPUT || app.z > -0.9) return;
  V3 radial = unit({cd.pos[0] - c.arm->pan_xy[0], cd.pos[1] - c.arm->pan_xy[1], 0});
  double t0[3] = {r.time_us[0], r.time_us[1], r.time_us[2]};
  pp_plan_result best = r, tr;
  for (double deg : tilts) {
    double a = deg * M_PI / 180;
    pp_candidate c2 = cd;
    V3 na = V3{0, 0, -1} * std::cos(a) + radial * std::sin(a);
    c2.approach[0] = na.x; c2.approach[1] = na.y; c2.approach[2] = na.z;
    plan_one(c, objs, c2, place, q_start, tr);
    tr.tilt_deg = deg;
    if (getenv("PP_DEBUG")) fprintf(stderr, "  기울임 %.0f: %s\n", deg, tr.reason);
    for (int k = 0; k < 3; k++) t0[k] += tr.time_us[k];
    if (rank(tr.status) < rank(best.status)) best = tr;
    if (tr.status == PP_OK) break;
  }
  r = best;
  for (int k = 0; k < 3; k++) r.time_us[k] = t0[k];  // 시도한 기울임 모두의 시간
}

// 밀기 한 번 (설명은 plan.h pp_push)
static void push_one(Ctx& c, const std::vector<Object>& objs, int oi, V3 s, V3 gl, const double* q_start,
                     pp_push_result& r, double tilt = 0) {
  auto t0 = clk::now();
  const GModel& g = c.g();
  int nq = g.nq;
  memset(&r, 0, sizeof r);
  r.nq = nq;
  for (double& v : r.object_end) v = std::nan("");
  if (oi < 0 || oi >= (int)objs.size() || nq > PP_MAXQ) {
    r.status = PP_BAD_INPUT;
    snprintf(r.reason, sizeof r.reason, "잘못된 입력");
    return;
  }
  const Object& ob = objs[oi];
  V3 dir = gl - s;
  dir.z = 0;
  double len = nrm(dir);
  dir = len > 0 ? dir * (1 / len) : V3{1, 0, 0};
  // 집게: 아래 방향에서 어깨 회전축 → 시작점 쪽으로 tilt 만큼 기울임, 벌림 축은 미는 방향과 접근에 수직
  V3 radial = unit({s.x - c.arm->pan_xy[0], s.y - c.arm->pan_xy[1], 0});
  double ta = tilt * M_PI / 180;
  V3 app = V3{0, 0, -1} * std::cos(ta) + radial * std::sin(ta);
  V3 wid = unit(crs(app, dir));
  r.tilt_deg = tilt;
  const double closed = c.arm->grip_for(0.0);
  // 경로 점: 위 6 cm → 시작 (1 cm 마다), 시작 → 목표 (1 cm 마다), 목표 → 위 6 cm
  std::vector<V3> pts;
  std::vector<double> push_t;  // 밀기 진행 거리 (물체 이동), 내려오기 · 올라가기는 0 · len
  for (int i = 0; i <= 6; i++) { pts.push_back(s + V3{0, 0, 0.06 - 0.01 * i}); push_t.push_back(0); }
  int n = std::max(1, (int)std::ceil(len / 0.01));
  for (int i = 1; i <= n; i++) { pts.push_back(s + dir * (len * i / n)); push_t.push_back(len * i / n); }
  for (int i = 1; i <= 6; i++) { pts.push_back(gl + V3{0, 0, 0.01 * i}); push_t.push_back(len); }
  if ((int)pts.size() > PP_MAXPUSH) {
    r.status = PP_BAD_INPUT;
    snprintf(r.reason, sizeof r.reason, "경로가 너무 김 (%zu 점 > %d)", pts.size(), PP_MAXPUSH);
    return;
  }
  std::vector<double> q(nq, 0.0);
  if (q_start) for (int i = 0; i < nq; i++) q[i] = q_start[i];
  else { q[1] = -0.8; q[2] = 0.8; }
  r.min_clearance = 1e9;
  Mask m0 = obj_mask(ob);
  c.clear_ignored();  // 밀기 경로는 시작 자세에서 출발하지 않으므로 무시 칸 없음
  for (size_t k = 0; k < pts.size(); k++) {
    q[5] = closed;
    IkRes res;
    if (!ik(c, q.data(), pts[k], app, wid, PP_TCP_CONTACT_CENTER, &res)) {
      std::vector<double> qp = q;
      IkRes rp;
      bool reach = ik(c, qp.data(), pts[k], app, wid, PP_TCP_CONTACT_CENTER, &rp, 80, true);
      r.status = reach ? PP_IK_FAIL : PP_UNREACHABLE;
      r.detail = (int)k;
      snprintf(r.reason, sizeof r.reason, "%s: 경로 점 %zu (위치 %.1f mm, 방향 %.1f 도)", reach ? "IK 실패" : "닿지 않음", k,
               res.pos * 1e3, res.ori * 57.2958);
      break;
    }
    for (int i = 0; i < nq; i++) r.path[k][i] = q[i];
    r.npath = (int)k + 1;
    // 팔: 밀리는 물체는 빼고 (닿아서 민다), 점 지도는 물체 원래 자리 빼고
    c.kin(q.data());
    c.kin_arm();
    c.mask = m0;
    int who = -2;
    double cl = clearance(c, objs, oi, &who);
    if (cl < r.min_clearance) r.min_clearance = cl;
    if (cl <= 0) {
      r.status = PP_COLLISION;
      r.detail = who;
      snprintf(r.reason, sizeof r.reason, "팔 충돌: %s (경로 점 %zu)", who == -1 ? "책상" : who == -2 ? "점 지도" : objs[who].name.c_str(), k);
      break;
    }
    // 밀리는 물체: 평행 이동한 자리에서 다른 물체 · 점 지도와
    if (push_t[k] > 0) {
      V3 pos = ob.pos + dir * push_t[k];
      int b = place_blocked(c, objs, oi, ob, pos, ob.R);
      if (b != -100) {
        r.status = PP_COLLISION;
        r.detail = b;
        snprintf(r.reason, sizeof r.reason, "밀리는 물체가 %s 에 닿음 (%.0f mm 밀었을 때)", b == -2 ? "점 지도" : objs[b].name.c_str(), push_t[k] * 1e3);
        break;
      }
    }
  }
  if (r.status == PP_OK) {
    V3 e = ob.pos + dir * len;
    r.object_end[0] = e.x; r.object_end[1] = e.y; r.object_end[2] = e.z;
    r.object_end[3] = std::atan2(ob.R[3], ob.R[0]);
    snprintf(r.reason, sizeof r.reason, "통과 (%.0f mm 밀기, 최소 간격 %.1f mm)", len * 1e3, r.min_clearance * 1e3);
  }
  r.time_us = ms(t0, clk::now()) * 1e3;
}

// 지금 기구학 자세에서 팔 ↔ 물체 하나의 최소 간격
static double obj_clearance(Ctx& c, const Object& ob) {
  double best = 1e9;
  for (int ga : c.arm->arm_geoms) {
    const Shape& sa = c.arm->shapes[ga];
    Posed A{&sa, {c.w.geom_xpos[3 * ga], c.w.geom_xpos[3 * ga + 1], c.w.geom_xpos[3 * ga + 2]}, c.w.geom_xmat + 9 * ga};
    for (size_t k = 0; k < ob.pieces.size(); k++) {
      if (nrm(A.pos - ob.center[k]) - sa.rbound - ob.pieces[k].rbound > best) continue;
      Posed B{&ob.pieces[k], ob.pos, ob.R};
      int hb = 0;
      best = std::min(best, gjk_dist(A, B, &c.hint[ga], &hb));
    }
  }
  return best;
}

// 집게에 들린 물체 ↔ 다른 물체 최소 간격. Rr · pr: 집게 몸체 틀에서 본 물체 자세, skip · skip2 · off: 뺄 물체. who: 가장 가까운 물체
static double carried_clearance(Ctx& c, const std::vector<Object>& objs, int self, const double* Rr, V3 pr, int skip,
                                int skip2, const char* off, int* who) {
  int gb = c.arm->m->site_bodyid[c.arm->site];
  const double* Rg = c.w.xmat + 9 * gb;
  V3 pg{c.w.xpos[3 * gb], c.w.xpos[3 * gb + 1], c.w.xpos[3 * gb + 2]};
  double R[9];
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) R[3 * i + j] = Rg[3 * i] * Rr[j] + Rg[3 * i + 1] * Rr[3 + j] + Rg[3 * i + 2] * Rr[6 + j];
  V3 pos = pg + V3{Rg[0] * pr.x + Rg[1] * pr.y + Rg[2] * pr.z, Rg[3] * pr.x + Rg[4] * pr.y + Rg[5] * pr.z, Rg[6] * pr.x + Rg[7] * pr.y + Rg[8] * pr.z};
  const Object& ob = objs[self];
  double best = 1e9;
  for (size_t k = 0; k < ob.pieces.size(); k++) {
    // 조각 경계 구 중심: 물체 틀로 되돌려 새 자세로
    V3 d = ob.center[k] - ob.pos;
    V3 l{ob.R[0] * d.x + ob.R[3] * d.y + ob.R[6] * d.z, ob.R[1] * d.x + ob.R[4] * d.y + ob.R[7] * d.z, ob.R[2] * d.x + ob.R[5] * d.y + ob.R[8] * d.z};
    V3 ck = pos + V3{R[0] * l.x + R[1] * l.y + R[2] * l.z, R[3] * l.x + R[4] * l.y + R[5] * l.z, R[6] * l.x + R[7] * l.y + R[8] * l.z};
    Posed A{&ob.pieces[k], pos, R};
    for (int o = 0; o < (int)objs.size(); o++) {
      if (o == self || o == skip || o == skip2 || (off && off[o])) continue;
      for (size_t j = 0; j < objs[o].pieces.size(); j++) {
        if (nrm(ck - objs[o].center[j]) - ob.pieces[k].rbound - objs[o].pieces[j].rbound > best) continue;
        Posed B{&objs[o].pieces[j], objs[o].pos, objs[o].R};
        int ha = 0, hb = 0;
        double dd = gjk_dist(A, B, &ha, &hb);
        if (dd < best) { best = dd; *who = o; }
      }
    }
  }
  return best;
}

// 임의 관절 경로 스윕 (설명은 plan.h pp_sweep): plan_one ② 과 같은 29 점 · 보수적 전진 · GJK
static void sweep_one(Ctx& c, const std::vector<Object>& objs, const pp_path& P, pp_sweep_result& r) {
  auto t0 = clk::now();
  memset(&r, 0, sizeof r);
  r.min_clearance = 1e9;
  r.who = -3;
  r.segment = -1;
  int nq = c.g().nq;
  // 숫자가 아닌 값은 거리 비교가 모두 거짓이라 "닿지 않음"으로 나온다
  if (P.n < 1 || !P.q || nq > PP_MAXQ || !std::all_of(P.q, P.q + (size_t)P.n * nq, [](double x) { return std::isfinite(x); })) {
    r.status = PP_BAD_INPUT;
    snprintf(r.reason, sizeof r.reason, "잘못된 입력 (경유점 %d)", P.n);
    return;
  }
  auto skip_of = [&](int k, int j) { return P.skip ? P.skip[2 * k + j] : -1; };
  auto allow_of = [&](int k) { return P.pad_desk ? P.pad_desk[k] : 0.0; };
  // 시작 자세에서 이미 팔이 닿아 있거나 START_NEAR 안인 물체 (지도 상자가 쉬는 팔에 겹치거나 붙은 것: 쉬는 집게 옆 상자는
  // 지도 오차만큼 크다) 는 첫 구간에서 팔이 빠져나올 때까지 뺀다
  constexpr double START_NEAR = 0.005;
  std::vector<char> off(objs.size(), 0);
  c.kin(P.q);
  c.kin_arm();
  for (size_t guard = 0; guard <= objs.size(); guard++) {
    int who = -3;
    double cl = clearance(c, objs, skip_of(0, 0), &who, nullptr, skip_of(0, 1), allow_of(0), off.data());
    if (cl > std::max(P.margin, START_NEAR) || who < 0) break;
    off[who] = 1;
  }
  bool escaping = std::find(off.begin(), off.end(), 1) != off.end();
  for (size_t o = 0; o < objs.size(); o++)
    if (off[o]) r.start_overlap++;
  bool hm_escaping = c.mark_start_ignored(P.q) > 0;
  c.mask = Mask{};
  int arm_min = -1;
  double q[PP_MAXQ];
  int held = -1;              // 지금 들고 있는 물체
  double Rr[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  V3 pr{0, 0, 0};
  bool carried_min = false;
  for (int k = 0; k + 1 < P.n && r.status == PP_OK; k++) {
    const double* a = P.q + (size_t)k * nq;
    const double* b = a + nq;
    int cy = P.carry ? P.carry[k] : -1;
    if (cy != held) {
      held = cy;
      if (held >= 0 && held < (int)objs.size()) {
        // 구간 시작 자세에서 집게 몸체 틀로 본 물체 자세 (이 구간부터 집게와 함께 움직인다)
        c.kin(a);
        int gb = c.arm->m->site_bodyid[c.arm->site];
        const double* Rg = c.w.xmat + 9 * gb;
        const Object& ob = objs[held];
        V3 d = ob.pos - V3{c.w.xpos[3 * gb], c.w.xpos[3 * gb + 1], c.w.xpos[3 * gb + 2]};
        pr = V3{Rg[0] * d.x + Rg[3] * d.y + Rg[6] * d.z, Rg[1] * d.x + Rg[4] * d.y + Rg[7] * d.z, Rg[2] * d.x + Rg[5] * d.y + Rg[8] * d.z};
        for (int i = 0; i < 3; i++)
          for (int j = 0; j < 3; j++) Rr[3 * i + j] = Rg[i] * ob.R[j] + Rg[3 + i] * ob.R[3 + j] + Rg[6 + i] * ob.R[6 + j];
      } else held = -1;
    }
    const int n = 29;
    double dstep = 0;
    for (int i = 0; i < 5; i++) dstep += std::fabs(b[i] - a[i]) / n;
    dstep = dstep * 0.5 + std::fabs(b[5] - a[5]) / n * 0.1;
    double budget = 0;
    for (int s = 1; s <= n; s++) {
      budget -= dstep;
      if (budget > 0 && s < n) continue;
      double t = s / (double)n;
      for (int i = 0; i < nq; i++) q[i] = a[i] + (b[i] - a[i]) * t;
      c.kin(q);
      c.kin_arm();
      if (hm_escaping) hm_escaping = k == 0 && c.mark_ignored_here() > 0;
      if (escaping && k == 0) {
        // 뺀 물체마다 아직 닿아 있나: 떨어졌으면 다시 넣는다
        escaping = false;
        for (size_t o = 0; o < objs.size(); o++) {
          if (!off[o]) continue;
          if (obj_clearance(c, objs[o]) <= P.margin) escaping = true;
          else off[o] = 0;
        }
      } else if (k > 0 && escaping) {
        escaping = false;
        std::fill(off.begin(), off.end(), 0);
      }
      int who = -3, aw = -1;
      double cl = clearance(c, objs, skip_of(k, 0), &who, &aw, skip_of(k, 1), allow_of(k), off.data());
      bool by_held = false;
      if (held >= 0) {
        int wh = -3;
        double ch = carried_clearance(c, objs, held, Rr, pr, skip_of(k, 0), skip_of(k, 1), off.data(), &wh);
        if (ch < cl) { cl = ch; who = wh; by_held = true; }
      }
      if (cl < r.min_clearance) { r.min_clearance = cl; r.who = who; r.segment = k; r.t = t; arm_min = aw; carried_min = by_held; }
      if (cl <= P.margin) { r.status = PP_COLLISION; break; }
      budget = (escaping || hm_escaping) ? 0 : cl - P.margin;
    }
  }
  r.detail = r.who;
  const char* an = arm_min >= 0 ? mj_id2name(c.arm->m, mjOBJ_GEOM, arm_min) : nullptr;
  if (!an && arm_min >= 0) an = mj_id2name(c.arm->m, mjOBJ_BODY, c.arm->m->geom_bodyid[arm_min]);
  if (carried_min) an = "carried object";
  snprintf(r.arm_part, sizeof r.arm_part, "%s", an ? an : "");
  const char* nm = r.who == -1 ? "desk" : r.who == -2 ? "point map" : r.who >= 0 ? objs[r.who].name.c_str() : "";
  if (r.status == PP_OK) snprintf(r.reason, sizeof r.reason, "clear (min %.1f mm, %s)", r.min_clearance * 1e3, nm);
  else snprintf(r.reason, sizeof r.reason, "%s hits %s in segment %d (%.1f mm)", r.arm_part, nm, r.segment, r.min_clearance * 1e3);
  r.time_us = ms(t0, clk::now()) * 1e3;
}

}  // namespace

// ------------------------------------------------------------------ C ABI
struct pp_planner {
  std::vector<double> tilts{15, 30, 45, 60};  // 자동 기울임 각 (도)
  Arm arm;
  std::vector<Ctx> ctx;
  std::unique_ptr<Pool> pool;
  std::vector<Object> objs;
  HeightMap hm;
};

extern "C" pp_planner* pp_planner_create(const char* robot_xml, int nthread, char* err, int errlen) {
  char e[1000] = "";
  // .mjb (pp_model_save 로 만든 컴파일된 모델) 는 메쉬 껍질을 다시 만들지 않아 빨리 열린다
  size_t len = strlen(robot_xml);
  bool mjb = len > 4 && strcmp(robot_xml + len - 4, ".mjb") == 0;
  mjModel* m = mjb ? mj_loadModel(robot_xml, nullptr) : mj_loadXML(robot_xml, nullptr, e, sizeof e);
  if (!m) {
    if (err) snprintf(err, errlen, "%s", mjb ? "mj_loadModel failed" : e);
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
    // 점 지도 검사점: 껍질 꼭짓점, 상자는 면 · 모서리 가운데도
    std::vector<V3> smp = s.pts;
    if (m->geom_type[g] == mjGEOM_BOX) {
      const double* h = m->geom_size + 3 * g;
      for (int ix = -1; ix <= 1; ix++)
        for (int iy = -1; iy <= 1; iy++)
          for (int iz = -1; iz <= 1; iz++)
            if (ix || iy || iz) smp.push_back({ix * h[0], iy * h[1], iz * h[2]});
    }
    a.samples.resize(m->ngeom);
    a.samples[g] = smp;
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
  a.pan_xy[0] = p->ctx[0].w.xanchor[0];
  a.pan_xy[1] = p->ctx[0].w.xanchor[1];
  // 그리퍼 관절값별 패드 틈: 두 패드 중심 거리를 벌림 축에 투영하고 패드 반두께를 뺀다
  {
    Ctx& c = p->ctx[0];
    const mjModel* mm = a.m;
    int jg = mm->nu > 5 ? mm->actuator_trnid[2 * 5] : 5;
    double lo = mm->jnt_range[2 * jg], hi = mm->jnt_range[2 * jg + 1];
    std::vector<double> qq(c.g().nq, 0.0);
    for (double gq = lo; gq <= hi + 1e-9; gq += 0.02) {
      qq[5] = gq;
      c.kin(qq.data());
      kinematics_geom(c.g(), c.w, a.pad1);
      kinematics_geom(c.g(), c.w, a.pad2);
      V3 ax = c.axis(c.ax_wid, 1);
      const double *p1 = c.w.geom_xpos + 3 * a.pad1, *p2 = c.w.geom_xpos + 3 * a.pad2;
      double d = std::fabs((p2[0] - p1[0]) * ax.x + (p2[1] - p1[1]) * ax.y + (p2[2] - p1[2]) * ax.z);
      // 패드 반두께: 벌림 축에 가장 가까운 상자 축의 반치수
      double th = 0;
      for (int pd : {a.pad1, a.pad2}) {
        const double* R = c.w.geom_xmat + 9 * pd;
        int bj = 0;
        double bd = 0;
        for (int j = 0; j < 3; j++) {
          double v = std::fabs(R[j] * ax.x + R[3 + j] * ax.y + R[6 + j] * ax.z);
          if (v > bd) { bd = v; bj = j; }
        }
        th += mm->geom_size[3 * pd + bj];
      }
      a.gap.push_back({gq, d - th});
      if (getenv("PP_DEBUG")) fprintf(stderr, "  그리퍼 %.2f rad: 틈 %.1f mm\n", gq, (d - th) * 1e3);
    }
  }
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
    for (auto& c : p->ctx) c.hm = p->hm.valid() ? &p->hm : nullptr;
    p->pool->run([&](int k) {
      if (k < cnt) plan_tilted(p->ctx[k], p->objs, cand[base + k], place, q_start, p->tilts, out[base + k]);
    });
  }
  int best = -1;
  for (int i = 0; i < n; i++)
    if (out[i].status == PP_OK && (best < 0 || out[i].min_clearance > out[best].min_clearance)) best = i;
  return best;
}

extern "C" void pp_planner_set_tilts(pp_planner* p, const double* deg, int n) {
  p->tilts.assign(deg, deg + std::max(n, 0));
}

extern "C" void pp_planner_set_desk_z(pp_planner* p, double z) {
  p->arm.desk_z = z;
  // 롤아웃의 접촉도 같은 책상을 보게: world 몸체의 평면 geom 을 그 높이로 옮긴다
  mjModel* m = p->arm.m;
  for (int g = 0; g < m->ngeom; g++)
    if (m->geom_bodyid[g] == 0 && m->geom_type[g] == mjGEOM_PLANE) {
      m->geom_pos[3 * g + 2] = z;
      m->geom_sameframe[g] = mjSAMEFRAME_NONE;
    }
}

extern "C" int pp_scene_set_heightmap(pp_planner* p, const float* z, int nx, int ny, double x0, double y0, double cell) {
  HeightMap& h = p->hm;
  if (nx <= 0 || ny <= 0 || !z || cell <= 0) { h = HeightMap{}; return 0; }
  h.nx = nx; h.ny = ny; h.x0 = x0; h.y0 = y0; h.cell = cell;
  h.h.assign(z, z + (size_t)nx * ny);
  h.build();
  return 0;
}

extern "C" int pp_scene_set_points(pp_planner* p, const float* xyz, int n, double cell) {
  return pp_scene_set_points_ex(p, xyz, n, cell, 0.002, 1);
}

extern "C" int pp_scene_set_points_ex(pp_planner* p, const float* xyz, int n, double cell, double floor, int min_points) {
  if (n <= 0 || !xyz || cell <= 0) return pp_scene_set_heightmap(p, nullptr, 0, 0, 0, 0, 0);
  min_points = std::max(min_points, 1);
  double lo[2] = {1e9, 1e9}, hi[2] = {-1e9, -1e9};
  for (int i = 0; i < n; i++)
    for (int k = 0; k < 2; k++) { lo[k] = std::min(lo[k], (double)xyz[3 * i + k]); hi[k] = std::max(hi[k], (double)xyz[3 * i + k]); }
  int nx = (int)std::ceil((hi[0] - lo[0]) / cell) + 1, ny = (int)std::ceil((hi[1] - lo[1]) / cell) + 1;
  if ((size_t)nx * ny > 16u * 1024 * 1024) return -1;
  std::vector<float> z((size_t)nx * ny, std::nanf(""));
  float floor_z = (float)(p->arm.desk_z + floor);
  // 칸마다 가장 높은 점 min_points 개를 지닌다 (min_points 번째 = 칸 높이, 튀는 점 무시)
  int K = std::min(min_points, 8);
  std::vector<float> top((size_t)nx * ny * K, -1e30f);
  std::vector<int> cnt((size_t)nx * ny, 0);
  for (int i = 0; i < n; i++) {
    float v = xyz[3 * i + 2];
    if (!(v > floor_z)) continue;
    size_t c = (size_t)(int)((xyz[3 * i + 1] - lo[1]) / cell) * nx + (int)((xyz[3 * i] - lo[0]) / cell);
    cnt[c]++;
    float* t = &top[c * K];
    if (v > t[K - 1]) {  // 내림차순 삽입
      int j = K - 1;
      while (j > 0 && t[j - 1] < v) { t[j] = t[j - 1]; j--; }
      t[j] = v;
    }
  }
  for (size_t c = 0; c < z.size(); c++)
    if (cnt[c] >= min_points) z[c] = top[c * K + K - 1];
  return pp_scene_set_heightmap(p, z.data(), nx, ny, lo[0], lo[1], cell);
}

extern "C" int pp_push(pp_planner* p, int object, const double start[3], const double goal[3], const double* q_start,
                       pp_push_result* out) {
  Ctx& c = p->ctx[0];
  c.hm = p->hm.valid() ? &p->hm : nullptr;
  V3 s{start[0], start[1], start[2]}, g{goal[0], goal[1], goal[2]};
  push_one(c, p->objs, object, s, g, q_start, *out);
  // 수직으로 IK 가 안 되면 앞쪽으로 기울인 집게로 (충돌 등 다른 이유면 그대로)
  if (out->status == PP_IK_FAIL || out->status == PP_UNREACHABLE) {
    double tus = out->time_us;
    pp_push_result best = *out;
    static thread_local pp_push_result tr;
    for (double deg : p->tilts) {
      push_one(c, p->objs, object, s, g, q_start, tr, deg);
      tus += tr.time_us;
      if (rank(tr.status) < rank(best.status) || (tr.status == best.status && tr.npath > best.npath)) best = tr;
      if (tr.status == PP_OK) break;
    }
    *out = best;
    out->time_us = tus;
  }
  return out->status;
}


extern "C" int pp_sweep(pp_planner* p, const pp_path* paths, int n, pp_sweep_result* out) {
  int nt = (int)p->ctx.size(), bad = 0;
  for (auto& c : p->ctx) c.hm = p->hm.valid() ? &p->hm : nullptr;
  std::atomic<int> next{0};
  p->pool->run([&](int k) {
    for (int i; (i = next.fetch_add(1)) < n;) sweep_one(p->ctx[k], p->objs, paths[i], out[i]);
  });
  (void)nt;
  for (int i = 0; i < n; i++) bad += out[i].status != PP_OK;
  return bad;
}

extern "C" int pp_place_blocked(pp_planner* p, int object, const double pos[3], const double quat[4]) {
  if (object < 0 || object >= (int)p->objs.size()) return -3;
  Ctx& c = p->ctx[0];
  c.hm = p->hm.valid() ? &p->hm : nullptr;
  const Object& ob = p->objs[object];
  c.mask = obj_mask(ob);
  double q[4] = {quat ? quat[0] : 1, quat ? quat[1] : 0, quat ? quat[2] : 0, quat ? quat[3] : 0}, R[9];
  normalize4(q);
  quat2mat(R, q);
  c.clear_ignored();
  int r = place_blocked(c, p->objs, object, ob, V3{pos[0], pos[1], pos[2]}, R);
  c.mask = Mask{};
  return r;
}

// 메쉬 geom 들의 세계 꼭짓점(껍질 그래프 점)을 qpos0 에서: 두 모델 비교용
static std::vector<std::vector<V3>> hull_world(const mjModel* m) {
  mjData* d = mj_makeData(m);
  mj_kinematics(m, d);
  std::vector<std::vector<V3>> out(m->ngeom);
  for (int g = 0; g < m->ngeom; g++) {
    if (m->geom_type[g] != mjGEOM_MESH) continue;
    int id = m->geom_dataid[g], ga = m->mesh_graphadr[id];
    if (ga < 0) continue;
    const float* vert = m->mesh_vert + 3 * m->mesh_vertadr[id];
    int nv = m->mesh_graph[ga];
    const double* R = d->geom_xmat + 9 * g;
    V3 P{d->geom_xpos[3 * g], d->geom_xpos[3 * g + 1], d->geom_xpos[3 * g + 2]};
    for (int k = 0; k < nv; k++) {
      const float* l = vert + 3 * m->mesh_graph[ga + 2 + nv + k];
      out[g].push_back(V3{R[0] * l[0] + R[1] * l[1] + R[2] * l[2], R[3] * l[0] + R[4] * l[1] + R[5] * l[2], R[6] * l[0] + R[7] * l[1] + R[8] * l[2]} + P);
    }
  }
  mj_deleteData(d);
  return out;
}

// MJCF → 계획용 모델(.mjb): 메쉬마다 그 볼록 껍질 꼭짓점만 남긴 모델(메쉬 파일 전체를 담으면 60 MB · 여는 데 100 ms).
// 껍질 꼭짓점은 컴파일된 메쉬 틀(질량 중심 · 관성 축) → 자산 틀(mesh_pos · mesh_quat 를 되돌림)로 옮겨 넣는다.
// 두 모델의 메쉬 geom 세계 꼭짓점이 0.01 mm 안에서 같아야 저장한다
extern "C" int pp_model_save(const char* robot_xml, const char* mjb, char* err, int errlen) {
  char e[1000] = "";
  mjModel* full = mj_loadXML(robot_xml, nullptr, e, sizeof e);
  if (!full) {
    if (err) snprintf(err, errlen, "%s", e);
    return -1;
  }
  mjSpec* sp = mj_parseXML(robot_xml, nullptr, e, sizeof e);
  if (!sp) {
    if (err) snprintf(err, errlen, "%s", e);
    mj_deleteModel(full);
    return -1;
  }
  for (mjsElement* el = mjs_firstElement(sp, mjOBJ_MESH); el; el = mjs_nextElement(sp, el)) {
    mjsMesh* ms = mjs_asMesh(el);
    // 이름 없는 메쉬는 파일 이름(확장자 뺌)이 이름: 파일을 지우기 전에 이름으로 박아 둔다
    std::string nm = mjs_getString(mjs_getName(el));
    if (nm.empty()) {
      nm = mjs_getString(ms->file);
      size_t sl = nm.find_last_of("/\\");
      if (sl != std::string::npos) nm = nm.substr(sl + 1);
      size_t dt = nm.find_last_of('.');
      if (dt != std::string::npos) nm = nm.substr(0, dt);
      mjs_setName(el, nm.c_str());
    }
    int id = mj_name2id(full, mjOBJ_MESH, nm.c_str());
    if (getenv("PP_DEBUG")) fprintf(stderr, "  메쉬 %s → %d\n", nm.c_str(), id);
    if (id < 0) continue;
    int ga = full->mesh_graphadr[id];
    const float* vert = full->mesh_vert + 3 * full->mesh_vertadr[id];
    double R[9];
    quat2mat(R, full->mesh_quat + 4 * id);
    const double* p = full->mesh_pos + 3 * id;
    // 껍질 그래프가 있으면(충돌 메쉬) 그 꼭짓점, 없으면(보기 전용) 경계 상자 8 점
    std::vector<V3> loc;
    if (ga >= 0) {
      int nv = full->mesh_graph[ga];
      for (int k = 0; k < nv; k++) {
        const float* l = vert + 3 * full->mesh_graph[ga + 2 + nv + k];
        loc.push_back({l[0], l[1], l[2]});
      }
    } else {
      V3 lo{1e9, 1e9, 1e9}, hi{-1e9, -1e9, -1e9};
      for (int k = 0; k < full->mesh_vertnum[id]; k++) {
        const float* l = vert + 3 * k;
        lo = {std::min(lo.x, (double)l[0]), std::min(lo.y, (double)l[1]), std::min(lo.z, (double)l[2])};
        hi = {std::max(hi.x, (double)l[0]), std::max(hi.y, (double)l[1]), std::max(hi.z, (double)l[2])};
      }
      for (int k = 0; k < 8; k++) loc.push_back({k & 1 ? hi.x : lo.x, k & 2 ? hi.y : lo.y, k & 4 ? hi.z : lo.z});
    }
    int nv = (int)loc.size();
    std::vector<float> v;
    for (const V3& l : loc)
      for (int i = 0; i < 3; i++) v.push_back((float)(p[i] + R[3 * i] * l.x + R[3 * i + 1] * l.y + R[3 * i + 2] * l.z));
    mjs_setString(ms->file, "");
    mjs_setFloat(ms->uservert, v.data(), (int)v.size());
    if (getenv("PP_DEBUG")) fprintf(stderr, "    껍질 %d 점, 파일 '%s', uservert %zu\n", nv, mjs_getString(ms->file), ms->uservert->size());
    mjs_setFloat(ms->usernormal, nullptr, 0);
    mjs_setFloat(ms->usertexcoord, nullptr, 0);
    ms->userface->clear();
    ms->userfacenormal->clear();
    ms->userfacetexcoord->clear();
    for (int i = 0; i < 3; i++) { ms->scale[i] = 1; ms->refpos[i] = 0; }
    ms->refquat[0] = 1; ms->refquat[1] = ms->refquat[2] = ms->refquat[3] = 0;
  }
  mjModel* small = mj_compile(sp, nullptr);
  if (getenv("PP_DEBUG") && small) fprintf(stderr, "  계획 모델 메쉬 꼭짓점 %ld (원래 %ld)\n", (long)small->nmeshvert, (long)full->nmeshvert);
  if (!small) {
    if (err) snprintf(err, errlen, "hull model: %s", mjs_getError(sp));
    mj_deleteSpec(sp);
    mj_deleteModel(full);
    return -1;
  }
  double worst = 0;
  bool same = small->ngeom == full->ngeom;
  if (same) {
    auto a = hull_world(full), b = hull_world(small);
    for (int g = 0; g < full->ngeom && same; g++) {
      same = a[g].empty() || !b[g].empty();
      // 방향 26 개 지지점 비교 (껍질이 같으면 같다)
      for (int dx = -1; dx <= 1; dx++)
        for (int dy = -1; dy <= 1; dy++)
          for (int dz = -1; dz <= 1; dz++) {
            if (!(dx || dy || dz) || a[g].empty()) continue;
            V3 dir{(double)dx, (double)dy, (double)dz};
            double sa = -1e9, sb = -1e9;
            for (const V3& x : a[g]) sa = std::max(sa, dot(x, dir));
            for (const V3& x : b[g]) sb = std::max(sb, dot(x, dir));
            worst = std::max(worst, std::fabs(sa - sb) / nrm(dir));
          }
    }
  }
  int rc = 0;
  if (!same || worst > 1e-5) {
    if (err) snprintf(err, errlen, "hull model differs from the full model (%.3f mm)", worst * 1e3);
    rc = -1;
  } else {
    mj_saveModel(small, mjb, nullptr, 0);
  }
  mj_deleteModel(small);
  mj_deleteSpec(sp);
  mj_deleteModel(full);
  return rc;
}

extern "C" int pp_abi_version(void) { return PP_ABI_VERSION; }
extern "C" unsigned long pp_sizeof(int which) {
  switch (which) {
    case 0: return sizeof(pp_candidate);
    case 1: return sizeof(pp_plan_result);
    case 2: return sizeof(pp_push_result);
    case 3: return sizeof(pp_path);
    case 4: return sizeof(pp_sweep_result);
  }
  return 0;
}
