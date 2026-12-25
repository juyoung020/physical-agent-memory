// 경로 검사 (C ABI, include/pamphys/sweep.h): 관절 경로를 따라가며 팔과 책상 · 장면 물체의 간격을 잰다.
// 팔의 자세는 MuJoCo(mj_kinematics)가, 볼록 조각 사이의 거리는 여기의 GJK 가 낸다. MuJoCo 의 거리 함수(mj_geomDistance)는
// 컴파일된 모델 안의 geom 끼리만 재는데, 물체는 지도가 바뀔 때마다 새로 와서 그때마다 모델을 다시 지어야 한다(README.md)
#include <mujoco/mujoco.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "pamphys/sweep.h"

namespace {
struct V3 { double x, y, z; };
static V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static V3 operator*(V3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
static double dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static V3 crs(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static double nrm(V3 a) { return std::sqrt(dot(a, a)); }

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
// 두 볼록 도형 사이 거리 (겹치면 0). far 보다 먼 것이 드러나면 거기서 그만두고 큰 값을 낸다
static double gjk_dist(const Posed& A, const Posed& B, int* ha, int* hb, double far = 1e9) {
  V3 s[4];
  int n = 0;
  V3 v = A.pos - B.pos;
  if (dot(v, v) < 1e-24) v = {1, 0, 0};
  for (int it = 0; it < 64; it++) {
    V3 w = support(A, v * -1, ha) - support(B, v, hb);
    double vv = dot(v, v);
    // v 쪽 받침면이 두 도형을 가른다: 거리는 v·w / |v| 보다 작지 않다
    const double vw = dot(v, w);
    if (vw > 0 && vw * vw > far * far * vv * (1 + 1e-9)) return 1e9;
    if (n > 0 && vv - vw <= 1e-10 * vv + 1e-14) break;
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
  std::vector<Shape> pieces;
  V3 pos{};
  double quat[4] = {1, 0, 0, 0};
  double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  std::vector<V3> center;  // 조각별 전역 중심 (경계 구)
  void update() {
    mju_quat2Mat(R, quat);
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

constexpr int kMaxQ = 16;  // 팔 모델의 관절 수 상한

// ------------------------------------------------------------------ 팔 모델(함께 읽기만) + 작업 공간(스레드마다 하나)
struct Arm {
  std::unique_ptr<mjModel, void (*)(mjModel*)> m{nullptr, mj_deleteModel};
  double desk_z = 0;          // 책상 평면 높이 (로봇 원점 기준)
  std::vector<Shape> shapes;  // geom 별 (팔 충돌 geom 만 채움)
  std::vector<int> arm_geoms;
  int hand = -1, pad1 = -1, pad2 = -1;  // 집게 몸체, 두 턱 패드
};

struct Ctx {
  const Arm* arm;
  std::unique_ptr<mjData, void (*)(mjData*)> d;
  std::vector<int> hint;  // 지지 함수 언덕 오르기 시작점 (팔 geom 별)
  explicit Ctx(const Arm* a) : arm(a), d(mj_makeData(a->m.get()), mj_deleteData), hint(a->m->ngeom, 0) {}
  void kin(const double* q) {
    std::copy(q, q + arm->m->nq, d->qpos);
    mj_kinematics(arm->m.get(), d.get());
  }
  Posed posed(int ga) const {
    const double* p = d->geom_xpos + 3 * ga;
    return {&arm->shapes[ga], {p[0], p[1], p[2]}, d->geom_xmat + 9 * ga};
  }
};

// 지금 자세의 최소 간격: 팔 충돌 geom ↔ (책상, 물체 조각). who: 가장 가까운 것 (-1 책상). skip · skip2 · off: 뺄 물체 (off[o] != 0).
// pad_allow: 두 턱 패드는 책상 아래로 이만큼 들어가도 된다 (쥐기 · 놓기에서 패드가 책상을 스침)
static double clearance(Ctx& c, const std::vector<Object>& objs, int skip, int* who, int* arm_who = nullptr, int skip2 = -1,
                        double pad_allow = 0, const char* off = nullptr) {
  const Arm& arm = *c.arm;
  double best = 1e9;
  for (int ga : arm.arm_geoms) {
    const Shape& sa = arm.shapes[ga];
    Posed A = c.posed(ga);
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
        double dd = gjk_dist(A, B, &c.hint[ga], &hb, best);
        if (dd < best) { best = dd; *who = o; if (arm_who) *arm_who = ga; }
      }
    }
  }
  return best;
}

// 물체를 (pos, R) 에 놓았을 때 다른 물체와 겹치는가. 겹치면 그 물체 번호, 아니면 -100
static int place_blocked(const std::vector<Object>& objs, int self, const Object& ob, V3 pos, const double* R) {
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
  }
  return -100;
}

// 지금 기구학 자세에서 팔 ↔ 물체 하나의 최소 간격
static double obj_clearance(Ctx& c, const Object& ob) {
  double best = 1e9;
  for (int ga : c.arm->arm_geoms) {
    const Shape& sa = c.arm->shapes[ga];
    Posed A = c.posed(ga);
    for (size_t k = 0; k < ob.pieces.size(); k++) {
      if (nrm(A.pos - ob.center[k]) - sa.rbound - ob.pieces[k].rbound > best) continue;
      Posed B{&ob.pieces[k], ob.pos, ob.R};
      int hb = 0;
      best = std::min(best, gjk_dist(A, B, &c.hint[ga], &hb, best));
    }
  }
  return best;
}

// 집게에 들린 물체 ↔ 다른 물체 최소 간격. Rr · pr: 집게 몸체 틀에서 본 물체 자세, skip · skip2 · off: 뺄 물체. who: 가장 가까운 물체
static double carried_clearance(Ctx& c, const std::vector<Object>& objs, int self, const double* Rr, V3 pr, int skip,
                                int skip2, const char* off, int* who) {
  int gb = c.arm->hand;
  const double* Rg = c.d->xmat + 9 * gb;
  V3 pg{c.d->xpos[3 * gb], c.d->xpos[3 * gb + 1], c.d->xpos[3 * gb + 2]};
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
        double dd = gjk_dist(A, B, &ha, &hb, best);
        if (dd < best) { best = dd; *who = o; }
      }
    }
  }
  return best;
}

// 경로 하나 (설명은 sweep.h pp_sweep): 구간마다 29 점, 보수적 전진(간격이 다음 점들까지의 최대 이동량보다 크면 건너뜀)
static void sweep_one(Ctx& c, const std::vector<Object>& objs, const pp_path& P, pp_sweep_result& r) {
  memset(&r, 0, sizeof r);
  r.min_clearance = 1e9;
  r.who = -3;
  r.segment = -1;
  const int nq = (int)c.arm->m->nq;
  // 숫자가 아닌 값은 거리 비교가 모두 거짓이라 "닿지 않음"으로 나온다
  if (P.n < 1 || !P.q || nq > kMaxQ || !std::all_of(P.q, P.q + (size_t)P.n * nq, [](double x) { return std::isfinite(x); })) {
    r.status = PP_BAD_INPUT;
    return;
  }
  auto skip_of = [&](int k, int j) { return P.skip ? P.skip[2 * k + j] : -1; };
  auto allow_of = [&](int k) { return P.pad_desk ? P.pad_desk[k] : 0.0; };
  // 시작 자세에서 이미 팔이 닿아 있거나 START_NEAR 안인 물체 (지도 상자가 쉬는 팔에 겹치거나 붙은 것: 쉬는 집게 옆 상자는
  // 지도 오차만큼 크다) 는 첫 구간에서 팔이 빠져나올 때까지 뺀다
  constexpr double START_NEAR = 0.005;
  std::vector<char> off(objs.size(), 0);
  c.kin(P.q);
  for (size_t guard = 0; guard <= objs.size(); guard++) {
    int who = -3;
    double cl = clearance(c, objs, skip_of(0, 0), &who, nullptr, skip_of(0, 1), allow_of(0), off.data());
    if (cl > std::max(P.margin, START_NEAR) || who < 0) break;
    off[who] = 1;
  }
  bool escaping = std::find(off.begin(), off.end(), 1) != off.end();
  for (size_t o = 0; o < objs.size(); o++)
    if (off[o]) r.start_overlap++;
  int arm_min = -1;
  double q[kMaxQ];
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
        int gb = c.arm->hand;
        const double* Rg = c.d->xmat + 9 * gb;
        const Object& ob = objs[held];
        V3 d = ob.pos - V3{c.d->xpos[3 * gb], c.d->xpos[3 * gb + 1], c.d->xpos[3 * gb + 2]};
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
      if (cl < r.min_clearance) { r.min_clearance = cl; r.who = who; r.segment = k; arm_min = aw; carried_min = by_held; }
      if (cl <= P.margin) { r.status = PP_COLLISION; break; }
      budget = escaping ? 0 : cl - P.margin;
    }
  }
  const char* an = arm_min >= 0 ? mj_id2name(c.arm->m.get(), mjOBJ_GEOM, arm_min) : nullptr;
  if (!an && arm_min >= 0) an = mj_id2name(c.arm->m.get(), mjOBJ_BODY, c.arm->m->geom_bodyid[arm_min]);
  if (carried_min) an = "carried object";
  snprintf(r.arm_part, sizeof r.arm_part, "%s", an ? an : "");
}

}  // namespace

// ------------------------------------------------------------------ C ABI
struct pp_planner {
  Arm arm;
  std::vector<Ctx> ctx;
  std::unique_ptr<Pool> pool;
  std::vector<Object> objs;
};

extern "C" pp_planner* pp_planner_create(const char* robot, int nthread, char* err, int errlen) {
  char e[1000] = "";
  // .mjb(pp_model_save 로 만든 것)는 메쉬 껍질을 다시 만들지 않아 빨리 열린다
  const size_t len = strlen(robot);
  const bool mjb = len > 4 && strcmp(robot + len - 4, ".mjb") == 0;
  auto p = std::make_unique<pp_planner>();
  Arm& a = p->arm;
  a.m.reset(mjb ? mj_loadModel(robot, nullptr) : mj_loadXML(robot, nullptr, e, sizeof e));
  const mjModel* m = a.m.get();
  auto fail = [&](const char* why) -> pp_planner* {
    if (err) snprintf(err, errlen, "%s", why);
    return nullptr;
  };
  if (!m) return fail(mjb ? "mj_loadModel failed" : e);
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
  const int site = mj_name2id(m, mjOBJ_SITE, "gripperframe");
  a.pad1 = mj_name2id(m, mjOBJ_GEOM, "fixed_jaw_pad");
  a.pad2 = mj_name2id(m, mjOBJ_GEOM, "moving_jaw_pad");
  if (site < 0 || a.pad1 < 0 || a.pad2 < 0) return fail("gripperframe site / jaw pad geom 이 없음");
  a.hand = m->site_bodyid[site];
  const int nt = nthread > 0 ? nthread : 3;
  for (int k = 0; k < nt; k++) p->ctx.emplace_back(&a);
  if (std::any_of(p->ctx.begin(), p->ctx.end(), [](const Ctx& c) { return !c.d; })) return fail("mj_makeData failed");
  p->pool = std::make_unique<Pool>(nt);
  return p.release();
}

extern "C" void pp_planner_destroy(pp_planner* p) { delete p; }

extern "C" void pp_planner_set_desk_z(pp_planner* p, double z) { p->arm.desk_z = z; }

extern "C" int pp_scene_add_convex(pp_planner* p, const float* verts, const int* piece_nvert, int npiece,
                                   const double pos[3], const double quat[4]) {
  if (npiece <= 0) return -1;
  Object o;
  int off = 0;
  for (int k = 0; k < npiece; k++) {
    if (piece_nvert[k] < 1) return -1;
    o.pieces.push_back(make_piece(verts + 3 * off, piece_nvert[k]));
    off += piece_nvert[k];
  }
  o.pos = {pos[0], pos[1], pos[2]};
  for (int i = 0; i < 4; i++) o.quat[i] = quat ? quat[i] : (i == 0);
  mju_normalize4(o.quat);
  o.update();
  p->objs.push_back(std::move(o));
  return (int)p->objs.size() - 1;
}

extern "C" int pp_scene_set_pose(pp_planner* p, int object, const double pos[3], const double quat[4]) {
  if (object < 0 || object >= (int)p->objs.size()) return -1;
  Object& o = p->objs[object];
  o.pos = {pos[0], pos[1], pos[2]};
  if (quat) {
    for (int i = 0; i < 4; i++) o.quat[i] = quat[i];
    mju_normalize4(o.quat);
  }
  o.update();
  return 0;
}

extern "C" int pp_sweep(pp_planner* p, const pp_path* paths, int n, pp_sweep_result* out) {
  std::atomic<int> next{0};
  p->pool->run([&](int k) {
    for (int i; (i = next.fetch_add(1)) < n;) sweep_one(p->ctx[k], p->objs, paths[i], out[i]);
  });
  return (int)std::count_if(out, out + n, [](const pp_sweep_result& r) { return r.status != PP_OK; });
}

extern "C" int pp_place_blocked(pp_planner* p, int object, const double pos[3], const double quat[4]) {
  if (object < 0 || object >= (int)p->objs.size()) return -3;
  double q[4] = {quat ? quat[0] : 1, quat ? quat[1] : 0, quat ? quat[2] : 0, quat ? quat[3] : 0}, R[9];
  mju_normalize4(q);
  mju_quat2Mat(R, q);
  return place_blocked(p->objs, object, p->objs[object], V3{pos[0], pos[1], pos[2]}, R);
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

// MJCF → 경로 검사용 모델(.mjb): 메쉬마다 그 볼록 껍질 꼭짓점만 남긴 모델(메쉬 파일 전체를 담으면 60 MB · 여는 데 100 ms).
// 껍질 꼭짓점은 컴파일된 메쉬 틀(질량 중심 · 관성 축) → 자산 틀(mesh_pos · mesh_quat 를 되돌림)로 옮겨 넣는다.
// 두 모델의 메쉬 geom 세계 꼭짓점이 0.01 mm 안에서 같아야 저장한다
extern "C" int pp_model_save(const char* robot_xml, const char* mjb, char* err, int errlen) {
  char e[1000] = "";
  // 보이기만 하는 geom 의 자세까지 셈하지 않게 뺀다. 스펙이 둘인 까닭: 컴파일한 스펙의 메쉬에는 면과 법선이 남아 껍질로 바꿀 수 없다
  mjSpec *sp = mj_parseXML(robot_xml, nullptr, e, sizeof e), *whole = sp ? mj_parseXML(robot_xml, nullptr, e, sizeof e) : nullptr;
  mjModel* full = nullptr;
  if (whole) {
    sp->compiler.discardvisual = whole->compiler.discardvisual = 1;
    full = mj_compile(whole, nullptr);
    if (!full) snprintf(e, sizeof e, "%s", mjs_getError(whole));
  }
  if (whole) mj_deleteSpec(whole);
  if (!full) {
    if (err) snprintf(err, errlen, "%s", e);
    if (sp) mj_deleteSpec(sp);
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
    if (id < 0) continue;
    int ga = full->mesh_graphadr[id];
    const float* vert = full->mesh_vert + 3 * full->mesh_vertadr[id];
    double R[9];
    mju_quat2Mat(R, full->mesh_quat + 4 * id);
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
    std::vector<float> v;
    for (const V3& l : loc)
      for (int i = 0; i < 3; i++) v.push_back((float)(p[i] + R[3 * i] * l.x + R[3 * i + 1] * l.y + R[3 * i + 2] * l.z));
    mjs_setString(ms->file, "");
    mjs_setFloat(ms->uservert, v.data(), (int)v.size());
    mjs_setFloat(ms->usernormal, nullptr, 0);
    mjs_setFloat(ms->usertexcoord, nullptr, 0);
    ms->userface->clear();
    ms->userfacenormal->clear();
    ms->userfacetexcoord->clear();
    for (int i = 0; i < 3; i++) { ms->scale[i] = 1; ms->refpos[i] = 0; }
    ms->refquat[0] = 1; ms->refquat[1] = ms->refquat[2] = ms->refquat[3] = 0;
  }
  mjModel* small = mj_compile(sp, nullptr);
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

extern "C" int pp_abi_version(void) { return PP_SWEEP_ABI_VERSION; }
extern "C" unsigned long pp_sizeof(int which) { return which == 0 ? sizeof(pp_path) : which == 1 ? sizeof(pp_sweep_result) : 0; }
