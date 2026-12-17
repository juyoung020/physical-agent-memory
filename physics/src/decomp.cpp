// 볼록 분해(pamphys/decomp.h): 오목한 메시 → 볼록 조각 여러 개(몸체 하나에 볼록 mesh geom 여러 개 = MuJoCo 가 오목한 물체를 다루는 방식).
// 1) 칸 찍기: 삼각형과 겹치는 칸(삼각형-상자 분리축 검사) = 겉 칸. 2) 둘레 두 칸 여백에서 6 방향 채우기 = 바깥, 나머지 = 재료.
// 3) 빈 칸마다 가장 가까운 재료 칸까지 거리(26 이웃 너비 우선, 칸 단위).
// 4) 조각 오목함 = 조각 칸 가운데의 볼록 껍질(방향 66 개 지지 평면)이 덮는 빈 칸의 거리 최댓값(1.5 칸 아래는 칸 계단이라 허용).
// 5) 나누기: 허용을 넘는 조각 가운데 가장 오목한 것을 축 평면(축마다 15 자리)으로 둘로 나눠 양쪽 오목함 큰 쪽이 가장 작은 자리를 고르고,
//    나뉜 쪽을 이어진 덩어리(26 이웃)로 다시 나눈다. 상한의 4 배까지.
// 6) 합치기: 맞닿은 두 조각을 합친 오목함이 가장 작은 쌍부터, 허용 안이거나 조각이 상한보다 많으면 합친다.
// 7) 조각 점 = 그 조각 겉 칸 상자로 자른 삼각형 꼭짓점 + 속 칸 상자 모서리 → 방향 102 개 지지점(볼록 껍질 위 점).
#include "pamphys/decomp.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <set>
#include <thread>
#include <vector>

namespace {

using V3 = std::array<double, 3>;
static inline V3 sub(V3 a, V3 b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
static inline double dot(V3 a, V3 b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static inline V3 cross(V3 a, V3 b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }

// 방향 n 개(피보나치 구) + 축 6 개
static std::vector<V3> directions(int n) {
  std::vector<V3> d;
  for (int i = 0; i < n; i++) {
    double z = 1.0 - (2.0 * i + 1.0) / n, r = std::sqrt(1.0 - z * z), a = i * M_PI * (3.0 - std::sqrt(5.0));
    d.push_back({r * std::cos(a), r * std::sin(a), z});
  }
  for (V3 a : {V3{1, 0, 0}, V3{-1, 0, 0}, V3{0, 1, 0}, V3{0, -1, 0}, V3{0, 0, 1}, V3{0, 0, -1}}) d.push_back(a);
  return d;
}

// 삼각형(상자 가운데 기준으로 옮긴 꼭짓점)과 반 크기 h 상자가 겹치나(Akenine-Möller 분리축)
static bool tri_box(const V3 v[3], double h) {
  V3 e[3] = {sub(v[1], v[0]), sub(v[2], v[1]), sub(v[0], v[2])};
  for (int a = 0; a < 3; a++) {
    for (int k = 0; k < 3; k++) {
      V3 ax{0, 0, 0}, u{0, 0, 0};
      u[a] = 1;
      ax = cross(u, e[k]);
      double p0 = dot(ax, v[0]), p1 = dot(ax, v[1]), p2 = dot(ax, v[2]);
      double r = h * (std::fabs(ax[0]) + std::fabs(ax[1]) + std::fabs(ax[2]));
      if (std::min({p0, p1, p2}) > r || std::max({p0, p1, p2}) < -r) return false;
    }
  }
  for (int a = 0; a < 3; a++) {
    if (std::min({v[0][a], v[1][a], v[2][a]}) > h || std::max({v[0][a], v[1][a], v[2][a]}) < -h) return false;
  }
  V3 n = cross(e[0], e[1]);
  double r = h * (std::fabs(n[0]) + std::fabs(n[1]) + std::fabs(n[2]));
  return std::fabs(dot(n, v[0])) <= r;
}

// 다각형을 상자 [lo, hi] 로 자르기(Sutherland–Hodgman, 평면 6 개)
static std::vector<V3> clip_box(std::vector<V3> poly, V3 lo, V3 hi) {
  for (int a = 0; a < 3 && !poly.empty(); a++) {
    for (int side = 0; side < 2 && !poly.empty(); side++) {
      double c = side ? hi[a] : lo[a];
      auto in = [&](const V3& p) { return side ? p[a] <= c : p[a] >= c; };
      std::vector<V3> out;
      for (size_t i = 0; i < poly.size(); i++) {
        const V3 &p = poly[i], &q = poly[(i + 1) % poly.size()];
        bool ip = in(p), iq = in(q);
        if (ip) out.push_back(p);
        if (ip != iq) {
          double f = (c - p[a]) / (q[a] - p[a]);
          out.push_back({p[0] + f * (q[0] - p[0]), p[1] + f * (q[1] - p[1]), p[2] + f * (q[2] - p[2])});
          out.back()[a] = c;
        }
      }
      poly.swap(out);
    }
  }
  return poly;
}

// 점들 가운데 방향마다 가장 먼 점(중복 없이)
static std::vector<V3> support(const std::vector<V3>& pts, const std::vector<V3>& dirs) {
  std::vector<int> pick;
  for (const V3& d : dirs) {
    int best = 0;
    double bs = -INFINITY;
    for (size_t i = 0; i < pts.size(); i++) {
      double s = dot(d, pts[i]);
      if (s > bs) bs = s, best = (int)i;
    }
    pick.push_back(best);
  }
  std::sort(pick.begin(), pick.end());
  pick.erase(std::unique(pick.begin(), pick.end()), pick.end());
  std::vector<V3> out;
  for (int i : pick) out.push_back(pts[i]);
  return out;
}

struct Grid {
  int nx, ny, nz;
  V3 o;  // 칸 (0,0,0) 의 아래 모서리
  double v;
  int idx(int i, int j, int k) const { return (k * ny + j) * nx + i; }
  void ijk(int id, int& i, int& j, int& k) const {
    i = id % nx;
    j = (id / nx) % ny;
    k = id / (nx * ny);
  }
};

struct Part {
  std::vector<int> vox;
  int lo[3], hi[3];
  double conc;  // 칸 단위
};

struct Ctx {
  Grid g;
  std::vector<uint8_t> surf, solid;
  std::vector<int> dist;  // 빈 칸 → 가장 가까운 재료 칸까지(칸), 재료 칸 = 0
  std::vector<V3> dirs;
};

static void bounds(const Ctx& c, Part& p) {
  for (int a = 0; a < 3; a++) p.lo[a] = INT32_MAX, p.hi[a] = -1;
  for (int id : p.vox) {
    int q[3];
    c.g.ijk(id, q[0], q[1], q[2]);
    for (int a = 0; a < 3; a++) p.lo[a] = std::min(p.lo[a], q[a]), p.hi[a] = std::max(p.hi[a], q[a]);
  }
}

// 칸 목록의 오목함(칸 단위): 칸 가운데의 볼록 껍질이 덮는 빈 칸 가운데 재료에서 가장 먼 거리
static double concavity(const Ctx& c, const std::vector<int>& vox, const int lo[3], const int hi[3]) {
  size_t nd = c.dirs.size();
  std::vector<double> h(nd, -INFINITY);
  for (int id : vox) {
    int i, j, k;
    c.g.ijk(id, i, j, k);
    for (size_t d = 0; d < nd; d++) h[d] = std::max(h[d], c.dirs[d][0] * i + c.dirs[d][1] * j + c.dirs[d][2] * k);
  }
  int worst = 0;
  for (int k = lo[2]; k <= hi[2]; k++)
    for (int j = lo[1]; j <= hi[1]; j++)
      for (int i = lo[0]; i <= hi[0]; i++) {
        int id = c.g.idx(i, j, k);
        if (c.solid[id] || c.dist[id] <= worst) continue;
        bool in = true;
        for (size_t d = 0; d < nd && in; d++) in = c.dirs[d][0] * i + c.dirs[d][1] * j + c.dirs[d][2] * k <= h[d] + 1e-9;
        if (in) worst = c.dist[id];
      }
  return worst;
}

// 칸 목록을 이어진 덩어리(26 이웃)로. mark: 칸마다 표시(호출 사이에 stamp 로 구분)
static std::vector<Part> components(const Ctx& c, const std::vector<int>& vox, std::vector<int>& mark, int& stamp) {
  int in = ++stamp;
  for (int id : vox) mark[id] = in;
  std::vector<Part> out;
  for (int seed : vox) {
    if (mark[seed] != in) continue;
    int done = ++stamp;
    Part p;
    std::vector<int> st{seed};
    mark[seed] = done;
    while (!st.empty()) {
      int id = st.back();
      st.pop_back();
      p.vox.push_back(id);
      int i, j, k;
      c.g.ijk(id, i, j, k);
      for (int dk = -1; dk <= 1; dk++)
        for (int dj = -1; dj <= 1; dj++)
          for (int di = -1; di <= 1; di++) {
            int a = i + di, b = j + dj, e = k + dk;
            if (a < 0 || b < 0 || e < 0 || a >= c.g.nx || b >= c.g.ny || e >= c.g.nz) continue;
            int n = c.g.idx(a, b, e);
            if (mark[n] == in) mark[n] = done, st.push_back(n);
          }
    }
    bounds(c, p);
    p.conc = concavity(c, p.vox, p.lo, p.hi);
    out.push_back(std::move(p));
  }
  return out;
}

}  // namespace

struct pp_pieces {
  std::vector<std::vector<V3>> pts;
  std::vector<double> weight;
};

extern "C" int pp_decomp_version(void) { return PP_DECOMP_VERSION; }

extern "C" pp_pieces* pp_decompose(const double* tris, int ntri, double voxel, double tol, int maxpiece) {
  if (!tris || ntri <= 0) return nullptr;
  V3 lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY};
  for (int t = 0; t < 3 * ntri; t++)
    for (int a = 0; a < 3; a++) lo[a] = std::min(lo[a], tris[3 * t + a]), hi[a] = std::max(hi[a], tris[3 * t + a]);
  double ext = std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]});
  if (!(ext > 0)) return nullptr;
  Ctx c;
  double v = voxel > 0 ? voxel : std::max(0.002, ext / 128);
  c.g.v = v;
  // 둘레 두 칸 여백: 칸 경계에 딱 놓인 면(컵 테)이 경계 양쪽 칸을 다 막아도 바깥이 한 칸 남는다
  c.g.o = {lo[0] - 2 * v, lo[1] - 2 * v, lo[2] - 2 * v};
  c.g.nx = (int)std::ceil((hi[0] - lo[0]) / v) + 4;
  c.g.ny = (int)std::ceil((hi[1] - lo[1]) / v) + 4;
  c.g.nz = (int)std::ceil((hi[2] - lo[2]) / v) + 4;
  const Grid& g = c.g;
  size_t N = (size_t)g.nx * g.ny * g.nz;
  c.surf.assign(N, 0);
  auto box_lo = [&](int i, int j, int k) { return V3{g.o[0] + i * v, g.o[1] + j * v, g.o[2] + k * v}; };
  // 삼각형마다 겹치는 칸: f(삼각형, 칸)
  auto each_overlap = [&](auto&& f) {
    for (int t = 0; t < ntri; t++) {
      const double* p = tris + 9 * t;
      V3 tv[3] = {{p[0], p[1], p[2]}, {p[3], p[4], p[5]}, {p[6], p[7], p[8]}};
      int a0[3], a1[3];
      for (int a = 0; a < 3; a++) {
        double mn = std::min({tv[0][a], tv[1][a], tv[2][a]}), mx = std::max({tv[0][a], tv[1][a], tv[2][a]});
        int n = a == 0 ? g.nx : a == 1 ? g.ny : g.nz;
        a0[a] = std::max(0, (int)std::floor((mn - g.o[a]) / v));
        a1[a] = std::min(n - 1, (int)std::floor((mx - g.o[a]) / v));
      }
      for (int k = a0[2]; k <= a1[2]; k++)
        for (int j = a0[1]; j <= a1[1]; j++)
          for (int i = a0[0]; i <= a1[0]; i++) {
            V3 b = box_lo(i, j, k), cc{b[0] + v / 2, b[1] + v / 2, b[2] + v / 2};
            V3 r[3] = {sub(tv[0], cc), sub(tv[1], cc), sub(tv[2], cc)};
            if (tri_box(r, v / 2 * (1 + 1e-9))) f(tv, g.idx(i, j, k), b);
          }
    }
  };
  each_overlap([&](const V3*, int id, V3) { c.surf[id] = 1; });
  // 바깥 채우기(6 이웃, 여백 모서리에서)
  std::vector<uint8_t> out(N, 0);
  std::vector<int> st{0};
  out[0] = 1;
  while (!st.empty()) {
    int id = st.back();
    st.pop_back();
    int i, j, k;
    g.ijk(id, i, j, k);
    const int nb[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    for (auto& d : nb) {
      int a = i + d[0], b = j + d[1], e = k + d[2];
      if (a < 0 || b < 0 || e < 0 || a >= g.nx || b >= g.ny || e >= g.nz) continue;
      int n = g.idx(a, b, e);
      if (!out[n] && !c.surf[n]) out[n] = 1, st.push_back(n);
    }
  }
  c.solid.resize(N);
  for (size_t i = 0; i < N; i++) c.solid[i] = !out[i];
  // 재료까지 거리(26 이웃 너비 우선)
  c.dist.assign(N, -1);
  std::vector<int> q;
  q.reserve(N);
  for (size_t i = 0; i < N; i++)
    if (c.solid[i]) c.dist[i] = 0, q.push_back((int)i);
  for (size_t h = 0; h < q.size(); h++) {
    int id = q[h], i, j, k;
    g.ijk(id, i, j, k);
    for (int dk = -1; dk <= 1; dk++)
      for (int dj = -1; dj <= 1; dj++)
        for (int di = -1; di <= 1; di++) {
          int a = i + di, b = j + dj, e = k + dk;
          if (a < 0 || b < 0 || e < 0 || a >= g.nx || b >= g.ny || e >= g.nz) continue;
          int n = g.idx(a, b, e);
          if (c.dist[n] < 0) c.dist[n] = c.dist[id] + 1, q.push_back(n);
        }
  }
  c.dirs = directions(60);
  // 나누기
  std::vector<int> all;
  for (size_t i = 0; i < N; i++)
    if (c.solid[i]) all.push_back((int)i);
  std::vector<int> mark(N, 0);
  int stamp = 0;
  std::vector<Part> parts = components(c, all, mark, stamp);
  // 칸 찍기 계단(1 칸)은 오목함이 아니다
  double tolv = std::max(tol / v, 1.5);
  int nthr = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
  // 나누기는 상한의 4 배까지(뒤에서 합치기로 줄인다)
  while ((int)parts.size() < 4 * std::max(1, maxpiece)) {
    int w = -1;
    for (size_t i = 0; i < parts.size(); i++)
      if (parts[i].conc > tolv && parts[i].vox.size() >= 8 && (w < 0 || parts[i].conc > parts[w].conc)) w = (int)i;
    if (w < 0) break;
    Part& p = parts[w];
    // 후보 평면: 축마다 15 자리(조각 상자 1/16 … 15/16)
    struct Cand {
      int axis, at;
      double score;
      long bal;
    };
    std::vector<Cand> cs;
    for (int a = 0; a < 3; a++) {
      int span = p.hi[a] - p.lo[a] + 1;
      if (span < 2) continue;
      for (int s = 1; s <= 15; s++) {
        int at = p.lo[a] + (int)std::lround(span * s / 16.0);
        if (at <= p.lo[a] || at > p.hi[a]) continue;
        if (std::any_of(cs.begin(), cs.end(), [&](const Cand& x) { return x.axis == a && x.at == at; })) continue;
        cs.push_back({a, at, INFINITY, 0});
      }
    }
    if (cs.empty()) {
      p.conc = 0;
      continue;
    }
    auto eval = [&](Cand& cd) {
      std::vector<int> L, R;
      for (int id : p.vox) {
        int q3[3];
        g.ijk(id, q3[0], q3[1], q3[2]);
        (q3[cd.axis] < cd.at ? L : R).push_back(id);
      }
      int l0[3], l1[3], r0[3], r1[3];
      for (int a = 0; a < 3; a++) l0[a] = r0[a] = p.lo[a], l1[a] = r1[a] = p.hi[a];
      l1[cd.axis] = cd.at - 1;
      r0[cd.axis] = cd.at;
      cd.score = std::max(concavity(c, L, l0, l1), concavity(c, R, r0, r1));
      cd.bal = std::labs((long)L.size() - (long)R.size());
    };
    std::vector<std::thread> th;
    for (int t = 0; t < nthr; t++)
      th.emplace_back([&, t] {
        for (size_t i = t; i < cs.size(); i += nthr) eval(cs[i]);
      });
    for (auto& x : th) x.join();
    const Cand& b = *std::min_element(cs.begin(), cs.end(), [](const Cand& x, const Cand& y) {
      return x.score < y.score || (x.score == y.score && x.bal < y.bal);
    });
    std::vector<int> L, R;
    for (int id : p.vox) {
      int q3[3];
      g.ijk(id, q3[0], q3[1], q3[2]);
      (q3[b.axis] < b.at ? L : R).push_back(id);
    }
    parts.erase(parts.begin() + w);
    for (auto* side : {&L, &R})
      for (Part& np : components(c, *side, mark, stamp)) parts.push_back(std::move(np));
  }
  // 합치기: 맞닿은 두 조각을 합친 오목함이 가장 작은 쌍부터, 허용 안이거나 조각이 상한보다 많으면 합친다
  std::vector<int> label(N, -1);
  for (size_t i = 0; i < parts.size(); i++)
    for (int id : parts[i].vox) label[id] = (int)i;
  std::vector<std::set<int>> nbr(parts.size());
  for (size_t id = 0; id < N; id++) {
    if (label[id] < 0) continue;
    int i, j, k;
    g.ijk((int)id, i, j, k);
    int nb[3] = {i + 1 < g.nx ? g.idx(i + 1, j, k) : -1, j + 1 < g.ny ? g.idx(i, j + 1, k) : -1, k + 1 < g.nz ? g.idx(i, j, k + 1) : -1};
    for (int n : nb)
      if (n >= 0 && label[n] >= 0 && label[n] != label[id]) nbr[label[id]].insert(label[n]), nbr[label[n]].insert(label[id]);
  }
  auto merged_conc = [&](int a, int b) {
    std::vector<int> u = parts[a].vox;
    u.insert(u.end(), parts[b].vox.begin(), parts[b].vox.end());
    int lo3[3], hi3[3];
    for (int x = 0; x < 3; x++) lo3[x] = std::min(parts[a].lo[x], parts[b].lo[x]), hi3[x] = std::max(parts[a].hi[x], parts[b].hi[x]);
    return concavity(c, u, lo3, hi3);
  };
  std::map<std::pair<int, int>, double> pc;
  auto fill = [&](std::vector<std::pair<int, int>> todo) {
    std::vector<double> r(todo.size());
    std::vector<std::thread> th;
    for (int t = 0; t < nthr; t++)
      th.emplace_back([&, t] {
        for (size_t i = t; i < todo.size(); i += nthr) r[i] = merged_conc(todo[i].first, todo[i].second);
      });
    for (auto& x : th) x.join();
    for (size_t i = 0; i < todo.size(); i++) pc[todo[i]] = r[i];
  };
  {
    std::vector<std::pair<int, int>> todo;
    for (size_t a = 0; a < nbr.size(); a++)
      for (int b : nbr[a])
        if ((int)a < b) todo.push_back({(int)a, b});
    fill(todo);
  }
  std::vector<uint8_t> dead(parts.size(), 0);
  int alive = (int)parts.size();
  while (!pc.empty()) {
    auto best = pc.begin();
    for (auto it = pc.begin(); it != pc.end(); ++it) {
      size_t sz = parts[it->first.first].vox.size() + parts[it->first.second].vox.size();
      size_t bz = parts[best->first.first].vox.size() + parts[best->first.second].vox.size();
      if (it->second < best->second || (it->second == best->second && sz < bz)) best = it;
    }
    if (best->second > tolv && alive <= std::max(1, maxpiece)) break;
    int a = best->first.first, b = best->first.second;
    double cc = best->second;
    for (int n : nbr[b]) pc.erase({std::min(n, b), std::max(n, b)});
    for (int n : nbr[a]) pc.erase({std::min(n, a), std::max(n, a)});
    parts[a].vox.insert(parts[a].vox.end(), parts[b].vox.begin(), parts[b].vox.end());
    for (int x = 0; x < 3; x++) parts[a].lo[x] = std::min(parts[a].lo[x], parts[b].lo[x]), parts[a].hi[x] = std::max(parts[a].hi[x], parts[b].hi[x]);
    parts[a].conc = cc;
    parts[b].vox.clear();
    dead[b] = 1;
    alive--;
    for (int n : nbr[b]) {
      nbr[n].erase(b);
      if (n != a) nbr[n].insert(a), nbr[a].insert(n);
    }
    nbr[a].erase(b);
    nbr[b].clear();
    std::vector<std::pair<int, int>> todo;
    for (int n : nbr[a]) todo.push_back({std::min(n, a), std::max(n, a)});
    fill(todo);
  }
  {
    std::vector<Part> kept;
    for (size_t i = 0; i < parts.size(); i++)
      if (!dead[i]) kept.push_back(std::move(parts[i]));
    parts.swap(kept);
  }
  // 조각 점
  std::fill(label.begin(), label.end(), -1);
  for (size_t i = 0; i < parts.size(); i++)
    for (int id : parts[i].vox) label[id] = (int)i;
  std::vector<std::vector<V3>> pts(parts.size());
  each_overlap([&](const V3* tv, int id, V3 b) {
    if (label[id] < 0) return;
    for (const V3& p : clip_box({tv[0], tv[1], tv[2]}, b, {b[0] + v, b[1] + v, b[2] + v})) pts[label[id]].push_back(p);
  });
  auto corners = [&](int id, std::vector<V3>& o) {
    int i, j, k;
    g.ijk(id, i, j, k);
    V3 b = box_lo(i, j, k);
    for (int m = 0; m < 8; m++) o.push_back({b[0] + (m & 1) * v, b[1] + (m >> 1 & 1) * v, b[2] + (m >> 2 & 1) * v});
  };
  for (size_t i = 0; i < N; i++)
    if (c.solid[i] && !c.surf[i] && label[i] >= 0) corners((int)i, pts[label[i]]);
  auto sdirs = directions(96);
  auto* r = new pp_pieces;
  for (size_t i = 0; i < parts.size(); i++) {
    std::vector<V3> s = pts[i].size() >= 4 ? support(pts[i], sdirs) : std::vector<V3>{};
    // 얇은(거의 평평한) 조각: MuJoCo 볼록 껍질이 되도록 칸 상자 모서리를 더한다
    double thin = INFINITY;
    for (const V3& d : c.dirs) {
      double a = -INFINITY, bmin = INFINITY;
      for (const V3& p : s) a = std::max(a, dot(d, p)), bmin = std::min(bmin, dot(d, p));
      thin = std::min(thin, a - bmin);
    }
    if (s.size() < 4 || !(thin > 0.3 * v)) {
      for (int id : parts[i].vox) corners(id, pts[i]);
      s = support(pts[i], sdirs);
    }
    r->pts.push_back(std::move(s));
    r->weight.push_back((double)parts[i].vox.size());
  }
  return r;
}

extern "C" int pp_pieces_count(const pp_pieces* p) { return p ? (int)p->pts.size() : 0; }

extern "C" int pp_pieces_get(const pp_pieces* p, int i, double* pts, int cap, double* weight) {
  if (!p || i < 0 || i >= (int)p->pts.size()) return -1;
  const auto& s = p->pts[i];
  if (pts)
    for (int k = 0; k < (int)s.size() && k < cap; k++)
      for (int a = 0; a < 3; a++) pts[3 * k + a] = s[k][a];
  if (weight) *weight = p->weight[i];
  return (int)s.size();
}

extern "C" void pp_pieces_free(pp_pieces* p) { delete p; }
