// 3D 볼록 껍질(점진 추가) · 볼록 분해(복셀 재귀 자르기, V-HACD 식 오목도)
#include <algorithm>
#include <deque>
#include <numeric>
#include <queue>
#include <random>
#include <set>
#include <unordered_set>

#include "geom.hpp"
#include "grid.hpp"

namespace s3d {

std::vector<V3> convex_hull(const std::vector<V3>& pts, std::vector<std::array<int, 3>>& out_f) {
  out_f.clear();
  int n = (int)pts.size();
  if (n < 4) return {};
  V3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
  for (auto& p : pts)
    for (int k = 0; k < 3; k++) lo[k] = std::min(lo[k], p[k]), hi[k] = std::max(hi[k], p[k]);
  double scale = norm(hi - lo);
  double eps = 1e-10 * scale;
  // 처음 사면체
  int i0 = 0, i1 = -1, i2 = -1, i3 = -1;
  for (int i = 0; i < n; i++)
    if (pts[i][0] < pts[i0][0]) i0 = i;
  double best = 0;
  for (int i = 0; i < n; i++)
    if (norm(pts[i] - pts[i0]) > best) best = norm(pts[i] - pts[i0]), i1 = i;
  best = 0;
  for (int i = 0; i < n; i++) {
    double a = norm(cross(pts[i1] - pts[i0], pts[i] - pts[i0]));
    if (a > best) best = a, i2 = i;
  }
  if (i1 < 0 || i2 < 0 || best < eps * scale) return {};
  V3 nrm = cross(pts[i1] - pts[i0], pts[i2] - pts[i0]);
  best = 0;
  for (int i = 0; i < n; i++) {
    double d = std::fabs(dot(nrm, pts[i] - pts[i0]));
    if (d > best) best = d, i3 = i;
  }
  if (i3 < 0 || best < eps * scale * scale) return {};
  struct F { int a, b, c; V3 n; double d; bool alive; };
  std::vector<F> fs;
  auto mk = [&](int a, int b, int c) {
    V3 nn = normalized(cross(pts[b] - pts[a], pts[c] - pts[a]));
    fs.push_back({a, b, c, nn, dot(nn, pts[a]), true});
  };
  if (dot(nrm, pts[i3] - pts[i0]) > 0) std::swap(i1, i2);
  mk(i0, i1, i2);
  mk(i0, i3, i1);
  mk(i1, i3, i2);
  mk(i2, i3, i0);
  std::vector<int> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::mt19937 rng(1);
  std::shuffle(order.begin(), order.end(), rng);
  for (int pi : order) {
    if (pi == i0 || pi == i1 || pi == i2 || pi == i3) continue;
    const V3& p = pts[pi];
    std::vector<int> vis;
    for (int fi = 0; fi < (int)fs.size(); fi++)
      if (fs[fi].alive && dot(fs[fi].n, p) - fs[fi].d > eps) vis.push_back(fi);
    if (vis.empty()) continue;
    std::set<std::pair<int, int>> ed;
    for (int fi : vis) {
      auto& f = fs[fi];
      ed.insert({f.a, f.b}), ed.insert({f.b, f.c}), ed.insert({f.c, f.a});
      f.alive = false;
    }
    for (auto& e : ed)
      if (!ed.count({e.second, e.first})) mk(e.first, e.second, pi);
  }
  std::vector<int> map(n, -1);
  std::vector<V3> hv;
  for (auto& f : fs) {
    if (!f.alive) continue;
    std::array<int, 3> t{f.a, f.b, f.c};
    for (auto& x : t) {
      if (map[x] < 0) map[x] = (int)hv.size(), hv.push_back(pts[x]);
      x = map[x];
    }
    out_f.push_back(t);
  }
  return hv;
}

static double hull_volume(const std::vector<V3>& v, const std::vector<std::array<int, 3>>& f) {
  double s = 0;
  for (auto& t : f) s += dot(v[t[0]], cross(v[t[1]], v[t[2]]));
  return s / 6.0;
}

namespace {
struct Part {
  std::vector<int> cells;  // 격자 칸 번호
  std::vector<V3> pts;     // 껍질 점
  double vol = 0, hull_vol = 0;
  std::vector<V3> hv;
  std::vector<std::array<int, 3>> hf;
};
}  // namespace

std::vector<Mesh> convex_decomp(const Mesh& in, int res, int max_hulls, int max_verts, double concavity) {
  Grid g = voxelize_solid(in, res, 1, false);
  double h3 = g.h * g.h * g.h;
  std::vector<int> owner(g.occ.size(), -1);
  // 메쉬 꼭짓점을 칸에 나눔(겉면을 정확히)
  std::vector<std::vector<int>> cell_verts(g.occ.size());
  for (int i = 0; i < (int)in.v.size(); i++) {
    int x = (int)std::lround((in.v[i][0] - g.o[0]) / g.h), y = (int)std::lround((in.v[i][1] - g.o[1]) / g.h),
        z = (int)std::lround((in.v[i][2] - g.o[2]) / g.h);
    if (g.in(x, y, z)) cell_verts[g.id(x, y, z)].push_back(i);
  }
  // 칸마다 칸 가운데에서 가장 먼 꼭짓점 2 개만(껍질에 쓰이는 것은 바깥쪽)
  for (size_t c = 0; c < cell_verts.size(); c++) {
    auto& l = cell_verts[c];
    if (l.size() <= 2) continue;
    V3 cc = g.pos((int)c);
    std::partial_sort(l.begin(), l.begin() + 2, l.end(), [&](int a, int b) { return norm(in.v[a] - cc) > norm(in.v[b] - cc); });
    l.resize(2);
  }
  const int d6[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
  auto build = [&](Part& p, int tag, bool verts = true) {
    for (int c : p.cells) owner[c] = tag;
    p.pts.clear();
    for (int c : p.cells) {
      int x = c % g.n[0], y = (c / g.n[0]) % g.n[1], z = c / (g.n[0] * g.n[1]);
      bool boundary = false;
      for (auto& d : d6) {
        int a = x + d[0], b = y + d[1], cc = z + d[2];
        if (!g.in(a, b, cc) || owner[g.id(a, b, cc)] != tag) boundary = true;
      }
      if (boundary) p.pts.push_back(g.pos(c));
      if (verts)
        for (int vi : cell_verts[c]) p.pts.push_back(in.v[vi]);
    }
    p.vol = p.cells.size() * h3;
    p.hv = convex_hull(p.pts, p.hf);
    p.hull_vol = p.hv.empty() ? 0 : hull_volume(p.hv, p.hf);
    if (!verts) {  // 칸 가운데 껍질 → 칸 전체 껍질 부피(정육면체 h 와 민코프스키 합의 1 차 근사)
      double add = 0;
      for (auto& t : p.hf) {
        V3 n = cross(p.hv[t[1]] - p.hv[t[0]], p.hv[t[2]] - p.hv[t[0]]);
        add += 0.5 * (std::fabs(n[0]) + std::fabs(n[1]) + std::fabs(n[2]));
      }
      p.hull_vol += add * g.h / 2;
      if (p.hv.empty()) p.hull_vol = p.vol;
    }
  };
  // 연결 성분으로 나눔
  auto components = [&](const std::vector<int>& cells, int tag) {
    for (int c : cells) owner[c] = tag;
    std::vector<std::vector<int>> comps;
    for (int c : cells) {
      if (owner[c] != tag) continue;
      std::vector<int> comp{c};
      owner[c] = -2;
      for (size_t k = 0; k < comp.size(); k++) {
        int i = comp[k], x = i % g.n[0], y = (i / g.n[0]) % g.n[1], z = i / (g.n[0] * g.n[1]);
        for (auto& d : d6) {
          int a = x + d[0], b = y + d[1], cc = z + d[2];
          if (!g.in(a, b, cc)) continue;
          int j = g.id(a, b, cc);
          if (owner[j] == tag) owner[j] = -2, comp.push_back(j);
        }
      }
      comps.push_back(std::move(comp));
    }
    return comps;
  };
  std::vector<int> all;
  for (int i = 0; i < (int)g.occ.size(); i++)
    if (g.occ[i]) all.push_back(i);
  double total = all.size() * h3;
  int next_tag = 0;
  std::vector<Part> parts;
  for (auto& c : components(all, next_tag++)) {
    Part p;
    p.cells = std::move(c);
    build(p, next_tag++, false);
    parts.push_back(std::move(p));
  }
  auto conc = [&](const Part& p) { return (p.hull_vol - p.vol) / total; };
  while ((int)parts.size() < max_hulls) {
    int worst = -1;
    double wc = concavity;
    for (int i = 0; i < (int)parts.size(); i++)
      if (parts[i].cells.size() > 8 && conc(parts[i]) > wc) wc = conc(parts[i]), worst = i;
    if (worst < 0) break;
    Part P = parts[worst];
    // 축 평면 후보에서 두 쪽 껍질 부피 합이 가장 작은 자르기
    int lo[3] = {1 << 30, 1 << 30, 1 << 30}, hi[3] = {-1, -1, -1};
    for (int c : P.cells) {
      int xyz[3] = {c % g.n[0], (c / g.n[0]) % g.n[1], c / (g.n[0] * g.n[1])};
      for (int k = 0; k < 3; k++) lo[k] = std::min(lo[k], xyz[k]), hi[k] = std::max(hi[k], xyz[k]);
    }
    double best = 1e300;
    int bax = -1, bcut = 0;
    for (int ax = 0; ax < 3; ax++) {
      int span = hi[ax] - lo[ax];
      if (span < 2) continue;
      int steps = std::min(span - 1, 12);
      for (int s = 1; s <= steps; s++) {
        int cut = lo[ax] + (int)std::lround((double)s * span / (steps + 1));
        Part A, B;
        for (int c : P.cells) {
          int xyz[3] = {c % g.n[0], (c / g.n[0]) % g.n[1], c / (g.n[0] * g.n[1])};
          (xyz[ax] < cut ? A : B).cells.push_back(c);
        }
        if (A.cells.empty() || B.cells.empty()) continue;
        build(A, next_tag++, false);
        build(B, next_tag++, false);
        double cost = A.hull_vol + B.hull_vol;
        if (cost < best) best = cost, bax = ax, bcut = cut;
      }
    }
    if (bax < 0 || best >= P.hull_vol * 0.999) {
      // 더 나눠도 줄지 않음: 이 조각은 그대로 두고 표시(오목도 0 으로 봄)
      parts[worst].hull_vol = parts[worst].vol;
      continue;
    }
    std::vector<int> ca, cb;
    for (int c : P.cells) {
      int xyz[3] = {c % g.n[0], (c / g.n[0]) % g.n[1], c / (g.n[0] * g.n[1])};
      (xyz[bax] < bcut ? ca : cb).push_back(c);
    }
    parts.erase(parts.begin() + worst);
    for (auto* cs : {&ca, &cb})
      for (auto& c : components(*cs, next_tag++)) {
        Part p;
        p.cells = std::move(c);
        build(p, next_tag++, false);
        parts.push_back(std::move(p));
      }
  }
  // 아주 작은 조각(전체의 0.2% 미만)은 버림 — 이웃 껍질이 덮음
  std::vector<Mesh> out;
  for (auto& p : parts) {
    build(p, next_tag++, true);  // 내보낼 껍질: 칸 가운데 + 메쉬 꼭짓점
    if (p.vol < 0.002 * total || p.hv.size() < 4) continue;
    std::vector<V3> hv = p.hv;
    std::vector<std::array<int, 3>> hf = p.hf;
    if ((int)hv.size() > max_verts) {  // 가장 먼 점 표본으로 줄여 다시 껍질
      std::vector<V3> sel{hv[0]};
      std::vector<double> d(hv.size(), 1e300);
      while ((int)sel.size() < max_verts) {
        int bi = 0;
        for (size_t i = 0; i < hv.size(); i++) {
          d[i] = std::min(d[i], norm(hv[i] - sel.back()));
          if (d[i] > d[bi]) bi = (int)i;
        }
        sel.push_back(hv[bi]);
      }
      hv = convex_hull(sel, hf);
      if (hv.size() < 4) continue;
    }
    Mesh m;
    m.v = hv;
    m.f = hf;
    out.push_back(std::move(m));
  }
  return out;
}

}  // namespace s3d
