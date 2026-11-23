// QEM 모서리 접기 간소화(Garland–Heckbert). 링크 조건 · 면 뒤집힘 검사로 닫힌 다양체를 유지
#include <algorithm>
#include <queue>

#include "geom.hpp"

namespace s3d {

namespace {
struct Q {
  double a[10] = {};  // 대칭 4×4 위 삼각: aa ab ac ad bb bc bd cc cd dd
  void add_plane(double A, double B, double C, double D, double w) {
    double p[4] = {A, B, C, D};
    int k = 0;
    for (int i = 0; i < 4; i++)
      for (int j = i; j < 4; j++) a[k++] += w * p[i] * p[j];
  }
  Q operator+(const Q& o) const {
    Q r;
    for (int i = 0; i < 10; i++) r.a[i] = a[i] + o.a[i];
    return r;
  }
  double eval(V3 v) const {
    double x = v[0], y = v[1], z = v[2];
    return a[0] * x * x + 2 * a[1] * x * y + 2 * a[2] * x * z + 2 * a[3] * x + a[4] * y * y + 2 * a[5] * y * z + 2 * a[6] * y +
           a[7] * z * z + 2 * a[8] * z + a[9];
  }
  bool optimum(V3& out) const {
    double m[3][3] = {{a[0], a[1], a[2]}, {a[1], a[4], a[5]}, {a[2], a[5], a[7]}};
    double b[3] = {-a[3], -a[6], -a[8]};
    double det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
                 m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    double sc = std::fabs(m[0][0]) + std::fabs(m[1][1]) + std::fabs(m[2][2]);
    if (std::fabs(det) < 1e-12 * sc * sc * sc || sc == 0) return false;
    auto d3 = [&](int col) {
      double t[3][3];
      for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) t[i][j] = j == col ? b[i] : m[i][j];
      return t[0][0] * (t[1][1] * t[2][2] - t[1][2] * t[2][1]) - t[0][1] * (t[1][0] * t[2][2] - t[1][2] * t[2][0]) +
             t[0][2] * (t[1][0] * t[2][1] - t[1][1] * t[2][0]);
    };
    out = {d3(0) / det, d3(1) / det, d3(2) / det};
    return true;
  }
};
struct Cand {
  double cost;
  int u, v, vu, vv;
  V3 p;
  bool operator<(const Cand& o) const { return cost > o.cost; }
};
}  // namespace

Mesh simplify(const Mesh& in, int target_faces) {
  Mesh m = in;
  int nv = (int)m.v.size();
  if ((int)m.f.size() <= target_faces) return m;
  std::vector<Q> q(nv);
  std::vector<std::vector<int>> vf(nv);
  std::vector<uint8_t> falive(m.f.size(), 1), valive(nv, 1);
  std::vector<int> ver(nv, 0);
  for (int fi = 0; fi < (int)m.f.size(); fi++) {
    auto& f = m.f[fi];
    V3 n = cross(m.v[f[1]] - m.v[f[0]], m.v[f[2]] - m.v[f[0]]);
    double area = norm(n);
    if (area > 0) {
      n = n * (1 / area);
      double d = -dot(n, m.v[f[0]]);
      for (int k = 0; k < 3; k++) q[f[k]].add_plane(n[0], n[1], n[2], d, area);
    }
    for (int k = 0; k < 3; k++) vf[f[k]].push_back(fi);
  }
  auto neighbors = [&](int u, std::vector<int>& out) {
    out.clear();
    for (int fi : vf[u])
      if (falive[fi])
        for (int k = 0; k < 3; k++)
          if (m.f[fi][k] != u) out.push_back(m.f[fi][k]);
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
  };
  std::priority_queue<Cand> heap;
  auto push = [&](int u, int v) {
    Q s = q[u] + q[v];
    V3 p;
    if (!s.optimum(p)) {
      V3 c[3] = {m.v[u], m.v[v], (m.v[u] + m.v[v]) * 0.5};
      double best = 1e300;
      for (auto& x : c)
        if (s.eval(x) < best) best = s.eval(x), p = x;
    } else {
      // 최적점이 모서리에서 너무 멀면 중점
      double L = norm(m.v[u] - m.v[v]);
      if (norm(p - (m.v[u] + m.v[v]) * 0.5) > 2 * L + 1e-12) p = (m.v[u] + m.v[v]) * 0.5;
    }
    heap.push({std::max(0.0, s.eval(p)), u, v, ver[u], ver[v], p});
  };
  std::vector<int> nb, nbv;
  for (int u = 0; u < nv; u++) {
    neighbors(u, nb);
    for (int v : nb)
      if (u < v) push(u, v);
  }
  int faces = (int)m.f.size();
  while (faces > target_faces && !heap.empty()) {
    Cand c = heap.top();
    heap.pop();
    int u = c.u, v = c.v;
    if (!valive[u] || !valive[v] || ver[u] != c.vu || ver[v] != c.vv) continue;
    // 링크 조건: 공통 이웃 = uv 를 낀 두 면의 맞은편 꼭짓점
    neighbors(u, nb);
    neighbors(v, nbv);
    std::vector<int> common;
    std::set_intersection(nb.begin(), nb.end(), nbv.begin(), nbv.end(), std::back_inserter(common));
    int shared = 0;
    for (int fi : vf[u])
      if (falive[fi]) {
        auto& f = m.f[fi];
        if (f[0] == v || f[1] == v || f[2] == v) shared++;
      }
    if (shared != 2 || common.size() != 2) continue;
    // 면 뒤집힘 · 납작함 검사
    bool bad = false;
    for (int w : {u, v}) {
      for (int fi : vf[w]) {
        if (!falive[fi]) continue;
        auto f = m.f[fi];
        if ((f[0] == u || f[1] == u || f[2] == u) && (f[0] == v || f[1] == v || f[2] == v)) continue;
        V3 n0 = cross(m.v[f[1]] - m.v[f[0]], m.v[f[2]] - m.v[f[0]]);
        for (int k = 0; k < 3; k++)
          if (f[k] == w) f[k] = -1;
        V3 P[3];
        for (int k = 0; k < 3; k++) P[k] = f[k] < 0 ? c.p : m.v[f[k]];
        V3 n1 = cross(P[1] - P[0], P[2] - P[0]);
        double l0 = norm(n0), l1 = norm(n1);
        if (l1 < 1e-20 || (l0 > 0 && dot(n0, n1) < 0.2 * l0 * l1)) {
          bad = true;
          break;
        }
      }
      if (bad) break;
    }
    if (bad) {
      continue;
    }
    // 접기: v → u
    for (int fi : vf[v]) {
      if (!falive[fi]) continue;
      auto& f = m.f[fi];
      if (f[0] == u || f[1] == u || f[2] == u) {
        falive[fi] = 0;
        faces--;
        continue;
      }
      for (int k = 0; k < 3; k++)
        if (f[k] == v) f[k] = u;
      vf[u].push_back(fi);
    }
    valive[v] = 0;
    m.v[u] = c.p;
    q[u] = q[u] + q[v];
    if (!m.label.empty()) m.label[u] = std::max(m.label[u], m.label[v]);
    ver[u]++;
    std::vector<int> live;
    for (int fi : vf[u])
      if (falive[fi]) live.push_back(fi);
    vf[u] = live;
    neighbors(u, nb);
    for (int w : nb) {
      ver[w]++;  // 이웃 비용도 바뀜: 이웃의 모서리를 다시 넣음
    }
    for (int w : nb) {
      neighbors(w, nbv);
      for (int x : nbv) push(w, x);
    }
  }
  Mesh o;
  o.v = m.v;
  o.label = m.label;
  for (size_t fi = 0; fi < m.f.size(); fi++)
    if (falive[fi]) o.f.push_back(m.f[fi]);
  remove_unused(o);
  return o;
}

}  // namespace s3d
