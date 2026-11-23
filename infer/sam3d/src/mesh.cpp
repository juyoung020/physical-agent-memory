// 메쉬 기본 · 복셀화 · 닫기(사면체 행진 + 원래 면에 붙이기)
#include <algorithm>
#include <cstring>
#include <cstdio>
#include <deque>
#include <map>
#include <unordered_map>

#include "geom.hpp"
#include "grid.hpp"

namespace s3d {

double volume(const Mesh& m) {
  double v = 0;
  for (auto& f : m.f) v += dot(m.v[f[0]], cross(m.v[f[1]], m.v[f[2]]));
  return v / 6.0;
}

bool is_watertight(const Mesh& m) {
  std::unordered_map<uint64_t, int> e;
  e.reserve(m.f.size() * 3);
  for (auto& f : m.f)
    for (int k = 0; k < 3; k++) {
      uint64_t a = f[k], b = f[(k + 1) % 3];
      e[(a << 32) | b]++;
    }
  for (auto& [k, c] : e) {
    if (c != 1) return false;  // 같은 방향 모서리가 두 번이면 뒤집힘 · 비다양체
    uint64_t r = ((k & 0xffffffffu) << 32) | (k >> 32);
    auto it = e.find(r);
    if (it == e.end() || it->second != 1) return false;
  }
  return !m.f.empty();
}

void bbox(const Mesh& m, V3& lo, V3& hi) {
  lo = {1e30, 1e30, 1e30};
  hi = {-1e30, -1e30, -1e30};
  for (auto& p : m.v)
    for (int k = 0; k < 3; k++) lo[k] = std::min(lo[k], p[k]), hi[k] = std::max(hi[k], p[k]);
}

// 대칭 3×3 고유분해(야코비)
void eig3(double A[3][3], double w[3], double V[3][3]) {
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) V[i][j] = i == j;
  for (int sweep = 0; sweep < 50; sweep++) {
    double off = A[0][1] * A[0][1] + A[0][2] * A[0][2] + A[1][2] * A[1][2];
    if (off < 1e-30) break;
    for (int p = 0; p < 3; p++)
      for (int q = p + 1; q < 3; q++) {
        if (std::fabs(A[p][q]) < 1e-300) continue;
        double th = (A[q][q] - A[p][p]) / (2 * A[p][q]);
        double t = (th >= 0 ? 1 : -1) / (std::fabs(th) + std::sqrt(th * th + 1));
        double c = 1 / std::sqrt(t * t + 1), s = t * c;
        for (int k = 0; k < 3; k++) {
          double akp = A[k][p], akq = A[k][q];
          A[k][p] = c * akp - s * akq;
          A[k][q] = s * akp + c * akq;
        }
        for (int k = 0; k < 3; k++) {
          double apk = A[p][k], aqk = A[q][k];
          A[p][k] = c * apk - s * aqk;
          A[q][k] = s * apk + c * aqk;
        }
        for (int k = 0; k < 3; k++) {
          double vkp = V[k][p], vkq = V[k][q];
          V[k][p] = c * vkp - s * vkq;
          V[k][q] = s * vkp + c * vkq;
        }
      }
  }
  for (int i = 0; i < 3; i++) w[i] = A[i][i];
}

std::array<double, 3> pca_extents(const Mesh& m) {
  // 표면 넓이 가중 점(면 중심)으로 주축을 잡고 꼭짓점 투영 범위
  V3 c{0, 0, 0};
  double aw = 0;
  for (auto& f : m.f) {
    double a = norm(cross(m.v[f[1]] - m.v[f[0]], m.v[f[2]] - m.v[f[0]]));
    c = c + (m.v[f[0]] + m.v[f[1]] + m.v[f[2]]) * (a / 3);
    aw += a;
  }
  if (aw <= 0) return {0, 0, 0};
  c = c * (1 / aw);
  double C[3][3] = {};
  for (auto& f : m.f) {  // 삼각형 위 고른 분포의 2 차 모멘트: A/12·(Σ dᵢdᵢᵀ + (Σdᵢ)(Σdᵢ)ᵀ)
    double a = norm(cross(m.v[f[1]] - m.v[f[0]], m.v[f[2]] - m.v[f[0]])) / 2;
    V3 d[3] = {m.v[f[0]] - c, m.v[f[1]] - c, m.v[f[2]] - c};
    V3 sd = d[0] + d[1] + d[2];
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++) C[i][j] += a / 12 * (d[0][i] * d[0][j] + d[1][i] * d[1][j] + d[2][i] * d[2][j] + sd[i] * sd[j]);
  }
  double w[3], V[3][3];
  eig3(C, w, V);
  std::array<double, 3> ext;
  for (int k = 0; k < 3; k++) {
    V3 ax{V[0][k], V[1][k], V[2][k]};
    double lo = 1e30, hi = -1e30;
    for (auto& p : m.v) {
      double t = dot(p, ax);
      lo = std::min(lo, t), hi = std::max(hi, t);
    }
    ext[k] = hi - lo;
  }
  std::sort(ext.begin(), ext.end(), std::greater<double>());
  return ext;
}

std::vector<V3> vertex_normals(const Mesh& m) {
  std::vector<V3> n(m.v.size(), V3{0, 0, 0});
  for (auto& f : m.f) {
    V3 fn = cross(m.v[f[1]] - m.v[f[0]], m.v[f[2]] - m.v[f[0]]);
    for (int k = 0; k < 3; k++) n[f[k]] = n[f[k]] + fn;
  }
  for (auto& x : n) x = normalized(x);
  return n;
}

std::vector<std::vector<int>> vertex_neighbors(const Mesh& m) {
  std::vector<std::vector<int>> nb(m.v.size());
  for (auto& f : m.f)
    for (int k = 0; k < 3; k++) {
      nb[f[k]].push_back(f[(k + 1) % 3]);
      nb[f[k]].push_back(f[(k + 2) % 3]);
    }
  for (auto& l : nb) {
    std::sort(l.begin(), l.end());
    l.erase(std::unique(l.begin(), l.end()), l.end());
  }
  return nb;
}

void remove_unused(Mesh& m) {
  std::vector<int> map(m.v.size(), -1);
  Mesh o;
  for (auto& f : m.f)
    for (int k = 0; k < 3; k++)
      if (map[f[k]] < 0) {
        map[f[k]] = (int)o.v.size();
        o.v.push_back(m.v[f[k]]);
        if (!m.label.empty()) o.label.push_back(m.label[f[k]]);
      }
  for (auto& f : m.f) o.f.push_back({map[f[0]], map[f[1]], map[f[2]]});
  m = std::move(o);
}

void weld(Mesh& m, double eps) {
  std::map<std::array<int64_t, 3>, int> cell;
  std::vector<int> map(m.v.size());
  Mesh o;
  for (size_t i = 0; i < m.v.size(); i++) {
    std::array<int64_t, 3> k{(int64_t)std::llround(m.v[i][0] / eps), (int64_t)std::llround(m.v[i][1] / eps),
                             (int64_t)std::llround(m.v[i][2] / eps)};
    auto it = cell.find(k);
    if (it == cell.end()) {
      it = cell.emplace(k, (int)o.v.size()).first;
      o.v.push_back(m.v[i]);
      if (!m.label.empty()) o.label.push_back(m.label[i]);
    }
    map[i] = it->second;
  }
  for (auto& f : m.f) {
    std::array<int, 3> g{map[f[0]], map[f[1]], map[f[2]]};
    if (g[0] != g[1] && g[1] != g[2] && g[0] != g[2]) o.f.push_back(g);
  }
  m = std::move(o);
}

// ---------- 복셀화 ----------
Grid voxelize_solid(const Mesh& m, int res, int pad, bool close_holes) {
  Grid g;
  V3 lo, hi;
  bbox(m, lo, hi);
  double ext = std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]});
  g.h = ext / res;
  for (int k = 0; k < 3; k++) {
    g.n[k] = (int)std::ceil((hi[k] - lo[k]) / g.h) + 1 + 2 * pad;
    g.o[k] = lo[k] - pad * g.h;
  }
  size_t N = (size_t)g.n[0] * g.n[1] * g.n[2];
  std::vector<uint8_t> surf(N, 0);
  // 면을 h/3 간격으로 표본 → 가장 가까운 마디를 표면으로
  for (auto& f : m.f) {
    V3 a = m.v[f[0]], b = m.v[f[1]], c = m.v[f[2]];
    double L = std::max({norm(b - a), norm(c - a), norm(c - b)});
    int s = std::max(1, (int)std::ceil(L / (g.h / 3)));
    for (int i = 0; i <= s; i++)
      for (int j = 0; i + j <= s; j++) {
        V3 p = a + (b - a) * ((double)i / s) + (c - a) * ((double)j / s);
        int x = (int)std::lround((p[0] - g.o[0]) / g.h), y = (int)std::lround((p[1] - g.o[1]) / g.h),
            z = (int)std::lround((p[2] - g.o[2]) / g.h);
        surf[g.id(x, y, z)] = 1;
      }
  }
  std::vector<uint8_t> wall = surf;
  if (close_holes) {  // 표면을 한 칸 불려 작은 구멍을 막음(뒤에서 한 칸 깎음)
    for (int z = 1; z < g.n[2] - 1; z++)
      for (int y = 1; y < g.n[1] - 1; y++)
        for (int x = 1; x < g.n[0] - 1; x++)
          if (surf[g.id(x, y, z)])
            for (int dz = -1; dz <= 1; dz++)
              for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++) wall[g.id(x + dx, y + dy, z + dz)] = 1;
  }
  // 바깥 채우기(6 이웃)
  std::vector<uint8_t> outside(N, 0);
  std::deque<int> q;
  q.push_back(0);
  outside[0] = 1;
  const int d6[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
  while (!q.empty()) {
    int i = q.front();
    q.pop_front();
    int x = i % g.n[0], y = (i / g.n[0]) % g.n[1], z = i / (g.n[0] * g.n[1]);
    for (auto& d : d6) {
      int a = x + d[0], b = y + d[1], c = z + d[2];
      if (!g.in(a, b, c)) continue;
      int j = g.id(a, b, c);
      if (!outside[j] && !wall[j]) outside[j] = 1, q.push_back(j);
    }
  }
  g.occ.assign(N, 0);
  for (size_t i = 0; i < N; i++) g.occ[i] = !outside[i];
  if (close_holes) {  // 한 칸 깎되 원래 표면 마디는 남김
    std::vector<uint8_t> o2 = g.occ;
    for (int z = 1; z < g.n[2] - 1; z++)
      for (int y = 1; y < g.n[1] - 1; y++)
        for (int x = 1; x < g.n[0] - 1; x++) {
          int i = g.id(x, y, z);
          if (!g.occ[i] || surf[i]) continue;
          for (auto& d : d6)
            if (!g.occ[g.id(x + d[0], y + d[1], z + d[2])]) {
              o2[i] = 0;
              break;
            }
        }
    g.occ = std::move(o2);
  }
  return g;
}

// ---------- 가장 가까운 면 위 점 ----------
static V3 closest_on_tri(V3 p, V3 a, V3 b, V3 c) {
  V3 ab = b - a, ac = c - a, ap = p - a;
  double d1 = dot(ab, ap), d2 = dot(ac, ap);
  if (d1 <= 0 && d2 <= 0) return a;
  V3 bp = p - b;
  double d3 = dot(ab, bp), d4 = dot(ac, bp);
  if (d3 >= 0 && d4 <= d3) return b;
  double vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) return a + ab * (d1 / (d1 - d3));
  V3 cp = p - c;
  double d5 = dot(ab, cp), d6 = dot(ac, cp);
  if (d6 >= 0 && d5 <= d6) return c;
  double vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) return a + ac * (d2 / (d2 - d6));
  double va = d3 * d6 - d5 * d4;
  if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
  double den = 1 / (va + vb + vc);
  return a + ab * (vb * den) + ac * (vc * den);
}

TriIndex::TriIndex(const Mesh& m, double cell) : m(m), cell(cell) {
  for (int fi = 0; fi < (int)m.f.size(); fi++) {
    V3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
    for (int k = 0; k < 3; k++)
      for (int a = 0; a < 3; a++) lo[a] = std::min(lo[a], m.v[m.f[fi][k]][a]), hi[a] = std::max(hi[a], m.v[m.f[fi][k]][a]);
    for (int64_t z = key1(lo[2]); z <= key1(hi[2]); z++)
      for (int64_t y = key1(lo[1]); y <= key1(hi[1]); y++)
        for (int64_t x = key1(lo[0]); x <= key1(hi[0]); x++) map[key(x, y, z)].push_back(fi);
  }
}

bool TriIndex::closest(V3 p, double rmax, V3& out) const {
  double best = rmax * rmax;
  bool ok = false;
  int r = (int)std::ceil(rmax / cell);
  int64_t cx = key1(p[0]), cy = key1(p[1]), cz = key1(p[2]);
  for (int64_t z = cz - r; z <= cz + r; z++)
    for (int64_t y = cy - r; y <= cy + r; y++)
      for (int64_t x = cx - r; x <= cx + r; x++) {
        auto it = map.find(key(x, y, z));
        if (it == map.end()) continue;
        for (int fi : it->second) {
          auto& f = m.f[fi];
          V3 q = closest_on_tri(p, m.v[f[0]], m.v[f[1]], m.v[f[2]]);
          double d = dot(q - p, q - p);
          if (d < best) best = d, out = q, ok = true;
        }
      }
  return ok;
}

// ---------- 사면체 행진 ----------
Mesh march_tets(const Grid& g, const std::vector<float>& f, float iso) {
  Mesh out;
  std::unordered_map<uint64_t, int> ev;
  auto vid = [&](int a, int b) {
    if (a > b) std::swap(a, b);
    uint64_t k = ((uint64_t)a << 32) | (uint32_t)b;
    auto it = ev.find(k);
    if (it != ev.end()) return it->second;
    double fa = f[a], fb = f[b];
    double t = (iso - fa) / (fb - fa);
    V3 pa = g.pos(a), pb = g.pos(b);
    int id = (int)out.v.size();
    out.v.push_back(pa + (pb - pa) * t);
    ev.emplace(k, id);
    return id;
  };
  static const int C[8][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};
  static const int T[6][4] = {{0, 1, 2, 6}, {0, 2, 3, 6}, {0, 3, 7, 6}, {0, 7, 4, 6}, {0, 4, 5, 6}, {0, 5, 1, 6}};
  auto emit = [&](int a, int b, int c, V3 in_c, V3 out_c) {
    V3 n = cross(out.v[b] - out.v[a], out.v[c] - out.v[a]);
    if (dot(n, out_c - in_c) < 0) std::swap(b, c);
    out.f.push_back({a, b, c});
  };
  for (int z = 0; z < g.n[2] - 1; z++)
    for (int y = 0; y < g.n[1] - 1; y++)
      for (int x = 0; x < g.n[0] - 1; x++) {
        int cid[8];
        bool any_in = false, any_out = false;
        for (int k = 0; k < 8; k++) {
          cid[k] = g.id(x + C[k][0], y + C[k][1], z + C[k][2]);
          (f[cid[k]] > iso ? any_in : any_out) = true;
        }
        if (!any_in || !any_out) continue;
        for (auto& t : T) {
          int in[4], ou[4], ni = 0, no = 0;
          for (int k = 0; k < 4; k++) (f[cid[t[k]]] > iso ? in[ni++] : ou[no++]) = cid[t[k]];
          if (ni == 0 || no == 0) continue;
          V3 ic{0, 0, 0}, oc{0, 0, 0};
          for (int k = 0; k < ni; k++) ic = ic + g.pos(in[k]) * (1.0 / ni);
          for (int k = 0; k < no; k++) oc = oc + g.pos(ou[k]) * (1.0 / no);
          if (ni == 1 || no == 1) {
            int s = ni == 1 ? in[0] : ou[0];
            int* o = ni == 1 ? ou : in;
            emit(vid(s, o[0]), vid(s, o[1]), vid(s, o[2]), ic, oc);
          } else {
            int a = vid(in[0], ou[0]), b = vid(in[0], ou[1]), c = vid(in[1], ou[1]), d = vid(in[1], ou[0]);
            emit(a, b, c, ic, oc);
            emit(a, c, d, ic, oc);
          }
        }
      }
  return out;
}

Mesh watertight(const Mesh& in, int res) {
  Grid g = voxelize_solid(in, res, 2, true);
  // 점유를 3×3×3 상자로 한 번 흐려 부드러운 장
  std::vector<float> f(g.occ.size(), 0.f);
  for (int z = 1; z < g.n[2] - 1; z++)
    for (int y = 1; y < g.n[1] - 1; y++)
      for (int x = 1; x < g.n[0] - 1; x++) {
        int s = 0;
        for (int dz = -1; dz <= 1; dz++)
          for (int dy = -1; dy <= 1; dy++)
            for (int dx = -1; dx <= 1; dx++) s += g.occ[g.id(x + dx, y + dy, z + dz)];
        f[g.id(x, y, z)] = s / 27.f;
      }
  Mesh out = march_tets(g, f, 0.5f);
  // 원래 면에 붙임(2 칸 안)
  TriIndex ti(in, g.h * 2);
  for (auto& p : out.v) {
    V3 q;
    if (ti.closest(p, g.h * 2, q)) p = q;
  }
  remove_unused(out);
  return out;
}

}  // namespace s3d
