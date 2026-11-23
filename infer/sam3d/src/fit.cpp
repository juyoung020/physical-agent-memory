// 보이는 꼭짓점 · 미터 맞춤(ICP + Umeyama/Horn) · 여러 시점 다듬기 · 집게 접촉
#include <algorithm>
#include <numeric>
#include <random>
#include <cstdio>
#include <cstdlib>

#include "geom.hpp"
#include "grid.hpp"

namespace s3d {

std::vector<uint8_t> visible_vertices(const Mesh& m, const Sim3& pose, const Camera& cam, double eps_rel) {
  const int ds = 4;
  int W = std::max(1, cam.w / ds), H = std::max(1, cam.h / ds);
  std::vector<float> zb((size_t)W * H, 1e30f);
  std::vector<V3> pc(m.v.size());
  std::vector<double> u(m.v.size()), v(m.v.size());
  for (size_t i = 0; i < m.v.size(); i++) {
    pc[i] = pose.apply(m.v[i]);
    double z = std::max(pc[i][2], 1e-6);
    u[i] = (cam.fx * pc[i][0] / z + cam.cx) / ds;
    v[i] = (cam.fy * pc[i][1] / z + cam.cy) / ds;
  }
  for (auto& f : m.f) {
    int a = f[0], b = f[1], c = f[2];
    if (pc[a][2] <= 0 || pc[b][2] <= 0 || pc[c][2] <= 0) continue;
    double x0 = std::min({u[a], u[b], u[c]}), x1 = std::max({u[a], u[b], u[c]});
    double y0 = std::min({v[a], v[b], v[c]}), y1 = std::max({v[a], v[b], v[c]});
    int ix0 = std::max(0, (int)std::floor(x0)), ix1 = std::min(W - 1, (int)std::ceil(x1));
    int iy0 = std::max(0, (int)std::floor(y0)), iy1 = std::min(H - 1, (int)std::ceil(y1));
    double den = (v[b] - v[c]) * (u[a] - u[c]) + (u[c] - u[b]) * (v[a] - v[c]);
    if (std::fabs(den) < 1e-12) continue;
    for (int y = iy0; y <= iy1; y++)
      for (int x = ix0; x <= ix1; x++) {
        double px = x + 0.5, py = y + 0.5;
        double l0 = ((v[b] - v[c]) * (px - u[c]) + (u[c] - u[b]) * (py - v[c])) / den;
        double l1 = ((v[c] - v[a]) * (px - u[c]) + (u[a] - u[c]) * (py - v[c])) / den;
        double l2 = 1 - l0 - l1;
        if (l0 < -1e-6 || l1 < -1e-6 || l2 < -1e-6) continue;
        float z = (float)(l0 * pc[a][2] + l1 * pc[b][2] + l2 * pc[c][2]);
        float& d = zb[(size_t)y * W + x];
        if (z < d) d = z;
      }
  }
  std::vector<uint8_t> vis(m.v.size(), 0);
  V3 lo, hi;
  bbox(m, lo, hi);
  double tol = eps_rel * norm(hi - lo) * pose.s;
  for (size_t i = 0; i < m.v.size(); i++) {
    if (pc[i][2] <= 0) continue;
    int x = (int)u[i], y = (int)v[i];
    if (x < 0 || y < 0 || x >= W || y >= H) continue;
    // 꼭짓점 주변 3×3 칸 중 가장 먼 깊이와 견줌(가장자리 꼭짓점 놓침 방지)
    float zmax = 0;
    for (int dy = -1; dy <= 1; dy++)
      for (int dx = -1; dx <= 1; dx++) {
        int xx = std::clamp(x + dx, 0, W - 1), yy = std::clamp(y + dy, 0, H - 1);
        float z = zb[(size_t)yy * W + xx];
        if (z < 1e29f) zmax = std::max(zmax, z);
      }
    if (pc[i][2] <= zmax + tol) vis[i] = 1;
  }
  return vis;
}

// Horn 사원수: Σ w (y - (sRx + t))² 최소
static void umeyama(const std::vector<V3>& X, const std::vector<V3>& Y, bool fix_scale, double s_fixed, Sim3& out) {
  size_t n = X.size();
  V3 mx{0, 0, 0}, my{0, 0, 0};
  for (size_t i = 0; i < n; i++) mx = mx + X[i], my = my + Y[i];
  mx = mx * (1.0 / n), my = my * (1.0 / n);
  double S[3][3] = {}, sx = 0;
  for (size_t i = 0; i < n; i++) {
    V3 a = X[i] - mx, b = Y[i] - my;
    sx += dot(a, a);
    for (int r = 0; r < 3; r++)
      for (int c = 0; c < 3; c++) S[r][c] += a[r] * b[c];
  }
  double N[4][4] = {
      {S[0][0] + S[1][1] + S[2][2], S[1][2] - S[2][1], S[2][0] - S[0][2], S[0][1] - S[1][0]},
      {S[1][2] - S[2][1], S[0][0] - S[1][1] - S[2][2], S[0][1] + S[1][0], S[2][0] + S[0][2]},
      {S[2][0] - S[0][2], S[0][1] + S[1][0], -S[0][0] + S[1][1] - S[2][2], S[1][2] + S[2][1]},
      {S[0][1] - S[1][0], S[2][0] + S[0][2], S[1][2] + S[2][1], -S[0][0] - S[1][1] + S[2][2]}};
  // 4×4 야코비
  double V[4][4];
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++) V[i][j] = i == j;
  for (int sweep = 0; sweep < 60; sweep++) {
    double off = 0;
    for (int p = 0; p < 4; p++)
      for (int q = p + 1; q < 4; q++) off += N[p][q] * N[p][q];
    if (off < 1e-30) break;
    for (int p = 0; p < 4; p++)
      for (int q = p + 1; q < 4; q++) {
        if (std::fabs(N[p][q]) < 1e-300) continue;
        double th = (N[q][q] - N[p][p]) / (2 * N[p][q]);
        double t = (th >= 0 ? 1 : -1) / (std::fabs(th) + std::sqrt(th * th + 1));
        double c = 1 / std::sqrt(t * t + 1), s = t * c;
        for (int k = 0; k < 4; k++) {
          double a = N[k][p], b = N[k][q];
          N[k][p] = c * a - s * b, N[k][q] = s * a + c * b;
        }
        for (int k = 0; k < 4; k++) {
          double a = N[p][k], b = N[q][k];
          N[p][k] = c * a - s * b, N[q][k] = s * a + c * b;
        }
        for (int k = 0; k < 4; k++) {
          double a = V[k][p], b = V[k][q];
          V[k][p] = c * a - s * b, V[k][q] = s * a + c * b;
        }
      }
  }
  int bi = 0;
  for (int i = 1; i < 4; i++)
    if (N[i][i] > N[bi][bi]) bi = i;
  double w = V[0][bi], x = V[1][bi], y = V[2][bi], z = V[3][bi];
  double R[3][3] = {{w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)},
                    {2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)},
                    {2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z}};
  double s = s_fixed;
  if (!fix_scale) {
    double num = 0;
    for (size_t i = 0; i < n; i++) {
      V3 a = X[i] - mx, b = Y[i] - my;
      V3 ra{R[0][0] * a[0] + R[0][1] * a[1] + R[0][2] * a[2], R[1][0] * a[0] + R[1][1] * a[1] + R[1][2] * a[2],
            R[2][0] * a[0] + R[2][1] * a[1] + R[2][2] * a[2]};
      num += dot(b, ra);
    }
    s = num / sx;
  }
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) out.R[i][j] = R[i][j];
  out.s = s;
  V3 rm{R[0][0] * mx[0] + R[0][1] * mx[1] + R[0][2] * mx[2], R[1][0] * mx[0] + R[1][1] * mx[1] + R[1][2] * mx[2],
        R[2][0] * mx[0] + R[2][1] * mx[1] + R[2][2] * mx[2]};
  out.t = my - rm * s;
}

// 보이는 면(세 꼭짓점 보임) 위 고른 표본
static std::vector<V3> sample_faces(const Mesh& m, const std::vector<uint8_t>& vis, int n, std::mt19937& rng) {
  std::vector<double> cum;
  std::vector<int> ids;
  double acc = 0;
  for (int fi = 0; fi < (int)m.f.size(); fi++) {
    auto& f = m.f[fi];
    if (!vis.empty() && !(vis[f[0]] && vis[f[1]] && vis[f[2]])) continue;
    acc += norm(cross(m.v[f[1]] - m.v[f[0]], m.v[f[2]] - m.v[f[0]]));
    cum.push_back(acc), ids.push_back(fi);
  }
  std::vector<V3> out;
  if (ids.empty()) return out;
  std::uniform_real_distribution<double> U(0, 1);
  for (int i = 0; i < n; i++) {
    int k = (int)(std::lower_bound(cum.begin(), cum.end(), U(rng) * acc) - cum.begin());
    k = std::min(k, (int)ids.size() - 1);
    auto& f = m.f[ids[k]];
    double a = U(rng), b = U(rng);
    if (a + b > 1) a = 1 - a, b = 1 - b;
    out.push_back(m.v[f[0]] + (m.v[f[1]] - m.v[f[0]]) * a + (m.v[f[2]] - m.v[f[0]]) * b);
  }
  return out;
}

FitResult align(const Mesh& m, const std::vector<V3>& pts_cam, const Camera& cam, bool fix_scale, Sim3& pose) {
  FitResult r{0, 0, 0, 0};
  if (pts_cam.size() < 10 || m.f.empty()) return r;
  std::mt19937 rng(7);
  V3 lo, hi;
  bbox(m, lo, hi);
  double diag = norm(hi - lo);
  // 관측 점 솎기(최대 4000)
  std::vector<V3> obs = pts_cam;
  if (obs.size() > 4000) {
    std::shuffle(obs.begin(), obs.end(), rng);
    obs.resize(4000);
  }
  std::vector<double> d2(obs.size());
  std::vector<int> nn(obs.size());
  for (int outer = 0; outer < 4; outer++) {
    auto vis = visible_vertices(m, pose, cam);
    auto samp = sample_faces(m, vis, 6000, rng);
    if (samp.size() < 10) samp = sample_faces(m, {}, 6000, rng);
    PointIndex idx(samp, diag / 40);
    for (int it = 0; it < 15; it++, r.iters++) {
      // 관측 점을 물체 틀로 → 가장 가까운 표본
      std::vector<double> ds;
      for (size_t i = 0; i < obs.size(); i++) {
        V3 q = pose.inverse(obs[i]);
        nn[i] = idx.nearest(q, 6, &d2[i]);
        if (nn[i] >= 0) ds.push_back(d2[i]);
      }
      if (ds.size() < 10) break;
      std::nth_element(ds.begin(), ds.begin() + ds.size() * 8 / 10, ds.end());
      double thr = ds[ds.size() * 8 / 10] * 1.0;  // 가까운 80% 만
      std::vector<V3> X, Y;
      for (size_t i = 0; i < obs.size(); i++)
        if (nn[i] >= 0 && d2[i] <= thr) X.push_back(idx.p[nn[i]]), Y.push_back(obs[i]);
      // 거꾸로: 보이는 모델 표본 → 가장 가까운 관측(관측에 없는 모델 부분이 커지는 것을 막음)
      {
        std::vector<V3> oo(obs.size());
        for (size_t i = 0; i < obs.size(); i++) oo[i] = pose.inverse(obs[i]);
        PointIndex oidx(oo, diag / 40);
        std::vector<double> bd(samp.size());
        std::vector<int> bn(samp.size());
        std::vector<double> bs;
        for (size_t j = 0; j < samp.size(); j++) {
          bn[j] = oidx.nearest(samp[j], 6, &bd[j]);
          if (bn[j] >= 0) bs.push_back(bd[j]);
        }
        if (bs.size() > 10) {
          std::nth_element(bs.begin(), bs.begin() + bs.size() * 8 / 10, bs.end());
          double bthr = bs[bs.size() * 8 / 10];
          for (size_t j = 0; j < samp.size(); j += 1)
            if (bn[j] >= 0 && bd[j] <= bthr) X.push_back(samp[j]), Y.push_back(obs[bn[j]]);
        }
      }
      Sim3 nxt = pose;
      umeyama(X, Y, fix_scale, pose.s, nxt);
      double dt = norm(nxt.t - pose.t), dsc = std::fabs(nxt.s / pose.s - 1);
      pose = nxt;
      if (dt < 1e-5 && dsc < 1e-5) break;
    }
  }
  // 잔차(세계 단위 = 카메라 틀 미터)
  auto vis = visible_vertices(m, pose, cam);
  auto samp = sample_faces(m, vis, 20000, rng);
  if (samp.size() < 10) samp = sample_faces(m, {}, 20000, rng);
  for (auto& p : samp) p = pose.apply(p);
  PointIndex idx(samp, diag * pose.s / 40);
  std::vector<double> ds;
  for (auto& q : pts_cam) {
    double d;
    if (idx.nearest(q, 8, &d) >= 0) ds.push_back(std::sqrt(d));
  }
  if (ds.empty()) return r;
  std::sort(ds.begin(), ds.end());
  r.median = ds[ds.size() / 2];
  size_t keep = ds.size() * 9 / 10;  // 상위 10% 는 마스크 가장자리 · 깊이 튐으로 봄
  double s = 0;
  for (size_t i = 0; i < keep; i++) s += ds[i] * ds[i];
  r.rms = std::sqrt(s / std::max<size_t>(1, keep));
  r.inlier = (double)std::count_if(ds.begin(), ds.end(), [&](double d) { return d < 3 * r.median + 1e-4; }) / pts_cam.size();
  return r;
}

// 여러 시점 다듬기 = 생성 메쉬의 부호 거리 + 관측 깊이 TSDF 를 한 격자에서 섞고 다시 짬.
// 관측이 있는 칸은 관측 TSDF(빈 공간 깎기 포함), 없는 칸은 생성 메쉬 거리. 꼭짓점 표지 = 그 자리 관측 무게
Mesh refine_views(const Mesh& m, const std::vector<View>& views, int res, double trunc, int* n_measured) {
  int pad = 4;
  V3 lo, hi;
  bbox(m, lo, hi);
  double h0 = std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]}) / res;
  if (trunc <= 0) trunc = 3 * h0;
  double trunc_in = std::max(1.5 * h0, trunc / 2);
  pad = std::max(pad, (int)std::ceil(trunc / h0) + 3);
  Grid g = voxelize_solid(m, res, pad, true);
  size_t N = g.occ.size();
  // 생성 메쉬 부호 거리(안 음수), 띠 밖은 ±trunc
  std::vector<float> sdf(N);
  {
    TriIndex ti(m, std::max(trunc, g.h * 2));
    for (size_t i = 0; i < N; i++) {
      V3 p = g.pos((int)i), q;
      double d = ti.closest(p, trunc, q) ? norm(q - p) : trunc;
      sdf[i] = (float)(g.occ[i] ? -d : d);
    }
  }
  std::vector<float> tsdf(N, 0.f), w(N, 0.f);
  for (auto& vw : views) {
    const Camera& c = vw.cam;
    for (size_t i = 0; i < N; i++) {
      V3 p = vw.pose.apply(g.pos((int)i));
      if (p[2] <= 1e-3) continue;
      int x = (int)std::lround(c.fx * p[0] / p[2] + c.cx), y = (int)std::lround(c.fy * p[1] / p[2] + c.cy);
      if (x < 0 || y < 0 || x >= c.w || y >= c.h) continue;
      size_t pix = (size_t)y * c.w + x;
      double d = vw.depth[pix];
      if (!(d > 0) || !std::isfinite(d)) continue;
      // 빛살을 따라 잰 거리 → 표면 법선 거리 근사(빛살 길이 비)
      double rl = norm(p) / p[2];
      double s = (d - p[2]) * rl;
      bool in_mask = !vw.mask || vw.mask[pix];
      if (!in_mask) {
        // 마스크 밖: 이 칸 뒤에 다른 것이 보이면 빈 공간
        if (s > trunc) tsdf[i] = (tsdf[i] * w[i] + (float)trunc) / (w[i] + 1), w[i] += 1;
        continue;
      }
      // 표면 뒤는 얕게만(trunc_in) 믿음: 가려진 곳까지 안으로 치면 옆면이 부풂. 깊이 경계 화소도 뒤쪽은 버림
      if (s < -trunc_in) continue;
      double wt = 1;
      if (s < 0) {
        bool edge = false;
        for (int dy = -1; dy <= 1 && !edge; dy++)
          for (int dx = -1; dx <= 1 && !edge; dx++) {
            int xx = std::clamp(x + dx, 0, c.w - 1), yy = std::clamp(y + dy, 0, c.h - 1);
            double dd = vw.depth[(size_t)yy * c.w + xx];
            if (!(dd > 0) || std::fabs(dd - d) > trunc_in) edge = true;
          }
        if (edge) continue;
        wt = 1 + s / trunc_in;
      }
      double v = std::min(s, trunc);
      tsdf[i] = (float)((tsdf[i] * w[i] + v * wt) / (w[i] + wt));
      w[i] += (float)wt;
    }
  }
  // 섞기: 관측 무게가 있으면 관측, 없으면 생성. 가장자리는 무게로 부드럽게
  std::vector<float> f(N);
  for (size_t i = 0; i < N; i++) {
    double a = std::min(1.0, (double)w[i]);
    f[i] = (float)-(a * tsdf[i] + (1 - a) * sdf[i]);  // march_tets: f > 0 = 안
  }
  // 격자 가장자리는 바깥으로(닫힘 보장)
  for (int z = 0; z < g.n[2]; z++)
    for (int y = 0; y < g.n[1]; y++)
      for (int x = 0; x < g.n[0]; x++)
        if (x == 0 || y == 0 || z == 0 || x == g.n[0] - 1 || y == g.n[1] - 1 || z == g.n[2] - 1) f[g.id(x, y, z)] = -1;
  Mesh out = march_tets(g, f, 0.f);
  // 가장 큰 덩어리만(관측 잡음으로 생긴 작은 조각 버림)
  {
    std::vector<int> comp(out.v.size(), -1);
    auto nb = vertex_neighbors(out);
    int nc = 0, best = -1;
    size_t bsz = 0;
    for (size_t s = 0; s < out.v.size(); s++) {
      if (comp[s] >= 0) continue;
      std::vector<int> st{(int)s};
      comp[s] = nc;
      size_t sz = 0;
      while (!st.empty()) {
        int u = st.back();
        st.pop_back();
        sz++;
        for (int v : nb[u])
          if (comp[v] < 0) comp[v] = nc, st.push_back(v);
      }
      if (sz > bsz) bsz = sz, best = nc;
      nc++;
    }
    std::vector<std::array<int, 3>> keep;
    for (auto& t : out.f)
      if (comp[t[0]] == best) keep.push_back(t);
    out.f = keep;
    remove_unused(out);
  }
  // 표지: 꼭짓점 둘레 마디의 관측 무게
  out.label.assign(out.v.size(), 0);
  int nm = 0;
  for (size_t i = 0; i < out.v.size(); i++) {
    int x = (int)std::lround((out.v[i][0] - g.o[0]) / g.h), y = (int)std::lround((out.v[i][1] - g.o[1]) / g.h),
        z = (int)std::lround((out.v[i][2] - g.o[2]) / g.h);
    if (!g.in(x, y, z)) continue;
    if (w[g.id(x, y, z)] >= 0.5f) out.label[i] = 1, nm++;
  }
  if (n_measured) *n_measured = nm;
  return out;
}

bool line_extent(const Mesh& m, V3 c, V3 a, double& tmin, double& tmax) {
  tmin = 1e30, tmax = -1e30;
  for (auto& f : m.f) {
    V3 p0 = m.v[f[0]], e1 = m.v[f[1]] - p0, e2 = m.v[f[2]] - p0;
    V3 pv = cross(a, e2);
    double det = dot(e1, pv);
    if (std::fabs(det) < 1e-18) continue;
    double inv = 1 / det;
    V3 tv = c - p0;
    double u = dot(tv, pv) * inv;
    if (u < 0 || u > 1) continue;
    V3 qv = cross(tv, e1);
    double v = dot(a, qv) * inv;
    if (v < 0 || u + v > 1) continue;
    double t = dot(e2, qv) * inv;
    tmin = std::min(tmin, t), tmax = std::max(tmax, t);
  }
  return tmax > tmin;
}

void refine_contact(Mesh& m, const Contact& ct, double* before, double* after, double* sout) {
  V3 a = normalized(ct.p2 - ct.p1);
  V3 c = (ct.p1 + ct.p2) * 0.5;
  double tmin, tmax;
  if (!line_extent(m, c, a, tmin, tmax)) {
    // 직선이 메쉬를 안 지나면 직선 둘레 원기둥 안 꼭짓점의 투영 범위
    V3 lo, hi;
    bbox(m, lo, hi);
    double rad = 0.15 * norm(hi - lo);
    tmin = 1e30, tmax = -1e30;
    for (auto& p : m.v) {
      V3 d = p - c;
      double t = dot(d, a);
      if (norm(d - a * t) < rad) tmin = std::min(tmin, t), tmax = std::max(tmax, t);
    }
    if (tmax <= tmin) {
      if (before) *before = 0;
      if (after) *after = 0;
      if (sout) *sout = 1;
      return;
    }
  }
  double th = tmax - tmin, tm = (tmin + tmax) / 2;
  double s = ct.width / th;
  // t' = (t - tm)·s : 두께를 폭에 맞추고 가운데를 두 턱 가운데로
  for (auto& p : m.v) {
    double t = dot(p - c, a);
    p = p + a * ((t - tm) * s - t);
  }
  if (m.label.size() != m.v.size()) m.label.assign(m.v.size(), 0);
  double r = std::max(0.005, 0.15 * ct.width);
  V3 q1 = c - a * (ct.width / 2), q2 = c + a * (ct.width / 2);
  for (size_t i = 0; i < m.v.size(); i++)
    if (norm(m.v[i] - q1) < r || norm(m.v[i] - q2) < r) m.label[i] = 2;
  double t0, t1;
  if (before) *before = th;
  if (after) *after = line_extent(m, c, a, t0, t1) ? t1 - t0 : th * s;
  if (sout) *sout = s;
}

}  // namespace s3d
