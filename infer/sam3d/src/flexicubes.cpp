// FlexiCubes 메쉬 뽑기(추론 경로, 희소): 256³ 칸 특징 101(sdf 8 · 변형 24 · 가중치 21 · 색 48) → 꼭짓점 · 면
// 공식 SparseFeatures2Mesh + FlexiCubes(조밀 257³)와 같은 결과를 표면 근처 칸만으로 만듦
#include "flexicubes.hpp"

#include <algorithm>
#include <cstdint>
#include <cmath>
#include <unordered_map>

#include "flexicubes_tables.hpp"

namespace s3d {

namespace {
const int CORNER[8][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}, {0, 0, 1}, {1, 0, 1}, {0, 1, 1}, {1, 1, 1}};
const int EDGE[24] = {0, 1, 1, 5, 4, 5, 0, 4, 2, 3, 3, 7, 6, 7, 2, 6, 2, 0, 3, 1, 7, 5, 6, 4};
inline float sigm(float x) { return 1.f / (1.f + std::exp(-x)); }
}  // namespace

void flexicubes_mesh(const std::vector<int>& coords, const float* feats, int res, std::vector<float>& V, std::vector<int>& Fc) {
  V.clear(), Fc.clear();
  const int n = int(coords.size() / 3);
  const int64_t rv = res + 1;
  auto vid = [&](int x, int y, int z) { return (int64_t(x) * rv + y) * rv + z; };
  auto cid = [&](int x, int y, int z) { return (int64_t(x) * res + y) * res + z; };
  // 1) 칸 → 꼭짓점 평균(sdf + 편향, 변형)
  struct VA { double s = 0, d[3] = {0, 0, 0}; int c = 0; };
  std::unordered_map<int64_t, VA> va;
  va.reserve(size_t(n) * 3);
  std::unordered_map<int64_t, int> active;  // 칸 → 행
  active.reserve(size_t(n) * 2);
  const float bias = -1.f / res;
  for (int i = 0; i < n; i++) {
    const int* c = &coords[3 * i];
    active[cid(c[0], c[1], c[2])] = i;
    const float* f = feats + int64_t(i) * 101;
    for (int j = 0; j < 8; j++) {
      VA& a = va[vid(c[0] + CORNER[j][0], c[1] + CORNER[j][1], c[2] + CORNER[j][2])];
      a.s += f[j] + bias;
      for (int k = 0; k < 3; k++) a.d[k] += f[8 + j * 3 + k];
      a.c++;
    }
  }
  struct Vert { float s; float x[3]; };
  std::unordered_map<int64_t, Vert> vert;
  vert.reserve(va.size());
  for (auto& [k, a] : va) {
    Vert v;
    v.s = float(a.s / a.c);
    const int x = int(k / (rv * rv)), y = int((k / rv) % rv), z = int(k % rv);
    const int g[3] = {x, y, z};
    for (int t = 0; t < 3; t++) v.x[t] = float(g[t]) / res - 0.5f + (1.f - 1e-8f) / (res * 2) * std::tanh(float(a.d[t] / a.c));
    vert[k] = v;
  }
  auto getv = [&](int64_t k) -> Vert {
    auto it = vert.find(k);
    if (it != vert.end()) return it->second;
    Vert v;
    v.s = 1.f;
    const int x = int(k / (rv * rv)), y = int((k / rv) % rv), z = int(k % rv);
    v.x[0] = float(x) / res - 0.5f, v.x[1] = float(y) / res - 0.5f, v.x[2] = float(z) / res - 0.5f;
    return v;
  };
  // 2) 표면 칸 후보: 음수 꼭짓점을 공유하는 칸
  std::vector<int64_t> cand;
  for (auto& [k, v] : vert) {
    if (!(v.s < 0)) continue;
    const int x = int(k / (rv * rv)), y = int((k / rv) % rv), z = int(k % rv);
    for (int j = 0; j < 8; j++) {
      const int cx = x - CORNER[j][0], cy = y - CORNER[j][1], cz = z - CORNER[j][2];
      if (cx < 0 || cy < 0 || cz < 0 || cx >= res || cy >= res || cz >= res) continue;
      cand.push_back(cid(cx, cy, cz));
    }
  }
  std::sort(cand.begin(), cand.end());
  cand.erase(std::unique(cand.begin(), cand.end()), cand.end());
  struct Cube { int64_t id; int x, y, z; int occ; int64_t v[8]; float s[8]; float beta[12], alpha[8], gamma; int cas; };
  std::vector<Cube> sc;
  for (int64_t c : cand) {
    Cube q;
    q.id = c;
    q.x = int(c / (int64_t(res) * res)), q.y = int((c / res) % res), q.z = int(c % res);
    int sum = 0;
    q.occ = 0;
    for (int j = 0; j < 8; j++) {
      q.v[j] = vid(q.x + CORNER[j][0], q.y + CORNER[j][1], q.z + CORNER[j][2]);
      q.s[j] = getv(q.v[j]).s;
      if (q.s[j] < 0) q.occ |= 1 << j, sum++;
    }
    if (sum == 0 || sum == 8) continue;
    auto it = active.find(c);
    const float* w = it != active.end() ? feats + int64_t(it->second) * 101 + 32 : nullptr;
    for (int e = 0; e < 12; e++) q.beta[e] = std::tanh(w ? w[e] : 0.f) * 0.99f + 1.f;
    for (int j = 0; j < 8; j++) q.alpha[j] = std::tanh(w ? w[12 + j] : 0.f) * 0.99f + 1.f;
    q.gamma = sigm(w ? w[20] : 0.f) * 0.99f + (1.f - 0.99f) / 2;
    q.cas = q.occ;
    sc.push_back(q);
  }
  if (sc.empty()) return;
  // 3) 모호한 경우 고침(check_table): 이웃 칸도 문제 경우면 바꿈
  std::unordered_map<int64_t, int> sidx;
  sidx.reserve(sc.size() * 2);
  for (size_t i = 0; i < sc.size(); i++) sidx[sc[i].id] = int(i);
  std::vector<int> newcase(sc.size());
  for (size_t i = 0; i < sc.size(); i++) {
    const short* pc = &fc::check_table[sc[i].occ * 5];
    newcase[i] = sc[i].occ;
    if (pc[0] != 1) continue;
    const int ax = sc[i].x + pc[1], ay = sc[i].y + pc[2], az = sc[i].z + pc[3];
    if (ax < 0 || ay < 0 || az < 0 || ax >= res || ay >= res || az >= res) continue;
    auto it = sidx.find(cid(ax, ay, az));
    if (it == sidx.end()) continue;
    if (fc::check_table[sc[it->second].occ * 5] == 1) newcase[i] = pc[4];
  }
  for (size_t i = 0; i < sc.size(); i++) sc[i].cas = newcase[i];
  // 4) 표면 모서리: (a,b) 순서 그대로(같은 모서리는 어느 칸에서나 같은 방향)
  struct Edge { int64_t a, b; int count; int surf; };
  std::unordered_map<uint64_t, int> emap;
  std::vector<Edge> edges;
  emap.reserve(sc.size() * 8);
  std::vector<int> cube_edge(sc.size() * 12);
  for (size_t i = 0; i < sc.size(); i++)
    for (int e = 0; e < 12; e++) {
      const int64_t a = sc[i].v[EDGE[2 * e]], b = sc[i].v[EDGE[2 * e + 1]];
      const uint64_t key = uint64_t(std::min(a, b)) * uint64_t(rv * rv * rv) + uint64_t(std::max(a, b));
      auto it = emap.find(key);
      int idx;
      if (it == emap.end()) {
        idx = int(edges.size());
        emap[key] = idx;
        const bool sa = sc[i].s[EDGE[2 * e]] < 0, sb = sc[i].s[EDGE[2 * e + 1]] < 0;
        edges.push_back({a, b, 0, sa != sb});
      } else {
        idx = it->second;
      }
      edges[idx].count++;
      cube_edge[i * 12 + e] = idx;
    }
  // 5) 쌍대 꼭짓점: 경우마다 모서리 묶음의 가중 교차점 평균
  std::vector<int> vd_of(sc.size() * 12, -1);
  std::vector<float> vd_gamma;
  for (size_t i = 0; i < sc.size(); i++) {
    const Cube& q = sc[i];
    const int nv = fc::num_vd_table[q.cas];
    for (int k = 0; k < nv; k++) {
      double acc[3] = {0, 0, 0}, bs = 0;
      const int vi = int(V.size() / 3);
      for (int m = 0; m < 7; m++) {
        const int e = fc::dmc_table[(q.cas * 4 + k) * 7 + m];
        if (e < 0) continue;
        const int ca = EDGE[2 * e], cb = EDGE[2 * e + 1];
        const Vert A = getv(q.v[ca]), B = getv(q.v[cb]);
        const double w0 = double(A.s) * q.alpha[ca], w1 = double(B.s) * q.alpha[cb];
        const double den = w1 - w0;
        for (int t = 0; t < 3; t++) acc[t] += (double(A.x[t]) * w1 - double(B.x[t]) * w0) / den * q.beta[e];
        bs += q.beta[e];
        vd_of[i * 12 + e] = vi;
      }
      for (int t = 0; t < 3; t++) V.push_back(float(acc[t] / bs));
      vd_gamma.push_back(q.gamma);
    }
  }
  // 6) 네 칸이 공유하는 표면 모서리마다 사각형 → 삼각형 둘(γ 로 대각선 고름)
  std::vector<std::vector<int>> around(edges.size());
  for (size_t i = 0; i < sc.size(); i++)
    for (int e = 0; e < 12; e++) {
      const int idx = cube_edge[i * 12 + e];
      if (edges[idx].surf && edges[idx].count == 4) around[idx].push_back(vd_of[i * 12 + e]);
    }
  for (size_t k = 0; k < edges.size(); k++) {
    if (!edges[k].surf || edges[k].count != 4) continue;
    const auto& q4 = around[k];
    if (q4.size() != 4 || q4[0] < 0 || q4[1] < 0 || q4[2] < 0 || q4[3] < 0) continue;
    const float sa = getv(edges[k].a).s;
    int q[4];
    if (sa > 0) q[0] = q4[0], q[1] = q4[1], q[2] = q4[3], q[3] = q4[2];
    else q[0] = q4[2], q[1] = q4[3], q[2] = q4[1], q[3] = q4[0];
    const float g02 = vd_gamma[q[0]] * vd_gamma[q[2]], g13 = vd_gamma[q[1]] * vd_gamma[q[3]];
    if (g02 > g13) Fc.insert(Fc.end(), {q[0], q[1], q[2], q[0], q[2], q[3]});
    else Fc.insert(Fc.end(), {q[0], q[1], q[3], q[3], q[1], q[2]});
  }
}

}  // namespace s3d
