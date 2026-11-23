// FlexiCubes 메쉬 뽑기(추론 경로, 희소): 256³ 칸 특징 101(sdf 8 · 변형 24 · 가중치 21 · 색 48) → 꼭짓점 · 면
// 공식 SparseFeatures2Mesh + FlexiCubes(조밀 257³)와 같은 결과를, 활성 칸을 둘러싼 상자 안 조밀 배열로 만듦
#include "flexicubes.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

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
  if (n == 0) return;
  // 상자: 활성 칸 ± 1(이웃 칸 · 꼭짓점 포함)
  int lo[3] = {res, res, res}, hi[3] = {0, 0, 0};
  for (int i = 0; i < n; i++)
    for (int a = 0; a < 3; a++) lo[a] = std::min(lo[a], coords[3 * i + a]), hi[a] = std::max(hi[a], coords[3 * i + a]);
  for (int a = 0; a < 3; a++) lo[a] = std::max(lo[a] - 1, 0), hi[a] = std::min(hi[a] + 2, res);  // 꼭짓점 hi 까지
  const int dx = hi[0] - lo[0] + 1, dy = hi[1] - lo[1] + 1, dz = hi[2] - lo[2] + 1;  // 꼭짓점 격자 크기
  (void)dx;
  const size_t NV = size_t(dx) * dy * dz;
  auto lv = [&](int x, int y, int z) { return (size_t(x - lo[0]) * dy + (y - lo[1])) * dz + (z - lo[2]); };
  // 1) 꼭짓점 평균(sdf + 편향, 변형)
  std::vector<float> ss(NV, 0.f), dd(NV * 3, 0.f);
  std::vector<uint8_t> cnt(NV, 0);
  std::vector<int> act(NV, -1);  // 칸(같은 좌표 원점) → 행
  const float bias = -1.f / res;
  for (int i = 0; i < n; i++) {
    const int* c = &coords[3 * i];
    act[lv(c[0], c[1], c[2])] = i;
    const float* f = feats + int64_t(i) * 101;
    for (int j = 0; j < 8; j++) {
      const size_t k = lv(c[0] + CORNER[j][0], c[1] + CORNER[j][1], c[2] + CORNER[j][2]);
      ss[k] += f[j] + bias;
      for (int t = 0; t < 3; t++) dd[3 * k + t] += f[8 + j * 3 + t];
      cnt[k]++;
    }
  }
  std::vector<float> S(NV, 1.f), X(NV * 3);
  for (int x = lo[0]; x <= hi[0]; x++)
    for (int y = lo[1]; y <= hi[1]; y++)
      for (int z = lo[2]; z <= hi[2]; z++) {
        const size_t k = lv(x, y, z);
        const int g[3] = {x, y, z};
        if (cnt[k]) {
          S[k] = ss[k] / cnt[k];
          for (int t = 0; t < 3; t++) X[3 * k + t] = float(g[t]) / res - 0.5f + (1.f - 1e-8f) / (res * 2) * std::tanh(dd[3 * k + t] / cnt[k]);
        } else {
          for (int t = 0; t < 3; t++) X[3 * k + t] = float(g[t]) / res - 0.5f;
        }
      }
  // 2) 표면 칸(상자 안 모든 칸, 꼭짓점 부호가 섞임) — 칸 번호 순(x 가 가장 느림)
  struct Cube { int x, y, z, occ, cas; size_t v[8]; float beta[12], alpha[8], gamma; };
  std::vector<Cube> sc;
  std::vector<int> cidx(NV, -1);  // 칸 원점 → 표면 칸 번호
  for (int x = lo[0]; x < hi[0]; x++)
    for (int y = lo[1]; y < hi[1]; y++)
      for (int z = lo[2]; z < hi[2]; z++) {
        Cube q;
        q.x = x, q.y = y, q.z = z;
        int sum = 0;
        q.occ = 0;
        for (int j = 0; j < 8; j++) {
          q.v[j] = lv(x + CORNER[j][0], y + CORNER[j][1], z + CORNER[j][2]);
          if (S[q.v[j]] < 0) q.occ |= 1 << j, sum++;
        }
        if (sum == 0 || sum == 8) continue;
        const int row = act[lv(x, y, z)];
        const float* w = row >= 0 ? feats + int64_t(row) * 101 + 32 : nullptr;
        for (int e = 0; e < 12; e++) q.beta[e] = std::tanh(w ? w[e] : 0.f) * 0.99f + 1.f;
        for (int j = 0; j < 8; j++) q.alpha[j] = std::tanh(w ? w[12 + j] : 0.f) * 0.99f + 1.f;
        q.gamma = sigm(w ? w[20] : 0.f) * 0.99f + (1.f - 0.99f) / 2;
        q.cas = q.occ;
        cidx[lv(x, y, z)] = int(sc.size());
        sc.push_back(q);
      }
  if (sc.empty()) return;
  // 3) 모호한 경우 고침(check_table): 이웃 칸도 문제 경우면 바꿈
  std::vector<int> newcase(sc.size());
  for (size_t i = 0; i < sc.size(); i++) {
    const short* pc = &fc::check_table[sc[i].occ * 5];
    newcase[i] = sc[i].occ;
    if (pc[0] != 1) continue;
    const int ax = sc[i].x + pc[1], ay = sc[i].y + pc[2], az = sc[i].z + pc[3];
    if (ax < lo[0] || ay < lo[1] || az < lo[2] || ax >= hi[0] || ay >= hi[1] || az >= hi[2]) continue;
    const int j = cidx[lv(ax, ay, az)];
    if (j >= 0 && fc::check_table[sc[j].occ * 5] == 1) newcase[i] = pc[4];
  }
  for (size_t i = 0; i < sc.size(); i++) sc[i].cas = newcase[i];
  // 4) 모서리 번호 = (작은 꼭짓점, 축)
  auto edge_id = [&](size_t a, size_t b) {
    const size_t m = std::min(a, b), d = std::max(a, b) - m;
    const int axis = d == size_t(dy) * dz ? 0 : d == size_t(dz) ? 1 : 2;
    return m * 3 + axis;
  };
  std::vector<uint8_t> ecount(NV * 3, 0);
  for (auto& q : sc)
    for (int e = 0; e < 12; e++) ecount[edge_id(q.v[EDGE[2 * e]], q.v[EDGE[2 * e + 1]])]++;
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
        const size_t A = q.v[ca], B = q.v[cb];
        const double w0 = double(S[A]) * q.alpha[ca], w1 = double(S[B]) * q.alpha[cb];
        const double den = w1 - w0;
        for (int t = 0; t < 3; t++) acc[t] += (double(X[3 * A + t]) * w1 - double(X[3 * B + t]) * w0) / den * q.beta[e];
        bs += q.beta[e];
        vd_of[i * 12 + e] = vi;
      }
      for (int t = 0; t < 3; t++) V.push_back(float(acc[t] / bs));
      vd_gamma.push_back(q.gamma);
    }
  }
  // 6) 네 칸이 공유하는 표면 모서리마다 사각형(칸 번호 순) → 삼각형 둘(γ 로 대각선)
  std::vector<int> quad(NV * 3 * 4, -1);
  std::vector<uint8_t> qn(NV * 3, 0);
  std::vector<size_t> qa(NV * 3, 0);  // 모서리 첫 꼭짓점(표의 방향)
  for (size_t i = 0; i < sc.size(); i++)
    for (int e = 0; e < 12; e++) {
      const size_t a = sc[i].v[EDGE[2 * e]], b = sc[i].v[EDGE[2 * e + 1]];
      if ((S[a] < 0) == (S[b] < 0)) continue;
      const size_t id = edge_id(a, b);
      if (ecount[id] != 4) continue;
      if (qn[id] < 4) quad[id * 4 + qn[id]] = vd_of[i * 12 + e];
      qn[id]++;
      qa[id] = a;
    }
  for (size_t id = 0; id < NV * 3; id++) {
    if (qn[id] != 4) continue;
    const int* q4 = &quad[id * 4];
    if (q4[0] < 0 || q4[1] < 0 || q4[2] < 0 || q4[3] < 0) continue;
    int q[4];
    if (S[qa[id]] > 0) q[0] = q4[0], q[1] = q4[1], q[2] = q4[3], q[3] = q4[2];
    else q[0] = q4[2], q[1] = q4[3], q[2] = q4[1], q[3] = q4[0];
    const float g02 = vd_gamma[q[0]] * vd_gamma[q[2]], g13 = vd_gamma[q[1]] * vd_gamma[q[3]];
    if (g02 > g13) Fc.insert(Fc.end(), {q[0], q[1], q[2], q[0], q[2], q[3]});
    else Fc.insert(Fc.end(), {q[0], q[1], q[3], q[3], q[1], q[2]});
  }
}

}  // namespace s3d
