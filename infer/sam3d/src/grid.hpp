// 복셀 격자 · 면 찾기 색인(내부용)
#pragma once
#include <unordered_map>

#include "geom.hpp"

namespace s3d {

struct Grid {
  int n[3] = {0, 0, 0};
  V3 o{0, 0, 0};
  double h = 1;
  std::vector<uint8_t> occ;  // 마디 점유(1 = 물체 안)
  int id(int x, int y, int z) const { return x + n[0] * (y + n[1] * z); }
  bool in(int x, int y, int z) const { return x >= 0 && y >= 0 && z >= 0 && x < n[0] && y < n[1] && z < n[2]; }
  V3 pos(int i) const {
    int x = i % n[0], y = (i / n[0]) % n[1], z = i / (n[0] * n[1]);
    return {o[0] + x * h, o[1] + y * h, o[2] + z * h};
  }
};
Grid voxelize_solid(const Mesh& m, int res, int pad, bool close_holes);
Mesh march_tets(const Grid& g, const std::vector<float>& f, float iso);
void eig3(double A[3][3], double w[3], double V[3][3]);

// 균일 격자 해시로 가장 가까운 면 위 점
struct TriIndex {
  const Mesh& m;
  double cell;
  std::unordered_map<uint64_t, std::vector<int>> map;
  TriIndex(const Mesh& m, double cell);
  bool closest(V3 p, double rmax, V3& out) const;
  int64_t key1(double x) const { return (int64_t)std::floor(x / cell); }
  static uint64_t key(int64_t x, int64_t y, int64_t z) {
    return ((uint64_t)(x & 0x1fffff) << 42) | ((uint64_t)(y & 0x1fffff) << 21) | (uint64_t)(z & 0x1fffff);
  }
};

// 점 집합의 가장 가까운 점(격자 해시)
struct PointIndex {
  std::vector<V3> p;
  double cell;
  std::unordered_map<uint64_t, std::vector<int>> map;
  PointIndex(std::vector<V3> pts, double cell) : p(std::move(pts)), cell(cell) {
    for (int i = 0; i < (int)p.size(); i++) map[TriIndex::key(k1(p[i][0]), k1(p[i][1]), k1(p[i][2]))].push_back(i);
  }
  int64_t k1(double x) const { return (int64_t)std::floor(x / cell); }
  int nearest(V3 q, int rings, double* d2out) const {
    int best = -1;
    double bd = 1e300;
    int64_t cx = k1(q[0]), cy = k1(q[1]), cz = k1(q[2]);
    for (int r = 1; r <= rings && best < 0; r++)
      for (int64_t z = cz - r; z <= cz + r; z++)
        for (int64_t y = cy - r; y <= cy + r; y++)
          for (int64_t x = cx - r; x <= cx + r; x++) {
            auto it = map.find(TriIndex::key(x, y, z));
            if (it == map.end()) continue;
            for (int i : it->second) {
              V3 d = p[i] - q;
              double dd = dot(d, d);
              if (dd < bd) bd = dd, best = i;
            }
          }
    if (d2out) *d2out = bd;
    return best;
  }
};

}  // namespace s3d
