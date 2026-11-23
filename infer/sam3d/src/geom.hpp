// pam-sam3d 기하: 메쉬 자료 · 닫기 · 간소화 · 볼록 분해 · 맞춤 · 다듬기
#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace s3d {

using V3 = std::array<double, 3>;
inline V3 operator+(V3 a, V3 b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
inline V3 operator-(V3 a, V3 b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
inline V3 operator*(V3 a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }
inline double dot(V3 a, V3 b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline V3 cross(V3 a, V3 b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
inline double norm(V3 a) { return std::sqrt(dot(a, a)); }
inline V3 normalized(V3 a) { double n = norm(a); return n > 0 ? a * (1.0 / n) : V3{0, 0, 0}; }

struct Mesh {
  std::vector<V3> v;
  std::vector<std::array<int, 3>> f;
  std::vector<uint8_t> label;  // 꼭짓점 표지(비면 전부 INFERRED)
};

// 4×4 행 우선 강체 + 크기: x' = s·R·x + t
struct Sim3 {
  double R[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  V3 t{0, 0, 0};
  double s = 1;
  V3 apply(V3 x) const {
    return {s * (R[0][0] * x[0] + R[0][1] * x[1] + R[0][2] * x[2]) + t[0],
            s * (R[1][0] * x[0] + R[1][1] * x[1] + R[1][2] * x[2]) + t[1],
            s * (R[2][0] * x[0] + R[2][1] * x[1] + R[2][2] * x[2]) + t[2]};
  }
  V3 inverse(V3 y) const {
    V3 d = y - t;
    return {(R[0][0] * d[0] + R[1][0] * d[1] + R[2][0] * d[2]) / s, (R[0][1] * d[0] + R[1][1] * d[1] + R[2][1] * d[2]) / s,
            (R[0][2] * d[0] + R[1][2] * d[1] + R[2][2] * d[2]) / s};
  }
};

// 기본
double volume(const Mesh& m);
bool is_watertight(const Mesh& m);
void bbox(const Mesh& m, V3& lo, V3& hi);
std::array<double, 3> pca_extents(const Mesh& m);
std::vector<V3> vertex_normals(const Mesh& m);
std::vector<std::vector<int>> vertex_neighbors(const Mesh& m);
void weld(Mesh& m, double eps);       // 가까운 꼭짓점 합치고 퇴화 면 지움
void remove_unused(Mesh& m);

// 닫기 · 간소화 · 볼록
Mesh watertight(const Mesh& in, int res);
Mesh simplify(const Mesh& in, int target_faces);
std::vector<V3> convex_hull(const std::vector<V3>& pts, std::vector<std::array<int, 3>>& faces);  // 껍질 꼭짓점 · 면
std::vector<Mesh> convex_decomp(const Mesh& in, int res, int max_hulls, int max_verts, double concavity);

// 보임 · 맞춤
struct Camera { double fx, fy, cx, cy; int w, h; };
// pose(물체 → 카메라)로 그렸을 때 보이는 꼭짓점 표시(깊이 버퍼, 크기 w/ds × h/ds)
std::vector<uint8_t> visible_vertices(const Mesh& m, const Sim3& pose, const Camera& cam, double eps_rel = 0.01);
struct FitResult { double rms, median, inlier; int iters; };
FitResult align(const Mesh& m, const std::vector<V3>& pts_cam, const Camera& cam, bool fix_scale, Sim3& pose);

// 다듬기
struct View { const float* depth; const uint8_t* mask; Camera cam; Sim3 pose; };
Mesh refine_views(const Mesh& m, const std::vector<View>& views, int res, double trunc, int* n_measured);
struct Contact { V3 p1, p2; double width; };
// 축을 따라 두께를 width 로. before/after(m), s 를 돌려줌
void refine_contact(Mesh& m, const Contact& c, double* before, double* after, double* s);
// 중심 c, 방향 a 직선이 메쉬를 지나는 구간 [tmin, tmax](없으면 false)
bool line_extent(const Mesh& m, V3 c, V3 a, double& tmin, double& tmax);

}  // namespace s3d
