// 충돌 좁은 단계 공용: 접촉 후보(mjPreContact), 상수, geom 접근.
// 좁은 단계 함수 꼴: int f(const GModel& m, const W& d, PreContact* con, int g1, int g2, real margin)
//   con 은 kMaxConPair 칸, 돌려주는 값은 접촉 수. geom_type[g1] <= geom_type[g2].
#pragma once
#include "engine_smooth.h"

namespace pp {
namespace PP_NS {

enum { GEOM_PLANE = 0, GEOM_HFIELD, GEOM_SPHERE, GEOM_CAPSULE, GEOM_ELLIPSOID, GEOM_CYLINDER, GEOM_BOX, GEOM_MESH };

constexpr int kMaxConPair = 50;   // mjMAXCONPAIR
constexpr real kMinMu = 1e-5;     // mjMINMU

// mjPreContact
struct PreContact {
  real dist, pos[3], normal[3], tangent[3];
};

PP_HD const real* gpos(const W& d, int g) { return d.geom_xpos + 3 * g; }
PP_HD const real* gmat(const W& d, int g) { return d.geom_xmat + 9 * g; }
PP_HD const real* gsize(const GModel& m, int g) { return m.geom_size + 3 * g; }

}  // namespace PP_NS
}  // namespace pp
