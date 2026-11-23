// 충돌 검출 (C2 에서 채운다). 지금은 접촉 없음.
#pragma once
#include "engine_smooth.h"

namespace pp {
namespace PP_NS {
PP_HD void collision(const GModel& m, W& d, int cap) {
  (void)m; (void)cap;
  d.cnt[C_NCON] = 0;
}
}  // namespace PP_NS
}  // namespace pp
