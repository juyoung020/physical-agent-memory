// FlexiCubes(추론, 희소 입력)
#pragma once
#include <vector>

namespace s3d {
// coords [n·3] (256³ 칸, x,y,z), feats [n·101] 호스트 F32 → V [nv·3](물체 틀, [-0.5, 0.5]), F [nf·3]
void flexicubes_mesh(const std::vector<int>& coords, const float* feats, int res, std::vector<float>& V, std::vector<int>& F);
}  // namespace s3d
