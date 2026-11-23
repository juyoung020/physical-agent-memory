// FA2 식 주의(머리 64, mma.sync). 원소 (b,h,n,d) 위치 = b·sb + h·sh + n·sn + d
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace s3dnn {
struct AStr {
  int64_t b, h, n;
};
void flash_attn64(const __half* q, AStr sq, const __half* k, AStr sk, const __half* v, AStr sv, __half* o, AStr so, int B, int H, int Nq, int Nk,
                  float scale, cudaStream_t s);
}  // namespace s3dnn
