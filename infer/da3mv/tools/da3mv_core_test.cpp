// pam-infer core 경로 확인: pam_open("da3mv") → pam_depth_mv(K 장) → core 풀 사용량. usage: da3mv_core_test <model dir> [K=4]
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "pam/pam_infer.h"
#include "pam/tensor.hpp"

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  const int K = argc > 2 ? std::atoi(argv[2]) : 4, w = 640, h = 480;
  char err[512] = {0};
  pam_opts o{};
  pam_model* m = pam_open("da3mv", argv[1], &o, err, sizeof err);
  if (!m) {
    std::fprintf(stderr, "open: %s\n", err);
    return 1;
  }
  std::mt19937 rng(1);
  std::vector<std::vector<uint8_t>> imgs(K, std::vector<uint8_t>(size_t(w) * h * 3));
  std::vector<const uint8_t*> ptr;
  for (auto& im : imgs) {
    for (auto& p : im) p = uint8_t(rng() & 255);
    ptr.push_back(im.data());
  }
  std::vector<float> Km(K * 9), T(K * 16), depth(size_t(K) * w * h);
  const float f = 240.f / std::tan(33.75f / 2 * 3.14159265f / 180);
  for (int i = 0; i < K; ++i) {
    const float k[9] = {f, 0, 320, 0, f, 240, 0, 0, 1};
    const float t[16] = {1, 0, 0, 0.03f * i, 0, 1, 0, 0.01f * i, 0, 0, 1, 0, 0, 0, 0, 1};
    std::copy(k, k + 9, &Km[i * 9]);
    std::copy(t, t + 16, &T[i * 16]);
  }
  for (int it = 0; it < 3; ++it) {
    const int r = pam_depth_mv(m, K, ptr.data(), w, h, Km.data(), T.data(), depth.data(), nullptr);
    pam_prof p{};
    pam_last_prof(m, &p);
    std::printf("run %d: ret %d, depth[0] %.3f, gpu %.1f ms, core pool in use %.0f MB\n", it, r, depth[0], p.gpu_ms,
                pam::memory_in_use() / 1048576.0);
  }
  pam_depth_stream_opts so{0.05f, 0, 0.05f, 0, 0};  // 키프레임 · 고르기 5 cm
  std::printf("config ret %d\n", pam_depth_config(m, &so));
  // 스트리밍: 같은 사진 · 조금씩 다른 자세로 몇 걸음
  for (int it = 0; it < 6; ++it) {
    float Ts[16] = {1, 0, 0, 0.03f * it, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    pam_depth_step_info si{};
    const int r = pam_depth_step(m, ptr[0], w, h, Km.data(), Ts, K, depth.data(), nullptr, &si);
    std::printf("step %d: ret %d views %d keyframe %d ring %d scale %.4f gpu %.1f ms, pool %.0f MB\n", it, r, si.views, si.keyframe,
                si.ring, si.scale, si.gpu_ms, pam::memory_in_use() / 1048576.0);
  }
  pam_close(m);
  std::printf("after close: core pool in use %.0f MB\n", pam::memory_in_use() / 1048576.0);
  return 0;
}
