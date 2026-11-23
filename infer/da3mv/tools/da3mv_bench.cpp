// 속도 · 메모리: K 시점 한 묶음(CUDA 그래프)의 지연.
// usage: da3mv_bench <model dir> [K=8] [iters=20] [w=640] [h=480]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "engine.h"

using namespace d3;

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: da3mv_bench <model dir> [K=8] [iters=20] [w=640] [h=480]\n");
    return 2;
  }
  const int K = argc > 2 ? std::atoi(argv[2]) : 8, iters = argc > 3 ? std::atoi(argv[3]) : 20;
  const int w = argc > 4 ? std::atoi(argv[4]) : 640, h = argc > 5 ? std::atoi(argv[5]) : 480;
  size_t f0, tot;
  cudaMemGetInfo(&f0, &tot);
  Engine eng(argv[1], w, h, K, K, true);
  std::mt19937 rng(1);
  std::vector<uint8_t> img(size_t(w) * h * 3);
  std::vector<int> slots(K);
  std::vector<float> Km(K * 9), T(K * 16);
  for (int i = 0; i < K; ++i) {
    for (auto& p : img) p = uint8_t(rng() & 255);
    eng.put(i, img.data());
    slots[i] = i;
    const float f = (h / 2.f) / std::tan(33.75f / 2 * 3.14159265f / 180);
    const float k[9] = {f, 0, w / 2.f, 0, f, h / 2.f, 0, 0, 1};
    std::copy(k, k + 9, &Km[i * 9]);
    const float a = 0.05f * i;
    const float t[16] = {std::cos(a), 0, std::sin(a), 0.03f * i, 0, 1, 0, 0.01f * i, -std::sin(a), 0, std::cos(a), 0, 0, 0, 0, 1};
    std::copy(t, t + 16, &T[i * 16]);
  }
  if (argc > 6 && std::string(argv[6]) == "stream") {
    // 스트리밍: 링에 키프레임 K-1 장을 넣은 뒤, 새 키프레임이 아닌 사진으로 반복(매번 K 시점)
    for (int i = 1; i < K; ++i) eng.step(img.data(), nullptr, 0, &Km[i * 9], &T[i * 16], K);
    float Tq[16];
    std::copy(&T[0], &T[16], Tq);
    std::vector<float> g;
    StepInfo si;
    for (int i = 0; i < iters + 1; ++i) {
      Tq[3] = (i & 1) * 0.005f;  // 키프레임과 5 mm 안: 새 키프레임 아님
      si = eng.step(img.data(), nullptr, 0, &Km[0], Tq, K);
      if (i) g.push_back(si.run.gpu_ms);
    }
    std::sort(g.begin(), g.end());
    std::printf("%s stream K=%d (views %d): gpu %.1f ms (p50) %.1f ms (min), host calls %d, engine %.0f MB\n",
                eng.net().cfg().name.c_str(), K, si.views, g[g.size() / 2], g[0], si.run.launches, eng.device_bytes() / 1048576.0);
    return 0;
  }
  eng.run(K, slots.data(), Km.data(), T.data());  // 그래프 잡기
  std::vector<float> gpu, wall;
  RunInfo r;
  for (int i = 0; i < iters; ++i) {
    r = eng.run(K, slots.data(), Km.data(), T.data());
    gpu.push_back(r.gpu_ms), wall.push_back(r.wall_ms);
  }
  std::sort(gpu.begin(), gpu.end());
  std::sort(wall.begin(), wall.end());
  size_t f1;
  cudaMemGetInfo(&f1, &tot);
  std::printf("%s K=%d %dx%d -> %dx%d: gpu %.1f ms (p50) %.1f ms (min) wall %.1f ms, host launches %d (graph nodes %d), engine %.0f MB (weights %.0f MB), process GPU +%.0f MB\n",
              eng.net().cfg().name.c_str(), K, w, h, eng.net().W(), eng.net().H(), gpu[gpu.size() / 2], gpu[0], wall[wall.size() / 2],
              r.launches, eng.graph_nodes(), eng.device_bytes() / 1048576.0, eng.weight_bytes() / 1048576.0, double(int64_t(f0) - int64_t(f1)) / 1048576.0);
  return 0;
}
