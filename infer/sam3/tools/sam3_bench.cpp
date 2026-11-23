// SAM 3 속도: 비전 · 검출(프롬프트 N 개) · 추적 단계(물체 K 개). 프레임당 커널 수 · GPU 시간 · 벽시계 · 메모리
//   sam3_bench <models/sam3> <사진.jpg> [반복] [메모리 프레임 수]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>

#include "pam/common.hpp"
#include "pam/frame.hpp"
#include "sam3.hpp"

using namespace sam3;

static const char* kVocab[] = {"eraser", "ruler", "clip", "pen", "tape", "magnifier", "cable", "plastic bag", "keyboard",
                               "scissors", "cup", "box", "paper", "phone", "bottle", "book"};

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: %s <models/sam3> <image.jpg> [iters]\n", argv[0]);
    return 2;
  }
  const int iters = argc > 3 ? atoi(argv[3]) : 10;
  try {
    std::ifstream f(argv[2], std::ios::binary);
    std::vector<uint8_t> jpg((std::istreambuf_iterator<char>(f)), {});
    auto fr = pam::frame_from_jpeg(jpg.data(), jpg.size());
    fr->stream.sync();
    Sam3::Options o;
    o.max_objs = 6;
    o.f16_accum = getenv("SAM3_F16ACC") != nullptr;
    if (getenv("SAM3_IMG")) o.img = atoi(getenv("SAM3_IMG"));
    if (argc > 4) o.num_maskmem = atoi(argv[4]);
    printf("tracker memory frames: %d\n", o.num_maskmem);
    Sam3 m(argv[1], o);
    size_t fr0, tot;
    cudaMemGetInfo(&fr0, &tot);
    printf("GPU memory held by sam3: %.0f MB (weights %.0f MB used / %.0f MB blocks, network work %.0f MB, runtime %.0f MB)\n",
           m.gpu_bytes() / 1048576.0, m.net().weight_used() / 1048576.0, m.net().weight_bytes() / 1048576.0, m.net().work().cap() / 1048576.0,
           m.runtime_bytes() / 1048576.0);
    std::vector<Instance> out;
    auto run = [&](const char* name, int np, bool track) {
      std::vector<const char*> pr(kVocab, kVocab + np);
      m.segment(*fr, pr, 0.5f, track, out);  // 데우기
      std::vector<float> wall, gpu, vis, det, trk, seed, ma, me;
      int launches = 0;
      long long h2d = 0, d2h = 0;
      for (int i = 0; i < iters; ++i) {
        pam::prof().begin(m.net().stream());
        m.segment(*fr, pr, 0.5f, track, out);
        auto r = pam::prof().end(m.net().stream());
        wall.push_back(r.wall_ms), gpu.push_back(r.gpu_ms);
        launches = r.launches, h2d = r.h2d, d2h = r.d2h;
        vis.push_back(m.timing().vision_ms), det.push_back(m.timing().detect_ms), trk.push_back(m.timing().track_ms),
            seed.push_back(m.timing().seed_ms), ma.push_back(m.timing().memattn_ms), me.push_back(m.timing().memenc_ms);
      }
      auto med = [](std::vector<float> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
      };
      if (track) printf("  (track: memory-attention+decoder %.1f ms, memory encoder %.1f ms)\n", med(ma), med(me));
      printf("%-28s wall %7.1f ms  gpu %7.1f  | vision %6.1f detect %6.1f track %6.1f seed %6.1f | launches %5d  h2d %lld B  d2h %lld B  out %zu\n",
             name, med(wall), med(gpu), med(vis), med(det), med(trk), med(seed), launches, h2d, d2h, out.size());
    };
    {
      Sam3::Options o2 = o;
      (void)o2;
    }
    for (int np : {1, 4, 9, 16}) {
      char nm[64];
      snprintf(nm, 64, "detect %2d prompts", np);
      m.reset_tracks();
      run(nm, np, false);
    }
    if (o.img != 1008) return 0;
    m.reset_tracks();
    std::vector<const char*> pr(kVocab, kVocab + 9);
    m.segment(*fr, pr, 0.3f, false, out);
    printf("tracks seeded: %d\n", m.num_tracks());
    run("track step (1st)", 9, true);
    for (int k = 0; k < 8; ++k) m.segment(*fr, pr, 0.3f, true, out);  // 메모리를 채움
    run("track step (memory full)", 9, true);
    size_t fr1;
    cudaMemGetInfo(&fr1, &tot);
    printf("arena peak (work): %.0f MB of %.0f MB\n", m.net().work().peak() / 1048576.0, m.net().work().cap() / 1048576.0);
  } catch (const std::exception& e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
