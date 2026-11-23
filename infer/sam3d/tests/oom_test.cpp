// 메모리 모자람 시험: (1) 상한을 낮춰 생성기 열기 → 오류로 돌아오고 부분 할당이 풀림
// (2) 그 뒤 같은 프로세스에서 다른 GPU 일(core gemm)이 정상
// (3) 칸 예약보다 큰 물체 → 그 물체만 오류, 같은 생성기 · 다른 GPU 일은 계속 정상
//   sam3d_oom_test <sam3d.safetensors> [rgb mask depth fx fy cx cy]
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "../src/pipeline.hpp"
#include "pam/ops.hpp"

using namespace s3dnn;

static bool gemm_ok() {
  Stream s;
  const int M = 256, N = 256, K = 256;
  std::vector<uint16_t> a(M * K, pam::f32_to_f16(0.5f)), w(N * K, pam::f32_to_f16(0.25f));
  Tensor A = Tensor::empty(Shape{M, K}, DType::F16, s), Wt = Tensor::empty(Shape{N, K}, DType::F16, s), C = Tensor::empty(Shape{M, N}, DType::F32, s);
  A.upload(a.data(), s), Wt.upload(w.data(), s);
  ops::gemm(H(A), K, H(Wt), nullptr, C.data(), N, true, nullptr, M, N, K, ops::Act::None, s.get());
  std::vector<float> c(M * N);
  C.download(c.data(), s);
  s.sync();
  return cudaGetLastError() == cudaSuccess && std::fabs(c[0] - 0.125f * K) < 1e-2f && std::fabs(c[M * N - 1] - 0.125f * K) < 1e-2f;
}

static std::vector<char> slurp(const char* p) {
  FILE* f = fopen(p, "rb");
  if (!f) return {};
  fseek(f, 0, SEEK_END);
  std::vector<char> b(ftell(f));
  fseek(f, 0, SEEK_SET);
  if (fread(b.data(), 1, b.size(), f) != b.size()) b.clear();
  fclose(f);
  return b;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "쓰기: %s <sam3d.safetensors> [rgb mask depth fx fy cx cy]\n", argv[0]);
    return 2;
  }
  setvbuf(stdout, nullptr, _IONBF, 0);
  int fails = 0;
  auto expect = [&](bool ok, const char* what) {
    printf("  [%s] %s\n", ok ? "통과" : "실패", what);
    fails += !ok;
  };
  // (1) 낮은 상한
  pam::set_memory_limit(size_t(600) << 20);
  bool threw = false;
  try {
    PipeOpts o;
    Pipeline p(argv[1], o);
  } catch (const std::exception& e) {
    threw = true;
    printf("  열기 오류(기대): %.120s\n", e.what());
  }
  expect(threw, "상한 600 MB 에서 열기 → 오류로 돌아옴");
  expect(pam::memory_in_use() < (size_t(64) << 20), "부분 할당이 모두 풀림");
  // (2) 다른 GPU 일
  expect(gemm_ok(), "그 뒤 core gemm 정상");
  if (argc < 9) {
    printf(fails ? "실패 %d\n" : "모두 통과(물체 시험은 사진 인자 필요)\n", fails);
    return fails ? 1 : 0;
  }
  // (3) 칸 예약 작게(2000) → 지우개(≈7400 칸)는 오류, 다른 일은 정상
  size_t fr, tot;
  cudaMemGetInfo(&fr, &tot);
  if (fr < (size_t(4) << 30)) {
    printf("  빈 GPU 메모리 %.1f GB < 4 GB: 물체 시험 건너뜀\n", fr / 1073741824.0);
    printf(fails ? "실패 %d\n" : "모두 통과\n", fails);
    return fails ? 1 : 0;
  }
  pam::set_memory_limit(size_t(4500) << 20);
  auto rgb = slurp(argv[2]), mask = slurp(argv[3]), dep = slurp(argv[4]);
  float K[9] = {float(atof(argv[5])), 0, float(atof(argv[7])), 0, float(atof(argv[6])), float(atof(argv[8])), 0, 0, 1};
  {
    PipeOpts o;
    o.max_voxels = 2000;
    o.ss_steps = 2, o.slat_steps = 4;
    Pipeline p(argv[1], o);
    const size_t used = pam::memory_in_use();
    bool err = false;
    try {
      p.run((const uint8_t*)rgb.data(), (const uint8_t*)mask.data(), (const float*)dep.data(), K, 640, 480);
    } catch (const std::exception& e) {
      err = true;
      printf("  물체 오류(기대): %.120s\n", e.what());
    }
    expect(err, "칸 예약 2000 < 물체 → 그 물체만 오류");
    expect(pam::memory_in_use() == used, "실행 중 새 할당 없음");
    expect(gemm_ok(), "그 뒤 core gemm 정상");
    expect(cudaDeviceSynchronize() == cudaSuccess, "GPU 컨텍스트 정상");
  }
  {
    PipeOpts o;
    o.ss_steps = 2, o.slat_steps = 4;
    Pipeline p(argv[1], o);
    const size_t used = pam::memory_in_use();
    auto r = p.run((const uint8_t*)rgb.data(), (const uint8_t*)mask.data(), (const float*)dep.data(), K, 640, 480);
    expect(r.f.size() > 1000 && pam::memory_in_use() == used, "기본 예약으로 정상 생성, 실행 중 새 할당 없음");
    printf("  장치 메모리(풀) %.0f MB\n", used / 1048576.0);
  }
  printf(fails ? "실패 %d\n" : "모두 통과\n", fails);
  return fails ? 1 : 0;
}
