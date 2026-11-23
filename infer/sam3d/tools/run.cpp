// 한 장 생성: sam3d_run <sam3d.safetensors> <rgb.raw 640x480x3> <mask.raw u8> <depth.raw f32> <fx> <fy> <cx> <cy> <out_prefix> [ss_steps slat_steps]
// out_prefix_obj.obj(물체 틀) · out_prefix_cam.obj(OpenCV 카메라 틀, 미터) 와 시간 · 크기 출력
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "pam/sam3d.h"

static std::vector<char> slurp(const char* p) {
  FILE* f = fopen(p, "rb");
  if (!f) { perror(p); exit(1); }
  fseek(f, 0, SEEK_END);
  std::vector<char> b(ftell(f));
  fseek(f, 0, SEEK_SET);
  if (fread(b.data(), 1, b.size(), f) != b.size()) exit(1);
  fclose(f);
  return b;
}

int main(int argc, char** argv) {
  if (argc < 10) {
    fprintf(stderr, "쓰기: %s <weights> <rgb> <mask> <depth> fx fy cx cy <out> [ss slat] [반복]\n", argv[0]);
    return 2;
  }
  const int W = 640, H = 480;
  auto rgb = slurp(argv[2]), mask = slurp(argv[3]), dep = slurp(argv[4]);
  float K[9] = {float(atof(argv[5])), 0, float(atof(argv[7])), 0, float(atof(argv[6])), float(atof(argv[8])), 0, 0, 1};
  pam_s3d_gen_opts o{};
  if (argc > 11) o.ss_steps = atoi(argv[10]), o.slat_steps = atoi(argv[11]);
  const int iters = argc > 12 ? atoi(argv[12]) : 1;
  if (argc > 13) o.resident = atoi(argv[13]), o.mem_limit_mb = 8000;
  char err[512];
  pam_s3d_gen* g = pam_s3d_open(argv[1], &o, err, sizeof err);
  if (!g) { fprintf(stderr, "열기 실패: %s\n", err); return 1; }
  pam_s3d_mesh m{};
  float T[16], s, ms[6];
  for (int it = 0; it < iters; it++) {
    if (it) pam_s3d_free_mesh(&m);
    if (pam_s3d_generate(g, (const uint8_t*)rgb.data(), (const uint8_t*)mask.data(), (const float*)dep.data(), K, W, H, &m, T, &s, ms)) {
      fprintf(stderr, "실패: %s\n", pam_s3d_last_error());
      return 1;
    }
    float tot = 0;
    for (float x : ms) tot += x;
    printf("시간 ms: 조건 %.0f · SS %.0f · SS복호 %.0f · SLAT %.0f · 메쉬복호 %.0f · FlexiCubes %.0f = %.0f\n", ms[0], ms[1], ms[2], ms[3], ms[4], ms[5], tot);
  }
  float ext[3];
  pam_s3d_extents(&m, ext);
  printf("메쉬 %d 꼭짓점 %d 면, 닫힘 %d, 크기 %.4f, 물체 틀 주축 %.3f %.3f %.3f → %.1f × %.1f × %.1f mm\n", m.nv, m.nf, pam_s3d_is_watertight(&m), s, ext[0],
         ext[1], ext[2], ext[0] * s * 1e3, ext[1] * s * 1e3, ext[2] * s * 1e3);
  printf("t = %.4f %.4f %.4f\n", T[3], T[7], T[11]);
  std::string p = argv[9];
  pam_s3d_write_obj(&m, (p + "_obj.obj").c_str());
  for (int i = 0; i < m.nv; i++) {
    float x[3] = {m.verts[3 * i] * s, m.verts[3 * i + 1] * s, m.verts[3 * i + 2] * s};
    for (int a = 0; a < 3; a++) m.verts[3 * i + a] = T[a * 4] * x[0] + T[a * 4 + 1] * x[1] + T[a * 4 + 2] * x[2] + T[a * 4 + 3];
  }
  pam_s3d_write_obj(&m, (p + "_cam.obj").c_str());
  pam_s3d_free_mesh(&m);
  pam_s3d_close(g);
  return 0;
}
