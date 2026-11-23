// "sam3d" 모델 등록(core v2.3 pam_object_mesh): 사진 + 마스크 + 깊이 + K → 닫힌 메쉬(물체 틀) · 카메라 틀 자세 · 크기
// 보이는 면(입력 카메라 깊이 버퍼) = 관측 1, 나머지 = 추정 0. 꼭짓점 신뢰도: 보임 1, 추정 0.3
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <memory>
#include <string>

#include "geom.hpp"
#include "pam/common.hpp"
#include "pam/registry.hpp"
#include "pipeline.hpp"

namespace {

struct Sam3d : pam::Model {
  std::unique_ptr<s3dnn::Pipeline> p;
  explicit Sam3d(const std::string& dir, const pam_opts& o) {
    s3dnn::PipeOpts po;
    if (const char* e = getenv("SAM3D_STEPS")) sscanf(e, "%d,%d", &po.ss_steps, &po.slat_steps);
    if (const char* e = getenv("SAM3D_RESIDENT")) po.resident = atoi(e) != 0;
    if (const char* e = getenv("SAM3D_MAX_VOXELS")) po.max_voxels = atoi(e);
    if (const char* e = getenv("SAM3D_KV_CACHE")) po.cache_kv = atoi(e) != 0;
    if (o.mem_limit_mb) pam::set_memory_limit(o.mem_limit_mb << 20);
    p = std::make_unique<s3dnn::Pipeline>(dir + "/sam3d.safetensors", po);
  }
  int object_mesh(const uint8_t* rgb, int w, int h, const uint8_t* mask, const float* depth, const float* K, pam_mesh* out) override {
    PAM_CHECK(depth, "sam3d: 깊이(점 지도 조건)가 필요");
    auto r = p->run(rgb, mask, depth, K, w, h);
    const int nv = int(r.v.size() / 3), nf = int(r.f.size() / 3);
    // 보이는 꼭짓점(입력 카메라)
    s3d::Mesh m;
    m.v.resize(nv);
    for (int i = 0; i < nv; i++) m.v[i] = {r.v[3 * i], r.v[3 * i + 1], r.v[3 * i + 2]};
    m.f.resize(nf);
    for (int i = 0; i < nf; i++) m.f[i] = {r.f[3 * i], r.f[3 * i + 1], r.f[3 * i + 2]};
    s3d::Sim3 pose;
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++) pose.R[i][j] = r.R[i * 3 + j];
    pose.t = {r.t[0], r.t[1], r.t[2]};
    pose.s = r.s;
    auto vis = s3d::visible_vertices(m, pose, {K[0], K[4], K[2], K[5], w, h}, 0.005);
    *out = pam_mesh{};
    out->nv = nv, out->nf = nf;
    out->verts = static_cast<float*>(malloc(sizeof(float) * 3 * std::max(nv, 1)));
    out->faces = static_cast<int*>(malloc(sizeof(int) * 3 * std::max(nf, 1)));
    out->vert_conf = static_cast<float*>(malloc(sizeof(float) * std::max(nv, 1)));
    out->face_label = static_cast<uint8_t*>(malloc(std::max(nf, 1)));
    memcpy(out->verts, r.v.data(), sizeof(float) * r.v.size());
    memcpy(out->faces, r.f.data(), sizeof(int) * r.f.size());
    for (int i = 0; i < nv; i++) out->vert_conf[i] = vis[i] ? 1.f : 0.3f;
    for (int i = 0; i < nf; i++) out->face_label[i] = vis[r.f[3 * i]] && vis[r.f[3 * i + 1]] && vis[r.f[3 * i + 2]];
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) out->T_cam_obj[i * 4 + j] = r.R[i * 3 + j];
      out->T_cam_obj[i * 4 + 3] = r.t[i];
    }
    out->T_cam_obj[15] = 1.f;
    out->scale = r.s;
    return 0;
  }
};

const bool reg = pam::register_model("sam3d", [](const std::string& dir, const pam_opts& o) {
  return std::unique_ptr<pam::Model>(new Sam3d(dir, o));
});

}  // namespace
