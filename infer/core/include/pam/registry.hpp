// pam-infer core: 모델 등록(C ABI 가 kind 로 고름). API.md §8
#pragma once
#include <functional>
#include <memory>
#include <string>

#include "pam/frame.hpp"
#include "pam/pam_infer.h"
#include "pam/tensor.hpp"

namespace pam {

struct Model {
  virtual ~Model() = default;
  virtual int dim() { return -2; }
  virtual int embed_images(int, const uint8_t* const*, const int*, const int*, float*, int) { return -2; }
  virtual int embed_texts(int, const char* const*, float*, int) { return -2; }
  virtual int embed_token_ids(int, const int32_t*, int, float*, int) { return -2; }
  virtual int segment(const uint8_t*, int, int, int, const char* const*, float, int, pam_instance**, int*) { return -2; }
  virtual int depth_mv(int, const uint8_t* const*, int, int, const float*, const float*, float*, float*) { return -2; }
  // 메쉬 배열(verts · faces · vert_conf · vert_rgb)은 malloc 으로(pam_free_mesh 가 free)
  virtual int object_mesh(const uint8_t* rgb, int w, int h, const uint8_t* mask, const float* depth, const float* K, pam_mesh*) { return -2; }
  // 장치 프레임 경로(복사 없음, API.md §0-2). 구현하지 않으면 C ABI 가 프레임을 호스트로 내려 위 함수를 부름(느림, 경고 한 번)
  virtual int segment_frame(Frame&, int, const char* const*, float, int, pam_instance**, int*) { return -3; }
  virtual int embed_boxes(Frame&, int, const int*, int, float*, int) { return -3; }
  virtual int depth_frames(int, Frame* const*, const float*, const float*, float*, float*) { return -3; }
  // v2.4 스트리밍 깊이(pam_depth_step): 호스트판 -2 = 지원 안 함, 장치 프레임판 -3 = 호스트판으로 대신
  virtual int depth_step(const uint8_t*, int, int, const float*, const float*, int, float*, float*, pam_depth_step_info*) { return -2; }
  virtual int depth_step_frame(Frame&, const float*, const float*, int, float*, float*, pam_depth_step_info*) { return -3; }
  virtual int depth_reset() { return -2; }
  virtual int depth_config(const pam_depth_stream_opts*) { return -2; }   // v2.5
  ProfResult last_prof{};
};
using Factory = std::function<std::unique_ptr<Model>(const std::string& dir, const pam_opts& o)>;
// 정적 초기화에서 부름: static bool reg = pam::register_model("pe-core", [](…){…});
bool register_model(const std::string& kind, Factory f);

}  // namespace pam
