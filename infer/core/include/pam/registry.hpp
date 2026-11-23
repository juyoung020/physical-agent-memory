// pam-infer core: 모델 등록(C ABI 가 kind 로 고름). API.md §8
#pragma once
#include <functional>
#include <memory>

#include "pam/pam_infer.h"
#include "pam/tensor.hpp"

namespace pam {

struct Model {
  virtual ~Model() = default;
  virtual int dim() { return -2; }
  virtual int embed_images(int, const uint8_t* const*, const int*, const int*, float*, int) { return -2; }
  virtual int embed_texts(int, const char* const*, float*, int) { return -2; }
  virtual int segment(const uint8_t*, int, int, int, const char* const*, float, int, pam_instance**, int*) { return -2; }
  virtual int depth_mv(int, const uint8_t* const*, int, int, const float*, const float*, float*, float*) { return -2; }
  // 메쉬 배열(verts · faces · vert_conf · vert_rgb)은 malloc 으로(pam_free_mesh 가 free)
  virtual int object_mesh(const uint8_t*, int, int, const uint8_t*, const float*, pam_mesh*) { return -2; }
};
using Factory = std::function<std::unique_ptr<Model>(const std::string& dir, const pam_opts& o)>;
// 정적 초기화에서 부름: static bool reg = pam::register_model("pe-core", [](…){…});
bool register_model(const std::string& kind, Factory f);

}  // namespace pam
