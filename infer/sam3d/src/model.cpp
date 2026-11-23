// "sam3d" 모델 등록: 사진 + 마스크 + K → 닫힌 메쉬(pam_object_mesh). 가중치는 ~/pam/models/sam3d/*.safetensors
#include <sys/stat.h>

#include <string>

#include "pam/common.hpp"
#include "pam/registry.hpp"

namespace {

bool exists(const std::string& p) {
  struct stat st;
  return stat(p.c_str(), &st) == 0;
}

struct Sam3d : pam::Model {
  explicit Sam3d(const std::string& dir) {
    const char* need[] = {"ss_generator.safetensors", "ss_decoder.safetensors", "slat_generator.safetensors",
                          "slat_decoder_mesh.safetensors"};
    for (auto* n : need)
      PAM_CHECK(exists(dir + "/" + n), "sam3d 가중치 없음: %s/%s (facebook/sam-3d-objects 를 받아 safetensors 로 바꿔 둠)",
                dir.c_str(), n);
    PAM_CHECK(false, "sam3d 생성 신경망 추론은 아직 연결 전");
  }
};

const bool reg = pam::register_model("sam3d", [](const std::string& dir, const pam_opts&) {
  return std::unique_ptr<pam::Model>(new Sam3d(dir));
});

}  // namespace
