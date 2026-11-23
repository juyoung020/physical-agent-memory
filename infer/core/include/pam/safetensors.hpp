// pam-infer core: safetensors 읽기(mmap, 여러 조각 파일). API.md §3
#pragma once
#include <map>
#include <memory>
#include <vector>

#include "pam/tensor.hpp"

namespace pam {

class SafeTensors {
 public:
  struct Entry {
    DType dtype;
    Shape shape;
    const void* host;
    size_t bytes;
  };
  static SafeTensors open(const std::string& path_or_dir);
  bool has(const std::string& name) const { return e_.count(name) > 0; }
  std::vector<std::string> names(const std::string& prefix = "") const;
  const Entry& at(const std::string& name) const;
  Tensor to_device(const std::string& name, DType as, Stream&) const;
  std::vector<float> to_f32(const std::string& name) const;
  // 파일 크기 · 수정 시각 합(TRT plan 캐시 열쇠)
  std::string fingerprint() const { return fp_; }

 private:
  struct Map;
  std::vector<std::shared_ptr<Map>> maps_;
  std::map<std::string, Entry> e_;
  std::string fp_;
};

// 호스트 변환
float f16_to_f32(uint16_t);
float bf16_to_f32(uint16_t);
uint16_t f32_to_f16(float);

}  // namespace pam
