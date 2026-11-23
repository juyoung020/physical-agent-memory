// pam-infer core: 층별 수치 비교(PAMT0001 텐서 묶음). API.md §6
#pragma once
#include <map>

#include "pam/tensor.hpp"

namespace pam {

struct HostTensor {
  DType dtype;
  Shape shape;
  std::vector<uint8_t> data;
  std::vector<float> f32() const;
};
std::map<std::string, HostTensor> read_pamt(const std::string& path);
void write_pamt(const std::string& path, const std::map<std::string, HostTensor>& t);
struct Diff {
  double max_abs, mean_abs, cos;
};
Diff compare(const Tensor& got, const HostTensor& ref, Stream& s);
Diff compare(const std::vector<float>& got, const std::vector<float>& ref);

}  // namespace pam
