// pam-infer core: TensorRT 네트워크 정의 헬퍼 · 엔진. API.md §4
#pragma once
#include <NvInfer.h>

#include <map>

#include "pam/safetensors.hpp"

namespace pam {

class Engine;

class Net {
 public:
  using T = nvinfer1::ITensor*;
  Net(const SafeTensors& w, bool fp16 = true);
  ~Net();
  T input(const char* name, DType, Shape dims);
  void output(T, const char* name);
  T weight(const std::string& name);
  T linear(T x, const std::string& prefix, bool bias = true);
  T layernorm(T x, const std::string& prefix, float eps = 1e-6f);
  T rmsnorm(T x, const std::string& prefix, float eps = 1e-6f);
  T conv2d(T x, const std::string& prefix, int stride, int pad, int groups = 1);
  T gelu(T x, bool tanh_approx = false);
  T silu(T x);
  T relu(T x);
  T sigmoid(T x);
  T add(T a, T b);
  T sub(T a, T b);
  T mul(T a, T b);
  T scale(T x, float s);
  T matmul(T a, T b, bool ta = false, bool tb = false);
  T softmax(T x, int axis);
  T reshape(T x, Shape s);
  T transpose(T x, std::vector<int> perm);
  T slice(T x, int axis, int64_t start, int64_t len);
  T concat(std::vector<T> xs, int axis);
  T mean(T x, int axis, bool keep);
  T attention(T q, T k, T v, float scale, T mask = nullptr);
  T rope(T x, T cos, T sin, bool interleaved);
  T constant(const std::vector<float>& v, Shape s);
  void profile(const char* input, Shape min, Shape opt, Shape max);
  Engine build(const std::string& cache_path, size_t workspace_mb = 1024);

  nvinfer1::INetworkDefinition* raw() { return net_; }
  // 층 이름 · 모양 해시(plan 캐시 열쇠)
  void sign(const std::string& s);

 private:
  T cast_to(T x, nvinfer1::DataType t);
  const SafeTensors& w_;
  bool fp16_;
  nvinfer1::IBuilder* builder_ = nullptr;
  nvinfer1::INetworkDefinition* net_ = nullptr;
  nvinfer1::IOptimizationProfile* prof_ = nullptr;
  std::vector<std::vector<char>> keep_;  // 상수 가중치 메모리(빌드 끝까지)
  std::map<std::string, T> wcache_;
  std::string sig_;
};

class Engine {
 public:
  Engine() = default;
  Engine(Engine&&) noexcept = default;
  Engine& operator=(Engine&&) noexcept = default;
  ~Engine();
  static Engine load(const std::string& plan_path);
  void set_input(const char* name, const Tensor& t);
  Tensor& output(const char* name);
  void run(Stream& s);
  bool ok() const { return ctx_ != nullptr; }

 private:
  friend class Net;
  nvinfer1::IRuntime* rt_ = nullptr;
  nvinfer1::ICudaEngine* eng_ = nullptr;
  nvinfer1::IExecutionContext* ctx_ = nullptr;
  std::map<std::string, Tensor> outs_;
  std::map<std::string, std::vector<int64_t>> in_shapes_;
  cudaGraphExec_t graph_ = nullptr;
  std::string graph_key_;
  void init();
};

std::vector<float> rope_table_1d(int n, int dim, float theta);
std::vector<float> rope_table_2d(int h, int w, int dim, float theta);

}  // namespace pam
