// TensorRT 네트워크 정의 헬퍼 · 엔진(plan 캐시, CUDA 그래프)
#include "pam/trt.hpp"

#include <NvInferVersion.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>

namespace pam {

using namespace nvinfer1;

namespace {
class Logger : public ILogger {
  void log(Severity s, const char* m) noexcept override {
    if (s <= Severity::kWARNING) pam::log(s <= Severity::kERROR ? Level::Error : Level::Warn, "trt: %s", m);
  }
};
Logger& logger() {
  static Logger l;
  return l;
}
DataType trt_dt(DType t) {
  switch (t) {
    case DType::F32: return DataType::kFLOAT;
    case DType::F16: return DataType::kHALF;
    case DType::BF16: return DataType::kBF16;
    case DType::I64: return DataType::kINT64;
    case DType::I32: return DataType::kINT32;
    case DType::U8: return DataType::kUINT8;
  }
  return DataType::kFLOAT;
}
DType pam_dt(DataType t) {
  switch (t) {
    case DataType::kFLOAT: return DType::F32;
    case DataType::kHALF: return DType::F16;
    case DataType::kBF16: return DType::BF16;
    case DataType::kINT64: return DType::I64;
    case DataType::kINT32: return DType::I32;
    default: return DType::U8;
  }
}
Dims dims(const Shape& s) {
  Dims d;
  d.nbDims = int(s.rank());
  for (int i = 0; i < d.nbDims; ++i) d.d[i] = s.d[i];
  return d;
}
}  // namespace

Net::Net(const SafeTensors& w, bool fp16) : w_(w), fp16_(fp16) {
  builder_ = createInferBuilder(logger());
  net_ = builder_->createNetworkV2(0);
  sig_ = std::string("trt") + std::to_string(NV_TENSORRT_MAJOR) + "." + std::to_string(NV_TENSORRT_MINOR) + (fp16 ? "h" : "f");
}
Net::~Net() {
  delete net_;
  delete builder_;
}
void Net::sign(const std::string& s) { sig_ += "|" + s; }

Net::T Net::input(const char* name, DType t, Shape d) {
  sign(std::string("in:") + name + d.str());
  return net_->addInput(name, trt_dt(t), dims(d));
}
void Net::output(T x, const char* name) {
  x->setName(name);
  net_->markOutput(*x);
  sign(std::string("out:") + name);
}
Net::T Net::constant(const std::vector<float>& v, Shape s) {
  keep_.emplace_back(reinterpret_cast<const char*>(v.data()), reinterpret_cast<const char*>(v.data() + v.size()));
  Weights wt{DataType::kFLOAT, keep_.back().data(), int64_t(v.size())};
  sign("c" + s.str());
  return net_->addConstant(dims(s), wt)->getOutput(0);
}
Net::T Net::weight(const std::string& name) {
  auto it = wcache_.find(name);
  if (it != wcache_.end()) return it->second;
  const auto& e = w_.at(name);
  T t = constant(w_.to_f32(name), e.shape);
  sign("w:" + name);
  wcache_[name] = t;
  return t;
}
// 상수를 x 와 같은 차원 수로(앞에 1 을 채움) — TensorRT 원소 연산은 차원 수가 같아야 함
static Net::T expand_rank(INetworkDefinition* n, Net::T c, int rank) {
  Dims d = c->getDimensions();
  if (d.nbDims == rank) return c;
  Dims r;
  r.nbDims = rank;
  for (int i = 0; i < rank; ++i) r.d[i] = 1;
  for (int i = 0; i < d.nbDims; ++i) r.d[rank - d.nbDims + i] = d.d[i];
  auto* s = n->addShuffle(*c);
  s->setReshapeDimensions(r);
  return s->getOutput(0);
}
static Net::T ew(INetworkDefinition* n, Net::T a, Net::T b, ElementWiseOperation op) {
  const int r = std::max(a->getDimensions().nbDims, b->getDimensions().nbDims);
  a = expand_rank(n, a, r);
  b = expand_rank(n, b, r);
  return n->addElementWise(*a, *b, op)->getOutput(0);
}
Net::T Net::add(T a, T b) { return ew(net_, a, b, ElementWiseOperation::kSUM); }
Net::T Net::sub(T a, T b) { return ew(net_, a, b, ElementWiseOperation::kSUB); }
Net::T Net::mul(T a, T b) { return ew(net_, a, b, ElementWiseOperation::kPROD); }
Net::T Net::scale(T x, float s) { return mul(x, constant({s}, Shape{1})); }
Net::T Net::matmul(T a, T b, bool ta, bool tb) {
  const int r = std::max(a->getDimensions().nbDims, b->getDimensions().nbDims);
  a = expand_rank(net_, a, r);
  b = expand_rank(net_, b, r);
  sign("mm");
  return net_->addMatrixMultiply(*a, ta ? MatrixOperation::kTRANSPOSE : MatrixOperation::kNONE, *b,
                                 tb ? MatrixOperation::kTRANSPOSE : MatrixOperation::kNONE)
      ->getOutput(0);
}
Net::T Net::linear(T x, const std::string& p, bool bias) {
  T W = weight(p + ".weight");  // [out, in]
  T y = matmul(x, W, false, true);
  if (bias && w_.has(p + ".bias")) y = add(y, weight(p + ".bias"));
  return y;
}
Net::T Net::layernorm(T x, const std::string& p, float eps) {
  const int r = x->getDimensions().nbDims;
  T g = expand_rank(net_, weight(p + ".weight"), r);
  T b = w_.has(p + ".bias") ? expand_rank(net_, weight(p + ".bias"), r) : expand_rank(net_, constant(std::vector<float>(w_.at(p + ".weight").shape.numel(), 0.f), w_.at(p + ".weight").shape), r);
  auto* l = net_->addNormalization(*x, *g, *b, 1u << (r - 1));
  l->setEpsilon(eps);
  l->setComputePrecision(DataType::kFLOAT);
  sign("ln:" + p);
  return l->getOutput(0);
}
Net::T Net::rmsnorm(T x, const std::string& p, float eps) {
  const int r = x->getDimensions().nbDims;
  T x2 = mul(x, x);
  T m = net_->addReduce(*x2, ReduceOperation::kAVG, 1u << (r - 1), true)->getOutput(0);
  m = add(m, constant({eps}, Shape{1}));
  m = net_->addUnary(*m, UnaryOperation::kSQRT)->getOutput(0);
  T y = ew(net_, x, m, ElementWiseOperation::kDIV);
  sign("rms:" + p);
  return mul(y, weight(p + ".weight"));
}
Net::T Net::conv2d(T x, const std::string& p, int stride, int pad, int groups) {
  const auto& e = w_.at(p + ".weight");  // [out, in/g, kh, kw]
  keep_.emplace_back();
  auto wf = w_.to_f32(p + ".weight");
  keep_.back().assign(reinterpret_cast<const char*>(wf.data()), reinterpret_cast<const char*>(wf.data() + wf.size()));
  Weights W{DataType::kFLOAT, keep_.back().data(), int64_t(wf.size())};
  Weights B{DataType::kFLOAT, nullptr, 0};
  if (w_.has(p + ".bias")) {
    auto bf = w_.to_f32(p + ".bias");
    keep_.emplace_back(reinterpret_cast<const char*>(bf.data()), reinterpret_cast<const char*>(bf.data() + bf.size()));
    B = Weights{DataType::kFLOAT, keep_.back().data(), int64_t(bf.size())};
  }
  auto* c = net_->addConvolutionNd(*x, int(e.shape[0]), DimsHW(int(e.shape[2]), int(e.shape[3])), W, B);
  c->setStrideNd(DimsHW(stride, stride));
  c->setPaddingNd(DimsHW(pad, pad));
  c->setNbGroups(groups);
  sign("conv:" + p);
  return c->getOutput(0);
}
Net::T Net::gelu(T x, bool tanh_approx) {
  return net_->addActivation(*x, tanh_approx ? ActivationType::kGELU_TANH : ActivationType::kGELU_ERF)->getOutput(0);
}
Net::T Net::silu(T x) { return mul(x, sigmoid(x)); }
Net::T Net::relu(T x) { return net_->addActivation(*x, ActivationType::kRELU)->getOutput(0); }
Net::T Net::sigmoid(T x) { return net_->addActivation(*x, ActivationType::kSIGMOID)->getOutput(0); }
Net::T Net::softmax(T x, int axis) {
  const int r = x->getDimensions().nbDims;
  auto* s = net_->addSoftMax(*x);
  s->setAxes(1u << (axis < 0 ? r + axis : axis));
  return s->getOutput(0);
}
Net::T Net::reshape(T x, Shape s) {
  auto* l = net_->addShuffle(*x);
  l->setReshapeDimensions(dims(s));  // 0 = 그 축 그대로, −1 = 나머지
  return l->getOutput(0);
}
Net::T Net::transpose(T x, std::vector<int> perm) {
  auto* l = net_->addShuffle(*x);
  Permutation p{};
  for (size_t i = 0; i < perm.size(); ++i) p.order[i] = perm[i];
  l->setFirstTranspose(p);
  return l->getOutput(0);
}
Net::T Net::slice(T x, int axis, int64_t start, int64_t len) {
  Dims d = x->getDimensions();
  const int r = d.nbDims;
  if (axis < 0) axis += r;
  Dims st, sz, sd;
  st.nbDims = sz.nbDims = sd.nbDims = r;
  bool dyn = false;
  for (int i = 0; i < r; ++i) {
    st.d[i] = i == axis ? start : 0;
    sz.d[i] = i == axis ? len : d.d[i];
    sd.d[i] = 1;
    if (sz.d[i] < 0) dyn = true;
  }
  auto* l = net_->addSlice(*x, st, sz, sd);
  if (dyn) {  // 동적 축: 크기를 모양 텐서로(그 축만 len)
    T shp = net_->addShape(*x)->getOutput(0);  // int64 [r]
    std::vector<float> mask(r, 1.f), add_(r, 0.f);
    mask[axis] = 0.f;
    add_[axis] = float(len);
    // int64 모양 텐서 연산: 상수도 int64
    static std::vector<std::vector<int64_t>> keep64;
    keep64.emplace_back(r);
    for (int i = 0; i < r; ++i) keep64.back()[i] = i == axis ? 0 : 1;
    Dims one;
    one.nbDims = 1;
    one.d[0] = r;
    T m = net_->addConstant(one, Weights{DataType::kINT64, keep64.back().data(), r})->getOutput(0);
    keep64.emplace_back(r);
    for (int i = 0; i < r; ++i) keep64.back()[i] = i == axis ? len : 0;
    T a = net_->addConstant(one, Weights{DataType::kINT64, keep64.back().data(), r})->getOutput(0);
    T size = net_->addElementWise(*net_->addElementWise(*shp, *m, ElementWiseOperation::kPROD)->getOutput(0), *a, ElementWiseOperation::kSUM)->getOutput(0);
    l->setInput(2, *size);
  }
  sign("slice" + std::to_string(axis) + ":" + std::to_string(start) + "+" + std::to_string(len));
  return l->getOutput(0);
}
Net::T Net::concat(std::vector<T> xs, int axis) {
  auto* l = net_->addConcatenation(xs.data(), int(xs.size()));
  const int r = xs[0]->getDimensions().nbDims;
  l->setAxis(axis < 0 ? r + axis : axis);
  return l->getOutput(0);
}
Net::T Net::mean(T x, int axis, bool keep) {
  const int r = x->getDimensions().nbDims;
  return net_->addReduce(*x, ReduceOperation::kAVG, 1u << (axis < 0 ? r + axis : axis), keep)->getOutput(0);
}
Net::T Net::attention(T q, T k, T v, float s, T mask) {
  // [B,H,Nq,D]·[B,H,Nk,D]ᵀ → softmax → ·V. TensorRT 가 MHA 로 융합(fp16)
  T sc = matmul(scale(q, s), k, false, true);
  if (mask) sc = add(sc, mask);
  auto* sm = net_->addSoftMax(*sc);
  sm->setAxes(1u << 3);
  return matmul(sm->getOutput(0), v);
}
Net::T Net::rope(T x, T c, T sn, bool interleaved) {
  // x [B,H,N,D], c/sn [N, D/2]
  const int D = int(x->getDimensions().d[3]);
  if (!interleaved) {
    T x1 = slice(x, 3, 0, D / 2), x2 = slice(x, 3, D / 2, D / 2);
    T a = sub(mul(x1, c), mul(x2, sn));
    T b = add(mul(x2, c), mul(x1, sn));
    return concat({a, b}, 3);
  }
  Dims d = x->getDimensions();
  T xr = reshape(x, Shape{d.d[0], d.d[1], d.d[2], D / 2, 2});
  T x1 = reshape(slice(xr, 4, 0, 1), Shape{d.d[0], d.d[1], d.d[2], D / 2});
  T x2 = reshape(slice(xr, 4, 1, 1), Shape{d.d[0], d.d[1], d.d[2], D / 2});
  T a = sub(mul(x1, c), mul(x2, sn));
  T b = add(mul(x2, c), mul(x1, sn));
  T st = concat({reshape(a, Shape{d.d[0], d.d[1], d.d[2], D / 2, 1}), reshape(b, Shape{d.d[0], d.d[1], d.d[2], D / 2, 1})}, 4);
  return reshape(st, Shape{d.d[0], d.d[1], d.d[2], D});
}
void Net::profile(const char* in, Shape mn, Shape opt, Shape mx) {
  if (!prof_) prof_ = builder_->createOptimizationProfile();
  prof_->setDimensions(in, OptProfileSelector::kMIN, dims(mn));
  prof_->setDimensions(in, OptProfileSelector::kOPT, dims(opt));
  prof_->setDimensions(in, OptProfileSelector::kMAX, dims(mx));
  sign(std::string("prof:") + in + mn.str() + opt.str() + mx.str());
}

Engine Net::build(const std::string& cache, size_t ws_mb) {
  const size_t key = std::hash<std::string>{}(sig_ + "#" + w_.fingerprint());
  char hex[32];
  snprintf(hex, sizeof hex, "%016zx", key);
  const std::string plan = cache + "." + hex + ".plan";
  if (std::filesystem::exists(plan)) return Engine::load(plan);
  auto* cfg = builder_->createBuilderConfig();
  cfg->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, ws_mb << 20);
  if (fp16_) cfg->setFlag(BuilderFlag::kFP16);
  if (prof_) cfg->addOptimizationProfile(prof_);
  pam::log(Level::Info, "building TensorRT engine %s (this takes a while once)", plan.c_str());
  IHostMemory* m = builder_->buildSerializedNetwork(*net_, *cfg);
  delete cfg;
  PAM_CHECK(m, "TensorRT build failed: %s", plan.c_str());
  std::filesystem::create_directories(std::filesystem::path(plan).parent_path());
  {
    std::ofstream f(plan + ".tmp", std::ios::binary);
    f.write(static_cast<const char*>(m->data()), std::streamsize(m->size()));
  }
  std::filesystem::rename(plan + ".tmp", plan);
  delete m;
  return Engine::load(plan);
}

Engine::~Engine() {
  if (graph_) cudaGraphExecDestroy(graph_);
  delete ctx_;
  delete eng_;
  delete rt_;
}
Engine Engine::load(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  std::vector<char> b((std::istreambuf_iterator<char>(f)), {});
  Engine e;
  e.rt_ = createInferRuntime(logger());
  e.eng_ = e.rt_->deserializeCudaEngine(b.data(), b.size());
  PAM_CHECK(e.eng_, "deserialize %s", p.c_str());
  e.ctx_ = e.eng_->createExecutionContext();
  return e;
}
void Engine::set_input(const char* name, const Tensor& t) {
  Dims d;
  d.nbDims = int(t.shape().rank());
  for (int i = 0; i < d.nbDims; ++i) d.d[i] = t.shape()[i];
  PAM_CHECK(ctx_->setInputShape(name, d), "set input shape %s %s", name, t.shape().str().c_str());
  PAM_CHECK(ctx_->setTensorAddress(name, t.data()), "set input %s", name);
  in_shapes_[name] = t.shape().d;
}
Tensor& Engine::output(const char* name) {
  auto it = outs_.find(name);
  PAM_CHECK(it != outs_.end(), "no output %s (call run first)", name);
  return it->second;
}
void Engine::run(Stream& s) {
  std::string key;
  for (int i = 0; i < eng_->getNbIOTensors(); ++i) {
    const char* n = eng_->getIOTensorName(i);
    if (eng_->getTensorIOMode(n) != TensorIOMode::kOUTPUT) {
      key += n;
      key += ":" + std::to_string(reinterpret_cast<uintptr_t>(ctx_->getTensorAddress(n)));
      for (auto v : in_shapes_[n]) key += "," + std::to_string(v);
      continue;
    }
    Dims d = ctx_->getTensorShape(n);
    Shape sh;
    for (int k = 0; k < d.nbDims; ++k) sh.d.push_back(d.d[k]);
    auto it = outs_.find(n);
    if (it == outs_.end() || !(it->second.shape() == sh)) {
      outs_[n] = Tensor::empty(sh, pam_dt(eng_->getTensorDataType(n)), s);
      ctx_->setTensorAddress(n, outs_[n].data());
    }
    key += std::string(n) + ":" + std::to_string(reinterpret_cast<uintptr_t>(outs_[n].data()));
  }
  // 같은 모양 · 주소로 두 번째 부를 때 CUDA 그래프로 잡아 이후엔 그래프만 띄움
  if (graph_ && key == graph_key_) {
    PAM_CUDA(cudaGraphLaunch(graph_, s.get()));
    return;
  }
  static const bool no_graph = getenv("PAM_NO_GRAPH") != nullptr;
  if (key == graph_key_ && !graph_ && !no_graph) {
    cudaGraph_t g;
    PAM_CUDA(cudaStreamBeginCapture(s.get(), cudaStreamCaptureModeThreadLocal));
    const bool ok = ctx_->enqueueV3(s.get());
    PAM_CUDA(cudaStreamEndCapture(s.get(), &g));
    PAM_CHECK(ok, "enqueueV3 (capture)");
    PAM_CUDA(cudaGraphInstantiate(&graph_, g, 0));
    cudaGraphDestroy(g);
    PAM_CUDA(cudaGraphLaunch(graph_, s.get()));
    return;
  }
  if (graph_) {
    cudaGraphExecDestroy(graph_);
    graph_ = nullptr;
  }
  graph_key_ = key;
  PAM_CHECK(ctx_->enqueueV3(s.get()), "enqueueV3");
}

std::vector<float> rope_table_1d(int n, int dim, float theta) {
  const int h = dim / 2;
  std::vector<float> o(size_t(2) * n * h);
  for (int p = 0; p < n; ++p)
    for (int i = 0; i < h; ++i) {
      const double f = p / std::pow(double(theta), 2.0 * i / dim);
      o[size_t(p) * h + i] = float(std::cos(f));
      o[size_t(n) * h + size_t(p) * h + i] = float(std::sin(f));
    }
  return o;
}
std::vector<float> rope_table_2d(int hh, int ww, int dim, float theta) {
  // 앞 dim/4 쌍은 행, 뒤 dim/4 쌍은 열(축별 1D 표를 이어 붙임)
  const int h = dim / 2, q = h / 2, n = hh * ww;
  std::vector<float> o(size_t(2) * n * h);
  for (int y = 0; y < hh; ++y)
    for (int x = 0; x < ww; ++x) {
      const int p = y * ww + x;
      for (int i = 0; i < h; ++i) {
        const int pos = i < q ? y : x, k = i < q ? i : i - q;
        const double f = pos / std::pow(double(theta), 2.0 * k / (dim / 2));
        o[size_t(p) * h + i] = float(std::cos(f));
        o[size_t(n) * h + size_t(p) * h + i] = float(std::sin(f));
      }
    }
  return o;
}

}  // namespace pam
