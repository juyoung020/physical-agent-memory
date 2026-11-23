// pam-infer core 에 "da3mv" 로 등록: pam_depth_mv(호스트 사진) · pam_depth_frames(장치 프레임, 복사 없음).
// 모델 폴더(dir) = DA3-LARGE 또는 DA3-GIANT. 엔진은 처음 부를 때 사진 크기로 만든다.
#include <map>
#include <memory>
#include <mutex>

#include "engine.h"
#include "pam/frame.hpp"
#include "pam/registry.hpp"

namespace {

class Da3mvModel : public pam::Model {
 public:
  explicit Da3mvModel(const std::string& dir) : dir_(dir) {
    // 작업 버퍼 · 가중치를 core 프로세스 풀(Tensor::empty: cudaMallocAsync + 메모리 상한 셈)에서
    al_.alloc = [this](size_t n, cudaStream_t) -> void* {
      pam::Tensor t = pam::Tensor::empty(pam::Shape{int64_t(n)}, pam::DType::U8, ps_);
      ps_.sync();
      void* p = t.data();
      std::lock_guard<std::mutex> l(mu_);
      held_.emplace(p, std::move(t));
      return p;
    };
    al_.free = [this](void* p, cudaStream_t) {
      std::lock_guard<std::mutex> l(mu_);
      held_.erase(p);
    };
  }
  ~Da3mvModel() override { e_.reset(); }

  int depth_mv(int n, const uint8_t* const* rgb, int w, int h, const float* K, const float* T, float* od, float* oc) override {
    try {
      Engine& e = engine(w, h, n);
      for (int i = 0; i < n; ++i) e.put(i, rgb[i]);
      return finish(e, n, K, T, od, oc);
    } catch (const std::exception& ex) {
      pam::log(pam::Level::Error, "da3mv: %s", ex.what());
      return -1;
    }
  }

  int depth_frames(int n, pam::Frame* const* f, const float* K, const float* T, float* od, float* oc) override {
    try {
      Engine& e = engine(f[0]->w, f[0]->h, n);
      for (int i = 0; i < n; ++i) {
        D3_CHECK(f[i]->w == f[0]->w && f[i]->h == f[0]->h, "frames differ in size");
        f[i]->wait_on(e.stream());
        e.put_device(i, static_cast<const uint8_t*>(f[i]->rgb.data()), size_t(f[i]->w) * 3);
      }
      return finish(e, n, K, T, od, oc);
    } catch (const std::exception& ex) {
      pam::log(pam::Level::Error, "da3mv: %s", ex.what());
      return -1;
    }
  }

 private:
  using Engine = d3::Engine;
  Engine& engine(int w, int h, int n) {
    if (!e_ || w != w_ || h != h_ || n > maxn_) {
      e_.reset();
      maxn_ = std::max(n, 4);
      e_ = std::make_unique<Engine>(dir_, w, h, maxn_, maxn_, true, 504, al_);
      w_ = w, h_ = h;
    }
    return *e_;
  }
  int finish(Engine& e, int n, const float* K, const float* T, float* od, float* oc) {
    std::vector<int> slots(n);
    for (int i = 0; i < n; ++i) slots[i] = i;
    const auto r = e.run(n, slots.data(), K, T);
    const size_t px = size_t(n) * w_ * h_;
    if (od) D3_CUDA(cudaMemcpyAsync(od, e.depth(), px * 4, cudaMemcpyDeviceToHost, e.stream()));
    if (oc) D3_CUDA(cudaMemcpyAsync(oc, e.conf(), px * 4, cudaMemcpyDeviceToHost, e.stream()));
    D3_CUDA(cudaStreamSynchronize(e.stream()));
    last_prof.launches = r.launches;
    last_prof.gpu_ms = r.gpu_ms;
    last_prof.wall_ms = r.wall_ms;
    last_prof.d2h = (od ? px * 4 : 0) + (oc ? px * 4 : 0);
    return 0;
  }
  std::string dir_;
  pam::Stream ps_;
  std::mutex mu_;
  std::map<void*, pam::Tensor> held_;
  d3::Allocator al_;
  std::unique_ptr<Engine> e_;
  int w_ = 0, h_ = 0, maxn_ = 0;
};

const bool reg = pam::register_model("da3mv", [](const std::string& dir, const pam_opts&) {
  return std::unique_ptr<pam::Model>(new Da3mvModel(dir));
});

}  // namespace
