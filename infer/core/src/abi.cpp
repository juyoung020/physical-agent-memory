// C ABI: kind → 등록된 모델. 예외는 경계에서 잡아 문자열로
#include <algorithm>
#include <atomic>
#include <cstring>
#include <map>
#include <mutex>
#include <vector>

#include "pam/registry.hpp"

struct pam_model {
  std::unique_ptr<pam::Model> m;
  std::string err;
  bool warned = false;
};
struct pam_frame {
  std::unique_ptr<pam::Frame> f;
  std::vector<uint8_t> host;  // 호스트로 내린 사본(장치 경로가 없는 모델에만, 한 번)
  const uint8_t* host_rgb() {
    if (host.empty()) {
      host.resize(size_t(f->w) * f->h * 3);
      pam::Stream s;
      f->wait_on(s.get());
      f->rgb.download(host.data(), s);
      s.sync();
    }
    return host.data();
  }
};

namespace pam {
static std::map<std::string, Factory>& reg() {
  static std::map<std::string, Factory> r;
  return r;
}
bool register_model(const std::string& kind, Factory f) {
  reg()[kind] = std::move(f);
  return true;
}
}  // namespace pam

// 장치 문맥이 망가졌는지(illegal address 같은 sticky 오류): 한 번 망가지면 프로세스의 모든 CUDA 호출이 실패하므로
// 더 부르지 않고 -10 을 돌려줌. 부르는 쪽(감시자)은 pam_device_ok() 로 보고 프로세스를 다시 띄운다
static std::atomic<int> g_dead{0};
static bool sticky(cudaError_t e) {
  return e == cudaErrorIllegalAddress || e == cudaErrorLaunchFailure || e == cudaErrorIllegalInstruction || e == cudaErrorMisalignedAddress ||
         e == cudaErrorHardwareStackError || e == cudaErrorInvalidPc || e == cudaErrorAssert || e == cudaErrorECCUncorrectable;
}
template <class F>
static int guard(pam_model* m, F f) {
  if (g_dead.load()) {
    if (m) m->err = "CUDA context is broken (sticky error); restart the process";
    return -10;
  }
  try {
    const int r = f();
    const cudaError_t e = cudaPeekAtLastError();
    if (sticky(e)) g_dead = 1;
    return r;
  } catch (const std::exception& ex) {
    if (m) m->err = ex.what();
    const cudaError_t e = cudaGetLastError();
    if (sticky(e) || sticky(cudaStreamQuery(nullptr))) g_dead = 1;
    return g_dead.load() ? -10 : -1;
  }
}

extern "C" {
pam_model* pam_open(const char* kind, const char* dir, const pam_opts* o, char* err, size_t errlen) {
  pam_opts op = o ? *o : pam_opts{0, 4096, 1, nullptr};
  try {
    auto it = pam::reg().find(kind);
    PAM_CHECK(it != pam::reg().end(), "unknown model kind %s (not linked?)", kind);
    // 프로세스 풀 상한은 줄이지 않음: 모델 여럿이 한 프로세스에 있을 때 뒤에 연 모델의 작은 값이 앞 모델들을 막지 않게(가장 큰 값)
    if (op.mem_limit_mb) pam::set_memory_limit(std::max(pam::memory_limit(), size_t(op.mem_limit_mb) << 20));
    PAM_CUDA(cudaSetDevice(op.device));
    auto* m = new pam_model;
    m->m = it->second(dir, op);
    return m;
  } catch (const std::exception& e) {
    if (err && errlen) {
      strncpy(err, e.what(), errlen - 1);
      err[errlen - 1] = 0;
    }
    return nullptr;
  }
}
void pam_close(pam_model* m) { delete m; }
pam_frame* pam_frame_jpeg(const uint8_t* jpg, size_t n, char* err, size_t errlen) {
  try {
    auto* f = new pam_frame;
    f->f = pam::frame_from_jpeg(jpg, n);
    return f;
  } catch (const std::exception& e) {
    if (err && errlen) {
      strncpy(err, e.what(), errlen - 1);
      err[errlen - 1] = 0;
    }
    return nullptr;
  }
}
int pam_frame_size(pam_frame* f, int* w, int* h) {
  if (!f) return -1;
  *w = f->f->w;
  *h = f->f->h;
  return 0;
}
void pam_frame_free(pam_frame* f) { delete f; }
static void warn_once(pam_model* m, const char* what) {
  if (!m->warned) pam::log(pam::Level::Warn, "%s: no device-frame path in this model, copying the frame to the host", what);
  m->warned = true;
}
int pam_segment_frame(pam_model* m, pam_frame* f, int np, const char* const* p, float thr, int track, pam_instance** out, int* n_out) {
  return guard(m, [&] {
    int r = m->m->segment_frame(*f->f, np, p, thr, track, out, n_out);
    if (r != -3) return r;
    warn_once(m, "segment");
    return m->m->segment(f->host_rgb(), f->f->w, f->f->h, np, p, thr, track, out, n_out);
  });
}
int pam_embed_boxes(pam_model* m, pam_frame* f, int n, const int* b, int use_masks, float* out, int dim) {
  return guard(m, [&] {
    int r = m->m->embed_boxes(*f->f, n, b, use_masks, out, dim);
    if (r != -3) return r;
    warn_once(m, "embed_boxes");
    // 대신: 상자마다 호스트에서 잘라 embed_images
    const uint8_t* rgb = f->host_rgb();
    std::vector<std::vector<uint8_t>> crops(n);
    std::vector<const uint8_t*> ptr(n);
    std::vector<int> ws(n), hs(n);
    for (int i = 0; i < n; ++i) {
      const int x0 = b[4 * i], y0 = b[4 * i + 1], x1 = b[4 * i + 2], y1 = b[4 * i + 3];
      ws[i] = x1 - x0;
      hs[i] = y1 - y0;
      crops[i].resize(size_t(ws[i]) * hs[i] * 3);
      for (int y = y0; y < y1; ++y) memcpy(&crops[i][size_t(y - y0) * ws[i] * 3], rgb + (size_t(y) * f->f->w + x0) * 3, size_t(ws[i]) * 3);
      ptr[i] = crops[i].data();
    }
    return m->m->embed_images(n, ptr.data(), ws.data(), hs.data(), out, dim);
  });
}
int pam_depth_frames(pam_model* m, int n, pam_frame* const* fs, const float* K, const float* T, float* d, float* c) {
  return guard(m, [&] {
    std::vector<pam::Frame*> v(n);
    for (int i = 0; i < n; ++i) v[i] = fs[i]->f.get();
    int r = m->m->depth_frames(n, v.data(), K, T, d, c);
    if (r != -3) return r;
    warn_once(m, "depth");
    std::vector<const uint8_t*> p(n);
    for (int i = 0; i < n; ++i) p[i] = fs[i]->host_rgb();
    return m->m->depth_mv(n, p.data(), fs[0]->f->w, fs[0]->f->h, K, T, d, c);
  });
}
int pam_depth_step(pam_model* m, const uint8_t* rgb, int w, int h, const float* K, const float* T, int k, float* d, float* c,
                   pam_depth_step_info* info) {
  return guard(m, [&] { return m->m->depth_step(rgb, w, h, K, T, k, d, c, info); });
}
int pam_depth_step_frame(pam_model* m, pam_frame* f, const float* K, const float* T, int k, float* d, float* c, pam_depth_step_info* info) {
  return guard(m, [&] {
    int r = m->m->depth_step_frame(*f->f, K, T, k, d, c, info);
    if (r != -3) return r;
    warn_once(m, "depth_step");
    return m->m->depth_step(f->host_rgb(), f->f->w, f->f->h, K, T, k, d, c, info);
  });
}
int pam_depth_reset(pam_model* m) {
  return guard(m, [&] { return m->m->depth_reset(); });
}
int pam_depth_config(pam_model* m, const pam_depth_stream_opts* o) {
  return guard(m, [&] { return m->m->depth_config(o); });
}
int pam_device_ok(void) { return g_dead.load() ? 0 : 1; }
int pam_last_prof(pam_model* m, pam_prof* o) {
  if (!m || !o) return -1;
  auto& r = m->m->last_prof;
  *o = pam_prof{r.launches, r.h2d, r.d2h, r.gpu_ms, r.wall_ms};
  return 0;
}
const char* pam_last_error(pam_model* m) { return m ? m->err.c_str() : "null model"; }
int pam_dim(pam_model* m) {
  return guard(m, [&] { return m->m->dim(); });
}
int pam_embed_images(pam_model* m, int n, const uint8_t* const* rgb, const int* w, const int* h, float* out, int dim) {
  return guard(m, [&] { return m->m->embed_images(n, rgb, w, h, out, dim); });
}
int pam_embed_texts(pam_model* m, int n, const char* const* t, float* out, int dim) {
  return guard(m, [&] { return m->m->embed_texts(n, t, out, dim); });
}
int pam_embed_token_ids(pam_model* m, int n, const int32_t* ids, int ctx, float* out, int dim) {
  return guard(m, [&] { return m->m->embed_token_ids(n, ids, ctx, out, dim); });
}
int pam_segment(pam_model* m, const uint8_t* rgb, int w, int h, int np, const char* const* p, float thr, int track, pam_instance** out,
                int* n_out) {
  return guard(m, [&] { return m->m->segment(rgb, w, h, np, p, thr, track, out, n_out); });
}
void pam_free_masks(pam_instance* a, int n) {
  if (!a) return;
  for (int i = 0; i < n; ++i) free(a[i].mask);
  free(a);
}
int pam_object_mesh(pam_model* m, const uint8_t* rgb, int w, int h, const uint8_t* mask, const float* depth, const float* K, pam_mesh* out) {
  return guard(m, [&] { return m->m->object_mesh(rgb, w, h, mask, depth, K, out); });
}
void pam_free_mesh(pam_mesh* x) {
  if (!x) return;
  free(x->verts);
  free(x->faces);
  free(x->vert_conf);
  free(x->vert_rgb);
  free(x->face_label);
  x->verts = x->vert_conf = x->vert_rgb = nullptr;
  x->faces = nullptr;
  x->face_label = nullptr;
}
int pam_depth_mv(pam_model* m, int n, const uint8_t* const* rgb, int w, int h, const float* K, const float* T, float* d, float* c) {
  return guard(m, [&] { return m->m->depth_mv(n, rgb, w, h, K, T, d, c); });
}
}
