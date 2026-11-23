// C ABI: kind → 등록된 모델. 예외는 경계에서 잡아 문자열로
#include <cstring>
#include <map>
#include <mutex>

#include "pam/registry.hpp"

struct pam_model {
  std::unique_ptr<pam::Model> m;
  std::string err;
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

template <class F>
static int guard(pam_model* m, F f) {
  try {
    return f();
  } catch (const std::exception& e) {
    if (m) m->err = e.what();
    return -1;
  }
}

extern "C" {
pam_model* pam_open(const char* kind, const char* dir, const pam_opts* o, char* err, size_t errlen) {
  pam_opts op = o ? *o : pam_opts{0, 4096, 1, nullptr};
  try {
    auto it = pam::reg().find(kind);
    PAM_CHECK(it != pam::reg().end(), "unknown model kind %s (not linked?)", kind);
    if (op.mem_limit_mb) pam::set_memory_limit(op.mem_limit_mb << 20);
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
int pam_segment(pam_model* m, const uint8_t* rgb, int w, int h, int np, const char* const* p, float thr, int track, pam_instance** out,
                int* n_out) {
  return guard(m, [&] { return m->m->segment(rgb, w, h, np, p, thr, track, out, n_out); });
}
void pam_free_masks(pam_instance* a, int n) {
  if (!a) return;
  for (int i = 0; i < n; ++i) free(a[i].mask);
  free(a);
}
int pam_object_mesh(pam_model* m, const uint8_t* rgb, int w, int h, const uint8_t* mask, const float* K, pam_mesh* out) {
  return guard(m, [&] { return m->m->object_mesh(rgb, w, h, mask, K, out); });
}
void pam_free_mesh(pam_mesh* x) {
  if (!x) return;
  free(x->verts);
  free(x->faces);
  free(x->vert_conf);
  free(x->vert_rgb);
  x->verts = x->vert_conf = x->vert_rgb = nullptr;
  x->faces = nullptr;
}
int pam_depth_mv(pam_model* m, int n, const uint8_t* const* rgb, int w, int h, const float* K, const float* T, float* d, float* c) {
  return guard(m, [&] { return m->m->depth_mv(n, rgb, w, h, K, T, d, c); });
}
}
