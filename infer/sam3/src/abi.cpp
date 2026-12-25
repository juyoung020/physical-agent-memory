// C ABI: sam3.h (Rust pam-infer::sam3 가 부름)
#include <cstdlib>
#include <cstring>

#include "sam3.h"
#include "sam3.hpp"

using namespace sam3;

struct sam3_ctx {
  std::unique_ptr<Sam3> m;
  std::string err;
  uint8_t* rgb = nullptr;  // 호스트 사진 올릴 자리(장치)
  size_t cap = 0;
  ~sam3_ctx() {
    if (rgb) cudaFree(rgb);
  }
};

static Sam3::Options opts_of(const sam3_opts* o) {
  Sam3::Options so;
  so.max_objs = 6;
  if (o) {
    if (o->max_prompts >= 0) so.max_prompts = o->max_prompts;
    if (o->max_objs > 0) so.max_objs = o->max_objs;
    so.tracker = o->tracker != 0;
    if (o->max_tracks > 0) so.max_tracks = o->max_tracks;
    if (o->mem_frames > 1 && o->mem_frames <= 7) so.num_maskmem = o->mem_frames;
    if (o->img) so.img = o->img;
    so.f16_accum = o->f16_accum != 0;
    so.work_mb = o->work_mb;
  }
  return so;
}

// Instance → 상자로 자른 마스크(malloc)
template <class OUT>
static void export_instances(const std::vector<Instance>& v, int W, OUT* arr) {
  for (size_t i = 0; i < v.size(); ++i) {
    const Instance& in = v[i];
    OUT& o = arr[i];
    o.prompt = in.prompt;
    o.score = in.score;
    o.x0 = in.x0, o.y0 = in.y0, o.x1 = in.x1, o.y1 = in.y1;
    o.track_id = in.track_id;
    const int w = in.x1 - in.x0, h = in.y1 - in.y0;
    o.mask = static_cast<uint8_t*>(malloc(size_t(std::max(w, 1)) * std::max(h, 1)));
    for (int y = 0; y < h; ++y) memcpy(o.mask + size_t(y) * w, in.full_mask.data() + size_t(in.y0 + y) * W + in.x0, w);
  }
}

static const uint8_t* upload(sam3_ctx* c, const uint8_t* rgb, int w, int h) {
  cudaStream_t s = c->m->net().stream();
  const size_t n = size_t(w) * h * 3;
  if (n > c->cap) {
    if (c->rgb) cudaFree(c->rgb);
    c->rgb = nullptr, c->cap = 0;
    S3_CUDA(cudaMalloc(&c->rgb, n));
    c->cap = n;
  }
  S3_CUDA(cudaMemcpyAsync(c->rgb, rgb, n, cudaMemcpyHostToDevice, s));  // 모델 스트림 순서로
  pam::prof().h2d(n);
  return c->rgb;
}

template <class F>
static int guard(sam3_ctx* c, F f) {
  try {
    return f();
  } catch (const std::exception& e) {
    if (c) c->err = e.what();
    return -1;
  }
}

static int run(sam3_ctx* c, const uint8_t* rgb_dev, int w, int h, int np, const char* const* p, float thr, int track, sam3_instance** out,
               int* n_out) {
  std::vector<const char*> pr(p, p + np);
  std::vector<Instance> v;
  c->m->segment_rgb(rgb_dev, w, h, pr, thr, track != 0, v);
  *n_out = int(v.size());
  *out = static_cast<sam3_instance*>(calloc(std::max<size_t>(v.size(), 1), sizeof(sam3_instance)));
  export_instances(v, w, *out);
  for (size_t i = 0; i < v.size(); ++i) memcpy((*out)[i].box, v[i].box, sizeof(float) * 4);
  return 0;
}

extern "C" {
sam3_ctx* sam3_open(const char* dir, const sam3_opts* o, char* err, size_t errlen) {
  try {
    auto* c = new sam3_ctx;
    c->m = std::make_unique<Sam3>(dir, opts_of(o));
    return c;
  } catch (const std::exception& e) {
    if (err && errlen) {
      strncpy(err, e.what(), errlen - 1);
      err[errlen - 1] = 0;
    }
    return nullptr;
  }
}
void sam3_close(sam3_ctx* c) { delete c; }
const char* sam3_error(sam3_ctx* c) { return c ? c->err.c_str() : "null ctx"; }
int sam3_segment(sam3_ctx* c, const uint8_t* rgb, int w, int h, int np, const char* const* p, float thr, sam3_instance** out, int* n) {
  return guard(c, [&] { return run(c, upload(c, rgb, w, h), w, h, np, p, thr, 0, out, n); });
}
int sam3_track(sam3_ctx* c, const uint8_t* rgb, int w, int h, sam3_instance** out, int* n) {
  return guard(c, [&] { return run(c, upload(c, rgb, w, h), w, h, 0, nullptr, 0.f, 1, out, n); });
}
int sam3_segment_dev(sam3_ctx* c, const uint8_t* rgb, int w, int h, int np, const char* const* p, float thr, int track, sam3_instance** out,
                     int* n) {
  return guard(c, [&] { return run(c, rgb, w, h, np, p, thr, track, out, n); });
}
void sam3_free(sam3_instance* a, int n) {
  if (!a) return;
  for (int i = 0; i < n; ++i) free(a[i].mask);
  free(a);
}
int sam3_reset_tracks(sam3_ctx* c) {
  return guard(c, [&] {
    c->m->reset_tracks();
    return 0;
  });
}
int sam3_timing(sam3_ctx* c, float* ms) {
  const Timing& t = c->m->timing();
  ms[0] = t.vision_ms, ms[1] = t.text_ms, ms[2] = t.detect_ms, ms[3] = t.track_ms, ms[4] = t.seed_ms, ms[5] = t.total_ms;
  ms[6] = t.decode_ms, ms[7] = t.nms_ms;
  return 0;
}
size_t sam3_gpu_bytes(sam3_ctx* c) { return c ? c->m->gpu_bytes() : 0; }
}
extern "C" void sam3_memory_limit(size_t bytes) { pam::set_memory_limit(bytes); }
extern "C" int sam3_segment_feat(sam3_ctx* c, const float* feat, int w, int h, int np, const char* const* p, float thr, sam3_instance** out,
                                 int* n) {
  return guard(c, [&] {
    std::vector<const char*> pr(p, p + np);
    std::vector<Instance> v;
    c->m->segment_feat(feat, w, h, pr, thr, v);
    *n = int(v.size());
    *out = static_cast<sam3_instance*>(calloc(std::max<size_t>(v.size(), 1), sizeof(sam3_instance)));
    export_instances(v, w, *out);
    for (size_t i = 0; i < v.size(); ++i) memcpy((*out)[i].box, v[i].box, sizeof(float) * 4);
    return 0;
  });
}
extern "C" int sam3_trunk(sam3_ctx* c, const uint8_t* rgb, int w, int h, float* feat) {
  return guard(c, [&] {
    c->m->trunk(upload(c, rgb, w, h), w, h, feat);
    return 0;
  });
}
extern "C" int sam3_everything(sam3_ctx* c, const float* feat, int w, int h, int points_per_side, float pred_iou_thresh, float stability_thresh,
                               float box_nms_thresh, const uint8_t* stop, sam3_instance** out, int* n) {
  return guard(c, [&] {
    AmgOpts a;
    a.points_per_side = points_per_side, a.pred_iou_thresh = pred_iou_thresh, a.stability_thresh = stability_thresh, a.box_nms_thresh = box_nms_thresh;
    std::vector<Instance> v;
    if (!c->m->everything(feat, w, h, a, v, stop)) return 1;
    *n = int(v.size());
    *out = static_cast<sam3_instance*>(calloc(std::max<size_t>(v.size(), 1), sizeof(sam3_instance)));
    export_instances(v, w, *out);
    for (size_t i = 0; i < v.size(); ++i) memcpy((*out)[i].box, v[i].box, sizeof(float) * 4);
    return 0;
  });
}
