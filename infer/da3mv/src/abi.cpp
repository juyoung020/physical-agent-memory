#include <cstring>
#include <memory>
#include <vector>

#include "da3mv.h"
#include "engine.h"

struct da3mv {
  std::unique_ptr<d3::Engine> e;
  std::string err;
  int w = 0, h = 0;
  bool pose = true;
};

namespace {
template <class F>
int guard(da3mv* m, F&& f) {
  if (!m) return -1;
  try {
    f();
    return 0;
  } catch (const std::exception& ex) {
    m->err = ex.what();
    return -1;
  }
}
}  // namespace

extern "C" {

da3mv* da3mv_open(const char* dir, int w, int h, const da3mv_opts* o, char* err, size_t errlen) {
  da3mv_opts d{8, 16, 0, 0, 504, 0};
  if (o) d = *o;
  if (d.max_views <= 0) d.max_views = 8;
  if (d.slots <= 0) d.slots = 16;
  try {
    auto m = std::make_unique<da3mv>();
    m->e = std::make_unique<d3::Engine>(dir, w, h, d.max_views, std::max(d.slots, d.max_views), d.no_graph == 0,
                                          d.proc_res > 0 ? d.proc_res : 504);
    m->e->scale_mode = d.scale_mode == 1 ? d3::Engine::kMedian : d3::Engine::kUmeyama;
    m->w = w, m->h = h;
    m->pose = d.no_pose == 0;
    return m.release();
  } catch (const std::exception& ex) {
    if (err && errlen) {
      std::strncpy(err, ex.what(), errlen - 1);
      err[errlen - 1] = 0;
    }
    return nullptr;
  }
}

void da3mv_close(da3mv* m) { delete m; }
const char* da3mv_last_error(da3mv* m) { return m ? m->err.c_str() : "null"; }
size_t da3mv_device_bytes(da3mv* m) { return m ? m->e->device_bytes() : 0; }
size_t da3mv_weight_bytes(da3mv* m) { return m ? m->e->weight_bytes() : 0; }

int da3mv_select_views(int n, const float* T, const float* speed, int target, int k, const da3mv_select_opts* o, int* out) {
  if (!T || !out || n <= 0 || target < 0 || target >= n || k <= 0) return -1;
  d3::SelectOpts s;
  if (o) {
    if (o->min_baseline >= 0) s.min_baseline = o->min_baseline;
    if (o->max_dist > 0) s.max_dist = o->max_dist;
    if (o->max_angle_deg > 0) s.max_angle_deg = o->max_angle_deg;
    s.max_speed = o->max_speed > 0 ? o->max_speed : 1e9f;
  }
  try {
    return d3::select_views(n, T, speed, target, k, s, out);
  } catch (const std::exception&) {
    return -1;
  }
}

int da3mv_put(da3mv* m, int slot, const uint8_t* rgb) {
  return guard(m, [&] { m->e->put(slot, rgb); });
}
int da3mv_put_device(da3mv* m, int slot, const uint8_t* rgb, size_t pitch) {
  return guard(m, [&] { m->e->put_device(slot, rgb, pitch); });
}

int da3mv_run(da3mv* m, int n, const int* slots, const float* K, const float* T, float* od, float* oc, da3mv_info* info) {
  return guard(m, [&] {
    auto r = m->e->run(n, slots, K, T, m->pose);
    const size_t px = size_t(n) * m->w * m->h;
    if (od) D3_CUDA(cudaMemcpyAsync(od, m->e->depth(), px * 4, cudaMemcpyDeviceToHost, m->e->stream()));
    if (oc) D3_CUDA(cudaMemcpyAsync(oc, m->e->conf(), px * 4, cudaMemcpyDeviceToHost, m->e->stream()));
    if (od || oc) D3_CUDA(cudaStreamSynchronize(m->e->stream()));
    if (info) {
      info->scale = float(r.scale), info->scale_umeyama = float(r.scale_umeyama), info->scale_median = float(r.scale_median);
      info->gpu_ms = r.gpu_ms, info->wall_ms = r.wall_ms, info->launches = r.launches;
    }
  });
}

int da3mv_stream_config(da3mv* m, const da3mv_stream_opts* o) {
  return guard(m, [&] {
    d3::StreamOpts s;
    if (o) {
      if (o->kf_min_dist > 0) s.kf_min_dist = o->kf_min_dist;
      if (o->kf_min_angle_deg > 0) s.kf_min_angle_deg = o->kf_min_angle_deg;
      if (o->sel.min_baseline >= 0) s.sel.min_baseline = o->sel.min_baseline;
      if (o->sel.max_dist > 0) s.sel.max_dist = o->sel.max_dist;
      if (o->sel.max_angle_deg > 0) s.sel.max_angle_deg = o->sel.max_angle_deg;
    }
    m->e->stream_opts = s;
  });
}
int da3mv_stream_reset(da3mv* m) {
  return guard(m, [&] { m->e->stream_reset(); });
}
int da3mv_step(da3mv* m, const uint8_t* rgb, const uint8_t* rgb_dev, size_t pitch, const float* K, const float* T, int k,
               float* od, float* oc, da3mv_step_info* info) {
  return guard(m, [&] {
    D3_CHECK(rgb || rgb_dev, "da3mv_step: no image");
    const auto r = m->e->step(rgb, rgb_dev, pitch ? pitch : size_t(m->w) * 3, K, T, k);
    const size_t px = size_t(m->w) * m->h;
    if (od) D3_CUDA(cudaMemcpyAsync(od, m->e->depth(), px * 4, cudaMemcpyDeviceToHost, m->e->stream()));
    if (oc) D3_CUDA(cudaMemcpyAsync(oc, m->e->conf(), px * 4, cudaMemcpyDeviceToHost, m->e->stream()));
    if (od || oc) D3_CUDA(cudaStreamSynchronize(m->e->stream()));
    if (info) {
      info->run.scale = float(r.run.scale), info->run.scale_umeyama = float(r.run.scale_umeyama);
      info->run.scale_median = float(r.run.scale_median), info->run.gpu_ms = r.run.gpu_ms, info->run.wall_ms = r.run.wall_ms;
      info->run.launches = r.run.launches;
      info->views = r.views, info->keyframe = r.keyframe, info->ring = r.ring;
    }
  });
}

const float* da3mv_depth_dev(da3mv* m) { return m ? m->e->depth() : nullptr; }
const float* da3mv_conf_dev(da3mv* m) { return m ? m->e->conf() : nullptr; }

const float* da3mv_points(da3mv* m, int n, float* out) {
  const float* p = nullptr;
  if (guard(m, [&] {
        p = m->e->points(n);
        if (out) D3_CUDA(cudaMemcpy(out, p, size_t(n) * m->w * m->h * 3 * 4, cudaMemcpyDeviceToHost));
      }) != 0)
    return nullptr;
  return p;
}

int da3mv_infer(da3mv* m, int n, const uint8_t* const* rgb, const float* K, const float* T, float* od, float* oc,
                da3mv_info* info) {
  std::vector<int> slots(n);
  for (int i = 0; i < n; ++i) {
    slots[i] = i;
    if (da3mv_put(m, i, rgb[i]) != 0) return -1;
  }
  return da3mv_run(m, n, slots.data(), K, T, od, oc, info);
}

}  // extern "C"
