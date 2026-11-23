// pam-sam3d C ABI(include/pam/sam3d.h)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <cmath>

#include "geom.hpp"
#include "pam/sam3d.h"
#include "pipeline.hpp"
#include "pam/tensor.hpp"

using namespace s3d;

static thread_local std::string g_err;

template <class F>
static int guard(F&& f) {
  try {
    return f();
  } catch (const std::exception& e) {
    g_err = e.what();
    return -1;
  }
}

static Mesh from_c(const pam_s3d_mesh* m) {
  if (!m || m->nv <= 0 || m->nf <= 0 || !m->verts || !m->faces) throw std::runtime_error("빈 메쉬");
  Mesh o;
  o.v.resize(m->nv);
  for (int i = 0; i < m->nv; i++) o.v[i] = {m->verts[3 * i], m->verts[3 * i + 1], m->verts[3 * i + 2]};
  o.f.resize(m->nf);
  for (int i = 0; i < m->nf; i++) {
    for (int k = 0; k < 3; k++) {
      int x = m->faces[3 * i + k];
      if (x < 0 || x >= m->nv) throw std::runtime_error("면 번호가 범위 밖");
      o.f[i][k] = x;
    }
  }
  if (m->vlabel) o.label.assign(m->vlabel, m->vlabel + m->nv);
  return o;
}

static void to_c(const Mesh& m, pam_s3d_mesh* out) {
  out->nv = (int)m.v.size();
  out->nf = (int)m.f.size();
  out->verts = (float*)malloc(sizeof(float) * 3 * std::max(1, out->nv));
  out->faces = (int*)malloc(sizeof(int) * 3 * std::max(1, out->nf));
  out->vlabel = (uint8_t*)calloc(std::max(1, out->nv), 1);
  out->flabel = (uint8_t*)calloc(std::max(1, out->nf), 1);
  for (int i = 0; i < out->nv; i++)
    for (int k = 0; k < 3; k++) out->verts[3 * i + k] = (float)m.v[i][k];
  for (int i = 0; i < out->nf; i++)
    for (int k = 0; k < 3; k++) out->faces[3 * i + k] = m.f[i][k];
  if (m.label.size() == m.v.size()) {
    memcpy(out->vlabel, m.label.data(), out->nv);
    for (int i = 0; i < out->nf; i++)
      out->flabel[i] = (m.label[m.f[i][0]] && m.label[m.f[i][1]] && m.label[m.f[i][2]]) ? PAM_S3D_MEASURED : PAM_S3D_INFERRED;
  }
}

// 제자리 수정: 위상은 같으므로 꼭짓점 · 표지만 되씀
static void write_back(const Mesh& m, pam_s3d_mesh* out) {
  for (int i = 0; i < out->nv; i++)
    for (int k = 0; k < 3; k++) out->verts[3 * i + k] = (float)m.v[i][k];
  if (!out->vlabel) out->vlabel = (uint8_t*)calloc(out->nv, 1);
  if (!out->flabel) out->flabel = (uint8_t*)calloc(out->nf, 1);
  for (int i = 0; i < out->nv; i++) out->vlabel[i] = m.label[i];
  for (int i = 0; i < out->nf; i++)
    out->flabel[i] = (m.label[m.f[i][0]] && m.label[m.f[i][1]] && m.label[m.f[i][2]]) ? PAM_S3D_MEASURED : PAM_S3D_INFERRED;
}

static Sim3 sim_from(const float* T, float scale) {
  // T = [R t] 강체(행 우선). R 에 크기가 섞여 있으면 행 길이로 떼어 냄
  Sim3 s;
  double sc = 0;
  for (int i = 0; i < 3; i++) sc += std::sqrt(T[i * 4] * T[i * 4] + T[i * 4 + 1] * T[i * 4 + 1] + T[i * 4 + 2] * T[i * 4 + 2]);
  sc /= 3;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) s.R[i][j] = T[i * 4 + j] / sc;
  s.t = {T[3], T[7], T[11]};
  s.s = scale * sc;
  return s;
}
static void sim_to(const Sim3& s, float* T, float* scale) {
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) T[i * 4 + j] = (float)s.R[i][j];
    T[i * 4 + 3] = (float)s.t[i];
  }
  T[12] = T[13] = T[14] = 0, T[15] = 1;
  *scale = (float)s.s;
}
static Camera cam_from(const float* K, int w, int h) { return {K[0], K[4], K[2], K[5], w, h}; }

struct pam_s3d_gen {
  std::unique_ptr<s3dnn::Pipeline> p;
};

extern "C" {

pam_s3d_gen* pam_s3d_open(const char* weights, const pam_s3d_gen_opts* o, char* err, size_t errlen) {
  try {
    s3dnn::PipeOpts po;
    size_t mem = 3000;
    if (o) {
      if (o->ss_steps > 0) po.ss_steps = o->ss_steps;
      if (o->slat_steps > 0) po.slat_steps = o->slat_steps;
      po.ss_cfg = o->ss_cfg, po.slat_cfg = o->slat_cfg, po.resident = o->resident != 0;
      if (o->mem_limit_mb) mem = o->mem_limit_mb;
      if (o->seed) po.seed = o->seed;
    }
    pam::set_memory_limit(mem << 20);
    auto g = std::make_unique<pam_s3d_gen>();
    g->p = std::make_unique<s3dnn::Pipeline>(weights, po);  // 실패하면 예외 → 잡은 것 모두 풀림
    return g.release();
  } catch (const std::exception& e) {
    if (err && errlen) snprintf(err, errlen, "%s", e.what());
    return nullptr;
  }
}
void pam_s3d_close(pam_s3d_gen* g) { delete g; }

int pam_s3d_generate(pam_s3d_gen* g, const uint8_t* rgb, const uint8_t* mask, const float* depth, const float* K, int w, int h, pam_s3d_mesh* out,
                     float* T, float* scale, float* ms) {
  return guard([&] {
    auto r = g->p->run(rgb, mask, depth, K, w, h);
    Mesh m;
    m.v.resize(r.v.size() / 3);
    for (size_t i = 0; i < m.v.size(); i++) m.v[i] = {r.v[3 * i], r.v[3 * i + 1], r.v[3 * i + 2]};
    m.f.resize(r.f.size() / 3);
    for (size_t i = 0; i < m.f.size(); i++) m.f[i] = {r.f[3 * i], r.f[3 * i + 1], r.f[3 * i + 2]};
    to_c(m, out);
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) T[i * 4 + j] = r.R[i * 3 + j];
      T[i * 4 + 3] = r.t[i];
    }
    T[12] = T[13] = T[14] = 0, T[15] = 1;
    *scale = r.s;
    if (ms) memcpy(ms, r.ms, sizeof(r.ms));
    return 0;
  });
}

const char* pam_s3d_last_error(void) { return g_err.c_str(); }

void pam_s3d_free_mesh(pam_s3d_mesh* m) {
  if (!m) return;
  free(m->verts), free(m->faces), free(m->vlabel), free(m->flabel);
  *m = pam_s3d_mesh{};
}
void pam_s3d_free_meshes(pam_s3d_mesh* m, int n) {
  if (!m) return;
  for (int i = 0; i < n; i++) pam_s3d_free_mesh(&m[i]);
  free(m);
}

int pam_s3d_depth_points(const float* depth, const uint8_t* mask, int w, int h, const float* K, int stride, float** out, int* n) {
  return guard([&] {
    stride = std::max(1, stride);
    std::vector<float> p;
    for (int y = 0; y < h; y += stride)
      for (int x = 0; x < w; x += stride) {
        size_t i = (size_t)y * w + x;
        if (mask && !mask[i]) continue;
        float d = depth[i];
        if (!(d > 0) || !std::isfinite(d)) continue;
        p.push_back((x - K[2]) / K[0] * d), p.push_back((y - K[5]) / K[4] * d), p.push_back(d);
      }
    *n = (int)p.size() / 3;
    *out = (float*)malloc(sizeof(float) * std::max<size_t>(1, p.size()));
    memcpy(*out, p.data(), sizeof(float) * p.size());
    return 0;
  });
}

int pam_s3d_watertight(const pam_s3d_mesh* in, int res, pam_s3d_mesh* out) {
  return guard([&] {
    Mesh m = from_c(in);
    Mesh w = watertight(m, res > 0 ? res : 96);
    if (!m.label.empty()) {  // 표지: 가장 가까운 원래 꼭짓점에서
      V3 lo, hi;
      bbox(m, lo, hi);
      w.label.assign(w.v.size(), 0);
      // 단순 격자 최근접
      double cell = norm(hi - lo) / 64;
      std::unordered_map<uint64_t, std::vector<int>> g;
      auto k1 = [&](double x) { return (int64_t)std::floor(x / cell); };
      auto key = [](int64_t x, int64_t y, int64_t z) {
        return ((uint64_t)(x & 0x1fffff) << 42) | ((uint64_t)(y & 0x1fffff) << 21) | (uint64_t)(z & 0x1fffff);
      };
      for (int i = 0; i < (int)m.v.size(); i++) g[key(k1(m.v[i][0]), k1(m.v[i][1]), k1(m.v[i][2]))].push_back(i);
      for (size_t i = 0; i < w.v.size(); i++) {
        double bd = 1e300;
        int bi = -1;
        for (int r = 1; r <= 4 && bi < 0; r++)
          for (int64_t z = k1(w.v[i][2]) - r; z <= k1(w.v[i][2]) + r; z++)
            for (int64_t y = k1(w.v[i][1]) - r; y <= k1(w.v[i][1]) + r; y++)
              for (int64_t x = k1(w.v[i][0]) - r; x <= k1(w.v[i][0]) + r; x++) {
                auto it = g.find(key(x, y, z));
                if (it == g.end()) continue;
                for (int j : it->second) {
                  double d = dot(m.v[j] - w.v[i], m.v[j] - w.v[i]);
                  if (d < bd) bd = d, bi = j;
                }
              }
        if (bi >= 0) w.label[i] = m.label[bi];
      }
    }
    to_c(w, out);
    return 0;
  });
}

int pam_s3d_simplify(const pam_s3d_mesh* in, int target_faces, pam_s3d_mesh* out) {
  return guard([&] {
    to_c(simplify(from_c(in), std::max(4, target_faces)), out);
    return 0;
  });
}

int pam_s3d_convex_decomp(const pam_s3d_mesh* in, int res, int max_hulls, int max_verts, float concavity, pam_s3d_mesh** out,
                          int* n_out) {
  return guard([&] {
    auto hs = convex_decomp(from_c(in), res > 0 ? res : 48, max_hulls > 0 ? max_hulls : 16, max_verts > 3 ? max_verts : 64,
                            concavity > 0 ? concavity : 0.01);
    *n_out = (int)hs.size();
    *out = (pam_s3d_mesh*)calloc(std::max<size_t>(1, hs.size()), sizeof(pam_s3d_mesh));
    for (size_t i = 0; i < hs.size(); i++) to_c(hs[i], &(*out)[i]);
    return 0;
  });
}

int pam_s3d_align(const pam_s3d_mesh* mc, const float* pts, int n, const float* K, int w, int h, int fix_scale, float* T,
                  float* scale, pam_s3d_fit* fit) {
  return guard([&] {
    Mesh m = from_c(mc);
    std::vector<V3> P(n);
    for (int i = 0; i < n; i++) P[i] = {pts[3 * i], pts[3 * i + 1], pts[3 * i + 2]};
    Sim3 pose = sim_from(T, *scale);
    FitResult r = align(m, P, cam_from(K, w, h), fix_scale != 0, pose);
    sim_to(pose, T, scale);
    if (fit) *fit = {(float)r.rms, (float)r.median, (float)r.inlier, r.iters};
    return r.iters > 0 ? 0 : -3;
  });
}

int pam_s3d_bake_scale(pam_s3d_mesh* m, float s) {
  for (int i = 0; i < m->nv * 3; i++) m->verts[i] *= s;
  return 0;
}

int pam_s3d_refine_views(const pam_s3d_mesh* in, int nviews, const pam_s3d_view* views, int res, float trunc, pam_s3d_mesh* out,
                         pam_s3d_view_report* rep) {
  return guard([&] {
    Mesh m = from_c(in);
    std::vector<View> vs;
    for (int i = 0; i < nviews; i++)
      vs.push_back({views[i].depth, views[i].mask, cam_from(views[i].K, views[i].w, views[i].h), sim_from(views[i].T_cam_obj, 1.f)});
    int nm = 0;
    Mesh r = refine_views(m, vs, res > 0 ? res : 64, trunc, &nm);
    to_c(r, out);
    if (rep) rep->n_measured = nm, rep->nv = (int)r.v.size();
    return 0;
  });
}

int pam_s3d_refine_contact(pam_s3d_mesh* mc, int n, const pam_s3d_contact* c, pam_s3d_contact_report* rep) {
  return guard([&] {
    Mesh m = from_c(mc);
    for (int i = 0; i < n; i++) {
      Contact ct{{c[i].p1[0], c[i].p1[1], c[i].p1[2]}, {c[i].p2[0], c[i].p2[1], c[i].p2[2]}, c[i].width};
      double b, a, s;
      refine_contact(m, ct, &b, &a, &s);
      if (rep) {
        if (i == 0) rep->before = (float)b, rep->after = (float)a;
        rep->s = (float)s;
      }
    }
    write_back(m, mc);
    return 0;
  });
}

double pam_s3d_volume(const pam_s3d_mesh* m) {
  try {
    return volume(from_c(m));
  } catch (...) {
    return 0;
  }
}
int pam_s3d_is_watertight(const pam_s3d_mesh* m) {
  try {
    return is_watertight(from_c(m)) ? 1 : 0;
  } catch (...) {
    return 0;
  }
}
int pam_s3d_extents(const pam_s3d_mesh* m, float ext[3]) {
  return guard([&] {
    auto e = pca_extents(from_c(m));
    for (int k = 0; k < 3; k++) ext[k] = (float)e[k];
    return 0;
  });
}
int pam_s3d_write_obj(const pam_s3d_mesh* m, const char* path) {
  FILE* f = fopen(path, "w");
  if (!f) {
    g_err = std::string("열 수 없음: ") + path;
    return -1;
  }
  for (int i = 0; i < m->nv; i++) {
    float r = 0.7f, g = 0.7f, b = 0.7f;
    if (m->vlabel && m->vlabel[i] == PAM_S3D_MEASURED) r = 0.2f, g = 0.8f, b = 0.2f;
    if (m->vlabel && m->vlabel[i] == PAM_S3D_CONTACT) r = 0.9f, g = 0.2f, b = 0.2f;
    fprintf(f, "v %g %g %g %g %g %g\n", m->verts[3 * i], m->verts[3 * i + 1], m->verts[3 * i + 2], r, g, b);
  }
  for (int i = 0; i < m->nf; i++) fprintf(f, "f %d %d %d\n", m->faces[3 * i] + 1, m->faces[3 * i + 1] + 1, m->faces[3 * i + 2] + 1);
  fclose(f);
  return 0;
}

}  // extern "C"
