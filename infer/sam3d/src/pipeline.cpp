// SAM 3D Objects 추론 흐름(공식 InferencePipelinePointMap 과 같은 전처리 · 표본 · 자세 풀기)
#include "pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <random>

#include "flexicubes.hpp"

namespace s3dnn {

namespace {

constexpr int S = 518;
const float MEAN[3] = {0.485f, 0.456f, 0.406f}, STD[3] = {0.229f, 0.224f, 0.225f};
const double R6_MEAN[6] = {-0.06366084883674913, 0.008438224692279752, 0.00017084786438302483, 0.0007126610473540038, -0.0030916726538816417,
                           0.5166093753457688};
const double R6_STD[6] = {0.6656971967514863, 0.6787012271867754, 0.30345010594844524, 0.4394504420678794, 0.39817973931717104, 0.6176286868761914};
const float SLAT_MEAN[8] = {0.12211431f, 0.37204156f, -1.26521907f, -2.05276058f, -3.10432536f, -0.11294304f, -0.85146744f, 0.45506954f};
const float SLAT_STD[8] = {2.37326008f, 2.13174402f, 2.2413953f, 2.30589401f, 2.1191894f, 1.8969511f, 2.41684989f, 2.08374642f};

// torch.nanmedian: NaN 빼고 낮은 쪽 중앙값
float nanmedian(std::vector<float> v) {
  v.erase(std::remove_if(v.begin(), v.end(), [](float x) { return std::isnan(x); }), v.end());
  if (v.empty()) return NAN;
  const size_t k = (v.size() - 1) / 2;
  std::nth_element(v.begin(), v.begin() + k, v.end());
  return v[k];
}

// 채널 우선 평면 c×h×w
struct Img {
  int c = 0, h = 0, w = 0;
  std::vector<float> d;
  float& at(int k, int y, int x) { return d[(size_t(k) * h + y) * w + x]; }
  float at(int k, int y, int x) const { return d[(size_t(k) * h + y) * w + x]; }
};
Img make(int c, int h, int w, float v) {
  Img i;
  i.c = c, i.h = h, i.w = w;
  i.d.assign(size_t(c) * h * w, v);
  return i;
}
// torchvision crop: 범위 밖은 0
Img crop(const Img& a, int top, int left, int hh, int ww) {
  Img o = make(a.c, hh, ww, 0.f);
  for (int k = 0; k < a.c; k++)
    for (int y = 0; y < hh; y++)
      for (int x = 0; x < ww; x++) {
        const int sy = top + y, sx = left + x;
        if (sy >= 0 && sx >= 0 && sy < a.h && sx < a.w) o.at(k, y, x) = a.at(k, sy, sx);
      }
  return o;
}
// 가운데 맞춰 정사각형 채움(위 · 왼쪽 = 차이/2)
Img pad_square(const Img& a, float v) {
  const int m = std::max(a.h, a.w);
  const int pt = (m - a.h) / 2, pl = (m - a.w) / 2;
  Img o = make(a.c, m, m, v);
  for (int k = 0; k < a.c; k++)
    for (int y = 0; y < a.h; y++)
      for (int x = 0; x < a.w; x++) o.at(k, y + pt, x + pl) = a.at(k, y, x);
  return o;
}
// F.interpolate(bilinear, antialias=True, align_corners=False) 가중치(한 축)
void aa_weights(int in, int out, std::vector<int>& x0, std::vector<std::vector<float>>& wt) {
  const double scale = double(in) / out;
  const double support = scale >= 1.0 ? scale : 1.0, inv = scale >= 1.0 ? 1.0 / scale : 1.0;
  x0.resize(out), wt.resize(out);
  for (int i = 0; i < out; i++) {
    const double center = scale * (i + 0.5);
    const int xmin = std::max(int(center - support + 0.5), 0), xmax = std::min(int(center + support + 0.5), in);
    x0[i] = xmin;
    wt[i].assign(xmax - xmin, 0.f);
    double tot = 0;
    for (int j = 0; j < xmax - xmin; j++) {
      const double x = (j + xmin - center + 0.5) * inv;
      const double f = std::max(0.0, 1.0 - std::fabs(x));
      wt[i][j] = float(f);
      tot += f;
    }
    for (auto& v : wt[i]) v = float(v / tot);
  }
}
Img resize_aa(const Img& a, int oh, int ow) {
  std::vector<int> xs, ys;
  std::vector<std::vector<float>> wx, wy;
  aa_weights(a.w, ow, xs, wx);
  aa_weights(a.h, oh, ys, wy);
  Img t = make(a.c, a.h, ow, 0.f), o = make(a.c, oh, ow, 0.f);
  for (int k = 0; k < a.c; k++)
    for (int y = 0; y < a.h; y++)
      for (int x = 0; x < ow; x++) {
        float s = 0;
        for (size_t j = 0; j < wx[x].size(); j++) s += wx[x][j] * a.at(k, y, xs[x] + int(j));
        t.at(k, y, x) = s;
      }
  for (int k = 0; k < a.c; k++)
    for (int y = 0; y < oh; y++)
      for (int x = 0; x < ow; x++) {
        float s = 0;
        for (size_t j = 0; j < wy[y].size(); j++) s += wy[y][j] * t.at(k, ys[y] + int(j), x);
        o.at(k, y, x) = s;
      }
  return o;
}
// F.interpolate(nearest): src = floor(dst · in/out)
Img resize_nearest(const Img& a, int oh, int ow) {
  Img o = make(a.c, oh, ow, 0.f);
  for (int k = 0; k < a.c; k++)
    for (int y = 0; y < oh; y++)
      for (int x = 0; x < ow; x++) {
        const int sy = std::min(int(std::floor(y * (float(a.h) / oh))), a.h - 1), sx = std::min(int(std::floor(x * (float(a.w) / ow))), a.w - 1);
        o.at(k, y, x) = a.at(k, sy, sx);
      }
  return o;
}

}  // namespace

Prep preprocess(const uint8_t* rgb, const uint8_t* mask, const float* pts, int w, int h) {
  Prep p;
  Img im = make(3, h, w, 0.f), mk = make(1, h, w, 0.f), pm = make(3, h, w, 0.f);
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++) {
      const size_t i = size_t(y) * w + x;
      for (int k = 0; k < 3; k++) im.at(k, y, x) = rgb[i * 3 + k] / 255.f, pm.at(k, y, x) = pts[i * 3 + k];
      mk.at(0, y, x) = mask[i] ? 1.f : 0.f;
    }
  // 점 지도 정규화(ObjectCentricSSI, 장면 크기): shift = 마스크 점 중앙값, scale = 모든 점 max|p − shift| 의 중앙값
  {
    std::vector<float> c[3];
    for (int y = 0; y < h; y++)
      for (int x = 0; x < w; x++)
        if (mk.at(0, y, x) > 0.5f)
          for (int k = 0; k < 3; k++) c[k].push_back(pm.at(k, y, x));
    for (int k = 0; k < 3; k++) p.shift[k] = nanmedian(c[k]);
    std::vector<float> md;
    md.reserve(size_t(w) * h);
    for (int y = 0; y < h; y++)
      for (int x = 0; x < w; x++) {
        float m = 0;
        bool nan = false;
        for (int k = 0; k < 3; k++) {
          const float v = pm.at(k, y, x) - p.shift[k];
          if (std::isnan(v)) nan = true;
          m = std::max(m, std::fabs(v));
        }
        md.push_back(nan ? NAN : m);
      }
    const float sc = nanmedian(md);
    for (int k = 0; k < 3; k++) p.scale[k] = sc;
    for (auto& v : pm.d) (void)v;
    for (int k = 0; k < 3; k++)
      for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) pm.at(k, y, x) = (pm.at(k, y, x) - p.shift[k]) / p.scale[k];
  }
  // 마스크 둘레 상자(1.2 배)로 자르고 정사각형(사진 · 마스크 0, 점 지도 NaN)
  int x0 = w, y0 = h, x1 = -1, y1 = -1;
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++)
      if (mk.at(0, y, x) > 0) x0 = std::min(x0, x), x1 = std::max(x1, x), y0 = std::min(y0, y), y1 = std::max(y1, y);
  PAM_CHECK(x1 >= 0, "마스크가 비었음");
  const double cx = (x0 + x1) / 2.0, cy = (y0 + y1) / 2.0;
  int size = std::max({x1 - x0, y1 - y0, 2});
  size = int(size * 1.2);
  const int bx0 = int(cx - size / 2), by0 = int(cy - size / 2), bx1 = int(cx + size / 2), by1 = int(cy + size / 2);
  Img ci = pad_square(crop(im, by0, bx0, by1 - by0, bx1 - bx0), 0.f);
  Img cm = pad_square(crop(mk, by0, bx0, by1 - by0, bx1 - bx0), 0.f);
  Img cp = pad_square(crop(pm, by0, bx0, by1 - by0, bx1 - bx0), NAN);
  // 518 로: 사진 bilinear(antialias), 마스크 · 점 지도 nearest(점 지도는 0 채움 정사각형 뒤)
  Img a[4] = {resize_aa(pad_square(ci, 0.f), S, S), resize_aa(pad_square(im, 0.f), S, S), resize_nearest(pad_square(cm, 0.f), S, S),
              resize_nearest(pad_square(mk, 0.f), S, S)};
  Img pmc = resize_nearest(pad_square(cp, 0.f), S, S), pmf = resize_nearest(pad_square(pm, 0.f), S, S);
  p.img4.resize(size_t(4) * 3 * S * S);
  for (int k = 0; k < 4; k++)
    for (int c = 0; c < 3; c++)
      for (int i = 0; i < S * S; i++) {
        const float v = a[k].d[size_t(a[k].c == 1 ? 0 : c) * S * S + i];
        p.img4[(size_t(k) * 3 + c) * S * S + i] = pam::f32_to_f16((v - MEAN[c]) / STD[c]);
      }
  p.pm2 = pmc.d;
  p.pm2.insert(p.pm2.end(), pmf.d.begin(), pmf.d.end());
  return p;
}

// 자세: 6D → 회전(열 b1,b2,b3), 크기 = exp, PyTorch3D 행 벡터 규약 x_ssi = (s·x)·R + t → 미터 = ·scale + shift
void decode_pose(const float* pose, const float scale[3], const float shift[3], Result& r) {
  {
    double a[6];
    for (int k = 0; k < 6; k++) a[k] = pose[k] * R6_STD[k] + R6_MEAN[k];
    double b1[3] = {a[0], a[1], a[2]}, n1 = std::sqrt(b1[0] * b1[0] + b1[1] * b1[1] + b1[2] * b1[2]);
    for (auto& v : b1) v /= n1;
    double dd = b1[0] * a[3] + b1[1] * a[4] + b1[2] * a[5];
    double b2[3] = {a[3] - dd * b1[0], a[4] - dd * b1[1], a[5] - dd * b1[2]}, n2 = std::sqrt(b2[0] * b2[0] + b2[1] * b2[1] + b2[2] * b2[2]);
    for (auto& v : b2) v /= n2;
    double b3[3] = {b1[1] * b2[2] - b1[2] * b2[1], b1[2] * b2[0] - b1[0] * b2[2], b1[0] * b2[1] - b1[1] * b2[0]};
    double Rm[3][3];  // 열 = b1, b2, b3
    for (int i = 0; i < 3; i++) Rm[i][0] = b1[i], Rm[i][1] = b2[i], Rm[i][2] = b3[i];
    const double sc = (std::exp(pose[9]) + std::exp(pose[10]) + std::exp(pose[11])) / 3.0;
    // 행 벡터: p' = p·Rm  → 열 벡터: p' = Rmᵀ p. OpenCV = diag(-1,-1,1)·PyTorch3D
    const double Fl[3] = {-1, -1, 1};
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++) r.R[i * 3 + j] = float(Fl[i] * Rm[j][i]);
    for (int i = 0; i < 3; i++) r.t[i] = float(Fl[i] * (pose[6 + i] * scale[i] + shift[i]));
    r.s = float(sc * scale[0]);
  }
}

Pipeline::Pipeline(const std::string& weights, const PipeOpts& o) : o_(o), st_(pam::SafeTensors::open(weights)) {
  W w{&st_, &s_, ""};
  auto mb = [&](const char* what) {
    if (getenv("SAM3D_MEMLOG")) fprintf(stderr, "[sam3d] %-10s %6.0f MB\n", what, pam::memory_in_use() / 1048576.0);
  };
  cond_ = std::make_unique<Cond>(w.sub("dino."), w.sub("ss.cond."), w.sub("ss.pm."), w.sub("slat.cond."), o_.resident, s_);
  mb("cond");
  ssf_ = std::make_unique<SSFlow>(w.sub("ss.flow."), 2, Cond::SS_N, o_.resident, s_);
  mb("ssflow");
  ssd_ = std::make_unique<SSDec>(w.sub("ss.dec."), s_);
  mb("ssdec");
  // 실행 중 할당이 없도록 칸 최대 수(max_voxels)로 모든 버퍼를 지금 잡음
  slf_ = std::make_unique<SlatFlow>(w.sub("slat.flow."), o_.max_voxels, Cond::SLAT_N, o_.resident, s_);
  mb("slatflow");
  md_ = std::make_unique<MeshDec>(w.sub("mesh."), o_.max_voxels, s_);
  mb("meshdec");
  geom_.reserve(o_.max_voxels, s_);
  sx_ = Tensor::empty(Shape{o_.max_voxels, 8}, DType::F32, s_);
  sv_ = Tensor::empty(Shape{o_.max_voxels, 8}, DType::F32, s_);
  sv2_ = Tensor::empty(Shape{o_.max_voxels, 8}, DType::F32, s_);
  if (o_.cache_kv) {  // SS · SLAT 가 번갈아 쓰는 KV 캐시 하나
    kv_ = Tensor::empty(Shape{int64_t(std::max(ssf_->kv_bytes(), slf_->kv_bytes()) / 2)}, DType::F16, s_);
  }
  mb("kv");
  img_ = Tensor::empty(Shape{4, 3, S, S}, DType::F16, s_);
  pm_ = Tensor::empty(Shape{2, 3, S, S}, DType::F32, s_);
  ssc_ = Tensor::empty(Shape{Cond::SS_N, 1024}, DType::F16, s_);
  slc_ = Tensor::empty(Shape{Cond::SLAT_N, 1024}, DType::F16, s_);
  xs_ = Tensor::empty(Shape{4096, 8}, DType::F32, s_);
  xp_ = Tensor::empty(Shape{13}, DType::F32, s_);
  vs_ = Tensor::empty(Shape{4096, 8}, DType::F32, s_);
  vp_ = Tensor::empty(Shape{13}, DType::F32, s_);
  vs2_ = Tensor::empty(Shape{4096, 8}, DType::F32, s_);
  vp2_ = Tensor::empty(Shape{13}, DType::F32, s_);
  logit_ = Tensor::empty(Shape{64 * 64 * 64}, DType::F32, s_);
  s_.sync();
}

size_t Pipeline::device_bytes() const { return 0; }

Result Pipeline::run(const uint8_t* rgb, const uint8_t* mask, const float* depth, const float* K, int w, int h) {
  Result r;
  const cudaStream_t st = s_.get();
  auto tic = std::chrono::steady_clock::now();
  auto lap = [&](int k) {
    s_.sync();
    auto now = std::chrono::steady_clock::now();
    r.ms[k] = std::chrono::duration<float, std::milli>(now - tic).count();
    tic = now;
  };
  // 깊이 → PyTorch3D 카메라 점(x 왼쪽, y 위)
  std::vector<float> pts(size_t(w) * h * 3);
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++) {
      const size_t i = size_t(y) * w + x;
      const float d = depth[i];
      if (!(d > 0) || !std::isfinite(d)) {
        pts[3 * i] = pts[3 * i + 1] = pts[3 * i + 2] = NAN;
        continue;
      }
      pts[3 * i] = -(x - K[2]) / K[0] * d, pts[3 * i + 1] = -(y - K[5]) / K[4] * d, pts[3 * i + 2] = d;
    }
  Prep p = preprocess(rgb, mask, pts.data(), w, h);
  img_.upload(p.img4.data(), s_);
  pm_.upload(p.pm2.data(), s_);
  cond_->forward(H(img_), F(pm_), H(ssc_), H(slc_), st);
  lap(0);
  // 희소 구조: shortcut, t = rescale(linspace), d = 1/단계
  std::mt19937_64 rng(o_.seed);
  std::normal_distribution<float> N01(0.f, 1.f);
  {
    std::vector<float> xs(4096 * 8), xp(13);
    for (auto& v : xp) v = N01(rng);
    for (auto& v : xs) v = N01(rng);
    xs_.upload(xs.data(), s_), xp_.upload(xp.data(), s_);
  }
  ssf_->set_kv_cache(o_.cache_kv ? H(kv_) : nullptr);
  const int steps = o_.ss_steps;
  for (int i = 0; i < steps; i++) {
    auto tr = [&](int k) {
      const double t = double(k) / steps;
      return t / (1 + 2 * (1 - t));  // rescale_t = 3
    };
    const double t0 = tr(i), t1 = tr(i + 1);
    const float d = o_.ss_cfg > 0 ? 0.f : 1.f / steps;
    ssf_->forward(F(xs_), F(xp_), 1, nullptr, float(t0 * 1000), d * 1000, H(ssc_), F(vs_), F(vp_), st);
    if (o_.ss_cfg > 0 && t0 * 1000 <= 500) {
      const bool unc = true;
      ssf_->forward(F(xs_), F(xp_), 1, &unc, float(t0 * 1000), d * 1000, H(ssc_), F(vs2_), F(vp2_), st);
      cfg_mix(F(vs_), F(vs2_), o_.ss_cfg, 4096 * 8, st);
      cfg_mix(F(vp_), F(vp2_), o_.ss_cfg, 13, st);
    }
    axpby_f32(F(vs_), float(t1 - t0), F(xs_), 1.f, 4096 * 8, st);
    axpby_f32(F(vp_), float(t1 - t0), F(xp_), 1.f, 13, st);
  }
  ssf_->set_kv_cache(nullptr);
  lap(1);
  ssd_->forward(F(xs_), F(logit_), st);
  std::vector<float> lg(64 * 64 * 64), pose(13);
  logit_.download(lg.data(), s_);
  xp_.download(pose.data(), s_);
  s_.sync();
  // 좌표(x 가 가장 느림) · 겉 칸만(3×3×3 이웃이 모두 차면 뺌)
  std::vector<int> co;
  auto occ = [&](int x, int y, int z) { return x >= 0 && y >= 0 && z >= 0 && x < 64 && y < 64 && z < 64 && lg[(x * 64 + y) * 64 + z] > 0; };
  for (int x = 0; x < 64; x++)
    for (int y = 0; y < 64; y++)
      for (int z = 0; z < 64; z++) {
        if (!occ(x, y, z)) continue;
        int c = 0;
        for (int dx = -1; dx <= 1; dx++)
          for (int dy = -1; dy <= 1; dy++)
            for (int dz = -1; dz <= 1; dz++) c += occ(x + dx, y + dy, z + dz);
        if (c < 27) co.push_back(x), co.push_back(y), co.push_back(z);
      }
  const int N = int(co.size() / 3);
  r.n_voxels = N;
  PAM_CHECK(N > 0 && N <= o_.max_voxels, "희소 구조 칸 %d(0 또는 %d 넘음)", N, o_.max_voxels);
  lap(2);
  decode_pose(pose.data(), p.scale, p.shift, r);
  // SLAT
  SlatGeom& g = geom_;
  g.build(co, s_);
  {
    std::vector<float> x(size_t(N) * 8);
    for (auto& v : x) v = N01(rng);
    sx_.upload(x.data(), s_);
  }
  slf_->set_kv_cache(o_.cache_kv ? H(kv_) : nullptr);
  for (int i = 0; i < o_.slat_steps; i++) {
    const float t0 = float(i) / o_.slat_steps, t1 = float(i + 1) / o_.slat_steps;
    slf_->forward(g, F(sx_), t0 * 1000, false, H(slc_), F(sv_), st);
    if (o_.slat_cfg > 0 && t0 * 1000 <= 500) {
      slf_->forward(g, F(sx_), t0 * 1000, true, H(slc_), F(sv2_), st);
      cfg_mix(F(sv_), F(sv2_), o_.slat_cfg, int64_t(N) * 8, st);
    }
    axpby_f32(F(sv_), t1 - t0, F(sx_), 1.f, int64_t(N) * 8, st);
  }
  slf_->set_kv_cache(nullptr);
  {
    std::vector<float> x(size_t(N) * 8);
    PAM_CUDA(cudaMemcpyAsync(x.data(), sx_.data(), x.size() * 4, cudaMemcpyDeviceToHost, st));
    s_.sync();
    for (size_t i = 0; i < x.size(); i++) x[i] = x[i] * SLAT_STD[i % 8] + SLAT_MEAN[i % 8];
    PAM_CUDA(cudaMemcpyAsync(sx_.data(), x.data(), x.size() * 4, cudaMemcpyHostToDevice, st));
  }
  lap(3);
  md_->forward(co, F(sx_), st);
  const int n2 = md_->n256();
  std::vector<float> feats(size_t(n2) * 101);
  PAM_CUDA(cudaMemcpyAsync(feats.data(), md_->out(), feats.size() * 4, cudaMemcpyDeviceToHost, st));
  lap(4);
  s3d::flexicubes_mesh(md_->coords256(), feats.data(), 256, r.v, r.f);
  lap(5);
  return r;
}

}  // namespace s3dnn
