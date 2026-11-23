// 공식 구현 참고 실행(PAMT0001)과 층별 수치 비교: 조건 토큰 · SS 흐름 · SS 복호 · SLAT 흐름 · 메쉬 복호
//   sam3d_parity <sam3d.safetensors> <ref.pamt> [stages: c,s,d,l,m] [mem_mb]
#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>
#include <map>
#include <chrono>

#include "../src/nn/cond.cuh"
#include "../src/nn/slatflow.cuh"
#include "../src/nn/ssdec.cuh"
#include "../src/nn/ssflow.cuh"
#include "pam/parity.hpp"
#include "../src/pipeline.hpp"
#include "../src/flexicubes.hpp"
#include "../src/nn/meshdec.cuh"
#include "../src/geom.hpp"
#include "../src/grid.hpp"
#include <random>

using namespace s3dnn;

static std::map<std::string, pam::HostTensor> R;
static std::vector<float> rf(const std::string& n) {
  auto it = R.find(n);
  PAM_CHECK(it != R.end(), "참고에 없음: %s", n.c_str());
  return it->second.f32();
}
static std::vector<float> dev_f32(const void* p, int64_t n, bool half, Stream& s) {
  std::vector<float> o(n);
  if (half) {
    std::vector<uint16_t> h(n);
    PAM_CUDA(cudaMemcpyAsync(h.data(), p, n * 2, cudaMemcpyDeviceToHost, s.get()));
    s.sync();
    for (int64_t i = 0; i < n; i++) o[i] = pam::f16_to_f32(h[i]);
  } else {
    PAM_CUDA(cudaMemcpyAsync(o.data(), p, n * 4, cudaMemcpyDeviceToHost, s.get()));
    s.sync();
  }
  return o;
}
// 면 위 고른 표본 n 개
using namespace s3d;
static std::vector<s3d::V3> sample(const std::vector<float>& V, const std::vector<int>& Fc, int n) {
  std::vector<double> cum;
  double acc = 0;
  for (size_t f = 0; f < Fc.size(); f += 3) {
    s3d::V3 a{V[3 * Fc[f]], V[3 * Fc[f] + 1], V[3 * Fc[f] + 2]}, b{V[3 * Fc[f + 1]], V[3 * Fc[f + 1] + 1], V[3 * Fc[f + 1] + 2]},
        c{V[3 * Fc[f + 2]], V[3 * Fc[f + 2] + 1], V[3 * Fc[f + 2] + 2]};
    acc += s3d::norm(s3d::cross(b - a, c - a));
    cum.push_back(acc);
  }
  std::mt19937 rng(1);
  std::uniform_real_distribution<double> U(0, 1);
  std::vector<s3d::V3> out;
  for (int i = 0; i < n && !cum.empty(); i++) {
    size_t k = std::lower_bound(cum.begin(), cum.end(), U(rng) * acc) - cum.begin();
    k = std::min(k, cum.size() - 1);
    const int* f = &Fc[3 * k];
    s3d::V3 a{V[3 * f[0]], V[3 * f[0] + 1], V[3 * f[0] + 2]}, b{V[3 * f[1]], V[3 * f[1] + 1], V[3 * f[1] + 2]}, c{V[3 * f[2]], V[3 * f[2] + 1], V[3 * f[2] + 2]};
    double u = U(rng), v = U(rng);
    if (u + v > 1) u = 1 - u, v = 1 - v;
    out.push_back(a + (b - a) * u + (c - a) * v);
  }
  return out;
}
// 대칭 Chamfer(평균 거리, 같은 단위)
static double chamfer(const std::vector<s3d::V3>& A, const std::vector<s3d::V3>& B, double cell) {
  s3d::PointIndex ia(A, cell), ib(B, cell);
  double sa = 0, sb = 0;
  for (auto& p : A) { double d; ib.nearest(p, 20, &d); sa += std::sqrt(d); }
  for (auto& p : B) { double d; ia.nearest(p, 20, &d); sb += std::sqrt(d); }
  return 0.5 * (sa / A.size() + sb / B.size());
}
static void report(const char* name, const std::vector<float>& got, const std::vector<float>& r) {
  auto d = pam::compare(got, r);
  printf("  %-28s max %.4g mean %.4g cos %.6f\n", name, d.max_abs, d.mean_abs, d.cos);
}

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr, "쓰기: %s <sam3d.safetensors> <ref.pamt> [c,s,d,l] [mem_mb]\n", argv[0]);
    return 2;
  }
  setvbuf(stdout, nullptr, _IONBF, 0);
  std::string stages = argc > 3 ? argv[3] : "csd";
  const size_t mem_mb = argc > 4 ? atoi(argv[4]) : 3000;
  pam::set_memory_limit(mem_mb << 20);
  try {
    auto st = pam::SafeTensors::open(argv[1]);
    R = pam::read_pamt(argv[2]);
    Stream s;
    W w{&st, &s, ""};
    const float MEAN[3] = {0.485f, 0.456f, 0.406f}, STD[3] = {0.229f, 0.224f, 0.225f};
    if (stages.find('q') != std::string::npos) {  // 단계 수 · CFG 별 품질: 공식(이 참고) 메쉬와 Chamfer(물체 틀 · 카메라 틀 mm)
      auto rgb = rf("in.rgb"), mk = rf("in.mask"), dep = rf("in.depth"), K = rf("in.K");
      std::vector<uint8_t> rb(rgb.begin(), rgb.end()), mb(mk.begin(), mk.end());
      auto rv = rf("mesh.v"), rfc = rf("mesh.f");
      std::vector<int> RF(rfc.begin(), rfc.end());
      auto q = rf("pose.rotation"), pt = rf("pose.translation"), ps = rf("pose.scale");
      // 공식 카메라 틀(OpenCV) 꼭짓점
      const double qw = q[0], x = q[1], y = q[2], z = q[3];
      const double Rq[3][3] = {{1 - 2 * (y * y + z * z), 2 * (x * y - z * qw), 2 * (x * z + y * qw)},
                               {2 * (x * y + z * qw), 1 - 2 * (x * x + z * z), 2 * (y * z - x * qw)},
                               {2 * (x * z - y * qw), 2 * (y * z + x * qw), 1 - 2 * (x * x + y * y)}};
      std::vector<float> rvc(rv.size());
      for (size_t i = 0; i < rv.size() / 3; i++) {
        double p3[3];
        for (int c = 0; c < 3; c++) p3[c] = ps[0] * (rv[3 * i] * Rq[0][c] + rv[3 * i + 1] * Rq[1][c] + rv[3 * i + 2] * Rq[2][c]) + pt[c];
        rvc[3 * i] = float(-p3[0]), rvc[3 * i + 1] = float(-p3[1]), rvc[3 * i + 2] = float(p3[2]);
      }
      auto Bc = sample(rvc, RF, 100000);
      {
        s3d::Mesh om;
        for (size_t i = 0; i < rvc.size() / 3; i++) om.v.push_back({rvc[3 * i], rvc[3 * i + 1], rvc[3 * i + 2]});
        for (size_t i = 0; i < RF.size() / 3; i++) om.f.push_back({RF[3 * i], RF[3 * i + 1], RF[3 * i + 2]});
        auto ex = s3d::pca_extents(om);
        printf("[품질] 공식(SS 25 CFG 7 · SLAT 25 CFG 1): 크기 %.1f × %.1f × %.1f mm\n", ex[0] * 1e3, ex[1] * 1e3, ex[2] * 1e3);
      }
      // {SS 단계, SLAT 단계, CFG 공식 방식(SS 7 · SLAT 1, shortcut 끔)}
      const int cfgs[][3] = {{2, 4, 0}, {2, 8, 0}, {4, 12, 0}, {8, 25, 0}, {25, 25, 1}};
      for (auto& cf : cfgs) {
        s3dnn::PipeOpts po;
        po.ss_steps = cf[0], po.slat_steps = cf[1];
        if (cf[2]) po.ss_cfg = 7.f, po.slat_cfg = 1.f;
        s3dnn::Pipeline pl(argv[1], po);
        auto r = pl.run(rb.data(), mb.data(), dep.data(), K.data(), 640, 480);
        r = pl.run(rb.data(), mb.data(), dep.data(), K.data(), 640, 480);
        std::vector<float> vc(r.v.size());
        for (size_t i = 0; i < r.v.size() / 3; i++)
          for (int a = 0; a < 3; a++)
            vc[3 * i + a] = r.R[a * 3] * r.s * r.v[3 * i] + r.R[a * 3 + 1] * r.s * r.v[3 * i + 1] + r.R[a * 3 + 2] * r.s * r.v[3 * i + 2] + r.t[a];
        auto Ac = sample(vc, r.f, 100000);
        float tot = 0;
        for (float m : r.ms) tot += m;
        // 카메라 틀 주축 크기(mm)
        s3d::Mesh mm;
        for (size_t i = 0; i < vc.size() / 3; i++) mm.v.push_back({vc[3 * i], vc[3 * i + 1], vc[3 * i + 2]});
        for (size_t i = 0; i < r.f.size() / 3; i++) mm.f.push_back({r.f[3 * i], r.f[3 * i + 1], r.f[3 * i + 2]});
        auto ex = s3d::pca_extents(mm);
        printf("[품질] SS %d · SLAT %d%s: 공식 25 단계 메쉬와 Chamfer %.2f mm, 크기 %.1f × %.1f × %.1f mm, 시간 %.0f ms\n", cf[0], cf[1],
               cf[2] ? " (CFG 공식 방식)" : "", chamfer(Ac, Bc, 0.002) * 1e3, ex[0] * 1e3, ex[1] * 1e3, ex[2] * 1e3, tot);
      }
    }
    if (stages.find('f') != std::string::npos) {  // FlexiCubes 만(CPU): 참고 특징 → 메쉬
      auto dc = rf("dec.coords"), df = rf("dec.feats"), rv = rf("mesh.v"), rfc = rf("mesh.f");
      std::vector<int> co;
      for (size_t k = 0; k < dc.size(); k += 4) co.push_back(int(dc[k + 1])), co.push_back(int(dc[k + 2])), co.push_back(int(dc[k + 3]));
      std::vector<float> V;
      std::vector<int> Fm;
      auto t0 = std::chrono::steady_clock::now();
      s3d::flexicubes_mesh(co, df.data(), 256, V, Fm);
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      std::vector<int> RF(rfc.begin(), rfc.end());
      auto A = sample(V, Fm, 100000), B = sample(rv, RF, 100000);
      printf("[FlexiCubes] %zu/%zu (공식 %zu/%zu), %.1f ms, Chamfer %.6f\n", V.size() / 3, Fm.size() / 3, rv.size() / 3, RF.size() / 3, ms, chamfer(A, B, 0.01));
    }
    if (stages.find('p') != std::string::npos) {
      printf("[전처리 · 자세]\n");
      auto rgb = rf("in.rgb"), mk = rf("in.mask"), dep = rf("in.depth"), K = rf("in.K");
      const int h = 480, wd = 640;
      std::vector<uint8_t> rb(rgb.begin(), rgb.end()), mb(mk.begin(), mk.end());
      std::vector<float> pts(size_t(wd) * h * 3);
      for (int y = 0; y < h; y++)
        for (int x = 0; x < wd; x++) {
          const size_t i = size_t(y) * wd + x;
          const float d = dep[i];
          if (!(d > 0)) { pts[3 * i] = pts[3 * i + 1] = pts[3 * i + 2] = NAN; continue; }
          pts[3 * i] = -(x - K[2]) / K[0] * d, pts[3 * i + 1] = -(y - K[5]) / K[4] * d, pts[3 * i + 2] = d;
        }
      auto pr = preprocess(rb.data(), mb.data(), pts.data(), wd, h);
      printf("  scale %.5f shift %.5f %.5f %.5f | ref", pr.scale[0], pr.shift[0], pr.shift[1], pr.shift[2]);
      auto rsc = rf("ss_in.pointmap_scale"), rsh = rf("ss_in.pointmap_shift");
      printf(" %.5f shift %.5f %.5f %.5f\n", rsc[0], rsh[0], rsh[1], rsh[2]);
      const char* nm[4] = {"ss_in.image", "ss_in.rgb_image", "ss_in.mask", "ss_in.rgb_image_mask"};
      const int P = 518 * 518;
      for (int k = 0; k < 4; k++) {
        auto v = rf(nm[k]);
        const int ch = int(v.size() / P);
        std::vector<float> g, rr;
        for (int c = 0; c < 3; c++)
          for (int i = 0; i < P; i++) g.push_back(pam::f16_to_f32(pr.img4[(size_t(k) * 3 + c) * P + i])), rr.push_back((v[size_t(ch == 1 ? 0 : c) * P + i] - MEAN[c]) / STD[c]);
        report(nm[k], g, rr);
      }
      for (int k = 0; k < 2; k++) {
        auto v = rf(k ? "ss_in.rgb_pointmap" : "ss_in.pointmap");
        std::vector<float> g(pr.pm2.begin() + size_t(k) * 3 * P, pr.pm2.begin() + size_t(k + 1) * 3 * P), rr(v);
        int nanm = 0;
        for (size_t i = 0; i < g.size(); i++) {
          if (std::isnan(g[i]) != std::isnan(rr[i])) nanm++;
          if (std::isnan(g[i]) || std::isnan(rr[i])) g[i] = rr[i] = 0;
        }
        report(k ? "ss_in.rgb_pointmap" : "ss_in.pointmap", g, rr);
        printf("    NaN 위치 다름 %d\n", nanm);
      }
      // 자세: 참고 SS 출력 + 참고 정규화 → 참고 메쉬를 카메라로
      std::vector<float> pose(13);
      const char* pn[4] = {"6drotation_normalized", "translation", "scale", "translation_scale"};
      const int off[4] = {0, 6, 9, 12};
      for (int j = 0; j < 4; j++) {
        auto v = rf(std::string("ss.out.") + pn[j]);
        for (size_t q = 0; q < v.size(); q++) pose[off[j] + q] = v[q];
      }
      s3dnn::Result res;
      float sc3[3] = {rsc[0], rsc[1], rsc[2]}, sh3[3] = {rsh[0], rsh[1], rsh[2]};
      decode_pose(pose.data(), sc3, sh3, res);
      auto q = rf("pose.rotation"), pt = rf("pose.translation"), ps = rf("pose.scale");
      const double qw = q[0], x = q[1], y = q[2], z = q[3];  // PyTorch3D (w,x,y,z)
      const double Rq[3][3] = {{1 - 2 * (y * y + z * z), 2 * (x * y - z * qw), 2 * (x * z + y * qw)},
                               {2 * (x * y + z * qw), 1 - 2 * (x * x + z * z), 2 * (y * z - x * qw)},
                               {2 * (x * z - y * qw), 2 * (y * z + x * qw), 1 - 2 * (x * x + y * y)}};
      const double Fl[3] = {-1, -1, 1};
      double err = 0;
      for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) err = std::max(err, std::fabs(res.R[i * 3 + j] - Fl[i] * Rq[j][i]));
      printf("  회전 최대 차 %.2e, 이동 %.5f %.5f %.5f (참고 %.5f %.5f %.5f), 크기 %.5f (참고 %.5f)\n", err, res.t[0], res.t[1], res.t[2], -pt[0], -pt[1], pt[2], res.s, ps[0]);

    }
    if (stages.find('c') != std::string::npos) {
      printf("[조건]\n");
      // 사진 4 장: image(잘림), rgb_image(전체), mask, rgb_image_mask
      const char* nm[4] = {"ss_in.image", "ss_in.rgb_image", "ss_in.mask", "ss_in.rgb_image_mask"};
      const int S = 518, P = S * S;
      std::vector<uint16_t> img(size_t(4) * 3 * P);
      for (int k = 0; k < 4; k++) {
        auto v = rf(nm[k]);
        const int ch = int(v.size() / P);
        for (int c = 0; c < 3; c++)
          for (int i = 0; i < P; i++) img[(size_t(k) * 3 + c) * P + i] = pam::f32_to_f16((v[size_t(ch == 1 ? 0 : c) * P + i] - MEAN[c]) / STD[c]);
      }
      auto pm0 = rf("ss_in.pointmap"), pm1 = rf("ss_in.rgb_pointmap");
      std::vector<float> pm(pm0);
      pm.insert(pm.end(), pm1.begin(), pm1.end());
      Tensor ti = Tensor::empty(Shape{4, 3, S, S}, DType::F16, s), tp = Tensor::empty(Shape{2, 3, S, S}, DType::F32, s);
      ti.upload(img.data(), s), tp.upload(pm.data(), s);
      Tensor ss = Tensor::empty(Shape{Cond::SS_N, 1024}, DType::F16, s), sl = Tensor::empty(Shape{Cond::SLAT_N, 1024}, DType::F16, s);
      {
        Cond c(w.sub("dino."), w.sub("ss.cond."), w.sub("ss.pm."), w.sub("slat.cond."), false, s);
        c.forward(H(ti), F(tp), H(ss), H(sl), s.get());
        s.sync();
      }
      auto g = dev_f32(ss.data(), int64_t(Cond::SS_N) * 1024, true, s);
      auto r = rf("ss.cond");
      report("ss.cond", g, r);
      const int off[7] = {0, 1370, 2740, 4110, 5480, 6504, 7528};
      for (int k = 0; k < 6; k++) {
        std::vector<float> a(g.begin() + off[k] * 1024, g.begin() + off[k + 1] * 1024), b(r.begin() + off[k] * 1024, r.begin() + off[k + 1] * 1024);
        report(("  ss.cond[" + std::to_string(k) + "]").c_str(), a, b);
      }
      report("slat.cond", dev_f32(sl.data(), int64_t(Cond::SLAT_N) * 1024, true, s), rf("slat.cond"));
    }
    if (stages.find('s') != std::string::npos) {
      printf("[SS 흐름]\n");
      const int steps = R.count("meta.ss_steps") ? int(std::lround(rf("meta.ss_steps")[0])) : 4;
      auto cond = rf("ss.cond");
      std::vector<uint16_t> ch(cond.size());
      for (size_t i = 0; i < cond.size(); i++) ch[i] = pam::f32_to_f16(cond[i]);
      Tensor tc = Tensor::empty(Shape{Cond::SS_N, 1024}, DType::F16, s);
      tc.upload(ch.data(), s);
      SSFlow f(w.sub("ss.flow."), 1, Cond::SS_N, false, s);
      auto x_shape = rf("ss.noise.shape");
      std::vector<float> pose(13);
      const char* pn[4] = {"6drotation_normalized", "translation", "scale", "translation_scale"};
      const int off[4] = {0, 6, 9, 12};
      for (int j = 0; j < 4; j++) {
        auto v = rf(std::string("ss.noise.") + pn[j]);
        for (size_t k = 0; k < v.size(); k++) pose[off[j] + k] = v[k];
      }
      Tensor xs = Tensor::empty(Shape{4096, 8}, DType::F32, s), xp = Tensor::empty(Shape{13}, DType::F32, s);
      Tensor vs = Tensor::empty(Shape{4096, 8}, DType::F32, s), vp = Tensor::empty(Shape{13}, DType::F32, s);
      xs.upload(x_shape.data(), s), xp.upload(pose.data(), s);
      std::vector<double> ts(steps + 1);
      for (int i = 0; i <= steps; i++) {
        const double t = double(i) / steps;
        ts[i] = t / (1 + 2 * (1 - t));  // rescale_t = 3
      }
      const float d = 1.f / steps;
      cudaEvent_t e0, e1;
      cudaEventCreate(&e0), cudaEventCreate(&e1);
      cudaEventRecord(e0, s.get());
      for (int i = 0; i < steps; i++) {
        f.forward(F(xs), F(xp), 1, nullptr, float(ts[i] * 1000), d * 1000, H(tc), F(vs), F(vp), s.get());
        const float dt = float(ts[i + 1] - ts[i]);
        axpby_f32(F(vs), dt, F(xs), 1.f, 4096 * 8, s.get());
        axpby_f32(F(vp), dt, F(xp), 1.f, 13, s.get());
      }
      cudaEventRecord(e1, s.get());
      s.sync();
      float ms;
      cudaEventElapsedTime(&ms, e0, e1);
      printf("  %d 단계 %.1f ms (흘려 보냄 %zu MB 장치)\n", steps, ms, f.device_bytes() >> 20);
      report("ss.out.shape", dev_f32(xs.data(), 4096 * 8, false, s), rf("ss.out.shape"));
      auto gp = dev_f32(xp.data(), 13, false, s);
      for (int j = 0; j < 4; j++) {
        auto r = rf(std::string("ss.out.") + pn[j]);
        std::vector<float> g(gp.begin() + off[j], gp.begin() + off[j] + r.size());
        report((std::string("ss.out.") + pn[j]).c_str(), g, r);
        printf("    got");
        for (auto v : g) printf(" %.4f", v);
        printf(" | ref");
        for (auto v : r) printf(" %.4f", v);
        printf("\n");
      }
    }
    if (stages.find('d') != std::string::npos) {
      printf("[SS 복호]\n");
      SSDec dec(w.sub("ss.dec."), s);
      auto lat = rf("ss.out.shape");  // [1,4096,8] → [8,16,16,16] 채널 앞 · 토큰 = 칸: 채널 마지막이면 그대로
      Tensor tl = Tensor::empty(Shape{4096, 8}, DType::F32, s), lg = Tensor::empty(Shape{64 * 64 * 64}, DType::F32, s);
      tl.upload(lat.data(), s);
      dec.forward(F(tl), F(lg), s.get());
      s.sync();
      auto g = dev_f32(lg.data(), 64 * 64 * 64, false, s);
      std::set<int> mine, theirs;
      for (int i = 0; i < 64 * 64 * 64; i++)
        if (g[i] > 0) mine.insert(i);
      auto c = rf("ss.coords_original");
      for (size_t k = 0; k < c.size(); k += 4) theirs.insert((int(c[k + 1]) * 64 + int(c[k + 2])) * 64 + int(c[k + 3]));
      int both = 0;
      for (int i : mine) both += theirs.count(i);
      printf("  점유 칸 %zu (참고 %zu), 겹침 %d, IoU %.4f\n", mine.size(), theirs.size(), both, double(both) / (mine.size() + theirs.size() - both));
    }
    if (stages.find('l') != std::string::npos) {
      printf("[SLAT 흐름]\n");
      int steps = R.count("meta.slat_steps") ? int(std::lround(rf("meta.slat_steps")[0])) : 12;
      if (getenv("S3D_SLAT_STEPS")) steps = atoi(getenv("S3D_SLAT_STEPS"));
      const bool raw = getenv("S3D_SLAT_RAW") != nullptr;
      auto co4 = rf("ss.coords");
      std::vector<int> co;
      for (size_t k = 0; k < co4.size(); k += 4) co.push_back(int(co4[k + 1])), co.push_back(int(co4[k + 2])), co.push_back(int(co4[k + 3]));
      SlatGeom g;
      g.build(co, s);
      printf("  칸 %d → 32³ %d\n", g.N, g.M);
      auto cond = rf("slat.cond");
      std::vector<uint16_t> ch(cond.size());
      for (size_t i = 0; i < cond.size(); i++) ch[i] = pam::f32_to_f16(cond[i]);
      Tensor tc = Tensor::empty(Shape{Cond::SLAT_N, 1024}, DType::F16, s);
      tc.upload(ch.data(), s);
      SlatFlow f(w.sub("slat.flow."), g.N, Cond::SLAT_N, false, s);
      auto x0 = rf("slat.noise");
      Tensor x = Tensor::empty(Shape{g.N, 8}, DType::F32, s), v = Tensor::empty(Shape{g.N, 8}, DType::F32, s);
      x.upload(x0.data(), s);
      cudaEvent_t e0, e1;
      cudaEventCreate(&e0), cudaEventCreate(&e1);
      cudaEventRecord(e0, s.get());
      for (int i = 0; i < steps; i++) {
        const float t0 = float(i) / steps, t1 = float(i + 1) / steps;
        f.forward(g, F(x), t0 * 1000, false, H(tc), F(v), s.get());
        axpby_f32(F(v), t1 - t0, F(x), 1.f, int64_t(g.N) * 8, s.get());
      }
      cudaEventRecord(e1, s.get());
      s.sync();
      float ms;
      cudaEventElapsedTime(&ms, e0, e1);
      printf("  %d 단계 %.1f ms\n", steps, ms);
      auto gx = dev_f32(x.data(), int64_t(g.N) * 8, false, s);
      const float mean[8] = {0.12211431f, 0.37204156f, -1.26521907f, -2.05276058f, -3.10432536f, -0.11294304f, -0.85146744f, 0.45506954f};
      const float sd[8] = {2.37326008f, 2.13174402f, 2.2413953f, 2.30589401f, 2.1191894f, 1.8969511f, 2.41684989f, 2.08374642f};
      if (raw) {
        FILE* fo = fopen(getenv("S3D_SLAT_RAW"), "wb");
        fwrite(gx.data(), 4, gx.size(), fo);
        fclose(fo);
      }
      for (size_t i = 0; i < gx.size(); i++) gx[i] = gx[i] * sd[i % 8] + mean[i % 8];
      if (!raw) report("slat.feats", gx, rf("slat.feats"));
    }
    if (stages.find('m') != std::string::npos) {
      printf("[메쉬 복호]\n");
      auto co4 = rf("slat.coords");
      std::vector<int> co;
      for (size_t k = 0; k < co4.size(); k += 4) co.push_back(int(co4[k + 1])), co.push_back(int(co4[k + 2])), co.push_back(int(co4[k + 3]));
      const int N = int(co.size() / 3);
      MeshDec md(w.sub("mesh."), N, s);
      auto fe = rf("slat.feats");
      Tensor tf = Tensor::empty(Shape{N, 8}, DType::F32, s);
      tf.upload(fe.data(), s);
      cudaEvent_t e0, e1;
      cudaEventCreate(&e0), cudaEventCreate(&e1);
      cudaEventRecord(e0, s.get());
      md.forward(co, F(tf), s.get());
      cudaEventRecord(e1, s.get());
      s.sync();
      float ms;
      cudaEventElapsedTime(&ms, e0, e1);
      const int n2 = md.n256();
      printf("  256³ 칸 %d, %.1f ms\n", n2, ms);
      auto gf = dev_f32(md.out(), int64_t(n2) * 101, false, s);
      auto rfe0 = rf("dec.feats");
      auto rdc = rf("dec.coords");
      std::vector<float> rfe(rfe0.size());
      {  // 참고 행을 내 좌표 순서로
        std::map<int64_t, int> pos;
        for (int i = 0; i < n2; i++) pos[(int64_t(rdc[4 * i + 1]) * 256 + int64_t(rdc[4 * i + 2])) * 256 + int64_t(rdc[4 * i + 3])] = i;
        const auto& mc = md.coords256();
        int miss = 0;
        for (int i = 0; i < n2; i++) {
          auto it = pos.find((int64_t(mc[3 * i]) * 256 + mc[3 * i + 1]) * 256 + mc[3 * i + 2]);
          if (it == pos.end()) { miss++; continue; }
          std::copy(rfe0.begin() + int64_t(it->second) * 101, rfe0.begin() + int64_t(it->second + 1) * 101, rfe.begin() + int64_t(i) * 101);
        }
        printf("  좌표 맞춤: 없는 칸 %d, 같은 순서 %s\n", miss, [&] { for (int i = 0; i < n2; i++) if (pos[(int64_t(mc[3*i])*256+mc[3*i+1])*256+mc[3*i+2]] != i) return "아님"; return "예"; }());
      }
      if (rfe.size() == gf.size()) {
        report("dec.feats", gf, rfe);
        const int gr[5] = {0, 8, 32, 53, 101};
        const char* gn[4] = {"sdf", "deform", "weights", "color"};
        for (int k = 0; k < 4; k++) {
          std::vector<float> a, b;
          for (int i = 0; i < n2; i++)
            for (int c = gr[k]; c < gr[k + 1]; c++) a.push_back(gf[int64_t(i) * 101 + c]), b.push_back(rfe[int64_t(i) * 101 + c]);
          report((std::string("  ") + gn[k]).c_str(), a, b);
        }
      }
      else printf("  dec.feats 크기 다름 %zu vs %zu\n", gf.size(), rfe.size());
      std::vector<float> V, V2;
      std::vector<int> Fm, F2;
      auto t0 = std::chrono::steady_clock::now();
      s3d::flexicubes_mesh(md.coords256(), gf.data(), 256, V, Fm);
      const double fms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      s3d::flexicubes_mesh(md.coords256(), rfe.data(), 256, V2, F2);  // 참고 특징으로 내 FlexiCubes
      auto rv = rf("mesh.v");
      auto rfc = rf("mesh.f");
      std::vector<int> RF(rfc.begin(), rfc.end());
      printf("  메쉬: 내 것 %zu 꼭짓점 %zu 면(%.1f ms), 참고 특징+내 FC %zu/%zu, 공식 %zu/%zu\n", V.size() / 3, Fm.size() / 3, fms, V2.size() / 3,
             F2.size() / 3, rv.size() / 3, RF.size() / 3);
      auto A = sample(V, Fm, 100000), B = sample(rv, RF, 100000), C2 = sample(V2, F2, 100000);
      printf("  Chamfer(내 전체 vs 공식) %.6f, (참고 특징+내 FC vs 공식) %.6f  [물체 틀, 긴 변 ~1]\n", chamfer(A, B, 0.01), chamfer(C2, B, 0.01));
    }
  } catch (const std::exception& e) {
    fprintf(stderr, "실패: %s\n", e.what());
    return 1;
  }
  return 0;
}
