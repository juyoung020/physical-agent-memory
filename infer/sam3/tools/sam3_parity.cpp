// SAM 3 수치 일치 확인: 저장소 밖에서 한 번 만든 기준(PAMT0001, HF transformers fp32)과 층별 · 최종 결과를 견줌.
//   sam3_parity <models/sam3> <ref 폴더> <사진 폴더>
// 기준 파일: det{i}.pamt(사진 하나: 특징 · 글 · 로짓 · 마스크 · 후처리 결과), trk.pamt(추적 9 장)
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>

#include "model.hpp"
#include "pam/frame.hpp"
#include "pam/parity.hpp"
#include "sam3.hpp"
#include "tokenizer.hpp"

using namespace sam3;

static std::vector<float> dl(const void* d, size_t n, bool f16) {
  std::vector<float> o(n);
  if (f16) {
    std::vector<uint16_t> h(n);
    S3_CUDA(cudaMemcpy(h.data(), d, n * 2, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < n; ++i) o[i] = h2f(h[i]);
  } else {
    S3_CUDA(cudaMemcpy(o.data(), d, n * 4, cudaMemcpyDeviceToHost));
  }
  return o;
}
// NHWC [HW, C] → CHW
static std::vector<float> chw(const std::vector<float>& x, int HW, int C) {
  std::vector<float> o(x.size());
  for (int p = 0; p < HW; ++p)
    for (int c = 0; c < C; ++c) o[size_t(c) * HW + p] = x[size_t(p) * C + c];
  return o;
}
static void report(const char* name, const std::vector<float>& g, const pam::HostTensor& r) {
  auto d = pam::compare(g, r.f32());
  printf("  %-14s cos %.6f  max %.4g  mean %.4g\n", name, d.cos, d.max_abs, d.mean_abs);
}
static std::vector<uint8_t> read_file(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  S3_CHECK(f, "open %s", p.c_str());
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), {});
}
static double iou(const uint8_t* a, const uint8_t* b, size_t n) {
  size_t i = 0, u = 0;
  for (size_t k = 0; k < n; ++k) {
    i += a[k] && b[k];
    u += a[k] || b[k];
  }
  return u ? double(i) / u : 1.0;
}

static const char* kPrompts[] = {"eraser", "ruler", "clip", "pen", "tape", "magnifier", "cable", "plastic bag", "keyboard"};
static const char* kDet[] = {"ep_000000/rgb_0000.jpg", "ep_000010/rgb_0040.jpg", "ep_000020/rgb_0100.jpg", "ep_000035/rgb_0060.jpg"};

int main(int argc, char** argv) {
  if (argc < 4) {
    fprintf(stderr, "usage: %s <models/sam3> <ref dir> <image root> [layers]\n", argv[0]);
    return 2;
  }
  const std::string mdir = argv[1], rdir = argv[2], idir = argv[3];
  const bool layers = argc > 4;
  try {
    // ---- 1) 신경망 단계별(첫 사진) ----
    if (layers) {
      pam::Stream st;
      NetOpts o;
      o.max_prompts = 1, o.max_objs = 2;
      Net net(mdir, o, st);
      Tokenizer tok(mdir);
      auto ref = pam::read_pamt(rdir + "/det0.pamt");
      auto vref = pam::read_pamt(rdir + "/vit.pamt");
      const auto& rgbh = vref["rgb"];
      const int H = int(rgbh.shape[0]), W = int(rgbh.shape[1]);
      uint8_t* rgbd;
      S3_CUDA(cudaMalloc(&rgbd, rgbh.data.size()));
      S3_CUDA(cudaMemcpy(rgbd, rgbh.data.data(), rgbh.data.size(), cudaMemcpyHostToDevice));
      S3_CUDA(cudaDeviceSynchronize());
      float *pix, *vit;
      S3_CUDA(cudaMalloc(&pix, 3 * 1008 * 1008 * 4));
      S3_CUDA(cudaMalloc(&vit, size_t(kTok) * 1024 * 4));
      net.vit_hook = [&](int i, const float* x) {
        const std::string k = "h" + std::to_string(i + 1);
        if (!vref.count(k)) return;
        S3_CUDA(cudaStreamSynchronize(st.get()));
        auto g = dl(x, size_t(kTok) * 1024, false);
        std::vector<float> r(g.size());
        for (int t = 0; t < kTok; ++t) {
          const int wi = t / 576, l = t % 576, row = (wi / 3) * 24 + l / 24, col = (wi % 3) * 24 + l % 24;
          memcpy(&r[size_t(row * 72 + col) * 1024], &g[size_t(t) * 1024], 1024 * 4);
        }
        report(k.c_str(), r, vref[k]);
      };
      float* pref = nullptr;
      if (getenv("PIX_REF")) {
        auto pv = ref["pixel_values"].f32();
        S3_CUDA(cudaMalloc(&pref, pv.size() * 4));
        S3_CUDA(cudaMemcpy(pref, pv.data(), pv.size() * 4, cudaMemcpyHostToDevice));
      S3_CUDA(cudaDeviceSynchronize());
        net.pix_override = pref;
      }
      net.vision(rgbd, W, H, pix, vit);
      S3_CUDA(cudaStreamSynchronize(st.get()));
      printf("vision:\n");
      report("pixel_values", dl(pix, 3 * 1008 * 1008, false), ref["pixel_values"]);
      report("vit", dl(vit, size_t(kTok) * 1024, false), ref["vit"]);
      report("det0", chw(dl(net.det0, 82944 * 256, true), 82944, 256), ref["det0"]);
      report("det1", chw(dl(net.det1, 20736 * 256, true), 20736, 256), ref["det1"]);
      report("det2", chw(dl(net.det2, 5184 * 256, true), 5184, 256), ref["det2"]);
      report("trk_s0", chw(dl(net.trk_s0, 82944 * 32, true), 82944, 32), ref["trk_s0"]);
      report("trk_s1", chw(dl(net.trk_s1, 20736 * 64, true), 20736, 64), ref["trk_s1"]);
      report("trk2", chw(dl(net.trk2, 5184 * 256, true), 5184, 256), ref["trk2"]);
      printf("text + detector (per prompt):\n");
      __half* txt;
      S3_CUDA(cudaMalloc(&txt, 32 * 256 * 2));
      __half* tb;
      float* tv;
      S3_CUDA(cudaMalloc(&tb, 64));
      S3_CUDA(cudaMalloc(&tv, 128));
      for (int p = 0; p < 9; ++p) {
        int ids[32];
        const int nv = tok.encode(kPrompts[p], ids);
        auto rid = ref["ids" + std::to_string(p)].f32();
        bool same = true;
        for (int k = 0; k < 32; ++k) same &= int(rid[k]) == ids[k];
        net.text(1, ids, txt);
        S3_CUDA(cudaStreamSynchronize(st.get()));
        printf(" [%s] ids %s\n", kPrompts[p], same ? "same" : "DIFFERENT");
        {
          auto g = dl(txt, size_t(nv) * 256, true);
          auto r = ref["text" + std::to_string(p)].f32();
          r.resize(size_t(nv) * 256);
          auto d = pam::compare(g, r);
          printf("  text(valid)    cos %.6f  max %.4g\n", d.cos, d.max_abs);
        }
        std::vector<uint16_t> hb(32);
        std::vector<float> hv(32);
        for (int k = 0; k < 32; ++k) hb[k] = f2h(k < nv ? 0.f : -INFINITY), hv[k] = k < nv ? 1.f : 0.f;
        S3_CUDA(cudaMemcpy(tb, hb.data(), 64, cudaMemcpyHostToDevice));
      S3_CUDA(cudaDeviceSynchronize());
        S3_CUDA(cudaMemcpy(tv, hv.data(), 128, cudaMemcpyHostToDevice));
      S3_CUDA(cudaDeviceSynchronize());
        DetOut d = net.detect(1, txt, tb, tv);
        S3_CUDA(cudaStreamSynchronize(st.get()));
        report("logits", dl(d.logits, 200, false), ref["logits" + std::to_string(p)]);
        auto pr = dl(d.presence, 1, false);
        printf("  presence       got %.4f ref %.4f\n", pr[0], ref["presence" + std::to_string(p)].f32()[0]);
        auto bx = dl(d.boxes, 800, false);
        std::vector<float> xy(800);
        for (int q = 0; q < 200; ++q) {
          const float cx = bx[q * 4], cy = bx[q * 4 + 1], w = bx[q * 4 + 2], h = bx[q * 4 + 3];
          xy[q * 4] = cx - 0.5f * w, xy[q * 4 + 1] = cy - 0.5f * h, xy[q * 4 + 2] = cx + 0.5f * w, xy[q * 4 + 3] = cy + 0.5f * h;
        }
        report("boxes", xy, ref["boxes" + std::to_string(p)]);
        auto qi = ref["qidx" + std::to_string(p)].f32();
        if (!qi.empty()) {
          net.detect_masks(0, txt, tb);
          float* ml;
          S3_CUDA(cudaMalloc(&ml, 82944 * 4));
          auto qm = ref["qmask" + std::to_string(p)].f32();
          for (size_t j = 0; j < qi.size(); ++j) {
            net.mask_logits(d.membed + size_t(qi[j]) * 256, 1, d.inst, ml);
            S3_CUDA(cudaStreamSynchronize(st.get()));
            auto g = dl(ml, 82944, false);
            std::vector<float> r(qm.begin() + j * 82944, qm.begin() + (j + 1) * 82944);
            auto df = pam::compare(g, r);
            size_t in = 0, un = 0;
            for (int k = 0; k < 82944; ++k) in += g[k] > 0 && r[k] > 0, un += g[k] > 0 || r[k] > 0;
            double gm = 0, rm = 0, gx = -1e9, rx = -1e9;
            for (int k = 0; k < 82944; ++k) gm += g[k], rm += r[k], gx = std::max<double>(gx, g[k]), rx = std::max<double>(rx, r[k]);
            printf("  mask q%-4d cos %.5f  iou(288) %.4f  mean %.2f/%.2f max %.2f/%.2f\n", int(qi[j]), df.cos, un ? double(in) / un : 1.0,
                   gm / 82944, rm / 82944, gx, rx);
          }
          cudaFree(ml);
        }
      }
      return 0;
    }
    // ---- 2) 끝까지(API): 후처리 마스크 IoU · 점수. 입력 RGB 는 기준과 같은 디코드(PIL)를 씀 ----
    auto rgbs = pam::read_pamt(rdir + "/rgb.pamt");
    auto up_rgb = [&](const pam::HostTensor& t, uint8_t*& d) {
      if (!d) S3_CUDA(cudaMalloc(&d, size_t(4) << 20));
      S3_CUDA(cudaMemcpy(d, t.data.data(), t.data.size(), cudaMemcpyHostToDevice));
      S3_CUDA(cudaDeviceSynchronize());
    };
    uint8_t* drgb = nullptr;
    Sam3::Options so;
    so.max_objs = 6;
    so.f16_accum = getenv("SAM3_F16ACC") != nullptr;
    if (getenv("SAM3_IMG")) so.img = atoi(getenv("SAM3_IMG"));
    so.tracker = false;
    {
      Sam3 m(mdir, so);
      printf("GPU memory (weights + buffers): %.0f MB\n", m.gpu_bytes() / 1048576.0);
      double worst = 1.0, sum = 0, maxds = 0;
      int cnt = 0, miss = 0, extra = 0;
      for (int i = 0; i < 4; ++i) {
        auto ref = pam::read_pamt(rdir + "/det" + std::to_string(i) + ".pamt");
        const auto& rt = rgbs["det" + std::to_string(i)];
        const int H = int(rt.shape[0]), W = int(rt.shape[1]);
        up_rgb(rt, drgb);
        {  // 참고: nvJPEG 디코드와 PIL 디코드 차이
          auto jpg = read_file(idir + "/" + kDet[i]);
          auto fr = pam::frame_from_jpeg(jpg.data(), jpg.size());
          fr->stream.sync();
          std::vector<uint8_t> nv(rt.data.size());
          S3_CUDA(cudaMemcpy(nv.data(), fr->rgb.data(), nv.size(), cudaMemcpyDeviceToHost));
          double md = 0;
          int mx = 0;
          for (size_t k = 0; k < nv.size(); ++k) {
            const int d = std::abs(int(nv[k]) - int(rt.data[k]));
            md += d, mx = std::max(mx, d);
          }
          printf("%s: nvJPEG vs PIL decode mean |d| %.3f max %d\n", kDet[i], md / nv.size(), mx);
        }
        std::vector<const char*> pr(kPrompts, kPrompts + 9);
        std::vector<Instance> out;
        m.segment_rgb(drgb, W, H, pr, 0.5f, false, out);
        for (int p = 0; p < 9; ++p) {
          auto rs = ref["res_scores" + std::to_string(p)].f32();
          const auto& rm = ref["res_masks" + std::to_string(p)];
          std::vector<const Instance*> mine;
          for (auto& o : out)
            if (o.prompt == p) mine.push_back(&o);
          if (rs.empty() && mine.empty()) continue;
          printf("  %-12s ref %zu  got %zu\n", kPrompts[p], rs.size(), mine.size());
          extra += std::max<int>(0, int(mine.size()) - int(rs.size()));
          for (size_t k = 0; k < rs.size(); ++k) {
            const uint8_t* r = rm.data.data() + k * size_t(H) * W;
            const Instance* best = nullptr;
            double bi = -1;
            for (auto* o : mine) {
              const double v = iou(o->full_mask.data(), r, size_t(H) * W);
              if (v > bi) bi = v, best = o;
            }
            if (!best) {
              ++miss;
              printf("    ref#%zu score %.4f  MISSING\n", k, rs[k]);
              continue;
            }
            const double ds = std::fabs(best->score - rs[k]);
            printf("    ref#%zu score %.4f got %.4f  mask IoU %.4f\n", k, rs[k], best->score, bi);
            worst = std::min(worst, bi);
            maxds = std::max(maxds, ds);
            sum += bi;
            ++cnt;
          }
        }
      }
      printf("DETECT SUMMARY instances %d  missing %d  extra %d  mean IoU %.4f  min IoU %.4f  max |dscore| %.4f\n", cnt, miss, extra,
             cnt ? sum / cnt : 0, worst, maxds);
    }
    // ---- 3) 추적기: 같은 씨앗 6 개로 8 프레임 전파 ----
    if (so.img == 1008) {
      so.tracker = true;
      so.max_ptrs = 9;  // 기준 실행은 9 프레임 비디오(포인터 창 = min(9, 16))
      Sam3 m(mdir, so);
      auto tr = pam::read_pamt(rdir + "/trk.pamt");
      const auto& sd = tr["seeds"];
      const int K = int(sd.shape[0]);
      auto sf = sd.f32();
      std::vector<std::vector<float>> seeds(K);
      for (int k = 0; k < K; ++k) seeds[k].assign(sf.begin() + size_t(k) * 82944, sf.begin() + size_t(k + 1) * 82944);
      const auto& r0 = rgbs["trk0"];
      up_rgb(r0, drgb);
      std::vector<int> ids;
      m.track_seed(drgb, int(r0.shape[1]), int(r0.shape[0]), seeds, ids);
      double worst = 1, sum = 0, maxdo = 0;
      int cnt = 0;
      for (int fi = 1; fi < 9; ++fi) {
        const auto& rt = rgbs["trk" + std::to_string(fi)];
        up_rgb(rt, drgb);
        std::vector<std::vector<float>> lg;
        std::vector<float> ob;
        m.track_step(drgb, int(rt.shape[1]), int(rt.shape[0]), lg, ob);
        auto rm = tr["trk_mask" + std::to_string(fi)].f32();
        auto ro = tr["trk_obj" + std::to_string(fi)].f32();
        printf("frame %d (%.1f ms):", fi, m.timing().track_ms);
        for (int k = 0; k < K; ++k) {
          size_t in = 0, un = 0;
          for (int q = 0; q < 82944; ++q) {
            const bool a = lg[k][q] > 0, b = rm[size_t(k) * 82944 + q] > 0;
            in += a && b, un += a || b;
          }
          const double v = un ? double(in) / un : 1.0;
          printf(" %.4f(obj %.1f/%.1f)", v, ob[k], ro[k]);
          worst = std::min(worst, v), sum += v, ++cnt;
          maxdo = std::max(maxdo, double(std::fabs(ob[k] - ro[k])));
        }
        printf("\n");
      }
      printf("TRACK SUMMARY masks %d  mean IoU(288) %.4f  min IoU %.4f  max |d obj logit| %.3f\n", cnt, sum / cnt, worst, maxdo);
    }
  } catch (const std::exception& e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
