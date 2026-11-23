// 공식 DA3(PyTorch fp32, 저장소 밖에서 한 번 만든 덤프)와 C++/CUDA 여러 시점 신경망 비교.
// usage: da3mv_parity <model dir> <ref dir> <views.json>
//   ref dir: input.npy (S,3,H,W) · pose_in.npy (S,9) · cam_tok.npy · feat{0..3}.npy (S,np,2C) · depth.npy · conf.npy · pose_enc.npy
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "engine.h"

using namespace d3;

static std::vector<float> npy(const std::string& p, std::vector<int64_t>& shape) {
  std::ifstream f(p, std::ios::binary);
  D3_CHECK(f, "open %s", p.c_str());
  char magic[8];
  f.read(magic, 8);
  uint16_t hl = 0;
  f.read(reinterpret_cast<char*>(&hl), 2);
  std::string h(hl, '\0');
  f.read(h.data(), hl);
  D3_CHECK(h.find("'<f4'") != std::string::npos && h.find("False") != std::string::npos, "%s: need <f4 C-order", p.c_str());
  shape.clear();
  const size_t s0 = h.find('(', h.find("shape")), s1 = h.find(')', s0);
  for (size_t i = s0 + 1; i < s1;) {
    size_t j = h.find_first_of(",)", i);
    if (j > i && h.substr(i, j - i).find_first_not_of(' ') != std::string::npos) shape.push_back(std::stoll(h.substr(i, j - i)));
    i = j + 1;
  }
  int64_t n = 1;
  for (auto d : shape) n *= d;
  std::vector<float> v(n);
  f.read(reinterpret_cast<char*>(v.data()), n * 4);
  return v;
}

// "key": [numbers] 를 순서대로 모음
static std::vector<std::vector<float>> json_arrays(const std::string& s, const std::string& key) {
  std::vector<std::vector<float>> out;
  size_t pos = 0;
  while ((pos = s.find("\"" + key + "\"", pos)) != std::string::npos) {
    const size_t a = s.find('[', pos), b = s.find(']', a);
    std::vector<float> v;
    std::stringstream ss(s.substr(a + 1, b - a - 1));
    std::string tok;
    while (std::getline(ss, tok, ',')) v.push_back(std::stof(tok));
    out.push_back(v);
    pos = b;
  }
  return out;
}

struct Err {
  double rel = 0, max_abs = 0, cos = 0;
};
static Err cmp(const float* a, const float* b, size_t n) {
  Err e;
  double d2 = 0, b2 = 0, a2 = 0, ab = 0;
  for (size_t i = 0; i < n; ++i) {
    const double d = double(a[i]) - b[i];
    e.max_abs = std::max(e.max_abs, std::fabs(d));
    d2 += d * d, b2 += double(b[i]) * b[i], a2 += double(a[i]) * a[i], ab += double(a[i]) * b[i];
  }
  e.rel = std::sqrt(d2 / std::max(b2, 1e-30));
  e.cos = ab / std::sqrt(std::max(a2 * b2, 1e-30));
  return e;
}
static std::vector<float> h2f(const half* d, size_t n) {
  std::vector<half> h(n);
  D3_CUDA(cudaMemcpy(h.data(), d, n * 2, cudaMemcpyDeviceToHost));
  std::vector<float> f(n);
  for (size_t i = 0; i < n; ++i) f[i] = __half2float(h[i]);
  return f;
}

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: da3mv_parity <model dir> <ref dir> <views.json>\n");
    return 2;
  }
  const std::string ref = argv[2];
  std::ifstream jf(argv[3]);
  std::stringstream js;
  js << jf.rdbuf();
  const auto Ks = json_arrays(js.str(), "K"), Ts = json_arrays(js.str(), "T_wc");
  const int S = int(Ks.size());
  std::vector<int64_t> sh;
  auto in = npy(ref + "/input.npy", sh);  // (S,3,H,W)
  D3_CHECK(sh[0] == S, "views %ld vs %d", long(sh[0]), S);
  const int H = int(sh[2]), W = int(sh[3]);
  // 자세 정규화(C++) vs 공식
  std::vector<float> K(S * 9), T(S * 16);
  for (int i = 0; i < S; ++i) {
    std::copy(Ks[i].begin(), Ks[i].end(), &K[i * 9]);
    std::copy(Ts[i].begin(), Ts[i].end(), &T[i * 16]);
  }
  const PoseNorm pn = normalize_poses(S, K.data(), T.data(), 640, 480, W, H);
  auto pref = npy(ref + "/pose_in.npy", sh);
  const Err ep = cmp(pn.enc.data(), pref.data(), pref.size());
  std::printf("pose_in   max|d| %.2e  (median %.4f m)\n", ep.max_abs, pn.median);

  Engine eng(argv[1], 640, 480, S, S, false);
  Net& net = eng.net();
  D3_CHECK(net.H() == H && net.W() == W, "size");
  // 공식 전처리 결과를 그대로 넣음(신경망만 비교)
  std::vector<half> img(size_t(S) * H * W * 3);
  for (int s = 0; s < S; ++s)
    for (int c = 0; c < 3; ++c)
      for (int i = 0; i < H * W; ++i) img[(size_t(s) * H * W + i) * 3 + c] = __float2half_rn(in[(size_t(s) * 3 + c) * H * W + i]);
  D3_CUDA(cudaMemcpy(net.img_, img.data(), img.size() * 2, cudaMemcpyHostToDevice));
  D3_CUDA(cudaMemcpy(net.pose_in_, pref.data(), pref.size() * 4, cudaMemcpyHostToDevice));
  net.forward(S, true);
  D3_CUDA(cudaStreamSynchronize(eng.stream()));
  const int C = net.cfg().C, np = (H / 14) * (W / 14), T_ = np + 1;
  {
    auto r = npy(ref + "/cam_tok.npy", sh);
    std::vector<float> g(r.size());
    D3_CUDA(cudaMemcpy(g.data(), net.cam_tok_, g.size() * 4, cudaMemcpyDeviceToHost));
    const Err e = cmp(g.data(), r.data(), r.size());
    std::printf("cam_tok   rel %.2e  cos %.6f\n", e.rel, e.cos);
  }
  for (int s = 0; s < 4; ++s) {
    auto r = npy(ref + "/feat" + std::to_string(s) + ".npy", sh);  // (S, np, 2C)
    auto all = h2f(net.F_[s], size_t(S) * T_ * 2 * C);
    std::vector<float> g;
    for (int v = 0; v < S; ++v) g.insert(g.end(), all.begin() + (size_t(v) * T_ + 1) * 2 * C, all.begin() + (size_t(v) * T_ + T_) * 2 * C);
    const Err e = cmp(g.data(), r.data(), r.size());
    std::printf("feat%d     rel %.2e  cos %.6f  max|d| %.3e\n", s, e.rel, e.cos, e.max_abs);
  }
  std::vector<float> enc;
  net.decode_pose(S, enc);
  {
    auto r = npy(ref + "/pose_enc.npy", sh);
    const Err e = cmp(enc.data(), r.data(), r.size());
    std::printf("pose_enc  max|d| %.2e  rel %.2e\n", e.max_abs, e.rel);
  }
  for (const char* nm : {"depth", "conf"}) {
    auto r = npy(ref + "/" + nm + ".npy", sh);
    std::vector<float> g(r.size());
    D3_CUDA(cudaMemcpy(g.data(), nm[0] == 'd' ? net.depth_ : net.conf_, g.size() * 4, cudaMemcpyDeviceToHost));
    const Err e = cmp(g.data(), r.data(), r.size());
    std::vector<double> pr;
    for (size_t i = 0; i < g.size(); ++i) pr.push_back(std::fabs(g[i] / r[i] - 1.0));
    std::sort(pr.begin(), pr.end());
    std::printf("%-9s rel %.2e  pixel |rel| median %.2e  p99 %.2e  max %.2e\n", nm, e.rel, pr[pr.size() / 2],
                pr[pr.size() * 99 / 100], pr.back());
  }
  // Umeyama 크기(C++) vs 공식
  std::vector<double> est(S * 3), refc(S * 3);
  for (int i = 0; i < S; ++i)
    for (int k = 0; k < 3; ++k) est[i * 3 + k] = enc[i * 9 + k], refc[i * 3 + k] = T[i * 16 + k * 4 + 3];
  std::printf("umeyama scale %.5f\n", umeyama_scale(S, est.data(), refc.data()));
  // 속도(그래프 없이 / 같은 입력)
  const int it = 5;
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < it; ++i) net.forward(S, true);
  D3_CUDA(cudaStreamSynchronize(eng.stream()));
  std::printf("forward %d views: %.1f ms\n", S,
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / it);
  return 0;
}
