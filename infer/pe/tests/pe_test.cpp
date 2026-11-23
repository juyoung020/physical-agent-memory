// PE-Core 수치 확인: 저장소 밖에서 만든 기준(pe_ref.pamt: 같은 입력의 최종 토큰 · 사진 벡터 · 글 벡터)과 비교, 속도
#include <chrono>
#include <cmath>
#include <cstdio>

#include "../src/pe.hpp"
#include "pam/parity.hpp"

using namespace pam;

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  const std::string dir = argc > 1 ? argv[1] : std::string(getenv("HOME")) + "/pam/models/pe-core-l14-336";
  const std::string ref = argc > 2 ? argv[2] : "";
  auto t0 = std::chrono::steady_clock::now();
  pe::PeCore m(dir);
  printf("load %.1f s, GPU memory %zu MB\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), memory_in_use() >> 20);
  Stream& s = m.stream();
  if (!ref.empty()) {
    auto R = read_pamt(ref);
    auto in = R["input"].f32();
    std::vector<uint16_t> h(in.size());
    for (size_t i = 0; i < in.size(); ++i) h[i] = f32_to_f16(in[i]);
    Tensor img = Tensor::empty(Shape{1, 3, 336, 336}, DType::F16, s), out = Tensor::empty(Shape{1, 1024}, DType::F32, s);
    img.upload(h.data(), s);
    m.encode_images(static_cast<__half*>(img.data()), 1, static_cast<float*>(out.data()), s);
    Tensor tok1 = Tensor::view(m.last_tokens().data(), Shape{1, 577, 1024}, DType::F16);
    Diff dt = compare(tok1, R["norm"], s);
    std::vector<float> e(1024);
    out.download(e.data(), s);
    s.sync();
    auto re = R["image_emb"].f32();
    double n = 0;
    for (float v : re) n += v * v;
    for (float& v : re) v /= float(std::sqrt(n));
    Diff de = compare(e, re);
    printf("image: tokens cos %.6f max|d| %.3f, embedding cos %.6f\n", dt.cos, dt.max_abs, de.cos);
    auto ids = R["text_ids"].f32();
    const int B = int(R["text_ids"].shape[0]);
    std::vector<int> iv(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) iv[i] = int(ids[i]);
    Tensor td = Tensor::empty(Shape{B, 32}, DType::I32, s), tout = Tensor::empty(Shape{B, 1024}, DType::F32, s);
    td.upload(iv.data(), s);
    m.encode_tokens(static_cast<int*>(td.data()), B, static_cast<float*>(tout.data()), s);
    std::vector<float> te(size_t(B) * 1024);
    tout.download(te.data(), s);
    s.sync();
    auto rt = R["text_emb"].f32();
    for (int b = 0; b < B; ++b) {
      double nn = 0;
      for (int k = 0; k < 1024; ++k) nn += rt[b * 1024 + k] * rt[b * 1024 + k];
      std::vector<float> a(te.begin() + b * 1024, te.begin() + (b + 1) * 1024), r(rt.begin() + b * 1024, rt.begin() + (b + 1) * 1024);
      for (float& v : r) v /= float(std::sqrt(nn));
      printf("text %d: embedding cos %.6f\n", b, compare(a, r).cos);
    }
    // 글-사진 점수 순서(기준과 같은지)
    for (int b = 0; b < B; ++b) {
      double g = 0, r = 0;
      for (int k = 0; k < 1024; ++k) {
        g += double(te[b * 1024 + k]) * e[k];
        r += double(rt[b * 1024 + k]) * re[k];
      }
      printf("  text %d · image: ours %.4f ref %.4f\n", b, g, r / std::sqrt([&] { double nn = 0; for (int k = 0; k < 1024; ++k) nn += rt[b * 1024 + k] * rt[b * 1024 + k]; return nn; }()));
    }
  }
  // 속도: 묶음 1 · 8 · 16
  for (int B : {1, 8, 16}) {
    Tensor img = Tensor::empty(Shape{B, 3, 336, 336}, DType::F16, s), out = Tensor::empty(Shape{B, 1024}, DType::F32, s);
    cudaMemsetAsync(img.data(), 0, img.bytes(), s.get());
    for (int k = 0; k < 3; ++k) m.encode_images(static_cast<__half*>(img.data()), B, static_cast<float*>(out.data()), s);
    s.sync();
    prof().begin(s.get());
    const int R = 10;
    for (int k = 0; k < R; ++k) m.encode_images(static_cast<__half*>(img.data()), B, static_cast<float*>(out.data()), s);
    auto p = prof().end(s.get());
    printf("image batch %2d: %.2f ms/batch (%.2f ms/image), launches/batch %d (graph)\n", B, p.gpu_ms / R, p.gpu_ms / R / B, p.launches / R);
  }
  return 0;
}
