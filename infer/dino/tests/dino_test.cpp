// DINOv3 수치 확인(기준 dino_ref.pamt: 256×256 의 최종 토큰 · CLS)과 속도
#include <cmath>
#include <cstdio>

#include "../src/dino.hpp"
#include "pam/parity.hpp"

using namespace pam;

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  const std::string dir = argc > 1 ? argv[1] : std::string(getenv("HOME")) + "/pam/models/dinov3-vitb16";
  if (argc > 2) {
    dino::Dino m(dir, 4, 256);
    Stream& s = m.stream();
    auto R = read_pamt(argv[2]);
    auto in = R["input"].f32();
    std::vector<uint16_t> h(in.size());
    for (size_t i = 0; i < in.size(); ++i) h[i] = f32_to_f16(in[i]);
    Tensor img = Tensor::empty(Shape{1, 3, 256, 256}, DType::F16, s), out = Tensor::empty(Shape{1, 768}, DType::F32, s);
    img.upload(h.data(), s);
    m.encode(static_cast<__half*>(img.data()), 1, static_cast<float*>(out.data()), s);
    Tensor t1 = Tensor::view(m.last_tokens().data(), Shape{1, 261, 768}, DType::F16);
    Diff dt = compare(t1, R["norm"], s);
    std::vector<float> e(768);
    out.download(e.data(), s);
    s.sync();
    Diff dc = compare(e, R["cls"].f32());
    printf("dinov3: tokens cos %.6f max|d| %.3f, CLS cos %.6f\n", dt.cos, dt.max_abs, dc.cos);
  }
  dino::Dino m(dir, 16, 224);
  Stream& s = m.stream();
  for (int B : {1, 8, 16}) {
    Tensor img = Tensor::empty(Shape{B, 3, 224, 224}, DType::F16, s), out = Tensor::empty(Shape{B, 768}, DType::F32, s);
    cudaMemsetAsync(img.data(), 0, img.bytes(), s.get());
    for (int k = 0; k < 3; ++k) m.encode(static_cast<__half*>(img.data()), B, static_cast<float*>(out.data()), s);
    s.sync();
    prof().begin(s.get());
    for (int k = 0; k < 10; ++k) m.encode(static_cast<__half*>(img.data()), B, static_cast<float*>(out.data()), s);
    auto p = prof().end(s.get());
    printf("dinov3 224 batch %2d: %.2f ms/batch (%.2f ms/image)\n", B, p.gpu_ms / 10, p.gpu_ms / 10 / B);
  }
}
