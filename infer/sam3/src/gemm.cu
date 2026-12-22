#include "gemm.cuh"
#include "kern.hpp"

namespace sam3 {

bool g_acc16 = false;

void gemm(cudaStream_t s, int M, int N, int K, int batch, const Gemm& g) {
  S3_CHECK(K % 8 == 0 && g.lda % 8 == 0 && g.ldb % 8 == 0, "gemm: K/lda/ldb must be multiples of 8 (K=%d)", K);
  count_launch();
  ARow a{g.a, g.lda, g.za};
  if (g.c_f32) {
    EStd<float> e{static_cast<float*>(g.c), g.ldc, g.zc, g.bias, g.act, g.res, g.ldr, g.zr, g.alpha};
    gemm_launch(s, M, N, K, batch, a, g.b, g.ldb, g.zb, e);
  } else {
    EStd<__half> e{static_cast<__half*>(g.c), g.ldc, g.zc, g.bias, g.act, nullptr, 0, 0, g.alpha};
    gemm_launch(s, M, N, K, batch, a, g.b, g.ldb, g.zb, e);
  }
}

void linear(cudaStream_t s, const __half* x, int M, int K, const __half* w, const float* b, int N, __half* y, int act) {
  Gemm g{x, K, 0, w, K, 0, y, N, 0};
  g.bias = b;
  g.act = act;
  gemm(s, M, N, K, 1, g);
}
void linear_res(cudaStream_t s, const __half* x, int M, int K, const __half* w, const float* b, int N, float* r) {
  Gemm g{x, K, 0, w, K, 0, r, N, 0};
  g.c_f32 = true;
  g.bias = b;
  g.res = r;
  g.ldr = N;
  gemm(s, M, N, K, 1, g);
}

void conv(cudaStream_t s, const __half* in, int B, int H, int W, int C, const __half* w, const float* b, int Co, int k, int stride, int pad,
          __half* out, int act) {
  S3_CHECK(C % 8 == 0, "conv: C=%d not multiple of 8", C);
  const int OH = (H + 2 * pad - k) / stride + 1, OW = (W + 2 * pad - k) / stride + 1;
  const int M = OH * OW, K = k * k * C;
  count_launch();
  if (k == 1 && stride == 1 && pad == 0) {
    ARow a{in, C, int64_t(H) * W * C};
    EStd<__half> e{out, Co, int64_t(M) * Co, b, act, nullptr, 0, 0, 1.f};
    gemm_launch(s, M, Co, K, B, a, w, K, 0, e);
    return;
  }
  AConv a{in, H, W, C, k, stride, pad, OW, int64_t(H) * W * C};
  EStd<__half> e{out, Co, int64_t(M) * Co, b, act, nullptr, 0, 0, 1.f};
  gemm_launch(s, M, Co, K, B, a, w, K, 0, e);
}

void deconv2_mask(cudaStream_t s, const __half* in, int B, int H, int W, int C, const __half* w, const float* b, const __half* skip, int act,
                  bool skip_bcast, const __half* hyper, int k0, float* masks) {
  count_launch();
  ARow a{in, C, int64_t(H) * W * C};
  EDeconvMask e{masks, W, int64_t(4) * 4 * H * W, b, skip, skip_bcast ? 0 : int64_t(4) * H * W * 32, act, hyper, k0};
  gemm_launch(s, H * W, 4 * 32, C, B, a, w, C, 0, e);
}

void deconv2(cudaStream_t s, const __half* in, int B, int H, int W, int C, const __half* w, const float* b, int Co, __half* out,
             const __half* skip, int act, bool skip_bcast) {
  count_launch();
  ARow a{in, C, int64_t(H) * W * C};
  EDeconv e{out, W, Co, int64_t(4) * H * W * Co, b, skip, skip_bcast ? 0 : int64_t(4) * H * W * Co, act};
  gemm_launch(s, H * W, 4 * Co, C, B, a, w, C, 0, e);
}

}  // namespace sam3
