// pam-infer core: CUDA 커널(엔진 밖 전 · 후처리, 기준 구현). API.md §5. 모두 비동기(stream)
#pragma once
#include <vector>

#include "pam/tensor.hpp"

namespace pam {

enum class Resize { Bilinear, Bicubic, Area };

// 장치 RGB u8 HWC 의 영역(x0,y0,cw,ch)을 out_w×out_h 로 늘려 ((v·scale) − mean)/std, NCHW(C=3) 를 out 에 씀(F32 또는 F16)
void preprocess(const uint8_t* rgb, int w, int h, int x0, int y0, int cw, int ch, int out_w, int out_h, Resize rs,
                const float mean[3], const float stdv[3], float scale, DType out_t, void* out, cudaStream_t s);
// 비율 유지 + 채움(fill 은 0..255) 뒤 정규화
void letterbox(const uint8_t* rgb, int w, int h, int out, const float mean[3], const float stdv[3], float scale, float fill,
               DType out_t, void* dst, float* used_scale, int* pad_x, int* pad_y, cudaStream_t s);
// nvJPEG 풀기 → 장치 RGB u8(rgb 는 [h, w, 3] 로 다시 잡힘)
void decode_jpeg(const uint8_t* jpg, size_t n, Tensor& rgb, Stream& s);

void layernorm(const void* x, const float* g, const float* b, void* y, int rows, int dim, float eps, DType t, cudaStream_t s);
void rmsnorm(const void* x, const float* g, void* y, int rows, int dim, float eps, DType t, cudaStream_t s);
void gelu(void* x, int64_t n, bool tanh_approx, DType t, cudaStream_t s);
void softmax_lastdim(void* x, int rows, int dim, DType t, cudaStream_t s);
void l2norm_rows(float* x, int rows, int dim, cudaStream_t s);
void cast(const void* x, DType from, void* y, DType to, int64_t n, cudaStream_t s);
// 기준 주의: q [B,H,Nq,D], k,v [B,H,Nk,D], out [B,H,Nq,D] (f32)
void attention_ref(const float* q, const float* k, const float* v, float* out, int B, int H, int Nq, int Nk, int D, float scale, cudaStream_t s);
// x [B,H,N,D] 에 RoPE(cos/sin [N, D/2]) — interleaved: (x0,x1),(x2,x3)… 쌍, 아니면 앞 절반 · 뒤 절반 쌍
void rope_apply(float* x, const float* cos, const float* sin, int B, int H, int N, int D, bool interleaved, cudaStream_t s);
// 마스크 로짓(lw×lh, f32) → ow×oh 이진(로짓 > thr), 쌍선형
// RoPE 표(호스트): [2, n, dim/2] = cos 다음 sin. 2D 는 앞 절반 쌍 = 행, 뒤 절반 = 열
std::vector<float> rope_table_1d(int n, int dim, float theta);
std::vector<float> rope_table_2d(int h, int w, int dim, float theta);
void mask_upsample_threshold(const float* logits, int lw, int lh, int ow, int oh, float thr, uint8_t* out, cudaStream_t s);

}  // namespace pam
