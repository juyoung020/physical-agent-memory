// da3mv CUDA 커널. 행 우선 [토큰 · 화소][채널](NHWC). 활성값 fp16, 잔차 흐름 · LayerNorm 통계 · softmax 는 fp32.
#pragma once
#include "gemm.cuh"

namespace d3 {

// u8 RGB 사진 [h][w][3] → OpenCV INTER_AREA(두 축 모두 축소) 또는 INTER_CUBIC(그 밖)으로 (W, H) 에 맞춘 u8 값(반올림) →
// ImageNet 정규화 fp16 NHWC [H][W][3]
void preprocess(const uint8_t* rgb, int w, int h, half* out, int W, int H, cudaStream_t st);
// 겹치지 않는 14×14 패치를 행으로: x [B][H][W][3] → y [B·(H/14)·(W/14)][592]: (ky·14 + kx)·3 + c, 588.. 은 0
void patchify(const half* x, int B, int H, int W, half* y, cudaStream_t st);
// x[v][0] = cls + pos[0]; x[v][1+i] = p[v][i] + bias + pos[1+i]
void tokens_init(const float* p, const float* bias, const float* cls, const float* pos, float* x, int B, int np, int C,
                 cudaStream_t st);
// 화면마다 토큰 0 을 tok[v] (fp32) 로
void set_token0(float* x, const float* tok, int B, int T, int C, cudaStream_t st);
// y = LN([x1 | x2])·g + b, x1 C1 채널(ld1), x2 C2 채널(ld2, C2 = 0 이면 없음). 입력 fp32.
template <class TO>
void layer_norm(const float* x1, int ld1, int C1, const float* x2, int ld2, int C2, TO* y, int ldy, int64_t rows,
                const float* g, const float* b, float eps, cudaStream_t st);
// fp16 입력 LayerNorm(C 채널)
void layer_norm_h(const half* x, half* y, int64_t rows, int C, const float* g, const float* b, float eps, cudaStream_t st);
// y = act(x + bias) (fp16 → fp16, 제자리 가능)
void bias_act(const half* x, half* y, int64_t rows, int C, const float* bias, Act act, cudaStream_t st);
// SwiGLU: h [rows][2·hid] (+bias) → y [rows][hid] = silu(h1) · h2
void swiglu(const half* h, const float* bias, half* y, int64_t rows, int hid, cudaStream_t st);
// r += gamma ⊙ (x + bias)   (fp32)
void res_add(float* r, const float* x, const float* bias, const float* gamma, int64_t rows, int C, cudaStream_t st);
// qkv [B·T][3C] (bias 전) → Q, K, V [seqs][heads][Ts][64] (bias, 선택 q/k LayerNorm(64), 선택 2D RoPE).
// local: seqs = B, Ts = T. global: seqs = 1, Ts = B·T. RoPE 위치: 토큰 0 = (0,0), 패치 = local ? (y+1, x+1) : (1, 1)
void qkv_prep(const half* qkv, const float* bias, const float* qn_g, const float* qn_b, const float* kn_g,
              const float* kn_b, bool rope, bool global, int B, int T, int pw, int heads, half* Q, half* K, half* V,
              cudaStream_t st);
// 융합 주의(head 차원 64): Q, K, V [BH][N][64] → O[(s·N + q)·ldo + h·64 + d], BH = seqs·heads
void flash_attn(const half* Q, const half* K, const half* V, half* O, int seqs, int heads, int N, int ldo, float scale,
                cudaStream_t st);
// 작은 주의(토큰 수 n ≤ 64, head 차원 D 아무거나): qkv [n][3·H·D] (bias 포함) → o [n][H·D]
void small_attn(const half* qkv, half* o, int n, int heads, int D, cudaStream_t st);
// fp32 → fp16 복사(행 간격 다름)
void f2h(const float* x, int ldx, half* y, int ldy, int64_t rows, int C, cudaStream_t st);
// ---- DPT 머리
// 겹치지 않는 ConvTranspose2d(k = stride): in [B·ph·pw][k·k·C] → out [B][ph·k][pw·k][C] + bias
void pixel_shuffle_bias(const half* in, const float* bias, half* out, int B, int ph, int pw, int k, int C, cudaStream_t st);
// F.interpolate(bilinear, align_corners=True): x [B][Hi][Wi][C] → y [B][Ho][Wo][C]
// add 가 있으면 y += add[화소][C](모든 화면 같음)
void resize_bilinear_ac(const half* x, int B, int Hi, int Wi, int C, half* y, int Ho, int Wo, cudaStream_t st,
                        const half* add = nullptr);
void add2(const half* a, const half* b, half* y, int64_t n, cudaStream_t st);
// DualDPT UV 위치 인코딩(비 0.1)을 x [B][h][w][C] 에 더함. aspect = W/H(원래 입력)
void add_uv_pe(half* x, int B, int h, int w, int C, float aspect, cudaStream_t st);
// x [px][2] + bias → depth = exp(x0), conf = exp(x1) + 1
void head_out(const half* x, float b0, float b1, float* depth, float* conf, int64_t n, cudaStream_t st);
// 출력: src [B][hi][wi] fp32 → dst [B][ho][wo] 양선형(align_corners=False) · scale
void resize_out(const float* src, int B, int hi, int wi, float* dst, int ho, int wo, float scale, cudaStream_t st);
// 깊이 → 세계 점: depth [B][h][w], K[B][9], T_wc[B][16] (장치) → pts [B][h][w][3]
void unproject(const float* depth, int B, int h, int w, const float* K, const float* Twc, float* pts, cudaStream_t st);

}  // namespace d3
