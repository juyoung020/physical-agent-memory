// SAM 3 직접 CUDA 연산 선언(모든 함수: 장치 포인터 · 비동기 · 할당 없음). 배치 활성값은 NHWC/토큰 우선 F16, 잔차 흐름은 F32.
#pragma once
#include <cuda_fp16.h>

#include <cstdint>
#include <vector>

#include "common.hpp"

namespace sam3 {

enum Act { ACT_NONE = 0, ACT_RELU = 1, ACT_GELU = 2 };

void count_launch(int n = 1);
extern bool g_acc16;  // GEMM F16 누산(옵션)  // pam::prof() 에 커널 수를 셈

// ---- GEMM: C[z][m][n] = α Σ_k A[z][m][k]·B[z][n][k] + bias[n] → act → (+ res f32) ----
struct Gemm {
  const __half* a;
  int64_t lda, za;
  const __half* b;
  int64_t ldb, zb;
  void* c;
  int64_t ldc, zc;
  bool c_f32 = false;
  const float* bias = nullptr;
  int act = 0;
  const float* res = nullptr;  // c_f32 일 때만(잔차 흐름)
  int64_t ldr = 0, zr = 0;
  float alpha = 1.f;
};
void gemm(cudaStream_t s, int M, int N, int K, int batch, const Gemm& g);
// Y = act(X·Wᵀ + b): 가장 흔한 꼴
void linear(cudaStream_t s, const __half* x, int M, int K, const __half* w, const float* b, int N, __half* y, int act = 0);
// 잔차 흐름(f32) 에 제자리로 더함: r += X·Wᵀ + b
void linear_res(cudaStream_t s, const __half* x, int M, int K, const __half* w, const float* b, int N, float* r);
// NHWC 합성곱(암묵 im2col): w [Co][k][k][C], C 는 8 의 배수
void conv(cudaStream_t s, const __half* in, int B, int H, int W, int C, const __half* w, const float* b, int Co, int k, int stride, int pad,
          __half* out, int act = 0);
// 2x2 보폭 2 역합성곱(NHWC): w [(dy*2+dx)*Co + co][C]. skip(출력 크기 NHWC) 을 더한 뒤 act
void deconv2(cudaStream_t s, const __half* in, int B, int H, int W, int C, const __half* w, const float* b, int Co, __half* out,
             const __half* skip = nullptr, int act = 0, bool skip_bcast = false);

// ---- 주의 ----
struct AttnP {
  const __half *q, *k, *v;
  __half* o;
  int64_t qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on;
  int Nq, Nk;
  float scale_log2;
  const __half* bias = nullptr;  // 가산(자연로그 척도)
  int64_t bb = 0, bh = 0, bq = 0, bk = 0;
  int causal = 0;
};
// D = 질의 · 키 머리 차원, DV = 값 머리 차원(0 = D)
void attention(const AttnP& p, int B, int H, int D, cudaStream_t s, int DV = 0);
// 흔한 꼴: q,k,v,o 가 [B, N, H*D] 토큰 우선(각자 행 간격)
AttnP attn_tok(const __half* q, int64_t ldq, int64_t zq, const __half* k, int64_t ldk, int64_t zk, const __half* v, int64_t ldv, int64_t zv,
               __half* o, int64_t ldo, int64_t zo, int D, int Nq, int Nk, float scale);

// ---- 정규화 · 원소 ----
// y[r] = LN(x[r]) (x 는 f32 또는 f16), 행 rows × dim, g/b f32. add(f16, 행 간격 dim, 행 주기 add_period) 를 LN 뒤에 더해 y2 에 씀(선택)
void layernorm(cudaStream_t s, const float* x, __half* y, const float* g, const float* b, int rows, int dim, float eps,
               const __half* add = nullptr, int add_period = 0, __half* y2 = nullptr);
void layernorm(cudaStream_t s, const __half* x, __half* y, const float* g, const float* b, int rows, int dim, float eps,
               const __half* add = nullptr, int add_period = 0, __half* y2 = nullptr);
// LN 뒤 원소 일까지 한 번에(따로 돌린 것과 비트까지 같음): y = LN(x), y32 = f32(y), y2 = y + add(행 주기 add_period, f16 덧셈)
void layernorm_keys(cudaStream_t s, const float* x, __half* y, const float* g, const float* b, int rows, int dim, float eps, const __half* add,
                    int add_period, float* y32, __half* y2);
// y = gelu(LN(x)) (LN 결과를 f16 으로 반올림한 뒤 gelu, layernorm → gelu_inplace 와 같은 값)
void layernorm_gelu(cudaStream_t s, const __half* x, __half* y, const float* g, const float* b, int rows, int dim, float eps);
// 잔차 f32 = x(f16) [+ pos(f16, 주기)] 로 채우기 / f32 → f16
void to_f32(cudaStream_t s, const __half* x, float* y, int64_t n, const __half* add = nullptr, int64_t add_period = 0);
void to_f16(cudaStream_t s, const float* x, __half* y, int64_t n);
void add_f16(cudaStream_t s, const __half* a, const __half* b, __half* y, int64_t n, int64_t b_period = 0);
// 제자리 RoPE(짝 회전 x0,x1): x 원소 (row, h, d) = row·ld + h·D + d. 표 cos/sin [period, D/2] 의 행 = (row - row0) % period
// cos 가 null 이면 행마다 다른 표(cos_rows/sin_rows [rows, D/2])
void rope(cudaStream_t s, __half* x, int64_t ld, int rows, int H, int D, const float* cos, const float* sin, int period);
// 메모리 키 RoPE(머리 하나): 배치마다 Nk 행 중 앞 rot 행만, 표 행 = (r % Nk) % per
void rope_keys(cudaStream_t s, __half* x, int64_t ld, int rows, int D, const float* cos, const float* sin, int per, int Nk, int rot);
// GroupNorm(NHWC) + ReLU: x [B, HW, C], G 무리
void groupnorm_relu(cudaStream_t s, const __half* x, __half* y, const float* g, const float* b, int B, int HW, int C, int G, float eps,
                    double* acc);  // acc: 장치 작업 [B*G*2] f64
// out[y][x] = in[y/2][x/2] + skip[y][x]  (NHWC, 2배 최근접)
void up2_add(cudaStream_t s, const __half* in, const __half* skip, __half* out, int B, int H, int W, int C);
// 창 순서 f32 [5184, C] → 래스터 NHWC f16
void win_to_raster(cudaStream_t s, const float* x, __half* y, int C, int G = 72);
// x[i] += y[i]·sc[i % C]
void axpy_cols(cudaStream_t s, __half* x, const __half* y, const float* sc, int C, int64_t n);
// 깊이별 7x7 합성곱(NHWC, 채움 3) w [C][49] f32
void dwconv7(cudaStream_t s, const __half* in, const float* w, const float* b, __half* out, int B, int H, int W, int C);
// 작은 채널 합성곱(직접): w [Co][k][k][Ci] f32
void conv_small(cudaStream_t s, const __half* in, int B, int H, int W, int Ci, const float* w, const float* b, int Co, int k, int stride,
                int pad, __half* out, int OH, int OW);
// f32 → f16 1채널 NHWC 합성곱(1 → Co 채널), 입력 f32 [B,H,W]
void conv1_f32in(cudaStream_t s, const float* in, int B, int H, int W, const float* w, const float* b, int Co, int k, int stride, int pad,
                 __half* out, int OH, int OW);
void gelu_inplace(cudaStream_t s, __half* x, int64_t n);
void scale_cols(cudaStream_t s, __half* x, const float* sc, int64_t rows, int C);  // x[r][c] *= sc[c]

// ---- 사진 · 마스크 ----
// RGB u8 (장치) → 1008² 쌍선형(반 화소, uint8 반올림) → (v/255-0.5)/0.5 → 14x14 조각 행 [5184, 14*14*8] (채널 8 로 채움).
// 행은 창 순서([wy][wx][ly][lx], 창 24). pix_dbg(선택) = 정규화 사진 f32 CHW
struct ResizeTab {  // 축 하나의 uint8 크기 바꿈 표(장치): start[out], w[out][4] int16, prec 비트
  const int* start;
  const short* w;
  int prec;
};
// torchvision 과 같은 정수 가중치 표(호스트) → start[n_out], w[n_out*4], 돌려주는 값 = prec
int resize_tab_host(int in, int out, std::vector<int>& start, std::vector<short>& w);
void patch_rows(cudaStream_t s, const uint8_t* rgb, int w, int h, const ResizeTab& tx, const ResizeTab& ty, uint8_t* tmp, __half* out,
                float* pix_dbg, int IMG = 1008);
void patch_rows_pix(cudaStream_t s, const float* pix, __half* out);
// 단일 채널 f32 맵 쌍선형(align_corners=False) [B,hi,wi] → [B,ho,wo]
void resize_bilinear(cudaStream_t s, const float* in, int B, int hi, int wi, float* out, int ho, int wo);
// 마스크 로짓 [B,hi,wi] → 시그모이드 → 쌍선형 → > 0.5 → u8 [B,ho,wo]
void mask_out(cudaStream_t s, const float* logits, int B, int hi, int wi, uint8_t* out, int ho, int wo);
// 메모리 인코더 입력: mode 0 = sigmoid(x)*20-10, mode 1 = (x>0 ? 10 : -10), mode 2 = (x>0.5 ? 10 : -10)
void mem_mask_prep(cudaStream_t s, float* x, int64_t n, int mode);
// x[b][r][c] += v[c] (flag[b] 일 때만, flag 는 장치)
void add_rows_flagged(cudaStream_t s, __half* x, const __half* v, const int* flag, int B, int R, int C);
void to_mask_u8(cudaStream_t s, const float* x, uint8_t* y, int64_t n);  // y = x > 0
void fill_f32(cudaStream_t s, float* x, float v, int64_t n);
// 바이너리 0/1 맵(f32) 만들기: y = x > 0
void binarize(cudaStream_t s, const float* x, float* y, int64_t n);

// ---- 검출기 전용 ----
// 상자(cx,cy,w,h) [B,Q,4] f32 → 사인 위치 [B,Q,512] f16 (y,x,w,h 순)
void box_sine(cudaStream_t s, const float* box, __half* out, int BQ);
// 상자 상대 위치 bias: x/y 각각 MLP(2→256 relu→8) 후 합 → bias [B, 8, 1+Q, G*G] (0 행 = 존재 토큰)
void box_rpb(cudaStream_t s, const float* box, int B, int Q, const float* wx1, const float* bx1, const float* wx2, const float* bx2,
             const float* wy1, const float* by1, const float* wy2, const float* by2, float* tmpx, float* tmpy, __half* bias, int G = 72);
// 상자 다듬기: box = sigmoid(delta + inverse_sigmoid(box))
void box_refine(cudaStream_t s, float* box, const float* delta, int n);
// 마스크 평균 풀: out[b][c] = Σ_t x[b][t][c]·valid[b][t] / max(Σ valid, 1)
void masked_mean(cudaStream_t s, const __half* x, const float* valid, __half* out, int B, int T, int C);
// 행렬 행 복제(붙이기): dst[i] = src (bytes), n 번
void repeat_rows(cudaStream_t s, const void* src, int64_t bytes, void* dst, int n);

// ---- 점 격자 전용(points.cu) ---- 행 h·8 + j = 머리 h · 토큰 j, 표 T [5184][128] = 위치의 투영 + 편향
constexpr int kLookSeg = 9;  // 토큰 → 사진 주의를 화소 구간 몇 개로 나눠 돌림
constexpr int64_t kLookTmp = int64_t(kLookSeg) * 64 * (256 + 2);  // pt_look 작업 판(점 하나, float 수)
// 토큰 투영 q [B·8][128] → [B][64][W ? 384 : 128]: 앞 256 칸 = Wᵀ·q_h(W [128][256]), 뒤 128 칸 = 머리 h 자리에만 q_h
void pt_lift(cudaStream_t s, const __half* q, const __half* W, int B, __half* out);
// 토큰 값 v [B·8][128] → VO [B][256][64] = Wo · v_h
void pt_lift_v(cudaStream_t s, const __half* v, const __half* Wo, int B, __half* out);
// 사진 → 토큰 주의 확률 P [B][5184][64]. shared: 사진 쪽 질의 q [5184][128] 가 모든 점에 같음(첫 층)
void pt_prob_shared(cudaStream_t s, const __half* q, const __half* k, int B, __half* P);
void pt_prob(cudaStream_t s, const __half* x, const __half* T, const __half* k, int B, __half* P);
// y [B][5184][256] = LN(P · VO + bias + res). shared: res 가 모든 점에 같음. y == res 여도 됨
template <class R>
void pt_prob_out(cudaStream_t s, const __half* P, const __half* VO, const float* bias, const R* res, bool shared, const float* lg, const float* lb,
                 float eps, int B, __half* y);
// 토큰 → 사진 주의(q = pt_lift 결과) → 값 투영까지: out [B·8][128]. tmp = kLookTmp · B
void pt_look(cudaStream_t s, const __half* x, const __half* T, const __half* q, const __half* Wv, const float* bv, int B, float* tmp, __half* out);
// 예측 IoU 로짓이 thr 를 넘는 다중 마스크가 있는 점: sel[0..n) = 점 번호, sel[B] = n
void pt_gate(cudaStream_t s, const float* iou, float thr, int B, int* sel);
// sel 의 점만: 첫 올림 + skip + LN + GELU → [칸][144²][64], 두 번째 올림 → 마스크 1–3 [칸][4][288²]
void pt_up1(cudaStream_t s, const __half* x, const int* sel, int B, const __half* W, const float* bias, const __half* skip, const float* lg,
            const float* lb, float eps, __half* y);
void pt_up2_mask(cudaStream_t s, const __half* x, const int* sel, int B, const __half* W, const float* bias, const __half* skip, const __half* hyper,
                 float* masks);
// 자동 마스크 판정(SAM 자동 마스크 생성기), sel 의 점만: 로짓을 사진 ho × wo 로 쌍선형(align_corners 거짓)으로 키운 값에서
// st[점][마스크][6] = (> +off 화소 수, > −off 화소 수, > 0 인 화소의 x0, y0, x1, y1 반열림). 예측 IoU 로짓이 iou_logit 이하면 0
void pt_stats(cudaStream_t s, const float* masks, const float* iou, const int* sel, float iou_logit, int B, int ho, int wo, float off, int* st);

}  // namespace sam3
