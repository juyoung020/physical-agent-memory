// SAM 3 신경망(직접 CUDA): 비전 백본(PE ViT-L+ 32층, 1008²) + 두 목(검출 · 추적), 글 인코더(CLIP 24층),
// 검출기(DETR 인코더 6 · 디코더 6 · 존재 토큰 · 픽셀 디코더 마스크), 추적기(메모리 주의 4 · SAM 마스크 디코더 · 메모리 인코더).
// 모든 활성값은 장치에. 버퍼는 시작할 때 한 번 잡은 판(Arena)에서.
#pragma once
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "common.hpp"
#include "kern.hpp"
#include "pam/safetensors.hpp"
#include "pam/tensor.hpp"

namespace sam3 {

constexpr int kImg = 1008, kTok = 5184, kQ = 200, kT = 32;
// 검출기 프롬프트 길이: 글 토큰 32 + 기하 토큰 1(상자 · 점 없이 cls 만 기하 인코더를 거친 것, 공식 Sam3Image._encode_prompt 와 같음)
constexpr int kP = kT + 1;

struct NetOpts {
  int img = 1008;        // 입력 크기(1008 = 공식; 672 · 336 = 빠른 검출 전용 선택, 추적기 없음)
  int max_prompts = 4;   // 검출기 한 번에 도는 프롬프트 수
  int max_objs = 8;      // 추적기 한 번에 도는 물체 수
  int max_mem_frames = 10;
  int max_ptr_tokens = 20 * 4;
  size_t work_mb = 0;    // 작업 판 크기(0 = 위 값에서 계산, max_prompts 4 · max_objs 6 이면 1160 MB)
};

// 검출 결과(장치)
struct DetOut {
  float* logits;    // [n,200]
  float* presence;  // [n]
  float* boxes;     // [n,200,4] cx,cy,w,h (0..1)
  __half* membed;   // [n,200,256]
  __half* inst;     // [288*288,256] (detect_masks 가 채움)
};
// 마스크 디코더 결과(장치)
struct DecOut {
  float* masks;  // [B,4,288*288]
  float* iou;    // [B,4]  (시그모이드 전)
  float* obj;    // [B]
  float* ptr;    // [B,4,256]
};

class Net {
 public:
  Net(const std::string& dir, const NetOpts& o, pam::Stream& s);
  ~Net();
  const NetOpts& opts() const { return o_; }
  int grid() const { return G_; }
  int mask_side() const { return S0_; }  // 검출 마스크 로짓 한 변(4·격자)

  // 사진(장치 RGB u8 HWC) → 특징(det0/1/2, trk_s0/s1/trk2) 장치 버퍼에. pix_dbg: 정규화 사진 f32 [3,1008,1008](선택)
  // det / trk: 어느 목을 돌릴지(추적만 하는 프레임은 검출 목이 필요 없음)
  void vision(const uint8_t* rgb, int w, int h, float* pix_dbg = nullptr, float* vit_dbg = nullptr, bool det = true, bool trk = true);
  // 같은 입력 크기의 표를 미리(그래프로 잡기 전에)
  void prepare_resize(int w, int h);
  // 등뼈 특징 → 목: feat = 72 × 72 격자(래스터 순서) × 1024 채널. f16 이면 그대로, f32 이면 f16 으로 바꿔서.
  // SAM 3 자기 등뼈 출력(vision 이 부름)이든 C-RADIOv4 의 sam3 적응 머리 출력이든 같은 자리
  void neck_from(const __half* feat, bool det, bool trk);
  void neck_from_f32(const float* feat, bool det, bool trk);
  // 글: n 개 × 32 토큰 id → text [n,32,256] f16 (장치)
  void text(int n, const int* ids, __half* out);
  // 기하 토큰(프롬프트 33 번째): cls → final_proj → LN → 기하 인코더 3 층(사진 det2 와 교차 주의) → LN. out [256] f16(장치)
  void geo_token(__half* out);
  // 검출(인코더 · 디코더 · 점수): n ≤ max_prompts, text [n,kP,256] = 글 32 + 기하 1, tbias [n,kP] (가산: 0 / -inf), tvalid [n,kP]
  DetOut detect(int n, const __half* text, const __half* tbias, const float* tvalid);
  DetOut det_buffers() const { return {dlogits_, dpres_, dbox_, dmembed_, dinst_}; }
  DecOut dec_buffers() const { return {dec_masks_, dec_iou_, dec_obj_, dec_ptr_}; }
  // 마스크 단계(프롬프트 p 하나, 검출이 있을 때만): inst [288*288,256] 를 채움(det_buffers().inst)
  void detect_masks(int p, const __half* text, const __half* tbias);
  // 선택한 질의의 마스크 로짓: membed 행들 [k,256] · inst[p]ᵀ → out [k, 288*288] f32
  void mask_logits(const __half* rows, int k, const __half* inst_p, float* out);

  // 추적기
  // 메모리 주의: mem/mpos [B,Nk,64] = 프레임 F 개(F·5184 행, 공간 RoPE) 다음 물체 포인터 토큰 → out [B,5184,256]
  void mem_attention(int B, int Nk, int F, const __half* mem, const __half* mpos, __half* out);
  // SAM 마스크 디코더: emb [B,5184,256] (null = trk2 를 B 번), dense [B,5184,256] (null = no_mask)
  // tokens [B,8,256] (null = 점 없음 토큰 tok_ 를 B 번): 점 프롬프트는 point_tokens 로 만든다
  // emb_one: emb 가 사진 하나(B 개 모두 같음, dense 없음) → 첫 층의 사진 쪽 투영을 한 번만
  DecOut sam_decode(int B, const __half* emb, const __half* dense, const __half* tokens = nullptr, bool emb_one = false);
  // 점 격자(사진 하나에 점 여럿, 다중 마스크 1–3 만). points_image: 사진마다 한 번, 점과 무관한 첫 층의 사진 쪽 투영.
  // points_decode: tokens [B,8,256] → iou [B,4](로짓), 그 가운데 iou_logit 을 넘는 마스크가 있는 점만 앞으로 모아(sel[B + 1], pt_gate)
  // 마스크를 만듦: masks [칸,4,288²]
  void points_image(const __half* emb);
  DecOut points_decode(int B, const __half* tokens, float iou_logit, int* sel);
  // 점 프롬프트(양성 점 하나씩, 1008 판 화소 좌표 xy[B][2]) → 디코더 토큰 [B,8,256] f16 (장치 out)
  void point_tokens(int B, const float* xy, __half* out);
  // 점 · 상자 과제(SAM1 과제)의 사진 임베딩: trk2 + no_memory_embedding → out [5184,256]
  void sam1_embed(__half* out);
  // 마스크 입력 → dense 임베딩: m1008 [B,1008,1008] f32 (0..1)
  void mask_prompt(int B, const float* m1008, __half* dense);
  // 메모리 인코더: m1152 [B,1152,1152] f32(이미 ×20−10), noobj[b](장치 int, 1 = 안 보임) → mem [B,5184,64]
  void mem_encode(int B, const float* m1152, const int* noobj, __half* mem);

  // 특징(장치, NHWC f16)
  __half *det0 = nullptr, *det1 = nullptr, *det2 = nullptr, *trk_s0 = nullptr, *trk_s1 = nullptr, *trk2 = nullptr;
  // 상수(장치/호스트)
  __half* maskmem_pos = nullptr;              // [5184,64]
  std::vector<float> mem_tpos;                // [7,64]
  std::vector<float> no_obj_ptr;              // [256]
  std::vector<float> tpos_proj_w, tpos_proj_b;  // [64,256], [64]
  std::vector<float> qcos, qsin;              // 메모리 주의 질의 RoPE [5184,128]
  // 디버그: ViT 층 출력(창 순서 f32 [5184,1024], 층 -1 = 앞 LN 뒤)
  std::function<void(int, const float*)> vit_hook;
  const float* pix_override = nullptr;  // 디버그: 정규화 사진(f32 CHW) 을 직접
  Arena& work() { return work_; }
  size_t weight_bytes() const { return wts_.cap(); }
  size_t weight_used() const { return wts_.used(); }
  cudaStream_t stream() const { return s_; }

 private:
  const __half* h(const std::string& n);
  const float* f(const std::string& n);
  const __half* hcat(const std::vector<std::string>& n);
  const float* fcat(const std::vector<std::string>& n);
  const __half* hconv(const std::string& n, int cpad = 0);
  const __half* hdeconv(const std::string& n);
  const float* fconv(const std::string& n);
  const __half* fused_vo(const std::string& L, const float** bias);
  const __half* up16(const std::vector<float>& v);
  const float* up32(const std::vector<float>& v);
  void neck(const std::string& p, const __half* x, __half* l0, __half* l1, __half* l2);
  void mlp3(const std::string& p, const __half* x, int64_t lda, int64_t za, int M, int batch, int out_dim, void* y, bool y_f32,
            int64_t ldy, int64_t zy, bool relu_last = false);
  // shared_q / shared_kv: 질의 / 키 · 값 입력이 B 개 모두 같으면 한 번만 투영하고 배치 간격 0 으로 읽음(결과 같음)
  void tattn(const std::string& p, const __half* q, int Nq, const __half* k, const __half* v, int Nk, int B, float* res, bool add_res,
             bool shared_q = false, bool shared_kv = false);

  void hypernet(const __half* q16, int B, int m0, __half* hyper);

  NetOpts o_;
  int IMG_ = 1008, G_ = 72, N_ = 5184, S1_ = 144, S0_ = 288;  // 입력 · 격자 · 토큰 · 목 크기
  cudaStream_t s_;
  std::unique_ptr<pam::SafeTensors> st_;
  Arena wts_, work_;
  std::map<std::string, const void*> cache_;
  // 상수
  const __half *pos_ = nullptr, *pos01_ = nullptr, *img_pe_ = nullptr, *tok_ = nullptr, *no_mask_ = nullptr, *occ_ = nullptr;
  const __half* no_mem_ = nullptr;                          // 메모리 없는 사진에 더하는 임베딩 [256]
  std::vector<float> tok_host_, pt_g_, pt_pos_, pt_pad_;  // 디코더 토큰(호스트 [8,256]) · 점 위치 표 [2,128] · 양성 점 · 빈 점 임베딩
  const float *vcos_w_ = nullptr, *vsin_w_ = nullptr, *vcos_g_ = nullptr, *vsin_g_ = nullptr, *qcos_d_ = nullptr, *qsin_d_ = nullptr;
  const float *dec_init_ = nullptr, *box_init_ = nullptr;
  const float* geo0_ = nullptr;  // 기하 토큰 첫 값(사진과 무관): LN(final_proj(cls))
  std::vector<float> tok_emb_pos_;
  std::map<std::pair<int, int>, std::pair<ResizeTab, ResizeTab>> rtab_;  // 입력 크기 → 크기 바꿈 표  // 글 위치 임베딩 [32,1024]
  // 버퍼(검출)
  float *dlogits_ = nullptr, *dpres_ = nullptr, *dbox_ = nullptr;
  __half *dmembed_ = nullptr, *dinst_ = nullptr;
  float* denc_ = nullptr;  // 인코더 출력 [NP,5184,256] f32
  // 점 격자: 사진마다(첫 층 사진 토큰 f32 · 토큰 → 사진 키 · 값 · 사진 → 토큰 질의), 모델마다(위치의 투영 표 [5184,128])
  float* pt_x0_ = nullptr;
  __half *pt_k0_ = nullptr, *pt_v0_ = nullptr, *pt_q0_ = nullptr, *pt_tk1_ = nullptr, *pt_tq1_ = nullptr, *pt_tkf_ = nullptr;
  bool pt_tab_ = false;
  float *dec_masks_ = nullptr, *dec_iou_ = nullptr, *dec_obj_ = nullptr, *dec_ptr_ = nullptr;
};

// 호스트 사인 위치(정규화, (y, x) 순서) [H*W, 2F]
std::vector<float> sine_pos(int H, int W, int F);

}  // namespace sam3
