// SAM 3 실행기: 글 프롬프트 검출(여러 프롬프트 한 번에) + 키프레임 사이 추적(SAM 3 추적기 메모리 경로).
#pragma once
#include <cstdlib>
#include <deque>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "model.hpp"
#include "pam/frame.hpp"
#include "pam/tensor.hpp"
#include "tokenizer.hpp"

namespace sam3 {

struct Instance {
  int prompt = -1;       // 프롬프트 번호(segment 에 넘긴 순서)
  float score = 0.f;     // 검출 점수 = sigmoid(로짓)·sigmoid(존재), 추적 중이면 마지막 검출 점수
  float box[4] = {0, 0, 0, 0};  // 모델 상자 xyxy(화소)
  int x0 = 0, y0 = 0, x1 = 0, y1 = 0;  // 마스크 감싸는 상자(화소, 반열림)
  int track_id = -1;     // 추적기를 켰을 때 물체 번호
  float obj_logit = 0.f; // 추적 단계의 물체 있음 로짓(>0 = 보임)
  std::vector<uint8_t> full_mask;  // 프레임 크기 이진(0/1)
};

// 점 격자 자동 마스크(SAM 2 SAM2AutomaticMaskGenerator 기본값, 자르기 없음): SAM1 과제(점 · 상자 → 추적기 마스크 디코더)
struct AmgOpts {
  int points_per_side = 32;        // 사진 위 점 격자 한 변
  float pred_iou_thresh = 0.8f;    // 예측 IoU(시그모이드 뒤) 문턱
  float stability_thresh = 0.95f;  // 안정성 = (로짓 > +1 화소) / (로짓 > −1 화소)
  float stability_offset = 1.f;
  float box_nms_thresh = 0.7f;     // 상자 NMS(IoU 가 이보다 크면 뺌)
};

struct Timing {
  float vision_ms = 0, text_ms = 0, detect_ms = 0, track_ms = 0, seed_ms = 0, total_ms = 0;
  float memattn_ms = 0, memenc_ms = 0;  // 추적 단계 안: 메모리 주의 + 마스크 디코더, 메모리 인코더(GPU)
  float decode_ms = 0, nms_ms = 0;      // 점 격자 안: 점 디코드(판정 포함), NMS + 남은 마스크 다시 디코드 · 사진 크기 마스크
};

class Sam3 {
 public:
  struct Options {
    int max_prompts = 4;     // 검출기 한 번에(메모리 ↔ 속도)
    int max_objs = 8;        // 추적기 한 번에
    bool tracker = true;     // 검출 결과로 추적기 씨앗 심기
    int max_tracks = 16;
    int num_maskmem = 7;     // 메모리 프레임 수(조건 + 최근 num_maskmem-1). 작게 하면 추적이 빨라짐(모델 기본 7)
    int max_ptrs = 16;       // 물체 포인터 시간 창
    float assoc_iou = 0.5f;  // 키프레임 검출 ↔ 추적 짝(288 마스크 IoU)
    int keep_alive = 1;      // 짝 없는 키프레임을 몇 번까지 버팀
    size_t work_mb = 0;      // 신경망 작업 판(0 = 자동)
    int img = 1008;          // 입력 크기(1008 = 공식; 672 = 빠른 검출 전용 선택, 추적기 꺼짐 — BENCH.md 표)
    bool f16_accum = false;  // GEMM F16 누산(빠름, 공식과 차이 커짐 — BENCH.md 표)
  };
  Sam3(const std::string& dir, const Options& o);
  ~Sam3();

  // track = false: 전체 검출(+ 추적기 씨앗 · 짝). true: 추적만(프롬프트 무시)
  void segment(pam::Frame& f, const std::vector<const char*>& prompts, float thr, bool track, std::vector<Instance>& out);
  // 장치 RGB(HWC u8) 직접
  void segment_rgb(const uint8_t* rgb_dev, int w, int h, const std::vector<const char*>& prompts, float thr, bool track,
                   std::vector<Instance>& out);
  // 등뼈 특징(호스트 f32 [72·72][1024], 래스터 순서)에서 검출만: 사진 대신 다른 등뼈(C-RADIOv4 sam3 머리)의 출력을 넣는 자리.
  // w · h = 마스크를 낼 사진 크기(특징은 사진을 정사각으로 늘린 판의 격자)
  void segment_feat(const float* feat, int w, int h, const std::vector<const char*>& prompts, float thr, std::vector<Instance>& out);
  // SAM 3 자기 등뼈 출력(호스트 f32 [72·72][1024]): segment_feat 에 넣으면 segment_rgb 와 같아야 함
  void trunk(const uint8_t* rgb_dev, int w, int h, float* feat);
  // 글 없이 모두 분할(공식 SAM1 과제 + 점 격자 자동 마스크): 등뼈 특징(호스트 또는 장치 f32 [72·72][1024]) → 추적기 목 →
  // 점마다 마스크 디코더 다중 마스크 3 개 → 예측 IoU · 안정성 문턱 → 상자 NMS. score = 예측 IoU, prompt = 0
  // stop(없으면 null): 도는 동안 다른 스레드가 1 로 바꾸면 점 묶음 사이에서 멈추고 false
  bool everything(const float* feat, int w, int h, const AmgOpts& a, std::vector<Instance>& out, const volatile uint8_t* stop = nullptr);
  // 추적기만(일치 확인용): 288 이진 마스크로 씨앗 · 한 프레임 전파(288 로짓)
  void track_seed(const uint8_t* rgb_dev, int w, int h, const std::vector<std::vector<float>>& masks288, std::vector<int>& ids);
  void track_step(const uint8_t* rgb_dev, int w, int h, std::vector<std::vector<float>>& logits288, std::vector<float>& obj);
  void reset_tracks();

  const Timing& timing() const { return tm_; }
  size_t gpu_bytes() const;
  size_t runtime_bytes() const { return arena_.cap(); }
  Net& net() { return *net_; }
  int num_tracks() const { return int(tracks_.size()); }

 private:
  struct Mem {
    int frame = 0;
    int slot = -1;  // 장치 메모리 칸(-1 = 포인터만 남음)
    std::vector<float> ptr;
  };
  struct Track {
    int id = 0, prompt = -1;
    std::string prompt_name;
    float score = 0.f;
    std::vector<Mem> cond;
    std::deque<Mem> noncond;
    std::vector<uint8_t> last288;
    int miss = 0;
  };
  struct TextE {
    __half* feat;
    int nvalid;
  };
  void ensure_text(const std::vector<const char*>& prompts);
  void fill_prompts(const std::vector<const TextE*>& te);
  void detect(const std::vector<const char*>& prompts, float thr, int W, int H, std::vector<Instance>& out, std::vector<uint8_t>& mask288);
  void seed(const std::vector<int>& tidx, const float* m288_dev);  // 이 프레임의 조건 메모리
  void propagate(int W, int H, std::vector<Instance>* out, std::vector<std::vector<float>>* logits, std::vector<float>* objs);
  void run_vision(const uint8_t* rgb, int w, int h, bool det, bool trk);
  void warmup();
  int alloc_slot();
  void free_slot(int s);
  void finish_instances(int W, int H, std::vector<Instance>& out, const float* lr_dev, int n, int side = 288);

  Options o_;
  pam::Stream st_;
  std::unique_ptr<Net> net_;
  std::unique_ptr<Tokenizer> tok_;
  Arena arena_;  // 글 특징 · 메모리 칸 · 실행 버퍼
  std::map<std::string, TextE> text_;
  int text_cap_ = 512, text_used_ = 0;
  __half* text_pool_ = nullptr;
  // 추적기
  std::vector<Track> tracks_;
  int next_id_ = 1, frame_ = 0;
  __half* slots_ = nullptr;
  std::vector<int> free_slots_;
  __half* posT_ = nullptr;     // [7][5184,64] 공간 + 시간 위치
  // 실행 버퍼
  uint8_t* rgb_ = nullptr;
  size_t rgb_cap_ = 0;
  __half *tbuf_ = nullptr, *tbias_ = nullptr, *geo_ = nullptr;  // 프롬프트 [NP,kP,256] · 가림 · 기하 토큰 [256]
  float* tvalid_ = nullptr;
  float *lr_ = nullptr, *m1008_ = nullptr, *m1152_ = nullptr;
  uint8_t* mout_ = nullptr;
  float* bin_ = nullptr;
  int* idx_ = nullptr;
  __half *rows_ = nullptr, *mem_in_ = nullptr, *mpos_in_ = nullptr, *pix_ = nullptr, *dense_ = nullptr, *mem_out_ = nullptr;
  int max_out_ = 256;  // 한 장 최대 마스크 수(lr_ 크기)
  Timing tm_;
  int* noobj_d_ = nullptr;
  __half *grid_tok_ = nullptr, *amg_emb_ = nullptr;  // 격자 점 디코더 토큰 [kAmgPts,8,256] · SAM1 과제 사진 임베딩 [5184,256]
  int grid_side_ = 0;                                // grid_tok_ 를 만든 격자 한 변
  static constexpr int kAmgSide = 64, kAmgPts = kAmgSide * kAmgSide;
  cudaEvent_t pace_[2] = {};  // 점 묶음 끝(멈출 수 있을 때: GPU 앞에 묶음 둘까지만 올려 둠)
  __half* ptok_ = nullptr;   // 이번 묶음의 점 토큰 [max_objs,8,256]
  int* pt_sel_ = nullptr;    // 묶음 안 IoU 문턱을 넘은 점 [max_objs + 1]
  int* pt_st_ = nullptr;     // 이번 묶음의 후보 판정 [max_objs, 4, 6]
  int* amg_st_ = nullptr;    // 모든 점의 후보 판정 [kAmgPts, 4, 6]
  float* amg_iou_ = nullptr; // 모든 점의 예측 IoU 로짓 [kAmgPts, 4]
  float* feat_ = nullptr;  // 등뼈 특징 [5184,1024] f32(segment_feat 입력 · trunk 출력)
  // 프레임 일 CUDA 그래프(열쇠 = 단계 + 모양). 같은 열쇠 세 번째부터는 띄우기만
  std::map<std::string, pam::Graph> graphs_;
  std::map<std::string, int> gcalls_;
  template <class F>
  void G(const std::string& key, F&& work) {
    static const bool off = getenv("SAM3_NOGRAPH") != nullptr;
    if (off) {
      work();
      return;
    }
    if (++gcalls_[key] > 2) count_launch();
    graphs_[key].run(key, st_, work);
  }
};

}  // namespace sam3
