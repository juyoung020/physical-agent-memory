/* SAM 3 C ABI(pam-infer sam3): 글 프롬프트 분할(여러 프롬프트 한 번에) + 키프레임 사이 추적.
 * 모든 함수: 0 = 성공, 음수 = 실패(sam3_error). 한 ctx 를 여러 스레드가 동시에 부르지 않음. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct sam3_ctx sam3_ctx;

typedef struct {
  int max_prompts; /* 검출기 한 번에 도는 프롬프트 수(Rust 기본 4, 프롬프트가 더 많으면 나눠 돎). 0 = 글 프롬프트 없음(등뼈 특징 → 점 격자만) */
  int max_objs;    /* 추적기 한 번에 도는 물체 수(기본 6) */
  int tracker;     /* 1 = 검출 결과로 추적기 씨앗(기본), 0 = 검출만 */
  int max_tracks;  /* 동시에 추적하는 물체 수 상한(기본 16) */
  int mem_frames;  /* 추적 메모리 프레임 수(기본 7 = 모델 그대로, 3 이면 추적 단계가 약 2배 빠름) */
  int img;         /* 입력 크기: 0 · 1008 = 공식(기본). 672 = 빠른 검출 전용(추적기 꺼짐, 공식과 차이 큼 — BENCH.md) */
  int f16_accum;   /* 1 = GEMM F16 누산(백본 ≈ 20% 빠름, 공식과 차이 커짐 — BENCH.md). 기본 0 */
  size_t work_mb;  /* 신경망 작업 판 MB(0 = 자동, 기본 설정 600) */
} sam3_opts;

typedef struct {
  int prompt;       /* prompts[] 의 번호(추적 결과도 처음 검출한 프롬프트 번호) */
  float score;      /* sigmoid(로짓)·sigmoid(존재). 추적 결과는 마지막 키프레임 검출 점수 */
  float box[4];     /* 모델 상자 xyxy(화소, 검출일 때) */
  int x0, y0, x1, y1; /* 마스크를 감싸는 상자(화소, 반열림) */
  int track_id;     /* 추적기 물체 번호(추적기 끄면 -1) */
  uint8_t* mask;    /* (x1-x0)*(y1-y0) 이진(0/1), 행 우선 */
} sam3_instance;

/* dir = 모델 폴더(model.safetensors · vocab.json · merges.txt). opts 는 NULL 가능 */
sam3_ctx* sam3_open(const char* dir, const sam3_opts* opts, char* err, size_t errlen);
void sam3_close(sam3_ctx*);
const char* sam3_error(sam3_ctx*);

/* 키프레임: 전체 검출(+ 추적기 짝 · 씨앗). rgb = 호스트 RGB u8 HWC */
int sam3_segment(sam3_ctx*, const uint8_t* rgb, int w, int h, int n_prompts, const char* const* prompts, float thr, sam3_instance** out,
                 int* n_out);
/* 키프레임 사이: 추적만(보이는 물체만 돌려줌) */
int sam3_track(sam3_ctx*, const uint8_t* rgb, int w, int h, sam3_instance** out, int* n_out);
/* 장치 RGB(HWC u8) 판: 복사 없이 */
int sam3_segment_dev(sam3_ctx*, const uint8_t* rgb_dev, int w, int h, int n_prompts, const char* const* prompts, float thr, int track,
                     sam3_instance** out, int* n_out);
void sam3_free(sam3_instance*, int n);
int sam3_reset_tracks(sam3_ctx*);
/* 마지막 호출 시간(ms): [비전, 글, 검출, 추적, 씨앗, 전체, 점 디코드, NMS · 마스크] (점 격자: 비전 = 특징 올리기 · 목, 검출 = 점 디코드 + NMS · 마스크) */
int sam3_timing(sam3_ctx*, float* ms8);
/* 이 ctx 가 잡은 GPU 메모리(바이트) */
size_t sam3_gpu_bytes(sam3_ctx*);
/* 프로세스 GPU 메모리 풀 상한(바이트, 기본 4 GB). sam3_open 앞에 부른다 */
void sam3_memory_limit(size_t bytes);
/* 등뼈 특징(호스트 f32 [72*72][1024], 래스터)에서 검출만: C-RADIOv4 sam3 머리 출력 등. w*h = 마스크를 낼 사진 크기 */
int sam3_segment_feat(sam3_ctx*, const float* feat, int w, int h, int n_prompts, const char* const* prompts, float thr, sam3_instance** out,
                      int* n_out);
/* SAM 3 자기 등뼈 출력(호스트 f32 [72*72][1024]): rgb = 호스트 RGB u8 HWC */
int sam3_trunk(sam3_ctx*, const uint8_t* rgb, int w, int h, float* feat);
/* 글 없이 모두 분할(공식 SAM1 과제 + SAM2AutomaticMaskGenerator 점 격자, 자르기 없음): 등뼈 특징(호스트 f32 [72*72][1024]) →
   점마다 다중 마스크 3 개 → 예측 IoU > pred_iou_thresh · 안정성 >= stability_thresh → 상자 NMS(box_nms_thresh). score = 예측 IoU */
// stop(없으면 null): 도는 동안 다른 스레드가 1 로 바꾸면 도중에 멈추고 1 을 돌려줌(결과 없음)
int sam3_everything(sam3_ctx*, const float* feat, int w, int h, int points_per_side, float pred_iou_thresh, float stability_thresh,
                    float box_nms_thresh, const uint8_t* stop, sam3_instance** out, int* n_out);

#ifdef __cplusplus
}
#endif
