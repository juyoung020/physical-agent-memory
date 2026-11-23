/* DA3 여러 시점 · 자세 조건 미터 깊이(C ABI). 모든 함수는 0 = 성공, 음수 = 실패(da3mv_last_error). */
#ifndef DA3MV_H
#define DA3MV_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct da3mv da3mv;

typedef struct {
  int max_views;   /* 한 번에 넣을 최대 장 수(기본 8) */
  int slots;       /* 키프레임 링버퍼 칸 수(기본 16) */
  int scale_mode;  /* 0 = 신경망 카메라 ↔ 입력 자세 Umeyama 크기(기본), 1 = 입력 자세 중앙 거리 */
  int no_graph;    /* 1 이면 CUDA 그래프 끔(디버그) */
  int proc_res;    /* 처리 긴 변(기본 504 = 공식). 640 이면 640×480 을 644×490 으로 */
  int no_pose;     /* 1 이면 자세 조건 없이(신경망이 카메라를 스스로 추정), 크기는 같은 방식으로 입력 자세에 맞춤 */
} da3mv_opts;

typedef struct {
  float scale;          /* 원시 깊이에 곱한 값 */
  float scale_umeyama;  /* -1 = 계산 못 함 */
  float scale_median;
  float gpu_ms, wall_ms;
  int launches;         /* 호스트가 낸 launch · 복사 수(그래프 하나 = 1) */
} da3mv_info;

/* dir: config.json + model.safetensors(DA3-LARGE 또는 DA3-GIANT). 입력 사진 크기 w × h(모두 같음) */
da3mv* da3mv_open(const char* dir, int w, int h, const da3mv_opts* opts, char* err, size_t errlen);
void da3mv_close(da3mv*);
const char* da3mv_last_error(da3mv*);
size_t da3mv_device_bytes(da3mv*);   /* 가중치 + 작업 버퍼(프로세스 기본 풀 cudaMallocAsync) */
size_t da3mv_weight_bytes(da3mv*);   /* 그중 상주 가중치(행렬 fp16, bias · LN fp32) */

/* 키프레임 넣기: 호스트 RGB u8 [h][w][3] 또는 장치 RGB u8(pitch 바이트) → 링버퍼 칸 slot(전처리 결과만 장치에 남음) */
int da3mv_put(da3mv*, int slot, const uint8_t* rgb);
int da3mv_put_device(da3mv*, int slot, const uint8_t* rgb_dev, size_t pitch);

/* n 시점 추론. K[n][9] 행 우선(fx 0 cx / 0 fy cy / 0 0 1, 입력 화소), T_wc[n][16] 행 우선(OpenCV 카메라 → 세계, 미터).
 * 결과는 장치에 남는다: da3mv_depth_dev / da3mv_conf_dev([n][h][w] f32, 광축 거리 m · 신뢰도 ≥ 1).
 * out_depth · out_conf 가 NULL 이 아니면 호스트로도 내린다. */
int da3mv_run(da3mv*, int n, const int* slots, const float* K, const float* T_wc, float* out_depth, float* out_conf,
              da3mv_info* info);
const float* da3mv_depth_dev(da3mv*);
const float* da3mv_conf_dev(da3mv*);
/* 마지막 run 의 세계 점 지도 [n][h][w][3](장치). out 이 NULL 이 아니면 호스트로도 */
const float* da3mv_points(da3mv*, int n, float* out);

/* 키프레임 고르기(호스트 계산, 모델 없이): 후보 n 개 T_wc[n][16] 와 관절 속도 speed[n](rad/s, NULL 가능)에서 대상 target 을
 * 첫째로 넣고 최대 k 장을 카메라 중심 최원점 표집으로 고른다. 고른 것끼리 기선 ≥ min_baseline, 대상과 거리 ≤ max_dist,
 * 광축 각 ≤ max_angle_deg, 속도 ≤ max_speed. out_idx[k] 에 후보 번호, 돌려주는 값 = 고른 수(음수 = 인자 오류).
 * 물체 높이 보강처럼 시차가 필요하면 min_baseline 을 키운다(기본 0.05 m). */
typedef struct {
  float min_baseline;   /* m, 기본 0.05 */
  float max_dist;       /* m, 기본 0.25 */
  float max_angle_deg;  /* 기본 40 */
  float max_speed;      /* rad/s, 0 이하 = 제한 없음 */
} da3mv_select_opts;
int da3mv_select_views(int n, const float* T_wc, const float* speed, int target, int k, const da3mv_select_opts* opts,
                       int* out_idx);

/* ---- 스트리밍(실시간 지도): 매 프레임 = 현재 사진 + 내부 키프레임 링(칸 수 = opts.slots)에서 고른 K-1 장.
 * 키프레임은 시점별 앞 블록(교차 시점 전) 출력을 캐시해 다시 인코딩하지 않고, 현재 사진만 인코딩한다.
 * 현재 사진이 링의 모든 키프레임과 kf_min_dist 이상 떨어졌거나 광축 각이 kf_min_angle_deg 이상이면 새 키프레임(가장 오래된 칸 교체).
 * 미터 크기 = 신경망 카메라 ↔ 입력 자세 Umeyama(시점 2 장 이상), 1 장이면 마지막 크기. */
typedef struct {
  float kf_min_dist;       /* m, 기본 0.02 */
  float kf_min_angle_deg;  /* 기본 8 */
  da3mv_select_opts sel;   /* 키프레임 고르기(기본 min_baseline 0.01, max_dist 0.25, 40°) */
} da3mv_stream_opts;
typedef struct {
  da3mv_info run;
  int views;     /* 쓴 시점 수(현재 포함) */
  int keyframe;  /* 새 키프레임으로 넣은 칸, -1 = 아님 */
  int ring;      /* 링의 키프레임 수(이번 것 넣기 전) */
} da3mv_step_info;
int da3mv_stream_config(da3mv*, const da3mv_stream_opts* opts);  /* NULL = 기본 */
int da3mv_stream_reset(da3mv*);
/* 현재 사진: 호스트 rgb[h][w][3] 또는(rgb == NULL) 장치 rgb_dev(pitch 바이트). K[9], T_wc[16] 은 이 사진의 것.
 * k = 최대 시점 수(현재 포함, ≤ max_views). 결과(현재 사진 한 장)는 장치 da3mv_depth_dev / da3mv_conf_dev [h][w],
 * da3mv_points(m, 1, ...) 로 세계 점. out_depth · out_conf 가 NULL 이 아니면 호스트로도. */
int da3mv_step(da3mv*, const uint8_t* rgb, const uint8_t* rgb_dev, size_t pitch, const float* K, const float* T_wc, int k,
               float* out_depth, float* out_conf, da3mv_step_info* info);

/* 한 번에: 호스트 사진 n 장을 칸 0..n-1 에 넣고 run */
int da3mv_infer(da3mv*, int n, const uint8_t* const* rgb, const float* K, const float* T_wc, float* out_depth,
                float* out_conf, da3mv_info* info);

#ifdef __cplusplus
}
#endif
#endif
