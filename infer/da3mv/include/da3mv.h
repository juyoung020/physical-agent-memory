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
size_t da3mv_device_bytes(da3mv*);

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

/* 한 번에: 호스트 사진 n 장을 칸 0..n-1 에 넣고 run */
int da3mv_infer(da3mv*, int n, const uint8_t* const* rgb, const float* K, const float* T_wc, float* out_depth,
                float* out_conf, da3mv_info* info);

#ifdef __cplusplus
}
#endif
#endif
