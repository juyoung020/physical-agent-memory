/* mapstereo: 지도용 여러 시점 스테레오(원해상도 평면 쓸기, 9×9 ZNCC, 좌우 · 이웃 일관성) C ABI.
 * core(pam_infer.h) 와 같은 방식: 불투명 핸들, 0 = 성공 · 음수 = 실패(mst_last_error), 메모리는 열 때 core 풀에서 모두 잡고
 * 프레임 중 할당 없음, 프레임 일은 CUDA 그래프 하나. 결과 깊이는 장치에 남고 호스트로는 작은 짝 목록만 내린다.
 *
 * 좌표 규칙(OpenCV): 카메라 x 오른쪽 · y 아래 · z 앞, 화소 (u, v) 의 중심이 정수 좌표. T_wc = 카메라 → 세계(행 우선 4×4).
 * 왜곡 = OpenCV k1 k2 p1 p2 k3(사진 대각 반지름 1.5 배 밖은 그 반지름 값에서 비례로 늘림, kin::Intr 와 같음).
 */
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mst_ctx mst_ctx;

typedef struct {
  float fx, fy, cx, cy;
  float dist[5];
} mst_intr;

typedef struct {
  /* 깊이 평면: 카메라 z = zmin..zmax, 역깊이 같은 간격 n_depth 장 */
  float zmin, zmax;
  int n_depth;
  /* 높이 평면: 세계 z = desk_z + (0..hmax), 같은 간격 n_height 장(0 = 끔) */
  float desk_z, hmax;
  int n_height;
  /* 시점마다 받아들일 NCC · 둘째 후보와의 차 */
  float ncc_min, margin_min;
  /* 이웃 고르기: 기선 bmin..bmax m, 광축 사이 각 max_angle_deg 안, 최대 max_views 장 */
  float bmin, bmax, max_angle_deg;
  int max_views;
  /* 이웃 일관성: 깊이가 rel_tol 안에서 맞는 시점이 min_views 장 이상 */
  int min_views;
  float rel_tol;
  /* 좌우(기하) 일관성: 이웃의 자기 스테레오 깊이로 되돌려 투영한 차(화소, 상대 깊이) */
  float geo_px, geo_rel;
  /* 키프레임: 링의 모든 키와 이만큼 떨어지면 넣음 */
  float kf_dist, kf_angle_deg;
  /* 낮은 결(참조 9×9 표준편차, 0..255 회색) 버림 */
  float min_std;
} mst_opts;

typedef struct {
  int views;      /* 쓴 이웃 수 */
  int n_valid;    /* 받아들인 화소 */
  int n_pairs;    /* 내린 짝 수 */
  int keyframe;   /* 이 장면을 키로 넣었는지 */
  int ring;       /* 링 안 키 수 */
  int launches;   /* 커널 수(그래프 안) */
  long long h2d, d2h;
  float gpu_ms, wall_ms;
} mst_info;

void mst_default_opts(mst_opts* o);

/* w×h 사진, 키 링 ring 장. stream = 돌릴 cudaStream_t(NULL = 자기 스트림). 깊이 일꾼과 같은 스트림을 주면 그 순서에 이어 돎 */
mst_ctx* mst_open(int w, int h, int ring, void* stream, char* err, size_t errlen);
void mst_close(mst_ctx*);
const char* mst_last_error(mst_ctx*);
int mst_reset(mst_ctx*);

/* 한 장면: 사진(호스트 RGB u8 또는 장치 RGB u8 [h][w][3], 하나만), 내부 · 자세.
 * zref = 맞출 깊이(DA3 등, 미터, 0 = 무효; zref_dev 면 장치 포인터 — 복사 없음), NULL 가능.
 * 짝: 스테레오 깊이 · zref 가 둘 다 있고 zref 가 ±smooth 화소 이웃과 smooth_tol 안에서 매끈한 화소를 pair_stride 간격으로
 *     pairs[4 * k] = (u, v, 스테레오 깊이, zref) 로 최대 max_pairs 개. */
int mst_step(mst_ctx*, const uint8_t* rgb_host, const void* rgb_dev, const mst_intr* intr, const float* T_wc, const mst_opts* o,
             const float* zref, int zref_dev, float smooth_tol, int pair_stride, float* pairs, int max_pairs, mst_info* info);

/* 마지막 스테레오 깊이 · 믿음(장치 [h*w], 0 = 없음) */
const float* mst_depth_dev(mst_ctx*);
const float* mst_conf_dev(mst_ctx*);
/* 확인용: 마지막 깊이 · 믿음을 호스트로(NULL 가능) */
int mst_download(mst_ctx*, float* depth, float* conf);

#ifdef __cplusplus
}
#endif
