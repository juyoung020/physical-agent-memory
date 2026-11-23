/* pam-infer C ABI — Rust(pam-infer-sys)가 부르는 유일한 경계. API.md §7 */
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct pam_model pam_model;
typedef struct {
  int device;
  size_t mem_limit_mb;
  int fp16;
  const char* cache_dir;
} pam_opts;
typedef struct {
  int prompt;
  float score;
  int x0, y0, x1, y1;
  int track_id;
  uint8_t* mask;
} pam_instance;

typedef struct pam_frame pam_frame;
pam_frame* pam_frame_jpeg(const uint8_t* jpg, size_t n, char* err, size_t errlen);
int pam_frame_size(pam_frame*, int* w, int* h);
void pam_frame_free(pam_frame*);
typedef struct {
  int launches;
  long long h2d, d2h;
  float gpu_ms, wall_ms;
} pam_prof;

pam_model* pam_open(const char* kind, const char* dir, const pam_opts* opts, char* err, size_t errlen);
void pam_close(pam_model*);
const char* pam_last_error(pam_model*);
int pam_dim(pam_model*);
int pam_embed_images(pam_model*, int n, const uint8_t* const* rgb, const int* w, const int* h, float* out, int dim);
int pam_embed_texts(pam_model*, int n, const char* const* texts, float* out, int dim);
/* 토큰 id 로 글 벡터(토큰화는 부르는 쪽, 예 Rust tokenizers): ids[n*ctx] */
int pam_embed_token_ids(pam_model*, int n, const int32_t* ids, int ctx, float* out, int dim);
int pam_segment(pam_model*, const uint8_t* rgb, int w, int h, int n_prompts, const char* const* prompts, float thr, int track,
                pam_instance** out, int* n_out);
void pam_free_masks(pam_instance*, int n);
int pam_depth_mv(pam_model*, int n, const uint8_t* const* rgb, int w, int h, const float* K, const float* T_wc, float* out_depth,
                 float* out_conf);
int pam_segment_frame(pam_model*, pam_frame*, int n_prompts, const char* const* prompts, float thr, int track, pam_instance** out,
                      int* n_out);
int pam_embed_boxes(pam_model*, pam_frame*, int n, const int* boxes_xyxy, int use_masks, float* out, int dim);
int pam_depth_frames(pam_model*, int n, pam_frame* const* frames, const float* K, const float* T_wc, float* out_depth, float* out_conf);
/* v2.4 스트리밍 깊이(DA3 여러 시점, kind "da3mv"): 매 프레임 = 현재 사진 + 모델 안 키프레임 링에서 고른 k-1 장.
 * 키프레임 고르기 · 인코딩 캐시 · 미터 크기는 모델 안. K[9], T_wc[16](OpenCV 카메라 → 세계, 행 우선)은 현재 사진의 것.
 * out_depth[h*w](미터) · out_conf 는 NULL 가능(결과는 장치에 남음). info 는 NULL 가능 */
typedef struct { float scale, gpu_ms, wall_ms; int views, keyframe, ring; } pam_depth_step_info;
int pam_depth_step(pam_model*, const uint8_t* rgb, int w, int h, const float* K, const float* T_wc, int k, float* out_depth, float* out_conf,
                   pam_depth_step_info* info);
int pam_depth_step_frame(pam_model*, pam_frame*, const float* K, const float* T_wc, int k, float* out_depth, float* out_conf,
                         pam_depth_step_info* info);
int pam_depth_reset(pam_model*);   /* 키프레임 링 비우기 */
/* v2.5 스트리밍 설정: 새 키프레임 기준(거리 m · 광축 각 °) · 시점 고르기(최소 기선 m · 최대 거리 m · 최대 각 °). 0 이하 = 모델 기본 */
typedef struct { float kf_min_dist, kf_min_angle_deg, min_baseline, max_dist, max_angle_deg; } pam_depth_stream_opts;
int pam_depth_config(pam_model*, const pam_depth_stream_opts* opts);
/* v2.6: 장치 문맥이 멀쩡하면 1. sticky CUDA 오류(illegal address 등) 뒤에는 0 이고 모든 함수가 -10 → 프로세스를 다시 띄울 것 */
int pam_device_ok(void);
int pam_last_prof(pam_model*, pam_prof* out);
typedef struct {
  int nv, nf;
  float* verts;     /* [nv*3] 물체 틀 */
  int* faces;       /* [nf*3] */
  float* vert_conf; /* [nv] 0..1, NULL 가능 */
  float* vert_rgb;  /* [nv*3] 0..1, NULL 가능 */
  float T_cam_obj[16];
  float scale;
  uint8_t* face_label; /* [nf] 1 = 관측(측정) 면, 0 = 추정 면, NULL 가능 (v2.3) */
} pam_mesh;
/* v2.3: depth = 사진 크기 미터 깊이(OpenCV 카메라 z, 0 = 무효, NULL 가능 — 점 지도 조건 · 미터 크기에 씀), K[9] */
int pam_object_mesh(pam_model*, const uint8_t* rgb, int w, int h, const uint8_t* mask, const float* depth, const float* K, pam_mesh* out);
void pam_free_mesh(pam_mesh*);
#ifdef __cplusplus
}
#endif
