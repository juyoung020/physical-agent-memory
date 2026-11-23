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

pam_model* pam_open(const char* kind, const char* dir, const pam_opts* opts, char* err, size_t errlen);
void pam_close(pam_model*);
const char* pam_last_error(pam_model*);
int pam_dim(pam_model*);
int pam_embed_images(pam_model*, int n, const uint8_t* const* rgb, const int* w, const int* h, float* out, int dim);
int pam_embed_texts(pam_model*, int n, const char* const* texts, float* out, int dim);
int pam_segment(pam_model*, const uint8_t* rgb, int w, int h, int n_prompts, const char* const* prompts, float thr, int track,
                pam_instance** out, int* n_out);
void pam_free_masks(pam_instance*, int n);
int pam_depth_mv(pam_model*, int n, const uint8_t* const* rgb, int w, int h, const float* K, const float* T_wc, float* out_depth,
                 float* out_conf);
typedef struct {
  int nv, nf;
  float* verts;     /* [nv*3] 물체 틀 */
  int* faces;       /* [nf*3] */
  float* vert_conf; /* [nv] 0..1, NULL 가능 */
  float* vert_rgb;  /* [nv*3] 0..1, NULL 가능 */
  float T_cam_obj[16];
  float scale;
} pam_mesh;
int pam_object_mesh(pam_model*, const uint8_t* rgb, int w, int h, const uint8_t* mask, const float* K, pam_mesh* out);
void pam_free_mesh(pam_mesh*);
#ifdef __cplusplus
}
#endif
