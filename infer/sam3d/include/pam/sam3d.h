/* pam-sam3d C ABI — 닫힌 물체 메쉬의 기하 단계(미터 맞춤 · 여러 시점 다듬기 · 집게 접촉 · 물리용 출력).
 * 메쉬 생성(사진 + 마스크 → 메쉬)은 core 의 pam_object_mesh(kind "sam3d").
 * 좌표: 물체 틀(미터, 맞춤 뒤). 카메라 틀은 OpenCV(x 오른쪽, y 아래, z 앞). 행렬은 4×4 행 우선.
 * 돌려주는 int: 0 = 성공, 음수 = 실패(pam_s3d_last_error). 출력 배열은 malloc, pam_s3d_free_mesh 로 푼다. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* 꼭짓점 표지 */
enum { PAM_S3D_INFERRED = 0, PAM_S3D_MEASURED = 1, PAM_S3D_CONTACT = 2 };

typedef struct {
  int nv, nf;
  float* verts;    /* [nv*3] */
  int* faces;      /* [nf*3], 바깥을 보는 반시계 */
  uint8_t* vlabel; /* [nv] PAM_S3D_*, NULL 가능 */
  uint8_t* flabel; /* [nf] 세 꼭짓점이 모두 MEASURED|CONTACT 이면 MEASURED, NULL 가능 */
} pam_s3d_mesh;

const char* pam_s3d_last_error(void);
void pam_s3d_free_mesh(pam_s3d_mesh*);
void pam_s3d_free_meshes(pam_s3d_mesh*, int n);

/* 깊이(미터, h*w) + 마스크(h*w, 0 이 아니면 물체, NULL 이면 전부) + K[9] → 카메라 틀 점 out[n*3](malloc). stride 로 솎음 */
int pam_s3d_depth_points(const float* depth, const uint8_t* mask, int w, int h, const float* K, int stride, float** out, int* n);

/* 닫힌(물 새지 않는) 메쉬로 다시 짬: 표면을 res³ 격자에 넣고 바깥을 채워 안을 만든 뒤 사면체 행진 + 원래 면에 붙임 */
int pam_s3d_watertight(const pam_s3d_mesh* in, int res, pam_s3d_mesh* out);
/* QEM 간소화(닫힘 유지): 면 target_faces 개 이하 */
int pam_s3d_simplify(const pam_s3d_mesh* in, int target_faces, pam_s3d_mesh* out);
/* 볼록 분해(복셀 기반 재귀 자르기): 최대 max_hulls 개, 볼록 껍질마다 꼭짓점 max_verts 개 이하. out = malloc 배열 */
int pam_s3d_convex_decomp(const pam_s3d_mesh* in, int res, int max_hulls, int max_verts, float concavity,
                          pam_s3d_mesh** out, int* n_out);

/* 미터 맞춤: 메쉬(물체 틀, 모델 단위)의 보이는 부분을 관측 점(카메라 틀, DA3 + FK)에 강체 + 크기로 맞춤(ICP + Umeyama, 다듬은 짝).
 * T_cam_obj[16] · scale: 들어올 때 초기값(모델 출력), 나갈 때 결과. x_cam = R·(scale·x_obj) + t.
 * K[9], w, h: 보이는 꼭짓점 고르기용. fix_scale = 1 이면 크기는 고정. */
typedef struct {
  float rms;        /* 짝 지은 점 거리 제곱 평균의 제곱근(m) */
  float median;     /* 중앙값(m) */
  float inlier;     /* 짝 지은 비율 */
  int iters;
} pam_s3d_fit;
int pam_s3d_align(const pam_s3d_mesh* m, const float* pts_cam, int n, const float* K, int w, int h, int fix_scale,
                  float* T_cam_obj, float* scale, pam_s3d_fit* fit);

/* 메쉬를 미터 물체 틀로 굽기: v ← scale·v (자세는 T 에 남음) */
int pam_s3d_bake_scale(pam_s3d_mesh* m, float scale);

/* 여러 시점 다듬기: 시점마다 깊이(미터, h*w) · 마스크(NULL 가능) · K · T_cam_obj(물체 틀 미터 → 카메라, 강체).
 * 생성 메쉬의 부호 거리와 관측 깊이 TSDF(마스크 밖 빈 공간 깎기 포함)를 res 격자에서 섞어 다시 짠 닫힌 메쉬를 out 에.
 * 관측이 닿은 꼭짓점은 MEASURED, 나머지는 생성 그대로 INFERRED. trunc(m) 0 이면 격자 3 칸. 결과는 촘촘하니 pam_s3d_simplify 로 줄여 씀 */
typedef struct {
  const float* depth;
  const uint8_t* mask;
  int w, h;
  float K[9];
  float T_cam_obj[16];
} pam_s3d_view;
typedef struct {
  int n_measured;   /* MEASURED 꼭짓점 수 */
  int nv;           /* 결과 꼭짓점 수 */
} pam_s3d_view_report;
int pam_s3d_refine_views(const pam_s3d_mesh* in, int n_views, const pam_s3d_view* views, int res, float trunc, pam_s3d_mesh* out,
                         pam_s3d_view_report* rep);

/* 집게 접촉: 두 턱 접촉점(물체 틀) + 잰 벌림 폭 → 닫는 축을 따라 두께를 폭에 맞춤(축 방향 크기 바꿈). 제자리 수정 */
typedef struct {
  float p1[3], p2[3];
  float width;      /* m */
} pam_s3d_contact;
typedef struct {
  float before, after;  /* 축을 따라 잰 두께(m), 첫 접촉 */
  float s;              /* 곱한 축 크기 비(마지막 접촉) */
} pam_s3d_contact_report;
int pam_s3d_refine_contact(pam_s3d_mesh* m, int n, const pam_s3d_contact* c, pam_s3d_contact_report* rep);

/* ---------- 생성(SAM 3D Objects, 직접 CUDA) ---------- */
typedef struct pam_s3d_gen pam_s3d_gen;
typedef struct {
  int ss_steps;        /* 희소 구조 shortcut 단계(0 = 기본 4) */
  int slat_steps;      /* 구조 잠재 단계(0 = 기본 12) */
  float ss_cfg;        /* 0 = CFG 없음 */
  float slat_cfg;
  int resident;        /* 1 = 가중치 장치 상주(약 4.2 GB), 0 = 핀 메모리에서 블록마다 흘려 보냄 */
  size_t mem_limit_mb; /* 장치 메모리 풀 상한(0 = 3000) */
  unsigned long long seed;
} pam_s3d_gen_opts;
/* weights = models/sam3d/sam3d.safetensors. opts NULL 이면 기본 */
pam_s3d_gen* pam_s3d_open(const char* weights, const pam_s3d_gen_opts* opts, char* err, size_t errlen);
void pam_s3d_close(pam_s3d_gen*);
/* 사진(RGB u8 h*w*3) + 물체 마스크(h*w, 0/1) + 깊이(미터 h*w, 0 = 무효) + K[9] → 닫힌 메쉬(물체 틀, 긴 변 약 1)
 * T_cam_obj[16](OpenCV 카메라 ← 물체, 강체) · scale: x_cam = R·(scale·x) + t. ms[6]: 조건 · SS · SS 복호 · SLAT · 메쉬 복호 · FlexiCubes(ms, NULL 가능) */
int pam_s3d_generate(pam_s3d_gen*, const uint8_t* rgb, const uint8_t* mask, const float* depth, const float* K, int w, int h,
                     pam_s3d_mesh* out, float* T_cam_obj, float* scale, float* ms);

/* 쓸모: 부피(m³), 닫힘 검사(모든 모서리가 두 면에 공유되면 1), 축 정렬 · 주축 크기 */
double pam_s3d_volume(const pam_s3d_mesh* m);
int pam_s3d_is_watertight(const pam_s3d_mesh* m);
/* 주축(PCA) 방향 크기 ext[3](내림차순, m) */
int pam_s3d_extents(const pam_s3d_mesh* m, float ext[3]);
int pam_s3d_write_obj(const pam_s3d_mesh* m, const char* path);

#ifdef __cplusplus
}
#endif
