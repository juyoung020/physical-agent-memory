/* pam-physics 볼록 분해 C ABI: 오목한 메시(컵 · 그릇 · 손잡이)를 볼록 조각 여러 개로 나눈다.
 * MuJoCo 가 오목한 물체를 다루는 방식(몸체 하나에 볼록 mesh geom 여러 개, MuJoCo Menagerie · robosuite 의 머그와 같음)에 넣을 조각을 만든다.
 * 조각마다 점 목록을 내고, MuJoCo(와 이 엔진)는 그 점의 볼록 껍질을 geom 하나로 쓴다. 충돌 · 접촉은 엔진의 볼록 mesh 경로(CPU · GPU) 그대로.
 * 방법: 메시를 칸(voxel)으로 찍고 바깥을 채워 속을 정한 뒤, 조각의 볼록 껍질이 덮는 빈 칸의 깊이(가장 가까운 재료까지 거리)를
 * 오목함으로 재어 허용 tol 을 넘는 조각을 축 평면으로 둘로 나누기를 되풀이한다. 조각 점 = 그 조각 칸 안으로 자른 메시 면.
 * 단위: 입력 그대로 (m). 스레드: 함수 하나가 안에서 여러 스레드를 쓴다. */
#ifndef PAMPHYS_DECOMP_H
#define PAMPHYS_DECOMP_H
#ifdef __cplusplus
extern "C" {
#endif

typedef struct pp_pieces pp_pieces;

#define PP_DECOMP_VERSION 1
int pp_decomp_version(void);

/* tris: 삼각형 ntri 개 × 꼭짓점 3 개 × xyz. voxel: 칸 크기 (0 = 긴 변 / 128, 2 mm 이상). tol: 허용 오목 깊이.
 * maxpiece: 조각 수 상한. 실패 시 NULL */
pp_pieces* pp_decompose(const double* tris, int ntri, double voxel, double tol, int maxpiece);
int pp_pieces_count(const pp_pieces* p);
/* 조각 i 의 점 수. pts 가 NULL 이 아니면 cap 개까지 xyz 를 쓴다. weight: 조각 칸 수(질량 나누기용, NULL 가능) */
int pp_pieces_get(const pp_pieces* p, int i, double* pts, int cap, double* weight);
void pp_pieces_free(pp_pieces* p);

#ifdef __cplusplus
}
#endif
#endif
