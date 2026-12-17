/* pam-physics 물(알갱이) C ABI: 작은 공 알갱이 수백 개를 위치 기반(PBD)으로 돌린다.
 * 알갱이끼리 겹치지 않게 밀고, 물체(삼각형 메쉬, 벽 두께가 있는 진짜 모양: 컵 속 · 입구가 그대로)와 책상 평면에 부딪힌다.
 * 물체는 매 단계 자세(회전 + 이동)만 받는다: 물이 물체를 밀지는 않는다(한 방향 결합).
 * 순서: pp_liquid_new → pp_liquid_add_body (물체마다) → pp_liquid_step 반복 → pp_liquid_destroy.
 * 모델(메쉬 격자)은 만든 뒤 읽기만 하므로 여러 스레드가 각자 알갱이 상태로 같이 돌려도 된다.
 * 단위: m, s. 상태 st = 알갱이마다 위치 3 + 속도 3 (double 6n). */
#ifndef PAMPHYS_LIQUID_H
#define PAMPHYS_LIQUID_H
#ifdef __cplusplus
extern "C" {
#endif

typedef struct pp_liquid pp_liquid;

/* r: 알갱이 반지름, desk_z: 책상 높이, desk: 책상 사각형 [x0, x1, y0, y1] (밖으로 나간 알갱이는 바닥 floor_z 까지 떨어진다) */
pp_liquid* pp_liquid_new(double r, double desk_z, const double desk[4], double floor_z);
void pp_liquid_destroy(pp_liquid* l);
/* 물체 하나: 삼각형 ntri 개(9 double 씩, 물체 틀). 돌려주는 값 = 물체 번호 (0 부터 더한 차례) */
int pp_liquid_add_body(pp_liquid* l, const double* tris, int ntri);
/* 한 단계 dt: n 알갱이 상태 st(6n) 를 바꾼다. tf: 물체마다 12 double (물체 틀 → 세계 회전 행 우선 9 + 이동 3).
 * 돌려주는 값 = 이번 단계에 물체 · 책상에 닿은 알갱이 수 */
int pp_liquid_step(const pp_liquid* l, int n, double* st, const double* tf, double dt);

#ifdef __cplusplus
}
#endif
#endif
