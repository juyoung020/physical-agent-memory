/* pam-physics 경로 검사 C ABI: 장면(볼록 조각으로 된 물체) + 관절 경로 → 부딪히나 · 최소 간격 · 부딪는 것 · 구간. 물리 없이 자세와 거리만 잰다.
 * 순서: pp_planner_create → pp_scene_add_convex (물체마다) → pp_sweep (몇 번이든, 사이에 pp_scene_set_pose) → pp_planner_destroy.
 * 단위: m, rad. 좌표: 로봇 기준(base = 원점). 스레드: 플래너 하나는 한 스레드에서. 경로들은 플래너 안의 상주 스레드가 나눠 잰다. */
#ifndef PAMPHYS_SWEEP_H
#define PAMPHYS_SWEEP_H
#ifdef __cplusplus
extern "C" {
#endif

typedef struct pp_planner pp_planner;

/* ABI 확인: 구조체를 바꿀 때마다 PP_SWEEP_ABI_VERSION 을 올린다. 부르는 쪽은 열자마자 자기 정의와 비교하고 다르면 쓰지 않는다.
 * pp_sizeof: 0 = pp_path, 1 = pp_sweep_result */
#define PP_SWEEP_ABI_VERSION 8
int pp_abi_version(void);
unsigned long pp_sizeof(int which);

/* 로봇 모델 (MJCF, 또는 pp_model_save 로 만든 .mjb). nthread: 경로를 나눠 재는 스레드 수(0 = 3). 실패 시 NULL, err 에 이유 */
pp_planner* pp_planner_create(const char* robot, int nthread, char* err, int errlen);
/* MJCF 를 부딪히는 껍질만 남겨 컴파일해 .mjb 로 저장 (pp_planner_create 가 빨리 연다). 0 = 성공 */
int pp_model_save(const char* robot_xml, const char* mjb, char* err, int errlen);
void pp_planner_destroy(pp_planner* p);
/* 책상 평면 높이 (로봇 원점 기준, 기본 0) */
void pp_planner_set_desk_z(pp_planner* p, double z);

/* 볼록 조각들로 된 물체 추가. verts: 모든 조각의 점(물체 좌표, xyz float), piece_nvert[i]: 조각 i 의 점 수,
 * pos/quat(w x y z): 물체 자세. 반환: 물체 번호(0 부터), 실패 -1 */
int pp_scene_add_convex(pp_planner* p, const float* verts, const int* piece_nvert, int npiece,
                        const double pos[3], const double quat[4]);
/* 물체 자세만 바꾸기 */
int pp_scene_set_pose(pp_planner* p, int object, const double pos[3], const double quat[4]);

enum { PP_OK = 0, PP_COLLISION = 2, PP_BAD_INPUT = 4 };

/* 경로 하나: 경유점 n 개(관절값 nq 개씩, 사이는 선형 보간), 구간(n - 1 개)마다 뺄 물체 둘과 턱 패드 책상 여유.
 * 구간마다 29 점 · 보수적 전진 · GJK 로 팔 충돌 geom ↔ 책상 · 장면 물체 간격을 잰다.
 * 시작 자세에서 이미 팔에 닿아 있는 물체는 첫 구간에서 팔이 떨어질 때까지 뺀다. */
typedef struct {
  int n;                  /* 경유점 수 */
  const double* q;        /* n × nq 관절값 (rad) */
  const int* skip;        /* (n - 1) × 2: 구간 k 에서 뺄 물체 번호 skip[2k], skip[2k + 1] (-1 = 없음). NULL = 없음 */
  const double* pad_desk; /* n - 1: 구간마다 두 턱 패드가 책상 아래로 들어가도 되는 깊이 (m). NULL = 0 */
  const int* carry;       /* n - 1: 구간마다 집게에 들린 물체 번호 (-1 = 없음, NULL = 없음). 들기 시작한 구간의 시작 자세에서 집게와 묶여
                             함께 움직이고, 다른 물체와 간격을 잰다 (책상 · 뺄 물체와는 재지 않는다) */
  double margin;          /* 이 간격 (m) 이하면 충돌 */
} pp_path;

typedef struct {
  int status;             /* PP_OK, PP_COLLISION, PP_BAD_INPUT */
  int who;                /* 가장 가까웠던 것: 물체 번호, -1 책상 */
  int segment;            /* 그 구간 */
  int start_overlap;      /* 시작 자세에서 이미 닿아 있어 첫 구간에서 뺀 물체 수 */
  double min_clearance;   /* 검사한 점들의 최소 간격 (m, 충돌이면 그 점에서 멈춘 값) */
  char arm_part[48];      /* 가장 가까웠던 팔 geom (이름 없으면 몸체 이름), 들린 물체면 "carried object" */
} pp_sweep_result;

/* 경로 n 개를 플래너 스레드로 나눠 잰다. 반환: 통과 못 한 경로 수 */
int pp_sweep(pp_planner* p, const pp_path* paths, int n, pp_sweep_result* out);

/* 물체 object 를 (pos, quat w x y z) 에 놓으면 다른 물체와 겹치는가: 겹치는 물체 번호, 비었으면 -100, 잘못된 번호 -3.
 * 처음 자리에서 이미 겹쳐 있던 물체는 뺀다 */
int pp_place_blocked(pp_planner* p, int object, const double pos[3], const double quat[4]);

#ifdef __cplusplus
}
#endif
#endif
