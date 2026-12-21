/* pam-physics 계획 C ABI: 장면(정적 볼록 물체) + 잡기 후보 → 관절 경로 · 판정 · 이유.
 * 순서: pp_planner_create → pp_scene_clear / pp_scene_add_* (물체가 바뀔 때) → pp_plan (몇 번이든) → pp_planner_destroy.
 * 단위: m, rad. 좌표: 로봇 기준(base = 원점). 책상 높이는 pp_planner_set_desk_z (기본 0). 스레드: 플래너 하나는 한 스레드에서.
 * 후보들은 플래너 안의 상주 스레드가 나눠 계산한다. */
#ifndef PAMPHYS_PLAN_H
#define PAMPHYS_PLAN_H
#ifdef __cplusplus
extern "C" {
#endif

typedef struct pp_planner pp_planner;

/* ABI 확인: 구조체를 바꿀 때마다 PP_ABI_VERSION 을 올린다. 부르는 쪽은 열자마자 pp_abi_version() 과 pp_sizeof() 를
 * 자기 정의와 비교하고 다르면 쓰지 않는다. pp_sizeof: 0 = pp_candidate, 1 = pp_plan_result, 2 = pp_push_result,
 * 3 = pp_path, 4 = pp_sweep_result */
#define PP_ABI_VERSION 7
int pp_abi_version(void);
unsigned long pp_sizeof(int which);

/* 로봇 모델 (real_desk.xml 처럼 팔 + 책상 평면, 또는 pp_model_save 로 만든 .mjb). nthread: 후보 병렬 스레드 수(0 = 3).
 * 실패 시 NULL, err 에 이유 */
pp_planner* pp_planner_create(const char* robot_xml, int nthread, char* err, int errlen);
/* MJCF 를 컴파일해 .mjb 로 저장 (메쉬 껍질까지 담겨 pp_planner_create 가 빨리 연다). 0 = 성공 */
int pp_model_save(const char* robot_xml, const char* mjb, char* err, int errlen);
void pp_planner_destroy(pp_planner* p);

/* 장면 물체 지우기 */
void pp_scene_clear(pp_planner* p);
/* 볼록 조각들로 된 물체 추가. verts: 모든 조각의 점(물체 좌표, xyz float), piece_nvert[i]: 조각 i 의 점 수,
 * pos/quat(w x y z): 물체 자세. 반환: 물체 번호(0 부터), 실패 -1 */
int pp_scene_add_convex(pp_planner* p, const char* name, const float* verts, const int* piece_nvert, int npiece,
                        const double pos[3], const double quat[4]);
/* 상자 물체 추가 (반치수) */
int pp_scene_add_box(pp_planner* p, const char* name, const double half[3], const double pos[3], const double quat[4]);
/* 물체 자세만 바꾸기 */
int pp_scene_set_pose(pp_planner* p, int object, const double pos[3], const double quat[4]);

/* 집게 기준점 (pp_candidate.tcp) */
enum {
  PP_TCP_CONTACT_CENTER = 0, /* 두 턱 끝(fixed_jaw_pad · moving_jaw_pad 의 접근 쪽 면 중심)의 가운데, 그 후보의 벌림 폭에서 */
  PP_TCP_GRIPPERFRAME = 1    /* so101 모델의 gripperframe 사이트 (고정 턱 끝) */
};

/* 잡기 후보: object 를 집는다.
 *   pos: 기준점(tcp)이 갈 곳 (전역). 보통 두 접촉점의 가운데.
 *   approach: 집게가 물체 쪽으로 다가가는 방향 (전역 단위벡터, 위에서 집으면 (0, 0, -1)). 물체 표면의 바깥 법선이 아니다.
 *   width_dir: 두 턱을 잇는 축 (approach 에 수직으로 맞춘다, 부호 무관), width: 다가갈 때 두 패드 안쪽 틈 (m).
 *     닫기는 틈 width - 18 mm 까지 (물체 접촉 폭보다 3 mm 좁게, PAM 의 open = 접촉 폭 + 약 15 mm 기준).
 *   tcp: 기준점 (PP_TCP_*). */
typedef struct {
  int object;
  double pos[3];
  double approach[3];
  double width_dir[3];
  double width;
  int tcp;
} pp_candidate;

/* 판정 이유 */
enum {
  PP_OK = 0,
  PP_IK_FAIL = 1,        /* 위치는 닿지만 그 접근 방향 · 벌림 축으로는 IK 가 안 됨 (detail = 경유점 번호) */
  PP_COLLISION = 2,      /* 경로가 책상이나 다른 물체에 닿음 (detail = 물체 번호, -1 = 책상) */
  PP_TRACKING = 3,       /* 롤아웃에서 관절이 목표를 못 따라감 */
  PP_BAD_INPUT = 4,
  PP_UNREACHABLE = 5     /* 경유점의 기준점 위치에 팔이 닿지 않음 (방향을 빼고 위치만 풀어도 안 됨; detail = 경유점 번호) */
};

#define PP_NWAYPOINT 8 /* 시작 + 위 · 내리기 · 닫기 · 들기 · 옮기기 · 놓기 · 빼기 */
#define PP_MAXQ 16

typedef struct {
  int status;                             /* PP_OK 또는 이유 */
  int detail;                             /* 이유 보충 (위 enum 설명) */
  char reason[128];                       /* 사람이 읽는 이유 */
  int nq;                                 /* 경유점 하나의 관절 수 (SO-101: 6, 마지막이 그리퍼) */
  double waypoint[PP_NWAYPOINT][PP_MAXQ]; /* 관절 경로: 경유점 사이는 선형 보간 */
  double min_clearance;                   /* 경로 전체의 최소 간격 (m, 대상 물체는 내리기~놓기 동안 빼고) */
  double track_error;                     /* 롤아웃 추종 오차 최대 (rad) */
  double time_us[3];                      /* IK, 스윕, 롤아웃 시간 */
  double grasp_raise;                     /* 가장 낮은 턱이 책상에 닿지 않도록 접근 반대로 올린 거리 (m) */
  double ik_pos_err, ik_ori_err;          /* 실패한 경유점의 IK 남은 오차 (m, rad) */
  double reach;                           /* 기준점까지 수평 거리 (로봇 원점에서, m) */
  double approach_used[3];                /* 실제로 쓴 접근 방향 (기울인 후보면 기울인 것) */
  double tilt_deg;                        /* 위에서 수직으로부터 앞쪽으로 기울인 각 (자동 기울임, 도) */
  double object_end[4];                   /* 끝났을 때 대상 물체 자세 x, y, z(로봇 기준, 책상 높이 설정과 같은 좌표), yaw(rad).
                                             통과 후보만, 아니면 NaN. 접촉(C2) 전까지는 기구학 추정: 닫기 자세에서 쥔 채로
                                             놓기 자세까지 그리퍼와 함께 옮긴 자세 */
} pp_plan_result;

/* 후보 n 개를 계획. place: 대상 물체를 놓을 자리(물체 중심의 이동 목표, 전역), q_start: 시작 관절값(nq, NULL 이면 기본 자세).
 * out[i] 를 채운다. 반환: 가장 좋은 통과 후보 번호(간격이 가장 큰 것), 없으면 -1 */
/* 접근이 거의 수직(위에서)인 후보가 실패하면 앞쪽(로봇에서 물체 쪽)으로 기울인 접근을 차례로 시도한다.
 * * deg: 기울임 각 목록 (도, 기본 {15, 30, 45, 60}), n = 0 이면 끈다. 각 출력은 처음 통과한 기울임의 결과 */
void pp_planner_set_tilts(pp_planner* p, const double* deg, int n);

/* 책상 평면 높이 (로봇 원점 기준, 기본 0). PAM 처럼 책상이 z = -0.015 면 그 값을 주고 물체 · 후보 좌표는 옮기지 않는다 */
void pp_planner_set_desk_z(pp_planner* p, double z);

int pp_plan(pp_planner* p, const pp_candidate* cand, int n, const double place[3], const double* q_start,
            pp_plan_result* out);

/* ---------------------------------------------------------------- 점 지도 장애물 */
/* 높이 격자: z[j*nx + i] = 칸 (x0 + i*cell, y0 + j*cell) 의 위 면 높이 (로봇 기준 z), NaN = 비었음. nx = 0 이면 지운다.
 * 팔 경로 · 밀기 · 놓을 자리 검사에 장애물로 쓴다 (대상 물체가 찍힌 자리는 그 물체 바닥 원으로 뺀다) */
int pp_scene_set_heightmap(pp_planner* p, const float* z, int nx, int ny, double x0, double y0, double cell);
/* 점 목록 (xyz float, 로봇 기준) 으로 높이 격자를 만든다: 칸마다 가장 높은 점. 책상 위 2 mm 이하는 비운다 */
int pp_scene_set_points(pp_planner* p, const float* xyz, int n, double cell);
/* 같은 것, 잡음 거르기: 책상 위 floor (m) 이하 점은 버리고, 점이 min_points 개 미만인 칸은 비운다 (칸 높이 = 그 칸에서
 * min_points 번째로 높은 점, 튀는 점 몇 개를 무시) */
int pp_scene_set_points_ex(pp_planner* p, const float* xyz, int n, double cell, double floor, int min_points);

/* ---------------------------------------------------------------- 밀기 */
#define PP_MAXPUSH 192
typedef struct {
  int status;                          /* PP_OK, PP_COLLISION (detail = 물체, -1 책상, -2 점 지도), PP_UNREACHABLE, PP_IK_FAIL */
  int detail;
  char reason[128];
  int nq;
  int npath;                           /* path 의 점 수 */
  double path[PP_MAXPUSH][PP_MAXQ];    /* 관절 경로: 시작점 위 6 cm → 시작점 → 1 cm 마다 목표까지 → 목표 위 6 cm (그리퍼 닫음) */
  double min_clearance;                /* 팔과 밀리는 물체의 최소 간격 (m) */
  double object_end[4];                /* 밀린 뒤 물체 x, y, z, yaw (평행 이동 추정, 통과일 때만, 아니면 NaN) */
  double time_us;
  double tilt_deg;                     /* 집게를 수직에서 앞쪽(어깨 회전축 → 시작점)으로 기울인 각 (자동 기울임, 도) */
} pp_push_result;

/* 닫은 집게 끝(턱 끝 가운데)을 start 에서 goal 까지 수평 직선으로 밀어 object 를 함께 옮긴다. 집게는 아래를 향하고
 * 벌림 축은 미는 방향에 수직. 팔 · 집게는 책상 · 다른 물체 · 점 지도와, 밀리는 물체는 다른 물체 · 점 지도와 검사한다.
 * 수직으로 IK 가 안 되면 pp_planner_set_tilts 의 각(기본 15/30/45/60 도)만큼 앞쪽으로 기울인 집게로 다시 시도한다.
 * 반환: status */
int pp_push(pp_planner* p, int object, const double start[3], const double goal[3], const double* q_start,
            pp_push_result* out);

/* ---------------------------------------------------------------- 임의 관절 경로 스윕 (물리 없이) */
/* 경로 하나: 경유점 n 개(관절값 nq 개씩, 사이는 선형 보간), 구간(n - 1 개)마다 뺄 물체 둘과 턱 패드 책상 여유.
 * 구간마다 pp_plan ② 과 같은 29 점 · 보수적 전진 · GJK 로 팔 충돌 geom ↔ 책상 · 장면 물체 · 점 지도 간격을 잰다.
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
  int detail;             /* = who */
  int who;                /* 가장 가까웠던 것: 물체 번호, -1 책상, -2 점 지도 */
  int segment;            /* 그 구간 */
  double t;               /* 구간 안 자리 (0–1) */
  double min_clearance;   /* 검사한 점들의 최소 간격 (m, 충돌이면 그 점에서 멈춘 값) */
  int start_overlap;      /* 시작 자세에서 이미 닿아 있어 첫 구간에서 뺀 물체 수 */
  char arm_part[48];      /* 가장 가까웠던 팔 geom (이름 없으면 몸체 이름) */
  char reason[128];
  double time_us;
} pp_sweep_result;

/* 경로 n 개를 플래너 스레드로 나눠 스윕. 반환: 통과 못 한 경로 수 */
int pp_sweep(pp_planner* p, const pp_path* paths, int n, pp_sweep_result* out);

/* 물체 object 를 (pos, quat w x y z) 에 놓으면 다른 물체 · 점 지도와 겹치는가: 겹치는 물체 번호(-2 = 점 지도), 비었으면 -100,
 * 잘못된 번호 -3. 처음 자리에서 이미 겹쳐 있던 물체는 뺀다 (pp_plan 의 놓을 자리 검사와 같은 것) */
int pp_place_blocked(pp_planner* p, int object, const double pos[3], const double quat[4]);

#ifdef __cplusplus
}
#endif
#endif
