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

/* 로봇 모델 (real_desk.xml 처럼 팔 + 책상 평면). nthread: 후보 병렬 스레드 수(0 = 3). 실패 시 NULL, err 에 이유 */
pp_planner* pp_planner_create(const char* robot_xml, int nthread, char* err, int errlen);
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
 *   width_dir: 두 턱을 잇는 축 (approach 에 수직으로 맞춘다, 부호 무관), width: 다가갈 때의 벌림 폭 (m).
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

#ifdef __cplusplus
}
#endif
#endif
