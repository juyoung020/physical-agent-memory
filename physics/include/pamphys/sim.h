/* pam-physics 세계 C ABI: MJCF 장면 하나를 원본 MuJoCo 의 mj_step 으로 돌린다(FP64).
 * 순서: pp_world_load / pp_world_load_string → (pp_world_set_* · pp_world_step · 읽기) 반복 → pp_world_destroy.
 * 장면: 팔(so101_task_robot.xml 을 include) + 책상 평면 + 물체마다 freejoint 몸체와 mesh geom (MuJoCo 가 볼록 껍질로 만든다).
 * 단위: m, rad, s. 쿼터니언은 (w x y z). 스레드: 세계 하나는 한 스레드에서 (세계끼리는 따로 돌려도 된다). */
#ifndef PAMPHYS_SIM_H
#define PAMPHYS_SIM_H
#ifdef __cplusplus
extern "C" {
#endif

typedef struct pp_world pp_world;

#define PP_SIM_ABI_VERSION 1
int pp_sim_abi_version(void);

/* MJCF 파일에서. 실패 시 NULL, err 에 이유 (지원 밖 기능 포함) */
pp_world* pp_world_load(const char* xml_path, char* err, int errlen);
/* MJCF 문자열에서. dir: include · meshdir 같은 상대 경로의 기준 폴더 (so101 모델 폴더 등, NULL = 현재 폴더) */
pp_world* pp_world_load_string(const char* xml, const char* dir, char* err, int errlen);
/* 같은 모델의 세계를 하나 더 (모델은 읽기만 하며 함께 쓴다, 초기 상태). 여러 세계를 스레드마다 돌릴 때. src 를 먼저 없애도 된다 */
pp_world* pp_world_copy(const pp_world* src, char* err, int errlen);
/* 모델 값을 바꾼 세계 (섭동 세계, XML 을 다시 읽지 않음, 초기 상태): n 개 칸마다 field[i] 의 id[i] 번 값에 k[i](> 0)를 곱하고
 * 질량에 딸린 상수를 다시 계산한다(mj_setConst). field: 0 = 몸체 질량(관성 함께), 1 = geom 미끄럼 마찰, 2 = 위치 구동기 kp(gain · bias 함께),
 * 3 = 자유도 정지 마찰(frictionloss), 4 = 구동기 힘 한계(forcerange). 칸이 틀리면 NULL, err 에 이유 */
pp_world* pp_world_copy_scaled(const pp_world* src, int n, const int* field, const int* id, const double* k, char* err, int errlen);
void pp_world_destroy(pp_world* w);

/* 크기: 0 = nq, 1 = nv, 2 = nu, 3 = nbody, 4 = ngeom, 5 = njnt */
int pp_world_size(const pp_world* w, int which);
/* 이름 → 번호 (없으면 -1). kind: 0 = body, 1 = joint, 2 = geom, 3 = actuator */
int pp_world_id(const pp_world* w, int kind, const char* name);
/* 관절의 qpos · qvel 시작 칸 (freejoint: qpos 7 칸 = 위치 3 + 쿼터니언 4, qvel 6 칸) */
int pp_world_joint_qposadr(const pp_world* w, int joint);
int pp_world_joint_dofadr(const pp_world* w, int joint);

/* 모델 초기 상태(qpos0, 속도 0, ctrl 0, 시간 0)로 */
void pp_world_reset(pp_world* w);
/* 상태 쓰기 (NULL 이면 그대로). qpos nq 칸, qvel nv 칸, ctrl nu 칸 */
void pp_world_set_state(pp_world* w, const double* qpos, const double* qvel, const double* ctrl);
/* ctrl(NULL 이면 그대로)을 넣고 nstep 단계 (mj_step 과 같음). 반환: 그동안(그 앞의 forward 포함) 난 MuJoCo 경고 수 (0 = 정상).
 * 상태가 깨지거나 오류가 나면 이 세계는 처음 상태로 돌아가고 0 이 아닌 값을 준다: 그 판은 버릴 것 */
int pp_world_step(pp_world* w, const double* ctrl, int nstep);
/* 현재 상태로 위치 · 접촉 · 힘을 다시 계산 (mj_forward 와 같음). step 뒤 자세는 적분 전 값이므로 최신 자세가 필요하면 부른다 */
void pp_world_forward(pp_world* w);

/* 읽기: out 에 복사하고 칸 수를 돌려준다 */
int pp_world_qpos(const pp_world* w, double* out);
int pp_world_qvel(const pp_world* w, double* out);
int pp_world_ctrl(const pp_world* w, double* out);
double pp_world_time(const pp_world* w);
/* 몸체 자세 (전역, 마지막 forward 기준). 번호가 틀리면 -1 */
int pp_world_body_pose(const pp_world* w, int body, double pos[3], double quat[4]);

/* 접촉 (마지막 forward 기준) */
int pp_world_ncon(const pp_world* w);
/* i 번 접촉: geom 두 개, 거리(음수 = 파고듦), 위치, 법선(geom[0] → geom[1]). 번호가 틀리면 -1 */
int pp_world_contact(const pp_world* w, int i, int geom[2], double* dist, double pos[3], double normal[3]);
/* i 번 접촉의 구속 힘 (마지막 forward · step 기준): geom[0] 이 geom[1] 에 주는 힘(세계 틀, N)과 법선 성분(N, 0 이상).
 * 제외된 접촉 · 힘 행이 없으면 0. 번호가 틀리면 -1 */
int pp_world_contact_force(const pp_world* w, int i, double force[3], double* normal_force);
/* 구동기 힘(관절 토크 N·m, forcerange 로 자른 값) nu 칸 */
int pp_world_actuator_force(const pp_world* w, double* out);
/* 자유도마다 중력 · 원심 · 코리올리 토크(qfrc_bias, 마지막 forward 기준) nv 칸. 버티려면 이만큼 내야 한다 */
int pp_world_bias(const pp_world* w, double* out);
/* 바깥 일반화 힘(qfrc_applied, nv 칸)을 정한다: 다음 step 부터 reset 전까지 그대로 더해진다. 반환: nv */
int pp_world_set_applied(pp_world* w, const double* qfrc);
/* 자유도 하나의 정지 마찰(dof_frictionloss, N·m)을 바꾼다: 다음 step 부터. 모델 값이 0 이 아니고 v > 0 일 때만(구속 행 수가 그대로), 아니면 -1 */
int pp_world_set_dof_frictionloss(pp_world* w, int dof, double v);
/* geom 하나의 전역 자세(마지막 forward 기준), 제 틀의 경계 상자(가운데 3 + 반 크기 3, mjModel geom_aabb)와 몸체 번호. 번호가 틀리면 -1 */
int pp_world_geom(const pp_world* w, int geom, double pos[3], double mat[9], double aabb[6], int* body);
/* 번호 → 이름 (kind 는 pp_world_id 와 같음). 이름 없으면 빈 문자열. 반환: 이름 길이, 번호가 틀리면 -1 */
int pp_world_name(const pp_world* w, int kind, int id, char* buf, int len);

#ifdef __cplusplus
}
#endif
#endif
