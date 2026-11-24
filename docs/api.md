# 질의 API · 기억 파일

서버: `pam run … --serve <주소>:<포트>` (기본 사용 `100.127.251.5:8092`, 같은 PC 에서는 `127.0.0.1` 로 띄워도 됨). 답은 모두 JSON(UTF-8), 좌표는 로봇 베이스(x 앞, y 왼쪽, z 위) m · rad, 시각은 unix 초.

## 글 질의 — `GET /api/query?q=<글>&k=3[&full=1]`

이름("eraser") · 한국어("지우개") · 설명("흰 직사각형")을 PE-Core 글 벡터로 물체 이름 · 사진과 견줘 후보 자리를 점수 순으로. LLM 없이 로컬에서 수 ms ~ 수십 ms.

```bash
curl -s 'http://100.127.251.5:8092/api/query?q=%EC%A7%80%EC%9A%B0%EA%B0%9C&k=3'
```

```json
{"q": "지우개", "ms": 3.1, "candidates": [
  {"id": 35, "name": "eraser", "x": 0.198, "y": 0.02, "z": -0.007, "yaw": 0.272, "size": [0.072, 0.027, 0.016],
   "grip": {"width": 0.0419, "closing_yaw": -1.2985}, "conf": 0.925, "reason": "last_seen", "age_s": 412,
   "score": 0.925, "view": [1883, 1975, 2375, 2838, 1044, 2280]}]}
```

| 필드 | 뜻 |
|---|---|
| `x y z` | 발자국 중심(z = 책상 + 높이/2) |
| `yaw` | 긴 축이 +x 에서 돈 각, (−π/2, π/2] |
| `size` | 긴 변 · 짧은 변 · 높이 |
| `grip` | 위에서 잡기: 추천 집게 폭, 집게가 닫히는 방향(짧은 축) |
| `conf` | 지금 확신도(마지막으로 본 뒤 반감기 3 일, 굳은 물체는 0.05 아래로 내려가지 않음) |
| `reason` | `last_seen` 마지막 본 곳 · `possibly_occluded` 다른 물체가 덮었던 곳(자리 유지) · `habitual` 자주 있던 곳 · `last_seen_moved` 없어진 것을 확인한 옛 자리 |
| `view` | 확인용 팔 자세 서보 틱(관절 5 + 집게 열림). 그 물체를 실제로 잘 본 자세, 없으면 IK 로 푼 내려다보기 자세 |
| `score` | 이름 · 생김새 일치 × 그 자리 확률 |

`full=1` 이면 이름 일치(`p_name`) · 생김새 일치(`p_look`) · 잡기 중심 · 확인 자세 관절각 등 모든 필드.

## 그 밖의 끝점

| 끝점 | 답 |
|---|---|
| `GET /api/brief?budget=300` | LLM 용 요약(markdown): desk.md 의 물체 줄을 확신도 순으로 budget 토큰(글자 수 / 2.5)까지 |
| `GET /api/object/<id>` | 물체 하나 전체(방문 기록 · 자주 있던 곳 · 이름 투표 · 확인 자세) |
| `GET /api/state` | 뷰어용: objects.json + 카메라 자세 · 시야가 책상에 닿는 네 모서리 · 최근 사건 · 처리 수치 · `live_gate`(지금 장면 frame_synced · moving · 속도, 마지막 키 사진의 mem_pose_ok · 검출 · 남김 · 가장자리 · 짝 · 새 물체) |
| `GET /api/arm` | 지금 팔 자세(FK 몸체 원점들, 집게 끝, 카메라) |
| `GET /api/frame.jpg` | 가장 새 손목 카메라 사진(실시간: 7756 에서 받은 것을 그대로) |
| `GET /api/overlay` | 지금 사진의 팔 자세로 기억 물체 발자국을 화면에 투영한 다각형 + 이번 장면 검출 상자(정규화 좌표) |
| `GET /api/label?id=<id>&name=<이름>` | 사람 · 에이전트가 이름 붙이기(질의 · desk.md 에 바로) |
| `GET /objects.json` · `/desk.md` · `/history.jsonl` · `/crops/O<id>.jpg` | 기억 파일 |

## 기억 폴더

```text
<기억 폴더>/            (기본 ~/pam/memory_store/desk)
  objects.json    기계용: schema "pam/objects", version 1. 굳은 물체만
  desk.md         LLM · 사람용: 물체당 한 줄
  history.jsonl   사건(덧붙이기만): new · moved · moved_here · merged · occluded · visible_again · held · released · not_held · label
  emb/O<id>.bin   사진 벡터 f32: 평균 1 개 + 대표 사진 최대 8 개, 768 개씩
  crops/O<id>.jpg 가장 잘 본 사진
```

objects.json 물체 항목의 주요 필드: `id` · `name`(이름 표 최다 득표) · `display_name`(사람 이름 > 이름 > "?후보1/후보2") · `state`(`seen` · `occluded` · `moved` · `held`) · `pos` · `yaw` · `size` · `grasp`(`center` · `closing_axis` · `closing_yaw` · `width_m` · `approach`) · `confidence` · `first_seen` · `last_seen` · `n_obs` · `visits`(머문 자리 t0 · t1 · x · y · yaw) · `habits` · `view_pose` · `name_votes`. 파일 머리의 `frame` · `fields` 가 좌표계 · 단위를 적는다.

### 메타데이터만으로 집기

`demo_collect.py` 의 `plan_off(ctr, short, z, q0)` 에 그대로 넣는다: `ctr = grasp.center[:2]`, `short = grasp.closing_axis`, `z` = 집기 높이. 검증 표의 "집기 목표" 줄이 이 계산의 오차다([validation.md](validation.md)).

## `/api/prompts` — SAM 3 프롬프트

`GET /api/prompts` → `{"prompts": [..], "busy": bool}`(모델이 돌고 있으면 `prompts` 는 null, `busy` true). `?add=<이름>` 은 프롬프트를 더함(한국어 별칭은 영어로 바꿈, 세 낱말 이하, 고정 8 개 + 최근 4 개). `/api/query` 로 들어온 이름도 자동으로 더해짐. 프롬프트는 프로세스의 모든 서버가 함께 씀.

## `/api/grasp` — gripper-relative grasps

`GET /api/grasp?id=<id>` → `{frame:"gripper", T_gripper_object (3×4 row-major), contacts[2], approach, closing_axis, width, open, tcp_target, source:"live"|"memory", age_ms, conf, t}`; `tcp_target` is where the `gripperframe` (fixed-jaw tip) has to go so the object sits between the jaws (contact midpoint − closing axis × width/2); without `id` → `{t, frame, objects:[…]}` for every confirmed object.
Frame = MJCF site `gripperframe`: +x approach (out of the fingertips), z jaw closing axis, y jaw hinge axis, metres.
`live` = measured in the latest keyframe of the wrist camera (camera → gripper is the fixed MJCF + mount transform), `memory` = world memory moved by the current FK (half confidence).
The same data per frame in shared memory `/dev/shm/pam_grasp` (seqlock slots + futex, layout in `include/pam_grasp.h`), written with `--live`.

## Arm execution (`pam/src/arm.rs`)

Real arm commands come only from `pam/src/arm.rs` and only when all three hold: the server runs with `--arm-exec`, `agent/config.toml` has `[execute] enabled = true`, and the viewer's Confirm wrote the plan to `intents.jsonl` with status `requested` (within 2 minutes). Off by default.

Order: physics plan (must pass the collision check) → unfold from rest one joint at a time (elbow, shoulder, wrist, roll, pan) to the `above` waypoint → stop 1 s and plan again from the refreshed memory (stop if the object moved more than 3 cm) → lower with 30 Hz servo, stop on load or tracking lag (contact) → command the gripper fully closed and read where it stopped (about 1340 ticks = empty) → lift, carry, lower → open to ≥ 0.70 → retreat → back to the start pose joint by joint → torque off. Any failure stops in place, goes back to the start pose and turns torque off; a servo thermal guard event (60 °C) stops execution and leaves parking to the servo server.

- `GET /api/arm/dry?plan_id=<P>` or `?id=<object>&to=x,y` → the same sequence as a command list, nothing sent to the arm.
- `GET /api/arm/exec` → `{enabled, last}` (last run: ok, stage, thermal, message, command log).
- `/api/arm` adds `temp_max` (hottest servo, °C) and `exec` (running, ok, thermal, message).

