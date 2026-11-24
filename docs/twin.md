# 디지털 트윈 연결부

물리 엔진(`physics/`, pam-physics: MuJoCo 에서 쓰는 부분을 Rust 로 옮김, native · wasm32)이 붙을 자리. PAM 은 장면을 내고 요청을 받는다.

## 장면 — `GET /api/twin/scene`

```json
{"version": 1, "frame": "robot_base …",
 "desk": {"z": -0.015, "normal": [0, 0, 1]},
 "robot": {"mjcf": "~/skillarm/models/so101/so101_task_robot.xml",
           "attach_mm": [{"body": "gripper", "stl": "~/skillarm/models/so101/accessories/c270_wrist_mount.stl"}],
           "qpos": [6 관절 rad]},
 "scene_points_ply": "scene_points.ply",
 "objects": [{"id": 35, "name": "eraser", "state": "seen", "pos": [x, y, z], "yaw": 0.27, "size": [L, W, H],
              "outline": [[x, y], …], "height": 0.012, "points_ply": "objects/O35_points.ply", "mass_kg": 0.014, "friction": 1.0}]}
```

- 팔: 원본 MJCF 를 그대로 읽고 고정대 STL(mm)을 `gripper` 몸체에 변환 없이 붙인다(× 0.001). 관절값은 `/api/arm` 의 `joints`(15–30 Hz).
- 물체 충돌 모양의 원천은 3D 점(`points_ply`, 책상 좌표 PLY, 마스크 × 보정 깊이)이다. 볼록 껍질 · 볼록 분해는 물리 쪽이 만들고, `outline` × `height` 압출은 점이 모자랄 때의 대안이다.
- 질량 = 외곽선 넓이 × 높이 × 600 kg/m³(최소 5 g), 마찰 1.0.
- 파일 경로는 기억 폴더 기준이고 `GET /file/<경로>` 로 받는다.

## 요청 자리(지금은 501)

| 끝점 | 뜻 |
|---|---|
| `GET /api/twin/plan?id=<물체>&x=&y=&yaw=` | 끌어 놓은 목표 → 모양 기반 잡기 후보 → IK 경로(접근 · 집기 · 들기 · 옮기기 · 놓기) → 물리 미리보기. 답: 관절 경로, 물체 궤적, 성공/실패 · 충돌 |
| `GET /api/twin/push?id=<물체>&start=x,y,z&goal=x,y,z` | 밀기 계획(`pp_push`): 닫은 집게 끝을 start → goal 수평 직선으로. 답: `ok` · `status` · `reason` · `path`(관절 rad: 위 6 cm → 시작 → 1 cm 마다 목표 → 위 6 cm) · `min_clearance` · `object_end` · `pointmap`. 실팔 밀기(arm.rs)가 이 경로를 따름. 점 지도 장애물은 `PAM_TWIN_PMAP=1` |
| `GET /api/twin/points` | 계획기에 넣는 점 지도 장애물(`HeightMap::plan_points`, 로봇 기준 xyz, 5 mm 격자) · 켜짐 여부(`PAM_TWIN_PMAP=1`). 계획 때는 지금 집게 둘레 6 cm(그 높이 + 3 cm 아래) 점을 뺌(쉬는 집게 · 받침) |
| `/api/twin/plan?…&pts=x,y,z;…` | 시험용 점 지도: 실제 지도 대신 이 점만 넣고 계획(좌표 넘김 확인) |
| `GET /api/twin/step?…` | 트윈 한 걸음(뷰어 WASM 과 같은 계산을 서버에서) |
| `GET /api/twin/execute` | 같은 경로를 실제 팔로(`--allow-real` 일 때만, 기본은 꺼짐) |

뷰어에서 누른 요청은 지금 `/api/intent` 로 `intents.jsonl` 에 남는다([skillarm.md](skillarm.md)).
