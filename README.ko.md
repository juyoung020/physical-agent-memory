# Physical Agent Memory (PAM)

**손목 웹캠 하나와 관절값으로 만드는 SO-101 로봇팔의 책상 3D 물체 기억 — 시뮬에서 먼저 해 보고 실물 팔로.**

[English](README.md)

PAM 은 SO-101 팔([skillarm](https://github.com/juyoung020/skillarm))에 책상과 그 위 물체의 지도를 줍니다.
무엇이 어디에 있는지, 크기가 얼마인지, 팔이 아무것도 건드리지 않고 집을 수 있는지를 알려 줍니다.
Claude Code 같은 에이전트는 JSON 으로 묻고, 물체 목록과 충돌 검사를 거친 집기 계획을 받습니다.
모든 과정은 시뮬 책상에서 먼저 돌릴 수 있고, 실물 손목 카메라도 같은 스트림 형식으로 들어옵니다.

## 데모

![뷰어: 빈 기억에서 시작해 한 번에 이어지는 시뮬 실행 — 손목 카메라 훑기로 책상 지도가 쌓이고, 물체가 하나씩 등록되고, 팔이 물 든 머그를 손잡이로 들어 다른 머그에 붓고 내려놓는다](docs/results/demo_pour.gif)

뷰어에서 끊지 않고 찍은 한 실행(훑기는 약 5배속): 기억이 비어 있는 데서 손목 카메라가 책상을 훑으며 모델 깊이로 지도가 자라고, 물체가 이름 · 완성한 메쉬 · 장면 그래프 연결과 함께 하나씩 나타난다. 이어서 팔이 흰 머그를 손잡이로 들어 안의 물(팔 물리와 함께 도는 작은 공 600 개)을 파란 머그에 붓고 옆에 내려놓는다. 붓는 동작은 에이전트가 사진 없이 `pam-arm drive` 데이터만 보고 짰다([`arm/drive/pour_water.json`](arm/drive/pour_water.json): 600 개 중 600 개 부음, 흘린 것 0).

## 되는 것

- **기구학으로 자세.** 받침이 고정이라 카메라 자세 = FK(관절값) × 보정된 손목 카메라입니다(`kin/`, skillarm MJCF).
- **사진 한 장에서 깊이.** MoGe-2 ViT-B 깊이를 FK 로 아는 책상 평면에 맞춘 뒤, 앞 손목 사진들과의 평면 쓸기 스테레오로 고칩니다. 사실 렌더에서 물체 중앙 오차는 8–9 mm, 깊이가 채워진 비율은 99.9 %입니다.
- **물체 기억과 뷰어.** [ondevice](https://github.com/juyoung020/ondevice-scene-memory) 물체 기억(`pipeline/`)을 씁니다. 구성은 아래와 같고, 3D 뷰어는 8092 포트입니다. 뷰어는 팔도 장면마다 그때 관절값 자세로 그립니다.
  - FastSAM-x 분할(직접 짠 CUDA)
  - SigLIP2 이름 · 글 검색
  - 2 mm 점 지도
  - 장면 그래프
- **시뮬 책상.** 책상 위에 Google Scanned Objects 를 둡니다. 손목 카메라 훑기는 카메라를 모든 물체에서 6 cm 넘게 띄우고, 모든 장면에 정답 깊이가 있습니다.
- **정답과 견준 점수.** 사실 렌더 깊이 평가, 찾은 물체 수, 지도 vs 진짜 표면(정확도 · 완성도 · F-점수)을 냅니다. 뷰어 카드에도 보입니다.
- **실제 녹화 vs LiDAR.** `realbench` 가 실제 연구실 녹화로 만든 카메라 경로 · 점 지도 · 물체를 LiDAR 정답과 견줍니다([docs/realbench.md](docs/realbench.md)).
- **에이전트 명령.** `pam-arm objects` · `pam-arm plan pick` 이 JSON 을 냅니다.
  - 물체 점에서 잰 크기와, 턱 메쉬에서 잰 집게 벌림
  - 바로 위에서, 안 되면 기울여 푼 집기 경로. 걸음마다 책상 · 물체와 닿는지 검사
  - 웨이포인트마다 손목 카메라 사진

  Claude Code 프로젝트 스킬(`.claude/skills/pam-sim`)이 이 순서를 안내합니다.
- **관절 수준 구동.** `pam-arm drive` 는 에이전트가 직접 쓴 관절 동작 전체(관절 6 개, 키프레임 · 시간)를 한 번에 물리로 돌리고, 접촉 · 쥠 · 미끄러짐 · 놓음 · 물체 자세 · 한계 넘음 · 관절 고침을 보고합니다. 요청하면 손목 카메라 사진과 뷰어도.

## 빠른 시작

```bash
cargo build --release -p pam-arm -p ondevice      # target/release/pam-arm, target/release/ondevice

# 시뮬 책상을 훑어 지도를 쌓고 0 번 물체를 집는 모습을 뷰어(http://127.0.0.1:8092/)로 보기
target/release/pam-arm view arm/scenes/pick.txt --pick 0

# 시뮬 책상 훑기: 지도 둘(모델 깊이 :8092, 정답 깊이 :8093)과 점수
target/release/pam-arm scan arm/scenes/desk.txt --name desk

# 책상에 뭐가 있고, 팔이 4 번 물체를 집을 수 있나?
target/release/pam-arm objects data/memory/desk_model
target/release/pam-arm plan pick arm/scenes/desk.txt 4 --shots data/shots

# 관절 움직임을 직접 써서 물리로 돌리기(docs/agent-cli.md, Joint-level drive)
target/release/pam-arm drive arm/scenes/pick.txt --run prog.json --view 8592

# 실물 팔 서보 서버: 관절값 7755 · 동작 7757 (docs/real-arm.md)
target/release/pam-arm servo COM12

# 시뮬 서보 모델을 실물 팔에 맞추기: 들뜸 프로그램 → 보내기 → 그 기록으로 맞추기 (docs/sysid.md)
target/release/pam-arm sysid record-plan
target/release/pam-arm sysid send data/sysid/plan.json
target/release/pam-arm sysid fit data/servo_trace/<기록>.jsonl

# 실물 팔, 읽기만: 관절값(7755) · 손목 사진(7756) → 기억 · 뷰어
# (손목 카메라 보정 arm/calib/so101.json 을 읽음. 푸는 법: pam-arm calib, docs/calibration.md)
target/release/pam-arm --live --arm <팔>:7755 --depth cam \
  | target/release/ondevice --stream - --scene-vox 0.002 --floor-z -0.015 --min-depth 0.1 --max-depth 1.2 --out data/memory/desk --serve 8092
```

모델은 `models/` 와 `C:/ondevice/models` 에 둡니다(git 밖). 모델 파일마다 `$ONDEVICE_MODELS`, 저장소 `models/`, `C:/ondevice/models` 차례로 찾습니다. 시뮬 자세한 내용: [docs/sim.md](docs/sim.md). 에이전트 명령: [docs/agent-cli.md](docs/agent-cli.md). 정답 장면과 견주는 물체 기억 벤치(IoU · 정밀도/재현율/F1 · mAP · 위치 AP · 물체마다 크기 오차): [docs/bench.md](docs/bench.md).

## 결과(시뮬)

| 장면 | 깊이 오차(물체 중앙) | 지도 → 진짜 표면(중앙) | 진짜 표면 덮음(2 cm) | F-점수 2 cm |
|---|---|---|---|---|
| `desk.txt` | 6 mm | 2 mm | 98 % | 97 % |
| `ring.txt` | 12 mm | 3 mm | 94 % | 90 % |

보류해 둔 사실 렌더 장면의 깊이 평가(기본 `da3`): 물체 중앙 4 mm · p90 16 mm, 전체 p90 12 mm, 덮음 97 %.

## 구성

| 경로 | 무엇 |
|---|---|
| `arm/` | `pam-arm`: 손목 카메라 + 관절 → 장면 스트림. 깊이 공급자 · 다시점 스테레오, 시뮬 책상 · 훑기 · 깊이 평가 · 검사, 에이전트 명령 |
| `kin/` | MJCF 기구학, 손목 카메라 모델, IK |
| `gpu/` | 직접 짠 CUDA 커널: MoGe-2 깊이 · 다시점 스테레오, 각각 프레임마다 CUDA 그래프 하나(`docs/gpu.md`) |
| `pipeline/` | `ondevice`: 물체 기억, 점 지도, 장면 그래프, 뷰어 서버 |
| `slam/`, `common/`, `viewer/sgview/` | 스트림 형식, 공용 조각, 뷰어 페이지 |
| `arm/scenes/` | 시뮬 책상(`desk`, `ring`, `mix1`, `mix2`) |
| `.claude/skills/pam-sim/` | 시뮬 먼저 루프용 Claude Code 스킬 |

## 라이선스

[PolyForm Noncommercial License 1.0.0](LICENSE.md). 모델 가중치는 각자의 라이선스를 따릅니다(각 모델 카드 참고).
Google Scanned Objects: CC BY 4.0.
