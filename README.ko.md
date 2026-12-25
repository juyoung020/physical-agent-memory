# Physical Agent Memory (PAM)

**손목 카메라 하나와 관절값으로 만드는 SO-101 로봇팔의 책상 3D 물체 기억 — 시뮬에서 먼저 해 보고 실물 팔로.**

[English](README.md)

PAM 은 SO-101 팔([skillarm](https://github.com/juyoung020/skillarm))에 책상과 그 위 물체의 지도를 줍니다.
무엇이 어디에 있는지, 크기가 얼마인지, 팔이 아무것도 건드리지 않고 집을 수 있는지를 알려 줍니다.
Claude Code 같은 에이전트는 JSON 으로 묻고, 물체 목록과 충돌 검사를 거친 집기 계획을 받습니다.
모든 과정은 시뮬 책상에서 먼저 돌릴 수 있고, 실물 손목 카메라도 같은 스트림 형식으로 들어옵니다.

## 데모

![뷰어 3 배속(손목 카메라까지 화면 그대로): 명령 한 줄로 실물 SO-101 팔이 네 가지를 쉬지 않고 이어서 옮긴다(치약 봉지와 납작한 흰 튜브를 두 번씩). 모두 75 초, 계획은 매번 0.10–0.23 초. 물체는 책상 지도에서 한 덩어리라 집게가 닫히는 순간부터 통째로 함께 움직이고, 있던 자리에는 책상이 남으며, 번호를 지킨다](docs/results/real_arm_bodies.gif)

실물 팔이 치약 봉지와 납작한 흰 튜브를 옮기는 모습을 뷰어에서 찍은 것(3배속, 한 번에 찍음): 손목 카메라로 만든 지도가 쥔 물체를 집게와 함께 새 자리로 옮기고, 집게를 벌리면 놓은 자리에 그대로 둔다. 무언가를 쥐었는지는 집게 부하로 안다. `pam-arm move <물체> --to <x> <y> --go` 하나로 계획부터 지도 확인까지 끝난다([docs/real-arm.md](docs/real-arm.md#move-an-object)). 오른쪽 아래가 손목 카메라다.

## 되는 것

- **기구학으로 자세.** 받침이 고정이라 카메라 자세 = FK(관절값) × 보정된 손목 카메라입니다(`kin/`, `kin/so101/` 의 SO-101 MJCF).
- **깊이.** 실물 팔은 손목 D435 가 잰 깊이를 그대로 씁니다. 시뮬은 사진에서 깊이를 냅니다: Depth Anything 3 에 손목 사진 최대 8 장과 FK 카메라 자세를 함께 넣고, FK 로 아는 책상 평면에 맞춥니다. 사실 렌더에서 물체 중앙 오차는 4 mm, 깊이가 채워진 비율은 97 %입니다.
- **물체 기억과 뷰어.** [ondevice](https://github.com/juyoung020/ondevice-scene-memory) 물체 기억(`pipeline/`)을 씁니다. 구성은 아래와 같고, 3D 뷰어는 8092 포트입니다. 뷰어는 팔도 장면마다 그때 관절값 자세로 그립니다.
  - C-RADIOv4 → SAM 3 분할(글 없이 점 격자, 직접 짠 CUDA)
  - 같은 C-RADIOv4 한 번(SigLIP2-g 머리)에서 이름 · 글 검색
  - 점 지도(실물 팔 1 mm 칸, 시뮬 2 mm)
  - 장면 그래프
- **시뮬 책상.** 책상 위에 Google Scanned Objects 를 둡니다. 손목 카메라 훑기는 카메라를 모든 물체에서 6 cm 넘게 띄우고, 모든 장면에 정답 깊이가 있습니다.
- **정답과 견준 점수.** 사실 렌더 깊이 평가, 찾은 물체 수, 지도 vs 진짜 표면(정확도 · 완성도 · F-점수)을 냅니다. 뷰어 카드에도 보입니다.
- **실제 녹화 vs LiDAR.** `realbench` 가 실제 연구실 녹화로 만든 카메라 경로 · 점 지도 · 물체를 LiDAR 정답과 견줍니다([docs/realbench.md](docs/realbench.md)).
- **동적 물체.** Meridian 동적 물체 지도 벤치마크(옮김 · 치움 · 새로 놓임 · 바꿔치기 · 움직이는 물체), 물체 정체, 실물 팔 점수를 조건 · 아직 모르는 것과 함께 정리했습니다([docs/experiments.ko.md](docs/experiments.ko.md)). 무엇을 어떻게 푸는지는 [docs/dynamic_objects.ko.md](docs/dynamic_objects.ko.md).
- **에이전트 명령.** `pam-arm objects` · `pam-arm plan pick` 이 JSON 을 냅니다.
  - 물체 메쉬에서 잰 크기와, 턱 메쉬에서 잰 집게 벌림
  - 바로 위에서, 안 되면 기울여 푼 집기 경로. 걸음마다 책상 · 물체와 닿는지 검사
  - 웨이포인트마다 손목 카메라 사진

  Claude Code 프로젝트 스킬(`.claude/skills/pam-sim`)이 이 순서를 안내합니다.
- **물체 옮기기.** 실물 팔이나 물리로 된 쌍둥이 팔에서 `pam-arm move` 는 물체 하나를 정한 자리로 옮기고, `pam-arm seq` 는 목록 전체(집기 · 위에 놓기 · 밀기 · 누르기 · 쉬기)를 한 번에 하고, `pam-arm rl on` 은 학습한 집기 · 놓기를 켭니다([docs/agent-cli.md](docs/agent-cli.md#several-things-in-a-row), [docs/rl.md](docs/rl.md)).
- **관절 수준 구동.** `pam-arm drive` 는 에이전트가 직접 쓴 관절 동작 전체(관절 6 개, 키프레임 · 시간)를 한 번에 물리로 돌리고, 접촉 · 쥠 · 미끄러짐 · 놓음 · 물체 자세 · 한계 넘음 · 관절 고침을 보고합니다. 요청하면 손목 카메라 사진과 뷰어도.

## 빠른 시작

처음이면 [docs/setup.md](docs/setup.md)(영어)가 윈도우 · 리눅스에서 새로 받은 저장소(CUDA, Rust 만 설치, 나머지는 빌드가 찾거나 받음)부터 시뮬 데모와 실물 팔의 실시간 지도(`pam-arm live`)까지 차례로 안내합니다.

```bash
cargo build --release -p pam-arm -p ondevice      # target/release/pam-arm, target/release/ondevice
target/release/pam-arm models fetch               # 모델 파일 · 팔 메쉬 · 시뮬 물체 받기(SAM 3 는 HF_TOKEN 필요, docs/setup.md)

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
target/release/pam-arm sysid send data/sysid/plan.json --go
target/release/pam-arm sysid fit data/servo_trace/<기록>.jsonl

# 실물 팔, 읽기만: 관절값(7755) · 손목 사진(7756) → 기억 · 뷰어
# (손목 카메라 보정 arm/calib/so101.json 을 읽음. 푸는 법: pam-arm calib, docs/calibration.md)
# 한 명령: pam-arm --live 를 책상 값의 ondevice 에 이어 붙임, 기억 data/memory/desk, 뷰어 8092
target/release/pam-arm live --arm <팔>:7755
```

모델 파일은 git 밖에 있습니다: `pam-arm models` 가 기본 파이프라인에 필요한 파일과 각 파일을 찾은 곳(`$ONDEVICE_MODELS`, 저장소 `models/`, `C:/ondevice/models` 차례)을 보여 주고, `pam-arm models fetch` 가 없는 파일을 받아 바꿉니다([docs/setup.md](docs/setup.md#3-model-files-arm-meshes-and-sim-objects)). 시뮬 자세한 내용: [docs/sim.md](docs/sim.md). 에이전트 명령: [docs/agent-cli.md](docs/agent-cli.md). 뷰어 API 와 기억 폴더 파일: [docs/api.md](docs/api.md). 정답 장면과 견주는 물체 기억 벤치(IoU · 정밀도/재현율/F1 · mAP · 위치 AP · 물체마다 크기 오차): [docs/bench.md](docs/bench.md).

## 결과(시뮬)

| 장면 | 깊이 오차(물체 중앙) | 지도 → 진짜 표면(중앙) | 진짜 표면 덮음(2 cm) | F-점수 2 cm |
|---|---|---|---|---|
| `desk.txt` | 6 mm | 2 mm | 98 % | 98 % |
| `ring.txt` | 12 mm | 2 mm | 75 % | 80 % |

모델 깊이. 모든 장면과 찾은 물체 수: [docs/gate.md](docs/gate.md).

보류해 둔 사실 렌더 장면의 깊이 평가(기본 `da3`): 물체 중앙 4 mm · p90 16 mm, 전체 p90 12 mm, 덮음 97 %.

## 구성

| 경로 | 무엇 |
|---|---|
| `arm/` | `pam-arm`: 손목 카메라 + 관절 → 장면 스트림. 깊이 공급자, 시뮬 책상 · 훑기 · 깊이 평가 · 검사, 에이전트 명령 |
| `kin/` | 손목 D435 가 달린 SO-101 MJCF(`kin/so101/`), 그 기구학, 손목 카메라 모델, IK |
| `gpu/` | 직접 짠 CUDA 커널: C-RADIOv4, Depth Anything 3 깊이와 책상 평면 맞춤, 시뮬 렌더러(`docs/gpu.md`) |
| `infer/` | 직접 짠 CUDA 추론: SAM 3 분할([docs/sam3.md](docs/sam3.md)), AdaPoinTr 모양 완성 |
| [`physics/`](physics/README.md) | 팔 · 책상 · 물체의 물리 엔진과 경로 검사(C++/CUDA, C ABI) |
| `rl/` | 학습한 `focus` · `pick` · `place` 정책의 가중치([docs/rl.md](docs/rl.md)) |
| `vocab/` | 물체 · 구조물 이름과 그 글 벡터 |
| `pipeline/` | `ondevice`: 물체 기억, 점 지도, 장면 그래프, 뷰어 서버 |
| [`slam/`](slam/README.md), `common/`, [`viewer/sgview/`](viewer/sgview/README.md) | 스트림 형식, 공용 조각, 뷰어 페이지 |
| `arm/scenes/` | 시뮬 책상: 지도(`desk`, `ring`, `mix1`, …) · 집기 · 붐비는 책상 · 사람이 옮기는 것 · 서랍과 단추([docs/sim.md](docs/sim.md#scene)) |
| `.claude/skills/pam-sim/` | 시뮬 먼저 루프용 Claude Code 스킬 |

## 라이선스

[PolyForm Noncommercial License 1.0.0](LICENSE.md). 모델 가중치는 각자의 라이선스를 따릅니다(각 모델 카드 참고).
Google Scanned Objects: CC BY 4.0.
