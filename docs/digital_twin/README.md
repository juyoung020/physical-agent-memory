# 디지털 트윈 공부 자료

PAM 이 가려는 방향은 실제 책상을 기억(3D 점 지도 + 물체 모양)으로 옮기고, 물리 세계에서 물체를 옮겨 본 뒤, 같은 경로를 실제 팔로 실행하는 것이다(Real → Sim → Real).
아래는 그 방향의 대표 논문이다. PDF 는 `papers/` 에 있다(git 밖).

## 읽는 순서

1. **개념:** Tao 2019 개관 → Melnik 2025 개관(시각 데이터로 트윈 만들기).
2. **로봇 Real→Sim→Real 의 기본형:** RialTo.
3. **트윈을 실제와 계속 맞추기:** Real-is-Sim, SyncTwin. PAM 의 기억 갱신과 가장 가깝다.
4. **트윈에서 먼저 해 보고 실제로:** Explicit World Model 2026, Agentic Real2Sim. PAM 트윈의 목표와 가장 가깝다.
5. **보이는 모습과 물리를 같이 맞추기:** RoboGSim, PhysTwin, TwinAligner.

## 개념 · 개관

| 논문 | 한 줄 | 링크 |
|---|---|---|
| Grieves, *Digital Twin: Manufacturing Excellence through Virtual Factory Replication* (2014 백서) | "디지털 트윈"이라는 말을 정리한 출발점이다. 실물 · 가상 · 둘을 잇는 데이터 셋으로 정의한다 | 백서(검색: Grieves digital twin white paper 2014) |
| Tao et al., *Digital Twin in Industry: State-of-the-Art*, IEEE TII 2019 | 산업 디지털 트윈 개관이다. 가장 많이 인용된다 | doi:10.1109/TII.2018.2873186 |
| Melnik et al., *Digital Twin Generation from Visual Data: A Survey* (arXiv 2504.13159) | 영상으로 실내의 기하 · 모습 · 동역학 · 물리 · 의미를 복원하는 방법 개관이다 | [arXiv](https://arxiv.org/abs/2504.13159) · `papers/2504.13159.pdf` |

## 로봇 Real → Sim → Real

| 논문 | 한 줄 | PAM 과의 연결 | 링크 |
|---|---|---|---|
| **RialTo** — Torne et al., *Reconciling Reality through Simulation*, RSS 2024 | 실제 데이터 조금으로 시뮬 장면을 만들고, 거기서 강화학습으로 모방 정책을 튼튼하게 만든다(강건성 67 % 이상 향상) | 트윈에서 정책을 다듬는 기본형 | [arXiv 2403.03949](https://arxiv.org/abs/2403.03949) · `papers/2403.03949.pdf` |
| **Real-is-Sim** — Abou-Chakra et al., 2025 | 시뮬레이터(Embodied Gaussians)를 RGB 관측으로 계속 고쳐 실제와 맞춘 채 정책을 시뮬 안에서 돌린다 | 실시간 기억 갱신 = 동적 트윈 | [arXiv 2504.03597](https://arxiv.org/abs/2504.03597) · `papers/2504.03597.pdf` |
| **SyncTwin** — RA-L 2026 (arXiv 2601.09920) | 집는 동안 점구름 분할 + colored-ICP 로 트윈의 물체 상태를 실제와 맞춘다. 가려져도 안전하다 | 가림 처리 · 물체 상태 동기화 | [arXiv](https://arxiv.org/abs/2601.09920) · `papers/2601.09920.pdf` |
| **Explicit World Model** — *Building Explicit World Model for Zero-Shot Open-World Object Manipulation*, 2026 (arXiv 2603.13825) | 환경의 디지털 트윈을 만들고, 물리 시뮬에서 전략을 먼저 시험한 뒤 실제 로봇에 보낸다. 학습 · 시범 없이 새 물체를 다룬다 | 끌어 놓기 → 시뮬 미리보기 → 실행과 같은 흐름 | [arXiv](https://arxiv.org/abs/2603.13825) · `papers/2603.13825.pdf` |
| **Agentic Real2Sim** — 2026 (arXiv 2607.19190) | 시각-언어 에이전트가 DROID 조작 영상을 MuJoCo 트윈(로봇 · 물체 · 과제)으로 바꾼다 | MuJoCo 트윈 + 에이전트. PAM 과 구성이 가장 비슷하다 | [HF](https://huggingface.co/papers/2607.19190) · `papers/2607.19190.pdf` |
| **Digital Cousins (ACDC)** — Dai et al., CoRL 2024 | 똑같은 복제 대신 기하 · 의미가 비슷한 "사촌" 장면 여럿을 만들어 정책을 튼튼하게 한다 | 트윈 하나에 과적합하지 않기 | [PMLR](https://proceedings.mlr.press/v270/dai25a.html) · [digital-cousins.github.io](https://digital-cousins.github.io) |

## 보이는 모습 + 물리 맞추기

| 논문 | 한 줄 | 링크 |
|---|---|---|
| **RoboGSim** — 2024/2025 (arXiv 2411.11839) | 가우시안 스플래팅으로 장면을 복원하고, 트윈 빌더 · 장면 조합 · 상호작용 엔진으로 Real2Sim2Real 을 한다 | [arXiv](https://arxiv.org/abs/2411.11839) · `papers/2411.11839.pdf` |
| **PhysTwin** — Jiang et al., ICCV 2025 | 상호작용 영상에서 변형 물체를 스프링-질량 모델로 복원한다. 실시간 상호작용 트윈이다 | [arXiv 2503.17973](https://arxiv.org/abs/2503.17973) · `papers/2503.17973.pdf` |
| **TwinAligner** — 2025 (arXiv 2512.19390) | 보이는 모습과 동역학을 같이 맞추는 물리 기반 Real2Sim2Real 이다. 3DGS 방식이 모습만 맞추고 동역학을 놓친다는 점을 짚는다 | [arXiv](https://arxiv.org/abs/2512.19390) · `papers/2512.19390.pdf` |

## 참고 — 산업 쪽

- **테슬라 FSD v15 Reality View** (2026-11): 주행 모델이 차 위 가상 카메라 시점의 장면을 직접 생성해 보여 준다. 화면을 누르면 그 지점으로 간다. PAM 뷰어의 탭 → 요청(`/api/intent`)이 같은 생각이다.
- **테슬라 신경망 월드 시뮬레이터** (2025-10, ICCV 발표): 실제 주행 데이터로 학습한 생성 모델이 행동에 맞춰 영상을 만들어 낸다. FSD 와 옵티머스를 닫힌 고리로 시험한다.
