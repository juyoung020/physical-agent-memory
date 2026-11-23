# PAM 벤치: 장기 기억이 팔을 실제로 낫게 하는가

[English](README.md)

실제 SO-101 팔(손목 카메라 하나)의 기록으로 한 절제 실험. 모든 조건이 같은 기록 · 같은 한 장 인식(SAM 3 글 프롬프트 → 자기 마스크
거르기 → 책상 발자국) · 같은 팔 시간 모형을 쓰므로 조건 사이의 차이는 기억뿐이다. 모두 기록을 다시 넣어 돌리고, 팔은 읽기만 한다.

## 요약

지금 코드(HEAD `pam` 으로 기록을 다시 넣은 재생)에서 잰 값. 지우개 집기 기록 44 에피소드의 **시야 밖 시작 203 개**(기록 시작 27 +
쓸기 시작 자세 176, 잰 정답)에서 PAM 은 **74 %(95 % 구간 67–80), 중앙값 3.7 초 · 카메라 보기 3 장**에 찾고, 기억 없이 같은 인식으로는
**41 %(34–49), 13.5 초 · 8 장**이다: **+33 점, 3.7 배 빠르고 보기 2.7 배 적다**. 기록 시작 27 개만: 81 %(62–91) 대 57 %(39–74).
집게가 닫히기 직전 기억에서 낸 **잡기 계획**은 허용 범위(중심 ≤ 1.5 cm, 닫는 축 ≤ 15°, 폭 27 ± 5 mm) 안이 52 %, 지금 사진 한 장으로는 25 %.
`memory/src/query.rs` 의 **질의 순위 수정**으로 같은 에피소드에서 기억만으로 답하기가 10 % → 64 %, PAM 전체 방침이 55 % → 78 %.
**LLM 에이전트**(Claude Haiku 5.5 · Sonnet 5.5, 이전 1 일차 기억)는 PAM 도구로 과제당 사진 1.4–1.7 장(기억 없이 3.2–3.5 장)으로 답하고
1.2–2.2 배 빠르며 성공당 비용이 3–4 배 낮다. 이 책상에서 물체가 이미 보일 때, 낱말이 기억 속 이름이 아닐 때, 새 물체일 때는 PAM 이
돕지 않고, 이 재생들에서는 재시작을 넘는 지속도 차이를 만들지 않았다(아래).

![지우개: 성공](../docs/results/bench_eraser_success.png)
![지우개: 시간](../docs/results/bench_eraser_time.png)

## 규약

### 데이터

| 묶음 | 무엇 | 정답 |
|---|---|---|
| `real_demo/eraser_1123` | 스크립트 집기 에피소드 44 개(30 Hz 손목 사진 + 관절), 에피소드 사이에 지우개를 옮김, 시작 자세 `home` · `perturbed` · `look_away` | 에피소드마다 잰 지우개 중심 · 짧은 축(`meta.json`) |
| `real_depth/sweep_1123`(W1) · `sweep_1123b`(W2) | 어수선한 책상을 정지해서 두 번 쓸기, 책상을 보는 사진 277 · 274 장 | 검출 합의: 같은 이름 SAM 3 검출이 3 cm 안에 5 장 넘게, 그 자리가 보인 사진의 절반 넘게(물체 17 · 19 개) |

인식은 한 번 캐시하고(`pam-bench percept`, 2,605 장, 함께 쓰는 GPU 에서 장당 중앙값 194 ms) 모든 실험은 그 캐시를 CPU 로 읽는다.
그래서 실행은 결정적이고 GPU 를 쓰지 않는다.

### 조건

| | 기억 | 방침 |
|---|---|---|
| **A** 기억 없음 | 없음 | 지금 사진을 보고, 없으면 둘러보기 자세(팔이 볼 수 있는 책상의 95 % 를 덮는 탐욕 최소 집합: 쓸기마다 10 자세)를 관절 거리 가까운 순으로 돌며 질의 이름의 첫 검출에서 멈춤 |
| **B** PAM | PAM 기억 폴더(물체 · 벡터 · 기록) | 지금 사진을 보고, 없으면 기억 질의(`/api/query` 와 같은 코드, 중앙값 7 ms) → 1–3 위 후보를 보는 자세로 가서 검출로 확인(지우개는 기억 자리에서 최대 3 장). 다 틀리면 A 처럼 둘러보고, 그래도 없으면 기억 1 위를 "가려졌을 수 있음"으로 답함 |
| **B (답만)** | 같음 | 기억 1 위, 카메라 보기 없음 |
| **C** PAM, 지속 없음 | 재시작 때 지움 | B 와 같은 방침, 기억은 이번 세션 것만 |

팔 시간 모형: 이동 = 가장 많이 도는 관절 / 0.44 rad/s(스크립트 데모에서 잰 관절 속도 중앙값) + 멈춤 0.5 s, 보기마다 잰 인식
시간(194 ms). 관절 이동량 = 관절 변화 절댓값 합, 카메라 경로 = 카메라가 움직인 거리.

### 과제군

| # | 과제군 | 출처 | 방법 |
|---|---|---|---|
| 1 | 지금 보이는 물체 | 지우개 에피소드 17 · 쓸기 51 | 시작 사진의 책상 발자국 안에 물체 |
| 2 | 지금 시야 밖 | 지우개 에피소드 27(`look_away` 시작 전부 포함) · 쓸기 51 | 시작 보기에 물체 없음 |
| 3 | 가려짐(전에 봤고 지금 숨음) | 쓸기, **흉내** 36 | 그 이름 검출을 모든 사진에서 뺌, 기억에는 남음 |
| 4 | 마지막으로 본 뒤 옮겨짐 | 3 cm 넘게 옮긴 지우개 에피소드 11 · W1 자리와 3 cm 넘게 다른 W2 물체 48 | B 는 앞 기억, W2 과제는 W1 세션 기억 |
| 4b | 지난 세션 뒤 새로 놓임 | W1 에 같은 이름이 25 cm 안에 없는 W2 물체 18 | |
| 5 | 재시작 · 다음 날 | +1 일로 재시작한 뒤 지우개 에피소드 22–25(4) · 그대로 있던 W2 물체 48 | B 는 어제 기억을 읽고, C 는 빈 기억에서 |
| 6 | 속성 · 거르기("흰 물체 전부", "45 mm 넘는 것", "집을 수 있는 것") | W1 | 정답 물체와 집합 정밀도 · 재현율 |
| 7 | 찾기 → 잡기 계획 | 지우개 에피소드 44 | B: 질의가 지우개를 고르면 기억의 잡기(여러 시점 모양), A: 닫기 직전 마지막 사진의 발자국 |
| 8 | 대명사 후속("그거 집을 수 있어?") | LLM 만 | |
| – | 질의 10 개 잇달아 | W2, 무작위 순서 5 번 | B · C 는 세션 안에서 기억이 쌓임 |

과제군 1–5 의 지우개 찾기는 정답은 재었지만 그 순간 모든 둘러보기 자세의 사진은 없으므로 둘러보기를 **흉내** 낸다: 지우개가 그
자세의 책상 발자국 안이고 검출기가 맞히면(확률 0.42 = 보기 안 데모 사진 436 장에서 잰 "white eraser" 재현율, 오차는 잰 한 장 오차에서
뽑음) 찾고, A 는 그 쓸기 사진의 같은 이름 닮은 물체에 속는다. 에피소드마다 10 번 굴리고, 신뢰 구간은 서로 다른 과제 수로 낸다.
쓸기 과제군은 실제 사진 · 실제 검출만 쓴다.

### 지표

- 성공: 답이 물은 이름의 정답 물체에서 2 cm 안(지우개는 잰 중심)
- 확인된 답까지 시간, 카메라 보기 수, 관절 이동량(rad), 카메라 경로(m)
- 잡기: 잰 지우개(72 × 27 × 12 mm) 대비 중심 · 닫는 축 · 폭 오차
- LLM: 성공, 도구 호출, 사진 수, 입력 · 출력 토큰, 과제당 · 성공당 달러(응답마다 `usage`)

## 결과

이번 실행의 출처: 이 벤치의 인식 캐시와 HEAD `pam` 으로 돌린 재생(`bench/memories.sh`: 1 일차 · 재시작 +1 일 · 지속 없음 · W1 · W2 · 재시작 지점 11 · 22). 

<!-- RESULTS -->
**지우개, 실제 에피소드 44 개, 잰 정답** (에피소드마다 10 번 굴림, `tasks` = 에피소드 수 또는 에피소드 × 시작 자세, 구간은 시작 자세를 독립으로 봄)

| Task family | Condition | tasks | Success (95 % CI) | Median time (s) | Median views | Median joint travel (rad) | Median camera path (m) |
|---|---|---|---|---|---|---|---|
| 1 visible now | A no memory | 17 | 64 % (40–82) | 16.01 | 8 | 11.49 | 0.83 |
| 1 visible now | B PAM | 17 | 85 % (62–95) | 2.24 | 2 | 1.62 | 0.03 |
| 1 visible now | C PAM, no persistence | 17 | 88 % (65–96) | 1.97 | 2 | 1.33 | 0.06 |
| 1 visible now | B PAM (answer only) | 17 | 65 % (41–83) | 0.00 | 0 | 0.00 | 0.00 |
| 2 out of view | A no memory | 27 | 57 % (39–74) | 13.57 | 8 | 8.43 | 0.77 |
| 2 out of view | B PAM | 27 | 81 % (62–91) | 3.56 | 3 | 2.95 | 0.18 |
| 2 out of view | C PAM, no persistence | 27 | 81 % (62–91) | 3.56 | 3 | 2.95 | 0.18 |
| 2 out of view | B PAM (answer only) | 27 | 67 % (48–81) | 0.00 | 0 | 0.00 | 0.00 |
| 2 out of view (sweep start poses) | A no memory | 176 | 41 % (34–49) | 13.53 | 8 | 9.53 | 0.76 |
| 2 out of view (sweep start poses) | B PAM | 176 | 74 % (67–80) | 3.69 | 3 | 2.66 | 0.13 |
| 2 out of view (sweep start poses) | C PAM, no persistence | 176 | 74 % (67–80) | 3.70 | 3 | 2.65 | 0.13 |
| 2 out of view (sweep start poses) | B PAM (answer only) | 176 | 66 % (59–73) | 0.00 | 0 | 0.00 | 0.00 |
| 4 moved since last seen | A no memory | 11 | 56 % (29–80) | 3.11 | 3 | 1.69 | 0.15 |
| 4 moved since last seen | B PAM | 11 | 71 % (42–89) | 2.68 | 2 | 1.11 | 0.02 |
| 4 moved since last seen | C PAM, no persistence | 11 | 71 % (42–89) | 2.68 | 2 | 1.11 | 0.02 |
| 4 moved since last seen | B PAM (answer only) | 11 | 9 % (2–38) | 0.00 | 0 | 0.00 | 0.00 |
| 5 after restart (next day) | A no memory | 8 | 55 % (25–82) | 6.41 | 4 | 5.17 | 0.38 |
| 5 after restart (next day) | B PAM | 8 | 76 % (42–93) | 2.68 | 2 | 2.04 | 0.05 |
| 5 after restart (next day) | C PAM, no persistence | 8 | 76 % (42–93) | 2.68 | 2 | 2.04 | 0.05 |
| 5 after restart (next day) | B PAM (answer only) | 8 | 38 % (14–69) | 0.00 | 0 | 0.00 | 0.00 |
| 7 find → grasp plan | A no memory | 44 | 25 % (15–39) | 0.19 | 1 | 0.00 | 0.00 |
| 7 find → grasp plan | B PAM | 44 | 52 % (38–66) | 0.00 | 0 | 0.00 | 0.00 |

**책상 전체, 실제 쓸기 2 번, 검출 합의 정답** (모든 자세에서 실제 사진 · 실제 검출)

| Task family | Condition | tasks | Success (95 % CI) | Median time (s) | Median views | Median joint travel (rad) | Median camera path (m) |
|---|---|---|---|---|---|---|---|
| 1 visible now | A no memory | 108 | 76 % (67–83) | 0.19 | 1 | 0.00 | 0.00 |
| 1 visible now | B PAM | 108 | 69 % (59–77) | 0.19 | 1 | 0.00 | 0.00 |
| 1 visible now | B PAM (answer only) | 108 | 67 % (57–75) | 0.00 | 0 | 0.00 | 0.00 |
| 2 out of view | A no memory | 108 | 69 % (59–77) | 4.69 | 3 | 3.53 | 0.23 |
| 2 out of view | B PAM | 108 | 67 % (57–75) | 5.13 | 3 | 4.03 | 0.20 |
| 2 out of view | B PAM (answer only) | 108 | 67 % (57–75) | 0.00 | 0 | 0.00 | 0.00 |
| 3 occluded (emulated) | A no memory | 72 | 0 % (0–5) | 12.81 | 7 | 8.64 | 0.63 |
| 3 occluded (emulated) | B PAM | 72 | 14 % (8–24) | 7.00 | 4 | 6.33 | 0.38 |
| 3 occluded (emulated) | B PAM (answer only) | 72 | 50 % (39–61) | 0.00 | 0 | 0.00 | 0.00 |
| 4 moved since last seen | A no memory | 48 | 38 % (25–52) | 4.47 | 3 | 3.60 | 0.20 |
| 4 moved since last seen | B PAM | 48 | 56 % (42–69) | 2.84 | 2 | 2.39 | 0.12 |
| 4 moved since last seen | C PAM, no persistence | 48 | 38 % (25–52) | 4.49 | 3 | 3.60 | 0.20 |
| 4 moved since last seen | B PAM (answer only) | 48 | 12 % (6–25) | 0.02 | 0 | 0.00 | 0.00 |
| 4b new since last session | A no memory | 18 | 89 % (67–97) | 12.25 | 7 | 9.41 | 0.63 |
| 4b new since last session | B PAM | 18 | 89 % (67–97) | 21.27 | 10 | 17.19 | 1.07 |
| 4b new since last session | C PAM, no persistence | 18 | 89 % (67–97) | 12.28 | 7 | 9.41 | 0.63 |
| 4b new since last session | B PAM (answer only) | 18 | 100 % (82–100) | 0.11 | 0 | 0.00 | 0.00 |
| 5 after restart (next day) | A no memory | 48 | 65 % (50–77) | 2.67 | 2 | 2.08 | 0.14 |
| 5 after restart (next day) | B PAM | 48 | 81 % (68–90) | 2.53 | 2 | 1.80 | 0.09 |
| 5 after restart (next day) | C PAM, no persistence | 48 | 65 % (50–77) | 2.70 | 2 | 2.08 | 0.14 |
| 5 after restart (next day) | B PAM (answer only) | 48 | 25 % (15–39) | 0.02 | 0 | 0.00 | 0.00 |
| session (10 queries in a row) | A no memory | 6 | 80 % (41–96) | 2.19 | 2 | 1.67 | 0.12 |
| session (10 queries in a row) | B PAM | 6 | 78 % (39–95) | 2.94 | 1 | 2.14 | 0.13 |
| session (10 queries in a row) | C PAM, no persistence | 6 | 70 % (33–92) | 2.56 | 1 | 2.11 | 0.15 |
<!-- /RESULTS -->

### 속성 질의 (W2, 3 cm 안 집합 맞춤)

<!-- ATTR -->
| Query | Truth objects | A: precision / recall / F1 | A: views, time | B: precision / recall / F1 | B: views, time |
|---|---|---|---|---|---|
| 흰 물체 전부 (all white objects) | 6 | 0.29 / 1.00 / 0.45 | 11, 24.0 s | 0.42 / 0.67 / 0.51 | 0, < 0.01 s |
| 45 mm 넘는 것 (longer than 45 mm) | 8 | 0.56 / 0.75 / 0.64 | 11, 24.0 s | 0.62 / 0.75 / 0.68 | 0, < 0.01 s |
| 집을 수 있는 것: 짧은 변 < 40 mm (graspable, short side < 40 mm) | 16 | 0.38 / 0.81 / 0.52 | 11, 24.0 s | 0.59 / 0.75 / 0.66 | 0, < 0.01 s |
<!-- /ATTR -->

### LLM 에이전트 (Claude, 원시 HTTP 도구 고리)

과제: W1 에서 가장 잘 보인 이름 6 개를 그 물체가 안 보이는 시작 자세에서 찾기(한국어 · 영어 지시), 대명사 후속 질문 하나
("그거 이 집게로 집을 수 있어?"), W2 에서 어제 기억으로 같은 찾기. A 는 `look(view)`(둘러보기 자세의 실제 손목 사진,
384 × 288 JPEG) 와 `pixel_to_desk(view, u, v)`, B 는 거기에 `pam_query` · `pam_brief` 를 더함. 모델 `claude-haiku-5-5`(effort low) ·
`claude-sonnet-5-5`(effort medium), `anthropic-version: 2026-10-21`, 엄격한 도구 스키마, 서버 쪽 대체 모델.

| Task family | Model | Condition | tasks | Success ≤ 2 cm | ≤ 3 cm | Median time (s) | Mean images | Mean tool calls | Mean tokens in / out | Mean cost per task | Cost per success |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 out of view | claude-haiku-5-5 | A no memory | 6 | 17 % | 17 % | 7.6 | 3.5 | 4.5 | 8542 / 797 | $0.0013 | $0.0075 |
| 2 out of view | claude-haiku-5-5 | B PAM | 6 | 33 % | 67 % | 6.3 | 1.7 | 3.5 | 7141 / 654 | $0.0010 | $0.0031 |
| 2 out of view | claude-sonnet-5-5 | A no memory | 6 | 17 % | 17 % | 10.4 | 3.2 | 4.0 | 6641 / 503 | $0.0183 | $0.1099 |
| 2 out of view | claude-sonnet-5-5 | B PAM | 6 | 33 % | 67 % | 4.7 | 1.7 | 3.2 | 8206 / 375 | $0.0202 | $0.0605 |
| 5 after restart (next day) | claude-haiku-5-5 | A no memory | 7 | 0 % | 0 % | 8.7 | 2.4 | 3.4 | 5726 / 655 | $0.0009 | – |
| 5 after restart (next day) | claude-haiku-5-5 | B PAM | 7 | 29 % | 71 % | 6.0 | 1.3 | 3.4 | 8454 / 731 | $0.0012 | $0.0042 |
| 5 after restart (next day) | claude-sonnet-5-5 | A no memory | 7 | 0 % | 0 % | 9.9 | 3.6 | 4.4 | 7611 / 526 | $0.0205 | – |
| 5 after restart (next day) | claude-sonnet-5-5 | B PAM | 7 | 14 % | 57 % | 8.2 | 1.7 | 3.1 | 7882 / 397 | $0.0197 | $0.1381 |
| 8 pronoun follow-up | claude-haiku-5-5 | A no memory | 2 | 0 % | 0 % | 14.8 | 5.0 | 6.0 | 14579 / 1277 | $0.0021 | – |
| 8 pronoun follow-up | claude-haiku-5-5 | B PAM | 2 | 0 % | 0 % | 7.2 | 1.0 | 2.5 | 6090 / 638 | $0.0009 | – |
| 8 pronoun follow-up | claude-sonnet-5-5 | A no memory | 2 | 0 % | 0 % | 13.2 | 4.0 | 5.0 | 10278 / 992 | $0.0305 | – |
| 8 pronoun follow-up | claude-sonnet-5-5 | B PAM | 2 | 0 % | 50 % | 7.1 | 1.0 | 3.0 | 5664 / 612 | $0.0175 | – |

Total API spend for these rows: $0.643

| Model | Condition | tasks | Success | Mean images | Cost per task | Cost per success |
|---|---|---|---|---|---|---|
| claude-haiku-5-5 | A no memory | 15 | 7 % | 3.2 | $0.0012 | $0.0180 |
| claude-haiku-5-5 | B PAM | 15 | 27 % | 1.4 | $0.0011 | $0.0041 |
| claude-sonnet-5-5 | A no memory | 15 | 7 % | 3.5 | $0.0209 | $0.3141 |
| claude-sonnet-5-5 | B PAM | 15 | 20 % | 1.6 | $0.0196 | $0.0980 |

성공 판정은 책상 표와 같은 검출 합의 정답을 씀. PAM 기억 자리는 그 정답과 2–3 cm 다른 경우가 많아(같은 물체의 다른 추정) 3 cm 열을 함께 둠. 연기 시험 포함 총 API 비용 $0.645.

![LLM cost](../docs/results/bench_llm_cost.png)

### PAM 이 돕지 않는 곳

- **물체가 이미 보일 때:** A 와 B 가 같게 시작한다(사진 한 장, 0.19 초). 기억이 더하는 것이 없고, 책상에서는 B 가 기억 후보를 따라가느라
  조금 낮다(69 % 대 76 %).
- **책상, 시야 밖:** 같은 세션 기억으로 B 가 A 보다 낫지 않고(67 % 대 69 %) 느리다(중앙값 5.1 초 대 4.7 초). 기억만으로 답해도 보기 없이
  같은 67 %.
- **새 물체**(앞 세션에서 못 본 것): B 가 A 보다 느리다(21.3 초 대 12.3 초). 틀린 후보를 확인한 뒤 같은 둘러보기를 한다.
- **재시작 · 다음 날:** 이 재생들에서 C(재시작 때 기억 지움)가 B 와 같다. 재시작 지점 22 에서는 지속 없는 재생도 첫 과제 전에 두 번째
  쓸기를 이미 봤고, 재시작 지점 11 에서는 다시 읽은 어제 기억이 19.6 cm 떨어진 물체를 1 위로 내 B 도 C 와 같은 둘러보기로 갔다.
  1 일차 → 다음 날 질의 정확도는 20/22 → 16/22(아래 표: 맞는 물체 2–3 cm 3, 닮은 물체 1 위 1, 지우개가 팔이 거의 못 본 자리로 15 cm 옮겨짐 2).
- **기억만으로 답하기**는 지우개 시야 밖 66 %(실패는 대부분 "마지막으로 본 뒤 옮겨짐"), 옮긴 뒤 12 %. PAM 의 이득은 기억 + 확인 보기 한 장에서 나온다.
- **가려짐(흉내):** 기억만으로 50 %, B 전체 방침은 14 %: 둘러보다 같은 이름 닮은 물체에서 멈춰 "가려졌을 수 있음" 답까지 가지 못한다.
  A 는 답하지 못한다(0 %).
- **질의 10 개 잇달아:** B 78 % 대 A 80 %. 앞 질의가 남긴 자세에서 대부분 보인다.
- **LLM:** 과제당 비용은 두 조건이 같다(384 × 288 사진은 약 150 토큰, PAM 의 JSON 답은 그보다 김). 절약은 *성공당*. 칸마다 15 과제라
  신뢰도는 낮고, 이전 1 일차 기억을 썼다.
- **정답:** 책상 결과는 검출 합의에 기댄다. SAM 3 는 쓸기 사진 대부분에서 실제 지우개를 "white block", 다른 흰 물체를 "white eraser" 로 부른다.
- **흉내:** 지우개 둘러보기는 기하 보임 × 잰 재현율(보기 사이 검출 독립 가정), 가려짐은 물체를 덮는 대신 검출을 뺀다.
- **아직 재지 않음:** 이 벤치 안의 물리 트윈 사전 확인. 잡기 가능성은 잰 지우개로 채점했다.

### 실패 원인(B PAM)

실패한 B 과제마다 경로에서 주원인 하나를 붙인다: 지금 사진 검출이 닮은 물체였음 · 기억 자리 확인 보기에서 검출을 놓침 · 기억에 맞는
물체가 있는데 질의가 다른 물체를 1 위로 냄 · 기억이 낡음(마지막으로 본 뒤 옮겨짐) · 그 낱말의 기억 물체가 없음(이름 불일치) · 맞는
물체지만 2 cm 넘게 벗어남(자세 · 발자국) · 가려짐.

<!-- CAUSES -->
| Group | Condition | Failures | Cause | Share |
|---|---|---|---|---|
| eraser (real GT) | B PAM | 591 | look-alike accepted (current frame) | 52 % |
| eraser (real GT) | B PAM | 591 | location error > 2 cm (pose / footprint) | 28 % |
| eraser (real GT) | B PAM | 591 | detection missed at the remembered place | 13 % |
| eraser (real GT) | B PAM | 591 | memory stale (eraser moved since last seen) | 3 % |
| eraser (real GT) | B PAM | 591 | ranking wrong (memory had it, top-1 is another object) | 3 % |
| eraser (real GT) | B PAM (answer only) | 900 | memory stale (eraser moved since last seen) | 82 % |
| eraser (real GT) | B PAM (answer only) | 900 | location error > 2 cm (pose / footprint) | 12 % |
| eraser (real GT) | B PAM (answer only) | 900 | ranking wrong (memory had it, top-1 is another object) | 6 % |
| desk (consensus GT) | B PAM | 164 | look-alike accepted (same-label detection elsewhere) | 67 % |
| desk (consensus GT) | B PAM | 164 | location error > 2 cm (pose / footprint) | 11 % |
| desk (consensus GT) | B PAM | 164 | name mismatch (no memory object for the word) | 10 % |
| desk (consensus GT) | B PAM | 164 | detection missed at the remembered place | 7 % |
| desk (consensus GT) | B PAM | 164 | occluded | 5 % |
| desk (consensus GT) | B PAM (answer only) | 186 | ranking wrong / name points to another object | 35 % |
| desk (consensus GT) | B PAM (answer only) | 186 | location error > 2 cm (pose / footprint) | 29 % |
| desk (consensus GT) | B PAM (answer only) | 186 | name mismatch (no memory object for the word) | 23 % |
| desk (consensus GT) | B PAM (answer only) | 186 | occluded, memory top-1 is another object | 13 % |
<!-- /CAUSES -->

### 반사실(지우개 시야 밖, 기록 시작 + 쓸기 시작)

줄마다 같은 시뮬(같은 에피소드 · 같은 굴림)에서 하나만 바꿨다.

<!-- WHATIF -->
| What if | A no memory | B PAM | B PAM (answer only) |
|---|---|---|---|
| as measured | 43 % (13.6 s) | 75 % (3.6 s) | 66 % (0.0 s) |
| current-frame detection checked against memory | 43 % (13.6 s) | 85 % (3.9 s) | 66 % (0.0 s) |
| confirmed view fused into memory (answer = fused position) | 43 % (13.6 s) | 72 % (3.6 s) | 66 % (0.0 s) |
| query ranking fixed | 43 % (13.6 s) | 76 % (3.6 s) | 68 % (0.0 s) |
| detector recall 0.42 → 0.80 | 68 % (9.0 s) | 78 % (3.2 s) | 66 % (0.0 s) |
| all four | 68 % (9.0 s) | 86 % (3.3 s) | 68 % (0.0 s) |
<!-- /WHATIF -->

### 질의 수정 전 · 후(지우개 0–21, 시야 밖, 같은 굴림)

<!-- CMP -->
| Memory / code | eps | B PAM | B PAM (answer only) | B PAM + current frame checked against memory |
|---|---|---|---|---|
| session-1 SAM 3 memory, query code before the ranking fix (replay 02:52) | 0–21 | 55 % (14.6 s) | 10 % (0.0 s) | 62 % (18.3 s) |
| same data, replay 03:46 (code of that time) | 0–21 | 78 % (3.8 s) | 59 % (0.0 s) | 87 % (4.0 s) |
| same data, HEAD replay | 0–21 | 78 % (3.7 s) | 64 % (0.0 s) | 87 % (3.9 s) |
<!-- /CMP -->

### 다음 날 질의가 덜 맞는 까닭(집게가 닫히기 직전 1 위)

<!-- DAY -->
| Day | Episodes | Top-1 within 2 cm | Right object, 2–3 cm off | Other object ranked first | Not observed at the new place (moved, ≤ 1 observation) | Other |
|---|---|---|---|---|---|---|
| 1 (session 1) | 22 | 20 | 2 | 0 | 0 | 0 |
| 2 (restart, +1 day) | 22 | 16 | 3 | 1 | 2 | 0 |
<!-- /DAY -->

### 모듈별 수정(잰 효과 순)

| # | 수정 | 모듈 | 없애는 실패 | 잰 · 예상 효과 |
|---|---|---|---|---|
| 1 | 지금 사진 검출을 받기 전에 기억과 맞춰 봄: 확신 높은 기억 1 위에서 5 cm 넘게 떨어진 같은 이름 검출은 닮은 물체로 보고 기억 자리부터 확인 | 스킬 · 에이전트 방침(`integration/skills/memory.md`, `agent/`) | 닮은 물체 받아들임(지우개 실패 원인 1 위) | <!--G-->B 75 → 85 %<!--/G--> |
| 2 | 질의 순위: 굳은 같은 이름 물체의 `last_seen` 자리를 다른 물체의 `habitual` 자리보다 앞에, 자주 있던 곳은 그 물체 자신이 `moved` · `occluded` 일 때만 · 오래될수록 줄임, 이름 표의 크기 사전(지우개 ≈ 70 × 25 mm, 주사위 22 × 15 mm), 재식별 합치기의 크기 문턱을 엄격히 | `memory/src/query.rs`, `memory/src/lib.rs` | 순위 틀림(1 일차 기억에서 기억에 지우개가 있던 13 번 중 11 번) | <!--R-->이 저장소의 수정 전 → 후: 답만 10 → 64 %, B 55 → 78 %(아래 표), 순위를 완전히 맞추면 1–2 점 더<!--/R--> |
| 3 | 찾는 물체의 SAM 3 재현율: 질의 낱말을 동적 프롬프트로, 확인 자세에 멈추자마자 키 사진, 기억 자리 둘레 2 배 잘라 분할, 프롬프트별 문턱 | `vision/src/sam3.rs`, `pam/src/segq.rs`, `pam/src/pipe.rs` | 기억 자리에서 검출 놓침 · 둘러보기 놓침(A 도 좋아짐) | <!--C-->B 75 → 78 %, A 43 → 68 %<!--/C--> |
| 4 | 이름: 마스크를 낸 SAM 3 프롬프트를 강한 이름 투표로, 가까운 말 별칭(`box|상자,박스,container,통`), 질의가 프롬프트 이름에도 맞춤, 일치 문턱을 넘는 후보가 없으면 그렇다고 하고 낱말을 프롬프트로 더해(`/api/prompts?add=`) 둘러봄, 찾으면 `/api/label` 로 사용자 낱말을 붙임 | `vocab/desk.txt`, `pam/src/pipe.rs`(이름 투표), `memory/src/query.rs` | 이름 불일치 | 낱말의 기억 물체가 없는 책상 실패: <!--N-->B 의 10 %, 답만의 23 %<!--/N--> |
| 5 | 자리: 발자국에 물체 높이 반영(지우개 12 mm, 지금 평면 6 mm), 확인되면 ChArUco 보정(`PAM_CALIB`)을 기본으로, 확인 보기 + 기억 광선으로 중심 삼각 측량 | `kin/`, `memory/src/geom.rs`, `slam/` | 2 cm 넘는 자리 오차(자세 · 발자국) | 검증: 정지 지우개 퍼짐 2.0 cm 중 자세 기인 치우침 1.1 cm, 치우침을 없애면 대부분 2 cm 안 |

확인 보기를 기억 자리에 합쳐 답하는 것(한 장 검출 대신)은 이 데이터에서 도움이 없었다(반사실 "confirmed view fused into memory").

![책상: 성공](../docs/results/bench_desk_success.png)
![책상: 시간](../docs/results/bench_desk_time.png)
![LLM 비용](../docs/results/bench_llm_cost.png)

## 다시 돌리기

명령은 [README.md](README.md#reproduce) 와 같다(인식 캐시 → PAM 재생 → 기억 질의 · 글 벡터 캐시 → `pam-bench run` → `pam-bench llm`).
재사용 기억으로 돌릴 때는 `BENCH_EVAL_DIR` · `BENCH_QUERIES` · `BENCH_MEM_W1` · `BENCH_MEM_W2` · `BENCH_MEM_A` · `BENCH_ATTR_MEM` ·
`BENCH_ATTR_WORLD` 를 둔다(`data/bench/reuse.env`).

## 자동 리셋이 들어간 실물 팔 규약(사용자 승인 뒤에만)

PAM 은 읽기만 한다(7755 상태 · 7756 사진). 팔은 이 코드가 아니라 운영자의 검증된 스크립트 집기 · 놓기로 움직인다
(`skillarm/vla/runs/real/scripted_eraser_1123d` 방법: 책상 평면 위치 → 9 cm · 4.5 cm 에서 다시 보기 → 움직이는 집게 쪽 약 2 cm 오프셋으로
짧은 변 IK → 닫기 → 10 cm 들기).

**장면.** 검은 매트, 지우개(72 × 27 × 12 mm), 닮은 물체(흰 주사위 둘 · 흰 블록), 테이프 · 펜, 가림 시행용 돋보기. 놓는 영역은 로봇
베이스 기준 x 0.15–0.30 m, y −0.12–0.10 m, 다른 물체에서 6 cm 넘게, 집게를 세운 IK 작업 공간 안.

**한 시행(약 60 초).**

| 단계 | 무엇 | 시간 |
|---|---|---|
| 1 리셋 | 지우개는 이미 집게에 있음(앞 시행에서, 또는 B 방침으로 다시 집음). 2 cm 격자에서 뽑은 무작위 자리 위로 가서 1.5 cm 까지 내리고 열고 8 cm 물러남. 명령한 놓기 자세가 정답(놓기 오차는 한 번 잼: 10 번, 자) | 12 초 |
| 2 장면 | 시야 밖: 그 자리를 안 보는 시작 자세(`look_away` 좌 · 우), 가림: 운영자가 돋보기로 덮음(손, 기록), 옮겨짐: 추가 없음(PAM 이 다른 곳에서 봤던 지우개를 놓았으므로), 다음 날: 5 번째 시행마다 같은 `--mem` 으로 PAM 재시작 | 3 초 |
| 3 명령 | "지우개 집어 줘" → 조건 A 또는 B(4 개씩 ABBA) | – |
| 4 찾기 | A: 둘러보기 자세(`data/bench/survey_poses.json`)를 가까운 순으로, 이번 사진 검출만 읽음(`GET /api/overlay`). B: `GET /api/query?q=지우개&k=3` → 후보 1 의 `view` 틱 → `/api/overlay` 로 확인(최대 3 장) → 다음 후보 → 둘러보기 | 2–25 초 |
| 5 집기 | B 는 `GET /api/grasp?id=<id>`, A 는 그 사진 발자국으로 검증된 스크립트 집기 | 10 초 |
| 6 판정 | 10 cm 들고 2 초 유지. 성공 = 집게가 완전히 닫힌 값보다 60 틱 넘게 덜 닫혀 멈추고 부하 300 넘음(d 실행: 1527 틱, 부하 450) **그리고** 든 뒤 손목 사진에서 두 집게 사이에 물체(PAM 이 `held` 로 표시, `GET /api/object/<id>` 상태). 다른 물체 = 쥔 물체 번호가 지우개가 아님 | 3 초 |
| 7 다음 | 성공: 쥔 지우개로 바로 다음 시행 1 단계. 실패: B(기억 + 확인)로 다시 집기, 60 초 제한, 넘으면 운영자 호출 | – |

조건마다 20 회(시야 밖 8 · 옮겨짐 4 · 가림 4 · 다음 날 4), 모두 40 회 ≈ 45 분.

**안전.** 기존 가드 유지: 명령마다 최대 0.10 rad, 움직이기 전 경로 시뮬, 계획된 책상 관통 2 mm 넘거나 링크 사이 5 mm 안이면 정지, 집게
전류 제한, 작업 상자 x 0.08–0.40 m · |y| ≤ 0.20 m · 집게 끝 z ≥ 책상 + 5 mm, 운영자는 비상 정지 앞 · 팔 닿는 범위 밖, 3 번 잇달아
실패하면 멈춤, 10 회마다 홈 자세 관절값으로 어깨 처짐 확인(재연결 30 번에 0.22 rad 처진 적 있음).

**기록**(시행마다 `data/bench/real_trials.csv`):
`trial,cond,scenario,place_x,place_y,start_pose,ok,wrong_object,found_s,grasp_s,total_s,views,joint_rad,query_ms,answer_x,answer_y,cause`
(`cause` 는 실패 원인 표와 같은 분류). PAM 기록(`/api/state` 1 초마다)과 손목 영상을 함께 둔다.
