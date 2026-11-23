# PAM 벤치: 장기 기억이 팔을 실제로 낫게 하는가

[English](README.md)

실제 SO-101 팔(손목 카메라 하나)의 기록으로 한 절제 실험. 모든 조건이 같은 기록 · 같은 한 장 인식(SAM 3 글 프롬프트 → 자기 마스크
거르기 → 책상 발자국) · 같은 팔 시간 모형을 쓰므로 조건 사이의 차이는 기억뿐이다. 모두 기록을 다시 넣어 돌리고, 팔은 읽기만 한다.

## 요약

지우개가 **시야 밖**에서 시작하는 실제 집기 에피소드 27 개(잰 정답)에서 PAM 은 중앙값 **4.0 초 · 카메라 보기 3 장**에 찾고,
기억 없이는 **13.6 초 · 8 장**이 든다: **3.4 배 빠르고 보기 2.7 배 적으며** 더 자주 맞다(71 % 대 57 %). **재시작(다음 날)** 뒤 첫
4 과제에서 기억이 이어지는 PAM 은 1.4 초에 92 %, 재시작 때 기억을 지운 PAM 은 5.2 초에 75 %. 집게가 닫히기 직전 기억에서 낸
**잡기 계획**은 허용 범위(중심 ≤ 1.5 cm, 닫는 축 ≤ 15°, 폭 27 ± 5 mm) 안이 55 %, 지금 사진 한 장으로는 25 %.
**LLM 에이전트**(Claude Haiku 5.5 · Sonnet 5.5)는 PAM 도구로 과제당 사진 1.4–1.7 장(기억 없이 3.2–3.5 장)으로 답하고, 1.2–2.2 배
빠르며, 성공 한 번당 비용이 3–4 배 낮다(호출당 비용은 같음). 정답 3 cm 안 57–71 % 대 0–17 %. 물체가 이미 보일 때, 사용자 낱말이
기억 속 이름과 다를 때, 처음 보는 물체일 때는 PAM 이 돕지 않고, 틀린 기억 후보를 확인하느라 그냥 둘러보기보다 느려지기도 한다.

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

이번 실행의 출처: 인식 캐시는 이 벤치가 만든 것, PAM 기억과 에피소드 스냅샷은 문서화된 검증 재생(`data/validate`: 지우개
에피소드 · 재시작 · 지속 없음)과 SAM 3 1 일차 재생(`data/sam3_A`: 쓸기 · 속성). 

**지우개, 실제 에피소드 44 개, 잰 정답** (에피소드마다 10 번 굴림, `tasks` = 에피소드 수)

| Task family | Condition | tasks | Success (95 % CI) | Median time (s) | Median views | Median joint travel (rad) | Median camera path (m) |
|---|---|---|---|---|---|---|---|
| 1 visible now | A no memory | 17 | 64 % (40–82) | 16.01 | 8 | 11.49 | 0.83 |
| 1 visible now | B PAM | 17 | 83 % (60–94) | 1.97 | 2 | 1.41 | 0.06 |
| 1 visible now | C PAM, no persistence | 17 | 81 % (57–93) | 1.97 | 2 | 1.41 | 0.06 |
| 1 visible now | B PAM (answer only) | 17 | 65 % (41–83) | 0.01 | 0 | 0.00 | 0.00 |
| 2 out of view | A no memory | 27 | 57 % (39–74) | 13.57 | 8 | 8.43 | 0.77 |
| 2 out of view | B PAM | 27 | 71 % (53–85) | 3.95 | 3 | 3.15 | 0.18 |
| 2 out of view | C PAM, no persistence | 27 | 67 % (48–82) | 4.51 | 4 | 3.47 | 0.20 |
| 2 out of view | B PAM (answer only) | 27 | 33 % (19–52) | 0.01 | 0 | 0.00 | 0.00 |
| 4 moved since last seen | A no memory | 11 | 56 % (29–80) | 3.11 | 3 | 1.69 | 0.15 |
| 4 moved since last seen | B PAM | 11 | 65 % (36–85) | 2.68 | 2 | 1.69 | 0.02 |
| 4 moved since last seen | C PAM, no persistence | 11 | 59 % (32–82) | 2.88 | 2 | 1.97 | 0.06 |
| 4 moved since last seen | B PAM (answer only) | 11 | 9 % (2–38) | 0.01 | 0 | 0.00 | 0.00 |
| 5 after restart (next day) | A no memory | 4 | 75 % (30–95) | 2.40 | 2 | 2.18 | 0.15 |
| 5 after restart (next day) | B PAM | 4 | 92 % (44–99) | 1.44 | 2 | 1.20 | 0.04 |
| 5 after restart (next day) | C PAM, no persistence | 4 | 75 % (30–95) | 5.15 | 4 | 3.89 | 0.24 |
| 5 after restart (next day) | B PAM (answer only) | 4 | 50 % (15–85) | 0.01 | 0 | 0.00 | 0.00 |
| 7 find → grasp plan | A no memory | 44 | 25 % (15–39) | 0.19 | 1 | 0.00 | 0.00 |
| 7 find → grasp plan | B PAM | 44 | 55 % (40–68) | 0.01 | 0 | 0.00 | 0.00 |

**책상 전체, 실제 쓸기 2 번, 검출 합의 정답** (모든 자세에서 실제 사진 · 실제 검출)

| Task family | Condition | tasks | Success (95 % CI) | Median time (s) | Median views | Median joint travel (rad) | Median camera path (m) |
|---|---|---|---|---|---|---|---|
| 1 visible now | A no memory | 51 | 80 % (68–89) | 0.19 | 1 | 0.00 | 0.00 |
| 1 visible now | B PAM | 51 | 80 % (68–89) | 0.19 | 1 | 0.00 | 0.00 |
| 1 visible now | B PAM (answer only) | 51 | 53 % (40–66) | 0.02 | 0 | 0.00 | 0.00 |
| 2 out of view | A no memory | 51 | 63 % (49–75) | 5.08 | 3 | 3.69 | 0.24 |
| 2 out of view | B PAM | 51 | 75 % (61–84) | 6.77 | 4 | 5.53 | 0.43 |
| 2 out of view | B PAM (answer only) | 51 | 53 % (40–66) | 0.02 | 0 | 0.00 | 0.00 |
| 3 occluded (emulated) | A no memory | 36 | 0 % (0–10) | 10.73 | 6 | 7.44 | 0.52 |
| 3 occluded (emulated) | B PAM | 36 | 8 % (3–22) | 11.17 | 6 | 7.99 | 0.51 |
| 3 occluded (emulated) | B PAM (answer only) | 36 | 33 % (20–50) | 0.02 | 0 | 0.00 | 0.00 |
| 4 moved since last seen | A no memory | 48 | 38 % (25–52) | 4.47 | 3 | 3.60 | 0.20 |
| 4 moved since last seen | B PAM | 48 | 56 % (42–69) | 2.72 | 2 | 2.05 | 0.12 |
| 4 moved since last seen | C PAM, no persistence | 48 | 38 % (25–52) | 4.49 | 3 | 3.60 | 0.20 |
| 4 moved since last seen | B PAM (answer only) | 48 | 12 % (6–25) | 0.02 | 0 | 0.00 | 0.00 |
| 4b new since last session | A no memory | 18 | 89 % (67–97) | 12.25 | 7 | 9.41 | 0.63 |
| 4b new since last session | B PAM | 18 | 89 % (67–97) | 17.62 | 8 | 13.19 | 0.66 |
| 4b new since last session | C PAM, no persistence | 18 | 89 % (67–97) | 12.28 | 7 | 9.41 | 0.63 |
| 4b new since last session | B PAM (answer only) | 18 | 100 % (82–100) | 0.02 | 0 | 0.00 | 0.00 |
| 5 after restart (next day) | A no memory | 48 | 65 % (50–77) | 2.67 | 2 | 2.08 | 0.14 |
| 5 after restart (next day) | B PAM | 48 | 81 % (68–90) | 2.52 | 2 | 1.80 | 0.09 |
| 5 after restart (next day) | C PAM, no persistence | 48 | 65 % (50–77) | 2.70 | 2 | 2.08 | 0.14 |
| 5 after restart (next day) | B PAM (answer only) | 48 | 25 % (15–39) | 0.02 | 0 | 0.00 | 0.00 |
| session (10 queries in a row) | A no memory | 6 | 80 % (41–96) | 2.19 | 2 | 1.67 | 0.12 |
| session (10 queries in a row) | B PAM | 6 | 72 % (34–93) | 2.52 | 1 | 1.78 | 0.10 |
| session (10 queries in a row) | C PAM, no persistence | 6 | 70 % (33–92) | 2.56 | 1 | 2.11 | 0.15 |


### 속성 질의 (W1, 3 cm 안 집합 맞춤)

| Query | Truth objects | A: precision / recall / F1 | A: views, time | B: precision / recall / F1 | B: views, time |
|---|---|---|---|---|---|
| 흰 물체 전부 (all white objects) | 4 | 0.20 / 0.25 / 0.22 | 11, 22.4 s | 0.20 / 0.50 / 0.29 | 0, < 0.01 s |
| 45 mm 넘는 것 (longer than 45 mm) | 14 | 0.67 / 0.50 / 0.57 | 11, 22.4 s | 0.80 / 0.57 / 0.67 | 0, < 0.01 s |
| 집을 수 있는 것: 짧은 변 < 40 mm (graspable, short side < 40 mm) | 12 | 0.31 / 0.33 / 0.32 | 11, 22.4 s | 0.45 / 0.67 / 0.54 | 0, < 0.01 s |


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

- **물체가 이미 보일 때:** A 와 B 가 같다(사진 한 장, 0.19 초). 기억이 더하는 것이 없다.
- **책상, 시야 밖: PAM 이 더 자주 맞지만(75 % 대 63 %) 더 느리다(중앙값 6.8 초 대 5.1 초).** 사용자 낱말 상당수가 이 기억 속
  이름이 아니다(`box` 는 *container* 로 기억, `tape` 는 이름이 붙은 적 없음). 그래서 B 는 틀린 후보를 확인하느라 보기를 쓰고 A 와
  같은 둘러보기로 돌아간다.
- **새 물체**(앞 세션에서 못 본 것): 같은 이유로 B 가 A 보다 느리다(17.6 초 대 12.3 초).
- **기억만으로 답하기는 믿을 수 없다:** 보지 않고 기억 1 위만 쓰면 지우개 시야 밖 33 %, 옮긴 뒤 9 %. 몇 에피소드에서 순위가 마지막으로
  본 지우개보다 *자주 있던 곳*이나 닮은 물체(흰 주사위)를 앞세운다. PAM 의 이득은 *기억 + 확인 보기 한 장*에서 나온다.
- **가려짐(흉내):** 숨겼을 때 기억 1 위는 보기 없이 33 % 맞다. B 전체 방침은 먼저 책상을 둘러보다 같은 이름 닮은 검출에서 멈춰(8 %)
  "가려졌을 수 있음" 답까지 가는 일이 드물다. A 는 답하지 못한다(0 %).
- **질의 10 개 잇달아:** 앞 세션 기억과 세션 안 사진을 함께 써도 이 책상에서는 B(72 %)가 A(80 %)보다 낫지 않다. 앞 질의 뒤의 팔
  자세에서 대부분이 이미 보였다.
- **LLM:** 과제당 비용은 두 조건이 같다(384 × 288 사진은 약 150 토큰으로 싸고, PAM 의 JSON 답은 그렇지 않음). 절약은 호출당이 아니라
  *성공당*이다. 칸마다 과제 15 개라 신뢰도는 낮다.
- **정답:** 책상 결과는 검출 합의에 기댄다. SAM 3 는 쓸기 사진 대부분에서 실제 지우개를 "white block", 다른 흰 물체를 "white eraser"
  로 불러 두 조건 모두 지우개 이름에서 한계가 있다.
- **흉내:** 지우개 둘러보기는 기하 보임 × 잰 재현율로, 보기 사이 검출이 독립이라고 가정한다. 가려짐 과제군은 물체를 덮는 대신 검출을 뺀다.
- **아직 재지 않음:** 물리 트윈 사전 확인(`physics/` 계획기에 물체별 API 가 아직 없음). 잡기 가능성은 잰 지우개로 대신 채점했다.

![책상: 성공](../docs/results/bench_desk_success.png)
![책상: 시간](../docs/results/bench_desk_time.png)
![LLM 비용](../docs/results/bench_llm_cost.png)

## 다시 돌리기

명령은 [README.md](README.md#reproduce) 와 같다(인식 캐시 → PAM 재생 → 기억 질의 · 글 벡터 캐시 → `pam-bench run` → `pam-bench llm`).
재사용 기억으로 돌릴 때는 `BENCH_EVAL_DIR` · `BENCH_QUERIES` · `BENCH_MEM_W1` · `BENCH_MEM_W2` · `BENCH_MEM_A` · `BENCH_ATTR_MEM` ·
`BENCH_ATTR_WORLD` 를 둔다(`data/bench/reuse.env`).

## 실물 팔 규약(16 회, 사용자 승인 뒤에만)

PAM 은 읽기만 한다(7755 상태 · 7756 사진). 팔은 이 코드가 아니라 운영자의 skillarm 도구로 움직인다.

1. **준비.** 검은 매트, 로봇 베이스 기준 표시 자리 네 곳(cm): S1 (19, 2) · S2 (24, −12) · S3 (30, 8) · S4 (15, −10).
   물체: 지우개(72 × 27 × 12 mm), 테이프 롤, 펜, 흰 주사위 둘(닮은 물체), 돋보기(가리개).
2. **PAM.** `target/release/pam run --live --ep cuda --mem ~/pam/memory_store/bench_real --serve 127.0.0.1:8094`(따로 둔 기억 폴더,
   함께 쓰는 GPU 는 먼저 `nvidia-smi`). B 시행마다 먼저 `data/bench/survey_poses.json`(서보 틱)의 둘러보기 자세로 책상을 한 번 쓸어 장면을 보게 한다.
3. **시행**(조건 2 × 장면 4 × 반복 2, A/B 순서를 번갈아):

   | 장면 | 놓기 | 시작 자세 |
   |---|---|---|
   | 시야 밖 | 지우개 S3 | `look_away`(옆으로 돌림) |
   | 가려짐 | 쓸기 뒤 지우개 S2 를 돋보기로 덮음 | home |
   | 옮겨짐 | 쓸기 뒤 카메라가 다른 데를 볼 때 지우개 S1 → S4 | home |
   | 다음 날 | PAM 을 멈추고 같은 `--mem` 으로 다시 켬, 지우개는 S1 그대로 | home |

   - A: 둘러보기 자세를 가까운 순으로 돌며 그 자세의 이번 사진 검출만 읽는다(`curl -s http://127.0.0.1:8094/api/overlay`).
     첫 지우개 검출에서 멈추고 그 사진의 발자국으로 집는다.
   - B: `curl -s 'http://127.0.0.1:8094/api/query?q=지우개&k=3'` → 돌려받은 `view` 틱으로 이동 → `/api/overlay` 로 확인 →
     `/api/grasp?id=<id>`(`source: live`) 또는 `grasp.center` · `grasp.closing_axis` 로 집기.
4. **기록**(시행마다): 성공(지우개 5 cm 들어 올림), 다른 물체 집기, 명령에서 집게 닫힘까지 시간, 보기 수, 서보 기록의 관절 이동량,
   질의 지연. `data/bench/real_trials.csv`(`trial,cond,scenario,ok,wrong_object,time_s,views,joint_rad,notes`).
