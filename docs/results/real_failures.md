# Real-arm trials

Every real-arm run (`pam/src/arm.rs`, and manual runs recorded by hand) leaves `data/real_trials/<time>/trial.json` with stage timings, PAM positions before and after the re-look, contact, gripper ticks, servo load and temperature, and wrist photos at the key moments. This table is rebuilt after each run.

## By cause

| cause | trials | share | examples |
|---|---|---|---|
| 온도 · 서버 거부 | 2 | 40 % | `1795470720` `1795470960` |
| 기억 위치 오차 | 1 | 20 % | `1795469400` |
| 기타 | 1 | 20 % | `1795490837` |
| 성공 | 1 | 20 % | `1795471200` |

## Trials

| trial | source | command | cause | stage | gripper ticks | target error mm | attempts | note |
|---|---|---|---|---|---|---|---|---|
| `1795469400` | manual | 지우개 옮기기(수동 스크립트, 기억 위치만) | 기억 위치 오차 | grip |  |  |  | 집게가 31 mm에서 멈춤(턱이 지우개 모서리에 걸림), 기억 오차 ~11 mm 미보정; 놓기 때 집게가 9틱만 벌어짐(놓기 벌림 부족) |
| `1795470720` | manual | 지우개를 살짝 위쪽으로 옮겨줘(수동 스크립트) | 온도 · 서버 거부 | unfold |  |  |  | 서보 서버 온도 보호가 버스 한 번의 잘못된 온도(60 °C)로 걸려 move 거부; 스크립트가 오류를 무시해 '접촉'으로 오판 (48a67c4: 1 s 지속일 때만 작동으로 고침) |
| `1795470960` | manual | 지우개를 살짝 위쪽으로 옮겨줘(수동 스크립트, 재시도) | 온도 · 서버 거부 | unfold |  |  |  | 같은 온도 보호 오작동으로 move 거부 |
| `1795471200` | manual | 지우개를 살짝 위쪽으로 옮겨줘(에이전트 목표 25.3, 3.1 cm) | 성공 |  | 1471 | 6.7 | 2 | 1차 빈손(집게 1359까지 닫힘), 대상 위 1.5 s 멈춤으로 기억 갱신(24.8,2.0 → 24.5,1.7 cm) 뒤 2차 잡음(1471, 들고도 유지); 놓은 뒤 기억 (25.0, 2.5) cm |
| `1795490837` | arm.rs | survey: find O629 on the desk | 기타 | survey |  |  |  | not found in 8 views |
