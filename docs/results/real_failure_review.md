# Real-arm failure review

Rebuilt by `pam-bench real` from `data/real_trials/*/trial.json` (4 trials, 3 failed). Causes are re-derived from the recorded numbers (re-look shift, contact depth, gripper ticks, lift, placement error, servo temperature) or taken from `cause_review` when a person judged the photos. The automatic class from `pam/src/arm.rs` is kept for comparison.

## Causes, owners and fixes (most frequent first)

| # | Cause | Failures | Share | Owner | Fix | Trials |
|---|---|---|---|---|---|---|
| 1 | overheat guard false trip | 2 | 67 % | servo server (`skillarm/servo`) + scripts | debounce the temperature reading (1 s, done in 48a67c4); every script stops on a refused command instead of reading it as contact | `1795470720` `1795470960` |
| 2 | memory position error | 1 | 33 % | map / pose (`kin`, `memory/src/geom.rs`) | object height in the footprint, ChArUco calibration by default, re-look from straight above before closing | `1795469400` |

## Success before / after each fix (same task)

| Task | before (memory only, no re-look) | after (re-look 1.5 s + retry, guard fix 48a67c4) |
|---|---|---|
| eraser: move slightly | 0/3 (0 %) | 1/1 (100 %) |
| all | 0/3 (0 %) | 1/1 (100 %) |

## Other issues seen (not the primary cause of a failure)

| Trial | Issue | Owner | Fix |
|---|---|---|---|
| `1795469400` | release opened only 9 ticks (place stage) | arm skill (`pam/src/arm.rs`) | open to the planned width and check the gripper ticks before retreating |
| `1795471200` | attempt 1 empty with memory 4 mm off (gripper fully closed, 1359 ticks) | grasp (`pam/src/grasp.rs`, `/api/grasp` tcp_target) | fixed-jaw reference point for the TCP target; the re-look + retry recovered it |
| `1795471200` | PAM marked the pen O346 (4.6 cm away) as held while the arm held the eraser O246 | memory (`memory/src/lib.rs` held / released) | attribute held to the object whose footprint is between the jaws (self-mask band), not the nearest recent detection |
| `1795471200` | after_place.jpg: the eraser lies with one corner on the blue marker next to it (not flat on the mat), although the PAM error is 6.7 mm | planner (`physics/`) + arm skill | check the place footprint against neighbouring objects and the point map, lower until contact before opening |

## Trials

| Trial | Task | Fix | OK | Reviewed cause | arm.rs class | Evidence |
|---|---|---|---|---|---|---|
| `1795469400` | eraser: move slightly | before (memory only, no re-look) | no | memory position error (~11 mm, not corrected) → jaw landed on the eraser edge | 기억 위치 오차 | 집게가 31 mm에서 멈춤(턱이 지우개 모서리에 걸림), 기억 오차 ~11 mm 미보정; 놓기 때 집게가 9틱만 벌어짐(놓기 벌림 부족); PAM history: 06:32:11 held O246 (24.8, 2.1 cm) then 06:32:21 not_held "still in place after lift" — consistent with a jaw on the edge; second issue: release opened only 9 ticks |
| `1795470720` | eraser: move slightly | before (memory only, no re-look) | no | overheat guard false trip (one bad 60 °C bus reading; fixed in 48a67c4) | 온도 · 서버 거부 | 서보 서버 온도 보호가 버스 한 번의 잘못된 온도(60 °C)로 걸려 move 거부; 스크립트가 오류를 무시해 '접촉'으로 오판 (48a67c4: 1 s 지속일 때만 작동으로 고침); skillarm/runs/servo_0649.log: "joint 2 at 60 C -> parking"; not a real overheat |
| `1795470960` | eraser: move slightly | before (memory only, no re-look) | no | overheat guard false trip (one bad 60 °C bus reading; fixed in 48a67c4) | 온도 · 서버 거부 | 같은 온도 보호 오작동으로 move 거부; same guard |
| `1795471200` | eraser: move slightly | after (re-look 1.5 s + retry, guard fix 48a67c4) | yes | success |  | 1차 빈손(집게 1359까지 닫힘), 대상 위 1.5 s 멈춤으로 기억 갱신(24.8,2.0 → 24.5,1.7 cm) 뒤 2차 잡음(1471, 들고도 유지); 놓은 뒤 기억 (25.0, 2.5) cm; attempt 1 empty with memory only 4 mm off (24.8,2.0 → 24.5,1.7 cm) → grasp centre / jaw offset, recovered by the retry; PAM marked the PEN O346 (20.5, 0.6 cm, 4.6 cm away) as held 06:58:53–07:00:00 instead of the eraser O246 → held attribution picks the wrong object |
