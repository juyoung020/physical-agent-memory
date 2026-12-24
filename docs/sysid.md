# Servo identification

The same 50 Hz joint command should move the simulated arm and the real arm the same way. `pam-arm sysid` measures that and fits the simulated servo model to the real arm:

| Command | What it does |
|---|---|
| `pam-arm sysid record-plan [--out <json>]` | writes a safe excitation program for the real arm as one 7757 request line (default `data/sysid/plan.json`), after checking it in the physics |
| `pam-arm sysid fit <trace.jsonl>... [--out <json>]` | replays the real traces in the physics and fits the servo model (default output `arm/calib/so101_dyn.json`) |
| `pam-arm sysid check <trace.jsonl>... [--dyn <json>] [--slow] [--csv <file>]` | joint RMSE of the robot MJCF's servo values and of the current model (or `--dyn`) against real traces, with `--slow` also of the current model behind the response of `twin --slow`; `by_pace` splits the reads by how fast the goal moves within 0.1 s either way (still under 20 ticks/s, slow, fast from 300, holding while the jaws are closed: the replay has no object) and adds the fingertip error |
| `pam-arm sysid synth [<dir>]` | fitter test: simulates the excitation program with known servo values and fits them back (default `data/sysid/synth`) |
| `pam-arm sysid send <plan.json> [--arm host:port]` | real arm (default 127.0.0.1:7755) or twin: checks the program in the physics again, checks that the arm is at rest (every joint within 40 ticks of `source::REST`), sends it to the motion port and prints the answer with its trace path |

All take `--robot <MJCF>` (default `kin/so101/so101_task_robot.xml` at the calibrated base height) and read the joint zeros from `arm/calib/so101.json`.

## Servo model

`arm/src/dynamics.rs` holds the model; the physics of `plan pick`, `drive`, the scan sweeps, the twin arm (`pam-arm twin`) and the `sysid` replay all step the arm through it (`dynamics::ServoSim`, one physics step = 2 ms).

Per joint (`arm/calib/so101_dyn.json`, `{"joints": {"<joint>": {...}}, "fit": {...}}`):

| Key | Unit | Meaning | Where it acts |
|---|---|---|---|
| `kp` | N·m/rad | position gain | MJCF position actuator `kp` |
| `kv` | N·m·s/rad | the servo's velocity feedback, inside the torque limit | MJCF position actuator `kv` |
| `frictionloss` | N·m | static friction at no load | MJCF joint `frictionloss` |
| `armature` | kg·m² | rotor inertia seen at the joint | MJCF joint `armature` |
| `latency_s` | s | delay from sending a goal to the servo acting on it | `ServoSim`: goals are applied this long after they are sent |
| `deadband_rad` | rad | firmware dead zone: no P output while the error is inside it | `ServoSim` |
| `backlash_rad` | rad | gear lash between motor and output shaft | `ServoSim`: zero torque while the motor crosses the lash after the error changes sign, at the STS3215 no-load speed (0.222 s/60°) |
| `creep` | – | softness (1 − d)/d of MuJoCo's friction constraint (d = joint `solimpfriction`); a joint held under load slips at a speed proportional to it | MJCF joint `solimpfriction` |
| `friction_load` | – | gear friction that grows with the transmitted torque: friction = `frictionloss` + `friction_load` × \|servo torque\| | `ServoSim` sets the joint friction every step from the servo torque of that step |

Values missing from the file come from the robot MJCF (`creep` 0.111 = MuJoCo's default d = 0.9), latency, deadband, backlash and load friction are then 0. The passive joint damping (back-EMF, MJCF `damping` 0.60) and the torque limit (2.94 N·m) stay as in the MJCF.

Servo law each step, per joint: goal g = the newest goal sent at least `latency_s` ago; e = g − q (the STS3215 encoder sits on the output shaft, so it reads the joint); e = 0 when \|e\| ≤ `deadband_rad`; the actuator force is kp·e − kv·q̇ clipped at the torque limit (MuJoCo position actuator with control q + e).

## Recording

`pam-arm servo` and `pam-arm twin` write one trace per motion request (`data/servo_trace/` and `data/twin_trace/<unix ms>.jsonl`, the path comes back as `"trace"` in the answer; recorder in `arm/src/motion.rs`, format in [real-arm.md](real-arm.md)): every goal sent with its send time and the six ticks read right after it, the servo registers, and the gripper executor state. `fit` and `check` read both, so a run on the real arm and the same run on the twin compare directly.

## Excitation program

`record-plan` builds the program from the rest pose (`source::REST`) and back, 186 s, 206 keys:

1. rest → the lift pose (`START_DEG` in `arm/src/sysid.rs`, 3 s);
2. three poses with different gravity loads (model degrees, shoulder_pan … wrist_roll): folded high (0, −60, 45, 75, 0), half forward (0, −35, 15, 80, 0), reaching forward (0, −25, −5, 85, 0); in each, shoulder_lift, elbow_flex and wrist_flex step +1.2°, 0, −1.2°, 0 (0.2 s each, held 1 s), so every pose is held after an approach from above and from below;
3. in the half forward pose, every arm joint: the same steps (shoulder_pan, wrist_roll), a slow ±12° move (2 s, reversing through 4 s), a fast ±6° move (0.7 s), and four ±1.5° reversals of 0.8 s;
4. in the folded pose, the gripper in the air: a 4° step, a slow open to 60° and close to 5° (the jaws do not touch), a fast 40° ↔ 5°;
5. back through the lift pose to rest, torque off at the end (`torque_off_end`).

Before writing, the program runs in the physics (arm + desk, current servo model, 50 Hz goals as the server sends them) and must pass:

| Check | Limit | Result |
|---|---|---|
| arm geoms touching the desk (outside the moves that leave and reach rest) | none | none |
| self-contact of arm collision geoms at every key pose | none | none (at rest the gripper rests against the shoulder) |
| lowest arm body origin above the desk | ≥ 60 mm | 79 mm |
| joint tracking error of the arm joints (server collision stop: 80 ticks) | < 60 ticks | ≤ 34 ticks |
| actuator force / torque limit of the arm joints (server collision stop: load 600/1000; load is PWM duty, which also rises with speed) | < 0.45 | ≤ 0.44 (shoulder_lift and elbow_flex holding the reaching pose) |

A program that fails is written to `<out>.rejected.json` with the report and nothing is sent.

## Fitting

`fit` replays every trace in the physics (arm + desk): the arm starts at the trace's start ticks at rest with the goal there, and each recorded goal enters the servo at its recorded send time (2 ms grid); the sim joint angle at each recorded read time (interpolated between steps) is compared with the read ticks. The gripper counts only while the executor leaves it free.

- **Prior.** The current model (`arm/calib/so101_dyn.json` over the MJCF); the deadband prior is the firmware register from the trace (`cw_dead` ticks + 0.5: the firmware compares whole ticks). Prior widths: ×/÷ 4 for kp, kv, frictionloss and armature, ×/÷ 10 for creep, 40 ms for latency, 1 tick for deadband, 0.15 for load friction.
- **What is fitted.** Joints whose goal never changes in the traces keep the prior. Per joint kp, frictionloss, deadband, creep and load friction from every read; kv, armature and latency only for joints with at least 100 reads within 0.5 s of a change of their goal (a trace of holds alone does not show them: status `no-motion`). Backlash is not fitted (status `fixed`): with the encoder on the output shaft it is a 2–4 ms torque gap on reversals, below the tick rounding of a 50 Hz trace (in the synthetic test below, 0.3–1° of backlash moves the recorded joints by 0.00–0.04 ticks RMS).
- **Method.** Maximum a posteriori Levenberg–Marquardt on all joints together: residuals weighted per joint by 1/(RMSE² · τ) with τ = (1 + ρ)/(1 − ρ) from the lag-one correlation of the residuals (fewer effective samples when they are correlated), the prior as extra residuals, a finite-difference Jacobian over every fitted parameter of every joint (so a joint's parameters also see their effect on the other joints), three damping values tried per iteration; latency starts from a 0–120 ms grid. Replays run in parallel; a 186 s trace fits in about 1 min on 32 threads.
- **Output.** The fitted values per joint, and `fit`: traces, reads, iterations, and per joint the RMSE before and after, the status of each parameter and its local standard deviation (Gauss–Newton, in fit coordinates: log values for kp, kv, frictionloss, armature and creep).

## Results

### Synthetic recovery

`pam-arm sysid synth`: the excitation program simulated with known servo values different from the prior on every joint (kp ×0.8–1.3, kv ×0.5–2, frictionloss ×0.6–1.5, armature ×0.7–1.6, latency 15–45 ms, deadband 0.8–3.3 ticks, backlash 0.3–1°, creep ×0.1–0.5, load friction 0.05–0.25), goals every 22–28 ms, reads 6 ms after each goal, ±1 tick encoder noise on one read in five, rounded to ticks; then fitted from the prior (`data/sysid/synth/recovery.json`).

Fitted minus true (percent for kp, kv, frictionloss, armature and creep; absolute for load friction; ms; ticks), and the joint RMSE from the prior and from the fit (7484 reads, 16 iterations, 59 s):

| joint | kp | kv | frictionloss | armature | creep | friction_load | latency | deadband | RMSE prior → fit (ticks) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| shoulder_pan | −7.7 % | −34 % | −4.3 % | −4.1 % | +96 % | 0.00 | −1.4 ms | +0.3 | 1.95 → 0.46 |
| shoulder_lift | +1.2 % | +9.2 % | +0.2 % | +2.3 % | −0.6 % | +0.01 | −2.0 ms | −0.1 | 6.81 → 0.51 |
| elbow_flex | +0.7 % | +141 % | −2.5 % | +7.7 % | +6.3 % | +0.01 | −2.3 ms | +0.3 | 2.43 → 0.50 |
| wrist_flex | +3.2 % | −62 % | +0.4 % | −12 % | −16 % | +0.02 | +3.0 ms | −0.3 | 3.69 → 0.51 |
| wrist_roll | +1.0 % | +456 % | +6.2 % | +20 % | +15 % | −0.04 | −3.8 ms | −0.2 | 1.58 → 0.47 |
| gripper | −1.1 % | −20 % | −1.4 % | −1.5 % | +2.7 % | +0.01 | −0.3 ms | +0.1 | 3.52 → 0.46 |

- Every joint ends at the noise floor of the recording (0.46–0.51 ticks RMS: tick rounding plus the added encoder noise).
- kp is within 8 % on every joint (within 3.2 % on the gravity-loaded joints and the gripper), frictionloss within 6.2 %, load friction within 0.04, latency within 3.8 ms, deadband within 0.3 ticks, armature within 20 %.
- shoulder_pan and wrist_roll carry no gravity load: scaling kp, kv, friction and armature together changes their motion only through the fixed link inertia and passive damping, so they are the least determined joints; shoulder_pan's creep (no sustained load at its holds) is off by a factor of 2.
- kv is the least determined value: the passive damping (0.60) is 5–10 times larger and the motion depends on their sum, which the fit gets within 13 % on every joint but wrist_roll (25 %).
- Creep below about 0.001 (a nearly rigid friction stick) leaves no mark on 1 s holds; the fit only tells that it is that small.
- Backlash of 0.3–1° changes the recorded joints by 0.00–0.03 ticks RMS, which is why it is not fitted.

The synthetic test starts from the robot MJCF values whatever `arm/calib/so101_dyn.json` holds, so it is the same test on every machine.

### Twin arm

The excitation program sent to the twin (`pam-arm twin arm/scenes/real_cap.txt`, `sysid send --arm 127.0.0.1:17755`, 186 s, 9135 reads) and its trace replayed by `sysid check`: the current model reproduces the twin within 0.2 / 0.7 / 1.2 / 0.4 / 0.4 / 0.5 ticks RMS (shoulder_pan … gripper), the robot MJCF values within 1.8 / 4.9 / 7.0 / 2.0 / 5.2 / 1.0. On the last key the twin's arm stopped 36 ticks short of rest against the scene's cap and the server's collision stop ended the run with torque on; the replay world holds no objects.

### Real arm, logs before the trace recorder

The servo logs of 2026-12-19/20 (`armsrv.log`) hold only the ticks at the end of each key. Six runs of programs sent with known keys (`calib_moves` ×4, `calib_high`, `calib_fwd`) give 129 reads at the end of holds of 1–6 s: static poses with known approach direction, so only kp, frictionloss, deadband, creep and load friction can be fitted (kv, armature, latency: `no-motion`). Two-fold held-out RMSE (ticks; 1 tick = 0.088°):

| fold | fitted on | held out (reads) | model | pan | lift | elbow | wrist_flex | wrist_roll |
|---|---|---|---|---:|---:|---:|---:|---:|
| A | calib_moves ×3, calib_high | calib_moves3, calib_fwd (44) | robot MJCF | 1.3 | 11.4 | 8.4 | 3.5 | 2.1 |
| | | | fitted | 1.4 | 8.7 | 2.2 | 2.7 | 1.9 |
| B | calib_moves ×3, calib_fwd | calib_moves3, calib_high (45) | robot MJCF | 2.2 | 5.4 | 8.0 | 3.4 | 2.3 |
| | | | fitted | 1.8 | 2.5 | 1.3 | 2.5 | 2.2 |

"Robot MJCF" is the servo model before this fit (per-joint kp and friction in `so101_task_robot.xml`, no latency, deadband or load friction). The gripper did not move in these runs and keeps its prior.

- elbow_flex: 8 → 1–2 ticks on both folds (the fitted elbow holds within 0.11–0.20° RMS of the real one instead of 0.70–0.74°).
- shoulder_lift: in the reaching run (`calib_fwd`) the real lift stops 26–42 ticks short of its goal when it comes down to a pose and 2–8 ticks when it comes up, a friction band twice as wide as in the other runs; the fit with load friction gives 22–25 and 3–9, so fold A keeps 8.7 ticks. The excitation traces carry both approach directions at three loads.
- shoulder_pan and wrist_roll carry no gravity load, so static holds show only their friction band; they stay at 1–2 ticks.

Fit on all six runs (129 reads), RMSE before → after: pan 1.3 → 1.1, lift 7.7 → 4.3, elbow 7.2 → 1.6, wrist_flex 3.0 → 1.0, wrist_roll 3.4 → 2.2 ticks.

`arm/calib/so101_dyn.json` is the fit on all six runs, except for wrist_roll. Those runs never turned it fast, and the fitted damping (kv 2.84) let it reach only about 500 ticks/s at full torque. On 2026-12-24 its kp, kv, friction and armature were scaled down together (kv 1.8), with the filter of `twin --slow`, on half of 94 policy runs of the real arm. On the other half the error went from 18.0 to 12.0 ticks RMS and the median of the fastest 0.1 s from 555 to 802 ticks/s (real: 782). On two keyed motions `sysid check` gives 1.25° instead of 1.58°.

## Commands for the real arm

```
# 1. servo server (records data/servo_trace/*.jsonl)
target/release/pam-arm servo COM12
# 2. excitation program (checked in the physics), arm at rest, nothing on the desk near the arm
target/release/pam-arm sysid record-plan
# 3. send it once (about 3 min; ends at rest with torque off); the answer names the trace
target/release/pam-arm sysid send data/sysid/plan.json
# 4. sim vs real before fitting, then fit and check
target/release/pam-arm sysid check data/servo_trace/<trace>.jsonl
target/release/pam-arm sysid fit data/servo_trace/<trace>.jsonl
target/release/pam-arm sysid check data/servo_trace/<other trace>.jsonl
```

Fit on one run and check on another (a second run of the plan, or any later motion trace such as a `move` run) for a held-out number.
