# Servo identification

The same 50 Hz joint command should move the simulated arm and the real arm the same way. `pam-arm sysid` measures that and fits the simulated servo model to the real arm:

| Command | What it does |
|---|---|
| `pam-arm sysid record-plan [--out <json>]` | writes a safe excitation program for the real arm as one 7757 request line (default `data/sysid/plan.json`), after checking it in the physics |
| `pam-arm sysid fit <trace.jsonl>... [--out <json>]` | replays the real traces in the physics and fits the servo model (default output `arm/calib/so101_dyn.json`) |
| `pam-arm sysid check <trace.jsonl>... [--dyn <json>] [--slow [--response <json>]] [--held <g>] [--csv <file>]` | joint RMSE of the robot MJCF's servo values and of the current model (or `--dyn`) against real traces, with `--slow` also of the current model behind the response of `twin --slow`; `by_pace` splits the reads by how fast the goal moves within 0.1 s either way (still under 20 ticks/s, slow, fast from 300, holding while the jaws close or are closed) and adds the fingertip error. The replay has no object; `--held` hangs its weight between the pads while the jaws close or hold |
| `pam-arm sysid response <trace.jsonl>... [--out <json>]` | fits the response of `twin --slow` to real traces from before or from after the acceleration was freed, by their date (default `arm/calib/so101_response.json`, the other set in it stays) |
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

## Response of `twin --slow`

The servo does not go for a goal at once: it plans its own way there with a fixed acceleration. The twin with `--slow`, `rl bench` and `sysid check --slow` run this plan in front of the servo model (`dynamics::Plan`, every 5 ms, ticks and seconds, per joint):

```
x  = goal(late ago) − r
m  = max(|x| − dead, 0)
to = sign(x) · min(√(2 · acc · m), m / 0.005)
v  = clip(to, v − acc · 0.005, v + acc · 0.005)
r += v · 0.005                          start: r = the joint, v = 0
```

`r` is the goal of the servo model, whose velocity feedback is `kv` below instead of the one in `so101_dyn.json`: that one was fitted to slow motions and holds a fast shoulder back too much. The force limit of the five arm joints is `kp` times the error at which the load register is full (1000 / a of `LOAD_LAW`, 107 to 119 ticks), instead of the stall torque ([below](#holding-an-object)); the gripper keeps the stall torque. `arm/calib/so101_response.json` has two sets of values. **`limited`** is the arm in every trace before 2026-12-25 04:28: its servos kept their old largest acceleration of 50 (5000 ticks/s²) although register 85 said 254, because that register counts only once register 41 has been written. **`free`** is the arm since then, with 254 in force. The twin and `rl bench` use `free`; `sysid check --slow` takes the set by the date of the trace and scales the acceleration by register 41 when that is set lower.

| | acc (ticks/s²) limited · free | dead (ticks) | kv (N·m·s/rad) | late (ms) |
|---|---|---:|---:|---:|
| shoulder_pan | 5815 · 29540 | 3.31 | 0.23 | 0 |
| shoulder_lift | 6387 · 32446 | 0.78 | 1.86 | 0 |
| elbow_flex | 8201 · 41661 | 2.00 | 0.62 | 0 |
| wrist_flex | 7147 · 36307 | 0.00 | 0.15 | 0 |
| wrist_roll | 6000 · 30480 | 3.50 | 1.95 | 0 |
| gripper | 5852 · 29728 | 3.69 | 0.23 | 15 |

`free` is `limited` with the acceleration × 254/50, not a fit. The traces of the freed arm are few so far: 38 from 2026-12-25, empty hand. They only score it (fingertip RMS in mm):

| traces of the freed arm | runs | pace | reads | `limited` | × 2 | × 3 | `free` (× 5.08) |
|---|---:|---|---:|---:|---:|---:|---:|
| policy (`focus`) | 12 | fast | 376 | 16.62 | 8.60 | 6.05 | 4.32 |
| | | slow | 1627 | 4.21 | 4.06 | 3.89 | 3.29 |
| | | still | 209 | 1.95 | 2.00 | 1.76 | 1.71 |
| keyed | 20 | fast | 1593 | 4.90 | 3.68 | 3.30 | 3.00 |
| | | slow | 397 | 3.84 | 2.90 | 2.64 | 2.44 |
| | | still | 310 | 1.33 | 1.32 | 1.33 | 1.32 |

On the 6 traces with register 41 at 100, where `free` is scaled to 2 × `limited`, the fast reads are 3.74 mm (policy) and 2.41 mm (keyed) off. With the arm this quick the twin without `--slow` is as near on the policy runs (3.91 mm fast, 2.84 slow). On 21 keyed motions of `sweep`, `look` and `rest` at three paces (names from 1798152551865) `free` is 3.65 mm off in fast, 2.55 in slow and 1.42 in still reads, the twin without `--slow` 3.14, 1.29 and 1.96.

`sysid response <trace>...` fits them: per joint a pattern search over the four values, with the Huber loss (15 ticks) averaged over policy and keyed runs × still, slow and fast reads with an empty hand, each group with the same weight. The latency of the servo model comes on top of `late`.

**Traces.** Real arm, `data/servo_trace`, 2026-12-24 from 00:00 on. A trace is held out when (unix ms in its name / 1000, whole) % 3 = 0. 254: names 1798115986432 to 1798117642503 without the touches of the desk (1798116178724 to 1798116599073); fitted on the 7 policy runs and every fourth of 57 keyed ones. 50: everything before; fitted on every sixth of 77 policy runs and every 48th of 924 keyed ones. The names 254 and 50 are what register 85 said; the arm moved alike in both, and `limited` is fitted to both together. Held-out runs repeat the motions of the fitted ones (10 of the 12 policy runs with 254 pick the same roll of tape).

**Held-out error**, fingertip RMS in mm (joint angles through the arm model). "Second-order lag" is the filter `--slow` had before, "none" the twin without `--slow`. Still: the goal moves less than 20 ticks/s, fast: from 300. Reads with closed jaws are [below](#holding-an-object):

| traces | reads | pace | none | second-order lag | plan |
|---|---:|---|---:|---:|---:|
| 254, 5 policy runs | 289 | fast | 10.87 | 6.25 | 2.72 |
| | 45 | slow | 6.42 | 6.38 | 3.05 |
| | 15 | still | 9.37 | 11.12 | 4.76 |
| 254, 33 keyed | 1321 | fast | 3.27 | 2.56 | 2.30 |
| | 1563 | slow | 1.84 | 2.09 | 1.74 |
| | 634 | still | 1.86 | 1.83 | 1.37 |
| 50, 32 policy runs | 1859 | fast | 13.97 | 9.22 | 3.97 |
| | 99 | slow | 12.04 | 9.79 | 3.28 |
| | 174 | still | 7.48 | 7.33 | 2.73 |
| 50, 451 keyed | 15773 | fast | 4.76 | 3.63 | 3.17 |
| | 15995 | slow | 3.11 | 2.85 | 2.63 |
| | 6822 | still | 3.59 | 3.55 | 3.37 |

Joint RMS in ticks, fast reads (pan, lift, elbow, wrist_flex, wrist_roll, gripper):

| traces | second-order lag | plan |
|---|---|---|
| 254, policy | 16.2 · 14.5 · 8.2 · 7.5 · 12.3 · 24.3 | 3.1 · 4.7 · 5.2 · 2.5 · 7.9 · 5.6 |
| 254, keyed | 3.8 · 5.4 · 5.6 · 3.5 · 2.5 · 4.3 | 2.6 · 5.0 · 5.3 · 2.4 · 3.1 · 3.8 |
| 50, policy | 17.8 · 19.5 · 15.9 · 6.9 · 13.3 · 28.9 | 4.0 · 5.4 · 8.9 · 2.3 · 6.9 · 6.7 |
| 50, keyed | 3.6 · 4.8 · 8.5 · 3.7 · 2.5 · 7.8 | 2.2 · 4.4 · 8.1 · 2.6 · 3.1 · 3.7 |

In keyed motions the shoulder_lift alone is further off than without any lag (slow, 254: 3.8 ticks against 3.6).

**What sets the pace is the profile inside the servo**, not its strength: while the limited arm accelerates hardest the load reads 140 to 360 of 1000 (median per joint), at most 476. The acceleration read off the encoders (parabola over five reads, goal more than 60 ticks ahead) was the same with 254 and with 50 in register 85, shoulder_pan 90 % below 6800 to 7000 and 6900 to 7200 ticks/s², because the 254 was not in force yet.

**Load.** The load register follows the distance to the planned place, not to the goal. With that distance (`LOAD_LAW` and `PLAN_LOAD_V` in `arm/src/twin.rs`) the difference to the real load in the held-out policy runs with 254 is 37, 45, 66, 26, 55 and 70 (RMS, base to gripper) instead of 226, 304, 166, 116, 228 and 345. Measured from the goal the sum of the six loads was too high, and the motion code pulled goals back that the real arm follows.

### Holding an object

Fingertip RMS in mm while the jaws close or hold, on the held-out traces. "Stall torque" is the same twin with every joint cut off at 2.94 N·m and its response fitted that way:

| traces | reads | stall torque | force up to a full load register, `limited` | and the weight, `--held 130` |
|---|---:|---:|---:|---:|
| 254, policy | 159 | 8.63 | 3.43 | 1.95 |
| 50, policy | 844 | 5.54 | 3.11 | 2.50 |
| 254, keyed | 497 | 2.96 | 3.13 | 2.23 |
| 50, keyed | 2418 | 4.45 | 4.21 | 3.63 |

- **Force limit.** Most of the error came from the shoulder, on the way up with the arm stretched out, and not from the object. With the fitted gain the simulated shoulder was at its stall torque 39 ticks behind the goal, and fell up to 56 ticks behind the real one. The real servo is far from its end there: its load reads 460 of 1000 at most, and it still grows in proportion at 110 ticks (784, trace 1798041200654). In `rl bench` the servo server's "jammed" stop spoke up in 27 of 420 picks with the stall torque and in 1 without.
- **Weight.** 130 g is fitted, not weighed, and holds for this servo model only: with other gains and a gear friction that grows with the weight on the joint instead of the servo torque, the same runs fit best at 60 to 80 g. The runs of 2026-12-24 with the white tape, each fitted alone, give a median of 110 to 160 g in the four groups. The 141 runs of the days before, with other and mostly small objects, give a median of 34 g with half of them between -30 and 98 g, so one run cannot weigh a light object. In the twin and in `rl bench` the object itself is there and has its own weight.
- **Goals pulled back by the servo server** (`motion::ease_off`; traces before 2026-12-25 02:38 have the goal from before the pull) make no difference: with the pull worked out again from the recorded loads, 9.05 mm becomes 9.08 in the fitted policy runs with 254. It pulled in 2 of their 182 holding reads.
- **The desk** plays no part: the lowest holding read of the fitted policy runs with 254 is 18 mm above it.
- The long keyed runs with 50 are led by a few in which the arm was stopped by something (median 1.5 mm).

### Give while the hand touches the desk

When the fingertips stand on the desk and the goal goes on down, the real joints keep turning, by 10 mm and more at the tips, at a low load. With `--slow` the contact stays hard and, while the hand touches the desk, shoulder_lift and wrist_flex read ahead of the link: read angle = link angle + servo torque / k, k = 8 and 4 N·m/rad (`dynamics::TOUCH_K`). The policies and the rules see the read angle.

On the runs of `pam-arm touch` (goal of the tips below 4.5 mm), shoulder_lift and wrist_flex together, RMS in ticks, and the tips in mm:

| runs | rigid | with give |
|---|---|---|
| held out: 1798116186660, 1798116210780, 1798116501227 | 20.3 · 7.1 mm | 4.8 · 2.7 mm |
| the other 8 | 32.1 · 8.7 mm | 5.3 · 5.3 mm |

- Three held-out runs at two places, (250, 50) and (300, 70) mm, are too few to settle the values, and only one of them goes deeper than 6 mm. Half or double k gives 5.0 and 5.3 ticks there where 8 and 4 give 4.8.
- Only one soft joint is not enough: 15 ticks with the wrist alone, 9 with the shoulder alone.
- The load says the same as the angles: from the extra tick error of the shoulder, 12 mm below the desk takes 0.5 to 0.9 N·m, a stiffness of 6 to 13 N·m/rad about the shoulder at four places.
- It is not play in a gear: play would give nothing at first and then stop hard. Here the force is there from the first millimetres and at (250, 50) it stops growing after about 6 mm, more like a base that lifts than a spring. At (160, 0) it keeps growing.
- At (160, 0) the model leaves the elbow 19 ticks off: the real elbow also goes on.
- A soft shoulder and a tilting base turn the arm about almost the same axis, so joint angles and loads cannot tell them apart. One measurement can: press 15 mm down at (250, 50) and measure how far the back edge of the base rises (feeler gauge, dial gauge or a close photo from the side). A base that tilts by the 0.06 rad needed rises there by several millimetres, a soft shoulder leaves it still.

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
