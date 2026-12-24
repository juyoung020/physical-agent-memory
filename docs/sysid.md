# Servo identification

The same 50 Hz joint command should move the simulated arm and the real arm the same way. `pam-arm sysid` measures that and fits the simulated servo model to the real arm:

| Command | What it does |
|---|---|
| `pam-arm sysid record-plan [--out <json>]` | writes a safe excitation program for the real arm as one 7757 request line (default `data/sysid/plan.json`), after checking it in the physics |
| `pam-arm sysid fit <trace.jsonl>... [--out <json>]` | replays the real traces in the physics and fits the servo model (default output `arm/calib/so101_dyn.json`) |
| `pam-arm sysid check <trace.jsonl>... [--dyn <json>] [--held <g>] [--csv <file>]` | joint RMSE of the robot MJCF's servo values and of the current model (or `--dyn`) against real traces; `by_pace` splits the reads by how fast the goal moves within 0.1 s either way (still under 20 ticks/s, slow, fast from 300, holding while the jaws close or are closed) and adds the fingertip error and the difference of the loads. The replay has no object; `--held` hangs its weight between the pads while the jaws close or hold |
| `pam-arm sysid synth [<dir>]` | fitter test: simulates the excitation program with known servo values and fits them back (default `data/sysid/synth`) |
| `pam-arm sysid send <plan.json> [--arm host:port]` | real arm (default 127.0.0.1:7755) or twin: checks the program in the physics again, checks that the arm is at rest (every joint within 40 ticks of `source::REST`), sends it to the motion port and prints the answer with its trace path |

All take `--robot <MJCF>` (default `kin/so101/so101_task_robot.xml` at the calibrated base height) and read the joint zeros from `arm/calib/so101.json`.

## Servo model

The formulas are in `arm/src/dynamics.rs` and the values in `arm/calib/so101_dyn.json`. `plan pick`, `drive`, `seq`'s look ahead, `rl bench`, the scan sweeps, the twin arm (`pam-arm twin`) and the `sysid` replay all step the arm through them (`dynamics::ServoSim`, one physics step = 2 ms). Both formulas and values are the same as in the simulation on the lab PC, where they were fitted.

Per joint, each step:

1. The goal arrives `latency_s` after it was sent.
2. The servo does not go for it at once: it moves its own point r there on a trapezoid, with the acceleration a = `acc` × register 41 / 50, at most 3000 ticks/s, slowing down in time to stop at the goal.
3. torque = kp · clip(r + 0.012 s · ṙ − q, ±123 ticks) − damping · q̇. q is the joint (the STS3215 encoder sits on the output shaft). The gripper is cut off at 3.35 N·m instead, and at 70 % of its limits while it holds.
4. static friction = `frictionloss` + `friction_load` × |torque of the arm's own weight about the joint|.

| | latency_s | acc (ticks/s² at 50) | kp (N·m/rad) | damping (N·m·s/rad) | frictionloss (N·m) | friction_load | creep |
|---|---:|---:|---:|---:|---:|---:|---:|
| shoulder_pan | 0.0086 | 5339 | 34.32 | 1.315 | 0.3 | 0.153 | 0.03502 |
| shoulder_lift | 0.0114 | 5474 | 31.47 | 1.212 | 0.04 | 0.638 | 0.00084 |
| elbow_flex | 0.0011 | 5181 | 26.74 | 1.175 | 0.28 | 0.218 | 0.0001 |
| wrist_flex | 0.009 | 5462 | 31.25 | 1.191 | 0.138 | 0.341 | 0.0001 |
| wrist_roll | 0.0147 | 5547 | 44.63 | 1.574 | 0.121 | 0.189 | 0.10038 |
| gripper | 0.0102 | 5413 | 28.49 | 0.984 | 0.373 | 0.337 | 0.11111 |

The rotor inertia (`armature`) is 0.014 kg·m² for every joint. `creep` is the softness (1 − d)/d of MuJoCo's friction constraint (d = joint `solimpfriction`): a joint held under load slips at a speed proportional to it; it is the one value fitted here (2026-12-20). kp, damping, friction, inertia, creep and the force limits go into the robot MJCF when a scene is built, the rest acts in `ServoSim`. Values missing from the file come from the MJCF.

**Register 41.** The arm runs with 254. Traces from before 2026-12-25 04:28 are replayed with 50: register 85, the largest acceleration, said 254 on the last evening, but it counts only once register 41 has been written. A trace with another value in register 41 is replayed with that; 0 means 254.

**Load.** The twin's load reading is the share of the full output the servo gives, |clip(…)| / 123 ticks × 1000.

### Against the real arm

Traces of `data/servo_trace`. A trace from before the 25th is held out when (unix ms in its name / 1000, whole) % 3 = 0; the lab PC's fit used recordings with 50, perhaps some of these. Nothing was fitted to those of 2026-12-25 (names from 1798140518687). Blocks are stretches of runs less than a minute apart. Fingertip RMS in mm through the arm model, still · slow · fast · holding, without the weight of the held object:

| traces | runs · blocks | model before | now |
|---|---|---|---|
| 2026-12-25, keyed, empty hand | 90 · 10 | 1.28 · 2.13 · 3.34 · – | 1.16 · 1.14 · 0.87 · – |
| 2026-12-25, keyed, holding | 13 · 4 | 2.10 · 1.98 · 3.30 · 5.17 | 1.56 · 1.58 · 1.29 · 2.00 |
| 2026-12-25, policy, empty hand | 18 · 4 | 5.35 · 3.30 · 4.11 · – | 3.67 · 1.87 · 1.87 · – |
| 2026-12-25, policy, holding | 7 · 3 | – · 2.98 · 3.32 · 4.38 | – · 1.25 · 1.49 · 2.32 |
| before, 254, policy | 5 · 3 | 4.76 · 3.05 · 2.72 · 3.43 | 2.13 · 1.22 · 2.13 · 2.77 |
| before, 254, keyed | 33 · 3 | 1.37 · 1.74 · 2.30 · 3.13 | 1.25 · 1.16 · 0.93 · 1.75 |
| before, 50, policy | 32 · 20 | 2.73 · 3.28 · 3.97 · 3.11 | 1.21 · 1.71 · 2.74 · 2.71 |
| before, 50, keyed | 451 · 54 | 3.37 · 2.63 · 3.17 · 4.21 | 3.37 · 2.44 · 2.63 · 3.41 |

"Model before" had its own gains (kp up to 75), a friction that grew with the servo's own torque, and an acceleration per joint. The 451 keyed runs are led by a few in which the arm was stopped by something.

The loads were not used to fit anything here. In the fast reads of the policy runs with 254 they are 23, 38, 55, 23, 25 and 29 off the real ones (RMS, base to gripper).

- With 80 g on the pads (`--held 80`) the holding reads of the policy runs with 254 are 1.76 mm off. The white tape has not been weighed.
- What sets the pace is the profile inside the servo, not its strength: with the acceleration of 50 the load reads 140 to 360 of 1000 while the arm accelerates hardest (median per joint), at most 476.
- Goals pulled back by the servo server (`motion::ease_off`; traces before 2026-12-25 02:38 have the goal from before the pull) make no difference: it pulled in 2 of 182 holding reads.

### Give while the hand touches the desk

When the fingertips stand on the desk and the goal goes on down, the real joints keep turning, by 10 mm and more at the tips, at a low load. In the twin, `rl bench`, `seq` and `sysid` the contact stays hard and, while the hand touches the desk, shoulder_lift and wrist_flex read ahead of the link: read angle = link angle + servo torque / k, k = 8 and 4 N·m/rad (`dynamics::TOUCH_K`). The policies and the rules see the read angle.

On the runs of `pam-arm touch` (goal of the tips below 4.5 mm), shoulder_lift and wrist_flex together, RMS in ticks, and the tips in mm:

| runs | rigid | with give |
|---|---|---|
| held out: 1798116186660, 1798116210780, 1798116501227 | 20.3 · 7.1 mm | 5.4 · 2.5 mm |
| the other 8 | 32.1 · 8.7 mm | 6.2 · 4.7 mm |

- Three held-out runs at two places, (250, 50) and (300, 70) mm, are too few to settle the values, and only one of them goes deeper than 6 mm.
- Only one soft joint is not enough: 15 ticks with the wrist alone, 9 with the shoulder alone.
- The load says the same as the angles: from the extra tick error of the shoulder, 12 mm below the desk takes 0.5 to 0.9 N·m, a stiffness of 6 to 13 N·m/rad about the shoulder at four places.
- It is not play in a gear: play would give nothing at first and then stop hard. Here the force is there from the first millimetres and at (250, 50) it stops growing after about 6 mm, more like a base that lifts than a spring. At (160, 0) it keeps growing.
- At (160, 0) the model leaves the elbow 15 ticks off: the real elbow also goes on.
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
| lowest arm body origin above the desk | ≥ 60 mm | 77 mm |
| joint tracking error of the arm joints (server collision stop: 80 ticks) | < 60 ticks | ≤ 31 ticks |
| actuator force / torque limit of the arm joints (server collision stop: load 600/1000; load is PWM duty, which also rises with speed) | < 0.45 | ≤ 0.42 |

A program that fails is written to `<out>.rejected.json` with the report and nothing is sent.

## Fitting

`fit` replays every trace in the physics (arm + desk): the arm starts at the trace's start ticks at rest with the goal there, and each recorded goal enters the servo at its recorded send time (2 ms grid); the sim joint angle at each recorded read time (interpolated between steps) is compared with the read ticks. The gripper counts only while the executor leaves it free.

- **Prior.** The current model (`arm/calib/so101_dyn.json` over the MJCF). Prior widths: ×/÷ 4 for kp, damping, frictionloss and armature, ×/÷ 2 for the acceleration, ×/÷ 10 for creep, 40 ms for latency, 0.15 for load friction.
- **What is fitted.** Joints whose goal never changes in the traces keep the prior. Per joint kp, frictionloss, creep and load friction from every read; damping, armature, latency and acceleration only for joints with at least 100 reads within 0.5 s of a change of their goal (a trace of holds alone does not show them: status `no-motion`).
- **Method.** Maximum a posteriori Levenberg–Marquardt on all joints together: residuals weighted per joint by 1/(RMSE² · τ) with τ = (1 + ρ)/(1 − ρ) from the lag-one correlation of the residuals (fewer effective samples when they are correlated), the prior as extra residuals, a finite-difference Jacobian over every fitted parameter of every joint (so a joint's parameters also see their effect on the other joints), three damping values tried per iteration; latency starts from a 0–120 ms grid. Replays run in parallel; a 186 s trace fits in about 1 min on 32 threads.
- **Output.** The fitted values per joint, and `fit`: traces, reads, iterations, and per joint the RMSE before and after, the status of each parameter and its local standard deviation (Gauss–Newton, in fit coordinates: log values for all but latency and load friction).

## Results

### Synthetic recovery

`pam-arm sysid synth`: the excitation program simulated at register 41 = 50 with known servo values different from the prior on every joint (kp ×0.8–1.3, damping ×0.6–1.6, frictionloss ×0.6–1.5, armature ×0.7–1.6, acceleration ×0.8–1.4, latency 15–45 ms, creep ×0.1–0.5, load friction 0.05–0.25), goals every 22–28 ms, reads 6 ms after each goal, ±1 tick encoder noise on one read in five, rounded to ticks; then fitted from the prior (`data/sysid/synth/recovery.json`). The prior is the robot MJCF with an acceleration of 5000 ticks/s², whatever `arm/calib/so101_dyn.json` holds.

Fitted minus true, and the joint RMSE from the prior and from the fit (7492 reads, 16 iterations):

| joint | kp | damping | frictionloss | armature | acc | creep | friction_load | latency | RMSE prior → fit (ticks) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| shoulder_pan | +1 % | +4 % | +1 % | +6 % | -12 % | +8 % | -0.05 | -2.1 ms | 0.69 → 0.48 |
| shoulder_lift | +0 % | +12 % | +1 % | +19 % | -4 % | +12 % | -0.01 | -4.9 ms | 5.19 → 0.51 |
| elbow_flex | +0 % | +9 % | +10 % | +2 % | +7 % | +1 % | -0.06 | -0.3 ms | 2.65 → 0.5 |
| wrist_flex | +0 % | -1 % | +2 % | +4 % | +7 % | +4 % | -0.03 | +0.7 ms | 3.03 → 0.51 |
| wrist_roll | +201 % | +220 % | +207 % | +197 % | +5 % | -4 % | -0.10 | -0.6 ms | 0.81 → 0.5 |
| gripper | -0 % | +3 % | +3 % | +7 % | -1 % | +11 % | -0.10 | -1.0 ms | 1.14 → 0.47 |

Every joint ends at the noise floor of the recording (tick rounding plus the added encoder noise). Values that change the motion less than that stay near the prior or trade against each other; shoulder_pan and wrist_roll carry no gravity load, so they are the least determined joints: wrist_roll moves the same with its gain, damping, friction and inertia all three times as large.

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
