# Agent commands

JSON commands for an agent such as Claude Code: what is on the desk, and whether the arm can pick an object without touching anything. They run on the PC and never move the arm. The project skill `.claude/skills/pam-sim/SKILL.md` gives Claude Code the same loop in short.

Coordinates are the arm base frame in mm: x forward, y left, z up. The desk top is at z = −15.

## Objects

```
pam-arm objects <memory dir | scene.txt> [--floor-z m] [--robot <MJCF>]
```

- **Memory folder** (`data/memory/<name>_model`, written by `ondevice`): the objects in `view.json` that are not gone. Their shape comes from the object points (`objects/O<id>_points.ply`), moved back by the floor offset (`--floor-z`, default −0.015).
- **Scene file** (`arm/scenes/*.txt`): the scene's true objects, measured from their mesh vertices. Ids follow the order in the file.

Shape from points above the desk (more than 4 mm up):

- the long axis is the principal axis of the points across the desk;
- length and width are the 3–97 % spread along the two axes;
- the top is the 95th percentile of the heights.

| Field | Meaning |
|---|---|
| `center_mm` | footprint centre (x, y) |
| `size_mm` | `long`, `short`, `height` above the desk |
| `long_axis_deg` | direction of the long axis from x |
| `dist_from_base_mm` | horizontal distance from the base |
| `graspable_width` | `short` + 12 mm fits the gripper's widest opening |
| `name`, `state`, `last_seen_s`, `n_obs` | from the memory |

`gripper_max_open_mm` is measured from the jaw meshes (93.5 mm). Take the gripper point (MJCF `gripperframe`) and keep the jaw vertices within 3 cm behind it to 1 cm ahead along the approach axis and 2 cm to each side. The opening is the gap between the two jaws along the closing axis (hinge axis × approach axis).

## Pick plan

```
pam-arm plan pick <memory dir | scene.txt> <id> [--scene <scene.txt>] [--shots <dir>] [--floor-z m] [--robot <MJCF>]
```

1. **Grasp height.** 25 mm below the object's top, or half its height when it is lower, and at least 8 mm above the desk. The lowest vertex of the two jaw meshes, open at `grasp` and closed at `close`, stays at least 3 mm above the desk: when it is lower, the grasp point is raised by the shortfall plus 1 mm and the grasp is solved again (up to four rounds, never above the object's top; otherwise the tilt fails with `jaw_floor`).
2. **Arm configuration** (`grasp.config`). The shoulder pan turns ±110°, about a vertical axis 39 mm in front of the base origin, and positive pan turns the arm to the right. Two configurations cover every bearing:
   - `front`: the pan points the arm at the object and the arm reaches forward. Used when the object's bearing from the pan axis is within ±110°.
   - `over`: the pan points the arm away from the object, and shoulder lift and elbow fold back over the base, so the gripper reaches down behind it. Used when the bearing from the pan axis, turned by 180°, is within ±110°.

   `front` is tried first, then `over`.
3. **Approach.** For `front`: straight down first. If the IK has no solution, the gripper tip is tilted outwards, away from the base, by 15, 30, 45 and 60°, then by the 5° steps in between up to 75°, and last with the tilt left to the IK. For `over`, the wrist flex sits at its limit and each reachable point has one tilt, so the IK chooses the tilt (pulled weakly towards straight down) from four folded-back seeds.
4. **Grasp pose.** For each tilt:
   1. IK puts the gripper point on the grasp spot with the gripper's x axis along the approach.
   2. The wrist roll is chosen so the closing axis lies along the object's short axis. If the IK then fails, the roll turned by half a turn is tried.
   3. The gripper opens to the smallest angle that gives the width plus 12 mm, plus another 20 mm (or as wide as it goes) when the object comes from a memory, whose widths can come out 1–2 cm small.
   4. The target is shifted so that the middle of the jaw gap falls on the object's centre, and the IK runs again (three rounds).
5. **Waypoints.**
   - `start`: the scene's start pose.
   - `rise`: 8 cm straight up.
   - `pre`: 10, 7 or 5 cm back along the approach.
   - `open`, `grasp`.
   - `close`: the angle where the opening is the width minus 8 mm.
   - `lift`: 12 cm straight up, or 9 or 7 cm when the IK has no solution higher up.
6. **Collision check.** Joint angles are interpolated in 15 steps per segment. At every step, every third triangle of the arm meshes is tested against:
   - the desk;
   - the arm's own base (the box around the base body's meshes), for every mesh from the upper arm to the jaws (`self:base`);
   - the other objects' boxes from the source, grown by 1 cm;
   - with a scene, the true objects' boxes.

   From `open` on, only the two jaws may enter the target object.

   Steps are checked in parallel, one thread per step, and merged in step order. A plan takes about 0.4 s and `objects` about 0.2 s. Scene textures are read only when a picture is drawn (`--shots`).
7. **Choice.** The first configuration, tilt and approach distance with no contact wins. Otherwise the plan with the fewest contact points is returned with status `collision`.
8. **Physics.** With a sim scene (a scene file, or `--scene`), every grasp candidate is run in physics ([docs/sim.md](sim.md#physics)) and the result goes into `physics`. When a candidate passes (held, lifted, still held after the shake check, no slip or sag, nothing disturbed), the status is `ok` and `grasp`, `waypoints`, `checked`, `collision_points` and `collisions` describe that candidate; a plan that was `collision` or `unreachable` before physics keeps the old status in `promoted_from`. A plan whose status would be `ok` becomes `physics_fail` when no candidate passes. Candidates: the chosen plan first, then for `front` every tilt × azimuth × grasp depth × approach distance, and for `over` (tilt from the IK) every grasp depth × approach distance.

| Field | Meaning |
|---|---|
| `status` | `ok`, `physics_fail`, `collision`, `unreachable`, `too_wide` or `not_found` |
| `promoted_from` | with a sim scene: `collision` or `unreachable` when the box check failed and a physics candidate succeeded |
| `grasp` | `config` (`front` or `over`), `tilt_deg`, `approach`, `pre_back_mm`, `tcp_mm`, `close_axis`, `open_mm`, `gripper_open_rad`, `gripper_close_rad`, `ik_err_mm` |
| `waypoints` | name, six joint angles in rad (the last is the gripper) and the gripper point in mm |
| `collisions` | per segment, arm mesh and object touched: number of points, first step and first point |
| `tried` | every configuration, tilt and approach distance with its IK failure or contact count (`tilt_deg` is `null` when the IK chose it) |
| `checked` | steps, objects checked and the true object matched to the target |
| `shots` | with `--shots`: one wrist-camera PNG per waypoint |
| `physics` | with a sim scene: candidates run, the chosen one, its result and its joint trajectory (below) |

| `physics` field | Meaning |
|---|---|
| `ok` | at least one candidate passed: held and lifted the object, still held it after the shake check, did not slip or sag, and did not disturb the others |
| `candidates`, `succeeded` | candidates run and how many passed |
| `chosen` | index into `tried` of the winner (smallest `margin`, then least disturbance, then earliest), or `null` |
| `margin` | the winner's margin: the smallest grip force and friction scale (1, 0.5, 0.3) it still passes at |
| `sensitivity` | the winner at each reduced scale: `scale`, `ok`, `fail`, `lift_mm`, `slip_mm`, `sag_deg` |
| `tried` | per candidate: `config`, `tilt_deg`, `azimuth_deg`, `depth_mm`, `pre_back_mm`, `ok`, `fail`, `lift_mm`, `slip_mm`, `sag_deg`, `disturbed_max_mm`, `margin` (`null` when it failed) |
| `result` | the winner's run (or candidate 0's when none passed): `held`, `jaw_pads_touching`, `lifted`, `lift_mm`, `held_after_shake` (`null` when the shake check did not run), `slip_mm`, `sag_deg`, `tilt_deg`, `mass_kg`, `disturbed_max_mm`, `disturbed`, `arm_contacts`, `arm_desk_commands`, `duration_s`, `warnings`, `fail`, `stopped_after` |
| `waypoints` | the winner's waypoints |
| `trajectory` | the winner only: `rate_hz` (50), `joints`, `units` (rad) and `q_rad`, one 6-value command per 20 ms from `start` to the end of the hold after `lift` — exactly the position targets physics was driven with, so the real arm can replay it 1:1 |
| `overlaps_ignored` | object pairs that start interpenetrating in the scene and are set not to collide with each other |

On `arm/scenes/desk.txt`, from the true objects:

- The triceratops at 27 cm passes the box check, tilted 15°.
- The toy car at 45 cm is reachable only at 50°, and that path sweeps through the bowl and the blue mug: `collision`.
- The crayon box at 50 cm is `unreachable`.

In physics on `desk.txt`, the triceratops is `physics_fail`: across 47 candidates the jaws land on the frill (about 70 mm wide at the grasp height) and nothing holds it. On `arm/scenes/pick.txt` the same toy, placed closer, and the crayon box are `ok` (7 of 43 and 21 of 38 candidates pass, lifted 115 and 89 mm, both still holding at 0.3× grip force and friction).

Over the 146 plans for every object of the scan memories in `data/memory` (`*_gt` and `*_model`, each with `--scene` of its scene file): 62 `too_wide`, 26 `unreachable`, 22 `collision`, 22 `physics_fail` and 14 `ok`, 1 of them `promoted_from` `collision`. Of 2005 physics candidates, 3 end `dropped`, 32 `slipped` and 26 `sagged`. Of the 13 `ok` plans with physics, 8 still pass at 0.3× grip force and friction, 2 at 0.5× and 3 only at 1×. A plan takes 0.57 s on average (median 0.28 s), the physics part 0.41 s.

## Watch a scene

```
pam-arm view <scene.txt> [--pick <id> [--pick-at mm]] [--depth gt] [--port 8092] [--out <memory dir>]
```

Maps the scene with the `--sim` sweep (model depth unless `--depth gt`), then with `--pick` plays the pick, all into one `ondevice` with its viewer on `http://127.0.0.1:8092/`. The memory folder (default `data/memory/view_<scene>`) works with `objects` and `plan pick` above. Details: [sim.md](sim.md#viewer-in-one-command).

## Joint-level drive

```
pam-arm drive <scene.txt> --run <program.json> [--view 8592]      # one program (or a JSON array of commands), report, exit
pam-arm drive <scene.txt> [--port N] [--view P | --stream <file|->] [--stream-speed x] [--out <dir>]   # session
pam-arm drive-send <port> '<json>' | @<file> | -                  # send to a --port session, print the answers
```

A low-level tool for an agent that reasons for itself (Claude): no planner, no preset motions. The agent writes the joint values of all six joints (the gripper is joint 6), their timing and the order of keyframes, the whole sequence runs at once in physics, and the report gives back what happened in numbers. `plan pick` and `objects` are the high-level tools.

- **Physics.** The C++/CUDA engine in `physics/` (`phys::Model`), one CPU thread per run: the arm is the MJCF position servos (forcerange 3.35 N·m), one command per 20 ms (50 Hz, 10 steps of 2 ms), the same as `plan pick`'s `physics.trajectory`. A 17 s program takes 0.25–0.7 s (25–45× real time). Objects that the arm cannot come near during the program are set aside (`parked`) and put back unchanged; one the arm or a moved object comes within 30 mm of is woken and the run starts again.
- **Units.** Angles in degrees (`{"cmd":"config","units":"rad"}` switches), lengths in mm, times in s. Joints `pan lift elbow wflex wroll grip` (or the MJCF names); `info` gives the ranges (pan ±110°, gripper −10° closed to 100° open), torque limits, the home pose and every object (centre, long-axis angle, length / width / height, top, mass, distance and bearing from the base). The arm reaches behind itself folded back over the base (lift and elbow negative, wflex near −90°).

### Program

```json
{"cmd": "run", "goal": {"target": 0, "lift_mm": 60, "place_mm": [190, -70]}, "level": 5,
 "keys": [{"label": "pre",   "t": 1.5, "q": [-10.3, 2.0, -33.4, 95, 90, 60]},
          {"label": "down",  "t": 3.0, "q": [-10.3, 6.9, -3.3, 77.1, 90, 60]},
          {"label": "close", "t": 3.8, "q": {"grip": -10}}, ...]}
```

- `keys`: each with `t` (s from the start) or `dt` (s after the previous key), and `q` (6 values, `null` keeps the previous; or `{joint: value}`) or `dq` (added to the previous key), optional `v` (velocities for `hermite`). `interp`: `minjerk` (default, stops at each key), `spline`, `pchip`, `hermite`, `linear`. `retime: true` stretches time to keep within `vmax` / `amax` (default 172°/s, 1146°/s²).
- `q50`: instead of keys, the raw 50 Hz command rows, with `labels: [{t, label}]` to split them into segments.
- `from`: `reset` (default for `run`), `current` or a `mark` name. `commit: true` makes the end state the session state.
- `goal` (all optional): `target` object id, `lift_mm`, `place_mm` `[x, y]`, `place_yaw_deg`, `place_tol_mm` (20). It sets what counts as a failure.
- `until: {"contact": "object" | "desk" | "self" | "any" | <id>, "force_n": 0.3}`: stop at the first such contact (`stopped` in the report).
- `variants: [{"name", "keys": {"<label>": {"q" | "dq" | "dq_key" | "t" | "dt": ...}}}]` or `sweep: {"kf", "joint", "set" | "add": [values]}`: the program with those changes, all run in parallel from the same start, one row each (`detail: i` adds variant i's full report). Nine 16 s variants take 0.6 s.

### Report

| Level | Field | What |
|---|---|---|
| 1 | `verdict` | `OK sim=10.40s wall=235ms held@3.42s lift=107mm placed 3.5mm from goal upright` or `FAIL t=… kf=<label>: <first failure>` |
| 2 | `failures`, `events`, `stopped` | every failure; time line: `contact` (link and object or desk, kind `arm-object` · `arm-desk` · `self` · `object-object`, from–to, peak normal force, depth), `first_contact_target`, `grasp_established` (pad gap), `lifted_off`, `slip`, `set_down`, `release` (position, height), `drop`, `grip_lost_on_desk`, `target_at_rest`, `toppled`, `saturated` (a joint at its torque limit while lagging more than 3°) |
| 3 | `keys` | per keyframe: commanded and reached joints, error, time to reach or why not (`blocked: <link> touching <thing>`, saturated, still moving), tip position and tilt, clearance to the desk and the nearest object, and with a target: tip in the object's frame (along long / short axis, above top), jaw gap, pad positions, gap minus object width; `speed` if a limit is exceeded |
| 4 | `target`, `others_moved` | object start, highest lift and when, final position, yaw, tilt, upright, held at the end, grasp and release times, place error (xy and yaw); every other object that moved more than 1 mm |
| 5 | `hint` | for the first failure with a direction (missed grasp, too low a lift, place error, desk hit): the tip move in mm and joint changes for it — least squares, keeping the tilt, single joints — and the Jacobian in mm per degree |
| 6 | `trace` | `trace: {"from_s", "to_s", "rate_hz"}`: rows of time, joints, velocities, commands, torques, pad forces and target position |

Failures: a joint commanded beyond its range, an arm link on the desk (over 1 N or 2 mm deep), on a non-target object (0.1 N) or on itself, pushing the target over 15 mm before grasping it, another object moved over 5 mm, the jaws closing on air or with one jaw only (with the miss in the object's frame), a drop, the goal lift or place not met, still holding at the end, the target toppled (over 30°).

### Session commands

One JSON object per line (an array runs in order and stops at the first error unless `continue_on_error`), one JSON answer per line: on stdin, or on `--port` with `drive-send`.

- `info`, `state` (joints, velocities, torques and their fraction of the limit, tip pose, jaw gap and pads, held object, moved objects, every contact with force; `fk: true` adds link poses), `fk {q}` (tip and link poses without moving).
- `move {q | dq, duration | speed, joint_duration, joint_delay, profile, hold_s}`, `traj` (a program from the current state), `grip {to: "open" | "close" | angle}`, `wait {s}`, `moveto {xyz_mm, approach?, dry?}` (IK on request; `dry` only returns the joints). Each runs in physics from the current state and returns the level-3 report.
- `look {cam: "wrist" | "over" | "both", eye_mm, at_mm, fov_deg, depth}`: PNGs (RGB | depth) in `--out` with the pixel of every object in view; `replay {at_s | every_s, cam}` re-runs the last program and shoots at those times (`every_s` also writes a contact sheet); `sheet {images}`.
- `reset`, `undo {n}`, `mark {name}`, `restore {name}`, `export {path, run: "last" | from: <mark>}` (50 Hz rad rows, the real arm's replay format; written only).

### Viewer

`--view <port>` starts `ondevice` with its viewer on `http://127.0.0.1:<port>/`, maps the scene with the `--sim` sweep (true depth, memory `data/memory/drive_<scene>`), then streams the wrist camera, joints and the held object of every committed move and of `replay {"stream": true}` at simulated speed (`--stream-speed`). With `--run` it streams the program and keeps the viewer up. `--stream <file|->` writes the same frames for an `ondevice` started by hand.

### Verified runs

Both programs are in `arm/drive/` (`pam-arm drive arm/scenes/pick.txt --run arm/drive/pick_place.json`, `pam-arm drive arm/scenes/center.txt --run arm/drive/behind.json --view 8592`).

- `pick.txt`, crayon box (object 0) to `[190, -70]`: approach with the wrist rolled 90° so the jaws close across the 30 mm side, 9 keys, 10.4 s: `OK held@3.42s lift=107mm placed 3.5mm from goal upright`, nothing else moved (wall 235 ms). The second try had placed it 27 mm off; the level-5 hint (pan +7.6°, lift −6.1°, elbow +5.1°) put on the place keys fixed it.
- `center.txt`, the triceratops behind the base (object 6, at −220, 0) to `[170, -20]` in front: rise, swing the pan to +100°, fold over the base with the wrist rolled −58° (jaws across the 42 mm side), grasp, unfold over the top, swing to −100°, put it down in front, 14 keys, 17.4 s: `OK held@7.20s lift=474mm placed 3.8mm from goal upright`, nothing else moved (wall 647 ms). On the way, the reports showed the fixed jaw landing on the toy (`blocked: gripper/fixed_jaw_pad touching o6`), creep slip in a shallow grasp, and a jaw grazing the mug at the place.
