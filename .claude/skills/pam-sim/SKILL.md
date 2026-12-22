---
name: pam-sim
description: Plan and check SO-101 arm actions in simulation before the real arm — list objects from a scan memory or a sim scene, plan a pick with collision checks, write joint-level motion sequences yourself and run them in physics with a detailed report (pam-arm drive), look at wrist-camera shots, scan a scene and measure depth and map quality. Use whenever the task is to pick, reach, look at, or map objects on the desk with the arm, to test something "in sim first", or to judge depth or map quality.
---

# Sim first, then the real arm

Sections 1–4 run on the PC in simulation; the commands that move the real arm are under [Real arm](#real-arm). Coordinates are the arm base frame in mm: x forward, y left, z up, desk top z = −15.
Build once: `cargo build --release -p pam-arm -p ondevice` (binaries in `target/release/`), then `target/release/pam-arm models fetch` for the model files, arm meshes and sim objects ([docs/setup.md](../../../docs/setup.md)). Models are found in `$ONDEVICE_MODELS`, the repo `models/`, then `C:/ondevice/models`.

Watch a scene in the viewer: `pam-arm view arm/scenes/<scene>.txt [--pick <id>]` → `http://127.0.0.1:8092/` (model depth; `--depth gt` for true depth, `--port` for another port).

## 1. Know the desk

| Source | Command | What it is |
|---|---|---|
| Sim scene (truth) | `pam-arm objects arm/scenes/desk.txt` | the scene's real objects, ids = order in the scene file |
| Map built from the wrist camera | `pam-arm objects data/memory/desk_model` | what the memory holds (ids `O<n>`) |

Each object: `name`, `center_mm`, `size_mm` (long / short / height), `long_axis_deg`, `dist_from_base_mm`, `graspable_width`. `gripper_max_open_mm` is measured from the jaw meshes.

Scenes: `desk`, `ring`, `mix1`, `mix2` (objects in front of the arm), `pick`, `center` (arm in the middle, objects all around; its `around` sweep also looks behind the arm), `still` (a still camera), `desk_calib` (an uncalibrated arm), `clutter` (18 objects, touching duplicates, a box in a cup, 3 cm objects), `gaps` (identical pairs 0.5–4 cm apart) and `flat` (phone, paper, pen; an object removed, a dark stretch). Scan photos look like the real C270 (shadows, blur, exposure drift, noise, MJPEG).
Long session: `--loops n` feeds the sweep n times; restart: `--restart-at <frame>` restarts `ondevice` on the same memory folder.

To get a memory for a scene: `pam-arm scan arm/scenes/<scene>.txt --name <n> --exit` (about 2.5 min; writes `data/memory/<n>_model` and `<n>_gt` and prints depth, map and object scores). Without `--exit` the two viewers stay up on 8092 (model depth) and 8093 (true depth).

## 2. Plan a pick

```
pam-arm plan pick <memory dir | scene.txt> <id> [--scene arm/scenes/<scene>.txt] [--shots <dir>]
```

- From a memory, add `--scene` so the path is also checked against the true objects (what the memory missed).
- `status`: `ok` (with a sim scene: a physics candidate held and lifted it and still did in at least 90 % of 32 perturbed worlds; `promoted_from` keeps a failed box check) · `not_robust` (held in the nominal world, but no candidate reaches 90 % of the perturbed worlds: do not send it to the real arm) · `physics_fail` (no physics candidate held and lifted it) · `collision` (best path still touches something; see `collisions`) · `unreachable` · `too_wide` · `not_found`.
- `grasp`: `config` (`front` = reach out towards the object, `over` = arm folded back over the base for objects behind it, about 0.20–0.30 m from the base), tilt from vertical (0° first, then 15–60° outwards; chosen by the IK for `over`), approach vector, gripper open / close angles, opening.
- `waypoints`: `start → rise → pre → open → grasp → close → lift`, joint angles in degrees (6 values, last = gripper) and the gripper point in mm; `program` is the same as `drive` keys, ready to send as `run`.
- `tried`: every tilt and approach distance with its failure or collision count.
- `physics` (with a sim scene): every grasp variant (tilt × azimuth × grasp depth × approach distance) run in physics, the nominal passes again in 32 perturbed worlds (`robust.pass_rate`, per candidate in `tried`); `chosen`, its `result` (`held`, `lift_mm`, `disturbed_max_mm`, `arm_contacts`) and `trajectory` (50 Hz joint targets incl. gripper, replayable 1:1 on the real arm).
- `pam-arm plan score <scene.txt> <plan.json>`: rerun a saved plan's program in the nominal and the 32 perturbed worlds (e.g. after the object was measured somewhere else).
- `--shots <dir>`: wrist-camera PNG per waypoint; read them to check that the object sits between the jaws.
- `pam-arm --sim <scene> --pick <id> --sim-save <dir> --out <file>`: wrist-camera frames (every 0.1 s) of the chosen candidate picking the object in physics (model depth by default, `--depth gt` for true depth).

Only an `ok` plan with `physics.ok` is a candidate for the real arm; `physics.trajectory` is what it would play.

## 3. Drive the joints yourself (low level)

When the high-level plan does not fit (an odd object, a place goal, a motion around the base), write the motion yourself and let physics judge it:

```
pam-arm drive arm/scenes/<scene>.txt --run prog.json [--view 8592]     # one program or a JSON array of commands
pam-arm drive arm/scenes/<scene>.txt --port 8593 [--view 8592]         # session; then pam-arm drive-send 8593 '<json>'
```

Every answer is one line of JSON with `ok` (`drive-send` exits 1 on `ok:false`). Defaults keep it safe: keys are slowed to the speed limits (`retimed`), a run that misses its last key, holds a joint (gripper too) at its torque limit over 1 s or over 80 % of it for 2 s (STS3215 overload) fails, a failed live move rolls back, `grip close` closes until the jaws meet something, squeezes 2.5 mm and then holds at 70 % torque, a close that meets nothing or stops at the wrong width fails the grasp check (re-scan and retry), `export` writes only OK runs, unknown fields are errors.

Fast loop (fewest round trips): keep one session (`--port 95xx`), `{"cmd":"info"}` for the ids, then
- `{"cmd":"draft","target":id,"place_mm":[x,y]}` (`target` may be a memory object `"O3"` with `--memory`) — the tool builds key programs from `grasps` + IK (approach, transit, place turned so the object stays upright), runs all of them in physics at once, refines the best and answers with `program` (send it as `run`), `chosen`, `trail`, a compact report and `robust` (how many of six copies with the target moved ±10 mm / turned ±10° still pass; `{"cmd":"robust","program":…}` does the same for any program). Aim for all six: the real arm carries the memory's 1–2 cm centre error. Add `"pour_into":id` to pour from the held vessel into another (about 1.5 min: the water is particles and weighs on the vessel; pour poses that would overload a joint with the full vessel are left out). Pick-and-place is usually `OK` in one call.
- Your own program: `{"cmd":"solve","program":{...run...},"free":["lower","open","down.pan"]}` — runs it and applies the fixes itself (hint moves on the failing phase's keys, small moves, raises, slower segments, all variants in parallel) until `OK` or no progress; it moves only the `free` keys/joints, at most `max_deg` (20°), and reports `changed`.
- A plain `run` answers compactly (verdict, first failure, `at`, `fix.apply` = new `q` of that phase's keys, or `next` when no single move fixes it); add `"level":4` or `5` only when you need the event list or key table.

Details by hand:
- `{"cmd":"info"}` first: joint ranges, home pose, the gripper, every object (centre, true body centre, long-axis angle, size, top, form, narrowest width across the jaws). Degrees, mm, s.
- Work from data, not images: `{"cmd":"shape","id":i}` (body centre vs bounding box, sections, wall and opening of a cup, rim height, handle and its hole, centre of mass; true mesh next to the sim collision model, which fills cavities and handle holes), `{"cmd":"grasps","id":i}` (ranked pinches across the body, on a rim or a handle that fit the jaws: tip, `close_dir`, approach, gripper angles, joints, pre pose, contact parts, slip risk, clearance; `physics.ok` says whether the sim's collision model allows it), `probe` (surfaces along a ray), `reach` (closing directions and tilt possible at a point; when not, `why` and `nearest_z_mm`). With `--memory <dir>` the same for the memory's object meshes (`mem: "O3"`), which is what the real arm will have.
- Declare the grasp you aim for: `"goal":{"grasp":"g1"}` — key rows then give `tip_vs_grasp` and the miss hint aims at that grasp; `pads_on` and contact events name the part touched (rim top, outer / inner wall, handle, base, "filled in physics").
- `{"cmd":"run","goal":{"target":id,"lift_mm":60,"place_mm":[x,y]},"level":5,"keys":[{"label":"pre","t":1.5,"q":[pan,lift,elbow,wflex,wroll,grip]},...]}`: the whole sequence in physics in well under a second. Gripper −10° = closed, up to 100° = open.
- With `"level":5`: read `verdict`, then `failures`/`events` (contacts with what and where, grasp, slip, release, drop), `keys` (per keyframe: reached or what blocked it, tip in the object's frame, jaw gap, pad positions), `target` (final pose, place error), `hint` (joint changes for the tip correction). Change the keys and run again; `variants` / `sweep` try several at once.
- `fk {q}` and `moveto {xyz_mm, dry:true}` give joint values for a tip position; `state`, `look {cam:"both"}` show the current state and wrist / outside camera PNGs.
- The jaws close in the plane of the wrist roll. The tip is the fixed pad's inner face: put it the grasp's `margin_mm` (15 mm when the opening allows) outside the object on one side (the `tip_mm` of a grasp candidate), not at the object centre; the pads open 68 mm at most. Memory objects are planned on the memory mesh only, as on the real arm.
- Behind the base: fold over (lift and elbow negative, wflex near −90°); there the jaws close tangentially and the tilt follows from the distance (`reach`). `moveto` finds it from the `over` seed. An object carried over the top arrives upright when the place pose's closing axis is the pick's turned 180° about the vertical.
- Water: a scene line `liquid <id> <particles>` fills that cup with 5 mm spheres that physics steps with the arm. Pour with `"goal":{"pour_into":<id>}`: the verdict adds `poured N/M into o<id> spilled K` and `liquid` has the counts per vessel. The mouth's lowest rim point is where the water leaves: put it over the target's opening (`shape` gives rim height and mouth radius, `fk` the pose). Example: `arm/scenes/pour.txt` with `arm/drive/pour_water.json`.

Full reference: `docs/agent-cli.md` (Joint-level drive).

## 4. Depth quality (when depth or maps look wrong)

- `pam-arm depth-bench data/depthbench/desk data/depthbench/ring [--depth <provider>] [--every N] [--note text]` — model depth vs true depth on photoreal renders; pass = objects median ≤ 10 mm, all median ≤ 8 mm, all p90 ≤ 30 mm, coverage ≥ 95 %. Results append to `data/depthbench/leaderboard.jsonl`.
- `pam-arm check` / `pam-arm quality <scene> <memory>` — objects found and map vs true surface.

Details: `docs/sim.md`, `docs/agent-cli.md`.

## Real arm

- `pam-arm move <O<id>|name|x y> --to <x> <y>` plans moving an object of the live map; the same line with `--go` moves the arm. `pam-arm rest` and `pam-arm grip-cal` always move it. Arguments, answer fields and what to do on a failure: [docs/agent-cli.md](../../../docs/agent-cli.md#move-an-object-real-arm).
- Moving the real arm is allowed without asking (user, 2026-12-21): announce the move, keep the planner collision check, end at the rest pose with torque off, and agree the time with any other session using the arm; see `CLAUDE.md` (팔 · 카메라 · GPU). Real inputs read the wrist camera calibration `arm/calib/so101.json` (`pam-arm calib`, docs/calibration.md).
