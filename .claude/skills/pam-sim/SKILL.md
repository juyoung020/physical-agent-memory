---
name: pam-sim
description: Plan and check SO-101 arm actions in simulation before the real arm — list objects from a scan memory or a sim scene, plan a pick with collision checks, look at wrist-camera shots, scan a scene and measure depth and map quality. Use whenever the task is to pick, reach, look at, or map objects on the desk with the arm, to test something "in sim first", or to judge depth or map quality.
---

# Sim first, then the real arm

Everything here runs on the PC; nothing moves the real arm. Coordinates are the arm base frame in mm: x forward, y left, z up, desk top z = −15.
Build once: `cargo build --release -p pam-arm -p ondevice` (binaries in `target/release/`). Models are found in `$ONDEVICE_MODELS`, the repo `models/`, then `C:/ondevice/models`.

Watch a scene in the viewer: `pam-arm view arm/scenes/<scene>.txt [--pick <id>]` → `http://127.0.0.1:8092/` (model depth; `--depth gt` for true depth, `--port` for another port).

## 1. Know the desk

| Source | Command | What it is |
|---|---|---|
| Sim scene (truth) | `pam-arm objects arm/scenes/desk.txt` | the scene's real objects, ids = order in the scene file |
| Map built from the wrist camera | `pam-arm objects data/memory/desk_model` | what the memory holds (ids `O<n>`) |

Each object: `name`, `center_mm`, `size_mm` (long / short / height), `long_axis_deg`, `dist_from_base_mm`, `graspable_width`. `gripper_max_open_mm` is measured from the jaw meshes.

Scenes: `desk`, `ring`, `mix1`, `mix2` (objects in front of the arm), `pick`, and `center` (arm in the middle, objects all around; its `around` sweep also looks behind the arm).

To get a memory for a scene: `pam-arm scan arm/scenes/<scene>.txt --name <n> --exit` (about 2.5 min; writes `data/memory/<n>_model` and `<n>_gt` and prints depth, map and object scores). Without `--exit` the two viewers stay up on 8092 (model depth) and 8093 (true depth).

## 2. Plan a pick

```
pam-arm plan pick <memory dir | scene.txt> <id> [--scene arm/scenes/<scene>.txt] [--shots <dir>]
```

- From a memory, add `--scene` so the path is also checked against the true objects (what the memory missed).
- `status`: `ok` (with a sim scene: a physics candidate held and lifted it; `promoted_from` keeps a failed box check) · `physics_fail` (no physics candidate held and lifted it) · `collision` (best path still touches something; see `collisions`) · `unreachable` · `too_wide` · `not_found`.
- `grasp`: `config` (`front` = reach out towards the object, `over` = arm folded back over the base for objects behind it, about 0.20–0.30 m from the base), tilt from vertical (0° first, then 15–60° outwards; chosen by the IK for `over`), approach vector, gripper open / close angles, opening.
- `waypoints`: `start → rise → pre → open → grasp → close → lift`, joint angles in rad (6 values, last = gripper) and the gripper point in mm.
- `tried`: every tilt and approach distance with its failure or collision count.
- `physics` (with a sim scene): every grasp variant (tilt × azimuth × grasp depth × approach distance) run in physics in about 0.4–0.7 s; `chosen`, its `result` (`held`, `lift_mm`, `disturbed_max_mm`, `arm_contacts`) and `trajectory` (50 Hz joint targets incl. gripper, replayable 1:1 on the real arm).
- `--shots <dir>`: wrist-camera PNG per waypoint; read them to check that the object sits between the jaws.
- `pam-arm --sim <scene> --pick <id> --fps 0 --sim-save <dir> --out <file>`: wrist-camera frames (every 0.1 s) of the chosen candidate picking the object in physics (model depth by default, `--depth gt` for true depth).

Only an `ok` plan with `physics.ok` is a candidate for the real arm; `physics.trajectory` is what it would play.

## 3. Depth quality (when depth or maps look wrong)

- `pam-arm depth-bench data/depthbench/desk data/depthbench/ring [--depth <provider>] [--every N] [--note text]` — model depth vs true depth on photoreal renders; pass = objects median ≤ 10 mm, all median ≤ 8 mm, all p90 ≤ 30 mm, coverage ≥ 95 %. Results append to `data/depthbench/leaderboard.jsonl`.
- `pam-arm check` / `pam-arm quality <scene> <memory>` — objects found and map vs true surface.

Details: `docs/sim.md`, `docs/agent-cli.md`.

## Real arm

Moving the real arm needs the user's confirmation every time; see `CLAUDE.md` (팔 · 카메라 · GPU).
