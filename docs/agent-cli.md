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
