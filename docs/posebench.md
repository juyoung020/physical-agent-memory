# Pose of a moved object, from the grasp to after the release

`pam-arm posebench` runs whole takes (grasp, carry, put down) in the physics and scores, every 20 ms, the pose the map gives the object against the true pose. It uses the CPU only: no arm, no camera, no map process.

```bash
pam-arm posebench                                  # every arm/scenes/pose_*.txt, 12 worlds each
pam-arm posebench arm/scenes/pose_tube.txt --worlds 32 --out tube.json
pam-arm posebench --save data/pose                 # also write what each take gives the map
pam-arm posebench --moved data/pose                # score <scene>.<world>/moved.jsonl next to the present map
```

## What runs

- **Arm**: the servo line of the twin arm (`twin.rs`) and the motion code of the servo server (`motion.rs`: key motion, gripper executor, collision stop) on a virtual clock. Speeds are those of `pam-arm move`.
- **Truth**: the object poses of that physics.
- **`now`**, the present map: the grasp is noticed by `held::RealTracker` as on the real arm; the object is rigid to the gripper; at the release it is set upright on what is under it (the rules of `release_on`, `resting` and `surface` in `pipeline/src/maps.rs`, on the mesh points, with the whole desk seen).
- **`moved`**: poses read from `moved.jsonl`. An object that is not in the list follows `now`.
- **`truth`**: the true poses put in as `moved`. They must score 0 and the command fails if they do not.

## Worlds that differ from the map

The plan and the map use the scene file. In worlds 1 to n the truth differs; world 0 is the scene as written, and its numbers are too good to be true. The first table is worlds 1 to n.

| | range |
|---|---|
| place of the grasped object | 5–10 mm off, any direction, ±5° |
| mass · friction | × 0.5–2 · × 0.6–1.2 |
| gripper force · servo gain and friction | × 0.7–1 · ± 20 % |
| joint zeros | ± 0.5° (the readings do not show it) |
| walls of the map mesh | 0–8 mm too thick |
| joint readings | 0–60 ms late |
| place after the camera looked again | 2–4 mm off |

The same `--worlds` gives the same worlds each time. The size, height and shape of the object are otherwise those of the map.

## Scores

Position is that of the object's middle. Tilt is how far its upright axis is from the true one, turn is about the vertical. For round objects (`round` line) a turn about their own axis does not count.

- **in the jaws**: from the moment the servo server says it holds, to the release, while both jaws touch the object.
- **slipped out, jaws still closed**: the object has fallen and the server still says it holds.
- **0.2 s after the release** and **0–3 s after**.
- **jump when the camera looks again**: the error 3 s after the release, which is how far a camera that sees the truth will move the object.
- A **pushed neighbour** is any other object that moved more than 2 mm.

Takes in which a grasp did not lift the object are counted and left out of the tables.

## Scene lines

They stand beside the lines of [sim.md](sim.md#scene) in `arm/scenes/pose_*.txt`. Millimetres and degrees.

```text
take <name> dx dy z jaw wide [lean]   grasp: point from the object's middle, fingertip height over the desk, direction the jaws close, width there, hand lean
put x y up turn [lean]                put its middle at x y, `up` higher than it was grasped, turned by `turn`
again                                 close the hand again where it just opened, then the next `put`
look | wipe                           go up, wait 3 s, the camera sees every object again; `wipe`: the map is cleared and made anew
lift h                                how high it is lifted (60)
quick                                 no pause after the grasp
lose f                                the jaws give way at this part of the way across; the server does not notice
round <name> ring | cup | rod         round about the vertical (ring: also upside down) or along its length
```

## Files of a take

`--save` writes `<scene>.<world>/`: `map/` (a memory folder), `trace.jsonl` (as `data/servo_trace`, times from 0; `legs` in the first line are the key requests the arm got), `events.jsonl` (each look or wipe with the map folder of that moment) and `truth.jsonl`.
`moved.jsonl` has one line per moment, times on the clock of `trace.jsonl`:

```json
{"t": 1.42, "moved": [{"id": 0, "r": [1,0,0, 0,1,0, 0,0,1], "t": [0,0,0.01], "still": false, "base_t": 0.0}]}
```

`p' = r p + t` in the arm frame (m), from the place in the map read at `base_t`. The same base goes on from the last value, so a repeated value does not undo what the camera corrected; a new base goes on from the present pose; a base from before a `wipe` is dropped. Without `base_t` it is the first map, or the one after the last wipe.

## Results (2026-12-25, `phys-scenes`, `--worlds 4`)

30 scenes, 146 takes: 116 in worlds that differ from the map, 30 in the exact world. Four worlds of `pose_brief` and `pose_topple_low` start with the open hand inside the object and are not run.
In the differing worlds 77 of 132 grasps lifted the object (the arm goes to the place on the map, 5–10 mm off, without looking first); the table has the 66 takes in which every grasp did.

Present map (`now`), median · 90 %, worlds that differ:

| | sideways mm | height mm | tilt ° | turn ° | distance mm |
|---|---|---|---|---|---|
| in the jaws | 5.5 · 12.3 | 1.5 · 7.7 | 1.5 · 4.1 | 1.0 · 12.1 | 7.1 · 13.4 |
| slipped out, jaws still closed | 17.2 · 44.7 | 0.1 · 21.9 | 0.1 · 1.2 | 2.4 · 6.2 | 25.2 · 44.9 |
| 0.2 s after the release | 5.5 · 10.9 | 0.0 · 0.5 | 0.0 · 1.4 | 1.3 · 13.3 | 5.5 · 14.6 |
| 0–3 s after | 5.5 · 15.5 | 0.0 · 0.1 | 0.0 · 1.7 | 1.2 · 13.6 | 5.5 · 15.5 |
| jump when the camera looks again | 5.6 · 15.8 | 0.0 · 0.1 | 0.0 · 0.1 | 1.2 · 13.6 | 5.6 · 16.6 |

In the exact world the jump is 3.3 · 26.8 mm.
The scenes in which the object does not stay standing where it is let go have the large jumps (median · 90 %, two takes each): toppled box 50 · 52 mm, dropped on the way 48 · 53 mm, box off the edge 32 · 34 mm, tape on a book's edge 20 · 26 mm, cup from 5 cm 11 · 15 mm. A plain put-down is 2.5–10 mm.

Checks of the scorer: true poses through `moved.jsonl` score 0, and 7.0 mm when shifted by 7 mm, in `pose_wipe`, `pose_look` and `pose_topple` (15 takes, with looks and a wipe); unit tests put in known shifts, tilts and turns and read them back.
The run took 16 minutes on five threads with a load average near 140 on 12 cores; its time on an idle machine is not measured.
