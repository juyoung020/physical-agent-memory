# Dynamic object mapping benchmark

The memory is scored with the [Dynamic Object Mapping Benchmark](https://github.com/neoul-ro/dynamic-object-mapping-benchmark)
(Meridian): a camera goes the same route twice; between or during the two laps objects are moved, swapped, removed or added.
The score asks whether the map keeps each object's `obj_id` when it moves, notices removed and added objects, and keeps the
unchanged ones in place. Two scenario sets use it:

- **Office** (Isaac Sim, room scale): the published `static`, `dynamic1`, `dynamic2` sequences.
- **Desk** (the real SO-101 wrist D435): the same three sequences recorded on our desk, with hand-written ground truth.

Both write `map_timeline.csv` (`frame,obj_id,x,y,z,label,moving`) into the memory folder, and the benchmark's own scorer
(`dynamic-object-mapping score`, Python, installed outside this repository) judges it.

## Output: `map_timeline.csv`

`ondevice` writes `<out>/map_timeline.csv` on every run (`pipeline/src/timeline.rs`). After each processed frame it takes the
current map — objects seen at least 3 times (`KNOWN_OBS`; the viewer waits for 5, so an object glimpsed on the first lap
is already known when the second lap sees it better), not `gone` or `carried`, not a wall, floor or
ceiling piece (`--structural`) — and writes it whole when it changed (an object added or dropped, or one moved by 5 mm or
more), or an object's `moving` flag changed. The scorer holds each snapshot until the next one. Positions are the object
centres in the map frame, metres. `label` is the object's name at that frame (used only by `score --class-check`). `moving` is 1 for an object held by the gripper, and for whatever moves in
view (below), written at its present place also when it is not in the map yet.

**What moves in view** (`pipeline/src/motion.rs`). A surface point of the present depth frame that lies where a depth frame of
the last 1.5 s saw empty space came there since; if the previous compared frame (at least 0.25 s earlier) already had that
surface, it has stopped. Places that were hidden or outside the earlier view are unknown and never count, so an object the
camera only passes, whose visible part and centre slide, stays still. The rule uses depth and camera poses only: no masks, object
ids or tracks. Neighbouring moving pixels form one mover, placed at the median of their points. Its id is the map object whose
mask it fills (at least 30 % of the mask's depth pixels), kept while it is carried; without one it gets its own number from
2^30.

| number | value | where it comes from |
|---|---|---|
| empty: seen deeper by | 1 cm + 0.011 z² (z in m) | 1 cm: two views of a still desk by the real arm agree within 7–11 mm for 99 % of points at 0.15–0.35 m (`take5`). 0.011 z²: three times the noise of the difference of two stereo depths, σ = 0.05 px · z² / (385 px · 0.05 m), the D435's focal length and baseline |
| looked at in the earlier frame | the nearest depth within 1 cm around the point, unknown beside a hole | the same pose error, sideways; stereo depth is wrong at the rim of holes |
| smallest mover | 20 px and 4 cm² | picked on `take5`: the wrong depth patches beside holes there stay below it |
| compared time, farthest surface | 1.5 s, 6 m | picked on `static` and `dynamic2` |

Measured on the CPU without segmentation (`--seg none --vit none`): `static` and `dynamic1` (nothing moves in view) 0 marks;
`dynamic2`, movers laid over a stored map, precision 0.907, recall 0.670, F1 0.771. Five recordings of the real arm looking
over a still desk: 66 of 8507 frames marked, most of them at stereo depth errors far below the desk. Boxes drawn into the
real depth of `take5` and moved at 0.15 m/s are marked in 59 % (40 × 150 × 25 mm) and 78 % (30 mm cube) of the frames that
show them, a 12 mm flat one in 4 %. The depth is blank while the gripper holds an object, so a held object is known from the
gripper, not from this rule. It takes about 20 ms per 640 × 480 frame on one CPU thread.

- **Object points.** At the end of a run `map_points.npz` holds the points of every listed object (keys `<id>@<frame>`, metres
  from the centre reported at that frame, at most 2000), again when its cell count changed by a quarter. The scorer needs them
  to credit one map object that covers several true ones and to leave pieces of walls out of the errors.
- **Frame numbers.** Frame-table and TUM inputs (`--tum`): the index of the frame's time in the input list. Stream inputs
  (`--stream`): the count of frames received; replay with `--no-drop` so that every recorded frame arrives.
- **Stream inputs** also write `frames.csv` (`frame,stamp_ns,t`: index, time from the first frame, stream time in seconds),
  `poses.txt` (TUM, camera optical frame in the map frame) and `intrinsics.json`, for the desk ground-truth converter.

## Office

### Input

`ondevice --tum <sequence folder>` reads the benchmark layout directly when the folder holds `frames.csv` and `poses.txt`
(`pipeline/src/tum.rs`): `frames.csv` (`frame,stamp_ns,rgb,depth,…`), `poses.txt` (TUM `t x y z qx qy qz qw`, camera optical
frame → world), `intrinsics.json` (`fx fy cx cy`), depth PNG in millimetres. The world is already Z up, so the map uses it as
it is: `map_timeline.csv` is in the benchmark's world frame. Only these allowed inputs are read; `instance/`, `objects.csv`,
`object_poses.csv`, `changes.csv` are ground truth.

**Identity.** Each frame is segmented by `seg_frame` (`pipeline/src/main.rs`), which hands the RADIO features of the
segmenter's own pass (DINOv3-7B head: prototypes and tracks; SigLIP2-g head: picture vectors) to the object memory, as the
stream input does, so every object keeps its gallery of appearance records (`maps::Rec`).

**Floor.** Without `--floor-z` the camera height comes from depth (`floor_drop`, `pipeline/src/main.rs`): points of the
lower half of the image, binned in 4 cm by their drop below the camera; the floor is the lowest place where a 3-bin window
holds `FLOOR_MIN_FRAC` of them, at the median of the samples within ±2 cm of the window's fullest bin; the height is the
median of the last 15 frames. On Office dynamic1 it is 1.40 m, the given camera height.

The released archives (`dataset-office-seed1-v1`) hold `raw/color`, `raw/segmask`, `gt_pose.txt` and `gt/`. The scorer reads
the toolkit layout, so each sequence is rearranged once: `color → rgb`, `segmask → instance`, `gt_pose.txt → poses.txt`,
`gt/* → .`, and the `frames.csv` header becomes `frame,stamp_ns,rgb,depth,instance`.

```
target/release/ondevice --tum data/bench/meridian/data/dynamic1 --every 3 --no-drop --complete none --out data/bench/meridian/mem/dynamic1
mkdir -p preds/dynamic1 && cp data/bench/meridian/mem/dynamic1/map_timeline.csv preds/dynamic1/
dynamic-object-mapping check-submission data/bench/meridian/data preds
dynamic-object-mapping score data/bench/meridian/data preds [-v]
```

### Repeat runs without a GPU

```
target/release/ondevice --tum <data>/<sequence> --every 3 --no-drop --complete none --seg-cache <store> --score --out <dir>
```

- `--seg-cache <store>` keeps the masks and identity features of every segmented frame. A frame found in the store is read instead of segmented, and a run whose frames are all there needs no GPU. File names are the hash of the photo; the identity features also carry the hash of the frame before, which they are linked to. So all sequences share one folder and equal frames are segmented once. Use a new folder after a change of the segmentation model or its settings.
- Features are stored in half precision and the first run uses the stored values too, so all runs on one store see the same input.
- `--score` writes only what the scorer and the change list read (`map_timeline.csv`, `frames` tables, `events.jsonl`): no viewer files and no point map. The timeline is byte-identical to that of a full run.

Three sequences of 946 segmented frames in parallel, masks from the ground truth (12 a frame) in the store, 32 threads: 79 s with `--score`; four full runs in parallel took about 280 s. The scorer takes 2 s once its tables are cached.

## Desk

The same three sequences on the real desk, at desk scale.

| sequence | what happens |
|---|---|
| `static` | two sweeps, nothing changes (false alarms) |
| `dynamic1` | between the sweeps, while the arm rests and the camera sees no objects, a person moves, swaps, removes and adds objects |
| `dynamic2` | the same kind of changes, but each move and swap is done by hand in front of the camera during the second sweep; removals and additions still between the sweeps |

### Recording

1. Start the servers (`pam-arm servo <port>`, `pam-arm camera`) with a current `arm/calib/so101.json`.
2. Every lap of every sequence is `target/release/pam-arm sweep --go`: from rest, five fixed places to look from, back to rest
   ([agent-cli.md](agent-cli.md#sweep-the-desk-real-arm)). The recordings made before 2026-12-23 used an older route
   (a 3 × 5 grid there and back, 106 s); compare laps of one route only.
3. Record the stream of each sequence to a file:
   `target/release/pam-arm --live --arm 127.0.0.1:7755 --depth cam --out data/bench/desk/<seq>.mmf`.
   Start it before lap 1, sweep (lap 1), make the between-lap changes while the arm rests, sweep again
   (lap 2), then stop the recording.
4. Objects: 8–12 rigid objects of at least 3 cm, apart from each other. Each moved object goes more than 0.2 m; swapped
   objects are more than 0.2 m apart.

### Ground truth file (`gt.txt`)

Arm frame, millimetres, degrees, stream (Unix) seconds; `#` starts a comment.

```
desk_z <mm>                                       # desk plane height in the arm frame (as measured for this session)
lap1_end <t>                                      # the arm is back at rest after lap 1
object <id> <class> <sx> <sy> <sz> <x> <y> <yaw>  # one per object present at the start: box size, box centre on the desk, yaw
move <id> <x> <y> <yaw> <t_start> <t_end>         # new place; dynamic1: t_start = t_end (between the laps)
swap <idA> <idB> <t_start> <t_end>                # A takes B's place and B takes A's
remove <id> <t>
add <id> <class> <sx> <sy> <sz> <x> <y> <yaw> <t>
```

`class` is a free word (it is used only by `score --class-check`). In `dynamic2` a hand move is taken as a straight slide
from `t_start` to `t_end`.

### Converter and scoring

```
target/release/ondevice --stream data/bench/desk/<seq>.mmf --stream-rate 0 --every 1 --no-drop --out data/memory/bench_<seq>
target/release/deskbench data/bench/desk/<seq>/gt.txt data/memory/bench_<seq> data/bench/desk/gt/<seq>
mkdir -p preds/<seq> && cp data/memory/bench_<seq>/map_timeline.csv preds/<seq>/
dynamic-object-mapping score data/bench/desk/gt preds --d-match 0.20 --d-near 0.05 --dyn-d-match 0.05
```

`deskbench` (`pipeline/src/bin/deskbench.rs`) writes the toolkit's ground-truth folder: `metadata.json` (lap 1 ends at the
last frame before `lap1_end`), `objects.csv` (with sizes), `object_poses.csv` (start state; one row per frame during a
hand move), `changes.csv`, `frames.csv`, `poses.txt`, `intrinsics.json`, and `instance/<frame>.png`: each present box
drawn from that frame's camera (nearest box per pixel). The scorer counts an object as well seen from these masks
(400 px in 10 frames).

Desk radii: `--d-match 0.20` (never further; also the "moved" distance and the swap tolerance), `--d-near 0.05`
(on-object radius and the lap-to-lap pairing radius), `--dyn-d-match 0.05`. The footprint margin is a constant of the
toolkit: in a local copy set `segmentation.py` `SEG_MARGIN_M = 0.01` (Office: 0.10).

## Desk, moved by the arm (`pam-arm movebench`)

No person is needed: the arm itself moves the objects between the two sweeps and the truth is written from what it did.

```
target/release/pam-arm movebench <plan.txt> --dry                 # print the plan, no motion
target/release/pam-arm movebench <plan.txt> --map off --go        # real arm (default 127.0.0.1:7755); without --go the plan is only printed
target/release/pam-arm twin arm/scenes/movebench.txt              # the same on the twin arm
target/release/pam-arm movebench arm/scenes/movebench_plan.txt --arm 127.0.0.1:17755 --map on --sweep arm/scenes/movebench_sweep.json
```

The run (`arm/src/movebench.rs`): a new map (`pam-arm live`, own folder and port 8095, or the next free port above it when 8095 is taken; `--port` takes exactly that one) · sweep 1 (`pam-arm sweep`, or `--sweep <keys.json>`)
· with `--map off` the map is stopped and saved · `pam-arm move` for each `move` line, with the mapped objects as obstacles
· the map is started again on the same memory · sweep 2 · score. With `--map on` the map keeps running while the arm carries.

`plan.txt` (mm, degrees): `object <id> <class> <sx> <sy> <sz> <x> <y> <yaw> [box|cup|cyl]` and `move <id> <x> <y>`; places,
old and new, at least 100 mm apart. An object counts as the one at a place within 50 mm. A move that fails (no plan, or the jaws close on nothing at every try) stops the run without a score and prints why.

| score (`score.json`) | meaning |
|---|---|
| `found`, `appear_s` | in the map after sweep 1; seconds from the start of the sweep |
| `same_id`, `error_mm`, `link_s` | the object's old map id is at the new place; distance to the commanded place; seconds after the release (`--map off`: after the map is back) |
| `old_cleared`, `clear_s` | nothing is left at the old place; seconds as above |
| `still_lost`, `still_id_changed` | objects nobody moved that disappeared or got another id |
| `extra` | objects in the map that are not in the plan (arm, pieces, or things left out of the plan) |

An id that `events.jsonl` records as `new` again after the move is a different object, and an object missing from the last `view.json` counts
as gone. The map shows an object from its 5th view, so a short sweep can miss one that sweep 2 then finds.

The true new place is where the arm was told to put the object, so `error_mm` holds the placing error too. The seconds include the
time until the sweep looks there. `gt.txt` in the folder is the `deskbench` truth file; with `--map on --record` the stream is kept as
`stream.mmf`, to replay and score with the toolkit as above. The twin arm stops on load in the far poses of the default sweep, so its plan comes with a
shorter one (`arm/scenes/movebench_sweep.json`, 79 s). The live map needs about 4 GB of GPU memory next to other maps.

## Objects the arm moved, in a recording (`pam-arm carried`)

Scores the map after every object the real arm put down in a recorded stream. The place it is compared with comes from the recording alone, not from masks or the map.

```
target/release/ondevice --stream data/bench/desk/<rec>.mmf --every 20 --scene-vox 0.002 --no-drop --max-depth 1.2 --min-depth 0.1 --floor-z -0.015 --complete off --seg-cache <store> --out <mem>
target/release/pam-arm carried data/bench/desk/<rec>.mmf <mem> [<mem of another version> …] --json <rec>.json --shots <folder>
target/release/pam-arm carried --sum *.json          # one table over all recordings, one column per memory folder
```

**Reference** (`arm/src/carried.rs`). All frames before the grasp and all frames after the release (15 per second, until the next grasp) give two pictures of the place from above: colour and height in 2 mm cells. The raised patch under the jaws in the first picture is searched in the second, turned and shifted. `--shots` writes both with its outline. A move counts for the place only when enough of the object was seen and the two pictures agree; for id, name, ghosts and split records every move of a known object counts. Along a long object the first 25 mm are left out: its flat ends do not show in depth, and the map often knows only one end. Height is the change since before the grasp.

| value | meaning |
|---|---|
| first photo, 2, 5, 10 s, last | distance and height error at that time; `last` is before the next grasp |
| never within 1 cm | not at 1 cm when the watch ended |
| share of the first 20 s | time with both place and height within 1 cm |
| along a long object too | the same distances with nothing left out; the offset between the two ideas of the middle is taken from before the grasp |
| jump | from the first place the map has after the release to its last one, nothing left out. The map writes a place down when it changes by more than 5 mm along an axis, so smaller jumps read as 0 |
| lost · not scored | objects the map no longer has (counted as infinitely far off) · moves without a reference, by reason, `tipped` among them |
| ghosts · second records | records born after the grasp, nearest to the old · the new place |

With `--every 20` the map sees a photo every 1.3 s, about the live rate.

Eleven recordings of 2026-12-22 (37 moves of a tape roll, a flat 16 cm tube and a toothpaste sachet; 33 scored for the place), replayed from stored masks with the rules of [identity.md](identity.md#moved-objects). Means of three runs: runs differ, because the threads finish in another order. "The six" (`sms4 body2 fine1 sweep_move_sweep1 cover_final follow4`, 19 moves, 18 scored) were not looked into while the rules for the turn in the jaws and for partial views were made.

| | all eleven | the six |
|---|---|---|
| first photo: within 1 cm across the desk · in height | 0.58 · 0.94 | 0.59 · 0.94 |
| 5 s after | 0.85 · 1 | 0.89 · 1 |
| 10 s after | 0.91 · 1 | 1 · 1 |
| never within 1 cm: across · height (moves) | 2.7 · 0 | 0 · 0 |
| share of the first 20 s within 1 cm (both) | 0.81 | 0.85 |
| same id · same name (of 37, of 19) | 35.7 · 36 | 19 · 19 |
| ghosts · second records at the end | 4 · 7 | 2 · 4 |

A tape roll lands 11 to 20 mm off in the first photo: besides being pushed to the fixed jaw it ends about 10 mm to the side, which nothing predicts yet; the next photo that shows it corrects it.

## Where a put-down object stands, from the motion record (`pam-arm carried --find`, `--puts`)

Compares ways of moving an object along with the arm: each gets the map before the grasp and the recorded joints, and says where the object stands after the release. The answer is held against the place the map has once the camera saw the object again.

```
target/release/pam-arm carried --find data/servo_trace <saved map folder>... <data/real/move_…>... > puts.jsonl
target/release/pam-arm carried --puts puts.jsonl [--with shadow=<answers.json>] [--json <file>]
```

`--find` looks through the motion records for a grasp and its release and keeps those with the place before and after known; the others are counted by reason. `knows` is `pose` (whole pose, from two saved maps or the same mesh in both) or `place` (the middle only; no lean, no turn). `--puts` compares `rigid` (fixed to the jaws from the moment they close, then set upright, as the map does) and `replay` (the motion played again in the physics, `arm/src/seq/stand.rs`). `--with` adds answers from elsewhere: a list, or one per line, of `{"put", "id", "r": [9], "t": [3]}`, world to world from the place on the map before the grasp, row by row. For round objects no turn is given. The camera's place itself differs by up to 1 cm with the direction it looks from.
