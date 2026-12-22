# Dynamic desk scene graph

`ondevice` keeps a scene graph of the desk next to the object memory: the objects, the desk surface and the gripper as nodes, their spatial relations as edges, and every change to them, with the time it happened, in the memory folder's event log. Code: `pipeline/src/dyngraph.rs` (relations, change log), `pipeline/src/maps.rs` (the object memory it reads: positions, states, moved-object links), `viewer/sgview/assets/index.html` (the scene graph card and the relation lines), `pipeline/src/bin/sgcheck.rs` (the check tool).

Objects come from one C-RADIOv4 pass per frame: masks from the SAM 3 point grid on the `sam3` head ([sam3.md](sam3.md)), identity from the `dino_v3_7b` head ([identity.md](identity.md)), names from the photo vectors ([objects.md](objects.md)).

## Nodes

| node | what |
|---|---|
| `O<id>` | a memory object: name, centre `pos`, box `extent`, state (`seen`, `held`, `carried`, `gone`), in `view.json` `objects` |
| `S0` | the support surface: `desk` for an arm stream with `--floor-z`, `floor` for a `--slam` run (there `--floor-z` is the known floor height in the tracking frame) or a run without `--floor-z`. In memory coordinates it lies at z = 0 |
| `G0` | the gripper |

`S0` and `G0` are listed in `view.json` `graph.places` (`{"id", "kind", "name", "z"}`).

## Relations

Measured every frame from the object boxes of the objects shown in the viewer (seen at least 5 times), and written as `view.json` `graph.edges`: `[subject, object, relation]`.

| relation | rule |
|---|---|
| `held_by` | `O → G0`: the gripper holds the object (state `held`, from the grasp in the arm stream). A held object has no other relation |
| `in` | `O → O`: at least 70 % of the subject's footprint lies in the container's box and the subject is no wider than the container on both axes, and either it lies inside (its bottom between the container's bottom − 1 cm and 1.5 cm below the container's top) or it stands in the opening of a deep container (container height ≥ 0.35 × its narrower width, subject narrower on both axes, subject top above the rim, subject bottom within 1 cm above the rim: the memory sees only the part above the rim) |
| `on` | `O → O`: at least half of the subject's footprint lies on the support's box, the support's footprint is at least 0.6 of the subject's, the subject's bottom is within 2.5 cm of the support's top, and the support's top is below the subject's top. Of several supports the highest wins, and `in` wins over `on` |
| `on` | `O → S0`: every object on the desk with no object under it. The bottom of an object seen only from above or beside the jaws often floats a few centimetres in the map; objects do not float, so the desk carries them |
| `next_to` | `O → O`: their boxes are at most 5 cm apart, whatever each stands on (a support switch keeps the neighbours), and neither is the other's support; it ends only when they are more than 7 cm apart; every such pair is kept (the viewer draws each object's 8 nearest) |

Objects that left the desk (`carried`, `gone`) have no relations. Room edges (`contains`, `door`, from the floor map) are in the same list for handheld runs.

A newly shown object takes part in relations once it has been shown for 3 s and detected in at least 2 keyframes, or at once when its state changes (the map shows it right away; pieces that appear and are forgotten within a few seconds leave no relations); its relations enter in that frame. After that a relation enters or leaves the graph only after the change held for 1 s (mask and depth noise moves box edges by a centimetre or two from frame to frame); a relation of an object whose state changed in this frame (grasped, released, removed, relinked) or that left the memory changes at once.

## Changes (`events.jsonl`)

One JSON line per change, `t` = frame time (seconds; the capture clock on a live arm, the stream time in a replay), `id` = the object:

| `ev` | meaning | extra fields |
|---|---|---|
| `new` | a new object is shown | `state`, `pos` |
| `seen` · `held` · `carried` · `gone` | the object's state changed: back on the desk, grasped by the gripper, taken away by a hand (covered, then its place is empty), removed (its place is empty) | `pos` (of `held`: where the object lay when it was grasped; the lifted place follows as `pos`) |
| `moved` | the same object (same id) is at another place: relinked by appearance after a hand or an unseen change moved it, or set down by the gripper away from where it was grasped (more than 3 cm across the desk) | `by` (`gripper`, `hand`, `unseen`), `from`, `pos` |
| `pos` | the object's centre moved more than 3 cm (also while held) | `pos` |
| `moving` · `still` | a person starts carrying the object in view, and it stops or leaves the view ([dynamic_bench.md](dynamic_bench.md), what moves in view); in between, `view.json` gives its present place as `moving` | `pos` (present · last seen place) |
| `forget` | the object left the memory (merged into another or pruned) | |
| `rel` | a relation appeared (`op` `+`) or ended (`op` `-`) | `rel`, `to` |

A gripper move therefore reads, for one id: `held`, `rel - on S0`, `rel + held_by G0`, `pos` …, `seen`, `moved` (by gripper, `from` = where it was grasped), `rel - held_by G0`, `rel + on S0`. The old place is empty in the memory from the grasp on: the held object's cells move with the jaws ([sim.md](sim.md)).

`view.json` `graph.events` carries the newest 40 lines for the viewer.

## Viewer

The `Scene graph` card (top right) lists what stands on what (desk, objects, gripper), the next-to pairs, and the 12 newest changes with their age. In the map, `on` and `in` are lines from the object's top to its support's top (orange, purple), `next_to` grey lines, and a moved object has a dashed orange line from its old place to it.

## Check tool

```
sgcheck <memory> [--scene <scene.txt>] [--moved x0,y0:x1,y1] [--from s] [--expect <file>]
```

Prints the change story (without `pos`) and one JSON line: relation changes per minute, the final edges; with `--scene`, for each object of the scene the live memory object within 5 cm and its support relation (`on S0` expected), and live objects matching no scene object; with `--moved` (mm), the object that stood at the old place before `--from` seconds: when it was grasped, moved and set down, whether the same id is live at the new place, the live objects left at the old place, and its final relations.

`--expect <file>` checks one expectation per line (positions in m, within 8 cm; times are stream seconds) and reports, per line, the time it happened, the id and whether it holds: `gone x y [after t]` (the object first seen there becomes carried, gone or forgotten after t, and nothing live is left there), `held x y`, `kept x y` (a live object there at the end with no `moved` event, a different id from every other `kept` line), `rel x y <relation> x2 y2|desk` (that relation between any objects at the two places; `next_to` in either order), `moved x0 y0 x1 y1` (the object first seen at the old place is live at the new one and nothing live is left at the old one), `carry x0 y0 x1 y1` (the object first seen at the old place is `held`, gets `held_by G0`, is set down and `moved`, and ends live at the new place with the same id `on S0`; it reports each latency, the old `next_to` partners and the seconds after `held` until each pair ends, the new ones and the seconds after the set-down until each begins (both at most 2 s), and every relation change between other objects from `held` until 10 s after the set-down, which must be none), `no_moved`. The expectations of the sim scenes are in `arm/scenes/expect/`. The JSON line also gives, for every object that stayed in the memory a minute or more, its relation changes per minute (median, how many above 1, the three highest), its flips per minute (relation changes in frames where neither of the two objects appeared, got its first relations, was forgotten, changed state or was moved: the relation changed while both objects stayed), and flicker (the same relation gained and lost, or lost and gained, within 10 s).

## Results (2026-12-21)

**Twin arm, the real test end to end.** `pam-arm twin` with the real desk (the blue 34 × 13 mm cap at (258, −10) mm), the live client (`pam-arm --live --arm 127.0.0.1:17755 --depth cam`) into `ondevice --serve`, no sweep: the map starts empty. Then `pam-arm pick-real` (removed on 2026-12-22, `pam-arm move` replaced it) `258 -10 --shape cup --d 34 --h 13 --name cap --place 200 -10 --mem <live memory> --go`, which looks at the pick spot first, picks, carries, sets down, looks at the place spot and goes home (docs/real-arm.md). The change story of the cap (`sgcheck`, seconds from the first event):

| t (s) | event |
|---|---|
| 0.0 | `new` O0 "bottle cap" at (257, −9) mm (from the look at the pick spot), `rel + on S0` |
| 30.8 | `held`, `rel − on S0`, `rel + held_by G0` (same frame as the grasp) |
| 44.0 | `seen` at (203, −9), `moved` by gripper (257, −9) → (203, −9), `rel − held_by G0`, `rel + on S0` |

Same id from the first look to the new place, 2 mm from where the cap was set down, no live object left at the old place, and no further event while the arm went home and stood at rest (25 s). The viewer through the whole run:

![Scene graph card and map while the twin arm moves the cap](results/scene_graph_twin_move.gif)

**Carry between neighbours on the twin (`pam-arm movebench`, map on).** `pam-arm twin arm/scenes/movebench_sg.txt` and
`pam-arm movebench arm/scenes/movebench_sg_plan.txt --arm 127.0.0.1:17755 --map on --sweep arm/scenes/movebench_sweep.json`, then
`sgcheck <out>/memory --expect arm/scenes/expect/movebench_sg.txt`: the arm carries a blue bottle cap from beside a blue box (45 mm gap) to beside an
orange box (45 mm gap) while a green cylinder stays. 6 of 6 expectations hold:

| stream s | events |
|---|---|
| 126.2 | `held`; in the same frame `rel + held_by G0`, `rel − on S0`, `rel − next_to` (blue box) |
| 139.8 | `seen` at (184, −81) mm, `moved` by gripper (257, −9) → (184, −81); in the same frame `rel − held_by G0`, `rel + on S0`, `rel + next_to` (orange box) |

The cap keeps its id, the old place is empty, the three other objects keep their ids, and no relation between the other objects changes
from the grasp until 10 s after the set-down. The same carry with 55 mm gaps (`movebench_sg55`, no neighbours within 5 cm) also holds 6 of 6.

![Scene graph card while the twin arm carries the cap from the blue box to the orange box](results/scene_graph_twin_carry.gif)

**Scripted sim scenes (`sgcheck --expect arm/scenes/expect/<scene>.txt`, true depth unless noted).** Times are stream seconds.

| scene | expectation | got | id |
|---|---|---|---|
| `moved_away` (hand carries the white mug off screen, frames 70–125) | old place empty after 7 s, no `moved` | `carried` at 7.9 s, nothing live at the old place, 0 `moved` | O2 |
| `moved_away` | blue mug, tape, triceratops kept | blue mug O0, tape O1 kept; the triceratops is never mapped | |
| `moved_away`, model depth | the same | `gone` at 13.4 s, 0 `moved`; blue mug and tape kept, triceratops not mapped | O6 |
| `moved_carry` (hand moves the white mug 14 cm in view) | same id at the new place | `moved` at 12.5 s; the piece on the other side of the parked jaws joins it: 4 mm from the true place, 8.6 × 11.3 × 7.6 cm | O2 |
| `clutter` (18 objects, three identical blue mugs) | no `moved`, three mugs three ids | 0 `moved`, mugs O20, O24, O45 | |
| `clutter` | triceratops `in` the bowl | `O27 in O7` | |
| `clutter` | crayon box `in` the white mug | the two are one memory object (O69), so no `in` | |
| `pick` (sweep, then the arm picks the crayon box) | box `held`, the other four kept, no `moved` | `held` at 20.9 s of the pick stream with `rel − on S0`, `rel + held_by G0` and its `next_to` gone in the same frame; the other four kept, 0 `moved` (7 of 7) | O12 |

17 of the 18 clutter objects are mapped and 17 stand `on S0`.

**Real wrist recordings (relation flicker).** `pam-arm --replay data/calib/rec_<t> --depth cam` into `ondevice --no-drop`; the recordings hold 25–30 frames over 1.5–2.5 min. Relation changes per object per minute (objects kept a minute or more) are 1.0–3.8 (median), almost all from objects appearing and from a large object growing over smaller ones (they become `in` it). Flicker, the same relation gained and lost (or lost and gained) within 10 s, is zero in all three:

| recording | span (s) | objects | relation changes / object / min (median) | flips / object / min (median · max) | flicker events | flicker / object / min (max) |
|---|---|---|---|---|---|---|
| rec_1797676668 | 115 | 6 | 1.04 | 0 · 0.52 | 0 | 0 |
| rec_1797681090 | 96 | 11 | 1.88 | 0 · 0 | 0 | 0 |
| rec_1797694824 | 142 | 7 | 3.82 | 1.29 · 1.85 | 0 | 0 |

The flips of rec_1797694824 are one frame (120 s) where a large "paper" object grew over three smaller ones and they became `in` it.

**Dense real stream (cap260).** `ondevice --stream data/calib/cap260/stream.bin --no-drop` replays 2591 frames over 155 s of a cluttered desk where a hand moves several objects. 47 objects are kept a minute or more; relation changes per object per minute are 3.7 (median). Flicker is 60 events, at most 2.81 a minute for one object; flips are 0.47 (median) and 5.73 (max) per object per minute. Fragments that live 3–5 s get their first relations 3 s after they appear, so most leave none. Each `next_to` pair depends only on its own two boxes, so a support switch or a new close neighbour changes no other pair; on this desk an object has up to 12 neighbours within 5 cm (3.8 on average).

When the carry stopped on a servo collision stop (a run before the smooth carry), the arm went back along its way with the cap and set it down where it was picked; the graph read `held` → `seen` 3 mm from the grasp spot, with no `moved`.

**Hand-moved mug (sim, `moved_carry`, true depth, replay of the kept stream).** The white mug keeps its id across the move: `moved` (by `unseen`: the hand covered the mug and its old place went empty in the same frame) 11.2 s into the stream, from (516, 181) to (455, 29) mm. Beside the parked gripper the mug at the new place is mapped as two pieces (docs/identity.md); both stand `on S0`.

**Real desk, wrist camera at the rest pose (50 s, no sweep).** Three objects, all `on S0`, `next_to` between each pair (a can and two small key-sized pieces 2–5 cm apart); one fragment appeared and was forgotten 2.3 s later, its relations leaving in the same frame. Relation changes: 14 a minute in the first 50 s while objects were still appearing.

## Compared with TrackGraph

TrackGraph (NTNU ARL `trackgraph` on Hydra, the design the identity layer follows) keeps tracked 3D segments as object nodes under Hydra's places, rooms and buildings (`src/frontend/trackgraph/segment_objects.cpp`, `include/hydra/frontend/tracked_object_types.h`):

| | TrackGraph | this scene graph |
|---|---|---|
| object relations | none between objects (one parent link per node from the nearest-neighbour connector) | `on`, `in`, `next_to` between objects and the desk, `held_by` the gripper |
| object moved while tracked | same id; the mesh vertices it covered are only added, never removed, so the old place stays part of the object | same id; the old place is cleared (cells move with the gripper; a hand-moved object's old entry goes when its place is seen empty) |
| object moved out of view | the lost track is frozen as a historical record; re-identification rejects candidates outside a radius, so the moved object becomes a new id | relinked by appearance to the old id with `moved_from` (docs/identity.md) |
| robot holding an object | not modelled | `held_by G0` from the grasp in the arm stream; the object travels with the jaws |
| changes over time | first and last seen times and counters per object | `events.jsonl`: added, held, moved (by gripper, hand, unseen) with from and to, removed, forgotten, relation gained or lost, each with its time |

## Compared with DovSG

DovSG (Yan et al., `BJHYZJ/DovSG`) builds a tree of object nodes under a floor node and updates it after each of the robot's own pick and place steps (`dovsg/memory/scene_graph/scene_graph_processer.py`, `dovsg/memory/instances/instance_process.py`, `dovsg/controller/controller.py`):

| | DovSG | this scene graph |
|---|---|---|
| object relations | `on` (support below with the smallest height gap, top-view alpha-shape overlap), `belong` (parts such as handles), `inside` (95 % of the points in a part-bearing parent's hull) | `on`, `in`, `next_to` from object boxes, `held_by` the gripper; each change needs 1 s unless the object's state changed |
| when the graph changes | after each robot pick or place: the wrist camera looks again, relocalizes, deletes stored points that the new views contradict, and rebuilds the affected part of the graph | every frame of the live stream, whoever moved the object |
| object moved | new detections match old instances by 0.5 spatial + 0.4 appearance + 0.1 text ≥ 0.75; with no spatial overlap the score stays below the bar, so a moved object becomes a new node | same id: carried with the gripper, or relinked by appearance after a hand or an unseen change, with `moved_from` |
| robot holding an object | not modelled (pick and place send poses only) | `held_by G0` from the grasp in the arm stream |
| changes over time | a saved snapshot per step (`memory/step_N/`), no times or change events | `events.jsonl` with the time of every added, held, moved, removed and forgotten object and every relation gained or lost |
