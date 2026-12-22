# Experiments: dynamic objects

[한국어](experiments.ko.md)

What has been measured about noticing and following changed objects, under which conditions, and what it does not show.
How to run the benchmark: [dynamic_bench.md](dynamic_bench.md). How identity works: [identity.md](identity.md).

Rules of this page: every number names its data release, build and depth source; a number from a partial or simulated run says so;
"open" means not measured yet.

## 1. Meridian benchmark, all metrics

Release `office-seed1-v2`: one office, three sequences of 2838 frames (two laps, 10 Hz, 720 × 480, exact depth and poses).
Scored objects: at least 1600 px in 10 or more frames, 141 in `static`, 125 in `dynamic1` and `dynamic2`. Changes in each dynamic
sequence: 7 moved, 7 removed, 6 added, 1 swapped. In `dynamic2` the moves happen in view.

### Targets

| metric | target |
|---|---|
| moved · removed · added · swapped, recall | 7/7 · 7/7 · 6/6 · 1/1 in both dynamic sequences |
| false changes on `static` | near 0 |
| moving objects (`dynamic2`) | found while they move; false alarms on still scenes at most 5 |
| static objects F1 | not lower than before a change |
| time from the first clear view of a change to the map | under 0.5 s |

### Release v2

| metric | static | dynamic1 | dynamic2 |
|---|---|---|---|
| static objects P / R / F1 | open | open | open |
| change detection P / R / F1 | n/a | open | open |
| moved / removed / added / swapped | n/a | open | open |
| false changes | open | n/a | n/a |
| moving objects P / R / F1 | n/a | n/a | 0.803 / 0.720 / 0.759 (TP 175, FP 43, FN 68) |
| moving false alarms (frames) | 6 | 12 | n/a |
| class check (names must match too) | open | open | open |
| reaction time per change | open | open | open |

The two moving rows come from the moving-surface rule alone, run without segmentation; its constants were chosen on release v1 and
not changed for v2.

### Release v1 (24 changes, objects from 400 px)

Scores of v1 and v2 are not comparable (glass, visibility limit and changes differ). Every third frame segmented.

| metric | static | dynamic1 | dynamic2 |
|---|---|---|---|
| static objects P / R / F1 | 0.833 / 0.590 / 0.690 | 0.803 / 0.588 / 0.679 | 0.804 / 0.592 / 0.682 |
| change detection P / R / F1 | n/a | 0.105 / 0.333 / 0.160 | 0.108 / 0.333 / 0.163 |
| moved | n/a | 0/6 | 0/6 |
| removed | n/a | 2/6 (FP 5) | 2/6 (FP 6) |
| added | n/a | 6/6 (FP 63) | 6/6 (FP 60) |
| swapped | n/a | 0/6 | 0/6 |
| false changes | 54 | n/a | n/a |

Two conditions held these scores down and are part of every v1 number:

- The benchmark's exact depth entered as model depth, so the rules for sensor depth were off: a removed object needed 6 empty views
  instead of 3, and the fast relink of a moved object never ran.
- No object points (`map_points.npz`) were submitted, which the scorer uses to credit touching objects and to set wall pieces aside.

### Where the changes are lost (v1 `dynamic2`, one by one)

A change counts only if four steps all work: the object is in the map on its own after lap 1, its old place is judged empty, its
record survives until the new one is found, and the two are linked.

| | changes |
|---|---|
| found | 8 of 24 |
| lost because the wrong object was chosen (identity) | 2 |
| lost earlier: not in the map, inside a clump with neighbours, old place not judged empty, or link refused for lack of evidence | 14 |

8 of the 24 objects that left a place were not in the map before the change. 43 of the 60 false "added" objects had been observed in
lap 1 but were first shown in lap 2, because the map shows an object from its fifth observation.
Object ids were matched to the ground truth partly through a reconstructed log.

## 2. Moving objects

Rule: a surface that appears where depth saw empty space within the last 1.5 s is moving. It uses no masks and no ids.

| | P | R | F1 | false alarms on `static` |
|---|---|---|---|---|
| chaining detections by place (v1) | 0.058 | 0.046 | 0.051 | 165 |
| surface in space seen empty (v1) | 0.907 | 0.670 | 0.771 | 0 |
| the same rule and constants on v2 | 0.803 | 0.720 | 0.759 | 6 |

- Real desk, recordings with the D435 on the moving arm: 1.0 % of 6430 frames carry a false mark, most of them depth errors below
  the desk. A tube carried by the gripper is not marked, because depth is missing between the jaws; the gripper state covers that case.
- Moving boxes drawn into real depth: a 25 mm high tube is marked in 59 % of the frames that show it, a 30 mm cube in 78 %, a 12 mm
  flat object in 4 %.
- State: on a branch, waiting for the full v2 run.

## 3. Noticing that an old place is empty

v2 `dynamic2`, ground-truth masks, moving camera. The camera of this benchmark is never still.

| | without the per-frame rule | with it |
|---|---|---|
| places cleared, of 15 that could be judged | 11 | 13 |
| median time after the first empty view | 2.7 s | 0.2 s |
| wrong removals on `static` | – | 0 |

The left column was measured with the sensor-depth rules off (see v1 above), so the gain will be smaller once they are on.
State: in development; real masks open.

## 4. Is it the same object?

DINOv3 and SigLIP2 vectors come from one RADIO pass and are averaged inside each object mask. 114 stored objects of 16 real identities
from 8 simulated desk scenes, 373 same and 5284 different pairs; fits tested only on scenes they were not fitted on.

| score | AUC | same pairs found at 1 % false matches |
|---|---|---|
| DINOv3, best pair of up to 6 records | 0.944 | 57 % |
| SigLIP2, best pair | 0.944 | 53 % |
| DINOv3, one weighted mean | 0.950 | 58 % |
| SigLIP2, one weighted mean | 0.956 | 57 % |
| both, fitted together, weighted means | 0.959 | 53 % |

- Vectors alone miss more than 40 % of the same pairs, so place, emptiness and the gripper's own actions stay necessary.
- Hardest pair: a white and a blue mug (mean best similarity 0.90 DINOv3, 0.93 SigLIP2).
- Few identities; differences of one or two points mean little. Vectors stored and compared by viewing direction: open.

## 5. False events in still simulated scenes

Nothing moves; every event is wrong. Four desk scenes (clutter, ring, mix2, desk_calib), estimated depth.

| | before | after separating gripper pixels from hand pixels |
|---|---|---|
| carried | 13 | 0 |
| moved | 8 | 3 |
| gone | 3 | 5 |
| all | 24 | 8 |
| extra objects | 30 | 37 |

With exact depth both builds have none. Found objects did not change. Three of the five "gone" are pieces that match no real surface.

## 6. Real arm (SO-101, wrist D435)

| | before | now |
|---|---|---|
| set-down object fitted to where the camera sees it | 7 of 12 | 9 of 9 |
| map against measured place (tape, 3 times) | – | 1–2.5 mm |
| grips of a moved object without a new sweep | several closed on nothing | 6 of 6 |
| spread of a still tape while the arm swings (median) | 5.8 mm | 1.3 mm |
| valid depth at the viewing pose | 78 % | 95 % |

What changed: photos carry the camera driver's capture time (the joint angles were 50 ms too old), the gripper opens fully while
looking (half open it covered one eye of the depth camera), and the fit no longer counts depth holes and rarely seen edge points
against a good view. Tape and tube only; one map position was 34 mm off although the object's shape was right.

## 7. Time to measure

| all three sequences | wall time |
|---|---|
| segmenting every frame | about 45 min (estimate from two sequences in 21 min) |
| masks stored, only the map rules changed | 79 s (ground-truth masks, no GPU), 280 s before |

Of the 2838 frames segmented per full run 1419 are distinct: lap 1 is the same in all sequences and lap 2 of `static` repeats it.
