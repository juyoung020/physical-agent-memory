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

The tables of this section were scored with the scorer before Meridian `53d31d6e`. That version dropped objects paired with an
ignored one in each lap separately and so counted some objects that stayed as added or removed. Static F1 and the identity
measures are the same in both. Change F1 of the builds below with the published scorer, same maps:

| build | before | published |
|---|---|---|
| F (06964b8) | 0.418 | 0.434 |
| tracker's answer also for large objects | 0.377 | 0.388 |
| records with separate masks stay apart | 0.426 | 0.472 |
| the same, furniture joined, known after 3 frames | 0.358 | 0.353 |

| metric | static | dynamic1 | dynamic2 |
|---|---|---|---|
| static objects P / R / F1 | 0.862 / 0.823 / 0.842 (TP 116, FP 18, FN 25) | 0.833 / 0.816 / 0.825 (102, 20, 23) | 0.833 / 0.816 / 0.825 (102, 20, 23) |
| change detection P / R / F1 | n/a | 0.333 / 0.524 / 0.407 (11, 22, 10) | 0.343 / 0.571 / 0.429 (12, 23, 9) |
| moved / removed / added / swapped, found | n/a | 2/7 · 4/7 · 5/6 · 0/1 | 2/7 · 4/7 · 6/6 · 0/1 |
| moved / removed / added / swapped, false | n/a | 1 · 7 · 14 · 0 | 1 · 8 · 14 · 0 |
| false changes | 4 | n/a | n/a |
| one id per object: IDF1 | 0.649 | 0.614 | 0.615 |
| one id per object: HOTA (DetA / AssA) | 0.559 (0.396 / 0.814) | 0.530 (0.382 / 0.758) | 0.532 (0.383 / 0.762) |
| id switches | 28 | 49 | 49 |
| moving false alarms (frames) | 6 | 12 | n/a |
| class check: static F1 · change F1 (names must match too) | 0.290 · n/a | 0.236 · 0.211 | 0.243 · 0.205 |
| reaction time, median of the found changes | n/a | 20.8 s | 17.1 s |

All three sequences together: static F1 0.831, change F1 0.418 (P 0.338, R 0.548), overall (harmonic mean of the two) 0.556.

- Build 06964b8, one run, same options for all sequences: every third frame, RADIO → SAM 3 masks from the stored segmentation,
  sensor-depth rules on, `map_points.npz` submitted, no filter for background objects. Without the points: static F1 0.713, change
  F1 0.393, overall 0.507.
- With the sensor-depth rules off: static F1 0.859, change F1 0.373, moved 0/14 instead of 4/14. The rules find moves and cost
  static precision (0.904 → 0.843, mostly objects where there is none).
- Reaction time counts from the first frame in which any part of the change is visible, also far away.
- Class check uses our own names without a list of synonyms.
- IDF1, HOTA and id switches come from the submitted files alone. In every frame the map held at that moment is compared with the
  scored objects visible in it. A map object matches by its reported centre, at similarity 0.5 where the scorer stops accepting a
  pair; map objects at an object that is out of view are not judged, and a second map object on one object is an error. The numbers
  equal those of TrackEval on the same matches. All three sequences together, by what happened to the object:

  | | all | unchanged | moved | swapped | removed | added |
  |---|---|---|---|---|---|---|
  | IDF1 | 0.625 | 0.640 | 0.532 | 0.391 | 0.741 | 0.789 |
  | HOTA | 0.540 | 0.546 | 0.540 | 0.426 | 0.662 | 0.712 |
  | AssA | 0.778 | 0.806 | 0.436 | 0.357 | 0.794 | 0.849 |
  | id switches | 126 | 94 | 27 | 4 | 0 | 1 |
- The constants of the moving rule and the "known from the 3rd observation" rule were picked on release v1, which is the same office.

### What the present masks allow

Every stored mask that lies at least half on one true object is given to that object, masks on the background are dropped, and the
official scorer judges the resulting map, all three sequences together. So this is build 06964b8 with perfect assignment.

| perfect assignment of | known after | static F1 | change P / R / F1 | moved | removed | added | swapped | false on static |
|---|---|---|---|---|---|---|---|---|
| the masks the map used | 3 frames | 0.865 | 0.571 / 0.857 / 0.686 | 12/14 | 10/14 | 12/12 | 2/2 | 7 |
| the masks the map used | 1 frame | 0.880 | 0.750 / 0.857 / 0.800 | 12/14 | 10/14 | 12/12 | 2/2 | 0 |
| all masks within 4 m | 3 frames | 0.865 | 0.526 / 0.952 / 0.678 | 14/14 | 12/14 | 12/12 | 2/2 | 11 |
| all masks within 4 m | 1 frame | 0.857 | 0.702 / 0.952 / 0.808 | 14/14 | 12/14 | 12/12 | 2/2 | 0 |
| all masks, any distance | 1 frame | 0.789 | 0.452 / 0.667 / 0.538 | 9/14 | 8/14 | 9/12 | 2/2 | 0 |

- This is not a strict upper bound: an object's place is the plain centre of its points, and a better one could gain a little.
- Masks within 4 m allow 40 of the 42 changes. The other two are one removed box, in both sequences.
- Waiting for three frames before an object counts as known costs 0.11 of change F1 with the used masks. Counting it from the first
  frame is free here only because background masks were dropped with the ground truth.
- The table was scored with the scorer before `53d31d6e`, which counted false changes even on this map with its true ids. The published
  scorer gives 0.952 for all masks within 4 m known from the first frame (2 false changes), and 0.769 when known after three frames
  (22 false changes).

### One change at a time

All three sequences together, official scorer, points submitted. A number in brackets counts the false claims of that type. The last
columns give `static` · `dynamic1` · `dynamic2`, or the two dynamic sequences.

| build | static P / R / F1 | change P / R / F1 | moved | removed | added | swapped | false on static | IDF1 | HOTA (DetA / AssA) | id switches | moved keeping their id | records with two objects | typed limits left |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F: 06964b8, the reference | 0.843 / 0.818 / 0.831 | 0.338 / 0.548 / 0.418 | 4/14 (2) | 8/14 (15) | 11/12 (28) | 0/2 (0) | 4 | 0.625 | 0.540 (0.386 / 0.778) | 126 | 1/7 · 2/7 | 9 · 10 · 10 | 50 |

Tried, not kept:

| change to F | static P / R / F1 | change P / R / F1 | moved | removed | added | swapped | false on static | IDF1 | HOTA (DetA / AssA) | id switches | moved keeping their id | records with two objects | typed limits left |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 tracker's answer also taken for large objects (0.40 × 0.30 × 0.30 m limit removed there) | 0.837 / 0.816 / 0.826 | 0.312 / 0.476 / 0.377 | 3/14 (3) | 6/14 (12) | 11/12 (29) | 0/2 (0) | 6 | 0.627 | 0.540 (0.388 / 0.776) | 120 | 1/7 · 1/7 | 11 · 13 · 13 | 50 |
| 2 records with separate masks in half of their shared frames stay apart | 0.844 / 0.821 / 0.832 | 0.348 / 0.548 / 0.426 | 4/14 (2) | 8/14 (15) | 11/12 (26) | 0/2 (0) | 4 | 0.626 | 0.541 (0.388 / 0.777) | 127 | 1/7 · 2/7 | 9 · 10 · 10 | 51 |
| 3 number 2, pieces of furniture joined under one mask, and known after 3 frames instead of 3 masks | 0.887 / 0.795 / 0.839 | 0.297 / 0.452 / 0.358 | 3/14 (2) | 7/14 (19) | 9/12 (24) | 0/2 (0) | 10 | 0.665 | 0.567 (0.432 / 0.767) | 128 | 1/7 · 1/7 | 10 · 13 · 13 | 54 |

- 1: a sliver between two computers joined them by touching surface, so the removed one stayed in the map as its neighbour; a moved
  trash can stayed on its new record and was never linked to the old one.
- 2 scores slightly higher, but it is one more typed limit, and 3 adds more of them. 3 is three changes at once. It has the best
  IDF1 and the worst change F1: whole pieces of furniture keep one id, while more changes are claimed wrongly.
- The removals of computer 1207 and box 1231 are not credited in any row.
- "Typed limits left" counts the named constants that decide which object a mask belongs to, which records are joined or linked, and
  when an object counts as known. It is a count by hand; numbers written directly into the code are not in it.
- None of the rows has been run on the desk scenes yet.

### The map as a partition of tracklets: tried, not kept

Baselines: change F1 per seed 0-3 with the repaired scorer, at the state each idea was built on. "Own record" = objects of `static` with
three or more detections that no record holds as its main object (229 objects; fitted values are judged on the half of the objects they
were not fitted on). A line is a gate fixed before the run; an idea that missed one was not run further.

| idea | result | verdict |
|---|---|---|
| links weighted by when the old thing can have left and the new one come | change F1 0.547 0.529 0.491 0.563, before 0.627 0.620 0.528 0.634 | worse in every seed |
| distinct views instead of the number of tracklets in the join | objects without an own record 20-21, before 10-15 (96 / 256 points) | swallows twice as many |
| join weights fitted on the solver's own decisions | 29-33 of about 115 held-out objects without an own record, before 11-12 | well calibrated, still swallows |
| a mask that covers the other part speaks for joining | 16 and 18, before 16 and 17 (seeds 0, 1; line: none more) | no gain on `static`, closed |
| the original fit repeated with 1024 points per detection | mean 17.50 over four seeds, before 16.25 (line 17.2) | the old weights are as good (loss 0.2345 against 0.2335) |
| pairs drawn with equal sizes, the prior counted openly | own record 15.75 (passed), clutter 25.25 extras (same), change F1 0.689 0.667 0.644 0.652, before 0.705 0.697 0.667 0.689; IDF1 0.581, before 0.609 | fewer mixed records, but worse ids |
| place evidence and shown place only from views at rest | change F1 0.604 0.604 0.604 0.598, before 0.653 0.653 0.625 0.646 | uncovers a mixed record that another error had hidden |
| "visible earlier, never detected" as evidence for joining | 79 of 346 single objects would join a wrong neighbour (counted, not run) | says that a piece belongs to something, not to what |
| the rate of new objects counted from the solver's own output | end depends on the start on clutter and mix1 (0.023 and 0.047, line 0.02) (counted) | its own extra records raise the rate |
| the rate of new objects read from newly revealed surface | fully known views: 6 % of new tracklets start a new object in `static`, 0 of 402 on clutter and mix1 (counted) | no common value for office and desk |
| holes in a mask as a sign of a separate object | 3 % of the office masks have any (counted) | masks have no holes |
| cutting tracklets that pass to another object | see below | small limit, poorly separable |

**Tracklets that pass from one object to another** (1024 points, seed 0, read from stored masks, vectors and labels; "limit" = detection
IDF1 if every wrong part and everything mixed through it were put right, own count, not the scorer's).

| recording | tracklets with 2+ labelled views | lasting switch | mixed records, through such a tracklet | IDF1 now | limit |
|---|---|---|---|---|---|
| `static` | 1,226 | 36 | 32, 12 | 0.848 | 0.868 |
| `dynamic1` | 1,194 | 32 | 39, 13 | 0.837 | 0.858 |
| `dynamic2` | 1,236 | 36 | 42, 19 | 0.828 | 0.853 |
| clutter | 379 | 0 | 2, 2 | 0.630 | 0.645 |
| mix1 | 165 | 0 | 0, 0 | 0.712 | 0.712 |

At the step itself (71 switches, 2,970 correct steps in the office) the jump of the body in 3D separates best (median 0.30 m against
0.03 m, AUC 0.85), mask size 0.80, DINOv3 cosine 0.79, mask overlap 0.59; all together 0.85 on held-out objects. Cutting 5 % of the correct
steps catches 45 % of the switches. In 38 of the 71 the old object has no mask in the next view, so there is no right partner to choose.
Verdict: closed. The cut would cost about 200 good continuations per recording for some 15 switches.

### Where the changes are lost (v2)

One stage repaired alone, the others as they are, of 21 changes each:

| | dynamic1 | dynamic2 |
|---|---|---|
| found now | 11 | 12 |
| 1 every object on its own in the map | 12 | 13 |
| 2 old place judged empty | 12 | 13 |
| 3 old record kept until the link | 12 | 13 |
| 4 old and new linked, to the right object | 18 | 18 |
| all | 21 | 21 |

These are upper limits: they assume that a repaired stage works for every object. The stage check counts one change per sequence as
passed that the scorer does not accept, so a stage that repairs nothing shows 12 and 13.

False changes (22 in `dynamic1`, 23 in `dynamic2`, 4 in `static`), by the true object under them:

| | dynamic1 | dynamic2 | static |
|---|---|---|---|
| one half of a real move or swap that was not linked | 9 | 9 | 0 |
| fragment of a moved object, or a wrong link | 2 | 3 | 0 |
| unchanged object in several pieces, or under a new id | 8 | 8 | 3 |
| no true object there | 3 | 3 | 1 |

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

Three conditions held these scores down and are part of every v1 number:

- The benchmark's exact depth entered as model depth, so the rules for sensor depth were off: a removed object needed 6 empty views
  instead of 3, and the fast relink of a moved object never ran.
- About 10 s after the start the whole map was replaced by an empty one, so objects seen only at the beginning were missing in lap 1.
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

| | P | R | false alarms on `static` |
|---|---|---|---|
| chaining detections by place (v1) | 0.058 | 0.046 | 165 |
| surface in space seen empty (v1) | 0.907 | 0.670 | 0 |
| the same rule and constants on v2 | 0.803 | 0.720 | 6 |
| the same with masks: movers named by map object | 0.792 | 0.720 | 6 |

- Real desk, recordings with the D435 on the moving arm: 1.0 % of 6430 frames carry a false mark, most of them depth errors below
  the desk. A tube carried by the gripper is not marked, because depth is missing between the jaws; the gripper state covers that case.
- Moving boxes drawn into real depth: a 25 mm high tube is marked in 59 % of the frames that show it, a 30 mm cube in 78 %, a 12 mm
  flat object in 4 %.
- The 43 false marks of the rule alone on v2: 18 within 0.8 s after the object stopped, 12 from one view of a background surface
  5.2 m away (also the source of all false alarms on still scenes), the rest second marks on one large mover and at image edges.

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

### Surface overlap: all points or only what the other piece could see

An offline study of grouping mask tracks into objects (not the live map). A piece is one mask track. The overlap of two pieces is the
share of one's points on the other's surface, both ways, and the smaller share is used. "Visible part" leaves out points that the
other piece's frames could not see, outside the picture or hidden. 3000 same-object and 3000 different-object pairs per recording,
exact depth; `static` is the first lap of the Meridian office, `mix1` and `clutter` are simulated desk scans. Pairs with nothing
visible in either direction are left out (44, 669 and 682).

| recording | AUC, all points | AUC, visible part | same-object pairs with overlap below 0.5: share that reaches 0.8 on the visible part |
|---|---|---|---|
| `static` | 0.904 | 0.903 | 7 % |
| `mix1` | 0.818 | 0.807 | 9 % |
| `clutter` | 0.816 | 0.804 | 11 % |

- Between two pieces the visible part separates objects no better: they mostly show different sides of the object.
- A piece against a whole object record is a different case and is not measured here.

### Why the look alone is weak after a move

Log ratio (natural log) that a cluster that left and a cluster that arrived are the same object, main cluster of every moved or swapped object, `dynamic1` / `dynamic2`. "Now" takes for each view the best-matching view of the other cluster and averages both ways. "Alike poses" compares only views within 12° relative to the object, using the true turn from the ground truth, so it is an upper bound. A link needs ln N = 2.83 / 3.40, N = clusters that arrived.

| object | turned by | now | alike poses only | independent alike views |
|---|---|---|---|---|
| monitor 1145 | 15° | 4.7 / 4.7 | 4.2 / 4.2 | 5.1 / 5.1 |
| monitor 1144, piece 1 | 0° | 3.2 / 3.2 | 0.3 / 0.6 | 0.4 / 0.4 |
| monitor 1144, piece 2 | 0° | 4.0 / 4.0 | 5.1 / none | 0.4 / 0 |
| lamp 1064 | 0° | 4.3 / 4.2 | none | 0 |
| sofa 1602 | 9° | 3.4 / 3.5 | -1.1 / -1.1 | 0.6 / 0.6 |
| trash can 1767 | 85° | 4.2 / 4.6 | none | 0 |
| trash can 1757 | 74° | 3.7 / 2.5 | 0.1 / 0.1 | 0.9 / 0.9 |
| trash can 1763 | 87° | 2.6 / 2.5 | 0.0 / 0.0 | 2.4 / 2.4 |
| trash can 1764 | 51° | 3.8 / 4.1 | none | 0 |
| chair 859 | 85° | -0.9 / -0.9 | none | 0 |

- **Few alike poses.** After the move the camera mostly sees the object from other sides; only monitor 1145 has several independent alike views. In lap 1, where alike poses exist, they separate better: the median same-object pair gets 5.1 instead of 4.1.
- **Few independent views.** Errors of the look are correlated over about 12°, so clusters of 30–100 detections hold 0–8 independent views; in 137 of 154 lap 1 pairs fewer than 4.
- **Spread between objects.** The score of the same object varies by 1.71 between objects and by 0.73 with the views that were taken.
- **Few pairs to fit on.** The curves use 154 same-object and 23,562 different-object pairs of lap 1 and top out at 4.7–5.3.

Trash cans 1757, 1763 and 1764 are the same product. An arm that can look at the object again from the sides it saw before the move adds exactly the views that are missing here.

Setting: offline partition of tracklets (not the live map), stored masks, curves fitted on lap 1 only.

### How often a visible object has a mask, and what the false "added" are

Share of map frames in which a visible scored object has a mask of its own (at least half of the mask on it) in what the front end hands to the map. `static`, first lap. The map takes masks up to 4 m.

| visible pixels | 400–800 | –1,600 | –3,200 | –6,400 | –12,800 | –25,600 | more | all |
|---|---|---|---|---|---|---|---|---|
| within 4 m | 0.40 (187) | 0.69 (276) | 0.77 (471) | 0.75 (598) | 0.83 (434) | 0.87 (187) | 0.76 (102) | 0.74 |
| any distance | 0.07 (1078) | 0.19 (1008) | 0.41 (911) | 0.62 (725) | 0.72 (508) | 0.76 (213) | 0.70 (111) | 0.37 |

In brackets: visible object-frames. Within 4 m only objects under 800 pixels are found clearly less often. The low rates over all distances come mostly from the range limit.

**Does the front end drop the better mask?** Counted on the same frames, 4,554 visible object-frames:

| | object-frames |
|---|---|
| kept mask on the object, no clearly better one dropped | 1,673 |
| kept mask on the object, a dropped one better by more than 0.1 IoU | 22 |
| only dropped masks on it, at least one with IoU 0.5 or more | 1,365 |
| only dropped masks on it, all below IoU 0.5 | 300 |
| no mask mostly on it | 1,194 |

Within 4 m the front end drops the only good mask in 1–2 % of the object-frames; beyond 4 m in 57–59 %. Of 609 kept masks that lie on no single object, 1 contained a good dropped mask of a scored object. Masks over several things come from the segmentation.

**False "added" without a scored object** (offline partition of tracklets, run c9, 4 cases, each in both dynamic sequences), judged by photo:

| first map frame | photo | ground truth under the mask |
|---|---|---|
| 879 | papers and a binder on a filing cabinet, loose mask with floor behind | background 48 %, appliance 24 %, binder 15 %, box 11 % |
| 643 | one or two books in a dark shelf | shelf 20 %, books 17, 15, 14, 12 % |
| 597 | sunlit patch of floor under a table | background 81 %, table 19 % |
| 130 | group of books on a shelf | one book 43 %, shelf and other books |

Three of the four are real things that no single scored object matches; the floor patch is an error. In the frames looked at, no other mask lay inside these masks.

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

**Fitting every view to the ones before it** (calibration of 2026-12-22, prior 2 mm): the tape ring over a scan (`chain3`) measured 92.0 mm across with a 7.8 mm wall without the fit and 92.1 / 7.9 with it. In simulated `clutter` and `mix1` the fit alone adds 0.56 and 0.58 mm (rms) to exact poses, and poses disturbed by 2 mm per axis stay as wrong (1.08-1.78 mm before, 1.16-1.76 after, three seeds each). With a wider prior (5 mm) it lost objects in `clutter`: 16 of 18 found.
Two limits of that test: the sweeps never stop, so moving frames were taken as exact in time; and it measures each view against the whole scene, not how well views of one spot agree. Views therefore go in at the arm's own poses.

Tried on master 5877628, not kept (sensor depth, stored masks; two real recordings of 2026-12-22, made before the hand tilt entered the calibration, and simulated `mix1` and `clutter`):
- **Clearing an object's low cells after one depth error instead of two:** a real tube shrank from 201 to 182 mm and its place moved 15.6 mm (one picture per 2 s); no object was lost or added in any replay.
- **A desk surface from one picture instead of two:** the seen desk filled from 85-89 to 96-97 % on the real recordings and no object changed, but points more than 6 mm below the desk rose from 290 to 6,201 per m² (one picture per 2 s), stray points above it 1.5 to 1.7 times, and the saved map grew by 10-32 %.

## 7. Time to measure

| all three sequences | wall time |
|---|---|
| segmenting every frame | about 45 min (estimate from two sequences in 21 min) |
| masks stored, only the map rules changed | 79 s (ground-truth masks, no GPU), 280 s before |

Of the 2838 frames segmented per full run 1419 are distinct: lap 1 is the same in all sequences and lap 2 of `static` repeats it.
