# Map and object-memory audit (2026-12-16, master c1c50c9)

Measured on the simulated desk with exact depth (`--depth gt`) and with model depth (MoGe-2 ViT-B `#affine+mvs`), using the
master binaries. The question was whether every frame's depth gets into the point map, correctly placed, how overlapping
observations merge, and how deletion works. Short answer:

- **The point map takes in the data correctly.** Every frame is integrated, the map sits within 2 mm of the true surface with exact depth,
  and the viewer draws exactly the points that are in the files. Its faults are redundant copies between chunks, offset layers with
  model depth, and the lack of deletion at desk distances.
- **The object layer is broken.** It throws away 84 % of the object pixels before they reach the memory, because of a hard-coded
  0.2 m depth floor. What is left is a 4.5 cm slab at the bottom of each object, every height is clamped to 5 cm, small objects are rejected
  as "tiny", and neighbouring objects run together. Objects are never deleted at desk scale.

## Current state in numbers

### Regression gate baseline (`arm/gate.sh`, six scenes, both depths)

Measured on master `567e760` (FastSAM-x segmentation) with the sweep fix for `mix1`, 2026-12-21, GPU shared with another `ondevice`.

Yardstick: map completeness and F against the true surface the sweep saw within 0.1–1.2 m, keeping only surfaces that pass the point map's facing rule (`slam::stream::facing`).
The scan photos look like the C270 and the joint values carry up to ± 15 ms of timing error (docs/sim.md, One-command scan); `still` holds the camera still and `desk_calib` is an arm whose joint zeros and camera mount differ from the MJCF, calibrated from its own sweep (docs/calibration.md).
On `desk`, without the C270 look and the timing error the rows are the earlier ones (gt 9/10 · 12 mm · F 0.998, model 10/10 · 12 mm · F 0.980); the timing error alone takes gt completeness to 0.95, the C270 look alone takes model F to 0.94 and points off the desk area from 1 % to 5 %.

| scene | depth | found | extra | xy err mm | height err mm | names ok | map acc. median mm | map completeness 2 cm | map F 2 cm | map points |
|---|---|---|---|---|---|---|---|---|---|---|
| desk | gt | 10/10 | 0 | 10 | 8 | 9/10 | 2.0 | 0.996 | 0.998 | 485,745 |
| desk | model | 10/10 | 0 | 15 | 16 | 6/10 | 2.3 | 0.980 | 0.971 | 510,106 |
| ring | gt | 9/10 | 7 | 33 | 16 | 4/9 | 2.1 | 0.966 | 0.983 | 582,204 |
| ring | model | 8/10 | 6 | 40 | 15 | 3/8 | 2.5 | 0.768 | 0.816 | 567,505 |
| mix1 | gt | 7/8 | 1 | 8 | 5 | 5/7 | 2.0 | 0.999 | 1.000 | 485,387 |
| mix1 | model | 7/8 | 3 | 9 | 11 | 5/7 | 2.3 | 0.977 | 0.958 | 496,856 |
| mix2 | gt | 6/7 | 2 | 22 | 7 | 2/6 | 2.0 | 0.996 | 0.998 | 585,573 |
| mix2 | model | 7/7 | 4 | 21 | 15 | 4/7 | 2.5 | 0.983 | 0.958 | 663,553 |
| still | gt | 3/4 | 0 | 11 | 8 | 3/3 | 1.9 | 0.998 | 0.999 | 203,868 |
| still | model | 2/4 | 0 | 22 | 27 | 2/2 | 2.1 | 0.922 | 0.931 | 176,390 |
| desk_calib | gt | 9/10 | 6 | 12 | 10 | 8/9 | 6.1 | 0.941 | 0.969 | 506,712 |
| desk_calib | model | 10/10 | 4 | 13 | 13 | 5/10 | 2.3 | 0.956 | 0.957 | 550,838 |
| clutter | gt | 14/18 | 0 | 19 | 11 | 9/14 | 2.1 | 0.909 | 0.952 | 644,692 |
| clutter | model | 10/18 | 3 | 30 | 23 | 6/10 | 2.3 | 0.861 | 0.890 | 699,727 |
| gaps | gt | 10/15 | 1 | 13 | 9 | 7/10 | 2.0 | 0.902 | 0.949 | 667,737 |
| gaps | model | 11/15 | 0 | 24 | 20 | 6/11 | 2.1 | 0.873 | 0.923 | 707,061 |

Missed objects: ring gt: toaster, backpack, bowl (out of reach); ring model: the same plus the pan. mix1 model: the pan. still model: the tape. desk_calib model: the crayons.

"names ok" counts the found objects whose name fits the truth (`accept()` in `arm/gate.sh`, which also takes the nearest words in `vocab/indoor.txt`).
The names vary from run to run. Two desk-gt runs gave the mouse as "mouse" and as "charger", and the crayons as "envelope" and as "paper towel".
Allow ±1 on names.

Six rows carry the cost of keeping objects seen as separate masks apart (`pipeline/src/maps.rs`, `same_thing`): desk model extra 0 → 1, mix1 model extra 2 → 4, mix2 gt xy 21 → 26 mm, mix2 model extra 1 → 2, desk_calib gt extra 4 → 6, desk_calib model extra 3 → 4 (desk_calib model also found 9/10 → 10/10, xy 22 → 18 mm). The extras are halves of one object that the segmenter splits into two masks in most frames (toy car, shoe). Merging pairs that one mask once covered whole put two touching blue mugs back into one object (clutter gt found 13/18 → 11/18), so only the small-fragment rules join a pair seen apart.

### Point map ingestion (desk, 160 frames, exact depth, replaying the `pts_grid` and `PtsWorker` filters)

| | value |
|---|---|
| frames integrated into the chunk TSDF (`녹인 장면`) | 160 / 160 (ring 144 / 144). The log line `빈 곳으로 보여 지운 점 0` means nothing was carved. |
| frames entered at ¼ density (pose within 4 cm and 4° of the last full frame) | 91 / 160 (57 %) |
| grid samples kept, out of valid grid samples | 87.9 % |
| dropped at ≤ `--min-depth` 0.1 m | 4.6 % (object tops and gripper) |
| dropped at depth edges / oblique surfaces | 3.3 % / 4.3 % |
| dropped at ≥ `--max-depth` 1.2 m | 0 % |
| kept samples, against a full 4 px grid every frame | 52.8 % |
| frames with no kept points | 0 (fewest kept 3,810) |
| queue drops (`PTS_QUEUE`) | none seen in the `--no-drop` replays |

No frame or region is silently lost from the point map. The ¼-density frames lower the sample count but not the coverage.

### Point map geometry

| | desk gt | desk model | ring gt | ring model | mix1 gt | mix1 model |
|---|---|---|---|---|---|---|
| map → true surface, median (quality) | 2.0 mm | 2.4 mm | 2.0 mm | 2.7 mm | 2.0 mm | 2.4 mm |
| desk-plane points: z std | 0.29 mm | 3.57 mm | — | 4.62 mm | 0.32 mm | 3.00 mm |
| desk-plane points > 5 mm off | 0 % | 8.0 % | — | 6.8 % | 0 % | 2.7 % |
| height gap between chunks in shared 1 cm cells, p50 / p90 | 0.09 / 0.29 mm | 0.44 / 7.7 mm | 0.12 / 0.55 mm | 0.39 / 11.5 mm | 0.09 / 0.26 mm | 0.21 / 2.0 mm |
| points with another chunk's point within half a voxel | 51.9 % | 25.2 % | 57.0 % | 27.8 % | 64.1 % | — |
| points left after merging those copies | 116,486 of 165,989 | 172,272 of 200,023 | 184,101 of 278,047 | 266,328 of 317,549 | 193,430 of 313,488 | — |
| object top in the map (p99) vs true height | mug 101 / 95 mm, bowl 76 / 71, mouse 38 / 38, car 72 / 73 | | | | tape 27 / 27, pan 145 / 146, teapot 145 / 136 | |

Notes on the table:

- With exact depth the conventions are right. The sim pixel centre is `x + 0.5` with `cx = W/2` (`gpu/cuda/raster.cu:63`), and the stream sends `cx − 0.5` (`arm/src/main.rs:280`, `arm/src/scan.rs:77`).
  The pipeline projects with OpenCV integer pixel centres. Depth is optical-axis mm with `depth_per_m` 1000. The desk is at z −0.015.
  With exact depth the desk comes out 0.05 mm off on average, with a 0.3 mm spread, and chunks agree to 0.1 mm. The poses do not drift.
- With model depth the per-pixel error is large (desk p90 37 mm, objects median 6 mm and p90 55 mm, `depth_eval.json`). The TSDF averages this down to a 2.4 mm median.
  What fusion adds is the layering between chunks: each chunk fuses its own TSDF, so the same desk comes out as two surfaces up to 7.7 mm (p90) apart.
- `quality` builds its true surface from the same 0.1–1.2 m depth window and the same facing rule as the point map (`arm/src/quality.rs` `truth`), so it cannot see what the window or the rule cuts.
  It also scores the chunk points and the object points together (`quality.rs:116`).

### Object layer (desk, exact depth)

| | value |
|---|---|
| object pixels (within 12 cm of an object, > 5 mm above the desk) with depth ≤ 0.2 m | 84 % (19.3 M of 23.0 M) |
| of which ≤ 0.1 m (the `--min-depth`) | 9.6 % |
| per object, pixels ≤ 0.2 m | triceratops 100 %, tape 98.9 %, pencil case 96.5 %, car 89.6 %, blue mug 86.2 %, crayons 83.9 %, white mug 71.2 %, bowl 70.0 %, mouse 70.8 %, cereal box 16.8 % |
| highest point kept per object (p99 of pixels > 0.2 m) | 27–68 mm. True heights are 38–116 mm. |
| object point files `O*_points.ply`, max z | 38–45 mm (the "bag" reaches 68 mm) |
| object extent z in `view.json` | 50 mm for every object (the clamp) |
| detections rejected as `tiny` (`ONDEVICE_NAME_DEBUG`) | 145 in 160 frames |
| object points lying on the desk plane | bag and bowl median z = 0 mm, so the masks spill onto the desk |
| two objects in one | memory "bag" (#6, 267 × 162 mm) holds the pencil case and 260 points of the cereal box 14 cm away, with a gap at x 0.40–0.45 m (6 points) between the two |
| frames segmented (`분할 N 번`) | 160 / 160 in the gate runs. 130 / 160 while the GPU was shared, and 186 / 320 and 176 / 320 in the back-to-back runs (lag skip). |

### Deletion (two sweeps into one memory: `desk.txt`, then the variant)

| | blue mug removed (`audit_desk_remove.txt`) | white mug moved 0.44, 0.20 → 0.52, −0.08 (`audit_desk_move.txt`) |
|---|---|---|
| map points carved (`빈 곳으로 보여 지운 점`) | 0 | 0 |
| above-desk map points left at the old place (first-sweep chunks) | 10,445 | 5,666 |
| above-desk map points added at the old place by the second sweep | 55 | 0 |
| above-desk map points at the new place | — | 882 (second sweep) |
| memory object at the old place | #0 kept as `seen`, n_obs 14, never re-observed. `check` lists it as left over. | gone from the memory (pruned while young) |
| memory object at the new place | — | none (`check`: white mug not found) |

The concatenated stream restarts `t` and `seq` at the second sweep, so `last_seen` cannot tell the sweeps apart. The map and object counts above do not depend on it.

### Viewer against the memory files

A headless Edge on `ondevice --serve` (desk gt, `?desk&view=3d`) draws 13 chunks and 166,055 points. That equals `scene_points.submap.n`
and the `점 지도` log line. It shows 7 objects, the same as `view.json`.
Nothing is lost between memory and viewer. Merged objects leave their files behind on disk (`objects/O1_*` stays after a merge), but nothing reads them.

## Problems, ranked

### 1. The object layer drops every depth pixel under 0.2 m and ignores `--min-depth`

- **Evidence:** 84 % of object pixels are ≤ 0.2 m from the wrist camera, which flies 0.18–0.23 m above the desk.
  Object points top out at 38–45 mm, against true heights of 38–116 mm.
  Changing `--min-depth` leaves `check` unchanged, byte for byte (coordinator run).
  The triceratops has 100 % of its pixels under 0.2 m, so it never reaches 80 valid pixels and is never observed.
- **Cause:**
  - `pipeline/src/main.rs:2620-2621` (`depth.raw_above(0.2)`) and `:2645` (`> 0.2`) select the mask pixels.
  - `:2582` (`back`, used for the occupancy grid) uses the same 0.2.
  - `:2653` requires `cnt < 80` valid pixels.
  - The same floor sits in `up_normal` (`:335`) and in the floor-height probe (`:1551`), which are less important with `--floor-z`.
  - The comment at `main.rs:60` notes that wrist-camera object tops sit about 0.1 m away, but only `pts_grid` (`:2231`) reads `a.min_depth`.
- **Fix:** pass `a.min_depth` (one constant) to `map_frame` and use it in all four places.
  Expected effect: 90.4 % of object pixels kept instead of 16.3 % (×5.5), full heights, and the triceratops and tape become observable.

### 2. Height and size are clamped to at least 5 cm, and objects under 6 cm are rejected

- **Evidence:** extent z is exactly 0.050 for every object. Memory sizes such as 50 × 51 × 50 mm for the crayons, whose true size is 76 × 59 × 116 mm.
  145 `tiny` rejections in one desk sweep.
- **Cause:**
  - `pipeline/src/maps.rs:999` (`refresh`: `(p95 − p5).max(0.05)`) and `maps.rs:1066` (`summarize`: `(p90 − p10).max(0.05)`).
  - `pipeline/src/main.rs:251` (`fragment`: `span[2] < 0.06` → `tiny`).
  - These are room-scale floors, set for chairs and monitors. On the desk, the objects are 3–15 cm.
- **Fix:** drop the extent floor, or make it one object voxel (6 mm). Scale `tiny` to the desk, for example 2 cm, or make it relative to the camera distance.
  After fix 1, the slivers that remain are real small objects.

### 3. Masks spill onto the desk and neighbouring objects run together

- **Evidence:**
  - Object points have a median z of 0 mm for the bag and the bowl. Their centres sit at desk height (check height errors −18 to −47 mm).
  - The "bag" holds the pencil case and the cereal box, which are 14 cm apart, with a clear 5 cm gap between the two point clusters.
  - No `merge(...)` line appears in the log, so the box observation was attached in `find`, not merged later.
  - mix2 gt finds 1/7: tall objects (toaster 190 mm, cereal box 282 mm, flower pot, basket) are reduced to desk-level fragments, and one "bucket" spans 113 × 350 mm.
- **Cause:**
  - The 3 px mask erosion (`main.rs:2627`) and the depth band `max(3·1.4826·MAD, 0.05 + 0.02·med)` (`main.rs:2675`) keep desk pixels within ±5 cm of the median depth.
    With the tops cut away (problem 1), the median is near the desk.
  - Association works on 4 cm support cells: `Memory::new(OBJ_VOX, 0.04)` at `main.rs:1205`, with overlap ≥ 0.25 at `maps.rs:568`.
    The along-ray tolerance is 25 % of the range (`maps.rs:559-567`).
  - The merge rules use `near_enough` + 0.5 m (`maps.rs:1085`), `INSIDE_PAD` 0.1 m and `SLIDE_GAP` 0.25 m.
  - All of this is room-scale tuning. On a desk where objects stand 10–15 cm apart, two flat slabs share 4 cm cells.
- **Fix:** see the object pipeline redesign below. As a minimum, drop points within 5 mm of the FK desk plane before `summarize` and `update`, and use 1 cm support cells.

### 4. Deletion does not happen at desk distances (map or objects)

- **Evidence:** 0 map points carved in both deletion runs. 10,445 points of the removed mug stay. The removed mug stays a `seen` object.
- **Cause, map** (`pipeline/src/chunks.rs:24-30`, used at `:443` and `:452`):
  - A point is checked only when it lies 0.2–3.5 m from the camera (`CARVE_NEAR`).
  - It counts as free space only when it lies more than 5 cm + 3 % of the depth in front of the measured surface (`CARVE_M`, `CARVE_Z`). That takes three times (`CARVE_N`), on every third frame (`CARVE_EVERY`).
  - The wrist camera sees the old mug top at < 0.2 m, so it is never checked. A hidden point within 5.6 cm of the desk is never "in front".
  - Only closed chunks are carved (`:427`).
- **Cause, objects** (`pipeline/src/maps.rs:1012-1049`, `check_missing`):
  - The object must be ≥ 0.3 m from the camera (`:1026`). The desk objects are 0.15–0.35 m away.
  - The object is skipped when any other seen object lies within max(½ extent, 0.3 m) (`:1020-1023`). On a desk, one always does.
  - So `gone` is never reached.
- **Fix:** owned by the `forget` branch. Desk-scale thresholds:
  - free-space margin of about 1 cm + 2 %·d,
  - near limit = `--min-depth`,
  - neighbour exclusion by mask overlap instead of 0.3 m,
  - removing an object should also remove its map points.

### 5. Chunks keep up to three copies of the same surface, and with model depth those copies are offset layers

- **Evidence:**
  - With exact depth, 52–64 % of points have a point from another chunk within half a voxel. Merging them would leave 116 k of 166 k (desk) and 193 k of 313 k (mix1).
  - Desk density is p90 1.9–3.4 × the one-point-per-voxel nominal.
  - With model depth the copies separate: the height gap between chunks has p90 7.7 mm (desk) and 11.5 mm (ring), with a maximum of 27–30 mm. The desk spread grows from 0.3 to 3.6 mm.
  - The dedupe removed only 3,084 points (desk gt) and 19,831 (mix1 gt).
- **Cause:** `DUP_RATIO` 1.5 and `DUP_MIN` 6 (`chunks.rs:19-20`, used in `filter` at `:502-516`).
  - A 3 mm world cell (2 mm voxel) needs six earlier-chunk points before a new point is dropped. A surface holds about 2 points per cell per chunk, so the third layer still gets in.
  - Copies more than one cell apart (model depth) never block each other.
  - Each chunk has its own TSDF (`CHUNK_KF` 30, `CHUNK_M` 0.6 m, `CHUNK_DEG` 25° at `chunks.rs:13-15`). A 160-frame desk sweep gives 13 chunks of about 12 frames, so revisits always land in new chunks.
- **Fix options:**
  - Desk scale: a single TSDF for the session, with chunks only for re-posing (a loop closure is not needed with FK).
  - Otherwise, integrate a revisit into the existing chunk whose volume it overlaps.
  - Otherwise, dedupe by nearest point (radius ½ voxel, one point) instead of a cell count.
  - Expected effect: about −30 % points with exact depth, and a desk 3.6 mm thick → close to the single-TSDF noise with model depth.

### 6. Segmentation is skipped when the stream lags, even on `--no-drop` replays

- **Evidence:** 160 / 160 frames segmented with the GPU free. 130 / 160 when another job shared the GPU (inference 54 ms instead of 34 ms). 186 / 320 and 176 / 320 in the back-to-back runs.
  Fewer observations change which objects survive: the moved mug was pruned while young.
- **Cause:** `SEG_SKIP_*` (`pipeline/src/main.rs:1041-1049`, constants `:2145-2148`). With lag > 0.1 s and the pose within 10 cm and 10° of the last segmented frame, up to 3 of 4 frames are skipped. The `--stream-rate 1` replay is treated as live.
- **Fix:** never skip under `--no-drop`. For live use keep the skip, but log the count in the `스트림 끝` line, as it already does.

### 7. Names are wrong about half the time and change between runs

- **Evidence:** names ok 4/7 (desk gt), 2/7 (ring gt), 0/1 (mix2 gt). The mouse came out as "charger" or "mouse" and the crayons as "envelope" or "paper towel" in two identical runs.
  `vocab/indoor.txt` has no mug, toaster, pan, teapot, pencil case, crayons or dinosaur.
- **Cause:** one SigLIP2 vector from the largest crop (`maps.rs:650`, `embed.rs`). The crop is the box with the desk background, compared zero-shot with 2,157 names. With problem 1 the crops are often the bottoms of objects.
- **Fix:** average the image vectors of the best few views, mask out the background before encoding, and add desk-object names to the vocabulary. Keep the name probability and show it.

### 8. Two-thirds of frames enter the point map at ¼ density (minor)

- **Evidence:** 57 % of frames are "near" (`PTS_GAP_M` 4 cm, `PTS_GAP_DEG` 4°, `PTS_SUB` 2, `main.rs:2157-2161`, `:2460-2467`). 52.8 % of the full-grid samples are entered.
  Coverage is still 98–99 % with exact depth.
- **Fix:** none needed for coverage. With model depth, more samples per voxel would lower the noise; worth an A/B with the gate.

### 9. Small items

- After a merge, the absorbed object's `objects/O<id>_*` files stay on disk (`O1_*` in `live_gt`). The viewer reads only `view.json`, so this is clutter only.
- `carve` deletes points by coordinate (`chunks.rs:460-466`). `all` and `all_col` are filtered by different keys (coordinate and index). If two points ever round to the same mm coordinate with different miss counts, points and colours fall out of step.
- With model depth, one object ("pliers", mix2) sits 215 mm under the desk. Object points are not limited to above the desk (`map_frame`, `main.rs:2677-2683`).

## Object pipeline: what to keep, what to remove, redesign

| stage | state | verdict |
|---|---|---|
| Segmentation (ObjectSAM, every frame) | masks are good, 160/160 frames when not lagging | keep. Remove the lag skip on replays (6). |
| Mask → world points (`map_frame`) | 84 % of pixels dropped by the 0.2 m floor. Desk spill. | rewrite (1, 3) |
| `fragment` · `is_wall` | room-scale. `tiny` 6 cm rejects desk objects. | keep `is_wall` and `floor/ceiling`. Scale `tiny` and `sliver` to the desk (2). |
| `summarize` · `refresh` (centre, extent) | 5 cm floor | remove the floor. Extent = point bounds above the desk (2). |
| `find` (attach an observation) | 4 cm cells, 25 % range slack, centre gate | replace (below) |
| `merge_at_obs` · `merge_pass` · `same_thing` | ten rules tuned in rooms (chairs, monitors, 0.5 m slack) | remove for desk use. One overlap rule (below). |
| `check_missing` · `prune` | `gone` unreachable at desk scale | replace with visibility evidence (forget branch) |
| Naming (SigLIP2 on the largest crop) | about 50 % right, unstable | keep the model. Average several masked crops. Add desk vocabulary (7). |
| Point map (chunk TSDF) | accurate, complete | keep. Dedupe or a single TSDF (5). Desk-scale carving (4). |

Redesign of the broken part, to make objects segments of the fused map instead of a second point store:

1. For each frame, back-project the mask pixels with depth in `[--min-depth, --max-depth]`. Drop pixels within 5 mm of the FK desk plane or below it,
   and drop depth-edge pixels (reuse `depth_edge_in`). This replaces the 0.2 m floor, the MAD band and the 3 px erosion.
2. Label map voxels instead of keeping raw points. Each map voxel (the 2 mm TSDF cell, or a 6 mm object grid aligned with it) gets a vote for the mask instance
   that covered it in that frame. An object is the set of voxels whose winning instance it is.
   Its geometry comes from the fused map, so it gets the 2 mm accuracy and full height measured above.
3. Associate a new mask with an existing object by voxel IoU at 1 cm: the mask's voxels against the object's voxels, both in the desk frame.
   Same object if IoU ≥ 0.3, or ≥ 0.6 of the smaller one. Never merge two instances seen side by side in one frame (keep `seen_together`).
   This replaces `find`, `merge_at_obs`, `same_thing`, `touching`, `slid` and `inside`.
4. Take extent and centre from the labelled voxels above the desk, with no floor.
5. Deletion: a voxel whose projection is seen through (measured depth behind it by more than 1 cm + 2 %·d) in N frames loses its label and its map point.
   An object with no voxels left is `gone`. One mechanism serves the map and the memory, owned by the forget branch.

Expected effect, measured against the inputs above:

- Object pixels 16 % → 90 %. Heights from ≤ 45 mm to true.
- The triceratops and the tape become observable (desk 7/10 → 9–10/10 with exact depth).
- The cereal box separates from the pencil case.
- mix2 tall objects come back from desk-level fragments (1/7 → most).
- Height errors drop from 24 mm (desk) and 141 mm (mix2) to the map accuracy (a few mm).
- Removed objects disappear.

Naming improves only through problem 7.

## Regression gate

`arm/gate.sh` (bash; no Python). It runs `pam-arm scan` per scene, which renders the sweep and builds the exact-depth and model-depth memories with `ondevice`
on ports 18492/18493. Then it reads `check.json` and `quality/quality.json`, prints one table and checks it against the pass rule below.
It deletes the two streams of each scene after measuring (0.4–1 GB per scene; set `KEEP=1` to keep them).
Each run scans under its own name `gate_<scene>_<TAG>` (`TAG` defaults to the start time and process id), so runs side by side never share streams or memories. The memories stay as `data/memory/gate_<scene>_<TAG>_{gt,model}` and the table as `data/gate/<time>.tsv`; without `KEEP=1` a run deletes only the streams it wrote.

```
ONDEVICE_MODELS=C:/ondevice/models arm/gate.sh                    # desk ring mix1 mix2
ONDEVICE_MODELS=C:/ondevice/models BIN=<build>/release arm/gate.sh desk
```

All four scenes take a few minutes. Run it with the GPU otherwise idle: with the GPU shared, segmentation skips frames (problem 6) and the object numbers move.

**Pass rule** (compared with the baseline table above, per scene and depth). The baseline numbers are in `arm/gate_baseline.tsv` (`BASE=` picks another file).
`arm/gate.sh` prints one `REGRESSED` line per row that breaks a rule and one `FAIL` line per scan or depth without results, and then exits 1; with every row passing it exits 0:

| check | requirement |
|---|---|
| map acc. median mm | no more than baseline + 0.2 |
| map completeness 2 cm | at least baseline − 0.005 |
| map F 2 cm | at least baseline − 0.005 |
| found | at least baseline |
| extra | no more than baseline |
| names ok | at least baseline − 1 (names vary from run to run) |
| xy err mm | no more than baseline + 3 |
| height err mm | no more than baseline + 3 |

**Target** (the object fix): desk gt found ≥ 9/10 with height error ≤ 10 mm, mix2 gt found ≥ 5/7, and no row worse than the pass rule.

### Gate with RADIO → SAM 3 masks and the identity layer (2026-12-21)

Branch head `b2838d3` (masks: RADIO → SAM 3 point grid, stability 0.9; identity: DINOv3-7B head of the same RADIO pass, appearance galleries, the surface / appearance merge rules of docs/identity.md) against the FastSAM-x baseline above. Each cell is baseline → this run.

| scene | depth | found | extra | xy err mm | height err mm | names ok | map F 2 cm |
|---|---|---|---|---|---|---|---|
| desk | gt | 10/10 → 10/10 | 0 → 2 | 10 → 10 | 8 → 8 | 9/10 → 9/10 | 0.998 → 0.998 |
| desk | model | 10/10 → 10/10 | 0 → 9 | 15 → 11 | 16 → 15 | 6/10 → 9/10 | 0.971 → 0.970 |
| ring | gt | 9/10 → 8/10 | 7 → 8 | 33 → 29 | 16 → 10 | 4/9 → 4/8 | 0.983 → 0.983 |
| ring | model | 8/10 → 8/10 | 6 → 18 | 40 → 30 | 15 → 19 | 3/8 → 4/8 | 0.816 → 0.817 |
| mix1 | gt | 7/8 → 7/8 | 1 → 5 | 8 → 11 | 5 → 7 | 5/7 → 5/7 | 1.000 → 1.000 |
| mix1 | model | 7/8 → 8/8 | 3 → 9 | 9 → 20 | 11 → 12 | 5/7 → 5/8 | 0.958 → 0.958 |
| mix2 | gt | 6/7 → 7/7 | 2 → 4 | 22 → 25 | 7 → 13 | 2/6 → 2/7 | 0.998 → 0.998 |
| mix2 | model | 7/7 → 7/7 | 4 → 7 | 21 → 26 | 15 → 16 | 4/7 → 5/7 | 0.958 → 0.957 |
| still | gt | 3/4 → 3/4 | 0 → 0 | 11 → 11 | 8 → 9 | 3/3 → 3/3 | 0.999 → 0.999 |
| still | model | 2/4 → 2/4 | 0 → 2 | 22 → 21 | 27 → 28 | 2/2 → 2/2 | 0.931 → 0.931 |
| desk_calib | gt | 9/10 → 10/10 | 6 → 7 | 12 → 12 | 10 → 10 | 8/9 → 8/10 | 0.969 → 0.969 |
| desk_calib | model | 10/10 → 10/10 | 4 → 8 | 13 → 9 | 13 → 14 | 5/10 → 8/10 | 0.957 → 0.956 |
| clutter | gt | 14/18 → 16/18 | 0 → 1 | 19 → 16 | 11 → 9 | 9/14 → 9/16 | 0.952 → 0.952 |
| clutter | model | 10/18 → 17/18 | 3 → 7 | 30 → 22 | 23 → 18 | 6/10 → 8/17 | 0.890 → 0.894 |
| gaps | gt | 10/15 → 11/15 | 1 → 1 | 13 → 18 | 9 → 12 | 7/10 → 7/11 | 0.949 → 0.949 |
| gaps | model | 11/15 → 14/15 | 0 → 6 | 24 → 19 | 20 → 13 | 6/11 → 8/14 | 0.923 → 0.923 |

Found objects go up or stay on 15 of 16 rows (clutter model 10 → 17, gaps model 11 → 14, clutter gt 14 → 16; ring gt 9 → 8 is the one loss). Extra objects go up on 14 rows, most with model depth (ring model 6 → 18, desk model 0 → 9): the point-grid masks cut one object into parts in the same frame (the toy car in four), and parts that never merge stay as extras. Map quality is unchanged (the point map does not depend on the masks). The pass rule fails on the extras.

### Gate after the object-layer, cell-vote and deletion fixes

Both runs on the same machine with the GPU otherwise idle. The map columns use the true surface without the gripper (`quality.rs` clears the gripper pixels, see `docs/sim.md`), so the "before" map numbers differ slightly from the baseline table above.

| scene | depth | found | extra | xy err mm | height err mm | names ok | map acc. median mm | map completeness 2 cm | map F 2 cm |
|---|---|---|---|---|---|---|---|---|---|
| desk | gt | 7/10 → **9/10** | 0 → 0 | 30 → 19 | 24 → 17 | 3/7 → 7/9 | 2.0 → 2.0 | 0.998 → 0.998 | 0.996 → 0.999 |
| desk | model | 6/10 → **9/10** | 0 → 0 | 36 → 25 | 29 → 19 | 3/6 → 6/9 | 2.4 → 2.3 | 0.993 → 0.994 | 0.975 → 0.983 |
| ring | gt | 6/10 → 7/10 | 3 → 3 | 35 → 27 | 24 → 15 | 2/6 → 2/7 | 2.0 → 2.0 | 0.962 → 0.966 | 0.977 → 0.983 |
| ring | model | 5/10 → 5/10 | 6 → 9 | 36 → 19 | 23 → 25 | 1/5 → 1/5 | 2.7 → 2.5 | 0.944 → 0.946 | 0.906 → 0.931 |
| mix1 | gt | 8/8 → 8/8 | 0 → 0 | 23 → 19 | 9 → 6 | 5/8 → 4/8 | 2.0 → 2.0 | 0.998 → 0.998 | 0.998 → 0.999 |
| mix1 | model | 8/8 → 7/8 | 4 → 1 | 41 → 19 | 20 → 14 | 5/8 → 5/7 | 2.4 → 2.2 | 0.988 → 0.987 | 0.942 → 0.981 |
| mix2 | gt | 1/7 → **4/7** | 3 → 2 | 38 → 37 | 141 → 10 | 0/1 → 2/4 | 2.0 → 2.0 | 0.977 → 0.975 | 0.987 → 0.987 |
| mix2 | model | 3/7 → 5/7 | 3 → 2 | 40 → 48 | 81 → 25 | 1/3 → 2/5 | 2.6 → 2.6 | 0.904 → 0.901 | 0.901 → 0.905 |

- Map: every row passes; F 2 cm rises on all model-depth rows.
- Targets: desk gt 9/10 is met; desk gt height error is 17 mm (target ≤ 10 mm); mix2 gt is 4/7 (target 5/7).
- Rows outside the pass rule, all with model depth:
  - ring model extra +3: the frying pan breaks into three or four pieces (body, rim, handle side) that model depth places 5–15 cm apart in height, and a second piece of the flower pot; the same master build gives 3 to 6 extras from run to run.
  - mix1 model misses the pan: the object at the pan is 85 mm from the pan centre, just past the 8 cm match radius. Most of its points are light-grey surface 8–16 cm above the desk that model depth raises next to the dark pan, so its box leans toward the robot.
  - mix2 model xy error +8 mm: two more objects are found than on master (5/7 against 3/7), the fruit basket 59 mm and the shoe 46 mm off their centres, which raises the mean.
- Forget cases (`--then`, both depths): remove, move, cover, partial view, pass + re-sweep, and the ring and mix2 re-sweeps all pass with no fail rows.

### Passing object on a straight line (`--pass-line`, desk, ghost points in the passing places)

| path | master gt | master model | now gt | now model |
|---|---|---|---|---|
| `lx` 0.14,0.42 → 0.14,0.02 | 962 | 1,018 | 1,265 | 1,762 |
| `ly` 0.12,0.43 → 0.46,0.43 | 1,738 | 2,332 | 1,981 | 2,820 |
| `line` 0.12,0.22 → 0.46,0.22 | 326 | 521 | 340 | 520 |
| `line2` 0.20,0.20 → 0.42,0.20 | 1,982 | 2,558 | 1,982 | 2,803 |

The map (chunk) points in the passing places are the same on both builds; the difference is object points.
On `lx` and `ly` one shoe object stays where the shoe was first seen up close; the sweep never looks at that place again, so there is no evidence to delete it, and the master object layer does not see the shoe at all because it drops depth under 0.2 m (problem 1).
On `line` and `line2` the path runs past the mouse and the white-and-yellow mug, and their objects keep the shoe points that touched them while it slid by (the mouse grows to 16–19 cm).
A second sweep clears both (`pass` + re-sweep: 1,285 / 2,342 against master 3,600 / 5,685).

## Reproduce

Run from the repository root. `B` = folder with `pam-arm` and `ondevice`. The analysis scripts in the steps below were throwaway Python kept outside the repository.
They parse MMF1 (header 176 bytes plus the joint angles when present, RGB, u16 depth) and the chunk files (`u32 n`, `n × i16 xyz mm`, `n × rgb`, pose from `view.json scene_points.submap.list`).

1. **Baseline gate:** `ONDEVICE_MODELS=C:/ondevice/models BIN=$B arm/gate.sh`.
2. **Ingestion:** `$B/pam-arm --sim arm/scenes/desk.txt --depth gt --out - | <reader>`.
   Repeat the `pts_grid` filters (`min_depth` 0.1, `max_depth` 1.2, 5×5 edge > 8 %, facing ≥ 0.3, near-pose ¼ grid) and the object-pixel depth split per frame.
3. **Map thickness and copies:** read `data/memory/gate_<scene>_<depth>/chunks/<run>/c*.bin` into world coordinates. Then measure:
   - the desk-plane z spread away from the objects,
   - for each 1 cm cell, the chunk count and the mean-height gap between chunks,
   - the cross-chunk pairs within half a voxel (KD-tree).
4. **Object points:** `objects/O*_points.ply` (f32 xyz in map z + u8 rgb) z percentiles, and `view.json` objects. Count the fragment rejections:
   `$B/pam-arm --sim arm/scenes/desk.txt --depth gt --out - | ONDEVICE_NAME_DEBUG=1 $B/ondevice --stream - --stream-rate 1 --every 1 --scene-vox 0.002 --no-drop --max-depth 1.2 --min-depth 0.1 --floor-z -0.015 --out data/memory/audit_dbg | grep -c "fragdbg tiny"`.
5. **Deletion:**
   ```
   ( $B/pam-arm --sim arm/scenes/desk.txt --depth gt --out - ; $B/pam-arm --sim arm/scenes/audit_desk_remove.txt --depth gt --out - ) \
     | ONDEVICE_MODELS=C:/ondevice/models $B/ondevice --stream - --stream-rate 1 --every 1 --scene-vox 0.002 --no-drop --max-depth 1.2 \
       --min-depth 0.1 --floor-z -0.015 --out data/memory/audit_del_remove --serve 18494 --serve-exit
   $B/pam-arm check arm/scenes/audit_desk_remove.txt data/memory/audit_del_remove
   ```
   Do the same with `audit_desk_move.txt`. Then count the above-desk chunk points within 6–7 cm of the old and new places, split by first and second sweep (chunk ids 0–12 / 13–25).
6. **Viewer:** `ondevice --serve 18495` on the desk stream without `--serve-exit`. Open `http://localhost:18495/?desk&view=3d` in a headless Edge (Playwright, `channel="msedge"`).
   Sum `sub.map` geometry counts and `view.objects` in the page, and compare them with `scene_points.submap.n` and the objects in `view.json`.
