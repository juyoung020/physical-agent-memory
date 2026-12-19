# Object-memory benchmark

`pam-arm bench` scores one object memory against the true objects of the simulated scene it was built from, and, for a memory built by `pam-arm scan`, how soon each object entered the memory after it came into view.
It is separate from the regression gate (`arm/gate.sh`, `docs/map_audit.md`): it has its own command, script and result files, and the gate rows and baseline stay as they are.

```bash
# one memory
target/release/pam-arm bench arm/scenes/desk.txt data/memory/desk_model      # table on screen, JSON in data/memory/desk_model/bench.json
# every bench scene, exact depth and model depth
arm/bench.sh                     # 10 sweep scenes + 4 scenes where an object is put down during the session
arm/bench.sh desk clutter        # some scenes
arm/bench.sh desk+forget/desk_cover   # A+B: sweep A, then B into the same memory (--then), judged against B
```

`arm/bench.sh` runs `pam-arm scan <scene> --name bench_<scene> --exit` per scene (both depths, viewer ports `PORTS`, default `8168,8169`), then `pam-arm bench` on `data/memory/bench_<scene>_gt` and `_model`.
The default scenes are `desk ring mix1 mix2 still desk_calib clutter gaps flat pour` and `moved_carry moved_scan desk+forget/desk_move desk+forget/desk_cover`. A scene with a script (hand, `move`) is judged against the scene as it stands at the end (`data/sim/bench_<scene>/final.txt`), an `A+B` scene against B.
It writes `data/bench/objects_<time>.tsv` (one row per scene and depth) and, per row, the printed table and a copy of `bench.json` in `data/bench/objects_<time>/`.
`BIN` picks the folder with `pam-arm` and `ondevice` (default `target/release`), `KEEP=1` keeps the rendered streams. The script exits at once while `data/bench/STOP` exists (a live scan is running).

## What is compared

Both sides are boxes in the arm base frame, made by one rule from a mesh (`objbench::mesh_box`):
footprint = the smallest-area rectangle around the convex hull of all mesh vertices seen from above (rotating each hull edge), top = the highest vertex, bottom = the lowest vertex (not below the desk).
The box holds the whole mesh whatever the vertex density, so a mesh with dense detail on one side (the backpack straps, the toaster slots) gets its full size.

- **Truth**: each scene object's mesh.
- **Memory**: each object in `view.json` that is on the desk (`gone` and `carried` left out), from its mesh (`O<id>_mesh.ply`). An object without a mesh is shaped from its observed points as `pam-arm objects` does (PCA axis, 3–97 % spread, top = 95 % height, bottom = desk), since raw points carry depth outliers.

`cargo test` checks the whole path (scene → boxes → pairing → metrics) on memory folders written from the truth meshes, on a scene of turned boxes and on `desk`, `ring` and `clutter` when `data/sim/gso` is there: the truth itself gives IoU 1, P = R = F1 = 1, mAP 1, cover 1, spill 0; every mesh moved 1 cm along its long axis gives IoU (long − 1 cm) / (long + 1 cm) per object and 10 mm xy error; every mesh stretched ×2 along its long axis gives IoU 0.5, cover 1, spill 0.5 (within 0.002 on boxes, 0.03 on scanned meshes, whose smallest rectangle can turn slightly when stretched); one object left out lowers recall to (n − 1) / n only; one extra object lowers precision to n / (n + 1) only.

## Metrics

| metric | definition |
|---|---|
| box IoU | oriented 3D box IoU: rotated-rectangle overlap area on the desk × height overlap, over the union volume |
| pairing | one-to-one truth ↔ memory by the Hungarian method on IoU (largest IoU sum); a pair with IoU 0 is no pair |
| TP / FP / FN at IoU t | TP = pairs with IoU ≥ t, FP = memory objects − TP, FN = truth objects − TP (t = 0.25 and 0.5) |
| precision, recall, F1 | TP / memory objects, TP / truth objects, their harmonic mean |
| seen, recall seen | a truth object is seen when at least 1 % of the image (3,072 pixels) showed it unoccluded for 5 frames in a row (`sight.json`, below); recall seen = TP among seen truth objects / seen truth objects. Every truth object counts in precision, recall and AP; an object the sweep never showed is a miss in recall and is marked `never clearly in view` in the table, `unseen` counts them |
| confidence | `n_obs` of the memory object (frames it was detected in), ties by its detection `score`, then id |
| AP at IoU t | memory objects in falling confidence, each matched greedily to the free truth with the highest IoU ≥ t (COCO rule); area under the precision envelope sampled at 101 recall points |
| mAP | mean AP over IoU 0.25, 0.30, … 0.75 (11 thresholds) |
| position AP 2 cm / 1 cm | AP with "match" = centre distance on the desk ≤ 20 mm (≤ 10 mm), nearest free truth first |
| xy error, z error | per pair: centre distance on the desk; box centre height memory − truth (mm) |
| size % | per pair: memory / truth − 1 for long side, short side, height and box volume (+ = memory is bigger) |
| mean \|size\| % | mean of \|long %\|, \|short %\|, \|height %\| |
| voxel IoU | per pair with a memory mesh: both meshes filled solid on a 1 cm grid (vertical rays, 4 × 4 per cell, inside by crossing parity; a cell any ray passes inside counts), then cell IoU |
| cover, spill | per pair, from the box overlap: cover = overlap / truth volume (how much of the true object the memory holds), spill = 1 − overlap / memory volume (how much of the memory lies outside the true object); the same two from the voxel cells as voxel cover and voxel spill |
| means | mean IoU, cover, spill, voxel values, size %, xy and z error are over the pairs with IoU ≥ 0.25 (`good` = their number); a pair below that is a memory object grazing a truth box, which is a miss, not a size error. Per-object rows keep every pair (`in_means` says which count) |
| names | pairs whose memory name is in the truth's list in `arm/scenes/names.txt` (the rule `pam-arm check` uses) |

The JSON has `summary` (the row of `arm/bench.sh`), `counts`, `ap` (per threshold), `objects` (one entry per truth object; `id: null` = no pair), `extra_objects` (memory objects without a pair) and `registration`.

IoU alone mixes two faults; cover and spill split them. A memory box twice the true size that holds all of it has IoU 0.5, cover 1, spill 0.5; a memory box that is half of the true object has IoU 0.5, cover 0.5, spill 0. So a bloated object shows high spill, a flattened or partial one low cover, and a shifted one both.

## Registration latency

How long after an object is clearly in the camera view the memory holds it — for objects on the desk from the start and for objects put down during the session.

- `pam-arm scan` writes `sight.json` (stream folder and both memory folders). Each placement of a truth object is one entry: from the frame it stands at a place until it is picked up, moved or removed (a moved, carried or teleported object, a desk shift, or an object of the `--then` scene at a new place starts a new entry; one that stays where it was continues). Per frame it counts the object's visible pixels: every true-depth pixel (gripper pixels cleared) is turned back into a world point, and a point more than 3 mm above the desk inside the object's box (5 mm margin) is that object's. Hidden parts are not in the depth image, so occlusion counts by itself.
- Clear = the first of 5 frames in a row (0.5 s) with at least 3,072 visible pixels (1 % of the 640 × 480 image). A sweep often grazes an object at the image edge for 2–4 frames and then turns away for 10 s; that glimpse is not counted as clearly in view.
- The memory over time comes from `events.jsonl`: `ondevice` writes a line when a shown object (seen in 5 frames or more) appears, changes state, or its centre or any extent axis moves more than 1 cm (`pos`, `ext`).
- Registered = the first stream time inside the placement from which, until the placement ends, the memory always holds a matching object: live (not `gone` or `carried`), written to `events.jsonl` at or after the placement started (an old object under a newly placed one does not count), and with its centre within 3 cm of the truth box centre on the desk, or inside the truth footprint (a part of a large object seen first), or its box (event centre and world-axis extent, bottom on the desk) with IoU ≥ 0.25 against the truth box. A fragment that is registered and then merged away or forgotten does not count until a match stays.
- Latency = registered − clear, 0 when the memory held it before it was clear (seconds of stream time, frames at 10 frames/s). Never = clear but not registered before the placement ended.
- Per scene: median and 90th percentile over registered placements, the never count, and the same for placements that started after frame 0 (objects put down or moved during the session).

## Results

`arm/bench.sh`, all fourteen scenes, exact depth (`gt`) and the default model depth (`model`), pipeline of master ae97a19 (the object path is the same in 112b594).
Two runs of `desk` give byte-identical `events.jsonl` and `bench.json` for both depths: a scan is deterministic, so one run per scene is enough and a change of a few hundredths is a real change.

| scene | depth | truth | memory | unseen | P / R / F1 @0.25 | P / R / F1 @0.5 | mAP | good | mean IoU | cover / spill | mean \|size\| % | registration median / p90 s (never) | put down: median s (never) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| desk | gt | 10 | 10 | 0 | 1.00 / 1.00 / 1.00 | 0.90 / 0.90 / 0.90 | 0.81 | 10 | 0.72 | 0.79 / 0.09 | 7.5 | 0.3 / 0.9 (0) | - |
| desk | model | 10 | 11 | 0 | 0.82 / 0.90 / 0.86 | 0.64 / 0.70 / 0.67 | 0.55 | 9 | 0.63 | 0.79 / 0.23 | 17.4 | 0.6 / 1.5 (0) | - |
| ring | gt | 10 | 10 | 1 | 0.80 / 0.80 / 0.80 | 0.50 / 0.50 / 0.50 | 0.42 | 8 | 0.53 | 0.55 / 0.06 | 16.2 | 0.3 / 4.3 (0) | - |
| ring | model | 10 | 11 | 1 | 0.46 / 0.50 / 0.48 | 0.27 / 0.30 / 0.29 | 0.33 | 5 | 0.64 | 0.67 / 0.06 | 12.6 | 0.5 / 4.4 (0) | - |
| mix1 | gt | 8 | 8 | 0 | 1.00 / 1.00 / 1.00 | 0.88 / 0.88 / 0.88 | 0.75 | 8 | 0.67 | 0.69 / 0.06 | 10.4 | 0.7 / 1.4 (0) | - |
| mix1 | model | 8 | 11 | 0 | 0.73 / 1.00 / 0.84 | 0.46 / 0.62 / 0.53 | 0.47 | 8 | 0.53 | 0.60 / 0.19 | 18.3 | 0.9 / 1.5 (0) | - |
| mix2 | gt | 7 | 8 | 0 | 0.88 / 1.00 / 0.93 | 0.50 / 0.57 / 0.53 | 0.59 | 7 | 0.62 | 0.65 / 0.04 | 13.0 | 0.6 / 2.2 (0) | - |
| mix2 | model | 7 | 9 | 0 | 0.67 / 0.86 / 0.75 | 0.56 / 0.71 / 0.62 | 0.56 | 6 | 0.68 | 0.73 / 0.09 | 9.3 | 2.2 / 5.8 (1) | - |
| still | gt | 4 | 4 | 0 | 1.00 / 1.00 / 1.00 | 0.75 / 0.75 / 0.75 | 0.55 | 4 | 0.56 | 0.62 / 0.09 | 13.8 | 0.4 / 0.6 (0) | - |
| still | model | 4 | 4 | 0 | 0.75 / 0.75 / 0.75 | 0.50 / 0.50 / 0.50 | 0.32 | 3 | 0.48 | 0.59 / 0.24 | 17.4 | 0.8 / 1.1 (1) | - |
| desk_calib | gt | 10 | 16 | 0 | 0.62 / 1.00 / 0.77 | 0.44 / 0.70 / 0.54 | 0.52 | 10 | 0.56 | 0.63 / 0.15 | 11.1 | 0.8 / 1.7 (0) | - |
| desk_calib | model | 10 | 14 | 0 | 0.50 / 0.70 / 0.58 | 0.43 / 0.60 / 0.50 | 0.27 | 7 | 0.55 | 0.74 / 0.27 | 12.0 | 0.9 / 10.4 (0) | - |
| clutter | gt | 18 | 13 | 2 | 1.00 / 0.72 / 0.84 | 0.77 / 0.56 / 0.65 | 0.42 | 13 | 0.64 | 0.76 / 0.15 | 12.4 | 1.2 / 6.7 (0) | - |
| clutter | model | 18 | 13 | 2 | 1.00 / 0.72 / 0.84 | 0.69 / 0.50 / 0.58 | 0.41 | 13 | 0.61 | 0.78 / 0.23 | 14.8 | 0.9 / 8.8 (1) | - |
| gaps | gt | 15 | 12 | 1 | 1.00 / 0.80 / 0.89 | 0.92 / 0.73 / 0.81 | 0.53 | 12 | 0.63 | 0.73 / 0.15 | 13.3 | 0.3 / 1.2 (3) | - |
| gaps | model | 15 | 12 | 1 | 0.92 / 0.73 / 0.81 | 0.92 / 0.73 / 0.81 | 0.46 | 11 | 0.61 | 0.73 / 0.19 | 11.2 | 0.6 / 10.9 (3) | - |
| flat | gt | 6 | 6 | 1 | 0.83 / 0.83 / 0.83 | 0.83 / 0.83 / 0.83 | 0.68 | 5 | 0.73 | 0.78 / 0.08 | 8.0 | 0.9 / 16.7 (0) | - |
| flat | model | 6 | 5 | 1 | 0.60 / 0.50 / 0.55 | 0.40 / 0.33 / 0.36 | 0.30 | 3 | 0.60 | 0.73 / 0.25 | 9.9 | 0.8 / 16.9 (1) | - |
| pour | gt | 4 | 4 | 0 | 0.75 / 0.75 / 0.75 | 0.75 / 0.75 / 0.75 | 0.59 | 3 | 0.66 | 0.72 / 0.12 | 6.6 | 0.4 / 0.6 (0) | - |
| pour | model | 4 | 5 | 0 | 0.80 / 1.00 / 0.89 | 0.60 / 0.75 / 0.67 | 0.62 | 4 | 0.58 | 0.68 / 0.20 | 18.9 | 0.6 / 0.6 (0) | - |
| moved_carry | gt | 4 | 4 | 0 | 1.00 / 1.00 / 1.00 | 0.75 / 0.75 / 0.75 | 0.49 | 4 | 0.55 | 0.57 / 0.05 | 15.6 | 0.4 / 0.9 (0) | 0.9 (0) |
| moved_carry | model | 4 | 5 | 0 | 0.80 / 1.00 / 0.89 | 0.20 / 0.25 / 0.22 | 0.26 | 4 | 0.39 | 0.46 / 0.24 | 22.1 | 1.1 / 19.8 (0) | 7.4 (0) |
| moved_scan | gt | 10 | 9 | 0 | 1.00 / 0.90 / 0.95 | 1.00 / 0.90 / 0.95 | 0.73 | 9 | 0.72 | 0.78 / 0.09 | 7.3 | 0.4 / 1.4 (1) | - (1) |
| moved_scan | model | 10 | 9 | 0 | 1.00 / 0.90 / 0.95 | 0.78 / 0.70 / 0.74 | 0.47 | 9 | 0.56 | 0.71 / 0.24 | 14.9 | 0.7 / 1.4 (1) | - (1) |
| desk+desk_move | gt | 10 | 10 | 0 | 0.90 / 0.90 / 0.90 | 0.80 / 0.80 / 0.80 | 0.70 | 9 | 0.74 | 0.80 / 0.08 | 7.6 | 0.3 / 1.1 (0) | 1.3 (0) |
| desk+desk_move | model | 10 | 8 | 0 | 1.00 / 0.80 / 0.89 | 0.75 / 0.60 / 0.67 | 0.51 | 8 | 0.61 | 0.83 / 0.30 | 19.0 | 0.6 / 7.7 (2) | 15.7 (0) |
| desk+desk_cover | gt | 11 | 13 | 0 | 0.77 / 0.91 / 0.83 | 0.61 / 0.73 / 0.67 | 0.70 | 10 | 0.69 | 0.74 / 0.08 | 9.6 | 0.3 / 0.9 (0) | 0.6 (0) |
| desk+desk_cover | model | 11 | 15 | 0 | 0.60 / 0.82 / 0.69 | 0.53 / 0.73 / 0.61 | 0.49 | 9 | 0.64 | 0.81 / 0.22 | 17.3 | 0.5 / 1.5 (0) | 0.3 (0) |

What the numbers say:

- Objects on the desk from the start enter the memory 0.3–0.9 s (median) after they are clearly in view; the floor is the five observations an object needs before it is shown (`SHOW_OBS`). The long tails are scenes where the camera sees an object only in the dark frames of `flat`, or identical objects touch (`clutter`, `gaps`: one of a touching pair is merged into the other, so it is never registered).
- Objects put down during the session wait much longer with model depth: 7.4 s (`moved_carry`, the mug set down by hand), 15.7 s (`desk+desk_move`), never (`moved_scan`). In each case the new object is first registered and then merged into the object standing next to it (the old mug, which had grown over the hand; the triceratops; the bowl).
- `unseen` objects (never 1 % of the image for 0.5 s) are the `ring` bowl behind the larger objects, the `flat` phone, two small `clutter` objects and the `gaps` coin-sized tape.
