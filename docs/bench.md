# Object-memory benchmark

`pam-arm bench` scores one object memory against the true objects of the simulated scene it was built from.
It is separate from the regression gate (`arm/gate.sh`, `docs/gate.md`): it has its own command, script and result files, and the gate rows and baseline stay as they are.

```bash
# one memory
target/release/pam-arm bench arm/scenes/desk.txt data/memory/desk_model      # table on screen, JSON in data/memory/desk_model/bench.json
# every scan scene, exact depth and model depth
arm/bench.sh                     # default scenes: desk ring mix1 mix2 still desk_calib clutter gaps flat pour
arm/bench.sh desk clutter        # some scenes
```

`arm/bench.sh` runs `pam-arm scan <scene> --name bench_<scene> --exit` per scene (both depths, viewer ports `PORTS`, default `8166,8167`), then `pam-arm bench` on `data/memory/bench_<scene>_gt` and `_model`.
It writes `data/bench/objects_<time>.tsv` (one row per scene and depth) and, per row, the printed table and a copy of `bench.json` in `data/bench/objects_<time>/`.
`BIN` picks the folder with `pam-arm` and `ondevice` (default `target/release`), `KEEP=1` keeps the rendered streams. The script exits at once while `data/bench/STOP` exists (a live scan is running).

## What is compared

Both sides are the boxes `pam-arm objects` reports, in the arm base frame:

- **Truth**: each scene object (`pam-arm objects <scene.txt>`): mesh vertices above the desk, horizontal main axis by PCA, long and short side = 3–97 % spread along the axes, top = 95 % vertex height, bottom = the mesh bottom.
- **Memory**: each object in `view.json` that is on the desk (`gone` and `carried` left out), shaped the same way from its mesh (`O<id>_mesh.ply`), or from its observed points when it has no mesh; bottom = desk.

## Metrics

| metric | definition |
|---|---|
| box IoU | oriented 3D box IoU: rotated-rectangle overlap area on the desk × height overlap, over the union volume |
| pairing | one-to-one truth ↔ memory by the Hungarian method on IoU (largest IoU sum); a pair with IoU 0 is no pair |
| TP / FP / FN at IoU t | TP = pairs with IoU ≥ t, FP = memory objects − TP, FN = truth objects − TP (t = 0.25 and 0.5) |
| precision, recall, F1 | TP / memory objects, TP / truth objects, their harmonic mean |
| confidence | `n_obs` of the memory object (frames it was detected in), ties by its detection `score`, then id |
| AP at IoU t | memory objects in falling confidence, each matched greedily to the free truth with the highest IoU ≥ t (COCO rule); area under the precision envelope sampled at 101 recall points |
| mAP | mean AP over IoU 0.25, 0.30, … 0.75 (11 thresholds) |
| position AP 2 cm / 1 cm | AP with "match" = centre distance on the desk ≤ 20 mm (≤ 10 mm), nearest free truth first |
| xy error, z error | per pair: centre distance on the desk; box centre height memory − truth (mm) |
| size % | per pair: memory / truth − 1 for long side, short side, height and box volume (+ = memory is bigger) |
| mean \|size\| % | mean over pairs of the mean of \|long %\|, \|short %\|, \|height %\| |
| voxel IoU | per pair with a memory mesh: both meshes filled solid on a 1 cm grid (vertical rays, 4 × 4 per cell, inside by crossing parity; a cell any ray passes inside counts), then cell IoU |
| cover, spill | per pair, from the box overlap: cover = overlap / truth volume (how much of the true object the memory holds), spill = 1 − overlap / memory volume (how much of the memory lies outside the true object); the same two from the voxel cells as voxel cover and voxel spill |
| names | pairs whose memory name is in the truth's list in `arm/scenes/names.txt` (the rule `pam-arm check` uses) |

The JSON has `summary` (the row of `arm/bench.sh`), `counts`, `ap` (per threshold), `objects` (one entry per truth object; `id: null` = no pair) and `extra_objects` (memory objects without a pair).

IoU alone mixes two faults; cover and spill split them. A memory box twice the true size that holds all of it has IoU 0.5, cover 1, spill 0.5; a memory box that is half of the true object has IoU 0.5, cover 0.5, spill 0. So a bloated object shows high spill, a flattened or partial one low cover, and a shifted one both.

Per-object rows include every Hungarian pair with IoU above 0, so a memory object that only grazes a truth box (a wrong pair) shows up with its large size error; IoU and the counts above say how good the pair is.

## Results (2026-12-19, master 6847bea)

`arm/bench.sh`, all ten scenes, exact depth (`gt`) and the default model depth (`model`). The segmenter and the merge rules have changed since; the objects found by the present ones are in [gate.md](gate.md), and `arm/bench.sh` gives this table again.

| scene | depth | truth | memory | P / R / F1 @0.25 | P / R / F1 @0.5 | mAP | pos AP 2 cm / 1 cm | mean IoU | cover / spill | voxel IoU | voxel cover / spill | mean \|size\| % | xy mm | \|z\| mm | names |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| desk | gt | 10 | 10 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 0.76 | 1.00 / 0.49 | 0.69 | 0.80 / 0.15 | 0.65 | 0.80 / 0.22 | 8.6 | 7.8 | 2.3 | 9/10 |
| desk | model | 10 | 11 | 0.82 / 0.90 / 0.86 | 0.64 / 0.70 / 0.67 | 0.58 | 0.87 / 0.55 | 0.60 | 0.75 / 0.28 | 0.53 | 0.74 / 0.36 | 26.5 | 8.5 | 10.2 | 9/10 |
| ring | gt | 10 | 10 | 0.70 / 0.70 / 0.70 | 0.40 / 0.40 / 0.40 | 0.40 | 0.31 / 0.11 | 0.45 | 0.47 / 0.08 | 0.40 | 0.47 / 0.24 | 23.6 | 49.2 | 25.2 | 5/8 |
| ring | model | 10 | 11 | 0.36 / 0.40 / 0.38 | 0.27 / 0.30 / 0.29 | 0.30 | 0.27 / 0.21 | 0.38 | 0.41 / 0.21 | 0.30 | 0.39 / 0.48 | 27.8 | 74.7 | 34.8 | 4/8 |
| mix1 | gt | 8 | 8 | 1.00 / 1.00 / 1.00 | 0.88 / 0.88 / 0.88 | 0.66 | 0.54 / 0.54 | 0.61 | 0.68 / 0.12 | 0.62 | 0.72 / 0.21 | 11.8 | 15.3 | 2.4 | 6/8 |
| mix1 | model | 8 | 11 | 0.55 / 0.75 / 0.63 | 0.46 / 0.62 / 0.53 | 0.49 | 0.58 / 0.44 | 0.55 | 0.64 / 0.21 | 0.54 | 0.69 / 0.34 | 18.5 | 22.9 | 5.5 | 6/8 |
| mix2 | gt | 7 | 8 | 0.88 / 1.00 / 0.93 | 0.50 / 0.57 / 0.53 | 0.57 | 0.46 / 0.19 | 0.59 | 0.64 / 0.09 | 0.56 | 0.66 / 0.23 | 13.4 | 26.6 | 5.8 | 5/7 |
| mix2 | model | 7 | 9 | 0.67 / 0.86 / 0.75 | 0.67 / 0.86 / 0.75 | 0.54 | 0.27 / 0.15 | 0.56 | 0.61 / 0.21 | 0.46 | 0.61 / 0.37 | 12.7 | 21.0 | 7.0 | 4/7 |
| still | gt | 4 | 4 | 1.00 / 1.00 / 1.00 | 0.75 / 0.75 / 0.75 | 0.56 | 0.75 / 0.00 | 0.57 | 0.64 / 0.13 | 0.46 | 0.72 / 0.40 | 12.3 | 14.8 | 0.8 | 2/4 |
| still | model | 4 | 4 | 0.75 / 0.75 / 0.75 | 0.50 / 0.50 / 0.50 | 0.36 | 0.51 / 0.26 | 0.49 | 0.62 / 0.26 | 0.30 | 0.64 / 0.63 | 16.6 | 18.0 | 3.1 | 2/3 |
| desk_calib | gt | 10 | 16 | 0.62 / 1.00 / 0.77 | 0.50 / 0.80 / 0.61 | 0.53 | 0.79 / 0.08 | 0.58 | 0.65 / 0.16 | 0.52 | 0.64 / 0.26 | 10.4 | 14.0 | 6.2 | 8/10 |
| desk_calib | model | 10 | 14 | 0.57 / 0.80 / 0.67 | 0.36 / 0.50 / 0.42 | 0.35 | 0.38 / 0.04 | 0.50 | 0.68 / 0.34 | 0.40 | 0.67 / 0.46 | 16.9 | 18.9 | 6.5 | 6/10 |
| clutter | gt | 18 | 13 | 1.00 / 0.72 / 0.84 | 0.77 / 0.56 / 0.65 | 0.39 | 0.52 / 0.15 | 0.62 | 0.77 / 0.20 | 0.55 | 0.79 / 0.33 | 13.7 | 18.1 | 3.7 | 11/13 |
| clutter | model | 18 | 13 | 1.00 / 0.72 / 0.84 | 0.61 / 0.44 / 0.52 | 0.36 | 0.50 / 0.25 | 0.57 | 0.76 / 0.27 | 0.53 | 0.76 / 0.36 | 16.6 | 16.5 | 7.7 | 10/13 |
| gaps | gt | 15 | 12 | 1.00 / 0.80 / 0.89 | 0.75 / 0.60 / 0.67 | 0.45 | 0.36 / 0.27 | 0.60 | 0.73 / 0.21 | 0.58 | 0.76 / 0.29 | 13.3 | 11.8 | 2.2 | 10/12 |
| gaps | model | 15 | 12 | 0.92 / 0.73 / 0.81 | 0.92 / 0.73 / 0.81 | 0.42 | 0.56 / 0.26 | 0.55 | 0.70 / 0.26 | 0.61 | 0.82 / 0.28 | 20.5 | 10.8 | 4.2 | 10/12 |
| flat | gt | 7 | 6 | 0.67 / 0.57 / 0.61 | 0.67 / 0.57 / 0.61 | 0.36 | 0.71 / 0.26 | 0.49 | 0.53 / 0.12 | 0.63 | 0.72 / 0.17 | 17.3 | 14.4 | 1.0 | 3/4 |
| flat | model | 7 | 5 | 0.60 / 0.43 / 0.50 | 0.40 / 0.29 / 0.33 | 0.30 | 0.36 / 0.36 | 0.45 | 0.63 / 0.39 | 0.57 | 0.73 / 0.31 | 40.9 | 19.0 | 10.3 | 3/4 |
| pour | gt | 4 | 4 | 0.75 / 0.75 / 0.75 | 0.75 / 0.75 / 0.75 | 0.50 | 0.42 / 0.09 | 0.53 | 0.58 / 0.14 | 0.64 | 0.74 / 0.17 | 12.6 | 19.0 | 0.5 | 3/4 |
| pour | model | 4 | 5 | 0.80 / 1.00 / 0.89 | 0.60 / 0.75 / 0.67 | 0.59 | 0.42 / 0.42 | 0.56 | 0.67 / 0.22 | 0.39 | 0.59 / 0.44 | 20.8 | 14.5 | 3.7 | 1/4 |

Worst pairs over all rows (164 pairs, 22 truth objects without a pair):

| row | truth | memory name | IoU | cover / spill | size long / short / height % | what it is |
|---|---|---|---|---|---|---|
| ring gt | backpack | toy | 0.02 | 0.02 / 0.00 | −52 / −87 / −74 | a 19 × 5 × 11 cm fragment of a 39 × 38 × 42 cm backpack |
| ring model | backpack | hat | 0.03 | 0.03 / 0.61 | −32 / −38 / −80 | only the lower 8 cm of the backpack, 23 cm off centre |
| ring model | toaster | toy | 0.06 | 0.06 / 0.60 | −31 / −35 / −66 | a 6 cm high slab where an 18 cm toaster stands |
| desk model | crayon box | bowl | 0.07 | 0.12 / 0.87 | +170 / +91 / −82 | the upright 12 cm high crayon box seen as a 20 × 6 cm, 2 cm high flat object |
| mix2 model | cereal box | shoe | 0.07 | 0.10 / 0.77 | −14 / −43 / −12 | thinner than the box and 4 cm off |
| flat model | tape (thin roll) | tape | 0.19 | 0.85 / 0.81 | +10 / +1 / +292 | an 8 mm roll grown to 31 mm high |
| gaps model | small tape | tape | 0.13 | 0.50 / 0.85 | −7 / −7 / +289 | same: right footprint, height ×3.9 |
| flat model | flat box | box | 0.14 | 0.16 / 0.48 | −58 / −61 / +90 | less than half the footprint of a 16 × 11 cm, 8 mm box |
| clutter gt | mouse | mouse | 0.27 | 0.93 / 0.73 | +53 / +74 / +28 | a 19 × 15 cm box for a 13 × 9 cm mouse, 5 cm off centre |
