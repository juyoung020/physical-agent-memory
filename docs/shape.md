# Object shape completion

Each object in the memory carries a completed shape: its measured points plus the back, bottom and hidden sides filled in by AdaPoinTr (PCN weights, about 32 M parameters). The model runs from the safetensors file through hand-written CUDA kernels in `infer/` (FP32, no TensorRT, cuBLAS or ONNX Runtime).

## Pipeline

1. **Views.** When the memory updates an object from a frame whose viewing direction differs from the views it already has, it keeps that view: camera pose, intrinsics and the frame depth shrunk to 64 × 48 (nearest depth per cell). Up to 4 views per object (`maps::SHAPE_VIEWS`).
2. **Request.** When an object's point file is rewritten, it is sent to the completion worker (`pipeline/src/shape.rs`) if it has at least 3 observations and 64 points, is not held, and has grown more than 20 % in cells or moved its top by more than 2 cm since the last request. The top rule redoes shapes that followed model-depth noise floating above an object once cell clearing has removed that noise.
3. **Input clean-up.** Measured points that another stored view saw through (its depth lies beyond the point) are depth bleed from model depth and are left out of the input, unless that would remove more than half of the points.
4. **Completion** (`infer::complete`). The points are put in a canonical frame: up from gravity (forward kinematics) and the bottom on the desk. Four yaw hypotheses, spaced evenly from the main axis of the points' footprint, go through AdaPoinTr in one batch. Each output is scored on two terms: how well it fits the measured points, and how many completed points land in space a view saw as empty or below the desk. Seen-empty space starts 8 mm plus 5 % of the measured depth in front of a view's depth, which absorbs the 1–2 cm frame-to-frame error of model depth. A one-sided ICP (measured points → completion, nearest 90 %, similarity with scale 0.7–1.4) then lays the winner over the measured points. Nearest points come from a dense CSR grid.
5. **Gate.** A completion that puts more than 30 % of its points into seen-empty space or below the desk is dropped. The object's shape becomes its measured points alone (`filled: false`), which still gives the merge rules a volume. Mugs with handles and open bowls fall here most often.
6. **Memory.** The next write round stores the shape before merging. `objects/O<id>_shape.ply` holds 4,096 points: grey where they overlap the measured points, sky blue where they are filled in. `view.json` gets `shape` with `path`, `stamp`, `n`, `filled`, `fit_mm` and `ms`. A held object's shape moves with the gripper.
7. **Viewer.** "Completed shape" draws the points see-through over the measured points, with an opacity control.

Replay runs (`det`) wait for pending completions at each write round, so results do not depend on GPU load.

## Merge rules from the shape

The volume of a shape is its points voxelised at 1 cm, with each column filled from the lowest to the highest point. A point is inside if it lies within one cell of that volume.

- **Pieces.** When at least 80 % of the smaller object's points lie inside the larger object's volume and the merged box fits one desk object (0.40 × 0.30 × 0.30 m), they are one object (`merge(shape)`). If the two were detected separately in one frame, 90 % must lie inside (a box split at its label band into an upper and a lower piece).
- **Attach.** A detection joins an object that has a shape only if more than 30 % of its points fall over that volume's footprint (any height, within one cell), unless its coarse-cell overlap with the object is above 0.6. The footprint test keeps the lower part of a box whose model-depth completion came out short from turning into a separate object.
- **Halo.** When one object has at most a quarter of the other's observations, was detected in the same frame as the other in at least 80 % of its own observations, and its shape holds at least 70 % of the other's points, it is a mask that covered the other object with a wide margin, and the two join (`merge(halo)`).
- Otherwise the cell rules (vote, shared piece, cap, crumb) and the photo rules decide. The two-masks rule (`split`) does not join objects detected together in four or more frames whose colour histograms differ (cosine below 0.8).

## Numbers

`pam-arm scan arm/scenes/<scene>.txt`, sim. The hidden-part CD is computed on matched objects. The hidden part is the true mesh surface (20,000 area-uniform samples) more than 6 mm from every measured point. The measured-only value is the mean distance from those samples to the measured points. The completed value is the mean of two distances: hidden samples to measured ∪ completed points, and completed points more than 5 mm from the measured points to the true surface. `pam-arm check` prints both per object.

Replays of the same recorded streams (`ondevice --stream <scene>/{gt,model}.mmf`, deterministic: the replay waits for each completion). "Before" is master without completion, "first" the first completion version (4 fixed yaws, no input clean-up), "now" this version.

| scene, depth | found | extra | xy error | hidden CD, measured only → memory | completion (median) | dropped |
|---|---|---|---|---|---|---|
| pick, true, before | 4 / 5 | 1 | 21 mm | 18.3 → 18.3 mm | — | — |
| pick, true, first | 5 / 5 | 1 | 9 mm | 18.2 → 8.0 mm | 25 ms | — |
| pick, true, now | 5 / 5 | 0 | 9 mm | 18.1 → 7.8 mm | 27 ms | 1 / 26 |
| pick, model, before | 4 / 5 | 0 | 9 mm | 16.3 → 16.3 mm | — | — |
| pick, model, first | 5 / 5 | 2 | 9 mm | 27.2 → 17.3 mm | 34 ms | — |
| pick, model, now | 5 / 5 | 1 | 9 mm | 15.9 → 10.0 mm | 32 ms | 4 / 41 |
| desk, true, before | 7 / 10 | 0 | 17 mm | 16.0 → 16.0 mm | — | — |
| desk, true, first | 10 / 10 | 0 | 10 mm | 18.4 → 8.8 mm | 31 ms | — |
| desk, true, now | 10 / 10 | 0 | 10 mm | 18.5 → 8.6 mm | 27 ms | 2 / 42 |
| desk, model, before | 10 / 10 | 1 | 13 mm | 16.2 → 16.2 mm | — | — |
| desk, model, first | 10 / 10 | 3 | 12 mm | 16.5 → 13.9 mm | 35 ms | — |
| desk, model, now | 10 / 10 | 1 | 11 mm | 16.1 → 13.1 mm | 31 ms | 8 / 69 |
| mix1, true, before | 8 / 8 | 0 | 18 mm | 23.7 → 23.7 mm | — | — |
| mix1, true, now | 8 / 8 | 0 | 17 mm | 23.7 → 13.7 mm | 27 ms | 2 / 38 |
| mix1, model, before | 8 / 8 | 1 | 24 mm | 23.3 → 23.3 mm | — | — |
| mix1, model, now | 8 / 8 | 1 | 24 mm | 23.3 → 26.4 mm | 30 ms | 4 / 58 |
| mix2, true, before | 6 / 7 | 0 | 33 mm | 29.1 → 29.1 mm | — | — |
| mix2, true, now | 6 / 7 | 1 | 37 mm | 36.2 → 17.0 mm | 31 ms | 0 / 43 |
| mix2, model, before | 5 / 7 | 4 | 26 mm | 19.3 → 19.3 mm | — | — |
| mix2, model, now | 7 / 7 | 7 | 26 mm | 28.0 → 17.6 mm | 30 ms | 3 / 80 |

Across all 395 completions of these replays the median is 27.8 ms (90th percentile 32 ms). Full scans (`pam-arm scan arm/scenes/<scene>.txt`, live, completions run beside the stream):

| scene, depth | found | extra | xy error | hidden CD, measured only → memory | completion (median) |
|---|---|---|---|---|---|
| pick, true | 5 / 5 | 0 | 9 mm | 18.1 → 8.0 mm | 23 ms |
| pick, model | 5 / 5 | 1 | 9 mm | 15.9 → 11.1 mm | 31 ms |
| desk, true | 10 / 10 | 0 | 10 mm | 18.5 → 8.5 mm | 26 ms |
| desk, model | 9 / 10 | 2 | 15 mm | 14.9 → 15.0 mm | 28 ms |
| mix1, true | 8 / 8 | 0 | 18 mm | 23.7 → 9.6 mm | 24 ms |
| mix1, model | 8 / 8 | 1 | 24 mm | 23.3 → 22.4 mm | 28 ms |
| mix2, true | 6 / 7 | 1 | 37 mm | 36.2 → 17.9 mm | 25 ms |
| mix2, model | 7 / 7 | 4 | 26 mm | 28.1 → 18.3 mm | 28 ms |

The same scans on master: pick 4 / 5 (true) and 4 / 5 (model), desk 8 / 10 and 10 / 10, no extra objects; mix1 8 / 8 with 0 and 1 extra (23.7 and 23.3 mm), mix2 6 / 7 with 0 and 3 extra (29.1 and 32.3 mm).

"Memory" is the completed shape where an object has one and the measured points otherwise. The measured-only column changes between runs because merging changes which points each object holds. Completion time is per request on an RTX 5070 Ti shared with other jobs (4 hypotheses, ICP, scoring). The batch of 4 alone takes about 23 ms.

The 21-object completion bench (`ada-cases`, true partial clouds from the sim views) gives a hidden-part CD of 14.2 mm measured only and 5.1 mm completed with 8 yaws and ICP.

Kernel check: with TF32 off in the PyTorch reference, the CUDA output matches it to a max abs error of 1e-5–1e-6. On cases where coarse-score ties change the top-512 order, the outputs match once that order is forced (`ada --rank`).

## Pick run: the blue mug

`pam-arm --sim arm/scenes/pick.txt --depth gt --pick 0` (grab the crayon box) streamed into `ondevice` gives 46 frames from one pose. Early mug masks also cover the side of the crayon box 3 cm away. On master those detections joined the crayon box object, so the mug body became part of it: one 194 × 107 mm "box" of 572 points (365 of them blue). The gripper then carried the mug body away with the crayon box, and a 96-point strip of the mug was left behind. The completed shape arrives only after that join, so the shape rules cannot undo it.

A detection's points are now split into parts linked through 1 cm cells. A part other than the largest is cut when more than half of it lies in the coarse cells of another remembered object that hardly overlaps the largest part. The mug's spill onto the crayon box is cut, and the mug stays one object apart from the crayon box. An object broken into parts by gaps in the depth samples keeps all its parts.

## Model depth

- **Noise outside objects.** Model depth smears object edges into the space behind them. Points that another view saw through are left out of the completion input, and the empty-space check allows for 5 % depth error. On pick with model depth this takes the memory CD from 17.3 to 10.0 mm on the same stream; true-depth results stay within 0.2 mm.
- **Extra objects.** The first version's extra objects on desk were the lower part of the cereal box: its model-depth completion was too short, and the next detections of the lower part fell outside the shape volume and started a new object. Attaching by footprint fixed that. The remaining extra object on pick is a "cup" of about 5,000 points near the mug that is marked gone and then takes in a new piece through its old shape (`merge(shape)` after `gone`).
- **Triceratops.** On pick with model depth it was found and then marked gone. It sits at the picture's edge in the last frames, where model depth fills the cut-off object with the depth of the desk behind it, so the free-space beams counted it as empty. The gone test now counts only cells more than 12 % inside the picture edge.
- **Mugs.** Footprint-aligned yaws cut dropped mug completions from 16 of 55 to 13 of 57 over all replays. Eight yaws gave the same CD within 0.4 mm and the same drop counts at about 42 ms per object, so the batch stays at four.

## Limits

- Model depth still leaves the completion of mix1 worse than its measured points (23.3 → 26.4 mm): a cup and a bowl lean toward the noise.
- mix2 with model depth keeps four to seven extra objects (toys, buckets, a glove, a floor patch), against three to four on master.
- In live desk scans with model depth the pencil case can join the blue mug (`merge(split)`): the two objects already share many cells by then. Replays of the same stream keep them apart; it depends on when completions arrive.
