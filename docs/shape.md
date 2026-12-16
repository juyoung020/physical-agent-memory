# Object shape completion

Each object in the memory carries a completed shape: its measured points plus the back, bottom and hidden sides filled in by AdaPoinTr (PCN weights, about 32 M parameters). The model runs from the safetensors file through hand-written CUDA kernels in `infer/` (FP32, no TensorRT, cuBLAS or ONNX Runtime).

## Pipeline

1. **Views.** When the memory updates an object from a frame whose viewing direction differs from the views it already has, it keeps that view: camera pose, intrinsics and the frame depth shrunk to 64 × 48 (nearest depth per cell). Up to 4 views per object (`maps::SHAPE_VIEWS`).
2. **Request.** When an object's point file is rewritten, it is sent to the completion worker (`pipeline/src/shape.rs`) if it has at least 3 observations and 64 points, is not held, and has grown more than 20 % in cells since the last request.
3. **Completion** (`infer::complete`). The points are put in a canonical frame: up from gravity (forward kinematics) and the bottom on the desk. Four yaw hypotheses go through AdaPoinTr in one batch. Each output is scored on two terms: how well it fits the measured points, and how many completed points land in space a view saw as empty or below the desk. A one-sided ICP (measured points → completion, nearest 90 %, similarity with scale 0.7–1.4) then lays the winner over the measured points.
4. **Gate.** A completion that puts more than 30 % of its points into seen-empty space or below the desk is dropped. The object's shape becomes its measured points alone (`filled: false`), which still gives the merge rules a volume. Mugs with handles and open bowls often fall here.
5. **Memory.** The next write round stores the shape before merging. `objects/O<id>_shape.ply` holds 4,096 points: grey where they overlap the measured points, sky blue where they are filled in. `view.json` gets `shape` with `path`, `stamp`, `n`, `filled`, `fit_mm` and `ms`. A held object's shape moves with the gripper.
6. **Viewer.** "Completed shape" draws the points see-through over the measured points, with an opacity control.

Replay runs (`det`) wait for pending completions at each write round, so results do not depend on GPU load.

## Merge rules from the shape

The volume of a shape is its points voxelised at 1 cm, with each column filled from the lowest to the highest point. A point is inside if it lies within one cell of that volume.

- **Apart.** When both objects have a shape and fewer than 15 % of each object's points lie inside the other's volume, they are different objects. This holds even when the cell rules (vote, shared piece, cap, crumb) or the photo rules would merge them. It stops one object from absorbing a neighbour that touches it, as when a mug absorbed a crayon box.
- **Pieces.** When at least 80 % of the smaller object's points lie inside the larger object's volume, the two were never detected separately in one frame, and the merged box fits one desk object (0.40 × 0.30 × 0.30 m), they are one object (`merge(shape)`).
- **Attach.** A detection joins an object that has a shape only if more than 30 % of its points fall inside that volume, unless its coarse-cell overlap with the object is above 0.6.

## Numbers

`pam-arm scan arm/scenes/<scene>.txt`, sim. The hidden-part CD is computed on matched objects. The hidden part is the true mesh surface (20,000 area-uniform samples) more than 6 mm from every measured point. The measured-only value is the mean distance from those samples to the measured points. The completed value is the mean of two distances: hidden samples to measured ∪ completed points, and completed points more than 5 mm from the measured points to the true surface. `pam-arm check` prints both per object.

| scene, depth | objects found | extra | xy error | hidden CD, measured only | hidden CD, memory | completion per object (median) |
|---|---|---|---|---|---|---|
| pick, true depth (before) | 4 / 5 | 0 | 21 mm | 18.2 mm | 18.2 mm | — |
| pick, true depth | 5 / 5 | 0 | 9 mm | 18.1 mm | 7.8 mm | 26 ms |
| pick, model depth (before) | 4 / 5 | 0 | 9 mm | 16.3 mm | 16.3 mm | — |
| pick, model depth | 4 / 5 | 2 | 9 mm | 17.0 mm | 12.6 mm | 37 ms |
| desk, true depth (before) | 8 / 10 | 0 | 19 mm | 16.7 mm | 16.7 mm | — |
| desk, true depth | 10 / 10 | 0 | 10 mm | 18.4 mm | 8.3 mm | 31 ms |
| desk, model depth (before) | 10 / 10 | 0 | 21 mm | 21.0 mm | 21.0 mm | — |
| desk, model depth | 10 / 10 | 2 | 12 mm | 16.5 mm | 14.5 mm | 40 ms |

"Before" is the same scan on master without completion. "Memory" is the completed shape where an object has one and the measured points otherwise. The measured-only column changes between runs because merging changes which points each object holds. Completion time is per request on an RTX 5070 Ti shared with other jobs (4 hypotheses, ICP, scoring). The batch of 4 alone takes about 23 ms.

The 21-object completion bench (`ada-cases`, true partial clouds from the sim views) gives a hidden-part CD of 14.2 mm measured only and 5.1 mm completed with 8 yaws and ICP.

Kernel check: with TF32 off in the PyTorch reference, the CUDA output matches it to a max abs error of 1e-5–1e-6. On cases where coarse-score ties change the top-512 order, the outputs match once that order is forced (`ada --rank`).

## Pick run: the blue mug

`pam-arm --sim arm/scenes/pick.txt --depth gt --pick 0` (grab the crayon box) streamed into `ondevice` gives 46 frames from one pose. Early mug masks also cover the side of the crayon box 3 cm away. On master those detections joined the crayon box object, so the mug body became part of it: one 194 × 107 mm "box" of 572 points (365 of them blue). The gripper then carried the mug body away with the crayon box, and a 96-point strip of the mug was left behind. The completed shape arrives only after that join, so the shape rules cannot undo it.

Each detection now keeps only its largest 3D part (points linked through 1 cm cells). With that change, the same stream gives the crayon box 328 points (63 × 39 × 95 mm), carried alone. The mug becomes one object of 545 points (541 blue, 114 × 109 × 72 mm) that stays on the desk. The cereal box is the third object. The scan numbers above include this change.

## Limits

- Model depth leaves more noise outside the objects (26 % of map points out of area on pick). Completions lean toward that noise and help less: 17.0 → 12.6 mm on pick and 16.5 → 14.5 mm on desk, against 18.1 → 7.8 mm and 18.4 → 8.3 mm with true depth. The bowl, the mouse and the toy car come out worse than their measured points.
- Model depth: two extra objects per scene where master had none (cause open).
- Mugs: the handle breaks the yaw choice. Their completions are often dropped by the gate.
- The Triceratops is still missed on pick with model depth, as on master.
