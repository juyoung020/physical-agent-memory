# Object shape completion

Each object in the memory carries a completed shape: its measured points plus the back, bottom and hidden sides filled in by AdaPoinTr (PCN weights, about 32 M parameters). The model runs from the safetensors file through hand-written CUDA kernels in `infer/` (FP32, no TensorRT, cuBLAS or ONNX Runtime).

## Pipeline

1. **Views.** When the memory updates an object from a frame whose viewing direction differs from the views it already has, it keeps that view: camera pose, intrinsics and the frame depth shrunk to 64 × 48 (nearest depth per cell). Up to 4 views per object (`maps::SHAPE_VIEWS`).
2. **Request.** When an object's point file is rewritten, it is sent to the completion worker (`pipeline/src/shape.rs`) if it has at least 3 observations and 64 points, is not held, and has grown more than 20 % in cells or moved its top by more than 2 cm since the last request. The top rule redoes shapes that followed model-depth noise floating above an object once cell clearing has removed that noise.
3. **Input clean-up.** Measured points that another stored view saw through (its depth lies beyond the point) are depth bleed from model depth and are left out of the input, unless that would remove more than half of the points.
4. **Completion** (`infer::complete`). The points are put in a canonical frame: up from gravity (forward kinematics) and the bottom on the desk. Four yaw hypotheses, spaced evenly from the main axis of the points' footprint, go through AdaPoinTr in one batch. Each output is scored on two terms: how well it fits the measured points, and how many completed points land in space a view saw as empty or below the desk. Seen-empty space starts 8 mm plus 5 % of the measured depth in front of a view's depth, which absorbs the 1–2 cm frame-to-frame error of model depth. A one-sided ICP (measured points → completion, nearest 90 %, similarity with scale 0.7–1.4) then lays the winner over the measured points. Nearest points come from a dense CSR grid.
   **Round objects.** The PCN weights were trained without mugs, bowls or pots, so on those AdaPoinTr turns the handle or the open mouth into a wrong orientation and fills space a view saw empty. When the chosen completion puts more than 5 % of its points there (`REV_VIOL`), an upright surface of revolution is built as well (`infer::complete::revolve`): a circle is fitted to the measured points' footprint (algebraic fit, points more than 2.5 robust deviations off the circle dropped, so a handle does not pull it), its radius is measured in 5 mm height bands from the desk to the top, and the side, the bottom and, when points cover the middle of the top, a lid are sampled with 16,384 points. It is used only for round point sets: radius 1.5–15 cm, median deviation under 12 % of the radius, points spread over more than a third of the circle. The two are scored the same way and the lower score wins.
5. **Gate.** A completion that puts more than 60 % of its points into seen-empty space or below the desk is dropped. The object's shape becomes its measured points alone (`filled: false`), which still gives the merge rules a volume.
6. **Memory.** The next write round stores the shape before merging. `objects/O<id>_shape.ply` holds 4,096 points: grey where one of the object's stored views saw that surface (within 1 cm + 3 % of the measured depth), sky blue where no view saw it (back, bottom, hidden sides). Model depth smears an object's edges backwards, so its measured points fill much of its volume; the view depth, not the measured points, tells the seen surface from the filled-in one. A held object's shape is coloured by its measured points, since its views belong to the old place. `view.json` gets `shape` with `path`, `stamp`, `n`, `filled`, `fit_mm` and `ms`. A held object's shape moves with the gripper.
7. **Mesh** (`infer::mesh`, on the write thread). Whenever the shape changes, and when a held object's points are rewritten, the object gets a closed surface. Input: the completion subsampled to 4,096 points, plus the object's well-seen measured points (cells with enough observations) that lie within 6 mm of the completion; measured points farther out are model-depth smear. An object whose completion was dropped is meshed from its measured points. The points go into cells of the object's longest side / 50 (2.5–8 mm); the footprint seen from above, holes filled, is laid on the lowest layer to close the bottom. The cells are dilated by two, the outside is flood-filled, and the rest is the solid; it is eroded by two again. The solid is blurred twice (1-2-1 per axis), the 0.6 level is extracted with surface nets and smoothed with four Taubin steps, which do not shrink it. Each vertex takes the distance-weighted colour of the measured points within 8 mm; where there are none (back, bottom), it takes the object's mean colour mixed half with grey. `objects/O<id>_mesh.ply` (binary, vertex xyz + rgb, triangles) and `view.json` `mesh` with `path`, `stamp` and `filled`.
8. **Viewer.** "Object surfaces" (on by default) draws each object's mesh, lit by a fixed light from above-front plus a camera light. The object's measured points, its completed-shape points and the map points inside its box are hidden; "Points under surfaces" draws them again. A held object's mesh moves with the gripper like its points, and a gone object's mesh is see-through. With surfaces off, "Completed shape" draws the completion points see-through (opacity 0.6), and the sky-blue filled-in points a second time after the finished frame, through the map and the measured front face.
9. **Planner.** `pam-arm objects` and `plan pick` measure each object (centre, main axis, width, top) from its mesh vertices when it has a mesh, else from its measured points (`shape_from`). The arm path is checked against those boxes.

Replay runs (`det`) wait for pending completions at each write round, so results do not depend on GPU load.

## Merge rules from the shape

The volume of a shape is its points voxelised at 1 cm, with each column filled from the lowest to the highest point. A point is inside if it lies within one cell of that volume.

- **Pieces.** When at least 80 % of the smaller object's points lie inside the larger object's volume and the merged box fits one desk object (0.40 × 0.30 × 0.30 m), they are one object (`merge(shape)`). If the two were detected separately in one frame, 90 % must lie inside (a box split at its label band into an upper and a lower piece).
- **Attach.** A detection joins an object that has a shape only if more than 30 % of its points fall over that volume's footprint (any height, within one cell), unless its coarse-cell overlap with the object is above 0.6. The footprint test keeps the lower part of a box whose model-depth completion came out short from turning into a separate object.
- **Halo.** When one object has at most a quarter of the other's observations, was detected in the same frame as the other in at least 80 % of its own observations, and its shape holds at least 70 % of the other's points, it is a mask that covered the other object with a wide margin, and the two join (`merge(halo)`).
- Otherwise the cell rules (vote, shared piece, cap, crumb) and the photo rules decide. The two-masks rule (`split`) does not join objects detected together in four or more frames whose colour histograms differ (cosine below 0.8).

## Numbers

`pam-arm scan arm/scenes/<scene>.txt`, sim. The hidden-part CD is computed on matched objects. The hidden part is the true mesh surface (20,000 area-uniform samples) more than 6 mm from every measured point. The measured-only value is the mean distance from those samples to the measured points. The completed value is the mean of two distances: hidden samples to measured ∪ completed points, and completed points more than 5 mm from the measured points to the true surface. `pam-arm check` prints both per object.

Replays of the same recorded streams (`ondevice --stream <scene>/{gt,model}.mmf`, deterministic: the replay waits for each completion).

| scene, depth | found | extra | xy error | hidden CD, measured only → memory | completion (median) | dropped |
|---|---|---|---|---|---|---|
| pick, true | 5 / 5 | 0 | 9 mm | 18.1 → 7.4 mm | 30 ms | 0 / 27 |
| pick, model | 5 / 5 | 0 | 9 mm | 16.3 → 9.6 mm | 34 ms | 0 / 38 |
| desk, true | 10 / 10 | 0 | 10 mm | 18.5 → 8.3 mm | 29 ms | 0 / 44 |
| desk, model | 10 / 10 | 0 | 12 mm | 18.2 → 12.3 mm | 30 ms | 0 / 63 |
| mix1, true | 8 / 8 | 0 | 17 mm | 23.7 → 9.6 mm | 31 ms | 0 / 39 |
| mix1, model | 8 / 8 | 0 | 24 mm | 27.7 → 14.6 mm | 33 ms | 0 / 48 |
| mix2, true | 6 / 7 | 1 | 37 mm | 36.2 → 17.3 mm | 49 ms | 0 / 45 |
| mix2, model | 7 / 7 | 2 | 34 mm | 34.9 → 19.7 mm | 32 ms | 1 / 66 |

"Memory" is the completed shape where an object has one and the measured points otherwise. The measured-only column changes between runs because merging changes which points each object holds. Completion time is the median per request on an RTX 5070 Ti shared with other jobs (4 hypotheses, ICP, scoring, the surface of revolution when it is built), one replay at a time. The batch of 4 alone takes about 23 ms.

The completion changes of 2026-12-17 (surface of revolution for round objects, gate 30 → 60 %) together with the fragment rules in `docs/objects.md`, on the same DA3 recordings (before → after):

| scene, depth | hidden CD, memory | dropped completions | blue mug hidden CD |
|---|---|---|---|
| pick, model | 10.3 → 9.6 mm | 4 / 38 → 0 / 38 | 10.2 (measured only) → 8.6 mm |
| desk, model | 12.3 → 12.3 mm (tape now found) | 8 / 58 → 0 / 63 | 8.2 (measured only) → 9.3 mm |
| mix1, model | 14.9 → 14.6 mm | 0 / 51 → 0 / 48 | — |
| mix2, model | 20.8 → 19.7 mm | 6 / 60 → 1 / 66 | 14.8 (measured only) → 6.5 mm |
| pick, true | 7.8 → 7.4 mm | 1 / 26 → 0 / 27 | 7.7 (measured only) → 5.6 mm |
| desk, true | 8.6 → 8.3 mm | 2 / 42 → 0 / 44 | 7.3 (measured only) → 5.3 mm |
| mix1, true | 13.7 → 9.6 mm | 2 / 39 → 0 / 39 | — |
| mix2, true | 17.1 → 17.3 mm | 0 / 44 → 0 / 45 | 16.3 → 17.4 mm |

The mug keeps a filled shape in every run and stays one object apart from the crayon box 3 cm away on pick. On the desk scan the bowl goes from 9.8 to 6.4 mm with model depth; the white mug there chose AdaPoinTr in both versions (7.2 mm), since its completion left seen-empty space alone. Tried and left out: cutting the completion points that fall in seen-empty space (hidden CD 0.3–0.7 mm worse: model depth marks real hidden surface as empty), turning the ICP only about the vertical axis (within 0.3 mm either way), and taking the 35th or 65th percentile radius per band (no change).

The 21-object completion bench (`ada-cases`, true partial clouds from the sim views) gives a hidden-part CD of 14.2 mm measured only and 5.1 mm completed with 8 yaws and ICP.

Kernel check: with TF32 off in the PyTorch reference, the CUDA output matches it to a max abs error of 1e-5–1e-6. On cases where coarse-score ties change the top-512 order, the outputs match once that order is forced (`ada --rank`).

## Where the completion goes

| place | uses |
|---|---|
| `view.json` | `shape` (completion points file, fit, time) and `mesh` (surface file) per object |
| `objects/O<id>_shape.ply` | the completion, 4,096 points, seen grey and filled-in sky blue |
| `objects/O<id>_mesh.ply` | the closed surface built from completion + well-seen points |
| merge rules | the shape volume (1 cm columns): `merge(shape)`, attach by footprint, `merge(halo)`, apart |
| `pam-arm objects`, `plan pick` | object centre, axis, width and top from the mesh; arm path checked against those boxes |
| point map (`scene_points`) | measured points only; the viewer hides map points inside an object's box while its surface is drawn |

## Surfaces

`pam-arm check` compares what the viewer can draw for each matched object (held objects left out, their true place is the start) with 20,000 samples of the true surface: accuracy (drawn → true, mean mm), completeness (true → drawn, mean mm) and F at 5 mm. For the mesh, area-uniform samples of its triangles. "Hidden" is the hidden-part CD above with the mesh in place of the completion points. Replays, this version:

| scene, depth | measured points | points + completion | mesh | hidden CD, completion → mesh | mesh build (median) |
|---|---|---|---|---|---|
| pick, true | 0.8 / 10.1 / 69 % | 2.6 / 4.9 / 77 % | 5.1 / 7.7 / 65 % | 7.8 → 7.4 mm | 6 ms |
| pick, model | 5.7 / 8.4 / 60 % | 6.6 / 6.5 / 58 % | 8.0 / 9.0 / 47 % | 10.9 → 10.1 mm | 10 ms |
| desk, true | 1.1 / 10.9 / 65 % | 3.4 / 5.3 / 76 % | 5.8 / 7.9 / 60 % | 8.6 → 7.6 mm | 7 ms |
| desk, model | 8.1 / 8.8 / 55 % | 9.0 / 6.4 / 55 % | 12.5 / 10.5 / 32 % | 13.1 → 12.7 mm | 11 ms |
| mix1, true | 1.2 / 14.7 / 62 % | 2.7 / 10.1 / 71 % | 4.8 / 13.5 / 59 % | 13.7 → 10.9 mm | 7 ms |
| mix1, model | 9.9 / 14.7 / 50 % | 10.3 / 11.1 / 50 % | 14.3 / 14.3 / 35 % | 20.4 → 16.7 mm | 10 ms |
| mix2, true | 5.5 / 25.9 / 49 % | 8.4 / 14.6 / 54 % | 13.8 / 18.5 / 34 % | 17.1 → 17.9 mm | 12 ms |
| mix2, model | 12.6 / 18.3 / 43 % | 13.2 / 10.9 / 43 % | 16.2 / 15.3 / 24 % | 17.3 → 16.8 mm | 12 ms |

The mesh fills the hidden side better than the completion points in seven of eight runs. As a whole surface it is less accurate than the points: it closes the mouths of mugs and bowls and wraps the noise of the completion, while the points score on the well-seen front. Found objects, extra objects, position error and completion time are the same as without the mesh.

Variants, rebuilt from the same replays' memory files (`PAM_MESHX=<key=value,…> pam-arm check …`; mean of the four scenes; accuracy / completeness / F5, hidden CD, build time):

| variant | true depth | model depth |
|---|---|---|
| completion points (reference) | 4.3 / 8.7 / 70 %, 11.8 mm | 9.8 / 8.7 / 52 %, 15.4 mm |
| cells, /40, iso 0.5 | 8.1 / 11.7 / 50 %, 10.8 mm, 6 ms | 13.8 / 12.6 / 31 %, 13.7 mm, 7 ms |
| **cells, /50, iso 0.6 (used)** | 7.3 / 11.8 / 54 %, 10.8 mm, 8 ms | 12.6 / 12.2 / 35 %, 13.6 mm, 11 ms |
| cells, /50, iso 0.8 | 7.0 / 13.5 / 52 %, 11.2 mm | 11.3 / 12.6 / 37 %, 13.7 mm |
| cells, one or two extra erosions | 7.0–7.6 / 16.5–22.4 / 28–50 % | 9.1–10.4 / 13.5–15.6 / 33–38 % |
| signed distance (Hoppe), σ = 1 cell, /40 | 10.3 / 7.2 / 52 %, 10.8 mm, 21 ms | 14.4 / 7.4 / 40 %, 14.4 mm, 30 ms |
| signed distance, /50, σ 1, blur 2 | 8.7 / 8.8 / 56 %, 11.2 mm, 13 ms | 12.8 / 9.3 / 41 %, 14.3 mm, 20 ms |
| signed distance, /60, σ 0.6, faces > 1 cell from points cut | 6.7 / 8.1 / 66 %, 10.7 mm, 45 ms | 9.8 / 8.3 / 50 %, 13.3 mm, 80 ms |
| signed distance, σ 2, radius 4 cells | 9.4 / 8.6 / 54 %, 11.7 mm | 14.2 / 9.7 / 38 %, 15.0 mm |
| signed distance, box or upright cylinder fitted when it fits within 1–1.5 cells | 7.6–8.1 / 8.2–10.1 / 56–59 % | same as without (rarely fits) |
| signed distance, measured points only, faces > 1.5 cells from points cut | 5.1 / 10.4 / 63 %, 13.3 mm | 11.2 / 8.8 / 47 %, 15.1 mm |
| signed distance, all measured points / completion only | within about 1 mm of the 6 mm rule | within about 1 mm |
| last three completions together (replay, signed distance /60) | pick 7.9, desk 7.6, mix1 11.9 mm | pick 8.8, desk 14.4, mix1 19.7 mm (one completion: 10.1, 12.5, 17.0) |

Signed distance follows the middle of the point noise, so it scores better on the whole surface, but on the screen it shows the completion's centimetre-scale lumps as dents. Cutting faces far from the points scores best and leaves the surface full of holes wherever the 4,096 completion points are sparse. The cell surface is the one the viewer draws: closed, smooth, with the box faces flat and the mug mouth open where the measured points show it, and the best hidden-part distance. Fusing the last three completions made desk and mix1 worse. Only AdaPoinTr (PCN weights) is on this machine; another completion model or fine-tuning on the sim objects was not tried.

## Pick run: the blue mug

`pam-arm --sim arm/scenes/pick.txt --depth gt --pick 0` (grab the crayon box) streamed into `ondevice` gives 46 frames from one pose. Early mug masks also cover the side of the crayon box 3 cm away. On master those detections joined the crayon box object, so the mug body became part of it: one 194 × 107 mm "box" of 572 points (365 of them blue). The gripper then carried the mug body away with the crayon box, and a 96-point strip of the mug was left behind. The completed shape arrives only after that join, so the shape rules cannot undo it.

A detection's points are now split into parts linked through 1 cm cells. A part other than the largest is cut when more than half of it lies in the coarse cells of another remembered object that hardly overlaps the largest part. The mug's spill onto the crayon box is cut, and the mug stays one object apart from the crayon box. An object broken into parts by gaps in the depth samples keeps all its parts.

## Model depth

- **Noise outside objects.** Model depth smears object edges into the space behind them. Points that another view saw through are left out of the completion input, and the empty-space check allows for 5 % depth error. On pick with model depth this takes the memory CD from 17.3 to 10.0 mm on the same stream; true-depth results stay within 0.2 mm.
- **Extra objects.** The lower part of the cereal box used to become its own object: its model-depth completion was too short, and the next detections of the lower part fell outside the shape volume. Attaching by footprint fixed that. A mug-sized patch of model-depth bleed behind the mug on pick was marked gone and then brought back by a one-frame piece found in the same place; gone objects now stay gone unless the new piece covers 30 % of their cells.
- **Side by side.** In live desk scans the pencil case and the blue mug, which touch, were detected together in more than 50 frames, shared cells and were then joined by the two-masks rule. Their colours differ (histogram cosine 0.4–0.5), so that rule now leaves them apart.
- **Shape above the object.** On mix1 the mouse was completed from points that included model-depth noise up to 6 cm above it. Cell clearing later removed the noise, but the shape was not redone because the object had not grown. A change of the point top by more than 2 cm now asks for a new completion: mix1 with model depth goes from 26.4 to 20.4 mm (measured only 23.3 mm).
- **Triceratops.** On pick with model depth it was found and then marked gone. It sits at the picture's edge in the last frames, where model depth fills the cut-off object with the depth of the desk behind it, so the free-space beams counted it as empty. The gone test now counts only cells more than 12 % inside the picture edge.
- **Mugs.** With model depth a mug's measured points reach all round it (the arm circles the desk and model depth smears the rim), and AdaPoinTr turned its handle into a wrong orientation that filled 30–55 % seen-empty space. The surface of revolution follows the measured rim instead; on pick it takes the blue mug from 10.2 mm (measured points only) to 8.6 mm, and on mix2 from 14.8 to 6.5 mm.

## Limits

- mix2 with model depth keeps two extra objects: the front wall of the flower pot, which the segmenter masks apart from its inside in most frames, and a sliver at the toaster's edge that is forgotten as a ghost and found again near the end (`docs/objects.md`).
- The surface of revolution assumes an upright round object. A lying bottle or can is not round in its footprint and keeps the AdaPoinTr completion.
