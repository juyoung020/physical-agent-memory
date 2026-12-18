# Object shape completion

Each object in the memory carries a completed shape: its measured points plus the back, bottom and hidden sides filled in by AdaPoinTr (PCN weights, about 32 M parameters). The model runs from the safetensors file through hand-written CUDA kernels in `infer/` (FP32, no TensorRT, cuBLAS or ONNX Runtime).

## Pipeline

1. **Views.** When the memory updates an object from a frame whose viewing direction differs from the views it already has, it keeps that view: camera pose, intrinsics and the frame depth shrunk to 64 × 48 (nearest depth per cell). Up to 4 views per object (`maps::SHAPE_VIEWS`).
2. **Request.** When an object's point file is rewritten, it is sent to the completion worker (`pipeline/src/shape.rs`) if it has at least 3 observations and 64 points, is not held, and has grown more than 20 % in cells or moved its top by more than 2 cm since the last request. The top rule redoes shapes that followed model-depth noise floating above an object once cell clearing has removed that noise.
3. **Input clean-up.** Measured points that another stored view saw through (its depth lies beyond the point) are depth bleed from model depth and are left out of the input, unless that would remove more than half of the points.
4. **Completion** (`infer::complete`). The points are put in a canonical frame: up from gravity (forward kinematics) and the bottom on the desk. Four yaw hypotheses, spaced evenly from the main axis of the points' footprint, go through AdaPoinTr in one batch. Each output is scored on two terms: how well it fits the measured points, and how many completed points land in space a view saw as empty or below the desk. Seen-empty space starts 8 mm plus 5 % of the measured depth in front of a view's depth, which absorbs the 1–2 cm frame-to-frame error of model depth. A one-sided ICP (measured points → completion, nearest 90 %, similarity with scale 0.7–1.4) then lays the winner over the measured points. Nearest points come from a dense CSR grid.
   **Round objects.** The PCN weights were trained without mugs, bowls or pots, so on those AdaPoinTr turns the handle or the open mouth into a wrong orientation and fills space a view saw empty. When the chosen completion puts more than 5 % of its points there (`REV_VIOL`), an upright surface of revolution is built as well (`infer::complete::revolve`): a circle is fitted to the measured points' footprint (algebraic fit, points more than 2.5 robust deviations off the circle dropped, so a handle does not pull it), its radius is measured in 5 mm height bands from the desk to the top, and the side, the bottom and, when points cover the middle of the top, a lid are sampled with 16,384 points. It is used only for round point sets: radius 1.5–15 cm, median deviation under 12 % of the radius, points spread over more than a third of the circle. The two are scored the same way and the lower score wins.
5. **Keep or replace.** When the object already has a filled shape, that shape is laid over the new measured points with the same one-sided ICP and scored against the new points and views like the new completion. The new completion replaces it only when its score is more than 10 % lower (`KEEP_GAIN` in `infer::complete`); otherwise the old shape stays, re-registered (`모양 완성 #<id>: 앞 모양 둠` in the log, and no new file when the ICP left it where it was). After a put-down the old shape is the held shape moved by the grasp transform, so a few new views of the object in its new place do not replace it with a completion from those views alone. Its surface stays the last held surface, which is already at the placed pose; it is rebuilt when a new completion replaces the shape.
6. **Gate.** A completion that puts more than 60 % of its points into seen-empty space or below the desk is dropped. The object's shape becomes its measured points alone (`filled: false`), which still gives the merge rules a volume.
7. **Memory.** The next write round stores the shape before merging. `objects/O<id>_shape.ply` holds 4,096 points: grey where one of the object's stored views saw that surface (within 1 cm + 3 % of the measured depth), sky blue where no view saw it (back, bottom, hidden sides). Model depth smears an object's edges backwards, so its measured points fill much of its volume; the view depth, not the measured points, tells the seen surface from the filled-in one. A held object's shape is coloured by its measured points, since its views belong to the old place. `view.json` gets `shape` with `path`, `stamp`, `n`, `filled`, `fit_mm` and `ms`. A held object's shape moves with the gripper.
8. **Mesh** (`infer::mesh`, on the write thread). Whenever the shape changes, and when a held object's points are rewritten, the object gets a closed surface. Input: the completion subsampled to 4,096 points and the object's well-seen measured points (cells with enough observations); an object whose completion was dropped is meshed from its measured points.
   - *Cell solid.* The completion and the measured points within 6 mm of it (farther out is model-depth smear) go into cells of the object's longest side / 50 (2.5–8 mm). The footprint seen from above, holes filled, is laid from the bottom to the lowest point; the bottom is the desk when the lowest point is within 3 cm of it (points next to the desk are removed as desk, so the lowest point floats about 1 cm up), else the lowest point (held objects). The cells are dilated by two, the outside is flood-filled, the rest is the solid, eroded by two again.
   - *Shape fit.* An upright box and an upright solid of revolution are fitted to the completion plus the measured points that lie within 8 mm of it seen from above (these keep a top the completion cut short). Box: the yaw with the most points within 4 mm of the box from 1 %–99 % extents, then each side and the top move to the 70th outward percentile of the points closest to it (the middle of the noise band, slightly outward so completion points inside the box do not pull it in). Revolution: a circle through the outer 70 % of the points, then per height the median radius of the outer shell. The top is the higher of the 98th height percentile of the completion and of the measured points. An open top is found when more than 60 % of the cells 8 mm inside the wall have their highest point (measured points where there are any, else completion; none = desk) at least 15 mm or 20 % of the height below the top, and the wall band is high (within half that drop of the top) in at least five of eight directions around the centre, so a box whose front face was seen higher than its completed back is not opened (a handle or a noisy rim may leave out a few directions); the cavity floor is their median and the wall the 90th percentile inward distance of the points near the rim (at least 5 mm). A box is used when at least 50 % of the points lie within 4 mm of it and 1.6 times as many as for the revolution; a revolution when it has an open top, at least 40 % and 1.1 times the box. Each object keeps its choice from one mesh to the next (`infer::mesh::Hist`): the rule is applied to the box share, revolution share and open-top flag averaged over its meshes, each weighted by its number of measured points and the earlier ones halved at every new mesh; the previous kind stays while it passes a loose threshold (share 0.05 lower, ratio divided by 1.1) and no other kind passes a strict one (share 0.05 higher, ratio times 1.1); a box or revolution that this mesh's own points do not support at the loose threshold gives way to this mesh's own choice. A handle or spout is joined to a revolution from the measured points alone: they are put into cells of the same size, closed and filled like the cell solid, and a connected part more than two cells outside the revolution is joined when it spans at most 60° around the axis and reaches 0.5–1.2 times the radius out from the wall (`OG_ARC`, `OG_REACH`). Wide, shallow parts wrapped round the wall are model-depth smear or a merged neighbouring piece, and parts farther out belong to a neighbour; the completion's own bulges, where AdaPoinTr filled a mug wrongly, are never joined.
   - *Surface.* A fitted shape is contoured with dual contouring (each cell's vertex minimises the distance to the planes of its edge crossings), so box edges and rims stay sharp; the cells are the object's cell size, at most half the wall when the top is open. Otherwise the open top is carved from the cell solid with the same test, the rim high in six of eight directions (the cells inside the wall whose highest point is low, cleaned by one cell of closing and opening, the largest patch with its islands, emptied above the median floor or all the way down where most have no points), the solid is blurred twice (1-2-1 per axis), the 0.6 level is extracted with surface nets and smoothed with four Taubin steps, which do not shrink it.
   - Vertices where faces meet at more than 40° are split per face, so the viewer's vertex normals keep edges sharp. Each vertex takes the distance-weighted colour of the measured points within 8 mm; where there are none (back, bottom), it takes the object's mean colour mixed half with grey. `objects/O<id>_mesh.ply` (binary, vertex xyz + rgb, triangles) and `view.json` `mesh` with `path`, `stamp` and `filled`.
9. **Viewer.** "Object surfaces" (on by default) draws each object's mesh, lit by a fixed light from above-front plus a camera light. The object's measured points, its completed-shape points and the map points inside its box are hidden; "Points under surfaces" draws them again. A held object's mesh moves with the gripper like its points, and a gone object's mesh is see-through. With surfaces off, "Completed shape" draws the completion points see-through (opacity 0.6), and the sky-blue filled-in points a second time after the finished frame, through the map and the measured front face.
10. **Planner.** `pam-arm objects` and `plan pick` measure each object (centre, main axis, width, top) from its mesh vertices when it has a mesh, else from its measured points (`shape_from`). The arm path is checked against those boxes.

Replay runs (`det`) wait for pending completions at each write round, so results do not depend on GPU load.

## Stability

Shapes are rebuilt as observations arrive, so each object's surface goes through several versions during a scan. The write thread logs every version as `메시 #<id> 판 <n>: <kind> · 앞 판과 <d> mm · 종류 바뀜 <k>`: the kind (box, revolution, cells), the mean symmetric distance between this surface and the previous one (2,000 area-uniform samples each) and the number of kind changes so far. A held object's surface is compared in its frame at the grasp; after a put-down the previous surface is moved by the grasp transform first, so the move itself does not count.

Replays of the `mesh_*` recordings (`ondevice --stream data/sim/mesh_<scene>/{model,gt}.mmf --stream-rate 0 … --no-drop`, deterministic), matched objects only, all four scenes (pick, desk, mix1, mix2) together; previous version → this version:

| | model depth | true depth |
|---|---|---|
| kind changes | 29 → 13 | 30 → 20 |
| surface versions | 173 → 156 | 136 → 124 |
| summed change between versions | 1,269 → 1,074 mm | 976 → 891 mm |
| hidden CD (mesh) | 12.98 → 12.75 mm | 9.85 → 10.00 mm |
| F5 (mesh) | 38.5 → 40.0 % | 56.5 → 55.8 % |
| size error | 20.5 → 19.9 mm | 15.6 → 15.5 mm |

In the second half of each run (after most objects have been seen from several sides) the kind changes go from 27 to 11 and the summed change from 999 to 825 mm. Most of the remaining change is real: an object seen from a new side or merged with another piece grows by 1–2 cm. On the pour run (`pam-arm drive arm/scenes/pour.txt --run arm/drive/pour_water.json`, sweep and program streamed into one deterministic replay) the white mug changes kind once (cells → revolution on its second surface) instead of three times (cells → revolution → cells → revolution), and is a revolution while it is carried and after it is set down, where it keeps the held surface unchanged.

On true depth the two mugs on the desk scan lose: the blue mug keeps the cell surface its first completion gave (hidden CD 4.6 → 6.9 mm) and the white mug keeps an AdaPoinTr shape that fits its points better than the next completion but a later one would have turned into a revolution (6.4 → 8.3 mm). With model depth the blue mug on desk goes from 9.8 to 4.2 mm and on mix2 from 7.1 to 5.8 mm. Tried and left out: the same thresholds on each mesh's own shares without averaging (kind changes 59 → 32, true-depth F5 56.5 → 53.8 %: mugs whose first surface was cells stayed cells), choosing the kind afresh only when the points grew by 30 % or the completion moved by more than 4 mm (44–52 changes), letting cells switch to a box or revolution on the plain rule (44 changes), comparing with the old shape only while the points have grown less than 1.5 or 1.2 times (no gain), and always building the surface of revolution next to AdaPoinTr (no change).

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
| point map (`scene_points`) | measured points only; the viewer hides map points inside an object's box (from 1.5 cm above its bottom) while its surface is drawn, so the desk under the object stays |

## Surfaces

`pam-arm check` compares what the viewer can draw for each matched object (held objects left out, their true place is the start) with 20,000 samples of the true surface: accuracy (drawn → true, mean mm), completeness (true → drawn, mean mm) and F at 5 mm. For the mesh, area-uniform samples of its triangles. "Hidden" is the hidden-part CD above with the mesh in place of the completion points. "Size" is the mean error of the mesh's long side, short side and height against the true object's (1–99 % extents along the main horizontal axis, height from the desk; objects standing on the desk; `dims_mesh_mm` and `dims_true_mm` per object in `check.json`). Full scans (`pam-arm scan arm/scenes/<scene>.txt`, live), the previous cell-only surface on its scans → this version:

| scene, depth | mesh accuracy / completeness / F5 | hidden CD | size |
|---|---|---|---|
| pick, model | 8.4 / 9.1 / 45 % → 8.3 / 8.7 / 52 % | 9.7 → 9.8 mm | 15 → 16 mm |
| desk, model | 9.3 / 11.3 / 36 % → 9.4 / 10.8 / 38 % | 12.0 → 11.6 mm | 14 → 14 mm |
| mix1, model | 12.1 / 15.9 / 37 % → 12.2 / 14.9 / 38 % | 14.7 → 13.8 mm | 25 → 26 mm |
| mix2, model | 12.0 / 22.2 / 25 % → 12.8 / 20.3 / 30 % | 19.5 → 18.3 mm | 27 → 25 mm |
| pick, true | 4.8 / 8.0 / 63 % → 5.0 / 5.2 / 71 % | 7.2 → 7.0 mm | 9 → 9 mm |
| desk, true | 5.9 / 7.6 / 60 % → 6.6 / 8.2 / 57 % | 7.8 → 8.4 mm | 13 → 12 mm |
| mix1, true | 5.4 / 11.5 / 61 % → 5.7 / 11.8 / 59 % | 9.9 → 10.3 mm | 18 → 17 mm |
| mix2, true | 13.2 / 18.3 / 33 % → 13.0 / 12.9 / 33 % | 17.7 → 14.1 mm | 31 → 26 mm |

The sizes `pam-arm objects` reads from the meshes (3–97 % of the vertices) are off from the true objects by 19.1 mm on average with model depth and 15.2 mm with true depth, against 19.7 and 16.9 mm before. The largest size errors are memory errors the surface cannot fix: on mix1 and mix2 the pan, the flower pot and the teapot are held as partial objects, and the far half of the cereal box is never seen (the completion makes it 31–45 mm thick, the box is 55 mm).

Variants, rebuilt from the same memory files (`PAM_MESHX=<key=value,…> pam-arm check …`; mean of the four scenes; accuracy / completeness / F5, hidden CD, size, build time median):

| variant | model depth | true depth |
|---|---|---|
| cells, /50, iso 0.6 (previous) | 10.4 / 14.5 / 37 %, 13.6 mm, 19.9 mm, 13 ms | 7.3 / 11.1 / 55 %, 10.6 mm, 16.8 mm, 9 ms |
| height columns: footprint × top height per column, dual contoured | 12.3 / 13.3 / 29 %, 13.4 mm, 19.6 mm, 24 ms | 9.0 / 9.4 / 53 %, 10.5 mm, 14.6 mm, 18 ms |
| box fitted to the cell solid's footprint, always | 16.4 / 14.5 / 21 %, 15.3 mm, 22.6 mm | 13.6 / 10.8 / 34 %, 12.2 mm, 17.6 mm |
| box fitted to the points, always (`kind=1`) | 11.7 / 15.0 / 36 %, 14.6 mm, 25.5 mm | 11.1 / 11.4 / 47 %, 12.5 mm, 18.3 mm |
| revolution fitted to the points, always (`kind=2`) | 14.1 / 11.5 / 33 %, 13.2 mm, 24.7 mm | 15.2 / 9.3 / 42 %, 13.1 mm, 25.4 mm |
| cells with the open top carved, no fitted shape (`kind=3`) | 10.5 / 14.0 / 38 %, 13.4 mm, 20.0 mm | 7.8 / 12.0 / 53 %, 11.0 mm, 16.4 mm |
| shapes fitted to the completion only | 10.4 / 13.2 / 40 %, 12.9 mm, 20.0 mm | 7.6 / 10.2 / 55 %, 10.1 mm, 15.7 mm |
| the same without the rim test | 10.1 / 11.8 / 41 %, 12.0 mm, 18.3 mm | 8.1 / 9.8 / 56 %, 10.7 mm, 14.9 mm |
| **shapes fitted to completion + nearby measured points, chosen per object, rim test (used)** | 10.4 / 13.4 / 40 %, 13.1 mm, 19.5 mm, 23 ms | 7.5 / 9.2 / 55 %, 9.8 mm, 15.6 mm, 18 ms |

Picking per object the best of box, revolution and carved cells by F5 (knowing the truth) would give 42 % and 60 %; the point-share rule above gets 40 % and 55 %. Without the rim test the model-depth scores are about a point higher, because the half pots and pans held on mix1 and mix2 are opened too, but the cereal box's top is carved into fingers where its completion stops below the seen front face. Thresholds were set by searching box share 0.45–0.7, box ratio 1.2–2, revolution share 0.3–0.6 and ratio 1–1.4 over all 57 object-scans; A box share of 0.5 and 0.55 give the same F5; 0.5 also boxes the cereal box on mix2 with model depth (size error 36 → 19 mm). Height columns give vertical walls but carry the model-depth noise of every column into the top. A box fitted to the cell solid is as wide as the dilated cells. Fitted alone, boxes and revolutions lose on objects of other shapes; chosen, a box replaces the lumpy surface of the crayon box (F5 82 → 94 %, size error 7 → 4 mm on pick with model depth) and the cereal box, and a revolution opens the bowl and the mugs (desk bowl, true depth: 160 × 160 × 67 mm against 165 × 163 × 69 mm, cavity open). Signed-distance surfaces (Hoppe) and cutting faces far from the points were compared with the cell surface before: they score within about 1 mm of it on the whole surface and leave dents or holes on the screen.

Handles from the measured points. Joining every part of the cell solid that stuck out of a revolution by 3 % of its cells joined the completion's bulges and model-depth smear too, so both mugs on the pour run were lumpy, ribbed blobs. Joining only handle-shaped parts of the measured points: the same nine memories (the four `mesh_*` scenes with model and true depth, and the pour sweep), meshes rebuilt with `PAM_MESHX= pam-arm check`, go from accuracy / completeness / F5 / size 9.93 / 13.30 / 40.7 % / 19.5 mm to 9.75 / 13.21 / 41.6 % / 19.8 mm with model depth and from 8.11 / 9.43 / 57.1 % / 15.1 mm to 7.95 / 9.44 / 57.3 % / 15.2 mm with true depth; the white mug of the pour sweep from 6.7 mm accuracy and 57 % F5 to 4.4 mm and 70 %. In the live pour run (`pam-arm drive arm/scenes/pour.txt --run arm/drive/pour_water.json --view <port>`) the blue mug ends at 6.7 mm accuracy against 9.6 mm (126 × 120 × 94 mm against 150 × 128 × 95 mm, true 159 × 124 × 94 mm with its handle), and the set-down white mug is a cup with its handle, 133 × 105 × 124 mm against a 141 × 105 × 128 mm blob (true 133 × 97 × 104 mm).

The mesh is built on the write thread: the fit takes about 10 ms, dual contouring is spread over up to 8 threads (300,000 cells at most), the median is about 20 ms per object and the slowest about 45 ms.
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
