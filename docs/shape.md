# Object shape completion

Each object in the memory carries a completed shape: its measured points plus the back, bottom and hidden sides filled in by AdaPoinTr (PCN weights, about 32 M parameters). The model runs from the safetensors file through hand-written CUDA kernels in `infer/` (FP32, no TensorRT, cuBLAS or ONNX Runtime).

## Pipeline

1. **Views.** When the memory updates an object from a frame whose viewing direction differs from the views it already has, it keeps that view: camera pose, intrinsics and the frame depth shrunk to 160 × 120 (nearest depth per cell). Up to 4 views per object (`maps::SHAPE_VIEWS`).
2. **Request.** When an object's point file is rewritten, it is sent to the completion worker (`pipeline/src/shape.rs`) if it has at least 3 observations and 64 points, is not held, and has grown more than 20 % in cells or moved its top by more than 2 cm since the last request. The top rule redoes a shape that followed model-depth noise above an object, once cell clearing has removed that noise.
3. **Input clean-up.** Measured points that another stored view saw through (its depth lies beyond the point) are depth bleed from model depth and are left out of the input, unless that would remove more than half of the points.
4. **Completion** (`infer::complete`). The points are put in a canonical frame: up from gravity (forward kinematics) and the bottom on the desk. Four yaw hypotheses, spaced evenly from the main axis of the points' footprint, go through AdaPoinTr in one batch. Each output is scored on two terms: how well it fits the measured points, and how many completed points land in space a view saw as empty or below the desk. Seen-empty space starts 8 mm plus 5 % of the measured depth in front of a view's depth, which absorbs the 1–2 cm frame-to-frame error of model depth. A one-sided ICP (measured points → completion, nearest 90 %, similarity with scale 0.7–1.4) then lays the winner over the measured points. Nearest points come from a dense CSR grid.
   **Round objects.** The PCN weights were trained without mugs, bowls or pots, so on those AdaPoinTr turns the handle or the open mouth into a wrong orientation and fills space a view saw empty. When the chosen completion puts more than 5 % of its points there (`REV_VIOL`), an upright surface of revolution is built as well (`infer::complete::revolve`): a circle is fitted to the measured points' footprint (algebraic fit, points more than 2.5 robust deviations off the circle dropped, so a handle does not pull it), its radius is measured in 5 mm height bands from the desk to the top (median per band) and the profile is one straight line in height (a cylinder or truncated cone) fitted to those medians (`smooth_profile`: weighted by points per band, bands more than 2.5 robust deviations off dropped, clamped to the measured radii), so model-depth noise does not ring the side, and the side, the bottom and, when points cover the middle of the top, a lid are sampled with 16,384 points. It is used only for round point sets: radius 1.5–15 cm, median deviation under 12 % of the radius, points spread over more than a third of the circle. The two are scored the same way and the lower score wins.
5. **Keep or replace.** When the object already has a filled shape, that shape is laid over the new measured points with the same one-sided ICP and scored against the new points and views like the new completion. The new completion replaces it only when its score is more than 10 % lower (`KEEP_GAIN` in `infer::complete`); otherwise the old shape stays, re-registered (`모양 완성 #<id>: 앞 모양 둠` in the log, and no new file when the ICP left it where it was). After a put-down the old shape is the held shape moved by the grasp transform, so a few new views of the object in its new place do not replace it with a completion from those views alone. A put-down object is lowered onto the surface under it from up to 6 cm above (`SET_DOWN_DZ`, [identity.md](identity.md#moved-objects)), because the gripper pose arrives a frame or two late. Its surface is the one it had when it was grasped, moved to the placed pose; it is rebuilt when a new completion replaces the shape.
6. **Gate.** A completion that puts more than 60 % of its points into seen-empty space or below the desk is dropped. The object's shape becomes its measured points alone (`filled: false`), which still gives the merge rules a volume.
7. **Memory.** The next write round stores the shape before merging. `objects/O<id>_shape.ply` holds 4,096 points: grey where one of the object's stored views saw that surface (within 1 cm + 3 % of the measured depth), sky blue where no view saw it (back, bottom, hidden sides). Model depth smears an object's edges backwards, so its measured points fill much of its volume; the view depth, not the measured points, tells the seen surface from the filled-in one. A held object's shape is coloured by its measured points, since its views belong to the old place. `view.json` gets `shape` with `path`, `stamp`, `n`, `filled`, `fit_mm` and `ms`. A held object's shape moves with the gripper.
8. **Mesh** (`infer::mesh`, on the write thread). Whenever the shape changes the object gets a closed surface. A held object is rigid: its surface is the one it had when grasped, moved with the gripper and never rebuilt while held. The first surface comes once 300 measured points back it (`SHOW_W`, the kind evidence weight below) or the object has been seen 8 times (`MESH_SURE`: a pen shows only about 100 points), so a piece seen in one or two frames gets no surface. Until then it has no mesh file and no `mesh` in `view.json`; after a resume, and whenever a new surface cannot be built, the last one stays. Input: the completion subsampled to 4,096 points and the object's well-seen measured points (cells with enough observations); an object whose completion was dropped is meshed from its measured points.
   - *Cell solid.* The completion and the measured points within 6 mm of it (farther out is model-depth smear) go into cells of the object's longest side / 50 (2.5–8 mm). The footprint seen from above, holes filled, is laid from the bottom to the lowest point; the bottom is the desk when the lowest point is within 3 cm of it (points next to the desk are removed as desk, so the lowest point floats about 1 cm up), else the lowest point (held objects). The cells are dilated by two, the outside is flood-filled, the rest is the solid, eroded by two again.
   - *Round form.* An upright solid of revolution is fitted to the completion plus the measured points that lie within 8 mm of it seen from above (these keep a top the completion cut short): a circle through the outer 70 % of the points, fitted three times, each time leaving out points farther out than 1.12 × the median outer radius (a handle, a spout), then per height the median radius of the outer shell, smoothed into one straight line in height (`smooth_profile`, as in step 4). When the measured points number at least 64 and cover 10 of 16 bearings, circle and radii use them alone, because the completion of a model-depth mug lies 8–9 mm to one side of its measured points. The top is the higher of the 98th height percentile of the completion and of the measured points. An open top is found when more than 60 % of the cells 8 mm inside the wall have their highest point (measured points where there are any, else completion; none = desk) at least 15 mm or 20 % of the height below the top, or when the median height of the measured points 8 mm inside the wall is that far below the top (the completion filled the inside of a model-depth mug whose measured points reach down into it; the floor is then that median), and the wall band is high (within half that drop of the top) in at least five of eight directions around the centre, so a box whose front face was seen higher than its completed back is not opened (a handle or a noisy rim may leave out a few directions); the cavity floor is their median and the wall the 75th percentile of how far the points near the rim lie inside the outer surface (5–7 mm). The revolution is used when it has an open top, is round (its outer radius varies by at most 6 % around the axis, `ROUND_DEV`: standard deviation ÷ mean of the 80th percentile per bearing, 1 cm above the desk, at least 12 of 16 bearings; on the desk scans mugs, bowl and tape measure 0.012–0.05, the cereal box, pencil case, crayon box and mouse 0.07–0.14) and at least 40 % of the points lie within 4 mm of it; every other object keeps the cell surface. Each object chooses its kind once (`infer::mesh::Hist`): the rule is applied to the point share, open-top flag and roundness averaged over its meshes, each weighted by its number of measured points and the earlier ones halved at every new mesh; a revolution chosen when that weight is at least 2,000 points (`LOCK_W`) is final. From then on it is refitted at each new shape and the new fit is used only when more measured points lie within 4 mm of it than of the previous fit, so a completion that turned out wrong once does not reshape a cup. A handle or spout is joined to a revolution from the measured points alone: they are put into cells of the same size, closed and filled like the cell solid, and a connected part more than two cells outside the revolution is joined when it spans at most 60° around the axis and reaches 0.5–1.2 times the radius out from the wall (`OG_ARC`, `OG_REACH`). Wide, shallow parts wrapped round the wall are model-depth smear or a merged neighbouring piece, and parts farther out belong to a neighbour; the completion's own bulges, where AdaPoinTr filled a mug wrongly, are never joined.
   - *Surface.* A revolution is contoured with dual contouring (each cell's vertex minimises the distance to the planes of its edge crossings), so rims stay sharp; the cells are the object's cell size, at most half the wall when the top is open. Otherwise the open top is carved from the cell solid with the same test, the rim high in six of eight directions (the cells inside the wall whose highest point is low, cleaned by one cell of closing and opening, the largest patch with its islands, emptied above the median floor or all the way down where most have no points; the wall band around it is filled from the desk to the rim height, the 90th percentile of the column tops, and everything one cell above the rim is emptied, so a model-depth mug with sparse wall points keeps a closed wall and a level rim), the solid is blurred twice (1-2-1 per axis), the 0.6 level is extracted with surface nets and smoothed with four Taubin steps, which do not shrink it. The cell surface also serves boxes: against an upright box fitted to the same points it lies as close to the true mesh on 17 simulated objects (12.0 mm mean) and closer to the seen points on 22 real ones (median 1.75 instead of 2.6 mm: tubes, razors, papers); a large cereal box alone loses, 12.3 → 14.2 mm.
   - Vertices where faces meet at more than 40° are split per face, so the viewer's vertex normals keep edges sharp. Each vertex takes the distance-weighted colour of the measured points within 8 mm; where there are none (back, bottom), it takes the object's mean colour mixed half with grey. `objects/O<id>_mesh.ply` (binary, vertex xyz + rgb, triangles) and `view.json` `mesh` with `path`, `stamp` and `filled`.
9. **Viewer.** Objects are drawn as their measured points. "Completed shape" draws the completion points see-through (opacity 0.6), and the sky-blue filled-in points a second time after the finished frame, through the map and the measured front face; an arm run opens with it off. The mesh is used by the planner (`pam-arm objects`, `plan pick`, `drive`) and the benchmarks.
10. **Planner.** `pam-arm objects` and `plan pick` measure each object (centre, main axis, width, top) from its mesh vertices when it has a mesh, else from its measured points (`shape_from`). The arm path is checked against those boxes.

Replay runs (`det`) wait for pending completions at each write round, so results do not depend on GPU load.

## Stability

Shapes are rebuilt as observations arrive, so each object's surface goes through several versions during a scan. The write thread logs every version as `메시 #<id> 판 <n>: <kind> · 앞 판과 <d> mm · 종류 바뀜 <k>`: the kind (revolution, cells), the mean symmetric distance between this surface and the previous one (2,000 area-uniform samples each) and the number of kind changes so far. The comparison is made in the object's own frame, so a move does not count.

Replays of the `mesh_*` recordings (`ondevice --stream data/sim/mesh_<scene>/{model,gt}.mmf --stream-rate 0 … --no-drop`, deterministic), the matched objects of all four scenes (pick, desk, mix1, mix2) together, measured 2026-12-18:

| | model depth | true depth |
|---|---|---|
| kind changes | 12 | 13 |
| summed change between versions | 1,044 mm | 710 mm |
| mesh accuracy / completeness / F5 | 10.14 mm / 13.32 mm / 40.0 % | 7.45 mm / 9.23 mm / 56.3 % |
| hidden CD (mesh) | 12.61 mm | 10.04 mm |
| size error | 20.2 mm | 15.5 mm |

Most of the change is real: an object seen from a new side or merged with another piece grows by 1–2 cm.

## Numbers

`pam-arm scan arm/scenes/<scene>.txt`, sim. The hidden-part CD is computed on matched objects. The hidden part is the true mesh surface (20,000 area-uniform samples) more than 6 mm from every measured point. The measured-only value is the mean distance from those samples to the measured points. The completed value is the mean of two distances: hidden samples to measured ∪ completed points, and completed points more than 5 mm from the measured points to the true surface. `pam-arm check` prints both per object.

Replays of the same recorded streams (`ondevice --stream <scene>/{gt,model}.mmf`, deterministic: the replay waits for each completion), measured 2026-12-17. "Memory" is the completed shape where an object has one and the measured points otherwise.

| scene, depth | found | extra | xy error | hidden CD, measured only | hidden CD, memory | completion (median) | dropped |
|---|---|---|---|---|---|---|---|
| pick, true | 5 / 5 | 0 | 9 mm | 18.1 mm | 7.4 mm | 30 ms | 0 / 27 |
| pick, model | 5 / 5 | 0 | 9 mm | 16.3 mm | 9.6 mm | 34 ms | 0 / 38 |
| desk, true | 10 / 10 | 0 | 10 mm | 18.5 mm | 8.3 mm | 29 ms | 0 / 44 |
| desk, model | 10 / 10 | 0 | 12 mm | 18.2 mm | 12.3 mm | 30 ms | 0 / 63 |
| mix1, true | 8 / 8 | 0 | 17 mm | 23.7 mm | 9.6 mm | 31 ms | 0 / 39 |
| mix1, model | 8 / 8 | 0 | 24 mm | 27.7 mm | 14.6 mm | 33 ms | 0 / 48 |
| mix2, true | 6 / 7 | 1 | 37 mm | 36.2 mm | 17.3 mm | 49 ms | 0 / 45 |
| mix2, model | 7 / 7 | 2 | 34 mm | 34.9 mm | 19.7 mm | 32 ms | 1 / 66 |

Completion time is the median per request on an RTX 5070 Ti shared with other jobs (4 hypotheses, ICP, scoring, the surface of revolution when it is built), one replay at a time. The batch of 4 alone takes about 23 ms. Found and extra objects of the present segmenter are in [gate.md](gate.md).

The 21-object completion bench (`ada-cases`, true partial clouds from the sim views) gives a hidden-part CD of 14.2 mm measured only and 5.1 mm completed with 8 yaws and ICP.

Kernel check: with TF32 off in the PyTorch reference, the CUDA output matches it to a max abs error of 1e-5–1e-6. On cases where coarse-score ties change the top-512 order, the outputs match once that order is forced (`ada --rank`).

## Round walls from the measured points

A roll of tape has a wall of a few millimetres. On the map of the real desk its measured points (one mean per 6 mm cell, 230 to 630 points per roll) lie in one narrow round band from the desk up to 10 mm below the rim, 2.7 mm wide (10th to 90th percentile); at the rim depth pixels smear across the edge. `infer::mesh::ring` looks for that band: a cone frustum through the measured points by robust least squares from ten starts, keeping the one with the most points close to it. It counts when at least half of the points are within 6 mm (62 % for a slanted wall), at least 9 of 16 bearings have wall points, also in the upper third, the circle is not wider than 1.1 times the points, and the radius varies by at most 6 % around the axis. Then

- centre, radius and height come from the band, and the sides are upright unless the radius changes by more than 4 mm from bottom to top;
- the wall is the 10th to 90th percentile width of the side points, 2 to 7 mm. A roll lower than 35 mm shows mostly its top: when the points on it run over at least 14 mm without a gap, that is the wall;
- the vessel is open when fewer than 30 % of the 6 mm cells inside the wall have a point near the height of the rim: the camera looks down and would have seen a lid. When lower points cover at least 15 % of the cells there is a floor, at their 20th height percentile (nothing can be seen below a floor), else the hole goes through.

Without such a band the shape is built as described above.

What makes the walls thick, each cause measured on the white roll (gripper ticks 1355 to 1357, 1333 when empty, and 0.12 mm per tick give about 2.7 mm; an estimate):

| cause | wall on the map |
|---|---|
| the roundness test needs five points in 12 of 16 bearings, more than these sparse maps have, so rolls became cell surfaces, whose wall band is 8 mm wide | 8.3 to 14 mm |
| the completion fills the hole | 32 mm, or a solid disc |
| the wall of a revolution is at least 5 mm | 5.0 mm |
| points stacked a few millimetres apart after the object was moved | 5.4 and 7.0 mm with the ring, still there |
| the convex pieces for the physics may cover 4 mm of empty space (`PIECE_TOL`) | a 4.1 mm wall acts as 6.0 mm (median), as 4.5 mm with a tolerance of 2 mm (21 pieces instead of 14) |

Rebuilt from the points of 44 maps of the real desk (2026-12-24 and 25), without → with the ring: 37 tall (white) rolls, wall quartiles 5.0 / 6.3 / 8.5 → 5.4 / 6.7 / 7.0 mm, at most 4.5 mm in 0 → 6, hole diameter 72 → 77 mm; 24 low (yellow) rolls, 5.6 / 8.5 / 73.1 → 2.5 / 5.3 / 11.7 mm, at most 4.5 mm in 0 → 10, hole filled in 11 → 5.

Against the true objects (gate scans `desk`, `clutter`, `mix1`, `mix2` with true depth, meshes rebuilt from the same folders, 30 matched objects, `pam-arm check`), without → with: mesh accuracy 7.65 → 7.20 mm, completeness 8.20 → 7.97 mm, F at 5 mm 58.3 → 62.9 %, hidden-part CD 9.21 → 8.87 mm, size error 16.2 → 15.6 mm. Mugs, bowl and flower pot have walls of 4.9 to 6.1 mm (true 5.4 to 7.0) and holes 1 to 11 mm narrower than the true ones instead of 6 to 25 mm off. The 3M roll (true wall 16.9 mm) gets 5.6, 12 and 20 mm. With model depth (`desk`, 8 objects) the points do not form a band and nothing changes.

`mesh-gauge <memory folder>... [--rebuild] [--write]` measures the wall (inward from the side faces to the next face, median), the largest enclosed hole at half height and the size of every mesh; `--rebuild` measures what the current code builds from the folder's points, `--write` puts it into the folder. `pam-arm check` gives the same numbers for the memory and the true object (`wall_mesh_mm`, `wall_true_mm`, `hole_mesh_mm`, `hole_true_mm`).

## Where the completion goes

| place | uses |
|---|---|
| `view.json` | `shape` (completion points file, fit, time) and `mesh` (surface file) per object |
| `objects/O<id>_shape.ply` | the completion, 4,096 points, seen grey and filled-in sky blue |
| `objects/O<id>_mesh.ply` | the closed surface built from completion + well-seen points |
| merging | the shape volume: 1 cm cells, each column filled from its lowest to its highest point ([identity.md](identity.md#association-and-merge-mapsrs), completed volume) |
| `pam-arm objects`, `plan pick` | object centre, axis, width and top from the mesh; arm path checked against those boxes |

## Surfaces

`pam-arm check` compares what the viewer can draw for each matched object (held objects left out, their true place is the start) with 20,000 samples of the true surface: accuracy (drawn → true, mean mm), completeness (true → drawn, mean mm) and F at 5 mm. For the mesh, area-uniform samples of its triangles. "Hidden" is the hidden-part CD above with the mesh in place of the completion points. "Size" is the mean error of the mesh's long side, short side and height against the true object's (1–99 % extents along the main horizontal axis, height from the desk; objects standing on the desk; `dims_mesh_mm` and `dims_true_mm` per object in `check.json`). Live scans (`pam-arm scan arm/scenes/<scene>.txt`) of 2026-12-17:

| scene, depth | mesh accuracy / completeness / F5 | hidden CD | size |
|---|---|---|---|
| pick, model | 8.3 / 8.7 / 52 % | 9.8 mm | 16 mm |
| desk, model | 9.4 / 10.8 / 38 % | 11.6 mm | 14 mm |
| mix1, model | 12.2 / 14.9 / 38 % | 13.8 mm | 26 mm |
| mix2, model | 12.8 / 20.3 / 30 % | 18.3 mm | 25 mm |
| pick, true | 5.0 / 5.2 / 71 % | 7.0 mm | 9 mm |
| desk, true | 6.6 / 8.2 / 57 % | 8.4 mm | 12 mm |
| mix1, true | 5.7 / 11.8 / 59 % | 10.3 mm | 17 mm |
| mix2, true | 13.0 / 12.9 / 33 % | 14.1 mm | 26 mm |

The sizes `pam-arm objects` reads from the meshes (3–97 % of the vertices) are off from the true objects by 19.1 mm on average with model depth and 15.2 mm with true depth. The largest size errors are memory errors the surface cannot fix: on mix1 and mix2 the pan, the flower pot and the teapot are held as partial objects, and the far half of the cereal box is never seen (the completion makes it 31–45 mm thick, the box is 55 mm).

Round open vessels (2026-12-19). Over the 16 gate memories (`arm/gate.sh`, `check.json` `hidden_cd_mesh_mm`) the hidden CD of the meshes is 10.06 mm with true depth and 11.37 mm with model depth. On the pour sweep with model depth both mugs become revolutions with an open top, the white one with its handle (roundness 0.048 and 0.016). Both sit 8–9 mm toward −x of the true ones (white 332 against 340 mm, blue 242 against 251 mm): the mesh is built from the cells several views supported, and the far side of each mug is seen in fewer views (all measured points put the centres 1–2 mm from the truth). `draft` pours from these memories (white mug → blue mug, `pour.txt` and two layouts with both mugs moved 1.5–2.5 cm and turned): 600/600, 574/600 and 600/600, spilled 0 each.

The fit takes about 10 ms on the write thread, dual contouring is spread over up to 8 threads (300,000 cells at most), the median is about 20 ms per object and the slowest about 45 ms.

## Limits

- mix2 with model depth keeps the front wall of the flower pot as an extra object: the segmenter masks it apart from the inside in most frames.
- The surface of revolution assumes an upright round object. A lying bottle or can is not round in its footprint and keeps the AdaPoinTr completion.
