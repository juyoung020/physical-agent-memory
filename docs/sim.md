# Simulation

Desk scene for testing the memory without the real arm. `pam-arm --sim` renders the wrist camera along a sweep and sends the same scene stream (MMF1) as the real arm, so `ondevice` (object memory and viewer) runs unchanged.

## Scene

`arm/scenes/desk.txt`:

```text
assets <dir>                   folder with the object folders (relative to the scene file)
q <6 joints, rad>              start pose (sweep seed)
mesh <folder> x y yaw [scale]  object: bottom on the desk, centred at x y (m), turned about z (rad)
path grid | ring               sweep (default grid)
```

| Scene | Objects | Sweep |
|---|---|---|
| `arm/scenes/desk.txt` | 10 small objects (mugs, bowl, cereal box, toys, mouse, tape, pencil case, crayons) in front of the arm | `grid` |
| `arm/scenes/ring.txt` | 10 objects around the arm, including large ones: a 4-slice toaster (29 × 32 × 19 cm), a 32 cm cast-iron pan, a 25 cm flower pot, a teapot, a shoe and a backpack | `ring` |

The objects are Google Scanned Objects (CC BY 4.0) in `data/sim/gso/<name>/` (`meshes/model.obj` and `materials/textures/texture.png`).
Download one with:

```
curl -L -o <name>.zip https://fuel.gazebosim.org/1.0/GoogleResearch/models/<name>.zip
```

The arm meshes and the wrist camera come from `~/skillarm/models/so101/so101_task_robot.xml` and its `assets/` STL files.

## Rendering

- CPU rasteriser with a z-buffer and perspective-correct textures, 640 × 480.
- Camera pose and intrinsics come from `kin`: FK of the joint values and the MJCF wrist camera (fovy 39.7°).
- The desk is a wood-grain plane at z = −0.015 m.
- The gripper jaws are drawn from the arm meshes, so they show in the lower part of each photo.
- `grid` sweep: the camera looks at a 4 × 8 grid of desk points (x 0.22–0.52 m, y −0.35–0.35 m) in a zigzag, about 0.2 m above the desk. `view_ik` gives each view and 8 steps join each pair, 168 frames in total.
- `ring` sweep: one full turn of the shoulder pan from −105° to +105° (15° apart) on three circles around the base (radius 0.18, 0.28 and 0.38 m), circle by circle in a zigzag. The camera stands 0.26–0.34 m above the desk point and 0.06–0.14 m back towards the base (`view_ik_at`), above objects up to about 0.22 m tall. 6 steps join each pair, 150 frames on `ring.txt`.
- Ground-truth depth is the optical-axis distance in mm.

## Depth providers (`--depth`)

| Provider | Depth sent |
|---|---|
| `gt` | Ground-truth depth from the renderer. Simulation only. |
| `metric3d:<onnx>` | Metric3D v2 ViT-S (`models/metric3d/vit-small.onnx`, ONNX Runtime with DirectML), rescaled per frame to the desk plane. This is the path the real arm uses. |
| `none` | No depth. |

Metric3D predicts depth for a 1000 px focal length. The provider multiplies it by the network-input focal length / 1000.

At wrist-camera range (0.1–0.4 m) the model still reads about 1.75× too far, and the factor drifts between 0.45 and 0.72 from frame to frame. Each frame is therefore rescaled to the desk plane known from FK (`depth::plane_scale`):

1. For every pixel, take the ratio of the ray's distance to the plane z = −0.015 over the model depth.
2. Take the median of those ratios.
3. Re-take the median twice, keeping only the pixels within 5 % of the plane.

With a model provider, `--sim` compares every frame against the ground truth. It prints the result and writes `depth_eval.json` into `--sim-save`. Pixels are split by their true height (desk below 5 mm, objects above) and the gripper is left out.

Result on `desk.txt` (168 frames):

| Depth | Median abs error | Mean abs error | 90th percentile | AbsRel | δ < 1.25 |
|---|---|---|---|---|---|
| Metric3D, raw | 148 mm | 163 mm | 280 mm | 0.80 | 0.04 |
| Metric3D, desk-plane scale (sent) | 24 mm | 35 mm | 80 mm | 0.18 | 0.73 |
| — desk pixels | 17 mm | 33 mm | 93 mm | 0.15 | 0.80 |
| — object pixels | 33 mm | 37 mm | 75 mm | 0.21 | 0.63 |
| Metric3D, per-frame ground-truth scale (upper bound) | 14 mm | 19 mm | 41 mm | 0.09 | 0.93 |

## One-command scan

```
ONDEVICE_MODELS=C:/ondevice/models pam-arm scan arm/scenes/ring.txt [--name ring] [--depth metric3d:<onnx>] [--ports 8092,8093] [--exit]
```

1. Renders the scene's sweep. Each frame goes into two streams, `data/sim/<name>/gt.mmf` (true depth) and `model.mmf` (model depth). Model depth is compared with the true depth per frame (`depth_eval.json`), and every 10th photo is saved as `f_*.jpg`.
2. Starts two `ondevice` processes with the options below: the model-depth map on the first port (default 8092) and the true-depth map on the second (8093), building `data/memory/<name>_model` and `<name>_gt`.
3. When both have read their stream, runs `check` and `quality` on each memory and prints a side-by-side table.
4. Keeps both viewers running until Ctrl-C. With `--exit` both end after the measurement.

The default depth model is `metric3d:models/metric3d/vit-small.onnx`. The tool expects `ondevice` next to `pam-arm` (`target/release`).

## Two maps

Map the same sweep twice: with model depth (the viewer, 8092) and with ground-truth depth (reference, 8093).

```
pam-arm --sim arm/scenes/desk.txt --depth metric3d:models/metric3d/vit-small.onnx --sim-save data/sim/m3d --out data/sim/m3d.mmf
pam-arm --sim arm/scenes/desk.txt --depth gt --out data/sim/gt.mmf
ONDEVICE_MODELS=C:/ondevice/models ondevice --stream data/sim/m3d.mmf --stream-rate 1 --every 1 --scene-vox 0.004 --no-drop \
    --max-depth 1.2 --min-depth 0.1 --floor-z -0.015 --out data/memory/sim_m3d --serve 8092
ONDEVICE_MODELS=C:/ondevice/models ondevice --stream data/sim/gt.mmf  --stream-rate 1 --every 1 --scene-vox 0.004 --no-drop \
    --max-depth 1.2 --min-depth 0.1 --floor-z -0.015 --out data/memory/sim_gt --serve 8093
```

| Option | Purpose |
|---|---|
| `--stream-rate 1` | Plays the file at its recorded speed (10 frames/s), so the map and the scene graph build up on screen. |
| `--floor-z -0.015` | Fixes the floor at the desk. The stream marks every frame `GRAVITY` (FK poses are level), so the memory takes the poses as they are. |
| `--every 1` | Uses every frame. The default of 5 is for a 30 fps camera. |
| `--scene-vox 0.004` | Point-map voxel size of 4 mm. |
| `--min-depth 0.1` | Puts depth from 0.1 m on into the point map. The default 0.2 m suits a hand-held camera; the wrist camera sees object tops at about 0.1 m. |

For a live feed, pipe instead: `pam-arm --sim … --fps 4 | ondevice --stream - …`.

Pages: `http://<pc>:8092/?desk&view=3d` and `:8093`. `?desk` scales the viewer to the desk: graph layers 0.3 m and 0.12 m apart, a finer grid, the fit and focus distances, a smaller camera glyph, and the 3D view without camera follow.

Models in `ondevice`:

- **ObjectSAM** (`ObjectSAM-416_640.onnx`): segmentation on every frame.
- **SigLIP2** (`siglip2-base-patch32-256`): the vision model for object vectors and names (`vocab/indoor.voc`), and the text model for `/api/search` (`"semantic": true`).

## Checking the memory

```
pam-arm check arm/scenes/desk.txt data/memory/sim_m3d [--floor-z -0.015]
```

Each scene object is paired with the closest memory object within 8 cm across the desk (each memory object used once). The command prints the name given, the horizontal and height error and the sizes, plus memory objects left without a match. It writes `check.json` into the memory folder.

Result on `desk.txt`:

| Map | Found | Extra | Mean horizontal error | Mean height error |
|---|---|---|---|---|
| Ground-truth depth (8093) | 7 / 10 | 0 | 26 mm | 23 mm |
| Metric3D + desk plane (8092) | 7 / 10 | 1 | 42 mm | 57 mm |

Missed:

- Ground-truth depth: the cereal box, the triceratops and the tape.
- Metric3D: both mugs and the triceratops.

## Map quality against the true scene

```
pam-arm quality arm/scenes/desk.txt data/memory/sim_m3d [--floor-z -0.015] [--depth-eval data/sim/m3d/depth_eval.json]
```

- **True surface:** the same sweep's true depth turned back into world points, one per 4 mm cell, so it holds only what the camera saw. Desk points (below 3 mm) and object points (inside an object's box plus 10 mm) are kept; the arm is left out.
- **Map points:** the point-map chunks (`scene_points.submap`) and the per-object points (`objects/O*_points.ply`), moved back by the floor offset.
- **Accuracy:** distance from each map point to the nearest true point.
- **Completeness:** share of true points with a map point within 1 or 2 cm.
- **F-score:** harmonic mean of the two shares at 1 and 2 cm.
- Map points more than 5 cm outside the true surface's box are counted as off the desk area.

Output in `<memory>/quality/`:

- `quality.json`: the numbers, overall, for the desk and per object, plus `depth_eval.json` and `check.json` when present.
- `truth.bin`: the true surface. Sky blue where the map covers it within 2 cm, orange where the map misses it.
- `map_err.bin`: the map points coloured by their distance to the true surface. Green at 0, yellow at 1 cm, red at 2 cm or more, magenta beyond 5 cm or off the desk area.

The viewer reads `quality/` and shows a card at the lower left with depth error, map vs true surface and objects vs true objects, a per-object list, and two switches: **True surface** and **Map error colours**. Map error colours replaces the photo-coloured map.

Results:

| Scene · map | Depth error (median) | Map → true (median) | True surface covered (2 cm) | F-score 2 cm | Off the desk area | Objects found |
|---|---|---|---|---|---|---|
| `desk.txt` · true depth | – | 2 mm | 97 % | 98 % | 0 % | 7 / 10 |
| `desk.txt` · Metric3D | 24 mm | 14 mm | 80 % | 71 % | 26 % | 7 / 10 |
| `ring.txt` · true depth | – | 2 mm | 69 % | 81 % | 0 % | 6 / 10 |
| `ring.txt` · Metric3D | 34 mm | 17 mm | 59 % | 58 % | 28 % | 7 / 10 |

On `ring.txt` neither map finds the toaster or the backpack. The bowl at (0.44, −0.62) is outside the arm's reach and never in view.
