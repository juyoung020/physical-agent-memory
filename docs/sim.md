# Simulation

Desk scene for testing the memory without the real arm. `pam-arm --sim` renders the wrist camera along a sweep and sends the same scene stream (MMF1) as the real arm, so `ondevice` (object memory and viewer) runs unchanged.

## Scene

`arm/scenes/desk.txt`:

```text
assets <dir>                   folder with the object folders (relative to the scene file)
q <6 joints, rad>              start pose (sweep seed)
mesh <folder> x y yaw [scale]  object: bottom on the desk, centred at x y (m), turned about z (rad)
```

The objects are 10 Google Scanned Objects (CC BY 4.0) in `data/sim/gso/<name>/` (`meshes/model.obj` and `materials/textures/texture.png`).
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
- Sweep: the camera looks at a 4 × 8 grid of desk points (x 0.22–0.52 m, y −0.35–0.35 m) in a zigzag, about 0.2 m above the desk. `view_ik` gives each view and 8 steps join each pair, 168 frames in total.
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

## Two maps

Map the same sweep twice: with model depth (the viewer, 8092) and with ground-truth depth (reference, 8093).

```
pam-arm --sim arm/scenes/desk.txt --depth metric3d:models/metric3d/vit-small.onnx --sim-save data/sim/m3d --out data/sim/m3d.mmf
pam-arm --sim arm/scenes/desk.txt --depth gt --out data/sim/gt.mmf
ONDEVICE_MODELS=C:/ondevice/models ondevice --stream data/sim/m3d.mmf --stream-rate 1 --every 1 --scene-vox 0.004 --no-drop \
    --max-depth 1.2 --floor-z -0.015 --out data/memory/sim_m3d --serve 8092
ONDEVICE_MODELS=C:/ondevice/models ondevice --stream data/sim/gt.mmf  --stream-rate 1 --every 1 --scene-vox 0.004 --no-drop \
    --max-depth 1.2 --floor-z -0.015 --out data/memory/sim_gt --serve 8093
```

| Option | Purpose |
|---|---|
| `--stream-rate 1` | Plays the file at its recorded speed (10 frames/s), so the map and the scene graph build up on screen. |
| `--floor-z -0.015` | Fixes the floor at the desk. The stream marks every frame `GRAVITY` (FK poses are level), so the memory takes the poses as they are. |
| `--every 1` | Uses every frame. The default of 5 is for a 30 fps camera. |
| `--scene-vox 0.004` | Point-map voxel size of 4 mm. |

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
