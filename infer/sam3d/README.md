# pam-sam3d — closed object meshes

Gives every object the wrist camera sees a closed 3D mesh (back and bottom included) from the first sighting, refines it with multi-view depth and gripper contact, and hands it to the physics engine and grasp planner. C++17 · CUDA 12.8 on top of pam-infer core. Korean: [README.ko.md](README.ko.md).

## Status

| Stage | Status |
|---|---|
| Generation (image + SAM 3 mask → mesh, Meta SAM 3D Objects) | Registered as `pam_open("sam3d")`; returns an error until the gated `facebook/sam-3d-objects` weights are granted |
| Metric alignment (visible part ↔ DA3 + FK points, rigid + scale) | Done |
| Multi-view refinement (observed TSDF fused with generated SDF; MEASURED/INFERRED vertex labels) | Done |
| Gripper contact (two jaw points + width → thickness along the closing axis) | Done |
| Watertight remesh · simplification (≤ 2k faces) · convex decomposition | Done |

## API

C ABI in `include/pam/sam3d.h`; Rust binding in `rust/` (`pam-sam3d`, linked through `pam-infer-sys`, which links `libpam_sam3d.a` whole-archive).

```text
pam_object_mesh (core)  image + mask + K → mesh (model units) + T_cam_obj + scale
pam_s3d_depth_points    depth + mask + K → camera-frame points
pam_s3d_align           visible-part ICP (bidirectional, trimmed) + Umeyama → metric T_cam_obj, scale, residual
pam_s3d_bake_scale      mesh → metric object frame
pam_s3d_watertight      voxel fill + marching tetrahedra + snap to source surface
pam_s3d_simplify        QEM with link-condition / flip checks (stays closed)
pam_s3d_refine_views    TSDF of new views fused with the generated SDF → closed mesh, vertex labels
pam_s3d_refine_contact  thickness along jaw axis := measured width (inspired by arXiv 2512.05079)
pam_s3d_convex_decomp   voxel-based recursive cuts (V-HACD-style concavity) → hulls ≤ 64 vertices
```

Frames: object frame in meters, OpenCV camera, 4×4 row-major, `x_cam = R·(scale·x_obj) + t`.

## Test (`sam3d_geom_test`, synthetic 72 × 27 × 12 mm eraser)

| Step | Result | Time (CPU) |
|---|---|---|
| Watertight (res 64) | 47k faces, closed | 54 ms |
| Simplify → 2000 faces | closed, volume Δ < 0.1% | 415 ms |
| Metric alignment (30% scale, 8°, 1 cm initial error) | rms 0.27 mm, scale 0.0716 (truth 0.072) | 330 ms |
| Four-view refinement + simplify | 71.5 × 28.7 × 12.5 mm | 124 ms |
| Contact (12 mm width) | thickness 16.2 → 12.0 mm | < 1 ms |
| Convex decomposition | eraser 2 hulls (+6% volume), L-shape 2 hulls (+3%) | 30–60 ms |

## Weights · license

SAM 3D Objects weights: Meta `facebook/sam-3d-objects` (Hugging Face, gated), **SAM License**. Checkpoints are converted once to safetensors by a C++ tool and stored in `~/pam/models/sam3d/` together with the license text. Code in this folder follows the PAM repository license (`LICENSE.md`).
