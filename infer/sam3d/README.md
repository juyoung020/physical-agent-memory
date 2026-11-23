# pam-sam3d — closed object meshes (SAM 3D Objects in hand-written CUDA)

Gives every object the wrist camera sees a closed 3D mesh — back and bottom included — from the first sighting, refines it with
multi-view depth and gripper contact, and hands it to the physics engine and grasp planner. Meta SAM 3D Objects runs as
hand-written CUDA (no TensorRT, no PyTorch at runtime) on top of pam-infer core. Korean: [README.ko.md](README.ko.md).

## Pipeline

```text
RGB + SAM 3 mask + DA3 depth + K
  → preprocess (crop 1.2×, antialiased resize 518, object-centric SSI point-map normalisation)    = official, bit-for-bit up to F16
  → condition tokens: DINOv2-L/14-reg ×4 (image/mask × crop/full) + point-map patch embedder        7528 (SS) / 5496 (SLAT) tokens
  → sparse-structure flow (MoT DiT, 24 blocks, shortcut sampling)  → 16³×8 latent + pose (6D rot, translation, log scale)
  → sparse-structure decoder (dense 3D conv) → 64³ occupancy → surface voxels
  → structured-latent flow (sparse conv U-Net + 24-block DiT on 32³)  → 8-ch SLAT per voxel
  → SLAT mesh decoder (12 windowed-attention blocks + 2 subdivide sparse-conv blocks) → 256³ features → FlexiCubes
  → closed mesh (object frame, ~1 long side) + T_cam_obj, scale in the OpenCV camera
```

Kernels: tensor-core GEMM and attention from core `pam::ops`, an FA2-style attention (head 64, `mma.sync`), gather-GEMM 3D
convolution (dense and submanifold sparse), fused adaLN/LayerNorm, GroupNorm, windowed varlen attention. Weights stay in pinned
host memory and stream block by block (≈150 MB on the device per network) or stay resident (`resident`, 4.2 GB). Cross-attention
K/V are cached across sampling steps (SS 740 MB, SLAT 540 MB, one at a time).

## API

- core v2.3: `pam_open("sam3d", models/sam3d)` → `pam_object_mesh(rgb, w, h, mask, depth, K, out)`; `face_label` 1 = seen in the
  input view, 0 = inferred; `vert_conf` 1 / 0.3. Steps: `SAM3D_STEPS=ss,slat` (default 4,12).
- `include/pam/sam3d.h` (Rust: `rust/`, crate `pam-sam3d`):

```text
pam_s3d_open / pam_s3d_generate     image + mask + depth + K → mesh, T_cam_obj, scale, stage times
pam_s3d_depth_points                depth + mask + K → camera-frame points
pam_s3d_align                       visible-part ICP + Umeyama → metric T_cam_obj, scale, residual
pam_s3d_bake_scale                  mesh → metric object frame
pam_s3d_refine_views                TSDF of extra views fused with the generated SDF → closed mesh, MEASURED/INFERRED labels
pam_s3d_refine_contact              thickness along the jaw axis := measured opening (inspired by arXiv 2512.05079)
pam_s3d_watertight / _simplify      voxel fill + marching tetrahedra / QEM (stays closed, ≤ 2k faces for physics)
pam_s3d_convex_decomp               voxel recursive cuts (V-HACD-style concavity) → hulls ≤ 64 vertices
```

## Parity with the official implementation

Reference: the official code run once outside the repo (CPU, FP32) on wrist frame `eraser_1123/ep_000000/rgb_0000`, same weights,
same noise. Tool: `sam3d_parity`.

| Stage | Result |
|---|---|
| preprocessing (crop, resize, point-map normalisation) | max abs 1e-3 (F16 rounding), NaN pattern identical |
| condition tokens (DINOv2 ×4 + point map + projection) | cos 0.99993 (SS) · 0.99995 (SLAT) |
| sparse-structure flow, 4 shortcut steps | latent cos 0.999999, pose within 2e-3 |
| sparse-structure decoder | 64³ occupancy IoU 1.000 |
| SLAT flow, 12 steps | cos 1.000000 |
| mesh decoder (256³, 101 ch) | cos 1.000000 |
| FlexiCubes | vertex/face counts identical (135 938 / 271 868) |
| pose decoding | rotation 7e-8, translation and scale identical |

## Speed and memory (RTX 5070 Ti shared with other processes at 70–100 % load)

| Steps (SS, SLAT) | Time per object | Breakdown (cond · SS · SLAT · mesh decoder · FlexiCubes) |
|---|---|---|
| 2, 8 | 1.8–2.3 s | 0.14 · 0.31 · 0.62 · 0.18 · 0.19 s |
| 4, 12 | 2.2–3.0 s | |

All device buffers are allocated when the generator opens (nothing is allocated while generating): 3.5 GB with streamed weights, `max_voxels` 10 000 and the K/V cache (`SAM3D_MAX_VOXELS`, `SAM3D_KV_CACHE=0` saves 0.74 GB). An object with more surface voxels returns an error for that object only. Resident weights add 4.2 GB. `sam3d_oom_test` checks that an out-of-memory open returns an error, frees everything and leaves the GPU context usable.

## Real-world evaluation

`eval/` (Rust, own workspace): wrist episodes with FK camera poses, multi-view DA3 depth and SAM 3 masks; ground truth is a measured
box (eraser 72 × 27 × 12 mm). Stages: A single-view generation · A′ + metric fit to the visible depth · B + multi-view refinement ·
C + gripper contact. Metrics after fitting the ground-truth box: per-axis size error, symmetric Chamfer, IoU, mean distance of
seen / inferred vertices. Output `data/sam3d/eval/eval.md` and one image per episode (photo · mesh overlay · object-frame renders).

```bash
cd infer/sam3d/eval && CARGO_TARGET_DIR=../../../target cargo run --release -- --object eraser:72x27x12 --eps 0,1,2 --views 6
```

## Weights and licence

SAM 3D Objects weights: Meta `facebook/sam-3d-objects` (Hugging Face, gated), **SAM License**. `sam3d_ckpt2st` converts the
PyTorch checkpoints to safetensors without executing pickle; `sam3d_pack` writes the runtime file `models/sam3d/sam3d.safetensors`
(F16 matrices, 4.2 GB). FlexiCubes tables: NVIDIA FlexiCubes (Apache-2.0). Code in this folder follows the PAM repository licence.
