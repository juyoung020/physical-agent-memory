# GPU kernels (`gpu/`)

`pam-gpu` holds PAM's own CUDA kernels: Depth Anything 3 depth (`gpu/cuda/da3.cu`), its desk-plane fit (`gpu/cuda/chain.cu`), the shared GEMM and 3 × 3 convolution (`gpu/cuda/gemm.cu`), the C-RADIOv4 backbone (`gpu/cuda/radio.cu`, [identity.md](identity.md)) and the sim renderer (`gpu/cuda/raster.cu`). `gpu/build.rs` compiles `gpu/cuda/*.cu` with nvcc into a static library and links the static CUDA runtime.

Per frame on the desktop (RTX 5070 Ti, 640 × 480): DA3 depth over 8 photos about 95 ms, sim render about 4.4 ms.

## Build

- CUDA toolkit: `PAM_CUDA`, or `CUDA_PATH` when unset (CUDA 13.4 on the desktop).
- GPU architecture: `PAM_CUDA_ARCH`, or the GPUs `nvidia-smi` reports when unset (`120` when it reports none).
- nvcc flags: `-O3 --fmad=false`. Multiply and add stay separate, so results follow the same arithmetic as the reference formulas. The host compiler (MSVC) gets `/Zc:preprocessor /utf-8`, which the CCCL headers need.

```sh
cargo build --release -p pam-arm   # builds pam-gpu as a dependency
cargo build --release -p ondevice  # on x86_64 PCs as well (RADIO, SAM 3)
```

## Depth Anything 3 depth (`gpu/cuda/da3.cu`)

The default depth model: Depth Anything 3 any-view ViT-L (`DA3-LARGE-1.1`, `models/depth/da3_large.safetensors`). It takes up to 8 photos with their camera poses and returns the depth of the first one. The arm knows every camera pose from FK, so the earlier wrist photos and their poses go in with the current photo.

**Network** (as in the DA3 source)
- Camera encoder: per photo the pose code (translation 3, quaternion 4, field of view 2) → MLP → 4 transformer blocks across the photos → one camera token per photo.
- Backbone: DINOv2 ViT-L/14, 24 blocks. From block 8 on, odd blocks attend over the tokens of all photos at once and even blocks within each photo; these blocks use QK LayerNorm and 2D RoPE. At block 8 each photo's class token is replaced by its camera token.
- Head: the outputs of blocks 11, 15, 19 and 23 (local output and normalised global output, 2048 channels) → DPT → exp → depth. The head runs per photo, so only the first photo's depth is computed. The auxiliary ray head and the camera decoder are not loaded.
- The pose code follows the DA3 API: poses relative to the first photo, translations divided by the median camera distance (at least 0.1). `gpu::da3::pose_encoding` builds it on the CPU.

**Weights.** `gpu/src/da3.rs` reads the fp32 safetensors file and hands each tensor to `pam_da3_weight`. At start-up the weights are converted to fp16 in the layouts the kernels use: GEMM `[out][in]`, 3 × 3 conv `[out][3][3][in]`, 4 × 4 and 2 × 2 transposed convs as GEMM + pixel shuffle. The bicubic position embedding for the 27 × 36 patch grid and the DPT UV embeddings are computed once.

**Input.** 640 × 480 → 504 × 378 with the same area resampling as OpenCV `INTER_AREA`, rounded to u8, ImageNet normalisation, 14 × 14 patches. Each photo is turned into patch rows once, when it is recorded, and stays in a ring of 48 slots in device memory (`pam_da3_put`).

**Reuse.** The first 8 layers see one photo at a time and no pose, so their output is kept per ring slot (fp32, 4 MB per slot) and computed once per photo; a later depth that uses the same photo starts it at layer 8. The last layer is global attention and only the first photo's rows feed the head, so the other photos only produce keys and values there. The depth is bit-identical to running every photo through all 24 layers.

**Precision.** Activations fp16 (NHWC); residual stream, LayerNorm statistics, softmax and output fp32. Against the fp32 PyTorch model on 8 desk photos: relative depth error median 4e-5, 99th percentile 4e-4.

**Time** (RTX 5070 Ti, steady state: the new photo runs all 24 layers, earlier photos start at layer 8): 50 ms with 4 photos, 61 ms with 5, 73 ms with 6, 86 ms with 7, 95 ms with 8 (each extra photo about 11.5 ms; GEMM 63 %, attention 20 %, DPT head 8 %). About 1.7 GB of device memory (with the CUDA context).

**Kernels.** From `gemm.cuh`: `gemm` (tensor-core `mma.sync` m16n8k16, fp16 in, fp32 accumulate, 4-stage `cp.async`; the epilogue adds bias, GELU / ReLU, LayerScale residual and a skip tensor) and `conv3x3` (the same GEMM with an implicit-im2col loader). In `da3.cu`: `k_patches` (resample, normalise, patches), `k_qkv` (split heads, QK LayerNorm, RoPE), `k_flash` (FlashAttention-2 style; local attention runs one batch per photo), `k_catln` (head input: local output, backbone norm of the global output, head LayerNorm), `k_shuffle` (transposed conv taps), `k_up_ac` (bilinear, align corners), `k_out` (resize to the photo, discontinuity flag, confidence).

## Desk-plane fit (`gpu/cuda/chain.cu`)

One CUDA graph per photo: the model depth goes in, the depth fitted to the desk plane comes out in mm (u16). The graph is captured on the first photo.

The model depth, the parameter block and the result live in pinned host memory that the GPU addresses directly. A small copy kernel moves them, and `k_u16` writes the result straight to host memory, so the graph never switches to the copy engine: with another process on the same GPU, every switch let the other process take a time slice of about 2 ms.

| Step | Kernel |
|---|---|
| plane depth / model depth on every 4th pixel | `k_ratio` |
| sort | cub radix sort (f64) |
| first dense window (8 % of samples within × 1.06) | `k_win` (binary search per start) |
| scale: median of ±5 % inliers, twice | `k_scale` (one thread, contiguous ranges of the sorted ratios) |
| fit flag to pinned host memory (`pam_depth_aligned`) | `k_fin` |
| apply (no fit: depth 0) | `k_apply` |

## Sim renderer (`gpu/cuda/raster.cu`)

`pam-arm --sim` and `pam-arm scan` draw the wrist camera with this renderer (`arm/src/sim.rs`). The output is bit-identical to the earlier CPU rasteriser (RGB and depth checked on every 8th frame of `desk` and `ring`).

**Data on the device**
- All triangles (desk, objects, arm meshes) and the object textures are uploaded once per scene. Each triangle carries its material: desk, object texture, or arm slot.
- Per frame only the camera, the intrinsics and the arm link poses and colours are written into a pinned parameter block. One CUDA graph replays the whole frame and downloads RGB and depth.

**Kernels**

| Step | Kernel | Threads |
|---|---|---|
| place, light, clip at the near plane, cull off-screen | `k_setup` | one per triangle |
| small triangles (bounding box ≤ 64 px) | `k_setup`, inline | same thread |
| big triangles, split into 32 × 32 tiles | `k_big` | one block per tile |
| colour from the visible triangle (desk wood, texture, arm) | `k_resolve` | one per pixel |

Visibility is one 64-bit `atomicMin` per pixel on (depth bits, triangle id), so the nearest triangle wins and ties go to the earlier one, as in the CPU version. Edge functions and depth use f64 for the same reason.

| | ms per frame (640 × 480) |
|---|---|
| CPU rasteriser | 58 (desk) · 68 (ring) |
| GPU | 4.4 (desk) |

## C ABI

| Function | Purpose |
|---|---|
| `pam_depth_create(w, h)`, `pam_depth_destroy(c)` | desk-plane fit for one photo size; free it |
| `pam_depth_model(c)`, `pam_depth_out(c)` | pinned buffers: model depth (m), result (mm) |
| `pam_depth_run(c, mode, r, p, k, desk_z)` | fit one photo's model depth (`mode` 0 raw, 1 scale) |
| `pam_depth_aligned(c)` | 1 when the last run found the desk plane |
| `pam_da3_create(w, h, slots)` | fix the photo size and the number of ring slots |
| `pam_da3_weight(m, name, nd, dims, data)`, `pam_da3_ready(m)`, `pam_da3_error(m)` | hand over one fp32 weight; convert, allocate and run once; last error |
| `pam_da3_put(m, slot, rgb)` | record a photo in a ring slot |
| `pam_da3_run(m, slots, v, pose, th)` | depth of the photo in `slots[0]` from `v` photos and their pose codes; `th` = discontinuity threshold |
| `pam_da3_out(m)`, `pam_da3_edge(m)`, `pam_da3_conf(m)`, `pam_da3_destroy(m)` | pinned results: model depth, discontinuity flag, confidence logit; free everything |
| `pam_raster_create(w, h, tris, n, ntex)`, `pam_raster_tex(r, i, w, h, rgb)` | upload the scene triangles and capture the graph; upload texture `i` |
| `pam_raster_submit(r, b, cam_r, cam_p, k, ns, poses, cols)`, `pam_raster_wait(r, b)` | start one frame with `ns` arm link poses in slot `b` (0 or 1); wait for it. `pam_raster_submit_objs` also takes object motions |
| `pam_raster_rgb(r, b)`, `pam_raster_depth(r, b)` | pinned host buffers for RGB8 and depth (mm) |
| `pam_raster_destroy(r)` | free everything |

The safe wrappers are `gpu::Da3` (`gpu/src/da3.rs`), `gpu::Depth`, `gpu::Raster` (`gpu/src/lib.rs`) and `gpu::vit::Vit` (`gpu/src/vit.rs`).
