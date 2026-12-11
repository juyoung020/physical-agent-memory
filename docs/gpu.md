# GPU kernels (`gpu/`)

`pam-gpu` holds PAM's own CUDA kernels: MoGe-2 depth (`gpu/cuda/moge.cu`, `gpu/cuda/gemm.cu`) and multi-view stereo (`gpu/cuda/stereo.cu`). `gpu/build.rs` compiles `gpu/cuda/*.cu` with nvcc into a static library and links the static CUDA runtime.

Per frame on the desktop (RTX 5070 Ti, 640 × 480): MoGe-2 about 20 ms, stereo about 22 ms.

## Build

- CUDA toolkit: `PAM_CUDA`, or `CUDA_PATH` when unset (CUDA 13.4 on the desktop).
- GPU architecture: `PAM_CUDA_ARCH` (default `120`, RTX 50 series).
- nvcc flags: `-O3 --fmad=false`. Multiply and add stay separate, so results follow the same arithmetic as the reference formulas. The host compiler (MSVC) gets `/Zc:preprocessor /utf-8`, which the CCCL headers need.

```sh
cargo build --release -p pam-arm   # builds pam-gpu as a dependency
```

## MoGe-2 depth (`gpu/cuda/moge.cu`)

MoGe-2 ViT-B: a DINOv2 ViT-B/14 encoder, a convolutional neck, the points head and the metric-scale MLP. It is the default depth model (`moge:models/depth/moge2_b.onnx`).

**Weights**
- `gpu/src/onnx.rs` reads the fp32 initializers straight from the ONNX file with a small protobuf reader. Unnamed MatMul and position-embedding initializers are named after the graph nodes that use them.
- At start-up the weights are converted to fp16 in the layouts the kernels use: GEMM `[out][in]`, 3 × 3 conv `[out][3][3][in]`, 2 × 2 transposed conv `[(ky·2 + kx)·out + o][in]`.
- Only the outputs PAM uses are loaded and run: depth (z) and the metric scale. The normal and mask heads are left out, and the last 1 × 1 layer computes the z row only.
- Work done once per photo size: the bicubic position embedding for the 37 × 49 token grid (1800 tokens at 4 : 3), and the UV input blocks of every neck level, which do not depend on the image.

**Precision.** Activations are fp16 (NHWC). The residual stream, LayerNorm statistics, softmax, the final projection and the output are fp32. This is the same split as MoGe's own fp16 inference.

**Kernels**

| Part | Kernel |
|---|---|
| resize to 686 × 518, normalise, 14 × 14 patches | `k_patches` (one pass from the u8 photo) |
| linear layers, 1 × 1 convs, transposed-conv taps | `gemm`: tensor-core `mma.sync` m16n8k16, fp16 in, fp32 accumulate, 4-stage `cp.async`; epilogue adds bias, GELU / ReLU, LayerScale residual, a skip tensor, and can write a ReLU copy for the next conv |
| 3 × 3 convs (edge padding) | `conv3x3`: the same GEMM, with an implicit-im2col loader |
| attention, 12 heads × 1814 tokens | `k_flash` (FlashAttention-2 style, scores stay in registers) |
| LayerNorm | `k_ln` (one block per token) |
| upsampling | `k_shuffle` (2 × 2 transposed conv), `k_up2` (bilinear) |
| resize to the photo, exp, × scale | `k_out` |

**Graph.** A forward pass is about 110 kernels. It runs once eagerly at start-up, then is captured as one CUDA graph. Each frame copies the photo into a pinned buffer, replays the graph and reads the depth from pinned memory.

**Result** (depth benchmark `desk`, every 12th frame, plane fit `#affine`, no stereo)

| | ms per frame (model only) | all AbsRel | objects AbsRel | desk AbsRel |
|---|---|---|---|---|
| ONNX Runtime (DirectML, fp32) | about 300 | 0.0637 | 0.1337 | 0.0146 |
| own CUDA (fp16) | 19.7 | 0.0637 | 0.1338 | 0.0146 |

GPU time by part (Nsight Systems): encoder linear layers 8.1 ms, convolutions 5.4 ms, attention 1.9 ms, everything else under 1.5 ms. Loading the ONNX file and capturing the graph takes 1.2 s once.

## Multi-view stereo (`gpu/cuda/stereo.cu`)

This is the `+mvs` depth correction described in [sim.md](sim.md#multi-view-correction-mvs). The Rust side (`arm/src/stereo.rs`) keeps the camera poses and picks the neighbours. Everything per pixel runs on the GPU.

**Data on the device**
- A ring of 60 earlier photos, stored as half-size and quarter-size gray images, plus one work slot. Each new photo is uploaded once as RGB. Its gray images are made on the GPU and later copied into its ring slot, so earlier photos are never sent again.
- All scratch buffers are allocated once, in `pam_stereo_create`.

**One frame = one CUDA graph**
- Two graphs are captured when the context is created: `observe` (record a photo) and `refine` (correct a depth map). Each call replays one of them.
- Per-frame values are written into one pinned parameter block before the replay: neighbour slots, relative poses, camera pose and intrinsics. The kernels read them from device memory, so the graph never changes.
- The RGB input, model depth and corrected depth live in pinned host buffers. The graph's first nodes upload them and its last node downloads the result.

**Kernels in the refine graph**

| Step | Kernel | Threads |
|---|---|---|
| gray + half size | `k_gray_half`, `k_half` | one per pixel |
| model depth and desk plane, half and quarter size | `k_prep`, `k_prep_q` | one per pixel |
| plane sweep, 61 steps × up to 4 neighbours, 5 × 5 NCC | `k_search` (two levels) | one per pixel |
| quarter result into half size, ratio keys | `k_merge` | one per pixel |
| global median ratio | cub radix sort | – |
| cell median and ordered samples | `k_cells` (shared-memory scan + bitonic sort) | one block per 16 × 16 cell |
| empty-cell fill | `k_fill_cells` | one block |
| smooth segments | `k_uf_init` · `k_uf_hook` · `k_uf_flat` (lock-free union-find) | one per pixel |
| per-segment median and trimmed affine fit (3 rounds) | `k_seg_keys`, cub radix sort, `k_seg_start`, `k_seg_init`, `k_seg_acc` (f64 atomics), `k_seg_solve` | per pixel / per segment |
| bilateral fill from 5 × 5 cells | `k_rh` | one per pixel |
| full-size compose and desk-plane rule | `k_final` | one per pixel |

**Result vs the earlier CPU version** (depth benchmark, `desk` + `ring`, every 6th frame, 80 frames)

| | ms per frame (MoGe-2 + stereo) | stereo alone | objects AbsRel desk / ring | pass |
|---|---|---|---|---|
| CPU (16 threads) | 640 | about 325 | 0.0828 / 0.1016 | yes |
| GPU | 336 | about 22 | 0.0829 / 0.1016 | yes |

The two versions agree to the fourth decimal on every metric. They are not bit-identical in two places: segments are joined by union-find instead of a flood fill, and the f64 segment sums are added atomically, so in a different order. MoGe-2 alone takes about 314 ms per frame, so the depth model is now almost all of the frame time.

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
| GPU | 5.3 (desk) · 6.1 (ring) |

## C ABI

| Function | Purpose |
|---|---|
| `pam_stereo_create(w, h)` | allocate buffers, capture both graphs |
| `pam_stereo_rgb(c)`, `pam_stereo_depth(c)` | pinned host buffers for RGB (w × h × 3) and depth (m, w × h) |
| `pam_stereo_observe(c, slot)` | record the photo in ring slot `slot` |
| `pam_stereo_refine(c, slot, nb, slots, rel, r, p, kh, kq, kf)` | correct the depth with `nb` neighbours, then record the photo in `slot` |
| `pam_stereo_destroy(c)` | free everything |
| `pam_moge_create(w, h, tokens)` | fix the photo size and token count |
| `pam_moge_weight(m, name, nd, dims, data)` | hand over one fp32 weight |
| `pam_moge_ready(m)` | convert weights, allocate buffers, capture the graph |
| `pam_moge_rgb(m)`, `pam_moge_depth(m)` | pinned host buffers for RGB and depth |
| `pam_moge_run(m)` | one photo → model depth (m) |
| `pam_moge_destroy(m)` | free everything |
| `pam_raster_create(w, h, tris, n, tex, tex_bytes, tex_info, ntex)` | upload the scene triangles and textures, capture the graph |
| `pam_raster_render(r, cam_r, cam_p, k, ns, poses, cols)` | one frame with `ns` arm link poses |
| `pam_raster_rgb(r)`, `pam_raster_depth(r)` | pinned host buffers for RGB8 and depth (mm) |
| `pam_raster_destroy(r)` | free everything |

The safe wrappers are `gpu::Moge`, `gpu::Stereo` and `gpu::Raster` (`gpu/src/lib.rs`).
