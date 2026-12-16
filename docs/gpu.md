# GPU kernels (`gpu/`)

`pam-gpu` holds PAM's own CUDA kernels: MoGe-2 depth (`gpu/cuda/moge.cu`, `gpu/cuda/gemm.cu`), desk-plane fit and the per-frame depth chain (`gpu/cuda/chain.cu`), multi-view stereo (`gpu/cuda/stereo.cu`), the sim renderer (`gpu/cuda/raster.cu`) and ObjectSAM segmentation (`gpu/cuda/seg.cu`). `gpu/build.rs` compiles `gpu/cuda/*.cu` with nvcc into a static library and links the static CUDA runtime.

Per frame on the desktop (RTX 5070 Ti, 640 × 480): depth (MoGe-2 + desk-plane fit + stereo) about 19 ms, sim render about 4.4 ms.

## Build

- CUDA toolkit: `PAM_CUDA`, or `CUDA_PATH` when unset (CUDA 13.4 on the desktop).
- GPU architecture: `PAM_CUDA_ARCH` (default `120`, RTX 50 series).
- nvcc flags: `-O3 --fmad=false`. Multiply and add stay separate, so results follow the same arithmetic as the reference formulas. The host compiler (MSVC) gets `/Zc:preprocessor /utf-8`, which the CCCL headers need.

```sh
cargo build --release -p pam-arm   # builds pam-gpu as a dependency
cargo build --release -p ondevice  # on x86_64 PCs as well (segmentation)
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

**Graph.** A forward pass is about 110 kernels. It runs once eagerly at start-up, then becomes part of the depth-chain graph below.

**Result** (depth benchmark `desk`, every 12th frame, plane fit `#affine`, no stereo)

| | ms per frame (model only) | all AbsRel | objects AbsRel | desk AbsRel |
|---|---|---|---|---|
| ONNX Runtime (DirectML, fp32) | about 300 | 0.0637 | 0.1337 | 0.0146 |
| own CUDA (fp16) | 19.7 | 0.0637 | 0.1338 | 0.0146 |

GPU time by part (Nsight Systems): encoder linear layers 8.1 ms, convolutions 5.4 ms, attention 1.9 ms, everything else under 1.5 ms. Loading the ONNX file and capturing the graph takes 1.2 s once.

## Depth chain (`gpu/cuda/chain.cu`)

One photo becomes one depth map inside a single CUDA graph:

1. photo → MoGe-2 depth, or the depth of an ONNX Runtime model copied in;
2. desk-plane fit (`#raw`, `#scale`, `#affine`, `#affine_inv`);
3. multi-view stereo, when `+mvs` is on;
4. depth in mm (u16).

Depth stays in device memory between the steps, and the CPU waits once per photo. The graph is captured the first time each case is used: no stereo, record only, correct and record, photo only.

**Copies by kernel.** The photo, the parameter blocks and the result live in pinned host memory that the GPU addresses directly. A small copy kernel moves them, and `k_u16` writes the result straight to host memory. The graph never switches to the copy engine. With another process on the same GPU, every switch let the other process take a time slice: about 2 ms each.

**Desk-plane fit on the GPU** (the scale uses the same formulas as the earlier CPU version)

| Step | Kernel |
|---|---|
| plane depth / model depth on every 4th pixel | `k_ratio` |
| sort | cub radix sort (f64) |
| first dense window (8 % of samples within × 1.06) | `k_win` (binary search per start) |
| scale: median of ±5 % inliers, twice | `k_scale` (one thread, contiguous ranges of the sorted ratios) |
| affine: 4 rounds on plane pixels, slope by ridge fit towards the scale, clamped to 0.8–1.25 × | `k_aff_acc` (fixed-order tree sums), `k_aff_solve` |
| fit flag to pinned host memory (`pam_depth_aligned`) | `k_fin` |
| apply (no fit: depth 0) | `k_apply` |

The scale is bit-identical to the CPU version. The affine sums are added in a fixed order.

**Result** (depth benchmark `desk` + `ring`, every 6th frame, default `moge:…#affine+mvs`)

| | ms per photo | all AbsRel | objects AbsRel | desk AbsRel |
|---|---|---|---|---|
| separate graphs, plane fit on the CPU | 26.9 | 0.04488 | 0.09164 | 0.00783 |
| one graph | 18.8 | 0.04489 | 0.09167 | 0.00782 |

Measured while another training process kept the GPU at 100 %. The GPU work itself is about 18.8 ms, so the chain now waits on nothing else.

## Multi-view stereo (`gpu/cuda/stereo.cu`)

This is the `+mvs` depth correction described in [sim.md](sim.md#multi-view-correction-mvs). The Rust side (`arm/src/stereo.rs`) keeps the camera poses and picks the neighbours. Everything per pixel runs on the GPU.

**Data on the device**
- A ring of 60 earlier photos, stored as half-size and quarter-size gray images, plus one work slot. Each new photo is uploaded once as RGB. Its gray images are made on the GPU and later copied into its ring slot, so earlier photos are never sent again.
- All scratch buffers are allocated once, in `pam_stereo_create`.

**Part of the depth-chain graph**
- Two pieces: `observe` (record a photo) and `refine` (correct a depth map, then record the photo).
- Per-frame values are written into one pinned parameter block before the replay: neighbour slots, relative poses, camera pose and intrinsics, and the ring slot to record into. The first kernel copies the block to the device, so the graph never changes.
- The RGB input and the depth map are device buffers filled by the chain. The corrected depth is written back into the same buffer.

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

| | stereo ms per frame | objects AbsRel desk / ring | pass |
|---|---|---|---|
| CPU (16 threads) | about 325 | 0.0828 / 0.1016 | yes |
| GPU | about 2.2 (GPU time inside the chain) | 0.0829 / 0.1016 | yes |

The two versions agree to the fourth decimal on every metric. They are not bit-identical in two places: segments are joined by union-find instead of a flood fill, and the f64 segment sums are added atomically, so in a different order.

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

## ObjectSAM segmentation (`gpu/cuda/seg.cu`)

`ondevice` on an x86_64 PC runs its segmentation model (`ObjectSAM-416_640.onnx`, a YOLO26-seg style network with an end-to-end head) on these kernels. The Pi 5 board runs the same model as `.dxnn` on the DX-M1 NPU.

**Graph.** `gpu/src/seg.rs` reads the ONNX graph itself (nodes, attributes, int64 constants, outputs; `gpu/src/onnx.rs`) and turns it into an op list once at start-up:
- It runs the network up to the nine head outputs (box distances, score logits and mask coefficients at strides 8, 16 and 32) and the prototype masks. The top-300 selection and the box decoding are the CPU code shared with the NPU head-output model (`seg::heads_to_det` in `pipeline/src/seg.rs`).
- Conv → Sigmoid → Mul becomes one convolution with SiLU, and a residual Add that follows folds into the same convolution.
- Channel splits are views. A tensor that feeds a channel Concat is written straight into the Concat output, so concatenation needs no copy.
- A model with an operator outside this set runs on ONNX Runtime instead (`seg: … → ONNX Runtime` in the log).

**Precision.** fp32 NCHW throughout, the same precision as ONNX Runtime.

**Kernels**

| Part | Kernel |
|---|---|
| u8 NHWC photo → f32 NCHW / 255 | `k_prep` (reads the pinned input directly) |
| convolutions (1 × 1, 3 × 3, stride 1 or 2) | `k_conv`: implicit GEMM, tile by output channels (64 × 128, 32 × 128, 16 × 256, 8 × 256 pixels), next k slice prefetched into registers, double-buffered shared memory; epilogue adds bias, SiLU and the residual |
| small layers | the same kernel with k split so that there are at least two blocks per SM, then `k_reduce` adds the parts in a fixed order |
| depthwise 3 × 3 | `k_dw` |
| 2 × 2 transposed conv (prototype upsampling) | `k_convt2` |
| attention (2 heads × 400 tokens) | `k_matmul`, `k_softmax`, strided `k_copy` for the q/k/v split and transposes |
| SPPF max pooling, nearest upsampling, element-wise ops | `k_maxpool`, `k_resize`, `k_bin` |

**Memory.** Activations live in one device buffer, weights in another. The input photo and the outputs (heads and prototypes, 4.5 MB) are in mapped pinned memory that the kernels read and write directly. One frame is one CUDA graph of 149 kernels.

**Result** (sim `desk` stream, 160 frames, shared GPU)

| | GPU ms per frame | segmentation in `ondevice` (submit to result) | frames/s |
|---|---|---|---|
| ONNX Runtime, CPU | — | 43–53 ms | 37–46 |
| ONNX Runtime, DirectML | — | 26 ms | 76 |
| own CUDA | 2.7 | 8–14 ms | 140–230 |

Against ONNX Runtime on the CPU over all 160 frames: the same 741 detections with the same boxes, 6 of 17.0 million mask pixels differ, scores differ by at most 3.4 × 10⁻⁵. The object memory holds the same 8 objects; one of them has one more point (141 instead of 140).

## C ABI

| Function | Purpose |
|---|---|
| `pam_depth_create(w, h, moge, stereo)` | depth chain; `moge` and `stereo` may be null |
| `pam_depth_rgb(c)`, `pam_depth_model(c)`, `pam_depth_out(c)` | pinned buffers: photo, model depth (m, when there is no MoGe), result (mm) |
| `pam_depth_run(c, mode, r, p, k, desk_z, slot, nb, slots, rel, kh, kq, kf)` | one photo → depth; with stereo, record the photo in `slot` and correct with `nb` neighbours |
| `pam_depth_observe(c, slot)` | record a photo in the stereo ring without depth |
| `pam_depth_destroy(c)` | free the chain |
| `pam_stereo_create(w, h)`, `pam_stereo_destroy(c)` | stereo ring and scratch buffers |
| `pam_moge_create(w, h, tokens)` | fix the photo size and token count |
| `pam_moge_weight(m, name, nd, dims, data)` | hand over one fp32 weight |
| `pam_moge_ready(m)` | convert weights, allocate buffers, run once |
| `pam_moge_destroy(m)` | free everything |
| `pam_raster_create(w, h, tris, n, tex, tex_bytes, tex_info, ntex)` | upload the scene triangles and textures, capture the graph |
| `pam_raster_render(r, cam_r, cam_p, k, ns, poses, cols)` | one frame with `ns` arm link poses |
| `pam_raster_rgb(r)`, `pam_raster_depth(r)` | pinned host buffers for RGB8 and depth (mm) |
| `pam_raster_destroy(r)` | free everything |
| `pam_seg_create(n_act, n_w, n_out, n_in)` | allocate the activation, weight, output and input buffers (elements) |
| `pam_seg_weights(s, w)`, `pam_seg_ready(s, ops, n)` | upload the weights; take the op list, run it once op by op, capture the graph |
| `pam_seg_in(s)`, `pam_seg_out(s)`, `pam_seg_run(s)` | pinned input (u8) and output (f32); one frame |
| `pam_seg_error(s)`, `pam_seg_destroy(s)` | last error; free everything |

The safe wrappers are `gpu::Depth` (with `gpu::Moge`) and `gpu::Raster` (`gpu/src/lib.rs`), and `gpu::seg::Seg` (`gpu/src/seg.rs`).
