# pam-da3mv — multi-view, pose-conditioned metric depth (Depth Anything 3)

Runs Depth Anything 3 any-view models (`DA3-LARGE`, `DA3-GIANT`) on K = 2–8 wrist keyframes with the exact camera poses from arm FK and the known intrinsics, and returns view-consistent metric depth, confidence and world point maps. Pure C++17 / CUDA 12.8 (sm_120): safetensors are read directly, every op is a hand-written kernel (tensor-core GEMM and implicit-GEMM 3×3 conv with fused epilogues, FA2-style flash attention, fused QK-norm + 2D RoPE, LayerNorm, SwiGLU, DPT head ops), the whole network is one CUDA graph per K. Runtime dependency: the CUDA runtime only. Korean: [README.ko.md](README.ko.md).

## Pipeline

1. **Keyframes** go into a device ring buffer once (`da3mv_put` host RGB or `da3mv_put_device` from a device frame): OpenCV-exact INTER_AREA resize to 504 × 378 (640 × 480 input) + ImageNet normalisation, fp16. A keyframe is never uploaded twice.
2. **Poses** (OpenCV camera → world, metres) are normalised exactly like the official `api.py`: relative to the first view, translations divided by the median camera distance (≥ 0.1); the camera encoder turns (t, quaternion, fov) into one camera token per view.
3. **Backbone**: DINOv2 with alternating per-view / all-view attention from block `alt_start`, QK-norm and 2D RoPE; the camera token replaces the CLS slot. Output layers are the concatenation [last per-view block, normed all-view block].
4. **DualDPT depth branch** per view (depth = exp, confidence = exp + 1) and **camera decoder** (t, q, fov per view).
5. **Metric scale**: Umeyama Sim(3) from the predicted camera centres to the input (FK) centres (two or more views); depth × scale. (The official `api.py` divides by this scale; the official benchmark code and our desk check confirm multiplication — see Results.) Depth is resized back to the input size on the device.

## API

C ABI `include/da3mv.h`; Rust crate `rust/` (`pam-da3mv`, its `build.rs` builds the engine with CMake and links it statically). Inside pam-infer the folder is also registered as `pam_open("da3mv")` (`pam_depth_mv`, `pam_depth_frames` — device frames, no copy) through `libpam_da3mv.a`.

```text
da3mv_open(dir, w, h, opts)          DA3-LARGE or DA3-GIANT folder, input size; opts: max_views, slots, scale_mode, proc_res, no_pose
da3mv_put / da3mv_put_device         keyframe → ring slot (preprocessed once, stays on the GPU)
da3mv_run(n, slots, K, T_wc, ...)    depth / confidence [n][h][w] stay on the device (da3mv_depth_dev, da3mv_conf_dev);
                                     optional host copies; info = scale, GPU ms, host launches
da3mv_points(n)                      world points [n][h][w][3] (device, optional host copy)
da3mv_infer(...)                     put + run in one call
da3mv_select_views(n, T_wc, speed, target, k, opts)
                                     keyframe choice (host, no model): target first, then farthest camera centres with
                                     pairwise baseline ≥ min_baseline (default 5 cm), ≤ max_dist from the target,
                                     optical axes ≤ max_angle_deg, joint speed ≤ max_speed
da3mv_device_bytes / da3mv_weight_bytes   memory in use / resident weights
da3mv_step(rgb | rgb_dev, K, T_wc, k)      streaming: current frame + k-1 keyframes from an internal ring (below);
                                     depth / confidence of the current frame stay on the device
da3mv_stream_config / da3mv_stream_reset   keyframe policy (kf_min_dist 2 cm, kf_min_angle 8°, selection opts) / empty ring
```

**Streaming** (`da3mv_step`, for the live map): every frame is the current image plus up to k − 1 keyframes picked from a ring of `slots` keyframes (`da3mv_select_views` rules, current frame first). The per-view blocks before the first cross-view block do not depend on other views or on poses, so each keyframe's tokens after block `alt_start − 1` are cached once (4 MB per keyframe for LARGE) and only the current image is encoded; the cross-view blocks, the camera decoder of all views and the DPT head of the current view run per frame. The current frame becomes a keyframe (oldest slot replaced) when it is ≥ 2 cm or ≥ 8° from every keyframe in the ring. Metric scale is the same Umeyama fit to the FK poses (one view: last scale). The cached path gives bit-identical depth to the batch path with the same views (`rust/examples/mvstream`).

Memory: all device memory is taken once at open (no allocation per batch) with `cudaMallocAsync`; inside pam-infer the allocator is the core process pool (`Tensor::empty`, counted against `set_memory_limit`). Weights are resident in fp16 (matrices) and fp32 (biases, norms): LARGE 758 MB; with K = 4 the whole engine is 1.42 GB.

Conventions: `K` row-major 3×3 in input pixels, pixel centre = index + 0.5 (PAM `kin::Intr`); `T_wc` row-major 4×4, OpenCV camera (x right, y down, z forward) → world, metres; depth is the optical-axis distance.

Build alone: `cmake -S infer/da3mv -B infer/da3mv/build -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc && cmake --build infer/da3mv/build -j`. Weights: `~/pam/models/da3/DA3-LARGE`, `~/pam/models/da3/DA3-GIANT` (`config.json` + `model.safetensors` from Hugging Face `depth-anything/DA3-LARGE`, `depth-anything/DA3-GIANT`).

## Tools

| Tool | Does |
|---|---|
| `da3mv_parity <model> <ref dir> <views.json>` | layer-by-layer comparison with an official PyTorch fp32 dump (made once outside the repo) |
| `da3mv_bench <model> [K] [iters] [w] [h] [stream]` | latency of one K-view batch or one streaming step (CUDA graphs), memory |
| `da3mv_kbench` | kernel throughput (GEMM, conv, attention) |
| `rust/examples/mvdump` | picks K keyframes per evaluation frame of the demo recordings (FK poses, 0.23 s camera lag), writes the depth as a PAM `Da3File` (`DA3L0001`) |
| `da3mv_core_test <model> [K]` | `pam_open("da3mv")` + `pam_depth_mv` through pam-infer core, core pool usage |
| `rust/examples/mvstream <model> <episode> [K]` | streams a demo episode through `da3mv_step`: per-frame GPU time, keyframes, stream vs batch depth |
| `rust/examples/mveval` · `mvpeek` · `mvpose` | desk / eraser metrics from a depth file · height map of one frame · views + poses as JSON |

## Results (RTX 5070 Ti, shared with the running PAM live + replay servers)

**Parity** with the official PyTorch model (fp32, pose-conditioned, 5 real wrist keyframes of `eraser_1123/ep_000005` with FK poses), our fp16 engine:

| | DA3-LARGE | DA3-GIANT |
|---|---|---|
| depth, relative L2 · per-pixel p99 | 2.2e-4 · 1.3e-3 | 1.8e-4 · 6.0e-4 |
| confidence, relative L2 | 1.6e-3 | 2.0e-3 |
| camera decoder max abs | 1.9e-4 | 4.7e-4 |
| output features (4 layers), cosine | ≥ 0.99999 | ≥ 0.99998 |
| pose normalisation (C++ vs `api.py`) | 3e-7 | 3e-7 |
| Umeyama scale | 0.21923 vs 0.21918 | 0.20126 vs 0.20125 |

**Accuracy** on the PAM `depthcmp` frames (455 demo frames, eraser 72 × 27 × 12 mm, desk z = −0.015; eraser mask from the segmenter, desk AbsRel on held-out desk pixels at 0.10–0.35 m). MV = 8 keyframes from the same episode (farthest camera centres within 20 cm / 35°), FK poses with the 0.23 s lag, 504 × 378.

| Method | Desk AbsRel | Top height error mm (frame · episode median) | Size mm (median) |
|---|---|---|---|
| DA-V2 base + desk linear fit (PAM before) | 0.033 | 11.3 · 9.0 | 54 × 23 × 13 |
| DA-V2 base, FK plane × ratio | 0.033 | 8.7 · 5.3 | 58 × 24 × 15 |
| DA3 Metric-L single view (`da3.dl`), raw | 0.943 | 178 · 183 | — |
| DA3 Metric-L single view + desk fit | 0.046 | 23.7 · 20.5 | 30 × 23 × 13 |
| **MV DA3-LARGE, metric (Umeyama scale, no fit)** | 0.090 | 13.6 · 16.6 | 55 × 24 × 15 |
| **MV DA3-LARGE + desk linear fit** | **0.027** | 9.8 · 8.6 | 54 × 23 × 12 |
| MV DA3-LARGE, sharp keyframes only (< 0.3 rad/s) + fit | 0.029 | 10.6 · 9.3 | 50 × 23 × 12 |
| MV DA3-LARGE at 644 × 490 + fit | 0.029 | 10.0 · 9.6 | 53 × 24 × 12 |
| MV DA3-LARGE without pose conditioning + fit | 0.029 | 9.2 · 8.3 | 53 × 23 × 12 |
| MV DA3-GIANT, sharp keyframes + fit | 0.035 | 11.9 · 9.9 | 55 × 23 × 14 |

- Metric scale without any desk fit is unbiased (median desk ratio 1.005 over 786 frames) but varies ±10–20 % per batch (p10 0.88, p90 1.20): the keyframe baselines are only a few cm. With the FK desk fit, MV depth has the lowest desk error of all methods (0.027).
- The 12 mm eraser stays flattened (median top 3–4 mm above the desk after the fit) with every setting tried (sharper views, higher resolution, Giant, no pose conditioning); height and size are not better than DA-V2 with the FK-plane ratio.
- The official `api.py` applies the Umeyama scale as `depth /= scale`; that gives 4–5 m desks here. Multiplying (as the official benchmark code does) gives the unbiased desk ratio above.
- Keyframes with ≥ 5 cm pairwise baseline (`da3mv_select_views`, within 20 cm / 35°) are rare in the demo recordings (median 3 views per frame instead of 8); with the desk fit they give the same desk error (0.031) and eraser height error (10.6 mm). Larger baselines need dedicated viewing motions.
- GIANT is not more accurate on this data and is 1.5–3× slower; LARGE is the default.

**Speed** (one batch, CUDA graph; 640 × 480 input, 504 × 378 network; GPU shared with PAM live + replay, so p50 / best of 30; the best runs match the sum of isolated kernel times):

| K | DA3-LARGE | DA3-GIANT |
|---|---|---|
| 2 | 53 / 41 ms | 155 / 146 ms |
| 4 | 123 / 83 ms | 315 / 296 ms |
| 8 | 243 / 169 ms | 655 / 488 ms |
| stream, K = 4 (current + 3 cached keyframes) | 53 ms best (batch 83); 55–90 ms p50 on a demo episode with the PAM servers running | — |
| stream, K = 8 (current + 7 cached keyframes) | 129 ms best (batch 170) | — |

Device memory (weights + buffers): LARGE 1.42 GB at K = 4 (758 MB weights), 1.66 GB at K = 8; GIANT 3.31 / 3.69 GB. Per batch the host issues 3 + K calls (pose upload, K ring-slot copies, one graph launch of 704 nodes for LARGE K = 8, output resize) and copies 36 B × K up and down; depth stays on the device. Kernel throughput (`da3mv_kbench`, best of 20): GEMM 57–74 TFLOPS, 3×3 conv 26–62 TFLOPS, flash attention 75 TFLOPS (7,784 tokens) / 66 TFLOPS (8 × 973 tokens). Details: [BENCH.md](BENCH.md).

## License

Code in this folder follows the PAM repository license (`LICENSE.md`). It is an independent C++/CUDA implementation of the Depth Anything 3 architecture (ByteDance, Apache-2.0 code). The `DA3-LARGE` and `DA3-GIANT` weights are **CC BY-NC 4.0** (non-commercial use only); they are downloaded to `~/pam/models/da3/` and never committed.
