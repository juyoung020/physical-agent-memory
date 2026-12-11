# GPU kernels (`gpu/`)

`pam-gpu` holds PAM's own CUDA kernels. `gpu/build.rs` compiles `gpu/cuda/*.cu` with nvcc into a static library and links the static CUDA runtime.

## Build

- CUDA toolkit: `PAM_CUDA`, or `CUDA_PATH` when unset (CUDA 13.4 on the desktop).
- GPU architecture: `PAM_CUDA_ARCH` (default `120`, RTX 50 series).
- nvcc flags: `-O3 --fmad=false`. Multiply and add stay separate, so results follow the same arithmetic as the reference formulas. The host compiler (MSVC) gets `/Zc:preprocessor /utf-8`, which the CCCL headers need.

```sh
cargo build --release -p pam-arm   # builds pam-gpu as a dependency
```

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

## C ABI

| Function | Purpose |
|---|---|
| `pam_stereo_create(w, h)` | allocate buffers, capture both graphs |
| `pam_stereo_rgb(c)`, `pam_stereo_depth(c)` | pinned host buffers for RGB (w × h × 3) and depth (m, w × h) |
| `pam_stereo_observe(c, slot)` | record the photo in ring slot `slot` |
| `pam_stereo_refine(c, slot, nb, slots, rel, r, p, kh, kq, kf)` | correct the depth with `nb` neighbours, then record the photo in `slot` |
| `pam_stereo_destroy(c)` | free everything |

The safe wrapper is `gpu::Stereo` (`gpu/src/lib.rs`).
