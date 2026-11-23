# pam-sam3 — SAM 3 text-prompted segmentation + tracker (hand-written CUDA)

Runs Meta SAM 3 (`facebook/sam3`, 848 M parameters) for PAM: open-vocabulary instance segmentation from text prompts
("eraser", "plastic bag", …) on wrist-camera frames, and the SAM 3 tracker (memory attention) to carry the masks between
detection keyframes. Pure C++17 / CUDA 12.8 (sm_120): `model.safetensors` is read directly and every op is a hand-written
kernel — tensor-core GEMM (`mma.sync`, cp.async pipeline) with fused epilogues and implicit-GEMM / pixel-shuffle convolutions,
FA2-style flash attention (any stride, additive bias, causal, head dim 16/32/64/256, separate value dim), fused RoPE, LayerNorm,
GroupNorm and the detector / tracker helpers. Every per-frame stage is a CUDA graph. Runtime dependency: the CUDA runtime
(+ nvJPEG through pam-infer core). Korean: [README.ko.md](README.ko.md). Speed and accuracy: [BENCH.md](BENCH.md).

## What it does

1. **Vision** — the PE ViT-L+ backbone (32 blocks, 1008² input, windowed + 4 global layers, 2D RoPE) and two FPN necks
   (detector, tracker). Input is resized exactly like the official processor (torchvision uint8 separable resize, int16 weights).
   Tracking frames run only the tracker neck.
2. **Text** — CLIP BPE tokenizer (C++) + 24-layer text encoder. Features are cached per prompt string, so a fixed desk vocabulary
   costs nothing after the first frame.
3. **Detection** (keyframe) — DETR encoder (6) fusing image and text, decoder (6, 200 queries, presence token, box refinement with
   box relative-position bias), dot-product scoring, pixel decoder; masks only for the queries kept by the score threshold.
   Score = sigmoid(logit) · sigmoid(presence). Prompts run in chunks of `max_prompts` in one batch.
4. **Tracker** (between keyframes) — each kept detection seeds a track (mask → SAM prompt encoder + mask decoder for the
   object pointer, memory encoder for the spatial memory). A tracking step runs memory attention over the track's memory
   (conditioning frames + up to `mem_frames − 1` recent frames + object pointers), the SAM mask decoder (best of 3 masks),
   and encodes the new memory. At the next keyframe detections are matched to tracks (same prompt, mask IoU at 288² > 0.5):
   matched tracks keep their id and get the detection as a new conditioning frame (at most 4), new detections start tracks,
   tracks missed for more than `keep_alive` keyframes are dropped.

For "segment everything", pass a generic prompt such as "object" (SAM 3 segments by concept).

## API

C ABI `include/sam3.h`; Rust crate `rust/` (`pam-sam3`, links through `pam-infer-sys`). Inside pam-infer the folder is also
registered as `pam_open("sam3")` (`pam_segment`, `pam_segment_frame` with `track` = 0 keyframe / 1 tracking step).

```text
sam3_open(dir, opts)                 models/sam3 folder; opts: max_prompts (4), max_objs (6), tracker (1), max_tracks (16), mem_frames (7),
                                     img (1008; 672 = fast detection-only), f16_accum (0), work_mb (0 = auto)
sam3_segment(rgb, w, h, prompts, thr)   keyframe: detection (+ track matching / seeding) → instances
sam3_track(rgb, w, h)                   tracking step → visible tracked instances
sam3_segment_dev(rgb_dev, …, track)     same on a device RGB buffer (no host copy)
sam3_free / sam3_reset_tracks / sam3_timing / sam3_gpu_bytes
```

`sam3_instance`: `prompt` (index into the prompt list), `score`, model box `box[4]` (xyxy pixels), mask bounding box
`x0,y0,x1,y1` (half-open), `track_id`, `mask` = (x1−x0)·(y1−y0) bytes (0/1, row-major) cropped to that box.
Masks follow the official post-processing: sigmoid → bilinear to the frame size → > 0.5.

```rust
let mut m = pam_sam3::Sam3::open("models/sam3", &pam_sam3::Opts::default())?;
let dets = m.segment(&rgb, 640, 480, &["eraser", "pen", "cable"], 0.5)?;   // keyframe (2–5 Hz)
let trk = m.track(&rgb, 640, 480)?;                                         // in between
```

Build (alone): `cmake -S infer -B target/sam3-build -DPAM_MODELS=sam3 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc -DCUDAToolkit_ROOT=/usr/local/cuda-12.8 && cmake --build target/sam3-build -j`.
Rust: build `pam-infer-sys` with `PAM_MODELS` containing `sam3` (e.g. `PAM_MODELS="pe;dino;sam3"`), then depend on `pam-sam3`.
Weights: `~/pam/models/sam3/` (`model.safetensors`, `vocab.json`, `merges.txt` from Hugging Face `facebook/sam3`, gated).

## Tools

| Tool | Does |
|---|---|
| `sam3_parity <models/sam3> <ref dir> <image root> [layers]` | compares against reference outputs (PAMT0001) made once outside the repo with HF transformers: layer by layer, end-to-end masks / scores, tracker propagation |
| `sam3_bench <models/sam3> <image.jpg> [iters] [mem_frames]` | latency per stage, kernel launches, H2D / D2H bytes, memory |
| `sam3_kern_test` | GEMM / attention kernels against CPU, and their throughput |

## Files

`src/gemm.cuh, gemm.cu` tensor-core GEMM + conv / deconv epilogues · `src/attn.cu` flash attention ·
`src/ops.cu` other kernels · `src/model.cpp` network (vision, text, detector, tracker) · `src/sam3.cpp` detection + tracker runtime ·
`src/tokenizer.cpp` CLIP BPE · `src/abi.cpp` C ABI + pam-infer registration.

## License

The SAM 3 weights and code are under the **SAM License** (Meta, last updated 2025-11-19; `models/sam3/LICENSE`):
a non-exclusive, worldwide, royalty-free licence to use, reproduce, distribute, copy, create derivative works of and modify the
SAM Materials. Redistribution of the materials or derivatives must be under the same agreement with a copy of it; publications
using them must acknowledge SAM; use must follow applicable law and trade controls (no ITAR / military, weapons, nuclear,
espionage uses); use must not involve or encourage reverse engineering of the materials by others; provided "as is", no warranty, no liability. Meta may terminate on
breach and may update the terms. This folder is a derivative work (a re-implementation of the inference code) and is distributed
under those terms; the weights live in `models/` (outside git).
