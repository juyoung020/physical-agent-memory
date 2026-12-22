# SAM 3 (`infer/sam3`)

PAM's own CUDA port of SAM 3 (`facebook/sam3`, weights `models/sam3/model.safetensors`): text-prompt detection with instance masks. Code: `infer/sam3/src` (network `model.cpp`, runner `sam3.cpp`, C ABI `abi.cpp` / `include/sam3.h`), Rust wrapper `infer::sam3`.

## Backbone features in, masks out

`Sam3::segment_feat` (`sam3_segment_feat`) takes a backbone feature map instead of a photo: 72 × 72 tokens (raster order) × 1024 channels, the output of SAM 3's vision trunk. It runs SAM 3's own neck, text encoder, geometry encoder, detector and mask head. This is the slot where C-RADIOv4 replaces the trunk, as in the official RADIO + SAM 3 integration (`mranzinger/sam3-radio`, `replace_sam3_encoder`): RADIO's `sam3` adaptor output at a 1152 × 1152 input. `Sam3::trunk` returns SAM 3's own trunk output for the same slot.

The detector prompt is the 32 text tokens plus one geometry token: with no boxes or points, the geometry encoder's `cls` embedding passes `final_proj`, the prompt LayerNorm and three encoder layers that attend to the image features, as in the official `Sam3Image._encode_prompt`.

Prompts: `vocab/sam3_prompts.txt`. Score = sigmoid(logit) · sigmoid(presence) > 0.5; masks are the 288 × 288 logits bilinearly resized to the photo, > 0.

## Parity with the official reference

Reference: the official `sam3` package with the `sam3-radio` changes (`replace_sam3_encoder`, processor at 1152; `--skip-radio` = SAM 3 at 1008), CPU, fp32, the prompts above, 10 wrist frames from `data/calib/rec_*`. The port gets the reference's own trunk features, so the comparison covers the neck, prompt encoders, detector and mask head.

| trunk | threshold | reference masks | port masks matched | mask IoU mean / min | score max diff | box max diff |
|---|---|---|---|---|---|---|
| SAM 3 (1008) | 0.5 | 6 | 6, none extra | 0.9976 / 0.9952 | 0.0005 | 0.01 px |
| C-RADIOv4-SO400M `sam3` adaptor (1152) | 0.5 | 7 | 7, none extra | 0.9969 / 0.9914 | 0.0004 | 0.01 px |
| C-RADIOv4-SO400M `sam3` adaptor (1152) | 0.1 | 80 | 79 (one near the threshold missing), none extra | 0.9950 / 0.9680 | 0.036 | 2.9 px |

With the port's own trunk on the photo (fp16) the SAM 3 row is 6 of 6, IoU 0.9975, score max diff 0.0075.

Timing (RTX 5070 Ti, 640 × 480, 9 prompts): from features 150–330 ms per frame (neck, geometry token, detector, masks); the GPU memory pool is 2.6 GB.

## Masks without a prompt (`everything`)

`Sam3::everything` (`sam3_everything`) is the official class-agnostic path: SAM 3's SAM1 task (point prompts on the tracker's mask decoder, image embedding = tracker neck + `no_memory_embedding`) driven by an automatic point grid as in SAM 2's `SAM2AutomaticMaskGenerator` with its defaults and no crops: a `points_per_side`² grid (32), three masks per point, predicted IoU (after the sigmoid) > 0.8, stability (pixels with logit > +1 over pixels with logit > −1, on the logits resized to the photo) ≥ 0.95, then box NMS at IoU 0.7 with the predicted IoU as score. The input is the same backbone feature map as `segment_feat`.

## Prompt choice on the wrist camera

10 wrist frames from `data/calib/rec_*`, C-RADIOv4 `sam3` features from the official reference, score threshold 0.5 for text prompts. Desk objects marked by hand as boxes (24: 2 caps, 6 battery packs, 14 boxes, 1 calculator, 1 multi-tap); a hit is a mask whose box has IoU ≥ 0.4 with a marked box. "Other" masks lie on none of them (jaws, paper, cables, background). Time per frame from the backbone features (the RADIO backbone itself not included), GPU shared with another job.

| masks from | masks / frame | recall (cap · battery · box · calculator · multi-tap) | other masks | ms / frame |
|---|---|---|---|---|
| FastSAM-x (photo) | 13.2 | 18/24 (2/2 · 5/6 · 10/14 · 0/1 · 1/1) | 112 | 61 |
| "object" | 0 | 0/24 | 0 | 34 |
| "object", "small object", "item" | 4.8 | 4/24 (2/2 · 0 · 2/14 · 0 · 0) | 44 | 57 |
| `vocab/sam3_prompts.txt` (9) | 0.7 | 7/24 (0 · 0 · 6/14 · 1/1 · 0) | 0 | 119 |
| 12 desk nouns | 0.8 | 7/24 (0 · 0 · 6/14 · 1/1 · 0) | 0 | 160 |
| `vocab/indoor.txt` names (131) | 9.0 | 10/24 (0 · 2/6 · 7/14 · 1/1 · 0) | 69 | 2446 |
| `everything`, 16 × 16 points | 5.9 | 11/24 (2/2 · 3/6 · 5/14 · 0 · 1/1) | 46 | 370 |
| `everything`, 32 × 32 points | 7.8 | 14/24 (2/2 · 5/6 · 6/14 · 0 · 1/1) | 62 | 1500 |
| `everything`, 48 × 48 points | 9.2 | 13/24 | 76 | 1450 |
| `everything`, 64 × 64 points | 10.2 | 14/24 | 85 | 2550 |
| `everything`, 32 × 32, predicted IoU > 0.7 | 8.4 | 14/24 | 68 | 650 |
| `everything`, 32 × 32, stability ≥ 0.92, IoU > 0.75 | 19.0 | 18/24 | 168 | 660 |
| **`everything`, 32 × 32, stability ≥ 0.9 (default in the map)** | 22.6 | **20/24** (2/2 · 6/6 · 11/14 · 0 · 1/1) | 201 | 665 |
| `everything`, 16 × 16, stability ≥ 0.9 | 16.9 | 20/24 (2/2 · 6/6 · 11/14 · 0 · 1/1) | 145 | 113 |
| `everything`, 32 × 32, stability ≥ 0.9, IoU > 0.7 | 26.7 | 20/24 | 240 | 670 |
| `everything`, 32 × 32, stability ≥ 0.85, IoU > 0.6 | 42.5 | 23/24 (2/2 · 6/6 · 14/14 · 0 · 1/1) | 387 | 700 |

## In the live map (default segmenter)

`ondevice` on the PC segments with C-RADIOv4 → SAM 3 when `models/sam3` and `models/radio/C-RADIOv4-SO400M/adaptors.safetensors` are present (`pipeline/src/seg.rs`, `RadioSam3`): the RADIO backbone (`gpu::vit::Vit::open_at(…, 1152, 1152)`, the photo stretched like the official SAM 3 processor) gives the `sam3` adaptor output, and `Sam3::everything` runs a 32 × 32 point grid on it in batches of 16 points, with stability ≥ 0.9 instead of 0.95 (`RADIO_SAM3_AMG`). Only SAM 3's tracker neck and mask decoder are loaded (`Opts::everything`, no text prompts). `--seg models/fastsam/FastSAM-x.safetensors` selects FastSAM-x.

Every 20 keyframes and at the end `ondevice` logs the mean time per keyframe of each stage: RADIO (backbone and adaptor heads, GPU time), SAM 3 (image side, point decoding, NMS and the kept masks at photo size), names and identity. `sam3_run` prints the SAM 3 split per frame and `vit_dump` the RADIO split.

Replays of the four desk recordings (RTX 5070 Ti, nothing else on the GPU, no per-frame tracking pass): RADIO 115 ms (backbone 97, adaptor heads 18), SAM 3 310 ms (image side 9, 1024-point decoding 288, NMS and masks 13), names and identity 8 ms. With 16 × 16 points SAM 3 takes 98 ms.

### Point grid size

The 10 marked wrist frames above, C-RADIOv4 `sam3` features from PAM's own RADIO port (identical results to the official reference features at 32 × 32: 22.6 masks per frame, 20/24), stability ≥ 0.9. RTX 5070 Ti with nothing else on the GPU, median of the 10 frames; "points" is the point decoding, "total" adds the image side (6 ms) and NMS with the kept masks (8–16 ms). Best IoU = mean over the 24 marked objects of the best mask box IoU.

| grid | points | masks / frame | recall | other masks | best IoU | points ms | total ms |
|---|---|---|---|---|---|---|---|
| 12 × 12 | 144 | 13.3 | 18/24 | 111 | 0.655 | 47 | 61 |
| 16 × 16 | 256 | 16.9 | **20/24** | 145 | 0.726 | 83 | 100 |
| 20 × 20 | 400 | 17.7 | 19/24 | 153 | 0.723 | 127 | 145 |
| 24 × 24 | 576 | 19.3 | 21/24 | 167 | 0.743 | 183 | 202 |
| **32 × 32 (default)** | 1024 | 22.6 | 20/24 | 201 | 0.723 | 331 | 352 |

On the marked frames 16 × 16 finds the same objects as 32 × 32 and drops background pieces; on the four desk recordings it loses three real objects (a second battery pack, a small LED device, and the calculator, which joins the notebook next to it), see [docs/objects.md](objects.md). A second pass at 32 × 32 spacing inside the masks whose box is longer than 35 % of the photo width adds 180–550 points and 60–180 ms a keyframe and keeps the calculator joined; the full second pass (also inside low-score masks and outside every mask, 1276 points, 430 ms) separates it. Two other ways to spend fewer points, measured on the official reference features, match a uniform grid of the same size at extra cost, so the grid stays uniform: skipping grid points inside an already kept mask (32 × 32 processed coarse to fine: 489 points, 20/24, best IoU 0.691) and points at the centres of SLIC clusters of the SAM 3 image embedding (256 points: 20/24, best IoU 0.709; 529 points: 20/24, 0.722).

RADIO at 1152², same GPU, idle: 114 ms a frame (GPU: backbone 98 ms, the three adaptor heads and their copies to the host 16 ms; fp16 accumulation, [docs/identity.md](identity.md)). RADIO at 1024² or 896² with the `sam3` features resized to 72 × 72 is faster (115 · 83 ms with fp32 accumulation) but finds 16/24 and 15/24 marked objects. The backbone patch tokens (24 MB) go to the host only when `Vit::raw` asks for them.

### Point-grid kernels

The point decoder projects the image side of the first layer once per image, builds the grid tokens once, checks stability only for masks past the IoU threshold and decodes the kept masks again instead of storing every candidate. The image tokens' layer norm, f32 residual copy and position add run as one kernel, and so do the upscaling layer norm and GELU; their output is byte-identical to the separate kernels (32 × 32, idle RTX 5070 Ti: 378 → 352 ms a frame). For the grid the decoder makes only the three multimask outputs (no single-mask output, object score or object pointer), computes the hypernetwork vectors first and lets the second 2× upscaling write the masks directly: its epilogue dots each output pixel's 32 channels with the hypernetwork vectors instead of writing the 288² × 32 map (`deconv2_mask`). The masks stay byte-identical on the 10 marked frames, and the 1024-point decoding takes 282 ms instead of 327. Batches of 32 points give the same bytes in 319 ms with 0.4 GB more GPU memory (5 % on an RTX 3060).

GPU memory in `ondevice`: about 4.7 GB with RADIO → SAM 3 (SAM 3 about 1.8 GB, the 1152 RADIO pass and the identity RADIO pass the rest), 1.9 GB with FastSAM-x.

## Sim gate, FastSAM-x and C-RADIOv4 → SAM 3

`arm/gate.sh desk ring` (identity on; mix1 could not be scanned: the scan path found no reachable poses). found = true objects matched, extra = map objects that match no true object (pieces and ghosts), xy · z = mean position error, names = right names of found, acc · comp · F = map surface accuracy (median), completeness and F-score at 2 cm.

| scene | depth | segmenter | found | extra | xy mm | z mm | names | acc mm | comp 2 cm | F 2 cm |
|---|---|---|---|---|---|---|---|---|---|---|
| desk | true | FastSAM-x | 10/10 | 2 | 10 | 8 | 9/10 | 2.0 | 0.994 | 0.997 |
| desk | true | RADIO → SAM 3 | 8/10 | 3 | 16 | 15 | 8/8 | 2.0 | 0.994 | 0.997 |
| desk | model | FastSAM-x | 9/10 | 4 | 28 | 22 | 7/9 | 2.2 | 0.976 | 0.964 |
| desk | model | RADIO → SAM 3 | 10/10 | 3 | 20 | 19 | 8/10 | 2.2 | 0.975 | 0.963 |
| ring | true | FastSAM-x | 8/10 | 8 | 32 | 9 | 4/8 | 2.1 | 0.965 | 0.982 |
| ring | true | RADIO → SAM 3 | 8/10 | 10 | 32 | 9 | 4/8 | 2.1 | 0.969 | 0.984 |
| ring | model | FastSAM-x | 8/10 | 9 | 36 | 22 | 4/8 | 2.5 | 0.769 | 0.816 |
| ring | model | RADIO → SAM 3 | 7/10 | 15 | 30 | 23 | 3/7 | 2.5 | 0.774 | 0.818 |

Time per frame in these runs (GPU shared with other jobs): RADIO 264–410 ms, point grid 710–1206 ms. The point grid's GPU kernels for one frame take about 360 ms (Nsight Systems, batches of 16 points).

`arm/gate.sh desk clutter` with the 32 × 32 grid (fp32-accumulating RADIO) and the 16 × 16 grid (fp16-accumulating RADIO), 2026-12-22, same columns as above (the memory takes 10 frames a second, so the frames that reach the segmenter differ with its speed):

| scene | depth | grid | found | extra | xy mm | z mm | names |
|---|---|---|---|---|---|---|---|
| desk | true | 16 × 16 | 10/10 | 6 | 12 | 8 | 10/10 |
| desk | true | 32 × 32 | 10/10 | 4 | 10 | 8 | 10/10 |
| desk | model | 16 × 16 | 10/10 | 9 | 17 | 16 | 9/10 |
| desk | model | 32 × 32 | 10/10 | 7 | 17 | 15 | 9/10 |
| clutter | true | 16 × 16 | 16/18 | 8 | 10 | 8 | 14/16 |
| clutter | true | 32 × 32 | 16/18 | 8 | 10 | 7 | 16/16 |
| clutter | model | 16 × 16 | 16/18 | 6 | 20 | 18 | 13/16 |
| clutter | model | 32 × 32 | 16/18 | 6 | 21 | 18 | 14/16 |
