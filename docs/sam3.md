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

10 wrist frames from `data/calib/rec_*`, C-RADIOv4 `sam3` features from the official reference, score threshold 0.5 for text prompts. Desk objects marked by hand as boxes (24: 2 caps, 6 battery packs, 14 boxes, 1 calculator, 1 multi-tap); a hit is a mask whose box has IoU ≥ 0.4 with a marked box. "Other" masks lie on none of them (jaws, paper, cables, background). Time per frame from the backbone features (the RADIO backbone itself not included), GPU shared with another job; the `everything` rows were timed with the tracker's general decoder.

| masks from | masks / frame | recall (cap · battery · box · calculator · multi-tap) | other masks | ms / frame |
|---|---|---|---|---|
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

`ondevice` on the PC segments with C-RADIOv4 → SAM 3 (`pipeline/src/seg.rs`, `RadioSam3`): the RADIO backbone (`gpu::vit::Vit::open_at(…, 1152, 1152)`, the photo stretched like the official SAM 3 processor) gives the `sam3` adaptor output, and `Sam3::everything` runs a 32 × 32 point grid on it in batches of 64 points, with stability ≥ 0.9 instead of 0.95 (`RADIO_SAM3_AMG`). Only SAM 3's tracker neck and mask decoder are loaded (`Opts::everything`, no text prompts).

Every 20 keyframes and at the end `ondevice` logs the mean time per keyframe of each stage: RADIO (backbone and adaptor heads, GPU time), SAM 3 (image side, point decoding, NMS and the kept masks at photo size), names and identity. `sam3_run` prints the SAM 3 split per frame and `vit_dump` the RADIO split.

Time per photo on an RTX 3060 (640 × 480, 3 photos of `sms2`, 5 runs each, medians of two sittings), measured while the live server segments on the same GPU, which about doubles every number: RADIO 1021 ms (backbone 873, adaptor heads 150), SAM 3 746 ms (image side 40, 1024-point decoding 689, NMS and masks 14). Without interruption the GPU work of SAM 3 adds up to about 0.3 s (the shortest run of every kernel, from an `nsys` trace).

### Point grid size

The 10 marked wrist frames above, C-RADIOv4 `sam3` features from PAM's own RADIO port (identical results to the official reference features at 32 × 32: 22.6 masks per frame, 20/24), stability ≥ 0.9. The point decoding time grows with the number of points. Best IoU = mean over the 24 marked objects of the best mask box IoU.

| grid | points | masks / frame | recall | other masks | best IoU |
|---|---|---|---|---|---|
| 12 × 12 | 144 | 13.3 | 18/24 | 111 | 0.655 |
| 16 × 16 | 256 | 16.9 | **20/24** | 145 | 0.726 |
| 20 × 20 | 400 | 17.7 | 19/24 | 153 | 0.723 |
| 24 × 24 | 576 | 19.3 | 21/24 | 167 | 0.743 |
| **32 × 32 (default)** | 1024 | 22.6 | 20/24 | 201 | 0.723 |

On the marked frames 16 × 16 finds the same objects as 32 × 32 and drops background pieces; on the four desk recordings it loses three real objects (a second battery pack, a small LED device, and the calculator, which joins the notebook next to it). A second pass at 32 × 32 spacing inside the masks whose box is longer than 35 % of the photo width adds 180–550 points and 60–180 ms a keyframe and keeps the calculator joined; the full second pass (also inside low-score masks and outside every mask, 1276 points, 430 ms) separates it. Two other ways to spend fewer points, measured on the official reference features, match a uniform grid of the same size at extra cost, so the grid stays uniform: skipping grid points inside an already kept mask (32 × 32 processed coarse to fine: 489 points, 20/24, best IoU 0.691) and points at the centres of SLIC clusters of the SAM 3 image embedding (256 points: 20/24, best IoU 0.709; 529 points: 20/24, 0.722).

RADIO at 1152², same GPU, idle: 114 ms a frame (GPU: backbone 98 ms, the three adaptor heads and their copies to the host 16 ms; fp16 accumulation, [docs/identity.md](identity.md)). RADIO at 1024² or 896² with the `sam3` features resized to 72 × 72 is faster (115 · 83 ms with fp32 accumulation) but finds 16/24 and 15/24 marked objects. The backbone patch tokens (24 MB) go to the host only when `Vit::raw` asks for them.

### Point-grid kernels

The grid has its own decoder, `Net::points_image` (once per photo) and `Net::points_decode` (64 points at a time), with the kernels in `infer/sam3/src/points.cu`. The network and its weights are the ones of SAM 3's mask decoder (`Net::sam_decode`, used by the tracker); the order of the multiplications differs. Every point has its own copy of the 72 × 72 × 256 image tokens, and reading and writing those copies is what takes the time, so the kernels keep the number of passes over them low:

- **Attention without projecting the image tokens.** A point has 8 tokens and 8 heads, 64 rows. For token → image attention the score q · (Wk (x + pos) + bk) is computed as (Wkᵀ q) · x + q · T, where T = Wk pos + bk is a table made once per model, and the values as Wv (Σ p · x) + bv (`k_look`, `k_look_out`). Image → token attention is one product with 64 columns and a softmax over 8 (`k_prob`), then a product with Wo · v whose epilogue adds bias and residual and does the LayerNorm (`k_prob_out`). No projected copy of the image tokens is written.
- **First layer.** The image side is the same for all points: its projections are made once per photo, and the queries of 64 points run as one attention.
- **Masks only where they can be kept.** The predicted IoU comes from the tokens alone, before the upscaling. `k_gate` lists the points with a mask above the IoU threshold on the GPU, and only those are upscaled (766–919 of 1024 on 18 desk photos).
- **Upscaling in two kernels.** The first 2× step does skip, LayerNorm and GELU in its epilogue (`k_up1`); the second dots each output pixel's 32 channels with the hypernetwork vectors and writes the three masks (`k_up2_mask`).
- **One wait per photo.** All batches are queued; predicted IoU and stability counts come to the host once. The kept masks are decoded again instead of storing every candidate.
- Blocks that read a table shared by all points (T, first-layer input, skip features) run next to each other, so the table comes from the L2 cache. All these kernels except `k_look` accumulate products in fp16 over 32 terms and add those sums in fp32; GeForce tensor cores do that at twice the fp32-accumulate rate.

### Comparing two versions

`segbench` (`pipeline/src/bin/segbench.rs`) runs photos of recordings through RADIO → SAM 3 with the map's settings and compares two result folders mask by mask:

```
target/release/segbench run <dir> data/bench/desk/{sms2,body3,chain1}.mmf --every 150 --max 6 --feat   # masks (.seg), features, median ms
target/release/segbench run <dir2> <the same recordings and steps> --from <dir>                        # SAM 3 only, on the kept features
target/release/segbench cmp <dir> <dir2>                                                                # matched IoU, missed, extra
```

The point-grid decoder against `Net::sam_decode` with the same features, 48 photos of eight desk recordings (`sms2 body3 chain1 take5 cover_final fine1 recal1222n vanish`, `--every 150 --max 6`): of 636 masks 634 match at IoU ≥ 0.9, mean IoU 0.9998, lowest 0.983, largest score difference 0.004. Two masks are missing and two others appear, all within rounding of a threshold: a second mask of a 21 × 13 pixel screw hole on the gripper jaw, and three masks of which the other side keeps a near copy (IoU 0.97–0.99).

GPU memory in `ondevice`: SAM 3 1.7 GB beside the one RADIO pass at 1152².

## Sim gate by grid size

`arm/gate.sh desk clutter` with the 32 × 32 grid (fp32-accumulating RADIO) and the 16 × 16 grid (fp16-accumulating RADIO), 2026-12-22 (the memory takes 10 frames a second, so the frames that reach the segmenter differ with its speed). found = true objects matched, extra = map objects that match no true object (pieces and ghosts), xy · z = mean position error, names = right names of found.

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
