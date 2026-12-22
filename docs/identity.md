# Object identity (C-RADIOv4 features, tracks, galleries)

How `ondevice` decides that a mask in this frame is the same thing as an object it already remembers, also after the object was moved. Code: `pipeline/src/ident.rs` (features, tracks, overlay), `pipeline/src/maps.rs` (association, merge, galleries, moved-object links), `gpu/cuda/radio.cu` · `gpu/cuda/vit.cuh` · `gpu/src/vit.rs` (the backbone).

The design follows TrackGraph (NTNU ARL `instance_tracking` + `trackgraph`): 2D tracks keep a mask's id from keyframe to keyframe, the 3D memory checks that a track still lands on the same surface, and a per-object appearance gallery re-identifies an object that left its place.

## Backbone

`--vit <spec>` picks the feature model (`--vit off` turns identity off). The default is the backbone with the DINOv3-7B adaptor head, whose per-patch output (the official teacher space, 4096 wide) is the track and appearance feature: `models/radio/C-RADIOv4-SO400M/model.safetensors+…/adaptors.safetensors@dino_v3_7b#dino_v3_7b`. The spec is `<backbone>[+<adaptors>][@<teacher>,…][#<teacher>]`:

- `<backbone>`: the Hugging Face C-RADIOv4-SO400M `model.safetensors` (backbone only: ViT 1152 wide, 27 blocks, 16 heads of 72).
- `+<adaptors>`: a safetensors file with the per-teacher adaptor heads, converted by `pam-arm models fetch` from the training checkpoint in the same Hugging Face repository (`c-radio_v4-so400m_half.pth.tar`, read by byte ranges: `state_dict._feature_projections.<teacher>` → `adaptor.<teacher>.feat.*`, `state_dict._heads.<teacher>` → `adaptor.<teacher>.head.*`, F32 → F16, `models/radio/C-RADIOv4-SO400M/adaptors.safetensors`). With it every forward pass also gives, per teacher, the per-patch projection and the summary vector: `siglip2-g` (1536, an attention head: two transformer blocks with layer scale, then an MLP), `dino_v3_7b` (4096), `sam3` (1024). The teacher order is the cls token order (0, 1, 2).
- `@<teacher>,…`: load only these teachers' heads (the others are not run).
- `#<teacher>`: track and appearance features come from that teacher's per-patch projection instead of the backbone patch tokens.

Track propagation reads the unit features and the two reference frames in fp16 (half the memory traffic of fp32).

The port is hand-written CUDA on the safetensors weights (`gpu/cuda/radio.cu`, shared kernels in `gpu/cuda/vit.cuh`): tensor-core GEMM (`gemm.cuh`), a fused flash-attention kernel templated on the head size (72-wide heads padded to 80), LayerNorm and GELU MLPs with fp16 activations and an fp32 residual stream. The tensor cores accumulate in fp16 (twice the fp32-accumulate rate on GeForce GPUs): each GEMM folds every 32-wide k tile into fp32, and attention folds Q·Kᵀ and each 64-key block of P·V into fp32; against fp32 accumulation the `sam3`, `dino_v3_7b` and `siglip2-g` outputs keep a per-patch cosine ≥ 0.9999 at 1152² (three wrist photos), and the 1152² backbone takes 98 ms instead of 132 ms on an RTX 5070 Ti. Input `rgb / 255` normalised with the checkpoint's `input_conditioner`, linear patch embedder, the 128 × 128 position grid resized bilinearly to a max(rows, cols) square and cut to the top-left rows × cols (the reference CPE path at inference), 10 cls/register tokens, 27 pre-norm blocks (GELU MLP 4304, LayerNorm eps 1e-6); adaptor MLPs are `fc1 → (LN → GELU → Linear, residual) × n → LN → GELU → Linear` (eps 1e-5). It runs at the photo's own size (640 × 480 → 40 × 30 patches).

Rust API (`gpu::vit::Vit`): `open(spec, w, h)`, `run(rgb)` → unit-length track features `[ph · pw][dim]`, `raw()` → backbone patch tokens, `heads()` → per teacher `feat` (`[ph · pw][fdim]`, raw) and `summary` (`[sdim]`, raw), `keep(slot)` and `prop(nref, r)` for track propagation. `cargo run --release -p pam-gpu --example vit_dump -- <spec> <rgb8 file> <w> <h> <out> [n]` writes the features and every head output and times `n` runs.

**Parity** with the official model, fp32 on the CPU in a throwaway environment outside the repository. The official usage is `torch.hub.load('NVlabs/RADIO', 'radio_model', <checkpoint>, adaptor_names=[...])` and `model(rgb / 255)` (the model applies its own input conditioner; `get_nearest_supported_resolution` keeps 640 × 480 as it is, so the port runs at the photo size like the official model). Three wrist photos (`rec_1797748402` frame 30, `rec_1797681090` frame 10, `rec_1797694824` frame 20), per-patch cosine (min over the three photos, mean ≥ 0.99999 everywhere):

| output | min cosine | max abs error / max abs value | summary cosine |
|---|---|---|---|
| backbone patch tokens | 0.988 (0.9998 · 0.988 · 0.9999) | — | — |
| `dino_v3_7b` | 0.9989 | 0.010 | 1.0000 |
| `sam3` | 0.989 | 0.022 | 1.0000 |
| `siglip2-g` | 1.0000 | 0.0025 | 1.0000 |

The lowest values are single patches of one photo (fp16 activations); the means are 1.0000. `siglip2-g` was checked against the adaptor modules of the reference code (`AttnFDHead`) on the checkpoint's `_feature_projections` / `_heads` weights applied to the official backbone output, one photo.

Deviations from the official usage: none in preprocessing, resolution or the adaptor maths; activations are fp16 with fp32 residuals (the numbers above).

**SAM3 input size.** `Vit::open_at(spec, w, h, nw, nh)` runs the photo at another size, resized on the GPU exactly like the official SAM3 processor (`sam3-radio` `Sam3Processor`: torchvision `v2.Resize` on the u8 photo, antialiased bilinear, horizontal then vertical pass with 14-bit integer weights and u8 rounding in between; bit-identical to torchvision on the wrist photos). At 1152 × 1152 (72 × 72 patches) the raw `sam3` per-patch output is the trunk feature map SAM3's neck takes. Against the official fp32 model on the same ten wrist frames (`rec_1797676668` 8 · 18, `rec_1797681090` 8 · 20, `rec_1797694824` 5 · 15 · 25, `rec_1797748402` 10 · 30 · 45): per-patch cosine mean 0.99999, min 0.9939, max abs error / max abs value ≤ 0.036. A plain bilinear resize with one rounding (±1 on 10 % of the pixels) dropped the min cosine to 0.87, so the resize follows torchvision to the bit. 296 ms a frame at 1152 × 1152 with all three heads (GPU shared with a running gate).

**Speed and memory** (RTX 5070 Ti, 640 × 480, the GPU shared with other work):

| spec | forward | propagation (2 reference frames, radius 12) | GPU memory |
|---|---|---|---|
| backbone (default) | 26.5 ms | 5.3 ms | 1.14 GB |
| backbone + DINOv3 adaptor as track features | 29.5 ms | 17.0 ms | 1.24 GB |
| backbone + all three adaptors | 66.7 ms | — | 1.53 GB |

## One RADIO pass for masks and identity

With the RADIO → SAM 3 segmenter (`seg.rs` `RadioSam3`) the segmenter's RADIO run, the photo stretched to 1152 × 1152, also gives the identity features: its spec selects the `dino_v3_7b` head (`#dino_v3_7b`), and right after the run `ident::from_vit` pools the head's 72 × 72 unit features 2 × 2 into a 36 × 36 grid (mean, unit length again) and propagates track labels on that grid (`gpu::vit::Prop`, `gpu/cuda/prop.cu`, radius 6 patches = the same share of the photo as radius 12 on the 40 × 30 grid) (`SegRaw::look` → `Frame::look`). A photo pixel (x, y) falls in patch (x · 36 / w, y · 36 / h). The identity side then loads and runs no RADIO of its own. When the masks come from a file (`--seg-cache`) identity loads its own RADIO at the photo size (640 × 480, 40 × 30 patches) on first use and runs it on the `look` thread.

On the four real recordings with RADIO → SAM 3 masks (stability 0.9, no mask cache):

| | identity features | RADIO passes a frame | identity cost a frame | id switches / object / min (four recordings) | mean |
|---|---|---|---|---|---|
| shared (default) | segmenter's 1152² pass, 72 × 72 | 1 | propagation 68–70 ms (11.6–11.9 ms after pooling to 36 × 36) | 1.33 · 3.02 · 1.49 · 0.47 | 1.58 |
| own | second RADIO at 640 × 480, 40 × 30 | 2 | RADIO 257–294 ms + propagation 16–18 ms, +1.2 GB GPU | 1.13 · 2.67 · 0.99 · 0.44 | 1.31 |

The shared pass switches ids slightly more often (1.58 vs 1.31 a minute per object) and saves a second RADIO (about 270 ms a frame on the busy GPU) and 1.2 GB of GPU memory; it is the default because one RADIO pass is what the live pipeline can afford.

## Following objects between masks (`--follow <w>x<h>`)

A keyframe takes seconds on a slow GPU, so `pipeline/src/follow.rs` runs the same label propagation on every camera frame it can keep up with. `gpu::vit::Vit::share` makes a second instance of the segmenter's RADIO on the same weights at a small size (buffers and stream of its own, only the `dino_v3_7b` patch head); its features equal those of a separately opened model. After each keyframe the patches its masks cover get their object ids; every later frame takes labels from that keyframe, the mean patch shift gives the object's shift in the photo, and depth gives its place. While the camera rests, an object whose own pixels did not change stays put. While the camera moves no new motion is given (pose error looks like object motion). A shift counts only when the object's patches moved together, are about as many as before, match well, and their new place changed; a hand over an object scatters its labels and fails this. An object is gone when no shift counts, its place changed, and nothing (a hand) came nearer to the camera around it, three frames in a row. The result goes to the viewer with the live stream and, once the place has rested for a few frames, into the memory before the next keyframe's masks.

Checked on the real desk: a 30 s arm sweep moved no object (14 false moves before), and a recording of a hand moving a bolt gave no false move; the bolt itself (1-3 patches) was not followed. Following a larger object moved by hand has not been measured yet, so the option stays off by default.

RTX 3060, live desk, GPU shared with the segmenter and another job: 320x240 runs 5-8 times a second (108-154 ms a frame).

## Names from the same RADIO pass

`--embed radio` (the default on the PC; `off` leaves objects unnamed) names objects from the segmenter's RADIO run as well, so one RADIO pass a keyframe gives masks, identity and names. The Pi 5 board names objects with a SigLIP2-base photo encoder on its NPU (`--embed <file>.dxnn`).

**Official usage.** RADIO's zero-shot path (NVlabs/RADIO README, `examples/zero_shot_imagenet.py`) compares the `siglip2-g` adaptor's summary with the SigLIP2-giant (`google/siglip2-giant-opt-patch16-384`) text embedding `encode_text(tokenizer(texts), normalize=True)`, by cosine. The summary is one vector for the whole photo; the adaptor's per-patch output is the teacher's last-layer patch tokens, the tokens SigLIP2's own pooling head (`vision_model.head`, a multihead attention pooling with one learned probe query, 16 heads, then LayerNorm and a residual MLP) turns into its image embedding.

**Per mask.** `ident::from_vit` (on the segmentation thread, right after SAM 3) runs that teacher pooling head on the `siglip2-g` patches each mask covers (72 × 72 grid, a patch weighted by the share of it the mask covers): `embed::region::Map::pool`. With one probe query the key projection folds into one 1536-wide vector per head (`(W_kᵀ q_h) · x / √96`, computed once per frame for all patches), and the value projection is applied once to each head's weighted mean. The vector (unit length) goes to the mask's `Look::sig`; the memory adds it to the object's mean with weight = mask pixels off the jaw (masks more than `JAW_MAX` jaw are skipped) and to the gallery record (`Rec::sig`). Names, `name_p`, the size prior (`vocab/sizes.txt`), locking, the structural check and `objects/O<id>_emb.bin` then work as before (`embed.rs`), in 1536 dimensions, with the SigLIP2-giant `logit_scale` (e^4.685 = 108.3) and `logit_bias` (−15.98).

**Files:**
- `models/siglip2-g/vision_head.safetensors`: `vision_model.head.*`, `logit_scale`, `logit_bias` (F32, 113 MB), read at start; `pam-arm models fetch` copies these tensors out of the Hugging Face checkpoint's two safetensors files by byte ranges.
- `vocab/siglip2-g/indoor.voc`, `vocab/siglip2-g/structural.voc` (in the repository, 0.9 MB, 141 names): the `vocab/indoor.txt` and `vocab/structural.txt` lists encoded by the SigLIP2-giant text tower with the sentence rules of `sgview --encode-vocab` (six "a photo of a {}." templates averaged, plus the description lines), text canonicalised as the official `SigLIP2WrappedTokenizer` does (lower case, punctuation removed, Gemma tokenizer, padded to 64). The text tower used for this matches Hugging Face `SiglipTextModel` (pooled output cosine 1.0000, max abs error 3e-6). `vocab/siglip2-g/phrases.voc` holds `vocab/phrases.txt` encoded the same way (viewer text search). `pam-arm models` checks these files by size and sha256 (`arm/src/models/mod.rs`): a re-encoded `.voc` goes in together with its new size and sha256 there, or `pam-arm scan` / `view` stop with "missing".

**Checks.**
- `cargo test -p ondevice region`: the folded pooling equals the official `nn.MultiheadAttention` pooling head on the same tokens (cosine > 0.99999).
- `PAM_SIGDBG=1` logs, per keyframe, the cosine between the pooling head over all 72 × 72 patches and RADIO's own `siglip2-g` summary: 0.85–0.89 on the real recordings. The plain mean of the patches gives about 0.0, and LayerNorm (`post_layernorm`) before the head gives 0.05–0.11, so the patch output is the head's input space and the rest of the gap is between the student and the teacher.

**Names on the four real recordings** (each shown object judged by eye from its photo and mask; objects that cannot be told are left out; same segmenter and replay command, only `--embed` differs):

| recording | RADIO `siglip2-g` | SigLIP2-base photo encoder |
|---|---|---|
| rec_1797676668 | 3/3 | 0/3 |
| rec_1797681090 | 8/8 | 1/9 |
| rec_1797694824 | 3/7 | 6/8 |
| rec_1797748402 | 7/9 | 2/10 |
| all | 21/27 (78 %) | 9/30 (30 %) |

RADIO names the charger, cables, cardboard box, tube and papers that SigLIP2-base called battery, toy car, mouse, glass, bag, speaker, wallet and knife; the blue bottle cap of `cap260` and of the twin is `bottle cap` (raw cosine 0.042 against 0.027 for `plate`). Wrong RADIO names: a cardboard box, a box piece and a battery pack under paper read as `paper`, boxes under a cable as `cable`, the keypad as `toaster`. The 1225-name table, names without descriptions, a stricter (≥ 0.5) or widened (one patch) mask, and mixing in the pooled box around the mask change none of these. The RADIO column uses the size prior of [objects.md](objects.md#names) (longest side and flat ratio). Re-picking the names of one replay's objects from their stored vectors: 23/28 with this prior, 22/28 with none, 16/28 with a thinnest-side range added.

**Lab desk** (two memory folders from the lab PC and a pen sweep, names re-picked from the stored object vectors): the bolt reads `screw` / `bolt` (was `bottle cap` / `screwdriver`), the toothpaste tube `toothpaste` (was `battery`), cable plugs `cable` and paper strips `paper` (were `charger` and `box`), the pen `pen` (cosine 0.104 against marker 0.080). Pieces of a keyboard read `keys` or `keypad` (keyboard's lower size bound is 28 cm). Small pieces of a knife handle or a battery score under cosine 0.03 for every name and stay unreliable.

**Sim gate** (`arm/gate.sh desk ring`, names right per row, same build, only the name source differs): RADIO 10/10 · 10/10 · 4/8 · 4/7 (desk gt · desk model · ring gt · ring model), SigLIP2-base 8/10 · 8/10 · 4/8 · 4/7. RADIO names are not locked ([objects.md](objects.md#names)); with locking they were 7/10 · 5/10 · 2/8 · 2/7.

**`cap260`** (real stream, 2591 keyframes, the same objects in both runs): of the eight objects that can be told, RADIO names 7 (bottle cap, calculator, battery, cable, charger, charger box, cup) and SigLIP2-base 4 (it calls the charger `camera`, the charger box `router`, the cup `speaker`); both miss a black terminal block (`bottle cap` / `phone`).

**Cost** (RTX 5070 Ti shared, 640 × 480 photos, every frame segmented): the pooling runs on the GPU (`gpu/cuda/sigpool.cu`, `gpu::sigpool`, fp32) straight on the segmenter's `siglip2-g` output in device memory (`Vit::head_dev`): per-patch logits, one block per mask and head for the weighted mean, then tiled fp32 GEMMs for the value, output and MLP layers of all masks together (weights 94 MB, uploaded once). On the four recordings a keyframe's masks (6–45) take 2.0–2.4 ms including the CPU mask-to-patch cover, against 66–94 ms for the same pooling on the CPU; the GPU vectors match the CPU ones at cosine ≥ 0.999996 on every mask (`PAM_SIGDBG=1` logs the lowest per keyframe). The CPU path (`Map::pool_many`) runs when the GPU copy is missing. The main thread is unchanged (median 5–7 ms a frame). The SigLIP2-base encoder no longer runs (35 ms of CPU per object photo, 570 photos on `cap260`). GPU memory: the 94 MB of pooling weights plus about 30 MB of work buffers; the segmenter's RADIO already computed the `siglip2-g` head.

**Text search.** With `--embed radio` the viewer (`--serve`) searches the 1536-wide object vectors with SigLIP2-giant text vectors made ahead of time, so no text tower is loaded: the name table (`vocab/siglip2-g/indoor.voc`) and a phrase table (`vocab/siglip2-g/phrases.voc`, the 381 English and Korean desk phrases of `vocab/phrases.txt`: colours, synonyms, parts, common desk things), both encoded with the name sentences. A query is looked up as written, without a leading article and without a plural ending; a query in neither table is matched by letters against the shown names. Picture threshold: cosine 0.05 (p = sigmoid(108.33 · cos − 15.98) ≥ 2.6e−5) for Latin and Hangul queries. On the four real recordings, querying each judged object's name (15 queries): the right object comes first 14 times with the English name table and 13 times with the Korean phrase; right objects sit at median cosine 0.053–0.064, the others at 90th percentile 0.045–0.057. The query is also read as a name (query vector × name vectors): a name query stands 0.18–0.30 above the median name (`충전기` → charger, `power adapter` → charger, `coffee mug` → cup · mug), a query that names nothing in the table 0.08–0.09.

## Tracks (`ident.rs`)

Every frame goes through the backbone once.

- **Keyframe** (a frame the segmenter ran on): each mask's prototype is the coverage-weighted mean of the patch features under it (jaw pixels from the self mask left out), unit length. Masks are matched to live tracks by `0.5 · IoU + 0.5 · cosine` (IoU against the track's propagated patches ≥ 0.15, score ≥ 0.35), best pairs first; an unmatched mask starts a new track. A matched track's prototype follows the mask by EMA (α 0.2), not from masks the jaws cover by 30 % or more. A track that finds no mask stays for 4 keyframes (an object behind the jaws keeps its track and its colour when it comes back).
- **Other frames**: track labels are carried over from the last keyframe and the previous frame: for every patch the 5 most similar patches within 12 patches in those two frames vote (softmax, temperature 0.2), on the GPU (`k_prop`).
- With `PAM_OVERLAY_DIR` the overlay writes each mask's track beside the memory object it went into.

Masks come from the segmenter interface (`seg::Segmenter`, after `seg::drop_self`), so any segmenter's keyframe masks work.

## Galleries

Each object keeps up to 6 appearance records (`Rec`): the backbone prototype, the SigLIP2 photo vector of the same object (filled when the embedding thread delivers it), the viewing direction (camera → object) and the record's quality (jaw share, mask pixels). A record is added only for a mask with under 30 % jaw pixels and at least 400 pixels, and only when its cosine to every record is below 0.85 (a new view); when the gallery is full the weakest record (pixels × (1 − jaw share)) is replaced by a better one. An object with no record yet keeps its first record whatever its size (a piece seen only small still has an appearance for re-identification), and a record of the same view (cosine ≥ 0.85) is replaced when a better one (more pixels, less jaw) arrives.

## Association and merge (`maps.rs`)

### Which record a detection belongs to

For a keyframe mask lifted to 3D, every record whose surface it touches is weighed: the log of how much more likely the detection is if it
shows that object than if it shows another one (`same::attach`). Touching means within the depth error, 4 mm + 1 % of the camera distance.

| evidence | distribution |
|---|---|
| share of the detection's points that lie on the record's surface | beta-binomial, one for the same object, one for another |
| share of the record's surface the detection covers | beta-binomial |
| appearance: DINOv3 and SigLIP2, best stored view | two-covariance model per sensor (`same::log_odds`, `vocab/identity/same.bin`); no vector, no evidence |
| the record already took another detection of this frame, and the share of the smaller mask inside the other | log ratio, beta-binomial |

Both shares are counted over all points and all surface cells, so the result does not depend on a choice of points. Neighbouring points lie on or
off a surface together, so a share weighs like 64 independent looks, not like thousands.

Candidates are exactly the records with a surface cell within that distance of one of the detection's points, found through the cell index.

**Each detection takes its own best record.** Every detection of a frame first picks the record that fits it best (`Memory::assign`). Where
several pick the same one, the best of them has it. The others are weighed again, now with their mask's overlap with the detection that has the
record (`Memory::record_of`): a handle inside the whole cup's mask joins the cup, a neighbour with a separate mask goes to another record or
becomes a new object.

**What the look model was fitted on.** `vocab/identity/same.bin` was fitted on lap 1 of the Meridian dynamic2 sequence only: 189 objects that never change, each seen at least twice, 2289 views; no frame of lap 2, no object after a move, no desk scene, no real recording. The lap 2 views of the office objects are new to it, the objects themselves are known from lap 1. On objects left out of the fit it separates same from different with an area under the curve of 0.992 between two halves of lap 1, 0.967 between views more than 30° apart and 0.949 on the simulated desk scenes, which it has never seen.

**Where the values come from.** The distributions and the weight of each evidence are in `vocab/identity/attach.json`, fitted on the live records
of the Meridian static sequence, lap 1 (nothing moves there): 4182 detection-record pairs, each pair of objects counted once however often it
was seen. Pairs count as "same" when the record is mostly that object and as "other" when it never held it. Held out by object: a known object
goes to its record in 96.1 % of the detections, to another in 0.4 %, and starts a new record in 3.5 %; an object seen for the first time
beside a record joins it in 20 of 45 cases. All of this is one office.

An object moved by hand in view of the camera is found at its new place as a new object and joined by the moved-object relink below.

Two objects are merged on shared 3D surface and volume plus appearance. Appearance for merging is the cosine between the two galleries' mean prototypes (the best pair over two galleries is high for different objects too: 0.7–0.9 in the DINOv3-7B space); appearance merges wait until both objects were seen `MERGE_OBS` (3) times, so a one-frame mask does not snap onto its neighbour and grow an object chain.

- **Nested piece**: at least 80 % of the smaller object's solid cells are cells of the larger (`NEST_OVL`) and the appearance cosine is ≥ 0.85 (`NEST_COS`; a crayon box standing in a white mug scores 0.82 against the mug). This holds even when both were detected in the same frames: the segmenter often gives the whole object and a part of it (handle, inside, lid) as two masks (mix2: same object 0.85–0.94, different objects ≤ 0.78). The smaller object's centre must lie within the larger one's horizontal box, and a flat larger object (height under a quarter of its shorter side, `SHEET_RATIO`) takes a nested piece only at cosine ≥ 0.95 (`SHEET_COS`): seen from above, a sheet of paper shares most cells with whatever lies on or beside it. A nested piece that widens the larger object (merged horizontal box's long side over 1.3 × the larger one's, `GROW_MAX`) needs cosine ≥ 0.9 (`GROW_COS`): this rule also joins pairs seen together, and on the real white desk paper sheets, a paper bag, a razor and a box chained through it into one 354 × 174 mm object.
- **Shared surface**: at least half of the smaller object's solid cells are cells of the larger (`SURF_OVL` 0.5) and the cosine is ≥ 0.6 (`SAME_COS`); without galleries (identity off) the coarse-cell IoU must reach 0.5.
- **Touching surface**: at least 45 % of the smaller object's solid cells (3 or more) touch the larger object's cells (within one 2 cm cell, `ADJ_OVL`), the cosine is ≥ 0.8 (`ADJ_COS`; ≥ 0.85 when both objects were seen 10 or more times, `ADJ_OLD` · `ADJ_OLD_COS`, so two settled neighbours do not join on touch alone) and the two fit one desk object (`PIECE_MAX`).
- **Completed volume**: at least 80 % of the smaller object's points lie inside the larger object's completed shape (`VOL_IN`, the hidden side filled by shape completion), the cosine is ≥ 0.6 (`VOL_COS`) and the two fit one desk object.

Two objects where one starts at or above the other's top (its bottom at most 20 mm below that top, `RIM_LOW`) and rises more than 15 mm above it (`RIM_OUT`) stay apart unless they look nearly identical (cosine ≥ 0.9, `RIM_COS`): the part of a crayon box that sticks out of a mug stays out of the mug, and an object stacked on another stays separate. A handle or a wheel does not rise above its object's top.

A flat larger object (height under a quarter of its shorter side: a sheet of paper, a notebook, a flat bag, a bolt lying down) takes a merge under any rule only at cosine ≥ 0.95 (`SHEET_COS`). On the real white desk a paper sheet took the yellow tape roll beside it.

When two objects merge, the id that stays is the one of the object the gripper held most recently (`held_seq`), else the older one (`first_t`), else the one seen more often: an object carried by the arm keeps its id when it merges with a piece found at its new place.

Two objects whose raw point cells (6 mm) are more than 3 cm apart (`GAP_ANY`) never merge, and the surface and touching rules need a pair of raw cells within 1 cm (`GAP_TOUCH`): the coarse support cells (2 cm) of young objects reach a neighbouring cell, so a blue bottle cap and a blue box 45 mm apart looked touching (contact 1.00) and merged into one 147 mm object.

A `carried` or `gone` object takes part in no merge: only the moved-object link, which checks the gallery, brings it back. A plain merge revived the carried blue mug's entry with the white mug a person had put in its place (moved_swap).

Apart from nested pieces, objects detected as separate masks in the same frame at least twice (`APART_N`) are never merged. A frame counts only when the two masks do not overlap: when at least half of the smaller mask lies inside the other (`MASK_NEST`), the segmenter gave an object and a part of it (the point grid returns the whole, part and sub-part masks of each point), so that frame is left out. Identical mugs side by side have disjoint masks and keep counting, and held objects merge with nothing until released.

## Moved objects

- **Carried by the gripper**: the arm stream says which object the jaws hold (`held.rs`, the grasp in the frame header); the memory moves that object's cells with the gripper and sets it down where it is released, so the id moves with it and the old place is empty (`Memory::hold` · `carry_to` · `release`).
- **Moved by a person** (or anything else): when the camera sees through an object's old place to the desk (`check_missing`) the object becomes `carried` (a hand covered it shortly before) or `gone`. Points closer than the sensor can measure (0.18 m, `depth::NEAR`) say nothing either way, so an object under the descending gripper stays. A new object first seen after the old one was last seen with its own appearance (`look_seg`: the last observation whose prototype scores at least `LOOK_SAME_COS` 0.7 against the gallery, so another object that took the old place does not count; for a `carried` object: first seen no earlier than 0.5 s before the hand began to cover the old one, `cover_from`, because the old entry keeps taking the in-hand masks while the hand moves it, and an object already on the desk before the hand came is never its successor) is the moved one when its size is within 3× per axis (a new object more than 3× smaller on some axis, and nowhere larger than 3×, also counts with the stricter appearance bar `MOVE_PIECE_COS` 0.8: the part visible beside the jaws, or a room-scale object seen from one side at its new place), the SigLIP2 names agree when both are sure (share ≥ 0.5: a part seen beside the jaws is often named "cardboard" or "toy"), and its best record scores at least `MOVE_COS` 0.7 against the old object's gallery. Below `MOVE_SURE_COS` 0.85 the link waits until the new object has been seen `MOVE_WAIT_OBS` 8 times, so the best-matching candidate wins over the first one seen a few times (DINOv3 cosines between different office objects reach 0.6–0.8). A `carried` object links straight to a new object on a place that was seen as bare desk before (`arrived`): something was taken and something was put down, and a look-alike still standing at its own place is not it. Every other link also needs the new object to resemble the old one by `MOVE_MARGIN` 0.03 more than any other live object, otherwise it may be another object of the same kind (a room of chairs, monitors or laptops, where DINOv3 cosines reach 0.9 between different ones). When several moved objects compete for the same new objects (two similar objects swapped), the candidate pairs that pass every rule above are chosen together for the highest total score rather than best pair first (`best_matching`, exhaustive up to 12 candidate pairs). The new object takes the old id, its records are added to the gallery, and the old entry is removed (`moved_from` keeps the old place). Other new objects that are pieces of the same moved object join it: first seen after the old object (the same rule as the link), at least `MOVE_PIECE_COS` 0.8 against the old object's gallery, and together with the linked object within 1.3× the old object's size on every axis (`PIECE_GROW`). A parked gripper or a hand over the middle of the set-down object splits it into parts on both sides; two identical objects side by side are larger than 1.3× one and stay apart.
- **What counts as hidden by a hand** (`intruders`): in a still view, new pixels in front of the background that connect to the image border are the hand and arm, and a segment touching them (the object in the hand or about to be grasped) is hidden with them. Inside such a segment, pixels where the desk itself is visible (within 5 mm + 1 % of the distance of the desk height) stay visible: a segment covering the whole desk that touches the hand leaves the place an object was lifted from open to `check_missing`, so the object becomes `carried` while the hand is still in view. A blob at the image border that has kept its depth for 1 s (`INTR_REST_S`) and rises from the desk without a depth step (`INTR_STAND` of its outline) is an object that was set down there and joins the background; a hand hovering still ends in a depth step all around and stays hidden. A linked object keeps its first-seen time and grasp order, so it keeps its id when a piece at the new place merges with it (`keeps_id`). It also keeps the largest size measured at its earlier places (`known`), so an object of which the gripper left only a strip in view at one place is still compared at full size at the next. A hand lying still on the desk for more than 1 s is mapped as an object; it clears 0.5 s after it leaves with sensor depth (with model depth and a still camera, after about as long as it was seen lying there), and the object beside or in it keeps its id.
- **Seen together**: an object that was detected in the same frame as the old one (`together_n`) is a different object and never takes its id (two cables side by side), except for a `carried` object whose in-hand detections overlap the new piece. Pixels of the robot itself (gripper, arm: the stream's self mask) hide what lies behind them in the empty-place test, like intruder pixels: a hidden cell is no evidence. Only intruder pixels count as "a hand covered it shortly before" (`Hide::Hand` against `Hide::Own`): the jaws of a wrist camera pass over every object during a sweep. After a hand, 3 empty frames make an object `carried`; without one, model depth needs 6 empty frames from two places.
- **Exposed desk**: a flat piece (under 2 cm thick) first seen within 30 s at a place an object left (its box + 5 cm: an old place of a relink, a place the gripper picked from, or a `gone`/`carried` object's place) is the desk or table top that object covered, and is removed from the memory (`exposed_support`, in `prune`).
- **Right away**: with sensor depth, an object whose old place is seen empty in `FAST_GONE_N` 2 frames, while another object already passes every link rule for it (appearance, SigLIP2, size, margin, new place seen bare before), becomes `gone` at once and is relinked in the same frame without waiting for more observations of the new object (`Memory::move_pair`, `fast_gone`).
- **Across restarts**: each object's gallery is saved with its points (`objects/O<id>_gallery.bin`) and the desk cells seen bare in `bare.bin`; a restarted run (`restore.rs`) reads both, so an object moved while the map was off is relinked by appearance and its new place counts as seen bare before.
- **Candidate log**: `PAM_PAIRDBG=1` logs each old → new candidate once per reason (`movedbg`): distance, best DINOv3 record cosine, SigLIP2 cosine, record counts, extents, observations and the reason it was kept or rejected; pairs below 0.5 DINOv3 cosine are left out unless kept.
- **Twins**: an object whose old place still shows it never becomes `carried`/`gone`, so two identical objects (two caps) stay two objects.

## Overlay and id switches

`PAM_OVERLAY_DIR=<dir>` makes `ondevice` write, per keyframe, `kf_<n>.jpg` (left: masks coloured by their index in the frame, right: masks coloured by the memory object id they went into, jaw pixels grey) and one line of `ids.jsonl` (`kf`, `t`, per mask `i`, `box`, `track`, `obj`). The viewer draws object boxes and labels in the same id colours (`Objects as id-coloured boxes`; points in `id colour` from the point colour menu).

## Numbers (real wrist recordings, 2026-12-20)

Replays of the real desk recordings (`pam-arm --replay data/calib/rec_<t> --depth cam`, then `ondevice --stream … --no-drop --scene-vox 0.002 --max-depth 1.2 --min-depth 0.1 --floor-z -0.015 --embed none --complete none`), FastSAM-x masks cached once (`--seg-cache`) so both runs see the same masks. Before = master `567e760`, after = this identity layer.

Id switches: the memory ids that masks went into over the run minus the objects alive at the end (each such id is a colour that appeared and vanished), per minute and per live object.

| recording | minutes | masks | ids before → after | live objects before → after | id switches / object / min before → after |
|---|---|---|---|---|---|
| rec_1797694824 | 2.5 | 114 | 38 → 28 | 7 → 8 | 1.78 → 0.88 |
| rec_1797681090 | 2.6 | 191 | 71 → 62 | 7 → 10 | 3.58 → 1.98 |
| rec_1797676668 | 2.6 | 111 | 42 → 33 | 5 → 6 | 2.95 → 1.74 |
| rec_1797748402 | 4.6 | 163 | 33 → 28 | 11 → 7 | 0.45 → 0.63 |
| mean | | | | | 2.19 → 1.31 |

Live objects at the end (extent in cm, observations):

| recording | before | after |
|---|---|---|
| rec_1797694824 | 8 × 9 × 3 (35), 6 × 8 × 5 (19), 4 × 13 × 5 (6), 6 × 5 × 2 (5), 3 × 2 × 4 (5), 9 × 6 × 3 (5), 4 × 3 × 3 (5) | 16 × 18 × 12 (38), 3 × 6 × 5 (12), 5 × 6 × 2 (10), 5 × 6 × 3 (8), 8 × 5 × 3 (8), 3 × 2 × 4 (6), 5 × 5 × 2 (5), 4 × 5 × 3 (5) |
| rec_1797681090 | 4 × 7 × 6 (20), 6 × 4 × 4 (17), 5 × 5 × 5 (17), 6 × 7 × 3 (9), 10 × 6 × 5 (8), 8 × 8 × 2 (6), 4 × 12 × 14 (5) | 6 × 11 × 10 (23), 6 × 4 × 4 (19), 4 × 6 × 4 (17), 9 × 10 × 4 (12), 13 × 7 × 8 (12), 6 × 7 × 3 (10), 13 × 12 × 9 (8), 10 × 6 × 5 (8), 4 × 12 × 14 (5), 8 × 12 × 11 (5) |
| rec_1797676668 | 7 × 6 × 5 (22), 7 × 7 × 5 (17), 4 × 5 × 1 (6), 8 × 3 × 2 (5), 7 × 13 × 2 (5) | 7 × 6 × 5 (24), 7 × 7 × 5 (17), 11 × 13 × 4 (11), 9 × 6 × 4 (9), 9 × 8 × 3 (9), 13 × 6 × 5 (6) |
| rec_1797748402 | 18 × 10 × 2 (29), 8 × 7 × 3 (18), 5 × 5 × 1 (17), 9 × 11 × 3 (15), 3 × 3 × 3 (14), 8 × 10 × 4 (9), 11 × 4 × 6 (7), 8 × 13 × 6 (6), 2 × 7 × 2 (6), 12 × 5 × 4 (6), 4 × 5 × 2 (5) | 26 × 10 × 2 (56), 8 × 7 × 3 (19), 5 × 5 × 1 (17), 3 × 3 × 3 (13), 18 × 18 × 11 (11), 5 × 12 × 2 (9), 16 × 5 × 6 (9) |

Fewer short-lived ids appear on all four recordings. On rec_1797748402 the memory ends with 7 objects instead of 11: two larger objects (26 × 10 × 2 cm with 56 observations, 18 × 18 × 11 cm) hold pieces that were separate objects before; that recording's switch rate per object rises because the live count fell.

Feature choice (same replays, ObjectSAM masks before the FastSAM switch): backbone patch tokens and the `dino_v3_7b` adaptor projection gave the same id churn (3.9 vs 3.8 a minute over the four recordings) and DINOv3 ViT-S+ 4.1; the backbone is the default because its propagation is 3× cheaper (5.3 vs 17.0 ms).

Time in the live pipeline (one `ondevice`, FastSAM-x on the same GPU): backbone 37–40 ms a frame and propagation 6–8 ms on the `look` thread, which runs between segmentation and the memory thread (`ident::features`), so the memory thread's frame time is 13.6 ms median (2.5 ms without identity; 58 ms when the backbone ran on the memory thread).

## Moved objects in the sim (2026-12-21, RADIO → SAM 3 masks, shared identity)

`pam-arm scan arm/scenes/moved_*.txt --exit` (`moved.json`, docs/sim.md; `moved_carry` replayed from its kept streams with `ondevice --stream` and `pam-arm moved`) and `pam-arm view arm/scenes/pick.txt --pick 0 --depth gt` (events):

| scene | depth | old place cleared after | old id at the new place after | ghosts at the old place |
|---|---|---|---|---|
| `moved_carry` (hand moves the white mug 14 cm in view) | gt | 0.0 s | 0.0 s (appearance 0.92) | 0 |
| `moved_carry` | model | 0.0 s | 0.0 s (appearance 0.99) | 0 |
| `moved_away` (hand carries it off screen) | model | 0.9 s | (off screen) | 0 |
| `pick` (arm lifts the crayon box) | gt | — | same id, `held`, carried up 8 cm with the jaws | 0 |

The parked gripper covers the mug's new place: only a part of the mug beside the jaws is mapped (4 × 3 × 8 cm with exact depth, the mug is 9 × 10 × 8 cm), and SigLIP2 names that part "cardboard" or "toy". The link takes such a part when the old object was carried (`MOVE_PIECE_COS` 0.8) and ignores names that are not sure; with model depth the old entry keeps taking the in-hand masks until the hand lets go, so a carried object's successor only has to be first seen after the old one was.

With these rules the clutter scene's three identical blue mugs stay three objects with three ids (gate, both depths; found 16/18 with either depth).

Track propagation on the pooled 36 × 36 grid: 11.6–11.9 ms a frame on these runs (72 × 72: 68–73 ms).
