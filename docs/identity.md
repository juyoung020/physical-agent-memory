# Object identity (C-RADIOv4 features, tracks, galleries)

How `ondevice` decides that a mask in this frame is the same thing as an object it already remembers, also after the object was moved. Code: `pipeline/src/ident.rs` (features, tracks, overlay), `pipeline/src/maps.rs` (association, merge, galleries, moved-object links), `gpu/cuda/radio.cu` · `gpu/cuda/vit.cuh` · `gpu/src/vit.rs` (the backbone).

The 2D mask tracks and the per-object appearance gallery follow TrackGraph (NTNU ARL `instance_tracking` + `trackgraph`).

## Backbone

The track and appearance feature is the per-patch output of the DINOv3-7B adaptor head on the C-RADIOv4 backbone (the official teacher space, 4096 wide), taken from the segmenter's own RADIO run ([below](#one-radio-pass-for-masks-and-identity)); `--vit off` turns identity off. `Vit::open` takes a spec `<backbone>[+<adaptors>][@<teacher>,…][#<teacher>]`:

- `<backbone>`: the Hugging Face C-RADIOv4-SO400M `model.safetensors` (backbone only: ViT 1152 wide, 27 blocks, 16 heads of 72).
- `+<adaptors>`: a safetensors file with the per-teacher adaptor heads, converted by `pam-arm models fetch` from the training checkpoint in the same Hugging Face repository (`c-radio_v4-so400m_half.pth.tar`, read by byte ranges: `state_dict._feature_projections.<teacher>` → `adaptor.<teacher>.feat.*`, `state_dict._heads.<teacher>` → `adaptor.<teacher>.head.*`, F32 → F16, `models/radio/C-RADIOv4-SO400M/adaptors.safetensors`). With it every forward pass also gives, per teacher, the per-patch projection and the summary vector: `siglip2-g` (1536, an attention head: two transformer blocks with layer scale, then an MLP), `dino_v3_7b` (4096), `sam3` (1024). The teacher order is the cls token order (0, 1, 2).
- `@<teacher>,…`: load only these teachers' heads (the others are not run).
- `#<teacher>`: track and appearance features come from that teacher's per-patch projection instead of the backbone patch tokens.

Track propagation reads the unit features and the two reference frames in fp16 (half the memory traffic of fp32).

The port is hand-written CUDA on the safetensors weights (`gpu/cuda/radio.cu`, shared kernels in `gpu/cuda/vit.cuh`): tensor-core GEMM (`gemm.cuh`), a fused flash-attention kernel that reads the q, k, v projection as the GEMM wrote it (72-wide heads padded to 80 in shared memory only), LayerNorm and GELU MLPs with fp16 activations and an fp32 residual stream. The tensor cores accumulate in fp16 (twice the fp32-accumulate rate on GeForce GPUs): each GEMM folds every 32-wide k tile into fp32, and attention folds Q·Kᵀ and each 64-key block of P·V into fp32; against fp32 accumulation the `sam3`, `dino_v3_7b` and `siglip2-g` outputs keep a per-patch cosine ≥ 0.9999 at 1152² (three wrist photos), and the tensor-core products run at up to twice the speed. The GEMM tile (128 × 64) and the attention block (96 queries) are sized so that two blocks fit into the registers and shared memory of one SM: one multiplies while the other waits for its loads (RTX 3060, shortest runs: MLP product with GELU 30 % faster than with one 128 × 128 block per SM, attention 12 %). The outputs of a photo stay on the GPU: SAM 3 and the mask pooling read them there, the identity features are averaged over 2 × 2 patches on the GPU before they go to the host (21 MB instead of 85 MB), and `Vit::last`, `Vit::head_feat` and `Vit::raw` download only when called. Input `rgb / 255` normalised with the checkpoint's `input_conditioner`, linear patch embedder, the 128 × 128 position grid resized bilinearly to a max(rows, cols) square and cut to the top-left rows × cols (the reference CPE path at inference), 10 cls/register tokens, 27 pre-norm blocks (GELU MLP 4304, LayerNorm eps 1e-6); adaptor MLPs are `fc1 → (LN → GELU → Linear, residual) × n → LN → GELU → Linear` (eps 1e-5). It runs at the photo's own size (640 × 480 → 40 × 30 patches).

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
| backbone | 26.5 ms | 5.3 ms | 1.14 GB |
| backbone + DINOv3 adaptor as track features (default) | 29.5 ms | 17.0 ms | 1.24 GB |
| backbone + all three adaptors | 66.7 ms | — | 1.53 GB |

## One RADIO pass for masks and identity

With the RADIO → SAM 3 segmenter (`seg.rs` `RadioSam3`) the segmenter's RADIO run, the photo stretched to 1152 × 1152, also gives the identity features: its spec selects the `dino_v3_7b` head (`#dino_v3_7b`), and right after the run `ident::from_vit` pools the head's 72 × 72 unit features 2 × 2 into a 36 × 36 grid (mean, unit length again) and propagates track labels on that grid (`gpu::vit::Prop`, `gpu/cuda/prop.cu`, radius 6 patches = the same share of the photo as radius 12 on the 40 × 30 grid) (`SegRaw::look` → `Frame::look`). A photo pixel (x, y) falls in patch (x · 36 / w, y · 36 / h). Frames without a segmentation carry no features and leave tracks and records as they are. A mask store (`--seg-cache`) keeps the features beside the masks; a stored frame without them is segmented again.

On the four real recordings with RADIO → SAM 3 masks (stability 0.9, no mask cache):

| | identity features | RADIO passes a frame | identity cost a frame | id switches / object / min (four recordings) | mean |
|---|---|---|---|---|---|
| shared | segmenter's 1152² pass, 72 × 72 | 1 | propagation 68–70 ms (11.6–11.9 ms after pooling to 36 × 36) | 1.33 · 3.02 · 1.49 · 0.47 | 1.58 |

## Names from the same RADIO pass

`--embed radio` (the default; `off` leaves objects unnamed) names objects from the segmenter's RADIO run as well, so one RADIO pass a keyframe gives masks, identity and names.

**Official usage.** RADIO's zero-shot path (NVlabs/RADIO README, `examples/zero_shot_imagenet.py`) compares the `siglip2-g` adaptor's summary with the SigLIP2-giant (`google/siglip2-giant-opt-patch16-384`) text embedding `encode_text(tokenizer(texts), normalize=True)`, by cosine. The summary is one vector for the whole photo; the adaptor's per-patch output is the teacher's last-layer patch tokens, the tokens SigLIP2's own pooling head (`vision_model.head`, a multihead attention pooling with one learned probe query, 16 heads, then LayerNorm and a residual MLP) turns into its image embedding.

**Per mask.** `ident::from_vit` (on the segmentation thread, right after SAM 3) runs that teacher pooling head on the `siglip2-g` patches each mask covers (72 × 72 grid, a patch weighted by the share of it the mask covers): `embed::region::Map::pool`. With one probe query the key projection folds into one 1536-wide vector per head (`(W_kᵀ q_h) · x / √96`, computed once per frame for all patches), and the value projection is applied once to each head's weighted mean. The vector (unit length) goes to the mask's `Look::sig`; the memory adds it to the object's mean with weight = mask pixels off the jaw (masks more than `JAW_MAX` jaw are skipped) and to the gallery record (`Rec::sig`). Names, `name_p`, the size prior (`vocab/sizes.txt`), the structural check and `objects/O<id>_emb.bin` then work as before (`embed.rs`), in 1536 dimensions, with the SigLIP2-giant `logit_scale` (e^4.685 = 108.3) and `logit_bias` (−15.98).

**Files:**
- `models/siglip2-g/vision_head.safetensors`: `vision_model.head.*`, `logit_scale`, `logit_bias` (F32, 113 MB), read at start; `pam-arm models fetch` copies these tensors out of the Hugging Face checkpoint's two safetensors files by byte ranges.
- `vocab/siglip2-g/indoor.voc`, `vocab/siglip2-g/structural.voc` (in the repository, 0.9 MB, 141 names): the `vocab/indoor.txt` and `vocab/structural.txt` lists encoded by the SigLIP2-giant text tower with the sentence rules of `sgview --encode-vocab` (six "a photo of a {}." templates averaged, plus the description lines), text canonicalised as the official `SigLIP2WrappedTokenizer` does (lower case, punctuation removed, Gemma tokenizer, padded to 64). The text tower used for this matches Hugging Face `SiglipTextModel` (pooled output cosine 1.0000, max abs error 3e-6). `vocab/siglip2-g/phrases.voc` holds `vocab/phrases.txt` encoded the same way (viewer text search). `pam-arm models` checks these files by size and sha256 (`arm/src/models/mod.rs`): a re-encoded `.voc` goes in together with its new size and sha256 there, or `pam-arm scan` / `view` stop with "missing".

**Checks.**
- `cargo test -p ondevice region`: the folded pooling equals the official `nn.MultiheadAttention` pooling head on the same tokens (cosine > 0.99999).
- `PAM_SIGDBG=1` logs, per keyframe, the cosine between the pooling head over all 72 × 72 patches and RADIO's own `siglip2-g` summary: 0.85–0.89 on the real recordings. The plain mean of the patches gives about 0.0, and LayerNorm (`post_layernorm`) before the head gives 0.05–0.11, so the patch output is the head's input space and the rest of the gap is between the student and the teacher.

**Names on the four real recordings** (each shown object judged by eye from its photo and mask; objects that cannot be told are left out):

| recording | right names |
|---|---|
| rec_1797676668 | 3/3 |
| rec_1797681090 | 8/8 |
| rec_1797694824 | 3/7 |
| rec_1797748402 | 7/9 |
| all | 21/27 (78 %) |

The charger, cables, cardboard box, tube and papers get their names; the blue bottle cap of `cap260` and of the twin is `bottle cap` (raw cosine 0.042 against 0.027 for `plate`). Wrong names: a cardboard box, a box piece and a battery pack under paper read as `paper`, boxes under a cable as `cable`, the keypad as `toaster`. The 1225-name table, names without descriptions, a stricter (≥ 0.5) or widened (one patch) mask, and mixing in the pooled box around the mask change none of these. The table uses the size prior of [objects.md](objects.md#names) (longest side and flat ratio). Re-picking the names of one replay's objects from their stored vectors: 23/28 with this prior, 22/28 with none, 16/28 with a thinnest-side range added.

**Lab desk** (two memory folders from the lab PC and a pen sweep, names re-picked from the stored object vectors): the bolt reads `screw` / `bolt` (was `bottle cap` / `screwdriver`), the toothpaste tube `toothpaste` (was `battery`), cable plugs `cable` and paper strips `paper` (were `charger` and `box`), the pen `pen` (cosine 0.104 against marker 0.080). Pieces of a keyboard read `keys` or `keypad` (keyboard's lower size bound is 28 cm). Small pieces of a knife handle or a battery score under cosine 0.03 for every name and stay unreliable.

**Sim gate** (`arm/gate.sh desk ring`, names right per row): 10/10 · 10/10 · 4/8 · 4/7 (desk gt · desk model · ring gt · ring model).

**`cap260`** (real stream, 2591 keyframes): of the eight objects that can be told, 7 are named right (bottle cap, calculator, battery, cable, charger, charger box, cup); a black terminal block reads `bottle cap`.

**Cost** (RTX 5070 Ti shared, 640 × 480 photos, every frame segmented): the pooling runs on the GPU (`gpu/cuda/sigpool.cu`, `gpu::sigpool`, fp32) straight on the segmenter's `siglip2-g` output in device memory (`Vit::head_dev`): per-patch logits, one block per mask and head for the weighted mean, then tiled fp32 GEMMs for the value, output and MLP layers of all masks together (weights 94 MB, uploaded once). On the four recordings a keyframe's masks (6–45) take 2.0–2.4 ms including the CPU mask-to-patch cover, against 66–94 ms for the same pooling on the CPU; the GPU vectors match the CPU ones at cosine ≥ 0.999996 on every mask (`PAM_SIGDBG=1` logs the lowest per keyframe). The CPU path (`Map::pool_many`) runs when the GPU copy is missing. The main thread is unchanged (median 5–7 ms a frame). GPU memory: the 94 MB of pooling weights plus about 30 MB of work buffers; the segmenter's RADIO already computed the `siglip2-g` head.

**Text search.** With `--embed radio` the viewer (`--serve`) searches the 1536-wide object vectors with SigLIP2-giant text vectors made ahead of time, so no text tower is loaded: the name table (`vocab/siglip2-g/indoor.voc`) and a phrase table (`vocab/siglip2-g/phrases.voc`, the 381 English and Korean desk phrases of `vocab/phrases.txt`: colours, synonyms, parts, common desk things), both encoded with the name sentences. A query is looked up as written, without a leading article and without a plural ending; a query in neither table is matched by letters against the shown names. Picture threshold: cosine 0.05 (p = sigmoid(108.33 · cos − 15.98) ≥ 2.6e−5) for Latin and Hangul queries. On the four real recordings, querying each judged object's name (15 queries): the right object comes first 14 times with the English name table and 13 times with the Korean phrase; right objects sit at median cosine 0.053–0.064, the others at 90th percentile 0.045–0.057. The query is also read as a name (query vector × name vectors): a name query stands 0.18–0.30 above the median name (`충전기` → charger, `power adapter` → charger, `coffee mug` → cup · mug), a query that names nothing in the table 0.08–0.09.

## Tracks (`ident.rs`)

Every segmented frame gives each mask a prototype and a track, from the RADIO pass that made the masks.

- **Matching**: each mask's prototype is the coverage-weighted mean of the patch features under it (jaw pixels from the self mask left out), unit length. Masks are matched to live tracks by `0.5 · IoU + 0.5 · cosine` (IoU against the track's propagated patches ≥ 0.15, score ≥ 0.35), best pairs first; an unmatched mask starts a new track. A matched track's prototype follows the mask by EMA (α 0.2), not from masks the jaws cover by 30 % or more. A track that finds no mask stays for 4 keyframes (an object behind the jaws keeps its track and its colour when it comes back).
- **Propagation**: track labels are carried over from the keyframe before: for every patch the 5 most similar patches within 6 patches (36 × 36 grid) vote (softmax, temperature 0.2), on the GPU (`k_prop`).
- With `PAM_OVERLAY_DIR` the overlay writes each mask's track beside the memory object it went into.

Masks come from the segmenter interface (`seg::Segmenter`, after `seg::drop_self`), so any segmenter's keyframe masks work.

## Galleries

Each object keeps up to 6 appearance records (`Rec`): the DINOv3 prototype, the SigLIP2 vector of the same mask, the viewing direction (camera → object) and the record's quality (jaw share, mask pixels). A record is added only for a mask with under 30 % jaw pixels and at least 400 pixels, and only when its cosine to every record is below 0.85 (a new view); when the gallery is full the weakest record (pixels × (1 − jaw share)) is replaced by a better one. An object with no record yet keeps its first record whatever its size (a piece seen only small still has an appearance for re-identification), and a record of the same view (cosine ≥ 0.85) is replaced when a better one (more pixels, less jaw) arrives.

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
- **Same place**: at least 92 % of the smaller object's points lie within 5 mm of points of the larger (`SAME_ON`, `SAME_D`), and for a flat larger object also half of its points on the smaller (`SAME_BACK`). Two things cannot fill the same place, so appearance and having been seen apart do not count.
- **Shared surface**: at least half of the smaller object's solid cells are cells of the larger (`SURF_OVL` 0.5) and the cosine is ≥ 0.6 (`SAME_COS`); without galleries (identity off) the coarse-cell IoU must reach 0.5.
- **Touching surface**: at least 45 % of the smaller object's solid cells (3 or more) touch the larger object's cells (within one 2 cm cell, `ADJ_OVL`), the cosine is ≥ 0.8 (`ADJ_COS`; ≥ 0.85 when both objects were seen 10 or more times, `ADJ_OLD` · `ADJ_OLD_COS`, so two settled neighbours do not join on touch alone) and the two fit one desk object (`PIECE_MAX`).
- **Completed volume**: at least 80 % of the smaller object's points lie inside the larger object's completed shape (`VOL_IN`, the hidden side filled by shape completion), the cosine is ≥ 0.6 (`VOL_COS`) and the two fit one desk object.

Two objects where one starts at or above the other's top (its bottom at most 20 mm below that top, `RIM_LOW`) and rises more than 15 mm above it (`RIM_OUT`) stay apart unless they look nearly identical (cosine ≥ 0.9, `RIM_COS`): the part of a crayon box that sticks out of a mug stays out of the mug, and an object stacked on another stays separate. A handle or a wheel does not rise above its object's top.

A flat larger object (height under a quarter of its shorter side: a sheet of paper, a notebook, a flat bag, a bolt lying down) takes a merge under any rule only at cosine ≥ 0.95 (`SHEET_COS`). On the real white desk a paper sheet took the yellow tape roll beside it.

When two objects merge, the id that stays is the one of the object the gripper held most recently (`held_seq`), else the older one (`first_t`), else the one seen more often: an object carried by the arm keeps its id when it merges with a piece found at its new place.

### An object standing on a flat one

A roll of tape on a book of the same colour is often one mask, and once a record holds both, every later mask of either lies on that record: it does not heal by itself. The two differ in height, so with sensor depth (`Memory::steps`) records and masks are divided there (`pipeline/src/cut.rs`):

- **Where to divide** (`split_at`): a height at which the points outside the upper object form a really flat face, and from which the upper object rises in a step. Seen from above in 1 cm columns, at least 80 % (`FLAT_SHARE`) of the columns outside the upper object's box have their highest point within 4 mm (`FLAT`) of that height, the flat ones cover at least 20 cm² (`FLAT_MIN`) and are at least 4 cm wide in every direction (`FACE_WIDE`; a razor's handle is not), and at least 70 % (`SHARP`) of the raised columns reach 15 mm (`STEP`) above it. A mouse or a shoe has another height in every column, the floor of a dish or pan lies inside its rim.
- **When** (`find`): only when masks showed the upper object alone in at least 3 frames (`ALONE_N`) and in a quarter of the frames that saw the record (`ALONE_SHARE`), counted over its last 48 masks (`MARK_MAX`, 1 cm cells). This is the under-segmentation test of [MaskClustering](https://arxiv.org/abs/2401.07745) (Yan et al., CVPR 2024: a mask that masks of other views divide covers more than one object) applied to one record.
- **The division** (`Memory::cut`): the side with more masks of its own keeps the id. Points, observation counts, galleries and name vectors of both are made again from their own masks; the fine point body goes back to the point map and both take theirs from it.
- **Afterwards** the pair is known (`Memory::stacks`, looked for again whenever a record gained a mask). The two never merge, a mask that covers both is divided at the same height and each part goes to its own record without appearance or photo (`Memory::spans`), points that lie on the wrong side move over (`tidy`), and pieces of the lower object's face or sides that a mask had given alone join it (`join_supports`).

Touching pairs that share one record ([gate.md](gate.md#pairs-kept-apart)), same masks, with the division off and on; nine scenes (`on_book`, `clutter`, `gaps`, `desk`, `mix1`, `mix2`, `ring` and the two held-out `touch_a`, `touch_b`):

| depth | off | on | missing objects off → on | extra records |
|---|---|---|---|---|
| D435 as simulated (`depth::d435_sim` and 0.4 % noise) | 5 of 42 | 3 of 42 | 9 → 7 of 102 | unchanged (47 pieces, no ghosts) |
| true depth | 7 of 42 | 3 of 42 | 8 → 4 of 102 | 49 → 48 pieces, no ghosts |
| model depth | 8 of 42 | 8 of 42 | 11 of 102 | unchanged |

Over the two sensor-like depths, pairs one above the other go from 6 of 18 to 1 of 18 (a crayon box standing inside a mug) and pairs side by side from 6 of 66 to 5 of 66. Boxes of one colour standing side by side a few millimetres apart, and a crayon box against a cereal box, still become one object: there is no height step between them.

On saved maps of the real desk the roll of tape stood in the map as one "tape" of about 105 × 155 mm (it is 90 mm wide), because its record also held a sheet of paper; on the points of those records `split_at` finds an upper object of 85 × 92 to 86 × 96 mm.

Objects that were moved (they have a body and a pose) and depth from a model are left as they are: model depth shifts by 1 to 2 cm from frame to frame, so the top of a book does not add up to one height.

`PAM_DETS=<file>` writes which record every mask went into and every merge and division; `pam-arm check <scene> <memory> --dets <file>` then says for each pair in one record whether one mask covered both, a mask joined the wrong record, or two records were merged ([gate.md](gate.md#pairs-kept-apart)).

Two objects whose raw point cells (6 mm) are more than 3 cm apart (`GAP_ANY`) never merge, and the surface and touching rules need a pair of raw cells within 1 cm (`GAP_TOUCH`): the coarse support cells (2 cm) of young objects reach a neighbouring cell, so a blue bottle cap and a blue box 45 mm apart looked touching (contact 1.00) and merged into one 147 mm object.

A `carried` or `gone` object takes part in no merge: only the moved-object link, which checks the gallery, brings it back. A plain merge revived the carried blue mug's entry with the white mug a person had put in its place (moved_swap).

Apart from nested pieces, objects detected as separate masks in the same frame at least twice (`APART_N`) are never merged. A frame counts only when the two masks do not overlap: when at least half of the smaller mask lies inside the other (`MASK_NEST`), the segmenter gave an object and a part of it (the point grid returns the whole, part and sub-part masks of each point), so that frame is left out. Identical mugs side by side have disjoint masks and keep counting, and held objects merge with nothing until released.

## Moved objects

- **Carried by the gripper**: the arm stream says which object the jaws hold (`held.rs`, the grasp in the frame header); the memory moves that object's cells with the gripper and sets it down where it is released, so the id moves with it and the old place is empty (`Memory::hold` · `carry_to` · `release`). On the real arm the servo server says that the jaws are blocked by something (`hold`) and which object was asked for (`hold_id`); with a gripper load of 105 or more, 0.2 s after contact the 150 recorded closings fall into two groups, 19 with at most 100 and 131 with 112 to 192, the object counts as held, also when the arm never stopped to close. A grasp that begins and ends between two processed frames is applied afterwards from the poses of the frames in between. Without a requested object, the held one is that nearest to the jaws whose narrowest width fits them; a box counts as holding the jaws only with points within 2 cm of them, as the box of a long object lying at an angle is mostly empty. The ids in a recording belong to the map that was live then, so a replay from a file (`--stream <file>`) does not use them.
- **Where the grasp begins**: the object stood still until the jaws bit it, but the real arm says so about 0.2 s later, and a learned policy lifts at once (7 cm in that time). The first pose of a grasp is therefore that of the frame in which the gripper reached its present angle (`track_hold`, 7 ticks), not of the first frame that carries the grasp.
- **Seated by the jaws** (`link::seat`): closing jaws turn a long object (spread at least 2 : 1) until its long side lies along the pads, up to 45°, and push whatever they hold against the fixed jaw. The memory makes both motions at the moment of the grasp: the face of the object ends on the fixed pad, whichever way that is from where the map had it. Of a ring or cup the wall that needs the least motion counts, and a wall is where the points along the closing axis are dense (`WALL_SHARE`), not the few smeared into the hole. Measured on 38 grasps of the real arm (reference of `pam-arm carried`, [dynamic_bench.md](dynamic_bench.md#objects-the-arm-moved-in-a-recording-pam-arm-carried)): in 24 of the 29 of long objects the turn in the jaws equals the angle between long side and pads to 6° (turns of −44° to +29°), and 37 of 38 were pushed towards the fixed jaw, 1 to 30 mm.
- **Set down, or pushed by the empty gripper**: after a release, or when the gripper tip enters an object's box (12 mm margin; objects over 25 cm are left out), the points so far become its rigid body, and views of it correct its place until one confirms it (`Memory::touched` · `settle`). A released object stands on the surface under it, however far below the poses put it, or up to 6 cm above. The surface is the highest one that can carry it (`holds_up`): 6 mm columns of points under the object (with a 12 mm rim when less than half of what lies under it has been seen) reach that height over at least 15 % of the seen area and on both sides of every line through the object's middle, so what only touches one side, a paper strip or a cable beside a tape roll, does not lift it. A column's height is the median of its top 4 mm, and the surface is the median of its columns. Columns that rise higher than the object could stand on are the sides of something standing there, often the object itself before it was lifted, and do not count. How far its lowest mapped point is above its support is measured at the first grasp and kept until a view confirms the place again, so repeated picking and putting back does not raise it.
  - *A view that shows nearly all of it* fits the body, up to 8 cm and 40°. What counts is how much would be visible at the fitted place, not at the place where the map has it.
  - *A partial view* moves the object when the mask is clearly it (DINOv3 cosine at least 0.85, or at least 0.72 while its place in the map is seen empty): to the place that explains the mask with the least motion, where the mask lies on the body and the body covers the mask wherever it would be visible (`settle::lean`). The best mask of a photo decides, corrections start at 1 cm, and later views refine it.
  - A mask that belongs to no record, lies within 3 cm of the waiting object, is no larger and has a cosine of at least 0.8 is taken for a piece of it beside the jaws and starts no new object (`piece_of_waiting`).
  - A mask with a cosine below 0.72 never moves it, and three clear views in a row that do not match the remembered shape rebuild the object from what is seen.
- **Moved by a person** (or anything else): when the camera sees through an object's old place to the desk (`check_missing`) the object becomes `carried` (a hand covered it shortly before) or `gone`. Points closer than the sensor can measure (0.18 m, `depth::NEAR`) say nothing either way, so an object under the descending gripper stays. A new object first seen after the old one was last seen with its own appearance (`look_seg`: the last observation whose prototype scores at least `LOOK_SAME_COS` 0.7 against the gallery, so another object that took the old place does not count; for a `carried` object: first seen no earlier than 0.5 s before the hand began to cover the old one, `cover_from`, because the old entry keeps taking the in-hand masks while the hand moves it, and an object already on the desk before the hand came is never its successor) is the moved one when its size is within 3× per axis (a new object more than 3× smaller on some axis, and nowhere larger than 3×, also counts with the stricter appearance bar `MOVE_PIECE_COS` 0.8: the part visible beside the jaws, or a room-scale object seen from one side at its new place), the SigLIP2 names agree when both are sure (share ≥ 0.5: a part seen beside the jaws is often named "cardboard" or "toy"), and its best record scores at least `MOVE_COS` 0.7 against the old object's gallery. Below `MOVE_SURE_COS` 0.85 the link waits until the new object has been seen `MOVE_WAIT_OBS` 8 times, so the best-matching candidate wins over the first one seen a few times (DINOv3 cosines between different office objects reach 0.6–0.8). A `carried` object links straight to a new object on a place that was seen as bare desk before (`arrived`): something was taken and something was put down, and a look-alike still standing at its own place is not it. An object the gripper held needs no bare place for a successor within 15 cm: the new place of a short move overlaps the old one. Nor does any new object within 5 cm (`SLIP_FAR`): the old one never moved, its first place was wrong because it was seen cut off at the edge of the picture (pliers on the real desk: 37 mm). Every other link also needs the new object to resemble the old one by `MOVE_MARGIN` 0.03 more than any other live object, otherwise it may be another object of the same kind (a room of chairs, monitors or laptops, where DINOv3 cosines reach 0.9 between different ones). When several moved objects compete for the same new objects (two similar objects swapped), the candidate pairs that pass every rule above are chosen together for the highest total score rather than best pair first (`best_matching`, exhaustive up to 12 candidate pairs). The new object takes the old id, its records are added to the gallery, and the old entry is removed (`moved_from` keeps the old place). Other new objects that are pieces of the same moved object join it: first seen after the old object (the same rule as the link), at least `MOVE_PIECE_COS` 0.8 against the old object's gallery, and together with the linked object within 1.3× the old object's size on every axis (`PIECE_GROW`). A parked gripper or a hand over the middle of the set-down object splits it into parts on both sides; two identical objects side by side are larger than 1.3× one and stay apart.
- **What counts as hidden by a hand** (`intruders`): in a still view, new pixels in front of the background that connect to the image border are the hand and arm, and a segment touching them (the object in the hand or about to be grasped) is hidden with them. Inside such a segment, pixels where the desk itself is visible (within 5 mm + 1 % of the distance of the desk height) stay visible: a segment covering the whole desk that touches the hand leaves the place an object was lifted from open to `check_missing`, so the object becomes `carried` while the hand is still in view. A blob at the image border that has kept its depth for 1 s (`INTR_REST_S`) and rises from the desk without a depth step (`INTR_STAND` of its outline) is an object that was set down there and joins the background; a hand hovering still ends in a depth step all around and stays hidden. A linked object keeps its first-seen time and grasp order, so it keeps its id when a piece at the new place merges with it (`keeps_id`). It also keeps the largest size measured at its earlier places (`known`), so an object of which the gripper left only a strip in view at one place is still compared at full size at the next. A hand lying still on the desk for more than 1 s is mapped as an object; it clears 0.5 s after it leaves with sensor depth (with model depth and a still camera, after about as long as it was seen lying there), and the object beside or in it keeps its id.
- **Seen together**: an object that was detected in the same frame as the old one (`together_n`) is a different object and never takes its id (two cables side by side), except for a `carried` object whose in-hand detections overlap the new piece. Pixels of the robot itself (gripper, arm: the stream's self mask) hide what lies behind them in the empty-place test, like intruder pixels: a hidden cell is no evidence. Only intruder pixels count as "a hand covered it shortly before" (`Hide::Hand` against `Hide::Own`): the jaws of a wrist camera pass over every object during a sweep. After a hand, 3 empty frames make an object `carried`; without one, model depth needs 6 empty frames from two places.
- **Exposed desk**: a flat piece (under 2 cm thick) first seen within 30 s at a place an object left (its box + 5 cm: an old place of a relink, a place the gripper picked from, or a `gone`/`carried` object's place) is the desk or table top that object covered, and is removed from the memory (`exposed_support`, in `prune`).
- **Right away**: with sensor depth, an object whose old place is seen empty in `FAST_GONE_N` 2 frames, while another object already passes every link rule for it (appearance, SigLIP2, size, margin, new place seen bare before), becomes `gone` at once and is relinked in the same frame without waiting for more observations of the new object (`Memory::move_pair`, `fast_gone`).
- **Across restarts**: each object's gallery is saved with its points (`objects/O<id>_gallery.bin`) and the desk cells seen bare in `bare.bin`; a restarted run (`restore.rs`) reads both, so an object moved while the map was off is relinked by appearance and its new place counts as seen bare before.
- **Candidate log**: `PAM_PAIRDBG=1` logs each old → new candidate once per reason (`movedbg`): distance, best DINOv3 record cosine, SigLIP2 cosine, record counts, extents, observations and the reason it was kept or rejected; pairs below 0.5 DINOv3 cosine are left out unless kept.
- **Twins**: an object whose old place still shows it never becomes `carried`/`gone`, so two identical objects (two caps) stay two objects.

## Overlay and id switches

`PAM_OVERLAY_DIR=<dir>` makes `ondevice` write, per keyframe, `kf_<n>.jpg` (left: masks coloured by their index in the frame, right: masks coloured by the memory object id they went into, jaw pixels grey) and one line of `ids.jsonl` (`kf`, `t`, per mask `i`, `box`, `track`, `obj`). The viewer draws object boxes and labels in the same id colours (`Objects as id-coloured boxes`; points in `id colour` from the point colour menu).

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
