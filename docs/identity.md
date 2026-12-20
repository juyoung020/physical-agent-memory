# Object identity (C-RADIOv4 features, tracks, galleries)

How `ondevice` decides that a mask in this frame is the same thing as an object it already remembers, also after the object was moved. Code: `pipeline/src/ident.rs` (features, tracks, overlay), `pipeline/src/maps.rs` (association, merge, galleries, moved-object links), `gpu/cuda/radio.cu` · `gpu/cuda/vit.cuh` · `gpu/src/vit.rs` (the backbone).

The design follows TrackGraph (NTNU ARL `instance_tracking` + `trackgraph`): 2D tracks keep a mask's id from keyframe to keyframe, the 3D memory checks that a track still lands on the same surface, and a per-object appearance gallery re-identifies an object that left its place.

## Backbone

`--vit <safetensors>` picks the feature model (default `models/radio/C-RADIOv4-SO400M/model.safetensors`, `--vit off` turns identity off). The spec is `<backbone>[+<adaptors>][#<teacher>]`:

- `<backbone>`: the Hugging Face C-RADIOv4-SO400M `model.safetensors` (backbone only: ViT 1152 wide, 27 blocks, 16 heads of 72).
- `+<adaptors>`: a safetensors file with the per-teacher adaptor heads, converted once from the training checkpoint next to it (`c-radio_v4-so400m_half.pth.tar`: `_feature_projections.<teacher>` → `adaptor.<teacher>.feat.*`, `_heads.<teacher>` → `adaptor.<teacher>.head.*`, fp16, `models/radio/C-RADIOv4-SO400M/adaptors.safetensors`). With it every forward pass also gives, per teacher, the per-patch projection and the summary vector: `siglip2-g` (1536, an attention head: two transformer blocks with layer scale, then an MLP), `dino_v3_7b` (4096), `sam3` (1024). The teacher order is the cls token order (0, 1, 2).
- `#<teacher>`: track and appearance features come from that teacher's per-patch projection instead of the backbone patch tokens.

The port is hand-written CUDA on the safetensors weights (`gpu/cuda/radio.cu`, shared kernels in `gpu/cuda/vit.cuh`): tensor-core GEMM (`gemm.cuh`), a fused flash-attention kernel templated on the head size (72-wide heads padded to 80), LayerNorm and GELU MLPs with fp16 activations and an fp32 residual stream. Input `rgb / 255` normalised with the checkpoint's `input_conditioner`, linear patch embedder, the 128 × 128 position grid resized bilinearly to a max(rows, cols) square and cut to the top-left rows × cols (the reference CPE path at inference), 10 cls/register tokens, 27 pre-norm blocks (GELU MLP 4304, LayerNorm eps 1e-6); adaptor MLPs are `fc1 → (LN → GELU → Linear, residual) × n → LN → GELU → Linear` (eps 1e-5). It runs at the photo's own size (640 × 480 → 40 × 30 patches).

Rust API (`gpu::vit::Vit`): `open(spec, w, h)`, `run(rgb)` → unit-length track features `[ph · pw][dim]`, `raw()` → backbone patch tokens, `heads()` → per teacher `feat` (`[ph · pw][fdim]`, raw) and `summary` (`[sdim]`, raw), `keep(slot)` and `prop(nref, r)` for track propagation. `cargo run --release -p pam-gpu --example vit_dump -- <spec> <rgb8 file> <w> <h> <out> [n]` writes the features and every head output and times `n` runs.

**Parity** with the reference (`trust_remote_code` model code and the checkpoint's adaptor modules, fp32 on the CPU, run in a throwaway environment outside the repository), one 640 × 480 wrist photo from `rec_1797748402`, per-patch cosine:

| output | min cosine | mean cosine | max abs error / max abs value |
|---|---|---|---|
| backbone patch tokens | 0.9998 | 1.0000 | — |
| `siglip2-g` patches · summary | 1.0000 · 1.0000 | 1.0000 | 0.0025 · 0.0002 |
| `dino_v3_7b` patches · summary | 1.0000 · 1.0000 | 1.0000 | 0.0015 · 0.0019 |
| `sam3` patches · summary | 0.9997 · 1.0000 | 1.0000 | 0.0047 · 0.0003 |

**Speed and memory** (RTX 5070 Ti, 640 × 480, the GPU shared with other work):

| spec | forward | propagation (2 reference frames, radius 12) | GPU memory |
|---|---|---|---|
| backbone (default) | 26.5 ms | 5.3 ms | 1.14 GB |
| backbone + DINOv3 adaptor as track features | 29.5 ms | 17.0 ms | 1.24 GB |
| backbone + all three adaptors | 66.7 ms | — | 1.53 GB |

The C-RADIOv4 checkpoint does not come with the SigLIP2-g text tower, so names and text search keep using the SigLIP2 photo vectors and text vocabulary (`embed.rs`); the `siglip2-g` summary and patch outputs are available from `heads()` for when that text tower is added.

## Tracks (`ident.rs`)

Every frame goes through the backbone once.

- **Keyframe** (a frame the segmenter ran on): each mask's prototype is the coverage-weighted mean of the patch features under it (jaw pixels from the self mask left out), unit length. Masks are matched to live tracks by `0.5 · IoU + 0.5 · cosine` (IoU against the track's propagated patches ≥ 0.15, score ≥ 0.35), best pairs first; an unmatched mask starts a new track. A matched track's prototype follows the mask by EMA (α 0.2), not from masks the jaws cover by 30 % or more. A track that finds no mask stays for 4 keyframes (an object behind the jaws keeps its track and its colour when it comes back).
- **Other frames**: track labels are carried over from the last keyframe and the previous frame: for every patch the 5 most similar patches within 12 patches in those two frames vote (softmax, temperature 0.2), on the GPU (`k_prop`).
- A track is bound to the memory object its mask went into; on the next keyframe the same track goes straight to that object (`Look::hint`) unless the object left the desk, is held, or its gallery disagrees (best cosine below `HINT_COS` 0.4).

Masks come from the segmenter interface (`seg::Segmenter`, after `seg::drop_self`), so any segmenter's keyframe masks work.

## Galleries

Each object keeps up to 6 appearance records (`Rec`): the backbone prototype, the SigLIP2 photo vector of the same object (filled when the embedding thread delivers it), the viewing direction (camera → object) and the record's quality (jaw share, mask pixels). A record is added only for a mask with under 30 % jaw pixels and at least 400 pixels, and only when its cosine to every record is below 0.85 (a new view); when the gallery is full the weakest record (pixels × (1 − jaw share)) is replaced by a better one.

## Association and merge (`maps.rs`)

An observation (a keyframe mask lifted to 3D) goes to:

1. the track's object (above), else
2. the best object found by shared coarse cells (2 cm) or a close centre (`find`), skipping candidates whose gallery cosine is below `FIND_COS` 0.45 unless 60 % of the cells overlap, else
3. a new object.

Two objects are merged on two signals only:

- **Shared surface**: at least half of the smaller object's solid cells are cells of the larger (`SURF_OVL` 0.5) and the galleries agree (best cosine ≥ `SAME_COS` 0.6); without galleries (identity off) the coarse-cell IoU must reach 0.5.
- **Touching surface**: at least 45 % of the smaller object's solid cells touch the larger object's cells (within one 2 cm cell, `ADJ_OVL`), the galleries agree closely (≥ `ADJ_COS` 0.8) and the two fit one desk object (`PIECE_MAX`).

Objects detected as separate masks in the same frame at least twice (`APART_N`) are never merged, and held objects merge with nothing until released.

## Moved objects

- **Carried by the gripper**: the arm stream says which object the jaws hold (`held.rs`, the grasp in the frame header); the memory moves that object's cells with the gripper and sets it down where it is released, so the id moves with it and the old place is empty (`Memory::hold` · `carry_to` · `release`).
- **Moved by a person** (or anything else): when the camera sees through an object's old place to the desk (`check_missing`) the object becomes `carried` (a hand covered it shortly before) or `gone`. A new object that appears afterwards is the moved one when its size is within 2× per axis, both SigLIP2 names agree when both are known, and its best record scores at least `MOVE_COS` 0.7 against the old object's gallery (cosine plus up to 0.05 for a similar viewing direction). If the matched record has a SigLIP2 vector, the new object's SigLIP2 vector must agree (cosine ≥ 0.6); while that vector is still being computed (up to 3 s) the link waits. The new object takes the old id, its records are added to the gallery, and the old entry is removed (`moved_from` keeps the old place).
- **Twins**: an object whose old place still shows it never becomes `carried`/`gone`, so two identical objects (two caps) stay two objects.

## Overlay and id switches

`PAM_OVERLAY_DIR=<dir>` makes `ondevice` write, per keyframe, `kf_<n>.jpg` (left: masks coloured by their index in the frame, right: masks coloured by the memory object id they went into, jaw pixels grey) and one line of `ids.jsonl` (`kf`, `t`, per mask `i`, `box`, `track`, `obj`). The viewer draws object boxes and labels in the same id colours (`Objects as id-coloured boxes`; points in `id colour` from the point colour menu).
