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
