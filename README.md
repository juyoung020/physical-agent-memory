# Physical Agent Memory (PAM)

**Long-term 3D object memory and a real-time digital twin for robot arms — from a single wrist webcam.**

[한국어](README.ko.md)

PAM gives an SO-101 arm ([skillarm](https://github.com/juyoung020/skillarm)) a memory of its desk that survives restarts and days:
what is where, which way it lies, how to grab it, when it was last seen, where it usually is, and whether it is hidden or gone.
Agents (LLMs) and VLA policies ask in text — "eraser", "지우개" — and get back a grasp target and an arm pose to verify it.
Input is one Logitech C270 on the wrist plus joint states; everything runs on one PC GPU in Rust and hand-written CUDA.

![Viewer: SO-101 at its live FK pose with the wrist-camera mount, the 3D desk map, object labels and the arm status line](docs/results/step4_8092_side.png)

## Features

- **Pose from kinematics.** The base is fixed, so the camera pose is FK(joints) × the calibrated wrist camera
  (matches MuJoCo to 1e-15 on 2,995 poses). The camera lags the joints by 0.23 s; frames use the joint state of that moment.
- **3D desk map.** Calibrated monocular depth and multi-view plane-sweep stereo (exact FK poses) fused into 2 mm surfels;
  space a ray passes through is cleared, so moved objects leave no ghosts. Streamed to the viewer in chunks (< 100 ms).
- **Objects that persist.** Each object keeps its name (PE-Core vote over a desk vocabulary), appearance embeddings,
  colour, size, outline, visit history, last-seen time and confidence (3-day half-life; known objects are never deleted).
- **Re-identification.** An eraser put somewhere else tomorrow is the same object (appearance + colour + size);
  look-alikes that were never seen together are merged as one object that moved.
- **Change handling.** Negative evidence (place in view, not occluded, object absent → moved), occlusion kept separate,
  held / released by the gripper (self-mask rendered from the gripper meshes).
- **Grasps from shape.** Antipodal jaw contacts from the object's own points: contact points, approach, width, score.
- **Query API.** `/api/query?q=…` → ranked places (last seen / possibly occluded / habitual) with grasp and a view pose;
  `desk.md` and `/api/brief?budget=N` give LLMs a few hundred tokens of text — never images.
- **Viewer.** The original [sgview](https://github.com/juyoung020/ondevice-scene-memory) 3D page with the SO-101 model
  posed by server-side FK, the point map, labels, the gripper path, an arm status line and tap-to-request pick / place.
- **pam-infer.** Our own inference library: safetensors read directly, tensor-core GEMM, flash attention, fused kernels,
  CUDA graphs, device-resident frames. No TensorRT, cuBLAS or ONNX for the new models (PE-Core, DINOv3, SAM 3, DA3, SAM 3D).

## Quick start

```bash
cargo build --release                       # target/release/pam (builds infer/ via CMake, CUDA 12.8, sm_120)
# another CUDA 12.8 location or GPU: PAM_CUDA=<toolkit dir> PAM_CUDA_ARCH=89 cargo build --release

# live, read-only (7755 joint state · 7756 frames) + viewer and query API
target/release/pam run --live --depth da3mv --mem ~/pam/memory_store/desk --serve 100.127.251.5:8092

# replay recordings in time order (validation, or --realtime for a demo)
target/release/pam run --replay ~/skillarm/vla/data/real_depth/sweep_1123 \
    --replay ~/skillarm/vla/data/real_demo/eraser_1123 --mem data/m --eval data/eval.json

# live 8092 and a replay demo on 8093 in one process (one set of models on the GPU)
target/release/pam run --live --depth da3mv --mem ~/pam/memory_store/desk --serve 100.127.251.5:8092 \
    --and --depth da3file --realtime --repeat 50 --replay <recording> --mem data/demo_mem --serve 100.127.251.5:8093

curl -s 'http://100.127.251.5:8092/api/query?q=eraser&k=3'
```

Models live in `models/` (not in git): `pe-core-l14-336/` (timm/PE-Core-L-14-336), `dinov3-vitb16/`
(timm/vit_base_patch16_dinov3.lvd1689m), `sam3/` (facebook/sam3). See [docs/api.md](docs/api.md).

## Benchmark

With memory vs without, on recordings of the real arm ([bench/README.md](bench/README.md)): an eraser that starts out of view is found
3.4× faster with 2.7× fewer camera views (median 4.0 s, 3 views vs 13.6 s, 8 views), and an LLM agent with the PAM tools needs
1.4–1.7 images per task instead of 3.2–3.5 at 3–4× lower cost per successful answer.

## Results (offline replay of 44 recorded pick episodes, the arm never moved)

| Metric | Value |
|---|---|
| Eraser location error (median) | 1.08 cm, 37 / 44 within 2 cm |
| "eraser" / "지우개" query, top-1 error | 1.36 cm |
| Grasp from metadata: centre / closing axis / width (true 27 mm) | 1.28 cm / 4.3° / 26 mm |
| Same ID after restart + next day | 17 / 19 |
| Frame → map update (live) | 62 ms p50, 85 ms p95 |

Details: [docs/validation.md](docs/validation.md). Architecture: [docs/architecture.md](docs/architecture.md).
skillarm integration: [docs/skillarm.md](docs/skillarm.md). Digital twin interface: [docs/twin.md](docs/twin.md).

## Layout

| Path | What |
|---|---|
| `pam/` | the `pam` binary: input (replay, live read-only), per-frame pipeline, map, viewer files, endpoints, evaluation |
| `memory/` | the object memory: association, evidence, confidence, habits, storage (`objects.json` · `desk.md` · `history.jsonl`), query |
| `kin/` | MJCF kinematics, camera model, self-mask, viewer robot export |
| `vision/` | PE-Core image/text embeddings via pam-infer, segmenter |
| `infer/` | pam-infer (C++/CUDA): `core/` (API: [infer/core/API.md](infer/core/API.md)), `pe/`, `dino/`, `sam3/`, `da3mv/`, `sam3d/` |
| `viewer/sgview/`, `common/` | viewer server and shared pieces, from ondevice-scene-memory |
| `integration/` | skillarm client header, API patch proposal, memory skill |

## License

[PolyForm Noncommercial License 1.0.0](LICENSE.md). Model weights keep their own licenses (PE-Core: Apache-2.0;
DINOv3: DINOv3 License; SAM 3: SAM License; Depth Anything 3: see its model card).
