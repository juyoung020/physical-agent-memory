# Changelog

All notable changes to this project are recorded in this file.
The format follows [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/) and versions follow [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Long-term desk object memory for the SO-101 from the wrist camera and joint states (FK camera pose, 0.23 s camera-lag compensation).
- Re-identification across days and places (appearance, colour, size; never-co-visible look-alikes merge as one moved object).
- Negative evidence, occlusion, held/released, confidence decay and habitual places.
- Gripper self-mask rendered from the MJCF meshes, including the C270 wrist mount.
- Grasp candidates from the object's own points: two jaw contacts, approach, width, score.
- Query API (`/api/query`, `/api/brief`, `/api/object`, `/api/intent`, `/api/twin/scene`), `desk.md` for LLMs, `objects.json` (schema pam/objects v1), `history.jsonl`.
- 3D desk map of 2 mm surfels from calibrated monocular depth and multi-view plane-sweep stereo, with ghost clearing and chunked streaming to the viewer.
- Viewer on the original sgview page: SO-101 posed by server FK, point map, labels, gripper path, arm status line, tap-to-request pick/place.
- Read-only live input, recorded replay with `--realtime` demos, and the replay validation suite (`tools/validate.sh`).
- pam-infer: an in-house C++/CUDA inference library (tensor-core GEMM, flash attention, fused kernels, CUDA graphs, device-resident frames).
- PE-Core L14-336 image/text embeddings (pam-infer) for naming and text search.
- DINOv3 ViT-B/16 features (pam-infer) for re-identification.

### Changed
- **Breaking:** embeddings are PE-Core (1024-d) instead of SigLIP2 (768-d); stored memories need a rebuild.
