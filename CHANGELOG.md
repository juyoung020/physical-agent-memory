# Changelog

All notable changes to this project are recorded in this file.
The format follows [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/) and versions follow [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Frames that do not look at the desk (monitor, shelves) still build the map; the map keeps tall structures up to 0.6 m above the desk and 1.2 m from the camera.
- `--depth da3mv` runs in a worker thread (K = 4) so the frame loop never waits for depth.
- `pam robotbox` and the viewer `?dbg=robotbox` check the drawn robot size against the MJCF meshes.
- `--depth da3mv`: live multi-view metric depth (DA3-LARGE any-view with FK poses of recent keyframes).
- The whole arm (base to wrist) is masked out of segmentation and the map in its current pose, not only the gripper.
- Surface map: TSDF fusion with Surface Nets meshes per 64 mm region (ported from the webcam-depth ondevice), coloured from the sharp point map and drawn under the points.
- `pam mapeval rebuild` rebuilds the map from a recording and a depth file without models (no GPU).
- `slam` crate (RTAB-Map path ported to Rust, copied from ondevice) and `pam mapeval slamdiag`: keyframe visual registration vs FK and an FK-prior pose graph.
- `PAM_DA3FILE` selects the precomputed DA3 depth file for replays (multi-view da3mv output).
- `pam mapeval` (map height statistics, multi-view stereo check, stereo self-calibration, photo vs map overlay) and `pam view` (viewer without models).
- `PAM_CALIB` reads the ChArUco solution (intrinsics with distortion, joint offsets, wrist camera delta); off by default.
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
- The desk map is written as the original ondevice octree (1 mm cells, pixel colours from the nearest views) and drawn with the original Potree-style LOD, splat blending and EDL.
- 3D desk map: range, edge and below-desk filtering, desk points snapped to the FK plane, multi-view keep/clear, exposure-matched colours and normals.
- Viewer draws the desk map as lit, normal-oriented surfel discs with a desk edge and a 1 / 10 cm ruler; object labels show only confident objects and stay off on phones until tapped.
- DA3 file depth keeps object heights (FK plane × ratio, γ = 1).
- **Breaking:** embeddings are PE-Core (1024-d) instead of SigLIP2 (768-d); stored memories need a rebuild.
