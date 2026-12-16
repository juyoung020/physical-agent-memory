# Changelog

All notable changes to this project are recorded in this file.
The format follows [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/) and versions follow [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- The arm in the middle of the desk: `path around` looks all the way round (the back with the arm folded over the base), `arm/scenes/center.txt` places 12 objects around it, and `plan pick` reaches objects behind the arm (`config: over`), checking the arm against its own base.
- The viewer draws the SO-101 arm again, moving with each frame's joint angles (toggle "Robot").
- `pam-arm plan pick` tries every grasp variant in physics within about a second and returns the winner's 50 Hz joint trajectory for replay on the real arm (`physics` field).
- `pam-arm --sim <scene> --pick <id>`: wrist-camera frames of the arm picking the object in physics.
- `pam-arm --sim` moves objects the arm pushes during the sweep, using physics.
- `pp_world_copy` in the physics world C ABI opens another world of a loaded model without re-parsing it.
- Objects that are gone are forgotten: when the camera looks again at an empty place, the object is marked `gone`; a moved object is linked to its new place (`moved_from` / `moved_to` in `view.json`), and covered or unseen objects are kept.
- `pam-arm scan --then <scene>` and `--pass <mesh>`: a second sweep over a changed desk and an object passing through view, with a forget table (`forget.json`) and a ghost count (`ghosts.json`).
- `pam-arm scan --pass-line x0,y0:x1,y1`: the passing object crosses the desk on a straight line at constant speed, independent of where the camera looks.
- Viewer live camera layer: every processed frame's colour and depth is streamed to the page and drawn as a surface at the camera pose over the map, so moving things show where they are now (toggle "Live camera").
- `arm/gate.sh` map and object regression gate over the four sim scenes with true and model depth, and an audit of the point map and object memory with baseline numbers (`docs/map_audit.md`).
- Physics world C ABI (`pamphys/sim.h`): step one MJCF scene (arm, desk, scanned objects as free convex meshes) on the CPU, bit-identical to MuJoCo; a static library `pamcpu` for linking from Rust.
- The physics engine builds on Windows (MSVC + CUDA) with the official MuJoCo 4.0.1 release.
- `pam-arm objects` and `pam-arm plan pick`: JSON object lists and collision-checked pick plans from a scan memory or a sim scene, with wrist-camera shots per waypoint, for agents such as Claude Code.
- Claude Code project skill `pam-sim` for the sim-first loop.
- Desk simulation without the real arm: `pam-arm --sim` renders the wrist camera over 10 scanned objects with ground-truth depth (`docs/sim.md`).
- Metric3D v2 depth from the wrist photo (`--depth metric3d:<onnx>`), rescaled per frame to the desk plane known from FK.
- `pam-arm depth-bench` scores model depth against the true depth on photoreal sweep renders and keeps a leaderboard; `pam-arm sim-export` writes a sweep for the Blender renderer.
- More depth models through ONNX Runtime (MoGe-2, UniDepth, Depth Anything 3 Metric, Depth Anything V2 Metric) and desk-plane fits with scale and shift (`<model>:<onnx>#affine`).
- Multi-view depth correction (`+mvs`): plane-sweep stereo against earlier wrist photos with known FK poses fixes the model depth of nearby objects.
- `--sim` compares model depth with the ground truth per frame; `pam-arm check` scores the memory against the scene objects.
- Viewer desk mode (`?desk`) sized for the arm's workspace.
- `pam-arm scan <scene>`: one command renders the sweep, builds the true-depth and model-depth maps with their viewers, and compares depth, map surface and objects with the scene.
- Full-turn sweep (`path ring`): the shoulder pans from −105° to +105° on three circles with the camera high enough to pass over large objects; `arm/scenes/ring.txt` adds a toaster, a frying pan, a flower pot, a teapot, a shoe and a backpack.
- `pam-arm quality` scores the point map against the true scene surface (accuracy, completeness, F-score per object); the viewer shows the scores in a card and can overlay the true surface and colour the map by error.
- `ondevice --min-depth` sets the nearest depth put into the point map (default 0.2 m); the wrist camera uses 0.1 m so object tops are kept.
- Joint zero offsets, focal length and desk height of the new arm are solved from the recordings alone (`data/calib/ba.json` via `PAM_CALIB`); held-out photos now line up with the map.
- `pam mapeval rebuild` can build a map from alternate stops (`PAM_REBUILD_HALF=odd|even`) to compare it with photos it did not see.
- Physics engine contacts: collision detection for planes, primitives, boxes and convex meshes feeds the contact solver, bit-identical to MuJoCo on the CPU (arm, desk, cube and can scenarios).
- Survey: when an object is moved or long unseen, the agent's `look` offers a real-arm card that sweeps view poses over the reachable desk (30 % overlap, 1.5 s each) and stops once PAM re-identifies it (`/api/arm/dry?id=&survey=1`).
- `/api/revert?id=&since=` undoes a wrong match: the object's places after that time are dropped and it is marked moved.
- Push planning through the physics planner (`pp_push`, `/api/twin/push`): the arm's push follows the planner's collision-checked joint path and tilts the gripper forward (15–60°) when a vertical push is unreachable; point-map obstacles (a cleaned 5 mm height grid without object footprints) are opt-in (`PAM_TWIN_PMAP=1`).
- `/api/state` reports `live_gate` (frame sync, arm motion, memory pose gate and the last keyframe's detections, matches and new objects); `PAM_TRACE=<file>` logs every keyframe detection and why memory kept or dropped it.
- `pam mapeval livebuild` replays a live recording through the map path to tune the depth and pose thresholds; `pam mapeval trials` reads real-arm grasp records.
- `bench/` (`pam-bench`): memory ablation on the recorded arm data (no memory vs PAM vs PAM without persistence, LLM agent cost), protocol and results in `bench/README.md`.
- `pam-bench run` classifies every PAM failure by cause and reports what-if rows for the proposed fixes; the real-arm protocol resets itself by placing the eraser at random spots.
- `pam-bench real` reviews the real-arm trial records: cause from the recorded numbers or a photo review, owner and fix per cause, success before and after each fix (`docs/results/real_failure_review.md`).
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
- SAM 3 segmentation (pam-infer `sam3`) on keyframes (≤ 4 Hz) in an async worker; the object stage runs on each keyframe with its own pose and time, frames in between update only the map. Eight fixed text prompts (`vocab/sam3_prompts.txt`) plus up to four from queries (`/api/prompts`); duplicate masks across prompts are merged by mask IoU.
- Object meshes from SAM 3D Objects for every confirmed object (async, ≤ 2000 faces): stored in memory with measured/estimated faces, drawn in the viewer (measured opaque, estimated translucent), grasp candidates from the mesh surface.
- Gripper-relative grasps: `/api/grasp` and the shared-memory stream `/dev/shm/pam_grasp` (`include/pam_grasp.h`), measured in the wrist camera when the object is visible, from memory otherwise.
- SAM 3 prompt names vote for object names; Korean queries in the validation go through the same alias translation as the API.
- `pam e2e`: one end-to-end check (model calls, replay, API, metrics, viewer capture) printed as a table.
- Physics grasp planner C ABI (libpamplan.so), served as `/api/twin/plan`.
- LLM agent chat in the server and the viewer (`/api/chat`, agent crate in the workspace).
- Agent: local-first router (common commands without a model), haiku → sonnet cascade, answer count check, look-alike check in grasp plans, and a per-model eval (`docs/agent.md`).
- Real-arm execution is off in the repository config; turn it on per machine with `PAM_AGENT_EXECUTE=1` or `agent/config.local.toml`.
- Agent leaves a Confirm card per real-arm step (place covers pick + place, push intents for arm.rs) and recovers from real-arm failure codes (re-look and retry, push blockers, stop after two failures).
- Agent acts on vague requests without asking (most plausible reading, one line on how it read it); place can shift an object in a direction and clears blockers by pushing them; action requests use Sonnet.
- Agent primitives look, pick, place, push, move_to and gripper: each pre-checks (clearance, IK, physics planner), executes in a simulated scene, post-checks, and returns numbers and a code; the model plans, retries and asks with them.
- Agent: one-object moves by place words ("10 cm to the right", "closer to the robot", "middle of the desk") are planned without a model; a move or pick answer without a plan is escalated to Sonnet; unknown names say "look around first"; physics planner calls time out after 3 s.
- Agent grasp and move plans use the physics planner verdict ("ok (tilt 30°)", "닿지 않음(거리 X mm)") and suggest how far closer to move an unreachable object; confirmed intents carry the approach used.
- Memory skill rule: a same-name detection more than 5 cm from the remembered place is a look-alike unless size and DINOv3 re-identification agree.
- Live input from skillarm shared memory (`/dev/shm/skillarm_state`, `skillarm_frames`) when it is running, sockets otherwise.
- Query synonyms (`vocab/synonyms.txt`) and typical sizes per name (`vocab/sizes.txt`); a query with no candidate says so and adds the word to the detector prompts.
- `--no-seg` (map only) and per-prompt SAM 3 thresholds (`name @0.5`); a keyframe as soon as the arm stops.
- Real arm execution of confirmed plans (`pam/src/arm.rs`, off unless `--arm-exec` and `[execute] enabled`), with a dry run at `/api/arm/dry`, contact stop, grasp check, servo thermal guard and the hottest servo temperature in the viewer.
- CUDA watchdog: a broken device context ends the server with code 75 and `tools/serve.sh` starts it again.
- pam-infer core v2.3–v2.5: depth input and face labels for `pam_object_mesh`, streaming depth `pam_depth_step` / `pam_depth_config`, FA2 attention and cp.async GEMM in core ops.
- One process can serve several inputs with one set of models: `pam run <input A> --and <input B>` (e.g. live 8092 + replay demo 8093).

### Changed
- Every `--sim` sweep keeps the whole arm, jaws included, clear of the objects and rises over them when needed, so the physics sweep moves no object.
- The scene stream header can carry the frame's joint angles; streams without them keep the 176-byte header.
- A `plan pick` that holds in no physics candidate has status `physics_fail` instead of `ok`.
- The object layer works at desk distance: object pixels from `--min-depth` (0.1 m on the wrist camera) instead of 0.2 m, true heights and sizes, small objects kept, desk pixels left out of object masks, and pieces of one object merged; on the sim gate the desk finds 10/10 objects with true depth (was 7/10) and mix2 5/7 (was 1/7).
- Objects are joined by the mask votes on their 2 cm cells, even when one frame showed them as two masks: pieces outvoted on shared cells, handle and lid pieces, box tops and small crumbs merge into the object they belong to, and an object position is the middle of its box.
- Map points left by moved or passing things are cleared at desk distance (from 0.1 m, 1.5 cm + 3 % of the depth in front of the measured surface).
- `--no-drop` replays segment every frame, so results no longer depend on GPU load.
- `ondevice --serve` publishes the camera pose every frame and the map and objects every keyframe from an empty map, as with `--live`.
- The in-process viewer server runs on its own thread, so requests and streams no longer stall while the pipeline is busy.
- ObjectSAM segmentation in `ondevice` on the PC runs on PAM's own CUDA kernels with the graph and weights read from the ONNX file: about 3 ms of GPU time instead of 43–129 ms on the CPU, same objects.
- Physics GPU batch does its float math in single precision throughout (literals such as `0.5` and `1.0 /` no longer promote expressions to double): about 2 % faster, CPU path unchanged.
- Physics GPU batch runs about 2× faster from 16 worlds up (8192 worlds: 10.3 M steps/s instead of 4.4 M; 2048: 4.7 M instead of 2.2 M), same results bit for bit.
- Physics GPU batch needs 34 % less memory per world (177 KB instead of 268 KB with the default 64 contacts).
- Depth per photo runs as one CUDA graph (MoGe-2, desk-plane fit and stereo on the GPU): about 19 ms instead of 27 ms, same accuracy.
- `pam-arm plan pick` takes about 0.1–0.3 s and `pam-arm objects` about 0.1 s, same output (49 scene and memory cases byte-identical, about 3× faster than 0.4 s): the gripper gap transforms each distinct jaw vertex once with one FK per call, the path check skips meshes whose box touches nothing, and scene, memory and meshes load in parallel.
- The sim renderer runs on the GPU: about 5 ms instead of 60 ms per frame, same pictures.
- `pam-arm --sim` starts and finishes faster with byte-identical output: textures decode in parallel while CUDA starts, pixels outside a triangle are rejected in f32 and drawn 32 at a time, two frames are queued on the GPU (desk 1.05 → 0.46 s, ring 1.32 → 0.46 s, first frame about 0.2 s).
- MoGe-2 depth runs on PAM's own CUDA kernels with the weights read from the ONNX file: about 20 ms instead of 300 ms per frame, same accuracy.
- Multi-view depth correction runs on the GPU as one CUDA graph per frame with earlier photos kept on the device: about 22 ms instead of 325 ms per frame, same results.
- `pam-arm scan` builds its point maps at 2 mm (`--vox`), about six times the points of the 4 mm maps.
- **호환 변경:** the default depth is MoGe-2 ViT-B with desk-plane scale and shift plus multi-view correction (`moge:models/depth/moge2_b.onnx#affine+mvs`); it passes the depth benchmark on all four scenes.
- Sweeps keep the camera at least 6 cm from every object and looking down at the desk, trying higher views where a low one would hit an object; the ring sweep now covers the whole turn.
- **호환 변경:** memory, perception and viewer are the latest ondevice object memory (`pipeline` · `viewer/sgview` · `slam` · `common`); the arm feeds it through `pam-arm` (photo, FK pose, depth as an MMF1 stream).
- Live multi-view depth uses 8 views by default (was 4).
- Real-arm runs release the torque of every servo once the arm is back in the rest pose, with a wider rest tolerance (80 ticks).
- Map depth is trusted only when the desk fit agrees (a second-order correction field per frame), so the desk is thinner and multi-view conflicts drop from 16 % to 11 % on the replayed sweep.
- Object memory updates positions whenever the arm is still (FK pose), independent of the depth trust.
- Exact name matches in queries no longer tie: vote share and photo match break ties between objects with the same name.
- Query ranking: the last seen place of a same-name object comes before habitual places, which count only for moved or occluded objects and fade by the day; objects far from the name's typical size rank lower.
- `/api/state` and `/api/arm` answer without waiting for the frame loop.
- The desk map is written as the original ondevice octree (1 mm cells, pixel colours from the nearest views) and drawn with the original Potree-style LOD, splat blending and EDL.
- 3D desk map: range, edge and below-desk filtering, desk points snapped to the FK plane, multi-view keep/clear, exposure-matched colours and normals.
- Viewer draws the desk map as lit, normal-oriented surfel discs with a desk edge and a 1 / 10 cm ruler; object labels show only confident objects and stay off on phones until tapped.
- DA3 file depth keeps object heights (FK plane × ratio, γ = 1).
- **Breaking:** embeddings are PE-Core (1024-d) instead of SigLIP2 (768-d); stored memories need a rebuild.

### Removed
- Viewer: the reset and level buttons at the bottom right.
- **Breaking:** ObjectSAM segmentation, the SigLIP2 viewer text encoder, Depth Anything V2 depth and the ONNX Runtime dependency; `--seg`, `--conf` and `pam depthcmp` are gone and `--ep` / `--threads` are ignored.

### Fixed
- `plan pick` turned the shoulder pan the wrong way when seeding the IK, so objects to the side (around 90°) were unreachable.
- Live input that arrives slower than its timestamps (model depth) no longer gets every frame dropped as late, so the map and objects keep updating.
- The gripper seen by the wrist camera no longer enters the point map or the object memory: `pam-arm` clears its pixels from the depth it streams.
- A scene stream with frames without depth (`pam-arm --sim` without `--depth`) no longer breaks `ondevice --stream`: such frames carry a zero depth block as the format requires.
- Physics tools (`pp_plan_bench`, `pp_push_test`, `pp_plan_scene`, `pp_plan_repro`) find the model under the home folder on any machine.
- `pam-arm` builds on Linux again: MSVC host flags are passed to nvcc only on Windows, and ONNX Runtime is loaded at run time there (the prebuilt static library needs glibc 2.38).
- Desk-plane depth scaling no longer locks onto the top of a box when little desk is in view.
- A moved object is no longer brought back by a look-alike at its old place (same spot, colour and size); it returns only when DINOv3 appearance and name also match.
- A moved object seen only at the screen edge becomes a candidate and is moved to its new place only when name, visible sides and DINOv3 appearance all match (a similar white object no longer takes its place); its old view pose is dropped.
- After a restart, an object that was held at shutdown keeps its last place as a query candidate, and habitual places fade relative to the object's own last sighting, so a reloaded memory ranks the same as before.
- Queries say when a name is not in memory (`name_known: false`) instead of offering look-alikes first.
- The viewer hides the arm and the camera frustum until it has the arm pose, reconnects by itself, and no longer draws the mobile-robot placeholder.
