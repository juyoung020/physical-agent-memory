# Integration

One real-time process (`pam run <live 8092> --and <replay demo 8093>`) holds every module. Integration code is a thin adapter
(type conversion, threads, buffers); each feature lives in its module and is reached through that module's API.

Status: **connected** = wired into `pam run` and on by default · **optional** = wired, off by default · **not yet** · **blocked** (reason).

| Module (owner folder) | API used (connection point) | Parity | PAM connection | Default | Viewer | Validation |
|---|---|---|---|---|---|---|
| SAM 3 (`infer/sam3`) | `pam_infer::Model::segment` kind `sam3` — `vision/src/sam3.rs`, keyframe worker `pam/src/segq.rs` | instances 21/21, mask IoU 0.9997 | connected: keyframes ≤ 4 Hz async, 8 prompts + query names (`/api/prompts`) | on | detection boxes | replay A: eraser query 19/22 within 2 cm (en and ko), confirmed objects 26, eraser duplicates 1 |
| PE-Core L14-336 (`infer/pe`) | `Model::embed_images` · `embed_token_ids` kind `pe-core` — `vision/src/pe.rs`, `embed.rs`, `text.rs`, worker `pam/src/embedq.rs` | image 0.99995, text 1.0 | connected: async, new object or better photo, ≤ 1 / 3 s per object | on | search | eraser name 100 % |
| DINOv3 ViT-B/16 (`infer/dino`) | `Model::embed_images` kind `dinov3` — `vision/src/dino.rs`, `embedq.rs` | CLS 0.999995 | connected: re-id feature | on | — | re-id: 1 id across 22 episodes |
| DA3 multi-view (`infer/da3mv`) | core v2.4 `Model::depth_step` kind `da3mv` — `pam/src/depth.rs` (map owner) | bit-exact with batch mode | connected: async K = 4, keyframe cache in the engine, `pam_depth_config` for baselines | on (`--depth da3mv` live, `da3file` replay) | map | eraser height 11.6 mm (true 12) at K = 8 |
| SAM 3D Objects (`infer/sam3d`) | core v2.3 `Model::object_mesh` kind `sam3d`; `pam_sam3d::Mesh::simplify` · `extents` — worker `pam/src/meshq.rs` | layer parity | connected: one confirmed object at a time, ≤ 2000 faces, `MeshInfo` in memory, grasps from the mesh surface | off in the live server (`PAM_NO_SAM3D`) until the OOM / context fault in long runs is fixed (sam3d owner) | measured faces opaque, estimated 35 % | 3.0–9.1 s per object (shared GPU) |
| Map: octree + TSDF (`pam/src/pointmap.rs`, `tsdf.rs`, map owner) | `Perception::pmap` | — | connected | on | octree LOD + surface | see `docs/map.md` |
| Self mask (`kin::SelfMask`, map owner) | `Excl::now_q` | MuJoCo FK 1e-15 | connected: whole arm + C270 mount | on | — | — |
| Gripper-relative grasp (`pam/src/grasp.rs`) | `/api/grasp`, `/dev/shm/pam_grasp` (`include/pam_grasp.h`) | — | connected | on (shm with `--live`) | — | 1.5 s before grasp: live axis 2.5° p50, position 20–23 mm p50 — a constant offset, likely `gripperframe` (fingertip) vs jaw pad centre; the reference point is being fixed |
| Physics planner (`physics/`) | `libpamplan.so` `pp_planner_create` · `pp_scene_add_convex` · `pp_plan` (`physics/include/pamphys/plan.h`; desk z = 0 there, −0.015 here) | — | connected: `/api/twin/plan?id=&to=` → `pp_plan` (dlopen, one planner thread, desk boxes, top-3 memory grasps) | on | — | e2e: answers in 1 ms; top-down grasps of thin objects come back `collision` with the desk (clearance −8 to −11 mm) or `ik_fail` beyond ~0.3 m — grasp reference point to settle with physics |
| LLM agent (`agent/`) | `agent::Agent::new` · `post` · `poll` · `confirm`, `agent::http::extra` | — | not yet: crate is outside the workspace | — | — | — |
| Write skill (skillarm) | `skillarm-write-server` :7757 / `libskillarm_write.so` `sa_write_plan` · `sa_write_execute`, via the agent's `write_text` tool | — | on hold (user) | — | — | — |
| Benchmark (`bench/`) | own workspace (`pam-bench`), reads PAM memories and the SAM 3 cache | — | separate binary, not a workspace member (keeps the PAM build to one engine copy) | — | — | out of view: 3.4× faster, 2.7× fewer views (`bench/README.md`) |
| Health | core v2.6 `pam_device_ok`, OOM = error for that call only; `tools/serve.sh` restarts the server on exit | — | connected | on | — | — |
| skillarm rt input | `/dev/shm/skillarm_state` · `/dev/shm/skillarm_frames` (`skillarm/servo/shm.hpp`) | — | not yet: `pam/src/source.rs` reads 7755 / 7756 over TCP | — | — | — |

## Order

1. Query ranking and aliases: the benchmark's answer-only accuracy is 33 % (habitual places and look-alikes rank first), and user words miss memory names (box → container, tape not registered).
2. Agent chat (`agent::http::extra` chained in front of the PAM handler, agent crate into the workspace).
3. skillarm shared-memory input (`/dev/shm/skillarm_state` · `skillarm_frames`, zero copy, `pos_at_frame`).
4. Grasp reference point (jaw pad centre) for `/api/grasp` and `/api/twin/plan`.
5. Map on the ondevice SLAM pipeline (map owner), then the 1 cm vs 5 cm DA3 baseline comparison.
6. VLA connection point (start pose and target object token from memory) — definition only.
7. Arm execution of plans stays off until the user approves.

## Code in the integration layer that duplicates a module

- `vision/src/sam3.rs` `same()`: merges duplicate masks across prompts (could live in `infer/sam3`).
- `memory::geom::grasps_from_points`: antipodal grasps from points (the physics planner scores grasps too).
- `pam/src/depth.rs` monocular alignment and `pam/src/mvs.rs` plane sweep (map owner; DA3 replaces both).
