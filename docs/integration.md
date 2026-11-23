# Integration

One real-time process (`pam run <live 8092> --and <replay demo 8093>`) holds every module. Integration code is a thin adapter
(type conversion, threads, buffers); each feature lives in its module and is reached through that module's API.

Status: **connected** = wired into `pam run` and on by default · **optional** = wired, off by default · **not yet** · **blocked** (reason).

| Module (owner folder) | API used (connection point) | Parity | PAM connection | Default | Viewer | Validation |
|---|---|---|---|---|---|---|
| SAM 3 (`infer/sam3`) | `pam_infer::Model::segment` kind `sam3` — `vision/src/sam3.rs`, keyframe worker `pam/src/segq.rs` | instances 21/21, mask IoU 0.9997 | connected: keyframes ≤ 4 Hz async, 8 prompts + query names (`/api/prompts`) | on | detection boxes | replay A: eraser query 19/22 within 2 cm (en and ko), confirmed objects 26, eraser duplicates 1 |
| PE-Core L14-336 (`infer/pe`) | `Model::embed_images` · `embed_token_ids` kind `pe-core` — `vision/src/pe.rs`, `embed.rs`, `text.rs`, worker `pam/src/embedq.rs` | image 0.99995, text 1.0 | connected: async, new object or better photo, ≤ 1 / 3 s per object | on | search | eraser name 100 % |
| DINOv3 ViT-B/16 (`infer/dino`) | `Model::embed_images` kind `dinov3` — `vision/src/dino.rs`, `embedq.rs` | CLS 0.999995 | connected: re-id feature | on | — | re-id: 1 id across 22 episodes |
| DA3 multi-view (`infer/da3mv`) | core v2.4 `Model::depth_step` kind `da3mv` — `pam/src/depth.rs` (map owner) | bit-exact with batch mode | blocked: `depth.rs` links the `pam-da3mv` crate directly (separate workspace root); move to `pam_infer::Model::depth_step` | live 8092 target default | map | eraser height 11.6 mm (true 12) at K = 8 |
| SAM 3D Objects (`infer/sam3d`) | core v2.3 `Model::object_mesh` kind `sam3d`; `pam_sam3d::Mesh::simplify` · `extents` — worker `pam/src/meshq.rs` | layer parity | connected: one confirmed object at a time, ≤ 2000 faces, `MeshInfo` in memory, grasps from the mesh surface | on (`PAM_NO_SAM3D` off) | measured faces opaque, estimated 35 % | 3.0–5.3 s per object (shared GPU) |
| Map: octree + TSDF (`pam/src/pointmap.rs`, `tsdf.rs`, map owner) | `Perception::pmap` | — | connected | on | octree LOD + surface | see `docs/map.md` |
| Self mask (`kin::SelfMask`, map owner) | `Excl::now_q` | MuJoCo FK 1e-15 | connected: whole arm + C270 mount | on | — | — |
| Gripper-relative grasp (`pam/src/grasp.rs`) | `/api/grasp`, `/dev/shm/pam_grasp` (`include/pam_grasp.h`) | — | connected | on (shm with `--live`) | — | 1.5 s before grasp: live axis 2.5° p50, position 23 mm p50 (constant offset under study) |
| Physics planner (`physics/`) | `libpamplan.so` `pp_planner_create` · `pp_scene_add_convex` · `pp_plan` (`physics/include/pamphys/plan.h`; desk z = 0 there, −0.015 here) | — | not yet: `/api/twin/plan` is a stub | — | — | planner bench p50 5.3 ms (30 objects) |
| LLM agent (`agent/`) | `agent::Agent::new` · `post` · `poll` · `confirm`, `agent::http::extra` | — | not yet: crate is outside the workspace | — | — | — |
| Write skill (skillarm) | `skillarm-write-server` :7757 / `libskillarm_write.so` `sa_write_plan` · `sa_write_execute`, via the agent's `write_text` tool | — | not yet (through the agent) | — | — | — |
| skillarm rt input | `/dev/shm/skillarm_state` · `/dev/shm/skillarm_frames` (`skillarm/servo/shm.hpp`) | — | not yet: `pam/src/source.rs` reads 7755 / 7756 over TCP | — | — | — |

## Order

1. SAM 3D (done above), 2. DA3 live default (map owner, core v2.4 `depth_step`), 3. `/api/twin/plan` wrapping `pp_plan`,
4. agent chat (`agent::http::extra` chained in front of the PAM handler).

## Code in the integration layer that duplicates a module

- `vision/src/sam3.rs` `same()`: merges duplicate masks across prompts (could live in `infer/sam3`).
- `memory::geom::grasps_from_points`: antipodal grasps from points (the physics planner scores grasps too).
- `pam/src/depth.rs` monocular alignment and `pam/src/mvs.rs` plane sweep (map owner; DA3 replaces both).
- `vision/src/seg.rs` ObjectSAM ONNX (`--seg objectsam`, kept only for comparison; to be removed).
