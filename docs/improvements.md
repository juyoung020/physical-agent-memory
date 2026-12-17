# Improvement backlog

Code-reading audit of master, eight areas, with the verified findings of PR #2 (planner safety, arm input, persistence, GPU host code, tests). Impact is estimated unless an item gives a measurement. Each item: problem → fix (impact, effort).
Depth measurements: `pam-arm depth-bench` (objects median / p90) and `arm/gate.sh` (model depth, all four scenes).
Planning items rate impact for a real-arm run of the plan; the executor runs outside this repository, so for now they affect `plan pick` answers only.

## First: small changes, large effect

1. **RL reward pays for doing nothing** (`deepx-arm-agent` repository, `armagent/reward.py:45-77`). Answering "끝" at once scores 0.98 mean reward, the base model 0.18. → Cap reward at 0.1 while goals are unmet; give the goal term on empty goals only when the required gesture/say happened; test that no constant policy beats 0.3. (H, S)
2. **RL learning rate too low** (`deepx-arm-agent` repository, `configs/grpo.toml:40`): KL 0.0007, merged LoRA ≈ base. → Sweep 1e-4 / 2e-4; floor group std at 0.1; 2 updates per batch. (H, S)
3. **Planner passes NaN as clear** (`physics/src/plan.cpp:803, 819`): every distance test is `x < best` and the verdict is `min_clearance <= 0`, so a NaN object pose, vertex or `q_start` gives `PP_OK`; `normalize4` keeps NaN and turns a zero quaternion into identity; `(int)std::floor` of a NaN point indexes the height map (`plan.cpp:207-211`). → Check `isfinite` at every `extern "C"` entry (`PP_BAD_INPUT`), verdict `!(min_clearance > 0)`, NaN distance = collision, `try/catch (...)` around every C ABI body. (H, S)
4. **Gripper force 3–5× too high** (so101 MJCF gripper `forcerange ±3.35` → about 55 N, saturated at 0.2 mm error); pad friction 1.5, torsional 0.02. → Measure grip force (kitchen scale) and pad μ (tilt test) on the real arm; torsional ≈ 0.003; objects `condim=4`. (H, S + measurement)
5. **Grasp verdict blind to sag and slip** (`arm/src/phys.rs:603-624`). → Record object tilt and slip relative to the gripper from close to end of hold; fail above 10° / 5 mm; hold 1 s. Count contact-buffer overflow warnings (`phys.rs` `warnings`, reported in the JSON) as a failure. (H, S)
6. **Object mass from box volume, yaw-dependent, 30 g floor** (`phys.rs:336`, `sim.rs:147-166`). → Mesh volume (signed tetrahedra) × per-category density. (H, S)
7. **Frozen joint values enter the map** (`arm/src/source.rs:161-177`): `state_at` returns the first or last sample for times outside the samples, with no age limit; `state_ok` is written and never read; the read timeout is 2 s. → Interpolate only between two samples ≤ 80 ms apart and at most 20 ms past the last, timeout 0.2 s, drop and count frames without a state. Check: stop the servo server for 2 s during a live run and count the frames that reach the map. (H, S)
8. Open part of the desk fit: the model's scale moves 6 % (median) and up to 37 % between frames (0.27–0.84 × on `desk` + `ring`), so the last fit is a poor guide: choosing the dense window nearest it moved objects 9 / 58 → 10 / 59 mm. The window stays the smallest dense one; a box top that wins it remains open. (H, S–M)
9. **TSDF weight cap saturates after one frame** (`pipeline/src/chunks.rs:42, 186`): newest frame gets 55–69 %. `w = min(1, (0.2/d)²)` measured: gate found 28 / 35 and map F 2 cm 0.913 both before and after, map accuracy mean 8.29 → 8.28 mm. Open until a map metric sees the averaging. (H, S)
10. **Names forced to top-1** (`pipeline/src/embed.rs:168`). → Returning "object" below a confidence floor reverses a user decision (26-11-15) and needs sign-off. (H, S)

## Object memory (merge, held)

- Association is greedy per detection: two masks of one frame attach to one object (`maps.rs:553-627`). → One-to-one assignment per frame. (H, M)
- `outvoted` / `shared_piece` / `capped` / `crumb` run before the cannot-link check and compare absolute counts (`maps.rs:1570, 1673-1741`). → Rates (hits ÷ views), after the separate/joint evidence, or delete. (H, S–M)
- Free-cell test counts most see-through rays as hits; one hit resets votes (`maps.rs:1205-1262`). → Per-ray occluded / hit / free with log-odds. (H, M)
- `solid_thr` absolute (`maps.rs:320`). → hits ÷ unoccluded views ≥ 0.5, ≥ 3 views. (H, M)
- No pixel ownership between masks; ±5 cm depth band (`main.rs:2842`). → Smallest mask owns the pixel, band 1 cm + 2 %·z. (H, M)
- `seen_together` is one permanent bit. → Pairwise n_separate / n_joint ledger decided by ratio. (H, M)
- Merges are irreversible. → Per-cell origin tag, split pass, tombstones for carved cells. (H, L)
- Held: matching runs every frame while grasped; the whole merged object is carried; `HELD_VIEW` stays set when `grab_match` fails after a rebuild (`main.rs:1359-1368, 2051-2082`). → Match on the grasp edge only, carry cells connected to the gripper, reset `HELD_VIEW`. (H, S–M)
- Rebuild thread shares the global embed tables (`embed.rs:67, 109, 187` `SUMS` · `NAMES` · `STRUCTS`, keyed by object id): rebuilt objects get ids from `mem.next + 100_000` (`main.rs:1493, 1875`), so `prune` finds no name for them (`maps.rs` `embed::name(o.id)`), and `absorb` calls the global `merge_ids` from the rebuild thread on ids the live memory still uses; each rebuild spends 100 000 ids (u32 wraps after about 43 000 rebuilds). → The object owns its vector sum, name and structure (`Obj.emb` already does half), the rebuild thread logs `(id, v, w)` and the live memory applies it; delete the global tables. (H, M)
- `write_view` `left -= grown` underflows when a held object is shown (`main.rs:3124`): debug builds panic, release wraps and lifts the update cap. (M, S)
- Room-scale constants (+0.5 m named gate, `FIND_SLACK` 0.15, `INSIDE_PAD` 0.1, `SLIDE_GAP` 0.25). → Derive from σ(d) and cell size. (M, S)

## Grasp planning

- `too_wide` from the whole footprint (`act.rs:146-168, 572`). → Grasp features: width in the grasp height band, per-slice width, rim and handle grasps. (H, M–L)
- First pass searches one azimuth / depth; the candidate set runs only with a scene (`act.rs:577-607, 694`). → Run `check_path` over all candidates; add ±60°, ±90°. (H, S–M)
- Memory-only plans run no physics; the path check takes 15 steps per segment whatever the joint change (`act.rs:37` `STEPS`) and tests the vertices of every third triangle against boxes (`act.rs:903`). → Steps = ceil(max |Δq| / 0.02 rad), point–box distance on every triangle with conservative advancement. (H, M)
- Final IK checks position (< 4 mm) and weights orientation 0.05 (`kin/src/lib.rs:460-473`): the closing axis can leave the object's short axis. → After IK, require |closing axis · short axis| ≥ cos 10°, record `close_axis` failures. (H, S)
- Plans use model joint angles from a fixed rest pose (`act.rs:660`, `sim.rs:59`) and `DESK_Z`, while the map stream applies the joint calibration (`arm/src/main.rs:263`) and `--floor-z`; IK clamps limits on the raw angle. → `kin::to_model` / `to_raw`, limits on `q + offset`, `plan pick --calib --q-now`, `"frame": "model"` and raw ticks in the output, `floor_z` for the desk. (H, M)
- `pp_push` checks neither `q_start` → first waypoint nor the segments between its 1 cm waypoints; the pushed object leaves the arm check until it is lowered (`plan.cpp` `pp_push`). Escaping from a start pose inside the point map ignores newly touched cells too. → Swept interpolation per segment; escape only the cells overlapped at the start. (H, S–M)
- Front IK single seed, numeric (`kin/src/lib.rs:449-519`). → Closed-form IK. (M, M)
- Approach bearing from base origin, not shoulder axis (`act.rs` `plan_pick_run` `bear`). Measured over 1349 plans from `data/memory`: the shoulder-axis bearing flips 43 physics results, 26 lost and 17 gained, because a pick succeeds or fails within a few degrees of azimuth. → Change it together with denser azimuth sampling. (M, S–M)
- Truth matching fixed 8 cm (`act.rs:669`). (M, S)
- `pre → grasp` linear in joint space (`act.rs:753`). → IK waypoints every 2 cm. (M, S)
- `partial_cmp().unwrap()` panics on NaN (`act.rs:85, 669`). → `total_cmp`. (M, S)
- No re-look before grasping. (H, L)

## Physics speed

- Shared prefix re-simulated per candidate (`phys.rs:675-695`). → Snapshot after `rise`. (M, M)
- Z-slab decomposition makes mug interiors and handle gaps solid (`phys.rs:235-269`). → Split slabs into xy components. (M, M)

## Depth and map

- Plane preference and snap flatten low objects (`stereo.cu:216-224, 526-529`). (M–H, S) Measured: plane preference only within 3 % of the plane moved objects p90 58 → 65 mm; a 3 mm absolute snap moved desk p90 1 → 15 mm, the relative snap without the model-depth clause 1 → 15 mm. The current rule gives the best numbers.
- Truncation band narrower than model-depth error; stereo confidence discarded (`chunks.rs:39-40`). (H, M)
- Edge and flying-pixel thresholds are room-scale (`main.rs:145-147, 3260`). → One σ(z, source). (H, S) Measured with σ = 3 mm + 0.4 % · z² (the `smooth_depth` noise) for both: 5σ gave gate found 28 → 27, 3σ 28 → 26, maps unchanged.
- Chunk splitting gives layered surfaces under FK poses (`chunks.rs:13-20`). → One chunk with absolute poses. (M, S)
- Carving inactive at desk distances (`chunks.rs:25-31, 411-453`). (M, M)
- An arm stream without `--floor-z` collects no floor samples (the wrist camera is 0.18–0.3 m above the desk) and falls back to a 1.4 m camera height (`pipeline/src/main.rs:1710`): the whole map floats. `pam-arm scan` passes `--floor-z`. → Refuse to start when frames carry joints and `--floor-z` is missing. (H, S)
- One 0.23 s joint lag for replay (paired by skillarm) and live (polled arrival times) (`kin/src/lib.rs:18-19`, `source.rs`); intrinsics scale by width only from a fixed 640 calibration (`kin/src/lib.rs`). → Lag and calibration size from the calib JSON. (M, S–M)

## Perception

- Embedder crop is the raw box stretched to a square with background (`main.rs:2862-2871`, `embed.rs:20-56`). → Pad to square, grey out outside the mask. (H, M)
- Flat objects lose their points to the desk filter (`main.rs:2825`). (H, M)
- Thin masks erode to nothing (3 px, `main.rs:2789`). (M–H, S)
- SigLIP2 runs on ONNX Runtime on CPU, one image at a time (`embed.rs:414-489`) — also against the no-ORT rule. → CUDA port, batched. (H, L)

## Persistence

- Nothing is read back at start: a restart loses the memory (`pipeline/src/out.rs`); SLAM keeps no map, so the world origin moves too. → Versioned snapshot (magic, version, checksum; tmp → fsync → rename), `--resume`, restored objects `stale` until seen again; pose alignment next. (H, M)
- `view.json` has no format version and three readers parse it apart (`arm/src/act.rs`, `forget.rs`, `quality.rs`). → `"format"` field and one reader in `common`. (M, S)
- `save()` deletes files missing from memory before it writes the new ones (`out.rs:151-162`); disk errors `expect` (`out.rs:12, 189`) and abort the process. → Write all, then prune; return `io::Result`. (M, S)
- MMF1 reader panics on an unknown magic or head size and allocates without bounds (`slam/src/stream.rs:369, 550`). (M, S)

## GPU host code

- `cudaMalloc` results unchecked in `chain.cu` (`:343-347`), `stereo.cu` (`:644-646` and more) and `raster.cu`: an out-of-memory on a shared GPU puts null pointers into the graph. → Check macro, destroy on failure (as `seg.cu` does), `catch (...)` at every `extern "C"`. (H, S)
- `Depth::observe(rgb, slot)` passes `slot` unchecked (`gpu/src/lib.rs:155-161`, ring of `HIST` = 60). → `slot < HIST`. (M, S)
- MoGe and seg weight lengths are not checked against their dims before upload. (H, S)
- The default member `pipeline` depends on `pam-gpu` on every x86_64 build (`pipeline/Cargo.toml:23-25`) and `gpu/build.rs` panics without nvcc; one `sm_` target, no PTX. → `cuda` feature, arch list + PTX. (M, S)

## Viewer

- `/api/files` copies the same file up to 256 times into one reply. (L, S)
- Name search matches substrings ("cup" → "cupboard") and returns gone objects (`viewer/sgview/src/search.rs:316`). (L–M, S)
- An unknown `--serve` argument becomes the memory folder and a bad port falls back to 8080 (`lib.rs` `Config::parse`). (L, S)

## Local LLM agent

- Env tool schema differs from PAM (names, arguments, codes, 70 vs 45 mm gripper, frame). → One contract: PAM's agent interface is the `pam-arm objects` / `plan pick` JSON. (H, M)
- PAM has no local-LLM backend calling those commands. (H, M–L)
- No failure / retry / recovery tasks. (H, M)
- No SFT warm start from oracle trajectories. (H, S–M)
- 8.3 % baseline is 4 of 48 tasks; run all 300 with constant-policy baselines. (M, S)

## Engineering

- No CI. A CPU job builds `common`, `slam`, `sgview` and `pam-kin` without CUDA or ONNX Runtime (`--no-default-features --features sgview/search`); `cargo fmt --check` and `cargo clippy` fail as the code stands (no `rustfmt.toml`; `approx_constant` at `kin/src/lib.rs:217`, `walls.rs:22`). → Hosted CPU job first, then a self-hosted GPU job for `pam-arm`, physics and the gate. (H, S–M)
- Tests that pass without checking: slam reference-dump tests return early without `~/slamref` / `SLAM_GTSAM_REF` (`slam/src/loopclose/refdump.rs`, `graph.rs`); the kin round trip needs the MJCF in `~/skillarm`. → `#[ignore]` with a reason, or a fixture in the repository. (M–H, S)
- Physics checks not wired to ctest; `pam-arm` has 2 unit tests, `gpu` none. → `add_test(pp_check …)`; `final_status(plan, phys)` as a pure function with an invariant test; GPU kernels against CPU references. (M–H, M)
- `arm/gate.sh` has no "merged" column. (M, S)
- Docs that describe the removed `pam` process: `docs/architecture.md` (lines 1–44), `docs/map.md` (`pam mapeval`, `pam view`), `docs/validation.md` (`tools/validate.sh`), `docs/skillarm.md` and `integration/` (`/api/query`, `/api/brief`); `slam/README.md` uses a missing `docs/rtabmap_pi.ini`. → Rewrite to `ondevice` / `pam-arm`, or delete. (H, M)
- `CLAUDE.md` says models run without ONNX Runtime; `ort` is a default feature of `pipeline` and `pam-arm` (`arm/Cargo.toml:27-29`), pinned `=2.0.0-rc.15` there and `2.0.0-rc.15` in `pipeline`. → One `[workspace.dependencies]` pin; remove it with the SigLIP2 port. (M–H, L)
- `pose.json` written to disk every frame (`out.rs:85-87`). (M, S)
- `physics/archive/rust` (11,927 lines) still tracked. (M, S)
