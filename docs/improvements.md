# Improvement backlog

Code-reading audit of master (47843d9), eight areas. Impact is estimated unless an item gives a measurement. Each item: problem → fix (impact, effort).
Depth measurements: `pam-arm depth-bench` (objects median / p90) and `arm/gate.sh` (model depth, all four scenes).

## First: small changes, large effect

1. **RL reward pays for doing nothing** (`deepx-arm-agent/armagent/reward.py:45-77`). Answering "끝" at once scores 0.98 mean reward, the base model 0.18. → Cap reward at 0.1 while goals are unmet; give the goal term on empty goals only when the required gesture/say happened; test that no constant policy beats 0.3. (H, S)
2. **RL learning rate too low** (`configs/grpo.toml:40`): KL 0.0007, merged LoRA ≈ base. → Sweep 1e-4 / 2e-4; floor group std at 0.1; 2 updates per batch. (H, S)
3. **Pick status never promoted** (`arm/src/act.rs:688, 721`): a physics-successful candidate leaves status `collision`/`unreachable`. → On `best.is_some()` set `ok` and rewrite grasp and waypoints. (H, S)
4. **Gripper force 3–5× too high** (so101 MJCF gripper `forcerange ±3.35` → about 55 N, saturated at 0.2 mm error); pad friction 1.5, torsional 0.02. → Measure grip force (kitchen scale) and pad μ (tilt test) on the real arm; torsional ≈ 0.003; objects `condim=4`. (H, S + measurement)
5. **Grasp verdict blind to sag and slip** (`arm/src/phys.rs:603-624`). → Record object tilt and slip relative to the gripper from close to end of hold; fail above 10° / 5 mm; hold 1 s. (H, S)
6. **Object mass from box volume, yaw-dependent, 30 g floor** (`phys.rs:336`, `sim.rs:147-166`). → Mesh volume (signed tetrahedra) × per-category density. (H, S)
7. Done: the affine desk fit is a ridge fit towards the scale, slope within 0.8–1.25 ×, scale alone below 4.3 % depth spread (`chain.cu` `k_aff_solve`). `desk` + `ring` objects 9 / 58 → 7 / 52 mm, held-out `mix1` + `mix2` 9 / 57 → 7 / 46 mm, desk p90 1 → 3 mm; gate found 28 → 31 of 35, extras 15 → 10, height error 23.5 → 21.9 mm, map F 2 cm 0.913 → 0.915. On the gate's own renders (`depth_eval.json`) desk p90 rose 22–25 → 26–34 mm and objects p90 moved −14 to +12 mm per scene. A stronger pull (0.01) gave objects 7 / 50 but gate found 27.
8. Done in part: a frame with no desk fit gets no depth, flagged by `pam_depth_aligned` and counted by `depth-bench` (0 of 577 bench frames). The model's scale moves 6 % (median) and up to 37 % between frames (0.27–0.84 × on `desk` + `ring`), so the last fit is a poor guide: choosing the dense window nearest it moved objects 9 / 58 → 10 / 59 mm. The window stays the smallest dense one; a box top that wins it remains open. (H, S–M)
9. **TSDF weight cap saturates after one frame** (`pipeline/src/chunks.rs:42, 186`): newest frame gets 55–69 %. `w = min(1, (0.2/d)²)` measured: gate found 28 / 35 and map F 2 cm 0.913 both before and after, map accuracy mean 8.29 → 8.28 mm. Open until a map metric sees the averaging. (H, S)
10. **Names forced to top-1; vocabulary lacks dinosaur, cereal box, pencil case** (`pipeline/src/embed.rs:168`, `vocab/indoor.txt`). → Add names with descriptions; returning "object" below a confidence floor reverses a user decision (26-11-15) and needs sign-off. (H, S)

## Object memory (merge, held)

- Association is greedy per detection: two masks of one frame attach to one object (`maps.rs:553-627`). → One-to-one assignment per frame. (H, M)
- `outvoted` / `shared_piece` / `capped` / `crumb` run before the cannot-link check and compare absolute counts (`maps.rs:1570, 1673-1741`). → Rates (hits ÷ views), after the separate/joint evidence, or delete. (H, S–M)
- Free-cell test counts most see-through rays as hits; one hit resets votes (`maps.rs:1205-1262`). → Per-ray occluded / hit / free with log-odds. (H, M)
- `solid_thr` absolute (`maps.rs:320`). → hits ÷ unoccluded views ≥ 0.5, ≥ 3 views. (H, M)
- No pixel ownership between masks; ±5 cm depth band (`main.rs:2842`). → Smallest mask owns the pixel, band 1 cm + 2 %·z, largest connected 3D cluster. (H, M)
- `seen_together` is one permanent bit. → Pairwise n_separate / n_joint ledger decided by ratio. (H, M)
- Merges are irreversible. → Per-cell origin tag, split pass, tombstones for carved cells. (H, L)
- Held: matching runs every frame while grasped; the whole merged object is carried; `HELD_VIEW` stays set when `grab_match` fails after a rebuild (`main.rs:1359-1368, 2051-2082`). → Match on the grasp edge only, carry cells connected to the gripper, reset `HELD_VIEW`. (H, S–M)
- Room-scale constants (+0.5 m named gate, `FIND_SLACK` 0.15, `INSIDE_PAD` 0.1, `SLIDE_GAP` 0.25). → Derive from σ(d) and cell size. (M, S)

## Grasp planning

- `too_wide` from the whole footprint (`act.rs:146-168, 572`). → Grasp features: width in the grasp height band, per-slice width, rim and handle grasps. (H, M–L)
- First pass searches one azimuth / depth / squeeze; the candidate set runs only with a scene (`act.rs:577-607, 694`). → Run `check_path` over all candidates; add ±60°, ±90°. (H, S–M)
- Grasp height floor ignores jaw geometry (`act.rs:494, 577`). → Lowest jaw vertex ≥ desk + 3 mm. (M, S–M)
- Lift IK 12 cm or drop (`act.rs:629`). → Try 0.12 / 0.09 / 0.07 m. (M, S)
- Front IK single seed, numeric (`kin/src/lib.rs:449-519`). → Closed-form IK. (M, M)
- Approach bearing from base origin, not shoulder axis (`act.rs:579`). (M, S)
- Truth matching fixed 8 cm (`act.rs:588`). (M, S)
- `pre → grasp` linear in joint space (`act.rs:753`). → IK waypoints every 2 cm. (M, S)
- No re-look before grasping. (H, L)

## Physics speed

- `SQUEEZES` doubles candidates with no physical difference (`act.rs:458`). → One squeeze. (M, S)
- No early exit on fatal events (`phys.rs:555-644`). (M, S)
- Shared prefix re-simulated per candidate (`phys.rs:675-695`). → Snapshot after `rise`. (M, M)
- Static chunking (`phys.rs:676`). → `par_iter().map_init`. (M, S)
- Z-slab decomposition makes mug interiors and handle gaps solid (`phys.rs:235-269`). → Split slabs into xy components. (M, M)

## Depth and map

- Plane preference and snap flatten low objects (`stereo.cu:216-224, 526-529`). (M–H, S) Measured: plane preference only within 3 % of the plane moved objects p90 58 → 65 mm; a 3 mm absolute snap moved desk p90 1 → 15 mm, the relative snap without the model-depth clause 1 → 15 mm. The current rule gives the best numbers.
- Truncation band narrower than model-depth error; stereo confidence discarded (`chunks.rs:39-40`). (H, M)
- Edge and flying-pixel thresholds are room-scale (`main.rs:145-147, 3260`). → One σ(z, source). (H, S) Measured with σ = 3 mm + 0.4 % · z² (the `smooth_depth` noise) for both: 5σ gave gate found 28 → 27, 3σ 28 → 26, maps unchanged.
- Chunk splitting gives layered surfaces under FK poses (`chunks.rs:13-20`). → One chunk with absolute poses. (M, S)
- Carving inactive at desk distances (`chunks.rs:25-31, 411-453`). (M, M)

## Perception

- Embedder crop is the raw box stretched to a square with background (`main.rs:2862-2871`, `embed.rs:20-56`). → Pad to square, grey out outside the mask. (H, M)
- Flat objects lose their points to the desk filter (`main.rs:2825`). (H, M)
- Thin masks erode to nothing (3 px, `main.rs:2789`). (M–H, S)
- SigLIP2 runs on ONNX Runtime on CPU, one image at a time (`embed.rs:337, 464`) — also against the no-ORT rule. → CUDA port, batched. (H, L)

## Local LLM agent

- Env tool schema differs from PAM (names, arguments, codes, 70 vs 45 mm gripper, frame). → One contract. (H, M)
- PAM has no local-LLM backend (`agent/src/llm.rs:8`). (H, M–L)
- No failure / retry / recovery tasks. (H, M)
- No SFT warm start from oracle trajectories. (H, S–M)
- 8.3 % baseline is 4 of 48 tasks; run all 300 with constant-policy baselines. (M, S)

## Engineering

- `agent/` cannot build (depends on missing `../memory`, `../vision`, not a workspace member). → Delete or revive. (H, S)
- `arm/gate.sh` never fails and compares against nothing; no "merged" column. → Baseline TSV, tolerances, exit 1. (H, S–M)
- `docs/twin.md` describes removed WASM physics and `/api/twin/*`. → Delete. (H, S)
- `CLAUDE.md` names `pam/`, `infer/core`, `pam e2e`, which do not exist (the arm-safety rule points at nothing). (H, S)
- ONNX Runtime still a dependency (`arm/Cargo.toml:25-28`). (M–H, L)
- Physics checks not wired to ctest; `pam-arm` has 2 unit tests. (M–H, M)
- `pose.json` written to disk every frame (`out.rs:85-87`). (M, S)
- `physics/archive/rust` (11,927 lines) still tracked. (M, S)
