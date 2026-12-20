# Physical Agent Memory (PAM)

**A 3D object memory of the desk for an SO-101 robot arm, built from one wrist webcam and the joint angles — tried in simulation first, then on the real arm.**

[한국어](README.ko.md)

PAM gives an SO-101 arm ([skillarm](https://github.com/juyoung020/skillarm)) a map of its desk and the objects on it:
what is where, how big it is, and whether the arm can pick it without touching anything.
An agent such as Claude Code asks in JSON and gets object lists and collision-checked pick plans.
Everything can run against a simulated desk first; the same stream format comes from the real wrist camera.

## Demo

![Viewer: one continuous simulated run from an empty memory — the wrist-camera sweep builds the desk map, the objects register one by one, then the arm picks the filled mug by its handle, pours the water into the other mug and sets the mug down](docs/results/demo_pour.gif)

One unbroken run in the viewer (sweep sped up about 5×): the memory starts empty, the wrist camera sweeps the desk and the map grows from model depth, each object appears with its name, completed mesh and scene-graph links; then the arm lifts the white mug by its handle, pours its water — 600 small spheres stepped together with the arm physics — into the blue mug and puts the mug down beside it. An agent wrote the pour from `pam-arm drive` data alone, without images ([`arm/drive/pour_water.json`](arm/drive/pour_water.json): 600 of 600 particles poured, none spilled).

## Features

- **Pose from kinematics.** The base is fixed, so the camera pose is FK(joint angles) × the calibrated wrist camera (`kin/`, from the skillarm MJCF).
- **Depth from one photo.** MoGe-2 ViT-B depth fitted to the desk plane known from FK, then corrected by plane-sweep stereo against earlier wrist photos. On photoreal renders: objects median error 8–9 mm, coverage 99.9 %.
- **Object memory and viewer.** The [ondevice](https://github.com/juyoung020/ondevice-scene-memory) object memory (`pipeline/`): FastSAM-x segmentation (own CUDA), SigLIP2 names and text search, a 2 mm point map, a scene graph. The 3D viewer runs on port 8092 and draws the arm at each frame's joint angles.
- **Simulated desk.** Google Scanned Objects on a desk, wrist-camera sweeps that keep the camera at least 6 cm from every object, and true depth for every frame.
- **Scores against the truth.** Depth benchmark on photoreal renders, objects found, and map vs true surface (accuracy, completeness, F-score), shown on a card in the viewer.
- **Real recording vs LiDAR.** `realbench` scores the camera path, point map and objects built from a real lab recording against a LiDAR reference ([docs/realbench.md](docs/realbench.md)).
- **Agent commands.** `pam-arm objects` and `pam-arm plan pick` give JSON:
  - object sizes from their points and the gripper opening measured from the jaw meshes;
  - pick paths tried straight down, then tilted, with every step checked against the desk and the objects;
  - wrist-camera shots per waypoint.

  A Claude Code project skill (`.claude/skills/pam-sim`) walks through the loop.
- **Joint-level drive.** `pam-arm drive` runs a whole joint sequence written by the agent (all six joints, keyframes and timing) in physics at once and reports contacts, grasp, slip, release, object poses, limit violations and joint fixes, with wrist-camera shots and the viewer on request.

## Quick start

```bash
cargo build --release -p pam-arm -p ondevice      # target/release/pam-arm, target/release/ondevice

# watch a simulated desk being mapped and object 0 picked, in the viewer at http://127.0.0.1:8092/
target/release/pam-arm view arm/scenes/pick.txt --pick 0

# scan a simulated desk: two maps (model depth :8092, true depth :8093) and their scores
target/release/pam-arm scan arm/scenes/desk.txt --name desk

# what is on the desk, and can the arm pick object 4?
target/release/pam-arm objects data/memory/desk_model
target/release/pam-arm plan pick arm/scenes/desk.txt 4 --shots data/shots

# write the joint motion yourself and run it in physics (docs/agent-cli.md, Joint-level drive)
target/release/pam-arm drive arm/scenes/pick.txt --run prog.json --view 8592

# real arm servo server: joint states 7755, motions 7757 (docs/real-arm.md)
target/release/pam-arm servo COM12

# fit the sim servo model to the real arm: excitation program, send it, fit its trace (docs/sysid.md)
target/release/pam-arm sysid record-plan
target/release/pam-arm sysid send data/sysid/plan.json
target/release/pam-arm sysid fit data/servo_trace/<trace>.jsonl

# real arm, read-only: joint states (7755) and wrist frames (7756) into the memory and viewer
# (reads the wrist camera calibration arm/calib/so101.json; solve it with pam-arm calib, docs/calibration.md)
target/release/pam-arm --live --arm <arm>:7755 --depth cam \
  | target/release/ondevice --stream - --scene-vox 0.002 --floor-z -0.015 --min-depth 0.1 --max-depth 1.2 --out data/memory/desk --serve 8092
```

Models live in `models/` and `C:/ondevice/models` (not in git); each model file is looked up in `$ONDEVICE_MODELS`, the repository's `models/`, then `C:/ondevice/models`. Simulation details: [docs/sim.md](docs/sim.md). Agent commands: [docs/agent-cli.md](docs/agent-cli.md). Object-memory benchmark against the true scene (IoU, precision/recall/F1, mAP, position AP, size error per object): [docs/bench.md](docs/bench.md).

## Results (simulation)

| Scene | Depth error (median, objects) | Map → true surface (median) | True surface covered (2 cm) | F-score 2 cm |
|---|---|---|---|---|
| `desk.txt` | 6 mm | 2 mm | 98 % | 97 % |
| `ring.txt` | 12 mm | 3 mm | 94 % | 90 % |

Depth benchmark on held-out photoreal scenes (default `da3`): objects median 4 mm, p90 16 mm, all p90 12 mm, coverage 97 %.

## Layout

| Path | What |
|---|---|
| `arm/` | `pam-arm`: wrist camera + joints → scene stream; depth providers and multi-view stereo; simulated desk, scans, depth benchmark, checks; agent commands |
| `kin/` | MJCF kinematics, wrist camera model, IK |
| `gpu/` | own CUDA kernels: MoGe-2 depth and multi-view stereo, one CUDA graph per frame each (`docs/gpu.md`) |
| `pipeline/` | `ondevice`: object memory, point map, scene graph, viewer server |
| `slam/`, `common/`, `viewer/sgview/` | stream format, shared pieces, viewer pages |
| `arm/scenes/` | simulated desks (`desk`, `ring`, `mix1`, `mix2`) |
| `.claude/skills/pam-sim/` | Claude Code skill for the sim-first loop |

## License

[PolyForm Noncommercial License 1.0.0](LICENSE.md). Model weights keep their own licenses (see each model card).
Google Scanned Objects: CC BY 4.0.
