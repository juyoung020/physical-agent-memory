# Physical Agent Memory (PAM)

**A 3D object memory of the desk for an SO-101 robot arm, built from one wrist camera and the joint angles — tried in simulation first, then on the real arm.**

[한국어](README.ko.md)

PAM gives an SO-101 arm ([skillarm](https://github.com/juyoung020/skillarm)) a map of its desk and the objects on it:
what is where, how big it is, and whether the arm can pick it without touching anything.
An agent such as Claude Code asks in JSON and gets object lists and collision-checked pick plans.
Everything can run against a simulated desk first; the same stream format comes from the real wrist camera.

## Demo

![Viewer at 3x speed, as the page shows it with the wrist camera: one command makes the real SO-101 arm do four moves without resting in between (a toothpaste sachet and a flat white tube, twice each), 75 s in all, each planned in 0.10 to 0.23 s; each object is one body on the desk map that rides in the jaws from the moment they close, leaves the desk under it behind, and keeps its id](docs/results/real_arm_bodies.gif)

The real arm moves a toothpaste sachet and a flat white tube, seen in the viewer (3× speed, one take): the map built from the wrist camera carries the gripped object with the gripper to its new place, where it stays when the jaws open. The gripper's load tells the map that something is held. `pam-arm move <object> --to <x> <y> --go` does the whole move, from planning to the check on the map ([docs/real-arm.md](docs/real-arm.md#move-an-object)). The wrist camera is in the lower right.

## Features

- **Pose from kinematics.** The base is fixed, so the camera pose is FK(joint angles) × the calibrated wrist camera (`kin/`, from the SO-101 MJCF in `kin/so101/`).
- **Depth.** The real arm uses the wrist D435's own depth. The simulation estimates depth from the photos: Depth Anything 3 over up to 8 wrist photos with their FK camera poses, fitted to the desk plane known from FK. On photoreal renders: objects median error 4 mm, coverage 97 %.
- **Object memory and viewer.** The [ondevice](https://github.com/juyoung020/ondevice-scene-memory) object memory (`pipeline/`): C-RADIOv4 → SAM 3 class-agnostic segmentation (own CUDA), names from the same C-RADIOv4 pass (its SigLIP2-g head) and text search, a point map (1 mm cells on the real arm, 2 mm in the simulation), a scene graph. The 3D viewer runs on port 8092 and draws the arm at each frame's joint angles.
- **Simulated desk.** Google Scanned Objects on a desk, wrist-camera sweeps that keep the camera at least 6 cm from every object, and true depth for every frame.
- **Scores against the truth.** Depth benchmark on photoreal renders, objects found, and map vs true surface (accuracy, completeness, F-score), shown on a card in the viewer.
- **Real recording vs LiDAR.** `realbench` scores the camera path, point map and objects built from a real lab recording against a LiDAR reference ([docs/realbench.md](docs/realbench.md)).
- **Dynamic objects.** Scores on the Meridian dynamic object mapping benchmark (moved, removed, added, swapped, moving), identity, and the real arm, with their conditions and what is still open ([docs/experiments.md](docs/experiments.md)); the problem and the method: [docs/dynamic_objects.md](docs/dynamic_objects.md).
- **Agent commands.** `pam-arm objects` and `pam-arm plan pick` give JSON:
  - object sizes from their meshes and the gripper opening measured from the jaw meshes;
  - pick paths tried straight down, then tilted, with every step checked against the desk and the objects;
  - wrist-camera shots per waypoint.

  A Claude Code project skill (`.claude/skills/pam-sim`) walks through the loop.
- **Moving things.** On the real arm or its twin in physics, `pam-arm move` carries an object to a place, `pam-arm seq` does a whole list (pick, place on, push, press, rest) in one call, and `pam-arm rl on` runs learned picking and placing ([docs/agent-cli.md](docs/agent-cli.md#several-things-in-a-row), [docs/rl.md](docs/rl.md)).
- **Joint-level drive.** `pam-arm drive` runs a whole joint sequence written by the agent (all six joints, keyframes and timing) in physics at once and reports contacts, grasp, slip, release, object poses, limit violations and joint fixes, with wrist-camera shots and the viewer on request.

## Quick start

New here? [docs/setup.md](docs/setup.md) goes step by step from a fresh clone on Windows or Linux (CUDA, Rust; the build finds or fetches the rest) to the sim demo and the real arm's live map (`pam-arm live`).

```bash
cargo build --release -p pam-arm -p ondevice      # target/release/pam-arm, target/release/ondevice
target/release/pam-arm models fetch               # model files, arm meshes and sim objects (SAM 3 needs HF_TOKEN, docs/setup.md)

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
target/release/pam-arm sysid send data/sysid/plan.json --go
target/release/pam-arm sysid fit data/servo_trace/<trace>.jsonl

# real arm, read-only: joint states (7755) and wrist frames (7756) into the memory and viewer
# (reads the wrist camera calibration arm/calib/so101.json; solve it with pam-arm calib, docs/calibration.md)
# one command: pam-arm --live piped into ondevice with the desk settings, memory data/memory/desk, viewer on 8092
target/release/pam-arm live --arm <arm>:7755
```

Model files are not in git: `pam-arm models` lists what the default pipeline needs and where each file was found (`$ONDEVICE_MODELS`, the repository's `models/`, then `C:/ondevice/models`), and `pam-arm models fetch` downloads and converts the missing ones ([docs/setup.md](docs/setup.md#3-model-files-arm-meshes-and-sim-objects)). Simulation details: [docs/sim.md](docs/sim.md). Agent commands: [docs/agent-cli.md](docs/agent-cli.md). Viewer API and memory files: [docs/api.md](docs/api.md). Object-memory benchmark against the true scene (IoU, precision/recall/F1, mAP, position AP, size error per object): [docs/bench.md](docs/bench.md).

## Results (simulation)

| Scene | Depth error (median, objects) | Map → true surface (median) | True surface covered (2 cm) | F-score 2 cm |
|---|---|---|---|---|
| `desk.txt` | 6 mm | 2 mm | 98 % | 98 % |
| `ring.txt` | 12 mm | 2 mm | 75 % | 80 % |

Model depth; every scene, with the objects found: [docs/gate.md](docs/gate.md).

Depth benchmark on held-out photoreal scenes (default `da3`): objects median 4 mm, p90 16 mm, all p90 12 mm, coverage 97 %.

## Layout

| Path | What |
|---|---|
| `arm/` | `pam-arm`: wrist camera + joints → scene stream; depth providers; simulated desk, scans, depth benchmark, checks; agent commands |
| `kin/` | the SO-101 MJCF with the wrist D435 (`kin/so101/`), its kinematics, wrist camera model, IK |
| `gpu/` | own CUDA kernels: C-RADIOv4, Depth Anything 3 depth and its desk-plane fit, the sim renderer (`docs/gpu.md`) |
| `infer/` | own CUDA inference: SAM 3 segmentation ([docs/sam3.md](docs/sam3.md)), AdaPoinTr shape completion |
| [`physics/`](physics/README.md) | physics engine and path checks for the arm, the desk and the objects (C++/CUDA, C ABI) |
| `rl/` | weights of the learned `focus`, `pick` and `place` policies ([docs/rl.md](docs/rl.md)) |
| `vocab/` | object and structure names with their text vectors |
| `pipeline/` | `ondevice`: object memory, point map, scene graph, viewer server |
| [`slam/`](slam/README.md), `common/`, [`viewer/sgview/`](viewer/sgview/README.md) | stream format, shared pieces, viewer pages |
| `arm/scenes/` | simulated desks: mapping (`desk`, `ring`, `mix1`, …), picking, clutter, things a person moves, drawers and buttons ([docs/sim.md](docs/sim.md#scene)) |
| `.claude/skills/pam-sim/` | Claude Code skill for the sim-first loop |

## License

[PolyForm Noncommercial License 1.0.0](LICENSE.md). Model weights keep their own licenses (see each model card).
Google Scanned Objects: CC BY 4.0.
