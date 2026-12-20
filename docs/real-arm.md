# Real arm

Three commands connect the real SO-101 and its wrist D435 to PAM, and one stands in for both with the simulation:

| Command | What it does |
|---|---|
| `pam-arm servo <port>` | servo server: joint states on 7755, motions on 7757 |
| `pam-arm camera` | wrist camera server: colour and aligned depth on 7756 |
| `pam-arm pick-real <x> <y> ...` | plans a pick in the sim and plays the 50 Hz command stream the physics verified on the real arm through 7757 |
| `pam-arm twin <scene.txt>` | twin arm: the same three servers backed by the physics and the sim renderer, on 17755 · 17756 · 17757 |

`pam-arm servo` is the one place in the repository that sends motions to the servos.

Clients take one address for all three servers, `--arm <host:port>`: state on that port, camera on port + 1, motion on port + 2. The default is the real arm, `127.0.0.1:7755`; the twin is `--arm 127.0.0.1:17755`. `pam-arm pick-real`, `pam-arm calib --live` and `pam-arm --live` all take it.

# Servo server

`pam-arm servo` drives the six STS3215 servos on one serial line (IDs 1–6, 1 Mbps).

## Start and stop

```
target/release/pam-arm servo COM12 [--log data/servo.log]      # Windows
target/release/pam-arm servo /dev/ttyACM0 [--log data/servo.log] # Linux (sets the port with stty)
```

It reads the six servos once (fails if any does not answer) and logs their control registers (max torque 16, P 21, D 22, I 23, deadbands 26/27, acceleration 41; this arm: P 32, D 32, I 0, deadband 1 tick, acceleration 0 = no profile, max torque 100 %), then listens on 127.0.0.1:7755 and 127.0.0.1:7757 and polls the servos at 50 Hz. Stop it with Ctrl-C; the servos keep their last state (torque stays as the last motion left it). Run a copy of the binary (for example `target/release/pam-arm-servo.exe`) when you keep rebuilding: Windows locks a running executable.

The wrist camera server on 7756 asks 7755 for the joint ticks at each photo's capture time.

## 7755 state (read)

One JSON line per request line:

| Request | Answer |
|---|---|
| any line (`{"cmd":"state"}`) | `{"pos":[6 ticks]}`, the last reading |
| `{"cmd":"state","t":<unix s>}` | `{"pos":[6 ticks]}` interpolated at time t from the last 4 s of readings (the pose when a photo was taken) |

## 7757 motion

Two request forms, one JSON line each. Answer line when done: `{"ok":true,"pos":[...]}`, or `{"ok":false,"why":"...","pos":[...]}`.

- **Keys** `{"keys":[[t, [6 ticks]], ...], "torque_off_end": true|false}` with t in seconds from the start, increasing.
- **Stream** `{"stream":[[6 ticks], ...], "dt": 0.02, "torque_off_end": true|false}`: a command stream as `plan pick`'s physics ran it. The first row is where the arm stands (refused when more than 80 ticks away); command k is held from (k−1)·dt to k·dt after the start, sent as it is (no interpolation, the same zero-order hold the physics applies at 50 Hz). A stream whose last gripper command is more than 100 ticks below the gripper at the start is a closing stream for the gripper executor. `pam-arm pick-real` sends only streams.

For both:

- Before the first key every servo's speed limit is lifted, its goal set to where it is, and torque switched on.
- Keys: between keys the goal moves along a minimum-jerk curve, sent to all six servos at once (sync write) every 20 ms.
- **Collision stop.** If any arm joint is more than 80 ticks (7°) behind its goal or loaded over 600 (of 1000) on three readings in a row, the goal is set to where the arm is and the rest of the keys are dropped (`ok: false`, the joint errors and loads in `why`). Torque stays on.
- **Gripper executor**, the same sequence as `pam-arm drive`: a key that closes the gripper more than 100 ticks below where it actually is at the key's start is a closing key. In it, once the gripper has closed more than 20 ticks and has stayed within 7 ticks over 5 readings while its goal is more than 13 ticks further closed, the jaws are on something: the goal goes 23 ticks past that angle, and after 0.3 s the gripper's torque limit drops to 70 % and its goal follows 61 ticks inside the current angle (holding). A key that opens more than 37 ticks past the held angle releases (torque limit 100 %).
- **Settling.** After the last key it waits until the arm joints stay within 3 ticks for 0.2 s (at most 1.5 s).
- `torque_off_end: true` switches all torque off after settling, and the gripper's torque limit back to 100 %. Send it with a motion that ends at the rest pose: the arm rests on its own there and should not hold against the motors.

Every key reached, stream done, contact, hold, release, collision stop and answer is appended to the log with its time.

The state and motion protocols, the key interpolation, the stream player, the gripper executor, the collision stop, settling and torque off are one module, `arm/src/motion.rs`, behind a servo bus with five operations (read positions and loads, sync-write goals, enable at a pose, torque off, gripper torque limit). `pam-arm servo` gives it the serial bus; `pam-arm twin` gives it the physics. Both run literally the same code for every motion.

**Motion trace.** Each motion request (`keys` or `stream`) is also recorded command by command in `servo_trace/<unix ms>.jsonl` next to the log (default `data/servo_trace/`; the twin writes `twin_trace/` next to its log), and the answer carries its path as `"trace"` (`arm/src/motion.rs`, shared by the servo server and the twin). First line: the request (`start` ticks, `keys` or `stream` and `dt`, `torque_off_end`, `unix`, the servo `registers`). Then one line per goal sent (every 20 ms plus the bus time): `tc` send time and `cmd` the six goal ticks sent, `tr` the read time (middle of the read) with `read` the six ticks and `load` the six loads (0–1000), and `grip` the gripper executor state (`free`, `squeeze`, `hold`); times are seconds from the request's start. Settling is recorded the same way. Last line: `{"end": <answer>}`. `pam-arm sysid` replays these traces in the physics ([docs/sysid.md](sysid.md)).

## Ticks

Joint angle (model degrees) to ticks: `2047 + (deg − offset) × 4096 / 360` with the joint offsets of `arm/calib/so101.json`. Gripper: the servo turns the moving jaw 1:1, so 4096 ticks are a full turn as on the other joints; 1333 ticks = −10.94° (`kin::GRIP_TICK0`, `kin::GRIP_RAD0`, fitted to the jaw outlines in the wrist photos). The real gripper stops about 24 ticks (2°) short of a free goal in either direction; closed on itself (taped pads) it stops at about 1354 ticks (−9.1°).

# Camera server

```
target/release/pam-arm camera [--lib <realsense2 library>]
```

Opens the D435 through librealsense 2's C API (loaded at run time: `--lib`, else `$PAM_REALSENSE`, else `C:/tools/librealsense/build/Release/realsense2.dll` on Windows, `librealsense2.so` elsewhere): colour RGB8 and depth Z16, 640 × 480 at 15 fps (works on USB 2), depth aligned to the colour pixels by librealsense's `align`. Listens on 127.0.0.1:7756. For each request line it waits for the next frame taken after the request and sends one header line `{"bytes": <JPEG length>, "depth_bytes": 614400, "pos_at_frame": [6 ticks]}`, the JPEG (quality 90) and the depth (u16 mm, little-endian, 0 = unknown), then closes. `pos_at_frame` comes from 7755 at the photo's capture time (the camera's global timestamp when it is within 2 s of the PC clock, else the arrival time minus 70 ms, `rscam::USB_LAG_S`). The request handling is `rscam::Frames`, which the twin arm uses as well.

Build librealsense once (Windows, Visual Studio 2022): unpack the `v2.59.2` source to `C:/tools/librealsense/src`, then

```
cmake -S src -B build -G "Visual Studio 17 2022" -A x64 -DBUILD_EXAMPLES=OFF -DBUILD_GRAPHICAL_EXAMPLES=OFF -DBUILD_TOOLS=OFF -DBUILD_GLSL_EXTENSIONS=OFF -DCHECK_FOR_UPDATES=OFF -DBUILD_WITH_DDS=OFF
cmake --build build --config Release --target realsense2
```

# Real pick

```
target/release/pam-arm pick-real <x mm> <y mm> [--shape box|cup|cyl] [--d mm] [--l mm] [--w mm] [--h mm] [--yaw deg] [--name word] [--go] [--arm host:port]
```

The object's rough position (arm base frame) and shape go in: `cup` = upright hollow cylinder of diameter `--d` and height `--h` (an upturned bottle cap), `box` = box `--l` × `--w` × `--h` (`--d` sets both sides), `cyl` = lying cylinder of length `--l`, cross-section `--w` × `--h`, axis at `--yaw`. `--name` is the physics material word (`phys::DENSITY`, `phys::SOFT`: `foam` is soft). Without `--go` it plans from the arm's current pose, prints the plan and moves nothing. With `--go`:

1. **Plan from where the arm is.** The scene is the current joint ticks (`q` line) and the one object. `plan pick` runs (docs/agent-cli.md): straight-line rise, transfer to `pre`, open, then a **straight Cartesian descent along the approach axis** (IK every 5 mm, `descend` waypoints) to `grasp`, close, and a straight lift (IK every 10 mm, `raise`). The physics runs every candidate as the 50 Hz command stream `phys::stream` builds, and the nominal passes go through the [perturbation gate](sim.md#perturbation-gate) with `--exec relook` (the steps below measure the object again and correct before closing, so ±2.5 mm is left around where the jaws land); only a plan with status `ok` is used, anything else (for example `not_robust`) stops here. Its `physics.trajectory` is converted to ticks (`kin::ticks_from_model`, rounded) and sent to 7757 as streams, cut at the stream's holds: the arm executes exactly the commands the physics was driven with (to tick rounding, ≤ 0.044°).
2. **Look.** At `look`, the descent waypoint where the object's box is furthest inside the wrist photo while both jaws are still 5 mm above its top (the wrist camera looks 36° forward from the gripper axis: right above the object at `pre` the object sits on the photo's top edge and only comes between the jaws on the way down), three photos, each put through the object finder (below); the median. More than 2 mm (or 5° of yaw) off: back up the descent to `open` (the stream in reverse), plan and verify again from there for the measured position, and down to the new `look`.
3. **Pre-close check.** Down the rest of the line to `grasp`, three more photos. The planned object position is where the plan put the object between the jaws (fixed jaw pad 5 mm outside its edge); the finder's position is compared with it (logged along the close axis and sideways, with the object's pixel centre). Within 2.5 mm (the relook residual the plan was gated with): close. 2.5–20 mm: back up the line, replan from the measured position (the look step then trusts this closer measurement and goes straight down). Over 20 mm or not found: stop. At most three replans in all.
4. **Close.** The gripper ticks tell held (more than 30 past the empty stop, 1354). Lift along the line, photograph, then put the object back down along the same line in reverse and open (the close stream in reverse).
5. **Return.** Whatever happened, every stream sent so far is played back in reverse to the starting pose (from the command nearest to where the arm stopped), then torque off. The way back passes the object exactly as the way in did, beside it on the straight line.

All motion goes through `real::Arm`'s three calls (state, stream, photo): `real::Tcp` talks to the three servers at `--arm`, `pam-arm pick-check` plugs in a simulated arm. Each run writes `data/real/<time>/` (`scene.txt` of the last plan, `look_<k>.png` / `grasp_<k>.png` and their `_seen.png` overlays, `lifted.png`, `log.json` with every plan summary, stream, photo measurement and decision).

## Object finder

`arm/src/locate.rs`, also `pam-arm locate <photo.png> <x mm> <y mm> [shape] --ticks <6 ticks> [--depth <u16 file>] [--out overlay.png]` for a saved photo. Model-based, region-based fitting (the idea of PWP3D / RBOT region trackers) instead of a colour-blob centroid:

- The object model (its shape and size) is placed on the desk at candidate poses (x, y and, unless round, yaw) within 30 mm of the expected position (25 mm at grasp height) and projected through the calibrated wrist camera at the photo's joint ticks. A pose scores the evidence inside its silhouette minus the evidence in a 4 mm band around it; coarse 2 mm / 5° grid, then 0.5 mm / 1°.
- Evidence per 2 × 2 pixel cell: the gripper (jaw meshes drawn at the current gripper angle, `kin::SelfMask`) is unknown and not counted. The desk is the most common chromaticity in the photo (a shadow darkens but keeps the chromaticity, so shaded desk falls in the same bin) with its 80th-percentile brightness. A cell is object if its chromaticity is 0.06 away from the desk's (more for dark cells, whose chromaticity is noise) or it is darker than 0.18 × the desk; desk if bright with the desk's chromaticity; anything else (a shadow) counts for neither.
- Depth is used only when a quarter of the photo has it (the camera beyond 17 cm; nearer the D435 gives no or false depth). The desk plane is refitted to the depth points; points more than 6 mm (+1 % of the range) above it are object, points at desk height are desk unless their colour says object (the inside of an upturned cap is at desk height).
- Found when at least 60 % of the decided cells inside the silhouette are object, at most 30 % of the band cells are, at least 35 % of the silhouette is in the photo and not behind the jaws (candidate poses mostly out of the photo are not considered), and the best pose is not on the edge of the search range. Otherwise not found, with the reason.

Because the whole 3D silhouette is fitted, an obliquely seen object's top and side do not bias the position, a jaw shadow or the jaw itself (wrong shape, masked) is not taken for the object, and an empty view is reported as not found rather than as the nearest dark blob.

## Pick check in the sim

```
target/release/pam-arm pick-check <scene.txt> [--trials 20] [--seed 1]
```

Runs `real::pick` (the same code as `pick-real --go`) against an in-process simulated arm, `pickcheck::SimArm`, with the scene's object as the believed position. Trial 0 leaves the object there, trials 1…N move it by up to ±15 mm in x and y and ±15° in yaw, and two more put it 40 mm away (outside the search range: the pick must stop without touching it). The simulated arm:

- streams: each tick command is turned back into model angles and applied for 20 ms in the physics (`phys::PhysScene::command`, the same call the plan's physics uses), with the servo server's collision stop (80 ticks, three times), gripper hold after a closing stream and settling;
- photos: the wrist camera rendered at the physics pose with the objects where the physics has them (`sim::Renderer`), a camera calibration error drawn per trial (1 mm, 0.3° per axis, 1 σ), the shadow of one light (shadow map from a light camera 0.8 m away, 50–75° up, random azimuth, shaded pixels × 0.4), 3 × 3 blur and ±6 noise, and D435 depth (`depth::d435_sim`);
- starts at the pose the real arm lifts to from rest (`START_DEG`), clear of an object moved towards the base.

It prints the success count (held and lifted 40 mm), the reasons of the failures, how many far trials stopped safely, and the error of every photo measurement against the physics position at that moment (look and grasp height separately); `data/pickcheck/<scene>_<time>/` has every trial's photos, overlays and log.

Results (2026-12-20, seed 1, 20 trials + 2 far trials per scene, 3 photos per measurement):

| Scene | Picked | Failures | Far trials stopped safely | Error at look: median / p95 / max | Error before closing: median / p95 / max | Object pushed before closing |
|---|---|---|---|---|---|---|
| `real_cap.txt` (34 mm cap) | 16 / 20 | 2 replans found no candidate passing in physics at the measured spot; 2 closed empty | 2 / 2 | 1.4 / 2.7 / 2.7 mm (108 photos) | 1.4 / 2.2 / 2.4 mm (54) | 0 mm in every trial |
| `real_foam.txt` (lying 40 mm foam) | 15 / 20 | 4 replans found no candidate passing in physics; 1 stopped after three replans (one look photo, the foam two-thirds outside it, put it 17 mm off) | 2 / 2 | 1.4 / 3.9 / 17.9 mm (114) | 1.4 / 2.8 / 2.8 mm (45) | 0.7 mm |

No trial knocked the object on the way down, and every run (failed or not) went back to the start without a collision stop. The two empty closes on the cap had the cap within 1.3 mm of the plan and the plan passed in physics at ±2.5 mm, yet the 15°-tilted grasp the replan chose closed beside it: a residual difference between the plan's one-run physics and the stopped-and-photographed execution, not localisation. The physics-fail replans are spots where no candidate holds the object in physics (the planner's coverage), not measurement errors.

## Real photos

`pam-arm locate` on the saved real wrist photos:

- **The failed run of 2026-12-20 (`data/real/1797750365`, `grasp_0`–`grasp_2`)**, taken at grasp height after the jaw had knocked the cap away; the old finder took the jaw's shadow for the cap (14–15 mm shifts, 3862–5789 px) and chased it. The new finder, with the logged joint ticks and the then-expected positions: not found in all three (fill 0.02, 0.03, 0.25 against 0.6; the jaw is masked and the shadow counts for neither side).
- **`cap_look2.png`** (wrist camera about 20 cm away, cap fully in view, with its joint ticks and aligned depth): found at (189.0, −1.5) mm from colour and geometry alone and at (189.0, −2.0) mm with depth (fill 0.96 / 0.93, spill 0.07): the two independent cues agree within 0.5 mm. Searched from four start guesses 20–40 mm apart, the same answer whenever the cap is within the 30 mm search range, and not found otherwise.
- **`cap_look.png`** (the camera turned away, no cap in view): not found.
- The hand-guided photos `g1`–`g8` have no recorded joint ticks, so they cannot be placed on the desk.

# Twin arm

```
target/release/pam-arm twin <scene.txt> [--arm 127.0.0.1:17755] [--robot <MJCF>] [--calib arm/calib/so101.json] [--log data/twin.log]
```

A stand-in for the real arm and its wrist camera: the same three servers, the same protocols, backed by the physics and the sim renderer. Every real-arm client runs against it unchanged with `--arm 127.0.0.1:17755`:

```
target/release/pam-arm twin arm/scenes/real_cap.txt
target/release/pam-arm pick-real 169 5 --shape cup --d 34 --h 13 --go --arm 127.0.0.1:17755
target/release/pam-arm calib --live --arm 127.0.0.1:17755 --calib arm/calib/so101.json --out data/twin_calib.json
target/release/pam-arm --live --arm 127.0.0.1:17755 --depth cam | ondevice --stream - ...
```

Give `calib --live` an `--out` when it reads the twin, so the real arm's `arm/calib/so101.json` stays as it is. Stop the twin with Ctrl-C.

- **Motion and state (17757, 17755).** `arm/src/motion.rs`, the code `pam-arm servo` runs; only the servo bus differs. The twin's bus is the physics world (`phys::PhysScene` on the scene), stepped every 2 ms on its own thread in step with the wall clock through the same servo model as the rest of the sim (`dynamics::ServoSim` with `arm/calib/so101_dyn.json`: gains, friction, latency, deadband, load friction, [docs/sysid.md](sysid.md)). Goals arrive as whole ticks; the servo torque stays within its torque limit (100 %, the gripper's 70 % while holding, 0 with torque off: only the actuator's velocity feedback is left). A read returns the joint angles as whole ticks and the load as the actuator force over its force limit × 1000.
- **Camera (17756).** `rscam::Frames`, the code `pam-arm camera` runs. 15 times a second the twin takes the arm and object poses from the physics at that instant, renders colour and true depth (`sim::Renderer`, 640 × 480, the calibrated wrist camera), turns the depth into D435 depth (`depth::d435_sim`) and hands the frame over 70 ms later (`rscam::USB_LAG_S`) with that instant as its capture time, so `pos_at_frame` comes from the twin's 17755 exactly as on the real arm.
- **Ticks.** The joint zero offsets come from the same calibration file the clients read (`--calib`, default `arm/calib/so101.json`): ticks = physics angle − offset (`kin::ticks_from_model`).
- **Start.** The arm is at the real rest pose (`real::REST` ticks) with torque off, as `pam-arm servo` starts.
- **Scene.** `desk_color` and `arm_color` (docs/sim.md) make the photos look like the real wrist photos: `real_cap.txt` has the measured white desk and grey arm parts.
- **Log.** Besides the servo events of `pam-arm servo`, every 30 s: physics steps, the longest lag behind the wall clock and the mean and longest step time; camera frames handed over and the longest capture-to-hand-over time.

## Twin runs (2026-12-20)

`pick-real 169 5 --shape cup --d 34 --h 13 --name cap --go --arm <twin>` against `twin arm/scenes/real_cap.txt` (cap at (169, 5) mm), from the rest pose: the look and the pre-close photos both put the cap at (169.0, 5.0) mm (0.0 mm shift, no replan); closed on the cap at 1603 ticks, held after lifting (1599 ticks), put it back, opened, and the reversed streams brought the arm back to the start with torque off (`back_to_start: true`, no collision stop). The same with the belief 15 mm off, `pick-real 180 -5 …`: the look photo saw the cap at (169.0, 5.0) mm (14.9 mm shift), the arm backed up the descent, replanned there and went down to a new look (0.0 mm), the pre-close check agreed (0.0 mm), held at 1603 ticks and returned to the start.

`calib --live --arm 127.0.0.1:17755` while the twin was driven through 25 poses, twice: 26 poses recorded each time, desk residual 0.30 and 0.33 mm before and after solving, solved joint zero changes 0.00 / 0.00 / 0.00 / 0.00° and 0.00 / 0.00 / 0.00 / −0.03° (lift, elbow, wrist flex, wrist roll): the twin's ticks, `pos_at_frame` timing and depth agree with the calibration it was started with.

Timing on the desktop while a run plans: 500 physics steps per second of wall time, 107–121 µs per step on average (longest 2.7 ms), at most 4–6 ms behind the wall clock (the physics thread runs at time-critical priority); 447–449 frames per 30 s, capture to hand-over at most 200 ms (the GPU is shared with training).

## Where the twin differs from the real arm

- **Servo dynamics.** A MuJoCo position actuator driven by the fitted servo model (`pam-arm sysid`), not the STS3215's own loop (P 32, D 32, 1 kHz inside the servo) or its PWM; the load reading is force over force limit, not the servo's duty register. Holding still the twin settles 3–15 ticks from the goal on lift and elbow (gravity sag through the fitted gain); how far the real arm settles from the same goals has not been compared pose by pose.
- **Gripper stop.** The real gripper stops about 24 ticks short of a free goal (friction); the twin 7–13 (rest pose gripper 1470 against the real 1453–1457).
- **Torque off.** The twin's arm keeps sinking with torque off (lift from 1424 to 1390 ticks in 33 s at the rest pose, about 1 tick/s): MuJoCo's friction loss is a soft constraint. The real arm stays put at rest.
- **Bus timing.** Reading the twin's six servos takes no time; the real serial read of six servos takes milliseconds, so the real poll is slower than 50 Hz.
- **Camera.** Rendered photos (no shadows, no exposure, blur or noise, no jaw tape texture), true-depth-based D435 depth, a fixed 70 ms transfer delay; capture to hand-over grows to 140–200 ms when the GPU is busy.
- **Calibration.** The twin is exactly the calibrated camera and joint zeros; the real arm's error after calibration (a few mm on the desk) is not in it.
- **Objects.** The scene's objects are where the scene file puts them; the cap is a rigid 4 g hollow cylinder (the real one is 3 g and flexes).
