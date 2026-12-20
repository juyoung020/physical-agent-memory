# Real arm

Three commands connect the real SO-101 and its wrist D435 to PAM, and one stands in for both with the simulation:

| Command | What it does |
|---|---|
| `pam-arm servo <port>` | servo server: joint states on 7755, motions on 7757 |
| `pam-arm camera` | wrist camera server: colour and aligned depth on 7756 |
| `pam-arm pick-real <x> <y> ...` | plans a pick in the sim and carries it out on the real arm through 7757 |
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

Request line: `{"keys":[[t, [6 ticks]], ...], "torque_off_end": true|false}` with t in seconds from the start, increasing. Answer line when done: `{"ok":true,"pos":[...]}`, or `{"ok":false,"why":"...","pos":[...]}`.

- Before the first key every servo's speed limit is lifted, its goal set to where it is, and torque switched on.
- Between keys the goal moves along a minimum-jerk curve, sent to all six servos at once (sync write) every 20 ms.
- **Collision stop.** If any arm joint is more than 80 ticks (7°) behind its goal or loaded over 600 (of 1000) on three readings in a row, the goal is set to where the arm is and the rest of the keys are dropped (`ok: false`, the joint errors and loads in `why`). Torque stays on.
- **Gripper executor**, the same sequence as `pam-arm drive`: a key that closes the gripper more than 100 ticks below where it actually is at the key's start is a closing key. In it, once the gripper has closed more than 20 ticks and has stayed within 7 ticks over 5 readings while its goal is more than 13 ticks further closed, the jaws are on something: the goal goes 23 ticks past that angle, and after 0.3 s the gripper's torque limit drops to 70 % and its goal follows 61 ticks inside the current angle (holding). A key that opens more than 37 ticks past the held angle releases (torque limit 100 %).
- **Settling.** After the last key it waits until the arm joints stay within 3 ticks for 0.2 s (at most 1.5 s).
- `torque_off_end: true` switches all torque off after settling, and the gripper's torque limit back to 100 %. Send it with a motion that ends at the rest pose: the arm rests on its own there and should not hold against the motors.

Every key reached, contact, hold, release, collision stop and answer is appended to the log with its time.

The state and motion protocols, the key interpolation, the gripper executor, the collision stop, settling and torque off are one module, `arm/src/motion.rs`, behind a servo bus with five operations (read positions and loads, sync-write goals, enable at a pose, torque off, gripper torque limit). `pam-arm servo` gives it the serial bus; `pam-arm twin` gives it the physics. Both run literally the same code for every motion.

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
target/release/pam-arm pick-real <x mm> <y mm> [--shape cup|box] [--d mm] [--h mm] [--go] [--arm host:port]
```

The object's rough position (arm base frame) and size go in; `--shape cup` is an upright hollow cylinder of diameter `--d` (an upturned bottle cap), `box` a square box of side `--d`; `--h` is the height. Without `--go` it prints the plan and moves nothing. With `--go`:

1. `plan pick` on a scene holding that one object (physics candidates, sag-compensated commands).
2. To the plan's `open` pose (gripper open, about 7 cm above). The object is measured again in the wrist photo: the pixels that are neither desk (bright, unsaturated) nor gripper (the jaw mask drawn from the arm meshes), projected onto the plane one third of the object's height above the desk. Depth is not used (the D435 gives false depth nearer than 17 cm). More than 3 mm off: plan again there (twice at most).
3. Down to the grasp pose; measure again. More than 3 mm off: 15 mm up, over, down again (twice at most). More than 15 mm off or nothing found: stop without closing.
4. Close; the gripper ticks tell held (more than 30 past the empty stop, 1354). Lift, photograph, put the object back where it was.
5. Whatever happened: open, up, to the rest pose with torque off.

Each run writes `data/real/<time>/` (`scene.txt`, `grasp_<n>.png`, `lifted.png`, `log.json` with every motion and measurement).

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

- **Motion and state (17757, 17755).** `arm/src/motion.rs`, the code `pam-arm servo` runs; only the servo bus differs. The twin's bus is the physics world (`phys::PhysScene` on the scene, the robot MJCF with the per-joint servo gains and friction fitted to the real arm), stepped every 2 ms on its own thread in step with the wall clock. Each step every servo's position actuator gets the goal the way an STS3215 takes it: whole ticks, no drive within the 1-tick deadband, and the actuator target clipped so the servo torque stays within its torque limit (100 %, the gripper's 70 % while holding, 0 with torque off: only the actuator damping is left). A read returns the joint angles as whole ticks and the load as the actuator force over its force limit × 1000.
- **Camera (17756).** `rscam::Frames`, the code `pam-arm camera` runs. 15 times a second the twin takes the arm and object poses from the physics at that instant, renders colour and true depth (`sim::Renderer`, 640 × 480, the calibrated wrist camera), turns the depth into D435 depth (`depth::d435_sim`) and hands the frame over 70 ms later (`rscam::USB_LAG_S`) with that instant as its capture time, so `pos_at_frame` comes from the twin's 17755 exactly as on the real arm.
- **Ticks.** The joint zero offsets come from the same calibration file the clients read (`--calib`, default `arm/calib/so101.json`): ticks = physics angle − offset (`kin::ticks_from_model`).
- **Start.** The arm is at the real rest pose (`real::REST` ticks) with torque off, as `pam-arm servo` starts.
- **Scene.** `desk_color` and `arm_color` (docs/sim.md) make the photos look like the real wrist photos: `real_cap.txt` has the measured white desk and grey arm parts. With the default wood-grain desk `pick-real`'s object finder takes the whole desk for the object.
- **Log.** Besides the servo events of `pam-arm servo`, every 30 s: physics steps, the longest lag behind the wall clock and the mean and longest step time; camera frames handed over and the longest capture-to-hand-over time.

## Twin runs (2026-12-20)

`pick-real 169 5 --shape cup --d 34 --h 13 --go` against `twin arm/scenes/real_cap.txt`, three runs with the same result: the pre-pose relook saw the cap 8.3–8.6 mm off and replanned twice (3.8 mm), the grasp-height relook 7.2–7.3 mm then 2.7 mm; the gripper stopped on the cap at 1607–1609 ticks, held at 70 % (`held: true`, 1596 ticks after lifting), set it down and opened. On the way back to rest the moving jaw came down on the rim of the cap (put back at the measured (172, 3) mm) and the collision stop fired (`err 40 load 622` on the elbow), so `back_to_rest` was false. The same command with the cap at (200, 30) mm (`--arm` unchanged, scene line moved) held the cap (1607 ticks) and reached rest at `[2045, 1419, 2957, 2817, 2067, 1470]`; the real arm's rest readings are `[2045, 1421, 2960, 2812, 2068, 1453–1457]`.

`calib --live --arm 127.0.0.1:17755` while the twin was driven through 25 poses, twice: 26 poses recorded each time, desk residual 0.30 and 0.33 mm before and after solving, solved joint zero changes 0.00 / 0.00 / 0.00 / 0.00° and 0.00 / 0.00 / 0.00 / −0.03° (lift, elbow, wrist flex, wrist roll): the twin's ticks, `pos_at_frame` timing and depth agree with the calibration it was started with.

Timing on the desktop while a run plans: 500 physics steps per second of wall time, 107–121 µs per step on average (longest 2.7 ms), at most 4–6 ms behind the wall clock (the physics thread runs at time-critical priority); 447–449 frames per 30 s, capture to hand-over at most 200 ms (the GPU is shared with training).

## Where the twin differs from the real arm

- **Servo dynamics.** A MuJoCo position actuator with the fitted gain and friction, not the STS3215's own loop (P 32, D 32, 1 kHz inside the servo) or its PWM; the load reading is force over force limit, not the servo's duty register. Holding still the twin settles 3–15 ticks from the goal on lift and elbow (gravity sag through the fitted gain); how far the real arm settles from the same goals has not been compared pose by pose.
- **Gripper stop.** The real gripper stops about 24 ticks short of a free goal (friction); the twin 7–13 (rest pose gripper 1470 against the real 1453–1457).
- **Torque off.** The twin's arm keeps sinking with torque off (lift from 1424 to 1390 ticks in 33 s at the rest pose, about 1 tick/s): MuJoCo's friction loss is a soft constraint. The real arm stays put at rest.
- **Bus timing.** Reading the twin's six servos takes no time; the real serial read of six servos takes milliseconds, so the real poll is slower than 50 Hz.
- **Camera.** Rendered photos (no shadows, no exposure, blur or noise, no jaw tape texture), true-depth-based D435 depth, a fixed 70 ms transfer delay; capture to hand-over grows to 140–200 ms when the GPU is busy.
- **Calibration.** The twin is exactly the calibrated camera and joint zeros; the real arm's error after calibration (a few mm on the desk) is not in it.
- **Objects.** The scene's objects are where the scene file puts them; the cap is a rigid 4 g hollow cylinder (the real one is 3 g and flexes).
