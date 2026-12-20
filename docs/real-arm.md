# Real arm

Three commands connect the real SO-101 and its wrist D435 to PAM:

| Command | What it does |
|---|---|
| `pam-arm servo <port>` | servo server: joint states on 7755, motions on 7757 |
| `pam-arm camera` | wrist camera server: colour and aligned depth on 7756 |
| `pam-arm pick-real <x> <y> ...` | plans a pick in the sim and carries it out on the real arm through 7757 |

`pam-arm servo` is the one place in the repository that sends motions to the servos.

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

## Ticks

Joint angle (model degrees) to ticks: `2047 + (deg − offset) × 4096 / 360` with the joint offsets of `arm/calib/so101.json`. Gripper: the servo turns the moving jaw 1:1, so 4096 ticks are a full turn as on the other joints; 1333 ticks = −10.94° (`kin::GRIP_TICK0`, `kin::GRIP_RAD0`, fitted to the jaw outlines in the wrist photos). The real gripper stops about 24 ticks (2°) short of a free goal in either direction; closed on itself (taped pads) it stops at about 1354 ticks (−9.1°).

# Camera server

```
target/release/pam-arm camera [--lib <realsense2 library>]
```

Opens the D435 through librealsense 2's C API (loaded at run time: `--lib`, else `$PAM_REALSENSE`, else `C:/tools/librealsense/build/Release/realsense2.dll` on Windows, `librealsense2.so` elsewhere): colour RGB8 and depth Z16, 640 × 480 at 15 fps (works on USB 2), depth aligned to the colour pixels by librealsense's `align`. Listens on 127.0.0.1:7756. For each request line it waits for the next frame taken after the request and sends one header line `{"bytes": <JPEG length>, "depth_bytes": 614400, "pos_at_frame": [6 ticks]}`, the JPEG (quality 90) and the depth (u16 mm, little-endian, 0 = unknown), then closes. `pos_at_frame` comes from 7755 at the photo's capture time (the camera's global timestamp when it is within 2 s of the PC clock, else the arrival time minus 70 ms).

Build librealsense once (Windows, Visual Studio 2022): unpack the `v2.59.2` source to `C:/tools/librealsense/src`, then

```
cmake -S src -B build -G "Visual Studio 17 2022" -A x64 -DBUILD_EXAMPLES=OFF -DBUILD_GRAPHICAL_EXAMPLES=OFF -DBUILD_TOOLS=OFF -DBUILD_GLSL_EXTENSIONS=OFF -DCHECK_FOR_UPDATES=OFF -DBUILD_WITH_DDS=OFF
cmake --build build --config Release --target realsense2
```

# Real pick

```
target/release/pam-arm pick-real <x mm> <y mm> [--shape cup|box] [--d mm] [--h mm] [--go]
```

The object's rough position (arm base frame) and size go in; `--shape cup` is an upright hollow cylinder of diameter `--d` (an upturned bottle cap), `box` a square box of side `--d`; `--h` is the height. Without `--go` it prints the plan and moves nothing. With `--go`:

1. `plan pick` on a scene holding that one object (physics candidates, sag-compensated commands).
2. To the plan's `open` pose (gripper open, about 7 cm above). The object is measured again in the wrist photo: the pixels that are neither desk (bright, unsaturated) nor gripper (the jaw mask drawn from the arm meshes), projected onto the plane one third of the object's height above the desk. Depth is not used (the D435 gives false depth nearer than 17 cm). More than 3 mm off: plan again there (twice at most).
3. Down to the grasp pose; measure again. More than 3 mm off: 15 mm up, over, down again (twice at most). More than 15 mm off or nothing found: stop without closing.
4. Close; the gripper ticks tell held (more than 30 past the empty stop, 1354). Lift, photograph, put the object back where it was.
5. Whatever happened: open, up, to the rest pose with torque off.

Each run writes `data/real/<time>/` (`scene.txt`, `grasp_<n>.png`, `lifted.png`, `log.json` with every motion and measurement).
