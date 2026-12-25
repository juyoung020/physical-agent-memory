# Real arm

Commands that connect the real SO-101 and its wrist D435 to PAM and move it, and one that stands in for both with the simulation:

| Command | What it does |
|---|---|
| `pam-arm servo <port>` | servo server: joint states on 7755, motions on 7757 |
| `pam-arm camera` | wrist camera server: colour and aligned depth on 7756 |
| `pam-arm move <object> --to <x> <y> --go` | moves one object of the live map to another place: plan, collision check, grasp, carry, set down, rest, and a look at the map ([below](#move-an-object)) |
| `pam-arm rest` | takes the arm to the rest pose and turns the torque off; it does not start while the jaws hold an object |
| `pam-arm twin <scene.txt>` | twin arm: the same three servers backed by the physics and the sim renderer, on 17755 · 17756 · 17757 |

`pam-arm servo` is the one place in the repository that sends motions to the servos.

Clients take one address for all three servers, `--arm <host:port>`: state on that port, camera on port + 1, motion on port + 2. The default is the real arm, `127.0.0.1:7755`; the twin is `--arm 127.0.0.1:17755`. Every command that reads or moves the arm takes it. The other commands that move it: [agent-cli.md](agent-cli.md).

# Servo server

`pam-arm servo` drives the six STS3215 servos on one serial line (IDs 1–6, 1 Mbps).

## Start and stop

```
target/release/pam-arm servo COM12 [--log data/servo.log]      # Windows
target/release/pam-arm servo /dev/ttyACM0 [--log data/servo.log] # Linux (sets the port with stty)
target/release/pam-arm servo /dev/ttyACM0 --acc 100             # slower: 10000 ticks/s² at most (the default is 254)
```

It reads the six servos once (fails if any does not answer) and logs their control registers (max torque 16, P 21, D 22, I 23, deadbands 26/27, smallest and largest position 9/11 (`pos_min`, `pos_max`), acceleration 41, largest acceleration 85, supply voltage 62, temperature 63, model 3; this arm: P 32, D 32, I 0, deadband 1 tick, max torque 100 %, 11.8–11.9 V, acceleration 0. The server sets the largest acceleration, 50 from the factory in units of 100 ticks/s², to 254 at its start). A new largest acceleration (85) applies only once the acceleration register (41) has been written. The server writes `--acc <0-254>` (default 254, in units of 100 ticks/s²) to register 41 of all six servos at the start and again with every motion, since the servos forget it when the power dips; `acc` in the trace's `registers` is the value read back. With 254 the arm trails its goals by 67 ms. In traces from before 2026-12-25 the joints speed up and slow down at about 5000 ticks/s², also in those of 2026-12-24 whose `acc_max` is 254, because 41 had not been written. 0 moves like 254, 100 is slower. Then it listens on 127.0.0.1:7755 and 127.0.0.1:7757 and polls the servos at 50 Hz. Stop it with Ctrl-C; the servos keep their last state (torque stays as the last motion left it). A server that starts while the torque is on takes over what the jaws hold: when the gripper stands more than 12 ticks wider than its goal (register 42, not below 1333, where the servo cuts it) it is squeezing an object, `hold` is true and every following motion keeps squeezing (`motion::ADOPT`; on the real arm an empty close is 6 to 11 ticks wide of the goal, a grasp 14 and more). When the gripper servo does not answer in 20 tries the server does not start, instead of taking the jaws for empty. The number of the object on the map is not known then: `pam-arm seq "go by 0 0 -40; open; rest" --go` puts it down. Run a copy of the binary (for example `target/release/pam-arm-servo.exe`) when you keep rebuilding: Windows locks a running executable.

The wrist camera server on 7756 asks 7755 for the joint ticks at each photo's capture time.

## 7755 state (read)

One JSON line per request line:

| Request | Answer |
|---|---|
| any line (`{"cmd":"state"}`) | `{"pos":[6 ticks], "load":[6 loads, 0–1000], "hold":true or false, "age":<s>}`, the last reading and how long ago it was read (below 0.1 s while the servos answer; when their power is out the pose stays the last one and `age` grows). `hold`: the jaws are blocked by something, also when they closed on nothing. The gripper load tells a thin rim in the jaws (184–500) from an empty close (72); the live map takes it as the grasp |
| `{"cmd":"state","t":<unix s>}` | `{"pos":[6 ticks], "age":<s>}` interpolated at time t from the last 4 s of readings (the pose when a photo was taken). `age`: how much older than t the newest reading is, 0 when the servos were read after t |

## 7757 motion

Two request forms, one JSON line each. The server closes the connection at the first line that is not JSON, so an HTTP request from a web page open on this computer ends at its first line and its body is never read as a motion. Answer line when done: `{"ok":true,"pos":[...]}`, or `{"ok":false,"why":"...","pos":[...]}`. One motion runs at a time: a request that comes while another runs is answered `ok: false` at once and is not started.

- **Keys** `{"keys":[[t, [6 ticks]], ...], "torque_off_end": true|false}` with t in seconds from the start, increasing.
- **Stop** `{"stop": true}` on another connection, answered at once with `{"ok":true,"running":true or false}`. A running keys motion slows down along its way within 0.2 s (90 ticks at 900 ticks/s), holds there with the torque on and the jaws as tight as they were, and answers its own caller `ok: false`, `stopped by request`; a stream holds where it is. When nothing runs, the next motion is refused if it comes within 1 s, so a program that is planning between two motions is stopped too; a motion with `torque_off_end` (going to rest) is let through.
- **Caller gone.** A keys motion whose caller closes the connection before the answer (Ctrl-C) stops in the same way. One with `torque_off_end` goes on to its end and turns the torque off, so the arm is not left in the air. A caller that only closes its sending side (`nc -N`) still gets its answer, which may then have spaces in front: the server sends one now and then to tell the two apart.
- **Planned from** (optional): `"from": [6 ticks]`, the pose the way was checked from. When an arm joint stands more than 60 ticks from it (another program moved the arm in between, or it sagged without power), the request is answered `ok: false` and nothing moves. A motion that ended unsettled goes on to its goal after its answer, so a pose anywhere on that rest of the way counts as the same. `move`, `seq`, `sweep`, `rest`, `look`, `touch` and the way to a learned policy send it.
- **Held object** (optional): `"hold_id": <memory object id>`, the object the request grasps or carries (`pam-arm move` sends it on the grasp and carry requests). While that request runs, and after it as long as the jaws hold, every answer of the state port also carries `"hold_id"`, and `pam-arm live` puts it in the grasp it streams when the gripper closes on something (`Grasp.id` = that memory id, frame flag `GRASP_MEM_ID`), so the map takes that object as the one in the gripper instead of guessing the nearest.
- `"grasps": false` (optional, sent by `push` and `press`): the closed fingertips only push. When the closing jaws catch on an edge the state port still answers `"hold": false`, so the map leaves the object on the desk. It lasts until the jaws open.
- Before the first key every servo's speed limit is lifted, its goal set to where it is, and torque switched on.
- Keys: the goal follows the straight line from key to key, averaged over 0.12 s (`motion::goal_at`), so the arm turns the corner at a key without stopping there; a change of 900 ticks/s then takes at most 15,000 ticks/s², the servos give 25,400. It is sent to all six servos at once (sync write) every 20 ms.
- **Collision stop.** If any arm joint is more than 250 ticks (22°) behind its goal or loaded over 900 (of 1000) on ten readings in a row (lower limits stop on a joint that only lags: at 80 ticks, 600 and three readings that was so in 18 of 20 stops, at a load of 200 to 460), the goal is set to where the arm is and the rest of the keys are dropped (`ok: false`, the joint errors and loads in `why`). Torque stays on. A joint that pushes with a load over 650 and moves less than 12 ticks over ten readings stops the motion the same way (`jammed`), and so does the wrist roll of the real arm at a load over 450 (the [camera cable](#when-the-wrist-cameras-cable-catches)).
- **Pan held back by the cable.** The camera cable pulls the pan like a rubber band: the joint still creeps on, so the collision stop only came once the supply had sagged to 7 V. On the real arm the pan therefore stops when its load is over 500 while it trails its goal by more than 50 ticks on five readings in a row. The arm then goes back over the goals it came by, at 300 ticks/s and with a held object squeezed all the while, to where the pan load was last under 350 (200 ticks at most), and holds there with the torque on. The answer is `ok: false` with the reason and `"pan_limit"`, the tick where the pan was caught. In the 4,498 recordings up to 2026-12-25 the rule catches the two real snags 0.27 and 0.30 s earlier, at 11.5 V, and besides them only five motions of one minute on 2026-12-23 that the jam rule stops as well (the pan stood pushing at a load of 570 to 950). `PAM_TRACES=<folder> cargo test -p pam-arm snags_in_the_traces -- --ignored --nocapture` counts it again. The way back has been tried on a simulated cable only.
- **Camera cable.** On the real arm a request with a key outside the wrist-roll range `kin::ROLL` (966 to 2961 ticks with the joint zeros of `arm/calib/so101.json`; the camera cable catches beyond it) is refused before anything moves; the goals of a stream are held at its ends.
- **Power dip.** When the servos have not answered for 0.5 s, the goal waits; when they answer again the torque is switched on where the arm is then and the request ends with `ok: false`. After 3 s without an answer it ends too.
- **Shared power.** The loads of the six servos together are kept near 1800 of 6000: when the sum grows toward it, every goal is pulled back toward the read position by the same share, and let go again within 0.4 s. A gripper that holds something keeps its goal, so the object stays squeezed as hard as before. In 2300 recordings the sum passed 2400 three times, and each time all six servos went off together for 1.6 s and the arm sagged; up to 2000 it never happened. A power supply with more current would lift this limit (`POWER` in `arm/src/motion.rs`).
- **Gripper executor**, the same sequence as `pam-arm drive`: a key that closes the gripper more than 100 ticks below where it actually is at the key's start is a closing key. In it, once the gripper has closed more than 20 ticks and has stayed within 7 ticks over 5 readings while its goal is more than 13 ticks further closed, the jaws are on something: the goal goes 23 ticks past that angle, and after 0.3 s the gripper's torque limit drops to 70 % and its goal follows 61 ticks inside the current angle (holding). A key that opens more than 37 ticks past the held angle releases (torque limit 100 %). A held object stays squeezed from one request to the next.
- **Settling.** After the last key it waits until the arm joints stay within 3 ticks for 0.2 s (at most 1.5 s).
- **Arriving.** A keys request that has settled with an arm joint more than 60 ticks from its last key answers `ok: false` with `stopped short of the goal: joint 3 is 74 ticks from it (load 600)`, holds where it is and leaves the torque on, also with `torque_off_end`. In 3,703 real motions that had been answered `ok: true`, joints that nothing blocked stopped at most 43 ticks short (the shoulder of a stretched arm). The 18 beyond 60 (63 to 336) all stood still against something at a load of 450 to 1000, or had lost their power, so none of them was a success; the collision stop alone would let 6 of them pass. A motion that is blocked on the way and comes back (`touch`, `push`, `press`, setting down on the desk) is judged by its last key only. Requests with `"settle": false`, `until_hold` that ended with a grasp, and streams are not judged: the arm is still moving there.
- `"settle": false` (keys, or the stream's `{"end": true, "settle": false}`) answers as soon as the last goal is given, 0.12 s after the last key. A keys request that arrives within 0.5 s goes on from that goal, not from where the lagging arm is read. `pam-arm seq` uses it before and after a learned policy. When nothing follows for 1 s and an arm joint stands more than 60 ticks from that goal, the goal is set to where the arm is, so a blocked arm does not go on pushing (`motion::Arm::idle`).
- `"until_hold": true` ends the motion as soon as the jaws hold something they closed on in this request (or are fully shut on nothing), 0.3 s after contact, instead of waiting for the remaining keys.
- `torque_off_end: true` switches all torque off after settling, and the gripper's torque limit back to 100 %. The torque register (40) of every servo is read back and written up to three times; when one still is not off, or does not answer, the request ends with `ok: false` and names it. Send it with a motion that ends at the rest pose: the arm rests on its own there and should not hold against the motors.

Every key reached, contact, hold, release, collision stop and answer is appended to the log with its time.

The state and motion protocols, the key interpolation, the gripper executor, the collision stop, settling and torque off are one module, `arm/src/motion.rs`, behind a servo bus with five operations (read positions and loads, sync-write goals, enable at a pose, torque off, gripper torque limit). `pam-arm servo` gives it the serial bus; `pam-arm twin` gives it the physics. Both run literally the same code for every motion.

**Motion trace.** Each motion request is also recorded command by command in `servo_trace/<unix ms>.jsonl` next to the log (default `data/servo_trace/`; the twin writes `twin_trace/` next to its log), and the answer carries its path as `"trace"` (`arm/src/motion.rs`, shared by the servo server and the twin). First line: the request (`start` ticks, `keys` or `stream` and `dt`, `torque_off_end`, `unix`, the servo `registers`). Then one line per goal sent (every 20 ms plus the bus time): `tc` send time and `cmd` the six goal ticks sent, `tr` the read time (middle of the read) with `read` the six ticks and `load` the six loads (0–1000), and `grip` the gripper executor state (`free`, `squeeze`, `hold`), and `volt` the supply voltage at the gripper servo (real arm only); times are seconds from the request's start. Settling is recorded the same way. Last line: `{"end": <answer>}`. `pam-arm sysid` replays these traces in the physics ([docs/sysid.md](sysid.md)).

## Pace

`move`, `seq`, `sweep`, `rest` and `look` time their keys in one place, `timed` in `arm/src/moveto.rs`: the joint that needs longest sets the time of a segment, at up to 900 ticks/s (gripper 1200; shoulder 600 and elbow 650 where they lift), and `motion::goal_at` rounds the changes of speed. With the jaws shut everything goes at 0.6 of that (`HELD`), so that a pinched object does not slip. `seq` carries at full pace when the physics says that this grasp stands it: before it sets an object down it runs the whole way both ways from the grasp as it happened, at full pace with an object 1.3 times as heavy and 0.8 times the friction, and goes fast when that object slides less than 3 mm further in the jaws and stands at its place (`foreseen.brisk` in the answer). On the twin 36 of 50 objects were carried that way, which saves 0.6 s of 4.2 s for setting down and resting. `PACE` multiplies all of it; `PAM_PACE=<0.3 to 1.5>` in the environment of a command sets another value. The looks and the steps that push or touch something keep their time, and the learned policies have their own pace.

Which grasp is taken does not depend on the pace: the way of a grasp is judged by `effort`, the time it takes at a slower fixed pace (`JUDGE`). Judged by the real time the arm chooses more upright grasps of bowls, mugs and boxes, and those do not stand when set down.

On the twin (2026-12-25), "Pick O0; place on O1; rest" on 62 scenes:

| | |
|---|---:|
| time in the median | 7.5 s |
| object on the box · answered `ok` | 50 · 53 |
| off the middle of the box, median · largest | 5 · 28 mm |
| largest lag of an arm joint, 95 of 100 motions (stop: 250) | 88 ticks |
| sum of the six loads, 95 of 100 motions (pulled back from 1800) | 1511 |

On the 16 scenes where objects slip most, three times each, 28 of 48 end on the box with `HELD` 0.6 and 19 when the held object also goes at full pace.

| on the twin | |
|---|---:|
| motion of a `sweep` (without the looks) | 4.7 s |
| `rest` from two poses over the desk, jaws open | 3.1 · 2.3 s |
| open a drawer (`grab`, `go by`, `open`, `rest`), 6 runs | 9.0 to 9.1 s |
| `press button; rest`, 3 runs | 4.9 s |

**Real arm**, 2026-12-25, `sweep`, `look` and `rest` with an empty hand at 0.5, 0.75 and 1: no stop, the sum of the loads at most 1148, 11.7 V. Given the same goals the twin reads sums 11 % higher in the median and 1346 at most; joint by joint its loads are within 17 %. The higher sums in the table come from the held object (the jaws alone read up to 600 on a wide one) and from motions that turn several joints at once.

**Waiting between motions.** In those 62 scenes the arm waits 0.4 s in the median for the choice of the grasp, which is computed while it goes to the object, and 0.2 s after the grasp for the way and the look ahead at how the object will stand. A photo counts for `sweep` and `look` when it was taken in the 0.2 s in which the arm was found to stand still, before the answer.

## Ticks

Joint angle (model degrees) to ticks: `2047 + (deg − offset) × 4096 / 360` with the joint offsets of `arm/calib/so101.json`. Gripper: the servo turns the moving jaw 1:1, so 4096 ticks are a full turn as on the other joints; 1333 ticks = −10.94° (`kin::GRIP_TICK0`, `kin::GRIP_RAD0`, fitted to the jaw outlines in the wrist photos). The real gripper stops about 24 ticks (2°) short of a free goal in either direction; closed on itself (taped pads) it stops at about 1354 ticks (−9.1°). That empty stop drifts from day to day (1339–1354 measured), so `pam-arm grip-cal` measures it: the arm rises from rest, closes the empty gripper once, writes the tick to `data/cache/grip_empty.json` and goes back to rest with the torque off. `pam-arm move` (held, slipped) and the grasp test of `pam-arm live` use the measured tick, or `kin::GRIP_EMPTY_TICK` (1354, also the simulation's value) when there is none.

# Camera server

```
target/release/pam-arm camera [--lib <realsense2 library>] [--check]
```

Opens the D435 through librealsense 2's C API, loaded at run time from `--lib`, `$PAM_REALSENSE`, the usual install and source build folders of the system, then the system library path; it takes the first of version 2.59 or newer (the list: [setup.md](setup.md#software)). `--check` opens the camera, prints its name, serial number, firmware and USB type and one frame's colour and depth size, and exits without starting the server. The server: colour RGB8 and depth Z16, 640 × 480 at 15 fps (works on USB 2), depth aligned to the colour pixels by librealsense's `align`. Listens on 127.0.0.1:7756. For each request line it waits for the next frame taken after the request and sends one header line `{"bytes": <JPEG length>, "depth_bytes": 614400, "t": <capture time>, "pos_at_frame": [6 ticks]}`, the JPEG (quality 90) and the depth (u16 mm, little-endian, 0 = unknown), then closes. The capture time is the one the driver gives when it maps the camera's clock to the host's (librealsense global time; the server prints `capture time: from the driver` at start), otherwise the hand-over time (after the JPEG encode) minus 0.13 s (`rscam::CAM_LAG_S`), and `pos_at_frame` comes from 7755 at that time. The request handling is `rscam::Frames`, which the twin arm uses as well.

When the camera stops sending (USB unplugged, 5 s without a frame) the server stays up, tries to open it again every 2 s and answers requests with `{"error": "<why>"}` until photos come again.

**Capture time on Linux.** Measured on the real arm (2026-12-22, librealsense 2.59.2): the arm swings each of pan, elbow and wrist over a tape roll that stands still, and the roll's centre is placed with the joint pose at a trial time. With the driver's time the centres of 257 moving frames lie 1.3 mm (median) around one point, as close as those of still frames (1.3 mm); with hand-over − 0.13 s they spread 5.8 mm. The driver's time is 77–82 ms before hand-over there.

**Capture delay without the driver's time.** 0.13 s is measured on the real arm (2026-12-21, D435 on USB 2 at 15 fps, librealsense on Windows without UVC metadata, whose frame timestamps sit at the hand-over end): the 166 s high sweep recorded with every frame (2582 frames, servo state polled at about 150 Hz alongside) and scored against its own still frames.
- Depth points of the moving frames lie closest to the still frames' points at a pose 0.12–0.14 s before hand-over, in both halves of the sweep and for each joint moving alone (shoulder pan, elbow, wrist flex, wrist roll).
- Split by direction of motion, the desk height of frames moving one way and the other way differs at the hand-over pose (elbow 7.9 mm, wrist flex 11.3 mm, shoulder pan 1.3 mm, wrist roll 0.9 mm) and agrees within 0.2 mm at 0.12–0.13 s.
- At the hand-over pose, the desk point under the image centre of a moving frame sits 15 mm (median; 36 mm at the 90th percentile) from where it is at capture.
- Desk height of single moving frames over a clear desk patch (x 240–380 mm, y −120–40 mm): spread (standard deviation) 4.3 mm at the hand-over pose and 2.7 mm at capture for frames above 100 ticks/s, 2.4 and 1.6 mm at 40–100 ticks/s; still frames 1.9 mm.

The supported setup is the D435 on USB 2 at 640 × 480, 15 fps (USB 3 works the same). librealsense comes from the RealSense SDK 2.0 v2.59.2 Windows installer (`RealSense.SDK-WIN10-2.59.2.11152.exe` on the [librealsense releases](https://github.com/realsenseai/librealsense/releases/tag/v2.59.2)), or from a source build: unpack the `v2.59.2` source to `C:/tools/librealsense/src`, then (Visual Studio 2022)

```
cmake -S src -B build -G "Visual Studio 17 2022" -A x64 -DBUILD_EXAMPLES=OFF -DBUILD_GRAPHICAL_EXAMPLES=OFF -DBUILD_TOOLS=OFF -DBUILD_GLSL_EXTENSIONS=OFF -DCHECK_FOR_UPDATES=OFF -DBUILD_WITH_DDS=OFF
cmake --build build --config Release --target realsense2
```

# Move an object

```bash
target/release/pam-arm move O23 --to 364 160          # plan only
target/release/pam-arm move tape --to 364 160 --go    # move the real arm
```

The object is an id (`O23`), a name if only one object has it (one thing the map holds twice, centres within 3 cm, counts as one), or a place `<x mm> <y mm>`. It is read from the live map (`--mem`, default `data/memory/desk`). The plan starts from the arm's pose on the servo server; a plan-only call without a servo server starts from the rest pose (`start` in the answer).

1. The object and its neighbours are the closed meshes of the map ([agent-cli.md](agent-cli.md#move-an-object-real-arm)), split into convex pieces for the collision check. A neighbour piece that overlaps the object is cut back to 9 mm from it; a neighbour that would lose more than half (paper under it) is left out and listed in `ignored_neighbours`. The neighbours are grown by 10 mm (`room_mm`), by 5 mm or by nothing when no path keeps that room.
2. The grasp candidates are those of `drive grasps` (tilts 35, 25, 15, 7 and 0°, 40 each), computed in the same process. The gripper model they need (pad gaps, jaw sizes, closing axis) is measured once in a physics scene and kept in `data/cache/jaw_<hash>.json`; the hash covers the robot MJCF with its servo parameters and the calibration file. Each candidate gets waypoints to the new place with the gripper direction kept, or turned by 30, 60 or 90° either way.
3. Every plan is checked without simulation: the joint path from the start pose over the grasp, carry and set-down back to rest is swept with the arm's collision shapes (pam-physics `pp_sweep`: 29 points per segment, conservative advancement, GJK on convex hulls) against the desk and the scene objects.
   - Before closing, the open jaws must clear the object; while held, the object moves with the gripper and must clear the other objects; after opening, the arm must clear the object at its new place.
   - The jaw pads may touch the desk 3 mm deep while grasping and setting down, and at the rest pose where they lie on the desk. Objects the arm already touches at the start are skipped until the arm leaves them.
   - The object set down must not overlap another object.
   - Robustness: with the object 7 mm off in ±x and ±y, the approach must still clear it and the shift along the closing axis must stay inside the jaw margin, in at least 3 of 4 (`shaken_ok`).
   - Of the plans that pass, the best is taken: a short motion, little turning, jaws square across the object and near its middle. The answer gives its smallest clearance (`clearance_mm`, `closest`), the check time `plan_ms` and its stages `stages_ms`.
4. With `--go` every joint moves at up to 900 ticks/s, and against gravity the shoulder at 600 and the elbow at 650 ([pace](#pace)). Before closing, the arm corrects its sag once (0.3 s): the servos stop a few ticks short under gravity, which leaves the gripper tip 5–16 mm low before the correction (30 moves) and about 5 mm after it (`tip_off_mm`: before, after). After closing, the gripper load or opening must show a held object; when the jaws are empty, or the object slips while it is lifted, they open and retreat, the arm looks at the spot and grasps once more where the map now has the object (`--tries`, default 2), then rests. A servo stop, or a pan load over 800 while the pan stands nearly still, ends the move with the torque on.
5. In a chain (`--then`) the next move is planned as soon as the jaws have backed off, from there and without waiting for the map: the map takes 2 to 4 s to show an object at its new place, so until it has seen it again the tool plans with the object where it was set down.
6. After the last move the arm looks at the new place for 1 s before it goes to rest, with the gripper wide open (2500 ticks) so the jaw does not cover the depth camera. The pose is the nearest to its usual one that has the whole object in the wrist picture and looks within 25° of straight down (a flatter view drags the depth of object edges over the desk). Then `map` tells, once per object, where the map has it.

The answer is one JSON line. On failure: `ok: false`, `stage` (`find`, `plan`, `approach`, `grasp`, `carry`, `home`, `check`), `why`, and `next`, what to do then ([agent-cli.md](agent-cli.md#move-an-object-real-arm) lists them). The scene and the answer are kept in `data/real/move_<time>/`.

The planning model of the arm is the robot MJCF with every mesh cut down to its convex hull points, compiled once into `data/cache/plan_<hash>.mjb` (9 MB, opens in about 15 ms; the full model is 60 MB and takes 100 ms). It is kept only if its hulls match the full model's within 0.01 mm.

Plan-only times on this PC (12 cores, the desk memory of 2026-12-22, `/usr/bin/time`, whole process):

| Move | Wall | `plan_ms` | Result |
|---|---|---|---|
| first call, no cache (O4 screwdriver to 350, 150) | 0.52 s | 494 | jaw model 289 ms, planning model 173 ms |
| O4 screwdriver to 350, 150 | 0.05 s | 51 | across, 4/4 |
| O5 tape to 364, 160 | 0.09 s | 89 | rim, 4/4 |
| O5 tape to 240, 69 | 0.09 s | 93 | rim, 4/4 |
| O6 screw to 230, 120 | 0.04 s | 39 | across, turned −30°, 3/4 |
| O3 cable to 300, 200 | 0.04 s | 39 | refused: the carried cable hits the tape |
| O5 tape to 300, 250 | 0.08 s | 82 | refused: the tape set down on O14 paper |

Splitting a mesh into pieces takes up to 0.6 s the first time (kept in `data/hull`; `sweep` does it ahead), 15 ms after that.

# Twin arm

```
target/release/pam-arm twin <scene.txt> [--arm 127.0.0.1:17755] [--robot <MJCF>] [--calib arm/calib/so101.json] [--log data/twin.log] [--poses <file>]
```

A stand-in for the real arm and its wrist camera: the same three servers, the same protocols, backed by the physics and the sim renderer. Every real-arm client runs against it unchanged with `--arm 127.0.0.1:17755`:

```
target/release/pam-arm twin arm/scenes/real_cap.txt
target/release/pam-arm move 169 5 --to 200 -40 --go --arm 127.0.0.1:17755
target/release/pam-arm calib --live --arm 127.0.0.1:17755 --calib arm/calib/so101.json --out data/twin_calib.json
target/release/pam-arm live --arm 127.0.0.1:17755
```

The joints of the twin answer like the real ones: given the goals of 90 motions of the real arm with an empty hand (2026-12-25), the fingertips are 0.9 mm (RMS, fast motion) from the real ones. The hand also gives as the real one does when it is pressed on the desk ([docs/sysid.md](sysid.md#servo-model)).

Give `calib --live` an `--out` when it reads the twin, so the real arm's `arm/calib/so101.json` stays as it is. Stop the twin with Ctrl-C.

- **Motion and state (17757, 17755).** `arm/src/motion.rs`, the code `pam-arm servo` runs; only the servo bus differs. The twin's bus is the physics world (`phys::PhysScene` on the scene), stepped every 2 ms on its own thread in step with the wall clock through the same servo model as the rest of the sim (`dynamics::ServoSim` with `arm/calib/so101_dyn.json`: gains, friction, latency, acceleration, load friction, [docs/sysid.md](sysid.md)). Goals arrive as whole ticks; the servo torque stays within its torque limit (100 %, the gripper's 70 % while holding, 0 with torque off: only the actuator's velocity feedback is left). A read returns the joint angles as whole ticks and the load as the actuator force over its force limit × 1000.
- **Load.** The load the twin reads back is the share of its full output the servo model gives, 0 to 1000 ([docs/sysid.md](sysid.md#servo-model)), 0 with torque off. Given the same goals it is 15 to 44 off the real reading (RMS, per joint).
- **Camera (17756).** `rscam::Frames`, the code `pam-arm camera` runs. 15 times a second the twin takes the arm and object poses from the physics at that instant, renders colour and true depth (`sim::Renderer`, 640 × 480, the calibrated wrist camera), turns the depth into D435 depth (`depth::d435_sim`) and hands the frame over 0.13 s later (`rscam::CAM_LAG_S`, the real camera's measured delay) with that instant as its capture time, so `pos_at_frame` comes from the twin's 17755 exactly as on the real arm.
- **Ticks.** The joint zero offsets come from the same calibration file the clients read (`--calib`, default `arm/calib/so101.json`): ticks = physics angle − offset (`kin::ticks_from_model`).
- **Start.** The arm is at the real rest pose (`source::REST` ticks) with torque off, as `pam-arm servo` starts.
- **Scene.** `desk_color` and `arm_color` (docs/sim.md) make the photos look like the real wrist photos: `real_cap.txt` has the measured white desk and grey arm parts.
- **Log.** Besides the servo events of `pam-arm servo`, every 30 s: physics steps, the longest lag behind the wall clock and the mean and longest step time; camera frames handed over and the longest capture-to-hand-over time.

## Twin runs (2026-12-20)

`calib --live --arm 127.0.0.1:17755` while the twin was driven through 25 poses, twice: 26 poses recorded each time, desk residual 0.30 and 0.33 mm before and after solving, solved joint zero changes 0.00 / 0.00 / 0.00 / 0.00° and 0.00 / 0.00 / 0.00 / −0.03° (lift, elbow, wrist flex, wrist roll): the twin's ticks, `pos_at_frame` timing and depth agree with the calibration it was started with.

Timing on the desktop while a run plans: 500 physics steps per second of wall time, 107–121 µs per step on average (longest 2.7 ms), at most 4–6 ms behind the wall clock (the physics thread runs at time-critical priority); 447–449 frames per 30 s, capture to hand-over at most 200 ms (the GPU is shared with training).

## Where the twin differs from the real arm

- **Servo dynamics.** A MuJoCo position actuator driven by the fitted servo model (`pam-arm sysid`), not the STS3215's own loop (P 32, D 32, 1 kHz inside the servo) or its PWM; the load reading is force over force limit, not the servo's duty register. Holding still the twin settles 3–15 ticks from the goal on lift and elbow (gravity sag through the fitted gain); how far the real arm settles from the same goals has not been compared pose by pose.
- **Gripper stop.** The real gripper stops about 24 ticks short of a free goal (friction); the twin 7–13 (rest pose gripper 1470 against the real 1453–1457).
- **Torque off.** The twin's arm keeps sinking with torque off (lift from 1424 to 1390 ticks in 33 s at the rest pose, about 1 tick/s): MuJoCo's friction loss is a soft constraint. The real arm stays put at rest.
- **Bus timing.** Reading the twin's six servos takes no time; the real serial read of six servos takes milliseconds, so the real poll is slower than 50 Hz.
- **Camera.** Rendered photos (no shadows, no exposure, blur or noise, no jaw tape texture), true-depth-based D435 depth, a fixed 0.13 s capture-to-hand-over delay, longer when the GPU is busy.
- **Calibration.** The twin is exactly the calibrated camera and joint zeros; the real arm's error after calibration (a few mm on the desk) is not in it.
- **Objects.** The scene's objects are where the scene file puts them; the cap is a rigid 4 g hollow cylinder (the real one is 3 g and flexes).

## When the wrist camera's cable catches

Seen on 2026-12-24: after the wrist had turned to 3862 ticks beside a pen, the white USB cable of the camera ran between the jaws and the wrist stopped at 3590 to 3620 on the way back, at every arm pose and jaw opening, the roll load rising evenly from 200 to 1000. The server stops the arm when that load stays over 450 for ten readings (without a cable in the way it stayed below 432 in some 3,400 recordings; on the way in it had already been at 644). What freed it, in steps of 45 to 60 ticks with a look at all six loads after each one:

1. Raise the arm and bend the wrist back (wrist flex 2600). The roll then passed 3350 with a load of 32 and went back to 2072.
2. The cable still crossed the picture. With the arm high (`[1877, 1297, 1907, 3109]`) turn the roll to 280 and back to 1004, open the jaws to 2750 and close them again: the cable slid out over the moving jaw.

The recordings show that the cable had been in the way before: joints pushed with a load over 450 without moving in 15 of 163 recordings (counted per 200 ticks of wrist roll) above 3200 ticks, among them the elbow at 3377 and the wrist flex at 3327, and in 11 of some 8,000 below. `kin::ROLL` therefore ends at 2961.
