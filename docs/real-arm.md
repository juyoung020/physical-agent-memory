# Real arm

Three commands connect the real SO-101 and its wrist D435 to PAM, and one stands in for both with the simulation:

| Command | What it does |
|---|---|
| `pam-arm servo <port>` | servo server: joint states on 7755, motions on 7757 |
| `pam-arm camera` | wrist camera server: colour and aligned depth on 7756 |
| `pam-arm move <object> --to <x> <y> --go` | moves one object of the live map to another place: plan, collision check, grasp, carry, set down, rest, and a look at the map ([below](#move-an-object)) |
| `pam-arm rest` | takes the arm to the rest pose and turns the torque off; the jaws open on the way, so a held object falls |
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
| any line (`{"cmd":"state"}`) | `{"pos":[6 ticks], "load":[6 loads, 0–1000]}`, the last reading. The gripper load tells a thin rim in the jaws (184–500) from an empty close (72); the live map takes it as the grasp |
| `{"cmd":"state","t":<unix s>}` | `{"pos":[6 ticks]}` interpolated at time t from the last 4 s of readings (the pose when a photo was taken) |

## 7757 motion

Two request forms, one JSON line each. Answer line when done: `{"ok":true,"pos":[...]}`, or `{"ok":false,"why":"...","pos":[...]}`.

- **Keys** `{"keys":[[t, [6 ticks]], ...], "torque_off_end": true|false}` with t in seconds from the start, increasing.
- **Held object** (optional, both kinds): `"hold_id": <memory object id>`, the object the request grasps or carries (`pam-arm move` sends it on the grasp and carry requests). While that request runs, every answer of the state port also carries `"hold_id"`, and `pam-arm live` puts it in the grasp it streams when the gripper closes on something (`Grasp.id` = that memory id, frame flag `GRASP_MEM_ID`), so the map takes that object as the one in the gripper instead of guessing the nearest.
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

Joint angle (model degrees) to ticks: `2047 + (deg − offset) × 4096 / 360` with the joint offsets of `arm/calib/so101.json`. Gripper: the servo turns the moving jaw 1:1, so 4096 ticks are a full turn as on the other joints; 1333 ticks = −10.94° (`kin::GRIP_TICK0`, `kin::GRIP_RAD0`, fitted to the jaw outlines in the wrist photos). The real gripper stops about 24 ticks (2°) short of a free goal in either direction; closed on itself (taped pads) it stops at about 1354 ticks (−9.1°). That empty stop drifts from day to day (1339–1354 measured), so `pam-arm grip-cal` measures it: the arm rises from rest, closes the empty gripper once, writes the tick to `data/cache/grip_empty.json` and goes back to rest with the torque off. `pam-arm move` also writes it when its jaws close on nothing. `pam-arm move` (held, slipped) and the grasp test of `pam-arm live` use the measured tick, or `kin::GRIP_EMPTY_TICK` (1354, also the simulation's value) when there is none.

# Camera server

```
target/release/pam-arm camera [--lib <realsense2 library>] [--check]
```

Opens the D435 through librealsense 2's C API, loaded at run time from the first of: `--lib`, `$PAM_REALSENSE`, the RealSense SDK 2.0 install folder (`C:/Program Files (x86)/Intel RealSense SDK 2.0/bin/x64/realsense2.dll`, also `.../RealSense SDK 2.0/...`), the source build `C:/tools/librealsense/build/Release/realsense2.dll`, then `realsense2.dll` on `PATH` (`librealsense2.so` elsewhere). `--check` opens the camera, prints its name, serial number, firmware and USB type and one frame's colour and depth size, and exits without starting the server. The server: colour RGB8 and depth Z16, 640 × 480 at 15 fps (works on USB 2), depth aligned to the colour pixels by librealsense's `align`. Listens on 127.0.0.1:7756. For each request line it waits for the next frame taken after the request and sends one header line `{"bytes": <JPEG length>, "depth_bytes": 614400, "t": <capture time>, "pos_at_frame": [6 ticks]}`, the JPEG (quality 90) and the depth (u16 mm, little-endian, 0 = unknown), then closes. The capture time is the one the driver gives when it maps the camera's clock to the host's (librealsense global time; the server prints `capture time: from the driver` at start), otherwise the hand-over time (after the JPEG encode) minus 0.13 s (`rscam::CAM_LAG_S`), and `pos_at_frame` comes from 7755 at that time. The request handling is `rscam::Frames`, which the twin arm uses as well.

**Capture time on Linux.** Measured on the real arm (2026-12-22, librealsense 2.59.2): the arm swings each of pan, elbow and wrist over a tape roll that stands still, and the roll's centre is placed with the joint pose at a trial time. With the driver's time the centres of 257 moving frames lie 1.3 mm (median) around one point, as close as those of still frames (1.3 mm); with hand-over − 0.13 s they spread 5.8 mm. The driver's time is 77–82 ms before hand-over there. The constant had been measured on the Windows PC, so every frame taken in motion was placed with a pose about 50 ms too old.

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

The object is an id (`O23`), a name if only one object has it (one thing the map holds twice, centres within 3 cm, counts as one), or a place `<x mm> <y mm>`. It is read from the live map (`--mem`, default `data/memory/desk`). `--shape ring|box|cyl` overrides the shape guessed from the name (tape, cup, mug, bowl, ring: ring; the rest: box). The plan starts from the arm's pose on the servo server; a plan-only call without a servo server starts from the rest pose (`start` in the answer).

1. The object and its neighbours become a scene (`scene.txt`, the same lines `pam-arm drive` reads). A neighbour box that overlaps the object loses the overlapping end; one that would lose more than half (paper under it) is left out and listed in `ignored_neighbours`.
2. The grasp candidates are those of `drive grasps` (tilts 35° and 15°, 40 each), computed in the same process. The gripper model they need (pad gaps, jaw sizes, closing axis) is measured once in a physics scene and kept in `data/cache/jaw_<hash>.json`; the hash covers the robot MJCF with its servo parameters and the calibration file. Each candidate gets waypoints to the new place with the gripper direction kept, or turned by ±30°.
3. Every plan is checked without simulation: the joint path from the start pose over the grasp, carry and set-down back to rest is swept with the arm's collision shapes (pam-physics `pp_sweep`: 29 points per segment, conservative advancement, GJK on convex hulls) against the desk and the scene objects.
   - Before closing, the open jaws must clear the object; while held, the object moves with the gripper and must clear the other objects; after opening, the arm must clear the object at its new place.
   - The jaw pads may touch the desk 3 mm deep while grasping and setting down, and at the rest pose where they lie on the desk. Objects the arm already touches at the start are skipped until the arm leaves them.
   - The object set down must not overlap another object.
   - Robustness: with the object 7 mm off in ±x and ±y, the approach must still clear it and the shift along the closing axis must stay inside the jaw margin, in at least 3 of 4 (`shaken_ok`).
   - Plans go shortest first, different grasps first; the first that passes is taken. The answer gives its smallest clearance (`clearance_mm`, `closest`), the check time `plan_ms` and its stages `stages_ms`.
4. With `--go` the pan and wrist joints move at 350 ticks/s and the shoulder and elbow at 200 ticks/s (500 trips the servo server's collision stop; at 350 the shoulder and elbow, which hold the arm against gravity, fall 86 ticks behind with loads of 344–372 when they turn 600–860 ticks, as when carrying the tape or going home from a low pose, and the server stops the arm), segments last at least 0.8 s, closing and opening 1.0 s, the hold 0.4 s. Before closing, the arm corrects its sag once (0.3 s): the servos stop a few ticks short under gravity, which left the gripper tip 5–16 mm low in 30 moves and about 5 mm after the correction (`tip_off_mm`: before, after). After closing, the gripper load or opening must show a held object; empty jaws open and retreat, the arm looks at the spot and grasps once more where the map now has the object (`--tries`, default 2), then rests. A slip while lifting, a servo stop or a pan load over 220 while the pan stands nearly still (under 100 ticks/s: turning fast with an object reads 224 by itself) ends the move with the torque on.
5. After setting down, the arm looks at the new place for 1 s before it goes to rest: from the poses around its usual one it takes the nearest that has the whole object in the wrist picture and looks within 25° of straight down (a flatter view drags the depth of object edges over the desk). The gripper is wide open (2500 ticks) for this: a half-open moving jaw hides one eye of the D435, and depth covered 60 % of the picture at 1800 ticks, 78 % at 2072 and 95 % at 2500. Any sweep over the desk should open it that far too.
   The look matters: an object gripped at one side slides and turns in the jaws. A tape roll measured with the depth camera before and after a move had shifted 17 mm against the gripper, so the map must see the object at its new place before the next grasp.
6. The answer's `map` says whether the live map shows the object at the new place (`seen_at_goal`, `off_goal_mm`) and what stayed at the old one.

The answer is one JSON line. On failure: `ok: false`, `stage` (`find`, `plan`, `approach`, `grasp`, `carry`, `home`), `why`, and `next`, what to do then ([agent-cli.md](agent-cli.md#move-an-object-real-arm) lists them). The scene and the answer are kept in `data/real/move_<time>/`.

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

Most of a ring's time is the grasp candidates (about 40 ms: inverse kinematics for 96 candidates); a box takes about 12 ms there.

# Real pick

```
target/release/pam-arm pick-real <x mm> <y mm> [--shape box|cup|cyl] [--d mm] [--l mm] [--w mm] [--h mm] [--yaw deg] [--name word] [--place <x mm> <y mm>] [--mem <memory folder>] [--go] [--arm host:port]
```

The object's rough position (arm base frame) and shape go in: `cup` = upright hollow cylinder of diameter `--d` and height `--h` (an upturned bottle cap), `box` = box `--l` × `--w` × `--h` (`--d` sets both sides), `cyl` = lying cylinder of length `--l`, cross-section `--w` × `--h`, axis at `--yaw`. `--name` is the physics material word (`phys::DENSITY`, `phys::SOFT`: `foam` is soft). Without `--go` it plans from the arm's current pose, prints the plan and moves nothing. With `--go`:

1. **Plan from where the arm is.** With `--place x y` the place is planned and gated first (a pick plan for the same object at that spot from the starting pose); when it does not pass, the run ends here without moving. The scene is the current joint ticks (`q` line) and the one object. `plan pick` runs (docs/agent-cli.md): straight-line rise, transfer to `pre`, open, then a **straight Cartesian descent along the approach axis** (IK every 5 mm, `descend` waypoints) to `grasp`, close, and a straight lift (IK every 10 mm, `raise`). The physics runs every candidate as the 50 Hz command stream `phys::stream` builds, and the nominal passes go through the [perturbation gate](sim.md#perturbation-gate) with `--exec relook` (the steps below measure the object again and correct before closing, so ±2.5 mm is left around where the jaws land); only a plan with status `ok` is used, anything else (for example `not_robust`) stops here. Its `physics.trajectory` is converted to ticks (`kin::ticks_from_model`, rounded) and sent to 7757 as streams, cut at the stream's holds: the arm executes exactly the commands the physics was driven with (to tick rounding, ≤ 0.044°). When no plan passes at the believed position (it may be wrong, inside the resting arm's footprint or out of reach), plans are tried 10, 20 and 30 mm around it in 8 directions; the first that passes is used only to bring the camera there, and the arm replans for wherever the object is found.
2. **Look.** At `look`, the descent waypoint where the object's box is furthest inside the wrist photo while both jaws are still 5 mm above its top (the wrist camera looks 36° forward from the gripper axis: right above the object at `pre` the object sits on the photo's top edge and only comes between the jaws on the way down), three photos, each put through the object finder (below); the median. More than 2 mm (or 5° of yaw) off: back up the descent to `open` (the stream in reverse), plan and verify again from there for the measured position, and down to the new `look`. **Not found** (in practice the remembered position is often 20–40 mm off, and the object then sits on the photo's edge or outside it): the same photos are searched wide (70 mm around the belief, accepting a fit with only 12 % of the object in view); failing that, the arm backs up to `open`, whose photo reaches further, and searches wide there. A wide fit only moves the camera: the arm replans for it, goes to the new `look` and measures again normally. Nothing within 70 mm: stop.
3. **Pre-close check.** Down the rest of the line to `grasp`, three more photos. The planned object position is where the plan put the object between the jaws (fixed jaw pad 5 mm outside its edge); the finder's position is compared with it (logged along the close axis and sideways, with the object's pixel centre). Within 2.5 mm (the relook residual the plan was gated with): close. 2.5–20 mm: back up the line, replan from the measured position (the look step then trusts this closer measurement and goes straight down). Over 20 mm or not found: stop. At most four replans in all.
4. **Close.** The gripper ticks tell held (more than 15 past the empty stop, 1354; `kin::grip_holds`, the same test the plan's physics applies, [docs/sim.md](sim.md#physics)). Lift along the line, photograph, then put the object back down along the same line in reverse and open (the close stream in reverse). With `--place x y` the object goes there instead: the pick plan for the same object at that position, made and verified before the pick (step 1); the arm moves from its lifted pose to that plan's lifted pose (gripper held at its closed ticks, minimum-jerk timing from stop to stop between waypoints, at most 6 ticks per 20 ms command at the peak). The carry is checked like the plan's own path (`act::carry_path`): the arm meshes and the held object (a box around the gripper tip, the object's width + 5 mm, its height + 5 mm below the tip) against the desk (5 mm clearance) and the other objects (10 mm margin). When the joint-space line touches something, both ends rise straight up to a common height (the higher end + 0, 30, 60 or 90 mm, the lowest that is clear) and the arm crosses between them; when none is clear the pick is refused before the arm moves (checked from the plans' lifted poses) or, after lifting, the object goes back down where it was picked. `--mem <memory folder>` puts the memory's other live objects into the pick and place plans' physics scenes and the carry check (objects within the target's radius + 15 mm, its own pieces, are left out), plays that plan's lift and close in reverse (down, then open) and photographs the placed object (`placed.png`). The way back is then that plan's commands from the start to `grasp`, in reverse, with the jaws open. When no plan passes at the place position, the object is put back where it was picked.
**Looks for the map.** Once every plan passed, and before the arm descends, it looks at the pick spot and comes back, so that the live map has the object even if no sweep saw it. After setting down with `--place`, it looks at the place spot before returning, so the map sees the object at its new place (the set-down object is right under the jaws, inside the depth camera's minimum range). A look pose comes from the family of the real high sweep's poses (shoulder lift 1450–1850, elbow 1750–2650, wrist flex 2700–3117 ticks, wrist roll at rest, shoulder pan within ±0.3 rad of the spot's bearing, 9 × 9 × 9 × 7 grid): the one that puts the spot nearest the photo centre, at least 10 % from the edges and 0.17–0.45 m from the camera, with the gripper tip 8 cm or more above the desk, and with the spot's object (its radius + 10 mm) clear of the jaws in the photo (`Grip`'s self mask). The jaws are open during a look (2100 ticks): closed jaws cover the photo centre. The route is found with the jaws as they were and they open over the second half of its last segment, away from the desk; going back they close while the arm moves, so the live grasp test (arm still while closing) does not read it as a grasp. The way there is checked like the carry (`act::carry_path`: arm meshes clear of the desk and of the objects, the spot's object included, rising when needed) and the pose is held 5 s (enough keyframes for the map to show the object, which needs 5 observations). Before the place look the arm first goes back up the place plan's descent to its pre-grasp pose with the jaws open (at the grasp pose the wrist is inside the placed object's margin). Spots from x 200 mm on can be seen at y −10 mm; 180 and 190 mm cannot, so `--place 180 …` sets down without the look. (Views solved by inverse kinematics leaned the shoulder back past rest with the wrist rolled −90°; on the twin the wrist roll load reached 608 and the way home stopped on the servo collision stop.)

5. **Return.** Whatever happened, every stream sent so far is played back in reverse to the starting pose, the jaws staying open from the first open command on (closing them at the pre-grasp pose with the arm still would read as a grasp in the live map) (from the command nearest to where the arm stopped, gripper included, the latest of equally near commands: the lifted pose has the arm joints of the open-jaw pre-grasp pose), then torque off. The way back passes the object exactly as the way in did, beside it on the straight line.

**Planning time.** The plan's physics includes the object to pick and the memory objects within 6 cm of the arm along any candidate path (the arm's link axes sampled every 1 cm at 8 steps between waypoints; 6 cm plus the held object's half diagonal at the gripper); the rest cannot be touched without first pushing one of those, which already fails the candidate. Dry runs (no `--go`, servo state at the rest pose, 2026-12-21) next to memories of 24–34 objects (`--mem`): 1.1–1.5 s where the physics with every object took 11.7–19.0 s; when the believed spot has no plan and the search rings are planned (about 1 s per spot), 5.1 and 16.9 s where it took 17.3 and 63.1 s. The plan, physics verdict, waypoints and command stream are the same as with every object (6 targets; `plan pick` on 10 sim targets too). Without a memory a dry run is 0.7–2.4 s, most of it the perturbation gate.

All motion goes through `real::Arm`'s three calls (state, stream, photo): `real::Tcp` talks to the three servers at `--arm`, `pam-arm pick-check` plugs in a simulated arm. Each run writes `data/real/<time>/` (`scene.txt` of the last plan, `look_<k>.png` / `grasp_<k>.png` and their `_seen.png` overlays, `lifted.png`, `log.json` with every plan summary, stream, photo measurement and decision).

## Where the bottle cap can be picked

Plans for the upturned 34 × 13 mm cap from the rest pose, y = −10 mm (`cargo test -p pam-arm -- --ignored robust_grid --nocapture`, `GRID_X` · `GRID_Y` · `GRID_G` pick the grid; the start gripper tick, 1477 or 1766, changes nothing). Only straight-down grasps hold the cap; the gate needs 29 of 32 perturbed worlds (`act::ROBUST_PASS` 0.9):

| x (mm) | 180 | 200 | 220 | 240 | 250 | 258 | 265 | 273 | 285 | 300 |
|---|---|---|---|---|---|---|---|---|---|---|
| worlds passed (best straight-down candidate) | 32 | 32 | 32 | 31 | 31 | 31 | 31 | 31 | 31 | — |
| plan | ok | ok | ok | ok | ok | ok | ok | ok | ok | no candidate |

The one failing world (cap at ×0.63 mass, grip force ×0.86) drops the cap in the shake; the closed gripper stops at 1598–1599 ticks (the real arm 1534–1541). The lift of a straight-down grasp rises to the highest of 12 · 9 · 7 cm whose whole straight line solves (at 258 mm the 9 cm end is at the edge of reach, IK error 3.2 mm).

## Object finder

`arm/src/locate.rs`, also `pam-arm locate <photo.png> <x mm> <y mm> [shape] --ticks <6 ticks> [--depth <u16 file>] [--out overlay.png]` for a saved photo. Model-based, region-based fitting (the idea of PWP3D / RBOT region trackers) instead of a colour-blob centroid:

- The object model (its shape and size) is placed on the desk at candidate poses (x, y and, unless round, yaw) within 30 mm of the expected position (25 mm at grasp height; 70 mm for the wide search) and projected through the calibrated wrist camera at the photo's joint ticks. A pose scores the evidence inside its silhouette minus the evidence in a 4 mm band around it; coarse 2 mm / 5° grid, then 0.5 mm / 1°.
- Evidence per 2 × 2 pixel cell: the gripper (jaw meshes drawn at the current gripper angle, `kin::SelfMask`) is unknown and not counted. The desk is the most common chromaticity in the photo (a shadow darkens but keeps the chromaticity, so shaded desk falls in the same bin) with its 80th-percentile brightness. A cell is object if its chromaticity is 0.06 away from the desk's (more for dark cells, whose chromaticity is noise) or it is darker than 0.18 × the desk; desk if bright with the desk's chromaticity; anything else (a shadow) counts for neither.
- Depth is used only when a quarter of the photo has it (the camera beyond 17 cm; nearer the D435 gives no or false depth). The desk plane is refitted to the depth points; points more than 6 mm (+1 % of the range) above it are object, points at desk height are desk unless their colour says object (the inside of an upturned cap is at desk height).
- Found when at least 60 % of the decided cells inside the silhouette are object, at most 30 % of the band cells are, at least 35 % of the silhouette is in the photo and not behind the jaws (12 % and at least 240 object pixels for the wide search; candidate poses with less in view are not considered), and the best pose is not on the edge of the search range. Otherwise not found, with the reason. `pam-arm locate … --wide` runs the wide search.

Because the whole 3D silhouette is fitted, an obliquely seen object's top and side do not bias the position, a jaw shadow or the jaw itself (wrong shape, masked) is not taken for the object, and an empty view is reported as not found rather than as the nearest dark blob.

## Pick check in the sim

```
target/release/pam-arm pick-check <scene.txt> [--trials 20] [--seed 1] [--offset 15]
```

Runs `real::pick` (the same code as `pick-real --go`) against an in-process simulated arm, `pickcheck::SimArm`, with the scene's object as the believed position. Trial 0 leaves the object there, trials 1…N move it by up to ±`--offset` mm (default 15) in x and y and ±15° in yaw, and two more put it 90 mm away (outside the wide search: the pick must stop without touching it). The simulated arm:

- streams: each tick command is turned back into model angles and applied for 20 ms in the physics (`phys::PhysScene::command`, the same call the plan's physics uses), with the servo server's collision stop (80 ticks, three times), gripper hold after a closing stream and settling;
- photos: the wrist camera rendered at the physics pose with the objects where the physics has them (`sim::Renderer`), a camera calibration error drawn per trial (1 mm, 0.3° per axis, 1 σ), the shadow of one light (shadow map from a light camera 0.8 m away, 50–75° up, random azimuth, shaded pixels × 0.4), 3 × 3 blur and ±6 noise, and D435 depth (`depth::d435_sim`);
- starts at the pose the real arm lifts to from rest (`START_DEG`), clear of an object moved towards the base.

It prints the success count (held and lifted 40 mm), the reasons of the failures, how many far trials stopped safely, and the error of every photo measurement against the physics position at that moment (look and grasp height separately); `data/pickcheck/<scene>_<time>/` has every trial's photos, overlays and log.

Results (seed 1, 20 trials + 2 far trials per scene; `real_cap.txt` ±15 mm on 2026-12-21 with `impratio` 15 and the lower-lift fallback, the other rows 2026-12-20, 3 photos per measurement, with the fitted servo model and the 32-world robustness gate of `plan pick`):

| Scene, object moved up to | Picked | Failures | Far trials stopped safely | Wide search used | Error at look: median / p95 / max | Error before closing: median / p95 / max |
|---|---|---|---|---|---|---|
| `real_cap.txt`, ±15 mm | 20 / 20 | — | 2 / 2 | 0 | 1.3 / 2.3 / 2.7 mm (114 photos) | 1.3 / 2.2 / 2.4 mm (60) |
| `real_cap.txt`, ±40 mm | 12 / 20 | 8 no plan at the measured spot (4 in physics, 1 in the gate, 3 unreachable near the base) | 2 / 2 | 12 trials | 1.3 / 5.1 / 11.7 mm (99) | 1.3 / 2.5 / 2.5 mm (36) |
| `real_foam.txt`, ±15 mm | 14 / 20 | 6 no plan passed (4 in physics, 2 in the robustness gate) | 2 / 2 | 0 | 1.4 / 3.5 / 3.9 mm (99) | 1.4 / 2.8 / 2.8 mm (42) |
| `real_foam.txt`, ±40 mm | 7 / 20 | 13 no plan passed (6 in physics, 7 in the gate) | 2 / 2 | 11 trials | 1.7 / 11.6 / 19.2 mm (85) | 1.2 / 2.3 / 2.3 mm (21) |

Every plan that passed the gate was held and lifted (cap 66–67 mm, foam 74–76 mm): the failures are all spots where no plan passed. No trial pushed the object on the way down (at most 0.7 mm before closing), and every run, failed or not, went back to the start without a collision stop. Before closing the object was always within 2.5 mm of where the photo put it. The far misses at ±40 mm are objects the wide search cannot see from the plan's look and `open` poses (beyond 70 mm, or cut off behind the jaws); the plan failures are spots where no candidate holds the object (the planner's coverage).

The physics judges a grasp with the gripper test `pick-real` applies ([docs/sim.md](sim.md#physics)). A grasp tilted 15° over the 1.5 mm-walled cap can hold it in the physics with the moving jaw inside the cap, pinching the wall against the fixed jaw: the gripper stops at 1355–1356 ticks, 1–2 past the empty stop, while the physics lifts the cap 70–91 mm. `pick-real` reads those ticks as an empty close and reopens, so the gate counts that grasp as `closed_empty`; with the cap scenes it passes only vertical grasps. The 15 tick margin keeps the foam held: across the perturbed worlds the physics squeezes it to 1381–1536 ticks.

## Real photos

`pam-arm locate` on the saved real wrist photos:

- **The failed run of 2026-12-20 (`data/real/1797750365`, `grasp_0`–`grasp_2`)**, taken at grasp height after the jaw had knocked the cap away; the old finder took the jaw's shadow for the cap (14–15 mm shifts, 3862–5789 px) and chased it. The new finder, with the logged joint ticks and the then-expected positions: not found in all three (fill 0.02, 0.03, 0.25 against 0.6; the jaw is masked and the shadow counts for neither side).
- **`cap_look2.png`** (wrist camera about 20 cm away, cap fully in view, with its joint ticks and aligned depth): found at (189.0, −1.5) mm from colour and geometry alone and at (189.0, −2.0) mm with depth (fill 0.96 / 0.93, spill 0.07): the two independent cues agree within 0.5 mm. Searched from four start guesses 20–40 mm apart, the same answer whenever the cap is within the 30 mm search range, and not found otherwise.
- **`cap_look.png`** (the camera turned away, no cap in view): not found.
- **The real run `data/real/1797761114`** (belief (245, −44) mm, the cap 30–40 mm away, only a corner of it in the look photo): the normal search (30 mm) finds nothing (best fill 0.00); the wide search on the same photo puts it at (208.5, −11.5) mm with 12 % of the silhouette in view, enough to move the camera there. In the earlier wide photo `find1.jpg` (ticks 2045,1622,2191,3127,2017,1374) the cap is cut by the top edge: from the same belief the normal search stops on its range edge (fill 0.59 at (221.5, −21.5) mm, 32 mm out); the wide search finds it at (220.5, −11.5) mm with fill 0.96 and 47 % in view, and the normal search from a belief within 30 mm finds the same place. The fill threshold was not the problem, the range was.
- The wide search on the shadow photos `grasp_0`–`grasp_2` still finds nothing (fill 0.06, 0.04, 0.27).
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
target/release/pam-arm live --arm 127.0.0.1:17755
```

Give `calib --live` an `--out` when it reads the twin, so the real arm's `arm/calib/so101.json` stays as it is. Stop the twin with Ctrl-C.

- **Motion and state (17757, 17755).** `arm/src/motion.rs`, the code `pam-arm servo` runs; only the servo bus differs. The twin's bus is the physics world (`phys::PhysScene` on the scene), stepped every 2 ms on its own thread in step with the wall clock through the same servo model as the rest of the sim (`dynamics::ServoSim` with `arm/calib/so101_dyn.json`: gains, friction, latency, deadband, load friction, [docs/sysid.md](sysid.md)). Goals arrive as whole ticks; the servo torque stays within its torque limit (100 %, the gripper's 70 % while holding, 0 with torque off: only the actuator's velocity feedback is left). A read returns the joint angles as whole ticks and the load as the actuator force over its force limit × 1000.
- **Load.** The load the twin reads back is the real STS3215 load register (the firmware's output duty, 0–1000): |a·e − b·v| with e = last goal − read position (ticks) and v = read velocity (ticks/s, over reads at least 15 ms apart), 0 with torque off, per joint (a, b) = pan (9.31, 0.421), lift (8.51, 0.379), elbow (8.43, 0.313), wrist flex (8.81, 0.328), wrist roll and gripper (8.91, 0.443) (`twin::LOAD_LAW`), fitted to two real sweep traces (8,100 reads, residual 8–13). The same 31-key lab sweep on the real arm and the twin, max load per joint (pan, lift, elbow, wrist flex, wrist roll): real 148 / 324 / 268 / 172 / 172, twin 165 / 345 / 294 / 162 / 161 (before, as actuator force ÷ torque limit: 216 / 703 / 567 / 351 / 403, which tripped the 600 collision stop on motions the real arm finishes). `pam-arm sweep-keys` runs end to end on the twin: 4,925 reads, max load 340, max error 46 ticks, back at rest.
- **Camera (17756).** `rscam::Frames`, the code `pam-arm camera` runs. 15 times a second the twin takes the arm and object poses from the physics at that instant, renders colour and true depth (`sim::Renderer`, 640 × 480, the calibrated wrist camera), turns the depth into D435 depth (`depth::d435_sim`) and hands the frame over 0.13 s later (`rscam::CAM_LAG_S`, the real camera's measured delay) with that instant as its capture time, so `pos_at_frame` comes from the twin's 17755 exactly as on the real arm.
- **Ticks.** The joint zero offsets come from the same calibration file the clients read (`--calib`, default `arm/calib/so101.json`): ticks = physics angle − offset (`kin::ticks_from_model`).
- **Start.** The arm is at the real rest pose (`real::REST` ticks) with torque off, as `pam-arm servo` starts.
- **Scene.** `desk_color` and `arm_color` (docs/sim.md) make the photos look like the real wrist photos: `real_cap.txt` has the measured white desk and grey arm parts.
- **Log.** Besides the servo events of `pam-arm servo`, every 30 s: physics steps, the longest lag behind the wall clock and the mean and longest step time; camera frames handed over and the longest capture-to-hand-over time.

## Twin runs (2026-12-20)

`pick-real 169 5 --shape cup --d 34 --h 13 --name cap --go --arm <twin>` against `twin arm/scenes/real_cap.txt` (cap at (169, 5) mm), from the rest pose: the look and the pre-close photos both put the cap at (169.0, 5.0) mm (0.0 mm shift, no replan); closed on the cap at 1603 ticks, held after lifting (1599 ticks), put it back, opened, and the reversed streams brought the arm back to the start with torque off (`back_to_start: true`, no collision stop). The same with the belief 15 mm off, `pick-real 180 -5 …`: the look photo saw the cap at (169.0, 5.0) mm (14.9 mm shift), the arm backed up the descent, replanned there and went down to a new look (0.0 mm), the pre-close check agreed (0.0 mm), held at 1603 ticks and returned to the start.

Beliefs 0, 20, 30 and 40 mm off in four directions (13 runs, a fresh twin with the cap at (169, 5) mm for each): the look photos put the cap at (171.5–172, 3–5.5) mm. 6 runs closed on it, all with vertical grasps, and all 6 held it (1602 ticks closed, 1597–1598 lifted); the gate passed no tilted grasp. 6 runs stopped because no plan passed in physics at the measured spot (174 mm for the 189 mm belief) or at the belief, and the 40 mm belief (169, −35) found nothing within 70 mm. 12 of the 13 runs ended with a load stop on the elbow (load 644–648 over the 600 limit, 43 ticks short) near the end of the stream back to the rest pose, so the arm stayed just above rest.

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
