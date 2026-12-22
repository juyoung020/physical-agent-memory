# Simulation

Desk scene for testing the memory without the real arm. `pam-arm --sim` renders the wrist camera along a sweep and sends the same scene stream (MMF1) as the real arm, so `ondevice` (object memory and viewer) runs unchanged. Each frame header carries the frame's joint angles (calibrated zero offsets added), and the viewer draws the arm at them.

## Scene

`arm/scenes/desk.txt`:

```text
assets <dir>                   folder with the object folders (relative to the scene file)
q <6 joints, rad>              start pose (sweep seed; default = the rest pose 0 -1.72 1.60 1.20 0 -0.164, within the joint limits with the pads 14 mm above the desk)
mesh <folder> x y yaw [scale] [z]
                               object: bottom on the desk (or z m above it: stacked, inside a cup), centred at x y (m), turned about z (rad)
box x y yaw lx ly lz r g b [z] [name]   a one-colour box (phone, paper, pen), size in m, colour 0–255, name `box` unless given
cyl x y yaw len w h r g b [z] [name]    a one-colour lying elliptic cylinder (axis along yaw, cross-section w × h), name `cylinder` unless given
cup x y d h wall r g b [z] [name]       a one-colour upright hollow cylinder open at the top (outer diameter d, wall and bottom `wall` thick): an upturned bottle cap, a cup; name `cup` unless given. Its physics shape is 24 wall pieces and a bottom disc given directly (the 2 mm decomposition grid would fill a thin wall)
desk x0 x1 y0 y1               desk rectangle (m, default -0.6 1.1 -1.0 1.0)
desk_color r g b               a plain desk of that colour (0–255) instead of the wood grain (the real white desk: 170 173 172)
arm_color r g b                the printed arm parts in that colour (0–255) instead of yellow; the servos stay black
path grid | ring | around      sweep (default grid)
path still x y                 the arm moves from the start pose (one frame per path step) to one pose looking down at the
                               desk point x y from about 0.5 m and stays there `hold` frames (a still camera)
hold <n>                       stay n frames at every pose of the path (`still`: at its last pose)
arm_error <6 deg values + 1>   the drawn arm differs from the MJCF: joint zeros lift elbow wrist-flex wrist-roll and camera
                               mount rx ry rz (degrees); `scan` solves the calibration from the sweep first (docs/calibration.md)
move <frame> <folder> x y yaw  from that frame on, the object stands at x y yaw (no hand)
hand <frame> x y z             a waypoint of a person's hand (forearm and palm built in code, `sim::hand_mesh`): the palm tip
                               moves straight between waypoints and is off screen before the first and after the last
carry <folder> <pick> <place> x y yaw
                               the hand holds the object under the palm from frame <pick> and sets it down at x y yaw at <place>;
                               several carry lines run in order (swapping two objects, bringing an object in from off screen)
person x y                     where the person stands (the forearm points there, default 0.9 0)
remove <frame> <folder>        from that frame on, the object is gone (no hand)
shift <frame> dx dy            from that frame on, every object is pushed by dx dy (m): the desk was bumped
light <frame> <gain>           from that frame on, the photo brightness is multiplied by gain (model depth sees the changed photo)
```

Frames count from 0 in the first sweep; the stream time of frame k is k × 0.1 s.

| Scene | Objects | Sweep |
|---|---|---|
| `arm/scenes/desk.txt` | 10 small objects (mugs, bowl, cereal box, toys, mouse, tape, pencil case, crayons) in front of the arm | `grid` |
| `arm/scenes/ring.txt` | 10 objects around the arm, including large ones: a 4-slice toaster (29 × 32 × 19 cm), a 32 cm cast-iron pan, a 25 cm flower pot, a teapot, a shoe and a backpack | `ring` |
| `arm/scenes/pick.txt` | 5 objects placed for picking (crayon box, cereal box, triceratops, blue mug, tape) | `grid` |
| `arm/scenes/center.txt` | The arm in the middle of a 2.2 × 2.0 m desk, 12 objects all around it, 30° apart, 0.22–0.31 m from the base | `around` |
| `arm/scenes/still.txt` | 4 objects (two mugs, triceratops, tape), the `moved_*` layout without a hand | `still`: the arm comes from the rest pose and looks at the desk from about 0.5 m for 60 frames |
| `arm/scenes/desk_calib.txt` | `desk.txt` | `grid`, with `arm_error` (joint zeros −2.1 / −0.3 / −4.8 / +7.5°, camera mount 1 / −1 / 0.5°) |
| `arm/scenes/clutter.txt` | 18 objects: three identical blue mugs (two touching), a crayon box standing in a mug, a small dinosaur in the bowl, two touching mice, a coin-sized tape, a small mouse and a small dinosaur (about 3 cm), a tall crayon box | `grid` |
| `arm/scenes/gaps.txt` | identical pairs at known gaps (crayon boxes 0.5 / 2 / 4 cm, white mugs 2 cm and 25 cm, tapes 1 cm) and three small objects alone | `grid` |
| `arm/scenes/flat.txt` | a phone (8 mm), a sheet of paper (1 mm), a pen, a coin-sized tape, a mug, a cereal box and a crayon box; the phone disappears at frame 200, frames 120–240 are dark | `grid` |

The objects are Google Scanned Objects (CC BY 4.0) in `data/sim/gso/<name>/` (`meshes/model.obj` and `materials/textures/texture.png`).
`pam-arm models fetch` downloads every object the scenes in `arm/scenes/` name, from `https://fuel.gazebosim.org/1.0/GoogleResearch/models/<name>.zip` ([setup.md](setup.md)).

The arm meshes and the wrist camera come from `kin/so101/so101_task_robot.xml` and its `assets/` STL files (the SO-ARM100 meshes, also fetched by `pam-arm models fetch`).

## Rendering

- GPU rasteriser with perspective-correct textures, 640 × 480, about 5 ms per frame ([gpu.md](gpu.md#sim-renderer-gpucudarastercu)).
- Camera pose and intrinsics come from `kin`: FK of the joint values and the MJCF wrist camera (fovy 39.7°).
- The desk is a plane at z = −0.015 m, wood grain or the `desk_color`.
- The gripper jaws are drawn from the arm meshes, so they show in the lower part of each photo.
- Every sweep keeps the whole arm clear of the objects, so the real arm could take the same path and nothing is pushed (`arm/src/around.rs`):
  - Each view pose has the camera looking down at the desk (optical axis at least 17° below horizontal), outside every object's box and more than 6 cm from every object's surface.
  - The arm's skeleton (upper arm → lower arm → wrist → gripper → jaw tip, the moving jaw and the camera, 7 points per segment) stays 4.5 cm from every object box at a view pose and 3.5 cm on the way between views, and 3 cm above the desk. Every arm point stays outside the base cylinder (radius 9 cm, 10 cm high).
  - For each desk point `view_ik_at` tries a list of (height, step back) camera placements in order, the low ones first, then higher and further back ones, and takes the first clear one.
  - Two views are joined in a straight joint-space line when it stays clear (checked every 0.02 rad). Otherwise the arm rises to a high pose above the current pan, turns, and comes down. A desk point with no clear view or no clear path is skipped. The start pose rests near the desk, so the first move only has to keep from getting closer to anything.
  - Each segment is at least 6 frames (8 for `grid`), and no joint moves more than 0.08 rad between frames.
  - The physics sweep moves 0 objects on `desk`, `ring`, `mix1`, `mix2` and `center`.
- `grid` sweep: the camera looks at a 4 × 8 grid of desk points (x 0.22–0.52 m, y −0.35–0.35 m) in a zigzag, mostly 0.16–0.24 m above the desk. 361 frames on `desk.txt` (30 of 32 points).
- `ring` sweep: the shoulder pan turns from −105° to +105° (15° apart) on three circles around the base (radius 0.18, 0.28 and 0.38 m), circle by circle in a zigzag. The camera stands 0.26–0.46 m above the desk point and up to 0.24 m back towards the base. 322 frames on `ring.txt` (32 of 45 points).
- `around` sweep: the `ring` circles in front (−105° to +105°), then the back (75° to 285°) with the arm folded back over the base (the `over` configuration of [`plan pick`](agent-cli.md)), outer circle first. 507 frames on `center.txt`: 34 front views and 24 back views of 90 points; the 0.18 m circle and the far sides of the 0.38 m circle are out of reach.
- Ground-truth depth is the optical-axis distance in mm.

## Physics

`arm/src/phys.rs` runs the scene in pam-physics (the CPU world C ABI, FP64, bit-identical to MuJoCo 4.0.1 `mj_step`; [physics/README.md](../physics/README.md#world-simulation-c-abi)).

- **Scene.** `so101_task_robot.xml` (position actuators) is included with a desk plane at z = −0.015 m. Each object is a free body made of convex pieces, one `mesh` geom each (MuJoCo takes its hull), as MuJoCo models concave objects: the mesh is split by the decomposition in `physics/src/decomp.cpp` (concavity allowed 4 mm, at most 64 pieces; [physics/README.md](../physics/README.md#convex-decomposition)), so cup and bowl insides and handle holes stay open. The pieces are computed once per mesh and placement-independent, and kept in `data/hull/<hash>.bin`. Objects with `foam` or `sponge` in the name have soft contacts (`phys::SOFT`: solref 0.01, solimp 0.6 0.95 0.005), so a jaw presses into them instead of knocking them away at once. The mass comes from a density per box volume picked by a word in the object's name (`phys::DENSITY`: foam or sponge 150 kg/m³, mug or cup 200 kg/m³, bowl 170, cereal 90, crayon 600, tape 300, pencil case 60, shoe 100, bag 50, teapot 200, pan 290, toaster 110; anything else 150), clamped to 0.004–3 kg, and is spread over the pieces by box volume. A memory object gets its mass from the same rule with its memory name and box. Contacts use `condim 6`, `solref 0.005` and `solimp 0.97 0.995 0.001` (`phys::HARD`: with the MuJoCo default impedance a 3 g bottle cap let the pads sink 10 mm under the 24 N grip). The friction cone is elliptic with `impratio` 15: at 10 the light thin-walled cap crept out of the jaws while held and shaken (gate worlds with the cap at ×0.55 mass: 16 of 32 held, ×2: 32 of 32), at 15 it holds in 31 of 32 at ×0.55. The physics runs in `plan pick` and its gate, `pick-check`, `drive`, `pam-arm twin` and `--sim --pick`; `pam-arm scan` and the map gate (`arm/gate.sh`) render their sweeps from the arm's path with the objects where the scene puts them, so the map rows are the same at either value. Sliding friction is 0.35 for the desk and rigid objects (plastic on a white desk), 0.7 for foam and sponge, 0.6 for the taped jaw pads in the arm MJCF; MuJoCo takes the larger of the two geoms'. Pairs of objects that start more than 1 mm inside each other are set not to collide with each other.
- **Settling.** The arm is put at the start pose and held there by its actuators, and the objects settle for 1 s. The settled state is stored; every run starts from it (reset + set state), so runs are deterministic.
- **Commands.** `phys::stream` turns the waypoints into one position command per 20 ms (50 Hz), the stream `physics.trajectory` exports and `pam-arm pick-real` plays on the real arm. One motion runs from a stop to the next stop through the in-between waypoints of a line (`rise`, `descend`, `raise`): the joint targets follow the joint-space polyline, its length (the largest joint change per segment, summed) timed with a minimum-jerk profile, so every motion starts and ends at rest. Its duration is the sum over its segments of the largest joint change at 1 rad/s (0.5 rad/s for `close`, as the real pick that held closed over 3 s), at least 0.2 s per segment, longer if the profile's peak would pass 1 rad/s (the twin arm's servos, started at 2 rad/s from rest, lag past the 80-tick collision stop). `plan pick` sends each waypoint with sag compensation (`phys::sag_comp`): a position servo stops (gravity torque − s × static friction) ÷ kp away from its command, s the sign of the joint's motion into the waypoint, so the arm joints are commanded that much the other way; the exported `program` carries these commands and the `waypoints` the poses they reach. The arm holds 0.2 s after `close`, 0.5 s after `open`, `look` and `grasp` (where `pick-real` photographs) and 0.3 s at the end.
- **Judging a pick.** Held = both jaw pads touch the target, it does not touch the desk, and the gripper stopped more than 15 ticks past the real gripper's empty stop (1354 ticks, `kin::grip_holds`), the test `pick-real` applies to the real gripper ticks after closing and after lifting. When the jaws close to the empty stop the run ends there as `closed_empty` (`pick-real` would reopen), even if the physics pinched something: a cap's 1.5 mm wall caught between nearly closed jaws lifts in the physics but reads as an empty close on the arm. `closed_grip_tick` gives the gripper ticks at the moment of holding. Lifted = it rose at least 40 mm (the soft servos sag, so the object rises less than the commanded lift). Sag is not judged on soft objects (the real foam is squeezed over a wide patch and does not turn; the point contacts in physics let it turn). Disturbed = another object moved more than 5 mm. From 0.2 s after the jaws close, the target's pose is tracked in the gripper frame: slip = how far the object point that sat between the pads moves away from that spot, sag = how far the object turns in the jaws, tilt = how far its up axis leans from where it stood (reported only). A held and lifted run then goes through a shake check that is not part of the command trajectory: twice down 40 % of the way back along the lift path and up again, 0.16 s each way, then 0.6 s still; at the end the target must still be held and lifted. Failures, in order: `unstable`, `knocked` (the target was pushed more than 15 mm before the grasp; the run stops there), `closed_empty`, `not_held`, `not_lifted`, `dropped` (no longer held and lifted after the shake check), `slipped` (slip over 10 mm), `sagged` (sag over 15°), `disturbed`, `arm_contact` (an arm part touched another object), `desk_contact` (an arm part other than the jaw pads touched the desk). `disturbed`, `arm_contact` and `desk_contact` cannot be undone: in candidate runs (no frames recorded) the run stops at the end of the segment where the first of them happens, `fail` is that one and `stopped_after` names the segment.
- **Robot model.** `kin/so101/so101_task_robot.xml` matches the real arm: the wrist camera is the D435 colour lens on the printed mount (upright, 36° down, lens at (12.2, 40.9, −33.9) mm in the gripper frame, so the grasp point of a 40 mm wide object is at the image centre, fovy 42.65° from the factory fy 614.7 px), a `d435` body adds the camera, mount and cable (92 g) with a 90 × 25 × 25 mm collision box, and the servos have the gain and static friction measured on the real arm (shoulder lift kp 36.7 N·m/rad and frictionloss 0.367 N·m, elbow 30.1 and 0.523, wrist flex 31.4 and 0.198; pan, wrist roll and gripper keep the class values 25 and 0.2; kv keeps the original 0.068 : 25 ratio), so the arm stops as far from its command as the real one does when it rises and when it lowers (elbow 1.93° measured, 1.92° predicted on the way up; 0.14° on the way down). The gripper joint is −10.94° to 115° (its servo turns 1:1, 4096 ticks a turn), and the wrist camera pose is the one fitted to the jaw outlines in the real wrist photos.
- **Servos.** Every joint's torque limit is the STS3215 class value in the arm MJCF (2.94 N·m); the per-actuator overrides in the file are dropped when the scene is built (`phys::robot_text`). Each joint's servo gain, velocity gain, static friction, rotor inertia, command latency and firmware deadband come from `arm/calib/so101_dyn.json` (fitted to real arm recordings with `pam-arm sysid`, [docs/sysid.md](sysid.md)); every physics step (2 ms) a servo law turns the 50 Hz joint command into the position actuator's control (`dynamics::ServoSim`), in `plan pick`, `drive` and the scan sweeps alike. The servo overload protection is modelled from the STS3215 defaults: a joint that needs 80 % or more of its limit for over 2 s fails the run (the real servo then cuts its output to 20 %); for the arm joints that is the static load of the pose with the held object and its water (`kin::Robot::gravity_torque`), for the gripper the actuator force. The wrist_flex range in the sim is the MJCF range (±95°); the real arm's range with the wrist camera mount is still to be measured.
- **Candidates.** `plan pick` runs the collision-checked plan first, then every variant that the IK solves within the joint ranges: tilt 0–60° × azimuth 0, ±30° (tilted only) × grasp depth 25 or 12 mm below the top × approach distance 10, 7, 5 cm, the fixed jaw pad 5 mm outside the object's edge (`act::FIX_GAP`) and the moving jaw opened past the other edge by the jaw margin (`GRIP_MARGIN`, 15 mm, or what the opening leaves when less), so closing pushes a light object at most 5 mm before it is held (the real 3 g bottle cap set in the middle of the opening was pushed 16 mm and slipped away; 5 mm off the fixed jaw it was held), and closing fully: the jaws stop at the object and, 0.2 s after `close`, the gripper holds with 70 % of its torque limit (each command the current angle minus that torque's angle step, as in `drive`). The candidates are spread over the rayon threads by work stealing, with one world copy per work batch. Identical paths run once (on a low object the two grasp depths clip to the same height). Over the 87 plans of the memories in `data/memory` that reach physics, a plan runs 9 distinct candidates on average and takes 2.3 s (median 0.9 s, 90 % under 3.9 s, open loop) on 32 threads, the perturbation gate included.
- **Choice.** Candidates that pass in the nominal world go through the [perturbation gate](#perturbation-gate). The winner passes in at least 90 % of the perturbed worlds; among those, the highest pass rate wins, then the smallest median slip over its passing worlds, then the least disturbance of other objects, then the earliest. With none above 90 %, the plan is `not_robust` and no trajectory is given.
- **`--sim` sweep.** The arm targets follow the sweep, 0.1 s per frame. Objects the arm pushes are drawn at their new pose; when nothing moves more than 1 mm or 1°, frames are drawn from the scene as before.
- **`--sim <scene> --pick <id>`.** Plans the pick (JSON on stderr), replays the chosen candidate in physics and streams one frame every 0.1 s with the arm at its simulated joint values. `--pick-at <mm>` (and `plan pick … --at <mm>`) moves the grasp point that far from the object centre along its long axis, to grab a long object near one end (`arm/scenes/pick_end.txt`: `--pick 0 --pick-at 35`).

### Perturbation gate

A grasp goes to the real arm only when it also holds in worlds that differ from the nominal model the way the real arm and the real object can. Candidates that pass in the nominal world run again, with the same commands, in 32 perturbed worlds (`phys::perturbations`: a Latin hypercube over the ranges below with a fixed seed, so the same plan gets the same worlds). This is dynamics randomisation (Peng et al. 2018) used as a gate on one plan instead of as a training distribution, close to Digital Cousins (Dai et al. 2024), which checks behaviour on many near copies of one scene; as in SimOpt (Chebotar et al. 2019), the ranges are set from real runs, here the real measurements:

| Perturbation | Range | Measured on the real arm |
|---|---|---|
| target position at closing | open loop ±5 mm in x and y plus a camera bias of ±3 mm along the direction from the base to the object; relook ±2.5 mm | open loop: wrist camera to jaw residual 1–3.4 mm after the mount fit, the push of closing, and the projected mask 2.4 mm off at a fixed one-third height; relook: the wrist-photo object finder is within 2.5 mm in 95 % of `pam-arm pick-check` trials, and the two hand-guided real cap picks closed with the fixed jaw 3–5 mm from the rim when 5 mm was aimed |
| target yaw | ±5° | principal axis of the object points |
| target mass | 0.5–2×, log-uniform | mass is a density per name word times the box volume |
| friction | 0.6–1.2× on every geom (so on every contact) | taped pads 0.6, desk and plastic 0.35 are estimates |
| grip force limit | 0.7–1.0× | the gripper servo is held at 70 % of its limit and the limit is the class value |
| servo kp and frictionloss | ±20 % per joint | per-joint fits from the real motion log; published SO-101 fits spread as widely |
| joint zero offset | ±0.5° per arm joint (the arm sits at command + offset) | after calibration the desk plane seen through the arm and wrist camera sits within 1 mm (MAE 0.99 mm) and the jaw–camera residual is 1–3.4 mm; ±0.5° per joint moves the jaws up to about 3 mm at 20 cm reach, ±1° would move them up to about 8 mm, more than any measured residual |

The position error that is left when the jaws close depends on how the plan is carried out (`phys::Exec`, `--exec`):

- **`open-loop`** (default of `plan pick` and `plan score`): the commands go to the arm as they are (`drive`'s `run`). The memory or camera position error and the jaw displacement from the joint offsets both reach the grasp.
- **`relook`** (`pick-real`): the object is measured again in the wrist photo at the `look` waypoint of the descent and at grasp height, and the arm corrects before closing. The correction is relative to the jaws, so it also cancels where the joint offsets moved the jaws sideways: in each world the target is placed where the jaw point lands with that world's offsets at the `close` command (forward kinematics with and without the offsets), plus the ±2.5 mm residual. The offsets' other effects stay: the jaws sit higher or lower and the path to the grasp bends.

Each world is opened per run from the nominal model and settled once per world. The target's mass, every geom's friction and the gripper's force range are multiplied into the copy (`pp_world_copy_scaled`, no XML parse; mass-dependent constants recomputed). The servo values go through the same servo law as every other run (`dynamics::ServoSim`, parameters from `arm/calib/so101_dyn.json`): the world's `Dyn` has its gain, static friction and gripper force limit multiplied, and the servo law puts the gain into the position actuator's error, the static friction into the joint each step, and the joint offset into the goal it steers to; latency, deadband and backlash stay as fitted. After the settle the target is slid and turned on the desk to its place in that world. The gripper's hold command stays the one the real executor sends, so the hold force follows that world's servo gain and force limit. Every world is driven by the candidate's 50 Hz command stream (`phys::stream`: straight descent, `look` and `grasp` holds, close, straight lift), the same stream `physics.trajectory` exports and `pick-real` sends. A perturbed world starts just before the descent: the arm is put 0.05 rad per joint back from the `open` command, against the direction it moved into `pre`, settles 1 s under that world's servo (static friction holds a joint where it stops depending on the direction it came from, so arriving from that side gives the state the full path would leave), then moves into `open` and follows the rest of the stream. The start, rise and transfer to `pre` are judged in the nominal world only; the perturbations act on the descent, closing, lifting and shake. Against running every world from the start pose, the pass rates stay within two worlds (`real_cap.txt` relook: the tilted candidates 0.844/0.875 → 0.938, the vertical ones 0.969 unchanged) and every verdict below is the same. Candidates go through the gate one at a time in candidate order, each in all 32 worlds at once (one world per thread); the gate stops at the first candidate that passes every world, as no later one can have a higher pass rate. The gate runs on CPU threads: the GPU batch engine shares one model across its worlds and judges nothing between steps, while each perturbed world has its own model values and the executor checks contacts every 20 ms.

Against the real attempts of 2026-12-19/20, each judged in the way it was carried out (pass rate of 32 worlds, servo model from `arm/calib/so101_dyn.json` at this commit):

| Real attempt | Real outcome | Judged as | Pass rate | Status |
|---|---|---|---|---|
| cap at (185.5, 10.7), vertical grasp, wrist roll 0, TCP (163, 10) (relook g1–g5: TCP (164.5, 10.7)) | held, lifted 4 cm | relook | 0.938 | `ok` |
| cap at (170, 6), grasp across y, fixed jaw on the +y side, TCP (169.6, 28.5), tilted 15° (relook h1–h7: TCP (170, 27), roll −90°, vertical) | held, lifted 4 cm | relook | 0.969 | `ok` |
| foam cylinder, `real_foam.txt` (pick 7) | held | open loop / relook | 1.0 / 1.0 | `ok` |
| `cap_plan.json`, cap centred in the opening, cap really at (178, 5) | lost | open loop | 0.031 (fails in the nominal world too) | `physics_fail` |
| `cap_plan.json` on the replay scene `gate_cap1.txt` (184, 0) | lost | open loop | 0.188 (fails in the nominal world too) | `physics_fail` |

`plan pick arm/scenes/real_cap.txt 0` gives the wrist-roll-0 vertical grasp at TCP (147.6, 5.1), 0.969 open loop and relook. The h and g grasps were made with `plan pick` from a source box elongated across the wanted closing axis and `--scene` of a cup at the real position. The knocked-away descent of `cap_real_plan.json` came from its joint-interpolated path from `pre` to `grasp` (0.594 relook, replayed as saved) and is not used to set the gate. With ±1° joint offsets the h grasp drops to 0.781 (`not_robust`, 4 worlds `knocked`): with the shoulder lift, elbow and wrist flex offsets together near +1° the jaws sit about 5 mm lower while the plan keeps the jaw tips 3 mm above the desk (`act::JAW_FLOOR`); the real arm picked it.

**The centred cap.** With the cap centred in the opening (16 mm from each pad; `act::FIX_GAP` 16 mm instead of 5 mm on `real_cap.txt`), the sim holds it in the nominal world and in 0.969 of the open-loop worlds, while the real cap set in the middle was pushed and lost. Varying one physical quantity at a time on that plan and on the 5 mm plan (open loop, nominal world and pass rate):

| Change | Centred | 5 mm gap |
|---|---|---|
| none | held, 0.969 | held, 0.969 |
| pad friction 0.3 (contact stays 0.35, the cap's) | held, 0.844 | held, 0.844 |
| desk friction 0.15 / 0.7 | held, 0.969 / 0.969 | held, 0.969 / 0.969 |
| desk and cap friction 0.15 | held, 0.844 | held, 0.875 |
| pads 0.2 and cap 0.2 | held, 0.531 | held, 0.531 |
| pads 0.15, cap 0.15, desk 0.2 | lost, 0.0 | lost, 0.094 |
| closing at 1 or 2 rad/s instead of 0.5 | held, 0.969 / 0.969 | held, 0.969 / 0.969 |

Lower friction or faster closing hurts both grasps alike; none of them loses the centred cap while keeping the 5 mm one. The real loss is reproduced by where the cap really was: `cap_plan.json` fails already in the nominal world both at its measured (178, 5) and on the replay scene (184, 0), where `drive --run` of the same real program drops it too. The fixed-jaw gap stays at the measured 5 mm instead of being chosen by the gate.

`pam-arm plan score <scene> <plan.json> [--exec relook]` reruns a saved plan's `physics.program` this way and lists every world with its values. The saved program is rounded to 0.01°, which can turn a world at the edge.

Cost: memory stays that of 32 parallel worlds (peak 2.2–2.6 GB) and no GPU memory is used. Almost all time is the physics solver (the cap's 64 convex pieces in contact), most of it in the descent, closing and shake. Time per plan (median of three runs on a shared machine): `real_foam.txt` 1.0 s (gate 0.5 s), `real_cap.txt` with `relook` 7.6 s (gate 6.3 s: four candidates, none passes every world), a clutter memory object 7.3 s (gate 4.0 s).

### Robustness

A program planned from the memory meets an object 1–2 cm from where the memory put it (model-depth scans: centre error 1–34 mm, median about 12 mm on `desk`). `drive`'s `robust` (and every `OK` `draft`) runs the program again with the target moved ±10 mm in x and y and turned ±10°; `arm/robust.sh` does that for a fixed task set (`pick` crayon box and blue mug, `pick_cup` mug, `center` triceratops behind the base, `pour`, and with `MEM` a memory object).

A wider sweep of seven `draft` programs (`pick.txt` crayon box, triceratops and blue mug to `[330, 130]`; `desk.txt` blue mug and its model-depth memory object to `[180, -130]`, triceratops to `[330, 110]`; `pour_water.json`), each run unchanged on scenes with the target moved, turned or scaled and with weaker arm models (pad friction with `priority` so it alone sets the contact friction, every servo's torque limit, the servo gain):

| Copies | Passing |
|---|---|
| as planned | 7 / 7 |
| target ±10 mm | 15 / 28 |
| target ±20 mm | 9 / 28 |
| target ±10° | 7 / 14 |
| target size ±10 % | 4 / 14 |
| pad friction 0.75 | 5 / 7 |
| pad friction 0.4 (printed PLA jaws) | 2 / 7 |
| torque limit 60 % | 2 / 7 |
| servo gain 300 | 6 / 7 |
| gain 400, pad friction 0.5 | 4 / 7 |

The table was made with rubber-pad friction 1.5; the arm model now has 0.6, the taped jaws of the real arm.

## Held object

While the gripper holds an object, the memory carries it with the gripper as one rigid body.

- **Stream.** Each frame header can end with a grasp block after the joints: `u32` object id + 12 `f32`, the object frame in the OpenCV camera frame (3×4 row-major, m). The object frame is the object's resting centre with the world axes at rest. Frames without a grasp have no block, so older readers and recordings are unchanged. The held object's pixels (its box + 1 cm in the object frame) are set to 0 in the streamed depth, like the gripper.
- **Self mask.** A frame whose header flags have `SELF_MASK` (256, `slam::stream`) carries the robot's own pixels after the depth: ⌈w·h / 8⌉ bytes, pixel i is bit i % 8 of byte i / 8 (1 = the gripper is seen there). `pam-arm` sets it on every arm stream (`--live`, `--replay`, `--sim`, `scan`, `drive`); streams without it are read as before.
- **Model depth.** A frame whose header flags have `MODEL_DEPTH` (512, `slam::stream`) carries depth estimated by a model, not measured. `pam-arm` sets it when `--depth` names a model or a file of model depths; the depth camera and the simulator's true depth leave it off. The map turns off the rules that need sensor depth (objects under 1 cm, the narrow carving band).
- **Held object id.** A frame whose header flags have `GRASP_MEM_ID` (1024, `slam::stream`) carries in its grasp block the memory id of the object the arm was told to move (`pam-arm move`); the map holds that object when it lies within 10 cm of the gripper tip, else, with a log line, the object nearest the tip. Without the flag the grasp block's number is not a memory id (sim: the scene object's index) and the map takes the object nearest the tip.
- **One body, one pose.** An object owns its cells, view counts, completed shape and mesh in its own frame (`Body` in `pipeline/src/maps.rs`); the frame is the world frame of the moment before its first move. Carrying it, setting it down and the set-down fit change only its pose, however often it is moved. Its place, size, world cells and written files come from body × pose, so place and mesh cannot drift apart. Later observations and merged pieces are brought into the body's frame; while a set-down object waits for its fit they stay out of the body. An object that never moved has no separate body: its world cells are the body.
- **Held object pose.** Every received frame, also one the map skips, records the held object's pose (`HOLD_SEEN`): the hold takes the object at the first pose of that grasp and sets it down at the last pose before the jaws opened. The map processes about one frame in 2 s on the real arm, and a quick carry (2 s) fell between two processed frames, so the object stayed at its old place.
- **Held object points.** While an object is held, the point map lifts that object's points (inside its box, and within two 6 mm cells of its memory cells) and puts them back where it is set down; other points in the box (a neighbour, the desk) stay, so a wrong hold does not leave a hole in the map.
- **Set-down object, fitted to the first good view.** An object can turn or slide in the jaws while they close, so the carried copy is off by more than the arm's error: on the real desk a tube gripped 30° off square lay 18° and 14 mm from its carried copy, and one gripped square lay at the carried angle but 13 mm to the side. For 60 s after the release every mask near the object is tried as a view of it (`pipeline/src/settle.rs`, `Memory::settle`), before its points are added. The fit is a turn about the vertical (±40°) plus a shift (±4 cm) that minimises the distance between the outlines seen from above, both ways, and a height correction. It moves the object's cells, completed shape, mesh and map points together, always starting from the copy taken at the grasp.
  - **Weights.** Each cell of the carried copy counts by the number of points it received before the grasp. The copy is built from many views that disagree by some millimetres, so it has a light fringe: on the real desk the tube's body is about 20 mm wide and its copy 45 mm, and a tape roll's copy holds a patch of desk seen through its hole. Counting all cells alike, a view of the whole tube covered 84 % of the copy; by weight it covers 91 %.
  - **Good view.** At most 15 % of the copy's weight may lie outside the photo or within 8 pixels of gripper and hand pixels, and at least half of it must be comparable. Places without depth or behind something else (the hole of a roll, an object's own far side) are left out of the comparison and do not count against the view. After the fit 85 % of the compared weight and 75 % of the seen points must lie within 7 mm of each other. The seen side is looser because an object is often only partly mapped before the grasp. Any other view leaves the carried copy as it is and the next one is tried; the fit ends when a good view agrees with the copy, or when the object is grasped again or merges with another that has more than a quarter of its points (small pieces of it may join meanwhile).
  - **Angle.** Only objects at least 1.8 times as long as wide (spread of the points seen from above) are turned, and only when the turn lowers the mean distance by 25 %. Round and square objects keep the carried angle and are only shifted: two rings with different shaded parts would otherwise turn until the gaps match.
  - **Measured on real views** (two lab recordings of 2026-12-22 replayed, 185 masks near six set-down objects): the five objects whose whole copy was held are fitted, each by the first views that show it whole, 48 masks in all. For the four tape set-downs the fits of one set-down agree within 6 mm and never turn; the tube's whole views agree on 15-16°. The 137 refused masks are parts of the object, other objects, views cut by the photo or the gripper, and a tape the tube had pushed 5 cm, beyond the search range. In the sixth set-down the replay held a 64-cell piece of the tube, and every view of the tube is refused because it is much larger. Six of these views are unit tests (`pipeline/testdata/settle/`).
  - **Measured on synthetic views** (1.5 mm noise, 60 seeds): a fully visible tube at 18° and 14 mm ends within 3° and 5.9 mm (median 1° and 2 mm). One fit takes 20-30 ms.
  - **Log.** Every try writes one line, `놓은 물체 O<id> 맞춤 시도(...)`: fitted (angle, shift, height), already right, or refused with the reason (too few points, too little of the copy visible, with the shares outside the photo, behind the gripper or hand, without depth and behind something else, the view does not cover the copy, the view is much larger, another object by appearance), and after `|` the measured values beside their limits. When 60 s pass without a good view, or the object leaves the desk, a line `맞춤 그만` says so.
  - Sim: held = both jaw pads touch the target; the pose is the physics pose of the object, tilt and swing included. The id is the scene index.
  - Real arm (`--live`, `--replay`): a grasp is the gripper closing and then stalling with the pads more than 3 mm apart while the arm joints stand still (within 0.02 rad over the 1.5 s closing window: closing the gripper to the rest tick on the way home is no grasp) (the gripper angle is turned into the pad gap with the table measured from the jaw meshes, so a mug rim of 8–10 mm counts). The object frame is fixed in the camera at that moment (object pose(t) = camera pose(t) × offset at closing; the frame origin is the TCP with the world axes). The pad gap closing 4 mm further means a drop, opening 8 mm means a release. The cleared box is 8 × 8 × 10 cm around the TCP. The id is `u32::MAX`.
- **Memory (`ondevice`).** At the first grasp frame the remembered objects within 5 cm of the grasped pose are the candidates. One thing can be remembered as several objects (a mug body and its handle side); every candidate whose box holds the grasp point (within 5 mm) is joined into the most-observed one, which takes the grasp, with the name the joined votes give; with none, the nearest takes it. A remaining candidate whose place is seen empty while the gripper holds (state `gone`) was lifted with it: it is joined into the held object in the grasp-time frame and its old points are cut. The held object's state becomes `held`, its points are cut from the point map (above desk + 4 mm), and every frame its cells and support move by the rigid change of the grasp pose. Its surface mesh is built from the grasp-time shape and points (standing on the desk) and moved by the same change. The cut covers the object box widened to its outermost cells (up to 3 cm) plus 1 cm. Pixels inside its box are not fused, it is not matched, merged, pruned or marked missing, and its old place is free. On release the state goes back to `seen` at the new pose. `view.json` gives a held object `"state": "held"` and `"carry": {"R", "p"}` (the pose its box and points file were written at); `pose.json` gives `"grasp": {"id", "R", "p"}` every frame. `pam-arm objects` and `plan pick` read the held object at its current pose (`z_range_mm` gives its bottom and top).
- **Viewer.** The held object's points (in true colour, also with object points off), box, class box and label are drawn moved by `grasp × carry⁻¹`, so they follow the jaws between view writes; the grasp pose glides between poses like the arm joints. On release the object stays at its last grasp pose until a view without `carry` places it.
- **`--sim-save`** writes `held.txt` per frame: frame index, held 0/1 and the physics pose of the pick target's object frame (3×4 row-major, arm base frame).

## Depth providers (`--depth`)

| Provider | Depth sent |
|---|---|
| `gt` | Ground-truth depth from the renderer. Simulation only. |
| `da3:<safetensors>[#fit][+mvf]` | Depth Anything 3 any-view ViT-L over the current wrist photo, up to 7 earlier ones and their FK camera poses, fitted to the desk plane, then cleaned ([below](#depth-anything-3-da3)). PAM's own CUDA kernels ([gpu.md](gpu.md)). |
| `<model>:<onnx>[#fit][+mvs]` | A monocular depth model, fitted to the desk plane, optionally corrected from earlier wrist photos. This is the path the real arm uses. MoGe-2 ViT-B runs on PAM's own CUDA kernels with the weights read from the ONNX file ([gpu.md](gpu.md)); the other models run through ONNX Runtime (DirectML). |
| `cam` | The depth camera's own depth (`--live` with a depth camera server, such as a D435 on the wrist): the camera server sends it aligned to the photo after the JPEG (`depth_bytes` in the frame header, u16 mm per photo pixel, 0 = unknown). No model and no desk fit; a pixel is dropped unless 4 of its 8 neighbours lie within 3 % of its depth (stereo mismatches, flying edge points), and a frame with less than 25 % valid pixels goes without depth (the camera is closer than its 15 cm minimum, as in the rest pose, and the few left are mismatches that land tens of centimetres under the desk). `--replay` of a depth camera recording (`d_<n>.u16` next to each `f_<n>.jpg`) sends that depth the same way. In the sim (`--sim`, `scan`) it is the true depth made to look like a D435's (`depth::d435_sim`): nothing farther than 3 m and, nearer than 170 mm, nothing but a few 8 × 8 patches (3 % of the patches, 40 % of their pixels) of false depth 170–570 mm, as the real D435 gives there (1.1 % of the pixels of a photo 7 cm above the desk; a bottle cap 10–14 cm away read 94 mm under the desk), 70 % of dark pixels (brightness under 40, as black foam) dropped, the band only the left infrared eye sees beside a nearer surface (50 mm baseline) dropped, and half of the edge pixels set between the near and far depth; a scan skips the frames that go without depth. |
| `none` | No depth. |

`--sim`, `pam-arm view`, `pam-arm scan` and the real arm default to `da3:models/depth/da3_large.safetensors#scale`; `--depth gt` sends the true depth. `--replay` and `--live` send no depth unless `--depth` is given.

Model files are looked up in `$ONDEVICE_MODELS`, the repository's `models/` (working folder, then the repository above the executable), then `C:/ondevice/models`, file by file: depth models can sit in the repository and the segmentation and image-embedding models in `C:/ondevice/models`.

| `<model>` | Network | Input |
|---|---|---|
| `da3` | Depth Anything 3 any-view ViT-L, `DA3-LARGE-1.1` (`models/depth/da3_large.safetensors`) | 504 × 378, up to 8 photos |
| `moge` | MoGe-2 ViT-B (`models/depth/moge2_b.onnx`) | full photo, 1800 tokens |
| `metric3d` | Metric3D v2 ViT-S (`models/metric3d/vit-small.onnx`) | 672 × 504 |
| `unidepth` | UniDepth v2 ViT-S (`models/depth/unidepth_s.onnx`) | 644 × 364 |
| `da3m` | Depth Anything 3 Metric | 504 × 504 |
| `dav2` | Depth Anything V2 Metric Hypersim ViT-S (`models/depth/dav2_hypersim_s.onnx`) | 518 × 518 |

MoGe depth is used at every pixel, including pixels its validity mask marks invalid (it marks plain desk surfaces invalid); the desk-plane fit and the multi-view correction take care of them.

### Desk-plane fit (`#fit`)

The desk plane z = −0.015 is known from FK, so each pixel's ray gives the distance to the plane.

- `#scale`: one factor per frame. The ratio plane / model is taken at every pixel. Nothing lies below the desk, so object pixels always have larger ratios than desk pixels: the factor is the lowest dense mode of the ratios (a ±3 % window holding at least 8 % of the pixels), refined twice with the median of the pixels within 5 %. This keeps the fit on the desk when a box top fills much of the view.
- `#affine` (default): starts from the factor, then fits depth = a · model + b on the pixels within 8, 4, 2 and 2 % of the plane. The desk pixels cover a narrow depth range, so the slope is a ridge fit pulled towards the factor (penalty 0.0025 · n · mean²), kept within 0.8–1.25 × the factor, and the shift follows from the means. When the plane pixels' depth spread (standard deviation / mean) is under 4.3 % (about 15 % from nearest to farthest), the fit stays at the factor alone.
- A frame with no dense ratio window (no desk in view) gets no depth: every pixel is 0. `depth-bench` counts these frames (`unaligned`).
- `#affine_inv`: the same fit in inverse depth. `#raw`: no fit.

### Depth Anything 3 (`da3`)

The arm's camera poses are exact (FK), and DA3 takes camera poses as input, so each depth uses several photos at once (`arm/src/da3.rs`):

1. Every wrist photo is recorded on the GPU (a ring of 48 photos), also frames that need no depth. A photo from the same pose as the last one (within 2 mm and 0.5°) replaces it, so a still camera keeps the views it came from (otherwise the ring fills with one view and DA3 sees a single photo).
2. For the current photo, earlier photos are picked going back in time, each at least 2 cm or 6° from the last one picked, up to 8 photos in all.
3. DA3 runs on these photos with their poses and returns the current photo's depth. Its scale is arbitrary; `#scale` fits it to the desk plane as above. When that fit finds no dense ratio window (little desk in view, far away, so DA3's ratios spread), a fallback fit takes the more confident half of the pixels (leaving out the void and sky), the lowest ratio window of ±6 % holding 8 % of them, and then a per-distance correction: in 6 bins of plane depth the lowest dense ratio, joined into a piecewise-linear factor between 1 and 1.15.
4. Clean-up after the fit:
   - Depth more than 1 % beyond the desk plane is clamped to it; depth within 2.5 % of the plane is set onto it.
   - Desk growing: DA3 puts the far desk a few per cent too close, so it floats 1–3 cm above the true desk. From the pixels set onto the plane, the desk grows into 4-neighbours whose depth / plane ratio differs by less than 0.3 % from the pixel it grows from (ratio 0.85–1.15), and those pixels are set onto the plane too. A floating desk joins the snapped desk smoothly; objects are cut off at their edges. Within 0.45 m the desk grows only into pixels within 2 % of a desk ratio measured per 40-pixel tile (the lowest dense ratio of the tile, median of 3 × 3 tiles), so it does not climb the sides of nearby objects.
   - Pixels whose 3 × 3 neighbourhood (at 504 × 378) spans a depth ratio above 1.03 are removed (points smeared across an object edge).
   - Pixels whose confidence logit is more than 3 + 8 × (metres beyond the median depth of the desk pixels) below the median logit of the frame's desk pixels are removed (the void beyond the desk, sky). DA3's confidence drops with distance on the far desk too, hence the distance term.
5. `+mvf` (multi-view filter): each pixel is projected into 6 earlier depth maps (every 2nd frame) and kept only when at least 2 of them agree within 2 %; pixels on the desk plane are always kept. The map gets more precise and less complete.

One frame takes about 95 ms on the desktop GPU (DA3 over 8 photos) and about 10–15 ms on the CPU for the clean-up (desk ratio per depth bin and per tile on threads); `depth-bench` also counts reading the photos and the evaluation.

### Multi-view correction (`+mvs`)

The wrist camera moves a few centimetres between photos and its poses are exact (FK), so nearby objects can be measured by stereo against earlier photos (`arm/src/stereo.rs` picks the neighbours, `gpu/cuda/stereo.cu` does the rest on the GPU, see [gpu.md](gpu.md)):

1. Keep the last 60 photos (gray, half size) with their poses. For each new photo pick up to 4 earlier ones with a baseline of 1.5–7 cm, a view direction within 25° and at least 1.2 cm between them.
2. Plane sweep at half size: for each pixel, 61 inverse-depth steps from 0.45 to 1.3 × the fitted model depth, scored by 5 × 5 normalised cross-correlation, averaged over the neighbours after dropping the worst one. A depth counts as measured when the texture is strong enough, the best score is at least 0.85, it is not at the end of the range, and no second peak comes within 0.05. Depth more than 1 % beyond the desk plane is rejected; when the plane itself scores within 0.03 of the best, the plane wins.
3. A second pass at quarter size measures pixels the first pass left out, kept when it agrees with the model within 3 %.
4. Unmeasured pixels take their depth from measured ones: a bilateral fill weighted by the model depth (cells of 16 px), then per-segment affine fits of measured to model depth (segments grown where the model depth changes by less than 1.5 %), then the median ratio of the cell.
5. Depth is clamped to 1 % beyond the desk plane, and unmeasured pixels within 2.5 % of the plane are set onto it.

One frame takes about 45 ms on the desktop GPU: MoGe-2 ViT-B about 20 ms, the stereo pass about 22 ms.

With a model provider, `--sim` compares every frame against the ground truth. It prints the result and writes `depth_eval.json` into `--sim-save`. Pixels are split by their true height (desk below 5 mm, objects above) and the gripper is left out.

## Depth benchmark

```
pam-arm sim-export arm/scenes/desk.txt data/depthbench/desk
blender -b --factory-startup -P data/sim/blender/render.py -- data/depthbench/desk <hdri folder>
pam-arm depth-bench data/depthbench/desk data/depthbench/ring [--depth <provider>] [--every N] [--note text]
```

1. `sim-export` writes the scene's sweep for a photoreal renderer: `scene.json` (intrinsics, desk, object meshes and placements, arm meshes and poses per frame), `poses.txt` (camera per frame) and `d_<k>.u16` (true depth, optical-axis mm, from the same geometry).
2. The Blender script (kept with the data in `data/sim/blender/`) renders `f_<k>.png` with Cycles: a textured desk, HDRI lighting, the AgX view transform and an exposure picked per frame from a quick preview, so the photos look like a camera's and match the true depth pixel for pixel.
3. `depth-bench` runs a depth provider over every frame in sweep order (frames skipped with `--every` still feed the multi-view history), compares with the true depth at 0.12–1.2 m, splits desk and object pixels by true height, prints per scene and overall, and appends one line to `data/depthbench/leaderboard.jsonl`. It also prints the scale wobble between neighbouring frames: per frame the median of model / true depth over object pixels (frames with at least 2000), then |s_k / s_k−1 − 1| within each scene (median, 95th percentile, maximum). `--sim` and `scan` write the same into `depth_eval.json` (`wobble`).

Pass, aimed at nearby objects:

- object pixels: median error ≤ 10 mm
- all pixels: median ≤ 8 mm and 90th percentile ≤ 30 mm
- coverage ≥ 95 %

Scenes: `desk`, `ring`, and `mix1` / `mix2` (`arm/scenes/mix*.txt`, other objects and layouts, kept out of tuning).

Single-frame models on `desk` (every 6th frame):

| Provider | Objects median | All median | All p90 |
|---|---|---|---|
| Metric3D ViT-S `#scale` | 34 mm | 14 mm | 77 mm |
| Metric3D ViT-S `#affine` | 34 mm | 10 mm | 74 mm |
| UniDepth ViT-S `#affine` | 32 mm | 9 mm | 65 mm |
| Depth Anything V2 ViT-S `#affine` | 32 mm | 12 mm | 64 mm |
| MoGe-2 ViT-S `#affine` | 33 mm | 6 mm | 65 mm |
| MoGe-2 ViT-B `#affine` | 27 mm | 9 mm | 60 mm |
| MoGe-2 ViT-L `#affine` | 25 mm | 5 mm | 62 mm |

The default (`da3:…#scale`), all four scenes, every frame:

| Provider | Objects median | Objects p90 | All median | All p90 | Coverage | Scale wobble median / p95 / max | ms / frame | Pass |
|---|---|---|---|---|---|---|---|---|
| `da3:…#scale` (default) | 4 mm | 15 mm | 0 mm | 10 mm | 96.7 % | 0.6 / 3.4 / 20.3 % | 263 | yes |
| `moge:…#affine+mvs` | 7 mm | 49 mm | 1 mm | 27 mm | 100 % | 0.7 / 11.3 / 57.0 % | 92 | yes |

The desk growing, fallback fit and distance term leave these numbers as they were (no frame of these scenes fails the desk-plane fit). Other `da3` variants: `#scale+mvf` objects 3 / 10 mm at 73.7 % coverage (fails), `#affine` 7 / 19 mm, `#scale+mvs` 5 / 30 mm.

The same benchmark on frames rendered by `pam-arm --sim --sim-save` (`pick.txt` + `desk.txt`, 695 frames, flat-shaded): default objects 8 / 23 mm, all p90 12 mm, wobble 1.0 / 6.1 / 81.8 %; MoGe-2 `#affine+mvs` 5 / 54 mm, all p90 33 mm, wobble 0.6 / 25.1 / 183.1 %.

Objects median per scene with the default: `desk` 3 mm, `ring` 6 mm, `mix1` 5 mm, `mix2` 4 mm.

MoGe-2 ViT-B `#affine+mvs`:

| Run | Frames | Objects median | Objects p90 | All median | All p90 | Coverage | Pass |
|---|---|---|---|---|---|---|---|
| `desk` + `ring`, every frame | 304 | 7 mm | 52 mm | 1 mm | 30 mm | 100 % | yes |
| `mix1` + `mix2` (held out), every frame | 273 | 7 mm | 46 mm | 1 mm | 23 mm | 100 % | yes |

Objects median per scene: `desk` 5 mm, `ring` 11 mm, `mix1` 8 mm, `mix2` 7 mm.

## One-command scan

```
pam-arm scan arm/scenes/ring.txt [--name ring] [--depth <provider>] [--ports 8092,8093] [--vox 0.002] [--exit]
```

1. Renders the scene's sweep and makes each photo look like the real C270 (`arm/src/camera.rs`): shadows of the objects on the desk (renderer light direction), focus blur (two 3 × 3 box passes, σ ≈ 1.2 px: the C270 is fixed-focus and sees objects at 0.1–0.3 m), auto exposure and white balance drifting from frame to frame (brightness ± 8 %, red and blue ± 4 %), sensor noise (σ = 3 of 255) and MJPEG at quality 85. The joint values sent with a photo are those of a time up to ± 15 ms off (the camera server pairs each frame with the joint state at its capture time; what is left is about half the exposure). All of it is fixed by the frame number, so a scan gives the same numbers every time. Each frame goes into two streams, `data/sim/<name>/gt.mmf` (true depth) and `model.mmf` (model depth, marked as model depth so `ondevice` uses its model-depth rules). Model depth is compared with the true depth per frame (`depth_eval.json`), and every 10th photo is saved as `f_*.jpg`.
2. Runs `ondevice` for each stream, the true-depth one first and then the model-depth one, with the options below and a 2 mm point-map cell (`--vox`, metres): the model-depth map on the first port (default 8092) and the true-depth map on the second (8093; without `--ports`, a taken default moves to the next free port and the run says so), building `data/memory/<name>_model` and `<name>_gt`.
3. When both have read their stream, runs `check` and `quality` on each memory and prints a side-by-side table.
4. Keeps both viewers running until Ctrl-C. With `--exit` both end after the measurement.

The default depth is the provider default above. The tool expects `ondevice` next to `pam-arm` (`target/release`).

The gripper is in the wrist camera's view (about 10 % of the image). `pam-arm` renders its bodies (`gripper`, `moving_jaw_so101_v1`) at the frame's joint values and sets those depth pixels to 0 in both streams, so the gripper reaches neither the point map nor the object memory. It also sends those pixels as the frame's self mask (`SELF_MASK`, see Stream above), and `ondevice` drops every segmentation mask drawn on a jaw ([docs/objects.md](objects.md#the-robots-own-pixels)).

### Changed desk and passing objects (`--then`, `--pass`)

```
pam-arm scan arm/scenes/desk.txt --then arm/scenes/forget/desk_remove.txt [--then-part 0:0.35] --exit
pam-arm scan arm/scenes/desk.txt --pass <mesh> [--pass-part 0.3:0.5] [--pass-line x0,y0:x1,y1 [--pass-yaw rad]] [--then arm/scenes/desk.txt] --exit
```

- `--then <scene B>`: after the first sweep, sweeps scene B into the same streams, so one memory sees the desk before and after a change. `--then-part a:b` sweeps only that share of B's path.
- `--pass <mesh>`: during the first sweep, `<mesh>` (an asset folder name) is placed at the desk point the camera looks at, moving every few frames, over the `--pass-part` share of the sweep (default 0.3:0.5); after that it is gone.
- `--pass-line x0,y0:x1,y1`: the passing object instead crosses the desk on a straight line from (x0, y0) to (x1, y1) at constant speed over the same share, every frame, turned `--pass-yaw` rad (default 0), whatever the camera looks at — like a hand or a toy rolling past.
- `phases.json` in the stream folder records, per sweep, how many frames saw each object's place unoccluded, and the passing object's places (`movers`).
- With `--then`, `<memory>/forget.json` judges every object of both scenes: kept objects must stay live; removed objects whose old place B saw in at least 3 frames must be `gone`; a moved object must be live at its new place, with the old place in `moved_from`.
- With `--pass`, `<memory>/ghosts.json` counts map points above the desk inside the passing object's places (away from real objects) and live memory objects there.

Scenes for this are in `arm/scenes/forget/` (`desk_remove.txt`: the blue mug and the mouse removed; `desk_move.txt`: the car moved; `desk_cover.txt`: the toaster put over the mouse).

### Objects a person moves (`moved_*.txt`, `--hold`)

```
pam-arm scan arm/scenes/moved_carry.txt --exit
pam-arm scan arm/scenes/desk.txt --hold 5 --exit
pam-arm moved arm/scenes/moved_carry.txt data/memory/moved_carry_gt data/sim/moved_carry/final.txt   # the table again from a finished memory
```

A scene with `move`, `hand` or `carry` lines (or a scan with `--hold n`, which holds every pose n frames) gets `<memory>/moved.json` from the memory's object events (`events.jsonl`, docs/architecture.md):

- per moved object: `clear_s`, seconds after the script ends (the hand has left, or the teleport frame) until no live object is within 8 cm of the old place for good; `link_s`, seconds until the memory object that stood at the old place before the move (its id) is live within 8 cm of the new place for good; `ghosts`, live objects at the old place at the end that are not near a real object; `end_id`, the live object nearest the new place at the end; `wrong_link`, `end_id` is the old id of another moved object (two similar objects swapped and their ids crossed); `end_new`, `end_id` was first seen after the move began (for an object brought in from off screen, `id` is `null` and `end_new` should be true). `null` = never.
- `hand_objects`: objects that appeared while the hand was on screen (plus 2 s) away from every real object (old and new places).
- `false_removals`: objects that were not moved, were in the memory, had a `carried` or `gone` event within 8 cm and have no live object within 8 cm at the end (a fragment removed next to a kept object does not count).

The check and the map quality use the scene as it stands at the end (`final.txt` in the stream folder).

| Scene | What happens (still camera, 4 objects) |
|---|---|
| `moved_carry.txt` | the hand picks the white mug, carries it 14 cm and sets it down in view, then leaves |
| `moved_away.txt` | the hand carries the white mug off screen |
| `moved_swap.txt` | the hand swaps the white and the blue mug (white → empty spot, blue → white's place, white → blue's place), then brings a dino in from off screen and sets it down |
| `moved_swap2.txt` | the hand swaps a dino and a crayon box over an empty spot; every place is clear of the gripper and a white mug stands by |
| `moved_shift.txt` | the hand moves a toy car straight to its new place, then puts the green tape on the place the car left; a dino stands by |
| `moved_pass.txt` | the hand crosses the view without touching anything |
| `moved_hover.txt` | the hand covers the white mug for 5 s and leaves without it |
| `moved_scan.txt` | `desk.txt` with a grid sweep; the white mug jumps to another place at frame 268, between the two grid rows that see it |

### Long sessions and restarts (`--loops`, `--restart-at`)

```
pam-arm scan arm/scenes/gaps.txt --loops 16 --exit          # the sweep fed 16 times in a row (about 12 min of stream)
pam-arm scan arm/scenes/gaps.txt --restart-at 250 --exit    # ondevice stops at frame 250 and starts again on the same memory folder
```

- The sweep is rendered once; `pam-arm` feeds the stream file to `ondevice --stream -` again and again, shifting the frame time and number, at the recorded speed (10 frames/s).
  When `ondevice` falls behind, the pipe fills and feeding slows down, so the feed time grows past the stream time.
- `--restart-at k` closes the input at fed frame k (`ondevice` saves the memory and exits) and starts a new `ondevice` on the same memory folder for the rest; the new process takes over the saved memory (docs/architecture.md "재시작 뒤 이어받기").
- `<memory>/session.json`: frames fed, stream seconds, seconds it took.
- `pam-arm scan` runs its two `ondevice` (exact and model depth) one after the other on the same GPU; the real arm runs one.

### Real-use checks (2026-12-19)

Before = master f184609, after = this branch; model depth unless noted.

| check | command | before | after |
|---|---|---|---|
| restart keeps the memory | `scan gaps.txt --restart-at 250` | 13 objects → 10 after a restart, files of unseen objects deleted, `events.jsonl` 31 → 16 lines | 14 objects and 18 chunks taken over, 15/15 found at the end, events continue (28 + 16 lines), 3 objects still `unconfirmed` |
| long session (12.1 min of stream, one `ondevice`) | `gaps.txt` fed 16 times | 1189 s to process, memory 1459 → 3316 MB and rising, 624 chunks, 222 MB map, carving 884 s, 13 → 11 objects | 725 s (real time), memory 1559 → 1604 MB after the first loop, 24 chunks, 96 MB map, carving 76 s, 15 objects throughout |
| flat objects lying still | `clutter.txt`, long session | coin-sized tape marked gone after 15 s and its id given to the big tape; gone 34 times in the long session | no gone or relink event in six memories; the coin tape keeps its id |
| touching identical objects | `clutter.txt` | two touching blue mugs = one 235 × 131 mm object | three blue mugs found separately |
| fragments shown as gone | events `new` in state `gone` | 1–2 per scan | 0 |
| search hits (`/api/search`, 5 queries) | `gaps.txt` | 8 / 15 | 9 / 15 |

## Viewer in one command

```
pam-arm view arm/scenes/pick.txt [--pick 0 [--pick-at mm]] [--depth gt] [--port 8092] [--out data/memory/view_pick]
```

Starts `ondevice` with the arm stream settings (`--scene-vox 0.002 --no-drop --max-depth 1.2 --min-depth 0.1 --floor-z -0.015`; the sim feed paces itself) and the viewer on `http://127.0.0.1:8092/`, then feeds it the `--sim` sweep and, with `--pick`, the pick. Depth is model depth unless `--depth` is given. The viewer stays up after the input ends (Ctrl-C ends it); the log is `<memory>.log`.

## Two maps

Map the same sweep twice: with model depth (the viewer, 8092) and with ground-truth depth (reference, 8093).

```
pam-arm --sim arm/scenes/desk.txt --sim-save data/sim/model --out data/sim/model.mmf   # model depth (default)
pam-arm --sim arm/scenes/desk.txt --depth gt --out data/sim/gt.mmf
ondevice --stream data/sim/model.mmf --stream-rate 1 --every 1 --scene-vox 0.004 --no-drop \
    --max-depth 1.2 --min-depth 0.1 --floor-z -0.015 --out data/memory/sim_model --serve 8092
ondevice --stream data/sim/gt.mmf  --stream-rate 1 --every 1 --scene-vox 0.004 --no-drop \
    --max-depth 1.2 --min-depth 0.1 --floor-z -0.015 --out data/memory/sim_gt --serve 8093
```

| Option | Purpose |
|---|---|
| `--stream-rate 1` | Plays the file at its recorded speed (10 frames/s), so the map and the scene graph build up on screen. |
| `--floor-z -0.015` | Fixes the floor at the desk. The stream marks every frame `GRAVITY` (FK poses are level), so the memory takes the poses as they are. |
| `--every 1` | Uses every frame. Without `--every`, an arm stream (frames carry joint angles) uses every frame and other inputs every fifth. |
| `--scene-vox 0.004` | Point-map voxel size of 4 mm. |
| `--min-depth 0.1` | Puts depth from 0.1 m on into the point map and the object memory. The default 0.2 m suits a hand-held camera; the wrist camera sees object tops at about 0.1 m. |

For a live feed, pipe instead: `pam-arm --sim … --out - | ondevice --stream - …`. A pipe is sent in sim time (one frame per 0.1 s); when model depth falls behind, the late frame is skipped and the newest one goes out, so the viewer stays in real time. A file gets every frame as fast as it renders.

## Live path

- **Joint blocks.** Between frames the stream carries `MMJ1` blocks: magic, `u32` block size, `f64` time, `u32` joint count, `f32` angles (the frame header's joint order). `pam-arm --live` sends one per new servo state (about 30 Hz, no camera lag), `--sim` one per path step, and `drive --view` one per physics command (50 Hz). `ondevice` puts them into `pose.json` (`arm.q`, `arm.t`) as soon as it reads them; a stream with joint blocks draws the arm from them only, the map keeps the frame-time FK.
- **Viewer arm.** The page keeps the received poses with their times and draws the pose one pose interval plus 20 ms back, interpolated linearly between the two around it, so the arm moves at an even speed.
- **Map pieces.** Each point-map chunk is split into 20 cm pieces, one file and one `submap.list` row each (id = chunk id × 256 + piece); only pieces whose points changed are rewritten and streamed.

Pages: `http://<pc>:8092/` and `:8093`. An arm run opens in desk view by itself (`?desk` forces it, `?desk=0` turns it off): graph layers 0.3 m and 0.12 m apart, a finer grid, the 3D view framed once on the arm workspace (base ± 0.45 m) without camera follow, focus distances, a 6 mm near plane, and a smaller camera glyph. The arm joints and a held object glide between poses.

Models in `ondevice`:

- **C-RADIOv4 → SAM 3** (`radio/C-RADIOv4-SO400M` + `sam3/`): class-agnostic segmentation on every frame, on PAM's own CUDA kernels ([docs/sam3.md](sam3.md)). `--seg fastsam/FastSAM-x.safetensors` uses FastSAM-x, `--seg ObjectSAM-416_640.onnx` ObjectSAM.
- **SigLIP2** (`siglip2-base-patch32-256`): the vision model for object vectors and names (`vocab/indoor.voc`), and the text model for `/api/search` (`"semantic": true`).

## Checking the memory

```
pam-arm check arm/scenes/desk.txt data/memory/sim_model [--floor-z -0.015]
```

Each scene object is paired with the closest memory object within 8 cm across the desk (each memory object used once). The command prints the name given, the horizontal and height error and the sizes, plus memory objects left without a match. It writes `check.json` into the memory folder. Names are scored against `names.txt` next to the scene file, or `arm/scenes/names.txt` when there is none (scenes outside the repository, `final.txt`).

Results:

| Scene · map | Found | Extra | Mean horizontal error | Mean height error |
|---|---|---|---|---|
| `desk.txt` · true depth (8093) | 10 / 10 | 2 | 28 mm | 18 mm |
| `desk.txt` · model depth (8092) | 9 / 10 | 4 | 26 mm | 20 mm |
| `ring.txt` · true depth | 6 / 10 | 6 | 37 mm | 37 mm |
| `ring.txt` · model depth | 5 / 10 | 9 | 22 mm | 22 mm |

Missed:

- `desk.txt`, model depth: the pencil case.
- `ring.txt`, both maps: the toaster, the pan, the backpack and the bowl. The model-depth map also misses the teapot.

The extra objects are mostly second pieces of a found object (a mug handle side, a box top) and pieces of the pan.
All four scenes and both depths are in `arm/gate.sh` (`docs/map_audit.md`).

## Map quality against the true scene

```
pam-arm quality arm/scenes/desk.txt data/memory/sim_model [--floor-z -0.015] [--depth-eval data/sim/model/depth_eval.json]
```

- **True surface:** the same sweep's true depth turned back into world points, one per 4 mm cell, so it holds only what the camera saw. Desk points (below 3 mm) and object points (inside an object's box plus 10 mm) are kept; the arm is left out, and so are the gripper pixels (the mask `pam-arm` clears from the streamed depth) and surfaces seen too obliquely for the point map (the map's own facing rule, `slam::stream::facing`).
- **Map points:** the point-map chunks (`scene_points.submap`) and the per-object points (`objects/O*_points.ply`), moved back by the floor offset.
- **Accuracy:** distance from each map point to the nearest true point.
- **Completeness:** share of true points with a map point within 1 or 2 cm.
- **F-score:** harmonic mean of the two shares at 1 and 2 cm.
- Map points more than 5 cm outside the true surface's box are counted as off the desk area.

Output in `<memory>/quality/`:

- `quality.json`: the numbers, overall, for the desk and per object, plus `depth_eval.json` and `check.json` when present.
- `truth.bin`: the true surface. Sky blue where the map covers it within 2 cm, orange where the map misses it.
- `map_err.bin`: the map points coloured by their distance to the true surface. Green at 0, yellow at 1 cm, red at 2 cm or more, magenta beyond 5 cm or off the desk area.

The viewer reads `quality/` and shows a card at the lower left with depth error, map vs true surface and objects vs true objects, a per-object list, and two switches: **True surface** and **Map error colours**. Map error colours replaces the photo-coloured map.

Results (`pam-arm scan`, 2 mm cells):

| Scene · depth | Objects found | Extra | F-score 2 cm | True surface covered (2 cm) | Off the desk area | Hidden-part CD, completed | Scale wobble p95 |
|---|---|---|---|---|---|---|---|
| `pick.txt` · true | 5 / 5 | 0 | 94 % | 88 % | 0 % | 7.7 mm | – |
| `pick.txt` · `da3` (default) | 5 / 5 | 1 | 91 % | 84 % | 0 % | 10.5 mm | 9.7 % |
| `pick.txt` · `moge +mvs` | 5 / 5 | 0 | 82 % | 78 % | 26 % | 10.8 mm | 35.5 % |
| `desk.txt` · true | 10 / 10 | 0 | 98 % | 96 % | 0 % | 8.5 mm | – |
| `desk.txt` · `da3` (default) | 10 / 10 | 1 | 96 % | 96 % | 1 % | 12.6 mm | 5.7 % |
| `desk.txt` · `moge +mvs` | 10 / 10 | 2 | 90 % | 93 % | 14 % | 15.2 mm | – |
| `mix1.txt` · true | 8 / 8 | 0 | 100 % | 100 % | 0 % | 9.6 mm | – |
| `mix1.txt` · `da3` (default) | 8 / 8 | 0 | 99 % | 99 % | 0 % | 14.8 mm | 9.1 % |
| `mix1.txt` · `moge +mvs` | 8 / 8 | 1 | 98 % | 99 % | 0 % | 21.2 mm | – |
| `mix2.txt` · true | 7 / 7 | 0 | 100 % | 100 % | 0 % | 18.0 mm | – |
| `mix2.txt` · `da3` (default) | 7 / 7 | 3 | 99 % | 99 % | 0 % | 19.9 mm | 3.6 % |
| `mix2.txt` · `moge +mvs` | 7 / 7 | 5 | 94 % | 97 % | 0 % | 18.1 mm | 7.5 % |

In `pick.txt` the crayon box stands next to the mug; with small changes in depth the mug's completed shape can take in the box (`merge(shape)` in the log) and the box counts as not found.

The bowl in `ring.txt` at (0.44, −0.62) is outside the arm's reach and never in view.
