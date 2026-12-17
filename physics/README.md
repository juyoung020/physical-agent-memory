# pam-physics

A batch physics engine for the SO-101 digital twin: a hand-written C++/CUDA port of the parts of MuJoCo 4.0.1 that the arm, the desk and convex objects need, plus a grasp planner with a C ABI.

- Model: compiled on the host by MuJoCo C (`mj_loadXML`, the same `~/skillarm/third_party/mujoco` as skillarm); the engine reads the `mjModel` arrays as they are (`src/host.cpp`).
- Engine: one source (`src/engine*.h`) built at two precisions — the CPU reference (`CpuWorld`, FP64, bit-identical to MuJoCo) and the GPU batch (`Batch`, FP32, N steps in one kernel launch).
- Supported: kinematics, CRB, RNE, joint damping/springs, position actuators (kp/kv/ctrlrange/forcerange), dof friction loss, joint limits, islands, Newton (dense Jacobian, pyramidal/elliptic cones), Euler and implicitfast.
- Collision and contact (stage C2, `src/engine_collision.h`): broad phase (SAP), body and geom filters, contact parameters, and the narrow phase for every pair of plane, sphere, capsule, ellipsoid, cylinder, box and convex mesh — primitives and boxes in `src/collide_prim.h`, convex pairs by GJK, EPA and multi-contact face clipping in `src/collide_convex.h` / `src/collide_gjk.h`. On the CPU the contact scenarios `tests/scen/c2_*.txt` (dropped and tumbling cube, arm pressing the desk, arm pushing a cube and a can; 500-1600 steps) match MuJoCo bit for bit. CPU step with the cube resting on the desk: 6.5 µs (MuJoCo C 7.1 µs, `pp_bench`). The GPU batch runs the same code in FP32 and reports the same contact counts in these scenarios.

## Build

```
cmake -B ../target/physics -S . -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build ../target/physics -j
```

Linux: MuJoCo is `~/skillarm/third_party/mujoco` (`libmujoco.so`).

Windows (MSVC 2022 + CUDA, from an "x64 Native Tools" prompt or after `vcvars64.bat`): MuJoCo is the official `mujoco-4.0.1-windows-x86_64.zip` release unpacked to `%USERPROFILE%\mujoco-4.0.1` (or pass `-DMUJOCO_DIR=...`); `mujoco.dll` is copied next to the executables. Host code builds with `/fp:precise`; the CPU path is bit-identical to MuJoCo there too (`pp_check`, all 7 scenarios).

```
cmake -G Ninja -B ../target/physics -S .
cmake --build ../target/physics -j
```

The GPU target is `sm_120`; pass `-DCMAKE_CUDA_ARCHITECTURES=89` (or another value) for a different card.

Floating-point order follows MuJoCo: no FMA contraction (`-fmad=false`), MuJoCo's AVX summation order, and on the GPU a port of glibc 2.35 `__sin_fma/__cos_fma` (`src/gsincos.h`, table `src/sincostab.h`, LGPL-2.1).

## Grasp planner (C ABI)

Header `include/pamphys/plan.h`, shared library `../target/physics/libpamplan.so` (CPU only, links `libmujoco.so`).

```c
pp_planner* p = pp_planner_create("/home/juyoung/skillarm/models/so101/real_desk.xml", 3, err, sizeof err);
pp_scene_clear(p);
int obj = pp_scene_add_convex(p, "mug", verts, piece_nvert, npiece, pos, quat);  // convex pieces, object frame
pp_scene_add_box(p, "eraser", half, pos, quat);
pp_candidate cand[3] = {{obj, {x, y, z}, {0, 0, -1}, {0, 1, 0}, 0.04}, ...};      // object, tip position, approach, width axis, width
pp_plan_result out[3];
int best = pp_plan(p, cand, 3, place_xyz, q_start /* or NULL */, out);
pp_planner_destroy(p);
```

- Input: static objects as convex pieces (points in the object frame) or boxes, with pose; grasp candidates; the place position of the object center; the start joint values.
- Candidate convention: `pos` is the reference point `tcp` goes to. `PP_TCP_CONTACT_CENTER` (0, default) = midpoint of the two jaw tips (the approach-side face centers of `fixed_jaw_pad` and `moving_jaw_pad`) at the candidate opening; `PP_TCP_GRIPPERFRAME` (1) = the `gripperframe` site (fixed jaw tip). `approach` is the direction the gripper moves toward the object (top grasp: `(0, 0, -1)`), not the surface normal. `width_dir` is the jaw axis (sign free). Positions are in the robot base frame; the desk height is set with `pp_planner_set_desk_z` (PAM: `-0.015`, coordinates unchanged).
- All waypoints are solved with the gripper at the opening angle, so the arm stays still while the jaws close and open. `object_end` (x, y, z, yaw of the target when the plan ends; NaN unless the candidate passes) is, until contact (C2) lands, the kinematic estimate of carrying the object rigidly from "close" to "place".
- Automatic tilt: when a near-vertical candidate fails, approaches tilted forward (from the shoulder-pan axis toward the object) by 15, 30, 45 and 60 degrees are tried in turn (`pp_planner_set_tilts`); the first passing one is returned.
- IK accepts 1 mm and 5 degrees: the gripper body is tilted about 2.8 degrees out of the arm plane, so a vertical approach with an arbitrary jaw axis is not exact.
- If the lowest jaw point at "down", "close" or "place" is below 1 mm above the desk, the target is raised against the approach until it clears (thin objects); the amount is in `grasp_raise`.
- Output per candidate: `status` (`PP_OK`, `PP_IK_FAIL` = the position is reachable but not with that approach and jaw axis, `PP_UNREACHABLE` = the position itself is out of reach, `PP_COLLISION`, `PP_TRACKING`, `PP_BAD_INPUT`), `detail` (waypoint or object index, -1 = desk), `reason` (text), `ik_pos_err` / `ik_ori_err` (residual of the failing waypoint), `reach` (horizontal distance), `approach_used` and `tilt_deg`, `waypoint[8][nq]` (start, above, down, close, lift, transport, place, retreat; linear between waypoints), `min_clearance`, `track_error`, `time_us[3]`. `pp_plan` returns the passing candidate with the largest clearance, or -1.
- Pipeline per candidate (candidates run in parallel on resident threads): ① damped least-squares IK for the 7 waypoints; ② sweep over 200 interpolated poses with bounding-sphere lower bounds, conservative advancement and GJK distance on hull vertices (the target object is ignored from "down" to "place"); ③ dynamics only for the contact phases (close 0.2 s, lift 0.2 s, place 0.3 s, dt 4 ms, implicitfast); ④ verdict.
- ③ runs the arm without contact until C2 lands; collisions come from ②.
- Coordinates: robot base frame, desk plane z = 0 (as in `real_desk.xml`). Units m, rad. One planner per calling thread.

### Point-map obstacles and pushing

- `pp_scene_set_heightmap(p, z, nx, ny, x0, y0, cell)` (top-surface z per cell, NaN = empty) or `pp_scene_set_points(p, xyz, n, cell)` (highest point per cell; points within 2 mm of the desk are dropped) add the PAM point map as an obstacle to the path sweep, pushing and the place check. The target object is masked from the map by its footprint circle (+1 cm) from "down" on. A plan whose placed object would overlap another object or the map reports `PP_COLLISION` with reason "place blocked" (`detail` -2 = point map).
- `pp_scene_set_points_ex(p, xyz, n, cell, floor, min_points)` filters noise: points within `floor` of the desk are dropped and a cell counts only with at least `min_points` points (its height is the `min_points`-th highest, up to 8).
- Map cells the arm already overlaps at the start pose (the resting gripper or its stand captured in the map) are ignored, together with the cells the arm passes through while leaving that overlap in the first segment (start → above). Pushing does not start from the start pose and ignores nothing.
- `pp_push(p, object, start, goal, q_start, &out)`: the closed jaw tips (pointing down, jaw axis across the push) go 6 cm above `start`, down to `start`, straight to `goal` every 1 cm, then 6 cm up. The arm is checked against the desk, other objects and the map; the pushed object, translated with the tips, against other objects and the map. `out.path[npath][nq]` holds the joint values of every point; `status` is `PP_OK`, `PP_COLLISION` (`detail` = object, -1 desk, -2 map), `PP_IK_FAIL` or `PP_UNREACHABLE`; `object_end` is the translated pose. If the vertical push fails IK, gripper tilts of the planner tilt list (from the shoulder-pan axis toward `start`) are tried; `tilt_deg` reports the one used.
- The place check covers the cells under the placed object (cell resolution), objects that already overlapped the target at its original pose are ignored.
- Gripper opening: a table of the inner pad gap against the gripper joint is built at start; `width` is the approach gap, closing goes to `width - 18 mm`.
- `pp_push_test`: 5 cm push 34-44 µs, a push that runs the object into a map-only cylinder is stopped (80 mm), pick-and-place with the map 0.5 ms, placing onto a map obstacle is rejected.

`../target/physics/pp_plan_bench 1 10 30` (machine load ~8 on 32 cores). `pp_plan_repro` plans an eraser at several places under each input convention.

| objects | ① IK | ② sweep | ③ rollout | total p50 | total p99 |
|---|---|---|---|---|---|
| 1 | 531 µs | 76 µs | 377 µs | 0.98 ms | 1.06 ms |
| 10 | 533 µs | 198 µs | 380 µs | 1.10 ms | 1.68 ms |
| 30 | 533 µs | 764 µs | 385 µs | 1.68 ms | 2.19 ms |

## World simulation (C ABI)

Header `include/pamphys/sim.h`: one MJCF scene stepped on the CPU path (FP64), bit-identical to MuJoCo `mj_step`. Exported by `libpamplan.so` / `pamplan.dll` and the static library `pamcpu`.

```c
char err[1000];
pp_world* w = pp_world_load_string(xml, "/path/to/skillarm/models/so101", err, sizeof err);  // or pp_world_load(path, ...)
int mug = pp_world_id(w, 0 /* body */, "mug");
pp_world_step(w, ctrl /* nu values, or NULL to keep */, 50);    // returns new warnings (0 = normal)
pp_world_forward(w);                                             // optional: poses of the current state
pp_world_body_pose(w, mug, pos, quat);                           // quat = w x y z
pp_world_destroy(w);
```

- Load: `pp_world_load(path)` or `pp_world_load_string(xml, dir)`; `dir` is the base folder for relative `include` and `meshdir` (the so101 model folder), other files are read from disk. Unsupported model features are reported in `err`.
- Scene MJCF: `<include file="so101_task_robot.xml"/>`, the `task_pick_*.xml` options (`timestep 0.002`, `implicitfast`, `elliptic`, `impratio 10`), a desk plane at `z = -0.015`, and each scanned object as a body with a `freejoint` and a `mesh` geom (`<mesh vertex="..."/>` inline or an OBJ file; MuJoCo uses its convex hull). Arm geoms collide with the desk and objects.
- Copy: `pp_world_copy(w)` opens another world of the same model (model copied, initial state) without parsing the XML again; worlds run on separate threads.
- State: `pp_world_set_state(qpos, qvel, ctrl)` (NULL keeps), `pp_world_reset`, `pp_world_qpos/qvel/ctrl` (copy out, return the count), `pp_world_time`, `pp_world_size` (nq, nv, nu, nbody, ngeom, njnt), `pp_world_joint_qposadr/dofadr` (free joint: 7 qpos = position + quaternion, 6 dof).
- Contacts of the last forward pass: `pp_world_ncon`, `pp_world_contact(i, geom[2], dist, pos, normal)`. Poses after `pp_world_step` are those of the last forward pass (before the final integration), as in MuJoCo; call `pp_world_forward` for the current state.
- Capacity: 256 contacts; an overflow counts as a warning in the `pp_world_step` return value.
- Check: `pp_world_check <so101 dir> [out dir]` builds arm + desk + a mug-like convex mesh (cup with a handle) as an MJCF string, plans a top grasp with `pp_plan`, drives the arm through start → above → down → close → lift with the waypoints as position targets, and compares `qpos`, `qvel`, every body pose and every contact with `mj_step` bit for bit after every 10 steps. With an out dir it also writes `mug.xml` / `mug.txt` for `pp_check` (all arrays, CPU and GPU).

| scene | steps | mug lifted | vs `mj_step` (205 checkpoints) | `pp_check` CPU, all arrays | GPU FP32 max qpos error |
|---|---|---|---|---|---|
| arm + desk + mug, grasp and lift | 2050 | 47.9 mm | bit-identical | 0 | 3.5e-7 |

### Linking from Rust

`pamcpu` is a static library with the CPU code only (`host.cpp`, `plan.cpp`, `sim.cpp`: planner and world C ABI, no CUDA); MuJoCo stays a shared library.
`pam-arm` links it this way: `arm/build.rs` compiles the three files with the `cc` crate and links MuJoCo from `PAM_MUJOCO` (default `%USERPROFILE%\mujoco-4.0.1` on Windows, `~/skillarm/third_party/mujoco` on Linux); `arm/src/phys.rs` is the safe wrapper ([docs/sim.md](../docs/sim.md#physics)).

```rust
// build.rs (PAMPHYS_LIB_DIR = .../target/physics, MUJOCO_DIR = the MuJoCo folder of the build)
fn main() {
    let lib = std::env::var("PAMPHYS_LIB_DIR").unwrap();
    let mj = std::env::var("MUJOCO_DIR").unwrap();
    println!("cargo:rustc-link-search=native={lib}");
    println!("cargo:rustc-link-lib=static=pamcpu");
    println!("cargo:rustc-link-search=native={mj}/lib");
    println!("cargo:rustc-link-lib=dylib=mujoco");
    if !cfg!(windows) {
        println!("cargo:rustc-link-lib=dylib=stdc++");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{mj}/lib");
    }
}
```

- Windows: link against `mujoco.lib` and put `mujoco.dll` next to the executable (or on `PATH`). Build `pamcpu` as Release: it uses the `/MD` runtime like Rust; a Debug build (`/MDd`) does not link.
- Linux: `libmujoco.so` is found through the rpath above; `pthread` comes with std.
- Declare the functions of `sim.h` / `plan.h` in an `extern "C"` block (opaque `pp_world` / `pp_planner` pointers, `f64` arrays).

## Water particles (C ABI)

Header `include/pamphys/liquid.h`, source `src/liquid.cpp` (part of `pamcpu`): a few hundred small spheres stepped with position-based dynamics next to the world simulation. Each step applies gravity, predicts positions, then three passes push overlapping spheres apart and push spheres out of every object and the desk; velocity is the position change over the step, with a light neighbour-velocity average (viscosity) so a pour stays a stream.

- `pp_liquid_new(r, desk_z, desk[4], floor_z)`, `pp_liquid_add_body(tris, ntri)` per object (the object's true triangle mesh in its own frame: a cup keeps its inside, wall and opening), `pp_liquid_step(n, st, tf, dt)` with the state `st` (position and velocity per sphere) and every object's pose `tf` (rotation row-major + translation), `pp_liquid_destroy`.
- Object contact: the nearest triangle in a 4 mm cell grid of the object frame; the sphere is pushed to radius distance on the side of the face where it was in the previous step, so a thin wall (3–5 mm) holds even when a sphere crosses its surface within one step. Off the desk rectangle spheres fall to `floor_z`.
- One-way: objects move the water, the water does not push objects. The model is read-only after it is built, so parallel runs share it, each with its own state.

## Verification

```
../target/physics/pp_check <xml> tests/scen/c1_air.txt [drift.csv] [nworld]
../target/physics/pp_sincos_test
../target/physics/pp_bench <xml> [nstep] [nworld...]
```

`pp_check` runs one scenario with MuJoCo C (`mj_step`), the CPU engine and the GPU engine and compares every array by its mjData name. It prints PASS and exits 0 when every CPU array is bit-identical to MuJoCo, every GPU world matches world 0 and the GPU qpos error is at most 1e-5; otherwise it prints FAIL and exits 1.

| scenario | model | steps | CPU FP64 | GPU FP32 (max qpos error) |
|---|---|---|---|---|
| arm in the air tracking joint targets (6 friction-loss rows) | real_desk.xml (implicitfast) | 2000 | bit-identical | 2.9e-7 rad, body position 4e-8 m |
| same | scene.xml (Euler) | 2000 | bit-identical | 5.3e-7 rad, 8e-8 m |
| start beyond joint limits (3 limit rows) | real_desk.xml | 100 | bit-identical | 2.3e-7 rad |

GPU batch speed, `pp_bench task_pick_cube.xml 1500` on an RTX 5070 Ti (one world per thread):

| worlds | µs per step | M steps/s |
|---|---|---|
| 1 | 319 | 0.003 |
| 64 | 431 | 0.15 |
| 2048 | 423 | 4.84 |
| 8192 | 793 | 10.32 |

From 16 worlds up each thread keeps its world in local memory at a small capacity (48 constraint rows, 8 contacts), so a warp's loads coalesce. A step that overflows that capacity is redone on the full-size world in global memory, with the same result. With fewer worlds the kernel works on global memory directly.

## Layout

- `include/pamphys/` public headers, `src/` engine, host, kernels and planner, `tools/` verification and benchmarks, `refdump/` MuJoCo C dump (test only), `tests/scen/` scenarios.
- `archive/rust/` the first Rust port (model compiler and Newton bit-identical to MuJoCo), kept as a porting reference.

Real desk scene from PAM memory (`tests/pam_desk/scene.txt`, 20 objects, start pose = the arm's rest pose, desk z = -0.015), `../target/physics/pp_plan_scene`: vertical approach only 5 of 20 objects pass, with automatic tilt 13 of 20. Objects beyond 0.55 m are reported as `PP_UNREACHABLE`; the remaining failures are neighbours touched while closing in dense clutter and near-vertical waypoints at 0.30-0.38 m.
