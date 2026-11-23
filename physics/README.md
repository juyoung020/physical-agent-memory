# pam-physics

A batch physics engine for the SO-101 digital twin: a hand-written C++/CUDA port of the parts of MuJoCo 4.0.1 that the arm, the desk and convex objects need, plus a grasp planner with a C ABI.

- Model: compiled on the host by MuJoCo C (`mj_loadXML`, the same `~/skillarm/third_party/mujoco` as skillarm); the engine reads the `mjModel` arrays as they are (`src/host.cpp`).
- Engine: one source (`src/engine*.h`) built at two precisions — the CPU reference (`CpuWorld`, FP64, bit-identical to MuJoCo) and the GPU batch (`Batch`, FP32, N steps in one kernel launch).
- Supported: kinematics, CRB, RNE, joint damping/springs, position actuators (kp/kv/ctrlrange/forcerange), dof friction loss, joint limits, islands, Newton (dense Jacobian, pyramidal/elliptic cones), Euler and implicitfast.
- Collision and contact (stage C2): in progress (`src/engine_collision.h`).

## Build

```
cmake -B ../target/physics -S . -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build ../target/physics -j
```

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

- Input: static objects as convex pieces (points in the object frame) or boxes, with pose; grasp candidates (gripper-tip position, approach direction, jaw axis, opening width); the place position of the object center; the start joint values.
- Output per candidate: `status` (`PP_OK`, `PP_IK_FAIL`, `PP_COLLISION`, `PP_TRACKING`, `PP_BAD_INPUT`), `detail` (waypoint or object index, -1 = desk), `reason` (text), `waypoint[8][nq]` (start, above, down, close, lift, transport, place, retreat; linear between waypoints), `min_clearance`, `track_error`, `time_us[3]`. `pp_plan` returns the passing candidate with the largest clearance, or -1.
- Pipeline per candidate (candidates run in parallel on resident threads): ① damped least-squares IK for the 7 waypoints; ② sweep over 200 interpolated poses with bounding-sphere lower bounds, conservative advancement and GJK distance on hull vertices (the target object is ignored from "down" to "place"); ③ dynamics only for the contact phases (close 0.2 s, lift 0.2 s, place 0.3 s, dt 4 ms, implicitfast); ④ verdict.
- ③ runs the arm without contact until C2 lands; collisions come from ②.
- Coordinates: robot base frame, desk plane z = 0 (as in `real_desk.xml`). Units m, rad. One planner per calling thread.

`../target/physics/pp_plan_bench 1 10 30` (machine shared with other jobs, load ~45 on 32 cores):

| objects | ① IK | ② sweep | ③ rollout | total p50 | total p99 |
|---|---|---|---|---|---|
| 1 | 240 µs | 107 µs | 558 µs | 2.0 ms | 7.1 ms |
| 10 | 243 µs | 290 µs | 585 µs | 3.2 ms | 9.2 ms |
| 30 | 247 µs | 1059 µs | 619 µs | 5.3 ms | 12.3 ms |

## Verification

```
../target/physics/pp_check <xml> tests/scen/c1_air.txt [drift.csv] [nworld]
../target/physics/pp_sincos_test
../target/physics/pp_bench <xml> [nstep] [nworld...]
```

`pp_check` runs one scenario with MuJoCo C (`mj_step`), the CPU engine and the GPU engine and compares every array by its mjData name.

| scenario | model | steps | CPU FP64 | GPU FP32 (max qpos error) |
|---|---|---|---|---|
| arm in the air tracking joint targets (6 friction-loss rows) | real_desk.xml (implicitfast) | 2000 | bit-identical | 2.9e-7 rad, body position 4e-8 m |
| same | scene.xml (Euler) | 2000 | bit-identical | 5.3e-7 rad, 8e-8 m |
| start beyond joint limits (3 limit rows) | real_desk.xml | 100 | bit-identical | 2.3e-7 rad |

## Layout

- `include/pamphys/` public headers, `src/` engine, host, kernels and planner, `tools/` verification and benchmarks, `refdump/` MuJoCo C dump (test only), `tests/scen/` scenarios.
- `archive/rust/` the first Rust port (model compiler and Newton bit-identical to MuJoCo), kept as a porting reference.
