# pam-physics

Physics for the SO-101 digital twin, with a C ABI:

- **World simulation** (`src/sim.cpp`): one scene stepped by the original MuJoCo 4.0.1 `mj_step`. Everything in `pam-arm` that needs physics uses this.
- **Ported engine** (`src/engine*.h`): a hand-written C++/CUDA port of the parts of MuJoCo that the arm, the desk and convex objects need. It runs the GPU batch and, on the CPU, the kinematics and the short rollout of the planner (`src/plan.cpp`). In this repository only `pp_check` and `pp_bench` run the GPU batch.
- **Path checks, water particles, convex decomposition**: sections below.

## Ported engine

- Model: compiled on the host by MuJoCo C (`mj_loadXML`, the same `~/skillarm/third_party/mujoco` as skillarm); the engine reads the `mjModel` arrays as they are (`src/host.cpp`).
- Engine: one source (`src/engine*.h`) built at two precisions — the CPU reference (`CpuWorld`, FP64, bit-identical to MuJoCo with its dense Jacobian, which MuJoCo picks by itself below 60 degrees of freedom: up to 8 free objects with the arm) and the GPU batch (`Batch`, FP32, N steps in one kernel launch).
- Models it cannot run are refused when they are loaded. More than 256 candidate piece pairs between two bodies, or more contacts than the capacity, are dropped and counted (`C_OVERFLOW`).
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

## Path sweep (C ABI)

Header `include/pamphys/plan.h` (every field is described there), part of `pamcpu` and of the shared library `libpamplan.so`. `pam-arm move` checks its paths with it (`arm/src/moveto/pp.rs`, [docs/real-arm.md](../docs/real-arm.md#move-an-object)).

- Setup: `pp_planner_create(<MJCF or .mjb>, threads, …)`, `pp_planner_set_desk_z`, objects as convex pieces with a pose (`pp_scene_add_convex`, `pp_scene_set_pose`). `pp_model_save` writes the compiled robot model as `.mjb`, which opens faster. Units m and rad, robot base frame; one planner per calling thread.
- `pp_sweep(p, paths, n, out)` checks `n` joint paths in parallel: 29 points per segment, conservative advancement, GJK between the arm's collision geoms and the desk, the objects and the point map. Per segment a path can name two objects to leave out, how deep the jaw pads may go into the desk, and the object the gripper carries. The result is `PP_OK` or `PP_COLLISION` with the smallest clearance, what it is to, the arm part and the segment.
- `pp_place_blocked(p, object, pos, quat)` tells which object a placed object would overlap.

The header also has a pick planner (`pp_plan`) and a push planner (`pp_push`), which the tools `pp_plan_bench`, `pp_plan_repro`, `pp_plan_scene`, `pp_push_test` and `pp_world_check` run.

## World simulation (C ABI)

Header `include/pamphys/sim.h`: one MJCF scene stepped by MuJoCo `mj_step` (FP64). Exported by `libpamplan.so` / `pamplan.dll` and the static library `pamcpu`.

```c
char err[1000];
pp_world* w = pp_world_load_string(xml, "kin/so101", err, sizeof err);  // or pp_world_load(path, ...)
int mug = pp_world_id(w, 0 /* body */, "mug");
pp_world_step(w, ctrl /* nu values, or NULL to keep */, 50);    // returns new warnings (0 = normal)
pp_world_forward(w);                                             // optional: poses of the current state
pp_world_body_pose(w, mug, pos, quat);                           // quat = w x y z
pp_world_destroy(w);
```

- Load: `pp_world_load(path)` or `pp_world_load_string(xml, dir)`; `dir` is the base folder for relative `include` and `meshdir` (the so101 model folder), other files are read from disk. Models with state that `pp_world_set_state` cannot restore (actuator activations, mocap, plugins, delays, flex, sleep) are refused, with the reason in `err`.
- Scene MJCF: `<include file="so101_task_robot.xml"/>`, the options `timestep 0.002`, `implicitfast`, `elliptic`, `impratio 15`, a desk plane at `z = -0.015`, and each scanned object as a body with a `freejoint` and a `mesh` geom (`<mesh vertex="..."/>` inline or an OBJ file; MuJoCo uses its convex hull). Arm geoms collide with the desk and objects.
- Copy: `pp_world_copy(w)` opens another world of the same model (initial state) without parsing the XML again. Copies share one read-only model, about 60 MB with the arm meshes; each has its own `mjData` (about 1 MB) and its own dof frictionloss (a shallow copy of the `mjModel` struct with that one pointer changed). Worlds run on separate threads.
- Scaled copy: `pp_world_copy_scaled(w, n, field, id, k)` opens a world whose model values are multiplied by `k[i]`: body mass (inertia with it), geom sliding friction, position-actuator kp (gain and bias), dof frictionloss, actuator force range. The constants that depend on mass (`mj_setConst`) are recomputed; with every `k` = 1 the world steps bit-identically to `pp_world_copy`. `plan pick`'s perturbation gate builds its worlds this way ([docs/sim.md](../docs/sim.md#perturbation-gate)).
- State: `pp_world_set_state(qpos, qvel, ctrl)` (NULL keeps), `pp_world_set_applied(qfrc)` (external generalized forces, nv values, added every step until changed or reset), `pp_world_reset`, `pp_world_qpos/qvel/ctrl` (copy out, return the count), `pp_world_time`, `pp_world_size` (nq, nv, nu, nbody, ngeom, njnt), `pp_world_joint_qposadr/dofadr` (free joint: 7 qpos = position + quaternion, 6 dof).
- Contacts of the last forward pass: `pp_world_ncon`, `pp_world_contact(i, geom[2], dist, pos, normal)`. Poses after `pp_world_step` are those of the last forward pass (before the final integration), as in MuJoCo; call `pp_world_forward` for the current state.
- Memory: contacts and constraints live in MuJoCo's arena. When a step runs out of it (many concave objects inside each other), the world gets a four times larger one, up to 1 GB, and repeats the step from the same state.
- Errors: a MuJoCo error does not end the process. That world goes back to its initial state and the next `pp_world_step` returns more than 0, as it does when the state becomes NaN; throw such a run away. The first 20 messages go to stderr and nothing is written to `MUJOCO_LOG.TXT`. The error handler is installed for the whole process; MuJoCo calls made elsewhere still reach the handler that was there before.
- `pp_world_guard` checks the memory growth, the NaN report and eight threads with different frictionloss.
- Check: `pp_world_check <so101 dir> [out dir]` builds arm + desk + a mug-like convex mesh (cup with a handle) as an MJCF string, plans a top grasp with `pp_plan`, drives the arm through start → above → down → close → lift with the waypoints as position targets, and compares `qpos`, `qvel`, every body pose and every contact with a plain `mj_step` loop bit for bit after every 10 steps (the C ABI adds nothing to the result). With an out dir it also writes `mug.xml` / `mug.txt` for `pp_check` (all arrays, CPU and GPU).

| scene | steps | mug lifted | vs `mj_step` (205 checkpoints) | `pp_check` CPU, all arrays | GPU FP32 max qpos error |
|---|---|---|---|---|---|
| arm + desk + mug, grasp and lift | 2050 | 47.9 mm | bit-identical | 0 | 3.5e-7 |

### `mj_step` and the ported engine

The world simulation ran on the ported engine until 2026-12-25. Same inputs to both (CPU, FP64, Ryzen 5 5600X):

| | result |
|---|---|
| Collision, 59 694 touching random poses of box and mesh pairs from three scenes | 0 differences |
| 5 objects still, thrown, stacked, piled, 2500 steps each | bit-identical |
| 25 recorded picks in maps of the real desk, 9–21 objects | last bits differ from step 1; after 2 s at most 0.002 mm, at the end more than 1 mm in 4 runs (at most 11.6 mm) |
| the same 25 against `mj_step` with `jacobian="dense"` | the same differences: the port equals MuJoCo's dense path, and MuJoCo itself switches to the sparse path at 60 degrees of freedom |
| `rl bench`, 70 scenes × 6 | 294 of 420 with both, every run the same |

CPU time per step with the objects at rest, both engines in turn, median (the computer was busy with other work, so only the ratio counts):

| objects | port | `mj_step` | median ratio | world copy, port / `mj_step` | memory per world, port / `mj_step` |
|---|---|---|---|---|---|
| 0 | 7.5 µs | 11.2 µs | 1.48 | 0.12 / 0.10 ms | 0.8 / 0.8 MB |
| 1 | 17.7 µs | 22.6 µs | 1.26 | 0.14 / 0.10 ms | 0.9 / 0.9 MB |
| 5 | 70.7 µs | 87.5 µs | 1.23 | 0.30 / 0.09 ms | 1.9 / 1.0 MB |
| 9 | 139 µs | 159 µs | 1.15 | 0.56 / 0.10 ms | 3.9 / 1.0 MB |
| 13 | 205 µs | 209 µs | 1.02 | 1.0 / 0.08 ms | 5.7 / 1.1 MB |
| 20 | 494 µs | 390 µs | 0.79 | 1.8 / 0.10 ms | 11.6 / 1.3 MB |
| 40 | 1569 µs | 778 µs | 0.47 | 25 / 0.13 ms | 38.7 / 1.7 MB |

With eight worlds on eight threads the ratio is 1.83, 1.25, 1.36, 1.22, 0.99, 0.72 and 0.43. The objects come from one map of the real desk (18 objects); 20 and 40 repeat them beside it.

### Linking from Rust

`pamcpu` is a static library with the CPU code only (`host.cpp`, `plan.cpp`, `sim.cpp`, `decomp.cpp`: planner, world and convex decomposition C ABI, no CUDA); MuJoCo stays a shared library.
`pam-arm` links it this way: `arm/build.rs` compiles these files and `liquid.cpp` with the `cc` crate (`-O3 -mavx -ffp-contract=off` on x86-64 Linux: vectorized, with the same order of operations and so the same bits) and links MuJoCo from `PAM_MUJOCO` (default `%USERPROFILE%\mujoco-4.0.1` on Windows, `~/skillarm/third_party/mujoco` on Linux); `arm/src/phys.rs` is the safe wrapper ([docs/sim.md](../docs/sim.md#physics)).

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

## Convex decomposition (C ABI)

Header `include/pamphys/decomp.h` (`src/decomp.cpp`, part of `pamcpu`): splits a concave triangle mesh (cup, bowl, handle) into convex pieces that a scene puts on one body as several `mesh` geoms, the way MuJoCo models concave objects (as MuJoCo Menagerie and robosuite do for mugs). Contacts then go through the engine's convex-mesh path as they are, on the CPU and in the GPU batch.

```c
pp_pieces* p = pp_decompose(tris, ntri, 0.002 /* voxel m, 0 = auto */, 0.004 /* allowed concavity m */, 64 /* max pieces */);
for (int i = 0; i < pp_pieces_count(p); i++) {
  int n = pp_pieces_get(p, i, pts /* xyz × cap */, cap, &weight /* voxels in the piece */);
}
pp_pieces_free(p);
```

- Solid: voxels touched by a triangle (triangle–box separating axes) are surface; a flood fill from a two-voxel margin marks the outside; the rest is material, so an open top or a handle hole stays outside.
- Concavity of a piece: the deepest empty voxel (distance to the nearest material voxel) inside the hull of its voxel centres (support planes in 66 directions); up to 1.5 voxels counts as the voxel staircase.
- Split: the most concave piece is cut by the axis-aligned plane (15 positions per axis) whose larger side concavity is smallest, and each side is split into connected parts, up to 4× the piece limit. Merge: adjacent pieces are joined, least concave pair first, while the joined piece stays within the allowance or there are more pieces than the limit.
- Points of a piece: the mesh triangles clipped to its surface voxels plus the corners of its inside voxels, reduced to the support points in 102 directions. MuJoCo builds the hull.
- PAM (`arm/src/phys.rs`): voxel 2 mm (or the long side / 128), allowance 4 mm, at most 64 pieces, in the mesh's own frame before placement; cached in `data/hull/<hash>.bin` (hash of the mesh and the settings). `arm/scenes/pick.txt`: crayon box 2 pieces, cereal box 9, triceratops 11, tape roll 8, blue mug 43; the five take 2.4 s on first use.

Check on that scene (`pp_check`, arm + desk + the five objects, rim grasp of the mug and lift, objects dropped from 2 mm, 3700 steps, GPU state re-seeded at each of 8 checkpoints) and speed (`pp_bench`, 1000 steps, ported engine, GPU shared with another job):

| | value |
|---|---|
| CPU vs `mj_step`, all arrays | 0 differences |
| GPU FP32 contact count = MuJoCo | 7 of 8 checkpoints (one extra contact while the jaws open) |
| GPU FP32 max qpos error per segment | 1.6e-4, 3.3e-3 in the segment with the extra contact |
| MuJoCo C / engine CPU | 40.4 / 47.0 µs per step |
| GPU batch, 1 / 64 / 2048 worlds | 2.88 / 9.07 / 9.94 ms per step (2048 worlds: 4.9 µs per world-step) |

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
