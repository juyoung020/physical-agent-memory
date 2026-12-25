# pam-physics

C++ libraries around MuJoCo 4.0.1 for the SO-101 digital twin, with a C ABI:

- **World simulation** (`src/sim.cpp`): one scene stepped by MuJoCo's `mj_step`. Everything in `pam-arm` that needs physics uses this.
- **Path checks** (`src/sweep.cpp`): how close the arm comes to the desk and the objects along joint paths.
- **Water particles** (`src/liquid.cpp`) and **convex decomposition** (`src/decomp.cpp`).

`pam-arm` compiles these files itself (`arm/build.rs`). `CMakeLists.txt` is for other programs and for the check tool.

## Build

```
cmake -B ../target/physics -S .
cmake --build ../target/physics -j
```

MuJoCo is the official 4.0.1 release unpacked to `~/mujoco-4.0.1` (Windows: `%USERPROFILE%\mujoco-4.0.1`; `mujoco.dll` is copied next to the executable), or pass `-DMUJOCO_DIR=...`. The result is the static library `pamcpu`, the shared library `pamphys` and `pp_world_guard`.

## Path checks (C ABI)

Header `include/pamphys/sweep.h` (every field is described there). `pam-arm move`, `seq` and `rl on` check their paths with it (`arm/src/moveto/pp.rs`, [docs/real-arm.md](../docs/real-arm.md#move-an-object)).

- Setup: `pp_planner_create(<MJCF or .mjb>, threads, …)`, `pp_planner_set_desk_z`, objects as convex pieces with a pose (`pp_scene_add_convex`, `pp_scene_set_pose`). `pp_model_save` writes the robot model with only its collision hulls as `.mjb`, which opens faster. Units m and rad, robot base frame; one planner per calling thread.
- `pp_sweep(p, paths, n, out)` checks `n` joint paths in parallel: 29 points per segment, conservative advancement (points that come sooner than the arm could close the last measured gap are skipped). Per segment a path can name two objects to leave out, how deep the jaw pads may go into the desk, and the object the gripper carries. The result is `PP_OK` or `PP_COLLISION` with the smallest clearance, what it is to, the arm part and the segment.
- `pp_place_blocked(p, object, pos, quat)` tells which object a placed object would overlap.
- The poses of the arm come from `mj_kinematics`, one `mjData` per thread. The distance between two convex pieces is a GJK in `src/sweep.cpp`: `mj_geomDistance` measures only between geoms of one compiled model, and the objects are new with every map. Compiling the arm and the objects into a model takes 29 ms (24 ms of it the arm's meshes), opening the arm alone 5 ms. On 76 067 pairs from maps of the real desk both functions agree on what touches, and the distances differ by at most 4e-6 mm. `pp_world_guard` compares them on random shapes.

One path on a map of the real desk (14.5 objects on average) takes 0.83 ms on one thread of a Ryzen 5 5600X. A pair of pieces that turns out to be farther apart than the nearest one so far is dropped before its distance is exact.

## World simulation (C ABI)

Header `include/pamphys/sim.h`: one MJCF scene stepped by MuJoCo `mj_step` (FP64). Part of both libraries.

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
- `pp_world_guard` checks that the state and the contacts are bit-identical to a plain `mj_step` loop, the memory growth, the NaN report and eight threads with different frictionloss.

### Linking from Rust

`pamcpu` is a static library; MuJoCo stays a shared library.
`arm/build.rs` compiles the same files with the `cc` crate (`-O3 -mavx -ffp-contract=off` on x86-64 Linux: vectorized, with the same order of operations and so the same bits) and links MuJoCo from `PAM_MUJOCO`, `models/mujoco-4.0.1` or the home folder ([docs/setup.md](../docs/setup.md)); `arm/src/phys.rs` is the safe wrapper ([docs/sim.md](../docs/sim.md#physics)).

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
- Declare the functions of `sim.h` / `sweep.h` in an `extern "C"` block (opaque `pp_world` / `pp_planner` pointers, `f64` arrays).

## Water particles (C ABI)

Header `include/pamphys/liquid.h`, source `src/liquid.cpp` (part of `pamcpu`): a few hundred small spheres stepped with position-based dynamics next to the world simulation. Each step applies gravity, predicts positions, then three passes push overlapping spheres apart and push spheres out of every object and the desk; velocity is the position change over the step, with a light neighbour-velocity average (viscosity) so a pour stays a stream.

- `pp_liquid_new(r, desk_z, desk[4], floor_z)`, `pp_liquid_add_body(tris, ntri)` per object (the object's true triangle mesh in its own frame: a cup keeps its inside, wall and opening), `pp_liquid_step(n, st, tf, dt)` with the state `st` (position and velocity per sphere) and every object's pose `tf` (rotation row-major + translation), `pp_liquid_destroy`.
- Object contact: the nearest triangle in a 4 mm cell grid of the object frame; the sphere is pushed to radius distance on the side of the face where it was in the previous step, so a thin wall (3–5 mm) holds even when a sphere crosses its surface within one step. Off the desk rectangle spheres fall to `floor_z`.
- One-way: objects move the water, the water does not push objects. The model is read-only after it is built, so parallel runs share it, each with its own state.

## Convex decomposition (C ABI)

Header `include/pamphys/decomp.h` (`src/decomp.cpp`, part of `pamcpu`): splits a concave triangle mesh (cup, bowl, handle) into convex pieces that a scene puts on one body as several `mesh` geoms, the way MuJoCo models concave objects (as MuJoCo Menagerie and robosuite do for mugs).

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
