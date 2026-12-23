# Learned skills (`rl/`)

`rl/` holds one weight file per skill. They were trained with PPO in a GPU port of the MuJoCo engine, on object meshes taken from maps of this system. No camera picture goes into a policy: it sees joint angles and the map's object meshes.

| File | Skill | Success, objects it was trained on | Success, objects it had not seen |
|---|---|---|---|
| `focus.bin` | turn the wrist camera to an object and stop with it in the middle of the picture | 82.9 % | 77.6 % |
| `pick.bin` | grasp an object and lift it 5 cm | not measured | 88.2 % |
| `place.bin` | pick an object up and set it down on another one | 72.5 % | 57.6 % |

All numbers are from simulation (about 6,000 episodes on training objects, 800 to 1,024 on 15 or more unseen ones), with the object's present pose known at every step. On the real arm the map does not change during a grasp, and it can be off. `pick.bin` was trained for that; on the same unseen objects, with the map frozen until the object is held:

| Map error of the object's place | 0 cm | 1 cm | 3 cm | 5 cm |
|---|---|---|---|---|
| `pick.bin` | 81.5 % | 79.8 % | 69.6 % | 49.0 % |

On the real arm `focus` has run (2026-12-23): 9 of the 12 things on the desk reached in 1.2 to 3.0 s, 5 to 23 px from the middle, at 50 Hz (two were out of reach, one lay under a cable). `pam-arm look` does the same without a policy, faster and nearer to the middle (1.5 s and 33 px against 2.2 s and 60 px on six objects). `pick` and `place` have not run on the real arm yet, and no command uses them. `place.bin` was not trained for a frozen map: 28 % with it.

## File format

Little endian, no padding:

`focus.bin` and `place.bin`:

1. `i32 × 4`: `0x4b534544`, inputs D, number of policy weights, number of value weights
2. `f32 × D` mean and `f32 × D` standard deviation of the inputs. The network gets `clamp((x − mean) / sd, −6, 6)`
3. `f32 × 6`: log standard deviation of the actions (only for training)
4. policy weights, then value weights (`f32`). Dense layers first, each stored column by column as outputs × (inputs + 1), the last input being the constant 1; ELU between layers. After them the point encoder 7 → 48 → 64

`pick.bin` differs in the head and in how it takes mesh points:

1. `i32 × 5`: `0x324b5344`, inputs 78, inputs only the value network sees 36, number of policy weights, number of value weights
2. mean and standard deviation of the 78 inputs, then of the 36; the network gets the first two
3. `f32 × 6`, policy weights and value weights as above. The point encoder is 10 → 48 → 64

| | D | Dense layers |
|---|---|---|
| focus | 50 | 50 → 128 → 128 → 64 → 6 (the point encoder is stored but unused) |
| place | 613 | 613 + 3 × 64 encoder features → 512 → 256 → 128 → 6 |
| pick | 78 | 78 + 5 × 64 encoder features → 512 → 256 → 128 → 6 |

The six outputs are clamped to ±1, scaled by 0.05 rad (wrist roll and gripper 0.08) and added to the joint goals at 50 Hz. A goal stays within 0.2 rad of the measured joint.

## Inputs of `focus`

Lengths in metres, camera frame x right, y up, z forward, every value clamped to ±5.

| Index | Value |
|---|---|
| 0–5 | joint angles (rad) |
| 6–11 | (goal − angle) × 5 |
| 12–17 | joint speeds × 0.2 |
| 18–19 | object centre in the picture, ±1 at the edge |
| 20 | (depth − wanted depth) × 10; wanted = radius / 0.33 within 0.17–0.32 |
| 21–22 | inside the picture (0/1), share of its surface points in view |
| 23–25 | object centre in the camera frame × 5 |
| 26–30 | wanted depth × 5, radius × 10, half height × 10, (x − 0.2) × 5, y × 5 |
| 31–34 | viewing direction, camera height over the desk × 5 |
| 35–49 | the three nearest objects within 30 cm: centre in the camera frame × 5, radius × 10, half height × 10 |

## Inputs of `pick`

`arm/src/rlgrasp.rs` on the branch `rl-grasp` computes them and is tested against the simulator. Gripper frame = the `gripper` body; the tip is the point between the finger tips.

| Index | Value |
|---|---|
| 0–23 | joint angles, (goal − angle) × 5, joint speeds × 0.2, last action |
| 24–38 | tip place over the desk × 5, gripper x and z axes, opening × 10, moving finger in the gripper frame × 10, height of both fingers × 10 |
| 39–43 | likeness of the command to "pick" and to "place", softmax of the two, object held (0/1) |
| 44–52 | target: likeness × 10, centre in the gripper frame × 8, its distances, place in the arm frame × 5 |
| 53–65 | place to put it (zeros when picking) |
| 66–77 | the three nearest other objects within 35 cm: likeness × 10, centre in the gripper frame × 8 |

Mesh points, nine values each (place × 10 and normal in the gripper frame, thickness there, room between the fingers, how well it can be gripped), in five sets: 32 over the target, 24 at its thin parts, the 32 nearest to the tip, 16 on the place to put it, 8 on each near object. Until the object is held, its pose is the one in the map; from then on it moves with the gripper.

## Switching a skill on and off

```
pam-arm rl on focus <O<id> | name | x y> [--mem DIR] [--arm URL] [--weights FILE] [--secs S] [--go]
pam-arm rl off
pam-arm rl status
```

`rl on` first runs the policy on the arm model with the current map and checks the path with the planner. Without `--go` it only prints the result. With `--go` it lifts the arm to a free pose if needed, then runs the policy at 50 Hz until the object is in the middle of the picture, the time is over or `rl off` is called. `pick` and `place` cannot be switched on yet: their grasp inputs are not built from the map.

The motion goes through the servo server's stream request (`{"stream": true}`, then one `{"goal": [6 ticks]}` per step, `{"end": true}` to finish), so the servo server has to run this version. The stream stops after 0.3 s without a goal, on a lost connection (on the twin the arm stood still 0.14 s later) and on the same collision limit as other motions, and a goal may move at most 60 ticks.

On the twin arm `rl on focus --go` reached the object in 7 of 8, 6 of 8 and 4 of 8 tries in three scenes; in a fourth it refused every start because the resting gripper touches a mug.
