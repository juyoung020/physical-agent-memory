# Learned skills (`rl/`)

`rl/` holds one weight file per skill. They were trained with PPO in a GPU port of the MuJoCo engine, on object meshes taken from maps of this system. No camera picture goes into a policy: it sees joint angles and the map's object meshes.

| File | Skill | Success, objects it was trained on | Success, objects it had not seen |
|---|---|---|---|
| `focus.bin` | turn the wrist camera to an object and stop with it in the middle of the picture | 82.9 % | 77.6 % |
| `pick.bin` | grasp an object and lift it 5 cm | 89.0 % | 70.5 % |
| `place.bin` | pick an object up and set it down on another one | 72.5 % | 57.6 % |

All numbers are from simulation (about 6,000 episodes on training objects, 800 to 1,024 on 15 or more unseen ones). Unseen objects up to 12 cm are picked at 93 to 94 %, those over 15 cm at 34 to 38 %. On the real arm `focus` has run (2026-12-23): 9 of the 12 things on the desk reached in 1.2 to 3.0 s, 5 to 23 px from the middle, at 50 Hz (two were out of reach, one lay under a cable). `pick` and `place` have not. `pick.bin` and `place.bin` are the same network at present: the input `act` chooses (0 = pick, 1 = pick and place).

## File format

Little endian, no padding:

1. `i32 × 4`: `0x4b534544`, inputs D, number of policy weights, number of value weights
2. `f32 × D` mean and `f32 × D` standard deviation of the inputs. The network gets `clamp((x − mean) / sd, −6, 6)`
3. `f32 × 6`: log standard deviation of the actions (only for training)
4. policy weights, then value weights (`f32`). Dense layers first, each stored column by column as outputs × (inputs + 1), the last input being the constant 1; ELU between layers. After them the point encoder 7 → 48 → 64

| | D | Dense layers |
|---|---|---|
| focus | 50 | 50 → 128 → 128 → 64 → 6 (the point encoder is stored but unused) |
| pick, place | 613 | 613 + 3 × 64 encoder features → 512 → 256 → 128 → 6 |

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

## Switching a skill on and off

```
pam-arm rl on focus <O<id> | name | x y> [--mem DIR] [--arm URL] [--weights FILE] [--secs S] [--go]
pam-arm rl off
pam-arm rl status
```

`rl on` first runs the policy on the arm model with the current map and checks the path with the planner. Without `--go` it only prints the result. With `--go` it lifts the arm to a free pose if needed, then runs the policy at 50 Hz until the object is in the middle of the picture, the time is over or `rl off` is called. `pick` and `place` cannot be switched on yet: their grasp inputs are not built from the map.

The motion goes through the servo server's stream request (`{"stream": true}`, then one `{"goal": [6 ticks]}` per step, `{"end": true}` to finish), so the servo server has to run this version. The stream stops after 0.3 s without a goal, on a lost connection (on the twin the arm stood still 0.14 s later) and on the same collision limit as other motions, and a goal may move at most 60 ticks.

On the twin arm `rl on focus --go` reached the object in 7 of 8, 6 of 8 and 4 of 8 tries in three scenes; in a fourth it refused every start because the resting gripper touches a mug.
