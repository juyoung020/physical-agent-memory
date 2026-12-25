# Learned skills (`rl/`)

`rl/` holds one weight file per skill. They were trained with PPO in a GPU port of the MuJoCo engine, on object meshes taken from maps of this system. No camera picture goes into a policy: it sees joint angles and the map's object meshes.

| File | Skill |
|---|---|
| `focus.bin` | turn the wrist camera to an object and stop with it in the middle of the picture |
| `pick.bin` | grasp an object and lift it 5 cm |
| `place.bin` | pick an object up and set it down on another one |

All success rates are from simulation. `focus.bin` reaches 82.9 % of the objects it was trained on and 77.6 % of others, with the object's present pose known at every step.

`pick.bin` and `place.bin` were trained for what differs on the real arm: the map does not change until the object is held, it can be off, and the joints answer late and slowly (a response fitted to motions recorded on the real arm, varied from episode to episode).

The jaws are empty when they stop less than 12 ticks from the fully closed goal (1333): on the recordings of the real arm an empty close ends 6 to 11 ticks from its goal, a grasp 13 or more. When they stay shut on nothing for 0.16 s, or close below 1400 ticks and open again without having held anything, `rl on pick` ends that try. All four recorded misses on the real arm end this way by 1.6 s; both recorded successes do not. The policy knows the object only from the place it had when the policy was turned on, so the arm looks at the object again before the next try, 3 tries in all (`--tries`).

`pick.bin` (sha256 fd78cfb0e042) learned with the catch rule of the servo server and the speed limits of the real joints:

| `pick.bin` | |
|---|---|
| `rl bench`, 70 scenes × 6 places (13 objects, three rings) | 299 of 420 |
| of these, computer mouse · toy car · teapot and tall cereal box | 18 of 24 · 15 of 24 · 0 of 48 |
| `rl bench --place`, put on a flat box, 62 scenes × 4 places | 153 of 248 |
| real arm, roll of white tape on the wooden desk, held for 5 s (2026-12-24) | 5 of 5 |
| real arm, the same roll picked and put back four times in a row, the map following (2026-12-25) | 4 of 4, in 1.3 s each |

How much a wrong map costs it, in the training simulation (2026-12-24, scenes with several objects it had not seen; one grasp, held for 5 s):

| Map | lifted |
|---|---|
| right | 79.2 % |
| place 1 cm off, meshes 3 mm too thick | 77.1 % |
| place 3 cm off | 56.2 % |

When the map takes two touching objects for one, it lifts 25.3 % (measured on other scenes, so it does not compare with the table).

`place.bin` was trained to take over from a pick policy: 60 % of its episodes start at a moment when an earlier `pick.bin` had just lifted the object and the arm stands still for up to 0.75 s. Opening the jaws while the object is still high over the other one costs reward. On 15 objects neither had seen, both together pick an object up and leave it at rest on another one in 45.7 % of 4,000 episodes with the map right, and in 43.8 % with the map 1 cm off and meshes drawn 3 mm too thick on each side; at 3 cm with the same thick meshes 22.1 % of 800. `place.bin` alone, picking the object up by itself, reaches 31.8, 29.0 and 13.4 % (800 episodes each).

It can still let go too high. In a simulated copy of a real desk (roll of tape onto a book, toothpaste beside it) half of 512 releases are at the height of the book or lower, but when `rl on` rehearses on the map of that same desk the jaws open 38 mm above it. With three other things around at random places it is 4 to 17 mm. Why the two differ is not known.

On the real arm (2026-12-23 to 25):

- **`focus`** reached 9 of the 12 things on the desk in 1.2 to 3.0 s, 5 to 23 px from the middle, at 50 Hz (two were out of reach, one lay under a cable). `pam-arm look` does the same without a policy, faster and nearer to the middle (1.5 s and 33 px against 2.2 s and 60 px on six objects).
- **`pick`** lifted the roll of white tape in the tries of the table above, at 274 to 311 mm from the base. The arm keeps the object afterwards: the roll stayed in the jaws for 295 s, until it was put back, without a joint or the gripper moving by a tick (gripper 1368, its load 128). The highest joint load was 460.
- **`place`** set the roll (91 mm wide) on a book the arm had mapped itself (18.9 × 18.3 cm, 2.7 cm high) in one try: 1.5 s to pick and 1.4 s to place, the roll standing 37 mm from the middle of the book. In another try the map had only the edge strip of the book (5 cm wide), narrower than what the policy was trained for, and the roll came to rest on the desk beside it, which `look --on` reported.

What makes a pick fail on the real arm is mostly the map: a roll that a try the day before had pushed 4 to 6 cm was missed, and the simulation misses in the same way when it repeats the joint angles read from the real arm; with the roll within 2 cm of the map's place the jaws catch it. A roll on a white book that the map had mixed with it was closed on nothing, and a cable that was not in the map was bitten.

The real joints do not move for 60 to 80 ms after a goal and stop 4 to 15 ticks short of a 60 tick step; the gripper closes at about 550 ticks/s and opens at 900. The rehearsal of `rl on` moves its joints by a servo model fitted to these measurements (`SERVO` in `arm/src/rl.rs`).

## File format

Little endian, no padding:

`focus.bin`:

1. `i32 × 4`: `0x4b534544`, inputs D, number of policy weights, number of value weights
2. `f32 × D` mean and `f32 × D` standard deviation of the inputs. The network gets `clamp((x − mean) / sd, −6, 6)`
3. `f32 × 6`: log standard deviation of the actions (only for training)
4. policy weights, then value weights (`f32`). Dense layers first, each stored column by column as outputs × (inputs + 1), the last input being the constant 1; ELU between layers. After them the point encoder 7 → 48 → 64

`pick.bin` and `place.bin` differ in the head and in how they take mesh points:

1. `i32 × 5`: `0x324b5344`, inputs 78, inputs only the value network sees 36, number of policy weights, number of value weights
2. mean and standard deviation of the 78 inputs, then of the 36; the network gets the first two
3. `f32 × 6`, policy weights and value weights as above. The point encoder is 10 → 48 → 64

| | D | Dense layers |
|---|---|---|
| focus | 50 | 50 → 128 → 128 → 64 → 6 (the point encoder is stored but unused) |
| pick, place | 78 | 78 + 5 × 64 encoder features → 512 → 256 → 128 → 6 |

The six outputs are clamped to ±1, scaled by 0.05 rad (wrist roll and gripper 0.08) and added to the joint goals at 50 Hz. A goal stays within 0.2 rad of the measured joint. The wrist roll goal also stays within −1.60 to 1.46 rad (`kin::ROLL`), clear of the camera cable. An upper end of 1.92 left the success of the pick policy at 42 % on 64 objects it had not seen (1,536 simulated episodes); with 1.46 it was 42.3 % against 42.2 %.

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

## Inputs of `pick` and `place`

`arm/src/rlgrasp.rs` computes them and is tested against the simulator. Gripper frame = the `gripper` body; the tip is the point between the finger tips.

| Index | Value |
|---|---|
| 0–23 | joint angles, (goal − angle) × 5, joint speeds × 0.2, last action |
| 24–38 | tip place over the desk × 5, gripper x and z axes, opening × 10, moving finger in the gripper frame × 10, height of both fingers × 10 |
| 39–43 | likeness of the command to "pick" and to "place", softmax of the two, object held (0/1) |
| 44–52 | target: likeness × 10, centre in the gripper frame × 8, its distances, place in the arm frame × 5 |
| 53–65 | place to put it (zeros when picking) |
| 66–77 | the three nearest other objects within 35 cm: likeness × 10, centre in the gripper frame × 8 |

Mesh points, nine values each (place × 10 and normal in the gripper frame, thickness there, room between the fingers, how well it can be gripped), in five sets: 32 over the target, 24 at its thin parts, the 32 nearest to the tip, 16 on the place to put it, 8 on each near object. Until the object is held, its pose is the one in the map; from then on it moves with the gripper.

## Measuring a policy and its rules

```
pam-arm rl bench <scene.txt | map folder> … [--weights FILE] … [--near N] [--place] [--secs S] [--out FILE.jsonl]
pam-arm rl bench <map folder> … --move [--out FILE.jsonl]
```

Runs the pick policy, the motion code of the servo server and the physics of `pam-arm twin` in step on a virtual clock (`arm/src/rlbench.rs`): one pick takes about 0.15 s of CPU time, spread over all threads, instead of 25 s of waiting for each on the twin server. What is the same for every run of a scene is built once and shared by the runs: the physics model with the objects settled, and for each policy the rehearsal and the checked way up. No rule stops anything there. Each is only noted, and after the pick the object has to hang 25 mm up for one more second. The answer counts for every rule how often it said no and how often the object was lifted all the same, so a rule that refuses what works shows itself. When a scene cannot be opened the answer is `ok: false` with the number of missing runs in `why`. A path that is neither a scene nor a map folder, an unknown option or two weights files of one name are refused; maps without anything to grasp are listed in `nothing_to_grasp`. `--near N` adds N runs per scene with the object 5 mm and up to 5° off its place on the map. `--place` goes on with `place.bin` and puts the first object of the scene on the second; `lifted` then counts the objects that lie on it, let go, with their middle within 45 mm of its middle.

2026-12-24, 70 scenes with 6 places each, 420 picks per policy:

| rule | said no | lifted all the same | what the rule does |
|---|---|---|---|
| the rehearsal without physics did not hold the object | 174 | 65 | never refuses |
| a joint pushes for 0.2 s and does not move | 44 | 29 | waits 2 s: said no 8 times, 1 lifted |
| on the way up the moving jaw's pad touches the target | 108 | 81 | goes up another way, or brushes past |
| on the way up the hand or the camera touches the target | 54 | 1 | refuses |
| the jaws closed on nothing | 300 | 8 | stops |

Moving every object by 0.001 to 0.003 mm turns 7 to 17 of the 420 picks around (293 to 299 lifted), and so does Linux against Windows (17: 299 against 300): they are the objects the policy only just lifts. A difference of ten picks or less between two policies says nothing; use a larger `--near`.

How far away and how far to the side the policies work, 30 picks (24 for `--place`) per object and distance, a tape roll, a ring and a block:

| distance from the base | 12 cm | 14 cm | 20 cm | 28 cm | 34 cm | 38 cm | 40 cm | 42 cm |
|---|---|---|---|---|---|---|---|---|
| lifted, tape · ring · block | 11 · 12 · 22 | 13 · 20 · 24 | 29 · 30 · 28 | 30 · 30 · 24 | 30 · 30 · 24 | 30 · 28 · 15 | 28 · 16 · 6 | 22 · 2 · 0 |

To the side it stays the same up to 90° (108 of 108) and halves at 105°. A box to put the object on may be 14 to 42 cm away and up to 95° to the side. Outside 12 to 42 cm and 95° `rl on pick` first tries the pick in the physics (below), and beyond 47 cm it refuses; the box for `place` has to be within 42 cm and 100°.

The table adds three policies up, the 2 s row two of them. The same scenes on the twin server, without the changed places, end the same way in 141 of 166 runs.

With the servo model as it is since 2026-12-25 `pick.bin` lifts 294 of the 420 (median 1.46 s), and 784 of 1120 with 16 places per scene; `--place` sets down 179 of 248.

### Real desks: what is refused and what would work

A map folder (one with a `view.json`) instead of a scene file: the meshes of the map are the physics, and every object with a mesh, narrower than 60 mm, taller than 12 mm and 10 to 45 cm away is one scene. Objects drawn into each other on the map are cut apart first, and one that lies more than half inside the target is left out; otherwise the physics drags both along as one. `refused` in the answer counts for every reason before the start how often `rl on` says no, and how often the pick then works all the same without moving anything else by more than 10 mm (`but_worked`). `--move` does the same for `pam-arm move`, to two free places per object; of a refused move it runs the plan with the least contact.

`rl on pick`, 34 saved maps of the real desk (2026-12-22 to 25), 169 objects, `--near 3` (676 runs):

| `rl on pick` says no because | said no | but worked |
|---|---|---|
| the hand comes to another object in the rehearsal | 368 | 3 |
| a finger pad would hit another object | 104 | 3 |
| the wrist camera would hit another object | 8 | 0 |
| a finger pad would hit the desk | 12 | 0 |
| outside 12 to 42 cm or 95° | 8 | 0 |
| all | 500 | 6 |

Of what `rl on pick` accepts, 92 of 176 work.

`move`, 13 of these maps, 101 moves:

| `move` | |
|---|---|
| refused for a contact | 38 |
| of these the least touching plan worked | 0 |
| planned | 45 |
| of these worked | 21 |
| no grasp reaches both places (not tried) | 18 |

What touches on the arm model alone often does not in the physics: objects on the map are larger than they are and overlap, and the model has nothing that stops the arm. So neither tool takes the model's word for a contact while the policy or the grasp is at work. `rl on pick` runs the pick from where the arm stands four times in the physics, the object 5 mm off its place to four sides, and goes on when three lift it without moving anything else (`physics` in the answer; the objects it came to in those runs do not stop it on the way). `move` does so with six different plans once every plan has failed the check. In these runs the wrist camera may touch nothing but the target, and nothing may touch an object that stands more than 15 cm over the desk (a monitor, a lamp), moved or not. A contact on the way up, before the policy, still refuses.

The desk rule (a finger pad more than 10 mm inside the desk on the arm model) said no to one object of these maps, a cable that the policy does not lift in the physics either. The bottom of a map mesh 20 to 40 cm away is 5 to 6 mm above the desk (median; more than 10 mm for a quarter of the objects). That does not trigger the rule: the target itself may be touched, and a mesh that floats keeps the hand higher. The physics has one flat desk, so a desk that is lower far away is not in these numbers.

The ten real picks of the white tape in the night of 2026-12-24, each with the roll alone at the place and in the shape of its map, six tries per map (`--near 5`), real arm and twin both with the acceleration of that night:

| weights | real arm | twin | real arm, seconds | twin, seconds, same maps |
|---|---|---|---|---|
| `pick.bin` | 5 of 5 | 59 of 60 | 1.74 to 1.90 | 1.82 to 2.02 |
| `pick3` (not in the repository) | 4 of 5 | 56 of 60 | 1.54 to 1.66 | 1.44 to 1.60 |

The one real miss of `pick3` is not among the five of the twin. With the acceleration used since 2026-12-25 the twin lifts 60 and 59 of 60, in 1.34 to 2.42 s and 1.08 to 1.18 s.

### The way `pam-arm seq` chooses

```
pam-arm rl bench <scene.txt | map folder> … --choose [--near N] [--wide MM] [--then "place 220 60"] [--out FILE.jsonl]
```

Chooses the grasp of the first object as `pick` in [`pam-arm seq`](agent-cli.md#several-things-in-a-row) does (`arm/src/choose.rs`), then lifts and swings it that way and with the policy alone in N other worlds: place up to 8 mm and 5° off, mass × 0.5 to 2, friction × 0.6 to 1.2, gripper force × 0.7 to 1, servos 20 % and joint zeros 0.5° off. With `--then` a place step follows, and a try counts when the object ends up standing at its goal.

A map folder gives one choice for every object of the map that could be picked.

2026-12-25, 70 scenes with one object each, 6 worlds each: the policy alone lifts 264 of 420, the chosen way 310 in each of three runs.

| object | policy | chosen |
|---|---|---|
| toy car | 9 of 24 | 23 |
| fruit basket | 6 of 24 | 9 |
| toy dinosaur | 19 of 24 | 24 |
| box of crayons | 15 of 24 | 18 |
| mugs | 43 of 48 | 46 |
| rings with walls of 2 to 4 mm | 106 of 108 | 106 |
| tape, bowl | 42 of 48 | 48 |
| computer mouse | 13 of 24 | 20 |
| shoe | 9 of 24 | 14 |
| pencil case | 2 of 24 | 2 |
| teapot, tall cereal box | 0 of 48 | 0 |

Time until the answer, eight threads of a Ryzen 5 5600X:

| | median | 90 % | slowest |
|---|---|---|---|
| 70 scenes with one object | 0.31 s | 0.73 s | 1.6 s |
| 38 objects on seven maps of the real desk, 5 to 12 objects in the world | 0.70 s | 1.4 s | 1.6 s |

A try is 1500 to 2600 physics steps of 30 µs (one object) to 140 µs (twelve). The six worlds are built once and every try starts from a copy. The slowest scenes are the ones where most computed grasps would hit the object on the way and many paths have to be checked.

The gap between the jaws depends on how high the object reaches between them: at their narrowest place, 7 cm above the tips, they open 68 mm, but for something 15 mm high 74 mm, for 25 mm 83 mm and for 40 mm 97 mm. Computed grasps use the gap for the height of the object. The gripper angle this takes is at most 1.3 rad of its 2.0.

The physics that chooses is also the one that judges here; on the real arm the choice has not been tried.

## Switching a skill on and off

```
pam-arm rl on focus|pick <O<id> | name | x y> [--mem DIR] [--arm URL] [--weights FILE] [--secs S] [--tries N] [--obs FILE] [--go]
pam-arm rl on place <O<id> | name | x y> --on <O<id> | name> [same options]
pam-arm rl off
pam-arm rl back
pam-arm rl status
```

After a pick nothing watches the jaws; `rl status` asks the servo server and answers `holding`: true while the jaws are blocked by something and are open further than an empty close.

`rl back` puts the object that the last `pick` holds down where it was grasped: the recorded way back, open, up. It refuses when the last run was not a pick that holds something or when the arm has moved since. The object does not end where it stood before the pick: the policy pushes it 10 to 15 mm outward before it bites (roll of tape, real arm, 54 mm in four rounds). On the real arm: 3 of 3 with the roll of tape.

`rl on` first runs the policy on the arm model with the current map and checks the path with the planner. Without `--go` it only prints the result. With `--go` it lifts the arm to a free pose if needed, then runs the policy at 50 Hz until the skill is done (`focus`: the object is in the middle of the picture; `pick`: it is held 5 cm over the desk for 0.3 s), the time is over or `rl off` is called.

`rl on place` picks the object with `pick.bin` and sets it down on the object given by `--on` with `place.bin`. `pick` ends as usual, with the arm standing still and the object held. From there the second policy is run on the arm model and its path is checked, then it takes over in a new stream. When that check fails the object goes back to where it was grasped, as with `rl back`. The policy is done when the object was let go within 45 mm of the middle of the other one and the finger tips have been 3 cm away from it for 0.3 s. That says where it let go, not where the object came to rest: `pam-arm look <object> --on <other> --go` answers that. The check does not see the held object itself. An object to put it on that stands nearer than 12 cm or farther than 42 cm from the base, or more than 100° to the side, is refused before the pick.

`pick.bin` then `place.bin` in simulation, share of the episodes that end with the object at rest on the other one, by the object under it (map 1 cm off, meshes 3 mm too thick, only episodes in which the pick held the object; 4,000 episodes in all):

| Height | 2–4 cm | 4–6 cm | 6–9 cm |
|---|---|---|---|
| | 67 % | 47 % | 34 % |

| Radius | 5.5–7 cm | 7–9 cm | over 9 cm |
|---|---|---|---|
| | 20 % | 42 % | 65 % |

The distance from the base makes no clear difference (51 to 59 %). So start with something wide and low.

On the twin arm, 22 pairs in three scenes, one try each, mostly small and tall things to put it on (mugs, toys, boxes). Judged by the twin's own object poses:

| Picked | Policy says placed | Still on it afterwards |
|---|---|---|
| 10 | 7 | 3 |

While placing, the object counts as held until the measured gripper has opened by 8 ticks. The servo server reports it as free as soon as the goal opens, 0.1 s before the jaws do, and the hand comes down 3 cm in that time.

The place of the object in the hand comes from the map and from the pose of the hand when the jaws closed on it: the first step from which the gripper stayed within 7 ticks. The catch is reported two or three steps later, when the hand is already 8 to 12 mm higher (three lifts of the roll of tape on the real arm). In simulation `place.bin` does as well with this place 10 mm off along each axis, or turned by 45°, as with the exact one.

`pick` starts from the pose it was trained from and refuses an object without a mesh or farther than 47 cm from the base. It also stops when the arm comes to another object (except one that the physics saw it pass without moving it), and when a joint pushes at its limit for 2 s without moving. Its goals stay within 0.17 rad of the joints, not the 0.2 of the training: at 0.2 a joint gives 955 of 1000 and the servo server takes that for a collision after 0.2 s. It counts as done only while the jaws stand still, and as lost when they close 100 ticks further than where they first held, so an object that slides out is not reported as picked. The answer has `hold`, `grip_ticks` and the highest load of each joint, `max_load`.

The motion goes through the servo server's stream request (`{"stream": true}`, then one `{"goal": [6 ticks]}` per step, `{"end": true}` to finish). The stream stops after 0.3 s without a goal, on a lost connection (on the twin the arm stood still 0.14 s later) and on the same collision limit as other motions, and a goal may move at most 60 ticks.

On the twin arm `rl on focus --go` reached the object in 7 of 8, 6 of 8 and 4 of 8 tries in three scenes; in a fourth it refused every start because the resting gripper touches a mug.

The check on the arm model has no contact forces. For `pick` it lets the jaws push the object along until both touch it, and from then on counts it as held until the policy opens. It does not see an object slip or tip over, so a pick that passes can still miss.

`rl on pick` on the twin arm (map = the scene's true objects), judged by the twin's own object poses. Sixteen objects, one try each: ten in five scenes, and six tape rolls scanned on the real desk (80 to 86 mm across, 56 to 72 mm high).

10 of 16 were lifted, in 1.5 to 2.3 s. Each object was tried once, so one or two objects more or less mean nothing. Not lifted: in four the jaws closed on nothing (one of them a scanned roll that is lifted when the joints follow at once), one was not reached within 6 s, and one scanned roll was refused by the check before the start.
