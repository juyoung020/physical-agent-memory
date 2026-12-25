# Agent commands

JSON commands for an agent such as Claude Code: what is on the desk, and whether the arm can pick an object without touching anything. They run on the PC and leave the arm still, except these, which move the real arm unless `--arm` names the twin: `sweep --go`, `move --go`, `seq --go`, `rl on … --go`, `look --go`, `touch --go`, `rest`, `grip-cal`, `rl back`, `sysid send` ([sysid.md](sysid.md)) and `movebench` without `--dry` ([dynamic_bench.md](dynamic_bench.md)). The project skill `.claude/skills/pam-sim/SKILL.md` gives Claude Code the same loop in short.

Coordinates are the arm base frame in mm: x forward, y left, z up. The desk top is at z = −15. Angles are in degrees. Every command prints one line of JSON.

## Objects

```
pam-arm objects <memory dir | scene.txt> [--floor-z m] [--robot <MJCF>]
```

- **Memory folder** (`data/memory/<name>_model`, written by `ondevice`): the objects in `view.json` that are on the desk (not `gone`, not `carried` away by a person). Their shape comes from the vertices of the object's mesh (`objects/O<id>_mesh.ply`), or from its seen points (`objects/O<id>_points.ply`) while it has no mesh, moved back by the floor offset (`--floor-z`, default −0.015).
- **Scene file** (`arm/scenes/*.txt`): the scene's true objects, measured from their mesh vertices. Ids follow the order in the file.

Shape from points above the desk (more than 4 mm up):

- the long axis is the principal axis of the points across the desk;
- length and width are the 3–97 % spread along the two axes;
- the top is the 95th percentile of the heights.

| Field | Meaning |
|---|---|
| `center_mm` | footprint centre (x, y) |
| `size_mm` | `long`, `short`, `height` above the desk |
| `long_axis_deg` | direction of the long axis from x |
| `dist_from_base_mm` | horizontal distance from the base |
| `graspable_width` | `short` + 12 mm fits the gripper's widest opening |
| `shape_from`, `shape_points` | `mesh` or `points`, and how many of them were measured |
| `name`, `state`, `last_seen_s`, `n_obs` | from the memory |
| `moved_from_mm` | the old place (x, y) of an object a person moved and the memory found again under the same id, else `null` |

`gripper_max_open_mm` is the widest gap between the two physics pads (67.8 mm), the surfaces that touch objects; `drive` measures the same pads (`info.gripper.max_open_mm`).

## Sweep the desk (real arm)

```
pam-arm sweep [--mem <memory folder>] [--arm host:port] [--go]
```

The arm looks over the desk from five fixed places and goes back to rest with the torque off. Use it after the map was cleared, or when things were moved by hand. **Without `--go` it only checks the way for collisions** against the desk and the objects on the map (on an empty map, against the desk alone).

```
$ pam-arm sweep --go
{"ok":true,"plan_ms":55.5,"motion_s":11.4,"total_s":41.5,"clearance_mm":0.8,"closest":"desk",
 "objects":[{"object":"O0 toothpaste","place_mm":[274,-60]},{"object":"O7 tube","place_mm":[280,97]}, …]}
```

`objects` is the live map after the sweep. The arm stays at each place until the map has taken two to five photos there, so a slow or just started map makes the sweep longer, not poorer (28 s with the GPU to itself, 1.8 s a photo; this run: 42 s with another job on the GPU, 3.2 s a photo). An object is on the map only after several photos: far things such as the white tape at (341, 311) can need a second sweep. A failure has `stage`, `why` and `next`, as with `move`. The first of them looks at the desk under the resting hand, which no other place shows and where the resting camera is too near to measure depth; it takes five photos. The others cover the desk within the arm's reach from the wood in front (y −120) to the far left (y 330); what lies outside is not looked at.

## Look at one object again (real arm)

```
pam-arm look <O<id>|name|x y> [--on <O<id>|name>] [--mem <memory folder>] [--arm host:port] [--go]
```

Answers where the object is now: `place_mm`, and `moved_mm` against where the map had it before. An object already well in view is not moved to (`"moved":false`). Otherwise the arm takes the pose that needs the least motion among those that have the object above the jaws in the picture, at least 20 cm away (nearer, the depth camera measures almost nothing) and not hidden. The wrist never turns; an empty gripper opens so that it hides less. `ok` is true only when the map has seen the object again from there; otherwise `why` says that it was not seen within 12 s. Without `--go`: the pose and the collision check only. The arm stays there with its torque on; `pam-arm rest` ends it.

`--on` checks a stacked object: `on_it` is true when the map has seen it again, its centre lies within the other object and its bottom is within 15 mm of the other's top; `on` gives the distance to the edge and the height difference.

Real arm, 2026-12-23, dark room: 8 of 8 objects seen, 4 to 8 s each, of which 1 to 3 s are motion and the rest is the wait for the map's next photo.

## Move an object (real arm)

```
pam-arm move <O<id>|name|x y> --to <x mm> <y mm> [--yaw <deg>] [--grip <x mm> <y mm>] [--mem <memory folder>] [--arm host:port] [--tries n]
             [--then <object> --to <x> <y> …] [--go]
pam-arm rest [--mem <memory folder>] [--arm host:port]
pam-arm grip-cal [--mem <memory folder>] [--arm host:port]
pam-arm touch <x mm> <y mm> [--mem <memory folder>] [--arm host:port] [--go]
```

`move` takes an object of the live map to another place on the desk. **Without `--go` it only plans and checks for collisions; with `--go` the real arm moves.** `rest` and `grip-cal` always move the arm. `rest` looks at the live map first and takes the first of 17 ways home that touches nothing (the last eight rest with the arm turned aside); when all touch something it takes the usual one or the one that touches least, and says so in `touches`. `grip-cal` checks its way against the map too, and does not move when something is in it. `move`, `rest` and `grip-cal` do not start while the jaws hold an object. `--help` prints the help and an unknown option is refused, both without motion.

Needed: the live map (`pam-arm live`) for the objects, the servo server (`pam-arm servo <port>`) for `--go`, and the arm's reach clear of people. How it plans and what it checks: [real-arm.md](real-arm.md#move-an-object).

| Argument | Meaning |
|---|---|
| `O<id>`, name, or `x y` | the object: its map id, its name when only one object has it, or a place in mm (nearest object within 50 mm). The ids are those of the live map; `pam-arm move O999 --to 300 100` lists them in `why` |
| `--to x y` | where the object's centre goes, mm |
| `--yaw deg` | the direction the long side ends up in, 0 = away from the base, 90 = to the left (180° is the same). The arm takes the shorter turn, 90° at most. Without it the arm turns the object as suits it |
| `--grip x y` | hold the object within 25 mm of this place on it, mm: its end when something stands close to its middle. Without it the middle is tried first, then up to 30 mm from it along a long object |
| `--mem` | memory folder, default `data/memory/desk` |
| `--arm` | servo server, default `127.0.0.1:7755`; `127.0.0.1:17755` is the [twin arm](real-arm.md) |
| `--then` | another move, with its own object and `--to`; as many as wanted. The arm goes from one to the next without resting |
| `--tries` | how often to try each move when the jaws close on nothing, default 2: the arm looks at the spot again and grasps where the map then has the object |
| `--go` | move the arm |

**Shape.** `move` takes each object as the map's closed mesh (`objects/O<id>_mesh.ply`), never as a box and never by its name: where to grip is found on the mesh faces (a roll of tape is gripped by its rim because the mesh is hollow), and collisions are checked against the mesh split into convex pieces. An object the map has no mesh of yet (few points seen) is the convex hull of its seen points; `shape_from` says `mesh` or `points`. Old points stay on a map that has run for long: after an hour the mesh of a razor lay 20 mm beside it, and a cleared map had it within 3 mm. The hidden side of a mesh is a guess of the completion model, so a thing seen from one side only can be too thick: sweep again.

**Record.** With `--go` the folder in `dir` keeps the state and the action of every try, for learning later: `O<id>.ply` for each object (arm frame, m), `state.json` (start joints, goal, waypoints with times) and `result.json` (what happened).

The loop: plan without `--go`; when `ok` is true, run the same line with `--go`; read `map`. With an unchanged map a plan takes about 0.1 s, so trying several places costs nothing.

```
$ pam-arm move O13 --to 337 139 --go
{"ok":true,"object":"O13 tape","shape_from":"mesh","from_mm":[319,214],"to_mm":[337,139],
 "grasp":{"id":"g2","kind":"rim","tilt_deg":34.8,"turn_deg":0.0},"plan_ms":88.8,"motion_s":21.3,"total_s":23.9,
 "held":{"load":216,"tick":1359},
 "map":{"seen_at_goal":true,"object":"O13 tape","place_mm":[338,151],"off_goal_mm":12,"left_at_old_place":[]}, …}
```

(A real run of 2026-12-22, shortened; the answer is one line.)

Several moves in one call:

```
$ pam-arm move O6 --to 225 50 --then O17 --to 340 140 --then O17 --to 300 220 --go
{"ok":true,"of":3,"total_s":67.0,"tasks":[{"ok":true,"object":"O6 paper","tries":1,…},{…},{…}]}
```

While `pam-arm live` runs, the map is read from its viewer (`<memory folder>.live` holds the address), so a move sees the newest map, not the last saved one. If the map merges an object into another id between two moves, the later move goes on with the object at that place.

Each entry of `tasks` is the answer of one move. `map` is filled in at the end, for the last move of each object. A move in the middle of a chain takes about 8 s, the first and the last a few seconds more. The first that fails ends the call: the ones after it are not done, and the arm goes to rest (`arm` says so) unless the servo server stopped it. Without `--go` every move is planned against the map as it is now, so a later move can fail only because an earlier one has not cleared its way yet; with `--go` each is planned when its turn comes.

| Field | Meaning |
|---|---|
| `ok` | planned (without `--go`), or carried, set down and seen at the goal by the map (with it; in a chain only the last move of each object is looked up) |
| `plan_ms`, `motion_s` | planning time, planned duration of the motion |
| `total_s` | with `--go`: the whole call |
| `map.seen_at_goal`, `off_goal_mm` | the live map has the object within 45 mm of the goal, and how far off |
| `map.left_at_old_place` | objects with the same id or name still on the map near the old place: a leftover, or a short move whose two places overlap |
| `tip_off_mm` | with `--go`: how far the gripper tip was from the planned grasp, before and after the sag correction |
| `clearance_mm`, `closest` | smallest distance on the path and what it is to |
| `room_mm` | the room kept to the things around: 10, else 5, or 0 when no path keeps it (the map can be 10 mm off, so at 0 the arm may touch them) |
| `ignored_neighbours` | things that lie mostly under the object on the map (paper) and were not checked: the arm may push them |
| `physics` | only when every plan touched something on the map: this one was run in the physics and moved the object without pushing anything else in at least 3 of 4 tries |
| `tries` | how many grasps it took |
| `dir` | folder with the scene and the answer |

On failure `ok` is false (exit code 1), `why` says what happened and `next` what to do. `stage` says where the arm is:

| `stage` | The arm | Do |
|---|---|---|
| `find` | did not move | fix the argument, or start the server that `next` names. `no O…` lists the objects on the map: ids change when the map is cleared |
| `plan`, "none of … plans passed": … | did not move | `why` names what is in the way and on which part of the path, `physics` why the six most promising plans also fail when they are run in the physics. Another `--to`, farther from that object; or move that object first |
| `plan`, "no grasp reaches both places": … | did not move | `why` counts the grasps out of reach and the rejected ones. `too wide`: the map holds the object wider than it is, so sweep the desk again; else a goal nearer the arm |
| `grasp`, "closed on nothing" or "slipped while lifting" (after all `tries`) | is back at rest, torque off, object not moved on purpose but maybe pushed | let the camera look over the desk again, then retry. The object is usually a few mm from where the map has it |
| `check` | is back at rest | the motion ran to its end but the map does not see the object at the goal: it slipped out, or the map is late. `pam-arm sweep --go`, then look where it is |
| `approach`, `grasp`, `carry`, `home` with a stop | **stands where it stopped with the torque on, maybe holding the object** | look at the wrist picture in the viewer, then `pam-arm rest`. `rest` opens the jaws on the way, so a held object falls |

Do not repeat a failed call unchanged: except after a new look at the desk, it ends the same way.

How often it works: on 2026-12-22, 45 moves with `--go` (a tape roll and a flat soft tube): 34 carried and set down, 7 closed on nothing, 4 stopped while carrying. The tool changed during that day, so read the numbers as an order of magnitude.

`grip-cal` measures where the empty gripper stops (it drifts from day to day; `move` tells a held object from nothing by it). Run it once a day, with nothing in the jaws.

`touch` measures the height of the bare desk at one place by the joints: the closed fingertips go down onto it, press a few millimetres and come back to rest in one motion. They go up to 15 mm below the desk of the model; `touch.touched` says whether something stopped them and `touch.desk_mm` at what height (0 = the desk of the model). On the twin arm, whose desk is exactly at 0, it reads 0.7 to 2.2 mm, so compare places with each other and with the twin rather than trusting one number.

## Several things in a row

```
pam-arm seq "<step>; <step>; …" [--mem <memory folder>] [--arm host:port] [--go]
```

One call does the whole list; the agent is asked again only when a step fails. Places are millimetres from the arm's base, heights are above the desk.

| step | what the arm does |
|---|---|
| `pick <object>` | grasps it and lifts it about 5 cm, up to three tries (closed on nothing, out of time, slipped); how it grasps is chosen in the physics first, see below |
| `grab <object>` | closes the jaws on it from straight above across its short side, without the policy (a handle); when one way is blocked it tries the hand turned otherwise |
| `place <x> <y>` · `place on <object>` | puts the held object down with the middle of its bottom there, lets go and backs off |
| `place beside <object> [side]` · `place edge of <object> [side]` · `place free` | the arm picks the point from the map: next to it on the desk, on its top 20 mm inside the edge, or the nearest empty part of the desk; `side` is `left`, `right`, `near` (to the base) or `far`, without it any that works |
| `go <x> <y> <z>` · `go by <dx> <dy> <dz>` | fingertips to a point, or that far from where they are; with something in the jaws in a straight line, so it pulls |
| `push <x> <y> <z> to <x> <y> <z>` | closed fingertips push from the first point to the second |
| `press <object>` | pushes the middle of its top down and comes back up (a button) |
| `open` · `close` · `rest` | `open` after `grab` or `pick` lets go and backs off upwards; after `close` it opens at least as wide as before it, and until then the jaws keep squeezing |

```
pam-arm seq "pick O3; place on O7; pick cup; place 220 -60; rest" --go
pam-arm seq "grab drawer.handle; go by -70 0 0; open; rest" --go
```

A list that ends with an object in the jaws writes down what it holds and how (`held.json` in `data/rl`, for the twin in the folder of its port); after `rl on pick` that is taken from the record of the pick. The next list goes on from there: `place …`, `go` or `open` work at once, and `held_before` in the answer names the object. It is not believed when the servo server names another object (`hold_id`), the jaws stand more than 60 ticks from where they stood, the calibration changed, the number has another name on the map, or the map has seen the object on the desk since. When nothing is known about what the jaws hold (a servo server started again), a list starts only when it lets go first: `open`, or `go` steps and then `open`.

Before anything moves every step is checked for reach, and a `place` or `place on` whose place is taken by another object is refused before the grasp, with the nearest free place on the desk in `why` (not after a `push`, a `press` or a drag: where the other objects are is known only then). When the held object only overlaps its neighbour so much that a place within 25 mm is free, it goes there; the entry in `done` then has `asked_mm` and `put_mm`. The way of each step is checked against the map before it starts, with the held object in the jaws and moved objects at their new places (the way after a `place` also against the object just placed). An object that was placed, dragged or pushed is known at its new place, so a later step can pick it again or put something on it.

**Without `--go`** the same checks run on the map as they are now: the way of every step, the way to the pose where a pick starts, the way to rest, and for a list that begins with `pick` the choice of the grasp in the physics (`choice`, a few seconds). A step that would be refused gives `ok: false` with its number and `why`. How a picked object sits in the jaws is known only once it is held. `known_after_the_grasp` lists the steps this concerns; they are checked as if the object were held upright from straight above, and what fails only then is in `unsure`, not a refusal.

**Paper on the desk.** The map draws a sheet of paper 10 to 25 mm thick, up to 36 mm over the desk (depth is off by that much there); in truth it is under 1 mm. An object with a paper name (paper, envelope, receipt, sheet) whose top is at most 37 mm over the desk, that is at most 27 mm thick, at least 60 mm long and at least three times as long as thick does not stop the hand or what it carries, is left out of the physics, and something put on it is put at the height of the desk. An object that the map draws standing on such a sheet reaches down to the desk. A box that was read as paper (93 mm tall) and a crumpled sheet (38 mm) stay solid, and so does anything flat with another name. A thin book that the map calls paper cannot be told apart. On the twin arm, `pick`, `place` onto a 1 mm sheet that the map has 15 mm thick, `rest`, the object up to 8 mm and 5° off its place: 0 of 39 before, 30 of 39 now. Without paper, the same 38 scenes: 28 before, 30 now (once each, on a busy PC).

**Choosing the grasp.** While the arm goes to the pose where a pick starts, the learned policy and up to ten grasps computed from the object's mesh (the candidates of `pam-arm move`) are tried in the physics on the map, with everything within 60 mm of the object and of the hand's way to it. Each is tried in six worlds in which the object lies up to 8 mm and 5° off its place on the map and mass, friction and servos differ a little. When the next step is a `place`, the arm goes all the way: it lifts the object, carries it along the way that step would take at its real speed, sets it down and backs off, and the object must stand there; otherwise it swings the object to both sides. A try that moves another object more than 10 mm before the object is up does not count. The first way that works in all six worlds is used, otherwise the one that works most often, then the one that holds the object until it is over its goal most often, the policy when equal. After a miss the choice is made again at the object's new place, or without a live map with the next best way. An object outside the area the policy was trained for is grasped the computed way. In the answer `by` names the way (`policy`, `across 14°` = both sides, `rim 25°` = the wall of a cup; degrees = lean of the hand) and `choice` lists what was tried and how long it took; `worlds` has for each way how often it worked (`ok`) and held (`held`), why the others did not count (`missed`: `not lifted`, `lost on the way`, `pushed a neighbour`, `no way to the place it goes`, `does not stand there`), and the least and the greatest lift and push of a neighbour in mm. A grasp from which no way leads to the place is still tried by swinging it: when the place is blocked for every grasp, the one that holds best is used, without waiting longer. An arm that has arrived and waits goes on as soon as a way has worked in the first four worlds, or in five of six. When the PC is busy it waits up to 5 s for the choice, and up to 10 s as long as nothing tried so far works more than half the time. A `pick` that failed is in `done` too, with `ok: false`, `by`, `choice` and `tries`.

**Around other objects.** Whether the policy can be used next to other objects is decided by the tries above; a neighbour on its way alone does not rule it out. When something stands right in front of the resting jaws, they close and leave it sideways, and when the pose where a pick starts is taken by something tall, the hand waits 17 or 34° beside it. When the way to a `place` is blocked, the object is carried 30, 60 or 100 mm higher, and then with the arm folded in, 160 or 190 mm from the base, so that the wrist camera passes a tall box. After a grasp the way is checked with the object where the physics has it in the hand ("Foreseeing a fall" below), not where the map had it.

**One motion.** Hand steps that follow each other, a `rest` after them, and the way to the pose where the next `pick` starts go to the servo server as one motion, without a stop between them. The arm goes on without settling before and after the policy. After `grab` the arm waits until the jaws hold (0.3 s after contact), and only then goes on. `rest` takes the quickest of the clear ways, straight to the rest pose when nothing is in between; it prefers a way that keeps 15 mm from everything (a stretched arm sags about that much), then the one that keeps farthest from them, goes ahead when a way only grazes something (less than 8 mm deep on the map) and otherwise stays up and names the object; `pam-arm rest` goes all the same.

**Letting go after `go`.** `open` with a held object first lowers it straight down until its lowest point is 3 mm over what is under it (the desk or the top of another object), then opens. When that way is blocked or out of reach it opens where it is.

**Foreseeing a fall.** The policy pushes an object some centimetres before it closes on it, and the object turns in the jaws, so the map alone does not tell how it hangs in the hand. After a grasp the tool plays the recorded motion again in the physics with the objects of the map (`arm/src/seq/stand.rs`), at first where the map has the object and, when it is not lifted there, up to 12 mm and 5° beside it. That gives the object's place in the hand: on the twin arm its foot is 9 mm (median) from the true one, while the map alone is off by up to 99 mm. The object is then set down upright, by its real foot and as low as its lowest point allows, and the way there is run to the end in the physics first. When the object would lean more than 10°, stand at another height or end up more than 30 mm away, up to ten places around it (within 26 mm; for `beside`, `edge of` and `free` the next places of the list) are tried at once and the first where it stands is taken; when it stands nowhere the step fails with the object still in the jaws. The entry of the step in `done` has `foreseen`: `stands`, `lean_deg`, `off_mm`, `over_mm` (height of its foot over where it should be), `shoves_mm` (how far the way there pushes another object; above 15 mm the higher ways are tried and the first that pushes nothing is taken), `brisk` (carried at full pace, [pace](real-arm.md#pace)) with `slid_mm` (how far the object slides in the jaws at the slow pace and at the full one), or `asked` and `taken` when another place was chosen, and `null` when the physics could not repeat the grasp, which says nothing about how the object will stand: look at it. `shifted_in_hand_mm` of a `pick` is how far the foot is from where the map alone would have it. The arm holds still for 0.2 to 0.4 s for this, up to 1.5 s when the grasp is hard to repeat.

After letting go the hand rises until the fingertips are 35 mm over the top of the object (at least 70 mm), and only then turns away.

**Failures.** The answer has `step`, `did`, `why` and `holding`, and the arm stays where it is with the torque on. What went wrong inside a motion (an object that slipped out before it was put down) is found when the motion ends: the arm is then at rest, or where the next pick would start.

**Looking.** While the live map runs (`pam-arm live`), the map is watched during the motions. A placed object counts as reached when a photo taken after it was let go has it within 30 mm of its goal. When two photos in a row have it farther away, the list stops after the motion under way: `step` is the step that placed it, `why` says where it is. A step that needs a placed object (`pick`, `grab`, `press`, `push`, `place on` · `beside` · `edge of` it) first waits for the map to see it, and the arm looks at it when it is not in view (`pam-arm look`). On the straight way to rest the placed object never comes into the picture, so before a `rest` the arm passes a pose that has it in view and halts there for 0.2 s (0.8 s more in all), and at rest waits up to 1.2 s for that photo to reach the map. `seen` in the answer lists every placed object with `off_goal_mm` (`null` when no photo of it was processed yet) and `confirmed`. `ok` says that the arm did every step; whether the objects are where they should be is `confirmed`, and when it is false `unconfirmed` says why: no photo yet (`pam-arm look <object> --go` tells), a photo to which the map has not fitted the object yet (its place is then still the one the gripper or the physics gave), one photo that has it elsewhere, or no live map. On a scene file or a stored memory folder there is nothing to look with: the answer has no `seen`, knows a drop from the gripper only, and after a missed `pick` the next best way is tried at the same place.

**Measured on the twin arm** (2026-12-24, three twins side by side on a busy PC, from rest to rest, at `PAM_PACE=0.5`; the default pace takes about 70 % of the time, [pace](real-arm.md#pace)):

| list | runs | done | time |
|---|---|---|---|
| `pick` a tape roll, `place on` a box, `pick` a block, `place free`, `rest` | 3 | 3 | 17.2 to 17.4 s |
| `pick`, `place`, `pick` the same block again, `place on` a box, `rest` | 3 | 3 | 17.6 to 17.9 s |
| `grab` a block, `place on` a box, `rest` | 3 | 3 | 12.4 s |
| `grab drawer.handle; go by -70 0 0; open; rest`, four drawers | 12 | 12, open 50 to 59 mm | 11.9 to 13.5 s |
| `press button; rest`, three springs | 9 | 9, down fully | 7.3 to 7.4 s |

"Pick the first object, place it on a flat box, rest" on 95 scenes, the real object 2 to 8 mm and up to 5° off its place on the map: 82 are picked and 70 end on the box; with the policy and `grab` alone it is 57 and 42. The choice is ready after 0.7 s in the median and the arm then does not wait; on a PC with three times as many busy threads as cores it takes 2 to 5 s. Not picked or dropped are mostly the shoe, the pencil case, the fruit basket and the mouse. With the fall foreseen, on 62 of these scenes: 53 answers were `ok` and 51 of those objects stand on the box within 30 mm of its middle; without it 52 answers were `ok` and 41 stood there. The two it missed are a toy and a pencil case whose fall the physics did not show. The looking was tried with a stand-in for the live map that serves the twin's true object places as photos every 2 s: right places pass, and an object shown 50 mm off stops the list.

The same list on cluttered desks: 140 scenes with 2 to 5 other objects, the nearest 4 to 30 mm from the target (one in four stands on a book), everything a little off its place on the map. Each scene once, on a PC with three to seven times as many busy threads as cores:

| | of 140 |
|---|---|
| on the box, nothing else moved | 79 |
| on the box, another object pushed more than 25 mm or 20° | 4 |
| refused before the grasp | 4 |
| not grasped | 29 |
| slipped on the way | 13 |
| held, but not put down | 10 |
| fell over or beside the box | 1 |

On 36 more scenes of the same kind, made after it was finished, 25 end on the box. On that busy PC the arm waits 6 to 7 s for the choice (mean); with one object and a box, 49 scenes with the map exact, 2.6 s in the median. The scenes still missed are mostly the computer mouse, the fruit basket and the toy dinosaur.

## Pick plan

```
pam-arm plan pick <memory dir | scene.txt> <id> [--scene <scene.txt>] [--shots <dir>] [--at mm] [--floor-z m] [--robot <MJCF>]
```

`--at` moves the grasp this many mm from the object's middle along its long side (default 0), to hold a long object near one end.

1. **Grasp height.** 25 mm below the object's top, or half its height when it is lower, and at least 8 mm above the desk. The lowest vertex of the two jaw meshes, open at `grasp` and closed at `close`, stays at least 3 mm above the desk: when it is lower, the grasp point is raised by the shortfall plus 1 mm and the grasp is solved again (up to four rounds, never above the object's top; otherwise the tilt fails with `jaw_floor`).
2. **Arm configuration** (`grasp.config`). The shoulder pan turns ±110°, about a vertical axis 39 mm in front of the base origin, and positive pan turns the arm to the right. Two configurations cover every bearing:
   - `front`: the pan points the arm at the object and the arm reaches forward. Used when the object's bearing from the pan axis is within ±110°.
   - `over`: the pan points the arm away from the object, and shoulder lift and elbow fold back over the base, so the gripper reaches down behind it. Used when the bearing from the pan axis, turned by 180°, is within ±110°.

   `front` is tried first, then `over`.
3. **Approach.** For `front`: straight down first. If the IK has no solution, the gripper tip is tilted outwards, away from the base, by 15, 30, 45 and 60°, then by the 5° steps in between up to 75°, and last with the tilt left to the IK. For `over`, the wrist flex sits at its limit and each reachable point has one tilt, so the IK chooses the tilt (pulled weakly towards straight down) from four folded-back seeds.
4. **Grasp pose.** For each tilt:
   1. IK puts the gripper point on the grasp spot with the gripper's x axis along the approach.
   2. The wrist roll is chosen so the closing axis lies along the object's short axis, within ±30° first so the wrist camera looks up; a round or square object (long and short sides within 15 %) gets roll 0. If the IK then fails, the roll turned by half a turn is tried. The width along the closing axis is the spread of the object's points projected on it (3–97 %), so a round object is as wide in every direction.
   3. The gripper opens to the smallest angle whose pad gap is the width plus 5 mm plus the jaw margin.
   4. The target is shifted so that the fixed jaw pad sits 5 mm outside the object's edge, and the IK runs again (three rounds).
5. **Waypoints.**
   - `start`: the scene's start pose (the rest pose unless the scene has a `q` line).
   - `rise`: 8 cm straight up, a waypoint every 10 mm (IK keeping the start's approach axis, or with the axis left to the IK when the start's wrist cannot keep it; none when neither solves).
   - `pre`: 10, 7 or 5 cm back along the approach.
   - `open`, then the straight descent along the approach axis to `grasp`: a waypoint every 5 mm (`descend`), each solved by IK from the previous one; a line that cannot be solved, or where a joint jumps more than 0.25 rad between waypoints, drops the candidate. One of them is `look`: the point where the object's box is furthest inside the wrist photo while both jaws are still 5 mm above its top.
   - `close`: fully closed (−10°); the jaws stop at the object. In physics the gripper keeps that command for 0.2 s after `close`, then holds with 70 % of its torque limit (the same gripper executor as `drive`), so a memory width that is off by a centimetre still grips.
   - `lift`: 12 cm straight up, or 9 or 7 cm when the IK has no solution higher up, a waypoint every 10 mm (`raise`).
6. **Collision check.** Joint angles are interpolated between waypoints, one step per 0.05 rad of the largest joint change (1–15 steps). At every step, every third triangle of the arm meshes is tested against:
   - the desk;
   - the arm's own base (the box around the base body's meshes), for every mesh from the upper arm to the jaws (`self:base`);
   - the other objects' boxes from the source, grown by 1 cm;
   - with a scene, the true objects' boxes.

   From `open` on, only the two jaws may enter the target object.

   Steps are checked in parallel, one thread per step, and merged in step order. A plan takes about 0.4 s and `objects` about 0.2 s. Scene textures are read only when a picture is drawn (`--shots`).
7. **Choice.** The first configuration, tilt and approach distance with no contact wins. Otherwise the plan with the fewest contact points is returned with status `collision`.
8. **Physics.** With a sim scene (a scene file, or `--scene`), every grasp candidate is run in physics ([docs/sim.md](sim.md#physics)) and the result goes into `physics`. Every candidate that passes there (held, lifted, still held after the shake check, no slip or sag, nothing disturbed) is run again in 32 perturbed worlds ([perturbation gate](sim.md#perturbation-gate): object position, mass, friction, grip force, servo gain and friction, joint zero offsets), one candidate at a time in candidate order, until one passes in every world. The position error left when the jaws close: ±5 mm, a ±3 mm camera bias and the jaw displacement from the joint offsets. When a candidate passes in at least 90 % of them, the status is `ok`. When candidates pass in the nominal world but none reaches 90 %, the status is `not_robust`. Either way `grasp`, `waypoints`, `program`, `checked`, `collision_points` and `collisions` then describe the most robust candidate, and a plan that was `collision` or `unreachable` before physics keeps the old status in `promoted_from`. A plan whose status would be `ok` becomes `physics_fail` when no candidate passes in the nominal world. Candidates: the chosen plan first, then for `front` every tilt × azimuth × grasp depth × approach distance, and for `over` (tilt from the IK) every grasp depth × approach distance.

| Field | Meaning |
|---|---|
| `status` | `ok`, `not_robust`, `physics_fail`, `collision`, `unreachable`, `too_wide` or `not_found` |
| `promoted_from` | with a sim scene: `collision` or `unreachable` when the box check failed and a physics candidate succeeded |
| `grasp` | `config` (`front` or `over`), `tilt_deg`, `approach`, `pre_back_mm`, `tcp_mm`, `close_axis`, `open_mm`, `gripper_open_rad`, `gripper_close_rad`, `ik_err_mm`, `look_margin` (how far inside the photo the object's box is at `look`, as a fraction of the image; negative = partly outside; `null` without `look`) |
| `waypoints` | name, six joint angles in degrees (`q_deg`, the last is the gripper) and the gripper point in mm |
| `program` | the waypoints as `drive` keys (`label`, `dt` = the largest joint change at 1 rad/s, 0.5 rad/s for `close`, within 0.8 to 4 s, `q` in degrees): send it as `{"cmd":"run", …}` |
| `collisions` | per segment, arm mesh and object touched: number of points, first step and first point |
| `tried` | every configuration, tilt and approach distance with its IK failure or contact count (`tilt_deg` is `null` when the IK chose it) |
| `checked` | steps, objects checked and the true object matched to the target |
| `shots` | with `--shots`: one wrist-camera PNG per waypoint |
| `physics` | with a sim scene: candidates run, the chosen one, its result and its joint trajectory (below) |

`plan pick` grips the body across from above. A body wider than the jaws' largest opening, such as the 88 mm white mug of `arm/scenes/pour.txt` (jaws open to 67.8 mm), is `too_wide`; `draft` grasps such a mug by its rim or handle.

| `physics` field | Meaning |
|---|---|
| `ok` | a candidate passed the perturbation gate: in the nominal world it held and lifted the object, still held it after the shake check, did not slip or sag and did not disturb the others, and it did the same in at least 90 % of the perturbed worlds |
| `position_mm`, `camera_bias_mm` | the position error ranges of the perturbed worlds |
| `candidates`, `succeeded`, `robust_passed` | distinct candidate paths run, how many passed in the nominal world, how many passed the gate |
| `chosen` | index into `tried` of the winner, or `null`: among the candidates that passed the gate, the highest pass rate, then the object fully in the wrist photo at `look`, then the smallest `slip_median_mm`, then the least `disturbed_worst_mm`, then the earliest |
| `most_robust` | index into `tried` of the best candidate by the same order whether it passed the gate or not (`null` when none passed in the nominal world) |
| `robust` | the gate result of `most_robust`: `pass_rate`, `worlds_passed`, `worlds_run`, `world_fails` (failure name → worlds), `slip_median_mm` (median slip over its passing worlds), `disturbed_worst_mm` (largest disturbance of another object over the nominal and perturbed worlds) |
| `tried` | per candidate: `config`, `tilt_deg`, `azimuth_deg`, `depth_mm`, `pre_back_mm`, `ok`, `fail`, `lift_mm`, `slip_mm`, `sag_deg`, `disturbed_max_mm` (nominal world), `look_margin`, and for nominal passes the `robust` fields (`pass_rate` `null` when an earlier candidate already passed every world) |
| `result` | the nominal run of `most_robust` (or of candidate 0 when none passed): `held`, `jaw_pads_touching`, `lifted`, `lift_mm`, `held_after_shake` (`null` when the shake check did not run), `slip_mm`, `sag_deg`, `tilt_deg`, `mass_kg`, `disturbed_max_mm`, `disturbed`, `arm_contacts`, `arm_desk_commands`, `duration_s`, `warnings`, `fail`, `stopped_after` |
| `waypoints` | `most_robust`'s waypoints (`program` its commands); `trajectory` only when it passed the gate |
| `trajectory` | the winner only: `rate_hz` (50), `joints`, `units` (rad), `q_rad` (one 6-value command per 20 ms from `start` to the end of the hold after `lift`), `wp` (for each command, the index of the waypoint it moves to or holds) and `waypoints` (their names). These are exactly the position targets physics was driven with, before the gripper executor. The gate judged exactly this stream: every perturbed world is driven by the same commands |
| `overlaps_ignored` | object pairs that start interpenetrating in the scene and are set not to collide with each other |

On `arm/scenes/desk.txt`, from the true objects:

- The triceratops at 27 cm passes the box check, tilted 15°.
- The toy car at 45 cm is reachable only at 50°, and that path sweeps through the bowl and the blue mug: `collision`.
- The crayon box at 50 cm is `unreachable`.

In physics on `desk.txt`, the triceratops is `physics_fail`: across 46 candidates the jaws land on the frill (about 70 mm wide at the grasp height) and nothing holds it. On `arm/scenes/pick.txt` the same toy, placed closer, is `physics_fail` too (50 candidates) and the crayon box is `ok` (32 of 33 candidates pass in the nominal world; the first passes all 32 perturbed worlds).

Over the 261 plans for every object of the scan memories in `data/memory` (`*_gt` and `*_model`, each with `--scene` of its scene file): 162 `too_wide`, 35 `unreachable`, 30 `collision`, 20 `physics_fail`, 4 `not_robust` and 10 `ok`. Of the 13 plans with a nominal pass, 9 have a candidate at 0.94–1.0 of the perturbed worlds (open loop) and 4 reach at most 0.53–0.88. Run one at a time on 32 threads, a plan that reaches physics takes 2.3 s on average (median 0.9 s, at most 35.6 s for a `not_robust` plan whose 8 nominal passes each run in all 32 worlds).

### Score a saved plan

```
pam-arm plan score <scene.txt> <plan.json> [--robot <MJCF>]
```

Reruns a saved `plan pick` answer's `physics.program` on a scene, from the scene's start pose, in the nominal world and in the 32 perturbed worlds of the [perturbation gate](sim.md#perturbation-gate). The target is the scene object nearest the plan's `object.center_mm`. Use it to check a plan against where the object really is (a scene written from a new measurement) before sending it again.

| Field | Meaning |
|---|---|
| `status` | `ok` (at least 90 % of the worlds pass), `not_robust`, or `physics_fail` (fails in the nominal world) |
| `target`, `target_center_mm` | the scene object judged |
| `nominal` | the nominal run, as `physics.result` of `plan pick` |
| `pass_rate`, `worlds_passed`, `worlds_run`, `world_fails`, `slip_median_mm`, `disturbed_worst_mm` | as `physics.robust` of `plan pick` |
| `worlds` | per world: `ok`, `fail`, `dxy_mm` (where the target is placed, incl. the camera bias), `yaw_deg`, `mass`, `friction`, `grip_force`, `joint_off_deg` |
| `threshold`, `ms` | 0.9 and the wall time |

## Watch a scene

```
pam-arm view <scene.txt> [--pick <id> [--pick-at mm]] [--depth gt] [--port 8092] [--out <memory dir>]
```

Maps the scene with the `--sim` sweep (model depth unless `--depth gt`), then with `--pick` plays the pick, all into one `ondevice` with its viewer on `http://127.0.0.1:8092/`. The memory folder (default `data/memory/view_<scene>`) is emptied first, so `--out` takes a new folder, an empty one or one this command made. It works with `objects` and `plan pick` above. Details: [sim.md](sim.md#viewer-in-one-command).

## Joint-level drive

```
pam-arm drive <scene.txt> --run <program.json> [--view 8592] [--memory <dir>]   # one program (or a JSON array of commands), report, exit
pam-arm drive <scene.txt> [--port N] [--view P | --stream <file|->] [--stream-speed x] [--out <dir>] [--memory <dir> [--floor-z m]]   # session
pam-arm drive-send <port> '<json>' | @<file> | -                  # send to a --port session, print one JSON line per answer; exit code 1 when an answer has "ok": false
```

A low-level tool for an agent that designs arm motions from report numbers alone, down to a small local language model: no preset motions. The agent writes the joint values of all six joints (the gripper is joint 6), their timing and the order of keyframes, the whole sequence runs at once in physics, and the report gives back what happened in numbers. Every answer is one line of JSON with `ok`; an error names the field and lists what is accepted.

Safe defaults, always on:

- Keys are slowed to the speed limits (172°/s, 1146°/s² per joint): a segment that is too fast is stretched by its own factor and the keys after it move later; the report shows `retimed` and the verdict ends in `[slowed to the speed limits: +x s]`. Raw `q50` rows over the limits are refused.
- A run fails when it ends more than 3° from its last key.
- A live move (`move`, `moveto`, `grip`, `wait`, `traj`) that fails stops at its first failure and leaves the session where it was (`rolled_back`, `state`). With no `goal.target` it takes the held object, or else the object between the pads, as its target, so the pads may touch it.
- Gripper executor (the same steps the real arm's executor takes): `grip` `close`, `grasps`' `grip_close_deg` and `draft` command the gripper fully closed. When the jaws stop on something (the gripper more than 1° behind its command and moving under 0.5° in 0.1 s) the command becomes that pad gap minus 2.5 mm for 0.3 s (`gripper_contact`), then the gripper holds with 70 % of its torque limit (`gripper_hold`: each command is the current angle minus that torque's angle step, like a servo with its torque limit lowered and told to close). The hold ends when the program opens the gripper past the held angle.
- Grasp check after closing (from the gripper angle only, as on the real arm): with `goal.target`, a close that ends without the jaws stopping on anything fails with `grasp check: the gripper closed to … without meeting anything`, and a stop whose pad gap differs from the declared grasp's width by more than 10 mm or 40 % fails with `grasp check: the jaws stopped at …`. Both say to open, lift, re-scan and retry.
- Servo overload (STS3215 protection, datasheet defaults): a joint at 80 % or more of its torque limit for over 2 s fails the run (`overloaded`). For the arm joints the torque is the static load of that pose (`kin::Robot::gravity_torque`: link masses from the MJCF inertials plus the held object and the water in it at their centres); for the gripper it is the actuator force. A joint (the gripper too) at its torque limit and more than 3° behind its command for over 1 s fails too.
- `export` writes only an OK run within the speed limits.
- Unknown fields, joint lists that are not 6 numbers (or `null`), and object ids that do not exist are errors. Keys whose `q` values all lie within ±π, are not all zero and move less than 4° from key to key are refused as radians in degree slots.

- **Physics.** MuJoCo through the C ABI in `physics/` (`phys::Model`), one CPU thread per run (batches of runs — `variants`, `solve`, `draft` — use every core, one physics world per thread): the arm is driven by the fitted servo model ([sysid.md](sysid.md#servo-model)), one command per 20 ms (50 Hz, 10 steps of 2 ms), the same as `plan pick`'s `physics.trajectory`. A 17 s program takes 0.25–0.7 s (25–45× real time); the physics step is over 98 % of that (`physics_ms` against `wall_ms`). A run stops at its first failure (`stopped`), since nothing after it changes that failure; `"full": true` runs to the end. Objects that the arm cannot come near during the program are set aside (`parked`) and put back unchanged; one the arm or a moved object comes within 30 mm of is woken and the run starts again.
- **Units.** Angles in degrees (`{"cmd":"config","units":"rad"}` switches), lengths in mm, times in s. Joints `pan lift elbow wflex wroll grip` (or the MJCF names); `info` gives the ranges (pan ±110°, gripper −10.9° closed to 114.6° open), torque limits, the home pose, the gripper and every object (centre, long-axis angle, length / width / height, top, mass, distance and bearing from the base, true body centre, form — round, open hollow, handle — and the narrowest width across the jaws). The arm reaches behind itself folded back over the base (lift and elbow negative, wflex near −90°); there the approach lies in the arm's vertical plane, so the jaws close across the radial direction (tangential `close_dir`) and the tilt follows from the distance (about 8° at 190 mm, 21° at 230 mm, 44° at 290 mm).
- **Gripper.** In physics only the two pad boxes touch objects. `tip` (gripperframe) is the inner face of the fixed pad, 6 mm above its end; the moving jaw closes toward it along `close_dir`. The pads open 68 mm at most, and the wider the opening the higher the moving pad meets the object (about 24 mm above the tip at 20 mm width, 50 mm at 60 mm). The torque limit `info` gives and the checks use is 2.94 N·m on every joint (the STS3215 class value), the grip force about 70 N at the servo limit.

### Object geometry (data instead of images)

The agent gets each object's shape as numbers, from two sources: the true mesh (the sim scene mesh, or with `--memory <dir>` the object memory's meshes `objects/O<id>_mesh.ply` — what the real arm will have) and the sim collision model (the mesh split into convex pieces: cavities and handle holes stay open, concave parts are covered at most 4 mm deep, and it is the surface the jaws touch in the sim). Every answer names its source. The memory folder is read again before a command whenever its `view.json` changed (a live map with `--serve` writes it to disk every `--save-every` seconds, default 1), so objects mapped after the session started are found; the session log prints `drive: memory <dir> changed, reloaded: N objects`.

- `{"cmd":"shape","id":3}` (or `"mem":"O3"`): base and top height, bounding-box centre and true body centre (circle fit per height for round bodies; a handle pulls the box centre off by 15–20 mm), body radius at bottom / middle / top, `hollow` (open top, inner radius, opening, wall thickness, rim height, inside floor, whether a jaw fits inside), `handle` (bearing, height range, how far it sticks out, bar thickness, width, the hole between it and the body and whether a jaw fits through), mass, centre of mass (collision model) and of the mesh, surface directions (up / down / side share, flat sides), sections every 10 mm (area, body radius, inner radius, wall, narrowest and widest width and its direction, the collision model's narrowest width) and `across` (narrowest width at the usual grasp height against the opening).
- `{"cmd":"grasps","id":3,"n":3,"tilt_deg":12}` (`n` = how many to list, 3 by default): pinches whose material fits between the pads and whose jaw places are free from the fingertips to the top: `across` the body (every 10°, either jaw on either side), `rim` (an open vessel's wall, every 15°) and `handle` (across the bar, or through the hole). On an object lower than where the moving pad's nearest point meets it (a flat bag, a phone), the moving jaw closes further and pinches with its lower part: the contact is the highest material in the pad band, so a long flat object is gripped across its narrow side (`arm/scenes/flat_bag.txt`: a 170 × 28 × 7 mm bag gets three `across` pinches 31–35 mm wide, and `draft` picks it and sets it down 11.8 mm from the goal). Each candidate: width, opening needed, `tip_mm`, `close_dir` (fixed → moving jaw), `approach`, tilt, gripper open / close angle, where the moving pad meets the object, the two contact points with their part and contact patch, `q_deg` (IK with that closing axis, gripper open) and `pre` (60 mm back along the approach), a slip estimate (grip force, gravity torque about the closing axis and about the tilt axis against what the pads hold, `risk`), and the clearance (gripper above the desk, nearest other object, what the gripper already touches in that pose, repeats counted as `x<n>`). For a memory object everything comes from the memory mesh (tip, width, contacts, mass from its name and box), as the real arm has it; the nearest other object is another memory object, and the comparison with the sim's true objects is under `sim_truth`. For a scene object each candidate is also tried on the collision model (`physics.ok` or why not); when it fits there, tip, width and contacts are the collision model's and `real_object` keeps the true shape's, and a pinch whose pad would press on a face the collision model fills in (a handle hole, a concave pocket) is `physics.ok: false`. Each candidate has `margin_mm`, the free space outside each jaw: 15 mm (`GRIP_MARGIN`, enough for a memory object's centre error), less when the opening or nearby material leaves less, at least 3.75 mm. Ranked: works in physics, reachable, low slip, small tilt, large margin (0.6 per mm under 15 mm); `rejected` counts the rest by reason. `tilt_deg` asks the IK for that tilt (±5°). The ids `g0 …` stay valid for `goal.grasp` until the next `grasps`.
- `{"cmd":"probe","from_mm":[x,y,z],"dir":[dx,dy,dz]}` (or `to_mm`): the first surface each object has along the ray, on the mesh and on the collision model (distance, point, normal, part), memory meshes and the desk, nearest first.
- `{"cmd":"reach","xyz_mm":[x,y,z]}` (optional `close_dir`, `tilt_deg`): for 12 horizontal closing directions, whether the tip can be there with the jaws closing that way, the tilt and the joints. When it cannot, `why` and `nearest_z_mm`, the closest height (5 mm steps, up to 150 mm up or down) where it can.

### Program

```json
{"cmd": "run", "goal": {"target": 0, "lift_mm": 60, "place_mm": [190, -70]}, "level": 5,
 "keys": [{"label": "pre",   "t": 1.5, "q": [-10.3, 2.0, -33.4, 95, 90, 60]},
          {"label": "down",  "t": 3.0, "q": [-10.3, 6.9, -3.3, 77.1, 90, 60]},
          {"label": "close", "t": 3.8, "q": {"grip": -10}}, ...]}
```

- `keys`: each with `t` (s from the start) or `dt` (s after the previous key), and `q` (6 values, `null` keeps the previous; or `{joint: value}`) or `dq` (added to the previous key), optional `v` (velocities for `hermite`). `interp`: `minjerk` (default, stops at each key), `spline`, `pchip`, `hermite`, `linear`. Segments too fast for `vmax` / `amax` (172°/s, 1146°/s²) are stretched.
- `q50`: instead of keys, the raw 50 Hz command rows, with `labels: [{t, label}]` to split them into segments; rows over the speed limits are refused.
- `from`: `reset` (default for `run`), `current` or a `mark` name. `commit: true` makes the end state the session state.
- `goal` (all optional): `target` object id (a scene number, or with `--memory` a memory object `"O<n>"`, judged on its matched sim object), `lift_mm`, `place_mm` `[x, y]` (where the body centre should end up), `place_yaw_deg`, `place_tilt_deg` (the tilt the object should end at, from its starting up axis: 0 by default, 90 stands a lying long object upright; the target fails as toppled when it ends more than 30° from it, and `place_mm` is then where the body's middle should end up), `place_tol_mm` (20), `grasp` (`"g<k>"` from the last `grasps`, or `{"tip_mm", "close_dir", "approach"}`), `pour_into` (vessel id) with `pour_min` (share of the water that must end inside it, 0.8); a pour with any water spilled fails. It sets what counts as a failure; with `grasp` the key rows and the fix hint measure against that grasp instead of the object centre.
- `until: {"contact": "object" | "desk" | "self" | "any" | <id>, "force_n": 0.3}`: stop at the first such contact (`stopped` in the report).
- `variants: [{"name", "keys": {"<label>": {"q" | "dq" | "dq_key" | "t" | "dt": ...}}}]` or `sweep: {"kf", "joint", "set" | "add": [values]}`: the program with those changes, all run in parallel from the same start, one row each (`detail: i` adds variant i's full report). Nine 16 s variants take 0.6 s.

### Water

A scene line `liquid <object> <particles> [radius_mm]` fills that open vessel with small spheres (default radius 2.5 mm), stacked from its inside floor and settled for 0.6 s; that settled state is part of every start state (`reset`, `mark`, `undo`). The spheres are stepped with the arm physics every 2 ms (`physics/src/liquid.cpp`, [physics/README.md](../physics/README.md#water-particles-c-abi)): they push each other apart and collide with every object's true mesh (a cup's inside, wall and opening) and the desk; objects move the water, and the water weighs on its vessel: every command, the particles inside each vessel pull it down at their centre with the weight of a cube of water as wide as a particle each (0.125 g at 2.5 mm, 75 g for 600); the water does not push sideways. `info.liquid` gives the counts in each vessel now. A particle counts as inside a vessel when it lies within the inner radius of that height (from `shape` sections), between the inside floor and the rim. 600 particles add about 0.3 s of wall time per simulated second.

### Fast loop

The time that counts is the number of round trips between the agent and the tool, so the tool closes the loop itself where it can. Keep one session open (`--port`, ports 95xx for experiments) and send every command to it.

- `{"cmd":"draft","target":3,"place_mm":[-320,0]}` (`target` a scene number or with `--memory` a memory object `"O<n>"`, planned on its memory mesh alone (grasps, body centre, long axis, vessel opening for `pour_into`) and judged in physics on its matched sim object; optional `lift_mm` 60, `place_yaw_deg`, `place_tilt_deg`, `place_z_mm`, `place_tol_mm`, `grasp: "g<k>"`, `tilt_deg`, `pour_into`, `pour_min`): builds key programs from data — the top five reachable `grasps` that fit in physics, for each the three place poses whose closing axis is the grasp's turned about the vertical with the least tilt of the object and the most room between the open jaws and other objects (or the turn that gives `place_yaw_deg`), approaches direct / rise first / rise and swing, transits direct / up / up and swing / up and over — and keys `pre down close lift [transit…] above lower open retreat` with IK at every key: `lift` at the first height from `lift_mm` + 20 mm down to `lift_mm` (5 mm steps) the IK reaches, else the `pre` pose (named `lift = pre pose` in `chosen`); `above` from `lift_mm` + 20 mm down to 20 mm; `retreat` 60, 40 or 20 mm back along the approach, else 40 mm up; `open` and `retreat` hold the jaws at the grasp width plus 15 mm per jaw (`GRIP_MARGIN`, up to the largest opening). A place pose without an `above` or a `retreat` is dropped for the next one. The gripper is commanded fully closed at `close` and the executor stops it at the object. All drafts (up to 180) run in physics at once; the best draft of each of the three best grasps is refined like `solve`, in that order, until one is `OK`. With `pour_into` (another open vessel; `place_mm` defaults to where the poured vessel stood) the transit is `carry pour hold untilt`: the vessel is carried upright with its lip 45 or 60 mm above the receiving opening (60 mm covers a memory vessel drawn 1–2 cm too tall) and tipped about the lip toward it by 95° or 115° — 8 pour directions × 12 turns about the vertical × 2 tilts × 2 lip heights, solved with a position-and-orientation IK; a pose whose carry or pour pose needs more than 80 % of a joint's torque limit to hold the full vessel (`gravity_torque` with the vessel's mass and its water) is dropped, and the six with the smallest residual plus torque share are drafted (top three grasps) — the keys from `lift` to `lower` move at half speed (0.5 rad/s) while the full vessel is held, and the refinement also tips the `pour` key further or less (wflex, elbow, wroll). The answer is the program (`program.goal` with the chosen grasp, `program.keys` in degrees), `chosen`, `trail` and the compact report. In the five verified tasks the first answer is `OK` (table below). From memory objects: with the model-depth scan of `pour.txt` the white mug (`O10`, drawn 10 mm too tall) poured into object 1 is `OK … poured 600/600 into o1 spilled 0` (lip 60 mm above); the blue mug's opening is filled in that memory mesh (its points dip only to 36 mm inside a 95 mm rim), so it is not an open vessel to pour into there. With the true-depth scan both mugs come from memory (`O4` into `O0`).
- `{"cmd":"draft","target":1,"place_mm":[230,150],"place_tilt_deg":90}` stands object 1 upright: the grasp tilts the approach by what the place pose cannot (the place pose's gripper tilt stays within 60°, so 90° = grasp 30° one way, set down 60° the other), the place pose turns the held object by `place_tilt_deg` about the closing axis so its lowest point is 3 mm above `place_z_mm` (default: the object's current bottom; give a hole's floor to put it into the hole) with its middle over `place_mm`, the gripper is lowered straight down and opened, and leaves straight up. `arm/scenes/flat_bag.txt` object 1 (90 × 22 × 22 mm lying block): `OK`, lifted 103 mm, standing (tilt 90.0°) 18.1 mm from the goal.
- `{"cmd":"robust","program":{<run program with goal.target>}}`: runs the program six more times with the target moved ±10 mm in x and in y and turned ±10° (with its water), all at once, and answers `passed` of `of` with the verdict of each failing copy. A memory object's centre is 1–2 cm off with model depth, so a program that does not pass these copies misses on the real arm. `draft` adds the same `robust` to an `OK` answer. `arm/robust.sh` drafts a fixed set of tasks (`pick` crayon box and blue mug, `pick_cup` mug, `center` triceratops behind the base, `pour`, and with `MEM` a memory object) and prints the jitter pass count per task.
- `{"cmd":"solve","program":{<run program>},"free":["lower","open","down.pan"],"max_deg":20}`: runs the program and, while it fails, corrects it inside the tool, round after round, every round's variants in parallel. The first round also tries the close key put on `goal.grasp` (IK with its closing axis), or without a declared grasp the close key with the fixed jaw just outside the body along its current closing axis. A failure with a direction (missed grasp, too low a lift, place error, desk hit) moves the tip of every key of its phase — the grasp phase is the close key and the keys before it within 100 mm, the place phase the open key and the keys around it within 100 mm, any other key goes with neighbours of the same pose — by the fix (×0.6, 1, 1.5, keeping the tilt or not). A failure without one (a hit, another object moved, a drop or slip, a topple, a joint beyond its range) tries 8 mm moves along ±x ±y ±z, the phase slower, the keys raised 30–60 mm (the failing phase, the one before, both), a deeper grasp and a slower carry, a lower and slower release; with no progress the moves double (up to 4×). Variants are ranked by: OK first (then shorter and closer to the goal), else a later first failure, fewer failures and a shorter fix. Only the keys in `free` move (`"label"` = its five arm joints, `"label.joint"` = that joint; default every key), never more than `max_deg` from the given value, the gripper never; a program that is already `OK` comes back unchanged. The answer: `ok`, `verdict`, `runs`, `rounds`, `changed` (per key, joint changes in degrees and time shifts), `trail` (one line per accepted change), `program` (ready to send as `run`), `report` (compact). `export` and `replay` then use the solved run.

### Report

Without `level` a run answers in a compact form (about 0.3–1 KB): `ok`, `verdict`, and on a failure `at` (the failing key's reach time, tip, tilt, `tip_vs_grasp`, `pads_on`, gap minus width, clearances), `fix` (`move_tip_mm` and `apply`: the new `q` of every key of that phase with the tip moved and the tilt kept — paste it into the keys or into `variants`), `next` (for a failure without a direction: what to send next), `more_failures`, `target` (place error, yaw error, tilt, highest lift, grasp time), `liquid` (`poured`, `spilled`, pour and spill start times, in a scene with water), `others_moved`, `stopped`, `retimed` (stretched segments and the added time). `level` 1–6 gives the layered report:

| Level | Field | What |
|---|---|---|
| 1 | `verdict` | `OK sim=10.40s wall=235ms held@3.42s lift=107mm placed 3.5mm from goal upright` (with `pour_into` also `poured 600/600 into o1 spilled 0`) or `FAIL t=… kf=<label>: <first failure>` |
| 1 | `liquid` | with water in the scene: particles, radius, source vessel, per vessel the count at the start and end, `spilled` (on the desk, off the desk, elsewhere), the times of `pour_start`, `first_in_target` and `spill_start` (also as events), `poured` (count and share in `pour_into`) |
| 2 | `failures`, `events`, `stopped` | every failure; time line: `contact` (link and object or desk, kind `arm-object` · `arm-desk` · `self` · `object-object`, from–to, peak normal force, depth, and for arm–object the touched `part`), `first_contact_target` (with `part`), `grasp_established` (pad gap), `lifted_off`, `slip`, `set_down`, `release` (position, height), `drop`, `grip_lost_on_desk`, `target_at_rest`, `toppled`, `saturated` (a joint at its torque limit while lagging more than 3°) |
| 3 | `keys` | per keyframe: commanded and reached joints, error, time to reach or why not (`blocked: <link> touching <thing> (<part>)`, saturated, still moving), tip position, tilt and `close_dir`, clearance to the desk and the nearest object, `pads_on` (object and part under each pad), with `goal.grasp` and before the grasp `tip_vs_grasp` (along the closing axis, lateral, along the approach, closing-axis and approach angle error), and with a target: tip in the object's frame (along long / short axis, above top, from the body centre), jaw gap, pad positions, `width_between_jaws_mm` (collision model, the piece between the pads) and gap minus that width; `speed` when segments were stretched (`retimed`) |
| 4 | `target`, `others_moved` | object start, highest lift and when, final position and final body centre, yaw, tilt, upright, held at the end, grasp and release times, place error of the body centre (xy and yaw); every other object that moved more than 1 mm |
| 5 | `hint` | for the first failure with a direction (missed grasp, too low a lift, place error, desk hit): the tip move in mm and joint changes for it — least squares, keeping the tilt, single joints, each within the joint ranges — and the Jacobian in mm per degree. A missed grasp aims at `goal.grasp`, or without one at the fixed jaw just outside the object along the current closing axis |
| 6 | `trace` | `trace: {"from_s", "to_s", "rate_hz"}`: rows of time, joints, velocities, commands, torques, pad forces and target position |

Every level carries `first_failure` when the run fails: `t`, `kf`, `why` and `fix_mm` (the tip move that fixes it, when the failure has a direction).

Failures: a joint commanded beyond its range, the program ending more than 3° from its last key, a joint (the gripper too) at its torque limit more than 3° behind for over 1 s, a joint at 80 % or more of its torque limit for over 2 s (servo overload), an arm link on the desk (over 1 N or 2 mm deep; the moving jaw, pressed only by the gripper servo, over 50 N), on a non-target object (0.1 N) or on itself, pushing the target over 15 mm before grasping it (outside a closing key, where the jaws centring it may push it), the grasp check after closing, any water spilled in a pour, another object moved over 5 mm, the jaws closing (more than 10° in a key, to under 20°) on air or with one jaw only (with the parts under the pads and the miss in the object's frame or against `goal.grasp`), a drop, the target toppled (over 30°; listed before the place error, which then carries no fix), the goal lift or place not met, still holding at the end.

### Session commands

One JSON object per line (an array runs in order and stops at the first error unless `continue_on_error`), one JSON answer per line: on stdin, or on `--port` with `drive-send`.

- `info`, `state` (joints, velocities, torques and their fraction of the limit, tip pose, jaw gap and pads, held object, moved objects, every contact with force and the object part; `fk: true` adds link poses), `fk {q}` (tip and link poses without moving), `shape`, `grasps`, `probe`, `reach` (above).
- `move {q | dq, duration | speed, joint_duration, joint_delay, profile, hold_s}`, `traj` (a program from the current state), `grip {to: "open" | "close" | angle}` (`close` closes fully; the gripper executor stops at the object and holds it), `wait {s}`, `moveto {xyz_mm, approach?, dry?}` (IK on request; `dry` only returns the joints). Each runs in physics from the current state, within the speed limits, and returns the level-3 report; a failed one stops at its first failure and leaves the session unchanged (`rolled_back`).
- `look {cam: "wrist" | "over" | "both", eye_mm, at_mm, fov_deg, depth}`: PNGs (RGB | depth) in `--out` with the pixel of every object in view; `replay {at_s | every_s, cam}` re-runs the last program and shoots at those times (`every_s` also writes a contact sheet); `sheet {images}`.
- `reset`, `undo {n}`, `mark {name}`, `restore {name}`, `export {path, run: "last" | from: <mark>}` (50 Hz rad rows, the real arm's replay format; written only, and only for an OK run within the speed limits).

### Viewer

`--view <port>` starts `ondevice` with its viewer on `http://127.0.0.1:<port>/`, maps the scene with the `--sim` sweep (model depth, memory `data/memory/drive_<scene>`), then streams the wrist camera, joints and the held object of every committed move and of `replay {"stream": true}` at simulated speed (`--stream-speed`). With water it writes the particle positions to `liquid.json` in the memory folder before the sweep and at every streamed frame, and the viewer draws them as blue spheres in front of the meshes. With `--run` it streams the program and keeps the viewer up. `--stream <file|->` writes the same frames for an `ondevice` started by hand.

### Verified runs

The programs are in `arm/drive/` (`pam-arm drive arm/scenes/pick.txt --run arm/drive/pick_place.json`, `pam-arm drive arm/scenes/center.txt --run arm/drive/behind.json --view 8592`, `pam-arm drive arm/scenes/pick_cup.txt --run arm/drive/mug_behind.json`, `pam-arm drive arm/scenes/pour.txt --run arm/drive/pour_water.json --view 8941`).

- `pick.txt`, crayon box (object 0) to `[190, -70]`: approach with the wrist rolled 90° so the jaws close across the 30 mm side, 9 keys, 10.4 s: `OK held@3.54s lift=102mm placed 8.3mm from goal upright`, nothing else moved (program checked again 2026-12-25). The pan of the grasp keys sits 1° towards the fixed jaw so its pad clears the box's top edge on the way down.
- `center.txt`, the triceratops behind the base (object 6, at −220, 0) to `[170, -20]` in front: rise, swing the pan to +100°, fold over the base with the wrist rolled −58° (jaws across the 42 mm side), grasp, unfold over the top, swing to −100°, rise above the crayon box, put it down in front with the gripper turned by the same rotation about the vertical as the toy (`reach` with the grasp's closing direction turned by 175°, tilt 25°, so the toy lands on its four legs), 15 keys, 18.0 s written, 19.0 s after four too-fast segments are stretched: `OK held@7.58s lift=470mm placed 10.1mm from goal upright`, nothing else moved. The `lower` key stops 2° above the desk contact (elbow 70.5°) so the elbow is not held at its torque limit pressing the toy down. Set down with the grasp's tilt kept from the over-the-base pose, the toy stood 36° off and fell on its side.
- `pick_cup.txt`, a mug (Room Essentials, about 220 g, body 62–102 mm wide, handle facing the base) carried by its handle to `[-280, 0]` behind the base, written from data only: `shape` (body centre, open hollow 84 mm opening, handle at bearing −157°, 16 mm wide, 38 mm hole), `grasps` with `tilt_deg: 12` (handle pinch across the bar, 25 mm on the collision model, tangential `close_dir`, joints and pre pose; slip risk low), `reach` behind the base with the closing axis that turns the gripper by 180° about the vertical (so the mug arrives upright), and a fold over the top. 12 keys, 13.4 s: `OK held@3.96s lift=464mm placed 6.5mm from goal upright`, nothing else moved. The place keys were corrected with the level-5 place hint; hints keep within the joint ranges.
- `pour.txt`, pour water from one mug into another: the Room Essentials mug (object 0, handle toward the base) holds 600 particles of 5 mm; it is picked by the handle (the `pick_cup.txt` grasp, elbow 3° lower on `down`), raised, swung over the blue mug (object 1, 112 mm opening, rim at 79 mm), tilted to 129° with the mouth toward the base so the low lip sits over the target's opening, held, turned back upright and set down beside it at `[380, 45]`. The pour pose came from data only: the mug's place in the gripper frame (body centre 62 mm along the approach, 80 mm out, 16 mm sideways, from `state` after the grasp), `fk` over a joint grid, the rim (`shape`: 106 mm tall, 45 mm mouth radius) and its lowest lip point for every pose, then the pose whose lip is within 12 mm of the target's radius and 12–70 mm above its rim, with the body clear of the target and the pan turned to put the lip over the target; the carry pose is the upright pose nearest to it along a joint-space line whose lip stays within 25 mm of the target's axis whenever the mug tilts past 50°. 13 keys, 18.3 s: `OK held@3.54s lift=200mm placed 6.9mm from goal upright poured 600/600 into o1 spilled 0`, nothing else moved. The handle grasp creeps about 2 mm per second under the load; the elbow 3° lower holds longest, and short carry and pour keys put the mug down before the creep adds up.
Fast loop, from scratch with data only: one session, `info` for the ids, then one `draft` (2 calls per task, answers of 0.3–2 KB; 2026-12-17, RTX 5070 Ti PC, 32 threads; tool time = sum of the answers' wall time):

| Task | `draft` answer |
|---|---|
| `pick.txt` crayon box → `[190, -70]` | `OK` in 2.8 s, 180 runs, place 15.0 mm |
| `center.txt` triceratops behind → `[170, -20]` | `OK` in 12.4 s, 193 runs, place 11.8 mm |
| `pick_cup.txt` cup → `[-320, 0]` behind | `OK` in 1.4 s, 72 runs, place 7.8 mm |
| `pick.txt` blue mug (rim) → `[-240, 50]` behind | `OK` in 2.2 s, 132 runs, place 13.0 mm |
| `pour.txt` pour mug 0 into mug 1, set down where it stood | `OK` in 83 s (jitter copies included), 564/600 poured, 0 spilled, place 19.7 mm |

`solve` on programs broken by hand (one call each): the pick with the place keys' pan 7° off (21 mm from the goal) — the close key centred and the place fix on `carry … settle`, 8 runs, 0.57 s; the pick with the grasp pan 6° off — the close key centred across the body, 2 runs, 0.24 s; the cup with the behind-the-base place pan 10° off (76 mm) — the place fix on `pre2 … retreat`, 8 runs, 0.63 s. A run that fails at 0.6 s stops there: 20–45 ms instead of the full 600 ms.
