# Object identity and names

How the memory keeps one entry per real object and picks its name. Code: `pipeline/src/maps.rs` (merge, prune), `pipeline/src/ident.rs` (appearance, tracks), `pipeline/src/embed.rs` (names), `pipeline/src/seg.rs` (`drop_self`), `pipeline/src/main.rs` (`SHOW_OBS`).

## The robot's own pixels

The two gripper jaws fill about a third of every wrist D435 photo, and the segmenter segments them like any object. Such a mask covers a jaw and runs on into whatever lies beside it in the photo. `pam-arm` clears the jaw depth, so only the spill keeps depth, and left in the memory it joins what lies beside the jaw into one object that follows the arm.

`pam-arm` sends the rendered gripper pixels with each frame (the self mask, [docs/sim.md](sim.md)). Before a frame's masks reach the memory, `ondevice` splits the self mask into its connected parts (the two jaws) and drops a mask when its overlap with one part is at least half of the smaller of the two (`SELF_OVL` 0.5): a mask that covers a jaw and spills sideways, and a mask on a piece of a jaw, are the robot; an object mask that runs a few pixels onto a jaw edge stays. A mask that reaches the bottom edge of the photo with at least 80 % of its pixels between the two jaws (`BETWEEN_JAWS`; per row, between the right end of one jaw and the left end of the other) is the desk seen between the jaws and is dropped too: the point-grid segmenter outlines that wedge, and model depth lifts it a few centimetres off the desk. Jaw pixels inside an object's photo are painted grey (114) before the photo vector is computed. The `스트림 끝` log line counts the dropped masks.

In the real desk recording rec_1797748402 the 158 masks fall in two groups by the larger of (share of the mask on the gripper, share of a jaw the mask covers): 0–0.2 holds 63 masks (objects), 0.7–1.0 holds 76 (jaws and jaw spill), 0.2–0.7 holds 19.

## Segmenter

Every frame is segmented with C-RADIOv4 → SAM 3 ([docs/sam3.md](sam3.md)): RADIO's `sam3` adaptor output for the photo stretched to 1152 × 1152 takes the place of SAM 3's vision trunk, and SAM 3's point task on a 32 × 32 point grid gives class-agnostic masks (SAM 2 automatic mask generator defaults with stability ≥ 0.9). Each mask keeps its number within the frame (`Det::id`, score order), stored with the keyframe, so a later step can link masks between keyframes.

## Fragments

Model depth (DA3) smears object edges and the segmenter sometimes splits one object into two masks for a few frames. Which mask goes into which object, and which two objects are one, is decided by shared 3D surface and appearance (C-RADIOv4 galleries): [docs/identity.md](identity.md). Besides that:

1. **One frame, one object per mask** (`Memory::assign`, `Memory::record_of`). Every mask of a frame picks the object that fits it best; when several pick the same one, the best has it, and a further mask joins only when the evidence, with its overlap with that mask, beats a new object ([identity.md](identity.md#which-record-a-detection-belongs-to)).
2. **Forget what the camera sees through** (`ghost`). Each object counts, over its whole life, the in-view frames in which most of its cells were seen empty (`vis_free`, the camera's depth reached past them) and those in which it was detected or the depth landed on them (`vis_hit`). A frame that detects the object counts as empty only from a camera place where the depth did land on it before (`hit_cam`, 3 cm): then something else was put there and the detection is its. From any other place the desk may show through an object that is there: a hollow one such as a tape roll, or one first seen low at the edge of the picture with its place 2–3 cm off. An object with at least 4 empty frames (`GHOST_FREE`) and no more hit frames than empty ones is model-depth bleed or a mask sliver and is deleted. A gone object that was detected in fewer than 8 frames (`GONE_BRIEF`), or seen empty at least as often as `vis_hit` and its detections together, is deleted too instead of staying as a gone object; a gone object seen longer stays gone so a later move can be linked to it.
3. **Drop desk patches** (`desk_patch`). The memory keeps a desk prototype: the exponential mean (0.1) of the DINOv3 prototypes of large masks (3,000 depth pixels or more) whose points all lie in the desk band. Every mask that joins an object adds its cosine to that prototype. An object seen at least 3 times whose mean cosine is at least 0.75 (`DESK_COS`), with at least 80 % of its masks at or above 0.75 (`DESK_FRAC`), whose height is at most 15 mm (`DESK_H`) and whose top is at most 21 mm above the desk (`DESK_TOP`) is a patch of desk or shadow that the point-grid segmenter outlined, and it is deleted (logged as `desk:`). Measured on the sim gate: real objects 0.50–0.69, desk patches 0.77–0.96 with 86–100 % of masks above 0.75; the real cap260 sweep: the bottle cap 0.40–0.53, the highest real object 0.733 with 52 % of masks above 0.75, a flat cable 0.723 with 9 %. On the four real desk recordings (`rec_1797694824`, `rec_1797681090`, `rec_1797676668`, `rec_1797748402`, 118 objects) the rule deletes nothing; the highest object scores 0.720. A desk-coloured object taller than 15 mm stays.
4. **Drop container floors** (`container_floor`). A flat piece (at most 15 mm tall or a third of the other object's height, seen 3 times) with at least 80 % of its cells inside a taller object's horizontal box (1 cm margin, `FLOOR_IN`), below that object's top, and covering at least a quarter of its footprint (`FLOOR_AREA`) is the inside floor of a mug or bowl seen from above, or the desk seen through the hole of a tape roll, and is deleted (logged as `floor:`). A coin in a bowl (too small) and a coaster that sticks out from under a mug stay.
5. **Prune weak pieces.** An object seen fewer than `WEAK_OBS` times is deleted once it has been out of view for 8 segmentations when it is tiny (under 40 cells of 2 mm, `TINY_CELLS`), or when its detection score is low and its name is not sure (name share under 0.5, `NAME_SURE`) or it was seen at most 3 times. The age test also counts a stream whose clock went back (the pick stream after the scan in `pam-arm view`).

`view.json` lists an object from its 5th observation on (`SHOW_OBS`); younger objects stay in the memory and keep merging.

`PAM_PAIRDBG=1` logs, at the end of a run, every object's observation, frame, in-view empty / hit counts and gallery size (`objdbg`) and every pair of objects within 10 cm with the values the merge uses (gap, shared and touching surface, coarse-cell IoU, frames together, gallery cosine). Each deleted ghost is logged as `ghost:`, and each moved-object candidate that is not linked as `movedbg` with the reason (for example name, size, appearance). `PAM_WATCH=x,y` (mm, a point on the desk) logs, per frame, which masks cover that point and where each one leaves the object layer (no depth, desk height, too few points, fragment) or which object it joins, with its track and track hint.

## Names

The object embedding is compared with every name in the name table (170 names, `vocab/indoor.txt`). The embedding is SigLIP2-giant: each mask of each keyframe gets a vector from the same RADIO pass ([identity.md](identity.md#names-from-the-same-radio-pass)), the table is `vocab/siglip2-g/indoor.voc`, and the object embedding is the mean of its mask vectors (weight = mask pixels off the jaw). A photo does not know size: a mug seen from above looks like a bucket or bowl, the front of a box like a book, envelope or poster. Each name has a usual size in `vocab/sizes.txt`: the longest side range and, for flat things (`h<`), the highest height-to-width ratio, and for some names (`h>`) the lowest: a tape roll is at least a quarter as tall as it is wide (`tape … h>0.25`), so a flat piece of paper next to a roll, whose mask vector sees the roll, is not named tape. What was seen of an object may be thinner than the object: of a roll seen from above, often only the top rim, 1 cm thick, is in the map. "Too flat" (`h>`) therefore compares the height of its top above the measured desk, the most its height can be, and "too tall" (`h<`) the thickness that was seen, the least it can be. The too-small penalty takes at most 0.04 off the cosine (`SIZE_LO_MAX` 0.2 × `SIZE_W`): the wrist camera sees large things in pieces, and 2–5 cm pieces of a keyboard (cosine 0.13–0.15 for keyboard, 0.07–0.10 for keys and keypad) otherwise lost keyboard to the 28 cm lower bound. Things the wrist camera usually sees in pieces have low lower bounds (cable 2 cm, paper 3 cm, toothpaste 5 cm): on the real desk a cable plug or a strip of paper was otherwise named `charger` or `box`. Measured thickness is not used: on the real recordings papers and cable bundles measure 2–6 cm thick (piles, depth noise), and a thinnest-side range turned 7 of 23 right names into box, cardboard, can or charger ([identity.md](identity.md#names-from-the-same-radio-pass)). A name whose range does not fit the measured box loses `SIZE_W` (0.2) × ln(how far it is off) from its cosine. The lower end is loosened by 1.25 because model depth measures objects about 0.8 of their true size.

`vocab/indoor.txt` also holds desk and tool names seen on the real desk (bolt, screw, nut, keypad, toothpaste, tube, chopsticks, eraser, usb stick) and general names (mug, cereal box, crayon box, smartphone, figurine, toy car, jar, vase, …) so a common object has a name that fits it.

It also holds things of a bathroom and a tool box (razor, toothbrush, comb, soap, utility knife, wrench, tape measure, power strip, binder clip, card, …). Checked on the stored vectors of 225 memory folders (3,282 objects, 2,196 of them named by eye from their photos, most of them the same few things seen again and again): right names 1,957 with the 141 names before them, 2,036 with the 170, and no right name became wrong. All 79 are razors, of 150; the other razors are mostly a bare piece of handle. Of the new names only the razor, the power strip and perhaps the binder clip are in those folders, so the others are only known to do no harm there. `hex key`, `tweezers`, `shaver`, `tissue`, `toilet paper`, `glue stick`, `ball` and `food wrapper` took names from razors, paper, tape or toys and are not in the table.

A line `tube = toothpaste` in `vocab/sizes.txt` makes two names of one thing one name: they do not compete, the higher of the two scores counts, and the second name is shown. Of 166 toothpaste tubes in those folders 21 read `tube` without it and 38 had name share 0 because the two scores were the same; with it 160 read `toothpaste` and 3 have share 0.

Objects carried over from the last run (restored, not yet seen again) get their names from their stored vectors as soon as the name table is read. The mean over all masks settles on its own. Names change as an object grows and merges, never back to a name shown before: on the four real recordings 0.2 changes per object-minute, in a 30 s sim gate scan about one change per object (desk: 16 changes over 14 objects, 0 back). A shown name changes only when another name leads it, after the size prior, by more than the mean of that many masks wavers: `VIEW_SD` / √(number of masks), where 0.011 is the spread (standard deviation) of the cosine difference between the best two names from one mask to the next, the median over the objects of the eleven recordings below. A name that is clearly wrong is replaced as soon as the mean vector says so. `ONDEVICE_NAME_DEBUG=1` logs per object the changes, the returns to an earlier name and the time shown (`namechg`).

Names in the eleven recordings of [dynamic_bench.md](dynamic_bench.md#objects-the-arm-moved-in-a-recording-pam-arm-carried), where the arm picks things up and puts them down, replayed with the same stored masks. The right names of 121 objects were set by eye from their photos (the desk mat and holes seen through a roll have no name in the table, and razors had none at the time of this run; all are left out):

| | |
|---|---|
| right name at the end | 111 of 121 |
| share of the time with a right name | 0.919 |
| name changes, the 121 objects · all 198 | 31 · 55 |
| changes from a right to a wrong name | 4 |

The remaining wrong names are glossy bags read as `paper` and pieces of a large box. How well one mask alone names its object (2824 masks): 71 % right over all; 73 % without jaw pixels, 55 % with 20 to 30 % of them; 78 % when the mask shows at least 90 % of the object, 62 % when it shows less than half. Weighing masks by either, or leaving more of them out, does not give more right names than weighing by pixels: the mean already takes care of them.

`pam-arm check` judges names against `arm/scenes/names.txt` (accepted names per sim object, same sense as `arm/gate.sh`).

## Desk height

On an arm stream with `--floor-z`, the desk surface is measured from depth in every mapped frame (`pipeline/src/desk.rs`): depth points every 8 pixels are taken to the map, and of the 1 mm height bins within ±20 mm of `--floor-z` the lowest peak (3-bin window) holding at least 150 points and 15 % of the frame's depth points is that frame's desk. The desk height used for the desk band of every object (and its shape completion and mesh) is the median of the first 31 frame values and stays the same from then on; after 8 frames a value more than 4 mm from that median is left out (a frame that sees only a box top). Until then the median so far is used. Frames without enough desk give no value. The coordinates of the map stay those of `--floor-z`. The log prints the height once, when it is fixed, with the tilt of a plane fitted to the same points:

```
desk plane measured: z -14.1 mm in the stream frame (--floor-z -15.0 mm, +0.9 mm), tilt 0.2°, 950 points, 31 frames
```

A frame with depth on less than 10 % of its sampled pixels is `desk not in view` (logged when it starts and ends, `"desk": false` in the camera of `pose.json` and `view.json`, a banner in the viewer). The real arm's rest pose is such a frame: the camera is about 8 cm above the mat, nearer than the D435's minimum range (`cap260`: no depth in the first and last frames).

| Stream (2026-12-21) | Measured desk |
|---|---|
| sim `gate_desk`, true depth (desk at −15.0 mm) | −15.2 mm, tilt 0.1° |
| sim `gate_desk`, DA3 depth | −14.7 mm, tilt 0.6° |
| real `cap260` (D435) | −15.5 … −12.7 mm over the recording, tilt 0.2–0.6° |

## Objects the physics moves

A frame of the arm stream can carry `moved` (`slam::stream::Moved`, `pipeline/src/ride.rs`): for each object that a physics engine running beside the arm says has moved, its number in the memory, the rigid transform (world frame, row-major `r` and `t`) from its place on the map at `base_t` (when the physics read the map, Unix seconds) to the time of the frame, and `still` once it has come to rest. An object leaves the list when its motion is over. The arm block (`MMJ1`) takes the same list. Streams and recordings without it read as before.

The map puts the object at that pose: the held object instead of a body fixed to the gripper, and a pushed neighbour as well. After the jaws let go it follows until `still`, and that pose, toppled or leaning, is where the object was put. Then the next good photo fits it (`settle`), as after every release.

- While an object moves it takes no observation, is not judged missing and joins no other record. The depth inside its box at the start and along the last five poses (1 cm margin) is dropped, so no second object appears there.
- Only the change since the last frame is applied to the pose the map has now, so a correction by the camera in between stays. A held object starts from its pose at `base_t`: where it sits in the hand is what the physics says.
- A new `base_t` counts from where the object is now. After Reset, moves counted from an older map are ignored. A number that was joined to another record goes to the one that stayed.
- When the list ends while the object is in the hand, it goes on as a body fixed to the gripper from its last pose. When it ends after the release and before `still`, the object is stood on the surface under it.

The viewer gets the poses at once, before segmentation: `pose.json` `oposes`, a list of `{id, frame, flags, t, R, p}`. `flags`: 1 = relative to the gripper link, 2 = said by the physics, 4 = confirmed by the camera, 8 = at rest. `view.json` objects have the same `flags` in `pose` when it is not 0.

In a recorded stream the numbers belong to the memory it was recorded with: put a copy of that memory in `--out` and add `--same-map`, otherwise they are ignored.

Found, extra and rightly named objects per sim scene: [gate.md](gate.md#baseline-armgate_baselinetsv).
