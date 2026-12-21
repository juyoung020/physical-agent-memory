# Object identity and names

How the memory keeps one entry per real object and picks its name. Code: `pipeline/src/maps.rs` (merge, prune), `pipeline/src/ident.rs` (appearance, tracks), `pipeline/src/embed.rs` (names), `pipeline/src/seg.rs` (`drop_self`), `pipeline/src/main.rs` (`SHOW_OBS`).

## The robot's own pixels

The two gripper jaws fill about a third of every wrist D435 photo, and the segmenter segments them like any object (ObjectSAM often with its highest scores, 0.7–0.9; FastSAM in several pieces per jaw). Such a mask covers a jaw and runs on into whatever lies beside it in the photo. `pam-arm` clears the jaw depth, so only the spill kept depth: the multi-tap, cables, box and calculator beside the jaw became one object that followed the arm (the live "radiator", 29 × 34 × 10 cm), and crops of the jaw itself were named "stapler".

`pam-arm` sends the rendered gripper pixels with each frame (the self mask, [docs/sim.md](sim.md)). Before a frame's masks reach the memory, `ondevice` splits the self mask into its connected parts (the two jaws) and drops a mask when its overlap with one part is at least half of the smaller of the two (`SELF_OVL` 0.5): a mask that covers a jaw and spills sideways, and a mask on a piece of a jaw, are the robot; an object mask that runs a few pixels onto a jaw edge stays. A mask that reaches the bottom edge of the photo with at least 80 % of its pixels between the two jaws (`BETWEEN_JAWS`; per row, between the right end of one jaw and the left end of the other) is the desk seen between the jaws and is dropped too: the point-grid segmenter outlines that wedge, and model depth lifts it a few centimetres off the desk. Jaw pixels inside an object's photo are painted grey (114) before the photo vector is computed. The `스트림 끝` log line counts the dropped masks.

Replays of the real desk recordings (`pam-arm --replay data/calib/rec_<t> --depth cam | ondevice … --embed none --complete none`, the same cached ObjectSAM masks both times), objects as extent in cm (observations):

| recording | frames | masks dropped | before | after |
|---|---|---|---|---|
| rec_1797676668 | 25 | 29 | 17 × 7 × 5 (19) | 6 × 4 × 3 (7), 5 × 4 × 6 (6) |
| rec_1797681090 | 29 | 26 | 16 × 19 × 11 (12), 6 × 3 × 4 (5) | 6 × 3 × 4 (5), 3 × 10 × 4 (5) |
| rec_1797694824 | 30 | 30 | 13 × 10 × 7 (12) | none |
| rec_1797748402 | 50 | 82 of 158 | 16 × 20 × 12 (35), 11 × 18 × 10 (11), 7 × 6 × 7 (7), 3 × 3 × 3 (10) | 15 × 17 × 13 (9, the black box), 7 × 3 × 7 (5), 3 × 3 × 3 (10) |

On rec_1797748402 the 158 masks fall in two groups by the larger of (share of the mask on the gripper, share of a jaw the mask covers): 0–0.2 holds 63 masks (objects), 0.7–1.0 holds 76 (jaws and jaw spill), 0.2–0.7 holds 19.

`data/real/arm_wide1` (2026-12-19) was taken with another camera mount: the jaws rendered from today's calibration do not line up with that video, so it cannot be replayed with the self mask.

## Segmenter

The PC segments every frame with C-RADIOv4 → SAM 3 ([docs/sam3.md](sam3.md)): RADIO's `sam3` adaptor output for the photo stretched to 1152 × 1152 takes the place of SAM 3's vision trunk, and SAM 3's point task on a 32 × 32 point grid gives class-agnostic masks (SAM 2 automatic mask generator defaults with stability ≥ 0.9). `--seg models/fastsam/FastSAM-x.safetensors` selects FastSAM-x (below). Each mask keeps its number within the frame (`Det::id`, score order), stored with the keyframe, so a later step can link masks between keyframes.

### C-RADIOv4 → SAM 3 against FastSAM-x on the real recordings

Replays of the four desk recordings as below (identity on, `--embed none --complete none`), map objects as extent in cm (observations). The default point grid uses stability ≥ 0.9 ([docs/sam3.md](sam3.md#prompt-choice-on-the-wrist-camera)):

| recording | frames | jaw masks dropped (FastSAM / RADIO) | FastSAM-x | C-RADIOv4 → SAM 3 |
|---|---|---|---|---|
| rec_1797676668 | 25 | 138 / 147 | 7 × 6 × 5 (24), 7 × 7 × 5 (17), 11 × 13 × 4 (11), 9 × 6 × 4 (9), 9 × 8 × 3 (9), 13 × 6 × 5 (6) | 4 × 10 × 4 (14), 11 × 7 × 3 (14), 5 × 8 × 6 (13), 9 × 19 × 4 (13), 7 × 6 × 4 (13), 8 × 5 × 4 (10), 9 × 5 × 3 (10), 3 × 8 × 3 (8), 8 × 9 × 2 (5), 5 × 8 × 1 (5) |
| rec_1797681090 | 29 | 166 / 192 | 6 × 11 × 10 (23), 6 × 4 × 4 (19), 4 × 6 × 4 (17), 9 × 10 × 4 (12), 13 × 7 × 8 (12), 6 × 7 × 3 (10), 13 × 12 × 9 (8), 10 × 6 × 5 (8), 4 × 12 × 14 (5), 8 × 12 × 11 (5) | 5 × 9 × 8 (37), 4 × 5 × 5 (12), 9 × 10 × 6 (11), 6 × 4 × 3 (10), 9 × 10 × 4 (10), 12 × 13 × 5 (9), 7 × 11 × 5 (8), 7 × 9 × 4 (8), 4 × 11 × 9 (7), 6 × 6 × 5 (7), 3 × 16 × 12 (7), 4 × 17 × 13 (6), 14 × 11 × 10 (5), 7 × 8 × 4 (5), 5 × 12 × 2 (5), 9 × 9 × 3 (5) |
| rec_1797694824 | 30 | 172 / 224 | 16 × 18 × 12 (38), 3 × 6 × 5 (12), 5 × 6 × 2 (10), 5 × 6 × 3 (8), 8 × 5 × 3 (8), 3 × 2 × 4 (6), 5 × 5 × 2 (5), 4 × 5 × 3 (5) | 8 × 18 × 2 (30), 13 × 14 × 2 (25), 7 × 13 × 2 (19), 10 × 7 × 2 (15), 18 × 7 × 3 (14), 4 × 6 × 5 (12), 7 × 6 × 2 (9), 4 × 16 × 5 (7), 3 × 4 × 1 (6) |
| rec_1797748402 | 50 | 166 / 312 | 26 × 10 × 2 (56), 8 × 7 × 3 (19), 5 × 5 × 1 (17), 3 × 3 × 3 (13), 18 × 18 × 11 (11), 5 × 12 × 2 (9), 16 × 5 × 6 (9) | 7 × 12 × 3 (54), 19 × 10 × 2 (30), 9 × 11 × 3 (29), 13 × 7 × 5 (20), 7 × 9 × 2 (19), 6 × 5 × 1 (15), 3 × 3 × 3 (14), 6 × 5 × 3 (14), 7 × 13 × 2 (9), 3 × 12 × 9 (7), 8 × 11 × 2 (6), 4 × 5 × 3 (6) |

Each map object judged from its stored best view (crop and mask):

| | FastSAM-x | RADIO → SAM 3, stability 0.95 | RADIO → SAM 3, stability 0.9 (default) |
|---|---|---|---|
| objects in the maps | 31 | 15 | 47 |
| real desk objects found (cap, battery pack, multi-tap, junction box, boxes, calculator, pipe, packages, bag, tape, plug) | 16 | 10 | 23 |
| merged blobs (two or more objects in one) | 1 | 0 | 1 |
| extra pieces of an object already found | 0 | 1 | 8 |
| background objects (paper, cables, desk area, far wall) | 14 | 4 | 15 |

With stability 0.9 RADIO → SAM 3 finds the calculator, the cardboard boxes, the plastic bag and packages that the stricter grid missed, and more real objects than FastSAM, with as many background pieces as FastSAM. Its extra cost is objects that stay in two pieces (cap, multi-tap, pipe, LED device), which the merge rules would have to join. The maps were not measured against true positions (the recordings have no ground truth in 3D).

`docs/results/radio_sam3_map.gif`: rec_1797748402 replayed with C-RADIOv4 → SAM 3 (stability 0.95) in the viewer.

### FastSAM-x

FastSAM-x runs on PAM's own CUDA kernels ([docs/gpu.md](gpu.md#segmentation-gpucudasegcu)) with TrackGraph's settings: long side 736, score > 0.55, box NMS IoU 0.85, masks at photo resolution.

Against Ultralytics 8.3.0 (`FastSAM-x.pt`, CPU, `retina_masks=True`) on 10 real wrist frames from the four recordings below: the same 132 masks, 0 of 1.47 million mask pixels differ, scores equal. Boxes are equal except where Ultralytics' FastSAM step snaps a box edge within 20 px to the photo border (boxes only; PAM uses the mask). The first kernel resizes the photo bit-exactly like OpenCV's `INTER_LINEAR`; a plain float bilinear changed 10 % of the input pixels by one level and moved scores by up to 0.03.

| | FastSAM-x | ObjectSAM |
|---|---|---|
| GPU time per 640 × 480 frame (alone on the GPU, median of 10) | 44.5 ms (input 736 × 576) | 2.7 ms (640 × 640, sim desk stream) |
| post-processing (CPU) | 1 ms | 1.3 ms |
| segmentation in `ondevice` (submit to result, replay average incl. graph build) | 108 ms | 6.5 ms |
| GPU memory | 468 MB activations + 275 MB weights | — |

Replays of the real desk recordings (`pam-arm --replay data/calib/rec_<t> --depth cam | ondevice --stream - --stream-rate 0 --every 1 --no-drop --floor-z -0.015 --max-depth 1.2 --min-depth 0.1 --embed none --complete none`), self mask on in both, objects as extent in cm (observations):

| recording | frames | jaw masks dropped (ObjectSAM → FastSAM) | ObjectSAM | FastSAM-x |
|---|---|---|---|---|
| rec_1797676668 | 25 | 29 → 138 | 6 × 4 × 3 (7), 5 × 4 × 6 (6) | 7 × 6 × 6 (21), 6 × 7 × 5 (19), 4 × 5 × 1 (6), 8 × 4 × 2 (5), 7 × 13 × 2 (5) |
| rec_1797681090 | 29 | 26 → 166 | 6 × 3 × 4 (5), 3 × 10 × 4 (5) | 4 × 7 × 6 (20), 6 × 4 × 4 (17), 5 × 5 × 5 (17), 10 × 6 × 5 (9), 6 × 7 × 3 (9), 8 × 8 × 2 (6), 12 × 10 × 4 (5), 4 × 12 × 14 (5) |
| rec_1797694824 | 30 | 30 → 174 | none | 8 × 9 × 3 (35), 6 × 8 × 5 (18), 4 × 13 × 5 (6), 6 × 5 × 2 (5), 3 × 2 × 4 (5), 9 × 7 × 3 (5), 4 × 3 × 3 (5) |
| rec_1797748402 | 50 | 82 → 163 | 3 × 3 × 3 (10), 15 × 17 × 13 (9), 7 × 3 × 7 (5) | 18 × 10 × 2 (29), 10 × 7 × 3 (19), 9 × 11 × 3 (15), 3 × 3 × 3 (14), 5 × 5 × 1 (14), 8 × 10 × 4 (9), 11 × 4 × 6 (7), 8 × 13 × 6 (6), 2 × 7 × 2 (6), 12 × 5 × 4 (6), 4 × 5 × 2 (5) |

FastSAM finds 31 objects where ObjectSAM found 7. No FastSAM object is taller than 14 cm, the 15 × 17 × 13 cm object of rec_1797748402 is gone, the 3 × 3 × 3 cm black cap is found in both, and rec_1797694824 (nothing with ObjectSAM) has the battery pack and the round label between the jaws. It also cuts every jaw into pieces, which the self mask removes (3.3–5.8 masks a frame). FastSAM also segments background: on rec_1797748402 the 18 × 10 × 2 object is the white desk area around the jaws, whose few points above the desk plane (paper edges) survive the desk filter.

## Fragments

Model depth (DA3) smears object edges and the segmenter sometimes splits one object into two masks for a few frames. Which mask goes into which object, and which two objects are one, is decided by shared 3D surface and appearance (C-RADIOv4 galleries): [docs/identity.md](identity.md). Besides that:

1. **One frame, one object per mask** (`find`). Two masks from the same frame are two objects: an object that already took a detection in this frame takes no second one unless more than 60 % of its coarse cells overlap (`SHAPE_FIND_OVL`).
2. **Forget what the camera sees through** (`ghost`). Each object counts, over its whole life, the in-view frames in which most of its cells were seen empty (`vis_free`, the camera's depth reached past them) and those in which the depth landed on them (`vis_hit`). An object with at least 4 empty frames (`GHOST_FREE`) and no more hit frames than empty ones is model-depth bleed or a mask sliver and is deleted. A gone object that was detected in fewer than 8 frames (`GONE_BRIEF`), or seen empty at least as often as hit, is deleted too instead of staying as a gone object; a gone object seen longer stays gone so a later move can be linked to it.
3. **Drop desk patches** (`desk_patch`). The memory keeps a desk prototype: the exponential mean (0.1) of the DINOv3 prototypes of large masks (3,000 depth pixels or more) whose points all lie in the desk band. Every mask that joins an object adds its cosine to that prototype. An object seen at least 3 times whose mean cosine is at least 0.75 (`DESK_COS`), with at least 80 % of its masks at or above 0.75 (`DESK_FRAC`), and whose height is at most 15 mm (`DESK_H`) is a patch of desk or shadow that the point-grid segmenter outlined, and it is deleted (logged as `desk:`). Measured on the sim gate: real objects 0.50–0.69, desk patches 0.77–0.96 with 86–100 % of masks above 0.75; the real cap260 sweep: the bottle cap 0.40–0.53, the highest real object 0.733 with 52 % of masks above 0.75, a flat cable 0.723 with 9 %. On the four real desk recordings (`rec_1797694824`, `rec_1797681090`, `rec_1797676668`, `rec_1797748402`, 118 objects) the rule deletes nothing; the highest object scores 0.720. A desk-coloured object taller than 15 mm stays.
4. **Drop container floors** (`container_floor`). A flat piece (at most 15 mm tall or a third of the other object's height, seen 3 times) with at least 80 % of its cells inside a taller object's horizontal box (1 cm margin, `FLOOR_IN`), below that object's top, and covering at least a quarter of its footprint (`FLOOR_AREA`) is the inside floor of a mug or bowl seen from above, or the desk seen through the hole of a tape roll, and is deleted (logged as `floor:`). A coin in a bowl (too small) and a coaster that sticks out from under a mug stay.
5. **Prune weak pieces.** An object seen fewer than `WEAK_OBS` times is deleted once it has been out of view for 8 segmentations when it is tiny (under 40 cells of 2 mm, `TINY_CELLS`), or when its detection score is low and its name is not sure (name share under 0.5, `NAME_SURE`) or it was seen at most 3 times. The age test also counts a stream whose clock went back (the pick stream after the scan in `pam-arm view`).

`view.json` lists an object from its 5th observation on (`SHOW_OBS`); younger objects stay in the memory and keep merging.

`PAM_PAIRDBG=1` logs, at the end of a run, every object's observation, frame, in-view empty / hit counts and gallery size (`objdbg`) and every pair of objects within 10 cm with the values the merge uses (gap, shared and touching surface, coarse-cell IoU, frames together, gallery cosine). Each deleted ghost is logged as `ghost:`, and each moved-object candidate that is not linked as `movedbg` with the reason (name, size, no record, appearance, SigLIP2). `PAM_WATCH=x,y` (mm, a point on the desk) logs, per frame, which masks cover that point and where each one leaves the object layer (no depth, desk height, too few points, fragment) or which object it joins, with its track and track hint.

## Names

The object embedding is compared with every name in the name table (142 names, `vocab/indoor.txt`). With the RADIO → SAM 3 segmenter (the default) the embedding is SigLIP2-giant: each mask of each keyframe gets a vector from the same RADIO pass ([identity.md](identity.md#names-from-the-same-radio-pass)), the table is `models/siglip2-g/indoor.voc`, and the object embedding is the mean of its mask vectors (weight = mask pixels off the jaw). With another segmenter the SigLIP2-base photo encoder embeds the object's largest photo each time it grows (`vocab/indoor.voc`, weight = pixels). A photo does not know size: a mug seen from above looks like a bucket or bowl, the front of a box like a book, envelope or poster. Each name has a usual size in `vocab/sizes.txt` (used with either name table): the longest side range and, for flat things (`h<`), the highest height-to-width ratio, and for some names (`h>`) the lowest: a tape roll is at least a quarter as tall as it is wide (`tape … h>0.25`), so a flat piece of paper next to a roll, whose mask vector sees the roll, is not named tape. The too-small penalty stops at 0.04 (`SIZE_LO_MAX`): the wrist camera sees large things in pieces, and 2–5 cm pieces of a keyboard (cosine 0.13–0.15 for keyboard, 0.07–0.10 for keys and keypad) otherwise lost keyboard to the 28 cm lower bound. Things the wrist camera usually sees in pieces have low lower bounds (cable 2 cm, paper 3 cm, toothpaste 5 cm): on the real desk a cable plug or a strip of paper was otherwise named `charger` or `box`. Measured thickness is not used: on the real recordings papers and cable bundles measure 2–6 cm thick (piles, depth noise), and a thinnest-side range turned 7 of 23 right names into box, cardboard, can or charger ([identity.md](identity.md#names-from-the-same-radio-pass)). A name whose range does not fit the measured box loses `SIZE_W` (0.2) × ln(how far it is off) from its cosine. The lower end is loosened by 1.25 because model depth measures objects about 0.8 of their true size.

`vocab/indoor.txt` also holds desk and tool names seen on the real desk (bolt, screw, nut, keypad, toothpaste, tube, chopsticks, eraser, usb stick) and general names (mug, cereal box, crayon box, smartphone, figurine, toy car, jar, vase, …) so a common object has a name that fits it.

Objects carried over from the last run (restored, not yet seen again) get their names from their stored vectors as soon as the name table is read. A name whose share reaches 0.9 over at least five photos is locked (`name_locked` in `view.json`, kept across restarts); later views no longer change it. A lower bar locked wrong names (bowl → cardboard at 0.75, cereal box → ruler at 0.69; desk names 9/9 → 4/9). With RADIO names (`--embed radio`) names are not locked: every keyframe adds one mask vector, so five views came within the first frames, when an object was still a small piece (a mug locked as `bottle cap`); the mean over all masks settles on its own (sim gate `desk`: 10/10 names unlocked against 7/10 and 5/10 locked). Unlocked names change as an object grows and merges, never back to a name shown before: on the four real recordings 0.2 changes per object-minute, in a 30 s sim gate scan about one change per object (desk: 16 changes over 14 objects, 0 back). Holding the shown name until a new name had been best for 2 s, or until it led by 0.005, changed none of these counts and kept the blue mug as `bowl`, so names are shown as they are picked. `ONDEVICE_NAME_DEBUG=1` logs per object the changes, the returns to an earlier name and the time shown (`namechg`).

`pam-arm check` judges names against `arm/scenes/names.txt` (accepted names per sim object, same sense as `arm/gate.sh`).

## Desk height

On an arm stream with `--floor-z`, the desk surface is measured from depth in every mapped frame (`pipeline/src/desk.rs`): depth points every 8 pixels are taken to the map, and of the 1 mm height bins within ±20 mm of `--floor-z` the lowest peak (3-bin window) holding at least 150 points and 15 % of the frame's depth points is that frame's desk. The desk height used for the desk band of every object (and its shape completion and mesh) is the median of the last 31 frame values; after 8 frames a value more than 4 mm from that median is left out (a frame that sees only a box top). Frames without enough desk keep the last value. The coordinates of the map stay those of `--floor-z`. The log prints the height when it first comes and whenever it moves by 1 mm, with the tilt of a plane fitted to the same points:

```
desk plane measured: z -14.1 mm in the stream frame (--floor-z -15.0 mm, +0.9 mm), tilt 0.2°, 950 points, 31 frames
```

A frame with depth on less than 10 % of its sampled pixels is `desk not in view` (logged when it starts and ends, `"desk": false` in the camera of `pose.json` and `view.json`, a banner in the viewer). The real arm's rest pose is such a frame: the camera is about 8 cm above the mat, nearer than the D435's minimum range (`cap260`: no depth in the first and last frames).

| Stream (2026-12-21) | Measured desk |
|---|---|
| sim `gate_desk`, true depth (desk at −15.0 mm) | −15.2 mm, tilt 0.1° |
| sim `gate_desk`, DA3 depth | −14.7 mm, tilt 0.6° |
| real `cap260` (D435) | −15.5 … −12.7 mm over the recording, tilt 0.2–0.6° |

## Numbers (2026-12-17, DA3 recordings, `pam-arm check`)

Names right / judged, extra objects. `pv` is the `pam-arm view pick --pick 0` stream (scan + pick).

| scene | depth | names before | names after | extra before | extra after |
|---|---|---|---|---|---|
| pick | gt | 3/5 | 5/5 | 0 | 0 |
| pick | model | 3/5 | 5/5 | 2 | 0 |
| desk | gt | 8/10 | 9/10 | 0 | 0 |
| desk | model | 6/9 | 7/9 | 1 | 0 |
| mix1 | gt | 6/8 | 7/8 | 0 | 0 |
| mix1 | model | 6/8 | 7/8 | 0 | 0 |
| mix2 | gt | 2/6 | 4/6 | 1 | 1 |
| mix2 | model | 3/7 | 5/7 | 3 | 3 |
| pv | model | 3/5 | 5/5 | 3 | 0 |

Total names 40/63 → 54/63, extra objects 10 → 4. Found objects, position error and hidden-part chamfer distance are unchanged. Live `pam-arm view arm/scenes/pick.txt --pick 0`: 7 → 5 objects, names 2/5 → 5/5, the same in three playbacks at live rate.

