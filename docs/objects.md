# Object identity and names

How the memory keeps one entry per real object and picks its name. Code: `pipeline/src/maps.rs` (merge, prune), `pipeline/src/embed.rs` (names), `pipeline/src/seg.rs` (`drop_self`), `pipeline/src/main.rs` (`SHOW_OBS`).

## The robot's own pixels

The two gripper jaws fill about a third of every wrist D435 photo, and the segmenter segments them like any object (ObjectSAM often with its highest scores, 0.7–0.9; FastSAM in several pieces per jaw). Such a mask covers a jaw and runs on into whatever lies beside it in the photo. `pam-arm` clears the jaw depth, so only the spill kept depth: the multi-tap, cables, box and calculator beside the jaw became one object that followed the arm (the live "radiator", 29 × 34 × 10 cm), and crops of the jaw itself were named "stapler".

`pam-arm` sends the rendered gripper pixels with each frame (the self mask, [docs/sim.md](sim.md)). Before a frame's masks reach the memory, `ondevice` splits the self mask into its connected parts (the two jaws) and drops a mask when its overlap with one part is at least half of the smaller of the two (`SELF_OVL` 0.5): a mask that covers a jaw and spills sideways, and a mask on a piece of a jaw, are the robot; an object mask that runs a few pixels onto a jaw edge stays. Jaw pixels inside an object's photo are painted grey (114) before the photo vector is computed. The `스트림 끝` log line counts the dropped masks.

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

The PC segments every frame with FastSAM-x on PAM's own CUDA kernels ([docs/gpu.md](gpu.md#segmentation-gpucudasegcu)), with TrackGraph's settings: long side 736, score > 0.55, box NMS IoU 0.85, masks at photo resolution. Each mask keeps its number within the frame (`Det::id`, score order), stored with the keyframe, so a later step can link masks between keyframes.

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

Model depth (DA3) smears object edges and the segmenter sometimes splits one object into two masks for a few frames. The memory handles the pieces in these steps.

1. **One frame, one object per mask** (`find`). Two masks from the same frame are two objects: an object that already took a detection in this frame takes no second one unless more than 60 % of its coarse cells overlap (`SHAPE_FIND_OVL`). Detections that spill onto a neighbour form their own piece, which the rules below either join or forget.
2. **Merge by completed volume** (`merge(shape)`). A piece whose points fall inside another object's completed shape joins it when the two were never in the same frame together, or were in the same frame in fewer than 10 % of the piece's observations (`TOGETHER_RARE`: the segmenter split one object for a few frames).
3. **Merge by look** (`merge(same look)`). Two touching pieces (boxes within 5 mm, `LOOK_GAP`) whose photo vectors (cosine ≥ 0.9, `BOX_COS`) and colour histograms (cosine ≥ 0.9) match, that were detected separately in fewer than half of the smaller piece's frames and fit one desk object together, are one object that model depth placed a few centimetres apart from different views.
4. **Keep neighbours apart.** Two objects that were in the same frame in at least 4 frames, and not rarely, and whose boxes are more than 15 mm apart (`SHAPE_APART_GAP`) are separate objects standing side by side; one's completed volume does not swallow the other. A printed box split into faces has touching boxes and still merges.
5. **Forget what the camera sees through** (`ghost`). Each object counts, over its whole life, the in-view frames in which most of its cells were seen empty (`vis_free`, the camera's depth reached past them) and those in which the depth landed on them (`vis_hit`). An object with at least 4 empty frames (`GHOST_FREE`) and no more hit frames than empty ones is model-depth bleed or a mask sliver and is deleted. A gone object that was detected in fewer than 8 frames (`GONE_BRIEF`), or seen empty at least as often as hit, is deleted too instead of staying as a gone object; a gone object seen longer stays gone so a later move can be linked to it. On the desk scan with model depth the first tape object was seen through in half its in-view frames (model depth presses the 26 mm tape into the desk) and was taking in the masks of the bowl beside it; forgetting it lets the later tape masks form the tape.
6. **Prune weak pieces.** An object seen fewer than `WEAK_OBS` times is deleted once it has been out of view for 8 segmentations when it is tiny (under 40 cells of 2 mm, `TINY_CELLS`), or when its detection score is low and its name is not sure (name share under 0.5, `NAME_SURE`) or it was seen at most 3 times. The age test also counts a stream whose clock went back (the pick stream after the scan in `pam-arm view`).

`view.json` lists an object from its 5th observation on (`SHOW_OBS`); younger objects stay in the memory and keep merging.

`PAM_PAIRDBG=1` logs, at the end of a run, every object's observation, frame and in-view empty / hit counts (`objdbg`) and every pair of objects within 10 cm with the values the merge uses (gap, shape cover both ways, frames together, photo and colour cosine, merged box). Each deleted ghost is logged as `ghost:`.

## Names

The object photo embedding (SigLIP 2) is compared with every name in `vocab/indoor.voc` (131 names, `vocab/indoor.txt`). The embedding is the weighted mean of every photo taken of the object (weight = pixels). A photo does not know size: a mug seen from above looks like a bucket or bowl, the front of a box like a book, envelope or poster. Each name has a usual size in `vocab/sizes.txt`: the longest side range, optionally the thinnest side range, and for flat things (`h<`) the highest height-to-width ratio. A name whose range does not fit the measured box loses `SIZE_W` (0.2) × ln(how far it is off) from its cosine. The lower end is loosened by 1.25 because model depth measures objects about 0.8 of their true size.

`vocab/indoor.txt` also holds general names (mug, cereal box, crayon box, smartphone, figurine, toy car, jar, vase, …) so a common object has a name that fits it.

A name whose share reaches 0.9 over at least five photos is locked (`name_locked` in `view.json`, kept across restarts); later views no longer change it. A lower bar locked wrong names (bowl → cardboard at 0.75, cereal box → ruler at 0.69; desk names 9/9 → 4/9).

`pam-arm check` judges names against `arm/scenes/names.txt` (accepted names per sim object, same sense as `arm/gate.sh`).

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

## Numbers with the fragment rules (2026-12-17, DA3 recordings, replays)

Found / extra / names right with model depth, before → after steps 1, 3 and 5:

| scene | found | extra | names |
|---|---|---|---|
| pick | 5/5 → 5/5 | 0 → 0 | 5/5 → 5/5 |
| desk | 9/10 → 10/10 | 0 → 0 | 7/9 → 8/10 |
| mix1 | 8/8 → 8/8 | 0 → 0 | 7/8 → 7/8 |
| mix2 | 7/7 → 7/7 | 3 → 2 | 5/7 → 5/7 |

True depth is unchanged (pick, desk, mix1 all found, no extra; mix2 6/7 with one extra).

Open: on mix2 with model depth the flower pot stays in two pieces, its front wall (94 observations) and its inside (14): the segmenter gives them separate masks in most frames and their colours differ, so no rule joins them. A sliver at the toaster's edge is forgotten as a ghost and found again near the end of the stream (7 observations).
