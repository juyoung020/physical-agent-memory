# Object identity and names

How the memory keeps one entry per real object and picks its name. Code: `pipeline/src/maps.rs` (merge, prune), `pipeline/src/embed.rs` (names), `pipeline/src/main.rs` (`SHOW_OBS`).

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
