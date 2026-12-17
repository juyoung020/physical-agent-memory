# Object identity and names

How the memory keeps one entry per real object and picks its name. Code: `pipeline/src/maps.rs` (merge, prune), `pipeline/src/embed.rs` (names), `pipeline/src/main.rs` (`SHOW_OBS`).

## Fragments

Model depth (DA3) smears object edges and the segmenter sometimes splits one object into two masks for a few frames. The memory handles the pieces in three steps.

1. **Merge by completed volume** (`merge(shape)`). A piece whose points fall inside another object's completed shape joins it when the two were never in the same frame together, or were in the same frame in fewer than 10 % of the piece's observations (`TOGETHER_RARE`: the segmenter split one object for a few frames).
2. **Keep neighbours apart.** Two objects that were in the same frame in at least 4 frames, and not rarely, and whose boxes are more than 15 mm apart (`SHAPE_APART_GAP`) are separate objects standing side by side; one's completed volume does not swallow the other. A printed box split into faces has touching boxes and still merges.
3. **Prune weak pieces.** An object seen fewer than `WEAK_OBS` times is deleted once it has been out of view for 8 segmentations when it is tiny (under 40 cells of 2 mm, `TINY_CELLS`), or when its detection score is low and its name is not sure (name share under 0.5, `NAME_SURE`) or it was seen at most 3 times. The age test also counts a stream whose clock went back (the pick stream after the scan in `pam-arm view`).

`view.json` lists an object from its 5th observation on (`SHOW_OBS`); younger objects stay in the memory and keep merging.

`PAM_PAIRDBG=1` logs, at the end of a run, every pair of objects within 10 cm with the values the merge uses (gap, shape cover both ways, frames together, photo and colour cosine, merged box).

## Names

The object photo embedding (SigLIP 2) is compared with every name in `vocab/indoor.voc` (129 names, `vocab/indoor.txt`). A photo does not know size: a mug seen from above looks like a bucket or bowl, the front of a box like a book, envelope or poster. Each name has a usual size in `vocab/sizes.txt`: the longest side range, optionally the thinnest side range, and for flat things (`h<`) the highest height-to-width ratio. A name whose range does not fit the measured box loses `SIZE_W` (0.2) × ln(how far it is off) from its cosine. The lower end is loosened by 1.25 because model depth measures objects about 0.8 of their true size.

`vocab/indoor.txt` also holds general names (mug, cereal box, figurine, toy car, jar, vase, …) so a common object has a name that fits it.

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

Open: mix2 keeps a large ghost next to the bowl (95 observations) and two pieces next to other objects that are seen together in many frames.
