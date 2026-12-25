# How it works

## Data flow

```
pam-arm: input, camera pose, depth (live: reads joint states on 7755 and photos on 7756; or a recording; or a sim scene)
  pose: joint values at the photo's capture time (pos_at_frame; without it, receive time − calibrated lag)
        → calibration (arm/calib/so101.json), FK → wrist camera pose, gripper tip (kin)
  self mask: depth on the pixels of the gripper body, fixed jaw and moving jaw is cleared (arm/src/grip.rs)
  depth provider: the D435's own depth (real arm) · DA3 any-view (sim default: up to 8 photos + FK poses, scaled to the desk plane) · truth (sim)
        ▼ stream (photo + depth + pose + joints)
ondevice: object memory, point map, viewer (pipeline/, 8092)
  C-RADIOv4 → SAM 3 masks (point grid, no prompt): when the segmenter is free, live streams skip photos (docs/delay.md); a --no-drop replay segments all
  intruders: a hand or arm that enters a still view, and what it holds, is not taken as an object and its depth is cleared
  masks → points in the arm frame (desk bleed and flying depth left out) → added to the object memory (pipeline/src/maps.rs)
  names, search vectors: the siglip2-g head of the same RADIO pass, pooled per mask → name table (vocab/siglip2-g/indoor.voc), structure table (structural.voc)
        ▼ object memory
  empty places, taken by a person, moved-object links → "Removing and moving objects" below
  joining duplicates, forgetting ghosts (every 15 frames)
  point map: depth → chunked TSDF (pipeline/src/chunks.rs), 1 mm cells on the real arm, 2 mm in the sim; every shown object has its own fine points (owned.rs)
        ▼
  memory folder (docs/api.md): with --serve kept in memory and written to disk every second (changed files) and at the end (--save-every)
        ▼ viewer and query server (sgview)
```

## Removing and moving objects, and points of what passed by

The object memory (`Memory::check_missing`, `link_moved` in `pipeline/src/maps.rs`) and the point map (`pipeline/src/chunks.rs`) remove things by one principle: **only when the place was seen unhidden and the line of sight went through it to what is behind (the desk)**. What was not looked at, what is hidden, and what is nearer than the sensor can measure (0.18 m, `depth::NEAR`) is no evidence.

- **Empty-place evidence** (every segmented frame, every object in view). The object's cells (mean points of 6 mm cells, at most 2,000) are projected into the photo and compared with the depth there. Depth in front of the point is hidden (not counted), around it a hit, and beyond half of the way from the point to the desk along that line of sight free (for the whole object). A single cell is free when the measured surface lies behind it by more than twice the depth error (at least 1.5 cm), so the old front of an object that was pushed back a few centimetres is cleared too. Cells within twice the depth error of the desk (1.4 cm at 0.3 m) are not counted one by one, because the depth hardly changes when they are gone. The whole-object test needs an object that was not detected in this frame and at least 8 of its cells.
- **Clearing cells** (detected objects too). Free is counted once per camera place (moved by about 1 cm); a cell free three times in a row leaves the object, a hit starts again at 0. A lump joined with its neighbour, an object of which a part was taken, or the old place of a pushed object thus shrink on the empty side only. An object with no cell left higher than min(2 cm, ¾ of its height) above the desk is gone.
- **Gone.** +1 for a frame in which at least 70 % of the cells are free, −1 when at least half are hit, 0 when it is detected. A detection whose box touches the object's box within 1 cm counts as seen. At 3 or more the object leaves the desk when one of these holds:
  - two places: seen empty from two camera places more than 3 cm apart;
  - changed in front of one place: from the camera place (within 3 cm) where the object was seen, three empty frames in a row without a detection within 10 s after something covered it. With sensor depth five empty frames in a row do without the cover.

  Only objects seen at least four times are judged, and only on cells more than 12 % inside the picture edge. A piece that covers less than 30 % of a gone object's cells does not bring it back.
- **Empty places with model depth.** A depth model sometimes fills a visible object with the depth of the desk, so without sensor depth and without a hand that covered the object shortly before it takes twice as many empty frames (6, `MODEL_NEED_X`).
- **Low objects** (sensor depth). Objects whose cells all lie near the desk are judged by the mean extra depth beyond their cells: over half of the way to the desk from the place where the object was seen, over 70 % from other places, in five frames.
- **Objects without depth** (a black bolt, gloss). When less than half of a mask has depth and it is surrounded by desk, the mask is laid on the height of that desk (`desk_around`).
- **Taken by a person (`carried`).** Frames in which at least half of the object's cells in view fall on intruder pixels (hand, arm, what they hold) count as covered. An object whose place becomes empty within 10 s of that, or in front of a still camera, gets `state = "carried"`, otherwise `"gone"`. A carried object is not on the desk: it takes no part in grasping, matching and merging, and becomes `gone` when it does not appear elsewhere within 60 s (`CARRY_S`).
- **Hidden or not looked at.** An object with another one over it, out of the picture, too near or too far collects no evidence and stays.
- **Moved-object links.** How a carried or gone object is linked to one that appeared later: [identity.md](identity.md#moved-objects). The new object takes the old id and appearance records, and keeps the old place as `moved_from {pos}` (`view.json`; `moved_from_mm` in `pam-arm objects`).
- **Intruders (hand, arm).** While the camera stands still (5 mm, 0.01 in the rotation entries), pixels that newly lie more than 3 cm in front of the background depth and more than 3 cm above the desk, in a blob of at least 300 pixels connected to the picture edge. Depth alone finds them, without masks. A mask that touches the 8 pixels around them (what the hand holds or reaches for) belongs to them. Objects that were there from the start equal the background, and a moving camera takes a new background, so neither counts. Intruders do not become objects, and their depth with 8 pixels around is cleared for the object memory and the point map (a frame without segmentation uses intruder pixels up to 0.3 s old).
- **Points of what passed by (point map).** A point of a closed chunk that floats in front of the present depth is counted, and removed at three counts (every third frame, 0.18–3.5 m from the camera). The margin is 1.5 cm + 3 % of the depth, and 4 mm + 0.5 % on a fine map with sensor depth (`CARVE_FINE`). In the chunk being built the TSDF turns cells it looks through into free space.
- **Seeing a place again (point map).** A chunk that closes within 0.6 m and 25° of an earlier one gives that chunk only the points it does not have yet and disappears, so sweeping the same desk again does not add chunks and points each time.
- **Arm streams (frames with joint values).** The poses come from FK and are never corrected, so no frames are kept for rebuilding the map.
- **Scene graph and event log** (`pipeline/src/dyngraph.rs`, `events.jsonl`): [scene_graph.md](scene_graph.md). `pam-arm scan` measures from it how many seconds the map takes to follow a move (`moved.json`, [sim.md](sim.md)).
- **Saving** (`pipeline/src/out.rs`). Changed files are written to `.save.tmp/`, renamed to `.save/` and moved into place, so a crash leaves the old or the new version; a move that was cut short is finished at the next start. One map at a time writes a folder (`<folder>.lock`, freed when the process ends). A memory that cannot be read is moved to `<folder>_unreadable_<ms>`, and the viewer's reset moves the memory to `<folder>_before_reset_<ms>` (the last five are kept; `pam-arm live --undo-reset` brings the latest back).

### Taking over the memory after a restart

`ondevice` reads the `--out` folder of the last run at its start (`pipeline/src/restore.rs`): objects (points, fine points, name vectors with their weight, appearance records, photos, shape, mesh), desk cells seen bare, point-map chunks and `events.jsonl`, and goes on from there with the same ids. The poses come from the joint values, so the old map stays right as long as the arm's base stays where it was. An object read this way is `unconfirmed` until it is seen again, and its files stay until new ones are written. Objects the last run kept apart are not merged with each other. A reset and a `--loop` replay start with an empty memory.

## Object layer at desk scale (`map_frame` in `pipeline/src/main.rs`, `pipeline/src/maps.rs`)

- **Gripper pixels.** `pam-arm` clears the gripper's pixels (`kin::SelfMask`, 4-pixel cells, about 10 % of the photo in the sim) from the depth and sends them as the self mask, so no points travel with the camera. The true surface of the quality score leaves them out as well.
- **Near depth.** Object masks, occupancy grid, level and floor use depth from `--min-depth` on (0.1 m for the wrist camera, which sees object tops at 0.1–0.2 m).
- **Desk bleed.** Mask points below the desk or within 5 mm + 1 % of the distance above it stay out of the object.
- **Masks that spill onto a neighbour.** The points of a mask are split into parts linked through 1 cm cells. A part other than the largest is dropped when at least half of it lies in the coarse cells of another remembered object that shares less than 20 % of the largest part's cells: a mug's mask that also covers the side of a box 3 cm away does not make them one object. An object broken into parts by gaps in the depth keeps them all.
- **Size and place.** The size is the 5–95 % extent of the solid cells per axis (at least 1 cm), the place the middle of that box.
- **Identity, association, merging** (`ident.rs`, `same.rs`, `maps.rs`): [identity.md](identity.md#association-and-merge-mapsrs). The coarse cells they compare are 2 cm, because desk objects stand 10–15 cm apart.
- **Replays segment every frame.** With `--no-drop` nothing is skipped, so the result does not depend on the GPU's load.
- **Completed shape and mesh:** [shape.md](shape.md).
- **One room.** When the camera's path spans at most 1.5 m (a fixed arm), all floor in view is one room (`ONE_ROOM_SPAN` in `pipeline/src/rooms.rs`): otherwise the narrow gap hidden behind the arm's column reads as a door.

## Folders

| Folder | Content |
|---|---|
| `arm/` | `pam-arm`: wrist camera and joint values → scene stream, depth providers, simulated desk, scans, depth benchmark, checks, agent commands, real arm |
| `kin/` | MJCF body chain, FK and IK, wrist camera model, self mask |
| `gpu/` · `infer/` | own CUDA: C-RADIOv4, DA3, sim renderer (`gpu/`); SAM 3, shape completion (`infer/`) |
| `pipeline/` | `ondevice`: object memory, point map, scene graph, memory folder |
| `slam/` | tracking, scene stream format |
| `physics/` | physics engine, path planning (C++/CUDA) |
| `viewer/sgview/` · `common/` | viewer server and page, shared pieces |
