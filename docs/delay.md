# From photo to map: delay

How long it takes until the live map shows what the wrist camera sees, and what `ondevice` does to keep it short. This applies to live arm streams (`pam-arm live`, `--stream` with joint values and without `--no-drop`). A replay with `--no-drop` segments every chosen photo in order and gives the same map every time.

## Which photo is segmented

Segmentation takes almost all of the time (0.9–1 s a photo on an RTX 3060 used by nothing else, estimated; [sam3.md](sam3.md)). The map update and the viewer page take about 0.02 s. One photo is segmented at a time (`Driver` in `pipeline/src/main.rs`):

- **The newest photo waits.** A new photo replaces the one that waits for the segmenter.
- **A photo taken after the arm stops goes first.** When the arm has just stopped, or something changed in front of the resting arm, and the segmenter is busy with a photo taken in motion or with another look at a scene it already segmented, that run is given up between two layers or point batches (`Segmenter::stop`) and the new photo starts. The run after a given-up one always finishes.
- **Rest.** When the arm rests and 12 segmented photos in a row show the same scene, segmentation pauses and the GPU is free. One photo is still segmented every 10 s. Any change starts it again at once. While it pauses, once a second the objects of the last segmented photo count as seen (`last_seen`), and their places are checked with the new depth.

**Same scene** (`pipeline/src/still.rs`): camera pose within 1 mm and 0.2°, and no patch of four touching 8 × 8 pixel cells (about 12 × 12 mm at 0.3 m) whose brightness differs by more than 20 % or whose depth differs by more than 10 mm. The brightness of the two photos is first matched by the median ratio, because auto exposure changes it by a factor of 0.8 to 1.4 after a stop. In doubt the photo counts as changed and is segmented.

## How many looks an object needs

An object appears in the viewer after five detections, and disappears after its place was seen empty in five photos (three when a hand covered it). With one photo a second that is far longer than one segmentation.

Photos that arrive during a segmentation and show the same scene are used for the second count only (`Again::Twin`, at most two per segmentation): their depth is a new measurement of whether the place is empty, so a removed object goes after two segmentations. They do not count as detections: the masks of the same photo are no new evidence. Counting them as detections erases more true objects (last row below).

Real-time replays with recorded masks and 0.9 s a photo. *Changes*: the simulated `clutter` desk in front of a still camera, ten times objects are taken away and put back. *Sweep*: 67 stops of 3 s over `clutter` (18 objects) and over the same desk with four objects taken away, one moved and one added. "Wrong" counts viewer objects that match no true object or repeat one (mostly parts of an object).

| | Changes: gone after (median · 90 %) | shown after (median · 90 %) | wrong | Sweep: wrong | true objects erased | found |
|---|---|---|---|---|---|---|
| every photo segmented in turn (4 sweeps) | 5.4 s · 5.7 s | 2.5 s · 3.0 s | 35 | 21–25 | 1–3 | 14–15 of 18 |
| **as above (4 sweeps)** | **1.9 s · 2.0 s** | **1.8 s · 2.8 s** | 40 | 19–23 | 2–3 | 15 of 18 |
| same photos also counted as detections (1 sweep) | 2.8 s · 7.4 s | 1.0 s · 5.6 s | 39 | 34 | 5 | 16 of 18 |

The number of wrong objects varies by a few from run to run, since a real-time run picks different photos each time. In *Changes* the rule in use shows a few more wrong records than segmenting every photo in turn, for about the same time (2905 against 2810 object seconds): what is taken away and comes back within seconds gets a new record more often.

## Delay after the arm stops

Real-time replays of desk recordings:

| recording | stops | segmentation | median · 90 % · longest |
|---|---|---|---|
| `tour_1221` | 18 | 0.9 s (timed only) | 1.19 · 1.34 · 1.41 s |
| `chain1` | 17 | 0.9 s (timed only) | 1.20 · 1.29 · 1.43 s |
| `fastsweep2` | 6 | 0.9 s (timed only) | 1.19 · 1.23 · 1.23 s |
| `tour_1221` | 18 | on the GPU, shared with the live server and other work, 3.5 s | 4.4 to 5.1 s · 5.1 to 5.6 s · never (1 stop never mapped) |

A stop whose pose never reached the map counts as slower than every other one ("never"). Every row is one replay: a difference of 0.1 s says nothing.

About 0.2 s of it is the arm still settling, measured from the moment the joints slow below 0.05 rad/s. The rest is one segmentation.

## Measure it

```
# real time, with the segmenter; the log has one line per photo and stage
target/release/ondevice --stream data/bench/desk/tour_1221.mmf --stream-rate 1 --scene-vox 0.001 --floor-z -0.015 --min-depth 0.1 --max-depth 1.2 --serve 18092 --out <dir> --delay-log <log>
target/release/delaybench data/bench/desk/tour_1221.mmf <log> -v

# the same without a GPU: 900 ms a photo, no masks
target/release/ondevice --stream <file.mmf> --stream-rate 1 --seg sim:900 --embed off --complete off --serve 18092 --out <dir> --delay-log <log>

# without a GPU but with real masks: keep them once, then replay with the same --every
target/release/ondevice --stream <file.mmf> --every 3 --no-drop --floor-z -0.015 --min-depth 0.1 --max-depth 1.2 --seg-cache <store> --out <dir>
target/release/ondevice --stream <file.mmf> --stream-rate 1 --every 3 --floor-z -0.015 --min-depth 0.1 --max-depth 1.2 --seg sim:900:<store> --embed off --complete off --serve 18092 --out <dir> --delay-log <log>

# every photo in turn and without waiting: the same store with --no-drop gives the same map each time, on the CPU, for any --every that is a multiple of the store's
target/release/ondevice --stream <file.mmf> --every 6 --no-drop --floor-z -0.015 --min-depth 0.1 --max-depth 1.2 --seg sim:0:<store> --embed off --complete off --out <dir>
```

`delaybench` finds the stops in the joint values of the recording and prints, per stop, the time from the stop until a map made from a photo of that pose is in the viewer, split into waiting for the photo, queue, segmentation, map and view. Its median, 90 % and longest are over all stops, those that never reached the map included; the mean and the shares are of the mapped ones. The log also has a line whenever an object appears in the viewer, changes its state or leaves (`obj:<id>:<state>:<x,y,z mm>`).
