# Real-recording benchmark (LiDAR reference)

`realbench` scores what `ondevice` builds from a real RGB-D recording — the camera path, the point map and the object memory — against a LiDAR reference of the same recording.
It is separate from the regression gate (`arm/gate.sh`) and from the simulated object benchmark (`pam-arm bench`, `docs/bench.md`).

```bash
# build the memory from the recording at the recorded rate (the user's path)
target/release/ondevice --slam "--tum data/real/lab1126 --rate 1 --imu-csv data/real/lab1126/imu0.csv --imu-calib data/real/lab1126/imu_cam_calib.yaml" --every 1 --max-depth 3.5 --floor-z -0.91 --out data/memory/lab
# score it: table on screen, data/memory/lab/realbench.json and realbench.png
target/release/realbench data/memory/lab [--ref data/real/lab1126/lidar] [--tum data/real/lab1126] [--window 30] [--max-depth 3.5]
```

## Gravity and floor height (`data/real/lab1126/`, not in git)

The camera does not see the floor within 3.5 m in this recording (the trolley stands facing a desk for the first 150 s, and the corridor floor starts beyond the depth range), so the memory's floor-plane levelling and floor-height probe get no samples.
Gravity and the floor height come from the trolley:

| file | content |
|---|---|
| `imu0.csv` | `/vectornav/imu` of the recording (100 Hz, frame `vectornav`): `t_ns, gyro xyz (rad/s), acc xyz (m/s²)`, header stamps on the clock of `rgb.txt` |
| `imu_cam_calib.yaml` | `T_cam_imu` (vectornav → colour optical) from the recording's `/tf_static`, the same chain as `calib_refined.yaml` of the 2026-11-25 map; `timeshift_cam_imu` = its `img_time_offset` (0.0113 s) |

With `--imu-csv` the tracker levels the first frame with the IMU's gravity (the colour camera stands 4.2° off upright) and marks the stream `GRAVITY`, so the memory keeps the tracker's level.
The replay starts at the first frame that has 40 IMU samples before it (the recorded IMU starts 0.12 s after the camera, so the first 5 frames are skipped), as a live run starts the IMU reader before the camera.
`--floor-z -0.91` is the floor in the tracking frame: the colour camera is 0.910 m above `base_link`, and the VLP-16 scans put `base_link` on the floor.
With `--slam`, `--floor-z` names the scene graph's support surface `floor`.
On the rolling trolley the mapped camera height is the floor check: with the IMU it is 0.91 m at the start and the end (median 0.912 m; 0.85–1.16 m in 400–480 s, where tracking breaks into new map fragments); camera-only, the map leans 4.2° and the height runs 1.21–1.45 m above a floor guessed at 1.40 m below the camera.
While the trolley moves, the sent poses lean away from the IMU's gravity: the tracker itself stays within 1–2°, the map correction after loop closures and map joins adds up to 8–13° (`ondevice slam … --stats`, columns `tilt_deg` and `tilt_map`).
The floor is in view only 2.5–3.5 m ahead (bottom image rows, about 20 % of the frames), so at that lean it lands 0.3–0.5 m off the floor band and the map shows little floor.
The top image row reaches 2.4 m above the floor at 3.5 m depth, so a ceiling higher than that is out of view.

## The reference (`data/real/lab1126/lidar/`, not in git)

The recording `data/real/lab1126` is the D435 of the trolley recording `trolley_live_20261126_184527` (608 s at 10 Hz, 3F of the lab building, stationary for the first ~150 s).
The same recording holds the VLP-16 scans, and the lab floor is in the 2026-11-25 LiDAR map of that building (`maps/trolley_20261125_194047_map` of `neoul-ro/meridian`: `segments_3F.pcd`, 0.10 m cells, z above the floor, and `rooms.json`).

| file | content |
|---|---|
| `traj.txt` | TUM, OpenCV colour camera → reference frame, one row per LiDAR scan (6,007 rows) |
| `map.bin` | `u32 n` + `n × f32 xyz`: this recording's scans placed with `traj.txt`, one mean point per 5 cm cell seen by at least 2 scans (532,242 points) |
| `free.bin` | `f32 cell` + `u32 n` + `n × i16 xyz` cell index: 10 cm cells LiDAR rays passed through at least 3 times and hit at most 30 % as often (218,459 cells) |
| `rooms.json` | the 20 rooms of 3F from the 2026-11-25 map (outline points, same frame) |

How it was made: every scan was located in the 2026-11-25 3F map by point-to-plane ICP (x, y and heading; tilt and height fixed to the stationary start, as the trolley rolls on a flat floor), starting from the previous scan's pose moved by the scan odometry (KISS-ICP).
89 % of each scan's points lie within 10 cm of the prior map on average (1 % of scans below 47 %; 52 scans at 184–190 s fall back to the odometry).
The camera pose is the scan pose times the LiDAR → colour optical transform of `calib_refined.yaml` (time offset not applied).
The reference frame is the frame of the 2026-11-25 map: z = 0 is the floor.
The earlier reference `data/slampose/lidar_ref.txt` (KISS-ICP alone) differs from this one by 0.20 m RMSE (0.50 m max); its accumulated map shows doubled walls, so it is not used here.

## Metrics

Alignment: the frames the memory put into its map (`poses_map.txt`, final positions after loop closures) are paired with the reference camera pose interpolated at the same time (0.25 s gap at most), and one SE(3) (Horn) maps the memory frame onto the reference.
The same transform moves the point map and the objects.

| part | metric | definition |
|---|---|---|
| path | ATE RMSE · median · max | aligned position error of the mapped frames |
| | RPE 1 s | relative motion over 1 s (± 0.15 s) against the reference: translation (cm) and rotation (°), RMSE and max |
| | Sim(3) scale | least-squares scale of the same alignment (for reference; 1 = no scale error) |
| | sent poses | `poses_est.txt` (what the viewer got live), aligned on its own |
| | windows | the same per 30 s, with how far the reference moved and how many frames the memory mapped out of the reference frames; a window with no mapped frames is a gap in the map |
| map | surface distance | every map point (chunk surface points and object points) → nearest reference point within 50 cm; where the reference neighbourhood (15 cm) is planar, the distance along its normal, less the up to 4 cm a 5 cm cell mean can sit beside the surface |
| | precision 5 / 10 cm | points within 5 / 10 cm, over points with a reference within 50 cm or in LiDAR free space |
| | off 10–50 cm | points 10–50 cm from the surface: doubled or twisted surfaces |
| | in free space | points with no reference within 50 cm in a cell LiDAR rays passed through: surfaces that are not there |
| | unverified | points with no reference within 50 cm outside free space (LiDAR did not see that place) |
| | wall off 10–50 cm | the same off-surface share for points next to a vertical reference plane (\|n_z\| < 0.3) 0.3–2.0 m above the floor |
| | completeness 5 / 10 cm | reference points the camera measured (once per second: reference pose, inside the image, within `--max-depth`, the depth pixel within 5 cm + 3 % of the range) with a map point within 5 / 10 cm |
| | F 5 / 10 cm | harmonic mean of precision and completeness |
| rooms | per room | the same per room (smallest convex hull of the room's outline points that holds the point; rooms whose hull is over twice their area, such as an L-shaped corridor, are left out), and a 2D fit of the room's wall points to the reference walls: yaw (°) and shift (cm) of the room against the reference |
| objects | floating | live objects whose points' median surface distance is over 20 cm |
| | in free space | live objects with more than half of their points in LiDAR free space |
| | ghosts | from `events.jsonl`: objects forgotten within 10 s of appearing, how many of them were forgotten together with 5 or more others at the same frame time (a rebuild that put the object back under a new id), their median life, and whether their last position was within 20 cm of a reference surface |

`realbench.png` is the top view at 2.5 cm per pixel, points 0.1–2.2 m above the floor: reference grey, map points green (≤ 5 cm), yellow (≤ 10 cm), red (10–50 cm), magenta (free space), light blue (unverified); reference path blue, memory path orange; room hulls black.

## Results

### master b8cb6dc (2026-12-19)

| | value |
|---|---|
| mapped frames | 1,537 of 6,007 reference frames; none in 330–480 s |
| ATE RMSE · median · max | 0.243 · 0.156 · 0.626 m |
| RPE 1 s | 5.4 cm · 2.4° (max 15.0°) |
| Sim(3) scale | 0.959 |
| sent poses ATE RMSE · max | 0.473 · 3.57 m |
| map points | 4,697,352 (2,944,078 chunk surface points) |
| surface distance median · p90 | 3.5 · 16.6 cm |
| precision 5 / 10 cm | 0.639 / 0.812 |
| off 10–50 cm (all · walls) | 0.188 · 0.363 |
| completeness 5 / 10 cm | 0.239 / 0.364 |
| F 5 / 10 cm | 0.348 / 0.503 |
| live objects · floating · in free space | 95 · 4 · 0 |
| ghosts (forgotten < 10 s) | 165 of 618 objects that appeared (median life 5.4 s); 94 forgotten in a rebuild batch; 150 on a reference surface |

| window (s) | 0–150 | 150–180 | 180–210 | 210–240 | 240–270 | 270–300 | 300–330 | 330–480 | 480–510 | 510–540 | 540–608 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ATE RMSE (m) | 0.54–0.62 | 0.15 | 0.25 | 0.23 | 0.16 | 0.22 | 0.32 | no frames | 0.23 | 0.10 | 0.09 |
| RPE 1 s max (°) | 2.6 | 4.1 | 7.1 | 7.9 | 8.9 | 7.4 | 6.2 | — | 1.4 | 15.0 | 3.7 |

| room | points | median cm | within 10 cm | wall off 10–50 cm | completeness 10 cm | yaw | shift |
|---|---|---|---|---|---|---|---|
| R8 (start room) | 2,062,797 | 3.5 | 0.81 | 0.16 | 0.73 | 1.4° | 10 cm |
| R7 | 637,637 | 3.5 | 0.82 | 0.47 | 0.28 | −3.6° | 36 cm |
| R20 (corridor) | 1,122,248 | 3.0 | 0.93 | 0.12 | 0.58 | 0.0° | 7 cm |
| R6 | 132,121 | 6.6 | 0.63 | 1.00 | 0.08 | — | — |

What it shows:
- The largest fault was a hole: the SLAM opened a new map at 315 s that was not joined to the first map until 500 s, and in camera-only mode the frames of a not-yet-joined map were sent as provisional poses only; the memory neither mapped nor kept them, so when the map was joined the 150 s (all of room R6) never came back. Completeness 0.36 was mostly this (fixed below).
- The start (0–150 s, stationary) sits 0.6 m off once the rest is aligned: the memory puts the start and end views 0.10 m apart, the LiDAR 0.44 m apart and 12° more turned.
- The camera height drifts by 0.36 m over the run on a flat floor (1.14–1.50 m), so floors and desk tops do not lie on one plane.
- Room R7 is turned 3.6° and shifted 36 cm against the reference; walls there are doubled (47 % of wall points 10–50 cm off).
- A quarter of all objects that appeared were forgotten within 10 s; almost all of them sat on real surfaces, so they are short-lived duplicates, not floating noise. 94 of the 165 went in rebuild batches (the rebuilt memory replaced them under new ids), the rest one by one.

### Frames of a not-yet-joined map are held (this branch)

The SLAM now holds the frames of a new map that is not joined yet in camera-only mode too (as it already did with the IMU): the memory keeps them aside and puts them in at the corrected poses when a loop closure joins the map.
Runs are not bit-repeatable (threads, GPU timing), so two runs each:

| | master run 1 | master run 2 | held run 1 | held run 2 |
|---|---|---|---|---|
| mapped frames | 1,537 | 1,322 | 2,611 | 2,741 |
| windows 330–480 s mapped | 0 / 1,482 | 0 / 1,482 | 1,199 / 1,482 | 1,198 / 1,482 |
| ATE RMSE (m) | 0.243 | 0.264 | 0.339 | 0.228 |
| precision 10 cm | 0.812 | 0.828 | 0.779 | 0.812 |
| completeness 10 cm | 0.364 | 0.378 | 0.698 | 0.764 |
| F 10 cm | 0.503 | 0.519 | 0.736 | 0.787 |
| wall off 10–50 cm | 0.363 | 0.191 | 0.212 | 0.311 |
| room R6 completeness 10 cm | 0.08 | 0.09 | 0.77 | 0.78 |
| live objects | 95 | 89 | 199 | 196 |

What is left:
- The start room is turned against the rest. The SLAM's heading drifts by about 10° in the first 30 s of motion (146–180 s), and the start view is not seen again, so no loop closure brings it back: the stationary start sits 0.5–1.2 m off after alignment, and room R8 is turned 4–5°.
- Joining a 150 s map makes the next rebuild long (100–112 s, almost all of it rebuilding objects), and at the recorded rate the memory drops more late frames meanwhile (870–990 against 560): most frames of 510–570 s never reach the map. The point map and the path are not affected; objects seen only then are.
- About 20 % of the map points still sit 10–50 cm off the LiDAR surface, a third of the wall points: doubled walls from the heading drift.
