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
| `imu_cam_calib.yaml` | `T_cam_imu` (vectornav → colour optical) from the recording's `/tf_static`, the same chain as the calibration of the LiDAR map; `timeshift_cam_imu` = its `img_time_offset` (0.0113 s) |

With `--imu-csv` the tracker levels the first frame with the IMU's gravity (the colour camera stands 4.2° off upright) and marks the stream `GRAVITY`, so the memory keeps the tracker's level.
The replay starts at the first frame that has 40 IMU samples before it (the recorded IMU starts 0.12 s after the camera, so the first 5 frames are skipped), as a live run starts the IMU reader before the camera.
`--floor-z -0.91` is the floor in the tracking frame: the colour camera is 0.910 m above `base_link`, and the VLP-16 scans put `base_link` on the floor.
With `--slam`, `--floor-z` names the scene graph's support surface `floor`.
On the rolling trolley the mapped camera height is the floor check: with the IMU it is 0.91 m at the start and the end (median 0.912 m; 0.85–1.16 m in 400–480 s, where tracking breaks into new map fragments); camera-only, the map leans 4.2° and the height runs 1.21–1.45 m above a floor guessed at 1.40 m below the camera.
While the trolley moves, the sent poses lean away from the IMU's gravity: the tracker itself stays within 1–2°, the map correction after loop closures and map joins adds up to 8–13° (`ondevice slam … --stats`, columns `tilt_deg` and `tilt_map`).
The floor is in view only 2.5–3.5 m ahead (bottom image rows, about 20 % of the frames), so at that lean it lands 0.3–0.5 m off the floor band and the map shows little floor.
The top image row reaches 2.4 m above the floor at 3.5 m depth, so a ceiling higher than that is out of view.

## The reference (`data/real/lab1126/lidar/`, not in git)

The recording `data/real/lab1126` is the D435 of a trolley pushed through one floor of the lab building (608 s at 10 Hz, stationary for the first ~150 s).
The same recording holds the VLP-16 scans, and the same floor was mapped with the LiDAR the day before (a point map in 0.10 m cells, z above the floor, and the outlines of the rooms; not public).

| file | content |
|---|---|
| `traj.txt` | TUM, OpenCV colour camera → reference frame, one row per LiDAR scan (6,007 rows) |
| `map.bin` | `u32 n` + `n × f32 xyz`: this recording's scans placed with `traj.txt`, one mean point per 5 cm cell seen by at least 2 scans (532,242 points) |
| `free.bin` | `f32 cell` + `u32 n` + `n × i16 xyz` cell index: 10 cm cells LiDAR rays passed through at least 3 times and hit at most 30 % as often (218,459 cells) |
| `rooms.json` | the 20 rooms of the floor from the LiDAR map (outline points, same frame) |

How it was made: every scan was located in the LiDAR map of the day before by point-to-plane ICP (x, y and heading; tilt and height fixed to the stationary start, as the trolley rolls on a flat floor), starting from the previous scan's pose moved by the scan odometry (KISS-ICP).
89 % of each scan's points lie within 10 cm of the prior map on average (1 % of scans below 47 %; 52 scans at 184–190 s fall back to the odometry).
The camera pose is the scan pose times the LiDAR → colour optical transform of its calibration (time offset not applied).
The reference frame is the frame of the LiDAR map: z = 0 is the floor.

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

Measured 2026-12-19, camera only (no IMU). Runs are not bit-repeatable (threads, GPU timing), so two runs:

| | run 1 | run 2 |
|---|---|---|
| mapped frames (of 6,007 reference frames) | 2,611 | 2,741 |
| windows 330–480 s mapped | 1,199 / 1,482 | 1,198 / 1,482 |
| ATE RMSE (m) | 0.339 | 0.228 |
| precision 10 cm | 0.779 | 0.812 |
| completeness 10 cm | 0.698 | 0.764 |
| F 10 cm | 0.736 | 0.787 |
| wall off 10–50 cm | 0.212 | 0.311 |
| room R6 completeness 10 cm | 0.77 | 0.78 |
| live objects | 199 | 196 |

The SLAM opens a new map at 315 s that a loop closure joins to the first one only at 500 s. The memory keeps the frames of a map that is not joined yet aside and puts them in at the corrected poses when it is joined; that is where the frames of 330–480 s and room R6 come from.

What limits the scores:
- The start room is turned against the rest. The SLAM's heading drifts by about 10° in the first 30 s of motion (146–180 s), and the start view is not seen again, so no loop closure brings it back: the stationary start sits 0.5–1.2 m off after alignment, and room R8 is turned 4–5°.
- Joining a 150 s map makes the next rebuild long (100–112 s, almost all of it rebuilding objects), and at the recorded rate the memory drops more late frames meanwhile (870–990): most frames of 510–570 s never reach the map. The point map and the path are not affected; objects seen only then are.
- About 20 % of the map points sit 10–50 cm off the LiDAR surface, a third of the wall points: doubled walls from the heading drift.
