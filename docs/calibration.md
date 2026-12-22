# Wrist camera calibration

The camera pose of every wrist photo is FK of the joint values times the wrist camera in the MJCF. A real arm differs from the MJCF: joint zero offsets of a few degrees, the 3D-printed camera mount, the C270's focal length and principal point, and the time between the photo and the joint values. `arm/calib/so101.json` holds these values and `pam-arm` reads it for every real input (`--live`, `--replay`); `--calib <json>` reads another file. `--live` and `--replay` do not start without a calibration file. The simulator uses the MJCF as it is (it is the true arm there).

## What an uncalibrated arm costs

Measured in simulation on `desk.txt` (true objects unchanged, only the pose or intrinsics the pipeline believes are off):

| Error | Objects, horizontal | Map F-score 2 cm (model depth) | True-depth map, median distance to the true surface |
|---|---|---|---|
| none | 12 mm | 98 % | 2 mm |
| joint zeros −2.1 / −0.3 / −4.8 / +7.5° (lift, elbow, wrist flex, wrist roll) | 34 mm | 78 % | 37 mm |
| 1° on each joint | 28 mm | 91 % | 19 mm |
| focal length 10 % off | 13 mm | 96 % | 6 mm |
| camera mount pitched 2° | 9 mm | 95 % | 11 mm |

Model depth is fitted to the desk plane of the believed pose in every frame, so the desk itself stays flat and pose errors show up as displaced objects; the true-depth map shows the geometric error directly.

## The file

```json
{
  "joint_offset_rad": [0, lift, elbow, wrist_flex, wrist_roll, 0],
  "cam_pos": [x, y, z], "cam_xyaxes": [6 values],
  "K": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]], "size": [640, 480],
  "cam_lag_s": 0.23,
  "base_z_m": -0.0115,
  "hand_tilt_rad": [rx, ry, rz]
}
```

- `joint_offset_rad` is added to the joint values before FK.
- `cam_pos` / `cam_xyaxes` replace the MJCF wrist camera (gripper body frame); left out, the MJCF camera is used.
- `base_z_m`: how far the arm base stands above its place in the MJCF, in the world whose desk top is z = −0.015 m. Negative: the real desk is that much higher against the base than the model has it. The camera poses, the collision checks (a copy of the MJCF with the base moved, `kin/so101/*.base*mm.xml`, made when needed) and the drawn arm (`ondevice --arm-z`) all use it.
- `hand_tilt_rad`: how far the whole hand (gripper and camera together) leans at the wrist roll joint, as a rotation vector in the gripper body frame, applied after the roll. It goes into the same copy of the MJCF as `base_z_m`, so the gripper tip, the camera and the self mask all follow. Left out, 0.
- `K` is in OpenCV pixels for `size`. A photo whose aspect ratio differs from `size` is refused (a 16:9 mode crops the sensor, so the principal point and field of view differ); the camera server's default is 640 × 480 MJPEG (skillarm `servo/camera.cpp`).
- `cam_lag_s`: the joint values of a photo are taken from the camera server's `pos_at_frame` (the servo state interpolated at the frame's capture time, [real-arm.md](real-arm.md#camera-server)). Only when a server does not send it, the state at receive time − `cam_lag_s` is used; recordings use it too.

## Solving it (`pam-arm calib`)

```
pam-arm calib --live [--arm host:port] [--secs 180] [--out arm/calib/so101.json]
pam-arm calib <recording>... [--out arm/calib/so101.json]
```

1. Move the arm (by hand or teleoperation) to 20 or more poses over the textured desk: different heights, distances and directions, wrist turned both ways; hold each pose for about a second. `--live` only reads (`{"cmd":"state"}` and `frame`); it keeps a photo when the joints did not move since the previous photo (2 ticks) and the camera is more than 2 cm or 5° from the last kept pose, and writes them to `data/calib/rec_<time>/` (`steps.jsonl` + `f_<n>.jpg`).
2. The solver projects desk pixels of one photo (160 × 120 grey, every third pixel) through the desk plane (z = −0.015 m) into up to three neighbouring photos (camera 3–15 cm apart, view directions within 35°) and maximises the agreement of the desk texture, by coordinate descent over eight values: four joint zeros (lift, elbow, wrist flex, wrist roll; the shoulder pan zero turns the whole desk and cannot be seen), focal scale and three camera mount rotations (a small principal point shift makes almost the same photos as a mount rotation, so the principal point stays). The score is the sum over all sample pairs of a brightness agreement (each pair's brightness and contrast matched by median and median absolute deviation, differences cut at 2), so objects off the plane, which never agree, cannot pull the solution, and a value that pushes samples out of the overlap cannot win by raising the mean. Gripper pixels are left out.
3. With 30 Hz demo episodes (`meta.json`) among the recordings, it also scores the moving frames at lags 0–0.4 s and keeps the best as `cam_lag_s`.
4. It writes the file and prints the solved values and the score before and after.

Check: replay a recording with the new file and compare objects against the photos in the viewer.

## Depth camera (D435)

```
pam-arm calib --live [--arm host:port] --calib arm/calib/so101.json [--secs 180] [--out arm/calib/so101.json]
pam-arm calib <recording> --calib <start.json> [--out <json>]
```

With a depth camera server (`depth_bytes` in the frame header) the recording also keeps each photo's depth (`d_<n>.u16`, u16 mm aligned to the photo), and `pam-arm calib` solves from depth, so a plain white desk works:

1. `--calib` gives the camera: the factory `K` and the camera pose in the gripper frame from the mount drawing plus the camera's lens position (the D435 colour lens sits 32.2 mm to the camera's left of the body centre: left imager 17.5 mm, colour 14.7 mm beyond it, 4.2 mm behind the front glass). The camera pose stays as given.
2. Every 8th depth pixel between 0.1 and 0.6 m (gripper pixels left out) becomes a camera-frame point. The four joint zeros (lift, elbow, wrist flex, wrist roll) are solved by coordinate descent. The camera mount is not solved: its rotation about the optical axis trades against the wrist roll and its tilt against the wrist flex, and its sideways position slides without end under this score, so solving them gives photos that agree while the gripper (TCP) and the gripper mask turn away (wrist roll +14° against optical-axis roll −20°, the jaws left unmasked and registered as an object).
3. The score is the mean distance from each point to the nearest point of another pose (cut at 20 mm) plus the mean distance of the points near the desk to the desk plane z = −0.015 m (the height where the resting gripper touches the desk). The desk stays fixed: solving its height too moves the desk instead of the joint zeros. A first pass cuts the plane distance at 50 mm, so a start several centimetres off still has a slope to follow; a second pass cuts it at 10 mm.
4. It prints the height where most points lie (the desk as the start pose sees it) before and after.

The calibration solved this way on 2026-12-19 (replaced on 2026-12-22, next section) came from 84 still poses over the desk (30° left to 60° right, camera 13–24 cm above the desk, 30 of them with the shoulder reaching forward, lift 0 to +45°; three recordings): desk points 9.9 → 3.2 mm from the plane, points 1.73 → 1.60 mm from another pose's points (2.63 mm on the low poses with the lens placed at the body centre). Joint zeros moved by lift +4.5°, elbow −0.4°, wrist flex −0.3°, wrist roll −4.6°; the low poses alone give nearly the same (+4.9°, −0.1°, −1.7°, −4.4°), and the forward poses alone move them by under 1.4°. The gripper mask drawn with this file covers the jaws in the photos; with the lens at the body centre it misses them and covers desk where no gripper is.

### Joint zeros and base height (2026-12-22)

The camera mount was changed after the solve above, and the map showed objects thicker the more directions they were seen from. Measured on still poses over the desk with objects on it: SIFT matches between photos, lifted to 3D by the depth, should land on one world point.

| Joint zeros | Recording A (72 poses) | Recording B (30 poses) |
|---|---|---|
| before | 4.80 mm | 5.85 mm |
| solved on A only | 2.82 mm | 2.97 mm |
| solved on B only | 2.91 mm | 2.88 mm |
| solved on both (in use) | 2.81 mm | 2.95 mm |

Medians of the distance between matched points; a free rigid fit of each photo pair leaves 0.65–0.70 mm, the noise of the depth. What was found:

- The desk is 11.5 mm higher against the base than the model has it. The solver above ties the desk to z = −0.015 m with the base fixed, so it bent the joints to make up for that height. `base_z_m` is now solved too, together with the condition that the resting gripper touches the desk.
- Elbow and wrist flex moved most (−5.8° and +6.0°).
- Backlash is not the cause: the same pose reached from above and from below differs by under 1 mm in most cases.
- Bending of the arm under its weight, link lengths and joint sensor curvature improve the unseen recording by 0.2 mm at most; they are not in the file. About 2 mm above the depth noise stays unexplained.
- **Hand tilt, same evening.** By 22:00 the hand had come to lean 2.2° at the wrist roll joint, and points seen at different roll angles no longer met. The camera did not turn on its mount: the fixed jaw is at the same place in the photo as at noon (2 pixels off; a turned camera would move it about 24). 66 still poses with the roll spread over −90 to +5°, solved on half of them and measured on the other half (four splits): 6.0–6.3 mm with the noon values, 3.4–3.5 mm with the three tilt angles alone; also freeing the joint zeros gives no more. The tilt was the same 31 minutes later (under 1 mm). It is a loose seat, not a constant of the arm: after the screws of the roll horn are tightened, record again and set it back to 0 if it is gone.
- `pam-arm calib` does not solve the base height or the hand tilt yet (it keeps the file's values). This solve was done with a separate script on recordings of `pam-arm calib`'s format.

## Simulation check

A scene line `arm_error <lift> <elbow> <wrist flex> <wrist roll> <cam rx> <ry> <rz>` (degrees) makes the drawn arm differ from the MJCF. `pam-arm calib <scene.txt>` solves it from the scene's sweep; `pam-arm scan` of such a scene solves it from its own sweep first and streams with the solved values (`<stream folder>/calib.json`), as the real procedure would. `arm/scenes/desk_calib.txt` (the old arm's joint zeros plus a 1° camera mount error) is a gate row.

Where the believed and the true camera put the desk points under the photo centre and corners (`pam-arm calib <scene>` prints it):

| Scene | Before | After |
|---|---|---|
| `desk_calib.txt` | median 63.6 mm, p90 321.6 mm | median 7.6 mm, p90 25.3 mm |
| `desk.txt` (no error) | 0 | median 4.7 mm, p90 21.2 mm |

Wrist flex and the camera mount pitch both tilt the camera and trade against each other (solved −0.1° and 4.6° for −4.8° and 1.0°); the camera poses, not the split, are what the map uses. On an arm without error the solver still moves the lift by 1.4°, which is the floor of this method (objects off the desk plane).

