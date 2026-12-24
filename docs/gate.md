# Map and object regression gate

`arm/gate.sh` runs `pam-arm scan` per scene, which renders the sweep and builds the exact-depth and model-depth memories with `ondevice`
on ports 18492/18493. It then reads `check.json` and `quality/quality.json`, prints one table and checks it against the pass rule below.
It deletes the two streams of each scene after measuring (0.4–1 GB per scene; set `KEEP=1` to keep them).
Each run scans under its own name `gate_<scene>_<TAG>` (`TAG` defaults to the start time and process id), so runs side by side never share streams or memories. The memories stay as `data/memory/gate_<scene>_<TAG>_{gt,model}` and the table as `data/gate/<time>.tsv`; without `KEEP=1` a run deletes only the streams it wrote.

```
ONDEVICE_MODELS=C:/ondevice/models arm/gate.sh                    # every scene in the baseline table
ONDEVICE_MODELS=C:/ondevice/models BIN=<build>/release arm/gate.sh desk
```

Run it with the GPU otherwise idle: with the GPU shared, the object numbers move.

**Pass rule** (compared with the baseline table below, per scene and depth). The baseline numbers are in `arm/gate_baseline.tsv` (`BASE=` picks another file).
`arm/gate.sh` prints one `REGRESSED` line per row that breaks a rule and one `FAIL` line per scan or depth without results, and then exits 1; with every row passing it exits 0:

| check | requirement |
|---|---|
| map acc. median mm | no more than baseline + 0.2 |
| map completeness 2 cm | at least baseline − 0.005 |
| map F 2 cm | at least baseline − 0.005 |
| found | at least baseline |
| extra | no more than baseline |
| names ok | at least baseline − 1 (names vary from run to run) |
| xy err mm | no more than baseline + 3 |
| height err mm | no more than baseline + 3 |

## Baseline (`arm/gate_baseline.tsv`)

Measured on master `567e760` with the segmenter used before RADIO → SAM 3, 2026-12-21, GPU shared with another `ondevice`; a new baseline with the present segmenter is open.

Yardstick: map completeness and F against the true surface the sweep saw within 0.1–1.2 m, keeping only surfaces that pass the point map's facing rule (`slam::stream::facing`).
The scan photos look like the C270 and the joint values carry up to ± 15 ms of timing error (docs/sim.md, One-command scan); `still` holds the camera still and `desk_calib` is an arm whose joint zeros and camera mount differ from the MJCF, calibrated from its own sweep (docs/calibration.md).
On `desk`, without the C270 look and the timing error the rows are the earlier ones (gt 9/10 · 12 mm · F 0.998, model 10/10 · 12 mm · F 0.980); the timing error alone takes gt completeness to 0.95, the C270 look alone takes model F to 0.94 and points off the desk area from 1 % to 5 %.

| scene | depth | found | extra | xy err mm | height err mm | names ok | map acc. median mm | map completeness 2 cm | map F 2 cm | map points |
|---|---|---|---|---|---|---|---|---|---|---|
| desk | gt | 10/10 | 0 | 10 | 8 | 9/10 | 2.0 | 0.996 | 0.998 | 485,745 |
| desk | model | 10/10 | 0 | 15 | 16 | 6/10 | 2.3 | 0.980 | 0.971 | 510,106 |
| ring | gt | 9/10 | 7 | 33 | 16 | 4/9 | 2.1 | 0.966 | 0.983 | 582,204 |
| ring | model | 8/10 | 6 | 40 | 15 | 3/8 | 2.5 | 0.768 | 0.816 | 567,505 |
| mix1 | gt | 7/8 | 1 | 8 | 5 | 5/7 | 2.0 | 0.999 | 1.000 | 485,387 |
| mix1 | model | 7/8 | 3 | 9 | 11 | 5/7 | 2.3 | 0.977 | 0.958 | 496,856 |
| mix2 | gt | 6/7 | 2 | 22 | 7 | 2/6 | 2.0 | 0.996 | 0.998 | 585,573 |
| mix2 | model | 7/7 | 4 | 21 | 15 | 4/7 | 2.5 | 0.983 | 0.958 | 663,553 |
| still | gt | 3/4 | 0 | 11 | 8 | 3/3 | 1.9 | 0.998 | 0.999 | 203,868 |
| still | model | 2/4 | 0 | 22 | 27 | 2/2 | 2.1 | 0.922 | 0.931 | 176,390 |
| desk_calib | gt | 9/10 | 6 | 12 | 10 | 8/9 | 6.1 | 0.941 | 0.969 | 506,712 |
| desk_calib | model | 10/10 | 4 | 13 | 13 | 5/10 | 2.3 | 0.956 | 0.957 | 550,838 |
| clutter | gt | 14/18 | 0 | 19 | 11 | 9/14 | 2.1 | 0.909 | 0.952 | 644,692 |
| clutter | model | 10/18 | 3 | 30 | 23 | 6/10 | 2.3 | 0.861 | 0.890 | 699,727 |
| gaps | gt | 10/15 | 1 | 13 | 9 | 7/10 | 2.0 | 0.902 | 0.949 | 667,737 |
| gaps | model | 11/15 | 0 | 24 | 20 | 6/11 | 2.1 | 0.873 | 0.923 | 707,061 |

Missed objects: ring gt: toaster, backpack, bowl (out of reach); ring model: the same plus the pan. mix1 model: the pan. still model: the tape. desk_calib model: the crayons.

"names ok" counts the found objects whose name fits the truth (`accept()` in `arm/gate.sh`, which also takes the nearest words in `vocab/indoor.txt`).
The names vary from run to run. Two desk-gt runs gave the mouse as "mouse" and as "charger", and the crayons as "envelope" and as "paper towel".
Allow ±1 on names.

## Pairs kept apart

`pam-arm check <scene> <memory>` also counts whether touching objects stayed apart (`apart` in `check.json`, `arm/src/apart.rs`). Every point of every shown record goes to the nearest true surface within 2 cm (12,000 samples per object):

| value | counted as |
|---|---|
| touching pair | two true objects whose surfaces come within 10 mm |
| merged pair | one record has at least half of the mapped points of both |
| missing object | no record has most of its points on it: `merged` (inside another's record), `unseen` (fewer than 60 points in the whole map), `spread` |
| split pieces | records beyond the first that mostly show the same object |
| ghost | a record with most of its points near no true object |
| mixed record | more than 10 % of its points on other objects |

`found` pairs a record with any true object within 8 cm, so a second record of a neighbour can stand in for a missing object; these counts do not have that gap. With `--dets <file>` (`PAM_DETS`, [identity.md](identity.md#an-object-standing-on-a-flat-one)) each merged pair also says how its points came in: one mask over both, a mask that joined the wrong record, or a merge of two records.

Scenes for this: `on_book` (things of one colour on a book, a phone, a box, a sheet of paper), `touch_a` and `touch_b` (pairs side by side and on top of each other; kept out of tuning).
