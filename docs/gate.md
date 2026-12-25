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
`arm/gate.sh` prints one `REGRESSED` line per row that breaks a rule one `FAIL` line per scan or depth without results and one `NO BASELINE` line per row the baseline table does not have, and then exits 1; with every row passing it exits 0:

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

Measured 2026-12-25 with the RADIO → SAM 3 segmenter: the gate's streams replayed with its `ondevice` arguments (shape completion on) from stored masks (`--seg-cache`), then `pam-arm check` and `pam-arm quality`. The two `desk_calib` rows are older (another segmenter): on the present `desk_calib` render the calibration solver ends at a focal scale of 0.37, and the map from that camera finds 1 of 10 (gt) and 6 of 10 (model), so that scene fails the gate.

Yardstick: map completeness and F against the true surface the sweep saw within 0.1–1.2 m, keeping only surfaces that pass the point map's facing rule (`slam::stream::facing`).
The scan photos look like the C270 and the joint values carry up to ± 15 ms of timing error (docs/sim.md, One-command scan); `still` holds the camera still and `desk_calib` is an arm whose joint zeros and camera mount differ from the MJCF, calibrated from its own sweep (docs/calibration.md).
On `desk`, the timing error alone takes gt completeness to 0.95, the C270 look alone takes model F to 0.94 and points off the desk area from 1 % to 5 %.

| scene | depth | found | extra | xy err mm | height err mm | names ok | map acc. median mm | map completeness 2 cm | map F 2 cm | map points |
|---|---|---|---|---|---|---|---|---|---|---|
| desk | gt | 10/10 | 5 | 9 | 8 | 10/10 | 2.0 | 0.997 | 0.999 | 411,455 |
| desk | model | 10/10 | 13 | 12 | 15 | 10/10 | 2.1 | 0.977 | 0.977 | 397,196 |
| ring | gt | 8/10 | 9 | 33 | 12 | 4/8 | 2.2 | 0.952 | 0.976 | 406,204 |
| ring | model | 8/10 | 11 | 28 | 22 | 4/8 | 2.2 | 0.752 | 0.804 | 406,498 |
| mix1 | gt | 8/8 | 8 | 12 | 15 | 6/8 | 2.0 | 0.991 | 0.996 | 365,554 |
| mix1 | model | 8/8 | 10 | 19 | 15 | 7/8 | 2.0 | 0.939 | 0.963 | 367,631 |
| mix2 | gt | 7/7 | 8 | 23 | 11 | 5/7 | 1.9 | 0.995 | 0.997 | 374,088 |
| mix2 | model | 7/7 | 12 | 22 | 25 | 5/7 | 2.2 | 0.950 | 0.881 | 504,831 |
| still | gt | 3/4 | 1 | 11 | 8 | 3/3 | 1.9 | 0.998 | 0.999 | 172,888 |
| still | model | 2/4 | 2 | 13 | 21 | 1/2 | 2.0 | 0.919 | 0.945 | 154,081 |
| desk_calib | gt | 9/10 | 6 | 12 | 10 | 8/9 | 6.1 | 0.941 | 0.969 | 506,712 |
| desk_calib | model | 10/10 | 4 | 13 | 13 | 5/10 | 2.3 | 0.956 | 0.957 | 550,838 |
| clutter | gt | 17/18 | 7 | 9 | 9 | 14/17 | 2.1 | 0.905 | 0.950 | 464,677 |
| clutter | model | 18/18 | 12 | 17 | 18 | 15/18 | 2.1 | 0.867 | 0.896 | 548,166 |
| gaps | gt | 15/15 | 2 | 7 | 8 | 15/15 | 2.1 | 0.905 | 0.950 | 604,687 |
| gaps | model | 14/15 | 7 | 12 | 12 | 14/14 | 2.0 | 0.879 | 0.928 | 622,855 |

Missed objects: ring gt: toaster, backpack; ring model: backpack, bowl. still gt: the triceratops; still model: the same plus the tape. clutter gt: the small mouse. gaps model: the small triceratops. Most extra objects are further pieces of an object that was found ([Pairs kept apart](#pairs-kept-apart)).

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

Scenes for this: `on_book` (things of one colour on a book, a phone, a box, a sheet of paper), `touch_a` and `touch_b` (pairs side by side and on top of each other; kept out of tuning). They have no row in the baseline table: read their numbers from the printed table, the gate itself ends with `NO BASELINE` for them.
