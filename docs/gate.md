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

Measured on master `567e760` (FastSAM-x segmentation) with the sweep fix for `mix1`, 2026-12-21, GPU shared with another `ondevice`.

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

Six rows carry the cost of keeping objects seen as separate masks apart (`pipeline/src/maps.rs`, `same_thing`): desk model extra 0 → 1, mix1 model extra 2 → 4, mix2 gt xy 21 → 26 mm, mix2 model extra 1 → 2, desk_calib gt extra 4 → 6, desk_calib model extra 3 → 4 (desk_calib model also found 9/10 → 10/10, xy 22 → 18 mm). The extras are halves of one object that the segmenter splits into two masks in most frames (toy car, shoe). Merging pairs that one mask once covered whole put two touching blue mugs back into one object (clutter gt found 13/18 → 11/18), so only the small-fragment rules join a pair seen apart.

## RADIO → SAM 3 against the baseline (2026-12-21)

Branch head `b2838d3` (masks: RADIO → SAM 3 point grid, stability 0.9; identity: DINOv3-7B head of the same RADIO pass, appearance galleries, the surface / appearance merge rules of docs/identity.md) against the FastSAM-x baseline above. Each cell is baseline → this run.

| scene | depth | found | extra | xy err mm | height err mm | names ok | map F 2 cm |
|---|---|---|---|---|---|---|---|
| desk | gt | 10/10 → 10/10 | 0 → 2 | 10 → 10 | 8 → 8 | 9/10 → 9/10 | 0.998 → 0.998 |
| desk | model | 10/10 → 10/10 | 0 → 9 | 15 → 11 | 16 → 15 | 6/10 → 9/10 | 0.971 → 0.970 |
| ring | gt | 9/10 → 8/10 | 7 → 8 | 33 → 29 | 16 → 10 | 4/9 → 4/8 | 0.983 → 0.983 |
| ring | model | 8/10 → 8/10 | 6 → 18 | 40 → 30 | 15 → 19 | 3/8 → 4/8 | 0.816 → 0.817 |
| mix1 | gt | 7/8 → 7/8 | 1 → 5 | 8 → 11 | 5 → 7 | 5/7 → 5/7 | 1.000 → 1.000 |
| mix1 | model | 7/8 → 8/8 | 3 → 9 | 9 → 20 | 11 → 12 | 5/7 → 5/8 | 0.958 → 0.958 |
| mix2 | gt | 6/7 → 7/7 | 2 → 4 | 22 → 25 | 7 → 13 | 2/6 → 2/7 | 0.998 → 0.998 |
| mix2 | model | 7/7 → 7/7 | 4 → 7 | 21 → 26 | 15 → 16 | 4/7 → 5/7 | 0.958 → 0.957 |
| still | gt | 3/4 → 3/4 | 0 → 0 | 11 → 11 | 8 → 9 | 3/3 → 3/3 | 0.999 → 0.999 |
| still | model | 2/4 → 2/4 | 0 → 2 | 22 → 21 | 27 → 28 | 2/2 → 2/2 | 0.931 → 0.931 |
| desk_calib | gt | 9/10 → 10/10 | 6 → 7 | 12 → 12 | 10 → 10 | 8/9 → 8/10 | 0.969 → 0.969 |
| desk_calib | model | 10/10 → 10/10 | 4 → 8 | 13 → 9 | 13 → 14 | 5/10 → 8/10 | 0.957 → 0.956 |
| clutter | gt | 14/18 → 16/18 | 0 → 1 | 19 → 16 | 11 → 9 | 9/14 → 9/16 | 0.952 → 0.952 |
| clutter | model | 10/18 → 17/18 | 3 → 7 | 30 → 22 | 23 → 18 | 6/10 → 8/17 | 0.890 → 0.894 |
| gaps | gt | 10/15 → 11/15 | 1 → 1 | 13 → 18 | 9 → 12 | 7/10 → 7/11 | 0.949 → 0.949 |
| gaps | model | 11/15 → 14/15 | 0 → 6 | 24 → 19 | 20 → 13 | 6/11 → 8/14 | 0.923 → 0.923 |

Found objects go up or stay on 15 of 16 rows (clutter model 10 → 17, gaps model 11 → 14, clutter gt 14 → 16; ring gt 9 → 8 is the one loss). Extra objects go up on 14 rows, most with model depth (ring model 6 → 18, desk model 0 → 9): the point-grid masks cut one object into parts in the same frame (the toy car in four), and parts that never merge stay as extras. Map quality is unchanged (the point map does not depend on the masks). The pass rule fails on the extras.
