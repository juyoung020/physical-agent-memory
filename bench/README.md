# PAM benchmark: does long-term memory make the arm better?

[한국어](README.ko.md)

An ablation on recorded data from the real SO-101 arm with one wrist camera. Every condition uses the same
recordings, the same single-frame perception (SAM 3 text prompts → self-mask filter → desk footprint) and the same
arm time model, so the only difference between conditions is the memory. Everything replays recordings; the arm stays read-only.

## Headline

Measured on the current code (replays of the recorded data with the HEAD `pam` binary). Over **203 out-of-view
starts** of the 44 recorded eraser pick episodes (27 recorded starts + 176 sweep start poses, measured ground truth),
PAM finds the eraser **74 % (95 % CI 67–80) of the time in a median 3.7 s with 3 camera views**; without memory the
same perception succeeds **41 % (34–49) in 13.5 s with 8 views**: **+33 points, 3.7× faster, 2.7× fewer views**. On the
27 recorded starts alone: 81 % (62–91) vs 57 % (39–74). **Grasp plans** from memory just before the gripper closes are
within tolerance (centre ≤ 1.5 cm, closing axis ≤ 15°, width 27 ± 5 mm) in 52 % of episodes vs 25 % from the single
current frame. The **query ranking fix** in `memory/src/query.rs` took memory-only answers on the same episodes from
10 % to 64 % and the full PAM policy from 55 % to 78 %. With an **LLM agent** (Claude Haiku 5.5 and Sonnet 5.5, earlier
session-1 memory), the PAM tools answer from 1.4–1.7 images per task instead of 3.2–3.5, 1.2–2.2× faster, with 3–4×
lower cost per successful answer. PAM does not help on this desk when the object is already in view, when the word
is not a name in memory, for new objects, and — in these replays — persistence across a restart made no measurable
difference (details below).

![Eraser: success](../docs/results/bench_eraser_success.png)
![Eraser: time](../docs/results/bench_eraser_time.png)

## Protocol

### Data

| Set | What | Ground truth |
|---|---|---|
| `real_demo/eraser_1123` | 44 scripted pick episodes (30 Hz wrist frames + joints), eraser moved between episodes; start pose `home`, `perturbed` or `look_away` | eraser centre and short axis measured per episode (`meta.json`) |
| `real_depth/sweep_1123` (W1), `sweep_1123b` (W2) | two static sweeps of the cluttered desk, 277 and 274 desk-facing views | detector consensus: same-label SAM 3 detections within 3 cm in ≥ 5 views and ≥ 50 % of the views that contain the spot (17 and 19 objects) |

Perception is cached once (`pam-bench percept`, 2,605 frames, 194 ms per frame median on the shared GPU) and every
experiment reads the cache on the CPU, so a run is deterministic and costs no GPU time.

### Conditions

| | Memory | Policy |
|---|---|---|
| **A** no memory | none | look at the current frame; if the object is not there, visit survey poses (greedy set cover of 95 % of the desk the arm can see: 10 poses per sweep) nearest-first in joint space and stop at the first detection with the query label |
| **B** PAM | PAM memory folder (objects, embeddings, history) | look at the current frame; else query memory (`/api/query` code path, 7 ms median), go to a view of each of the top 3 candidates and confirm with a detection (at the eraser's remembered spot up to 3 frames); if none confirms, survey like A; if the survey finds nothing, answer memory top-1 as "possibly occluded" |
| **B (answer only)** | same | memory top-1, no camera view at all |
| **C** PAM, no persistence | memory wiped at restart | same policy as B, memory only from the current session |

Arm time model: move = largest joint change / 0.44 rad/s (measured median joint speed of the scripted demos) + 0.5 s settle;
each view adds the measured perception time (194 ms). Joint travel is the sum of absolute joint changes, camera path the
distance the camera moves.

### Task families

| # | Family | Source | How |
|---|---|---|---|
| 1 | object visible now | eraser episodes (17), sweeps (51) | eraser inside the start frame's desk footprint / start view contains the object |
| 2 | out of the current view | eraser episodes (27, incl. all `look_away` starts), sweeps (51) | start view does not contain the object |
| 3 | occluded (seen earlier, now hidden) | sweeps, **emulated** (36) | all detections of the label removed from every frame; memory still has them |
| 4 | moved since last seen | eraser episodes moved > 3 cm (11); W2 objects whose W1 position differs > 3 cm (48) | B uses the previous memory; W2 tasks use W1-session memory |
| 4b | new since last session | W2 objects with no same-label W1 object within 25 cm (18) | |
| 5 | after restart / next day | eraser episodes 22–25 after a restart with +1 day (4); W2 objects that stayed (48) | B reloads yesterday's memory, C starts empty |
| 6 | attribute / filter ("흰 물체 전부", "45 mm 넘는 것", "집을 수 있는 것") | W1 | set precision / recall against ground-truth objects |
| 7 | find → plan grasp | eraser episodes (44) | B: memory grasp (multi-view shape) when the query picks the eraser; A: footprint of the last frame before closing |
| 8 | pronoun follow-up ("그거 집을 수 있어?") | LLM only | |
| – | session of 10 queries in a row | W2, 5 random orders | memory accumulates within the session for B and C |

The eraser search in families 1–5 has a measured ground truth but no recorded image of every survey pose at that moment,
so the survey is **emulated**: the eraser is found at a survey pose if it lies inside that pose's desk footprint and the
detector fires (probability 0.42 = measured "white eraser" recall on 436 in-view demo frames; error drawn from the measured
single-frame errors), and A is fooled by real same-label look-alikes in that sweep frame. Each episode is drawn 10 times;
confidence intervals use the number of distinct tasks. The sweep families use only real images and real detections.

### Metrics

- success: the answer is within 2 cm of a ground-truth object with the asked name (the eraser: its measured centre)
- time to a verified answer, camera views, joint travel (rad), camera path (m)
- grasp: centre, closing-axis and width error against the measured eraser (72 × 27 × 12 mm)
- LLM: success, tool calls, images, input/output tokens, USD per task and per success (`usage` of each response)

## Results

Sources of this run: perception cache and PAM replays of this benchmark with the HEAD `pam` binary (`bench/memories.sh`: session 1, restart +1 day, no persistence, W1, W2, restart points 11 and 22). 

<!-- RESULTS -->
**Eraser, 44 real episodes, measured ground truth** (each episode drawn 10×; `tasks` = episodes, or episodes × start poses; the interval treats start poses as independent)

| Task family | Condition | tasks | Success (95 % CI) | Median time (s) | Median views | Median joint travel (rad) | Median camera path (m) |
|---|---|---|---|---|---|---|---|
| 1 visible now | A no memory | 17 | 64 % (40–82) | 16.01 | 8 | 11.49 | 0.83 |
| 1 visible now | B PAM | 17 | 85 % (62–95) | 2.24 | 2 | 1.62 | 0.03 |
| 1 visible now | C PAM, no persistence | 17 | 88 % (65–96) | 1.97 | 2 | 1.33 | 0.06 |
| 1 visible now | B PAM (answer only) | 17 | 65 % (41–83) | 0.00 | 0 | 0.00 | 0.00 |
| 2 out of view | A no memory | 27 | 57 % (39–74) | 13.57 | 8 | 8.43 | 0.77 |
| 2 out of view | B PAM | 27 | 81 % (62–91) | 3.56 | 3 | 2.95 | 0.18 |
| 2 out of view | C PAM, no persistence | 27 | 81 % (62–91) | 3.56 | 3 | 2.95 | 0.18 |
| 2 out of view | B PAM (answer only) | 27 | 67 % (48–81) | 0.00 | 0 | 0.00 | 0.00 |
| 2 out of view (sweep start poses) | A no memory | 176 | 41 % (34–49) | 13.53 | 8 | 9.53 | 0.76 |
| 2 out of view (sweep start poses) | B PAM | 176 | 74 % (67–80) | 3.69 | 3 | 2.66 | 0.13 |
| 2 out of view (sweep start poses) | C PAM, no persistence | 176 | 74 % (67–80) | 3.70 | 3 | 2.65 | 0.13 |
| 2 out of view (sweep start poses) | B PAM (answer only) | 176 | 66 % (59–73) | 0.00 | 0 | 0.00 | 0.00 |
| 4 moved since last seen | A no memory | 11 | 56 % (29–80) | 3.11 | 3 | 1.69 | 0.15 |
| 4 moved since last seen | B PAM | 11 | 71 % (42–89) | 2.68 | 2 | 1.11 | 0.02 |
| 4 moved since last seen | C PAM, no persistence | 11 | 71 % (42–89) | 2.68 | 2 | 1.11 | 0.02 |
| 4 moved since last seen | B PAM (answer only) | 11 | 9 % (2–38) | 0.00 | 0 | 0.00 | 0.00 |
| 5 after restart (next day) | A no memory | 8 | 55 % (25–82) | 6.41 | 4 | 5.17 | 0.38 |
| 5 after restart (next day) | B PAM | 8 | 76 % (42–93) | 2.68 | 2 | 2.04 | 0.05 |
| 5 after restart (next day) | C PAM, no persistence | 8 | 76 % (42–93) | 2.68 | 2 | 2.04 | 0.05 |
| 5 after restart (next day) | B PAM (answer only) | 8 | 38 % (14–69) | 0.00 | 0 | 0.00 | 0.00 |
| 7 find → grasp plan | A no memory | 44 | 25 % (15–39) | 0.19 | 1 | 0.00 | 0.00 |
| 7 find → grasp plan | B PAM | 44 | 52 % (38–66) | 0.00 | 0 | 0.00 | 0.00 |

**Whole desk, two real sweeps, detector-consensus ground truth** (real images and detections at every pose)

| Task family | Condition | tasks | Success (95 % CI) | Median time (s) | Median views | Median joint travel (rad) | Median camera path (m) |
|---|---|---|---|---|---|---|---|
| 1 visible now | A no memory | 108 | 76 % (67–83) | 0.19 | 1 | 0.00 | 0.00 |
| 1 visible now | B PAM | 108 | 69 % (59–77) | 0.19 | 1 | 0.00 | 0.00 |
| 1 visible now | B PAM (answer only) | 108 | 67 % (57–75) | 0.00 | 0 | 0.00 | 0.00 |
| 2 out of view | A no memory | 108 | 69 % (59–77) | 4.69 | 3 | 3.53 | 0.23 |
| 2 out of view | B PAM | 108 | 67 % (57–75) | 5.13 | 3 | 4.03 | 0.20 |
| 2 out of view | B PAM (answer only) | 108 | 67 % (57–75) | 0.00 | 0 | 0.00 | 0.00 |
| 3 occluded (emulated) | A no memory | 72 | 0 % (0–5) | 12.81 | 7 | 8.64 | 0.63 |
| 3 occluded (emulated) | B PAM | 72 | 14 % (8–24) | 7.00 | 4 | 6.33 | 0.38 |
| 3 occluded (emulated) | B PAM (answer only) | 72 | 50 % (39–61) | 0.00 | 0 | 0.00 | 0.00 |
| 4 moved since last seen | A no memory | 48 | 38 % (25–52) | 4.47 | 3 | 3.60 | 0.20 |
| 4 moved since last seen | B PAM | 48 | 56 % (42–69) | 2.84 | 2 | 2.39 | 0.12 |
| 4 moved since last seen | C PAM, no persistence | 48 | 38 % (25–52) | 4.49 | 3 | 3.60 | 0.20 |
| 4 moved since last seen | B PAM (answer only) | 48 | 12 % (6–25) | 0.02 | 0 | 0.00 | 0.00 |
| 4b new since last session | A no memory | 18 | 89 % (67–97) | 12.25 | 7 | 9.41 | 0.63 |
| 4b new since last session | B PAM | 18 | 89 % (67–97) | 21.27 | 10 | 17.19 | 1.07 |
| 4b new since last session | C PAM, no persistence | 18 | 89 % (67–97) | 12.28 | 7 | 9.41 | 0.63 |
| 4b new since last session | B PAM (answer only) | 18 | 100 % (82–100) | 0.11 | 0 | 0.00 | 0.00 |
| 5 after restart (next day) | A no memory | 48 | 65 % (50–77) | 2.67 | 2 | 2.08 | 0.14 |
| 5 after restart (next day) | B PAM | 48 | 81 % (68–90) | 2.53 | 2 | 1.80 | 0.09 |
| 5 after restart (next day) | C PAM, no persistence | 48 | 65 % (50–77) | 2.70 | 2 | 2.08 | 0.14 |
| 5 after restart (next day) | B PAM (answer only) | 48 | 25 % (15–39) | 0.02 | 0 | 0.00 | 0.00 |
| session (10 queries in a row) | A no memory | 6 | 80 % (41–96) | 2.19 | 2 | 1.67 | 0.12 |
| session (10 queries in a row) | B PAM | 6 | 78 % (39–95) | 2.94 | 1 | 2.14 | 0.13 |
| session (10 queries in a row) | C PAM, no persistence | 6 | 70 % (33–92) | 2.56 | 1 | 2.11 | 0.15 |
<!-- /RESULTS -->

### Attribute queries (W2, set match within 3 cm)

<!-- ATTR -->
| Query | Truth objects | A: precision / recall / F1 | A: views, time | B: precision / recall / F1 | B: views, time |
|---|---|---|---|---|---|
| 흰 물체 전부 (all white objects) | 6 | 0.29 / 1.00 / 0.45 | 11, 24.0 s | 0.42 / 0.67 / 0.51 | 0, < 0.01 s |
| 45 mm 넘는 것 (longer than 45 mm) | 8 | 0.56 / 0.75 / 0.64 | 11, 24.0 s | 0.62 / 0.75 / 0.68 | 0, < 0.01 s |
| 집을 수 있는 것: 짧은 변 < 40 mm (graspable, short side < 40 mm) | 16 | 0.38 / 0.81 / 0.52 | 11, 24.0 s | 0.59 / 0.75 / 0.66 | 0, < 0.01 s |
<!-- /ATTR -->

### LLM agent (Claude, raw HTTP tool loop)

Tasks: find each of the six best-supported names in W1 from a start view that does not show it (Korean and English
prompts), one pronoun follow-up ("그거 이 집게로 집을 수 있어?"), and the same finds in W2 with yesterday's memory.
A gets `look(view)` (the real wrist image at a survey pose, 384 × 288 JPEG) and `pixel_to_desk(view, u, v)`;
B gets the same plus `pam_query` and `pam_brief`. Models: `claude-haiku-5-5` (effort low) and `claude-sonnet-5-5`
(effort medium), `anthropic-version: 2026-10-21`, strict tool schemas, server-side fallback.

| Task family | Model | Condition | tasks | Success ≤ 2 cm | ≤ 3 cm | Median time (s) | Mean images | Mean tool calls | Mean tokens in / out | Mean cost per task | Cost per success |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 out of view | claude-haiku-5-5 | A no memory | 6 | 17 % | 17 % | 7.6 | 3.5 | 4.5 | 8542 / 797 | $0.0013 | $0.0075 |
| 2 out of view | claude-haiku-5-5 | B PAM | 6 | 33 % | 67 % | 6.3 | 1.7 | 3.5 | 7141 / 654 | $0.0010 | $0.0031 |
| 2 out of view | claude-sonnet-5-5 | A no memory | 6 | 17 % | 17 % | 10.4 | 3.2 | 4.0 | 6641 / 503 | $0.0183 | $0.1099 |
| 2 out of view | claude-sonnet-5-5 | B PAM | 6 | 33 % | 67 % | 4.7 | 1.7 | 3.2 | 8206 / 375 | $0.0202 | $0.0605 |
| 5 after restart (next day) | claude-haiku-5-5 | A no memory | 7 | 0 % | 0 % | 8.7 | 2.4 | 3.4 | 5726 / 655 | $0.0009 | – |
| 5 after restart (next day) | claude-haiku-5-5 | B PAM | 7 | 29 % | 71 % | 6.0 | 1.3 | 3.4 | 8454 / 731 | $0.0012 | $0.0042 |
| 5 after restart (next day) | claude-sonnet-5-5 | A no memory | 7 | 0 % | 0 % | 9.9 | 3.6 | 4.4 | 7611 / 526 | $0.0205 | – |
| 5 after restart (next day) | claude-sonnet-5-5 | B PAM | 7 | 14 % | 57 % | 8.2 | 1.7 | 3.1 | 7882 / 397 | $0.0197 | $0.1381 |
| 8 pronoun follow-up | claude-haiku-5-5 | A no memory | 2 | 0 % | 0 % | 14.8 | 5.0 | 6.0 | 14579 / 1277 | $0.0021 | – |
| 8 pronoun follow-up | claude-haiku-5-5 | B PAM | 2 | 0 % | 0 % | 7.2 | 1.0 | 2.5 | 6090 / 638 | $0.0009 | – |
| 8 pronoun follow-up | claude-sonnet-5-5 | A no memory | 2 | 0 % | 0 % | 13.2 | 4.0 | 5.0 | 10278 / 992 | $0.0305 | – |
| 8 pronoun follow-up | claude-sonnet-5-5 | B PAM | 2 | 0 % | 50 % | 7.1 | 1.0 | 3.0 | 5664 / 612 | $0.0175 | – |

Total API spend for these rows: $0.643

| Model | Condition | tasks | Success | Mean images | Cost per task | Cost per success |
|---|---|---|---|---|---|---|
| claude-haiku-5-5 | A no memory | 15 | 7 % | 3.2 | $0.0012 | $0.0180 |
| claude-haiku-5-5 | B PAM | 15 | 27 % | 1.4 | $0.0011 | $0.0041 |
| claude-sonnet-5-5 | A no memory | 15 | 7 % | 3.5 | $0.0209 | $0.3141 |
| claude-sonnet-5-5 | B PAM | 15 | 20 % | 1.6 | $0.0196 | $0.0980 |

Success uses the same detector-consensus ground truth as the desk table; PAM's remembered positions are often 2–3 cm from it (different estimators of the same object), hence the 3 cm column. Total spend of the benchmark, including a smoke test: $0.645.

![LLM cost](../docs/results/bench_llm_cost.png)

### Where PAM does not help

- **Object already in view:** A and B start the same way (one frame, 0.19 s); memory adds nothing, and on the desk
  B ends slightly lower (69 % vs 76 %) because it follows memory candidates where A keeps surveying.
- **Desk, out of view:** with the same-session memory B is no better than A (67 % vs 69 %) and slower (5.1 s vs
  4.7 s median); memory-only answers reach the same 67 % with no view at all.
- **New objects** (not seen in the previous session): B is slower than A (21.3 s vs 12.3 s): it verifies wrong
  candidates before the same survey.
- **Restart / next day:** C (memory wiped at restart) equals B in these replays. At restart point 22 the
  no-persistence replay had already seen the second sweep before the first task; at restart point 11 yesterday's
  memory ranked a 19.6 cm-away object first after reload, so B fell back to the same survey as C. The first-day /
  next-day query accuracy drops from 20/22 to 16/22 (table below: 3 right object 2–3 cm off, 1 look-alike ranked
  first, 2 eraser moved 15 cm to a spot the arm barely saw).
- **Answer-only memory** is right 66 % (eraser, out of view; failures are mostly "moved since last seen") and 12 %
  after the eraser moved; PAM's gains come from memory + one confirming view.
- **Occluded (emulated):** memory-only answers are right 50 %, the full B policy 14 %: it surveys and stops at a
  same-label look-alike before it gets to the "possibly occluded" answer. A cannot answer (0 %).
- **Session of 10 queries:** B 78 % vs A 80 %; most objects are visible from the pose the previous query left.
- **LLM:** cost per task is the same for both conditions (the 384 × 288 images are cheap, ~150 tokens; PAM's JSON
  answers are not), so the saving is per *success*. 15 tasks per cell, low confidence; it used the earlier session-1
  memory.
- **Ground truth:** the desk results depend on detector consensus; SAM 3 calls the real eraser "white block" in most
  sweep frames and other white objects "white eraser".
- **Emulation:** the eraser survey uses geometric visibility × measured recall (independent detections across views);
  the occluded family removes detections instead of covering objects.
- **Not measured yet:** the physics twin precheck inside this benchmark; grasp feasibility is scored against the
  measured eraser.

### Failure causes (B PAM)

Every failed B task gets one primary cause from its path: the current-frame detection was a look-alike; the verify
views missed the object at the remembered place; the query ranked another object first although memory held the
right one; memory was stale (the object moved since last seen); the word has no memory object (name mismatch); the
answer is the right object but > 2 cm off (pose / footprint); occluded.

<!-- CAUSES -->
| Group | Condition | Failures | Cause | Share |
|---|---|---|---|---|
| eraser (real GT) | B PAM | 591 | look-alike accepted (current frame) | 52 % |
| eraser (real GT) | B PAM | 591 | location error > 2 cm (pose / footprint) | 28 % |
| eraser (real GT) | B PAM | 591 | detection missed at the remembered place | 13 % |
| eraser (real GT) | B PAM | 591 | memory stale (eraser moved since last seen) | 3 % |
| eraser (real GT) | B PAM | 591 | ranking wrong (memory had it, top-1 is another object) | 3 % |
| eraser (real GT) | B PAM (answer only) | 900 | memory stale (eraser moved since last seen) | 82 % |
| eraser (real GT) | B PAM (answer only) | 900 | location error > 2 cm (pose / footprint) | 12 % |
| eraser (real GT) | B PAM (answer only) | 900 | ranking wrong (memory had it, top-1 is another object) | 6 % |
| desk (consensus GT) | B PAM | 164 | look-alike accepted (same-label detection elsewhere) | 67 % |
| desk (consensus GT) | B PAM | 164 | location error > 2 cm (pose / footprint) | 11 % |
| desk (consensus GT) | B PAM | 164 | name mismatch (no memory object for the word) | 10 % |
| desk (consensus GT) | B PAM | 164 | detection missed at the remembered place | 7 % |
| desk (consensus GT) | B PAM | 164 | occluded | 5 % |
| desk (consensus GT) | B PAM (answer only) | 186 | ranking wrong / name points to another object | 35 % |
| desk (consensus GT) | B PAM (answer only) | 186 | location error > 2 cm (pose / footprint) | 29 % |
| desk (consensus GT) | B PAM (answer only) | 186 | name mismatch (no memory object for the word) | 23 % |
| desk (consensus GT) | B PAM (answer only) | 186 | occluded, memory top-1 is another object | 13 % |
<!-- /CAUSES -->

### What if (eraser, out of view, recorded + sweep starts)

Each row changes one thing in the same simulation (same episodes, same draws).

<!-- WHATIF -->
| What if | A no memory | B PAM | B PAM (answer only) |
|---|---|---|---|
| as measured | 43 % (13.6 s) | 75 % (3.6 s) | 66 % (0.0 s) |
| current-frame detection checked against memory | 43 % (13.6 s) | 85 % (3.9 s) | 66 % (0.0 s) |
| confirmed view fused into memory (answer = fused position) | 43 % (13.6 s) | 72 % (3.6 s) | 66 % (0.0 s) |
| query ranking fixed | 43 % (13.6 s) | 76 % (3.6 s) | 68 % (0.0 s) |
| detector recall 0.42 → 0.80 | 68 % (9.0 s) | 78 % (3.2 s) | 66 % (0.0 s) |
| all four | 68 % (9.0 s) | 86 % (3.3 s) | 68 % (0.0 s) |
<!-- /WHATIF -->

### Before / after the query fix (eraser 0–21, out of view, same draws)

<!-- CMP -->
| Memory / code | eps | B PAM | B PAM (answer only) | B PAM + current frame checked against memory |
|---|---|---|---|---|
| session-1 SAM 3 memory, query code before the ranking fix (replay 02:52) | 0–21 | 55 % (14.6 s) | 10 % (0.0 s) | 62 % (18.3 s) |
| same data, replay 03:46 (code of that time) | 0–21 | 78 % (3.8 s) | 59 % (0.0 s) | 87 % (4.0 s) |
| same data, HEAD replay | 0–21 | 78 % (3.7 s) | 64 % (0.0 s) | 87 % (3.9 s) |
<!-- /CMP -->

### Why the next-day query is less accurate (top-1 at the moment before the gripper closes)

<!-- DAY -->
| Day | Episodes | Top-1 within 2 cm | Right object, 2–3 cm off | Other object ranked first | Not observed at the new place (moved, ≤ 1 observation) | Other |
|---|---|---|---|---|---|---|
| 1 (session 1) | 22 | 20 | 2 | 0 | 0 | 0 |
| 2 (restart, +1 day) | 22 | 16 | 3 | 1 | 2 | 0 |
<!-- /DAY -->

### Fixes by module (ordered by measured effect)

| # | Fix | Module | Failure it removes | Measured / expected effect |
|---|---|---|---|---|
| 1 | Check a current-frame detection against memory before accepting it: a same-label detection more than 5 cm from a confident memory top-1 is treated as a look-alike and the remembered place is verified first | skill / agent policy (`integration/skills/memory.md`, `agent/`) | look-alike accepted (largest eraser cause) | <!--G-->B 75 → 85 %<!--/G--> |
| 2 | Query ranking: a confirmed same-name object's `last_seen` place outranks another object's `habitual` place; habitual places only for the object itself when `moved` / `occluded`, decayed with age; size prior from the vocabulary (eraser ≈ 70 × 25 mm, dice 22 × 15 mm); strict size gate on re-identification merges | `memory/src/query.rs`, `memory/src/lib.rs` | ranking wrong (in session-1 memory 11 of 13 misses where memory held the eraser) | <!--R-->before → after the fix in this repo: answer only 10 → 64 %, B 55 → 78 % (table below); a further oracle ranking adds 1–2 points<!--/R--> |
| 3 | SAM 3 recall on the queried object: add the query word as a dynamic prompt, run a keyframe as soon as the arm stops at a verify pose, and segment a 2× crop around the remembered place; per-prompt thresholds | `vision/src/sam3.rs`, `pam/src/segq.rs`, `pam/src/pipe.rs` | detection missed at the remembered place; survey misses (also helps A) | <!--C-->B 75 → 78 %, A 43 → 68 %<!--/C--> |
| 4 | Names: use the SAM 3 prompt that produced a mask as a strong name vote, add near-synonym aliases (`box|상자,박스,container,통`), let the query match prompt labels; when no candidate reaches the match threshold, say so, add the word as a prompt (`/api/prompts?add=`) and survey; label the found object with the user's word (`/api/label`) | `vocab/desk.txt`, `pam/src/pipe.rs` (name votes), `memory/src/query.rs` | name mismatch | desk failures with no memory object for the word: <!--N-->10 % of B, 23 % of answer-only<!--/N--> |
| 5 | Location: answer with the object's height in the footprint (eraser 12 mm, plane now 6 mm), apply the ChArUco calibration (`PAM_CALIB`) by default after it is confirmed, triangulate the centre from the verify view plus memory rays | `kin/`, `memory/src/geom.rs`, `slam/` | location error > 2 cm (pose / footprint) | validation: stationary-eraser spread 2.0 cm with 1.1 cm pose-induced bias; removing the bias brings most of these inside 2 cm |

Fusing the confirming view into the memory position (instead of answering the single-frame detection) does not help
on this data (row "confirmed view fused into memory").

![Desk: success](../docs/results/bench_desk_success.png)
![Desk: time](../docs/results/bench_desk_time.png)

## Reproduce

```bash
cd ~/pam/bench && cargo build --release            # target/bench/release/pam-bench (own workspace, builds into ../target/bench)
B=~/pam/target/bench/release/pam-bench; D=~/skillarm/vla/data
# 1. perception cache (GPU, one model, PAM_GPU_MEM_MB ≤ 3000)
PAM_GPU_MEM_MB=3000 $B percept ~/pam/data/bench/percept.jsonl --every 3 $D/real_depth/sweep_1123 $D/real_depth/sweep_1123b $D/real_demo/eraser_1123
# 2. PAM memories: replays A (session 1), B (restart +1 day), C (no persistence), W1, W2 — one at a time
~/pam/bench/memories.sh             # the commands in "PAM memories" below, one at a time
# 3. memory queries (PE-Core text encoder, about 1 minute) and the text-embedding cache for the LLM tools
PAM_GPU_MEM_MB=2000 $B query ~/pam/data/bench/queries.json ~/pam/bench/queries.txt ~/pam/data/bench/{mA,mW1,mW2}
PAM_GPU_MEM_MB=1500 $B embed ~/pam/data/bench/emb_cache.json ~/pam/data/bench/{mA,mW1,mW2}
# 4. all experiments (CPU), tables → data/bench/results.{md,json}, plots → docs/results/bench_*.png
$B run
# 5. LLM (key read from ~/pam/.env, stops at --budget USD)
$B llm --budget 2.5 && $B llm-report
```

PAM memories (the documented validation commands, `tools/validate.sh`):

```bash
P=~/pam/target/release/pam
export PAM_NO_SAM3D=1 PAM_GPU_MEM_MB=6500     # replays: no SAM 3D, one pool cap; start only with ≥ 8.5 GB free
$P run --ep cuda --replay $D/real_depth/sweep_1123 --replay $D/real_demo/eraser_1123 --eps 0-21 --mem data/bench/mA --eval data/bench/A.json
cp -r data/bench/mA data/bench/mAB
$P run --ep cuda --replay $D/real_demo/eraser_1123 --replay $D/real_depth/sweep_1123b --eps 22-43 --time-offset 86400 --mem data/bench/mAB --eval data/bench/B.json
$P run --ep cuda --replay $D/real_demo/eraser_1123 --replay $D/real_depth/sweep_1123b --eps 22-43 --time-offset 86400 --mem data/bench/mC --eval data/bench/C.json
$P run --ep cuda --replay $D/real_depth/sweep_1123 --mem data/bench/mW1
$P run --ep cuda --replay $D/real_depth/sweep_1123b --mem data/bench/mW2
```

To rerun on reused memories, set `BENCH_EVAL_DIR`, `BENCH_QUERIES`, `BENCH_MEM_W1`, `BENCH_MEM_W2`, `BENCH_MEM_A`,
`BENCH_ATTR_MEM`, `BENCH_ATTR_WORLD` (see `data/bench/reuse.env`).

## Real-arm protocol with automatic reset (run only after the user approves)

PAM stays read-only (7755 state, 7756 frames). The arm is moved by the operator's validated scripted pick and place
(the method of `skillarm/vla/runs/real/scripted_eraser_1123d`: desk-plane localisation, re-look at 9 cm and 4.5 cm,
IK on the short side with the moving-jaw offset of about 2 cm, close, lift 10 cm), not by this code.

**Scene.** Black mat; eraser (72 × 27 × 12 mm); look-alikes: two white dice and a white block; tape, pen; magnifier
for occlusion trials. Placement area: x 0.15–0.30 m, y −0.12–0.10 m in the robot base frame, every placement at
least 6 cm from other objects and inside the IK workspace with the gripper vertical.

**One trial (about 60 s).**

| Step | What | Time |
|---|---|---|
| 1 reset | the eraser is already in the gripper (from the previous trial, or re-acquired with the B policy); move above a random placement spot drawn from a 2 cm grid, lower to 1.5 cm, open, retreat 8 cm. The commanded place pose is the ground truth (place error measured once: 10 placements with a ruler) | 12 s |
| 2 scenario | out of view: move to a start pose that does not see the spot (`look_away` left/right); occluded: operator covers the eraser with the magnifier (manual, logged); moved: no extra step (the eraser was placed while PAM saw it elsewhere); next day: restart PAM with the same `--mem` before every 5th trial | 3 s |
| 3 command | "지우개 집어 줘" → condition A or B (ABBA blocks of 4) | – |
| 4 find | A: survey poses (`data/bench/survey_poses.json`) nearest-first, reading only this frame's detections (`GET /api/overlay`); B: `GET /api/query?q=지우개&k=3` → `view` ticks of candidate 1 → confirm in `/api/overlay` (up to 3 frames) → next candidate → survey | 2–25 s |
| 5 grasp | pick with the validated scripted grasp from `GET /api/grasp?id=<id>` (B) or the frame's footprint (A) | 10 s |
| 6 judge | lift 10 cm, hold 2 s. Success = gripper stops ≥ 60 ticks short of fully closed with load ≥ 300 (the d-run stopped at 1527 ticks, load 450) **and** the post-lift wrist frame shows the object between the jaws (PAM marks the object `held`; `GET /api/object/<id>` state). Wrong object = the held object's id is not the eraser's | 3 s |
| 7 next | success: the held eraser goes to step 1 of the next trial; failure: re-acquire with B (memory + confirm), 60 s limit, else stop for the operator | – |

20 trials per condition and scenario mix (out of view 8, moved 4, occluded 4, next day 4) ≈ 40 trials ≈ 45 minutes.

**Safety.** The existing guard stays on: at most 0.10 rad per command, path simulated before every move, stop if the
planned desk penetration exceeds 2 mm or links come within 5 mm; gripper current limit; workspace box
x 0.08–0.40 m, |y| ≤ 0.20 m, z ≥ desk + 5 mm for the fingertips; operator at the emergency stop and out of the arm's
reach; pause after 3 consecutive failures; check the shoulder sag (0.22 rad over 30 reconnects was seen) every 10 trials
by reading joint state at home.

**Log** per trial to `data/bench/real_trials.csv`:
`trial,cond,scenario,place_x,place_y,start_pose,ok,wrong_object,found_s,grasp_s,total_s,views,joint_rad,query_ms,answer_x,answer_y,cause`
(`cause` uses the same classes as the failure table). The PAM log (`/api/state` every second) and the wrist video
are kept with it.
