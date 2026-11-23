# PAM benchmark summary (HEAD replay, 2026-11-24)

Protocol, all tables and the real-arm protocol: [bench/README.md](../../bench/README.md).

**PAM vs no memory, eraser out of view** (44 recorded episodes, measured ground truth, 203 starts = 27 recorded + 176 sweep
poses, 10 draws per start, same perception and arm time model):

| | Success (95 % CI) | Median time | Median views |
|---|---|---|---|
| A no memory | 41 % (34–49) sweep starts · 57 % (39–74) recorded starts | 13.5 s | 8 |
| B PAM (memory + confirming view) | **74 % (67–80)** sweep starts · **81 % (62–91)** recorded starts | **3.7 s** | **3** |
| B PAM, answer from memory only | 66 % (59–73) · 67 % (48–81) | < 0.01 s | 0 |

The intervals treat start poses as independent (they share 44 episodes).

**Query ranking fix, before → after** (episodes 0–21, same draws): memory-only answers 10 % → 64 %, full PAM policy
55 % → 78 % and 14.6 s → 3.7 s; with the current-frame detection checked against memory (emulated live hook) 87 %.

**Next-day drop of the query top-1 (20/22 → 16/22):** 3 episodes the right object 2–3 cm off (pose / footprint),
1 a look-alike ranked first, 2 the eraser moved 15 cm to a place the arm saw at most once.

**Largest remaining causes of PAM failures (eraser):** a same-label look-alike accepted from the current frame 52 %,
location error > 2 cm 27 %, the detector missing the eraser at the remembered place 14 %.
