---
name: memory
description: Long-term desk object memory (PAM) — where an object was last seen, where it usually is, whether it may be hidden, and an arm pose to verify it; recall first, then confirm with the camera.
---

# Memory — recall before you search

> **Status (2026-11-24):** served by `pam` on the PC (`http://127.0.0.1:8092`, read-only for programs).
> Programs use `api.recall_object(query, k)` (proposed in `integration/skillarm_api.patch`); the coding
> agent reads `~/pam/memory_store/desk/desk.md` or `GET /api/brief?budget=300` (text only, no images).

## Pattern: recall → look → localize

```cpp
// Recall where the object probably is, move the wrist camera to the suggested view, then localize there.
LocalizationResult find_with_memory(Api& api, const std::string& what) {
  auto mem = api.recall_object(what, 3);
  for (const auto& c : mem.candidates) {
    if (c.view_ticks.size() < 5) continue;
    std::vector<double> q;
    for (int i = 0; i < 5; ++i) q.push_back((c.view_ticks[i] - 2047) * 2 * M_PI / 4096);
    if (!api.move_to_joints(q).ok) continue;
    auto loc = api.localize_object(what, "wrist");
    if (loc.ok) return loc;                // memory was right (or close): live perception wins
  }
  return api.localize_object(what, "wrist");  // fall back to searching from the current pose
}
```

- `reason` tells how much to trust a place: `last_seen` (seen there, confidence decays with a 3-day
  half-life), `possibly_occluded` (something covered it last time — look from another side),
  `habitual` (it used to stay there), `last_seen_moved` (old place, known to be gone).
- `grip_width_m` and `closing_yaw` come from the remembered footprint: usable for a pre-grasp, but
  re-measure with `estimate_geometry` before closing.
- Memory never moves the arm and never sees the gripper's own pixels; a held object is reported as
  `held` until it is put down and seen again.
