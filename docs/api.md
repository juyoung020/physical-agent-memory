# Viewer API and memory files

## Agent commands

`pam-arm objects` and `pam-arm plan pick` answer in JSON on the PC: what is on the desk, and a collision-checked pick plan. See [agent-cli.md](agent-cli.md).

## Viewer server

`ondevice --serve "<port> [--bind <address>] [--search-model <dir>]"` serves the memory while it is built, `ondevice view <memory dir> [--port] [--bind]` serves a finished memory folder, and `pam-arm view <scene>` maps a sim scene and serves it on 8092.
It listens on 127.0.0.1 by default; Tailscale serve or `--bind` makes it reachable from other devices.

| endpoint | reply |
|---|---|
| `GET /` | the three.js page |
| `GET /api/view?v=<ver>` | `{"v", "map_v", "view": <view.json>}`, or `{"unchanged": true}` when the page has that version |
| `GET /api/map[?since=<ver>]` | 2D map pixels (`X-W` · `X-H`), with `since` only the changed rows (`X-Y0` · `X-Y1` · `X-Full`) |
| `GET /api/walls?x=&y=&yaw=` | wall segments and the 56-float wall state around a pose |
| `GET /api/depth?path=<rel>` | a 16-bit grey PNG below the memory folder as little-endian u16 pixels |
| `GET /file/<rel>` | files below the memory folder |
| `GET /api/search?q=<text>[&k=<n>&min=<p>]` | the `k` (20) best objects for the text whose picture probability is at least `min`; without `min` the threshold fits the vector width and the script of the query (`default_min` in `viewer/sgview/src/search.rs`) |
| `GET /api/robot` | robot name and whether this run is the arm (desk view) |
| `GET /stream` · `/bstream` · `/lstream` | change notices (SSE), binary deltas per page, live camera layer |
| `POST /api/reset` · `/api/level` · `/api/save` | start over (the memory before it is kept as `<memory folder>_before_reset_<unix ms>`, the last 5; `pam-arm live --undo-reset` puts the newest back), take the current camera pose as level, write the in-memory folder to disk |
| `GET /api/metric?…` | the page's frame and latency numbers (`?metrics=1`), logged by the server |

Every request needs a `Host` that names this machine: loopback, the `--bind` address, the machine name, its outgoing address, or its Tailscale names and addresses (read at start from `tailscale status --json`).
An `Origin`, when sent, names the same host (or the `X-Forwarded-Host` Tailscale serve adds), and a browser's `Sec-Fetch-Site` is `same-origin` or `none`; other requests get 403.
The POST endpoints, `/api/search` and `/api/metric` also need an `X-PAM` header. Request heads are capped at 16 KB (431), bodies at 4 KB (413) and open connections at 256; `/api/walls` takes finite numbers and clamps the position to the map plus 4 m.

```bash
curl -s -H 'X-PAM: 1' 'http://127.0.0.1:8092/api/search?q=%EC%BB%B5'
curl -s -X POST -H 'X-PAM: 1' http://127.0.0.1:8092/api/save
```

## Memory folder

```text
<memory dir>/
  view.json            objects, rooms, the scene graph (graph.edges · places · events, docs/scene_graph.md), robot pose and grid info (everything the page needs)
  map.pgm · map.yaml   2D occupancy map
  pose.json            latest camera pose (`cam`), arm joints (`arm`) the object that is or was just held (`opose`) and the objects the physics moves (`oposes`, [objects.md](objects.md#objects-the-physics-moves))
  events.jsonl         every change to an object or a relation, one JSON line each (docs/scene_graph.md)
  map_timeline.csv     the map over time (docs/dynamic_bench.md), with frames.csv, poses.txt and intrinsics.json on a stream
  chunks/              point map chunks in 20 cm pieces
  bodies/              per object: its own fine points, in the object's frame
  objects/O<id>_*      per object: points.ply, rgb.jpg, depth.png, mask.png, emb.bin (name vector), gallery.bin (appearance records), shape.ply (completed shape), mesh.ply (surface)
  bare.bin             desk cells seen bare (docs/identity.md, across restarts)
  check.json · quality/  sim runs: object and map scores against the true scene (`pam-arm check`)
```

Object fields in `view.json` and the shape and mesh files are described in [objects.md](objects.md) and [shape.md](shape.md).
