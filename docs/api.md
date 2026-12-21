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
| `GET /file/<rel>` · `GET /api/files?p=a,b,…` | files below the memory folder, one or many per reply |
| `GET /api/search?q=<text>[&k=20&min=0.2]` | objects ranked against the text (`viewer/sgview/src/search.rs`) |
| `GET /api/robot` | robot name and whether this run is the arm (desk view) |
| `GET /stream` · `/bstream` · `/lstream` | change notices (SSE), binary deltas per page, live camera layer |
| `POST /api/reset` · `/api/level` · `/api/save` | start over, take the current camera pose as level, write the in-memory folder to disk |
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
  pose.json            latest camera pose, arm joints (`arm`) and the held object (`grasp`)
  chunks/              point map chunks (octree nodes)
  objects/O<id>_*      per object: points.ply, rgb.jpg, depth.png, mask.png, emb.bin, shape.ply (completed shape), mesh.ply (surface)
  check.json · quality/  sim runs: object and map scores against the true scene (`pam-arm check`)
```

Object fields in `view.json` and the shape and mesh files are described in [objects.md](objects.md) and [shape.md](shape.md); the point map in [map.md](map.md).
