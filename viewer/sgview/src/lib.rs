//! sgview — scene-graph viewer server (Rust). Replaces the Python/viser viewer.
//!
//! Reads the folder scenemap writes (`view.json`, `map.pgm` + `map.yaml`, `objects/O<id>_*`) and serves it to a three.js page.
//! Everything the page needs comes from `view.json`, which already carries
//! objects, rooms, the compact graph, robot pose and grid info. Walls as 2D lines / numbers come from `walls.rs`.
//!
//!   sgview <memory_dir> [--port 8080] [--bind 127.0.0.1] [--search-model <dir with text_model*.onnx + tokenizer.json>]
//!
//! GET /                      the page
//! GET /api/view?v=<ver>      {"v": ver, "map_v": ver, "view": <view.json>} or {"unchanged": true} (poll; ver = mtime+size)
//! GET /api/map[?since=<ver>] PGM pixels (row 0 = max y); with since only the changed rows (X-Y0/X-Y1/X-Full)
//! POST /api/level            the camera is level now: turn the map so the current camera pose is horizontal
//! POST /api/reset            ask the running pipeline to start over
//! POST /api/save             write the in-memory memory dir to disk now (`ondevice --serve`)
//!                            (one program: common::control flags; a separate viewer leaves level.req / reset.req in the dir)
//! GET /api/walls?x=&y=&yaw=  {"segments": [[ax,ay,bx,by]..], "state": [56 floats], "pose": [x,y,yaw]}
//! GET /api/depth?path=<rel>  16-bit grey PNG → u16 little-endian pixels (X-W / X-H)
//! GET /file/<relative path>  any file below the memory dir (PNG crops, PLY points)
//! GET /api/search?q=<text>   objects ranked against the text (see search.rs); optional k (20) and min score (0.2)
//! GET /api/metric?...        the page's frame and latency numbers, logged (?metrics=1)
//! GET /api/files?p=a,b,..   many files below the memory dir in one reply (see pack_files)
//! GET /stream               SSE: vv (view version) / fpose (pose.json), pushed when they change
//! GET /bstream              binary deltas per page (changed objects, new trajectory points, changed map tiles, new octree nodes, pose; see delta.rs)
//!
//! Every request needs a Host that names this machine (loopback, the --bind address, the machine name, its Tailscale
//! names and addresses); an Origin, when sent, names the same host; a browser's Sec-Fetch-Site is same-origin or none.
//! The POST buttons, /api/search and /api/metric also need an `X-PAM` header.
//!
//! In one program (`ondevice --serve`) the view comes from [`live`] (structure handed over by the pipeline, JSON built on
//! request) and every other file from [`memfs`]; a separate viewer reads the folder.
mod delta;
pub mod live;
pub mod livecam;
pub mod memfs;
pub mod objtable;
mod search;
#[cfg(feature = "search")]
mod textnet;
mod walls;

use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::Instant;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use std::time::UNIX_EPOCH;

const INDEX_HTML: &str = include_str!("../assets/index.html");
const THREE_JS: &[u8] = include_bytes!("../assets/three.min.js");
const ORBIT_JS: &[u8] = include_bytes!("../assets/OrbitControls.js");
const GLTF_JS: &[u8] = include_bytes!("../assets/GLTFLoader.js");
include!(concat!(env!("OUT_DIR"), "/robot_assets.rs"));   // ROBOT_FILES: the URDF model (GLB meshes + robot.json)

const WALL_STATE_LEN: usize = 56;

/// Non-interlaced 8/16-bit grey or 8-bit RGB(A) PNG → (w, h, channels, bytes per sample, raw samples big-endian as stored).
fn decode_png(b: &[u8]) -> Option<(usize, usize, usize, usize, Vec<u8>)> {
    use std::io::Read;
    if b.len() < 33 || &b[..8] != b"\x89PNG\r\n\x1a\n" {
        return None;
    }
    let (mut w, mut h, mut depth, mut ctype, mut interlace) = (0usize, 0usize, 0u8, 0u8, 0u8);
    let mut idat = Vec::new();
    let mut i = 8;
    while i + 8 <= b.len() {
        let len = u32::from_be_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]) as usize;
        let ty = &b[i + 4..i + 8];
        let data = b.get(i + 8..i + 8 + len)?;
        match ty {
            b"IHDR" => {
                w = u32::from_be_bytes([data[0], data[1], data[2], data[3]]) as usize;
                h = u32::from_be_bytes([data[4], data[5], data[6], data[7]]) as usize;
                depth = data[8];
                ctype = data[9];
                interlace = data[12];
            }
            b"IDAT" => idat.extend_from_slice(data),
            b"IEND" => break,
            _ => {}
        }
        i += 12 + len;
    }
    let ch = match ctype {
        0 => 1,
        2 => 3,
        6 => 4,
        _ => return None,
    };
    if interlace != 0 || (depth != 8 && depth != 16) || w == 0 || h == 0 {
        return None;
    }
    let bps = (depth / 8) as usize;
    let bpp = ch * bps;
    let stride = w * bpp;
    let mut raw = Vec::with_capacity((stride + 1) * h);
    flate2::read::ZlibDecoder::new(&idat[..]).read_to_end(&mut raw).ok()?;
    if raw.len() < (stride + 1) * h {
        return None;
    }
    let mut out = vec![0u8; stride * h];
    for y in 0..h {
        let f = raw[y * (stride + 1)];
        let line = &raw[y * (stride + 1) + 1..(y + 1) * (stride + 1)];
        for x in 0..stride {
            let a = if x >= bpp { out[y * stride + x - bpp] as i32 } else { 0 };
            let up = if y > 0 { out[(y - 1) * stride + x] as i32 } else { 0 };
            let c = if x >= bpp && y > 0 { out[(y - 1) * stride + x - bpp] as i32 } else { 0 };
            let p = match f {
                0 => 0,
                1 => a,
                2 => up,
                3 => (a + up) / 2,
                4 => {
                    let pp = a + up - c;
                    let (pa, pb, pc) = ((pp - a).abs(), (pp - up).abs(), (pp - c).abs());
                    if pa <= pb && pa <= pc { a } else if pb <= pc { up } else { c }
                }
                _ => return None,
            };
            out[y * stride + x] = (line[x] as i32 + p) as u8;
        }
    }
    Some((w, h, ch, bps, out))
}

/// Occupancy grid in scenemap layout (row 0 = min y; −1 unknown, 0..100 occupied %), plus its wall segments.
struct WallMap {
    ver: String,
    ig_key: String,
    w: i32,
    h: i32,
    res: f64,
    ox: f64,
    oy: f64,
    cells: Vec<i8>,
    segs: Vec<f64>, // ax ay bx by …
    theta: f64,     // wall direction [rad] (slam maps are in the start-pose frame, so walls can be tilted); ~0 when axis-aligned
}

/// Recent map.pgm versions (newest last): a client that has version V gets only the rows that changed since V.
struct MapHist {
    vers: Vec<(String, Arc<Pgm>)>,
}
const MAP_HIST: usize = 8;

struct State {
    dir: PathBuf,
    room: bool,
    walls: Mutex<Option<Arc<WallMap>>>,
    view: Mutex<Option<Arc<live::View>>>, // view.json read from the folder, by version (a separate viewer)
    maps: Mutex<MapHist>,
    streams: Mutex<Vec<StreamClient>>,    // open /stream pages (one thread pushes to all of them)
    parts: Mutex<Option<Arc<delta::Parts>>>, // the current view split into objects + head (once per version, shared by every /bstream page)
    octidx: Mutex<Option<Arc<delta::OctIdx>>>, // octree node list of the current view (read once per version)
    /// 검색을 기다리다 닫힌 연결(페이지가 다음 글자로 앞 요청을 취소): 검색 스레드가 건너뜀
    gone: Mutex<std::collections::HashSet<u64>>,
    // --search-model (dir, --vocab): the encoder and tokenizer are loaded on the first search, so a viewer nobody searches holds neither
    #[cfg(feature = "search")]
    text_src: Option<(Option<String>, Option<String>)>,
    #[cfg(feature = "search")]
    text_enc: std::sync::OnceLock<Option<search::TextEnc>>,
}

/// An open /stream page and the versions it was last sent
struct StreamClient {
    id: u64, // its connection

    vv: String,
    pv: String,
    bin: Option<delta::Client>, // /bstream: what this page has (sent only what is new for it)
}

/// 파일 바이트: memmap 이 같은 프로세스에서 걸어 둔 것(memfs)이 있으면 그것, 아니면 디스크
/// (메모리 바이트는 복사 없이 나눠 씀)
fn read_file(p: &Path) -> Option<Arc<Vec<u8>>> {
    match memfs::get(p) {
        Some((_, b)) => Some(b),
        None => fs::read(p).ok().map(Arc::new),
    }
}

/// 나눠 쓰는 파일 바이트(응답 몸)
struct Shared(Arc<Vec<u8>>);
impl AsRef<[u8]> for Shared {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

fn read_text(p: &Path) -> Option<String> {
    String::from_utf8(Arc::try_unwrap(read_file(p)?).unwrap_or_else(|a| (*a).clone())).ok()
}

fn file_ver(p: &Path) -> Option<String> {
    if let Some((v, _)) = memfs::get(p) {
        return Some(v);
    }
    let m = fs::metadata(p).ok()?;
    let t = m.modified().ok()?.duration_since(UNIX_EPOCH).ok()?.as_nanos();
    Some(format!("{}-{}", t, m.len()))
}

/// map.pgm pixels: the file bytes shared as they are (no copy), pixels from `off`
pub struct Pgm {
    w: usize,
    h: usize,
    bytes: Arc<Vec<u8>>,
    off: usize,
}

impl Pgm {
    fn px(&self) -> &[u8] {
        &self.bytes[self.off..self.off + self.w * self.h]
    }
}

fn read_pgm(p: &Path) -> Option<Pgm> {
    let b = read_file(p)?;
    let mut i = 0;
    let mut tok = Vec::new();
    while tok.len() < 4 {
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < b.len() && b[i] == b'#' {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let s = i;
        while i < b.len() && !b[i].is_ascii_whitespace() {
            i += 1;
        }
        if s == i {
            return None;
        }
        tok.push(String::from_utf8_lossy(&b[s..i]).to_string());
    }
    i += 1; // one whitespace after maxval
    if tok[0] != "P5" || tok[3] != "255" {
        return None;
    }
    let (w, h): (usize, usize) = (tok[1].parse().ok()?, tok[2].parse().ok()?);
    if b.len() < i + w * h {
        return None;
    }
    Some(Pgm { w, h, bytes: b, off: i })
}

/// resolution and origin (x, y) of a ROS map.yaml
fn read_yaml(p: &Path) -> (f64, f64, f64) {
    let (mut res, mut ox, mut oy) = (0.05, 0.0, 0.0);
    if let Some(s) = read_text(p) {
        for line in s.lines() {
            let line = line.split('#').next().unwrap_or("").trim();
            if let Some(v) = line.strip_prefix("resolution:") {
                res = v.trim().parse().unwrap_or(res);
            } else if let Some(v) = line.strip_prefix("origin:") {
                let n: Vec<f64> = v.trim().trim_matches(|c| c == '[' || c == ']').split(',').filter_map(|x| x.trim().parse().ok()).collect();
                if n.len() >= 2 {
                    ox = n[0];
                    oy = n[1];
                }
            }
        }
    }
    (res, ox, oy)
}

/// The current view: the one the pipeline in this process handed over, else view.json from the folder
/// (cached by version; `None` while the file is missing or mid-write).
fn load_view(st: &State) -> Option<Arc<live::View>> {
    if let Some(v) = live::current() {
        return Some(v);
    }
    let vp = st.dir.join("view.json");
    let ver = file_ver(&vp)?;
    let mut c = st.view.lock().unwrap();
    if c.as_ref().is_none_or(|v| v.ver != ver) {
        let b = read_file(&vp)?;
        let t = b.trim_ascii();
        if !(t.starts_with(b"{") && t.ends_with(b"}")) {
            return None;
        }
        *c = Some(Arc::new(live::View::file(ver, b)));
    }
    c.clone()
}

/// Footprints (x0 y0 x1 y1) of free-standing objects from the view: bottom below 0.4 m, not room-sized, not gone, +0.1 m.
/// Their occupied cells are furniture (sofa, table …), not walls. Wall-mounted things (frames, lamps) start higher and are left alone.
fn furniture_rects(st: &State) -> Vec<f64> {
    match load_view(st).as_ref().and_then(|v| v.doc()) {
        Some(v) => furniture_rects_of(v),
        None => Vec::new(),
    }
}

fn furniture_rects_of(v: &serde_json::Value) -> Vec<f64> {
    let mut out = Vec::new();
    for o in v["objects"].as_array().map(|a| a.as_slice()).unwrap_or(&[]) {
        if o["state"] == "gone" {
            continue;
        }
        let (p, e) = (&o["pos"], &o["extent"]);
        let g = |a: &serde_json::Value, i: usize| a[i].as_f64().unwrap_or(0.0);
        let (hx, hy, hz) = (g(e, 0) / 2.0, g(e, 1) / 2.0, g(e, 2) / 2.0);
        if g(p, 2) - hz > 0.4 || hx * 2.0 > 5.0 || hy * 2.0 > 5.0 {
            continue;
        }
        out.extend_from_slice(&[g(p, 0) - hx - 0.1, g(p, 1) - hy - 0.1, g(p, 0) + hx + 0.1, g(p, 1) + hy + 0.1]);
    }
    out
}

/// Which robot made the run, for the trajectory label: `robot_footprint.json` next to the memory dir (run dir) or inside it.
/// An explicit `"robot"` field wins; older files only carry the simulator AABB (LIMO + OMX-F ≈ 0.35 × 0.36 × 0.38 m).
/// Unknown → null (the page says "robot").
fn robot_kind(st: &State) -> Option<String> {
    let mut cands = vec![st.dir.join("robot_footprint.json")];
    if let Some(p) = st.dir.parent() {
        cands.push(p.join("robot_footprint.json"));
    }
    for p in cands {
        let v: serde_json::Value = match std::fs::read_to_string(&p).ok().and_then(|t| serde_json::from_str(&t).ok()) {
            Some(v) => v,
            None => continue,
        };
        if let Some(r) = v["robot"].as_str() {
            return Some(r.to_string());
        }
        let e: Vec<f64> = v["robot_aabb_extent"].as_array().map(|a| a.iter().filter_map(|x| x.as_f64()).collect()).unwrap_or_default();
        if e.len() == 3 {
            let xy = e[0].max(e[1]);
            if xy < 0.5 && e[2] < 0.6 {
                return Some("limo_omx".into());
            }
        }
        return None;
    }
    None
}

/// 팔 실행인가(--room 이면 아님): 이 빌드에 실린 로봇 모델이 받침 고정 팔(robot.json `"mount":"fixed"`)이거나 run 의 robot_footprint.json 이 SO-101 팔을 말할 때.
/// 페이지는 이때 책상 보기(팔 작업 공간 틀)로 시작한다.
fn arm_run(st: &State) -> bool {
    if st.room {
        return false;
    }
    let fixed = ROBOT_FILES.iter().any(|(n, b)| *n == "robot.json" && std::str::from_utf8(b).is_ok_and(|t| t.contains("\"mount\":\"fixed\"")));
    fixed || robot_kind(st).is_some_and(|r| r.contains("so101"))
}

/// 팔 실행용 페이지: index.html 의 `/*ARM_RUN*/false` 를 true 로 바꾼 것(한 번 만들어 둠, ETag 는 내용마다 따로)
fn index_html(arm: bool) -> &'static [u8] {
    static ARM: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    if !arm {
        return INDEX_HTML.as_bytes();
    }
    ARM.get_or_init(|| INDEX_HTML.replacen("/*ARM_RUN*/false", "true", 1)).as_bytes()
}

/// The wall map of the current `map.pgm` (cached by mtime+size; segments are recomputed only when the map file changes).
fn wall_map(st: &State) -> Option<Arc<WallMap>> {
    let pgm_path = st.dir.join("map.pgm");
    let ver = file_ver(&pgm_path)?;
    let ig = furniture_rects(st);
    let ig_key = format!("{:?}", ig);
    let mut g = st.walls.lock().unwrap();
    if let Some(w) = g.as_ref() {
        if w.ver == ver && w.ig_key == ig_key {
            return Some(w.clone());
        }
    }
    let pgm = read_pgm(&pgm_path)?;
    let (res, ox, oy) = read_yaml(&st.dir.join("map.yaml"));
    let (w, h) = (pgm.w, pgm.h);
    // PGM: row 0 = max y, grey ≤ 90 occupied, 205 unknown, else free  →  scenemap layout (row 0 = min y)
    let mut cells = vec![0i8; w * h];
    for y in 0..h {
        let src = &pgm.px()[(h - 1 - y) * w..(h - y) * w];
        let dst = &mut cells[y * w..(y + 1) * w];
        for x in 0..w {
            dst[x] = if src[x] <= 90 { 100 } else if src[x] == 205 { -1 } else { 0 };
        }
    }
    let (buf, theta) = walls::wall_segments(&walls::Grid { cells: &cells, w: w as i32, h: h as i32, res, ox, oy }, &ig);
    let wm = Arc::new(WallMap { ver, ig_key, w: w as i32, h: h as i32, res, ox, oy, cells, segs: buf, theta });
    *g = Some(wm.clone());
    Some(wm)
}

/// Current map pixels (version-cached; history kept for delta updates).
fn current_map(st: &State) -> Option<(String, Arc<Pgm>)> {
    let ver = file_ver(&st.dir.join("map.pgm"))?;
    let mut h = st.maps.lock().unwrap();
    if let Some((v, p)) = h.vers.last() {
        if *v == ver {
            return Some((v.clone(), p.clone()));
        }
    }
    let p = Arc::new(read_pgm(&st.dir.join("map.pgm"))?);
    h.vers.push((ver.clone(), p.clone()));
    if h.vers.len() > MAP_HIST {
        h.vers.remove(0);
    }
    Some((ver, p))
}

/// Rows [y0, y1] (PGM row order) that differ between `old` and `new`, None if the shapes differ or nothing changed.
fn changed_rows(old: &Pgm, new: &Pgm) -> Option<(usize, usize)> {
    if old.w != new.w || old.h != new.h {
        return None;
    }
    let w = new.w;
    let mut first = None;
    let mut last = 0;
    for y in 0..new.h {
        if old.px()[y * w..(y + 1) * w] != new.px()[y * w..(y + 1) * w] {
            if first.is_none() {
                first = Some(y);
            }
            last = y;
        }
    }
    first.map(|f| (f, last))
}

fn json_f64s(v: &[f64]) -> String {
    let mut s = String::from("[");
    for (i, x) in v.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&format!("{:.4}", x));
    }
    s.push(']');
    s
}

/// `/api/walls` 의 x · y · yaw: 유한한 수만 받고(없으면 0), 자리는 지도 가장자리 + 최대 거리(4 m) 안으로 자른다.
/// 광선 칸 걸음이 지도 크기에 묶인다(x=inf 면 광선이 끝나지 않아 서버 루프가 멈추던 것)
fn wall_pose(q: &HashMap<String, String>, wm: &WallMap) -> Option<[f64; 3]> {
    let get = |k: &str| q.get(k).map_or(Some(0.0), |v| v.parse::<f64>().ok().filter(|x| x.is_finite()));
    let (x, y, yaw) = (get("x")?, get("y")?, get("yaw")?);
    Some([x.clamp(wm.ox - 4.0, wm.ox + wm.w as f64 * wm.res + 4.0), y.clamp(wm.oy - 4.0, wm.oy + wm.h as f64 * wm.res + 4.0), yaw])
}

fn walls_json(st: &State, q: &HashMap<String, String>) -> Option<String> {
    let wm = wall_map(st)?;
    let pose = wall_pose(q, &wm)?;
    let out: [f32; WALL_STATE_LEN] = walls::wall_state(&walls::Grid { cells: &wm.cells, w: wm.w, h: wm.h, res: wm.res, ox: wm.ox, oy: wm.oy }, &wm.segs, &pose);
    let segs: Vec<String> = wm.segs.chunks(4).map(|c| json_f64s(c)).collect();
    let state: Vec<String> = out.iter().map(|x| format!("{:.5}", x)).collect();
    Some(format!(
        "{{\"segments\":[{}],\"theta\":{:.6},\"state\":[{}],\"pose\":{},\"map_v\":\"{}\",\"n_sectors\":16,\"k_segments\":8,\"max_range\":4.0}}",
        segs.join(","),
        wm.theta,
        state.join(","),
        json_f64s(&pose),
        wm.ver
    ))
}

fn content_type(p: &str) -> &'static str {
    match p.rsplit('.').next().unwrap_or("") {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "json" => "application/json",
        "html" => "text/html; charset=utf-8",
        "js" => "application/javascript",
        "ply" | "pgm" => "application/octet-stream",
        _ => "application/octet-stream",
    }
}

/// /api/search reply. fast: no encoder run (and no model load) — the query's vector only if known or encoded before
fn search_reply(s: &mut Vec<u8>, st: &Arc<State>, q: &HashMap<String, String>, fast: bool) {
    let Some(v) = load_view(st) else { return respond(s, 200, "application/json", "", b"{\"waiting\":true}") };
    let Some(view) = v.doc() else { return respond(s, 500, "text/plain", "", b"view.json") };
    let text = q.get("q").map_or("", |v| v.as_str());
    let missed = std::cell::Cell::new(false);
    #[cfg(feature = "search")]
    let te = if fast { st.text_enc.get().and_then(|e| e.as_ref()) } else { st.text_enc.get_or_init(|| st.text_src.as_ref().and_then(|(m, vocab)| search::load_encoder(m.as_deref(), vocab.as_deref()))).as_ref() };
    #[cfg(feature = "search")]
    let enc = |t: &str| {
        let e = te?;
        if fast {
            let v = e.lookup(t);
            missed.set(missed.get() || v.is_none());
            v
        } else {
            e.encode(t).map_err(|e| eprintln!("search: {e}")).ok()
        }
    };
    #[cfg(feature = "search")]
    if fast && te.is_none() && st.text_src.is_some() {
        missed.set(true); // encoder still loading
    }
    #[cfg(not(feature = "search"))]
    let enc = |_: &str| None;
    let k = q.get("k").and_then(|v| v.parse().ok()).unwrap_or(20);
    let min = q.get("min").and_then(|v| v.parse().ok()); // 없으면 질의 글자로 정한 문턱(search::default_min)
    let mut body = search::search(&st.dir, view, text, &enc, k, min);
    if fast {
        body["pending"] = serde_json::Value::Bool(missed.get() && !text.trim().is_empty());
    }
    respond(s, 200, "application/json", "", body.to_string().as_bytes())
}

/// What the current request on this connection asked for (one connection = one thread, so a thread-local is per request).
#[derive(Default, Clone)]
struct ReqCtx {
    gzip: bool,                  // Accept-Encoding has gzip
    keep: bool,                  // keep the connection open after the reply (HTTP/1.1 default)
    if_none_match: Option<String>,
    /// the reply is not written now: /stream · /bstream (Some(binary)) take over the connection, /api/search runs on the work pool
    stream: Option<bool>,
    /// /lstream: 실시간 층(장면마다 컬러 · 깊이)이 이 연결을 쥠
    live: bool,
    search: Option<HashMap<String, String>>,
    /// Host · X-Forwarded-Host(테일스케일 serve 가 붙임) · Origin · Sec-Fetch-Site 머리글(gate 가 봄)
    host: Option<String>,
    fwd_host: Option<String>,
    origin: Option<String>,
    fetch_site: Option<String>,
    /// `X-PAM` 머리글이 있음: 다른 사이트 페이지는 이 머리글을 붙여 보낼 수 없다(미리 묻기에 답하지 않으므로)
    pam: bool,
    /// 검색 스레드가 부른 요청(`/api/search-now` 는 이것만 받음: 인코더를 루프 스레드에서 돌리지 않게)
    internal: bool,
}
thread_local! { static REQ: std::cell::RefCell<ReqCtx> = std::cell::RefCell::new(ReqCtx::default()); }

fn fnv(b: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &x in b {
        h = (h ^ x as u64).wrapping_mul(0x100000001b3);
    }
    h
}

/// gzip of text bodies, cached by content hash: view.json is sent to every client once per version and the page's
/// scripts (three.min.js 603 KB → 150 KB) once per load, so each distinct body is compressed only once.
fn gzip_cached(body: &[u8]) -> Arc<Vec<u8>> {
    static CACHE: Mutex<Vec<(u64, usize, Arc<Vec<u8>>)>> = Mutex::new(Vec::new());
    let key = (fnv(body), body.len());
    if let Some((_, _, z)) = CACHE.lock().unwrap().iter().find(|(h, n, _)| (*h, *n) == key) {
        return z.clone();
    }
    let mut e = flate2::write::GzEncoder::new(Vec::with_capacity(body.len() / 4), flate2::Compression::new(6));
    let _ = e.write_all(body);
    let z = Arc::new(e.finish().unwrap_or_default());
    let mut c = CACHE.lock().unwrap();
    if c.len() >= 16 {
        c.remove(0);
    }
    c.push((key.0, key.1, z.clone()));
    z
}

fn respond(s: &mut Vec<u8>, code: u16, ctype: &str, extra: &str, body: &[u8]) {
    let reason = match code {
        200 => "OK",
        204 => "No Content",
        304 => "Not Modified",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        _ => "Error",
    };
    let ctx = REQ.with(|r| r.borrow().clone());
    let texty = ctype.starts_with("application/json") || ctype.starts_with("text/") || ctype.starts_with("application/javascript");
    let z = (code == 200 && ctx.gzip && texty && body.len() > 1024).then(|| gzip_cached(body));
    let (body, enc): (&[u8], &str) = match &z {
        Some(z) => (z, "Content-Encoding: gzip\r\nVary: Accept-Encoding\r\n"),
        None => (body, ""),
    };
    // no-cache (not no-store): the browser may keep a copy but must revalidate; /file/ and the page answer 304 by ETag
    let head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-cache\r\nConnection: {}\r\n{}{}\r\n",
        code,
        reason,
        ctype,
        body.len(),
        if ctx.keep { "keep-alive" } else { "close" },
        enc,
        extra
    );
    let mut out = Vec::with_capacity(head.len() + body.len());
    out.extend_from_slice(head.as_bytes());
    out.extend_from_slice(body);
    let _ = s.write_all(&out);
}

/// 200 with an ETag, or 304 when the browser already has this version
fn respond_tagged<B: AsRef<[u8]>>(s: &mut Vec<u8>, ctype: &str, etag: &str, body: impl FnOnce() -> Option<B>) {
    let tag = format!("\"{}\"", etag);
    if REQ.with(|r| r.borrow().if_none_match.as_deref() == Some(tag.as_str())) {
        return respond(s, 304, ctype, &format!("ETag: {}\r\n", tag), b"");
    }
    match body() {
        Some(b) => respond(s, 200, ctype, &format!("ETag: {}\r\n", tag), b.as_ref()),
        None => respond(s, 404, "text/plain", "", b"not found"),
    }
}

/// Built-in page files: tag = content hash (computed once per asset)
fn respond_static(s: &mut Vec<u8>, ctype: &str, body: &'static [u8]) {
    static TAGS: Mutex<Vec<(usize, String)>> = Mutex::new(Vec::new());
    let id = body.as_ptr() as usize;
    let tag = {
        let mut t = TAGS.lock().unwrap();
        match t.iter().find(|(p, _)| *p == id) {
            Some((_, g)) => g.clone(),
            None => {
                let g = format!("s{:x}-{}", fnv(body), body.len());
                t.push((id, g.clone()));
                g
            }
        }
    };
    respond_tagged(s, ctype, &tag, || Some(std::borrow::Cow::Borrowed(body)))
}

/// `/api/files` body: per file `u32 name length, name, u32 data length (u32::MAX = missing), data` (little-endian), in request order.
fn pack_files(root: &Path, rels: &[&str]) -> Vec<u8> {
    let mut out = Vec::new();
    for r in rels {
        out.extend_from_slice(&(r.len() as u32).to_le_bytes());
        out.extend_from_slice(r.as_bytes());
        match safe_join(root, r).and_then(|p| read_file(&p)) {
            Some(b) => {
                out.extend_from_slice(&(b.len() as u32).to_le_bytes());
                out.extend_from_slice(&b);
            }
            None => out.extend_from_slice(&u32::MAX.to_le_bytes()),
        }
    }
    out
}

/// `%XX` · `+` 풀기. 바이트 단위로 보므로 여러 바이트 글자(한글 등)가 섞여도 문자열 경계에서 자르지 않는다
fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let hex = |c: u8| (c as char).to_digit(16).map(|d| d as u8);
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let (Some(h), Some(l)) = (hex(b[i + 1]), hex(b[i + 2])) {
                out.push(h << 4 | l);
                i += 3;
                continue;
            }
        }
        out.push(if b[i] == b'+' { b' ' } else { b[i] });
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// 요청 머리(요청 줄 + 머리글) 상한: 넘으면 431 로 답하고 연결을 닫는다
const MAX_HEAD: usize = 16 << 10;
/// 요청 본문 상한(버튼 POST 는 본문이 없다): 넘으면 413
const MAX_BODY: usize = 4 << 10;
/// 열린 연결 상한
const MAX_CONNS: usize = 256;

/// 이 서버가 답하는 이름: 루프백 말고 `--bind` 주소 · 이 기계 이름 · 바깥으로 나가는 주소 · 테일스케일 이름과 주소(실행 중에 알아냄, `learn_hosts`)
static HOSTS: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Host 머리글 · Origin 의 `이름[:포트]` → 소문자 이름(포트 · 끝 점 · IPv6 괄호 뺌)
fn host_name(authority: &str) -> String {
    let a = authority.trim().to_ascii_lowercase();
    let h = match a.strip_prefix('[') {
        Some(r) => r.split(']').next().unwrap_or("").to_string(),
        None => match a.rsplit_once(':') {
            Some((h, p)) if !h.contains(':') && p.bytes().all(|c| c.is_ascii_digit()) => h.to_string(),
            _ => a,
        },
    };
    h.trim_end_matches('.').to_string()
}

fn host_known(name: &str, hosts: &[String]) -> bool {
    matches!(name, "localhost" | "127.0.0.1" | "::1") || hosts.iter().any(|h| h == name)
}

/// 요청을 받을지: Host 가 이 기계 이름이어야 하고(DNS 다시 묶기 막음), Origin 이 있으면 같은 이름이어야 하며,
/// 브라우저가 Sec-Fetch-Site 로 다른 사이트에서 온 요청이라 밝히면 거절한다
fn gate(ctx: &ReqCtx, hosts: &[String]) -> Result<(), &'static str> {
    let host = host_name(ctx.host.as_deref().ok_or("no Host header")?);
    if !host_known(&host, hosts) {
        return Err("unknown Host");
    }
    // 테일스케일 serve 가 앞에 있으면 페이지 주소는 X-Forwarded-Host 쪽
    let fwd = ctx.fwd_host.as_deref().map(host_name).filter(|f| host_known(f, hosts));
    if let Some(o) = &ctx.origin {
        let a = o.strip_prefix("http://").or_else(|| o.strip_prefix("https://")).ok_or("foreign Origin")?;
        let on = host_name(a);
        if on != host && Some(&on) != fwd.as_ref() {
            return Err("foreign Origin");
        }
    }
    if let Some(f) = &ctx.fetch_site {
        if f != "same-origin" && f != "none" {
            return Err("cross-site request");
        }
    }
    Ok(())
}

/// 이 기계가 불릴 이름을 모은다: `--bind` 주소, 기계 이름, 바깥으로 나가는 주소는 바로, 테일스케일 이름 · 주소는 뒤 스레드에서(`tailscale status --json`)
fn learn_hosts(bind: &str) {
    let add = |v: Vec<String>| {
        let mut h = HOSTS.lock().unwrap();
        for x in v {
            let x = host_name(&x);
            if !x.is_empty() && !h.contains(&x) {
                h.push(x);
            }
        }
    };
    let mut v = vec![];
    if !matches!(bind, "" | "0.0.0.0" | "::" | "[::]") {
        v.push(bind.to_string());
    }
    v.extend(std::env::var("COMPUTERNAME").ok());
    v.extend(std::env::var("HOSTNAME").ok());
    v.extend(fs::read_to_string("/etc/hostname").ok().map(|s| s.trim().to_string()));
    // 바깥으로 나가는 주소(문서용 주소로 connect 만, 패킷은 나가지 않음): --bind 0.0.0.0 일 때 LAN 주소로 여는 페이지
    if let Ok(u) = std::net::UdpSocket::bind("0.0.0.0:0") {
        if u.connect("192.0.2.1:9").is_ok() {
            v.extend(u.local_addr().ok().map(|a| a.ip().to_string()));
        }
    }
    add(v);
    let _ = std::thread::Builder::new().name("hosts".into()).spawn(move || {
        let run = |exe: &str| std::process::Command::new(exe).args(["status", "--json"]).stderr(std::process::Stdio::null()).output().ok().filter(|o| o.status.success());
        let Some(o) = run("tailscale").or_else(|| run("C:\\Program Files\\Tailscale\\tailscale.exe")) else { return };
        let Ok(j) = serde_json::from_slice::<serde_json::Value>(&o.stdout) else { return };
        let me = &j["Self"];
        let mut v = vec![];
        if let Some(d) = me["DNSName"].as_str() {
            let d = d.trim_end_matches('.');
            v.push(d.to_string());
            v.extend(d.split('.').next().map(str::to_string));
        }
        v.extend(me["HostName"].as_str().map(str::to_string));
        v.extend(me["TailscaleIPs"].as_array().into_iter().flatten().filter_map(|x| x.as_str().map(str::to_string)));
        add(v);
    });
}

/// 요청 머리(끝 빈 줄 앞까지) → (요청 줄, 문맥, 본문 길이)
fn parse_head(text: &str) -> (String, ReqCtx, usize) {
    let mut lines = text.split("\r\n");
    let line = lines.next().unwrap_or("").to_string();
    let mut ctx = ReqCtx { keep: line.trim_end().ends_with("HTTP/1.1"), ..Default::default() };
    let mut body = 0;
    for h in lines {
        let Some((k, v)) = h.split_once(':') else { continue };
        let (k, v) = (k.trim().to_ascii_lowercase(), v.trim());
        match k.as_str() {
            "accept-encoding" => ctx.gzip = v.split(',').any(|e| e.trim().split(';').next() == Some("gzip")),
            "if-none-match" => ctx.if_none_match = Some(v.to_string()),
            "connection" => {
                let v = v.to_ascii_lowercase();
                if v.contains("close") {
                    ctx.keep = false;
                } else if v.contains("keep-alive") {
                    ctx.keep = true;
                }
            }
            "host" => ctx.host = Some(v.to_string()),
            "x-forwarded-host" => ctx.fwd_host = Some(v.split(',').next().unwrap_or("").trim().to_string()),
            "origin" => ctx.origin = Some(v.to_string()),
            "sec-fetch-site" => ctx.fetch_site = Some(v.to_ascii_lowercase()),
            "x-pam" => ctx.pam = true,
            // 읽을 수 없는 길이는 상한 넘김으로(413)
            "content-length" => body = v.parse().unwrap_or(usize::MAX),
            "transfer-encoding" => body = usize::MAX,
            _ => {}
        }
    }
    (line, ctx, body)
}

/// 로그에 남길 질의 값: 숫자 · 영문 · `._-` 만, 32 자까지(줄 바꿈이나 제어 문자로 로그를 꾸밀 수 없게)
fn log_safe(v: &str) -> String {
    v.chars().filter(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-')).take(32).collect()
}

fn parse_query(q: &str) -> HashMap<String, String> {
    q.split('&')
        .filter_map(|kv| {
            let mut it = kv.splitn(2, '=');
            Some((it.next()?.to_string(), percent_decode(it.next().unwrap_or(""))))
        })
        .collect()
}

/// `rel` below `root`, no `..`, no absolute parts
fn safe_join(root: &Path, rel: &str) -> Option<PathBuf> {
    let mut p = root.to_path_buf();
    for c in Path::new(rel).components() {
        match c {
            Component::Normal(x) => p.push(x),
            _ => return None,
        }
    }
    Some(p)
}

fn handle_one(s: &mut Vec<u8>, st: &Arc<State>, line: &str) {
    let mut s = s;
    let mut parts = line.split_whitespace();
    let (method, target) = (parts.next().unwrap_or(""), parts.next().unwrap_or("/"));
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    // 상태를 바꾸는 버튼(지도 지움 · 다시 쌓기 · 디스크 쓰기)은 POST 만, 인코더를 돌리거나 로그를 쓰는 요청까지는 X-PAM 머리글이 있어야:
    // 다른 사이트 페이지의 <img> · 폼 · fetch 는 이 머리글을 붙일 수 없다
    let action = matches!(path, "/api/reset" | "/api/level" | "/api/save");
    let marked = action || matches!(path, "/api/search" | "/api/search-now" | "/api/metric");
    if method != if action { "POST" } else { "GET" } {
        return respond(&mut s, 405, "text/plain", if action { "Allow: POST\r\n" } else { "Allow: GET\r\n" }, b"method not allowed");
    }
    if marked && !REQ.with(|r| r.borrow().pam) {
        return respond(&mut s, 403, "text/plain", "", b"X-PAM header required");
    }
    let q = parse_query(query);
    match path {
        "/" | "/index.html" => respond_static(&mut s, "text/html; charset=utf-8", index_html(arm_run(st))),
        "/three.min.js" => respond_static(&mut s, "application/javascript", THREE_JS),
        "/GLTFLoader.js" => respond_static(&mut s, "application/javascript", GLTF_JS),
        _ if path.starts_with("/robot/") => match ROBOT_FILES.iter().find(|(n, _)| *n == &path["/robot/".len()..]) {
            Some((n, b)) => respond(&mut s, 200, if n.ends_with(".json") { "application/json" } else { "model/gltf-binary" }, "", b),
            None if &path["/robot/".len()..] == "robot.json" => respond(&mut s, 200, "application/json", "", b"{}"),   // no model in this build: the page keeps its box stand-in
            None => respond(&mut s, 404, "text/plain", "", b"no such model file"),
        },
        "/OrbitControls.js" => respond_static(&mut s, "application/javascript", ORBIT_JS),
        "/favicon.ico" => respond(&mut s, 204, "image/x-icon", "", b""),
        // Buttons: in one program (ondevice --serve) a shared flag the pipeline / tracker read every frame;
        // a separate viewer leaves a request file in the memory dir (slam --reset-file, memmap level.req)
        "/api/reset" => signal(&mut s, &st.dir, "reset.req", common::control::request_reset),
        // Level button: the camera is held level now; the pipeline takes the current camera pose as horizontal and re-stacks the map with that rotation
        "/api/level" => signal(&mut s, &st.dir, "level.req", common::control::request_level),
        // Save button: write the in-memory memory dir to disk now (one program only)
        "/api/save" => {
            if common::control::wired() {
                common::control::request_save();
                respond(&mut s, 200, "application/json", "", b"{\"ok\":true}")
            } else {
                respond(&mut s, 200, "application/json", "", b"{\"ok\":false,\"why\":\"the folder is on disk already\"}")
            }
        }
        // fast=1: answered here at once with what needs no encoder run (letters, known words, queries encoded before) — "pending" says the
        // full answer (the query encoded, search thread) is worth asking for; the page shows this one while it types
        "/api/search" if q.get("fast").is_some_and(|v| v == "1") => search_reply(&mut s, &st, &q, true),
        "/api/search" => REQ.with(|r| r.borrow_mut().search = Some(q)),
        "/api/search-now" if REQ.with(|r| r.borrow().internal) => search_reply(&mut s, &st, &q, false),
        // ?metrics=1 page: frames drawn and pose → screen latency every 2 s, logged here (measuring on the board screen)
        "/api/metric" => {
            let g = |k: &str| q.get(k).map_or("-".to_string(), |v| log_safe(v));
            // MemAvailable of this machine (board): run boundaries are logged with it to tell memory pressure from viewer work
            let avail = fs::read_to_string("/proc/meminfo").ok().and_then(|m| m.lines().find(|l| l.starts_with("MemAvailable:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok())).map_or("-".to_string(), |kb| (kb / 1024).to_string());
            if let Some(e) = q.get("event") {
                eprintln!("viewer event: {}, js heap {} MB, MemAvailable {avail} MB", log_safe(e), g("jsmb"));
                return respond(&mut s, 204, "text/plain", "", b"");
            }
            eprintln!("viewer: {} fps (render {} ms), pose updates {}/s, pose→screen p50 {} p95 {} ms (n {}), camera→screen p50 {} p95 {} ms, map→screen p50 {} p95 {} ms (n {}), view {} × fetch {} ms + apply {} ms, {} KB, max frame gap {} ms, long tasks {} (max {} ms), points drawn {} k / loaded {} k, js heap {} MB, MemAvailable {} MB, live layer {} fps, frame→screen p50 {} p95 {} ms, {} KB/s, encode {} ms", g("fps"), g("rms"), g("np"), g("lat50"), g("lat95"), g("n"), g("clat50"), g("clat95"), g("vlat50"), g("vlat95"), g("vn"), g("nv"), g("fms"), g("ams"), g("kb"), g("gap"), g("lt"), g("ltmax"), g("pts"), g("mapk"), g("jsmb"), avail, g("lfps"), g("llat50"), g("llat95"), g("lkbs"), g("lenc"));
            respond(&mut s, 204, "text/plain", "", b"")
        }
        "/api/mode" =>respond(&mut s, 200, "application/json", "", b"{\"live\":false}"),
        "/api/robot" => {
            // robot: 지나온 길 이름표용 로봇 이름(모르면 null) · arm: 팔 실행(페이지가 책상 보기로 시작)
            let body = serde_json::json!({"robot": robot_kind(&st), "arm": arm_run(&st)}).to_string();
            respond(&mut s, 200, "application/json", "", body.as_bytes())
        }
        "/bstream" => REQ.with(|r| r.borrow_mut().stream = Some(true)),
        "/lstream" => REQ.with(|r| r.borrow_mut().live = true),
        "/stream" => REQ.with(|r| r.borrow_mut().stream = Some(false)), // the event stream owns this connection until the page goes away
        "/api/view" => {
            let Some(v) = load_view(&st) else { return respond(&mut s, 200, "application/json", "", b"{\"waiting\":true}") }; // none yet or mid-write: next poll
            if q.get("v").is_some_and(|x| *x == v.ver) {
                return respond(&mut s, 200, "application/json", "", b"{\"unchanged\":true}");
            }
            let map_v = file_ver(&st.dir.join("map.pgm")).unwrap_or_default();
            // tr/tf: the page already has the first tf trajectory points of log tr → only the appended ones
            let delta = q.get("tr").and_then(|t| t.parse().ok()).zip(q.get("tf").and_then(|t| t.parse().ok())).and_then(|(tr, tf)| v.api_delta(&map_v, tr, tf));
            match delta {
                Some(b) => respond(&mut s, 200, "application/json", "", &b),
                None => respond(&mut s, 200, "application/json", "", &v.api_body(&map_v)),
            }
        }
        // full map, or with ?since=<map_v> only the rows changed since that version (X-Y0..X-Y1, PGM row order; X-Full: 0)
        "/api/map" => match current_map(&st) {
            Some((ver, cur)) => {
                let mut y0 = 0;
                let mut y1 = cur.h.saturating_sub(1);
                let mut full = 1;
                if let Some(since) = q.get("since") {
                    let old = st.maps.lock().unwrap().vers.iter().find(|(v, _)| v == since).map(|(_, p)| p.clone());
                    if let Some(old) = old {
                        match changed_rows(&old, &cur) {
                            Some((a, b)) => { y0 = a; y1 = b; full = 0; }
                            None if old.w == cur.w && old.h == cur.h => { full = 0; y0 = 1; y1 = 0; } // identical pixels
                            None => {}
                        }
                    }
                }
                let hdr = format!("X-W: {}\r\nX-H: {}\r\nX-Y0: {}\r\nX-Y1: {}\r\nX-Full: {}\r\nX-Ver: {}\r\n", cur.w, cur.h, y0, y1, full, ver);
                let body: &[u8] = if y0 > y1 { &[] } else { &cur.px()[y0 * cur.w..(y1 + 1) * cur.w] };
                respond(&mut s, 200, "application/octet-stream", &hdr, body)
            }
            None => respond(&mut s, 404, "text/plain", "", b"no map"),
        },
        // 16-bit grey PNG (depth in mm) → little-endian u16 pixels; the page can't read 16-bit PNGs from a canvas
        "/api/depth" => {
            let rel = q.get("path").map(|s| s.as_str()).unwrap_or("");
            match safe_join(&st.dir, rel).and_then(|p| memfs::read(&p)).and_then(|b| decode_png(&b)) {
                Some((w, h, 1, bps, px)) => {
                    let mut out = Vec::with_capacity(w * h * 2);
                    for i in 0..w * h {
                        let v = if bps == 2 { u16::from_be_bytes([px[2 * i], px[2 * i + 1]]) } else { px[i] as u16 };
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                    respond(&mut s, 200, "application/octet-stream", &format!("X-W: {}\r\nX-H: {}\r\n", w, h), &out)
                }
                _ => respond(&mut s, 404, "text/plain", "", b"not a grey png"),
            }
        }
        // many files in one reply (first load: dozens of point nodes): see pack_files
        "/api/files" => {
            let rels: Vec<&str> = q.get("p").map(|s| s.split(',').filter(|r| !r.is_empty()).take(256).collect()).unwrap_or_default();
            let vers: Vec<String> = rels.iter().map(|r| safe_join(&st.dir, r).and_then(|p| file_ver(&p)).unwrap_or_default()).collect();
            let tag = format!("b{:x}", fnv(format!("{:?}{:?}", rels, vers).as_bytes()));
            let dir = st.dir.clone();
            respond_tagged(&mut s, "application/octet-stream", &tag, || Some(std::borrow::Cow::<[u8]>::Owned(pack_files(&dir, &rels))))
        }
        "/api/walls" => match walls_json(&st, &q) {
            Some(j) => respond(&mut s, 200, "application/json", "", j.as_bytes()),
            None => respond(&mut s, 404, "text/plain", "", b"no map"),
        },
        _ if path.starts_with("/file/") => {
            let rel = &path["/file/".len()..];
            // the handed-over view (one program): its bytes, built once per version
            if rel == "view.json" {
                if let Some(v) = live::current() {
                    return respond_tagged(&mut s, "application/json", &v.ver.clone(), || Some(Shared(v.bytes())));
                }
            }
            // ETag = mtime + size: a page reload (or a second viewer) revalidates the map/objects it already has with 304
            match safe_join(&st.dir, rel).and_then(|p| file_ver(&p).map(|v| (p, v))) {
                Some((p, ver)) => respond_tagged(&mut s, content_type(rel), &ver, || read_file(&p).map(Shared)),
                None => respond(&mut s, 404, "text/plain", "", b"not found"),
            }
        }
        _ => respond(&mut s, 404, "text/plain", "", b"not found"),
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// /stream: server-sent events pushed on change. One thread serves every open page: it sleeps until a file or the view
// changes (memfs::bump: the pipeline in this process publishes, or a 50 ms folder check for a separate viewer), then
// sends each page what is new for it. An idle page gets a keepalive every KEEPALIVE (a binary page drops and reconnects a connection
// that stays silent for 8 s, so a stalled link recovers by itself).
// ---------------------------------------------------------------------------------------------------------------------
const KEEPALIVE: Duration = Duration::from_secs(3);
fn sse(event: &str, data: &str) -> String {
    format!("event: {}\ndata: {}\n\n", event, data)
}

/// Button press: shared flag in one program, else a request file in the memory dir
fn signal(s: &mut Vec<u8>, dir: &Path, req: &str, flag: fn()) {
    if common::control::wired() {
        flag();
        return respond(s, 200, "application/json", "", b"{\"ok\":true}");
    }
    match std::fs::write(dir.join(req), b"") {
        Ok(()) => respond(s, 200, "application/json", "", b"{\"ok\":true}"),
        Err(e) => respond(s, 500, "text/plain", "", e.to_string().as_bytes()),
    }
}

/// The current view version (the handed-over view, else view.json's)
fn view_ver(st: &State) -> Option<String> {
    match live::current() {
        Some(v) => Some(v.ver.clone()),
        None => file_ver(&st.dir.join("view.json")),
    }
}

/// 뷰어 서버 설정(명령줄을 `Config::parse` 로 한 번 읽은 것)
#[derive(Clone, Debug, Default)]
pub struct Config {
    pub dir: Option<String>,
    pub port: u16,
    pub bind: String,
    pub search_model: Option<String>,
    pub vocab: Option<String>,
    pub encode_vocab: Option<(String, String)>,
    /// 방 · 건물 기억(--room: 위치 추적 재생 · 수레 · 손에 든 카메라): 이 빌드에 실린 로봇이 팔이어도 페이지를 책상 보기로 시작하지 않음
    pub room: bool,
}

impl Config {
    /// 뷰어 인자(프로그램 이름 뺀 것): `<기억 폴더> [--port 8080] [--bind 127.0.0.1] [--search-model <dir>] [--vocab <파일>]`
    pub fn parse(args: Vec<String>) -> Config {
        let mut c = Config { port: 8080, bind: "127.0.0.1".into(), ..Default::default() };
        let mut it = args.into_iter();
        while let Some(a) = it.next() {
            match a.as_str() {
                "--port" => c.port = it.next().and_then(|v| v.parse().ok()).unwrap_or(c.port),
                "--bind" => c.bind = it.next().unwrap_or(c.bind),
                "--search-model" => c.search_model = it.next(),
                "--vocab" => c.vocab = it.next(),
                "--encode-vocab" => c.encode_vocab = it.next().zip(it.next()),
                "--room" => c.room = true,
                _ => c.dir = Some(a),
            }
        }
        c
    }
}

/// 서버 실행(막힘): 뷰어 명령줄 인자(프로그램 이름 뺀 것, `ondevice view …`)
pub fn run(args: Vec<String>) {
    serve(Config::parse(args))
}

/// 서버 하나를 제 스레드의 작은 루프로: 따로 띄운 뷰어(`ondevice view`, 폴더는 50 ms 마다 봄)와 같은 프로세스 뷰어(`ondevice --serve`, memfs · 실시간 층이 루프를 깨움)
pub fn serve(c: Config) {
    let mut poll = common::rt::Poll::new();
    let w = poll.waker(0);
    let Some(mut sv) = Server::new(c, w) else { return };
    sv.register(&mut poll);
    let mut toks = vec![];
    loop {
        poll.wait(&mut toks, Some(sv.timeout().unwrap_or(Duration::from_millis(50)).min(Duration::from_millis(50))));
        for &t in &toks {
            sv.event(t, &mut poll);
        }
        sv.tick(&mut poll);
    }
}

/// 이 토큰부터는 뷰어 서버 몫(듣는 소켓, 그 위로 연결마다 하나)
pub const TOKEN_BASE: u64 = 1 << 32;

/// 연결 하나: 읽던 요청 바이트, 보낼 바이트(보낸 자리까지 버림), 마지막으로 무엇을 한 때
struct Conn {
    s: TcpStream,
    inb: Vec<u8>,
    out: Vec<u8>,
    off: usize,
    last: Instant,
    keep: bool,
    /// 이벤트 스트림(/stream · /bstream)이 쥔 연결
    stream: bool,
    /// 검색 답을 기다림(작업 풀)
    busy: bool,
    /// 쓸 자리를 기다리는 중(epoll 관심에 쓰기)
    want_out: bool,
    /// 실시간 층 연결: (마지막으로 보낸 장면 seq, 마지막으로 보낸 때)
    live: Option<(u64, Instant)>,
}

/// 뷰어 서버: 제 루프의 epoll 에 듣는 소켓과 연결을 걸어 논블로킹으로 읽고 쓴다.
/// 요청 하나는 그 자리에서 답을 짓고(파일 바이트는 memfs 의 것), 글 검색(인코더)만 작업 풀에서 돌려 끝나면 루프를 깨운다.
/// 이벤트 스트림(/stream · /bstream)은 memfs 가 바뀔 때(같은 프로세스: 걸 때 루프를 깨움, 따로 띄운 뷰어: 50 ms 마다 폴더) 페이지마다 새 것만 보낸다
pub struct Server {
    st: Arc<State>,
    l: TcpListener,
    conns: HashMap<u64, Conn>,
    next: u64,
    seen: u64,
    last_other: u64,
    quiet: Instant,
    search: (std::sync::mpsc::Sender<(u64, Vec<u8>)>, std::sync::mpsc::Receiver<(u64, Vec<u8>)>),
    /// 검색 요청 → 검색 전용 스레드
    jobs: std::sync::mpsc::Sender<SearchJob>,
}

/// 검색 하나: 연결, 요청 문맥(gzip · keep), 질의
struct SearchJob {
    id: u64,
    ctx: ReqCtx,
    q: HashMap<String, String>,
}

/// 검색 전용 스레드: 글 인코더(rayon)는 이 스레드가 가진 작은 풀(4 일꾼)에서만 돌고, 검색은 한 번에 하나씩.
/// 쌓인 요청은 한꺼번에 꺼내 닫힌 연결(취소된 앞 글자)은 버리고, 같은 질의는 한 번만 계산해 모두에 답한다(치는 동안 줄이 늘지 않게).
/// 전역 풀(위치 추적 · 물체 기억 · 다시 쌓기)과 나누지 않아 그쪽 긴 일에 막히지 않고, 그쪽도 검색에 막히지 않는다.
/// 시작할 때 인코더를 미리 올려 첫 검색이 모델 읽기를 기다리지 않게 한다
fn search_thread(st: Arc<State>, out: std::sync::mpsc::Sender<(u64, Vec<u8>)>, w: Arc<common::rt::Waker>) -> std::sync::mpsc::Sender<SearchJob> {
    let (tx, rx) = std::sync::mpsc::channel::<SearchJob>();
    let _ = std::thread::Builder::new().name("search".into()).spawn(move || {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).thread_name(|i| format!("search-{i}")).build().expect("search pool");
        #[cfg(feature = "search")]
        pool.install(|| {
            if let Some(e) = st.text_enc.get_or_init(|| st.text_src.as_ref().and_then(|(m, vocab)| search::load_encoder(m.as_deref(), vocab.as_deref()))) {
                let _ = e.encode("warm up");
            }
        });
        while let Ok(first) = rx.recv() {
            let mut batch = vec![first];
            batch.extend(rx.try_iter());
            {
                let mut gone = st.gone.lock().unwrap();
                batch.retain(|j| !gone.remove(&j.id));
                if gone.len() > 4096 {
                    gone.clear();
                }
            }
            // 같은 질의(그리고 같은 gzip · keep)끼리 한 번: 줄 글자 순서는 열쇠 순서로 맞춤
            let key = |j: &SearchJob| {
                let mut kv: Vec<_> = j.q.iter().collect();
                kv.sort();
                (format!("{kv:?}"), j.ctx.gzip, j.ctx.keep)
            };
            let mut done: Vec<((String, bool, bool), Vec<u8>)> = vec![];
            for j in batch {
                let kk = key(&j);
                let body = match done.iter().find(|(k, _)| *k == kk) {
                    Some((_, b)) => b.clone(),
                    None => {
                        let b = pool.install(|| {
                            REQ.with(|r| *r.borrow_mut() = ReqCtx { gzip: j.ctx.gzip, keep: j.ctx.keep, pam: true, internal: true, ..Default::default() });
                            let mut out = Vec::new();
                            let line = format!("GET /api/search-now?{} HTTP/1.1", j.q.iter().map(|(k, v)| format!("{k}={}", enc_uri(v))).collect::<Vec<_>>().join("&"));
                            handle_one(&mut out, &st, &line);
                            out
                        });
                        done.push((kk, b.clone()));
                        b
                    }
                };
                let _ = out.send((j.id, body));
                w.wake();
            }
        }
    });
    tx
}

impl Server {
    /// 설정을 읽고 듣는 소켓을 연다. waker: 검색이 끝나거나 memfs 가 바뀌면 루프를 깨움. `--encode-vocab` 이면 그 일만 하고 None
    pub fn new(c: Config, waker: Arc<common::rt::Waker>) -> Option<Server> {
        let Config { dir, port, bind, search_model, vocab, encode_vocab, room } = c;
        #[cfg(not(feature = "search"))]
        let _ = &vocab;
        // word vectors for a name list, made once (on a PC): sgview --search-model <dir> --encode-vocab <names.txt> <out>
        if let Some((list, out)) = &encode_vocab {
            #[cfg(feature = "search")]
            match search_model.as_deref().ok_or("--encode-vocab needs --search-model <dir>".to_string()).and_then(|m| search::encode_vocab(Path::new(m), Path::new(list), Path::new(out))) {
                Ok(n) => {
                    eprintln!("{n} names → {out}");
                    return None;
                }
                Err(e) => {
                    eprintln!("encode-vocab: {e}");
                    std::process::exit(1);
                }
            }
            #[cfg(not(feature = "search"))]
            {
                eprintln!("encode-vocab {list} {out}: built without the search feature");
                std::process::exit(1);
            }
        }
        let dir = match dir {
            Some(d) => PathBuf::from(d),
            None => {
                eprintln!("usage: sgview <memory_dir> [--port 8080] [--bind 127.0.0.1] [--search-model <dir>] [--vocab <word vectors>]");
                std::process::exit(2);
            }
        };
        let st = Arc::new(State { dir, room, walls: Mutex::new(None), view: Mutex::new(None), maps: Mutex::new(MapHist { vers: Vec::new() }), streams: Mutex::new(Vec::new()), gone: Mutex::new(Default::default()),
            parts: Mutex::new(None), octidx: Mutex::new(None),
            #[cfg(feature = "search")]
            text_src: (search_model.is_some() || vocab.is_some()).then(|| (search_model.clone(), vocab.clone())),
            #[cfg(feature = "search")]
            text_enc: std::sync::OnceLock::new() });
        learn_hosts(&bind);
        // 다른 프로그램이 이 포트를 이미 들으면(주소가 달라 bind 가 되는 경우 포함) 누구인지 알리고 끝냄
        if let Some(m) = common::port::busy(&bind, port) {
            eprintln!("cannot listen on {bind}:{port}: {m}");
            std::process::exit(1);
        }
        let l = TcpListener::bind((bind.as_str(), port)).unwrap_or_else(|e| {
            eprintln!("cannot listen on {}:{}: {}", bind, port, e);
            std::process::exit(1);
        });
        let _ = l.set_nonblocking(true);
        #[cfg(not(feature = "search"))]
        if search_model.is_some() {
            eprintln!("search: built without the search feature — searching by name only");
        }
        eprintln!("sgview: http://localhost:{}  (memory dir {})", port, st.dir.display());
        let w2 = waker.clone();
        memfs::on_change(move || w2.wake());
        let search: (std::sync::mpsc::Sender<(u64, Vec<u8>)>, std::sync::mpsc::Receiver<(u64, Vec<u8>)>) = std::sync::mpsc::channel();
        livecam::set_waker(waker.clone());
        let jobs = search_thread(st.clone(), search.0.clone(), waker);
        Some(Server { st, l, conns: HashMap::new(), next: 0, seen: u64::MAX, last_other: u64::MAX, quiet: Instant::now(), search, jobs })
    }

    /// 듣는 소켓을 루프 epoll 에 건다
    pub fn register(&self, poll: &mut common::rt::Poll) {
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            poll.add_fd(self.l.as_raw_fd(), TOKEN_BASE, false);
        }
        let _ = poll;
    }

    /// 다음에 봐야 할 때(쉬는 연결 닫기 5 초, 스트림 살아 있음 표시 10 초)
    pub fn timeout(&self) -> Option<Duration> {
        // epoll 이 없는 곳(윈도우 PC): 소켓을 이벤트로 못 받으니 20 ms 마다 깨어 tick 이 직접 본다
        #[cfg(not(target_os = "linux"))]
        return Some(Duration::from_millis(20));
        #[allow(unreachable_code)]
        if self.conns.is_empty() {
            return None;
        }
        let idle = self.conns.values().filter(|c| !c.stream && !c.busy).map(|c| Duration::from_secs(5).saturating_sub(c.last.elapsed())).min();
        let keep = self.conns.values().any(|c| c.stream && c.live.is_none()).then(|| KEEPALIVE.saturating_sub(self.quiet.elapsed()));
        // 실시간 층: 장면이 오면 waker 로 깨고, 조용한 연결은 KEEPALIVE 마다 살아 있음 신호
        let lk = self.conns.values().filter_map(|c| c.live).map(|(_, t)| KEEPALIVE.saturating_sub(t.elapsed())).min();
        let keep = match (keep, lk) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        match (idle, keep) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    /// 루프가 받은 토큰 하나(이 서버 몫이 아니면 무시)
    pub fn event(&mut self, tok: u64, poll: &mut common::rt::Poll) {
        if tok < TOKEN_BASE {
            return;
        }
        if tok == TOKEN_BASE {
            self.accept(poll);
            return;
        }
        let id = tok - TOKEN_BASE - 1;
        self.read(id, poll);
        self.flush(id, poll);
    }

    fn accept(&mut self, poll: &mut common::rt::Poll) {
        while let Ok((c, _)) = self.l.accept() {
            // 열린 연결 상한: 넘으면 새 연결은 받자마자 닫는다(fd · 보낼 버퍼가 끝없이 늘지 않게)
            if self.conns.len() >= MAX_CONNS {
                drop(c);
                continue;
            }
            let _ = c.set_nonblocking(true);
            let _ = c.set_nodelay(true);
            let id = self.next;
            self.next += 1;
            #[cfg(target_os = "linux")]
            {
                use std::os::fd::AsRawFd;
                poll.add_fd(c.as_raw_fd(), TOKEN_BASE + 1 + id, false);
            }
            self.conns.insert(id, Conn { s: c, inb: Vec::new(), out: Vec::new(), off: 0, last: Instant::now(), keep: true, stream: false, busy: false, want_out: false, live: None });
        }
        let _ = poll;
    }

    fn close(&mut self, id: u64, poll: &mut common::rt::Poll) {
        if let Some(c) = self.conns.remove(&id) {
            if c.live.is_some() {
                livecam::watch(false);
            }
            if c.busy {
                self.st.gone.lock().unwrap().insert(id);
            }
            #[cfg(target_os = "linux")]
            {
                use std::os::fd::AsRawFd;
                poll.del_fd(c.s.as_raw_fd());
            }
            let _ = c;
        }
        let _ = poll;
        self.st.streams.lock().unwrap().retain(|s| s.id != id);
    }

    /// 읽을 수 있는 만큼 읽고, 다 온 요청은 차례대로 답한다
    fn read(&mut self, id: u64, poll: &mut common::rt::Poll) {
        let Some(c) = self.conns.get_mut(&id) else { return };
        let mut buf = [0u8; 4096];
        let mut eof = false;
        loop {
            match c.s.read(&mut buf) {
                Ok(0) => {
                    eof = true;
                    break;
                }
                Ok(n) => c.inb.extend_from_slice(&buf[..n]),
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => {
                    eof = true;
                    break;
                }
            }
        }
        c.last = Instant::now();
        if c.stream {
            // 페이지가 스트림에 보내는 것은 없음: 닫혔는지만
            c.inb.clear();
            if eof {
                self.close(id, poll);
            }
            return;
        }
        // 답하고 연결을 닫음(머리가 너무 큼 · 본문이 너무 큼 · 받지 않는 요청)
        let refuse = |c: &mut Conn, code: u16, why: &str| {
            REQ.with(|r| *r.borrow_mut() = ReqCtx::default());
            respond(&mut c.out, code, "text/plain", "", why.as_bytes());
            c.inb.clear();
            c.keep = false;
        };
        while !c.busy && c.keep {
            let Some(end) = c.inb.windows(4).position(|w| w == b"\r\n\r\n") else {
                if c.inb.len() > MAX_HEAD {
                    refuse(c, 431, "request head too large");
                }
                break;
            };
            if end > MAX_HEAD {
                refuse(c, 431, "request head too large");
                break;
            }
            let (line, ctx, body) = parse_head(&String::from_utf8_lossy(&c.inb[..end]));
            if body > MAX_BODY {
                refuse(c, 413, "request body too large");
                break;
            }
            if c.inb.len() < end + 4 + body {
                break; // 본문이 아직 다 오지 않음
            }
            c.inb.drain(..end + 4 + body);
            if let Err(why) = gate(&ctx, &HOSTS.lock().unwrap()) {
                refuse(c, 403, why);
                break;
            }
            REQ.with(|r| *r.borrow_mut() = ctx);
            let mut out = Vec::new();
            handle_one(&mut out, &self.st, &line);
            let ctx = REQ.with(|r| r.borrow().clone());
            c.keep = ctx.keep;
            if ctx.live {
                c.out.extend_from_slice(b"HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nCache-Control: no-store\r\nConnection: close\r\nX-Accel-Buffering: no\r\n\r\n");
                c.stream = true;
                c.keep = true;
                c.live = Some((0, Instant::now()));
                livecam::watch(true);
                break;
            }
            if let Some(bin) = ctx.stream {
                let head = if bin {
                    "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nCache-Control: no-store\r\nConnection: close\r\nX-Accel-Buffering: no\r\n\r\n"
                } else {
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\nConnection: keep-alive\r\nX-Accel-Buffering: no\r\n\r\n"
                };
                c.out.extend_from_slice(head.as_bytes());
                c.stream = true;
                c.keep = true;
                self.st.streams.lock().unwrap().push(StreamClient { id, vv: String::new(), pv: String::new(), bin: bin.then(delta::Client::default) });
                self.seen = u64::MAX; // 새 페이지에 지금 있는 것을 보냄
                break;
            }
            if let Some(q) = ctx.search {
                // 글 인코더(보드 약 75 ms)는 검색 전용 스레드에서(search_thread): 끝나면 답을 걸고 루프를 깨움
                c.busy = true;
                let _ = self.jobs.send(SearchJob { id, ctx: ReqCtx { gzip: ctx.gzip, keep: ctx.keep, ..Default::default() }, q });
                break;
            }
            c.out.extend_from_slice(&out);
        }
        if eof && c.busy {
            // 검색을 기다리던 페이지가 끊음(다음 글자로 앞 요청 취소): 검색 스레드가 건너뛰게 표시하고 닫음
            self.close(id, poll);
            return;
        }
        if eof && !c.busy {
            c.keep = false;
            if c.out.len() <= c.off {
                self.close(id, poll);
            }
        }
    }

    /// 보낼 바이트를 쓸 수 있는 만큼(남으면 쓸 자리를 기다림, 다 썼고 닫을 연결이면 닫음)
    fn flush(&mut self, id: u64, poll: &mut common::rt::Poll) {
        let Some(c) = self.conns.get_mut(&id) else { return };
        while c.off < c.out.len() {
            match c.s.write(&c.out[c.off..]) {
                Ok(0) => break,
                Ok(n) => {
                    c.off += n;
                    c.last = Instant::now(); // 보내는 중인 큰 답은 쉬는 연결이 아님
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => {
                    self.close(id, poll);
                    return;
                }
            }
        }
        if c.off >= c.out.len() {
            c.out.clear();
            c.off = 0;
        } else if c.off > (1 << 20) {
            c.out.drain(..c.off);
            c.off = 0;
        }
        let pending = !c.out.is_empty();
        if pending != c.want_out {
            c.want_out = pending;
            #[cfg(target_os = "linux")]
            {
                use std::os::fd::AsRawFd;
                poll.mod_fd(c.s.as_raw_fd(), TOKEN_BASE + 1 + id, pending);
            }
        }
        if !pending && !c.keep && !c.busy {
            self.close(id, poll);
        }
    }

    /// 루프가 깰 때마다: 끝난 검색 답, 바뀐 것을 스트림 페이지에, 쉬는 연결 닫기
    pub fn tick(&mut self, poll: &mut common::rt::Poll) {
        // epoll 이 없는 곳: 새 연결 · 모든 연결의 읽기 · 쓰기를 여기서 직접
        #[cfg(not(target_os = "linux"))]
        {
            self.accept(poll);
            let ids: Vec<u64> = self.conns.keys().copied().collect();
            for id in ids {
                self.read(id, poll);
                self.flush(id, poll);
            }
        }
        while let Ok((id, out)) = self.search.1.try_recv() {
            if let Some(c) = self.conns.get_mut(&id) {
                c.out.extend_from_slice(&out);
                c.busy = false;
                c.last = Instant::now();
                // 검색을 기다리는 동안 온 다음 요청
                self.read(id, poll);
                self.flush(id, poll);
            }
        }
        let now = memfs::change();
        let keepalive = self.quiet.elapsed() > KEEPALIVE;
        let folder = !memfs::enabled(); // 따로 띄운 뷰어: 폴더를 볼 때마다
        if now != self.seen || keepalive || folder {
            self.seen = now;
            self.push_streams(keepalive, false);
        }
        self.push_live(poll);
        let idle: Vec<u64> = self.conns.iter().filter(|(_, c)| !c.stream && !c.busy && c.last.elapsed() > Duration::from_secs(5)).map(|(k, _)| *k).collect();
        for id in idle {
            self.close(id, poll);
        }
        // 스트림이 막힌 페이지(보낼 바이트 32 MB 넘게 쌓임)는 끊음: 다른 페이지를 붙잡지 않게
        let stuck: Vec<u64> = self.conns.iter().filter(|(_, c)| c.out.len() - c.off > (32 << 20)).map(|(k, _)| *k).collect();
        for id in stuck {
            self.close(id, poll);
        }
        let ids: Vec<u64> = self.conns.iter().filter(|(_, c)| c.out.len() > c.off).map(|(k, _)| *k).collect();
        for id in ids {
            self.flush(id, poll);
        }
        // 청크 점이 남은 페이지: 보낼 바이트가 반 넘게 빠졌으면 다음 몫을 짬(지도가 그대로여도)
        let more = self.st.streams.lock().unwrap().iter().any(|s| {
            s.bin.as_ref().is_some_and(|b| b.pts_pending) && self.conns.get(&s.id).is_some_and(|c| c.out.len() - c.off < delta::PTS_BUDGET / 2)
        });
        if more {
            self.push_streams(false, true);
            let ids: Vec<u64> = self.conns.iter().filter(|(_, c)| c.out.len() > c.off).map(|(k, _)| *k).collect();
            for id in ids {
                self.flush(id, poll);
            }
        }
    }

    /// 열린 스트림 페이지마다 새 것만: pose.json 만 바뀌었으면 위치만, 아니면 view 판 · 지도 · 점 목록까지
    fn push_streams(&mut self, keepalive: bool, more_pts: bool) {
        let st = self.st.clone();
        let pp = st.dir.join("pose.json");
        let mut cl = st.streams.lock().unwrap();
        if cl.is_empty() {
            return;
        }
        // 페이지마다 아직 못 보낸 바이트: 청크 점은 그만큼 줄여 담음(느린 링크에서 쌓이지 않게)
        let backlog: HashMap<u64, usize> = self.conns.iter().map(|(k, c)| (*k, c.out.len() - c.off)).collect();
        let conns = &mut self.conns;
        let mut send = |id: u64, b: &[u8]| {
            if let Some(c) = conns.get_mut(&id) {
                c.out.extend_from_slice(b);
            }
        };
        // pose.json 만 바뀜(장면 사이 위치 200 Hz): 위치만 보내고 view · 지도 · 점 목록은 보지 않음
        let oth = memfs::other();
        if memfs::enabled() && oth == self.last_other && !keepalive && !more_pts {
            if let Some((v, b)) = memfs::get(&pp) {
                let b = b.trim_ascii();
                if b.starts_with(b"{") && b.ends_with(b"}") {
                    let pose = Some((v.clone(), Arc::new(b.to_vec())));
                    let e = std::str::from_utf8(b).ok().map(|t| sse("fpose", &t.replace('\n', " ")));
                    for c in cl.iter_mut() {
                        match c.bin.as_mut() {
                            Some(bc) => {
                                if let Some(f) = delta::pose_frame(bc, &pose) {
                                    send(c.id, &f);
                                }
                            }
                            None => {
                                if let Some(e) = &e {
                                    if c.pv != v {
                                        c.pv = v.clone();
                                        send(c.id, e.as_bytes());
                                    }
                                }
                            }
                        }
                    }
                    self.quiet = Instant::now();
                }
            }
            return;
        }
        self.last_other = oth;
        let vv = view_ver(&st);
        let pose_t = file_ver(&pp).and_then(|v| {
            let t = read_file(&pp)?;
            let b = t.trim_ascii();
            (b.starts_with(b"{") && b.ends_with(b"}")).then(|| (v, Arc::new(b.to_vec())))
        });
        let pose_sse = pose_t.as_ref().and_then(|(v, b)| std::str::from_utf8(b).ok().map(|t| (v.clone(), sse("fpose", &t.replace('\n', " ")))));
        let mut any = false;
        // binary pages: the camera pose goes out first on its own, then the view split once, the map and octree list read once, then a frame per page with only what it lacks
        let has_bin = cl.iter().any(|c| c.bin.is_some());
        if has_bin {
            for c in cl.iter_mut() {
                if let Some(f) = c.bin.as_mut().and_then(|b| delta::pose_frame(b, &pose_t)) {
                    send(c.id, &f);
                }
            }
        }
        let now = has_bin.then(|| {
            let view = load_view(&st).and_then(|v| delta::parts(&st.parts, &v).map(|p| (v, p)));
            let map = current_map(&st);
            let oct = view.as_ref().and_then(|(_, p)| p.oct_ref()).and_then(|(run, path, ver)| delta::oct_idx(&st.octidx, &st.dir, run, &path, ver));
            (view, map, oct, pose_t.clone())
        });
        let hist = now.as_ref().map(|_| st.maps.lock().unwrap().vers.clone()).unwrap_or_default();
        for c in cl.iter_mut() {
            if let Some(b) = c.bin.as_mut() {
                let (view, map, oct, pose) = now.as_ref().unwrap();
                let budget = delta::PTS_BUDGET.saturating_sub(backlog.get(&c.id).copied().unwrap_or(0));
                let n = delta::Now { view: view.clone(), map: map.clone(), map_hist: &hist, oct: oct.clone(), pose: pose.clone(), root: &st.dir, pts_budget: budget };
                if let Some(f) = delta::frame(b, &n).or_else(|| keepalive.then(|| vec![0u8; 4])) {
                    any = true;
                    send(c.id, &f);
                }
                continue;
            }
            let mut out = String::new();
            if let Some(v) = &vv {
                if *v != c.vv {
                    out.push_str(&sse("vv", &serde_json::Value::String(v.clone()).to_string()));
                    c.vv = v.clone();
                }
            }
            if let Some((v, e)) = &pose_sse {
                if *v != c.pv {
                    out.push_str(e);
                    c.pv = v.clone();
                }
            }
            if out.is_empty() && keepalive {
                out.push_str(": keepalive\n\n");
            }
            any |= !out.is_empty();
            if !out.is_empty() {
                send(c.id, out.as_bytes());
            }
        }
        if any {
            self.quiet = Instant::now();
        }
    }

    /// 실시간 층: 보낼 바이트가 다 빠진 연결에만 가장 새 장면(밀린 장면은 건너뜀), 조용하면 살아 있음 신호(길이 0)
    fn push_live(&mut self, poll: &mut common::rt::Poll) {
        let cur = livecam::latest();
        let mut ids = vec![];
        for (id, c) in self.conns.iter_mut() {
            let Some((sent, at)) = c.live else { continue };
            if c.out.len() > c.off {
                continue;
            }
            match &cur {
                Some((s, b)) if *s != sent => {
                    c.out.extend_from_slice(b);
                    c.live = Some((*s, Instant::now()));
                }
                _ if at.elapsed() > KEEPALIVE => {
                    c.out.extend_from_slice(&[0u8; 4]);
                    c.live = Some((sent, Instant::now()));
                }
                _ => continue,
            }
            ids.push(*id);
        }
        for id in ids {
            self.flush(id, poll);
        }
    }

    /// 열린 연결 수(계측)
    pub fn conns(&self) -> usize {
        self.conns.len()
    }
}

/// 검색어를 다시 요청 줄로(풀에서 같은 처리기를 부를 때)
fn enc_uri(v: &str) -> String {
    let mut o = String::new();
    for b in v.bytes() {
        if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) {
            o.push(b as char);
        } else {
            o.push_str(&format!("%{b:02X}"));
        }
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_files_layout() {
        let d = std::env::temp_dir().join(format!("sgview_pack_{}", std::process::id()));
        fs::create_dir_all(d.join("data")).unwrap();
        fs::write(d.join("data/a.ply"), b"abc").unwrap();
        let b = pack_files(&d, &["data/a.ply", "data/none.ply", "../x"]);
        let mut i = 0;
        let mut rd = |n: usize| { let s = &b[i..i + n]; i += n; s.to_vec() };
        let u = |v: Vec<u8>| u32::from_le_bytes([v[0], v[1], v[2], v[3]]);
        assert_eq!(u(rd(4)), 10);
        assert_eq!(rd(10), b"data/a.ply");
        assert_eq!(u(rd(4)), 3);
        assert_eq!(rd(3), b"abc");
        assert_eq!(u(rd(4)), 13);
        rd(13);
        assert_eq!(u(rd(4)), u32::MAX);
        assert_eq!(u(rd(4)), 4);
        rd(4);
        assert_eq!(u(rd(4)), u32::MAX);   // outside the folder: refused like a missing file
        assert_eq!(i, b.len());
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn percent_decode_multibyte() {
        assert_eq!(percent_decode("%ED%95%9C+a"), "한 a");
        // 여러 바이트 글자가 % 바로 뒤 · 끝에 와도 멈추지 않음
        assert_eq!(percent_decode("%한"), "%한");
        assert_eq!(percent_decode("한%"), "한%");
        assert_eq!(percent_decode("a%2"), "a%2");
        assert_eq!(percent_decode("%e1%"), "\u{fffd}%");
        assert_eq!(parse_query("q=%EC%BB%B5&k=3")["q"], "컵");
    }

    #[test]
    fn host_names() {
        assert_eq!(host_name("LocalHost:8092"), "localhost");
        assert_eq!(host_name("[::1]:8092"), "::1");
        assert_eq!(host_name("box.example.ts.net."), "box.example.ts.net");
        assert_eq!(host_name("100.64.0.1"), "100.64.0.1");
    }

    fn ctx(head: &str) -> ReqCtx {
        parse_head(&format!("GET / HTTP/1.1\r\n{head}")).1
    }

    #[test]
    fn gate_checks_host_origin_and_site() {
        let hosts = vec!["box.example.ts.net".to_string(), "100.64.0.1".to_string()];
        assert!(gate(&ctx("Host: 127.0.0.1:8092"), &hosts).is_ok());
        assert!(gate(&ctx("Host: box.example.ts.net\r\nOrigin: https://box.example.ts.net\r\nSec-Fetch-Site: same-origin"), &hosts).is_ok());
        // 테일스케일 serve 가 Host 를 루프백으로 바꿔 넘긴 경우: 페이지 주소는 X-Forwarded-Host
        assert!(gate(&ctx("Host: 127.0.0.1:8092\r\nX-Forwarded-Host: box.example.ts.net\r\nOrigin: https://box.example.ts.net"), &hosts).is_ok());
        assert!(gate(&ctx("Accept: */*"), &hosts).is_err()); // Host 없음
        assert!(gate(&ctx("Host: evil.example:8092"), &hosts).is_err()); // DNS 다시 묶기
        assert!(gate(&ctx("Host: 127.0.0.1:8092\r\nOrigin: https://evil.example"), &hosts).is_err());
        assert!(gate(&ctx("Host: 127.0.0.1:8092\r\nOrigin: null"), &hosts).is_err());
        assert!(gate(&ctx("Host: 127.0.0.1:8092\r\nX-Forwarded-Host: evil.example\r\nOrigin: https://evil.example"), &hosts).is_err());
        assert!(gate(&ctx("Host: 127.0.0.1:8092\r\nSec-Fetch-Site: cross-site"), &hosts).is_err());
        assert!(gate(&ctx("Host: 127.0.0.1:8092\r\nSec-Fetch-Site: same-site"), &hosts).is_err());
    }

    #[test]
    fn head_fields() {
        let (line, c, body) = parse_head("POST /api/reset HTTP/1.1\r\nHost: x\r\nX-PAM: 1\r\nContent-Length: 0");
        assert_eq!(line, "POST /api/reset HTTP/1.1");
        assert!(c.pam && c.keep && body == 0);
        assert_eq!(parse_head("POST / HTTP/1.1\r\nTransfer-Encoding: chunked").2, usize::MAX);
        assert_eq!(parse_head("POST / HTTP/1.1\r\nContent-Length: x").2, usize::MAX);
    }

    #[test]
    fn wall_pose_is_finite_and_near_the_map() {
        let wm = WallMap { ver: String::new(), ig_key: String::new(), w: 100, h: 100, res: 0.05, ox: -2.5, oy: -2.5, cells: vec![0; 100 * 100], segs: vec![], theta: 0.0 };
        let q = |s: &str| parse_query(s);
        assert!(wall_pose(&q("x=inf&y=1"), &wm).is_none());
        assert!(wall_pose(&q("x=1&yaw=NaN"), &wm).is_none());
        let p = wall_pose(&q("x=2e8&y=-1e300"), &wm).unwrap();
        assert_eq!(p, [6.5, -6.5, 0.0]);
        // 잘린 자리에서는 광선이 바로 끝난다
        let t = Instant::now();
        let g = walls::Grid { cells: &wm.cells, w: wm.w, h: wm.h, res: wm.res, ox: wm.ox, oy: wm.oy };
        let _ = walls::wall_state(&g, &wm.segs, &p);
        assert!(t.elapsed() < Duration::from_secs(1));
        assert_eq!(wall_pose(&q(""), &wm), Some([0.0, 0.0, 0.0]));
    }

    #[test]
    fn log_values_are_plain() {
        assert_eq!(log_safe("12.5"), "12.5");
        assert_eq!(log_safe("1\nviewer: fake line\u{1b}[31m"), "1viewerfakeline31m");
        assert_eq!(log_safe(&"9".repeat(100)).len(), 32);
    }

    /// 8492 에 진짜 서버를 띄워 소켓으로 묻는다(8092 · 8093 은 실시간 서버 몫)
    fn ask(req: &[u8]) -> String {
        use std::sync::Once;
        static UP: Once = Once::new();
        UP.call_once(|| {
            let d = std::env::temp_dir().join(format!("sgview_gate_{}", std::process::id()));
            fs::create_dir_all(&d).unwrap();
            let c = Config { dir: Some(d.to_string_lossy().into_owned()), port: 8492, bind: "127.0.0.1".into(), ..Default::default() };
            std::thread::spawn(move || serve(c));
            for _ in 0..100 {
                if TcpStream::connect("127.0.0.1:8492").is_ok() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
        });
        let mut s = TcpStream::connect("127.0.0.1:8492").unwrap();
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let _ = s.write_all(req);
        let mut out = Vec::new();
        let _ = s.read_to_end(&mut out);
        String::from_utf8_lossy(&out).into_owned()
    }

    #[test]
    fn server_refuses_foreign_and_oversized_requests() {
        let local = "Host: 127.0.0.1:8492\r\nConnection: close";
        let page = ask(format!("GET / HTTP/1.1\r\n{local}\r\n\r\n").as_bytes());
        assert!(page.starts_with("HTTP/1.1 200"), "{page:.80}");
        assert!(!page.to_ascii_lowercase().contains("access-control-allow-origin"));
        assert!(ask(b"GET /api/view HTTP/1.1\r\nHost: attacker.example:8492\r\nConnection: close\r\n\r\n").starts_with("HTTP/1.1 403"));
        assert!(ask(format!("GET /file/view.json HTTP/1.1\r\n{local}\r\nOrigin: http://attacker.example\r\n\r\n").as_bytes()).starts_with("HTTP/1.1 403"));
        // 상태를 바꾸는 버튼: GET 은 405, 머리글 없는 POST 는 403, 머리글 있는 POST 만 받음
        assert!(ask(format!("GET /api/reset HTTP/1.1\r\n{local}\r\n\r\n").as_bytes()).starts_with("HTTP/1.1 405"));
        assert!(ask(format!("POST /api/reset HTTP/1.1\r\n{local}\r\nContent-Length: 0\r\n\r\n").as_bytes()).starts_with("HTTP/1.1 403"));
        assert!(ask(format!("POST /api/save HTTP/1.1\r\n{local}\r\nX-PAM: 1\r\nContent-Length: 2\r\n\r\n{{}}").as_bytes()).starts_with("HTTP/1.1 200"));
        assert!(ask(format!("GET /api/search?q=cup HTTP/1.1\r\n{local}\r\n\r\n").as_bytes()).starts_with("HTTP/1.1 403"));
        assert!(ask(format!("GET /api/search-now?q=cup HTTP/1.1\r\n{local}\r\nX-PAM: 1\r\n\r\n").as_bytes()).starts_with("HTTP/1.1 404"));
        assert!(ask(format!("GET /api/metric?event=%0Afake HTTP/1.1\r\n{local}\r\nX-PAM: 1\r\n\r\n").as_bytes()).starts_with("HTTP/1.1 204"));
        // 여러 바이트 글자 질의가 서버를 죽이지 않음
        assert!(ask(format!("GET /api/search?fast=1&q=%한 HTTP/1.1\r\n{local}\r\nX-PAM: 1\r\n\r\n").as_bytes()).starts_with("HTTP/1.1 200"));
        // 끝없는 머리: 431 로 끊음
        let big = format!("GET / HTTP/1.1\r\n{local}\r\nX-Pad: {}\r\n\r\n", "a".repeat(MAX_HEAD + 10));
        assert!(ask(big.as_bytes()).starts_with("HTTP/1.1 431"));
        assert!(ask(format!("POST /api/level HTTP/1.1\r\n{local}\r\nX-PAM: 1\r\nContent-Length: 999999\r\n\r\n").as_bytes()).starts_with("HTTP/1.1 413"));
        assert!(page.contains("PAM_POST"));
    }
}
