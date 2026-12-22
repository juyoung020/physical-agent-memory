//! /bstream: 바뀐 몫만 담은 이진 판(binary delta). 서버는 열린 페이지마다 보낸 판을 기억하고(`Client`), 새 판이 오면
//! 그 페이지가 아직 못 받은 것만 한 덩어리(frame)로 보낸다. 페이지는 Web Worker 에서 풀고 메인 스레드는 적용만.
//!
//! 덩어리 = u32 길이(뒤 바이트 수) + 칸(section) 들. 칸 = u8 종류 + u32 길이 + 몸. 숫자는 모두 little-endian.
//!   1 VER   u16 n + 판 글자, f64 wall(ms, 0 = 없음)
//!   2 HEAD  view.json 의 나머지 키 중 바뀐 것만 담은 JSON 객체(objects · graph.nodes · wall 제외, 없어진 키는 "__del":[…])
//!   3 OBJS  u32 n + n × u32 id(지금 차례, 없는 id 는 지움), u32 m + m × (u32 길이 + 물체 JSON)(새로 · 바뀐 것만)
//!   4 TRAJ  f64 로그 id, u32 from(0 = 새 길), u32 n + n × (f64 t, f64 x, y, z)(덧붙은 점만)
//!   5 MAP   u16 n + 판 글자, u32 w, h, u8 full, u32 k + k × (u32 x0, y0, tw, th + tw·th 바이트)(PGM 줄 차례, 바뀐 32 칸 조각만)
//!   6 OCT   f64 run, u8 reset, u32 n + n × (u8 l, i32 x, y, z, u32 점 수, u32 판)(점이 늘어난 노드만; reset 이면 전부)
//!   7 POSE  pose.json 바이트
//!   8 SUB   f64 run, u8 reset, u32 n × (u32 id, u32 점 판, u32 점 수, f32 × 12 자세(r 행 차례 + p)), u32 m × u32 없어진 id
//!           (청크 점 지도: 자세가 바뀌었거나 점이 는 청크만 — 루프 클로저는 자세만 오고 점은 그대로)
//!   9 PTS   u32 k × (u32 id, u32 점 판, u32 길이 + 청크 점 파일 바이트(u32 n + n × i16 xyz + n × u8 rgb)): 칸 8 로 알린 청크 중
//!           이 페이지가 아직 그 판의 점을 못 받은 것, 한 번도 못 받은 청크 먼저(새 청크부터) · 받은 청크의 새 판은 그 뒤. 한 덩어리에 PTS_BUDGET 바이트까지, 페이지 쪽 보낼 바이트가 쌓여 있으면
//!           줄여서(느린 링크에서 밀린 바이트가 끝없이 늘지 않게) — 남은 것은 다음 덩어리로. 점은 페이지마다 파일 요청 없이 이 연결로만 간다
//!  10 BODY  u32 k × (u32 id, u32 판, u32 길이 + 몸): 물체 틀의 몸 하나를 통째로 바꿈. 몸 = f32 단위(m), f32×3 가운데, f32×3 크기,
//!           u32 np + np × i16 xyz + np × u8 rgb(점), u32 nv + nv × i16 xyz + nv × u8 rgb(메시 꼭짓점), u32 nt + nt × u32 × 3(삼각형),
//!           u32 ns + ns × i16 xyz + ns × u8(완성 모양 점, 1 = 본 겉면 0 = 메운 곳). 점 예산은 칸 9 와 함께 쓰고 몸이 먼저:
//!           못 보낸 몸이 남으면 이미 받은 청크의 새 판을 미룬다(점 지도에서 빠진 점이 몸보다 먼저 사라지지 않게)
//!  11 OPOSE u32 k × (u32 id, u32 flags, f64 t, f32 × 12 자세(r 행 차례 + p)): 움직인 물체만. flags 비트 0 = 0 이면 물체 틀 → 세계,
//!           1 이면 쥔 물체, 물체 틀 → 집게 링크(robot.json 의 "gripper", 페이지가 관절값으로 구함). 몸을 받은 물체의 것만 간다
//! 빈 덩어리(길이 0)는 살아 있음 알림.
use crate::live::View;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

pub const TILE: usize = 32;

/// 한 판을 물체 · 머리로 나눈 것(판마다 한 번, 모든 페이지가 나눠 씀)
pub struct Parts {
    ver: String,
    head: Vec<(String, u64, Vec<u8>)>,
    order: Vec<u32>,
    objs: Vec<(u32, u64, Vec<u8>)>,
    wall: f64,
    oct: Option<(u64, String, i64)>, // (run, octree.json 경로, 판)
    sub: Option<(u64, String, Vec<SubChunk>)>, // 청크 점 지도(판, 점 파일 폴더, 청크 목록): 머리에서는 뺀다
    bodies: Option<(String, Vec<BodyRef>)>,    // 물체 몸(파일 폴더, 목록): 머리에서는 뺀다
    poses: Vec<(u32, Pose)>,                   // 쥐지 않은 물체의 자세(세계): 물체 칸에서는 뺀다
    stamp: f64,
}

/// 물체 몸 하나: 물체 id, 판, 틀 번호(번호를 이어받아 몸이 바뀌면 다름)
#[derive(Clone, PartialEq)]
pub struct BodyRef {
    id: u32,
    ver: u32,
    frame: u32,
}

/// 물체 자세 하나(칸 11)
#[derive(Clone, Copy, PartialEq)]
struct Pose {
    frame: u32,
    flags: u32,
    t: f64,
    m: [f32; 12],
}

impl Pose {
    /// {"R", "p", "t", "frame"[, "flags"]}
    fn of(j: &Value) -> Option<Pose> {
        let mut m = [0f32; 12];
        for (i, q) in m.iter_mut().enumerate() {
            *q = if i < 9 { &j["R"][i / 3][i % 3] } else { &j["p"][i - 9] }.as_f64()? as f32;
        }
        Some(Pose { frame: j["frame"].as_u64()? as u32, flags: j["flags"].as_u64().unwrap_or(0) as u32, t: j["t"].as_f64()?, m })
    }
}

/// 청크 하나: id, 점 판, 점 수, 자세(r 행 차례 9 + p 3)
#[derive(Clone, PartialEq)]
pub struct SubChunk {
    id: u32,
    ver: u32,
    n: u32,
    pose: [f32; 12],
}

/// 옥트리 노드 목록(octree.json 판마다 한 번 읽음)
pub struct OctIdx {
    key: String,
    run: u64,
    nodes: Vec<[i64; 6]>,
}

#[derive(Default)]
pub struct Client {
    vv: String,
    head: HashMap<String, u64>,
    objs: HashMap<u32, u64>,
    order_h: u64,
    traj: (u64, usize),
    map_v: String,
    oct_run: Option<u64>,
    oct: HashMap<(i64, i64, i64, i64), i64>,
    sub_run: Option<u64>,
    sub: HashMap<u32, SubChunk>,
    /// 청크마다 보낸 점 판
    sub_pts: HashMap<u32, u32>,
    /// 아직 못 보낸 청크 점이 있음(보낼 바이트가 줄면 다시 짬)
    pub pts_pending: bool,
    pose_v: String,
    /// 보낸 몸(물체 → 판 · 틀)과 자세, 마지막으로 본 판의 자세 목록과 시각
    body: HashMap<u32, (u32, u32)>,
    opose: HashMap<u32, Pose>,
    poses: HashMap<u32, Pose>,
    stamp: f64,
}

/// 한 덩어리에 담는 청크 점 바이트 상한(Tailscale 중계 약 1 MB/s 에서 0.25 초 몫)
pub const PTS_BUDGET: usize = 256 << 10;

fn fnv(b: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &x in b {
        h = (h ^ x as u64).wrapping_mul(0x100000001b3);
    }
    h
}

impl Parts {
    pub fn oct_ref(&self) -> Option<(u64, String, i64)> {
        self.oct.clone()
    }
}

pub fn parts(cache: &Mutex<Option<Arc<Parts>>>, v: &View) -> Option<Arc<Parts>> {
    if let Some(p) = cache.lock().unwrap().as_ref() {
        if p.ver == v.ver {
            return Some(p.clone());
        }
    }
    let doc = v.doc()?;
    let m = doc.as_object()?;
    let mut head = Vec::new();
    let mut order = Vec::new();
    let mut objs = Vec::new();
    let (mut sub, mut bodies, mut poses) = (None, None, vec![]);
    for (k, x) in m {
        match k.as_str() {
            "objects" => {
                for (i, o) in x.as_array().map(|a| a.as_slice()).unwrap_or(&[]).iter().enumerate() {
                    let id = o["id"].as_u64().unwrap_or(i as u64) as u32;
                    let b = if o["pose"].is_object() {
                        poses.extend(Pose::of(&o["pose"]).map(|p| (id, p)));
                        let mut o = o.clone();
                        o.as_object_mut().unwrap().remove("pose");
                        serde_json::to_vec(&o)
                    } else {
                        serde_json::to_vec(o)
                    }
                    .unwrap_or_default();
                    order.push(id);
                    objs.push((id, fnv(&b), b));
                }
            }
            "wall" => {}
            "scene_points" if x["submap"]["list"].is_array() => {
                // 청크 목록은 칸 8 로 바뀐 것만(자세가 바뀐 청크 · 점이 는 청크), 머리에는 나머지만
                let s = &x["submap"];
                let list = s["list"].as_array().unwrap().iter().filter_map(|e| {
                    let a = e.as_array()?;
                    let g = |i: usize| a.get(i).and_then(|v| v.as_f64());
                    let mut pose = [0f32; 12];
                    for (i, q) in pose.iter_mut().enumerate() {
                        *q = g(3 + i)? as f32;
                    }
                    Some(SubChunk { id: g(0)? as u32, ver: g(1)? as u32, n: g(2)? as u32, pose })
                }).collect();
                sub = Some((s["run"].as_u64().unwrap_or(0), s["dir"].as_str().unwrap_or("").to_string(), list));
                bodies = s["bodies"]["list"].as_array().map(|l| {
                    let n = |e: &Value, i: usize| e[i].as_u64().map(|v| v as u32);
                    (s["bodies"]["dir"].as_str().unwrap_or("").to_string(),
                     l.iter().filter_map(|e| Some(BodyRef { id: n(e, 0)?, ver: n(e, 1)?, frame: n(e, 2)? })).collect())
                });
                let mut y = x.clone();
                if let Some(o) = y["submap"].as_object_mut() {
                    o.remove("list");
                    if bodies.is_some() {
                        o.insert("bodies".into(), true.into()); // 이 지도에는 물체 점이 없음
                    }
                }
                let b = serde_json::to_vec(&y).unwrap_or_default();
                head.push((k.clone(), fnv(&b), b));
            }
            _ => {
                // graph: 지나온 길(nodes)은 따로 보내고 엣지 · 받침면 노드 · 최근 사건만
                let b = if k == "graph" {
                    let mut y = x.clone();
                    if let Some(o) = y.as_object_mut() {
                        o.remove("nodes");
                    }
                    serde_json::to_vec(&y)
                } else {
                    serde_json::to_vec(x)
                }
                .unwrap_or_default();
                head.push((k.clone(), fnv(&b), b));
            }
        }
    }
    let wall = doc["wall"].as_f64().unwrap_or(0.0);
    let o = &doc["scene_points"]["octree"];
    let oct = o["path"].as_str().map(|p| (o["run"].as_u64().unwrap_or(0), p.to_string(), o["ver"].as_i64().unwrap_or(0)));
    let p = Arc::new(Parts { ver: v.ver.clone(), head, order, objs, wall, oct, sub, bodies, poses, stamp: doc["stamp"].as_f64().unwrap_or(0.0) });
    *cache.lock().unwrap() = Some(p.clone());
    Some(p)
}

pub fn oct_idx(cache: &Mutex<Option<Arc<OctIdx>>>, dir: &std::path::Path, run: u64, path: &str, ver: i64) -> Option<Arc<OctIdx>> {
    let key = format!("{run}|{path}|{ver}");
    if let Some(c) = cache.lock().unwrap().as_ref() {
        if c.key == key {
            return Some(c.clone());
        }
    }
    let b = crate::memfs::read(&dir.join(path))?;
    let j: Value = serde_json::from_slice(&b).ok()?;
    if j["run"].as_u64() != Some(run) {
        return None; // 노드 목록이 아직 앞 판(다음 판에서 다시)
    }
    let nodes = j["nodes"].as_array()?.iter().filter_map(|n| {
        let a = n.as_array()?;
        let g = |i: usize| a.get(i).and_then(|x| x.as_i64());
        Some([g(0)?, g(1)?, g(2)?, g(3)?, g(4)?, g(5)?])
    }).collect();
    let o = Arc::new(OctIdx { key, run, nodes });
    *cache.lock().unwrap() = Some(o.clone());
    Some(o)
}

struct W(Vec<u8>);
impl W {
    fn u8(&mut self, v: u8) { self.0.push(v); }
    fn u16(&mut self, v: u16) { self.0.extend_from_slice(&v.to_le_bytes()); }
    fn u32(&mut self, v: u32) { self.0.extend_from_slice(&v.to_le_bytes()); }
    fn i32(&mut self, v: i32) { self.0.extend_from_slice(&v.to_le_bytes()); }
    fn f64(&mut self, v: f64) { self.0.extend_from_slice(&v.to_le_bytes()); }
    fn str16(&mut self, s: &str) { self.u16(s.len() as u16); self.0.extend_from_slice(s.as_bytes()); }
    /// 칸 열기: 길이 자리를 비워 두고 돌려줌
    fn open(&mut self, tag: u8) -> usize { self.u8(tag); self.u32(0); self.0.len() }
    fn close(&mut self, at: usize) { let n = (self.0.len() - at) as u32; self.0[at - 4..at].copy_from_slice(&n.to_le_bytes()); }
}

/// 지도 조각: old(이 페이지가 가진 판)과 다른 32 칸 조각들. 크기가 다르면 None(전체)
fn map_tiles(old: &crate::Pgm, new: &crate::Pgm) -> Option<Vec<(usize, usize, usize, usize)>> {
    if old.w != new.w || old.h != new.h {
        return None;
    }
    let (w, h) = (new.w, new.h);
    let (a, b) = (old.px(), new.px());
    let mut out = Vec::new();
    for ty in (0..h).step_by(TILE) {
        let th = TILE.min(h - ty);
        for tx in (0..w).step_by(TILE) {
            let tw = TILE.min(w - tx);
            if (ty..ty + th).any(|y| a[y * w + tx..y * w + tx + tw] != b[y * w + tx..y * w + tx + tw]) {
                out.push((tx, ty, tw, th));
            }
        }
    }
    Some(out)
}

pub struct Now<'a> {
    pub view: Option<(Arc<View>, Arc<Parts>)>,
    pub map: Option<(String, Arc<crate::Pgm>)>,
    pub map_hist: &'a [(String, Arc<crate::Pgm>)],
    pub oct: Option<Arc<OctIdx>>,
    pub pose: Option<(String, Arc<Vec<u8>>)>,
    /// 기억 폴더(청크 점 파일을 읽을 곳)
    pub root: &'a std::path::Path,
    /// 이번 덩어리에 담을 청크 점 바이트(0 = 담지 않음)
    pub pts_budget: usize,
}

/// 위치만 담은 덩어리(바뀌었을 때): 판 · 지도 · 노드를 짜기 전에 먼저 보낸다(무거운 판이 위치를 늦추지 않게)
pub fn pose_frame(c: &mut Client, pose: &Option<(String, Arc<Vec<u8>>)>) -> Option<Vec<u8>> {
    let (v, b) = pose.as_ref()?;
    if *v == c.pose_v {
        return None;
    }
    let mut w = W(vec![0; 4]);
    let at = w.open(7);
    w.0.extend_from_slice(b);
    w.close(at);
    c.pose_v = v.clone();
    oposes(c, &mut w, pose);
    let n = (w.0.len() - 4) as u32;
    w.0[..4].copy_from_slice(&n.to_le_bytes());
    Some(w.0)
}

/// 몸 파일이 통째로 있나(쓰는 중이면 길이가 안 맞음)
fn whole(b: &[u8]) -> bool {
    let mut o = 28;
    for per in [9, 9, 12, 7] {
        let Some(n) = b.get(o..o + 4) else { return false };
        o += 4 + u32::from_le_bytes([n[0], n[1], n[2], n[3]]) as usize * per;
    }
    o == b.len()
}

/// 칸 10: 이 페이지가 아직 못 받은 몸(예산까지, 적어도 하나). 답: (보낸 바이트, 남은 몸이 있나)
fn bodies(c: &mut Client, w: &mut W, now: &Now, p: &Parts) -> (usize, bool) {
    let Some((dir, list)) = &p.bodies else { return (0, false) };
    let (mut sent, mut left, mut k, mut at) = (0usize, false, 0u32, None);
    for b in list.iter().filter(|b| c.objs.contains_key(&b.id)) {
        if c.body.get(&b.id) == Some(&(b.ver, b.frame)) {
            continue;
        }
        if sent >= now.pts_budget {
            (left, c.pts_pending) = (true, true);
            break;
        }
        let Some(d) = crate::read_file(&now.root.join(dir).join(format!("b{}.bin", b.id))).filter(|d| whole(d)) else {
            left = true;
            continue;
        };
        if at.is_none() {
            at = Some(w.open(10));
            w.u32(0);
        }
        w.u32(b.id);
        w.u32(b.ver);
        w.u32(d.len() as u32);
        w.0.extend_from_slice(&d);
        // 틀이 바뀐 몸은 앞 자세로 그릴 수 없으니 자세도 다시
        if c.body.insert(b.id, (b.ver, b.frame)).is_none_or(|(_, f)| f != b.frame) {
            c.opose.remove(&b.id);
        }
        sent += d.len();
        k += 1;
    }
    if let Some(a) = at {
        w.0[a..a + 4].copy_from_slice(&k.to_le_bytes());
        w.close(a);
    }
    (sent, left)
}

/// 처리한 판이 놓은 장면을 이만큼(s) 지나고도 물체가 그대로면, 받는 쪽이 바로 정한 자세를 버림(처리에서 쥠이 아니었음)
const QUICK_KEEP: f64 = 1.0;

/// 칸 11: 몸을 받은 물체 가운데 자세가 바뀐 것. pose.json 의 "opose"(쥐고 놓는 순간 바로 정한 자세)가 처리한 판보다 새로우면 그것
fn oposes(c: &mut Client, w: &mut W, pose: &Option<(String, Arc<Vec<u8>>)>) {
    if c.body.is_empty() {
        return;
    }
    let quick = pose.as_ref().and_then(|(_, b)| serde_json::from_slice::<Value>(b).ok()).and_then(|j| Some((j["opose"]["id"].as_u64()? as u32, Pose::of(&j["opose"])?)));
    let mut out: Vec<(u32, Pose)> = vec![];
    for (id, (_, frame)) in &c.body {
        let done = c.poses.get(id).filter(|p| p.frame == *frame);
        let q = quick.filter(|(i, q)| i == id && q.frame == *frame).map(|x| x.1);
        let q = q.filter(|q| q.flags & 1 == 1 || done.is_none_or(|p| p.t < q.t && c.stamp < q.t + QUICK_KEEP));
        let Some(p) = q.or(done.copied()) else { continue };
        if c.opose.get(id).is_none_or(|o| (o.flags, o.m) != (p.flags, p.m)) {
            out.push((*id, p));
        }
    }
    if out.is_empty() {
        return;
    }
    out.sort_unstable_by_key(|x| x.0);
    let at = w.open(11);
    w.u32(out.len() as u32);
    for (id, p) in out {
        w.u32(id);
        w.u32(p.flags);
        w.f64(p.t);
        p.m.iter().for_each(|q| w.0.extend_from_slice(&q.to_le_bytes()));
        c.opose.insert(id, p);
    }
    w.close(at);
}

/// 이 페이지가 아직 못 받은 것만 담은 덩어리(없으면 None)
pub fn frame(c: &mut Client, now: &Now) -> Option<Vec<u8>> {
    let mut w = W(vec![0; 4]);
    if let Some((v, p)) = &now.view {
        if v.ver != c.vv {
            let at = w.open(1);
            w.str16(&p.ver);
            w.f64(p.wall);
            w.close(at);
            c.vv = v.ver.clone();
            let ch: Vec<_> = p.head.iter().filter(|(k, h, _)| c.head.get(k) != Some(h)).collect();
            let gone: Vec<_> = c.head.keys().filter(|k| !p.head.iter().any(|(q, _, _)| q == *k)).cloned().collect();
            if !ch.is_empty() || !gone.is_empty() {
                let at = w.open(2);
                w.u8(b'{');
                for (i, (k, _, b)) in ch.iter().enumerate() {
                    if i > 0 {
                        w.u8(b',');
                    }
                    w.0.extend_from_slice(&serde_json::to_vec(k).unwrap_or_default());
                    w.u8(b':');
                    w.0.extend_from_slice(b);
                }
                if !gone.is_empty() {
                    if !ch.is_empty() {
                        w.u8(b',');
                    }
                    w.0.extend_from_slice(b"\"__del\":");
                    w.0.extend_from_slice(&serde_json::to_vec(&gone).unwrap_or_default());
                }
                w.u8(b'}');
                w.close(at);
                c.head = p.head.iter().map(|(k, h, _)| (k.clone(), *h)).collect();
            }
            let oh = fnv(&p.order.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<_>>());
            let changed: Vec<_> = p.objs.iter().filter(|(id, h, _)| c.objs.get(id) != Some(h)).collect();
            if !changed.is_empty() || oh != c.order_h {
                let at = w.open(3);
                w.u32(p.order.len() as u32);
                for id in &p.order {
                    w.u32(*id);
                }
                w.u32(changed.len() as u32);
                for (_, _, b) in &changed {
                    w.u32(b.len() as u32);
                    w.0.extend_from_slice(b);
                }
                w.close(at);
                c.objs = p.objs.iter().map(|(id, h, _)| (*id, *h)).collect();
                c.order_h = oh;
                // 칸 3 에서 빠진 물체는 페이지가 몸도 버린다
                c.body.retain(|id, _| c.objs.contains_key(id));
                c.opose.retain(|id, _| c.objs.contains_key(id));
            }
            c.poses = p.poses.iter().copied().collect();
            c.stamp = p.stamp;
            let (id, n, _) = v.traj_from(usize::MAX);
            let same = id != 0 && id == c.traj.0 && c.traj.1 <= n;
            if !same || n != c.traj.1 {
                let from = if same { c.traj.1 } else { 0 };
                let (_, _, pts) = v.traj_from(from);
                let at = w.open(4);
                w.f64(id as f64);
                w.u32(from as u32);
                w.u32(pts.len() as u32);
                for (t, q) in &pts {
                    w.f64(*t);
                    for x in q {
                        w.f64(*x);
                    }
                }
                w.close(at);
                c.traj = (id, n);
            }
            if let Some((run, _, list)) = &p.sub {
                let reset = c.sub_run != Some(*run);
                if reset {
                    c.sub.clear();
                    c.sub_pts.clear();
                    c.body.clear();
                    c.opose.clear();
                }
                let ch: Vec<&SubChunk> = list.iter().filter(|s| c.sub.get(&s.id) != Some(s)).collect();
                let gone: Vec<u32> = c.sub.keys().filter(|id| !list.iter().any(|s| s.id == **id)).copied().collect();
                if reset || !ch.is_empty() || !gone.is_empty() {
                    let at = w.open(8);
                    w.f64(*run as f64);
                    w.u8(reset as u8);
                    w.u32(ch.len() as u32);
                    for s in &ch {
                        w.u32(s.id);
                        w.u32(s.ver);
                        w.u32(s.n);
                        for q in s.pose {
                            w.0.extend_from_slice(&q.to_le_bytes());
                        }
                    }
                    w.u32(gone.len() as u32);
                    for id in &gone {
                        w.u32(*id);
                        c.sub.remove(id);
                        c.sub_pts.remove(id);
                    }
                    w.close(at);
                    for s in ch {
                        c.sub.insert(s.id, s.clone());
                    }
                    c.sub_run = Some(*run);
                }
            }
        }
    }
    if let Some((ver, cur)) = &now.map {
        if *ver != c.map_v {
            let old = now.map_hist.iter().find(|(v, _)| *v == c.map_v).map(|(_, p)| p.clone());
            let tiles = old.and_then(|o| map_tiles(&o, cur));
            let full = tiles.is_none();
            let tiles = tiles.unwrap_or_else(|| vec![(0, 0, cur.w, cur.h)]);
            let at = w.open(5);
            w.str16(ver);
            w.u32(cur.w as u32);
            w.u32(cur.h as u32);
            w.u8(full as u8);
            w.u32(tiles.len() as u32);
            let px = cur.px();
            for (x0, y0, tw, th) in tiles {
                w.u32(x0 as u32);
                w.u32(y0 as u32);
                w.u32(tw as u32);
                w.u32(th as u32);
                for y in y0..y0 + th {
                    w.0.extend_from_slice(&px[y * cur.w + x0..y * cur.w + x0 + tw]);
                }
            }
            w.close(at);
            c.map_v = ver.clone();
        }
    }
    if let Some(o) = &now.oct {
        let reset = c.oct_run != Some(o.run);
        if reset {
            c.oct.clear();
        }
        let ch: Vec<_> = o.nodes.iter().filter(|n| c.oct.get(&(n[0], n[1], n[2], n[3])) != Some(&n[5])).collect();
        if reset || !ch.is_empty() {
            let at = w.open(6);
            w.f64(o.run as f64);
            w.u8(reset as u8);
            w.u32(ch.len() as u32);
            for n in &ch {
                w.u8(n[0] as u8);
                w.i32(n[1] as i32);
                w.i32(n[2] as i32);
                w.i32(n[3] as i32);
                w.u32(n[4] as u32);
                w.u32(n[5] as u32);
                c.oct.insert((n[0], n[1], n[2], n[3]), n[5]);
            }
            w.close(at);
            c.oct_run = Some(o.run);
        }
    }
    // 청크 점: 이 페이지가 아는(칸 8) 청크 중 그 판의 점을 아직 못 받은 것(점이 다 지워져 0 개가 된 청크도, 앞 판을 받은 페이지에는 빈 판을 보냄).
    // 한 번도 못 받은 청크 먼저(새 청크부터), 받은 청크의 새 판은 그 뒤:
    // 쌓는 중인 마지막 청크는 장면마다 판이 바뀌어 새 청크부터만 고르면 늘 그 청크가 예산을 다 써 다른 청크가 밀렸다
    c.pts_pending = false;
    if let Some((_, p)) = &now.view {
        let (body_bytes, bodies_left) = bodies(c, &mut w, now, p);
        if let Some((_, dir, list)) = &p.sub {
            let mut want: Vec<&SubChunk> = list.iter().filter(|s| !(bodies_left && c.sub_pts.contains_key(&s.id)) && (s.n > 0 || c.sub_pts.contains_key(&s.id)) && c.sub.contains_key(&s.id) && c.sub_pts.get(&s.id) != Some(&s.ver)).collect();
            want.sort_unstable_by_key(|s| (c.sub_pts.contains_key(&s.id), std::cmp::Reverse(s.id)));
            if !want.is_empty() {
                let mut sent = body_bytes;
                let mut at = None;
                let mut k = 0u32;
                for s in want {
                    if sent >= now.pts_budget {
                        c.pts_pending = true;
                        break;
                    }
                    let Some(b) = crate::read_file(&now.root.join(dir).join(format!("c{}.bin", s.id))) else { continue };
                    let n = b.get(..4).map_or(0, |h| u32::from_le_bytes([h[0], h[1], h[2], h[3]]) as usize);
                    if b.len() != 4 + 9 * n {
                        continue; // 쓰는 중(다음 판에서)
                    }
                    if at.is_none() {
                        let a = w.open(9);
                        w.u32(0);
                        at = Some(a);
                    }
                    w.u32(s.id);
                    w.u32(s.ver);
                    w.u32(b.len() as u32);
                    w.0.extend_from_slice(&b);
                    c.sub_pts.insert(s.id, s.ver);
                    sent += b.len();
                    k += 1;
                }
                if let Some(a) = at {
                    w.0[a..a + 4].copy_from_slice(&k.to_le_bytes());
                    w.close(a);
                }
            }
        }
    }
    if let Some((v, b)) = &now.pose {
        if *v != c.pose_v {
            let at = w.open(7);
            w.0.extend_from_slice(b);
            w.close(at);
            c.pose_v = v.clone();
        }
    }
    oposes(c, &mut w, &now.pose);
    if w.0.len() == 4 {
        return None;
    }
    let n = (w.0.len() - 4) as u32;
    w.0[..4].copy_from_slice(&n.to_le_bytes());
    Some(w.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn objects_only_changed() {
        let mk = |ver: u64, a: i64| {
            let head = serde_json::json!({"stamp": 1.0, "objects": [{"id": 1, "a": a}, {"id": 2, "a": 0}], "graph": {"edges": []}});
            Arc::new(View::live(ver, head, crate::live::TrajLog::new(), 0))
        };
        let cache = Mutex::new(None);
        let mut c = Client::default();
        let v1 = mk(1, 0);
        let p1 = parts(&cache, &v1).unwrap();
        let f1 = frame(&mut c, &Now { view: Some((v1.clone(), p1)), map: None, map_hist: &[], oct: None, pose: None, root: std::path::Path::new("."), pts_budget: 0 }).unwrap();
        let v2 = mk(2, 5);
        let p2 = parts(&cache, &v2).unwrap();
        let f2 = frame(&mut c, &Now { view: Some((v2.clone(), p2.clone())), map: None, map_hist: &[], oct: None, pose: None, root: std::path::Path::new("."), pts_budget: 0 }).unwrap();
        assert!(f2.len() < f1.len());
        // 물체 칸: 바뀐 것 하나만
        let s = String::from_utf8_lossy(&f2);
        assert!(s.contains("\"a\":5") && !s.contains("\"a\":0"));
        assert!(frame(&mut c, &Now { view: Some((v2, p2)), map: None, map_hist: &[], oct: None, pose: None, root: std::path::Path::new("."), pts_budget: 0 }).is_none());
    }

    #[test]
    fn submap_sends_changed_chunks_only() {
        let e = |id: u32, px: f64| serde_json::json!([id, 1, 10, 1, 0, 0, 0, 1, 0, 0, 0, 1, px, 0, 0]);
        let mk = |ver: u64, px: f64| {
            let head = serde_json::json!({"stamp": 1.0, "objects": [], "graph": {"edges": []},
                "scene_points": {"run": 1, "submap": {"run": 9, "dir": "chunks/9", "list": [e(0, 0.0), e(1, px)]}}});
            Arc::new(View::live(ver, head, crate::live::TrajLog::new(), 0))
        };
        let cache = Mutex::new(None);
        let mut c = Client::default();
        let v1 = mk(1, 0.0);
        let p1 = parts(&cache, &v1).unwrap();
        frame(&mut c, &Now { view: Some((v1, p1)), map: None, map_hist: &[], oct: None, pose: None, root: std::path::Path::new("."), pts_budget: 0 }).unwrap();
        assert_eq!(c.sub.len(), 2);
        // 청크 1 만 자세가 바뀜: 칸 8 에 하나, 머리(scene_points)는 그대로라 칸 2 없음
        let v2 = mk(2, 0.5);
        let p2 = parts(&cache, &v2).unwrap();
        let f = frame(&mut c, &Now { view: Some((v2, p2)), map: None, map_hist: &[], oct: None, pose: None, root: std::path::Path::new("."), pts_budget: 0 }).unwrap();
        let mut o = 4;
        let mut tags = vec![];
        while o + 5 <= f.len() {
            let len = u32::from_le_bytes(f[o + 1..o + 5].try_into().unwrap()) as usize;
            tags.push(f[o]);
            if f[o] == 8 {
                assert_eq!(u32::from_le_bytes(f[o + 14..o + 18].try_into().unwrap()), 1);
            }
            o += 5 + len;
        }
        assert!(tags.contains(&8) && !tags.contains(&2), "{tags:?}");
    }

    #[test]
    fn emptied_chunk_sent_to_page_that_had_points() {
        // 점 1 개 청크를 받은 페이지에, 점이 다 지워져(빈 곳으로 보임) 0 개가 된 새 판도 칸 9 로 감
        let root = std::env::temp_dir().join(format!("sgview_empty_{}", std::process::id()));
        std::fs::create_dir_all(root.join("chunks/9")).unwrap();
        let file = root.join("chunks/9/c0.bin");
        let e = |ver: u32, n: u32| serde_json::json!([0, ver, n, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);
        let mk = |ver: u64, cv: u32, n: u32| {
            let head = serde_json::json!({"stamp": 1.0, "objects": [], "graph": {"edges": []},
                "scene_points": {"run": 1, "submap": {"run": 9, "dir": "chunks/9", "list": [e(cv, n)]}}});
            Arc::new(View::live(ver, head, crate::live::TrajLog::new(), 0))
        };
        let pts9 = |f: &[u8]| {
            let mut o = 4;
            let mut got = vec![];
            while o + 5 <= f.len() {
                let len = u32::from_le_bytes(f[o + 1..o + 5].try_into().unwrap()) as usize;
                if f[o] == 9 {
                    let n = u32::from_le_bytes(f[o + 21..o + 25].try_into().unwrap());
                    got.push(n);
                }
                o += 5 + len;
            }
            got
        };
        let cache = Mutex::new(None);
        let mut c = Client::default();
        let mut one = 1u32.to_le_bytes().to_vec();
        one.extend_from_slice(&[0; 9]);
        std::fs::write(&file, &one).unwrap();
        let v1 = mk(1, 1, 1);
        let p1 = parts(&cache, &v1).unwrap();
        let f1 = frame(&mut c, &Now { view: Some((v1, p1)), map: None, map_hist: &[], oct: None, pose: None, root: &root, pts_budget: 1 << 20 }).unwrap();
        assert_eq!(pts9(&f1), vec![1]);
        std::fs::write(&file, 0u32.to_le_bytes()).unwrap();
        let v2 = mk(2, 2, 0);
        let p2 = parts(&cache, &v2).unwrap();
        let f2 = frame(&mut c, &Now { view: Some((v2, p2)), map: None, map_hist: &[], oct: None, pose: None, root: &root, pts_budget: 1 << 20 }).unwrap();
        assert_eq!(pts9(&f2), vec![0]);
        let _ = std::fs::remove_dir_all(&root);
    }

    fn sections(f: &[u8]) -> Vec<(u8, Vec<u8>)> {
        let (mut o, mut out) = (4, vec![]);
        while o + 5 <= f.len() {
            let len = u32::from_le_bytes(f[o + 1..o + 5].try_into().unwrap()) as usize;
            out.push((f[o], f[o + 5..o + 5 + len].to_vec()));
            o += 5 + len;
        }
        out
    }

    #[test]
    fn a_body_comes_with_its_pose_and_before_the_map_loses_its_points() {
        let root = std::env::temp_dir().join(format!("sgview_body_{}", std::process::id()));
        std::fs::create_dir_all(root.join("chunks/9")).unwrap();
        std::fs::create_dir_all(root.join("bodies/9")).unwrap();
        let chunk = |n: u32| [&n.to_le_bytes()[..], &vec![0u8; n as usize * 9]].concat();
        // 점 n 개뿐인 몸
        let body = |n: u32| [&[0u8; 28][..], &n.to_le_bytes(), &vec![0u8; n as usize * 9], &[0u8; 12]].concat();
        let pose = |x: f64, t: f64, frame: u32| serde_json::json!({"R": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "p": [x, 0, 0], "t": t, "frame": frame});
        let mk = |ver: u64, stamp: f64, objs: Value, cver: u32, bodies: Value| {
            let head = serde_json::json!({"stamp": stamp, "objects": objs, "graph": {"edges": []},
                "scene_points": {"run": 1, "submap": {"run": 9, "dir": "chunks/9", "list": [[0, cver, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]], "bodies": {"dir": "bodies/9", "list": bodies}}}});
            Arc::new(View::live(ver, head, crate::live::TrajLog::new(), 0))
        };
        let cache = Mutex::new(None);
        let mut c = Client::default();
        let mut go = |c: &mut Client, v: &Arc<View>, quick: Option<Value>, n: u32, budget: usize| {
            let p = parts(&cache, v).unwrap();
            let pose = quick.map(|q| (format!("p{n}"), Arc::new(serde_json::to_vec(&serde_json::json!({"opose": q})).unwrap())));
            sections(&frame(c, &Now { view: Some((v.clone(), p)), map: None, map_hist: &[], oct: None, pose, root: &root, pts_budget: budget }).unwrap_or(vec![0; 4]))
        };
        let tags = |s: &[(u8, Vec<u8>)]| s.iter().map(|x| x.0).filter(|t| *t >= 9).collect::<Vec<_>>();
        std::fs::write(root.join("chunks/9/c0.bin"), chunk(1)).unwrap();
        let v = mk(1, 1.0, serde_json::json!([]), 1, serde_json::json!([]));
        assert_eq!(tags(&go(&mut c, &v, None, 0, 1000)), [9]);
        // 물체 둘이 생기고 지도에서 그 점이 빠짐: 몸이 다 갈 때까지 청크의 새 판은 기다림
        for id in [3, 4] {
            std::fs::write(root.join(format!("bodies/9/b{id}.bin")), body(100)).unwrap();
        }
        let objs = |x: f64, t: f64, frame: u32| serde_json::json!([{"id": 3, "pose": pose(x, t, frame)}, {"id": 4, "pose": pose(0.0, 0.0, 4)}]);
        let two = |ver: u32, frame: u32| serde_json::json!([[3, ver, frame], [4, 1, 4]]);
        let v = mk(2, 2.0, objs(0.0, 0.0, 3), 2, two(1, 3));
        assert_eq!(tags(&go(&mut c, &v, None, 0, 500)), [10, 11]);
        assert!(c.pts_pending);
        assert_eq!(tags(&go(&mut c, &v, None, 0, 5000)), [10, 9, 11]);
        assert!(!c.pts_pending && tags(&go(&mut c, &v, None, 0, 5000)).is_empty());
        // 쥐는 순간: 집게에 대한 자세 하나, 쥔 동안은 다시 안 감
        let held = |flags: u32, x: f64, t: f64| { let mut q = pose(x, t, 3); q["id"] = 3.into(); q["flags"] = flags.into(); q };
        let s = go(&mut c, &v, Some(held(1, 0.5, 2.1)), 1, 5000);
        assert_eq!(tags(&s), [11]);
        let b = &s.last().unwrap().1;
        assert_eq!((b.len(), b[0], b[4], b[8]), (4 + 16 + 48, 1, 3, 1));
        assert!(tags(&go(&mut c, &v, Some(held(1, 0.5, 2.1)), 2, 5000)).is_empty());
        // 놓는 순간 세계 자세, 처리한 판이 그 뒤의 자세를 내면 그것
        assert_eq!(tags(&go(&mut c, &v, Some(held(0, 0.2, 3.0)), 3, 5000)), [11]);
        assert!((c.opose[&3].m[9] - 0.2).abs() < 1e-6);
        let v = mk(3, 3.1, objs(0.21, 3.1, 3), 2, two(1, 3));
        assert_eq!(tags(&go(&mut c, &v, Some(held(0, 0.2, 3.0)), 4, 5000)), [11]);
        assert!((c.opose[&3].m[9] - 0.21).abs() < 1e-6);
        // 번호를 이어받아 몸 · 틀이 바뀜: 새 몸과 새 자세가 한 덩어리, 몸이 없으면 자세만 먼저 가지 않음
        let v = mk(4, 4.0, objs(0.9, 4.0, 7), 2, two(1, 3));
        assert!(tags(&go(&mut c, &v, None, 0, 5000)).is_empty());
        let v = mk(5, 4.1, objs(0.9, 4.0, 7), 2, two(1, 7));
        assert_eq!(tags(&go(&mut c, &v, None, 0, 5000)), [10, 11]);
        // 없어진 물체
        let v = mk(6, 5.0, serde_json::json!([]), 2, serde_json::json!([]));
        go(&mut c, &v, None, 0, 5000);
        assert!(c.body.is_empty() && c.opose.is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }
}
