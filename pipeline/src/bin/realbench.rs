//! 실제 녹화 벤치: 기억 폴더(점 지도 청크 · poses_map · poses_est · 물체 · events.jsonl)를 LiDAR 정답(지도 · 빈 곳 · 경로 · 방)과 견준다.
//!   realbench <기억 폴더> [--ref data/real/lab1126/lidar] [--tum data/real/lab1126] [--window 30] [--max-depth 3.5]
//! 정답 폴더: map.bin(u32 n + n × f32 xyz, 바닥 z = 0 으로 세운 LiDAR 좌표) · free.bin(f32 칸 + u32 n + n × i16 칸 번호, LiDAR 광선이 지나간 빈 칸)
//!   · traj.txt(TUM, OpenCV 카메라 → 같은 좌표) · rooms.json(있으면, 방 외곽선 같은 좌표).
//! 맞춤: poses_map(지도에 넣은 장면의 최종 위치)을 정답 경로에 SE(3)(Horn)로 맞추고, 같은 변환으로 지도 · 물체를 옮긴다.
//! 결과: 화면 표, <기억>/realbench.json, <기억>/realbench.png(위에서 본 겹침 그림).
#[path = "../geom.rs"]
#[allow(dead_code)]
mod geom;
#[path = "../horn.rs"]
#[allow(unused_imports)]
mod horn;
use geom::{FastMap, eig_sym, quat_to_m};
use horn::{M3, V3, angle_deg, apply, mm};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

/// 정답 칸(m): 가까운 점 찾기 칸
const CELL: f64 = 0.1;
/// 면에서 이만큼 안이면 "면 위"(5 cm) · "가까움"(10 cm), 50 cm 안이면 "면에서 떨어짐"(두 겹 · 비틀림), 넘으면 정답 없음
const T5: f64 = 0.05;
const T10: f64 = 0.10;
const FAR: f64 = 0.5;
/// 벽 영역: 정답 면 법선이 수평(|n_z| 이 아래)이고 바닥에서 이 높이 사이
const WALL_NZ: f64 = 0.3;
const WALL_Z: [f64; 2] = [0.3, 2.0];
/// 짧게 살다 잊힌 물체(유령): 생긴 뒤 이 초 안에 forget
const GHOST_S: f64 = 10.0;
/// 그림 칸(m) · 그릴 높이 띠
const PX: f64 = 0.025;
const DRAW_Z: [f64; 2] = [0.1, 2.2];

fn arg<'a>(a: &'a [String], k: &str) -> Option<&'a str> {
    a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).map(|s| s.as_str())
}

fn key(p: &V3, s: f64) -> [i32; 3] {
    [(p[0] / s).floor() as i32, (p[1] / s).floor() as i32, (p[2] / s).floor() as i32]
}

fn d2(a: &V3, b: &V3) -> f64 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)
}

/// 점 칸 색인: 가까운 점 찾기
struct Grid {
    pts: Vec<V3>,
    cells: FastMap<[i32; 3], Vec<u32>>,
}

impl Grid {
    fn new(pts: Vec<V3>) -> Grid {
        let mut cells: FastMap<[i32; 3], Vec<u32>> = FastMap::default();
        for (i, p) in pts.iter().enumerate() {
            cells.entry(key(p, CELL)).or_default().push(i as u32);
        }
        Grid { pts, cells }
    }
    /// r 안의 가장 가까운 점(거리, 번호): 칸을 가까운 껍질부터 넓혀 r 까지
    fn nearest(&self, p: &V3, r: f64) -> Option<(f64, usize)> {
        let k = key(p, CELL);
        let rmax = (r / CELL).ceil() as i32;
        let mut best: Option<(f64, usize)> = None;
        for ring in 0..=rmax {
            // 껍질 ring 의 칸만(안쪽은 이미 봄)
            for dx in -ring..=ring {
                for dy in -ring..=ring {
                    for dz in -ring..=ring {
                        if dx.abs().max(dy.abs()).max(dz.abs()) != ring {
                            continue;
                        }
                        if let Some(v) = self.cells.get(&[k[0] + dx, k[1] + dy, k[2] + dz]) {
                            for &i in v {
                                let d = d2(&self.pts[i as usize], p);
                                if d <= r * r && best.is_none_or(|b| d < b.0) {
                                    best = Some((d, i as usize));
                                }
                            }
                        }
                    }
                }
            }
            // 이 껍질까지 찾은 가장 가까운 점이 다음 껍질의 최소 거리(ring × 칸)보다 가까우면 끝
            if let Some(b) = best {
                if b.0.sqrt() <= ring as f64 * CELL {
                    break;
                }
            }
        }
        best.map(|(d, i)| (d.sqrt(), i))
    }
    /// r 안의 점 번호
    fn within(&self, p: &V3, r: f64, out: &mut Vec<usize>) {
        out.clear();
        let k = key(p, CELL);
        let n = (r / CELL).ceil() as i32;
        for dx in -n..=n {
            for dy in -n..=n {
                for dz in -n..=n {
                    if let Some(v) = self.cells.get(&[k[0] + dx, k[1] + dy, k[2] + dz]) {
                        out.extend(v.iter().map(|&i| i as usize).filter(|&i| d2(&self.pts[i], p) <= r * r));
                    }
                }
            }
        }
    }
}

/// 정답: 점, 점마다 면 법선(평면이 아니면 None), 빈 칸
struct Truth {
    g: Grid,
    normal: Vec<Option<V3>>,
    free: std::collections::HashSet<[i32; 3]>,
    free_vox: f64,
    traj: Vec<(f64, V3, [f64; 4])>,
    rooms: Vec<(String, Vec<[f64; 2]>)>,
}

fn read_f32s(b: &[u8], off: usize, n: usize) -> Vec<f32> {
    (0..n).map(|i| f32::from_le_bytes(b[off + 4 * i..off + 4 * i + 4].try_into().unwrap())).collect()
}

fn read_tum(p: &Path) -> Vec<(f64, V3, [f64; 4])> {
    let t = std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    common::tum::rows(&t).filter(|v| v.len() >= 8).map(|v| (v[0], [v[1], v[2], v[3]], [v[4], v[5], v[6], v[7]])).collect()
}

fn load_truth(dir: &Path) -> Result<Truth, String> {
    let b = std::fs::read(dir.join("map.bin")).map_err(|e| format!("map.bin: {e}"))?;
    let n = u32::from_le_bytes(b[0..4].try_into().unwrap()) as usize;
    let f = read_f32s(&b, 4, 3 * n);
    let pts: Vec<V3> = (0..n).map(|i| [f[3 * i] as f64, f[3 * i + 1] as f64, f[3 * i + 2] as f64]).collect();
    let g = Grid::new(pts);
    // 면 법선: 15 cm 안 이웃의 공분산, 가장 작은 고윳값이 합의 5 % 아래면 평면
    let normal: Vec<Option<V3>> = (0..n)
        .into_par_iter()
        .map_init(Vec::new, |nb, i| {
            g.within(&g.pts[i], 0.15, nb);
            if nb.len() < 6 {
                return None;
            }
            let m = nb.len() as f64;
            let c0: V3 = std::array::from_fn(|k| nb.iter().map(|&j| g.pts[j][k]).sum::<f64>() / m);
            let mut c = [[0.0; 3]; 3];
            for &j in nb.iter() {
                let d: V3 = std::array::from_fn(|k| g.pts[j][k] - c0[k]);
                for r in 0..3 {
                    for s in 0..3 {
                        c[r][s] += d[r] * d[s] / m;
                    }
                }
            }
            let (w, v) = eig_sym(&c);
            (w[0] < 0.05 * (w[0] + w[1] + w[2])).then(|| [v[0][0], v[1][0], v[2][0]])
        })
        .collect();
    let fb = std::fs::read(dir.join("free.bin")).map_err(|e| format!("free.bin: {e}"))?;
    let free_vox = f32::from_le_bytes(fb[0..4].try_into().unwrap()) as f64;
    let nf = u32::from_le_bytes(fb[4..8].try_into().unwrap()) as usize;
    let free = (0..nf)
        .map(|i| {
            let o = 8 + 6 * i;
            std::array::from_fn(|k| i16::from_le_bytes([fb[o + 2 * k], fb[o + 2 * k + 1]]) as i32)
        })
        .collect();
    let traj = read_tum(&dir.join("traj.txt"));
    let mut rooms = vec![];
    if let Ok(t) = std::fs::read_to_string(dir.join("rooms.json")) {
        let v: Value = serde_json::from_str(&t).map_err(|e| format!("rooms.json: {e}"))?;
        for r in v["rooms"].as_array().into_iter().flatten() {
            let pts: Vec<[f64; 2]> = r["outline"].as_array().into_iter().flatten().filter_map(|p| Some([p[0].as_f64()?, p[1].as_f64()?])).collect();
            // 외곽선 점 순서가 다각형 순서가 아니라(방 나누기 도구 출력) 볼록 껍질로 씀: 사무실 방은 거의 직사각형
            let poly = hull(pts);
            // 껍질이 방 넓이의 두 배를 넘으면(ㄱ자 복도 같은 오목한 방) 방 몫으로 쓰지 않음
            let a_room = r["area_m2"].as_f64().unwrap_or(f64::MAX);
            if poly.len() >= 3 && area(&poly) <= 2.0 * a_room {
                rooms.push((r["name"].as_str().unwrap_or("?").to_string(), poly));
            }
        }
        // 점은 그 점을 품은 가장 작은 방으로(겹치는 껍질)
        rooms.sort_by(|a, b| area(&a.1).partial_cmp(&area(&b.1)).unwrap());
    }
    Ok(Truth { g, normal, free, free_vox, traj, rooms })
}

/// 정답 경로를 시각 t 로 보간(앞뒤 0.25 초 안의 두 줄이 있을 때만)
fn ref_at(tr: &[(f64, V3, [f64; 4])], t: f64) -> Option<(V3, M3)> {
    let i = tr.partition_point(|r| r.0 < t);
    if i == 0 || i >= tr.len() {
        return None;
    }
    let (a, b) = (&tr[i - 1], &tr[i]);
    if b.0 - a.0 > 0.25 {
        return None;
    }
    let s = (t - a.0) / (b.0 - a.0);
    let p = std::array::from_fn(|k| a.1[k] * (1.0 - s) + b.1[k] * s);
    let mut q1 = b.2;
    if (0..4).map(|k| a.2[k] * q1[k]).sum::<f64>() < 0.0 {
        q1 = q1.map(|x| -x);
    }
    Some((p, quat_to_m(std::array::from_fn(|k| a.2[k] * (1.0 - s) + q1[k] * s))))
}

/// 위치가 정답과 짝지어진 장면들: (시각, 추정 위치, 추정 회전, 정답 위치, 정답 회전)
type Pair = (f64, V3, M3, V3, M3);

fn pairs_of(est: &[(f64, V3, [f64; 4])], tr: &[(f64, V3, [f64; 4])]) -> Vec<Pair> {
    est.iter().filter_map(|(t, p, q)| ref_at(tr, *t).map(|(gp, gr)| (*t, *p, quat_to_m(*q), gp, gr))).collect()
}

/// SE(3) 맞춤: 추정 → 정답(R, ce, cg)과 Sim(3) 배율(참고)
fn align(ps: &[Pair]) -> (M3, V3, V3, f64) {
    let pp: Vec<(V3, V3)> = ps.iter().map(|x| (x.1, x.3)).collect();
    let (r, ce, cg) = horn::horn(&pp);
    // 배율 = Σ (R(e-ce))·(g-cg) / Σ |e-ce|²
    let (mut num, mut den) = (0.0, 0.0);
    for (e, g) in &pp {
        let d = apply(&r, &ce, &[0.0; 3], e);
        num += (0..3).map(|k| d[k] * (g[k] - cg[k])).sum::<f64>();
        den += d2(e, &ce);
    }
    (r, ce, cg, num / den.max(1e-12))
}

fn rmse(v: &[f64]) -> f64 {
    if v.is_empty() { f64::NAN } else { (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt() }
}

fn quant(v: &[f64], q: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[((s.len() - 1) as f64 * q).round() as usize]
}

fn r3(x: f64) -> Value {
    if x.is_finite() { json!((x * 1000.0).round() / 1000.0) } else { Value::Null }
}

/// 1 초 상대 오차(RPE): 장면 i 와 1 ± 0.15 초 뒤 장면 j 의 상대 움직임을 정답과 견줌 → (시각, 이동 오차 m, 회전 오차 °)
fn rpe(ps: &[Pair]) -> Vec<(f64, f64, f64)> {
    let mut out = vec![];
    for (i, a) in ps.iter().enumerate() {
        let j = ps.partition_point(|b| b.0 < a.0 + 1.0);
        let Some(b) = ps.get(j) else { break };
        if b.0 - a.0 > 1.15 {
            continue;
        }
        let _ = i;
        // 상대 움직임(앞 장면 카메라 좌표): Rᵀ (p_b - p_a), Rᵀ R_b
        let rel = |ra: &M3, pa: &V3, rb: &M3, pb: &V3| -> (V3, M3) {
            let rt = geom::transpose(ra);
            (geom::mv(&rt, &geom::sub(pb, pa)), mm(&rt, rb))
        };
        let (te, re) = rel(&a.2, &a.1, &b.2, &b.1);
        let (tg, rg) = rel(&a.4, &a.3, &b.4, &b.3);
        out.push((a.0, d2(&te, &tg).sqrt(), angle_deg(&re, &rg)));
    }
    out
}

/// 기억 폴더의 지도 점(지도 좌표): 청크 표면 점 + 물체 점. (점, 물체 점인가)
fn map_points(mem: &Path) -> Result<(Vec<V3>, Vec<bool>), String> {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(mem.join("view.json")).map_err(|e| format!("view.json: {e}"))?).map_err(|e| e.to_string())?;
    let sm = &v["scene_points"]["submap"];
    let dir = mem.join(sm["dir"].as_str().ok_or("view.json 에 scene_points.submap 없음")?);
    let (mut out, mut obj) = (vec![], vec![]);
    for e in sm["list"].as_array().ok_or("submap.list 없음")? {
        let e: Vec<f64> = e.as_array().unwrap().iter().map(|x| x.as_f64().unwrap_or(0.0)).collect();
        let Ok(b) = std::fs::read(dir.join(format!("c{}.bin", e[0] as u64))) else { continue };
        let n = u32::from_le_bytes(b[0..4].try_into().unwrap()) as usize;
        let (r, t) = (&e[3..12], &e[12..15]);
        for i in 0..n {
            let o = 4 + 6 * i;
            let q: V3 = std::array::from_fn(|k| i16::from_le_bytes([b[o + 2 * k], b[o + 2 * k + 1]]) as f64 * 0.001);
            out.push(std::array::from_fn(|a| r[3 * a] * q[0] + r[3 * a + 1] * q[1] + r[3 * a + 2] * q[2] + t[a]));
            obj.push(false);
        }
    }
    for o in live_objects(&v) {
        for p in ply_points(&mem.join(o["points"]["path"].as_str().unwrap_or(""))) {
            out.push(p);
            obj.push(true);
        }
    }
    Ok((out, obj))
}

/// 책상 위에 남은 물체(gone · carried 뺌)
fn live_objects(v: &Value) -> Vec<&Value> {
    v["objects"].as_array().into_iter().flatten().filter(|o| !matches!(o["state"].as_str(), Some("gone" | "carried"))).collect()
}

/// 물체 점 PLY(f32 xyz + u8 rgb, 지도 좌표)
fn ply_points(p: &Path) -> Vec<V3> {
    let Ok(b) = std::fs::read(p) else { return vec![] };
    let Some(h) = b.windows(11).position(|w| w == b"end_header\n").map(|i| i + 11) else { return vec![] };
    let n = String::from_utf8_lossy(&b[..h]).lines().find_map(|l| l.strip_prefix("element vertex ").and_then(|x| x.trim().parse::<usize>().ok())).unwrap_or(0);
    (0..n)
        .take_while(|i| h + 15 * i + 15 <= b.len())
        .map(|i| {
            let o = h + 15 * i;
            std::array::from_fn(|k| f32::from_le_bytes(b[o + 4 * k..o + 4 * k + 4].try_into().unwrap()) as f64)
        })
        .collect()
}

/// 점 하나를 정답 면과 견줌
#[derive(Clone, Copy, PartialEq)]
enum Cls {
    /// 면까지 거리(m), 정답 이웃 번호
    Near(f64, usize),
    /// 50 cm 안에 정답 없음 + LiDAR 가 지나간 빈 칸
    Free,
    /// 50 cm 안에 정답 없음 + LiDAR 가 못 본 곳
    Unknown,
}

fn classify(tr: &Truth, p: &V3) -> Cls {
    match tr.g.nearest(p, FAR) {
        Some((d, i)) => {
            // 면 거리: 정답이 평면이면 법선 방향 거리(5 cm 칸 평균 점이라 옆으로 최대 4 cm 벗어난 몫은 뺌), 아니면 점 거리
            let d = match tr.normal[i] {
                Some(n) => {
                    let q = &tr.g.pts[i];
                    let pl = ((p[0] - q[0]) * n[0] + (p[1] - q[1]) * n[1] + (p[2] - q[2]) * n[2]).abs();
                    pl.max(d - 0.04)
                }
                None => d,
            };
            Cls::Near(d, i)
        }
        None if tr.free.contains(&key(p, tr.free_vox)) => Cls::Free,
        None => Cls::Unknown,
    }
}

fn is_wall(tr: &Truth, c: Cls, p: &V3) -> bool {
    matches!(c, Cls::Near(_, i) if tr.normal[i].is_some_and(|n| n[2].abs() < WALL_NZ)) && p[2] > WALL_Z[0] && p[2] < WALL_Z[1]
}

/// 지도 점 무리의 요약
#[derive(Default, Clone)]
struct Acc {
    d: Vec<f64>,
    free: usize,
    unknown: usize,
    wall: usize,
    wall_off: usize,
}

impl Acc {
    fn add(&mut self, tr: &Truth, c: Cls, p: &V3) {
        match c {
            Cls::Near(d, _) => {
                self.d.push(d);
                if is_wall(tr, c, p) {
                    self.wall += 1;
                    self.wall_off += (d > T10) as usize;
                }
            }
            Cls::Free => self.free += 1,
            Cls::Unknown => self.unknown += 1,
        }
    }
    fn json(&self) -> Value {
        let judged = (self.d.len() + self.free) as f64;
        let fr = |n: usize| if judged > 0.0 { r3(n as f64 / judged) } else { Value::Null };
        json!({
            "points": self.d.len() + self.free + self.unknown,
            "median_cm": r3(quant(&self.d, 0.5) * 100.0), "p90_cm": r3(quant(&self.d, 0.9) * 100.0),
            "precision_5cm": fr(self.d.iter().filter(|&&d| d <= T5).count()),
            "precision_10cm": fr(self.d.iter().filter(|&&d| d <= T10).count()),
            "off_10_50cm": fr(self.d.iter().filter(|&&d| d > T10).count()),
            "in_free_space": fr(self.free),
            "unverified": r3(self.unknown as f64 / (judged + self.unknown as f64).max(1.0)),
            "wall_points": self.wall,
            "wall_off_10_50cm": if self.wall > 0 { r3(self.wall_off as f64 / self.wall as f64) } else { Value::Null },
        })
    }
}

/// 정답 점 가운데 카메라가 실제로 잰 것(정답 경로 자세에서 화면 안 · max_depth 안 · 그 화소의 잰 깊이와 맞음)
fn visible_truth(tr: &Truth, tum: &Path, max_depth: f64) -> Result<Vec<bool>, String> {
    let calib: Value = serde_json::from_str(&std::fs::read_to_string(tum.join("calib.json")).map_err(|e| format!("calib.json: {e}"))?).map_err(|e| e.to_string())?;
    let ci = &calib["color_intrinsics"];
    let k = [ci["fx"].as_f64().unwrap_or(0.0), ci["fy"].as_f64().unwrap_or(0.0), ci["ppx"].as_f64().unwrap_or(0.0), ci["ppy"].as_f64().unwrap_or(0.0)];
    let per_m = calib["depth_png_per_m"].as_f64().unwrap_or(1000.0);
    let list = common::tum::read_list(tum.join("depth.txt")).map_err(|e| format!("depth.txt: {e}"))?;
    // 1 초에 한 장
    let mut pick = vec![];
    let mut last = f64::MIN;
    for (t, f) in &list {
        if *t - last >= 1.0 {
            pick.push((*t, f.clone()));
            last = *t;
        }
    }
    // 1 m 칸 색인(카메라 둘레 정답 점만 투영)
    let mut coarse: FastMap<[i32; 3], Vec<u32>> = FastMap::default();
    for (i, p) in tr.g.pts.iter().enumerate() {
        coarse.entry(key(p, 1.0)).or_default().push(i as u32);
    }
    let hits: Vec<Vec<u32>> = pick
        .par_iter()
        .filter_map(|(t, f)| {
            let (c, r) = ref_at(&tr.traj, *t)?;
            let img = image::open(tum.join(f)).ok()?.into_luma16();
            let (w, h) = img.dimensions();
            let dep = img.into_raw();
            let mut out = vec![];
            let kc = key(&c, 1.0);
            let n = max_depth.ceil() as i32;
            for dx in -n..=n {
                for dy in -n..=n {
                    for dz in -n..=n {
                        let Some(v) = coarse.get(&[kc[0] + dx, kc[1] + dy, kc[2] + dz]) else { continue };
                        for &i in v {
                            let p = &tr.g.pts[i as usize];
                            let d = geom::sub(p, &c);
                            // 카메라 좌표 = Rᵀ d
                            let x = r[0][0] * d[0] + r[1][0] * d[1] + r[2][0] * d[2];
                            let y = r[0][1] * d[0] + r[1][1] * d[1] + r[2][1] * d[2];
                            let z = r[0][2] * d[0] + r[1][2] * d[1] + r[2][2] * d[2];
                            if z < 0.2 || z > max_depth {
                                continue;
                            }
                            let (u, vv) = (k[0] * x / z + k[2], k[1] * y / z + k[3]);
                            if u < 0.0 || vv < 0.0 || u >= w as f64 || vv >= h as f64 {
                                continue;
                            }
                            let m = dep[vv as usize * w as usize + u as usize] as f64 / per_m;
                            // 잰 깊이와 맞음(D435 는 멀수록 길게 잼: 3 m 에서 약 6 cm)
                            if m > 0.0 && (m - z).abs() < 0.05 + 0.03 * z {
                                out.push(i);
                            }
                        }
                    }
                }
            }
            Some(out)
        })
        .collect();
    let mut vis = vec![false; tr.g.pts.len()];
    for v in hits {
        for i in v {
            vis[i as usize] = true;
        }
    }
    Ok(vis)
}

/// 볼록 껍질(단조 사슬), 반시계
fn hull(mut p: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    p.sort_by(|a, b| a.partial_cmp(b).unwrap());
    p.dedup();
    if p.len() < 3 {
        return p;
    }
    let cr = |o: &[f64; 2], a: &[f64; 2], b: &[f64; 2]| (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    let mut h: Vec<[f64; 2]> = vec![];
    for pass in 0..2 {
        let start = h.len();
        let it: Box<dyn Iterator<Item = &[f64; 2]>> = if pass == 0 { Box::new(p.iter()) } else { Box::new(p.iter().rev()) };
        for q in it {
            while h.len() >= start + 2 && cr(&h[h.len() - 2], &h[h.len() - 1], q) <= 0.0 {
                h.pop();
            }
            h.push(*q);
        }
        h.pop();
    }
    h
}

fn area(p: &[[f64; 2]]) -> f64 {
    (0..p.len()).map(|i| p[i][0] * p[(i + 1) % p.len()][1] - p[(i + 1) % p.len()][0] * p[i][1]).sum::<f64>().abs() / 2.0
}

/// 점이 든 방(가장 작은 껍질) 번호
fn room_of(rooms: &[(String, Vec<[f64; 2]>)], p: &V3) -> Option<usize> {
    rooms.iter().position(|r| in_poly(&[p[0], p[1]], &r.1))
}

fn in_poly(p: &[f64; 2], poly: &[[f64; 2]]) -> bool {
    let mut c = false;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        let (a, b) = (poly[i], poly[j]);
        if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0] {
            c = !c;
        }
        j = i;
    }
    c
}

/// 방 안 벽 점으로 방의 회전(°) · 밀림(cm)을 잼: 점 → 정답 면 거리(법선 방향)를 줄이는 (yaw, tx, ty) 가우스-뉴턴, 방 중심 기준
fn room_twist(tr: &Truth, pts: &[(V3, usize)], c: [f64; 2]) -> Option<(f64, f64, f64)> {
    if pts.len() < 200 {
        return None;
    }
    let mut x = [0.0f64; 3]; // yaw, tx, ty
    for _ in 0..10 {
        let (s, co) = x[0].sin_cos();
        let mut h = [[0.0; 3]; 3];
        let mut g = [0.0; 3];
        for (p, _) in pts {
            let (dx, dy) = (p[0] - c[0], p[1] - c[1]);
            let q = [c[0] + co * dx - s * dy + x[1], c[1] + s * dx + co * dy + x[2], p[2]];
            // 옮긴 점의 가장 가까운 정답 평면(벽)
            let Some((_, i)) = tr.g.nearest(&q, 0.3) else { continue };
            let Some(n) = tr.normal[i] else { continue };
            if n[2].abs() >= WALL_NZ {
                continue;
            }
            let o = &tr.g.pts[i];
            let r = (q[0] - o[0]) * n[0] + (q[1] - o[1]) * n[1] + (q[2] - o[2]) * n[2];
            // 큰 잔차는 덜 믿음(Huber 5 cm)
            let wgt = if r.abs() < 0.05 { 1.0 } else { 0.05 / r.abs() };
            let dq_dyaw = [-s * dx - co * dy, co * dx - s * dy];
            let jrow = [n[0] * dq_dyaw[0] + n[1] * dq_dyaw[1], n[0], n[1]];
            for a in 0..3 {
                g[a] += wgt * jrow[a] * r;
                for b in 0..3 {
                    h[a][b] += wgt * jrow[a] * jrow[b];
                }
            }
        }
        for a in 0..3 {
            h[a][a] += 1e-6;
        }
        let dx = solve3(&h, &g)?;
        for a in 0..3 {
            x[a] -= dx[a];
        }
        if dx.iter().map(|v| v.abs()).sum::<f64>() < 1e-5 {
            break;
        }
    }
    Some((x[0].to_degrees(), x[1] * 100.0, x[2] * 100.0))
}

fn solve3(a: &M3, b: &V3) -> Option<V3> {
    let det = |m: &M3| m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    let d = det(a);
    if d.abs() < 1e-18 {
        return None;
    }
    Some(std::array::from_fn(|c| {
        let mut m = *a;
        for r in 0..3 {
            m[r][c] = b[r];
        }
        det(&m) / d
    }))
}

/// 물체 사건(events.jsonl): 생긴 · 잊힌 시각
fn events(mem: &Path) -> Vec<(u64, String, f64, Option<V3>)> {
    let t = std::fs::read_to_string(mem.join("events.jsonl")).unwrap_or_default();
    t.lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter_map(|v| {
            let pos = v["pos"].as_array().map(|a| std::array::from_fn(|k| a.get(k).and_then(|x| x.as_f64()).unwrap_or(0.0)));
            Some((v["id"].as_u64()?, v["ev"].as_str()?.to_string(), v["t"].as_f64()?, pos))
        })
        .collect()
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let Some(mem) = a.first().filter(|s| !s.starts_with("--")).map(PathBuf::from) else {
        eprintln!("realbench <기억 폴더> [--ref data/real/lab1126/lidar] [--tum data/real/lab1126] [--window 30] [--max-depth 3.5]");
        std::process::exit(2);
    };
    let refdir = PathBuf::from(arg(&a, "--ref").unwrap_or("data/real/lab1126/lidar"));
    let tum = PathBuf::from(arg(&a, "--tum").unwrap_or("data/real/lab1126"));
    let win: f64 = arg(&a, "--window").and_then(|s| s.parse().ok()).unwrap_or(30.0);
    let max_depth: f64 = arg(&a, "--max-depth").and_then(|s| s.parse().ok()).unwrap_or(3.5);
    let fail = |e: String| -> ! {
        eprintln!("{e}");
        std::process::exit(1)
    };
    let tr = load_truth(&refdir).unwrap_or_else(|e| fail(e));
    let t0 = tr.traj[0].0;

    // ---------------------------------------------------------------- 경로
    let pm = read_tum(&mem.join("poses_map.txt"));
    let ps = pairs_of(&pm, &tr.traj);
    if ps.len() < 10 {
        fail(format!("poses_map.txt 와 정답 경로가 짝지어진 장면 {} 개", ps.len()));
    }
    let (ra, ce, cg, scale) = align(&ps);
    let to_ref = |p: &V3| apply(&ra, &ce, &cg, p);
    let ate: Vec<f64> = ps.iter().map(|x| d2(&to_ref(&x.1), &x.3).sqrt()).collect();
    let rp = rpe(&ps);
    let rp_t: Vec<f64> = rp.iter().map(|x| x.1).collect();
    let rp_r: Vec<f64> = rp.iter().map(|x| x.2).collect();
    // 보낸 위치(poses_est): 따로 맞춤
    let est_j = std::fs::metadata(mem.join("poses_est.txt")).ok().map(|_| {
        let pe = pairs_of(&read_tum(&mem.join("poses_est.txt")), &tr.traj);
        let (r2, c2, g2, _) = align(&pe);
        let e: Vec<f64> = pe.iter().map(|x| d2(&apply(&r2, &c2, &g2, &x.1), &x.3).sqrt()).collect();
        json!({"frames": pe.len(), "ate_rmse_m": r3(rmse(&e)), "ate_max_m": r3(quant(&e, 1.0))})
    });
    // 시간 구간마다
    let t_end = tr.traj.last().unwrap().0;
    let nwin = ((t_end - t0) / win).ceil() as usize;
    let ref_per_win = |w: usize| tr.traj.iter().filter(|r| ((r.0 - t0) / win) as usize == w).count();
    let mut wins = vec![];
    for w in 0..nwin {
        let ix: Vec<usize> = (0..ps.len()).filter(|&i| ((ps[i].0 - t0) / win) as usize == w).collect();
        let e: Vec<f64> = ix.iter().map(|&i| ate[i]).collect();
        let r: Vec<&(f64, f64, f64)> = rp.iter().filter(|x| ((x.0 - t0) / win) as usize == w).collect();
        let rt: Vec<f64> = r.iter().map(|x| x.1).collect();
        let rr: Vec<f64> = r.iter().map(|x| x.2).collect();
        // 정답이 움직인 거리(정지 구간 표시)
        let moved: f64 = tr.traj.windows(2).filter(|p| ((p[0].0 - t0) / win) as usize == w).map(|p| d2(&p[0].1, &p[1].1).sqrt()).sum();
        wins.push(json!({"from_s": w as f64 * win, "to_s": ((w + 1) as f64 * win).min(t_end - t0), "moved_m": r3(moved),
            "mapped": ix.len(), "ref_frames": ref_per_win(w),
            "ate_rmse_m": r3(rmse(&e)), "ate_max_m": r3(quant(&e, 1.0)), "rpe_1s_cm": r3(rmse(&rt) * 100.0), "rpe_1s_deg": r3(rmse(&rr)), "rpe_1s_deg_max": r3(quant(&rr, 1.0))}));
    }

    // ---------------------------------------------------------------- 지도
    let (mp_map, mp_obj) = map_points(&mem).unwrap_or_else(|e| fail(e));
    let mp: Vec<V3> = mp_map.par_iter().map(|p| to_ref(p)).collect();
    let cls: Vec<Cls> = mp.par_iter().map(|p| classify(&tr, p)).collect();
    let mut acc = Acc::default();
    let mut acc_scene = Acc::default();
    for (i, p) in mp.iter().enumerate() {
        acc.add(&tr, cls[i], p);
        if !mp_obj[i] {
            acc_scene.add(&tr, cls[i], p);
        }
    }
    // 완성도: 카메라가 잰 정답 점 가운데 우리 점이 5 · 10 cm 안에 있는 몫
    let vis = visible_truth(&tr, &tum, max_depth).unwrap_or_else(|e| fail(e));
    let ours = Grid::new(mp.clone());
    let cover: Vec<Option<f64>> = (0..tr.g.pts.len()).into_par_iter().map(|i| vis[i].then(|| ours.nearest(&tr.g.pts[i], T10).map_or(1.0, |x| x.0))).collect();
    let nvis = cover.iter().flatten().count().max(1) as f64;
    let comp5 = cover.iter().flatten().filter(|&&d| d <= T5).count() as f64 / nvis;
    let comp10 = cover.iter().flatten().filter(|&&d| d <= T10).count() as f64 / nvis;
    let judged = (acc.d.len() + acc.free) as f64;
    let prec5 = acc.d.iter().filter(|&&d| d <= T5).count() as f64 / judged.max(1.0);
    let prec10 = acc.d.iter().filter(|&&d| d <= T10).count() as f64 / judged.max(1.0);
    let f1 = |p: f64, r: f64| if p + r > 0.0 { 2.0 * p * r / (p + r) } else { 0.0 };

    // ---------------------------------------------------------------- 방
    let mut rooms_j = vec![];
    let room_mp: Vec<Option<usize>> = mp.par_iter().map(|p| room_of(&tr.rooms, p)).collect();
    let room_tr: Vec<Option<usize>> = tr.g.pts.par_iter().map(|p| room_of(&tr.rooms, p)).collect();
    for (ri, (name, poly)) in tr.rooms.iter().enumerate() {
        let mut ra_ = Acc::default();
        let mut wallp = vec![];
        for (i, p) in mp.iter().enumerate() {
            if room_mp[i] == Some(ri) {
                ra_.add(&tr, cls[i], p);
                if is_wall(&tr, cls[i], p) {
                    if let Cls::Near(_, j) = cls[i] {
                        wallp.push((*p, j));
                    }
                }
            }
        }
        let (mut nv, mut c10) = (0usize, 0usize);
        for i in 0..tr.g.pts.len() {
            if let Some(d) = cover[i] {
                if room_tr[i] == Some(ri) {
                    nv += 1;
                    c10 += (d <= T10) as usize;
                }
            }
        }
        let cen = [poly.iter().map(|p| p[0]).sum::<f64>() / poly.len() as f64, poly.iter().map(|p| p[1]).sum::<f64>() / poly.len() as f64];
        let tw = room_twist(&tr, &wallp, cen);
        let mut j = ra_.json();
        j["room"] = json!(name);
        j["completeness_10cm"] = if nv > 0 { r3(c10 as f64 / nv as f64) } else { Value::Null };
        j["yaw_deg"] = tw.map_or(Value::Null, |t| r3(t.0));
        j["shift_cm"] = tw.map_or(Value::Null, |t| r3(t.1.hypot(t.2)));
        if j["points"].as_u64().unwrap_or(0) > 0 || nv > 0 {
            rooms_j.push(j);
        }
    }

    // ---------------------------------------------------------------- 물체
    let view: Value = serde_json::from_str(&std::fs::read_to_string(mem.join("view.json")).unwrap_or_default()).unwrap_or(Value::Null);
    let mut objs = vec![];
    let (mut n_float, mut n_free) = (0, 0);
    for o in live_objects(&view) {
        let pts: Vec<V3> = ply_points(&mem.join(o["points"]["path"].as_str().unwrap_or(""))).iter().map(&to_ref).collect();
        let pos: Option<V3> = o["pos"].as_array().map(|a| to_ref(&std::array::from_fn(|k| a.get(k).and_then(|x| x.as_f64()).unwrap_or(0.0))));
        let c: Vec<Cls> = pts.iter().map(|p| classify(&tr, p)).collect();
        let d: Vec<f64> = c.iter().map(|x| if let Cls::Near(d, _) = x { *d } else { FAR }).collect();
        let free = c.iter().filter(|x| **x == Cls::Free).count() as f64 / c.len().max(1) as f64;
        let med = quant(&d, 0.5);
        // 떠 있음: 점의 절반 넘게 정답 면에서 20 cm 넘게 떨어짐 · 빈 곳: 점의 절반 넘게 LiDAR 가 지나간 빈 칸
        let floating = med > 0.2;
        let in_free = free > 0.5;
        n_float += floating as usize;
        n_free += in_free as usize;
        objs.push(json!({"id": o["id"], "name": o["name"], "n_obs": o["n_obs"], "points": pts.len(), "pos": pos.map(|p| p.map(|x| (x * 1000.0).round() / 1000.0)),
            "surface_median_cm": r3(med * 100.0), "free_fraction": r3(free), "floating": floating, "in_free_space": in_free}));
    }
    // 사건: 생긴 뒤 GHOST_S 초 안에 잊힌 물체(유령)
    let ev = events(&mem);
    let mut born: FastMap<u64, (f64, Option<V3>)> = FastMap::default();
    let (mut n_new, mut n_forget, mut n_gone, mut n_moved) = (0, 0, 0, 0);
    let mut ghosts = vec![];
    for (id, e, t, pos) in &ev {
        match e.as_str() {
            "new" => {
                n_new += 1;
                born.insert(*id, (*t, *pos));
            }
            "pos" => {
                if let Some(b) = born.get_mut(id) {
                    b.1 = pos.or(b.1);
                }
            }
            "forget" => {
                n_forget += 1;
                if let Some((tb, p)) = born.get(id) {
                    if t - tb < GHOST_S {
                        ghosts.push((*id, t - tb, *p));
                    }
                }
            }
            "gone" => n_gone += 1,
            "moved" => n_moved += 1,
            _ => {}
        }
    }
    // 같은 장면 시각에 5 개 넘게 함께 잊힘 = 다시 쌓기가 물체를 새 id 로 바꿔 넣은 것(검출 유령과 가름)
    let mut forget_at: FastMap<u64, usize> = FastMap::default();
    for (_, e, t, _) in &ev {
        if e == "forget" {
            *forget_at.entry((t * 10.0).round() as u64).or_default() += 1;
        }
    }
    let g_batch = ghosts.iter().filter(|g| {
        let tf = ev.iter().find(|x| x.0 == g.0 && x.1 == "forget").map_or(0.0, |x| x.2);
        forget_at.get(&((tf * 10.0).round() as u64)).copied().unwrap_or(0) >= 5
    }).count();
    let gcls: Vec<Cls> = ghosts.iter().filter_map(|g| g.2).map(|p| classify(&tr, &to_ref(&p))).collect();
    let g_on = gcls.iter().filter(|c| matches!(c, Cls::Near(d, _) if *d <= 0.2)).count();
    let g_free = gcls.iter().filter(|c| **c == Cls::Free || matches!(c, Cls::Near(d, _) if *d > 0.2)).count();
    let life: Vec<f64> = ghosts.iter().map(|g| g.1).collect();

    // ---------------------------------------------------------------- 결과
    let summary = json!({
        "memory": mem.to_string_lossy(),
        "trajectory": {"mapped_frames": ps.len(), "ref_frames": tr.traj.len(), "ate_rmse_m": r3(rmse(&ate)), "ate_median_m": r3(quant(&ate, 0.5)), "ate_max_m": r3(quant(&ate, 1.0)),
            "rpe_1s_cm": r3(rmse(&rp_t) * 100.0), "rpe_1s_deg": r3(rmse(&rp_r)), "rpe_1s_deg_max": r3(quant(&rp_r, 1.0)), "sim3_scale": json!((scale * 10000.0).round() / 10000.0),
            "sent_poses": est_j},
        "map": {"all": acc.json(), "scene_only": acc_scene.json(), "visible_truth_points": nvis as usize,
            "completeness_5cm": r3(comp5), "completeness_10cm": r3(comp10), "f_5cm": r3(f1(prec5, comp5)), "f_10cm": r3(f1(prec10, comp10))},
        "objects": {"live": objs.len(), "floating": n_float, "in_free_space": n_free,
            "events": {"new": n_new, "forget": n_forget, "gone": n_gone, "moved": n_moved, "ghosts_under_10s": ghosts.len(), "ghosts_in_batch_forget": g_batch, "ghost_life_median_s": r3(quant(&life, 0.5)),
                "ghosts_on_surface": g_on, "ghosts_off_surface_or_free": g_free}},
    });
    let out = json!({"summary": summary, "windows": wins, "rooms": rooms_j, "objects": objs});
    let _ = std::fs::write(mem.join("realbench.json"), serde_json::to_string_pretty(&out).unwrap());
    print(&out);
    draw(&tr, &mp, &cls, &ps, &to_ref, &mem.join("realbench.png"));
    println!("결과: {} · {}", mem.join("realbench.json").display(), mem.join("realbench.png").display());
}

fn f(v: &Value) -> String {
    match v {
        Value::Number(n) => format!("{}", n),
        Value::Null => "-".into(),
        x => x.to_string(),
    }
}

fn print(o: &Value) {
    let s = &o["summary"];
    let t = &s["trajectory"];
    println!("== 경로 (poses_map, SE(3) 맞춤)");
    println!(
        "  지도 장면 {} / 정답 {} · ATE RMSE {} m · 중앙 {} · 최대 {} · RPE 1 초 {} cm · {}° (최대 {}°) · Sim(3) 배율 {}",
        f(&t["mapped_frames"]), f(&t["ref_frames"]), f(&t["ate_rmse_m"]), f(&t["ate_median_m"]), f(&t["ate_max_m"]), f(&t["rpe_1s_cm"]), f(&t["rpe_1s_deg"]), f(&t["rpe_1s_deg_max"]), f(&t["sim3_scale"])
    );
    if t["sent_poses"].is_object() {
        println!("  보낸 위치(poses_est) {} 장 · ATE RMSE {} m · 최대 {} m", f(&t["sent_poses"]["frames"]), f(&t["sent_poses"]["ate_rmse_m"]), f(&t["sent_poses"]["ate_max_m"]));
    }
    println!("  구간(s)      움직임 m  지도/정답  ATE RMSE  최대 m  RPE cm  RPE °  RPE ° 최대");
    for w in o["windows"].as_array().unwrap() {
        println!(
            "  {:>4}–{:<4}  {:>8}  {:>4}/{:<4}  {:>8}  {:>6}  {:>6}  {:>5}  {:>6}",
            f(&w["from_s"]), f(&w["to_s"]), f(&w["moved_m"]), f(&w["mapped"]), f(&w["ref_frames"]), f(&w["ate_rmse_m"]), f(&w["ate_max_m"]), f(&w["rpe_1s_cm"]), f(&w["rpe_1s_deg"]), f(&w["rpe_1s_deg_max"])
        );
    }
    let m = &s["map"];
    let row = |name: &str, a: &Value| {
        println!(
            "  {name:<10} 점 {:>9} · 면 거리 중앙 {} cm · p90 {} cm · 5 cm 안 {} · 10 cm 안 {} · 10–50 cm 떨어짐 {} · 빈 곳 {} · 정답 없음 {} · 벽 점 {} 중 10–50 cm {}",
            f(&a["points"]), f(&a["median_cm"]), f(&a["p90_cm"]), f(&a["precision_5cm"]), f(&a["precision_10cm"]), f(&a["off_10_50cm"]), f(&a["in_free_space"]), f(&a["unverified"]), f(&a["wall_points"]), f(&a["wall_off_10_50cm"])
        )
    };
    println!("== 지도 (LiDAR 면과 견줌)");
    row("전체", &m["all"]);
    row("배경만", &m["scene_only"]);
    println!("  완성도(카메라가 잰 정답 점 {}) 5 cm {} · 10 cm {} · F 5 cm {} · F 10 cm {}", f(&m["visible_truth_points"]), f(&m["completeness_5cm"]), f(&m["completeness_10cm"]), f(&m["f_5cm"]), f(&m["f_10cm"]));
    if let Some(rs) = o["rooms"].as_array().filter(|r| !r.is_empty()) {
        println!("== 방");
        for r in rs {
            println!(
                "  {:<8} 점 {:>8} · 중앙 {} cm · 10 cm 안 {} · 벽 10–50 cm {} · 완성도 10 cm {} · 회전 {}° · 밀림 {} cm",
                f(&r["room"]).trim_matches('"'), f(&r["points"]), f(&r["median_cm"]), f(&r["precision_10cm"]), f(&r["wall_off_10_50cm"]), f(&r["completeness_10cm"]), f(&r["yaw_deg"]), f(&r["shift_cm"])
            );
        }
    }
    let ob = &s["objects"];
    let e = &ob["events"];
    println!("== 물체");
    println!("  남은 물체 {} · 떠 있음(면에서 20 cm 넘게) {} · LiDAR 빈 곳 {}", f(&ob["live"]), f(&ob["floating"]), f(&ob["in_free_space"]));
    println!(
        "  사건: 생김 {} · 잊힘 {} · 사라짐 {} · 옮김 {} · 10 초 안에 잊힌 유령 {}(그중 다시 쌓기에서 함께 잊힘 {} · 수명 중앙 {} 초, 면 위 {} · 면 밖/빈 곳 {})",
        f(&e["new"]), f(&e["forget"]), f(&e["gone"]), f(&e["moved"]), f(&e["ghosts_under_10s"]), f(&e["ghosts_in_batch_forget"]), f(&e["ghost_life_median_s"]), f(&e["ghosts_on_surface"]), f(&e["ghosts_off_surface_or_free"])
    );
}

/// 위에서 본 그림: 정답 면(회색), 우리 점(초록 5 cm 안 · 노랑 10 cm 안 · 빨강 10–50 cm · 자홍 LiDAR 빈 곳 · 하늘 정답 없음),
/// 정답 경로(파랑) · 우리 경로(주황), 방 외곽선(검정)
fn draw(tr: &Truth, mp: &[V3], cls: &[Cls], ps: &[Pair], to_ref: &dyn Fn(&V3) -> V3, path: &Path) {
    let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
    for p in tr.g.pts.iter().filter(|p| p[2] > DRAW_Z[0] && p[2] < DRAW_Z[1]) {
        for k in 0..2 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let (w, h) = (((hi[0] - lo[0]) / PX) as u32 + 20, ((hi[1] - lo[1]) / PX) as u32 + 20);
    if w > 8000 || h > 8000 {
        return;
    }
    let mut img = image::RgbImage::from_pixel(w, h, image::Rgb([255, 255, 255]));
    let px = |p: &[f64]| -> Option<(u32, u32)> {
        let (x, y) = ((p[0] - lo[0]) / PX + 10.0, (hi[1] - p[1]) / PX + 10.0);
        (x >= 0.0 && y >= 0.0 && (x as u32) < w && (y as u32) < h).then_some((x as u32, y as u32))
    };
    for p in tr.g.pts.iter().filter(|p| p[2] > DRAW_Z[0] && p[2] < DRAW_Z[1]) {
        if let Some((x, y)) = px(p) {
            img.put_pixel(x, y, image::Rgb([150, 150, 150]));
        }
    }
    // 좋은 점부터 그려 나쁜 점이 위에 보이게
    let col = |c: Cls| match c {
        Cls::Near(d, _) if d <= T5 => (0, [40, 170, 60]),
        Cls::Near(d, _) if d <= T10 => (1, [230, 190, 0]),
        Cls::Near(..) => (3, [220, 30, 30]),
        Cls::Free => (4, [210, 0, 210]),
        Cls::Unknown => (2, [90, 180, 230]),
    };
    for layer in 0..5 {
        for (i, p) in mp.iter().enumerate() {
            if p[2] <= DRAW_Z[0] || p[2] >= DRAW_Z[1] {
                continue;
            }
            let (l, c) = col(cls[i]);
            if l == layer {
                if let Some((x, y)) = px(p) {
                    img.put_pixel(x, y, image::Rgb(c));
                }
            }
        }
    }
    let line = |img: &mut image::RgbImage, a: &[f64], b: &[f64], c: [u8; 3]| {
        let n = ((((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt() / PX * 2.0) as usize).max(1);
        for s in 0..=n {
            let t = s as f64 / n as f64;
            if let Some((x, y)) = px(&[a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]) {
                img.put_pixel(x, y, image::Rgb(c));
            }
        }
    };
    for (_, poly) in &tr.rooms {
        for i in 0..poly.len() {
            line(&mut img, &poly[i], &poly[(i + 1) % poly.len()], [0, 0, 0]);
        }
    }
    for wv in tr.traj.windows(2) {
        line(&mut img, &wv[0].1, &wv[1].1, [30, 80, 230]);
    }
    for wv in ps.windows(2) {
        if wv[1].0 - wv[0].0 < 1.0 {
            line(&mut img, &to_ref(&wv[0].1), &to_ref(&wv[1].1), [255, 140, 0]);
        }
    }
    let _ = img.save(path);
}
