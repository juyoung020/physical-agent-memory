//! `pam-arm quality <장면> <기억 폴더> [--floor-z m] [--robot <MJCF>] [--depth-eval <json>]`: 점 지도를 시뮬의 진짜 표면과 맞춰 본다.
//!
//! - 진짜 표면: 같은 훑기 경로의 정답 깊이를 세계로 되돌려 4 mm 칸에 하나씩 모은 점(카메라가 실제로 본 면만). 책상(높이 3 mm 아래) ·
//!   물체(상자 + 10 mm 안)만 남기고 팔은 뺀다.
//! - 지도 점: view.json `scene_points.submap` 의 청크(i16 mm, 청크 자세) → 세계, 그리고 물체마다 따로 든 물체 점(PLY). 지도 z 는 바닥 원점(`--floor-z`)만큼 옮겨져 있어 되돌린다.
//! - 정확도: 지도 점 → 가장 가까운 진짜 점 거리. 완성도: 진짜 점 → 가장 가까운 지도 점이 1 · 2 cm 안인 몫. F = 둘의 조화 평균.
//! - 뷰어용 파일(기억 폴더 `quality/`, 청크와 같은 형식 u32 n + i16 xyz mm(지도 좌표) + u8 rgb):
//!   `map_err.bin` = 지도 점을 오차 색으로(초록 0 → 노랑 1 cm → 빨강 2 cm 이상, 진짜 면에서 5 cm 넘게 떨어진 점 · 영역 밖 점은 자홍),
//!   `truth.bin` = 진짜 표면(지도가 2 cm 안에 덮으면 하늘색, 놓치면 주황).
use crate::sim;
use kin::V3;
use std::collections::HashMap;
use std::path::Path;

const VOX: f64 = 0.004;
const CELL: f64 = 0.02;
const FAR: f64 = 0.05;

struct Grid {
    pts: Vec<V3>,
    cells: HashMap<[i32; 3], Vec<u32>>,
}

impl Grid {
    fn new(pts: Vec<V3>) -> Grid {
        let mut cells: HashMap<[i32; 3], Vec<u32>> = HashMap::new();
        for (i, p) in pts.iter().enumerate() {
            cells.entry(key(p)).or_default().push(i as u32);
        }
        Grid { pts, cells }
    }
    /// 가장 가까운 점까지 거리와 번호(FAR 넘으면 (FAR, None))
    fn nearest(&self, p: &V3) -> (f64, Option<usize>) {
        let k = key(p);
        let (mut best, mut bi) = (FAR * FAR, None);
        for dx in -3..=3 {
            for dy in -3..=3 {
                for dz in -3..=3 {
                    if let Some(v) = self.cells.get(&[k[0] + dx, k[1] + dy, k[2] + dz]) {
                        for &i in v {
                            let q = &self.pts[i as usize];
                            let d = (q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2) + (q[2] - p[2]).powi(2);
                            if d < best {
                                (best, bi) = (d, Some(i as usize));
                            }
                        }
                    }
                }
            }
        }
        (best.sqrt(), bi)
    }
}

fn key(p: &V3) -> [i32; 3] {
    [(p[0] / CELL).floor() as i32, (p[1] / CELL).floor() as i32, (p[2] / CELL).floor() as i32]
}

/// 진짜 표면 점과 이름표(0 = 책상, i + 1 = 물체 i)
fn truth(scene: &sim::Scene, robot_xml: &Path, robot: &kin::Robot) -> Result<(Vec<V3>, Vec<u16>), String> {
    let mut rd = sim::Renderer::new(robot_xml, 640, 480)?;
    let intr = robot.intrinsics(640, 480);
    // 집게 화소는 진짜 표면에서 뺀다(스트림 깊이와 같은 규칙: 높은 물체 상자 안을 지나는 집게 턱이 물체 표면으로 세어지지 않게)
    let grip = crate::grip::Grip::open(robot, robot_xml);
    let mut seen: HashMap<[i32; 3], u16> = HashMap::new();
    for q in sim::path(robot, scene) {
        let mut shot = rd.render(robot, scene, &q);
        if let Some(g) = &grip {
            g.clear(robot, &q, &intr, &mut shot.depth_mm);
        }
        let cam = robot.camera(&q);
        for v in (0..480).step_by(2) {
            for u in (0..640).step_by(2) {
                let g = shot.depth_mm[v * 640 + u] as f64 / 1000.0;
                if g < 0.1 || g > 1.2 || u < 2 || v < 2 || u + 2 >= 640 || v + 2 >= 480 {
                    continue;
                }
                // 점 지도와 같은 면 규칙(비스듬히 본 면 빼기): 지도가 받지 않는 면은 진짜 표면에도 넣지 않는다
                let b = |du: i32, dv: i32| {
                    let (x, y) = ((u as i32 + du) as usize, (v as i32 + dv) as usize);
                    let z = shot.depth_mm[y * 640 + x] as f64 / 1000.0;
                    [(x as f64 - intr.cx) / intr.f * z, (y as f64 - intr.cy) / intr.fy * z, z]
                };
                if !slam::stream::facing(b(0, 0), b) {
                    continue;
                }
                let ray = [(u as f64 + 0.5 - intr.cx) / intr.f * g, -(v as f64 + 0.5 - intr.cy) / intr.fy * g, -g];
                let w: V3 = std::array::from_fn(|r| cam.p[r] + cam.r[r][0] * ray[0] + cam.r[r][1] * ray[1] + cam.r[r][2] * ray[2]);
                let hgt = w[2] - kin::DESK_Z;
                let lab = if hgt < 0.003 {
                    Some(0)
                } else {
                    scene.objs.iter().position(|o| (0..3).all(|a| (w[a] - o.center[a]).abs() <= o.extent[a] / 2.0 + 0.01)).map(|i| i as u16 + 1)
                };
                if let Some(l) = lab {
                    seen.entry([(w[0] / VOX).round() as i32, (w[1] / VOX).round() as i32, (w[2] / VOX).round() as i32]).or_insert(l);
                }
            }
        }
    }
    let mut pts = Vec::with_capacity(seen.len());
    let mut labs = Vec::with_capacity(seen.len());
    for (k, l) in seen {
        pts.push([k[0] as f64 * VOX, k[1] as f64 * VOX, k[2] as f64 * VOX]);
        labs.push(l);
    }
    Ok((pts, labs))
}

/// 지도 점(세계 좌표)
pub fn map_points(mem: &Path, floor_z: f64) -> Result<Vec<V3>, String> {
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(mem.join("view.json")).map_err(|e| format!("view.json: {e}"))?).map_err(|e| e.to_string())?;
    let sm = &v["scene_points"]["submap"];
    let dir = mem.join(sm["dir"].as_str().ok_or("view.json 에 scene_points.submap 없음")?);
    let mut out = vec![];
    for e in sm["list"].as_array().ok_or("submap.list 없음")? {
        let e: Vec<f64> = e.as_array().unwrap().iter().map(|x| x.as_f64().unwrap_or(0.0)).collect();
        let Ok(b) = std::fs::read(dir.join(format!("c{}.bin", e[0] as u64))) else { continue };
        let n = u32::from_le_bytes(b[0..4].try_into().unwrap()) as usize;
        let (r, t) = (&e[3..12], &e[12..15]);
        for i in 0..n {
            let o = 4 + 6 * i;
            let q: [f64; 3] = std::array::from_fn(|k| i16::from_le_bytes([b[o + 2 * k], b[o + 2 * k + 1]]) as f64 * 0.001);
            let mut w: V3 = std::array::from_fn(|a| r[3 * a] * q[0] + r[3 * a + 1] * q[1] + r[3 * a + 2] * q[2] + t[a]);
            w[2] += floor_z;
            out.push(w);
        }
    }
    // 물체 점(배경 지도에서 빼 물체마다 따로 든 점, `objects/O<id>_points.ply` 지도 좌표 f32 xyz + u8 rgb)
    for o in v["objects"].as_array().into_iter().flatten().filter(|o| !matches!(o["state"].as_str(), Some("gone" | "carried"))) {
        let Some(rel) = o["points"]["path"].as_str() else { continue };
        let Ok(b) = std::fs::read(mem.join(rel)) else { continue };
        let Some(h) = b.windows(11).position(|w| w == b"end_header
").map(|i| i + 11) else { continue };
        let n = String::from_utf8_lossy(&b[..h]).lines().find_map(|l| l.strip_prefix("element vertex ").and_then(|x| x.trim().parse::<usize>().ok())).unwrap_or(0);
        for i in 0..n {
            let o = h + 15 * i;
            if o + 15 > b.len() {
                break;
            }
            let f = |k: usize| f32::from_le_bytes(b[o + 4 * k..o + 4 * k + 4].try_into().unwrap()) as f64;
            out.push([f(0), f(1), f(2) + floor_z]);
        }
    }
    Ok(out)
}

fn stats(mut d: Vec<f64>) -> serde_json::Value {
    if d.is_empty() {
        return serde_json::json!(null);
    }
    d.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = d.len() as f64;
    let q = |f: f64| d[((n - 1.0) * f) as usize] * 1000.0;
    serde_json::json!({"n": d.len(), "mean_mm": d.iter().sum::<f64>() / n * 1000.0, "median_mm": q(0.5), "p90_mm": q(0.9),
        "within_1cm": d.iter().filter(|x| **x <= 0.01).count() as f64 / n, "within_2cm": d.iter().filter(|x| **x <= 0.02).count() as f64 / n})
}

fn f1(p: f64, r: f64) -> f64 {
    if p + r > 0.0 { 2.0 * p * r / (p + r) } else { 0.0 }
}

fn write_bin(path: &Path, pts: &[V3], col: &[[u8; 3]], floor_z: f64) {
    let mut b = Vec::with_capacity(4 + pts.len() * 9);
    b.extend_from_slice(&(pts.len() as u32).to_le_bytes());
    for p in pts {
        for (a, x) in p.iter().enumerate() {
            let v = if a == 2 { x - floor_z } else { *x };
            b.extend_from_slice(&((v * 1000.0).round() as i16).to_le_bytes());
        }
    }
    for c in col {
        b.extend_from_slice(c);
    }
    let _ = std::fs::write(path, b);
}

fn err_color(d: f64) -> [u8; 3] {
    if d >= FAR {
        return [230, 60, 230];
    }
    // 초록(0) → 노랑(1 cm) → 빨강(2 cm 이상)
    let t = (d / 0.02).min(1.0);
    if t < 0.5 { [(510.0 * t) as u8, 210, 60] } else { [255, (210.0 * (2.0 - 2.0 * t)) as u8, 40] }
}

pub fn run(scene_p: &Path, mem: &Path, floor_z: f64, robot_xml: &Path, depth_eval: Option<&Path>) -> Result<serde_json::Value, String> {
    let scene = sim::load_scene(scene_p)?;
    let robot = kin::load(robot_xml)?;
    let (tp, tl) = truth(&scene, robot_xml, &robot)?;
    let mp = map_points(mem, floor_z)?;
    // 관심 영역: 진짜 표면 상자 ± 5 cm(밖 점은 "영역 밖"으로 따로 센다)
    let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
    for p in &tp {
        for a in 0..3 {
            lo[a] = lo[a].min(p[a]);
            hi[a] = hi[a].max(p[a]);
        }
    }
    let inside = |p: &V3| (0..3).all(|a| p[a] >= lo[a] - 0.05 && p[a] <= hi[a] + 0.05);
    let mroi: Vec<V3> = mp.iter().filter(|p| inside(p)).cloned().collect();
    let tg = Grid::new(tp.clone());
    let mg = Grid::new(mroi.clone());
    // 지도 → 진짜(정확도), 이름표별로도
    let nl = scene.objs.len() + 1;
    let mut acc_all = vec![];
    let mut acc_lab: Vec<Vec<f64>> = vec![vec![]; nl];
    let mut mcol = vec![];
    for p in &mroi {
        let (d, i) = tg.nearest(p);
        acc_all.push(d);
        if let Some(i) = i {
            acc_lab[tl[i] as usize].push(d);
        }
        mcol.push(err_color(d));
    }
    // 진짜 → 지도(완성도)
    let mut comp_all = vec![];
    let mut comp_lab: Vec<Vec<f64>> = vec![vec![]; nl];
    let mut tcol = vec![];
    for (p, l) in tp.iter().zip(&tl) {
        let (d, _) = mg.nearest(p);
        comp_all.push(d);
        comp_lab[*l as usize].push(d);
        tcol.push(if d <= 0.02 { [90, 200, 255] } else { [255, 140, 30] });
    }
    let qd = mem.join("quality");
    std::fs::create_dir_all(&qd).map_err(|e| e.to_string())?;
    // 영역 밖 점도 자홍으로 함께(진짜 면에서 크게 튄 점이 어디로 갔는지 보이게)
    let mut mall = mroi.clone();
    for p in mp.iter().filter(|p| !inside(p)) {
        mall.push(*p);
        mcol.push(err_color(FAR));
    }
    write_bin(&qd.join("map_err.bin"), &mall, &mcol, floor_z);
    write_bin(&qd.join("truth.bin"), &tp, &tcol, floor_z);
    let frac = |d: &[f64], t: f64| if d.is_empty() { 0.0 } else { d.iter().filter(|x| **x <= t).count() as f64 / d.len() as f64 };
    let part = |a: &[f64], c: &[f64]| {
        serde_json::json!({"accuracy": stats(a.to_vec()), "completeness": stats(c.to_vec()),
            "f_1cm": f1(frac(a, 0.01), frac(c, 0.01)), "f_2cm": f1(frac(a, 0.02), frac(c, 0.02))})
    };
    let mut objs = vec![];
    for (i, o) in scene.objs.iter().enumerate() {
        let mut j = part(&acc_lab[i + 1], &comp_lab[i + 1]);
        j["name"] = serde_json::json!(o.name);
        objs.push(j);
    }
    let mut j = serde_json::json!({
        "truth_points": tp.len(), "map_points": mp.len(), "map_points_outside": mp.len() - mroi.len(),
        "all": part(&acc_all, &comp_all), "desk": part(&acc_lab[0], &comp_lab[0]), "objects": objs,
    });
    if let Some(p) = depth_eval {
        if let Ok(t) = std::fs::read_to_string(p) {
            j["depth"] = serde_json::from_str(&t).unwrap_or(serde_json::json!(null));
        }
    }
    if let Ok(t) = std::fs::read_to_string(mem.join("check.json")) {
        j["check"] = serde_json::from_str(&t).unwrap_or(serde_json::json!(null));
    }
    std::fs::write(qd.join("quality.json"), serde_json::to_string_pretty(&j).unwrap()).map_err(|e| e.to_string())?;
    Ok(j)
}

/// 사람이 읽는 요약
pub fn print(j: &serde_json::Value) {
    let pc = |v: &serde_json::Value| v.as_f64().map(|x| format!("{:.0} %", x * 100.0)).unwrap_or("-".into());
    let mm = |v: &serde_json::Value| v.as_f64().map(|x| format!("{x:.1} mm")).unwrap_or("-".into());
    println!("진짜 표면 점 {} · 지도 점 {} (영역 밖 {})", j["truth_points"], j["map_points"], j["map_points_outside"]);
    let line = |name: &str, p: &serde_json::Value| {
        println!("  {name:42} 정확도 중앙 {:>8} p90 {:>8} · 2 cm 안 {:>5} | 완성도 2 cm {:>5} | F@1cm {:>5} F@2cm {:>5}",
            mm(&p["accuracy"]["median_mm"]), mm(&p["accuracy"]["p90_mm"]), pc(&p["accuracy"]["within_2cm"]),
            pc(&p["completeness"]["within_2cm"]), pc(&p["f_1cm"]), pc(&p["f_2cm"]));
    };
    line("전체", &j["all"]);
    line("책상", &j["desk"]);
    for o in j["objects"].as_array().unwrap() {
        line(o["name"].as_str().unwrap_or(""), o);
    }
}
