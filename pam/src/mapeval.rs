//! 지도 검증 도구.
//!   - `mapstat <ply>`: 점 지도의 높이 분포(책상 아래 · 책상 두께 RMS · 물체 높이대 · 높은 점), 범위
//!   - `stereo <기록…>`: 여러 자세 스테레오(FK 자세만으로 만든 실제 기하)로 자세 · 보정 검증 — 책상 높이(정답 z = −0.015)와
//!     같은 xy 기둥을 서로 다른 기준 사진이 본 높이의 퍼짐(여러 시점 일치, mm)
//!   - `overlay <기록> <번호> <ply> <out.png>`: 실제 손목 사진 · 같은 자세 가상 카메라(지도 점 + 집게 메쉬 윤곽) · 겹침

use crate::{mvs, pipe, source};
use std::path::Path;

fn med(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

pub fn read_ply(p: &Path) -> Vec<([f32; 3], [u8; 3])> {
    let Ok(b) = std::fs::read(p) else { return vec![] };
    let Some(i) = b.windows(11).position(|w| w == b"end_header\n").map(|i| i + 11) else { return vec![] };
    let with_n = String::from_utf8_lossy(&b[..i]).contains("property float nx");
    let (stride, co) = if with_n { (27, 24) } else { (15, 12) };
    b[i..]
        .chunks_exact(stride)
        .map(|c| {
            let f = |k: usize| f32::from_le_bytes([c[k], c[k + 1], c[k + 2], c[k + 3]]);
            ([f(0), f(4), f(8)], [c[co], c[co + 1], c[co + 2]])
        })
        .collect()
}

/// 높이 분포(책상 기준 mm): 책상 아래(< −5), 책상(±5), 낮은 물체(5–50), 높은 것(50–100), 아주 높음(> 100), 책상 두께 RMS(±10 mm 안)
pub fn zstat(pts: &[([f32; 3], [u8; 3])]) -> serde_json::Value {
    let n = pts.len().max(1) as f64;
    let hz: Vec<f64> = pts.iter().map(|(p, _)| (p[2] as f64 - kin::DESK_Z) * 1000.0).collect();
    let frac = |a: f64, b: f64| hz.iter().filter(|h| **h >= a && **h < b).count() as f64 / n;
    let band: Vec<f64> = hz.iter().copied().filter(|h| h.abs() < 10.0).collect();
    let rms = (band.iter().map(|h| h * h).sum::<f64>() / band.len().max(1) as f64).sqrt();
    let r: Vec<f64> = pts.iter().map(|(p, _)| ((p[0] as f64).powi(2) + (p[1] as f64).powi(2)).sqrt()).collect();
    let mut rs = r.clone();
    let (mut xs, mut ys): (Vec<f64>, Vec<f64>) = pts.iter().map(|(p, _)| (p[0] as f64, p[1] as f64)).unzip();
    xs.sort_by(|a, b| a.total_cmp(b));
    ys.sort_by(|a, b| a.total_cmp(b));
    let q = |v: &Vec<f64>, f: f64| if v.is_empty() { f64::NAN } else { v[((v.len() - 1) as f64 * f) as usize] };
    serde_json::json!({
        "points": pts.len(),
        "below_desk_5mm": frac(-1e9, -5.0),
        "desk_pm5mm": frac(-5.0, 5.0),
        "obj_5_50mm": frac(5.0, 50.0),
        "mid_50_100mm": frac(50.0, 100.0),
        "high_gt100mm": frac(100.0, 1e9),
        "desk_rms_mm_within10": rms,
        "x_p1_p99": [q(&xs, 0.01), q(&xs, 0.99)],
        "y_p1_p99": [q(&ys, 0.01), q(&ys, 0.99)],
        "r_median": med(&mut rs),
    })
}

/// 기록의 사진 · 자세들
pub struct Shot {
    pub rgb: Vec<u8>,
    pub w: usize,
    pub h: usize,
    pub cam: kin::Pose,
    pub intr: kin::Intr,
    pub grip_q: f64,
    pub q: [f64; 6],
}
pub fn shots(robot: &kin::Robot, recs: &[std::path::PathBuf], lag: f64, every: usize) -> Vec<Shot> {
    let mut out = vec![];
    for r in recs {
        let items = source::load(r, lag).unwrap_or_else(|e| panic!("{e}"));
        for it in items.iter().step_by(every.max(1)) {
            let Ok(b) = std::fs::read(&it.jpg) else { continue };
            let Ok((rgb, w, h)) = pipe::decode(&b) else { continue };
            let q = kin::rec_to_rad(&it.state);
            let cam = robot.camera(&q);
            if -cam.r[2][2] > -0.34 || cam.p[2] - kin::DESK_Z < 0.06 {
                continue;
            }
            out.push(Shot { intr: robot.intrinsics(w, h), rgb, w, h, cam, grip_q: q[5], q });
        }
    }
    out
}

/// 스테레오 검증: 사진마다 이웃 둘(2–12 cm)과 높이 평면 훑기 → 점. 결과 JSON
pub fn stereo(robot: &kin::Robot, shots: &[Shot]) -> serde_json::Value {
    let excl = pipe::Excl::new(robot, &crate::home("~/skillarm/models/so101/assets"));
    let keys: Vec<mvs::Key> = shots.iter().map(|s| mvs::Key::new(&s.rgb, s.w, s.h, s.cam, s.intr)).collect();
    let nth = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(16);
    let per: Vec<Vec<(kin::V3, [u8; 3])>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..nth)
            .map(|t| {
                let keys = &keys;
                let excl = &excl;
                sc.spawn(move || {
                    let mut out = vec![];
                    for i in (t..keys.len()).step_by(nth) {
                        let ex = excl.now(robot, shots[i].grip_q, &shots[i].intr);
                        let nb = mvs::pick_neighbors(&keys[i], keys);
                        let skip = |u: usize, v: usize| ex.contains(u as f64, v as f64);
                        out.push((i, mvs::sweep(&keys[i], &nb, 2, &skip)));
                    }
                    out
                })
            })
            .collect();
        let mut all: Vec<(usize, Vec<(kin::V3, [u8; 3])>)> = hs.into_iter().flat_map(|h| h.join().unwrap()).collect();
        all.sort_by_key(|x| x.0);
        all.into_iter().map(|x| x.1).collect()
    });
    // 책상 높이: 점 높이 1 mm 칸 표 → 가장 많은 칸(책상) 위치 · 그 ±6 mm 안의 MAD
    let mut hist = vec![0usize; 200];
    let mut all_h = vec![];
    for ps in &per {
        for (p, _) in ps {
            let hmm = (p[2] - kin::DESK_Z) * 1000.0;
            all_h.push(hmm);
            if (-40.0..160.0).contains(&hmm) {
                hist[(hmm + 40.0) as usize] += 1;
            }
        }
    }
    let pk = (0..200).max_by_key(|&i| hist[i]).unwrap_or(0) as f64 - 40.0 + 0.5;
    let mut near: Vec<f64> = all_h.iter().copied().filter(|h| (h - pk).abs() < 6.0).collect();
    let dm = med(&mut near);
    let mut dev: Vec<f64> = near.iter().map(|h| (h - dm).abs()).collect();
    let desk_mad = med(&mut dev);
    let below = all_h.iter().filter(|h| **h < -5.0).count() as f64 / all_h.len().max(1) as f64;
    // 여러 시점 일치: 4 mm xy 기둥마다 기준 사진별 높이 중앙값 → 기둥 안 기준 사진들의 퍼짐(중앙값과의 차)
    use std::collections::HashMap;
    let mut col: HashMap<(i32, i32), HashMap<usize, Vec<f64>>> = HashMap::new();
    for (i, ps) in per.iter().enumerate() {
        for (p, _) in ps {
            col.entry(((p[0] / 0.004).floor() as i32, (p[1] / 0.004).floor() as i32)).or_default().entry(i).or_default().push(p[2]);
        }
    }
    let mut spread = vec![];
    let mut spread_desk = vec![];
    for refs in col.values() {
        if refs.len() < 2 {
            continue;
        }
        let mut zs: Vec<f64> = refs.values().map(|v| {
            let mut v = v.clone();
            med(&mut v)
        }).collect();
        let m = med(&mut zs.clone());
        let mut d: Vec<f64> = zs.iter_mut().map(|z| (*z - m).abs() * 1000.0).collect();
        let s = med(&mut d);
        spread.push(s);
        if ((m - kin::DESK_Z) * 1000.0).abs() < 6.0 {
            spread_desk.push(s);
        }
    }
    let n_pts: usize = per.iter().map(|p| p.len()).sum();
    serde_json::json!({
        "frames": shots.len(),
        "stereo_points": n_pts,
        "points_per_frame": n_pts as f64 / shots.len().max(1) as f64,
        "hist_5mm_from_-40": hist.chunks(5).map(|c| c.iter().sum::<usize>()).collect::<Vec<_>>(),
        "desk_peak_mm_rel_model": pk,
        "desk_median_mm_rel_model": dm,
        "desk_mad_mm": desk_mad,
        "below_desk_5mm_frac": below,
        "multiview_columns": spread.len(),
        "multiview_spread_mm_median": med(&mut spread),
        "multiview_spread_desk_mm_median": med(&mut spread_desk),
    })
}

/// 사진 · 가상 카메라(지도 점 z-버퍼 + 집게 메쉬 윤곽) · 50 % 겹침을 가로로 이어 PNG
pub fn overlay(robot: &kin::Robot, s: &Shot, pts: &[([f32; 3], [u8; 3])], out: &Path) -> serde_json::Value {
    let (w, h) = (s.w, s.h);
    let mut zb = vec![f32::INFINITY; w * h];
    let mut ren = vec![0u8; w * h * 3];
    for (p, c) in pts {
        let pw = [p[0] as f64, p[1] as f64, p[2] as f64];
        let Some((u, v, d)) = s.intr.project(&s.cam, pw) else { continue };
        // 2 mm 점의 화면 반지름
        let r = ((s.intr.f * 0.0012 / d).ceil() as i64).clamp(1, 6);
        let (ui, vi) = (u as i64, v as i64);
        for dy in -r..=r {
            for dx in -r..=r {
                let (x, y) = (ui + dx, vi + dy);
                if x < 0 || y < 0 || x >= w as i64 || y >= h as i64 || dx * dx + dy * dy > r * r {
                    continue;
                }
                let o = y as usize * w + x as usize;
                if (d as f32) < zb[o] {
                    zb[o] = d as f32;
                    ren[o * 3..o * 3 + 3].copy_from_slice(c);
                }
            }
        }
    }
    // 집게 윤곽(원래 해상도 마스크의 경계)
    let sm = kin::SelfMask::new(robot, &crate::home("~/skillarm/models/so101/assets"), &["gripper", "moving_jaw_so101_v1"], 1).unwrap();
    let m = sm.mask(robot, s.grip_q, &s.intr);
    let edge = |x: usize, y: usize| -> bool {
        let at = |x: usize, y: usize| m.get(y * w + x).copied().unwrap_or(0) == 1;
        at(x, y) && (x == 0 || y == 0 || x + 1 >= w || y + 1 >= h || !at(x - 1, y) || !at(x + 1, y) || !at(x, y - 1) || !at(x, y + 1))
    };
    // 지도 점이 덮은 화소에서 사진과의 밝기 상관(겹침 정도)
    let (mut sa, mut sb, mut saa, mut sbb, mut sab, mut n) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for o in 0..w * h {
        if zb[o].is_finite() {
            let a = s.rgb[o * 3..o * 3 + 3].iter().map(|x| *x as f64).sum::<f64>();
            let b = ren[o * 3..o * 3 + 3].iter().map(|x| *x as f64).sum::<f64>();
            sa += a;
            sb += b;
            saa += a * a;
            sbb += b * b;
            sab += a * b;
            n += 1.0;
        }
    }
    let ncc = if n > 10.0 { (sab / n - sa / n * sb / n) / ((saa / n - (sa / n).powi(2)).sqrt() * (sbb / n - (sb / n).powi(2)).sqrt()).max(1e-9) } else { f64::NAN };
    let cov = n / (w * h) as f64;
    let ow = w * 3;
    let mut img = vec![0u8; ow * h * 3];
    for y in 0..h {
        for x in 0..w {
            let o = y * w + x;
            let ph = &s.rgb[o * 3..o * 3 + 3];
            let rn: [u8; 3] = if zb[o].is_finite() { [ren[o * 3], ren[o * 3 + 1], ren[o * 3 + 2]] } else { [24, 26, 32] };
            let e = edge(x, y);
            for k in 0..3 {
                let g = [0u8, 255, 0][k];
                img[(y * ow + x) * 3 + k] = if e { g } else { ph[k] };
                img[(y * ow + w + x) * 3 + k] = if e { g } else { rn[k] };
                let bl = if zb[o].is_finite() { (ph[k] as u16 + rn[k] as u16) / 2 } else { ph[k] as u16 };
                img[(y * ow + 2 * w + x) * 3 + k] = if e { g } else { bl as u8 };
            }
        }
    }
    let _ = std::fs::write(out, common::img::png_rgb(ow as u32, h as u32, &img));
    serde_json::json!({"ncc_photo_vs_map": ncc, "map_coverage": cov})
}

pub fn main(args: &[String]) {
    let robot = crate::load_robot();
    match args.first().map(|s| s.as_str()) {
        Some("mapstat") => {
            for p in &args[1..] {
                let pts = read_ply(&crate::home(p));
                println!("{} {}", p, zstat(&pts));
            }
        }
        Some("stereo") => {
            let recs: Vec<_> = args[1..].iter().map(|p| crate::home(p)).collect();
            let sh = shots(&robot, &recs, kin::CAM_LAG_S, 1);
            println!("{}", stereo(&robot, &sh));
        }
        Some("overlay") => {
            let rec = crate::home(&args[1]);
            let idx: usize = args[2].parse().unwrap();
            let pts = read_ply(&crate::home(&args[3]));
            let sh = shots(&robot, &[rec], kin::CAM_LAG_S, 1);
            let s = &sh[idx.min(sh.len() - 1)];
            println!("{}", overlay(&robot, s, &pts, &crate::home(&args[4])));
        }
        Some("selfcal") => {
            let out = crate::home(&args[1]);
            let every: usize = args[2].parse().unwrap();
            let recs: Vec<_> = args[3..].iter().map(|p| crate::home(p)).collect();
            let sh = shots(&robot, &recs, kin::CAM_LAG_S, every);
            println!("{}", selfcal(&robot, &sh, &out));
        }
        Some("slamdiag") => {
            let out = crate::home(&args[1]);
            let recs: Vec<_> = args[2..].iter().map(|p| crate::home(p)).collect();
            println!("{}", slamdiag(&robot, &recs, &out));
        }
        Some("rebuild") => {
            let out = crate::home(&args[1]);
            let recs: Vec<_> = args[2..].iter().map(|p| crate::home(p)).collect();
            println!("{}", rebuild(&robot, &recs, &out));
        }
        Some("eraser") => {
            // mapeval eraser <depth|stereo> <기선 최소 m> <에피소드…>
            let st = args[1] == "stereo";
            let bmin: f64 = args[2].parse().unwrap();
            let eps: Vec<_> = args[3..].iter().map(|p| crate::home(p)).collect();
            println!("{}", eraser(&robot, &eps, st, bmin));
        }
        Some("ortho") => {
            // mapeval ortho <ply> <out.png> [해상도 mm]
            let pts = read_ply(&crate::home(&args[1]));
            let res = args.get(3).and_then(|s| s.parse::<f64>().ok()).unwrap_or(1.0) / 1000.0;
            // 범위(선택): x0 y0 x1 y1
            let bb: Vec<f64> = args.get(4..8).map(|s| s.iter().map(|x| x.parse().unwrap()).collect()).unwrap_or_else(|| vec![-0.15, -0.45, 0.6, 0.45]);
            let (img, w, h) = ortho(&pts, bb[0], bb[1], bb[2], bb[3], res);
            let _ = std::fs::write(crate::home(&args[2]), common::img::png_rgb(w as u32, h as u32, &img));
        }
        Some("pitch") => {
            // mapeval pitch <ply> <cx> <cy> <반폭 m>
            let pts = read_ply(&crate::home(&args[1]));
            let f = |i: usize| args[i].parse::<f64>().unwrap();
            println!("{:?}", pitch(&pts, f(2), f(3), f(4)));
        }
        Some("planeproj") => {
            // mapeval planeproj <기록> <번호> <높이 mm> <out.png> [cx cy 반폭]: 평면 투영 영상, 상자를 주면 주기(자판 19.05 mm)
            let rec = crate::home(&args[1]);
            let idx: usize = args[2].parse().unwrap();
            let h: f64 = args[3].parse::<f64>().unwrap() / 1000.0;
            let it = source::load(&rec, kin::CAM_LAG_S).unwrap().remove(idx);
            let (rgb, w, hh0) = pipe::decode(&std::fs::read(&it.jpg).unwrap()).unwrap();
            let q = kin::rec_to_rad(&it.state);
            let s = &Shot { intr: robot.intrinsics(w, hh0), rgb, w, h: hh0, cam: robot.camera(&q), grip_q: q[5], q };
            let (pts, _, _) = plane_proj(s, h, 0.0005);
            let (img, w, hh) = ortho(&pts, -0.15, -0.45, 0.6, 0.45, 0.0005);
            let _ = std::fs::write(crate::home(&args[4]), common::img::png_rgb(w as u32, hh as u32, &img));
            if args.len() >= 8 {
                let f = |i: usize| args[i].parse::<f64>().unwrap();
                println!("{:?}", pitch(&pts, f(5), f(6), f(7)));
            }
        }
        Some("gripcal") => {
            // mapeval gripcal <out.json> <간격> <k|nok> <기록…>: 집게 윤곽 + 스테레오 보정
            let out = crate::home(&args[1]);
            let every: usize = args[2].parse().unwrap();
            let with_k = args[3] == "k";
            let recs: Vec<_> = args[4..].iter().map(|p| crate::home(p)).collect();
            let sh = shots(&robot, &recs, kin::CAM_LAG_S, every);
            println!("{}", gripcal(&robot, &sh, &out, with_k));
        }
        Some("campose") => {
            // mapeval campose <ticks 6 개>: 카메라 위치 · 앞 방향 · 책상 판정
            let t: Vec<f64> = args[1].split(',').map(|x| x.parse().unwrap()).collect();
            let q = kin::ticks_to_rad(&t);
            let c = robot.camera(&q);
            let fwd = kin::scale(kin::col(&c.r, 2), -1.0);
            println!("cam p {:?} fwd {:?} fwd_z(<-0.34 이면 책상 봄) {:.3}", c.p.map(|x| (x * 1000.0).round()), fwd.map(|x| (x * 1000.0).round() / 1000.0), -c.r[2][2]);
        }
        Some("slambuild") => {
            // mapeval slambuild <out> <기록…>
            let out = crate::home(&args[1]);
            let recs: Vec<_> = args[2..].iter().map(|p| crate::home(p)).collect();
            println!("{}", slambuild(&robot, &recs, &out));
        }
        Some("tall") => {
            // mapeval tall <ply> <높이 문턱 m>
            let pts = read_ply(&crate::home(&args[1]));
            println!("{}", tall(&pts, args[2].parse().unwrap()));
        }
        Some("stereounit") => {
            let recs: Vec<_> = args[1..].iter().map(|p| crate::home(p)).collect();
            let sh = shots(&robot, &recs, kin::CAM_LAG_S, 1);
            println!("{}", stereounit(&sh));
        }
        Some("orthoh") => {
            // mapeval orthoh <ply> <out.png> <x0> <y0> <x1> <y1>: 위에서 본 높이 영상(1 mm, 칸마다 가장 높은 점: 책상 위 0 → 검정, 5 → 파랑, 20 → 초록, 40 mm → 빨강)
            let pts = read_ply(&crate::home(&args[1]));
            let v: Vec<f64> = args[3..7].iter().map(|s| s.parse().unwrap()).collect();
            let (w, h) = (((v[2] - v[0]) / 0.001) as usize, ((v[3] - v[1]) / 0.001) as usize);
            let mut top = vec![f32::MIN; w * h];
            for (p, _) in &pts {
                let (cx, cy) = (((p[0] as f64 - v[0]) / 0.001) as isize, ((v[3] - p[1] as f64) / 0.001) as isize);
                if cx >= 0 && cy >= 0 && (cx as usize) < w && (cy as usize) < h {
                    let t = &mut top[cy as usize * w + cx as usize];
                    *t = t.max(p[2] - kin::DESK_Z as f32);
                }
            }
            let mut img = vec![40u8; w * h * 3];
            for i in 0..w * h {
                if top[i] == f32::MIN {
                    continue;
                }
                let mm = (top[i] * 1000.0).clamp(0.0, 40.0);
                let c = if mm < 5.0 { [0, 0, (mm * 30.0) as u8] } else if mm < 20.0 { [0, ((mm - 5.0) * 17.0) as u8, (255.0 - (mm - 5.0) * 17.0) as u8] } else { [((mm - 20.0) * 12.7) as u8, (255.0 - (mm - 20.0) * 12.7) as u8, 0] };
                img[i * 3..i * 3 + 3].copy_from_slice(&c);
            }
            let _ = std::fs::write(crate::home(&args[2]), common::img::png_rgb(w as u32, h as u32, &img));
        }
        Some("planpts") => {
            // mapeval planpts <scene_points.ply>: 저장된 지도를 읽어 계획기 격자 점 수(서버 재시작 직후와 같은 상태)
            let mut m = crate::pointmap::HeightMap::default();
            let n = m.load_ply(&crate::home(&args[1]));
            let pp = m.plan_points(&[]);
            // 손 닿는 영역(x 0.08–0.28, y −0.14–0.06) 안 격자 점과 높이
            let mut hin: Vec<f64> = pp.iter().filter(|p| (0.08..0.28).contains(&(p[0] as f64)) && (-0.14..0.06).contains(&(p[1] as f64))).map(|p| (p[2] as f64 - kin::DESK_Z) * 1000.0).collect();
            hin.sort_by(|a, b| a.total_cmp(b));
            println!("{}", serde_json::json!({"loaded": n, "plan_points": pp.len(), "reach_area_points": hin.len(), "reach_h_mm_p10_p50_p90": [hin.get(hin.len() / 10), hin.get(hin.len() / 2), hin.get(hin.len() * 9 / 10)]}));
            if let Some(o) = args.get(2) {
                let _ = std::fs::write(crate::home(o), crate::pointmap::ply_n(&pp.iter().map(|p| (*p, [0.0, 0.0, 1.0], [255u8, 80, 80])).collect::<Vec<_>>()));
            }
        }
        Some("px2desk") => {
            // mapeval px2desk <관절 5 rad, 쉼표> <u> <v> <높이 mm>: 화소 광선 ∩ 책상 위 높이 평면(mm)
            let q5: Vec<f64> = args[1].split(',').map(|x| x.parse().unwrap()).collect();
            let q = [q5[0], q5[1], q5[2], q5[3], q5[4], 0.0];
            let (u, v, hmm): (f64, f64, f64) = (args[2].parse().unwrap(), args[3].parse().unwrap(), args[4].parse().unwrap());
            let cam = robot.camera(&q);
            let intr = robot.intrinsics(640, 480);
            let p = kin::DepthSource::point(&kin::DeskPlane { desk_z: kin::DESK_Z }, &cam, &intr, u, v, hmm / 1000.0);
            println!("{:?}", p.map(|p| p.map(|x| (x * 10000.0).round() / 10.0)));
        }
        Some("trials") => {
            // mapeval trials <trials.jsonl…>: 실팔 잡기 기록의 자리 오차(두 턱 가운데 기준)
            let files: Vec<_> = args[1..].iter().map(|p| crate::home(p)).collect();
            println!("{}", trials(&files, &robot));
        }
        Some("tcp") => {
            // mapeval tcp <관절 5 개 rad, 쉼표>: PAM 운동학의 집게 TCP 위치(mm) · 카메라 위치 · 광축
            let q5: Vec<f64> = args[1].split(',').map(|x| x.parse().unwrap()).collect();
            let q = [q5[0], q5[1], q5[2], q5[3], q5[4], 0.0];
            let t = robot.tcp(&q);
            let c = robot.camera(&q);
            println!("tcp_mm {:?} cam_mm {:?} fwd {:?}", t.p.map(|x| (x * 10000.0).round() / 10.0), c.p.map(|x| (x * 10000.0).round() / 10.0), kin::scale(kin::col(&c.r, 2), -1.0).map(|x| (x * 1000.0).round() / 1000.0));
        }
        Some("foot") => {
            let pts = read_ply(&crate::home(&args[1]));
            let (x, y): (f64, f64) = (args[2].parse().unwrap(), args[3].parse().unwrap());
            let r = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0.05);
            println!("{}", foot(&pts, x, y, r));
        }
        Some("livebuild") => {
            // mapeval livebuild <출력> <녹화> [간격]
            let every = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(2);
            println!("{}", livebuild(&robot, &crate::home(&args[2]), &crate::home(&args[1]), every));
        }
        Some("stdump") => {
            let recs: Vec<_> = args[2..].iter().map(|p| crate::home(p)).collect();
            stdump(&robot, &recs, &crate::home(&args[1]));
        }
        Some("stfit") => {
            let recs: Vec<_> = args[1..].iter().map(|p| crate::home(p)).collect();
            stfit(&robot, &recs);
        }
        Some("gripcost") => {
            // mapeval gripcost <간격> <기록…>: 지금 보정(PAM_CALIB)의 집게 윤곽 에지 거리 px
            let every: usize = args[1].parse().unwrap();
            let recs: Vec<_> = args[2..].iter().map(|p| crate::home(p)).collect();
            let sh = shots(&robot, &recs, kin::CAM_LAG_S, every);
            let sm = kin::SelfMask::new(&robot, &crate::home("~/skillarm/models/so101/assets"), &["gripper", "moving_jaw_so101_v1"], 2).unwrap();
            let d: Vec<Vec<f32>> = sh.iter().map(|s| edge_dist(&s.rgb, s.w, s.h)).collect();
            println!("{}", serde_json::json!({"frames": sh.len(), "grip_chamfer_px": grip_chamfer(&robot, &sm, &sh, &d)}));
        }
        _ => panic!("mapeval mapstat <ply…> | stereo <기록…> | overlay <기록> <번호> <ply> <out.png>"),
    }
}

/// 손목 카메라 외부 파라미터(집게 틀 회전 3 · 위치 3) + 관절 오프셋(어깨 들기 · 팔꿈치 · 손목 굽힘 · 손목 돌림 4)을
/// 여러 자세 스테레오 맞춤(화소마다 가장 잘 맞는 높이의 NCC 평균)이 가장 커지게 패턴 탐색으로 맞춘다.
/// 어깨 돌림(받침 둘레 회전)은 지도 전체를 돌릴 뿐 시점 사이 일치에 나타나지 않아 맞추지 않는다.
pub fn apply_params(r0: &kin::Robot, p: &[f64; 10]) -> kin::Robot {
    let mut r = r0.clone();
    let rv = [p[0], p[1], p[2]];
    let ang = kin::norm(rv);
    if ang > 1e-12 {
        r.cam.rot = kin::mm(&kin::axis_angle(kin::scale(rv, 1.0 / ang), ang), &r0.cam.rot);
    }
    r.cam.pos = kin::add(r0.cam.pos, [p[3], p[4], p[5]]);
    for k in 0..4 {
        r.joint_offset[k + 1] = r0.joint_offset[k + 1] + p[6 + k];
    }
    r
}
pub fn selfcal(r0: &kin::Robot, shots: &[Shot], out: &Path) -> serde_json::Value {
    let mut keys: Vec<mvs::Key> = shots.iter().map(|s| mvs::Key::new(&s.rgb, s.w, s.h, s.cam, s.intr)).collect();
    let base = keys.as_ptr() as usize;
    let sz = std::mem::size_of::<mvs::Key>();
    let nbi: Vec<Vec<usize>> = keys.iter().map(|k| mvs::pick_neighbors(k, &keys).iter().map(|q| (*q as *const mvs::Key as usize - base) / sz).collect()).collect();
    let excl = pipe::Excl::new(r0, &crate::home("~/skillarm/models/so101/assets"));
    let masks: Vec<pipe::ExclNow> = shots.iter().map(|s| excl.now(r0, s.grip_q, &s.intr)).collect();
    let nth = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(16);
    let eval = |p: &[f64; 10], keys: &mut Vec<mvs::Key>| -> (f64, usize) {
        let r = apply_params(r0, p);
        for (k, s) in keys.iter_mut().zip(shots) {
            k.cam = r.camera(&s.q);
        }
        let keys = &*keys;
        let parts: Vec<(f64, usize)> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..nth)
                .map(|t| {
                    let (nbi, masks) = (&nbi, &masks);
                    sc.spawn(move || {
                        let (mut s, mut n) = (0f64, 0usize);
                        for i in (t..keys.len()).step_by(nth) {
                            let nb: Vec<&mvs::Key> = nbi[i].iter().map(|j| &keys[*j]).collect();
                            let skip = |u: usize, v: usize| masks[i].contains(u as f64, v as f64);
                            mvs::sweep_each(&keys[i], &nb, 3, &skip, &mut |_, _, best, _, _, _| {
                                s += best as f64;
                                n += 1;
                            });
                        }
                        (s, n)
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let (s, n) = parts.iter().fold((0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        (s / n.max(1) as f64, n)
    };
    let mut p = [0f64; 10];
    let (mut best, n0) = eval(&p, &mut keys);
    let start = best;
    eprintln!("selfcal start: mean NCC {best:.4} ({n0} px)");
    let mut step = [0.01, 0.01, 0.01, 0.002, 0.002, 0.002, 0.01, 0.01, 0.01, 0.01];
    // PAM_SELFCAL_JOINTS_ONLY: 카메라 외부 파라미터는 그대로(집게 윤곽이 사진과 맞는 MJCF 값), 관절 오프셋 4 개만
    if std::env::var("PAM_SELFCAL_JOINTS_ONLY").is_ok() {
        for s in step.iter_mut().take(6) {
            *s = 0.0;
        }
    }
    let mut n = n0;
    for round in 0..8 {
        let mut improved = false;
        for k in (0..10).filter(|&k| step[k] > 0.0) {
            for sgn in [1.0, -1.0] {
                let mut q = p;
                q[k] += sgn * step[k];
                let (s, nn) = eval(&q, &mut keys);
                // 겹친 화소가 많이 줄어든 쪽(겹침을 줄여 점수를 올림)은 받지 않음
                if s > best + 1e-4 && nn as f64 > 0.8 * n0 as f64 {
                    best = s;
                    n = nn;
                    p = q;
                    improved = true;
                    // 같은 방향으로 더 가 봄
                    loop {
                        let mut q2 = p;
                        q2[k] += sgn * step[k];
                        let (s2, n2) = eval(&q2, &mut keys);
                        if s2 > best + 1e-4 && n2 as f64 > 0.8 * n0 as f64 {
                            best = s2;
                            n = n2;
                            p = q2;
                        } else {
                            break;
                        }
                    }
                    break;
                }
            }
        }
        eprintln!("selfcal round {round}: mean NCC {best:.4} p {:?}", p.map(|x| (x * 1e4).round() / 1e4));
        if !improved {
            for s in step.iter_mut() {
                *s *= 0.5;
            }
        }
    }
    let r = apply_params(r0, &p);
    let c = &r.cam;
    let mut j = serde_json::json!({
        "joint_offset_rad": r.joint_offset,
        "cam_pos": c.pos,
        "cam_xyaxes": [c.rot[0][0], c.rot[1][0], c.rot[2][0], c.rot[0][1], c.rot[1][1], c.rot[2][1]],
        "selfcal": {"mean_ncc_before": start, "mean_ncc_after": best, "pixels": n, "frames": shots.len(),
                    "cam_rot_delta_deg": kin::norm([p[0], p[1], p[2]]).to_degrees(), "cam_pos_delta_mm": [p[3] * 1e3, p[4] * 1e3, p[5] * 1e3],
                    "joint_offset_deg_lift_elbow_wflex_wroll": [p[6].to_degrees(), p[7].to_degrees(), p[8].to_degrees(), p[9].to_degrees()]},
    });
    if let Some(k) = &r0.cam_k {
        j["K"] = serde_json::json!([[k.fx, 0.0, k.cx], [0.0, k.fy, k.cy], [0.0, 0.0, 1.0]]);
        j["dist"] = serde_json::json!(k.dist);
    }
    let _ = std::fs::write(out, serde_json::to_vec_pretty(&j).unwrap());
    j
}

/// 키프레임 하나를 다시 읽는 데 필요한 것
struct KfSrc {
    jpg: std::path::PathBuf,
    q: [f64; 6],
}

fn kf_depth(robot: &kin::Robot, da3: &crate::depth::Da3File, excl: &pipe::Excl, jpg: &Path, q: &[f64; 6]) -> Option<(Vec<u8>, usize, usize, kin::Pose, kin::Intr, Vec<f32>, pipe::ExclNow)> {
    let (rgb, w, h) = pipe::decode(&std::fs::read(jpg).ok()?).ok()?;
    let cam = robot.camera(q);
    let intr = robot.intrinsics(w, h);
    let ex = excl.now_q(robot, q, &intr);
    let (raw, ow, oh) = da3.get(jpg)?;
    let desk = |u: usize, v: usize| !ex.contains(u as f64, v as f64);
    let al = crate::depth::align(&raw, ow, oh, crate::depth::Kind::Depth, &cam, &intr, &desk, None, Some(1.0))?;
    if al.fit_absrel >= 0.06 {
        return None;
    }
    Some((rgb, w, h, cam, intr, al.z, ex))
}

/// 자세 진단 + FK 사전 그래프: 키프레임 사이 시각 정합과 FK 상대 자세의 차(mm, °)를 짝 종류 · 관절 차별로, 그래프 전/후,
/// 그 자세로 다시 쌓은 지도의 여러 시점 일치(지지/반대)
pub fn slamdiag(robot: &kin::Robot, recs: &[std::path::PathBuf], out: &Path) -> serde_json::Value {
    use crate::fkslam as fs;
    let da3 = crate::depth::Da3File::open(&crate::home("~/skillarm/vla/data/osd_real/teach/da3.dl")).unwrap();
    let excl = pipe::Excl::new(robot, &crate::home("~/skillarm/models/so101/assets"));
    let prm = fs::params();
    let ext = slam::features::Extractor::new(&prm);
    let reg = slam::register::RegistrationVis::new(&prm);
    let mut kfs: Vec<fs::Kf> = vec![];
    let mut srcs: Vec<KfSrc> = vec![];
    let t0 = std::time::Instant::now();
    for r in recs {
        let lag: f64 = std::env::var("PAM_LAG").ok().and_then(|s| s.parse().ok()).unwrap_or(kin::CAM_LAG_S);
        let items = source::load(r, lag).unwrap_or_else(|e| panic!("{e}"));
        for it in &items {
            if it.speed > 0.6 {
                continue;
            }
            let q = kin::rec_to_rad(&it.state);
            let cam = robot.camera(&q);
            if -cam.r[2][2] > -0.34 || cam.p[2] - kin::DESK_Z < 0.06 {
                continue;
            }
            let fk = fs::optical(&cam);
            if let Some(l) = kfs.last() {
                let (dmm, ddeg) = fs::diff(&l.fk, &fk);
                if dmm < 20.0 && ddeg < 5.0 {
                    continue;
                }
            }
            let Some((rgb, w, h, _cam, intr, z, ex)) = kf_depth(robot, &da3, &excl, &it.jpg, &q) else { continue };
            let feats = fs::features(&ext, &rgb, w, h, &z, &intr, &|u, v| ex.contains(u as f64, v as f64));
            kfs.push(fs::Kf { id: kfs.len() as i32, fk, feats, cam: fs::camera(&intr), q, t: it.t, src: format!("{}", it.jpg.parent().map(|p| p.display().to_string()).unwrap_or_default()) });
            srcs.push(KfSrc { jpg: it.jpg.clone(), q });
        }
    }
    let t_feat = t0.elapsed().as_secs_f64();
    // 짝: 바로 앞 키프레임 + 시간이 3 초 넘게 떨어진 겹치는 키프레임 셋(가까운 순)
    let t1 = std::time::Instant::now();
    let mut pairs = vec![];
    for j in 1..kfs.len() {
        let mut cand: Vec<(usize, f64)> = (0..j - 1)
            .filter(|&i| (kfs[j].t - kfs[i].t).abs() > 3.0 && fs::overlaps(&kfs[i], &kfs[j]))
            .map(|i| (i, (kfs[i].fk.translation.vector - kfs[j].fk.translation.vector).norm()))
            .collect();
        cand.sort_by(|a, b| a.1.total_cmp(&b.1));
        if fs::overlaps(&kfs[j - 1], &kfs[j]) {
            pairs.push((j - 1, j));
        }
        for (i, _) in cand.into_iter().take(3) {
            pairs.push((i, j));
        }
    }
    let nth = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(16);
    let links: Vec<Option<fs::VisLink>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..nth)
            .map(|t| {
                let (pairs, kfs, reg) = (&pairs, &kfs, &reg);
                sc.spawn(move || {
                    (t..pairs.len())
                        .step_by(nth)
                        .map(|k| {
                            let (i, j) = pairs[k];
                            fs::register(reg, &kfs[i], &kfs[j]).map(|(rel, inl)| {
                                let fkrel = kfs[i].fk.inverse() * kfs[j].fk;
                                let (d_mm, d_deg) = fs::diff(&fkrel, &rel);
                                (k, fs::VisLink { i, j, rel, inliers: inl, d_mm, d_deg })
                            })
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let mut all: Vec<Option<(usize, fs::VisLink)>> = hs.into_iter().flat_map(|h| h.join().unwrap()).collect();
        all.sort_by_key(|x| x.as_ref().map(|y| y.0).unwrap_or(usize::MAX));
        all.into_iter().map(|x| x.map(|y| y.1)).collect()
    });
    let links: Vec<fs::VisLink> = links.into_iter().flatten().collect();
    let t_reg = t1.elapsed().as_secs_f64();
    // 표: 짝 종류 · 관절 차 구간별 FK ↔ 시각 차
    let row = |name: &str, sel: &dyn Fn(&fs::VisLink) -> bool| -> serde_json::Value {
        let mut dm: Vec<f64> = links.iter().filter(|l| sel(l)).map(|l| l.d_mm).collect();
        let mut dd: Vec<f64> = links.iter().filter(|l| sel(l)).map(|l| l.d_deg).collect();
        let n = dm.len();
        dm.sort_by(|a, b| a.total_cmp(b));
        dd.sort_by(|a, b| a.total_cmp(b));
        let q = |v: &Vec<f64>, f: f64| if v.is_empty() { f64::NAN } else { v[((v.len() - 1) as f64 * f) as usize] };
        serde_json::json!({"group": name, "n": n, "mm_p50": q(&dm, 0.5), "mm_p90": q(&dm, 0.9), "deg_p50": q(&dd, 0.5), "deg_p90": q(&dd, 0.9)})
    };
    let same_src = |l: &fs::VisLink| kfs[l.i].src == kfs[l.j].src;
    let dq = |l: &fs::VisLink, k: usize| (kfs[l.i].q[k] - kfs[l.j].q[k]).abs();
    let table = vec![
        row("all", &|_| true),
        row("consecutive keyframes", &|l| l.j == l.i + 1 && same_src(l)),
        row("revisit, same recording", &|l| l.j != l.i + 1 && same_src(l)),
        row("revisit, other recording", &|l| !same_src(l)),
        row("|Δpan| < 0.05 rad", &|l| dq(l, 0) < 0.05),
        row("|Δpan| 0.05–0.2", &|l| (0.05..0.2).contains(&dq(l, 0))),
        row("|Δpan| > 0.2", &|l| dq(l, 0) >= 0.2),
        row("|Δlift| > 0.2", &|l| dq(l, 1) >= 0.2),
        row("|Δwrist roll| < 0.1", &|l| dq(l, 4) < 0.1),
        row("|Δwrist roll| > 0.3", &|l| dq(l, 4) >= 0.3),
    ];
    // 그래프: 2 cm · 3° 안의 시각 링크만
    let good: Vec<fs::VisLink> = links.iter().filter(|l| l.d_mm < 20.0 && l.d_deg < 3.0).map(|l| fs::VisLink { i: l.i, j: l.j, rel: l.rel, inliers: l.inliers, d_mm: l.d_mm, d_deg: l.d_deg }).collect();
    let t2 = std::time::Instant::now();
    let opt = fs::optimize(&kfs, &good, (0.01, 1.5), (0.003, 0.5));
    let t_opt = t2.elapsed().as_secs_f64();
    let resid = |poses: &[fs::Pose]| -> (f64, f64) {
        let mut a: Vec<f64> = good.iter().map(|l| fs::diff(&(poses[l.i].inverse() * poses[l.j]), &l.rel).0).collect();
        let mut b: Vec<f64> = good.iter().map(|l| fs::diff(&(poses[l.i].inverse() * poses[l.j]), &l.rel).1).collect();
        (med(&mut a), med(&mut b))
    };
    let fkp: Vec<fs::Pose> = kfs.iter().map(|k| k.fk).collect();
    let (b_mm, b_deg) = resid(&fkp);
    let (a_mm, a_deg) = resid(&opt);
    let corr_mm: Vec<f64> = kfs.iter().zip(&opt).map(|(k, o)| fs::diff(&k.fk, o).0).collect();
    let corr_deg: Vec<f64> = kfs.iter().zip(&opt).map(|(k, o)| fs::diff(&k.fk, o).1).collect();
    // 지도 다시 쌓기: FK 자세 · 최적 자세
    let mut maps = vec![];
    for (name, poses) in [("fk", &fkp), ("graph", &opt)] {
        let mut m = crate::pointmap::HeightMap::default();
        let (mut agree, mut conflict) = (0usize, 0usize);
        for (k, s) in srcs.iter().enumerate() {
            let Some((rgb, w, h, _c, intr, z, ex)) = kf_depth(robot, &da3, &excl, &s.jpg, &s.q) else { continue };
            let cam = fs::from_optical(&poses[k]);
            let skip = |u: usize, v: usize| ex.contains(u as f64, v as f64);
            m.integrate(&crate::pointmap::MapFrame { rgb: &rgb, w, h, cam, intr, z: Some(&z), conf: None, skip: &skip, obj: None });
            agree += m.last.agree;
            conflict += m.last.conflict;
        }
        let ply = out.with_file_name(format!("{}_{name}.ply", out.file_stem().unwrap().to_string_lossy()));
        let _ = std::fs::write(&ply, m.ply());
        let pts = read_ply(&ply);
        maps.push(serde_json::json!({"poses": name, "agree": agree, "conflict": conflict, "conflict_rate": conflict as f64 / (agree + conflict).max(1) as f64, "ply": ply, "zstat": zstat(&pts)}));
    }
    let j = serde_json::json!({
        "keyframes": kfs.len(), "pairs_tried": pairs.len(), "links_registered": links.len(), "links_used": good.len(),
        "table_fk_vs_visual": table,
        "graph": {"residual_before_mm_deg": [b_mm, b_deg], "residual_after_mm_deg": [a_mm, a_deg],
                  "correction_mm_p50": med(&mut corr_mm.clone()), "correction_mm_max": corr_mm.iter().cloned().fold(0.0, f64::max),
                  "correction_deg_p50": med(&mut corr_deg.clone()), "correction_deg_max": corr_deg.iter().cloned().fold(0.0, f64::max)},
        "maps": maps,
        "time_s": {"features": t_feat, "register": t_reg, "optimize": t_opt},
    });
    let _ = std::fs::write(out, serde_json::to_vec_pretty(&j).unwrap());
    j
}

/// 모델 없이 지도만 다시 쌓기(GPU 안 씀): 기록 → FK 자세 + 미리 계산한 깊이 파일(`PAM_DA3FILE`) → 점 지도 · 표면 지도 →
/// `<out>`(view.json · scene/ · mesh/, `pam view` 로 봄). 카메라 지연 `PAM_LAG`(기본 0.23 s), 팔 빠름(> 0.6 rad/s) 장면은 건너뜀
pub fn rebuild(robot: &kin::Robot, recs: &[std::path::PathBuf], out: &Path) -> serde_json::Value {
    // PAM_REBUILD_DA3MV=K 면 파일 대신 실시간 여러 시점 깊이(DA3-LARGE, GPU)
    let mut mv = std::env::var("PAM_REBUILD_DA3MV").ok().and_then(|s| s.parse::<usize>().ok()).map(|k| crate::depth::Da3MvLive::open(&crate::home("~/pam/models/da3/DA3-LARGE"), k, 2048).unwrap_or_else(|e| panic!("da3mv: {e}")));
    let mut mv_ms = vec![];
    let mut fk_keys: std::collections::VecDeque<crate::mvs::Key> = Default::default();
    let mut fk_log: Vec<(f64, usize)> = vec![];
    let mut last_ab: Option<(f64, f64)> = None;
    let f = std::env::var("PAM_DA3FILE").unwrap_or_else(|_| "~/skillarm/vla/data/osd_real/teach/da3.dl".into());
    // 실시간 깊이(PAM_REBUILD_DA3MV)면 깊이 파일은 없어도 됨
    let da3 = match crate::depth::Da3File::open(&crate::home(&f)) {
        Ok(d) => d,
        Err(_) if mv.is_some() => crate::depth::Da3File::empty(),
        Err(e) => panic!("{e}"),
    };
    let excl = pipe::Excl::new(robot, &crate::home("~/skillarm/models/so101/assets"));
    let lag: f64 = std::env::var("PAM_LAG").ok().and_then(|s| s.parse().ok()).unwrap_or(kin::CAM_LAG_S);
    let _ = std::fs::create_dir_all(out);
    let mut m = crate::pointmap::HeightMap::default();
    let (mut n, mut ms) = (0usize, vec![]);
    let (mut agree, mut conflict) = (0usize, 0usize);
    // 빼고 쌓기(PAM_REBUILD_HALF=odd|even): 정지 구간(속도 < 0.01)마다 번호를 매겨 홀수 · 짝수 구간 장면만 넣음(사이 움직이는 장면은 다음 정지 구간 몫).
    // 지도가 보지 않은 나머지 절반 사진과 `mapeval overlay` 로 견주면 자기 장면이 자기 화면을 덮는 효과 없이 여러 시점 일치를 본다
    let half = std::env::var("PAM_REBUILD_HALF").ok().map(|v| if v == "odd" { 1usize } else { 0 });
    for r in recs {
        let (mut stop_id, mut still) = (0usize, false);
        for it in source::load(r, lag).unwrap_or_else(|e| panic!("{e}")) {
            let s = it.speed < 0.01;
            if s && !still {
                stop_id += 1;
            }
            still = s;
            if half.is_some_and(|h| stop_id % 2 != h) {
                continue;
            }
            if it.speed > 0.6 {
                continue;
            }
            let q = kin::rec_to_rad(&it.state);
            let cam = robot.camera(&q);
            if cam.p[2] - kin::DESK_Z < 0.06 {
                continue;
            }
            let got = match mv.as_mut() {
                None => kf_depth(robot, &da3, &excl, &it.jpg, &q).inspect(|g| {
                    // 책상이 보이는 장면: 선형 맞춤 a · b 를 기억(책상 안 보이는 장면에 씀)
                    if let Some((raw, ow, oh)) = da3.get(&it.jpg) {
                        let desk = |u: usize, v: usize| !g.6.contains(u as f64, v as f64);
                        if let Some(a) = crate::depth::align(&raw, ow, oh, crate::depth::Kind::Depth, &g.3, &g.4, &desk, None, None) {
                            last_ab = Some(a.ab);
                        }
                    }
                }).or_else(|| {
                    // 책상이 안 보이는 장면(앞 · 옆): 마지막 a · b
                    let ab = last_ab?;
                    let (rgb, w, h) = pipe::decode(&std::fs::read(&it.jpg).ok()?).ok()?;
                    let cam = robot.camera(&q);
                    let intr = robot.intrinsics(w, h);
                    let ex = excl.now_q(robot, &q, &intr);
                    let (raw, ow, oh) = da3.get(&it.jpg)?;
                    let z = crate::depth::apply_fit(&raw, ow, oh, crate::depth::Kind::Depth, w, h, ab).z;
                    Some((rgb, w, h, cam, intr, z, ex))
                }),
                Some(mv) => (|| {
                    let (rgb, w, h) = pipe::decode(&std::fs::read(&it.jpg).ok()?).ok()?;
                    let cam = robot.camera(&q);
                    let intr = robot.intrinsics(w, h);
                    let ex = excl.now_q(robot, &q, &intr);
                    let (mut raw, _, _) = mv.run(&rgb, w, h, &cam, &intr).ok()?;
                    mv_ms.push(mv.last_ms);
                    // 실시간과 같게: (선택) FK 기선 배율 고정 → 책상 맞춤(안 되면 미터 그대로)
                    if std::env::var("PAM_FKSCALE").is_ok() {
                        let (s, n) = crate::depth::fk_scale_fix(&mut fk_keys, &rgb, w, h, &cam, &intr, &mut raw);
                        fk_log.push((s, n));
                    }
                    let desk = |u: usize, v: usize| !ex.contains(u as f64, v as f64);
                    let z = crate::depth::align_metric(&raw, w, h, &cam, &intr, &desk);
                    Some((rgb, w, h, cam, intr, z, ex))
                })(),
            };
            let Some((rgb, w, h, cam, intr, mut z, ex)) = got else { continue };
            if mv.is_none() && std::env::var("PAM_FKSCALE").is_ok() {
                let (s, nn) = crate::depth::fk_scale_fix(&mut fk_keys, &rgb, w, h, &cam, &intr, &mut z);
                fk_log.push((s, nn));
            }
            let t0 = std::time::Instant::now();
            let skip = |u: usize, v: usize| ex.contains(u as f64, v as f64);
            m.integrate(&crate::pointmap::MapFrame { rgb: &rgb, w, h, cam, intr, z: Some(&z), conf: None, skip: &skip, obj: None });
            ms.push(t0.elapsed().as_secs_f64() * 1e3);
            agree += m.last.agree;
            conflict += m.last.conflict;
            n += 1;
            if n % 10 == 0 {
                let _ = m.flush(out);
            }
        }
    }
    let _ = m.flush(out);
    let _ = m.flush_mesh(out);
    let v = serde_json::json!({"stamp": 0, "pose": [0.0, 0.0, 0.0], "grid": null, "objects": [], "rooms": [], "doors": [], "graph": {"edges": [], "nodes": []}, "robot": "so101",
        "scene_points": {"voxel": crate::pointmap::CELL, "n": m.len(), "octree": m.octree_json(), "surface": m.tsdf.json()}});
    let _ = std::fs::write(out.join("view.json"), serde_json::to_vec(&v).unwrap());
    let _ = std::fs::write(out.join("scene_points.ply"), m.ply());
    let pts = read_ply(&out.join("scene_points.ply"));
    let mut s = ms.clone();
    s.sort_by(|a, b| a.total_cmp(b));
    let q = |f: f64| if s.is_empty() { f64::NAN } else { s[((s.len() - 1) as f64 * f) as usize] };
    let mut mvs_ = mv_ms.clone();
    let fk_ok = fk_log.iter().filter(|x| x.0.is_finite()).count();
    let mut fks: Vec<f64> = fk_log.iter().filter(|x| x.0.is_finite()).map(|x| x.0).collect();
    serde_json::json!({"frames": n, "fk_scale_ok": fk_ok, "fk_scale_tried": fk_log.len(), "fk_scale_p50": med(&mut fks), "da3mv_ms_p50": med(&mut mvs_), "map_ms_p50": q(0.5), "map_ms_p95": q(0.95), "conflict_rate": conflict as f64 / (agree + conflict).max(1) as f64, "zstat": zstat(&pts), "last": m.last})
}

/// 지우개 높이 · 크기(에피소드마다 집기 전 장면만으로 지도 → 정답 자리 지우개 72 × 27 × 12 mm): 깊이만 / 깊이 + FK 기선 스테레오.
/// 높이 = 지우개 자리(가장자리 5 mm 안쪽) 점 높이 p80, 크기 = 정답 자리 ±6 cm 창에서 책상 위 5 mm 넘는 점의 긴 · 짧은 축 p2–p98 폭
pub fn eraser(robot: &kin::Robot, eps: &[std::path::PathBuf], stereo: bool, bmin: f64) -> serde_json::Value {
    let only_stereo = std::env::var("PAM_STEREO_ONLY").is_ok();
    let f = std::env::var("PAM_DA3FILE").unwrap_or_else(|_| "~/skillarm/vla/data/osd_real/teach/da3.dl".into());
    let da3 = crate::depth::Da3File::open(&crate::home(&f)).unwrap();
    let excl = pipe::Excl::new(robot, &crate::home("~/skillarm/models/so101/assets"));
    let lag: f64 = std::env::var("PAM_LAG").ok().and_then(|s| s.parse().ok()).unwrap_or(kin::CAM_LAG_S);
    let (mut hs, mut ls, mut ws, mut st_pts) = (vec![], vec![], vec![], 0usize);
    let mut cerr: Vec<(f64, f64, f64, f64, f64)> = vec![];
    let mut tops: Vec<f64> = vec![];
    let ctr_r: f64 = std::env::var("PAM_CTR_R").ok().and_then(|s| s.parse().ok()).unwrap_or(0.05);
    for e in eps {
        let items = source::load(e, lag).unwrap_or_else(|x| panic!("{x}"));
        let Some((_, ctr, short, _)) = items.iter().find_map(|i| i.gt) else { continue };
        let mut m = crate::pointmap::HeightMap::default();
        let mut keys: Vec<mvs::Key> = vec![];
        for it in &items {
            if it.gt.is_none_or(|g| g.3 > 1) || it.speed > 0.6 {
                continue;
            }
            let q = kin::rec_to_rad(&it.state);
            let Some((rgb, w, h, cam, intr, z, ex)) = kf_depth(robot, &da3, &excl, &it.jpg, &q) else { continue };
            let skip = |u: usize, v: usize| ex.contains(u as f64, v as f64);
            if !only_stereo {
                m.integrate(&crate::pointmap::MapFrame { rgb: &rgb, w, h, cam, intr, z: Some(&z), conf: None, skip: &skip, obj: None });
            }
            if stereo && keys.last().is_none_or(|k| kin::norm(kin::sub(k.cam.p, cam.p)) > 0.01) {
                let key = mvs::Key::new(&rgb, w, h, cam, intr);
                let nb = mvs::pick_wide(&key, &keys, bmin, 0.15);
                let pts = mvs::sweep(&key, &nb, 1, &skip);
                st_pts += pts.len();
                m.add_points(&pts);
                keys.push(key);
            }
        }
        // 지도 윗면 높이(HeightMap::top_height, 정답 상자 72 × 27 mm 외곽선)
        {
            let lg = [-short[1], short[0]];
            let corner = |a: f64, b: f64| [ctr[0] + a * lg[0] + b * short[0], ctr[1] + a * lg[1] + b * short[1]];
            let hull = [corner(-0.036, -0.0135), corner(0.036, -0.0135), corner(0.036, 0.0135), corner(-0.036, 0.0135)];
            if let Some(t) = m.top_height(&hull, 20) {
                tops.push(t * 1000.0);
            }
        }
        let tmp = std::env::temp_dir().join(format!("pam_eraser_{}.ply", std::process::id()));
        let _ = std::fs::write(&tmp, m.ply());
        let pts = read_ply(&tmp);
        let _ = std::fs::remove_file(&tmp);
        let long = [-short[1], short[0]];
        let loc = |p: &[f32; 3]| {
            let d = [p[0] as f64 - ctr[0], p[1] as f64 - ctr[1]];
            (d[0] * long[0] + d[1] * long[1], d[0] * short[0] + d[1] * short[1], p[2] as f64 - kin::DESK_Z)
        };
        let mut inner: Vec<f64> = pts.iter().map(|(p, _)| loc(p)).filter(|(a, b, _)| a.abs() < 0.031 && b.abs() < 0.0085).map(|x| x.2 * 1000.0).collect();
        inner.sort_by(|a, b| a.total_cmp(b));
        if inner.len() >= 20 {
            hs.push(inner[inner.len() * 8 / 10]);
        }
        let mut al: Vec<f64> = vec![];
        let mut bl: Vec<f64> = vec![];
        for (p, _) in &pts {
            let (a, b, hz) = loc(p);
            if a.abs() < 0.06 && b.abs() < 0.06 && hz > 0.005 {
                al.push(a);
                bl.push(b);
            }
        }
        // 지도 위 지우개 자리(정답 둘레 5 cm 안, 책상 위 4–20 mm 점의 중앙값) ↔ 데모 정답 중심(잡은 자리): 위치 오차(mm)
        {
            let mut xs: Vec<f64> = vec![];
            let mut ys: Vec<f64> = vec![];
            for (p, _) in &pts {
                let hz = p[2] as f64 - kin::DESK_Z;
                if (0.004..0.020).contains(&hz) && (p[0] as f64 - ctr[0]).hypot(p[1] as f64 - ctr[1]) < ctr_r {
                    xs.push(p[0] as f64);
                    ys.push(p[1] as f64);
                }
            }
            if xs.len() >= 50 {
                let (mx, my) = (med(&mut xs), med(&mut ys));
                let d = [mx - ctr[0], my - ctr[1]];
                cerr.push((d[0].hypot(d[1]) * 1000.0, (d[0] * long[0] + d[1] * long[1]) * 1000.0, (d[0] * short[0] + d[1] * short[1]) * 1000.0, d[0] * 1000.0, d[1] * 1000.0));
            }
        }
        if al.len() >= 50 {
            al.sort_by(|x, y| x.total_cmp(y));
            bl.sort_by(|x, y| x.total_cmp(y));
            let span = |v: &Vec<f64>| (v[v.len() * 98 / 100] - v[v.len() * 2 / 100]) * 1000.0;
            ls.push(span(&al));
            ws.push(span(&bl));
        }
    }
    let mut ts = tops.clone();
    ts.sort_by(|a, b| a.total_cmp(b));
    let (t10, t90) = (ts.get(ts.len() / 10).copied(), ts.get(ts.len() * 9 / 10).copied());
    serde_json::json!({"episodes": eps.len(), "stereo": stereo, "baseline_min_m": bmin, "stereo_points": st_pts,
        "height_mm_p50": med(&mut hs.clone()), "height_err_mm_p50": med(&mut hs.iter().map(|h| (h - 12.0).abs()).collect::<Vec<_>>()), "n_height": hs.len(),
        "length_mm_p50": med(&mut ls.clone()), "width_mm_p50": med(&mut ws.clone()), "n_size": ls.len(),
        "ctr_err_mm_p50": med(&mut cerr.iter().map(|c| c.0).collect::<Vec<_>>()), "ctr_err_long_mm_p50": med(&mut cerr.iter().map(|c| c.1).collect::<Vec<_>>()),
        "ctr_err_short_mm_p50": med(&mut cerr.iter().map(|c| c.2).collect::<Vec<_>>()), "ctr_err_x_mm_p50": med(&mut cerr.iter().map(|c| c.3).collect::<Vec<_>>()),
        "ctr_err_y_mm_p50": med(&mut cerr.iter().map(|c| c.4).collect::<Vec<_>>()), "n_ctr": cerr.len(), "top_height_mm_p50": med(&mut tops.clone()), "top_height_mm_p10": t10, "top_height_mm_p90": t90, "n_top": tops.len()})
}

/// 위에서 본 지도 영상(점마다 가장 높은 점 색): x 오른쪽 → 열, y 위 → 행(위가 +y). 돌려줌: (영상, 열 수, 행 수)
fn ortho(pts: &[([f32; 3], [u8; 3])], x0: f64, y0: f64, x1: f64, y1: f64, res: f64) -> (Vec<u8>, usize, usize) {
    let (w, h) = (((x1 - x0) / res) as usize, ((y1 - y0) / res) as usize);
    let mut img = vec![0u8; w * h * 3];
    let mut zb = vec![f32::MIN; w * h];
    for (p, c) in pts {
        let (u, v) = (((p[0] as f64 - x0) / res) as i64, ((y1 - p[1] as f64) / res) as i64);
        if u < 0 || v < 0 || u >= w as i64 || v >= h as i64 {
            continue;
        }
        let o = v as usize * w + u as usize;
        if p[2] > zb[o] {
            zb[o] = p[2];
            img[o * 3..o * 3 + 3].copy_from_slice(c);
        }
    }
    (img, w, h)
}

/// 주기 재기(축척 확인): 상자 안 위에서 본 밝기 영상의 자기상관에서 8 mm 넘게 떨어진 봉우리들(mm, 방향°, 상관)
fn pitch(pts: &[([f32; 3], [u8; 3])], cx: f64, cy: f64, half: f64) -> Vec<(f64, f64, f64)> {
    let res = 0.0005;
    let (img, w, h) = ortho(pts, cx - half, cy - half, cx + half, cy + half, res);
    let lum: Vec<f32> = (0..w * h).map(|i| if img[i * 3..i * 3 + 3].iter().all(|x| *x == 0) { f32::NAN } else { img[i * 3] as f32 * 0.3 + img[i * 3 + 1] as f32 * 0.59 + img[i * 3 + 2] as f32 * 0.11 }).collect();
    let valid: Vec<f32> = lum.iter().copied().filter(|x| x.is_finite()).collect();
    let mean = valid.iter().sum::<f32>() / valid.len().max(1) as f32;
    let r = (0.030 / res) as i64;
    let mut ac = vec![];
    for dy in -r..=r {
        for dx in 0..=r {
            let (mut s, mut n) = (0f64, 0f64);
            for y in 0..h as i64 {
                let y2 = y + dy;
                if y2 < 0 || y2 >= h as i64 {
                    continue;
                }
                for x in (0..w as i64 - dx).step_by(2) {
                    let (a, b) = (lum[(y * w as i64 + x) as usize], lum[(y2 * w as i64 + x + dx) as usize]);
                    if a.is_finite() && b.is_finite() {
                        s += ((a - mean) * (b - mean)) as f64;
                        n += 1.0;
                    }
                }
            }
            ac.push((dx, dy, if n > 100.0 { s / n } else { f64::NAN }));
        }
    }
    let a0 = ac.iter().find(|a| a.0 == 0 && a.1 == 0).map(|a| a.2).unwrap_or(1.0);
    let get = |dx: i64, dy: i64| ac.iter().find(|a| a.0 == dx && a.1 == dy).map(|a| a.2).unwrap_or(f64::NAN);
    let mut peaks: Vec<(f64, f64, f64)> = ac
        .iter()
        .filter(|(dx, dy, v)| {
            let d = ((dx * dx + dy * dy) as f64).sqrt() * res;
            d > 0.008 && v.is_finite() && [(-1, 0), (1, 0), (0, -1), (0, 1), (1, 1), (-1, -1), (1, -1), (-1, 1)].iter().all(|(ox, oy)| { let q = get(dx + ox, dy + oy); !q.is_finite() || q <= *v })
        })
        .map(|(dx, dy, v)| (((dx * dx + dy * dy) as f64).sqrt() * res * 1000.0, (*dy as f64).atan2(*dx as f64).to_degrees(), v / a0))
        .collect();
    peaks.sort_by(|a, b| b.2.total_cmp(&a.2));
    peaks.truncate(6);
    peaks
}

/// 사진 한 장을 책상 위 높이 h 평면으로 투영한 위에서 본 영상(res m/px)과 그 범위 (x0, y0) — 자세 · 내부 파라미터만의 축척 확인용
fn plane_proj(s: &Shot, h: f64, res: f64) -> (Vec<([f32; 3], [u8; 3])>, f64, f64) {
    let mut pts = vec![];
    let z = kin::DESK_Z + h;
    let (mut x0, mut y0) = (f64::MAX, f64::MAX);
    for v in (0..s.h).step_by(1) {
        for u in (0..s.w).step_by(1) {
            let d = s.intr.ray(&s.cam, u as f64 + 0.5, v as f64 + 0.5);
            if d[2] > -0.05 {
                continue;
            }
            let t = (z - s.cam.p[2]) / d[2];
            let p = kin::add(s.cam.p, kin::scale(d, t));
            x0 = x0.min(p[0]);
            y0 = y0.min(p[1]);
            let o = (v * s.w + u) * 3;
            pts.push(([p[0] as f32, p[1] as f32, z as f32], [s.rgb[o], s.rgb[o + 1], s.rgb[o + 2]]));
        }
    }
    let _ = res;
    (pts, x0, y0)
}

/// 사진 에지 거리 지도: 회색 소벨 크기가 문턱(상위 8 %) 넘는 화소 = 에지, 두 번 훑는 3-4 거리 변환(화소 단위, 최대 30)
fn edge_dist(rgb: &[u8], w: usize, h: usize) -> Vec<f32> {
    let g: Vec<f32> = (0..w * h).map(|i| (rgb[i * 3] as f32 + rgb[i * 3 + 1] as f32 + rgb[i * 3 + 2] as f32) / 3.0).collect();
    let mut mag = vec![0f32; w * h];
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let p = |dx: i64, dy: i64| g[((y as i64 + dy) as usize) * w + (x as i64 + dx) as usize];
            let gx = p(1, -1) + 2.0 * p(1, 0) + p(1, 1) - p(-1, -1) - 2.0 * p(-1, 0) - p(-1, 1);
            let gy = p(-1, 1) + 2.0 * p(0, 1) + p(1, 1) - p(-1, -1) - 2.0 * p(0, -1) - p(1, -1);
            mag[y * w + x] = (gx * gx + gy * gy).sqrt();
        }
    }
    let mut s = mag.clone();
    s.sort_by(|a, b| a.total_cmp(b));
    let thr = s[(s.len() as f64 * 0.92) as usize].max(30.0);
    let mut d: Vec<f32> = mag.iter().map(|m| if *m >= thr { 0.0 } else { 30.0 }).collect();
    for y in 0..h {
        for x in 0..w {
            let o = y * w + x;
            let mut v = d[o];
            if x > 0 { v = v.min(d[o - 1] + 1.0); }
            if y > 0 { v = v.min(d[o - w] + 1.0); }
            if x > 0 && y > 0 { v = v.min(d[o - w - 1] + 1.4); }
            if x + 1 < w && y > 0 { v = v.min(d[o - w + 1] + 1.4); }
            d[o] = v;
        }
    }
    for y in (0..h).rev() {
        for x in (0..w).rev() {
            let o = y * w + x;
            let mut v = d[o];
            if x + 1 < w { v = v.min(d[o + 1] + 1.0); }
            if y + 1 < h { v = v.min(d[o + w] + 1.0); }
            if x + 1 < w && y + 1 < h { v = v.min(d[o + w + 1] + 1.4); }
            if x > 0 && y + 1 < h { v = v.min(d[o + w - 1] + 1.4); }
            d[o] = v;
        }
    }
    d
}

/// 집게 윤곽 에지 거리(px): 지금 로봇(카메라 · 내부 파라미터)으로 집게 메쉬를 그려 윤곽 화소(사진 가장자리 4 px 안은 뺌)에서
/// 사진 에지까지 거리의 평균(사진마다 평균 → 전체 중앙값)
fn grip_chamfer(robot: &kin::Robot, sm: &kin::SelfMask, shots: &[Shot], dists: &[Vec<f32>]) -> f64 {
    let mut per = vec![];
    for (s, d) in shots.iter().zip(dists) {
        let intr = robot.intrinsics(s.w, s.h);
        let q = [0.0, 0.0, 0.0, 0.0, 0.0, s.q[5]];
        let m = sm.render(robot, &q, &intr);
        let sc = sm.scale;
        let (mw, mh) = (s.w / sc, s.h / sc);
        let at = |x: usize, y: usize| m[y * mw + x] == 1;
        let (mut sum, mut n) = (0f64, 0f64);
        for y in 1..mh - 1 {
            for x in 1..mw - 1 {
                if at(x, y) && (!at(x - 1, y) || !at(x + 1, y) || !at(x, y - 1) || !at(x, y + 1)) {
                    let (u, v) = (x * sc + sc / 2, y * sc + sc / 2);
                    if u < 4 || v < 4 || u + 4 >= s.w || v + 4 >= s.h {
                        continue;
                    }
                    sum += d[v * s.w + u] as f64;
                    n += 1.0;
                }
            }
        }
        if n > 20.0 {
            per.push(sum / n);
        }
    }
    med(&mut per)
}

/// 사진 대조 보정: (1) 카메라 외부 파라미터 6(+ 선택 초점 · 주점)을 집게 윤곽 에지 거리 최소로(집게는 카메라에 붙어 있어 관절과 무관),
/// (2) 그 카메라로 관절 오프셋 4 를 여러 시점 스트레오 NCC 최대로. 결과 JSON(apply_calib 형식) + 전후 수치
pub fn gripcal(r0: &kin::Robot, shots: &[Shot], out: &Path, with_k: bool) -> serde_json::Value {
    let sm = kin::SelfMask::new(r0, &crate::home("~/skillarm/models/so101/assets"), &["gripper", "moving_jaw_so101_v1"], 2).unwrap();
    let sub: Vec<&Shot> = shots.iter().step_by((shots.len() / 40).max(1)).collect();
    let subs: Vec<Shot> = sub.iter().map(|s| Shot { rgb: s.rgb.clone(), w: s.w, h: s.h, cam: s.cam, intr: s.intr, grip_q: s.grip_q, q: s.q }).collect();
    let dists: Vec<Vec<f32>> = subs.iter().map(|s| edge_dist(&s.rgb, s.w, s.h)).collect();
    // 매개변수: 회전 3 · 위치 3 · (초점 배율 · 주점 x · y)
    let n = if with_k { 9 } else { 6 };
    let make = |p: &[f64]| -> kin::Robot {
        let mut q10 = [0f64; 10];
        q10[..6].copy_from_slice(&p[..6]);
        let mut r = apply_params(r0, &q10);
        if with_k {
            let mut k = r.cam_k.unwrap_or(kin::CamK { fx: 0.0, fy: 0.0, cx: 319.5, cy: 239.5, w: 640, dist: [0.0; 5] });
            if k.fx == 0.0 {
                let i = r0.intrinsics(640, 480);
                k.fx = i.f;
                k.fy = i.fy;
                k.cx = i.cx - 0.5;
                k.cy = i.cy - 0.5;
            }
            k.fx *= 1.0 + p[6];
            k.fy *= 1.0 + p[6];
            k.cx += p[7];
            k.cy += p[8];
            r.cam_k = Some(k);
        }
        r
    };
    let cost = |p: &[f64]| grip_chamfer(&make(p), &sm, &subs, &dists);
    let mut p = vec![0f64; n];
    let c0 = cost(&p);
    let mut best = c0;
    let mut step: Vec<f64> = [0.01, 0.01, 0.01, 0.002, 0.002, 0.002, 0.01, 2.0, 2.0][..n].to_vec();
    for round in 0..10 {
        let mut imp = false;
        for k in 0..n {
            for sg in [1.0, -1.0] {
                let mut q = p.clone();
                q[k] += sg * step[k];
                let c = cost(&q);
                if c < best - 1e-3 {
                    best = c;
                    p = q;
                    imp = true;
                    break;
                }
            }
        }
        eprintln!("gripcal A round {round}: chamfer {best:.2} px p {:?}", p.iter().map(|x| (x * 1e4).round() / 1e4).collect::<Vec<_>>());
        if !imp {
            for s in step.iter_mut() {
                *s *= 0.5;
            }
        }
    }
    // (2) 관절 오프셋: 카메라는 위 결과로 고정
    let r1 = make(&p);
    let tmp = out.with_extension("joints.json");
    unsafe { std::env::set_var("PAM_SELFCAL_JOINTS_ONLY", "1") };
    let sh1: Vec<Shot> = shots.iter().map(|s| Shot { rgb: s.rgb.clone(), w: s.w, h: s.h, cam: r1.camera(&s.q), intr: r1.intrinsics(s.w, s.h), grip_q: s.grip_q, q: s.q }).collect();
    let j = selfcal(&r1, &sh1, &tmp);
    let _ = std::fs::rename(&tmp, out);
    serde_json::json!({"chamfer_px_before": c0, "chamfer_px_after": best, "cam_params": p, "joints": j["selfcal"], "out": out})
}

/// SLAM 자세로 지도 쌓기(원본 ondevice 위치 루프, 입력 C270 + DA3 파일 깊이): 같은 장면을 FK 자세 지도와 함께 쌓아
/// 여러 시점 반대 비율 · FK↔SLAM 차 · SLAM 측정을 비교. `<out>_fk` · `<out>_slam` 폴더(pam view 로 봄)
pub fn slambuild(robot: &kin::Robot, recs: &[std::path::PathBuf], out: &Path) -> serde_json::Value {
    let mut mv = std::env::var("PAM_REBUILD_DA3MV").ok().and_then(|s| s.parse::<usize>().ok()).map(|k| crate::depth::Da3MvLive::open(&crate::home("~/pam/models/da3/DA3-LARGE"), k, 0).unwrap_or_else(|e| panic!("da3mv: {e}")));
    let f = std::env::var("PAM_DA3FILE").unwrap_or_else(|_| "~/skillarm/vla/data/osd_real/teach/da3.dl".into());
    let da3 = crate::depth::Da3File::open(&crate::home(&f)).unwrap();
    let excl = pipe::Excl::new(robot, &crate::home("~/skillarm/models/so101/assets"));
    let lag: f64 = std::env::var("PAM_LAG").ok().and_then(|s| s.parse().ok()).unwrap_or(kin::CAM_LAG_S);
    let mut sr = crate::slamrun::SlamRun::start().unwrap_or_else(|e| panic!("{e}"));
    let (dfk, dsl) = (out.with_extension("fk"), out.with_extension("slam"));
    let _ = std::fs::create_dir_all(&dfk);
    let _ = std::fs::create_dir_all(&dsl);
    let (mut mfk, mut msl) = (crate::pointmap::HeightMap::default(), crate::pointmap::HeightMap::default());
    let (mut a_fk, mut c_fk, mut a_sl, mut c_sl) = (0usize, 0usize, 0usize, 0usize);
    let mut t_seq = 0f64;
    let mut integrate_slam = |sr: &mut crate::slamrun::SlamRun, msl: &mut crate::pointmap::HeightMap, a: &mut usize, c: &mut usize| {
        for pl in sr.poll() {
            let p = &pl.p;
            let ex = excl.now_q(robot, &p.q, &p.intr);
            let skip = |u: usize, v: usize| ex.contains(u as f64, v as f64);
            msl.integrate(&crate::pointmap::MapFrame { rgb: &p.rgb, w: p.w, h: p.h, cam: pl.cam, intr: p.intr, z: Some(&p.z), conf: None, skip: &skip, obj: None });
            *a += msl.last.agree;
            *c += msl.last.conflict;
        }
    };
    for r in recs {
        for it in source::load(r, lag).unwrap_or_else(|e| panic!("{e}")) {
            let q = kin::rec_to_rad(&it.state);
            let cam = robot.camera(&q);
            if cam.p[2] - kin::DESK_Z < 0.06 {
                continue;
            }
            let got = match mv.as_mut() {
                None => kf_depth(robot, &da3, &excl, &it.jpg, &q),
                Some(mv) => (|| {
                    let (rgb, w, h) = pipe::decode(&std::fs::read(&it.jpg).ok()?).ok()?;
                    let cam = robot.camera(&q);
                    let intr = robot.intrinsics(w, h);
                    let ex = excl.now_q(robot, &q, &intr);
                    let (raw, _, _) = mv.run(&rgb, w, h, &cam, &intr).ok()?;
                    let desk = |u: usize, v: usize| !ex.contains(u as f64, v as f64);
                    let z = crate::depth::align_metric(&raw, w, h, &cam, &intr, &desk);
                    Some((rgb, w, h, cam, intr, z, ex))
                })(),
            };
            let Some((rgb, w, h, cam, intr, z, ex)) = got else { continue };
            let skip = |u: usize, v: usize| ex.contains(u as f64, v as f64);
            mfk.integrate(&crate::pointmap::MapFrame { rgb: &rgb, w, h, cam, intr, z: Some(&z), conf: None, skip: &skip, obj: None });
            a_fk += mfk.last.agree;
            c_fk += mfk.last.conflict;
            // SLAM: 같은 장면, 시각은 단조 증가(15 장/초 간격)
            t_seq += 1.0 / 15.0;
            sr.push(crate::slamrun::Pending { t: t_seq, rgb, w, h, z, conf: vec![], intr, q, fk: cam, depth_ok: true });
            // 위치 루프가 따라오게(밀려 버리지 않게)
            let t0 = std::time::Instant::now();
            while sr.n_out + 1 < sr.n_in && t0.elapsed().as_secs_f64() < 2.0 {
                integrate_slam(&mut sr, &mut msl, &mut a_sl, &mut c_sl);
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            integrate_slam(&mut sr, &mut msl, &mut a_sl, &mut c_sl);
        }
    }
    let t0 = std::time::Instant::now();
    while sr.n_out < sr.n_in && t0.elapsed().as_secs_f64() < 5.0 {
        integrate_slam(&mut sr, &mut msl, &mut a_sl, &mut c_sl);
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    for (m, d) in [(&mut mfk, &dfk), (&mut msl, &dsl)] {
        let _ = m.flush(d);
        let _ = m.flush_mesh(d);
        let v = serde_json::json!({"stamp": 0, "pose": [0.0, 0.0, 0.0], "grid": null, "objects": [], "rooms": [], "doors": [], "graph": {"edges": [], "nodes": []}, "robot": "so101",
            "scene_points": {"voxel": crate::pointmap::CELL, "n": m.len(), "octree": m.octree_json(), "surface": m.tsdf.json()}});
        let _ = std::fs::write(d.join("view.json"), serde_json::to_vec(&v).unwrap());
        let _ = std::fs::write(d.join("scene_points.ply"), m.ply());
    }
    serde_json::json!({"slam": sr.json(), "conflict_rate_fk": c_fk as f64 / (a_fk + c_fk).max(1) as f64, "conflict_rate_slam": c_sl as f64 / (a_sl + c_sl).max(1) as f64})
}

/// 높이 문턱 위 점들의 범위(세로 구조 크기 재기): x · y · z 백분위 2–98(mm), 주성분 방향 폭
pub fn tall(pts: &[([f32; 3], [u8; 3])], hmin: f64) -> serde_json::Value {
    let sel: Vec<[f64; 3]> = pts.iter().filter(|(p, _)| p[2] as f64 - kin::DESK_Z > hmin).map(|(p, _)| [p[0] as f64, p[1] as f64, p[2] as f64]).collect();
    let q = |k: usize, f: f64| {
        let mut v: Vec<f64> = sel.iter().map(|p| p[k]).collect();
        v.sort_by(|a, b| a.total_cmp(b));
        if v.is_empty() { f64::NAN } else { (v[((v.len() - 1) as f64 * f) as usize] * 1000.0).round() }
    };
    // 수평 주축(가장 넓게 퍼진 방향) 폭
    let n = sel.len().max(1) as f64;
    let (mx, my) = (sel.iter().map(|p| p[0]).sum::<f64>() / n, sel.iter().map(|p| p[1]).sum::<f64>() / n);
    let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
    for p in &sel {
        sxx += (p[0] - mx).powi(2);
        syy += (p[1] - my).powi(2);
        sxy += (p[0] - mx) * (p[1] - my);
    }
    let ang = 0.5 * (2.0 * sxy).atan2(sxx - syy);
    let mut along: Vec<f64> = sel.iter().map(|p| (p[0] - mx) * ang.cos() + (p[1] - my) * ang.sin()).collect();
    along.sort_by(|a, b| a.total_cmp(b));
    let span = if along.is_empty() { f64::NAN } else { ((along[along.len() * 98 / 100] - along[along.len() * 2 / 100]) * 1000.0).round() };
    serde_json::json!({"points": sel.len(), "x_mm": [q(0, 0.02), q(0, 0.98)], "y_mm": [q(1, 0.02), q(1, 0.98)], "z_mm_above_desk": [q(2, 0.02) - kin::DESK_Z * 1000.0, q(2, 0.98) - kin::DESK_Z * 1000.0],
        "horizontal_span_mm": span, "axis_deg": ang.to_degrees().round(), "center_mm": [(mx * 1000.0).round(), (my * 1000.0).round()]})
}

/// 스테레오 깊이 단위 검증(정지 쓸기 기록): 장면마다 기선 2–12 cm 이웃과 정면 평행 깊이 훑기 → 스테레오 깊이 / 책상 평면 깊이(FK)
/// 비의 분포. 책상이 대부분인 장면이면 봉우리가 1.0 이어야 함(물체 위 점은 1 보다 작음)
pub fn stereounit(shots: &[Shot]) -> serde_json::Value {
    let keys: Vec<mvs::Key> = shots.iter().map(|s| mvs::Key::new(&s.rgb, s.w, s.h, s.cam, s.intr)).collect();
    let mut rat = vec![];
    let mut per = vec![];
    let mut rat_h = vec![];
    for (i, s) in shots.iter().enumerate() {
        let nb = mvs::pick_wide(&keys[i], &keys, 0.02, 0.12);
        if nb.is_empty() {
            continue;
        }
        let mut r1 = vec![];
        mvs::sweep_depth(&keys[i], &nb, 4, &mut |u, v, d| {
            let pz = crate::depth::plane_z(&s.cam, &s.intr, u as f64 + 0.5, v as f64 + 0.5);
            if pz > 0.05 {
                r1.push(d / pz);
            }
        });
        if r1.len() >= 20 {
            let mut c = r1.clone();
            per.push(med(&mut c));
        }
        // 같은 이웃으로 높이 평면 훑기(책상과 나란한 평면) 비교
        let skip = |_: usize, _: usize| false;
        mvs::sweep_each(&keys[i], &nb, 4, &skip, &mut |u, v, best, margin, hh, ray| {
            if best >= 0.85 && margin >= 0.1 {
                let tt = (kin::DESK_Z + hh - s.cam.p[2]) / ray[2];
                let p = kin::add(s.cam.p, kin::scale(ray, tt));
                let dz = -kin::mtv(&s.cam.r, kin::sub(p, s.cam.p))[2];
                let pz = crate::depth::plane_z(&s.cam, &s.intr, 2.0 * u as f64 + 1.0, 2.0 * v as f64 + 1.0);
                if pz > 0.05 {
                    rat_h.push(dz / pz);
                }
            }
        });
        rat.extend(r1);
    }
    let mut hist = vec![0usize; 30];
    for r in &rat {
        let b = ((r - 0.5) / 0.05).floor();
        if (0.0..30.0).contains(&b) {
            hist[b as usize] += 1;
        }
    }
    let peak = (0..30).max_by_key(|&i| hist[i]).unwrap_or(0) as f64 * 0.05 + 0.525;
    let mut hh = vec![0usize; 30];
    for r in &rat_h {
        let b = ((r - 0.5) / 0.05).floor();
        if (0.0..30.0).contains(&b) {
            hh[b as usize] += 1;
        }
    }
    serde_json::json!({"height_sweep_points": rat_h.len(), "height_sweep_ratio_median": med(&mut rat_h.clone()), "height_sweep_hist": hh, "points": rat.len(), "frames_with_points": per.len(), "ratio_median": med(&mut rat.clone()), "ratio_peak": peak, "per_frame_median_p50": med(&mut per.clone()), "hist_0.5_to_2.0_step_0.05": hist})
}

/// stereo_fit 진단(기록 + DA3 파일 깊이): 장면마다 이웃 수 · 스테레오 점 · 매끈한 점 · 맞춤 결과
pub fn stfit(robot: &kin::Robot, recs: &[std::path::PathBuf]) {
    let f = std::env::var("PAM_DA3FILE").unwrap_or_else(|_| "~/skillarm/vla/data/osd_real/teach/da3.dl".into());
    let da3 = crate::depth::Da3File::open(&crate::home(&f)).unwrap();
    let excl = pipe::Excl::new(robot, &crate::home("~/skillarm/models/so101/assets"));
    let mut keys: std::collections::VecDeque<mvs::Key> = Default::default();
    let (mut ok, mut n) = (0, 0);
    let mut a_s = vec![];
    for r in recs {
        for it in source::load(r, kin::CAM_LAG_S).unwrap() {
            let q = kin::rec_to_rad(&it.state);
            let Some((rgb, w, h, cam, intr, mut z, _ex)) = kf_depth(robot, &da3, &excl, &it.jpg, &q) else { continue };
            let (nbn, nst) = {
                let key = mvs::Key::new(&rgb, w, h, cam, intr);
                let nb = mvs::pick_wide(&key, keys.make_contiguous(), 0.03, 0.12);
                let mut nst = 0;
                mvs::sweep_depth(&key, &nb, 4, &mut |_, _, _| nst += 1);
                (nb.len(), nst)
            };
            let sf = crate::depth::stereo_fit(&mut keys, &rgb, w, h, &cam, &intr, &mut z);
            n += 1;
            if sf.a.is_finite() {
                ok += 1;
                a_s.push(sf.a);
            }
            if n % 20 == 0 {
                eprintln!("frame {n}: nb {} stereo {nst} inl {} a {:.3} b {:.4} res {:.4}", nbn, sf.inliers, sf.a, sf.b, sf.rel_res);
            }
        }
    }
    println!("{}", serde_json::json!({"frames": n, "fit_ok": ok, "a_p50": med(&mut a_s)}));
}

/// mapeval stdump <출력> <기록…>: CUDA 스테레오(infer/mapstereo, mst_run) 확인용 장면 덤프.
/// frames.txt 한 줄 = 번호 w h fx fy cx cy k1 k2 p1 p2 k3 T_wc(16, OpenCV: x 오른쪽 · y 아래 · z 앞, 화소 중심 정수),
/// rgb_<번호>.raw(u8 RGB), z_<번호>.f32(책상 맞춤한 DA3 깊이, 미터).
/// 자세(PAM_STDUMP_POSE): fk(기본) · slam(SLAM 자세) · hybrid(회전 = SLAM, 위치 = FK)
pub fn stdump(robot: &kin::Robot, recs: &[std::path::PathBuf], out: &Path) {
    use std::io::Write;
    let f = std::env::var("PAM_DA3FILE").unwrap_or_else(|_| "~/skillarm/vla/data/osd_real/teach/da3.dl".into());
    let da3 = crate::depth::Da3File::open(&crate::home(&f)).unwrap();
    let excl = pipe::Excl::new(robot, &crate::home("~/skillarm/models/so101/assets"));
    let mode = std::env::var("PAM_STDUMP_POSE").unwrap_or_else(|_| "fk".into());
    std::fs::create_dir_all(out).unwrap();
    let mut ft = std::fs::File::create(out.join("frames.txt")).unwrap();
    let mut n = 0;
    let mut write = |rgb: &[u8], w: usize, h: usize, cam: &kin::Pose, intr: &kin::Intr, z: &[f32]| {
        // kin 카메라(x 오른쪽 · y 위 · −z 앞) → OpenCV: y · z 열 뒤집기
        let m = cam.r;
        let rc = [[m[0][0], -m[0][1], -m[0][2]], [m[1][0], -m[1][1], -m[1][2]], [m[2][0], -m[2][1], -m[2][2]]];
        let d = intr.dist;
        let mut s = format!("{n} {w} {h} {} {} {} {} {} {} {} {} {}", intr.f, intr.fy, intr.cx - 0.5, intr.cy - 0.5, d[0], d[1], d[2], d[3], d[4]);
        for i in 0..3 {
            s += &format!(" {} {} {} {}", rc[i][0], rc[i][1], rc[i][2], cam.p[i]);
        }
        s += " 0 0 0 1";
        writeln!(ft, "{s}").unwrap();
        std::fs::write(out.join(format!("rgb_{n:04}.raw")), rgb).unwrap();
        let zb: Vec<u8> = z.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(out.join(format!("z_{n:04}.f32")), zb).unwrap();
        n += 1;
    };
    let mut sr = if mode == "fk" {
        None
    } else {
        // 모든 장면을 내보내게 게이트를 엶
        unsafe {
            std::env::set_var("PAM_GATE_MM", "1e9");
            std::env::set_var("PAM_GATE_DEG", "1e9");
        }
        Some(crate::slamrun::SlamRun::start().unwrap_or_else(|e| panic!("{e}")))
    };
    let mut drain = |sr: &mut crate::slamrun::SlamRun, write: &mut dyn FnMut(&[u8], usize, usize, &kin::Pose, &kin::Intr, &[f32])| {
        for pl in sr.poll() {
            let cam = if mode == "hybrid" { kin::Pose { p: pl.p.fk.p, r: pl.cam.r } } else { pl.cam };
            write(&pl.p.rgb, pl.p.w, pl.p.h, &cam, &pl.p.intr, &pl.p.z);
        }
    };
    let mut t_seq = 0f64;
    for r in recs {
        for it in source::load(r, kin::CAM_LAG_S).unwrap() {
            let q = kin::rec_to_rad(&it.state);
            let Some((rgb, w, h, cam, intr, z, _ex)) = kf_depth(robot, &da3, &excl, &it.jpg, &q) else { continue };
            match sr.as_mut() {
                None => write(&rgb, w, h, &cam, &intr, &z),
                Some(sr) => {
                    t_seq += 1.0 / 15.0;
                    sr.push(crate::slamrun::Pending { t: t_seq, rgb, w, h, z, conf: vec![], intr, q, fk: cam, depth_ok: true });
                    let t0 = std::time::Instant::now();
                    while sr.n_out + 1 < sr.n_in && t0.elapsed().as_secs_f64() < 2.0 {
                        drain(sr, &mut write);
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                    drain(sr, &mut write);
                }
            }
        }
    }
    if let Some(sr) = sr.as_mut() {
        let t0 = std::time::Instant::now();
        while sr.n_out < sr.n_in && t0.elapsed().as_secs_f64() < 5.0 {
            drain(sr, &mut write);
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        drain(sr, &mut write);
    }
    eprintln!("stdump: {n} 장면 ({mode})");
}

/// mapeval livebuild <출력> <녹화> [간격]: 실시간 경로(DA3 여러 시점 → 책상 맞춤 · 배율 믿음 → SLAM 자세 게이트 → 지도)를
/// 녹화로 다시 돌려 문턱(PAM_SCALE_TOL · PAM_FIT_* · PAM_GATE_*)을 고른다. DA3 출력(미터 깊이 · 엔진 배율 · 시점 수)은
/// `<녹화>/da3mv_k4/` 에 장면마다 저장해 두고 다음부터는 GPU 없이 읽는다. 맞춤 기록은 `<출력>.depth.jsonl`.
pub fn livebuild(robot: &kin::Robot, rec: &Path, out: &Path, every: usize) -> serde_json::Value {
    unsafe { std::env::set_var("PAM_DEPTH_LOG", out.with_extension("depth.jsonl")) };
    let _ = std::fs::remove_file(out.with_extension("depth.jsonl"));
    // 시점 수 K(PAM_LB_K, 기본 4) · 신뢰도 가중(PAM_LB_CONF=1)
    let lb_k: usize = std::env::var("PAM_LB_K").ok().and_then(|s| s.parse().ok()).unwrap_or(4);
    let lb_conf = std::env::var("PAM_LB_CONF").is_ok_and(|s| s == "1");
    let lb_gpu = std::env::var("PAM_LB_GPU").is_ok_and(|s| s == "1");
    let mut n_miss = 0usize;
    let res_tag = std::env::var("PAM_DA3MV_RES").map(|r| format!("_r{r}")).unwrap_or_default();
    let cache = rec.join(format!("da3mv_k{lb_k}{res_tag}"));
    let _ = std::fs::create_dir_all(&cache);
    let mut mv: Option<crate::depth::Da3MvLive> = None;
    let mut da3_ms: Vec<f64> = vec![];
    let excl = pipe::Excl::new(robot, &crate::home("~/skillarm/models/so101/assets"));
    let mut sr = crate::slamrun::SlamRun::start().unwrap_or_else(|e| panic!("{e}"));
    let mut map = crate::pointmap::HeightMap::default();
    // 팔 자기 몸 부피(PAM_ARMVOL=0 이면 끔, 여유 1 cm, 받침 몸체 제외)
    if std::env::var("PAM_ARMVOL").map(|s| s != "0").unwrap_or(true) {
        match robot.arm_volume(&crate::home("~/skillarm/models/so101/assets"), 0.01, &["base"]) {
            Ok(v) => map.set_arm(robot.clone(), v),
            Err(e) => eprintln!("arm_volume: {e}"),
        }
    }
    let (mut agree, mut conflict, mut n, mut n_ok_depth) = (0usize, 0usize, 0usize, 0usize);
    let mut integrate = |sr: &mut crate::slamrun::SlamRun, map: &mut crate::pointmap::HeightMap, agree: &mut usize, conflict: &mut usize| {
        for pl in sr.poll() {
            let p = &pl.p;
            let ex = excl.now_q(robot, &p.q, &p.intr);
            let skip = |u: usize, v: usize| ex.contains(u as f64, v as f64);
            map.arm_at(&p.q);
            map.integrate(&crate::pointmap::MapFrame { rgb: &p.rgb, w: p.w, h: p.h, cam: pl.cam, intr: p.intr, z: Some(&p.z), conf: if p.conf.len() == p.w * p.h { Some(&p.conf) } else { None }, skip: &skip, obj: None });
            *agree += map.last.agree;
            *conflict += map.last.conflict;
        }
    };
    let items = source::load(rec, kin::CAM_LAG_S).unwrap_or_else(|e| panic!("{e}"));
    // 재생 구간 끝(유닉스 초, PAM_LB_T1): 훑기 뒤 팔을 내려놓은 구간 같은 것을 뺌
    let t_end: f64 = std::env::var("PAM_LB_T1").ok().and_then(|s| s.parse().ok()).unwrap_or(f64::INFINITY);
    for (i, it) in items.iter().enumerate().step_by(every.max(1)) {
        if it.t > t_end {
            break;
        }
        let q = kin::rec_to_rad(&it.state);
        let Ok(b) = std::fs::read(&it.jpg) else { continue };
        let Ok((rgb, w, h)) = pipe::decode(&b) else { continue };
        let cam = robot.camera(&q);
        let intr = robot.intrinsics(w, h);
        // DA3 출력: 저장해 둔 것(머리 = 배율 f32 · 시점 수 i32, 뒤 = 깊이 f32) 또는 지금 돌림
        let cf = cache.join(format!("{i:06}.bin"));
        // 저장 형식: 배율 f32 · 시점 수 i32 · 깊이 f32 × n(· 신뢰도 u8 × n, 0..255 = 0..1 — 새 저장분만)
        let n_px = w * h;
        let (z, conf, scale, views) = match std::fs::read(&cf) {
            Ok(bb) if bb.len() == 8 + n_px * 4 || bb.len() == 8 + n_px * 5 => {
                let s = f32::from_le_bytes(bb[0..4].try_into().unwrap());
                let v = i32::from_le_bytes(bb[4..8].try_into().unwrap());
                let z: Vec<f32> = bb[8..8 + n_px * 4].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                let conf: Vec<f32> = if bb.len() == 8 + n_px * 5 { bb[8 + n_px * 4..].iter().map(|x| *x as f32 / 255.0).collect() } else { vec![] };
                (z, conf, s, v)
            }
            _ => {
                // GPU 는 PAM_LB_GPU=1 일 때만(공유 GPU: 시작 전 빈 메모리 4 GB 이상 확인은 부르는 쪽). 아니면 저장 없는 장면은 건너뜀
                if !lb_gpu {
                    n_miss += 1;
                    continue;
                }
                let m = mv.get_or_insert_with(|| crate::depth::Da3MvLive::open(&crate::home("~/pam/models/da3/DA3-LARGE"), lb_k, 0).unwrap_or_else(|e| panic!("da3mv: {e}")));
                let Ok((z, _, _)) = m.run(&rgb, w, h, &cam, &intr) else { continue };
                let (s, v) = (m.last_scale, m.last_views as i32);
                let conf = m.conf.clone();
                da3_ms.push(m.last_ms);
                let mut bb = Vec::with_capacity(8 + n_px * 5);
                bb.extend_from_slice(&s.to_le_bytes());
                bb.extend_from_slice(&v.to_le_bytes());
                for x in &z {
                    bb.extend_from_slice(&x.to_le_bytes());
                }
                if conf.len() == n_px {
                    bb.extend(conf.iter().map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8));
                }
                let _ = std::fs::write(&cf, bb);
                (z, conf, s, v)
            }
        };
        // 신뢰도 가중(PAM_LB_CONF=1): 실시간처럼 DA3 신뢰도를 지도 무게로
        let conf = if lb_conf { conf } else { vec![] };
        let ex = excl.now_q(robot, &q, &intr);
        let desk = |u: usize, v: usize| !ex.contains(u as f64, v as f64);
        let zz = crate::depth::align_metric_track(&z, w, h, &cam, &intr, &desk, it.t, scale, views);
        let ok = crate::depth::last_fit_ok();
        n += 1;
        n_ok_depth += ok as usize;
        sr.push(crate::slamrun::Pending { t: it.t, rgb, w, h, z: zz, conf, intr, q, fk: cam, depth_ok: ok });
        let t0 = std::time::Instant::now();
        while sr.n_out + 1 < sr.n_in && t0.elapsed().as_secs_f64() < 2.0 {
            integrate(&mut sr, &mut map, &mut agree, &mut conflict);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        integrate(&mut sr, &mut map, &mut agree, &mut conflict);
    }
    let t0 = std::time::Instant::now();
    while sr.n_out < sr.n_in && t0.elapsed().as_secs_f64() < 5.0 {
        integrate(&mut sr, &mut map, &mut agree, &mut conflict);
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let _ = std::fs::create_dir_all(out);
    let _ = std::fs::write(out.join("scene_points.ply"), map.ply());
    // 계획기 장애물 격자(5 mm): 점 수 · 책상 위 높이 분포 · 덩어리 확인용 PLY
    let pp = map.plan_points(&[]);
    let mut ph: Vec<f64> = pp.iter().map(|p| (p[2] as f64 - kin::DESK_Z) * 1000.0).collect();
    ph.sort_by(|a, b| a.total_cmp(b));
    let plan_stat = serde_json::json!({"n": pp.len(), "h_mm_p10": ph.get(ph.len() / 10), "h_mm_p50": ph.get(ph.len() / 2), "h_mm_p90": ph.get(ph.len() * 9 / 10), "raw_points": map.len()});
    let _ = std::fs::write(out.join("plan_points.ply"), crate::pointmap::ply_n(&pp.iter().map(|p| (*p, [0.0, 0.0, 1.0], [255u8, 80, 80])).collect::<Vec<_>>()));
    let pts = read_ply(&out.join("scene_points.ply"));
    let mut s = sr.json();
    if let Some(o) = s.as_object_mut() {
        o.remove("traj");
        o.remove("node_pos");
    }
    serde_json::json!({"frames": n, "depth_ok": n_ok_depth, "slam": s, "conflict_rate": conflict as f64 / (agree + conflict).max(1) as f64, "map": zstat(&pts), "da3_ms_p50": pct_ms(&mut da3_ms, 0.5), "da3_ms_p95": pct_ms(&mut da3_ms, 0.95), "da3_runs": da3_ms.len(), "cache_miss_skipped": n_miss, "plan": plan_stat, "arm_swept_cells": map.swept_len()})
}

/// mapeval foot <ply> <x> <y> [반지름 m]: (x, y) 둘레 책상 위 3–40 mm 점의 발자국(주축 길이 · 폭, p2–p98) — 알려진 물체 크기 축척 확인
pub fn foot(pts: &[([f32; 3], [u8; 3])], x: f64, y: f64, r: f64) -> serde_json::Value {
    let sel: Vec<[f64; 2]> = pts
        .iter()
        .filter(|(p, _)| {
            let h = p[2] as f64 - kin::DESK_Z;
            (0.003..0.04).contains(&h) && (p[0] as f64 - x).hypot(p[1] as f64 - y) < r
        })
        .map(|(p, _)| [p[0] as f64, p[1] as f64])
        .collect();
    if sel.len() < 20 {
        return serde_json::json!({"points": sel.len()});
    }
    let n = sel.len() as f64;
    let (mx, my) = (sel.iter().map(|p| p[0]).sum::<f64>() / n, sel.iter().map(|p| p[1]).sum::<f64>() / n);
    let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
    for p in &sel {
        let (dx, dy) = (p[0] - mx, p[1] - my);
        sxx += dx * dx;
        syy += dy * dy;
        sxy += dx * dy;
    }
    let th = 0.5 * (2.0 * sxy).atan2(sxx - syy);
    let (c, s) = (th.cos(), th.sin());
    let mut a: Vec<f64> = sel.iter().map(|p| (p[0] - mx) * c + (p[1] - my) * s).collect();
    let mut b: Vec<f64> = sel.iter().map(|p| -(p[0] - mx) * s + (p[1] - my) * c).collect();
    a.sort_by(|x, y| x.total_cmp(y));
    b.sort_by(|x, y| x.total_cmp(y));
    let span = |v: &Vec<f64>| (v[v.len() * 98 / 100] - v[v.len() * 2 / 100]) * 1000.0;
    serde_json::json!({"points": sel.len(), "center_mm": [(mx * 1000.0).round(), (my * 1000.0).round()], "long_mm": span(&a).round(), "short_mm": span(&b).round()})
}

fn pct_ms(v: &mut [f64], f: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    (v[((v.len() - 1) as f64 * f) as usize] * 10.0).round() / 10.0
}

/// mapeval trials <trials.jsonl…>: 실팔 잡기 기록에서 기억 · 다시 본 자리와 실제로 잡힌 자리(두 턱 가운데 jaw_mid_xy, 성공한 잡기)의 차(mm).
/// 닫는 방향(close_dir) 성분 · 그 직각 성분 · 크기, 그리고 q_look 이 있으면 그때 카메라 높이 · 광축 기울기
pub fn trials(files: &[std::path::PathBuf], robot: &kin::Robot) -> serde_json::Value {
    let mut rows = vec![];
    let (mut look_e, mut mem_e, mut along, mut across) = (vec![], vec![], vec![], vec![]);
    for f in files {
        let Ok(txt) = std::fs::read_to_string(f) else { continue };
        for l in txt.lines() {
            let Ok(v) = serde_json::from_str::<serde_json::Value>(l) else { continue };
            let xy = |k: &str| -> Option<[f64; 2]> { Some([v[k][0].as_f64()?, v[k][1].as_f64()?]) };
            let (Some(jm), Some(look)) = (xy("jaw_mid_xy"), xy("look_xy")) else { continue };
            if v["success"].as_bool() != Some(true) {
                continue;
            }
            let mem = xy("mem_xy").unwrap_or(look);
            let cd = xy("close_dir").unwrap_or([1.0, 0.0]);
            let d = [(look[0] - jm[0]) * 1000.0, (look[1] - jm[1]) * 1000.0];
            let a = d[0] * cd[0] + d[1] * cd[1];
            let c = -d[0] * cd[1] + d[1] * cd[0];
            look_e.push(d[0].hypot(d[1]));
            mem_e.push(((mem[0] - jm[0]) * 1000.0).hypot((mem[1] - jm[1]) * 1000.0));
            along.push(a);
            across.push(c);
            let cam = v["q_look"].as_array().map(|q| {
                let q: Vec<f64> = q.iter().filter_map(|x| x.as_f64()).collect();
                let c = robot.camera(&[q[0], q[1], q[2], q[3], q[4], 0.0]);
                (((c.p[2] - kin::DESK_Z) * 1000.0).round(), c.r[2][2].clamp(-1.0, 1.0).acos().to_degrees().round())
            });
            rows.push(serde_json::json!({"tag": v["tag"], "look_err_mm": (d[0].hypot(d[1]) * 10.0).round() / 10.0, "dx_mm": d[0].round(), "dy_mm": d[1].round(),
                "along_close_mm": a.round(), "across_mm": c.round(), "cam_h_mm": cam.map(|c| c.0), "cam_tilt_deg": cam.map(|c| c.1)}));
        }
    }
    let mut m = |v: &mut Vec<f64>| med(v);
    serde_json::json!({"n": rows.len(), "look_err_mm_p50": m(&mut look_e), "mem_err_mm_p50": m(&mut mem_e), "along_mm_p50": m(&mut along), "across_mm_p50": m(&mut across), "rows": rows})
}
