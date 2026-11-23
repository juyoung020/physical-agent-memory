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
    let mut n = n0;
    for round in 0..8 {
        let mut improved = false;
        for k in 0..10 {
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
