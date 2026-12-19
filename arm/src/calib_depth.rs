//! 깊이 카메라(D435) 손목 보정: 멈춘 자세마다 잰 깊이 점이 서로 겹치고, 책상 점이 책상 평면(z = DESK_Z)에 놓이도록
//! 관절 영점 4(들기 · 팔꿈치 · 손목 굽힘 · 돌림) · 카메라 장착 회전 3 · 장착 위치 3 을 좌표 하강으로 푼다(`pam-arm calib <깊이 기록>`).
//! 장착 위치는 고정대 도면 값(`--calib`)에서 ± POS_LIM 안: 위치 · 회전 · 영점은 서로 비슷한 효과를 내 도면 값이 가장 믿을 만하다.
//! 책상은 z = DESK_Z 에 고정한다(쉬는 자세의 집게가 책상에 닿는 높이): 책상 높이를 함께 풀면 관절 영점 대신 책상을 옮겨 맞춘다.
//! 처음 보정이 책상을 몇 cm 어긋나게 보면 좁은 평면 거리는 기울기가 없어, 넓게(PLANE_WIDE) 맞춘 뒤 좁게(PLANE_CUT) 다듬는다.
//! 내부 값(초점 · 주점)은 카메라 공장 값 그대로(`--calib` 의 K). 무늬 없는 흰 책상에서도 면 자체가 맞춤 기준이 된다.
//!
//! 점수(작을수록 좋음) = 다른 자세 점까지 가장 가까운 거리(2 cm 에서 자름)의 평균 + 책상 가까운 점(평면 ± 2 cm)의 평면 거리(1 cm 에서 자름) 평균.
//! 어깨 회전 영점은 책상이 돌아도 같아 보여 풀지 않는다.
use crate::{grip, source};
use kin::{M3, Robot, V3};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::Path;

/// 풀 값 수: 관절 영점 4(rad) · 장착 회전 3(rad, 카메라 틀) · 장착 위치 3(m, 집게 몸체 틀)
const NP: usize = 10;
/// 장착 위치를 도면 값에서 옮길 수 있는 한도(m)
const POS_LIM: f64 = 0.01;
/// 깊이 표본 간격(화소)
const STEP: usize = 8;
/// 쓰는 깊이 범위(m)
const NEAR: f64 = 0.1;
const FAR: f64 = 0.6;
/// 이웃 찾기 칸(m) · 겹침 거리 자르기(m) · 평면 거리 자르기(m) · 책상 점으로 보는 평면 위 높이(m)
const CELL: f64 = 0.01;
const CUT: f64 = 0.02;
const PLANE_CUT: f64 = 0.01;
/// 첫 단계의 평면 거리 자르기(m): 책상이 몇 cm 어긋나도 맞춰 갈 기울기가 있게
const PLANE_WIDE: f64 = 0.05;

/// 자세 하나: 관절값과 카메라 틀(MuJoCo: x 오른쪽 · y 위 · z 뒤) 깊이 점
struct View {
    q: [f64; 6],
    pts: Vec<V3>,
}

fn rot3(rx: f64, ry: f64, rz: f64) -> M3 {
    kin::mm(&kin::mm(&kin::axis_angle([1.0, 0.0, 0.0], rx), &kin::axis_angle([0.0, 1.0, 0.0], ry)), &kin::axis_angle([0.0, 0.0, 1.0], rz))
}

fn apply(r0: &Robot, p: &[f64; NP]) -> Robot {
    let mut r = r0.clone();
    for k in 0..4 {
        r.joint_offset[k + 1] += p[k];
    }
    r.cam.rot = kin::mm(&r.cam.rot, &rot3(p[4], p[5], p[6]));
    r.cam.pos = kin::add(r.cam.pos, [p[7], p[8], p[9]]);
    r
}

/// 기록의 사진 · 깊이 → 자세마다 카메라 틀 점(집게 화소 뺌)
fn views(r0: &Robot, grip: Option<&grip::Grip>, items: &[source::Item]) -> Vec<View> {
    let intr = r0.intrinsics(640, 480);
    items
        .par_iter()
        .filter_map(|it| {
            let b = std::fs::read(crate::calib::depth_path(&it.jpg)).ok()?;
            if b.len() != 640 * 480 * 2 {
                return None;
            }
            let mut d: Vec<u16> = b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            let q = kin::rec_to_rad(&it.state);
            if let Some(g) = grip {
                g.clear(r0, &q, &intr, &mut d);
            }
            let mut pts = vec![];
            for v in (STEP / 2..480).step_by(STEP) {
                for u in (STEP / 2..640).step_by(STEP) {
                    let z = d[v * 640 + u] as f64 / 1000.0;
                    if (NEAR..FAR).contains(&z) {
                        pts.push(kin::scale(intr.cam_dir(u as f64 + 0.5, v as f64 + 0.5), z));
                    }
                }
            }
            Some(View { q, pts })
        })
        .collect()
}

/// 보정 값 p 로 본 세계 점(자세별)
fn world(r0: &Robot, p: &[f64; NP], vs: &[View]) -> Vec<Vec<V3>> {
    let r = apply(r0, p);
    vs.par_iter()
        .map(|v| {
            let c = r.camera(&v.q);
            v.pts.iter().map(|x| kin::add(c.p, kin::mv(&c.r, *x))).collect()
        })
        .collect()
}

/// (겹침 평균, 책상 평면 평균, 점수)
fn score(r0: &Robot, p: &[f64; NP], vs: &[View], plane_cut: f64) -> (f64, f64, f64) {
    let w = world(r0, p, vs);
    let key = |x: &V3| ((x[0] / CELL).floor() as i32, (x[1] / CELL).floor() as i32, (x[2] / CELL).floor() as i32);
    let mut grid: HashMap<(i32, i32, i32), Vec<(u16, V3)>> = HashMap::new();
    for (i, pts) in w.iter().enumerate() {
        for x in pts {
            grid.entry(key(x)).or_default().push((i as u16, *x));
        }
    }
    let (sum, n, psum, pn) = w
        .par_iter()
        .enumerate()
        .map(|(i, pts)| {
            let (mut s, mut n, mut ps, mut pn) = (0.0, 0usize, 0.0, 0usize);
            for x in pts {
                let (a, b, c) = key(x);
                let mut best = CUT * CUT;
                for da in -1..=1 {
                    for db in -1..=1 {
                        for dc in -1..=1 {
                            if let Some(cell) = grid.get(&(a + da, b + db, c + dc)) {
                                for (j, y) in cell {
                                    if *j as usize != i {
                                        best = best.min((0..3).map(|k| (x[k] - y[k]).powi(2)).sum::<f64>());
                                    }
                                }
                            }
                        }
                    }
                }
                s += best.sqrt();
                n += 1;
                let dz = x[2] - kin::DESK_Z;
                if dz < 2.0 * plane_cut {
                    ps += dz.abs().min(plane_cut);
                    pn += 1;
                }
            }
            (s, n, ps, pn)
        })
        .reduce(|| (0.0, 0, 0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3));
    let (o, pl) = (sum / n.max(1) as f64, psum / pn.max(1) as f64);
    (o, pl, o + pl)
}

/// 깊이 기록으로 풀어 보정 파일을 쓴다
pub fn run(r0: &Robot, grip: Option<&grip::Grip>, items: &[source::Item], out: &Path) -> Result<(), String> {
    let vs = views(r0, grip, items);
    eprintln!("깊이 보정: 자세 {} 개 · 점 {} 개", vs.len(), vs.iter().map(|v| v.pts.len()).sum::<usize>());
    if vs.len() < 10 {
        return Err(format!("깊이 있는 자세가 {} 개뿐(10 개 이상 필요). next: {}", vs.len(), crate::calib::NEXT));
    }
    let deg = std::f64::consts::PI / 180.0;
    let mut p = [0f64; NP];
    let s0 = score(r0, &p, &vs, PLANE_CUT);
    eprintln!("책상으로 보이는 높이(점이 가장 많은 높이): {:.1} mm", desk_seen(r0, &p, &vs) * 1000.0);
    for cut in [PLANE_WIDE, PLANE_CUT] {
        descend(r0, &mut p, &vs, cut);
    }
    eprintln!("고친 뒤 책상으로 보이는 높이: {:.1} mm (책상 z {:.1} mm)", desk_seen(r0, &p, &vs) * 1000.0, kin::DESK_Z * 1000.0);
    let s1 = score(r0, &p, &vs, PLANE_CUT);
    let r = apply(r0, &p);
    let i = r0.intrinsics(640, 480);
    let c = &r.cam;
    let fit = serde_json::json!({"views": vs.len(),
        "overlap_mm_before": s0.0 * 1000.0, "overlap_mm_after": s1.0 * 1000.0,
        "desk_mm_before": s0.1 * 1000.0, "desk_mm_after": s1.1 * 1000.0});
    let j = serde_json::json!({
        "joint_offset_rad": r.joint_offset,
        "cam_pos": c.pos,
        "cam_xyaxes": [c.rot[0][0], c.rot[1][0], c.rot[2][0], c.rot[0][1], c.rot[1][1], c.rot[2][1]],
        "K": [[i.f, 0.0, i.cx - 0.5], [0.0, i.fy, i.cy - 0.5], [0.0, 0.0, 1.0]],
        "size": [640, 480],
        "cam_lag_s": r0.cam_lag_s,
        "solve": {"joint_offset_deg_lift_elbow_wflex_wroll": [p[0] / deg, p[1] / deg, p[2] / deg, p[3] / deg],
                  "cam_rot_deg": [p[4] / deg, p[5] / deg, p[6] / deg], "cam_pos_mm": [p[7] * 1000.0, p[8] * 1000.0, p[9] * 1000.0], "fit": fit},
    });
    if let Some(d) = out.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    std::fs::write(out, serde_json::to_string_pretty(&j).unwrap()).map_err(|e| format!("{}: {e}", out.display()))?;
    eprintln!("보정 파일: {} · {}", out.display(), j["solve"]);
    Ok(())
}

/// 좌표 하강(값마다 ± 한 걸음, 나아지면 그 방향으로 계속, 한 바퀴 안 나아지면 걸음 반)
fn descend(r0: &Robot, p: &mut [f64; NP], vs: &[View], cut: f64) {
    let deg = std::f64::consts::PI / 180.0;
    let ok = |q: &[f64; NP], k: usize| !(7..10).contains(&k) || q[k].abs() <= POS_LIM;
    let mut best = score(r0, p, vs, cut).2;
    let mut step = [2.0 * deg, 2.0 * deg, 2.0 * deg, 2.0 * deg, deg, deg, deg, 0.003, 0.003, 0.003];
    for round in 0..40 {
        let mut improved = false;
        for k in 0..NP {
            for sgn in [1.0, -1.0] {
                let mut q = *p;
                q[k] += sgn * step[k];
                if !ok(&q, k) || score(r0, &q, vs, cut).2 >= best {
                    continue;
                }
                loop {
                    let s = score(r0, &q, vs, cut).2;
                    if s >= best || !ok(&q, k) {
                        break;
                    }
                    (best, *p, improved) = (s, q, true);
                    q[k] += sgn * step[k];
                }
                break;
            }
        }
        if !improved {
            step.iter_mut().for_each(|s| *s *= 0.5);
        }
        eprintln!("  평면 자르기 {:.0} mm · {round}: 점수 {:.2} mm", cut * 1000.0, best * 1000.0);
        if step[0] < 0.02 * deg {
            break;
        }
    }
}

/// 점이 가장 많이 모인 높이(2 mm 칸, -0.2…0.1 m): 흰 책상은 화면 대부분이 같은 높이라 그 책상이 보이는 높이
fn desk_seen(r0: &Robot, p: &[f64; NP], vs: &[View]) -> f64 {
    let mut hist = [0usize; 150];
    for x in world(r0, p, vs).iter().flatten() {
        let k = ((x[2] + 0.2) / 0.002).floor();
        if (0.0..150.0).contains(&k) {
            hist[k as usize] += 1;
        }
    }
    let top = (0..150).max_by_key(|&k| hist[k]).unwrap_or(0);
    -0.2 + (top as f64 + 0.5) * 0.002
}
