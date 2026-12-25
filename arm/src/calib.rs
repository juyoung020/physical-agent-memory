//! 손목 카메라 보정: 관절 영점 · 초점 · 카메라 장착 회전을 손목 사진과 관절값만으로 푼다(`pam-arm calib`).
//!
//! 책상은 z = DESK_Z 평면이고 무늬가 있다. 자세가 맞으면 한 사진의 책상 화소를 평면에 비춰 다른 사진에 다시 비춘 자리의 밝기가 같다.
//! 사진 짝(카메라 3–15 cm · 시선 35° 안)마다 책상 표본 화소의 정규 상관(NCC)을 재고, 그 평균이 가장 큰 보정 값을 좌표 하강으로 찾는다.
//! 물체 화소는 평면에서 벗어나 어느 값에서나 조금씩 틀려 평균을 낮출 뿐 쏠리게 하지 않는다. 집게 화소는 뺀다.
//! 관절 영점은 어깨 들기 · 팔꿈치 · 손목 굽힘 · 손목 돌림 넷(어깨 회전 영점은 책상 평면이 돌아도 같아 보여 풀 수 없음).
//!
//! 지연(`cam_lag_s`): 움직이며 찍은 기록(30 Hz 데모 에피소드)이면, 푼 값으로 지연 0–0.4 s(한 장 간격)마다 같은 점수를 재 가장 큰 것을 고른다.
use crate::{grip, sim, source};
use kin::{M3, Robot};
use rayon::prelude::*;
use std::path::Path;

/// 줄인 회색 사진 크기(4:3)
const GW: usize = 160;
const GH: usize = 120;
/// 표본 화소 간격(줄인 사진 화소)
const STEP: usize = 3;
/// 사진 짝: 카메라 거리(m) · 시선 각(rad) · 사진마다 짝 수
const PAIR_MIN: f64 = 0.03;
const PAIR_MAX: f64 = 0.15;
const PAIR_ANG: f64 = 35.0 * std::f64::consts::PI / 180.0;
const PAIRS_PER: usize = 3;
/// 보정 값 수: 관절 영점 4(들기 · 팔꿈치 · 손목 굽힘 · 돌림, rad), 초점 배율(log), 카메라 장착 회전 3(rad, 카메라 틀).
/// 주점은 풀지 않는다: 작은 주점 이동은 장착 회전과 거의 같은 사진을 만들어 둘이 서로를 먹는다
pub const NP: usize = 8;

/// 사진 한 장: 줄인 회색(흐림), 집게 가림, 관절값
pub struct Shot {
    g: Vec<f32>,
    mask: Vec<bool>,
    q: [f64; 6],
}

/// 보정 값 → 로봇(관절 영점 · 카메라 회전) + 640 × 480 내부 파라미터
pub fn apply(r0: &Robot, p: &[f64; NP]) -> (Robot, kin::Intr) {
    let mut r = r0.clone();
    for k in 0..4 {
        r.joint_offset[k + 1] += p[k];
    }
    r.cam.rot = kin::mm(&r.cam.rot, &rot3(p[5], p[6], p[7]));
    let mut i = r0.intrinsics(640, 480);
    let s = p[4].exp();
    i.f *= s;
    i.fy *= s;
    (r, i)
}

/// 카메라 틀(MuJoCo: x 오른쪽, y 위, z 뒤) 작은 회전 rx · ry · rz(rad)
fn rot3(rx: f64, ry: f64, rz: f64) -> M3 {
    kin::mm(&kin::mm(&kin::axis_angle([1.0, 0.0, 0.0], rx), &kin::axis_angle([0.0, 1.0, 0.0], ry)), &kin::axis_angle([0.0, 0.0, 1.0], rz))
}

/// 640 × 480 RGB → 줄인 회색(4 × 4 평균 + 3 × 3 상자 흐림)
fn gray(rgb: &[u8], w: usize, h: usize) -> Vec<f32> {
    let (sx, sy) = (w / GW, h / GH);
    let mut g = vec![0f32; GW * GH];
    for v in 0..GH {
        for u in 0..GW {
            let mut s = 0f32;
            for y in v * sy..(v + 1) * sy {
                for x in u * sx..(u + 1) * sx {
                    let o = (y * w + x) * 3;
                    s += 0.299 * rgb[o] as f32 + 0.587 * rgb[o + 1] as f32 + 0.114 * rgb[o + 2] as f32;
                }
            }
            g[v * GW + u] = s / (sx * sy) as f32;
        }
    }
    let mut b = g.clone();
    for v in 1..GH - 1 {
        for u in 1..GW - 1 {
            let mut s = 0.0;
            for dy in 0..3 {
                for dx in 0..3 {
                    s += g[(v + dy - 1) * GW + u + dx - 1];
                }
            }
            b[v * GW + u] = s / 9.0;
        }
    }
    b
}

/// 사진(RGB, 4:3) + 관절값 → 보정용 장. 집게 화소(이웃 한 칸 넓힘)는 가린다
pub fn shot(robot: &Robot, grip: Option<&grip::Grip>, rgb: &[u8], w: usize, h: usize, q: &[f64; 6]) -> Result<Shot, String> {
    if w * 3 != h * 4 || w < GW {
        return Err(format!("보정 사진은 4:3 이어야 함({w}×{h})"));
    }
    let intr = robot.intrinsics(w, h);
    let mut ones = vec![1u16; w * h];
    if let Some(g) = grip {
        g.clear(robot, q, &intr, &mut ones);
    }
    let (sx, sy) = (w / GW, h / GH);
    let mut mask = vec![false; GW * GH];
    for v in 0..GH {
        for u in 0..GW {
            if ones[(v * sy + sy / 2) * w + u * sx + sx / 2] == 0 {
                for dv in v.saturating_sub(1)..(v + 2).min(GH) {
                    for du in u.saturating_sub(1)..(u + 2).min(GW) {
                        mask[dv * GW + du] = true;
                    }
                }
            }
        }
    }
    Ok(Shot { g: gray(rgb, w, h), mask, q: *q })
}

/// 사진 짝(i, j): 처음 로봇 자세로 고름(카메라 거리 · 시선 각), 사진마다 가까운 순으로 PAIRS_PER 개
fn pairs(r: &Robot, shots: &[Shot]) -> Vec<(usize, usize)> {
    let cams: Vec<kin::Pose> = shots.iter().map(|s| r.camera(&s.q)).collect();
    let mut out = vec![];
    for i in 0..cams.len() {
        let mut c: Vec<(f64, usize)> = (0..cams.len())
            .filter(|&j| j != i)
            .filter_map(|j| {
                let d = kin::norm(kin::sub(cams[i].p, cams[j].p));
                // 시선(−z 축) 사이 각
                let dot = -(0..3).map(|k| cams[i].r[k][2] * -cams[j].r[k][2]).sum::<f64>();
                (d >= PAIR_MIN && d <= PAIR_MAX && dot.clamp(-1.0, 1.0).acos() <= PAIR_ANG).then_some((d, j))
            })
            .collect();
        c.sort_by(|a, b| a.0.total_cmp(&b.0));
        // 너무 비슷한 짝만 모이지 않게 고른 짝 사이도 1 cm 넘게
        let mut took: Vec<usize> = vec![];
        for (_, j) in c {
            if took.len() >= PAIRS_PER {
                break;
            }
            if took.iter().all(|&t| kin::norm(kin::sub(cams[t].p, cams[j].p)) > 0.01) {
                took.push(j);
                out.push((i, j));
            }
        }
    }
    out
}

fn bilinear(g: &[f32], u: f64, v: f64) -> f32 {
    let (x0, y0) = (u.floor() as usize, v.floor() as usize);
    let (fx, fy) = ((u - x0 as f64) as f32, (v - y0 as f64) as f32);
    let a = g[y0 * GW + x0] * (1.0 - fx) + g[y0 * GW + x0 + 1] * fx;
    let b = g[(y0 + 1) * GW + x0] * (1.0 - fx) + g[(y0 + 1) * GW + x0 + 1] * fx;
    a * (1.0 - fy) + b * fy
}

/// 점수: 짝마다 책상 표본의 밝기 맞음(밝기 · 대비는 짝마다 중앙값 · 중앙 절대 편차로 맞춤, 차 2 에서 잘림)의 합. (점수, 표본 수).
/// 합이라 겹침을 줄여(사진 가장자리 · 물체 쪽 표본을 밀어내) 평균을 올리는 값은 이기지 못한다
fn score(r0: &Robot, p: &[f64; NP], shots: &[Shot], prs: &[(usize, usize)]) -> (f64, usize) {
    let (r, i640) = apply(r0, p);
    let intr = i640.scaled(GW as f64 / 640.0);
    let cams: Vec<kin::Pose> = shots.iter().map(|s| r.camera(&s.q)).collect();
    let parts: Vec<(f64, usize)> = prs
        .par_iter()
        .map(|&(i, j)| {
            let (a, b) = (&shots[i], &shots[j]);
            let (mut xa, mut xb) = (vec![], vec![]);
            for v in (1..GH - 1).step_by(STEP) {
                for u in (1..GW - 1).step_by(STEP) {
                    if a.mask[v * GW + u] {
                        continue;
                    }
                    let d = intr.ray(&cams[i], u as f64 + 0.5, v as f64 + 0.5);
                    if d[2] > -1e-3 {
                        continue;
                    }
                    let t = (kin::DESK_Z - cams[i].p[2]) / d[2];
                    if !(0.05..1.5).contains(&t) {
                        continue;
                    }
                    let x = [cams[i].p[0] + t * d[0], cams[i].p[1] + t * d[1], kin::DESK_Z];
                    let Some((uj, vj, _)) = intr.project(&cams[j], x) else { continue };
                    let (uj, vj) = (uj - 0.5, vj - 0.5);
                    if uj < 1.0 || vj < 1.0 || uj >= (GW - 2) as f64 || vj >= (GH - 2) as f64 || b.mask[vj as usize * GW + uj as usize] {
                        continue;
                    }
                    xa.push(a.g[v * GW + u]);
                    xb.push(bilinear(&b.g, uj, vj));
                }
            }
            let n = xa.len();
            if n < 50 {
                return (0.0, 0);
            }
            // 중앙값 · 중앙 절대 편차로 맞춘 밝기 차를 2 에서 자른 맞음(물체처럼 평면을 벗어난 화소는 0 에 머물러 대비가 큰 물체가 끌고 가지 않음)
            let (za, zb) = (robust_z(&mut xa), robust_z(&mut xb));
            let m: f64 = za.iter().zip(&zb).map(|(x, y)| (1.0 - (x - y).abs() as f64 / 2.0).max(0.0)).sum();
            (m, n)
        })
        .collect();
    let (s, n) = parts.iter().fold((0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    (s, n)
}

/// 좌표 하강: 값마다 ± 걸음, 나아지면 같은 쪽으로 더, 한 바퀴 동안 안 나아지면 걸음 절반
pub fn solve(r0: &Robot, shots: &[Shot]) -> ([f64; NP], serde_json::Value) {
    let prs = pairs(r0, shots);
    let mut p = [0f64; NP];
    let (mut best, n0) = score(r0, &p, shots, &prs);
    let start = best;
    let deg = std::f64::consts::PI / 180.0;
    let mut step = [1.0 * deg, 1.0 * deg, 1.0 * deg, 1.0 * deg, 0.02, 1.0 * deg, 1.0 * deg, 1.0 * deg];
    for _ in 0..24 {
        let mut improved = false;
        for k in 0..NP {
            for sgn in [1.0, -1.0] {
                let mut q = p;
                q[k] += sgn * step[k];
                let (s, _) = score(r0, &q, shots, &prs);
                if s > best * (1.0 + 1e-6) {
                    (best, p, improved) = (s, q, true);
                    loop {
                        let mut q2 = p;
                        q2[k] += sgn * step[k];
                        let (s2, _) = score(r0, &q2, shots, &prs);
                        if s2 > best * (1.0 + 1e-6) {
                            (best, p) = (s2, q2);
                        } else {
                            break;
                        }
                    }
                    break;
                }
            }
        }
        if !improved {
            step.iter_mut().for_each(|s| *s *= 0.5);
        }
    }
    let n1 = score(r0, &p, shots, &prs).1;
    let info = serde_json::json!({"frames": shots.len(), "pairs": prs.len(), "samples_before": n0, "samples_after": n1,
                                  "agree_before": start / n0.max(1) as f64, "agree_after": best / n1.max(1) as f64});
    (p, info)
}

/// 푼 값 → 보정 파일 JSON(관절 영점 · K · 카메라 장착 회전 · 지연)
pub fn to_json(r0: &Robot, p: &[f64; NP], lag: f64, info: serde_json::Value) -> serde_json::Value {
    let (r, i) = apply(r0, p);
    let c = &r.cam;
    let deg = 180.0 / std::f64::consts::PI;
    serde_json::json!({
        "joint_offset_rad": r.joint_offset,
        "cam_pos": c.pos,
        "cam_xyaxes": [c.rot[0][0], c.rot[1][0], c.rot[2][0], c.rot[0][1], c.rot[1][1], c.rot[2][1]],
        // OpenCV 화소 규칙(첫 화소 중심 = 0), 640 × 480
        "K": [[i.f, 0.0, i.cx - 0.5], [0.0, i.fy, i.cy - 0.5], [0.0, 0.0, 1.0]],
        "size": [640, 480],
        "cam_lag_s": lag,
        "base_z_m": r0.base_z,
        "hand_tilt_rad": r0.hand_tilt,
        "solve": {"joint_offset_deg_lift_elbow_wflex_wroll": [p[0] * deg, p[1] * deg, p[2] * deg, p[3] * deg],
                  "focal_scale": p[4].exp(), "cam_rot_deg": [p[5] * deg, p[6] * deg, p[7] * deg], "fit": info},
    })
}

/// 기본 보정 파일: 저장소 arm/calib/so101.json(빌드한 저장소 자리에서 그때그때 읽음: 다시 보정해도 다시 빌드할 필요 없음)
pub fn default_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("calib").join("so101.json")
}

/// 실물 팔의 모델 파일: 기본 보정의 받침 높이(base_z_m)에 서고 손이 hand_tilt_rad 만큼 기운 것. 보정이 없거나 0 이면 원본
pub fn real_xml() -> PathBuf {
    let xml = kin::robot_xml();
    let j = std::fs::read_to_string(default_path()).ok().and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok()).unwrap_or_default();
    let tilt = std::array::from_fn(|k| j["hand_tilt_rad"][k].as_f64().unwrap_or(0.0));
    kin::xml_at_base(&xml, j["base_z_m"].as_f64().unwrap_or(0.0), tilt).unwrap_or_else(|e| {
        eprintln!("{e}");
        xml
    })
}

/// 보정 파일이 없거나 자세가 모자랄 때 할 일
pub const NEXT: &str = "보정 파일이 없으면 먼저 되돌린다: 저장소의 것(`git checkout -- arm/calib/so101.json`)이나 앞 판(so101.json.bak_*). \
다시 풀려면 팔을 책상 위 여러 자세(높이 · 방향을 바꿔 20 곳 이상, 자세마다 1 초 멈춤)로 옮기는 동안 `pam-arm calib --live`(읽기만), \
이미 있는 기록이면 `pam-arm calib <기록 폴더>...`. 지금 보정에서 시작해 풀고, 앞 파일은 so101.json.bak_<시각> 으로 남긴다. 절차: docs/calibration.md";

pub const HELP: &str = "pam-arm calib <기록 폴더 | 장면.txt>... [--out <json>] [--robot <MJCF>] [--calib <시작 보정 json> | none]
pam-arm calib --live [--arm host:port] [--secs 180] [--out <json>]
  손목 사진의 책상 무늬가 사진끼리 맞도록 관절 영점(들기 · 팔꿈치 · 손목 굽힘 · 돌림) · 초점 · 카메라 장착 회전을 푼다.
  --live: 팔 서버(--arm 바탕 주소의 상태 · 카메라, 기본 실물 127.0.0.1:7755 · 7756, 쌍둥이 팔은 127.0.0.1:17755)에서 팔이 멈춘 사진(앞 사진과 관절 2 틱 안)만,
  앞에 고른 자세에서 2 cm 또는 5° 넘게 옮긴 자세마다 한 장씩 data/calib/rec_<시각>/ 에 기록(읽기만).
  30 Hz 데모 에피소드가 있으면 지연(cam_lag_s)도 0–0.4 s 에서 고른다. 장면(.txt)은 시뮬 확인용(장면의 arm_error 를 되찾는지).
  실물 기록은 --calib(기본 arm/calib/so101.json, none = 보정 없는 MJCF)에서 시작한다: 받침 높이 · 손 기울기 · 깊이 카메라의 K 와 자리는 풀지 않고 그 값을 그대로 쓴다.
  기본 --out: 실물 = arm/calib/so101.json(앞 파일은 so101.json.bak_<시각> 으로 남김), 장면 = data/sim/calib_<장면>.json";

use std::path::PathBuf;

/// 장면 파일의 `arm_error <들기> <팔꿈치> <손목 굽힘> <돌림> <카메라 rx> <ry> <rz>`(도): 진짜 팔이 MJCF 와 다른 만큼(시뮬 보정 시험)
pub fn arm_error(scene: &Path) -> Option<[f64; NP]> {
    let txt = std::fs::read_to_string(scene).ok()?;
    let l = txt.lines().find(|l| l.split_whitespace().next() == Some("arm_error"))?;
    let v: Vec<f64> = l.split_whitespace().skip(1).filter_map(|x| x.parse().ok()).collect();
    if v.len() < 7 {
        return None;
    }
    let r = std::f64::consts::PI / 180.0;
    Some([v[0] * r, v[1] * r, v[2] * r, v[3] * r, 0.0, v[4] * r, v[5] * r, v[6] * r])
}

/// 기록 장면들 → 보정용 장(관절이 멈춘 장면만: 앞뒤 장면과 관절 차 max 0.004 rad 안. 에피소드가 아니면 모두)
fn rec_shots(robot: &Robot, grip: Option<&grip::Grip>, items: &[source::Item], still: bool) -> Vec<Shot> {
    items
        .par_iter()
        .enumerate()
        .filter(|(i, it)| {
            // 이웃 장면이 0.5 초 안일 때만 움직임 판단에 씀: --live 기록은 멈춘 자세마다 한 장이라 이웃이 몇 초 떨어진 다른 자세다
            let near = |j: usize| if (items[j].t - it.t).abs() > 0.5 { 0.0 } else { (0..5).map(|k| (items[j].state[k] - it.state[k]).abs()).fold(0.0, f64::max) };
            let moving = (*i > 0 && near(i - 1) > 0.004) || (i + 1 < items.len() && near(i + 1) > 0.004);
            moving != still
        })
        .filter_map(|(_, it)| {
            let img = image::open(&it.jpg).ok()?.to_rgb8();
            shot(robot, grip, img.as_raw(), img.width() as usize, img.height() as usize, &kin::rec_to_rad(&it.state)).ok()
        })
        .collect()
}

/// 시작 보정: --calib 으로 준 것, `none` 이면 없음(MJCF 그대로), 안 줬으면 지금 보정 파일. 시뮬 장면은 MJCF 가 정답 팔이라 안 주면 없음.
/// 실물인데 지금 보정도 없으면 오류: 푸는 값은 몇 개뿐이라 받침 높이 0 · MJCF 화각이 그대로 새 보정에 들어간다
fn start_from(given: Option<&str>, scene: bool, now: PathBuf) -> Result<Option<PathBuf>, String> {
    match given {
        Some("none") => Ok(None),
        Some(c) => Ok(Some(c.into())),
        None if scene => Ok(None),
        None if now.is_file() => Ok(Some(now)),
        None => Err(format!("no calibration to start from ({}): restore it, or give --calib <json> (or --calib none for the bare MJCF)\nnext: {NEXT}", now.display())),
    }
}

/// `pam-arm calib …`
pub fn run(v: &[String], robot_xml: PathBuf) -> Result<(), String> {
    let opt = |k: &str| v.iter().position(|x| x == k).and_then(|i| v.get(i + 1)).cloned();
    let robot_xml = opt("--robot").map(PathBuf::from).unwrap_or(robot_xml);
    let mut r0 = kin::load(&robot_xml)?;
    // 푸는 값 밖의 것(깊이 카메라의 공장 내부 값 · 고정대 도면의 카메라 자리 · 받침 높이 · 손 기울기)은 시작 보정의 것이 그대로 남는다
    if let Some(c) = start_from(opt("--calib").as_deref(), v.iter().any(|a| a.ends_with(".txt")), default_path())? {
        r0.apply_calib(&c)?;
        eprintln!("시작 보정: {}", c.display());
    }
    let grip = grip::Grip::open(&r0, &robot_xml);
    let mut inputs: Vec<PathBuf> = vec![];
    let mut i = 1;
    while i < v.len() {
        match v[i].as_str() {
            "--out" | "--robot" | "--secs" | "--calib" | "--arm" => i += 1,
            "--live" => {
                let a = source::ArmAddr::from_args(v, source::REAL_ARM)?;
                let secs: f64 = opt("--secs").and_then(|x| x.parse().ok()).unwrap_or(180.0);
                inputs.push(record(&a.state, &a.camera, secs, &r0)?);
            }
            x if x.starts_with("--") => return Err(HELP.into()),
            x => inputs.push(x.into()),
        }
        i += 1;
    }
    if inputs.is_empty() {
        return Err(HELP.into());
    }
    let scene = inputs.len() == 1 && inputs[0].extension().is_some_and(|e| e == "txt");
    if scene {
        let sp = &inputs[0];
        let truth = arm_error(sp).unwrap_or([0.0; NP]);
        let shots = scene_shots(&r0, grip.as_ref(), &robot_xml, sp, &truth)?;
        let (p, info) = solve(&r0, &shots);
        {
            let (rt, it) = apply(&r0, &truth);
            // 시뮬 확인: 사진 가운데 · 네 귀 화소가 책상에 닿는 점이 믿는 카메라와 진짜 카메라에서 얼마나 다른지(mm), 보정 전 · 뒤
            for (nm, pp) in [("보정 전", [0.0; NP]), ("보정 뒤", p)] {
                let (rb, ib) = apply(&r0, &pp);
                let mut e = vec![];
                for sh in &shots {
                    let (ct, cb) = (rt.camera(&sh.q), rb.camera(&sh.q));
                    for (u, v) in [(320.0, 240.0), (80.0, 60.0), (560.0, 60.0), (80.0, 420.0), (560.0, 420.0)] {
                        let hit = |c: &kin::Pose, i: &kin::Intr| { let d = i.ray(c, u, v); let t = (kin::DESK_Z - c.p[2]) / d[2]; [c.p[0] + t * d[0], c.p[1] + t * d[1]] };
                        let (a, b) = (hit(&ct, &it), hit(&cb, &ib));
                        e.push(((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt() * 1000.0);
                    }
                }
                e.sort_by(|a, b| a.total_cmp(b));
                eprintln!("책상 점 차 {nm}: 중앙 {:.1} mm · p90 {:.1} mm", e[e.len() / 2], e[e.len() * 9 / 10]);
            }
        }
        let deg = 180.0 / std::f64::consts::PI;
        eprintln!("장면 arm_error(도): {:?}", truth.map(|x| (x * deg * 100.0).round() / 100.0));
        eprintln!("푼 값(도, 다섯째는 초점 배율 log): {:?}", p.iter().enumerate().map(|(k, x)| if k == 4 { (x * 1000.0).round() / 1000.0 } else { (x * deg * 100.0).round() / 100.0 }).collect::<Vec<_>>());
        let out = opt("--out").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(format!("data/sim/calib_{}.json", sp.file_stem().unwrap().to_string_lossy())));
        write(&out, &to_json(&r0, &p, 0.0, info))?;
        return Ok(());
    }
    // 실물 기록: 멈춘 장면으로 자세 · 내부 파라미터, 에피소드의 움직인 장면으로 지연
    let mut items = vec![];
    for r in &inputs {
        items.extend(source::load(r, 0.0)?);
    }
    // 깊이 카메라 기록: 깊이로 풂(무늬 없는 책상에서도)
    if items.iter().any(|it| source::depth_path(&it.jpg).exists()) {
        let out = opt("--out").map(PathBuf::from).unwrap_or_else(default_path);
        return crate::calib_depth::run(&r0, grip.as_ref(), &items, &out);
    }
    let shots = rec_shots(&r0, grip.as_ref(), &items, true);
    eprintln!("보정: 멈춘 사진 {} 장", shots.len());
    if shots.len() < 20 {
        return Err(format!("멈춘 사진이 {} 장뿐(20 장 이상 필요). next: {NEXT}", shots.len()));
    }
    let (p, info) = solve(&r0, &shots);
    let episodes: Vec<&PathBuf> = inputs.iter().filter(|r| r.join("meta.json").exists()).collect();
    let mut lag = kin::load(&robot_xml).ok().and_then(|mut r| r.apply_calib(&default_path()).ok().map(|_| r.cam_lag_s)).unwrap_or(0.0);
    if !episodes.is_empty() {
        let mut best = (f64::MIN, lag);
        for k in 0..=12 {
            let l = k as f64 / 30.0;
            let mut it = vec![];
            for e in &episodes {
                it.extend(source::load(e, l)?);
            }
            let mv = rec_shots(&r0, grip.as_ref(), &it, false);
            let prs = pairs(&r0, &mv);
            let (s, _) = score(&r0, &p, &mv, &prs);
            eprintln!("  지연 {l:.3} s: NCC {s:.4} ({} 장)", mv.len());
            if s > best.0 {
                best = (s, l);
            }
        }
        lag = best.1;
    }
    let out = opt("--out").map(PathBuf::from).unwrap_or_else(default_path);
    write(&out, &to_json(&r0, &p, lag, info))
}

/// 보정 파일을 쓴다. 있던 파일은 `<이름>.bak_<유닉스 ms>` 로 남기고, 임시 파일에 다 쓴 뒤 바꾼다
pub fn write(out: &Path, j: &serde_json::Value) -> Result<(), String> {
    if let Some(d) = out.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    let near = |tail: String| PathBuf::from(format!("{}{tail}", out.display()));
    if out.exists() {
        let bak = near(format!(".bak_{}", (source::now() * 1e3) as u64));
        std::fs::copy(out, &bak).map_err(|e| format!("{}: {e}", bak.display()))?;
        eprintln!("앞 보정: {}", bak.display());
    }
    let tmp = near(".tmp".into());
    std::fs::write(&tmp, serde_json::to_string_pretty(j).unwrap()).and_then(|_| std::fs::rename(&tmp, out)).map_err(|e| format!("{}: {e}", out.display()))?;
    eprintln!("보정 파일: {} · {}", out.display(), j["solve"]);
    Ok(())
}

/// 시뮬 확인: 장면 경로를 진짜 팔(MJCF + arm_error)로 그린 사진 3 장마다 하나와 MJCF 관절값
pub fn scene_shots(r0: &Robot, grip: Option<&grip::Grip>, robot_xml: &Path, scene: &Path, truth: &[f64; NP]) -> Result<Vec<Shot>, String> {
    let sc = sim::load_scene(scene)?;
    let (rt, _) = apply(r0, truth);
    let mut rd = sim::Renderer::new(robot_xml, 640, 480)?;
    let path = sim::path(r0, &sc);
    let mut out = vec![];
    for q in path.iter().step_by(3) {
        let s = rd.render(&rt, &sc, q);
        out.push(shot(r0, grip, &s.rgb, 640, 480, q)?);
    }
    Ok(out)
}

/// 실물에서 읽기만 해서 기록: 팔이 멈춘 사진(앞 사진과 관절 2 틱 안)을, 앞에 고른 자세에서 2 cm 또는 5° 넘게 옮긴 자세마다 한 장.
/// 관절값은 카메라 서버가 사진 시각에 맞춰 준 값(pos_at_frame), 없으면 서보 서버 상태. → 기록 폴더(steps.jsonl + f_<n>.jpg, 깊이 카메라면 d_<n>.u16: 사진에 맞춘 u16 mm)
fn record(servo: &str, camera: &str, secs: f64, r0: &Robot) -> Result<PathBuf, String> {
    let dir = PathBuf::from(format!("data/calib/rec_{}", source::now() as u64));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let mut st = source::StateReader::connect(servo).map_err(|e| format!("{servo}: {e}"))?;
    let (t0, mut prev, mut last): (f64, Option<Vec<f64>>, Option<kin::Pose>) = (source::now(), None, None);
    let mut steps = String::new();
    let mut n = 0usize;
    eprintln!("기록: {} 초 동안 팔을 여러 자세로 옮기며 자세마다 1 초씩 멈추세요 → {}", secs, dir.display());
    while source::now() - t0 < secs {
        let (jpg, pos, depth, _) = source::grab_frame(camera).map_err(|e| format!("{camera}: {e}"))?;
        let ticks = match pos {
            Some(p) => p,
            None => st.state().map_err(|e| format!("{servo}: {e}"))?,
        };
        let still = prev.as_ref().is_some_and(|p| p.iter().zip(&ticks).take(5).all(|(a, b)| (a - b).abs() <= 2.0));
        prev = Some(ticks.clone());
        if !still {
            continue;
        }
        let q = kin::ticks_to_rad(&ticks);
        let cam = r0.camera(&q);
        let far = last.as_ref().is_none_or(|l| {
            let tr: f64 = (0..3).map(|i| (0..3).map(|k| l.r[k][i] * cam.r[k][i]).sum::<f64>()).sum();
            kin::norm(kin::sub(l.p, cam.p)) > 0.02 || ((tr - 1.0) / 2.0).clamp(-1.0, 1.0).acos() > 5f64.to_radians()
        });
        if !far {
            continue;
        }
        last = Some(cam);
        std::fs::write(dir.join(format!("f_{n:05}.jpg")), &jpg).map_err(|e| e.to_string())?;
        if let Some(d) = depth {
            let b: Vec<u8> = d.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(dir.join(format!("d_{n:05}.u16")), b).map_err(|e| e.to_string())?;
        }
        let state = [q[0], q[1], q[2], q[3], q[4], kin::grip_norm_from_ticks(ticks[5])];
        steps += &format!("{}\n", serde_json::json!({"frame": n, "t": source::now(), "state": state}));
        n += 1;
        eprintln!("  자세 {n}");
    }
    std::fs::write(dir.join("steps.jsonl"), steps).map_err(|e| e.to_string())?;
    Ok(dir)
}

/// 중앙값을 빼고 중앙 절대 편차(×1.4826)로 나눈 값(순서는 그대로)
fn robust_z(x: &mut [f32]) -> Vec<f32> {
    let mut t = x.to_vec();
    let m = t.len() / 2;
    let med = *t.select_nth_unstable_by(m, |a, b| a.total_cmp(b)).1;
    for v in t.iter_mut() {
        *v = (*v - med).abs();
    }
    let mad = (*t.select_nth_unstable_by(m, |a, b| a.total_cmp(b)).1 * 1.4826).max(1.0);
    x.iter().map(|v| (v - med) / mad).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    /// 실물은 지금 보정에서 시작하고(풀지 않는 받침 높이 · K 가 그대로 남게), 쓰기 전의 파일이 남는다
    #[test]
    fn a_new_calibration_starts_from_the_old_one_and_keeps_it() {
        let d = std::env::temp_dir().join(format!("pam_calib_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let now = d.join("so101.json");
        assert!(start_from(None, false, now.clone()).is_err());
        assert_eq!(start_from(Some("none"), false, now.clone()), Ok(None));
        std::fs::write(&now, "앞").unwrap();
        assert_eq!(start_from(None, false, now.clone()), Ok(Some(now.clone())));
        assert_eq!(start_from(Some("x.json"), false, now.clone()), Ok(Some("x.json".into())));
        assert_eq!(start_from(None, true, now.clone()), Ok(None));

        let mut r = kin::load(&kin::robot_xml()).unwrap();
        r.apply_calib(&default_path()).unwrap();
        let j = to_json(&r, &[0.0; NP], r.cam_lag_s, serde_json::json!({}));
        assert!(r.base_z != 0.0 && j["base_z_m"] == serde_json::json!(r.base_z) && j["hand_tilt_rad"] == serde_json::json!(r.hand_tilt));
        write(&now, &j).unwrap();
        assert!(std::fs::read_to_string(&now).unwrap().contains("base_z_m"));
        let names: Vec<_> = std::fs::read_dir(&d).unwrap().map(|e| e.unwrap().path()).filter(|p| *p != now).collect();
        assert_eq!(names.len(), 1, "{names:?}");
        assert_eq!(std::fs::read_to_string(&names[0]).unwrap(), "앞");
        std::fs::remove_dir_all(&d).unwrap();
    }
}
