//! 예제 공용: 데모 에피소드 meta.json → 장면마다 카메라 자세(FK, 카메라 지연 보정) · 내부 파라미터.
#![allow(dead_code)]
use std::path::{Path, PathBuf};

pub const MJCF: &str = "~/skillarm/models/so101/so101_task_robot.xml";

pub fn home(p: &str) -> PathBuf {
    PathBuf::from(p.replacen('~', &std::env::var("HOME").unwrap_or_default(), 1))
}

pub fn robot() -> kin::Robot {
    let mut r = kin::load(&home(MJCF)).unwrap_or_else(|e| panic!("{e}"));
    r.attach_mesh_mm("gripper", "../accessories/c270_wrist_mount").unwrap_or_else(|e| panic!("{e}"));
    if let Ok(p) = std::env::var("PAM_CALIB") {
        r.apply_calib(Path::new(&p)).unwrap_or_else(|e| panic!("PAM_CALIB: {e}"));
    }
    r
}

/// kin 자세(OpenGL 카메라: x 오른쪽 · y 위 · z 뒤) → OpenCV T_wc 행 우선 4×4
pub fn twc(c: &kin::Pose) -> [f32; 16] {
    let r = c.r;
    let mut t = [0f32; 16];
    for i in 0..3 {
        t[i * 4] = r[i][0] as f32;
        t[i * 4 + 1] = -r[i][1] as f32;
        t[i * 4 + 2] = -r[i][2] as f32;
        t[i * 4 + 3] = c.p[i] as f32;
    }
    t[15] = 1.0;
    t
}

/// kin 내부 파라미터 → K 행 우선(화소 중심 = 칸 번호 + 0.5)
pub fn kmat(i: &kin::Intr) -> [f32; 9] {
    [i.f as f32, 0.0, i.cx as f32, 0.0, i.f as f32, i.cy as f32, 0.0, 0.0, 1.0]
}

pub struct Ep {
    pub dir: PathBuf,
    pub state: Vec<[f64; 6]>,
    pub phase: Vec<i64>,
    pub eraser_ctr: [f64; 2],
}

pub fn load_ep(dir: &Path) -> Ep {
    let m: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("meta.json")).unwrap()).unwrap();
    let state = m["state"].as_array().unwrap().iter().map(|s| {
        let a = s.as_array().unwrap();
        [0, 1, 2, 3, 4, 5].map(|k| a[k].as_f64().unwrap())
    }).collect();
    let phase = m["phase"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
    let eraser_ctr = [m["eraser_ctr"][0].as_f64().unwrap_or(0.0), m["eraser_ctr"][1].as_f64().unwrap_or(0.0)];
    Ep { dir: dir.to_path_buf(), state, phase, eraser_ctr }
}

/// 장면 step 의 카메라 자세(지연 lag 초 = 30 fps 칸 수로 반올림, PAM depthcmp 와 같음)
pub fn cam_at(r: &kin::Robot, ep: &Ep, step: usize, lag: f64) -> kin::Pose {
    let lagk = (lag * 30.0).round() as usize;
    let q = kin::rec_to_rad(&ep.state[step.saturating_sub(lagk)]);
    r.camera(&q)
}

pub fn rgb_path(ep: &Ep, step: usize) -> PathBuf {
    ep.dir.join(format!("rgb_{step:04}.jpg"))
}

pub fn load_rgb(p: &Path) -> (Vec<u8>, usize, usize) {
    let im = image::open(p).unwrap_or_else(|e| panic!("{}: {e}", p.display())).to_rgb8();
    let (w, h) = (im.width() as usize, im.height() as usize);
    (im.into_raw(), w, h)
}

/// 관절 속도(rad/s, 3 칸 차이, 손목 회전까지 5 관절 최대) — 흔들린 사진 거르기
pub fn speed(ep: &Ep, s: usize) -> f64 {
    let a = &ep.state[s.saturating_sub(3)];
    let b = &ep.state[s];
    let q0 = kin::rec_to_rad(a);
    let q1 = kin::rec_to_rad(b);
    (0..5).map(|k| (q1[k] - q0[k]).abs()).fold(0.0, f64::max) * 10.0
}

/// 대상 장면 + 앞선 장면에서 고른 키프레임(카메라 중심 최원점 표집, 시선 각 < max_deg, 거리 < max_m)
pub fn max_speed() -> f64 {
    std::env::var("DA3MV_MAX_SPEED").ok().and_then(|x| x.parse().ok()).unwrap_or(1e9)
}

pub fn pick_views(r: &kin::Robot, ep: &Ep, target: usize, k: usize, lag: f64, causal: bool) -> Vec<usize> {
    let ct = cam_at(r, ep, target, lag);
    let zt = kin::col(&ct.r, 2);
    let mut cand = vec![];
    for s in 0..ep.state.len() {
        if s == target || ep.phase[s] > 1 || (causal && s > target) || !rgb_path(ep, s).exists() || speed(ep, s) > max_speed() {
            continue;
        }
        let c = cam_at(r, ep, s, lag);
        let ang = kin::dot(zt, kin::col(&c.r, 2)).clamp(-1.0, 1.0).acos().to_degrees();
        if ang < 35.0 && kin::norm(kin::sub(c.p, ct.p)) < 0.20 {
            cand.push((s, c.p));
        }
    }
    let mut chosen = vec![(target, ct.p)];
    while chosen.len() < k && !cand.is_empty() {
        let (bi, bd) = cand
            .iter()
            .enumerate()
            .map(|(i, (_, p))| (i, chosen.iter().map(|(_, q)| kin::norm(kin::sub(*p, *q))).fold(f64::MAX, f64::min)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        if bd < 0.01 {
            break;
        }
        chosen.push(cand.remove(bi));
    }
    chosen.into_iter().map(|(s, _)| s).collect()
}
