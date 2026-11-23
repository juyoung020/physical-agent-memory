//! FK 를 강한 사전으로 둔 가벼운 SLAM: 키프레임(카메라가 2 cm 또는 5° 넘게 움직임)마다 회색 사진 + 미터 깊이에서
//! RTAB-Map 특징(GFTT + BRIEF, `slam` 크레이트)을 뽑고, 겹치는 옛 키프레임과 시각 정합(PnP RANSAC + 두 장면 BA)을 FK 상대 자세를
//! 추측으로 해서 구한다. 그래프: 고정 뿌리(세계) → 키프레임마다 FK 자세 사전 링크(σ 1 cm · 1.5°), 키프레임 사이 시각 링크.
//! 시각 링크가 FK 상대 자세와 2 cm 또는 3° 넘게 다르면 버림(큰 차이 = 잘못 맞춤). GTSAM 식 가우스-뉴턴으로 풀고, 키프레임마다
//! 보정 ΔT = 최적 자세 · FK 자세⁻¹ 를 둔다. 장면 자세 = 가장 가까운 키프레임의 보정 · FK 자세.
//!
//! 좌표: slam 크레이트의 "몸체" = 카메라 광학 틀(x 오른쪽, y 아래, z 앞), 카메라 local = 단위.

use nalgebra::{Isometry3, Matrix3, Rotation3, Translation3, UnitQuaternion};
use slam::register::Tf;
use std::collections::BTreeMap;

pub type Pose = Isometry3<f64>;

/// PAM 카메라 자세(MuJoCo 틀: x 오른쪽, y 위, −z 앞) → 세계 ← 광학 틀
pub fn optical(cam: &kin::Pose) -> Pose {
    let r = cam.r;
    // 광학 틀 축 = MuJoCo 틀 축 × diag(1, −1, −1)
    let m = Matrix3::new(r[0][0], -r[0][1], -r[0][2], r[1][0], -r[1][1], -r[1][2], r[2][0], -r[2][1], -r[2][2]);
    Pose::from_parts(Translation3::new(cam.p[0], cam.p[1], cam.p[2]), UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(m)))
}
/// 세계 ← 광학 틀 → PAM 카메라 자세
pub fn from_optical(p: &Pose) -> kin::Pose {
    let m = p.rotation.to_rotation_matrix();
    let m = m.matrix();
    let r = [[m[(0, 0)], -m[(0, 1)], -m[(0, 2)]], [m[(1, 0)], -m[(1, 1)], -m[(1, 2)]], [m[(2, 0)], -m[(2, 1)], -m[(2, 2)]]];
    kin::Pose { p: [p.translation.x, p.translation.y, p.translation.z], r }
}

/// 두 자세 차(이동 mm, 회전 °)
pub fn diff(a: &Pose, b: &Pose) -> (f64, f64) {
    let d = a.inverse() * b;
    (d.translation.vector.norm() * 1000.0, d.rotation.angle().to_degrees())
}

pub fn camera(intr: &kin::Intr) -> slam::Camera {
    slam::Camera { fx: intr.f, fy: intr.fy, cx: intr.cx - 0.5, cy: intr.cy - 0.5, width: intr.w as u32, height: intr.h as u32, local: Pose::identity() }
}

pub fn params() -> slam::params::Params {
    let mut p = slam::params::Params::default();
    // 손목 카메라 근거리(0.08–0.6 m), 640×480: 특징 600, 짝 20 점 이상, 재투영 3 px
    p.set("Vis/MaxFeatures", "600");
    p.set("Vis/MinInliers", "20");
    p.set("Vis/PnPReprojError", "3");
    p.set("Vis/MinDepth", "0.08");
    p.set("Vis/MaxDepth", "0.6");
    p.set("Vis/CorGuessWinSize", "40");
    p
}

/// 장면 → slam 특징(깊이 m, 0 = 없음; mask 가 참인 화소는 깊이를 지워 특징에서 뺌)
pub fn features(ext: &slam::features::Extractor, rgb: &[u8], w: usize, h: usize, z: &[f32], intr: &kin::Intr, mask: &dyn Fn(usize, usize) -> bool) -> slam::Features {
    let mut gray = vec![0u8; w * h];
    let mut dmm = vec![0u16; w * h];
    for i in 0..w * h {
        let (r, g, b) = (rgb[i * 3] as u32, rgb[i * 3 + 1] as u32, rgb[i * 3 + 2] as u32);
        gray[i] = ((r * 299 + g * 587 + b * 114) / 1000) as u8;
        let zz = z[i];
        if zz > 0.0 && zz < 60.0 && !mask(i % w, i / w) {
            dmm[i] = (zz * 1000.0).round() as u16;
        }
    }
    let f = slam::Frame {
        id: 0,
        t: 0.0,
        gray,
        color: vec![],
        color_is_rgb: true,
        depth_mm: std::sync::Arc::new(dmm),
        depth_raw: std::sync::Arc::new(vec![]),
        depth_per_m: 1000.0,
        cam: camera(intr),
    };
    ext.extract(&f)
}

pub struct Kf {
    pub id: i32,
    pub fk: Pose,
    pub feats: slam::Features,
    pub cam: slam::Camera,
    pub q: [f64; 6],
    pub t: f64,
    pub src: String,
}

/// 시각 링크(키프레임 i → j): 정합 상대 자세, 안쪽 점, FK 상대 자세와의 차
pub struct VisLink {
    pub i: usize,
    pub j: usize,
    pub rel: Pose,
    pub inliers: usize,
    pub d_mm: f64,
    pub d_deg: f64,
}

/// 두 키프레임 정합(FK 상대 자세를 추측으로)
pub fn register(reg: &slam::register::RegistrationVis, a: &Kf, b: &Kf) -> Option<(Pose, usize)> {
    let guess = a.fk.inverse() * b.fk;
    let r = reg.compute(&a.feats, &b.feats, &a.cam, Some(guess));
    r.transform.map(|t| (t, r.inliers))
}

/// 겹칠 만한 짝: 카메라 거리 < 12 cm, 보는 방향 차 < 35°
pub fn overlaps(a: &Kf, b: &Kf) -> bool {
    let d = a.fk.translation.vector - b.fk.translation.vector;
    let za = a.fk.rotation * nalgebra::Vector3::z();
    let zb = b.fk.rotation * nalgebra::Vector3::z();
    d.norm() < 0.12 && za.dot(&zb).clamp(-1.0, 1.0).acos() < 35f64.to_radians()
}

fn inf(sig_t: f64, sig_r_deg: f64) -> [f64; 36] {
    let mut m = [0.0; 36];
    let r = sig_r_deg.to_radians();
    for k in 0..3 {
        m[k * 7] = 1.0 / (sig_t * sig_t);
        m[(k + 3) * 7] = 1.0 / (r * r);
    }
    m
}

/// FK 사전 + 시각 링크 그래프 최적화 → 키프레임마다 최적 자세(실패면 FK 그대로)
pub fn optimize(kfs: &[Kf], links: &[VisLink], sig_fk: (f64, f64), sig_vis: (f64, f64)) -> Vec<Pose> {
    let root = 1;
    let mut poses: BTreeMap<i32, [f32; 12]> = BTreeMap::new();
    poses.insert(root, Tf::from_pose(&Pose::identity()).0);
    let mut gl = vec![];
    for (k, f) in kfs.iter().enumerate() {
        let id = k as i32 + 2;
        poses.insert(id, Tf::from_pose(&f.fk).0);
        gl.push(slam::graph::Link { from: root, to: id, kind: slam::graph::link_type::NEIGHBOR, transform: Tf::from_pose(&f.fk).0, inf: inf(sig_fk.0, sig_fk.1) });
    }
    for l in links {
        gl.push(slam::graph::Link { from: l.i as i32 + 2, to: l.j as i32 + 2, kind: slam::graph::link_type::LOCAL_SPACE_CLOSURE, transform: Tf::from_pose(&l.rel).0, inf: inf(sig_vis.0, sig_vis.1) });
    }
    let p = slam::graph::OptimizerParams { iterations: 30, ..Default::default() };
    match slam::graph::optimize(root, &poses, &gl, &p) {
        Ok(o) if !o.poses.is_empty() => kfs
            .iter()
            .enumerate()
            .map(|(k, f)| o.poses.get(&(k as i32 + 2)).map(|t| Tf(*t).to_pose()).unwrap_or(f.fk))
            .map(|p| {
                // 뿌리가 단위가 아니면(게이지) 뿌리 기준으로
                let r = o.poses.get(&root).map(|t| Tf(*t).to_pose()).unwrap_or(Pose::identity());
                r.inverse() * p
            })
            .collect(),
        Ok(_) => kfs.iter().map(|f| f.fk).collect(),
        Err(e) => {
            eprintln!("graph: {e}");
            kfs.iter().map(|f| f.fk).collect()
        }
    }
}
