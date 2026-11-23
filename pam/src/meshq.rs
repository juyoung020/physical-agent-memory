//! 물체 메쉬(SAM 3D Objects, pam-infer "sam3d")를 장면 고리 밖에서: 굳은 물체마다 한 번(메쉬가 없을 때), 한 번에 하나.
//! 요청 = 그 키 사진 · 물체 마스크(사진 크기) · 깊이(미터, OpenCV z) · K · 카메라 자세 · 그때 물체 자세.
//! 결과 = 메쉬 틀(미터) 꼭짓점 · 면 · 면마다 관측/추정, 물체 자세 틀 ← 메쉬 틀 변환(물체가 옮겨지면 함께 따라감).

use kin::{M3, Pose, V3};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, Mutex};

/// 뷰어 · 물리 · 잡기용 메쉬 면 수 상한(sam3d README: ≤ 2k 면)
pub const MAX_FACES: usize = 2000;

pub struct Req {
    pub id: u32,
    pub rgb: Arc<Vec<u8>>,
    pub w: usize,
    pub h: usize,
    pub mask: Vec<u8>,
    pub depth: Vec<f32>,
    pub k: [f32; 9],
    /// 세계 ← OpenCV 카메라
    pub cam_cv: Pose,
    /// 그때 물체 자세(pos, yaw)
    pub obj: Pose,
}

pub struct Res {
    pub id: u32,
    pub verts: Vec<[f32; 3]>,
    pub faces: Vec<[u32; 3]>,
    pub measured: Vec<u8>,
    pub t_obj_mesh: Pose,
    pub ms: f64,
    pub err: Option<String>,
}

pub struct Worker {
    tx: SyncSender<Req>,
    rx: Receiver<Res>,
    /// 물체마다 마지막 요청 시각(실패하면 60 초 뒤 다시)
    pub asked: std::collections::HashMap<u32, f64>,
    pub busy: bool,
    pub done: u64,
    pub last_ms: f64,
}

fn tr(m: &M3) -> M3 {
    [[m[0][0], m[1][0], m[2][0]], [m[0][1], m[1][1], m[2][1]], [m[0][2], m[1][2], m[2][2]]]
}
pub fn inv(p: &Pose) -> Pose {
    let rt = tr(&p.r);
    Pose { p: kin::scale(kin::mv(&rt, p.p), -1.0), r: rt }
}
pub fn mul(a: &Pose, b: &Pose) -> Pose {
    Pose { p: kin::add(kin::mv(&a.r, b.p), a.p), r: kin::mm(&a.r, &b.r) }
}
/// MuJoCo 카메라(x 오른쪽, y 위, −z 앞) → OpenCV 카메라(x 오른쪽, y 아래, z 앞)
pub fn cam_cv(cam: &Pose) -> Pose {
    let r = cam.r;
    Pose { p: cam.p, r: [[r[0][0], -r[0][1], -r[0][2]], [r[1][0], -r[1][1], -r[1][2]], [r[2][0], -r[2][1], -r[2][2]]] }
}
pub fn obj_pose(o: &memory::Object) -> Pose {
    let (s, c) = o.yaw.sin_cos();
    Pose { p: o.pos, r: [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]] }
}

impl Worker {
    pub fn start(model: Arc<Mutex<pam_infer::Model>>) -> Worker {
        let (tx, rx_req) = sync_channel::<Req>(1);
        let (tx_res, rx) = sync_channel::<Res>(4);
        std::thread::Builder::new()
            .name("sam3d".into())
            .spawn(move || {
                while let Ok(r) = rx_req.recv() {
                    let t0 = std::time::Instant::now();
                    let out = model.lock().unwrap().object_mesh(&r.rgb, r.w, r.h, &r.mask, Some(&r.depth), &r.k);
                    let ms = t0.elapsed().as_secs_f64() * 1e3;
                    let res = match out {
                        Ok(m) => {
                            // 메쉬 틀(미터) = scale · 모델 단위, 세계 ← 메쉬 = 세계 ← 카메라 · [R | t]
                            let t = &m.t_cam_obj;
                            let rc: M3 = [
                                [t[0] as f64, t[1] as f64, t[2] as f64],
                                [t[4] as f64, t[5] as f64, t[6] as f64],
                                [t[8] as f64, t[9] as f64, t[10] as f64],
                            ];
                            let c_m = Pose { p: [t[3] as f64, t[7] as f64, t[11] as f64], r: rc };
                            let w_m = mul(&r.cam_cv, &c_m);
                            let o_m = mul(&inv(&r.obj), &w_m);
                            let s = m.scale;
                            let nf = m.faces.len();
                            let measured = if m.face_label.len() == nf {
                                m.face_label.clone()
                            } else if m.conf.len() == m.verts.len() {
                                // 표지가 없으면 꼭짓점 확신도(보이는 면 높음)로
                                m.faces.iter().map(|f| u8::from(f.iter().all(|&i| m.conf[i as usize] >= 0.5))).collect()
                            } else {
                                vec![0; nf]
                            };
                            // 줄이기는 sam3d 모듈 API(pam_s3d_simplify, 닫힘 유지): 꼭짓점 표지 = 관측 면에 닿으면 MEASURED,
                            // 줄인 뒤 면 표지 = 세 꼭짓점이 모두 MEASURED(sam3d.h 의 flabel 규칙)
                            let verts: Vec<[f32; 3]> = m.verts.iter().map(|v| [v[0] * s, v[1] * s, v[2] * s]).collect();
                            let mut lab = vec![pam_sam3d::INFERRED; verts.len()];
                            for (f, &fm) in m.faces.iter().zip(&measured) {
                                if fm != 0 {
                                    for &i in f {
                                        lab[i as usize] = pam_sam3d::MEASURED;
                                    }
                                }
                            }
                            let mut full = pam_sam3d::Mesh { verts, faces: m.faces, labels: lab };
                            let small = if full.faces.len() > MAX_FACES { full.simplify(MAX_FACES as i32).unwrap_or(full) } else { full };
                            let measured = small.faces.iter().map(|f| u8::from(f.iter().all(|&i| small.labels.get(i as usize) == Some(&pam_sam3d::MEASURED)))).collect();
                            Res { id: r.id, verts: small.verts, faces: small.faces, measured, t_obj_mesh: o_m, ms: t0.elapsed().as_secs_f64() * 1e3, err: None }
                        }
                        Err(e) => Res { id: r.id, verts: vec![], faces: vec![], measured: vec![], t_obj_mesh: r.obj, ms, err: Some(e) },
                    };
                    let _ = tx_res.try_send(res);
                }
            })
            .unwrap();
        Worker { tx, rx, asked: Default::default(), busy: false, done: 0, last_ms: 0.0 }
    }
    /// 이 물체 메쉬를 만들지(없고, 일꾼이 놀고, 60 초 안에 묻지 않았음)
    pub fn wants(&self, id: u32, has: bool, t: f64) -> bool {
        !has && !self.busy && self.asked.get(&id).is_none_or(|&t0| t - t0 > 60.0)
    }
    pub fn submit(&mut self, r: Req, t: f64) {
        let id = r.id;
        match self.tx.try_send(r) {
            Ok(()) => {
                self.busy = true;
                self.asked.insert(id, t);
            }
            Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => {}
        }
    }
    pub fn drain(&mut self) -> Vec<Res> {
        let mut v = vec![];
        while let Ok(r) = self.rx.try_recv() {
            self.busy = false;
            self.done += 1;
            self.last_ms = r.ms;
            v.push(r);
        }
        v
    }
}

/// 이진 PLY(꼭짓점 xyz float + rgb uchar, 면 list uchar int). `face_flag` 가 있으면 면마다 uchar measured 도
pub fn ply(verts: &[[f32; 3]], faces: &[[u32; 3]], rgb: [u8; 3], face_flag: Option<&[u8]>) -> Vec<u8> {
    let mut h = format!(
        "ply\nformat binary_little_endian 1.0\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement face {}\nproperty list uchar int vertex_indices\n",
        verts.len(),
        faces.len()
    );
    if face_flag.is_some() {
        h.push_str("property uchar measured\n");
    }
    h.push_str("end_header\n");
    let mut b = h.into_bytes();
    for v in verts {
        for x in v {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b.extend_from_slice(&rgb);
    }
    for (i, f) in faces.iter().enumerate() {
        b.push(3);
        for x in f {
            b.extend_from_slice(&(*x as i32).to_le_bytes());
        }
        if let Some(fl) = face_flag {
            b.push(fl[i]);
        }
    }
    b
}

/// 면 일부만(꼭짓점 다시 번호): 뷰어용 관측 면 · 추정 면 파일
pub fn subset(verts: &[[f32; 3]], faces: &[[u32; 3]], keep: impl Fn(usize) -> bool) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let mut map = vec![u32::MAX; verts.len()];
    let (mut vs, mut fs) = (vec![], vec![]);
    for (i, f) in faces.iter().enumerate() {
        if !keep(i) {
            continue;
        }
        let mut g = [0u32; 3];
        for k in 0..3 {
            let v = f[k] as usize;
            if map[v] == u32::MAX {
                map[v] = vs.len() as u32;
                vs.push(verts[v]);
            }
            g[k] = map[v];
        }
        fs.push(g);
    }
    (vs, fs)
}

/// 메쉬 주축(PCA) 크기(내림차순, m): sam3d 모듈 pam_s3d_extents
pub fn extent(verts: &[[f32; 3]], faces: &[[u32; 3]]) -> [f64; 3] {
    let mut m = pam_sam3d::Mesh { verts: verts.to_vec(), faces: faces.to_vec(), labels: vec![] };
    m.extents().map(|x| x as f64)
}

/// 메쉬 표면 점(세계): 꼭짓점 + 면 중심 — 잡기 후보 계산용
pub fn world_points(verts: &[[f32; 3]], faces: &[[u32; 3]], w_m: &Pose) -> Vec<V3> {
    let tp = |v: &[f32; 3]| kin::add(kin::mv(&w_m.r, [v[0] as f64, v[1] as f64, v[2] as f64]), w_m.p);
    let mut out: Vec<V3> = verts.iter().map(tp).collect();
    for f in faces {
        let c = [
            (verts[f[0] as usize][0] + verts[f[1] as usize][0] + verts[f[2] as usize][0]) / 3.0,
            (verts[f[0] as usize][1] + verts[f[1] as usize][1] + verts[f[2] as usize][1]) / 3.0,
            (verts[f[0] as usize][2] + verts[f[1] as usize][2] + verts[f[2] as usize][2]) / 3.0,
        ];
        out.push(tp(&c));
    }
    out
}
