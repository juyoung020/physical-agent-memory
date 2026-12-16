//! DA3 깊이 공급자(`da3:<safetensors>`): Depth Anything 3 any-view(ViT-L)에 지난 사진들과 FK 카메라 자세를 함께 넣는다.
//!
//! 1. 사진마다 GPU 링 칸에 패치 행으로 기록한다(`gpu::Da3::put`).
//! 2. 지금 사진 + 지난 사진 가운데 바로 앞에 고른 장에서 2 cm(또는 6°) 넘게 움직인 장을 거슬러 올라가며 골라 8 장까지(48 장 안).
//! 3. 자세 부호(DA3 카메라 인코더 입력)를 붙여 한 번 돌려 지금 사진의 깊이를 얻는다. 배율은 임의라 책상 평면에 맞춘다(`depth.rs`, `#scale`).
//! 4. 맞춘 뒤 [`Da3Net::post`]: 책상보다 1 % 넘게 먼 깊이는 평면으로, 평면과 2.5 % 안은 평면 깊이로, 처리 크기(504 × 378)에서
//!    3×3 이웃 최대/최소 깊이 비가 1.03 을 넘는 화소(물체 가장자리에 걸친 점)와, 믿음 로짓이 그 장 책상 화소의 중앙값보다 3 넘게 낮은 화소
//!    (책상 너머 빈 곳 · 하늘처럼 모델이 모르는 곳)는 지운다.
//! 5. `+mvf`(다시점 일치 거르기): 지난 출력 6 장(2 장 간격)에 다시 투영해 2 장 이상과 깊이가 2 % 안에서 맞는 화소만 남긴다
//!    (책상 평면과 2 % 안인 화소는 늘 남김).
use std::collections::VecDeque;

/// 링 칸 수(지난 사진)
const SLOTS: usize = 48;
/// 고른 장 사이 최소 이동(m) · 회전(rad)
const GAP: f64 = 0.02;
const ROT: f64 = 6.0 * std::f64::consts::PI / 180.0;
/// 불연속 문턱(처리 크기 3×3 최대/최소 비 − 1)
const EDGE: f32 = 0.03;
/// 믿음 로짓(DA3 믿음 = 1 + exp(c))이 그 장 책상 화소의 중앙값보다 이만큼 낮으면 지운다(책상 너머 빈 곳 · 하늘처럼 모델이 모르는 곳)
const CONF: f32 = 3.0;
/// 평면 붙이기 · 자르기
const SNAP: f64 = 0.025;
const CLAMP: f64 = 0.01;
/// 다시점 일치 거르기: 이웃 수 · 간격(장) · 깊이 일치 · 필요한 일치 수 · 평면 남김
const MVF_NB: usize = 6;
const MVF_GAP: usize = 2;
const MVF_TAU: f64 = 0.02;
const MVF_M: usize = 2;
const MVF_DESK: f64 = 0.02;

type M4 = [[f64; 4]; 4];

/// MuJoCo 카메라(x 오른쪽, y 위, −z 앞) → OpenCV 세계 ← 카메라
fn cv(cam: &kin::Pose) -> M4 {
    let r = &cam.r;
    [[r[0][0], -r[0][1], -r[0][2], cam.p[0]], [r[1][0], -r[1][1], -r[1][2], cam.p[1]], [r[2][0], -r[2][1], -r[2][2], cam.p[2]], [0.0, 0.0, 0.0, 1.0]]
}

fn moved(a: &kin::Pose, b: &kin::Pose) -> bool {
    let d = ((a.p[0] - b.p[0]).powi(2) + (a.p[1] - b.p[1]).powi(2) + (a.p[2] - b.p[2]).powi(2)).sqrt();
    // 회전 차: tr(Aᵀ B) = 1 + 2 cos θ
    let tr: f64 = (0..3).map(|i| (0..3).map(|k| a.r[k][i] * b.r[k][i]).sum::<f64>()).sum();
    let th = ((tr - 1.0) / 2.0).clamp(-1.0, 1.0).acos();
    d >= GAP || th >= ROT
}

/// 화소마다 책상 평면까지의 광축 깊이(m, 안 닿으면 0). chain.cu plane 과 같은 식
pub fn plane(cam: &kin::Pose, intr: &kin::Intr, w: usize, h: usize) -> Vec<f64> {
    let mut out = vec![0.0; w * h];
    for v in 0..h {
        for u in 0..w {
            let r0 = (u as f64 + 0.5 - intr.cx) / intr.f;
            let r1 = -(v as f64 + 0.5 - intr.cy) / intr.fy;
            let dz = cam.r[2][0] * r0 + cam.r[2][1] * r1 - cam.r[2][2];
            if dz > -1e-3 {
                continue;
            }
            let t = (kin::DESK_Z - cam.p[2]) / dz;
            if t > 0.12 {
                out[v * w + u] = t;
            }
        }
    }
    out
}

struct Shot {
    slot: usize,
    cam: kin::Pose,
}

/// 지난 출력(다시점 일치 거르기용): 깊이 mm(거르기 전) · 카메라 · 내부 값
struct Out {
    d: Vec<u16>,
    cam: kin::Pose,
    intr: kin::Intr,
}

pub struct Da3Net {
    m: gpu::Da3,
    hist: VecDeque<Shot>,
    next: usize,
    mvf: bool,
    outs: VecDeque<Out>,
    /// 마지막 깊이의 불연속 표시 · 믿음 로짓
    edge: Vec<u8>,
    conf: Vec<f32>,
}

impl Da3Net {
    pub fn open(path: &str, w: usize, h: usize, mvf: bool) -> Result<Da3Net, String> {
        Ok(Da3Net { m: gpu::Da3::open(path, w, h, SLOTS)?, hist: VecDeque::new(), next: 0, mvf, outs: VecDeque::new(), edge: vec![], conf: vec![] })
    }

    pub fn size(&self) -> (usize, usize) {
        self.m.size()
    }

    /// 사진 하나를 링에 기록(깊이를 묻지 않는 사진도)
    pub fn observe(&mut self, rgb: &[u8], cam: &kin::Pose) -> Result<(), String> {
        let s = self.next;
        self.next = (self.next + 1) % SLOTS;
        if self.hist.len() >= SLOTS {
            self.hist.pop_front();
        }
        self.m.put(s, rgb)?;
        self.hist.push_back(Shot { slot: s, cam: cam.clone() });
        Ok(())
    }

    /// 지금 사진을 기록하고 함께 넣을 장을 골라 돌린다 → 모델 깊이(배율 임의, w × h). 불연속 표시는 [`Da3Net::post`] 가 쓴다
    pub fn model(&mut self, rgb: &[u8], cam: &kin::Pose, intr: &kin::Intr) -> Result<Vec<f32>, String> {
        self.observe(rgb, cam)?;
        let cur = self.hist.back().unwrap();
        let mut pick: Vec<&Shot> = vec![cur];
        for s in self.hist.iter().rev().skip(1) {
            if pick.len() >= gpu::da3::MAXV {
                break;
            }
            if moved(&pick.last().unwrap().cam, &s.cam) {
                pick.push(s);
            }
        }
        let slots: Vec<usize> = pick.iter().map(|s| s.slot).collect();
        let c2w: Vec<M4> = pick.iter().map(|s| cv(&s.cam)).collect();
        let (w, h) = self.m.size();
        let pe = gpu::da3::pose_encoding(&c2w, intr.f, intr.fy, w as f64, h as f64);
        let o = self.m.run(&slots, &pe, EDGE)?;
        self.edge = o.edge;
        self.conf = o.conf;
        Ok(o.depth)
    }

    /// 책상에 맞춘 깊이(mm)에 평면 자르기 · 붙이기 · 불연속 지우기(+ 다시점 일치 거르기)
    pub fn post(&mut self, d: &mut [u16], cam: &kin::Pose, intr: &kin::Intr) {
        let (w, h) = self.m.size();
        let pl = plane(cam, intr, w, h);
        // 믿음 기준: 책상 평면과 2.5 % 안인 화소의 믿음 로짓 중앙값
        let mut cd: Vec<f32> = (0..w * h).filter(|&i| d[i] > 0 && pl[i] > 0.0 && (d[i] as f64 / 1000.0 / pl[i] - 1.0).abs() < SNAP).filter_map(|i| self.conf.get(i).copied()).collect();
        let cmin = if cd.len() > 100 {
            let k = cd.len() / 2;
            *cd.select_nth_unstable_by(k, |a, b| a.total_cmp(b)).1 - CONF
        } else {
            f32::MIN
        };
        for i in 0..w * h {
            if d[i] == 0 {
                continue;
            }
            let mut z = d[i] as f64 / 1000.0;
            let p = pl[i];
            if p > 0.0 {
                z = z.min(p * (1.0 + CLAMP));
                if (z / p - 1.0).abs() < SNAP {
                    z = p;
                }
            }
            let drop = self.edge.get(i).is_some_and(|&e| e != 0) || self.conf.get(i).is_some_and(|&c| c < cmin);
            d[i] = if drop { 0 } else { (z * 1000.0).round().min(65535.0) as u16 };
        }
        if !self.mvf {
            return;
        }
        let raw = d.to_vec();
        let nb: Vec<&Out> = self.outs.iter().rev().step_by(MVF_GAP).take(MVF_NB).collect();
        if nb.len() >= MVF_M {
            for v in 0..h {
                for u in 0..w {
                    let i = v * w + u;
                    if d[i] == 0 || (pl[i] > 0.0 && (d[i] as f64 / 1000.0 / pl[i] - 1.0).abs() < MVF_DESK) {
                        continue;
                    }
                    let z = d[i] as f64 / 1000.0;
                    let c = [(u as f64 + 0.5 - intr.cx) / intr.f * z, -(v as f64 + 0.5 - intr.cy) / intr.fy * z, -z];
                    let x: [f64; 3] = std::array::from_fn(|k| cam.p[k] + cam.r[k][0] * c[0] + cam.r[k][1] * c[1] + cam.r[k][2] * c[2]);
                    let mut ok = 0;
                    for o in &nb {
                        let q: [f64; 3] = std::array::from_fn(|k| x[k] - o.cam.p[k]);
                        let xc: [f64; 3] = std::array::from_fn(|k| o.cam.r[0][k] * q[0] + o.cam.r[1][k] * q[1] + o.cam.r[2][k] * q[2]);
                        let zf = -xc[2];
                        if zf <= 0.05 {
                            continue;
                        }
                        let un = o.intr.f * xc[0] / zf + o.intr.cx;
                        let vn = -o.intr.fy * xc[1] / zf + o.intr.cy;
                        if un < 0.0 || vn < 0.0 || un >= w as f64 || vn >= h as f64 {
                            continue;
                        }
                        let dz = o.d[vn as usize * w + un as usize];
                        if dz > 0 && (dz as f64 / 1000.0 / zf - 1.0).abs() < MVF_TAU {
                            ok += 1;
                        }
                    }
                    if ok < MVF_M {
                        d[i] = 0;
                    }
                }
            }
        }
        if self.outs.len() >= MVF_NB * MVF_GAP + 1 {
            self.outs.pop_front();
        }
        self.outs.push_back(Out { d: raw, cam: cam.clone(), intr: intr.clone() });
    }
}
