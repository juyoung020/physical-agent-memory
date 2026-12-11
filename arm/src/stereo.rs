//! 다시점 보정: 팔 자세(FK)를 아는 지난 사진들과 평면 쓸기 스테레오로 모델 깊이를 고친다. 계산은 GPU(`gpu::Stereo`, gpu/cuda/stereo.cu).
//!
//! 1. 지난 사진 가운데 기준선 1.5–7 cm · 시선 차 25° 안인 것을 최대 [`gpu::NB`] 장 고른다(여기, CPU: 자세만 본다).
//! 2. 반 해상도 화소마다 모델 깊이 × [0.45, 1.3] 를 역깊이 61 칸으로 쓸며 5 × 5 NCC(이웃 평균, 가장 나쁜 이웃 하나 뺌)로
//!    맞는 깊이를 찾는다. 높은 NCC · 단봉우리만 믿고, 책상 평면보다 먼 답은 버리며, 평면 깊이 일치도가 최고와 거의 같으면 평면을 택한다.
//!    못 잰 곳은 1/4 해상도(넓은 조각, 약한 무늬)에서 한 번 더 잰다.
//! 3. 못 잰 화소의 배율: 둘레 5 × 5 칸의 믿을 표본 가운데 모델 깊이가 비슷한 것의 (스테레오 / 모델) 가중 평균,
//!    없으면 같은 매끄러운 면(모델 깊이로 나눔)의 직선 맞춤, 그것도 없으면 칸 배율.
//! 4. 책상 평면 조건: 평면보다 먼 깊이는 평면으로, 측정 없는 화소가 평면과 2.5 % 안이면 평면에 붙인다.
use std::collections::VecDeque;

/// 이웃 기준선 범위(m)
const BMIN: f64 = 0.015;
const BMAX: f64 = 0.07;

/// 기록된 사진: GPU 링 칸 번호 + 카메라 자세
struct Shot {
    slot: usize,
    cam: kin::Pose,
}

pub struct Stereo {
    gpu: Option<gpu::Stereo>,
    hist: VecDeque<Shot>,
    next: usize,
}

impl Stereo {
    pub fn new() -> Stereo {
        Stereo { gpu: None, hist: VecDeque::new(), next: 0 }
    }

    fn dev(&mut self, w: usize, h: usize) -> Result<&mut gpu::Stereo, String> {
        if self.gpu.as_ref().is_none_or(|g| g.size() != (w, h)) {
            self.gpu = None;
            self.hist.clear();
            self.gpu = Some(gpu::Stereo::new(w, h)?);
        }
        Ok(self.gpu.as_mut().unwrap())
    }

    /// 다음 링 칸(가장 오래된 기록을 덮는다)
    fn slot(&mut self) -> usize {
        let s = self.next;
        self.next = (self.next + 1) % gpu::HIST;
        if self.hist.len() >= gpu::HIST {
            self.hist.pop_front();
        }
        s
    }

    /// 사진 하나를 기록(깊이 없이도, 다음 사진의 이웃이 된다)
    pub fn observe(&mut self, rgb: &[u8], w: usize, h: usize, cam: &kin::Pose) -> Result<(), String> {
        self.dev(w, h)?;
        let s = self.slot();
        self.gpu.as_mut().unwrap().observe(rgb, s)?;
        self.hist.push_back(Shot { slot: s, cam: cam.clone() });
        Ok(())
    }

    /// 지금 사진(rgb, cam)과 모델 깊이 d(m, w × h)를 받아 고친 깊이로 바꾼다. 그 뒤 이 사진을 기록한다
    pub fn refine(&mut self, d: &mut [f32], rgb: &[u8], w: usize, h: usize, cam: &kin::Pose, intr: &kin::Intr) -> Result<(), String> {
        self.dev(w, h)?;
        let nb: Vec<gpu::Neighbor> = pick(&self.hist, cam).into_iter().map(|s| gpu::Neighbor { slot: s.slot, rel: rel(cam, &s.cam) }).collect();
        let s = self.slot();
        let g = self.gpu.as_mut().unwrap();
        if nb.is_empty() {
            g.observe(rgb, s)?;
        } else {
            let fr = gpu::Frame {
                r: [cam.r[0][0], cam.r[0][1], cam.r[0][2], cam.r[1][0], cam.r[1][1], cam.r[1][2], cam.r[2][0], cam.r[2][1], cam.r[2][2]],
                p: cam.p,
                kh: [(intr.f * 0.5) as f32, (intr.fy * 0.5) as f32, (intr.cx * 0.5 - 0.25) as f32, (intr.cy * 0.5 - 0.25) as f32],
                kq: [(intr.f * 0.25) as f32, (intr.fy * 0.25) as f32, (intr.cx * 0.25 - 0.375) as f32, (intr.cy * 0.25 - 0.375) as f32],
                kf: [intr.f as f32, intr.fy as f32, intr.cx as f32 - 0.5, intr.cy as f32 - 0.5],
                nb: &nb,
            };
            g.refine(d, rgb, s, &fr)?;
        }
        self.hist.push_back(Shot { slot: s, cam: cam.clone() });
        Ok(())
    }
}

/// 이웃 카메라 좌표 = Rn^T (R x + p - pn) = A x + b
fn rel(cam: &kin::Pose, n: &kin::Pose) -> [f32; 12] {
    let (r0, r1) = (&cam.r, &n.r);
    let mut out = [0f32; 12];
    for i in 0..3 {
        for j in 0..3 {
            out[3 * i + j] = (0..3).map(|k| r1[k][i] * r0[k][j]).sum::<f64>() as f32;
        }
    }
    let dp = [cam.p[0] - n.p[0], cam.p[1] - n.p[1], cam.p[2] - n.p[2]];
    for i in 0..3 {
        out[9 + i] = (0..3).map(|k| r1[k][i] * dp[k]).sum::<f64>() as f32;
    }
    out
}

/// 기준선 · 시선 차가 알맞은 이웃을 기준선이 서로 다르게 고른다
fn pick<'a>(hist: &'a VecDeque<Shot>, cam: &kin::Pose) -> Vec<&'a Shot> {
    let fwd = |c: &kin::Pose| [-c.r[0][2], -c.r[1][2], -c.r[2][2]];
    let f0 = fwd(cam);
    let mut c: Vec<(f64, &Shot)> = hist
        .iter()
        .filter_map(|s| {
            let b = ((s.cam.p[0] - cam.p[0]).powi(2) + (s.cam.p[1] - cam.p[1]).powi(2) + (s.cam.p[2] - cam.p[2]).powi(2)).sqrt();
            let f = fwd(&s.cam);
            let cosv = f[0] * f0[0] + f[1] * f0[1] + f[2] * f0[2];
            (b > BMIN && b < BMAX && cosv > 25f64.to_radians().cos()).then_some((b, s))
        })
        .collect();
    c.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    // 가장 긴 기준선부터, 이미 고른 것과 1.2 cm 넘게 떨어진 것만
    let mut out: Vec<&Shot> = vec![];
    for (_, s) in c {
        if out.len() >= gpu::NB {
            break;
        }
        let far = out.iter().all(|o| ((o.cam.p[0] - s.cam.p[0]).powi(2) + (o.cam.p[1] - s.cam.p[1]).powi(2) + (o.cam.p[2] - s.cam.p[2]).powi(2)).sqrt() > 0.012);
        if far {
            out.push(s);
        }
    }
    out
}
