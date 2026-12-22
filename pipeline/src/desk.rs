//! 책상 평면 재기(--floor-z 가 있는 팔 스트림): 받은 책상 높이는 처음 값일 뿐, 실제 책상(매트) 면은 깊이에서 잰다.
//!
//! 장면마다 깊이 점(DESK_STEP 화소 간격)을 지도 높이로 바꿔, 받은 높이 ±DESK_BAND 안에서 점이 모인 높이(1 mm 칸, 3 칸 창의 봉우리)
//! 중 점이 DESK_MIN_FRAC · DESK_MIN_N 넘는 가장 낮은 것을 그 장면의 책상 면으로 본다(물체 윗면은 책상보다 높다. 책상이 안 보이면 재지 않음).
//! 쓰는 높이 = 처음 DESK_HIST 장면 값의 중앙값, 그만큼 모이면 끝까지 그대로(따라가면 화면을 채운 것이 나무냐 매트냐에 따라 3–4 mm 오간다). 값이 DESK_WARM 장 넘게 모인 뒤에는 중앙값과 DESK_JUMP 넘게 다른 장면 값은 버린다
//! (큰 상자 윗면만 보이는 장면). 기울기는 같은 점에 평면을 맞춰 기록만 한다(지도 높이는 평면 하나의 z).
//! D435 로 잰 실물 매트는 −0.015 보다 약 6 mm 높다(lab PC, 2026-12-21): 고정 높이를 쓰면 책상 띠가 매트 점을 물체로 넣는다.
use crate::depth::Depth;
use crate::geom::{M3, V3};

/// 받은 높이에서 이만큼(m) 안의 점만 책상 후보
const DESK_BAND: f64 = 0.02;
/// 깊이 점 간격(화소)
const DESK_STEP: usize = 8;
/// 한 장면에서 책상으로 볼 최소 점 비율(깊이가 있는 점 중) · 최소 점 수
const DESK_MIN_FRAC: f64 = 0.15;
const DESK_MIN_N: usize = 150;
/// 중앙값을 내는 장면 수
const DESK_HIST: usize = 31;
/// 이만큼 모인 뒤에는 중앙값에서 DESK_JUMP(m) 넘게 벗어난 장면 값을 버림
const DESK_WARM: usize = 8;
const DESK_JUMP: f64 = 0.004;

/// 한 장면에서 본 것
#[derive(Clone, Copy, Debug, Default)]
pub struct Seen {
    /// 이 장면의 책상 면 높이(지도 z, 못 재면 None)
    pub z: Option<f64>,
    /// 책상 면 점 수 · 깊이가 있는 점 수
    pub n_desk: usize,
    pub n_valid: usize,
    /// 본 점 칸 수(깊이 유무 상관없이)
    pub n_samples: usize,
}

/// 책상이 보이는 장면: 깊이 범위 안의 점이 DESK_VIEW_FRAC 넘음. 실물 쉬는 자세는 카메라가 매트 위 약 8 cm 라
/// D435 최소 거리(약 17 cm)보다 가까워 깊이가 하나도 없다(cap260 처음 · 끝): 그동안 지도는 바뀌지 않는다
const DESK_VIEW_FRAC: f64 = 0.1;

impl Seen {
    pub fn in_view(&self) -> bool {
        self.n_valid as f64 >= DESK_VIEW_FRAC * self.n_samples.max(1) as f64
    }
}

pub struct Desk {
    /// 받은 책상 높이(스트림 세계 z, 기록용: 지도 높이 0 = 이 높이)
    base: f64,
    hist: Vec<f64>,
    tilt: Vec<f64>,
    z: Option<f64>,
    /// 마지막 장면에서 책상이 보였나(처음 장면 전 None)
    view: Option<bool>,
}

impl Desk {
    pub fn new(base: f64) -> Desk {
        Desk { base, hist: vec![], tilt: vec![], z: None, view: None }
    }

    /// 쓰는 책상 높이(지도 z): 잰 값, 아직 못 쟀으면 받은 높이(0)
    pub fn z(&self) -> f64 {
        self.z.unwrap_or(0.0)
    }

    /// 마지막 장면에서 책상이 보였나(아직 장면이 없으면 true)
    pub fn in_view(&self) -> bool {
        self.view.unwrap_or(true)
    }

    /// 장면 하나를 재어 넣는다. k = [fx, fy, cx, cy], r · pwc = 카메라 → 지도
    #[allow(clippy::too_many_arguments)]
    pub fn frame(&mut self, depth: &Depth, w: usize, h: usize, k: [f64; 4], r: &M3, pwc: &V3, min_d: f64, max_d: f64) -> Seen {
        let s = measure(depth, w, h, k, r, pwc, min_d, max_d);
        // 책상이 보이다 안 보이게 · 다시 보이게 바뀔 때 한 줄
        let v = s.1.in_view();
        if self.view != Some(v) {
            if !v {
                common::info!(
                    "desk not in view: depth on {:.0} % of the photo (the camera is nearer than the depth camera's minimum range, as at the rest pose, or looks away); the map does not change until the arm looks over the desk",
                    100.0 * s.1.n_valid as f64 / s.1.n_samples.max(1) as f64
                );
            } else if self.view.is_some() {
                common::info!("desk in view again (the map updates)");
            }
            self.view = Some(v);
        }
        if self.hist.len() < DESK_HIST
            && let Some((z, tilt)) = s.0.filter(|(z, _)| self.hist.len() < DESK_WARM || (z - median(&self.hist)).abs() <= DESK_JUMP)
        {
            self.hist.push(z);
            self.tilt.push(tilt);
            let m = median(&self.hist);
            self.z = Some(m);
            if self.hist.len() == DESK_HIST {
                common::info!(
                    "desk plane measured: z {:.1} mm in the stream frame (--floor-z {:.1} mm, {:+.1} mm), tilt {:.1}°, {} points, {} frames",
                    (self.base + m) * 1e3, self.base * 1e3, m * 1e3, median(&self.tilt), s.1.n_desk, self.hist.len()
                );
            }
        }
        s.1
    }
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    s[s.len() / 2]
}

/// 장면 하나의 (책상 높이, 기울기 °) 와 점 수
#[allow(clippy::too_many_arguments)]
fn measure(depth: &Depth, w: usize, h: usize, [fx, fy, cx, cy]: [f64; 4], r: &M3, pwc: &V3, min_d: f64, max_d: f64) -> (Option<(f64, f64)>, Seen) {
    let mut seen = Seen::default();
    let n_px = match depth {
        Depth::M(v) => v.len(),
        Depth::Raw { d, .. } => d.len(),
    };
    if w == 0 || n_px < w * h {
        return (None, seen);
    }
    // 지도 점(x, y, z), 책상 띠 안만
    let mut pts: Vec<V3> = vec![];
    for v in (DESK_STEP / 2..h).step_by(DESK_STEP) {
        for u in (DESK_STEP / 2..w).step_by(DESK_STEP) {
            seen.n_samples += 1;
            let z = depth.at(v * w + u) as f64;
            if !(z > min_d && z < max_d) {
                continue;
            }
            seen.n_valid += 1;
            let pc = [(u as f64 - cx) / fx * z, (v as f64 - cy) / fy * z, z];
            let q = [0, 1, 2].map(|i| r[i][0] * pc[0] + r[i][1] * pc[1] + r[i][2] * pc[2] + pwc[i]);
            if q[2].abs() < DESK_BAND {
                pts.push(q);
            }
        }
    }
    // 1 mm 칸, 3 칸 창의 봉우리(양옆 3 칸 안에서 가장 큼) 중 점이 충분한 가장 낮은 것
    let nb = (2.0 * DESK_BAND * 1e3) as usize;
    let mut bins = vec![0usize; nb];
    for q in &pts {
        bins[(((q[2] + DESK_BAND) * 1e3) as usize).min(nb - 1)] += 1;
    }
    let w3: Vec<usize> = (0..nb).map(|i| bins[i.saturating_sub(1)..(i + 2).min(nb)].iter().sum()).collect();
    let need = DESK_MIN_N.max((DESK_MIN_FRAC * seen.n_valid as f64) as usize);
    let peak = |i: usize| w3[i] >= need && (i.saturating_sub(3)..(i + 4).min(nb)).all(|j| w3[j] < w3[i] || (w3[j] == w3[i] && j >= i));
    let Some(i) = (0..nb).find(|&i| peak(i)) else { return (None, seen) };
    let c = (i as f64 + 0.5) * 1e-3 - DESK_BAND;
    let near: Vec<&V3> = pts.iter().filter(|q| (q[2] - c).abs() < 0.003).collect();
    seen.n_desk = near.len();
    let z = near.iter().map(|q| q[2]).sum::<f64>() / near.len() as f64;
    seen.z = Some(z);
    (Some((z, tilt_deg(&near))), seen)
}

/// 점들에 평면 z = a x + b y + c 를 맞춘 기울기(°)
fn tilt_deg(p: &[&V3]) -> f64 {
    let n = p.len() as f64;
    let m = [0, 1, 2].map(|i| p.iter().map(|q| q[i]).sum::<f64>() / n);
    let (mut sxx, mut sxy, mut syy, mut sxz, mut syz) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for q in p {
        let (x, y, z) = (q[0] - m[0], q[1] - m[1], q[2] - m[2]);
        (sxx, sxy, syy, sxz, syz) = (sxx + x * x, sxy + x * y, syy + y * y, sxz + x * z, syz + y * z);
    }
    let det = sxx * syy - sxy * sxy;
    if det.abs() < 1e-12 {
        return 0.0;
    }
    let a = (sxz * syy - syz * sxy) / det;
    let b = (syz * sxx - sxz * sxy) / det;
    (a * a + b * b).sqrt().atan().to_degrees()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 카메라가 0.35 m 위에서 똑바로 아래를 보고, 책상(매트)이 받은 높이보다 6 mm 위, 가운데에 높이 1 cm 넓은 물체
    #[test]
    fn finds_mat_above_given_floor() {
        let (w, h) = (640, 480);
        let k = [600.0, 600.0, 320.0, 240.0];
        // 카메라 z 앞 = 지도 −z, 카메라 x = 지도 x, 카메라 y(아래) = 지도 −y
        let r: M3 = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];
        let pwc = [0.0, 0.0, 0.35];
        let mut d = vec![0f32; w * h];
        for v in 0..h {
            for u in 0..w {
                // 가운데 물체(윗면 1.6 cm)가 화면 절반 넘게: 점은 더 많아도 낮은 매트가 책상
                let top = (100..540).contains(&u) && (60..420).contains(&v);
                d[v * w + u] = (0.35 - if top { 0.016 } else { 0.006 }) as f32;
            }
        }
        let mut desk = Desk::new(-0.015);
        let s = desk.frame(&Depth::M(d), w, h, k, &r, &pwc, 0.1, 1.2);
        assert!((desk.z() - 0.006).abs() < 0.0005, "{}", desk.z());
        assert!(s.n_desk > DESK_MIN_N && s.in_view() && desk.in_view());
        // DESK_HIST 장이 모인 뒤에는 화면이 다른 면(3 mm 위)으로 차도 그대로
        for i in 1..DESK_HIST + 40 {
            let z = if i < DESK_HIST { 0.344 } else { 0.341 };
            desk.frame(&Depth::M(vec![z; w * h]), w, h, k, &r, &pwc, 0.1, 1.2);
        }
        assert!((desk.z() - 0.006).abs() < 0.0005, "{}", desk.z());
        // 깊이가 없는 장면: 재지 않고 앞 값 그대로
        let s = desk.frame(&Depth::M(vec![0.0; w * h]), w, h, k, &r, &pwc, 0.1, 1.2);
        assert!(s.z.is_none() && (desk.z() - 0.006).abs() < 0.0005);
        assert!(!s.in_view() && !desk.in_view());
    }
}
