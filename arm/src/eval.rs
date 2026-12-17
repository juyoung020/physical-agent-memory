//! 시뮬 깊이 평가: 깊이 공급자(모델)가 낸 깊이(뷰어에 보내는 그대로, 책상 평면 배율 포함)를 시뮬 정답 깊이와 화소마다 비교한다.
//! `scale_aligned_all` 은 장면마다 정답으로 배율을 맞춘 값(모델 모양의 상한, 실물에서는 못 씀)
//! 화소는 정답 깊이로 되살린 세계 높이로 나눈다: 책상(책상 위 5 mm 안) · 물체(그 위). 집게(카메라 0.12 m 안)는 뺀다.
use kin::{Intr, Pose};

#[derive(Default, Clone)]
pub struct Acc {
    pub n: u64,
    abs_rel: f64,
    abs_mm: f64,
    sq_mm: f64,
    d1: u64,
    d05: u64,
    errs: Vec<f32>,
}

impl Acc {
    pub fn add(&mut self, p: f64, g: f64) {
        let e = p - g;
        self.n += 1;
        self.abs_rel += e.abs() / g;
        self.abs_mm += e.abs() * 1000.0;
        self.sq_mm += (e * 1000.0).powi(2);
        if (p / g).max(g / p) < 1.25 {
            self.d1 += 1;
        }
        if (p / g).max(g / p) < 1.05 {
            self.d05 += 1;
        }
        self.errs.push((e * 1000.0) as f32);
    }
    pub fn json(&self) -> serde_json::Value {
        if self.n == 0 {
            return serde_json::json!(null);
        }
        let n = self.n as f64;
        let mut a: Vec<f32> = self.errs.iter().map(|e| e.abs()).collect();
        a.sort_by(|x, y| x.partial_cmp(y).unwrap());
        let mut s = self.errs.clone();
        s.sort_by(|x, y| x.partial_cmp(y).unwrap());
        let q = |v: &[f32], f: f64| v[((v.len() - 1) as f64 * f) as usize] as f64;
        serde_json::json!({
            "pixels": self.n,
            "abs_rel": self.abs_rel / n,
            "mae_mm": self.abs_mm / n,
            "rmse_mm": (self.sq_mm / n).sqrt(),
            "median_abs_mm": q(&a, 0.5),
            "p90_abs_mm": q(&a, 0.9),
            "median_signed_mm": q(&s, 0.5),
            "delta1": self.d1 as f64 / n,
            "delta105": self.d05 as f64 / n,
        })
    }
}

/// 전체 · 책상 · 물체 + 장면마다 정답으로 배율 맞춘 뒤(정답/모델 중앙값을 곱함) 전체
#[derive(Default)]
pub struct DepthEval {
    /// 정답 깊이가 있는 화소(0.12 m 넘게) 가운데 깊이를 낸 몫을 재는 수
    pub gt_px: u64,
    pub all: Acc,
    pub desk: Acc,
    pub obj: Acc,
    pub aligned: Acc,
    pub ratios: Vec<f64>,
    pub frames: u64,
    /// 장마다 물체 배율(모델/정답 중앙값, 물체 화소 2000 개 이상일 때)
    pub obj_scale: Vec<Option<f64>>,
}

/// 물체 배율을 재는 최소 물체 화소 수
const WOB_PX: usize = 2000;

/// 장 사이 물체 배율 흔들림 |s_k / s_(k−1) − 1|(이웃 두 장 모두 잰 때만)
pub fn wobble(s: &[Option<f64>]) -> Vec<f64> {
    s.windows(2).filter_map(|w| Some((w[1]? / w[0]? - 1.0).abs())).collect()
}

/// 흔들림 목록 → {중앙 · p95 · 최대(%), 수}
pub fn wobble_json(w: &[f64]) -> serde_json::Value {
    if w.is_empty() {
        return serde_json::json!(null);
    }
    let mut a = w.to_vec();
    a.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let q = |f: f64| a[((a.len() - 1) as f64 * f) as usize] * 100.0;
    serde_json::json!({"median_pct": q(0.5), "p95_pct": q(0.95), "max_pct": q(1.0), "pairs": a.len()})
}

impl DepthEval {
    pub fn frame(&mut self, pred: &[u16], gt: &[u16], w: usize, h: usize, cam: &Pose, intr: &Intr) {
        self.frames += 1;
        let mut idx = vec![];
        let mut ratio = vec![];
        let mut objr = vec![];
        for v in 0..h {
            for u in 0..w {
                let i = v * w + u;
                let (p, g) = (pred[i] as f64 / 1000.0, gt[i] as f64 / 1000.0);
                if g < 0.12 || g > 1.2 {
                    continue;
                }
                self.gt_px += 1;
                if p <= 0.0 {
                    continue;
                }
                // 정답 깊이로 세계 높이(카메라 틀 MuJoCo: x 오른쪽, y 위, −z 앞)
                let ray = [(u as f64 + 0.5 - intr.cx) / intr.f * g, -(v as f64 + 0.5 - intr.cy) / intr.fy * g, -g];
                let wz = cam.p[2] + cam.r[2][0] * ray[0] + cam.r[2][1] * ray[1] + cam.r[2][2] * ray[2];
                let hgt = wz - kin::DESK_Z;
                self.all.add(p, g);
                if hgt < 0.005 {
                    self.desk.add(p, g);
                } else {
                    self.obj.add(p, g);
                    objr.push(p / g);
                }
                idx.push(i);
                ratio.push(g / p);
            }
        }
        self.obj_scale.push(if objr.len() >= WOB_PX {
            let k = objr.len() / 2;
            Some(*objr.select_nth_unstable_by(k, |a, b| a.total_cmp(b)).1)
        } else {
            None
        });
        if ratio.is_empty() {
            return;
        }
        let mut r = ratio.clone();
        r.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let s = r[r.len() / 2];
        self.ratios.push(s);
        for i in idx {
            self.aligned.add(pred[i] as f64 / 1000.0 * s, gt[i] as f64 / 1000.0);
        }
    }

    pub fn json(&self) -> serde_json::Value {
        let mut r = self.ratios.clone();
        r.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let q = |f: f64| if r.is_empty() { 0.0 } else { r[((r.len() - 1) as f64 * f) as usize] };
        serde_json::json!({
            "frames": self.frames,
            "coverage": if self.gt_px > 0 { self.all.n as f64 / self.gt_px as f64 } else { 0.0 },
            "all": self.all.json(),
            "desk": self.desk.json(),
            "objects": self.obj.json(),
            "scale_aligned_all": self.aligned.json(),
            "scale_gt_over_pred": {"p10": q(0.1), "median": q(0.5), "p90": q(0.9)},
            "wobble": wobble_json(&wobble(&self.obj_scale)),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wobble_skips_unmeasured_frames() {
        let w = wobble(&[Some(1.0), Some(1.1), None, Some(1.0), Some(0.9)]);
        assert_eq!(w.len(), 2);
        assert!((w[0] - 0.1).abs() < 1e-9 && (w[1] - 0.1).abs() < 1e-9);
        let j = wobble_json(&w);
        assert_eq!(j["pairs"], 2);
        assert!(wobble_json(&[]).is_null());
    }
}
