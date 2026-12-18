//! 물체 모양 완성: 한쪽에서 본 물체 점(세계 좌표) → AdaPoinTr 로 채운 온전한 점 16,384 개(세계 좌표, 관측 점과 겹치게 정합).
//!
//! 중력 방향과 책상 높이는 FK 로 알려져 있어 위쪽과 물체 밑면은 정해진다. 남은 모르는 값(정준 틀 안의 방향 · 크기 정규화)은
//! 가설 몇 개(방향 yaws 개 × 크기 배율 scales)를 한 배치로 돌려, 관측 맞음 + 본 빈 곳 침범으로 고른다:
//!   점수 = 1000 · fit(관측 점 → 완성 점 평균 거리, m) + 40 · viol(완성 점 중 본 빈 곳 · 책상 아래 비율).
//! 고른 뒤 관측 점 → 완성 점 한쪽 ICP(닮음 변환, 가까운 90 %)로 관측 점과 겹치게 다듬고, 같은 점수가 나아질 때만 둔다.
//! 방향 가설은 관측 점 발자국(가로 분포)의 주축부터 고르게 놓는다. 빈 곳 여유는 8 mm + 잰 깊이의 5 %(모델 깊이는 장마다 1–2 cm 어긋남).
//! 다른 시점이 그 너머를 본 관측 점(깊이 번짐)은 입력에서 뺀다.
//! 고른 완성이 본 빈 곳을 채우면(둥근 물체: 머그 · 그릇 · 화분) 관측 점에 맞춘 세운 회전체([`revolve`])와 같은 점수로 견줘 나은 쪽을 둔다.
use crate::nn::{Grid, subsample};
use crate::{ADA_IN, ADA_OUT, Ada, Pinned, Score};
use std::path::Path;

/// 깊이가 있는 시점 하나: 세계 → 카메라(OpenCV: x 오른쪽, y 아래, z 앞) 회전 r(행 우선, 카메라 = r (p − c)), 카메라 중심 c,
/// 깊이 화소 기준 fx fy cx cy, 깊이 [dh][dw] m(0 = 없음)
#[derive(Clone)]
pub struct View {
    pub r: [[f32; 3]; 3],
    pub c: [f32; 3],
    pub k: [f32; 4],
    pub depth: std::sync::Arc<Vec<f32>>,
}

/// 완성 결과
#[derive(Clone, Debug)]
pub struct Shape {
    /// 세계 점 [16384]
    pub pts: Vec<[f32; 3]>,
    pub score: f32,
    pub fit_mm: f32,
    pub viol: f32,
    pub yaw_deg: f32,
    pub size_m: f32,
    /// ICP 로 다듬었나
    pub refined: bool,
    /// 세운 회전체(둥근 물체)로 채웠나
    pub rev: bool,
    pub ms: f64,
    /// 앞 모양을 다시 정합해 둔 것인가(complete_keep) · 그때 새 완성의 점수
    pub kept: bool,
    pub new_score: f32,
}

pub struct Opts {
    /// 정준 틀 방향 가설 수(360° / yaws 간격)
    pub yaws: usize,
    /// 크기 배율 가설
    pub scales: Vec<f32>,
    /// 빈 곳 여유(m)
    pub margin: f32,
    /// 끝 ICP 다듬기
    pub icp: bool,
    /// 빈 곳 여유의 깊이 비례 몫(여유 = margin + mrel · 잰 깊이)
    pub mrel: f32,
    /// 방향 가설을 관측 점 발자국의 주축에 맞춤
    pub pca: bool,
    /// 다른 시점에서 빈 곳으로 보인 관측 점(깊이 번짐) 빼기
    pub vfree: bool,
    /// 둥근 물체에 세운 회전체를 하나 더 만들어 견줌
    pub rev: bool,
}

impl Default for Opts {
    fn default() -> Self {
        Opts { yaws: 4, scales: vec![1.0], margin: 0.008, icp: true, mrel: 0.05, pca: true, vfree: true, rev: true }
    }
}

/// 고른 AdaPoinTr 완성이 본 빈 곳을 이 몫보다 많이 채웠을 때만 회전체와 견줌(잘 맞은 완성은 그대로)
const REV_VIOL: f32 = 0.05;

/// 새 완성이 앞 모양(다시 정합한 것)보다 점수가 이 몫 넘게 낮아야 바꿈
const KEEP_GAIN: f32 = 0.1;

/// 채점에 쓰는 관측 점 수 상한
const MAX_OBS: usize = 2048;
/// 한 번에 올리는 시점 수 상한
pub const MAX_VIEWS: usize = 8;

pub struct Completer {
    ada: Ada,
    score: Score,
    x: Pinned<f32>,
    out: Vec<f32>,
    pts: Vec<f32>,
    bad: Vec<u8>,
    pub opts: Opts,
}

/// 정준(y 위) → 세계(z 위)
const UP_Y: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]];

fn mm3(a: &[[f32; 3]; 3], b: &[[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let mut r = [[0f32; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    r
}

impl Completer {
    /// 모델(safetensors) · 배치 상한 maxb · 시점 깊이 크기 dw × dh
    pub fn open(model: &Path, maxb: usize, dw: usize, dh: usize) -> Result<Completer, String> {
        let ada = Ada::open(model, maxb)?;
        let score = Score::new(maxb, 1, MAX_OBS, MAX_VIEWS, dw, dh)?;
        Ok(Completer { ada, score, x: Pinned::new(maxb * ADA_IN * 3)?, out: vec![0.0; maxb * 2], pts: vec![0.0; ADA_OUT * 3], bad: vec![0; ADA_OUT], opts: Opts::default() })
    }

    pub fn dims(&self) -> (usize, usize) {
        (self.score.dw, self.score.dh)
    }

    /// 관측 점(세계, 물체 하나) · 그 물체를 본 시점들 · 책상 높이 → 완성 점(세계)
    pub fn complete(&mut self, obs: &[[f32; 3]], views: &[View], desk_z: f32) -> Result<Shape, String> {
        self.complete_keep(obs, views, desk_z, None)
    }

    /// complete 에 앞 모양 prev(지금 기억에 둔 채운 모양)를 함께: 앞 모양을 새 관측 점에 다시 정합(ICP)해 새 완성과 같은 점수로 견주고,
    /// 새 완성이 KEEP_GAIN 몫 넘게 낫지 않으면 다시 정합한 앞 모양을 낸다(`kept`). 모양은 새 증거가 뚜렷이 나을 때만 바뀐다
    pub fn complete_keep(&mut self, obs: &[[f32; 3]], views: &[View], desk_z: f32, prev: Option<&[[f32; 3]]>) -> Result<Shape, String> {
        let t0 = std::time::Instant::now();
        // 다른 시점이 그 너머(책상 · 뒤)를 본 관측 점은 깊이 번짐: 완성 입력에서 뺀다(절반 넘게 빠지면 그대로)
        let seen_ok;
        let obs = if self.opts.vfree {
            let dims = (self.score.dw, self.score.dh);
            seen_ok = obs.iter().filter(|p| !in_seen_free(p, views, dims, self.opts.margin, self.opts.mrel)).copied().collect::<Vec<_>>();
            if seen_ok.len() * 2 >= obs.len() && seen_ok.len() >= 16 { &seen_ok[..] } else { obs }
        } else {
            obs
        };
        let mut shape = self.complete_once(obs, views, desk_z)?;
        // 둥근 물체(머그 · 그릇 · 화분 · 깡통): AdaPoinTr(PCN 가중치)는 이런 모양을 배우지 않아 손잡이 · 열린 입에서 방향이 틀어지고
        // 본 빈 곳을 채운다. 고른 완성이 빈 곳을 REV_VIOL 넘게 채웠으면 세운 회전체(축 = 중력)를 하나 더 만들어 같은 점수로 견줌
        if self.opts.rev && shape.viol > REV_VIOL {
            let nv = views.len().min(MAX_VIEWS);
            if let Some(rp) = revolve(obs, desk_z) {
                let dims = (self.score.dw, self.score.dh);
                let sobs = subsample(obs, MAX_OBS, 5);
                let sc = |pts: &[[f32; 3]]| {
                    let (fit, viol) = score_cpu(&subsample(pts, 4096, 13), &sobs, &views[..nv], dims, desk_z, self.opts.margin, self.opts.mrel);
                    (1000.0 * fit + 40.0 * viol, fit, viol)
                };
                let (sa, ..) = sc(&shape.pts);
                let (sr, fr, vr) = sc(&rp);
                if sr < sa {
                    shape.pts = rp;
                    (shape.score, shape.fit_mm, shape.viol, shape.yaw_deg, shape.refined, shape.rev) = (sr, fr * 1000.0, vr, 0.0, false, true);
                }
            }
        }
        if let Some(prev) = prev.filter(|p| p.len() >= 32) {
            let nv = views.len().min(MAX_VIEWS);
            let dims = (self.score.dw, self.score.dh);
            let sobs = subsample(obs, MAX_OBS, 5);
            let sc = |pts: &[[f32; 3]]| {
                let (fit, viol) = score_cpu(&subsample(pts, 4096, 13), &sobs, &views[..nv], dims, desk_z, self.opts.margin, self.opts.mrel);
                (1000.0 * fit + 40.0 * viol, fit, viol)
            };
            let mut old = Shape { pts: prev.to_vec(), score: 0.0, fit_mm: 0.0, viol: 0.0, yaw_deg: 0.0, size_m: 0.0, refined: false, rev: shape.rev, ms: 0.0, kept: false, new_score: 0.0 };
            icp_onesided(&mut old, &sobs, &views[..nv], dims, desk_z, self.opts.margin, self.opts.mrel);
            let (sn, ..) = sc(&shape.pts);
            let (so, fo, vo) = sc(&old.pts);
            shape.new_score = sn;
            if sn > so * (1.0 - KEEP_GAIN) {
                (old.score, old.fit_mm, old.viol, old.new_score, old.kept) = (so, fo * 1000.0, vo, sn, true);
                shape = old;
            } else {
                shape.score = sn;
            }
        }
        shape.ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok(shape)
    }

    fn complete_once(&mut self, obs: &[[f32; 3]], views: &[View], desk_z: f32) -> Result<Shape, String> {
        if obs.len() < 16 {
            return Err("관측 점이 너무 적음".into());
        }
        // 입력 2,048 개: 많으면 고르고, 적으면 되풀어 채움
        let mut inp = subsample(obs, ADA_IN, 3);
        let n0 = inp.len();
        for i in n0..ADA_IN {
            inp.push(inp[i % n0]);
        }
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for p in &inp {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let top = hi[2].max(desk_z + 0.005);
        let ctr = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (desk_z + top) / 2.0];
        let size0 = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(top - desk_z).max(0.01);
        // 채점 관측 점 · 시점
        let sobs = subsample(obs, MAX_OBS, 5);
        let obs_flat: Vec<f32> = sobs.iter().flat_map(|p| *p).collect();
        let nv = views.len().min(MAX_VIEWS);
        let (dw, dh) = (self.score.dw, self.score.dh);
        let st = self.ada.stream();
        if nv > 0 {
            let mut vp = Vec::with_capacity(nv * 16);
            let mut dep = Vec::with_capacity(nv * dw * dh);
            for v in &views[..nv] {
                if v.depth.len() != dw * dh {
                    return Err(format!("시점 깊이 크기 {} ≠ {dw}×{dh}", v.depth.len()));
                }
                vp.extend(v.r.iter().flatten());
                vp.extend(v.c);
                vp.extend(v.k);
                dep.extend_from_slice(&v.depth);
            }
            self.score.views(st, 0, nv, &vp, &dep);
        }
        // 가설: 방향은 0° 부터, 또는 발자국(가로 점 분포) 주축부터 고르게
        let th0 = if self.opts.pca {
            let n = sobs.len().max(1) as f32;
            let (mx, my) = (sobs.iter().map(|p| p[0]).sum::<f32>() / n, sobs.iter().map(|p| p[1]).sum::<f32>() / n);
            let (mut sxx, mut syy, mut sxy) = (0f32, 0f32, 0f32);
            for p in &sobs {
                let (dx, dy) = (p[0] - mx, p[1] - my);
                sxx += dx * dx;
                syy += dy * dy;
                sxy += dx * dy;
            }
            0.5 * (2.0 * sxy).atan2(sxx - syy)
        } else {
            0.0
        };
        let mut hyp: Vec<(f32, f32, [[f32; 3]; 3])> = vec![];
        for yi in 0..self.opts.yaws {
            let th = th0 + yi as f32 * std::f32::consts::TAU / self.opts.yaws as f32;
            let (c, s) = (th.cos(), th.sin());
            let rz = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]];
            for &sf in &self.opts.scales {
                // 정준 → 세계: w = s · Rz · A · y + ctr
                let m = mm3(&rz, &UP_Y).map(|r| r.map(|v| v * sf * size0));
                hyp.push((th.to_degrees(), sf * size0, m));
            }
        }
        let maxb = self.ada.maxb;
        let mut best: Option<(f32, f32, f32, usize)> = None; // 점수, fit, viol, 가설
        let mut best_pts = vec![];
        for chunk in (0..hyp.len()).collect::<Vec<_>>().chunks(maxb) {
            let b = chunk.len();
            let mut xf = Vec::with_capacity(b * 12);
            for (j, &h) in chunk.iter().enumerate() {
                let m = &hyp[h].2;
                // 세계 → 정준: x = Mᵀ (p − ctr) / s²  (M = s · R, R 직교)
                let s2 = hyp[h].1 * hyp[h].1;
                let xs = &mut self.x[j * ADA_IN * 3..(j + 1) * ADA_IN * 3];
                for (i, p) in inp.iter().enumerate() {
                    let d = [p[0] - ctr[0], p[1] - ctr[1], p[2] - ctr[2]];
                    for a in 0..3 {
                        xs[i * 3 + a] = (m[0][a] * d[0] + m[1][a] * d[1] + m[2][a] * d[2]) / s2;
                    }
                }
                xf.extend(m.iter().flatten());
                xf.extend(ctr);
            }
            self.ada.upload(&self.x, b)?;
            self.ada.forward(b, false)?;
            let hobj = vec![0i32; b];
            self.score.run(st, self.ada.output_dev(), b, &xf, &hobj, 1, &obs_flat_padded(&obs_flat, MAX_OBS), &[sobs.len() as i32], &[0, nv as i32], desk_z,
                           self.opts.margin, self.opts.mrel, &mut self.out);
            self.ada.sync()?;
            let mut pick = None;
            for j in 0..b {
                let (fit, viol) = (self.out[j], self.out[b + j]);
                let sc = 1000.0 * fit + 40.0 * viol;
                if best.is_none_or(|bb| sc < bb.0) {
                    best = Some((sc, fit, viol, chunk[j]));
                    pick = Some(j);
                }
            }
            if let Some(j) = pick {
                self.score.take(st, j, &mut self.pts, &mut self.bad);
                self.ada.sync()?;
                best_pts = self.pts.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect::<Vec<_>>();
            }
        }
        let (sc, fit, viol, h) = best.ok_or("가설 없음")?;
        let mut shape = Shape { pts: best_pts, score: sc, fit_mm: fit * 1000.0, viol, yaw_deg: hyp[h].0, size_m: hyp[h].1, refined: false, rev: false, ms: 0.0, kept: false, new_score: 0.0 };
        if self.opts.icp {
            icp_onesided(&mut shape, &sobs, &views[..nv], (dw, dh), desk_z, self.opts.margin, self.opts.mrel);
        }
        Ok(shape)
    }
}

fn obs_flat_padded(v: &[f32], n: usize) -> Vec<f32> {
    let mut o = v.to_vec();
    o.resize(n * 3, 0.0);
    o
}

/// CPU 채점(ICP 뒤 견줌용, 장치 채점과 같은 식): fit = 관측 → 점 평균 거리, viol = 빈 곳 · 책상 아래 비율
pub fn score_cpu(pts: &[[f32; 3]], obs: &[[f32; 3]], views: &[View], dims: (usize, usize), desk_z: f32, margin: f32, mrel: f32) -> (f32, f32) {
    let g = Grid::new(pts, 0.01);
    let fit = obs.iter().map(|p| g.nearest(p).map_or(0.0, |x| x.1)).sum::<f32>() / obs.len().max(1) as f32;
    let bad = free_mask(pts, views, dims, desk_z, margin, mrel).iter().filter(|b| **b).count();
    (fit, bad as f32 / pts.len().max(1) as f32)
}

/// 점마다 본 빈 곳(어느 시점이 그 너머를 봄) · 책상 아래인가
fn free_mask(pts: &[[f32; 3]], views: &[View], dims: (usize, usize), desk_z: f32, margin: f32, mrel: f32) -> Vec<bool> {
    let (dw, dh) = dims;
    pts
        .iter()
        .map(|p| {
            if p[2] < desk_z - margin {
                return true;
            }
            views.iter().take(MAX_VIEWS).any(|v| {
                let d = [p[0] - v.c[0], p[1] - v.c[1], p[2] - v.c[2]];
                let cz = v.r[2][0] * d[0] + v.r[2][1] * d[1] + v.r[2][2] * d[2];
                if cz <= 0.01 {
                    return false;
                }
                let cx = v.r[0][0] * d[0] + v.r[0][1] * d[1] + v.r[0][2] * d[2];
                let cy = v.r[1][0] * d[0] + v.r[1][1] * d[1] + v.r[1][2] * d[2];
                let u = (v.k[0] * cx / cz + v.k[2]).round_ties_even();
                let w = (v.k[1] * cy / cz + v.k[3]).round_ties_even();
                if u < 0.0 || w < 0.0 || u >= dw as f32 || w >= dh as f32 {
                    return false;
                }
                let z = v.depth[w as usize * dw + u as usize];
                z > 0.0 && cz < z - margin - mrel * z
            })
        })
        .collect()
}

/// 점 p 가 어느 시점에서 잰 깊이보다 여유 넘게 카메라 쪽(그 시점이 p 너머를 봄 = 빈 곳)인가
fn in_seen_free(p: &[f32; 3], views: &[View], dims: (usize, usize), margin: f32, mrel: f32) -> bool {
    let (dw, dh) = dims;
    views.iter().take(MAX_VIEWS).any(|v| {
        let d = [p[0] - v.c[0], p[1] - v.c[1], p[2] - v.c[2]];
        let cz = v.r[2][0] * d[0] + v.r[2][1] * d[1] + v.r[2][2] * d[2];
        if cz <= 0.01 {
            return false;
        }
        let cx = v.r[0][0] * d[0] + v.r[0][1] * d[1] + v.r[0][2] * d[2];
        let cy = v.r[1][0] * d[0] + v.r[1][1] * d[1] + v.r[1][2] * d[2];
        let u = (v.k[0] * cx / cz + v.k[2]).round_ties_even();
        let w = (v.k[1] * cy / cz + v.k[3]).round_ties_even();
        if u < 0.0 || w < 0.0 || u >= dw as f32 || w >= dh as f32 {
            return false;
        }
        let z = v.depth[w as usize * dw + u as usize];
        z > 0.0 && cz < z - margin - mrel * z
    })
}

/// 세운 회전체: 관측 점 발자국에 원을 맞추고(대수 원 맞춤 + 벗어난 점 빼기), 높이 띠마다 반지름을 재어
/// 축이 중력 방향인 옆면 + 바닥(+ 윗면이 보이면 뚜껑)을 점 ADA_OUT 개로 만든다. 원에 잘 안 맞는 점(둥글지 않은 물체)이면 None
pub fn revolve(obs: &[[f32; 3]], desk_z: f32) -> Option<Vec<[f32; 3]>> {
    if obs.len() < 64 {
        return None;
    }
    let pts: Vec<[f64; 3]> = obs.iter().map(|p| p.map(|v| v as f64)).collect();
    let mut use_: Vec<bool> = vec![true; pts.len()];
    let (mut cx, mut cy, mut r) = (0.0, 0.0, 0.0);
    let mut mad = 0.0;
    for _ in 0..4 {
        // 대수 원 맞춤(Kasa): x² + y² + D x + E y + F = 0
        let mut a = [[0f64; 3]; 3];
        let mut b = [0f64; 3];
        let mut n = 0;
        for (p, _) in pts.iter().zip(&use_).filter(|x| *x.1) {
            let row = [p[0], p[1], 1.0];
            let rhs = -(p[0] * p[0] + p[1] * p[1]);
            for i in 0..3 {
                for j in 0..3 {
                    a[i][j] += row[i] * row[j];
                }
                b[i] += row[i] * rhs;
            }
            n += 1;
        }
        if n < 32 {
            return None;
        }
        let x = solve3(a, b)?;
        cx = -x[0] / 2.0;
        cy = -x[1] / 2.0;
        let r2 = cx * cx + cy * cy - x[2];
        if r2 <= 0.0 {
            return None;
        }
        r = r2.sqrt();
        let mut dev: Vec<f64> = pts.iter().map(|p| (((p[0] - cx).powi(2) + (p[1] - cy).powi(2)).sqrt() - r).abs()).collect();
        let mut sorted: Vec<f64> = dev.iter().zip(&use_).filter(|x| *x.1).map(|x| *x.0).collect();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        mad = sorted[sorted.len() / 2];
        let lim = (2.5 * 1.4826 * mad).max(0.003);
        for (u, d) in use_.iter_mut().zip(dev.iter_mut()) {
            *u = *d <= lim;
        }
    }
    // 둥근가: 반지름 1.5–15 cm, 원에서 벗어난 정도(중앙값)가 반지름의 12 % 안, 점이 원둘레 1/3 넘게 퍼짐
    if !(0.015..0.15).contains(&r) || mad > 0.12 * r {
        return None;
    }
    let mut bins = [false; 36];
    for (p, _) in pts.iter().zip(&use_).filter(|x| *x.1) {
        let a = (p[1] - cy).atan2(p[0] - cx);
        bins[(((a + std::f64::consts::PI) / std::f64::consts::TAU * 36.0) as usize).min(35)] = true;
    }
    if bins.iter().filter(|b| **b).count() < 12 {
        return None;
    }
    // 높이 띠(5 mm)마다 반지름(원에 맞는 점 거리의 중앙값), 점이 모자란 띠는 이웃에서
    let z0 = desk_z as f64;
    let mut zs: Vec<f64> = pts.iter().map(|p| p[2]).collect();
    zs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let top = zs[(zs.len() * 98 / 100).min(zs.len() - 1)];
    if top - z0 < 0.01 {
        return None;
    }
    let dz = 0.005;
    let nb = (((top - z0) / dz).ceil() as usize).max(1);
    let mut rs: Vec<Vec<f64>> = vec![vec![]; nb];
    for (p, _) in pts.iter().zip(&use_).filter(|x| *x.1) {
        let k = (((p[2] - z0) / dz).floor().max(0.0) as usize).min(nb - 1);
        rs[k].push(((p[0] - cx).powi(2) + (p[1] - cy).powi(2)).sqrt());
    }
    let bands: Vec<(f32, f32)> = rs
        .iter_mut()
        .map(|v| {
            if v.len() < 4 {
                return (f32::NAN, 0.0);
            }
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            (v[v.len() / 2] as f32, v.len() as f32)
        })
        .collect();
    let prof: Vec<f64> = smooth_profile(&bands)?.into_iter().map(|x| x as f64).collect();
    // 윗면: 꼭대기 1 cm 안에서 반지름 절반 안쪽에 점이 있으면 닫힌 뚜껑
    let lid = pts.iter().filter(|p| p[2] > top - 0.01 && ((p[0] - cx).powi(2) + (p[1] - cy).powi(2)).sqrt() < 0.5 * r).count() * 20 > pts.len();
    // 넓이에 맞춰 점 나눔: 옆면 띠마다 2πr dz, 바닥 · 뚜껑 πr²
    let side: f64 = prof.iter().map(|r| std::f64::consts::TAU * r * dz).sum();
    let disc = |r: f64| std::f64::consts::PI * r * r;
    let total = side + disc(prof[0]) + if lid { disc(prof[nb - 1]) } else { 0.0 };
    let mut out: Vec<[f32; 3]> = Vec::with_capacity(ADA_OUT);
    let golden = std::f64::consts::PI * (3.0 - 5f64.sqrt());
    for (i, &rr) in prof.iter().enumerate() {
        let k = ((ADA_OUT as f64) * std::f64::consts::TAU * rr * dz / total).round() as usize;
        for j in 0..k {
            let a = j as f64 * std::f64::consts::TAU / k as f64 + i as f64 * 0.37;
            let z = z0 + (i as f64 + (j as f64 * 0.618).fract()) * dz;
            out.push([(cx + rr * a.cos()) as f32, (cy + rr * a.sin()) as f32, z.min(top) as f32]);
        }
    }
    let mut cap = |rr: f64, z: f64, k: usize| {
        for j in 0..k {
            let rho = rr * ((j as f64 + 0.5) / k as f64).sqrt();
            let a = j as f64 * golden;
            out.push([(cx + rho * a.cos()) as f32, (cy + rho * a.sin()) as f32, z as f32]);
        }
    };
    cap(prof[0], z0, (ADA_OUT as f64 * disc(prof[0]) / total) as usize);
    if lid {
        cap(prof[nb - 1], top, (ADA_OUT as f64 * disc(prof[nb - 1]) / total) as usize);
    }
    out.truncate(ADA_OUT);
    while out.len() < ADA_OUT {
        let p = out[out.len() % out.len().max(1)];
        out.push(p);
    }
    Some(out)
}

/// 회전체 반지름 곡선: 높이 칸마다 (잰 반지름, 점 수)(점이 모자란 칸은 NaN) → 칸마다 매끈한 반지름.
/// 반지름 = 높이의 1 차식 하나(곧은 옆면 · 원뿔대: 점 수 무게 최소 제곱, 크게 벗어난 칸을 빼고 한 번 더). 칸마다 따로 재면 모델 깊이
/// 잡음이 높이마다 반지름을 흔들어 옆면에 가로 고리(골)가 생기고, 2 차식은 컵 배가 부푼 항아리가 된다. 잰 반지름 범위 밖으로는 나가지 않는다
pub fn smooth_profile(bins: &[(f32, f32)]) -> Option<Vec<f32>> {
    let n = bins.len();
    let known: Vec<(f64, f64, f64)> = bins.iter().enumerate().filter(|(_, b)| !b.0.is_nan() && b.1 > 0.0).map(|(i, b)| (i as f64, b.0 as f64, b.1 as f64)).collect();
    if known.is_empty() {
        return None;
    }
    let (lo, hi) = known.iter().fold((f64::MAX, f64::MIN), |a, k| (a.0.min(k.1), a.1.max(k.1)));
    // 무게 최소 제곱 r = a + b z(칸이 하나면 상수)
    let fit = |use_: &[bool]| -> (f64, f64) {
        let (mut sw, mut sz, mut sr, mut szz, mut szr) = (0f64, 0f64, 0f64, 0f64, 0f64);
        for (&(z, r, w), _) in known.iter().zip(use_).filter(|x| *x.1) {
            (sw, sz, sr, szz, szr) = (sw + w, sz + w * z, sr + w * r, szz + w * z * z, szr + w * z * r);
        }
        let d = sw * szz - sz * sz;
        if d.abs() < 1e-9 * sw * sw.max(1.0) { (sr / sw, 0.0) } else { let b = (sw * szr - sz * sr) / d; ((sr - b * sz) / sw, b) }
    };
    let mut c = fit(&vec![true; known.len()]);
    let res: Vec<f64> = known.iter().map(|k| (k.1 - (c.0 + c.1 * k.0)).abs()).collect();
    let mut s = res.clone();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let lim = (2.5 * 1.4826 * s[s.len() / 2]).max(0.002);
    let keep: Vec<bool> = res.iter().map(|&r| r <= lim).collect();
    if keep.iter().any(|&k| k) {
        c = fit(&keep);
    }
    Some((0..n).map(|i| (c.0 + c.1 * i as f64).clamp(lo, hi) as f32).collect())
}

/// 3×3 연립(가우스 소거, 부분 피벗)
fn solve3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for c in 0..3 {
        let p = (c..3).max_by(|&i, &j| a[i][c].abs().partial_cmp(&a[j][c].abs()).unwrap())?;
        if a[p][c].abs() < 1e-12 {
            return None;
        }
        a.swap(c, p);
        b.swap(c, p);
        for r in 0..3 {
            if r != c {
                let f = a[r][c] / a[c][c];
                for k in 0..3 {
                    a[r][k] -= f * a[c][k];
                }
                b[r] -= f * b[c];
            }
        }
    }
    Some([b[0] / a[0][0], b[1] / a[1][1], b[2] / a[2][2]])
}

/// 3×3 대칭 행렬의 고유 분해(야코비): (고윳값, 열 = 고유 벡터)
fn eig_sym(a: [[f64; 4]; 4]) -> ([f64; 4], [[f64; 4]; 4]) {
    let mut a = a;
    let mut v = [[0f64; 4]; 4];
    for i in 0..4 {
        v[i][i] = 1.0;
    }
    for _ in 0..50 {
        let mut off = 0.0;
        for p in 0..4 {
            for q in p + 1..4 {
                off += a[p][q] * a[p][q];
            }
        }
        if off < 1e-24 {
            break;
        }
        for p in 0..4 {
            for q in p + 1..4 {
                if a[p][q].abs() < 1e-30 {
                    continue;
                }
                let th = 0.5 * (a[q][q] - a[p][p]) / a[p][q];
                let t = th.signum() / (th.abs() + (th * th + 1.0).sqrt());
                let t = if th == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..4 {
                    let (akp, akq) = (a[k][p], a[k][q]);
                    a[k][p] = c * akp - s * akq;
                    a[k][q] = s * akp + c * akq;
                }
                for k in 0..4 {
                    let (apk, aqk) = (a[p][k], a[q][k]);
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                for k in 0..4 {
                    let (vkp, vkq) = (v[k][p], v[k][q]);
                    v[k][p] = c * vkp - s * vkq;
                    v[k][q] = s * vkp + c * vkq;
                }
            }
        }
    }
    ([a[0][0], a[1][1], a[2][2], a[3][3]], v)
}

/// 닮음 변환(s, R, t): |s R src + t − dst|² 최소(Horn 사원수)
pub fn similarity(src: &[[f64; 3]], dst: &[[f64; 3]]) -> (f64, [[f64; 3]; 3], [f64; 3]) {
    let n = src.len().max(1) as f64;
    let ms = [0, 1, 2].map(|k| src.iter().map(|p| p[k]).sum::<f64>() / n);
    let md = [0, 1, 2].map(|k| dst.iter().map(|p| p[k]).sum::<f64>() / n);
    let mut m = [[0f64; 3]; 3];
    let (mut ss, mut sd) = (0.0, 0.0);
    for (a, b) in src.iter().zip(dst) {
        let a = [a[0] - ms[0], a[1] - ms[1], a[2] - ms[2]];
        let b = [b[0] - md[0], b[1] - md[1], b[2] - md[2]];
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] += a[i] * b[j];
            }
        }
        ss += a.iter().map(|x| x * x).sum::<f64>();
        sd += b.iter().map(|x| x * x).sum::<f64>();
    }
    let (sxx, sxy, sxz, syx, syy, syz, szx, szy, szz) = (m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2], m[2][0], m[2][1], m[2][2]);
    let nmat = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ];
    let (ev, vecs) = eig_sym(nmat);
    let bi = (0..4).max_by(|&a, &b| ev[a].partial_cmp(&ev[b]).unwrap()).unwrap();
    let q = [vecs[0][bi], vecs[1][bi], vecs[2][bi], vecs[3][bi]];
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    let r = [
        [w * w + x * x - y * y - z * z, 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), w * w - x * x + y * y - z * z, 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), w * w - x * x - y * y + z * z],
    ];
    let _ = sd;
    // 크기: Σ bᵢ · R aᵢ / Σ |aᵢ|²
    let mut num = 0.0;
    for (a, b) in src.iter().zip(dst) {
        let a = [a[0] - ms[0], a[1] - ms[1], a[2] - ms[2]];
        let b = [b[0] - md[0], b[1] - md[1], b[2] - md[2]];
        let ra = [0, 1, 2].map(|i| r[i][0] * a[0] + r[i][1] * a[1] + r[i][2] * a[2]);
        num += ra[0] * b[0] + ra[1] * b[1] + ra[2] * b[2];
    }
    let s = num / ss.max(1e-18);
    let t = [0, 1, 2].map(|i| md[i] - s * (r[i][0] * ms[0] + r[i][1] * ms[1] + r[i][2] * ms[2]));
    (s, r, t)
}

/// 한쪽 ICP: 관측 점마다 가장 가까운 완성 점을 짝짓고(가까운 90 %), 그 완성 점을 관측 점으로 옮기는 닮음 변환을 되풀이.
/// 빠진 부분은 끌지 않는다. 같은 점수(가까운 90 % 평균 · 빈 곳)가 나아질 때만 바꾼다
fn icp_onesided(shape: &mut Shape, obs: &[[f32; 3]], views: &[View], dims: (usize, usize), desk_z: f32, margin: f32, mrel: f32) {
    // 짝짓기는 관측 1,024 개 · 완성 점 2,048 개, 채점은 완성 점 4,096 개로(같은 씨앗이라 옮기기 전후 같은 점)
    let obs = &subsample(obs, 1024, 11)[..];
    let trim = |pts: &[[f32; 3]]| -> f32 {
        let g = Grid::new(pts, 0.01);
        let mut d: Vec<f32> = obs.iter().map(|p| g.nearest(p).map_or(0.0, |x| x.1)).collect();
        d.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let k = (d.len() * 9 / 10).max(1);
        d[..k].iter().sum::<f32>() / k as f32
    };
    let score = |pts: &[[f32; 3]]| -> f32 {
        let pts = subsample(pts, 4096, 13);
        let (_, viol) = score_cpu(&pts, &[], views, dims, desk_z, margin, mrel);
        1000.0 * trim(&pts) + 40.0 * viol
    };
    let s0 = score(&shape.pts);
    let sub = subsample(&shape.pts, 2048, 7);
    let mut cur: Vec<[f64; 3]> = sub.iter().map(|p| p.map(|v| v as f64)).collect();
    // 누적 변환
    let (mut ts, mut tr, mut tt) = (1.0f64, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.0f64; 3]);
    for _ in 0..15 {
        let cf: Vec<[f32; 3]> = cur.iter().map(|p| p.map(|v| v as f32)).collect();
        let g = Grid::new(&cf, 0.01);
        let mut m: Vec<(f32, usize, usize)> = obs.iter().enumerate().filter_map(|(i, p)| g.nearest(p).map(|(j, d)| (d, i, j))).collect();
        if m.len() < 10 {
            return;
        }
        m.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        m.truncate((m.len() * 9 / 10).max(10));
        let src: Vec<[f64; 3]> = m.iter().map(|x| cur[x.2]).collect();
        let dst: Vec<[f64; 3]> = m.iter().map(|x| obs[x.1].map(|v| v as f64)).collect();
        let (s, r, t) = similarity(&src, &dst);
        if !(0.7..1.4).contains(&s) {
            return;
        }
        for p in cur.iter_mut() {
            let q = [0, 1, 2].map(|i| s * (r[i][0] * p[0] + r[i][1] * p[1] + r[i][2] * p[2]) + t[i]);
            *p = q;
        }
        // 누적: x → s R (ts tr x + tt) + t
        let nr = [0, 1, 2].map(|i| [0, 1, 2].map(|j| (0..3).map(|k| r[i][k] * tr[k][j]).sum::<f64>()));
        let nt = [0, 1, 2].map(|i| s * (r[i][0] * tt[0] + r[i][1] * tt[1] + r[i][2] * tt[2]) + t[i]);
        (ts, tr, tt) = (s * ts, nr, nt);
        // 거의 안 움직이면 끝(크기 0.01 %, 회전 0.01 rad 대각합, 이동 0.05 mm)
        if (s - 1.0).abs() < 1e-4 && (3.0 - (r[0][0] + r[1][1] + r[2][2])) < 1e-4 && t.iter().map(|x| x * x).sum::<f64>() < 2.5e-9 {
            break;
        }
    }
    let moved: Vec<[f32; 3]> = shape
        .pts
        .iter()
        .map(|p| {
            let p = p.map(|v| v as f64);
            [0, 1, 2].map(|i| (ts * (tr[i][0] * p[0] + tr[i][1] * p[1] + tr[i][2] * p[2]) + tt[i]) as f32)
        })
        .collect();
    if score(&moved) < s0 {
        shape.pts = moved;
        shape.refined = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 반지름 r · 높이 h 원기둥 옆면 가운데 각 a0..a1 만 본 점(책상 z = 0), 중심 (0.3, 0.1)
    fn arc(r: f32, h: f32, a0: f32, a1: f32) -> Vec<[f32; 3]> {
        let mut v = vec![];
        for i in 0..60 {
            let a = a0 + (a1 - a0) * i as f32 / 59.0;
            for k in 0..30 {
                v.push([0.3 + r * a.cos(), 0.1 + r * a.sin(), h * k as f32 / 29.0]);
            }
        }
        v
    }

    #[test]
    fn revolve_closes_half_seen_cylinder() {
        // 앞 절반(180°)만 본 머그 몸통: 뒤까지 같은 반지름으로 닫힘, 바닥은 책상
        let r = revolve(&arc(0.04, 0.09, -1.6, 1.6), 0.0).expect("둥근 점");
        assert_eq!(r.len(), ADA_OUT);
        let back = r.iter().filter(|p| p[0] < 0.3 - 0.03 && p[2] > 0.01).count();
        assert!(back > 1000, "뒷면 점 {back}");
        for p in &r {
            let d = ((p[0] - 0.3).powi(2) + (p[1] - 0.1).powi(2)).sqrt();
            assert!(d < 0.043 && p[2] >= -1e-6 && p[2] <= 0.0901, "{p:?} 거리 {d}");
        }
    }

    #[test]
    fn revolve_skips_flat_and_narrow_views() {
        // 상자 한 면(평면): 원에 안 맞음
        let face: Vec<[f32; 3]> = (0..1800).map(|i| [0.3 + 0.1 * (i % 60) as f32 / 59.0, 0.1, 0.1 * (i / 60) as f32 / 29.0]).collect();
        assert!(revolve(&face, 0.0).is_none());
        // 원둘레 1/3 아래만 본 호: 반지름을 믿을 수 없음
        assert!(revolve(&arc(0.04, 0.09, 0.0, 1.5), 0.0).is_none());
    }
}
