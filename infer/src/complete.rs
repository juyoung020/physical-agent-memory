//! 물체 모양 완성: 한쪽에서 본 물체 점(세계 좌표) → AdaPoinTr 로 채운 온전한 점 16,384 개(세계 좌표, 관측 점과 겹치게 정합).
//!
//! 중력 방향과 책상 높이는 FK 로 알려져 있어 위쪽과 물체 밑면은 정해진다. 남은 모르는 값(정준 틀 안의 방향 · 크기 정규화)은
//! 가설 몇 개(방향 yaws 개 × 크기 배율 scales)를 한 배치로 돌려, 관측 맞음 + 본 빈 곳 침범으로 고른다:
//!   점수 = 1000 · fit(관측 점 → 완성 점 평균 거리, m) + 40 · viol(완성 점 중 본 빈 곳 · 책상 아래 비율).
//! 고른 뒤 관측 점 → 완성 점 한쪽 ICP(닮음 변환, 가까운 90 %)로 관측 점과 겹치게 다듬고, 같은 점수가 나아질 때만 둔다.
//! 방향 가설은 관측 점 발자국(가로 분포)의 주축부터 고르게 놓는다. 빈 곳 여유는 8 mm + 잰 깊이의 5 %(모델 깊이는 장마다 1–2 cm 어긋남).
//! 다른 시점이 그 너머를 본 관측 점(깊이 번짐)은 입력에서 뺀다.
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
    pub ms: f64,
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
}

impl Default for Opts {
    fn default() -> Self {
        Opts { yaws: 4, scales: vec![1.0], margin: 0.008, icp: true, mrel: 0.05, pca: true, vfree: true }
    }
}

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
        let mut shape = Shape { pts: best_pts, score: sc, fit_mm: fit * 1000.0, viol, yaw_deg: hyp[h].0, size_m: hyp[h].1, refined: false, ms: 0.0 };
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
    let (dw, dh) = dims;
    let bad = pts
        .iter()
        .filter(|p| {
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
        .count();
    (fit, bad as f32 / pts.len().max(1) as f32)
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
