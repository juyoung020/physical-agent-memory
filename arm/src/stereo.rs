//! 다시점 보정: 팔 자세(FK)를 아는 지난 사진들과 평면 쓸기 스테레오로 모델 깊이를 고친다.
//!
//! 1. 지난 사진 가운데 기준선 1.5–7 cm · 시선 차 25° 안인 것을 최대 [`NB`] 장 고른다.
//! 2. 반 해상도 화소마다 모델 깊이 × [[`ZLO`], [`ZHI`]] 를 역깊이 [`STEPS`] 칸으로 쓸며 5 × 5 NCC(이웃 평균, 가장 나쁜 이웃 하나 뺌)로
//!    맞는 깊이를 찾는다. 높은 NCC · 단봉우리만 믿고, 책상 평면보다 먼 답은 버리며, 평면 깊이 일치도가 최고와 거의 같으면 평면을 택한다.
//!    못 잰 곳은 1/4 해상도(넓은 조각, 약한 무늬)에서 한 번 더 잰다.
//! 3. 못 잰 화소의 배율: 둘레 5 × 5 칸의 믿을 표본 가운데 모델 깊이가 비슷한 것의 (스테레오 / 모델) 가중 평균,
//!    없으면 같은 매끄러운 면(모델 깊이로 나눔)의 직선 맞춤, 그것도 없으면 칸 배율.
//! 4. 책상 평면 조건: 평면보다 먼 깊이는 평면으로, 측정 없는 화소가 평면과 [`SNAP`] 안이면 평면에 붙인다.
use std::collections::VecDeque;

/// 쓸 이웃 사진 수
const NB: usize = 4;
/// 모델 깊이 × [ZLO, ZHI] 를 역깊이 고른 간격 STEPS 칸으로 쓴다(모델이 가까운 물체를 2 배까지 멀게 보는 일이 있다)
const ZLO: f32 = 0.45;
const ZHI: f32 = 1.3;
const STEPS: usize = 61;

/// t ∈ [0, 1] → 깊이(역깊이 선형: t = 0 이 가장 멀고 1 이 가장 가깝다)
fn hyp(z0: f32, t: f32) -> f32 {
    let (a, b) = (1.0 / (z0 * ZHI), 1.0 / (z0 * ZLO));
    1.0 / (a + (b - a) * t)
}

/// 기록할 지난 사진 수
const HIST: usize = 60;
/// 이웃 기준선 범위(m)
const BMIN: f64 = 0.015;
const BMAX: f64 = 0.07;
/// 배율 지도 칸(반 해상도 화소)
const CELL: usize = 16;
/// 칸마다 표본 수 · 비슷한 모델 깊이 폭(비율)
const SAMP: usize = 48;
/// 표본을 모으는 둘레 칸 반경(5 × 5 칸)
const RW: usize = 2;
const BW: f32 = 0.03;
/// 평면 깊이 일치도가 최고보다 이만큼 안쪽이면 평면을 택한다
const PGAP: f32 = 0.03;
/// 면 나누기: 이웃 화소 모델 깊이 상대 차가 이보다 작으면 같은 면
const SEG_T: f32 = 0.015;
/// 측정 없는 화소가 책상 평면과 이 비율 안이면 평면에 붙인다
const SNAP: f32 = 0.025;

struct Shot {
    g: Vec<f32>,
    cam: kin::Pose,
}

pub struct Stereo {
    hist: VecDeque<Shot>,

}

/// 반 해상도 회색(2 × 2 평균)
fn gray_half(rgb: &[u8], w: usize, h: usize) -> Vec<f32> {
    let (hw, hh) = (w / 2, h / 2);
    let mut g = vec![0f32; hw * hh];
    for y in 0..hh {
        for x in 0..hw {
            let mut s = 0.0;
            for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let i = ((2 * y + dy) * w + 2 * x + dx) * 3;
                s += 0.299 * rgb[i] as f32 + 0.587 * rgb[i + 1] as f32 + 0.114 * rgb[i + 2] as f32;
            }
            g[y * hw + x] = s * 0.25;
        }
    }
    g
}

fn bil(g: &[f32], w: usize, h: usize, x: f32, y: f32) -> Option<f32> {
    if !(x >= 0.0 && y >= 0.0 && x < (w - 1) as f32 && y < (h - 1) as f32) {
        return None;
    }
    let (x0, y0) = (x as usize, y as usize);
    let (tx, ty) = (x - x0 as f32, y - y0 as f32);
    let i = y0 * w + x0;
    Some((g[i] * (1.0 - tx) + g[i + 1] * tx) * (1.0 - ty) + (g[i + w] * (1.0 - tx) + g[i + w + 1] * tx) * ty)
}

impl Stereo {
    pub fn new() -> Stereo {
        Stereo { hist: VecDeque::new() }
    }

    /// 사진 하나를 기록(깊이 없이도, 다음 사진의 이웃이 된다)
    pub fn observe(&mut self, rgb: &[u8], w: usize, h: usize, cam: &kin::Pose) {
        self.hist.push_back(Shot { g: gray_half(rgb, w, h), cam: cam.clone() });
        while self.hist.len() > HIST {
            self.hist.pop_front();
        }
    }

    /// 지금 사진(rgb, cam)과 모델 깊이 d(m, w × h)를 받아 고친 깊이로 바꾼다. 그 뒤 이 사진을 기록한다
    pub fn refine(&mut self, d: &mut [f32], rgb: &[u8], w: usize, h: usize, cam: &kin::Pose, intr: &kin::Intr) {
        let g = gray_half(rgb, w, h);
        let nb = pick(&self.hist, cam);
        if !nb.is_empty() {
            fuse(d, &g, w, h, cam, intr, &nb);
        }
        self.hist.push_back(Shot { g, cam: cam.clone() });
        while self.hist.len() > HIST {
            self.hist.pop_front();
        }
    }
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
    // 가장 긴 기준선부터, 이미 고른 것과 2 cm 넘게 떨어진 것만
    let mut out: Vec<&Shot> = vec![];
    for (_, s) in c {
        if out.len() >= NB {
            break;
        }
        let far = out.iter().all(|o| ((o.cam.p[0] - s.cam.p[0]).powi(2) + (o.cam.p[1] - s.cam.p[1]).powi(2) + (o.cam.p[2] - s.cam.p[2]).powi(2)).sqrt() > 0.012);
        if far {
            out.push(s);
        }
    }
    out
}

/// 평면 쓸기 한 단(크기 hw × hh): 화소마다 z0m × [ZLO, ZHI] 를 STEPS 칸으로 쓸며 5 × 5 NCC 로 맞는 깊이와 믿음
#[allow(clippy::too_many_arguments)]
fn search(g: &[f32], nbg: &[&[f32]], rel: &[([[f32; 3]; 3], [f32; 3])], hw: usize, hh: usize, k: (f32, f32, f32, f32), z0m: &[f32], pm: &[f32], tune: (f32, f32, f32)) -> Vec<(f32, bool)> {
    let (f, fy, cx, cy) = k;
    const R: i32 = 2;
    let np = ((2 * R + 1) * (2 * R + 1)) as f32;
    std::thread::scope(|sc| {
        let rows: Vec<_> = (0..hh)
            .collect::<Vec<_>>()
            .chunks(hh.div_ceil(16))
            .map(|ys| {
                let ys = ys.to_vec();
                let rel = &rel;
                let tune = tune;
                sc.spawn(move || {
                    let mut out = Vec::with_capacity(ys.len() * hw);
                    let mut costs = [0f32; STEPS];
                    for y in ys {
                        for x in 0..hw {
                            let z0 = z0m[y * hw + x];
                            if !(z0 > 0.05) || x < 3 || y < 3 || x + 3 >= hw || y + 3 >= hh {
                                out.push((0.0, false));
                                continue;
                            }
                            // 기준 조각
                            let mut p = [0f32; 25];
                            let (mut m, mut v) = (0.0, 0.0);
                            for (i, (dy, dx)) in (-R..=R).flat_map(|a| (-R..=R).map(move |b| (a, b))).enumerate() {
                                p[i] = g[(y as i32 + dy) as usize * hw + (x as i32 + dx) as usize];
                                m += p[i];
                            }
                            m /= np;
                            for q in p.iter_mut() {
                                *q -= m;
                                v += *q * *q;
                            }
                            if v / np < tune.0 {
                                out.push((0.0, false));
                                continue;
                            }
                            let rx = (x as f32 - cx) / f;
                            let ry = -(y as f32 - cy) / fy;
                            let score = |z: f32| -> f32 {
                                let xc = [rx * z, ry * z, -z];
                                let mut sc = [0f32; NB];
                                let mut cnt = 0usize;
                                for (k, (a, b)) in rel.iter().enumerate() {
                                    let xn = [0, 1, 2].map(|i| a[i][0] * xc[0] + a[i][1] * xc[1] + a[i][2] * xc[2] + b[i]);
                                    if xn[2] > -0.03 {
                                        continue;
                                    }
                                    let un = cx + f * xn[0] / -xn[2];
                                    let vn = cy - fy * xn[1] / -xn[2];
                                    let gn = nbg[k];
                                    let mut q = [0f32; 25];
                                    let mut ok = true;
                                    let mut mq = 0.0;
                                    for (i, (dy, dx)) in (-R..=R).flat_map(|a| (-R..=R).map(move |b| (a, b))).enumerate() {
                                        match bil(gn, hw, hh, un + dx as f32, vn + dy as f32) {
                                            Some(s) => {
                                                q[i] = s;
                                                mq += s;
                                            }
                                            None => {
                                                ok = false;
                                                break;
                                            }
                                        }
                                    }
                                    if !ok {
                                        continue;
                                    }
                                    mq /= np;
                                    let (mut sxy, mut syy) = (0.0, 0.0);
                                    for i in 0..25 {
                                        let t = q[i] - mq;
                                        sxy += p[i] * t;
                                        syy += t * t;
                                    }
                                    sc[cnt] = sxy / (v * syy + 1e-6).sqrt();
                                    cnt += 1;
                                }
                                // 가려짐에 강하게: 셋 이상이면 가장 나쁜 하나를 빼고 평균
                                if cnt < 2 {
                                    -2.0
                                } else {
                                    let s = &mut sc[..cnt];
                                    s.sort_by(|a, b| b.partial_cmp(a).unwrap());
                                    let k = if cnt >= 3 { cnt - 1 } else { cnt };
                                    s[..k].iter().sum::<f32>() / k as f32
                                }
                            };
                            for (si, c) in costs.iter_mut().enumerate() {
                                *c = score(hyp(z0, si as f32 / (STEPS - 1) as f32));
                            }
                            let (bi, bc) = costs.iter().enumerate().fold((0, -3.0f32), |a, (i, &c)| if c > a.1 { (i, c) } else { a });
                            // 끝 칸 · 낮은 NCC · 애매한(두 번째 봉우리) 건 버린다
                            if bc < tune.1 || bi == 0 || bi == STEPS - 1 {
                                out.push((0.0, false));
                                continue;
                            }
                            let second = costs.iter().enumerate().filter(|(i, _)| (*i as i32 - bi as i32).abs() > 3).map(|(_, c)| *c).fold(-3.0f32, f32::max);
                            if second > bc - tune.2 {
                                out.push((0.0, false));
                                continue;
                            }
                            let (cm, cp) = (costs[bi - 1], costs[bi + 1]);
                            let den = cm - 2.0 * bc + cp;
                            let off = if den < -1e-6 { 0.5 * (cm - cp) / den } else { 0.0 };
                            let s = (bi as f32 + off.clamp(-0.5, 0.5)) / (STEPS - 1) as f32;
                            let zb = hyp(z0, s);
                            // 책상 평면: 그보다 멀 수 없고(책상 아래엔 없다), 평면 깊이의 일치도가 최고와 거의 같으면 평면을 택한다
                            let pz = pm[y * hw + x];
                            if pz > 0.0 {
                                if zb > pz * 1.01 {
                                    out.push((0.0, false));
                                    continue;
                                }
                                if (zb / pz - 1.0).abs() > 0.005 && score(pz) >= bc - PGAP {
                                    out.push((pz, true));
                                    continue;
                                }
                            }
                            out.push((zb, true));
                        }
                    }
                    out
                })
            })
            .collect();
        rows.into_iter().flat_map(|t| t.join().unwrap()).collect()
    })
}

/// 화소(크기 w × h, 내부 값 k)마다 광선이 책상 평면에 닿는 광축 거리(m, 안 닿으면 0)
fn plane_half(cam: &kin::Pose, w: usize, h: usize, k: (f32, f32, f32, f32)) -> Vec<f32> {
    let (f, fy, cx, cy) = k;
    let mut out = vec![0f32; w * h];
    for v in 0..h {
        for u in 0..w {
            let ray = [((u as f32 - cx) / f) as f64, (-(v as f32 - cy) / fy) as f64, -1.0];
            let dz = cam.r[2][0] * ray[0] + cam.r[2][1] * ray[1] + cam.r[2][2] * ray[2];
            if dz < -1e-3 {
                let t = (kin::DESK_Z - cam.p[2]) / dz;
                if t > 0.05 {
                    out[v * w + u] = t as f32;
                }
            }
        }
    }
    out
}

/// 2 × 2 평균으로 반 줄이기
fn half(g: &[f32], w: usize, h: usize) -> Vec<f32> {
    let (hw, hh) = (w / 2, h / 2);
    (0..hw * hh).map(|i| {
        let (x, y) = (2 * (i % hw), 2 * (i / hw));
        0.25 * (g[y * w + x] + g[y * w + x + 1] + g[(y + 1) * w + x] + g[(y + 1) * w + x + 1])
    }).collect()
}

/// 모델 깊이로 면 나누기(4 이웃, 상대 차 < t 면 같은 면) → (화소별 면 번호, 면마다 직선 맞춤)
fn segment(z0h: &[f32], hw: usize, hh: usize, t: f32, res: &[(f32, bool)]) -> (Vec<u32>, Vec<Option<(f32, f32)>>) {
    let mut lab = vec![u32::MAX; hw * hh];
    let mut fits = vec![];
    let mut stack = vec![];
    for st in 0..hw * hh {
        if lab[st] != u32::MAX || !(z0h[st] > 0.0) {
            continue;
        }
        let id = fits.len() as u32;
        lab[st] = id;
        stack.push(st);
        let mut pairs: Vec<(f32, f32)> = vec![];
        while let Some(i) = stack.pop() {
            if res[i].1 {
                pairs.push((z0h[i], res[i].0));
            }
            let (x, y) = (i % hw, i / hw);
            for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
                let (xx, yy) = (x as i32 + dx, y as i32 + dy);
                if xx < 0 || yy < 0 || xx >= hw as i32 || yy >= hh as i32 {
                    continue;
                }
                let j = yy as usize * hw + xx as usize;
                if lab[j] == u32::MAX && z0h[j] > 0.0 && (z0h[j] - z0h[i]).abs() < t * z0h[i] {
                    lab[j] = id;
                    stack.push(j);
                }
            }
        }
        fits.push(fit_affine(&pairs));
    }
    (lab, fits)
}

/// 평면 쓸기 + 배율 지도
fn fuse(d: &mut [f32], g: &[f32], w: usize, h: usize, cam: &kin::Pose, intr: &kin::Intr, nb: &[&Shot]) {
    let (hw, hh) = (w / 2, h / 2);
    let (f, fy, cx, cy) = ((intr.f * 0.5) as f32, (intr.fy * 0.5) as f32, (intr.cx * 0.5 - 0.25) as f32, (intr.cy * 0.5 - 0.25) as f32);
    // 이웃 카메라 좌표 = Rn^T (R x + p - pn) = A x + b
    let rel: Vec<([[f32; 3]; 3], [f32; 3])> = nb
        .iter()
        .map(|s| {
            let (r0, r1) = (&cam.r, &s.cam.r);
            let mut a = [[0f32; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    a[i][j] = (0..3).map(|k| r1[k][i] * r0[k][j]).sum::<f64>() as f32;
                }
            }
            let dp = [cam.p[0] - s.cam.p[0], cam.p[1] - s.cam.p[1], cam.p[2] - s.cam.p[2]];
            let b = [0, 1, 2].map(|i| (0..3).map(|k| r1[k][i] * dp[k]).sum::<f64>() as f32);
            (a, b)
        })
        .collect();
    // (무늬 분산 하한, NCC 하한, 두 번째 봉우리 여유)
    let tune = (2.0, 0.85, 0.05);
    let z0h: Vec<f32> = (0..hw * hh).map(|i| d[(2 * (i / hw)) * w + 2 * (i % hw)].max(d[(2 * (i / hw) + 1) * w + 2 * (i % hw) + 1])).collect();
    let nbg: Vec<&[f32]> = nb.iter().map(|s| s.g.as_slice()).collect();
    // 반 해상도 결과: (스테레오 깊이, 믿음)
    let pm = plane_half(cam, hw, hh, (f, fy, cx, cy));
    let mut res = search(g, &nbg, &rel, hw, hh, (f, fy, cx, cy), &z0h, &pm, tune);
    // 못 잰 곳은 1/4 해상도(넓은 조각, 약한 무늬)에서 한 번 더
    {
        let (qw, qh) = (hw / 2, hh / 2);
        let gq = half(g, hw, hh);
        let nq: Vec<Vec<f32>> = nb.iter().map(|s| half(&s.g, hw, hh)).collect();
        let nqr: Vec<&[f32]> = nq.iter().map(|v| v.as_slice()).collect();
        let z0q: Vec<f32> = (0..qw * qh).map(|i| {
            let (x, y) = (2 * (i % qw), 2 * (i / qw));
            z0h[y * hw + x].max(z0h[(y + 1) * hw + x + 1])
        }).collect();
        let kq = ((intr.f * 0.25) as f32, (intr.fy * 0.25) as f32, (intr.cx * 0.25 - 0.375) as f32, (intr.cy * 0.25 - 0.375) as f32);
        let tq = (0.5, tune.1, tune.2);
        let pq = plane_half(cam, qw, qh, kq);
        let rq = search(&gq, &nqr, &rel, qw, qh, kq, &z0q, &pq, tq);
        for y in 0..hh {
            for x in 0..hw {
                let i = y * hw + x;
                if res[i].1 || x / 2 >= qw || y / 2 >= qh {
                    continue;
                }
                let (zq, okq) = rq[(y / 2) * qw + x / 2];
                // 같은 면(모델 깊이 3 % 안)일 때만 넘겨받는다
                if okq && z0h[i] > 0.0 &&  (z0q[(y / 2) * qw + x / 2] / z0h[i] - 1.0).abs() < 0.03 {
                    res[i] = (zq * z0h[i] / z0q[(y / 2) * qw + x / 2], true);
                }
            }
        }
    }
    // 배율 지도: 칸마다 믿을 화소의 (스테레오 / 모델) 중앙값, 비거나 적으면 이웃 칸 · 전체 중앙값
    let (gw, gh) = (hw.div_ceil(CELL), hh.div_ceil(CELL));
    let mut cells: Vec<Vec<f32>> = vec![vec![]; gw * gh];
    let mut all = vec![];
    for y in 0..hh {
        for x in 0..hw {
            let (s, ok) = res[y * hw + x];
            let z0 = d[(2 * y) * w + 2 * x].max(d[(2 * y + 1) * w + 2 * x + 1]);
            if ok {
                cells[(y / CELL) * gw + x / CELL].push(s / z0);
                all.push(s / z0);
            }
        }
    }
    if all.len() < 200 {
        return;
    }
    let med = |v: &mut Vec<f32>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let gmed = med(&mut all);
    let mut sc = vec![f32::NAN; gw * gh];
    for (i, c) in cells.iter_mut().enumerate() {
        if c.len() >= 8 {
            sc[i] = med(c);
        }
    }
    // 빈 칸 채우기(이웃 평균 반복, 끝까지 비면 전체 중앙값)
    for _ in 0..gw.max(gh) {
        let prev = sc.clone();
        let mut any = false;
        for gy in 0..gh {
            for gx in 0..gw {
                if !prev[gy * gw + gx].is_nan() {
                    continue;
                }
                let (mut s, mut n) = (0.0, 0.0);
                for (dy, dx) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
                    let (yy, xx) = (gy as i32 + dy, gx as i32 + dx);
                    if yy >= 0 && xx >= 0 && (yy as usize) < gh && (xx as usize) < gw {
                        let t = prev[yy as usize * gw + xx as usize];
                        if !t.is_nan() {
                            s += t;
                            n += 1.0;
                        }
                    }
                }
                if n > 0.0 {
                    sc[gy * gw + gx] = s / n;
                } else {
                    any = true;
                }
            }
        }
        if !any {
            break;
        }
    }
    for v in sc.iter_mut() {
        if v.is_nan() {
            *v = gmed;
        }
    }
    // 매끄러운 면 나누기(반 해상도 모델 깊이, 이웃 차 < SEG_T): 면마다 스테레오 = a × 모델 + b
    let z0h: Vec<f32> = (0..hw * hh).map(|i| d[(2 * (i / hw)) * w + 2 * (i % hw)].max(d[(2 * (i / hw) + 1) * w + 2 * (i % hw) + 1])).collect();
    let (lab, fits) = segment(&z0h, hw, hh, SEG_T, &res);
    // 칸마다 믿을 표본(모델 깊이, 비) 최대 [`SAMP`] 개
    let mut samp: Vec<Vec<(f32, f32)>> = vec![vec![]; gw * gh];
    for y in 0..hh {
        for x in 0..hw {
            let i = y * hw + x;
            let (s, ok) = res[i];
            if ok {
                samp[(y / CELL) * gw + x / CELL].push((z0h[i], s / z0h[i]));
            }
        }
    }
    for c in samp.iter_mut() {
        if c.len() > SAMP {
            let step = c.len() as f32 / SAMP as f32;
            *c = (0..SAMP).map(|i| c[(i as f32 * step) as usize]).collect();
        }
    }
    // 반 해상도 배율: 둘레 5 × 5 칸 표본 가운데 모델 깊이가 비슷한 것(±BW)만 가중 평균
    let rh: Vec<f32> = (0..hw * hh)
        .map(|i| {
            let (x, y) = (i % hw, i / hw);
            let z = z0h[i];
            let (cx0, cy0) = (x / CELL, y / CELL);
            let (mut sw, mut sv) = (0f32, 0f32);
            for gy in cy0.saturating_sub(RW)..(cy0 + RW + 1).min(gh) {
                for gx in cx0.saturating_sub(RW)..(cx0 + RW + 1).min(gw) {
                    for &(sz, r) in &samp[gy * gw + gx] {
                        let t = (sz - z) / (BW * z);
                        let wt = (-t * t).exp();
                        sw += wt;
                        sv += wt * r;
                    }
                }
            }
            if sw > 2.0 { sv / sw } else { f32::NAN }
        })
        .collect();
    // 원 해상도: 믿을 스테레오 화소는 그 값, 나머지는 모델 × 칸 배율(쌍선형)
    // 스테레오로 직접 잰 화소
    let mut meas = vec![false; w * h];
    // 보정 전 모델 깊이(책상 판정용)
    let d_model: Vec<f32> = d.to_vec();
    for v in 0..h {
        for u in 0..w {
            let i = v * w + u;
            if d[i] <= 0.0 {
                continue;
            }
            let hi = (v / 2).min(hh - 1) * hw + (u / 2).min(hw - 1);
            let (sz, ok) = res[hi];
            if ok {
                d[i] = sz;
                meas[i] = true;
                continue;
            }
            if !rh[hi].is_nan() {
                d[i] *= rh[hi];
                continue;
            }
            if let Some((a, b)) = fits.get(lab[hi] as usize).copied().flatten() {
                d[i] = a * d[i] + b;
                continue;
            }
                        let fx = ((u as f32 * 0.5) / CELL as f32 - 0.5).clamp(0.0, (gw - 1) as f32);
            let fyy = ((v as f32 * 0.5) / CELL as f32 - 0.5).clamp(0.0, (gh - 1) as f32);
            let (x0, y0) = (fx as usize, fyy as usize);
            let (x1, y1) = ((x0 + 1).min(gw - 1), (y0 + 1).min(gh - 1));
            let (tx, ty) = (fx - x0 as f32, fyy - y0 as f32);
            let s = (sc[y0 * gw + x0] * (1.0 - tx) + sc[y0 * gw + x1] * tx) * (1.0 - ty) + (sc[y1 * gw + x0] * (1.0 - tx) + sc[y1 * gw + x1] * tx) * ty;
            d[i] *= s;
        }
    }
    // 책상 평면 조건(원 해상도): 평면보다 멀 수 없고, 측정 없는 화소가(보정 전 모델 또는 보정 뒤) 평면과 SNAP 안이면 평면에 붙인다
    let pf = plane_half(cam, w, h, (intr.f as f32, intr.fy as f32, intr.cx as f32 - 0.5, intr.cy as f32 - 0.5));
    for i in 0..w * h {
        let pz = pf[i];
        if pz <= 0.0 || d[i] <= 0.0 {
            continue;
        }
        if d[i] > pz * 1.01 || (!meas[i] && ((d[i] / pz - 1.0).abs() < SNAP || (d_model[i] / pz - 1.0).abs() < SNAP)) {
            d[i] = pz;
        }
    }
}

/// (모델, 스테레오) 쌍으로 스테레오 = a × 모델 + b 를 잘라 낸 최소제곱 3 번(2 % 밖 버림). 표본이 적거나 깊이 폭이 좁으면 배율만
fn fit_affine(p: &[(f32, f32)]) -> Option<(f32, f32)> {
    if p.len() < 40 {
        return None;
    }
    let mut r: Vec<f32> = p.iter().map(|(x, y)| y / x).collect();
    r.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let (mut a, mut b) = (r[r.len() / 2], 0f32);
    let (lo, hi) = p.iter().fold((f32::MAX, f32::MIN), |(l, h), (x, _)| (l.min(*x), h.max(*x)));
    let wide = hi - lo > 0.15 * lo;
    for _ in 0..3 {
        let (mut sx, mut sy, mut sxx, mut sxy, mut n) = (0f64, 0f64, 0f64, 0f64, 0f64);
        for &(x, y) in p {
            if ((a * x + b) - y).abs() < 0.02 * y {
                let (x, y) = (x as f64, y as f64);
                (sx, sy, sxx, sxy, n) = (sx + x, sy + y, sxx + x * x, sxy + x * y, n + 1.0);
            }
        }
        if n < 20.0 {
            return None;
        }
        if wide {
            let den = n * sxx - sx * sx;
            if den.abs() < 1e-12 {
                break;
            }
            a = ((n * sxy - sx * sy) / den) as f32;
            b = ((sy - a as f64 * sx) / n) as f32;
        } else {
            a = (sxy / sxx) as f32;
            b = 0.0;
        }
    }
    (a > 0.5 && a < 2.0).then_some((a, b))
}
