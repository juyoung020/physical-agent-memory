//! DA3 깊이 공급자(`da3:<safetensors>`): Depth Anything 3 any-view(ViT-L)에 지난 사진들과 FK 카메라 자세를 함께 넣는다.
//!
//! 1. 사진마다 GPU 링 칸에 패치 행으로 기록한다(`gpu::Da3::put`).
//! 2. 지금 사진 + 지난 사진 가운데 바로 앞에 고른 장에서 2 cm(또는 6°) 넘게 움직인 장을 거슬러 올라가며 골라 8 장까지(48 장 안).
//! 3. 자세 부호(DA3 카메라 인코더 입력)를 붙여 한 번 돌려 지금 사진의 깊이를 얻는다. 배율은 임의라 책상 평면에 맞춘다(`depth.rs`, `#scale`).
//!    GPU 맞춤이 실패한 장(책상이 조금 · 멀리 보여 비가 퍼진 장)은 [`Da3Net::fallback`] 이 넓은 창 + 거리별 꺾은선으로 맞춘다.
//! 4. 맞춘 뒤 [`Da3Net::post`]:
//!    - 책상보다 1 % 넘게 먼 깊이는 평면으로, 평면과 2.5 % 안은 평면 깊이로 붙인다.
//!    - 책상 넓히기: 붙인 화소에서 시작해 깊이/평면 비가 이웃끼리 0.3 % 안으로 매끄럽게 이어지는(비 0.85–1.15) 화소도 책상으로 붙인다.
//!      DA3 는 먼 책상을 몇 % 가깝게 내어 책상이 1–3 cm 떠 보이는데, 이 면은 붙인 책상과 매끄럽게 이어지고 물체는 가장자리에서 끊긴다.
//!      0.45 m 안에서는 사진 칸(40 화소)마다 잰 책상 비와 2 % 안인 화소만 넓힌다(가까운 물체 옆면으로 번지지 않게).
//!    - 처리 크기(504 × 378)에서 3×3 이웃 최대/최소 깊이 비가 1.03 을 넘는 화소(물체 가장자리에 걸친 점)와,
//!      믿음 로짓이 그 장 책상 화소의 중앙값보다 3 + 8 × (책상 중앙 깊이보다 먼 m) 넘게 낮은 화소(책상 너머 빈 곳 · 하늘)는 지운다.
//! 5. `+mvf`(다시점 일치 거르기): 지난 출력 6 장(2 장 간격)에 다시 투영해 2 장 이상과 깊이가 2 % 안에서 맞는 화소만 남긴다
//!    (책상 평면과 2 % 안인 화소는 늘 남김).
use std::collections::VecDeque;

/// 링 칸 수(지난 사진)
const SLOTS: usize = 48;
/// 고른 장 사이 최소 이동(m) · 회전(rad)
const GAP: f64 = 0.02;
const ROT: f64 = 6.0 * std::f64::consts::PI / 180.0;
/// 같은 자세로 보는 이동(m) · 회전(rad): 링 칸을 덮어씀(엔코더 한두 틱 흔들림 포함)
const SAME: f64 = 0.002;
const SAME_ROT: f64 = 0.5 * std::f64::consts::PI / 180.0;
/// 불연속 문턱(처리 크기 3×3 최대/최소 비 − 1)
const EDGE: f32 = 0.03;
/// 믿음 로짓(DA3 믿음 = 1 + exp(c))이 그 장 책상 화소의 중앙값보다 CONF + CONF_Z × (책상 중앙 깊이보다 먼 m) 넘게 낮으면 지운다
const CONF: f32 = 3.0;
const CONF_Z: f32 = 8.0;
/// 평면 붙이기 · 자르기
const SNAP: f64 = 0.025;
const CLAMP: f64 = 0.01;
/// 책상 넓히기: 이웃 비 차 · 비 범위 · 가까운 곳(m)에서 칸별 책상 비와의 차
const GROW_DQ: f64 = 0.003;
const GROW_MAX: f64 = 0.15;
const GROW_NEAR: f64 = 0.45;
const GROW_TILE_TOL: f64 = 0.02;
/// 칸별 책상 비: 칸 크기(화소) · 깊이 구간 수
const TILE: usize = 40;
const BINS: usize = 8;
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
    differs(a, b, GAP, ROT)
}

/// 두 자세가 이동 gap(m) 또는 회전 rot(rad) 이상 다름
fn differs(a: &kin::Pose, b: &kin::Pose, gap: f64, rot: f64) -> bool {
    let d = ((a.p[0] - b.p[0]).powi(2) + (a.p[1] - b.p[1]).powi(2) + (a.p[2] - b.p[2]).powi(2)).sqrt();
    // 회전 차: tr(Aᵀ B) = 1 + 2 cos θ
    let tr: f64 = (0..3).map(|i| (0..3).map(|k| a.r[k][i] * b.r[k][i]).sum::<f64>()).sum();
    let th = ((tr - 1.0) / 2.0).clamp(-1.0, 1.0).acos();
    d >= gap || th >= rot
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

/// 중앙값(빈 목록은 None)
fn median<T: Copy + PartialOrd>(v: &mut [T]) -> Option<T> {
    if v.is_empty() {
        return None;
    }
    let k = v.len() / 2;
    Some(*v.select_nth_unstable_by(k, |a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)).1)
}

/// 정렬된 값에서 [x, x(1 + win)] 에 frac 넘게 든 가장 낮은 창의 가운데 값. 책상 아래에는 아무것도 없어 책상은 가장 낮은 촘촘한 비
fn low_mode(r: &[f64], win: f64, frac: f64) -> Option<f64> {
    let need = ((r.len() as f64) * frac).max(1.0) as usize;
    let mut j = 0;
    for i in 0..r.len() {
        while j < r.len() && r[j] <= r[i] * (1.0 + win) {
            j += 1;
        }
        if j - i >= need {
            return Some(r[(i + j) / 2]);
        }
    }
    None
}

/// 화소 (평면 깊이, 비, 화소 번호): 번호는 같은 평면 깊이끼리 순서를 정한다
type Px = (f64, f64, u32);

fn px_cmp(a: &Px, b: &Px) -> std::cmp::Ordering {
    a.0.total_cmp(&b.0).then(a.2.cmp(&b.2))
}

/// 평면 깊이 순위로 같은 수씩 nb 구간을 나눠, 구간마다 비(평면/깊이)의 가장 낮은 촘촘한 창 → (구간 중앙 깊이, 비, 수).
/// 구간 경계와 중앙은 순위 고르기(전체 정렬 없이 같은 구간), 구간마다 스레드 하나
fn bin_modes(px: &mut [Px], nb: usize, win: f64, frac: f64) -> Vec<(f64, f64, f64)> {
    let n = px.len();
    let mut bins = vec![];
    let mut rest = px;
    let mut lo = 0;
    for b in 0..nb {
        let hi = (b + 1) * n / nb;
        if hi < n && hi > lo {
            rest.select_nth_unstable_by(hi - lo, px_cmp);
        }
        let (s, r) = rest.split_at_mut(hi - lo);
        bins.push(s);
        rest = r;
        lo = hi;
    }
    std::thread::scope(|sc| {
        let hs: Vec<_> = bins
            .into_iter()
            .map(|s| {
                sc.spawn(move || {
                    if s.len() < 200 {
                        return None;
                    }
                    let k = s.len() / 2;
                    let zmid = s.select_nth_unstable_by(k, px_cmp).1.0;
                    let mut r: Vec<f64> = s.iter().map(|p| p.1).collect();
                    r.sort_unstable_by(|a, b| a.total_cmp(b));
                    low_mode(&r, win, frac).map(|m| (zmid, m, s.len() as f64))
                })
            })
            .collect();
        hs.into_iter().filter_map(|h| h.join().unwrap()).collect()
    })
}

/// 비(평면/깊이)가 0.85–1.3 인 화소
fn desk_px(z: &[f64], pl: &[f64]) -> Vec<Px> {
    (0..z.len())
        .filter(|&i| z[i] > 0.0 && pl[i] > 0.0)
        .map(|i| (pl[i], pl[i] / z[i], i as u32))
        .filter(|&(_, r, _)| r > 0.85 && r < 1.3)
        .collect()
}

/// 구간 점들을 잇는 꺾은선 r(z)(양 끝은 평평), 1–1.15 로 자름(먼 책상을 가깝게 낸 만큼만 늘린다)
fn curve(pts: &[(f64, f64, f64)], z: f64) -> f64 {
    let r = if z <= pts[0].0 {
        pts[0].1
    } else if z >= pts[pts.len() - 1].0 {
        pts[pts.len() - 1].1
    } else {
        let k = pts.iter().position(|p| p.0 > z).unwrap();
        let (a, b) = (pts[k - 1], pts[k]);
        a.1 + (b.1 - a.1) * (z - a.0) / (b.0 - a.0)
    };
    r.clamp(1.0, 1.15)
}

/// 화소마다 책상 비(평면/깊이): 사진 칸(TILE)마다 비의 가장 낮은 촘촘한 창(거리별 꺾은선과 6 % 안일 때만),
/// 3×3 칸 중앙값, 칸 중심 사이 양선형. 못 잰 곳은 거리별 꺾은선. 잴 수 없으면 1
fn desk_ratio(z: &[f64], pl: &[f64], w: usize, h: usize) -> Vec<f64> {
    let mut out = vec![1.0; w * h];
    let mut px = desk_px(z, pl);
    if px.len() < 6000 {
        return out;
    }
    let pts = bin_modes(&mut px, BINS, 0.02, 0.25);
    if pts.len() < 2 {
        return out;
    }
    let (tw, th) = (w.div_ceil(TILE), h.div_ceil(TILE));
    // 칸 줄마다 스레드 하나
    let mut tf = vec![f64::NAN; tw * th];
    std::thread::scope(|sc| {
        for (ty, row) in tf.chunks_mut(tw).enumerate() {
            let pts = &pts;
            sc.spawn(move || {
                let (mut r, mut zs) = (vec![], vec![]);
                for (tx, t) in row.iter_mut().enumerate() {
                    r.clear();
                    zs.clear();
                    for v in ty * TILE..((ty + 1) * TILE).min(h) {
                        for u in tx * TILE..((tx + 1) * TILE).min(w) {
                            let i = v * w + u;
                            if z[i] > 0.0 && pl[i] > 0.0 {
                                r.push(pl[i] / z[i]);
                                zs.push(z[i]);
                            }
                        }
                    }
                    if r.len() < TILE * TILE * 3 / 10 {
                        continue;
                    }
                    r.sort_unstable_by(|a: &f64, b| a.total_cmp(b));
                    let rr = curve(pts, median(&mut zs).unwrap());
                    if let Some(m) = low_mode(&r, 0.015, 0.35) {
                        if (m / rr - 1.0).abs() < 0.06 {
                            *t = m.clamp(1.0, 1.15);
                        }
                    }
                }
            });
        }
    });
    let mut tm = vec![f64::NAN; tw * th];
    for ty in 0..th {
        for tx in 0..tw {
            let mut v: Vec<f64> = vec![];
            for a in ty.saturating_sub(1)..(ty + 2).min(th) {
                for b in tx.saturating_sub(1)..(tx + 2).min(tw) {
                    if tf[a * tw + b].is_finite() {
                        v.push(tf[a * tw + b]);
                    }
                }
            }
            if let Some(m) = median(&mut v) {
                tm[ty * tw + tx] = m;
            }
        }
    }
    // 사진 띠(8 줄 묶음 여럿)마다 스레드 하나
    let band = h.div_ceil(8);
    std::thread::scope(|sc| {
        for (k, ob) in out.chunks_mut(band * w).enumerate() {
            let (pts, tm) = (&pts, &tm);
            sc.spawn(move || {
                for (j, o) in ob.iter_mut().enumerate() {
                    let (v, u) = (k * band + j / w, j % w);
                    let i = v * w + u;
                    if z[i] <= 0.0 {
                        continue;
                    }
                    let fx = ((u as f64 + 0.5) / TILE as f64 - 0.5).clamp(0.0, (tw - 1) as f64);
                    let fy = ((v as f64 + 0.5) / TILE as f64 - 0.5).clamp(0.0, (th - 1) as f64);
                    let (x0, y0) = (fx as usize, fy as usize);
                    let (x1, y1) = ((x0 + 1).min(tw - 1), (y0 + 1).min(th - 1));
                    let (ax, ay) = (fx - x0 as f64, fy - y0 as f64);
                    let rc = curve(pts, z[i]);
                    let g = |x: usize, y: usize| {
                        let t = tm[y * tw + x];
                        if t.is_finite() { t } else { rc }
                    };
                    *o = (g(x0, y0) * (1.0 - ax) + g(x1, y0) * ax) * (1.0 - ay) + (g(x0, y1) * (1.0 - ax) + g(x1, y1) * ax) * ay;
                }
            });
        }
    });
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

    /// 사진 하나를 링에 기록(깊이를 묻지 않는 사진도). 마지막 장과 같은 자세(2 mm · 0.5° 안)면 그 칸을 덮어쓴다:
    /// 가만히 선 카메라가 링을 같은 시점으로 채워 지난 시점이 밀려나면 DA3 가 한 장만 보게 되고 물체 깊이가 무너진다
    pub fn observe(&mut self, rgb: &[u8], cam: &kin::Pose) -> Result<(), String> {
        if let Some(last) = self.hist.back_mut().filter(|l| !differs(&l.cam, cam, SAME, SAME_ROT)) {
            last.cam = cam.clone();
            return self.m.put(last.slot, rgb);
        }
        let s = self.next;
        self.next = (self.next + 1) % SLOTS;
        if self.hist.len() >= SLOTS {
            self.hist.pop_front();
        }
        self.m.put(s, rgb)?;
        self.hist.push_back(Shot { slot: s, cam: cam.clone() });
        Ok(())
    }

    /// 지금 사진을 기록하고 함께 넣을 장을 골라 돌린다 → 모델 깊이(배율 임의, w × h). 불연속 표시 · 믿음은 [`Da3Net::post`] 가 쓴다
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

    /// 책상 평면 맞춤(GPU)이 실패한 장의 대신 맞춤(mm): 믿음 높은 반(빈 곳 · 하늘 뺌)의 비(평면/모델)에서 6 % 창에 8 % 넘게 든
    /// 가장 낮은 창으로 배율을 잡고, 깊이 구간별 책상 비의 꺾은선으로 먼 쪽을 고친다
    pub fn fallback(&self, model: &[f32], cam: &kin::Pose, intr: &kin::Intr) -> Option<Vec<u16>> {
        let (w, h) = self.m.size();
        let pl = plane(cam, intr, w, h);
        let mut cs: Vec<f32> = (0..w * h).filter(|&i| model[i] > 0.0 && pl[i] > 0.0).filter_map(|i| self.conf.get(i).copied()).collect();
        let cmed = median(&mut cs)?;
        let mut r: Vec<f64> = (0..w * h)
            .filter(|&i| model[i] > 0.0 && pl[i] > 0.0 && self.edge.get(i).is_none_or(|&e| e == 0) && self.conf.get(i).is_none_or(|&c| c >= cmed))
            .map(|i| pl[i] / model[i] as f64)
            .collect();
        if r.len() < 3000 {
            return None;
        }
        r.sort_unstable_by(|a, b| a.total_cmp(b));
        let s0 = low_mode(&r, 0.06, 0.08)?;
        let mut z: Vec<f64> = model.iter().map(|&m| if m > 0.0 { m as f64 * s0 } else { 0.0 }).collect();
        let mut px = desk_px(&z, &pl);
        if px.len() >= 3000 {
            let pts = bin_modes(&mut px, 6, 0.03, 0.15);
            if pts.len() >= 2 {
                for v in z.iter_mut() {
                    if *v > 0.0 {
                        *v *= curve(&pts, *v);
                    }
                }
            }
        }
        Some(z.iter().map(|&v| (v * 1000.0).round().clamp(0.0, 65535.0) as u16).collect())
    }

    /// 책상에 맞춘 깊이(mm)에 평면 자르기 · 붙이기 · 책상 넓히기 · 불연속 · 낮은 믿음 지우기(+ 다시점 일치 거르기)
    pub fn post(&mut self, d: &mut [u16], cam: &kin::Pose, intr: &kin::Intr) {
        let (w, h) = self.m.size();
        let pl = plane(cam, intr, w, h);
        let z: Vec<f64> = d.iter().map(|&v| v as f64 / 1000.0).collect();
        // 믿음 기준: 책상 평면과 2.5 % 안인 화소의 믿음 로짓 중앙값 · 깊이 중앙값
        let on_desk: Vec<usize> = (0..w * h).filter(|&i| d[i] > 0 && pl[i] > 0.0 && (z[i] / pl[i] - 1.0).abs() < SNAP).collect();
        let mut cd: Vec<f32> = on_desk.iter().filter_map(|&i| self.conf.get(i).copied()).collect();
        let cmin = if cd.len() > 100 { median(&mut cd).unwrap() - CONF } else { f32::MIN };
        let mut zd: Vec<f64> = on_desk.iter().map(|&i| z[i]).collect();
        let zmed = median(&mut zd).unwrap_or(0.0);
        let rf = desk_ratio(&z, &pl, w, h);
        // 자른 깊이(붙이기 전) · 붙임
        let mut zc = vec![0.0f64; w * h];
        let mut snapped = vec![false; w * h];
        for i in 0..w * h {
            if d[i] == 0 {
                continue;
            }
            let mut zz = z[i];
            let p = pl[i];
            if p > 0.0 {
                zz = zz.min(p * (1.0 + CLAMP));
                zc[i] = zz;
                if (zz / p - 1.0).abs() < SNAP {
                    zz = p;
                    snapped[i] = true;
                }
            }
            let drop = self.edge.get(i).is_some_and(|&e| e != 0) || self.conf.get(i).is_some_and(|&c| c < cmin - CONF_Z * ((zz - zmed).max(0.0) as f32));
            d[i] = if drop { 0 } else { (zz * 1000.0).round().min(65535.0) as u16 };
        }
        // 책상 넓히기(맨 위 설명)
        let mut st: Vec<usize> = (0..w * h).filter(|&i| snapped[i] && d[i] > 0).collect();
        while let Some(i) = st.pop() {
            let qi = zc[i] / pl[i];
            let (v, u) = (i / w, i % w);
            let nbrs = [(v > 0).then(|| i - w), (v + 1 < h).then(|| i + w), (u > 0).then(|| i - 1), (u + 1 < w).then(|| i + 1)];
            for j in nbrs.into_iter().flatten() {
                if snapped[j] || d[j] == 0 || pl[j] <= 0.0 || zc[j] <= 0.0 {
                    continue;
                }
                let qj = zc[j] / pl[j];
                if zc[j] < GROW_NEAR && (zc[j] * rf[j] / pl[j] - 1.0).abs() >= GROW_TILE_TOL {
                    continue;
                }
                if (qj - qi).abs() < GROW_DQ && (qj - 1.0).abs() < GROW_MAX {
                    snapped[j] = true;
                    d[j] = (pl[j] * 1000.0).round().min(65535.0) as u16;
                    st.push(j);
                }
            }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn low_mode_finds_lowest_dense_window() {
        // 흩어진 낮은 값 몇 개, 1.00 근처 촘촘한 책상, 그 위 물체
        let mut r: Vec<f64> = vec![0.90, 0.95];
        r.extend((0..50).map(|i| 1.0 + i as f64 * 0.0002));
        r.extend((0..30).map(|i| 1.2 + i as f64 * 0.001));
        r.sort_by(|a, b| a.total_cmp(b));
        let m = low_mode(&r, 0.02, 0.3).unwrap();
        assert!((m - 1.005).abs() < 0.01, "{m}");
        assert!(low_mode(&r, 0.001, 0.9).is_none());
    }

    #[test]
    fn bin_modes_matches_full_sort() {
        // 정의: 평면 깊이로 안정 정렬한 뒤 같은 수씩 나눈 구간(같은 깊이가 많은 경우 포함)
        let mut seed = 7u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let px: Vec<Px> = (0..5000).map(|i| ((0.2 + (rnd() * 40.0).floor() * 0.01), 0.9 + rnd() * 0.3, i)).collect();
        let mut sorted = px.clone();
        sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut want = vec![];
        for b in 0..6 {
            let s = &sorted[b * 5000 / 6..(b + 1) * 5000 / 6];
            let mut r: Vec<f64> = s.iter().map(|p| p.1).collect();
            r.sort_by(|a, b| a.total_cmp(b));
            if let Some(m) = low_mode(&r, 0.03, 0.15) {
                want.push((s[s.len() / 2].0, m, s.len() as f64));
            }
        }
        let mut got = px.clone();
        assert_eq!(bin_modes(&mut got, 6, 0.03, 0.15), want);
    }

    #[test]
    fn curve_interpolates_and_clamps() {
        let pts = [(0.3, 1.0, 1.0), (0.6, 1.06, 1.0)];
        assert!((curve(&pts, 0.45) - 1.03).abs() < 1e-9);
        assert_eq!(curve(&pts, 0.1), 1.0);
        assert!((curve(&pts, 0.9) - 1.06).abs() < 1e-9);
        assert_eq!(curve(&[(0.3, 0.9, 1.0), (0.6, 1.3, 1.0)], 0.2), 1.0);
        assert_eq!(curve(&[(0.3, 0.9, 1.0), (0.6, 1.3, 1.0)], 0.7), 1.15);
    }
}
