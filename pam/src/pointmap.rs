//! 책상 3D 지도(surfel): 장면마다 깊이 지도(책상에 맞춘 단안 깊이 · 여러 시점 깊이, 없으면 책상 평면)를 2 mm 칸 surfel 에 녹인다.
//!
//! 장면 하나(2 px 간격 표본):
//!   1. 거르기: 카메라 거리 0.08–0.6 m, 작업 상자(x −0.15–0.6 m, y ±0.45 m, 책상 위 −6–150 mm) 안, 집게 밖, 깊이 경계(이웃과 깊이 차 > 2 % + 2 mm)와 그 둘레 한 칸(섞인 화소)
//!   2. 책상 맞춤: 물체 마스크 밖이고 책상 위 높이 < 12 mm(마스크 없으면 5 mm)인 점은 FK 책상 평면 위 점으로 바꿈(두께 0),
//!      책상 아래 6 mm 넘는 점은 버림(물리적으로 불가능 = 깊이 오류)
//!   3. 법선(이웃 점 외적, 책상은 위), 무게 = 신뢰도 × cos(보는 각) / (거리 / 0.25 m)², 색은 노출 맞춤(지도 색과 견준 밝기 비) 뒤
//!      무게 × (포화 화소 낮춤)
//!   4. 여러 시점 확인: 시야 안의 기존 surfel 을 지금 깊이에 투영 — 깊이가 맞으면 지지 +1, surfel 이 관측 표면보다 앞에 있으면
//!      (그 자리가 비어 보임) 반대 +1. 반대가 3 이상이고 지지보다 많으면 지움(옮겨진 물체 · 떠 있는 잡음)
//!   5. 녹이기: 칸마다 무게 평균 위치 · 법선 · 색, 무게는 상한(새 관측이 따라가게)
//! 보이기: 지지 2 이상 · 반대가 지지의 절반 이하 · (다른 카메라 자리 2 곳 이상 또는 3 장 이상) · 26 이웃 중 2 이상 차 있음.
//! 원본 뷰어(sgview)가 읽는 PLY(x y z nx ny nz red green blue)로 조각을 쓴다.

use std::collections::{HashMap, HashSet};

pub const CELL: f64 = 0.002;
/// 표본 간격(화소)
const STEP: usize = 2;
/// 카메라 거리 범위(m)
const RANGE: (f64, f64) = (0.08, 0.6);
/// 무게 상한(이 넘으면 비례로 줄여 새 관측이 따라가게)
const WMAX: f32 = 40.0;

type Key = (i32, i32, i32);

#[derive(Clone, Copy)]
struct Surfel {
    /// 무게 곱한 합
    p: [f32; 3],
    n: [f32; 3],
    c: [f32; 3],
    cw: f32,
    w: f32,
    /// 깊이가 맞은 장면 수 · 비어 보인 장면 수 · 들어온 장면 수
    support: u16,
    conflict: u16,
    frames: u16,
    last: u32,
    /// 처음 본 카메라 자리, 2 cm 넘게 다른 자리에서도 봤는가
    cam0: [f32; 3],
    multi: bool,
    desk: bool,
}
impl Surfel {
    fn new(cam: kin::V3, fr: u32) -> Surfel {
        Surfel { p: [0.0; 3], n: [0.0; 3], c: [0.0; 3], cw: 0.0, w: 0.0, support: 0, conflict: 0, frames: 0, last: fr, cam0: f3(cam), multi: false, desk: false }
    }
    fn pos(&self) -> kin::V3 {
        let k = 1.0 / self.w.max(1e-9);
        [(self.p[0] * k) as f64, (self.p[1] * k) as f64, (self.p[2] * k) as f64]
    }
    fn shown(&self) -> bool {
        self.support >= 2 && self.conflict * 2 <= self.support && (self.multi || self.frames >= 3)
    }
    fn add(&mut self, p: kin::V3, n: kin::V3, c: [f32; 3], w: f32, cw: f32, cam: kin::V3, fr: u32, desk: bool) {
        if self.w + w > WMAX {
            let k = WMAX / (self.w + w);
            for i in 0..3 {
                self.p[i] *= k;
                self.n[i] *= k;
            }
            self.w *= k;
        }
        if self.cw + cw > WMAX {
            let k = WMAX / (self.cw + cw);
            for i in 0..3 {
                self.c[i] *= k;
            }
            self.cw *= k;
        }
        for i in 0..3 {
            self.p[i] += w * p[i] as f32;
            self.n[i] += w * n[i] as f32;
            self.c[i] += cw * c[i];
        }
        self.w += w;
        self.cw += cw;
        if self.last != fr || self.frames == 0 {
            self.frames = self.frames.saturating_add(1);
            self.support = self.support.saturating_add(1);
            self.last = fr;
        }
        let dc = kin::norm(kin::sub(cam, [self.cam0[0] as f64, self.cam0[1] as f64, self.cam0[2] as f64]));
        if dc > 0.02 {
            self.multi = true;
        }
        self.desk |= desk;
    }
}

fn f3(v: kin::V3) -> [f32; 3] {
    [v[0] as f32, v[1] as f32, v[2] as f32]
}

/// 쓸 화소인가: 집게(자기 마스크) 밖
pub type Skip<'a> = &'a dyn Fn(usize, usize) -> bool;

/// 장면 하나의 지도 입력
pub struct MapFrame<'a> {
    pub rgb: &'a [u8],
    pub w: usize,
    pub h: usize,
    pub cam: kin::Pose,
    pub intr: kin::Intr,
    /// 카메라 광축 깊이(m, w×h, 0 = 없음). None 이면 책상 평면
    pub z: Option<&'a [f32]>,
    /// 깊이 신뢰도 0..1(w×h)
    pub conf: Option<&'a [f32]>,
    pub skip: Skip<'a>,
    /// 물체 마스크(분할) 안인가
    pub obj: Option<&'a dyn Fn(usize, usize) -> bool>,
}

fn key(p: kin::V3) -> Key {
    ((p[0] / CELL).floor() as i32, (p[1] / CELL).floor() as i32, (p[2] / CELL).floor() as i32)
}
fn in_box(p: kin::V3) -> bool {
    (-0.15..0.6).contains(&p[0]) && (-0.45..0.45).contains(&p[1]) && (kin::DESK_Z - 0.006..kin::DESK_Z + 0.15).contains(&p[2])
}

#[derive(Default)]
pub struct HeightMap {
    cells: HashMap<Key, Surfel>,
    frame: u32,
    pub changed: bool,
    /// 바뀐 칸(다음 조각에 실을 것), 이번 판 시작 뒤 지운 칸 수, 판 번호 · 조각 수(뷰어는 조각을 덧붙여 받음)
    dirty: HashSet<Key>,
    removed: usize,
    pub run: u32,
    pub chunks: u32,
    /// 지난 장면의 측정: 표본 · 버린 이유별 수 · 확인/지움 · 노출 이득 · 시간(ms)
    pub last: MapStat,
}

#[derive(Default, Clone, Debug, serde::Serialize)]
pub struct MapStat {
    pub samples: usize,
    pub fused: usize,
    pub desk_snapped: usize,
    pub drop_range: usize,
    pub drop_edge: usize,
    pub drop_below: usize,
    pub agree: usize,
    pub conflict: usize,
    pub removed: usize,
    pub gain: f32,
    pub ms_prep: f64,
    pub ms_verify: f64,
    pub ms_fuse: f64,
}

/// 표본 하나(2 px 칸)
#[derive(Clone, Copy, Default)]
struct Samp {
    ok: bool,
    z: f32,
    p: kin::V3,
    desk: bool,
}

impl HeightMap {
    /// 장면 하나를 녹인다. 녹인 표본 수
    pub fn integrate(&mut self, f: &MapFrame) -> usize {
        let t0 = std::time::Instant::now();
        self.frame += 1;
        let fr = self.frame;
        let (w, h) = (f.w, f.h);
        let (gw, gh) = (w / STEP, h / STEP);
        let mut st = MapStat { gain: 1.0, ..Default::default() };
        let plane_depth = |u: f64, v: f64| -> Option<(kin::V3, f64)> {
            let d = f.intr.ray(&f.cam, u, v);
            if d[2] > -0.03 {
                return None;
            }
            let t = (kin::DESK_Z - f.cam.p[2]) / d[2];
            let p = kin::add(f.cam.p, kin::scale(d, t));
            Some((p, -kin::mtv(&f.cam.r, kin::sub(p, f.cam.p))[2]))
        };
        // 1. 표본: 깊이 → 점, 범위 · 책상 맞춤
        let mut s = vec![Samp::default(); gw * gh];
        for gy in 0..gh {
            for gx in 0..gw {
                let (u, v) = (gx * STEP + STEP / 2, gy * STEP + STEP / 2);
                if u < 4 || v < 4 || u + 4 >= w || v + 4 >= h || (f.skip)(u, v) {
                    continue;
                }
                st.samples += 1;
                let (uf, vf) = (u as f64 + 0.5, v as f64 + 0.5);
                let pl = plane_depth(uf, vf);
                let z = match f.z {
                    Some(zz) => zz[v * w + u] as f64,
                    None => pl.map(|x| x.1).unwrap_or(0.0),
                };
                if !(RANGE.0..RANGE.1).contains(&z) {
                    st.drop_range += 1;
                    continue;
                }
                let mut p = kin::add(f.cam.p, kin::mv(&f.cam.r, kin::scale(f.intr.cam_dir(uf, vf), z)));
                let hz = p[2] - kin::DESK_Z;
                let is_obj = f.obj.is_some_and(|o| o(u, v));
                let band = if f.obj.is_some() { 0.012 } else { 0.005 };
                let mut desk = false;
                if hz < -0.006 && !(is_obj && hz > -0.012) {
                    st.drop_below += 1;
                    continue;
                }
                if (hz < band && !is_obj) || hz < 0.0 {
                    if let Some((pp, _)) = pl {
                        p = pp;
                        desk = true;
                    }
                }
                if !in_box(p) {
                    st.drop_range += 1;
                    continue;
                }
                s[gy * gw + gx] = Samp { ok: true, z: z as f32, p, desk };
            }
        }
        // 깊이 경계: 4 이웃 중 깊이 차 > 2 % + 2 mm(책상끼리는 제외) → 경계, 그 둘레 한 칸까지 버림
        let mut edge = vec![false; gw * gh];
        for gy in 1..gh.saturating_sub(1) {
            for gx in 1..gw.saturating_sub(1) {
                let a = s[gy * gw + gx];
                if !a.ok || a.desk {
                    continue;
                }
                for (dx, dy) in [(1i64, 0i64), (-1, 0), (0, 1), (0, -1)] {
                    let b = s[((gy as i64 + dy) as usize) * gw + (gx as i64 + dx) as usize];
                    let zb = if b.ok { b.z } else { continue };
                    if (a.z - zb).abs() > 0.02 * a.z + 0.002 {
                        edge[gy * gw + gx] = true;
                    }
                }
            }
        }
        for gy in 1..gh.saturating_sub(1) {
            for gx in 1..gw.saturating_sub(1) {
                if !s[gy * gw + gx].ok || s[gy * gw + gx].desk {
                    continue;
                }
                let mut e = false;
                for dy in -1i64..=1 {
                    for dx in -1i64..=1 {
                        e |= edge[((gy as i64 + dy) as usize) * gw + (gx as i64 + dx) as usize];
                    }
                }
                if e {
                    s[gy * gw + gx].ok = false;
                    st.drop_edge += 1;
                }
            }
        }
        st.ms_prep = t0.elapsed().as_secs_f64() * 1e3;
        // 2. 여러 시점 확인(녹이기 전): 기존 surfel 을 지금 깊이에 투영
        let t1 = std::time::Instant::now();
        let mut kill = vec![];
        for (k, sf) in self.cells.iter_mut() {
            let p = sf.pos();
            let Some((u, v, d)) = f.intr.project(&f.cam, p) else { continue };
            if u < 4.0 || v < 4.0 || u >= (w - 4) as f64 || v >= (h - 4) as f64 {
                continue;
            }
            let (gx, gy) = ((u as usize) / STEP, (v as usize) / STEP);
            if gx >= gw || gy >= gh {
                continue;
            }
            let o = s[gy * gw + gx];
            if !o.ok {
                continue;
            }
            // 관측 깊이(표본 점의 광축 거리, 책상 맞춤 반영)
            let zo = -kin::mtv(&f.cam.r, kin::sub(o.p, f.cam.p))[2];
            let tau = 0.004 + 0.03 * zo;
            if (d - zo).abs() < tau {
                // 지지는 녹이기에서 셈(같은 칸이면). 다른 칸에 맞은 것: 여기서 셈
                if key(o.p) != *k && sf.last != fr {
                    sf.support = sf.support.saturating_add(1);
                    sf.last = fr;
                    if kin::norm(kin::sub(f.cam.p, [sf.cam0[0] as f64, sf.cam0[1] as f64, sf.cam0[2] as f64])) > 0.02 {
                        sf.multi = true;
                    }
                }
                st.agree += 1;
            } else if d < zo - tau {
                sf.conflict = sf.conflict.saturating_add(1);
                st.conflict += 1;
                if sf.conflict >= 3 && sf.conflict > sf.support {
                    kill.push(*k);
                }
            }
        }
        for k in &kill {
            self.cells.remove(k);
            self.dirty.remove(k);
        }
        st.removed = kill.len();
        self.removed += kill.len();
        if !kill.is_empty() {
            self.changed = true;
        }
        st.ms_verify = t1.elapsed().as_secs_f64() * 1e3;
        // 3. 노출 맞춤: 이미 색이 있는 칸과 지금 화소 밝기 비의 중앙값(0.5–2)
        let t2 = std::time::Instant::now();
        let luma = |c: [f32; 3]| 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
        let mut ratios = vec![];
        for gy in (0..gh).step_by(3) {
            for gx in (0..gw).step_by(3) {
                let a = s[gy * gw + gx];
                if !a.ok {
                    continue;
                }
                if let Some(sf) = self.cells.get(&key(a.p)) {
                    if sf.cw > 2.0 {
                        let o = ((gy * STEP + STEP / 2) * w + gx * STEP + STEP / 2) * 3;
                        let lp = luma([f.rgb[o] as f32, f.rgb[o + 1] as f32, f.rgb[o + 2] as f32]);
                        let lm = luma([sf.c[0] / sf.cw, sf.c[1] / sf.cw, sf.c[2] / sf.cw]);
                        if (20.0..235.0).contains(&lp) {
                            ratios.push(lm / lp);
                        }
                    }
                }
            }
        }
        if ratios.len() >= 50 {
            ratios.sort_by(|a, b| a.total_cmp(b));
            st.gain = ratios[ratios.len() / 2].clamp(0.5, 2.0);
        }
        // 4. 녹이기
        let mut n = 0;
        for gy in 1..gh.saturating_sub(1) {
            for gx in 1..gw.saturating_sub(1) {
                let a = s[gy * gw + gx];
                if !a.ok {
                    continue;
                }
                let (u, v) = (gx * STEP + STEP / 2, gy * STEP + STEP / 2);
                let ray = kin::unit(kin::sub(a.p, f.cam.p));
                // 법선: 책상은 위, 나머지는 이웃 점 외적(카메라 쪽으로)
                let nrm = if a.desk {
                    [0.0, 0.0, 1.0]
                } else {
                    let (l, r, up, dn) = (s[gy * gw + gx - 1], s[gy * gw + gx + 1], s[(gy - 1) * gw + gx], s[(gy + 1) * gw + gx]);
                    let dx = if l.ok && r.ok { kin::sub(r.p, l.p) } else if r.ok { kin::sub(r.p, a.p) } else if l.ok { kin::sub(a.p, l.p) } else { [0.0; 3] };
                    let dy = if up.ok && dn.ok { kin::sub(dn.p, up.p) } else if dn.ok { kin::sub(dn.p, a.p) } else if up.ok { kin::sub(a.p, up.p) } else { [0.0; 3] };
                    let c = kin::cross(dx, dy);
                    let l2 = kin::norm(c);
                    if l2 < 1e-12 {
                        kin::scale(ray, -1.0)
                    } else {
                        let c = kin::scale(c, 1.0 / l2);
                        if kin::dot(c, ray) > 0.0 { kin::scale(c, -1.0) } else { c }
                    }
                };
                let cosv = (-kin::dot(nrm, ray)).clamp(0.15, 1.0);
                let conf = f.conf.map(|c| c[v * w + u]).unwrap_or(1.0).clamp(0.05, 1.0);
                let zr = a.z / 0.25;
                let wt = conf * cosv as f32 / (zr * zr).max(0.2);
                let o = (v * w + u) * 3;
                let raw = [f.rgb[o] as f32, f.rgb[o + 1] as f32, f.rgb[o + 2] as f32];
                let sat = raw.iter().any(|x| *x >= 250.0);
                let col = [(raw[0] * st.gain).min(255.0), (raw[1] * st.gain).min(255.0), (raw[2] * st.gain).min(255.0)];
                let cw = wt * if sat { 0.1 } else { 1.0 };
                let k = key(a.p);
                let e = self.cells.entry(k).or_insert_with(|| Surfel::new(f.cam.p, fr));
                e.add(a.p, nrm, col, wt, cw, f.cam.p, fr, a.desk);
                self.dirty.insert(k);
                n += 1;
                if a.desk {
                    st.desk_snapped += 1;
                }
            }
        }
        st.fused = n;
        st.ms_fuse = t2.elapsed().as_secs_f64() * 1e3;
        if n > 0 {
            self.changed = true;
        }
        self.last = st;
        n
    }
    /// 26 이웃 중 차 있는 칸 수
    fn neighbors(&self, k: &Key) -> usize {
        let mut c = 0;
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if (dx, dy, dz) != (0, 0, 0) && self.cells.contains_key(&(k.0 + dx, k.1 + dy, k.2 + dz)) {
                        c += 1;
                    }
                }
            }
        }
        c
    }
    fn shown_at(&self, k: &Key, s: &Surfel) -> bool {
        s.shown() && self.neighbors(k) >= 2
    }
    fn pt(s: &Surfel) -> ([f32; 3], [f32; 3], [u8; 3]) {
        let k = 1.0 / s.w.max(1e-9);
        let n = [s.n[0] * k, s.n[1] * k, s.n[2] * k];
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-6);
        let kc = 1.0 / s.cw.max(1e-9);
        (
            [s.p[0] * k, s.p[1] * k, s.p[2] * k],
            [n[0] / l, n[1] / l, n[2] / l],
            [(s.c[0] * kc).clamp(0.0, 255.0) as u8, (s.c[1] * kc).clamp(0.0, 255.0) as u8, (s.c[2] * kc).clamp(0.0, 255.0) as u8],
        )
    }
    /// 보이는 surfel 들(작은 외딴 덩어리 뺌: 4 mm 칸 26 연결 덩어리가 40 칸 미만이면 버림)
    fn export_all(&self) -> Vec<([f32; 3], [f32; 3], [u8; 3])> {
        let shown: Vec<(&Key, &Surfel)> = self.cells.iter().filter(|(k, s)| self.shown_at(k, s)).collect();
        let mut coarse: HashMap<Key, usize> = HashMap::new();
        for (k, _) in &shown {
            *coarse.entry((k.0.div_euclid(2), k.1.div_euclid(2), k.2.div_euclid(2))).or_default() += 1;
        }
        let mut comp: HashMap<Key, usize> = HashMap::new();
        let mut size = vec![];
        for c in coarse.keys() {
            if comp.contains_key(c) {
                continue;
            }
            let id = size.len();
            let mut stack = vec![*c];
            comp.insert(*c, id);
            let mut tot = 0;
            while let Some(q) = stack.pop() {
                tot += coarse[&q];
                for dz in -1..=1 {
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            let r = (q.0 + dx, q.1 + dy, q.2 + dz);
                            if coarse.contains_key(&r) && !comp.contains_key(&r) {
                                comp.insert(r, id);
                                stack.push(r);
                            }
                        }
                    }
                }
            }
            size.push(tot);
        }
        shown
            .into_iter()
            .filter(|(k, _)| size[comp[&(k.0.div_euclid(2), k.1.div_euclid(2), k.2.div_euclid(2))]] >= 40)
            .map(|(_, s)| Self::pt(s))
            .collect()
    }
    /// 뷰어 조각 쓰기(바뀐 칸만, 원자적): 처음 · 지운 칸이 보이는 수의 15 %(또는 40,000) 넘음 · 조각 200 개면 새 판(전체 한 조각,
    /// 옛 판 파일 지움), 아니면 바뀐 칸을 다음 조각으로. 돌려줌: 쓴 점 수
    pub fn flush(&mut self, dir: &std::path::Path) -> std::io::Result<usize> {
        let sd = dir.join("scene");
        std::fs::create_dir_all(&sd)?;
        let write = |p: std::path::PathBuf, pts: &[([f32; 3], [f32; 3], [u8; 3])]| -> std::io::Result<()> {
            let tmp = p.with_extension("ply.tmp");
            std::fs::write(&tmp, ply_n(pts))?;
            std::fs::rename(&tmp, &p)
        };
        let lim = (self.cells.len() * 15 / 100).max(40000);
        if self.run == 0 || self.removed > lim || self.chunks >= 200 {
            let old = self.run;
            self.run += 1;
            let pts = self.export_all();
            write(sd.join(format!("r{}_0.ply", self.run)), &pts)?;
            if old > 0 {
                for c in 0..200 {
                    let _ = std::fs::remove_file(sd.join(format!("r{old}_{c}.ply")));
                }
            }
            self.chunks = 1;
            self.removed = 0;
            self.dirty.clear();
            self.changed = false;
            return Ok(pts.len());
        }
        if self.dirty.is_empty() {
            return Ok(0);
        }
        let pts: Vec<_> = self.dirty.iter().filter_map(|k| self.cells.get(k).filter(|s| self.shown_at(k, s)).map(Self::pt)).collect();
        self.dirty.clear();
        self.changed = false;
        if pts.is_empty() {
            return Ok(0);
        }
        write(sd.join(format!("r{}_{}.ply", self.run, self.chunks)), &pts)?;
        self.chunks += 1;
        Ok(pts.len())
    }
    /// 여러 자세 스테레오 점(실제 기하): 무게 3, 다른 시점에서 확인된 것으로 침
    pub fn add_points(&mut self, pts: &[(kin::V3, [u8; 3])]) {
        let fr = self.frame;
        for (p, c) in pts {
            if !in_box(*p) {
                continue;
            }
            let k = key(*p);
            self.dirty.insert(k);
            let e = self.cells.entry(k).or_insert_with(|| Surfel::new(*p, fr));
            let n = if e.w > 0.0 { [e.n[0] as f64, e.n[1] as f64, e.n[2] as f64] } else { [0.0, 0.0, 1.0] };
            let nl = kin::norm(n).max(1e-9);
            e.add(*p, kin::scale(n, 1.0 / nl), [c[0] as f32, c[1] as f32, c[2] as f32], 3.0, 1.0, *p, fr, false);
            e.support = e.support.max(2);
            e.multi = true;
            self.changed = true;
        }
    }
    /// 저장해 둔 점 지도(scene_points.ply)를 읽어 이어 감: 점마다 surfel 하나(무게 2, 확인된 것으로)
    pub fn load_ply(&mut self, p: &std::path::Path) -> usize {
        let Ok(b) = std::fs::read(p) else { return 0 };
        let Some(i) = b.windows(11).position(|w| w == b"end_header\n").map(|i| i + 11) else { return 0 };
        let head = String::from_utf8_lossy(&b[..i]);
        let with_n = head.contains("property float nx");
        if !with_n {
            return 0; // 법선 없는 옛 형식(거르기 전 지도)은 이어 받지 않음
        }
        let stride = if with_n { 27 } else { 15 };
        let co = if with_n { 24 } else { 12 };
        let mut n = 0;
        for c in b[i..].chunks_exact(stride) {
            let f = |k: usize| f32::from_le_bytes([c[k], c[k + 1], c[k + 2], c[k + 3]]) as f64;
            let q = [f(0), f(4), f(8)];
            let nr = if with_n { [f(12), f(16), f(20)] } else { [0.0, 0.0, 1.0] };
            let e = self.cells.entry(key(q)).or_insert_with(|| Surfel::new(q, 0));
            e.add(q, nr, [c[co] as f32, c[co + 1] as f32, c[co + 2] as f32], 2.0, 2.0, q, 0, (q[2] - kin::DESK_Z).abs() < 1e-4);
            e.support = e.support.max(2);
            e.frames = e.frames.max(3);
            e.multi = true;
            n += 1;
        }
        n
    }
    pub fn len(&self) -> usize {
        self.cells.values().filter(|s| s.shown()).count()
    }
    pub fn ply(&self) -> Vec<u8> {
        ply_n(&self.export_all())
    }
}

/// PLY(x y z nx ny nz red green blue, 이진)
pub fn ply_n(pts: &[([f32; 3], [f32; 3], [u8; 3])]) -> Vec<u8> {
    use std::io::Write;
    let mut b = Vec::with_capacity(pts.len() * 27 + 260);
    write!(
        b,
        "ply\nformat binary_little_endian 1.0\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\nproperty float nz\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n",
        pts.len()
    )
    .unwrap();
    for (p, n, c) in pts {
        for v in p.iter().chain(n) {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(c);
    }
    b
}

/// 물체 원시 점: 최근 관측 4 번의 마스크 점을 1.5 mm 칸 평균으로 합침(오래된 관측까지 쌓으면 자세 흔들림만큼 번짐). 옮겨지면 비움
#[derive(Default, Clone)]
pub struct ObjPoints {
    frames: std::collections::VecDeque<Vec<([f32; 3], [u8; 3])>>,
    cells: HashMap<(i32, i32, i32), ([f64; 3], [f64; 3], f64)>,
}
impl ObjPoints {
    pub fn add(&mut self, pts: &[([f32; 3], [u8; 3])]) {
        const C: f64 = 0.0015;
        self.frames.push_back(pts.to_vec());
        while self.frames.len() > 4 {
            self.frames.pop_front();
        }
        self.cells.clear();
        for f in &self.frames {
            for (p, c) in f {
                let k = ((p[0] as f64 / C).floor() as i32, (p[1] as f64 / C).floor() as i32, (p[2] as f64 / C).floor() as i32);
                let e = self.cells.entry(k).or_insert(([0.0; 3], [0.0; 3], 0.0));
                for i in 0..3 {
                    e.0[i] += p[i] as f64;
                    e.1[i] += c[i] as f64;
                }
                e.2 += 1.0;
            }
        }
    }
    pub fn clear(&mut self) {
        self.frames.clear();
        self.cells.clear();
    }
    pub fn points(&self) -> Vec<([f32; 3], [u8; 3])> {
        self.cells
            .values()
            .map(|(s, c, n)| ([(s[0] / n) as f32, (s[1] / n) as f32, (s[2] / n) as f32], [(c[0] / n) as u8, (c[1] / n) as u8, (c[2] / n) as u8]))
            .collect()
    }
    pub fn xyz(&self) -> Vec<[f64; 3]> {
        self.cells.values().map(|(s, _, n)| [s[0] / n, s[1] / n, s[2] / n]).collect()
    }
}

/// 물체 마스크 화소의 점(최대 4000, 마스크 가장자리 3 px 는 뺌: 경계 깊이가 섞임)
pub fn mask_points(
    rgb: &[u8], w: usize, d: &vision::seg::Det, cam: &kin::Pose, intr: &kin::Intr, depth: &dyn kin::DepthSource, h: f64,
) -> Vec<([f32; 3], [u8; 3])> {
    let mut out = vec![];
    let step = (((d.w() * d.h()) as f64 / 4000.0).sqrt().ceil() as usize).max(2);
    for y in (d.y0..d.y1).step_by(step) {
        for x in (d.x0..d.x1).step_by(step) {
            if !(d.at(x, y) && d.at(x.saturating_sub(3), y) && d.at(x + 3, y) && d.at(x, y.saturating_sub(3)) && d.at(x, y + 3)) {
                continue;
            }
            if let Some(p) = depth.point(cam, intr, x as f64 + 0.5, y as f64 + 0.5, h) {
                let o = (y * w + x) * 3;
                out.push(([p[0] as f32, p[1] as f32, p[2] as f32], [rgb[o], rgb[o + 1], rgb[o + 2]]));
            }
        }
    }
    out
}
