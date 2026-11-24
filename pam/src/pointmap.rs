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

pub const CELL: f64 = 0.001;
/// 표본 간격(화소)
const STEP: usize = 2;
/// 카메라 거리 범위(m)
const RANGE: (f64, f64) = (0.08, 1.2);
/// 무게 상한(이 넘으면 비례로 줄여 새 관측이 따라가게)
const WMAX: f32 = 40.0;

type Key = (i32, i32, i32);

#[derive(Clone, Copy)]
struct Surfel {
    /// 무게 곱한 합
    p: [f32; 3],
    n: [f32; 3],
    /// 색(원본 ondevice 규칙): 가장 가까운 거리의 2 배 안에서 본 관측의 평균, 훨씬 가까운 관측이 오면 그 색에서 다시
    c: [f32; 3],
    cw: f32,
    best: f32,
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
        Surfel { p: [0.0; 3], n: [0.0; 3], c: [0.0; 3], cw: 0.0, best: 0.0, w: 0.0, support: 0, conflict: 0, frames: 0, last: fr, cam0: f3(cam), multi: false, desk: false }
    }
    fn pos(&self) -> kin::V3 {
        let k = 1.0 / self.w.max(1e-9);
        [(self.p[0] * k) as f64, (self.p[1] * k) as f64, (self.p[2] * k) as f64]
    }
    fn shown(&self) -> bool {
        self.support >= 2 && self.conflict * 2 <= self.support && (self.multi || self.frames >= 3)
    }
    fn add(&mut self, p: kin::V3, n: kin::V3, c: [f32; 3], w: f32, sat: bool, d: f32, cam: kin::V3, fr: u32, desk: bool) {
        if self.w + w > WMAX {
            let k = WMAX / (self.w + w);
            for i in 0..3 {
                self.p[i] *= k;
                self.n[i] *= k;
            }
            self.w *= k;
        }
        for i in 0..3 {
            self.p[i] += w * p[i] as f32;
            self.n[i] += w * n[i] as f32;
        }
        self.w += w;
        // 색: 가장 정면 · 가깝고 · 선명한 관측 하나(점수 d 가 클수록 좋음, 10 % 넘게 나은 관측이 오면 바꿈)
        if (!sat || self.cw == 0.0) && (self.cw == 0.0 || d > self.best * 1.1) {
            self.c = c;
            self.cw = 1.0;
            self.best = d;
        }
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

/// 확인용 덩어리 한 변(칸 수)
const BLK: i32 = 32;
fn blk_of(k: Key) -> Key {
    (k.0.div_euclid(BLK), k.1.div_euclid(BLK), k.2.div_euclid(BLK))
}
fn key_lod(p: kin::V3, z: f64) -> Key {
    let r: i32 = if z < 0.35 { 1 } else if z < 0.6 { 2 } else if z < 1.0 { 4 } else { 8 };
    let k = key(p);
    (k.0.div_euclid(r) * r, k.1.div_euclid(r) * r, k.2.div_euclid(r) * r)
}
fn key(p: kin::V3) -> Key {
    ((p[0] / CELL).floor() as i32, (p[1] / CELL).floor() as i32, (p[2] / CELL).floor() as i32)
}
/// 지도 범위: 고정 상자 없음(지도가 관측만큼 자람). 책상 아래 6 mm 넘는 점만 물리적으로 불가능해 뺌
fn in_box(p: kin::V3) -> bool {
    p[2] >= kin::DESK_Z - 0.006 && p.iter().all(|x| x.is_finite())
}

#[derive(Default)]
pub struct HeightMap {
    cells: HashMap<Key, Surfel>,
    frame: u32,
    pub changed: bool,
    /// 바뀐 칸(다음 조각에 실을 것), 이번 판 시작 뒤 지운 칸 수, 판 번호 · 조각 수(뷰어는 조각을 덧붙여 받음)
    dirty: HashSet<Key>,
    removed: usize,
    pub run: u64,
    pub chunks: u32,
    oct: Oct,
    /// 32 mm 덩어리 → 칸(시야 안 덩어리만 확인하려고)
    blk: HashMap<Key, Vec<Key>>,
    sharp_ref: f32,
    /// 누적 측정(scene/stats.json): 여러 시점 지지 · 반대 표본 수, 장면마다 지도 시간(최근 300)
    acc_agree: u64,
    acc_conflict: u64,
    ms_hist: std::collections::VecDeque<f64>,
    stats_written: Option<std::time::Instant>,
    /// 표면 지도(TSDF + Surface Nets), 면은 1 초에 한 번
    pub tsdf: crate::tsdf::Tsdf,
    mesh_written: Option<std::time::Instant>,
    /// 지난 장면의 측정: 표본 · 버린 이유별 수 · 확인/지움 · 노출 이득 · 시간(ms)
    pub last: MapStat,
    /// 책상 근처 4 mm 기둥의 최근 높이 표본(최대 16, PAM_DESK_COLUMN=1 일 때): 여러 장 중앙값이 책상이면 이 기둥 표본을 책상에 붙임
    cols: HashMap<(i32, i32), Vec<f32>>,
    /// 팔 자기 몸 부피(설정하면): 장면마다 `arm_at(q)` 로 그 관절값 부피 안 표본을 빼고, 지나간 1 cm 칸을 모아 둠(계획기 격자에서 뺌)
    arm: Option<(kin::Robot, kin::ArmVolume)>,
    arm_now: Option<kin::ArmPose>,
    swept: HashSet<(i32, i32, i32)>,
}

#[derive(Default, Clone, Debug, serde::Serialize)]
pub struct MapStat {
    pub samples: usize,
    pub fused: usize,
    pub desk_snapped: usize,
    pub drop_range: usize,
    /// 팔 부피 안이라 뺀 표본
    pub drop_arm: usize,
    pub drop_edge: usize,
    pub drop_below: usize,
    pub agree: usize,
    pub conflict: usize,
    pub removed: usize,
    pub gain: f32,
    pub ms_prep: f64,
    pub ms_verify: f64,
    pub ms_fuse: f64,
    pub ms_tsdf: f64,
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
    /// 팔 자기 몸 부피를 켬(받침 몸체는 빼고 만든 부피를 넘김)
    pub fn set_arm(&mut self, robot: kin::Robot, vol: kin::ArmVolume) {
        self.arm = Some((robot, vol));
    }
    /// 다음에 넣을 장면의 관절값: 그 팔 부피 안 표본을 빼고, 부피가 지나간 1 cm 칸을 모음
    pub fn arm_at(&mut self, q: &[f64; 6]) {
        let Some((robot, vol)) = &self.arm else { return };
        let a = vol.at(robot, q);
        let (lo, hi) = a.world_aabb();
        let f = |x: f64| (x / 0.01).floor() as i32;
        for ix in f(lo[0])..=f(hi[0]) {
            for iy in f(lo[1])..=f(hi[1]) {
                for iz in f(lo[2])..=f(hi[2]) {
                    let c = [(ix as f64 + 0.5) * 0.01, (iy as f64 + 0.5) * 0.01, (iz as f64 + 0.5) * 0.01];
                    if a.contains(c) {
                        self.swept.insert((ix, iy, iz));
                    }
                }
            }
        }
        self.arm_now = Some(a);
    }
    /// 팔이 지나간 1 cm 칸 수
    pub fn swept_len(&self) -> usize {
        self.swept.len()
    }
    /// 물체 윗면 높이(책상 위 m): 발자국 외곽선(위에서 본 볼록 다각형) 안, 여러 시점에서 확인된 칸(shown) 가운데
    /// 책상 위 3 mm 넘는 칸 높이의 80 % 값. 칸이 `min_cells` 보다 적으면 None.
    /// 단안 한 장의 물체 점보다 여러 장 · 여러 시점이 맞춘 지도가 높이를 덜 틀림(지우개 실물 12 mm 를 한 장 점은 6 mm 로)
    pub fn top_height(&self, hull: &[[f64; 2]], min_cells: usize) -> Option<f64> {
        if hull.len() < 3 {
            return None;
        }
        let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
        for p in hull {
            (x0, y0, x1, y1) = (x0.min(p[0]), y0.min(p[1]), x1.max(p[0]), y1.max(p[1]));
        }
        let inside = |x: f64, y: f64| {
            // 볼록 다각형: 모든 변에 대해 같은 쪽
            let mut sign = 0.0f64;
            for i in 0..hull.len() {
                let (a, b) = (hull[i], hull[(i + 1) % hull.len()]);
                let c = (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]);
                if c != 0.0 {
                    if sign == 0.0 {
                        sign = c.signum();
                    } else if c.signum() != sign {
                        return false;
                    }
                }
            }
            true
        };
        let (k0, k1) = (key([x0, y0, kin::DESK_Z]), key([x1, y1, kin::DESK_Z + 0.25]));
        let (b0, b1) = (blk_of(k0), blk_of(k1));
        let mut hs: Vec<f64> = vec![];
        for bx in b0.0..=b1.0 {
            for by in b0.1..=b1.1 {
                for bz in b0.2..=b1.2 {
                    let Some(ks) = self.blk.get(&(bx, by, bz)) else { continue };
                    for k in ks {
                        let Some(s) = self.cells.get(k) else { continue };
                        if !s.shown() || s.desk {
                            continue;
                        }
                        let p = s.pos();
                        let hz = p[2] - kin::DESK_Z;
                        if hz > 0.003 && hz < 0.25 && inside(p[0], p[1]) {
                            hs.push(hz);
                        }
                    }
                }
            }
        }
        if hs.len() < min_cells {
            return None;
        }
        hs.sort_by(|a, b| a.total_cmp(b));
        Some(hs[hs.len() * 8 / 10])
    }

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
                // 거리: 깊이 신뢰도가 있으면 그것으로(낮으면 버림, 고정 상한은 3 m 까지), 없으면 RANGE
                let cf = f.conf.map(|c| c[v * w + u]);
                let far = if cf.is_some() { 3.0 } else { RANGE.1 };
                if cf.is_some_and(|c| c < 0.15 + 0.25 * (z as f32 - 0.5).max(0.0)) {
                    st.drop_range += 1;
                    continue;
                }
                if !(RANGE.0..far).contains(&z) {
                    st.drop_range += 1;
                    continue;
                }
                if !(RANGE.0..RANGE.1).contains(&z) {
                    st.drop_range += 1;
                    continue;
                }
                // 먼 점(0.45 m 넘게)은 표본 넷 중 하나만(화소 발자국이 칸보다 커서 촘촘히 넣어도 잡음 칸만 늚)
                if z > 0.45 && (gx % 2 != 0 || gy % 2 != 0) {
                    continue;
                }
                let mut p = kin::add(f.cam.p, kin::mv(&f.cam.r, kin::scale(f.intr.cam_dir(uf, vf), z)));
                let hz = p[2] - kin::DESK_Z;
                let is_obj = f.obj.is_some_and(|o| o(u, v));
                // 책상으로 붙일 높이 띠: 물체 가면이 있으면 12 mm, 없으면 5 mm — 둘 다 단안 깊이 잡음(거리 비례, PAM_DESK_BAND_REL × z)보다 작지 않게
                let band = (if f.obj.is_some() { 0.012f64 } else { 0.005 }).max(desk_band_rel() * z as f64);
                let mut desk = false;
                if hz < -0.006 && !(is_obj && hz > -0.012) {
                    st.drop_below += 1;
                    continue;
                }
                // 시간 중앙값: 같은 기둥의 여러 장 높이 중앙값이 책상 띠 안이면, 한 장 잡음으로 뜬 표본(≤ 30 mm)도 책상
                let col_desk = desk_column() && !is_obj && hz < 0.03 && {
                    let c = self.cols.entry(((p[0] / 0.004).floor() as i32, (p[1] / 0.004).floor() as i32)).or_default();
                    if c.len() >= 16 {
                        c.remove(0);
                    }
                    c.push(hz as f32);
                    let mut s = c.clone();
                    s.sort_by(|a, b| a.total_cmp(b));
                    s.len() >= 3 && (s[s.len() / 2] as f64) < 0.005
                };
                if (hz < band && !is_obj) || hz < 0.0 || col_desk {
                    if let Some((pp, _)) = pl {
                        p = pp;
                        desk = true;
                    }
                }
                if !in_box(p) {
                    st.drop_range += 1;
                    continue;
                }
                // 팔 자기 몸(그 장면 관절값의 팔 부피 + 여유) 안: 자기 가면이 놓친 집게 · 고정대 · 카메라 둘레
                if !desk && self.arm_now.as_ref().is_some_and(|a| a.contains(p)) {
                    st.drop_arm += 1;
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
        // 표면 지도(TSDF): 걸러진 표본 깊이(책상 맞춤 반영)
        let tt = std::time::Instant::now();
        let zg: Vec<f32> = s.iter().map(|a| if a.ok && !a.desk { -kin::mtv(&f.cam.r, kin::sub(a.p, f.cam.p))[2] as f32 } else { 0.0 }).collect();
        self.tsdf.integrate(&crate::tsdf::Grid { z: &zg, gw, gh, s: STEP }, f.rgb, w, &f.cam, &f.intr);
        st.ms_tsdf = tt.elapsed().as_secs_f64() * 1e3;
        st.ms_prep = t0.elapsed().as_secs_f64() * 1e3;
        // 2. 여러 시점 확인(녹이기 전): 기존 surfel 을 지금 깊이에 투영
        let t1 = std::time::Instant::now();
        let mut kill = vec![];
        // 시야 안 덩어리(32 mm)만: 덩어리 가운데를 투영해 화면(+ 덩어리 반지름) 밖이면 건너뜀
        let bs = CELL * BLK as f64;
        let vis: Vec<Key> = self
            .blk
            .keys()
            .filter(|b| {
                let c = [(b.0 as f64 + 0.5) * bs, (b.1 as f64 + 0.5) * bs, (b.2 as f64 + 0.5) * bs];
                f.intr.project(&f.cam, c).is_some_and(|(u, v, d)| {
                    let m = 0.03 * f.intr.f / d;
                    u > -m && v > -m && u < w as f64 + m && v < h as f64 + m
                })
            })
            .copied()
            .collect();
        let vis: HashSet<Key> = vis.into_iter().collect();
        for (k, sf) in self.cells.iter_mut() {
            if !vis.contains(&blk_of(*k)) {
                continue;
            }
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
                // 책상 칸(FK 평면)은 훨씬 더 엄격히(먼 · 배율 틀린 장면 몇 개가 책상을 지우지 않게)
                let need = if sf.desk { 3 * sf.support as u32 + 6 } else { sf.support as u32 };
                if sf.conflict >= 3 && sf.conflict as u32 > need {
                    kill.push(*k);
                }
            }
        }
        for k in &kill {
            self.cells.remove(k);
            let b = blk_of(*k);
            if let Some(v) = self.blk.get_mut(&b) {
                v.retain(|x| x != k);
                if v.is_empty() {
                    self.blk.remove(&b);
                }
            }
            self.dirty.remove(k);
            if let Some(nk) = self.oct.where_.get(k) {
                if let Some(n) = self.oct.nodes.get_mut(nk) {
                    n.changed = true;
                }
            }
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
                        let lm = luma(sf.c);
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
        // 사진 선명도(4 px 간격 라플라시안 절댓값 평균) ÷ 지수 평균 → 0.3–1.5
        let ks = {
            let g = |x: usize, y: usize| {
                let o = (y * w + x) * 3;
                (f.rgb[o] as f32 + f.rgb[o + 1] as f32 + f.rgb[o + 2] as f32) / 3.0
            };
            let (mut s2, mut n2) = (0f32, 0f32);
            for y in (4..h - 4).step_by(8) {
                for x in (4..w - 4).step_by(8) {
                    s2 += (4.0 * g(x, y) - g(x - 2, y) - g(x + 2, y) - g(x, y - 2) - g(x, y + 2)).abs();
                    n2 += 1.0;
                }
            }
            let sh = s2 / n2.max(1.0);
            self.sharp_ref = if self.sharp_ref == 0.0 { sh } else { 0.95 * self.sharp_ref + 0.05 * sh };
            (sh / self.sharp_ref.max(1e-3)).clamp(0.3, 1.5)
        };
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
                // 색은 화소 그대로(원본처럼), 노출 이득은 측정만
                let col = raw;
                // 칸 크기는 거리 비례(원본 ondevice 의 LOD 저장처럼): 0.35 m 안 1 mm, 0.6 m 안 2 mm, 1 m 안 4 mm, 그 너머 8 mm —
                // 먼 단안 깊이 잡음이 고운 칸을 끝없이 만들지 않게. 키는 고운 칸 단위로 굵은 격자에 맞춤
                let k = key_lod(a.p, a.z as f64);
                if !self.cells.contains_key(&k) {
                    self.blk.entry(blk_of(k)).or_default().push(k);
                }
                let e = self.cells.entry(k).or_insert_with(|| Surfel::new(f.cam.p, fr));
                // 색 점수: cos(보는 각) × (0.25 m / 거리)² × 사진 선명도
                let score = cosv as f32 * (0.25 / a.z).powi(2) * ks;
                e.add(a.p, nrm, col, wt, sat, score, f.cam.p, fr, a.desk);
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
        self.acc_agree += st.agree as u64;
        self.acc_conflict += st.conflict as u64;
        self.ms_hist.push_back(t0.elapsed().as_secs_f64() * 1e3);
        while self.ms_hist.len() > 300 {
            self.ms_hist.pop_front();
        }
        // 쓰레기 치우기(50 장마다): 한 장면에서만 보이고 30 장 넘게 다시 안 보인 칸은 지움(먼 깊이 잡음이 칸을 끝없이 늘리지 않게)
        if fr % 50 == 0 {
            let old: Vec<Key> = self.cells.iter().filter(|(_, s)| s.frames < 2 && fr.saturating_sub(s.last) > 30).map(|(k, _)| *k).collect();
            for k in &old {
                self.cells.remove(k);
                if let Some(nk) = self.oct.where_.get(k) {
                    if let Some(n) = self.oct.nodes.get_mut(nk) {
                        n.changed = true;
                    }
                }
            }
            self.removed += old.len();
            if !old.is_empty() {
                // 덩어리 색인 다시(칸 목록은 덩어리 존재만 씀)
                self.blk.clear();
                for k in self.cells.keys() {
                    self.blk.entry(blk_of(*k)).or_default().push(*k);
                }
            }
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
        (
            [s.p[0] * k, s.p[1] * k, s.p[2] * k],
            [n[0] / l, n[1] / l, n[2] / l],
            [s.c[0].clamp(0.0, 255.0) as u8, s.c[1].clamp(0.0, 255.0) as u8, s.c[2].clamp(0.0, 255.0) as u8],
        )
    }
    fn export_all(&self) -> Vec<([f32; 3], [f32; 3], [u8; 3])> {
        self.export_keys().iter().map(|k| Self::pt(&self.cells[k])).collect()
    }
    /// 보이는 surfel 칸(작은 외딴 덩어리 뺌: 4 mm 칸 26 연결 덩어리의 칸 수가 150 미만이면 버림)
    fn export_keys(&self) -> Vec<Key> {
        let shown: Vec<(&Key, &Surfel)> = self.cells.iter().filter(|(k, s)| self.shown_at(k, s)).collect();
        let mut coarse: HashMap<Key, usize> = HashMap::new();
        for (k, _) in &shown {
            *coarse.entry((k.0.div_euclid(4), k.1.div_euclid(4), k.2.div_euclid(4))).or_default() += 1;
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
            .filter(|(k, _)| size[comp[&(k.0.div_euclid(4), k.1.div_euclid(4), k.2.div_euclid(4))]] >= 150)
            .map(|(k, _)| *k)
            .collect()
    }
    /// 뷰어 출력(원본 ondevice 옥트리 형식, 원본 뷰어의 Potree 식 LOD · EDL 경로가 그대로 그림):
    /// `scene/<판>/n<수준>_<x>_<y>_<z>.bin`(점마다 u16×3 노드 안 위치, 뒤에 RGB) + `scene/<판>/octree.json`.
    /// 점은 자기 칸(수준 L 간격 = CELL·2^(DEPTH−L))이 아직 빈 가장 굵은 수준의 노드 하나에 들어간다.
    /// 처음 · 지운 칸이 보이는 수의 15 %(또는 40,000) 넘으면 새 판(전부 다시), 아니면 새로 보이게 된 칸을 놓고 바뀐 노드만 다시 씀
    /// (점이 는 노드는 바로, 색 · 위치만 바뀐 노드는 2 초에 한 번). 돌려줌: 쓴 노드 수
    pub fn flush(&mut self, dir: &std::path::Path) -> std::io::Result<usize> {
        if self.mesh_written.is_none_or(|t| t.elapsed().as_secs_f64() >= 1.0) {
            self.flush_mesh(dir)?;
        }
        self.flush_points(dir)
    }
    /// 표면 지도의 바뀐 구역 면 쓰기(꼭짓점 색 = 점 지도의 가장 가까운 칸 색). 돌려줌: 쓴 구역 수
    pub fn flush_mesh(&mut self, dir: &std::path::Path) -> std::io::Result<usize> {
        if !self.tsdf.has_dirty() {
            return Ok(0);
        }
            let cells = &self.cells;
            let col = |p: [f32; 3]| -> Option<[u8; 3]> {
                let k = key([p[0] as f64, p[1] as f64, p[2] as f64]);
                let mut best: Option<(f32, [u8; 3])> = None;
                for dz in -1..=1 {
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            if let Some(s) = cells.get(&(k.0 + dx, k.1 + dy, k.2 + dz)) {
                                let (q, _, c) = Self::pt(s);
                                let d = (q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2) + (q[2] - p[2]).powi(2);
                                if best.is_none_or(|b| d < b.0) {
                                    best = Some((d, c));
                                }
                            }
                        }
                    }
                }
                best.map(|b| b.1)
            };
        let n = self.tsdf.write_dirty(dir, &col)?;
        self.mesh_written = Some(std::time::Instant::now());
        Ok(n)
    }
    fn flush_points(&mut self, dir: &std::path::Path) -> std::io::Result<usize> {
        if self.stats_written.is_none_or(|t| t.elapsed().as_secs_f64() >= 2.0) {
            let mut v: Vec<f64> = self.ms_hist.iter().copied().collect();
            v.sort_by(|a, b| a.total_cmp(b));
            let q = |f: f64| if v.is_empty() { 0.0 } else { v[((v.len() - 1) as f64 * f) as usize] };
            let j = serde_json::json!({"agree": self.acc_agree, "conflict": self.acc_conflict,
                "conflict_rate": self.acc_conflict as f64 / (self.acc_agree + self.acc_conflict).max(1) as f64,
                "map_ms_p50": q(0.5), "map_ms_p95": q(0.95), "cells": self.cells.len(), "frames": self.frame, "last": self.last});
            let p = dir.join("scene/stats.json");
            let _ = std::fs::create_dir_all(dir.join("scene"));
            let _ = std::fs::write(&p, serde_json::to_vec(&j).unwrap());
            self.stats_written = Some(std::time::Instant::now());
        }
        let lim = (self.cells.len() * 15 / 100).max(40000);
        let fresh = self.run == 0 || self.removed > lim;
        if fresh {
            let old = self.run;
            let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
            self.run = (t % 100_000_000) * 16 + (old % 16 + 1) % 16;
            self.oct = Oct::default();
            self.removed = 0;
            self.dirty.clear();
            let keep: HashSet<Key> = self.export_keys().into_iter().collect();
            let mut ks: Vec<Key> = keep.into_iter().collect();
            ks.sort();
            for k in ks {
                self.oct.place(k);
            }
            // 옛 판 폴더 · 조각 파일 지움
            if let Ok(rd) = std::fs::read_dir(dir.join("scene")) {
                for e in rd.flatten() {
                    let n = e.file_name().to_string_lossy().into_owned();
                    if n != "desk" && n != "stats.json" && n != self.run.to_string() {
                        let p = e.path();
                        let _ = if p.is_dir() { std::fs::remove_dir_all(&p) } else { std::fs::remove_file(&p) };
                    }
                }
            }
        } else {
            for k in std::mem::take(&mut self.dirty) {
                match self.oct.where_.get(&k).copied() {
                    Some(nk) => {
                        self.oct.nodes.get_mut(&nk).unwrap().changed = true;
                    }
                    None => {
                        if self.cells.get(&k).is_some_and(|s| self.shown_at(&k, s)) {
                            self.oct.place(k);
                        }
                    }
                }
            }
        }
        self.changed = false;
        let sub = format!("scene/{}", self.run);
        let nd = dir.join(&sub);
        std::fs::create_dir_all(&nd)?;
        let now = std::time::Instant::now();
        let slow = fresh || self.oct.last_full.is_none_or(|t| now.duration_since(t).as_secs_f64() > 2.0);
        if slow {
            self.oct.last_full = Some(now);
        }
        // 한 번에 쓰는 점 수 상한(새 판은 전부): 점이 는 노드 먼저, 그다음 색 · 위치만 바뀐 노드(남은 것은 다음 번에)
        let mut cand: Vec<(bool, usize, (u32, Key))> = self.oct.nodes.iter().filter(|(_, n)| n.grew || (slow && n.changed)).map(|(k, n)| (!n.grew, n.keys.len(), *k)).collect();
        cand.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
        let budget = if fresh { usize::MAX } else { 60_000 };
        let mut sum = 0;
        let todo: Vec<(u32, Key)> = cand
            .into_iter()
            .take_while(|c| {
                let ok = sum < budget;
                sum += c.1;
                ok
            })
            .map(|c| c.2)
            .collect();
        for nk in &todo {
            let b = self.node_bytes(nk);
            let n = self.oct.nodes.get_mut(nk).unwrap();
            n.grew = false;
            n.changed = false;
            n.ver += 1;
            n.written = n.keys.len();
            let p = nd.join(format!("n{}_{}_{}_{}.bin", nk.0, nk.1.0, nk.1.1, nk.1.2));
            let tmp = p.with_extension("bin.tmp");
            std::fs::write(&tmp, b)?;
            std::fs::rename(&tmp, &p)?;
        }
        if !todo.is_empty() || fresh {
            self.chunks = self.chunks.wrapping_add(1);
            let idx: Vec<[i64; 6]> = self.oct.nodes.iter().filter(|(_, n)| n.written > 0).map(|(k, n)| [k.0 as i64, k.1.0 as i64, k.1.1 as i64, k.1.2 as i64, n.written as i64, n.ver as i64]).collect();
            let j = serde_json::json!({"run": self.run, "voxel": CELL, "g": OCT_G, "depth": OCT_DEPTH, "nodes": idx});
            let p = nd.join("octree.json");
            let tmp = p.with_extension("json.tmp");
            std::fs::write(&tmp, serde_json::to_vec(&j).unwrap())?;
            std::fs::rename(&tmp, &p)?;
        }
        Ok(todo.len())
    }
    /// 뷰어 view.json 의 scene_points.octree
    pub fn octree_json(&self) -> serde_json::Value {
        serde_json::json!({"run": self.run, "ver": self.chunks, "path": format!("scene/{}/octree.json", self.run), "dir": format!("scene/{}", self.run),
            "voxel": CELL, "g": OCT_G, "depth": OCT_DEPTH, "n": self.oct.where_.len()})
    }
    /// 노드 파일 바이트: 점마다 u16×3 위치(노드 원점에서 한 변의 1/65535), 뒤에 RGB 블록(지워진 칸은 뺌)
    fn node_bytes(&self, nk: &(u32, Key)) -> Vec<u8> {
        let nd = &self.oct.nodes[nk];
        let size = CELL * (OCT_G << (OCT_DEPTH - nk.0)) as f64;
        let o = [nk.1.0 as f64 * size, nk.1.1 as f64 * size, nk.1.2 as f64 * size];
        let mut b = Vec::with_capacity(nd.keys.len() * 9);
        let mut cols = Vec::with_capacity(nd.keys.len() * 3);
        for k in &nd.keys {
            let (p, c) = match self.cells.get(k) {
                Some(s) => {
                    let (p, _, c) = Self::pt(s);
                    (p, c)
                }
                // 지운 칸: 노드 점 수를 지키려고 칸 가운데 · 검정 대신 책상 아래로 숨김(다음 새 판에서 빠짐)
                None => ([(k.0 as f64 * CELL) as f32, (k.1 as f64 * CELL) as f32, (kin::DESK_Z - 0.5) as f32], [0, 0, 0]),
            };
            for i in 0..3 {
                let q = ((p[i] as f64 - o[i]) / size * 65535.0).round().clamp(0.0, 65535.0) as u16;
                b.extend_from_slice(&q.to_le_bytes());
            }
            cols.extend_from_slice(&c);
        }
        b.extend_from_slice(&cols);
        b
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
            if !self.cells.contains_key(&k) {
                self.blk.entry(blk_of(k)).or_default().push(k);
            }
            let e = self.cells.entry(k).or_insert_with(|| Surfel::new(*p, fr));
            let n = if e.w > 0.0 { [e.n[0] as f64, e.n[1] as f64, e.n[2] as f64] } else { [0.0, 0.0, 1.0] };
            let nl = kin::norm(n).max(1e-9);
            e.add(*p, kin::scale(n, 1.0 / nl), [c[0] as f32, c[1] as f32, c[2] as f32], 3.0, false, 1.0, *p, fr, false);
            e.support = e.support.max(2);
            e.multi = true;
            self.changed = true;
        }
    }
    /// 저장해 둔 점 지도(scene_points.ply)를 읽어 이어 감: 점마다 surfel 하나(무게 2, 확인된 것으로 — 지지 3 · 장면 3)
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
            if !self.cells.contains_key(&key(q)) {
                self.blk.entry(blk_of(key(q))).or_default().push(key(q));
            }
            let e = self.cells.entry(key(q)).or_insert_with(|| Surfel::new(q, 0));
            e.add(q, nr, [c[co] as f32, c[co + 1] as f32, c[co + 2] as f32], 2.0, false, 1.0, q, 0, (q[2] - kin::DESK_Z).abs() < 1e-4);
            // 저장된 점은 내보낼 때 이미 여러 시점 확인을 통과한 칸: 계획기 격자(지지 3 이상)에도 들어가게 3
            e.support = e.support.max(3);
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
    /// 보이는 점의 xyz(로봇 기준): 물리 계획기 점 지도 장애물(twin)
    /// 물리 계획기 장애물용 점(5 mm 높이 격자, 기둥마다 가장 높은 점 하나). 물체 발자국 없이 = `plan_points(&[])`
    pub fn xyz_f32(&self) -> Vec<[f32; 3]> {
        self.plan_points(&[])
    }

    /// 물리 계획기 장애물용 높이 격자(5 mm 기둥마다 윗면 한 점). 넣는 칸:
    /// - 보이는 칸(여러 장 · 여러 시점 지지)이면서 지지 장면 3 이상
    /// - 책상 칸(책상 평면에 붙인 칸)이 아니고, 책상 위 높이가 책상 잡음 띠(PAM_PLAN_DESK_MM, 기본 8 mm)보다 높음
    /// - 물체 발자국(`objects`, 위에서 본 볼록 다각형 + 10 mm) 밖 — 물체는 계획기에 상자로 따로 들어가므로 두 번 세지 않음
    /// - 국소 받침면(6.5 cm 창 낮은 기둥 윗면 평면) + 띠보다 높은 기둥만(넓고 평평하거나 기운 낮은 층은 바닥으로)
    /// - 떠 있는 작은 덩어리(가장 낮은 점이 10 cm 위, 70 기둥 미만: 팔 자신 · 허상) 뺌
    /// 기둥은 같은 높이대 이웃 기둥이 2 개 이상일 때만(외딴 잡음 기둥 뺌)
    pub fn plan_points(&self, objects: &[Vec<[f64; 2]>]) -> Vec<[f32; 3]> {
        const G: f64 = 0.005;
        let band = std::env::var("PAM_PLAN_DESK_MM").ok().and_then(|s| s.parse::<f64>().ok()).unwrap_or(8.0) / 1000.0;
        let in_hull = |hull: &[[f64; 2]], x: f64, y: f64| -> bool {
            if hull.len() < 3 {
                return false;
            }
            // 볼록 다각형을 10 mm 넓혀서: 각 변에서 바깥쪽으로 10 mm 까지 안(기억 외곽선이 물체 가장자리를 몇 mm 덜 덮음)
            let mut sign = 0.0f64;
            for i in 0..hull.len() {
                let (a, b) = (hull[i], hull[(i + 1) % hull.len()]);
                let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
                let len = (ex * ex + ey * ey).sqrt().max(1e-9);
                let c = (ex * (y - a[1]) - ey * (x - a[0])) / len;
                if sign == 0.0 && c.abs() > 1e-12 {
                    sign = c.signum();
                }
                if c * sign < -0.010 {
                    return false;
                }
            }
            true
        };
        // 기둥마다 (가장 높은 점, 가장 낮은 점): 책상 위 2 mm 넘는 보이는 칸(책상 칸 · 물체 발자국 안 제외)
        let mut cols: HashMap<(i32, i32), (f32, f32)> = HashMap::new();
        for (k, s) in &self.cells {
            if s.desk || s.support < 3 || !self.shown_at(k, s) {
                continue;
            }
            let p = s.pos();
            let hz = p[2] - kin::DESK_Z;
            if !(0.002..0.6).contains(&hz) {
                continue;
            }
            // 팔이 지나간 칸(1 cm)이면서 책상 위 3 cm 넘는 칸: 팔 자기 몸이 찍혔을 수 있어 계획기 장애물에서 뺌(낮은 칸은 잡으려 내려간 물체 자리라 그대로)
            if hz > 0.03 && self.swept.contains(&((p[0] / 0.01).floor() as i32, (p[1] / 0.01).floor() as i32, (p[2] / 0.01).floor() as i32)) {
                continue;
            }
            if objects.iter().any(|h| in_hull(h, p[0], p[1])) {
                continue;
            }
            let c = ((p[0] / G).floor() as i32, (p[1] / G).floor() as i32);
            let e = cols.entry(c).or_insert((f32::MIN, f32::MAX));
            e.0 = e.0.max(hz as f32);
            e.1 = e.1.min(hz as f32);
        }
        // 받침면(국소 바닥): 6.5 cm 창 안 낮은(4.5 cm 미만) 기둥 윗면에 평면을 맞추고(위로 4 mm 넘게 튀는 기둥은 빼며 세 번),
        // 그 평면의 이 기둥 자리 높이를 바닥으로 봄 — 넓고 평평하거나 기운 낮은 층(종이 · 매트 · 천 · 깊이가 뜬 책상)은 장애물이 아니고,
        // 바닥 + 띠보다 높은 기둥만 장애물. 창 안 낮은 기둥이 30 개 미만이면 바닥 = 책상
        const R: i32 = 6;
        let floor_at = |c: (i32, i32)| -> f32 {
            let mut v: Vec<(f64, f64, f64)> = vec![];
            for dx in -R..=R {
                for dy in -R..=R {
                    if let Some(e) = cols.get(&(c.0 + dx, c.1 + dy)) {
                        if e.0 < 0.045 {
                            v.push((dx as f64, dy as f64, e.0 as f64));
                        }
                    }
                }
            }
            if v.len() < 30 {
                return 0.0;
            }
            let mut p = [v.iter().map(|x| x.2).fold(f64::MAX, f64::min), 0.0, 0.0];
            for it in 0..4 {
                let keep: Vec<&(f64, f64, f64)> = if it == 0 { v.iter().collect() } else { v.iter().filter(|x| x.2 - (p[0] + p[1] * x.0 + p[2] * x.1) < 0.004).collect() };
                if keep.len() < 20 {
                    break;
                }
                let (mut a, mut b) = ([[0f64; 3]; 3], [0f64; 3]);
                for x in &keep {
                    let r = [1.0, x.0, x.1];
                    for i in 0..3 {
                        for j in 0..3 {
                            a[i][j] += r[i] * r[j];
                        }
                        b[i] += r[i] * x.2;
                    }
                }
                if let Some(s) = crate::depth::solve3(a, b) {
                    p = s;
                }
            }
            p[0].max(0.0) as f32
        };
        // 떠 있는 작은 덩어리(기둥의 가장 낮은 점이 책상 위 10 cm 넘고, 8 연결 덩어리가 70 기둥 미만): 팔 자신 · 허상으로 보고 뺌
        let floating: HashSet<(i32, i32)> = cols.iter().filter(|(_, e)| e.1 > 0.10).map(|(c, _)| *c).collect();
        let mut drop: HashSet<(i32, i32)> = HashSet::new();
        let mut seen: HashSet<(i32, i32)> = HashSet::new();
        for &c in &floating {
            if !seen.insert(c) {
                continue;
            }
            let mut comp = vec![c];
            let mut i = 0;
            while i < comp.len() {
                let q = comp[i];
                i += 1;
                for dx in -1..=1 {
                    for dy in -1..=1 {
                        let r = (q.0 + dx, q.1 + dy);
                        if floating.contains(&r) && seen.insert(r) {
                            comp.push(r);
                        }
                    }
                }
            }
            if comp.len() < 70 {
                drop.extend(comp);
            }
        }
        let mut obst: HashMap<(i32, i32), f32> = HashMap::new();
        for (&c, &(top, _)) in &cols {
            if drop.contains(&c) {
                continue;
            }
            if top as f64 > floor_at(c) as f64 + band {
                obst.insert(c, top);
            }
        }
        let mut out = Vec::with_capacity(obst.len());
        for (&(cx, cy), &z) in &obst {
            let mut nb = 0;
            for dx in -1..=1 {
                for dy in -1..=1 {
                    if (dx, dy) != (0, 0) && obst.get(&(cx + dx, cy + dy)).is_some_and(|z2| (z2 - z).abs() < 0.02) {
                        nb += 1;
                    }
                }
            }
            if nb >= 2 {
                out.push([((cx as f64 + 0.5) * G) as f32, ((cy as f64 + 0.5) * G) as f32, (z as f64 + kin::DESK_Z) as f32]);
            }
        }
        out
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

/// Potree 식 옥트리(원본 ondevice `maps::SceneMap` 과 같은 규칙): 수준 L 의 점 간격 = CELL·2^(DEPTH−L), 노드 한 변 = 간격 × G
pub const OCT_DEPTH: u32 = 5;
pub const OCT_G: i32 = 32;

#[derive(Default)]
pub struct OctNode {
    keys: Vec<Key>,
    ver: u32,
    written: usize,
    grew: bool,
    changed: bool,
}

#[derive(Default)]
pub struct Oct {
    occ: [HashSet<Key>; OCT_DEPTH as usize],
    nodes: HashMap<(u32, Key), OctNode>,
    where_: HashMap<Key, (u32, Key)>,
    last_full: Option<std::time::Instant>,
}
impl Oct {
    fn place(&mut self, k: Key) {
        let co = |k: Key, r: i32| (k.0.div_euclid(r), k.1.div_euclid(r), k.2.div_euclid(r));
        let mut lv = OCT_DEPTH;
        for l in 0..OCT_DEPTH {
            if self.occ[l as usize].insert(co(k, 1 << (OCT_DEPTH - l))) {
                lv = l;
                break;
            }
        }
        let nk = (lv, co(k, OCT_G << (OCT_DEPTH - lv)));
        let n = self.nodes.entry(nk).or_default();
        n.keys.push(k);
        n.grew = true;
        self.where_.insert(k, nk);
    }
}

/// 책상 띠의 거리 비례 몫(PAM_DESK_BAND_REL, 기본 0 = 고정 띠만)
fn desk_band_rel() -> f64 {
    static V: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PAM_DESK_BAND_REL").ok().and_then(|s| s.parse().ok()).unwrap_or(0.0))
}

/// 책상 기둥 시간 중앙값(PAM_DESK_COLUMN=1, 기본 꺼짐)
fn desk_column() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PAM_DESK_COLUMN").is_ok_and(|s| s == "1"))
}
