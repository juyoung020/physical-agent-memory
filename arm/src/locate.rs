//! 손목 사진 한 장에서 아는 모양 · 크기의 물체 자리 찾기(모델 맞추기). `pam-arm pick-real` 의 다시 보기와 닫기 전 확인이 쓴다.
//!
//! 색 덩어리 가운데를 평면에 비추는 대신, 물체 모델(컵 · 상자 · 누운 원통, 크기 앎)을 책상 위 후보 자리(x, y, 방향)에 놓고
//! 손목 카메라(FK × 보정)로 비춘 실루엣이 사진과 가장 맞는 자리를 찾는다(영역 기반 자세 맞추기: PWP3D · RBOT 와 같은 생각, 실루엣 안 = 물체,
//! 바로 바깥 띠 = 배경). 실루엣을 3D 로 비추므로 옆면 · 윗면이 섞여 생기는 시차 치우침이 없고, 크기를 알아 모양이 다른 덩어리(그림자 · 집게)는 맞지 않는다.
//!
//! 화소 증거(2 화소 칸, 320 × 240):
//! - 집게(kin 자기 마스크, 지금 집게 각으로 그림) = 모름(점수에서 뺌).
//! - 책상 기준 = 집게가 아닌 화소 색도(r, g)의 가장 많은 칸(그림자는 색도를 바꾸지 않아 그늘진 책상도 같은 칸)과 그 색도 화소의 밝기 80 % 값(사진마다 잰다).
//! - 색도가 책상과 CHROMA_OBJ(어두운 화소는 색도 잡음만큼 더) 넘게 다름 = 물체(+1). 책상 밝기의 DARK_OBJ 배보다 어두움 = 물체(+1, 그림자는 이만큼 어둡지 않다).
//!   색도가 책상과 같고 밝음 = 책상(−1). 색도가 같고 어둡기만 함 = 그림자일 수 있음(0, 어느 쪽에도 세지 않음).
//! - 깊이(D435, 컬러에 맞춤)가 사진의 DEPTH_MIN_VALID 넘게 있으면(카메라가 17 cm 밖) 깊이 점에 책상 평면을 다시 맞추고, 그 위 6 mm(+ 거리의 1 %) 넘는 점 = 물체(+2),
//!   책상 높이 점 가운데 색이 물체가 아닌 칸 = 책상(−2, 뒤집힌 컵의 속 바닥처럼 책상 높이인 물체 면은 색으로 남는다).
//!   17 cm 안에서는 깊이가 거의 없거나 가짜라 쓰지 않는다(모양 · 카메라 기하만으로 찾는다).
//!
//! 점수 = 실루엣 안 증거 합 − 바깥 띠(BAND) 증거 합. 찾음 조건: 실루엣 안 판정(물체 · 책상) 화소 가운데 물체 몫 ≥ FILL_MIN, 띠의 아는 화소 가운데 물체 몫 ≤ SPILL_MAX,
//! 실루엣의 일정 몫([`Search`]: 자리 재기 35 %, 넓게 찾기 12 %) 이상이 화면 안 · 집게 밖.
use crate::grip::Grip;
use kin::{Intr, Pose, Robot, V3};
use rayon::prelude::*;

/// 증거 칸(화소)
const S: usize = 2;
/// 색도(r, g, b 를 합으로 나눈 것) 거리: 이보다 멀면 물체, 이보다 가까우면 책상 색
const CHROMA_OBJ: f64 = 0.06;
const CHROMA_DESK: f64 = 0.035;
/// 책상 밝기 대비: 이보다 어두우면 물체(그림자는 주변 빛이 있어 이만큼 어둡지 않다), 이보다 밝으면 책상
const DARK_OBJ: f64 = 0.18;
const DESK_MIN: f64 = 0.72;
/// 깊이를 쓰는 조건(유효 화소 몫)과 물체 높이 문턱(m)
const DEPTH_MIN_VALID: f64 = 0.25;
const DEPTH_OBJ: f64 = 0.006;
const DEPTH_DESK: f64 = 0.003;
/// 바깥 띠 너비(m): 모델을 이만큼 키운 실루엣 − 모델 실루엣
const BAND: f64 = 0.004;
/// 찾음 조건
const FILL_MIN: f64 = 0.6;
const SPILL_MAX: f64 = 0.3;

/// 찾는 방식: 범위(m, 기대 자리 둘레), 화면 안 · 집게 밖 몫의 하한, 실루엣 안 물체 칸(2 화소 칸) 수의 하한
#[derive(Clone, Copy, Debug)]
pub struct Search {
    pub radius: f64,
    pub visible_min: f64,
    pub min_cells: f64,
}

impl Search {
    /// 자리 재기: 실루엣의 35 % 이상이 보이는 자리만
    pub const fn precise(radius: f64) -> Search {
        Search { radius, visible_min: 0.35, min_cells: 0.0 }
    }
    /// 넓게 찾기(물체가 믿는 자리에서 수 cm 벗어나 사진 가장자리에 걸린 때): 70 mm 안, 실루엣의 12 % 만 보여도(물체 칸 60 개 = 240 화소 이상).
    /// 그 자리로 카메라를 옮겨 다시 재는 데만 쓴다
    pub const WIDE: Search = Search { radius: 0.07, visible_min: 0.12, min_cells: 60.0 };
}
const DECIDED_MIN: f64 = 0.3;
/// 찾는 격자: 거친 칸(m) · 고운 칸(m) · 방향 칸(rad)
const COARSE: f64 = 0.002;
const FINE: f64 = 0.0005;
const YAW_COARSE: f64 = 0.0873;
const YAW_FINE: f64 = 0.0175;
/// 원 · 타원 둘레 점 수
const RING: usize = 32;

/// 물체 모양(m). 컵 = 선 원통(뒤집힌 병뚜껑 · 컵), 상자, 누운 원통(축 = 가로 방향, 단면 폭 · 높이)
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    Cup { d: f64, h: f64 },
    Box { lx: f64, ly: f64, lz: f64 },
    Lying { len: f64, wid: f64, hei: f64 },
}

impl Shape {
    /// 방향 대칭 주기(rad). None = 둥글어 방향이 없음
    pub fn period(&self) -> Option<f64> {
        let pi = std::f64::consts::PI;
        match *self {
            Shape::Cup { .. } => None,
            Shape::Box { lx, ly, .. } if (lx - ly).abs() < 0.002 => Some(pi / 2.0),
            _ => Some(pi),
        }
    }
    /// 가로 반너비(m): 가운데에서 가장 먼 둘레까지
    pub fn half_width(&self) -> f64 {
        match *self {
            Shape::Cup { d, .. } => 0.5 * d,
            Shape::Box { lx, ly, .. } => 0.5 * lx.hypot(ly),
            Shape::Lying { len, wid, .. } => 0.5 * len.hypot(wid),
        }
    }
    /// 키(m)
    pub fn height(&self) -> f64 {
        match *self {
            Shape::Cup { h, .. } => h,
            Shape::Box { lz, .. } => lz,
            Shape::Lying { hei, .. } => hei,
        }
    }
    /// 가로를 양쪽 m 씩, 높이를 위로 m 키운 모양(바깥 띠)
    fn grown(&self, m: f64) -> Shape {
        match *self {
            Shape::Cup { d, h } => Shape::Cup { d: d + 2.0 * m, h: h + m },
            Shape::Box { lx, ly, lz } => Shape::Box { lx: lx + 2.0 * m, ly: ly + 2.0 * m, lz: lz + m },
            Shape::Lying { len, wid, hei } => Shape::Lying { len: len + 2.0 * m, wid: wid + 2.0 * m, hei: hei + m },
        }
    }
    /// 볼록 모양의 둘레 꼭짓점(세계): 책상(DESK_Z) 위 (c, 방향 yaw)
    pub fn verts(&self, c: [f64; 2], yaw: f64) -> Vec<V3> {
        let z0 = kin::DESK_Z;
        let (cs, sn) = (yaw.cos(), yaw.sin());
        let at = |a: f64, b: f64, z: f64| [c[0] + cs * a - sn * b, c[1] + sn * a + cs * b, z];
        let ring = |k: usize| std::f64::consts::TAU * k as f64 / RING as f64;
        match *self {
            Shape::Cup { d, h } => (0..RING).flat_map(|k| {
                let t = ring(k);
                let (a, b) = (0.5 * d * t.cos(), 0.5 * d * t.sin());
                [at(a, b, z0), at(a, b, z0 + h)]
            }).collect(),
            Shape::Box { lx, ly, lz } => (0..8).map(|i| at(if i & 1 == 0 { -0.5 } else { 0.5 } * lx, if i & 2 == 0 { -0.5 } else { 0.5 } * ly, z0 + if i & 4 == 0 { 0.0 } else { lz })).collect(),
            Shape::Lying { len, wid, hei } => (0..RING).flat_map(|k| {
                let t = ring(k);
                let (b, h) = (0.5 * wid * t.cos(), 0.5 * hei * (1.0 + t.sin()));
                [at(-0.5 * len, b, z0 + h), at(0.5 * len, b, z0 + h)]
            }).collect(),
        }
    }
    /// 시뮬 장면 줄(`sim::load_scene` 형식, 이름 name, 색 col)
    pub fn scene_line(&self, c: [f64; 2], yaw: f64, col: [u8; 3], name: &str) -> String {
        let [r, g, b] = col;
        match *self {
            Shape::Cup { d, h } => format!("cup {:.4} {:.4} {d:.4} {h:.4} 0.0015 {r} {g} {b} 0 {name}", c[0], c[1]),
            Shape::Box { lx, ly, lz } => format!("box {:.4} {:.4} {yaw:.4} {lx:.4} {ly:.4} {lz:.4} {r} {g} {b} 0 {name}", c[0], c[1]),
            Shape::Lying { len, wid, hei } => format!("cyl {:.4} {:.4} {yaw:.4} {len:.4} {wid:.4} {hei:.4} {r} {g} {b} 0 {name}", c[0], c[1]),
        }
    }
}

/// 사진 한 장: RGB8(w × h), 깊이 mm(같은 크기, 없으면 None), 찍은 때 관절(kin 관절각 rad: 틱 → `kin::ticks_to_rad`)
pub struct View<'a> {
    pub rgb: &'a [u8],
    pub w: usize,
    pub h: usize,
    pub depth: Option<&'a [u16]>,
    pub q: [f64; 6],
}

/// 찾은 자리
#[derive(Clone, Debug)]
pub struct Found {
    pub c: [f64; 2],
    pub yaw: f64,
    /// 실루엣 안 판정 화소의 물체 몫 · 띠 안 물체 몫 · 화면 안 집게 밖 몫
    pub fill: f64,
    pub spill: f64,
    pub visible: f64,
    /// 이 사진에서 깊이를 썼나
    pub depth: bool,
    /// 실루엣 가운데 화소(전체 해상도)
    pub px: [f64; 2],
}

impl Found {
    pub fn json(&self) -> serde_json::Value {
        let r1 = |x: f64| (x * 10.0).round() / 10.0;
        let r2 = |x: f64| (x * 100.0).round() / 100.0;
        serde_json::json!({"c_mm": [r1(self.c[0] * 1000.0), r1(self.c[1] * 1000.0)], "yaw_deg": r1(self.yaw.to_degrees()), "fill": r2(self.fill), "spill": r2(self.spill),
            "visible": r2(self.visible), "depth": self.depth, "px": [r1(self.px[0]), r1(self.px[1])]})
    }
}

/// 증거 지도(2 화소 칸)와 줄마다 누적 합
struct Ev {
    w: usize,
    h: usize,
    /// 칸마다 증거(−2 … +2), 모름 = 0 이고 known = false
    e: Vec<i8>,
    known: Vec<bool>,
    /// 줄마다 누적(w + 1 칸): 증거 합 · 아는 칸 · 물체 칸 · 책상 칸
    se: Vec<i32>,
    sk: Vec<i32>,
    sp: Vec<i32>,
    sn: Vec<i32>,
    depth: bool,
}

impl Ev {
    fn new(robot: &Robot, grip: Option<&Grip>, v: &View, intr: &Intr, cam: &Pose) -> Ev {
        let (w, h) = (v.w / S, v.h / S);
        let gm = grip.map(|g| g.mask(robot, v.q[5], intr));
        let on_grip = |x: usize, y: usize| gm.as_ref().is_some_and(|(m, s)| m.get((S * y + S / 2) / s * (v.w / s) + (S * x + S / 2) / s).is_some_and(|&b| b != 0));
        // 칸마다 평균 색
        let mut col = vec![[0.0f64; 3]; w * h];
        let mut known = vec![false; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut s = [0.0; 3];
                for dy in 0..S {
                    for dx in 0..S {
                        let i = ((S * y + dy) * v.w + S * x + dx) * 3;
                        for k in 0..3 {
                            s[k] += v.rgb[i + k] as f64;
                        }
                    }
                }
                col[y * w + x] = s.map(|a| a / (S * S) as f64);
                known[y * w + x] = !on_grip(x, y);
            }
        }
        let lum = |c: &[f64; 3]| 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
        let chroma = |c: &[f64; 3]| {
            let t = (c[0] + c[1] + c[2]).max(1.0);
            [c[0] / t, c[1] / t, c[2] / t]
        };
        // 책상 기준 색도 = 아는 칸 색도(r, g)의 가장 많은 칸(0.01 칸 넓이, 이웃 3 × 3 합): 책상이 화면 대부분이고 그림자는 색도를 바꾸지 않아
        // 그늘진 책상도 같은 칸에 모인다(흰 책상 · 나무 책상 모두). 밝기 기준 = 그 색도 둘레 칸의 밝기 80 % 값
        const BINS: usize = 100;
        let mut hist = vec![0u32; BINS * BINS];
        let bin = |c: [f64; 3]| ((c[0] * BINS as f64) as usize).min(BINS - 1) * BINS + ((c[1] * BINS as f64) as usize).min(BINS - 1);
        for i in (0..w * h).filter(|&i| known[i] && lum(&col[i]) > 15.0) {
            hist[bin(chroma(&col[i]))] += 1;
        }
        let (mut best, mut bi) = (0u32, BINS * BINS / 3);
        for a in 1..BINS - 1 {
            for b in 1..BINS - 1 {
                let s: u32 = (0..9).map(|k| hist[(a + k / 3 - 1) * BINS + b + k % 3 - 1]).sum();
                if s > best {
                    (best, bi) = (s, a * BINS + b);
                }
            }
        }
        let (r0, g0) = ((bi / BINS) as f64 + 0.5, (bi % BINS) as f64 + 0.5);
        let mut cd = [r0 / BINS as f64, g0 / BINS as f64, 0.0];
        cd[2] = 1.0 - cd[0] - cd[1];
        let dist = |c: [f64; 3]| ((c[0] - cd[0]).powi(2) + (c[1] - cd[1]).powi(2) + (c[2] - cd[2]).powi(2)).sqrt();
        let mut ls: Vec<f64> = (0..w * h).filter(|&i| known[i] && dist(chroma(&col[i])) < CHROMA_DESK).map(|i| lum(&col[i])).collect();
        ls.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let ld = ls.get(ls.len() * 4 / 5).copied().unwrap_or(200.0).max(20.0);
        let mut e = vec![0i8; w * h];
        for i in 0..w * h {
            if !known[i] {
                continue;
            }
            let dc = dist(chroma(&col[i]));
            let r = lum(&col[i]) / ld;
            // 어두운 화소의 색도는 잡음이 커서(밝기에 반비례) 문턱을 그만큼 올린다: 그늘 깊은 곳이 색 있는 물체로 보이지 않게
            e[i] = if dc > CHROMA_OBJ * (0.4 / r.max(0.01)).max(1.0) || r < DARK_OBJ {
                1
            } else if r > DESK_MIN && dc < CHROMA_DESK {
                -1
            } else {
                0
            };
        }
        // 깊이: 유효 몫이 넉넉할 때만(17 cm 안은 거의 0 이거나 가짜 덩어리). 이웃 8 칸 가운데 4 칸 넘게 3 % 안으로 맞는 화소만
        let mut used = false;
        if let Some(d) = v.depth.filter(|d| d.len() == v.w * v.h) {
            let valid = d.iter().filter(|&&z| z > 0).count() as f64 / d.len() as f64;
            if valid >= DEPTH_MIN_VALID {
                // 칸마다 세계 점(이웃이 받쳐 주는 깊이만)과 카메라 앞 거리
                let mut pts: Vec<(usize, V3, f64)> = vec![];
                for y in 0..h {
                    for x in 0..w {
                        let (u, vv) = (S * x + S / 2, S * y + S / 2);
                        let z = d[vv * v.w + u];
                        if z == 0 || !known[y * w + x] || u == 0 || vv == 0 || u + 1 >= v.w || vv + 1 >= v.h {
                            continue;
                        }
                        let ok = (0..9).filter(|&k| k != 4).filter(|&k| {
                            let z2 = d[(vv + k / 3 - 1) * v.w + u + k % 3 - 1] as i32;
                            z2 > 0 && (z2 - z as i32).abs() * 33 <= z as i32
                        }).count();
                        if ok < 4 {
                            continue;
                        }
                        let dir = intr.cam_dir(u as f64 + 0.5, vv as f64 + 0.5);
                        pts.push((y * w + x, kin::add(cam.p, kin::mv(&cam.r, kin::scale(dir, z as f64 * 1e-3))), z as f64 * 1e-3));
                    }
                }
                // 책상 평면을 깊이 점에서 다시 맞춘다(z = a·x + b·y + c, FK 책상 ±20 mm 안 점에서 시작해 4 mm 안 점으로 두 번):
                // 카메라 보정의 작은 기울기 · 높이 오차가 먼 책상을 물체 높이로 올리지 않게
                let mut plane = [0.0, 0.0, kin::DESK_Z];
                let mut tol = 0.02;
                for _ in 0..3 {
                    let (mut m, mut r) = ([[0.0f64; 3]; 3], [0.0f64; 3]);
                    let mut n = 0;
                    for (_, p, _) in &pts {
                        if (p[2] - (plane[0] * p[0] + plane[1] * p[1] + plane[2])).abs() > tol {
                            continue;
                        }
                        let a = [p[0], p[1], 1.0];
                        for i in 0..3 {
                            for j in 0..3 {
                                m[i][j] += a[i] * a[j];
                            }
                            r[i] += a[i] * p[2];
                        }
                        n += 1;
                    }
                    if n < 200 {
                        break;
                    }
                    if let Some(s) = solve3(m, r) {
                        plane = s;
                    }
                    tol = 0.004;
                }
                used = true;
                for (i, p, z) in pts {
                    let hgt = p[2] - (plane[0] * p[0] + plane[1] * p[1] + plane[2]);
                    // 문턱은 거리에 따라 키운다(D435 깊이 잡음은 거리의 1–2 %)
                    if hgt > DEPTH_OBJ + 0.01 * z {
                        e[i] = 2;
                    } else if hgt.abs() < DEPTH_DESK + 0.005 * z && e[i] <= 0 {
                        // 책상 높이 깊이는 색이 책상 · 그림자인 칸만 책상으로(뒤집힌 컵의 속 바닥은 책상 높이지만 물체 색이다)
                        e[i] = -2;
                    }
                }
            }
        }
        let mut se = vec![0i32; h * (w + 1)];
        let mut sk = se.clone();
        let mut sp = se.clone();
        let mut sn = se.clone();
        for y in 0..h {
            for x in 0..w {
                let (i, o) = (y * w + x, y * (w + 1) + x);
                let k = known[i] as i32;
                se[o + 1] = se[o] + e[i] as i32 * k;
                sk[o + 1] = sk[o] + k;
                sp[o + 1] = sp[o] + (k == 1 && e[i] > 0) as i32;
                sn[o + 1] = sn[o] + (k == 1 && e[i] < 0) as i32;
            }
        }
        Ev { w, h, e, known, se, sk, sp, sn, depth: used }
    }

    /// 볼록 다각형(2 화소 칸 좌표)이 덮는 칸의 (증거 합, 아는 칸, 물체 칸, 책상 칸, 화면 안팎 모두 친 넓이)
    fn sums(&self, poly: &[[f64; 2]]) -> [f64; 5] {
        let (y0, y1) = poly.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |a, p| (a.0.min(p[1]), a.1.max(p[1])));
        let mut out = [0.0; 5];
        let (ya, yb) = ((y0 - 0.5).ceil() as i64, (y1 - 0.5).floor() as i64);
        for y in ya..=yb {
            let yc = y as f64 + 0.5;
            let (mut xl, mut xr) = (f64::INFINITY, f64::NEG_INFINITY);
            for k in 0..poly.len() {
                let (a, b) = (poly[k], poly[(k + 1) % poly.len()]);
                // 반 열린 규칙(a.y ≤ yc < b.y 또는 거꾸로): 줄과 만나는 변마다 한 점
                if (a[1] <= yc) != (b[1] <= yc) {
                    let x = a[0] + (yc - a[1]) / (b[1] - a[1]) * (b[0] - a[0]);
                    xl = xl.min(x);
                    xr = xr.max(x);
                }
            }
            if xl > xr {
                continue;
            }
            let (xa, xb) = ((xl - 0.5).ceil() as i64, (xr - 0.5).floor() as i64);
            if xb < xa {
                continue;
            }
            out[4] += (xb - xa + 1) as f64;
            if y < 0 || y >= self.h as i64 {
                continue;
            }
            let (xa, xb) = (xa.max(0) as usize, (xb.min(self.w as i64 - 1)).max(-1));
            if xb < xa as i64 {
                continue;
            }
            let (o, xb) = (y as usize * (self.w + 1), xb as usize);
            out[0] += (self.se[o + xb + 1] - self.se[o + xa]) as f64;
            out[1] += (self.sk[o + xb + 1] - self.sk[o + xa]) as f64;
            out[2] += (self.sp[o + xb + 1] - self.sp[o + xa]) as f64;
            out[3] += (self.sn[o + xb + 1] - self.sn[o + xa]) as f64;
        }
        out
    }
}

/// 3 × 3 연립(크라메르). 거의 특이하면 None
fn solve3(m: [[f64; 3]; 3], r: [f64; 3]) -> Option<[f64; 3]> {
    let det = |a: [[f64; 3]; 3]| a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    let d = det(m);
    if d.abs() < 1e-18 {
        return None;
    }
    Some(std::array::from_fn(|k| {
        let mut a = m;
        for i in 0..3 {
            a[i][k] = r[i];
        }
        det(a) / d
    }))
}

/// 점들의 볼록 껍질(반시계)
fn hull(mut p: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    p.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap().then(a[1].partial_cmp(&b[1]).unwrap()));
    p.dedup();
    if p.len() < 3 {
        return p;
    }
    let cross = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    let mut h: Vec<[f64; 2]> = vec![];
    for pass in 0..2 {
        let start = h.len();
        let it: Box<dyn Iterator<Item = &[f64; 2]>> = if pass == 0 { Box::new(p.iter()) } else { Box::new(p.iter().rev()) };
        for &q in it {
            while h.len() >= start + 2 && cross(h[h.len() - 2], h[h.len() - 1], q) <= 0.0 {
                h.pop();
            }
            h.push(q);
        }
        h.pop();
    }
    h
}

/// 물체 모양을 (c, yaw) 에 놓고 카메라에 비춘 실루엣(2 화소 칸 좌표의 볼록 다각형). 꼭짓점 하나라도 카메라 뒤면 None
pub fn silhouette(shape: &Shape, c: [f64; 2], yaw: f64, cam: &Pose, intr: &Intr) -> Option<Vec<[f64; 2]>> {
    let pts: Option<Vec<[f64; 2]>> = shape.verts(c, yaw).iter().map(|&p| intr.project(cam, p).map(|(u, v, _)| [u / S as f64, v / S as f64])).collect();
    Some(hull(pts?))
}

/// 후보 하나의 점수: (점수, fill, spill, visible)
fn score(ev: &Ev, shape: &Shape, grown: &Shape, c: [f64; 2], yaw: f64, cam: &Pose, intr: &Intr, sr: &Search) -> Option<(f64, f64, f64, f64)> {
    let inner = silhouette(shape, c, yaw, cam, intr)?;
    let outer = silhouette(grown, c, yaw, cam, intr)?;
    let a = ev.sums(&inner);
    let b = ev.sums(&outer);
    let band = [b[0] - a[0], b[1] - a[1], b[2] - a[2], b[3] - a[3]];
    let decided = a[2] + a[3];
    let fill = if decided > 0.0 { a[2] / decided } else { 0.0 };
    // 띠의 물체 몫은 아는 칸 전체로 나눈다(그림자 칸은 물체가 아님: 그림자 속 물체 둘레에서도 몫이 흔들리지 않게)
    let spill = if band[1] > 0.0 { band[2] / band[1] } else { 0.0 };
    let visible = if a[4] > 0.0 { a[1] / a[4] } else { 0.0 };
    // 대부분 화면 밖 · 집게 뒤인 자리는 후보가 아니다(아는 것이 없어 점수 0 이 빈 책상의 음수 점수를 이기지 않게)
    if visible < sr.visible_min || a[2] < sr.min_cells {
        return None;
    }
    // 판정 칸이 너무 적으면(그림자 · 모름뿐) 점수를 깎는다
    let s = a[0] - band[0] - if decided < DECIDED_MIN * a[1] { a[1] } else { 0.0 };
    Some((s, fill, spill, visible))
}

/// 물체 찾기: want(세계 xy m) · want_yaw 둘레 sr.radius 안에서 shape 의 자리 · 방향. 못 찾으면 Err(까닭)
pub fn locate(robot: &Robot, grip: Option<&Grip>, v: &View, shape: &Shape, want: [f64; 2], want_yaw: f64, sr: &Search) -> Result<Found, String> {
    let radius = sr.radius;
    let cam = robot.camera(&v.q);
    let intr = robot.intrinsics(v.w, v.h);
    let ev = Ev::new(robot, grip, v, &intr, &cam);
    let grown = shape.grown(BAND);
    let yaws = |center: f64, half: f64, step: f64| -> Vec<f64> {
        match shape.period() {
            None => vec![0.0],
            Some(_) => {
                let n = (half / step).round() as i64;
                (-n..=n).map(|k| center + k as f64 * step).collect()
            }
        }
    };
    let grid = |c: [f64; 2], half: f64, step: f64| -> Vec<[f64; 2]> {
        let n = (half / step).round() as i64;
        (-n..=n).flat_map(|i| (-n..=n).map(move |j| [c[0] + i as f64 * step, c[1] + j as f64 * step])).filter(|p| (p[0] - c[0]).hypot(p[1] - c[1]) <= half + 1e-9).collect()
    };
    let best_of = |cs: Vec<[f64; 2]>, ys: Vec<f64>| -> Option<(f64, [f64; 2], f64, f64, f64, f64)> {
        let jobs: Vec<([f64; 2], f64)> = cs.iter().flat_map(|&c| ys.iter().map(move |&y| (c, y))).collect();
        jobs.par_iter()
            .filter_map(|&(c, y)| score(&ev, shape, &grown, c, y, &cam, &intr, sr).map(|(s, f, sp, vi)| (s, c, y, f, sp, vi)))
            .max_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(b.1[0].partial_cmp(&a.1[0]).unwrap()).then(b.1[1].partial_cmp(&a.1[1]).unwrap()))
    };
    // 방향: 기대 방향 둘레 반 주기(대칭이면 그 안이 전부)
    let yaw_half = shape.period().map_or(0.0, |p| 0.5 * p);
    let coarse = best_of(grid(want, radius, COARSE), yaws(want_yaw, yaw_half, YAW_COARSE)).ok_or("찾는 범위가 사진 밖 · 집게 뒤")?;
    let fine = best_of(grid(coarse.1, COARSE * 1.5, FINE), yaws(coarse.2, YAW_COARSE, YAW_FINE)).unwrap_or(coarse);
    let (_, c, yaw, fill, spill, visible) = fine;
    let px = silhouette(shape, c, yaw, &cam, &intr).map(|p| {
        let n = p.len() as f64;
        [p.iter().map(|q| q[0]).sum::<f64>() / n * S as f64, p.iter().map(|q| q[1]).sum::<f64>() / n * S as f64]
    }).unwrap_or([0.0; 2]);
    let f = Found { c, yaw, fill, spill, visible, depth: ev.depth, px };
    if fill < FILL_MIN || spill > SPILL_MAX {
        return Err(format!("모델과 맞는 물체 없음(fill {fill:.2}, spill {spill:.2}, 가장 맞는 자리 {:.1}, {:.1} mm)", c[0] * 1000.0, c[1] * 1000.0));
    }
    if (c[0] - want[0]).hypot(c[1] - want[1]) > radius - COARSE {
        return Err(format!("가장 맞는 자리가 찾는 범위 끝({:.1}, {:.1} mm): 물체가 더 멀리 있음", c[0] * 1000.0, c[1] * 1000.0));
    }
    Ok(f)
}

/// 확인용 그림: 사진 위에 증거(물체 = 초록 · 책상 = 그대로 · 그림자 등 0 = 노랑 기운 · 집게 = 어둡게), 찾은 실루엣(빨강), 기대 실루엣(파랑)
pub fn overlay(robot: &Robot, grip: Option<&Grip>, v: &View, shape: &Shape, found: Option<&Found>, want: ([f64; 2], f64)) -> Vec<u8> {
    let cam = robot.camera(&v.q);
    let intr = robot.intrinsics(v.w, v.h);
    let ev = Ev::new(robot, grip, v, &intr, &cam);
    let mut img = v.rgb.to_vec();
    for y in 0..v.h {
        for x in 0..v.w {
            let i = (y * v.w + x) * 3;
            let k = (y / S).min(ev.h - 1) * ev.w + (x / S).min(ev.w - 1);
            let tint: [f64; 3] = if !ev.known[k] {
                [0.0, 0.0, 0.0]
            } else if ev.e[k] > 0 {
                [0.0, 255.0, 0.0]
            } else if ev.e[k] == 0 {
                [255.0, 220.0, 0.0]
            } else {
                continue;
            };
            let a = if ev.known[k] { 0.35 } else { 0.5 };
            for c in 0..3 {
                img[i + c] = (img[i + c] as f64 * (1.0 - a) + tint[c] * a) as u8;
            }
        }
    }
    let mut draw = |poly: &[[f64; 2]], col: [u8; 3]| {
        for k in 0..poly.len() {
            let (a, b) = (poly[k], poly[(k + 1) % poly.len()]);
            let n = (((b[0] - a[0]).hypot(b[1] - a[1])) * S as f64 * 2.0).ceil().max(1.0) as usize;
            for t in 0..=n {
                let f = t as f64 / n as f64;
                let (x, y) = (((a[0] + f * (b[0] - a[0])) * S as f64) as i64, ((a[1] + f * (b[1] - a[1])) * S as f64) as i64);
                for (dx, dy) in [(0, 0), (1, 0), (0, 1)] {
                    let (xx, yy) = (x + dx, y + dy);
                    if xx >= 0 && yy >= 0 && (xx as usize) < v.w && (yy as usize) < v.h {
                        let i = (yy as usize * v.w + xx as usize) * 3;
                        img[i..i + 3].copy_from_slice(&col);
                    }
                }
            }
        }
    };
    if let Some(p) = silhouette(shape, want.0, want.1, &cam, &intr) {
        draw(&p, [40, 80, 255]);
    }
    if let Some(f) = found {
        if let Some(p) = silhouette(shape, f.c, f.yaw, &cam, &intr) {
            draw(&p, [255, 30, 30]);
        }
    }
    img
}

pub const USAGE: &str = "pam-arm locate <사진.png> <x mm> <y mm> [--shape box|cup|cyl] [--d mm] [--l mm] [--w mm] [--h mm] [--yaw deg] \
--ticks t1,t2,t3,t4,t5,t6 [--wide] [--depth <u16 mm 날 파일>] [--out <그림.png>]";

/// `pam-arm locate`: 저장한 손목 사진 한 장에서 물체 찾기(pick-real 의 다시 보기와 같은 계산, 찾는 범위 30 mm).
/// --ticks = 찍은 때 서보 틱, --wide = 넓게 찾기([`Search::WIDE`]), --depth = 컬러에 맞춘 깊이(u16 mm 날 파일, 640 × 480), --out = 확인 그림(overlay)
pub fn cli(v: &[String], robot_xml: std::path::PathBuf) -> Result<(), String> {
    let photo = v.get(1).ok_or(USAGE)?;
    let t = crate::real::target_of(v, 2).map_err(|e| format!("{e}\n{USAGE}"))?;
    let opt = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1)).cloned();
    let img = image::open(photo).map_err(|e| format!("{photo}: {e}"))?.to_rgb8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    let rgb = img.into_raw();
    let depth: Option<Vec<u16>> = match opt("--depth") {
        Some(p) => Some(std::fs::read(&p).map_err(|e| format!("{p}: {e}"))?.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()),
        None => None,
    };
    let mut robot = kin::load(&robot_xml)?;
    robot.apply_calib(&crate::calib::default_path())?;
    let grip = Grip::open(&robot, &robot_xml);
    let save = |q: [f64; 6], f: Option<&Found>, want: [f64; 2]| {
        if let Some(out) = opt("--out") {
            let vw = View { rgb: &rgb, w, h, depth: depth.as_deref(), q };
            let ov = overlay(&robot, grip.as_ref(), &vw, &t.shape, f, (want, t.yaw));
            image::save_buffer(&out, &ov, w as u32, h as u32, image::ExtendedColorType::Rgb8).ok();
        }
    };
    if let Some(s) = opt("--ticks") {
        let tk: Vec<f64> = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        let tk: [f64; 6] = tk.try_into().map_err(|_| "--ticks 는 6 개")?;
        let q = kin::ticks_to_rad(&tk);
        let vw = View { rgb: &rgb, w, h, depth: depth.as_deref(), q };
        let sr = if v.iter().any(|a| a == "--wide") { Search::WIDE } else { Search::precise(0.03) };
        let r = locate(&robot, grip.as_ref(), &vw, &t.shape, t.c, t.yaw, &sr);
        save(q, r.as_ref().ok(), t.c);
        println!("{}", serde_json::json!({"found": r.as_ref().map(|f| f.json()).ok(), "why": r.as_ref().err()}));
        return Ok(());
    }
    Err(USAGE.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hull_of_square_with_inner_point() {
        let h = hull(vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5]]);
        assert_eq!(h.len(), 4);
    }

    #[test]
    fn sums_count_covered_cells() {
        // 4 × 4 칸, 모두 물체(+1): 칸 [1, 3) × [1, 3) 을 덮는 네모 = 4 칸
        let (w, h) = (4usize, 4usize);
        let e = vec![1i8; w * h];
        let known = vec![true; w * h];
        let mut se = vec![0i32; h * (w + 1)];
        for y in 0..h {
            for x in 0..w {
                se[y * (w + 1) + x + 1] = se[y * (w + 1) + x] + 1;
            }
        }
        let ev = Ev { w, h, e, known, se: se.clone(), sk: se.clone(), sp: se.clone(), sn: vec![0; h * (w + 1)], depth: false };
        let s = ev.sums(&[[1.0, 1.0], [3.0, 1.0], [3.0, 3.0], [1.0, 3.0]]);
        assert_eq!(s[0], 4.0);
        assert_eq!(s[4], 4.0);
    }

    #[test]
    fn cup_verts_on_desk() {
        let v = Shape::Cup { d: 0.034, h: 0.013 }.verts([0.2, 0.0], 0.0);
        assert!(v.iter().all(|p| p[2] >= kin::DESK_Z - 1e-12 && p[2] <= kin::DESK_Z + 0.013 + 1e-12));
        assert!(v.iter().all(|p| ((p[0] - 0.2).hypot(p[1]) - 0.017).abs() < 1e-9));
    }
}
