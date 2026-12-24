//! 놓은 물체를 처음 제대로 본 장면에 맞춤(강체, 세로축 회전 + 옮김).
//!
//! 쥔 물체는 집게와 함께 굳은 몸으로 옮기지만, 집게가 비스듬히 문 물체는 물리면서 또는 놓이면서 턱 사이에서 돈다(실물 튜브: 집게가 돈 만큼
//! 옮긴 모습 32°, 놓인 뒤 본 모습 50°, 가운데 14 mm). 그대로 두면 새 관측이 옛 모습 위에 어긋난 둘째 겹으로 쌓인다.
//! 위에서 본 자리(xy)로 견준다: 관측 점 → 옮긴 점, 옮긴 점(이 장면에서 보일 자리만) → 관측 점의 평균 거리(CAP 에서 자름).
//! 옮긴 점은 그 칸이 받은 관측 점 수로 무게를 준다: 여러 장면이 몇 mm 씩 어긋나 쌓인 가장자리 번짐과 고리 안에 섞인 책상 조각은 가볍고 몸통은 무겁다
//! (실물 튜브: 몸통 폭 20 mm, 쌓인 모습 45 mm. 칸을 똑같이 세면 다 보인 장면도 84 % 만 덮임).
//! 좋은 장면인지는 맞춘 자리에서의 덮임이 말한다(놓은 자리를 틀리게 알면 옛 자리가 어떻게 보이는지는 아무 말도 해 주지 않는다): 화면 밖 · 집게에 가린 몫이 HID_MAX 이하이고, 양쪽 점이 IN_MIN 이상 서로 IN_M 안이어야 한다.
//! 깊이가 없거나 앞에 가린 자리(고리 구멍 둘레, 물체 자신의 뒤쪽)는 어느 장면에나 있어 장면을 탓하지 않고 셈에서만 뺀다.
//! 각은 길쭉한 물체(ELONG)가 돌려서 뚜렷이 나아질 때만 고친다: 테이프 롤 · 컵은 옮긴 각 그대로, 자리만(그늘져 빈 쪽끼리 맞추면 돌아 버린다).
//! 다 보이지 않아 맞출 수 없어도 그 물체인 것이 뚜렷하면 본 것을 가장 적게 움직여 설명하는 자리로 기댄다([`lean`]).

use crate::geom::{M3, V3};

/// 찾는 범위: 세로축 회전(도) · 옮김(m)
const YAW: f64 = 40.0;
pub const SHIFT: f64 = 0.04;
/// 거리를 자르는 값(m): 한쪽에만 있는 점(번짐 · 못 본 끝)이 자세를 끌지 않게
const CAP: f32 = 0.012;
/// 맞은 점으로 보는 거리(m) · 그런 점이 이 몫 이상(관측 점, 옮긴 점의 무게). 관측 쪽이 느슨한 것은 쥐기 전에 다 못 본 물체라서
/// (실물: 쥐기 전 132 × 26 mm 만 본 튜브가 놓인 뒤 168 × 36 mm 로 보임)
const IN_M: f32 = 0.007;
const IN_MIN: [f64; 2] = [0.75, 0.85];
/// 각을 믿는 길쭉함: 위에서 본 점 퍼짐의 긴 쪽 / 짧은 쪽(양쪽 다). 30 % 가 빈 고리가 1.54
const ELONG: f64 = 1.8;
/// 옮긴 모습 가운데 화면 밖이거나 집게 · 손에 가린 몫의 상한 · 견줄 수 있는(보이는) 몫의 하한
const HID_MAX: f64 = 0.22;
const VIS_MIN: f64 = 0.5;
/// 비었다고 볼 몫: 물체 전체에서 · 보일 자리에서
const EMPTY_MIN: f64 = 0.2;
const EMPTY_SHARE: f64 = 0.6;
/// [`lean`] 이 비긴 자리를 가리는 값: 5 cm 움직이는 것은 평균 1 mm 어긋남과 같음
const LEAN_STAY: f64 = 0.02;
/// 옮긴 칸은 무거운 것부터 무게 합의 이만큼만 쓴다
const MASS: f64 = 0.98;
/// 나아짐: 평균 거리가 이만큼(m) 그리고 이 몫 넘게 줄어야 옮긴다(SLIDE) · 돌린다(TURN)
const SLIDE: (f64, f64) = (0.0003, 0.15);
const TURN: (f64, f64) = (0.0006, 0.25);
/// 견주는 관측 점 수 · 양쪽 다 이보다 적으면 판단하지 않음
const N: usize = 400;
const N_MIN: usize = 20;
/// 높이 고침 상한(m)
const DZ: f64 = 0.02;

/// 한 장면의 판단
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Fit {
    /// 좋은 장면이 아니거나 맞는 자세가 없음: 옮긴 모습 그대로 두고 다음 장면을 기다림
    Poor,
    /// 좋은 장면이고 옮긴 모습이 이미 맞음
    Stay,
    /// 옮긴 모습을 p → R p + t 로 고침(yaw 도)
    Move { r: M3, t: V3, yaw: f64 },
}

/// 옮긴 모습의 한 자리가 이 장면에서 보이나, 아니면 왜 안 보이나
#[derive(Clone, Copy, PartialEq)]
pub enum See {
    Yes,
    /// 화면 밖
    Out,
    /// 집게 · 손 화소(둘레 포함)
    Grip,
    /// 깊이 없음
    Blank,
    /// 앞에 다른 것
    Behind,
    /// 보일 자리인데 그 너머가 보임: 비었다
    Through,
}
impl From<bool> for See {
    fn from(b: bool) -> See {
        if b { See::Yes } else { See::Grip }
    }
}

/// 한 번 맞춰 본 값들(기록 줄용)
#[derive(Default)]
pub struct Tried {
    /// 거절한 까닭(Poor 일 때만)
    pub why: &'static str,
    /// 점 수: 옮긴 것 · 관측
    pub n: [usize; 2],
    /// 보일 자리의 몫
    pub vis: f64,
    /// 비어 보이는 자리의 몫(보일 자리에 든다)
    pub empty: f64,
    /// 안 보이는 몫: 화면 밖 · 집게 손 · 깊이 없음 · 앞에 가림
    pub hid: [f64; 4],
    /// 길쭉함: 옮긴 것 · 관측
    pub elong: [f64; 2],
    /// 평균 거리(m): 그대로 · 자리만 · 돌림, 그리고 그 돌린 각(도)
    pub cost: [f64; 3],
    pub yaw: f64,
    /// 맞춘 뒤 서로 IN_M 안인 몫: 옮긴 것 · 관측
    pub hit: [f64; 2],
}

impl Tried {
    /// 옮긴 모습이 있을 자리가 거의 비어 보이나
    pub fn gone(&self) -> bool {
        self.empty >= EMPTY_MIN && self.empty >= EMPTY_SHARE * self.vis
    }
}
impl std::fmt::Display for Tried {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "점 {} · {}, 보임 {:.2}(≥ {VIS_MIN}), 화면 밖 + 집게 {:.2}(≤ {HID_MAX})", self.n[0], self.n[1], self.vis, self.hid[0] + self.hid[1])?;
        if self.empty > 0.0 {
            write!(f, " 빈 자리 {:.2}", self.empty)?;
        }
        if self.vis < 1.0 {
            write!(f, " 안 보임 화면 밖 {:.2} 집게 · 손 {:.2} 깊이 없음 {:.2} 앞에 가림 {:.2}", self.hid[0], self.hid[1], self.hid[2], self.hid[3])?;
        }
        if self.cost[0] > 0.0 {
            write!(f, ", 거리 그대로 {:.1} · 자리만 {:.1} · 돌림 {:.1} mm({:.0}°), 길쭉함 {:.1} · {:.1}(≥ {ELONG}), 맞음 {:.2}(≥ {}) · {:.2}(≥ {})", self.cost[0] * 1e3, self.cost[1] * 1e3, self.cost[2] * 1e3, self.yaw,
                self.elong[0], self.elong[1], self.hit[0], IN_MIN[1], self.hit[1], IN_MIN[0])?;
        }
        Ok(())
    }
}

/// 점 집합의 xy 거리 칸(가장 가까운 점까지, CAP 에서 자름)
struct Field {
    lo: [f64; 2],
    n: [usize; 2],
    d: Vec<f32>,
}
const CELL: f64 = 0.002;

impl Field {
    fn new(p: &[[f64; 2]]) -> Field {
        let m = CAP as f64 + CELL;
        let lo = [0, 1].map(|k| p.iter().map(|q| q[k]).fold(f64::MAX, f64::min) - m);
        let hi = [0, 1].map(|k| p.iter().map(|q| q[k]).fold(f64::MIN, f64::max) + m);
        let n = [0, 1].map(|k| ((hi[k] - lo[k]) / CELL).ceil() as usize + 1);
        let mut d = vec![CAP; n[0] * n[1]];
        let w = (CAP as f64 / CELL).ceil() as i64;
        for q in p {
            let c = [0, 1].map(|k| ((q[k] - lo[k]) / CELL) as i64);
            for y in (c[1] - w).max(0)..(c[1] + w + 1).min(n[1] as i64) {
                for x in (c[0] - w).max(0)..(c[0] + w + 1).min(n[0] as i64) {
                    let v = (lo[0] + (x as f64 + 0.5) * CELL - q[0]).hypot(lo[1] + (y as f64 + 0.5) * CELL - q[1]) as f32;
                    let e = &mut d[y as usize * n[0] + x as usize];
                    *e = e.min(v);
                }
            }
        }
        Field { lo, n, d }
    }
    fn at(&self, x: f64, y: f64) -> f32 {
        let (i, j) = ((x - self.lo[0]) / CELL, (y - self.lo[1]) / CELL);
        if i < 0.0 || j < 0.0 || i as usize >= self.n[0] || j as usize >= self.n[1] {
            return CAP;
        }
        self.d[j as usize * self.n[0] + i as usize]
    }
}

/// 위에서 본 점 퍼짐(표준편차)의 긴 쪽 / 짧은 쪽
fn elong(p: &[([f64; 2], f64)]) -> f64 {
    let n: f64 = p.iter().map(|q| q.1).sum();
    let m = [0, 1].map(|k| p.iter().map(|q| q.0[k] * q.1).sum::<f64>() / n);
    let c = |i: usize, j: usize| p.iter().map(|q| (q.0[i] - m[i]) * (q.0[j] - m[j]) * q.1).sum::<f64>() / n;
    let (a, b, h) = (c(0, 0), c(1, 1), c(0, 1));
    let (t, d) = (0.5 * (a + b), (0.25 * (a - b).powi(2) + h * h).sqrt());
    ((t + d) / (t - d).max(1e-12)).sqrt()
}

/// 옮긴 모습 car(물체 칸 점과 그 칸이 받은 관측 점 수, 세계)을 관측 obs(마스크 점, 세계)에. vis: 그 자리가 이 장면에서 보일 자리인가
/// reach: 옮김을 찾는 거리(m)
pub fn fit_in<S: Into<See>>(car: &[(V3, f64)], obs: &[V3], vis: impl Fn(&V3) -> S, reach: f64) -> (Fit, Tried) {
    let mut car: Vec<(V3, f64)> = car.to_vec();
    car.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0[0].total_cmp(&b.0[0])).then(a.0[1].total_cmp(&b.0[1])));
    let all: f64 = car.iter().map(|p| p.1).sum();
    let mut sum = 0.0;
    car.retain(|p| {
        let keep = sum < MASS * all;
        sum += p.1;
        keep
    });
    let mut tr = Tried { n: [car.len(), obs.len()], ..Default::default() };
    if car.len() < N_MIN || obs.len() < N_MIN {
        tr.why = "점이 모자람";
        return (Fit::Poor, tr);
    }
    let all: f64 = car.iter().map(|p| p.1).sum();
    let c: V3 = [0, 1, 2].map(|k| car.iter().map(|p| p.0[k] * p.1).sum::<f64>() / all);
    let xy = |p: &V3| [p[0] - c[0], p[1] - c[1]];
    let look: Vec<See> = car.iter().map(|p| vis(&p.0).into()).collect();
    // 윗면끼리의 높이 차: 찾은 자리에서 보일지 따질 때만
    let hi = |v: &mut dyn Iterator<Item = f64>| { let mut v: Vec<f64> = v.collect(); let i = (v.len() - 1) * 95 / 100; *v.select_nth_unstable_by(i, f64::total_cmp).1 };
    let lift = hi(&mut obs.iter().map(|p| p[2])) - hi(&mut car.iter().map(|p| p.0[2]));
    let share = |w: See| car.iter().zip(&look).filter(|(_, s)| **s == w).map(|(p, _)| p.1).sum::<f64>() / all + 0.0;
    tr.empty = share(See::Through);
    (tr.vis, tr.hid) = (share(See::Yes) + tr.empty, [See::Out, See::Grip, See::Blank, See::Behind].map(share));
    // 견줄 옮긴 점(무게 합 1): 지금 자리에서 보일 것. 그 자리가 거의 안 보이면(물체가 화면 밖이나 책상 속에 있다고 잘못 안 것) 전부로 찾고, 찾은 자리에서 다시 따진다
    let sure = tr.vis >= VIS_MIN;
    let part = if sure { tr.vis * all } else { all };
    let seen: Vec<([f64; 2], f64)> = car.iter().zip(&look).filter(|(_, s)| !sure || matches!(s, See::Yes | See::Through)).map(|(p, _)| (xy(&p.0), p.1 / part)).collect();
    let obs_n: Vec<[f64; 2]> = obs.iter().step_by(obs.len().div_ceil(N).max(1)).map(xy).collect();
    let (fc, fo) = (Field::new(&car.iter().map(|p| xy(&p.0)).collect::<Vec<_>>()), Field::new(&obs.iter().map(xy).collect::<Vec<_>>()));
    tr.elong = [elong(&seen), elong(&obs_n.iter().map(|q| (*q, 1.0)).collect::<Vec<_>>())];
    let long = tr.elong[0].min(tr.elong[1]) >= ELONG;
    // 자세(각 rad, 옮김)마다 양쪽 거리: f(옮긴 쪽인가, 거리, 무게)
    let each = |yaw: f64, d: [f64; 2], f: &mut dyn FnMut(bool, f32, f64)| {
        let (s, k) = yaw.sin_cos();
        for (p, w) in &seen {
            f(true, fo.at(k * p[0] - s * p[1] + d[0], s * p[0] + k * p[1] + d[1]), *w);
        }
        for q in &obs_n {
            let v = [q[0] - d[0], q[1] - d[1]];
            f(false, fc.at(k * v[0] + s * v[1], -s * v[0] + k * v[1]), 1.0 / obs_n.len() as f64);
        }
    };
    let cost = |yaw: f64, d: [f64; 2]| {
        let mut a = 0.0;
        each(yaw, d, &mut |_, v, w| a += 0.5 * v as f64 * w);
        a
    };
    // 한 각에서 가장 좋은 옮김: from 둘레 half 칸을 step 간격으로
    let slide = |yaw: f64, from: [f64; 2], half: i32, step: f64| {
        let mut best = (f64::MAX, from);
        for i in -half..=half {
            for j in -half..=half {
                let d = [from[0] + i as f64 * step, from[1] + j as f64 * step];
                if d[0].hypot(d[1]) > reach {
                    continue;
                }
                let v = cost(yaw, d);
                if v < best.0 {
                    best = (v, d);
                }
            }
        }
        best
    };
    let fine = |yaw: f64, d: [f64; 2]| {
        let b = slide(yaw, d, 2, 0.002);
        slide(yaw, b.1, 1, 0.001)
    };
    let wide = |yaw: f64| slide(yaw, [0.0; 2], (reach / 0.005) as i32, 0.005);
    let j0 = cost(0.0, [0.0; 2]);
    let still = fine(0.0, wide(0.0).1);
    // 각: 4° 간격으로 훑고 가장 좋은 곳 둘레를 1° 로 두 번(자리가 나아지면 가장 좋은 각도 옮겨 감)
    let n = (YAW / 4.0) as i32;
    let coarse = (-n..=n).map(|i| (4.0 * i as f64).to_radians()).map(|y| (wide(y), y)).min_by(|a, b| a.0.0.total_cmp(&b.0.0)).unwrap();
    let around = |at: ([f64; 2], f64)| (-3..=3).map(|i| at.1 + (i as f64).to_radians()).map(|y| (fine(y, at.0), y)).min_by(|a, b| a.0.0.total_cmp(&b.0.0)).unwrap();
    let near = around((coarse.0.1, coarse.1));
    let turned = around((near.0.1, near.1));
    let better = |from: f64, to: f64, g: (f64, f64)| from - to > g.0.max(g.1 * from);
    let (j, d, yaw) = if long && better(still.0, turned.0.0, TURN) { (turned.0.0, turned.0.1, turned.1) } else { (still.0, still.1, 0.0) };
    let (d, yaw) = if better(j0, j, SLIDE) && worth(j0, j, &[d[0], d[1], 0.0]) { (d, yaw) } else { ([0.0; 2], 0.0) };
    // 좋은 장면인가: 맞춘 자리에서 거의 다 보일 자리이고(옛 자리가 어떻게 보이는지는 상관없음), 양쪽이 서로를 덮음
    if yaw != 0.0 || d != [0.0; 2] {
        let (s, k) = yaw.sin_cos();
        let look: Vec<See> = car.iter().map(|(p, _)| { let v = xy(p); vis(&[k * v[0] - s * v[1] + d[0] + c[0], s * v[0] + k * v[1] + d[1] + c[1], p[2] + lift]).into() }).collect();
        let share = |w: See| car.iter().zip(&look).filter(|(_, s)| **s == w).map(|(p, _)| p.1).sum::<f64>() / all;
        (tr.vis, tr.hid) = (share(See::Yes) + share(See::Through), [See::Out, See::Grip, See::Blank, See::Behind].map(share));
    }
    if tr.vis < VIS_MIN || tr.hid[0] + tr.hid[1] > HID_MAX {
        (tr.cost, tr.yaw) = ([j0, still.0, turned.0.0], turned.1.to_degrees());
        tr.why = "옮긴 모습이 덜 보임";
        return (Fit::Poor, tr);
    }
    let mut hit = [0.0; 2];
    each(yaw, d, &mut |car, v, w| hit[car as usize] += if v <= IN_M { w } else { 0.0 });
    (tr.cost, tr.yaw) = ([j0, still.0, turned.0.0], turned.1.to_degrees());
    tr.hit = [hit[1], hit[0]];
    if tr.hit[0] < IN_MIN[1] || tr.hit[1] < IN_MIN[0] {
        tr.why = if tr.hit[0] < IN_MIN[1] { "옮긴 모습을 관측이 다 덮지 않음" } else { "관측이 옮긴 모습보다 훨씬 큼" };
        return (Fit::Poor, tr);
    }
    // 높이: 맞춘 자리에서 겹친 점끼리(둘레 6 mm 의 가장 높은 점, 윗면끼리) 높이 차의 중앙값
    let (s, k) = yaw.sin_cos();
    let top = |v: &mut dyn Iterator<Item = &V3>, q: [f64; 2]| v.filter(|o| (o[0] - q[0]).hypot(o[1] - q[1]) < 0.006).map(|o| o[2]).fold(f64::MIN, f64::max);
    let mut dz: Vec<f64> = car
        .iter()
        .step_by(car.len().div_ceil(200))
        .filter_map(|(p, _)| {
            let v = xy(p);
            let q = [k * v[0] - s * v[1] + d[0] + c[0], s * v[0] + k * v[1] + d[1] + c[1]];
            let (a, b) = (top(&mut obs.iter(), q), top(&mut car.iter().map(|x| &x.0), [p[0], p[1]]));
            (a > f64::MIN && b > f64::MIN).then_some(a - b)
        })
        .collect();
    dz.sort_by(f64::total_cmp);
    let z = dz.get(dz.len() / 2).copied().unwrap_or(0.0).clamp(-DZ, DZ);
    if yaw == 0.0 && d == [0.0; 2] {
        return (Fit::Stay, tr);
    }
    let r: M3 = [[k, -s, 0.0], [s, k, 0.0], [0.0, 0.0, 1.0]];
    let t = [c[0] + d[0] - (k * c[0] - s * c[1]), c[1] + d[1] - (s * c[0] + k * c[1]), z];
    (Fit::Move { r, t, yaw: yaw.to_degrees() }, tr)
}

/// [`lean`] 의 답
#[derive(Clone, Copy, Debug)]
pub struct Lean {
    /// 옮길 만큼
    pub d: V3,
    /// 평균 어긋남(m)
    pub cost: f64,
    /// 옮긴 자리에서 서로 IN_M 안인 몫: 관측 · 보일 자리의 옮긴 모습
    pub hit: [f64; 2],
    /// 옮긴 자리에서 보일 몫
    pub vis: f64,
}

/// 평균 거리가 from 에서 to 로 준 것이 t 만큼 옮길 값을 하나
pub fn worth(from: f64, to: f64, t: &V3) -> bool {
    from - to > LEAN_STAY * t[0].hypot(t[1])
}

/// 이 관측이 그 물체인 것은 아는데(생김새) 모습이 다 보이지 않거나 덜 맞을 때: 본 것을 가장 잘 설명하는 자리. 관측은 물체 위에 있어야 하고, 물체에서
/// 그 자리라면 보였을 곳은 관측이 덮어야 한다(화면 밖 · 가린 곳은 묻지 않음). 비기면 덜 움직이는 쪽(긴 물체의 끝만 보인 장면). 각은 그대로, 높이는 윗면끼리
pub fn lean<S: Into<See>>(car: &[(V3, f64)], obs: &[V3], vis: impl Fn(&V3) -> S) -> Option<Lean> {
    if car.len() < 3 || obs.len() < N_MIN {
        return None;
    }
    let side = |p: &mut dyn Iterator<Item = f64>, q: f64| { let mut v: Vec<f64> = p.collect(); v.sort_by(f64::total_cmp); v[((v.len() - 1) as f64 * q) as usize] };
    let body: Vec<V3> = car.iter().map(|x| x.0).collect();
    let mid = |p: &[V3], k: usize| 0.5 * (side(&mut p.iter().map(|x| x[k]), 0.05) + side(&mut p.iter().map(|x| x[k]), 0.95));
    let from = [0, 1].map(|k| mid(obs, k) - mid(&body, k));
    let top = side(&mut obs.iter().map(|p| p[2]), 0.95) - side(&mut body.iter().map(|p| p[2]), 0.95);
    let o: Vec<[f64; 2]> = obs.iter().step_by(obs.len().div_ceil(N).max(1)).map(|p| [p[0], p[1]]).collect();
    let b: Vec<V3> = body.iter().step_by(body.len().div_ceil(N / 2).max(1)).copied().collect();
    let (fc, fo) = (Field::new(&body.iter().map(|p| [p[0], p[1]]).collect::<Vec<_>>()), Field::new(&obs.iter().map(|p| [p[0], p[1]]).collect::<Vec<_>>()));
    let at = |d: [f64; 2]| {
        let (mut a, mut c, mut hit, mut n) = (0.0, 0.0, [0.0; 2], 0);
        for q in &o {
            let v = fc.at(q[0] - d[0], q[1] - d[1]);
            a += v as f64;
            hit[0] += (v <= IN_M) as u32 as f64;
        }
        for p in &b {
            let q = [p[0] + d[0], p[1] + d[1], p[2] + top];
            if matches!(vis(&q).into(), See::Yes | See::Through) {
                let v = fo.at(q[0], q[1]);
                (c, n) = (c + v as f64, n + 1);
                hit[1] += (v <= IN_M) as u32 as f64;
            }
        }
        let (no, nb) = (o.len() as f64, b.len() as f64);
        Lean { d: [d[0], d[1], top], cost: 0.5 * a / no + 0.5 * c / nb + LEAN_STAY * d[0].hypot(d[1]), hit: [hit[0] / no, hit[1] / (n as f64).max(1.0)], vis: n as f64 / nb }
    };
    let mut best = at([0.0; 2]);
    for c in [[0.0; 2], from] {
        let mut b = at(c);
        for (step, n) in [(0.006, 7), (0.002, 2), (0.001, 1)] {
            let m = [b.d[0], b.d[1]];
            for i in -n..=n {
                for j in -n..=n {
                    let v = at([m[0] + i as f64 * step, m[1] + j as f64 * step]);
                    if v.cost < b.cost {
                        b = v;
                    }
                }
            }
        }
        if b.cost < best.cost {
            best = b;
        }
    }
    Some(best)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fit<S: Into<See>>(car: &[(V3, f64)], obs: &[V3], vis: impl Fn(&V3) -> S) -> (Fit, Tried) {
        fit_in(car, obs, vis, SHIFT)
    }

    struct Rng(u64);
    impl Rng {
        fn u(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as f64 / (1u64 << 31) as f64
        }
        fn g(&mut self) -> f64 {
            (0..6).map(|_| self.u()).sum::<f64>() / 6.0f64.sqrt() * 2.0f64.sqrt() - 3.0 / 6.0f64.sqrt() * 2.0f64.sqrt()
        }
    }
    /// 윗면 점: inside 안에서 고르게, 가장자리 edge 만큼 덜 보임 · 잡음 sd
    fn top(rng: &mut Rng, n: usize, half: f64, z: f64, sd: f64, inside: impl Fn(f64, f64) -> bool) -> Vec<V3> {
        let mut v = vec![];
        while v.len() < n {
            let (x, y) = ((2.0 * rng.u() - 1.0) * half, (2.0 * rng.u() - 1.0) * half);
            if inside(x, y) {
                v.push([x + sd * rng.g(), y + sd * rng.g(), z + sd * rng.g()]);
            }
        }
        v
    }
    fn place(p: &[V3], yaw: f64, t: V3) -> Vec<V3> {
        let (s, k) = yaw.to_radians().sin_cos();
        p.iter().map(|q| [k * q[0] - s * q[1] + t[0], s * q[0] + k * q[1] + t[1], q[2] + t[2]]).collect()
    }
    /// 무게가 같은 옮긴 점
    fn w1(p: &[V3]) -> Vec<(V3, f64)> {
        p.iter().map(|q| (*q, 1.0)).collect()
    }
    fn tube(rng: &mut Rng, n: usize, edge: f64) -> Vec<V3> {
        top(rng, n, 0.09, 0.012, 0.0015, |x, y| x.abs() < 0.079 - edge && y.abs() < 0.0175 - edge)
    }
    fn roll(rng: &mut Rng, n: usize, edge: f64) -> Vec<V3> {
        top(rng, n, 0.045, 0.045, 0.0015, |x, y| (0.026 + edge..0.040 - edge).contains(&x.hypot(y)))
    }

    #[test]
    fn half_a_ring_in_view_brings_the_ring_there() {
        // 실물 moved_1225: 테이프가 지도보다 43 mm 옆 · 책상 밑에 있고, 새 자리에서는 반쪽만 보임. 상자 가운데로 옮기면 20 mm 어긋난다
        let mut g = Rng(3);
        let car = place(&roll(&mut g, 300, 0.0), 0.0, [0.318, 0.082, -0.075]);
        let obs: Vec<V3> = place(&roll(&mut g, 2500, 0.0), 0.0, [0.314, 0.125, 0.0]).into_iter().filter(|p| p[1] < 0.130).collect();
        let Lean { d: t, hit, .. } = lean(&w1(&car), &obs, |p| p[1] < 0.130).unwrap();
        assert!((t[0] + 0.004).abs() < 0.004 && (t[1] - 0.043).abs() < 0.004 && (t[2] - 0.075).abs() < 0.004 && hit[0] > 0.9 && hit[1] > 0.9, "{t:?} {hit:?}");
        // 긴 튜브의 반쪽만 화면에 든 장면: 가운데가 40 mm 옆이어도 제자리
        let car = place(&tube(&mut g, 400, 0.0), 0.0, [0.25, 0.1, 0.0]);
        let half: Vec<V3> = place(&tube(&mut g, 2500, 0.001), 0.0, [0.25, 0.1, 0.0]).into_iter().filter(|p| p[0] > 0.25).collect();
        let t = lean(&w1(&car), &half, |p| p[0] > 0.25).unwrap();
        assert!(t.d[0].hypot(t.d[1]) < 0.003, "{t:?}");
        // 옛 자리가 비어 보임
        let s = fit(&w1(&car), &obs, |p| if p[0] < 0.33 { See::Through } else { See::Behind }).1;
        assert!(s.gone(), "{s}");
    }

    #[test]
    fn a_tube_that_turned_in_the_jaws_lands_on_the_view() {
        // 실물 desk_tube_smear: 옮긴 모습 32° (281, 59), 놓인 뒤 50° (269, 66): 18° · 14 mm, 높이 3 mm
        for seed in 0..20 {
            let mut g = Rng(seed);
            let car = place(&tube(&mut g, 400, 0.0), 32.0, [0.281, 0.059, 0.0]);
            let truth = place(&[[0.079, 0.0, 0.012], [-0.079, 0.0, 0.012]], 50.0, [0.269, 0.066, 0.003]);
            let obs = place(&tube(&mut g, 1500, 0.002), 50.0, [0.269, 0.066, 0.003]);
            let Fit::Move { r, t, yaw } = fit(&w1(&car), &obs, |_| true).0 else { panic!("씨 {seed}: 안 맞춤") };
            assert!((yaw - 18.0).abs() <= 3.5, "씨 {seed}: {yaw}");
            for (e, q) in place(&[[0.079, 0.0, 0.012], [-0.079, 0.0, 0.012]], 32.0, [0.281, 0.059, 0.0]).iter().zip(&truth) {
                let p = crate::geom::add(&crate::geom::mv(&r, e), &t);
                assert!(crate::geom::norm(&crate::geom::sub(&p, q)) < 0.008, "씨 {seed}: 끝 {p:?} 기대 {q:?}");
            }
        }
    }

    #[test]
    fn a_tape_roll_shifts_but_never_turns() {
        for seed in 0..40 {
            let mut g = Rng(seed);
            let car = place(&roll(&mut g, 400, 0.0), 0.0, [0.317, 0.217, 0.0]);
            let obs = place(&roll(&mut g, 1500, 0.002), 70.0, [0.327, 0.212, 0.0]);
            let Fit::Move { t, yaw, .. } = fit(&w1(&car), &obs, |_| true).0 else { panic!("씨 {seed}: 자리를 안 고침") };
            assert_eq!(yaw, 0.0, "씨 {seed}");
            assert!((t[0] - 0.010).abs() < 0.003 && (t[1] + 0.005).abs() < 0.003, "씨 {seed}: {t:?}");
        }
    }

    #[test]
    fn a_half_shaded_roll_never_turns() {
        // 옮긴 모습과 관측이 서로 다른 쪽이 그늘져 빈 고리: 빈 쪽끼리 맞추려고 돌지 않음
        for (gap, off) in [(0.1, 30.0), (0.2, 30.0), (0.2, 40.0), (0.3, 30.0), (0.3, 40.0)] {
            for seed in 0..10 {
                let mut g = Rng(seed * 31 + 9);
                let cut = |v: Vec<V3>, a: f64| -> Vec<V3> { v.into_iter().filter(|p| (p[1].atan2(p[0]).to_degrees() - a).rem_euclid(360.0) > gap * 360.0).collect() };
                let (car, obs) = (cut(roll(&mut g, 500, 0.0), 0.0), cut(roll(&mut g, 1500, 0.002), off));
                if let Fit::Move { yaw, .. } = fit(&w1(&car), &obs, |_| true).0 {
                    assert_eq!(yaw, 0.0, "빈 몫 {gap} 각 {off} 씨 {seed}");
                }
            }
        }
    }

    #[test]
    fn a_tube_half_seen_before_the_grasp_still_lands_on_the_view() {
        // 실물 tube_smear2: 쥐기 전 132 × 26 mm 만 본 튜브가 돌지 않고 옆으로 13 mm 밀려 놓여 168 × 36 mm 로 보임
        for seed in 0..20 {
            let mut g = Rng(seed);
            let car = place(&top(&mut g, 400, 0.09, 0.012, 0.0015, |x, y| x.abs() < 0.066 && y.abs() < 0.013), 31.5, [0.277, 0.064, 0.0]);
            let obs = place(&top(&mut g, 1500, 0.09, 0.012, 0.0015, |x, y| x.abs() < 0.082 && y.abs() < 0.016), 32.0, [0.274, 0.077, 0.0]);
            let Fit::Move { r, t, yaw } = fit(&w1(&car), &obs, |_| true).0 else { panic!("씨 {seed}: 안 맞춤") };
            let p = crate::geom::add(&crate::geom::mv(&r, &[0.277, 0.064, 0.0]), &t);
            // 옆으로 어긋난 몫(길이 방향은 못 본 끝만큼 모호)
            let (s, k) = 32.0f64.to_radians().sin_cos();
            let side = -(p[0] - 0.274) * s + (p[1] - 0.077) * k;
            assert!(side.abs() < 0.003 && yaw.abs() <= 3.0, "씨 {seed}: 옆 {side} 각 {yaw}");
        }
    }

    #[test]
    fn a_bad_view_leaves_the_carried_copy() {
        let mut g = Rng(3);
        let car = place(&tube(&mut g, 400, 0.0), 32.0, [0.281, 0.059, 0.0]);
        let obs = place(&tube(&mut g, 1500, 0.002), 50.0, [0.269, 0.066, 0.003]);
        // 집게가 물체의 30 % 를 가림
        let no = |obs: &[V3], vis: &dyn Fn(&V3) -> bool| {
            let (f, tr) = fit(&w1(&car), obs, vis);
            assert_eq!(f, Fit::Poor);
            tr.why
        };
        let open: Vec<V3> = obs.iter().filter(|p| p[0] < 0.295).copied().collect();
        assert_eq!(no(&open, &|p| p[0] < 0.295), "옮긴 모습이 덜 보임");
        // 옆의 다른 물건(5 cm 상자) · 튜브의 한 조각
        let other = place(&top(&mut g, 1500, 0.03, 0.05, 0.0015, |x, y| x.abs().max(y.abs()) < 0.025), 0.0, [0.28, 0.06, 0.0]);
        assert_eq!(no(&other, &|_| true), "옮긴 모습을 관측이 다 덮지 않음");
        let piece: Vec<V3> = obs.iter().filter(|p| p[0] < 0.26).copied().collect();
        assert_eq!(no(&piece, &|_| true), "옮긴 모습을 관측이 다 덮지 않음");
        // 이미 맞은 장면
        let same = place(&tube(&mut g, 1500, 0.002), 32.0, [0.281, 0.059, 0.0]);
        assert_eq!(fit(&w1(&car), &same, |_| true).0, Fit::Stay);
    }

    /// 실물 장면(연구실 책상 2026-12-22, take4 · take5 를 다시 부어 받은 것): 옮긴 칸(자리 0.1 mm · 점 수 · 보임)과 마스크 점
    fn real(b: &[u8]) -> (Fit, Tried) {
        let n = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
        let at = |o: usize| [0, 2, 4].map(|k| i16::from_le_bytes([b[o + k], b[o + k + 1]]) as f64 * 1e-4);
        let (nc, no) = (n(0), n(4));
        let car: Vec<(V3, f64)> = (0..nc).map(|i| 8 + i * 9).map(|o| (at(o), u16::from_le_bytes([b[o + 6], b[o + 7]]) as f64)).collect();
        let see: Vec<See> = (0..nc).map(|i| [See::Yes, See::Out, See::Grip, See::Blank, See::Behind][b[8 + i * 9 + 8] as usize]).collect();
        let obs: Vec<V3> = (0..no).map(|i| at(8 + nc * 9 + i * 6)).collect();
        // 옮겨 본 자리의 보임은 가장 가까운 칸의 것으로
        fit(&car, &obs, |p| see[(0..nc).min_by(|&a, &b| crate::geom::norm(&crate::geom::sub(&car[a].0, p)).total_cmp(&crate::geom::norm(&crate::geom::sub(&car[b].0, p)))).unwrap()])
    }

    #[test]
    fn real_views_of_the_whole_object_are_fitted() {
        // 자리(mm) · 각: 같은 놓음을 다 본 여러 장면이 서로 4 mm 안에서 고른 값
        for (name, b, to, turn) in [
            ("튜브 take4", &include_bytes!("../testdata/settle/tube_whole.bin")[..], [-21.0, 21.0], 14.0),
            ("테이프 take4", &include_bytes!("../testdata/settle/tape_smeared.bin")[..], [-5.0, 20.0], 0.0),
            ("테이프 take5", &include_bytes!("../testdata/settle/tape_holes.bin")[..], [0.0, 8.0], 0.0),
        ] {
            let (f, tr) = real(b);
            let Fit::Move { r, t, yaw } = f else { panic!("{name}: {} | {tr}", tr.why) };
            let n = u32::from_le_bytes(b[..4].try_into().unwrap()) as usize;
            let w = |i: usize| u16::from_le_bytes([b[8 + i * 9 + 6], b[8 + i * 9 + 7]]) as f64;
            let all: f64 = (0..n).map(w).sum();
            let c = [0, 1].map(|k| (0..n).map(|i| i16::from_le_bytes([b[8 + i * 9 + 2 * k], b[8 + i * 9 + 2 * k + 1]]) as f64 * 1e-4 * w(i)).sum::<f64>() / all);
            let d = [0, 1].map(|k| (r[k][0] * c[0] + r[k][1] * c[1] + t[k] - c[k]) * 1e3);
            assert!((d[0] - to[0]).hypot(d[1] - to[1]) < 5.0 && (yaw - turn).abs() <= 3.0, "{name}: {d:?} {yaw}° | {tr}");
        }
    }

    #[test]
    fn real_part_or_neighbour_masks_are_refused() {
        for (name, b) in [("튜브 조각", &include_bytes!("../testdata/settle/tube_part.bin")[..]), ("튜브에 밀려 5 cm 옮겨진 테이프(찾는 범위 밖)", &include_bytes!("../testdata/settle/tape_pushed.bin")[..]), ("튜브 곁의 다른 물체", &include_bytes!("../testdata/settle/neighbour.bin")[..])] {
            let (f, tr) = real(b);
            assert_eq!(f, Fit::Poor, "{name}: {tr}");
        }
    }
}
