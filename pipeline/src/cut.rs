//! 넓고 납작한 것(책 · 폰 · 상자) 위에 놓인 물체를 받침과 따로 둠.
//!
//! 색이 닮은 둘은 분할이 자주 마스크 하나로 덮고, 한 번 섞인 기록은 스스로 낫지 않는다: 두 물체의 점을 다 가져 그 뒤의 마스크는 어느 쪽이든 "이 기록 위"다.
//! 둘을 가르는 것은 높이다: 받침의 윗면은 한 높이의 넓은 면이고, 위의 물체는 그 면에서 솟으며, 면은 위의 물체 밖으로 나와 있다([`split_at`]).
//! 모양만으로 자르면 한 물체의 턱도 잘리므로, 위의 것만 덮은 마스크가 여러 장면에서 나왔어야 한다([`find`]: 덜 나뉜 마스크를 다른 시점의 마스크가
//! 나눈 몫으로 판정하는 MaskClustering, Yan 등, CVPR 2024 과 같은 생각).
use crate::geom::{FastMap, V3};

/// 마스크를 남기는 칸(m) · 기록마다 남기는 마스크 수
const MARK_VOX: f64 = 0.01;
pub const MARK_MAX: usize = 48;
/// 위의 것만 덮은 마스크가 나온 장면 수와, 이 기록을 본 장면 가운데 차지하는 몫의 하한
const ALONE_N: usize = 3;
const ALONE_SHARE: f64 = 0.25;
/// 마스크가 한쪽만 덮음: 그쪽 칸의 몫 하한, 다른 쪽 칸의 몫 상한
const IN: f64 = 0.7;
const OUT: f64 = 0.15;

/// 받침 윗면의 반 두께(m), 위의 것이 솟은 높이(m)
pub const BAND: f64 = 0.007;
const STEP: f64 = 0.015;
/// 위의 것은 면에서 턱지게 솟는다: 위에서 본 1 cm 칸 가운데 STEP 넘게 솟은 칸의 몫 하한(마우스의 등은 서서히 오른다)
const SHARP: f64 = 0.7;
/// 윗면에서 이만큼(m) 위부터 위의 것의 점(면 자신의 깊이 잡음)
const LIFT: f64 = 0.004;
/// 받침의 윗면은 정말 평평해야 한다: 위의 것 밖의 1 cm 칸마다 가장 높은 점이 그 높이에서 FLAT 안인 칸의 몫 하한 · 칸 수 하한(cm²) · 가장 짧은 폭(m)
const FLAT: f64 = 0.004;
const FLAT_SHARE: f64 = 0.8;
const FLAT_MIN: usize = 20;
const FACE_WIDE: f64 = 0.04;
/// 위의 것 · 받침 저마다의 점 몫 하한, 위의 것의 가장 긴 변(m) 하한
const PART: f64 = 0.12;
const TOP_LEN: f64 = 0.02;
/// 받침의 기록에 섞인 위의 것 점의 몫 상한
const UNDER_UP: f64 = 0.35;

/// 기록에 들어온 마스크 하나: 장면, 덮은 칸(가운데 점), 생김새
#[derive(Clone)]
pub struct Mark {
    pub seg: u32,
    cells: std::sync::Arc<[[f32; 3]]>,
    pub look: Option<crate::maps::Rec>,
}

impl Mark {
    pub fn new(seg: u32, pts: &[(V3, [u8; 3])], look: Option<crate::maps::Rec>) -> Mark {
        let mut v: Vec<(u64, [f32; 3])> = pts.iter().map(|p| (crate::maps::key(&p.0, MARK_VOX), p.0.map(|x| x as f32))).collect();
        v.sort_unstable_by_key(|x| x.0);
        v.dedup_by_key(|x| x.0);
        Mark { seg, cells: v.into_iter().map(|x| x.1).collect(), look }
    }
}

/// 받침과 그 위의 것을 가르는 자리: 받침 윗면 높이, 위의 것의 가로 상자
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Step {
    pub z: f64,
    pub lo: [f64; 2],
    pub hi: [f64; 2],
}

impl Step {
    /// 점이 위의 것의 것인가
    pub fn above(&self, p: &V3) -> bool {
        p[2] > self.z + LIFT && (0..2).all(|k| p[k] >= self.lo[k] - MARK_VOX && p[k] <= self.hi[k] + MARK_VOX)
    }
}

fn pct(mut v: Vec<f64>, q: f64) -> f64 {
    let i = ((v.len() - 1) as f64 * q) as usize;
    *v.select_nth_unstable_by(i, f64::total_cmp).1
}

/// 점들이 납작한 받침과 그 위에 솟은 것으로 갈리는 자리: 2 mm 마다의 높이 가운데 받침의 평평한 면이 가장 넓은 것
pub fn split_at(pts: &[V3]) -> Option<Step> {
    if pts.len() < 30 {
        return None;
    }
    let (lo, hi) = pts.iter().fold((f64::MAX, f64::MIN), |a, p| (a.0.min(p[2]), a.1.max(p[2])));
    let n = ((hi - STEP - lo) / 0.002).max(0.0) as usize;
    (0..n).filter_map(|i| step(pts, lo + i as f64 * 0.002)).max_by_key(|s| s.1).map(|s| s.0)
}

/// 높이 z 에서 갈리면 그 자리와 받침의 평평한 칸 수
fn step(pts: &[V3], z: f64) -> Option<(Step, usize)> {
    let top: Vec<&V3> = pts.iter().filter(|p| p[2] > z + BAND).collect();
    if (top.len().min(pts.len() - top.len()) as f64) < PART * pts.len() as f64 {
        return None;
    }
    let q = |k: usize, f: f64| pct(top.iter().map(|v| v[k]).collect(), f);
    let s = Step { z, lo: [0, 1].map(|k| q(k, 0.02)), hi: [0, 1].map(|k| q(k, 0.98)) };
    if (s.hi[0] - s.lo[0]).max(s.hi[1] - s.lo[1]) < TOP_LEN {
        return None;
    }
    // 위에서 본 높이 지도: 위의 것 안에서는 턱지게 솟고, 밖에서는 어디나 받침의 윗면 높이. 마우스 · 신발처럼 둥근 물체는 칸마다 높이가 다르고,
    // 접시 · 팬의 바닥은 테 안에 든다
    let map = |f: &dyn Fn(&V3) -> bool| {
        let mut h: FastMap<[i32; 2], f64> = FastMap::default();
        for p in pts.iter().filter(|p| f(p)) {
            let e = h.entry([0, 1].map(|k| (p[k] / MARK_VOX).floor() as i32)).or_insert(f64::MIN);
            *e = e.max(p[2]);
        }
        h
    };
    let up = map(&|p| p[2] > z + BAND);
    if (up.values().filter(|v| **v >= z + STEP).count() as f64) < SHARP * up.len() as f64 {
        return None;
    }
    let h = map(&|p| (0..2).any(|k| p[k] < s.lo[k] - MARK_VOX || p[k] > s.hi[k] + MARK_VOX));
    let flat: Vec<(&[i32; 2], &f64)> = h.iter().filter(|x| (x.1 - z).abs() <= FLAT).collect();
    if flat.len() < FLAT_MIN || (flat.len() as f64) < FLAT_SHARE * h.len() as f64 {
        return None;
    }
    // 가장 좁은 폭: 비스듬히 놓인 면도기 손잡이도 가늘다
    let narrow = (0..12).map(|i| (i as f64 * std::f64::consts::PI / 12.0).sin_cos()).map(|(sn, cs)| {
        let v = |f: f64| pct(flat.iter().map(|c| c.0[0] as f64 * cs + c.0[1] as f64 * sn).collect(), f);
        (v(0.95) - v(0.05) + 1.0) * MARK_VOX
    }).fold(f64::MAX, f64::min);
    let z = flat.iter().map(|c| c.1).sum::<f64>() / flat.len() as f64;
    (narrow >= FACE_WIDE).then_some((Step { z, ..s }, flat.len()))
}

/// 기록 하나가 받침과 그 위의 물체를 함께 담았는가: 점이 그렇게 갈리고, 한쪽만 덮은 마스크가 여러 장면에서 나왔어야 한다.
/// 돌려줌: 가르는 자리, 마스크마다 한쪽(위 = true, 둘 다면 None)
pub fn find(marks: &[Mark], pts: &[V3]) -> Option<(Step, Vec<Option<bool>>)> {
    if marks.len() < ALONE_N {
        return None;
    }
    let s = split_at(pts)?;
    let of: Vec<Option<bool>> = marks.iter().map(|m| {
        let up = m.cells.iter().filter(|c| s.above(&c.map(|x| x as f64))).count() as f64 / m.cells.len().max(1) as f64;
        if up >= IN { Some(true) } else if up <= OUT { Some(false) } else { None }
    }).collect();
    let mut all: Vec<u32> = marks.iter().map(|m| m.seg).collect();
    all.dedup();
    let mut top: Vec<u32> = marks.iter().zip(&of).filter(|x| *x.1 == Some(true)).map(|x| x.0.seg).collect();
    top.dedup();
    (top.len() >= ALONE_N && top.len() as f64 >= ALONE_SHARE * all.len() as f64).then_some((s, of))
}

/// top 이 받침 under 위에 올라서 있는가(두 기록의 점): 합친 점이 받침과 위의 것으로 갈리고, 두 기록이 저마다 한쪽
pub fn stands(top: &[V3], under: &[V3]) -> Option<Step> {
    let both: Vec<V3> = top.iter().chain(under).copied().collect();
    let s = split_at(&both)?;
    let up = |p: &[V3]| p.iter().filter(|p| s.above(p)).count() as f64 / p.len().max(1) as f64;
    // 두 기록 다 조금씩 섞여 있다: 테이프의 기록에는 구멍으로 보인 책이, 책의 기록에는 테이프의 윗면이
    (up(top) >= 0.5 && up(under) <= UNDER_UP).then_some(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 상자(가운데 c, 크기 s)의 윗면과 옆면 넷에 4 mm 마다 점
    fn shell(c: V3, s: V3) -> Vec<V3> {
        let n = s.map(|x| (x / 0.004).round() as i32);
        let mut v = vec![];
        for x in 0..=n[0] {
            for y in 0..=n[1] {
                for z in 0..=n[2] {
                    if z == n[2] || x == 0 || x == n[0] || y == 0 || y == n[1] {
                        v.push([0, 1, 2].map(|k| c[k] - s[k] / 2.0 + [x, y, z][k] as f64 * 0.004));
                    }
                }
            }
        }
        v
    }
    fn mark(seg: u32, p: &[V3]) -> Mark {
        Mark::new(seg, &p.iter().map(|q| (*q, [0; 3])).collect::<Vec<_>>(), None)
    }
    fn roll(r: f64, z0: f64) -> Vec<V3> {
        (0..90).flat_map(|i| (0..13).map(move |z| { let a = i as f64 * 0.0698; [r * a.cos(), r * a.sin(), z0 + z as f64 * 0.004] })).collect()
    }

    #[test]
    fn a_roll_on_a_book_is_split_from_it_when_photos_show_it_alone() {
        let (book, roll) = (shell([0.0, 0.0, 0.014], [0.19, 0.18, 0.028]), roll(0.045, 0.028));
        let all: Vec<V3> = book.iter().chain(&roll).copied().collect();
        let s = split_at(&all).expect("책 윗면에서 갈림");
        assert!((s.z - 0.028).abs() < 0.008, "{s:?}");
        let marks = |both: u32, alone: u32| -> Vec<Mark> { (0..both).map(|i| mark(i, &all)).chain((both..both + alone).map(|i| mark(i, &roll))).collect() };
        let (_, of) = find(&marks(6, 4), &all).expect("네 장면이 테이프만 덮음");
        assert!(of[..6].iter().all(|x| x.is_none()) && of[6..].iter().all(|x| *x == Some(true)));
        assert!(find(&marks(6, 2), &all).is_none() && find(&marks(20, 3), &all).is_none(), "늘 함께 덮이면 한 물체");
        assert!(stands(&roll, &book).is_some() && stands(&book, &roll).is_none());
    }

    #[test]
    fn a_box_on_a_box_is_split_and_single_things_are_not() {
        let (low, high) = (shell([0.0, 0.0, 0.025], [0.14, 0.10, 0.05]), shell([0.0, 0.0, 0.07], [0.07, 0.05, 0.04]));
        assert!(split_at(&low.iter().chain(&high).copied().collect::<Vec<_>>()).is_some());
        // 상자 하나 · 테이프 하나 · 나란한 높이 다른 두 상자의 낮은 쪽이 좁음 · 테 있는 접시
        assert!(split_at(&low).is_none() && split_at(&roll(0.045, 0.0)).is_none());
        let dish: Vec<V3> = shell([0.0, 0.0, 0.002], [0.12, 0.12, 0.004]).into_iter().chain(roll(0.075, 0.0)).collect();
        assert!(split_at(&dish).is_none(), "바닥이 테 안에 듦");
        // 둥근 것(마우스): 어느 높이에도 평평한 면이 없음
        let dome: Vec<V3> = (-15..=15).flat_map(|x| (-9..=9).map(move |y| (x as f64 * 0.004, y as f64 * 0.004))).map(|(x, y)| [x, y, 0.038 * (1.0 - (x / 0.065).powi(2) - (y / 0.045).powi(2)).max(0.0)]).collect();
        assert!(split_at(&dome).is_none());
        // 비스듬히 누운 면도기: 솟은 머리와 가는 손잡이는 한 물체
        let razor: Vec<V3> = (0..34).flat_map(|i| (-2..=2).map(move |j| (i as f64 * 0.004, j as f64 * 0.004))).map(|(u, v)| [0.707 * (u - v), 0.707 * (u + v), 0.010])
            .chain(shell([-0.01, -0.01, 0.02], [0.03, 0.03, 0.04])).collect();
        assert!(split_at(&razor).is_none());
    }
}
