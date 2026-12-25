//! 지금 지도의 방식(`pipeline`)이 말하는 자세: 쥔 물체는 집게에 굳은 몸으로 붙고, 놓으면 똑바로 서서 밑에 있는 면까지 내려앉는다.
//! 쥠 · 놓음은 실물 팔에서 쓰는 판정([`crate::held::RealTracker`]) 그대로이고, 놓기는 `pipeline/src/maps.rs` 의 `release_on` · `resting` · `surface` 와 같은 식이다.
use super::score::{At, HERE, apply, between, compose, inverse, transpose};
use super::take::{Look, Row};
use kin::{Robot, V3};
use std::collections::HashMap;

/// maps.rs 의 값
const UNDER_M: f64 = 0.012;
const UNDER_CELL: f64 = 0.006;
const UNDER_UP: f64 = 0.012;
const UNDER_SHARE: f64 = 0.15;
const UNDER_MIN: usize = 10;
const UNDER_SIDE: f64 = 0.05;
const UNDER_DIRS: usize = 16;
const UNDER_FLAT: f64 = 0.004;
const SET_DOWN_DZ: f64 = 0.06;
/// 메시를 지도의 점처럼 고르게 덮는 간격(m)
const STEP: f64 = 0.004;

/// 지도의 물체 하나: 면을 고르게 덮은 점, 작은 변(m), 가운데
pub struct Thing {
    pub pts: Vec<V3>,
    pub c: V3,
    small: f64,
}
impl Thing {
    pub fn new(tris: &[[V3; 3]]) -> Thing {
        let mut pts = vec![];
        for [a, b, c] in tris {
            let (u, v) = (kin::sub(*b, *a), kin::sub(*c, *a));
            let n = (kin::norm(u).max(kin::norm(v)).max(kin::norm(kin::sub(u, v))) / STEP).ceil().max(1.0) as usize;
            for i in 0..=n {
                for j in 0..=n - i {
                    pts.push(kin::add(*a, kin::add(kin::scale(u, i as f64 / n as f64), kin::scale(v, j as f64 / n as f64))));
                }
            }
        }
        let (lo, hi) = pts.iter().fold(([f64::MAX; 3], [f64::MIN; 3]), |(lo, hi), p| (std::array::from_fn(|k| lo[k].min(p[k])), std::array::from_fn(|k| hi[k].max(p[k]))));
        Thing { pts, c: kin::scale(kin::add(lo, hi), 0.5), small: (hi[0] - lo[0]).min(hi[1] - lo[1]) }
    }
    fn low(&self, at: &At) -> f64 {
        self.pts.iter().map(|p| apply(at, *p)[2]).fold(f64::MAX, f64::min)
    }
}

fn middle(mut v: Vec<f64>) -> Option<f64> {
    let k = v.len() / 2;
    (!v.is_empty()).then(|| *v.select_nth_unstable_by(k, f64::total_cmp).1)
}

/// 물체를 받칠 수 있는 가장 높은 면
fn holds_up(mut z: Vec<([f64; 2], f64)>) -> Option<f64> {
    z.sort_by(|a, b| b.1.total_cmp(&a.1));
    let n = z.len() as f64;
    let mut side = [0usize; UNDER_DIRS];
    for (i, (p, h)) in z.iter().enumerate() {
        for (k, s) in side.iter_mut().enumerate() {
            let (y, x) = (k as f64 * std::f64::consts::TAU / UNDER_DIRS as f64).sin_cos();
            *s += (x * p[0] + y * p[1] > 0.0) as usize;
        }
        if (i + 1) as f64 > n * UNDER_SHARE && side.iter().all(|&s| s as f64 >= n * UNDER_SIDE) {
            return middle(z.iter().map(|x| x.1).filter(|x| *x >= h - UNDER_FLAT).collect());
        }
    }
    middle(z.iter().map(|x| x.1).collect())
}

/// 물체 who 가 자세 at 들에서 딛는 면의 높이. 책상은 다 본 것으로 친다
fn surface(things: &[Thing], at: &[At], who: usize, low: f64) -> Option<f64> {
    let cell = |p: &V3| [(p[0] / UNDER_CELL).floor() as i32, (p[1] / UNDER_CELL).floor() as i32];
    let r = (UNDER_M / UNDER_CELL).ceil() as i32;
    let mut foot: HashMap<[i32; 2], (Vec<f64>, bool)> = HashMap::new();
    for p in &things[who].pts {
        let c = cell(&apply(&at[who], *p));
        (-r..=r).for_each(|x| (-r..=r).for_each(|y| foot.entry([c[0] + x, c[1] + y]).or_default().1 |= x == 0 && y == 0));
    }
    for (i, t) in things.iter().enumerate().filter(|(i, _)| *i != who) {
        for p in &t.pts {
            let p = apply(&at[i], *p);
            if let Some(z) = foot.get_mut(&cell(&p)) {
                z.0.push(p[2]);
            }
        }
    }
    let foot: Vec<([i32; 2], f64, f64, bool)> = foot
        .into_iter()
        .map(|(c, (mut z, own))| {
            z.push(kin::DESK_Z);
            let top = z.iter().copied().fold(f64::MIN, f64::max);
            (c, top, middle(z.into_iter().filter(|h| *h >= top - UNDER_FLAT).collect()).unwrap_or(f64::MIN), own)
        })
        .collect();
    let own = || foot.iter().filter(|x| x.3).map(|x| x.0);
    let mid = [0, 1].map(|k| 0.5 * (own().map(|c| c[k]).min().unwrap_or(0) + own().map(|c| c[k]).max().unwrap_or(0)) as f64);
    let seen = |under: bool| -> Vec<([f64; 2], f64)> { foot.iter().filter(|x| (x.3 || !under) && x.1 <= low + UNDER_UP).map(|x| ([x.0[0] as f64 - mid[0], x.0[1] as f64 - mid[1]], x.2)).collect() };
    let under = seen(true);
    let z = if under.len() >= UNDER_MIN.max(own().count() / 2) { under } else { seen(false) };
    if z.len() < UNDER_MIN { None } else { holds_up(z) }
}

/// 놓인 자세: 기운 것을 바로 세우고(넘어갈 만큼 기울었으면 그대로) 면 to 에 내려놓는다. at0 = 쥐기 전
fn resting(t: &Thing, at0: &At, now: &At, to: f64) -> At {
    let low = |a: &At| t.pts.iter().map(|p| apply(a, *p)).enumerate().min_by(|a, b| a.1[2].total_cmp(&b.1[2]));
    let Some((k, foot)) = low(now) else { return *now };
    let mid = kin::scale(t.pts.iter().fold([0.0; 3], |a, p| kin::add(a, *p)), 1.0 / t.pts.len() as f64);
    let turn = kin::mm(&now.0, &transpose(&at0.0));
    let up = between(kin::unit([turn[0][2], turn[1][2], turn[2][2]]), [0.0, 0.0, 1.0]);
    let level = (kin::mm(&up, &now.0), kin::add(kin::mv(&up, kin::sub(now.1, foot)), foot));
    let side = |a: &At| kin::sub(apply(a, mid), apply(a, t.pts[k]));
    let (a, b) = (side(now), side(&level));
    let mut out = if a[0] * b[0] + a[1] * b[1] > 0.0 { level } else { *now };
    let dz = to - low(&out).map_or(to, |p| p.1[2]);
    if dz > -SET_DOWN_DZ {
        out.1[2] += dz;
    }
    out
}

/// 놓음([`Memory::release_on`])
fn release(things: &[Thing], at: &[At], who: usize, at0: &At, ground0: f64, gap: f64) -> At {
    let t = &things[who];
    let (p, p0) = (apply(&at[who], t.c), apply(at0, t.c));
    let back = (p[0] - p0[0]).hypot(p[1] - p0[1]) < 0.5 * t.small;
    let before = if back { ground0.max(kin::DESK_Z) } else { kin::DESK_Z };
    let to = surface(things, at, who, t.low(&at[who]) - gap).map_or(before, |z| z.max(kin::DESK_Z)) + gap;
    resting(t, at0, &at[who], to)
}

/// 지도의 말: 줄마다 물체마다의 자세, 줄마다 쥔 것으로 보나. who = 집는 물체(실물에서는 서보 요청의 hold_id 로 안다)
pub fn follow(robot: &Robot, pads: &[(f64, f64)], things: &[Thing], who: usize, rows: &[Row], looks: &[Look]) -> (Vec<Vec<At>>, Vec<bool>) {
    let mut hold = crate::held::RealTracker::new(pads.to_vec());
    let mut at = vec![HERE; things.len()];
    // (쥔 첫 자세의 집게, 쥐기 전 물체, 딛던 면, 바닥과 면의 틈)
    let mut carry: Option<(At, At, f64, f64)> = None;
    let (mut out, mut held) = (vec![], vec![]);
    for (i, r) in rows.iter().enumerate() {
        // 카메라가 다시 본 자리로. 지우고 새로 만든 지도도 같은 자리다
        if let Some(l) = looks.iter().find(|l| l.row == i) {
            at.clone_from(&l.at);
        }
        // 장면은 15 Hz 로 온다
        if i % 3 == 0 {
            let q = crate::source::model_q(robot, &r.read);
            let cam = robot.camera(&q);
            let jaw = crate::source::Jaw { load: Some(r.load[5]), bites: Some(r.hold), id: Some(who as u64) };
            let g = hold.update(r.t, &q, &jaw, &cam, &robot.tcp(&q)).map(|h| {
                let t = h.grasp.t.map(f64::from);
                compose(&(crate::held::cv_rot(&cam), cam.p), &([[t[0], t[1], t[2]], [t[4], t[5], t[6]], [t[8], t[9], t[10]]], [t[3], t[7], t[11]]))
            });
            match (g, &carry) {
                (Some(g), None) => {
                    let low = things[who].low(&at[who]);
                    let ground = surface(things, &at, who, low).map_or(kin::DESK_Z, |z| z.max(kin::DESK_Z));
                    carry = Some((g, at[who], ground, (low - ground).max(0.0)));
                }
                (Some(g), Some((g0, a0, ..))) => at[who] = compose(&compose(&g, &inverse(g0)), a0),
                (None, Some((_, a0, ground, gap))) => {
                    at[who] = release(things, &at, who, a0, *ground, *gap);
                    carry = None;
                }
                (None, None) => {}
            }
        }
        out.push(at.clone());
        held.push(carry.is_some());
    }
    (out, held)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(c: V3, half: V3) -> Thing {
        let p: Vec<V3> = (0..8).map(|k| std::array::from_fn(|i| c[i] + if k >> i & 1 > 0 { half[i] } else { -half[i] })).collect();
        Thing::new(&crate::drive::geom::hull_faces(&p).unwrap())
    }
    fn lean(t: &Thing, deg: f64, by: V3) -> At {
        let r = kin::axis_angle([0.0, 1.0, 0.0], f64::to_radians(deg));
        (r, kin::add(kin::sub(t.c, kin::mv(&r, t.c)), by))
    }

    /// 조금 기운 것은 바로 서서 책상에, 다른 물체 위면 그 윗면에
    #[test]
    fn a_leaning_block_is_set_upright_on_what_is_under_it() {
        let z = kin::DESK_Z;
        let things = [block([0.2, 0.0, z + 0.02], [0.02, 0.02, 0.02]), block([0.3, 0.1, z + 0.015], [0.06, 0.06, 0.015])];
        let at = [lean(&things[0], 12.0, [0.0, -0.1, 0.03]), HERE];
        let a = release(&things, &at, 0, &HERE, z, 0.0);
        assert!(a.0[2][2] > 0.999999 && (things[0].low(&a) - z).abs() < 1e-6);
        let at = [lean(&things[0], 12.0, [0.1, 0.1, 0.05]), HERE];
        let a = release(&things, &at, 0, &HERE, z, 0.0);
        assert!((things[0].low(&a) - (z + 0.03)).abs() < 1e-6, "{}", things[0].low(&a) - z);
    }

    /// 넘어갈 만큼 기운 것은 세우지 않는다
    #[test]
    fn a_block_past_its_balance_stays_as_it_is() {
        let t = [block([0.2, 0.0, kin::DESK_Z + 0.05], [0.01, 0.01, 0.05])];
        let a = release(&t, &[lean(&t[0], 40.0, [0.0, 0.1, 0.02])], 0, &HERE, kin::DESK_Z, 0.0);
        assert!((a.0[2][2].acos().to_degrees() - 40.0).abs() < 1e-6);
    }
}
