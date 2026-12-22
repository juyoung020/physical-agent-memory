//! 놓은 물체를 처음 제대로 본 장면에 맞춤(강체, 세로축 회전 + 옮김).
//!
//! 쥔 물체는 집게와 함께 굳은 몸으로 옮기지만, 집게가 비스듬히 문 물체는 물리면서 또는 놓이면서 턱 사이에서 돈다(실물 튜브: 집게가 돈 만큼
//! 옮긴 모습 32°, 놓인 뒤 본 모습 50°, 가운데 14 mm). 그대로 두면 새 관측이 옛 모습 위에 어긋난 둘째 겹으로 쌓인다.
//! 위에서 본 자리(xy)로 견준다: 관측 점 → 옮긴 점, 옮긴 점(이 장면에서 보일 자리만) → 관측 점의 평균 거리(CAP 에서 자름).
//! 좋은 장면인지는 맞춘 뒤의 덮임이 말한다: 보일 자리가 VIS_MIN 이상이고, 양쪽 점이 IN_MIN 이상 서로 IN_M 안이어야 한다.
//! 각은 길쭉한 물체(ELONG)가 돌려서 뚜렷이 나아질 때만 고친다: 테이프 롤 · 컵은 옮긴 각 그대로, 자리만(그늘져 빈 쪽끼리 맞추면 돌아 버린다).

use crate::geom::{M3, V3};

/// 찾는 범위: 세로축 회전(도) · 옮김(m)
const YAW: f64 = 40.0;
const SHIFT: f64 = 0.03;
/// 거리를 자르는 값(m): 한쪽에만 있는 점(번짐 · 못 본 끝)이 자세를 끌지 않게
const CAP: f32 = 0.012;
/// 맞은 점으로 보는 거리(m) · 그런 점이 이 몫 이상(관측 점, 옮긴 점). 관측 쪽이 느슨한 것은 쥐기 전에 다 못 본 물체라서
/// (실물: 쥐기 전 132 × 26 mm 만 본 튜브가 놓인 뒤 168 × 36 mm 로 보임)
const IN_M: f32 = 0.007;
const IN_MIN: [f64; 2] = [0.75, 0.9];
/// 각을 믿는 길쭉함: 위에서 본 점 퍼짐의 긴 쪽 / 짧은 쪽(양쪽 다). 30 % 가 빈 고리가 1.54
const ELONG: f64 = 1.8;
/// 옮긴 점 가운데 이 장면에서 보일 자리(화면 안, 집게 · 손 · 앞 물체에 안 가림)의 몫
const VIS_MIN: f64 = 0.85;
/// 나아짐: 평균 거리가 이만큼(m) 그리고 이 몫 넘게 줄어야 옮긴다(SLIDE) · 돌린다(TURN)
const SLIDE: (f64, f64) = (0.0003, 0.15);
const TURN: (f64, f64) = (0.0006, 0.25);
/// 견주는 점 수(양쪽 각각) · 이보다 적으면 판단하지 않음
const N: usize = 400;
const N_MIN: usize = 40;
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

/// 고르게 솎은 점(많아야 N 개)
fn thin<T: Copy>(p: &[T]) -> Vec<T> {
    p.iter().step_by(p.len().div_ceil(N).max(1)).copied().collect()
}

/// 위에서 본 점 퍼짐(표준편차)의 긴 쪽 / 짧은 쪽
fn elong(p: &[[f64; 2]]) -> f64 {
    let n = p.len() as f64;
    let m = [0, 1].map(|k| p.iter().map(|q| q[k]).sum::<f64>() / n);
    let c = |i: usize, j: usize| p.iter().map(|q| (q[i] - m[i]) * (q[j] - m[j])).sum::<f64>() / n;
    let (a, b, h) = (c(0, 0), c(1, 1), c(0, 1));
    let (t, d) = (0.5 * (a + b), (0.25 * (a - b).powi(2) + h * h).sqrt());
    ((t + d) / (t - d).max(1e-12)).sqrt()
}

/// 옮긴 모습 car(물체 칸 점, 세계)을 관측 obs(마스크 점, 세계)에. vis: 그 자리가 이 장면에서 보일 자리인가
pub fn fit(car: &[V3], obs: &[V3], vis: impl Fn(&V3) -> bool) -> Fit {
    if car.len() < N_MIN || obs.len() < N_MIN {
        return Fit::Poor;
    }
    let c: V3 = [0, 1, 2].map(|k| car.iter().map(|p| p[k]).sum::<f64>() / car.len() as f64);
    let xy = |p: &V3| [p[0] - c[0], p[1] - c[1]];
    let car_n = thin(car);
    let seen: Vec<[f64; 2]> = car_n.iter().filter(|p| vis(p)).map(xy).collect();
    if (seen.len() as f64) < VIS_MIN * car_n.len() as f64 {
        return Fit::Poor;
    }
    let obs_n: Vec<[f64; 2]> = thin(obs).iter().map(xy).collect();
    let (fc, fo) = (Field::new(&car.iter().map(xy).collect::<Vec<_>>()), Field::new(&obs.iter().map(xy).collect::<Vec<_>>()));
    let long = elong(&seen).min(elong(&obs_n)) >= ELONG;
    // 자세(각 rad, 옮김)마다 양쪽 거리
    let each = |yaw: f64, d: [f64; 2], f: &mut dyn FnMut(bool, f32)| {
        let (s, k) = yaw.sin_cos();
        for p in &seen {
            f(true, fo.at(k * p[0] - s * p[1] + d[0], s * p[0] + k * p[1] + d[1]));
        }
        for q in &obs_n {
            let v = [q[0] - d[0], q[1] - d[1]];
            f(false, fc.at(k * v[0] + s * v[1], -s * v[0] + k * v[1]));
        }
    };
    let cost = |yaw: f64, d: [f64; 2]| {
        let mut a = [0.0f64; 2];
        each(yaw, d, &mut |car, v| a[car as usize] += v as f64);
        0.5 * (a[1] / seen.len() as f64 + a[0] / obs_n.len() as f64)
    };
    // 한 각에서 가장 좋은 옮김: from 둘레 half 칸을 step 간격으로
    let slide = |yaw: f64, from: [f64; 2], half: i32, step: f64| {
        let mut best = (f64::MAX, from);
        for i in -half..=half {
            for j in -half..=half {
                let d = [from[0] + i as f64 * step, from[1] + j as f64 * step];
                if d[0].hypot(d[1]) > SHIFT {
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
    let wide = |yaw: f64| slide(yaw, [0.0; 2], (SHIFT / 0.005) as i32, 0.005);
    let j0 = cost(0.0, [0.0; 2]);
    let still = fine(0.0, wide(0.0).1);
    // 각: 4° 간격으로 훑고 가장 좋은 곳 둘레를 1° 로
    let n = (YAW / 4.0) as i32;
    let coarse = (-n..=n).map(|i| (4.0 * i as f64).to_radians()).map(|y| (wide(y), y)).min_by(|a, b| a.0.0.total_cmp(&b.0.0)).unwrap();
    let turned = (-3..=3).map(|i| coarse.1 + (i as f64).to_radians()).map(|y| (fine(y, coarse.0.1), y)).min_by(|a, b| a.0.0.total_cmp(&b.0.0)).unwrap();
    let better = |from: f64, to: f64, g: (f64, f64)| from - to > g.0.max(g.1 * from);
    let (j, d, yaw) = if long && better(still.0, turned.0.0, TURN) { (turned.0.0, turned.0.1, turned.1) } else { (still.0, still.1, 0.0) };
    let (j, d, yaw) = if better(j0, j, SLIDE) { (j, d, yaw) } else { (j0, [0.0; 2], 0.0) };
    // 좋은 장면인가: 맞춘 자세에서 양쪽이 서로를 덮음
    let mut hit = [0usize; 2];
    each(yaw, d, &mut |car, v| hit[car as usize] += (v <= IN_M) as usize);
    if (hit[1] as f64) < IN_MIN[1] * seen.len() as f64 || (hit[0] as f64) < IN_MIN[0] * obs_n.len() as f64 {
        return Fit::Poor;
    }
    // 높이: 맞춘 자리에서 겹친 점끼리 높이 차의 중앙값
    let (s, k) = yaw.sin_cos();
    let mut dz: Vec<f64> = car_n
        .iter()
        .filter_map(|p| {
            let q = [k * (p[0] - c[0]) - s * (p[1] - c[1]) + d[0] + c[0], s * (p[0] - c[0]) + k * (p[1] - c[1]) + d[1] + c[1]];
            // 가까운 관측 점들 가운데 가장 높은 것(윗면끼리)
            let top = |v: &[V3], q: [f64; 2]| v.iter().filter(|o| (o[0] - q[0]).hypot(o[1] - q[1]) < 0.006).map(|o| o[2]).fold(f64::MIN, f64::max);
            let (a, b) = (top(obs, q), top(car, [p[0], p[1]]));
            (a > f64::MIN && b > f64::MIN).then_some(a - b)
        })
        .collect();
    dz.sort_by(f64::total_cmp);
    let z = dz.get(dz.len() / 2).copied().unwrap_or(0.0).clamp(-DZ, DZ);
    if std::env::var_os("PAM_SETTLEDBG").is_some() {
        common::info!("settledbg 처음 {:.2} 자리만 {:.2} 돌림 {:.2}({:.0}°) → {:.2} mm, 높이 {:.1}, 보임 {:.2}, 맞음 {:.2} {:.2}", j0 * 1e3, still.0 * 1e3, turned.0.0 * 1e3, turned.1.to_degrees(), j * 1e3, z * 1e3,
            seen.len() as f64 / car_n.len() as f64, hit[1] as f64 / seen.len() as f64, hit[0] as f64 / obs_n.len() as f64);
    }
    if yaw == 0.0 && d == [0.0; 2] {
        return Fit::Stay;
    }
    let r: M3 = [[k, -s, 0.0], [s, k, 0.0], [0.0, 0.0, 1.0]];
    let t = [c[0] + d[0] - (k * c[0] - s * c[1]), c[1] + d[1] - (s * c[0] + k * c[1]), z];
    Fit::Move { r, t, yaw: yaw.to_degrees() }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn tube(rng: &mut Rng, n: usize, edge: f64) -> Vec<V3> {
        top(rng, n, 0.09, 0.012, 0.0015, |x, y| x.abs() < 0.079 - edge && y.abs() < 0.0175 - edge)
    }
    fn roll(rng: &mut Rng, n: usize, edge: f64) -> Vec<V3> {
        top(rng, n, 0.045, 0.045, 0.0015, |x, y| (0.026 + edge..0.040 - edge).contains(&x.hypot(y)))
    }

    #[test]
    fn a_tube_that_turned_in_the_jaws_lands_on_the_view() {
        // 실물 desk_tube_smear: 옮긴 모습 32° (281, 59), 놓인 뒤 50° (269, 66): 18° · 14 mm, 높이 3 mm
        for seed in 0..20 {
            let mut g = Rng(seed);
            let car = place(&tube(&mut g, 400, 0.0), 32.0, [0.281, 0.059, 0.0]);
            let truth = place(&[[0.079, 0.0, 0.012], [-0.079, 0.0, 0.012]], 50.0, [0.269, 0.066, 0.003]);
            let obs = place(&tube(&mut g, 1500, 0.002), 50.0, [0.269, 0.066, 0.003]);
            let Fit::Move { r, t, yaw } = fit(&car, &obs, |_| true) else { panic!("씨 {seed}: 안 맞춤") };
            assert!((yaw - 18.0).abs() <= 2.0, "씨 {seed}: {yaw}");
            for (e, q) in place(&[[0.079, 0.0, 0.012], [-0.079, 0.0, 0.012]], 32.0, [0.281, 0.059, 0.0]).iter().zip(&truth) {
                let p = crate::geom::add(&crate::geom::mv(&r, e), &t);
                assert!(crate::geom::norm(&crate::geom::sub(&p, q)) < 0.005, "씨 {seed}: 끝 {p:?} 기대 {q:?}");
            }
        }
    }

    #[test]
    fn a_tape_roll_shifts_but_never_turns() {
        for seed in 0..40 {
            let mut g = Rng(seed);
            let car = place(&roll(&mut g, 400, 0.0), 0.0, [0.317, 0.217, 0.0]);
            let obs = place(&roll(&mut g, 1500, 0.002), 70.0, [0.327, 0.212, 0.0]);
            let Fit::Move { t, yaw, .. } = fit(&car, &obs, |_| true) else { panic!("씨 {seed}: 자리를 안 고침") };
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
                if let Fit::Move { yaw, .. } = fit(&car, &obs, |_| true) {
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
            let Fit::Move { r, t, yaw } = fit(&car, &obs, |_| true) else { panic!("씨 {seed}: 안 맞춤") };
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
        assert_eq!(fit(&car, &obs, |p| p[0] < 0.31), Fit::Poor);
        // 옆의 다른 물건(5 cm 상자) · 튜브의 한 조각
        let other = place(&top(&mut g, 1500, 0.03, 0.05, 0.0015, |x, y| x.abs().max(y.abs()) < 0.025), 0.0, [0.28, 0.06, 0.0]);
        assert_eq!(fit(&car, &other, |_| true), Fit::Poor);
        let piece: Vec<V3> = obs.iter().filter(|p| p[0] < 0.26).copied().collect();
        assert_eq!(fit(&car, &piece, |_| true), Fit::Poor);
        // 이미 맞은 장면
        let same = place(&tube(&mut g, 1500, 0.002), 32.0, [0.281, 0.059, 0.0]);
        assert_eq!(fit(&car, &same, |_| true), Fit::Stay);
    }
}
