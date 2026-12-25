//! 자세 오차: 지도가 말하는 옮김과 정답 옮김(둘 다 처음 지도의 자리 → 지금)을 같은 물체에서 견준다.
use kin::{M3, V3};

/// 처음 지도의 자리 → 지금(p' = r p + t)
pub type At = (M3, V3);
pub const HERE: At = ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.0; 3]);

pub fn transpose(m: &M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| m[j][i]))
}
/// 옮김을 점에
pub fn apply(a: &At, p: V3) -> V3 {
    kin::add(kin::mv(&a.0, p), a.1)
}
/// a × b: b 다음에 a
pub fn compose(a: &At, b: &At) -> At {
    (kin::mm(&a.0, &b.0), apply(a, b.1))
}
pub fn inverse(a: &At) -> At {
    let r = transpose(&a.0);
    (r, kin::scale(kin::mv(&r, a.1), -1.0))
}
/// a 를 b 로 돌리는 가장 작은 돌림(둘 다 단위)
pub fn between(a: V3, b: V3) -> M3 {
    let (v, c) = (kin::cross(a, b), kin::dot(a, b));
    let s = kin::norm(v);
    if s > 1e-9 {
        return kin::axis_angle(kin::scale(v, 1.0 / s), s.atan2(c));
    }
    if c > 0.0 {
        return HERE.0;
    }
    // 정반대: 수직인 아무 축으로 반 바퀴
    let x = if a[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    kin::axis_angle(kin::unit(kin::cross(a, x)), std::f64::consts::PI)
}

/// 둥근 물체의 축: 그 둘레로 돌아도 모양이 같다. 둘 다 처음 자리에서의 방향
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Round {
    /// 둥글지 않음
    No,
    /// 이 축 둘레로만
    About(V3),
    /// 이 축 둘레와, 축을 뒤집어도(고리 · 원통)
    Either(V3),
}

/// 한 순간의 오차: 가로 · 높이(mm), 기울기 · 돌림(도)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Err {
    pub flat: f64,
    pub high: f64,
    pub tilt: f64,
    pub turn: f64,
}
impl Err {
    pub fn all(&self) -> [f64; 4] {
        [self.flat, self.high, self.tilt, self.turn]
    }
    /// 가운데 사이의 거리(mm)
    pub fn far(&self) -> f64 {
        self.flat.hypot(self.high)
    }
}

/// said = 지도의 말, truth = 정답, c = 물체의 가운데(처음 지도의 자리)
pub fn err(said: &At, truth: &At, c: V3, round: Round) -> Err {
    let d = kin::scale(kin::sub(apply(said, c), apply(truth, c)), 1e3);
    // 정답 → 말로 가는 돌림. 둥근 축 둘레의 몫은 모양에 보이지 않으므로 뺀다
    let r = match round {
        Round::No => kin::mm(&said.0, &transpose(&truth.0)),
        Round::About(a) => between(kin::mv(&truth.0, a), kin::mv(&said.0, a)),
        Round::Either(a) => {
            let (t, s) = (kin::mv(&truth.0, a), kin::mv(&said.0, a));
            between(t, if kin::dot(t, s) < 0.0 { kin::scale(s, -1.0) } else { s })
        }
    };
    // 돌림 = 세로축 둘레의 돌림(turn) 다음에 세로축을 눕히는 돌림(tilt)
    let tilt = r[2][2].clamp(-1.0, 1.0).acos();
    let flat = kin::mm(&transpose(&between([0.0, 0.0, 1.0], [r[0][2], r[1][2], r[2][2]])), &r);
    let turn = flat[1][0].atan2(flat[0][0]);
    Err { flat: d[0].hypot(d[1]), high: d[2].abs(), tilt: tilt.to_degrees(), turn: turn.to_degrees().abs() }
}

/// 가운뎃값과 90 %. 빈 것은 None
pub fn mid90(v: &[f64]) -> Option<[f64; 2]> {
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    let at = |f: f64| {
        let x = f * (v.len() - 1) as f64;
        let (a, b) = (v[x.floor() as usize], v[x.ceil() as usize]);
        a + (b - a) * x.fract()
    };
    (!v.is_empty()).then(|| [at(0.5), at(0.9)])
}

#[cfg(test)]
mod tests {
    use super::*;

    const C: V3 = [0.25, -0.1, 0.02];
    fn turned(axis: V3, deg: f64, by: V3) -> At {
        // 물체의 가운데 둘레로 돌리고 by 만큼 옮김
        let r = kin::axis_angle(kin::unit(axis), deg.to_radians());
        (r, kin::add(kin::sub(C, kin::mv(&r, C)), by))
    }
    fn near(e: Err, want: [f64; 4]) {
        assert!(e.all().iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-6), "{e:?} {want:?}");
    }

    #[test]
    fn the_same_pose_is_no_error() {
        let t = turned([0.3, 0.5, 0.8], 70.0, [0.05, -0.02, 0.1]);
        near(err(&t, &t, C, Round::No), [0.0; 4]);
    }

    /// 넣은 만큼 그대로 나온다. 정답이 이미 기울어 있어도 같다
    #[test]
    fn each_part_reads_what_was_put_in() {
        for base in [HERE, turned([1.0, 0.2, 0.1], 35.0, [0.1, 0.0, 0.05])] {
            let c = apply(&base, C);
            let by = |axis: V3, deg: f64, d: V3| -> At {
                let r = kin::axis_angle(axis, f64::to_radians(deg));
                compose(&(r, kin::add(kin::sub(c, kin::mv(&r, c)), d)), &base)
            };
            near(err(&by([0.0, 0.0, 1.0], 0.0, [0.003, 0.004, -0.007]), &base, C, Round::No), [5.0, 7.0, 0.0, 0.0]);
            near(err(&by([0.0, 0.0, 1.0], -20.0, [0.0; 3]), &base, C, Round::No), [0.0, 0.0, 0.0, 20.0]);
            near(err(&by([0.0, 1.0, 0.0], 12.0, [0.0; 3]), &base, C, Round::No), [0.0, 0.0, 12.0, 0.0]);
        }
    }

    /// 고리는 제 축으로 돌아도, 뒤집혀도 같은 모양. 컵은 뒤집히면 다르다. 누운 원통은 굴러도 같고 옆으로 돌면 돌림
    #[test]
    fn round_things_do_not_count_the_turn_no_one_can_see() {
        let up = [0.0, 0.0, 1.0];
        near(err(&turned(up, 90.0, [0.0; 3]), &HERE, C, Round::Either(up)), [0.0; 4]);
        near(err(&turned([1.0, 0.0, 0.0], 180.0, [0.0; 3]), &HERE, C, Round::Either(up)), [0.0; 4]);
        assert!((err(&turned([1.0, 0.0, 0.0], 180.0, [0.0; 3]), &HERE, C, Round::About(up)).tilt - 180.0).abs() < 1e-6);
        near(err(&turned([1.0, 0.0, 0.0], 15.0, [0.0; 3]), &HERE, C, Round::Either(up)), [0.0, 0.0, 15.0, 0.0]);
        let along = [1.0, 0.0, 0.0];
        near(err(&turned(along, 77.0, [0.0; 3]), &HERE, C, Round::Either(along)), [0.0; 4]);
        near(err(&turned(up, 25.0, [0.0; 3]), &HERE, C, Round::Either(along)), [0.0, 0.0, 0.0, 25.0]);
        near(err(&turned([0.0, 1.0, 0.0], 25.0, [0.0; 3]), &HERE, C, Round::Either(along)), [0.0, 0.0, 25.0, 0.0]);
    }

    #[test]
    fn quantiles_are_of_the_values() {
        let v: Vec<f64> = (0..=10).rev().map(f64::from).collect();
        assert_eq!(mid90(&v), Some([5.0, 9.0]));
        assert_eq!(mid90(&[]), None);
    }
}
