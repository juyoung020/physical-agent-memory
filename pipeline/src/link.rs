//! 집게 링크의 자세: 뷰어가 팔을 그리는 것과 같은 링크 나무(sgview 의 robot.json)와 같은 관절값으로 구한다.
//! 쥔 물체는 이 링크에 대한 자세로 뷰어에 보내므로(칸 11, flags 비트 0), 두 쪽의 링크 자세가 같아야 물체가 턱에 맞게 놓인다.

use crate::geom::*;

/// 링크 "gripper" 까지의 관절: 부모에서의 자세, 축, 관절값 차례(없으면 고정 관절)
struct Joint {
    r: M3,
    p: V3,
    axis: V3,
    q: Option<usize>,
}

fn chain() -> &'static [Joint] {
    static C: std::sync::OnceLock<Vec<Joint>> = std::sync::OnceLock::new();
    C.get_or_init(|| {
        let Some(j) = sgview::ROBOT_FILES.iter().find(|(n, _)| *n == "robot.json").and_then(|(_, b)| serde_json::from_slice::<serde_json::Value>(b).ok()) else { return vec![] };
        let v3 = |v: &serde_json::Value| -> V3 { std::array::from_fn(|i| v[i].as_f64().unwrap_or(0.0)) };
        let empty = vec![];
        let (joints, order) = (j["joints"].as_array().unwrap_or(&empty), j["joint_order"].as_array().unwrap_or(&empty));
        let mut out = vec![];
        let mut link = "gripper".to_string();
        while let Some(k) = joints.iter().find(|k| k["child"] == link.as_str()) {
            let [a, b, c] = v3(&k["rpy"]);
            out.push(Joint { r: mm(&mm(&turn(&[0.0, 0.0, 1.0], c), &turn(&[0.0, 1.0, 0.0], b)), &turn(&[1.0, 0.0, 0.0], a)), p: v3(&k["xyz"]), axis: v3(&k["axis"]), q: order.iter().position(|n| *n == k["name"]) });
            link = k["parent"].as_str().unwrap_or("").to_string();
        }
        out.reverse();
        out
    })
}

/// 축 a(길이 1) 둘레로 t(rad)
fn turn(a: &V3, t: f64) -> M3 {
    let (s, c) = t.sin_cos();
    let k = [[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]];
    let kk = mm(&k, &k);
    std::array::from_fn(|i| std::array::from_fn(|j| (i == j) as u8 as f64 + s * k[i][j] + (1.0 - c) * kk[i][j]))
}

/// 집게 링크 → 팔 받침. q: 관절값(rad, robot.json joint_order 차례). 모델이 없거나 관절값이 모자라면 None
pub fn gripper(q: &[f32]) -> Option<(M3, V3)> {
    let c = chain();
    if c.is_empty() || c.iter().any(|j| j.q.is_some_and(|i| i >= q.len())) {
        return None;
    }
    let mut t: (M3, V3) = ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.0; 3]);
    for j in c {
        t = (mm(&t.0, &j.r), add(&mv(&t.0, &j.p), &t.1));
        if let Some(i) = j.q {
            t.0 = mm(&t.0, &turn(&j.axis, q[i] as f64));
        }
    }
    Some(t)
}

/// 고정 턱 패드(집게 링크 좌표, so101_task_robot.xml 의 fixed_jaw_pad 상자): 안쪽 면의 x, 가로(y) 반폭. 닫는 쪽 = 링크 +x. 높이는 보지 않음: 쥐었으니 패드 앞에 있고,
/// 지도의 높이가 몇 mm 어긋나도 된다
const PAD_X: f64 = -0.0079;
const PAD_Y: f64 = 0.0086;
/// 다 벌린 턱 사이(m)
const OPEN: f64 = 0.068;
/// 닫는 축을 따라 무게를 모으는 칸(m) · 벽으로 보는 두께(가장 두꺼운 곳의 몫)
const BIN: f64 = 0.002;
const WALL_SHARE: f64 = 0.35;
/// 물린 자리(집게 끝, 링크 좌표)
const TIP: V3 = [PAD_X, -0.0002, -0.0981];
/// 길쭉한 물체: 위에서 본 점 퍼짐의 긴 쪽 / 짧은 쪽이 이만큼 넘으면 긴 변이 턱을 따라 돈다 · 돌 수 있는 각(도; 더 어긋난 것은 끝을 문 것)
const LONG: f64 = 2.0;
const TURN: f64 = 45.0;

/// 닫는 턱이 물체를 두 패드 사이에 앉힌다: 긴 물체는 긴 변이 패드와 나란해지게 돌고, 고정 턱에 닿을 때까지 밀린다.
/// 실물 38 번(위에서 본 사진으로 잰 것, docs/identity.md): 긴 물체 29 번 가운데 24 번은 쥐인 동안 돈 각(−44 … +29°)이 쥐는 순간 턱과 어긋난 각과 6° 안으로
/// 같고, 38 번 가운데 37 번이 고정 턱 쪽으로 1–30 mm 밀렸다.
/// l: 턱이 문 순간 집게 링크 → 세계, pts: 쥐기 전 물체의 점(세계)과 무게. 답: 그 움직임(세계). 턱 사이에 점이 없으면 None
pub fn seat(l: &(M3, V3), pts: &[(V3, f64)]) -> Option<(M3, V3)> {
    let i3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let ((long, along), y) = (spread(pts)?, mv(&l.0, &[0.0, 1.0, 0.0]));
    let mut to = (i3, [0.0; 3]);
    if long >= LONG {
        let pi = std::f64::consts::PI;
        let d = (y[1].atan2(y[0]) - along + 0.5 * pi).rem_euclid(pi) - 0.5 * pi;
        if d.abs() <= TURN.to_radians() {
            let (r, tip) = (turn(&[0.0, 0.0, 1.0], d), add(&mv(&l.0, &TIP), &l.1));
            to = (r, sub(&tip, &mv(&r, &tip)));
        }
    }
    let there: Vec<(V3, f64)> = pts.iter().map(|p| (add(&mv(&to.0, &p.0), &to.1), p.1)).collect();
    let t = slide(l, &there)?;
    Some((to.0, add(&to.1, &t)))
}

/// 위에서 본 점 퍼짐: (긴 쪽 / 짧은 쪽, 긴 쪽의 방향 rad)
fn spread(pts: &[(V3, f64)]) -> Option<(f64, f64)> {
    let n: f64 = pts.iter().map(|p| p.1).sum();
    if pts.len() < 8 || n <= 0.0 {
        return None;
    }
    let m = [0, 1].map(|k| pts.iter().map(|p| p.0[k] * p.1).sum::<f64>() / n);
    let v = |i: usize, j: usize| pts.iter().map(|p| (p.0[i] - m[i]) * (p.0[j] - m[j]) * p.1).sum::<f64>() / n;
    let (a, b, h) = (v(0, 0), v(1, 1), v(0, 1));
    let (t, d) = (0.5 * (a + b), (0.25 * (a - b).powi(2) + h * h).sqrt());
    Some((((t + d) / (t - d).max(1e-12)).sqrt(), 0.5 * (2.0 * h).atan2(a - b)))
}

/// [`seat`] 의 미는 몫
fn slide(l: &(M3, V3), pts: &[(V3, f64)]) -> Option<V3> {
    let rt = transpose(&l.0);
    // 패드 앞 띠의 무게를 닫는 축을 따라 모음
    let n = ((1.5 * OPEN) / BIN) as usize;
    let mut bin = vec![0.0; n];
    for (p, w) in pts {
        let q = mv(&rt, &sub(p, &l.1));
        let k = ((q[0] - PAD_X + OPEN / 2.0) / BIN).floor();
        if q[1].abs() <= PAD_Y && k >= 0.0 && (k as usize) < n {
            bin[k as usize] += w;
        }
    }
    let near = |k: usize| (k.saturating_sub(1)..(k + 2).min(n)).map(|i| bin[i]).sum::<f64>() / 3.0;
    let thick: Vec<f64> = (0..n).map(near).collect();
    let most = thick.iter().copied().fold(0.0, f64::max);
    if most <= 0.0 {
        return None;
    }
    // 고정 턱 쪽 면이 패드에 닿게. 면 = 무게가 가장 두꺼운 곳의 WALL_SHARE 를 넘는 곳의 끝(고리 안쪽에 얇게 번진 점은 벽이 아니다). 고리 · 컵은 벽이 둘이고
    // 문 것은 하나다: 덜 움직이는 벽. 거의 늘 닫는 턱이 고정 턱 쪽으로 밀지만([`seat`]), 기억이 고정 턱과 겹쳐 있으면 반대로 옮긴다: 다 닫힌 집게가 문 벽은
    // 패드 앞에 있다(실물에서 테이프를 네 번 집었다 놓는 동안 지도가 패드 뒤 27 mm 에 남아 있었다)
    let solid = |k: usize| thick[k] >= WALL_SHARE * most;
    let d = (0..n).filter(|&k| solid(k) && (k == 0 || !solid(k - 1))).map(|k| OPEN / 2.0 - (k as f64 + 0.5) * BIN).min_by(|a, b| a.abs().total_cmp(&b.abs()))?;
    // 책상 위에서 밀린다: 기운 턱이라도 가로로만
    let a = mv(&l.0, &[1.0, 0.0, 0.0]);
    let flat = a[0].hypot(a[1]);
    (flat > 0.5).then(|| [a[0] / flat * d / flat, a[1] / flat * d / flat, 0.0])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_wrist_camera_is_fixed_to_the_link() {
        // 실물 스트림(cover_final, 2026-12-22)의 관절값과 카메라 자세 세 장: 링크에서 본 카메라가 늘 같은 자리여야 함
        let s: [([f32; 6], M3, V3); 3] = [
            ([-0.003068, -1.0911785, 1.1805652, 1.088424, 0.083926, 0.0836426], [[0.916211, -0.202252, 0.345906], [0.044391, -0.806718, -0.589267], [0.398229, 0.555248, -0.730146]], [0.160689, 0.038945, 0.102241]),
            ([-0.2776505, -0.7767125, 0.002468, 1.5409483, -1.5466955, 1.5869437], [[0.250106, -0.954135, 0.164539], [-0.968217, -0.246229, 0.043886], [-0.001359, -0.170286, -0.985394]], [0.194546, 0.033389, 0.276436]),
            ([-0.0061359, -1.0911785, 1.1437497, 1.0945599, 0.0823921, 0.0836426], [[0.903491, -0.217838, 0.369122], [0.045592, -0.80748, -0.58813], [0.426176, 0.548199, -0.719619]], [0.163349, 0.039324, 0.108612]),
        ];
        let cam: Vec<(M3, V3)> = s.iter().map(|(q, r, p)| {
            let l = gripper(q).unwrap();
            let rt = transpose(&l.0);
            (mm(&rt, r), mv(&rt, &sub(p, &l.1)))
        }).collect();
        for c in &cam {
            assert!(norm(&sub(&c.1, &[0.0094, 0.0384, -0.0335])) < 0.0003, "{:?}", c.1);
            assert!((0..3).all(|i| (0..3).all(|j| (c.0[i][j] - cam[0].0[i][j]).abs() < 0.001)));
        }
    }

    #[test]
    fn the_pads_turn_a_tube() {
        // 링크 = 세계(다가감 −z): 턱은 y 를 따라 선다
        let l = ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.0; 3]);
        let tube = |deg: f64, c: V3| -> Vec<(V3, f64)> {
            let r = turn(&[0.0, 0.0, 1.0], deg.to_radians());
            (0..11 * 81).map(|i| (add(&mv(&r, &[-0.010 + 0.002 * (i % 11) as f64, -0.08 + 0.002 * (i / 11) as f64, 0.0]), &c), 1.0)).collect()
        };
        for deg in [-40.0, -10.0, 0.0, 25.0] {
            let c = [PAD_X + 0.025, 0.0, -0.095];
            let to = seat(&l, &tube(deg, c)).unwrap();
            let back = mv(&to.0, &[1.0, 0.0, 0.0]);
            assert!((back[1].atan2(back[0]).to_degrees() + deg).abs() < 1.0, "{deg}");
            // 고정 턱에 붙은 자리: 가운데가 패드에서 반 폭(10 mm)
            assert!((add(&mv(&to.0, &c), &to.1)[0] - PAD_X - 0.010).abs() < 0.0025, "{deg}: {:?}", add(&mv(&to.0, &c), &to.1));
        }
        // 턱과 직각인 막대(끝을 문 것)는 돌리지 않음
        assert_eq!(seat(&l, &tube(80.0, [PAD_X + 0.03, 0.0, -0.095])).unwrap().0[0][0], 1.0);
    }

    #[test]
    fn a_ring_bitten_at_its_wall_stays() {
        // 고리(안 지름 50, 벽 6 mm)의 벽을 물고 고정 턱은 고리 안: 맞은편 벽이 턱 뒤에 있어도 문 벽이 패드에 닿은 채 그대로. 턱이 기울어도 뜨지 않음
        let c = PAD_X + 0.001 - 0.025;
        let ring: Vec<(V3, f64)> = (0..2000).map(|i| { let (a, r) = (i as f64 * 0.7, 0.025 + 0.006 * (i % 7) as f64 / 6.0); ([c + r * a.cos(), r * a.sin(), -0.085], 10.0) })
            // 안쪽에 얇게 번진 점
            .chain((0..400).map(|i| ([c - 0.024 + 0.048 * (i % 20) as f64 / 19.0, -0.01 + 0.001 * (i / 20) as f64, -0.09], 1.0))).collect();
        let l = ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.0; 3]);
        assert!(norm(&slide(&l, &ring).unwrap()) < 0.003);
        let tilt = (turn(&[0.0, 1.0, 0.0], 0.3), [0.0; 3]);
        let pts: Vec<(V3, f64)> = ring.iter().map(|p| (mv(&tilt.0, &add(&p.0, &[0.01, 0.0, 0.0])), p.1)).collect();
        let t = slide(&tilt, &pts).unwrap();
        assert!(t[2] == 0.0 && (t[0].abs() - 0.01).abs() < 0.004, "{t:?}");
        // 테이프(바깥 지름 92, 벽 9 mm)를 지도가 패드 뒤 27 mm 에 두고 있음(실물 2026-12-25): 문 벽이 패드 앞으로 오게
        let tape: Vec<(V3, f64)> = (0..3000).map(|i| { let (a, r) = (i as f64 * 0.7, 0.037 + 0.009 * (i % 7) as f64 / 6.0); ([PAD_X - 0.027 + 0.046 + r * a.cos(), r * a.sin(), -0.085], 10.0) }).collect();
        assert!((slide(&l, &tape).unwrap()[0] - 0.027).abs() < 0.004, "{:?}", slide(&l, &tape));
    }

    #[test]
    fn a_closed_jaw_brings_the_object_to_the_fixed_pad() {
        // 링크 = 세계(다가감 −z). 폭 3 cm 막대가 고정 턱에서 15 mm 떨어져 있음
        let l = ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.0; 3]);
        let pts: Vec<(V3, f64)> = (0..31 * 121).map(|i| ([PAD_X + 0.015 + 0.001 * (i % 31) as f64, -0.06 + 0.001 * (i / 31) as f64, -0.085], 1.0)).collect();
        let t = slide(&l, &pts).unwrap();
        assert!((t[0] + 0.0165).abs() < 0.002 && t[1] == 0.0 && t[2] == 0.0, "{t:?}");
        // 턱 사이에 없는 물체
        assert!(slide(&l, &pts.iter().map(|p| (add(&p.0, &[0.0, 0.2, 0.0]), p.1)).collect::<Vec<_>>()).is_none());
    }
}
