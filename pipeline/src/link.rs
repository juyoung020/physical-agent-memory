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
/// 닫는 턱은 물체를 고정 턱에 닿을 때까지 민다. l: 쥔 순간 집게 링크 → 세계, pts: 쥐기 전 물체의 점(세계).
/// 답: 쥐면서 옮겨진 만큼(세계). 턱 사이에 점이 없으면 None
pub fn slide(l: &(M3, V3), pts: &[V3]) -> Option<V3> {
    let rt = transpose(&l.0);
    let mut x: Vec<f64> = pts
        .iter()
        .map(|p| mv(&rt, &sub(p, &l.1)))
        .filter(|q| q[1].abs() <= PAD_Y && q[0] > PAD_X - OPEN / 2.0 && q[0] < PAD_X + OPEN)
        .map(|q| q[0])
        .collect();
    x.sort_unstable_by(f64::total_cmp);
    // 패드 앞에서 고정 턱 쪽 끝(5 %: 튄 점 하나가 정하지 않게)이 패드 면에 닿게
    let d = PAD_X - x.get(x.len() / 20)?;
    Some(mv(&l.0, &[d, 0.0, 0.0]))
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
    fn a_closed_jaw_brings_the_object_to_the_fixed_pad() {
        // 링크 = 세계(다가감 −z). 폭 3 cm 막대가 고정 턱에서 15 mm 떨어져 있음
        let l = ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.0; 3]);
        let pts: Vec<V3> = (0..31 * 121).map(|i| [PAD_X + 0.015 + 0.001 * (i % 31) as f64, -0.06 + 0.001 * (i / 31) as f64, -0.085]).collect();
        let t = slide(&l, &pts).unwrap();
        assert!((t[0] + 0.0165).abs() < 0.002 && t[1] == 0.0 && t[2] == 0.0, "{t:?}");
        // 턱 사이에 없는 물체
        assert!(slide(&l, &pts.iter().map(|p| add(p, &[0.0, 0.2, 0.0])).collect::<Vec<_>>()).is_none());
    }
}
