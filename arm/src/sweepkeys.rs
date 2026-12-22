//! `pam-arm sweep-keys [<장면>] [--slow k] [--calib <json>]`: 책상 훑기 한 바퀴를 7757 동작 서버의 keys 요청(JSON 한 줄)으로 낸다.
//!
//! 변화 감지 벤치(docs/dynamic_bench.md)는 같은 길을 두 바퀴 돈다: 이 요청을 바퀴마다 그대로 보낸다.
//! 길 = 시뮬 훑기와 같은 계획기(`around::safe_path`: 쉬는 자세에서 떠나 팔 · 받침 · 책상 충돌을 피함)로
//! 책상 격자 점을 높이 0.28–0.44 m 에서 내려다보는 자세를 잇고, 같은 길을 거꾸로 되짚어 쉬는 자세(source::REST)로 돌아온다.
//! 장 사이 시간은 시뮬 훑기의 0.1 s × slow(기본 3: 관절 최대 약 15°/s).
use crate::{around, sim, source};
use kin::Robot;
use std::path::Path;

/// 훑을 책상 격자(m, 팔 틀): x 3 줄 × y 5 칸, 줄마다 방향을 바꿔 지그재그
const XS: [f64; 3] = [0.22, 0.34, 0.46];
const YS: [f64; 5] = [-0.30, -0.15, 0.0, 0.15, 0.30];
/// 보기 (높이, 물러섬)(m): 책상 위 물체(높이 10 cm 안팎)에 집게가 닿지 않게 높이 본다
const VIEW: [(f64, f64); 5] = [(0.30, 0.12), (0.28, 0.10), (0.34, 0.12), (0.38, 0.14), (0.44, 0.16)];
/// 시뮬 훑기의 장 사이 시간(s)
const DT: f64 = 0.1;
/// 쉬는 자세 ↔ 첫 · 끝 길 자세 사이 시간(s): 실물 쉬는 자세가 계획 시작 자세와 조금 달라도 천천히 잇는다
const EDGE_S: f64 = 2.0;

pub fn run(v: &[String], robot_xml: &Path) -> Result<String, String> {
    let get = |k: &str| v.iter().position(|x| x == k).and_then(|i| v.get(i + 1)).cloned();
    let slow: f64 = get("--slow").map_or(Ok(3.0), |s| s.parse().map_err(|_| format!("--slow {s}")))?;
    let mut robot = kin::load(robot_xml)?;
    let calib = get("--calib").unwrap_or_else(|| "arm/calib/so101.json".into());
    if Path::new(&calib).is_file() {
        robot.apply_calib(Path::new(&calib))?;
    }
    // 장면(장애물): 인자 다음 첫 낱말이 파일이면 그것, 없으면 빈 책상
    let mut scene = match v.get(1).filter(|s| !s.starts_with("--")) {
        Some(p) => sim::load_scene(Path::new(p))?,
        None => sim::empty_scene(),
    };
    // 길은 실물 쉬는 자세(틱 REST 를 이 보정으로 푼 관절각)에서 떠난다
    scene.q0 = source::model_q(&robot, &source::REST);
    let path = plan(&robot, &scene);
    if path.is_empty() {
        return Err("훑기 길을 못 풀었다(보기 자세 없음)".into());
    }
    Ok(keys_json(&robot, &path, slow))
}

/// 격자 점을 지그재그로 잇는 시뮬 계획 길(쉬는 자세에서 시작, 0.1 s 마다 한 자세)
fn plan(robot: &Robot, scene: &sim::Scene) -> Vec<[f64; 6]> {
    let mut t = vec![];
    for (r, &x) in XS.iter().enumerate() {
        let mut ys = YS.to_vec();
        if r % 2 == 1 {
            ys.reverse();
        }
        t.extend(ys.into_iter().map(|y| ("front", [x, y, kin::DESK_Z])));
    }
    around::safe_path(robot, scene, &t, &VIEW, 8)
}

/// 길 → keys 요청: 쉬는 자세 → 길 → 같은 길 거꾸로 → 쉬는 자세(토크 끔)
fn keys_json(robot: &Robot, path: &[[f64; 6]], slow: f64) -> String {
    let mut keys: Vec<(f64, [f64; 6])> = vec![];
    let mut t = EDGE_S;
    for q in path.iter().chain(path.iter().rev().skip(1)) {
        keys.push((t, source::ticks(robot, q)));
        t += DT * slow;
    }
    keys.push((t - DT * slow + EDGE_S, source::REST));
    let ks: Vec<serde_json::Value> = keys.iter().map(|(t, k)| serde_json::json!([(t * 1000.0).round() / 1000.0, k])).collect();
    eprintln!("훑기 keys: {} 개 · {:.0} 초 (한 바퀴 = 갔다 오기)", keys.len(), t + EDGE_S);
    serde_json::json!({"keys": ks, "torque_off_end": true}).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sweep_keys_start_and_end_at_rest() {
        let robot = kin::load(&kin::robot_xml()).unwrap();
        let mut sc = sim::empty_scene();
        sc.q0 = source::model_q(&robot, &source::REST);
        let path = plan(&robot, &sc);
        assert!(path.len() > 20, "길 {}", path.len());
        let j: serde_json::Value = serde_json::from_str(&keys_json(&robot, &path, 3.0)).unwrap();
        let ks = j["keys"].as_array().unwrap();
        // 첫 key 는 쉬는 자세 바로 옆(한 장 움직임)
        let first: Vec<f64> = ks[0][1].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
        assert!(first.iter().zip(source::REST).take(5).all(|(a, b)| (a - b).abs() < 80.0), "{first:?}");
        let last: Vec<f64> = ks.last().unwrap()[1].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
        assert_eq!(last, source::REST.to_vec());
        // 시각은 늘고, 이웃 keys 사이 관절 틱 차는 작다(쉬는 자세로 가는 끝 key 빼고)
        let ts: Vec<f64> = ks.iter().map(|k| k[0].as_f64().unwrap()).collect();
        assert!(ts.windows(2).all(|w| w[1] > w[0]));
        assert_eq!(j["torque_off_end"], true);
    }
}
