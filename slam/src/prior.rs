//! PAM: 장면 시각별 외부 자세 사전(팔 FK). 위치 추적이 앞 장면 → 이 장면의 FK 상대 움직임을 예측 시작점으로 쓰고,
//! 광류 · 다시 잡기 · 깊이 ICP 가 모두 실패하면 놓치는 대신 FK 상대 움직임으로 이어 간다(지도 노드 · 루프 클로저는 원본 그대로).
use crate::register::Tf;
use std::collections::BTreeMap;
use std::sync::Mutex;

static PRIOR: Mutex<BTreeMap<u64, Tf>> = Mutex::new(BTreeMap::new());

fn key(t: f64) -> u64 {
    (t * 1e6).round() as u64
}

/// 시각 t 장면의 몸체 자세(아무 고정 세계, 몸체 축 x 앞 · y 왼쪽 · z 위)
pub fn set(t: f64, body: Tf) {
    let mut m = PRIOR.lock().unwrap();
    m.insert(key(t), body);
    while m.len() > 4096 {
        let k = *m.keys().next().unwrap();
        m.remove(&k);
    }
}

/// 앞 장면(t0) → 이 장면(t1) 몸체 상대 움직임(둘 다 있으면)
pub fn rel(t0: f64, t1: f64) -> Option<Tf> {
    let m = PRIOR.lock().unwrap();
    let (a, b) = (m.get(&key(t0))?, m.get(&key(t1))?);
    Some(a.inverse().mul(b))
}

static NODE: Mutex<BTreeMap<i32, u64>> = Mutex::new(BTreeMap::new());

/// 지도 노드 id ↔ 장면 시각(노드를 만들 때)
pub fn node(id: i32, t: f64) {
    NODE.lock().unwrap().insert(id, key(t));
}

/// 그래프 최적화에 더할 FK 사전 링크: 뿌리 → 노드마다 FK 상대 자세(σ 1 cm · 1.5°). 사전이 없으면 빈 목록
pub fn graph_links(root: i32, ids: &[i32]) -> Vec<(i32, i32, Tf, [f64; 36])> {
    let nm = NODE.lock().unwrap();
    let pm = PRIOR.lock().unwrap();
    let Some(r) = nm.get(&root).and_then(|k| pm.get(k)) else { return vec![] };
    let st: f64 = std::env::var("PAM_SLAM_PRIOR_MM").ok().and_then(|s| s.parse::<f64>().ok()).unwrap_or(3.0) / 1000.0;
    let sr: f64 = std::env::var("PAM_SLAM_PRIOR_DEG").ok().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.5).to_radians();
    let mut inf = [0f64; 36];
    for k in 0..3 {
        inf[k * 7] = 1.0 / (st * st);
        inf[(k + 3) * 7] = 1.0 / (sr * sr);
    }
    ids.iter()
        .filter(|&&id| id != root)
        .filter_map(|&id| nm.get(&id).and_then(|k| pm.get(k)).map(|p| (root, id, r.inverse().mul(p), inf)))
        .collect()
}

/// FK 사전을 받고 있는지
pub fn active() -> bool {
    !PRIOR.lock().unwrap().is_empty()
}
