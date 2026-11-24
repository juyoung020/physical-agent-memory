//! 글 질의 → 후보 자리 순위. 원본 sgview `search.rs` 의 점수(이름 일치 · 생김새 일치)로 물체를 고르고,
//! 물체마다 자리 후보(마지막으로 본 곳 · 가려짐 추정 · 자주 있던 곳)를 확률과 함께 낸다.
//!
//!   p_name  질의가 그 물체 이름을 뜻함(글 벡터끼리, "지우개" → eraser). 글자가 겹치면 1
//!   p_look  질의가 그 물체 사진을 이름 표의 어떤 이름보다 잘 설명함(softmax)
//!   match   1 − (1 − p_name)(1 − p_look)
//!   place   마지막 자리: 지금 확신도(옮겨짐이면 0), 자주 있던 곳: (1 − 확신도) · 머문 몫
//!   score   match · place

use crate::{Memory, State};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::Arc;

const NAME_GAP_LO: f32 = 0.06;
const NAME_GAP_HI: f32 = 0.10;
const NAME_FALLOFF: f32 = 0.035;
pub const NULLS: [&str; 5] = ["a photo", "an image", "a blurry photo", "nothing", "background"];
const SCALE: f32 = 100.0; // PE-Core 로짓 배율

/// 같은 물건을 부르는 말 묶음(vocab/synonyms.txt): 질의 낱말과 기억 이름이 같은 묶음이면 이름이 맞은 것으로(조금 낮게)
static SYNONYMS: std::sync::RwLock<Vec<Vec<String>>> = std::sync::RwLock::new(Vec::new());
pub fn load_synonyms(path: &std::path::Path) -> usize {
    let g: Vec<Vec<String>> = std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| l.split(',').map(|w| w.trim().to_lowercase()).filter(|w| !w.is_empty()).collect())
        .collect();
    let n = g.len();
    *SYNONYMS.write().unwrap() = g;
    n
}
/// 이름별 전형 크기(vocab/sizes.txt, m): 크기가 크게 다른 물체는 그 이름으로 찾을 때 뒤로
static SIZES: std::sync::RwLock<Vec<(String, f64, f64)>> = std::sync::RwLock::new(Vec::new());
pub fn load_sizes(path: &std::path::Path) -> usize {
    let v: Vec<(String, f64, f64)> = std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter(|l| !l.trim_start().starts_with('#'))
        .filter_map(|l| {
            let (n, d) = l.split_once(':')?;
            let (a, b) = d.split_once('x')?;
            Some((n.trim().to_lowercase(), a.trim().parse::<f64>().ok()? / 1e3, b.trim().parse::<f64>().ok()? / 1e3))
        })
        .collect();
    let n = v.len();
    *SIZES.write().unwrap() = v;
    n
}
/// 물체 크기가 이름의 전형 크기와 맞는 정도: 긴 변 · 짧은 변 비가 1.8 배 안이면 1, 넘으면 0.3
pub fn size_fit(name: &str, size: &[f64; 3]) -> f32 {
    let g = SIZES.read().unwrap();
    let Some((_, l, w)) = g.iter().find(|(n, _, _)| n == name) else { return 1.0 };
    let r = |a: f64, b: f64| (a.max(1e-3) / b.max(1e-3)).max(b.max(1e-3) / a.max(1e-3));
    if r(size[0], *l) > 1.8 || r(size[1], *w) > 1.8 { 0.3 } else { 1.0 }
}
/// 두 낱말이 같은 물건을 부르나(같거나 vocab/synonyms.txt 의 한 묶음)
pub fn same_word(a: &str, b: &str) -> bool {
    a == b || synonym(a, b)
}
fn synonym(a: &str, b: &str) -> bool {
    SYNONYMS.read().unwrap().iter().any(|g| g.iter().any(|w| w == a) && g.iter().any(|w| w == b))
}
/// 최근에 본 것을 조금 앞세움(같은 이름 · 닮은 물체 사이): 10 분 지나면 0.7 배까지
fn recency(age_s: f64) -> f64 {
    0.7 + 0.3 * (-age_s.max(0.0) / 600.0).exp()
}

pub type Encode<'a> = &'a dyn Fn(&str) -> Option<Arc<Vec<f32>>>;

fn lse(v: &[f32]) -> f32 {
    let m = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    if m == f32::NEG_INFINITY { m } else { m + v.iter().map(|x| (x - m).exp()).sum::<f32>().ln() }
}

/// 질의와 각 물체의 일치(p_name, p_look). vocab = 이름 표(이름, 글 벡터)
pub fn match_objects(m: &Memory, q: &str, enc: Encode, vocab: &[(String, Arc<Vec<f32>>)]) -> Vec<(u32, f32, f32, f32)> {
    let ql = q.trim().to_lowercase();
    if ql.is_empty() {
        return vec![];
    }
    let tq = enc(&ql);
    let mut voc: Vec<(String, Arc<Vec<f32>>)> = vocab.to_vec();
    for o in &m.objects {
        for n in [Some(o.name.to_lowercase()), o.label.as_ref().map(|l| l.to_lowercase())].into_iter().flatten() {
            if !n.is_empty() && !voc.iter().any(|(x, _)| *x == n) {
                if let Some(v) = enc(&n) {
                    voc.push((n, v));
                }
            }
        }
    }
    let nulls: Vec<Arc<Vec<f32>>> = if tq.is_some() { NULLS.iter().filter_map(|n| enc(n)).collect() } else { vec![] };
    let (p_names, alike): (HashMap<String, f32>, std::collections::HashSet<String>) = match &tq {
        Some(t) => {
            let c: Vec<f32> = voc.iter().map(|(_, v)| crate::cos(t, v)).collect();
            let mut sorted = c.clone();
            sorted.sort_by(|a, b| b.total_cmp(a));
            let (best, median) = (sorted.first().copied().unwrap_or(0.0), sorted.get(sorted.len() / 2).copied().unwrap_or(0.0));
            let conf = ((best - median - NAME_GAP_LO) / (NAME_GAP_HI - NAME_GAP_LO)).clamp(0.0, 1.0);
            let near = voc.iter().zip(&c).map(|((n, _), x)| (n.clone(), conf * ((x - best) / NAME_FALLOFF).exp())).collect();
            let alike = voc
                .iter()
                .zip(&c)
                .filter(|(_, x)| *x - median >= NAME_GAP_LO && ((*x - best) / NAME_FALLOFF).exp() >= 0.2)
                .map(|((n, _), _)| n.clone())
                .collect();
            (near, alike)
        }
        None => (HashMap::new(), Default::default()),
    };
    let same = |n: &str| n == ql || alike.contains(n);
    let mut out = vec![];
    for o in m.objects.iter().filter(|o| o.confirmed) {
        let mut p_name: f32 = 0.0;
        for n in [Some(o.name.to_lowercase()), o.label.as_ref().map(|l| l.to_lowercase())].into_iter().flatten() {
            if n.is_empty() {
                continue;
            }
            let exact = n.contains(&ql) || ql.contains(n.as_str());
            // 이름이 글자로 맞아도 1 로 두지 않음: 같은 이름 물체가 여럿이면 투표 몫 · 사진 일치(p_look)로 가름
            let p = if exact {
                0.6 + 0.3 * o.name_p.clamp(0.0, 1.0)
            } else if synonym(&n, &ql) {
                0.5 + 0.3 * o.name_p.clamp(0.0, 1.0)
            } else {
                p_names.get(&n).copied().unwrap_or(0.0)
            };
            p_name = p_name.max(p * size_fit(&n, &o.size));
        }
        let p_look = match &tq {
            Some(t) if !o.emb.is_empty() => {
                // 대표 사진 중 질의에 가장 맞는 것
                let mut best: f32 = 0.0;
                for e in std::iter::once(&o.emb).chain(o.exemplars.iter()) {
                    let lq = SCALE * crate::cos(t, e);
                    let mut ls = vec![lq];
                    ls.extend(voc.iter().filter(|(n, _)| !same(n)).map(|(_, v)| SCALE * crate::cos(v, e)));
                    ls.extend(nulls.iter().map(|v| SCALE * crate::cos(v, e)));
                    best = best.max((lq - lse(&ls)).exp());
                }
                best
            }
            _ => 0.0,
        };
        let s = 1.0 - (1.0 - p_name) * (1.0 - p_look);
        out.push((o.id, s, p_name, p_look));
    }
    out.sort_by(|a, b| b.1.total_cmp(&a.1));
    out
}

/// /api/query 답: {"q", "t", "frame", "candidates": [...]} 점수 큰 순
/// `full` = 거짓이면 최소 필드만(LLM 토큰 절약): id · name · x y z · yaw · size · grip(폭, 닫는 yaw) · conf · reason · age_s · score · view(틱)
pub fn query(m: &Memory, q: &str, t: f64, enc: Encode, vocab: &[(String, Arc<Vec<f32>>)], k: usize, min_match: f32, full: bool) -> Value {
    let r3 = |x: f64| (x * 1000.0).round() / 1000.0;
    let mut cands: Vec<(f64, Value)> = vec![];
    for (id, ms, pn, pl) in match_objects(m, q, enc, vocab) {
        if ms < min_match {
            continue;
        }
        let o = m.objects.iter().find(|o| o.id == id).unwrap();
        let c = o.conf_now(t, &m.p) as f64 * recency(t - o.last_seen);
        let mut places: Vec<(f64, &str, [f64; 2], f64)> = vec![];
        // 방금(2 분 안) 본 물체는 그 자리가 지금 자리: 상태(옮겨짐 등)와 상관없이 마지막 본 자리 하나만, 자주 있던 곳은 내지 않음
        // (실팔: 옮긴 뒤 바로 위에서 다시 봤는데 '옮겨짐' 상태라 옛 자주 있던 곳이 1 위로 나와 빈손이 반복됨)
        let recent = t - o.last_seen < 120.0;
        if recent {
            places.push((c.max(0.5), "last_seen", [o.pos[0], o.pos[1]], o.yaw));
        } else {
            match o.state {
                State::Seen | State::Held => places.push((c, "last_seen", [o.pos[0], o.pos[1]], o.yaw)),
                State::Occluded => places.push((c, "possibly_occluded", [o.pos[0], o.pos[1]], o.yaw)),
                State::Moved => {}
            }
            let rest = if o.state == State::Moved { 1.0 } else { 1.0 - c };
            // 마지막으로 본 자리가 자주 있던 곳들의 마지막 방문보다 새로우면(옮긴 뒤 새 자리에서 봤음) 그 자리가 지금 자리
            let habits = o.habits();
            let newer = habits.iter().all(|h| o.last_seen >= h.last + 1.0 || ((h.x - o.pos[0]).powi(2) + (h.y - o.pos[1]).powi(2)).sqrt() < 0.04);
            if o.state == State::Moved && newer {
                places.push((c.max(0.3), "last_seen", [o.pos[0], o.pos[1]], o.yaw));
            }
            // 자주 있던 곳은 그 물체가 옮겨졌거나 가려졌을 때만, 그 물체의 마지막 관측 기준으로 하루마다 감쇠
            let use_habits = matches!(o.state, State::Moved | State::Occluded);
            for h in habits.into_iter().filter(|_| use_habits) {
                let same_place = ((h.x - o.pos[0]).powi(2) + (h.y - o.pos[1]).powi(2)).sqrt() < 0.04 && (o.state != State::Moved || newer);
                // 마지막 관측보다 오래된 자주 있던 곳은 약하게
                let w = (-(o.last_seen - h.last).max(0.0) / 86400.0).exp() * if newer { 0.3 } else { 1.0 };
                if !same_place && h.share >= 0.05 {
                    places.push((rest * h.share * w, "habitual", [h.x, h.y], o.yaw));
                }
            }
            if o.state == State::Moved && !newer {
                // 옮겨짐(꺼질 때 쥐고 있던 것 포함): 마지막 자리도 후보로(확신도 절반)
                places.push(((0.5 * c).max(0.05), "last_seen_moved", [o.pos[0], o.pos[1]], o.yaw));
            }
        }
        for (pp, why, xy, yaw) in places {
            let at = [xy[0], xy[1], o.pos[2]];
            let mut g = crate::store::grasp(o);
            g["center"] = json!([r3(xy[0]) , r3(xy[1]), g["center"][2]]);
            if !full {
                let vp = m.view_pose(o, at);
                cands.push((
                    ms as f64 * pp,
                    json!({"id": o.id, "name": o.display_name(), "name_match": pn >= 0.5, "x": r3(xy[0]), "y": r3(xy[1]), "z": r3(o.pos[2]), "yaw": r3(yaw),
                        "size": [r3(o.size[0]), r3(o.size[1]), r3(o.size[2])],
                        "grip": {"width": g["width_m"], "closing_yaw": g["closing_yaw"]},
                        "conf": r3(c), "reason": why, "age_s": (t - o.last_seen).round(), "score": r3(ms as f64 * pp),
                        "view": vp.map(|v| v.ticks)}),
                ));
                continue;
            }
            cands.push((
                ms as f64 * pp,
                json!({
                    "id": o.id, "name": o.display_name(), "vocab_name": o.name, "state": o.state,
                    "x": r3(xy[0]), "y": r3(xy[1]), "z": r3(o.pos[2]), "yaw": r3(yaw),
                    "size": [r3(o.size[0]), r3(o.size[1]), r3(o.size[2])],
                    "confidence": r3(c), "place_prob": r3(pp), "match": r3(ms as f64), "p_name": r3(pn as f64), "p_look": r3(pl as f64),
                    "score": r3(ms as f64 * pp),
                    "last_seen": o.last_seen, "age_s": r3(t - o.last_seen),
                    "reason": why,
                    "grasp": g,
                    "view_pose": m.view_pose(o, at),
                }),
            ));
        }
    }
    cands.retain(|c| c.0 >= 0.01);
    cands.sort_by(|a, b| b.0.total_cmp(&a.0));
    cands.truncate(k);
    // 이름이 기억에 없음(이름으로 맞은 후보가 없고 생김새로만): 확인 보기에 시간을 쓰지 말고 바로 둘러보기
    let name_known = cands.iter().any(|c| c.1["name_match"].as_bool().unwrap_or(false) || c.1["p_name"].as_f64().is_some_and(|p| p >= 0.5));
    let none = cands.is_empty();
    let mut r = json!({"q": q, "t": t, "frame": crate::store::FRAME_NOTE, "candidates": cands.into_iter().map(|c| c.1).collect::<Vec<_>>()});
    r["name_known"] = json!(name_known);
    if !none && !name_known {
        r["hint"] = json!("name not in memory: candidates match by look only; survey the desk first");
    }
    if none {
        // 기억에 없음: 이 낱말을 검출 프롬프트에 더했으니(서버) 둘러보고, 찾으면 /api/label 로 이름을 붙일 수 있음
        r["none"] = json!(true);
        r["hint"] = json!("not in memory: the word was added to the detector prompts; survey the desk, then /api/label?id=&name= to name an object");
    }
    r
}
