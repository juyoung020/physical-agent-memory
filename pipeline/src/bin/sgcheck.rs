//! 책상 동적 씬그래프 판정(`sgcheck <기억 폴더> [--scene <장면.txt>] [--moved x0,y0:x1,y1] [--from s] [--expect <기대 파일>]`): 기억 폴더의 사건 기록(events.jsonl)과
//! 끝 그래프(view.json graph)를 읽어
//! - 사건 줄거리(자리 흔들림 pos 는 뺌, 시각은 첫 사건부터 초)와 관계 바뀜 수(분당, 1 분 넘게 있던 물체마다 분당: 가운데 값 · 1 넘는 물체 수 · 가장 많은 셋)와 뒤집힘(두 물체가 그대로인 장면의 관계 바뀜: 새 물체 · 그래프에 처음 들어온 장면 · 지워짐 · 상태 바뀜 · 옮김과 같은 장면의 바뀜은 뺌, 물체마다 분당 가운데 · 가장 큰 값), 깜빡임(같은 관계가 10 초 안에 생겼다 없어지거나 그 반대),
//! - --scene: 끝 장면의 진짜 물체마다 5 cm 안 살아 있는 기억 물체와 그 받침 관계(on S0 이어야 함), 진짜 물체에 안 붙은 살아 있는 기억 물체(덤),
//! - --moved: 옛 자리(x0, y0 mm)에 있던 물체 id 가 쥠(held) → 옮김(moved) → 새 자리(x1, y1 mm)에 같은 id 로 살아 있나, 옛 자리 비움, 끝 관계
//!   를 JSON 한 줄로 낸다. --from: 이 시각(초, 첫 사건 기준) 뒤 사건만 옮김 판정에 씀.
//! - --expect: 기대 파일(한 줄에 하나, 자리는 m, 시각은 스트림 초)을 차례로 보고 줄마다 (기대, 얻은 시각, id, 맞음)을 낸다. 자리는 8 cm 안:
//!   `gone x y [after t]` 그 자리 물체가 carried/gone/forget 이 되고(t 뒤) 끝에 그 자리에 살아 있는 물체 없음 ·
//!   `held x y` 그 자리 물체가 held 가 됨 · `kept x y` 끝에 그 자리에 살아 있는 물체가 있고 그 id 에 moved 사건 없음(kept 끼리 id 가 다름) ·
//!   `rel x y <관계> x2 y2|desk` 끝 그래프에 두 자리 물체 사이 그 관계(next_to 는 양쪽 어느 쪽이든) ·
//!   `carry x0 y0 x1 y1` 집게가 옮긴 물체의 쥠 → held_by → 내려놓음 → moved 시각, 옛 next_to 가 쥔 뒤 · 새 next_to 가 내려놓은 뒤 몇 초(둘 다 2 초 안),
//!   새 자리에 같은 id 로 on S0, 그동안 안 옮긴 물체끼리 관계 바뀜 없음 · `moved x0 y0 x1 y1` 옛 자리 물체 id 가 새 자리에 살아 있음 · `no_moved` moved 사건이 하나도 없음
use serde_json::{json, Value};
use std::collections::HashMap;

/// 같은 자리로 보는 가로 거리(m)
const NEAR: f64 = 0.05;
/// 깜빡임으로 세는 되돌림 간격(초)
const FLICKER_S: f64 = 10.0;
/// --expect 의 같은 자리(m): pam-arm moved 판정표와 같음(머그처럼 10 cm 가까운 물체가 집게 옆으로 일부만 보여 가운데가 비켜도)
const EXPECT_NEAR: f64 = 0.08;

fn xy(v: &Value) -> Option<[f64; 2]> {
    Some([v.get(0)?.as_f64()?, v.get(1)?.as_f64()?])
}

fn dist(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

fn parse_pt(s: &str) -> [f64; 2] {
    let v: Vec<f64> = s.split(',').map(|x| x.trim().parse::<f64>().expect("x,y mm") / 1000.0).collect();
    [v[0], v[1]]
}

/// 장면 파일의 물체 자리(mesh <이름> x y … · cup/box/cyl x y …)
fn scene_objs(path: &str) -> Vec<(String, [f64; 2])> {
    let t = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    t.lines()
        .filter_map(|l| {
            let w: Vec<&str> = l.split_whitespace().collect();
            let f = |i: usize| w.get(i).and_then(|s| s.parse::<f64>().ok());
            match *w.first()? {
                "mesh" => Some((w.get(1)?.to_string(), [f(2)?, f(3)?])),
                "cup" | "box" | "cyl" => Some((w.last()?.to_string(), [f(1)?, f(2)?])),
                _ => None,
            }
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mem = args.first().unwrap_or_else(|| {
        eprintln!("sgcheck <기억 폴더> [--scene <장면.txt>] [--moved x0,y0:x1,y1] [--from s]");
        std::process::exit(2)
    });
    let opt = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let dir = std::path::Path::new(mem);
    let evs: Vec<Value> = std::fs::read_to_string(dir.join("events.jsonl")).unwrap_or_default().lines().filter_map(|l| serde_json::from_str(l).ok()).collect();
    let view: Value = serde_json::from_slice(&std::fs::read(dir.join("view.json")).unwrap_or_default()).unwrap_or(Value::Null);
    let t0 = evs.first().and_then(|e| e["t"].as_f64()).unwrap_or(0.0);
    let t_end = evs.last().and_then(|e| e["t"].as_f64()).unwrap_or(t0);
    let objs: HashMap<u64, &Value> = view["objects"].as_array().into_iter().flatten().filter_map(|o| Some((o["id"].as_u64()?, o))).collect();
    let name = |id: u64| objs.get(&id).and_then(|o| o["name"].as_str()).unwrap_or("?").to_string();
    let edges: Vec<(String, String, String)> = view["graph"]["edges"].as_array().into_iter().flatten()
        .filter_map(|e| Some((e[0].as_str()?.to_string(), e[1].as_str()?.to_string(), e[2].as_str()?.to_string())))
        .filter(|e| e.0.starts_with('O'))
        .collect();
    // 줄거리
    for e in &evs {
        let ev = e["ev"].as_str().unwrap_or("");
        if ev == "pos" {
            continue;
        }
        let id = e["id"].as_u64().unwrap_or(0);
        let p = |k: &str| xy(&e[k]).map(|p| format!("({:.0}, {:.0})", p[0] * 1000.0, p[1] * 1000.0)).unwrap_or_default();
        let what = match ev {
            "rel" => format!("{} {} {}", e["op"].as_str().unwrap_or(""), e["rel"].as_str().unwrap_or(""), e["to"].as_str().unwrap_or("")),
            "moved" => format!("moved by {} {} → {}", e["by"].as_str().unwrap_or("?"), p("from"), p("pos")),
            _ => format!("{ev} {}", p("pos")),
        };
        println!("{:8.2} s  O{id:<4} {:<14} {what}", e["t"].as_f64().unwrap_or(0.0) - t0, name(id));
    }
    let live = |o: &Value| !matches!(o["state"].as_str(), Some("gone") | Some("carried"));
    let n_rel = evs.iter().filter(|e| e["ev"] == "rel").count();
    // 관계 깜빡임: 물체마다 그 물체가 주어인 관계 바뀜 수 ÷ 그 물체가 기억에 있던 분(처음 사건 → 지워짐 또는 끝), 1 분 넘게 있던 물체만
    let mut life: HashMap<u64, (f64, f64, usize)> = HashMap::new();
    for e in &evs {
        let (Some(id), Some(t)) = (e["id"].as_u64(), e["t"].as_f64()) else { continue };
        let l = life.entry(id).or_insert((t, t_end, 0));
        if e["ev"] == "forget" {
            l.1 = t;
        }
        if e["ev"] == "rel" {
            l.2 += 1;
        }
    }
    // 깜빡임: 같은 관계(주어, 관계, 상대)가 FLICKER_S 안에 생겼다 없어지거나 없어졌다 다시 생김(새 물체가 들어와 생기는 관계 · 받침이 바뀌는 것은 아님)
    let mut last: HashMap<(u64, String, String), (f64, String)> = HashMap::new();
    let mut flick: HashMap<u64, usize> = HashMap::new();
    for e in evs.iter().filter(|e| e["ev"] == "rel") {
        let (Some(id), Some(t)) = (e["id"].as_u64(), e["t"].as_f64()) else { continue };
        let key = (id, e["rel"].as_str().unwrap_or("").to_string(), e["to"].as_str().unwrap_or("").to_string());
        let op = e["op"].as_str().unwrap_or("").to_string();
        if let Some((t0, op0)) = last.get(&key)
            && *op0 != op
            && t - t0 <= FLICKER_S
        {
            *flick.entry(id).or_insert(0) += 1;
        }
        last.insert(key, (t, op));
    }
    let n_flick: usize = flick.values().sum();
    // 뒤집힘: 같은 장면에 주어나 상대 물체가 생기거나(new) 그래프에 처음 들어오거나 지워지거나(forget) 상태가 바뀌거나 옮겨진(moved) 사건이 없는 관계 바뀜(두 물체가 그대로인데 관계만 바뀐 것)
    let key_t = |t: f64| (t * 1000.0).round() as i64;
    let mut map_ev: std::collections::HashSet<(u64, i64)> = Default::default();
    for e in evs.iter().filter(|e| e["ev"] != "rel" && e["ev"] != "pos") {
        if let (Some(id), Some(t)) = (e["id"].as_u64(), e["t"].as_f64()) {
            map_ev.insert((id, key_t(t)));
        }
    }
    // 물체가 그래프에 처음 들어온 장면(주어나 상대로 첫 관계): 새 물체는 시험을 마친 뒤 관계를 받음(dyngraph PROVE_S)
    let rel_to = |e: &Value| e["to"].as_str().and_then(|x| x.strip_prefix('O')).and_then(|x| x.parse::<u64>().ok());
    let mut entered: HashMap<u64, i64> = HashMap::new();
    for e in evs.iter().filter(|e| e["ev"] == "rel") {
        if let (Some(id), Some(t)) = (e["id"].as_u64(), e["t"].as_f64()) {
            entered.entry(id).or_insert(key_t(t));
            if let Some(to) = rel_to(e) {
                entered.entry(to).or_insert(key_t(t));
            }
        }
    }
    let settled = |id: u64, t: f64| !map_ev.contains(&(id, key_t(t))) && entered.get(&id) != Some(&key_t(t));
    let mut flips: HashMap<u64, usize> = HashMap::new();
    for e in evs.iter().filter(|e| e["ev"] == "rel") {
        let (Some(id), Some(t)) = (e["id"].as_u64(), e["t"].as_f64()) else { continue };
        let to = rel_to(e);
        if settled(id, t) && to.is_none_or(|to| settled(to, t)) {
            *flips.entry(id).or_insert(0) += 1;
        }
    }
    let mut per: Vec<(u64, f64)> = life.iter().filter(|(_, l)| l.1 - l.0 >= 60.0).map(|(id, l)| (*id, l.2 as f64 / ((l.1 - l.0) / 60.0))).collect();
    per.sort_by(|a, b| a.1.total_cmp(&b.1));
    let med = per.get(per.len() / 2).map(|x| (x.1 * 100.0).round() / 100.0);
    let worst: Vec<Value> = per.iter().rev().take(3).map(|x| json!([x.0, (x.1 * 100.0).round() / 100.0])).collect();
    let minutes = ((t_end - t0) / 60.0).max(1e-6);
    // 1 분 넘게 있던 물체마다 분당 뒤집힘(오름차순)
    let mut flip_rate: Vec<f64> = per.iter().map(|x| (flips.get(&x.0).copied().unwrap_or(0) as f64 / (life[&x.0].1 - life[&x.0].0).max(1.0) * 60.0 * 100.0).round() / 100.0).collect();
    flip_rate.sort_by(|a, b| a.total_cmp(b));
    let mut out = json!({"mem": mem, "seconds": t_end - t0, "events": evs.len(), "rel_changes": n_rel, "rel_changes_per_min": (n_rel as f64 / minutes * 10.0).round() / 10.0,
        "live_objects": objs.values().filter(|o| live(o)).count(), "rel_changes_per_object_min": {"objects": per.len(), "median": med, "over_1": per.iter().filter(|x| x.1 > 1.0).count(), "worst": worst},
        "rel_flips": {"count": flips.values().sum::<usize>(), "per_object_min_median": flip_rate.get(flip_rate.len() / 2), "per_object_min_max": flip_rate.last()},
        "rel_flicker": {"within_s": FLICKER_S, "count": n_flick, "per_object_min": per.iter().map(|x| (flick.get(&x.0).copied().unwrap_or(0) as f64 / (life[&x.0].1 - life[&x.0].0).max(1.0) * 60.0 * 100.0).round() / 100.0).fold(0.0, f64::max)}, "edges": edges.iter().map(|e| format!("{} {} {}", e.0, e.2, e.1)).collect::<Vec<_>>()});
    // 진짜 장면과 견줌
    if let Some(sc) = opt("--scene") {
        let truth = scene_objs(&sc);
        let mut used = vec![];
        let mut rows = vec![];
        let mut ok = 0;
        for (n, p) in &truth {
            let best = objs.values().filter(|o| live(o)).filter_map(|o| Some((o["id"].as_u64()?, dist(xy(&o["pos"])?, *p)))).filter(|x| x.1 < NEAR).min_by(|a, b| a.1.total_cmp(&b.1));
            let sup = best.and_then(|(id, _)| edges.iter().find(|e| e.0 == format!("O{id}") && (e.2 == "on" || e.2 == "in" || e.2 == "held_by")).map(|e| format!("{} {}", e.2, e.1)));
            if let Some((id, _)) = best {
                used.push(id);
            }
            ok += (sup.as_deref() == Some("on S0")) as usize;
            rows.push(json!({"truth": n, "id": best.map(|b| b.0), "support": sup}));
        }
        let extra: Vec<u64> = objs.values().filter(|o| live(o)).filter_map(|o| o["id"].as_u64()).filter(|id| !used.contains(id)).collect();
        out["scene"] = json!({"objects": rows, "found": used.len(), "truth": truth.len(), "on_desk_correct": ok, "extra_live": extra});
    }
    // 옮김 한 번
    if let Some(mv) = opt("--moved") {
        let (a, b) = mv.split_once(':').expect("x0,y0:x1,y1");
        let (p0, p1) = (parse_pt(a), parse_pt(b));
        let from = opt("--from").and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0) + t0;
        // 옮기기 전 옛 자리의 물체: 판정 시작 전까지의 사건으로 id 마다 마지막 자리
        let mut at: HashMap<u64, ([f64; 2], bool)> = HashMap::new();
        for e in evs.iter().filter(|e| e["t"].as_f64().unwrap_or(0.0) <= from) {
            let id = e["id"].as_u64().unwrap_or(0);
            match e["ev"].as_str().unwrap_or("") {
                "forget" => {
                    at.remove(&id);
                }
                "gone" | "carried" => {
                    if let Some(s) = at.get_mut(&id) {
                        s.1 = false;
                    }
                }
                "rel" => {}
                _ => {
                    if let Some(p) = xy(&e["pos"]) {
                        at.insert(id, (p, true));
                    }
                }
            }
        }
        let id0 = at.iter().filter(|(_, s)| s.1 && dist(s.0, p0) < NEAR).min_by(|x, y| dist(x.1.0, p0).total_cmp(&dist(y.1.0, p0))).map(|x| *x.0);
        let t_of = |id: u64, f: &dyn Fn(&Value) -> bool| evs.iter().find(|e| e["t"].as_f64().unwrap_or(0.0) > from && e["id"].as_u64() == Some(id) && f(e)).and_then(|e| e["t"].as_f64()).map(|t| ((t - t0) * 100.0).round() / 100.0);
        let res = id0.map(|id| {
            let o = objs.get(&id);
            let end = o.and_then(|o| xy(&o["pos"]));
            let old_live: Vec<u64> = objs.values().filter(|o| live(o)).filter(|o| xy(&o["pos"]).is_some_and(|p| dist(p, p0) < NEAR)).filter_map(|o| o["id"].as_u64()).collect();
            json!({"id": id, "name": name(id), "held_t": t_of(id, &|e| e["ev"] == "held"), "held_by_t": t_of(id, &|e| e["ev"] == "rel" && e["rel"] == "held_by" && e["op"] == "+"),
                "moved_t": t_of(id, &|e| e["ev"] == "moved"), "moved_ev": evs.iter().find(|e| e["t"].as_f64().unwrap_or(0.0) > from && e["id"].as_u64() == Some(id) && e["ev"] == "moved"),
                "on_desk_again_t": t_of(id, &|e| e["ev"] == "rel" && e["rel"] == "on" && e["op"] == "+"),
                "end_state": o.and_then(|o| o["state"].as_str()), "end_pos_mm": end.map(|p| [(p[0] * 1000.0).round(), (p[1] * 1000.0).round()]),
                "same_id_at_new_place": end.is_some_and(|p| dist(p, p1) < NEAR) && o.is_some_and(|o| live(o)), "end_error_mm": end.map(|p| (dist(p, p1) * 1000.0).round()),
                "old_place_live_objects": old_live, "end_relations": edges.iter().filter(|e| e.0 == format!("O{id}") || e.1 == format!("O{id}")).map(|e| format!("{} {} {}", e.0, e.2, e.1)).collect::<Vec<_>>()})
        });
        out["moved"] = res.unwrap_or_else(|| json!({"error": "no live object at the old place before the move", "before": at.iter().filter(|s| s.1.1).map(|(id, s)| json!([id, (s.0[0] * 1000.0).round(), (s.0[1] * 1000.0).round()])).collect::<Vec<_>>()}));
    }
    if let Some(f) = opt("--expect") {
        out["expect"] = expect(&f, &evs, &objs, &edges);
    }
    println!("{}", serde_json::to_string(&out).unwrap());
}

/// 기대 파일 판정(모듈 설명). 시각은 사건 기록의 t 그대로(시뮬 스트림 초)
fn expect(path: &str, evs: &[Value], objs: &HashMap<u64, &Value>, edges: &[(String, String, String)]) -> Value {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let live = |o: &Value| !matches!(o["state"].as_str(), Some("gone") | Some("carried"));
    let pos = |o: &Value| xy(&o["pos"]);
    // 끝에 그 자리 가까운 살아 있는 물체(가장 가까운 것) · 그 자리 둘레 살아 있는 물체 모두
    let live_at = |p: [f64; 2]| objs.values().filter(|o| live(o)).filter_map(|o| Some((o["id"].as_u64()?, dist(pos(o)?, p)))).filter(|x| x.1 < EXPECT_NEAR).min_by(|a, b| a.1.total_cmp(&b.1)).map(|x| x.0);
    let near_ids = |p: [f64; 2]| -> Vec<String> {
        objs.values().filter(|o| live(o)).filter(|o| pos(o).is_some_and(|q| dist(q, p) < EXPECT_NEAR)).filter_map(|o| o["id"].as_u64()).map(|id| format!("O{id}")).collect()
    };
    // 사건 기록으로 그 자리에 처음 생긴 물체 id
    let first_at = |p: [f64; 2]| evs.iter().find(|e| e["ev"] == "new" && xy(&e["pos"]).is_some_and(|q| dist(q, p) < EXPECT_NEAR)).and_then(|e| e["id"].as_u64());
    let t_of = |id: u64, ev: &[&str], after: f64| evs.iter().find(|e| e["id"].as_u64() == Some(id) && e["t"].as_f64().unwrap_or(0.0) >= after && ev.contains(&e["ev"].as_str().unwrap_or(""))).and_then(|e| e["t"].as_f64());
    let mut kept_ids = vec![];
    let mut rows = vec![];
    for l in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let w: Vec<&str> = l.split_whitespace().collect();
        let f = |i: usize| w.get(i).and_then(|v| v.parse::<f64>().ok()).unwrap_or(f64::NAN);
        let row = match w[0] {
            "gone" => {
                let p = [f(1), f(2)];
                let after = if w.get(3) == Some(&"after") { f(4) } else { f64::NEG_INFINITY };
                let id = first_at(p);
                let t = id.and_then(|id| t_of(id, &["carried", "gone", "forget"], after));
                let end = live_at(p);
                json!({"check": l, "id": id, "got_t": t, "live_at_end": end, "ok": t.is_some() && end.is_none()})
            }
            "held" => {
                let p = [f(1), f(2)];
                let id = first_at(p);
                let t = id.and_then(|id| t_of(id, &["held"], f64::NEG_INFINITY));
                json!({"check": l, "id": id, "got_t": t, "ok": t.is_some()})
            }
            "kept" => {
                let p = [f(1), f(2)];
                let id = live_at(p);
                let moved = id.is_some_and(|id| evs.iter().any(|e| e["id"].as_u64() == Some(id) && e["ev"] == "moved"));
                let dup = id.is_some_and(|id| kept_ids.contains(&id));
                if let Some(id) = id {
                    kept_ids.push(id);
                }
                json!({"check": l, "id": id, "ok": id.is_some() && !moved && !dup, "moved": moved, "same_id_as_another": dup})
            }
            "rel" => {
                // 그 자리 둘레 물체들 가운데 어느 짝이든 그 관계면 맞음(그릇과 그 속 물체처럼 같은 자리의 둘도)
                let a = near_ids([f(1), f(2)]);
                let b = if w.get(4) == Some(&"desk") { vec!["S0".to_string()] } else { near_ids([f(4), f(5)]) };
                let r = w.get(3).copied().unwrap_or("");
                // next_to 는 짝(작은 id 가 주어)이라 양쪽 어느 쪽이든
                let hit = edges.iter().find(|e| e.2 == r && e.0 != e.1 && ((a.contains(&e.0) && b.contains(&e.1)) || (r == "next_to" && b.contains(&e.0) && a.contains(&e.1))));
                let have: Vec<String> = edges.iter().filter(|e| a.contains(&e.0) && e.2 != "next_to").map(|e| format!("{} {} {}", e.0, e.2, e.1)).collect();
                json!({"check": l, "edge": hit.map(|e| format!("{} {} {}", e.0, e.2, e.1)), "ok": hit.is_some(), "relations_here": have})
            }
            "moved" => {
                let (p0, p1) = ([f(1), f(2)], [f(3), f(4)]);
                let id = first_at(p0);
                let t = id.and_then(|id| t_of(id, &["moved"], f64::NEG_INFINITY));
                let end = id.and_then(|id| objs.get(&id)).and_then(|o| pos(o));
                let ok = t.is_some() && end.is_some_and(|e| dist(e, p1) < EXPECT_NEAR) && live_at(p0).is_none();
                json!({"check": l, "id": id, "got_t": t, "end_mm": end.map(|e| [(e[0] * 1000.0).round(), (e[1] * 1000.0).round()]), "ok": ok})
            }
            "carry" => {
                // 옛 자리(x0, y0) 물체를 집게가 옮김: 쥠 → held_by → 내려놓음(held 뒤 첫 상태 바뀜) → 새 자리(x1, y1) 같은 id 로 on 받침,
                // 옛 next_to 는 쥔 뒤 몇 초에 없어졌나 · 새 next_to 는 내려놓은 뒤 몇 초에 생겼나, 그동안 안 옮긴 물체끼리의 관계 바뀜 수
                let (p0, p1) = ([f(1), f(2)], [f(3), f(4)]);
                let id = first_at(p0);
                let at = |id: u64, pred: &dyn Fn(&Value) -> bool, after: f64| evs.iter().find(|e| e["id"].as_u64() == Some(id) && e["t"].as_f64().unwrap_or(0.0) >= after && pred(e)).and_then(|e| e["t"].as_f64());
                let res = id.map(|id| {
                    let me = format!("O{id}");
                    let held = at(id, &|e| e["ev"] == "held", f64::NEG_INFINITY);
                    let held_by = held.and_then(|h| at(id, &|e| e["ev"] == "rel" && e["rel"] == "held_by" && e["op"] == "+", h - 1.0));
                    let down = held.and_then(|h| evs.iter().find(|e| e["id"].as_u64() == Some(id) && e["t"].as_f64().unwrap_or(0.0) > h && matches!(e["ev"].as_str(), Some("seen") | Some("gone") | Some("carried"))).and_then(|e| e["t"].as_f64()));
                    let moved = held.and_then(|h| at(id, &|e| e["ev"] == "moved", h));
                    let with = |e: &Value| e["ev"] == "rel" && e["rel"] == "next_to" && (e["id"].as_u64() == Some(id) || e["to"].as_str() == Some(me.as_str()));
                    let other = |e: &Value| if e["id"].as_u64() == Some(id) { e["to"].as_str().unwrap_or("").to_string() } else { format!("O{}", e["id"].as_u64().unwrap_or(0)) };
                    // 쥐기 전에 있던 이웃 → 없어진 시각(쥔 뒤)
                    let mut before: HashMap<String, bool> = HashMap::new();
                    for e in evs.iter().filter(|e| held.is_some_and(|h| e["t"].as_f64().unwrap_or(0.0) < h) && with(e)) {
                        before.insert(other(e), e["op"] == "+");
                    }
                    let lost: Vec<Value> = before.iter().filter(|x| *x.1).map(|(o, _)| {
                        let t = evs.iter().find(|e| e["t"].as_f64().unwrap_or(0.0) >= held.unwrap() && with(e) && e["op"] == "-" && other(e) == *o).and_then(|e| e["t"].as_f64());
                        json!({"with": o, "after_held_s": t.map(|t| ((t - held.unwrap()) * 100.0).round() / 100.0)})
                    }).collect();
                    let gained: Vec<Value> = down.map(|d| evs.iter().filter(|e| e["t"].as_f64().unwrap_or(0.0) >= d && with(e) && e["op"] == "+").map(|e| json!({"with": other(e), "after_down_s": ((e["t"].as_f64().unwrap() - d) * 100.0).round() / 100.0})).collect()).unwrap_or_default();
                    // 쥔 때부터 내려놓고 10 초까지, 옮긴 물체가 끼지 않은 관계 바뀜
                    let win = held.map(|h| (h, down.unwrap_or(h) + 10.0));
                    let untouched: Vec<String> = win.map(|(a, b)| evs.iter().filter(|e| e["ev"] == "rel" && (a..=b).contains(&e["t"].as_f64().unwrap_or(0.0)) && e["id"].as_u64() != Some(id) && e["to"].as_str() != Some(me.as_str())).map(|e| format!("{:.2} O{} {} {} {}", e["t"].as_f64().unwrap_or(0.0), e["id"], e["op"].as_str().unwrap_or(""), e["rel"].as_str().unwrap_or(""), e["to"].as_str().unwrap_or(""))).collect()).unwrap_or_default();
                    let end = objs.get(&id).and_then(|o| pos(o));
                    let on_desk = edges.iter().any(|e| e.0 == me && e.2 == "on" && e.1 == "S0");
                    let same_id = end.is_some_and(|e| dist(e, p1) < EXPECT_NEAR) && objs.get(&id).is_some_and(|o| live(o));
                    let lost_ok = lost.iter().all(|x| x["after_held_s"].as_f64().is_some_and(|t| t <= 2.0));
                    let gained_ok = !gained.is_empty() && gained.iter().any(|x| x["after_down_s"].as_f64().is_some_and(|t| t <= 2.0));
                    let ok = held_by.is_some() && moved.is_some() && same_id && on_desk && lost_ok && gained_ok && untouched.is_empty();
                    json!({"id": id, "held_t": held, "held_by_after_held_s": held_by.zip(held).map(|(a, b)| ((a - b) * 100.0).round() / 100.0),
                        "down_t": down, "moved_after_down_s": moved.zip(down).map(|(a, b)| ((a - b) * 100.0).round() / 100.0), "same_id_at_new_place": same_id, "on_desk": on_desk,
                        "old_next_to_lost": lost, "new_next_to": gained, "untouched_rel_changes": untouched, "ok": ok})
                });
                let mut r = res.unwrap_or(json!({"id": null, "ok": false}));
                r["check"] = json!(l);
                r
            }
            "no_moved" => {
                let n = evs.iter().filter(|e| e["ev"] == "moved").count();
                json!({"check": l, "moved_events": n, "ok": n == 0})
            }
            _ => json!({"check": l, "error": "unknown"}),
        };
        rows.push(row);
    }
    let ok = rows.iter().filter(|r| r["ok"] == true).count();
    json!({"passed": ok, "total": rows.len(), "rows": rows})
}
