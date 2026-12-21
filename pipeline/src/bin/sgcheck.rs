//! 책상 동적 씬그래프 판정(`sgcheck <기억 폴더> [--scene <장면.txt>] [--moved x0,y0:x1,y1] [--from s]`): 기억 폴더의 사건 기록(events.jsonl)과
//! 끝 그래프(view.json graph)를 읽어
//! - 사건 줄거리(자리 흔들림 pos 는 뺌, 시각은 첫 사건부터 초)와 관계 바뀜 수(분당),
//! - --scene: 끝 장면의 진짜 물체마다 5 cm 안 살아 있는 기억 물체와 그 받침 관계(on S0 이어야 함), 진짜 물체에 안 붙은 살아 있는 기억 물체(덤),
//! - --moved: 옛 자리(x0, y0 mm)에 있던 물체 id 가 쥠(held) → 옮김(moved) → 새 자리(x1, y1 mm)에 같은 id 로 살아 있나, 옛 자리 비움, 끝 관계
//!   를 JSON 한 줄로 낸다. --from: 이 시각(초, 첫 사건 기준) 뒤 사건만 옮김 판정에 씀.
use serde_json::{json, Value};
use std::collections::HashMap;

/// 같은 자리로 보는 가로 거리(m)
const NEAR: f64 = 0.05;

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
    let minutes = ((t_end - t0) / 60.0).max(1e-6);
    let mut out = json!({"mem": mem, "seconds": t_end - t0, "events": evs.len(), "rel_changes": n_rel, "rel_changes_per_min": (n_rel as f64 / minutes * 10.0).round() / 10.0,
        "live_objects": objs.values().filter(|o| live(o)).count(), "edges": edges.iter().map(|e| format!("{} {} {}", e.0, e.2, e.1)).collect::<Vec<_>>()});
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
    println!("{}", serde_json::to_string(&out).unwrap());
}
