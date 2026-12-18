//! `pam-arm scan <A> --then <B>` 의 판정표: 장면 A 로 쌓은 기억이 바뀐 장면 B 를 다시 본 뒤 맞게 바뀌었나.
//! A 물체마다 B 에서 그대로(같은 이름 · 2 cm 안) · 옮김(같은 이름 · 다른 자리) · 빠짐(이름 없음), B 에만 있으면 새로 놓임.
//! 기억(view.json)의 살아 있는 물체를 B 의 진짜 물체와 가로 8 cm 안에서 짝짓고(check 와 같은 규칙), 남은 살아 있는 물체 · 사라짐(gone) 물체로
//! 옛 자리를 판정한다. 옛 자리를 B 훑기에서 가리지 않고 본 장 수(`phases.json`)가 MIN_VIEW 이상이면 지워야 하고, 아니면 남겨야 한다.
use crate::sim;
use serde_json::{json, Value};
use std::path::Path;

const MATCH_M: f64 = 0.08;
/// 같은 자리로 보는 거리(m)
const SAME_M: f64 = 0.02;
/// 옛 자리를 이만큼 이상 본 장면이 있어야 "다시 봄"(기억이 빈 자리를 세는 장 수 ABSENT_NEED 와 같음: 세 번 비어 보이면 지움)
const MIN_VIEW: u64 = 3;

struct MemObj {
    id: u64,
    name: String,
    p: [f64; 2],
    live: bool,
    /// 옮겨짐 잇기로 이어진 옛 자리(x, y)
    moved_from: Option<[f64; 2]>,
}

fn near(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

pub fn run(scene_a: &Path, scene_b: &Path, mem: &Path, phases: &Value) -> Result<Value, String> {
    let (a, b) = (sim::load_scene(scene_a)?, sim::load_scene(scene_b)?);
    let vp = mem.join("view.json");
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&vp).map_err(|e| format!("{}: {e}", vp.display()))?).map_err(|e| e.to_string())?;
    let objs: Vec<MemObj> = v["objects"]
        .as_array()
        .ok_or("view.json 에 objects 없음")?
        .iter()
        .filter_map(|o| {
            let p = o["pos"].as_array()?;
            Some(MemObj {
                id: o["id"].as_u64()?,
                name: o["name"].as_str().unwrap_or("").into(),
                p: [p[0].as_f64()?, p[1].as_f64()?],
                live: !matches!(o["state"].as_str(), Some("gone" | "carried")),
                moved_from: o["moved_from"]["pos"].as_array().and_then(|p| Some([p.first()?.as_f64()?, p.get(1)?.as_f64()?])),
            })
        })
        .collect();
    // B 진짜 ↔ 살아 있는 기억 짝짓기(가까운 쌍부터, 한 번씩)
    let mut pairs = vec![];
    for (i, t) in b.objs.iter().enumerate() {
        for (j, o) in objs.iter().enumerate().filter(|(_, o)| o.live) {
            let d = near([t.center[0], t.center[1]], o.p);
            if d < MATCH_M {
                pairs.push((d, i, j));
            }
        }
    }
    pairs.sort_by(|x, y| x.0.total_cmp(&y.0));
    let (mut tb, mut used) = (vec![None; b.objs.len()], vec![false; objs.len()]);
    for (_, i, j) in pairs {
        if tb[i].is_none() && !used[j] {
            tb[i] = Some(j);
            used[j] = true;
        }
    }
    let viewed = |idx: usize| phases["phases"][1]["viewed"][idx]["frames"].as_u64().unwrap_or(0);
    let na = a.objs.len();
    let mut rows = vec![];
    let (mut pass, mut fail) = (0, 0);
    let mut verdict = |ok: Option<bool>| match ok {
        Some(true) => {
            pass += 1;
            "pass"
        }
        Some(false) => {
            fail += 1;
            "FAIL"
        }
        None => "n/a",
    };
    // 지금 자리(B 진짜)에 살아 있는 물체가 있나: 없을 때 사라짐 물체가 있으면 잘못 지움
    let present = |i: usize| -> (&'static str, Option<bool>, Option<u64>) {
        let c = [b.objs[i].center[0], b.objs[i].center[1]];
        match tb[i] {
            Some(j) => ("live", Some(true), Some(objs[j].id)),
            None if objs.iter().any(|o| !o.live && near(c, o.p) < MATCH_M) => ("deleted", Some(false), None),
            None => ("never_found", None, None),
        }
    };
    // 빈 옛 자리: 짝 없는 살아 있는 물체가 남았나(낡음) · 사라짐 물체가 있거나 옛 자리를 든 물체(같은 id 로 이어 옮김)가 있나(지움)
    let old_place = |c: [f64; 2], seen: u64| -> (&'static str, Option<bool>) {
        let stale = objs.iter().enumerate().any(|(j, o)| o.live && !used[j] && near(c, o.p) < MATCH_M);
        let gone = objs.iter().any(|o| (!o.live && near(c, o.p) < MATCH_M) || o.moved_from.is_some_and(|f| near(c, f) < MATCH_M));
        let looked = seen >= MIN_VIEW;
        match (stale, gone, looked) {
            (true, _, true) => ("stale", Some(false)),
            (true, _, false) => ("kept_unseen", Some(true)),
            (false, true, true) => ("forgotten", Some(true)),
            (false, true, false) => ("forgot_unseen", Some(false)),
            (false, false, _) => ("never_mapped", None),
        }
    };
    for (ia, t) in a.objs.iter().enumerate() {
        let ca = [t.center[0], t.center[1]];
        let ib = b.objs.iter().position(|x| x.name == t.name);
        let row = match ib {
            Some(ib) if near(ca, [b.objs[ib].center[0], b.objs[ib].center[1]]) < SAME_M => {
                let (st, ok, id) = present(ib);
                json!({"truth": t.name, "case": "kept", "viewed_b": viewed(ia), "memory": st, "id": id, "verdict": verdict(ok)})
            }
            Some(ib) => {
                let (st, ok_new, id) = present(ib);
                let (old, ok_old) = old_place(ca, viewed(ia));
                let linked = id.and_then(|id| objs.iter().find(|o| o.id == id)).is_some_and(|o| o.moved_from.is_some_and(|f| near(ca, f) < MATCH_M));
                let ok = match (ok_new, ok_old) {
                    (Some(false), _) | (_, Some(false)) => Some(false),
                    (Some(true), _) => Some(true),
                    _ => ok_old,
                };
                json!({"truth": t.name, "case": "moved", "viewed_b_old": viewed(ia), "viewed_b_new": viewed(na + ib),
                       "memory_new": st, "memory_old": old, "id": id, "moved_from": linked, "verdict": verdict(ok)})
            }
            None => {
                let (old, ok) = old_place(ca, viewed(ia));
                json!({"truth": t.name, "case": "removed", "viewed_b": viewed(ia), "memory": old, "verdict": verdict(ok)})
            }
        };
        rows.push(row);
    }
    for (ib, t) in b.objs.iter().enumerate().filter(|(_, t)| !a.objs.iter().any(|x| x.name == t.name)) {
        let (st, ok, id) = present(ib);
        rows.push(json!({"truth": t.name, "case": "added", "viewed_b": viewed(na + ib), "memory": st, "id": id, "verdict": verdict(ok)}));
    }
    let live = objs.iter().filter(|o| o.live).count();
    let extra: Vec<Value> = objs.iter().enumerate().filter(|(j, o)| o.live && !used[*j]).map(|(_, o)| json!({"id": o.id, "name": o.name, "pos": o.p})).collect();
    Ok(json!({"pass": pass, "fail": fail, "live": live, "gone": objs.len() - live, "extra_live": extra, "rows": rows}))
}


pub fn print(j: &Value) {
    println!("다시 보기 판정: 통과 {} · 실패 {} (살아 있는 물체 {} · 사라짐 {})", j["pass"], j["fail"], j["live"], j["gone"]);
    for r in j["rows"].as_array().into_iter().flatten() {
        let mem = match r["case"].as_str() {
            Some("moved") => format!("새 자리 {} · 옛 자리 {} · 본 장 {}/{} · 이어짐 {}", r["memory_new"], r["memory_old"], r["viewed_b_new"], r["viewed_b_old"], r["moved_from"]),
            _ => format!("{} · 본 장 {}", r["memory"], r["viewed_b"]),
        };
        println!("  [{:4}] {:8} {:42} {mem}", r["verdict"].as_str().unwrap_or(""), r["case"].as_str().unwrap_or(""), r["truth"].as_str().unwrap_or(""));
    }
}

/// 지나간 물체가 남긴 유령: 지나간 물체를 놓았던 상자들(`phases.json` movers, 1 cm 넓힘) 안에서 책상보다 1.5 cm 넘게 위이고
/// 진짜 장면 물체 상자(1.5 cm 넓힘) 밖인 지도 점 수, 그리고 그 상자들 가운데에 중심이 있으면서 진짜 물체 8 cm 안이 아닌 살아 있는 기억 물체
pub fn ghosts(scene: &Path, mem: &Path, floor_z: f64, movers: &Value) -> Result<Value, String> {
    let sc = sim::load_scene(scene)?;
    let boxes: Vec<([f64; 3], [f64; 3])> = movers
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|m| {
            let a = |k: &str| -> Option<[f64; 3]> { let x = m[k].as_array()?; Some([x[0].as_f64()?, x[1].as_f64()?, x[2].as_f64()?]) };
            Some((a("center")?, a("extent")?))
        })
        .collect();
    let within = |p: &[f64; 3], c: &[f64; 3], e: &[f64; 3], pad: f64| (0..3).all(|k| (p[k] - c[k]).abs() <= e[k] / 2.0 + pad);
    let is_static = |p: &[f64; 3]| sc.objs.iter().any(|o| within(p, &o.center, &o.extent, 0.015));
    let pts = crate::quality::map_points(mem, floor_z)?;
    let ghost_pts = pts.iter().filter(|p| p[2] > kin::DESK_Z + 0.015 && !is_static(p) && boxes.iter().any(|(c, e)| within(p, c, e, 0.01))).count();
    let vp = mem.join("view.json");
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&vp).map_err(|e| format!("{}: {e}", vp.display()))?).map_err(|e| e.to_string())?;
    let mut ghost_objs = vec![];
    for o in v["objects"].as_array().into_iter().flatten().filter(|o| !matches!(o["state"].as_str(), Some("gone" | "carried"))) {
        let Some(p) = o["pos"].as_array().and_then(|x| Some([x[0].as_f64()?, x[1].as_f64()?, x[2].as_f64()? + floor_z])) else { continue };
        let near_truth = sc.objs.iter().any(|t| near([t.center[0], t.center[1]], [p[0], p[1]]) < MATCH_M);
        if !near_truth && boxes.iter().any(|(c, e)| (0..2).all(|k| (p[k] - c[k]).abs() <= e[k] / 2.0 + 0.03)) {
            ghost_objs.push(json!({"id": o["id"], "name": o["name"], "pos": p}));
        }
    }
    let gone_near = v["objects"].as_array().into_iter().flatten().filter(|o| matches!(o["state"].as_str(), Some("gone" | "carried"))).count();
    Ok(json!({"mover_places": boxes.len(), "map_points": pts.len(), "ghost_points": ghost_pts, "ghost_objects": ghost_objs, "gone_objects": gone_near}))
}

pub fn print_ghosts(j: &Value) {
    println!("유령: 지나간 자리 {} 곳 · 남은 점 {} / 지도 점 {} · 남은 살아 있는 물체 {} · 사라짐 물체 {}",
        j["mover_places"], j["ghost_points"], j["map_points"], j["ghost_objects"].as_array().map_or(0, |a| a.len()), j["gone_objects"]);
}
