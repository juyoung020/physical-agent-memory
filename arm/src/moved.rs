//! 옮긴 물체 판정표(`pam-arm scan` 대본 장면 · `--hold`): 기억 폴더의 물체 사건 기록(`events.jsonl`)으로 시간에 따라 본다.
//! 옮긴 물체마다 (1) 옛 자리 비움: 대본이 끝난 뒤(손이 떠남 · 순간 이동) 옛 자리 8 cm 안에 살아 있는 물체가 없어질 때까지 초,
//! (2) 새 자리 잇기: 옮기기 전 옛 자리에 있던 기억 물체(id)가 새 자리 8 cm 안에 살아 있게 될 때까지 초, (3) 끝에 옛 자리에 남은 유령 수.
//! 장면 전체로 (4) 손 물체: 손이 화면에 있던 동안(+2 초) 생긴 물체 가운데 진짜 물체(처음 · 끝 자리) 8 cm 안이 아니거나 그 윗면보다 3 cm 넘게 뜬 것,
//! (5) 잘못 지움: 옮기지 않은 물체 가운데 기억에 잡혔다가 그 8 cm 안에서 carried · gone 사건이 난 뒤 끝에 살아 있는 물체가 없는 것의 수.
use crate::sim;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::Path;

/// 같은 자리로 보는 가로 거리(m, check 와 같음)
const NEAR: f64 = 0.08;
/// 손 물체를 세는 손이 떠난 뒤 여유(초)
const HAND_TAIL: f64 = 2.0;
/// 장 하나의 스트림 시각(초)
const DT: f64 = 0.1;

fn near(a: [f64; 2], b: [f64; 2]) -> bool {
    (a[0] - b[0]).hypot(a[1] - b[1]) < NEAR
}

/// 사건 한 줄
pub struct Ev {
    pub t: f64,
    pub id: u64,
    pub ev: String,
    pos: Option<[f64; 2]>,
    /// 높이(세계 z)
    z: f64,
}

/// 물체 상태(시각 순 사건을 차례로 먹임): id → (살아 있나, 자리)
#[derive(Default, Clone)]
pub struct World(pub HashMap<u64, (bool, [f64; 2])>);

impl World {
    pub fn eat(&mut self, e: &Ev) {
        match e.ev.as_str() {
            "forget" => {
                self.0.remove(&e.id);
            }
            "new" | "seen" | "held" | "carried" | "gone" | "moved" | "pos" => {
                let s = self.0.entry(e.id).or_insert((true, [f64::NAN; 2]));
                if let Some(p) = e.pos {
                    s.1 = p;
                }
                match e.ev.as_str() {
                    "carried" | "gone" => s.0 = false,
                    "seen" | "held" => s.0 = true,
                    _ => {}
                }
            }
            _ => {}
        }
    }
    fn live_near(&self, c: [f64; 2]) -> bool {
        self.0.values().any(|(l, p)| *l && near(*p, c))
    }
}

pub fn read_events(mem: &Path) -> Result<Vec<Ev>, String> {
    let p = mem.join("events.jsonl");
    let t = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    Ok(t.lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter_map(|v| {
            let pos = v["pos"].as_array().and_then(|a| Some([a.first()?.as_f64()?, a.get(1)?.as_f64()?]));
            let z = v["pos"][2].as_f64().unwrap_or(0.0);
            Some(Ev { t: v["t"].as_f64()?, id: v["id"].as_u64()?, ev: v["ev"].as_str()?.to_string(), pos, z })
        })
        .collect())
}

/// scene: 대본 장면(처음 자리 · 대본), last: 끝 진짜 장면 파일, mem: 기억 폴더
pub fn run(scene: &sim::Scene, last: &Path, mem: &Path) -> Result<Value, String> {
    let evs = read_events(mem)?;
    let fin = sim::load_scene(last)?;
    let sc = &scene.script;
    let xy = |c: kin::V3| [c[0], c[1]];
    // 사건마다 그 뒤 상태(시각 순)
    let mut w = World::default();
    let snaps: Vec<(f64, World)> = evs
        .iter()
        .map(|e| {
            w.eat(e);
            (e.t, w.clone())
        })
        .collect();
    let at = |t: f64| -> World { snaps.iter().take_while(|s| s.0 <= t).last().map(|s| s.1.clone()).unwrap_or_default() };
    // 조건이 끝까지 참이 된 첫 시각(사건 시각 기준, t0 부터). 끝에 거짓이면 None
    let settles = |t0: f64, f: &dyn Fn(&World) -> bool| -> Option<f64> {
        if !snaps.last().map_or_else(|| f(&World::default()), |s| f(&s.1)) {
            return None;
        }
        let mut t = t0;
        let mut prev = f(&at(t0));
        for s in snaps.iter().filter(|s| s.0 > t0) {
            let now = f(&s.1);
            if now && !prev {
                t = s.0;
            }
            prev = now;
        }
        Some(t)
    };
    let mut rows = vec![];
    let mut moved_old = vec![];
    let hand_end = sc.hand.last().map(|h| h.0);
    for (j, o) in scene.objs.iter().enumerate() {
        let Some(to) = sc.placed(j, usize::MAX) else { continue };
        // 이 물체를 나른 첫 집기 ~ 마지막 놓기(여러 번 나르면 처음과 끝)
        let picks: Vec<_> = sc.carry.iter().filter(|c| c.0 == j).collect();
        let start = picks.iter().map(|c| c.1).min().unwrap_or_else(|| sc.moves.iter().filter(|m| m.obj == j).map(|m| m.frame).min().unwrap_or(0)) as f64 * DT;
        let done = picks.iter().map(|c| c.2.max(hand_end.unwrap_or(0))).max().unwrap_or_else(|| sc.moves.iter().filter(|m| m.obj == j).map(|m| m.frame).max().unwrap_or(0)) as f64 * DT;
        let (old, new) = (xy(o.center), [to[0], to[1]]);
        moved_old.push(old);
        // 옮기기 전(손이 들어오기 전) 옛 자리의 기억 물체
        let before = at(sc.hand.first().map_or(start, |h| (h.0 as f64 * DT).min(start)) - 1e-6);
        let id0 = before.0.iter().filter(|(_, (l, p))| *l && near(*p, old)).min_by(|a, b| {
            let d = |p: &[f64; 2]| (p[0] - old[0]).hypot(p[1] - old[1]);
            d(&a.1 .1).total_cmp(&d(&b.1 .1))
        }).map(|(id, _)| *id);
        let clear = settles(start, &|w: &World| !w.live_near(old)).map(|t| (t - done).max(0.0));
        let link = id0.and_then(|id| settles(start, &|w: &World| w.0.get(&id).is_some_and(|(l, p)| *l && near(*p, new)))).map(|t| (t - done).max(0.0));
        let end = snaps.last().map(|s| s.1.clone()).unwrap_or_default();
        let ghosts = end.0.values().filter(|(l, p)| *l && near(*p, old) && !fin.objs.iter().any(|f| near(xy(f.center), *p))).count();
        // 끝에 새 자리 8 cm 안에서 가장 가까운 살아 있는 물체 id, 그 물체가 대본 전부터 있던 물체인지(새 물체면 손이 들여온 것)
        let end_id = end.0.iter().filter(|(_, (l, p))| *l && near(*p, new)).min_by(|a, b| {
            let d = |p: &[f64; 2]| (p[0] - new[0]).hypot(p[1] - new[1]);
            d(&a.1 .1).total_cmp(&d(&b.1 .1))
        }).map(|(id, _)| *id);
        let first_t = |id: u64| evs.iter().find(|e| e.id == id).map(|e| e.t);
        rows.push(json!({"object": o.name, "from": old, "to": new, "t_start": start, "t_done": done, "id": id0, "end_id": end_id,
                         "end_new": end_id.and_then(first_t).map(|t| t >= start), "clear_s": clear, "link_s": link, "ghosts": ghosts}));
    }
    // 잘못 이음: 새 자리 끝 id 가 다른 옮긴 물체의 옛 id(바꿔 놓은 비슷한 두 물체의 id 가 뒤바뀜). 들여온 물체(옛 id 없음)는 새 id 여야
    let ids0: Vec<(usize, Option<u64>)> = rows.iter().enumerate().map(|(k, r)| (k, r["id"].as_u64())).collect();
    for k in 0..rows.len() {
        let e = rows[k]["end_id"].as_u64();
        let wrong = e.is_some_and(|e| ids0.iter().any(|(q, i)| *q != k && *i == Some(e)));
        rows[k]["wrong_link"] = json!(wrong);
    }
    // 손 물체: 손이 화면에 있던 동안 생긴 물체 가운데 진짜 물체(처음 · 끝 자리) 어디에도 가깝지 않거나, 가까운 진짜 물체 윗면보다 3 cm 넘게 뜬 것
    let truth: Vec<([f64; 2], f64)> = scene.objs.iter().chain(fin.objs.iter()).map(|o| (xy(o.center), o.center[2] + 0.5 * o.extent[2])).collect();
    let hand_objs = match (sc.hand.first(), sc.hand.last()) {
        (Some(a), Some(b)) => evs
            .iter()
            .filter(|e| e.ev == "new" && e.t >= a.0 as f64 * DT && e.t <= b.0 as f64 * DT + HAND_TAIL && e.pos.is_some_and(|p| !truth.iter().any(|(c, top)| near(*c, p) && e.z <= top + 0.03)))
            .count(),
        _ => 0,
    };
    // 잘못 지움: 옮기지 않은 물체 가운데 기억에 잡혔다가, 그 자리에서 carried · gone 사건이 난 뒤 끝에 그 자리에 살아 있는 물체가 없는 것
    // (옆 조각이 지워져도 물체가 남아 있으면 세지 않음)
    let end = snaps.last().map(|s| s.1.clone()).unwrap_or_default();
    let false_off: Vec<Value> = scene
        .objs
        .iter()
        .filter(|o| !moved_old.iter().any(|m| near(*m, xy(o.center))))
        .filter(|o| {
            let c = xy(o.center);
            snaps.iter().any(|s| s.1.live_near(c)) && !end.live_near(c) && evs.iter().any(|e| (e.ev == "carried" || e.ev == "gone") && e.pos.is_some_and(|p| near(c, p)))
        })
        .map(|o| json!(o.name))
        .collect();
    Ok(json!({"moves": rows, "hand_objects": hand_objs, "false_removals": false_off.len(), "false_removed": false_off,
              "off_events": evs.iter().filter(|e| e.ev == "carried" || e.ev == "gone").count()}))
}

pub fn print(v: &Value) {
    let s = |x: &Value| x.as_f64().map_or("없음".to_string(), |t| format!("{t:.1} 초"));
    for r in v["moves"].as_array().into_iter().flatten() {
        println!("옮김 {}: 옛 자리 비움 {} · 새 자리 잇기 {} · 유령 {} (기억 id {} → 끝 id {}{}{})", r["object"].as_str().unwrap_or(""), s(&r["clear_s"]), s(&r["link_s"]), r["ghosts"], r["id"], r["end_id"],
            if r["wrong_link"].as_bool() == Some(true) { ", 잘못 이음" } else { "" }, if r["id"].is_null() && r["end_new"].as_bool() == Some(true) { ", 새 물체" } else { "" });
    }
    println!("손 물체 {} · 잘못 지움 {} (사라짐 · 들고 감 사건 {})", v["hand_objects"], v["false_removals"], v["off_events"]);
}
