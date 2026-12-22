//! 책상 동적 씬그래프: 노드(물체 O<id> · 받침면 S0 · 집게 G0) + 관계(on · in · next_to · held_by)를 장면마다 다시 재고,
//! 바뀐 것을 시각과 함께 물체 사건 기록(기억 폴더 events.jsonl)에 쓴다.
//!
//! 사건 한 줄 = {t, id, ev, …}:
//! - 물체: new(생김) · seen/held/carried/gone(상태 바뀜) · moved(같은 id 가 다른 자리로: from = 옛 자리, by = gripper · hand · unseen)
//!   · pos(3 cm 넘게 자리 바뀜) · forget(기억에서 지워짐)
//! - 관계: rel(op "+" 생김 · "-" 없어짐, rel = 관계, to = 상대 노드). id 는 관계의 주어 물체
//!
//! 관계는 물체 상자(자리 · 크기)로 잰다. 깊이 · 마스크가 흔들려도 관계가 깜빡이지 않게 REL_HOLD_S 동안 이어진 바뀜만 받는다.
//! 상태가 바뀐 물체(쥠 · 놓음 · 사라짐)의 관계는 그 장면에 바로 바뀐다.
use crate::geom::{norm, sub, V3};
use crate::maps::Memory;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::Path;

/// 받침면(책상 · 바닥) 노드 · 집게 노드
pub const SURFACE: &str = "S0";
pub const GRIPPER: &str = "G0";
/// 기억 틀의 받침면 높이(m): 지도는 바닥 높이를 0 으로 맞춘다
const SURFACE_Z: f64 = 0.0;
/// on: 물체 밑과 받침 윗면의 높이 차(m)
const ON_DZ: f64 = 0.025;
/// on · in: 물체 바닥 넓이 가운데 받침 · 그릇 상자 안에 든 몫
const ON_OVL: f64 = 0.5;
const IN_OVL: f64 = 0.7;
/// in: 물체 밑이 그릇 윗면보다 이만큼(m) 넘게 아래
const IN_DEPTH: f64 = 0.015;
/// in(입구에 서서 테 위로 솟음): 물체 밑이 그릇 테에서 이만큼(m) 안, 그릇 키가 좁은 쪽 폭의 IN_DEEP 배 이상
const IN_RIM: f64 = 0.01;
const IN_DEEP: f64 = 0.35;
/// next_to: 같은 받침 위 두 상자의 가로 틈(m) · 물체마다 가까운 것 몇 개
const NEXT_GAP: f64 = 0.05;
/// next_to 를 놓는 틈(m): 생기는 틈(NEXT_GAP)보다 넓게(상자 가장자리가 장면마다 1–2 cm 흔들려도 붙었다 떨어졌다 하지 않게)
const NEXT_KEEP: f64 = 0.07;
/// 관계 바뀜을 받기까지 이어져야 하는 시간(초)
const REL_HOLD_S: f64 = 1.0;
/// 관계를 받는 물체: 보이기 시작(new)하고 이만큼(초) 지났고 PROVE_KF 장면 넘게 검출된 물체(3–5 초 살다 지워지는 조각은 관계를 안 만듦, 지도에는 바로 보임)
const PROVE_S: f64 = 3.0;
const PROVE_KF: u32 = 2;
/// 쥐었다 놓은 물체: 가로로 이만큼(m) 넘게 옮겨졌으면 moved(by gripper). 들었다 제자리에 놓음 · 공중에서 놓침은 옮김이 아님
const MOVE_MIN: f64 = 0.03;
/// 내려놓음: 놓은 물체 밑이 받침면에서 이만큼(m) 안
const SET_DZ: f64 = 0.03;
/// view.json 에 싣는 최근 사건 수
const RECENT: usize = 40;

/// 관계 하나: (주어 물체 id, 관계, 상대 노드)
pub type Rel = (u32, &'static str, String);

/// 관계를 재는 물체 한 개(보이는 물체만)
#[derive(Clone, Copy)]
pub struct Node {
    pub id: u32,
    pub pos: V3,
    pub ext: V3,
    pub state: &'static str,
}

impl Node {
    fn bottom(&self) -> f64 {
        self.pos[2] - self.ext[2] / 2.0
    }
    fn top(&self) -> f64 {
        self.pos[2] + self.ext[2] / 2.0
    }
    fn area(&self) -> f64 {
        self.ext[0].max(1e-3) * self.ext[1].max(1e-3)
    }
    /// 이 물체 바닥 넓이 가운데 b 상자 안에 든 몫
    fn in_xy(&self, b: &Node) -> f64 {
        let ov = |k: usize| {
            let (a0, a1) = (self.pos[k] - self.ext[k] / 2.0, self.pos[k] + self.ext[k] / 2.0);
            let (b0, b1) = (b.pos[k] - b.ext[k] / 2.0, b.pos[k] + b.ext[k] / 2.0);
            (a1.min(b1) - a0.max(b0)).max(0.0)
        };
        ov(0) * ov(1) / self.area()
    }
    /// 두 상자의 가로 틈(m, 겹치면 0)
    fn gap(&self, b: &Node) -> f64 {
        let g = |k: usize| ((self.pos[k] - b.pos[k]).abs() - (self.ext[k] + b.ext[k]) / 2.0).max(0.0);
        g(0).hypot(g(1))
    }
}

/// 노드 이름(edges · 사건의 to)
pub fn obj_node(id: u32) -> String {
    format!("O{id}")
}

/// 지금 물체 상자로 잰 관계(정렬됨). 쥔 물체는 held_by 하나, 책상 위에 없는 물체(carried · gone)는 관계 없음
pub fn relations(objs: &[Node]) -> Vec<Rel> {
    relations_gap(objs, NEXT_GAP)
}

/// relations 와 같고 next_to 틈만 next_gap
fn relations_gap(objs: &[Node], next_gap: f64) -> Vec<Rel> {
    let mut out: Vec<Rel> = vec![];
    let on_desk: Vec<&Node> = objs.iter().filter(|o| o.state != "held" && o.state != "carried" && o.state != "gone").collect();
    for o in objs.iter().filter(|o| o.state == "held") {
        out.push((o.id, "held_by", GRIPPER.to_string()));
    }
    // 받침: 그릇 안(in) > 다른 물체 위(on, 윗면이 가장 높은 것) > 받침면 위
    let mut parent: HashMap<u32, String> = HashMap::new();
    for a in &on_desk {
        let mut best: Option<(&'static str, f64, u32)> = None;
        for b in &on_desk {
            if a.id == b.id {
                continue;
            }
            let fits = a.in_xy(b) >= IN_OVL && a.ext[0] <= b.ext[0] && a.ext[1] <= b.ext[1];
            // 그릇 안에 다 든 물체 · 그릇 입구에 서서 테 위로 솟은 물체(속은 가려 기억에는 테 위 부분만: 밑이 테 높이 둘레). 둘째는 그릇이 깊을 때만
            // (키 ≥ 좁은 쪽 폭의 IN_DEEP 배: 머그 · 그릇. 접시 · 책 위에 놓인 것은 on)
            let deep = b.ext[2] >= IN_DEEP * b.ext[0].min(b.ext[1]);
            let inside = fits
                && ((a.bottom() >= b.bottom() - 0.01 && a.bottom() < b.top() - IN_DEPTH && a.top() > b.bottom() + IN_DEPTH)
                    || (deep && a.ext[0] < b.ext[0] && a.ext[1] < b.ext[1] && a.top() > b.top() && a.bottom() <= b.top() + IN_RIM));
            let on = !inside && a.in_xy(b) >= ON_OVL && b.area() >= 0.6 * a.area() && (a.bottom() - b.top()).abs() <= ON_DZ && b.top() < a.top();
            let cand = if inside { Some(("in", 1.0 + b.top())) } else if on { Some(("on", b.top())) } else { None };
            if let Some((k, s)) = cand
                && best.is_none_or(|x| s > x.1)
            {
                best = Some((k, s, b.id));
            }
        }
        match best {
            Some((k, _, b)) => {
                out.push((a.id, k, obj_node(b)));
                parent.insert(a.id, obj_node(b));
            }
            // 밑에 받칠 물체가 없으면 받침면 위(물체는 뜨지 않는다: 집게 · 손 뒤로 윗부분만 보여 밑이 떠 보이는 물체도)
            None => {
                out.push((a.id, "on", SURFACE.to_string()));
                parent.insert(a.id, SURFACE.to_string());
            }
        }
    }
    // 상자 틈이 가까운 물체 모두(받침과 상관없음: 받침이 바뀌어도 이웃은 그대로. 한쪽이 다른 쪽의 받침인 짝은 뺌. 짝은 작은 id 가 주어).
    // 물체마다 개수를 자르지 않음: 가까운 몇 개만 남기면 한 짝이 바뀔 때 다른 짝이 밀려나 줄줄이 바뀜(cap260: 뒤집힘 209 → 94)
    let mut pairs = vec![];
    for (i, a) in on_desk.iter().enumerate() {
        for b in &on_desk[i + 1..] {
            let holds = |x: &Node, y: &Node| parent.get(&x.id) == Some(&obj_node(y.id));
            if !holds(a, b) && !holds(b, a) && a.gap(b) <= next_gap {
                pairs.push((a.gap(b), a.id.min(b.id), a.id.max(b.id)));
            }
        }
    }
    for (_, a, b) in pairs {
        out.push((a, "next_to", obj_node(b)));
    }
    out.sort();
    out
}

/// 물체 사건 기록 + 관계 상태
pub struct Events {
    /// 지난 장면의 보이는 물체: id → (상태, 옮겨짐 옛 자리, 기록한 자리)
    prev: HashMap<u32, (&'static str, Option<V3>, V3)>,
    buf: Vec<u8>,
    /// 받은 관계 → 생긴 시각
    rels: BTreeMap<Rel, f64>,
    /// 받기를 기다리는 바뀜: 관계 → (생김이면 true, 처음 본 시각)
    pend: HashMap<Rel, (bool, f64)>,
    /// 쥔 물체가 쥘 때 있던 자리
    held_at: HashMap<u32, V3>,
    recent: VecDeque<Value>,
    /// 받침면 이름(책상 · 바닥)
    surface: &'static str,
    /// 아직 관계를 안 받는 물체: id → (보이기 시작한 시각, 검출된 장면 수, 마지막 검출 시각)
    trial: HashMap<u32, (f64, u32, f64)>,
    /// 움직이는 중인 물체 → 마지막 자리
    moving: BTreeMap<u32, V3>,
}

impl Events {
    pub fn new(surface: &'static str) -> Self {
        Events { prev: HashMap::new(), buf: vec![], rels: BTreeMap::new(), pend: HashMap::new(), held_at: HashMap::new(), recent: VecDeque::new(), surface, trial: HashMap::new(), moving: BTreeMap::new() }
    }

    /// 지난 기록(buf) 뒤에 이어 쓰고, 읽어 온 물체 · 관계는 이미 기록된 것으로(다시 쓰지 않음)
    pub fn resume(&mut self, mem: &Memory, buf: Vec<u8>) {
        self.buf = buf;
        for o in &mem.objs {
            self.prev.insert(o.id, (o.state, o.moved_from, o.pos));
        }
        self.rels = relations(&nodes(mem)).into_iter().map(|r| (r, f64::NEG_INFINITY)).collect();
    }

    pub fn step(&mut self, mem: &Memory, t: f64, dir: &Path) {
        let mut cur = HashMap::with_capacity(self.prev.len());
        let mut lines = vec![];
        let r3 = |p: &V3| p.map(|x| (x * 1000.0).round() / 1000.0);
        // 상태가 바뀐 물체: 관계를 이 장면에 바로 바꿈
        let mut now: Vec<u32> = vec![];
        for o in mem.objs.iter().filter(|o| o.n_obs >= crate::SHOW_OBS) {
            match self.prev.get(&o.id) {
                // 새 물체는 시험 중(관계 없음): PROVE_S · PROVE_KF 를 넘기거나 상태가 바뀌면 그 장면에 관계를 받음
                None => {
                    lines.push(json!({"t": t, "id": o.id, "ev": "new", "state": o.state, "pos": r3(&o.pos)}));
                    self.trial.insert(o.id, (t, 1, o.last_seen));
                }
                Some(p) => {
                    if let Some(tr) = self.trial.get_mut(&o.id)
                        && proven(tr, t, o.last_seen, p.0 != o.state)
                    {
                        self.trial.remove(&o.id);
                        now.push(o.id);
                    }
                    if p.0 != o.state {
                        // 쥠의 자리는 쥔 순간 놓여 있던 자리(carry0): 쥔 것을 처음 처리한 장면에선 이미 들려 있다(실물 튜브: 놓인 높이 10 mm, 그 장면 56 mm)
                        let at = o.carry0.as_ref().filter(|_| o.state == "held").map_or(o.pos, |g| g.pos);
                        lines.push(json!({"t": t, "id": o.id, "ev": o.state, "pos": r3(&at)}));
                        now.push(o.id);
                        // 쥐기 시작한 자리(공중에서 놓쳤다 다시 쥐면 처음 쥔 자리 그대로)
                        if o.state == "held" {
                            self.held_at.entry(o.id).or_insert(at);
                        }
                    }
                    // 놓음: 책상까지 내려놓았으면(밑이 SET_DZ 안) 쥐기 시작한 자리와 견줌. 공중에서 놓친 것은 다시 쥘 때까지 쥔 자리를 둠
                    let set_down = o.pos[2] - o.extent[2] / 2.0 < SET_DZ;
                    let from_held = (p.0 == "held" && o.state != "held" && set_down).then(|| self.held_at.remove(&o.id)).flatten().filter(|f| (f[0] - o.pos[0]).hypot(f[1] - o.pos[1]) > MOVE_MIN);
                    if p.1 != o.moved_from {
                        let by = match (p.0, o.moved_by) {
                            ("held", _) => "gripper",
                            (_, "carried") => "hand",
                            _ => "unseen",
                        };
                        lines.push(json!({"t": t, "id": o.id, "ev": "moved", "by": by, "pos": r3(&o.pos), "from": o.moved_from.map(|f| r3(&f))}));
                        now.push(o.id);
                    } else if let Some(f) = from_held {
                        lines.push(json!({"t": t, "id": o.id, "ev": "moved", "by": "gripper", "pos": r3(&o.pos), "from": r3(&f)}));
                    } else if norm(&sub(&p.2, &o.pos)) > 0.03 {
                        lines.push(json!({"t": t, "id": o.id, "ev": "pos", "pos": r3(&o.pos)}));
                    }
                }
            }
            let at = match self.prev.get(&o.id) {
                Some(p) if norm(&sub(&p.2, &o.pos)) <= 0.03 && p.1 == o.moved_from => p.2,
                _ => o.pos,
            };
            cur.insert(o.id, (o.state, o.moved_from, at));
        }
        // 움직이기 시작 · 멈춤(또는 화면을 벗어남): 자리는 지금 · 마지막으로 본 자리
        let moving: BTreeMap<u32, V3> = mem.objs.iter().filter(|o| cur.contains_key(&o.id)).filter_map(|o| Some((o.id, o.moving?))).collect();
        let edge = |a: &BTreeMap<u32, V3>, b: &BTreeMap<u32, V3>, ev: &str| a.iter().filter(|(id, _)| !b.contains_key(id)).map(|(id, p)| json!({"t": t, "id": id, "ev": ev, "pos": r3(p)})).collect::<Vec<_>>();
        lines.extend(edge(&moving, &self.moving, "moving"));
        self.moving.retain(|id, _| cur.contains_key(id));
        lines.extend(edge(&self.moving, &moving, "still"));
        self.moving = moving;
        let mut gone: Vec<u32> = self.prev.keys().filter(|id| !cur.contains_key(id)).copied().collect();
        gone.sort_unstable();
        for &id in &gone {
            self.held_at.remove(&id);
            self.trial.remove(&id);
        }
        now.extend(&gone);
        lines.extend(gone.into_iter().map(|id| json!({"t": t, "id": id, "ev": "forget"})));
        self.prev = cur;
        self.step_rels(mem, t, &now, &mut lines);
        if lines.is_empty() {
            return;
        }
        for l in lines {
            self.buf.extend(serde_json::to_vec(&l).unwrap());
            self.buf.push(b'\n');
            if self.recent.len() == RECENT {
                self.recent.pop_front();
            }
            self.recent.push_back(l);
        }
        // 채점 재생은 끝에 한 번([`Events::save`]): 바뀔 때마다 기록 전체를 다시 쓰지 않음
        if !crate::out::score() {
            crate::out::write_direct(&dir.join("events.jsonl"), self.buf.clone());
        }
    }

    pub fn save(&self, dir: &Path) {
        std::fs::write(dir.join("events.jsonl"), &self.buf).expect("events.jsonl");
    }

    /// 관계 바뀜: 지금 잰 관계와 받은 관계를 견줘 REL_HOLD_S 넘게 이어진 바뀜(상태가 바뀐 물체 · 지워진 노드는 바로)을 받는다
    fn step_rels(&mut self, mem: &Memory, t: f64, now: &[u32], lines: &mut Vec<Value>) {
        let shown: Vec<Node> = nodes(mem).into_iter().filter(|n| self.prev.contains_key(&n.id) && !self.trial.contains_key(&n.id)).collect();
        let raw = relations(&shown);
        // 없어짐은 놓는 틈(NEXT_KEEP)으로 잰 관계에도 없을 때만
        let keep = relations_gap(&shown, NEXT_KEEP);
        let alive = |node: &str| node.strip_prefix('O').and_then(|s| s.parse::<u32>().ok()).is_none_or(|id| self.prev.contains_key(&id));
        let urgent = |r: &Rel| now.contains(&r.0) || r.2.strip_prefix('O').and_then(|s| s.parse::<u32>().ok()).is_some_and(|id| now.contains(&id));
        let mut add = vec![];
        let mut del = vec![];
        for r in &raw {
            if self.rels.contains_key(r) {
                self.pend.remove(r);
                continue;
            }
            let since = match self.pend.get(r) {
                Some(&(true, s)) => s,
                _ => {
                    self.pend.insert(r.clone(), (true, t));
                    t
                }
            };
            if urgent(r) || t - since >= REL_HOLD_S {
                add.push(r.clone());
            }
        }
        for r in self.rels.keys() {
            if raw.binary_search(r).is_ok() || keep.binary_search(r).is_ok() {
                continue;
            }
            let since = match self.pend.get(r) {
                Some(&(false, s)) => s,
                _ => {
                    self.pend.insert(r.clone(), (false, t));
                    t
                }
            };
            if urgent(r) || !self.prev.contains_key(&r.0) || !alive(&r.2) || t - since >= REL_HOLD_S {
                del.push(r.clone());
            }
        }
        // 기다리던 바뀜이 되돌아간 것은 버림
        self.pend.retain(|r, (a, _)| if *a { raw.binary_search(r).is_ok() } else { raw.binary_search(r).is_err() && keep.binary_search(r).is_err() });
        for r in del {
            self.pend.remove(&r);
            self.rels.remove(&r);
            lines.push(json!({"t": t, "id": r.0, "ev": "rel", "op": "-", "rel": r.1, "to": r.2}));
        }
        for r in add {
            self.pend.remove(&r);
            lines.push(json!({"t": t, "id": r.0, "ev": "rel", "op": "+", "rel": r.1, "to": r.2}));
            self.rels.insert(r, t);
        }
    }

    /// view.json graph 의 물체 관계 엣지 [a, b, kind]
    pub fn edges(&self) -> Vec<Value> {
        self.rels.keys().map(|r| json!([obj_node(r.0), r.2, r.1])).collect()
    }

    /// view.json graph 의 받침면 · 집게 노드와 최근 사건
    pub fn extra(&self) -> (Value, Value) {
        let nodes = json!([{"id": SURFACE, "kind": "surface", "name": self.surface, "z": SURFACE_Z}, {"id": GRIPPER, "kind": "gripper", "name": "gripper"}]);
        (nodes, Value::Array(self.recent.iter().cloned().collect()))
    }
}

/// 시험 중인 물체(보이기 시작한 시각, 검출된 장면 수, 마지막 검출 시각)에 이 장면을 더하고 관계를 받을 때가 됐나
fn proven(tr: &mut (f64, u32, f64), t: f64, last_seen: f64, state_changed: bool) -> bool {
    if last_seen != tr.2 {
        tr.1 += 1;
        tr.2 = last_seen;
    }
    state_changed || (t - tr.0 >= PROVE_S && tr.1 >= PROVE_KF)
}

/// 기억의 물체 → 관계 노드(구조물 면 · 천장은 뺌)
fn nodes(mem: &Memory) -> Vec<Node> {
    mem.objs.iter().filter(|o| crate::embed::structure(o.id).is_none()).map(|o| Node { id: o.id, pos: o.pos, ext: o.extent, state: o.state }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn n(id: u32, pos: V3, ext: V3) -> Node {
        Node { id, pos, ext, state: "seen" }
    }

    #[test]
    fn desk_relations() {
        // 책상 위 접시(0), 그 위 사과(1), 그릇(2) 안 공(3), 접시 옆 컵(4), 멀리 떨어진 책(5), 쥔 병뚜껑(6), 사라진 머그(7)
        let mut objs = vec![
            n(0, [0.30, 0.00, 0.01], [0.20, 0.20, 0.02]),
            n(1, [0.30, 0.00, 0.06], [0.07, 0.07, 0.08]),
            n(2, [0.30, 0.30, 0.04], [0.15, 0.15, 0.08]),
            n(3, [0.30, 0.30, 0.04], [0.05, 0.05, 0.05]),
            n(4, [0.43, 0.00, 0.05], [0.06, 0.06, 0.10]),
            n(5, [0.60, -0.30, 0.02], [0.10, 0.15, 0.04]),
            n(6, [0.25, -0.01, 0.15], [0.034, 0.034, 0.013]),
            n(7, [0.10, 0.10, 0.04], [0.08, 0.08, 0.08]),
        ];
        objs[6].state = "held";
        objs[7].state = "gone";
        let r = relations(&objs);
        let has = |a: u32, k: &str, b: &str| r.iter().any(|x| x.0 == a && x.1 == k && x.2 == b);
        assert!(has(0, "on", "S0") && has(1, "on", "O0") && has(3, "in", "O2") && has(2, "on", "S0"));
        assert!(has(0, "next_to", "O4") && !has(1, "on", "S0") && has(5, "on", "S0"));
        assert!(has(6, "held_by", "G0") && !r.iter().any(|x| x.0 == 7 || x.2 == "O7"));
        assert!(!r.iter().any(|x| x.1 == "next_to" && (x.0 == 5 || x.2 == "O5")));
    }

    #[test]
    fn next_to_keeps_until_wider_gap() {
        // 4 cm 틈이면 생기고, 6 cm 로 벌어져도 놓는 틈(7 cm) 안이라 남는다
        let a = n(0, [0.30, 0.00, 0.02], [0.04, 0.04, 0.04]);
        let near = n(1, [0.38, 0.00, 0.02], [0.04, 0.04, 0.04]);
        let mid = n(1, [0.40, 0.00, 0.02], [0.04, 0.04, 0.04]);
        assert!(relations(&[a, near]).iter().any(|r| r.1 == "next_to"));
        assert!(!relations(&[a, mid]).iter().any(|r| r.1 == "next_to"));
        assert!(relations_gap(&[a, mid], NEXT_KEEP).iter().any(|r| r.1 == "next_to"));
    }

    #[test]
    fn standing_in_a_mug() {
        // 머그(9 × 9 × 8 cm) 입구에 선 크레용 상자: 기억에는 테 위 부분만(밑 ≈ 테 높이, 테 위로 6 cm 솟음) → in
        let mug = n(0, [0.44, 0.20, 0.04], [0.09, 0.09, 0.08]);
        let box_ = n(1, [0.44, 0.20, 0.11], [0.04, 0.06, 0.06]);
        let r = relations(&[mug, box_]);
        assert!(r.iter().any(|x| x.0 == 1 && x.1 == "in" && x.2 == "O0"), "{r:?}");
        // 접시(20 × 20 × 2 cm) 위 사과는 그대로 on
        let plate = n(0, [0.30, 0.00, 0.01], [0.20, 0.20, 0.02]);
        let apple = n(1, [0.30, 0.00, 0.06], [0.07, 0.07, 0.08]);
        assert!(relations(&[plate, apple]).iter().any(|x| x.0 == 1 && x.1 == "on" && x.2 == "O0"));
    }

    #[test]
    fn new_object_waits_for_proof() {
        // 한 장면에서만 검출된 조각은 3 초가 지나도 시험 중, 두 장면 넘게 검출되고 3 초 지나면 관계를 받음, 쥐면 바로
        let mut a = (0.0, 1, 0.0);
        assert!(!proven(&mut a, 1.0, 0.0, false));
        assert!(!proven(&mut a, 3.5, 0.0, false));
        let mut b = (0.0, 1, 0.0);
        assert!(!proven(&mut b, 1.0, 1.0, false));
        assert!(proven(&mut b, 3.0, 1.0, false));
        let mut c = (0.0, 1, 0.0);
        assert!(proven(&mut c, 0.5, 0.0, true));
    }

    #[test]
    fn next_to_ignores_support() {
        // 상자 옆 양초: 상자 안(in)으로 읽혀도 곁의 컵과 이웃은 그대로, 상자와는 in 만(next_to 아님)
        let box_ = n(0, [0.30, 0.00, 0.04], [0.10, 0.10, 0.08]);
        let cup = n(2, [0.30, 0.10, 0.04], [0.07, 0.07, 0.08]);
        let beside = n(1, [0.30, 0.06, 0.04], [0.04, 0.04, 0.08]);
        let inside = n(1, [0.30, 0.03, 0.06], [0.04, 0.04, 0.08]);
        let nb = |r: &[Rel]| r.iter().filter(|x| x.1 == "next_to").map(|x| (x.0, x.2.clone())).collect::<Vec<_>>();
        let r0 = relations(&[box_.clone(), beside, cup.clone()]);
        let r1 = relations(&[box_, inside, cup]);
        assert!(r1.iter().any(|x| x.0 == 1 && x.1 == "in" && x.2 == "O0"), "{r1:?}");
        assert!(nb(&r0).contains(&(1, "O2".into())) && nb(&r1).contains(&(1, "O2".into())), "{r0:?} {r1:?}");
        assert!(!nb(&r1).contains(&(0, "O1".into())), "{r1:?}");
    }

    /// 사람이 옮기는 동안: 움직이기 시작한 장면과 멈춘 장면에 한 번씩, 그사이에는 없음
    #[test]
    fn a_carried_object_is_moving_then_still() {
        let pts: Vec<_> = (0..1000).map(|i| ([0.01 * (i % 10) as f64, 0.01 * (i / 10 % 10) as f64, 0.01 * (i / 100) as f64], [0u8; 3])).collect();
        let mut m = Memory::new(0.006, 0.04);
        for i in 0..crate::SHOW_OBS {
            m.update("object", 0.9, &pts, 0.3, i as f64, 1, || crate::maps::Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, None, None);
        }
        let mut e = Events::new("desk");
        let dir = std::env::temp_dir().join(format!("pam_ev_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (t, at) in [(10.0, None), (10.3, Some(0.1)), (10.6, Some(0.3)), (10.9, None), (11.2, None)] {
            m.objs[0].moving = at.map(|x| [x, 0.0, 0.1]);
            e.step(&m, t, &dir);
        }
        let _ = std::fs::remove_dir_all(&dir);
        let l: Vec<(f64, String, f64)> = e.buf.split(|&b| b == b'\n').filter_map(|l| serde_json::from_slice::<Value>(l).ok()).filter(|v| v["ev"] == "moving" || v["ev"] == "still")
            .map(|v| (v["t"].as_f64().unwrap(), v["ev"].as_str().unwrap().into(), v["pos"][0].as_f64().unwrap())).collect();
        assert_eq!(l, [(10.3, "moving".into(), 0.1), (10.9, "still".into(), 0.3)]);
    }
}
