//! 도구 8 개: 정의(엄격 스키마, 설명은 prompts/tools.toml) + 실행(서버 쪽 계산, 짧은 JSON, 단위는 이름에).
//! 세기 · 거르기 · 비교 · 관계 해석 · 가능 판정은 모두 여기서 한다(모델 산수에 맡기지 않음).
use crate::config::Loaded;
use crate::plan;
use crate::state::Session;
use crate::world::World;
use memory::{Memory, Object, State};
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub const NAMES: [&str; 8] = ["find_objects", "object_detail", "plan_grasp", "plan_move", "write_text", "execute_plan", "scene_summary", "ask_user"];

fn nul(t: &str) -> Value {
    json!({"type": [t, "null"]})
}

/// 도구 정의(이름 순서 고정 → 캐시 접두가 안 바뀜). 마지막 도구에 cache_control 은 두지 않고 system 끝에 둔다
pub fn defs(l: &Loaded) -> Vec<Value> {
    let d = |n: &str| l.tool_desc.get(n).cloned().unwrap_or_default();
    let obj = |props: Value, req: &[&str]| json!({"type": "object", "properties": props, "required": req, "additionalProperties": false});
    let rels = json!({"type": "string", "enum": ["next_to", "left_of", "right_of", "in_front_of", "behind", "at_point"]});
    let mut v = vec![
        // 선택 인자가 많은 도구는 엄격 모드 대신 생략 가능한 인자(엄격 스키마의 합 타입 개수 한도 때문)
        json!({"name": "find_objects", "description": d("find_objects"), "input_schema": obj(json!({
            "query": {"type": "string"},
            "graspable": {"type": "boolean"}, "max_grip_width_mm": {"type": "number"}, "state": {"type": "string", "enum": ["present", "seen", "occluded", "moved", "held", "any"]},
            "near_object_id": {"type": "integer"}, "near_name": {"type": "string"}, "within_cm": {"type": "number"},
            "min_conf": {"type": "number"}, "limit": {"type": "integer"}}), &["query"])}),
        json!({"name": "object_detail", "description": d("object_detail"), "strict": true, "input_schema": obj(json!({"id": {"type": "integer"}}), &["id"])}),
        json!({"name": "write_text", "description": d("write_text"), "strict": true, "input_schema": obj(json!({
            "text": {"type": "string"}, "size_mm": nul("number"), "paper_id": nul("integer"), "pen_id": nul("integer")}),
            &["text", "size_mm", "paper_id", "pen_id"])}),
        json!({"name": "look", "description": d("look"), "input_schema": obj(json!({
            "id": {"type": "integer"}, "x_cm": {"type": "number"}, "y_cm": {"type": "number"}, "r_cm": {"type": "number"}}), &[])}),
        json!({"name": "pick", "description": d("pick"), "strict": true, "input_schema": obj(json!({"id": {"type": "integer"}, "check_only": {"type": "boolean"}}), &["id", "check_only"])}),
        json!({"name": "place", "description": d("place"), "input_schema": obj(json!({
            "relation": {"type": "string", "enum": ["next_to", "left_of", "right_of", "in_front_of", "behind", "at_point", "shift"]},
            "ref_object_id": {"type": "integer"}, "x_cm": {"type": "number"}, "y_cm": {"type": "number"},
            "direction": {"type": "string", "enum": ["left", "right", "up", "down", "toward_robot", "away"]}, "angle_deg": {"type": "number"}, "dist_mm": {"type": "number"},
            "id": {"type": "integer"}, "check_only": {"type": "boolean"}}), &["relation"])}),
        json!({"name": "push", "description": d("push"), "strict": true, "input_schema": obj(json!({
            "id": {"type": "integer"}, "direction": {"anyOf": [{"type": "string", "enum": ["left", "right", "up", "down", "toward_robot", "away"]}, {"type": "null"}]},
            "angle_deg": nul("number"), "dist_mm": {"type": "number"}}), &["id", "direction", "angle_deg", "dist_mm"])}),
        json!({"name": "move_to", "description": d("move_to"), "input_schema": obj(json!({
            "x_cm": {"type": "number"}, "y_cm": {"type": "number"}, "z_cm": {"type": "number"}, "named": {"type": "string", "enum": ["home"]}}),
            &[])}),
        json!({"name": "gripper", "description": d("gripper"), "strict": true, "input_schema": obj(json!({
            "action": {"type": "string", "enum": ["open", "close"]}, "width_mm": nul("number")}), &["action", "width_mm"])}),
        json!({"name": "scene_summary", "description": d("scene_summary"), "strict": true, "input_schema": obj(json!({"max_objects": nul("integer")}), &["max_objects"])}),
        json!({"name": "ask_user", "description": d("ask_user"), "strict": true, "input_schema": obj(json!({
            "question": {"type": "string"}, "options": {"type": "array", "items": {"type": "string"}}}), &["question", "options"])}),
    ];
    // 꺼 둔 도구는 목록에서 뺌(쓰기: config [write] enabled)
    if !l.cfg.write.enabled {
        v.retain(|t| t["name"] != "write_text");
    }
    v
}

/// 실행 중 생기는 것(화면: 강조할 물체, 계획 카드)
#[derive(Default)]
pub struct Effects {
    pub highlight: Vec<u32>,
    pub plan_cards: Vec<Value>,
    /// 거둬들인 계획 카드(놓기 카드가 집기 카드를 대신할 때)
    pub withdraw: Vec<String>,
}

fn r1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}
pub(crate) fn cm(x: f64) -> f64 {
    r1(x * 100.0)
}
pub(crate) fn mm(x: f64) -> f64 {
    (x * 1000.0).round()
}

pub fn state_str(s: State) -> &'static str {
    match s {
        State::Seen => "seen",
        State::Occluded => "occluded",
        State::Moved => "moved",
        State::Held => "held",
    }
}

/// 집게로 잡을 폭(물체 폭, m): 점에서 구한 접촉 폭 > 외곽선 폭 > 짧은 변
pub fn grip_width(o: &Object) -> f64 {
    let g = memory::store::grasp(o);
    g["object_width_m"].as_f64().unwrap_or(o.size[1])
}

pub(crate) fn graspable(o: &Object, l: &Loaded) -> bool {
    mm(grip_width(o)) + l.cfg.robot.grip_margin_mm <= l.cfg.robot.max_open_mm
}

pub(crate) fn brief(m: &Memory, o: &Object, t: f64, l: &Loaded) -> Value {
    // 시뮬 장면 반영: 쥔 물체는 state "held", 옮긴 물체는 새 자리
    let (st, p) = match plan::pos_now(o) {
        None => ("held", [o.pos[0], o.pos[1]]),
        Some(p) => (state_str(o.state), p),
    };
    json!({"id": o.id, "name": o.display_name(), "state": st, "x_cm": cm(p[0]), "y_cm": cm(p[1]),
        "size_mm": [mm(o.size[0]), mm(o.size[1]), mm(o.size[2])], "grip_width_mm": mm(grip_width(o)), "graspable": graspable(o, l),
        "conf": (o.conf_now(t, &m.p) as f64 * 100.0).round() / 100.0})
}

pub(crate) fn find<'a>(m: &'a Memory, id: u32) -> Result<&'a Object, String> {
    m.objects.iter().find(|o| o.id == id && o.confirmed).ok_or_else(|| format!("no object with id {id} in memory (use find_objects)"))
}

pub(crate) fn arg_f(v: &Value, k: &str) -> Option<f64> {
    v.get(k).and_then(|x| x.as_f64())
}
pub(crate) fn arg_u(v: &Value, k: &str) -> Option<u32> {
    v.get(k).and_then(|x| x.as_u64()).map(|x| x as u32)
}
pub(crate) fn arg_s<'a>(v: &'a Value, k: &str) -> Option<&'a str> {
    v.get(k).and_then(|x| x.as_str())
}

/// 질의 글 → 영어 이름(별칭) · 글 벡터 미리(잠금 밖)
fn prep_query(w: &dyn World, q: &str) -> String {
    let qt = w.translate(q);
    let _ = w.encode(&qt);
    qt
}

/// 질의와 맞는 물체(점수 큰 순). 빈 질의 · "*" = 모든 물체(점수 1)
/// 셋째 값: 확실한 일치(이름 · 사진)면 참, 이름 투표 2 위로만 걸린 후보면 거짓(개수에 넣지 않음)
/// 넷째 값: 이름으로 맞음(p_name ≥ 0.5, /api/query 의 name_match)
pub fn match_ids(m: &Memory, w: &dyn World, qt: &str, min: f64) -> Vec<(u32, f64, bool, bool)> {
    let qt = qt.trim();
    if qt.is_empty() || qt == "*" || qt == "all" || qt == "object" || qt == "objects" || qt == "anything" {
        return m.objects.iter().filter(|o| o.confirmed).map(|o| (o.id, 1.0, true, true)).collect();
    }
    let enc = |s: &str| w.encode(s);
    let mut v: Vec<(u32, f64, bool, bool)> = memory::query::match_objects(m, qt, &enc, w.vocab()).into_iter().map(|(id, s, pn, _)| (id, s as f64, true, pn >= 0.5)).filter(|x| x.1 >= min).collect();
    // 글 인코더가 없으면(시험) 이름 글자 일치만
    if !w.has_text() {
        let ql = qt.to_lowercase();
        v = m.objects.iter().filter(|o| o.confirmed && (o.display_name().to_lowercase().contains(&ql) || o.name.to_lowercase() == ql)).map(|o| (o.id, if o.name.to_lowercase() == ql { 0.9 } else { 0.6 }, true, true)).collect();
    }
    // 이름 투표 2 위가 질의와 같은 물체("?knife/eraser")도 낮은 점수로 후보에(이미 더 높으면 그대로)
    let ql = qt.to_lowercase();
    for o in m.objects.iter().filter(|o| o.confirmed && o.label.is_none()) {
        let tot: f32 = o.name_votes.values().sum();
        let mut vs: Vec<(&String, &f32)> = o.name_votes.iter().collect();
        vs.sort_by(|a, b| b.1.total_cmp(a.1));
        if let Some((n, s)) = vs.iter().take(2).find(|(n, _)| n.to_lowercase() == ql) {
            let _ = n;
            let sc = 0.5 + 0.2 * (**s / tot.max(1e-6)) as f64;
            if !v.iter().any(|x| x.0 == o.id) {
                v.push((o.id, sc, false, false));
            }
        }
    }
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    v
}

fn state_ok(o: &Object, want: Option<&str>) -> bool {
    match want.unwrap_or("present") {
        "any" => true,
        "present" => o.state != State::Moved,
        s => state_str(o.state) == s,
    }
}

fn dist_xy(a: &Object, b: &Object) -> f64 {
    let pa = plan::pos_now(a).unwrap_or([a.pos[0], a.pos[1]]);
    let pb = plan::pos_now(b).unwrap_or([b.pos[0], b.pos[1]]);
    ((pa[0] - pb[0]).powi(2) + (pa[1] - pb[1]).powi(2)).sqrt()
}

pub fn exec(name: &str, input: &Value, s: &mut Session, w: &dyn World, l: &Loaded, fx: &mut Effects) -> Result<Value, String> {
    // 시뮬 장면(dry-run 으로 쥔 · 옮긴 물체)을 덮어 본 채로 실행
    let ov = s.sim.overrides();
    plan::with_overrides(ov, || exec0(name, input, s, w, l, fx))
}

fn exec0(name: &str, input: &Value, s: &mut Session, w: &dyn World, l: &Loaded, fx: &mut Effects) -> Result<Value, String> {
    match name {
        "find_objects" => find_objects(input, s, w, l, fx),
        "object_detail" => object_detail(input, s, w, fx),
        "plan_grasp" => plan_grasp(arg_u(input, "id").ok_or("id required")?, s, w, l, fx),
        "plan_move" => plan_move(input, s, w, l, fx),
        "write_text" if l.cfg.write.enabled => write_text(input, s, w, l, fx),
        "execute_plan" => execute_plan(arg_s(input, "plan_id").unwrap_or(""), s, w, l),
        "scene_summary" => scene_summary(input, w, l),
        "look" => crate::prim::look(input, s, w, l, fx),
        "pick" => crate::prim::pick(input, s, w, l, fx),
        "place" => crate::prim::place(input, s, w, l, fx),
        "push" => crate::prim::push(input, s, w, l, fx),
        "move_to" => crate::prim::move_to(input, s, w, l),
        "gripper" => crate::prim::gripper(input, s, l),
        "ask_user" => Ok(json!({"shown": true})),
        _ => Err(format!("unknown tool {name}")),
    }
}

fn find_objects(a: &Value, s: &mut Session, w: &dyn World, l: &Loaded, fx: &mut Effects) -> Result<Value, String> {
    let q = arg_s(a, "query").unwrap_or("");
    let qt = prep_query(w, q);
    let mut out = Err("memory unavailable".to_string());
    let limit = arg_u(a, "limit").unwrap_or(8).clamp(1, 30) as usize;
    let near_q = arg_s(a, "near_name").filter(|s| !s.trim().is_empty()).map(|s| prep_query(w, s));
    w.with_mem(&mut |m, t| {
        // 기준 물체: 번호, 아니면 이름(서버가 가장 잘 맞는 확실한 물체로 정함 — 왕복 하나 줄임)
        let near = match (arg_u(a, "near_object_id"), &near_q) {
            (Some(id), _) => match m.objects.iter().find(|o| o.id == id) {
                Some(o) => Some(o),
                None => {
                    out = Err(format!("near_object_id {id} not in memory"));
                    return;
                }
            },
            (None, Some(nq)) => match match_ids(m, w, nq, l.cfg.router.match_min).into_iter().find(|x| x.2).and_then(|x| m.objects.iter().find(|o| o.id == x.0 && o.state != State::Moved)) {
                Some(o) => Some(o),
                None => {
                    out = Err(format!("near_name \"{nq}\" matches no object in memory"));
                    return;
                }
            },
            _ => None,
        };
        let within = arg_f(a, "within_cm").map(|x| x / 100.0);
        let mut moved_out = 0;
        let mut hits: Vec<(&Object, f64)> = vec![];
        let mut named: std::collections::HashSet<u32> = Default::default();
        let mut maybe: Vec<Value> = vec![];
        for (id, sc, sure, by_name) in match_ids(m, w, &qt, l.cfg.router.match_min) {
            if sure && by_name {
                named.insert(id);
            }
            let Some(o) = m.objects.iter().find(|o| o.id == id) else { continue };
            if !state_ok(o, arg_s(a, "state")) {
                if o.state == State::Moved {
                    moved_out += 1;
                }
                continue;
            }
            if a.get("graspable").and_then(|x| x.as_bool()).is_some_and(|g| graspable(o, l) != g) {
                continue;
            }
            if arg_f(a, "max_grip_width_mm").is_some_and(|mx| mm(grip_width(o)) > mx) {
                continue;
            }
            if arg_f(a, "min_conf").is_some_and(|mc| (o.conf_now(t, &m.p) as f64) < mc) {
                continue;
            }
            if let Some(n) = near {
                if n.id == o.id || within.is_some_and(|wd| dist_xy(n, o) > wd) {
                    continue;
                }
            }
            if sure {
                hits.push((o, sc));
            } else if maybe.len() < 4 {
                maybe.push(json!({"id": o.id, "name": o.display_name(), "x_cm": cm(o.pos[0]), "y_cm": cm(o.pos[1])}));
            }
        }
        if let Some(n) = near {
            hits.sort_by(|x, y| dist_xy(n, x.0).total_cmp(&dist_xy(n, y.0)));
        }
        let mut by_name: BTreeMap<String, usize> = BTreeMap::new();
        for (o, _) in &hits {
            *by_name.entry(o.display_name()).or_default() += 1;
        }
        let objs: Vec<Value> = hits
            .iter()
            .take(limit)
            .map(|(o, sc)| {
                let mut b = brief(m, o, t, l);
                b["match"] = json!((sc * 100.0).round() / 100.0);
                b["name_match"] = json!(named.contains(&o.id));
                if let Some(n) = near {
                    b["dist_cm"] = json!(cm(dist_xy(n, o)));
                }
                b
            })
            .collect();
        for (o, _) in hits.iter().take(3) {
            fx.highlight.push(o.id);
        }
        if let Some((o, _)) = hits.first() {
            s.add_focus(o.id, &o.display_name());
        }
        let gt = hits.iter().filter(|(o, _)| graspable(o, l)).count();
        let un = hits.iter().filter(|(o, _)| o.display_name().starts_with('?')).count();
        let mut r = json!({"query_en": qt, "total": hits.len(), "graspable_total": gt, "uncertain_names": un, "returned": objs.len(), "count_by_name": by_name, "objects": objs});
        // 이름이 기억에 있나(/api/query 의 name_known): 없으면 사진 닮음으로만 걸린 것 — 먼저 둘러보기
        let all_q = qt.trim().is_empty() || qt.trim() == "*";
        let name_known = all_q || !named.is_empty();
        r["name_known"] = json!(name_known);
        if !name_known {
            r["hint"] = json!("name not in memory: candidates (if any) match by appearance only; look around the desk first instead of going to a view pose");
        }
        if let Some(n) = near {
            r["near"] = json!({"id": n.id, "name": n.display_name(), "x_cm": cm(n.pos[0]), "y_cm": cm(n.pos[1])});
        }
        if moved_out > 0 {
            r["moved_not_counted"] = json!(moved_out);
        }
        if !maybe.is_empty() {
            // 이름 투표 2 위로만 걸린 것: 개수(total)에 넣지 않음
            r["uncertain_not_counted"] = json!(maybe);
        }
        out = Ok(r);
    });
    out
}

fn object_detail(a: &Value, s: &mut Session, w: &dyn World, fx: &mut Effects) -> Result<Value, String> {
    let id = arg_u(a, "id").ok_or("id required")?;
    let mut out = Err(String::new());
    w.with_mem(&mut |m, t| {
        out = find(m, id).map(|o| {
            let g = memory::store::grasp(o);
            let mut votes: Vec<(&String, &f32)> = o.name_votes.iter().collect();
            votes.sort_by(|a, b| b.1.total_cmp(a.1));
            let hab: Vec<Value> = o.habits().iter().take(2).map(|h| json!({"x_cm": cm(h.x), "y_cm": cm(h.y), "share": (h.share * 100.0).round() / 100.0})).collect();
            s.add_focus(o.id, &o.display_name());
            fx.highlight.push(o.id);
            json!({"id": o.id, "name": o.display_name(), "name_candidates": votes.iter().take(3).map(|(n, v)| json!([n, (**v as f64 * 100.0).round() / 100.0])).collect::<Vec<_>>(),
                "state": state_str(o.state), "x_cm": cm(o.pos[0]), "y_cm": cm(o.pos[1]), "z_cm": cm(o.pos[2]), "yaw_deg": o.yaw.to_degrees().round(),
                "size_mm": [mm(o.size[0]), mm(o.size[1]), mm(o.size[2])], "grip_width_mm": mm(grip_width(o)),
                "grasp_closing_deg": g["closing_yaw"].as_f64().unwrap_or(0.0).to_degrees().round(),
                "conf": (o.conf_now(t, &m.p) as f64 * 100.0).round() / 100.0, "last_seen_ago_s": (t - o.last_seen).max(0.0).round(),
                "observations": o.n_obs, "usual_places": hab})
        });
    });
    out
}

/// 위에서 집기 검사(폭 · 닿음). 계획 카드로도 씀
pub(crate) fn grasp_check(m: &Memory, o: &Object, w: &dyn World, l: &Loaded) -> Value {
    let rc = &l.cfg.robot;
    let g = memory::store::grasp(o);
    let width = mm(grip_width(o));
    let mut center = g["center"].as_array().map(|c| [c[0].as_f64().unwrap_or(o.pos[0]), c[1].as_f64().unwrap_or(o.pos[1]), c[2].as_f64().unwrap_or(o.pos[2])]).unwrap_or(o.pos);
    // 시뮬로 옮긴 물체: 잡기 중심도 같이 옮김
    if let Some(plan::Ov::At(p)) = plan::ov_of(o.id) {
        center[0] += p[0] - o.pos[0];
        center[1] += p[1] - o.pos[1];
    }
    let cy = g["closing_yaw"].as_f64().unwrap_or(o.yaw + std::f64::consts::FRAC_PI_2);
    let tol = rc.ik_pos_tol_mm / 1000.0;
    let at = plan::reach_top_down(w.robot(), center, cy, tol, rc.ik_tilt_tol_deg);
    let pre = plan::reach_top_down(w.robot(), [center[0], center[1], center[2] + rc.pregrasp_mm / 1000.0], cy, tol, rc.ik_tilt_tol_deg);
    let mut reasons = vec![];
    if o.state == State::Moved {
        reasons.push("object was seen gone from its last place; location unknown".to_string());
    }
    if width + rc.grip_margin_mm > rc.max_open_mm {
        reasons.push(format!("object width {width} mm + margin {} mm exceeds max gripper opening {} mm", rc.grip_margin_mm, rc.max_open_mm));
    }
    // 로봇 받침에서 잡기 중심까지 수평 거리(닿지 않음 답에 그대로)
    let reach_mm = ((center[0].powi(2) + center[1].powi(2)).sqrt() * 1000.0).round();
    if !at.ok || !pre.ok {
        reasons.push(format!("out of reach: distance {reach_mm} mm from the robot base (top-down IK pos err {} mm, tilt {}°)", at.pos_err_mm.max(pre.pos_err_mm), at.tilt_deg.max(pre.tilt_deg)));
    }
    let verdict = if o.state == State::Moved {
        "unknown_location"
    } else if width + rc.grip_margin_mm > rc.max_open_mm {
        "too_wide"
    } else if !at.ok || !pre.ok {
        "unreachable"
    } else {
        "ok"
    };
    let _ = m;
    let mut g = json!({"verdict": verdict, "feasible": verdict == "ok", "reasons": reasons, "object_width_mm": width, "max_open_mm": rc.max_open_mm,
        "open_mm": (width + 15.0).min(rc.max_open_mm), "closing_deg": cy.to_degrees().round(),
        "center_cm": [cm(center[0]), cm(center[1]), cm(center[2])], "reach_mm": reach_mm, "reach": {"grasp": at, "pregrasp_ok": pre.ok},
        "twin_check": "kinematic (IK + gripper width); physics planner not linked"});
    let id = identity_check(o, l);
    if !id.is_null() {
        g["identity"] = id;
    }
    g
}


/// 물리 계획기 답을 잡기 판정에 합침: 닿음 · 충돌 판정은 계획기 것, 폭 · 위치 모름은 우리 것.
/// 계획기 요약("ok (tilt 30°)" · "닿지 않음(거리 X mm)")을 그대로 `summary` 로
pub(crate) fn apply_twin(g: &mut Value, tw: &Value) {
    let best = tw["best"].as_i64().unwrap_or(-1);
    let cand = (best >= 0).then(|| tw["candidates"][best as usize].clone()).unwrap_or_else(|| tw["candidates"][0].clone());
    g["twin"] = json!({"summary": tw["summary"], "unreachable": tw["unreachable"], "reach_mm": tw["reach_mm"], "best": best,
        "approach_used": cand["approach_used"], "tilt_deg": cand["tilt_deg"], "status": cand["status"]});
    g["twin_check"] = tw["summary"].clone();
    if matches!(g["verdict"].as_str(), Some("too_wide") | Some("unknown_location")) {
        return;
    }
    let mut rs: Vec<Value> = g["reasons"].as_array().cloned().unwrap_or_default();
    rs.retain(|r| !r.as_str().unwrap_or("").starts_with("out of reach"));
    let verdict = if best >= 0 {
        "ok"
    } else if tw["unreachable"] == json!(true) {
        "unreachable"
    } else {
        "twin_fail"
    };
    if verdict != "ok" {
        rs.push(json!(format!("physics plan: {}", tw["summary"].as_str().unwrap_or(""))));
    }
    if let Some(r) = tw["reach_mm"].as_f64() {
        g["reach_mm"] = json!(r);
    }
    g["reasons"] = json!(rs);
    g["verdict"] = json!(verdict);
    g["feasible"] = json!(verdict == "ok");
}
/// 닮은 물체 가리기: 지금 사진의 같은 이름 후보가 기억 자리에서 look_alike_cm 넘게 떨어져 있으면 바로 믿지 않는다.
/// 크기 비(기억 대 후보, 긴 변 · 짧은 변)와 DINOv3 재식별 코사인으로 같은 물체인지 판정하고, 아니면 기억 자리부터 확인 보기를 권함
pub fn identity_check(o: &Object, l: &Loaded) -> Value {
    let rc = &l.cfg.robot;
    let mut far = vec![];
    for c in crate::world::live_candidates(&o.name) {
        let (Some(x), Some(y)) = (c["pos_m"][0].as_f64(), c["pos_m"][1].as_f64()) else { continue };
        let d = ((x - o.pos[0]).powi(2) + (y - o.pos[1]).powi(2)).sqrt();
        if d * 100.0 <= rc.look_alike_cm {
            continue;
        }
        let ratio = |i: usize| c["size_m"][i].as_f64().filter(|v| *v > 0.0).map(|v| v / o.size[i].max(1e-3));
        let size_ok = [ratio(0), ratio(1)].iter().all(|r| r.is_none_or(|r| (1.0 / rc.size_ratio_max..=rc.size_ratio_max).contains(&r)));
        let dino = c["dino_cos"].as_f64();
        let same = size_ok && dino.is_some_and(|s| s >= rc.reid_min_cos);
        far.push(json!({"live_offset_cm": cm(d), "size_ok": size_ok, "dino_cos": dino, "same_object": same}));
    }
    if far.is_empty() {
        return Value::Null;
    }
    let any_same = far.iter().any(|f| f["same_object"] == json!(true));
    json!({"live_candidates_far": far, "same_object_moved": any_same,
        "action": if any_same { "the object itself moved: re-localize it at the live position before grasping" } else { "a look-alike is visible elsewhere: look at the remembered place first (view pose), grasp only what is confirmed there" }})
}

pub(crate) fn plan_grasp(id: u32, s: &mut Session, w: &dyn World, l: &Loaded, fx: &mut Effects) -> Result<Value, String> {
    let mut out = Err(String::new());
    w.with_mem(&mut |m, _| {
        out = find(m, id).map(|o| (o.display_name(), grasp_check(m, o, w, l)));
    });
    let (name, mut g) = out?;
    // 물리 계획기(기억 잠금 밖에서: 계획기 쪽도 기억을 빌림)
    if g["verdict"] != json!("unknown_location") {
        if let Some(tw) = crate::world::twin_plan(id, None)? {
            apply_twin(&mut g, &tw);
        }
    }
    if let Some(rel) = w.gripper_grasp(id) {
        g["gripper_frame"] = json!({"contacts_m": rel["contacts"], "approach": rel["approach"], "closing_axis": rel["closing_axis"], "source": rel["source"], "age_ms": rel["age_ms"]});
    }
    if g["verdict"] == json!("unreachable") {
        if let Some(r) = g["reach_mm"].as_f64() {
            g["move_closer_cm"] = json!(((r - l.cfg.robot.reach_hint_mm) / 10.0).ceil().max(1.0));
        }
    }
    let feasible = g["feasible"].as_bool().unwrap_or(false);
    s.add_focus(id, &name);
    fx.highlight.push(id);
    let pid = s.new_plan("pick", feasible, vec![id], format!("pick O{id} {name}"), g.clone());
    g["plan_id"] = json!(pid);
    g["object"] = json!({"id": id, "name": name});
    fx.plan_cards.push(json!({"plan_id": pid, "kind": "pick", "title": format!("pick O{id} {name}"), "feasible": feasible, "verdict": g["verdict"], "reasons": g["reasons"], "summary": g["twin_check"], "object_ids": [id]}));
    Ok(g)
}

pub(crate) fn plan_move(a: &Value, s: &mut Session, w: &dyn World, l: &Loaded, fx: &mut Effects) -> Result<Value, String> {
    let id = arg_u(a, "id").ok_or("id required")?;
    let rel = arg_s(a, "relation").unwrap_or("next_to").to_string();
    let rid = arg_u(a, "ref_object_id");
    let rc = l.cfg.robot.clone();
    let clear = rc.clearance_mm / 1000.0;
    let mut out: Result<Value, String> = Err(String::new());
    w.with_mem(&mut |m, _| {
        out = (|| {
            let o = find(m, id)?;
            let grasp = grasp_check(m, o, w, l);
            let g = memory::store::grasp(o);
            let gz = g["center"][2].as_f64().unwrap_or(o.pos[2]);
            let cy = g["closing_yaw"].as_f64().unwrap_or(0.0);
            let tol = rc.ik_pos_tol_mm / 1000.0;
            let reach_ok = |c: plan::P2| plan::reach_top_down(w.robot(), [c[0], c[1], gz], cy, tol, rc.ik_tilt_tol_deg).ok;
            let (spot, tried, refv) = if rel == "shift" {
                // 방향으로 옮기기: 그 방향으로 나아가는 자리만, 막히면 더 가거나 옆으로 비킴(뒤로 가지 않음)
                let d = crate::prim::dir_of(a).ok_or("shift needs direction")?;
                let p0 = plan::pos_now(o).unwrap_or([o.pos[0], o.pos[1]]);
                let (smin, spref, smax) = match arg_f(a, "dist_mm") {
                    Some(x) => (if x <= 30.0 { (x / 2000.0).max(0.005) } else { x / 1000.0 * 0.6 }, x / 1000.0, x / 1000.0 + l.cfg.moves.search_cm / 100.0),
                    None => (0.01, 0.03, 0.05),
                };
                let sp = plan::shift_spot(m, o, p0, d, smin, spref, smax, clear, &reach_ok);
                let req = [p0[0] + d[0] * spref, p0[1] + d[1] * spref];
                let mut info = json!({"requested_cm": [cm(req[0]), cm(req[1])], "direction": [d[0], d[1]]});
                if sp.is_none() {
                    let (cl, bl) = plan::clearance(m, o, req);
                    info["blocked_by"] = json!(bl);
                    info["clearance_mm"] = json!(mm(cl.min(1.0)));
                }
                (sp, vec![], info)
            } else if rel == "at_point" {
                let (Some(x), Some(y)) = (arg_f(a, "x_cm"), arg_f(a, "y_cm")) else { return Err("at_point needs x_cm and y_cm".into()) };
                let c = [x / 100.0, y / 100.0];
                let (cl, bl) = plan::clearance(m, o, c);
                let sp = plan::Spot { c, dir: None, min_clear_m: cl, blocker: bl };
                let ok = cl >= clear && reach_ok(c);
                // 막혔거나 닿지 않으면 둘레(1 cm 걸음, search_cm 까지)에서 가장 가까운 빈 자리
                let mut found = ok.then(|| sp.clone());
                if found.is_none() {
                    let lim = (l.cfg.moves.search_cm.max(0.0)).round() as i32;
                    'ring: for r in 1..=lim {
                        for k in 0..(8 * r) {
                            let th = k as f64 / (8 * r) as f64 * std::f64::consts::TAU;
                            let q = [c[0] + 0.01 * r as f64 * th.cos(), c[1] + 0.01 * r as f64 * th.sin()];
                            // 요청 방향 성분 유지: 지금 자리에서 요청 점 쪽으로 나아가는 자리만(반대 방향 · 뒤로 가는 자리 제외)
                            if !forward_ok(o, c, q) {
                                continue;
                            }
                            let (cl2, bl2) = plan::clearance(m, o, q);
                            if cl2 >= clear && reach_ok(q) {
                                found = Some(plan::Spot { c: q, dir: None, min_clear_m: cl2, blocker: bl2 });
                                break 'ring;
                            }
                        }
                    }
                }
                (found, vec![sp], json!({"requested_cm": [x, y]}))
            } else {
                let rid = rid.ok_or("relation needs ref_object_id (find it with find_objects first)")?;
                if rid == id {
                    return Err("ref_object_id must differ from id".into());
                }
                let r = find(m, rid)?;
                if r.state == State::Moved {
                    return Err(format!("reference O{rid} was seen gone; its location is unknown"));
                }
                let dirs: Vec<plan::P2> = match plan::rel_dir(&rel) {
                    Some(d) => vec![d],
                    None => {
                        // 옆: 지금 자리에서 가까운 쪽부터 네 방향
                        let mut v = vec![[0.0, 1.0], [0.0, -1.0], [-1.0, 0.0], [1.0, 0.0]];
                        let fr = plan::centroid(&plan::footprint(r));
                        v.sort_by(|p, q| {
                            let dp = (fr[0] + p[0] * 0.05 - o.pos[0]).powi(2) + (fr[1] + p[1] * 0.05 - o.pos[1]).powi(2);
                            let dq = (fr[0] + q[0] * 0.05 - o.pos[0]).powi(2) + (fr[1] + q[1] * 0.05 - o.pos[1]).powi(2);
                            dp.total_cmp(&dq)
                        });
                        v
                    }
                };
                let (sp, tried) = plan::place_near(m, o, r, &dirs, clear, &reach_ok);
                (sp, tried, json!({"id": r.id, "name": r.display_name()}))
            };
            let grasp_ok = grasp["feasible"].as_bool().unwrap_or(false);
            let name_of = |bid: Option<u32>| bid.and_then(|b| m.objects.iter().find(|x| x.id == b)).map(|x| format!("O{} {}", x.id, x.display_name()));
            let mut reasons: Vec<String> = grasp["reasons"].as_array().cloned().unwrap_or_default().iter().filter_map(|x| x.as_str().map(String::from)).collect();
            if spot.is_none() {
                let t0 = tried.first();
                reasons.push(match t0 {
                    Some(t) if t.min_clear_m < clear => format!("no free spot: nearest blocker {} at {} mm (need {} mm clearance)", name_of(t.blocker).unwrap_or_default(), mm(t.min_clear_m), rc.clearance_mm),
                    _ => "no reachable free spot for that relation".into(),
                });
            }
            let feasible = grasp_ok && spot.is_some();
            let verdict = if !grasp_ok { format!("grasp_{}", grasp["verdict"].as_str().unwrap_or("fail")) } else if spot.is_none() { "no_place".into() } else { "ok".into() };
            let to = spot.as_ref().map(|sp| json!([cm(sp.c[0]), cm(sp.c[1])]));
            let side = spot.as_ref().and_then(|sp| sp.dir).map(plan::dir_name);
            let steps = spot.as_ref().map(|sp| {
                vec![format!("pick O{id} top-down at ({}, {}) cm, open {} mm", cm(o.pos[0]), cm(o.pos[1]), grasp["open_mm"]), "lift 6 cm".into(),
                    format!("carry to ({}, {}) cm keeping yaw {}°", cm(sp.c[0]), cm(sp.c[1]), o.yaw.to_degrees().round()), "lower and release".into(), "retreat up".into()]
            });
            let move_cm = spot.as_ref().map(|sp| cm(((sp.c[0] - o.pos[0]).powi(2) + (sp.c[1] - o.pos[1]).powi(2)).sqrt()));
            Ok(json!({"object": {"id": id, "name": o.display_name()}, "relation": rel, "resolved_side": side, "ref": refv, "feasible": feasible, "verdict": verdict, "reasons": reasons,
                "from_cm": [cm(o.pos[0]), cm(o.pos[1])], "to_cm": to, "move_distance_cm": move_cm,
                "min_clearance_mm": spot.as_ref().map(|sp| mm(sp.min_clear_m.min(1.0))), "nearest_neighbor": spot.as_ref().and_then(|sp| name_of(sp.blocker)),
                "grasp": {"verdict": grasp["verdict"], "object_width_mm": grasp["object_width_mm"], "open_mm": grasp["open_mm"], "reach_mm": grasp["reach_mm"]},
                "steps": steps, "twin_check": "kinematic (IK at pick and place) + footprint clearance; physics planner not linked"}))
        })();
    });
    let mut v = out?;
    // 물리 계획기로 집기 → 옮기기 → 놓기를 한 번 더(기억 잠금 밖). 폭 · 자리 없음은 우리 판정, 닿음 · 충돌은 계획기 판정
    let gv = v["grasp"]["verdict"].as_str().unwrap_or("").to_string();
    if gv != "too_wide" && gv != "unknown_location" {
        let to = v["to_cm"].as_array().and_then(|a| Some([a.first()?.as_f64()? / 100.0, a.get(1)?.as_f64()? / 100.0]));
        if let Some(tw) = crate::world::twin_plan(id, to)? {
            let mut g = json!({"verdict": "ok", "reasons": [], "feasible": true});
            apply_twin(&mut g, &tw);
            v["twin"] = g["twin"].clone();
            v["twin_check"] = g["twin_check"].clone();
            if let Some(r) = g["reach_mm"].as_f64() {
                v["grasp"]["reach_mm"] = json!(r);
            }
            let mut rs: Vec<Value> = v["reasons"].as_array().cloned().unwrap_or_default();
            rs.retain(|r| !r.as_str().unwrap_or("").starts_with("out of reach"));
            if g["feasible"] == json!(true) {
                if gv == "unreachable" {
                    v["grasp"]["verdict"] = json!("ok");
                }
                if to.is_some() {
                    v["feasible"] = json!(true);
                    v["verdict"] = json!("ok");
                }
            } else {
                v["feasible"] = json!(false);
                v["verdict"] = json!(if g["verdict"] == json!("unreachable") { "unreachable" } else { "twin_fail" });
                rs.extend(g["reasons"].as_array().cloned().unwrap_or_default());
            }
            v["reasons"] = json!(rs);
        }
    }
    if v["verdict"] == json!("unreachable") || v["grasp"]["verdict"] == json!("unreachable") {
        if let Some(r) = v["grasp"]["reach_mm"].as_f64() {
            v["move_closer_cm"] = json!(((r - l.cfg.robot.reach_hint_mm) / 10.0).ceil().max(1.0));
        }
    }
    let feasible = v["feasible"].as_bool().unwrap_or(false);
    let mut ids = vec![id];
    if let Some(r) = v["ref"]["id"].as_u64() {
        ids.push(r as u32);
    }
    let title = format!("move O{id} {} → {}{}", v["object"]["name"].as_str().unwrap_or(""), v["resolved_side"].as_str().unwrap_or(&rel),
        v["ref"]["name"].as_str().map(|n| format!(" {n}")).unwrap_or_default());
    for &i in ids.iter().rev() {
        let nm = if i == id { v["object"]["name"].as_str() } else { v["ref"]["name"].as_str() };
        s.add_focus(i, nm.unwrap_or(""));
    }
    fx.highlight.extend(&ids);
    let pid = s.new_plan("move", feasible, ids.clone(), title.clone(), v.clone());
    v["plan_id"] = json!(pid);
    fx.plan_cards.push(json!({"plan_id": pid, "kind": "move", "title": title, "feasible": feasible, "verdict": v["verdict"], "reasons": v["reasons"],
        "from_cm": v["from_cm"], "to_cm": v["to_cm"], "steps": v["steps"], "summary": v["twin_check"], "object_ids": ids}));
    Ok(v)
}

fn is_kind(o: &Object, names: &[String]) -> bool {
    let n = o.display_name().to_lowercase();
    let base = o.name.to_lowercase();
    names.iter().any(|k| base == *k || n == *k || o.label.as_ref().is_some_and(|lb| lb.to_lowercase().contains(k.as_str())))
}

fn write_text(a: &Value, s: &mut Session, w: &dyn World, l: &Loaded, fx: &mut Effects) -> Result<Value, String> {
    let wc = l.cfg.write.clone();
    let text = arg_s(a, "text").unwrap_or("").trim().to_string();
    let n = text.chars().filter(|c| !c.is_whitespace()).count();
    if n == 0 {
        return Err("text is empty".into());
    }
    let size_req = arg_f(a, "size_mm");
    let mut out: Result<Value, String> = Err(String::new());
    w.with_mem(&mut |m, t| {
        let mut size = size_req.unwrap_or(wc.default_size_mm);
        out = (|| {
            let pick = |id: Option<u32>, names: &[String]| -> Result<Option<&Object>, String> {
                match id {
                    Some(i) => find(m, i).map(Some),
                    None => {
                        let mut v: Vec<&Object> = m.objects.iter().filter(|o| o.confirmed && o.state != State::Moved && is_kind(o, names)).collect();
                        v.sort_by(|x, y| y.conf_now(t, &m.p).total_cmp(&x.conf_now(t, &m.p)));
                        Ok(v.first().copied())
                    }
                }
            };
            let pen = pick(arg_u(a, "pen_id"), &l.lex.pens)?;
            let paper = pick(arg_u(a, "paper_id"), &l.lex.papers)?;
            let mut reasons = vec![];
            let mut need = vec![];
            if pen.is_none() {
                need.push("pen");
                reasons.push("no pencil/pen in memory".to_string());
            }
            if paper.is_none() {
                need.push("paper");
                reasons.push("no paper in memory".to_string());
            }
            if n > wc.max_chars {
                reasons.push(format!("text has {n} characters; max {}", wc.max_chars));
            }
            // 크기를 말하지 않았으면 종이에 맞는 가장 큰 크기(기본값 이하)
            if let (None, Some(p)) = (size_req, paper) {
                let (pl, pw) = (p.size[0] * 1000.0, p.size[1] * 1000.0);
                let max_size = ((pl - 2.0 * wc.paper_margin_mm) / (n as f64 * 0.9)).min(pw - 2.0 * wc.paper_margin_mm).floor();
                size = wc.default_size_mm.min(max_size).max(wc.min_size_mm);
            }
            if size < wc.min_size_mm || size > wc.max_size_mm {
                reasons.push(format!("size {size} mm outside {}–{} mm", wc.min_size_mm, wc.max_size_mm));
            }
            let mut warnings: Vec<String> = vec![];
            let mut fit = Value::Null;
            if let Some(p) = paper {
                // 글자 폭 ≈ 크기 × 0.9, 줄 하나
                let need_w = n as f64 * size * 0.9 + 2.0 * wc.paper_margin_mm;
                let need_h = size + 2.0 * wc.paper_margin_mm;
                let (pl, pw) = (p.size[0] * 1000.0, p.size[1] * 1000.0);
                let max_size = ((pl - 2.0 * wc.paper_margin_mm) / (n as f64 * 0.9)).min(pw - 2.0 * wc.paper_margin_mm).floor();
                let fits = need_w <= pl && need_h <= pw;
                if !fits {
                    reasons.push(format!("{n} chars at {size} mm need {}×{} mm; paper O{} is {}×{} mm (max size {} mm)", need_w.round(), need_h.round(), p.id, pl.round(), pw.round(), max_size.max(0.0)));
                }
                fit = json!({"paper_mm": [pl.round(), pw.round()], "text_box_mm": [need_w.round(), need_h.round()], "fits": fits, "max_size_mm": max_size.max(0.0)});
            }
            let pen_g = pen.map(|o| grasp_check(m, o, w, l));
            if let Some(g) = &pen_g {
                if !g["feasible"].as_bool().unwrap_or(false) {
                    reasons.push(format!("pen grasp: {}", g["verdict"].as_str().unwrap_or("fail")));
                }
            }
            // 쓰는 자리: 종이 안(여백 안)에서 로봇에 가장 가까운 점
            let paper_reach = paper.map(|p| {
                let r = (p.pos[0].powi(2) + p.pos[1].powi(2)).sqrt().max(1e-6);
                let back = (p.size[1] / 2.0 - wc.paper_margin_mm / 1000.0 - size / 2000.0).max(0.0);
                let at = [p.pos[0] - p.pos[0] / r * back, p.pos[1] - p.pos[1] / r * back, p.pos[2] + 0.01];
                plan::reach_top_down(w.robot(), at, 0.0, l.cfg.robot.ik_pos_tol_mm / 1000.0, l.cfg.robot.ik_tilt_tol_deg)
            });
            // 쓰는 자세(연필 기울기)는 쓰기 스킬이 정함: 위에서 닿지 않으면 경고만
            if paper_reach.as_ref().is_some_and(|r| !r.ok) {
                warnings.push("paper is beyond the straight top-down reach; the writing skill checks a tilted pencil".into());
            }
            let feasible = reasons.is_empty();
            let nm = |o: Option<&Object>| o.map(|o| json!({"id": o.id, "name": o.display_name(), "x_cm": cm(o.pos[0]), "y_cm": cm(o.pos[1])}));
            let steps = match (pen, paper) {
                (Some(pe), Some(pa)) => json!([format!("find pen O{} and paper O{}", pe.id, pa.id), format!("pick pen O{} (grip {} mm)", pe.id, mm(grip_width(pe))),
                    format!("move above paper O{} at ({}, {}) cm", pa.id, cm(pa.pos[0]), cm(pa.pos[1])), format!("write \"{text}\" ({n} chars, {size} mm)"), format!("place pen back at ({}, {}) cm", cm(pe.pos[0]), cm(pe.pos[1]))]),
                _ => Value::Null,
            };
            let skill_req = match (pen, paper) {
                (Some(pe), Some(pa)) => json!({"text": text, "size_mm": size, "paper": crate::skill::paper_pose(pa), "pencil": crate::skill::pencil_pose(pe), "sim_check": true}),
                _ => Value::Null,
            };
            Ok(json!({"text": text, "chars": n, "size_mm": size, "pen": nm(pen), "paper": nm(paper), "need": need, "feasible": feasible, "reasons": reasons,
                "fit": fit, "pen_grasp": pen_g.map(|g| json!({"verdict": g["verdict"], "object_width_mm": g["object_width_mm"]})), "steps": steps, "warnings": warnings, "_skill_req": skill_req}))
        })();
    });
    let mut v = out?;
    // 획 생성 · 압력 · 트윈 검사는 쓰기 스킬(skillarm-write-server) 계획 API: 연필 · 종이가 정해지고 우리 검사가 통과했을 때만 부름
    let req = v.as_object_mut().and_then(|m| m.remove("_skill_req")).unwrap_or(Value::Null);
    let call = if req.is_null() || v["feasible"] != json!(true) { None } else { w.write_skill(&req) };
    v["skill_plan"] = match call {
        Some(Ok(p)) => {
            if p["feasible"] == json!(false) || p["ok"] == json!(false) {
                v["feasible"] = json!(false);
                let mut rs = v["reasons"].as_array().cloned().unwrap_or_default();
                for i in p["issues"].as_array().cloned().unwrap_or_default() {
                    rs.push(json!(format!("writing skill: {}", i.as_str().map(String::from).unwrap_or(i.to_string()))));
                }
                v["reasons"] = json!(rs);
            }
            json!({"status": "planned", "skill_plan_id": p["plan_id"], "feasible": p["feasible"], "issues": p["issues"], "est_duration_s": p["est_duration_s"], "regrasp": p["regrasp"], "precheck_ms": p["precheck_ms"], "preview_png": p["preview_png"]})
        }
        Some(Err(e)) => json!({"status": "error", "error": e}),
        None => json!({"status": "skill_not_linked", "note": "strokes, pressure and twin precheck come from the writing skill planner"}),
    };
    let feasible = v["feasible"].as_bool().unwrap_or(false);
    let mut ids = vec![];
    for k in ["pen", "paper"] {
        if let Some(i) = v[k]["id"].as_u64() {
            ids.push(i as u32);
            s.add_focus(i as u32, v[k]["name"].as_str().unwrap_or(""));
        }
    }
    fx.highlight.extend(&ids);
    let title = format!("write \"{}\" ({} mm)", v["text"].as_str().unwrap_or(""), v["size_mm"]);
    let pid = s.new_plan("write", feasible, ids.clone(), title.clone(), v.clone());
    v["plan_id"] = json!(pid);
    fx.plan_cards.push(json!({"plan_id": pid, "kind": "write", "title": title, "feasible": feasible, "verdict": if feasible { "ok" } else { "blocked" },
        "reasons": v["reasons"], "steps": v["steps"], "object_ids": ids, "preview": v["skill_plan"]["preview_png"]}));
    Ok(v)
}

fn execute_plan(pid: &str, s: &mut Session, w: &dyn World, l: &Loaded) -> Result<Value, String> {
    let p = s.plans.get(pid).cloned().ok_or_else(|| format!("no plan {pid} in this session"))?;
    if !p.feasible {
        return Err(format!("plan {pid} is not feasible: {}", p.detail["reasons"]));
    }
    s.pending_plan = Some(pid.to_string());
    let e = json!({"t": crate::world::now(), "kind": p.kind, "plan_id": pid, "session": s.id, "title": p.title, "object_ids": p.object_ids, "status": "awaiting_confirmation", "source": "pam-agent"});
    let mut e = e;
    if !p.detail["twin"].is_null() {
        e["approach_used"] = p.detail["twin"]["approach_used"].clone();
        e["tilt_deg"] = p.detail["twin"]["tilt_deg"].clone();
    }
    let ok = crate::world::append_intent(&w.intents_path(), &e);
    Ok(json!({"status": "needs_user_confirmation", "plan_id": pid, "recorded": ok, "execute_enabled": l.cfg.execute.enabled,
        "note": "the user must press Confirm in the viewer; this tool never moves the arm"}))
}

/// 확인 버튼: 확인한 의도를 기록(skillarm 이 읽는 꼴: pick · place · write). 팔 명령은 없음
pub fn confirm(pid: &str, s: &mut Session, w: &dyn World, l: &Loaded) -> Result<Value, String> {
    let p = s.plans.get(pid).cloned().ok_or_else(|| format!("no plan {pid}"))?;
    if !p.feasible {
        return Err(format!("plan {pid} is not feasible"));
    }
    let d = &p.detail;
    let mut e = json!({"t": crate::world::now(), "plan_id": pid, "session": s.id, "title": p.title, "source": "pam-agent",
        "status": if l.cfg.execute.enabled { "requested" } else { "confirmed_dry_run" }});
    match p.kind.as_str() {
        "pick" => {
            e["kind"] = json!("pick");
            e["id"] = json!(p.object_ids[0]);
        }
        "move" => {
            e["kind"] = json!("place");
            e["id"] = json!(p.object_ids[0]);
            e["x"] = json!(d["to_cm"][0].as_f64().map(|x| x / 100.0));
            e["y"] = json!(d["to_cm"][1].as_f64().map(|x| x / 100.0));
        }
        "survey" => {
            // arm.rs 찾기 의도: 물체 번호만(보기 자세 격자는 PAM 이 만듦)
            e["kind"] = json!("survey");
            e["id"] = json!(p.object_ids[0]);
        }
        "push" => {
            // arm.rs push 의도: 물체 · 시작 · 끝 자리(m) · 방향(단위) · 거리(m). 닫은 집게로 물체 뒤에서 밀기
            e["kind"] = json!("push");
            e["id"] = json!(p.object_ids[0]);
            let f = [d["from_cm"][0].as_f64().unwrap_or(0.0) / 100.0, d["from_cm"][1].as_f64().unwrap_or(0.0) / 100.0];
            let t = [d["to_cm"][0].as_f64().unwrap_or(0.0) / 100.0, d["to_cm"][1].as_f64().unwrap_or(0.0) / 100.0];
            let n = ((t[0] - f[0]).powi(2) + (t[1] - f[1]).powi(2)).sqrt().max(1e-6);
            e["from"] = json!(f);
            e["to"] = json!(t);
            e["dir"] = json!([(t[0] - f[0]) / n, (t[1] - f[1]) / n]);
            e["dist_m"] = json!((n * 1000.0).round() / 1000.0);
        }
        k => {
            e["kind"] = json!(k);
            e["detail"] = json!({"text": d["text"], "size_mm": d["size_mm"], "pen": d["pen"], "paper": d["paper"]});
        }
    }
    // 물리 계획기가 실제로 쓴 접근 방향 · 기울기(실행은 이 방향으로)
    if !d["twin"].is_null() {
        e["approach_used"] = d["twin"]["approach_used"].clone();
        e["tilt_deg"] = d["twin"]["tilt_deg"].clone();
        e["twin_summary"] = d["twin"]["summary"].clone();
    }
    let ok = crate::world::append_intent(&w.intents_path(), &e);
    if s.pending_plan.as_deref() == Some(pid) {
        s.pending_plan = None;
    }
    Ok(json!({"ok": ok, "intent": e}))
}

fn scene_summary(a: &Value, w: &dyn World, l: &Loaded) -> Result<Value, String> {
    let k = arg_u(a, "max_objects").unwrap_or(12).clamp(0, 40) as usize;
    let mut out = Err(String::new());
    w.with_mem(&mut |m, t| {
        let mut objs: Vec<&Object> = m.objects.iter().filter(|o| o.confirmed).collect();
        objs.sort_by(|a, b| b.conf_now(t, &m.p).total_cmp(&a.conf_now(t, &m.p)));
        let mut by_state: BTreeMap<&str, usize> = BTreeMap::new();
        let mut by_name: BTreeMap<String, usize> = BTreeMap::new();
        for o in &objs {
            *by_state.entry(state_str(o.state)).or_default() += 1;
            if o.state != State::Moved {
                *by_name.entry(o.display_name()).or_default() += 1;
            }
        }
        let present = objs.iter().filter(|o| o.state != State::Moved).count();
        let list: Vec<Value> = objs.iter().filter(|o| o.state != State::Moved).take(k)
            .map(|o| json!({"id": o.id, "name": o.display_name(), "x_cm": cm(o.pos[0]), "y_cm": cm(o.pos[1]), "graspable": graspable(o, l)})).collect();
        out = Ok(json!({"total_present": present, "total_in_memory": objs.len(), "by_state": by_state, "by_name": by_name,
            "graspable_present": objs.iter().filter(|o| o.state != State::Moved && graspable(o, l)).count(),
            "uncertain_names": objs.iter().filter(|o| o.state != State::Moved && o.display_name().starts_with('?')).count(),
            "note": "names starting with ? are uncertain (top two name votes)", "objects": list}));
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn twin_summary_decides_reach() {
        // 계획기 통과: 우리 IK 의 닿지 않음 이유를 지우고 계획기 요약 · 접근 방향을 씀
        let mut g = json!({"verdict": "unreachable", "feasible": false, "reasons": ["out of reach: distance 340 mm"], "reach_mm": 340.0});
        let tw = json!({"best": 1, "summary": "ok (tilt 30°)", "unreachable": false, "reach_mm": 340.0,
            "candidates": [{"status": "ik_fail"}, {"status": "ok", "approach_used": [0.5, 0.0, -0.866], "tilt_deg": 30.0}]});
        apply_twin(&mut g, &tw);
        assert_eq!(g["verdict"], "ok");
        assert_eq!(g["feasible"], true);
        assert_eq!(g["twin"]["tilt_deg"], 30.0);
        assert_eq!(g["reasons"].as_array().unwrap().len(), 0);
        // 계획기 닿지 않음
        let mut g = json!({"verdict": "ok", "feasible": true, "reasons": []});
        let tw = json!({"best": -1, "summary": "닿지 않음(거리 545 mm)", "unreachable": true, "reach_mm": 545.0, "candidates": [{"status": "unreachable"}]});
        apply_twin(&mut g, &tw);
        assert_eq!(g["verdict"], "unreachable");
        assert_eq!(g["reach_mm"], 545.0);
        // 폭이 넓으면 우리 판정 유지
        let mut g = json!({"verdict": "too_wide", "feasible": false, "reasons": ["wide"]});
        apply_twin(&mut g, &tw);
        assert_eq!(g["verdict"], "too_wide");
    }
}

/// 막힌 점 c 대신 고른 자리 q 가 요청한 움직임(지금 자리 → c)의 방향을 지키는가: 그 방향 성분이 요청 거리의 30 % 이상.
/// 요청 움직임이 5 mm 미만(제자리 근처)이면 제한 없음
pub(crate) fn forward_ok(o: &Object, c: plan::P2, q: plan::P2) -> bool {
    let p0 = plan::pos_now(o).unwrap_or([o.pos[0], o.pos[1]]);
    let (dx, dy) = (c[0] - p0[0], c[1] - p0[1]);
    let n = (dx * dx + dy * dy).sqrt();
    if n < 0.005 {
        return true;
    }
    ((q[0] - p0[0]) * dx + (q[1] - p0[1]) * dy) / n >= 0.3 * n
}
