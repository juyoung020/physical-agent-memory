//! 범용 기본 동작 도구: look · pick · place · push · move_to · gripper.
//! 각 도구 = 사전 검증(발자국 틈 · IK · 물리 계획기 3 초 제한) → 실행 → 사후 검증, 결과는 숫자 + 실패 코드.
//! 실행은 기본 dry-run(시뮬): 세션의 시뮬 장면(쥔 물체 · 옮긴 자리)을 바꾸고 다음 도구가 그것을 본다.
//! 실팔은 `[execute] enabled = true` 일 때만 "needs_confirmation" 으로 멈추고 사용자 확인을 기다린다(팔 연결 훅 `set_arm_hook`).
//!
//! 실패 코드: ok · not_found · unknown_location · hand_full · hand_empty · too_wide · unreachable · collision ·
//! blocked_by · no_place · placed_off · dropped · timeout · needs_confirmation
use crate::config::Loaded;
use crate::plan::{self, P2};
use crate::state::Session;
use crate::tools::{Effects, apply_twin, arg_f, arg_s, arg_u, brief, cm, find, grasp_check, grip_width, mm};
use crate::world::World;
use memory::{Memory, Object, State};
use serde_json::{Value, json};

/// 실물에서 예상 위험(숫자): 집게 기준 자리 오차 대비 턱 여유. LLM 이 신중히 고르게
fn risk(o: &Object, l: &Loaded) -> Value {
    let rc = &l.cfg.robot;
    let w = mm(grip_width(o));
    let per_side = ((rc.max_open_mm - w) / 2.0).max(0.0);
    let err = rc.grip_rel_err_mm;
    let ratio = per_side / err.max(1e-6);
    let level = if ratio >= 1.5 { "low" } else if ratio >= 0.8 { "medium" } else { "high" };
    json!({"grip_rel_err_mm": err, "jaw_clearance_per_side_mm": (per_side * 10.0).round() / 10.0, "clearance_to_error": (ratio * 100.0).round() / 100.0, "level": level})
}

fn sim_result(s: &mut Session, tool: &str, code: &str, mut v: Value) -> Value {
    s.sim.log.push((tool.to_string(), code.to_string()));
    v["code"] = json!(code);
    v["sim"] = json!(true);
    v["scene"] = s.sim.summary();
    v
}

/// 실팔이 켜져 있으면 확인 카드로 멈춤(팔 명령은 확인 뒤 훅이)
/// 실팔이 켜져 있으면 확인 카드를 남김(뷰어 Confirm → arm.rs 가 그 의도를 실행). 시뮬 실행은 그대로 계속
fn real_card(s: &mut Session, l: &Loaded, fx: &mut Effects, kind: &str, ids: Vec<u32>, title: String, detail: &Value) -> Option<Value> {
    if !l.cfg.execute.enabled {
        return None;
    }
    let pid = s.new_plan(kind, true, ids.clone(), title.clone(), detail.clone());
    fx.plan_cards.push(json!({"plan_id": pid, "kind": kind, "title": title, "feasible": true, "verdict": "ok", "reasons": [], "summary": detail["twin_check"], "to_cm": detail["to_cm"], "object_ids": ids, "real": true}));
    Some(json!({"plan_id": pid, "status": "needs_confirmation", "note": "the arm runs this step after the user presses Confirm on the card"}))
}

/// look(id | x_cm, y_cm, r_cm): 그 영역의 물체(시뮬 반영)와 확인 보기 자세. 실팔이면 관찰 요청 훅
pub fn look(a: &Value, s: &mut Session, w: &dyn World, l: &Loaded, fx: &mut Effects) -> Result<Value, String> {
    let r = arg_f(a, "r_cm").unwrap_or(8.0) / 100.0;
    let mut out = Err(String::new());
    w.with_mem(&mut |m, t| {
        out = (|| {
            let c: P2 = match arg_u(a, "id") {
                Some(id) => {
                    let o = find(m, id)?;
                    plan::pos_now(o).unwrap_or([o.pos[0], o.pos[1]])
                }
                None => [arg_f(a, "x_cm").ok_or("look needs id or x_cm, y_cm")? / 100.0, arg_f(a, "y_cm").ok_or("look needs id or x_cm, y_cm")? / 100.0],
            };
            let mut objs: Vec<(f64, Value)> = m
                .objects
                .iter()
                .filter(|o| o.confirmed && o.state != State::Moved)
                .filter_map(|o| {
                    let p = plan::pos_now(o)?;
                    let d = ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2)).sqrt();
                    (d <= r).then(|| {
                        let mut b = brief(m, o, t, l);
                        b["dist_cm"] = json!(cm(d));
                        (d, b)
                    })
                })
                .collect();
            objs.sort_by(|x, y| x.0.total_cmp(&y.0));
            let view = w.robot().view_ik([c[0], c[1], kin::DESK_Z], &[0.0, -0.1, 0.3, 1.2, 0.0]).filter(|v| v.pos_err_m < 0.02).map(|v| json!({"joints_rad": v.joints.map(|x| (x * 1e3).round() / 1e3)}));
            Ok(json!({"center_cm": [cm(c[0]), cm(c[1])], "r_cm": cm(r), "objects": objs.into_iter().map(|x| x.1).collect::<Vec<_>>(), "view_pose": view,
                "observed": false, "note": "dry-run: memory (with simulated changes) as of now; on the real arm this moves the camera and waits for a fresh confident observation"}))
        })();
    });
    let mut v = out?;
    // 실팔 찾기(survey): 이 물체가 옮겨짐 · 2 분 넘게 못 봄이면 손 닿는 책상을 보기 자세 격자로 훑어 찾는 확인 카드(arm.rs Task::Survey)
    if let Some(id) = arg_u(a, "id") {
        let mut lost = false;
        w.with_mem(&mut |m, t| {
            lost = find(m, id).is_ok_and(|o| o.state == State::Moved || t - o.last_seen > 120.0);
        });
        if lost {
            if let Some(card) = real_card(s, l, fx, "survey", vec![id], format!("survey: find O{id} on the desk"), &v) {
                v["real_card"] = card;
                v["survey"] = json!("the arm sweeps view poses over the reachable desk and stops when PAM re-identifies the object (name, size, appearance)");
            }
        }
    }
    // 실팔 마지막 실행 결과(있으면): 결과 코드로 복구 판단
    if let Some(rr) = crate::world::last_real_run() {
        v["last_real_run"] = json!({"plan_id": rr["plan_id"], "code": crate::world::real_code(&rr), "stage": rr["stage"], "error": rr["error"], "grip_ticks": rr["result"]["grip_ticks"], "target_error_mm": rr["result"]["target_error_mm"], "attempts": rr["result"]["attempts"]});
    }
    for o in v["objects"].as_array().into_iter().flatten().take(4) {
        if let Some(id) = o["id"].as_u64() {
            fx.highlight.push(id as u32);
        }
    }
    Ok(sim_result(s, "look", "ok", v))
}

/// pick(id, check_only): 폭 · IK · 물리 계획기 → 시뮬로 쥠
pub fn pick(a: &Value, s: &mut Session, w: &dyn World, l: &Loaded, fx: &mut Effects) -> Result<Value, String> {
    let id = arg_u(a, "id").ok_or("id required")?;
    let check_only = a["check_only"].as_bool().unwrap_or(false);
    if let Some(h) = s.sim.held {
        if !check_only {
            return Ok(sim_result(s, "pick", "hand_full", json!({"held": h, "hint": "place or open the gripper first"})));
        }
    }
    let mut out: Result<(String, Value, Value, bool), String> = Err(String::new());
    w.with_mem(&mut |m, _| {
        out = find(m, id).map(|o| (o.display_name(), grasp_check(m, o, w, l), risk(o, l), plan::ov_of(o.id).is_some()));
    });
    let (name, mut g, rk, sim_moved) = out?;
    // 물리 계획기는 실제 책상 장면을 봄: 시뮬로 옮긴 물체면 IK 판정만
    if g["verdict"] != json!("unknown_location") && !sim_moved {
        if let Some(tw) = crate::world::twin_plan(id, None)? {
            apply_twin(&mut g, &tw);
        }
    }
    g["object"] = json!({"id": id, "name": name});
    g["risk_real"] = rk;
    s.add_focus(id, &name);
    fx.highlight.push(id);
    let verdict = g["verdict"].as_str().unwrap_or("").to_string();
    if check_only || verdict != "ok" {
        let feasible = verdict == "ok";
        let pid = s.new_plan("pick", feasible, vec![id], format!("pick O{id} {name}"), g.clone());
        g["plan_id"] = json!(pid);
        fx.plan_cards.push(json!({"plan_id": pid, "kind": "pick", "title": format!("pick O{id} {name}"), "feasible": feasible, "verdict": verdict, "reasons": g["reasons"], "summary": g["twin_check"], "object_ids": [id], "confirmable": !l.cfg.execute.enabled}));
        let code = if check_only && feasible { "ok" } else { verdict.as_str() };
        let mut r = sim_result(s, "pick", code, g);
        r["executed"] = json!(false);
        return Ok(r);
    }
    // 실팔: 집기만 할 때의 카드(뒤에 놓기를 하면 그 카드가 집기 + 놓기를 함께 함)
    if let Some(card) = real_card(s, l, fx, "pick", vec![id], format!("pick O{id} {name}"), &g) {
        g["real_card"] = card;
    }
    // dry-run 실행 + 사후 검증(시뮬): 집게가 물체 폭에서 멈춤 = 잡음
    s.sim.held = Some(id);
    s.sim.gripper_closed = true;
    s.sim.gripper_mm = g["object_width_mm"].as_f64().unwrap_or(0.0);
    g["post"] = json!({"gripper_stopped_mm": g["object_width_mm"], "grasped": true, "check": "sim: gripper stops at the object width (fully closed = empty)"});
    fx.plan_cards.push(json!({"plan_id": null, "kind": "pick", "title": format!("picked O{id} {name} (sim)"), "feasible": true, "verdict": "ok", "executed_sim": true, "summary": g["twin_check"], "object_ids": [id]}));
    g["executed"] = json!(true);
    Ok(sim_result(s, "pick", "ok", g))
}

/// 놓을 자리: 점(막히면 둘레 search_cm 안 빈 자리) 또는 관계(기준 물체 발자국 가장자리 + 틈)
fn place_spot(m: &Memory, o: &Object, a: &Value, w: &dyn World, l: &Loaded) -> Result<(Option<plan::Spot>, Value), String> {
    let rc = &l.cfg.robot;
    let clear = rc.clearance_mm / 1000.0;
    let g = memory::store::grasp(o);
    let gz = g["center"][2].as_f64().unwrap_or(o.pos[2]);
    let cy = g["closing_yaw"].as_f64().unwrap_or(0.0);
    let tol = rc.ik_pos_tol_mm / 1000.0;
    let reach_ok = |c: P2| plan::reach_top_down(w.robot(), [c[0], c[1], gz], cy, tol, rc.ik_tilt_tol_deg).ok;
    let rel = arg_s(a, "relation").unwrap_or("at_point");
    if rel == "shift" {
        // 방향으로 옮기기: 지금 자리에서 그 방향으로만(뒤로 가는 자리 없음). dist_mm 없으면 1–5 cm(가까운 3 cm 쪽부터)
        let d = dir_of(a).ok_or("shift needs direction (left|right|toward_robot|away) or angle_deg")?;
        let p0 = plan::pos_now(o).unwrap_or([o.pos[0], o.pos[1]]);
        let (smin, spref, smax) = match arg_f(a, "dist_mm") {
            // 작은 거리(≤ 3 cm, "살짝")는 5 mm 부터 허용, 큰 거리는 60 % 부터
            Some(x) => (if x <= 30.0 { (x / 2000.0).max(0.005) } else { x / 1000.0 * 0.6 }, x / 1000.0, x / 1000.0 + l.cfg.moves.search_cm / 100.0),
            None => (0.01, 0.03, 0.05),
        };
        let sp = plan::shift_spot(m, o, p0, d, smin, spref, smax, clear, &reach_ok);
        let req = [p0[0] + d[0] * spref, p0[1] + d[1] * spref];
        let mut info = json!({"from_cm": [cm(p0[0]), cm(p0[1])], "direction": [d[0], d[1]], "requested_mm": (spref * 1000.0).round(), "requested_cm": [cm(req[0]), cm(req[1])]});
        if sp.is_none() {
            // 그 방향이 막힘: 무엇이 막는지(밀거나 옮겨 치우면 됨)
            let (cl, bl) = plan::clearance(m, o, req);
            info["blocked_by"] = json!(bl);
            info["clearance_mm"] = json!(mm(cl.min(1.0)));
            info["hint"] = json!("push or move blocked_by out of the way in the same direction, then place again");
        }
        return Ok((sp, info));
    }
    if rel == "at_point" {
        let (Some(x), Some(y)) = (arg_f(a, "x_cm"), arg_f(a, "y_cm")) else { return Err("place needs x_cm, y_cm or a relation with ref_object_id".into()) };
        let c = [x / 100.0, y / 100.0];
        let (cl, bl) = plan::clearance(m, o, c);
        if cl >= clear && reach_ok(c) {
            return Ok((Some(plan::Spot { c, dir: None, min_clear_m: cl, blocker: bl }), json!({"requested_cm": [x, y]})));
        }
        let lim = l.cfg.moves.search_cm.max(0.0).round() as i32;
        for r in 1..=lim {
            for k in 0..(8 * r) {
                let th = k as f64 / (8 * r) as f64 * std::f64::consts::TAU;
                let q = [c[0] + 0.01 * r as f64 * th.cos(), c[1] + 0.01 * r as f64 * th.sin()];
                if !crate::tools::forward_ok(o, c, q) {
                    continue;
                }
                let (cl2, bl2) = plan::clearance(m, o, q);
                if cl2 >= clear && reach_ok(q) {
                    return Ok((Some(plan::Spot { c: q, dir: None, min_clear_m: cl2, blocker: bl2 }), json!({"requested_cm": [x, y], "adjusted": true})));
                }
            }
        }
        return Ok((None, json!({"requested_cm": [x, y], "blocker": bl, "clearance_mm": mm(cl), "reachable": reach_ok(c)})));
    }
    let rid = arg_u(a, "ref_object_id").ok_or("relation needs ref_object_id")?;
    let r = find(m, rid)?;
    if plan::pos_now(r).is_none() {
        return Err(format!("O{rid} is in the gripper"));
    }
    let dirs: Vec<P2> = match plan::rel_dir(rel) {
        Some(d) => vec![d],
        None => vec![[0.0, 1.0], [0.0, -1.0], [-1.0, 0.0], [1.0, 0.0]],
    };
    let (sp, tried) = plan::place_near(m, o, r, &dirs, clear, &reach_ok);
    Ok((sp, json!({"ref": {"id": rid, "name": r.display_name()}, "relation": rel, "tried": tried.len()})))
}

/// place(x_cm, y_cm | relation + ref_object_id, check_only): 쥔 물체를 놓음
pub fn place(a: &Value, s: &mut Session, w: &dyn World, l: &Loaded, fx: &mut Effects) -> Result<Value, String> {
    let check_only = a["check_only"].as_bool().unwrap_or(false);
    let Some(h) = s.sim.held.or_else(|| check_only.then(|| arg_u(a, "id")).flatten()) else {
        return Ok(sim_result(s, "place", "hand_empty", json!({"hint": "pick an object first"})));
    };
    let mut out: Result<(String, Option<plan::Spot>, Value, [f64; 3]), String> = Err(String::new());
    w.with_mem(&mut |m, _| {
        out = find(m, h).and_then(|o| place_spot(m, o, a, w, l).map(|(sp, info)| (o.display_name(), sp, info, o.pos)));
    });
    let (name, spot, info, opos) = out?;
    let Some(sp) = spot else {
        let code = if info["reachable"] == json!(false) { "unreachable" } else if info["blocked_by"].is_u64() { "blocked_by" } else { "no_place" };
        return Ok(sim_result(s, "place", code, json!({"object": {"id": h, "name": name}, "detail": info})));
    };
    let mut v = json!({"object": {"id": h, "name": name}, "to_cm": [cm(sp.c[0]), cm(sp.c[1])], "min_clearance_mm": mm(sp.min_clear_m.min(1.0)), "detail": info});
    // 물리 계획기: 시뮬로 바뀐 것이 이 물체(쥔 것)뿐일 때만(계획기는 실제 책상 장면을 봄)
    let only_this = s.sim.moved.keys().all(|k| *k == h);
    if only_this {
        if let Some(tw) = crate::world::twin_plan(h, Some(sp.c))? {
            let mut g = json!({"verdict": "ok", "reasons": [], "feasible": true});
            apply_twin(&mut g, &tw);
            v["twin_check"] = g["twin_check"].clone();
            v["twin"] = g["twin"].clone();
            if g["feasible"] != json!(true) {
                let code = if g["verdict"] == json!("unreachable") { "unreachable" } else { "collision" };
                v["reasons"] = g["reasons"].clone();
                return Ok(sim_result(s, "place", code, v));
            }
            // 물리 롤아웃이 낸 물체 끝 자세(미끄러짐 · 넘어짐)가 있으면 그것을 시뮬 장면에
            let best = tw["best"].as_i64().unwrap_or(0).max(0) as usize;
            let end = tw["candidates"][best]["object_end"].as_array().or(tw["object_end"].as_array()).and_then(|e| Some([e.first()?.as_f64()?, e.get(1)?.as_f64()?]));
            if let Some(e) = end {
                v["rollout_end_cm"] = json!([cm(e[0]), cm(e[1])]);
            }
        }
    }
    fx.highlight.push(h);
    if check_only {
        let pid = s.new_plan("move", true, vec![h], format!("place O{h} {name}"), v.clone());
        v["plan_id"] = json!(pid);
        fx.plan_cards.push(json!({"plan_id": pid, "kind": "move", "title": format!("place O{h} {name}"), "feasible": true, "verdict": "ok", "from_cm": [cm(opos[0]), cm(opos[1])], "to_cm": v["to_cm"], "summary": v["twin_check"], "object_ids": ids_with_ref(h, &v), "confirmable": !l.cfg.execute.enabled}));
        let mut r = sim_result(s, "place", "ok", v);
        r["executed"] = json!(false);
        return Ok(r);
    }
    // 실팔: 놓기 카드 하나가 집기 + 놓기 전체(arm.rs place 의도)
    // 같은 물체의 집기 카드는 이 카드가 대신함: 지움(같은 차례에 남긴 것)
    fx.plan_cards.retain(|c| !(c["real"] == json!(true) && c["kind"] == "pick" && c["object_ids"][0].as_u64() == Some(h as u64)));
    let old: Vec<String> = s.plans.values().filter(|p| p.kind == "pick" && p.object_ids.first() == Some(&h) && p.feasible && p.title.starts_with("pick O")).map(|p| p.id.clone()).collect();
    for pid in old {
        if let Some(p) = s.plans.get_mut(&pid) {
            p.feasible = false;
        }
        fx.withdraw.push(pid);
    }
    if let Some(card) = real_card(s, l, fx, "move", ids_with_ref(h, &v), format!("pick + place O{h} {name}"), &v) {
        v["real_card"] = card;
    }
    // dry-run 실행 + 사후 검증: 놓인 자리(롤아웃 끝 자세가 있으면 그것) 대 목표 ≤ 15 mm
    let end = v["rollout_end_cm"].as_array().and_then(|e| Some([e.first()?.as_f64()? / 100.0, e.get(1)?.as_f64()? / 100.0])).unwrap_or(sp.c);
    let err_mm = ((end[0] - sp.c[0]).powi(2) + (end[1] - sp.c[1]).powi(2)).sqrt() * 1000.0;
    s.sim.moved.insert(h, end);
    s.sim.held = None;
    s.sim.gripper_closed = false;
    s.add_focus(h, &name);
    v["post"] = json!({"placed_cm": [cm(end[0]), cm(end[1])], "err_mm": err_mm.round(), "tolerance_mm": 15});
    fx.plan_cards.push(json!({"plan_id": null, "kind": "move", "title": format!("placed O{h} {name} (sim)"), "feasible": true, "verdict": "ok", "executed_sim": true, "from_cm": [cm(opos[0]), cm(opos[1])], "to_cm": v["post"]["placed_cm"], "summary": v["twin_check"], "object_ids": ids_with_ref(h, &v)}));
    v["executed"] = json!(true);
    let code = if err_mm > 15.0 { "placed_off" } else { "ok" };
    Ok(sim_result(s, "place", code, v))
}

pub(crate) fn dir_of(a: &Value) -> Option<P2> {
    if let Some(deg) = arg_f(a, "angle_deg") {
        let r = deg.to_radians();
        return Some([r.cos(), r.sin()]);
    }
    match arg_s(a, "direction")? {
        "left" => Some([0.0, 1.0]),
        "right" => Some([0.0, -1.0]),
        "toward_robot" | "back" | "down" => Some([-1.0, 0.0]),
        "away" | "forward" | "up" => Some([1.0, 0.0]),
        _ => None,
    }
}

/// push(id, direction | angle_deg, dist_mm): 닫은 집게로 밀기. 길 위 틈 · 시작 · 끝 IK
pub fn push(a: &Value, s: &mut Session, w: &dyn World, l: &Loaded, fx: &mut Effects) -> Result<Value, String> {
    let id = arg_u(a, "id").ok_or("id required")?;
    let d = dir_of(a).ok_or("direction (left|right|toward_robot|away) or angle_deg required")?;
    let dist = arg_f(a, "dist_mm").unwrap_or(30.0).clamp(5.0, 150.0) / 1000.0;
    if s.sim.held.is_some() {
        return Ok(sim_result(s, "push", "hand_full", json!({"held": s.sim.held, "hint": "place first"})));
    }
    let rc = l.cfg.robot.clone();
    let mut out: Result<Value, String> = Err(String::new());
    w.with_mem(&mut |m, _| {
        out = (|| {
            let o = find(m, id)?;
            let p = plan::pos_now(o).ok_or("object is in the gripper")?;
            // 길: 5 걸음마다 다른 물체와 틈(밀리는 물체 자신 제외), 3 mm 미만이면 막힘
            let mut worst = (f64::MAX, None);
            for k in 1..=5 {
                let q = [p[0] + d[0] * dist * k as f64 / 5.0, p[1] + d[1] * dist * k as f64 / 5.0];
                let (cl, bl) = plan::clearance(m, o, q);
                if cl < worst.0 {
                    worst = (cl, bl);
                }
            }
            let half = (o.size[0].max(o.size[1])) / 2.0;
            let z = kin::DESK_Z + 0.015;
            let start = [p[0] - d[0] * (half + 0.02), p[1] - d[1] * (half + 0.02), z];
            let end = [p[0] + d[0] * (dist - half), p[1] + d[1] * (dist - half), z];
            let tol = rc.ik_pos_tol_mm / 1000.0;
            let yaw = d[1].atan2(d[0]) + std::f64::consts::FRAC_PI_2;
            let r0 = plan::reach_top_down(w.robot(), start, yaw, tol, rc.ik_tilt_tol_deg);
            let r1 = plan::reach_top_down(w.robot(), end, yaw, tol, rc.ik_tilt_tol_deg);
            let target = [p[0] + d[0] * dist, p[1] + d[1] * dist];
            let code = if worst.0 < 0.003 {
                "blocked_by"
            } else if !(r0.ok && r1.ok) {
                "unreachable"
            } else {
                "ok"
            };
            Ok(json!({"object": {"id": id, "name": o.display_name()}, "from_cm": [cm(p[0]), cm(p[1])], "to_cm": [cm(target[0]), cm(target[1])],
                "path_min_clearance_mm": mm(worst.0.min(1.0)), "blocker": if code == "blocked_by" { json!(worst.1) } else { Value::Null },
                "reach_mm": ((start[0].powi(2) + start[1].powi(2)).sqrt() * 1000.0).round(),
                "risk_real": {"push_end_uncertainty_mm": (dist * 1000.0 * 0.15).round(), "rotation_possible": true}, "_code": code, "_target": target}))
        })();
    });
    let mut v = out?;
    let code = v["_code"].as_str().unwrap_or("ok").to_string();
    let target = v["_target"].as_array().and_then(|t| Some([t.first()?.as_f64()?, t.get(1)?.as_f64()?]));
    if let Some(m) = v.as_object_mut() {
        m.remove("_code");
        m.remove("_target");
    }
    fx.highlight.push(id);
    if code != "ok" {
        return Ok(sim_result(s, "push", &code, v));
    }
    // 실팔: 확인 카드(push 의도)를 남기고 시뮬은 계속(다음 단계 계획이 바뀐 장면을 보게)
    if let Some(card) = real_card(s, l, fx, "push", vec![id], format!("push O{id}"), &v) {
        v["real_card"] = card;
    }
    if let Some(t) = target {
        s.sim.moved.insert(id, t);
    }
    s.sim.gripper_closed = true;
    v["executed"] = json!(true);
    Ok(sim_result(s, "push", "ok", v))
}

/// move_to(x_cm, y_cm, z_cm | named "home"): 집게 끝을 그 자리로(IK)
pub fn move_to(a: &Value, s: &mut Session, w: &dyn World, l: &Loaded) -> Result<Value, String> {
    let rc = &l.cfg.robot;
    if arg_s(a, "named") == Some("home") {
        s.sim.tcp = None;
        return Ok(sim_result(s, "move_to", "ok", json!({"named": "home"})));
    }
    let (Some(x), Some(y)) = (arg_f(a, "x_cm"), arg_f(a, "y_cm")) else { return Err("move_to needs x_cm, y_cm (z_cm optional) or named = home".into()) };
    let z = arg_f(a, "z_cm").unwrap_or(8.0) / 100.0 + kin::DESK_Z;
    let p = [x / 100.0, y / 100.0, z];
    let r = plan::reach_top_down(w.robot(), p, 0.0, rc.ik_pos_tol_mm / 1000.0, rc.ik_tilt_tol_deg);
    let code = if r.ok { "ok" } else { "unreachable" };
    if r.ok {
        s.sim.tcp = Some(p);
    }
    Ok(sim_result(s, "move_to", code, json!({"target_cm": [x, y, cm(z)], "ik_pos_err_mm": r.pos_err_mm, "tilt_deg": r.tilt_deg, "reach_mm": ((p[0].powi(2) + p[1].powi(2)).sqrt() * 1000.0).round()})))
}

/// gripper(action open | close, width_mm): 쥔 채 열면 그 자리에 떨어뜨림(dropped)
pub fn gripper(a: &Value, s: &mut Session, l: &Loaded) -> Result<Value, String> {
    let act = arg_s(a, "action").ok_or("action open|close required")?;
    let maxo = l.cfg.robot.max_open_mm;
    match act {
        "open" => {
            s.sim.gripper_closed = false;
            s.sim.gripper_mm = arg_f(a, "width_mm").unwrap_or(maxo).min(maxo);
            if let Some(h) = s.sim.held.take() {
                // 집게 끝 자리 아래로 떨어짐(자리를 모르면 원래 자리)
                if let Some(t) = s.sim.tcp {
                    s.sim.moved.insert(h, [t[0], t[1]]);
                }
                return Ok(sim_result(s, "gripper", "dropped", json!({"dropped": h, "at_cm": s.sim.tcp.map(|t| [cm(t[0]), cm(t[1])])})));
            }
            Ok(sim_result(s, "gripper", "ok", json!({"opening_mm": s.sim.gripper_mm})))
        }
        "close" => {
            s.sim.gripper_closed = true;
            let held = s.sim.held;
            s.sim.gripper_mm = if held.is_some() { s.sim.gripper_mm } else { 0.0 };
            Ok(sim_result(s, "gripper", "ok", json!({"closed_mm": s.sim.gripper_mm, "empty": held.is_none()})))
        }
        _ => Err("action must be open or close".into()),
    }
}

/// 카드의 물체 번호: 놓은 물체 + 기준 물체(관계로 놓았으면)
fn ids_with_ref(h: u32, v: &Value) -> Vec<u32> {
    let mut ids = vec![h];
    if let Some(r) = v["detail"]["ref"]["id"].as_u64() {
        ids.push(r as u32);
    }
    ids
}
