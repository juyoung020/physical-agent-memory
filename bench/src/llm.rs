//! `pam-bench llm`: Claude 도구 고리로 두 조건을 견준다(원시 HTTP, 열쇠는 ~/pam/.env 에서 읽고 어디에도 찍지 않음).
//! - A(기억 없음): 지금 사진 + `look(view)`(둘러보기 자세의 실제 손목 사진) + `pixel_to_desk`(FK 역투영)만.
//! - B(PAM): 위에 더해 `pam_query` · `pam_brief`(기억 폴더, `/api/query` 와 같은 길).
//! 과제마다 성공(자리 2 cm 안 · 예/아니오 정답) · 도구 호출 · 사진 수 · 토큰 · 비용 · 시간을 잰다. 총 비용 상한을 넘으면 멈춤.

use crate::data::*;
use base64::Engine;
use serde_json::{Value, json};
use std::path::Path;
use std::time::Instant;

const SHOW_W: u32 = 384;
const SHOW_H: u32 = 288;

fn api_key() -> String {
    let t = std::fs::read_to_string(crate::home("~/pam/.env")).unwrap_or_default();
    t.lines().find_map(|l| l.strip_prefix("ANTHROPIC_API_KEY=")).map(|s| s.trim().trim_matches('"').to_string()).unwrap_or_default()
}

/// 백만 토큰당 (입력, 출력, 캐시 읽기) 달러
fn price(model: &str) -> (f64, f64, f64) {
    if model.contains("haiku-5-5") {
        (0.10, 0.50, 0.01)
    } else if model.contains("sonnet") {
        (2.0, 10.0, 0.10)
    } else if model.contains("opus") {
        (4.0, 20.0, 0.20)
    } else {
        (2.0, 10.0, 0.10)
    }
}

pub struct Task {
    pub id: String,
    pub family: String,
    pub prompt: String,
    pub followup: Option<(String, bool)>,
    pub start: usize,
    pub gt: Vec<[f64; 2]>,
    pub mem: String,
}

pub struct Env<'a> {
    pub world: &'a World,
    pub robot: kin::Robot,
    /// 글 벡터는 미리 계산한 캐시(GPU 없이), 별칭 → 영어 이름은 CPU
    pub emb: crate::query::EmbCache,
    pub al: crate::query::Aliases,
    pub qv: Vec<(String, std::sync::Arc<Vec<f32>>)>,
}

fn obj(props: Value, req: &[&str]) -> Value {
    json!({"type": "object", "properties": props, "required": req, "additionalProperties": false})
}

fn tools(with_pam: bool) -> Value {
    let mut t = vec![
        json!({"name": "look", "strict": true,
            "description": "Move the arm to a survey view pose and return the wrist-camera image there (384x288). Views are listed in the system prompt with the desk region each one covers. Each look costs arm time (~2-4 s).",
            "input_schema": obj(json!({"view": {"type": "integer", "description": "view id"}}), &["view"])}),
        json!({"name": "pixel_to_desk", "strict": true,
            "description": "Back-project a pixel (u right, v down, in the 384x288 image of that view) onto the desk plane using the arm kinematics. Returns robot-base x, y in cm.",
            "input_schema": obj(json!({"view": {"type": "integer"}, "u": {"type": "number"}, "v": {"type": "number"}}), &["view", "u", "v"])}),
        json!({"name": "answer", "strict": true,
            "description": "Give the final answer. found=false if the object could not be found. For yes/no questions put the answer in yes.",
            "input_schema": obj(json!({"found": {"type": "boolean"}, "x_cm": {"type": "number"}, "y_cm": {"type": "number"}, "yes": {"type": "boolean"}, "text": {"type": "string"}}), &["found", "x_cm", "y_cm", "yes", "text"])}),
    ];
    if with_pam {
        t.push(json!({"name": "pam_query", "strict": true,
            "description": "Search the robot's long-term 3D object memory (PAM) by name or description (English or Korean). Returns ranked candidates: id, name, position (m, robot base frame), yaw, size [long, short, height] m, suggested grip width, confidence, reason (last_seen | possibly_occluded | habitual), age_s.",
            "input_schema": obj(json!({"q": {"type": "string"}, "k": {"type": "integer"}}), &["q", "k"])}));
        t.push(json!({"name": "pam_brief", "strict": true,
            "description": "Short text table of every remembered desk object (id, name, position cm, yaw, size mm, grasp, state, confidence, last seen).",
            "input_schema": obj(json!({"budget": {"type": "integer", "description": "approximate token budget"}}), &["budget"])}));
    }
    json!(t)
}

fn img_b64(path: &str) -> String {
    let im = image::open(path).unwrap().resize_exact(SHOW_W, SHOW_H, image::imageops::FilterType::Triangle).to_rgb8();
    let mut buf = std::io::Cursor::new(vec![]);
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut buf, 80).encode_image(&im).unwrap();
    base64::engine::general_purpose::STANDARD.encode(buf.into_inner())
}

fn views_text(world: &World, start: usize) -> String {
    let mut s = String::from("Survey views (id: desk region centre x,y cm; size cm):\n");
    let c = centroid(world.recs[start].view.as_ref().unwrap());
    s += &format!("0: current view, centre ({:.0},{:.0})\n", c[0] * 100.0, c[1] * 100.0);
    for (k, &i) in world.survey.iter().enumerate() {
        let v = world.recs[i].view.as_ref().unwrap();
        let c = centroid(v);
        let xs: Vec<f64> = v.iter().map(|p| p[0]).collect();
        let ys: Vec<f64> = v.iter().map(|p| p[1]).collect();
        let ext = |a: &[f64]| (a.iter().cloned().fold(f64::NEG_INFINITY, f64::max) - a.iter().cloned().fold(f64::INFINITY, f64::min)) * 100.0;
        s += &format!("{}: centre ({:.0},{:.0}), {:.0}x{:.0}\n", k + 1, c[0] * 100.0, c[1] * 100.0, ext(&xs), ext(&ys));
    }
    s
}

pub struct Outcome {
    pub ok: bool,
    pub calls: usize,
    pub images: usize,
    pub in_tok: u64,
    pub out_tok: u64,
    pub cache_tok: u64,
    pub cost: f64,
    pub secs: f64,
    pub answer: Value,
    pub model_used: String,
    pub err: Option<String>,
    /// 첫 답 자리와 가장 가까운 정답까지(cm)
    pub err_cm: f64,
}

fn rec_of<'a>(env: &'a Env, start: usize, view: i64) -> Option<&'a Rec> {
    if view == 0 {
        Some(&env.world.recs[start])
    } else {
        env.world.survey.get((view - 1) as usize).map(|&i| &env.world.recs[i])
    }
}

fn run_tool(env: &Env, t: &Task, name: &str, inp: &Value, images: &mut usize) -> (Value, bool) {
    match name {
        "look" => {
            let v = inp["view"].as_i64().unwrap_or(-1);
            match rec_of(env, t.start, v) {
                Some(r) => {
                    *images += 1;
                    (json!([{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": img_b64(&r.jpg)}}, {"type": "text", "text": format!("view {v}")}]), false)
                }
                None => (json!("unknown view id"), true),
            }
        }
        "pixel_to_desk" => {
            let v = inp["view"].as_i64().unwrap_or(-1);
            let Some(r) = rec_of(env, t.start, v) else { return (json!("unknown view id"), true) };
            let q = kin::rec_to_rad(&r.state);
            let cam = env.robot.camera(&q);
            let (w, h) = image::image_dimensions(&r.jpg).unwrap();
            let intr = env.robot.intrinsics(w as usize, h as usize);
            let (u, vv) = (inp["u"].as_f64().unwrap_or(0.0) * w as f64 / SHOW_W as f64, inp["v"].as_f64().unwrap_or(0.0) * h as f64 / SHOW_H as f64);
            use kin::DepthSource;
            match (kin::DeskPlane { desk_z: kin::DESK_Z }).point(&cam, &intr, u, vv, 0.006) {
                Some(p) => (json!(format!("{{\"x_cm\": {:.1}, \"y_cm\": {:.1}}}", p[0] * 100.0, p[1] * 100.0)), false),
                None => (json!("pixel does not hit the desk"), true),
            }
        }
        "pam_query" => {
            let dir = crate::home(&t.mem);
            let mut mem = memory::Memory::new(crate::load_robot(), memory::Params::default());
            let _ = memory::store::load(&mut mem, &dir);
            let saved: Value = serde_json::from_slice(&std::fs::read(dir.join("objects.json")).unwrap_or_default()).unwrap_or(Value::Null);
            let tq = saved["time"].as_f64().unwrap_or(0.0);
            let q = env.al.translate(inp["q"].as_str().unwrap_or(""));
            let enc = |s: &str| env.emb.get(&env.al, s);
            let k = inp["k"].as_u64().unwrap_or(3).clamp(1, 8) as usize;
            let r = memory::query::query(&mem, &q, tq, &enc, &env.qv, k, 0.2, false);
            (json!(r.to_string()), false)
        }
        "pam_brief" => {
            let dir = crate::home(&t.mem);
            let mut mem = memory::Memory::new(crate::load_robot(), memory::Params::default());
            let _ = memory::store::load(&mut mem, &dir);
            let saved: Value = serde_json::from_slice(&std::fs::read(dir.join("objects.json")).unwrap_or_default()).unwrap_or(Value::Null);
            let tq = saved["time"].as_f64().unwrap_or(0.0);
            let b = inp["budget"].as_u64().unwrap_or(400).clamp(100, 1500) as usize;
            (json!(memory::store::brief(&mem, tq, b)), false)
        }
        _ => (json!("unknown tool"), true),
    }
}

/// 대화 하나(후속 질문이 있으면 같은 대화에 이어서). 마지막 answer 도구 입력을 답으로
pub fn run_task(env: &Env, t: &Task, model: &str, effort: &str, with_pam: bool, key: &str) -> Outcome {
    let sys = format!(
        "You control a desk robot arm (SO-101) with one wrist camera. Robot base frame: x forward, y left, cm. {}\
         Find what the user asks and finish with the answer tool (exact position in cm from tool results, never guessed). \
         Use as few looks as you can; each look moves the arm.\n{}",
        if with_pam { "You also have PAM, the arm's long-term 3D object memory: query it first; use a look only to confirm when unsure. " } else { "" },
        views_text(env.world, t.start)
    );
    let first_img = img_b64(&env.world.recs[t.start].jpg);
    let mut msgs = vec![json!({"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": first_img}},
        {"type": "text", "text": format!("(current wrist view = view 0)\n{}", t.prompt)}]})];
    let mut o = Outcome { ok: false, calls: 0, images: 1, in_tok: 0, out_tok: 0, cache_tok: 0, cost: 0.0, secs: 0.0, answer: Value::Null, model_used: String::new(), err: None, err_cm: f64::INFINITY };
    let t0 = Instant::now();
    let (pi, po, pc) = price(model);
    let mut stage = 0; // 0 = 본 질문, 1 = 후속
    let mut answers = vec![];
    let agent = ureq::Agent::config_builder().timeout_global(Some(std::time::Duration::from_secs(180))).build().new_agent();
    for _turn in 0..16 {
        let mut req = json!({"model": model, "max_tokens": 8000, "system": sys, "tools": tools(with_pam), "messages": msgs,
            "output_config": {"effort": effort}, "fallbacks": "default"});
        if model.contains("haiku") {
            req.as_object_mut().unwrap().remove("fallbacks");
        }
        let r = agent
            .post("https://api.anthropic.com/v1/messages")
            .header("x-api-key", key)
            .header("anthropic-version", "2026-10-21")
            .header("anthropic-beta", "server-side-fallback-2026-07-01")
            .header("content-type", "application/json")
            .send_json(&req);
        let v: Value = match r {
            Ok(mut resp) => resp.body_mut().read_json().unwrap_or(Value::Null),
            Err(ureq::Error::StatusCode(c)) => {
                o.err = Some(format!("HTTP {c}"));
                break;
            }
            Err(e) => {
                o.err = Some(e.to_string());
                break;
            }
        };
        if v.get("error").is_some() || v.is_null() {
            o.err = Some(v["error"]["message"].as_str().unwrap_or("bad response").chars().take(200).collect());
            break;
        }
        let u = &v["usage"];
        let (it, ot, ct) = (u["input_tokens"].as_u64().unwrap_or(0), u["output_tokens"].as_u64().unwrap_or(0), u["cache_read_input_tokens"].as_u64().unwrap_or(0));
        let cw = u["cache_creation_input_tokens"].as_u64().unwrap_or(0);
        o.in_tok += it + cw;
        o.out_tok += ot;
        o.cache_tok += ct;
        o.model_used = v["model"].as_str().unwrap_or(model).to_string();
        let (qi, qo, qc) = price(&o.model_used);
        let _ = (pi, po, pc);
        o.cost += (it as f64 * qi + cw as f64 * qi * 1.25 + ot as f64 * qo + ct as f64 * qc) / 1e6;
        let content = v["content"].clone();
        msgs.push(json!({"role": "assistant", "content": content}));
        let stop = v["stop_reason"].as_str().unwrap_or("");
        if stop != "tool_use" {
            // 답 도구 없이 끝남: 후속이 남았으면 그것을, 아니면 끝
            if stage == 0 && t.followup.is_some() && !answers.is_empty() {
            } else {
                break;
            }
        }
        let mut results = vec![];
        let mut answered = false;
        for b in content.as_array().cloned().unwrap_or_default() {
            if b["type"] != "tool_use" {
                continue;
            }
            o.calls += 1;
            let name = b["name"].as_str().unwrap_or("");
            if name == "answer" {
                answers.push(b["input"].clone());
                answered = true;
                results.push(json!({"type": "tool_result", "tool_use_id": b["id"], "content": "recorded"}));
                continue;
            }
            let (c, is_err) = run_tool(env, t, name, &b["input"], &mut o.images);
            results.push(json!({"type": "tool_result", "tool_use_id": b["id"], "content": c, "is_error": is_err}));
        }
        if answered && (stage == 1 || t.followup.is_none()) {
            break;
        }
        let mut user = results;
        if answered && stage == 0 {
            if let Some((f, _)) = &t.followup {
                user.push(json!({"type": "text", "text": f}));
                stage = 1;
            }
        }
        if user.is_empty() {
            break;
        }
        msgs.push(json!({"role": "user", "content": user}));
        if o.images > 14 {
            o.err = Some("image budget".into());
            break;
        }
    }
    o.secs = t0.elapsed().as_secs_f64();
    o.answer = json!(answers);
    // 채점: 첫 답의 자리(2 cm), 후속이 있으면 그 예/아니오도
    if let Some(a) = answers.first() {
        let p = [a["x_cm"].as_f64().unwrap_or(1e9) / 100.0, a["y_cm"].as_f64().unwrap_or(1e9) / 100.0];
        o.err_cm = if a["found"].as_bool().unwrap_or(false) { t.gt.iter().map(|g| d2(*g, p)).fold(f64::INFINITY, f64::min) * 100.0 } else { f64::INFINITY };
        let pos_ok = o.err_cm <= SUCCESS_M * 100.0;
        o.ok = match &t.followup {
            Some((_, want)) => pos_ok && answers.get(1).and_then(|b| b["yes"].as_bool()) == Some(*want),
            None => pos_ok,
        };
    }
    o
}

pub fn write_row(f: &Path, t: &Task, model: &str, cond: &str, o: &Outcome) {
    use std::io::Write;
    let mut fh = std::fs::OpenOptions::new().create(true).append(true).open(f).unwrap();
    let row = json!({"task": t.id, "family": t.family, "model": model, "model_used": o.model_used, "cond": cond, "ok": o.ok, "calls": o.calls,
        "images": o.images, "in_tok": o.in_tok, "out_tok": o.out_tok, "cache_tok": o.cache_tok, "cost": o.cost, "secs": o.secs, "answer": o.answer, "err": o.err,
        "err_cm": if o.err_cm.is_finite() { json!(o.err_cm) } else { Value::Null }, "followup_ok": t.followup.as_ref().map(|f| o.answer.get(1).and_then(|b| b["yes"].as_bool()) == Some(f.1))});
    writeln!(fh, "{row}").unwrap();
}

pub fn key() -> String {
    api_key()
}

/// `pam-bench llm-report`: llm.jsonl → 표(Markdown) + 비용 · 사진 그림
pub fn report(data: &Path, png: &Path) {
    let rows: Vec<Value> = std::fs::read_to_string(data.join("llm.jsonl")).unwrap_or_default().lines().filter_map(|l| serde_json::from_str(l).ok()).collect();
    let mut keys: Vec<(String, String, String)> = rows.iter().map(|r| (r["family"].as_str().unwrap_or("").to_string(), r["model"].as_str().unwrap_or("").to_string(), r["cond"].as_str().unwrap_or("").to_string())).collect();
    keys.sort();
    keys.dedup();
    let mut md = String::from("| Task family | Model | Condition | tasks | Success ≤ 2 cm | ≤ 3 cm | Median time (s) | Mean images | Mean tool calls | Mean tokens in / out | Mean cost per task | Cost per success |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n");
    let mut total = 0.0;
    let mut agg_cost: std::collections::BTreeMap<(String, String), (f64, usize, usize, f64)> = Default::default();
    for (f, m, c) in &keys {
        let v: Vec<&Value> = rows.iter().filter(|r| r["family"] == f.as_str() && r["model"] == m.as_str() && r["cond"] == c.as_str()).collect();
        let n = v.len() as f64;
        let ok = v.iter().filter(|r| r["ok"].as_bool() == Some(true)).count();
        let ok3 = v
            .iter()
            .filter(|r| r["err_cm"].as_f64().is_some_and(|e| e <= 3.0) && r["followup_ok"].as_bool().unwrap_or(true))
            .count();
        let cost: f64 = v.iter().map(|r| r["cost"].as_f64().unwrap_or(0.0)).sum();
        total += cost;
        let mean = |k: &str| v.iter().map(|r| r[k].as_f64().unwrap_or(0.0)).sum::<f64>() / n;
        let e = agg_cost.entry((m.clone(), c.clone())).or_default();
        e.0 += cost;
        e.1 += v.len();
        e.2 += ok;
        e.3 += v.iter().map(|r| r["images"].as_f64().unwrap_or(0.0)).sum::<f64>();
        md += &format!(
            "| {f} | {m} | {c} | {} | {:.0} % | {:.0} % | {:.1} | {:.1} | {:.1} | {:.0} / {:.0} | ${:.4} | {} |\n",
            v.len(),
            ok as f64 / n * 100.0,
            ok3 as f64 / n * 100.0,
            median(v.iter().map(|r| r["secs"].as_f64().unwrap_or(0.0)).collect()),
            mean("images"),
            mean("calls"),
            mean("in_tok"),
            mean("out_tok"),
            cost / n,
            if ok > 0 { format!("${:.4}", cost / ok as f64) } else { "–".into() }
        );
    }
    md += &format!("\nTotal API spend for these rows: ${total:.3}\n\n| Model | Condition | tasks | Success | Mean images | Cost per task | Cost per success |\n|---|---|---|---|---|---|---|\n");
    for ((m, c), (cost, n, ok, im)) in &agg_cost {
        md += &format!("| {m} | {c} | {n} | {:.0} % | {:.1} | ${:.4} | {} |\n", *ok as f64 / *n as f64 * 100.0, im / *n as f64, cost / *n as f64, if *ok > 0 { format!("${:.4}", cost / *ok as f64) } else { "–".into() });
    }
    std::fs::write(data.join("llm_results.md"), &md).unwrap();
    println!("{md}");
    crate::plot::init_font();
    let models: Vec<String> = {
        let mut m: Vec<String> = agg_cost.keys().map(|k| k.0.clone()).collect();
        m.dedup();
        m
    };
    let conds = ["A no memory", "B PAM"];
    let ser = |f: &dyn Fn(&(f64, usize, usize, f64)) -> f64| -> Vec<(String, Vec<f64>)> {
        conds.iter().map(|c| (c.to_string(), models.iter().map(|m| agg_cost.get(&(m.clone(), c.to_string())).map(f).unwrap_or(f64::NAN)).collect())).collect()
    };
    // 과제당 · 성공당 비용(성공 0 이면 빈 칸)
    let groups: Vec<String> = models.iter().flat_map(|m| [format!("{m} per task"), format!("{m} per success")]).collect();
    let cost_ser: Vec<(String, Vec<f64>)> = conds
        .iter()
        .map(|c| {
            (
                c.to_string(),
                models
                    .iter()
                    .flat_map(|m| {
                        let x = agg_cost.get(&(m.clone(), c.to_string())).cloned().unwrap_or((f64::NAN, 1, 0, 0.0));
                        [x.0 / x.1 as f64, if x.2 > 0 { x.0 / x.2 as f64 } else { f64::NAN }]
                    })
                    .collect(),
            )
        })
        .collect();
    crate::plot::grouped_bars(&png.join("bench_llm_cost.png"), "LLM agent: API cost per task and per successful answer (USD, log scale)", "USD", &groups, &cost_ser, true, None);
    crate::plot::grouped_bars(&png.join("bench_llm_success.png"), "LLM agent: task success (within 2 cm)", "success %", &models, &ser(&|x| x.2 as f64 / x.1 as f64 * 100.0), false, Some(115.0));
}
