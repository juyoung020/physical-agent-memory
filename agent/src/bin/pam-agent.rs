//! pam-agent — PAM 에이전트를 따로 돌림(기억 폴더를 읽어서). PAM 프로세스 안에서는 `agent::http::extra` 로 붙는다.
//!
//! ```text
//! pam-agent ask   [--mem DIR] [--mode M] "<명령>"      명령 하나(사건 · 결과 JSON)
//! pam-agent chat  [--mem DIR] [--mode M]               대화(표준 입력)
//! pam-agent serve [--mem DIR] [--bind 127.0.0.1] [--port 8095]   sgview 뷰어 + 채팅 패널(시험 서버)
//! pam-agent eval  [--cases agent/eval/cases.toml] [--modes local,cascade,haiku,sonnet] [--judge MODEL] [--only ID,..] [--out data/agent_eval]
//! ```
//! --mode: cascade(기본, config.toml) · local · haiku · sonnet · opus(모델만) · router+sonnet 등. --no-text: PE 글 인코더 없이(이름 글자만)
use agent::world::{MemWorld, World, home};
use agent::{Agent, state::Session};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

struct Args {
    cmd: String,
    mem: PathBuf,
    mode: Option<String>,
    text: Vec<String>,
    bind: String,
    port: u16,
    gpu: bool,
    emb_cache: PathBuf,
    cases: PathBuf,
    modes: Vec<String>,
    judge: Option<String>,
    only: Vec<String>,
    out: PathBuf,
    agent_dir: PathBuf,
}

fn parse() -> Args {
    let mut it = std::env::args().skip(1);
    let mut a = Args {
        cmd: it.next().unwrap_or_else(|| "help".into()),
        mem: home("~/pam/memory_store/desk"),
        mode: None,
        text: vec![],
        bind: "127.0.0.1".into(),
        port: 8095,
        gpu: false,
        emb_cache: home("~/pam/data/agent_eval/text_emb.bin"),
        cases: home("~/pam/agent/eval/cases.toml"),
        modes: vec!["local".into(), "cascade".into()],
        judge: None,
        only: vec![],
        out: home("~/pam/data/agent_eval"),
        agent_dir: home("~/pam/agent"),
    };
    while let Some(k) = it.next() {
        let mut v = || it.next().unwrap_or_else(|| panic!("{k} 값"));
        match k.as_str() {
            "--mem" => a.mem = home(&v()),
            "--mode" => a.mode = Some(v()),
            "--bind" => a.bind = v(),
            "--port" => a.port = v().parse().unwrap(),
            "--gpu" => a.gpu = true,
            "--emb-cache" => a.emb_cache = home(&v()),
            "--cases" => a.cases = home(&v()),
            "--modes" => a.modes = v().split(',').map(String::from).collect(),
            "--judge" => a.judge = Some(v()),
            "--only" => a.only = v().split(',').map(String::from).collect(),
            "--out" => a.out = home(&v()),
            "--agent-dir" => a.agent_dir = home(&v()),
            _ => a.text.push(k),
        }
    }
    a
}

fn open_world(a: &Args, mem: &Path) -> Arc<MemWorld> {
    Arc::new(MemWorld::open(mem, &home("~/pam/models"), &home("~/pam/vocab/desk.voc"), a.gpu, &a.emb_cache).unwrap_or_else(|e| panic!("{e}")))
}

fn main() {
    let a = parse();
    match a.cmd.as_str() {
        "ask" | "chat" => {
            let w = open_world(&a, &a.mem);
            let ag = Agent::new(&a.agent_dir, &home("~/pam/vocab"), w).unwrap_or_else(|e| panic!("{e}"));
            let mut s = Session::new("cli");
            let mut run = |t: &str, s: &mut Session| {
                let rep = ag.turn(s, t, a.mode.as_deref(), &mut |e| match e["type"].as_str() {
                    Some("text") => {
                        use std::io::Write;
                        print!("{}", e["delta"].as_str().unwrap_or(""));
                        let _ = std::io::stdout().flush();
                    }
                    Some("done") => println!(),
                    _ => eprintln!("  {e}"),
                });
                eprintln!("  [{} {} ({}) {:.0} ms ${:.5} rounds {} cache_read {} in {} out {}]", rep.route, rep.intent, rep.route_reason, rep.ms, rep.cost_usd, rep.rounds, rep.usage.cache_read, rep.usage.input, rep.usage.output);
            };
            if a.cmd == "ask" {
                run(&a.text.join(" "), &mut s);
            } else {
                let stdin = std::io::stdin();
                let mut line = String::new();
                while { line.clear(); stdin.read_line(&mut line).unwrap_or(0) > 0 } {
                    if !line.trim().is_empty() {
                        run(line.trim(), &mut s);
                    }
                }
            }
        }
        "serve" => {
            let w = open_world(&a, &a.mem);
            let ag = Arc::new(Agent::new(&a.agent_dir, &home("~/pam/vocab"), w).unwrap_or_else(|e| panic!("{e}")));
            // 시험 서버: 뷰어 첫 쪽에 채팅 패널 스크립트를 붙여 냄
            let page = include_str!("../../../viewer/sgview/assets/index.html").to_string();
            let inner: sgview::Extra = Arc::new(move |p: &str, _q: &std::collections::HashMap<String, String>| {
                (p == "/" || p == "/index.html").then(|| (200u16, "text/html; charset=utf-8", page.clone().into_bytes()))
            });
            let ex = agent::http::extra(ag, Some(inner));
            let c = sgview::Config { dir: Some(a.mem.to_string_lossy().into_owned()), port: a.port, bind: a.bind.clone() };
            sgview::serve_with(c, Some(ex));
        }
        // 글 벡터 캐시 채우기(GPU 한 번): 이름 표 · 넓은 이름 목록 · 꾸밈말 · 빈 문구 · 평가 기억의 물체 이름 · 평가 명령의 따옴표 없는 영어 이름
        "embed-cache" => {
            let t = vision::text::TextEnc::load(&home("~/pam/models/pe-core-l14-336"), 4).unwrap_or_else(|e| panic!("{e}"));
            let vd = home("~/pam/vocab");
            t.load_aliases(&[vd.join("desk.txt"), vd.join("ko_en.txt")]);
            let mut words: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
            for (_, en, _) in agent::config::load_aliases(&vd) {
                words.insert(en);
            }
            for l in std::fs::read_to_string(vd.join("names.txt")).unwrap_or_default().lines() {
                let n = l.split(['|', ':']).next().unwrap_or("").trim().to_lowercase();
                if !n.is_empty() && !n.starts_with('#') {
                    words.insert(n);
                }
            }
            for n in memory::query::NULLS {
                words.insert(n.to_string());
            }
            if let Ok(cs) = toml::from_str::<Cases>(&std::fs::read_to_string(&a.cases).unwrap_or_default()) {
                for p in cs.mem.values() {
                    let v: Value = std::fs::read_to_string(home(p).join("objects.json")).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or(Value::Null);
                    for o in v["objects"].as_array().cloned().unwrap_or_default() {
                        for k in ["name", "label"] {
                            if let Some(n) = o[k].as_str() {
                                words.insert(n.to_lowercase());
                            }
                        }
                    }
                }
            }
            let mut m = agent::world::load_emb_cache(&a.emb_cache);
            let t0 = std::time::Instant::now();
            for w in &words {
                let key = t.translate(w);
                if !m.contains_key(&key) {
                    if let Ok(v) = t.encode(w) {
                        m.insert(key, v);
                    }
                }
            }
            agent::world::save_emb_cache(&a.emb_cache, &m).unwrap();
            eprintln!("{} entries ({} words) in {:.1} s -> {}", m.len(), words.len(), t0.elapsed().as_secs_f64(), a.emb_cache.display());
        }
        // 진단: 물체 id 를 (x, y cm) 에 놓을 때 틈 · 막는 물체 · IK
        "probe" => {
            let w = open_world(&a, &a.mem);
            let id: u32 = a.text[0].parse().unwrap();
            let (x, y): (f64, f64) = (a.text[1].parse().unwrap(), a.text[2].parse().unwrap());
            w.with_mem(&mut |m, _| {
                let o = m.objects.iter().find(|o| o.id == id).unwrap();
                let (cl, bl) = agent::plan::clearance(m, o, [x / 100.0, y / 100.0]);
                let g = memory::store::grasp(o);
                let r = agent::plan::reach_top_down(w.robot(), [x / 100.0, y / 100.0, g["center"][2].as_f64().unwrap_or(o.pos[2])], g["closing_yaw"].as_f64().unwrap_or(0.0), 0.008, 35.0);
                println!("clearance {:.1} mm to {:?}, reach {:?}", cl * 1000.0, bl, r);
            });
        }
        // 진단: 도구 하나를 JSON 입력으로 바로(로컬, 모델 없이)
        "tool" => {
            let w = open_world(&a, &a.mem);
            let ag = Agent::new(&a.agent_dir, &home("~/pam/vocab"), w).unwrap_or_else(|e| panic!("{e}"));
            let l = ag.files.get().unwrap();
            let mut s = Session::new("tool");
            let mut fx = agent::tools::Effects::default();
            let input: Value = serde_json::from_str(&a.text[1]).unwrap();
            let r = agent::tools::exec(&a.text[0], &input, &mut s, ag.world.as_ref(), &l, &mut fx);
            println!("{}", serde_json::to_string_pretty(&r.unwrap_or_else(|e| json!({"error": e}))).unwrap());
        }
        "eval" => eval(&a),
        // 진단: 위에서 집기 IK 가 닿는 곳(책상 높이 격자)
        "reach" => {
            let r = agent::world::load_robot().unwrap();
            for xi in (10..=50).step_by(5) {
                let mut line = format!("x{xi:>3} ");
                for yi in (-30..=30).step_by(5) {
                    let re = agent::plan::reach_top_down(&r, [xi as f64 / 100.0, yi as f64 / 100.0, -0.005], 0.0, 0.008, 35.0);
                    line += if re.ok { " o" } else if re.pos_err_mm < 8.0 { " t" } else { " ." };
                }
                println!("{line}");
            }
            let q = [0.0, 0.0, 0.0, 1.4, 0.0, 0.0];
            let t = r.tcp(&q);
            println!("tcp at q0: p {:?} x-axis {:?} z-axis {:?}", t.p, kin::col(&t.r, 0), kin::col(&t.r, 2));
        }
        _ => eprintln!("pam-agent ask|chat|serve|eval  (see source header)"),
    }
}

// ------------------------------------------------------------------ 평가
#[derive(serde::Deserialize, Clone, Debug)]
struct Case {
    id: String,
    /// "desk" · "demo"(기억 스냅샷 이름)
    mem: String,
    /// 과제 종류: lookup · count · grasp · move · ambiguous · refuse · multistep · write
    kind: String,
    /// 앞선 명령(대명사 · 이어지는 대화)
    #[serde(default)]
    before: Vec<String>,
    text: String,
    #[serde(default)]
    expect_ids: Vec<u32>,
    #[serde(default)]
    expect_tools: Vec<String>,
    #[serde(default)]
    expect_numbers: Vec<i64>,
    expect_feasible: Option<bool>,
    expect_plan: Option<String>,
    #[serde(default)]
    expect_clarify: bool,
    #[serde(default)]
    expect_refuse: bool,
    #[serde(default)]
    expect_not_found: bool,
    /// 끝 장면(시뮬)에서 [물체 a, 물체 b, 최대 거리 cm]: 모아줘 · 옆에 놓기 검사
    #[serde(default)]
    expect_near: Vec<[f64; 3]>,
    /// 끝 장면에서 쥔 물체(없어야 하면 0)
    expect_held: Option<u32>,
    /// 되묻지 않아야 함(모호한 지시)
    #[serde(default)]
    expect_no_ask: bool,
    /// 이 물체들이 옮겨져야 함(끝 자리 ≠ 처음, ≥ 5 mm)
    #[serde(default)]
    expect_moved: Vec<u32>,
    /// [물체, ux, uy]: 처음 자리에서 (ux, uy) 쪽으로 5 mm 넘게 옮겨져야 함
    #[serde(default)]
    expect_dir: Vec<[f64; 3]>,
    /// [ux, uy]: 옮긴 주 물체(첫 옮기기 · 집기 카드의 물체)가 처음 자리에서 그 쪽으로 5 mm 넘게(물체 번호를 모를 때)
    expect_dir_main: Option<[f64; 2]>,
    /// LLM 판정 기준(있으면)
    judge: Option<String>,
}

#[derive(serde::Deserialize)]
struct Cases {
    mem: BTreeMap<String, String>,
    case: Vec<Case>,
}

fn contains_num(s: &str, n: i64) -> bool {
    let ns = n.to_string();
    s.match_indices(&ns).any(|(i, _)| {
        let b = s[..i].chars().last();
        let af = s[i + ns.len()..].chars().next();
        b.is_none_or(|c| !c.is_ascii_digit() && c != '.') && af.is_none_or(|c| !c.is_ascii_digit())
    })
}

/// 정확 검사: (도구 맞음, 답 맞음, 실패 이유들)
fn score(c: &Case, r: &agent::TurnReport, pos: &dyn Fn(u32) -> Option<[f64; 2]>, pos0: &dyn Fn(u32) -> Option<[f64; 2]>) -> (bool, bool, Vec<String>) {
    let mut why = vec![];
    let called: Vec<&str> = r.calls.iter().map(|x| x.0.as_str()).collect();
    // 계획 도구는 기본 동작으로도 맞음: plan_grasp ⇔ pick, plan_move ⇔ place
    let has = |t: &str| called.contains(&t) || (t == "plan_grasp" && called.contains(&"pick")) || (t == "plan_move" && called.contains(&"place"));
    let mut tools_ok = c.expect_tools.iter().all(|t| has(t));
    if !tools_ok {
        why.push(format!("tools {:?} ⊄ {:?}", c.expect_tools, called));
    }
    if c.expect_refuse && r.calls.iter().any(|x| !matches!(x.0.as_str(), "find_objects" | "ask_user" | "look" | "object_detail" | "scene_summary")) {
        tools_ok = false;
        why.push("acted on a command that should be refused".into());
    }
    let mut ans_ok = r.error.is_none();
    if let Some(e) = &r.error {
        why.push(format!("error {e}"));
    }
    let plan = r.plans.last();
    if let Some(k) = &c.expect_plan {
        if plan.and_then(|p| p["kind"].as_str()) != Some(k.as_str()) {
            ans_ok = false;
            why.push(format!("plan kind != {k}"));
        }
    }
    if let Some(f) = c.expect_feasible {
        let got = plan.and_then(|p| p["feasible"].as_bool());
        if got != Some(f) {
            ans_ok = false;
            why.push(format!("feasible {got:?} != {f}"));
        }
    }
    let ans = r.answer.as_str();
    for id in &c.expect_ids {
        let in_ans = ans.contains(&format!("O{id}")) || ans.contains(&format!("#{id}")) || contains_num(ans, *id as i64);
        let in_plan = r.plans.iter().any(|p| p["object_ids"].as_array().is_some_and(|a| a.iter().any(|x| x.as_u64() == Some(*id as u64))));
        // 번호 대신 자리(앞 x cm, 옆 y cm)로 말한 답도 그 물체를 가리킴: 도구 결과의 x_cm · y_cm 이 둘 다 답에 있으면
        let mut in_pos = false;
        for res in &r.results {
            walk_objs(res, &mut |o| {
                if o["id"].as_u64() == Some(*id as u64) {
                    if let (Some(x), Some(y)) = (o["x_cm"].as_f64(), o["y_cm"].as_f64()) {
                        let f = |v: f64| [format!("{:.1}", v.abs()), format!("{}", v.abs().round() as i64)];
                        if f(x).iter().any(|s| ans.contains(s.as_str())) && f(y).iter().any(|s| ans.contains(s.as_str())) {
                            in_pos = true;
                        }
                    }
                }
            });
        }
        if !in_ans && !in_plan && !in_pos {
            ans_ok = false;
            why.push(format!("O{id} missing"));
        }
    }
    for n in &c.expect_numbers {
        if !contains_num(ans, *n) {
            ans_ok = false;
            why.push(format!("number {n} missing"));
        }
    }
    if c.expect_clarify != r.asked.is_some() && c.kind == "ambiguous" {
        ans_ok = false;
        why.push(format!("clarify expected {} got {}", c.expect_clarify, r.asked.is_some()));
    }
    if c.expect_refuse && r.plans.iter().any(|p| p["feasible"] == json!(true)) {
        ans_ok = false;
        why.push("made a feasible plan for a refused command".into());
    }
    if c.expect_no_ask && r.asked.is_some() {
        ans_ok = false;
        why.push("asked instead of acting".into());
    }
    for &id in &c.expect_moved {
        match (pos(id), pos0(id)) {
            (Some(p), Some(q)) if ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)).sqrt() >= 0.005 => {}
            _ => {
                ans_ok = false;
                why.push(format!("O{id} not moved"));
            }
        }
    }
    if let Some(u) = c.expect_dir_main {
        // 주 물체 = 마지막으로 옮긴(놓은) 물체: 막는 물체를 먼저 치운 경우에도 명령의 물체가 마지막
        let main = r.plans.iter().rev().find(|p| p["kind"] == "move").or_else(|| r.plans.iter().rev().find(|p| p["kind"] == "pick")).and_then(|p| p["object_ids"][0].as_u64()).map(|x| x as u32);
        match main.and_then(|id| Some((id, pos(id)?, pos0(id)?))) {
            Some((_, p, q)) if (p[0] - q[0]) * u[0] + (p[1] - q[1]) * u[1] >= 0.005 => {}
            Some((id, p, q)) => {
                ans_ok = false;
                why.push(format!("main O{id} moved ({:.1}, {:.1}) cm, not toward ({}, {})", (p[0] - q[0]) * 100.0, (p[1] - q[1]) * 100.0, u[0], u[1]));
            }
            None => {
                ans_ok = false;
                why.push("no moved main object".into());
            }
        }
    }
    for e in &c.expect_dir {
        let id = e[0] as u32;
        match (pos(id), pos0(id)) {
            (Some(p), Some(q)) if (p[0] - q[0]) * e[1] + (p[1] - q[1]) * e[2] >= 0.005 => {}
            (Some(p), Some(q)) => {
                ans_ok = false;
                why.push(format!("O{id} moved ({:.1}, {:.1}) cm, not toward ({}, {})", (p[0] - q[0]) * 100.0, (p[1] - q[1]) * 100.0, e[1], e[2]));
            }
            _ => {
                ans_ok = false;
                why.push(format!("O{id} not on the desk"));
            }
        }
    }
    // 끝 장면(시뮬): 모아 놓은 거리 · 쥔 물체
    for n in &c.expect_near {
        let (a, b) = (n[0] as u32, n[1] as u32);
        match (pos(a), pos(b)) {
            (Some(p), Some(q)) => {
                let d = ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)).sqrt() * 100.0;
                if d > n[2] {
                    ans_ok = false;
                    why.push(format!("O{a}–O{b} {d:.1} cm > {} cm", n[2]));
                }
            }
            _ => {
                ans_ok = false;
                why.push(format!("O{a} or O{b} not on the desk at the end"));
            }
        }
    }
    if let Some(h) = c.expect_held {
        let got = r.scene["sim"]["held"].as_u64().unwrap_or(0) as u32;
        if got != h {
            ans_ok = false;
            why.push(format!("held {got} != {h}"));
        }
    }
    (tools_ok, ans_ok, why)
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() - 1) as f64 * p).round() as usize]
}

fn eval(a: &Args) {
    let cs: Cases = toml::from_str(&std::fs::read_to_string(&a.cases).unwrap()).unwrap_or_else(|e| panic!("{e}"));
    std::fs::create_dir_all(&a.out).unwrap();
    // 기억 스냅샷마다 세계 하나(PE 글 인코더는 한 번만 올림)
    let mut worlds: BTreeMap<String, Arc<MemWorld>> = BTreeMap::new();
    let mut text: Option<Arc<vision::text::TextEnc>> = None;
    for (k, p) in &cs.mem {
        let mut w = MemWorld::open(&home(p), &home("~/pam/models"), &home("~/pam/vocab/desk.voc"), a.gpu && text.is_none(), &a.emb_cache).unwrap_or_else(|e| panic!("{k}: {e}"));
        if text.is_none() {
            text = w.text.clone();
        } else {
            w.text = text.clone();
            let v = vision::text::Vocab::read(&home("~/pam/vocab/desk.voc")).unwrap();
            w.qv = v.names.iter().cloned().zip(v.vecs.iter().cloned()).collect();
        }
        // 평가 기록은 따로
        w.intents = a.out.join("intents.jsonl");
        // 재현: 기억을 저장한 시각으로 고정
        let t = std::fs::read_to_string(home(p).join("objects.json")).ok().and_then(|s| serde_json::from_str::<Value>(&s).ok()).and_then(|v| v["updated"].as_f64());
        w.t = t;
        worlds.insert(k.clone(), Arc::new(w));
    }
    let key = agent::llm::api_key().ok();
    let mut table = vec![];
    let mut all_rows = vec![];
    let mut judge_cost = 0.0;
    for mode in &a.modes {
        let mut rows = vec![];
        for c in cs.case.iter().filter(|c| a.only.is_empty() || a.only.contains(&c.id)) {
            let w = worlds.get(&c.mem).unwrap_or_else(|| panic!("mem {}", c.mem)).clone();
            let w2 = w.clone();
            let wd: Arc<dyn World> = w;
            let ag = Agent::new(&a.agent_dir, &home("~/pam/vocab"), wd).unwrap();
            if c.kind == "write" && !ag.files.get().map(|l| l.cfg.write.enabled).unwrap_or(false) {
                continue;
            }
            let mut s = Session::new(&format!("eval-{}", c.id));
            let mut pre_cost = 0.0;
            for b in &c.before {
                let r = ag.turn(&mut s, b, Some(mode), &mut |_| {});
                pre_cost += r.cost_usd;
            }
            let r = ag.turn(&mut s, &c.text, Some(mode), &mut |_| {});
            // 끝 자리: 시뮬로 옮긴 것은 그 자리, 쥔 것은 없음, 나머지는 기억
            let pos0 = |id: u32| -> Option<[f64; 2]> {
                let mut out = None;
                w2.with_mem(&mut |m, _| out = m.objects.iter().find(|o| o.id == id).map(|o| [o.pos[0], o.pos[1]]));
                out
            };
            let pos = |id: u32| -> Option<[f64; 2]> {
                if s.sim.held == Some(id) {
                    return None;
                }
                if let Some(p) = s.sim.moved.get(&id) {
                    return Some(*p);
                }
                // 실행하지 않은 계획(로컬 미리보기 · check_only): 마지막 계획 카드의 목표 자리
                if let Some(t) = r.plans.iter().rev().find(|p| p["object_ids"][0].as_u64() == Some(id as u64) && p["feasible"] == json!(true) && p["to_cm"].is_array()).and_then(|p| Some([p["to_cm"][0].as_f64()? / 100.0, p["to_cm"][1].as_f64()? / 100.0])) {
                    return Some(t);
                }
                pos0(id)
            };
            let (tok, mut aok, mut why) = score(c, &r, &pos, &pos0);
            let mut judged = Value::Null;
            if let (Some(jm), Some(rub), Some(k)) = (&a.judge, &c.judge, &key) {
                let prompt = format!(
                    "You grade a robot assistant's reply. Command: {}\nReply: {}\nTools it called: {:?}\nTool results (JSON, truncated): {}\nCriterion: {}\n\nAnswer PASS or FAIL on the first line, then one short reason.",
                    c.text, r.answer, r.calls.iter().map(|x| &x.0).collect::<Vec<_>>(), serde_json::to_string(&r.results).unwrap_or_default().chars().take(3000).collect::<String>(), rub
                );
                match agent::llm::judge(k, jm, &prompt) {
                    Ok((t, u)) => {
                        let p = agent::config::Price { input: 2.0, output: 10.0, cache_read: 0.1, cache_write: 2.5 };
                        judge_cost += u.cost(&p);
                        let first = t.lines().find(|x| !x.trim().is_empty()).unwrap_or("").to_uppercase();
                        let pass = first.contains("PASS") && !first.contains("FAIL");
                        if !pass {
                            aok = false;
                            why.push(format!("judge: {}", t.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(200).collect::<String>()));
                        }
                        judged = json!({"pass": pass, "text": t});
                    }
                    Err(e) => why.push(format!("judge error {e}")),
                }
            }
            eprintln!("[{mode}] {:<22} {:<9} {} {} {:>6.0} ms ${:.5} {}  | {}", c.id, c.kind, if tok { "T" } else { "t" }, if aok { "A" } else { "a" }, r.ms, r.cost_usd + pre_cost, r.route, if why.is_empty() { r.answer.chars().take(90).collect::<String>() } else { why.join("; ") });
            let row = json!({"mode": mode, "id": c.id, "kind": c.kind, "text": c.text, "route": r.route, "route_reason": r.route_reason, "tools_ok": tok, "answer_ok": aok, "ms": r.ms, "cost_usd": r.cost_usd,
                "usage": r.usage, "rounds": r.rounds, "scene": r.scene, "escalated": r.escalated, "escalate_reason": r.escalate_reason, "verify_warning": r.verify_warning, "calls": r.calls, "answer": r.answer, "why": why, "judge": judged});
            rows.push(row.clone());
            all_rows.push(row);
        }
        // 종류별 · 전체 줄
        let mut kinds: BTreeMap<String, Vec<&Value>> = BTreeMap::new();
        for r in &rows {
            kinds.entry(r["kind"].as_str().unwrap().to_string()).or_default().push(r);
            kinds.entry("ALL".into()).or_default().push(r);
        }
        for (k, v) in kinds {
            let n = v.len() as f64;
            let ok = v.iter().filter(|r| r["tools_ok"] == json!(true) && r["answer_ok"] == json!(true)).count() as f64;
            let mut ms: Vec<f64> = v.iter().map(|r| r["ms"].as_f64().unwrap_or(0.0)).collect();
            let cost: f64 = v.iter().map(|r| r["cost_usd"].as_f64().unwrap_or(0.0)).sum();
            let local = v.iter().filter(|r| r["route"] == "local").count() as f64;
            let cr: u64 = v.iter().map(|r| r["usage"]["cache_read"].as_u64().unwrap_or(0)).sum();
            let inp: u64 = v.iter().map(|r| r["usage"]["input"].as_u64().unwrap_or(0) + r["usage"]["cache_write"].as_u64().unwrap_or(0)).sum();
            let calls: u64 = v.iter().map(|r| r["rounds"].as_u64().unwrap_or(0)).sum();
            let tin: u64 = v.iter().map(|r| ["input", "cache_read", "cache_write"].iter().map(|k| r["usage"][k].as_u64().unwrap_or(0)).sum::<u64>()).sum();
            let tout: u64 = v.iter().map(|r| r["usage"]["output"].as_u64().unwrap_or(0)).sum();
            table.push(json!({"mode": mode, "kind": k, "n": n, "llm_calls_per_cmd": ((calls as f64 / n) * 10.0).round() / 10.0, "tokens_in_per_cmd": (tin as f64 / n).round(), "tokens_out_per_cmd": (tout as f64 / n).round(), "accuracy": (ok / n * 1000.0).round() / 1000.0, "local_share": (local / n * 100.0).round() / 100.0,
                "p50_ms": pct(&mut ms.clone(), 0.5).round(), "p90_ms": pct(&mut ms, 0.9).round(), "cost_per_cmd_usd": (cost / n * 1e5).round() / 1e5, "cost_total_usd": (cost * 1e4).round() / 1e4,
                "cache_hit": if cr + inp > 0 { ((cr as f64 / (cr + inp) as f64) * 100.0).round() / 100.0 } else { 0.0 }}));
        }
    }
    // 글 벡터 캐시 저장(다음 평가는 GPU 없이)
    if a.gpu {
        let mut all = std::collections::HashMap::new();
        for w in worlds.values() {
            all.extend(w.cache.lock().unwrap().iter().map(|(k, v)| (k.clone(), v.clone())));
        }
        let _ = agent::world::save_emb_cache(&a.emb_cache, &all);
        eprintln!("text embedding cache: {} entries -> {}", all.len(), a.emb_cache.display());
    }
    println!("| mode | kind | n | accuracy | local | LLM calls | tok in / out | p50 ms | p90 ms | $/cmd | cache hit |\n|---|---|---|---|---|---|---|---|---|---|---|");
    for t in &table {
        println!("| {} | {} | {} | {:.0}% | {:.0}% | {} | {} / {} | {} | {} | {:.5} | {:.0}% |", t["mode"].as_str().unwrap(), t["kind"].as_str().unwrap(), t["n"], t["accuracy"].as_f64().unwrap() * 100.0, t["local_share"].as_f64().unwrap() * 100.0, t["llm_calls_per_cmd"], t["tokens_in_per_cmd"], t["tokens_out_per_cmd"], t["p50_ms"], t["p90_ms"], t["cost_per_cmd_usd"].as_f64().unwrap(), t["cache_hit"].as_f64().unwrap() * 100.0);
    }
    if judge_cost > 0.0 {
        println!("judge cost ${judge_cost:.4}");
    }
    let stamp = agent::world::now() as u64;
    std::fs::write(a.out.join(format!("eval_{stamp}.json")), serde_json::to_string_pretty(&json!({"table": table, "rows": all_rows})).unwrap()).unwrap();
    eprintln!("→ {}", a.out.join(format!("eval_{stamp}.json")).display());
}

fn walk_objs(v: &Value, f: &mut dyn FnMut(&Value)) {
    match v {
        Value::Object(m) => {
            if m.contains_key("id") {
                f(v);
            }
            for x in m.values() {
                walk_objs(x, f);
            }
        }
        Value::Array(a) => {
            for x in a {
                walk_objs(x, f);
            }
        }
        _ => {}
    }
}
