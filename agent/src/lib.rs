//! pam-agent: PAM 안에서 도는 LLM 에이전트 층.
//!
//! 명령 하나(`Agent::turn`):
//! 1. 로컬 라우터(낱말 표 + 별칭 + 기억 검색): 흔한 명령은 모델 없이 도구를 돌리고 틀 답($0, 수 ms)
//! 2. 아니면 모델 계단(기본 haiku low → 실패 신호면 sonnet medium): ReAct 고리, 병렬 도구 호출, 엄격 스키마, 프롬프트 캐시
//! 3. 최종 답의 개수 · 물체 번호를 도구 결과와 대조(틀리면 한 번 고치게, 그래도 틀리면 위 모델로)
//!
//! 세션 상태(목표 · 최근 물체 · 확인 기다리는 계획)는 구조체로 두고 모델에는 `[state]` 한 줄로만 보인다.
pub mod config;
pub mod http;
pub mod llm;
pub mod plan;
pub mod prim;
pub mod router;
pub mod skill;
pub mod state;
pub mod tools;
pub mod verify;
pub mod world;

use config::{Files, Loaded};
use serde_json::{Value, json};
use state::Session;
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use world::World;

/// 명령 하나의 결과(평가 · 로그 · 화면)
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct TurnReport {
    /// "local" 또는 답한 모델 id
    pub route: String,
    pub route_reason: String,
    pub intent: String,
    pub answer: String,
    /// (도구, 입력, 성공)
    pub calls: Vec<(String, Value, bool)>,
    /// 도구 결과(평가 채점용)
    pub results: Vec<Value>,
    pub ms: f64,
    pub usage: llm::Usage,
    pub cost_usd: f64,
    pub rounds: usize,
    pub escalated: bool,
    pub escalate_reason: Option<String>,
    /// 확인이 두 번 맞지 않은 답(답은 냄)
    pub verify_warning: Option<String>,
    /// 명령 끝의 시뮬 장면(쥔 물체 · 옮긴 자리 · 실행한 기본 동작)
    pub scene: Value,
    pub asked: Option<String>,
    pub plans: Vec<Value>,
    pub error: Option<String>,
}

pub struct Agent {
    pub files: Files,
    pub world: Arc<dyn World>,
    pub aliases: Vec<router::Alias>,
    key: Option<String>,
    slots: Mutex<HashMap<String, Arc<Slot>>>,
}

/// 웹 세션 하나: 상태 + 사건 목록(화면이 since 로 읽어 감)
pub struct Slot {
    pub sess: Mutex<Session>,
    pub events: Mutex<Vec<Value>>,
    pub busy: AtomicBool,
}

enum Fail {
    /// 다음 모델로 올릴 실패
    Escalate(String),
}

impl Agent {
    /// dir = agent/ 폴더(config.toml · prompts · lexicon), vocab_dir = vocab/(별칭)
    pub fn new(dir: &Path, vocab_dir: &Path, world: Arc<dyn World>) -> Result<Agent, String> {
        let files = Files::new(dir);
        files.get()?;
        let key = llm::api_key().map_err(|e| eprintln!("agent: {e} (로컬 라우터만)")).ok();
        Ok(Agent { files, world, aliases: config::load_aliases(vocab_dir), key, slots: Mutex::new(HashMap::new()) })
    }

    pub fn tool_defs(&self) -> Vec<Value> {
        self.files.get().map(|l| tools::defs(&l)).unwrap_or_default()
    }

    /// 모드 → (라우터를 쓰나, 모델 계단)
    fn ladder(l: &Loaded, mode: &str) -> (bool, Vec<String>) {
        match mode {
            "local" => (true, vec![]),
            "cascade" => (true, vec![l.cfg.cascade.first.clone(), l.cfg.cascade.then.clone()]),
            m if m.starts_with("router+") => (true, vec![m["router+".len()..].to_string()]),
            m => (false, vec![m.to_string()]),
        }
    }

    /// 명령 하나. mode = None 이면 config.toml 의 mode. emit: 화면 사건(글 조각 · 도구 · 계획 카드 · 강조 · 되물음)
    pub fn turn(&self, s: &mut Session, text: &str, mode: Option<&str>, emit: &mut dyn FnMut(Value)) -> TurnReport {
        let t0 = Instant::now();
        let mut rep = TurnReport::default();
        let l = match self.files.get() {
            Ok(l) => l,
            Err(e) => {
                rep.error = Some(e.clone());
                emit(json!({"type": "error", "error": e}));
                return rep;
            }
        };
        let mode = mode.unwrap_or(&l.cfg.mode).to_string();
        let (use_router, ladder) = Self::ladder(&l, &mode);
        // 기록이 길면 새로 시작(상태 줄이 맥락을 이어 줌)
        if s.history.len() > l.cfg.max_history && s.pending_tool.is_none() {
            s.history.clear();
        }
        // 1) 로컬
        let mut why = String::from("router off");
        if use_router && l.cfg.router.enabled {
            let mut fx = tools::Effects::default();
            match router::route(text, s, self.world.as_ref(), &l, &self.aliases, &mut fx) {
                router::Outcome::Local(lo) => {
                    for c in &lo.calls {
                        emit(json!({"type": "tool", "name": c.name, "input": c.input, "ok": c.result.is_ok(), "local": true, "result": c.result.clone().unwrap_or_else(|e| json!({"error": e}))}));
                        rep.calls.push((c.name.clone(), c.input.clone(), c.result.is_ok()));
                        rep.results.push(c.result.clone().unwrap_or_else(|e| json!({"error": e})));
                    }
                    effects(&fx, emit, &mut rep);
                    emit(json!({"type": "text", "delta": lo.answer}));
                    if let Some((q, o)) = &lo.ask {
                        emit(json!({"type": "ask", "question": q, "options": o}));
                        rep.asked = Some(q.clone());
                    }
                    if matches!(lo.intent.as_str(), "move" | "pick" | "write") {
                        s.goal = Some(text.chars().take(80).collect());
                    }
                    // 모델이 다음에 볼 수 있게 대화에 덧붙임(덧붙이기만)
                    if s.pending_tool.is_none() {
                        s.history.push(json!({"role": "user", "content": [{"type": "text", "text": text}]}));
                        s.history.push(json!({"role": "assistant", "content": [{"type": "text", "text": lo.answer}]}));
                    }
                    rep.route = "local".into();
                    rep.intent = lo.intent;
                    rep.answer = lo.answer;
                    rep.scene = json!({"sim": s.sim.summary(), "steps": s.sim.log.iter().map(|(t, c)| format!("{t}:{c}")).collect::<Vec<_>>()});
                    rep.ms = t0.elapsed().as_secs_f64() * 1e3;
                    emit(json!({"type": "done", "route": "local", "intent": rep.intent, "ms": rep.ms.round(), "cost_usd": 0.0}));
                    return rep;
                }
                router::Outcome::Llm(r) => why = r,
            }
        }
        rep.route_reason = why;
        if ladder.is_empty() || self.key.is_none() {
            let a = if s.lang_ko { "이 명령은 로컬에서 이해하지 못했어요(모델 연결 없음). 더 짧게 말해 주세요." } else { "I couldn't parse that locally (no model available). Please rephrase." };
            emit(json!({"type": "text", "delta": a}));
            rep.route = "unparsed".into();
            rep.intent = "unparsed".into();
            rep.answer = a.into();
            rep.scene = json!({"sim": s.sim.summary(), "steps": s.sim.log.iter().map(|(t, c)| format!("{t}:{c}")).collect::<Vec<_>>()});
            rep.ms = t0.elapsed().as_secs_f64() * 1e3;
            emit(json!({"type": "done", "route": "local", "intent": "unparsed", "ms": rep.ms.round(), "cost_usd": 0.0}));
            return rep;
        }
        // 2) 모델 계단. 계획이 필요한 명령이면 그 종류(move · pick)를 기대함
        let need_plan = router::plan_kind_hint(text, &l.lex);
        // 행동 명령(계획 · 실행)은 처음부터 [cascade] action 모델: 자율 판단(되묻지 않고 알아서)이 정확해야 함. 조회는 계단 그대로
        let ladder: Vec<String> = match (&l.cfg.cascade.action, need_plan, mode.as_str()) {
            (Some(a), Some(_), "cascade") => vec![a.clone()],
            _ => ladder,
        };
        for (k, mk) in ladder.iter().enumerate() {
            let snap_len = s.history.len();
            let snap_pend = s.pending_tool.clone();
            let m = l.cfg.model(mk);
            emit(json!({"type": "route", "model": m.id, "effort": m.effort, "reason": rep.route_reason}));
            let mut res = self.llm_turn(&l, &m, s, text, emit, &mut rep);
            // 계획이 필요한 명령(옮겨 · 집어 …)인데 그 종류 계획 카드 없이 끝났으면(되묻기 · 거절 아님) 위 모델로 — 실패 신호 없는 오답 막기
            if res.is_ok() && k + 1 < ladder.len() && rep.asked.is_none() {
                if let Some(kind) = need_plan.filter(|k| *k != "act") {
                    if !rep.plans.iter().any(|p| p["kind"] == kind) {
                        res = Err(Fail::Escalate(format!("expected a {kind} plan, none was made")));
                    }
                }
            }
            match res {
                Ok(()) => {
                    rep.route = m.id.clone();
                    rep.intent = "llm".into();
                    break;
                }
                Err(Fail::Escalate(e)) => {
                    // 실패한 가지는 버리고(기록은 명령 전으로) 위 모델로
                    s.history.truncate(snap_len);
                    s.pending_tool = snap_pend;
                    rep.calls.clear();
                    rep.results.clear();
                    rep.plans.clear();
                    if k + 1 < ladder.len() {
                        rep.escalated = true;
                        rep.escalate_reason = Some(e.clone());
                        emit(json!({"type": "escalate", "from": m.id, "reason": e}));
                        emit(json!({"type": "text_reset"}));
                    } else {
                        rep.route = m.id.clone();
                        rep.error = Some(e.clone());
                        let a = if s.lang_ko { format!("처리하지 못했어요: {e}") } else { format!("Sorry, that failed: {e}") };
                        emit(json!({"type": "text", "delta": a}));
                        rep.answer = a;
                    }
                }
            }
        }
        if rep.asked.is_none() && rep.error.is_none() {
            s.goal = Some(text.chars().take(80).collect());
        }
        rep.scene = json!({"sim": s.sim.summary(), "steps": s.sim.log.iter().map(|(t, c)| format!("{t}:{c}")).collect::<Vec<_>>()});
        rep.ms = t0.elapsed().as_secs_f64() * 1e3;
        emit(json!({"type": "done", "route": rep.route, "ms": rep.ms.round(), "cost_usd": (rep.cost_usd * 1e5).round() / 1e5, "usage": rep.usage, "escalated": rep.escalated}));
        rep
    }

    fn llm_turn(&self, l: &Loaded, m: &config::ModelCfg, s: &mut Session, text: &str, emit: &mut dyn FnMut(Value), rep: &mut TurnReport) -> Result<(), Fail> {
        let key = self.key.as_deref().ok_or(Fail::Escalate("no api key".into()))?;
        let defs = tools::defs(l);
        let price = l.cfg.price.get(&m.id).cloned().unwrap_or_default();
        let st = s.state_line();
        let utext = if st.is_empty() { text.to_string() } else { format!("{st}\n\n{text}") };
        let mut content = vec![];
        if let Some((tid, mut pend)) = s.pending_tool.take() {
            pend.push(json!({"type": "tool_result", "tool_use_id": tid, "content": format!("user replied: {text}")}));
            content = pend;
            if !st.is_empty() {
                content.push(json!({"type": "text", "text": st}));
            }
        } else {
            content.push(json!({"type": "text", "text": utext}));
            // 로컬 검사가 막힘을 찾았으면 그 숫자를 함께(모델이 방향을 지킨 채 막는 물체를 치우게)
            if rep.route_reason.starts_with("blocked") {
                content.push(json!({"type": "text", "text": format!("[automatic local check, not from the user] {}. Keep the requested direction: clear the blocker first (push it further the same way or sideways), then move the object. Never place it against the requested direction.", rep.route_reason)}));
            }
        }
        s.history.push(json!({"role": "user", "content": content}));
        let mut facts = verify::Facts::default();
        let mut tool_err = 0;
        let mut retried = false;
        for _ in 0..l.cfg.max_rounds {
            let body = llm::body(l, m, &defs, &s.history, l.cfg.stream);
            let r = llm::call(key, &body, &mut |d| emit(json!({"type": "text", "delta": d}))).map_err(Fail::Escalate)?;
            rep.rounds += 1;
            rep.usage.add(&r.usage);
            let p = l.cfg.price.get(&r.model).cloned().unwrap_or(price.clone());
            rep.cost_usd += r.usage.cost(&p);
            match r.stop_reason.as_str() {
                "refusal" => return Err(Fail::Escalate("refusal".into())),
                "max_tokens" => return Err(Fail::Escalate("max_tokens".into())),
                _ => {}
            }
            s.history.push(json!({"role": "assistant", "content": r.content}));
            let uses: Vec<Value> = r.content.iter().filter(|c| c["type"] == "tool_use").cloned().collect();
            if !uses.is_empty() {
                let mut results = vec![];
                let mut asked: Option<(String, String, Vec<String>)> = None;
                let mut fx = tools::Effects::default();
                for u in &uses {
                    let (name, input, id) = (u["name"].as_str().unwrap_or(""), &u["input"], u["id"].as_str().unwrap_or("").to_string());
                    emit(json!({"type": "tool", "name": name, "input": input}));
                    if name == "ask_user" {
                        let opts = input["options"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
                        asked = Some((id, input["question"].as_str().unwrap_or("").to_string(), opts));
                        rep.calls.push((name.into(), input.clone(), true));
                        continue;
                    }
                    let res = tools::exec(name, input, s, self.world.as_ref(), l, &mut fx);
                    rep.calls.push((name.into(), input.clone(), res.is_ok()));
                    match res {
                        Ok(v) => {
                            facts.add(name, &v);
                            rep.results.push(v.clone());
                            results.push(json!({"type": "tool_result", "tool_use_id": id, "content": v.to_string()}));
                        }
                        Err(e) => {
                            tool_err += 1;
                            rep.results.push(json!({"error": e}));
                            emit(json!({"type": "tool_error", "name": name, "error": e}));
                            results.push(json!({"type": "tool_result", "tool_use_id": id, "content": format!("error: {e}"), "is_error": true}));
                        }
                    }
                }
                effects(&fx, emit, rep);
                if let Some((id, q, opts)) = asked {
                    // 빈 · 자리표시 되물음(모델 실수)은 실패 신호: 위 모델로
                    let ql = q.trim().to_lowercase();
                    if ql.chars().count() < 6 || ql.contains("placeholder") {
                        return Err(Fail::Escalate(format!("empty ask_user question: {q}")));
                    }
                    s.pending_tool = Some((id, results));
                    emit(json!({"type": "ask", "question": q, "options": opts}));
                    let shown = r.content.iter().filter(|c| c["type"] == "text").filter_map(|c| c["text"].as_str()).collect::<String>();
                    if shown.trim().is_empty() {
                        emit(json!({"type": "text", "delta": q}));
                    }
                    rep.asked = Some(q.clone());
                    rep.answer = format!("{shown}{q}");
                    return Ok(());
                }
                s.history.push(json!({"role": "user", "content": results}));
                if tool_err >= 3 {
                    return Err(Fail::Escalate("repeated tool errors".into()));
                }
                continue;
            }
            let answer: String = r.content.iter().filter(|c| c["type"] == "text").filter_map(|c| c["text"].as_str()).collect::<Vec<_>>().join("");
            if let Some(bad) = verify::check(&answer, &facts) {
                // 한 번 고치게 함. 그래도 맞지 않으면 답은 내되 경고로 남김(도구 결과에 없는 하위 개수 등)
                if !retried {
                    retried = true;
                    emit(json!({"type": "text_reset"}));
                    s.history.push(json!({"role": "user", "content": [{"type": "text", "text": format!("[automatic check, not from the user] {bad}. Give your answer to the user again, in the user's language, using only numbers that appear in tool results (do not count list items yourself), and do not mention this check.")}]}));
                    continue;
                }
                rep.verify_warning = Some(bad);
            }
            rep.answer = answer;
            return Ok(());
        }
        Err(Fail::Escalate("max rounds".into()))
    }

    // ---------------------------------------------------------------- 웹 세션(비동기 명령 + 사건 읽기)
    pub fn slot(&self, sid: &str) -> Arc<Slot> {
        let mut g = self.slots.lock().unwrap();
        g.entry(sid.to_string()).or_insert_with(|| Arc::new(Slot { sess: Mutex::new(Session::new(sid)), events: Mutex::new(vec![]), busy: AtomicBool::new(false) })).clone()
    }

    /// 명령을 뒤에서 처리 시작. 이미 처리 중이면 거절
    pub fn post(self: &Arc<Self>, sid: &str, text: &str, mode: Option<String>) -> Value {
        let slot = self.slot(sid);
        if slot.busy.swap(true, Ordering::SeqCst) {
            return json!({"ok": false, "error": "busy"});
        }
        let since = {
            let mut ev = slot.events.lock().unwrap();
            ev.push(json!({"type": "user", "text": text}));
            ev.len() - 1
        };
        let (me, text) = (self.clone(), text.to_string());
        std::thread::spawn(move || {
            let mut sess = slot.sess.lock().unwrap();
            let sl = slot.clone();
            let rep = me.turn(&mut sess, &text, mode.as_deref(), &mut |e| sl.events.lock().unwrap().push(e));
            eprintln!("agent[{}]: {} → {} {:.0} ms ${:.5} {:?}", sess.id, text, rep.route, rep.ms, rep.cost_usd, rep.calls.iter().map(|c| c.0.as_str()).collect::<Vec<_>>());
            slot.busy.store(false, Ordering::SeqCst);
        });
        json!({"ok": true, "since": since})
    }

    pub fn poll(&self, sid: &str, since: usize) -> Value {
        let slot = self.slot(sid);
        let ev = slot.events.lock().unwrap();
        let s = since.min(ev.len());
        json!({"events": ev[s..], "next": ev.len(), "busy": slot.busy.load(Ordering::SeqCst)})
    }

    pub fn confirm(&self, sid: &str, plan: &str) -> Value {
        let slot = self.slot(sid);
        let Ok(l) = self.files.get() else { return json!({"ok": false}) };
        let mut s = slot.sess.lock().unwrap();
        let r = tools::confirm(plan, &mut s, self.world.as_ref(), &l);
        let v = match r {
            Ok(v) => v,
            Err(e) => json!({"ok": false, "error": e}),
        };
        slot.events.lock().unwrap().push(json!({"type": "confirmed", "plan_id": plan, "result": v}));
        v
    }

    pub fn reset(&self, sid: &str) {
        self.slots.lock().unwrap().remove(sid);
    }
}

fn effects(fx: &tools::Effects, emit: &mut dyn FnMut(Value), rep: &mut TurnReport) {
    if !fx.highlight.is_empty() {
        let mut ids = fx.highlight.clone();
        let mut seen = std::collections::HashSet::new();
        ids.retain(|i| seen.insert(*i));
        emit(json!({"type": "highlight", "ids": ids}));
    }
    for pid in &fx.withdraw {
        emit(json!({"type": "plan_withdraw", "plan_id": pid}));
    }
    for c in &fx.plan_cards {
        emit(json!({"type": "plan", "card": c}));
        rep.plans.push(c.clone());
    }
}
