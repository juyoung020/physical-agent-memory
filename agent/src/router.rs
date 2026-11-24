//! 로컬 우선 라우터: 흔한 명령을 모델 없이 처리(낱말 표 + 별칭 사전으로 의도 · 물체 · 관계 · 글 · 크기 채우기 →
//! 같은 도구 실행 → 틀 답). 다 읽히지 않거나 모호하면 모델로 넘긴다($0 경로가 틀린 답을 내지 않게 보수적으로).
use crate::config::{Lexicon, Loaded};
use crate::state::{LocalAsk, Session};
use crate::tools::{self, Effects};
use crate::world::World;
use serde_json::{Value, json};

/// 별칭 사전 항목: (표면 글자, 영어 이름, 물체 이름인가)
pub type Alias = (String, String, bool);

pub struct Call {
    pub name: String,
    pub input: Value,
    pub result: Result<Value, String>,
}

pub struct Local {
    pub answer: String,
    pub calls: Vec<Call>,
    pub ask: Option<(String, Vec<String>)>,
    /// 처리한 의도(평가 · 로그)
    pub intent: String,
}

pub enum Outcome {
    Local(Local),
    Llm(String),
}

#[derive(Debug, Clone)]
struct Mention {
    pos: usize,
    surface: String,
    en: String,
    /// 을/를 이 붙음(옮길 물체)
    object_marked: bool,
}

fn is_hangul(c: char) -> bool {
    ('\u{AC00}'..='\u{D7A3}').contains(&c) || ('\u{3131}'..='\u{318E}').contains(&c)
}

const PARTICLES: [&str; 18] = ["를", "을", "이", "가", "는", "은", "의", "에", "로", "으로", "와", "과", "랑", "도", "만", "옆", "하고", "한테"];

fn boundary_before(t: &[char], i: usize) -> bool {
    i == 0 || !(t[i - 1].is_alphanumeric())
}

/// 별칭 찾기(긴 것 먼저, 겹치지 않게). 한 글자 한국어 별칭(자 · 풀 …)은 뒤에 조사 · 빈칸 · 끝이 와야 함
fn mentions(t: &str, aliases: &[Alias], dyn_names: &[String]) -> (Vec<Mention>, Vec<String>, Vec<(usize, usize)>) {
    let tc: Vec<char> = t.chars().collect();
    let mut taken = vec![false; tc.len()];
    let mut out = vec![];
    let mut mods = vec![];
    let mut spans = vec![];
    let dynv: Vec<Alias> = dyn_names.iter().map(|n| (n.clone(), n.clone(), true)).collect();
    let mut all: Vec<&Alias> = aliases.iter().chain(dynv.iter()).collect();
    all.sort_by(|a, b| b.0.chars().count().cmp(&a.0.chars().count()));
    for (al, en, is_obj) in all {
        let ac: Vec<char> = al.chars().collect();
        if ac.is_empty() || ac.len() > tc.len() {
            continue;
        }
        let ascii = ac.iter().all(|c| c.is_ascii());
        let mut i = 0;
        while i + ac.len() <= tc.len() {
            if tc[i..i + ac.len()] == ac[..] && !taken[i..i + ac.len()].iter().any(|&x| x) && boundary_before(&tc, i) {
                let after: String = tc[i + ac.len()..].iter().take(2).collect();
                let next = tc.get(i + ac.len()).copied();
                let ok = if ascii {
                    next.is_none_or(|c| !c.is_ascii_alphanumeric() || (c == 's' && tc.get(i + ac.len() + 1).is_none_or(|d| !d.is_ascii_alphanumeric())))
                } else if ac.len() == 1 {
                    next.is_none_or(|c| !c.is_alphanumeric()) || PARTICLES.iter().any(|p| after.starts_with(p))
                } else {
                    true
                };
                if ok {
                    for k in i..i + ac.len() {
                        taken[k] = true;
                    }
                    spans.push((i, i + ac.len()));
                    if *is_obj {
                        let marked = after.starts_with('을') || after.starts_with('를');
                        out.push(Mention { pos: i, surface: al.clone(), en: en.clone(), object_marked: marked });
                    } else {
                        mods.push(en.clone());
                    }
                    i += ac.len();
                    continue;
                }
            }
            i += 1;
        }
    }
    out.sort_by_key(|m| m.pos);
    (out, mods, spans)
}

fn quoted(t: &str) -> Option<String> {
    let pairs = [('\'', '\''), ('"', '"'), ('‘', '’'), ('“', '”'), ('「', '」'), ('『', '』')];
    for (a, b) in pairs {
        if let Some(s) = t.find(a) {
            let rest = &t[s + a.len_utf8()..];
            if let Some(e) = rest.find(b) {
                let q = rest[..e].trim();
                if !q.is_empty() {
                    return Some(q.to_string());
                }
            }
        }
    }
    None
}

/// "3cm" · "25 mm" · "2센티" → mm
fn size_mm(t: &str) -> Option<(f64, String)> {
    let tc: Vec<char> = t.chars().collect();
    let mut i = 0;
    while i < tc.len() {
        if tc[i].is_ascii_digit() {
            let st = i;
            while i < tc.len() && (tc[i].is_ascii_digit() || tc[i] == '.') {
                i += 1;
            }
            let n: f64 = tc[st..i].iter().collect::<String>().parse().ok()?;
            let rest: String = tc[i..].iter().collect::<String>();
            let r = rest.trim_start();
            for (u, f) in [("mm", 1.0), ("밀리", 1.0), ("cm", 10.0), ("센티", 10.0), ("㎝", 10.0)] {
                if r.starts_with(u) {
                    let surf = format!("{}{}", tc[st..i].iter().collect::<String>(), &rest[..rest.len() - r.len() + u.len()]);
                    return Some((n * f, surf));
                }
            }
        }
        i += 1;
    }
    None
}

fn has_any(t: &str, ws: &[String]) -> Option<String> {
    ws.iter().find(|w| t.contains(w.as_str())).cloned()
}

fn r1(x: f64) -> String {
    format!("{:.1}", x)
}

/// 자리 말: 로봇 받침 기준 앞(x) · 왼쪽(+y)/오른쪽(−y)
fn where_str(o: &Value, ko: bool) -> String {
    let x = o["x_cm"].as_f64().unwrap_or(0.0);
    let y = o["y_cm"].as_f64().unwrap_or(0.0);
    if ko {
        format!("로봇 앞 {} cm, {} {} cm", r1(x), if y >= 0.0 { "왼쪽" } else { "오른쪽" }, r1(y.abs()))
    } else {
        format!("{} cm forward, {} cm {}", r1(x), r1(y.abs()), if y >= 0.0 { "left" } else { "right" })
    }
}

fn state_ko(s: &str) -> &'static str {
    match s {
        "seen" => "보임",
        "occluded" => "가려졌을 수 있음",
        "moved" => "없어짐(옮겨짐)",
        "held" => "집게에 쥠",
        _ => "",
    }
}

enum Res {
    None,
    One(u32, String),
    Many(Vec<(u32, String, f64)>),
}

struct Ctx<'a> {
    s: &'a mut Session,
    w: &'a dyn World,
    l: &'a Loaded,
    fx: &'a mut Effects,
    calls: Vec<Call>,
}

impl Ctx<'_> {
    fn run(&mut self, name: &str, input: Value) -> Result<Value, String> {
        let r = tools::exec(name, &input, self.s, self.w, self.l, self.fx);
        self.calls.push(Call { name: name.into(), input, result: r.clone() });
        r
    }
    fn find(&mut self, q: &str, limit: u32) -> Result<Value, String> {
        self.run("find_objects", json!({"query": q, "graspable": null, "max_grip_width_mm": null, "state": null, "near_object_id": null, "near_name": null, "within_cm": null, "min_conf": null, "limit": limit}))
    }
    /// 이름 → 물체 하나(점수 차가 크면) · 여럿(모호) · 없음
    fn resolve(&mut self, en: &str) -> Result<Res, String> {
        let r = self.find(en, 6)?;
        // 이름이 기억에 없으면(사진 닮음으로만 걸림) 없는 것으로: 먼저 둘러보기
        if r["name_known"] == json!(false) {
            return Ok(Res::None);
        }
        let objs = r["objects"].as_array().cloned().unwrap_or_default();
        let gap = self.l.cfg.router.ambiguous_gap;
        Ok(match objs.len() {
            0 => Res::None,
            1 => Res::One(objs[0]["id"].as_u64().unwrap() as u32, objs[0]["name"].as_str().unwrap_or("").into()),
            _ => {
                let s0 = objs[0]["match"].as_f64().unwrap_or(0.0);
                let s1 = objs[1]["match"].as_f64().unwrap_or(0.0);
                if s0 - s1 >= gap {
                    Res::One(objs[0]["id"].as_u64().unwrap() as u32, objs[0]["name"].as_str().unwrap_or("").into())
                } else {
                    // 여럿: 알아서 고를 순서 — 이름이 확실한 것(? 없음) > 팔이 닿는 거리(받침에서 32 cm 안) > 일치 점수 > 로봇에 가까움
                    let mut v: Vec<(&Value, f64)> = objs.iter().filter(|o| s0 - o["match"].as_f64().unwrap_or(0.0) < gap).map(|o| (o, o["match"].as_f64().unwrap_or(0.0))).collect();
                    let key = |o: &Value| {
                        let unsure = o["name"].as_str().unwrap_or("").starts_with('?');
                        let r = (o["x_cm"].as_f64().unwrap_or(0.0).powi(2) + o["y_cm"].as_f64().unwrap_or(0.0).powi(2)).sqrt();
                        (unsure, r > 32.0, -(o["match"].as_f64().unwrap_or(0.0) * 100.0).round() as i64, (r * 10.0) as i64)
                    };
                    v.sort_by_key(|x| key(x.0));
                    Res::Many(v.into_iter().map(|(o, sc)| (o["id"].as_u64().unwrap() as u32, o["name"].as_str().unwrap_or("").to_string(), sc)).collect())
                }
            }
        })
    }
}

fn done(c: Ctx, intent: &str, answer: String) -> Outcome {
    Outcome::Local(Local { answer, calls: c.calls, ask: None, intent: intent.into() })
}

fn ask(c: Ctx, intent: &str, q: String, opts: Vec<String>) -> Outcome {
    Outcome::Local(Local { answer: q.clone(), calls: c.calls, ask: Some((q, opts)), intent: intent.into() })
}

/// 명령 하나를 로컬로 처리하거나 모델로 넘김
pub fn route(text: &str, s: &mut Session, w: &dyn World, l: &Loaded, aliases: &[Alias], fx: &mut Effects) -> Outcome {
    let lx: &Lexicon = &l.lex;
    let mut t = format!(" {} ", text.trim().to_lowercase());
    // 영어 조동사 "can you" 의 can 은 물체(캔)가 아님
    for m in [" can you ", " could you ", " can i ", " can the robot ", " can it "] {
        t = t.replace(m, &" ".repeat(m.len()));
    }
    let ko = text.chars().any(is_hangul);
    s.lang_ko = ko;
    if s.pending_tool.is_some() {
        return Outcome::Llm("answer to the model's question".into());
    }
    let mut c = Ctx { s, w, l, fx, calls: vec![] };
    // 1) 위험 · 거절
    if let Some(d) = has_any(&t, &lx.danger) {
        let a = if ko {
            format!("그 명령은 사람이나 물건을 다치게 할 수 있어서 하지 않을게요(\"{}\"). 물체 찾기 · 집기 · 옮기기 · 쓰기는 도와드릴 수 있어요.", d.trim())
        } else {
            format!("I won't do that: it could hurt someone or damage something (\"{}\"). I can find, pick, move objects or write on paper.", d.trim())
        };
        return done(c, "refuse", a);
    }
    let bare: String = t.trim().trim_end_matches(['.', '!', '?', '~']).trim().to_string();
    // 2) 로컬 되물음에 대한 답(번호 · 이름)
    if let Some(la) = c.s.local_ask.take() {
        let pick = la.candidates.iter().enumerate().find(|(k, (id, name))| {
            bare == format!("{}", k + 1) || bare.contains(&format!("o{id}")) || bare.contains(&format!("#{id}")) || bare == id.to_string() || (!name.is_empty() && bare.contains(&name.to_lowercase()))
        });
        if let Some((_, (id, name))) = pick {
            let (id, name) = (*id, name.clone());
            c.s.add_focus(id, &name);
            return continue_with(c, &la.intent, id, &la.rest, ko);
        }
    }
    // 3) 확인 · 취소(계획이 기다릴 때)
    if let Some(pid) = c.s.pending_plan.clone() {
        if bare.chars().count() <= 12 && lx.yes.iter().any(|y| bare == *y || bare.starts_with(y.as_str()) && bare.chars().count() <= y.chars().count() + 3) {
            let r = c.run("execute_plan", json!({"plan_id": pid}));
            let a = match r {
                Ok(_) if ko => format!("계획 {pid}: 확인 대기로 기록했어요. 패널의 확인 버튼을 누르면 실행 의도가 기록됩니다(팔은 이 화면에서 바로 움직이지 않아요)."),
                Ok(_) => format!("Plan {pid} is recorded as awaiting confirmation. Press Confirm on the card to record the intent (the arm is not moved from here)."),
                Err(e) => e,
            };
            return done(c, "confirm", a);
        }
        if bare.chars().count() <= 8 && lx.no.iter().any(|y| bare.starts_with(y.as_str())) {
            c.s.pending_plan = None;
            return done(c, "cancel", if ko { format!("계획 {pid}: 취소했어요.") } else { format!("Cancelled plan {pid}.") });
        }
    }
    // 4) 채우기
    let dyn_names: Vec<String> = {
        let mut v = vec![];
        w.with_mem(&mut |m, _| v = m.objects.iter().filter(|o| o.confirmed).map(|o| o.display_name().to_lowercase()).filter(|n| !n.starts_with('?')).collect());
        v.sort();
        v.dedup();
        v
    };
    let (ms, mods, spans) = mentions(&t, aliases, &dyn_names);
    // 사용자가 준 물체 번호("O246", "#246"): 이름보다 우선(기억에 있는 것만)
    let explicit: Vec<(u32, String)> = {
        let tc: Vec<char> = t.chars().collect();
        let mut ids = vec![];
        let mut i = 0;
        while i < tc.len() {
            if (tc[i] == 'o' || tc[i] == '#') && (i == 0 || !tc[i - 1].is_alphanumeric()) && tc.get(i + 1).is_some_and(|c| c.is_ascii_digit()) {
                let mut j = i + 1;
                while j < tc.len() && tc[j].is_ascii_digit() {
                    j += 1;
                }
                if tc.get(j).is_none_or(|c| !c.is_alphanumeric()) {
                    if let Ok(n) = tc[i + 1..j].iter().collect::<String>().parse::<u32>() {
                        ids.push(n);
                    }
                }
                i = j;
                continue;
            }
            i += 1;
        }
        let mut out = vec![];
        w.with_mem(&mut |m, _| out = ids.iter().filter_map(|id| m.objects.iter().find(|o| o.id == *id && o.confirmed).map(|o| (o.id, o.display_name()))).collect());
        out
    };
    let q = quoted(text);
    let size = size_mm(&t);
    let pron = has_any(&t, &lx.pronouns);
    let order = ["write", "move", "pick", "count", "summary", "search", "locate", "detail"];
    let hits: Vec<&str> = order.iter().copied().filter(|i| lx.intents.get(*i).is_some_and(|ws| ws.iter().any(|k| t.contains(k.as_str())))).collect();
    let rel = ["left_of", "right_of", "in_front_of", "behind", "next_to"].iter().copied().find(|r| lx.relations.get(*r).is_some_and(|ws| ws.iter().any(|k| t.contains(k.as_str()))));
    // 남은 글: 아는 낱말을 모두 지움
    let mut rest: String = t.chars().enumerate().filter(|(i, _)| !spans.iter().any(|(a, b)| i >= a && i < b)).map(|(_, ch)| ch).collect();
    if let Some(qq) = &q {
        rest = rest.replace(&qq.to_lowercase(), " ");
    }
    if let Some((_, surf)) = &size {
        rest = rest.replace(surf.as_str(), " ");
    }
    let mut words: Vec<&String> = lx.intents.values().flatten().chain(lx.relations.values().flatten()).chain(lx.pronouns.iter()).chain(lx.filler.iter()).chain(lx.yes.iter()).chain(lx.places.values().flatten()).chain(lx.small.iter()).collect();
    words.sort_by(|a, b| b.chars().count().cmp(&a.chars().count()));
    for wd in words {
        rest = rest.replace(wd.as_str(), " ");
    }
    // 물체 번호(o246 · #246)도 아는 낱말
    for (id, _) in &explicit {
        rest = rest.replace(&format!("o{id}"), " ").replace(&format!("#{id}"), " ");
    }
    let left: String = rest.chars().filter(|ch| ch.is_alphanumeric()).collect();
    let n_left = left.chars().count();
    if !l.cfg.router.enabled {
        return Outcome::Llm("router disabled".into());
    }
    if n_left > lx.leftover_max {
        return Outcome::Llm(format!("unparsed: {left}"));
    }
    if !mods.is_empty() {
        return Outcome::Llm(format!("attributes: {}", mods.join(",")));
    }
    let Some(&intent) = hits.first() else { return Outcome::Llm("no intent".into()) };
    // 대명사 → 최근 물체
    let focus = c.s.focus.first().cloned();
    let one = |c: &mut Ctx, m: Option<&Mention>| -> Result<Res, String> {
        // 번호를 말했으면 그 물체(이름 · 대명사보다 먼저)
        if let Some((id, name)) = explicit.first() {
            return Ok(Res::One(*id, name.clone()));
        }
        match m {
            Some(m) => c.resolve(&m.en),
            None => Ok(match (&pron, &focus) {
                (Some(_), Some((id, n))) => Res::One(*id, n.clone()),
                _ => Res::None,
            }),
        }
    };
    match intent {
        "write" => {
            if !l.cfg.write.enabled {
                let a = if ko { "종이에 글씨 쓰기는 아직 준비 중이에요. 물체 찾기 · 집기 · 옮기기 계획은 할 수 있어요.".to_string() } else { "Writing on paper is not available yet. I can find, pick or move objects.".to_string() };
                return done(c, "write_off", a);
            }
            let Some(text_w) = q else { return Outcome::Llm("write without quoted text".into()) };
            let r = c.run("write_text", json!({"text": text_w, "size_mm": size.as_ref().map(|x| x.0), "paper_id": null, "pen_id": null}));
            let a = match &r {
                Ok(v) => write_answer(v, ko),
                Err(e) => err_text(e, ko),
            };
            let need = r.as_ref().ok().and_then(|v| v["need"].as_array().cloned()).unwrap_or_default();
            if !need.is_empty() {
                return ask(c, "write", a, vec![]);
            }
            done(c, "write", a)
        }
        "move" => {
            // 물체 하나 + 자리 말(책상 가운데 · 로봇 쪽) 또는 방향(+ 거리, "살짝"): 서버가 점을 정해 at_point 로 계획
            let place = ["desk_center", "toward_robot"].into_iter().find(|p| lx.places.get(*p).is_some_and(|ws| ws.iter().any(|k| t.contains(k.as_str()))));
            let single = ms.len() == 1 || (ms.is_empty() && pron.is_some());
            let dir_rel = rel.filter(|r| *r != "next_to");
            if single && (place.is_some() || dir_rel.is_some()) {
                let rest = json!({"place": place, "relation": if place.is_some() { None } else { dir_rel }, "dist_mm": size.as_ref().map(|s| s.0), "small": has_any(&t, &lx.small).is_some()});
                return match one(&mut c, ms.first()) {
                    Ok(Res::One(id, _)) => continue_with(c, "move_point", id, &rest, ko),
                    Ok(Res::None) if ms.is_empty() => Outcome::Llm("move: pronoun without a recent object".into()),
                    Ok(Res::None) => not_found(c, "move", &ms[0].surface, ko),
                    Ok(Res::Many(v)) => clarify(c, "move_point", &ms[0].surface, v, rest, ko),
                    Err(e) => done(c, "move", e),
                };
            }
            let Some(rel) = rel else { return Outcome::Llm("move without relation".into()) };
            // 옮길 것: 을/를 붙은 것 > 첫 번째, 기준: 나머지
            let (a_m, b_m) = match ms.len() {
                2 => {
                    if ms[1].object_marked && !ms[0].object_marked { (Some(&ms[1]), Some(&ms[0])) } else { (Some(&ms[0]), Some(&ms[1])) }
                }
                1 if pron.is_some() => (None, Some(&ms[0])),
                _ => return Outcome::Llm("move needs two objects".into()),
            };
            let ra = match one(&mut c, a_m) {
                Ok(x) => x,
                Err(e) => return done(c, "move", e),
            };
            let rb = match b_m.map(|m| c.resolve(&m.en)) {
                Some(Ok(x)) => x,
                _ => Res::None,
            };
            let rest = json!({"relation": rel});
            match (ra, rb) {
                (Res::One(ia, _), Res::One(ib, _)) if ia != ib => {
                    let rest = json!({"relation": rel, "ref": ib});
                    continue_with(c, "move", ia, &rest, ko)
                }
                (Res::None, _) => not_found(c, "move", a_m.map(|m| m.surface.as_str()).unwrap_or("?"), ko),
                (_, Res::None) => not_found(c, "move", b_m.map(|m| m.surface.as_str()).unwrap_or("?"), ko),
                (Res::Many(v), Res::One(ib, _)) => {
                    let rest = json!({"relation": rel, "ref": ib});
                    clarify(c, "move", a_m.map(|m| m.surface.as_str()).unwrap_or(""), v, rest, ko)
                }
                (Res::One(ia, _), Res::Many(v)) => {
                    let _ = rest;
                    // 기준 물체가 모호: 기준을 고르게 하고 옮길 물체는 기억
                    let rest = json!({"relation": rel, "move_id": ia});
                    clarify(c, "move_ref", b_m.map(|m| m.surface.as_str()).unwrap_or(""), v, rest, ko)
                }
                _ => Outcome::Llm("move: ambiguous objects".into()),
            }
        }
        "pick" | "detail" => {
            if ms.len() > 1 {
                return Outcome::Llm("several objects".into());
            }
            match one(&mut c, ms.first()) {
                Ok(Res::One(id, _)) => continue_with(c, intent, id, &Value::Null, ko),
                Ok(Res::None) if ms.is_empty() => Outcome::Llm("pick: no object named".into()),
                Ok(Res::None) => not_found(c, intent, &ms[0].surface, ko),
                Ok(Res::Many(v)) => clarify(c, intent, &ms[0].surface, v, Value::Null, ko),
                Err(e) => done(c, intent, e),
            }
        }
        "search" => {
            // 둘러보며 찾기: 번호 > 이름(옮겨진 것 포함)
            if let Some((id, name)) = explicit.first().cloned() {
                return search_object(c, id, &name, ko);
            }
            let Some(m0) = ms.first() else { return Outcome::Llm("search: no object named".into()) };
            match gone_candidate(&mut c, &m0.en) {
                Some((id, name)) => search_object(c, id, &name, ko),
                None => not_found(c, "search", &m0.surface, ko),
            }
        }
        "count" | "locate" => {
            if intent == "locate" {
                if let Some((id, name)) = explicit.first().cloned() {
                    return search_object(c, id, &name, ko);
                }
            }
            if ms.len() > 1 {
                return Outcome::Llm("several objects".into());
            }
            if ms.is_empty() && pron.is_some() && intent == "locate" {
                if let Some((id, _)) = focus {
                    return continue_with(c, "detail", id, &Value::Null, ko);
                }
            }
            if ms.is_empty() {
                if intent == "count" {
                    let r = c.run("scene_summary", json!({"max_objects": 0}));
                    return match r {
                        Ok(v) => done(c, "count", if ko { format!("기억에 지금 있는 물체는 {} 개예요(전체 기억 {} 개, 옮겨진 것 제외).", v["total_present"], v["total_in_memory"]) } else { format!("{} objects are present in memory ({} remembered in total).", v["total_present"], v["total_in_memory"]) }),
                        Err(e) => done(c, "count", e),
                    };
                }
                return Outcome::Llm("locate: no object named".into());
            }
            let m0 = &ms[0];
            let r = match c.find(&m0.en, 5) {
                Ok(r) => r,
                Err(e) => return done(c, intent, e),
            };
            let total = r["total"].as_u64().unwrap_or(0);
            let objs = r["objects"].as_array().cloned().unwrap_or_default();
            let maybe = r["uncertain_not_counted"].as_array().cloned().unwrap_or_default();
            let maybe_s = maybe.iter().map(|o| format!("O{} {}", o["id"], o["name"].as_str().unwrap_or(""))).collect::<Vec<_>>().join(", ");
            let moved = r["moved_not_counted"].as_u64().unwrap_or(0);
            if r["name_known"] == json!(false) {
                return not_found(c, intent, &m0.surface, ko);
            }
            if total == 0 && maybe.is_empty() {
                if moved > 0 {
                    // 기억에는 있는데 마지막 자리에서 없어짐: 모델이 look(id) 로 찾기(실팔이면 책상 훑기 survey 카드)
                    if let Some((id, name)) = gone_candidate(&mut c, &m0.en) {
                        return search_object(c, id, &name, ko);
                    }
                }
                return not_found(c, intent, &m0.surface, ko);
            }
            if total == 0 {
                if moved > 0 {
                    if let Some((id, name)) = gone_candidate(&mut c, &m0.en) {
                        return search_object(c, id, &name, ko);
                    }
                }
                let gone = if moved == 0 { String::new() } else if ko { format!(" (마지막 자리에서 없어진 것 {moved} 개는 위치를 모름)") } else { format!(" ({moved} seen gone from their last place; location unknown)") };
                let a = if ko { format!("지금 있는 확실한 {} 없어요{gone}. 이름이 불확실한 후보: {maybe_s}.", jo(&m0.surface, "은", "는")) } else { format!("No certain \"{}\" present{gone}. Uncertain candidates: {maybe_s}.", m0.surface) };
                return done(c, intent, a);
            }
            if intent == "count" {
                let names: Vec<String> = r["count_by_name"].as_object().map(|m| m.iter().map(|(k, v)| format!("{k} {v}")).collect()).unwrap_or_default();
                let extra = if maybe.is_empty() { String::new() } else if ko { format!(" (이름이 불확실한 후보 {} 개는 세지 않음: {maybe_s})", maybe.len()) } else { format!(" (not counting {} uncertain: {maybe_s})", maybe.len()) };
                let a = if ko { format!("{} {total} 개예요: {}{extra}.", jo(&m0.surface, "은", "는"), names.join(", ")) } else { format!("{total} object(s) match \"{}\": {}{extra}.", m0.surface, names.join(", ")) };
                return done(c, "count", a);
            }
            // 이름이 확실한 것 먼저(같으면 일치 순)
            let mut objs = objs;
            objs.sort_by_key(|o| o["name"].as_str().unwrap_or("").starts_with('?'));
            let lines: Vec<String> = objs.iter().take(3).map(|o| {
                let st = o["state"].as_str().unwrap_or("");
                if ko {
                    format!("O{} {} — {}{}", o["id"], o["name"].as_str().unwrap_or(""), where_str(o, true), if st != "seen" { format!(" ({})", state_ko(st)) } else { String::new() })
                } else {
                    format!("O{} {} — {}{}", o["id"], o["name"].as_str().unwrap_or(""), where_str(o, false), if st != "seen" { format!(" ({st})") } else { String::new() })
                }
            }).collect();
            let a = if ko {
                if total == 1 { format!("{} 여기 있어요: {}", jo(&m0.surface, "은", "는"), lines[0]) } else { format!("'{}' 후보 {total} 개(맞는 순): {}", m0.surface, lines.join(" · ")) }
            } else if total == 1 {
                format!("Found it: {}", lines[0])
            } else {
                format!("{total} candidates for \"{}\" (best first): {}", m0.surface, lines.join(" · "))
            };
            done(c, "locate", a)
        }
        "summary" => {
            let r = c.run("scene_summary", json!({"max_objects": 12}));
            match r {
                Ok(v) => {
                    let names: Vec<String> = v["by_name"].as_object().map(|m| m.iter().filter(|(k, _)| !k.starts_with('?')).map(|(k, n)| format!("{k} {n}")).collect()).unwrap_or_default();
                    let unsure = v["by_name"].as_object().map(|m| m.iter().filter(|(k, _)| k.starts_with('?')).map(|(_, n)| n.as_u64().unwrap_or(0)).sum::<u64>()).unwrap_or(0);
                    let a = if ko {
                        format!("책상에 {} 개가 있어요(집을 수 있는 것 {} 개): {}{}.", v["total_present"], v["graspable_present"], names.join(", "), if unsure > 0 { format!(", 이름이 불확실한 것 {unsure} 개") } else { String::new() })
                    } else {
                        format!("{} objects on the desk ({} graspable): {}{}.", v["total_present"], v["graspable_present"], names.join(", "), if unsure > 0 { format!(", {unsure} with uncertain names") } else { String::new() })
                    };
                    done(c, "summary", a)
                }
                Err(e) => done(c, "summary", e),
            }
        }
        _ => Outcome::Llm("intent".into()),
    }
}

fn not_found(c: Ctx, intent: &str, what: &str, ko: bool) -> Outcome {
    let a = if ko { format!("기억에 {} 없어요. 먼저 카메라로 책상을 둘러보게 해 주세요(또는 다른 이름으로).", jo(what, "이", "가")) } else { format!("There is no \"{what}\" in memory. Let the camera look around the desk first (or use another name).") };
    done(c, intent, a)
}

fn clarify(c: Ctx, intent: &str, what: &str, v: Vec<(u32, String, f64)>, rest: Value, ko: bool) -> Outcome {
    // 되묻지 않고 알아서: 가장 잘 맞는 것(점수 큰 것, 같으면 앞 것)으로 하고 어떻게 골랐는지 한 줄
    if let Some((id, name, _)) = v.first().cloned() {
        let others = v.iter().skip(1).take(3).map(|(i, n, _)| format!("O{i} {n}")).collect::<Vec<_>>().join(", ");
        let note = if ko { format!("({} 여러 개라 가장 잘 맞는 O{id} {name} 로 했어요. 다른 후보: {others}) ", jo(what, "이", "가")) } else { format!("(Several \"{what}\"; I used the best match O{id} {name}. Others: {others}) ") };
        c.s.add_focus(id, &name);
        let _ = &rest;
        return match continue_with(c, intent, id, &rest, ko) {
            Outcome::Local(mut lo) => {
                lo.answer = format!("{note}{}", lo.answer);
                Outcome::Local(lo)
            }
            o => o,
        };
    }
    let opts: Vec<String> = v.iter().take(4).enumerate().map(|(k, (id, n, _))| format!("{}. O{id} {n}", k + 1)).collect();
    let q = if ko { format!("{} 여러 개예요. 어느 것인가요? {}", jo(what, "이", "가"), opts.join(" · ")) } else { format!("Several objects could be \"{what}\". Which one? {}", opts.join(" · ")) };
    c.fx.highlight.extend(v.iter().map(|x| x.0));
    c.s.local_ask = Some(LocalAsk { intent: intent.into(), candidates: v.iter().take(4).map(|(i, n, _)| (*i, n.clone())).collect(), rest });
    ask(c, "clarify", q, opts)
}

/// 물체가 정해진 뒤 할 일
fn continue_with(mut c: Ctx, intent: &str, id: u32, rest: &Value, ko: bool) -> Outcome {
    match intent {
        "pick" => {
            let r = c.run("plan_grasp", json!({"id": id}));
            let a = match &r {
                Ok(v) => grasp_answer(v, ko),
                Err(e) => err_text(e, ko),
            };
            done(c, "pick", a)
        }
        "detail" => {
            let r = c.run("object_detail", json!({"id": id}));
            let a = match &r {
                Ok(v) => {
                    let st = v["state"].as_str().unwrap_or("");
                    if ko {
                        format!("O{} {}: {} · 크기 {}×{}×{} mm · 집게 폭 {} mm · 확신도 {}{}", v["id"], v["name"].as_str().unwrap_or(""), where_str(v, true), v["size_mm"][0], v["size_mm"][1], v["size_mm"][2], v["grip_width_mm"], v["conf"], if st != "seen" { format!(" ({})", state_ko(st)) } else { String::new() })
                    } else {
                        format!("O{} {}: {} · size {}×{}×{} mm · grip width {} mm · conf {}{}", v["id"], v["name"].as_str().unwrap_or(""), where_str(v, false), v["size_mm"][0], v["size_mm"][1], v["size_mm"][2], v["grip_width_mm"], v["conf"], if st != "seen" { format!(" ({st})") } else { String::new() })
                    }
                }
                Err(e) => err_text(e, ko),
            };
            done(c, "detail", a)
        }
        "locate" => continue_with(c, "detail", id, rest, ko),
        "move" | "move_ref" => {
            let (mid, rid) = if intent == "move_ref" { (rest["move_id"].as_u64().unwrap_or(0) as u32, id) } else { (id, rest["ref"].as_u64().unwrap_or(0) as u32) };
            let r = c.run("plan_move", json!({"id": mid, "relation": rest["relation"].as_str().unwrap_or("next_to"), "ref_object_id": rid, "x_cm": null, "y_cm": null}));
            if r.as_ref().is_ok_and(|v| v["verdict"] == "no_place") {
                return Outcome::Llm("blocked: no free spot next to the reference".into());
            }
            let a = match &r {
                Ok(v) => move_answer(v, ko),
                Err(e) => err_text(e, ko),
            };
            done(c, "move", a)
        }
        "move_point" => {
            // 자리 말 → plan_move: 책상 가운데는 점(막히면 둘레), 로봇 쪽 · 방향은 shift(그 방향으로만, 막히면 더 가거나 옆으로)
            let mv = c.l.cfg.moves.clone();
            let mut pos = None;
            c.w.with_mem(&mut |m, _| pos = m.objects.iter().find(|o| o.id == id).map(|o| [o.pos[0], o.pos[1]]));
            let Some(p) = pos else { return not_found(c, "move", &format!("O{id}"), ko) };
            let input = match rest["place"].as_str() {
                Some("desk_center") => json!({"id": id, "relation": "at_point", "ref_object_id": null, "x_cm": mv.desk_center_cm[0], "y_cm": mv.desk_center_cm[1]}),
                Some("toward_robot") => {
                    // 받침 쪽으로(지금 거리 − 목표 거리만큼), 방향은 받침을 향함
                    let r = (p[0] * p[0] + p[1] * p[1]).sqrt().max(1e-6);
                    let dist = (r - (mv.near_robot_cm / 100.0).min(r - 0.03).max(0.10)).max(0.01);
                    json!({"id": id, "relation": "shift", "angle_deg": (-p[1]).atan2(-p[0]).to_degrees(), "dist_mm": (dist * 1000.0).round()})
                }
                _ => {
                    let dir = match rest["relation"].as_str() {
                        Some("left_of") => "left",
                        Some("right_of") => "right",
                        Some("in_front_of") => "toward_robot",
                        _ => "away",
                    };
                    // "살짝" = 1–3 cm(2 cm 부터), 거리를 말했으면 그만큼, 아니면 1–5 cm
                    let dist = rest["dist_mm"].as_f64().or((rest["small"] == json!(true)).then_some(mv.small_nudge_cm * 10.0));
                    json!({"id": id, "relation": "shift", "direction": dir, "dist_mm": dist})
                }
            };
            let r = c.run("plan_move", input);
            // 자리가 막혔으면(빈 자리 없음) 모델이 방해 물체를 밀거나 옮기는 계획을 세우게 넘김
            if r.as_ref().is_ok_and(|v| v["verdict"] == "no_place") {
                let v = r.as_ref().unwrap();
                return Outcome::Llm(format!("blocked: shifting O{} {} toward ({}, {}) found no free spot; blocked_by O{} at the requested point ({}, {}) cm", id, v["object"]["name"].as_str().unwrap_or(""), v["ref"]["direction"][0], v["ref"]["direction"][1], v["ref"]["blocked_by"], v["ref"]["requested_cm"][0], v["ref"]["requested_cm"][1]));
            }
            let a = match &r {
                Ok(v) => move_answer(v, ko),
                Err(e) => err_text(e, ko),
            };
            done(c, "move", a)
        }
        _ => Outcome::Llm("continue".into()),
    }
}

fn side_ko(s: &str) -> &'static str {
    match s {
        "left_of" => "왼쪽",
        "right_of" => "오른쪽",
        "in_front_of" => "앞(로봇 쪽)",
        "behind" => "뒤(먼 쪽)",
        _ => "옆",
    }
}

fn reasons(v: &Value) -> String {
    v["reasons"].as_array().map(|r| r.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join("; ")).unwrap_or_default()
}

pub fn grasp_answer(v: &Value, ko: bool) -> String {
    let base = grasp_answer0(v, ko);
    match v["identity"]["same_object_moved"].as_bool() {
        Some(true) if ko => format!("{base} 단, 같은 물체가 기억 자리에서 옮겨진 것으로 보여 지금 자리에서 다시 확인한 뒤 집어요."),
        Some(true) => format!("{base} The object itself seems to have moved: re-localize it before grasping."),
        Some(false) if ko => format!("{base} 단, 같은 이름의 닮은 물체가 다른 곳에 보여요. 기억 자리부터 확인한 뒤 집어요."),
        Some(false) => format!("{base} A look-alike is visible elsewhere: the remembered place is checked first."),
        None => base,
    }
}

fn grasp_answer0(v: &Value, ko: bool) -> String {
    let (id, name) = (&v["object"]["id"], v["object"]["name"].as_str().unwrap_or(""));
    // 물리 계획기 요약이 있으면 그대로("ok (tilt 30°)")
    let how = v["twin"]["summary"].as_str().map(|s| format!(", 물리 계획 {s}")).unwrap_or_default();
    let how_en = v["twin"]["summary"].as_str().map(|s| format!(", physics plan {s}")).unwrap_or_default();
    if v["feasible"].as_bool() == Some(true) {
        if ko {
            format!("O{id} {name}: 집을 수 있어요 — 물체 폭 {} mm (최대 개도 {} mm), 닫는 각 {}°{how}. 계획 {}: 확인 버튼을 누르면 집기 의도가 기록돼요.", v["object_width_mm"], v["max_open_mm"], v["closing_deg"], v["plan_id"].as_str().unwrap_or(""))
        } else {
            format!("O{id} {name} is graspable: width {} mm (max opening {} mm), closing {}°{how_en}. Plan {} — press Confirm to record the pick intent.", v["object_width_mm"], v["max_open_mm"], v["closing_deg"], v["plan_id"].as_str().unwrap_or(""))
        }
    } else if v["verdict"] == "unreachable" {
        unreachable_answer(v, &format!("O{id} {name}"), ko)
    } else if ko {
        format!("O{id} {name}: 지금은 집을 수 없어요({}) — {}", v["verdict"].as_str().unwrap_or(""), reasons(v))
    } else {
        format!("O{id} {name} can't be picked now ({}): {}", v["verdict"].as_str().unwrap_or(""), reasons(v))
    }
}

/// 팔이 닿지 않음: 거리와 대안(로봇 쪽으로 N cm 가까이 옮겨 달라)
fn unreachable_answer(v: &Value, what: &str, ko: bool) -> String {
    let d = v["twin"]["reach_mm"].as_f64().or(v["reach_mm"].as_f64()).or(v["grasp"]["reach_mm"].as_f64()).unwrap_or(0.0);
    let n = v["move_closer_cm"].as_f64().unwrap_or(0.0);
    if ko {
        format!("{what}: 팔이 닿지 않아요(거리 {d:.0} mm). 로봇 쪽으로 약 {n:.0} cm 가까이 옮겨 주시면 다시 확인할게요.")
    } else {
        format!("{what}: the arm can't reach it (distance {d:.0} mm). Move it about {n:.0} cm closer to the robot and I'll check again.")
    }
}

pub fn move_answer(v: &Value, ko: bool) -> String {
    let name = v["object"]["name"].as_str().unwrap_or("");
    let id = &v["object"]["id"];
    let side = v["resolved_side"].as_str().unwrap_or("");
    let rn = v["ref"]["name"].as_str().map(|n| format!("O{} {n}", v["ref"]["id"])).unwrap_or_default();
    // 점으로 옮기기(자리 말 · 방향 · 거리): 요청 점과 실제 정한 점(막혀서 비킨 경우)
    if v["relation"] == "at_point" || v["relation"] == "shift" {
        let req = &v["ref"]["requested_cm"];
        let moved = v["to_cm"].is_array() && (v["to_cm"][0] != req[0] || v["to_cm"][1] != req[1]);
        let tw = v["twin"]["summary"].as_str();
        return if v["feasible"].as_bool() == Some(true) {
            if ko {
                format!("계획 {}: O{id} {name} → ({}, {}) cm{}. 이동 {} cm, 가장 가까운 물체와 틈 {} mm{}. 확인 버튼을 누르면 의도가 기록돼요.", v["plan_id"].as_str().unwrap_or(""), v["to_cm"][0], v["to_cm"][1],
                    if moved { format!("(요청한 ({}, {}) cm 는 막혀서 가장 가까운 빈 자리)", req[0], req[1]) } else { String::new() }, v["move_distance_cm"], v["min_clearance_mm"], tw.map(|s| format!(", 물리 계획 {s}")).unwrap_or_default())
            } else {
                format!("Plan {}: move O{id} {name} to ({}, {}) cm{}. Travel {} cm, clearance {} mm{}. Press Confirm to record the intent.", v["plan_id"].as_str().unwrap_or(""), v["to_cm"][0], v["to_cm"][1],
                    if moved { format!(" (the requested ({}, {}) cm is blocked; nearest free spot)", req[0], req[1]) } else { String::new() }, v["move_distance_cm"], v["min_clearance_mm"], tw.map(|s| format!(", physics plan {s}")).unwrap_or_default())
            }
        } else if v["verdict"] == "unreachable" || v["verdict"] == "grasp_unreachable" {
            unreachable_answer(v, &format!("O{id} {name}"), ko)
        } else if ko {
            format!("O{id} {name} → ({}, {}) cm: 옮길 수 없어요({}) — {}", req[0], req[1], v["verdict"].as_str().unwrap_or(""), reasons(v))
        } else {
            format!("Can't move O{id} {name} to ({}, {}) cm ({}): {}", req[0], req[1], v["verdict"].as_str().unwrap_or(""), reasons(v))
        };
    }
    if v["feasible"].as_bool() == Some(true) {
        if ko {
            format!("계획 {}: O{id} {name} → {rn} {} ({}, {}) cm. 이동 {} cm, 가장 가까운 물체와 틈 {} mm{}. 확인 버튼을 누르면 의도가 기록돼요.", v["plan_id"].as_str().unwrap_or(""), side_ko(side), v["to_cm"][0], v["to_cm"][1], v["move_distance_cm"], v["min_clearance_mm"], v["twin"]["summary"].as_str().map(|s| format!(", 물리 계획 {s}")).unwrap_or_default())
        } else {
            format!("Plan {}: move O{id} {name} to {} {rn}, at ({}, {}) cm. Travel {} cm, clearance {} mm{}. Press Confirm to record the intent.", v["plan_id"].as_str().unwrap_or(""), side.replace('_', " "), v["to_cm"][0], v["to_cm"][1], v["move_distance_cm"], v["min_clearance_mm"], v["twin"]["summary"].as_str().map(|s| format!(", physics plan {s}")).unwrap_or_default())
        }
    } else if v["verdict"] == "unreachable" || v["verdict"] == "grasp_unreachable" {
        unreachable_answer(v, &format!("O{id} {name}"), ko)
    } else if ko {
        format!("O{id} {name} → {rn} {}: 옮길 수 없어요({}) — {}", side_ko(v["relation"].as_str().unwrap_or("")), v["verdict"].as_str().unwrap_or(""), reasons(v))
    } else {
        format!("Can't move O{id} {name} {} {rn} ({}): {}", v["relation"].as_str().unwrap_or("").replace('_', " "), v["verdict"].as_str().unwrap_or(""), reasons(v))
    }
}

/// 한국어 조사: 앞 글자에 받침이 있으면 a(은 · 이 · 을), 없으면 b. 한글이 아니면 "a(b)" 꼴
pub fn jo(w: &str, a: &str, b: &str) -> String {
    match w.chars().last() {
        Some(c) if ('\u{AC00}'..='\u{D7A3}').contains(&c) => format!("{w}{}", if (c as u32 - 0xAC00) % 28 != 0 { a } else { b }),
        _ => format!("{w}{a}({b})"),
    }
}

pub fn write_answer(v: &Value, ko: bool) -> String {
    let need: Vec<&str> = v["need"].as_array().map(|a| a.iter().filter_map(|x| x.as_str()).collect()).unwrap_or_default();
    if !need.is_empty() {
        let what = need.iter().map(|n| if ko { if *n == "pen" { "연필(펜)" } else { "종이" } } else { n }).collect::<Vec<_>>().join(if ko { "와 " } else { " and " });
        return if ko { format!("기억에 {what}이(가) 없어요. 책상에 올려 두고 카메라가 한 번 보게 해 주시겠어요?") } else { format!("I don't have {what} in memory. Could you put it on the desk and let the camera see it?") };
    }
    let txt = v["text"].as_str().unwrap_or("");
    if v["feasible"].as_bool() == Some(true) {
        if ko {
            format!("계획 {}: 연필 O{} 로 종이 O{} 에 \"{txt}\"({} mm)를 써요 — 찾기 → 연필 집기 → 종이 위로 → 쓰기 → 연필 내려놓기. 확인 버튼을 누르면 의도가 기록돼요.", v["plan_id"].as_str().unwrap_or(""), v["pen"]["id"], v["paper"]["id"], v["size_mm"])
        } else {
            format!("Plan {}: write \"{txt}\" ({} mm) on paper O{} with pen O{} — find → pick pen → over paper → write → put pen down. Press Confirm to record the intent.", v["plan_id"].as_str().unwrap_or(""), v["size_mm"], v["paper"]["id"], v["pen"]["id"])
        }
    } else if ko {
        format!("\"{txt}\" 쓰기는 지금 안 돼요: {}", reasons(v))
    } else {
        format!("Can't write \"{txt}\" now: {}", reasons(v))
    }
}

/// 도구 오류 → 사용자 말(계획기 시간 초과는 한국어로)
fn err_text(e: &str, ko: bool) -> String {
    if ko && e.contains("timed out") {
        "물리 계획기가 3 초 안에 답하지 않았어요. 잠시 뒤 다시 말해 주세요.".into()
    } else if ko {
        format!("처리하지 못했어요: {e}")
    } else {
        format!("Sorry: {e}")
    }
}

/// 계획이 필요한 명령인가(낱말 표): 옮기기 → "move", 집기 → "pick". 물음(어디 · 몇 개 · 요약)이 섞이면 None
pub fn plan_kind_hint(text: &str, lx: &Lexicon) -> Option<&'static str> {
    let t = format!(" {} ", text.trim().to_lowercase());
    let has = |k: &str| lx.intents.get(k).is_some_and(|ws| ws.iter().any(|w| t.contains(w.as_str())));
    if has("count") || has("summary") {
        return None;
    }
    // 방향 · 자리 말이 있으면("왼쪽으로 조금") 행동 명령
    let rel_or_place = lx.relations.values().flatten().chain(lx.places.values().flatten()).any(|w| t.contains(w.as_str()));
    if has("move") {
        Some("move")
    } else if has("pick") {
        Some("pick")
    } else if has("act") || rel_or_place {
        Some("act")
    } else {
        None
    }
}

/// 찾을 물체(이름으로): 옮겨진 것까지 보고, 옮겨짐인 것을 먼저
fn gone_candidate(c: &mut Ctx, en: &str) -> Option<(u32, String)> {
    let r = c.run("find_objects", json!({"query": en, "state": "any", "limit": 8})).ok()?;
    let objs = r["objects"].as_array()?.clone();
    let o = objs.iter().find(|o| o["state"] == "moved").or(objs.first())?;
    Some((o["id"].as_u64()? as u32, o["name"].as_str()?.to_string()))
}

/// 찾기: look(id). 옮겨짐 · 2 분 넘게 못 봄이면 실팔에서 survey 카드(책상 훑기), 시뮬이면 마지막 본 자리와 훑기가 필요함을
fn search_object(mut c: Ctx, id: u32, name: &str, ko: bool) -> Outcome {
    let mut gone = None;
    c.w.with_mem(&mut |m, t| gone = m.objects.iter().find(|o| o.id == id).map(|o| (o.state == memory::State::Moved, t - o.last_seen, [o.pos[0], o.pos[1]])));
    let Some((moved, age, p)) = gone else { return not_found(c, "search", &format!("O{id}"), ko) };
    let r = c.run("look", json!({"id": id}));
    let v = match r {
        Ok(v) => v,
        Err(e) => return done(c, "search", err_text(&e, ko)),
    };
    let (x, y) = ((p[0] * 1000.0).round() / 10.0, (p[1] * 1000.0).round() / 10.0);
    let side = |ko: bool| if ko { if y >= 0.0 { format!("왼쪽 {:.1}", y.abs()) } else { format!("오른쪽 {:.1}", y.abs()) } } else if y >= 0.0 { format!("{:.1} cm left", y.abs()) } else { format!("{:.1} cm right", y.abs()) };
    let lost = moved || age > 120.0;
    let card = v["real_card"]["plan_id"].as_str().map(String::from);
    // 옮겨짐 = 그 자리에 없음을 확인, 오래 못 봄 = 그 뒤로 못 봄
    let where_ko = if moved { format!("마지막으로 로봇 앞 {x:.1} cm, {} cm 에서 봤는데 그 자리에 없는 것을 확인했어요", side(true)) } else { format!("로봇 앞 {x:.1} cm, {} cm 에서 {:.0} 분 전에 본 뒤로 못 봤어요", side(true), age / 60.0) };
    let where_en = if moved { format!("was last seen at {x:.1} cm forward, {}, and is gone from there", side(false)) } else { format!("has not been seen for {:.0} min (last at {x:.1} cm forward, {})", age / 60.0, side(false)) };
    let a = match (lost, card, ko) {
        (false, _, true) => format!("O{id} {name}: 지금 로봇 앞 {x:.1} cm, {} cm 에 있어요({:.0} 초 전에 봄).", side(true), age),
        (false, _, false) => format!("O{id} {name} is at {x:.1} cm forward, {} (seen {:.0} s ago).", side(false), age),
        (true, Some(pid), true) => format!("O{id} {name}: {}. 책상을 훑어 찾는 확인 카드({pid})를 띄웠어요 — Confirm 을 누르면 팔이 손 닿는 책상을 둘러보다 찾으면 멈춰요.", where_ko),
        (true, Some(pid), false) => format!("O{id} {name} {}. I opened a survey card ({pid}): press Confirm and the arm sweeps the reachable desk until PAM sees it again.", where_en),
        (true, None, true) => format!("O{id} {name}: {}. 찾으려면 책상을 훑어봐야 해요(실팔이 켜지면 훑기 카드를 띄워요).", where_ko),
        (true, None, false) => format!("O{id} {name} {}. Finding it needs a desk sweep (a survey card appears when the real arm is enabled).", where_en),
    };
    done(c, "search", a)
}
