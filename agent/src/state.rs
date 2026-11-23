//! 세션(대화 하나)의 상태: 모델에 보내는 기록(덧붙이기만) + 짧은 구조 상태(목표 · 가리키는 물체 · 확인 기다리는 계획 · 되물음).
//! 기억 내용은 상태에 넣지 않는다(도구로 가져옴). 모델에는 매 명령 앞에 한 줄 `[state] …` 로만 보인다.
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::HashMap;

#[derive(Clone, Debug, Serialize)]
pub struct Plan {
    pub id: String,
    /// pick · move · write
    pub kind: String,
    pub feasible: bool,
    pub object_ids: Vec<u32>,
    /// 한 줄 요약(상태 줄 · 카드 제목)
    pub title: String,
    /// 도구가 돌려준 계획 전체(카드 · 의도 기록)
    pub detail: Value,
}

/// 라우터가 되물은 것(로컬 되묻기): 고를 후보와 이어서 할 일
#[derive(Clone, Debug)]
pub struct LocalAsk {
    pub intent: String,
    pub candidates: Vec<(u32, String)>,
    /// 이어서 할 일의 나머지 인자(관계 · 기준 물체 등)
    pub rest: Value,
}

#[derive(Default)]
pub struct Session {
    pub id: String,
    /// Messages API 기록(덧붙이기만; 생각 블록 포함 그대로)
    pub history: Vec<Value>,
    pub goal: Option<String>,
    /// 최근에 말한 물체(앞이 최신): "그거" · "it"
    pub focus: Vec<(u32, String)>,
    pub plans: HashMap<String, Plan>,
    pub next_plan: u32,
    pub pending_plan: Option<String>,
    /// ask_user 로 끝난 모델 차례: 다음 사용자 글을 이 tool_use 의 결과로 넣음
    pub pending_tool: Option<(String, Vec<Value>)>,
    pub local_ask: Option<LocalAsk>,
    pub lang_ko: bool,
}

impl Session {
    pub fn new(id: &str) -> Session {
        Session { id: id.to_string(), next_plan: 1, ..Default::default() }
    }
    pub fn add_focus(&mut self, id: u32, name: &str) {
        self.focus.retain(|f| f.0 != id);
        self.focus.insert(0, (id, name.to_string()));
        self.focus.truncate(5);
    }
    pub fn new_plan(&mut self, kind: &str, feasible: bool, ids: Vec<u32>, title: String, detail: Value) -> String {
        let id = format!("P{}", self.next_plan);
        self.next_plan += 1;
        self.plans.insert(id.clone(), Plan { id: id.clone(), kind: kind.into(), feasible, object_ids: ids, title, detail });
        if feasible {
            self.pending_plan = Some(id.clone());
        }
        id
    }
    /// 모델에 주는 상태 한 줄(비었으면 빈 글)
    pub fn state_line(&self) -> String {
        let mut p = vec![];
        if let Some(g) = &self.goal {
            p.push(format!("goal: {g}"));
        }
        if !self.focus.is_empty() {
            p.push(format!("recent objects (newest first; \"it/그거\" = first): {}", self.focus.iter().map(|(i, n)| format!("O{i} {n}")).collect::<Vec<_>>().join(", ")));
        }
        if let Some(pid) = &self.pending_plan {
            if let Some(pl) = self.plans.get(pid) {
                p.push(format!("plan awaiting confirmation: {} {}", pl.id, pl.title));
            }
        }
        if p.is_empty() { String::new() } else { format!("[state] {}", p.join(" | ")) }
    }
    pub fn summary(&self) -> Value {
        json!({"id": self.id, "goal": self.goal, "focus": self.focus.iter().map(|(i, n)| json!({"id": i, "name": n})).collect::<Vec<_>>(),
            "pending_plan": self.pending_plan, "messages": self.history.len()})
    }
}
