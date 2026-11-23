//! 채팅 끝점(sgview 의 더한 끝점 꼴, GET 만):
//!
//! ```text
//! GET /api/chat?sid=<세션>&msg=<글>[&mode=cascade|local|haiku|sonnet|opus|router+sonnet]  → {"ok","since"}  (뒤에서 처리 시작)
//! GET /api/chat/poll?sid=&since=N      → {"events":[…], "next", "busy"}  (글 조각 · 도구 · 계획 카드 · 강조 · 되물음 · 끝)
//! GET /api/chat/confirm?sid=&plan=P3   → 확인한 의도를 intents.jsonl 에 기록(팔 명령 없음)
//! GET /api/chat/reset?sid=             → 세션 지움
//! GET /api/chat/state?sid=             → 세션 상태(목표 · 최근 물체 · 기다리는 계획)
//! GET /api/chat/tools                  → 도구 정의(JSON)
//! GET /agent/chat.js                   → 뷰어 채팅 패널(agent/web/chat.js, 고치면 바로 반영)
//! ```
use crate::Agent;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::Arc;

pub type Reply = Option<(u16, &'static str, Vec<u8>)>;

const CHAT_JS: &str = include_str!("../web/chat.js");

fn j(v: Value) -> Reply {
    Some((200, "application/json; charset=utf-8", v.to_string().into_bytes()))
}

/// 채팅 끝점이면 답, 아니면 None(다른 처리로)
pub fn handle(a: &Arc<Agent>, path: &str, q: &HashMap<String, String>) -> Reply {
    let sid = || q.get("sid").map(|s| s.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_').take(64).collect::<String>()).filter(|s| !s.is_empty()).unwrap_or_else(|| "default".into());
    match path {
        "/api/chat" => {
            let Some(msg) = q.get("msg").filter(|m| !m.trim().is_empty()) else { return j(json!({"ok": false, "error": "msg required"})) };
            if msg.chars().count() > 500 {
                return j(json!({"ok": false, "error": "message too long (500 chars max)"}));
            }
            j(a.post(&sid(), msg, q.get("mode").cloned()))
        }
        "/api/chat/poll" => j(a.poll(&sid(), q.get("since").and_then(|s| s.parse().ok()).unwrap_or(0))),
        "/api/chat/confirm" => j(a.confirm(&sid(), q.get("plan").map(|s| s.as_str()).unwrap_or(""))),
        "/api/chat/reset" => {
            a.reset(&sid());
            j(json!({"ok": true}))
        }
        "/api/chat/state" => {
            let slot = a.slot(&sid());
            let s = slot.sess.lock().unwrap().summary();
            j(s)
        }
        "/api/chat/tools" => j(json!({"tools": a.tool_defs()})),
        "/agent/chat.js" => {
            let p = a.files.dir.join("web/chat.js");
            let b = std::fs::read(&p).unwrap_or_else(|_| CHAT_JS.as_bytes().to_vec());
            Some((200, "application/javascript; charset=utf-8", b))
        }
        _ => None,
    }
}

/// sgview 더한 끝점에 채팅을 붙임: 채팅 끝점을 먼저, 나머지는 inner 로
pub fn extra(a: Arc<Agent>, inner: Option<sgview::Extra>) -> sgview::Extra {
    Arc::new(move |path: &str, q: &HashMap<String, String>| handle(&a, path, q).or_else(|| inner.as_ref().and_then(|f| f(path, q))))
}
