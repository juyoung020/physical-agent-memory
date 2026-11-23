//! Anthropic Messages API(공식 Rust SDK 가 없어 HTTP 직접): 요청 만들기 · 스트리밍(SSE) 읽기 · 사용량 · 값.
//! 키는 ~/pam/.env 의 ANTHROPIC_API_KEY(로그 · 출력에 넣지 않음).
use crate::config::{Loaded, ModelCfg, Price};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader};
use std::time::Duration;

const URL: &str = "https://api.anthropic.com/v1/messages";
const VERSION: &str = "2026-10-21";
const FALLBACK_BETA: &str = "server-side-fallback-2026-07-01";

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct Usage {
    pub input: u64,
    pub output: u64,
    pub cache_read: u64,
    pub cache_write: u64,
}
impl Usage {
    pub fn add(&mut self, o: &Usage) {
        self.input += o.input;
        self.output += o.output;
        self.cache_read += o.cache_read;
        self.cache_write += o.cache_write;
    }
    pub fn cost(&self, p: &Price) -> f64 {
        (self.input as f64 * p.input + self.output as f64 * p.output + self.cache_read as f64 * p.cache_read + self.cache_write as f64 * p.cache_write) / 1e6
    }
    fn from(u: &Value) -> Usage {
        let g = |k: &str| u[k].as_u64().unwrap_or(0);
        Usage { input: g("input_tokens"), output: g("output_tokens"), cache_read: g("cache_read_input_tokens"), cache_write: g("cache_creation_input_tokens") }
    }
}

pub struct Reply {
    pub content: Vec<Value>,
    pub stop_reason: String,
    pub usage: Usage,
    pub model: String,
    pub fallback_used: bool,
}

pub fn api_key() -> Result<String, String> {
    if let Ok(k) = std::env::var("ANTHROPIC_API_KEY") {
        if !k.trim().is_empty() {
            return Ok(k.trim().to_string());
        }
    }
    let p = crate::world::home("~/pam/.env");
    let t = std::fs::read_to_string(&p).map_err(|_| "no ANTHROPIC_API_KEY (env or ~/pam/.env)".to_string())?;
    t.lines()
        .filter_map(|l| l.trim().strip_prefix("ANTHROPIC_API_KEY="))
        .map(|v| v.trim().trim_matches('"').to_string())
        .find(|v| !v.is_empty())
        .ok_or_else(|| "ANTHROPIC_API_KEY missing in ~/pam/.env".into())
}

/// 서버 쪽 거절 대체 모델(fallbacks)을 받는 모델(haiku 는 없음)
fn has_fallback(id: &str) -> bool {
    id.starts_with("claude-sonnet-5-5") || id.starts_with("claude-opus-5") || id.starts_with("claude-fable")
}

/// 요청 본문: 도구 → system(끝에 cache_control) → messages(+ 요청 단위 자동 캐시로 마지막까지)
pub fn body(l: &Loaded, m: &ModelCfg, tools: &[Value], history: &[Value], stream: bool) -> Value {
    let mut b = json!({
        "model": m.id,
        "max_tokens": l.cfg.max_tokens,
        "system": [{"type": "text", "text": l.system.as_str(), "cache_control": {"type": "ephemeral"}}],
        "tools": tools,
        "tool_choice": {"type": "auto"},
        "messages": history,
        "output_config": {"effort": m.effort},
        "cache_control": {"type": "ephemeral"},
        "stream": stream,
    });
    if m.thinking.as_deref() == Some("disabled") {
        b["thinking"] = json!({"type": "disabled"});
    }
    if has_fallback(&m.id) {
        b["fallbacks"] = json!("default");
    }
    b
}

fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_global(Some(Duration::from_secs(180)))
        .build()
        .into()
}

/// 한 번 부름(429 · 5xx · 529 는 두 번까지 다시). on_text: 글 조각(스트리밍)
pub fn call(key: &str, b: &Value, on_text: &mut dyn FnMut(&str)) -> Result<Reply, String> {
    let model = b["model"].as_str().unwrap_or("").to_string();
    let mut wait = 1.0;
    for attempt in 0..3 {
        let mut req = agent().post(URL).header("x-api-key", key).header("anthropic-version", VERSION).header("content-type", "application/json");
        if b.get("fallbacks").is_some() {
            req = req.header("anthropic-beta", FALLBACK_BETA);
        }
        let resp = req.send(b.to_string().as_bytes()).map_err(|e| format!("http: {e}"))?;
        let st = resp.status().as_u16();
        if st == 429 || st >= 500 {
            let txt = resp.into_body().read_to_string().unwrap_or_default();
            if attempt < 2 {
                std::thread::sleep(Duration::from_secs_f64(wait));
                wait *= 2.0;
                continue;
            }
            return Err(format!("api {st}: {}", trunc(&txt, 300)));
        }
        if st != 200 {
            let txt = resp.into_body().read_to_string().unwrap_or_default();
            return Err(format!("api {st}: {}", trunc(&txt, 500)));
        }
        if b["stream"].as_bool() == Some(true) {
            return read_stream(BufReader::new(resp.into_body().into_reader()), &model, on_text);
        }
        let txt = resp.into_body().read_to_string().map_err(|e| format!("body: {e}"))?;
        let v: Value = serde_json::from_str(&txt).map_err(|e| format!("json: {e}"))?;
        let content = v["content"].as_array().cloned().unwrap_or_default();
        for c in &content {
            if c["type"] == "text" {
                on_text(c["text"].as_str().unwrap_or(""));
            }
        }
        let fb = content.iter().any(|c| c["type"] == "fallback");
        return Ok(Reply { stop_reason: v["stop_reason"].as_str().unwrap_or("").into(), usage: Usage::from(&v["usage"]), model: v["model"].as_str().unwrap_or(&model).into(), content, fallback_used: fb });
    }
    Err("api: retries exhausted".into())
}

fn trunc(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

/// SSE: 블록을 받은 그대로 다시 만듦(생각 블록 · 서명 포함, 다음 요청에 바꾸지 않고 돌려줌)
fn read_stream(rd: impl BufRead, model: &str, on_text: &mut dyn FnMut(&str)) -> Result<Reply, String> {
    let mut blocks: Vec<Value> = vec![];
    let mut partial: Vec<String> = vec![];
    let mut usage = Usage::default();
    let mut stop = String::new();
    let mut served = model.to_string();
    let mut data = String::new();
    for line in rd.lines() {
        let line = line.map_err(|e| format!("stream: {e}"))?;
        if let Some(d) = line.strip_prefix("data:") {
            data.push_str(d.trim_start());
            continue;
        }
        if !line.is_empty() {
            continue;
        }
        if data.is_empty() {
            continue;
        }
        let ev: Value = serde_json::from_str(&data).map_err(|e| format!("stream json: {e}"))?;
        data.clear();
        match ev["type"].as_str().unwrap_or("") {
            "message_start" => {
                let u = Usage::from(&ev["message"]["usage"]);
                usage.input = u.input;
                usage.cache_read = u.cache_read;
                usage.cache_write = u.cache_write;
                usage.output = u.output;
                served = ev["message"]["model"].as_str().unwrap_or(model).to_string();
            }
            "content_block_start" => {
                let i = ev["index"].as_u64().unwrap_or(blocks.len() as u64) as usize;
                let mut b = ev["content_block"].clone();
                if b["type"] == "tool_use" {
                    b["input"] = json!({});
                }
                while blocks.len() <= i {
                    blocks.push(Value::Null);
                    partial.push(String::new());
                }
                blocks[i] = b;
            }
            "content_block_delta" => {
                let i = ev["index"].as_u64().unwrap_or(0) as usize;
                let d = &ev["delta"];
                let Some(b) = blocks.get_mut(i) else { continue };
                match d["type"].as_str().unwrap_or("") {
                    "text_delta" => {
                        let t = d["text"].as_str().unwrap_or("");
                        on_text(t);
                        let cur = b["text"].as_str().unwrap_or("").to_string();
                        b["text"] = json!(cur + t);
                    }
                    "thinking_delta" => {
                        let cur = b["thinking"].as_str().unwrap_or("").to_string();
                        b["thinking"] = json!(cur + d["thinking"].as_str().unwrap_or(""));
                    }
                    "signature_delta" => {
                        let cur = b["signature"].as_str().unwrap_or("").to_string();
                        b["signature"] = json!(cur + d["signature"].as_str().unwrap_or(""));
                    }
                    "input_json_delta" => partial[i].push_str(d["partial_json"].as_str().unwrap_or("")),
                    _ => {}
                }
            }
            "content_block_stop" => {
                let i = ev["index"].as_u64().unwrap_or(0) as usize;
                if let Some(b) = blocks.get_mut(i) {
                    if b["type"] == "tool_use" && !partial[i].trim().is_empty() {
                        b["input"] = serde_json::from_str(&partial[i]).map_err(|e| format!("tool input json: {e}"))?;
                    }
                }
            }
            "message_delta" => {
                if let Some(s) = ev["delta"]["stop_reason"].as_str() {
                    stop = s.to_string();
                }
                let u = Usage::from(&ev["usage"]);
                usage.output = usage.output.max(u.output);
                usage.input = usage.input.max(u.input);
                usage.cache_read = usage.cache_read.max(u.cache_read);
                usage.cache_write = usage.cache_write.max(u.cache_write);
            }
            "error" => return Err(format!("stream error: {}", ev["error"])),
            _ => {}
        }
    }
    let blocks: Vec<Value> = blocks.into_iter().filter(|b| !b.is_null()).collect();
    let fb = blocks.iter().any(|c| c["type"] == "fallback");
    Ok(Reply { content: blocks, stop_reason: stop, usage, model: served, fallback_used: fb })
}

/// 평가 판정(LLM-as-judge): 짧은 질문 하나, 도구 없음, 첫 글 블록
pub fn judge(key: &str, model: &str, prompt: &str) -> Result<(String, Usage), String> {
    let b = json!({"model": model, "max_tokens": 600, "output_config": {"effort": "low"}, "messages": [{"role": "user", "content": prompt}]});
    let r = call(key, &b, &mut |_| {})?;
    if r.stop_reason == "refusal" {
        return Err("judge refused".into());
    }
    let t = r.content.iter().filter(|c| c["type"] == "text").filter_map(|c| c["text"].as_str()).collect::<Vec<_>>().join("");
    Ok((t, r.usage))
}
