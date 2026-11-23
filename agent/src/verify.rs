//! 최종 답 확인: 답에 쓴 개수 · 물체 번호가 이번 명령의 도구 결과와 맞는지(로컬, 모델 없이).
use serde_json::Value;
use std::collections::HashSet;

/// 도구 결과에서 나온 수(개수 필드)와 물체 번호
#[derive(Default)]
pub struct Facts {
    pub counts: HashSet<u64>,
    pub ids: HashSet<u64>,
    pub any_count_tool: bool,
}

impl Facts {
    pub fn add(&mut self, tool: &str, r: &Value) {
        walk(r, &mut |k, v| {
            if let Some(n) = v.as_u64() {
                if matches!(k, "total" | "graspable_total" | "uncertain_names" | "returned" | "total_present" | "total_in_memory" | "graspable_present" | "moved_not_counted" | "chars") {
                    self.counts.insert(n);
                }
                if k == "id" || k.ends_with("_id") {
                    self.ids.insert(n);
                }
            }
        });
        for k in ["count_by_name", "by_state", "by_name"] {
            if let Some(m) = r[k].as_object() {
                for v in m.values().filter_map(|v| v.as_u64()) {
                    self.counts.insert(v);
                }
                // 이름 묶음끼리 더한 수도 맞는 답
                let s: u64 = m.values().filter_map(|v| v.as_u64()).sum();
                self.counts.insert(s);
            }
        }
        if matches!(tool, "find_objects" | "scene_summary") {
            self.any_count_tool = true;
        }
        // 목록 길이
        if let Some(a) = r["objects"].as_array() {
            self.counts.insert(a.len() as u64);
        }
    }
}

fn walk(v: &Value, f: &mut dyn FnMut(&str, &Value)) {
    match v {
        Value::Object(m) => {
            for (k, x) in m {
                f(k, x);
                walk(x, f);
            }
        }
        Value::Array(a) => {
            for x in a {
                walk(x, f);
            }
        }
        _ => {}
    }
}

/// 답의 "N 개" · "N objects" · "O123" 을 찾아 도구 결과와 대조. 틀린 것 설명(없으면 None)
pub fn check(answer: &str, f: &Facts) -> Option<String> {
    let mut bad = vec![];
    let chars: Vec<char> = answer.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_ascii_digit() && (i == 0 || !(chars[i - 1].is_ascii_alphanumeric() || chars[i - 1] == '.')) {
            let st = i;
            while i < chars.len() && chars[i].is_ascii_digit() {
                i += 1;
            }
            if i < chars.len() && chars[i] == '.' {
                continue;
            }
            let n: u64 = chars[st..i].iter().collect::<String>().parse().unwrap_or(0);
            let rest: String = chars[i..chars.len().min(i + 12)].iter().collect::<String>().trim_start().to_lowercase();
            let is_count = rest.starts_with('개') || rest.starts_with("objects") || rest.starts_with("items") || rest.starts_with("object") && n == 1 || rest.starts_with("가지");
            if is_count && f.any_count_tool && !f.counts.contains(&n) {
                bad.push(format!("the answer says {n} but no tool result has that count (counts seen: {:?})", sorted(&f.counts)));
            }
            continue;
        }
        if (chars[i] == 'O' || chars[i] == '#') && i + 1 < chars.len() && chars[i + 1].is_ascii_digit() && (i == 0 || !chars[i - 1].is_ascii_alphanumeric()) {
            let mut j = i + 1;
            while j < chars.len() && chars[j].is_ascii_digit() {
                j += 1;
            }
            let n: u64 = chars[i + 1..j].iter().collect::<String>().parse().unwrap_or(0);
            if !f.ids.is_empty() && !f.ids.contains(&n) {
                bad.push(format!("the answer names O{n}, which no tool returned"));
            }
            i = j;
            continue;
        }
        i += 1;
    }
    if bad.is_empty() { None } else { Some(bad.join("; ")) }
}

fn sorted(s: &HashSet<u64>) -> Vec<u64> {
    let mut v: Vec<u64> = s.iter().copied().collect();
    v.sort();
    v
}
