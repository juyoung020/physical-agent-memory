//! 지연 재기(`--delay-log <파일>`): 장면마다 단계를 지난 벽시계를 한 줄씩 적는다. `delaybench` 가 녹화의 관절값과 맞춰
//! 팔이 멈춘 때부터 그 자세의 사진이 뷰어 판에 나올 때까지를 낸다. 끄면 아무 일도 하지 않는다.
//! 한 줄: 벽시계(유닉스 초) · 단계 · 장면 시각. 첫 줄의 단계 start = 재생 시계의 시작(장면 시각 t 가 나올 벽시계 = start 줄 + (t − 그 장면 시각) / 배속)
use std::io::Write;
use std::sync::{Mutex, OnceLock};

static OUT: OnceLock<Mutex<std::fs::File>> = OnceLock::new();

pub fn open(path: &str) {
    let f = std::fs::File::create(path).unwrap_or_else(|e| panic!("--delay-log {path}: {e}"));
    let _ = OUT.set(Mutex::new(f));
}

/// 뷰어 판의 물체가 처음 나오거나 상태가 바뀌거나 사라질 때마다 `obj:<id>:<상태>:<x,y,z mm>`(판에서 빠지면 상태 out)
pub fn objects(objs: &serde_json::Value, t: f64) {
    static LAST: Mutex<std::collections::BTreeMap<u64, String>> = Mutex::new(std::collections::BTreeMap::new());
    if OUT.get().is_none() {
        return;
    }
    let mut last = LAST.lock().unwrap();
    let mut gone = std::mem::take(&mut *last);
    for o in objs.as_array().into_iter().flatten() {
        let (id, st) = (o["id"].as_u64().unwrap_or(0), o["state"].as_str().unwrap_or("").to_string());
        if gone.remove(&id).as_ref() != Some(&st) {
            let p: Vec<String> = o["pos"].as_array().into_iter().flatten().map(|v| format!("{:.0}", v.as_f64().unwrap_or(0.0) * 1e3)).collect();
            mark(&format!("obj:{id}:{st}:{}", p.join(",")), t);
        }
        last.insert(id, st);
    }
    for id in gone.keys() {
        mark(&format!("obj:{id}:out:"), t);
    }
}

pub fn mark(stage: &str, t: f64) {
    if let Some(f) = OUT.get() {
        let _ = writeln!(f.lock().unwrap(), "{:.4} {stage} {t:.4}", crate::wall_ms() * 1e-3);
    }
}
