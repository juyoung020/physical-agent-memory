//! 검출 기록(`PAM_DETS=<파일>`): 기억에 넣은 마스크마다 한 줄(장면, 들어간 기록, 점 몇 개)과 두 기록을 합친 줄을 남긴다.
//! `pam-arm check --dets` 가 진짜 물체와 맞춰, 두 물체가 한 기록이 된 까닭(마스크 · 붙이기 · 합치기)을 가른다.
use crate::geom::V3;
use std::io::Write;
use std::sync::{Mutex, OnceLock};

/// 검출 하나에서 남기는 점 수
const KEEP: usize = 120;

fn file() -> Option<&'static Mutex<std::fs::File>> {
    static F: OnceLock<Option<Mutex<std::fs::File>>> = OnceLock::new();
    F.get_or_init(|| {
        let p = std::env::var_os("PAM_DETS")?;
        Some(Mutex::new(std::fs::File::create(&p).unwrap_or_else(|e| panic!("PAM_DETS {}: {e}", p.to_string_lossy()))))
    }).as_ref()
}

/// 장면 seg 의 검출이 기록 id 에 들어감(점은 mm)
pub fn det(seg: u32, id: u32, pts: &[(V3, [u8; 3])]) {
    let Some(f) = file() else { return };
    let q: Vec<i32> = pts.iter().step_by(pts.len().div_ceil(KEEP).max(1)).flat_map(|p| p.0.map(|x| (x * 1000.0).round() as i32)).collect();
    let _ = writeln!(f.lock().unwrap(), "{}", serde_json::json!({"seg": seg, "id": id, "n": pts.len(), "pts": q}));
}

/// 기록 from 에서 pts 가 새 기록 to 로 갈림
pub fn cut(seg: u32, from: u32, to: u32, pts: impl Iterator<Item = V3>) {
    if let Some(f) = file() {
        let q: Vec<i32> = pts.flat_map(|p| p.map(|x| (x * 1000.0).round() as i32)).collect();
        let _ = writeln!(f.lock().unwrap(), "{}", serde_json::json!({"seg": seg, "cut": [from, to], "pts": q}));
    }
}

/// 기록 from 이 to 에 합쳐짐
pub fn merge(seg: u32, to: u32, from: u32) {
    if let Some(f) = file() {
        let _ = writeln!(f.lock().unwrap(), "{}", serde_json::json!({"seg": seg, "merge": [to, from]}));
    }
}
