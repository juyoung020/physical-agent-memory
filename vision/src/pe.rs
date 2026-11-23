//! PE-Core 모델 하나(사진 · 글이 함께 씀, 잠금으로 차례로)와 CLIP BPE 토큰화(tokenizer.json, 32 토큰: 시작 49406 · 끝 49407 · 0 채움)

use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

pub const CTX: usize = 32;
const SOT: i32 = 49406;
const EOT: i32 = 49407;

static MODEL: OnceLock<Arc<Mutex<pam_infer::Model>>> = OnceLock::new();

pub fn model(dir: &Path) -> Result<Arc<Mutex<pam_infer::Model>>, String> {
    if let Some(m) = MODEL.get() {
        return Ok(m.clone());
    }
    let mb: usize = std::env::var("PAM_GPU_MEM_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(crate::GPU_MEM_MB);
    let m = pam_infer::Model::open("pe-core", dir.to_str().unwrap(), mb, "")?;
    let a = Arc::new(Mutex::new(m));
    let _ = MODEL.set(a.clone());
    Ok(MODEL.get().unwrap().clone())
}

/// 글 → 토큰 id 32 개(open_clip SimpleTokenizer 와 같은 꼴: 소문자 · BPE · [SOT] … [EOT] · 0 채움)
pub fn tokenize(tok: &tokenizers::Tokenizer, text: &str) -> Result<Vec<i32>, String> {
    let clean: String = text.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
    let enc = tok.encode(clean.as_str(), false).map_err(|e| e.to_string())?;
    let mut ids = vec![SOT];
    ids.extend(enc.get_ids().iter().map(|&i| i as i32).take(CTX - 2));
    ids.push(EOT);
    ids.resize(CTX, 0);
    Ok(ids)
}
