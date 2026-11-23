//! SigLIP2 글 인코더(`text_model_fp16.onnx` + `tokenizer.json`, 64 토큰)와 이름 표(글 벡터 파일 `.voc`).
//! 원본 sgview `search.rs` 의 ONNX 경로와 같은 계산.

use crate::{DIM, normalize};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

const TOKENS: usize = 64;

pub struct TextEnc {
    sess: Mutex<ort::session::Session>,
    tok: tokenizers::Tokenizer,
    cache: Mutex<HashMap<String, Arc<Vec<f32>>>>,
}

impl TextEnc {
    /// `dir` 에 `tokenizer.json` 과 `text_model_fp16.onnx`(또는 `text_model.onnx`)
    pub fn load(dir: &Path, threads: usize) -> Result<TextEnc, String> {
        let model = ["text_model_fp16.onnx", "text_model.onnx"]
            .iter()
            .map(|n| dir.join(n))
            .find(|p| p.exists())
            .ok_or_else(|| format!("no text_model*.onnx in {}", dir.display()))?;
        // 글 인코더는 질의 때만 돌아 CPU 로 둔다(GPU 메모리를 쓰지 않음)
        let me = |e: &dyn std::fmt::Display| format!("{}: {e}", model.display());
        let sess = ort::session::Session::builder(crate::env())
            .map_err(|e| me(&e))?
            .with_intra_threads(threads)
            .map_err(|e| me(&e))?
            .commit_from_file(&model)
            .map_err(|e| me(&e))?;
        let mut tok = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| format!("tokenizer.json: {e}"))?;
        tok.with_truncation(Some(tokenizers::TruncationParams { max_length: TOKENS, ..Default::default() })).map_err(|e| e.to_string())?;
        tok.with_padding(Some(tokenizers::PaddingParams {
            strategy: tokenizers::PaddingStrategy::Fixed(TOKENS),
            pad_id: 0,
            pad_token: "<pad>".into(),
            ..Default::default()
        }));
        Ok(TextEnc { sess: Mutex::new(sess), tok, cache: Mutex::new(HashMap::new()) })
    }

    /// 글 → 길이 1 벡터(소문자로, 결과는 기억해 둠)
    pub fn encode(&self, text: &str) -> Result<Arc<Vec<f32>>, String> {
        let key = text.trim().to_lowercase();
        if let Some(v) = self.cache.lock().unwrap().get(&key) {
            return Ok(v.clone());
        }
        let enc = self.tok.encode(key.as_str(), true).map_err(|e| e.to_string())?;
        let ids: Vec<i64> = enc.get_ids().iter().map(|&i| i as i64).collect();
        let inp = ort::value::TensorRef::from_array_view(([1usize, ids.len()], &ids[..])).map_err(|e| e.to_string())?;
        let mut v = {
            let mut s = self.sess.lock().unwrap();
            let out = s.run(ort::inputs![inp]).map_err(|e| e.to_string())?;
            let (_, v) = out["pooler_output"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
            v.to_vec()
        };
        normalize(&mut v);
        let v = Arc::new(v);
        let mut c = self.cache.lock().unwrap();
        if c.len() > 4096 {
            c.clear();
        }
        c.insert(key, v.clone());
        Ok(v)
    }
}

/// 이름 표: 이름과 글 벡터(길이 1)
#[derive(Clone, Default)]
pub struct Vocab {
    pub names: Vec<String>,
    pub vecs: Vec<Arc<Vec<f32>>>,
}

impl Vocab {
    /// 글 벡터 파일: 첫 줄 `SGVOC 1 <n> <dim>`, 이름 n 줄, 이어서 f32 n·dim 개(little endian, 길이 1) — 원본과 같은 형식
    pub fn read(p: &Path) -> Result<Vocab, String> {
        let b = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
        let bad = || format!("{}: not a word vector file", p.display());
        let mut pos = 0;
        let mut line = || -> Option<String> {
            let end = pos + b[pos..].iter().position(|c| *c == b'\n')?;
            let s = std::str::from_utf8(&b[pos..end]).ok()?.to_string();
            pos = end + 1;
            Some(s)
        };
        let head = line().ok_or_else(bad)?;
        let h: Vec<&str> = head.split(' ').collect();
        if h.len() != 4 || h[0] != "SGVOC" || h[3].parse::<usize>().ok() != Some(DIM) {
            return Err(bad());
        }
        let n: usize = h[2].parse().map_err(|_| bad())?;
        let names: Vec<String> = (0..n).map(|_| line()).collect::<Option<_>>().ok_or_else(bad)?;
        if b.len() != pos + n * DIM * 4 {
            return Err(bad());
        }
        let f: Vec<f32> = b[pos..].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        Ok(Vocab { names, vecs: f.chunks(DIM).map(|v| Arc::new(v.to_vec())).collect() })
    }

    /// 이름 목록(한 줄에 하나, `이름: 설명; 설명`) → 글 벡터 파일. 이름마다 문장 틀 여섯 개의 평균(+ 설명 평균)
    pub fn encode_file(enc: &TextEnc, list: &Path, out: &Path) -> Result<usize, String> {
        const TEMPLATES: [&str; 6] = [
            "a photo of a {}.",
            "a photo of the {}.",
            "a blurry photo of a {}.",
            "a dark photo of a {}.",
            "a close-up photo of a {}.",
            "a photo of a {} on a desk.",
        ];
        let text = std::fs::read_to_string(list).map_err(|e| format!("{}: {e}", list.display()))?;
        let lines: Vec<(&str, Vec<&str>)> = text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .map(|l| match l.split_once(':') {
                Some((n, d)) => (n.trim(), d.split(';').map(str::trim).filter(|x| !x.is_empty()).collect()),
                None => (l, vec![]),
            })
            .collect();
        let mean = |texts: &[String]| -> Result<Vec<f32>, String> {
            let mut s = vec![0f32; DIM];
            for t in texts {
                s.iter_mut().zip(enc.encode(t)?.iter()).for_each(|(a, b)| *a += b);
            }
            normalize(&mut s);
            Ok(s)
        };
        let mut b = format!("SGVOC 1 {} {DIM}\n", lines.len()).into_bytes();
        for (n, _) in &lines {
            b.extend(n.as_bytes());
            b.push(b'\n');
        }
        for (n, d) in &lines {
            let mut v = mean(&TEMPLATES.iter().map(|t| t.replace("{}", n)).collect::<Vec<_>>())?;
            if !d.is_empty() {
                let w = mean(&d.iter().map(|x| format!("a photo of {x}.")).collect::<Vec<_>>())?;
                v = v.iter().zip(&w).map(|(a, b)| a + b).collect();
                normalize(&mut v);
            }
            b.extend(v.iter().flat_map(|x| x.to_le_bytes()));
        }
        let tmp = out.with_extension("voc.tmp");
        std::fs::write(&tmp, b).map_err(|e| format!("{}: {e}", out.display()))?;
        std::fs::rename(&tmp, out).map_err(|e| e.to_string())?;
        Ok(lines.len())
    }

    /// 사진 벡터가 가장 닮은 이름과 그 몫(이름 전체 softmax(SCALE · 코사인)). 1·2 등 코사인 차가 0.003 보다 작으면 몫 0
    pub fn look_name(&self, e: &[f32]) -> Option<(String, f32)> {
        let l: Vec<f32> = self.vecs.iter().map(|t| crate::SCALE * crate::cos(t, e)).collect();
        let (i, m) = l.iter().cloned().enumerate().max_by(|a, b| a.1.total_cmp(&b.1))?;
        let second = l.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, x)| *x).fold(f32::NEG_INFINITY, f32::max);
        let z: f32 = l.iter().map(|x| (x - m).exp()).sum();
        let share = if (m - second) / crate::SCALE >= 0.003 { 1.0 / z } else { 0.0 };
        Some((self.names[i].clone(), share))
    }
}
