//! PE-Core 글 인코더(pam-infer 직접 CUDA, CLIP BPE 32 토큰)와 이름 표(글 벡터 파일 `.voc`, 형식은 원본과 같고 차원 1024).

use crate::{DIM, normalize};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

pub struct TextEnc {
    m: Arc<Mutex<pam_infer::Model>>,
    /// 별칭(소문자) → 영어 이름, 긴 별칭 먼저(PE-Core 글 인코더는 영어라 한국어 질의를 글자로 바꿈)
    aliases: Mutex<Vec<(String, String)>>,
    tok: tokenizers::Tokenizer,
    cache: Mutex<HashMap<String, Arc<Vec<f32>>>>,
}

impl TextEnc {
    /// `dir` = PE-Core 폴더(tokenizer.json · open_clip_model.safetensors)
    pub fn load(dir: &Path, _threads: usize) -> Result<TextEnc, String> {
        let tok = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| format!("tokenizer.json: {e}"))?;
        Ok(TextEnc { m: crate::pe::model(dir)?, tok, aliases: Mutex::new(vec![]), cache: Mutex::new(HashMap::new()) })
    }

    /// 이름 목록 파일들(`이름|별칭,별칭: 설명`)에서 별칭을 읽음(desk.txt 의 물체 이름 + ko_en.txt 의 꾸밈말)
    pub fn load_aliases(&self, lists: &[std::path::PathBuf]) -> usize {
        let t: String = lists.iter().filter_map(|p| std::fs::read_to_string(p).ok()).collect::<Vec<_>>().join("\n");
        let mut v = vec![];
        for l in t.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
            let head = l.split(':').next().unwrap_or("");
            if let Some((name, al)) = head.split_once('|') {
                for a in al.split(',').map(str::trim).filter(|a| !a.is_empty()) {
                    v.push((a.to_lowercase(), name.trim().to_string()));
                }
            }
        }
        v.sort_by(|a, b| b.0.chars().count().cmp(&a.0.chars().count()));
        let n = v.len();
        *self.aliases.lock().unwrap() = v;
        n
    }
    /// 질의의 별칭을 영어 이름으로(예 "지우개" → "eraser")
    pub fn translate(&self, text: &str) -> String {
        let mut t = text.trim().to_lowercase();
        for (a, n) in self.aliases.lock().unwrap().iter() {
            if t.contains(a.as_str()) {
                t = t.replace(a.as_str(), n);
            }
        }
        t
    }
    /// 글 → 길이 1 벡터(소문자로, 별칭은 영어 이름으로, 결과는 기억해 둠)
    pub fn encode(&self, text: &str) -> Result<Arc<Vec<f32>>, String> {
        let key = self.translate(text);
        if let Some(v) = self.cache.lock().unwrap().get(&key) {
            return Ok(v.clone());
        }
        let ids = crate::pe::tokenize(&self.tok, &key)?;
        let mut v = self.m.lock().unwrap().embed_token_ids(&ids, crate::pe::CTX)?.pop().ok_or("no output")?;
        normalize(&mut v);
        let v = Arc::new(v);
        let mut c = self.cache.lock().unwrap();
        if c.len() > 4096 {
            c.clear();
        }
        c.insert(key, v.clone());
        Ok(v)
    }
    pub fn tokenize(&self, text: &str) -> Result<Vec<i32>, String> {
        crate::pe::tokenize(&self.tok, &text.trim().to_lowercase())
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
                Some((n, d)) => (n.split('|').next().unwrap_or(n).trim(), d.split(';').map(str::trim).filter(|x| !x.is_empty()).collect()),
                None => (l.split('|').next().unwrap_or(l).trim(), vec![]),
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
