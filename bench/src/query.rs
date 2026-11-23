//! 조건 B 의 기억 질의: 기억 폴더(PAM 재생이 남긴 objects.json · emb)를 읽어 `/api/query` 와 같은 길(별칭 → 영어 이름 →
//! PE-Core 글 벡터 → memory::query)로 답하고 걸린 시간을 잰다. 글 인코더만 GPU 를 씀.

#[cfg(feature = "gpu")]
pub fn run(out: &std::path::Path, mems: &[std::path::PathBuf], queries: &[String], t_query: Option<f64>) {
    use serde_json::json;
    use std::sync::Arc;
    use std::time::Instant;
    let pe = crate::home("~/pam/models/pe-core-l14-336");
    let text = vision::text::TextEnc::load(&pe, 4).expect("pe text");
    text.load_aliases(&[crate::home("~/pam/vocab/desk.txt"), crate::home("~/pam/vocab/ko_en.txt")]);
    let vocab = vision::text::Vocab::read(&crate::home("~/pam/vocab/desk.voc")).expect("vocab");
    let qv: Vec<(String, Arc<Vec<f32>>)> = vocab.names.iter().cloned().zip(vocab.vecs.iter().cloned()).collect();
    // 데우기(첫 부름의 커널 준비는 재지 않음)
    let _ = text.encode("warm up");
    let mut res = serde_json::Map::new();
    for dir in mems {
        let mut mem = memory::Memory::new(crate::load_robot(), memory::Params::default());
        let n = memory::store::load(&mut mem, dir).unwrap_or_else(|e| panic!("{e}"));
        let saved: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("objects.json")).unwrap()).unwrap();
        let t = t_query.unwrap_or_else(|| saved["time"].as_f64().unwrap_or(0.0));
        let mut per = serde_json::Map::new();
        for q in queries {
            let t0 = Instant::now();
            let tq = text.translate(q);
            let enc = |s: &str| text.encode(s).ok();
            let r = memory::query::query(&mem, &tq, t, &enc, &qv, 5, 0.2, false);
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            per.insert(q.clone(), json!({"translated": tq, "ms": ms, "result": r}));
        }
        eprintln!("{}: {n} objects, {} queries", dir.display(), queries.len());
        res.insert(dir.to_string_lossy().into_owned(), json!({"t": t, "objects": n, "queries": per}));
    }
    std::fs::write(out, serde_json::to_vec_pretty(&serde_json::Value::Object(res)).unwrap()).unwrap();
}

/// 별칭(한국어 등) → 영어 이름: vision::text::TextEnc::translate 와 같은 규칙(GPU 없이)
pub struct Aliases(Vec<(String, String)>);
impl Aliases {
    pub fn load() -> Aliases {
        let t: String = [crate::home("~/pam/vocab/desk.txt"), crate::home("~/pam/vocab/ko_en.txt")].iter().filter_map(|p| std::fs::read_to_string(p).ok()).collect::<Vec<_>>().join("\n");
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
        Aliases(v)
    }
    pub fn translate(&self, text: &str) -> String {
        let mut t = text.trim().to_lowercase();
        for (a, n) in &self.0 {
            if t.contains(a.as_str()) {
                t = t.replace(a.as_str(), n);
            }
        }
        t
    }
}

/// 글 벡터 캐시(GPU 에서 한 번 미리 계산): 이름 표 이름 · 빈 문구 · 기억 속 이름 · 색 + 이름. 없는 글은 None(이름 글자 맞춤만)
pub struct EmbCache {
    pub map: std::collections::HashMap<String, std::sync::Arc<Vec<f32>>>,
    pub misses: std::sync::Mutex<Vec<String>>,
}
impl EmbCache {
    pub fn load(p: &std::path::Path) -> EmbCache {
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))).unwrap();
        let map = v
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, x)| (k.clone(), std::sync::Arc::new(x.as_array().unwrap().iter().map(|f| f.as_f64().unwrap() as f32).collect())))
            .collect();
        EmbCache { map, misses: Default::default() }
    }
    pub fn get(&self, al: &Aliases, s: &str) -> Option<std::sync::Arc<Vec<f32>>> {
        let k = al.translate(s);
        let r = self.map.get(&k).cloned();
        if r.is_none() {
            self.misses.lock().unwrap().push(k);
        }
        r
    }
}

/// 미리 계산: pam-bench embed <out.json> <기억 폴더...>
#[cfg(feature = "gpu")]
pub fn embed(out: &std::path::Path, mems: &[std::path::PathBuf]) {
    let pe = crate::home("~/pam/models/pe-core-l14-336");
    let text = vision::text::TextEnc::load(&pe, 4).expect("pe text");
    let vocab = vision::text::Vocab::read(&crate::home("~/pam/vocab/desk.voc")).expect("vocab");
    let mut phrases: Vec<String> = vocab.names.clone();
    phrases.extend(memory::query::NULLS.iter().map(|s| s.to_string()));
    for d in mems {
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(d.join("objects.json")).unwrap_or_default()).unwrap_or_default();
        for o in v["objects"].as_array().cloned().unwrap_or_default() {
            for k in ["name", "label"] {
                if let Some(n) = o[k].as_str() {
                    phrases.push(n.to_lowercase());
                }
            }
        }
    }
    let base = phrases.clone();
    for c in ["white", "black", "red", "blue", "green", "yellow", "small", "large", "long"] {
        for n in &vocab.names {
            phrases.push(format!("{c} {n}"));
        }
    }
    let _ = base;
    for l in std::fs::read_to_string(crate::home("~/pam/bench/queries.txt")).unwrap_or_default().lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()) {
        phrases.push(l.trim().to_lowercase());
    }
    phrases.sort();
    phrases.dedup();
    let al = Aliases::load();
    let mut m = serde_json::Map::new();
    for p in &phrases {
        let k = al.translate(p);
        if m.contains_key(&k) {
            continue;
        }
        if let Ok(v) = text.encode(&k) {
            m.insert(k, serde_json::json!(v.iter().map(|x| (x * 1e5).round() / 1e5).collect::<Vec<_>>()));
        }
    }
    eprintln!("{} phrases → {}", m.len(), out.display());
    std::fs::write(out, serde_json::to_vec(&serde_json::Value::Object(m)).unwrap()).unwrap();
}
