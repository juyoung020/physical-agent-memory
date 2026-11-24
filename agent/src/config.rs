//! 설정 · 프롬프트 · 도구 설명 파일을 바뀔 때마다 다시 읽음(수정 시각 비교, 명령마다 한 번 확인).
//!
//! ```text
//! agent/config.toml        모델 · effort · 라우터 · 로봇 한계 · 값
//! agent/prompts/system.md  시스템 프롬프트
//! agent/prompts/tools.toml 도구 설명(스키마는 코드, 설명 글만 파일)
//! agent/lexicon.toml       로컬 라우터 낱말(의도 · 관계 · 위험 · 대명사 · 확인)
//! ```
use serde::Deserialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

#[derive(Clone, Debug, Deserialize)]
pub struct ModelCfg {
    pub id: String,
    pub effort: String,
    /// "disabled" 면 생각 끄기(haiku 만 받음, effort high 이하). 없으면 적응형(기본)
    #[serde(default)]
    pub thinking: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Default)]
pub struct Price {
    pub input: f64,
    pub output: f64,
    pub cache_read: f64,
    pub cache_write: f64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Cascade {
    pub first: String,
    pub then: String,
    /// 행동 명령의 모델(없으면 계단 그대로)
    #[serde(default)]
    pub action: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct RouterCfg {
    pub enabled: bool,
    pub match_min: f64,
    pub ambiguous_gap: f64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct RobotCfg {
    pub max_open_mm: f64,
    pub grip_margin_mm: f64,
    pub clearance_mm: f64,
    pub ik_pos_tol_mm: f64,
    pub ik_tilt_tol_deg: f64,
    pub pregrasp_mm: f64,
    /// 닮은 물체: 같은 이름 후보가 기억 자리에서 이만큼(cm) 넘게 떨어지면 확인부터
    pub look_alike_cm: f64,
    /// 닿지 않을 때 "이만큼 가까이" 안내의 기준 거리(로봇 받침에서 수평 mm)
    pub reach_hint_mm: f64,
    /// 집게 기준 상대좌표 오차(실물 측정, mm): 위험 숫자에
    pub grip_rel_err_mm: f64,
    /// 같은 물체로 볼 크기 비 상한(긴 변 · 짧은 변 각각, 1/x ~ x)
    pub size_ratio_max: f64,
    /// 같은 물체로 볼 DINOv3 코사인 하한
    pub reid_min_cos: f64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct WriteCfg {
    pub enabled: bool,
    pub min_size_mm: f64,
    pub max_size_mm: f64,
    pub default_size_mm: f64,
    pub max_chars: usize,
    pub paper_margin_mm: f64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ExecCfg {
    pub enabled: bool,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Config {
    pub mode: String,
    pub max_rounds: usize,
    pub max_tokens: u32,
    pub stream: bool,
    pub max_history: usize,
    pub models: HashMap<String, ModelCfg>,
    pub cascade: Cascade,
    pub router: RouterCfg,
    pub robot: RobotCfg,
    pub write: WriteCfg,
    pub execute: ExecCfg,
    pub moves: MovesCfg,
    pub price: HashMap<String, Price>,
}

impl Config {
    /// "haiku" 같은 별명 → 모델 설정(없으면 모델 id 그대로, effort medium)
    pub fn model(&self, key: &str) -> ModelCfg {
        self.models.get(key).cloned().unwrap_or(ModelCfg { id: key.to_string(), effort: "medium".into(), thinking: None })
    }
}

/// 라우터 낱말 표
#[derive(Clone, Debug, Deserialize, Default)]
pub struct Lexicon {
    /// 의도 → 신호 낱말(소문자, 부분 일치)
    pub intents: HashMap<String, Vec<String>>,
    /// 관계 → 낱말
    pub relations: HashMap<String, Vec<String>>,
    /// 위험 · 거절 낱말
    pub danger: Vec<String>,
    /// 그거 · it
    pub pronouns: Vec<String>,
    pub yes: Vec<String>,
    pub no: Vec<String>,
    /// 필기구로 치는 이름(영어)
    pub pens: Vec<String>,
    pub papers: Vec<String>,
    /// 남은 글자가 이보다 많으면 모델로
    pub leftover_max: usize,
    /// 지워도 되는 낱말(조사 · 어미 · 관사)
    pub filler: Vec<String>,
    /// 자리 말(desk_center · toward_robot) → 낱말
    #[serde(default)]
    pub places: HashMap<String, Vec<String>>,
    /// "살짝" · "a bit"
    #[serde(default)]
    pub small: Vec<String>,
}

#[derive(Clone)]
pub struct Loaded {
    pub cfg: Arc<Config>,
    pub system: Arc<String>,
    /// 도구 이름 → 설명
    pub tool_desc: Arc<HashMap<String, String>>,
    pub lex: Arc<Lexicon>,
    /// 바뀐 차례(캐시 · 로그)
    pub generation: u64,
}

pub struct Files {
    pub dir: PathBuf,
    stamp: Mutex<Vec<Option<SystemTime>>>,
    cur: Mutex<Option<Loaded>>,
}

const NAMES: [&str; 5] = ["config.toml", "prompts/system.md", "prompts/tools.toml", "lexicon.toml", "config.local.toml"];

fn mtime(p: &Path) -> Option<SystemTime> {
    std::fs::metadata(p).and_then(|m| m.modified()).ok()
}

impl Files {
    pub fn new(dir: &Path) -> Files {
        Files { dir: dir.to_path_buf(), stamp: Mutex::new(vec![]), cur: Mutex::new(None) }
    }
    /// 지금 설정(파일이 바뀌었으면 다시 읽음; 읽기 실패면 직전 것을 쓰고 오류를 알림)
    pub fn get(&self) -> Result<Loaded, String> {
        let st: Vec<Option<SystemTime>> = NAMES.iter().map(|n| mtime(&self.dir.join(n))).collect();
        let mut cur = self.cur.lock().unwrap();
        let mut stamp = self.stamp.lock().unwrap();
        if cur.is_some() && *stamp == st {
            return Ok(cur.clone().unwrap());
        }
        match self.load(cur.as_ref().map(|c| c.generation + 1).unwrap_or(1)) {
            Ok(l) => {
                if cur.is_some() {
                    eprintln!("agent: 설정 다시 읽음(generation {})", l.generation);
                }
                *cur = Some(l.clone());
                *stamp = st;
                Ok(l)
            }
            Err(e) => match cur.clone() {
                Some(c) => {
                    eprintln!("agent: 설정 읽기 실패, 직전 것을 씀: {e}");
                    *stamp = st;
                    Ok(c)
                }
                None => Err(e),
            },
        }
    }
    fn load(&self, generation: u64) -> Result<Loaded, String> {
        let rd = |n: &str| std::fs::read_to_string(self.dir.join(n)).map_err(|e| format!("{n}: {e}"));
        let cfg: Config = read_config(&self.dir)?;
        let system = rd(NAMES[1])?;
        let td: HashMap<String, String> = toml::from_str(&rd(NAMES[2])?).map_err(|e| format!("tools.toml: {e}"))?;
        let lex: Lexicon = toml::from_str(&rd(NAMES[3])?).map_err(|e| format!("lexicon.toml: {e}"))?;
        Ok(Loaded { cfg: Arc::new(cfg), system: Arc::new(system.trim().to_string()), tool_desc: Arc::new(td), lex: Arc::new(lex), generation })
    }
}

/// 별칭 사전: vocab/desk.txt("name|별칭,별칭: 설명", 물체 이름) + vocab/ko_en.txt("english|ko,ko", 꾸밈말 — 위치말은 뺌)
/// → (별칭, 영어, 물체인가) 긴 것 먼저
pub fn load_aliases(vocab_dir: &Path) -> Vec<(String, String, bool)> {
    let mut out: Vec<(String, String, bool)> = vec![];
    for (f, is_obj) in [("desk.txt", true), ("ko_en.txt", false)] {
        let Ok(t) = std::fs::read_to_string(vocab_dir.join(f)) else { continue };
        for l in t.lines() {
            let l = l.trim();
            if l.is_empty() || l.starts_with('#') {
                continue;
            }
            let head = l.split(':').next().unwrap_or("");
            let Some((en, al)) = head.split_once('|') else {
                out.push((head.trim().to_lowercase(), head.trim().to_lowercase(), is_obj));
                continue;
            };
            let en = en.trim().to_lowercase();
            // 위치말(옆 · 근처 · 밑 · 책상 위)은 라우터의 관계 표가 맡음
            if !is_obj && ["next to", "near", "under", "on the desk"].contains(&en.as_str()) {
                continue;
            }
            out.push((en.clone(), en.clone(), is_obj));
            for a in al.split(',') {
                let a = a.trim().to_lowercase();
                if !a.is_empty() {
                    out.push((a, en.clone(), is_obj));
                }
            }
        }
    }
    // 같은 물건 다른 말(vocab/synonyms.txt, 한 줄 = 쉼표 묶음): 낱말마다 그 낱말 그대로 물체로(묶음 맞춤은 기억 검색이 함)
    for l in std::fs::read_to_string(vocab_dir.join("synonyms.txt")).unwrap_or_default().lines() {
        let l = l.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        for w in l.split(',').map(|w| w.trim().to_lowercase()).filter(|w| !w.is_empty()) {
            out.push((w.clone(), w, true));
        }
    }
    // 영어 복수(batteries · erasers · boxes)도 같은 물체로
    let mut plural = vec![];
    for (a, en, is_obj) in &out {
        if *is_obj && a.is_ascii() && !a.ends_with('s') {
            if let Some(stem) = a.strip_suffix('y') {
                plural.push((format!("{stem}ies"), en.clone(), true));
            }
            plural.push((format!("{a}s"), en.clone(), true));
            plural.push((format!("{a}es"), en.clone(), true));
        }
    }
    out.extend(plural);
    // 물체 이름과 같은 꾸밈말 항목(paper|종이 등)은 물체로
    let objs: std::collections::HashSet<String> = out.iter().filter(|a| a.2).map(|a| a.0.clone()).collect();
    out.retain(|a| a.2 || !objs.contains(&a.0));
    out.sort_by(|a, b| b.0.chars().count().cmp(&a.0.chars().count()));
    out.dedup();
    out
}

#[derive(Clone, Debug, Deserialize)]
pub struct MovesCfg {
    pub desk_center_cm: [f64; 2],
    pub near_robot_cm: f64,
    pub nudge_cm: f64,
    pub small_nudge_cm: f64,
    pub search_cm: f64,
}

/// 표 깊게 합치기: b 의 값이 a 를 덮음
fn merge(a: &mut toml::Table, b: toml::Table) {
    for (k, v) in b {
        match (a.get_mut(&k), v) {
            (Some(toml::Value::Table(x)), toml::Value::Table(y)) => merge(x, y),
            (_, v) => {
                a.insert(k, v);
            }
        }
    }
}

/// config.toml(저장소 기본) + config.local.toml(이 기계만, git 밖) + 환경변수 PAM_AGENT_EXECUTE(1 · 0, 실팔 실행 켜기)
pub fn read_config(dir: &Path) -> Result<Config, String> {
    let base = std::fs::read_to_string(dir.join("config.toml")).map_err(|e| format!("config.toml: {e}"))?;
    let mut t: toml::Table = toml::from_str(&base).map_err(|e| format!("config.toml: {e}"))?;
    if let Ok(local) = std::fs::read_to_string(dir.join("config.local.toml")) {
        let l: toml::Table = toml::from_str(&local).map_err(|e| format!("config.local.toml: {e}"))?;
        merge(&mut t, l);
    }
    let mut cfg: Config = toml::Value::Table(t).try_into().map_err(|e| format!("config: {e}"))?;
    match std::env::var("PAM_AGENT_EXECUTE").ok().as_deref() {
        Some("1") => cfg.execute.enabled = true,
        Some("0") => cfg.execute.enabled = false,
        _ => {}
    }
    Ok(cfg)
}

/// 실팔 실행이 켜져 있나(arm.rs 가 실행 때마다 부름): config.toml → config.local.toml → PAM_AGENT_EXECUTE
pub fn execute_enabled(agent_dir: &Path) -> bool {
    read_config(agent_dir).map(|c| c.execute.enabled).unwrap_or(false)
}

#[cfg(test)]
mod tests {
    #[test]
    fn local_and_env_override_execute() {
        let d = std::env::temp_dir().join(format!("pam_agent_cfg_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let base = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/config.toml")).unwrap();
        let base = base.replace("[execute]\n", "[execute]\nenabled = false\n").lines().scan(false, |seen, l| {
            // 기본 파일의 enabled 줄은 하나만 남김(위에서 넣은 false)
            if l.trim_start().starts_with("enabled =") && *seen && l.contains("true") {
                return Some(String::new());
            }
            if l.trim_start() == "enabled = false" {
                *seen = true;
            }
            Some(l.to_string())
        }).collect::<Vec<_>>().join("\n");
        std::fs::write(d.join("config.toml"), &base).unwrap();
        assert!(!super::execute_enabled(&d));
        std::fs::write(d.join("config.local.toml"), "[execute]\nenabled = true\n").unwrap();
        assert!(super::execute_enabled(&d));
        unsafe { std::env::set_var("PAM_AGENT_EXECUTE", "0") };
        assert!(!super::execute_enabled(&d));
        unsafe { std::env::set_var("PAM_AGENT_EXECUTE", "1") };
        std::fs::remove_file(d.join("config.local.toml")).unwrap();
        assert!(super::execute_enabled(&d));
        unsafe { std::env::remove_var("PAM_AGENT_EXECUTE") };
        let _ = std::fs::remove_dir_all(&d);
    }
}
