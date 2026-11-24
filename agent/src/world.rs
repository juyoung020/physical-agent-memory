//! 에이전트가 보는 세계: 기억(Memory) · 글 벡터 · 지금 시각 · 집게 기준 잡기 · 의도 기록.
//! PAM 프로세스 안에서는 `Host`(닫힘 함수로 App 을 빌림), 따로 돌릴 때는 `MemWorld`(기억 폴더를 읽음).
use memory::Memory;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

pub type Vec32 = Arc<Vec<f32>>;

pub trait World: Send + Sync {
    /// 기억을 잠깐 빌려 f 를 부름(지금 시각과 함께). 잠금은 짧게: 글 벡터는 미리 `encode` 로 데워 둔다
    fn with_mem(&self, f: &mut dyn FnMut(&Memory, f64));
    /// 글 → PE-Core 글 벡터(별칭은 영어로 바꾼 뒤, 캐시)
    fn encode(&self, s: &str) -> Option<Vec32>;
    /// 이름 표(이름, 글 벡터)
    fn vocab(&self) -> &[(String, Vec32)];
    /// 별칭(한국어 등) → 영어 이름
    fn translate(&self, s: &str) -> String;
    /// 지금 장면의 집게 기준 잡기(/api/grasp 와 같은 꼴), 없으면 None
    fn gripper_grasp(&self, _id: u32) -> Option<Value> {
        None
    }
    /// 의도 기록 파일(intents.jsonl) 경로
    fn intents_path(&self) -> PathBuf;
    /// 글 벡터를 쓸 수 있나(없으면 이름 글자 일치만)
    fn has_text(&self) -> bool {
        true
    }
    /// 로봇 모델(IK)
    fn robot(&self) -> &kin::Robot;
    /// 쓰기 스킬 계획 API(skillarm-write-server). None = 연결 안 됨
    fn write_skill(&self, req: &Value) -> Option<Result<Value, String>> {
        crate::skill::plan_write(req)
    }
}

/// 의도 한 줄 덧붙이기(intents.jsonl; skillarm 스킬이 읽음). 팔 명령은 보내지 않는다
pub fn append_intent(path: &Path, e: &Value) -> bool {
    use std::io::Write;
    std::fs::OpenOptions::new().create(true).append(true).open(path).and_then(|mut f| writeln!(f, "{e}")).is_ok()
}

pub fn now() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

type MemFn = Box<dyn Fn(&mut dyn FnMut(&Memory, f64)) + Send + Sync>;
type GraspFn = Box<dyn Fn(u32) -> Option<Value> + Send + Sync>;

/// PAM 프로세스 안: App 을 닫힘 함수로 빌림
pub struct Host {
    pub mem: MemFn,
    pub text: Option<Arc<vision::text::TextEnc>>,
    pub qv: Vec<(String, Vec32)>,
    pub grasp: GraspFn,
    pub dir: PathBuf,
    pub robot: kin::Robot,
}

impl World for Host {
    fn with_mem(&self, f: &mut dyn FnMut(&Memory, f64)) {
        (self.mem)(f)
    }
    fn encode(&self, s: &str) -> Option<Vec32> {
        self.text.as_ref().and_then(|t| t.encode(s).ok())
    }
    fn vocab(&self) -> &[(String, Vec32)] {
        &self.qv
    }
    fn translate(&self, s: &str) -> String {
        self.text.as_ref().map(|t| t.translate(s)).unwrap_or_else(|| s.trim().to_lowercase())
    }
    fn has_text(&self) -> bool {
        self.text.is_some()
    }
    fn gripper_grasp(&self, id: u32) -> Option<Value> {
        (self.grasp)(id)
    }
    fn intents_path(&self) -> PathBuf {
        self.dir.join("intents.jsonl")
    }
    fn robot(&self) -> &kin::Robot {
        &self.robot
    }
}

/// 따로 돌릴 때(평가 · 대화 시험 · 시험 서버): 기억 폴더를 읽어 둔 것, 시각은 고정 또는 지금.
/// 글 벡터: GPU 인코더(`text`)가 있으면 그것(쓴 글은 캐시에 모음), 없으면 디스크 캐시만(GPU 없이; 캐시에 없는 글은 이름 글자 일치)
pub struct MemWorld {
    pub mem: Mutex<Memory>,
    pub text: Option<Arc<vision::text::TextEnc>>,
    pub cache: Mutex<std::collections::HashMap<String, Vec32>>,
    /// 캐시에도 인코더에도 없을 때 쓰는 대체(이름 표 desk.voc 벡터: 설명을 섞어 만든 것이라 인코더 값과 조금 다름)
    pub seed: std::collections::HashMap<String, Vec32>,
    /// 별칭(영어로 바꾸기, 인코더 없을 때)
    pub aliases: Vec<(String, String)>,
    pub qv: Vec<(String, Vec32)>,
    pub dir: PathBuf,
    /// 의도를 쓸 곳(기본: 기억 폴더가 아니라 data/agent_intents.jsonl — 남의 기억 폴더를 건드리지 않게)
    pub intents: PathBuf,
    /// 평가 재현용 고정 시각(None 이면 지금)
    pub t: Option<f64>,
    pub robot: kin::Robot,
}

impl World for MemWorld {
    fn with_mem(&self, f: &mut dyn FnMut(&Memory, f64)) {
        let g = self.mem.lock().unwrap();
        f(&g, self.t.unwrap_or_else(now))
    }
    fn encode(&self, s: &str) -> Option<Vec32> {
        let key = self.translate(s);
        if let Some(v) = self.cache.lock().unwrap().get(&key) {
            return Some(v.clone());
        }
        let Some(v) = self.text.as_ref().and_then(|t| t.encode(s).ok()) else {
            // 대체 벡터는 캐시에 빈 문구(NULLS)가 있을 때만: 없으면 사진 일치가 부풀어 이름 글자 일치만 씀
            let has_nulls = self.cache.lock().unwrap().contains_key(memory::query::NULLS[0]);
            return if has_nulls { self.seed.get(&key).cloned() } else { None };
        };
        self.cache.lock().unwrap().insert(key, v.clone());
        Some(v)
    }
    fn has_text(&self) -> bool {
        self.text.is_some() || self.cache.lock().unwrap().contains_key(memory::query::NULLS[0])
    }
    fn vocab(&self) -> &[(String, Vec32)] {
        &self.qv
    }
    fn translate(&self, s: &str) -> String {
        if let Some(t) = &self.text {
            return t.translate(s);
        }
        let mut t = s.trim().to_lowercase();
        for (a, n) in &self.aliases {
            if a != n && t.contains(a.as_str()) {
                t = t.replace(a.as_str(), n);
            }
        }
        t
    }
    fn intents_path(&self) -> PathBuf {
        self.intents.clone()
    }
    fn robot(&self) -> &kin::Robot {
        &self.robot
    }
}

pub fn home(p: &str) -> PathBuf {
    PathBuf::from(p.replacen('~', &std::env::var("HOME").unwrap_or_default(), 1))
}

/// SO-101 MJCF(+ 손목 카메라 받침) — pam 실행 파일과 같은 모델
pub fn load_robot() -> Result<kin::Robot, String> {
    let mut r = kin::load(&home("~/skillarm/models/so101/so101_task_robot.xml"))?;
    r.attach_mesh_mm("gripper", "../accessories/c270_wrist_mount")?;
    Ok(r)
}

/// 글 벡터 캐시 파일(영어로 바꾼 글 → PE-Core 글 벡터), 이진 꼴:
/// [u32 글 길이][글 UTF-8][u32 차원][f32 × 차원] 반복
pub fn load_emb_cache(p: &Path) -> std::collections::HashMap<String, Vec32> {
    let mut m = std::collections::HashMap::new();
    let Ok(b) = std::fs::read(p) else { return m };
    let mut i = 0;
    let u32at = |b: &[u8], i: usize| b.get(i..i + 4).map(|x| u32::from_le_bytes([x[0], x[1], x[2], x[3]]) as usize);
    while let Some(n) = u32at(&b, i) {
        i += 4;
        let Some(k) = b.get(i..i + n).and_then(|x| std::str::from_utf8(x).ok()) else { break };
        i += n;
        let Some(d) = u32at(&b, i) else { break };
        i += 4;
        let Some(raw) = b.get(i..i + 4 * d) else { break };
        i += 4 * d;
        let v: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        m.insert(k.to_string(), Arc::new(v));
    }
    m
}

pub fn save_emb_cache(p: &Path, m: &std::collections::HashMap<String, Vec32>) -> std::io::Result<()> {
    let mut keys: Vec<&String> = m.keys().collect();
    keys.sort();
    let mut b = vec![];
    for k in keys {
        let v = &m[k];
        b.extend((k.len() as u32).to_le_bytes());
        b.extend(k.as_bytes());
        b.extend((v.len() as u32).to_le_bytes());
        for x in v.iter() {
            b.extend(x.to_le_bytes());
        }
    }
    std::fs::write(p, b)
}

impl MemWorld {
    /// 기억 폴더 + 글 벡터(gpu = PE-Core 인코더를 GPU 에 올림, 아니면 캐시 파일만) · 이름 표(desk.voc, 디스크)
    pub fn open(dir: &Path, models: &Path, vocab: &Path, gpu: bool, cache: &Path) -> Result<MemWorld, String> {
        let robot = load_robot()?;
        let mut m = Memory::new(load_robot()?, memory::Params::default());
        memory::store::load(&mut m, dir)?;
        let text = if gpu {
            let t = vision::text::TextEnc::load(&models.join("pe-core-l14-336"), 4)?;
            t.load_aliases(&[vocab.with_extension("txt"), vocab.with_file_name("ko_en.txt")]);
            Some(Arc::new(t))
        } else {
            None
        };
        let v = vision::text::Vocab::read(vocab)?;
        let qv: Vec<(String, Vec32)> = v.names.iter().cloned().zip(v.vecs.iter().cloned()).collect();
        let mut aliases: Vec<(String, String)> = crate::config::load_aliases(vocab.parent().unwrap_or(Path::new("."))).into_iter().map(|(a, e, _)| (a, e)).collect();
        aliases.retain(|(a, _)| !a.is_ascii());
        let intents = home("~/pam/data/agent_intents.jsonl");
        // 대체: 이름 표(desk.voc) 글 벡터(캐시 · 인코더 모두 없을 때)
        let mut seed = std::collections::HashMap::new();
        for (n, v) in &qv {
            seed.insert(n.to_lowercase(), v.clone());
        }
        Ok(MemWorld { mem: Mutex::new(m), text, cache: Mutex::new(load_emb_cache(cache)), seed, aliases, qv, dir: dir.to_path_buf(), intents, t: None, robot })
    }
}

/// 지금 사진에서 보이는 같은 이름 후보(닮은 물체 가리기용). PAM 프로세스가 `set_live_hook` 으로 건다.
/// 이름(영어) → [{"pos_m": [x, y], "size_m": [긴 변, 짧은 변], "dino_cos": 기억 물체와의 DINOv3 코사인 | null, "mem_id": 이어 붙은 기억 번호 | null}]
pub type LiveFn = Box<dyn Fn(&str) -> Vec<Value> + Send + Sync>;
static LIVE: std::sync::OnceLock<LiveFn> = std::sync::OnceLock::new();
pub fn set_live_hook(f: LiveFn) {
    let _ = LIVE.set(f);
}
pub fn live_candidates(name: &str) -> Vec<Value> {
    LIVE.get().map(|f| f(name)).unwrap_or_default()
}

/// 물리 계획기(/api/twin/plan 과 같은 계산): (물체 번호, 놓을 자리 x · y m | None = 제자리) → 답 JSON
/// {"best", "summary", "unreachable", "reach_mm", "candidates": [{"status", "approach_used", "tilt_deg", …}]} 또는 {"error"}.
/// PAM 프로세스가 `set_twin_hook` 으로 걸고, 없으면 `PAM_TWIN_URL`(예 http://127.0.0.1:8092)의 /api/twin/plan 을 부름
pub type TwinFn = Box<dyn Fn(u32, Option<[f64; 2]>) -> Value + Send + Sync>;
static TWIN: std::sync::OnceLock<TwinFn> = std::sync::OnceLock::new();
pub fn set_twin_hook(f: TwinFn) {
    let _ = TWIN.set(f);
}
/// 계획기 시간 제한: 넘으면 오류(도구가 그대로 답함)
pub const TWIN_TIMEOUT_S: f64 = 3.0;

/// Ok(Some) = 계획기 답, Ok(None) = 계획기 없음 · 계획기가 오류로 답함(에이전트 IK 판정만), Err = 시간 초과 · 연결 실패
pub fn twin_plan(id: u32, to: Option<[f64; 2]>) -> Result<Option<Value>, String> {
    let limit = std::time::Duration::from_secs_f64(TWIN_TIMEOUT_S);
    if TWIN.get().is_some() {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(TWIN.get().map(|f| f(id, to)));
        });
        return match rx.recv_timeout(limit) {
            Ok(Some(v)) => Ok(v["error"].is_null().then_some(v)),
            Ok(None) => Ok(None),
            Err(_) => Err(format!("physics planner timed out ({TWIN_TIMEOUT_S:.0} s); try again in a moment")),
        };
    }
    let Ok(base) = std::env::var("PAM_TWIN_URL") else { return Ok(None) };
    let mut url = format!("{}/api/twin/plan?id={id}", base.trim_end_matches('/'));
    if let Some(p) = to {
        url += &format!("&to={:.4},{:.4}", p[0], p[1]);
    }
    let a: ureq::Agent = ureq::Agent::config_builder().http_status_as_error(false).timeout_global(Some(limit)).build().into();
    let body = a.get(&url).call().and_then(|r| r.into_body().read_to_string()).map_err(|e| match e {
        ureq::Error::Timeout(_) => format!("physics planner timed out ({TWIN_TIMEOUT_S:.0} s); try again in a moment"),
        e => format!("physics planner: {e}"),
    })?;
    let v: Value = serde_json::from_str(&body).map_err(|e| format!("physics planner json: {e}"))?;
    Ok(v["error"].is_null().then_some(v))
}

/// 실팔 실행 결과(마지막 하나, arm.rs 의 /api/arm/exec 와 같은 것). PAM 프로세스가 `set_exec_hook` 으로 건다
pub type ExecFn = Box<dyn Fn() -> Value + Send + Sync>;
static EXEC: std::sync::OnceLock<ExecFn> = std::sync::OnceLock::new();
pub fn set_exec_hook(f: ExecFn) {
    let _ = EXEC.set(f);
}
pub fn last_real_run() -> Option<Value> {
    EXEC.get().map(|f| f()).filter(|v| !v.is_null())
}

/// 실팔 실패 → 에이전트 결과 코드(복구 정책은 시스템 프롬프트): arm.rs 의 오류 글 · 단계에서
pub fn real_code(r: &Value) -> &'static str {
    if r["running"] == json!(true) {
        return "running";
    }
    if r["ok"] == json!(true) {
        return "ok";
    }
    let e = r["error"].as_str().unwrap_or("").to_lowercase();
    let st = r["stage"].as_str().unwrap_or("");
    if e.contains("thermal") || e.contains("refus") || e.contains("aborted") {
        "servo_refused"
    } else if e.contains("empty grasp") {
        "grasp_missed"
    } else if e.contains("slipped") {
        "slipped"
    } else if e.contains("not seen on re-look") || e.contains("not seen") {
        "not_seen"
    } else if e.contains("object moved") {
        "memory_offset"
    } else if e.contains("collision") || e.contains("blocked") {
        "collision"
    } else if st == "plan" || e.contains("planner") || e.contains("no collision-free") {
        "plan_failed"
    } else if st == "connect" {
        "arm_offline"
    } else {
        "failed"
    }
}
