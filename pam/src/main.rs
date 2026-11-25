//! pam — skillarm 물체 장기 기억.
//!
//! ```text
//! pam run  [--replay <기록>]... | --live   [--mem <기억 폴더>] [--serve <주소:포트>] [--ep cpu|cuda] [--eval <표.json>] …
//! pam query --mem <기억 폴더> "<글>"          글 질의 한 번(JSON)
//! pam encode-vocab <이름 목록.txt> <out.voc>  이름 표 글 벡터 만들기
//! pam lagscan <데모 묶음 폴더>                 카메라 지연(0–0.4 s)별 정지 지우개 위치 퍼짐
//! ```

mod arm;
mod depth;
mod e2e;
mod embedq;
mod eval;
mod mvs;
mod grasp;
mod meshq;
mod pipe;
mod segq;
mod fkslam;
mod slamrun;
mod mapeval;
mod pointmap;
mod tsdf;
mod twin;
mod source;
mod srv;
mod viewer;

use memory::{Memory, Params};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const MJCF: &str = "~/skillarm/models/so101/so101_task_robot.xml";

/// SO-101 모델 + 손목 카메라 고정대(mm STL 을 gripper 몸체에, 원본 MJCF 는 그대로)
pub fn load_robot() -> kin::Robot {
    let mut r = kin::load(&home(MJCF)).unwrap_or_else(|e| panic!("{e}"));
    r.attach_mesh_mm("gripper", "../accessories/c270_wrist_mount").unwrap_or_else(|e| panic!("{e}"));
    // 보정(ChArUco 확정 뒤): 환경 변수 PAM_CALIB=<json> 이면 관절 오프셋 · 카메라 외부 파라미터를 넣음(기본은 넣지 않음)
    if let Ok(p) = std::env::var("PAM_CALIB") {
        r.apply_calib(Path::new(&p)).unwrap_or_else(|e| panic!("PAM_CALIB: {e}"));
        eprintln!("calib: {p} 적용");
    }
    r
}

pub fn home(p: &str) -> PathBuf {
    PathBuf::from(p.replacen('~', &std::env::var("HOME").unwrap_or_default(), 1))
}

struct Args {
    replay: Vec<PathBuf>,
    live: bool,
    servo: String,
    camera: String,
    mem: PathBuf,
    serve: Option<String>,
    models: PathBuf,
    vocab: PathBuf,
    lag: f64,
    eval: Option<PathBuf>,
    eps: Option<(usize, usize)>,
    time_offset: f64,
    hold: bool,
    speed_gate: f64,
    every: usize,
    max_frames: usize,
    depth: String,
    realtime: bool,
    repeat: usize,
    depth_gamma: Option<f64>,
    seg_hz: f64,
    no_seg: bool,
    arm_exec: bool,
    sam3_thr: f32,
}

fn parse(mut it: impl Iterator<Item = String>) -> Args {
    let mut a = Args {
        replay: vec![],
        live: false,
        servo: "127.0.0.1:7755".into(),
        camera: "127.0.0.1:7756".into(),
        mem: home("~/pam/memory_store/desk"),
        serve: None,
        models: home("~/pam/models"),
        vocab: home("~/pam/vocab/desk.voc"),
        lag: kin::CAM_LAG_S,
        eval: None,
        eps: None,
        time_offset: 0.0,
        hold: false,
        speed_gate: 0.6,
        every: 1,
        max_frames: usize::MAX,
        depth: "plane".into(),
        realtime: false,
        repeat: 1,
        depth_gamma: None,
        seg_hz: 4.0,
        no_seg: false,
        arm_exec: false,
        sam3_thr: 0.4,
    };
    while let Some(k) = it.next() {
        let mut v = || it.next().unwrap_or_else(|| panic!("{k}: 값이 없음"));
        match k.as_str() {
            "--replay" => a.replay.push(home(&v())),
            "--live" => a.live = true,
            "--servo" => a.servo = v(),
            "--camera" => a.camera = v(),
            "--mem" => a.mem = home(&v()),
            "--serve" => a.serve = Some(v()),
            // 예전 ONNX Runtime 인자(모두 직접 CUDA 라 쓰지 않음): 스크립트가 넘겨도 받아 넘김
            "--ep" | "--threads" => {
                let _ = v();
            }
            "--models" => a.models = home(&v()),
            "--vocab" => a.vocab = home(&v()),
            "--seg-hz" => a.seg_hz = v().parse().unwrap(),
            // 분할 끄기(지도만): --no-seg 또는 --seg none. --seg sam3 은 기본
            "--no-seg" => a.no_seg = true,
            // 실물 팔 실행을 열 수 있게(agent/config.toml [execute] enabled = true 도 있어야, arm.rs)
            "--arm-exec" => a.arm_exec = true,
            "--seg" => a.no_seg = matches!(v().as_str(), "none" | "off"),
            "--sam3-thr" => a.sam3_thr = v().parse().unwrap(),
            "--lag" => a.lag = v().parse().unwrap(),
            "--eval" => a.eval = Some(home(&v())),
            "--eps" => {
                let s = v();
                let (x, y) = s.split_once('-').expect("--eps A-B");
                a.eps = Some((x.parse().unwrap(), y.parse().unwrap()));
            }
            "--time-offset" => a.time_offset = v().parse().unwrap(),
            "--hold" => a.hold = true,
            "--speed-gate" => a.speed_gate = v().parse().unwrap(),
            "--every" => a.every = v().parse().unwrap(),
            "--max-frames" => a.max_frames = v().parse().unwrap(),
            "--depth" => a.depth = v(),
            "--realtime" => a.realtime = true,
            "--repeat" => a.repeat = v().parse().unwrap(),
            "--depth-gamma" => a.depth_gamma = v().parse().ok(),
            _ => panic!("모르는 인자 {k}"),
        }
    }
    a
}

/// 뷰어 · 질의 서버와 처리 스레드가 함께 보는 상태
pub struct App {
    pub mem: Memory,
    /// 집게 기준 잡기(장면마다, /api/grasp)
    pub grasp: Vec<grasp::Rel>,
    pub grasp_t: f64,
    pub dir: PathBuf,
    pub objects_cache: Value,
    pub cache_t: f64,
    pub last: Option<Last>,
    pub stats: Stats,
    pub crops: Vec<(u32, Vec<u8>)>,
    /// 팔 상태 추정용 최근 (시각, 집게 끝, 집게 열림)
    pub arm_hist: std::collections::VecDeque<(f64, kin::V3, f64)>,
    /// skillarm 이 알려 준 지금 스킬(`/api/skill?name=…`)과 시각
    pub skill: Option<(String, f64)>,
    /// 뷰어 view.json 을 마지막으로 쓴 내용(시각 뺀 것): 바뀔 때만 다시 씀
    pub view_sig: u64,
    /// 점 지도 PLY 판: (점 지도 판, 점 수), 물체별 (판, 점 수)
    pub pts: viewer::Pts,
    pub pts_written: Option<Instant>,
    /// 물리 계획기 점 지도 장애물(점 지도 파일을 쓸 때마다 10 s 간격으로 새로)
    pub plan_pts: Arc<Vec<[f32; 3]>>,
    /// 실시간 기억 게이트(pipe::Perception::gate + 지금 장면의 frame_synced · moving)
    pub gate: Value,
    pub scene_written: Option<Instant>,
}

pub struct Last {
    pub t: f64,
    pub jpg: Arc<Vec<u8>>,
    pub state: [f64; 6],
    pub cam: kin::Pose,
    pub intr: kin::Intr,
    pub dets: Vec<pipe::DetView>,
    pub timing: pipe::Timing,
    pub skipped: Option<&'static str>,
    pub moving: bool,
}

#[derive(Default)]
pub struct Stats {
    pub frames: u64,
    pub dropped: u64,
    pub total_ms: std::collections::VecDeque<f64>,
    pub latency_ms: std::collections::VecDeque<f64>,
    pub proc_times: std::collections::VecDeque<f64>,
    pub saves: u64,
    pub save_ms: f64,
    pub map_ms: f64,
    pub map_latency_ms: std::collections::VecDeque<f64>,
}
fn pct(v: &std::collections::VecDeque<f64>, p: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mut s: Vec<f64> = v.iter().copied().collect();
    s.sort_by(|a, b| a.total_cmp(b));
    s[((s.len() - 1) as f64 * p).round() as usize]
}
impl Stats {
    pub fn json(&self) -> Value {
        let rate = if self.proc_times.len() > 1 {
            (self.proc_times.len() - 1) as f64 / (self.proc_times.back().unwrap() - self.proc_times.front().unwrap()).max(1e-3)
        } else {
            0.0
        };
        let r1 = |x: f64| (x * 10.0).round() / 10.0;
        json!({"frames": self.frames, "dropped": self.dropped, "proc_fps": r1(rate),
            "proc_ms_p50": r1(pct(&self.total_ms, 0.5)), "proc_ms_p95": r1(pct(&self.total_ms, 0.95)),
            "latency_ms_p50": r1(pct(&self.latency_ms, 0.5)), "latency_ms_p95": r1(pct(&self.latency_ms, 0.95)),
            "saves": self.saves, "save_ms": r1(self.save_ms),
            "map_chunk_ms": r1(self.map_ms), "frame_to_map_ms_p50": r1(pct(&self.map_latency_ms, 0.5)), "frame_to_map_ms_p95": r1(pct(&self.map_latency_ms, 0.95))})
    }
}

/// 프로세스에 한 벌만 올리는 모델(서버 여럿이 함께): SAM 3 · PE-Core(사진 · 글) · DINOv3 · 이름 표
pub struct Shared {
    sam3: Option<Arc<Mutex<vision::sam3::Sam3>>>,
    /// 물체 메쉬(SAM 3D Objects), 가중치 · 등록이 없으면 None
    sam3d: Option<Arc<Mutex<pam_infer::Model>>>,
    emb: Arc<Mutex<vision::embed::Embed>>,
    dino: Option<Arc<Mutex<vision::dino::Dino>>>,
    vocab: Arc<vision::text::Vocab>,
    text: Option<Arc<vision::text::TextEnc>>,
    qv: Vec<(String, Arc<Vec<f32>>)>,
}

fn load_shared(a: &Args) -> Arc<Shared> {
    // 마스크: SAM 3(글 프롬프트, 키 사진 비동기)
    let pf = std::env::var("PAM_SAM3_PROMPTS").map(PathBuf::from).unwrap_or_else(|_| a.vocab.with_file_name("sam3_prompts.txt"));
    let sam3 = (!a.no_seg).then(|| Arc::new(Mutex::new(vision::sam3::Sam3::new(&a.models.join("sam3"), &pf, a.sam3_thr).unwrap_or_else(|e| panic!("sam3: {e}")))));
    // 사진 · 글 벡터: PE-Core L14-336(pam-infer 직접 CUDA, 모델 하나를 함께 씀)
    let pe_dir = a.models.join("pe-core-l14-336");
    let emb = vision::embed::Embed::new(&pe_dir).unwrap_or_else(|e| panic!("pe-core: {e}"));
    let text = vision::text::TextEnc::load(&pe_dir, 4).ok().map(|t| {
        t.load_aliases(&[a.vocab.with_extension("txt"), a.vocab.with_file_name("ko_en.txt")]);
        memory::query::load_synonyms(&a.vocab.with_file_name("synonyms.txt"));
        memory::query::load_sizes(&a.vocab.with_file_name("sizes.txt"));
        Arc::new(t)
    });
    if !a.vocab.exists() {
        let list = a.vocab.with_extension("txt");
        let enc = text.as_ref().expect("이름 표를 만들려면 글 인코더가 필요");
        let n = vision::text::Vocab::encode_file(enc, &list, &a.vocab).unwrap();
        eprintln!("vocab: {} 이름 → {}", n, a.vocab.display());
    }
    let vocab = vision::text::Vocab::read(&a.vocab).unwrap_or_else(|e| panic!("{e}"));
    let qv: Vec<(String, Arc<Vec<f32>>)> = vocab.names.iter().cloned().zip(vocab.vecs.iter().cloned()).collect();
    let dino = vision::dino::Dino::new(&a.models.join("dinov3-vitb16")).map_err(|e| eprintln!("dinov3: {e} (재식별은 PE 만)")).ok();
    let sam3d = if std::env::var_os("PAM_NO_SAM3D").is_some() {
        None
    } else {
        pam_infer::Model::open("sam3d", a.models.join("sam3d").to_str().unwrap(), vision::GPU_MEM_MB, "")
            .map_err(|e| eprintln!("sam3d: {e} (메쉬 없이)"))
            .ok()
            .map(|m| Arc::new(Mutex::new(m)))
    };
    Arc::new(Shared { sam3, sam3d, emb: Arc::new(Mutex::new(emb)), dino: dino.map(|d| Arc::new(Mutex::new(d))), vocab: Arc::new(vocab), text, qv })
}

/// 서버(입력 하나)마다: 일꾼 · 지도 · 깊이는 따로, 모델은 Shared 것을
fn perception(a: &Args, sh: &Shared) -> pipe::Perception {
    let seg = match (&sh.sam3, a.no_seg) {
        (Some(m), false) => pipe::Segmenter::Sam3(segq::Worker::start(m.clone())),
        _ => pipe::Segmenter::Off,
    };
    let mono = match a.depth.as_str() {
        "plane" => None,
        "da3mv" => {
            // 실시간 여러 시점 깊이(DA3-LARGE any-view, pam-infer), K = PAM_DA3MV_K(기본 8)
            let k = std::env::var("PAM_DA3MV_K").ok().and_then(|s| s.parse().ok()).unwrap_or(8);
            // 비동기 일꾼(장면 고리는 기다리지 않음), PAM_DA3MV_SYNC 면 장면마다 기다림
            Some(if std::env::var("PAM_DA3MV_SYNC").is_ok() { depth::Mono::da3mv(&a.models.join("da3/DA3-LARGE"), k) } else { depth::Mono::da3mv_async(&a.models.join("da3/DA3-LARGE"), k) }.unwrap_or_else(|e| panic!("da3mv: {e}")))
        }
        "da3file" => {
            // 재생 검증용: 미리 계산한 DA3 Metric-L(손목 사진 7,196 장), FK 평면 × 비^0.27
            let f = std::env::var("PAM_DA3FILE").unwrap_or_else(|_| "~/skillarm/vla/data/osd_real/teach/da3.dl".into());
            let mut mo = depth::Mono::file(&home(&f)).unwrap_or_else(|e| panic!("{e}"));
            mo.gamma = a.depth_gamma;
            Some(mo)
        }
        m => panic!("--depth {m}: plane | da3mv | da3file"),
    };
    let eq = embedq::Worker::start(sh.emb.clone(), sh.dino.clone(), sh.vocab.clone());
    pipe::Perception {
        seg, pose_ok: true, frame_synced: true, was_moving: false, key_every: 1.0 / a.seg_hz.max(0.1), seg_sync: !a.live && !a.realtime, eq, depth: Box::new(kin::DeskPlane { desk_z: kin::DESK_Z }), mono, depth_ms: 0.0, plane_h: 0.006,
        pmap: Default::default(), obj_pts: Default::default(), obj_dirty: Default::default(), pmap_ms: 0.0, cur_path: None, gate: Value::Null, live: Default::default(), names: sh.vocab.names.iter().cloned().collect(), det_labels: vec![], mq: sh.sam3d.clone().map(meshq::Worker::start), meshes: Default::default(), mesh_dirty: Default::default(), keys: Default::default(), mvs_ms: 0.0, mvs_pts: 0,
    }
}

fn load_models(a: &Args) -> (pipe::Perception, Option<Arc<vision::text::TextEnc>>, Vec<(String, Arc<Vec<f32>>)>) {
    let sh = load_shared(a);
    (perception(a, &sh), sh.text.clone(), sh.qv.clone())
}

/// 물리 계획 한 번(/api/twin/plan · 에이전트 twin hook 이 함께 씀): 장면 = 책상 위 굳은 물체 상자, 후보 = 기억 grasps3 상위 3,
/// to = 놓을 자리(x, y[, z], 없으면 제자리)
fn twin_plan(app: &Arc<Mutex<App>>, id: u32, to: &[f64]) -> Value {
    twin_req(app, id, to, None, None)
}
/// 밀기 계획(pp_push): 닫은 집게 끝 start → goal(로봇 기준), 장면은 twin_plan 과 같음
fn twin_push(app: &Arc<Mutex<App>>, id: u32, start: [f64; 3], goal: [f64; 3]) -> Value {
    twin_req(app, id, &[], Some((start, goal)), None)
}
/// `pts`: 시험용 점 지도(있으면 실제 지도 대신, 점 지도 장애물 켬)
fn twin_req(app: &Arc<Mutex<App>>, id: u32, to: &[f64], push: Option<([f64; 3], [f64; 3])>, pts: Option<Vec<[f32; 3]>>) -> Value {
    let Some(tw) = twin::TWIN.get() else { return json!({"error": "planner not started"}) };
    let (tx, rx) = std::sync::mpsc::channel();
    {
        // 기억 잠금은 기다리지 않음(1 s 까지 다시 해 봄): 부르는 쪽(에이전트)이 이미 기억을 빌린 채 부르면 같은 스레드에서 영원히 막히므로
        let t0 = Instant::now();
        let g = loop {
            match app.try_lock() {
                Ok(g) => break g,
                Err(_) if t0.elapsed() < Duration::from_secs(1) => std::thread::sleep(Duration::from_millis(5)),
                Err(_) => return json!({"error": "memory busy (planner not run); call twin_plan outside the memory lock", "candidates": []}),
            }
        };
        // 장면: 책상 위 굳은 물체 + 두 번 넘게 본 잠정 물체(놓는 자리 충돌 검사에 작은 이웃도 들어가게)
        let objs: Vec<&memory::Object> = g.mem.objects.iter().filter(|o| (o.confirmed || o.n_obs >= 2) && !matches!(o.state, memory::State::Moved | memory::State::Held)).collect();
        let Some(target) = objs.iter().position(|o| o.id == id) else { return json!({"error": "no such confirmed object on the desk"}) };
        let o = objs[target];
        let place = [to.first().copied().unwrap_or(o.pos[0]), to.get(1).copied().unwrap_or(o.pos[1]), to.get(2).copied().unwrap_or(o.pos[2])];
        let objects = objs.iter().map(|o| (format!("O{}", o.id), [o.size[0] / 2.0, o.size[1] / 2.0, o.size[2].max(0.004) / 2.0], o.pos, o.yaw)).collect();
        let q = g.last.as_ref().map(|l| kin::rec_to_rad(&l.state));
        tw.request(twin::Req { objects, target, cands: o.grasps3.iter().take(3).cloned().collect(), place, q, points_on: pts.is_some() || std::env::var("PAM_TWIN_PMAP").is_ok_and(|v| v == "1"),
            points: {
                // 지금 팔이 차지한 자리의 점은 장애물이 아님(쉬는 자세 집게 · 받침이 지도에 찍힘 → 시작 자세부터 '점 지도 충돌'):
                // 지금 집게 기준점 둘레 6 cm(수평), 그 높이 + 3 cm 아래 점은 뺌
                let raw = pts.map(Arc::new).unwrap_or_else(|| g.plan_pts.clone());
                match q {
                    Some(qq) => {
                        let tcp = g.mem.robot.tcp(&qq).p;
                        Arc::new(raw.iter().filter(|p| ((p[0] as f64 - tcp[0]).hypot(p[1] as f64 - tcp[1]) > 0.06) || (p[2] as f64) > tcp[2] + 0.03).copied().collect())
                    }
                    None => raw,
                }
            },
            push, reply: tx });
    }
    // 2 s 안에 답이 없으면 오류(계획기가 멈췄으면 다음 요청 때 새 계획기로 바뀜)
    rx.recv_timeout(Duration::from_secs(2)).unwrap_or_else(|_| json!({"error": "planner timeout (2 s)", "candidates": []}))
}

/// 찾기(survey) 보기 자세 격자: 손 닿는 책상(로봇에서 0.10–0.42 m, x 0.12–0.42, y ±0.30)을 겨냥 점 격자로 덮음.
/// 간격 = 가운데(0.26, 0) 보기 자세의 책상 위 시야 크기 × 0.7(겹침 30 %). 보기 자세는 kin::view_ik(카메라 아래 향함, 물체 위 16–24 cm),
/// 줄마다 방향을 바꿔(지그재그) 움직임을 줄임. 집게는 열어 둠(시야 가림 줄임)
fn survey_poses(robot: &kin::Robot) -> Vec<([f64; 2], [f64; 6])> {
    use kin::DepthSource;
    let intr = robot.intrinsics(640, 480);
    let dp = kin::DeskPlane { desk_z: kin::DESK_Z };
    let mut seed = [0.0, -0.1, 0.3, 1.2, 0.0];
    let foot = |q: &[f64; 5]| -> Option<(f64, f64)> {
        let cam = robot.camera(&[q[0], q[1], q[2], q[3], q[4], 0.0]);
        let c: Vec<[f64; 3]> = [(0.0, 0.0), (640.0, 0.0), (640.0, 480.0), (0.0, 480.0)].iter().filter_map(|&(u, v)| dp.point(&cam, &intr, u, v, 0.0)).collect();
        (c.len() == 4).then(|| {
            let ext = |k: usize| c.iter().map(|p| p[k]).fold(f64::MIN, f64::max) - c.iter().map(|p| p[k]).fold(f64::MAX, f64::min);
            (ext(0), ext(1))
        })
    };
    let Some(mid) = robot.view_ik([0.26, 0.0, kin::DESK_Z], &seed) else { return vec![] };
    let (fx, fy) = foot(&mid.joints).unwrap_or((0.15, 0.20));
    let (sx, sy) = ((0.7 * fx).clamp(0.04, 0.20), (0.7 * fy).clamp(0.04, 0.20));
    let mut out = vec![];
    let mut x = 0.12;
    let mut row = 0;
    while x <= 0.42 + 1e-9 {
        let n = (0.60 / sy).ceil() as i32;
        let mut ys: Vec<f64> = (0..=n).map(|k| -0.30 + 0.60 * k as f64 / n.max(1) as f64).collect();
        if row % 2 == 1 {
            ys.reverse();
        }
        for y in ys {
            let r = (x * x + y * y).sqrt();
            if !(0.10..=0.42).contains(&r) {
                continue;
            }
            if let Some(s) = robot.view_ik([x, y, kin::DESK_Z], &seed).filter(|s| s.pos_err_m <= 0.02 && s.ang_err_rad <= 0.2) {
                seed = s.joints;
                let t = kin::rad_to_ticks(&s.joints);
                out.push(([x, y], [t[0] as f64, t[1] as f64, t[2] as f64, t[3] as f64, t[4] as f64, 2280.0]));
            }
        }
        x += sx;
        row += 1;
    }
    out
}

/// 찾기 확인: 물체 id 가 시각 t 뒤에 다시 보였고 옮겨짐이 아님(이름 · 크기 · 개체 특징 확인을 거친 갱신) → found. 아니면 같은 이름의 새 후보가
/// t 뒤에 생겼으면 pending(사진 벡터 · 개체 특징 확인 대기)
fn found_since(app: &Arc<Mutex<App>>, id: u32, t: f64) -> Option<Value> {
    let g = (0..20).find_map(|_| app.try_lock().ok().or_else(|| { std::thread::sleep(Duration::from_millis(5)); None }))?;
    let o = g.mem.objects.iter().find(|o| o.id == id)?;
    // 마지막 키 사진의 기억 게이트(검출 · 남김 · 짝 · 새 물체): 찾기 기록의 자세별 검출 수
    let gate = g.gate["last_key"].clone();
    if o.state != memory::State::Moved && o.last_seen >= t {
        return Some(json!({"found": true, "id": id, "name": o.name, "pos": o.pos, "state": format!("{:?}", o.state).to_lowercase(), "last_seen": o.last_seen, "gate": gate}));
    }
    let cands: Vec<Value> = g
        .mem
        .objects
        .iter()
        .filter(|c| c.id != id && c.first_seen >= t - 1.0 && c.name_p >= 0.5 && memory::query::same_word(&c.name, &o.name))
        .map(|c| json!({"id": c.id, "pos": c.pos, "n_obs": c.n_obs}))
        .collect();
    Some(json!({"found": false, "pending": !cands.is_empty(), "candidates": cands, "gate": gate}))
}

/// 에이전트 세계(agent::world::Host): 기억 · 글 인코더 · 이름 표 · 집게 기준 잡기 · 로봇 모델을 PAM 의 것으로
fn agent_for(app: &Arc<Mutex<App>>, text: Option<Arc<vision::text::TextEnc>>, qv: &[(String, Arc<Vec<f32>>)], dir: &Path) -> Option<Arc<agent::Agent>> {
    let (a1, a2) = (app.clone(), app.clone());
    let robot = app.lock().unwrap().mem.robot.clone();
    let host = agent::world::Host {
        // 기억은 사본으로 빌려 줌: 에이전트 안에서 다시 기억을 빌리거나(겹친 with_mem) 다른 훅 · 모델을 기다리는 동안 실시간 고리 · 질의가
        // 기억 잠금에 막히던 것(교착)을 없앰. 사본은 물체 수십 개라 1 ms 안
        mem: Box::new(move |f: &mut dyn FnMut(&Memory, f64)| {
            let (snap, t) = {
                let g = a1.lock().unwrap();
                (g.mem.snapshot(), g.last.as_ref().map(|l| l.t).unwrap_or_else(source::now))
            };
            f(&snap, t)
        }),
        text,
        qv: qv.to_vec(),
        // 에이전트가 기억을 빌린 채(with_mem 안에서) 부르는 일이 있어 잠금을 기다리지 않음(같은 스레드면 영원히 막힘) — 못 잡으면 없음으로
        grasp: Box::new(move |id: u32| {
            let g = a2.try_lock().ok()?;
            g.grasp.iter().find(|r| r.id == id).map(|r| serde_json::to_value(r).unwrap_or(Value::Null))
        }),
        dir: dir.to_path_buf(),
        robot,
    };
    agent::Agent::new(&home("~/pam/agent"), &home("~/pam/vocab"), Arc::new(host)).map_err(|e| eprintln!("agent: {e} (채팅 없이)")).ok().map(Arc::new)
}

fn save(app: &mut App, t: f64) {
    let t0 = Instant::now();
    let dir = app.dir.clone();
    let wrote_mem = app.mem.dirty;
    match memory::store::save(&mut app.mem, &dir, t) {
        Ok(n) if n > 0 => {
            app.stats.saves += 1;
            app.stats.save_ms = t0.elapsed().as_secs_f64() * 1e3;
        }
        Ok(_) => {}
        Err(e) => eprintln!("save {}: {e}", dir.display()),
    }
    for (id, b) in app.crops.drain(..) {
        let _ = std::fs::create_dir_all(dir.join("crops"));
        let p = dir.join(format!("crops/O{id}.jpg"));
        let tmp = p.with_extension("jpg.tmp");
        if std::fs::write(&tmp, &b).is_ok() {
            let _ = std::fs::rename(&tmp, &p);
        }
    }
    if wrote_mem || app.objects_cache.is_null() {
        app.objects_cache = memory::store::objects_json(&app.mem, t);
        app.cache_t = t;
        let cam = app.last.as_ref().map(|l| l.cam);
        let tcp = app.arm_hist.back().map(|h| h.1);
        if let Err(e) = viewer::write(&app.mem, &dir, t, cam.as_ref(), tcp, &app.pts) {
            eprintln!("viewer files: {e}");
        }
    }
}

/// 실행 설정 파일(PAM_ENV_FILE, 기본 ~/pam/data/serve.env): `KEY=값` 줄을 시작 때 환경으로(값이 비면 지움).
/// 감시자(tools/serve.sh)를 다시 띄우지 않고 서버만 재시작해 설정을 바꿀 수 있게(감시자가 가진 우선순위 권한을 잃지 않음)
fn load_env_file() {
    let p = std::env::var("PAM_ENV_FILE").map(PathBuf::from).unwrap_or_else(|_| home("~/pam/data/serve.env"));
    let Ok(t) = std::fs::read_to_string(&p) else { return };
    for l in t.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        if let Some((k, v)) = l.split_once('=') {
            let (k, v) = (k.trim(), v.trim());
            // SAFETY: 시작 때 스레드를 띄우기 전에만 부름
            unsafe {
                if v.is_empty() {
                    std::env::remove_var(k)
                } else {
                    std::env::set_var(k, v)
                }
            }
        }
    }
    eprintln!("env file {}", p.display());
}

fn main() {
    let mut it = std::env::args().skip(1);
    let cmd = it.next().unwrap_or_else(|| "run".into());
    match cmd.as_str() {
        "run" => {
            load_env_file();
            // 뷰어 페이지를 저장소 파일에서(고치면 서버 재시작 없이 반영)
            if std::env::var_os("SGVIEW_ASSETS").is_none() {
                // SAFETY: 스레드를 띄우기 전
                unsafe { std::env::set_var("SGVIEW_ASSETS", home("~/pam/viewer/sgview/assets")) };
            }
            // 감시자: 장치 문맥이 망가지면(sticky CUDA 오류) 종료 코드 75 로 끝냄 → tools/serve.sh 가 다시 띄움
            std::thread::Builder::new()
                .name("cuda-watch".into())
                .spawn(|| loop {
                    std::thread::sleep(Duration::from_secs(2));
                    if !pam_infer::device_ok() {
                        eprintln!("CUDA 문맥이 망가짐(sticky 오류): 끝내고 다시 띄움");
                        std::process::exit(75);
                    }
                })
                .unwrap();
            // 물리 잡기 계획기(pam-physics libpamplan.so): 프로세스에 하나
            let _ = twin::TWIN.set(twin::Twin::start(
                std::env::var("PAM_PLAN_LIB").unwrap_or_else(|_| home("~/pam/target/physics/libpamplan.so").to_string_lossy().into_owned()),
                home("~/skillarm/models/so101/real_desk.xml").to_string_lossy().into_owned(),
            ));
            // 한 프로세스가 여러 입력 · 서버를(모델 한 벌): pam run <입력 A 인자> --and <입력 B 인자> ...
            let all: Vec<String> = it.collect();
            let specs: Vec<Args> = all.split(|x| x == "--and").map(|p| parse(p.iter().cloned())).collect();
            let sh = load_shared(&specs[0]);
            let mut hs = vec![];
            let n = specs.len();
            for (k, a) in specs.into_iter().enumerate() {
                let sh = sh.clone();
                if k + 1 == n {
                    run(a, sh);
                } else {
                    hs.push(std::thread::Builder::new().name(format!("run{k}")).spawn(move || run(a, sh)).unwrap());
                }
            }
            for h in hs {
                let _ = h.join();
            }
        }
        "query" => {
            let rest: Vec<String> = it.collect();
            let q = rest.last().cloned().expect("query text");
            let a = parse(rest[..rest.len() - 1].iter().cloned());
            let robot = load_robot();
            let mut mem = Memory::new(robot, Params::default());
            memory::store::load(&mut mem, &a.mem).unwrap();
            let text = vision::text::TextEnc::load(&a.models.join("pe-core-l14-336"), 4).unwrap();
            text.load_aliases(&[a.vocab.with_extension("txt"), a.vocab.with_file_name("ko_en.txt")]);
            memory::query::load_synonyms(&a.vocab.with_file_name("synonyms.txt"));
        memory::query::load_sizes(&a.vocab.with_file_name("sizes.txt"));
            let vocab = vision::text::Vocab::read(&a.vocab).unwrap();
            let qv: Vec<(String, Arc<Vec<f32>>)> = vocab.names.iter().cloned().zip(vocab.vecs.iter().cloned()).collect();
            let enc = |s: &str| text.encode(s).ok();
            let r = memory::query::query(&mem, &q, source::now(), &enc, &qv, 3, 0.2, false);
            println!("{}", serde_json::to_string_pretty(&r).unwrap());
        }
        "encode-vocab" => {
            let list = home(&it.next().expect("list"));
            let out = home(&it.next().expect("out"));
            let text = vision::text::TextEnc::load(&home("~/pam/models/pe-core-l14-336"), 8).unwrap();
            let n = vision::text::Vocab::encode_file(&text, &list, &out).unwrap();
            println!("{n} names → {}", out.display());
        }
        "tokens" => {
            // 확인용: PE 토큰 id
            let t = vision::text::TextEnc::load(&home("~/pam/models/pe-core-l14-336"), 1).unwrap();
            for q in it {
                println!("{q}: {:?}", t.tokenize(&q).unwrap());
            }
        }
        "view" => {
            // 모델 없이 기억 폴더만 뷰어로(지도 확인 · 캡처용): pam view <기억 폴더> <주소:포트>
            let dir = home(&it.next().expect("기억 폴더"));
            let s = it.next().expect("주소:포트");
            let (bind, port) = s.rsplit_once(':').expect("주소:포트");
            // /api/arm?ticks=t0,…,t5: 그 자세의 몸체(뷰어가 팔을 그림, 크기 확인용)
            let robot = load_robot();
            let extra = srv::extra(Arc::new(move |req: &srv::Request| {
                if req.path != "/api/arm" {
                    return srv::Response::not_found();
                }
                let t: Vec<f64> = req.arg("ticks").map(|t| t.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or_else(|| vec![2047.0; 6]);
                if t.len() != 6 {
                    return srv::Response::not_found();
                }
                let q = kin::ticks_to_rad(&t);
                let links: Vec<Value> = robot.body_poses(&q).into_iter().map(|(n, p, r)| json!({"name": n, "p": p, "q": r})).collect();
                srv::Response::json(&json!({"links": links, "status": "view", "joints": {}}))
            }));
            sgview::serve_with(sgview::Config { dir: Some(dir.to_string_lossy().into_owned()), port: port.parse().unwrap(), bind: bind.to_string() }, Some(extra));
        }
        "shmcheck" => {
            // 확인용: skillarm 공유 메모리에서 관절 · 사진이 들어오는지(1 초)
            match source::start_live_shm() {
                None => println!("skillarm 공유 메모리 없음 또는 멈춤"),
                Some(l) => {
                    std::thread::sleep(Duration::from_secs(1));
                    let n = l.states.lock().unwrap().len();
                    let s = l.state_at(source::now() - 0.05);
                    let f = l.frame.lock().unwrap().clone();
                    println!("states {n} (1 s), state now {s:?}, frame {:?} bytes, age {:.0} ms, fps {:.1}", f.as_ref().map(|x| x.1.len()), f.as_ref().map(|x| (source::now() - x.0) * 1e3).unwrap_or(-1.0), *l.frame_fps.lock().unwrap());
                }
            }
        }
        "segtest" => {
            // 확인용: 사진 여러 장에 SAM 3(지금 프롬프트 · 문턱)을 돌려 검출 목록: pam segtest <사진...> [--thr 0.4]
            let files: Vec<String> = it.collect();
            let thr: f32 = std::env::var("PAM_SEGTEST_THR").ok().and_then(|x| x.parse().ok()).unwrap_or(0.4);
            let mut s = vision::sam3::Sam3::new(&home("~/pam/models/sam3"), &home("~/pam/vocab/sam3_prompts.txt"), thr).unwrap_or_else(|e| panic!("{e}"));
            for f in files {
                let Ok(j) = std::fs::read(&f) else { continue };
                let Ok((rgb, w, h)) = pipe::decode(&j) else { continue };
                let mean: f64 = rgb.iter().map(|&x| x as f64).sum::<f64>() / rgb.len() as f64;
                let d = s.run(&rgb, w, h).unwrap_or_default();
                let names: Vec<String> = d.iter().map(|(x, p)| format!("{}:{:.2}@({},{})", s.prompts[*p], x.score, (x.x0 + x.x1) / 2, (x.y0 + x.y1) / 2)).collect();
                println!("{} mean {:.0}: {:?}", Path::new(&f).file_name().unwrap().to_string_lossy(), mean, names);
            }
        }
        "trials" => {
            // 실팔 시도 실패 분류표 다시 만들기: data/real_trials/*/trial.json → docs/results/real_failures.md
            let n = arm::update_failures(&home("~/pam/data/real_trials"), &home("~/pam/docs/results/real_failures.md")).unwrap_or(0);
            println!("{n} trials → docs/results/real_failures.md");
        }
        "e2e" => {
            let rest: Vec<String> = it.collect();
            e2e::main(&rest);
        }
        "mapeval" => {
            let rest: Vec<String> = it.collect();
            mapeval::main(&rest);
        }
        "lagscan" => {
            let rest: Vec<String> = it.collect();
            let dir = home(&rest[0]);
            let a = parse(rest[1..].iter().cloned());
            let (mut per, _, _) = load_models(&a);
            eval::lagscan(&mut per, &dir, &load_robot());
        }
        "robot-assets" => {
            // sgview 로봇 모델(robot.json + GLB)을 MJCF 에서: pam robot-assets viewer/sgview/assets/robot
            let out = home(&it.next().expect("out dir"));
            let robot = load_robot();
            let n = robot.export_viewer_assets(&home("~/skillarm/models/so101/assets"), &out).unwrap();
            println!("{n} meshes → {}", out.display());
        }
        "selfmask" => {
            // 확인용: 사진 위에 자기 마스크를 빨갛게 겹쳐 png 로
            let (jpg, grip, out) = (home(&it.next().unwrap()), it.next().unwrap().parse::<f64>().unwrap(), home(&it.next().unwrap()));
            let robot = load_robot();
            let ex = pipe::Excl::new(&robot, &home("~/skillarm/models/so101/assets"));
            let (mut rgb, w, h) = pipe::decode(&std::fs::read(jpg).unwrap()).unwrap();
            let intr = robot.intrinsics(w, h);
            let e = ex.now(&robot, -0.17453 + 1.91986 * grip, &intr);
            for y in 0..h {
                for x in 0..w {
                    let o = (y * w + x) * 3;
                    if e.contains(x as f64, y as f64) {
                        rgb[o] = 255;
                    } else if e.near(x, y) {
                        rgb[o + 2] = 255;
                    }
                }
            }
            image::save_buffer(&out, &rgb, w as u32, h as u32, image::ExtendedColorType::Rgb8).unwrap();
        }
        _ => panic!("명령: run | query | encode-vocab | lagscan | selfmask"),
    }
}

fn run(a: Args, sh: Arc<Shared>) {
    let robot = load_robot();
    let mut per = perception(&a, &sh);
    let (text, qv) = (sh.text.clone(), sh.qv.clone());
    let mut mem = Memory::new(robot, Params::default());
    std::fs::create_dir_all(&a.mem).unwrap();
    let np = per.pmap.load_ply(&a.mem.join("scene_points.ply"));
    per.pmap.changed = np > 0;
    let n = memory::store::load(&mut mem, &a.mem).unwrap_or_else(|e| panic!("{e}"));
    eprintln!("memory {}: 물체 {n} 개를 읽음, 다음 번호 {}", a.mem.display(), mem.next_id);
    let have: HashSet<u32> = mem.objects.iter().map(|o| o.id).filter(|id| a.mem.join(format!("crops/O{id}.jpg")).exists()).collect();
    let app = Arc::new(Mutex::new(App { mem, grasp: vec![], grasp_t: 0.0, dir: a.mem.clone(), objects_cache: Value::Null, cache_t: 0.0, last: None, stats: Stats::default(), crops: vec![], arm_hist: Default::default(), skill: None, view_sig: 0, pts: Default::default(), pts_written: None, scene_written: None, gate: Value::Null, plan_pts: Default::default() }));
    if np > 0 {
        {
        let mut g = app.lock().unwrap();
        let hulls = obj_hulls(&g.mem);
        g.plan_pts = Arc::new(per.pmap.plan_points(&hulls));
    }
    }
    {
        let mut g = app.lock().unwrap();
        let t = source::now();
        save(&mut g, t);
    }
    // 실시간 입력: skillarm 공유 메모리(/dev/shm/skillarm_state · skillarm_frames)가 살아 있으면 그것, 아니면 7755 · 7756 소켓(읽기만)
    let live = if a.live {
        match (a.servo.as_str(), source::start_live_shm()) {
            ("tcp", _) | (_, None) => {
                eprintln!("live: 소켓 {} · {}", a.servo, a.camera);
                Some(source::start_live(if a.servo == "tcp" { "127.0.0.1:7755".into() } else { a.servo.clone() }, a.camera.clone()))
            }
            (_, Some(l)) => {
                eprintln!("live: skillarm 공유 메모리");
                Some(l)
            }
        }
    } else {
        None
    };
    if let Some(s) = &a.serve {
        // 원본 sgview 서버: 기억 폴더의 view.json(pam 이 원본 형식으로 씀)을 3D 로 보이고 글 검색, + 더한 끝점(질의 · 손목 카메라 · 팔)
        let (bind, port) = s.rsplit_once(':').expect("--serve 주소:포트");
        // 실물 팔 실행(arm.rs): --arm-exec(또는 data/serve.env PAM_ARM_EXEC=1)이고 실시간 입력일 때만 감시자를 띄움(agent [execute] enabled 는 실행 때마다 확인)
        if (a.arm_exec || std::env::var("PAM_ARM_EXEC").is_ok_and(|v| v == "1")) && a.live {
            arm::set_arm_exec(true);
            let (l2, ap2, ap3) = (live.clone(), app.clone(), app.clone());
            arm::start_watcher(
                a.mem.join("intents.jsonl"),
                if a.servo == "tcp" || a.servo.is_empty() { "127.0.0.1:7755".into() } else { a.servo.clone() },
                Box::new(move || {
                    if let Some(t) = l2.as_ref().and_then(|l| l.state_at(source::now())) {
                        let mut o = [0.0; 6];
                        o.copy_from_slice(&t[..6]);
                        return o;
                    }
                    let s = ap2.lock().unwrap().last.as_ref().map(|l| l.state).unwrap_or([0.0, -1.79, 1.67, 1.14, 0.0, 0.0]);
                    arm::rad_to_ticks(&kin::rec_to_rad(&s))
                }),
                Box::new(move |i: u32, to: Option<[f64; 2]>| twin_plan(&ap3, i, &to.map(|p| p.to_vec()).unwrap_or_default())),
                {
                    let ap = app.clone();
                    Box::new(move |i: u32, s: [f64; 3], g: [f64; 3]| twin_push(&ap, i, s, g))
                },
                {
                    let rb = app.lock().unwrap().mem.robot.clone();
                    Box::new(move || survey_poses(&rb))
                },
                {
                    let ap = app.clone();
                    Box::new(move |i: u32, t: f64| found_since(&ap, i, t))
                },
                {
                    let l3 = live.clone();
                    Box::new(move || l3.as_ref().and_then(|l| l.frame.lock().unwrap().as_ref().map(|f| f.1.to_vec())))
                },
                {
                    let rb = app.lock().unwrap().mem.robot.clone();
                    Box::new(move |t: &[f64; 6]| -> Value {
                        let q = kin::ticks_to_rad(t);
                        let tp = rb.tcp(&q);
                        let ax = [tp.r[0][2], tp.r[1][2], tp.r[2][2]];
                        let open = 0.012 + 0.078 * kin::grip_norm_from_ticks(t[5]);
                        json!({"tcp": tp.p, "jaw_axis": ax, "jaw_mid": [tp.p[0] + ax[0] * open / 2.0, tp.p[1] + ax[1] * open / 2.0, tp.p[2] + ax[2] * open / 2.0]})
                    })
                },
                {
                    let ap4 = app.clone();
                    Box::new(move |i: u32| {
                        // 기억 속 자리(잠금이 바쁘면 50 ms 까지 다시)
                        for _ in 0..10 {
                            if let Ok(g) = ap4.try_lock() {
                                return g.mem.objects.iter().find(|o| o.id == i).map(|o| o.pos);
                            }
                            std::thread::sleep(Duration::from_millis(5));
                        }
                        None
                    })
                },
                {
                    let ap5 = app.clone();
                    Box::new(move |i: u32| {
                        for _ in 0..10 {
                            if let Ok(g) = ap5.try_lock() {
                                return g.mem.objects.iter().find(|o| o.id == i).map(|o| source::now() - o.last_seen);
                            }
                            std::thread::sleep(Duration::from_millis(5));
                        }
                        None
                    })
                },
                {
                    let rb = app.lock().unwrap().mem.robot.clone();
                    Box::new(move |p: [f64; 3], ax: [f64; 3], seed: [f64; 5]| rb.tcp_ik(p, ax, &seed).map(|r| r.0))
                },
                {
                    let ap6 = app.clone();
                    Box::new(move |i: u32| {
                        for _ in 0..10 {
                            if let Ok(g) = ap6.try_lock() {
                                return g.mem.objects.iter().find(|o| o.id == i).map(|o| (o.size, o.yaw));
                            }
                            std::thread::sleep(Duration::from_millis(5));
                        }
                        None
                    })
                },
            );
            eprintln!("arm: 실행 감시 켬(agent [execute] enabled = {})", arm::enabled());
        }
        let pam_extra = srv::extra(server_handler(app.clone(), live.clone(), text.clone(), qv.clone(), a.lag, sh.sam3.clone()));
        // LLM 에이전트(agent 크레이트): 채팅 끝점(/api/chat …)을 먼저, 나머지는 PAM 끝점으로. 기억은 짧게 빌려 줌
        // 에이전트 '닮은 물체 가리기': 지금(가장 새 키 사진) 보이는 같은 이름 검출(자리 · 크기 · 이어 붙은 기억 번호). 실시간 입력의 것만 건다
        if a.live {
            let ah = app.clone();
            agent::world::set_live_hook(Box::new(move |name: &str| {
                let n = name.trim().to_lowercase();
                let g = ah.lock().unwrap();
                let Some(l) = g.last.as_ref() else { return vec![] };
                l.dets
                    .iter()
                    .filter(|d| d.kept)
                    .filter_map(|d| {
                        let o = d.id.and_then(|id| g.mem.objects.iter().find(|o| o.id == id));
                        let dn = o.map(|o| o.display_name().to_lowercase()).or_else(|| d.label.clone())?;
                        memory::query::same_word(&dn, &n).then(|| {
                            json!({"pos_m": d.ctr, "size_m": d.size, "dino_cos": Value::Null, "mem_id": d.id, "name": dn, "t": l.t})
                        })
                    })
                    .collect()
            }));
        }
        // 에이전트 집기 · 옮기기 계획: /api/twin/plan 과 같은 계산 · 같은 JSON(실시간 입력의 기억으로)
        if a.live {
            let at = app.clone();
            agent::world::set_twin_hook(Box::new(move |id: u32, to: Option<[f64; 2]>| twin_plan(&at, id, &to.map(|p| p.to_vec()).unwrap_or_default())));
        }
        // 에이전트가 마지막 실팔 결과(결과 코드)를 봄
        agent::world::set_exec_hook(Box::new(arm::last));
        let extra = match agent_for(&app, text.clone(), &qv, &a.mem) {
            Some(ag) => agent::http::extra(ag, Some(pam_extra)),
            None => pam_extra,
        };
        let c = sgview::Config {
            dir: Some(a.mem.to_string_lossy().into_owned()),
            port: port.parse().unwrap(),
            bind: bind.to_string(),
        };
        std::thread::Builder::new().name("sgview".into()).spawn(move || sgview::serve_with(c, Some(extra))).unwrap();
    }
    let excl = {
        let g = app.lock().unwrap();
        pipe::Excl::new(&g.mem.robot, &home("~/skillarm/models/so101/assets"))
    };
    let mut have_crop = have;
    let mut ev = a.eval.as_ref().map(|_| eval::Eval::default());
    let mut gev = a.eval.as_ref().map(|_| grasp::GraspEval::default());
    if let (Some(_), Some(t)) = (&a.eval, &text) {
        let _ = eval::TR.set(t.clone());
    }
    // 집게 기준 잡기 공유 메모리(실시간 입력일 때만, skillarm rt 처럼 제로카피 구독)
    let mut gshm = if a.live {
        let s = grasp::Shm::open("/pam_grasp");
        if s.is_none() {
            eprintln!("공유 메모리 /dev/shm/pam_grasp 를 열지 못함");
        }
        s
    } else {
        None
    };
    let enc_fn = |s: &str| text.as_ref().and_then(|t| t.encode(s).ok());
    let mut last_save = Instant::now();
    if !a.replay.is_empty() {
        let mut items = vec![];
        for r in &a.replay {
            items.extend(source::load(r, a.lag).unwrap_or_else(|e| panic!("{e}")));
        }
        if let Some((x, y)) = a.eps {
            items.retain(|i| i.gt.is_none_or(|g| g.0 >= x && g.0 <= y));
        }
        items.sort_by(|x, y| x.t.total_cmp(&y.t));
        // --repeat N(시연): 같은 기록을 N 번 이어 붙임(다음 판은 시각을 그만큼 뒤로)
        if a.repeat > 1 && !items.is_empty() {
            let span = items.last().unwrap().t - items[0].t + 5.0;
            let one = items.clone();
            for r in 1..a.repeat {
                items.extend(one.iter().map(|i| source::Item { t: i.t + span * r as f64, ..i.clone() }));
            }
        }
        eprintln!("replay: 장면 {} 개", items.len());
        let t_wall = Instant::now();
        let t_first = items.first().map(|i| i.t).unwrap_or(0.0);
        // --realtime(시연): 기록 시각을 지금으로 옮겨 실시간처럼
        let a = Args { time_offset: if a.realtime && a.time_offset == 0.0 { source::now() - t_first } else { a.time_offset }, ..a };
        for (k, it) in items.iter().enumerate().take(a.max_frames) {
            // --realtime: 기록 시각대로(실시간처럼) 흘려 넣음. 쉬는 틈(에피소드 사이)이 5 초 넘으면 5 초로 줄임
            if a.realtime {
                let gap_cut: f64 = items[..=k].windows(2).map(|w| (w[1].t - w[0].t - 5.0).max(0.0)).sum();
                let due = it.t - t_first - gap_cut;
                let el = t_wall.elapsed().as_secs_f64();
                if due > el {
                    std::thread::sleep(Duration::from_secs_f64(due - el));
                }
            }
            if k % a.every != 0 && it.gt.is_none_or(|g| g.3 > 1) {
                continue;
            }
            let t = it.t + a.time_offset;
            let jpg = Arc::new(std::fs::read(&it.jpg).unwrap());
            if let Some(e) = ev.as_mut() {
                let g = app.lock().unwrap();
                e.before_frame(it, &g.mem, t, &enc_fn, &qv);
            }
            let moving = it.speed > a.speed_gate;
            per.cur_path = Some(it.jpg.clone());
            let mut g = app.lock().unwrap();
            let app_ref = &mut *g;
            let out = per.process_gated(&mut app_ref.mem, &jpg, &it.state, t, &excl, &mut have_crop, &mut app_ref.crops, moving);
            app_ref.grasp = grasp::relative(&app_ref.mem, &per.live, &it.state, t);
            app_ref.grasp_t = t;
            if let Some(e) = gev.as_mut() {
                e.frame(it, t, &app_ref.mem, &app_ref.grasp);
            }
            match out {
                Ok(o) => {
                    let tm = o.timing.total_ms;
                    app_ref.stats.frames += 1;
                    app_ref.stats.total_ms.push_back(tm);
                    app_ref.stats.proc_times.push_back(t_wall.elapsed().as_secs_f64());
                    while app_ref.stats.total_ms.len() > 300 {
                        app_ref.stats.total_ms.pop_front();
                        app_ref.stats.proc_times.pop_front();
                    }
                    if let Some(e) = ev.as_mut() {
                        e.after_frame(it, &app_ref.mem, &o, t);
                    }
                    app_ref.last = Some(Last { t, jpg, state: it.state, cam: o.cam, intr: o.intr, dets: o.dets, timing: o.timing, skipped: o.skipped, moving });
                    write_points(&mut per, app_ref);
                    after_frame(app_ref, t);
                }
                Err(e) => eprintln!("{}: {e}", it.jpg.display()),
            }
            if app_ref.stats.frames % 15 == 0 {
                app_ref.mem.merge_pass(t);
            }
            if last_save.elapsed() > Duration::from_secs(2) {
                save(app_ref, t);
                last_save = Instant::now();
            }
            if k % 200 == 0 {
                eprintln!("[{k}/{}] {} 물체 {} (굳음 {}) {}", items.len(), it.src, app_ref.mem.objects.len(), app_ref.mem.objects.iter().filter(|o| o.confirmed).count(), app_ref.stats.json());
            }
        }
        let mut g = app.lock().unwrap();
        let t_m = items.last().map(|i| i.t + a.time_offset).unwrap_or(0.0);
        g.mem.merge_pass(t_m);
        let t_end = items.last().map(|i| i.t + a.time_offset).unwrap_or(0.0);
        save(&mut g, t_end);
        if let (Some(e), Some(p)) = (ev.as_mut(), &a.eval) {
            e.finish(&g.mem, t_end, &enc_fn, &qv);
            // 합치기 기록: "O<b> 를 O<a> 로 합침"
            for l in std::fs::read_to_string(g.dir.join("history.jsonl")).unwrap_or_default().lines() {
                if let Ok(v) = serde_json::from_str::<Value>(l) {
                    if let Some(n) = v["note"].as_str() {
                        if let Some((b, a)) = n.split_once(" 를 ") {
                            let num = |x: &str| x.trim().trim_start_matches('O').split(' ').next().and_then(|y| y.parse::<u32>().ok());
                            if let (Some(b), Some(a)) = (num(b), num(a)) {
                                e.alias.insert(b, a);
                            }
                        }
                    }
                }
            }
            let mut r = e.report();
            r["stats"] = g.stats.json();
            if let Some(ge) = gev.as_mut() {
                r["grasp_relative"] = ge.report(&g.mem);
            }
            std::fs::write(p, serde_json::to_vec_pretty(&r).unwrap()).unwrap();
            eprintln!("eval → {}", p.display());
        }
        eprintln!("done: {}", g.stats.json());
        drop(g);
        if a.hold && a.serve.is_some() {
            loop {
                std::thread::sleep(Duration::from_secs(3600));
            }
        }
        return;
    }
    // 실시간: 가장 새 사진만 처리(밀리면 건너뜀)
    let live = live.expect("--replay 또는 --live");
    let mut last_seq = 0u64;
    // 실시간 입력 녹화(PAM_RECORD_DIR=<폴더>): <폴더>/<시각>/ 에 실행 기록 형식으로
    let rec = std::env::var("PAM_RECORD_DIR").ok().and_then(|d| match source::Recorder::start(&home(&d)) {
        Ok(r) => {
            eprintln!("record → {}", r.dir.display());
            Some(r)
        }
        Err(e) => {
            eprintln!("record {d}: {e}");
            None
        }
    });
    loop {
        let f = live.frame.lock().unwrap().clone();
        let Some((tf, jpg, seq)) = f else {
            std::thread::sleep(Duration::from_millis(20));
            continue;
        };
        if seq == last_seq {
            std::thread::sleep(Duration::from_millis(5));
            continue;
        }
        // 사진에 보이는 팔 = 사진 도착 시각 − 지연의 관절값(보간)
        let ts = tf - a.lag;
        let Some(lagged) = live.state_at(ts) else {
            std::thread::sleep(Duration::from_millis(20));
            continue;
        };
        // PAM_POS_AT_FRAME=1: 카메라 서버가 사진 시각에 맞춘 관절 틱(pos_at_frame, 공유 메모리일 때)을 우선(지연 추정 0.23 s 대신)
        let ticks = match *live.frame_pos.lock().unwrap() {
            Some(p) if std::env::var("PAM_POS_AT_FRAME").is_ok_and(|s| s == "1") => p.to_vec(),
            _ => lagged,
        };
        let ticks_prev = live.state_at(ts - 0.1).unwrap_or(ticks.clone());
        let q = kin::ticks_to_rad(&ticks);
        let qp = kin::ticks_to_rad(&ticks_prev);
        let speed = (0..5).map(|k| (q[k] - qp[k]).abs()).fold(0.0, f64::max) / 0.1;
        let state = [q[0], q[1], q[2], q[3], q[4], kin::grip_norm_from_ticks(ticks[5])];
        let dropped = if last_seq > 0 { seq - last_seq - 1 } else { 0 };
        last_seq = seq;
        let moving = speed > a.speed_gate;
        // 사진 · 관절 시각 짝: 공유 메모리 pos_at_frame 이 있으면 참, 소켓(도착 시각 − 지연 추정)이면 거짓
        per.frame_synced = live.frame_pos.lock().unwrap().is_some();
        if let Some(r) = &rec {
            r.push(seq, tf, jpg.clone(), state, speed, ticks.clone(), *live.frame_pos.lock().unwrap());
        }
        let mut g = app.lock().unwrap();
        let app_ref = &mut *g;
        app_ref.stats.dropped += dropped;
        let res = per.process_gated(&mut app_ref.mem, &jpg, &state, tf, &excl, &mut have_crop, &mut app_ref.crops, moving);
        app_ref.gate = json!({"now": {"t": tf, "frame_synced": per.frame_synced, "moving": moving, "speed": speed, "pos_at_frame_used": std::env::var("PAM_POS_AT_FRAME").is_ok_and(|s| s == "1") && per.frame_synced}, "last_key": per.gate.clone()});
        app_ref.grasp = grasp::relative(&app_ref.mem, &per.live, &state, tf);
        app_ref.grasp_t = tf;
        if let Some(s) = gshm.as_mut() {
            s.publish(tf, &state, &app_ref.grasp);
        }
        match res {
            Ok(o) => {
                app_ref.stats.frames += 1;
                app_ref.stats.total_ms.push_back(o.timing.total_ms);
                app_ref.stats.latency_ms.push_back((source::now() - tf) * 1e3);
                app_ref.stats.proc_times.push_back(source::now());
                while app_ref.stats.total_ms.len() > 300 {
                    app_ref.stats.total_ms.pop_front();
                    app_ref.stats.proc_times.pop_front();
                }
                while app_ref.stats.latency_ms.len() > 300 {
                    app_ref.stats.latency_ms.pop_front();
                }
                app_ref.last = Some(Last { t: tf, jpg, state, cam: o.cam, intr: o.intr, dets: o.dets, timing: o.timing, skipped: o.skipped, moving });
                write_points(&mut per, app_ref);
                after_frame(app_ref, tf);
            }
            Err(e) => eprintln!("frame: {e}"),
        }
        if app_ref.stats.frames % 15 == 0 {
            app_ref.mem.merge_pass(tf);
        }
        if last_save.elapsed() > Duration::from_secs(2) {
            save(app_ref, source::now());
            last_save = Instant::now();
            if app_ref.stats.frames % 50 < 3 {
                eprintln!("live: {}", app_ref.stats.json());
            }
        }
    }
}

/// 점 지도 조각 · 물체 점 PLY 를 바뀐 것만, 0.2 초에 한 번까지(원자적 교체). 뷰어는 조각을 덧붙여 받음.
/// 다시 켤 때 읽을 전체 점 지도(scene_points.ply)는 10 초에 한 번
fn write_points(per: &mut pipe::Perception, app: &mut App) {
    if app.pts_written.is_some_and(|t| t.elapsed() < Duration::from_millis(200)) {
        return;
    }
    let dir = app.dir.clone();
    let _ = std::fs::create_dir_all(dir.join("objects"));
    let w = |p: &Path, b: &[u8]| {
        let tmp = p.with_extension("ply.tmp");
        std::fs::write(&tmp, b).and_then(|_| std::fs::rename(&tmp, p))
    };
    let t0 = Instant::now();
    match per.pmap.flush(&dir) {
        Ok(n) if n > 0 => {
            app.pts.scene = (per.pmap.run, per.pmap.chunks, per.pmap.len());
            app.pts.octree = Some(per.pmap.octree_json());
            app.pts.surface = Some(per.pmap.tsdf.json());
            app.pts.slam = per.mono.as_ref().and_then(|m| m.slam.as_ref()).map(|s| s.lock().unwrap().view_json());
            app.stats.map_ms = t0.elapsed().as_secs_f64() * 1e3;
            if let Some(l) = &app.last {
                // 사진 도착 → 지도 조각 파일까지(서버 쪽 지연)
                app.stats.map_latency_ms.push_back((source::now() - l.t).max(0.0) * 1e3);
                while app.stats.map_latency_ms.len() > 300 {
                    app.stats.map_latency_ms.pop_front();
                }
            }
        }
        Ok(_) => {}
        Err(e) => eprintln!("scene chunk: {e}"),
    }
    if app.scene_written.is_none_or(|t| t.elapsed() >= Duration::from_secs(10)) {
        // 계획기 장애물: 5 mm 높이 격자, 물체 발자국 안은 빼서(물체는 상자로 따로) 두 번 세지 않음
        let hulls = obj_hulls(&app.mem);
        app.plan_pts = Arc::new(per.pmap.plan_points(&hulls));
        if w(&dir.join("scene_points.ply"), &per.pmap.ply()).is_ok() {
            app.scene_written = Some(Instant::now());
        }
    }
    for id in per.obj_dirty.drain() {
        if let Some((op, _)) = per.obj_pts.get(&id) {
            let p = op.points();
            if w(&dir.join(format!("objects/O{id}_points.ply")), &common::img::ply(&p)).is_ok() {
                let e = app.pts.objs.entry(id).or_insert((0, 0));
                *e = (e.0 + 1, p.len());
            }
        }
    }
    // 물체 메쉬: 전체(면마다 measured) + 뷰어용 관측 면 · 추정 면(메쉬 틀, 미터)
    for id in per.mesh_dirty.drain() {
        let Some((v, f, m)) = per.meshes.get(&id) else { continue };
        let col = [200, 200, 200];
        let (vm, fm) = meshq::subset(v, f, |i| m[i] != 0);
        let (ve, fe) = meshq::subset(v, f, |i| m[i] == 0);
        let ok = w(&dir.join(format!("objects/O{id}_mesh.ply")), &meshq::ply(v, f, col, Some(m))).is_ok()
            && w(&dir.join(format!("objects/O{id}_mesh_m.ply")), &meshq::ply(&vm, &fm, col, None)).is_ok()
            && w(&dir.join(format!("objects/O{id}_mesh_e.ply")), &meshq::ply(&ve, &fe, col, None)).is_ok();
        if ok {
            *app.pts.meshes.entry(id).or_insert(0) += 1;
        }
    }
    app.pts_written = Some(Instant::now());
}

/// 장면마다: 팔 이력 + 뷰어 view.json(바뀐 것이 있을 때만, 원자적 교체 — sgview 가 보고 바뀐 몫을 밀어 줌)
fn after_frame(app: &mut App, t: f64) {
    let Some(l) = &app.last else { return };
    let q = kin::rec_to_rad(&l.state);
    let tcp = app.mem.robot.tcp(&q).p;
    app.arm_hist.push_back((t, tcp, l.state[5]));
    while app.arm_hist.len() > 60 {
        app.arm_hist.pop_front();
    }
    let cam = l.cam;
    let sig = viewer::signature(&app.mem, Some(tcp)) ^ app.pts.sig();
    if sig != app.view_sig {
        app.view_sig = sig;
        let dir = app.dir.clone();
        if let Err(e) = viewer::write(&app.mem, &dir, t, Some(&cam), Some(tcp), &app.pts) {
            eprintln!("viewer files: {e}");
        }
    }
}

/// 팔이 지금 하는 일(관절 속도 · 집게 · 쥠으로 추정): 정지 · 이동 중 · 내려가는 중 · 올라가는 중 · 집는 중 · 쥠 · 들어 올림
fn arm_status(hist: &[(f64, kin::V3, f64)], held: bool) -> (&'static str, f64, f64) {
    let Some(&(t1, p1, g1)) = hist.last() else { return ("모름", 0.0, 0.0) };
    let (t0, p0, g0) = hist.iter().rev().find(|h| t1 - h.0 >= 0.2).copied().unwrap_or((t1, p1, g1));
    let dt = (t1 - t0).max(1e-3);
    let v = kin::norm(kin::sub(p1, p0)) / dt;
    let vz = (p1[2] - p0[2]) / dt;
    let dg = (g1 - g0) / dt;
    let s = if held && vz > 0.02 {
        "들어 올림(쥠)"
    } else if held {
        "쥠"
    } else if dg < -0.3 {
        "집는 중"
    } else if v < 0.015 {
        "정지"
    } else if vz < -0.03 {
        "내려가는 중"
    } else if vz > 0.02 {
        "올라가는 중"
    } else {
        "이동 중"
    };
    (s, v, g1)
}

fn polygon_area(p: &[[f64; 2]]) -> f64 {
    let n = p.len();
    (0..n).map(|i| p[i][0] * p[(i + 1) % n][1] - p[(i + 1) % n][0] * p[i][1]).sum::<f64>().abs() / 2.0
}

fn r3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

/// 기억 물체를 지금 카메라 화면에 투영(정규화 좌표 다각형)
fn overlay(mem: &Memory, cam: &kin::Pose, intr: &kin::Intr, t: f64) -> Vec<Value> {
    let mut v = vec![];
    for o in mem.objects.iter().filter(|o| o.confirmed) {
        let (c, s) = (o.yaw.cos(), o.yaw.sin());
        let (hl, hw) = (o.size[0] / 2.0, o.size[1] / 2.0);
        let mut poly = vec![];
        for p in [[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]] {
            let w = [o.pos[0] + c * p[0] - s * p[1], o.pos[1] + s * p[0] + c * p[1], o.pos[2]];
            if let Some((u, vv, _)) = intr.project(cam, w) {
                poly.push(json!([r3(u / intr.w as f64), r3(vv / intr.h as f64)]));
            }
        }
        if poly.len() == 4 {
            v.push(json!({"id": o.id, "name": o.display_name(), "conf": r3(o.conf_now(t, &mem.p) as f64), "state": o.state, "poly": poly}));
        }
    }
    v
}

fn server_handler(
    app: Arc<Mutex<App>>, live: Option<Arc<source::Live>>, text: Option<Arc<vision::text::TextEnc>>, qv: Vec<(String, Arc<Vec<f32>>)>, lag: f64,
    sam3: Option<Arc<Mutex<vision::sam3::Sam3>>>,
) -> srv::Handler {
    let sam3_list = sam3.clone();
    let state_cache: Arc<Mutex<Vec<u8>>> = Arc::default();
    let intents_path = app.lock().unwrap().dir.join("intents.jsonl");
    // 실행 연습 · 실행의 시작 관절값: 실시간 관절 고리(없으면 마지막 장면)
    let (live2, app2) = (live.clone(), app.clone());
    let arm_ticks_now = move || -> [f64; 6] {
        if let Some(t) = live2.as_ref().and_then(|l| l.state_at(source::now())) {
            let mut o = [0.0; 6];
            o.copy_from_slice(&t[..6]);
            return o;
        }
        let s = app2.try_lock().ok().and_then(|g| g.last.as_ref().map(|l| l.state)).unwrap_or([0.0, -1.79, 1.67, 1.14, 0.0, 0.0]);
        arm::rad_to_ticks(&kin::rec_to_rad(&s))
    };
    // 팔 그림용: 로봇 모델(바뀌지 않음)과 잠금이 비었을 때 읽어 둔 쥠 · 재생 자세 · 이력 · 스킬
    let robot = Arc::new(app.lock().unwrap().mem.robot.clone());
    #[allow(clippy::type_complexity)]
    let arm_cache: Arc<Mutex<(bool, Option<[f64; 6]>, Vec<(f64, kin::V3, f64)>, Option<String>)>> = Arc::default();
    // SAM 3 동적 프롬프트: 질의된 이름(영어로 바꾼 것, 세 낱말 이하)을 더함. 모델이 도는 중일 수 있어 따로 스레드에서
    let add_prompt = move |name: &str| {
        if let (Some(m), true) = (sam3.clone(), (1..=3).contains(&name.split_whitespace().count())) {
            let n = name.to_string();
            std::thread::spawn(move || {
                if m.lock().unwrap().add_prompt(&n) {
                    eprintln!("sam3 프롬프트 더함: {n}");
                }
            });
        }
    };
    Arc::new(move |req: &srv::Request| {
        let now = || live.as_ref().map(|_| source::now());
        match req.path.as_str() {
            "/api/state" => {
                // 처리 고리가 기억을 쥐고 있으면(느린 장면) 기다리지 않고 마지막 답을 다시 줌(200 ms 까지 기다려 봄)
                let t0 = Instant::now();
                let g = loop {
                    if let Ok(g) = app.try_lock() {
                        break g;
                    }
                    if t0.elapsed() > Duration::from_millis(200) {
                        let c = state_cache.lock().unwrap().clone();
                        return if c.is_empty() { srv::Response::json(&json!({"busy": true})) } else { srv::Response::bytes("application/json; charset=utf-8", c) };
                    }
                    std::thread::sleep(Duration::from_millis(5));
                };
                let t = now().unwrap_or(g.last.as_ref().map(|l| l.t).unwrap_or(g.cache_t));
                // 카메라 시야가 책상에 닿는 네 모서리
                let cam = g.last.as_ref().map(|l| {
                    let dp = kin::DeskPlane { desk_z: kin::DESK_Z };
                    use kin::DepthSource;
                    let corners: Vec<Value> = [(0.0, 0.0), (l.intr.w as f64, 0.0), (l.intr.w as f64, l.intr.h as f64), (0.0, l.intr.h as f64)]
                        .iter()
                        .map(|&(u, v)| dp.point(&l.cam, &l.intr, u, v, 0.0).map(|p| json!([r3(p[0]), r3(p[1])])).unwrap_or(Value::Null))
                        .collect();
                    json!({"t": l.t, "pos": [r3(l.cam.p[0]), r3(l.cam.p[1]), r3(l.cam.p[2])], "desk_corners": corners,
                        "skipped": l.skipped, "moving": l.moving, "timing": l.timing, "joints": l.state})
                });
                let mut objs = g.objects_cache.clone();
                // 확신도는 지금 시각으로
                if let Some(arr) = objs["objects"].as_array_mut() {
                    for o in arr {
                        if let Some(m) = g.mem.objects.iter().find(|m| Some(m.id as u64) == o["id"].as_u64()) {
                            o["confidence"] = json!(r3(m.conf_now(t, &g.mem.p) as f64));
                            o["spread_cm"] = json!(r3(m.spread.sqrt() * 100.0));
                        }
                    }
                }
                let ev = std::fs::read_to_string(g.dir.join("history.jsonl")).unwrap_or_default();
                let tail: Vec<Value> = ev.lines().rev().take(30).filter_map(|l| serde_json::from_str(l).ok()).collect();
                let body = json!({"t": t, "memory": objs, "camera": cam, "events": tail, "stats": g.stats.json(),
                    "live": live.is_some(), "live_gate": g.gate, "state_ok": live.as_ref().map(|l| l.state_ok.load(std::sync::atomic::Ordering::Relaxed)),
                    "camera_fps": live.as_ref().map(|l| r3(*l.frame_fps.lock().unwrap()))})
                .to_string()
                .into_bytes();
                *state_cache.lock().unwrap() = body.clone();
                srv::Response::bytes("application/json; charset=utf-8", body)
            }
            "/api/frame.jpg" => {
                if let Some(l) = &live {
                    if let Some((_, b, _)) = l.frame.lock().unwrap().clone() {
                        return srv::Response::bytes("image/jpeg", b.to_vec());
                    }
                }
                let g = app.lock().unwrap();
                match &g.last {
                    Some(l) => srv::Response::bytes("image/jpeg", l.jpg.to_vec()),
                    None => srv::Response::not_found(),
                }
            }
            "/api/overlay" => {
                // 지금 보여 주는 사진의 팔 자세로 기억 물체 투영
                let g = app.lock().unwrap();
                let (cam, intr, t, dets) = if let Some(l) = &live {
                    let f = l.frame.lock().unwrap().clone();
                    match f.and_then(|(tf, _, _)| l.state_at(tf - lag).map(|s| (tf, s))) {
                        Some((tf, ticks)) => {
                            let q = kin::ticks_to_rad(&ticks);
                            let same = g.last.as_ref().is_some_and(|x| (x.t - tf).abs() < 1e-6);
                            let intr = g.last.as_ref().map(|x| x.intr).unwrap_or(kin::Intr::new(640, 480, g.mem.robot.cam.fovy_deg));
                            (g.mem.robot.camera(&q), intr, tf, if same { g.last.as_ref().map(|x| x.dets.clone()) } else { None })
                        }
                        None => return srv::Response::json(&json!({"objects": [], "dets": []})),
                    }
                } else {
                    match &g.last {
                        Some(l) => (l.cam, l.intr, l.t, Some(l.dets.clone())),
                        None => return srv::Response::json(&json!({"objects": [], "dets": []})),
                    }
                };
                let dv: Vec<Value> = dets
                    .unwrap_or_default()
                    .iter()
                    .filter(|d| d.kept)
                    .map(|d| json!({"box": [r3(d.bbox[0] as f64 / intr.w as f64), r3(d.bbox[1] as f64 / intr.h as f64), r3(d.bbox[2] as f64 / intr.w as f64), r3(d.bbox[3] as f64 / intr.h as f64)], "id": d.id}))
                    .collect();
                srv::Response::json(&json!({"t": t, "objects": overlay(&g.mem, &cam, &intr, t), "dets": dv}))
            }
            "/api/query" => {
                let q = req.arg("q").unwrap_or("").to_string();
                let k: usize = req.arg("k").and_then(|x| x.parse().ok()).unwrap_or(3);
                let full = req.arg("full") == Some("1");
                let t_q = Instant::now();
                // 글 벡터는 잠금 밖에서(처리 스레드를 막지 않게)
                let enc = |s: &str| text.as_ref().and_then(|tx| tx.encode(s).ok());
                let _ = enc(&q);
                let g = app.lock().unwrap();
                let t = now().unwrap_or(g.last.as_ref().map(|l| l.t).unwrap_or(g.cache_t));
                // 한국어 등 별칭은 영어 이름으로(글자 일치 · 글 벡터 모두)
                let qt = text.as_ref().map(|tx| tx.translate(&q)).unwrap_or_else(|| q.clone());
                let mut r = memory::query::query(&g.mem, &qt, t, &enc, &qv, k, 0.2, full);
                add_prompt(&qt);
                r["q"] = json!(q);
                r["ms"] = json!((t_q.elapsed().as_secs_f64() * 1e4).round() / 10.0);
                srv::Response::json(&r)
            }
            "/api/search" => {
                // 원본 뷰어 검색창: PE-Core 글 벡터로 기억 물체 순위(sgview search.rs 와 같은 답 꼴)
                let q = req.arg("q").unwrap_or("").to_string();
                let k: usize = req.arg("k").and_then(|x| x.parse().ok()).unwrap_or(20);
                let min: f32 = req.arg("min").and_then(|x| x.parse().ok()).unwrap_or(0.2);
                let enc = |s: &str| text.as_ref().and_then(|tx| tx.encode(s).ok());
                let _ = enc(&q);
                let g = app.lock().unwrap();
                let mut res = vec![];
                let qt = text.as_ref().map(|tx| tx.translate(&q)).unwrap_or_else(|| q.clone());
                for (id, sc, pn, pl) in memory::query::match_objects(&g.mem, &qt, &enc, &qv).into_iter().filter(|x| x.1 >= min).take(k) {
                    if let Some(o) = g.mem.objects.iter().find(|o| o.id == id) {
                        let st = match o.state { memory::State::Seen => "seen", memory::State::Occluded => "occluded", memory::State::Moved => "gone", memory::State::Held => "held" };
                        res.push(json!({"id": id, "name": o.display_name(), "state": st, "pos": o.pos, "score": r3(sc as f64), "by": if pn >= pl { "name" } else { "look" }, "p_name": r3(pn as f64), "p_look": r3(pl as f64)}));
                    }
                }
                srv::Response::json(&json!({"q": q, "semantic": text.is_some(), "names": [], "results": res}))
            }
            "/api/brief" => {
                let budget: usize = req.arg("budget").and_then(|x| x.parse().ok()).unwrap_or(400);
                let g = app.lock().unwrap();
                let t = now().unwrap_or(g.last.as_ref().map(|l| l.t).unwrap_or(g.cache_t));
                srv::Response::bytes("text/markdown; charset=utf-8", memory::store::brief(&g.mem, t, budget).into_bytes())
            }
            p if p.starts_with("/api/object/") => {
                let id: u32 = p.trim_start_matches("/api/object/").trim_start_matches('O').parse().unwrap_or(0);
                let g = app.lock().unwrap();
                let t = now().unwrap_or(g.last.as_ref().map(|l| l.t).unwrap_or(g.cache_t));
                match g.mem.objects.iter().find(|o| o.id == id) {
                    Some(o) => {
                        let mut v = memory::store::object_json(&g.mem, o, t);
                        // 덩치 큰 진단 필드는 뺌
                        for k in ["color", "rays"] {
                            v.as_object_mut().unwrap().remove(k);
                        }
                        srv::Response::json(&v)
                    }
                    None => srv::Response::not_found(),
                }
            }
            "/api/grasp" => {
                // 집게 기준 잡기: ?id=<물체 번호>(없으면 굳은 물체 모두). 틀 = gripperframe(+x 접근, z 닫는 축), m
                let g = app.lock().unwrap();
                let id: Option<u32> = req.arg("id").and_then(|x| x.trim_start_matches('O').parse().ok());
                let v: Vec<&grasp::Rel> = g.grasp.iter().filter(|r| id.is_none_or(|i| r.id == i)).collect();
                match (id, v.first()) {
                    (Some(_), None) => srv::Response::json(&json!({"error": "no such confirmed object"})),
                    (Some(_), Some(r)) => {
                        let mut j = serde_json::to_value(r).unwrap();
                        j["t"] = json!(g.grasp_t);
                        srv::Response::json(&j)
                    }
                    (None, _) => srv::Response::json(&json!({"t": g.grasp_t, "frame": "gripper", "objects": v})),
                }
            }
            "/api/prompts" => {
                // SAM 3 프롬프트 보기 · 더하기(?add=이름, 한국어 별칭도 영어로)
                if let Some(n) = req.arg("add") {
                    let n = text.as_ref().map(|tx| tx.translate(n)).unwrap_or_else(|| n.to_string());
                    add_prompt(&n);
                }
                let p = sam3_list.as_ref().and_then(|m| m.try_lock().ok().map(|g| g.prompts.clone()));
                srv::Response::json(&json!({"prompts": p, "busy": p.is_none() && sam3_list.is_some()}))
            }
            "/api/arm" => {
                // 지금 팔 자세(FK 몸체 원점들) — 뷰어가 책상 지도에 팔을 그림. 실시간 관절은 관절 고리에서 바로(기억 잠금을 기다리지 않음),
                // 쥠 · 스킬 · 재생 자세는 잠금이 비었을 때 읽어 둔 것
                if let Ok(g) = app.try_lock() {
                    let held = g.mem.objects.iter().any(|o| o.state == memory::State::Held);
                    let skill = g.skill.as_ref().filter(|s| source::now() - s.1 < 600.0).map(|s| s.0.clone());
                    *arm_cache.lock().unwrap() = (held, g.last.as_ref().map(|l| l.state), g.arm_hist.iter().copied().collect(), skill);
                }
                let (held, last_state, arm_hist, skill) = arm_cache.lock().unwrap().clone();
                // ?ticks=t0,…,t5: 그 자세로(확인용: MuJoCo 렌더와 나란히 비교)
                let forced: Option<Vec<f64>> = req.arg("ticks").map(|t| t.split(',').filter_map(|x| x.parse().ok()).collect()).filter(|v: &Vec<f64>| v.len() == 6);
                let st = forced.or_else(|| live.as_ref().and_then(|l| l.state_at(source::now()))).map(|t| {
                    let q = kin::ticks_to_rad(&t);
                    [q[0], q[1], q[2], q[3], q[4], kin::grip_norm_from_ticks(t[5])]
                }).or(last_state);
                match st {
                    Some(s) => {
                        let q = kin::rec_to_rad(&s);
                        let pts: Vec<Value> = robot.body_points(&q).into_iter().map(|(n, p)| json!({"name": n, "p": [r3(p[0]), r3(p[1]), r3(p[2])]})).collect();
                        let cam = robot.camera(&q);
                        let tcp = robot.tcp(&q);
                        // 카메라 시점: 지금 보이는 사진을 찍은 때(사진 시각 − 지연)의 카메라(사진 겹치기와 맞게)
                        let cam_photo = live
                            .as_ref()
                            .and_then(|l| l.frame.lock().unwrap().as_ref().map(|f| f.0))
                            .and_then(|tf| live.as_ref().and_then(|l| l.state_at(tf - lag)))
                            .map(|t| robot.camera(&kin::ticks_to_rad(&t)))
                            .unwrap_or(cam);
                        // 실시간: 관절 고리에서 지난 0.4 s 의 집게 끝, 재생: 처리한 장면 이력
                        let hist: Vec<(f64, kin::V3, f64)> = match &live {
                            Some(l) => {
                                let now = source::now();
                                (0..5).filter_map(|k| {
                                    let tt = now - 0.4 + 0.1 * k as f64;
                                    l.state_at(tt).map(|t| {
                                        let qq = kin::ticks_to_rad(&t);
                                        (tt, robot.tcp(&qq).p, kin::grip_norm_from_ticks(t[5]))
                                    })
                                }).collect()
                            }
                            None => arm_hist,
                        };
                        let (status, speed, _) = arm_status(&hist, held);
                        let links: Vec<Value> = robot.body_poses(&q).into_iter().map(|(n, p, r)| json!({"name": n, "p": p, "q": r})).collect();
                        // 서보 최고 온도(°C, 공유 메모리 입력일 때) · 실물 실행 상태(과열 포함)
                        let temp = live.as_ref().map(|l| *l.temp.lock().unwrap()).map(|t| t.iter().cloned().fold(0.0, f64::max));
                        let exec = arm::last();
                        srv::Response::json(&json!({"temp_max": temp, "exec": if exec.is_null() { Value::Null } else { json!({"ok": exec["ok"], "running": exec["running"], "thermal": exec["thermal"], "message": exec["message"], "stage": exec["stage"]}) }, "links": links, "status": status, "tcp_speed": r3(speed), "skill": skill, "joints": {"shoulder_pan": q[0], "shoulder_lift": q[1], "elbow_flex": q[2], "wrist_flex": q[3], "wrist_roll": q[4], "gripper": q[5]}, "bodies": pts, "tcp": [r3(tcp.p[0]), r3(tcp.p[1]), r3(tcp.p[2])], "cam": [r3(cam.p[0]), r3(cam.p[1]), r3(cam.p[2])], "cam_view": viewer::cam_view(&cam_photo, &robot), "grip": s[5]}))
                    }
                    None => srv::Response::json(&json!({"bodies": []})),
                }
            }
            "/api/intent" => {
                // 뷰어에서 누른 요청(집기 · 여기로 옮기기)을 기록만 함(팔 명령은 보내지 않음, skillarm 스킬이 읽어 감).
                // ?kind=pick&id=35 · ?kind=place&x=0.2&y=0.05[&id=35] → intents.jsonl 에 한 줄. 인자 없이 부르면 최근 20 개
                let g = app.lock().unwrap();
                let path = g.dir.join("intents.jsonl");
                match req.arg("kind") {
                    Some(kind) if kind == "pick" || kind == "place" => {
                        let num = |k: &str| req.arg(k).and_then(|v| v.parse::<f64>().ok());
                        let id = req.arg("id").and_then(|v| v.parse::<u32>().ok());
                        let o = id.and_then(|i| g.mem.objects.iter().find(|o| o.id == i));
                        let e = json!({"t": source::now(), "kind": kind, "id": id, "name": o.map(|o| o.display_name()),
                            "x": num("x"), "y": num("y"), "obj_pos": o.map(|o| [r3(o.pos[0]), r3(o.pos[1]), r3(o.pos[2])]), "status": "requested"});
                        use std::io::Write;
                        let ok = std::fs::OpenOptions::new().create(true).append(true).open(&path).and_then(|mut f| writeln!(f, "{e}")).is_ok();
                        srv::Response::json(&json!({"ok": ok, "intent": e}))
                    }
                    _ => {
                        let txt = std::fs::read_to_string(&path).unwrap_or_default();
                        let v: Vec<Value> = txt.lines().rev().take(20).filter_map(|l| serde_json::from_str(l).ok()).collect();
                        srv::Response::json(&json!({"intents": v}))
                    }
                }
            }
            "/api/twin/scene" => {
                // 디지털 트윈 장면(pam-physics 가 읽음): 책상 평면 + 팔 MJCF(+ 고정대) + 지금 관절값 + 기억 물체(3D 점 · 외곽선 · 높이 · 질량 추정)
                let g = app.lock().unwrap();
                let q = g.last.as_ref().map(|l| l.state);
                let objs: Vec<Value> = g.mem.objects.iter().filter(|o| o.confirmed && o.state != memory::State::Moved).map(|o| {
                    let area = polygon_area(&o.shape).max(o.size[0] * o.size[1] * 0.5);
                    json!({"id": o.id, "name": o.display_name(), "state": o.state, "pos": o.pos, "yaw": o.yaw, "size": o.size,
                        "outline": o.shape, "height": o.size[2], "points_ply": format!("objects/O{}_points.ply", o.id),
                        "mass_kg": r3((area * o.size[2] * 600.0).max(0.005)), "friction": 1.0})
                }).collect();
                srv::Response::json(&json!({"version": 1, "frame": memory::store::FRAME_NOTE,
                    "desk": {"z": kin::DESK_Z, "normal": [0, 0, 1]},
                    "robot": {"mjcf": home(MJCF).to_string_lossy(), "attach_mm": [{"body": "gripper", "stl": home("~/skillarm/models/so101/accessories/c270_wrist_mount.stl").to_string_lossy()}],
                        "qpos": q.map(|s| kin::rec_to_rad(&s))},
                    "scene_points_ply": "scene_points.ply", "objects": objs}))
            }
            "/api/arm/dry" => {
                // 실행 연습(팔에 아무것도 보내지 않음): ?plan_id=<뷰어 Confirm 계획> 또는 ?id=<물체>&to=x,y(놓기) 또는 &push_to=x,y(밀기)
                let task = req.arg("plan_id").and_then(|p| arm::find_intent_any(&intents_path, p)).and_then(|e| arm::Task::from_intent(&e));
                let (id, task) = match task {
                    Some(t) => t,
                    None => {
                        let id: u32 = req.arg("id").and_then(|x| x.trim_start_matches('O').parse().ok()).unwrap_or(0);
                        let xy = |k: &str| req.arg(k).and_then(|t| {
                            let v: Vec<f64> = t.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                            (v.len() >= 2).then(|| [v[0], v[1]])
                        });
                        match xy("push_to") {
                            Some(to) => {
                                let from = app.try_lock().ok().and_then(|g| g.mem.objects.iter().find(|o| o.id == id).map(|o| [o.pos[0], o.pos[1]])).unwrap_or(to);
                                let d = [to[0] - from[0], to[1] - from[1]];
                                (id, arm::Task::Push { from, to, dir: d })
                            }
                            None if req.arg("survey").is_some() => (id, arm::Task::Survey),
                            None => (id, arm::Task::Pick(xy("to"))),
                        }
                    }
                };
                let ticks = arm_ticks_now();
                let ap = app.clone();
                let plan = move |i: u32, to: Option<[f64; 2]>| twin_plan(&ap, i, &to.map(|p| p.to_vec()).unwrap_or_default());
                let grip_stop: f64 = req.arg("grip_stop").and_then(|x| x.parse().ok()).unwrap_or(1500.0);
                let nophoto = || None;
                let rb = app.lock().unwrap().mem.robot.clone();
                let rb2 = rb.clone();
                let fk = move |t: &[f64; 6]| -> Value {
                    let q = kin::ticks_to_rad(t);
                    let tp = rb.tcp(&q);
                    let ax = [tp.r[0][2], tp.r[1][2], tp.r[2][2]];
                    let open = 0.012 + 0.078 * kin::grip_norm_from_ticks(t[5]);
                    json!({"tcp": tp.p, "jaw_axis": ax, "jaw_mid": [tp.p[0] + ax[0] * open / 2.0, tp.p[1] + ax[1] * open / 2.0, tp.p[2] + ax[2] * open / 2.0]})
                };
                let ik = move |p: [f64; 3], ax: [f64; 3], seed: [f64; 5]| rb2.tcp_ik(p, ax, &seed).map(|r| r.0);
                let ap2 = app.clone();
                let pos = move |i: u32| ap2.try_lock().ok().and_then(|g| g.mem.objects.iter().find(|o| o.id == i).map(|o| o.pos));
                let ap3 = app.clone();
                let shape = move |i: u32| ap3.try_lock().ok().and_then(|g| g.mem.objects.iter().find(|o| o.id == i).map(|o| (o.size, o.yaw)));
                let ap5 = app.clone();
                let push = move |i: u32, s: [f64; 3], g: [f64; 3]| twin_push(&ap5, i, s, g);
                let rb3 = app.lock().unwrap().mem.robot.clone();
                let survey = move || survey_poses(&rb3);
                let ap6 = app.clone();
                let found = move |i: u32, t: f64| found_since(&ap6, i, t);
                let ctx = arm::Ctx { plan: &plan, push: &push, survey: &survey, found_since: &found, ticks_now: ticks, photo: &nophoto, pos: &pos, age: &|_| Some(0.0), meta: Value::Null, fk: &fk, ik: &ik, shape: &shape };
                srv::Response::json(&arm::dry_run(&ctx, id, task, grip_stop))
            }
            "/api/arm/exec" => {
                // 실물 실행 상태(마지막 실행 결과). 실행은 뷰어 Confirm(intents.jsonl requested)으로만 시작
                srv::Response::json(&json!({"enabled": arm::enabled(), "last": arm::last()}))
            }
            "/api/twin/points" => {
                // 계획기에 넣는 점 지도 장애물(HeightMap::plan_points, 로봇 기준 xyz) — 막는 점 찾기 · 뷰어용
                let g = app.lock().unwrap();
                srv::Response::json(&json!({"n": g.plan_pts.len(), "enabled": std::env::var("PAM_TWIN_PMAP").is_ok_and(|v| v == "1"), "points": *g.plan_pts}))
            }
            "/api/twin/push" => {
                // 밀기 계획(pam-physics pp_push 그대로): ?id=<물체>&start=x,y,z&goal=x,y,z(닫은 집게 끝, 로봇 기준)
                let id: u32 = req.arg("id").and_then(|x| x.trim_start_matches('O').parse().ok()).unwrap_or(0);
                let p3 = |k: &str| -> Option<[f64; 3]> {
                    let v: Vec<f64> = req.arg(k)?.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                    (v.len() == 3).then(|| [v[0], v[1], v[2]])
                };
                match (p3("start"), p3("goal")) {
                    (Some(s), Some(g)) => srv::Response::json(&twin_push(&app, id, s, g)),
                    _ => srv::Response::json(&json!({"error": "start=x,y,z and goal=x,y,z required"})),
                }
            }
            "/api/twin/plan" => {
                // 물리 계획(pam-physics pp_plan 을 그대로): ?id=<물체>&to=x,y[,z](놓을 자리, 없으면 제자리). 장면 = 굳은 물체 상자
                let id: u32 = req.arg("id").and_then(|x| x.trim_start_matches('O').parse().ok()).unwrap_or(0);
                let to: Vec<f64> = req.arg("to").map(|t| t.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default();
                // 시험용 점 지도: &pts=x,y,z;x,y,z(로봇 기준 m) — 실제 지도 대신 이 점만(좌표 넘김 확인)
                let pts: Option<Vec<[f32; 3]>> = req.arg("pts").map(|t| {
                    t.split(';').filter_map(|p| { let v: Vec<f32> = p.split(',').filter_map(|x| x.trim().parse().ok()).collect(); (v.len() == 3).then(|| [v[0], v[1], v[2]]) }).collect()
                });
                srv::Response::json(&twin_req(&app, id, &to, None, pts))
            }
            p if p.starts_with("/api/twin/") => {
                // 자리만: /api/twin/plan(끌어 놓기 → 집기 · IK · 물리 미리보기), /api/twin/step — pam-physics 가 붙으면 채움
                srv::Response { status: 501, ctype: "application/json", body: br#"{"error":"pam-physics not linked yet","see":"docs/twin.md"}"#.to_vec() }
            }
            "/api/skill" => {
                // skillarm 이 지금 실행하는 스킬을 알려 줌(뷰어 상태 줄에 보임): /api/skill?name=pick eraser, 빈 이름이면 지움
                let mut g = app.lock().unwrap();
                g.skill = req.arg("name").filter(|n| !n.is_empty()).map(|n| (n.to_string(), source::now()));
                srv::Response::json(&json!({"ok": true}))
            }
            "/api/revert" => {
                // 잘못된 짝 되돌리기: ?id=<물체>&since=<unix s>[&note=] → 그 뒤 자리 기록을 지우고 옮겨짐(지금 자리 모름)
                let (Some(id), Some(since)) = (req.arg("id").and_then(|x| x.trim_start_matches('O').parse().ok()), req.arg("since").and_then(|x| x.parse::<f64>().ok())) else {
                    return srv::Response { status: 400, ctype: "text/plain", body: b"id, since".to_vec() };
                };
                let mut g = app.lock().unwrap();
                let t = now().unwrap_or(g.cache_t);
                let ok = g.mem.revert_since(id, since, t, req.arg("note").unwrap_or("wrong match"));
                save(&mut g, t);
                srv::Response::json(&json!({"ok": ok}))
            }
            "/api/label" => {
                let (Some(id), Some(name)) = (req.arg("id").and_then(|x| x.parse().ok()), req.arg("name")) else {
                    return srv::Response { status: 400, ctype: "text/plain", body: b"id, name".to_vec() };
                };
                let mut g = app.lock().unwrap();
                let t = now().unwrap_or(g.cache_t);
                let ok = g.mem.set_label(id, name, t);
                save(&mut g, t);
                srv::Response::json(&json!({"ok": ok}))
            }
            p if p.starts_with("/crops/") || p == "/objects.json" || p == "/desk.md" || p == "/history.jsonl" => {
                let g = app.lock().unwrap();
                let rel = p.trim_start_matches('/');
                if rel.contains("..") {
                    return srv::Response::not_found();
                }
                match std::fs::read(g.dir.join(rel)) {
                    Ok(b) => srv::Response::bytes(
                        if p.ends_with(".jpg") {
                            "image/jpeg"
                        } else if p.ends_with(".md") {
                            "text/markdown; charset=utf-8"
                        } else {
                            "application/json; charset=utf-8"
                        },
                        b,
                    ),
                    Err(_) => srv::Response::not_found(),
                }
            }
            _ => srv::Response::not_found(),
        }
    })
}

#[allow(dead_code)]
fn exists(p: &Path) -> bool {
    p.exists()
}

/// 계획기 점 격자에서 뺄 물체 발자국(위에서 본 볼록 다각형): 기억 외곽선, 없으면 자리 · 크기 · yaw 직사각형. 들고 있는 물체는 뺌
fn obj_hulls(mem: &Memory) -> Vec<Vec<[f64; 2]>> {
    mem.objects
        .iter()
        .filter(|o| o.state != memory::State::Held)
        .map(|o| {
            if o.shape.len() >= 3 {
                o.shape.clone()
            } else {
                let (c, s) = (o.yaw.cos(), o.yaw.sin());
                let (a, b) = (o.size[0] / 2.0, o.size[1] / 2.0);
                [(-a, -b), (a, -b), (a, b), (-a, b)].iter().map(|(x, y)| [o.pos[0] + c * x - s * y, o.pos[1] + s * x + c * y]).collect()
            }
        })
        .collect()
}
