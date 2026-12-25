//! `pam-arm twin <장면.txt> [--arm host:port] [--robot <MJCF>] [--calib <json>] [--log <파일>] [--poses <파일>]`: 쌍둥이 팔 서버.
//!
//! 실물 팔 서버 셋(서보 상태 · 카메라 · 서보 동작)과 같은 프로토콜을 물리(`phys::PhysScene`)와 시뮬 렌더(`sim::Renderer`)로 낸다.
//! 실물 클라이언트(`move` · `calib --live` · `--live`)는 `--arm <이 주소>` 하나로 그대로 붙는다.
//! - 동작 · 상태: [`crate::motion`] 그대로(키 보간 · 집게 실행기 · 충돌 정지 · 정착 · 토크 끔이 실물 서보 서버와 같은 코드). 다른 것은 서보 줄([`TwinBus`])뿐.
//! - 서보 줄: 물리 세계가 벽시계에 맞춰 2 ms 단계로 돈다(따로 스레드). 서보 = 시뮬 전체와 같은 서보 모델(`dynamics::ServoSim`,
//!   arm/calib/so101_dyn.json: 지연 · 데드밴드 · 마찰)에 STS3215 의 정수 틱 목표 · 토크 상한(집게 쥘 때 70 %) · 토크 끔을 건 것.
//!   읽기 = 물리 관절각을 정수 틱으로, 부하 = 서보 모델이 내는 출력의 몫(다 차면 1000).
//! - 카메라: 초당 15 장, 그 순간 물리의 팔 · 물체 자세로 640 × 480 컬러 · 정답 깊이를 그려 D435 처럼 망가뜨린 깊이(`depth::d435_sim`)와 함께
//!   실물 카메라가 찍고서 내놓기까지 걸리는 만큼(rscam::CAM_LAG_S) 늦게 [`crate::rscam::Frames`](실물 카메라 서버와 같은 코드)로 낸다.
//! - 관절 영점 보정(`--calib`, 기본 arm/calib/so101.json)은 클라이언트와 같은 값을 쓴다: 틱 = 물리 참각 − 영점.
//! - 처음 자세 = 실물 쉬는 자세(`source::REST` 틱), 토크 꺼진 채로 시작한다(실물 서보 서버처럼).
use crate::{motion, phys, rscam, sim, source};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const HELP: &str = "pam-arm twin <장면.txt> [--arm host:port] [--robot <MJCF>] [--calib <json>] [--log <파일>] [--poses <파일>]
  실물 팔 서버(서보 상태 · 카메라 · 서보 동작)와 같은 프로토콜을 물리 · 시뮬 렌더로 낸다. 기본 --arm 127.0.0.1:17755
  (상태 17755 · 카메라 17756 · 동작 17757). 관절은 실물처럼 따라온다(docs/sysid.md). --poses = 물체가 옮겨 간 만큼과 닿은 팔의 자리를 20 ms 마다 적는다. 실물 클라이언트는 --arm 127.0.0.1:17755 로 붙는다(예: pam-arm move O3 --to 200 90 --go --arm 127.0.0.1:17755)";

/// 물체가 자리 잡으며 옮겨 가도 되는 거리(m)
const SETTLE_MAX: f64 = 0.005;

/// 카메라 주기(s): D435 초당 15 장
const FRAME_S: f64 = 1.0 / rscam::FPS as f64;

/// 서보 줄과 물리 스레드가 나누는 값: 명령(목표 · 토크 · 집게 상한)과 마지막 단계의 관절각
pub(crate) struct Io {
    /// 목표(물리 참각 rad)
    goal: [f64; 6],
    on: bool,
    grip_frac: f64,
    /// 서보가 읽는 각
    q: [f64; 6],
    /// 부하(0–1): 출력이 다 차는 것의 몇 배로 미나
    load: [f64; 6],
}

/// 물리 세계로 된 서보 줄
pub struct TwinBus {
    io: Arc<Mutex<Io>>,
    /// 관절 영점 보정(rad): 틱 = 참각 − 이것
    off: [f64; 6],
}

impl motion::Bus for TwinBus {
    fn read_all(&mut self) -> Option<([u16; 6], [u16; 6])> {
        let io = self.io.lock().unwrap();
        let pos = kin::ticks_from_model(&self.off, &io.q).map(|x| x.round().clamp(0.0, 4095.0));
        Some((pos.map(|x| x as u16), io.load.map(|x| (x * 1000.0).round() as u16)))
    }
    fn sync_goal(&mut self, g: &[u16; 6]) {
        self.io.lock().unwrap().goal = kin::model_from_ticks(&self.off, &g.map(|x| x as f64));
    }
    fn enable(&mut self, at: &[u16; 6]) {
        let mut io = self.io.lock().unwrap();
        io.goal = kin::model_from_ticks(&self.off, &at.map(|x| x as f64));
        io.on = true;
    }
    fn disable(&mut self) -> Vec<u8> {
        self.io.lock().unwrap().on = false;
        vec![]
    }
    fn grip_limit(&mut self, frac: f64) {
        self.io.lock().unwrap().grip_frac = frac;
    }
}

/// 이 스레드를 높은 우선순위로: 물리는 실물 서보 안 제어기 몫이라 계획 · 렌더(모든 코어를 쓰는 rayon)에 밀리지 않게
#[cfg(windows)]
fn high_priority() {
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut std::ffi::c_void;
        fn SetThreadPriority(h: *mut std::ffi::c_void, p: i32) -> i32;
    }
    // THREAD_PRIORITY_TIME_CRITICAL: 대부분 1 ms 씩 잠자는 가벼운 고리라 다른 일을 막지 않는다
    unsafe { SetThreadPriority(GetCurrentThread(), 15) };
}
#[cfg(not(windows))]
fn high_priority() {}

impl TwinBus {
    /// 물리의 팔이 q 에 있고 토크가 꺼진 서보 줄. off = 관절 영점 보정
    pub(crate) fn new(q: [f64; 6], off: [f64; 6]) -> (TwinBus, Arc<Mutex<Io>>) {
        let io = Arc::new(Mutex::new(Io { goal: q, on: false, grip_frac: 1.0, q, load: [0.0; 6] }));
        (TwinBus { io: io.clone(), off }, io)
    }
}

/// 서보 줄의 명령으로 물리를 밟는 것
#[derive(Clone, Default)]
pub(crate) struct Stepper {
    /// 지금까지 밟은 단계
    n: u64,
}
impl Stepper {
    /// due 단계까지. each = 단계 하나에 걸린 시간(s)
    pub(crate) fn to(&mut self, due: u64, w: &mut phys::PhysScene, io: &Mutex<Io>, mut each: impl FnMut(f64)) {
        let (goal, on, gf) = {
            let io = io.lock().unwrap();
            (io.goal, io.on, io.grip_frac)
        };
        if !w.servo.is_real() {
            w.servo.as_real(&w.w);
        }
        w.servo.torque(on, if on { [1.0, 1.0, 1.0, 1.0, 1.0, gf] } else { [0.0; 6] });
        w.servo.command(&goal);
        while self.n < due {
            let ts = Instant::now();
            w.run_servo(1);
            each(ts.elapsed().as_secs_f64());
            self.n += 1;
        }
        let q = w.arm();
        let mut io = io.lock().unwrap();
        // 서보가 읽는 각
        (io.q, io.load) = (std::array::from_fn(|k| q[k] + w.servo.bend[k]), w.servo.load);
    }
}

/// 물리 스레드: 벽시계에 맞춰 2 ms 단계를 밟는다(밀리면 따라잡는다). 단계마다 서보 명령을 다시 계산한다
fn physics(ps: Arc<Mutex<phys::PhysScene<'static>>>, io: Arc<Mutex<Io>>, arm: Arc<motion::Arm<TwinBus>>, mut poses: Option<std::fs::File>) {
    high_priority();
    let dt = 1.0 / phys::STEPS_PER_S as f64;
    let t0 = Instant::now();
    // 30 s 마다 기록: 단계 수, 벽시계보다 밀린 가장 긴 시간, 단계 하나 평균 · 가장 긴 계산 시간
    let (mut n, mut lag_max, mut t_rep) = (0u64, 0.0f64, 0.0f64);
    let (mut busy, mut busy_max, mut n_rep) = (0.0f64, 0.0f64, 0u64);
    let mut step = Stepper::default();
    let mut seen = u64::MAX;
    loop {
        let el = t0.elapsed().as_secs_f64();
        let due = (el / dt) as u64;
        if n < due {
            lag_max = lag_max.max((due - n) as f64 * dt);
            let mut w = ps.lock().unwrap();
            step.to(due, &mut w, &io, |s| (busy, busy_max) = (busy + s, busy_max.max(s)));
            n = due;
            // 20 ms 마다: 물체가 놓인 자리에서 옮겨 간 변환(R 9 · t 3)과 물체에 닿은 팔의 자리
            if let Some(f) = poses.as_mut().filter(|_| n / 10 != seen) {
                seen = n / 10;
                let mut line = serde_json::json!({"t": source::now(), "moved": w.deltas(), "touch": w.arm_touch()});
                // 미닫이가 있으면 물체마다 움직인 mm 와 끝까지 갔나(미닫이가 아니면 null)
                let slid: Vec<Option<f64>> = (0..w.objects()).map(|i| w.slid(i).map(|s| (s.at * 1e4).round() / 10.0)).collect();
                if slid.iter().any(Option::is_some) {
                    line["slid_mm"] = serde_json::json!(slid);
                    line["slid_end"] = serde_json::json!((0..w.objects()).map(|i| w.slid(i).map(|s| s.end())).collect::<Vec<_>>());
                }
                let _ = std::io::Write::write_all(f, format!("{line}\n").as_bytes());
            }
        }
        if el - t_rep >= 30.0 {
            let k = (n - n_rep).max(1) as f64;
            arm.log(&format!("physics steps {n} max_lag_ms {:.1} step_us_mean {:.0} step_us_max {:.0}", lag_max * 1000.0, busy / k * 1e6, busy_max * 1e6));
            (t_rep, lag_max, busy, busy_max, n_rep) = (el, 0.0, 0.0, 0.0, n);
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// 카메라: 초당 15 장, 찍은 순간의 물리 자세로 그린다. 그린 장은 따로 스레드가 실물 카메라 지연(CAM_LAG_S)만큼 늦게 낸다(찍기 주기는 그대로)
fn camera(ps: Arc<Mutex<phys::PhysScene<'static>>>, robot: kin::Robot, robot_xml: PathBuf, scene: PathBuf, frames: Arc<rscam::Frames>, arm: Arc<motion::Arm<TwinBus>>) -> Result<(), String> {
    let sc = sim::load_scene(&scene)?;
    let mut rd = sim::Renderer::new(&robot_xml, rscam::W, rscam::H)?;
    let intr = robot.intrinsics(rscam::W, rscam::H);
    let (tx, rx) = std::sync::mpsc::channel::<(f64, Vec<u8>, Vec<u16>)>();
    {
        let arm = arm.clone();
        std::thread::Builder::new()
            .name("twin-usb".into())
            .spawn(move || {
                // 30 s 마다 기록: 낸 장 수, 찍은 시각 → 내놓은 시각 가장 긴 것
                let (mut n, mut late_max, mut t_rep) = (0u64, 0.0f64, source::now());
                for (t, rgb, depth) in rx {
                    let wait = t + rscam::CAM_LAG_S - source::now();
                    if wait > 0.0 {
                        std::thread::sleep(Duration::from_secs_f64(wait));
                    }
                    if frames.publish(Some(t), &rgb, depth, None).is_err() {
                        return;
                    }
                    n += 1;
                    let now = source::now();
                    late_max = late_max.max(now - t);
                    if now - t_rep >= 30.0 {
                        arm.log(&format!("camera frames {n} max_capture_to_publish_ms {:.1}", late_max * 1000.0));
                        (t_rep, late_max) = (now, 0.0);
                    }
                }
            })
            .map_err(|e| e.to_string())?;
    }
    let mut next = source::now();
    let (mut t_up, mut was_up) = (next, false);
    loop {
        let (t, q, objs) = {
            let mut w = ps.lock().unwrap();
            w.w.forward();
            (source::now(), w.arm(), w.deltas())
        };
        // 0.5 s 마다 기록: 1 cm 넘게 들린 물체(장면 번호, 처음보다 높아진 mm). 정책이 정말 들었는지 이것으로 본다
        if t - t_up >= 0.5 {
            t_up = t;
            // 뒤의 둘은 지금 가운데의 x, y(mm). 놓은 뒤 어디에 얹혀 있는지 본다
            let up: Vec<_> = sc.objs.iter().zip(&objs).enumerate().filter_map(|(i, (o, d))| {
                let (d, c) = ((*d)?, o.center);
                let at = |r: usize| ((d[r * 3] * c[0] + d[r * 3 + 1] * c[1] + d[r * 3 + 2] * c[2] + d[9 + r]) * 1e3).round();
                let up = (at(2) - c[2] * 1e3).round();
                (up > 10.0).then(|| (i, up, at(0), at(1)))
            }).collect();
            // 다 내려온 때도 한 번 적는다
            if !up.is_empty() || was_up {
                arm.log(&format!("lifted_mm {up:?}"));
            }
            was_up = !up.is_empty();
        }
        // 그리는 각 = 서보 틱으로 읽히는 각(FK 가 영점 보정을 더한다)
        let qr: [f64; 6] = std::array::from_fn(|i| q[i] - robot.joint_offset[i]);
        rd.submit_objs(&robot, &sc, &qr, &objs);
        let shot = rd.finish();
        let depth = crate::depth::d435_sim(&shot.depth_mm, &shot.rgb, rscam::W, rscam::H, intr.f);
        if tx.send((t, shot.rgb, depth)).is_err() {
            return Err("사진 내보내기 스레드가 멈춤".into());
        }
        next += FRAME_S;
        let wait = next - source::now();
        if wait > 0.0 {
            std::thread::sleep(Duration::from_secs_f64(wait));
        } else {
            next = source::now();
        }
    }
}

pub fn run(v: &[String], robot_xml: PathBuf) -> Result<(), String> {
    let scene = v.get(1).filter(|x| !x.starts_with("--")).map(PathBuf::from).ok_or(HELP)?;
    let opt = |k: &str| v.iter().position(|x| x == k).and_then(|i| v.get(i + 1)).cloned();
    let robot_xml = opt("--robot").map(PathBuf::from).unwrap_or(robot_xml);
    let addr = source::ArmAddr::from_args(v, source::TWIN_ARM)?;
    let log_path = opt("--log").unwrap_or_else(|| "data/twin.log".into());
    let mut robot = kin::load(&robot_xml)?;
    robot.apply_calib(&opt("--calib").map(PathBuf::from).unwrap_or_else(crate::calib::default_path))?;
    let off = robot.joint_offset;
    let sc = sim::load_scene(&scene)?;
    let model: &'static phys::Model = Box::leak(Box::new(phys::Model::new(&robot_xml, &sc)?));
    let q0 = kin::model_from_ticks(&off, &crate::source::REST);
    let ps = phys::PhysScene::new(model, &q0)?;
    // 쉬는 팔과 겹쳐 놓인 물체는 시작하며 밀려난다: 장면을 아는 쪽(정책 · 계획)은 빈 자리를 집게 된다(무작위로 놓은 51 장면의 절반이 그랬다, 2026-12-24)
    let hit = ps.arm_touch();
    if let Some((i, o)) = sc.objs.iter().enumerate().find(|(i, o)| ps.settled_off(*i, o.center) > SETTLE_MAX || hit.iter().any(|h| h.0 == *i)) {
        return Err(format!("{}: O{i} {} 가 쉬는 팔과 겹치거나 서지 못함(자리 잡으며 {:.0} mm 옮겨짐)", scene.display(), o.name, ps.settled_off(i, o.center) * 1e3));
    }
    let q = ps.arm();
    let ps = Arc::new(Mutex::new(ps));
    let (bus, io) = TwinBus::new(q, off);
    let arm = motion::Arm::new(bus, motion::open_log(&log_path)?);
    // 동작마다 기록: 로그 옆 twin_trace/(실물 servo_trace 와 같은 형식, pam-arm sysid check 로 실물과 견준다)
    let poses = opt("--poses").map(|p| motion::open_log(&p)).transpose()?;
    arm.trace_to(Path::new(&log_path).parent().unwrap_or(Path::new(".")).join("twin_trace"), serde_json::Value::Null);
    {
        let (ps, io, arm) = (ps.clone(), io.clone(), arm.clone());
        std::thread::Builder::new().name("twin-physics".into()).spawn(move || physics(ps, io, arm, poses)).map_err(|e| e.to_string())?;
    }
    arm.read().ok_or("쌍둥이 서보를 읽지 못함")?;
    arm.serve(&addr.state, &addr.motion)?;
    let frames = rscam::Frames::serve(&addr.camera, &addr.state)?;
    {
        let (ps, arm2) = (ps.clone(), arm.clone());
        let (rx, sp) = (robot_xml.clone(), scene.clone());
        std::thread::Builder::new()
            .name("twin-camera".into())
            .spawn(move || {
                if let Err(e) = camera(ps, robot, rx, sp, frames, arm2.clone()) {
                    arm2.log(&format!("camera stopped: {e}"));
                    eprintln!("쌍둥이 카메라 멈춤: {e}");
                }
            })
            .map_err(|e| e.to_string())?;
    }
    arm.log(&format!("twin ready {} scene {}", addr.state, scene.display()));
    eprintln!("쌍둥이 팔: {} · 상태 {} · 카메라 {} · 동작 {} · 로그 {log_path}", Path::new(&scene).display(), addr.state, addr.camera, addr.motion);
    arm.poll_forever()
}
