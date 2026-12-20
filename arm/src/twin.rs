//! `pam-arm twin <장면.txt> [--arm host:port] [--robot <MJCF>] [--calib <json>] [--log <파일>]`: 쌍둥이 팔 서버.
//!
//! 실물 팔 서버 셋(서보 상태 · 카메라 · 서보 동작)과 같은 프로토콜을 물리(`phys::PhysScene`)와 시뮬 렌더(`sim::Renderer`)로 낸다.
//! 실물 클라이언트(`pick-real` · `calib --live` · `--live`)는 `--arm <이 주소>` 하나로 그대로 붙는다.
//! - 동작 · 상태: [`crate::motion`] 그대로(키 보간 · 집게 실행기 · 충돌 정지 · 정착 · 토크 끔이 실물 서보 서버와 같은 코드). 다른 것은 서보 줄([`TwinBus`])뿐.
//! - 서보 줄: 물리 세계가 벽시계에 맞춰 2 ms 단계로 돈다(따로 스레드). 서보 하나 = MJCF 위치 서보(관절마다 실측 kp · 마찰)에
//!   STS3215 의 정수 틱 목표 · 데드밴드 1 틱 · 토크 상한(집게 쥘 때 70 %) · 토크 끔을 얹은 것. 읽기 = 물리 관절각을 정수 틱으로, 부하 = 구동기 힘 ÷ 힘 한계 × 1000.
//! - 카메라: 초당 15 장, 그 순간 물리의 팔 · 물체 자세로 640 × 480 컬러 · 정답 깊이를 그려 D435 처럼 망가뜨린 깊이(`depth::d435_sim`)와 함께
//!   USB 2 전송만큼(rscam::USB_LAG_S) 늦게 [`crate::rscam::Frames`](실물 카메라 서버와 같은 코드)로 낸다.
//! - 관절 영점 보정(`--calib`, 기본 arm/calib/so101.json)은 클라이언트와 같은 값을 쓴다: 틱 = 물리 참각 − 영점.
//! - 처음 자세 = 실물 쉬는 자세(`real::REST` 틱), 토크 꺼진 채로 시작한다(실물 서보 서버처럼).
use crate::{motion, phys, rscam, sim, source};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const HELP: &str = "pam-arm twin <장면.txt> [--arm host:port] [--robot <MJCF>] [--calib <json>] [--log <파일>]
  실물 팔 서버(서보 상태 · 카메라 · 서보 동작)와 같은 프로토콜을 물리 · 시뮬 렌더로 낸다. 기본 --arm 127.0.0.1:17755
  (상태 17755 · 카메라 17756 · 동작 17757). 실물 클라이언트는 --arm 127.0.0.1:17755 로 붙는다(예: pam-arm pick-real 169 5 --shape cup --go --arm 127.0.0.1:17755)";

/// 틱 하나(rad): STS3215 데드밴드(실물 레지스터 1 틱)
const TICK: f64 = std::f64::consts::TAU / 4096.0;
/// 카메라 주기(s): D435 초당 15 장
const FRAME_S: f64 = 1.0 / rscam::FPS as f64;

/// 서보 줄과 물리 스레드가 나누는 값: 명령(목표 · 토크 · 집게 상한)과 마지막 단계의 관절각 · 구동기 힘
struct Io {
    /// 목표(물리 참각 rad)
    goal: [f64; 6],
    on: bool,
    grip_frac: f64,
    q: [f64; 6],
    force: [f64; 6],
}

/// 서보 하나의 명령 → 물리 위치 서보 목표: 목표가 1 틱 안이면 서지 않고(데드밴드), 토크 상한 frac 이면 kp·(목표 − 지금) 이 frac·힘 한계를 넘지 않게 자른다.
/// 토크 끔 = 상한 0(목표 = 지금, 구동기 감쇠만 남음)
fn servo_ctrl(goal: &[f64; 6], q: &[f64; 6], frac: &[f64; 6], kp: &[f64; 6], lim: &[f64; 6]) -> [f64; 6] {
    std::array::from_fn(|k| {
        let d = goal[k] - q[k];
        let d = if d.abs() <= TICK { 0.0 } else { d };
        let m = frac[k] * lim[k] / kp[k];
        q[k] + d.clamp(-m, m)
    })
}

/// 물리 세계로 된 서보 줄
pub struct TwinBus {
    io: Arc<Mutex<Io>>,
    /// 관절 영점 보정(rad): 틱 = 참각 − 이것
    off: [f64; 6],
    /// 구동기 힘 한계(N·m): 부하 1000 = 이것
    lim: [f64; 6],
}

impl motion::Bus for TwinBus {
    fn read_all(&mut self) -> Option<([u16; 6], [u16; 6])> {
        let io = self.io.lock().unwrap();
        let t = kin::ticks_from_model(&self.off, &io.q);
        let pos = t.map(|x| x.round().clamp(0.0, 4095.0) as u16);
        let load = std::array::from_fn(|k| (io.force[k].abs() / self.lim[k] * 1000.0).round().min(1000.0) as u16);
        Some((pos, load))
    }
    fn sync_goal(&mut self, g: &[u16; 6]) {
        self.io.lock().unwrap().goal = kin::model_from_ticks(&self.off, &g.map(|x| x as f64));
    }
    fn enable(&mut self, at: &[u16; 6]) {
        let mut io = self.io.lock().unwrap();
        io.goal = kin::model_from_ticks(&self.off, &at.map(|x| x as f64));
        io.on = true;
    }
    fn disable(&mut self) {
        self.io.lock().unwrap().on = false;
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

/// 물리 스레드: 벽시계에 맞춰 2 ms 단계를 밟는다(밀리면 따라잡는다). 단계마다 서보 명령을 다시 계산한다
fn physics(ps: Arc<Mutex<phys::PhysScene<'static>>>, io: Arc<Mutex<Io>>, kp: [f64; 6], lim: [f64; 6], arm: Arc<motion::Arm<TwinBus>>) {
    high_priority();
    let dt = 1.0 / phys::STEPS_PER_S as f64;
    let t0 = Instant::now();
    // 30 s 마다 기록: 단계 수, 벽시계보다 밀린 가장 긴 시간, 단계 하나 평균 · 가장 긴 계산 시간
    let (mut n, mut lag_max, mut t_rep) = (0u64, 0.0f64, 0.0f64);
    let (mut busy, mut busy_max, mut n_rep) = (0.0f64, 0.0f64, 0u64);
    loop {
        let el = t0.elapsed().as_secs_f64();
        let due = (el / dt) as u64;
        if n < due {
            lag_max = lag_max.max((due - n) as f64 * dt);
            let (goal, on, gf) = {
                let io = io.lock().unwrap();
                (io.goal, io.on, io.grip_frac)
            };
            let frac = if on { [1.0, 1.0, 1.0, 1.0, 1.0, gf] } else { [0.0; 6] };
            let mut w = ps.lock().unwrap();
            while n < due {
                let ts = Instant::now();
                let q = w.arm();
                w.step_arm(&servo_ctrl(&goal, &q, &frac, &kp, &lim));
                let s = ts.elapsed().as_secs_f64();
                (busy, busy_max) = (busy + s, busy_max.max(s));
                n += 1;
            }
            let (q, f) = (w.arm(), w.arm_force());
            drop(w);
            let mut io = io.lock().unwrap();
            io.q = q;
            io.force = f;
        }
        if el - t_rep >= 30.0 {
            let k = (n - n_rep).max(1) as f64;
            arm.log(&format!("physics steps {n} max_lag_ms {:.1} step_us_mean {:.0} step_us_max {:.0}", lag_max * 1000.0, busy / k * 1e6, busy_max * 1e6));
            (t_rep, lag_max, busy, busy_max, n_rep) = (el, 0.0, 0.0, 0.0, n);
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// 카메라: 초당 15 장, 찍은 순간의 물리 자세로 그린다. 그린 장은 따로 스레드가 USB 전송만큼 늦게 낸다(찍기 주기는 그대로)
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
                    let wait = t + rscam::USB_LAG_S - source::now();
                    if wait > 0.0 {
                        std::thread::sleep(Duration::from_secs_f64(wait));
                    }
                    if frames.publish(t, &rgb, depth).is_err() {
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
    loop {
        let (t, q, objs) = {
            let mut w = ps.lock().unwrap();
            w.w.forward();
            (source::now(), w.arm(), w.deltas())
        };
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
    let rt = phys::robot_text(&robot_xml)?;
    let (kp, lim) = (phys::servo_kp(&rt), phys::servo_limits(&rt));
    let sc = sim::load_scene(&scene)?;
    let model: &'static phys::Model = Box::leak(Box::new(phys::Model::new(&robot_xml, &sc)?));
    let q0 = kin::model_from_ticks(&off, &crate::real::REST);
    let ps = phys::PhysScene::new(model, &q0)?;
    let q = ps.arm();
    let ps = Arc::new(Mutex::new(ps));
    let io = Arc::new(Mutex::new(Io { goal: q, on: false, grip_frac: 1.0, q, force: [0.0; 6] }));
    let arm = motion::Arm::new(TwinBus { io: io.clone(), off, lim }, motion::open_log(&log_path)?);
    {
        let (ps, io, arm) = (ps.clone(), io.clone(), arm.clone());
        std::thread::Builder::new().name("twin-physics".into()).spawn(move || physics(ps, io, kp, lim, arm)).map_err(|e| e.to_string())?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn servo_ctrl_deadband_limit_and_off() {
        let kp = [25.0; 6];
        let lim = [3.35; 6];
        let q = [0.0; 6];
        let on = [1.0; 6];
        // 1 틱 안의 목표는 서지 않음(데드밴드)
        let c = servo_ctrl(&[0.5 * TICK; 6], &q, &on, &kp, &lim);
        assert!(c.iter().all(|&x| x == 0.0));
        // 작은 목표는 그대로, 큰 목표는 힘 한계에서 자름(kp·d ≤ frac·lim)
        let c = servo_ctrl(&[0.05; 6], &q, &on, &kp, &lim);
        assert!((c[0] - 0.05).abs() < 1e-12);
        let c = servo_ctrl(&[1.0; 6], &q, &[1.0, 1.0, 1.0, 1.0, 1.0, motion::HOLD_FRAC], &kp, &lim);
        assert!((kp[0] * c[0] - lim[0]).abs() < 1e-9);
        assert!((kp[5] * c[5] - motion::HOLD_FRAC * lim[5]).abs() < 1e-9);
        // 토크 끔 = 목표가 지금 자리
        let q2 = [0.3; 6];
        assert_eq!(servo_ctrl(&[1.0; 6], &q2, &[0.0; 6], &kp, &lim), q2);
    }
}
