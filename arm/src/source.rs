//! 입력: 기록 재생(사진 · 관절값 · 시각을 시간 순으로) 과 실시간 읽기(7755 상태 · 7756 사진, 읽기만).

use serde_json::Value;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs_f64()
}
fn mtime(p: &Path) -> f64 {
    std::fs::metadata(p).and_then(|m| m.modified()).map(|t| t.duration_since(UNIX_EPOCH).unwrap().as_secs_f64()).unwrap_or(0.0)
}

/// 장면 하나: 사진 시각 t, 그 사진을 찍을 때의 관절값(5 개 rad + 집게 0..1), 정답(있으면)
#[derive(Clone, Debug)]
pub struct Item {
    pub t: f64,
    pub jpg: PathBuf,
    pub state: [f64; 6],
}

/// 사진 f_<n>.jpg 옆의 깊이 카메라 깊이 d_<n>.u16(u16 mm, 사진과 같은 가로 × 세로)
pub fn depth_path(jpg: &Path) -> PathBuf {
    let name = jpg.file_name().map(|n| n.to_string_lossy().replacen("f_", "d_", 1)).unwrap_or_default();
    jpg.with_file_name(name).with_extension("u16")
}

/// 사진 옆 깊이(있으면)
pub fn read_depth(jpg: &Path) -> Option<Vec<u16>> {
    let b = std::fs::read(depth_path(jpg)).ok()?;
    Some(b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
}

/// 기록 하나 → 장면들. 형식은 폴더 안 파일로 알아본다:
/// - 데모 에피소드 폴더(ep_*/meta.json, rgb_<step>.jpg, 30 Hz, state[step]) 또는 그 묶음 폴더
/// - 쓸기(index.json + rgb_<i>.jpg, 자세마다 멈춰 찍음)
/// - 실행 기록(steps.jsonl + f_<frame>.jpg)
pub fn load(spec: &Path, lag_s: f64) -> Result<Vec<Item>, String> {
    let mut out = vec![];
    if spec.join("meta.json").exists() {
        out.extend(load_ep(spec, lag_s)?);
    } else if spec.join("index.json").exists() {
        let idx: Vec<Value> = serde_json::from_slice(&std::fs::read(spec.join("index.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        let t_end = mtime(&spec.join("index.json"));
        let n = idx.len();
        for (i, e) in idx.iter().enumerate() {
            let f = e["frame"].as_u64().unwrap_or(i as u64) as usize;
            let jpg = spec.join(format!("rgb_{f:05}.jpg"));
            if !jpg.exists() {
                continue;
            }
            out.push(Item { t: t_end - (n - i) as f64 * 2.0, jpg, state: st6(&e["state"]) });
        }
    } else if spec.join("steps.jsonl").exists() {
        let txt = std::fs::read_to_string(spec.join("steps.jsonl")).map_err(|e| e.to_string())?;
        for l in txt.lines() {
            let e: Value = serde_json::from_str(l).map_err(|e| e.to_string())?;
            let f = e["frame"].as_u64().unwrap_or(0);
            let jpg = spec.join(format!("f_{f:05}.jpg"));
            if jpg.exists() {
                // 실시간 녹화(PAM_RECORD_DIR)는 사진 시각 t · 지연 보정한 관절값 state · 관절 속도 speed 를 같이 둠
                let t = e["t"].as_f64().unwrap_or_else(|| mtime(&jpg));
                out.push(Item { t, jpg, state: st6(&e["state"]) });
            }
        }
    } else {
        let mut eps: Vec<PathBuf> = std::fs::read_dir(spec)
            .map_err(|e| format!("{}: {e}", spec.display()))?
            .flatten()
            .map(|d| d.path())
            .filter(|p| p.join("meta.json").exists() || p.join("index.json").exists() || p.join("steps.jsonl").exists())
            .collect();
        eps.sort();
        for e in eps {
            out.extend(load(&e, lag_s)?);
        }
    }
    Ok(out)
}

fn st6(v: &Value) -> [f64; 6] {
    let mut s = [0.0, 0.0, 0.0, 0.0, 0.0, 0.66];
    if let Some(a) = v.as_array() {
        for (i, x) in a.iter().take(6).enumerate() {
            s[i] = x.as_f64().unwrap_or(0.0);
        }
    }
    s
}

fn load_ep(dir: &Path, lag_s: f64) -> Result<Vec<Item>, String> {
    let m: Value = serde_json::from_slice(&std::fs::read(dir.join("meta.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let fps = m["fps"].as_f64().unwrap_or(30.0);
    let states = m["state"].as_array().cloned().unwrap_or_default();
    let steps = states.len();
    let t0 = mtime(&dir.join("meta.json")) - steps as f64 / fps;
    let lag = (lag_s * fps).round() as usize;
    let mut out = vec![];
    for step in 0..steps {
        let jpg = dir.join(format!("rgb_{step:04}.jpg"));
        if !jpg.exists() {
            continue;
        }
        // 사진은 관절 상태보다 lag 만큼 늦다: 사진 step 에 보이는 팔 = state[step − lag]
        let s = st6(&states[step.saturating_sub(lag)]);
        out.push(Item { t: t0 + step as f64 / fps, jpg, state: s });
    }
    Ok(out)
}

// ------------------------------------------------------------------ 팔 서버 주소

/// 실물 팔 서버(서보 `pam-arm servo` · 카메라 `pam-arm camera`)의 바탕 주소
pub const REAL_ARM: &str = "127.0.0.1:7755";
/// 쌍둥이 팔(`pam-arm twin`)의 기본 바탕 주소: 실물 포트와 겹치지 않게
pub const TWIN_ARM: &str = "127.0.0.1:17755";

/// 팔 서버 주소 셋: 바탕 주소 host:port 에서 상태 = port, 카메라 = port + 1, 동작 = port + 2
#[derive(Clone, Debug, PartialEq)]
pub struct ArmAddr {
    pub state: String,
    pub camera: String,
    pub motion: String,
}

impl ArmAddr {
    pub fn new(base: &str) -> Result<ArmAddr, String> {
        let bad = || format!("팔 주소 '{base}': host:port 꼴(예: {REAL_ARM})");
        let (host, port) = base.rsplit_once(':').ok_or_else(bad)?;
        let p: u16 = port.parse().map_err(|_| bad())?;
        let at = |k: u16| p.checked_add(k).map(|q| format!("{host}:{q}")).ok_or_else(bad);
        Ok(ArmAddr { state: at(0)?, camera: at(1)?, motion: at(2)? })
    }
    /// 인자의 `--arm <host:port>`, 없으면 default
    pub fn from_args(v: &[String], default: &str) -> Result<ArmAddr, String> {
        // `--arm=…` · `--arms …` 을 못 본 척하면 가상 팔에 갈 명령이 실물로 간다
        if let Some(a) = v.iter().find(|a| a.starts_with("--arm") && *a != "--arm") {
            return Err(format!("{a}: write --arm <host:port>"));
        }
        match v.iter().position(|x| x == "--arm") {
            Some(i) => ArmAddr::new(v.get(i + 1).ok_or("--arm <host:port>")?),
            None => ArmAddr::new(default),
        }
    }

    /// 실물 서보 · 카메라 서버의 포트(7755–7757)로 가나. 어느 컴퓨터든(다른 PC 의 실물도), 쌍둥이는 다른 포트다
    pub fn real(&self) -> bool {
        [&self.state, &self.camera, &self.motion].iter().any(|a| a.rsplit_once(':').and_then(|x| x.1.parse::<u16>().ok()).is_some_and(|p| (7755..=7757).contains(&p)))
    }
    /// 움직여도 되나: 쌍둥이는 늘, 실물은 인자에 `--go` 가 있을 때만
    pub fn may_move(&self, v: &[String]) -> bool {
        !self.real() || v.iter().any(|a| a == "--go")
    }

    /// 주소에 한 줄 보내고 답 한 줄(JSON)
    pub(crate) fn ask(addr: &str, req: &Value, wait_s: u64) -> Result<Value, String> {
        let mut s = TcpStream::connect(addr).map_err(|e| format!("서보 서버 {addr}: {e}"))?;
        s.set_read_timeout(Some(Duration::from_secs(wait_s))).ok();
        writeln!(s, "{req}").map_err(|e| e.to_string())?;
        let mut l = String::new();
        BufReader::new(s).read_line(&mut l).map_err(|e| e.to_string())?;
        serde_json::from_str(&l).map_err(|e| e.to_string())
    }
    /// 동작 요청 → 끝나면 답(기록 경로 "trace" 포함)
    pub fn request(&self, req: &Value) -> Result<Value, String> {
        ArmAddr::ask(&self.motion, req, 600)
    }
    /// 지금 서보 틱
    pub fn state(&self) -> Result<[f64; 6], String> {
        let v = ArmAddr::ask(&self.state, &serde_json::json!({"cmd": "state"}), 2)?;
        let p = v["pos"].as_array().filter(|a| a.len() == 6).ok_or("서보 상태 없음")?;
        Ok(std::array::from_fn(|i| p[i].as_f64().unwrap_or(2047.0)))
    }
}

/// 쉬는 자세(틱): 실물 팔이 토크 끈 채 놓이는 자세. 쌍둥이 팔도 여기서 시작한다
pub const REST: [f64; 6] = [2045.0, 1424.0, 2962.0, 2810.0, 2072.0, 1477.0];

/// 모델 관절각(rad) → 서보가 받는 정수 틱(관절 영점 보정 뺌). robot = 모델 각을 받는 사본(Robot::in_model): 같은 각을 FK 에도 주게
pub fn ticks(robot: &kin::Robot, q: &[f64; 6]) -> [f64; 6] {
    let mut t = kin::ticks_from_model(&zero(robot), q);
    t[5] = t[5].clamp(kin::GRIP_TICK0, 2768.0);
    t.map(f64::round)
}

pub fn zero(robot: &kin::Robot) -> [f64; 6] {
    assert!(robot.joint_offset == [0.0; 6], "모델 각은 Robot::in_model 로 만든 로봇과 쓴다");
    robot.zero
}

/// 서보 틱 → 모델 관절각(ticks 의 거꿀)
pub fn model_q(robot: &kin::Robot, t: &[f64; 6]) -> [f64; 6] {
    kin::model_from_ticks(&zero(robot), t)
}

// ------------------------------------------------------------------ 실시간(읽기만)

/// 서보 서버 7755 읽기 전용 연결. 보낼 수 있는 명령은 `{"cmd":"state"}` 하나뿐(시각을 붙일 수 있다. 움직임 · 토크 명령을 만들 길이 없음)
pub struct StateReader {
    r: BufReader<TcpStream>,
    w: TcpStream,
}
impl StateReader {
    pub fn connect(addr: &str) -> std::io::Result<StateReader> {
        let s = TcpStream::connect(addr)?;
        s.set_read_timeout(Some(Duration::from_secs(2)))?;
        s.set_nodelay(true)?;
        Ok(StateReader { r: BufReader::new(s.try_clone()?), w: s })
    }
    /// 서보 틱 6 개
    pub fn state(&mut self) -> std::io::Result<Vec<f64>> {
        Ok(self.state_load()?.0)
    }
    /// 서보 틱 6 개와 집게 부하(0–1000, 서버가 안 주면 None)
    pub fn state_load(&mut self) -> std::io::Result<(Vec<f64>, Option<f64>)> {
        self.state_hold().map(|x| (x.0, x.1.load))
    }

    /// 시각 t(Unix s)의 틱: 서버가 앞뒤 읽기 사이를 잇는다
    pub fn state_at(&mut self, t: f64) -> std::io::Result<Vec<f64>> {
        writeln!(self.w, "{}", serde_json::json!({"cmd": "state", "t": t}))?;
        let mut l = String::new();
        if self.r.read_line(&mut l)? == 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "servo server closed"));
        }
        let v: Value = serde_json::from_str(&l).map_err(|e| std::io::Error::other(e.to_string()))?;
        let p = v["pos"].as_array().ok_or_else(|| std::io::Error::other("no pos"))?;
        Ok(p.iter().filter_map(Value::as_f64).collect())
    }

    /// 틱과 집게
    pub fn state_hold(&mut self) -> std::io::Result<(Vec<f64>, Jaw)> {
        const REQ: &[u8] = b"{\"cmd\":\"state\"}\n";
        self.w.write_all(REQ)?;
        loop {
            let mut l = String::new();
            if self.r.read_line(&mut l)? == 0 {
                return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "servo server closed"));
            }
            let v: Value = serde_json::from_str(&l).map_err(|e| std::io::Error::other(e.to_string()))?;
            if v.get("ev").is_some() {
                continue; // 사건 알림은 건너뜀
            }
            // 서보가 답하지 않는 동안 서버가 가진 것은 옛 자세다: 그 값을 읽은 지(s)를 함께 준다
            if let Some(s) = v["age"].as_f64().filter(|s| *s > OLD_S) {
                return Err(std::io::Error::other(format!("the servos have not answered for {s:.1} s")));
            }
            let pos = v["pos"].as_array().ok_or_else(|| std::io::Error::other("no pos"))?;
            return Ok((pos.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect(), Jaw { load: v["load"][5].as_f64(), bites: v["hold"].as_bool(), id: v["hold_id"].as_u64() }));
        }
    }
}

/// 카메라 서버 7756(skillarm `servo/camera.cpp`): `frame\n` → JSON 머리 한 줄 + `bytes` 바이트(기본 640 × 480 MJPEG 그대로).
/// 머리의 `pos_at_frame`(서보 틱 6 개)은 서버가 사진 찍은 시각(드라이버 캡처 시각)에 맞춰 서보 상태 고리에서 보간한 관절값이다.
/// 깊이 카메라 서버는 머리에 `depth_bytes` 를 더 싣고 JPEG 뒤에 사진에 맞춘 깊이(u16 mm, 사진과 같은 가로 × 세로, 0 = 모름)를 붙인다.
/// → (JPEG, 그 관절값, 깊이, 찍은 시각(그 관절값이 있을 때))
pub type Grab = (Vec<u8>, Option<Vec<f64>>, Option<Vec<u16>>, Option<f64>);
pub fn grab_frame(addr: &str) -> std::io::Result<Grab> {
    let mut c = TcpStream::connect(addr)?;
    c.set_read_timeout(Some(Duration::from_secs(2)))?;
    c.set_nodelay(true)?;
    c.write_all(b"frame\n")?;
    let mut r = BufReader::new(c);
    let mut head = String::new();
    r.read_line(&mut head)?;
    let h: Value = serde_json::from_str(&head).map_err(|e| std::io::Error::other(e.to_string()))?;
    // 카메라가 끊긴 동안 서버는 사진 대신 까닭을 답한다
    if let Some(e) = h["error"].as_str() {
        return Err(std::io::Error::other(e));
    }
    let n = h["bytes"].as_u64().ok_or_else(|| std::io::Error::other("no bytes"))? as usize;
    let mut b = vec![0u8; n];
    r.read_exact(&mut b)?;
    let pos: Option<Vec<f64>> = h["pos_at_frame"].as_array().filter(|a| a.len() >= 6).map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect());
    let depth = match h["depth_bytes"].as_u64() {
        Some(nd) => {
            let mut d = vec![0u8; nd as usize];
            r.read_exact(&mut d)?;
            Some(d.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
        }
        None => None,
    };
    let at = h["t"].as_f64().filter(|_| pos.is_some());
    Ok((b, pos, depth, at))
}

/// 서보 서버가 말한 집게(서버가 주지 않은 값은 None)
#[derive(Clone, Copy, Default, Debug)]
pub struct Jaw {
    /// 부하(0–1000)
    pub load: Option<f64>,
    /// 무엇에 막혀 물었나(빈손으로 끝까지 닫힌 것도 참)
    pub bites: Option<bool>,
    /// 쥐려는 · 든 기억 물체 번호
    pub id: Option<u64>,
}

/// 실시간 입력 상태: 관절값 고리(시각, 틱) + 가장 새 사진(시각, jpg, 번호)
#[derive(Default)]
pub struct Live {
    pub states: Mutex<std::collections::VecDeque<(f64, Vec<f64>)>>,
    /// 가장 새 사진: (찍은 시각(모르면 받은 시각), JPEG, 번호, 찍은 시각의 관절 틱(서버가 주면), 사진에 맞춘 깊이 mm(깊이 카메라면))
    #[allow(clippy::type_complexity)]
    pub frame: Mutex<Option<(f64, Arc<Vec<u8>>, u64, Option<Vec<f64>>, Option<Arc<Vec<u16>>>)>>,
    pub frame_fps: Mutex<f64>,
    /// 가장 새 집게: 쥠 판정(held.rs)
    pub jaw: Mutex<Jaw>,
    pub state_ok: std::sync::atomic::AtomicBool,
}
impl Live {
    /// 시각 t 의 관절 틱(앞뒤 두 값 사이 선형). 둘레 [`OLD_S`] 안에 받은 값이 없으면 None: 끊긴 동안의 사진을 옛 자세로 지도에 넣지 않는다
    pub fn state_at(&self, t: f64) -> Option<Vec<f64>> {
        let q = self.states.lock().unwrap();
        let k = q.iter().position(|s| s.0 >= t).unwrap_or(q.len());
        let (p, n) = (k.checked_sub(1).and_then(|k| q.get(k)), q.get(k));
        if let (Some(p), Some(n)) = (p, n)
            && n.0 - p.0 <= OLD_S
        {
            let a = (t - p.0) / (n.0 - p.0);
            return Some(p.1.iter().zip(&n.1).map(|(x, y)| x + a * (y - x)).collect());
        }
        p.into_iter().chain(n).min_by(|a, b| (a.0 - t).abs().total_cmp(&(b.0 - t).abs())).filter(|s| (s.0 - t).abs() <= OLD_S).map(|s| s.1.clone())
    }
}

/// 이보다(s) 오래된 관절값은 지금 자세가 아니다. 상태는 30 Hz 로 온다
pub const OLD_S: f64 = 0.3;
/// 끊긴 서보 서버에 다시 붙어 보는 간격
const AGAIN: Duration = Duration::from_millis(500);

/// 서보 상태를 끝없이 받는다. 끊기면 한 번 알리고, 집게를 모르는 것으로 두고 이어질 때까지 다시 붙는다
fn read_states(l: &Live, servo: &str) -> ! {
    use std::sync::atomic::Ordering::Relaxed;
    let mut lost: Option<f64> = None;
    loop {
        let end = StateReader::connect(servo).and_then(|mut r| -> std::io::Result<()> {
            loop {
                let (p, jaw) = r.state_hold()?;
                if let Some(t) = lost.take() {
                    eprintln!("state {servo}: back after {:.1} s", now() - t);
                }
                *l.jaw.lock().unwrap() = jaw;
                l.state_ok.store(true, Relaxed);
                let mut q = l.states.lock().unwrap();
                q.push_back((now(), p));
                while q.len() > 300 {
                    q.pop_front();
                }
                drop(q);
                std::thread::sleep(Duration::from_millis(33));
            }
        });
        if let (Err(e), None) = (end, lost) {
            eprintln!("state {servo}: lost ({e}); photos without joint values stay off the map until it is back");
            lost = Some(now());
        }
        l.state_ok.store(false, Relaxed);
        *l.jaw.lock().unwrap() = Jaw::default();
        std::thread::sleep(AGAIN);
    }
}

/// 실시간 읽기 스레드 둘(상태 ~30 Hz, 사진 ~15 Hz)을 띄운다
pub fn start_live(servo: String, camera: String) -> Arc<Live> {
    let live = Arc::new(Live::default());
    let l = live.clone();
    std::thread::Builder::new()
        .name("live-state".into())
        .spawn(move || read_states(&l, &servo))
        .unwrap();
    let l = live.clone();
    std::thread::Builder::new()
        .name("live-camera".into())
        .spawn(move || {
            let mut n = 0u64;
            let mut win = std::collections::VecDeque::new();
            loop {
                let t0 = now();
                match grab_frame(&camera) {
                    Ok((b, pos, depth, at)) => {
                        n += 1;
                        let t = now();
                        // 장면의 자세는 찍은 때의 것이라 시각도 찍은 때로
                        *l.frame.lock().unwrap() = Some((at.unwrap_or(t), Arc::new(b), n, pos, depth.map(Arc::new)));
                        win.push_back(t);
                        while win.len() > 30 {
                            win.pop_front();
                        }
                        if win.len() > 1 {
                            *l.frame_fps.lock().unwrap() = (win.len() - 1) as f64 / (win.back().unwrap() - win.front().unwrap()).max(1e-3);
                        }
                    }
                    Err(e) => {
                        eprintln!("camera {camera}: {e}");
                        std::thread::sleep(Duration::from_secs(1));
                    }
                }
                // ~15 Hz 상한(카메라 서버 부담을 작게)
                let dt = now() - t0;
                if dt < 0.066 {
                    std::thread::sleep(Duration::from_secs_f64(0.066 - dt));
                }
            }
        })
        .unwrap();
    live
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn arm_addr_from_base() {
        let a = ArmAddr::new(REAL_ARM).unwrap();
        assert_eq!((a.state.as_str(), a.camera.as_str(), a.motion.as_str()), ("127.0.0.1:7755", "127.0.0.1:7756", "127.0.0.1:7757"));
        let v: Vec<String> = ["move", "--arm", "127.0.0.1:17755"].iter().map(|s| s.to_string()).collect();
        assert_eq!(ArmAddr::from_args(&v, REAL_ARM).unwrap().motion, "127.0.0.1:17757");
        assert_eq!(ArmAddr::from_args(&v[..1], REAL_ARM).unwrap(), a);
        assert!(ArmAddr::new("127.0.0.1").is_err());
        // 잘못 쓴 주소가 실물(기본값)이 되지 않는다
        for bad in ["--arm=127.0.0.1:17755", "--arms"] {
            assert!(ArmAddr::from_args(&["seq".into(), bad.into(), "127.0.0.1:17755".into()], REAL_ARM).is_err(), "{bad}");
        }
        assert!(ArmAddr::new("h:65535").is_err());
        assert!(a.real() && ArmAddr::new("192.168.0.9:7755").unwrap().real() && !ArmAddr::new(TWIN_ARM).unwrap().real());
    }

    /// 서보 서버가 끊기거나 옛 값만 내면 관절값과 쥠을 모른다고 하고, 살아나면 이어진다
    #[test]
    fn old_joints_are_not_the_pose_of_a_new_photo() {
        use std::sync::atomic::{AtomicU8, Ordering::SeqCst};
        let srv = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = srv.local_addr().unwrap().to_string();
        // 0 = 답함, 1 = 붙자마자 끊음, 2 = 서보가 답하지 않아 옛 값을 냄
        let how = Arc::new(AtomicU8::new(0));
        let h = how.clone();
        std::thread::spawn(move || {
            for c in srv.incoming().map_while(Result::ok) {
                let (mut w, mut l) = (c.try_clone().unwrap(), String::new());
                let mut r = BufReader::new(c);
                while h.load(SeqCst) != 1 && matches!(r.read_line(&mut l), Ok(n) if n > 0) {
                    let ans = match h.load(SeqCst) {
                        0 => serde_json::json!({"pos": [1000, 1, 2, 3, 4, 5], "load": [0, 0, 0, 0, 0, 200], "hold": true, "hold_id": 7, "age": 0.02}),
                        1 => break,
                        _ => serde_json::json!({"pos": [1000, 1, 2, 3, 4, 5], "hold": true, "age": 1.5}),
                    };
                    writeln!(w, "{ans}").unwrap();
                    l.clear();
                }
            }
        });
        let live = Arc::new(Live::default());
        let l = live.clone();
        std::thread::spawn(move || read_states(&l, &addr));
        let sees = |up: bool| {
            let t = std::time::Instant::now();
            let ok = || {
                let (q, j) = (live.state_at(now()), *live.jaw.lock().unwrap());
                live.state_ok.load(SeqCst) == up && if up { q.is_some_and(|q| q[0] == 1000.0) && j.id == Some(7) } else { q.is_none() && j.bites.is_none() && j.id.is_none() }
            };
            while !ok() && t.elapsed().as_secs() < 20 {
                std::thread::sleep(Duration::from_millis(20));
            }
            ok()
        };
        assert!(sees(true));
        for down in [1, 2] {
            how.store(down, SeqCst);
            assert!(sees(false), "{down}: 옛 관절값 {:?} {:?}", live.state_at(now()), live.jaw.lock().unwrap());
            how.store(0, SeqCst);
            assert!(sees(true), "{down}: 다시 이어지지 않음");
        }
    }

    /// 관절값은 받은 두 값 사이에서만 보간하고, 끊긴 틈과 끝에서 먼 때는 모른다
    #[test]
    fn joints_are_known_only_near_a_reading() {
        let l = Live::default();
        l.states.lock().unwrap().extend([(10.0, vec![0.0]), (10.1, vec![10.0]), (12.0, vec![50.0])]);
        let at = |t: f64| l.state_at(t).map(|q| q[0].round());
        assert_eq!([9.8, 10.05, 10.1, 12.0, 12.2].map(at), [Some(0.0), Some(5.0), Some(10.0), Some(50.0), Some(50.0)]);
        assert_eq!([9.0, 11.0, 12.5].map(at), [None; 3]);
    }
}
