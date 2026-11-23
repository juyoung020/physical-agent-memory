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
    pub src: String,
    /// 관절 속도(가장 빠른 팔 관절, rad/s). 모르면 0
    pub speed: f64,
    /// 데모 정답: (에피소드 번호, 지우개 중심, 짧은 축, 단계)
    pub gt: Option<(usize, [f64; 2], [f64; 2], i64)>,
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
            out.push(Item { t: t_end - (n - i) as f64 * 2.0, jpg, state: st6(&e["state"]), src: name(spec), speed: 0.0, gt: None });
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
                out.push(Item { t, jpg, state: st6(&e["state"]), src: name(spec), speed: e["speed"].as_f64().unwrap_or(0.0), gt: None });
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

fn name(p: &Path) -> String {
    p.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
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
    let ep: usize = name(dir).trim_start_matches("ep_").parse().unwrap_or(0);
    let ctr = m["eraser_ctr"].as_array().map(|a| [a[0].as_f64().unwrap(), a[1].as_f64().unwrap()]);
    let short = m["eraser_short"].as_array().map(|a| [a[0].as_f64().unwrap(), a[1].as_f64().unwrap()]).unwrap_or([0.0, 1.0]);
    let phase = m["phase"].as_array().cloned().unwrap_or_default();
    let lag = (lag_s * fps).round() as usize;
    let mut out = vec![];
    for step in 0..steps {
        let jpg = dir.join(format!("rgb_{step:04}.jpg"));
        if !jpg.exists() {
            continue;
        }
        // 사진은 관절 상태보다 lag 만큼 늦다: 사진 step 에 보이는 팔 = state[step − lag]
        let s = st6(&states[step.saturating_sub(lag)]);
        let sp = st6(&states[step.saturating_sub(lag + 3)]);
        let speed = (0..5).map(|k| (s[k] - sp[k]).abs()).fold(0.0, f64::max) * fps / 3.0;
        let ph = phase.get(step).and_then(|v| v.as_i64()).unwrap_or(-1);
        out.push(Item { t: t0 + step as f64 / fps, jpg, state: s, src: format!("eraser_1123/{}", name(dir)), speed, gt: ctr.map(|c| (ep, c, short, ph)) });
    }
    Ok(out)
}

// ------------------------------------------------------------------ 실시간(읽기만)

/// 서보 서버 7755 읽기 전용 연결. 보낼 수 있는 명령은 `{"cmd":"state"}` 하나뿐(움직임 · 토크 명령을 만들 길이 없음)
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
            let pos = v["pos"].as_array().ok_or_else(|| std::io::Error::other("no pos"))?;
            return Ok(pos.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect());
        }
    }
}

/// 카메라 서버 7756: `frame\n` → JSON 머리(`bytes`) + JPEG
pub fn grab_frame(addr: &str) -> std::io::Result<Vec<u8>> {
    let mut c = TcpStream::connect(addr)?;
    c.set_read_timeout(Some(Duration::from_secs(2)))?;
    c.set_nodelay(true)?;
    c.write_all(b"frame\n")?;
    let mut r = BufReader::new(c);
    let mut head = String::new();
    r.read_line(&mut head)?;
    let h: Value = serde_json::from_str(&head).map_err(|e| std::io::Error::other(e.to_string()))?;
    let n = h["bytes"].as_u64().ok_or_else(|| std::io::Error::other("no bytes"))? as usize;
    let mut b = vec![0u8; n];
    r.read_exact(&mut b)?;
    Ok(b)
}

/// 실시간 입력 상태: 관절값 고리(시각, 틱) + 가장 새 사진(시각, jpg, 번호)
#[derive(Default)]
pub struct Live {
    pub states: Mutex<std::collections::VecDeque<(f64, Vec<f64>)>>,
    pub frame: Mutex<Option<(f64, Arc<Vec<u8>>, u64)>>,
    pub frame_fps: Mutex<f64>,
    pub state_ok: std::sync::atomic::AtomicBool,
    /// 공유 메모리 사진의 pos_at_frame(카메라 서버가 사진 시각에 맞춘 관절 틱, 있을 때만)
    pub frame_pos: Mutex<Option<[f64; 6]>>,
    /// 서보 온도(°C, 공유 메모리일 때 가장 새 값)
    pub temp: Mutex<[f64; 6]>,
}
impl Live {
    /// 시각 t 의 관절 틱(앞뒤 두 값 사이 선형)
    pub fn state_at(&self, t: f64) -> Option<Vec<f64>> {
        let q = self.states.lock().unwrap();
        let mut prev: Option<&(f64, Vec<f64>)> = None;
        for s in q.iter() {
            if s.0 >= t {
                return Some(match prev {
                    Some(p) if s.0 > p.0 => {
                        let a = (t - p.0) / (s.0 - p.0);
                        p.1.iter().zip(&s.1).map(|(x, y)| x + a * (y - x)).collect()
                    }
                    _ => s.1.clone(),
                });
            }
            prev = Some(s);
        }
        prev.map(|p| p.1.clone())
    }
}

/// 실시간 읽기 스레드 둘(상태 ~30 Hz, 사진 ~15 Hz)을 띄운다
pub fn start_live(servo: String, camera: String) -> Arc<Live> {
    let live = Arc::new(Live::default());
    let l = live.clone();
    std::thread::Builder::new()
        .name("live-state".into())
        .spawn(move || loop {
            match StateReader::connect(&servo) {
                Ok(mut r) => loop {
                    match r.state() {
                        Ok(p) => {
                            l.state_ok.store(true, std::sync::atomic::Ordering::Relaxed);
                            let mut q = l.states.lock().unwrap();
                            q.push_back((now(), p));
                            while q.len() > 300 {
                                q.pop_front();
                            }
                        }
                        Err(e) => {
                            eprintln!("state: {e}");
                            break;
                        }
                    }
                    std::thread::sleep(Duration::from_millis(33));
                },
                Err(e) => {
                    l.state_ok.store(false, std::sync::atomic::Ordering::Relaxed);
                    eprintln!("state connect {servo}: {e}");
                    std::thread::sleep(Duration::from_secs(2));
                }
            }
        })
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
                    Ok(b) => {
                        n += 1;
                        let t = now();
                        *l.frame.lock().unwrap() = Some((t, Arc::new(b), n));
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

// ---- skillarm 공유 메모리 입력(`skillarm/servo/shm.hpp`, 읽기 전용 mmap): 관절 고리 /dev/shm/skillarm_state, 사진 /dev/shm/skillarm_frames ----
// 배치(C++ 와 같음): 머리 64 B(magic u32 @0, count u64 @24, futex u32 @32, heartbeat i64 @40), 상태 칸 128 B(seq u64, t_ns i64, n u64,
// pos i16[6] @+24), 사진 메타 칸 128 B(seq @0, t_ns @8, t_pub @24, bytes u32 @40, w u16 @44, h u16 @46, format u8 @48), 사진 자료 @4096 + i·1 MiB.

mod shm {
    use std::sync::atomic::{AtomicU64, Ordering};
    pub const STATE_MAGIC: u32 = 0x3153_4B53;
    pub const FRAME_MAGIC: u32 = 0x3146_4B53;
    pub const STATE_SLOTS: u64 = 4096;
    pub const FRAME_SLOTS: u64 = 8;
    pub const FRAME_DATA: usize = 4096;
    pub const FRAME_SLOT_BYTES: usize = 1 << 20;

    pub struct Map {
        pub p: *const u8,
        pub len: usize,
    }
    unsafe impl Send for Map {}
    unsafe impl Sync for Map {}
    impl Map {
        pub fn open(name: &str, magic: u32) -> Option<Map> {
            let c = std::ffi::CString::new(name).ok()?;
            unsafe {
                let fd = libc::shm_open(c.as_ptr(), libc::O_RDONLY, 0);
                if fd < 0 {
                    return None;
                }
                let mut st: libc::stat = std::mem::zeroed();
                libc::fstat(fd, &mut st);
                let len = st.st_size as usize;
                let p = libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_SHARED, fd, 0);
                libc::close(fd);
                if p == libc::MAP_FAILED || len < 64 {
                    return None;
                }
                let m = Map { p: p as *const u8, len };
                (m.u32(0) == magic).then_some(m)
            }
        }
        pub fn u32(&self, o: usize) -> u32 {
            unsafe { std::ptr::read_volatile(self.p.add(o) as *const u32) }
        }
        pub fn u16(&self, o: usize) -> u16 {
            unsafe { std::ptr::read_volatile(self.p.add(o) as *const u16) }
        }
        pub fn i16(&self, o: usize) -> i16 {
            unsafe { std::ptr::read_volatile(self.p.add(o) as *const i16) }
        }
        pub fn i64(&self, o: usize) -> i64 {
            unsafe { std::ptr::read_volatile(self.p.add(o) as *const i64) }
        }
        pub fn atomic(&self, o: usize) -> u64 {
            unsafe { (*(self.p.add(o) as *const AtomicU64)).load(Ordering::Acquire) }
        }
        pub fn count(&self) -> u64 {
            self.atomic(24)
        }
        /// 쓰는 쪽이 살아 있는지(마지막 발행 0.5 s 안)
        pub fn alive(&self) -> bool {
            super::mono_ns() - self.i64(40) < 500_000_000
        }
    }
    /// 상태 n 번의 서보 온도(°C, 페이로드 temp u8[6] @+60)
    pub fn temp(m: &Map, n: u64) -> [f64; 6] {
        let s = 64 + (n % STATE_SLOTS) as usize * 128;
        let mut t = [0.0; 6];
        for (k, x) in t.iter_mut().enumerate() {
            *x = unsafe { std::ptr::read_volatile(m.p.add(s + 60 + k)) } as f64;
        }
        t
    }
    /// 상태 n 번(시각 ns, 관절 틱 6) — 칸이 그새 바뀌면 None
    pub fn state(m: &Map, n: u64) -> Option<(i64, [f64; 6])> {
        let s = 64 + (n % STATE_SLOTS) as usize * 128;
        let s0 = m.atomic(s);
        if s0 != 2 * n {
            return None;
        }
        let t = m.i64(s + 8);
        let mut q = [0.0; 6];
        for (k, x) in q.iter_mut().enumerate() {
            *x = m.i16(s + 24 + 2 * k) as f64;
        }
        std::sync::atomic::fence(Ordering::Acquire);
        (m.atomic(s) == s0).then_some((t, q))
    }
    /// 사진 n 번: (발행 시각 ns, jpg, pos_at_frame 틱) — MJPEG 만, 칸이 그새 바뀌면 None
    pub fn frame(m: &Map, n: u64) -> Option<(i64, Vec<u8>, Option<[f64; 6]>)> {
        for slot in 0..FRAME_SLOTS as usize {
            let s = 64 + slot * 128;
            let s0 = m.atomic(s);
            if s0 != 2 * n {
                continue;
            }
            let (t_pub, bytes, fmt) = (m.i64(s + 24), m.u32(s + 40) as usize, unsafe { std::ptr::read_volatile(m.p.add(s + 48)) });
            if fmt != 0 || bytes == 0 || bytes > FRAME_SLOT_BYTES {
                return None;
            }
            let o = FRAME_DATA + slot * FRAME_SLOT_BYTES;
            let b = unsafe { std::slice::from_raw_parts(m.p.add(o), bytes) }.to_vec();
            let ok = unsafe { std::ptr::read_volatile(m.p.add(s + 49)) } != 0;
            let mut pos = [0.0; 6];
            for (k, x) in pos.iter_mut().enumerate() {
                *x = unsafe { std::ptr::read_volatile(m.p.add(s + 52 + 4 * k) as *const f32) } as f64;
            }
            std::sync::atomic::fence(Ordering::Acquire);
            return (m.atomic(s) == s0).then_some((t_pub, b, ok.then_some(pos)));
        }
        None
    }
    #[allow(dead_code)]
    pub fn wh(m: &Map, slot: usize) -> (u16, u16) {
        (m.u16(64 + slot * 128 + 44), m.u16(64 + slot * 128 + 46))
    }
}

fn mono_ns() -> i64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec * 1_000_000_000 + ts.tv_nsec
}
/// 단조 시계 ns → 유닉스 초(지금 두 시계 차이로)
fn mono_to_unix(t_ns: i64) -> f64 {
    now() - (mono_ns() - t_ns) as f64 * 1e-9
}

/// skillarm 공유 메모리가 살아 있으면 그것으로(관절 고리 전부 · 새 사진마다, 소켓 없음), 아니면 None
pub fn start_live_shm() -> Option<Arc<Live>> {
    let st = shm::Map::open("/skillarm_state", shm::STATE_MAGIC)?;
    let fr = shm::Map::open("/skillarm_frames", shm::FRAME_MAGIC)?;
    if !st.alive() || !fr.alive() {
        return None;
    }
    let live = Arc::new(Live::default());
    let l = live.clone();
    std::thread::Builder::new()
        .name("live-state-shm".into())
        .spawn(move || {
            let mut last = st.count();
            loop {
                let c = st.count();
                // 관절 고리(~500 Hz)를 100 Hz 로 솎아 1.5 s 를 둠(지연 보정 · 팔 이력에 충분)
                let mut n = last + 1;
                while n <= c {
                    if let Some((t, q)) = shm::state(&st, n) {
                        if q.iter().all(|&x| x >= 0.0) {
                            let tu = mono_to_unix(t);
                            let mut d = l.states.lock().unwrap();
                            if d.back().is_none_or(|b| tu - b.0 >= 0.01) {
                                d.push_back((tu, q.to_vec()));
                                while d.len() > 150 {
                                    d.pop_front();
                                }
                            }
                        }
                    }
                    n += 1;
                }
                last = c;
                if c > 0 {
                    *l.temp.lock().unwrap() = shm::temp(&st, c);
                }
                l.state_ok.store(st.alive(), std::sync::atomic::Ordering::Relaxed);
                std::thread::sleep(Duration::from_millis(5));
            }
        })
        .unwrap();
    let l = live.clone();
    std::thread::Builder::new()
        .name("live-camera-shm".into())
        .spawn(move || {
            let mut last = 0u64;
            let mut win = std::collections::VecDeque::new();
            loop {
                let c = fr.count();
                if c != last {
                    if let Some((t_pub, b, pos)) = shm::frame(&fr, c) {
                        *l.frame_pos.lock().unwrap() = pos;
                        // 사진 시각 = 발행 시각(소켓 경로의 도착 시각과 같은 뜻: 카메라 지연 0.23 s 보정을 그대로)
                        let t = mono_to_unix(t_pub);
                        *l.frame.lock().unwrap() = Some((t, Arc::new(b), c));
                        win.push_back(t);
                        while win.len() > 30 {
                            win.pop_front();
                        }
                        if win.len() > 1 {
                            *l.frame_fps.lock().unwrap() = (win.len() - 1) as f64 / (win.back().unwrap() - win.front().unwrap()).max(1e-3);
                        }
                    }
                    last = c;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        })
        .unwrap();
    Some(live)
}

/// 실시간 입력 녹화(`PAM_RECORD_DIR`): 실행 기록 형식(steps.jsonl + f_<번호>.jpg)으로 — `pam run --replay <폴더>` 로 같은 장면을 다시 넣을 수 있음.
/// 한 줄 = {"frame", "t"(사진 도착 유닉스 초), "state"(지연 보정한 관절 rad · 집게 0..1, 실시간이 쓴 값 그대로), "speed", "ticks"(그 관절 틱),
/// "pos_at_frame"(카메라 서버가 사진 시각에 맞춘 틱, 공유 메모리일 때)}. 쓰기는 따로 스레드(장면 고리를 막지 않음, 밀리면 버림)
pub struct Recorder {
    tx: std::sync::mpsc::SyncSender<(u64, f64, Arc<Vec<u8>>, [f64; 6], f64, Vec<f64>, Option<[f64; 6]>)>,
    pub dir: PathBuf,
}
impl Recorder {
    pub fn start(root: &Path) -> std::io::Result<Recorder> {
        let dir = root.join(format!("{}", now() as u64));
        std::fs::create_dir_all(&dir)?;
        let (tx, rx) = std::sync::mpsc::sync_channel::<(u64, f64, Arc<Vec<u8>>, [f64; 6], f64, Vec<f64>, Option<[f64; 6]>)>(64);
        let d = dir.clone();
        std::thread::Builder::new()
            .name("record".into())
            .spawn(move || {
                use std::io::Write;
                let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(d.join("steps.jsonl")) else { return };
                while let Ok((n, t, jpg, state, speed, ticks, pos)) = rx.recv() {
                    if std::fs::write(d.join(format!("f_{n:05}.jpg")), &jpg[..]).is_ok() {
                        let _ = writeln!(f, "{}", serde_json::json!({"frame": n, "t": t, "state": state, "speed": speed, "ticks": ticks, "pos_at_frame": pos}));
                    }
                }
            })?;
        Ok(Recorder { tx, dir })
    }
    pub fn push(&self, n: u64, t: f64, jpg: Arc<Vec<u8>>, state: [f64; 6], speed: f64, ticks: Vec<f64>, pos: Option<[f64; 6]>) {
        let _ = self.tx.try_send((n, t, jpg, state, speed, ticks, pos));
    }
}
