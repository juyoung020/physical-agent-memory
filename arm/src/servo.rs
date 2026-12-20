//! `pam-arm servo <포트> [--log <파일>]`: 실물 SO-101 서보 서버(STS3215 6 개, 1 Mbps). 팔을 움직이는 명령은 이 모듈 하나에서만 낸다.
//!
//! - 7755 상태(읽기): 요청 한 줄마다 `{"pos":[틱 6]}`. `{"cmd":"state","t":<초>}` 면 그 시각의 보간 틱(카메라가 사진 찍은 시각의 자세).
//! - 7757 동작: `{"keys":[[t 초, [틱 6]], ...], "torque_off_end": bool}` 한 줄 → 끝나면 `{"ok":..., "pos":[...]}` 한 줄.
//!   키 사이는 최소 저크로 50 Hz 마다 목표를 옮긴다. 목표–실제 차이 > 80 틱 또는 부하 > 600 이 세 번 이어지면 그 자리에 서고 남은 키를 버린다.
//!   집게 실행기는 `pam-arm drive` 와 같은 차례: 닫는 키에서 집게가 막혀 멈추면 23 틱 더 조이고 0.3 s 뒤 토크 상한 70 % 로 쥔다.
//!   끝에 팔 관절이 0.2 s 동안 3 틱 안으로 멈출 때까지(1.5 s 까지) 기다린다. torque_off_end 면 그 뒤 토크를 끈다(쉬는 자세에서는 끈다).
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// 서보 주소(STS3215 표): 토크 켬, 목표 위치, 속도 상한, 토크 상한, 현재 위치(위치 · 속도 · 부하 6 바이트)
const ADDR_TORQUE: u8 = 40;
const ADDR_GOAL: u8 = 42;
const ADDR_SPEED: u8 = 46;
const ADDR_TORQUE_LIMIT: u8 = 48;
const ADDR_POS: u8 = 56;
/// 충돌 정지: 목표–실제 틱 차이 · 부하(0–1000) 문턱, 이어진 횟수
const STOP_ERR: f64 = 80.0;
const STOP_LOAD: u16 = 600;
const STOP_N: u32 = 3;
/// 집게 실행기(틱): 닫기 키 = 실제 각보다 CLOSE_KEY 넘게 닫는 키, 이 키에서 MOVED 넘게 닫힌 뒤에만 막힘을 본다(출발 지연을 닿음으로 보지 않게),
/// 5 번 폴링 동안 STILL 안이고 명령이 LAG 넘게 아래면 닿음 → SQUEEZE 더 조이고 0.3 s 뒤 HOLD_FRAC 토크로 쥔다(명령 = 지금 − HOLD_STEP).
/// 쥔 각보다 RELEASE 넘게 여는 키면 놓음
const CLOSE_KEY: f64 = 100.0;
const MOVED: f64 = 20.0;
const STILL: u16 = 7;
const LAG: f64 = 13.0;
const SQUEEZE: f64 = 23.0;
const HOLD_STEP: f64 = 61.0;
const HOLD_FRAC: f64 = 0.7;
const RELEASE: f64 = 37.0;

fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

/// 직렬 포트(1 Mbps 8N1, 읽기 제한 20 ms)
struct Port {
    f: std::fs::File,
}

#[cfg(windows)]
mod win {
    use std::os::windows::io::AsRawHandle;
    #[repr(C)]
    #[derive(Default)]
    pub struct Dcb {
        pub len: u32,
        pub baud: u32,
        pub flags: u32,
        pub res: u16,
        pub xon_lim: u16,
        pub xoff_lim: u16,
        pub byte_size: u8,
        pub parity: u8,
        pub stop: u8,
        pub xon: i8,
        pub xoff: i8,
        pub err: i8,
        pub eof: i8,
        pub evt: i8,
        pub res1: u16,
    }
    #[repr(C)]
    pub struct Timeouts {
        pub interval: u32,
        pub total_mul: u32,
        pub total_const: u32,
        pub w_mul: u32,
        pub w_const: u32,
    }
    unsafe extern "system" {
        fn GetCommState(h: *mut core::ffi::c_void, d: *mut Dcb) -> i32;
        fn SetCommState(h: *mut core::ffi::c_void, d: *const Dcb) -> i32;
        fn BuildCommDCBA(s: *const u8, d: *mut Dcb) -> i32;
        fn SetCommTimeouts(h: *mut core::ffi::c_void, t: *const Timeouts) -> i32;
        fn PurgeComm(h: *mut core::ffi::c_void, f: u32) -> i32;
    }
    pub fn setup(f: &std::fs::File) -> Result<(), String> {
        let h = f.as_raw_handle();
        let mut d = Dcb { len: std::mem::size_of::<Dcb>() as u32, ..Default::default() };
        unsafe {
            if GetCommState(h, &mut d) == 0 || BuildCommDCBA(c"baud=1000000 parity=N data=8 stop=1".as_ptr() as *const u8, &mut d) == 0 || SetCommState(h, &d) == 0 {
                return Err("직렬 포트 설정 실패(SetCommState)".into());
            }
            let t = Timeouts { interval: 0, total_mul: 0, total_const: 20, w_mul: 0, w_const: 50 };
            if SetCommTimeouts(h, &t) == 0 {
                return Err("직렬 포트 시간 제한 설정 실패".into());
            }
        }
        Ok(())
    }
    /// 받기 버퍼 비우기
    pub fn purge(f: &std::fs::File) {
        unsafe {
            PurgeComm(f.as_raw_handle(), 0x0008);
        }
    }
}

impl Port {
    #[cfg(windows)]
    fn open(name: &str) -> Result<Port, String> {
        let path = if name.starts_with(r"\\.\") { name.to_string() } else { format!(r"\\.\{name}") };
        let f = std::fs::OpenOptions::new().read(true).write(true).open(&path).map_err(|e| format!("{name}: {e}"))?;
        win::setup(&f)?;
        Ok(Port { f })
    }
    #[cfg(not(windows))]
    fn open(name: &str) -> Result<Port, String> {
        // 리눅스: stty 로 1 Mbps raw 를 맞춘 뒤 연다(읽기 제한 VTIME 0.1 s)
        let ok = std::process::Command::new("stty").args(["-F", name, "1000000", "raw", "-echo", "min", "0", "time", "1"]).status().map_err(|e| format!("stty: {e}"))?;
        if !ok.success() {
            return Err(format!("{name}: stty 실패"));
        }
        let f = std::fs::OpenOptions::new().read(true).write(true).open(name).map_err(|e| format!("{name}: {e}"))?;
        Ok(Port { f })
    }
    fn purge(&mut self) {
        #[cfg(windows)]
        win::purge(&self.f);
    }
    fn read_n(&mut self, n: usize) -> Vec<u8> {
        let mut out = vec![0u8; n];
        let mut got = 0;
        let t0 = Instant::now();
        while got < n && t0.elapsed() < Duration::from_millis(30) {
            match self.f.read(&mut out[got..]) {
                Ok(0) => {}
                Ok(k) => got += k,
                Err(_) => break,
            }
        }
        out.truncate(got);
        out
    }
}

/// 서보 줄(Feetech SCS 꾸러미: FF FF id 길이 명령 인자 체크섬)
struct Bus {
    p: Port,
}

impl Bus {
    fn pkt(id: u8, inst: u8, params: &[u8]) -> Vec<u8> {
        let mut p = vec![0xFF, 0xFF, id, params.len() as u8 + 2, inst];
        p.extend_from_slice(params);
        let sum: u32 = p[2..].iter().map(|&x| x as u32).sum();
        p.push(!(sum as u8));
        p
    }
    fn read(&mut self, id: u8, addr: u8, n: u8) -> Option<Vec<u8>> {
        self.p.purge();
        self.p.f.write_all(&Self::pkt(id, 0x02, &[addr, n])).ok()?;
        let r = self.p.read_n(6 + n as usize);
        (r.len() == 6 + n as usize && r[2] == id).then(|| r[5..5 + n as usize].to_vec())
    }
    fn write(&mut self, id: u8, addr: u8, data: &[u8]) {
        self.p.purge();
        let mut a = vec![addr];
        a.extend_from_slice(data);
        let _ = self.p.f.write_all(&Self::pkt(id, 0x03, &a));
        let _ = self.p.read_n(6);
    }
    fn sync_goal(&mut self, ticks: &[f64; 6]) {
        let mut a = vec![ADDR_GOAL, 2];
        for (i, &t) in ticks.iter().enumerate() {
            let t = t.round().clamp(0.0, 4095.0) as u16;
            a.extend_from_slice(&[i as u8 + 1, (t & 0xFF) as u8, (t >> 8) as u8]);
        }
        let _ = self.p.f.write_all(&Self::pkt(0xFE, 0x83, &a));
    }
    /// 여섯 서보의 위치 · 부하(0–1000)
    fn read_all(&mut self) -> Option<([u16; 6], [u16; 6])> {
        let (mut pos, mut load) = ([0u16; 6], [0u16; 6]);
        for id in 1..=6u8 {
            let r = self.read(id, ADDR_POS, 6)?;
            pos[id as usize - 1] = r[0] as u16 | (r[1] as u16) << 8;
            load[id as usize - 1] = (r[4] as u16 | (r[5] as u16) << 8) & 0x3FF;
        }
        Some((pos, load))
    }
    fn torque_limit(&mut self, frac: f64) {
        let v = (1000.0 * frac) as u16;
        self.write(6, ADDR_TORQUE_LIMIT, &[(v & 0xFF) as u8, (v >> 8) as u8]);
    }
}

/// 집게 실행기 상태
#[derive(Clone, Copy, PartialEq)]
enum Phase {
    Free,
    Squeeze(f64, Instant),
    Hold(f64),
}

struct Shared {
    bus: Mutex<Bus>,
    /// 마지막 읽은 (위치, 부하)와 최근 4 s 자세(시각, 틱)
    cur: Mutex<Option<([u16; 6], [u16; 6])>>,
    ring: Mutex<VecDeque<(f64, [u16; 6])>>,
    log: Mutex<std::fs::File>,
    grip: Mutex<(Phase, VecDeque<u16>)>,
}

impl Shared {
    fn log(&self, s: &str) {
        let _ = writeln!(self.log.lock().unwrap(), "{:.3} {s}", now());
    }
    fn read(&self) -> Option<([u16; 6], [u16; 6])> {
        let r = self.bus.lock().unwrap().read_all();
        if let Some((p, _)) = r {
            *self.cur.lock().unwrap() = r;
            let mut g = self.ring.lock().unwrap();
            g.push_back((now(), p));
            while g.len() > 200 {
                g.pop_front();
            }
        }
        r
    }
    /// 시각 t 의 자세(앞뒤 읽기 사이 보간)
    fn state_at(&self, t: f64) -> Option<[f64; 6]> {
        let g = self.ring.lock().unwrap();
        let mut prev: Option<&(f64, [u16; 6])> = None;
        for e in g.iter() {
            if e.0 >= t {
                return Some(match prev {
                    Some(p) if e.0 > p.0 => {
                        let a = (t - p.0) / (e.0 - p.0);
                        std::array::from_fn(|k| p.1[k] as f64 + a * (e.1[k] as f64 - p.1[k] as f64))
                    }
                    _ => e.1.map(|x| x as f64),
                });
            }
            prev = Some(e);
        }
        prev.map(|p| p.1.map(|x| x as f64))
    }
    /// 집게 명령 g5(틱)를 실행기에 거쳐 낸다. p5 = 지금 집게, closing = 닫기 키, a5 = 이 키 시작 때 실제 집게
    fn grip_exec(&self, g5: f64, p5: u16, closing: bool, a5: f64) -> f64 {
        let mut st = self.grip.lock().unwrap();
        let p = p5 as f64;
        match st.0 {
            Phase::Free => {
                st.1.push_back(p5);
                while st.1.len() > 5 {
                    st.1.pop_front();
                }
                let still = st.1.len() == 5 && st.1.iter().max().unwrap() - st.1.iter().min().unwrap() < STILL;
                if closing && a5 - p > MOVED && still && g5 < p - LAG {
                    st.0 = Phase::Squeeze(p, Instant::now());
                    st.1.clear();
                    drop(st);
                    self.log(&format!("gripper_contact {p5}"));
                }
                g5
            }
            Phase::Squeeze(ac, _) | Phase::Hold(ac) if g5 > ac + RELEASE => {
                let was_hold = matches!(st.0, Phase::Hold(_));
                st.0 = Phase::Free;
                st.1.clear();
                drop(st);
                if was_hold {
                    self.bus.lock().unwrap().torque_limit(1.0);
                }
                self.log("gripper_release");
                g5
            }
            Phase::Squeeze(ac, t0) => {
                if t0.elapsed() >= Duration::from_millis(300) {
                    st.0 = Phase::Hold(ac);
                    drop(st);
                    self.bus.lock().unwrap().torque_limit(HOLD_FRAC);
                    self.log(&format!("gripper_hold {p5}"));
                }
                g5.max(ac - SQUEEZE)
            }
            Phase::Hold(_) => g5.max(p - HOLD_STEP),
        }
    }
    fn set_goal(&self, g: &[f64; 6]) {
        self.bus.lock().unwrap().sync_goal(g);
    }

    /// 키 실행(위 모듈 설명)
    fn run_keys(&self, keys: &[(f64, [f64; 6])], torque_off: bool) -> Value {
        let Some((p0, _)) = self.read() else { return json!({"ok": false, "why": "read fail"}) };
        {
            let mut b = self.bus.lock().unwrap();
            for id in 1..=6u8 {
                b.write(id, ADDR_SPEED, &[0, 0]);
                let t = p0[id as usize - 1];
                b.write(id, ADDR_GOAL, &[(t & 0xFF) as u8, (t >> 8) as u8]);
                b.write(id, ADDR_TORQUE, &[1]);
            }
        }
        let mut start = p0.map(|x| x as f64);
        let (mut t_prev, mut bad) = (0.0, 0u32);
        let t0 = Instant::now();
        let mut out = json!({"ok": true});
        for (k, (tk, tgt)) in keys.iter().enumerate() {
            let dur = tk - t_prev;
            let a5 = self.cur.lock().unwrap().map_or(start[5], |c| c.0[5] as f64);
            let closing = tgt[5] < a5 - CLOSE_KEY;
            loop {
                let el = t0.elapsed().as_secs_f64() - t_prev;
                let a = if dur > 0.0 { (el / dur).clamp(0.0, 1.0) } else { 1.0 };
                let m = a * a * a * (10.0 - 15.0 * a + 6.0 * a * a);
                let mut g: [f64; 6] = std::array::from_fn(|i| start[i] + m * (tgt[i] - start[i]));
                if let Some(c) = *self.cur.lock().unwrap() {
                    g[5] = self.grip_exec(g[5], c.0[5], closing, a5);
                }
                self.set_goal(&g);
                if let Some((p, l)) = self.read() {
                    let err = (0..5).map(|i| (g[i] - p[i] as f64).abs()).fold(0.0, f64::max);
                    let lmax = l[..5].iter().copied().max().unwrap_or(0);
                    bad = if err > STOP_ERR || lmax > STOP_LOAD { bad + 1 } else { 0 };
                    if bad >= STOP_N {
                        self.set_goal(&p.map(|x| x as f64));
                        let why = format!("collision stop key {k} err {err:.0} load {lmax} per-joint err {:?} load {:?}", (0..6).map(|i| (g[i] - p[i] as f64).round() as i32).collect::<Vec<_>>(), l);
                        self.log(&why);
                        return json!({"ok": false, "why": why, "pos": p});
                    }
                }
                if a >= 1.0 {
                    break;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            start = *tgt;
            t_prev = *tk;
            self.log(&format!("key {k} reached {:?}", self.cur.lock().unwrap().map(|c| c.0)));
        }
        // 정착
        let t1 = Instant::now();
        let (mut last, mut still0): (Option<[u16; 6]>, Option<Instant>) = (None, None);
        while t1.elapsed() < Duration::from_millis(1500) {
            if matches!(self.grip.lock().unwrap().0, Phase::Hold(_)) {
                if let (Some(c), Some(k)) = (*self.cur.lock().unwrap(), keys.last()) {
                    let mut g = k.1;
                    g[5] = self.grip_exec(g[5], c.0[5], false, c.0[5] as f64);
                    self.set_goal(&g);
                }
            }
            if let Some((p, _)) = self.read() {
                if last.is_some_and(|l| (0..5).all(|i| (p[i] as i32 - l[i] as i32).abs() <= 3)) {
                    let s0 = *still0.get_or_insert_with(Instant::now);
                    if s0.elapsed() >= Duration::from_millis(200) {
                        break;
                    }
                } else {
                    still0 = None;
                }
                last = Some(p);
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        if torque_off {
            let mut b = self.bus.lock().unwrap();
            for id in 1..=6u8 {
                b.write(id, ADDR_TORQUE, &[0]);
            }
            b.torque_limit(1.0);
            drop(b);
            let mut g = self.grip.lock().unwrap();
            g.0 = Phase::Free;
            g.1.clear();
        }
        out["pos"] = json!(self.cur.lock().unwrap().map(|c| c.0));
        out
    }
}

fn serve(port: u16, sh: Arc<Shared>, h: fn(&Shared, TcpStream)) -> Result<(), String> {
    let l = TcpListener::bind(("127.0.0.1", port)).map_err(|e| format!("127.0.0.1:{port}: {e}"))?;
    std::thread::spawn(move || {
        for c in l.incoming().flatten() {
            let sh = sh.clone();
            std::thread::spawn(move || h(&sh, c));
        }
    });
    Ok(())
}

fn h_state(sh: &Shared, c: TcpStream) {
    let mut w = match c.try_clone() {
        Ok(w) => w,
        Err(_) => return,
    };
    for line in BufReader::new(c).lines().map_while(Result::ok) {
        let req: Value = serde_json::from_str(&line).unwrap_or(Value::Null);
        let pos: Value = match req["t"].as_f64() {
            Some(t) => json!(sh.state_at(t)),
            None => json!(sh.cur.lock().unwrap().map_or([2047u16; 6], |c| c.0)),
        };
        if writeln!(w, "{}", json!({"pos": pos})).is_err() {
            return;
        }
    }
}

fn h_move(sh: &Shared, c: TcpStream) {
    let mut w = match c.try_clone() {
        Ok(w) => w,
        Err(_) => return,
    };
    for line in BufReader::new(c).lines().map_while(Result::ok) {
        let req: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(e) => {
                let _ = writeln!(w, "{}", json!({"ok": false, "why": format!("json: {e}")}));
                continue;
            }
        };
        let keys: Option<Vec<(f64, [f64; 6])>> = req["keys"].as_array().map(|ks| {
            ks.iter()
                .filter_map(|k| {
                    let t = k.get(0)?.as_f64()?;
                    let q = k.get(1)?.as_array()?;
                    (q.len() == 6).then(|| (t, std::array::from_fn(|i| q[i].as_f64().unwrap_or(2047.0))))
                })
                .collect()
        });
        let res = match keys {
            Some(k) if !k.is_empty() => sh.run_keys(&k, req["torque_off_end"].as_bool().unwrap_or(false)),
            _ => json!({"ok": false, "why": "keys 없음"}),
        };
        sh.log(&format!("move {res}"));
        if writeln!(w, "{res}").is_err() {
            return;
        }
    }
}

pub fn run(v: &[String]) -> Result<(), String> {
    let port = v.get(1).ok_or("pam-arm servo <직렬 포트(예: COM12)> [--log <파일>]")?;
    let log_path = v.iter().position(|x| x == "--log").and_then(|i| v.get(i + 1)).cloned().unwrap_or_else(|| "data/servo.log".into());
    if let Some(d) = std::path::Path::new(&log_path).parent() {
        let _ = std::fs::create_dir_all(d);
    }
    let log = std::fs::OpenOptions::new().create(true).append(true).open(&log_path).map_err(|e| format!("{log_path}: {e}"))?;
    let sh = Arc::new(Shared {
        bus: Mutex::new(Bus { p: Port::open(port)? }),
        cur: Mutex::new(None),
        ring: Mutex::new(VecDeque::new()),
        log: Mutex::new(log),
        grip: Mutex::new((Phase::Free, VecDeque::new())),
    });
    sh.read().ok_or("서보 6 개를 읽지 못함(전원 · 포트 · ID 1–6 확인)")?;
    // 서보마다 제어 레지스터(읽기만): 최대 토크 16, P 21, D 22, I 23, 데드밴드 26 · 27, 가속 41. 시뮬 서보 모델을 맞출 때 쓴다
    {
        let mut b = sh.bus.lock().unwrap();
        let regs: Vec<Value> = (1..=6u8)
            .map(|id| {
                let mut r = |a: u8, n: u8| b.read(id, a, n).map(|v| if n == 2 { v[0] as u32 | (v[1] as u32) << 8 } else { v[0] as u32 });
                json!({"id": id, "max_torque": r(16, 2), "p": r(21, 1), "d": r(22, 1), "i": r(23, 1), "cw_dead": r(26, 1), "ccw_dead": r(27, 1), "acc": r(41, 1)})
            })
            .collect();
        drop(b);
        sh.log(&format!("registers {}", json!(regs)));
        eprintln!("서보 레지스터: {}", json!(regs));
    }
    serve(7755, sh.clone(), h_state)?;
    serve(7757, sh.clone(), h_move)?;
    sh.log("servo ready");
    eprintln!("서보 서버: {port} · 상태 127.0.0.1:7755 · 동작 127.0.0.1:7757 · 로그 {log_path}");
    // 50 Hz 폴링(동작 중에는 run_keys 가 읽는다: 잠금으로 줄 하나를 나눠 씀)
    loop {
        sh.read();
        std::thread::sleep(Duration::from_millis(20));
    }
}
