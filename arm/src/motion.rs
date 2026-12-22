//! 서보 쪽 동작 실행기 한 곳: 실물 서보 서버(`servo.rs`, 직렬 STS3215)와 쌍둥이 팔(`twin.rs`, 물리)이 같은 코드를 탄다.
//! 둘이 다른 것은 서보 줄([`Bus`]) 하나뿐이다.
//!
//! - 상태 포트(읽기): 요청 한 줄마다 `{"pos":[틱 6], "load":[부하 6]}`(부하 0–1000). `{"cmd":"state","t":<초>}` 면 그 시각의 보간 틱(카메라가 사진 찍은 시각의 자세).
//!   동작 요청이 `"hold_id"`(쥐려는 · 들고 있는 기억 물체 번호, `pam-arm move`)를 실었으면 그 요청이 도는 동안 두 답 모두 `"hold_id"` 를 함께 준다
//!   (`--live` 가 쥠 신호에 실어 지도가 그 물체를 든 것으로 잡게).
//! - 동작 포트: `{"keys":[[t 초, [틱 6]], ...], "torque_off_end": bool}` 한 줄 → 끝나면 `{"ok":..., "pos":[...]}` 한 줄.
//!   키 사이는 최소 저크로 50 Hz 마다 목표를 옮긴다. 목표–실제 차이 > 80 틱 또는 부하 > 600 이 세 번 이어지면 그 자리에 서고 남은 키를 버린다.
//!   집게 실행기는 `pam-arm drive` 와 같은 차례: 닫는 키에서 집게가 막혀 멈추면 23 틱 더 조이고 0.3 s 뒤 토크 상한 70 % 로 쥔다.
//!   끝에 팔 관절이 0.2 s 동안 3 틱 안으로 멈출 때까지(1.5 s 까지) 기다린다. torque_off_end 면 그 뒤 토크를 끈다(쉬는 자세에서는 끈다).
//! - 동작 포트 흐름: `{"stream":[[틱 6], ...], "dt": 0.02, "torque_off_end": bool}` 한 줄 → 같은 답. 첫 줄 = 지금 자리(80 틱 넘게 다르면 거절),
//!   명령 k 를 (k−1)·dt ~ k·dt 초에 그대로 건다(보간 없음: `plan pick` 물리가 받은 50 Hz 명령 그대로, `pam-arm pick-real`).
//!   닫는 흐름(마지막 집게 명령이 시작 때 집게보다 100 틱 넘게 닫힘)에서 집게 실행기가 닿음을 본다. 충돌 정지 · 정착은 키와 같다.
//! - 동작 기록([`Arm::trace_to`] 폴더가 있으면, `pam-arm sysid` 가 읽는다): 요청마다 `<유닉스 ms>.jsonl`, 답의 "trace". 첫 줄 = 요청(시작 틱 · keys 또는 stream · 레지스터),
//!   그다음 목표를 걸 때마다 {tc 건 시각 s, cmd 건 틱 6, tr 읽은 시각 s(읽기 가운데), read 틱 6, load 부하 6(0–1000), grip 집게 실행기 상태}, 정착도 같이, 끝 줄 = 답.
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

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
pub const HOLD_FRAC: f64 = 0.7;
const RELEASE: f64 = 37.0;
/// 폴링 · 목표 갱신 주기(50 Hz)
const POLL: Duration = Duration::from_millis(20);

/// 서보 줄: 여섯 서보(ID 1–6, 6 = 집게)를 읽고 쓰는 방법. 실물 = 직렬 STS3215, 쌍둥이 = 물리 세계
pub trait Bus: Send {
    /// 여섯 서보의 위치(틱) · 부하(0–1000, 최대 토크의 천분율)
    fn read_all(&mut self) -> Option<([u16; 6], [u16; 6])>;
    /// 목표 위치(틱) 여섯을 한 번에
    fn sync_goal(&mut self, g: &[u16; 6]);
    /// 동작 시작: 속도 상한 없음, 목표 = at, 토크 켬
    fn enable(&mut self, at: &[u16; 6]);
    /// 모든 서보 토크 끔
    fn disable(&mut self);
    /// 집게(6 번) 토크 상한(최대 토크의 몫)
    fn grip_limit(&mut self, frac: f64);
}

/// 집게 실행기 상태
#[derive(Clone, Copy, PartialEq, Debug)]
enum Phase {
    Free,
    Squeeze(f64, Instant),
    Hold(f64),
}

pub fn now() -> f64 {
    crate::source::now()
}

/// 서보 서버 하나: 서보 줄 + 마지막 읽은 값 · 최근 자세 고리 · 집게 실행기 · 기록 파일
pub struct Arm<B: Bus> {
    bus: Mutex<B>,
    /// 마지막 읽은 (위치, 부하)와 최근 4 s 자세(시각, 틱)
    cur: Mutex<Option<([u16; 6], [u16; 6])>>,
    ring: Mutex<VecDeque<(f64, [u16; 6])>>,
    log: Mutex<std::fs::File>,
    grip: Mutex<(Phase, VecDeque<u16>)>,
    /// 동작 기록 폴더(없으면 기록하지 않음)와 기록 첫 줄에 넣을 서보 레지스터
    trace: Mutex<(Option<std::path::PathBuf>, Value)>,
    /// 지금 도는 동작 요청이 실은 hold_id(쥐려는 · 들고 있는 기억 물체 번호)
    hold_id: Mutex<Option<u64>>,
}

/// 키 사이 최소 저크 보간: 구간 안 비율 a(0–1) → 옮겨 간 비율
pub fn minjerk(a: f64) -> f64 {
    a * a * a * (10.0 - 15.0 * a + 6.0 * a * a)
}

/// 키 요청의 목표(틱): 시작 틱 p0 에서 키마다 앞 키 목표 → 이 키 목표를 [앞 키 시각, 이 키 시각] 동안 최소 저크로([`Arm::run_keys`] 와 같은 식)
pub fn goal_at(p0: &[f64; 6], keys: &[(f64, [f64; 6])], t: f64) -> [f64; 6] {
    let (mut start, mut t_prev) = (*p0, 0.0);
    for (tk, tgt) in keys {
        if t < *tk {
            let a = if tk - t_prev > 0.0 { ((t - t_prev) / (tk - t_prev)).clamp(0.0, 1.0) } else { 1.0 };
            let m = minjerk(a);
            return std::array::from_fn(|i| start[i] + m * (tgt[i] - start[i]));
        }
        start = *tgt;
        t_prev = *tk;
    }
    start
}

/// 목표(틱, 소수) → 서보가 받는 정수 틱(0–4095)
fn goal_ticks(g: &[f64; 6]) -> [u16; 6] {
    g.map(|t| t.round().clamp(0.0, 4095.0) as u16)
}

/// 동작 하나의 기록 파일(모듈 설명)
struct Trace {
    path: std::path::PathBuf,
    w: Option<std::io::BufWriter<std::fs::File>>,
    t0: Instant,
}

impl Trace {
    fn open(dir: Option<&std::path::Path>, head: Value) -> Trace {
        let path = dir.map_or_else(Default::default, |d| d.join(format!("{}.jsonl", (now() * 1000.0) as u64)));
        let w = dir.and_then(|d| std::fs::create_dir_all(d).ok()).and_then(|_| std::fs::File::create(&path).ok()).map(std::io::BufWriter::new);
        let mut t = Trace { path, w, t0: Instant::now() };
        t.line(&head);
        t
    }
    fn line(&mut self, v: &Value) {
        if let Some(w) = &mut self.w {
            let _ = writeln!(w, "{v}");
        }
    }
    fn t(&self) -> f64 {
        self.t0.elapsed().as_secs_f64()
    }
    /// 목표 한 번: 건 시각 · 틱, 읽은 시각(읽기 가운데) · 틱 · 부하, 집게 실행기 상태
    fn row(&mut self, tc: f64, cmd: &[u16; 6], tr: f64, read: &([u16; 6], [u16; 6]), grip: Phase) {
        if self.w.is_none() {
            return;
        }
        let g = match grip {
            Phase::Free => "free",
            Phase::Squeeze(..) => "squeeze",
            Phase::Hold(_) => "hold",
        };
        self.line(&json!({"tc": (tc * 1e4).round() / 1e4, "cmd": cmd, "tr": (tr * 1e4).round() / 1e4, "read": read.0, "load": read.1, "grip": g}));
    }
    /// 끝 줄(답)을 쓰고 닫아 답에 경로를 단다
    fn close(mut self, mut answer: Value) -> Value {
        self.line(&json!({"end": answer}));
        if let Some(w) = self.w.take() {
            if w.into_inner().ok().and_then(|f| f.sync_all().ok()).is_some() {
                answer["trace"] = json!(self.path.to_string_lossy());
            }
        }
        answer
    }
}

impl<B: Bus + 'static> Arm<B> {
    pub fn new(bus: B, log: std::fs::File) -> Arc<Arm<B>> {
        Arc::new(Arm {
            bus: Mutex::new(bus),
            cur: Mutex::new(None),
            ring: Mutex::new(VecDeque::new()),
            log: Mutex::new(log),
            grip: Mutex::new((Phase::Free, VecDeque::new())),
            trace: Mutex::new((None, Value::Null)),
            hold_id: Mutex::new(None),
        })
    }

    /// 동작 요청마다 dir 에 기록(모듈 설명), 첫 줄에 서보 레지스터 regs
    pub fn trace_to(&self, dir: std::path::PathBuf, regs: Value) {
        *self.trace.lock().unwrap() = (Some(dir), regs);
    }

    fn open_trace(&self, mut head: Value) -> Trace {
        let t = self.trace.lock().unwrap();
        head["registers"] = t.1.clone();
        head["unix"] = json!(now());
        Trace::open(t.0.as_deref(), head)
    }

    /// 서보 줄을 직접 쓸 때(실물 서버가 시작할 때 레지스터를 읽는 것)
    pub fn bus(&self) -> MutexGuard<'_, B> {
        self.bus.lock().unwrap()
    }

    pub fn log(&self, s: &str) {
        let _ = writeln!(self.log.lock().unwrap(), "{:.3} {s}", now());
    }

    /// 여섯 서보를 읽어 마지막 값 · 자세 고리에 넣는다
    pub fn read(&self) -> Option<([u16; 6], [u16; 6])> {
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
                    self.bus.lock().unwrap().grip_limit(1.0);
                }
                self.log("gripper_release");
                g5
            }
            Phase::Squeeze(ac, t0) => {
                if t0.elapsed() >= Duration::from_millis(300) {
                    st.0 = Phase::Hold(ac);
                    drop(st);
                    self.bus.lock().unwrap().grip_limit(HOLD_FRAC);
                    self.log(&format!("gripper_hold {p5}"));
                }
                g5.max(ac - SQUEEZE)
            }
            Phase::Hold(_) => g5.max(p - HOLD_STEP),
        }
    }

    fn set_goal(&self, g: &[f64; 6]) {
        self.bus.lock().unwrap().sync_goal(&goal_ticks(g));
    }

    /// 읽고 기록에 한 줄(목표 cmd 를 tc 에 건 뒤)
    fn read_traced(&self, tr: &mut Trace, tc: f64, cmd: &[f64; 6]) -> Option<([u16; 6], [u16; 6])> {
        let r0 = tr.t();
        let r = self.read()?;
        tr.row(tc, &goal_ticks(cmd), 0.5 * (r0 + tr.t()), &r, self.grip.lock().unwrap().0);
        Some(r)
    }

    /// 목표 g 를 걸고 읽어 충돌 정지를 본다(목표–실제 > STOP_ERR 또는 부하 > STOP_LOAD 가 STOP_N 번 이어짐). 멈췄으면 답 JSON
    fn guard(&self, g: &[f64; 6], bad: &mut u32, at: &str, tr: &mut Trace) -> Option<Value> {
        let tc = tr.t();
        self.set_goal(g);
        let (p, l) = self.read_traced(tr, tc, g)?;
        let err = (0..5).map(|i| (g[i] - p[i] as f64).abs()).fold(0.0, f64::max);
        let lmax = l[..5].iter().copied().max().unwrap_or(0);
        *bad = if err > STOP_ERR || lmax > STOP_LOAD { *bad + 1 } else { 0 };
        if *bad < STOP_N {
            return None;
        }
        self.set_goal(&p.map(|x| x as f64));
        let why = format!("collision stop {at} err {err:.0} load {lmax} per-joint err {:?} load {:?}", (0..6).map(|i| (g[i] - p[i] as f64).round() as i32).collect::<Vec<_>>(), l);
        self.log(&why);
        Some(json!({"ok": false, "why": why, "pos": p}))
    }

    /// 키 실행(모듈 설명)
    pub fn run_keys(&self, keys: &[(f64, [f64; 6])], torque_off: bool) -> Value {
        let Some((p0, _)) = self.read() else { return json!({"ok": false, "why": "read fail"}) };
        self.bus.lock().unwrap().enable(&p0);
        let mut tr = self.open_trace(json!({"start": p0, "keys": keys, "torque_off_end": torque_off}));
        let mut start = p0.map(|x| x as f64);
        let (mut t_prev, mut bad) = (0.0, 0u32);
        let t0 = tr.t0;
        for (k, (tk, tgt)) in keys.iter().enumerate() {
            let dur = tk - t_prev;
            let a5 = self.cur.lock().unwrap().map_or(start[5], |c| c.0[5] as f64);
            let closing = tgt[5] < a5 - CLOSE_KEY;
            loop {
                let el = t0.elapsed().as_secs_f64() - t_prev;
                let a = if dur > 0.0 { (el / dur).clamp(0.0, 1.0) } else { 1.0 };
                let m = minjerk(a);
                let mut g: [f64; 6] = std::array::from_fn(|i| start[i] + m * (tgt[i] - start[i]));
                if let Some(c) = *self.cur.lock().unwrap() {
                    g[5] = self.grip_exec(g[5], c.0[5], closing, a5);
                }
                if let Some(stop) = self.guard(&g, &mut bad, &format!("key {k}"), &mut tr) {
                    return tr.close(stop);
                }
                if a >= 1.0 {
                    break;
                }
                std::thread::sleep(POLL);
            }
            start = *tgt;
            t_prev = *tk;
            self.log(&format!("key {k} reached {:?}", self.cur.lock().unwrap().map(|c| c.0)));
        }
        self.finish(keys.last().map(|k| k.1), torque_off, tr)
    }

    /// 50 Hz 명령 흐름 실행(모듈 설명): qs[0] = 시작(지금 자리와 STOP_ERR 안), 명령 k 를 (k−1)·dt ~ k·dt 초 동안 그대로 건다
    /// (`plan pick` 물리가 받은 0 차 유지 명령 그대로, 보간 없음). 닫는 흐름 = 마지막 집게 명령이 시작 때 실제 집게보다 CLOSE_KEY 넘게 닫힌 흐름
    pub fn run_stream(&self, qs: &[[f64; 6]], dt: f64, torque_off: bool) -> Value {
        let Some((p0, _)) = self.read() else { return json!({"ok": false, "why": "read fail"}) };
        let p0f = p0.map(|x| x as f64);
        let gap = (0..5).map(|i| (qs[0][i] - p0f[i]).abs()).fold(0.0, f64::max);
        if gap > STOP_ERR {
            return json!({"ok": false, "why": format!("stream start is {gap:.0} ticks from the current pose"), "pos": p0});
        }
        self.bus.lock().unwrap().enable(&p0);
        let mut tr = self.open_trace(json!({"start": p0, "stream": qs, "dt": dt, "torque_off_end": torque_off}));
        let (a5, n) = (p0f[5], qs.len());
        let closing = qs[n - 1][5] < a5 - CLOSE_KEY;
        let mut bad = 0u32;
        let t0 = tr.t0;
        loop {
            let e = t0.elapsed().as_secs_f64();
            let k = ((e / dt).floor() as usize + 1).min(n - 1);
            let mut g = qs[k];
            if let Some(c) = *self.cur.lock().unwrap() {
                g[5] = self.grip_exec(g[5], c.0[5], closing, a5);
            }
            if let Some(stop) = self.guard(&g, &mut bad, &format!("sample {k}/{n}"), &mut tr) {
                return tr.close(stop);
            }
            let next = k as f64 * dt;
            if k == n - 1 {
                // 마지막 명령을 제 몫(dt)만큼 건 뒤 끝
                let rest = next - t0.elapsed().as_secs_f64();
                if rest > 0.0 {
                    std::thread::sleep(Duration::from_secs_f64(rest));
                }
                break;
            }
            std::thread::sleep(Duration::from_secs_f64((next - t0.elapsed().as_secs_f64()).max(0.001)));
        }
        self.log(&format!("stream {n} samples done {:?}", self.cur.lock().unwrap().map(|c| c.0)));
        self.finish(Some(qs[n - 1]), torque_off, tr)
    }

    /// 끝: 정착(팔 관절이 0.2 s 동안 3 틱 안, 1.5 s 까지; 쥐고 있으면 실행기가 계속 쥔다) · torque_off 면 토크 끔 · 답
    fn finish(&self, goal: Option<[f64; 6]>, torque_off: bool, mut tr: Trace) -> Value {
        let mut out = json!({"ok": true});
        let t1 = Instant::now();
        let (mut last, mut still0): (Option<[u16; 6]>, Option<Instant>) = (None, None);
        // 기록용: 지금 걸린 목표(쥐고 있으면 실행기가 바꾼 것)
        let mut g = goal.unwrap_or_default();
        while t1.elapsed() < Duration::from_millis(1500) {
            if matches!(self.grip.lock().unwrap().0, Phase::Hold(_)) {
                if let (Some(c), Some(k)) = (*self.cur.lock().unwrap(), goal) {
                    g = k;
                    g[5] = self.grip_exec(g[5], c.0[5], false, c.0[5] as f64);
                    self.set_goal(&g);
                }
            }
            let tc = tr.t();
            if let Some((p, _)) = self.read_traced(&mut tr, tc, &g) {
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
            std::thread::sleep(POLL);
        }
        if torque_off {
            let mut b = self.bus.lock().unwrap();
            b.disable();
            b.grip_limit(1.0);
            drop(b);
            let mut g = self.grip.lock().unwrap();
            g.0 = Phase::Free;
            g.1.clear();
        }
        out["pos"] = json!(self.cur.lock().unwrap().map(|c| c.0));
        tr.close(out)
    }

    /// 상태 · 동작 포트를 연다(주소 = host:port, 이 컴퓨터 안에서만 받도록 127.0.0.1 을 쓴다)
    pub fn serve(self: &Arc<Self>, state: &str, motion: &str) -> Result<(), String> {
        let sh = self.clone();
        listen(state, move |c| sh.h_state(c))?;
        let sh = self.clone();
        listen(motion, move |c| sh.h_move(c))
    }

    /// 50 Hz 폴링(동작 중에는 run_keys 가 읽는다: 잠금으로 줄 하나를 나눠 씀)
    pub fn poll_forever(&self) -> ! {
        loop {
            self.read();
            std::thread::sleep(POLL);
        }
    }

    fn h_state(&self, c: TcpStream) {
        let Ok(mut w) = c.try_clone() else { return };
        for line in BufReader::new(c).lines().map_while(Result::ok) {
            let req: Value = serde_json::from_str(&line).unwrap_or(Value::Null);
            if writeln!(w, "{}", self.state_answer(&req)).is_err() {
                return;
            }
        }
    }

    /// 상태 포트 답 하나
    fn state_answer(&self, req: &Value) -> Value {
        let mut ans = match req["t"].as_f64() {
            Some(t) => json!({"pos": self.state_at(t)}),
            None => {
                let (p, load) = self.cur.lock().unwrap().unwrap_or(([2047; 6], [0; 6]));
                json!({"pos": p, "load": load})
            }
        };
        if let Some(id) = *self.hold_id.lock().unwrap() {
            ans["hold_id"] = json!(id);
        }
        ans
    }

    fn h_move(&self, c: TcpStream) {
        let Ok(mut w) = c.try_clone() else { return };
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
            let stream: Option<Vec<[f64; 6]>> = req["stream"].as_array().map(|qs| {
                qs.iter()
                    .filter_map(|q| {
                        let q = q.as_array().filter(|a| a.len() == 6)?;
                        Some(std::array::from_fn(|i| q[i].as_f64().unwrap_or(2047.0)))
                    })
                    .collect()
            });
            let off = req["torque_off_end"].as_bool().unwrap_or(false);
            *self.hold_id.lock().unwrap() = req["hold_id"].as_u64();
            let res = match (keys, stream) {
                (Some(k), _) if !k.is_empty() => self.run_keys(&k, off),
                (_, Some(s)) if s.len() >= 2 => self.run_stream(&s, req["dt"].as_f64().filter(|d| *d > 0.0).unwrap_or(0.02), off),
                _ => json!({"ok": false, "why": "keys 또는 stream 없음"}),
            };
            *self.hold_id.lock().unwrap() = None;
            self.log(&format!("move {res}"));
            if writeln!(w, "{res}").is_err() {
                return;
            }
        }
    }
}

/// 기록 파일(이어 쓰기, 폴더가 없으면 만든다)
pub fn open_log(path: &str) -> Result<std::fs::File, String> {
    if let Some(d) = std::path::Path::new(path).parent() {
        let _ = std::fs::create_dir_all(d);
    }
    std::fs::OpenOptions::new().create(true).append(true).open(path).map_err(|e| format!("{path}: {e}"))
}

/// 주소 하나에서 연결마다 스레드 하나로 h 를 부른다
pub fn listen(addr: &str, h: impl Fn(TcpStream) + Send + Sync + 'static) -> Result<(), String> {
    let l = TcpListener::bind(addr).map_err(|e| format!("{addr}: {e}"))?;
    let h = Arc::new(h);
    std::thread::spawn(move || {
        for c in l.incoming().flatten() {
            let h = h.clone();
            std::thread::spawn(move || h(c));
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 시험용 서보 줄: 읽을 때마다 목표 쪽으로 한 번에 STEP 틱까지 간다. stuck 관절은 서 있고, 집게는 block 아래로 못 닫힌다
    struct Fake {
        pos: [f64; 6],
        goal: [f64; 6],
        on: bool,
        stuck: Option<usize>,
        block: f64,
        limits: Arc<Mutex<Vec<f64>>>,
    }
    const STEP: f64 = 60.0;
    impl Bus for Fake {
        fn read_all(&mut self) -> Option<([u16; 6], [u16; 6])> {
            if self.on {
                for i in 0..6 {
                    if Some(i) == self.stuck {
                        continue;
                    }
                    self.pos[i] += (self.goal[i] - self.pos[i]).clamp(-STEP, STEP);
                }
                self.pos[5] = self.pos[5].max(self.block);
            }
            Some((self.pos.map(|x| x.round() as u16), [0; 6]))
        }
        fn sync_goal(&mut self, g: &[u16; 6]) {
            self.goal = g.map(|x| x as f64);
        }
        fn enable(&mut self, at: &[u16; 6]) {
            self.goal = at.map(|x| x as f64);
            self.on = true;
        }
        fn disable(&mut self) {
            self.on = false;
        }
        fn grip_limit(&mut self, frac: f64) {
            self.limits.lock().unwrap().push(frac);
        }
    }

    fn arm(stuck: Option<usize>, block: f64) -> (Arc<Arm<Fake>>, Arc<Mutex<Vec<f64>>>, std::path::PathBuf) {
        let limits = Arc::new(Mutex::new(vec![]));
        let path = std::env::temp_dir().join(format!("pam_motion_{}_{:?}.log", std::process::id(), std::thread::current().id()));
        let log = std::fs::File::create(&path).unwrap();
        let fake = Fake { pos: [2047.0, 2047.0, 2047.0, 2047.0, 2047.0, 2400.0], goal: [0.0; 6], on: false, stuck, block, limits: limits.clone() };
        (Arm::new(fake, log), limits, path)
    }

    #[test]
    fn state_carries_hold_id_while_set() {
        let (a, ..) = arm(None, 0.0);
        assert!(a.state_answer(&Value::Null).get("hold_id").is_none());
        *a.hold_id.lock().unwrap() = Some(6);
        assert_eq!(a.state_answer(&Value::Null)["hold_id"], 6);
        assert_eq!(a.state_answer(&json!({"cmd": "state", "t": 0.0}))["hold_id"], 6);
    }

    #[test]
    fn keys_reach_target_and_torque_off() {
        let (a, limits, _) = arm(None, 0.0);
        let tgt = [2147.0, 1947.0, 2100.0, 2000.0, 2047.0, 2300.0];
        let r = a.run_keys(&[(0.1, [2047.0, 2047.0, 2047.0, 2047.0, 2047.0, 2400.0]), (0.5, tgt)], true);
        assert_eq!(r["ok"], true, "{r}");
        let p: Vec<f64> = r["pos"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
        for i in 0..6 {
            assert!((p[i] - tgt[i]).abs() <= 1.0, "{i}: {} vs {}", p[i], tgt[i]);
        }
        assert!(!a.bus().on, "torque_off_end 면 토크를 끈다");
        assert_eq!(*limits.lock().unwrap(), vec![1.0]);
    }

    #[test]
    fn collision_stop_when_joint_does_not_follow() {
        let (a, _, _) = arm(Some(1), 0.0);
        let r = a.run_keys(&[(1.0, [2047.0, 1647.0, 2047.0, 2047.0, 2047.0, 2400.0])], false);
        assert_eq!(r["ok"], false, "{r}");
        assert!(r["why"].as_str().unwrap().starts_with("collision stop key 0"), "{r}");
    }

    #[test]
    fn gripper_contact_squeeze_hold_release() {
        // 집게가 1600 틱에서 막힘(물체): 닿음 → 0.3 s 뒤 70 % 로 쥠 → 여는 키에서 놓고 100 % 로
        let (a, limits, path) = arm(None, 1600.0);
        let arm5 = [2047.0; 5];
        let k = |g: f64| [arm5[0], arm5[1], arm5[2], arm5[3], arm5[4], g];
        let r = a.run_keys(&[(0.6, k(1350.0)), (1.4, k(1350.0))], false);
        assert_eq!(r["ok"], true, "{r}");
        assert_eq!(*limits.lock().unwrap(), vec![HOLD_FRAC]);
        // 쥔 동안 명령은 지금 집게 − HOLD_STEP 아래로 내려가지 않는다
        assert!(a.bus().goal[5] >= 1600.0 - HOLD_STEP - 1.0, "{}", a.bus().goal[5]);
        let r = a.run_keys(&[(0.4, k(2000.0))], false);
        assert_eq!(r["ok"], true, "{r}");
        assert_eq!(*limits.lock().unwrap(), vec![HOLD_FRAC, 1.0]);
        let log = std::fs::read_to_string(&path).unwrap();
        for ev in ["gripper_contact", "gripper_hold", "gripper_release"] {
            assert!(log.contains(ev), "{ev} 없음:\n{log}");
        }
    }

    #[test]
    fn stream_plays_samples_without_interpolation() {
        // 명령 흐름: 첫 줄 = 지금 자리, 그 뒤 명령을 그대로 건다. 끝 자리 = 마지막 명령
        let (a, _, _) = arm(None, 0.0);
        let s0 = [2047.0, 2047.0, 2047.0, 2047.0, 2047.0, 2400.0];
        let qs: Vec<[f64; 6]> = (0..=20).map(|k| [2047.0 + 3.0 * k as f64, 2047.0, 2047.0 - 2.0 * k as f64, 2047.0, 2047.0, 2400.0]).collect();
        assert_eq!(qs[0], s0);
        let r = a.run_stream(&qs, 0.02, false);
        assert_eq!(r["ok"], true, "{r}");
        let p: Vec<f64> = r["pos"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
        assert!((p[0] - 2107.0).abs() <= 1.0 && (p[2] - 2007.0).abs() <= 1.0, "{p:?}");
        // 지금 자리와 먼 흐름은 거절
        let far: Vec<[f64; 6]> = vec![[2300.0, 2047.0, 2047.0, 2047.0, 2047.0, 2400.0]; 3];
        assert_eq!(a.run_stream(&far, 0.02, false)["ok"], false);
    }

    #[test]
    fn trace_records_every_goal() {
        let (a, _, path) = arm(None, 0.0);
        let dir = path.with_extension("trace");
        a.trace_to(dir.clone(), json!([{"id": 1, "cw_dead": 1}]));
        let r = a.run_keys(&[(0.2, [2100.0, 2047.0, 2047.0, 2047.0, 2047.0, 2400.0])], false);
        let f = r["trace"].as_str().expect("trace 경로");
        let lines: Vec<Value> = std::fs::read_to_string(f).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        assert_eq!(lines[0]["start"][0], 2047);
        assert_eq!(lines[0]["registers"][0]["cw_dead"], 1);
        let rows: Vec<&Value> = lines.iter().filter(|l| l.get("tc").is_some()).collect();
        assert!(rows.len() >= 10, "{}", rows.len());
        assert!(rows.windows(2).all(|w| w[0]["tc"].as_f64() <= w[1]["tc"].as_f64() && w[0]["tc"].as_f64() <= w[0]["tr"].as_f64()));
        assert_eq!(rows.last().unwrap()["cmd"][0], 2100);
        assert!(lines.last().unwrap()["end"]["ok"] == true);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn goal_at_follows_keys() {
        let keys = [(1.0, [100.0; 6]), (2.0, [50.0; 6])];
        assert_eq!(goal_at(&[0.0; 6], &keys, 0.0), [0.0; 6]);
        assert!((goal_at(&[0.0; 6], &keys, 0.5)[0] - 50.0).abs() < 1e-9);
        assert_eq!(goal_at(&[0.0; 6], &keys, 1.0), [100.0; 6]);
        assert_eq!(goal_at(&[0.0; 6], &keys, 5.0), [50.0; 6]);
    }

    #[test]
    fn state_at_interpolates_ring() {
        let (a, _, _) = arm(None, 0.0);
        {
            let mut g = a.ring.lock().unwrap();
            g.push_back((10.0, [100; 6]));
            g.push_back((10.1, [200; 6]));
        }
        assert!((a.state_at(10.05).unwrap()[0] - 150.0).abs() < 1e-6);
        assert_eq!(a.state_at(9.0).unwrap()[0], 100.0);
        assert_eq!(a.state_at(11.0).unwrap()[0], 200.0);
    }
}
