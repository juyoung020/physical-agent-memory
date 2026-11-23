//! 실물 팔 실행(사용자 허락 2026-11-24, CLAUDE.md '팔 · 카메라 · GPU'): 팔 움직임 · 서보 · 토크 명령은 이 파일에서만 낸다.
//!
//! 열리는 조건(셋 다): 서버 인자 `--arm-exec`, 에이전트 설정 `[execute] enabled = true`(agent/config.toml), 그리고 뷰어 Confirm 으로
//! 기록된 의도(intents.jsonl, status "requested")의 계획 번호. 없으면 아무 명령도 보내지 않는다(dry-run 은 명령을 기록만).
//!
//! 순서: 물리 계획(충돌 검사 통과 필수) → 쉬는 자세에서 팔꿈치 → 어깨 → 손목 → 롤 → 팬 순으로 '위' 경유점까지 →
//! 1 s 멈춰 PAM 이 다시 봄 → 계획 다시(갱신된 자리, 3 cm 넘게 달라지면 멈춤) → 30 Hz 서보로 내리기(부하 · 추종 오차로 접촉 정지) →
//! 집게 끝까지 닫기 명령, 멈춘 틱으로 잡힘 판단(≈1340 이면 빈손) → 들기 · 옮기기 · 내리기 → 집게 ≥ 0.66 벌림 → 빼기 →
//! 시작 자세(쉬는 자세)로 손목 → 어깨 → 팔꿈치 거꾸로 → 토크 끔. 어느 단계든 실패하면 그 자리 정지 → 쉬는 자세 → 토크 끔.

use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::path::Path;
use std::time::{Duration, Instant};

/// 관절 rad(계획기 경유점) → 서보 틱. 집게는 rad [−0.17453, 1.74533] → 틱 [1333, 2768]
pub fn rad_to_ticks(q: &[f64]) -> [f64; 6] {
    let k = 4096.0 / (2.0 * std::f64::consts::PI);
    let mut t = [0.0; 6];
    for i in 0..5 {
        t[i] = 2047.0 + q[i] * k;
    }
    let g = ((q.get(5).copied().unwrap_or(0.0) + 0.17453) / 1.91986).clamp(0.0, 1.0);
    t[5] = 1333.0 + 1435.0 * g;
    t
}

/// 팔 명령 길: 실물(7755 TCP) 또는 dry-run(명령을 기록만, 상태는 마지막 목표로)
trait Bus {
    fn send(&mut self, cmd: Value) -> Result<Value, String>;
    /// move 를 보내고 끝(move_done)까지 기다림
    fn move_wait(&mut self, targets: &[(usize, f64)], speed: f64) -> Result<(), String>;
    /// 지금 상태: (틱 6, 부하 6, 속도 6)
    fn state(&mut self) -> Result<([f64; 6], [f64; 6], [f64; 6]), String>;
    fn log(&mut self) -> &mut Vec<String>;
}

fn targets_json(t: &[(usize, f64)]) -> Value {
    let mut m = serde_json::Map::new();
    for (j, v) in t {
        m.insert(format!("{}", j + 1), json!(v.round() as i64));
    }
    Value::Object(m)
}

struct Real {
    w: TcpStream,
    r: BufReader<TcpStream>,
    log: Vec<String>,
}
impl Real {
    fn open(addr: &str) -> Result<Real, String> {
        let s = TcpStream::connect(addr).map_err(|e| format!("{addr}: {e}"))?;
        s.set_read_timeout(Some(Duration::from_secs(20))).ok();
        let r = BufReader::new(s.try_clone().map_err(|e| e.to_string())?);
        Ok(Real { w: s, r, log: vec![] })
    }
    fn line(&mut self) -> Result<Value, String> {
        let mut l = String::new();
        self.r.read_line(&mut l).map_err(|e| e.to_string())?;
        serde_json::from_str(&l).map_err(|e| format!("{e}: {l}"))
    }
}
impl Bus for Real {
    fn send(&mut self, cmd: Value) -> Result<Value, String> {
        self.log.push(cmd.to_string());
        writeln!(self.w, "{cmd}").map_err(|e| e.to_string())?;
        // 답(ev 가 아닌 줄)까지 읽음
        loop {
            let v = self.line()?;
            if v["ev"].as_str().is_some_and(|e| e.starts_with("thermal")) {
                return Err(format!("thermal guard: {v}"));
            }
            if v.get("ev").is_none() {
                return if v.get("error").is_some() { Err(v.to_string()) } else { Ok(v) };
            }
        }
    }
    fn move_wait(&mut self, targets: &[(usize, f64)], speed: f64) -> Result<(), String> {
        self.send(json!({"cmd": "move", "targets": targets_json(targets), "speed": speed}))?;
        let t0 = Instant::now();
        loop {
            if t0.elapsed() > Duration::from_secs(20) {
                return Err("move timeout".into());
            }
            let v = self.line()?;
            match v["ev"].as_str() {
                Some("move_done") => return Ok(()),
                Some("move_aborted") => return Err(format!("move aborted: {}", v["reason"])),
                // 서보 서버 온도 보호(60 °C): 서버가 스스로 쉬는 자세로 접고 토크를 끔
                Some(e) if e.starts_with("thermal") => return Err(format!("thermal guard: {v}")),
                _ => {}
            }
        }
    }
    fn state(&mut self) -> Result<([f64; 6], [f64; 6], [f64; 6]), String> {
        let v = self.send(json!({"cmd": "state"}))?;
        let a = |k: &str| {
            let mut o = [0.0; 6];
            for (i, x) in v[k].as_array().into_iter().flatten().take(6).enumerate() {
                o[i] = x.as_f64().unwrap_or(0.0);
            }
            o
        };
        if v["thermal"].as_bool() == Some(true) {
            return Err(format!("thermal guard: {}", v["temp"]));
        }
        Ok((a("pos"), a("load"), a("speed")))
    }
    fn log(&mut self) -> &mut Vec<String> {
        &mut self.log
    }
}

/// dry-run: 명령을 기록만 하고, 상태는 '목표에 바로 닿음'(집게는 물체 폭에서 멈춘 것으로)
struct Dry {
    pos: [f64; 6],
    grip_stop: f64,
    log: Vec<String>,
}
impl Bus for Dry {
    fn send(&mut self, cmd: Value) -> Result<Value, String> {
        if cmd["cmd"] == "servo" {
            for (k, v) in cmd["targets"].as_object().into_iter().flatten() {
                let j: usize = k.parse::<usize>().unwrap_or(1) - 1;
                let mut x = v.as_f64().unwrap_or(0.0);
                if j == 5 {
                    x = x.max(self.grip_stop);
                }
                self.pos[j] = x;
            }
        }
        self.log.push(cmd.to_string());
        Ok(json!({"ok": true}))
    }
    fn move_wait(&mut self, targets: &[(usize, f64)], speed: f64) -> Result<(), String> {
        self.log.push(json!({"cmd": "move", "targets": targets_json(targets), "speed": speed}).to_string());
        for (j, v) in targets {
            self.pos[*j] = *v;
        }
        Ok(())
    }
    fn state(&mut self) -> Result<([f64; 6], [f64; 6], [f64; 6]), String> {
        Ok((self.pos, [0.0; 6], [0.0; 6]))
    }
    fn log(&mut self) -> &mut Vec<String> {
        &mut self.log
    }
}

/// 실행에 넘기는 것: 계획 함수(id, 놓을 자리 → /api/twin/plan 과 같은 JSON), 지금 관절 틱
pub struct Ctx<'a> {
    pub plan: &'a dyn Fn(u32, Option<[f64; 2]>) -> Value,
    pub ticks_now: [f64; 6],
}

/// 펴기 순서(관절 번호 0..): 팔꿈치(2) → 어깨(1) → 손목(3) → 롤(4) → 팬(0)
const UNFOLD: [usize; 5] = [2, 1, 3, 4, 0];
const SPEED: f64 = 350.0;
/// 접촉: 어깨 · 팔꿈치 · 손목 부하(0.1 %) 문턱, 서보 목표와 위치 차(틱) 문턱
const LOAD_STOP: f64 = 350.0;
const LAG_STOP: f64 = 60.0;
/// 집게: 끝까지 닫기 목표 틱, 이보다 작으면(더 닫혔으면) 빈손
const GRIP_CLOSED: f64 = 1340.0;
const GRIP_EMPTY: f64 = 1370.0;
const OPEN_NORM: f64 = 0.70;

fn best(plan: &Value) -> Result<(Vec<[f64; 6]>, Value), String> {
    if let Some(e) = plan["error"].as_str() {
        return Err(format!("planner: {e}"));
    }
    let b = plan["best"].as_i64().unwrap_or(-1);
    if b < 0 {
        return Err(format!("no collision-free plan: {}", plan["summary"]));
    }
    let c = &plan["candidates"][b as usize];
    let wps: Vec<[f64; 6]> = c["waypoints"]
        .as_array()
        .ok_or("no waypoints")?
        .iter()
        .map(|w| {
            let q: Vec<f64> = w.as_array().map(|a| a.iter().filter_map(|x| x.as_f64()).collect()).unwrap_or_default();
            rad_to_ticks(&q)
        })
        .collect();
    if wps.len() < 8 {
        return Err("plan has fewer than 8 waypoints".into());
    }
    Ok((wps, c.clone()))
}

fn all(t: &[f64; 6], joints: &[usize]) -> Vec<(usize, f64)> {
    joints.iter().map(|&j| (j, t[j])).collect()
}

/// 서보로 a → b 를 n 걸음(30 Hz). 접촉이면 Ok(true)
fn servo_path(bus: &mut dyn Bus, a: &[f64; 6], b: &[f64; 6], n: usize, stop_on_contact: bool) -> Result<bool, String> {
    let mut lag_n = 0;
    for k in 1..=n {
        let u = k as f64 / n as f64;
        let t: Vec<(usize, f64)> = (0..6).map(|j| (j, a[j] + (b[j] - a[j]) * u)).collect();
        bus.send(json!({"cmd": "servo", "targets": targets_json(&t)}))?;
        std::thread::sleep(Duration::from_millis(33));
        if stop_on_contact {
            let (p, load, _) = bus.state()?;
            let lag = (1..4).map(|j| (t[j].1 - p[j]).abs()).fold(0.0, f64::max);
            lag_n = if lag > LAG_STOP { lag_n + 1 } else { 0 };
            if (1..4).any(|j| load[j].abs() > LOAD_STOP) || lag_n >= 3 {
                bus.send(json!({"cmd": "stop"}))?;
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// 집게를 끝까지 닫으라 하고 멈출 때까지(속도 0 이 0.3 s) 기다린 틱
fn close_grip(bus: &mut dyn Bus, now: &[f64; 6]) -> Result<f64, String> {
    let mut t = *now;
    let start = now[5];
    let mut still = 0;
    let mut last = f64::NAN;
    for k in 1..=60 {
        t[5] = start + (GRIP_CLOSED - start) * (k as f64 / 20.0).min(1.0);
        bus.send(json!({"cmd": "servo", "targets": targets_json(&[(5, t[5])])}))?;
        std::thread::sleep(Duration::from_millis(33));
        let (p, _, _) = bus.state()?;
        still = if (p[5] - last).abs() < 2.0 { still + 1 } else { 0 };
        last = p[5];
        if k > 20 && still >= 9 {
            break;
        }
    }
    Ok(last)
}

/// 한 계획 실행. `place` 없으면 집기만(들어 올린 뒤 제자리에 다시 놓음). 돌려주는 JSON: ok, 단계, 이유, 명령 기록
fn run(bus: &mut dyn Bus, ctx: &Ctx, id: u32, place: Option<[f64; 2]>) -> Value {
    let rest = ctx.ticks_now;
    let mut stage = "plan";
    let r: Result<Value, String> = (|| {
        // 1) 계획(충돌 검사 통과 필수)
        let (wp, cand) = best(&(ctx.plan)(id, place))?;
        stage = "unfold";
        bus.send(json!({"cmd": "torque", "on": true}))?;
        // 2) 쉬는 자세에서 '위' 경유점까지 관절 하나씩(팔꿈치 → 어깨 → 손목 → 롤 → 팬), 집게는 벌린 채
        bus.move_wait(&[(5, wp[1][5])], SPEED)?;
        for &j in &UNFOLD {
            bus.move_wait(&[(j, wp[1][j])], SPEED)?;
        }
        // 3) 1 s 멈춰 PAM 이 다시 봄 → 갱신된 기억으로 계획 다시(3 cm 넘게 달라지면 멈춤)
        stage = "reobserve";
        std::thread::sleep(Duration::from_millis(1000));
        let (wp2, cand2) = best(&(ctx.plan)(id, place))?;
        let c0 = &cand["grasp"]["center"];
        let c1 = &cand2["grasp"]["center"];
        let d = ((c0[0].as_f64().unwrap_or(0.0) - c1[0].as_f64().unwrap_or(0.0)).powi(2) + (c0[1].as_f64().unwrap_or(0.0) - c1[1].as_f64().unwrap_or(0.0)).powi(2)).sqrt();
        if d > 0.03 {
            return Err(format!("object moved {:.0} mm since planning", d * 1e3));
        }
        let wp = wp2;
        bus.move_wait(&all(&wp[1], &[0, 1, 2, 3, 4]), SPEED * 0.6)?;
        // 4) 내리기: 30 Hz 서보, 부하 · 추종 오차로 접촉 정지
        stage = "lower";
        let (p, _, _) = bus.state()?;
        let contact = servo_path(bus, &p, &wp[2], 60, true)?;
        // 5) 닫기: 끝까지 닫으라 하고 멈춘 틱으로 잡힘 판단
        stage = "grip";
        let (p, _, _) = bus.state()?;
        let g = close_grip(bus, &p)?;
        if g < GRIP_EMPTY {
            return Err(format!("empty grasp (gripper closed to {g:.0} ticks, contact {contact})"));
        }
        // 6) 들기 · 옮기기 · 내리기(집게는 닫은 채)
        stage = "carry";
        for k in [4usize, 5, 6] {
            let mut t = wp[k];
            t[5] = g.min(t[5]);
            bus.move_wait(&all(&t, &[0, 1, 2, 3, 4]), SPEED * 0.6)?;
        }
        // 7) 놓기: 충분히 벌림, 빼기
        stage = "release";
        let open = 1333.0 + 1435.0 * OPEN_NORM;
        bus.move_wait(&[(5, open)], SPEED)?;
        bus.move_wait(&all(&wp[7], &[0, 1, 2, 3, 4]), SPEED)?;
        Ok(json!({"grip_ticks": g, "contact": contact, "object_end": cand2["object_end"], "tilt_deg": cand2["tilt_deg"]}))
    })();
    // 8) 늘: 정지(실패 때) → 쉬는 자세(손목 → 어깨 → 팔꿈치 거꾸로) → 토크 끔
    let ok = r.is_ok();
    // 과열: 서보 서버가 이미 쉬는 자세로 접고 토크를 끔 — 여기서는 더 움직이지 않음(새 명령은 거부됨)
    let thermal = r.as_ref().err().is_some_and(|e| e.contains("thermal guard"));
    let mut back = vec![];
    if !thermal {
        if !ok {
            let _ = bus.send(json!({"cmd": "stop"}));
            let _ = bus.send(json!({"cmd": "clear"}));
        }
        for &j in UNFOLD.iter().rev() {
            back.push(bus.move_wait(&[(j, rest[j])], SPEED).err());
        }
        let _ = bus.move_wait(&[(5, rest[5])], SPEED);
        let _ = bus.send(json!({"cmd": "torque", "on": false}));
    }
    let back_err: Vec<String> = back.into_iter().flatten().collect();
    let log = std::mem::take(bus.log());
    match r {
        Ok(v) => json!({"ok": true, "result": v, "rest_errors": back_err, "commands": log.len(), "log": log}),
        Err(e) => json!({"ok": false, "stage": stage, "thermal": thermal, "message": if thermal { "과열로 쉬는 자세(서보 서버가 접고 토크 끔, 55 °C 아래로 식으면 clear)" } else { "실패: 그 자리 정지 → 쉬는 자세 → 토크 끔" },
            "error": e, "rest_errors": back_err, "commands": log.len(), "log": log}),
    }
}

/// 명령 기록만(실물에 아무것도 보내지 않음): 같은 순서 · 같은 계획으로
pub fn dry_run(ctx: &Ctx, id: u32, place: Option<[f64; 2]>, grip_stop_ticks: f64) -> Value {
    let mut b = Dry { pos: ctx.ticks_now, grip_stop: grip_stop_ticks, log: vec![] };
    let mut v = run(&mut b, ctx, id, place);
    v["dry_run"] = json!(true);
    v
}

/// 실물 실행 — 열림 조건을 여기서 다시 확인함
pub fn execute(ctx: &Ctx, id: u32, place: Option<[f64; 2]>, servo_addr: &str) -> Value {
    if !enabled() {
        return json!({"ok": false, "error": "arm execution is off (needs --arm-exec and [execute] enabled = true)"});
    }
    match Real::open(servo_addr) {
        Ok(mut b) => run(&mut b, ctx, id, place),
        Err(e) => json!({"ok": false, "error": e}),
    }
}

static ARM_EXEC: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// 서버 인자 `--arm-exec`
pub fn set_arm_exec(on: bool) {
    ARM_EXEC.store(on, std::sync::atomic::Ordering::SeqCst);
}
/// 둘 다: `--arm-exec` 와 agent/config.toml `[execute] enabled = true`
pub fn enabled() -> bool {
    ARM_EXEC.load(std::sync::atomic::Ordering::SeqCst) && agent_execute_enabled(&crate::home("~/pam/agent/config.toml"))
}
fn agent_execute_enabled(p: &Path) -> bool {
    let Ok(t) = std::fs::read_to_string(p) else { return false };
    let mut in_exec = false;
    for l in t.lines().map(str::trim) {
        if l.starts_with('[') {
            in_exec = l == "[execute]";
        } else if in_exec && l.replace(' ', "") == "enabled=true" {
            return true;
        }
    }
    false
}

/// 뷰어 Confirm 이 남긴 의도(intents.jsonl)에서 계획 번호로 찾음: 2 분 안, status "requested"
pub fn find_intent(path: &Path, plan_id: &str) -> Option<Value> {
    let t = std::fs::read_to_string(path).ok()?;
    let now = crate::source::now();
    t.lines()
        .rev()
        .take(200)
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .find(|e| e["plan_id"] == plan_id && now - e["t"].as_f64().unwrap_or(0.0) < 120.0 && e["status"] == "requested")
}

/// 계획 번호로 의도 찾기(상태 무관, 실행 연습용)
pub fn find_intent_any(path: &Path, plan_id: &str) -> Option<Value> {
    let t = std::fs::read_to_string(path).ok()?;
    t.lines().rev().take(200).filter_map(|l| serde_json::from_str::<Value>(l).ok()).find(|e| e["plan_id"] == plan_id)
}

static LAST: std::sync::Mutex<Option<Value>> = std::sync::Mutex::new(None);
/// 마지막 실물 실행 결과(/api/arm/exec)
pub fn last() -> Value {
    LAST.lock().unwrap().clone().unwrap_or(Value::Null)
}

/// 실물 실행 감시: 뷰어 Confirm 이 남긴 의도(status "requested", 2 분 안)를 하나씩 실행. 열림 조건은 매번 다시 확인.
/// 같은 계획 번호는 한 번만. `ticks_now` · `plan` 은 서버 쪽 함수
pub fn start_watcher(
    intents: std::path::PathBuf, servo_addr: String, ticks_now: Box<dyn Fn() -> [f64; 6] + Send>, plan: Box<dyn Fn(u32, Option<[f64; 2]>) -> Value + Send>,
) {
    std::thread::Builder::new()
        .name("arm-exec".into())
        .spawn(move || {
            let mut done: std::collections::HashSet<String> = std::collections::HashSet::new();
            // 시작 때 이미 있던 의도는 실행하지 않음(서버 재시작으로 옛 확인이 다시 돌지 않게)
            if let Ok(t) = std::fs::read_to_string(&intents) {
                for e in t.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()) {
                    if let Some(p) = e["plan_id"].as_str() {
                        done.insert(p.to_string());
                    }
                }
            }
            loop {
                std::thread::sleep(Duration::from_millis(300));
                if !enabled() {
                    continue;
                }
                let Ok(t) = std::fs::read_to_string(&intents) else { continue };
                let now = crate::source::now();
                let next = t.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()).find(|e| {
                    e["status"] == "requested" && now - e["t"].as_f64().unwrap_or(0.0) < 120.0 && e["plan_id"].as_str().is_some_and(|p| !done.contains(p))
                });
                let Some(e) = next else { continue };
                let pid = e["plan_id"].as_str().unwrap_or("").to_string();
                done.insert(pid.clone());
                let id = e["id"].as_u64().unwrap_or(0) as u32;
                let place = if e["kind"] == "place" { e["x"].as_f64().zip(e["y"].as_f64()).map(|(x, y)| [x, y]) } else { None };
                eprintln!("arm: 실행 {pid} O{id} {place:?}");
                *LAST.lock().unwrap() = Some(json!({"plan_id": pid, "running": true, "t": now}));
                let ctx = Ctx { plan: &*plan, ticks_now: ticks_now() };
                let mut r = execute(&ctx, id, place, &servo_addr);
                r["plan_id"] = json!(pid);
                r["t"] = json!(crate::source::now());
                eprintln!("arm: {pid} 끝 ok={} {}", r["ok"], r["error"]);
                *LAST.lock().unwrap() = Some(r);
            }
        })
        .unwrap();
}
