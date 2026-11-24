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

/// 실팔 기록의 '고친 것' 이름(벤치 전 · 후 비교가 이 값으로 묶음). 실행 동작을 바꾸는 커밋마다 갱신
pub const FIX: &str = "relook1.5+retry · held-jaw-band · place-contact+open-check · scene-tentative · relook-age-stop";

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
                // 서보 서버 온도 보호(5 초 중앙값이 65 °C 이상 3 초): 서버가 스스로 쉬는 자세로 접고 토크를 끔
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
        trial_joint(&a("pos"), &a("load"), &a("temp"));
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
    /// 밀기 계획(pp_push): 물체, 닫은 집게 끝 시작 · 목표(로봇 기준) → {ok, status, reason, path(rad), object_end, …}
    pub push: &'a dyn Fn(u32, [f64; 3], [f64; 3]) -> Value,
    pub ticks_now: [f64; 6],
    /// 기록용: 지금 손목 사진(JPEG), 기억 속 물체 자리, 명령 · 에이전트 답 · 계획 번호
    pub photo: &'a dyn Fn() -> Option<Vec<u8>>,
    pub pos: &'a dyn Fn(u32) -> Option<[f64; 3]>,
    /// 그 물체를 마지막으로 본 지 몇 초(기억). 다시 보기 뒤 3 s 넘으면 '지금 못 봄' → 기억 좌표로 내려가지 않음
    pub age: &'a dyn Fn(u32) -> Option<f64>,
    pub meta: Value,
    /// 관절 틱 → FK: {"tcp": [x, y, z](gripperframe), "jaw_axis": [..](닫는 축), "jaw_mid": [..](두 턱 가운데, 그때 벌림으로)}
    pub fk: &'a dyn Fn(&[f64; 6]) -> Value,
    /// 집게 기준점 IK(위치, 접근 축, 시작 관절 rad 5) → 관절 rad 5 — 밀기 경로
    pub ik: &'a dyn Fn([f64; 3], [f64; 3], [f64; 5]) -> Option<[f64; 5]>,
    /// 물체 크기(긴 변, 짧은 변, 높이)와 yaw(기억)
    pub shape: &'a dyn Fn(u32) -> Option<([f64; 3], f64)>,
    /// 찾기(survey): 손 닿는 책상을 덮는 보기 자세 격자(겨냥한 책상 점 xy, 서보 틱), 다니는 순서대로
    pub survey: &'a dyn Fn() -> Vec<([f64; 2], [f64; 6])>,
    /// 찾기 확인: 물체가 시각 t 뒤에 기억에서 '확실히' 다시 보였나(옮겨짐이 이름 · 크기 · 개체 특징 확인으로 풀림) → {pos, …}
    pub found_since: &'a dyn Fn(u32, f64) -> Option<Value>,
}

// ---- 실팔 시도 기록(data/real_trials/<시각>/): trial.json · joints.jsonl · 핵심 순간 사진, 그리고 실패 분류표 docs/results/real_failures.md ----

struct Trial {
    dir: std::path::PathBuf,
    t0: f64,
    events: Vec<Value>,
    joints: Vec<Value>,
    load_max: f64,
    temp_max: f64,
}
static TRIAL: std::sync::Mutex<Option<Trial>> = std::sync::Mutex::new(None);

fn trial_joint(pos: &[f64; 6], load: &[f64; 6], temp: &[f64; 6]) {
    if let Some(t) = TRIAL.lock().unwrap().as_mut() {
        t.load_max = load.iter().fold(t.load_max, |a, b| a.max(b.abs()));
        t.temp_max = temp.iter().fold(t.temp_max, |a, b| a.max(*b));
        t.joints.push(json!({"t": crate::source::now() - t.t0, "pos": pos, "load": load, "temp": temp}));
    }
}
/// 단계 기록(+ 그 순간 손목 사진 `<이름>.jpg`)
fn mark(ctx: &Ctx, name: &str, extra: Value) {
    let mut g = TRIAL.lock().unwrap();
    let Some(t) = g.as_mut() else { return };
    let mut e = json!({"t": crate::source::now() - t.t0, "stage": name});
    if let Value::Object(m) = extra {
        for (k, v) in m {
            e[k] = v;
        }
    }
    if let Some(j) = (ctx.photo)() {
        let f = format!("{name}.jpg");
        if std::fs::write(t.dir.join(&f), j).is_ok() {
            e["photo"] = json!(f);
        }
    }
    t.events.push(e);
}

/// 펴기 순서(관절 번호 0..): 팔꿈치(2) → 어깨(1) → 손목(3) → 롤(4) → 팬(0)
const UNFOLD: [usize; 5] = [2, 1, 3, 4, 0];
const SPEED: f64 = 350.0;
/// 쉬는 자세 판정 여유(틱, 약 7°): 쉬는 자세의 어깨는 서보 한계(863) 아래로 처져 있어 토크를 켠 채로는 그 값에 못 닿는다
const REST_TOL: f64 = 80.0;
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
    // 서보 흐름 끝: 0.6 s 조용히 두면 서버가 서보 모드를 닫고 마지막 목표를 잡음(이어 보내는 move 가 서보와 겹쳐 거부되지 않게)
    std::thread::sleep(Duration::from_millis(600));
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
    // 서보 모드 끝내기: 0.6 s 조용히(마지막 집게 목표 = 끝까지 닫기를 계속 잡아 쥔 힘 유지 — stop 은 목표를 지금 자리로 바꿔 힘이 빠짐)
    std::thread::sleep(Duration::from_millis(600));
    Ok(last)
}

/// 한 계획 실행. `place` 없으면 집기만(들어 올린 뒤 제자리에 다시 놓음). 돌려주는 JSON: ok, 단계, 이유, 명령 기록
fn run(bus: &mut dyn Bus, ctx: &Ctx, id: u32, place: Option<[f64; 2]>) -> Value {
    let rest = ctx.ticks_now;
    let mut stage = "plan";
    let r: Result<Value, String> = (|| {
        // 1) 계획(충돌 검사 통과 필수)
        let (wp, cand) = best(&(ctx.plan)(id, place))?;
        // (a) 잡기 계획에 쓴 기억 위치(xy · 높이)와 계획 잡기 중심
        mark(ctx, "plan", json!({"memory_pos": (ctx.pos)(id), "grasp_center": cand["grasp"]["center"], "tilt_deg": cand["tilt_deg"]}));
        stage = "unfold";
        bus.send(json!({"cmd": "torque", "on": true}))?;
        // 2) 쉬는 자세에서 '위' 경유점까지 관절 하나씩(팔꿈치 → 어깨 → 손목 → 롤 → 팬), 집게는 벌린 채
        bus.move_wait(&[(5, wp[1][5])], SPEED)?;
        for &j in &UNFOLD {
            bus.move_wait(&[(j, wp[1][j])], SPEED)?;
        }
        // 3–5) 대상 위에서 1.5 s 멈춰 PAM 이 다시 봄 → 갱신된 기억으로 계획 다시(3 cm 넘게 달라지면 멈춤) → 내리기 → 닫기.
        // 빈손이면 벌리고 위로 올라가 다시 보고 한 번 더(실팔 시험: 재시도마다 다시 읽은 기억이 맞아짐)
        let mut wp = wp;
        let mut grip = None;
        let mut contact = false;
        let mut cand2 = cand.clone();
        for attempt in 0..2 {
            stage = "reobserve";
            let before = (ctx.pos)(id);
            std::thread::sleep(Duration::from_millis(1500));
            let after = (ctx.pos)(id);
            let age = (ctx.age)(id);
            mark(ctx, &format!("reobserve{}", attempt + 1), json!({"pam_before": before, "pam_after": after, "age_s": age}));
            // 바로 위에서 1.5 s 봤는데도 기억이 갱신되지 않았으면(마지막 관측 3 s 넘음) 옛 기억 좌표로 내려가지 않고 멈춤
            if age.is_none_or(|a| a > 3.0) {
                return Err(format!("not seen on re-look (last seen {:.0} s ago): object not confirmed at the planned place", age.unwrap_or(f64::INFINITY)));
            }
            let (w2, c2) = best(&(ctx.plan)(id, place))?;
            let c0 = &cand["grasp"]["center"];
            let c1 = &c2["grasp"]["center"];
            let d = ((c0[0].as_f64().unwrap_or(0.0) - c1[0].as_f64().unwrap_or(0.0)).powi(2) + (c0[1].as_f64().unwrap_or(0.0) - c1[1].as_f64().unwrap_or(0.0)).powi(2)).sqrt();
            if d > 0.03 {
                return Err(format!("object moved {:.0} mm since planning", d * 1e3));
            }
            wp = w2;
            cand2 = c2;
            bus.move_wait(&all(&wp[1], &[0, 1, 2, 3, 4]), SPEED * 0.6)?;
            // 내리기: 30 Hz 서보, 부하 · 추종 오차로 접촉 정지
            stage = "lower";
            let (p, _, _) = bus.state()?;
            contact = servo_path(bus, &p, &wp[2], 60, true)?;
            let (pc, _, _) = bus.state()?;
            // (d) 접촉 높이(그 자세의 FK)
            mark(ctx, &format!("contact{}", attempt + 1), json!({"contact": contact, "ticks": pc, "fk": (ctx.fk)(&pc), "planned_lower": wp[2]}));
            // 닫기: 끝까지 닫으라 하고 멈춘 틱으로 잡힘 판단(빈손 ≈ 1344–1359, 지우개 ≈ 1471)
            stage = "grip";
            let (p, _, _) = bus.state()?;
            let g = close_grip(bus, &p)?;
            // (c) 집게를 닫은 순간 관절값 → FK TCP xy · 집게 축, (d) 닫힌 틱, (e) 잡힘
            let (pc2, _, _) = bus.state()?;
            mark(ctx, &format!("close{}", attempt + 1), json!({"grip_ticks": g, "grasped": g >= GRIP_EMPTY, "ticks_at_close": p, "fk_at_close": (ctx.fk)(&p), "ticks_closed": pc2}));
            if g >= GRIP_EMPTY {
                grip = Some((g, attempt + 1));
                break;
            }
            eprintln!("arm: 빈손({g:.0} 틱, 접촉 {contact}), 시도 {}", attempt + 1);
            // 벌리고 위로(다음 시도 전에 다시 봄)
            bus.move_wait(&[(5, wp[1][5])], SPEED)?;
            bus.move_wait(&all(&wp[1], &[0, 1, 2, 3, 4]), SPEED * 0.6)?;
        }
        let Some((g, attempts)) = grip else { return Err("empty grasp twice (gripper closed fully)".into()) };
        // 6) 들기 · 옮기기 · 내리기(집게는 닫은 채)
        stage = "carry";
        for k in [4usize, 5] {
            let mut t = wp[k];
            t[5] = g.min(t[5]);
            bus.move_wait(&all(&t, &[0, 1, 2, 3, 4]), SPEED * 0.6)?;
            if k == 4 {
                // 들어 올린 뒤에도 쥐고 있나(집게가 더 닫혔으면 미끄러짐)
                let (pl, _, _) = bus.state()?;
                mark(ctx, "lift", json!({"grip_ticks": pl[5]}));
                if pl[5] < GRIP_EMPTY {
                    return Err(format!("slipped after lift (gripper {:.0} ticks)", pl[5]));
                }
            }
        }
        // 내려놓기: 30 Hz 서보로 놓는 경유점까지, 책상 · 물체에 닿으면(부하 · 추종 오차) 그 자리에서 멈춤
        stage = "place";
        let (p, _, _) = bus.state()?;
        let mut t6 = wp[6];
        t6[5] = p[5];
        let touched = servo_path(bus, &p, &t6, 45, true)?;
        let (pp, _, _) = bus.state()?;
        mark(ctx, "placed_contact", json!({"touched": touched, "ticks": pp}));
        // 7) 놓기: 충분히 벌림, 빼기
        stage = "release";
        // 벌림: 계획 벌림(물체 폭 + 여유)과 0.70 중 큰 쪽, 실제로 벌어졌는지 틱 확인(지난 수동 시험: 9 틱만 벌어짐)
        let plan_open = wp[1][5].max(1333.0 + 1435.0 * OPEN_NORM);
        bus.move_wait(&[(5, plan_open)], SPEED)?;
        let (po, _, _) = bus.state()?;
        mark(ctx, "release", json!({"grip_ticks": po[5], "target": plan_open}));
        if po[5] < plan_open - 80.0 {
            return Err(format!("gripper did not open (at {:.0}, target {:.0} ticks)", po[5], plan_open));
        }
        bus.move_wait(&all(&wp[7], &[0, 1, 2, 3, 4]), SPEED)?;
        std::thread::sleep(Duration::from_millis(1500));
        let fin = (ctx.pos)(id);
        let err_mm = fin.zip(place).map(|(f, p)| ((f[0] - p[0]).hypot(f[1] - p[1]) * 1e3));
        mark(ctx, "placed", json!({"pam_after_place": fin, "target": place, "target_error_mm": err_mm}));
        Ok(json!({"target_error_mm": err_mm, "pam_after_place": fin,"grip_ticks": g, "attempts": attempts, "contact": contact, "object_end": cand2["object_end"], "tilt_deg": cand2["tilt_deg"]}))
    })();
    finish(bus, &rest, r, stage)
}

/// 끝(성공 · 실패 모두): 실패면 정지 → 시작 자세(관절 하나씩 거꾸로) → 토크 끔. 과열이면 서보 서버가 접으니 더 움직이지 않음
fn finish(bus: &mut dyn Bus, rest: &[f64; 6], r: Result<Value, String>, stage: &str) -> Value {
    let ok = r.is_ok();
    // 과열: 서보 서버가 이미 쉬는 자세로 접고 토크를 끔 — 여기서는 더 움직이지 않음(새 명령은 거부됨)
    let thermal = r.as_ref().err().is_some_and(|e| e.contains("thermal guard"));
    let mut back = vec![];
    let mut rest_check = Value::Null;
    // 계획 단계에서 멈췄으면 아직 아무것도 움직이지 않음 — 명령을 보내지 않음
    if !thermal && !(stage == "plan" && !ok) {
        if !ok {
            let _ = bus.send(json!({"cmd": "stop"}));
            let _ = bus.send(json!({"cmd": "clear"}));
        }
        for &j in UNFOLD.iter().rev() {
            back.push(bus.move_wait(&[(j, rest[j])], SPEED).err());
        }
        let _ = bus.move_wait(&[(5, rest[5])], SPEED);
        // 쉬는 자세 확인(관절마다 REST_TOL 틱 안: 중력 처짐 · 서보 한계 자름을 넉넉히 받음) — 벗어난 관절은 한 번 더.
        // 쉬는 자세에 오면 모든 서보의 토크를 끈다(쉬는 동안 모터에 부하를 남기지 않음). 그래도 크게 벗어나 있으면(팔이 떠 있음) 떨어지지 않게 잡아 둠
        let off = |p: &[f64; 6]| (0..5).filter(|&j| (p[j] - rest[j]).abs() > REST_TOL).collect::<Vec<usize>>();
        let mut miss = bus.state().map(|s| off(&s.0)).unwrap_or_default();
        for &j in UNFOLD.iter().rev().filter(|j| miss.contains(j)) {
            let _ = bus.move_wait(&[(j, rest[j])], SPEED * 0.5);
        }
        let before = bus.state().ok().map(|s| s.0);
        miss = before.map(|p| off(&p)).unwrap_or_default();
        if miss.is_empty() {
            let _ = bus.send(json!({"cmd": "torque", "on": false}));
            // 토크 끈 뒤 1 s: 처지는 관절(중력) 기록
            std::thread::sleep(Duration::from_millis(1000));
            let after = bus.state().ok().map(|s| s.0);
            rest_check = json!({"rested": true, "before_off": before, "after_off": after,
                "drop": before.zip(after).map(|(b, a)| (0..6).map(|j| a[j] - b[j]).collect::<Vec<_>>())});
        } else {
            rest_check = json!({"rested": false, "off_joints": miss.iter().map(|j| j + 1).collect::<Vec<_>>(), "ticks": before, "note": "rest not reached: torque left on (holding)"});
        }
    }
    let back_err: Vec<String> = back.into_iter().flatten().collect();
    let log = std::mem::take(bus.log());
    match r {
        Ok(v) => json!({"ok": true, "result": v, "rest_errors": back_err, "rest_check": rest_check, "running": false, "commands": log.len(), "log": log}),
        Err(e) => json!({"ok": false, "stage": stage, "thermal": thermal, "message": if thermal { "과열로 쉬는 자세(서보 서버가 접고 토크 끔, 한계보다 5 °C 아래로 식으면 clear)" } else { "실패: 그 자리 정지 → 쉬는 자세 → 토크 끔" },
            "error": e, "rest_errors": back_err, "rest_check": rest_check, "running": false, "commands": log.len(), "log": log}),
    }
}


fn seed_q(t: &[f64; 6]) -> [f64; 5] {
    let q = kin::ticks_to_rad(t);
    [q[0], q[1], q[2], q[3], q[4]]
}

/// 밀기(에이전트 push 의도): 집게를 닫고, 물체 뒤(from − dir × (반폭 + 2 cm), 책상 + 15 mm)에 내려가 to − dir × 반폭까지 직선으로 밂.
/// 접촉 부하가 문턱(1.3 배)을 넘으면 거기서 멈춤. 끝나면 위로 올라가 1.5 s 다시 봐서 끝 자리가 목표 ±15 mm 인지 확인
fn run_push(bus: &mut dyn Bus, ctx: &Ctx, id: u32, from: [f64; 2], to: [f64; 2], dir: [f64; 2]) -> Value {
    let rest = ctx.ticks_now;
    let mut stage = "plan";
    let r: Result<Value, String> = (|| {
        let (size, yaw) = (ctx.shape)(id).ok_or("object not in memory")?;
        let n = (dir[0].hypot(dir[1])).max(1e-9);
        let d = [dir[0] / n, dir[1] / n];
        // 밀 방향으로 잰 물체 반폭
        let a = d[1].atan2(d[0]) - yaw;
        let half = 0.5 * (size[0] * a.cos().abs() + size[1] * a.sin().abs());
        let to_ticks = |q: &[f64]| -> [f64; 6] { rad_to_ticks(&[q[0], q[1], q[2], q[3], q[4], -0.17453]) };
        // 계획기 밀기(pp_push): 닫은 집게 끝(턱 끝 가운데)을 물체 뒤 1.2 cm 에서 (to − from) 만큼 수평으로.
        // 높이 = 물체 높이의 0.6 배(4–15 mm). 팔 · 집게 ↔ 책상 · 다른 물체 · 점 지도, 밀리는 물체 ↔ 다른 물체 · 점 지도 충돌 검사
        let zc = kin::DESK_Z + (0.6 * size[2]).clamp(0.004, 0.015);
        let s = [from[0] - d[0] * (half + 0.012), from[1] - d[1] * (half + 0.012), zc];
        let g = [s[0] + to[0] - from[0], s[1] + to[1] - from[1], zc];
        let pp = (ctx.push)(id, s, g);
        if let Some(e) = pp["error"].as_str() {
            return Err(format!("planner: {e}"));
        }
        // 위 자세 · 내려가기 · 밀기 · 올라가기(틱)
        let (above, lower, pushv, lift) = if pp["ok"] == true {
            let path: Vec<[f64; 6]> = pp["path"]
                .as_array()
                .map(|a| a.iter().map(|w| to_ticks(&w.as_array().map(|x| x.iter().filter_map(|v| v.as_f64()).collect::<Vec<_>>()).unwrap_or_default())).collect())
                .unwrap_or_default();
            // 시작점 위 6 cm(0) → 시작점(6) → 목표(6 + 밀기 걸음) → 목표 위 6 cm(끝)
            if path.len() < 14 {
                return Err(format!("planner push path too short ({} points)", path.len()));
            }
            let k = path.len() - 6;
            (path[0], path[1..7].to_vec(), path[7..k].to_vec(), path[k..].to_vec())
        } else {
            // 계획기가 수직 · 자동 기울임(15–60°) 모두 해 봄: 충돌 · 닿지 않음 · IK 실패면 그대로 거절
            return Err(format!("no collision-free push: {} ({})", pp["reason"], pp["status"]));
        };
        mark(ctx, "plan", json!({"memory_pos": (ctx.pos)(id), "push_from": from, "push_to": to, "dir": d, "half_m": half, "start": s, "goal": g,
            "planner": {"status": pp["status"], "tilt_deg": pp["tilt_deg"], "reason": pp["reason"], "min_clearance": pp["min_clearance"], "object_end": pp["object_end"], "pointmap": pp["pointmap"]}}));
        stage = "unfold";
        bus.send(json!({"cmd": "torque", "on": true}))?;
        // 집게 닫고(밀 때 손끝 모양 일정) 위 자세까지 관절 하나씩
        bus.move_wait(&[(5, GRIP_CLOSED)], SPEED)?;
        for &j in &UNFOLD {
            bus.move_wait(&[(j, above[j])], SPEED)?;
        }
        // 내려가기: 시작점 전에 닿으면(막힘) 멈춤
        stage = "lower";
        for q in &lower {
            let (p, _, _) = bus.state()?;
            let mut t = *q;
            t[5] = p[5];
            if servo_path(bus, &p, &t, if lower.len() == 1 { 40 } else { 8 }, true)? {
                return Err("blocked while lowering to the push start (collision)".into());
            }
        }
        // 밀기: 1 cm 마다 서보, 부하 · 추종 오차가 크면 멈춤
        stage = "push";
        let mut pushed = 0usize;
        let mut stopped = false;
        for (k, q) in pushv.iter().enumerate() {
            let (p, _, _) = bus.state()?;
            let mut t = *q;
            t[5] = p[5];
            if servo_path(bus, &p, &t, 6, true)? {
                stopped = true;
                break;
            }
            pushed = k + 1;
        }
        let (pe, _, _) = bus.state()?;
        mark(ctx, "pushed", json!({"steps": pushed, "of": pushv.len(), "stopped_on_contact": stopped, "fk": (ctx.fk)(&pe)}));
        // 올라가서 다시 보기
        stage = "relook";
        for q in &lift {
            let (p, _, _) = bus.state()?;
            let mut t = *q;
            t[5] = p[5];
            servo_path(bus, &p, &t, if lift.len() == 1 { 40 } else { 8 }, false)?;
        }
        std::thread::sleep(Duration::from_millis(1500));
        let fin = (ctx.pos)(id);
        let age = (ctx.age)(id);
        let err = fin.map(|f| ((f[0] - to[0]).hypot(f[1] - to[1])) * 1e3);
        mark(ctx, "placed", json!({"pam_after_place": fin, "target": to, "target_error_mm": err, "age_s": age}));
        if age.is_none_or(|a| a > 3.0) {
            return Err(format!("not seen on re-look after push (last seen {:.0} s ago)", age.unwrap_or(f64::INFINITY)));
        }
        let e = err.unwrap_or(f64::INFINITY);
        if e > 15.0 {
            return Err(format!("object moved {e:.0} mm from the push target (needs ≤ 15 mm){}", if stopped { ", stopped on contact" } else { "" }));
        }
        Ok(json!({"target_error_mm": e, "pam_after_place": fin, "stopped_on_contact": stopped, "pushed_steps": pushed}))
    })();
    finish(bus, &rest, r, stage)
}

/// 명령 기록만(실물에 아무것도 보내지 않음): 같은 순서 · 같은 계획으로
pub fn dry_run(ctx: &Ctx, id: u32, task: Task, grip_stop_ticks: f64) -> Value {
    let mut b = Dry { pos: ctx.ticks_now, grip_stop: grip_stop_ticks, log: vec![] };
    let mut v = run_task(&mut b, ctx, id, task);
    v["dry_run"] = json!(true);
    v
}

/// 실물 실행 — 열림 조건을 여기서 다시 확인함
/// 의도 종류: 집기 · 놓기(place) 또는 밀기(push)
#[derive(Clone, Copy, Debug)]
pub enum Task {
    Pick(Option<[f64; 2]>),
    Push { from: [f64; 2], to: [f64; 2], dir: [f64; 2] },
    /// 찾기: 옮겨짐 · 못 본 물체를 보기 자세 격자로 찾음(찾으면 멈추고 자리 보고, 집지 않음)
    Survey,
}
impl Task {
    pub fn from_intent(e: &Value) -> Option<(u32, Task)> {
        let id = e["id"].as_u64()? as u32;
        let p2 = |v: &Value| Some([v[0].as_f64()?, v[1].as_f64()?]);
        match e["kind"].as_str()? {
            "pick" => Some((id, Task::Pick(None))),
            "place" => Some((id, Task::Pick(e["x"].as_f64().zip(e["y"].as_f64()).map(|(x, y)| [x, y])))),
            "push" => Some((id, Task::Push { from: p2(&e["from"])?, to: p2(&e["to"])?, dir: p2(&e["dir"])? })),
            "survey" | "look" => Some((id, Task::Survey)),
            _ => None,
        }
    }
}
fn run_task(bus: &mut dyn Bus, ctx: &Ctx, id: u32, task: Task) -> Value {
    match task {
        Task::Pick(place) => run(bus, ctx, id, place),
        Task::Push { from, to, dir } => run_push(bus, ctx, id, from, to, dir),
        Task::Survey => run_survey(bus, ctx, id),
    }
}

/// 찾기: 보기 자세 격자(겹침 30 %, 카메라 아래 향함)를 차례로 돌며 자세마다 1.5 s 멈춰 PAM 이 그 물체를 확실히 다시 보는지 확인.
/// 찾으면 그 자리에서 멈추고 쉬는 자세로(집지 않음). 자세 사이는 서보 보간 + 접촉 정지
fn run_survey(bus: &mut dyn Bus, ctx: &Ctx, id: u32) -> Value {
    let rest = ctx.ticks_now;
    let mut stage = "plan";
    let r: Result<Value, String> = (|| {
        let poses = (ctx.survey)();
        if poses.is_empty() {
            return Err("survey: no reachable view poses".into());
        }
        let t0 = crate::source::now();
        let mut views: Vec<Value> = vec![];
        let mut last_gate = Value::Null;
        mark(ctx, "plan", json!({"survey_poses": poses.len(), "targets": poses.iter().map(|p| p.0).collect::<Vec<_>>(), "memory_pos": (ctx.pos)(id)}));
        stage = "unfold";
        bus.send(json!({"cmd": "torque", "on": true}))?;
        let first = poses[0].1;
        for &j in &UNFOLD {
            bus.move_wait(&[(j, first[j])], SPEED)?;
        }
        bus.move_wait(&[(5, first[5])], SPEED)?;
        stage = "survey";
        for (k, (at, t)) in poses.iter().enumerate() {
            if k > 0 {
                let (p, _, _) = bus.state()?;
                if servo_path(bus, &p, t, 40, true)? {
                    return Err(format!("survey: contact while moving to view {k}"));
                }
            }
            // 1.5 s 멈춰 보기(0.25 s 마다 확인). 같은 이름의 새 후보가 생겼으면(사진 벡터 · 개체 특징 확인 대기) 1.5 s 더
            let arrive = crate::source::now();
            let mut until = Instant::now() + Duration::from_millis(1500);
            let mut extended = false;
            loop {
                std::thread::sleep(Duration::from_millis(250));
                let f = (ctx.found_since)(id, arrive);
                if let Some(g) = f.as_ref() {
                    last_gate = g["gate"].clone();
                }
                if let Some(f) = f.as_ref().filter(|f| f["found"] == true) {
                    views.push(json!({"view": k, "aim": at, "gate": last_gate, "found": true}));
                    mark(ctx, "view", views.last().unwrap().clone());
                    mark(ctx, "found", json!({"view": k, "aim": at, "found": f}));
                    return Ok(json!({"code": "found", "found": true, "view": k, "of": poses.len(), "aim": at, "object": f, "pos": f["pos"], "searched_s": crate::source::now() - t0, "views": views}));
                }
                if !extended && f.is_some_and(|f| f["pending"] == true) {
                    extended = true;
                    until += Duration::from_millis(1500);
                }
                if Instant::now() >= until {
                    break;
                }
            }
            // 자세별: 마지막 키 사진의 검출 · 남김 · 짝 · 새 물체(/api/state live_gate), 같은 이름 후보
            views.push(json!({"view": k, "aim": at, "gate": last_gate, "pending": extended}));
            mark(ctx, "view", views.last().unwrap().clone());
        }
        mark(ctx, "not_found", json!({"views": poses.len()}));
        // 못 찾음도 결과(실패가 아님): 쉬는 자세로 돌아가 결과 코드 not_found
        Ok(json!({"code": "not_found", "found": false, "of": poses.len(), "searched_s": crate::source::now() - t0, "views": views}))
    })();
    finish(bus, &rest, r, stage)
}

pub fn execute(ctx: &Ctx, id: u32, place: Option<[f64; 2]>, servo_addr: &str) -> Value {
    execute_task(ctx, id, Task::Pick(place), servo_addr)
}
/// 실물 실행(집기 · 놓기 · 밀기) — 열림 조건을 여기서 다시 확인함
pub fn execute_task(ctx: &Ctx, id: u32, task: Task, servo_addr: &str) -> Value {
    let place = match task {
        Task::Pick(p) => p,
        Task::Push { to, .. } => Some(to),
        Task::Survey => None,
    };
    if !enabled() {
        return json!({"ok": false, "error": "arm execution is off (needs --arm-exec and [execute] enabled = true)"});
    }
    let root = crate::home("~/pam/data/real_trials");
    let dir = root.join(format!("{}", crate::source::now() as u64));
    let _ = std::fs::create_dir_all(&dir);
    *TRIAL.lock().unwrap() = Some(Trial { dir: dir.clone(), t0: crate::source::now(), events: vec![], joints: vec![], load_max: 0.0, temp_max: 0.0 });
    mark(ctx, "start", json!({"ticks": ctx.ticks_now, "pam": (ctx.pos)(id)}));
    let r = match Real::open(servo_addr) {
        Ok(mut b) => run_task(&mut b, ctx, id, task),
        Err(e) => json!({"ok": false, "stage": "connect", "error": e}),
    };
    let t = TRIAL.lock().unwrap().take();
    if let Some(t) = t {
        let joints: String = t.joints.iter().map(|j| format!("{j}\n")).collect();
        let _ = std::fs::write(t.dir.join("joints.jsonl"), joints);
        // 지도 담당 보정용 요약: (a) 계획 기억 위치 (b) 다시 본 위치 (c) 닫은 순간 FK (d) 닫힌 틱 · 접촉 높이 (e) 잡힘
        let ev = |name: &str| t.events.iter().rev().find(|e| e["stage"].as_str().is_some_and(|s| s.starts_with(name))).cloned().unwrap_or(Value::Null);
        let (pl, ro, cl, ct) = (ev("plan"), ev("reobserve"), ev("close"), ev("contact"));
        let summary = json!({"plan_memory_pos": pl["memory_pos"], "relook_pos": ro["pam_after"], "close_tcp": cl["fk_at_close"]["tcp"], "close_jaw_axis": cl["fk_at_close"]["jaw_axis"],
            "close_jaw_mid": cl["fk_at_close"]["jaw_mid"], "grip_ticks": cl["grip_ticks"], "contact_z": ct["fk"]["tcp"][2], "grasped": cl["grasped"]});
        let mut summary = summary;
        if matches!(task, Task::Survey) {
            summary["survey"] = json!({"code": r["result"]["code"], "found_pos": r["result"]["pos"], "views": r["result"]["views"], "searched_s": r["result"]["searched_s"]});
        }
        let code = r["result"]["code"].as_str().map(str::to_string).unwrap_or_else(|| if r["ok"] == true { "ok".into() } else { format!("fail_{}", r["stage"].as_str().unwrap_or("?")) });
        let mut tj = json!({"source": "arm.rs", "fix": FIX, "code": code, "task": format!("{task:?}"), "rest_check": r["rest_check"], "summary": summary, "t": t.t0, "object_id": id, "place": place, "meta": ctx.meta, "ok": r["ok"], "stage": r["stage"],
            "error": r["error"], "result": r["result"], "events": t.events, "load_max": t.load_max, "temp_max": t.temp_max, "commands": r["log"]});
        tj["cause"] = json!(classify(&tj));
        let _ = std::fs::write(t.dir.join("trial.json"), serde_json::to_vec_pretty(&tj).unwrap_or_default());
        let _ = update_failures(&root, &crate::home("~/pam/docs/results/real_failures.md"));
    }
    r
}

/// 실패 원인 분류(시도 하나): trial.json 의 cause 가 있으면 그것(사람이 적은 수동 기록)
pub fn classify(t: &Value) -> String {
    if let Some(c) = t["cause_manual"].as_str() {
        return c.to_string();
    }
    if t["ok"] == true {
        return "성공".into();
    }
    let e = t["error"].as_str().unwrap_or("").to_lowercase();
    let st = t["stage"].as_str().unwrap_or("");
    if e.contains("thermal") || e.contains("refus") || e.contains("aborted") {
        "온도 · 서버 거부".into()
    } else if e.contains("empty grasp") {
        "빈손(기억 위치 오차)".into()
    } else if e.contains("slipped") {
        "미끄러짐".into()
    } else if e.contains("not seen on re-look") {
        "다시 보기 실패(인식 · 기억 갱신 안 됨)".into()
    } else if e.contains("object moved") {
        "기억 위치 오차".into()
    } else if e.contains("collision") || e.contains("blocked") {
        "막힘 · 충돌".into()
    } else if st == "plan" || e.contains("planner") || e.contains("no collision-free") {
        "계획 실패".into()
    } else if st == "connect" {
        "서버 연결".into()
    } else {
        "기타".into()
    }
}

/// docs/results/real_failures.md: 원인별 건수 · 비율 · 대표 사례, 시도별 한 줄 표(data/real_trials/*/trial.json 전부에서)
pub fn update_failures(root: &Path, out: &Path) -> std::io::Result<usize> {
    let mut rows: Vec<(String, Value)> = vec![];
    for d in std::fs::read_dir(root)?.flatten() {
        if let Ok(b) = std::fs::read(d.path().join("trial.json")) {
            if let Ok(mut v) = serde_json::from_slice::<Value>(&b) {
                v["cause"] = json!(classify(&v));
                rows.push((d.file_name().to_string_lossy().into_owned(), v));
            }
        }
    }
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    let n = rows.len();
    let mut by: std::collections::BTreeMap<String, Vec<&str>> = Default::default();
    for (k, v) in &rows {
        by.entry(v["cause"].as_str().unwrap_or("기타").to_string()).or_default().push(k);
    }
    let mut md = String::from("# Real-arm trials

Every real-arm run (`pam/src/arm.rs`, and manual runs recorded by hand) leaves `data/real_trials/<time>/trial.json` with stage timings, PAM positions before and after the re-look, contact, gripper ticks, servo load and temperature, and wrist photos at the key moments. This table is rebuilt after each run.

## By cause

| cause | trials | share | examples |
|---|---|---|---|
");
    let mut causes: Vec<_> = by.iter().collect();
    causes.sort_by(|a, b| b.1.len().cmp(&a.1.len()));
    for (c, ks) in causes {
        md.push_str(&format!("| {c} | {} | {:.0} % | {} |\n", ks.len(), 100.0 * ks.len() as f64 / n.max(1) as f64, ks.iter().take(3).map(|k| format!("`{k}`")).collect::<Vec<_>>().join(" ")));
    }
    md.push_str("\n## Trials\n\n| trial | source | command | cause | stage | gripper ticks | target error mm | attempts | note |\n|---|---|---|---|---|---|---|---|---|\n");
    for (k, v) in &rows {
        let grip = v["result"]["grip_ticks"].as_f64().or_else(|| v["grip_ticks"].as_f64()).map(|g| format!("{g:.0}")).unwrap_or_default();
        let err = v["result"]["target_error_mm"].as_f64().or_else(|| v["target_error_mm"].as_f64()).map(|g| format!("{g:.1}")).unwrap_or_default();
        let att = v["result"]["attempts"].as_u64().or_else(|| v["attempts"].as_u64()).map(|a| a.to_string()).unwrap_or_default();
        let note = v["note"].as_str().or_else(|| v["error"].as_str()).unwrap_or("").replace('|', "/");
        md.push_str(&format!("| `{k}` | {} | {} | {} | {} | {grip} | {err} | {att} | {} |\n", v["source"].as_str().unwrap_or(""), v["meta"]["command"].as_str().unwrap_or("").replace('|', "/"), v["cause"].as_str().unwrap_or(""), v["stage"].as_str().unwrap_or(""), note.chars().take(120).collect::<String>()));
    }
    std::fs::write(out, md)?;
    Ok(n)
}

static ARM_EXEC: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// 서버 인자 `--arm-exec`
pub fn set_arm_exec(on: bool) {
    ARM_EXEC.store(on, std::sync::atomic::Ordering::SeqCst);
}
/// 둘 다: `--arm-exec` 와 agent/config.toml `[execute] enabled = true`
pub fn enabled() -> bool {
    // 열리는 조건: --arm-exec 또는 PAM_ARM_EXEC=1(감시자) + 에이전트 실행 설정(config.toml → config.local.toml → PAM_AGENT_EXECUTE=1) + 뷰어 Confirm
    ARM_EXEC.load(std::sync::atomic::Ordering::SeqCst) && agent::config::execute_enabled(&crate::home("~/pam/agent"))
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
    push: Box<dyn Fn(u32, [f64; 3], [f64; 3]) -> Value + Send>,
    survey: Box<dyn Fn() -> Vec<([f64; 2], [f64; 6])> + Send>, found_since: Box<dyn Fn(u32, f64) -> Option<Value> + Send>,
    photo: Box<dyn Fn() -> Option<Vec<u8>> + Send>, fk: Box<dyn Fn(&[f64; 6]) -> Value + Send>, pos: Box<dyn Fn(u32) -> Option<[f64; 3]> + Send>,
    age: Box<dyn Fn(u32) -> Option<f64> + Send>, ik: Box<dyn Fn([f64; 3], [f64; 3], [f64; 5]) -> Option<[f64; 5]> + Send>,
    shape: Box<dyn Fn(u32) -> Option<([f64; 3], f64)> + Send>,
) {
    std::thread::Builder::new()
        .name("arm-exec".into())
        .spawn(move || {
            // 의도 하나의 열쇠: 세션 + 계획 번호 + 시각(계획 번호 P1 · P2 … 는 세션마다 다시 시작하므로 번호만으로는 옛 의도와 겹침)
            let key = |e: &Value| format!("{}/{}/{}", e["session"].as_str().unwrap_or(""), e["plan_id"].as_str().unwrap_or(""), e["t"].as_f64().unwrap_or(0.0));
            let mut done: std::collections::HashSet<String> = std::collections::HashSet::new();
            // 시작 때 이미 있던 의도는 실행하지 않음(서버 재시작으로 옛 확인이 다시 돌지 않게)
            if let Ok(t) = std::fs::read_to_string(&intents) {
                for e in t.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()) {
                    done.insert(key(&e));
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
                    e["status"] == "requested" && now - e["t"].as_f64().unwrap_or(0.0) < 120.0 && e["plan_id"].as_str().is_some() && !done.contains(&key(e))
                });
                let Some(e) = next else { continue };
                let pid = e["plan_id"].as_str().unwrap_or("").to_string();
                done.insert(key(&e));
                let Some((id, task)) = Task::from_intent(&e) else {
                    *LAST.lock().unwrap() = Some(json!({"plan_id": pid, "ok": false, "error": format!("unknown intent kind {}", e["kind"])}));
                    continue;
                };
                eprintln!("arm: 실행 {pid} O{id} {task:?}");
                *LAST.lock().unwrap() = Some(json!({"plan_id": pid, "running": true, "t": now}));
                let ctx = Ctx { plan: &*plan, push: &*push, survey: &*survey, found_since: &*found_since, ticks_now: ticks_now(), photo: &*photo, pos: &*pos, age: &*age, ik: &*ik, shape: &*shape, meta: json!({"intent": e, "command": e["title"]}), fk: &*fk };
                let mut r = execute_task(&ctx, id, task, &servo_addr);
                r["plan_id"] = json!(pid);
                r["t"] = json!(crate::source::now());
                eprintln!("arm: {pid} 끝 ok={} {}", r["ok"], r["error"]);
                *LAST.lock().unwrap() = Some(r);
            }
        })
        .unwrap();
}
