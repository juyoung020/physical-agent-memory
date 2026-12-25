//! 한 판: 장면의 물체를 집어 옮기고 놓는 것을 물리에서 끝까지 돌려, 지도가 받는 것(읽은 관절값 · 부하 · 물었나)과 정답 자세를 줄마다 남긴다.
//!
//! 팔은 쌍둥이 팔(`twin.rs`)의 서보 줄과 서보 서버의 동작 코드(`motion.rs`)를 가상 시계로 맞물려 돌린다(`rlbench.rs` 와 같은 방법). 렌더 · GPU 없음.
//! 계획은 언제나 장면 파일에 적힌 자리로 세우고, 정답 세계만 [`Off`] 만큼 다르다: 실물에서 지도가 틀리는 것처럼.
use super::score::{At, HERE, Round, compose};
use crate::motion::{self, Bus};
use crate::moveto::Way;
use crate::rlgrasp::Hand;
use crate::{phys, sim, twin};
use kin::{Robot, V3};
use std::path::Path;

/// 명령 간격(s): 서보 서버와 같은 50 Hz
pub const DT: f64 = 0.02;
/// 놓은 뒤 지켜보는 시간(s)
pub const AFTER: f64 = 3.0;
/// 벌린 고정 턱의 안쪽 면과 물체 사이, 벌릴 때 폭보다 넓게(m): seq 의 집기와 같다
const NEAR: f64 = 0.005;
const ROOM: f64 = 0.022;
/// 시작할 때 물체끼리 이만큼(m) 넘게 파고들어 있으면 그 세계는 돌리지 않는다: 튕겨 나간다
const DEEP: f64 = 0.0015;

/// 물체에서 집는 점: 물체 가운데에서(m, 물체와 함께 돈다), 손끝 높이(책상에서 m), 턱이 닫히는 방향(rad), 무는 폭(m), 손을 눕히는 각(rad)
#[derive(Clone, Copy, Debug)]
struct Grab {
    off: [f64; 2],
    z: f64,
    dir: f64,
    wide: f64,
    lean: f64,
}
/// 놓는 자리: 물체 가운데(m), 집을 때보다 높이 놓는 만큼(m), 물체를 돌리는 각(rad), 손을 눕히는 각(rad)
#[derive(Clone, Copy, Debug)]
struct Put {
    to: [f64; 2],
    gap: f64,
    turn: f64,
    lean: f64,
}
/// 장면 파일의 할 일 한 줄
#[derive(Clone, Copy, Debug)]
enum Step {
    Take(Grab),
    /// 벌린 손을 그대로 다시 다문다
    Again,
    Put(Put),
    /// 물러나 물체가 설 때까지 기다린 뒤 카메라가 다시 본다. 참이면 지도를 지우고 새로 만든다
    Look(bool),
}

/// 장면 하나와 할 일(mm, 도)
pub struct Job {
    pub name: String,
    pub sc: sim::Scene,
    pub who: usize,
    pub round: Vec<Round>,
    steps: Vec<Step>,
    /// 들어 올리는 높이(m)
    lift: f64,
    /// 물고 머무르지 않고, 놓고 물러나지 않는다
    quick: bool,
    /// 옮기는 길의 이만큼(몫)에서 턱이 잠깐 벌어진다: 물체를 놓친다
    lose: Option<f64>,
}

impl Job {
    pub fn load(path: &Path) -> Result<Job, String> {
        let sc = sim::load_scene(path)?;
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let bad = |why: &str| format!("{}: {why}", path.display());
        let find = |n: &str| sc.objs.iter().position(|o| o.name == n).ok_or(bad(&format!("{n} 가 장면에 없음")));
        let (mut round, mut steps, mut who, mut lift, mut quick, mut lose) = (vec![Round::No; sc.objs.len()], vec![], None, 0.06, false, None);
        for l in text.lines() {
            let w: Vec<&str> = l.split_whitespace().collect();
            let num = |i: usize| w.get(i).and_then(|x| x.parse::<f64>().ok());
            let must = |i: usize| num(i).ok_or(bad(&format!("숫자가 모자람: {l}")));
            match w.first().copied() {
                Some("take") => {
                    let i = find(w.get(1).ok_or(bad("take 에 이름 없음"))?)?;
                    if who.is_some_and(|w| w != i) {
                        return Err(bad("한 장면에서는 한 물체만 집는다"));
                    }
                    who = Some(i);
                    steps.push(Step::Take(Grab { off: [must(2)? / 1e3, must(3)? / 1e3], z: must(4)? / 1e3, dir: must(5)?.to_radians(), wide: must(6)? / 1e3, lean: num(7).unwrap_or(0.0).to_radians() }));
                }
                Some("again") => steps.push(Step::Again),
                Some("put") => steps.push(Step::Put(Put { to: [must(1)? / 1e3, must(2)? / 1e3], gap: must(3)? / 1e3, turn: must(4)?.to_radians(), lean: num(5).unwrap_or(0.0).to_radians() })),
                Some("look") => steps.push(Step::Look(false)),
                Some("wipe") => steps.push(Step::Look(true)),
                Some("lift") => lift = must(1)? / 1e3,
                Some("quick") => quick = true,
                Some("lose") => lose = Some(must(1)?),
                Some("round") => {
                    let i = find(w.get(1).ok_or(bad("round 에 이름 없음"))?)?;
                    let (s, c) = sc.objs[i].yaw.sin_cos();
                    round[i] = match w.get(2).copied() {
                        Some("ring") => Round::Either([0.0, 0.0, 1.0]),
                        Some("cup") => Round::About([0.0, 0.0, 1.0]),
                        Some("rod") => Round::Either([c, s, 0.0]),
                        _ => return Err(bad("round 는 ring · cup · rod")),
                    };
                }
                _ => {}
            }
        }
        // 집기와 놓기는 번갈아
        let hands: Vec<bool> = steps.iter().filter(|s| !matches!(s, Step::Look(_))).map(|s| matches!(s, Step::Put(_))).collect();
        if hands.is_empty() || hands.len() % 2 > 0 || hands.iter().enumerate().any(|(i, p)| *p != (i % 2 == 1)) || !matches!(steps[0], Step::Take(_)) {
            return Err(bad("take(again) 와 put 이 번갈아 나와야 함"));
        }
        Ok(Job { name: path.file_stem().map_or(String::new(), |s| s.to_string_lossy().into_owned()), sc, who: who.ok_or(bad("take 줄 없음"))?, round, steps, lift, quick, lose })
    }

    /// 물려는 번 수
    pub fn tries(&self) -> usize {
        self.steps.iter().filter(|s| matches!(s, Step::Take(_) | Step::Again)).count()
    }

    /// 장면에 적힌 자리에서의 첫 집기와 놓기에 손이 닿나
    pub fn plan(&self, robot: &Robot) -> Result<(), String> {
        let c = self.sc.objs[self.who].center;
        self.carry(robot, 0, [c[0], c[1]], 0.0).map(drop)
    }

    /// steps[k] 의 집기와 그다음 놓기: 가운데가 c 에 있고 처음에서 yaw 만큼 돈 물체를. (집을 자세, 든 자세, 놓을 자세, 그 위, 벌림(틱))
    fn carry(&self, robot: &Robot, k: usize, c: [f64; 2], yaw: f64) -> Result<Carry, String> {
        let (Step::Take(g), Some(Step::Put(p))) = (self.steps[k], self.steps[k + 1..].iter().find(|s| matches!(s, Step::Put(_)))) else { return Err("take 다음에 put 이 없음".into()) };
        let rad = |t: f64| kin::model_from_ticks(&[0.0; 6], &[0.0, 0.0, 0.0, 0.0, 0.0, t])[5];
        let gap_at = |t: f64| Hand::of(robot, &[0.0, 0.0, 0.0, 0.0, 0.0, rad(t)]).gap;
        let open = (0..60).map(|k| kin::GRIP_TICK0 + 25.0 * k as f64).find(|t| gap_at(*t) > g.wide + ROOM).ok_or(format!("{}: 턱이 그만큼 벌어지지 않음", self.name))?;
        let hand = |at: V3, dir: f64, lean: f64, near: Option<&[f64; 5]>| hand(robot, at, dir, g.wide, rad(open), lean, near).ok_or(format!("{}: 손이 ({:.0}, {:.0}, {:.0}) mm 에 그 방향으로 닿지 않음", self.name, at[0] * 1e3, at[1] * 1e3, (at[2] - kin::DESK_Z) * 1e3));
        let up = |p: V3, h: f64| [p[0], p[1], p[2] + h];
        let on = |c: [f64; 2], a: f64, z: f64| { let (s, k) = a.sin_cos(); [c[0] + k * g.off[0] - s * g.off[1], c[1] + s * g.off[0] + k * g.off[1], kin::DESK_Z + z] };
        let (at, there) = (on(c, yaw, g.z), on(p.to, yaw + p.turn, g.z + p.gap));
        // 손을 반 바퀴 돌려 물어도 되지만, 놓을 때도 같은 쪽으로 돌려야 물체가 반 바퀴 돌지 않는다
        let all = |dir: f64| -> Result<Carry, String> {
            let grab = hand(at, dir, g.lean, None)?;
            let lift = hand(up(at, self.lift), dir, g.lean, Some(&grab))?;
            let put = hand(there, dir + p.turn, p.lean, None)?;
            let over = hand(up(there, (self.lift - p.gap).max(self.lift.min(0.03))), dir + p.turn, p.lean, Some(&put))?;
            Ok(Carry { grab, lift, put, over, open, to: p.to, yaw: yaw + p.turn })
        };
        let wrist = |q: &Carry| q.grab[4].abs().max(q.put[4].abs());
        match (all(g.dir + yaw), all(g.dir + yaw + std::f64::consts::PI)) {
            (Ok(a), Ok(b)) => Ok(if wrist(&a) <= wrist(&b) { a } else { b }),
            (Ok(a), Err(_)) | (Err(_), Ok(a)) => Ok(a),
            (Err(e), Err(_)) => Err(e),
        }
    }
}

/// 한 번 옮기는 팔 자세들(모델 rad)과 벌림(틱), 물체가 갈 자리
struct Carry {
    grab: [f64; 5],
    lift: [f64; 5],
    put: [f64; 5],
    over: [f64; 5],
    open: f64,
    to: [f64; 2],
    yaw: f64,
}

/// 두 턱의 가운데(닫히는 만큼 뺀 것)가 at 에 오고 dir 로 닫히는 팔 자세. lean = 손을 팔 쪽으로 눕히는 각, near = 손목 돌림을 이 자세에서 멀리 두지 않게
fn hand(robot: &Robot, at: V3, dir: f64, wide: f64, open: f64, lean: f64, near: Option<&[f64; 5]>) -> Option<[f64; 5]> {
    let (lo, hi) = (robot.limits[4].0.max(kin::ROLL.0), robot.limits[4].1.min(kin::ROLL.1));
    let seeds = robot.reach_seeds(at, [-0.4, 0.4, 1.4]);
    let seed = near.copied().or(seeds.first().map(|s| s.1))?;
    let out = kin::unit([at[0], at[1], 0.0]);
    // 눕히면 손끝이 받침에서 먼 쪽을 향한다
    let down = [out[0] * lean.sin(), out[1] * lean.sin(), -lean.cos()];
    let mut best: Option<(f64, [f64; 5])> = None;
    for k in 0..=60 {
        let roll = near.map_or(lo + (hi - lo) * k as f64 / 60.0, |n| n[4] + (k as f64 - 30.0) * 0.005).clamp(lo, hi);
        let (mut aim, mut q) = (at, [seed[0], seed[1], seed[2], seed[3], roll]);
        let mut fit = None;
        for _ in 0..12 {
            // 접근 축을 정하면 손목 돌림은 씨앗에서 거의 움직이지 않는다: 푼 뒤 다시 고정
            let Some((mut n, _)) = (if lean == 0.0 { robot.tcp_ik_free(aim, &q) } else { robot.tcp_ik(aim, down, &q) }) else { break };
            n[4] = roll;
            q = n;
            let h = Hand::of(robot, &[q[0], q[1], q[2], q[3], q[4], open]);
            let d = kin::sub(h.moving, h.fixed);
            let l = d[0].hypot(d[1]).max(1e-9);
            let d = [d[0] / l, d[1] / l];
            let miss = [at[0] - h.fixed[0] - d[0] * (0.5 * wide + NEAR), at[1] - h.fixed[1] - d[1] * (0.5 * wide + NEAR), at[2] - h.tip[2]];
            let along = d[0] * dir.cos() + d[1] * dir.sin();
            fit = Some((along, kin::norm(miss)));
            if kin::norm(miss) < 3e-4 {
                break;
            }
            aim = kin::add(aim, miss);
        }
        let Some((along, _)) = fit.filter(|f| f.0 > 0.96 && f.1 < 0.002) else { continue };
        // 5° 어긋남을 손목 30° 와 같게
        let cost = along.min(1.0).acos() * 6.0 + (roll - seed[4]).abs() * if near.is_some() { 6.0 } else { 1.0 };
        if best.as_ref().is_none_or(|b| cost < b.0) {
            best = Some((cost, q));
        }
    }
    best.map(|b| b.1)
}

/// 정답 세계가 지도와 다른 만큼
#[derive(Clone, Copy)]
pub struct Off {
    pub p: phys::Perturb,
    /// 지도의 벽이 실제보다 두꺼운 만큼(m)
    pub thick: f64,
    /// 읽은 관절값이 늦은 만큼(s)
    pub lag: f64,
}
impl Off {
    pub const NONE: Off = Off { p: phys::Perturb::NONE, thick: 0.0, lag: 0.0 };

    /// n 가지: 자리는 5–10 mm(지도가 틀리는 만큼), 무게 0.5–2 배, 마찰 0.6–1.2 배, 집게 힘 · 서보 · 관절 영점은 `plan pick` 의 섭동 관문과 같고,
    /// 지도의 벽은 0–8 mm 두껍고, 관절값은 0–60 ms 늦다
    pub fn spread(n: usize, bearing: f64) -> Vec<Off> {
        let part = |k: usize, by: f64| ((k as f64 + 0.5) * by).fract();
        phys::perturbations(n, bearing)
            .into_iter()
            .enumerate()
            .map(|(k, mut p)| {
                let l = p.dxy[0].hypot(p.dxy[1]).max(1e-9);
                let far = 0.005 + 0.005 * part(k, 0.7548776662);
                p.dxy = p.dxy.map(|x| x / l * far);
                Off { p, thick: 0.008 * part(k, 0.6180339887), lag: 0.06 * part(k, 0.5698402910) }
            })
            .collect()
    }
}

/// 한 줄(20 ms): 지도가 받는 것
#[derive(Clone)]
pub struct Row {
    pub t: f64,
    pub cmd: [u16; 6],
    pub read: [f64; 6],
    pub load: [f64; 6],
    /// 서보 서버가 물었다고 하나
    pub hold: bool,
}

/// 카메라가 다시 본 때
pub struct Look {
    pub row: usize,
    /// 지도를 지우고 새로 만들었나
    pub wipe: bool,
    /// 그때부터 지도가 말하는 자리(물체마다)
    pub at: Vec<At>,
}

pub struct Take {
    pub rows: Vec<Row>,
    /// 줄마다 물체마다: 지도의 자리 → 정답 자리
    pub truth: Vec<Vec<At>>,
    /// 줄마다: 집는 물체에 두 턱이 닿아 있나
    pub gripped: Vec<bool>,
    /// 서버가 물었다고 한 줄과 놓았다고 한 줄(집을 때마다)
    pub grips: Vec<(usize, usize)>,
    pub looks: Vec<Look>,
    /// 서보 서버에 보내는 것과 같은 키 요청들(첫 줄 시각, 키)
    pub legs: Vec<(f64, Vec<(f64, [f64; 6])>)>,
    /// 충돌 정지로 멈췄으면 까닭
    pub stopped: Option<String>,
}

/// 서보 줄: 읽는 값에는 관절 영점의 어긋남이 보이지 않는다(실물 관절 = 읽은 값 + 어긋남)
struct Zeroed {
    bus: twin::TwinBus,
    off: [f64; 6],
}
impl Bus for Zeroed {
    fn read_all(&mut self) -> Option<([u16; 6], [u16; 6])> {
        self.bus.read_all().map(|(p, l)| (std::array::from_fn(|k| (p[k] as f64 - self.off[k]).round().clamp(0.0, 4095.0) as u16), l))
    }
    fn sync_goal(&mut self, g: &[u16; 6]) {
        self.bus.sync_goal(g)
    }
    fn enable(&mut self, at: &[u16; 6]) {
        self.bus.enable(at)
    }
    fn disable(&mut self) -> Vec<u8> {
        self.bus.disable()
    }
    fn grip_limit(&mut self, frac: f64) {
        self.bus.grip_limit(frac)
    }
}

/// 물리의 팔 하나와 그 서버
struct Stage<'a> {
    job: &'a Job,
    ps: phys::PhysScene<'a>,
    arm: std::sync::Arc<motion::Arm<Zeroed>>,
    io: std::sync::Arc<std::sync::Mutex<twin::Io>>,
    phy: twin::Stepper,
    first: Vec<At>,
    watch: motion::Watch,
    /// 턱이 벌어지는 동안(s)
    slack: Option<(f64, f64)>,
    out: Take,
}

impl Stage<'_> {
    fn truth(&self) -> Vec<At> {
        (0..self.first.len())
            .map(|i| {
                // 처음 세계의 원점과 세 축 끝이 지금 간 곳이 곧 옮김이다
                let o = self.ps.where_is(i, [0.0; 3]);
                let e: [V3; 3] = std::array::from_fn(|k| kin::sub(self.ps.where_is(i, std::array::from_fn(|a| (a == k) as u8 as f64)), o));
                compose(&(std::array::from_fn(|a| std::array::from_fn(|k| e[k][a])), o), &self.first[i])
            })
            .collect()
    }

    /// 한 줄: 읽고, goal(읽은 틱, 닫는 키인가 …)을 걸고, 20 ms 돈다
    fn tick(&mut self, goal: impl FnOnce(&motion::Arm<Zeroed>, &[u16; 6]) -> [f64; 6]) -> Result<(), String> {
        let i = self.out.rows.len();
        let t = i as f64 * DT;
        let (p, load) = self.arm.read().ok_or("no joints")?;
        self.ps.w.forward();
        let touch = self.ps.arm_touch();
        self.out.truth.push(self.truth());
        self.out.gripped.push(touch.contains(&(self.job.who, 0)) && touch.contains(&(self.job.who, 1)));
        let mut g = goal(&self.arm, &p);
        // 놓침: 서버는 문 줄 아는 채로 턱만 잠깐 벌어진다
        if self.slack.is_some_and(|(a, b)| (a..b).contains(&t)) {
            g[5] = p[5] as f64 + LOSE;
        }
        let cmd = self.arm.set_goal(&g);
        let hold = self.arm.holds();
        match (hold, self.out.rows.last().is_some_and(|r| r.hold)) {
            (true, false) => self.out.grips.push((i, usize::MAX)),
            (false, true) => self.out.grips.last_mut().unwrap().1 = i,
            _ => {}
        }
        self.out.rows.push(Row { t, cmd, read: p.map(f64::from), load: load.map(f64::from), hold });
        if let Some(why) = self.watch.stop(&g, p, load) {
            return Err(format!("{why} ({t:.2} s)"));
        }
        self.phy.to((i as u64 + 1) * (DT * phys::STEPS_PER_S as f64) as u64, &mut self.ps, &self.io, |_| {});
        motion::CLOCK.set(Some(t + DT));
        Ok(())
    }

    /// 서보 서버의 키 실행(motion::run_keys)과 같은 차례로 from 에서 길을 지난다. 빈 길이면 그 자리에
    fn go(&mut self, from: &mut [f64; 6], ways: &[Way]) -> Result<(), String> {
        let keys = crate::moveto::timed(from, ways);
        let Some(end) = keys.last().map(|k| k.0 + motion::TAIL) else { return Ok(()) };
        self.out.legs.push((self.out.rows.len() as f64 * DT, keys.clone()));
        if let (Some(part), Some(k)) = (self.job.lose, ways.iter().position(|w| w.0 == "over")) {
            let (a, b) = (if k > 0 { keys[k - 1].0 } else { 0.0 }, keys[k].0);
            let t = self.out.rows.len() as f64 * DT + a + part * (b - a);
            self.slack = Some((t, t + LOSE_S));
        }
        let (mut key, mut a5, mut closing) = (usize::MAX, from[5], false);
        for i in 0..(end / DT).ceil() as usize {
            let t = i as f64 * DT;
            let k = keys.iter().position(|k| t < k.0 + motion::BLEND).unwrap_or(keys.len() - 1);
            let start = *from;
            self.tick(|arm, p| {
                if k != key {
                    if !(closing && k > 0 && keys[k].1[5] == keys[k - 1].1[5]) {
                        a5 = p[5] as f64;
                        closing = keys[k].1[5] < a5 - motion::CLOSE_KEY && keys[k].1[5] < motion::SHUT;
                    }
                    key = k;
                }
                let mut g = motion::goal_at(&start, &keys, t);
                if keys[k].1[5] < motion::SHUT && arm.gripped() {
                    g[5] = keys[k].1[5];
                }
                g[5] = arm.grip_exec(g[5], p[5], closing, a5, motion::STILL);
                g
            })?;
        }
        *from = keys.last().unwrap().1;
        Ok(())
    }

    fn wait(&mut self, at: &[f64; 6], s: f64) -> Result<(), String> {
        for _ in 0..(s / DT) as usize {
            self.tick(|arm, p| {
                let mut g = *at;
                g[5] = arm.grip_exec(g[5], p[5], false, at[5], motion::STILL);
                g
            })?;
        }
        Ok(())
    }

    /// 할 일을 차례로. start = 첫 집기의 길
    fn play(&mut self, robot: &Robot, mut now: Carry, from: &mut [f64; 6], glance: &At) -> Result<(), String> {
        let zero = crate::source::zero(robot);
        let t = |q: &[f64; 5], g: f64| {
            let mut t = kin::ticks_from_model(&zero, &[q[0], q[1], q[2], q[3], q[4], 0.0]).map(f64::round);
            t[5] = g;
            t
        };
        let shut = kin::GRIP_TICK0;
        let who = self.job.who;
        // 물체가 있을 자리(가운데, 돈 각): 놓은 뒤에는 놓으려던 자리, 카메라가 본 뒤에는 본 자리
        let c = self.job.sc.objs[who].center;
        let mut at = ([c[0], c[1]], 0.0);
        let steps = &self.job.steps;
        for (k, s) in steps.iter().enumerate() {
            match s {
                Step::Take(_) => {
                    if k > 0 {
                        now = self.job.carry(robot, k, at.0, at.1)?;
                        self.go(from, &[("up", t(&now.lift, now.open))])?;
                    }
                    let mut w = vec![("down", t(&now.grab, now.open)), ("close", t(&now.grab, shut)), ("hold", t(&now.grab, shut)), ("lift", t(&now.lift, shut))];
                    if self.job.quick {
                        w.remove(2);
                    }
                    self.go(from, &w)?;
                }
                Step::Again => {
                    // 방금 놓은 손 그대로 다물고, 다음 놓을 자리는 같은 손으로 간다
                    let Some(Step::Put(p)) = steps.get(k + 1) else { return Err("again 다음에 put 이 없음".into()) };
                    let Some(g) = steps[..k].iter().rposition(|s| matches!(s, Step::Take(_))) else { return Err("again 앞에 take 가 없음".into()) };
                    let (Step::Take(grab), was) = (steps[g], now) else { return Err("take".into()) };
                    let one = Job { steps: vec![Step::Take(grab), Step::Put(*p)], name: self.job.name.clone(), sc: crate::sim::empty_scene(), who, round: vec![], lift: self.job.lift, quick: true, lose: None };
                    now = one.carry(robot, 0, at.0, at.1)?;
                    // 벌린 손은 그대로 두고 손목이 뒤집히지 않게 놓은 자세에서 문다
                    (now.grab, now.lift) = (was.put, was.over);
                    self.go(from, &[("close", t(&now.grab, shut)), ("lift", t(&now.lift, shut))])?;
                }
                Step::Put(_) => {
                    let mut w = vec![("over", t(&now.over, shut)), ("lower", t(&now.put, shut)), ("open", t(&now.put, now.open))];
                    if !matches!(steps.get(k + 1), Some(Step::Again)) {
                        w.push(("away", t(&now.over, now.open)));
                    }
                    self.go(from, &w)?;
                    at = (now.to, now.yaw);
                    if k + 1 == steps.len() {
                        self.wait(&from.clone(), AFTER)?;
                    }
                }
                Step::Look(wipe) => {
                    self.wait(&from.clone(), AFTER)?;
                    // 카메라가 본 자리: 정답에서 glance 만큼 틀린다
                    let seen: Vec<At> = self.truth().iter().map(|a| compose(glance, a)).collect();
                    let r = &seen[who];
                    let p = super::score::apply(r, c);
                    at = ([p[0], p[1]], r.0[1][0].atan2(r.0[0][0]));
                    self.out.looks.push(Look { row: self.out.rows.len(), wipe: *wipe, at: seen });
                }
            }
        }
        // 마지막으로 놓은 뒤 AFTER 가 다 들어가게
        self.wait(&from.clone(), 0.2)
    }
}

/// 놓칠 때 턱이 벌어지는 시간(s)과 만큼(틱)
const LOSE_S: f64 = 0.3;
const LOSE: f64 = 80.0;

/// 한 판을 끝까지. model = 이 장면의 어긋남 없는 물리
pub fn run(job: &Job, model: &phys::Model, robot: &Robot, off: &Off) -> Result<Take, String> {
    let zero = crate::source::zero(robot);
    let m = model.perturbed(job.who, &off.p)?;
    let c = job.sc.objs[job.who].center;
    let plan = job.carry(robot, 0, [c[0], c[1]], 0.0)?;
    let mut from = kin::ticks_from_model(&zero, &[plan.lift[0], plan.lift[1], plan.lift[2], plan.lift[3], plan.lift[4], 0.0]).map(f64::round);
    from[5] = plan.open;
    let shift = (off.p.dxy != [0.0; 2] || off.p.yaw != 0.0).then_some((job.who, off.p.dxy, off.p.yaw));
    let ps = phys::PhysScene::placed(&m, &kin::model_from_ticks(&zero, &from), shift)?;
    if let Some(c) = ps.w.contacts().iter().find(|c| c.dist < -DEEP) {
        return Err(format!("시작할 때 {:.1} mm 겹침", -c.dist * 1e3));
    }
    // 지도의 자리 → 정답 세계의 처음 자리
    let first = (0..job.sc.objs.len())
        .map(|i| {
            let Some((_, d, a)) = shift.filter(|s| s.0 == i) else { return HERE };
            let c = job.sc.objs[i].center;
            let r = kin::axis_angle([0.0, 0.0, 1.0], a);
            (r, kin::add(kin::sub(c, kin::mv(&r, c)), [d[0], d[1], 0.0]))
        })
        .collect();
    let (bus, io) = twin::TwinBus::new(ps.arm(), zero);
    let ticks = |r: f64| r * 4096.0 / std::f64::consts::TAU;
    let bus = Zeroed { bus, off: std::array::from_fn(|k| if k < 5 { ticks(off.p.joint_off[k]) } else { 0.0 }) };
    let arm = motion::Arm::new(bus, motion::open_log(if cfg!(windows) { "NUL" } else { "/dev/null" })?);
    motion::CLOCK.set(Some(0.0));
    let (p0, _) = arm.read().ok_or("no joints")?;
    arm.bus().enable(&p0);
    let watch = arm.watch();
    let mut st = Stage { job, ps, arm, io, phy: twin::Stepper::default(), first, watch, slack: None, out: Take { rows: vec![], truth: vec![], gripped: vec![], grips: vec![], looks: vec![], legs: vec![], stopped: None } };
    let done = st.play(robot, plan, &mut from, &(HERE.0, [off.p.dxy[1] * 0.4, -off.p.dxy[0] * 0.4, 0.0]));
    motion::CLOCK.set(None);
    let mut out = st.out;
    out.stopped = done.err();
    let end = out.rows.len();
    out.grips.iter_mut().for_each(|g| g.1 = g.1.min(end));
    // 늦은 관절값: 시각 t 의 줄에 t − lag 의 것이 실린다
    if off.lag > 0.0 {
        let was = out.rows.clone();
        for r in &mut out.rows {
            let x = ((r.t - off.lag) / DT).max(0.0);
            let (a, b, f) = (x.floor() as usize, (x.ceil() as usize).min(was.len() - 1), x.fract());
            r.read = std::array::from_fn(|k| was[a].read[k] + f * (was[b].read[k] - was[a].read[k]));
            (r.load, r.hold) = (was[a].load, was[a].hold);
        }
    }
    Ok(out)
}
