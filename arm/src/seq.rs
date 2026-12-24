//! `pam-arm seq "<단계>; <단계>; …" [--go]`: 순서를 한 번에 받아 끝까지 이어 한다. 실패한 단계에서만 멈추고 까닭을 답한다.
//!
//! 단계(자리는 mm, 높이는 책상에서):
//! - `pick <물체>`: 학습한 정책으로 집는다(rl.rs). 빈손이면 다시 보고 집고, 그래도 안 되면 `grab` 으로 집는다.
//! - `place <x> <y>` · `place on <물체>`: 쥔 물체의 바닥 가운데를 그 자리에(그 물체 위에) 놓고 물러난다.
//! - `place beside <물체> [left|right|near|far]` · `place edge of <물체> [방향]` · `place free`: 지도에서 그런 자리를 골라([`spots`]) 놓는다.
//! - `go <x> <y> <z>`: 손끝을 그 점으로. 쥔 채면 곧은 길로 끌고 간다(서랍 당기기).
//! - `press <물체>`: 오므린 손끝으로 윗면 가운데를 누르고 뗀다(단추).
//! - `go by <dx> <dy> <dz>`: 지금 자리에서 그만큼 곧게(쥔 채면 당기기 · 밀기).
//! - `push <x> <y> <z> to <x> <y> <z>`: 오므린 손끝으로 첫 점에서 둘째 점까지 곧게 밀고 물러난다.
//! - `grab <물체>`: 정책 없이 위에서 곧게 내려가 짧은 쪽을 문다(손잡이).
//! - `open`(쥐었으면 놓고 위로 물러남) · `close` · `rest`.
//!
//! 이어진 손 단계(go · push · open · close · place)는 서보 서버에 한 요청으로 보내 사이에 서지 않는다. 정책(스트림)과 만나는 곳에서만 끊긴다.
//! 단계마다 [`Step`] 하나라, 뒤에 `place` 나 `go` 를 정책으로 바꿔 끼울 때 이 파일의 [`Run::keys`] 만 고치면 된다.
use crate::act::Obj;
use crate::moveto::{UP, Way};
use crate::source::{ArmAddr, REST, model_q, ticks};
use kin::{Robot, V3, add, col, mtv, mv, norm, scale, sub};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const HELP: &str = "pam-arm seq \"<step>; <step>; …\" [--mem <memory folder>] [--arm host:port] [--go]
  does several things in a row without asking in between, and stops at the first step that fails. One line of JSON: ok, and for a failure
  step (its number, from 1), did, why, and holding (whether an object is still in the jaws). The arm stays where it stopped.
  Places are millimetres from the arm's base (x ahead, y left), heights are above the desk.
    pick <O<id>|name|x y>       grasp an object (learned policy, up to 3 tries, then like grab)
    place <x> <y>               put the held object down with the middle of its bottom there
    place on <O<id>|name>       put it on another object
    place beside <O<id>|name> [left|right|near|far]   on the desk next to it
    place edge of <O<id>|name> [left|right|near|far]  on top of it, 20 mm inside its edge
    place free                  on the nearest empty part of the desk
    go <x> <y> <z>              fingertips to a point; while an object or a handle is held: in a straight line, so it pulls
    go by <dx> <dy> <dz>        the same, measured from where the fingertips are now, in a straight line
    grab <O<id>|name>           close the jaws on it from straight above, across its short side (a handle)
    press <O<id>|name>          push the middle of its top down with closed fingertips and come back up (a button)
    push <x> <y> <z> to <x> <y> <z>   closed fingertips go to the first point and push in a straight line to the second
    open                        let go; with something in the jaws the hand then backs off upwards
    close · rest
  Without --go: every step is checked as far as it can be known before the first grasp; the arm stays still.";

/// 손끝에서 접근 축으로 집게 기준점까지(m)
const TIP: f64 = 0.006;
/// 놓을 자리 위로 이만큼(m) 떨어져 다가가고, 바닥이 이만큼 떠 있을 때 놓는다
const OVER: f64 = 0.05;
const GAP: f64 = 0.003;
/// 이보다(rad) 기울여 놓으면 넘어질 수 있다
const TILT: f64 = 0.26;
/// 옆이나 빈 자리에 놓을 때 다른 물체와의 사이, 가장자리에서 안쪽으로 남기는 거리(m)
const ROOM: f64 = 0.012;
const EDGE: f64 = 0.02;
/// 놓은 뒤 집게를 벌리는 틱. 턱이 옆 물체를 치지 않게 다 벌리지 않는다
const LET_GO: f64 = 330.0;
/// 밀기: 첫 점의 이만큼(m) 위로 다가간다
const PUSH_OVER: f64 = 0.04;
/// 누르기: 윗면 위 PRESS_FROM 에서 아래 PRESS 까지(m). 단추는 몇 mm 눌리고, 넘친 만큼은 앞섬이 되어 누르는 힘이 된다(앞섬 1 틱 = 부하 9)
const PRESS_FROM: f64 = 0.01;
const PRESS: f64 = 0.012;
/// 다 민 뒤 이만큼(m) 물러나서 든다
const BACK: f64 = 0.012;
/// 위에서 물 때: 손끝이 윗면 아래로 내려가는 깊이, 벌림의 여유, 고정 턱과 물체 사이(m)
const GRAB_DEEP: f64 = 0.018;
const GRAB_ROOM: f64 = 0.022;
const GRAB_NEAR: f64 = 0.005;
/// 더 해 볼 방법이 없다는 까닭의 머리말
const NO_WAY: &str = "there is no other way";
/// 곧은 길의 토막(m)
const LINE: f64 = 0.02;
/// 관절이 서보에서 이만큼(틱) 넘게 모자라면 무엇에 막혀 못 간 것
const SHORT: f64 = 60.0;

#[derive(Clone, Debug, PartialEq)]
pub enum Step {
    Pick(Vec<String>),
    Grab(Vec<String>),
    Place([f64; 2]),
    PlaceOn(Vec<String>),
    /// 옆 · 윗면 가장자리: 물체와 방향(안 주면 되는 쪽)
    Beside(Vec<String>, Option<[f64; 2]>),
    Edge(Vec<String>, Option<[f64; 2]>),
    /// 책상의 빈 자리
    Free,
    Go(V3),
    By(V3),
    Push(V3, V3),
    Press(Vec<String>),
    Open,
    Close,
    Rest,
}

/// 글 → 단계들. 자리는 m, 높이는 책상에서 m
pub fn parse(text: &str) -> Result<Vec<Step>, String> {
    let nums = |w: &[&str]| -> Option<Vec<f64>> { w.iter().map(|x| x.trim_end_matches(',').parse::<f64>().ok().map(|x| x / 1e3)).collect() };
    let words = |w: &[&str]| w.iter().map(|x| x.to_string()).collect::<Vec<_>>();
    let steps = text
        .split([';', '\n'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            let w: Vec<&str> = s.split_whitespace().collect();
            let bad = || format!("step not understood: \"{s}\"");
            Ok(match (w[0].to_ascii_lowercase().as_str(), &w[1..]) {
                ("pick", o) if !o.is_empty() => Step::Pick(words(o)),
                ("grab", o) if !o.is_empty() => Step::Grab(words(o)),
                ("place", ["on", o @ ..]) if !o.is_empty() => Step::PlaceOn(words(o)),
                ("place", ["free"]) => Step::Free,
                ("place", ["beside", o @ ..]) if !o.is_empty() => { let (o, d) = side(o); Step::Beside(words(o), d) }
                ("place", ["edge", "of", o @ ..]) if !o.is_empty() => { let (o, d) = side(o); Step::Edge(words(o), d) }
                ("place", at @ [_, _]) => Step::Place(nums(at).ok_or_else(bad)?.try_into().unwrap()),
                ("go", ["by", d @ ..]) if d.len() == 3 => Step::By(nums(d).ok_or_else(bad)?.try_into().unwrap()),
                ("go", at @ [_, _, _]) => Step::Go(nums(at).ok_or_else(bad)?.try_into().unwrap()),
                ("push", [a @ .., "to", x, y, z]) if a.len() == 3 => Step::Push(nums(a).ok_or_else(bad)?.try_into().unwrap(), nums(&[*x, *y, *z]).ok_or_else(bad)?.try_into().unwrap()),
                ("press", o) if !o.is_empty() => Step::Press(words(o)),
                ("open", []) => Step::Open,
                ("close", []) => Step::Close,
                ("rest", []) => Step::Rest,
                _ => return Err(bad()),
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    if steps.is_empty() { Err("no steps".into()) } else { Ok(steps) }
}

/// 끝 낱말이 방향이면 떼어 낸다. left = +y, near = 받침대 쪽
fn side<'a, 'b>(o: &'a [&'b str]) -> (&'a [&'b str], Option<[f64; 2]>) {
    let d = match o.last() {
        Some(&"left") => [0.0, 1.0],
        Some(&"right") => [0.0, -1.0],
        Some(&"near") => [-1.0, 0.0],
        Some(&"far") => [1.0, 0.0],
        _ => return (o, None),
    };
    if o.len() < 2 { (o, None) } else { (&o[..o.len() - 1], Some(d)) }
}

/// 물체의 가운데에서 d 쪽으로 끝까지(m)
fn reach_of(o: &Obj, d: [f64; 2]) -> f64 {
    let far = o.outline.iter().map(|p| p[0] * d[0] + p[1] * d[1]).fold(0.0, f64::max);
    if far > 0.0 {
        return far;
    }
    let (s, c) = o.yaw.sin_cos();
    0.5 * (o.len * (c * d[0] + s * d[1]).abs() + o.wid * (c * d[1] - s * d[0]).abs())
}

/// 쥔 물체(held)의 바닥 가운데가 갈 자리 후보, 좋은 것부터. 옆과 빈 자리는 책상 위이고, 다른 물체에서 물체의 둘레 + ROOM 만큼 떨어진 곳만
fn spots(objs: &[Obj], held: u64, s: &Step) -> Result<Vec<V3>, String> {
    let find = |w: &[String]| crate::moveto::find(objs, &w.iter().map(String::as_str).collect::<Vec<_>>());
    let me = objs.iter().find(|o| o.id == held).ok_or("the held object is not on the map")?;
    // 손과 함께 돌 수 있으니 둘레는 가장 먼 끝으로
    let round = me.outline.iter().map(|p| p[0].hypot(p[1])).fold(0.0, f64::max);
    let mine = if round > 0.0 { round } else { 0.5 * me.len.hypot(me.wid) };
    let clear = |x: f64, y: f64| {
        objs.iter()
            .filter(|o| o.id != held && o.top > kin::DESK_Z + 0.004)
            .map(|o| {
                let v = [x - o.c[0], y - o.c[1]];
                let l = v[0].hypot(v[1]).max(1e-6);
                l - reach_of(o, [v[0] / l, v[1] / l]) - mine
            })
            .fold(f64::MAX, f64::min)
    };
    let around = |d: &Option<[f64; 2]>| -> Vec<[f64; 2]> {
        match d {
            // 시킨 쪽에서 45° 까지
            Some(d) => [0.0f64, 0.4, -0.4, 0.78, -0.78].iter().map(|a| { let (s, c) = a.sin_cos(); [c * d[0] - s * d[1], s * d[0] + c * d[1]] }).collect(),
            None => (0..16).map(|k| { let (s, c) = (k as f64 * std::f64::consts::PI / 8.0).sin_cos(); [c, s] }).collect(),
        }
    };
    let from = me.c;
    let near = |p: &V3| (p[0] - from[0]).hypot(p[1] - from[1]);
    let mut v: Vec<V3> = match s {
        Step::Place([x, y]) => return Ok(vec![[*x, *y, kin::DESK_Z]]),
        Step::PlaceOn(w) => {
            let o = find(w)?;
            if o.id == held {
                return Err("an object cannot be put on itself".into());
            }
            return Ok(vec![[o.c[0], o.c[1], o.top]]);
        }
        Step::Beside(w, d) => {
            let o = find(w)?;
            around(d).into_iter().flat_map(|u| [ROOM, 0.03, 0.05].map(|gap| { let l = reach_of(o, u) + mine + gap; [o.c[0] + l * u[0], o.c[1] + l * u[1], kin::DESK_Z] })).filter(|p| clear(p[0], p[1]) > ROOM - 0.003).collect()
        }
        Step::Edge(w, d) => {
            let o = find(w)?;
            // 가운데(무게중심)가 윗면 안쪽 EDGE 에 남게
            around(d).into_iter().map(|u| { let l = (reach_of(o, u) - EDGE).max(0.0); [o.c[0] + l * u[0], o.c[1] + l * u[1], o.top] }).collect()
        }
        Step::Free => {
            let mut v: Vec<V3> = vec![];
            for i in 0..=16 {
                for j in -18..=18 {
                    let (r, a) = (0.15 + 0.01 * i as f64, 0.05 * j as f64);
                    v.push([r * a.cos(), r * a.sin(), kin::DESK_Z]);
                }
            }
            v.retain(|p| clear(p[0], p[1]) > 2.0 * ROOM);
            v
        }
        _ => unreachable!(),
    };
    // 지금 자리에서 가까운 것부터. 가장자리는 방향을 시켰으면 그 차례대로
    // 옆은 그 물체에 가까운 것이 먼저다
    if let Step::Beside(w, d) = s {
        let o = find(w)?;
        let gap = |p: &V3| { let v = [p[0] - o.c[0], p[1] - o.c[1]]; let l = v[0].hypot(v[1]).max(1e-6); l - reach_of(o, [v[0] / l, v[1] / l]) };
        let key = |p: &V3| (gap(p) * 100.0).round() * 0.05 + if d.is_some() { 0.0 } else { near(p) };
        v.sort_by(|a, b| key(a).total_cmp(&key(b)));
    } else if !matches!(s, Step::Edge(_, Some(_))) {
        v.sort_by(|a, b| near(a).total_cmp(&near(b)));
    }
    if v.is_empty() { Err(match s { Step::Beside(..) => "there is no room beside it", _ => "there is no free place on the desk within reach" }.into()) } else { Ok(v) }
}

fn arm_q(q: &[f64; 6]) -> [f64; 5] {
    [q[0], q[1], q[2], q[3], q[4]]
}

/// 손끝 자리
fn tip(robot: &Robot, q: &[f64; 6]) -> V3 {
    let t = robot.tcp(q);
    add(t.p, scale(col(&t.r, 0), TIP))
}

/// 손끝을 at(세계)에. 되도록 곧게 아래로 내려다보고, 먼 자리는 손이 비스듬한 채로. 손목은 roll 에서 돌리지 않는다
fn reach(robot: &Robot, at: V3, seed: &[f64; 5], roll: f64) -> Option<[f64; 5]> {
    let (mut q, mut ax) = (*seed, [0.0, 0.0, -1.0]);
    for _ in 0..4 {
        q = robot.tcp_ik_free(sub(at, scale(ax, TIP)), &[q[0], q[1], q[2], q[3], roll])?.0;
        ax = col(&robot.tcp(&[q[0], q[1], q[2], q[3], q[4], 0.0]).r, 0);
    }
    ((q[4] - roll).abs() < 0.1).then_some(q)
}

/// 쥔 물체: 쥔 순간 집게 틀에서 본 바닥 가운데, 그때의 손 자세
#[derive(Clone)]
pub struct Held {
    pub id: u64,
    /// 손잡이처럼 지도의 물체가 아닌 것은 None
    foot: V3,
    grasp: [f64; 6],
    /// 물었을 때의 집게(틱): 놓을 때는 여기서부터 벌린다
    jaw: f64,
}

impl Held {
    /// 물체 o 를 자세 q(모델 rad)에서 물었다
    fn new(robot: &Robot, o: &Obj, q: [f64; 6], jaw: f64) -> Held {
        let h = robot.tcp(&q);
        Held { id: o.id, foot: mtv(&h.r, sub([o.c[0], o.c[1], o.bottom], h.p)), grasp: q, jaw }
    }

    /// 바닥 가운데를 at(세계)에 두는 팔 자세. 손의 기울기는 되도록 물 때와 같게(물체가 선 채로 내려오게), 손목은 그대로. 답: 자세와 물 때보다 더 기운 각(rad)
    fn put(&self, robot: &Robot, at: V3, seed: &[f64; 5]) -> Option<([f64; 5], f64)> {
        let g = self.grasp;
        let lean = col(&robot.tcp(&g).r, 0);
        // 회전 관절은 모델에서 왼쪽이 −
        let was = self.over(robot, &g);
        let pan = g[0] + was[1].atan2(was[0]) - at[1].atan2(at[0]);
        let full = |q: &[f64; 5]| [q[0], q[1], q[2], q[3], q[4], g[5]];
        let solve = |free: bool| -> Option<([f64; 5], f64)> {
            let mut q = if free { [pan, seed[1], seed[2], seed[3], g[4]] } else { [pan, g[1], g[2], g[3], g[4]] };
            let up = |q: &[f64; 5]| {
                let (s, c) = (q[0] - g[0]).sin_cos();
                [c * lean[0] + s * lean[1], -s * lean[0] + c * lean[1], lean[2]]
            };
            for _ in 0..12 {
                let off = sub(at, self.over(robot, &full(&q)));
                if norm(off) < 5e-4 {
                    break;
                }
                let to = add(robot.tcp(&full(&q)).p, off);
                q = if free { robot.tcp_ik_free(to, &[q[0], q[1], q[2], q[3], g[4]])?.0 } else { robot.tcp_ik(to, up(&q), &q)?.0 };
            }
            let tilt = kin::dot(col(&robot.tcp(&full(&q)).r, 0), up(&q)).clamp(-1.0, 1.0).acos();
            (norm(sub(at, self.over(robot, &full(&q)))) < 0.004 && (q[4] - g[4]).abs() < 0.35).then_some((q, tilt))
        };
        [solve(false), solve(true)].into_iter().flatten().min_by(|a, b| a.1.total_cmp(&b.1))
    }

    /// 자세 q 에서 바닥 가운데가 있는 자리
    fn over(&self, robot: &Robot, q: &[f64; 6]) -> V3 {
        let h = robot.tcp(q);
        add(h.p, mv(&h.r, self.foot))
    }
}

/// 이어 가는 동안의 상태
#[derive(Clone)]
struct Run {
    robot: Robot,
    objs: Vec<Obj>,
    /// 팔이 있을(계획하는 동안은 있게 될) 자세
    at: [f64; 6],
    held: Option<Held>,
    /// grab 의 몇째 방법(손목 돌림)으로 물까
    way_no: usize,
}

impl Run {
    fn way(&self, name: &'static str, q: &[f64; 5], grip: f64) -> Way {
        let mut t = ticks(&self.robot, &[q[0], q[1], q[2], q[3], q[4], 0.0]);
        t[5] = grip;
        (name, t)
    }

    /// 손끝이 a 에서 b 로 곧게
    fn line(&self, name: &'static str, a: V3, b: V3, seed: &[f64; 5], grip: f64) -> Result<Vec<Way>, String> {
        let n = (norm(sub(b, a)) / LINE).ceil().max(1.0) as usize;
        let (mut q, mut w) = (*seed, vec![]);
        for i in 1..=n {
            let p = add(a, scale(sub(b, a), i as f64 / n as f64));
            q = reach(&self.robot, p, &q, seed[4]).ok_or_else(|| off_reach(p))?;
            w.push(self.way(name, &q, grip));
        }
        Ok(w)
    }

    /// 손 단계 하나의 경유점. 지금 자세(self.at)에서 시작해 끝 자세로 옮겨 놓는다
    fn keys(&mut self, s: &Step) -> Result<Vec<Way>, String> {
        let grip = self.at[5];
        let q0 = model_q(&self.robot, &self.at);
        let seed = arm_q(&q0);
        let world = |p: &V3| [p[0], p[1], p[2] + kin::DESK_Z];
        // 쥔 것은 여는 단계까지 같은 힘으로 조인다
        let hold = if self.held.is_some() { kin::GRIP_TICK0 } else { grip };
        let w = match s {
            Step::By(d) => {
                let p = tip(&self.robot, &q0);
                self.line(crate::moveto::GLIDE, p, add(p, *d), &seed, hold)?
            }
            Step::Go(p) if self.held.is_some() => self.line(crate::moveto::GLIDE, tip(&self.robot, &q0), world(p), &seed, hold)?,
            Step::Go(p) => {
                let p = world(p);
                let mut from = seed;
                from[0] = pan_to(&self.robot, &p);
                vec![self.way("go", &reach(&self.robot, p, &from, seed[4]).ok_or_else(|| off_reach(p))?, grip)]
            }
            Step::Press(what) => {
                let o = crate::moveto::find(&self.objs, &what.iter().map(String::as_str).collect::<Vec<_>>())?;
                let z = o.top - kin::DESK_Z;
                let c = o.c;
                return self.keys(&Step::Push([c[0], c[1], z + PRESS_FROM], [c[0], c[1], z - PRESS]));
            }
            Step::Push(a, b) => {
                if self.held.is_some() {
                    return Err("push needs empty jaws: place the object first".into());
                }
                let (a, b) = (world(a), world(b));
                let shut = kin::GRIP_TICK0;
                let mut from = seed;
                from[0] = pan_to(&self.robot, &a);
                let over = reach(&self.robot, add(a, [0.0, 0.0, PUSH_OVER]), &from, seed[4]).ok_or_else(|| off_reach(a))?;
                let mut w = vec![self.way("over", &over, shut)];
                w.extend(self.line(crate::moveto::GLIDE, add(a, [0.0, 0.0, PUSH_OVER]), a, &over, shut)?);
                let q = arm_q(&model_q(&self.robot, &w.last().unwrap().1));
                w.extend(self.line(crate::rl::POLICY, a, b, &q, shut)?);
                let q = arm_q(&model_q(&self.robot, &w.last().unwrap().1));
                // 민 물체에서 조금 물러난 뒤 위로. 물체는 밀린 자리에 있어 지도의 자리와는 견주지 않는다
                let back = add(b, scale(sub(a, b), BACK / norm(sub(a, b)).max(1e-6)));
                w.extend(self.line(crate::rl::POLICY, b, back, &q, shut)?);
                let q = arm_q(&model_q(&self.robot, &w.last().unwrap().1));
                w.extend(self.line(crate::rl::POLICY, back, add(back, [0.0, 0.0, PUSH_OVER]), &q, shut)?);
                // 밀린 물체는 이제 손끝 앞에 있다
                let d = sub(b, a);
                if let Some(id) = pushed(&self.objs, &sub(a, [0.0, 0.0, kin::DESK_Z]), &sub(b, [0.0, 0.0, kin::DESK_Z])).filter(|_| d[0].hypot(d[1]) > 0.005) {
                    let l = d[0].hypot(d[1]).max(1e-6);
                    if let Some(o) = self.objs.iter_mut().find(|o| o.id == id) {
                        let gone = (l + 0.5 * o.len.min(o.wid) - ((o.c[0] - a[0]) * d[0] + (o.c[1] - a[1]) * d[1]) / l).max(0.0);
                        *o = o.moved([o.c[0] + gone * d[0] / l, o.c[1] + gone * d[1] / l], 0.0);
                    }
                }
                w
            }
            Step::Place(_) | Step::PlaceOn(_) | Step::Beside(..) | Step::Edge(..) | Step::Free => {
                let h = self.held.clone().ok_or("place needs an object in the jaws: pick one first")?;
                let all = spots(&self.objs, h.id, s)?;
                // 닿을 수 있는 자리만 세어 몇째 것
                let to = match all[..] {
                    [one] => one,
                    _ => *all
                        .iter()
                        .filter(|p| h.put(&self.robot, add(**p, [0.0, 0.0, GAP]), &seed).is_some_and(|q| q.1 < TILT) && h.put(&self.robot, add(**p, [0.0, 0.0, OVER]), &seed).is_some())
                        .nth(self.way_no)
                        .ok_or_else(|| format!("{NO_WAY} to put it there"))?,
                };
                let far = || format!("the held object cannot be set down at ({:.0}, {:.0}) mm the way it is held", to[0] * 1e3, to[1] * 1e3);
                // 책상에 놓인 채 문 것이면 먼저 곧게 든다
                let rise = to[2] + OVER - h.over(&self.robot, &q0)[2];
                let mut w = vec![];
                let mut seed = seed;
                if rise > 0.01 {
                    let p = tip(&self.robot, &q0);
                    w = self.line(crate::moveto::GLIDE, p, add(p, [0.0, 0.0, rise]), &seed, hold)?;
                    seed = arm_q(&model_q(&self.robot, &w.last().unwrap().1));
                }
                let over = h.put(&self.robot, add(to, [0.0, 0.0, OVER]), &seed).ok_or_else(far)?.0;
                let (down, tilt) = h.put(&self.robot, add(to, [0.0, 0.0, GAP]), &over).ok_or_else(far)?;
                if tilt > TILT {
                    return Err(format!("{}: it would lean by {:.0} degrees", far(), tilt.to_degrees()));
                }
                let open = h.jaw + LET_GO;
                let up = arm_q(&model_q(&self.robot, &self.way("", &over, open).1));
                // 고정 턱은 물체에 붙어 있다: 곧게 위로 빠진다
                let lift = self.line(crate::moveto::GLIDE, tip(&self.robot, &with(&down)), add(tip(&self.robot, &with(&down)), [0.0, 0.0, OVER + 0.02]), &down, open).unwrap_or_else(|_| vec![self.way("back", &up, open)]);
                w.extend([self.way("over", &over, hold), self.way("lower", &down, hold), self.way("open", &down, open)]);
                w.extend(lift);
                // 놓은 물체는 이제 거기 있다
                let to2 = [to[0], to[1]];
                if let Some(o) = self.objs.iter_mut().find(|o| o.id == h.id) {
                    let dz = to[2] - o.bottom;
                    *o = o.moved(to2, turn_of(&self.robot, &h.grasp, &with(&down)));
                    (o.top, o.bottom) = (o.top + dz, o.bottom + dz);
                    o.tris.iter_mut().flatten().for_each(|v| v[2] += dz);
                }
                self.held = None;
                w
            }
            Step::Grab(what) => {
                if self.held.is_some() {
                    return Err("the jaws are full: place the object first".into());
                }
                let o = crate::moveto::find(&self.objs, &what.iter().map(String::as_str).collect::<Vec<_>>())?.clone();
                let ways = grab_poses(&self.robot, &o, &seed)?;
                let (q, open) = *ways.get(self.way_no).ok_or_else(|| format!("{NO_WAY} to close on O{}", o.id))?;
                let p = tip(&self.robot, &with(&q));
                // 위에서 곧게: 끝 자세에서 거꾸로 올라가며 푼다(손목 돌림이 이어지게)
                let mut w = self.line(crate::rl::POLICY, p, add(p, [0.0, 0.0, OVER]), &q, open)?;
                w.reverse();
                w[0].0 = "over";
                w.push(self.way(crate::rl::POLICY, &q, open));
                w.push(self.way("close", &q, kin::GRIP_TICK0));
                w.push(self.way("hold", &q, kin::GRIP_TICK0));
                self.held = Some(Held::new(&self.robot, &o, with(&q), open));
                w
            }
            Step::Open => {
                let open = self.held.as_ref().map_or(grip, |h| h.jaw) + LET_GO;
                let mut w = vec![("open", with5(self.at, open))];
                if let Some(h) = self.held.take() {
                    // 끌어온 것은 지금 손이 있는 데에 있다(손잡이면 서랍도 함께)
                    let foot = h.over(&self.robot, &q0);
                    if let Some(k) = self.objs.iter().position(|o| o.id == h.id) {
                        let d = [foot[0] - self.objs[k].c[0], foot[1] - self.objs[k].c[1]];
                        let turn = if mate(&self.objs, h.id).is_some() { 0.0 } else { turn_of(&self.robot, &h.grasp, &q0) };
                        let mate = mate(&self.objs, h.id);
                        for o in self.objs.iter_mut().filter(|o| o.id == h.id || Some(o.id) == mate) {
                            *o = o.moved([o.c[0] + d[0], o.c[1] + d[1]], turn);
                        }
                    }
                    let p = tip(&self.robot, &q0);
                    w.extend(self.line(crate::moveto::GLIDE, p, add(p, [0.0, 0.0, OVER + 0.02]), &seed, open)?);
                }
                w
            }
            Step::Close => vec![("close", with5(self.at, kin::GRIP_TICK0)), ("hold", with5(self.at, kin::GRIP_TICK0))],
            Step::Pick(_) | Step::Rest => return Err("not a hand step".into()),
        };
        self.at = w.last().unwrap().1;
        Ok(w)
    }
}

/// 손이 자세 a 에서 b 로 가는 동안 세로축으로 돈 각: 쥔 물체도 그만큼 돈다
fn turn_of(robot: &Robot, a: &[f64; 6], b: &[f64; 6]) -> f64 {
    let yaw = |q: &[f64; 6]| { let c = col(&robot.tcp(q).r, 1); c[1].atan2(c[0]) };
    yaw(b) - yaw(a)
}

/// 손잡이(`서랍.손잡이`)가 달린 물체: 이름의 점 앞이 같은 것
fn mate(objs: &[Obj], id: u64) -> Option<u64> {
    let (base, _) = objs.iter().find(|o| o.id == id)?.name.split_once('.')?;
    objs.iter().find(|o| o.name == base).map(|o| o.id)
}

/// 물체를 위에서 무는 자세와 벌린 집게(틱)들, 좋은 것부터. 고정 턱을 물체 가까이 대고, 닫는 축은 짧은 쪽과 나란하게(폭과 길이가 비슷하면 어느 쪽이든)
fn grab_poses(robot: &Robot, o: &Obj, seed: &[f64; 5]) -> Result<Vec<([f64; 5], f64)>, String> {
    use std::f64::consts::FRAC_PI_2;
    let grip = |t: f64| kin::model_from_ticks(&[0.0; 6], &[0.0, 0.0, 0.0, 0.0, 0.0, t])[5];
    let gap = |t: f64| crate::rlgrasp::Hand::of(robot, &[0.0, 0.0, 0.0, 0.0, 0.0, grip(t)]).gap;
    // (물리는 쪽의 방향, 폭, 벌림)
    let sides: Vec<([f64; 2], f64, f64)> = [(o.yaw, o.len, o.wid), (o.yaw + FRAC_PI_2, o.wid, o.len)]
        .into_iter()
        .filter(|(_, w, other)| *w < 1.3 * other)
        .filter_map(|(a, w, _)| {
            let open = (0..60).map(|k| kin::GRIP_TICK0 + 25.0 * k as f64).find(|&t| gap(t) > w + GRAB_ROOM)?;
            Some(([a.cos(), a.sin()], w, open))
        })
        .collect();
    if sides.is_empty() {
        return Err(format!("O{} is {:.0} mm wide: too wide for the jaws", o.id, o.len.min(o.wid) * 1e3));
    }
    let deep = (o.top - o.bottom).min(GRAB_DEEP);
    let mid = [o.c[0], o.c[1], (o.top - deep).max(kin::DESK_Z + 0.004)];
    let (lo, hi) = (robot.limits[4].0.max(kin::ROLL.0), robot.limits[4].1.min(kin::ROLL.1));
    let pan = pan_to(robot, &mid);
    let mut all: Vec<(f64, f64, [f64; 5], f64)> = vec![];
    for (u, wide, open) in sides {
        for k in 0..=40 {
            let roll = lo + (hi - lo) * k as f64 / 40.0;
            let mut at = mid;
            let mut hit = None;
            for _ in 0..4 {
                let Some(q) = reach(robot, at, &[pan, seed[1], seed[2], seed[3], roll], roll) else { break };
                let h = crate::rlgrasp::Hand::of(robot, &[q[0], q[1], q[2], q[3], q[4], grip(open)]);
                let d = sub(h.moving, h.fixed);
                let l = d[0].hypot(d[1]).max(1e-9);
                let d = [d[0] / l, d[1] / l];
                // 고정 턱의 안쪽 면이 물체 옆면에서 GRAB_NEAR 떨어지게
                let off = [0, 1].map(|k| o.c[k] - d[k] * (0.5 * wide + GRAB_NEAR) - h.fixed[k]);
                hit = Some((q, (d[0] * u[0] + d[1] * u[1]).abs(), off[0].hypot(off[1])));
                at = [at[0] + off[0], at[1] + off[1], at[2]];
            }
            // 5° 어긋남은 손목 30° 와 같게 친다
            if let Some((q, along, _)) = hit.filter(|h| h.2 < 0.002 && h.1 > 0.94) {
                all.push((along.min(1.0).acos() * 6.0 + (roll - seed[4]).abs(), roll, q, open));
            }
        }
    }
    all.sort_by(|a, b| a.0.total_cmp(&b.0));
    // 거의 같은 돌림은 하나만
    let mut out: Vec<(f64, [f64; 5], f64)> = vec![];
    for (_, roll, q, open) in all {
        if out.iter().all(|x| (x.0 - roll).abs() > 0.12 || x.2 != open) {
            out.push((roll, q, open));
        }
    }
    if out.is_empty() { Err(format!("the hand cannot close across O{} from above", o.id)) } else { Ok(out.into_iter().map(|x| (x.1, x.2)).collect()) }
}

fn with(q: &[f64; 5]) -> [f64; 6] {
    [q[0], q[1], q[2], q[3], q[4], 0.0]
}
fn with5(mut t: [f64; 6], g: f64) -> [f64; 6] {
    t[5] = g;
    t
}
/// 회전 관절이 그 점을 보는 각(모델 rad)
fn pan_to(robot: &Robot, p: &V3) -> f64 {
    // 두 각에서 손끝의 방향을 재어 부호와 영점을 얻는다
    let h = |a: f64| { let t = tip(robot, &[a, 0.0, 0.0, 0.0, 0.0, 0.0]); t[1].atan2(t[0]) };
    let (z, s) = (h(0.0), h(0.1) - h(0.0));
    (p[1].atan2(p[0]) - z) / (s / 0.1)
}
fn off_reach(p: V3) -> String {
    format!("the fingertips do not reach ({:.0}, {:.0}) mm at {:.0} mm over the desk", p[0] * 1e3, p[1] * 1e3, (p[2] - kin::DESK_Z) * 1e3)
}

fn word(s: &Step) -> &'static str {
    match s {
        Step::Pick(_) => "pick",
        Step::Grab(_) => "grab",
        Step::Place(_) | Step::PlaceOn(_) | Step::Beside(..) | Step::Edge(..) | Step::Free => "place",
        Step::Go(_) | Step::By(_) => "go",
        Step::Push(..) => "push",
        Step::Press(_) => "press",
        Step::Open => "open",
        Step::Close => "close",
        Step::Rest => "rest",
    }
}

/// 이어진 손 단계들을 지금 자세 from 에서 계획하고 지도와 견준다. 답: 경유점, 경유점마다 몇째 단계인가
fn plan(run: &mut Run, check: &mut crate::rl::Check, part: &[(usize, &Step)], held: Option<&Held>, from: &[f64; 6]) -> Result<(Vec<Way>, Vec<usize>), (usize, String)> {
    let n = part[0].0;
    let before = run.objs.clone();
    // 낮은 데서 시작하면 먼저 든다
    let (mut w, mut of): (Vec<Way>, Vec<usize>) = (vec![], vec![]);
    if held.is_none() && low(&run.robot, from) {
        run.at = with5(UP, from[5]);
        w.push(("up", run.at));
        of.push(n);
    }
    let (k, o) = group(run, part)?;
    w.extend(k);
    of.extend(o);
    let mut full = vec![("start", *from)];
    full.extend(w.iter().copied());
    let under = part.iter().find_map(|(_, s)| match s {
        Step::PlaceOn(what) | Step::Edge(what, _) => crate::moveto::find(&before, &what.iter().map(String::as_str).collect::<Vec<_>>()).ok().map(|o| o.id),
        _ => None,
    });
    check.carry(held.map(|h| (h.id, model_q(&run.robot, from), h.grasp)), under, held.and_then(|h| mate(&before, h.id)), &run.robot);
    let touch = part.iter().find_map(|(_, s)| match s {
        Step::Push(a, b) => pushed(&before, a, b),
        Step::Press(what) => crate::moveto::find(&before, &what.iter().map(String::as_str).collect::<Vec<_>>()).ok().map(|o| o.id),
        Step::Grab(_) => run.held.as_ref().map(|h| h.id),
        _ => None,
    });
    check.target(touch.unwrap_or(u64::MAX));
    let r = check.path(&run.robot, &full, json!({"ok": true}));
    if r["ok"] != true {
        let at = r["segment"].as_u64().map_or(n, |k| of[(k as usize).min(of.len() - 1)]);
        return Err((at, r["why"].as_str().unwrap_or("the way is not clear").to_string()));
    }
    Ok((w, of))
}

/// 이어진 손 단계들의 경유점과, 경유점마다 몇째 단계인가
fn group(run: &mut Run, steps: &[(usize, &Step)]) -> Result<(Vec<Way>, Vec<usize>), (usize, String)> {
    let (mut w, mut of) = (vec![], vec![]);
    for (n, s) in steps {
        let k = run.keys(s).map_err(|e| (*n, e))?;
        of.extend(std::iter::repeat_n(*n, k.len()));
        w.extend(k);
    }
    Ok((w, of))
}

pub fn run(v: &[String], robot_xml: &Path) -> i32 {
    if v.len() < 2 || v.iter().any(|a| a == "--help" || a == "-h") {
        println!("{HELP}");
        return if v.len() < 2 { 2 } else { 0 };
    }
    let r = job(v, robot_xml).unwrap_or_else(|e| json!({"ok": false, "why": e, "moved": false}));
    println!("{r}");
    i32::from(r["ok"] != true)
}

fn job(v: &[String], robot_xml: &Path) -> Result<Value, String> {
    let t0 = Instant::now();
    let opt = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1));
    let go = v.iter().any(|a| a == "--go");
    crate::moveto::check_args(v, &["--mem", "--arm"], &["--go"])?;
    let steps = parse(&v[1])?;
    let mem = opt("--mem").map_or_else(|| PathBuf::from("data/memory/desk"), PathBuf::from);
    let arm = ArmAddr::from_args(v, crate::source::REAL_ARM)?;
    let mut robot = kin::load(robot_xml)?;
    robot.limits[4] = kin::ROLL;
    robot.apply_calib(&crate::calib::default_path())?;
    let robot = robot.in_model();
    let start = match arm.state() {
        Ok(s) => s,
        Err(_) if !go => REST,
        Err(e) => return Err(e),
    };
    if go && crate::rl::in_jaws(&arm)? {
        return Err("the jaws already hold an object: put it down first (pam-arm rl back after a pick)".into());
    }
    let objs = crate::rl::map(&mem)?;
    let mut run = Run { robot, objs, at: start, held: None, way_no: 0 };
    let secs = |x: f64| (x * 100.0).round() / 100.0;

    // 움직이기 전: 단계마다 닿는지 끝까지 셈해 본다. 집은 뒤의 손 자세는 물체 위에서 곧게 문 것으로 어림
    {
        let mut dry = Run { robot: run.robot.clone(), objs: run.objs.clone(), at: if low(&run.robot, &start) { UP } else { start }, held: None, way_no: 0 };
        for (n, s) in steps.iter().enumerate() {
            let e = match s {
                Step::Pick(what) => pick_like(&mut dry, what),
                Step::Rest => {
                    dry.at = UP;
                    if dry.held.is_some() { Err("rest needs empty jaws: place the object first".into()) } else { Ok(()) }
                }
                _ => dry.keys(s).map(drop),
            };
            if let Err(why) = e {
                return Ok(json!({"ok": false, "step": n + 1, "did": word(s), "why": why, "moved": false}));
            }
        }
    }
    if !go {
        return Ok(json!({"ok": true, "steps": steps.len(), "note": "planned only; add --go to move the arm", "plan_ms": secs(t0.elapsed().as_secs_f64() * 1e3)}));
    }

    let mut check = crate::rl::Check::new(&run.robot, robot_xml, &run.objs)?;
    let mut log: Vec<Value> = vec![];
    let fail = |log: &[Value], n: usize, why: String, arm: &ArmAddr| json!({"ok": false, "step": n + 1, "did": word(&steps[n]), "why": why, "holding": crate::rl::in_jaws(arm).unwrap_or(false), "done": log, "total_s": secs(t0.elapsed().as_secs_f64())});
    let steps2 = steps.clone();
    let mut list: Vec<(usize, &Step)> = steps2.iter().enumerate().collect();
    // 정책이 못 집은 단계는 같은 물체를 grab 으로
    let grabs: Vec<Step> = steps.iter().map(|s| if let Step::Pick(w) = s { Step::Grab(w.clone()) } else { Step::Open }).collect();
    let mut i = 0;
    while i < list.len() {
        let t = Instant::now();
        let n = list[i].0;
        match list[i].1 {
            Step::Pick(what) => {
                let o = match crate::moveto::find(&run.objs, &what.iter().map(String::as_str).collect::<Vec<_>>()) {
                    Ok(o) => o.clone(),
                    Err(e) => return Ok(fail(&log, n, e, &arm)),
                };
                let mut a: Vec<String> = ["rl", "on", "pick", &format!("O{}", o.id), "--go"].map(String::from).to_vec();
                for k in ["--mem", "--arm"] {
                    a.extend(opt(k).into_iter().flat_map(|x| [k.to_string(), x.clone()]));
                }
                let r = crate::rl::pick(&a, robot_xml).unwrap_or_else(|e| json!({"ok": false, "why": e}));
                if r["ok"] != true && r["moved"] != false && !crate::rl::in_jaws(&arm)? && grab_poses(&run.robot, &o, &arm_q(&model_q(&run.robot, &UP))).is_ok() {
                    // 밀렸을 수 있으니 지도가 지금 아는 자리로
                    run.objs = crate::rl::map(&mem)?;
                    check = crate::rl::Check::new(&run.robot, robot_xml, &run.objs)?;
                    run.at = arm.state()?;
                    log.push(json!({"step": n + 1, "did": "pick", "ok": false, "why": r["why"], "s": secs(t.elapsed().as_secs_f64()), "then": "grab"}));
                    list[i].1 = &grabs[n];
                    continue;
                }
                if r["ok"] != true {
                    return Ok(fail(&log, n, r["why"].as_str().unwrap_or("the pick failed").to_string(), &arm));
                }
                // 다시 보고 집었으면 지도가 새로 준 자리로. 검사 장면도: 쥔 물체를 옛 자리에서 손에 붙이면 밀린 만큼 어긋난 채 옮긴다
                let o = if r["tries"].is_array() {
                    let (objs, o) = after_tries(crate::rl::map(&mem)?, o, &r);
                    check = crate::rl::Check::new(&run.robot, robot_xml, &objs)?;
                    run.objs = objs;
                    o
                } else {
                    o
                };
                let bite = crate::rl::bite(&r).ok_or("the pick left no trace of the grasp")?;
                run.at = arm.state()?;
                run.held = Some(Held::new(&run.robot, &o, model_q(&run.robot, &bite), run.at[5]));
                log.push(json!({"step": n + 1, "did": "pick", "s": secs(t.elapsed().as_secs_f64()), "motion_s": r["s"]}));
                i += 1;
            }
            Step::Rest => {
                // 놓고 민 물체의 새 자리까지 피해 간다
                if let Err(e) = crate::moveto::go_home(&arm, &run.robot, robot_xml, &run.objs) {
                    return Ok(fail(&log, n, e, &arm));
                }
                run.at = arm.state()?;
                log.push(json!({"step": n + 1, "did": "rest", "s": secs(t.elapsed().as_secs_f64())}));
                i += 1;
            }
            _ => {
                let mut m = list[i..].iter().take_while(|(_, s)| !matches!(s, Step::Pick(_) | Step::Rest)).count();
                // 문 뒤에는 정말 물었는지 보고 간다
                if let Some(k) = list[i..i + m].iter().position(|(_, s)| matches!(s, Step::Grab(_))) {
                    m = k + 1;
                }
                let held = run.held.clone();
                let from = run.at;
                let part = &list[i..i + m];
                let grabs = part.iter().any(|x| matches!(x.1, Step::Grab(_) | Step::Beside(..) | Step::Edge(..) | Step::Free));
                // 무는 방법이 막히면 다음 방법으로. 답은 첫 까닭
                let (mut no, mut w) = (None, vec![]);
                let mut of: Vec<usize> = vec![];
                for k in 0..if grabs { 24 } else { 1 } {
                    let mut next = Run { way_no: k, ..run.clone() };
                    match plan(&mut next, &mut check, part, held.as_ref(), &from) {
                        Ok(x) => {
                            (run, w, of, no) = (next, x.0, x.1, None);
                            break;
                        }
                        Err((_, e)) if no.is_some() && e.starts_with(NO_WAY) => break,
                        Err(e) => no = no.or(Some(e)),
                    }
                }
                if let Some((n, e)) = no {
                    return Ok(fail(&log, n, e, &arm));
                }
                let (end, text) = match crate::moveto::send_seen(&arm, &w, false, in_hand(held.as_ref(), run.held.as_ref())) {
                    Ok(e) => e,
                    Err(e) => return Ok(fail(&log, n, e, &arm)),
                };
                let last = w.last().unwrap().1;
                if held.is_some() && lost(&text, crate::held::grip_empty_tick()) {
                    run.held = None;
                    return Ok(fail(&log, n, "the object slipped out of the jaws before it was put down".into(), &arm));
                }
                // 마지막 자리에 못 갔으면 막힌 것
                if let Some(j) = (0..5).find(|&j| (end[j] - last[j]).abs() > SHORT) {
                    return Ok(fail(&log, of[of.len() - 1], format!("joint {} stopped {:.0} ticks short: something is in the way", j + 1, (end[j] - last[j]).abs()), &arm));
                }
                if run.held.is_some() && !crate::rl::in_jaws(&arm)? {
                    run.held = None;
                    return Ok(fail(&log, of[of.len() - 1], if matches!(list[i + m - 1].1, Step::Grab(_)) { "the jaws closed on nothing" } else { "the object slipped out of the jaws on the way" }.into(), &arm));
                }
                run.at = end;
                if let Some(h) = &mut run.held {
                    h.jaw = end[5];
                }
                // 놓거나 민 물체의 새 자리로
                if list[i..i + m].iter().any(|(_, s)| matches!(s, Step::Place(_) | Step::PlaceOn(_) | Step::Beside(..) | Step::Edge(..) | Step::Free | Step::Push(..) | Step::Open)) {
                    check = crate::rl::Check::new(&run.robot, robot_xml, &run.objs)?;
                }
                log.push(json!({"steps": [n + 1, list[i + m - 1].0 + 1], "did": list[i..i + m].iter().map(|x| word(x.1)).collect::<Vec<_>>(), "s": secs(t.elapsed().as_secs_f64())}));
                i += m;
            }
        }
    }
    Ok(json!({"ok": true, "done": log, "holding": run.held.is_some(), "total_s": secs(t0.elapsed().as_secs_f64())}))
}

/// 다시 보고 집은 뒤의 지도와 집은 물체. 자리는 마지막으로 다시 본 곳(답의 then_at_mm)이다: 지도는 든 물체를 책상에서 빼거나 손을 따라 옮긴다
fn after_tries(mut objs: Vec<Obj>, was: Obj, r: &Value) -> (Vec<Obj>, Obj) {
    let i = objs.iter().position(|x| x.id == was.id);
    let o = i.map_or(was, |i| objs.remove(i));
    let mm = &r["tries"].as_array().and_then(|t| t.last()).unwrap_or(&Value::Null)["then_at_mm"];
    let o = match (mm[0].as_f64(), mm[1].as_f64()) {
        (Some(x), Some(y)) if (o.c[0] - x / 1e3).hypot(o.c[1] - y / 1e3) > 0.002 => o.moved([x / 1e3, y / 1e3], 0.0),
        _ => o,
    };
    objs.push(o.clone());
    (objs, o)
}

/// 미는 길(책상 위 두 점)에 걸리는 물체 가운데 첫 점에서 가장 가까운 것: 이것과는 닿아야 한다
fn pushed(objs: &[Obj], a: &V3, b: &V3) -> Option<u64> {
    let d = [b[0] - a[0], b[1] - a[1]];
    let l = d[0].hypot(d[1]).max(1e-6);
    // 아래로 누르기: 그 점 밑에 있는 가장 높은 것
    if l < 0.005 {
        return objs.iter().filter(|o| (o.c[0] - a[0]).hypot(o.c[1] - a[1]) < 0.5 * o.len.max(o.wid) && o.top > b[2] + kin::DESK_Z - 0.01).max_by(|x, y| x.top.total_cmp(&y.top)).map(|o| o.id);
    }
    objs.iter()
        .filter_map(|o| {
            let v = [o.c[0] - a[0], o.c[1] - a[1]];
            let (along, side) = ((v[0] * d[0] + v[1] * d[1]) / l, (v[0] * d[1] - v[1] * d[0]).abs() / l);
            let r = 0.5 * o.len.max(o.wid);
            (along > 0.0 && along - r < l + 0.01 && side < r + 0.01 && o.bottom < a[2] + kin::DESK_Z && o.top > a[2] + kin::DESK_Z - 0.01).then_some((along - r, o.id))
        })
        .min_by(|x, y| x.0.total_cmp(&y.0))
        .map(|x| x.1)
}

/// 이 요청이 쥐거나 나르는 물체의 번호(지도가 무엇을 들었는지 안다): 무는 것으로 끝나면 그것, 아니면 들고 시작한 것.
/// 지도는 번호를 무는 순간에만 읽으므로, 앞의 것을 놓고 새로 무는 요청에는 새 번호를 싣는다
fn in_hand(before: Option<&Held>, after: Option<&Held>) -> Option<u64> {
    after.or(before).map(|h| h.id)
}

/// 쥔 채 시작한 동작의 기록에서, 벌리기 전에 집게가 빈손 자리까지 닫혔나
fn lost(trace: &str, empty: f64) -> bool {
    trace
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter_map(|r| Some((r["cmd"][5].as_f64()?, r["read"][5].as_f64()?)))
        .take_while(|(cmd, read)| cmd < &(read + 30.0))
        .any(|(_, read)| read <= empty + crate::held::DROP_OVER_EMPTY)
}

/// 손이 책상 가까이(쉬는 자세처럼) 있나
fn low(robot: &Robot, t: &[f64; 6]) -> bool {
    robot.tcp(&model_q(robot, t)).p[2] < kin::DESK_Z + 0.05
}

/// 계획만: 물체 위에서 곧게 물어 5 cm 든 것으로
fn pick_like(run: &mut Run, what: &[String]) -> Result<(), String> {
    if run.held.is_some() {
        return Err("the jaws are full: place the object first".into());
    }
    let o = crate::moveto::find(&run.objs, &what.iter().map(String::as_str).collect::<Vec<_>>())?.clone();
    let at = [o.c[0], o.c[1], (o.bottom + 0.6 * (o.top - o.bottom)).max(kin::DESK_Z + 0.01)];
    let up = arm_q(&model_q(&run.robot, &UP));
    let seed = [pan_to(&run.robot, &at), up[1], up[2], up[3], up[4]];
    let q = reach(&run.robot, at, &seed, up[4]).ok_or_else(|| off_reach(at))?;
    run.held = Some(Held::new(&run.robot, &o, with(&q), 1700.0));
    let lift = reach(&run.robot, add(at, [0.0, 0.0, 0.05]), &q, up[4]).unwrap_or(q);
    run.at = run.way("", &lift, 1700.0).1;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn robot() -> Robot {
        let mut r = kin::load(&crate::calib::real_xml()).unwrap();
        r.apply_calib(&crate::calib::default_path()).unwrap();
        r.in_model()
    }
    fn cup(id: u64, c: [f64; 2]) -> Obj {
        Obj { id, name: "cup".into(), c, len: 0.05, wid: 0.05, bottom: kin::DESK_Z, top: kin::DESK_Z + 0.06, state: "seen".into(), ..Default::default() }
    }

    #[test]
    fn reads_steps_and_refuses_the_rest() {
        let s = parse("pick O3; go 200 100 120;\n place on tape ; push 250 0 30 to 300 0 30; open; close; rest").unwrap();
        assert_eq!(s[0], Step::Pick(vec!["O3".into()]));
        assert_eq!(s[1], Step::Go([0.2, 0.1, 0.12]));
        assert_eq!(s[2], Step::PlaceOn(vec!["tape".into()]));
        assert_eq!(s[3], Step::Push([0.25, 0.0, 0.03], [0.3, 0.0, 0.03]));
        assert_eq!(s.len(), 7);
        assert_eq!(parse("go by -60 0 0; press button").unwrap(), vec![Step::By([-0.06, 0.0, 0.0]), Step::Press(vec!["button".into()])]);
        for bad in ["", "place 1", "go 1 2", "push 1 2 3", "jump", "pick", "push 1 2 to 3 4 5"] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }

    /// 모르는 인자를 못 본 척하고 움직이지 않는다: 잘못 쓴 --mem 이면 다른 지도로 검사한다
    #[test]
    fn a_misspelt_option_does_not_move_the_arm() {
        let v: Vec<String> = ["seq", "close", "--mme", "m", "--arm", "127.0.0.1:1"].map(String::from).to_vec();
        assert!(job(&v, Path::new("none")).unwrap_err().contains("--mme"));
    }

    /// 놓을 때 쥔 물체의 바닥 가운데가 시킨 자리에 온다. 빈손으로 놓으라거나 쥔 채 밀라면 거절한다
    #[test]
    fn the_foot_of_the_object_lands_where_asked() {
        let mut run = Run { robot: robot(), objs: vec![cup(1, [0.24, 0.05])], at: UP, held: None, way_no: 0 };
        assert!(run.keys(&Step::Place([0.2, 0.0])).is_err());
        for to in [[0.24, -0.08], [0.20, 0.10], [0.28, 0.0]] {
            let mut run = Run { robot: robot(), objs: vec![cup(1, [0.24, 0.05])], at: UP, held: None, way_no: 0 };
            pick_like(&mut run, &["O1".into()]).unwrap();
            let h = run.held.clone().unwrap();
            assert!(run.keys(&Step::Push([0.2, 0.0, 0.03], [0.25, 0.0, 0.03])).is_err());
            let w = run.keys(&Step::Place(to)).unwrap();
            let low = w.iter().find(|x| x.0 == "lower").unwrap().1;
            let p = h.over(&run.robot, &model_q(&run.robot, &low));
            assert!((p[0] - to[0]).hypot(p[1] - to[1]) < 0.005 && (p[2] - kin::DESK_Z - GAP).abs() < 0.005, "{to:?} {p:?}");
            assert!(run.held.is_none() && (run.objs[0].c[0] - to[0]).abs() < 1e-9);
        }
    }

    /// 말로 준 자리: 옆은 닿지 않게, 가장자리는 윗면 안쪽에, 빈 자리는 모두에게서 떨어져
    #[test]
    fn places_in_words_become_points() {
        let book = Obj { id: 2, name: "book".into(), len: 0.18, wid: 0.12, top: kin::DESK_Z + 0.03, ..cup(2, [0.24, 0.0]) };
        let objs = [cup(1, [0.24, 0.14]), book];
        let at = |t: &str| spots(&objs, 1, &parse(t).unwrap()[0]).unwrap();
        let p = at("place beside book right")[0];
        assert!((p[0] - 0.24).abs() < 1e-9 && p[1] < -0.06 - 0.035 && p[2] == kin::DESK_Z, "{p:?}");
        let p = at("place edge of book far")[0];
        assert!((p[0] - (0.24 + 0.09 - EDGE)).abs() < 1e-9 && p[2] == kin::DESK_Z + 0.03, "{p:?}");
        assert!(at("place free").iter().all(|p| (p[0] - 0.24).abs() > 0.09 + 0.035 || p[1].abs() > 0.06 + 0.035));
        assert_eq!(parse("place beside left").unwrap()[0], Step::Beside(vec!["left".into()], None));
    }

    /// 하나를 놓고 다른 것을 무는 요청은 새로 무는 것의 번호를 싣는다
    #[test]
    fn a_grab_tells_the_map_what_it_takes() {
        let h = |id| Held { id, foot: [0.0; 3], grasp: [0.0; 6], jaw: 1500.0 };
        assert_eq!([in_hand(Some(&h(0)), Some(&h(1))), in_hand(None, Some(&h(1))), in_hand(Some(&h(0)), None), in_hand(None, None)], [Some(1), Some(1), Some(0), None]);
    }

    /// 두 번째에 집었을 때: 지도가 든 물체를 빼도 다시 본 자리의 그 물체로 이어 가고, 놓을 자리를 찾는다
    #[test]
    fn a_second_try_knows_where_the_object_was_caught() {
        let r = json!({"ok": true, "tries": [{"then_at_mm": [250, 40]}, {"then_at_mm": [270, 60]}]});
        for map in [vec![cup(2, [0.2, -0.1])], vec![cup(1, [0.271, 0.061]), cup(2, [0.2, -0.1])]] {
            let (objs, o) = after_tries(map, cup(1, [0.24, 0.05]), &r);
            assert!(o.id == 1 && (o.c[0] - 0.27).hypot(o.c[1] - 0.06) < 0.002, "{:?}", o.c);
            assert!(objs.len() == 2 && spots(&objs, 1, &Step::Place([0.2, 0.0])).is_ok());
        }
    }

    /// 벌리라고 하기 전에 빈손까지 닫혔으면 놓친 것, 벌린 뒤에 좁아지는 것은 아니다
    #[test]
    fn a_drop_on_the_way_is_noticed() {
        let t = |v: &[(f64, f64)]| v.iter().map(|(c, r)| json!({"cmd": [0, 0, 0, 0, 0, c], "read": [0, 0, 0, 0, 0, r]}).to_string()).collect::<Vec<_>>().join("\n");
        assert!(!lost(&t(&[(1540.0, 1600.0), (1541.0, 1601.0), (1930.0, 1610.0), (1930.0, 1340.0)]), 1340.0));
        assert!(lost(&t(&[(1540.0, 1600.0), (1333.0, 1450.0), (1333.0, 1341.0), (1930.0, 1345.0)]), 1340.0));
    }

    /// 밀기와 쥔 채 가기는 손끝이 곧은 길을 간다
    #[test]
    fn pushes_in_a_straight_line() {
        let mut run = Run { robot: robot(), objs: vec![], at: UP, held: None, way_no: 0 };
        let (a, b) = ([0.22, -0.04, 0.03], [0.28, 0.05, 0.03]);
        let w = run.keys(&Step::Push(a, b)).unwrap();
        let line: Vec<V3> = w.iter().filter(|x| x.0 == crate::rl::POLICY).map(|x| tip(&run.robot, &model_q(&run.robot, &x.1))).collect();
        // 물러나는 몫은 뺀다
        let n = line.iter().position(|p| (p[0] - b[0]).hypot(p[1] - b[1]) < 0.002).unwrap();
        let line = line[..=n].to_vec();
        assert!(line.len() > 3);
        for p in line {
            let k = (p[0] - a[0]) / (b[0] - a[0]);
            assert!((p[1] - a[1] - k * (b[1] - a[1])).abs() < 0.003 && (p[2] - kin::DESK_Z - 0.03).abs() < 0.003, "{p:?}");
        }
        assert!(w.iter().all(|x| (x.1[4] - UP[4]).abs() < 80.0), "손목이 돌아간다");
    }
}
