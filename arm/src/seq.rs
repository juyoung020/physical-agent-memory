//! `pam-arm seq "<단계>; <단계>; …" [--go]`: 순서를 한 번에 받아 끝까지 이어 한다. 실패한 단계에서만 멈추고 까닭을 답한다.
//!
//! 단계(자리는 mm, 높이는 책상에서):
//! - `pick <물체>`: 학습한 정책(rl.rs)과 물체의 면에서 셈한 물기 가운데 물리에서 가장 자주 되는 것으로 집는다([`crate::choose`]). 놓치면 다시 보고 다시 고른다.
//! - `place <x> <y>` · `place on <물체>`: 쥔 물체의 바닥 가운데를 그 자리에(그 물체 위에) 놓고 물러난다.
//! - `place beside <물체> [left|right|near|far]` · `place edge of <물체> [방향]` · `place free`: 지도에서 그런 자리를 골라([`spots`]) 놓는다.
//! - `go <x> <y> <z>`: 손끝을 그 점으로. 쥔 채면 곧은 길로 끌고 간다(서랍 당기기).
//! - `press <물체>`: 오므린 손끝으로 윗면 가운데를 누르고 뗀다(단추).
//! - `go by <dx> <dy> <dz>`: 지금 자리에서 그만큼 곧게(쥔 채면 당기기 · 밀기).
//! - `push <x> <y> <z> to <x> <y> <z>`: 오므린 손끝으로 첫 점에서 둘째 점까지 곧게 밀고 물러난다.
//! - `grab <물체>`: 정책 없이 위에서 곧게 내려가 짧은 쪽을 문다(손잡이).
//! - `open`(쥐었으면 놓고 위로 물러남) · `close` · `rest`.
//!
//! 이어진 손 단계(go · push · open · close · place)와 그 뒤의 `rest`, 다음 `pick` 이 정책을 켤 자세까지 가는 길은 서보 서버에 한 요청으로 보내 사이에 서지 않는다.
//! 정책(스트림)과 만나는 곳에서는 팔이 멈추기를 기다리지 않는다. `grab` 뒤에는 쥐었는지 보고 간다.
//! 옮긴 물체의 새 자리는 여기([`Run::objs`])가 알고 다음 단계에 넘긴다. 지도가 돌고 있으면 놓은 물체를 지도에서도 확인한다([`eyes`]).
//! 놓기 전에 놓은 뒤를 물리로 돌려 보고, 서지 못할 자리면 옆의 설 수 있는 자리를 고른다([`stand`]).
//! 단계마다 [`Step`] 하나라, 뒤에 `place` 나 `go` 를 정책으로 바꿔 끼울 때 이 파일의 [`Run::keys`] 만 고치면 된다.
mod eyes;
#[cfg(test)]
mod hand_tests;
pub(crate) mod stand;

use crate::act::Obj;
use crate::choose::{Choosing, How};
use crate::moveto::{UP, Way, solid};
use crate::motion::{SHORT, SHORT_WHY};
use eyes::{Eyes, Goal, NEAR, Seen};
use stand::{Hand, Lab, Rest};
use crate::source::{ArmAddr, REST, model_q, ticks};
use kin::{Robot, V3, add, col, mtv, mv, norm, scale, sub};
use serde_json::{Value, json};
use rayon::prelude::*;
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::{Duration, Instant};

pub const HELP: &str = "pam-arm seq \"<step>; <step>; …\" [--mem <memory folder>] [--arm host:port] [--go]
  does several things in a row without asking in between, and stops at the first step that fails. One line of JSON: ok, and for a failure
  step (its number, from 1), did, why, and holding (whether an object is still in the jaws). The arm stays where it stopped.
  With a running live map every placed object is looked for on the map while the arm goes on: seen = how far from its goal the map has it
  (null: no photo of it yet), and the list stops when that is more than 30 mm.
  Places are millimetres from the arm's base (x ahead, y left), heights are above the desk.
    pick <O<id>|name|x y>       grasp an object, up to 3 tries; the way to grasp it is chosen by trying several in the physics while the arm is on its way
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
/// 옮기는 길이 막히면 이만큼(m) 더 높이 들고 가 본다: 정책은 물체를 5 cm 만 들어, 옆에 선 컵이나 상자에 걸린다
/// 그래도 막히면 팔을 접어(물체를 받침대에서 이만큼(m) 안으로) 돈다: 시리얼 상자처럼 높은 것은 손목 카메라가 넘지 못한다
const HIGHER: [(f64, Option<f64>); 6] = [(0.0, None), (0.03, None), (0.06, None), (0.1, None), (0.06, Some(0.16)), (0.1, Some(0.19))];
/// 지도의 윗면은 이만큼(m) 틀린다: 쥔 물체의 가장 낮은 점이 이만큼 밑에 있어도 그 위에 있는 것
const UNDER: f64 = 0.01;
/// 이보다(rad) 기울여 놓으면 넘어질 수 있다. 손 안의 자세를 알면(물리로 미리 본다, stand.rs) 더 기운 것도 해 본다
const TILT: f64 = 0.26;
const TILT_SEEN: f64 = 0.8;
/// 옆이나 빈 자리에 놓을 때 다른 물체와의 사이, 가장자리에서 안쪽으로 남기는 거리(m)
const ROOM: f64 = 0.012;
const EDGE: f64 = 0.02;
/// 놓은 물체의 윗면 위로 손끝이 이만큼(m) 나온 뒤에 옆으로 간다: 뻗은 어깨는 오르며 12 mm 쯤 처지고, 턱에 기댄 컵의 입은 8 mm 쯤 더 높다
const CLEAR_TOP: f64 = 0.035;
/// 시킨 자리에 놓으면 넘어질 때 대신 볼 자리(m): 놓인 것으로 치는 거리(eyes::NEAR) 안에서
const NUDGE: [V3; 16] = {
    let (a, b, c, d) = (0.014, 0.01, 0.025, 0.018);
    [
        [a, 0.0, 0.0], [-a, 0.0, 0.0], [0.0, a, 0.0], [0.0, -a, 0.0], [b, b, 0.0], [-b, -b, 0.0], [b, -b, 0.0], [-b, b, 0.0],
        [c, 0.0, 0.0], [-c, 0.0, 0.0], [0.0, c, 0.0], [0.0, -c, 0.0], [d, d, 0.0], [-d, -d, 0.0], [d, -d, 0.0], [-d, d, 0.0],
    ]
};
/// 한꺼번에 돌려 볼 다른 자리의 수
const OTHERS: usize = 10;
/// 놓은 뒤 집게를 벌리는 틱. 턱이 옆 물체를 치지 않게 다 벌리지 않는다
const LET_GO: f64 = 330.0;
/// 이만큼(틱) 벌어지면 물체에서 떨어진 것이라 물러나기 시작하고, 나머지는 물러나며 벌린다
const LET_FREE: f64 = 130.0;
/// 놓으러 내려가는 동안 집게의 목표는 문 자리에서 이만큼(틱) 안쪽: 서보 서버가 쥐는 힘(61 틱)을 다 내면서, 벌리는 키가 문 자리까지 돌아오는 데 시간을 쓰지 않는다
const READY: f64 = 75.0;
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
/// 지나가는 경유점은 그 시각부터 이만큼(s) 안에 가장 가까웠던 때로 본다: 길을 섞는 창 + 서보의 늦음
const PASS: f64 = 0.5;
/// 놓는 키가 끝난 뒤 이만큼(s)부터 찍힌 사진으로 놓은 자리를 확인한다: 턱은 키보다 늦게 열린다
const LET_S: f64 = 0.5;
/// 놓은 물체를 본 사진이 지도에 오르기를 쉬는 자세에 와서 더 기다리는 시간: 사진 한 장을 나누는 데 1 초쯤 걸린다
const MAPPED: Duration = Duration::from_millis(1200);
/// 다 빠르게 옮길 때 손 안에서 이만큼(m)까지만 더 미끄러지면 그렇게 간다
const BRISK: f64 = 0.003;
/// 집기를 시작할 자세에 와서 고르기를 많아야 이만큼 더 기다린다. 대개 가는 동안 끝나 있고, 다른 일로 바쁜 PC 에서만 기다린다: 헛집고 다시 집는 데는 6 초가 든다
const CHOOSE: Duration = Duration::from_secs(5);
/// 무는 방법 · 말로 준 놓을 자리에서 볼 것의 수
const WAYS: usize = 24;
/// 빈 자리를 찾을 때 길까지 셈해 보는 자리 수
const ROOMS: usize = 40;
/// 한 물체를 집어 보는 횟수
const TRIES: usize = 3;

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

/// 이 물체 위에 놓을 때의 높이. 깔린 종이는 그려진 두께가 아니라 책상
fn top_of(o: &Obj) -> f64 {
    if solid::sheet(o) { kin::DESK_Z } else { o.top }
}

/// 쥔 물체(held)의 바닥 가운데가 갈 자리 후보, 좋은 것부터. 옆과 빈 자리는 책상 위이고, 다른 물체에서 물체의 둘레 + ROOM 만큼 떨어진 곳만
fn spots(objs: &[Obj], held: u64, s: &Step) -> Result<Vec<V3>, String> {
    let find = |w: &[String]| crate::moveto::find(objs, &w.iter().map(String::as_str).collect::<Vec<_>>());
    let me = objs.iter().find(|o| o.id == held).ok_or("the held object is not on the map")?;
    // 손과 함께 돌 수 있으니 둘레는 가장 먼 끝으로
    let round = me.outline.iter().map(|p| p[0].hypot(p[1])).fold(0.0, f64::max);
    let mine = if round > 0.0 { round } else { 0.5 * me.len.hypot(me.wid) };
    let clear = |x: f64, y: f64, sheets: bool| {
        objs.iter()
            .filter(|o| o.id != held && o.top > kin::DESK_Z + 0.004 && (sheets || !solid::sheet(o)))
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
            return Ok(vec![[o.c[0], o.c[1], top_of(o)]]);
        }
        Step::Beside(w, d) => {
            let o = find(w)?;
            around(d).into_iter().flat_map(|u| [ROOM, 0.03, 0.05].map(|gap| { let l = reach_of(o, u) + mine + gap; [o.c[0] + l * u[0], o.c[1] + l * u[1], kin::DESK_Z] })).filter(|p| clear(p[0], p[1], false) > ROOM - 0.003).collect()
        }
        Step::Edge(w, d) => {
            let o = find(w)?;
            // 가운데(무게중심)가 윗면 안쪽 EDGE 에 남게
            around(d).into_iter().map(|u| { let l = (reach_of(o, u) - EDGE).max(0.0); [o.c[0] + l * u[0], o.c[1] + l * u[1], top_of(o)] }).collect()
        }
        Step::Free => {
            let mut v: Vec<V3> = vec![];
            for i in 0..=16 {
                for j in -18..=18 {
                    let (r, a) = (0.15 + 0.01 * i as f64, 0.05 * j as f64);
                    v.push([r * a.cos(), r * a.sin(), kin::DESK_Z]);
                }
            }
            v.retain(|p| clear(p[0], p[1], false) > 2.0 * ROOM);
            // 종이 없는 데가 있으면 거기로
            let bare: Vec<V3> = v.iter().filter(|p| clear(p[0], p[1], true) > 2.0 * ROOM).copied().collect();
            if bare.is_empty() { v } else { bare }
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
    /// 자세 at 에서, 물체가 똑바로 서 있다면 손의 접근 축이 향할 곳(세계)과, 물체가 지도의 자리에서 돈 각
    at: [f64; 6],
    lean: V3,
    turn: f64,
    /// 물체의 꼭짓점들(집게 틀). 손 안에서 기운 것을 알 때만([`Held::seen`])
    pts: Vec<V3>,
}

impl Held {
    /// 물체 o 를 자세 q(모델 rad)에서 물었다
    fn new(robot: &Robot, o: &Obj, q: [f64; 6], jaw: f64) -> Held {
        let h = robot.tcp(&q);
        Held { id: o.id, foot: mtv(&h.r, sub([o.c[0], o.c[1], o.bottom], h.p)), grasp: q, jaw, at: q, lean: col(&h.r, 0), turn: 0.0, pts: vec![] }
    }

    /// 물리로 되풀이해 안, 손 안의 진짜 자세로 고친다
    fn seen(&mut self, robot: &Robot, h: &Hand) {
        let g = robot.tcp(&h.q);
        let mine = |p: V3| mtv(&g.r, sub(p, g.p));
        // 물체를 똑바로 세우는 가장 작은 돌림
        let up = col(&h.r, 2);
        let axis = kin::cross(up, [0.0, 0.0, 1.0]);
        let l = norm(axis);
        let right = if l < 1e-6 { [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] } else { kin::axis_angle(scale(axis, 1.0 / l), up[2].clamp(-1.0, 1.0).acos()) };
        let stood = kin::mm(&right, &h.r);
        (self.foot, self.at, self.lean) = (mine(h.foot()), h.q, mv(&right, col(&g.r, 0)));
        (self.turn, self.pts) = (stood[1][0].atan2(stood[0][0]), h.points().into_iter().map(mine).collect());
    }

    fn tilt(&self) -> f64 {
        if self.pts.is_empty() { TILT } else { TILT_SEEN }
    }

    /// 손이 자세 q 에 있을 때 물체의 가장 낮은 점(m)
    fn lowest(&self, robot: &Robot, q: &[f64; 5]) -> Option<f64> {
        let h = robot.tcp(&[q[0], q[1], q[2], q[3], q[4], self.at[5]]);
        self.pts.iter().map(|p| h.p[2] + kin::dot(h.r[2], *p)).min_by(f64::total_cmp)
    }

    /// 바닥 가운데를 at 에. 손 안에서 기운 물체는 가장 낮은 점이 at 의 높이에 오게 그만큼 든다: 가운데로 맞추면 가장자리가 받침을 누른다
    fn put(&self, robot: &Robot, at: V3, seed: &[f64; 5]) -> Option<([f64; 5], f64)> {
        let r = self.put_foot(robot, at, seed)?;
        match self.lowest(robot, &r.0).map(|z| at[2] - z).filter(|d| *d > 0.002) {
            Some(d) => self.put_foot(robot, add(at, [0.0, 0.0, d]), &r.0),
            None => Some(r),
        }
    }

    /// 바닥 가운데를 at(세계)에 두는 팔 자세. 손의 기울기는 되도록 물 때와 같게(물체가 선 채로 내려오게), 손목은 그대로. 답: 자세와 물 때보다 더 기운 각(rad)
    fn put_foot(&self, robot: &Robot, at: V3, seed: &[f64; 5]) -> Option<([f64; 5], f64)> {
        let (g, lean) = (self.at, self.lean);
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
    /// `close` 로 닫은 채인가: 무엇을 물었는지는 모르지만 `open` 까지 놓지 않는다. 적어도 이만큼(틱) 벌려야 놓인다: 닫기 전의 집게
    shut: Option<f64>,
    /// 무엇인지 모르는 것을 문 채 시작했다: 놓은 뒤 위로 물러난다
    full: bool,
    /// grab 의 몇째 방법(손목 돌림)으로 물까 · 놓을 자리의 몇째 것
    way_no: usize,
    /// 놓으러 갈 때 더 드는 높이와 접는 거리([`HIGHER`])
    high: (f64, Option<f64>),
    /// `open` 이 든 것을 받치는 면까지 내리지 않고 그 자리에서 놓는다: 내리는 길이 막혔을 때
    drop: bool,
    /// 마지막으로 푼 grab 의 방법들: 막히면 다음 방법으로 다시 계획할 때 또 풀지 않는다
    bites: Rc<RefCell<Option<(Asked, Bites)>>>,
}

/// 무엇을 어느 자세에서 물려 했나 · 그 답
type Asked = (u64, [f64; 5], [f64; 5]);
type Bites = Result<Vec<([f64; 5], f64)>, String>;

impl Run {
    fn new(robot: Robot, objs: Vec<Obj>, at: [f64; 6]) -> Run {
        Run { robot, objs, at, held: None, shut: None, full: false, way_no: 0, high: (0.0, None), drop: false, bites: Default::default() }
    }

    fn find(&self, what: &[String]) -> Result<&Obj, String> {
        crate::moveto::find(&self.objs, &what.iter().map(String::as_str).collect::<Vec<_>>())
    }

    /// [`grab_poses`], 같은 물음이면 앞의 답
    fn bites(&self, o: &Obj, seed: &[f64; 5]) -> Bites {
        let ask = (o.id, [o.c[0], o.c[1], o.yaw, o.top, o.bottom], *seed);
        let mut b = self.bites.borrow_mut();
        if b.as_ref().is_none_or(|x| x.0 != ask) {
            *b = Some((ask, grab_poses(&self.robot, o, seed)));
        }
        b.as_ref().unwrap().1.clone()
    }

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

    /// 놓은 물체에서 곧게 위로: 손끝이 물체의 윗면(top) 위로 나올 때까지. 덜 오르면 컵 안의 턱이 쉬러 가는 길에 컵을 끌고 간다
    /// 끝까지 닿지 못하면 닿는 데까지, 늘 오르던 만큼도 못 오르면 Err
    fn clear_up(&self, from: V3, top: f64, seed: &[f64; 5], grip: f64) -> Result<Vec<Way>, String> {
        let up = |d: f64| self.line(crate::moveto::GLIDE, from, add(from, [0.0, 0.0, d]), seed, grip);
        let least = OVER + 0.02;
        let mut d = (top + CLEAR_TOP - from[2]).max(least);
        while d > least {
            if let Ok(w) = up(d) {
                return Ok(w);
            }
            d -= LINE;
        }
        up(least)
    }

    /// 손이 자세 q 에 있을 때, 쥔 물체의 가장 낮은 점이 그 밑의 면(책상이나 다른 물체의 윗면) 위로 떠 있는 높이(m). 손잡이는 서랍에 달려 있어 None
    fn hangs(&self, q: &[f64; 6]) -> Option<f64> {
        let h = self.held.as_ref().filter(|h| mate(&self.objs, h.id).is_none())?;
        let foot = h.over(&self.robot, q);
        let low = h.lowest(&self.robot, &arm_q(q)).unwrap_or(foot[2]);
        let under = self.objs.iter().filter(|o| {
            let d = [foot[0] - o.c[0], foot[1] - o.c[1]];
            let l = d[0].hypot(d[1]).max(1e-6);
            o.id != h.id && l < reach_of(o, [d[0] / l, d[1] / l]) && o.top < low + UNDER
        });
        Some(low - under.map(|o| o.top).fold(kin::DESK_Z, f64::max))
    }

    /// 자세 q 에서 쥔 물체를 받치는 면까지 곧게 내리는 길. 이미 닿아 있거나, 그 길을 쓰지 않기로 했거나, 손이 거기 닿지 않으면 None
    fn set_down(&self, q: &[f64; 6], hold: f64) -> Option<Vec<Way>> {
        let d = self.hangs(q).filter(|d| !self.drop && *d > 2.0 * GAP)? - GAP;
        let p = tip(&self.robot, q);
        let mut w = self.line(crate::moveto::GLIDE, p, sub(p, [0.0, 0.0, d]), &arm_q(q), hold).ok()?;
        w.last_mut()?.0 = "lower";
        Some(w)
    }

    /// 손 단계 하나의 경유점. 지금 자세(self.at)에서 시작해 끝 자세로 옮겨 놓는다
    fn keys(&mut self, s: &Step) -> Result<Vec<Way>, String> {
        let grip = self.at[5];
        let q0 = model_q(&self.robot, &self.at);
        let seed = arm_q(&q0);
        let world = |p: &V3| [p[0], p[1], p[2] + kin::DESK_Z];
        // 쥔 것은 여는 단계까지 같은 힘으로 조인다
        let hold = if self.held.is_some() || self.shut.is_some() { kin::GRIP_TICK0 } else { grip };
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
                vec![self.way("go", &reach(&self.robot, p, &from, seed[4]).ok_or_else(|| off_reach(p))?, hold)]
            }
            Step::Press(what) => {
                let o = self.find(what)?;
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
                    [one] => match self.way_no {
                        0 => one,
                        k => add(one, *NUDGE.get(k - 1).ok_or_else(|| format!("{NO_WAY} to put it there"))?),
                    },
                    _ => *all
                        .iter()
                        .filter(|p| h.put(&self.robot, add(**p, [0.0, 0.0, GAP]), &seed).is_some_and(|q| q.1 < h.tilt()) && h.put(&self.robot, add(**p, [0.0, 0.0, OVER]), &seed).is_some())
                        .nth(self.way_no)
                        .ok_or_else(|| format!("{NO_WAY} to put it there"))?,
                };
                let far = || format!("the held object cannot be set down at ({:.0}, {:.0}) mm the way it is held", to[0] * 1e3, to[1] * 1e3);
                // 책상에 놓인 채 문 것이면 먼저 곧게 든다
                let rise = to[2] + OVER + self.high.0 - h.over(&self.robot, &q0)[2];
                let mut w = vec![];
                let mut seed = seed;
                if rise > 0.01 {
                    let p = tip(&self.robot, &q0);
                    // 이미 높이 들어 더 곧게는 못 오르면 오르는 데까지만: 나머지 길은 검사가 본다
                    w = (0..).map(|k| rise - k as f64 * LINE).take_while(|d| *d > 0.01).find_map(|d| self.line(crate::moveto::GLIDE, p, add(p, [0.0, 0.0, d]), &seed, hold).ok()).unwrap_or_default();
                    seed = w.last().map_or(seed, |x| arm_q(&model_q(&self.robot, &x.1)));
                }
                let mut above = vec![];
                if let Some(near) = self.high.1 {
                    let now = h.over(&self.robot, &with(&seed));
                    for p in [now, to] {
                        let k = (near / p[0].hypot(p[1])).min(1.0);
                        seed = h.put(&self.robot, [k * p[0], k * p[1], to[2] + OVER + self.high.0], &seed).ok_or_else(far)?.0;
                        above.push(self.way("over", &seed, hold));
                    }
                }
                if self.high.0 > 0.0 {
                    seed = h.put(&self.robot, add(to, [0.0, 0.0, OVER + self.high.0]), &seed).ok_or_else(far)?.0;
                    above.push(self.way("over", &seed, hold));
                }
                let over = h.put(&self.robot, add(to, [0.0, 0.0, OVER]), &seed).ok_or_else(far)?.0;
                let (down, tilt) = h.put(&self.robot, add(to, [0.0, 0.0, GAP]), &over).ok_or_else(far)?;
                if tilt > h.tilt() {
                    return Err(format!("{}: it would lean by {:.0} degrees", far(), tilt.to_degrees()));
                }
                let (open, free) = (h.jaw + LET_GO, h.jaw + LET_FREE);
                let snug = (h.jaw - READY).max(kin::GRIP_TICK0);
                let up = arm_q(&model_q(&self.robot, &self.way("", &over, open).1));
                // 고정 턱은 물체에 붙어 있다: 곧게 위로 빠진다
                let low = tip(&self.robot, &with(&down));
                let tall = self.objs.iter().find(|o| o.id == h.id).map_or(0.0, |o| o.top - o.bottom);
                let lift = self.clear_up(low, to[2] + tall, &down, open).unwrap_or_else(|_| vec![self.way("back", &up, open)]);
                w.extend(above);
                w.extend([self.way("over", &over, hold), self.way("lower", &down, snug), self.way("open", &down, free)]);
                w.extend(lift);
                // 놓은 물체는 이제 거기 있다
                let to2 = [to[0], to[1]];
                if let Some(o) = self.objs.iter_mut().find(|o| o.id == h.id) {
                    let dz = to[2] - o.bottom;
                    *o = o.moved(to2, h.turn + turn_of(&self.robot, &h.at, &with(&down)));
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
                let o = self.find(what)?.clone();
                let ways = self.bites(&o, &seed)?;
                let (q, open) = *ways.get(self.way_no).ok_or_else(|| format!("{NO_WAY} to close on O{}", o.id))?;
                let p = tip(&self.robot, &with(&q));
                // 위에서 곧게: 끝 자세에서 거꾸로 올라가며 푼다(손목 돌림이 이어지게)
                let mut w = self.line(crate::rl::POLICY, p, add(p, [0.0, 0.0, OVER]), &q, open)?;
                w.reverse();
                w[0].0 = "over";
                w.push(self.way(crate::rl::POLICY, &q, open));
                w.push(self.way("close", &q, kin::GRIP_TICK0));
                w.push(self.way("hold", &q, kin::GRIP_TICK0));
                (self.held, self.shut) = (Some(Held::new(&self.robot, &o, with(&q), open)), None);
                w
            }
            Step::Open => {
                // 닫고 문 것은 얼마나 두꺼운지 모른다: 적어도 닫기 전만큼 벌린다
                let (was, full) = (self.shut.take().unwrap_or(0.0), std::mem::take(&mut self.full));
                let open = (self.held.as_ref().map_or(grip, |h| h.jaw) + LET_GO).max(was);
                // 든 것은 떨어뜨리지 않고 받치는 면까지 곧게 내려 놓는다
                let down = self.set_down(&q0, hold).unwrap_or_default();
                self.at = down.last().map_or(self.at, |x| x.1);
                let q0 = model_q(&self.robot, &self.at);
                let seed = arm_q(&q0);
                let mut w = down;
                w.push(("open", with5(self.at, open)));
                let held = self.held.take();
                if let Some(h) = &held {
                    // 끌어온 것은 지금 손이 있는 데에 있다(손잡이면 서랍도 함께)
                    let foot = h.over(&self.robot, &q0);
                    if let Some(k) = self.objs.iter().position(|o| o.id == h.id) {
                        let d = [foot[0] - self.objs[k].c[0], foot[1] - self.objs[k].c[1]];
                        let turn = if mate(&self.objs, h.id).is_some() { 0.0 } else { h.turn + turn_of(&self.robot, &h.at, &q0) };
                        let mate = mate(&self.objs, h.id);
                        for o in self.objs.iter_mut().filter(|o| o.id == h.id || Some(o.id) == mate) {
                            *o = o.moved([o.c[0] + d[0], o.c[1] + d[1]], turn);
                        }
                    }
                }
                if held.is_some() || full {
                    let p = tip(&self.robot, &q0);
                    let up = |d: f64| self.line(crate::moveto::GLIDE, p, add(p, [0.0, 0.0, d]), &seed, open);
                    // 모르는 것을 높이 든 채였으면 오르는 데까지만 오르고라도 놓는다
                    w.extend(if full { (0..4).find_map(|k| up(OVER + 0.02 - k as f64 * LINE).ok()).unwrap_or_default() } else { up(OVER + 0.02)? });
                }
                w
            }
            Step::Close => {
                self.shut = self.shut.or(Some(grip));
                vec![("close", with5(self.at, kin::GRIP_TICK0)), ("hold", with5(self.at, kin::GRIP_TICK0))]
            }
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
    let turns: Vec<([f64; 2], f64, f64, f64)> = sides.iter().flat_map(|&(u, wide, open)| (0..=40).map(move |k| (u, wide, open, lo + (hi - lo) * k as f64 / 40.0))).collect();
    let mut all: Vec<(f64, f64, [f64; 5], f64)> = turns
        .into_par_iter()
        .filter_map(|(u, wide, open, roll)| {
            let mut at = mid;
            let mut hit = None;
            for _ in 0..4 {
                let Some(q) = reach(robot, at, &[pan, seed[1], seed[2], seed[3], roll], roll) else { break };
                let h = crate::rlgrasp::Hand::of(robot, &[q[0], q[1], q[2], q[3], q[4], grip(open)]);
                let d = sub(h.moving, h.fixed);
                let l = d[0].hypot(d[1]).max(1e-9);
                let d = [d[0] / l, d[1] / l];
                let along = (d[0] * u[0] + d[1] * u[1]).abs();
                // 고정 턱의 안쪽 면이 물체 옆면에서 GRAB_NEAR 떨어지게
                let off = [0, 1].map(|k| o.c[k] - d[k] * (0.5 * wide + GRAB_NEAR) - h.fixed[k]);
                hit = Some((q, along, off[0].hypot(off[1])));
                // 다 맞았거나, 자리를 옮겨도 닫는 축이 맞을 리 없는 돌림
                if off[0].hypot(off[1]) < 5e-4 || along < 0.8 {
                    break;
                }
                at = [at[0] + off[0], at[1] + off[1], at[2]];
            }
            // 5° 어긋남은 손목 30° 와 같게 친다
            hit.filter(|h| h.2 < 0.002 && h.1 > 0.94).map(|(q, along, _)| (along.min(1.0).acos() * 6.0 + (roll - seed[4]).abs(), roll, q, open))
        })
        .collect();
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

/// 자세 from 에서, 방금 놓은 물체 id 가 손목 화면에 들어오는 자세를 지나 쉬러 가는 길. 볼 자세가 없거나 막혔으면 None
fn home_past(run: &Run, xml: &Path, check: &mut crate::rl::Check, from: &[f64; 6], id: u64) -> Option<Vec<Way>> {
    let (o, others): (Vec<&Obj>, Vec<&Obj>) = run.objs.iter().partition(|o| o.id == id);
    let look = crate::look::from_here(&run.robot, from, o.first()?, &others.into_iter().map(crate::rl::thing).collect::<Vec<_>>())?;
    // 잠깐 서면 지도가 그 사진을 먼저 본다(docs/delay.md)
    let w = vec![("see", look), ("seen", look)];
    let ok = check.path(&run.robot, &[("start", *from), w[0]], json!({"ok": true}))["ok"] == true;
    let home = ok.then(|| crate::moveto::way_home(&run.robot, xml, check, &run.objs, &look).ok()).flatten()?;
    Some([w, home].concat())
}

/// 이어진 손 단계들을 지금 자세 from 에서 계획하고 지도와 견준다. 답: 경유점, 경유점마다 몇째 단계인가
fn plan(run: &mut Run, check: &mut crate::rl::Check, part: &[(usize, &Step)], held: Option<&Held>, from: &[f64; 6]) -> Result<(Vec<Way>, Vec<usize>), (usize, String)> {
    let n = part[0].0;
    let before = run.objs.clone();
    // 낮은 데서 시작하면 먼저 든다
    let (mut w, mut of): (Vec<Way>, Vec<usize>) = (vec![], vec![]);
    if held.is_none() && low(&run.robot, from) {
        // 무엇을 문 채면 계속 조인다: 지금 자리를 목표로 걸면 힘이 0 이 된다
        run.at = with5(crate::moveto::up_from(from), if run.shut.is_some() { kin::GRIP_TICK0 } else { from[5] });
        w.push(("up", run.at));
        of.push(n);
    }
    let (k, o, put) = group(run, part)?;
    // 든 것을 놓은 뒤의 첫 자세까지의 경유점 수와 그때의 물체들
    let put = put.map(|(at, objs)| (w.len() + at, objs));
    w.extend(k);
    of.extend(o);
    let mut full = vec![("start", *from)];
    full.extend(w.iter().copied());
    let under = part.iter().find_map(|(_, s)| match s {
        Step::PlaceOn(what) | Step::Edge(what, _) => crate::moveto::find(&before, &what.iter().map(String::as_str).collect::<Vec<_>>()).ok().map(|o| o.id),
        _ => None,
    });
    // 미는 길에 있는 것에는 모두 닿아도 된다: 선이 얹힌 치약처럼 겹쳐 있으면 하나만 골라 닿을 수 없다
    let soft: Vec<u64> = part.iter().filter_map(|(_, s)| if let Step::Push(a, b) = s { Some(in_way(&before, a, b)) } else { None }).flatten().map(|x| x.1).collect();
    check.follow(&run.robot, &before);
    check.ignore(&soft);
    check.carry(held.map(|h| (h.id, model_q(&run.robot, from), h.grasp)), under, held.and_then(|h| mate(&before, h.id)), &run.robot);
    // 정책은 물체를 몇 cm 밀며 문다: 알면 진짜 자리로
    if let Some(h) = held.filter(|h| !h.pts.is_empty()) {
        let q = model_q(&run.robot, from);
        check.hold_at(h.over(&run.robot, &q), h.turn + turn_of(&run.robot, &h.at, &q));
    }
    let touch = part.iter().find_map(|(_, s)| match s {
        Step::Push(a, b) => pushed(&before, a, b),
        Step::Press(what) => crate::moveto::find(&before, &what.iter().map(String::as_str).collect::<Vec<_>>()).ok().map(|o| o.id),
        Step::Grab(_) => run.held.as_ref().map(|h| h.id),
        _ => None,
    });
    check.target(touch.unwrap_or(u64::MAX));
    let bad = |r: Value, from: usize| {
        let at = r["segment"].as_u64().map_or(n, |k| of[(from + k as usize).min(of.len() - 1)]);
        Err((at, r["why"].as_str().unwrap_or("the way is not clear").to_string()))
    };
    let r = check.path(&run.robot, &full, json!({"ok": true}));
    if r["ok"] != true {
        return bad(r, 0);
    }
    // 위에서는 든 것과 손이 닿는 것을 끝까지 넘긴다: 놓은 뒤의 길은 그것이 놓인 자리와 다시 견준다
    if let Some((at, objs)) = put.filter(|p| p.0 < w.len()) {
        check.follow(&run.robot, &objs);
        check.ignore(&soft);
        check.target(touch.unwrap_or(u64::MAX));
        let r = check.path(&run.robot, &full[at..], json!({"ok": true}));
        if r["ok"] != true {
            return bad(r, at);
        }
    }
    Ok((w, of))
}

/// [`plan`], 놓으러 가는 길이 막히면 더 높이 들고([`HIGHER`]). 답은 첫 까닭
fn plan_high(run: &mut Run, check: &mut crate::rl::Check, part: &[(usize, &Step)], held: Option<&Held>, from: &[f64; 6]) -> Result<(Vec<Way>, Vec<usize>), (usize, String)> {
    let mut no = None;
    for high in HIGHER {
        let mut next = Run { high, ..run.clone() };
        match plan(&mut next, check, part, held, from) {
            Ok(x) => {
                *run = next;
                return Ok(x);
            }
            Err(e) => no = no.or(Some(e)),
        }
        // `open` 앞에 내리는 길이 막힌 것이면 그 자리에서 놓는다
        if !run.drop && held.is_some() && part.iter().any(|x| *x.1 == Step::Open) {
            let mut next = Run { drop: true, ..run.clone() };
            if let Ok(x) = plan(&mut next, check, part, held, from) {
                *run = Run { drop: false, ..next };
                return Ok(x);
            }
        }
        if held.is_none() || !part.iter().any(|x| puts(x.1)) {
            break;
        }
    }
    Err(no.unwrap())
}

/// [`plan_high`], 막히면 다음 무는 방법 · 다음 놓을 자리로. 시킨 자리에 놓을 수 없을 만큼 옆 물체와 가까우면 놓인 것으로 치는 거리([`NEAR`]) 안의 빈 자리로. most = 고를 것이 많을 때 볼 방법의 수. 답은 첫 까닭
fn seek(run: &mut Run, check: &mut crate::rl::Check, part: &[(usize, &Step)], held: Option<&Held>, from: &[f64; 6], most: usize) -> Result<(Vec<Way>, Vec<usize>), Stop> {
    let many = part.iter().any(|x| matches!(x.1, Step::Grab(_) | Step::Beside(..) | Step::Edge(..) | Step::Free));
    let exact = held.is_some() && part.iter().any(|x| matches!(x.1, Step::Place(_) | Step::PlaceOn(_)));
    let before = run.clone();
    let mut no: Option<Stop> = None;
    for k in 0..if many { most } else if exact { NUDGE.len() + 1 } else { 1 } {
        if k > 0 && !many {
            let s = part.iter().find(|x| puts(x.1)).unwrap().1;
            check.follow(&before.robot, &before.objs);
            let mut taken = |k| laid(&before, s, k).is_none_or(|(o, on)| check.blocked(&o, on).is_some());
            // 길만 막힌 것은 자리를 조금 옮겨도 풀리지 않는다
            let near = |e: &str| e.contains(" would hit O") && [" on lower ", " on open "].iter().any(|s| e.contains(s));
            if k == 1 && !(no.as_ref().is_some_and(|e| near(&e.1)) || laid(&before, s, 0).is_some() && taken(0)) {
                break;
            }
            if taken(k) {
                continue;
            }
        }
        let mut next = Run { way_no: k, ..before.clone() };
        match plan_high(&mut next, check, part, held, from) {
            Ok(x) => {
                *run = next;
                return Ok(x);
            }
            Err((_, e)) if no.is_some() && e.starts_with(NO_WAY) => break,
            Err(e) => no = no.or(Some(e)),
        }
    }
    Err(no.unwrap())
}

/// 놓는 단계 s 의 k 째 자리에 놓인 물체와 그 받침. 닿지 못하면 None
fn laid(run: &Run, s: &Step, k: usize) -> Option<(Obj, Option<u64>)> {
    let id = run.held.as_ref()?.id;
    let mut r = Run { way_no: k, ..run.clone() };
    r.keys(s).ok()?;
    let on = match s {
        Step::PlaceOn(w) | Step::Edge(w, _) => run.find(w).ok().map(|o| o.id),
        _ => None,
    };
    Some((r.objs.into_iter().find(|o| o.id == id)?, on))
}

/// 시킨 자리(와 놓인 것으로 치는 거리 안의 모든 자리)에서 든 물체가 다른 물체와 겹치나: 집기 전에도 알 수 있다. 답은 까닭과 가장 가까운 빈 자리
fn clash(run: &Run, check: &mut crate::rl::Check, s: &Step) -> Option<String> {
    if !matches!(s, Step::Place(_) | Step::PlaceOn(_)) {
        return None;
    }
    check.follow(&run.robot, &run.objs);
    let (o, on) = laid(run, s, 0)?;
    let hit = check.blocked(&o, on)?;
    if (1..=NUDGE.len()).any(|k| laid(run, s, k).is_some_and(|(o, on)| check.blocked(&o, on).is_none())) {
        return None;
    }
    let name = |id: u64| run.objs.iter().find(|o| o.id == id).map_or(String::new(), |o| format!("O{} {}", o.id, o.name));
    let free = match room_near(run, check, o.c) {
        Some(p) => format!("the nearest free place on the desk is ({:.0}, {:.0}) mm", p[0] * 1e3, p[1] * 1e3),
        None => "there is no free place on the desk within reach".into(),
    };
    Some(format!("O{} {} would stand in {} at ({:.0}, {:.0}) mm; {free}", o.id, o.name, name(hit), o.c[0] * 1e3, o.c[1] * 1e3))
}

/// 든 물체를 책상에 놓을 수 있는, at 에서 가장 가까운 자리(가는 길까지)
fn room_near(run: &Run, check: &mut crate::rl::Check, at: [f64; 2]) -> Option<[f64; 2]> {
    let held = run.held.clone()?;
    let spots = (1..=30).flat_map(|r| (0..16).map(move |k| { let (s, c) = (k as f64 * std::f64::consts::PI / 8.0).sin_cos(); [at[0] + 0.01 * r as f64 * c, at[1] + 0.01 * r as f64 * s] }));
    let mut plans = 0;
    for p in spots.filter(|p| (0.12..0.42).contains(&p[0].hypot(p[1])) && p[0] > 0.05) {
        let s = Step::Place(p);
        check.follow(&run.robot, &run.objs);
        if !laid(run, &s, 0).is_some_and(|(o, on)| check.blocked(&o, on).is_none()) {
            continue;
        }
        if plan_high(&mut Run { way_no: 0, ..run.clone() }, check, &[(0, &s)], Some(&held), &run.at).is_ok() {
            return Some(p);
        }
        plans += 1;
        if plans == ROOMS {
            break;
        }
    }
    None
}

/// 이어진 손 단계들의 경유점과, 경유점마다 몇째 단계인가, 든 채 시작했으면 놓은 단계까지의 경유점 수와 그때의 물체들
type Group = (Vec<Way>, Vec<usize>, Option<(usize, Vec<Obj>)>);
fn group(run: &mut Run, steps: &[(usize, &Step)]) -> Result<Group, (usize, String)> {
    let (mut w, mut of, mut put) = (vec![], vec![], None);
    let full = run.held.is_some();
    for (n, s) in steps {
        let k = run.keys(s).map_err(|e| (*n, e))?;
        of.extend(std::iter::repeat_n(*n, k.len()));
        w.extend(k);
        if full && put.is_none() && run.held.is_none() {
            put = Some((w.len(), run.objs.clone()));
        }
    }
    Ok((w, of, put))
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

fn secs(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

/// 팔을 움직이며 이어 가는 동안의 모든 것
struct Go<'a> {
    run: Run,
    arm: ArmAddr,
    xml: &'a Path,
    mem: PathBuf,
    check: crate::rl::Check,
    kit: Option<crate::rl::Kit>,
    eyes: Option<Eyes>,
    /// 물리로 되풀이한, 물체를 든 손([`stand`])
    hand: Option<Hand>,
    /// 셈한 물기([`Go::bite`])의 동작 기록들
    took: Vec<String>,
    /// 여기서 옮긴 물체: 이 시각(Unix s) 뒤에 본 지도만 믿는다
    moved: HashMap<u64, f64>,
    log: Vec<Value>,
    steps: Vec<Step>,
    /// 놓은 횟수
    placed: usize,
    /// 마지막 손 동작이 놓은 물체를 보고 쉬러 갔나
    looked: bool,
}

/// 멈춘 단계와 까닭
type Stop = (usize, String);

impl Go<'_> {
    /// 지도가 새로 본 자리로. 쥔 것과, 옮긴 뒤 아직 다시 보지 못한 것은 여기서 아는 자리로 둔다
    fn refresh(&mut self) -> Result<(), String> {
        let Some(new) = self.eyes.as_ref().and_then(Eyes::news) else { return Ok(()) };
        let held = self.run.held.as_ref().map(|h| h.id);
        self.take(merge(&self.run.objs, new, held, &self.moved))
    }

    fn take(&mut self, objs: Vec<Obj>) -> Result<(), String> {
        self.run.objs = objs;
        self.check = crate::rl::Check::new(&self.run.robot, self.xml, &self.run.objs)?;
        Ok(())
    }

    /// 자세 from 에서 물체를 집을 준비(n 째 단계). 어떻게 집을지는 가는 동안 고른다
    fn ready(&mut self, n: usize, what: &[String], from: &[f64; 6]) -> Result<Pickup, String> {
        let o = self.run.find(what)?.clone();
        if self.kit.is_none() {
            self.kit = Some(crate::rl::Kit::new(&self.run.robot, self.xml, &self.arm)?);
        }
        self.check.follow(&self.run.robot, &self.run.objs);
        let ready = self.kit.as_ref().unwrap().ready(&self.run.objs, &mut self.check, &o, from)?;
        let choosing = Choosing::start(ask(&self.run, self.xml, &o, &ready, from, self.steps.get(n + 1)));
        Ok(Pickup { ready, choosing })
    }

    /// 이 단계가 놓은 자리를 아직 확인하지 못한 물체에 기대면, 그 물체를 보고 나서 간다
    fn sure(&mut self, n: usize, s: &Step) -> Result<(), Stop> {
        if self.eyes.is_none() {
            return Ok(());
        }
        for id in needs(&self.run.objs, s) {
            let Some(g) = self.eyes.as_ref().and_then(|e| e.goals().into_iter().find(|g| g.id == id && g.seen() != Seen::There)) else { continue };
            let r = self.look(id);
            // 못 본 것은 벗어났다는 뜻이 아니다: 여기서 아는 자리로 간다
            let Some(at) = r["place_mm"].as_array().filter(|_| r["ok"] == true).and_then(|p| Some([p.first()?.as_f64()? / 1e3, p.get(1)?.as_f64()? / 1e3])) else { continue };
            let off = (at[0] - g.to[0]).hypot(at[1] - g.to[1]);
            if off > NEAR {
                return Err((n, format!("O{id} {} is not where step {} put it: the map sees it at ({:.0}, {:.0}) mm, {:.0} mm away", g.name, g.step + 1, at[0] * 1e3, at[1] * 1e3, off * 1e3)));
            }
            self.refresh().map_err(|e| (n, e))?;
        }
        Ok(())
    }

    /// 물체를 다시 본다(`pam-arm look`)
    fn look(&mut self, id: u64) -> Value {
        let a: Vec<String> = ["look", &format!("O{id}"), "--mem", &self.mem.to_string_lossy(), "--arm", &self.arm.state, "--go"].map(String::from).to_vec();
        let r = crate::look::job(&a, self.xml).unwrap_or_else(|e| json!({"ok": false, "why": e}));
        if let Ok(p) = self.arm.state() {
            self.run.at = p;
        }
        r
    }

    /// 물체 id 를 집는 동안 뒤에서 지을 물리. 손잡이는 서랍에 달려 있어 물리에서 따로 들 수 없다
    fn lab(&self, id: u64, from: [f64; 6]) -> std::thread::JoinHandle<Option<Lab>> {
        let (robot, xml, objs) = (self.run.robot.clone(), self.xml.to_path_buf(), self.run.objs.iter().filter(|o| o.id == id || !solid::sheet(o)).cloned().collect::<Vec<_>>());
        std::thread::spawn(move || mate(&objs, id).is_none().then(|| Lab::new(&robot, &xml, &objs, id, &from))?)
    }

    /// 물체를 문 동작의 기록에서 손 안의 자세를 안다. 답: 지도의 자리로 어림한 것과의 차이(mm), 모르면 None
    fn feel(&mut self, lab: std::thread::JoinHandle<Option<Lab>>, traces: &[String]) -> Option<f64> {
        self.hand = lab.join().ok().flatten().and_then(|l| l.replay(traces));
        let (h, held) = (self.hand.as_ref()?, self.run.held.as_mut()?);
        let was = held.foot;
        held.seen(&self.run.robot, h);
        Some((norm(sub(held.foot, was)) * 1e3).round())
    }

    /// 물체 id 를 놓는 길들(놓은 뒤의 물체들, 경유점)을 물리로 끝까지. brisk 면 든 채로도 다 빠르게 가며, 물체는 어림보다 무겁고 미끄럽게. 답: 놓은 물체와 놓으려던 자리. 손 안의 자세를 모르면 None
    fn fate(&self, id: u64, from: &[f64; 6], ways: &[(&[Obj], &[Way], bool)]) -> Vec<Option<(Rest, V3)>> {
        let hand = self.hand.as_ref().filter(|h| {
            let was = ticks(&self.run.robot, &h.q);
            (0..5).all(|j| (was[j] - from[j]).abs() <= SHORT)
        });
        let robot = &self.run.robot;
        ways.par_iter()
            .map(|(objs, w, brisk)| {
                let o = objs.iter().find(|o| o.id == id)?;
                let keys = crate::moveto::timed_held(from, w, if *brisk { 1.0 } else { crate::moveto::HELD });
                Some((hand?.drop(robot, from, &keys, keys.last()?.0 + crate::motion::TAIL, *brisk)?, [o.c[0], o.c[1], o.bottom]))
            })
            .collect()
    }

    /// 집는다. ready = 이미 집기 시작할 자세로 보내 둔 것
    fn pick(&mut self, n: usize, what: &[String], ready: Option<Pickup>) -> Result<(), Stop> {
        let t = Instant::now();
        let bad = |e: String| (n, e);
        let name = [format!("O{}", self.run.find(what).map_err(bad)?.id)];
        // 집으러 가며 집게를 벌린다: `close` 로 문 것이 있으면 떨어진다
        if self.run.shut.take().is_some() && crate::rl::in_jaws(&self.arm).map_err(bad)? {
            return Err(bad("the jaws hold what they closed on: open first".into()));
        }
        // 이 자리에서 놓친 방법
        let (mut past, mut ready, mut used): (Vec<Value>, _, Vec<String>) = (vec![], ready, vec![]);
        // 그 집기의 물체를 물리에 지은 것
        let mut lab;
        let (o, r, held) = loop {
            let o = self.run.find(&name).map_err(bad)?.clone();
            let go = match ready.take() {
                Some(r) => r,
                None => {
                    let from = self.arm.state().map_err(bad)?;
                    let r = self.ready(n, &name, &from).map_err(bad)?;
                    self.run.at = crate::moveto::send_as(&self.arm, Some(&from), &r.ready.before, &json!({"settle": false}), None).map_err(bad)?.pos;
                    r
                }
            };
            let (ways, note) = go.choosing.wait(CHOOSE);
            let Some(way) = ways.into_iter().find(|w| !used.contains(&w.name)) else {
                let why = past.last().and_then(|p| p["why"].as_str()).map(str::to_string);
                self.log.push(json!({"step": n + 1, "did": "pick", "ok": false, "choice": note, "s": secs(t.elapsed().as_secs_f64()), "tries": past}));
                return Err(bad(why.or(go.ready.p.err()).unwrap_or("no way to grasp it was found".into())));
            };
            lab = self.lab(o.id, go.ready.before.last().map_or(self.run.at, |w| w.1));
            let (mut r, held) = match &way.how {
                How::Policy => (self.kit.as_ref().unwrap().fly(go.ready), None),
                How::Bite(w, slid) => self.bite(&pulled(&o, *slid), w).unwrap_or_else(|e| (json!({"ok": false, "why": e}), None)),
            };
            (r["by"], r["choice"]) = (json!(way.name), note);
            // 다시 볼 수 없으면 밀려난 자리를 모르므로 한 번만 더
            if !crate::rl::missed(&r) || past.len() + 1 >= if self.eyes.is_some() { TRIES } else { 2 } {
                break (o, r, held);
            }
            past.push(json!({"by": way.name, "why": r["why"], "s": r["s"]}));
            if self.eyes.is_none() {
                used.push(way.name);
                continue;
            }
            // 헛집을 때마다 몇 cm 밀린다: 다시 보고 그 자리에서
            let seen = self.look(o.id);
            past.last_mut().unwrap()["then_at_mm"] = seen["place_mm"].clone();
            if seen["ok"] != true {
                break (o, r, held);
            }
            self.moved.remove(&o.id);
            let new = crate::rl::map(&self.mem).map_err(bad)?;
            let all = merge(&self.run.objs, new, None, &self.moved);
            self.take(all).map_err(bad)?;
        };
        self.run.at = self.arm.state().map_err(bad)?;
        if r["ok"] != true {
            self.log.push(json!({"step": n + 1, "did": "pick", "ok": false, "by": r["by"], "s": secs(t.elapsed().as_secs_f64()), "choice": r["choice"], "tries": past}));
            return Err(bad(r["why"].as_str().unwrap_or("the pick failed").to_string()));
        }
        self.run.held = Some(match held {
            Some(h) => Held { jaw: self.run.at[5], ..h },
            None => {
                let bite = crate::rl::bite(&r).ok_or("the pick left no trace of the grasp").map_err(|e| bad(e.into()))?;
                Held::new(&self.run.robot, &o, model_q(&self.run.robot, &bite), self.run.at[5])
            }
        });
        if let Some(e) = &self.eyes {
            e.forget(o.id);
        }
        let texts = match r["trace"].as_str() {
            Some(p) => std::fs::read_to_string(p).into_iter().collect(),
            None => std::mem::take(&mut self.took),
        };
        let felt = self.feel(lab, &texts);
        // 그사이 팔은 마지막 목표까지 마저 갔다
        self.run.at = self.arm.state().map_err(bad)?;
        let mut l = json!({"step": n + 1, "did": "pick", "by": r["by"], "s": secs(t.elapsed().as_secs_f64()), "motion_s": r["s"], "choice": r["choice"], "shifted_in_hand_mm": felt});
        if !past.is_empty() {
            l["tries"] = json!(past);
        }
        self.log.push(l);
        Ok(())
    }

    /// 셈한 물기로 집어 든다. o = 턱이 다 닫혔을 때의 물체
    fn bite(&mut self, o: &Obj, w: &[Way]) -> Result<(Value, Option<Held>), String> {
        let t = Instant::now();
        let end = |why: &str| Ok((json!({"ok": why.is_empty(), "why": why, "s": secs(t.elapsed().as_secs_f64())}), None));
        let (shut, lift) = w.split_at(w.len() - 1);
        let s = crate::moveto::send_as(&self.arm, Some(&self.run.at), shut, &json!({"until_hold": true}), Some(o.id))?;
        let at = s.pos;
        if crate::held::shut_empty(at[5]) || !crate::rl::in_jaws(&self.arm)? {
            // 온 길로 물러난다
            let open = w[0].1[5];
            crate::moveto::send_as(&self.arm, Some(&at), &[("open", with5(at, open)), ("back", w[w.len() - 5].1)], &json!({"settle": false}), None)?;
            return end("the jaws closed on nothing");
        }
        let up = crate::moveto::send_as(&self.arm, Some(&at), lift, &json!({"settle": false}), Some(o.id))?;
        self.took = vec![s.text, up.text];
        if !crate::rl::in_jaws(&self.arm)? {
            return end("the object slipped out after the lift");
        }
        Ok((end("")?.0, Some(Held::new(&self.run.robot, o, model_q(&self.run.robot, &at), at[5]))))
    }

    /// 이어진 손 단계들(part)과, 그 뒤에 next 가 있으면 거기로 가는 길까지 한 동작으로. 답: 함께 한 단계 수, 준비해 둔 집기
    fn hand(&mut self, part: &[(usize, &Step)], next: Option<&(usize, &Step)>) -> Result<(usize, Option<Pickup>), Stop> {
        let t = Instant::now();
        let n = part[0].0;
        let held = self.run.held.clone();
        let from = self.run.at;
        let before: HashMap<u64, [f64; 2]> = self.run.objs.iter().map(|o| (o.id, o.c)).collect();
        let before_run = self.run.clone();
        let (mut w, mut of) = match seek(&mut self.run, &mut self.check, part, held.as_ref(), &from, WAYS) {
            Ok(x) => x,
            Err((k, why)) => {
                // 든 채 서면, 놓을 수 있는 데를 함께 알린다
                let at = part.iter().find(|x| x.0 == k && puts(x.1)).filter(|_| why.contains(" would hit ")).and_then(|x| laid(&before_run, x.1, 0));
                let free = at.and_then(|(o, _)| room_near(&before_run, &mut self.check, o.c));
                return Err((k, free.map_or(why.clone(), |p| format!("{why}; the nearest free place on the desk is ({:.0}, {:.0}) mm", p[0] * 1e3, p[1] * 1e3))));
            }
        };
        // 놓은 뒤를 미리 본다. 넘어지면 다른 자리들을 한꺼번에 보고 그 가운데 서는 첫 것으로
        let (mut fate, mut brisk) = (Value::Null, false);
        if let (Some(p), Some(h)) = (part.iter().find(|x| puts(x.1)), &held) {
            let t = Instant::now();
            let say = |(r, to): &(Rest, V3)| json!({"stands": r.stands(*to), "lean_deg": r.lean.to_degrees().round(), "off_mm": (r.off(*to) * 1e3).round(), "over_mm": ((r.foot[2] - to[2]) * 1e3).round(), "shoves_mm": (r.shove * 1e3).round()});
            let both = self.fate(h.id, &from, &[(&self.run.objs, &w, false), (&self.run.objs, &w, true)]);
            if let Some(first) = both[0] {
                fate = say(&first);
                // 다 빠르게 가도 손 안에서 미끄러지지 않고 같은 데 서면 그렇게 간다
                brisk = both[1].is_some_and(|b| b.0.stands(b.1) && b.0.slid < first.0.slid + BRISK && (b.0.clean(b.1) || !first.0.clean(first.1)));
                (fate["brisk"], fate["slid_mm"]) = (json!(brisk), json!(both.iter().map(|b| b.map(|b| (b.0.slid * 1e4).round() / 10.0)).collect::<Vec<_>>()));
                if !first.0.clean(first.1) {
                    // 옆 물체를 치면 같은 자리로 더 높이, 넘어지면 옆자리들도
                    let stands = first.0.stands(first.1);
                    let mut tries: Vec<(usize, (f64, Option<f64>))> = vec![];
                    if first.0.shoves() {
                        tries.extend(HIGHER.iter().skip_while(|x| **x != self.run.high).skip(1).map(|h| (self.run.way_no, *h)));
                    }
                    if !stands {
                        tries.extend((self.run.way_no + 1..=NUDGE.len()).map(|k| (k, self.run.high)));
                    }
                    let mut others = vec![];
                    for (way_no, high) in tries {
                        let mut next = Run { way_no, high, ..before_run.clone() };
                        if let Ok((w, of)) = plan(&mut next, &mut self.check, part, held.as_ref(), &from) {
                            others.push((next, w, of));
                        }
                        if others.len() == OTHERS {
                            break;
                        }
                    }
                    let ends: Vec<Option<(Rest, V3)>> = self.fate(h.id, &from, &others.iter().map(|x| (&x.0.objs[..], &x.1[..], false)).collect::<Vec<_>>());
                    // 자리를 하나로 시켰으면 거기서 NEAR 안에 서야 한다
                    let asked = spots(&before_run.objs, h.id, p.1).map_or(first.1, |v| v[0]);
                    let exact = matches!(p.1, Step::Place(_) | Step::PlaceOn(_));
                    let mut good: Vec<_> = others.into_iter().zip(ends).filter_map(|(x, e)| e.filter(|e| e.0.stands(e.1) && !(exact && e.0.off(asked) > NEAR)).map(|e| (x, e))).collect();
                    let clean = good.iter().position(|x| x.1.0.clean(x.1.1));
                    match clean.or((!stands && !good.is_empty()).then_some(0)) {
                        Some(k) => {
                            let (x, end) = good.swap_remove(k);
                            (self.run, w, of) = x;
                            brisk = false;
                            fate = json!({"asked": fate, "taken": say(&end)});
                        }
                        // 어느 길로도 치면 처음 길로 간다: 놓기는 된다
                        None if stands => {}
                        None => {
                            // 놓지 않았다: 아직 들고 있다
                            self.run = before_run;
                            return Err((p.0, format!("the held object would not stand there: it ends up leaning by {:.0} degrees, {:.0} mm away and {:.0} mm over it, and so it does around it", first.0.lean.to_degrees(), first.0.off(first.1) * 1e3, (first.0.foot[2] - first.1[2]) * 1e3)));
                        }
                    }
                }
                fate["ms"] = json!((t.elapsed().as_secs_f64() * 1e3).round());
            }
        }
        let grab = matches!(part[part.len() - 1].1, Step::Grab(_));
        let (hand, last) = (w.len(), w[w.len() - 1].1);
        // 다음 단계로 가는 길을 이어 붙인다. 그 길이 막히면 손 단계만 하고, 다음 단계가 제 차례에 까닭을 답한다
        let (mut took, mut ready, mut how, mut looked) = (part.len(), None, json!({"until_hold": grab}), false);
        // `close` 가 무엇을 물었는지는 해 봐야 안다
        let empty = self.run.held.is_none() && self.run.shut.is_none();
        match next.map(|x| x.1) {
            Some(Step::Rest) if empty => {
                self.check.follow(&self.run.robot, &self.run.objs);
                // 곧장 가는 길에서는 놓은 물체가 화면에 들어오지 않는다: 도는 지도가 있으면 한 번 보고 간다
                let put = held.as_ref().filter(|_| self.eyes.is_some() && part.iter().any(|x| puts(x.1))).map(|h| h.id);
                let past = put.and_then(|id| home_past(&self.run, self.xml, &mut self.check, &last, id));
                looked = past.is_some();
                if let Some(home) = past.map_or_else(|| crate::moveto::way_home(&self.run.robot, self.xml, &mut self.check, &self.run.objs, &last).ok(), Some) {
                    w.extend(home);
                    (took, how) = (took + 1, json!({"torque_off_end": true}));
                }
            }
            Some(Step::Pick(what)) if empty => {
                if let Ok(r) = self.ready(next.unwrap().0, what, &last) {
                    w.extend(r.ready.before.iter().copied());
                    (ready, how) = (Some(r), json!({"settle": false}));
                }
            }
            _ => {}
        }
        let lab = self.run.held.as_ref().filter(|_| grab).map(|h| self.lab(h.id, from));
        if brisk {
            how["held"] = json!(1.0);
        }
        if empty && part.iter().any(|x| matches!(x.1, Step::Push(..) | Step::Press(_))) && !part.iter().any(|x| matches!(x.1, Step::Grab(_) | Step::Close)) {
            how["grasps"] = json!(false);
        }
        let s = crate::moveto::send_as(&self.arm, Some(&from), &w, &how, in_hand(held.as_ref(), self.run.held.as_ref()))
            // 끝에 못 간 것은 마지막 단계의 일이다. 가다 선 팔은 아직 들고 있을 수 있다
            .map_err(|e| {
                self.run.held = held.clone();
                (if e.contains(SHORT_WHY) { n + took - 1 } else { n }, e)
            })?;
        // 놓을 곳에 닿은 물체는 턱에서 밀려 올라가기도 한다: 내리기 전까지만 오므라든 것을 본다
        let low = w[..hand].iter().position(|x| x.0 == "lower").filter(|k| *k > 0).map_or(f64::MAX, |k| s.times[k - 1]);
        if held.is_some() && lost(&s.text, crate::held::grip_empty_tick(), low) {
            self.run.held = None;
            return Err((n, "the object slipped out of the jaws before it was put down".into()));
        }
        // 손 단계의 마지막 자리에 못 갔으면 막힌 것. 지나간 자리면 그 둘레에서 가장 가까웠던 때로
        let end = if w.len() > hand { passed(&s.text, s.times[hand - 1], &last).unwrap_or(s.pos) } else { s.pos };
        if let Some(j) = (0..5).find(|&j| (end[j] - last[j]).abs() > SHORT) {
            return Err((of[hand - 1], format!("joint {} stopped {:.0} ticks short: something is in the way", j + 1, (end[j] - last[j]).abs())));
        }
        if self.run.held.is_some() && !crate::rl::in_jaws(&self.arm).map_err(|e| (n, e))? {
            self.run.held = None;
            return Err((of[hand - 1], if grab { "the jaws closed on nothing" } else { "the object slipped out of the jaws on the way" }.into()));
        }
        self.run.at = s.pos;
        if let Some(h) = &mut self.run.held {
            h.jaw = s.pos[5];
        } else {
            self.hand = None;
        }
        if let Some(lab) = lab {
            self.feel(lab, &[s.text]);
        }
        // 옮겨진 물체. 놓은 것은 지도에서 찾는다
        let let_go = (0..hand).rev().find(|&k| w[k].0 == "open").map_or(s.times[hand - 1], |k| s.times[k]);
        let done = s.at + let_go + LET_S;
        for o in self.run.objs.iter().filter(|o| before.get(&o.id).is_some_and(|c| *c != o.c)) {
            self.moved.insert(o.id, done);
            let Some(e) = &self.eyes else { continue };
            match (part.iter().find(|x| puts(x.1)), &held) {
                (Some(p), Some(h)) if h.id == o.id => e.expect(Goal::new(p.0, o, done)),
                _ => e.forget(o.id),
            }
        }
        if let (Some(e), Some(h)) = (&self.eyes, &self.run.held) {
            e.forget(h.id);
        }
        self.looked = looked;
        let mut did: Vec<&str> = part.iter().map(|x| word(x.1)).collect();
        did.extend(looked.then_some("look"));
        did.extend((took > part.len()).then_some("rest"));
        let mut l = json!({"steps": [n + 1, n + took], "did": did, "s": secs(t.elapsed().as_secs_f64())});
        if part.iter().any(|x| puts(x.1)) {
            self.placed += 1;
            l["foreseen"] = fate;
            if let (Some((_, s)), Some(h)) = (part.iter().find(|x| matches!(x.1, Step::Place(_) | Step::PlaceOn(_))), &held) {
                let asked = spots(&before_run.objs, h.id, s).ok().map(|v| [v[0][0], v[0][1]]);
                let put = self.run.objs.iter().find(|o| o.id == h.id).map(|o| o.c);
                if let Some((a, b)) = asked.zip(put).filter(|(a, b)| (a[0] - b[0]).hypot(a[1] - b[1]) > 1e-3) {
                    let mm = |p: [f64; 2]| p.map(|x| (x * 1e3).round());
                    (l["asked_mm"], l["put_mm"]) = (json!(mm(a)), json!(mm(b)));
                }
            }
        }
        self.log.push(l);
        Ok((took, ready))
    }

    fn rest(&mut self, n: usize) -> Result<(), Stop> {
        let t = Instant::now();
        let e = |e: String| (n, e);
        if crate::rl::in_jaws(&self.arm).map_err(e)? {
            return Err((n, crate::moveto::HOLDS.into()));
        }
        // 놓고 민 물체의 새 자리까지 피해 간다
        self.check.follow(&self.run.robot, &self.run.objs);
        let from = self.arm.state().map_err(e)?;
        let w = crate::moveto::way_home(&self.run.robot, self.xml, &mut self.check, &self.run.objs, &from).map_err(e)?;
        self.run.at = crate::moveto::send_from(&self.arm, &from, &w, true, None).map_err(e)?;
        self.run.shut = None;
        self.log.push(json!({"step": n + 1, "did": "rest", "s": secs(t.elapsed().as_secs_f64())}));
        Ok(())
    }

    /// 단계들을 끝까지
    fn all(&mut self, steps: &[Step]) -> Result<(), Stop> {
        let list: Vec<(usize, &Step)> = steps.iter().enumerate().collect();
        let (mut i, mut ahead) = (0, None);
        while i < list.len() {
            let (n, s) = list[i];
            if let Some(g) = self.eyes.as_ref().and_then(Eyes::off) {
                return Err((g.step, g.why()));
            }
            if ahead.is_none() {
                self.refresh().map_err(|e| (n, e))?;
                self.sure(n, s)?;
            }
            match s {
                Step::Pick(what) => {
                    self.pick(n, what, ahead.take())?;
                    i += 1;
                }
                Step::Rest => {
                    self.rest(n)?;
                    i += 1;
                }
                _ => {
                    let m = together(&list[i..], |a, b| self.eyes.is_some() && leans(&self.run.objs, self.run.held.as_ref().map(|h| h.id), a, b));
                    let next = list.get(i + m).filter(|(_, s)| m > 0 && !matches!(list[i + m - 1].1, Step::Grab(_)) && self.eyes.as_ref().is_none_or(|e| needs(&self.run.objs, s).iter().all(|id| !e.unsure(*id) && self.run.held.as_ref().is_none_or(|h| h.id != *id))));
                    let (took, r) = self.hand(&list[i..i + m], next)?;
                    ahead = r;
                    i += took;
                }
            }
        }
        // 마지막에 본 사진이 지도에 오를 때까지
        let t = Instant::now();
        while t.elapsed() < MAPPED && self.looked && self.eyes.as_ref().is_some_and(|e| e.goals().iter().any(|g| g.off().is_none() || g.seen() == Seen::There && !g.confirmed())) {
            std::thread::sleep(Duration::from_millis(50));
        }
        self.eyes.as_ref().and_then(Eyes::off).map_or(Ok(()), |g| Err((g.step, g.why())))
    }
}

/// 집은 물체 o 를 놓는 단계 s 의 길로 옮기는 것
fn carry(robot: &Robot, xml: &Path, objs: &[Obj], o: &Obj, s: Step) -> crate::choose::Carry {
    let (robot, objs, xml, o) = (robot.clone(), objs.to_vec(), xml.to_path_buf(), o.clone());
    let check = std::sync::Mutex::new(None);
    Box::new(move |bite, end, slid| {
        let held = Held::new(&robot, &pulled(&o, slid), model_q(&robot, bite), end[5]);
        let mut c = check.lock().unwrap();
        if c.is_none() {
            *c = Some(crate::rl::Check::new(&robot, &xml, &objs).ok()?);
        }
        let mut r = Run { held: Some(held.clone()), ..Run::new(robot.clone(), objs.clone(), *end) };
        let (w, _) = seek(&mut r, c.as_mut()?, &[(0, &s)], Some(&held), end, 6).ok()?;
        let o = r.objs.iter().find(|x| x.id == o.id)?;
        Some((w, [o.c[0], o.c[1], o.bottom]))
    })
}

/// `rl bench --choose --then "<놓는 단계>"`: 첫 물체를 집은 뒤의 길과, 놓는 데 쓰는 물체들
pub(crate) fn then(text: &str, robot: &Robot, xml: &Path, objs: &[Obj]) -> Result<(crate::choose::Carry, Vec<u64>), String> {
    let s = parse(text)?.into_iter().next().filter(puts).ok_or("--then takes a place step")?;
    let onto = needs(objs, &s);
    Ok((carry(robot, xml, objs, objs.first().ok_or("no object in the scene")?, s), onto))
}

/// 물체 o 를 어떻게 집을지 물리에 물을 것. next = 이어지는 단계
fn ask(run: &Run, xml: &Path, o: &Obj, ready: &crate::rl::Ready, from: &[f64; 6], next: Option<&Step>) -> crate::choose::Ask {
    let next = next.filter(|s| puts(s));
    let carry = next.map(|s| carry(&run.robot, xml, &run.objs, o, s.clone()));
    let onto = next.map_or(vec![], |s| needs(&run.objs, s));
    crate::choose::Ask { from: ready.before.last().map_or(*from, |w| w.1), robot: run.robot.clone(), xml: xml.into(), objs: run.objs.clone(), id: o.id, pick: ready.p.as_ref().ok().map(|p| (**p).clone()), onto, carry }
}

/// 준비한 집기: 집기를 시작할 자세까지의 길과 정책, 가는 동안 도는 고르기
struct Pickup {
    ready: crate::rl::Ready,
    choosing: Choosing,
}

/// 닫는 턱에 고정 턱 쪽으로 slid 만큼 밀린 물체
fn pulled(o: &Obj, slid: V3) -> Obj {
    o.moved([o.c[0] - slid[0], o.c[1] - slid[1]], 0.0)
}

/// 한 동작으로 이을 손 단계 수. 문 뒤에는 정말 물었는지 보고, 방금 놓은 물체에 기대는 단계 앞에서는(leans) 그 물체를 보고 간다
fn together(list: &[(usize, &Step)], leans: impl Fn(&Step, &Step) -> bool) -> usize {
    let mut m = 0;
    while m < list.len() && !matches!(list[m].1, Step::Pick(_) | Step::Rest) && !(0..m).any(|k| leans(list[k].1, list[m].1)) {
        m += 1;
        if matches!(list[m - 1].1, Step::Grab(_)) {
            break;
        }
    }
    m
}

/// 쥔 물체 held 를 놓는 단계 a 뒤의 b 가 그 물체의 자리에 기대나
fn leans(objs: &[Obj], held: Option<u64>, a: &Step, b: &Step) -> bool {
    puts(a) && held.is_some_and(|h| needs(objs, b).contains(&h))
}

/// 이 단계 뒤에는 지도의 다른 물체들이 제자리에 없을 수 있나(full = 무엇을 쥔 채)
fn stirs(s: &Step, full: bool) -> bool {
    matches!(s, Step::Push(..) | Step::Press(_)) || full && matches!(s, Step::Go(_) | Step::By(_))
}

fn puts(s: &Step) -> bool {
    matches!(s, Step::Place(_) | Step::PlaceOn(_) | Step::Beside(..) | Step::Edge(..) | Step::Free)
}

/// 무엇을 든 채 시작해도 되는 차례: 다른 일 앞에 놓는다
fn lets_go(steps: &[Step]) -> bool {
    steps.iter().find(|s| !matches!(s, Step::Go(_) | Step::By(_))) == Some(&Step::Open)
}

/// 이 단계가 자리를 알아야 하는 물체들
fn needs(objs: &[Obj], s: &Step) -> Vec<u64> {
    match s {
        Step::Pick(w) | Step::Grab(w) | Step::PlaceOn(w) | Step::Beside(w, _) | Step::Edge(w, _) | Step::Press(w) => crate::moveto::find(objs, &w.iter().map(String::as_str).collect::<Vec<_>>()).ok().map(|o| o.id),
        Step::Push(a, b) => pushed(objs, a, b),
        _ => None,
    }
    .into_iter()
    .collect()
}

/// 지도의 새 판(new)에, 쥔 것(held)과 옮긴 뒤(moved: 옮긴 시각) 아직 다시 보지 못한 것은 여기서 아는 것(mine)으로
fn merge(mine: &[Obj], new: Vec<Obj>, held: Option<u64>, moved: &HashMap<u64, f64>) -> Vec<Obj> {
    let keep = |o: &Obj| held == Some(o.id) || moved.get(&o.id).is_some_and(|t| new.iter().find(|x| x.id == o.id).is_none_or(|x| x.last_seen < *t));
    let mine: Vec<Obj> = mine.iter().filter(|o| keep(o)).cloned().collect();
    new.into_iter().filter(|o| mine.iter().all(|m| m.id != o.id)).chain(mine.iter().cloned()).collect()
}

/// 시작할 때 관절 start(틱)에서 무엇을 물고 있으면([`Run::shut`], [`Run::full`]): 무엇인지는 모르지만 `open` 까지 놓지 않는다. 놓을 때는 지금 문 자리에서
/// 벌린다: 앞에 go 가 있으면 집게 목표는 끝까지 닫힌 틱이라 거기서 벌리면 넓은 것은 놓이지 않는다
fn full_hand(full: bool, start: &[f64; 6]) -> (Option<f64>, bool) {
    (full.then_some(start[5] + LET_GO), full)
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
    let mem_objs = crate::rl::map(&mem)?;
    let full = match crate::rl::in_jaws(&arm) {
        Err(e) if go => return Err(e),
        r => r.unwrap_or(false),
    };
    // 앞의 명령이 든 채 끝났으면 무엇을 어떻게 들었는지 이어 받는다
    let kept = if full { taken(&crate::rl::dir_of(&arm), &mem, &robot, &mem_objs, &start, ArmAddr::ask(&arm.state, &json!({"cmd": "state"}), 2)?["hold_id"].as_u64()) } else { None };
    if full && kept.is_none() && !lets_go(&steps) {
        return Err("the jaws hold something and nothing is written down about what it is: put it down first (pam-arm rl back after a pick, or a list that begins with open, or with go steps and then open)".into());
    }
    let mut run = Run::new(robot, mem_objs, start);
    match kept {
        Some((h, o)) => {
            run.objs.retain(|x| x.id != h.id);
            run.objs.push(o);
            run.held = Some(h);
        }
        None => (run.shut, run.full) = full_hand(full, &start),
    }
    let resumed = run.held.as_ref().and_then(|h| run.objs.iter().find(|o| o.id == h.id)).map(|o| format!("O{} {}", o.id, o.name));

    // 움직이기 전: 단계마다 닿는지, 시킨 자리가 다른 물체와 겹치는지 끝까지 셈해 본다. 집은 뒤의 손 자세는 물체 위에서 곧게 문 것으로 어림
    let mut check = crate::rl::Check::new(&run.robot, robot_xml, &run.objs)?;
    let mut dry = Run { at: if low(&run.robot, &start) { crate::moveto::up_from(&start) } else { start }, ..run.clone() };
    // 손이 물체를 밀거나 끌고 나면 옆 물체들이 어디 있을지 미리 알 수 없다: 자리가 비었는지는 그때 지도로 본다
    let mut stirred = false;
    for (n, s) in steps.iter().enumerate() {
        let e = match s {
            Step::Pick(what) => pick_like(&mut dry, what),
            Step::Rest => {
                dry.at = UP;
                if dry.held.is_some() { Err("rest needs empty jaws: place the object first".into()) } else { Ok(()) }
            }
            _ => match clash(&dry, &mut check, s).filter(|_| !stirred) {
                Some(why) => Err(why),
                None => dry.keys(s).map(drop),
            },
        };
        if let Err(why) = e {
            return Ok(json!({"ok": false, "step": n + 1, "did": word(s), "why": why, "moved": false}));
        }
        stirred |= stirs(s, dry.held.is_some() || dry.shut.is_some());
    }
    if !go {
        let mut v = preview(run, &mut check, &steps, &arm, robot_xml);
        v["plan_ms"] = json!((t0.elapsed().as_secs_f64() * 1e3).round());
        return Ok(v);
    }

    let mut g = Go { run, arm, xml: robot_xml, eyes: Eyes::open(&mem), hand: None, took: vec![], mem, check, kit: None, moved: HashMap::new(), log: vec![], steps: steps.clone(), placed: 0, looked: false };
    let r = g.all(&steps);
    let mut out = match r {
        Ok(()) => json!({"ok": true, "holding": g.run.held.is_some()}),
        Err((n, why)) => json!({"ok": false, "step": n + 1, "did": word(&steps[n]), "why": why, "holding": crate::rl::in_jaws(&g.arm).unwrap_or(false)}),
    };
    if let Some(o) = resumed {
        out["held_before"] = json!(o);
    }
    keep(&crate::rl::dir_of(&g.arm), g.run.held.as_ref().filter(|_| out["holding"] == true).and_then(|h| Some((h, g.run.objs.iter().find(|o| o.id == h.id)?))), &g.run.robot);
    let placed: Vec<Goal> = g.eyes.as_ref().map(Eyes::goals).unwrap_or_default();
    if g.eyes.is_some() {
        out["seen"] = placed.iter().map(|g| json!({"step": g.step + 1, "object": format!("O{} {}", g.id, g.name), "off_goal_mm": g.off().map(|d| (d * 1e3).round()), "confirmed": g.confirmed()})).collect();
    }
    if let Some((ok, why)) = confirmed(g.placed, &placed, g.eyes.is_some()) {
        out["confirmed"] = json!(ok);
        if let Some(why) = why {
            out["unconfirmed"] = json!(why);
        }
    }
    (out["done"], out["total_s"]) = (json!(g.log), json!(secs(t0.elapsed().as_secs_f64())));
    Ok(out)
}

/// 놓은 것들(n 번)이 정말 거기 있는지 지도로 확인되었나, 아니면 그 말. 놓은 것이 없으면 None. ok 는 팔이 할 일을 다 했다는 뜻이지 물체가 거기 있다는 뜻이 아니다
fn confirmed(n: usize, goals: &[Goal], map: bool) -> Option<(bool, Option<String>)> {
    if n == 0 {
        return None;
    }
    if !map {
        return Some((false, Some("no live map is running: where the placed objects ended up was not looked at".into())));
    }
    let left: Vec<String> = goals.iter().filter(|g| !g.confirmed()).map(|g| match g.off() {
        Some(_) if g.seen() == Seen::There => format!("O{} {}: a photo has it, but the map has not fitted its place to that photo yet, pam-arm look O{} --go to be sure", g.id, g.name, g.id),
        Some(d) => format!("O{} {}: the only photo so far has it {:.0} mm from its goal, pam-arm look O{} --go to be sure", g.id, g.name, d * 1e3, g.id),
        None => format!("O{} {}: no photo of it since it was put down, pam-arm look O{} --go shows where it is", g.id, g.name, g.id),
    }).collect();
    Some((left.is_empty(), (!left.is_empty()).then(|| left.join("; "))))
}

/// 든 채 끝난 `seq` 가 무엇을 어떻게 들었는지 적어 두는 파일. 다음 `seq` 가 이어 받는다
const HELD: &str = "held.json";
/// 적힌 뒤 집게가 이만큼(틱)까지 달라져도 같은 것을 물고 있다: 무른 것은 조금 더 눌린다
const SAME_BITE: f64 = 60.0;

/// 든 것을 적는다. 빈손이면 지운다
fn keep(dir: &Path, h: Option<(&Held, &Obj)>, robot: &Robot) {
    let f = dir.join(HELD);
    let Some((h, o)) = h else {
        let _ = std::fs::remove_file(f);
        return;
    };
    let v = json!({"unix": crate::source::now(), "zero": robot.joint_offset, "id": h.id, "foot": h.foot, "grasp": h.grasp, "jaw": h.jaw, "at": h.at, "lean": h.lean, "turn": h.turn, "pts": h.pts,
        "object": {"name": o.name, "state": o.state, "last_seen": o.last_seen, "n_obs": o.n_obs, "c": o.c, "yaw": o.yaw, "len": o.len, "wid": o.wid, "top": o.top, "bottom": o.bottom, "outline": o.outline, "tris": o.tris}});
    let _ = std::fs::create_dir_all(dir);
    let _ = std::fs::write(f, v.to_string());
}

/// 집게가 지금 물고 있는 것: 마지막 `seq` 가 적은 것([`keep`]), 그 뒤에 `rl on pick` 이 집었으면 그 기록에서. 모르면 None
/// says = 서보 서버가 문 채라고 하는 물체 번호(없으면 모름)
fn taken(dir: &Path, mem: &Path, robot: &Robot, objs: &[Obj], now: &[f64; 6], says: Option<u64>) -> Option<(Held, Obj)> {
    let read = |n: &str| std::fs::read_to_string(dir.join(n)).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok());
    let (kept, last) = (read(HELD), read("status.json"));
    let at = |v: &Option<Value>, k: &str| v.as_ref().and_then(|v| v[k].as_f64()).unwrap_or(0.0);
    // 지도가 적힌 때보다 나중에 책상에서 본 물체는 들고 있는 것이 아니다
    let down = |id: u64, t: f64| objs.iter().any(|o| o.id == id && o.last_seen > t + LET_S && o.state == "seen");
    if at(&kept, "unix") >= at(&last, "at") {
        let v = kept?;
        let (h, o) = read_held(&v)?;
        // 그 뒤에 보정이 바뀌었거나, 다른 명령이 다른 것을 물었거나, 지도를 새로 쌓아 번호가 다른 물체의 것이 되었다
        let same = v["zero"] == json!(robot.joint_offset) && says.is_none_or(|id| id == h.id) && objs.iter().all(|x| x.id != h.id || x.name == o.name);
        return (same && (h.jaw - now[5]).abs() < SAME_BITE && !down(h.id, v["unix"].as_f64()?)).then_some((h, o));
    }
    let v = last?;
    let id: u64 = v["object"].as_str()?.split_whitespace().next()?.trim_start_matches('O').parse().ok()?;
    if v["ok"] != true || v["policy"] != "pick" || v["hold"] != true || (v["ticks"][5].as_f64()? - now[5]).abs() > SAME_BITE || says.is_some_and(|x| x != id) || down(id, v["at"].as_f64()?) {
        return None;
    }
    // 도는 지도는 든 물체를 손을 따라 옮겨 놓는다: 지금 손과 지금 자리가 짝이다. 아니면 물던 순간의 손과 집기 전의 자리
    if let Some(o) = crate::act::source(mem, kin::DESK_Z).ok()?.0.into_iter().find(|o| o.id == id && o.state == "held") {
        return Some((Held::new(robot, &o, model_q(robot, now), now[5]), o));
    }
    let o = objs.iter().find(|o| o.id == id)?.clone();
    Some((Held::new(robot, &o, model_q(robot, &crate::rl::bite(&v)?), now[5]), o))
}

fn read_held(v: &Value) -> Option<(Held, Obj)> {
    fn nums<const N: usize>(v: &Value) -> Option<[f64; N]> {
        v.as_array()?.iter().map(Value::as_f64).collect::<Option<Vec<_>>>()?.try_into().ok()
    }
    let o = &v["object"];
    let id = v["id"].as_u64()?;
    let f = |v: &Value, k: &str| v[k].as_f64();
    let held = Held { id, foot: nums(&v["foot"])?, grasp: nums(&v["grasp"])?, jaw: f(v, "jaw")?, at: nums(&v["at"])?, lean: nums(&v["lean"])?, turn: f(v, "turn")?, pts: v["pts"].as_array()?.iter().map(nums).collect::<Option<_>>()? };
    let tris = o["tris"].as_array()?.iter().map(|t| t.as_array()?.iter().map(nums).collect::<Option<Vec<V3>>>()?.try_into().ok()).collect::<Option<_>>()?;
    let obj = Obj { id, name: o["name"].as_str()?.into(), state: o["state"].as_str()?.into(), last_seen: f(o, "last_seen")?, n_obs: o["n_obs"].as_u64()?, c: nums(&o["c"])?, yaw: f(o, "yaw")?, len: f(o, "len")?, wid: f(o, "wid")?, top: f(o, "top")?, bottom: f(o, "bottom")?, outline: o["outline"].as_array()?.iter().map(nums).collect::<Option<_>>()?, from_mesh: true, tris, ..Default::default() };
    Some((held, obj))
}

/// `--go` 없이: 팔을 움직일 때와 같은 검사를 끝까지 한다. 정책이 집은 뒤의 손 자세는 집어 봐야 알므로, 거기 달린 단계는 곧게 문 것으로 어림해 보고
/// 막히면 거절이 아니라 `unsure` 로 답한다
fn preview(mut run: Run, check: &mut crate::rl::Check, steps: &[Step], arm: &ArmAddr, xml: &Path) -> Value {
    let list: Vec<(usize, &Step)> = steps.iter().enumerate().collect();
    let (mut i, mut unsure, mut after, mut out) = (0, vec![], vec![], json!({"ok": true, "steps": steps.len(), "note": "planned only; add --go to move the arm"}));
    // 어림으로 들고 있나 · 민 뒤라 물체들의 자리를 모르나
    let (mut guess, mut stirred) = (false, false);
    while i < list.len() {
        let (n, s) = list[i];
        let from = run.at;
        let mut m = 1;
        let got: Result<(), Stop> = match s {
            Step::Pick(what) => (|| {
                let o = run.find(what)?.clone();
                check.follow(&run.robot, &run.objs);
                let ready = crate::rl::Kit::new(&run.robot, xml, arm)?.ready(&run.objs, check, &o, &from)?;
                // 어떻게 집을지는 첫 집기만 물리에서 해 본다: 다음 것은 앞의 것이 놓인 뒤에 고른다
                if i == 0 {
                    let (ways, note) = Choosing::start(ask(&run, xml, &o, &ready, &from, steps.get(n + 1))).wait(CHOOSE);
                    out["choice"] = note;
                    if ways.is_empty() {
                        return Err(ready.p.err().unwrap_or("no way to grasp it was found".into()));
                    }
                }
                guess = true;
                pick_like(&mut run, what)
            })()
            .map_err(|e: String| (n, e)),
            Step::Rest => {
                check.follow(&run.robot, &run.objs);
                let r = crate::moveto::way_home(&run.robot, xml, check, &run.objs, &from).map(|w| run.at = w.last().unwrap().1).map_err(|e| (n, e));
                run.shut = None;
                r
            }
            _ => {
                m = together(&list[i..], |_, _| false);
                let part = &list[i..i + m];
                let (held, was) = (run.held.clone(), run.clone());
                if guess && held.is_some() {
                    after.extend(part.iter().map(|x| x.0 + 1));
                }
                let r = seek(&mut run, check, part, held.as_ref(), &from, WAYS).map(drop);
                match r {
                    Err((k, why)) if guess && held.is_some() || stirred => {
                        unsure.push(json!({"step": k + 1, "why": why}));
                        // 길은 몰라도 끝난 뒤의 자리는 안다
                        run = was;
                        part.iter().try_for_each(|x| run.keys(x.1).map(drop).map_err(|e| (x.0, e)))
                    }
                    r => r,
                }
            }
        };
        if let Err((k, why)) = got {
            return json!({"ok": false, "step": k + 1, "did": word(&steps[k]), "why": why, "moved": false});
        }
        guess &= run.held.is_some();
        stirred |= list[i..i + m].iter().any(|x| stirs(x.1, run.held.is_some() || run.shut.is_some()));
        i += m;
    }
    if !after.is_empty() {
        out["known_after_the_grasp"] = json!({"steps": after, "why": "how the object sits in the jaws is known only once it is held; these steps were checked as if it were held upright from straight above, and are checked again then"});
    }
    if !unsure.is_empty() {
        out["unsure"] = json!(unsure);
    }
    out
}

/// 동작 기록에서 경유점 goal(시각 t)을 지날 때 가장 가까웠던 관절
fn passed(trace: &str, t: f64, goal: &[f64; 6]) -> Option<[f64; 6]> {
    let far = |q: &[f64; 6]| (0..5).map(|j| (q[j] - goal[j]).abs()).fold(0.0, f64::max);
    trace
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter(|r| r["tr"].as_f64().is_some_and(|x| x > t - PASS && x < t + PASS))
        .filter_map(|r| r["read"].as_array()?.iter().filter_map(Value::as_f64).collect::<Vec<_>>().try_into().ok())
        .min_by(|a, b| far(a).total_cmp(&far(b)))
}

/// 미는 길(책상 위 두 점)에 걸리는 물체 가운데 첫 점에서 가장 가까운 것: 이것이 밀려 간다
fn pushed(objs: &[Obj], a: &V3, b: &V3) -> Option<u64> {
    // 아래로 누르기: 그 점 밑에 있는 가장 높은 것
    if (b[0] - a[0]).hypot(b[1] - a[1]) < 0.005 {
        return objs.iter().filter(|o| (o.c[0] - a[0]).hypot(o.c[1] - a[1]) < 0.5 * o.len.max(o.wid) && o.top > b[2] + kin::DESK_Z - 0.01).max_by(|x, y| x.top.total_cmp(&y.top)).map(|o| o.id);
    }
    in_way(objs, a, b).into_iter().min_by(|x, y| x.0.total_cmp(&y.0)).map(|x| x.1)
}

/// 미는 길에 걸리는 물체 모두: 첫 점에서 물체까지의 거리(m)와 번호
fn in_way(objs: &[Obj], a: &V3, b: &V3) -> Vec<(f64, u64)> {
    let d = [b[0] - a[0], b[1] - a[1]];
    let l = d[0].hypot(d[1]).max(1e-6);
    objs.iter()
        .filter_map(|o| {
            let v = [o.c[0] - a[0], o.c[1] - a[1]];
            let (along, side) = ((v[0] * d[0] + v[1] * d[1]) / l, (v[0] * d[1] - v[1] * d[0]).abs() / l);
            let r = 0.5 * o.len.max(o.wid);
            (along > 0.0 && along - r < l + 0.01 && side < r + 0.01 && o.bottom < a[2] + kin::DESK_Z && o.top > a[2] + kin::DESK_Z - 0.01).then_some((along - r, o.id))
        })
        .collect()
}

/// 이 요청이 쥐거나 나르는 물체의 번호(지도가 무엇을 들었는지 안다): 무는 것으로 끝나면 그것, 아니면 들고 시작한 것.
/// 지도는 번호를 무는 순간에만 읽으므로, 앞의 것을 놓고 새로 무는 요청에는 새 번호를 싣는다
fn in_hand(before: Option<&Held>, after: Option<&Held>) -> Option<u64> {
    after.or(before).map(|h| h.id)
}

/// 쥔 물체는 이만큼(틱)까지 눌린다. 더 오므라든 집게는 물체가 빠져 빈손으로 닫히는 중이다: 크게 벌려 문 것은 옮기는 동안 빈손 자리까지 다 닫히지 못한다
/// (가상 팔 100 여 판: 쥔 채로는 111 까지, 빠진 것은 355 부터)
const SQUASH: f64 = 200.0;

/// 쥔 채 시작한 동작의 기록에서, 벌리기 전에 집게가 빈손 자리까지 닫혔거나, 시각 low 전에 SQUASH 넘게 오므라들었나
fn lost(trace: &str, empty: f64, low: f64) -> bool {
    let mut first = None;
    trace
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter_map(|r| Some((r["cmd"][5].as_f64()?, r["read"][5].as_f64()?, r["tr"].as_f64().unwrap_or(0.0))))
        .take_while(|(cmd, read, _)| cmd < &(read + 30.0))
        .any(|(_, read, t)| read <= empty + crate::held::DROP_OVER_EMPTY || t < low && read < *first.get_or_insert(read) - SQUASH)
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
    let o = run.find(what)?.clone();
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
        let mut run = Run::new(robot(), vec![cup(1, [0.24, 0.05])], UP);
        assert!(run.keys(&Step::Place([0.2, 0.0])).is_err());
        for to in [[0.24, -0.08], [0.20, 0.10], [0.28, 0.0]] {
            let mut run = Run::new(robot(), vec![cup(1, [0.24, 0.05])], UP);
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

    #[test]
    fn a_full_hand_must_let_go_first() {
        let ok = |s: &str| lets_go(&parse(s).unwrap());
        assert!(ok("open; rest") && ok("go by 0 0 -40; open; pick O1") && !ok("rest") && !ok("pick O1; open") && !ok("go 200 0 90"));
    }

    /// 든 채 `open` 이면 받치는 면(책상 · 밑의 상자)까지 내려가서 놓는다. 내리지 않기로 하면 그 자리에서
    #[test]
    fn open_sets_the_object_down_first() {
        let flat = Obj { top: kin::DESK_Z + 0.04, len: 0.14, wid: 0.14, ..cup(2, [0.24, -0.05]) };
        for (to, under) in [([0.24, 0.05], 0.0), ([0.24, -0.05], 0.04)] {
            let mut run = Run::new(robot(), vec![cup(1, [0.24, 0.05]), flat.clone()], UP);
            pick_like(&mut run, &["O1".into()]).unwrap();
            let z = tip(&run.robot, &model_q(&run.robot, &run.at))[2] - kin::DESK_Z;
            run.keys(&Step::Go([to[0], to[1], z])).unwrap();
            let (h, was) = (run.held.clone().unwrap(), run.clone());
            let w = run.keys(&Step::Open).unwrap();
            let p = h.over(&run.robot, &model_q(&run.robot, &w.iter().find(|x| x.0 == "open").unwrap().1));
            assert!((p[2] - kin::DESK_Z - under - GAP).abs() < 0.005 && w[0].1[5] == kin::GRIP_TICK0, "{under}: {p:?}");
            assert_eq!(Run { drop: true, ..was }.keys(&Step::Open).unwrap()[0].0, "open");
        }
    }

    /// 놓은 컵에서 손끝이 컵 위로 다 나온 뒤에 옆으로 간다. 낮은 물체에서는 늘 오르던 만큼
    #[test]
    fn the_hand_leaves_a_tall_object_before_turning() {
        for (tall, least) in [(0.03, OVER + 0.02), (0.106, 0.106 + CLEAR_TOP)] {
            let mut run = Run::new(robot(), vec![Obj { top: kin::DESK_Z + tall, ..cup(1, [0.2, 0.05]) }], UP);
            pick_like(&mut run, &["O1".into()]).unwrap();
            // 바닥 가까이를 문 것
            run.held.as_mut().unwrap().foot = { let h = run.held.as_ref().unwrap(); let g = run.robot.tcp(&h.grasp); mtv(&g.r, sub([0.2, 0.05, tip(&run.robot, &h.grasp)[2] - 0.02], g.p)) };
            let w = run.keys(&Step::Place([0.2, -0.05])).unwrap();
            let z = |w: &Way| tip(&run.robot, &model_q(&run.robot, &w.1))[2] - kin::DESK_Z;
            let (low, end) = (z(w.iter().find(|x| x.0 == "open").unwrap()), z(w.last().unwrap()));
            assert!(end > least - 0.005 && end - low > OVER + 0.015, "{tall}: {low} {end}");
        }
    }

    /// 문 동작을 되풀이해 손 안의 자세를 알고, 상자 가운데에 놓으면 서고 가장자리 밖에 걸치면 넘어지는 것을 미리 안다
    #[test]
    fn a_fall_is_foreseen() {
        let slab = |id, name: &str, c, a: f64, b: f64, tall| Obj { len: a, wid: b, top: kin::DESK_Z + tall, outline: vec![[a / 2.0, b / 2.0], [-a / 2.0, b / 2.0], [-a / 2.0, -b / 2.0], [a / 2.0, -b / 2.0]], ..Obj { name: name.into(), ..cup(id, c) } };
        let objs = vec![slab(1, "block", [0.22, 0.05], 0.05, 0.03, 0.07), slab(2, "box", [0.22, -0.12], 0.14, 0.14, 0.03)];
        let mut run = Run::new(robot(), objs.clone(), UP);
        let mut w = run.keys(&Step::Grab(vec!["O1".into()])).unwrap();
        w.extend(run.keys(&Step::By([0.0, 0.0, 0.06])).unwrap());
        // 기록: 집게는 물체의 폭에서 선다
        let gap = |t: f64| crate::rlgrasp::Hand::of(&run.robot, &model_q(&run.robot, &[2047.0, 2047.0, 2047.0, 2047.0, 2047.0, t])).gap;
        let jaw = (1333..2700).map(f64::from).find(|&t| gap(t) > 0.03).unwrap();
        let keys = crate::moveto::timed(&UP, &w);
        let shut = keys[w.iter().position(|x| x.0 == "close").unwrap()].0;
        let mut text = json!({"start": UP}).to_string();
        for i in 0..((keys.last().unwrap().0 + 0.5) / 0.02) as usize {
            let t = i as f64 * 0.02;
            let mut g = crate::motion::goal_at(&UP, &keys, t).map(f64::round);
            let hold = t > shut;
            if hold {
                g[5] = g[5].max(jaw - 61.0);
            }
            text += &format!("\n{}", json!({"tc": t, "cmd": g, "read": with5(g, g[5].max(jaw)), "grip": if hold { "hold" } else { "free" }}));
        }
        let h = Lab::new(&run.robot, &crate::calib::real_xml(), &objs, 1, &UP).unwrap().replay(&[text]).expect("the block is held");
        let mut held = run.held.clone().unwrap();
        let was = held.foot;
        held.seen(&run.robot, &h);
        assert!(norm(sub(held.foot, was)) < 0.01, "{was:?} {:?}", held.foot);
        run.held = Some(held);
        let ends = [[0.22, -0.12], [0.22, -0.12 + 0.07 + 0.012]].map(|c| {
            let mut run = run.clone();
            run.objs[1].c = c;
            let w = run.keys(&Step::PlaceOn(vec!["O2".into()])).unwrap();
            let keys = crate::moveto::timed(&UP, &w);
            let o = &run.objs[0];
            let r = h.drop(&run.robot, &with5(ticks(&run.robot, &h.q), jaw), &keys, keys.last().unwrap().0 + 0.3, false).unwrap();
            (r, r.stands([o.c[0], o.c[1], o.bottom]))
        });
        assert!(ends[0].1 && !ends[1].1, "{ends:?}");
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

    /// 깔린 종이(지도에는 두께 15 mm 로 그려진다) 위에는 책상에 놓듯 놓이고, 종이로 읽힌 상자와 납작한 책은 길을 막는다
    #[test]
    fn paper_on_the_desk_does_not_stop_a_place() {
        let put = |name: &str, tall: f64, step: &str| {
            let objs = vec![slab(1, "block", [0.24, 0.05], 0.05, 0.03, 0.06), slab(2, name, [0.24, -0.10], 0.2, 0.12, tall)];
            let mut run = holding(objs);
            let held = run.held.clone().unwrap();
            let mut check = crate::rl::Check::new(&run.robot, &crate::calib::real_xml(), &run.objs).unwrap();
            let (steps, from) = (parse(step).unwrap(), run.at);
            plan(&mut run, &mut check, &[(0, &steps[0])], Some(&held), &from).map(|_| run.objs[0].bottom - kin::DESK_Z)
        };
        assert_eq!(put("paper", 0.015, "place 240 -100").unwrap(), 0.0);
        assert_eq!(put("paper", 0.015, "place on paper").unwrap(), 0.0);
        assert!((put("book", 0.015, "place on book").unwrap() - 0.015).abs() < 1e-9);
        assert_eq!(put("paper", 0.025, "place 240 -100").unwrap(), 0.0);
        for (name, tall) in [("book", 0.015), ("paper", 0.04)] {
            assert!(put(name, tall, "place 240 -100").unwrap_err().1.contains("O2"), "{name} {tall}");
        }
    }

    /// 놓고 쉬러 가는 길에는 놓은 물체가 손목 화면에 한 번도 들어오지 않는다. 볼 자리를 지나 가면 들어오고, 1 초도 더 걸리지 않는다
    #[test]
    fn the_placed_object_is_seen_on_the_way_to_rest() {
        let (r, xml) = (robot(), crate::calib::real_xml());
        for to in [[0.30, 0.04], [0.24, -0.12], [0.22, 0.13]] {
            let mut run = Run::new(r.clone(), vec![cup(1, [0.24, 0.05])], UP);
            pick_like(&mut run, &["O1".into()]).unwrap();
            let from = run.at;
            let w = run.keys(&Step::Place(to)).unwrap();
            let last = w.last().unwrap().1;
            let (t, open) = (crate::rl::thing(&run.objs[0]), w.iter().position(|x| x.0 == "open").unwrap());
            let mut check = crate::rl::Check::new(&r, &xml, &run.objs).unwrap();
            // 보이는 시간과 길 전체의 시간(s)
            let seen = |home: Vec<Way>| {
                let keys = crate::moveto::timed(&from, &[w.clone(), home].concat());
                let (t0, end) = (keys[open].0 + LET_S, keys.last().unwrap().0);
                let n = (0..((end - t0) / 0.02) as usize).filter(|i| {
                    let s = crate::rl::see(&r, &model_q(&r, &crate::motion::goal_at(&from, &keys, t0 + 0.02 * *i as f64)), &t, &[]);
                    s.vis > 0.6 && s.dz + s.want > 0.2
                });
                (0.02 * n.count() as f64, end)
            };
            let direct = seen(crate::moveto::way_home(&r, &xml, &mut check, &run.objs, &last).unwrap());
            let by = seen(home_past(&run, &xml, &mut check, &last, 1).unwrap());
            assert!(direct.0 == 0.0 && by.0 > 0.4 && by.1 < direct.1 + 1.0, "{to:?} {direct:?} {by:?}");
        }
    }

    /// 가로 a · 세로 b · 높이 tall 의 상자(면까지)
    fn slab(id: u64, name: &str, c: [f64; 2], a: f64, b: f64, tall: f64) -> Obj {
        let v = |i: usize| [c[0] + a * ((i & 1) as f64 - 0.5), c[1] + b * ((i >> 1 & 1) as f64 - 0.5), kin::DESK_Z + tall * (i >> 2) as f64];
        let f = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
        let outline = vec![[a / 2.0, b / 2.0], [-a / 2.0, b / 2.0], [-a / 2.0, -b / 2.0], [a / 2.0, -b / 2.0]];
        Obj { name: name.into(), len: a, wid: b, top: kin::DESK_Z + tall, outline, tris: f.iter().flat_map(|f| [[v(f[0]), v(f[1]), v(f[2])], [v(f[0]), v(f[2]), v(f[3])]]).collect(), ..cup(id, c) }
    }
    /// 상자 1 을 물고 6 cm 든 채
    fn holding(objs: Vec<Obj>) -> Run {
        let mut run = Run::new(robot(), objs, UP);
        run.keys(&Step::Grab(vec!["O1".into()])).unwrap();
        run.keys(&Step::By([0.0, 0.0, 0.06])).unwrap();
        run
    }

    /// 시킨 자리가 옆 물체와 겹치면 집기 전에 빈 자리와 함께 말하고, 조금만 겹치면 놓인 것으로 치는 거리 안에서 비켜 놓는다. 그 빈 자리에는 정말 놓인다
    #[test]
    fn a_taken_place_is_told_before_the_grasp() {
        let objs = || vec![slab(1, "block", [0.24, 0.08], 0.05, 0.03, 0.06), slab(2, "box", [0.33, -0.05], 0.10, 0.10, 0.05)];
        let mut run = holding(objs());
        let mut check = crate::rl::Check::new(&run.robot, &crate::calib::real_xml(), &run.objs).unwrap();
        let why = clash(&run, &mut check, &Step::Place([0.32, -0.05])).unwrap();
        assert!(why.contains("O2 box"), "{why}");
        let p: Vec<f64> = why.rsplit_once('(').unwrap().1.trim_end_matches(") mm").split(", ").map(|x| x.parse::<f64>().unwrap() / 1e3).collect();
        let (held, from) = (run.held.clone().unwrap(), run.at);
        let put = |run: &mut Run, check: &mut crate::rl::Check, p: [f64; 2]| seek(run, check, &[(0, &Step::Place(p))], Some(&held), &from, WAYS).map(|_| run.objs[0].c);
        assert!(put(&mut run.clone(), &mut check, [p[0], p[1]]).is_ok(), "{why}");
        // 빈 자리는 시킨 그대로, 모서리만 걸치면 비켜서
        assert_eq!(put(&mut run.clone(), &mut check, [0.22, -0.05]).unwrap(), [0.22, -0.05]);
        let near = [0.262, -0.05];
        assert!(clash(&run, &mut check, &Step::Place(near)).is_none());
        let c = put(&mut run, &mut check, near).unwrap();
        let off = (c[0] - near[0]).hypot(c[1] - near[1]);
        assert!(off > 1e-3 && off < NEAR && c[0] < near[0], "{c:?}");
    }

    /// 찬 자리에 놓으라면 미리보기도 시작 전에 거절하지만, 그 앞에서 물체들을 밀면 자리가 빌지 미리 알 수 없으니 거절하지 않는다
    #[test]
    fn a_place_cleared_by_a_push_is_not_refused_before_it() {
        let scene = std::env::temp_dir().join(format!("pam_cleared_{}.txt", std::process::id()));
        std::fs::write(&scene, "box 0.22 0.10 0 0.04 0.04 0.05 200 40 40\nbox 0.26 -0.06 0 0.05 0.05 0.05 40 200 40\nbox 0.26 -0.12 0 0.05 0.05 0.05 40 40 200\n").unwrap();
        let ask = |steps: &str| job(&["seq", steps, "--mem", &scene.to_string_lossy(), "--arm", "127.0.0.1:1"].map(String::from), &crate::calib::real_xml()).unwrap();
        let no = ask("grab O0; place 260 -90; rest");
        assert!(no["ok"] == false && no["step"] == 2 && no["why"].as_str().unwrap().contains("nearest free"), "{no}");
        let yes = ask("push 260 0 20 to 260 -200 20; rest; grab O0; place 260 -90; rest");
        assert!(yes["ok"] == true, "{yes}");
        let _ = std::fs::remove_file(scene);
    }

    /// 든 채 끝난 것을 다음 명령이 같은 자세로 이어 받아 놓고, 집게가 달라졌거나 지도가 나중에 책상에서 본 것은 이어 받지 않는다
    #[test]
    fn what_was_left_in_the_jaws_is_known_to_the_next_list() {
        let run = holding(vec![slab(1, "block", [0.24, 0.05], 0.05, 0.03, 0.06)]);
        let dir = std::env::temp_dir().join(format!("pam_held_{}", std::process::id()));
        let mut h = run.held.clone().unwrap();
        (h.jaw, h.pts) = (1700.0, vec![[0.01, 0.02, 0.03]]);
        keep(&dir, Some((&h, &run.objs[0])), &run.robot);
        let now = |jaw: f64| with5(run.at, jaw);
        let read_as = |jaw: f64, objs: &[Obj], says| taken(&dir, Path::new("none"), &run.robot, objs, &now(jaw), says);
        let read = |jaw: f64, objs: &[Obj]| read_as(jaw, objs, None);
        assert!(read_as(1700.0, &[], Some(1)).is_some() && read_as(1700.0, &[], Some(2)).is_none() && read(1700.0, &[slab(1, "cup", [0.3, 0.0], 0.05, 0.05, 0.05)]).is_none());
        let (g, o) = read(1690.0, &[]).unwrap();
        let near = |a: &V3, b: &V3| norm(sub(*a, *b)) < 1e-9;
        assert!(g.id == 1 && near(&g.foot, &h.foot) && near(&g.lean, &h.lean) && g.grasp == h.grasp && g.pts == h.pts && o.name == "block" && o.tris == run.objs[0].tris);
        let mut next = Run { held: Some(g), objs: vec![o], ..run.clone() };
        assert!(next.keys(&Step::Place([0.22, -0.08])).is_ok() && next.held.is_none());
        let desk = Obj { last_seen: crate::source::now() + 5.0, ..run.objs[0].clone() };
        assert!(read(1500.0, &[]).is_none() && read(1690.0, &[desk]).is_none());
        keep(&dir, None, &run.robot);
        assert!(read(1690.0, &[]).is_none());
        let _ = std::fs::remove_dir_all(dir);
    }

    /// 팔이 할 일을 다 했어도 놓은 것을 보지 못했으면 그렇게 말한다
    #[test]
    fn an_unseen_place_is_not_called_confirmed() {
        let o = cup(3, [0.2, 0.0]);
        let mut g = Goal::new(1, &o, 10.0);
        assert!(confirmed(0, &[], true).is_none() && !confirmed(1, &[], false).unwrap().0);
        let (ok, why) = confirmed(1, std::slice::from_ref(&g), true).unwrap();
        assert!(!ok && why.unwrap().contains("O3 cup: no photo"));
        // 물리가 말한 자리, 사진은 있지만 아직 맞추지 않은 자리, 사진에 맞춘 자리
        for (by, t, ok, says) in [(crate::act::BY_PHYSICS, 11.0, false, "no photo"), (0, 12.0, false, "not fitted"), (crate::act::BY_CAMERA, 12.0, true, "")] {
            g.see(&[Obj { last_seen: t, by, ..cup(3, [0.21, 0.0]) }]);
            let (is, why) = confirmed(1, std::slice::from_ref(&g), true).unwrap();
            assert!(is == ok && why.unwrap_or_default().contains(says), "{by}");
        }
    }

    /// 하나를 놓고 다른 것을 무는 요청은 새로 무는 것의 번호를 싣는다
    #[test]
    fn a_grab_tells_the_map_what_it_takes() {
        let r = robot();
        let h = |id| Held::new(&r, &cup(id, [0.2, 0.0]), [0.0; 6], 1500.0);
        assert_eq!([in_hand(Some(&h(0)), Some(&h(1))), in_hand(None, Some(&h(1))), in_hand(Some(&h(0)), None), in_hand(None, None)], [Some(1), Some(1), Some(0), None]);
    }

    /// 벌리라고 하기 전에 빈손까지 닫혔으면 놓친 것, 벌린 뒤에 좁아지는 것은 아니다
    #[test]
    fn a_drop_on_the_way_is_noticed() {
        let t = |v: &[(f64, f64)]| v.iter().map(|(c, r)| json!({"cmd": [0, 0, 0, 0, 0, c], "read": [0, 0, 0, 0, 0, r]}).to_string()).collect::<Vec<_>>().join("\n");
        assert!(!lost(&t(&[(1540.0, 1600.0), (1541.0, 1601.0), (1930.0, 1610.0), (1930.0, 1340.0)]), 1340.0, 9.0));
        assert!(lost(&t(&[(1540.0, 1600.0), (1333.0, 1450.0), (1333.0, 1341.0), (1930.0, 1345.0)]), 1340.0, 9.0));
        // 크게 벌려 문 것: 빈손 자리까지 닫히기 전에 놓을 때가 와도, 많이 오므라들었으면 빠진 것이다. 눌린 것은 아니다
        assert!(lost(&t(&[(1939.0, 2000.0), (1649.0, 1710.0), (1930.0, 1710.0)]), 1340.0, 9.0) && !lost(&t(&[(1939.0, 2000.0), (1829.0, 1890.0), (2100.0, 1890.0)]), 1340.0, 9.0));
        // 다 내려온 뒤에 오므라든 것은 빠뜨린 것이 아니다
        assert!(!lost(&t(&[(1939.0, 2000.0), (1649.0, 1710.0)]), 1340.0, 0.0));
    }

    /// 옮긴 물체는 지도가 옮긴 뒤의 사진으로 다시 볼 때까지 여기서 아는 자리에 있고, 쥔 물체는 지도에 없어도 남는다. 나머지는 지도를 따른다
    #[test]
    fn the_map_does_not_undo_what_was_just_moved() {
        let seen = |id, c, t| Obj { last_seen: t, ..cup(id, c) };
        let mine = [cup(1, [0.2, 0.1]), cup(2, [0.3, 0.0]), cup(3, [0.25, -0.1])];
        let moved = HashMap::from([(1, 100.0)]);
        let at = |new: Vec<Obj>, id: u64| merge(&mine, new, Some(3), &moved).into_iter().find(|o| o.id == id).map(|o| o.c);
        let old = vec![seen(1, [0.3, -0.1], 99.0), seen(2, [0.31, 0.0], 99.0)];
        assert_eq!((at(old.clone(), 1), at(old.clone(), 2), at(old, 3)), (Some([0.2, 0.1]), Some([0.31, 0.0]), Some([0.25, -0.1])));
        assert_eq!(at(vec![seen(1, [0.21, 0.1], 101.0)], 1), Some([0.21, 0.1]));
        // 지도에서 사라진 것 가운데 여기서 옮긴 것만 남는다
        assert_eq!((at(vec![], 1), at(vec![], 2)), (Some([0.2, 0.1]), None));
    }

    /// 한 동작으로 잇는 데는 집기 · 쉬기 앞까지, 문 뒤까지, 방금 놓은 물체에 기대는 단계 앞까지
    #[test]
    fn steps_run_together_until_something_must_be_known() {
        let objs = [cup(1, [0.2, 0.1]), cup(2, [0.3, 0.0])];
        let n = |t: &str, eyes: bool| {
            let s = parse(t).unwrap();
            let l: Vec<(usize, &Step)> = s.iter().enumerate().collect();
            together(&l, |a, b| eyes && leans(&objs, Some(1), a, b))
        };
        assert_eq!((n("place 200 0; go 200 0 100; close; rest", true), n("open; grab O2; go by 0 0 50", true), n("pick O1", true)), (3, 2, 0));
        assert_eq!((n("place 200 0; press O1; rest", true), n("place 200 0; press O1; rest", false), n("place 200 0; press O2; rest", true)), (1, 2, 2));
    }

    /// 서지 않고 지나간 경유점에 닿았는지는 그 둘레의 기록으로 안다
    #[test]
    fn a_waypoint_passed_on_the_way_is_checked_in_the_record() {
        let t: Vec<String> = (0..100).map(|i| json!({"tr": 0.02 * i as f64, "read": [2000 + 10 * i, 2000, 2000, 2000, 2000, 1500]}).to_string()).collect();
        let near = |x: f64| passed(&t.join("\n"), 1.0, &[x, 2000.0, 2000.0, 2000.0, 2000.0, 1333.0]).unwrap()[0];
        assert_eq!(near(2533.0), 2530.0);
        // 그 시각 둘레에 없던 자리
        assert!((near(2950.0) - 2950.0).abs() > SHORT);
    }

    /// 옮긴 물체의 검사 자세를 고친 것과, 옮긴 자리에서 새로 만든 것의 답이 같다. 다시 문 물체도
    #[test]
    fn a_followed_object_is_checked_where_it_went() {
        let r = robot();
        let xml = crate::calib::real_xml();
        let v = |c: [f64; 2], i: usize| [c[0] + 0.05 * (i & 1) as f64 - 0.025, c[1] + 0.03 * (i >> 1 & 1) as f64 - 0.015, kin::DESK_Z + 0.06 * (i >> 2) as f64];
        let block = |c: [f64; 2]| {
            let f = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
            Obj { len: 0.05, wid: 0.03, tris: f.iter().flat_map(|f| [[v(c, f[0]), v(c, f[1]), v(c, f[2])], [v(c, f[0]), v(c, f[2]), v(c, f[3])]]).collect(), ..cup(1, c) }
        };
        let was = [block([0.24, -0.12])];
        let now = [was[0].moved([0.22, 0.08], 0.6)];
        let mut run = Run::new(r.clone(), now.to_vec(), UP);
        let down = run.keys(&Step::Go([0.22, 0.08, 0.10])).unwrap()[0];
        let path = [("start", UP), down];
        let clear = |c: &mut crate::rl::Check| c.path(&r, &path, json!({"ok": true}))["clearance_mm"].as_f64().unwrap();
        let mut a = crate::rl::Check::new(&r, &xml, &was).unwrap();
        a.follow(&r, &now);
        let mut b = crate::rl::Check::new(&r, &xml, &now).unwrap();
        assert!((clear(&mut a) - clear(&mut b)).abs() < 0.3 && clear(&mut a) < 60.0, "{} {}", clear(&mut a), clear(&mut b));
        // 쥔 채 옮기면 손에 붙은 물체가 책상에 닿는지까지 같다
        let q = model_q(&r, &down.1);
        for c in [&mut a, &mut b] {
            c.carry(Some((1, q, q)), None, None, &r);
        }
        assert!((clear(&mut a) - clear(&mut b)).abs() < 0.3);
    }

    /// `close` 뒤에는 `open` 까지 계속 조이고(다음 동작으로 나뉘어 집게가 읽은 자리에서 시작해도), 닫기 전만큼은 벌린다
    #[test]
    fn closed_jaws_keep_squeezing_until_open() {
        let mut run = Run::new(robot(), vec![], [UP[0], UP[1], UP[2], UP[3], UP[4], 1950.0]);
        run.keys(&Step::Close).unwrap();
        run.at[5] = 1600.0;
        for s in [Step::Go([0.22, 0.0, 0.10]), Step::By([0.0, 0.0, 0.03])] {
            assert!(run.keys(&s).unwrap().iter().all(|w| w.1[5] == kin::GRIP_TICK0));
            run.at[5] = 1600.0;
        }
        assert_eq!(run.keys(&Step::Open).unwrap()[0].1[5], 1950.0);
        run.keys(&Step::Go([0.22, 0.0, 0.10])).unwrap();
        assert_eq!(run.at[5], 1950.0);
    }

    /// 무엇인지 모르는 것을 문 채 시작한 차례: 낮은 데서 드는 동안에도 조이고, 여는 단계는 앞에 go 가 있어도 문 자리에서 놓일 만큼 벌리고 위로 물러난다
    #[test]
    fn what_the_jaws_hold_at_the_start_is_let_go_where_asked() {
        let r = robot();
        let (at, mut seed) = ([0.22, 0.05, kin::DESK_Z + 0.02], arm_q(&model_q(&r, &UP)));
        seed[0] = pan_to(&r, &at);
        let q = reach(&r, at, &seed, seed[4]).unwrap();
        let start = with5(ticks(&r, &with(&q)), 1700.0);
        assert!(low(&r, &start));
        let mut run = Run::new(r.clone(), vec![], start);
        (run.shut, run.full) = full_hand(true, &start);
        let steps = parse("go by 0 0 -20; open").unwrap();
        let list: Vec<(usize, &Step)> = steps.iter().enumerate().collect();
        let mut check = crate::rl::Check::new(&r, &crate::calib::real_xml(), &[]).unwrap();
        let (w, _) = plan(&mut run, &mut check, &list, None, &start).unwrap();
        let k = w.iter().position(|x| x.0 == "open").unwrap();
        assert!(w[0].0 == "up" && w[..k].iter().all(|x| x.1[5] == kin::GRIP_TICK0), "{w:?}");
        // 서보 서버는 문 자리에서 37 틱 넘게 벌리는 키에서 놓는다
        assert!(w[k..].iter().all(|x| x.1[5] >= 1700.0 + LET_FREE) && w.len() > k + 1 && !run.full && run.shut.is_none(), "{w:?}");
    }

    /// 놓은 뒤 이어지는 단계의 길은 방금 놓은 물체와도 견준다
    #[test]
    fn the_way_after_a_place_is_checked_against_what_was_placed() {
        let r = robot();
        let v = |c: [f64; 2], i: usize| [c[0] + 0.05 * (i & 1) as f64 - 0.025, c[1] + 0.03 * (i >> 1 & 1) as f64 - 0.015, kin::DESK_Z + 0.06 * (i >> 2) as f64];
        let c = [0.24, 0.05];
        let f = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
        let block = Obj { len: 0.05, wid: 0.03, tris: f.iter().flat_map(|f| [[v(c, f[0]), v(c, f[1]), v(c, f[2])], [v(c, f[0]), v(c, f[2]), v(c, f[3])]]).collect(), ..cup(1, c) };
        let mut run = Run::new(r.clone(), vec![block], UP);
        run.keys(&Step::Grab(vec!["O1".into()])).unwrap();
        run.keys(&Step::By([0.0, 0.0, 0.06])).unwrap();
        let held = run.held.clone().unwrap();
        let mut check = crate::rl::Check::new(&r, &crate::calib::real_xml(), &run.objs).unwrap();
        for (go, clear) in [("go 240 -100 20", false), ("go 240 -100 130", true)] {
            let steps = parse(&format!("place 240 -100; {go}")).unwrap();
            let list: Vec<(usize, &Step)> = steps.iter().enumerate().collect();
            let from = run.at;
            let e = plan(&mut run.clone(), &mut check, &list, Some(&held), &from);
            assert!(if clear { e.is_ok() } else { matches!(&e, Err((1, w)) if w.contains("O1")) }, "{go}: {e:?}");
        }
    }

    /// 놓으러 가는 길에 높은 상자가 있으면 더 들거나 접고 간다
    #[test]
    fn a_tall_neighbour_is_carried_over() {
        let r = robot();
        let slab = |id, c: [f64; 2], a: f64, b: f64, tall: f64| {
            let v = |i: usize| [c[0] + a * ((i & 1) as f64 - 0.5), c[1] + b * ((i >> 1 & 1) as f64 - 0.5), kin::DESK_Z + tall * (i >> 2) as f64];
            let f = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
            Obj { len: a, wid: b, top: kin::DESK_Z + tall, tris: f.iter().flat_map(|f| [[v(f[0]), v(f[1]), v(f[2])], [v(f[0]), v(f[2]), v(f[3])]]).collect(), ..cup(id, c) }
        };
        let mut run = Run::new(r.clone(), vec![slab(1, [0.22, 0.1], 0.05, 0.03, 0.06), slab(2, [0.24, 0.0], 0.05, 0.05, 0.09)], UP);
        run.keys(&Step::Grab(vec!["O1".into()])).unwrap();
        run.keys(&Step::By([0.0, 0.0, 0.05])).unwrap();
        let (held, from) = (run.held.clone().unwrap(), run.at);
        let mut check = crate::rl::Check::new(&r, &crate::calib::real_xml(), &run.objs).unwrap();
        let step = Step::Place([0.22, -0.1]);
        let part = [(0, &step)];
        assert!(plan(&mut run.clone(), &mut check, &part, Some(&held), &from).is_err());
        let w = plan_high(&mut run, &mut check, &part, Some(&held), &from).unwrap().0;
        assert!(run.high != HIGHER[0] && w.iter().any(|x| x.0 == "lower"));
    }

    /// 미는 길에 겹쳐 놓인 둘은 다 닿아도 되고, 길 밖의 것은 아니다
    #[test]
    fn everything_in_the_way_of_a_push_may_be_touched() {
        let at = |id: u64, c: [f64; 2]| Obj { id, name: "box".into(), c, len: 0.04, wid: 0.04, top: kin::DESK_Z + 0.04, bottom: kin::DESK_Z, ..Default::default() };
        let objs = [at(1, [0.25, 0.0]), at(2, [0.25, 0.02]), at(3, [0.35, 0.0])];
        let mut ids: Vec<u64> = in_way(&objs, &[0.25, -0.06, 0.03], &[0.25, 0.06, 0.03]).into_iter().map(|x| x.1).collect();
        ids.sort();
        assert_eq!(ids, [1, 2]);
        assert_eq!(pushed(&objs, &[0.25, -0.06, 0.03], &[0.25, 0.06, 0.03]), Some(1));
    }

    /// 밀기와 쥔 채 가기는 손끝이 곧은 길을 간다
    #[test]
    fn pushes_in_a_straight_line() {
        let mut run = Run::new(robot(), vec![], UP);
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
