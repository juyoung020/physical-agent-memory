//! `pam-arm look <물체>`: 손목 카메라로 물체를 다시 보고 지금 자리를 답한다.
//!
//! 이미 잘 보이면(볼 자리에서 IN_PX 안, 깊이가 나오는 거리, 덜 가림) 움직이지 않는다. 아니면 손목 돌림은 그대로 두고 나머지 네 관절만, 물체가
//! 집게 턱 위의 빈 곳에 오는 자세 가운데 지금에서 가장 조금 움직이는 것으로 곧장 간다. 빈 집게는 벌려 화면을 덜 가린다. 길은 sweep 과 같은 계획기로 물체 메시 · 책상과의 사이를 잰다.
//! 학습한 focus 정책보다 빠르고 가운데에 더 가깝다(실물 2026-12-23, 물체 여섯: 1.5 초 · 33 화소, 정책 2.2 초 · 60 화소).
use crate::act::Obj;
use crate::moveto::{GRIP_CLEAR, HOVER, LIFT, UP, Way, live, send_from, wait_photos};
use crate::rl::{Check, See, Thing, see, thing, view_json};
use crate::source::{ArmAddr, REAL_ARM, model_q, ticks};
use kin::Robot;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const HELP: &str = "pam-arm look <O<id>|name|x y> [--on <O<id>|name>] [--mem <memory folder>] [--arm host:port] [--go]
  Looks at one object of the live map again and answers where it is now (place_mm, moved_mm against where the map had it before).
  --on: also answers whether it now stands on that other object (on_it), for checking after it was put there.
  An object already well in view is not moved to. Otherwise the arm goes straight to the nearest pose that has it in the middle of the
  picture, without turning the wrist. Without --go: the pose and the collision check only. The arm stays there with its torque on (pam-arm rest).";

/// 잘 보임: 가운데에서 벗어난 화소(640 × 480) · 보이는 몫, 바라는 거리에서 벗어나도 되는 폭(m)
const IN_PX: f64 = 90.0;
const SEEN: f64 = 0.7;
const DZ: (f64, f64) = (-0.08, 0.10);
/// 깊이 카메라가 재는 가장 가까운 거리(m). 실물 2026-12-23: 18 cm 에서 가운데 깊이가 9 % 뿐이라 지도가 물체를 보지 못했다
const NEAR: f64 = 0.22;
/// 거리가 이만큼(m) 벗어난 것까지는 받는다: 손목 굽힘 한계 · 처짐. 실물에서 21 cm 도 지도가 보았다
const SLACK: f64 = 0.02;
/// 물체를 둘 세로 자리(화면 반 높이 = 1, 위가 +): 집게 턱이 가운데와 그 아래를 가린다
const HIGH: f64 = 0.4;

/// 물체를 둘 자리(가운데에서 HIGH 까지)에서 벗어난 화소
fn off_px(s: &See) -> f64 {
    240.0 * (s.u * 4.0 / 3.0).hypot(s.v - s.v.clamp(0.0, HIGH + 0.1))
}

/// 답에 싣는 모습: off_px 는 볼 자리에서 벗어난 화소
fn view(s: &See) -> Value {
    let mut v = view_json(s);
    v["off_px"] = json!(off_px(s).round());
    v
}

/// 거리가 band 안이면 0, 벗어났으면 벗어난 만큼(m). tight 만큼 안쪽으로 좁힌다
fn off_range(s: &See, tight: f64) -> f64 {
    let d = s.dz + s.want;
    d - d.clamp((s.want + DZ.0).max(NEAR) + tight, (s.want + DZ.1).max(NEAR + 0.08) - tight)
}
/// 볼 때 집게 끝이 책상에서 이만큼 위(m). 뒤의 것은 가렸을 때 더 위에서 내려다보는 후보
const CLEAR: [f64; 4] = [0.09, 0.14, 0.19, 0.24];

/// 본 자리에서 지도가 물체를 다시 보기를 기다리는 한계(s)
const SEE_WAIT: f64 = 12.0;

fn centred(s: &See) -> bool {
    s.inside && off_px(s) < IN_PX && off_range(s, -SLACK) == 0.0
}

fn good(s: &See) -> bool {
    centred(s) && s.vis > SEEN
}

/// 보는 자세 후보 가운데 가리지 않는 것, 그 가운데 가장 조금 움직이는 것
fn aim(robot: &Robot, q: &[f64; 6], t: &Thing, others: &[Thing]) -> Option<[f64; 6]> {
    let far = |x: &[f64; 6]| (0..4).map(|i| (x[i] - q[i]).abs()).fold(0.0, f64::max);
    let key = |x: &[f64; 6]| 4.0 * (SEEN + 0.02 - see(robot, x, t, others).vis).max(0.0) + far(x);
    CLEAR.iter().flat_map(|h| poses(robot, q, t, *h)).map(|x| (key(&x), x)).min_by(|a, b| a.0.total_cmp(&b.0)).map(|x| x.1)
}

/// 손목 돌림 · 집게는 q 그대로, 물체 t 가 화면 가운데 · 바라는 거리에 오고 집게 끝이 책상에서 clear 위인 자세들.
/// 남는 자유도는 가장 조금 움직이는 데 쓴다(감쇠 최소제곱)
fn poses(robot: &Robot, q: &[f64; 6], t: &Thing, clear: f64) -> Vec<[f64; 6]> {
    // [화면 가로 · 세로, 거리, 낮은 집게, 움직인 양 × 4]
    let cost = |x: &[f64; 6]| -> [f64; 8] {
        let s = see(robot, x, t, &[]);
        let low = (kin::DESK_Z + clear - robot.tcp(x).p[2]).max(0.0);
        let m = |i: usize| 0.1 * (x[i] - q[i]);
        // 거리는 잘 보이는 폭 안이면 된다: 꼭 맞추려고 팔을 크게 움직이지 않는다
        let far = off_range(&s, 0.02);
        [s.u * 2.0, (s.v - HIGH) * 1.5, far * 12.0, low * 20.0, m(0), m(1), m(2), m(3)]
    };
    let sq = |c: &[f64; 8]| c.iter().map(|v| v * v).sum::<f64>();
    let mut out = vec![];
    // 시작: 지금 자세와 물체 쪽으로 돌린 훑기 자세(팔 틀에서 물체 방향으로 회전 관절만 맞춤)
    let hover = model_q(robot, &HOVER);
    for from in [*q, [q[0], hover[1], hover[2], hover[3], q[4], q[5]]] {
        let mut x = from;
        let a = |x: &[f64; 6]| { let p = robot.tcp(x).p; p[1].atan2(p[0]) };
        let turn = t.p[1].atan2(t.p[0]) - a(&x);
        let eps = 1e-3;
        let mut y = x;
        y[0] += eps;
        x[0] += turn / ((a(&y) - a(&x)) / eps);
        let (mut c, mut lam) = (cost(&x), 1e-3);
        for _ in 0..60 {
            let j: Vec<[f64; 8]> = (0..4).map(|i| { let mut y = x; y[i] += eps; let d = cost(&y); std::array::from_fn(|k| (d[k] - c[k]) / eps) }).collect();
            let (mut m, mut b) = ([[0.0; 4]; 4], [0.0; 4]);
            for r in 0..4 {
                b[r] = -(0..8).map(|k| j[r][k] * c[k]).sum::<f64>();
                (0..4).for_each(|s| m[r][s] = (0..8).map(|k| j[r][k] * j[s][k]).sum::<f64>());
                m[r][r] *= 1.0 + lam;
                m[r][r] += 1e-9;
            }
            let Some(d) = solve(m, b) else { break };
            let mut y = x;
            for i in 0..4 {
                let (lo, hi) = robot.limits[i];
                y[i] = (x[i] + d[i].clamp(-0.3, 0.3)).clamp(lo + 0.02, hi - 0.02);
            }
            let e = cost(&y);
            if sq(&e) < sq(&c) {
                let small = sq(&c) - sq(&e) < 1e-9;
                (x, c, lam) = (y, e, (lam * 0.3).max(1e-7));
                if small { break }
            } else if lam > 1e4 {
                break;
            } else {
                lam *= 6.0;
            }
        }
        let s = see(robot, &x, t, &[]);
        if s.inside && off_px(&s) < IN_PX * 0.9 && off_range(&s, -SLACK) == 0.0 {
            out.push(x);
        }
    }
    out
}

/// 틱 자세 from 에서 물체 o 를 보러 갈 틱 자세(손목 돌림 · 집게는 from 그대로)
pub(crate) fn from_here(robot: &Robot, from: &[f64; 6], o: &Obj, others: &[Thing]) -> Option<[f64; 6]> {
    aim(robot, &model_q(robot, from), &thing(o), others).map(|q| ticks(robot, &q)).map(|t| std::array::from_fn(|i| if i >= 4 { from[i] } else { t[i] }))
}

/// 4 × 4 가우스 소거(부분 피벗)
fn solve(mut m: [[f64; 4]; 4], mut b: [f64; 4]) -> Option<[f64; 4]> {
    for i in 0..4 {
        let p = (i..4).max_by(|&a, &c| m[a][i].abs().total_cmp(&m[c][i].abs()))?;
        m.swap(i, p);
        b.swap(i, p);
        if m[i][i].abs() < 1e-12 {
            return None;
        }
        for r in i + 1..4 {
            let f = m[r][i] / m[i][i];
            (i..4).for_each(|k| m[r][k] -= f * m[i][k]);
            b[r] -= f * b[i];
        }
    }
    let mut x = [0.0; 4];
    for i in (0..4).rev() {
        x[i] = (b[i] - (i + 1..4).map(|k| m[i][k] * x[k]).sum::<f64>()) / m[i][i];
    }
    Some(x)
}

/// 받침 위에 서 있나: 가운데가 받침의 가로 상자(긴 변 방향으로 돌린 것) 안이고, 밑이 받침 윗면에서 ON_Z 안. 답: (서 있나, 가장자리까지 남은 거리 m, 밑과 윗면의 차 m)
fn stands_on(o: &Obj, base: &Obj) -> (bool, f64, f64) {
    const ON_Z: f64 = 0.015;
    let d = [o.c[0] - base.c[0], o.c[1] - base.c[1]];
    let (s, c) = base.yaw.sin_cos();
    let room = (base.len / 2.0 - (d[0] * c + d[1] * s).abs()).min(base.wid / 2.0 - (d[1] * c - d[0] * s).abs());
    let gap = o.bottom - base.top;
    (room > 0.0 && gap.abs() < ON_Z, room, gap)
}

/// 집게 목표(틱): 가는 동안과 볼 자리에서. 물고 있으면 벌리지 않고 계속 조인다(지금 자리를 목표로 걸면 힘이 0 이 된다)
fn jaws(held: bool, now: f64) -> (f64, f64) {
    if held { (kin::GRIP_TICK0, kin::GRIP_TICK0) } else { (now, GRIP_CLEAR.max(now)) }
}

fn split(objs: &[Obj], id: u64) -> Option<(Thing, Vec<Thing>)> {
    let (mut t, mut others) = (None, vec![]);
    for x in objs.iter().map(thing) {
        if x.id == id { t = Some(x) } else { others.push(x) }
    }
    Some((t?, others))
}

pub fn run(v: &[String], robot_xml: &Path) -> i32 {
    if v.len() < 2 || v.iter().any(|a| a == "--help" || a == "-h") {
        println!("{HELP}");
        return if v.len() < 2 { 2 } else { 0 };
    }
    let r = crate::moveto::check_args(v, &["--on", "--mem", "--arm"], &["--go"]).and_then(|_| job(v, robot_xml)).unwrap_or_else(|e| json!({"ok": false, "why": e}));
    println!("{r}");
    i32::from(r["ok"] != true)
}

pub(crate) fn job(v: &[String], robot_xml: &Path) -> Result<Value, String> {
    let t0 = Instant::now();
    let what: Vec<&str> = v[1..].iter().take_while(|x| !x.starts_with("--")).map(String::as_str).collect();
    let mem = v.iter().position(|a| a == "--mem").and_then(|i| v.get(i + 1)).map_or_else(|| PathBuf::from("data/memory/desk"), PathBuf::from);
    let go = v.iter().any(|a| a == "--go");
    let arm = ArmAddr::from_args(v, REAL_ARM)?;
    let mut robot = kin::load(robot_xml)?;
    robot.apply_calib(&crate::calib::default_path())?;
    let robot = robot.in_model();
    let objs = live(&mem)?;
    let o = crate::moveto::find(&objs, &what)?;
    let (id, was) = (o.id, o.c);
    let base = match v.iter().position(|a| a == "--on") {
        Some(i) => {
            let b = crate::moveto::find(&objs, &[v.get(i + 1).ok_or("--on <object>")?])?;
            Some((b.id, format!("O{} {}", b.id, b.name)))
        }
        None => None,
    };
    let mm = |c: [f64; 2]| json!(c.map(|x| (x * 1e3).round()));
    let mut out = json!({"object": format!("O{} {}", o.id, o.name), "moved": false});
    let (t, others) = split(&objs, id).ok_or("no such object")?;
    let start = arm.state()?;
    let held = crate::rl::in_jaws(&arm)?;
    let q0 = model_q(&robot, &start);
    let s = see(&robot, &q0, &t, &others);
    let mut w: Vec<Way> = vec![];
    if !good(&s) {
        // 낮은 자세면 먼저 든다. 거치는 자세에서도 손목 돌림 · 집게는 그대로
        let low = robot.tcp(&q0).p[2] < kin::DESK_Z + LIFT / 1e3;
        let (keep, stop_at) = jaws(held, start[5]);
        let up = |p: [f64; 6]| -> Way { ("up", std::array::from_fn(|i| if i == 5 { keep } else if i == 4 { start[4] } else { p[i] })) };
// 마지막 둘: 손목을 그대로 두고는 볼 자세가 없거나 길이 막힐 때만(정책이 손목을 많이 돌려 놓고 끝난 뒤) 쉴 때 돌림으로 되돌려 본다
        let mut lifts: Vec<Vec<Way>> = if low { let u = crate::moveto::up_from(&start); vec![vec![up(u)], vec![up(u), up(HOVER)]] } else { vec![vec![], vec![up(HOVER)]] };
        let back = |p: [f64; 6]| -> Way { let mut w = up(p); w.1[4] = UP[4]; w };
        lifts.extend([vec![up(UP), back(HOVER)], vec![back(HOVER)]]);
        let mut check = Check::new(&robot, robot_xml, &objs)?;
        let mut why = json!({"ok": false, "why": format!("no pose has O{id} in the middle of the picture within reach")});
        for l in lifts {
            let mut path = l;
            let from = model_q(&robot, &path.last().map_or(start, |x| x.1));
            let Some(q) = aim(&robot, &from, &t, &others) else { continue };
            // 가려서 덜 보이는데 가 봐야 더 보이지 않으면 그대로 본다
            if centred(&s) && see(&robot, &q, &t, &others).vis < s.vis + 0.1 {
                (w, why) = (vec![], json!({"ok": true}));
                break;
            }
            let mut stop = ticks(&robot, &q);
            stop[5] = stop_at;
            stop[4] = path.last().map_or(start, |x| x.1)[4];
            path.push(("stop", stop));
            let full: Vec<Way> = std::iter::once(("start", start)).chain(path.iter().copied()).collect();
            let r = check.path(&robot, &full, json!({"ok": true}));
            if r["ok"] == true {
                w = path;
                why = r;
                break;
            }
            why = r;
        }
        for k in ["ok", "why", "clearance_mm", "closest"] {
            if !why[k].is_null() { out[k] = why[k].clone() }
        }
        if out["ok"] != true {
            return Ok(out);
        }
        if let Some(x) = w.last() { out["to_ticks"] = json!(x.1) }
    }
    out["ok"] = json!(true);
    if !go {
        out["view"] = view(&w.last().map_or(s, |x| see(&robot, &model_q(&robot, &x.1), &t, &others)));
        return Ok(out);
    }
    let mut now = start;
    if !w.is_empty() {
        now = send_from(&arm, &start, &w, false, None)?;
        out["moved"] = json!(true);
    }
    let here = crate::source::now() - crate::motion::STILL_S;
    out["motion_s"] = json!((t0.elapsed().as_secs_f64() * 100.0).round() / 100.0);
    wait_photos(&mem, 1);
    // 지도가 여기서 찍은 사진으로 물체를 다시 보았나
    let after = loop {
        let l = live(&mem)?;
        if l.iter().all(|o| o.id != id || o.last_seen >= here) || crate::source::now() - here > SEE_WAIT {
            break l;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    };
    out["view"] = view(&see(&robot, &model_q(&robot, &now), &t, &others));
    match after.iter().find(|o| o.id == id) {
        Some(o) => {
            if o.last_seen < here {
                out["ok"] = json!(false);
                out["why"] = json!(format!("O{id} was not seen at its place in {SEE_WAIT} s: it may be gone or hidden"));
            }
            if let Some(b) = &base {
                match after.iter().find(|x| x.id == b.0) {
                    Some(b) => {
                        let (on, room, gap) = stands_on(o, b);
                        let mm = |x: f64| (x * 1e3).round();
                        // 다시 보지 못했으면 놓았다고 믿는 자리일 뿐이다
                        out["on_it"] = json!(on && o.last_seen >= here);
                        out["on"] = json!({"object": format!("O{} {}", b.id, b.name), "to_edge_mm": mm(room), "above_top_mm": mm(gap)});
                    }
                    None => out["on"] = json!({"object": b.1, "why": "no longer on the map"}),
                }
            }
            out["place_mm"] = mm(o.c);
            out["moved_mm"] = json!(((o.c[0] - was[0]).hypot(o.c[1] - was[1]) * 1e3).round());
        }
        None => {
            out["ok"] = json!(false);
            out["why"] = json!(format!("O{id} is no longer on the map: it is not where it was"));
        }
    }
    out["total_s"] = json!((t0.elapsed().as_secs_f64() * 100.0).round() / 100.0);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stands_on_only_when_inside_and_at_the_top() {
        // 30° 돌아간 책 20 × 12 cm, 높이 3 cm
        let book = Obj { id: 1, c: [0.25, 0.0], yaw: 30f64.to_radians(), len: 0.20, wid: 0.12, bottom: 0.0, top: 0.03, ..Default::default() };
        let at = |c: [f64; 2], z: f64| stands_on(&Obj { id: 2, c, bottom: z, top: z + 0.05, len: 0.05, wid: 0.05, ..Default::default() }, &book).0;
        assert!(at([0.25, 0.0], 0.031) && at([0.25 + 0.08 * 0.866, 0.08 * 0.5], 0.028));
        // 짧은 변 쪽으로 나감, 책상에 떨어짐, 떠 있음
        assert!(!at([0.25 - 0.08 * 0.5, 0.08 * 0.866], 0.03) && !at([0.25, 0.0], 0.0) && !at([0.25, 0.0], 0.06));
    }

    /// 든 채 보러 갈 때는 가는 내내 조인다. 부하는 옮기는 동안 0 까지 떨어지므로(실물) 물었는지는 서버의 쥠과 틱으로 본다
    #[test]
    fn looking_does_not_let_go_of_a_held_object() {
        assert_eq!(jaws(true, 1369.0), (kin::GRIP_TICK0, kin::GRIP_TICK0));
        assert_eq!((jaws(false, 1477.0), jaws(false, 2700.0)), ((1477.0, GRIP_CLEAR), (2700.0, 2700.0)));
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let arm = ArmAddr::new(&l.local_addr().unwrap().to_string()).unwrap();
        std::thread::spawn(move || {
            use std::io::{BufRead, Write};
            let mut c = l.accept().unwrap().0;
            std::io::BufReader::new(c.try_clone().unwrap()).read_line(&mut String::new()).unwrap();
            writeln!(c, "{}", json!({"pos": [2047, 1500, 2300, 2900, 2072, 1600], "load": [0, 0, 0, 0, 0, 20], "hold": true})).unwrap();
        });
        assert!(crate::rl::in_jaws(&arm).unwrap());
    }

    /// 책상 여러 곳의 물체를 가운데에 놓되 손목은 돌리지 않고, 이미 보이면 자세를 바꿀 까닭이 없다
    #[test]
    fn aims_without_turning_the_wrist() {
        let robot = kin::load(&kin::robot_xml()).unwrap();
        for roll in [1004.0, 2072.0] {
            let q = model_q(&robot, &[2045.0, 1607.0, 1953.0, 3009.0, roll, 1512.0]);
            for (x, y) in [(0.22, 0.0), (0.25, 0.12), (0.20, -0.10), (0.30, 0.05), (0.18, 0.18)] {
                let t = thing(&Obj { id: 1, c: [x, y], len: 0.08, wid: 0.05, bottom: kin::DESK_Z, top: kin::DESK_Z + 0.03, ..Default::default() });
                let a = aim(&robot, &q, &t, &[]).unwrap_or_else(|| panic!("돌림 {roll} ({x}, {y})"));
                let s = see(&robot, &a, &t, &[]);
                assert!(good(&s), "돌림 {roll} ({x}, {y}): {}", view_json(&s));
                assert_eq!((a[4], a[5]), (q[4], q[5]));
                assert!(robot.tcp(&a).p[2] > kin::DESK_Z + CLEAR[0] - 0.01);
                // 다 온 자세에서 다시 물으면 거의 그대로
                let b = aim(&robot, &a, &t, &[]).unwrap();
                assert!((0..4).all(|i| (a[i] - b[i]).abs() < 0.05), "{a:?} {b:?}");
            }
        }
    }
}
