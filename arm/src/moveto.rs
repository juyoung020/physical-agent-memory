//! `pam-arm move <물체> --to <x mm> <y mm> [--go]`: 지도의 물체 하나를 다른 자리로 옮긴다(에이전트용 한 번 호출).
//!
//! 1. 기억 폴더 view.json 에서 물체를 찾는다: `23` · `O23` · 이름(하나뿐일 때) · `<x> <y>`(그 자리에서 가장 가까운 것).
//! 2. 그 물체(고리 · 상자 · 원기둥)와 둘레 물체로 장면을 만들어 `drive grasps` 로 잡는 자세 후보를 받고, 후보마다
//!    가기 → 내리기 → 닫기 → 들기 → 옮기기 → 놓기 → 물러나기 경유점을 푼다(집게 방향은 잡은 그대로, 회전만 더함).
//! 3. 물리 검사: 되는 계획 가운데 짧은 것부터, 물체 자리를 ±JITTER 옮긴 네 번에서 세 번 넘게 되는 첫 계획을 쓴다.
//! 4. `--go` 면 실물로: 닫은 뒤 집게 부하 · 틈으로 쥠을 확인하고(빈손이면 벌리고 물러남), 옮긴 뒤 새 자리를 내려다보고 쉬는 자세로 간다(토크 끔).
//! 5. 지도에서 그 물체가 새 자리에 있는지 읽어 답에 싣는다.
//!
//! 답은 JSON 한 줄. 안 되면 `ok: false`, `stage`(find · plan · approach · grasp · carry · home), `why`, 다음에 할 일 `next`.
//! `pam-arm rest`: 어느 자세에서든 천천히 쉬는 자세로 가서 토크를 끈다.
use crate::act::Obj;
use crate::real::{Arm, REST, Tcp, model_q, ticks};
use kin::{M3, Robot, V3};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub const USAGE: &str = "pam-arm move <O<id>|name|x y> --to <x mm> <y mm> [--shape ring|box|cyl] [--mem <memory folder>] [--arm host:port] [--go]
pam-arm rest [--arm host:port]";

/// 관절 속도 상한(틱/s): 이보다 빠르면 실물 팔꿈치 · 손목이 못 따라가 충돌 정지가 걸린다
const SPEED: f64 = 170.0;
/// 회전 관절 부하 상한(0–1000): 보통 40–130, 받침대가 돌아간 사고 때 340 넘음
const PAN_LOAD: u64 = 220;
/// 쥠: 닫고 멈춘 집게 부하(held.rs 와 같은 값) 또는 빈손 닫힘보다 벌어진 틱
const HOLD_LOAD: f64 = 150.0;
/// 물체 자리 오차 검사(m): 지도와 실제의 차이(실물 흰 테이프 5 mm)
const JITTER: f64 = 0.007;
/// 들어 올리는 높이 · 놓을 때 띄우는 높이(mm)
const LIFT: f64 = 55.0;
const SET: f64 = 3.0;
/// 놓은 자리 허용(mm)
const PLACE_TOL: f64 = 30.0;
/// 고리(테이프) 벽 두께(m)
const WALL: f64 = 0.009;
/// 지도가 옮긴 물체를 싣기를 기다리는 시간(s). view.json 은 10 초마다 쓴다
const MAP_WAIT: f64 = 14.0;
/// 쉬는 자세 앞 경유점, 책상 위로 든 보기 자세(틱)
const UP: [f64; 6] = [2048.0, 1300.0, 2800.0, 2810.0, 2072.0, 1503.0];
const HOVER: [f64; 6] = [1871.0, 1507.0, 2053.0, 3109.0, 1004.0, 2072.0];

/// 같은 이름의 두 물체 중심이 이보다 가까우면(m) 한 물건
const TWIN: f64 = 0.03;

/// 경유점: (이름, 틱)
type Way = (&'static str, [f64; 6]);

fn fail(stage: &str, why: impl Into<String>, next: &str) -> Value {
    json!({"ok": false, "stage": stage, "why": why.into(), "next": next})
}

/// 물체 찾기: 번호 · 자리 · 이름
fn find<'a>(objs: &'a [Obj], what: &[&str]) -> Result<&'a Obj, String> {
    let list = |v: &mut dyn Iterator<Item = &Obj>| v.map(|o| format!("O{} {} ({:.0}, {:.0})", o.id, o.name, o.c[0] * 1e3, o.c[1] * 1e3)).collect::<Vec<_>>().join(", ");
    if let [x, y] = what {
        let (Ok(x), Ok(y)) = (x.parse::<f64>(), y.parse::<f64>()) else { return Err(format!("not a place in mm: {x} {y}")) };
        let d = |o: &Obj| (o.c[0] * 1e3 - x).hypot(o.c[1] * 1e3 - y);
        return objs.iter().filter(|o| d(o) < 50.0).min_by(|a, b| d(a).total_cmp(&d(b))).ok_or(format!("no object within 50 mm of ({x}, {y}); on the map: {}", list(&mut objs.iter())));
    }
    let w = what.first().ok_or("which object?")?;
    if let Ok(id) = w.trim_start_matches(['O', 'o', '#']).parse::<u64>() {
        return objs.iter().find(|o| o.id == id).ok_or(format!("no O{id}; on the map: {}", list(&mut objs.iter())));
    }
    let hit: Vec<&Obj> = objs.iter().filter(|o| o.name.eq_ignore_ascii_case(w)).collect();
    // 같은 이름이 한자리에 겹친 것은 지도가 한 물건을 둘로 기억한 것: 가장 많이 본 것
    if let Some(m) = hit.iter().max_by_key(|o| o.n_obs) {
        if hit.iter().all(|o| (o.c[0] - m.c[0]).hypot(o.c[1] - m.c[1]) < TWIN) {
            return Ok(m);
        }
    }
    match hit[..] {
        [] => Err(format!("no \"{w}\"; on the map: {}", list(&mut objs.iter()))),
        _ => Err(format!("{} objects named \"{w}\", give one id: {}", hit.len(), list(&mut hit.into_iter()))),
    }
}

/// 이름으로 본 모양: 가운데가 빈 것은 고리
fn shape_of(o: &Obj) -> &'static str {
    let n = o.name.to_lowercase();
    if ["tape", "cup", "mug", "bowl", "ring"].iter().any(|k| n.contains(k)) { "ring" } else { "box" }
}

/// 장면 줄: 물체(at 에 놓인 것) + 둘레 물체. 물체 자신과 겹치는 둘레 상자(밑에 깔린 종이 · 잘못 합쳐진 상자)는 빼고 그 번호를 돌려준다
fn scene(o: &Obj, shape: &str, at: [f64; 2], objs: &[Obj]) -> (String, Vec<String>) {
    let h = (o.top - kin::DESK_Z).max(0.008);
    let r = 0.5 * o.len.max(o.wid);
    let mut s = match shape {
        // 상자는 5–95 % 점: 고리는 벽 가운데 지름에 가깝다
        "ring" => format!("cup {:.4} {:.4} {:.4} {h:.4} {WALL} 230 230 225 0 target\n", at[0], at[1], 0.5 * (o.len + o.wid) + WALL),
        "cyl" => format!("cyl {:.4} {:.4} {:.4} {:.4} {:.4} {h:.4} 230 230 225 0 target\n", at[0], at[1], o.yaw, o.len, o.wid),
        _ => format!("box {:.4} {:.4} {:.4} {:.4} {:.4} {h:.4} 230 230 225 0 target\n", at[0], at[1], o.yaw, o.len, o.wid),
    };
    let mut skipped = vec![];
    for b in objs.iter().filter(|b| b.id != o.id) {
        // 두 자리(지금 · 옮기는 흔들림) 원과 상자의 거리
        let gap = |c: [f64; 2]| {
            let (d, (sn, cs)) = ([c[0] - b.c[0], c[1] - b.c[1]], b.yaw.sin_cos());
            let (u, v) = (d[0] * cs + d[1] * sn, -d[0] * sn + d[1] * cs);
            (u.abs() - 0.5 * b.len).max(0.0).hypot((v.abs() - 0.5 * b.wid).max(0.0)) - r
        };
        if gap([o.c[0], o.c[1]]) < JITTER + 0.002 || gap(at) < 0.002 {
            skipped.push(format!("O{} {}", b.id, b.name));
            continue;
        }
        s += &format!("box {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} 128 128 128 0 other{}\n", b.c[0], b.c[1], b.yaw, b.len.max(0.005), b.wid.max(0.005), (b.top - kin::DESK_Z).max(0.005), b.id);
    }
    (s, skipped)
}

/// `pam-arm drive` 한 번(따로 띄워 여럿을 동시에): 답 JSON
fn drive(dir: &Path, tag: &str, robot: &Robot, start: &[f64; 6], scene: &str, cmd: &Value) -> Value {
    let (sp, cp) = (dir.join(format!("{tag}.txt")), dir.join(format!("{tag}.json")));
    let q = model_q(robot, start).map(|x| format!("{x:.6}")).join(" ");
    let wrote = std::fs::write(&sp, format!("q {q}\n{scene}")).and_then(|_| std::fs::write(&cp, cmd.to_string()));
    let bad = |e: String| json!({"ok": false, "verdict": e});
    if let Err(e) = wrote {
        return bad(e.to_string());
    }
    let exe = match std::env::current_exe() {
        Ok(e) => e,
        Err(e) => return bad(e.to_string()),
    };
    match std::process::Command::new(exe).arg("drive").arg(&sp).arg("--run").arg(&cp).output() {
        Ok(o) => {
            let s = String::from_utf8_lossy(&o.stdout);
            s.lines().last().and_then(|l| serde_json::from_str(l).ok()).unwrap_or_else(|| bad(String::from_utf8_lossy(&o.stderr).lines().last().unwrap_or("").to_string()))
        }
        Err(e) => bad(e.to_string()),
    }
}

/// 집게 끝이 자리 p, 방향 r 이 되는 팔 관절(감쇠 최소제곱, 방향은 KEEP m/rad 만큼 약하게): (틱, 자리 오차 m)
fn ik(robot: &Robot, p: V3, r: &M3, from: &[f64; 6]) -> ([f64; 6], f64) {
    const KEEP: f64 = 0.015;
    let err = |q: &[f64; 6]| -> [f64; 12] {
        let t = robot.tcp(q);
        std::array::from_fn(|i| if i < 3 { t.p[i] - p[i] } else { KEEP * (t.r[(i - 3) / 3][(i - 3) % 3] - r[(i - 3) / 3][(i - 3) % 3]) })
    };
    let cost = |e: &[f64; 12]| e.iter().map(|x| x * x).sum::<f64>();
    let start = model_q(robot, from);
    let mut best = (start, f64::MAX);
    for seed in [start, model_q(robot, &[from[0], 1700.0, 2300.0, 2700.0, from[4], from[5]]), model_q(robot, &[from[0], 1500.0, 2600.0, 2600.0, from[4], from[5]])] {
        let (mut q, mut lam) = (seed, 1e-4);
        let mut e = err(&q);
        for _ in 0..80 {
            let mut a = [[0.0; 6]; 5];
            let mut j = [[0.0; 5]; 12];
            for k in 0..5 {
                let mut q2 = q;
                q2[k] += 1e-5;
                let e2 = err(&q2);
                for i in 0..12 {
                    j[i][k] = (e2[i] - e[i]) / 1e-5;
                }
            }
            for x in 0..5 {
                for y in 0..5 {
                    a[x][y] = (0..12).map(|i| j[i][x] * j[i][y]).sum::<f64>() + if x == y { lam } else { 0.0 };
                }
                a[x][5] = -(0..12).map(|i| j[i][x] * e[i]).sum::<f64>();
            }
            let d = solve(a);
            let mut q2 = q;
            for k in 0..5 {
                q2[k] = (q[k] + d[k].clamp(-0.2, 0.2)).clamp(robot.limits[k].0, robot.limits[k].1);
            }
            let e2 = err(&q2);
            if cost(&e2) < cost(&e) {
                let small = cost(&e) - cost(&e2) < 1e-14;
                (q, e, lam) = (q2, e2, (lam * 0.3).max(1e-9));
                if small {
                    break;
                }
            } else {
                lam *= 10.0;
                if lam > 1e3 {
                    break;
                }
            }
        }
        if cost(&e) < best.1 {
            best = (q, cost(&e));
        }
    }
    let mut t = ticks(robot, &best.0);
    t[5] = from[5];
    (t, kin::norm(kin::sub(robot.tcp(&best.0).p, p)))
}

/// 5 × 5 대칭 양의 정부호 연립방정식(가우스 소거)
fn solve(mut a: [[f64; 6]; 5]) -> [f64; 5] {
    for i in 0..5 {
        let p = (i..5).max_by(|x, y| a[*x][i].abs().total_cmp(&a[*y][i].abs())).unwrap();
        a.swap(i, p);
        for r in 0..5 {
            if r != i {
                let f = a[r][i] / a[i][i];
                for c in i..6 {
                    a[r][c] -= f * a[i][c];
                }
            }
        }
    }
    std::array::from_fn(|i| a[i][5] / a[i][i])
}

/// 잡는 후보 하나와 놓을 때 회전(도) → 경유점. IK 가 5 mm 넘게 어긋나면 None
fn ways(robot: &Robot, cand: &Value, from: [f64; 2], to: [f64; 2], turn: f64) -> Option<Vec<Way>> {
    let q = |v: &Value| -> Option<[f64; 6]> {
        let a = v.as_array().filter(|a| a.len() == 6)?;
        Some(ticks(robot, &std::array::from_fn(|i| a[i].as_f64().unwrap_or(0.0).to_radians())))
    };
    let (pre, g0) = (q(&cand["pre"]["q_deg"])?, q(&cand["q_deg"])?);
    let shut = ticks(robot, &[0.0, 0.0, 0.0, 0.0, 0.0, cand["grip_close_deg"].as_f64()?.to_radians()])[5];
    let open = g0[5];
    let base = robot.tcp(&model_q(robot, &g0));
    let up = |p: V3, h: f64| [p[0], p[1], p[2] + h / 1e3];
    let (s, c) = turn.to_radians().sin_cos();
    let rz: M3 = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]];
    let r2 = kin::mm(&rz, &base.r);
    let rel = kin::mv(&rz, [base.p[0] - from[0], base.p[1] - from[1], 0.0]);
    let at = [to[0] + rel[0], to[1] + rel[1], base.p[2]];
    // 턱이 책상을 긁지 않게 2 mm 위에서 닫는다
    let (down, e0) = ik(robot, up(base.p, 2.0), &base.r, &g0);
    let (lift, e1) = ik(robot, up(base.p, 2.0 + LIFT), &base.r, &down);
    let mut near = lift;
    near[0] -= ((to[1].atan2(to[0] - 0.0388) - from[1].atan2(from[0] - 0.0388)).to_degrees() * 4096.0 / 360.0).round();
    let (above, e2) = ik(robot, up(at, 2.0 + LIFT), &r2, &near);
    let (lower, e3) = ik(robot, up(at, 2.0 + SET), &r2, &above);
    let (back, e4) = ik(robot, up(at, 2.0 + LIFT + 5.0), &r2, &lower);
    if [e0, e1, e2, e3, e4].iter().any(|e| *e > 0.005) {
        return None;
    }
    let g = |q: [f64; 6], x: f64| [q[0], q[1], q[2], q[3], q[4], x];
    Some(vec![("pre", g(pre, open)), ("down", g(down, open)), ("close", g(down, shut)), ("hold", g(down, shut)), ("lift", g(lift, shut)), ("above", g(above, shut)), ("lower", g(lower, shut)), ("open", g(lower, open)), ("back", g(back, open))])
}

/// 경유점마다 시각(s): 가장 많이 도는 관절이 SPEED 를 넘지 않게
fn timed(from: &[f64; 6], w: &[Way]) -> Vec<(f64, [f64; 6])> {
    let (mut t, mut p) = (0.0, *from);
    w.iter()
        .map(|(n, q)| {
            let far = (0..5).map(|k| (q[k] - p[k]).abs()).fold(0.0, f64::max);
            t += match *n {
                "hold" => 0.8,
                "close" | "open" => 2.0,
                "down" | "lower" => (far / SPEED).max(3.0),
                "look" => (far / SPEED).max(3.0),
                _ => (far / SPEED).max(1.5),
            };
            p = *q;
            (t, *q)
        })
        .collect()
}

/// 경유점을 물리로: 답의 ok · verdict
fn check(dir: &Path, tag: &str, robot: &Robot, start: &[f64; 6], w: &[Way], scene: &str, goal: Option<Value>) -> Value {
    let keys: Vec<Value> = timed(start, w).iter().zip(w).map(|((t, q), (n, _))| json!({"label": n, "t": t, "q": model_q(robot, q).map(f64::to_degrees)})).collect();
    let mut c = json!({"cmd": "run", "from": "reset", "level": 2, "keys": keys});
    if let Some(g) = goal {
        c["goal"] = g;
    }
    drive(dir, tag, robot, start, scene, &c)
}

/// 여러 일을 n 개씩 동시에
fn many<T: Sync, R: Send>(v: &[T], n: usize, f: impl Fn(usize, &T) -> R + Sync) -> Vec<R> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out = std::sync::Mutex::new(Vec::with_capacity(v.len()));
    std::thread::scope(|s| {
        for _ in 0..n.min(v.len()) {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(x) = v.get(i) else { break };
                    let r = f(i, x);
                    out.lock().unwrap().push((i, r));
                }
            });
        }
    });
    let mut o = out.into_inner().unwrap();
    o.sort_by_key(|x| x.0);
    o.into_iter().map(|x| x.1).collect()
}

/// 앞에서부터 n 개: 같은 열쇠(집기)는 한 번씩 돌아가며 고른다(짧은 것 하나가 놓는 방향만 바꿔 자리를 다 차지하지 않게)
fn varied<T, K: std::hash::Hash + Eq>(v: Vec<T>, key: impl Fn(&T) -> K, n: usize) -> Vec<T> {
    let mut seen = std::collections::HashMap::new();
    let mut v: Vec<(usize, T)> = v
        .into_iter()
        .map(|x| {
            let c = seen.entry(key(&x)).or_insert(0usize);
            *c += 1;
            (*c, x)
        })
        .collect();
    v.sort_by_key(|x| x.0);
    v.into_iter().take(n).map(|x| x.1).collect()
}

/// 실물로 한 구간. 서보가 서거나 회전 관절 부하가 넘으면 Err
fn send(arm: &mut Tcp, w: &[Way], off: bool) -> Result<[f64; 6], String> {
    let s = arm.state()?;
    let keys: Vec<Value> = timed(&s, w).iter().map(|(t, q)| json!([t, q])).collect();
    let v = arm.request(&json!({"keys": keys, "torque_off_end": off}))?;
    if v["ok"] != true {
        return Err(format!("the servo server stopped the arm: {}", v["why"]));
    }
    let top = v["trace"].as_str().and_then(|p| std::fs::read_to_string(p).ok()).map_or(0, |t| t.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()).filter_map(|r| r["load"][0].as_u64()).max().unwrap_or(0));
    if top > PAN_LOAD {
        return Err(format!("the pan joint load reached {top} (limit {PAN_LOAD}): the arm pushed something or the cable is taut"));
    }
    arm.state()
}

fn home_ways() -> Vec<Way> {
    vec![("hover", HOVER), ("up", UP), ("rest", { let mut r = REST; r[5] = UP[5]; r })]
}

/// 옮긴 물체로 볼 것: 새 자리 NEAR 안의 같은 번호, 없으면 같은 이름(지도가 한 물건을 둘로 기억하다 하나로 합치면 다른 번호가 남는다)
fn arrived<'a>(objs: &'a [Obj], id: u64, name: &str, to: [f64; 2]) -> Option<&'a Obj> {
    const NEAR: f64 = 0.045;
    let d = |o: &Obj| (o.c[0] - to[0]).hypot(o.c[1] - to[1]);
    objs.iter().filter(|o| d(o) < NEAR && (o.id == id || o.name == name)).min_by(|a, b| (a.id != id).cmp(&(b.id != id)).then(d(a).total_cmp(&d(b))))
}

/// 옮긴 뒤 지도: 새 자리의 그 물체, 옛 자리에 남은 같은 이름
fn on_map(mem: &Path, o: &Obj, to: [f64; 2]) -> Value {
    let t0 = Instant::now();
    loop {
        let objs = live(mem).unwrap_or_default();
        let now = arrived(&objs, o.id, &o.name, to);
        if now.is_some() || t0.elapsed().as_secs_f64() > MAP_WAIT {
            let mm = |c: [f64; 2]| c.map(|x| (x * 1e3).round());
            let left: Vec<String> = objs.iter().filter(|b| (b.id == o.id || b.name == o.name) && (b.c[0] - o.c[0]).hypot(b.c[1] - o.c[1]) < TWIN).map(|b| format!("O{} {}", b.id, b.name)).collect();
            return json!({"seen_at_goal": now.is_some(), "object": now.map(|b| format!("O{} {}", b.id, b.name)), "place_mm": now.map(|b| mm(b.c)), "off_goal_mm": now.map(|b| ((b.c[0] - to[0]).hypot(b.c[1] - to[1]) * 1e3).round()), "left_at_old_place": left});
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}

/// 지도의 살아 있는 물체
fn live(mem: &Path) -> Result<Vec<Obj>, String> {
    let (objs, _) = crate::act::source(mem, kin::DESK_Z)?;
    Ok(objs.into_iter().filter(|o| !matches!(o.state.as_str(), "gone" | "carried" | "held")).collect())
}

fn job(v: &[String], robot_xml: &Path, dir: &Path) -> Result<Value, Value> {
    let t0 = Instant::now();
    let opt = |k: &str| v.iter().position(|a| a == k).map(|i| i + 1);
    let usage = |e: String| fail("find", e, USAGE);
    let num = |i: usize| v.get(i).and_then(|x| x.parse::<f64>().ok()).map(|x| x / 1e3);
    let to = opt("--to").and_then(|i| Some([num(i)?, num(i + 1)?])).ok_or_else(|| usage("--to <x mm> <y mm> is missing".into()))?;
    let what: Vec<&str> = v[1..].iter().take_while(|a| !a.starts_with("--")).map(String::as_str).collect();
    let mem = opt("--mem").and_then(|i| v.get(i)).map_or_else(|| PathBuf::from("data/memory/desk"), PathBuf::from);
    let objs = live(&mem).map_err(|e| fail("find", e, "start the live map (pam-arm live) or give --mem <folder>"))?;
    let o = find(&objs, &what).map_err(usage)?;
    let from = [o.c[0], o.c[1]];
    let shape = opt("--shape").and_then(|i| v.get(i)).map_or_else(|| shape_of(o), String::as_str);
    if !["ring", "box", "cyl"].contains(&shape) {
        return Err(usage(format!("--shape {shape}: ring, box or cyl")));
    }
    let a = crate::source::ArmAddr::from_args(v, crate::source::REAL_ARM).map_err(usage)?;
    let state_addr = a.state.clone();
    let mut arm = Tcp { state: a.state, motion: a.motion, camera: a.camera };
    let mut robot = kin::load(robot_xml).map_err(usage)?;
    robot.apply_calib(&crate::calib::default_path()).map_err(usage)?;
    let start = arm.state().map_err(|e| fail("find", e, "start the servo server: pam-arm servo <port>"))?;

    // 후보: 기울기 둘을 동시에
    let (sc, skipped) = scene(o, shape, from, &objs);
    let tilts = [35.0, 15.0];
    let got = many(&tilts, 2, |i, t| drive(dir, &format!("grasps{i}"), &robot, &HOVER, &sc, &json!({"cmd": "grasps", "id": 0, "n": 40, "tilt_deg": t})));
    let cands: Vec<Value> = got.iter().flat_map(|g| g["candidates"].as_array().into_iter().flatten().filter(|c| c["pre"]["q_deg"].is_array() && c["q_deg"].is_array()).cloned()).collect();
    let mut plans: Vec<(f64, Value, Vec<Way>)> = vec![];
    for c in &cands {
        for turn in [0.0, 30.0, -30.0] {
            if let Some(w) = ways(&robot, c, from, to, turn) {
                let t = timed(&HOVER, &w).last().unwrap().0;
                plans.push((t + turn.abs() / 30.0, json!({"id": c["id"], "kind": c["kind"], "tilt_deg": c["tilt_deg"], "turn_deg": turn}), w));
            }
        }
    }
    if plans.is_empty() {
        return Err(fail("plan", format!("no grasp reaches both places ({} candidates): O{} is {:.0} × {:.0} mm, {:.0} mm from the arm", cands.len(), o.id, o.len * 1e3, o.wid * 1e3, (from[0] - 0.0388).hypot(from[1]) * 1e3), "another --to, or --shape ring|box|cyl if the shape was guessed wrong"));
    }
    plans.sort_by(|a, b| a.0.total_cmp(&b.0));
    let plans = varied(plans, |p| (p.1["tilt_deg"].to_string(), p.1["id"].to_string()), 12);
    let goal = json!({"target": 0, "lift_mm": 40, "place_mm": [to[0] * 1e3, to[1] * 1e3], "place_tol_mm": PLACE_TOL});
    // 시작 자세에서 책상 위 자세를 거쳐 잡으러 가는 길까지 같이 본다
    let full = |w: &[Way]| -> Vec<Way> {
        let mut p = if (0..5).all(|k| (start[k] - REST[k]).abs() < 60.0) { vec![("up", UP), ("hover", HOVER)] } else { vec![("hover", HOVER)] };
        // 가는 동안 집게는 잡을 때의 벌림 그대로(도중에 조금이라도 닫으면 집게 실행기와 물리가 집기로 본다)
        p.iter_mut().for_each(|x| x.1[5] = w[0].1[5]);
        p.extend_from_slice(w);
        p
    };
    let first = many(&plans, 6, |i, p| check(dir, &format!("plan{i}"), &robot, &start, &full(&p.2), &sc, Some(goal.clone())));
    let mut why = String::new();
    let mut chosen = None;
    for (i, r) in first.iter().enumerate() {
        if r["ok"] != true {
            if why.is_empty() {
                why = r["verdict"].as_str().unwrap_or("").to_string();
            }
            continue;
        }
        let shake = [[JITTER, 0.0], [-JITTER, 0.0], [0.0, JITTER], [0.0, -JITTER]];
        let ok = many(&shake, 4, |k, d| check(dir, &format!("shake{i}_{k}"), &robot, &HOVER, &plans[i].2, &scene(o, shape, [from[0] + d[0], from[1] + d[1]], &objs).0, Some(goal.clone()))["ok"] == true);
        let n = ok.iter().filter(|x| **x).count();
        if n >= 3 {
            chosen = Some((i, n));
            break;
        }
        why = format!("works at the mapped place but only {n} of 4 times with the object {:.0} mm off", JITTER * 1e3);
    }
    let Some((i, n)) = chosen else {
        return Err(fail("plan", format!("none of {} plans passed the physics: {why}", plans.len()), "another --to, or look at the object again so that its place on the map is better"));
    };
    let (_, grasp, w) = &plans[i];
    // 놓은 뒤 돌아오는 길: 놓인 물체에 닿지 않는가
    let back = w.last().unwrap().1;
    let hv = check(dir, "home", &robot, &back, &home_ways(), &scene(o, shape, to, &objs).0, None);
    if hv["ok"] != true {
        return Err(fail("plan", format!("the way back to rest fails: {}", hv["verdict"]), "another --to"));
    }
    let mut out = json!({"ok": true, "object": format!("O{} {}", o.id, o.name), "shape": shape, "from_mm": from.map(|x| (x * 1e3).round()), "to_mm": to.map(|x| (x * 1e3).round()), "grasp": grasp, "shaken_ok": format!("{n}/4"), "ignored_neighbours": skipped, "plan_s": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0});
    if !v.iter().any(|a| a == "--go") {
        out["note"] = json!("planned only; add --go to move the real arm");
        return Ok(out);
    }

    let held = |arm: &mut Tcp| -> Result<(bool, f64, f64), String> {
        let load = crate::source::StateReader::connect(&state_addr).and_then(|mut r| r.state_load()).map_err(|e| e.to_string())?.1.unwrap_or(0.0);
        let g = arm.state()?[5];
        Ok((load >= HOLD_LOAD || g > kin::GRIP_EMPTY_TICK + kin::GRIP_HELD_MARGIN, g, load))
    };
    let stop = |s: &str, e: String| fail(s, e, "the arm stands where it stopped with torque on; look at the photo, then pam-arm rest");
    let k = |n: &str| w.iter().position(|x| x.0 == n).unwrap();
    let f = full(w);
    send(&mut arm, &f[..f.len() - w.len() + k("down") + 1], false).map_err(|e| stop("approach", e))?;
    send(&mut arm, &w[k("close")..=k("hold")], false).map_err(|e| stop("grasp", e))?;
    let (ok, g0, load) = held(&mut arm).map_err(|e| stop("grasp", e))?;
    if !ok {
        let mut b = vec![("open", w[k("down")].1), ("pre", w[k("pre")].1)];
        b.extend(home_ways());
        send(&mut arm, &b, true).map_err(|e| stop("home", e))?;
        return Err(fail("grasp", format!("the jaws closed on nothing (tick {g0:.0}, load {load:.0}); the arm is back at rest"), "let the camera see the object again (its place on the map may be off), then retry"));
    }
    send(&mut arm, &w[k("lift")..=k("lift")], false).map_err(|e| stop("carry", e))?;
    // 든 뒤 집게가 더 닫혔으면 미끄러져 놓친 것
    let g1 = arm.state().map_err(|e| stop("carry", e))?[5];
    if g1 < g0 - 8.0 {
        return Err(stop("carry", format!("the object slipped while lifting (gripper tick {g0:.0} → {g1:.0})")));
    }
    send(&mut arm, &w[k("above")..], false).map_err(|e| stop("carry", e))?;
    // 새 자리를 내려다보며 머문 뒤 쉬러 감
    let mut b = home_ways();
    b.insert(1, ("look", HOVER));
    send(&mut arm, &b, true).map_err(|e| stop("home", e))?;
    out["held"] = json!({"tick": g0, "load": load});
    out["map"] = on_map(&mem, o, to);
    out["total_s"] = json!((t0.elapsed().as_secs_f64() * 10.0).round() / 10.0);
    Ok(out)
}

pub fn run(v: &[String], robot_xml: PathBuf) -> i32 {
    let dir = PathBuf::from("data/real").join(format!("move_{}", crate::source::now() as u64));
    if let Err(e) = std::fs::create_dir_all(&dir) {
        println!("{}", fail("find", format!("{}: {e}", dir.display()), "run it from the repository folder"));
        return 1;
    }
    let mut r = job(v, &robot_xml, &dir).unwrap_or_else(|e| e);
    r["dir"] = json!(dir);
    let _ = std::fs::write(dir.join("result.json"), r.to_string());
    println!("{r}");
    (r["ok"] != true) as i32
}

/// `pam-arm rest`
pub fn rest(v: &[String]) -> Result<(), String> {
    let a = crate::source::ArmAddr::from_args(v, crate::source::REAL_ARM)?;
    let mut arm = Tcp { state: a.state, motion: a.motion, camera: a.camera };
    let s = arm.state()?;
    // 이미 쉬는 자세 둘레면 위로 돌아가지 않고 바로
    let w = if (0..5).all(|k| (s[k] - REST[k]).abs() < 60.0) { home_ways()[2..].to_vec() } else { home_ways() };
    let p = send(&mut arm, &w, true)?;
    println!("{}", json!({"ok": true, "ticks": p, "torque": "off"}));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn obj(id: u64, name: &str, c: [f64; 2], len: f64, wid: f64) -> Obj {
        Obj { id, name: name.into(), c, yaw: 0.0, len, wid, top: kin::DESK_Z + 0.05, bottom: kin::DESK_Z, state: "seen".into(), ..Default::default() }
    }

    #[test]
    fn finds_by_id_name_and_place() {
        let o = [obj(23, "tape", [0.37, 0.16], 0.08, 0.08), obj(9, "paper", [0.18, 0.2], 0.1, 0.1), obj(10, "paper", [0.27, 0.2], 0.1, 0.1)];
        assert_eq!(find(&o, &["O23"]).unwrap().id, o[0].id);
        assert_eq!(find(&o, &["Tape"]).unwrap().id, o[0].id);
        assert_eq!(find(&o, &["180", "210"]).unwrap().id, o[1].id);
        // 이름이 둘이면 번호를 달라고 하며 후보를 보여 준다
        let e = find(&o, &["paper"]).err().unwrap();
        assert!(e.contains("O9") && e.contains("O10"), "{e}");
        let twin = [o[0].clone(), Obj { n_obs: 9, ..obj(29, "tape", [0.375, 0.16], 0.08, 0.08) }];
        assert_eq!(find(&twin, &["tape"]).unwrap().id, 29);
        assert!(find(&o, &["cup"]).err().unwrap().contains("O23 tape"));
    }

    #[test]
    fn scene_drops_what_lies_under_the_target() {
        let o = [obj(1, "tape", [0.37, 0.16], 0.08, 0.08), obj(2, "paper", [0.36, 0.13], 0.1, 0.1), obj(3, "book", [0.15, 0.2], 0.1, 0.1)];
        let (s, skip) = scene(&o[0], shape_of(&o[0]), o[0].c, &o);
        assert_eq!(skip, ["O2 paper"]);
        assert!(s.starts_with("cup 0.3700 0.1600 0.0890") && s.contains("other3") && !s.contains("other2"), "{s}");
    }

    #[test]
    fn arrived_takes_the_same_name_when_the_id_was_merged() {
        let o = [obj(29, "tape", [0.373, 0.163], 0.08, 0.08), obj(5, "tube", [0.36, 0.16], 0.08, 0.08)];
        assert_eq!(arrived(&o, 23, "tape", [0.364, 0.160]).unwrap().id, 29);
        assert!(arrived(&o, 23, "tape", [0.24, 0.063]).is_none());
        assert!(arrived(&o[1..], 23, "tape", [0.364, 0.160]).is_none());
    }

    #[test]
    fn plans_try_different_grasps_first() {
        let v = varied(vec!["a1", "a2", "a3", "b1", "c1", "b2"], |x| x.as_bytes()[0], 4);
        assert_eq!(v, ["a1", "b1", "c1", "a2"]);
    }

    #[test]
    fn ik_returns_the_asked_place() {
        let Ok(robot) = kin::load(&kin::robot_xml()) else { return };
        let q = [1655.0, 2300.0, 1800.0, 2750.0, 1115.0, 1855.0];
        let t = robot.tcp(&model_q(&robot, &q));
        let (p, e) = ik(&robot, [t.p[0], t.p[1], t.p[2] + 0.02], &t.r, &q);
        assert!(e < 0.002, "{e}");
        assert!((robot.tcp(&model_q(&robot, &p)).p[2] - t.p[2] - 0.02).abs() < 0.002);
    }

    #[test]
    fn times_keep_the_joint_speed() {
        let w: Vec<Way> = vec![("pre", [2387.0, 1300.0, 2800.0, 2810.0, 2072.0, 1503.0]), ("close", [2387.0, 1300.0, 2800.0, 2810.0, 2072.0, 1333.0])];
        let t = timed(&[2047.0, 1300.0, 2800.0, 2810.0, 2072.0, 1503.0], &w);
        assert!((t[0].0 - 2.0).abs() < 1e-9 && (t[1].0 - 4.0).abs() < 1e-9);
    }
}
