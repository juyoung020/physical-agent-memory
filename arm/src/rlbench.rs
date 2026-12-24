//! `pam-arm rl bench <장면.txt> … [--weights <파일>] … [--near <n>] [--place] [--secs s] [--out <jsonl>]`: 집기(`--place` 면 이어서 둘째 물체 위에 놓기까지) 정책과 거절 · 정지 규칙이 맞는지 잰다.
//!
//! 정책(rlpick.rs) · 서보 서버의 동작 코드(motion.rs) · 쌍둥이의 물리(twin.rs `--slow`)를 가상 시계로 한 칸씩 맞물려, 기다리지 않고 여러 장면을 한꺼번에 돌린다.
//! `--choose`: 정책 대신 `seq` 가 고르는 방법을 잰다([`crate::choose::bench`]).
//! 규칙은 하나도 막지 않고 "막았을 것"이라고 적기만 한다. 끝까지 해 본 뒤 물체가 정말 들려 있는지와 견주어, 규칙마다 막은 판 가운데 실제로는 들린 판을 센다.
use crate::rl::{Check, Policy, Step};
use crate::source::{model_q, ticks};
use crate::{motion, phys, sim, twin};
use serde_json::{Value, json};
use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};

/// 정책의 한 칸(s)
const DT: f64 = 0.02;
/// 든 뒤 이만큼(s) 더 들고 있어 보고, 이만큼(m) 넘게 떠 있으면 든 것이다
const KEEP: f64 = 1.0;
const UP: f64 = 0.025;
/// 다른 물체가 이만큼(m) 넘게 움직였으면 친 것이다
const HIT: f64 = 0.01;
/// `--near`: 지도와 실제 자리의 차이(m, rad)
const OFF: f64 = 0.005;
const TURN: f64 = 0.09;

/// 모든 장면이 함께 쓰는 것
struct Common<'a> {
    nets: &'a [(String, Vec<u8>)],
    place: Option<&'a [u8]>,
    robot_xml: &'a Path,
    robot: kin::Robot,
    /// 관절 영점 보정(rad)
    off: [f64; 6],
    vol: kin::ArmVolume,
    secs: f64,
}
impl Common<'_> {
    fn new<'a>(nets: &'a [(String, Vec<u8>)], place: Option<&'a [u8]>, robot_xml: &'a Path, secs: f64) -> Result<Common<'a>, String> {
        let mut robot = kin::load(robot_xml)?;
        robot.limits[4] = kin::ROLL;
        robot.apply_calib(&crate::calib::default_path())?;
        let off = robot.joint_offset;
        let robot = robot.in_model();
        let vol = robot.arm_volume(&robot_xml.parent().unwrap_or(Path::new(".")).join("assets"), -0.012, &["base"])?;
        Ok(Common { nets, place, robot_xml, robot, off, vol, secs })
    }
}

/// 장면 하나에서 판마다 같은 것: 물리 모델(물체가 자리 잡은 상태까지)과 정책마다 켜기 전 규칙의 답
struct Stage {
    name: Option<String>,
    sc: sim::Scene,
    model: Result<phys::Model, String>,
    ready: Vec<Result<Ready, String>>,
}

/// 켜기 전 규칙을 다 거친 정책 하나
#[derive(Clone)]
struct Ready {
    p: crate::rlpick::Pick,
    /// 정책을 켜기 전에 가는 길
    ways: Vec<crate::moveto::Way>,
    told: Vec<String>,
    /// 놓을 물체(장면 번호)
    onto: Option<usize>,
}

/// 까닭에서 자리 · 이름을 뺀 규칙 이름
fn rule(why: &str) -> String {
    let mut out: Vec<&str> = vec![];
    let w = why.split(" mm").next().unwrap_or(why).split(" (").next().unwrap_or(why).split(':').next().unwrap_or(why);
    // "<팔 부분> would hit <물체> on <구간>"
    if let Some((part, rest)) = w.split_once(" would hit ") {
        let seg = rest.rsplit(" on ").next().unwrap_or("");
        return format!("plan: {part} would hit {} on {seg}", if rest.starts_with("O0 ") { "the target" } else if rest.starts_with('O') { "another object" } else { "the desk" });
    }
    out.extend(w.split_whitespace().filter(|x| !x.contains(|c: char| c.is_ascii_digit())));
    out.join(" ")
}

fn stage(c: &Common, scene: &Path) -> Result<Stage, String> {
    let objs = crate::rl::map(scene)?;
    let ready: Vec<_> = c.nets.iter().map(|n| ready(c, &n.1, &objs)).collect();
    let sc = sim::load_scene(scene)?;
    // 물체가 자리 잡은 상태는 모델에 남는다: 판마다 다시 재지 않게 여기서 한 번
    let model = if ready.iter().any(Result::is_ok) {
        phys::Model::new(c.robot_xml, &sc).and_then(|m| phys::PhysScene::new(&m, &kin::model_from_ticks(&c.off, &crate::source::REST)).map(drop).map(|_| m))
    } else {
        Err(String::new())
    };
    Ok(Stage { name: scene.file_stem().map(|s| s.to_string_lossy().into_owned()), sc, model, ready })
}

fn ready(c: &Common, net: &[u8], objs: &[crate::act::Obj]) -> Result<Ready, String> {
    let id = objs.first().ok_or("no object in the scene")?.id;
    let mut told: Vec<String> = vec![];
    let mut p = crate::rlpick::Pick::new(net, c.robot.clone(), c.vol.clone(), objs, id)?;

    // 놓기: 장면의 둘째 물체 위에
    let onto = match c.place {
        Some(net) => {
            let on = objs.get(1).ok_or("--place needs a second object to put it on")?.id;
            p.then_place(net, objs, id, on)?;
            Some(1)
        }
        None => None,
    };

    // 켜기 전 규칙: `rl on` 과 같은 두 길을 미리 돌려 보고 길을 검사한다
    let mut check = Check::new(p.robot(), c.robot_xml, objs)?;
    check.target(id);
    let start = crate::source::REST;
    let home = ("home", ticks(p.robot(), &crate::rlpick::HOME));
    let from = model_q(p.robot(), &home.1);
    let (r, path) = crate::rl::rehearse(&mut p, from, c.secs);
    if r["ok"] != true {
        told.push(format!("rehearsal: {}", rule(r["why"].as_str().unwrap_or(""))));
    }
    let mut tries = crate::rl::climbs_clear(&mut check, p.robot(), &start);
    tries.iter_mut().for_each(|w| w.push(home));
    let mut ways = tries[0].clone();
    let mut no = None;
    for w in tries {
        let mut full = vec![("start", start)];
        full.extend(&w);
        full.extend(path.iter().step_by(4).chain(path.last()).map(|q| (crate::rl::POLICY, *q)));
        let c = check.path(p.robot(), &full, json!({"ok": true}));
        if c["ok"] == true {
            (ways, no) = (w, None);
            break;
        }
        no.get_or_insert(rule(c["why"].as_str().unwrap_or("")));
    }
    told.extend(no);
    Ok(Ready { p, ways, told, onto })
}

/// 한 판: 물리의 팔이 쉬는 자세에서 집기 시작 자세로, 이어서 정책
fn one(c: &Common, st: &Stage, weights: usize, near: usize) -> Result<Value, String> {
    let Ready { mut p, ways, mut told, onto } = st.ready[weights].clone()?;
    let (sc, secs, off) = (&st.sc, c.secs, c.off);
    let model = st.model.as_ref().map_err(Clone::clone)?;
    let q0 = kin::model_from_ticks(&off, &crate::source::REST);
    let a = near as f64 * 2.4;
    let shift = (near > 0).then(|| (0, [OFF * a.cos(), OFF * a.sin()], TURN * (a * 1.7).sin()));
    let mut ps = phys::PhysScene::placed(model, &q0, shift)?;
    let (bus, io) = twin::TwinBus::new(ps.arm(), off);
    let arm = motion::Arm::new(bus, motion::open_log(if cfg!(windows) { "NUL" } else { "/dev/null" })?);
    let mut phy = twin::Stepper::new(true);
    let mut k = 0u64;
    let mut tick = |ps: &mut phys::PhysScene| {
        k += 1;
        phy.to(k * (DT * phys::STEPS_PER_S as f64) as u64, ps, &io, |_| {});
        motion::CLOCK.set(Some(k as f64 * DT));
    };
    motion::CLOCK.set(Some(0.0));
    let (p0, _) = arm.read().ok_or("no joints")?;
    motion::Bus::enable(&mut *arm.bus(), &p0);
    let from = p0.map(f64::from);
    let keys = crate::moveto::timed(&from, &ways);
    let end = keys.last().map_or(0.0, |x| x.0) + motion::TAIL + 0.2;
    for i in 0..(end / DT) as usize {
        arm.set_goal(&motion::goal_at(&from, &keys, i as f64 * DT));
        tick(&mut ps);
        arm.read();
    }
    let n = sc.objs.len();
    let before = ps.moved(0);
    let beside = (1..n).map(|i| ps.moved(i)).fold(0.0, f64::max);
    let (p1, _) = arm.read().ok_or("no joints")?;
    let mut q_prev = model_q(p.robot(), &p1.map(f64::from));
    p.begin(&q_prev);
    p.told = Some(vec![]);
    let (mut flow, mut watch) = (motion::Flow::new(&p1), arm.watch());
    let mut done = None;
    // 놓기로 넘어간 칸
    let mut placing = None;
    for i in 0..(if onto.is_some() { 2.0 } else { 1.0 } * secs / DT) as usize {
        let (t, _) = arm.read().ok_or("no joints")?;
        let q = model_q(p.robot(), &t.map(f64::from));
        let qd = std::array::from_fn(|a| (q[a] - q_prev[a]) / DT);
        q_prev = q;
        let held = p.holds(&q, arm.holds());
        let goal = match p.step(&q, &qd, held) {
            Step::Go(g) => ticks(p.robot(), &g),
            // 든 채 이어서 놓기 정책으로
            Step::Done if onto.is_some() && placing.is_none() => {
                placing = Some(i);
                p.told = None;
                p.hand(true)?;
                p.begin(&q);
                p.told = Some(vec![]);
                flow.g
            }
            Step::Done => {
                done = Some(i as f64 * DT);
                break;
            }
            Step::Stop(w) => {
                told.push(rule(&w));
                break;
            }
        };
        let cmd = arm.flow_goal(&mut flow, &goal);
        arm.set_goal(&cmd);
        let (t, l) = arm.read().ok_or("no joints")?;
        if let Some(w) = watch.stop(&cmd, t, l) {
            told.push(format!("servo server: {w}"));
        }
        tick(&mut ps);
    }
    if done.is_none() {
        told.push(format!("not lifted within {secs} s"));
    }
    // 스트림이 끝나면 서버는 마지막으로 건 목표에 선다
    let goal = flow.g;
    for _ in 0..(KEEP / DT) as usize {
        arm.read();
        let cmd = arm.flow_goal(&mut flow, &goal);
        arm.set_goal(&cmd);
        tick(&mut ps);
    }
    let (t, _) = arm.read().ok_or("no joints")?;
    if onto.is_none() && done.is_some() && !p.holds(&model_q(p.robot(), &t.map(f64::from)), arm.holds()) {
        told.push("the object slipped out after the lift".into());
    }
    told.extend(p.told.take().into_iter().flatten().map(|w| rule(&w)));
    told.sort();
    told.dedup();
    // 놓은 물체의 가운데가 둘 곳 가운데에서 떨어진 거리
    let at = |k: usize| { let c = sc.objs[k].center; ps.where_is(k, c) };
    let off = onto.map(|k| { let (a, b) = (at(0), at(k)); (a[0] - b[0]).hypot(a[1] - b[1]) });
    let put = off.is_some_and(|d| d < crate::rlpick::PLACE_R) && ps.rise(0) > 0.5 * onto.map_or(0.0, |k| sc.objs[k].extent[2]) && !arm.holds();
    let hit = (1..n).filter(|i| Some(*i) != onto).map(|i| ps.moved(i)).fold(0.0, f64::max);
    let mm = |x: f64| (x * 1e3).round();
    motion::CLOCK.set(None);
    Ok(json!({"scene": st.name, "weights": c.nets[weights].0, "near": near, "lifted": if onto.is_some() { put } else { ps.rise(0) > UP }, "picked": placing.is_some() || onto.is_none() && done.is_some(), "off_mm": off.map(mm), "rise_mm": mm(ps.rise(0)),
        "s": done, "hit_mm": mm(hit), "pushed_before_mm": mm(before), "beside_before_mm": mm(beside), "hit": hit > HIT, "rules": told}))
}

/// 할 일: 차린 장면의 판이 먼저고, 없으면 다음 장면을 차린다(한꺼번에 차려 둔 장면이 스레드 수를 넘지 않는다)
struct Runs {
    /// 아직 차리지 않은 장면
    left: VecDeque<usize>,
    /// 지금 차리는 장면 수
    busy: usize,
    /// (장면, 차린 것, 정책, 자리)
    ready: VecDeque<(usize, Arc<Result<Stage, String>>, usize, usize)>,
}

pub fn run(v: &[String], robot_xml: &Path) -> Result<Value, String> {
    let val = |k: &str| v.iter().enumerate().filter(|(_, a)| *a == k).filter_map(|(i, _)| v.get(i + 1)).collect::<Vec<_>>();
    let num = |k: &str, d: f64| val(k).first().and_then(|s| s.parse::<f64>().ok()).unwrap_or(d);
    let (near, secs) = (num("--near", 0.0) as usize, num("--secs", 6.0).clamp(0.5, 30.0));
    let mut files: Vec<PathBuf> = val("--weights").into_iter().map(PathBuf::from).collect();
    if files.is_empty() {
        files.push(kin::find_data("rl/pick.bin")?);
    }
    let nets = files.iter().map(|f| Ok((f.file_stem().unwrap_or_default().to_string_lossy().into_owned(), std::fs::read(f).map_err(|e| format!("{}: {e}", f.display()))?))).collect::<Result<Vec<_>, String>>()?;
    let place = if v.iter().any(|a| a == "--place") { Some(std::fs::read(kin::find_data("rl/place.bin")?).map_err(|e| e.to_string())?) } else { None };
    let place = place.as_deref();
    let mut scenes: Vec<PathBuf> = v[2..].iter().filter(|a| a.ends_with(".txt")).map(PathBuf::from).collect();
    scenes.sort();
    if scenes.is_empty() {
        return Err("rl bench needs scene files (arm/scenes/*.txt)".into());
    }
    if v.iter().any(|a| a == "--choose") {
        return crate::choose::bench(&scenes, &nets[0].1, robot_xml, near.max(1), val("--out").first().copied());
    }
    let t0 = std::time::Instant::now();
    let c = Common::new(&nets, place, robot_xml, secs)?;
    // 모델 파일은 디스크에 남는다: 여러 스레드가 한꺼번에 만들지 않게 먼저 한 번
    crate::moveto::pp::model_file(robot_xml, Path::new("data/cache"))?;
    let out = Mutex::new(vec![]);
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get()).saturating_sub(2).max(1);
    let (runs, wake) = (Mutex::new(Runs { left: (0..scenes.len()).collect(), busy: 0, ready: VecDeque::new() }), Condvar::new());
    std::thread::scope(|s| {
        for _ in 0..cores.min(scenes.len() * nets.len() * (near + 1)) {
            s.spawn(|| {
                let mut q = runs.lock().unwrap();
                loop {
                    if let Some((k, st, w, n)) = q.ready.pop_front() {
                        drop(q);
                        let r = (*st).as_ref().map_err(Clone::clone).and_then(|st| one(&c, st, w, n));
                        drop(st);
                        out.lock().unwrap().push(((k, w, n), r));
                        q = runs.lock().unwrap();
                    } else if let Some(k) = q.left.pop_front() {
                        q.busy += 1;
                        drop(q);
                        let st = Arc::new(stage(&c, &scenes[k]));
                        q = runs.lock().unwrap();
                        q.busy -= 1;
                        q.ready.extend((0..nets.len()).flat_map(|w| (0..=near).map(move |n| (w, n))).map(|(w, n)| (k, st.clone(), w, n)));
                        wake.notify_all();
                    } else if q.busy > 0 {
                        q = wake.wait(q).unwrap();
                    } else {
                        break;
                    }
                }
            });
        }
    });
    let mut rows = out.into_inner().unwrap();
    rows.sort_by_key(|r| r.0);
    let mut errors: BTreeMap<String, usize> = BTreeMap::new();
    let mut good: Vec<Value> = vec![];
    for (_, r) in rows {
        match r {
            Ok(r) => good.push(r),
            Err(e) => *errors.entry(e).or_default() += 1,
        }
    }
    if let Some(f) = val("--out").first() {
        std::fs::write(f, good.iter().map(|r| format!("{r}\n")).collect::<String>()).map_err(|e| format!("{f}: {e}"))?;
    }
    let per: BTreeMap<&str, Value> = nets.iter().map(|(n, _)| {
        let mine: Vec<&Value> = good.iter().filter(|r| r["weights"] == **n).collect();
        let up = mine.iter().filter(|r| r["lifted"] == true).count();
        let mut rules: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
        for r in &mine {
            for w in r["rules"].as_array().into_iter().flatten().filter_map(Value::as_str) {
                let e = rules.entry(w).or_default();
                (e.0, e.1) = (e.0 + 1, e.1 + usize::from(r["lifted"] == true && r["hit"] != true));
            }
        }
        let rules: BTreeMap<&str, Value> = rules.into_iter().map(|(k, (n, ok))| (k, json!({"said_no": n, "but_lifted": ok}))).collect();
        (n.as_str(), json!({"tried": mine.len(), "picked": mine.iter().filter(|r| r["picked"] == true).count(), "lifted": up, "rules": rules}))
    }).collect();
    let mut r = json!({"ok": errors.is_empty(), "wall_s": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0, "policies": per, "errors": errors});
    // 돌지 못한 판이 있으면 수를 다른 결과와 견줄 수 없다
    if !errors.is_empty() {
        let n: usize = errors.values().sum();
        r["why"] = json!(format!("{n} of {} runs could not start (errors); the counts are only of the others", n + good.len()));
    }
    Ok(r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rules_lose_places_and_names() {
        assert_eq!(rule("moving_jaw_pad would hit O0 ring3.0 on up (1 of 40)"), "plan: moving_jaw_pad would hit the target on up");
        assert_eq!(rule("fixed_jaw_pad would hit desk on policy (4 of 9)"), "plan: fixed_jaw_pad would hit the desk on policy");
        assert_eq!(rule("the arm came to an object at (200, -20) mm"), "the arm came to an object at");
    }

    /// 상자 하나를 기다림 없이 집고, 같은 판은 늘 같은 답이다
    #[test]
    fn lifts_a_box_and_repeats_itself() {
        let dir = std::env::temp_dir().join(format!("pam_rlbench_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let scene = dir.join("box.txt");
        std::fs::write(&scene, "box 0.24 0.0 0.0 0.04 0.04 0.06 200 40 40\n").unwrap();
        // 면은 바깥이 앞이다: 뒤집히면 정책이 두께를 못 보고 물체를 피한다
        let vol: f64 = crate::rl::map(&scene).unwrap()[0].tris.iter().map(|t| kin::dot(t[0], kin::cross(t[1], t[2])) / 6.0).sum();
        assert!((vol - 0.04 * 0.04 * 0.06).abs() < 1e-9, "{vol}");
        let nets = [("pick".to_string(), std::fs::read(kin::find_data("rl/pick.bin").unwrap()).unwrap())];
        let xml = crate::calib::real_xml();
        let c = Common::new(&nets, None, &xml, 6.0).unwrap();
        let st = stage(&c, &scene).unwrap();
        let r = one(&c, &st, 0, 1).unwrap();
        assert_eq!(r["lifted"], true, "{r}");
        // 같은 장면을 함께 쓰는 판도, 새로 차린 판도 같다
        assert_eq!(r, one(&c, &st, 0, 1).unwrap());
        assert_eq!(r, one(&c, &stage(&c, &scene).unwrap(), 0, 1).unwrap());
        let _ = std::fs::remove_dir_all(dir);
    }
}
