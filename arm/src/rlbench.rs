//! `pam-arm rl bench <장면.txt | 지도 폴더> … [--weights <파일>] … [--near <n>] [--place] [--secs s] [--out <jsonl>]`: 집기(`--place` 면 이어서 둘째 물체 위에 놓기까지) 정책과 거절 · 정지 규칙이 맞는지 잰다.
//!
//! 정책(rlpick.rs) · 서보 서버의 동작 코드(motion.rs) · 쌍둥이의 물리(twin.rs)를 가상 시계로 한 칸씩 맞물려, 기다리지 않고 여러 장면을 한꺼번에 돌린다.
//! `--choose`: 정책 대신 `seq` 가 고르는 방법을 잰다([`crate::choose::bench`]). `--then "place 220 60"` 이면 들어서 그 자리에 놓을 때까지.
//! 지도 폴더(`view.json`)를 주면 지도의 물체 메시가 그대로 물리 장면이 되고, 집을 만한 물체마다 한 장면이다. `--move` 는 정책 대신 `pam-arm move` 를 잰다([`moves`]).
//! 규칙은 하나도 막지 않고 "막았을 것"이라고 적기만 한다. 끝까지 해 본 뒤 물체가 정말 들려 있는지와 견주어, 규칙마다 막은 판 가운데 실제로는 들린 판을 센다.
use crate::act::Obj;
use crate::rl::{Check, Policy, Step};
use crate::source::{model_q, ticks};
use crate::trial::{self, HIT, UP, struck};
use crate::{motion, phys, sim, twin};
use serde_json::{Value, json};
use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};

/// 정책의 한 칸(s)
const DT: f64 = 0.02;
/// 든 뒤 이만큼(s) 더 들고 있어 본다
const KEEP: f64 = 1.0;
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
    name: String,
    /// 지도의 물체 이름
    object: Option<String>,
    sc: sim::Scene,
    model: Result<phys::Model, String>,
    ready: Vec<Result<Ready, String>>,
}

/// 잴 것 하나: 장면 파일(첫 물체를 집는다) 또는 지도의 물체 하나
pub(crate) struct Job {
    file: PathBuf,
    id: Option<u64>,
}
impl Job {
    /// 집을 물체가 맨 앞인 물체들
    pub(crate) fn objs(&self) -> Result<Vec<Obj>, String> {
        let mut objs = crate::rl::map(&self.file)?;
        if let Some(id) = self.id {
            objs.sort_by_key(|o| o.id != id);
        }
        Ok(objs)
    }
    /// 집을 물체가 맨 앞인 물체들과 그 물리 장면
    fn load(&self) -> Result<(Vec<Obj>, sim::Scene), String> {
        let objs = self.objs()?;
        let Some(id) = self.id else { return Ok((objs, sim::load_scene(&self.file)?)) };
        let sc = trial::world(&objs, id)?;
        Ok((objs, sc))
    }
    pub(crate) fn name(&self) -> String {
        // 지도 폴더는 흔히 <기록>/map 이다
        let f = if self.file.ends_with("map") { self.file.parent().unwrap_or(&self.file) } else { &self.file };
        f.file_stem().map_or(String::new(), |s| s.to_string_lossy().into_owned())
    }
}
/// 지도에서 집을 만한 물체: 메시가 있고 집게에 들어가는 폭, 책상 위로 이만큼(m) 넘게 솟았고 정책이나 옮기기가 닿을 거리
const TALL: f64 = 0.012;
const WIDE: f64 = 0.060;
const NEAR: (f64, f64) = (0.10, 0.45);
fn jobs(file: &Path) -> Result<Vec<Job>, String> {
    if file.is_file() {
        return Ok(vec![Job { file: file.into(), id: None }]);
    }
    let ok = |o: &Obj| !o.tris.is_empty() && o.wid < WIDE && o.top - kin::DESK_Z > TALL && (NEAR.0..NEAR.1).contains(&o.c[0].hypot(o.c[1]));
    Ok(crate::rl::map(file)?.iter().filter(|o| ok(o)).map(|o| Job { file: file.into(), id: Some(o.id) }).collect())
}

/// 켜기 전 규칙을 다 거친 정책 하나
#[derive(Clone)]
struct Ready {
    p: crate::rlpick::Pick,
    /// 정책을 켜기 전에 가는 길
    ways: Vec<crate::moveto::Way>,
    told: Vec<String>,
    /// `rl on` 이 켜기 전에 거절하는 까닭
    refused: Option<String>,
    /// 놓을 물체(장면 번호)
    onto: Option<usize>,
}

/// 집을 물체에 닿는다는 까닭의 물체 이름을 `O0 ` 으로([`rule`] 이 대상으로 읽는다). 지도에서는 옆 물체의 번호가 0 일 수도 있다
fn mark(why: &str) -> String {
    match why.split_once(" would hit ") {
        Some((part, rest)) => format!("{part} would hit O0 target on{}", rest.rsplit_once(" on").map_or("", |x| x.1)),
        None => why.into(),
    }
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

fn stage(c: &Common, job: &Job) -> Result<Stage, String> {
    let (objs, sc) = job.load()?;
    let ready: Vec<_> = c.nets.iter().map(|n| ready(c, &n.1, &objs)).collect();
    // 물체가 자리 잡은 상태는 모델에 남는다: 판마다 다시 재지 않게 여기서 한 번
    let model = if ready.iter().any(Result::is_ok) {
        phys::Model::new(c.robot_xml, &sc).and_then(|m| phys::PhysScene::new(&m, &kin::model_from_ticks(&c.off, &crate::source::REST)).map(drop).map(|_| m))
    } else {
        Err(String::new())
    };
    let object = job.id.and_then(|_| objs.first()).map(|o| format!("O{} {}", o.id, o.name));
    Ok(Stage { name: job.name(), object, sc, model, ready })
}

fn ready(c: &Common, net: &[u8], objs: &[crate::act::Obj]) -> Result<Ready, String> {
    let id = objs.first().ok_or("no object in the scene")?.id;
    let mut told: Vec<String> = vec![];
    let new = if c.place.is_some() { crate::rlpick::Pick::new } else { crate::rlpick::Pick::wide };
    let mut p = new(net, c.robot.clone(), c.vol.clone(), objs, id)?;

    // 놓기: 장면의 둘째 물체 위에
    let onto = match c.place {
        Some(net) => {
            let on = objs.get(1).ok_or("--place needs a second object to put it on")?.id;
            p.then_place(net, objs, id, on)?;
            Some(1)
        }
        None => None,
    };

    // 켜기 전 규칙: `rl on` 과 같은 코드가 길을 고른다
    let mut check = Check::new(p.robot(), c.robot_xml, objs)?;
    check.target(id);
    let start = crate::source::REST;
    let robot = p.robot().clone();
    let tries = crate::rl::to_home(&mut check, &robot, &start);
    let (plan, ways) = crate::rl::choose(&mut p, &mut check, tries, &start, c.secs, |_, _, _, _| Ok(()))?;
    let (plan, ways) = if onto.is_none() { crate::rl::ask_physics(&mut p, &mut check, c.robot_xml, objs, id, &start, c.secs, (plan, ways)) } else { (plan, ways) };
    let on_target = plan["target"] == true;
    let why = |k: &str| plan[k].as_str().map(|w| rule(&if on_target { mark(w) } else { w.replace(" hit O0 ", " hit O ") }));
    if plan["rehearsal"].is_string() {
        told.push("rehearsal: did not hold it".into());
    }
    if let Some(w) = plan["touches"].as_str() {
        told.push(format!("{} (goes on)", rule(&if plan["physics"].is_null() { mark(w) } else { w.replace(" hit O0 ", " hit O ") })));
    }
    let refused = if plan["ok"] == true { None } else { why("why") };
    told.extend(refused.clone());
    Ok(Ready { p, ways, told, refused, onto })
}

/// 한 판: 물리의 팔이 쉬는 자세에서 집기 시작 자세로, 이어서 정책
fn one(c: &Common, st: &Stage, weights: usize, near: usize) -> Result<Value, String> {
    let Ready { mut p, ways, mut told, refused, onto } = st.ready[weights].clone()?;
    let (sc, secs, off) = (&st.sc, c.secs, c.off);
    let model = st.model.as_ref().map_err(Clone::clone)?;
    let q0 = kin::model_from_ticks(&off, &crate::source::REST);
    let a = near as f64 * 2.4;
    let shift = (near > 0).then(|| (0, [OFF * a.cos(), OFF * a.sin()], TURN * (a * 1.7).sin()));
    let mut ps = phys::PhysScene::placed(model, &q0, shift)?;
    let (bus, io) = twin::TwinBus::new(ps.arm(), off);
    let arm = motion::Arm::new(bus, motion::open_log(if cfg!(windows) { "NUL" } else { "/dev/null" })?);
    let mut phy = twin::Stepper::default();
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
    let (hit, who) = struck(&ps, sc, onto);
    let mm = |x: f64| (x * 1e3).round();
    motion::CLOCK.set(None);
    Ok(json!({"scene": st.name, "object": st.object, "refused": refused, "weights": c.nets[weights].0, "near": near, "lifted": if onto.is_some() { put } else { ps.rise(0) > UP }, "picked": placing.is_some() || onto.is_none() && done.is_some(), "off_mm": off.map(mm), "rise_mm": mm(ps.rise(0)),
        "s": done, "hit_mm": mm(hit), "pushed_before_mm": mm(before), "beside_before_mm": mm(beside), "hit": hit > HIT, "hit_object": who, "rules": told}))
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

/// 명령 줄을 장면들과 옵션의 값들로. 장면이 아닌 것 · 모르는 옵션 · 읽히지 않는 수를 빼고 돌면 답의 수가 무엇에서 나온 것인지 모른다: 거절한다
fn args(v: &[String]) -> Result<(Vec<PathBuf>, BTreeMap<&str, Vec<&String>>), String> {
    let (mut scenes, mut opts, mut i) = (vec![], BTreeMap::<&str, Vec<&String>>::new(), 2);
    while let Some(a) = v.get(i) {
        i += 1;
        match a.as_str() {
            "--place" | "--move" | "--choose" => drop(opts.entry(a).or_default()),
            "--weights" | "--near" | "--secs" | "--out" | "--then" | "--wide" => {
                let x = v.get(i).filter(|x| !x.starts_with("--")).ok_or(format!("{a} needs a value"))?;
                if matches!(a.as_str(), "--near" | "--secs" | "--wide") && !x.parse::<f64>().is_ok_and(|n| n >= 0.0 && (a != "--near" || n.fract() == 0.0)) {
                    return Err(format!("{a} {x}: not a number of {}", match a.as_str() { "--near" => "runs", "--secs" => "seconds", _ => "mm" }));
                }
                opts.entry(a).or_default().push(x);
                i += 1;
            }
            _ if a.starts_with("--") => return Err(format!("unknown option {a}")),
            _ => {
                let p = PathBuf::from(a);
                if !(p.extension().is_some_and(|e| e == "txt") && p.is_file() || p.join("view.json").is_file()) {
                    return Err(format!("{a} is neither a scene file (.txt) nor a map folder (with a view.json)"));
                }
                scenes.push(p);
            }
        }
    }
    scenes.sort();
    if let Some(w) = scenes.windows(2).find(|w| w[0] == w[1]) {
        return Err(format!("{} is given twice", w[0].display()));
    }
    Ok((scenes, opts))
}

pub fn run(v: &[String], robot_xml: &Path) -> Result<Value, String> {
    let (scenes, opts) = args(v)?;
    let has = |k: &str| opts.contains_key(k);
    let val = |k: &str| opts.get(k).cloned().unwrap_or_default();
    let num = |k: &str, d: f64| val(k).first().and_then(|s| s.parse::<f64>().ok()).unwrap_or(d);
    let (near, secs) = (num("--near", 0.0) as usize, num("--secs", 6.0).clamp(0.5, 30.0));
    let mut files: Vec<PathBuf> = val("--weights").into_iter().map(PathBuf::from).collect();
    if files.is_empty() {
        files.push(kin::find_data("rl/pick.bin")?);
    }
    let nets = files.iter().map(|f| Ok((f.file_stem().unwrap_or_default().to_string_lossy().into_owned(), std::fs::read(f).map_err(|e| format!("{}: {e}", f.display()))?))).collect::<Result<Vec<_>, String>>()?;
    // 결과는 정책 이름으로 모은다: 같은 이름 둘은 한 줄로 더해진다
    if let Some(n) = (1..nets.len()).find(|&i| nets[..i].iter().any(|x| x.0 == nets[i].0)) {
        return Err(format!("two weights files are called {}: rename one", nets[n].0));
    }
    let place = if has("--place") { Some(std::fs::read(kin::find_data("rl/place.bin")?).map_err(|e| e.to_string())?) } else { None };
    let place = place.as_deref();
    if scenes.is_empty() {
        return Err("rl bench needs scene files (arm/scenes/*.txt) or map folders (data/memory/*)".into());
    }
    if has("--choose") {
        if nets.len() > 1 || place.is_some() || has("--move") {
            return Err("--choose takes one --weights and neither --place nor --move".into());
        }
        let list: Vec<Job> = scenes.iter().map(|s| jobs(s)).collect::<Result<Vec<_>, _>>()?.into_iter().flatten().collect();
        return crate::choose::bench(&list, &nets[0].1, robot_xml, near.max(1), val("--then").first().map(|s| s.as_str()), val("--out").first().copied());
    }
    let t0 = std::time::Instant::now();
    let all: Vec<Vec<Job>> = scenes.iter().map(|s| jobs(s)).collect::<Result<_, _>>()?;
    // 집을 만한 물체가 없는 지도도 말없이 빠지지 않는다
    let none: Vec<String> = scenes.iter().zip(&all).filter(|x| x.1.is_empty()).map(|x| x.0.display().to_string()).collect();
    let scenes: Vec<Job> = all.into_iter().flatten().collect();
    if scenes.is_empty() {
        return Err("no object to grasp on any of these maps".into());
    }
    if has("--move") {
        let mut r = moves(&scenes, robot_xml, val("--out").first().copied())?;
        r["nothing_to_grasp"] = json!(none);
        return Ok(r);
    }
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
        (n.as_str(), json!({"tried": mine.len(), "refused": tally(&mine), "picked": mine.iter().filter(|r| r["picked"] == true).count(), "lifted": up, "rules": rules}))
    }).collect();
    let mut r = json!({"ok": errors.is_empty(), "wall_s": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0, "policies": per, "errors": errors, "nothing_to_grasp": none});
    // 돌지 못한 판이 있으면 수를 다른 결과와 견줄 수 없다
    if !errors.is_empty() {
        let n: usize = errors.values().sum();
        r["why"] = json!(format!("{n} of {} runs could not start (errors); the counts are only of the others", n + good.len()));
    }
    Ok(r)
}

/// 거절한 까닭마다: 거절한 판, 그 가운데 물리에서는 옆 물체를 치지 않고 된 판
fn tally(rows: &[&Value]) -> Value {
    let mut t: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    for r in rows {
        if let Some(w) = r["refused"].as_str() {
            let e = t.entry(w).or_default();
            (e.0, e.1) = (e.0 + 1, e.1 + usize::from(r["lifted"] == true && r["hit"] != true));
        }
    }
    json!(t.into_iter().map(|(k, (n, ok))| (k, json!({"said_no": n, "but_worked": ok}))).collect::<BTreeMap<_, _>>())
}

/// 옮길 곳: 물체가 제 크기로 들어가는 빈 자리 가운데 고르게 몇 군데
const GOALS: usize = 2;
fn goals(objs: &[Obj]) -> Vec<[f64; 2]> {
    let half = |o: &Obj| o.len.hypot(o.wid) / 2.0;
    let mut free = vec![];
    for a in (-75..=75).step_by(15) {
        for r in [0.18, 0.22, 0.26, 0.30] {
            let (s, c) = f64::from(a).to_radians().sin_cos();
            let p = [r * c, r * s];
            // 둘레 물체의 점마다 잰다: 지도의 종이띠나 줄은 상자로 보면 책상을 다 덮는다
            let near = |b: &Obj| b.tris.iter().flatten().any(|q| (q[0] - p[0]).hypot(q[1] - p[1]) < half(&objs[0]) + 0.015);
            if (objs[0].c[0] - p[0]).hypot(objs[0].c[1] - p[1]) > 0.06 && !objs[1..].iter().any(near) {
                free.push(p);
            }
        }
    }
    (0..GOALS.min(free.len())).map(|k| free[(2 * k + 1) * free.len() / (2 * GOALS.min(free.len()))]).collect()
}

/// `--move`: 지도의 물체마다 빈 자리로 `pam-arm move` 를 계획하고, 거절했어도 가장 나은 계획을 물리에서 끝까지 해 본다.
/// 된 것 = 놓을 자리 3 cm 안에 놓였고 옆 물체가 [`HIT`] 넘게 움직이지 않았다
fn moves(list: &[Job], robot_xml: &Path, out: Option<&String>) -> Result<Value, String> {
    let mut robot = kin::load(robot_xml)?;
    robot.apply_calib(&crate::calib::default_path())?;
    let off = robot.joint_offset;
    let mm = |x: f64| (x * 1e3).round();
    let rows: Vec<Vec<Value>> = {
        use rayon::prelude::*;
        list.par_iter().map(|job| -> Result<Vec<Value>, String> {
            let (objs, sc) = job.load()?;
            let id = job.id.unwrap_or(objs.first().ok_or("no object in the scene")?.id);
            let model = phys::Model::new(robot_xml, &sc)?;
            goals(&objs).into_iter().map(|to| {
                let (why, ways) = crate::moveto::try_plan(&job.file, id, to, robot_xml);
                let mut r = json!({"scene": job.name(), "object": format!("O{} {}", id, objs[0].name), "weights": "move", "to_mm": to.map(mm), "refused": why.as_deref().map(rule), "why": why, "lifted": false});
                let Some(w) = ways else { return Ok(r) };
                let t = trial::carry(&model, &sc, &crate::source::REST, off, [0.0; 2], &w, objs[0].c, to)?;
                (r["stopped"], r["off_mm"], r["hit_mm"], r["hit"]) = (json!(t.stopped), json!(mm(t.off)), json!(mm(t.hit.0)), json!(t.hit.0 > HIT));
                (r["hit_object"], r["lifted"]) = (json!(t.hit.1), json!(t.there()));
                Ok(r)
            }).collect()
        }).collect::<Result<Vec<_>, _>>()?
    };
    let rows: Vec<Value> = rows.into_iter().flatten().collect();
    if let Some(f) = out {
        std::fs::write(f, rows.iter().map(|r| format!("{r}\n")).collect::<String>()).map_err(|e| format!("{f}: {e}"))?;
    }
    let all: Vec<&Value> = rows.iter().collect();
    let good = |r: &&&Value| r["lifted"] == true && r["hit"] != true;
    let said: Vec<&Value> = rows.iter().filter(|r| r["refused"].is_null()).collect();
    Ok(json!({"ok": true, "tried": rows.len(), "worked": all.iter().filter(good).count(), "planned": said.len(), "planned_and_worked": said.iter().filter(good).count(), "refused": tally(&all)}))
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

    /// 빠뜨린 장면 · 모르는 옵션 · 겹친 정책 이름은 돌기 전에 거절한다
    #[test]
    fn nothing_is_left_out_in_silence() {
        let dir = std::env::temp_dir().join(format!("pam_rlargs_{}", std::process::id()));
        std::fs::create_dir_all(dir.join("b")).unwrap();
        let path = |n: &str| dir.join(n).to_string_lossy().into_owned();
        for f in ["s.txt", "pick.bin", "b/pick.bin"] {
            std::fs::write(dir.join(f), "").unwrap();
        }
        let (s, w, w2, no) = (path("s.txt"), path("pick.bin"), path("b/pick.bin"), path("no"));
        let ask = |a: &[&str]| run(&[&["rl", "bench"], a].concat().iter().map(|x| x.to_string()).collect::<Vec<_>>(), Path::new("none")).unwrap_err();
        for (a, why) in [
            (vec![s.as_str(), &no], "neither a scene file"),
            (vec![&s, &path("typo.txt")], "neither a scene file"),
            (vec![&s, "--naer", "3"], "unknown option --naer"),
            (vec![&s, "--near", "x"], "not a number"),
            (vec![&s, "--wide", "x"], "not a number of mm"),
            (vec![&s, "--then"], "needs a value"),
            (vec![&s, &s], "given twice"),
            (vec![&s, "--weights", &w, "--weights", &w2], "two weights files are called pick"),
        ] {
            assert!(ask(&a).contains(why), "{a:?}: {}", ask(&a));
        }
        let _ = std::fs::remove_dir_all(dir);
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
        let job = Job { file: scene.clone(), id: None };
        let nets = [("pick".to_string(), std::fs::read(kin::find_data("rl/pick.bin").unwrap()).unwrap())];
        let xml = crate::calib::real_xml();
        let c = Common::new(&nets, None, &xml, 6.0).unwrap();
        let st = stage(&c, &job).unwrap();
        let r = one(&c, &st, 0, 1).unwrap();
        assert_eq!(r["lifted"], true, "{r}");
        // 같은 장면을 함께 쓰는 판도, 새로 차린 판도 같다
        assert_eq!(r, one(&c, &st, 0, 1).unwrap());
        assert_eq!(r, one(&c, &stage(&c, &job).unwrap(), 0, 1).unwrap());
        let _ = std::fs::remove_dir_all(dir);
    }

    /// `--move` 는 계획한 길을 물리에서 끝까지 해 본다: 빈 책상의 상자는 두 자리 모두로 옮겨진다
    #[test]
    fn moves_a_box_to_free_places() {
        let dir = std::env::temp_dir().join(format!("pam_rlmove_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let scene = dir.join("box.txt");
        std::fs::write(&scene, "box 0.24 0.0 0.0 0.04 0.03 0.05 200 40 40\n").unwrap();
        let r = moves(&[Job { file: scene, id: None }], &crate::calib::real_xml(), None).unwrap();
        assert!(r["tried"] == GOALS && r["planned"] == GOALS && r["planned_and_worked"] == GOALS, "{r}");
        let _ = std::fs::remove_dir_all(dir);
    }
}
