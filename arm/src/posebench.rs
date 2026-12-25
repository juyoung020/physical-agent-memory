//! `pam-arm posebench`: 물체를 집어 옮기고 놓는 판을 물리에서 돌려, 지도가 말하는 물체 자세가 매 순간 정답과 얼마나 다른지 잰다(docs/posebench.md).
//!
//! - 판([`take`]): 쌍둥이 팔과 같은 서보 · 동작 코드를 가상 시계로. 정답 세계는 지도와 다르다([`take::Off`]): 자리 · 무게 · 마찰 · 관절 영점 · 벽 두께 · 읽기 늦음.
//! - 견주는 것: `now` = 지금 지도의 방식([`now`], 집게에 굳은 몸 + 똑바로 세움), `moved` = 그림자 물리가 낸 자세(`--moved` 폴더의 파일), `truth` = 정답을 그대로
//!   moved 로 넣은 것(채점기 확인: 모두 0 이어야 한다).
//! - 물체마다 지도가 쥐었다고 안 순간부터 벌린 뒤 3 초까지. 카메라는 흉내 내지 않는다: "튀는 거리" = 그 끝에서 카메라가 정답을 보고 맞출 때 옮겨질 거리.
mod now;
mod score;
mod take;

use crate::act::Obj;
use crate::phys;
use kin::V3;
use rayon::prelude::*;
use score::{At, Err as Miss, HERE, err, mid90};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use take::{DT, Job, Off, Row, Take};

pub const HELP: &str = "pam-arm posebench [<scene.txt>...] [--worlds <n>] [--exact] [--save <folder>] [--moved <folder>] [--out <json>]
  picks, moves and puts down the object of every scene (default arm/scenes/pose_*.txt) in the physics and scores the pose the map says against the true one,
  from the grasp to 3 s after the release. CPU only, no arm, no map process.
  --worlds: worlds per scene that differ from the map in place, mass, friction, joint zeros, wall thickness and reading delay (default 12)
  --exact:  only the world that is the same as the map
  --save:   write what each take gives the map: <scene>.<world>/map (a memory folder), trace.jsonl (as data/servo_trace), events.jsonl (looks and wipes, with the
            map folder of that moment), truth.jsonl (what a perfect shadow would say; copied to moved.jsonl it scores 0)
  --moved:  read <scene>.<world>/moved.jsonl from this folder and score it too: one line per moment, {\"t\": s, \"moved\": [{\"id\", \"r\", \"t\", \"still\", \"base_t\"}]}, times as in trace.jsonl";

/// 놓은 것을 지도가 안 뒤 이만큼(s) 지난 때가 "놓은 직후"
const JUST: f64 = 0.2;
/// 집힌 것: 이만큼(m) 넘게 들림. 옆 물체: 이만큼 넘게 움직였으면 채점
const UP: f64 = 0.015;
const PUSHED: f64 = 0.002;

/// 그림자 물리가 말하는 옮겨 간 물체 하나(선로의 `slam::stream` 형식과 같은 값)
#[derive(Clone, Debug)]
pub struct Moved {
    pub id: u32,
    pub at: At,
    /// 이 변환의 기준이 된 지도를 읽은 시각(기록의 시계). 없으면 마지막으로 지도를 지운 뒤의 것
    pub base: Option<f64>,
}
impl Moved {
    fn read(v: &Value) -> Option<Moved> {
        let nums = |k: &str| v[k].as_array().map(|a| a.iter().filter_map(Value::as_f64).collect::<Vec<_>>());
        let (r, t): ([f64; 9], V3) = (nums("r")?.try_into().ok()?, nums("t")?.try_into().ok()?);
        Some(Moved { id: u32::try_from(v["id"].as_u64()?).ok()?, at: (std::array::from_fn(|i| std::array::from_fn(|j| r[3 * i + j])), t), base: v["base_t"].as_f64() })
    }
}

/// 지도가 아는 물체들: 장면의 물체를 벽마다 thick 만큼 두껍게 한 메시
fn map_of(job: &Job, thick: f64) -> Vec<Obj> {
    let mut sc = crate::sim::empty_scene();
    for o in &job.sc.objs {
        let (c, parts) = phys::hull_pieces(o);
        let parts: Vec<Vec<V3>> = parts
            .iter()
            .map(|p| {
                let p: Vec<V3> = p.iter().map(|q| kin::add(*q, c)).collect();
                if thick > 0.0 { crate::moveto::solid::grown(&p, 0.5 * thick) } else { p }
            })
            .collect();
        let tris: Vec<[V3; 3]> = parts.iter().filter_map(|p| crate::drive::geom::hull_faces(p)).flatten().collect();
        sc.objs.push(crate::sim::MeshObj::solid(&o.name, tris, parts));
    }
    let mut v = crate::act::load_scene(&sc);
    for (o, m) in v.iter_mut().zip(&sc.objs) {
        o.tris = m.triangles().copied().collect();
        o.from_mesh = true;
    }
    v
}

/// 한 방식의 한 물체 점수
#[derive(Default)]
struct Mark {
    /// 줄마다: 턱에 물려 있는 동안 · 턱에서 빠졌는데 아직 벌리지 않은 동안 · 놓은 뒤 3 초
    held: Vec<Miss>,
    fell: Vec<Miss>,
    after: Vec<Miss>,
    /// 놓고 JUST 뒤, 그리고 카메라가 다시 보기 바로 앞(놓을 때마다)
    just: Vec<Miss>,
    last: Vec<Miss>,
}

struct Score {
    scene: usize,
    world: usize,
    /// (방식, 물체, 집은 물체인가, 점수)
    marks: Vec<(&'static str, usize, bool, Mark)>,
    /// 정답 쪽 사실: 몇 번 물려 했고 몇 번 들렸나, 벌리기 전에 놓친 번, 지도가 쥠을 안 번, 끝에 정답이 기운 각(도)
    tries: usize,
    lifted: usize,
    dropped: usize,
    known: usize,
    lean: f64,
    stopped: Option<String>,
    /// 쥐기 바로 앞, 지도의 자리가 이미 틀린 거리(mm)
    start: f64,
}

/// moved 파일: (시각, 그 순간의 목록), 시각 차례
fn read_moved(path: &Path) -> Result<Vec<(f64, Vec<Moved>)>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let one = |l: &str| -> Option<(f64, Vec<Moved>)> {
        let v: Value = serde_json::from_str(l).ok()?;
        Some((v["t"].as_f64()?, v["moved"].as_array()?.iter().map(Moved::read).collect::<Option<_>>()?))
    };
    let lines: Vec<_> = text.lines().filter(|l| !l.trim().is_empty()).map(|l| one(l).ok_or(format!("{}: 형식이 다름: {l}", path.display()))).collect::<Result<_, _>>()?;
    if lines.is_empty() || lines.windows(2).any(|w| w[1].0 < w[0].0) {
        return Err(format!("{}: 줄이 없거나 시각 차례가 아님", path.display()));
    }
    Ok(lines)
}

/// moved 를 지도에 싣는다(ondevice 가 받는 규칙과 같게). now = 지금 방식의 자리: 실리지 않은 물체는 이것을 따른다.
/// 같은 기준이면 앞 변환과의 차이만큼 가고(카메라가 고친 자리를 되돌리지 않는다), 기준이 바뀌면 지금 자리에서 새로 잇고, 지도를 지우기 전의 기준은 버린다
fn ride(lines: &[(f64, Vec<Moved>)], rows: &[Row], looks: &[take::Look], now: &[Vec<At>]) -> Vec<Vec<At>> {
    let n = now[0].len();
    let (mut k, mut wiped, mut at) = (0, 0.0, now[0].clone());
    // 물체마다 (기준, 앞 변환)
    let mut last: Vec<Option<(f64, At)>> = vec![None; n];
    let mut told: Vec<Moved> = vec![];
    rows.iter()
        .enumerate()
        .map(|(i, r)| {
            if let Some(l) = looks.iter().find(|l| l.row == i) {
                at.clone_from(&l.at);
                if l.wipe {
                    (wiped, last, told) = (r.t, vec![None; n], vec![]);
                }
            } else if i > 0 {
                // 아무 말도 없는 물체는 지금 방식이 움직인 만큼
                for o in (0..n).filter(|o| !told.iter().any(|m| m.id as usize == *o)) {
                    at[o] = score::compose(&score::compose(&now[i][o], &score::inverse(&now[i - 1][o])), &at[o]);
                }
            }
            while let Some(l) = lines.get(k).filter(|l| l.0 <= r.t + 1e-6) {
                k += 1;
                told = l.1.iter().filter(|m| m.base.is_none_or(|b| b >= wiped - 1e-6) && l.0 >= wiped - 1e-6 && (m.id as usize) < n).cloned().collect();
                for m in &told {
                    let (o, base) = (m.id as usize, m.base.unwrap_or(wiped));
                    let was = last[o].filter(|l| l.0 == base).map_or(HERE, |l| l.1);
                    at[o] = score::compose(&score::compose(&m.at, &score::inverse(&was)), &at[o]);
                    last[o] = Some((base, m.at));
                }
            }
            at.clone()
        })
        .collect()
}

fn judge(job: &Job, t: &Take, said: Vec<(&'static str, Vec<Vec<At>>)>, held: &[bool]) -> Score {
    let n = job.sc.objs.len();
    let c: Vec<V3> = job.sc.objs.iter().map(|o| o.center).collect();
    let end = t.rows.len();
    // 물지 못하고 닫힌 것도 서버는 물었다고 한다: 물려 한 것이 하나도 없으면 다문 때부터
    let grips = if t.grips.is_empty() { vec![(0, end)] } else { t.grips.clone() };
    // 집을 때마다 (문 줄, 놓은 줄, 채점 끝, 그 끝에서 카메라가 보나)
    let spans: Vec<(usize, usize, usize, bool)> = grips
        .iter()
        .enumerate()
        .map(|(k, &(a, b))| {
            let full = b + (take::AFTER / DT) as usize;
            let stop = grips.get(k + 1).map_or(end, |g| g.0).min(t.looks.iter().map(|l| l.row).find(|r| *r >= b).unwrap_or(end));
            (a, b.min(end), full.min(stop), full <= stop)
        })
        .collect();
    let at = |k: usize, i: usize| score::apply(&t.truth[k][i], c[i]);
    let from = spans[0].0;
    let up = |a: usize, b: usize| (a..b).any(|k| at(k, job.who)[2] - at(a, job.who)[2] > UP);
    // 마지막으로 두 턱이 닿아 있던 줄
    let grip_end = |a: usize, b: usize| (a..b).rev().find(|&k| t.gripped[k]).unwrap_or(a);
    let lost = |a: usize, b: usize| up(a, b) && grip_end(a, b) + 3 < b;
    let gone = |i: usize| (from..end).any(|k| kin::norm(kin::sub(at(k, i), at(0, i))) > PUSHED);
    let mut marks = vec![];
    for (name, say) in &said {
        for i in (0..n).filter(|&i| i == job.who || gone(i)) {
            let e = |k: usize| err(&say[k][i], &t.truth[k][i], c[i], job.round[i]);
            let mut m = Mark::default();
            for &(a, b, z, look) in &spans {
                let g = if lost(a, b) { grip_end(a, b) + 1 } else { b };
                m.held.extend((a..g).map(e));
                m.fell.extend((g..b).map(e));
                m.after.extend((b..z).map(e));
                if z > b {
                    m.just.push(e((b + (JUST / DT) as usize).min(z - 1)));
                    if look {
                        m.last.push(e(z - 1));
                    }
                }
            }
            marks.push((*name, i, i == job.who, m));
        }
    }
    let count = |f: &dyn Fn(usize, usize) -> bool| t.grips.iter().filter(|g| f(g.0, g.1)).count();
    let stand = err(&HERE, &t.truth[end - 1][job.who], c[job.who], job.round[job.who]);
    Score {
        scene: 0,
        world: 0,
        marks,
        tries: job.tries(),
        lifted: count(&up),
        dropped: count(&lost),
        known: count(&|a, b| up(a, b) && held[a..b].iter().any(|h| *h)),
        lean: stand.tilt,
        stopped: t.stopped.clone(),
        start: err(&HERE, &t.truth[0][job.who], c[job.who], job.round[job.who]).far(),
    }
}

/// 기억 폴더(view.json + 메시, act::load 가 읽는 형식): 물체마다 at 자리로 옮겨서
fn save_map(dir: &Path, map: &[Obj], at: &[At], stamp: f64) -> Result<(), String> {
    let e = |x: std::io::Error| format!("{}: {x}", dir.display());
    std::fs::create_dir_all(dir).map_err(e)?;
    let mut list = vec![];
    for (o, at) in map.iter().zip(at) {
        // PLY: 꼭짓점(책상에서 잰 높이, 색)과 면
        let mut b = format!("ply\nformat binary_little_endian 1.0\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement face {}\nproperty list uchar int vertex_indices\nend_header\n", 3 * o.tris.len(), o.tris.len()).into_bytes();
        let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
        for p in o.tris.iter().flatten() {
            let p = score::apply(at, *p);
            let p = [p[0], p[1], p[2] - kin::DESK_Z];
            (0..3).for_each(|k| (lo[k], hi[k]) = (lo[k].min(p[k]), hi[k].max(p[k])));
            p.iter().for_each(|x| b.extend((*x as f32).to_le_bytes()));
            b.extend([200u8; 3]);
        }
        for i in 0..o.tris.len() as i32 {
            b.push(3);
            (0..3).for_each(|k| b.extend((3 * i + k).to_le_bytes()));
        }
        let f = format!("mesh_{}.ply", o.id);
        std::fs::write(dir.join(&f), b).map_err(e)?;
        let (pos, ext): (V3, V3) = (std::array::from_fn(|k| 0.5 * (lo[k] + hi[k])), std::array::from_fn(|k| hi[k] - lo[k]));
        list.push(json!({"id": o.id, "name": o.name, "state": "seen", "pos": pos, "extent": ext, "n_obs": 50, "last_seen": stamp, "mesh": {"path": f}}));
    }
    std::fs::write(dir.join("view.json"), json!({"stamp": stamp, "objects": list}).to_string()).map_err(e)
}

/// 지도와 서보 기록 · 정답을 남긴다: 그림자 물리가 실물 자료와 같은 길로 읽게
fn save(dir: &Path, map: &[Obj], t: &Take) -> Result<(), String> {
    let e = |x: std::io::Error| format!("{}: {x}", dir.display());
    save_map(&dir.join("map"), map, &vec![HERE; map.len()], 0.0)?;
    let mut s = String::new();
    for (k, l) in t.looks.iter().enumerate() {
        let (at, name) = (l.row as f64 * DT, format!("map.{}", k + 1));
        save_map(&dir.join(&name), map, &l.at, at)?;
        s += &format!("{}\n", json!({"t": at, "event": if l.wipe { "wipe" } else { "look" }, "map": name}));
    }
    std::fs::write(dir.join("events.jsonl"), s).map_err(e)?;
    let mut s = format!("{}\n", json!({"unix": 0.0, "start": t.rows[0].read, "legs": t.legs}));
    for r in &t.rows {
        s += &format!("{}\n", json!({"tc": r.t, "cmd": r.cmd, "tr": r.t, "read": r.read, "load": r.load, "grip": if r.hold { "hold" } else { "free" }}));
    }
    std::fs::write(dir.join("trace.jsonl"), s).map_err(e)?;
    // 정답: 완전한 그림자가 낼 moved 와 같은 값(마지막으로 본 지도의 자리 → 정답). 그대로 --moved 에 주면 오차가 0 이다
    let mut s = String::new();
    for (i, (r, at)) in t.rows.iter().zip(&t.truth).enumerate() {
        let look = t.looks.iter().rev().find(|l| l.row <= i);
        let base = look.map_or(0.0, |l| l.row as f64 * DT);
        let moved: Vec<Value> = at
            .iter()
            .enumerate()
            .map(|(i, a)| {
                let a = look.map_or(*a, |l| score::compose(a, &score::inverse(&l.at[i])));
                json!({"id": i, "r": a.0.concat(), "t": a.1, "still": false, "base_t": base})
            })
            .collect();
        s += &format!("{}\n", json!({"t": r.t, "moved": moved}));
    }
    std::fs::write(dir.join("truth.jsonl"), s).map_err(e)
}

/// 세계의 이름: 0 = 지도와 똑같은 세계
fn folder(dir: &Path, job: &Job, world: usize) -> PathBuf {
    dir.join(format!("{}.{world}", job.name))
}

pub fn run(v: &[String]) -> Result<(), String> {
    if v.iter().any(|a| a == "--help" || a == "-h") {
        println!("{HELP}");
        return Ok(());
    }
    let (mut files, mut n, mut exact, mut out, mut keep, mut moved) = (vec![], 12, false, None, None, None);
    let mut it = v[1..].iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().cloned().ok_or(HELP.to_string());
        match a.as_str() {
            "--worlds" => n = val()?.parse().map_err(|_| HELP)?,
            "--exact" => exact = true,
            "--save" => keep = Some(PathBuf::from(val()?)),
            "--moved" => moved = Some(PathBuf::from(val()?)),
            "--out" => out = Some(PathBuf::from(val()?)),
            x if x.starts_with("--") => return Err(format!("unknown option {x}\n{HELP}")),
            x => files.push(PathBuf::from(x)),
        }
    }
    if files.is_empty() {
        let d = std::fs::read_dir("arm/scenes").map_err(|e| format!("arm/scenes: {e}"))?;
        files = d.flatten().map(|f| f.path()).filter(|p| p.file_name().is_some_and(|f| f.to_string_lossy().starts_with("pose_")) && p.extension().is_some_and(|e| e == "txt")).collect();
    }
    files.sort();
    let clock = std::time::Instant::now();
    let xml = kin::robot_xml();
    let mut robot = kin::load(&xml)?;
    robot.apply_calib(&crate::calib::default_path())?;
    let robot = robot.in_model();
    let pads = crate::drive::pad_gaps(&xml)?;
    let jobs: Vec<Job> = files.iter().map(|f| Job::load(f)).collect::<Result<_, _>>()?;
    let ready: Vec<_> = jobs
        .par_iter()
        .map(|j| j.plan(&robot).and_then(|_| phys::Model::new(&xml, &j.sc)))
        .collect::<Vec<_>>();
    let bad: Vec<String> = ready.iter().filter_map(|r| r.as_ref().err().cloned()).collect();
    if !bad.is_empty() {
        return Err(bad.join("\n"));
    }
    let ready: Vec<_> = ready.into_iter().map(Result::unwrap).collect();
    let worlds: Vec<Vec<Off>> = jobs
        .iter()
        .map(|j| {
            let c = j.sc.objs[j.who].center;
            std::iter::once(Off::NONE).chain(if exact { vec![] } else { Off::spread(n, c[1].atan2(c[0])) }).collect()
        })
        .collect();
    let todo: Vec<(usize, usize)> = worlds.iter().enumerate().flat_map(|(s, w)| (0..w.len()).map(move |k| (s, k))).collect();
    let got: Vec<((usize, usize), Result<Score, String>)> = todo
        .par_iter()
        .map(|&(s, k)| {
            let one = || -> Result<Score, String> {
                let (job, off) = (&jobs[s], &worlds[s][k]);
                let t = take::run(job, &ready[s], &robot, off)?;
                let map = map_of(job, off.thick);
                if let Some(d) = &keep {
                    save(&folder(d, job, k), &map, &t)?;
                }
                let things: Vec<now::Thing> = map.iter().map(|o| now::Thing::new(&o.tris)).collect();
                let (at, held) = now::follow(&robot, &pads, &things, job.who, &t.rows, &t.looks);
                let mut said = vec![];
                if let Some(d) = &moved {
                    said.push(("moved", ride(&read_moved(&folder(d, job, k).join("moved.jsonl"))?, &t.rows, &t.looks, &at)));
                }
                said.insert(0, ("now", at));
                said.push(("truth", t.truth.clone()));
                Ok(Score { scene: s, world: k, ..judge(job, &t, said, &held) })
            };
            ((s, k), one())
        })
        .collect();
    let mut failed = vec![];
    let mut ok = vec![];
    for ((s, k), r) in got {
        match r {
            Ok(x) => ok.push(x),
            Err(e) => failed.push(format!("{}.{k}: {e}", jobs[s].name)),
        }
    }
    report(&jobs, &ok, &failed, exact);
    println!("{} takes in {:.0} s", ok.len(), clock.elapsed().as_secs_f64());
    if let Some(p) = out {
        let j: Vec<Value> = ok.iter().map(|s| record(&jobs, s, &worlds)).collect();
        std::fs::write(&p, serde_json::to_string_pretty(&json!({"takes": j, "failed": failed})).unwrap()).map_err(|e| format!("{}: {e}", p.display()))?;
    }
    // 채점기가 정답에 오차를 주면 수치를 믿을 수 없다
    let worst = ok.iter().flat_map(|s| &s.marks).filter(|m| m.0 == "truth").flat_map(|m| m.3.held.iter().chain(&m.3.fell).chain(&m.3.after)).flat_map(|e| e.all()).fold(0.0, f64::max);
    if worst > 1e-3 {
        return Err(format!("the true poses score {worst:.4}, not 0: the scorer is wrong"));
    }
    Ok(())
}

fn record(jobs: &[Job], s: &Score, worlds: &[Vec<Off>]) -> Value {
    let r = |x: f64| (x * 100.0).round() / 100.0;
    let o = &worlds[s.scene][s.world];
    let marks: Vec<Value> = s
        .marks
        .iter()
        .filter(|m| m.0 != "truth")
        .map(|(name, i, taken, m)| {
            let q = |v: &[Miss]| -> Value { (0..4).map(|k| mid90(&v.iter().map(|e| e.all()[k]).collect::<Vec<_>>()).map(|q| q.map(r))).map(|q| json!(q)).collect() };
            let each = |v: &[Miss]| -> Vec<[f64; 4]> { v.iter().map(|e| e.all().map(r)).collect() };
            json!({"by": name, "object": jobs[s.scene].sc.objs[*i].name, "taken": taken, "held": q(&m.held), "fell": q(&m.fell), "after": q(&m.after), "just_after": each(&m.just), "end": each(&m.last), "jump_mm": m.last.iter().map(|e| r(e.far())).collect::<Vec<_>>()})
        })
        .collect();
    json!({"scene": jobs[s.scene].name, "world": s.world, "tries": s.tries, "lifted": s.lifted, "dropped": s.dropped, "known": s.known, "lean_deg": r(s.lean), "stopped": s.stopped, "start_mm": r(s.start),
        "off": {"dxy_mm": o.p.dxy.map(|x| r(x * 1e3)), "yaw_deg": r(o.p.yaw.to_degrees()), "mass": r(o.p.mass), "friction": r(o.p.friction), "grip_force": r(o.p.grip_force), "thick_mm": r(o.thick * 1e3), "lag_ms": r(o.lag * 1e3)},
        "marks": marks})
}

fn cell(v: &[f64], digits: usize) -> String {
    mid90(v).map_or("-".into(), |q| format!("{:.*} · {:.*}", digits, q[0], digits, q[1]))
}

fn report(jobs: &[Job], got: &[Score], failed: &[String], exact: bool) {
    let by: Vec<&'static str> = if got.iter().any(|s| s.marks.iter().any(|m| m.0 == "moved")) { vec!["now", "moved"] } else { vec!["now"] };
    let sum = |g: &[&Score], f: &dyn Fn(&Score) -> usize| g.iter().map(|s| f(s)).sum::<usize>();
    let group = |title: &str, pick: &dyn Fn(&Score) -> bool| {
        let all: Vec<&Score> = got.iter().filter(|s| pick(s)).collect();
        if all.is_empty() {
            return;
        }
        // 다 들린 판만 표에: 집지 못한 판은 지도의 방식이 아니라 집기를 잰다
        let g: Vec<&Score> = all.iter().copied().filter(|s| s.lifted >= s.tries && s.stopped.is_none()).collect();
        println!("\n## {title}\n{} takes, {} grasps: {} lifted, {} of them lost before the release, {} seen by the map as held; {} takes stopped by the servo server; the map is off by {} mm before the grasp\nTable: the {} takes in which every grasp lifted the object.", all.len(), sum(&all, &|s| s.tries), sum(&all, &|s| s.lifted), sum(&all, &|s| s.dropped), sum(&all, &|s| s.known), all.iter().filter(|s| s.stopped.is_some()).count(), cell(&all.iter().map(|s| s.start).collect::<Vec<_>>(), 1), g.len());
        println!("| median · 90 % | moment | sideways mm | height mm | tilt ° | turn ° | distance mm |\n|---|---|---|---|---|---|---|");
        for (taken, what) in [(true, ""), (false, " (pushed neighbour)")] {
            for b in &by {
                let ms: Vec<&Mark> = g.iter().flat_map(|s| &s.marks).filter(|m| m.0 == *b && m.2 == taken).map(|m| &m.3).collect();
                let line = |when: &str, f: &dyn Fn(&Mark) -> &Vec<Miss>| {
                    let e: Vec<Miss> = ms.iter().flat_map(|m| f(m).iter().copied()).collect();
                    if !e.is_empty() {
                        let c: Vec<String> = (0..4).map(|k| cell(&e.iter().map(|e| e.all()[k]).collect::<Vec<_>>(), 1)).collect();
                        println!("| {b}{what} | {when} | {} | {} |", c.join(" | "), cell(&e.iter().map(Miss::far).collect::<Vec<_>>(), 1));
                    }
                };
                line("in the jaws", &|m| &m.held);
                line("slipped out, jaws still closed", &|m| &m.fell);
                line("0.2 s after the release", &|m| &m.just);
                line("0–3 s after", &|m| &m.after);
                line("jump when the camera looks again", &|m| &m.last);
            }
        }
    };
    if !exact {
        group("Worlds that differ from the map", &|s| s.world > 0);
    }
    group("The world is exactly the map (too good to be true)", &|s| s.world == 0);
    println!("\n| scene | lifted | lost | true lean at the end ° | {} |\n|---|---|---|---|{}", by.iter().map(|b| format!("{b}: in the jaws mm | {b}: tilt ° | {b}: jump mm")).collect::<Vec<_>>().join(" | "), "---|".repeat(3 * by.len()));
    for (i, j) in jobs.iter().enumerate() {
        let all: Vec<&Score> = got.iter().filter(|s| s.scene == i && (exact || s.world > 0)).collect();
        let g: Vec<&Score> = all.iter().copied().filter(|s| s.lifted >= s.tries && s.stopped.is_none()).collect();
        let cols: Vec<String> = by
            .iter()
            .map(|b| {
                let ms: Vec<&Mark> = g.iter().flat_map(|s| &s.marks).filter(|m| m.0 == *b && m.2).map(|m| &m.3).collect();
                let held: Vec<&Miss> = ms.iter().flat_map(|m| &m.held).collect();
                format!("{} | {} | {}", cell(&held.iter().map(|e| e.far()).collect::<Vec<_>>(), 1), cell(&held.iter().map(|e| e.tilt).collect::<Vec<_>>(), 1), cell(&ms.iter().flat_map(|m| m.last.iter().map(Miss::far)).collect::<Vec<_>>(), 1))
            })
            .collect();
        println!("| {} | {}/{} | {} | {} | {} |", j.name.trim_start_matches("pose_"), sum(&all, &|s| s.lifted), sum(&all, &|s| s.tries), sum(&all, &|s| s.dropped), cell(&g.iter().map(|s| s.lean).collect::<Vec<_>>(), 0), cols.join(" | "));
        for s in all.iter().filter(|s| s.stopped.is_some()).take(1) {
            println!("  ({} world {}: {})", j.name, s.world, s.stopped.as_ref().unwrap());
        }
    }
    for f in failed {
        println!("not run: {f}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to(x: f64) -> At {
        (HERE.0, [x, 0.0, 0.0])
    }
    fn rows(n: usize) -> Vec<Row> {
        (0..n).map(|i| Row { t: i as f64, cmd: [0; 6], read: [0.0; 6], load: [0.0; 6], hold: false }).collect()
    }
    fn m(x: f64, base: Option<f64>) -> Vec<Moved> {
        vec![Moved { id: 0, at: to(x), base }]
    }
    fn x(v: &[Vec<At>]) -> Vec<f64> {
        v.iter().map(|a| (a[0].1[0] * 1e6).round() / 1e6).collect()
    }

    /// 정답을 그대로 실으면 정답이고, 카메라가 고친 뒤 같은 값이 계속 와도 되돌아가지 않으며, 새 기준은 지금 자리에서 잇는다
    #[test]
    fn a_new_base_goes_on_from_here_and_a_repeat_does_not_undo_the_camera() {
        let still = vec![vec![HERE]; 6];
        let lines = [(1.0, m(0.10, Some(0.0))), (3.0, m(0.10, Some(0.0))), (4.0, m(0.003, Some(3.5))), (5.0, m(0.005, Some(3.5)))];
        assert_eq!(x(&ride(&lines, &rows(6), &[], &still)), [0.0, 0.1, 0.1, 0.1, 0.103, 0.105]);
        let looks = [take::Look { row: 2, wipe: false, at: vec![to(0.09)] }];
        assert_eq!(x(&ride(&lines, &rows(6), &looks, &still)), [0.0, 0.1, 0.09, 0.09, 0.093, 0.095]);
    }

    /// 지도를 지우면 그 앞의 기준은 버린다
    #[test]
    fn a_base_from_before_the_wipe_is_dropped() {
        let still = vec![vec![HERE]; 5];
        let looks = [take::Look { row: 2, wipe: true, at: vec![to(0.1)] }];
        let lines = [(1.0, m(0.10, Some(0.0))), (3.0, m(0.12, Some(0.0))), (4.0, m(0.02, Some(2.0)))];
        assert_eq!(x(&ride(&lines, &rows(5), &looks, &still)), [0.0, 0.1, 0.1, 0.1, 0.12]);
    }

    /// 실리지 않은 물체는 지금 방식대로
    #[test]
    fn an_object_no_one_speaks_of_follows_the_map() {
        let now: Vec<Vec<At>> = (0..4).map(|i| vec![to(0.01 * i as f64)]).collect();
        assert_eq!(x(&ride(&[(1.0, vec![])], &rows(4), &[], &now)), [0.0, 0.01, 0.02, 0.03]);
    }
}
