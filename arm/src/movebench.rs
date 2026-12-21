//! `pam-arm movebench <계획.txt>`: 사람 손 없이 팔이 책상 물체를 직접 옮기고, 그 뒤의 지도를 채점한다(실물 · 쌍둥이 팔 같은 길).
//!
//! 새 기억 폴더로 `pam-arm live` 를 켬 → 책상 훑기 한 바퀴(`sweep-keys`) → (`--map off`: 지도를 끔) → `pick-real --place` 로 하나씩 옮김
//! → (지도를 다시 켬: 같은 기억 폴더를 이어받음) → 훑기 한 바퀴 → 끄고 채점.
//! 정답은 계획의 물체 자리와 팔이 놓은 자리 · 시각이다. 채점은 기억 폴더의 사건 기록(events.jsonl)만 본다:
//! - 나타남: 첫 바퀴 뒤 정답 자리 NEAR 안에 살아 있는 물체가 있나, 훑기를 시작한 뒤 몇 초
//! - 옮김: 옛 자리에 있던 id 가 새 자리에 있나, 자리 오차 mm, 놓은 뒤(껐으면 다시 켠 뒤) 몇 초
//! - 지움: 옛 자리에 살아 있는 물체가 없나, 몇 초
//! - 잘못: 안 옮긴 물체를 잃음 · id 가 바뀜, 정답에 없는 물체(손 · 팔 · 조각)
use crate::moved::{read_events, World};
use crate::source::{self, ArmAddr};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

pub const HELP: &str = "pam-arm movebench <plan.txt> [--map off|on] [--arm host:port] [--port 8095] [--out <dir>] [--sweep <keys.json>] [--record] [--dry]
  the arm moves desk objects itself between two sweeps, with the map off or on meanwhile, and the map is scored (docs/dynamic_bench.md)
  plan.txt (mm, degrees):  object <id> <class> <sx> <sy> <sz> <x> <y> <yaw> [box|cup|cyl]  ·  move <id> <x> <y>
  --dry: print the plan and check each pick in the sim, no motion · --record: also keep the stream (<dir>/stream.mmf, about 23 MB/s, --map on only)";

/// 정답 자리와 같은 자리로 보는 가로 거리(m). 물체 사이는 이 두 배 넘게 떨어뜨려 놓는다
const NEAR: f64 = 0.05;
/// 훑기가 끝난 뒤 밀린 장면이 지도에 들어가길 기다리는 시간(s)
const SETTLE_S: u64 = 8;

#[derive(Clone, Debug, PartialEq)]
struct Obj {
    id: String,
    class: String,
    size: [f64; 3],
    xy: [f64; 2],
    yaw: f64,
    shape: String,
}

#[derive(Default, Debug)]
struct Plan {
    objs: Vec<Obj>,
    /// (물체 번호, 놓을 자리 m)
    moves: Vec<(usize, [f64; 2])>,
}

fn parse(text: &str) -> Result<Plan, String> {
    let mut p = Plan::default();
    for (n, l) in text.lines().enumerate() {
        let c: Vec<&str> = l.split('#').next().unwrap_or("").split_whitespace().collect();
        let bad = || format!("line {}: {l}\n{HELP}", n + 1);
        let num = |i: usize| c.get(i).and_then(|s| s.parse::<f64>().ok()).filter(|x| x.is_finite()).ok_or_else(bad);
        match c.first().copied() {
            None => {}
            Some("object") => {
                let shape = c.get(9).copied().unwrap_or("box");
                if !["box", "cup", "cyl"].contains(&shape) || c.len() < 9 || p.objs.iter().any(|o| o.id == c[1]) {
                    return Err(bad());
                }
                p.objs.push(Obj { id: c[1].into(), class: c[2].into(), size: [num(3)?, num(4)?, num(5)?], xy: [num(6)? / 1e3, num(7)? / 1e3], yaw: num(8)?, shape: shape.into() });
            }
            Some("move") => {
                let i = p.objs.iter().position(|o| Some(&o.id.as_str()) == c.get(1)).ok_or_else(bad)?;
                if p.moves.iter().any(|m| m.0 == i) {
                    return Err(format!("line {}: one move per object", n + 1));
                }
                p.moves.push((i, [num(2)? / 1e3, num(3)? / 1e3]));
            }
            _ => return Err(bad()),
        }
    }
    if p.moves.is_empty() {
        return Err(format!("no move line\n{HELP}"));
    }
    // 자리끼리 가까우면 어느 물체를 본 것인지 못 가림(옮기는 물체의 옛 · 새 자리 포함)
    let mut at: Vec<(String, [f64; 2])> = p.objs.iter().map(|o| (o.id.clone(), o.xy)).collect();
    at.extend(p.moves.iter().map(|m| (format!("{} (new place)", p.objs[m.0].id), m.1)));
    for (i, a) in at.iter().enumerate() {
        for b in &at[..i] {
            if dist(a.1, b.1) < 2.0 * NEAR {
                return Err(format!("{} and {} are {:.0} mm apart: at least {:.0} mm", a.0, b.0, dist(a.1, b.1) * 1e3, 2e3 * NEAR));
            }
        }
    }
    Ok(p)
}

fn dist(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// 켜 둔 프로그램: 어느 길로 끝나든 끝내기 신호를 보내고(기억 폴더 저장) 기다린다
struct Kid(Child);

impl Kid {
    fn stop(&mut self) {
        if matches!(self.0.try_wait(), Ok(None)) {
            common::sig::interrupt(self.0.id());
            let t = Instant::now();
            while t.elapsed() < Duration::from_secs(70) && matches!(self.0.try_wait(), Ok(None)) {
                std::thread::sleep(Duration::from_millis(100));
            }
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
}

impl Drop for Kid {
    fn drop(&mut self) {
        self.stop();
    }
}

struct Rig {
    me: PathBuf,
    base: String,
    arm: ArmAddr,
    port: u16,
    mem: PathBuf,
    log: PathBuf,
}

impl Rig {
    fn live(&self) -> Result<Kid, String> {
        let log = || std::fs::OpenOptions::new().create(true).append(true).open(&self.log).map_err(|e| format!("{}: {e}", self.log.display()));
        let t0 = std::time::SystemTime::now();
        let mut k = Kid(Command::new(&self.me).args(["live", "--arm", &self.base, "--port", &self.port.to_string(), "--out"]).arg(&self.mem)
            .stdout(log()?).stderr(log()?).stdin(Stdio::null()).spawn().map_err(|e| format!("pam-arm live: {e}"))?);
        // 지도가 장면을 받아 기억 폴더를 쓸 때까지(모델 싣기 포함)
        let view = self.mem.join("view.json");
        for _ in 0..1200 {
            if view.metadata().and_then(|m| m.modified()).is_ok_and(|m| m > t0) {
                return Ok(k);
            }
            if let Ok(Some(st)) = k.0.try_wait() {
                return Err(format!("the live map ended ({st}), see {}", self.log.display()));
            }
            if common::sig::stopped() {
                return Err("stopped".into());
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        Err(format!("the live map did not start in 120 s, see {}", self.log.display()))
    }

    /// 7757 keys 요청 한 줄을 보내고 끝날 때까지 기다린다
    fn sweep(&self, keys: &str) -> Result<(), String> {
        let v: Value = serde_json::from_str(keys).map_err(|e| format!("sweep keys: {e}"))?;
        let end = v["keys"].as_array().and_then(|k| k.last()).and_then(|k| k[0].as_f64()).ok_or("sweep keys: no keys")?;
        let mut s = TcpStream::connect(&self.arm.motion).map_err(|e| format!("motion server {}: {e}", self.arm.motion))?;
        s.set_read_timeout(Some(Duration::from_secs_f64(end + 60.0))).map_err(|e| e.to_string())?;
        s.write_all(format!("{v}\n").as_bytes()).map_err(|e| e.to_string())?;
        let mut l = String::new();
        BufReader::new(s).read_line(&mut l).map_err(|e| format!("sweep answer: {e}"))?;
        match serde_json::from_str::<Value>(&l) {
            Ok(a) if a["ok"] == json!(true) => Ok(()),
            _ => Err(format!("sweep refused: {}", l.trim())),
        }
    }

    fn pick_args(&self, o: &Obj, to: [f64; 2]) -> Vec<String> {
        let mm = |x: f64| format!("{:.1}", x * 1e3);
        let mut a: Vec<String> = vec!["pick-real".into(), mm(o.xy[0]), mm(o.xy[1]), "--shape".into(), o.shape.clone()];
        for (k, x) in ["--l", "--w", "--h"].iter().zip(o.size) {
            a.extend([k.to_string(), x.to_string()]);
        }
        a.extend(["--d".into(), o.size[0].to_string(), "--yaw".into(), o.yaw.to_string(), "--name".into(), o.class.clone(), "--arm".into(), self.base.clone()]);
        a.extend(["--place".into(), mm(to[0]), mm(to[1])]);
        a
    }

    /// 물체 하나를 집어 옮김: (시작, 놓은 시각)
    fn carry(&self, o: &Obj, to: [f64; 2], go: bool) -> Result<(f64, f64), String> {
        let t0 = source::now();
        let mut a = self.pick_args(o, to);
        if go {
            // 다른 물체를 장애물로 두고 집는다
            a.extend(["--mem".into(), self.mem.to_string_lossy().into_owned(), "--go".into()]);
        }
        let r = Command::new(&self.me).args(&a).stdin(Stdio::null()).stderr(Stdio::inherit()).output().map_err(|e| format!("pick-real: {e}"))?;
        let out = String::from_utf8_lossy(&r.stdout);
        if !r.status.success() {
            return Err(format!("{} was not moved: {}", o.id, out.lines().last().unwrap_or("pick-real failed (see above)")));
        }
        let last = out.lines().last().and_then(|l| serde_json::from_str::<Value>(l).ok());
        if go {
            moved_ok(o, last.as_ref())?;
        }
        // 놓고 벌린 순간의 사진 시각. 못 찾으면 명령이 끝난 때
        let dir = last.and_then(|v| v["dir"].as_str().map(PathBuf::from));
        let put = dir.and_then(|d| d.join("placed.png").metadata().ok()?.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs_f64());
        Ok((t0, put.unwrap_or_else(source::now)))
    }
}

/// pick-real 결과 줄({"result": {"Ok": {"held": .., "placed_mm": ..}}, "dir": ..}): 쥐고 놓은 것만 옮김. 집게가 안 쥐었거나 놓지 못했으면 그 까닭과 함께 오류
fn moved_ok(o: &Obj, last: Option<&Value>) -> Result<(), String> {
    let r = last.map(|v| &v["result"]["Ok"]).filter(|r| r.is_object()).ok_or_else(|| format!("{} ({}) was not moved: pick-real gave no result", o.id, o.class))?;
    if r["held"] == true && r["placed_mm"].is_array() {
        return Ok(());
    }
    let dir = last.and_then(|v| v["dir"].as_str()).unwrap_or("?");
    Err(format!("{} ({}) was not moved: the gripper never held it ({}), see {dir}/log.json", o.id, o.class, r["why"].as_str().unwrap_or("no grasp")))
}

/// 옮김 하나의 정답: 물체 번호 · 새 자리 · 시작 · 놓은 시각
struct Done {
    obj: usize,
    to: [f64; 2],
    t0: f64,
    t1: f64,
}

/// start: 첫 훑기를 시작한 시각, lap1: 옮기기 전(첫 바퀴 끝), on: 지도가 다시 켜진 시각(끈 적이 없으면 0)
fn score(p: &Plan, done: &[Done], mem: &Path, start: f64, lap1: f64, on: f64) -> Result<Value, String> {
    let mut w = World::default();
    let evs = read_events(mem)?;
    // 마지막 view.json 에 없는 물체는 옮기기 뒤로 없는 것: 다시 켤 때 못 이어받은 물체는 사라짐 기록이 없다
    let shown: Option<Vec<u64>> = std::fs::read(mem.join("view.json")).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok())
        .and_then(|v| Some(v["objects"].as_array()?.iter().filter_map(|o| o["id"].as_u64()).collect()));
    let snaps: Vec<(f64, World)> = evs.iter().map(|e| {
        w.eat(e);
        if let Some(s) = shown.as_ref().filter(|_| e.t > lap1) {
            w.0.retain(|id, _| s.contains(id));
        }
        (e.t, w.clone())
    }).collect();
    if let Some(s) = &shown {
        w.0.retain(|id, _| s.contains(id));
    }
    // 옮긴 뒤 새 물체로 기록된 번호는 번호가 같아도 이어진 것이 아니다
    let reborn = |id: u64| evs.iter().any(|e| e.id == id && e.ev == "new" && e.t > lap1);
    let near = |w: &World, c: [f64; 2]| w.0.iter().filter(|(_, s)| s.0 && dist(s.1, c) <= NEAR).min_by(|a, b| dist(a.1.1, c).total_cmp(&dist(b.1.1, c))).map(|(id, s)| (*id, s.1));
    let before = snaps.iter().rev().find(|s| s.0 <= lap1).map(|s| s.1.clone()).unwrap_or_default();
    // 끝까지 참이 된 첫 시각
    let since = |t0: f64, f: &dyn Fn(&World) -> bool| {
        f(&w).then(|| {
            let last_bad = snaps.iter().rposition(|s| s.0 > t0 && !f(&s.1));
            match last_bad {
                Some(i) => snaps[i + 1].0,
                None => snaps.iter().find(|s| s.0 >= t0).map_or(t0, |s| if f(&snaps.iter().rev().find(|q| q.0 <= t0).map(|q| q.1.clone()).unwrap_or_default()) { t0 } else { s.0 }),
            }
        })
    };
    let (mut rows, mut truth) = (vec![], vec![]);
    let (mut found, mut same, mut clear, mut lost, mut swapped, mut still) = (0, 0, 0, 0, 0, 0);
    for (i, o) in p.objs.iter().enumerate() {
        let id0 = near(&before, o.xy).map(|x| x.0);
        found += id0.is_some() as usize;
        let first = id0.and_then(|_| snaps.iter().find(|s| near(&s.1, o.xy).is_some())).map(|s| s.0 - start);
        let mut r = json!({"id": o.id, "class": o.class, "map_id": id0, "appear_s": first});
        if let Some(d) = done.iter().find(|d| d.obj == i) {
            truth.push(d.to);
            let from = d.t1.max(on);
            let link = id0.filter(|&id| !reborn(id)).and_then(|id| w.0.get(&id)).filter(|s| s.0 && dist(s.1, d.to) <= NEAR).map(|s| dist(s.1, d.to) * 1e3);
            let gone = near(&w, o.xy).is_none();
            same += link.is_some() as usize;
            clear += (id0.is_some() && gone) as usize;
            r["moved"] = json!({
                "to_mm": d.to.map(|x| x * 1e3), "same_id": link.is_some(), "error_mm": link,
                "seen_there": near(&w, d.to).map(|x| x.0),
                "link_s": link.and(id0).and_then(|id| since(from, &|w: &World| w.0.get(&id).is_some_and(|s| s.0 && dist(s.1, d.to) <= NEAR))).map(|t| t - from),
                "old_cleared": gone, "clear_s": since(from, &|w: &World| near(w, o.xy).is_none()).filter(|_| id0.is_some()).map(|t| t - from)});
        } else {
            truth.push(o.xy);
            if let Some(id) = id0 {
                still += 1;
                let now = near(&w, o.xy).map(|x| x.0);
                let kept = now == Some(id) && !reborn(id);
                lost += now.is_none() as usize;
                swapped += (now.is_some() && !kept) as usize;
                r["still"] = json!({"kept": kept, "map_id_after": now});
            }
        }
        rows.push(r);
    }
    let extra: Vec<Value> = w.0.iter().filter(|(_, s)| s.0 && !truth.iter().any(|c| dist(*c, s.1) <= NEAR)).map(|(id, s)| json!({"map_id": id, "mm": s.1.map(|x| (x * 1e3).round())})).collect();
    let known = done.iter().filter(|d| near(&before, p.objs[d.obj].xy).is_some()).count();
    Ok(json!({"objects": p.objs.len(), "found": found, "moved": done.len(), "moved_known": known, "same_id": same, "old_cleared": clear,
              "still": still, "still_lost": lost, "still_id_changed": swapped, "extra": extra.len(), "extra_at": extra, "rows": rows}))
}

fn print(v: &Value) {
    let s = |x: &Value, u: &str| x.as_f64().map_or("-".into(), |t| format!("{t:.1} {u}"));
    println!("나타남 {} / {} · 옮김 같은 id {} / {} · 옛 자리 지움 {} / {} · 안 옮긴 것 잃음 {} · id 바뀜 {} (/ {}) · 정답에 없는 물체 {}", v["found"], v["objects"], v["same_id"], v["moved_known"], v["old_cleared"], v["moved_known"],
             v["still_lost"], v["still_id_changed"], v["still"], v["extra"]);
    for r in v["rows"].as_array().into_iter().flatten() {
        let m = &r["moved"];
        let tail = if m.is_object() {
            format!("옮김: 같은 id {} · 오차 {} · {} 뒤 · 옛 자리 지움 {} · {} 뒤", m["same_id"], s(&m["error_mm"], "mm"), s(&m["link_s"], "초"), m["old_cleared"], s(&m["clear_s"], "초"))
        } else if r["still"].is_object() {
            format!("그대로: 지킴 {}", r["still"]["kept"])
        } else {
            "첫 바퀴에서 못 찾음".into()
        };
        println!("  {} {} · 지도 id {} · 나타남 {} · {tail}", r["id"].as_str().unwrap_or(""), r["class"].as_str().unwrap_or(""), r["map_id"], s(&r["appear_s"], "초"));
    }
}

/// deskbench 정답 파일(docs/dynamic_bench.md): 팔이 옮긴 시각 · 자리를 채움
fn gt_text(p: &Plan, done: &[Done], lap1: f64) -> String {
    let mut t = format!("desk_z {:.1}\nlap1_end {lap1:.3}\n", kin::DESK_Z * 1e3);
    for o in &p.objs {
        let [a, b, c] = o.size;
        t += &format!("object {} {} {a} {b} {c} {:.1} {:.1} {}\n", o.id, o.class, o.xy[0] * 1e3, o.xy[1] * 1e3, o.yaw);
    }
    for d in done {
        t += &format!("move {} {:.1} {:.1} {} {:.3} {:.3}\n", p.objs[d.obj].id, d.to[0] * 1e3, d.to[1] * 1e3, p.objs[d.obj].yaw, d.t0, d.t1);
    }
    t
}

pub fn run(v: &[String], robot_xml: PathBuf) -> Result<(), String> {
    let file = v.get(1).filter(|a| !a.starts_with('-')).ok_or(HELP)?;
    let opt = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1)).cloned();
    let has = |k: &str| v.iter().any(|a| a == k);
    let p = parse(&std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?)?;
    let off = match opt("--map").as_deref() {
        None | Some("off") => true,
        Some("on") => false,
        Some(x) => return Err(format!("--map {x}: off or on")),
    };
    if off && has("--record") {
        return Err("--record keeps one stream of both laps: use it with --map on".into());
    }
    let base = opt("--arm").unwrap_or_else(|| source::REAL_ARM.into());
    let port = opt("--port").map_or(Ok(8095), |s| s.parse().map_err(|_| "--port: a number"))?;
    // 기본 8095 가 쓰이면 위로 빈 포트(live 에는 고른 포트를 --port 로 넘김)
    let port = common::port::pick("127.0.0.1", port, opt("--port").is_some(), &[])?;
    let out = opt("--out").map_or_else(|| PathBuf::from(format!("data/bench/desk/move_{}", source::now() as u64)), PathBuf::from);
    let mem = out.join("memory");
    if mem.exists() {
        return Err(format!("{} exists: the bench starts from an empty map, give a new --out", mem.display()));
    }
    let rig = Rig { me: std::env::current_exe().map_err(|e| e.to_string())?, arm: ArmAddr::new(&base)?, base, port, log: out.join("live.log"), mem };
    let keys = match opt("--sweep") {
        Some(f) => std::fs::read_to_string(&f).map_err(|e| format!("{f}: {e}"))?,
        None => crate::sweepkeys::run(&["sweep-keys".to_string()], &robot_xml)?,
    };
    if has("--dry") {
        for (i, to) in &p.moves {
            let o = &p.objs[*i];
            rig.carry(o, *to, false)?;
            println!("{} {}: ({:.0}, {:.0}) → ({:.0}, {:.0}) mm, 집기 계획 됨", o.id, o.class, o.xy[0] * 1e3, o.xy[1] * 1e3, to[0] * 1e3, to[1] * 1e3);
        }
        return Ok(());
    }
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    common::sig::install();
    let stop = || if common::sig::stopped() { Err("stopped".to_string()) } else { Ok(()) };

    eprintln!("movebench: 지도 켬({}), http://127.0.0.1:{}/", out.display(), rig.port);
    let mut live = rig.live()?;
    let mut rec = has("--record").then(|| Command::new(&rig.me).args(["--live", "--arm", &rig.base, "--depth", "cam", "--out"]).arg(out.join("stream.mmf")).stdout(Stdio::null()).stderr(Stdio::null()).spawn().map(Kid))
        .transpose().map_err(|e| format!("--record: {e}"))?;
    let start = source::now();
    eprintln!("movebench: 훑기 1");
    rig.sweep(&keys)?;
    std::thread::sleep(Duration::from_secs(SETTLE_S));
    stop()?;
    let lap1 = source::now();
    if off {
        eprintln!("movebench: 지도 끔");
        live.stop();
    }
    let mut done: Vec<Done> = vec![];
    for &(i, to) in &p.moves {
        stop()?;
        eprintln!("movebench: {} 옮김", p.objs[i].id);
        let (t0, t1) = rig.carry(&p.objs[i], to, true)?;
        done.push(Done { obj: i, to, t0, t1 });
    }
    let mut on = 0.0;
    if off {
        eprintln!("movebench: 지도 다시 켬");
        live = rig.live()?;
        on = source::now();
    }
    stop()?;
    eprintln!("movebench: 훑기 2");
    rig.sweep(&keys)?;
    std::thread::sleep(Duration::from_secs(SETTLE_S));
    live.stop();
    if let Some(r) = &mut rec {
        r.stop();
    }
    std::fs::write(out.join("gt.txt"), gt_text(&p, &done, lap1)).map_err(|e| e.to_string())?;
    let mut j = score(&p, &done, &rig.mem, start, lap1, on)?;
    (j["map"], j["plan"], j["t"], j["arm"]) = (json!(if off { "off" } else { "on" }), json!(file), json!(start), json!(rig.base));
    print(&j);
    std::fs::write(out.join("score.json"), serde_json::to_string_pretty(&j).unwrap()).map_err(|e| e.to_string())?;
    println!("{}", out.join("score.json").display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLAN: &str = "object a cap 34 34 13 200 0 0 cup\nobject b box 30 40 20 300 150 0 # 그대로\nmove a 200 -150\n";

    #[test]
    fn plan_reads_and_refuses_close_places() {
        let p = parse(PLAN).unwrap();
        assert_eq!((p.objs.len(), p.objs[0].shape.as_str(), p.moves[0]), (2, "cup", (0, [0.2, -0.15])));
        assert!(parse("object a cap 34 34 13 200 0 0\nmove a 240 0").unwrap_err().contains("apart"));
        assert!(parse("move a 1 2").is_err() && parse("object a cap 1 1 1 0 0 0").is_err());
    }

    fn scored(events: &str, name: &str) -> Value {
        let d = std::env::temp_dir().join(format!("pam_movebench_{name}_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("events.jsonl"), events).unwrap();
        let v = score(&parse(PLAN).unwrap(), &[Done { obj: 0, to: [0.2, -0.15], t0: 21.0, t1: 25.0 }], &d, 10.0, 20.0, 0.0).unwrap();
        std::fs::remove_dir_all(&d).unwrap();
        v
    }
    const LAP1: &str = "{\"ev\":\"new\",\"id\":1,\"pos\":[0.2,0.0,0.0],\"t\":12}\n{\"ev\":\"new\",\"id\":2,\"pos\":[0.3,0.15,0.0],\"t\":14}\n";

    #[test]
    fn same_id_at_the_new_place() {
        let v = scored(&format!("{LAP1}{{\"ev\":\"moved\",\"id\":1,\"pos\":[0.2,-0.14,0.0],\"t\":28}}\n"), "same");
        assert_eq!([&v["found"], &v["same_id"], &v["old_cleared"], &v["still_lost"], &v["extra"]].map(|x| x.as_u64()), [Some(2), Some(1), Some(1), Some(0), Some(0)]);
        let m = &v["rows"][0]["moved"];
        assert!((m["error_mm"].as_f64().unwrap() - 10.0).abs() < 1e-6 && m["link_s"] == json!(3.0) && m["clear_s"] == json!(3.0), "{v}");
        assert_eq!(v["rows"][0]["appear_s"], json!(2.0));
    }

    #[test]
    fn a_reused_id_is_not_the_same_object() {
        // 다시 켠 지도가 1 번을 잃고 새 물체에 같은 번호를 줌
        let v = scored(&format!("{LAP1}{{\"ev\":\"new\",\"id\":1,\"pos\":[0.2,-0.15,0.0],\"t\":28}}\n"), "reused");
        assert_eq!((v["same_id"].as_u64(), v["rows"][0]["moved"]["link_s"].clone(), v["old_cleared"].as_u64()), (Some(0), Value::Null, Some(1)), "{v}");
    }

    #[test]
    fn ghost_new_id_and_lost_object_count() {
        // 옛 자리에 남고, 새 자리에는 새 id, 안 옮긴 물체는 사라지고, 엉뚱한 물체가 생김
        let v = scored(&format!("{LAP1}{{\"ev\":\"new\",\"id\":3,\"pos\":[0.2,-0.15,0.0],\"t\":28}}\n{{\"ev\":\"gone\",\"id\":2,\"pos\":[0.3,0.15,0.0],\"t\":29}}\n{{\"ev\":\"new\",\"id\":4,\"pos\":[0.4,0.3,0.1],\"t\":30}}\n"), "ghost");
        assert_eq!([&v["same_id"], &v["old_cleared"], &v["still_lost"], &v["extra"]].map(|x| x.as_u64()), [Some(0), Some(0), Some(1), Some(2)], "{v}");
        assert_eq!((v["rows"][0]["moved"]["seen_there"].clone(), v["rows"][0]["moved"]["link_s"].clone()), (json!(3), Value::Null));
    }

    #[test]
    fn a_pick_that_never_held_fails_the_run() {
        let o = parse(PLAN).unwrap().objs[0].clone();
        let ok = json!({"result": {"Ok": {"held": true, "grip_ticks": 1600, "placed_mm": [200.0, -150.0]}}, "dir": "data/real/1"});
        assert!(moved_ok(&o, Some(&ok)).is_ok());
        let miss = json!({"result": {"Ok": {"back_to_start": true, "error": true, "held": false, "why": "계획 실패: \"collision\""}}, "dir": "data/real/2"});
        let e = moved_ok(&o, Some(&miss)).unwrap_err();
        assert!(e.contains("never held") && e.contains("collision") && e.contains("data/real/2/log.json"), "{e}");
        assert!(moved_ok(&o, None).is_err());
    }
}
