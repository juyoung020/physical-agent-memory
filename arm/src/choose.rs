//! 집는 방법 고르기: 학습한 정책과 물체의 면에서 셈한 물기(`pam-arm move` 의 후보)를 팔을 움직이기 전에 물리에서 해 보고, 가장 자주 되는 것을 답한다.
//!
//! 물체의 실제 자리가 지도와 몇 mm · 몇 도 다르고 무게 · 마찰 · 서보도 조금씩 다른 세계([`phys::perturbations`])마다 한 판씩 돌려, 들고 흔든 뒤에도 쥐고 있으면 된 판이다.
//! 팔이 집기를 시작할 자세([`crate::rlpick::HOME`])로 가는 동안 따로 스레드에서 돌아, 도착하면 대개 답이 나와 있다.
use crate::act::Obj;
use crate::moveto::{Way, solid};
use crate::rlpick::{HOME, Pick};
use crate::source::{model_q, ticks};
use crate::trial::Trial;
use crate::{phys, sim};
use kin::{Robot, V3};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// 방법마다 돌려 보는 세계 수
const WORLDS: usize = 6;
/// 팔이 와서 기다리고 있으면 이만큼 돌아 여섯에 다섯은 된 것에서 멈춘다: 조금 더 나은 것을 찾는 데는 몇 초가 든다
const SURE: usize = 4;
/// 물리에서 해 보는 물기 후보 수: 손 기울기마다 가장 나은 것부터
const BITES: usize = 10;
/// 한꺼번에 도는 판 수
const THREADS: usize = 8;
/// 정책 한 판의 시간 한계(s, 물리 시계). 든 판은 대개 2 초 안에 끝난다
const SECS: f64 = 3.5;
/// 흔든 뒤 물체가 이만큼(m) 떠 있어야 든 것이고, 다른 물체는 이만큼까지만 움직여야 한다
const UP: f64 = 0.025;
const HIT: f64 = 0.01;
/// 집는 물체와 손이 오는 길에서 이만큼(m) 안에 있는 물체를 물리에 넣는다
const NEAR: f64 = 0.06;
/// 놓은 뒤: 세로축이 이보다(코사인, 10°) 서 있고, 바닥이 놓을 면에서 · 가운데가 놓을 자리에서 이만큼(m) 안이면 선 것이다
const STANDS: (f64, f64, f64) = (0.985, 0.012, 0.03);
/// 든 뒤 옮기듯 흔드는 폭(틱): 회전, 어깨
const SWING: (f64, f64) = (200.0, 100.0);

/// 집는 방법 하나
#[derive(Clone)]
pub(crate) enum How {
    /// 학습한 정책
    Policy,
    /// 물체를 무는 경유점(앞 자세 · 내리기 · 닫기 · 머물기 · 들기)과, 닫을 때 물체가 고정 턱 쪽으로 밀리는 만큼
    Bite(Vec<Way>, V3),
}

/// 물리에서 해 본 방법 하나
#[derive(Clone)]
pub(crate) struct Tried {
    pub(crate) name: String,
    pub(crate) how: How,
    /// 끝까지 된 판(놓을 거면 놓은 자리에 선 것까지) · 옮길 때까지 쥐고 있던 판 · 끝난 판
    pub(crate) ok: usize,
    pub(crate) held: usize,
    pub(crate) of: usize,
    /// 끝난 판마다 본 것
    pub(crate) plays: Vec<Play>,
}
impl Tried {
    fn new(name: String, how: How) -> Tried {
        Tried { name, how, ok: 0, held: 0, of: 0, plays: vec![] }
    }
    /// 쥐는 데는 되었는데 놓으러 갈 길이 없던 판: 놓을 자리가 막힌 것이지 집는 방법이 나쁜 것이 아니다
    fn stuck(&self) -> usize {
        self.plays.iter().filter(|p| p.held && p.why == Some(NO_ROOM)).count()
    }
    /// 반 넘게 되나
    fn works(&self) -> bool {
        2 * (self.ok + self.stuck()) > self.of
    }
    /// 답에 적을 것: 된 판, 안 된 까닭마다 판 수, 든 높이와 옆 물체가 밀린 거리(mm, 가장 작은 것 · 큰 것)
    fn note(&self, names: &[String]) -> Value {
        let mut missed = std::collections::BTreeMap::<&str, usize>::new();
        self.plays.iter().filter_map(|p| p.why).for_each(|w| *missed.entry(w).or_default() += 1);
        let ends = |f: fn(&Play) -> f64| self.plays.iter().map(f).fold([f64::MAX, f64::MIN], |r, x| [r[0].min(x), r[1].max(x)]).map(|x| (x * 1e3).round());
        let mut v = json!({"by": self.name, "ok": self.ok, "held": self.held, "of": self.of, "missed": missed, "lifted_mm": ends(|p| p.rise), "shoved_mm": ends(|p| p.shove)});
        if let Some(p) = self.plays.iter().filter(|p| p.shove > HIT).max_by(|a, b| a.shove.total_cmp(&b.shove)) {
            v["shoved"] = json!(names.get(p.who));
        }
        v
    }
}

/// 물리의 한 판에서 본 것
#[derive(Clone, Default, Debug)]
pub(crate) struct Play {
    /// 옮길 때까지 쥐고 있었나 · 끝까지 되었나
    pub(crate) held: bool,
    pub(crate) ok: bool,
    /// 집어 든 높이(m), 그때까지 가장 많이 밀린 옆 물체와 그 거리(m)
    rise: f64,
    shove: f64,
    who: usize,
    /// 안 된 까닭
    why: Option<&'static str>,
}
const NO_LIFT: &str = "not lifted";
const NO_ROOM: &str = "no way to the place it goes";
const DROPPED: &str = "lost on the way";
const PUSHED: &str = "pushed a neighbour";
const FELL: &str = "does not stand there";

/// 무엇을 집나
pub(crate) struct Ask {
    pub(crate) robot: Robot,
    pub(crate) xml: PathBuf,
    pub(crate) objs: Vec<Obj>,
    pub(crate) id: u64,
    /// 집기를 시작할 자세(틱)
    pub(crate) from: [f64; 6],
    /// 켤 정책. 정책이 배운 자리 밖이면 None
    pub(crate) pick: Option<Pick>,
    /// 놓는 데 쓰는 물체들: 집는 물체에서 멀어도 물리에 넣는다
    pub(crate) onto: Vec<u64>,
    /// 이어서 놓을 거면 놓고 물러날 때까지의 길. 없으면 흔들어 본다
    pub(crate) carry: Option<Carry>,
}

/// (문 순간의 관절, 든 뒤의 관절, 문 때 밀린 만큼) → 놓고 물러날 때까지의 경유점, 물체의 바닥 가운데가 갈 자리. 길이 없으면 None: 못 집은 것과 같게 친다
pub(crate) type Carry = Box<dyn Fn(&[f64; 6], &[f64; 6], V3) -> Option<(Vec<Way>, V3)> + Send + Sync>;

#[derive(Default)]
struct Board {
    rows: Vec<Tried>,
    /// 물리에 넣은 물체들(물리의 번호 차례)
    names: Vec<String>,
    /// 방법마다 시작한 판 수
    begun: Vec<usize>,
    /// 물기 후보를 아직 셈하고 있다
    loading: bool,
    /// 다 돌았거나 더 볼 것이 없다
    over: bool,
    /// 방법을 셈하고 물리 장면을 차리는 데 든 시간, 끝날 때까지의 시간(ms)
    ready_ms: f64,
    ms: f64,
}
type Shared = Arc<(Mutex<Board>, Condvar)>;

impl Board {
    /// 이 방법을 더 돌려 볼 만한가: 다 돌지 않았고, 남은 판이 모두 되면 이미 다 돈 것보다 나아지나
    fn open(&self, h: usize) -> bool {
        let top = self.rows.iter().filter(|r| r.of == WORLDS).map(|r| r.ok).max().unwrap_or(0);
        self.begun[h] < WORLDS && WORLDS + self.rows[h].ok > top + self.rows[h].of
    }
    /// 더 기다리지 않아도 되나: SURE 판을 모두 된 방법이 있거나, 여섯에 다섯은 된 방법이 있고 그보다 나을 만한 것이 없다.
    /// 놓친 적 없는 것이 아직 도는데 여섯에 다섯으로 답하면, 정책이 물기 후보를 셈하는 것보다 먼저 끝날 때마다 덜 되는 것을 고른다
    fn sure(&self) -> bool {
        let up = |r: &Tried| r.ok + r.stuck();
        let hope = self.loading || (0..self.rows.len()).any(|h| self.rows[h].of < SURE && up(&self.rows[h]) == self.rows[h].of && (self.open(h) || self.begun[h] > self.rows[h].of));
        self.rows.iter().any(|r| r.of >= SURE && (up(r) == r.of || !hope && 6 * up(r) >= 5 * r.of))
    }
    /// 도는 판도 더 볼 것도 없나
    fn idle(&self) -> bool {
        !self.loading && (0..self.rows.len()).all(|h| !self.open(h) && self.rows[h].of == self.begun[h])
    }
    /// 다음에 돌릴 판(방법, 세계): 덜 놓친 것부터, SURE 판이 아직 도는 것은 나중에(그 답을 보고 나서), 정책 먼저, 이미 많이 돈 것 먼저
    fn next(&mut self) -> Option<(usize, usize)> {
        if self.over {
            return None;
        }
        let key = |h: &usize| (self.rows[*h].of - self.rows[*h].ok, self.begun[*h] >= SURE && self.rows[*h].of < SURE, usize::from(!matches!(self.rows[*h].how, How::Policy)), WORLDS - self.begun[*h], *h);
        let h = (0..self.rows.len()).filter(|&h| self.open(h)).min_by_key(key)?;
        self.begun[h] += 1;
        Some((h, self.begun[h] - 1))
    }
    fn done(&mut self, h: usize, p: Play, ms: f64) {
        let r = &mut self.rows[h];
        (r.ok, r.held, r.of) = (r.ok + usize::from(p.ok), r.held + usize::from(p.held), r.of + 1);
        r.plays.push(p);
        // 하나가 모두 되면 더 나은 것은 없다
        let won = r.ok == WORLDS;
        self.over |= won || self.idle();
        if self.over && self.ms == 0.0 {
            self.ms = ms;
        }
    }
    /// 좋은 것부터: 반 넘게 되는 것(놓을 자리가 막혔으면 쥐기까지), 해 보지 못한 것, 잘 안 되는 것. 그 안에서는 끝까지 된 몫, 비기면 옮길 때까지 쥔 몫, 그다음은 정책, 셈한 차례
    fn best(&self) -> Vec<Tried> {
        let mut v = self.rows.clone();
        let rate = |r: &Tried| {
            let part = (r.ok as f64 + 0.5 * r.stuck() as f64 + 0.01 * r.held as f64 + 0.5) / (r.of as f64 + 1.0);
            part + if r.works() { 2.0 } else if r.of == 0 { 1.0 } else { 0.0 }
        };
        v.sort_by(|a, b| rate(b).total_cmp(&rate(a)));
        v
    }
}

/// 돌고 있는 고르기. 버리면 남은 판을 그만둔다
pub(crate) struct Choosing(Shared);
impl Drop for Choosing {
    fn drop(&mut self) {
        self.0.0.lock().unwrap().over = true;
        self.0.1.notify_all();
    }
}

impl Choosing {
    pub(crate) fn start(a: Ask) -> Choosing {
        let s: Shared = Default::default();
        let mine = s.clone();
        std::thread::spawn(move || {
            let t0 = Instant::now();
            let n = std::thread::available_parallelism().map_or(4, |n| n.get()).saturating_sub(2).clamp(1, THREADS);
            let pool = rayon::ThreadPoolBuilder::new().num_threads(n).start_handler(|_| low_priority()).build().map_err(|e| e.to_string());
            if let Err(e) = pool.and_then(|p| p.install(|| work(&a, &mine, t0))) {
                eprintln!("choose: {e}");
            }
            let mut b = mine.0.lock().unwrap();
            b.over = true;
            mine.1.notify_all();
        });
        Choosing(s)
    }
    /// wait 만큼 기다려 지금까지 본 것 가운데 좋은 것부터, 그리고 적어 둘 것. 그때까지 반 넘게 되는 것이 없으면 나올 때까지 많아야 두 배 기다린다:
    /// 물리에서 안 되던 것으로 집으면 헛집거나 옆 물체를 치고, 다시 집는 데 더 오래 걸린다
    pub(crate) fn wait(&self, wait: Duration) -> (Vec<Tried>, Value) {
        // 놓을 자리가 막혀 있으면 어떤 방법도 끝까지는 안 된다: 잘 쥐는 것이 나오면 더 기다리지 않는다
        let good = |b: &Board| b.rows.iter().any(Tried::works);
        let sure = Board::sure;
        let b = self.0.0.lock().unwrap();
        let (b, _) = self.0.1.wait_timeout_while(b, wait, |b| !b.over && !sure(b)).unwrap();
        let (b, _) = self.0.1.wait_timeout_while(b, wait, |b| !b.over && !good(b)).unwrap();
        let v = b.best();
        let note = json!({"tried": v.iter().filter(|r| r.of > 0).take(4).map(|r| format!("{} {}/{}", r.name, r.ok, r.of)).collect::<Vec<_>>(), "worlds": v.iter().filter(|r| r.of > 0).take(4).map(|r| r.note(&b.names)).collect::<Vec<_>>(), "ready_ms": b.ready_ms.round(), "ms": b.ms.round()});
        (v, note)
    }
}

fn work(a: &Ask, s: &Shared, t0: Instant) -> Result<(), String> {
    let home = a.from;
    let o = a.objs.iter().find(|o| o.id == a.id).ok_or("no such object")?;
    let off = kin::load(&a.xml).and_then(|mut r| r.apply_calib(&crate::calib::default_path()).map(|_| r.joint_offset))?;
    let mut b = s.0.lock().unwrap();
    b.loading = true;
    if a.pick.is_some() {
        b.rows.push(Tried::new("policy".into(), How::Policy));
        b.begun.push(0);
    }
    drop(b);
    // 집는 물체가 0 번
    let mut sc = sim::empty_scene();
    let tip = a.robot.tcp(&model_q(&a.robot, &home)).p;
    let all: Vec<&Obj> = std::iter::once(o).chain(a.objs.iter().filter(|b| b.id != a.id && !solid::sheet(b) && (a.onto.contains(&b.id) || in_the_way(o, b, [tip[0], tip[1]])))).collect();
    solid::solid(o, "target").ok_or("the map has no shape of this object yet")?;
    let (all, objs): (Vec<&Obj>, Vec<sim::MeshObj>) = all.par_iter().filter_map(|b| Some((*b, solid::solid(b, &b.name)?))).unzip();
    sc.objs = objs;
    s.0.lock().unwrap().names = all.iter().map(|o| format!("O{} {}", o.id, o.name)).collect();
    let mut hulls = phys::hulls(&sc);
    (1..all.len()).filter(|&i| apart(o, all[i]) && !a.onto.contains(&all[i].id)).for_each(|i| hulls.lump(i));
    let model = phys::Model::from_hulls(&a.xml, &sc, &hulls, None)?;
    let set = phys::perturbations(WORLDS, o.c[1].atan2(o.c[0]));
    let models: Vec<phys::Model> = set.iter().map(|p| model.perturbed(0, p)).collect::<Result<_, _>>()?;
    s.0.lock().unwrap().ready_ms = t0.elapsed().as_secs_f64() * 1e3;
    std::thread::scope(|sc| {
        sc.spawn(|| {
            low_priority();
            if let Err(e) = bites(a, o, &home, s) {
                eprintln!("choose: {e}");
            }
            let mut b = s.0.lock().unwrap();
            b.loading = false;
            b.over |= b.idle();
            s.1.notify_all();
        });
        for _ in 0..rayon::current_num_threads() {
            sc.spawn(|| {
                low_priority();
                let mut b = s.0.lock().unwrap();
                while !b.over {
                    let Some((h, w)) = b.next() else {
                        if !b.loading {
                            break;
                        }
                        b = s.1.wait(b).unwrap();
                        continue;
                    };
                    let how = b.rows[h].how.clone();
                    drop(b);
                    let ok = one(&models[w], &home, off, Some((0, set[w].dxy, set[w].yaw)), &how, a).unwrap_or_default();
                    b = s.0.lock().unwrap();
                    b.done(h, ok, t0.elapsed().as_secs_f64() * 1e3);
                    s.1.notify_all();
                }
            });
        }
    });
    Ok(())
}

/// 손이 집기를 시작할 자리(tip)에서 물체 o 로 가고 거기서 집어 흔드는 동안 닿을 수 있는 물체인가
fn in_the_way(o: &Obj, b: &Obj, tip: [f64; 2]) -> bool {
    let round = |o: &Obj| 0.5 * o.len.hypot(o.wid);
    let (d, v) = ([o.c[0] - tip[0], o.c[1] - tip[1]], [b.c[0] - tip[0], b.c[1] - tip[1]]);
    let t = ((v[0] * d[0] + v[1] * d[1]) / (d[0] * d[0] + d[1] * d[1]).max(1e-9)).clamp(0.0, 1.0);
    (v[0] - t * d[0]).hypot(v[1] - t * d[1]) - round(b) - round(o) < NEAR
}

/// 위에서 본 두 물체 사이에 곧은 틈이 있나: 위아래로 포개지거나 하나가 다른 것 안에 있지 않다
fn apart(a: &Obj, b: &Obj) -> bool {
    let (a, b) = (solid::faces(a), solid::faces(b));
    let ends = |f: &[[V3; 3]], u: (f64, f64)| f.iter().flatten().map(|p| p[0] * u.1 + p[1] * u.0).fold((f64::MAX, f64::MIN), |r, x| (r.0.min(x), r.1.max(x)));
    (0..36).map(|k| (k as f64 * std::f64::consts::PI / 36.0).sin_cos()).any(|u| {
        let (a, b) = (ends(&a, u), ends(&b, u));
        a.1 < b.0 || b.1 < a.0
    })
}

/// 이 스레드를 낮은 우선순위로: 같은 PC 의 서보 서버와 지도가 먼저다
#[cfg(target_os = "linux")]
fn low_priority() {
    unsafe extern "C" {
        fn nice(inc: std::ffi::c_int) -> std::ffi::c_int;
    }
    // 리눅스에서는 부른 스레드만 바뀐다
    unsafe { nice(5) };
}
#[cfg(not(target_os = "linux"))]
fn low_priority() {}

/// 물리에서 한 판: 옮길(놓을 데가 없거나 놓으러 갈 길이 막혔으면 흔들) 때까지 쥐고 있나, 놓은 자리에 서 있나(놓을 데가 없으면 쥔 것과 같다)
pub(crate) fn one(m: &phys::Model, home: &[f64; 6], off: [f64; 6], shift: Option<(usize, [f64; 2], f64)>, how: &How, a: &Ask) -> Result<Play, String> {
    let mut t = Trial::new(m, home, off, shift)?;
    let (bite, slid) = match how {
        How::Policy => (t.policy(&mut a.pick.clone().ok_or("no policy")?, SECS)?, [0.0; 3]),
        How::Bite(w, slid) => {
            let (shut, lift) = w.split_at(w.len() - 1);
            t.keys(shut, true)?;
            let at = t.read()?;
            let ok = t.arm.gripped();
            // 헛물었으면 들어 볼 것도 없다
            if ok {
                t.keys(lift, false)?;
            }
            (ok.then_some(at), *slid)
        }
    };
    // 옆 물체는 집어 드는 동안만 본다: 놓으러 가는 길은 지도와 따로 견준다
    let far = (1..t.ps.objects()).map(|i| (i, t.ps.moved(i))).max_by(|a, b| a.1.total_cmp(&b.1));
    let (who, shove) = far.map_or((0, 0.0), |f| f);
    let mut p = Play { rise: t.ps.rise(0), shove, who, ..Default::default() };
    let Some(bite) = bite.filter(|_| p.rise >= UP) else { return Ok(Play { why: Some(NO_LIFT), ..p }) };
    let clean = shove < HIT;
    let q = t.read()?;
    let to = |s: f64| ("swing", [q[0] + s * SWING.0, q[1] - SWING.1, q[2], q[3], q[4], kin::GRIP_TICK0]);
    let way = a.carry.as_ref().map(|f| f(&bite, &q, slid));
    // 놓으러 갈 길이 없어도 잘 쥐는지는 흔들어 본다
    let no_room = matches!(way, Some(None));
    let (way, goal) = way.flatten().map_or((vec![to(1.0), to(-1.0)], None), |x| (x.0, Some(x.1)));
    let low = way.iter().position(|w| w.0 == "lower").unwrap_or(way.len());
    t.keys(&way[..low], false)?;
    let shut = crate::held::shut_empty(t.read()?[5]);
    p.held = t.arm.holds() && !shut && t.ps.rise(0) > UP;
    p.why = match () {
        _ if !p.held => Some(DROPPED),
        _ if !clean => Some(PUSHED),
        _ if no_room => Some(NO_ROOM),
        _ => None,
    };
    let (Some(goal), None) = (goal, p.why) else { return Ok(Play { ok: p.why.is_none(), ..p }) };
    // 턱이 물체에서 떨어지면 된다: 끝까지 물러나는 것은 돌리지 않는다
    let off = way.iter().position(|w| w.0 == "open").map_or(way.len(), |k| (k + 3).min(way.len()));
    t.keys(&way[low..off], false)?;
    let o = a.objs.iter().find(|o| o.id == a.id).ok_or("no such object")?;
    let d = shift.map_or([0.0; 2], |s| s.1);
    let m = t.ps.deltas()[0].ok_or("the object is fixed")?;
    let c = [o.c[0] + d[0], o.c[1] + d[1], o.bottom];
    let foot: V3 = std::array::from_fn(|i| (0..3).map(|j| m[3 * i + j] * c[j]).sum::<f64>() + m[9 + i]);
    let ok = m[8] > STANDS.0 && (foot[2] - goal[2]).abs() < STANDS.1 && (foot[0] - goal[0]).hypot(foot[1] - goal[1]) < STANDS.2;
    Ok(Play { ok, why: (!ok).then_some(FELL), ..p })
}

/// 물체의 면에서 셈한 물기 가운데 길이 막히지 않는 것, 좋은 것부터 판에 올린다
fn bites(a: &Ask, o: &Obj, home: &[f64; 6], s: &Shared) -> Result<(), String> {
    let (jm, _) = crate::drive::jaw_cached(&a.xml, &crate::calib::default_path(), Path::new("data/cache"))?;
    let me = solid::solid(o, "target").ok_or("the map has no shape of this object yet")?;
    let mut check = crate::rl::Check::wide(&a.robot, &a.xml, &a.objs, THREADS)?;
    check.target(a.id);
    let seed = model_q(&a.robot, &crate::moveto::HOVER);
    // 긴 물체는 가운데 토막부터, 거기서 못 물면 나머지
    let mut cuts = solid::slices(o, &me);
    let mid = cuts.remove(cuts.len() / 2);
    // 놓으러 갈 길이 없는 물기
    let mut stuck: Vec<(String, Vec<Way>, V3)> = vec![];
    for (last, cuts) in [(false, vec![mid]), (true, cuts)] {
        let mut out: Vec<(f64, String, Vec<Way>, V3)> = cuts
            .par_iter()
            .flat_map_iter(|m| crate::drive::grasps_of(m, &a.robot, &jm, &seed, PER_TILT, &TILTS).0)
            .filter_map(|c| {
                let mut w = crate::moveto::ways(&a.robot, &c, o.c, o.c, 0.0)?;
                w.truncate(5);
                let slid = crate::moveto::slide(&c).unwrap_or([0.0; 3]);
                let (askew, off) = crate::moveto::askew(&c, o);
                let cost = crate::moveto::effort(home, &w) + askew / 5.0 + off * 100.0;
                Some((cost, format!("{} {:.0}°", c["kind"].as_str().unwrap_or("bite"), c["tilt_deg"].as_f64().unwrap_or(0.0)), w, slid))
            })
            .collect();
        out.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut far: Vec<(String, Vec<Way>, V3)> = vec![];
        // 비슷한 손 자세는 하나만
        let near = |w: &[Way], v: &[Way]| (0..5).all(|j| (v[v.len() - 4].1[j] - w[1].1[j]).abs() < 90.0);
        // 길 검사는 하나에 16 ms 라 몇 후보씩 한꺼번에 한다. 고르는 차례는 하나씩 볼 때와 같다
        for some in out.chunks(THREADS) {
            if far.len() == BITES || far.is_empty() && stuck.len() >= BITES {
                break;
            }
            let some: Vec<_> = some.iter().filter(|(_, _, w, _)| !far.iter().chain(&stuck).any(|y| near(w, &y.1))).collect();
            // 바로 가는 길, 그 길이 물체를 치면 손을 든 채 돌린 뒤 내려가는 길
            let ways: Vec<Vec<Way>> = some.iter().flat_map(|(_, _, w, _)| {
                let p = w[0].1;
                let over = ("over", [p[0], crate::moveto::UP[1], crate::moveto::UP[2], crate::moveto::UP[3], p[4], p[5]]);
                [w.clone(), [vec![over], w.clone()].concat()]
            }).collect();
            let ok = check.clear(&a.robot, &ways.iter().map(|w| std::iter::once(("start", *home)).chain(w[..w.len() - 3].iter().copied()).collect()).collect::<Vec<_>>());
            for (k, (_, name, w, slid)) in some.into_iter().enumerate() {
                if far.len() == BITES || far.is_empty() && stuck.len() >= BITES || far.iter().chain(&stuck).any(|y| near(w, &y.1)) {
                    continue;
                }
                let Some(w) = (2 * k..2 * k + 2).find(|&i| ok[i]).map(|i| ways[i].clone()) else { continue };
                let fits = a.carry.as_ref().is_none_or(|f| f(&w[w.len() - 2].1, &w[w.len() - 1].1, *slid).is_some());
                if fits { &mut far } else { &mut stuck }.push((name.clone(), w, *slid));
            }
        }
        // 어떻게 쥐어도 놓으러 갈 길이 없으면 놓을 자리가 막힌 것이다: 그래도 잘 쥐는 것을 고른다
        if last && far.is_empty() && s.0.lock().unwrap().rows.iter().all(|r| matches!(r.how, How::Policy)) {
            far = std::mem::take(&mut stuck);
        }
        let mut b = s.0.lock().unwrap();
        b.begun.extend(far.iter().map(|_| 0));
        let mut names: Vec<String> = b.rows.iter().map(|r| r.name.clone()).collect();
        b.rows.extend(far.into_iter().map(|(name, w, d)| Tried::new(other(&mut names, name), How::Bite(w, d))));
        s.1.notify_all();
        if b.over || b.rows.iter().any(|r| matches!(r.how, How::Bite(..))) {
            break;
        }
    }
    Ok(())
}
/// 같은 이름이 있으면 몇째인지 붙인다: 놓친 뒤에는 이름으로 뺀다
fn other(names: &mut Vec<String>, name: String) -> String {
    let n = names.iter().filter(|x| **x == name || x.strip_prefix(&name).is_some_and(|r| r.starts_with(" #"))).count();
    names.push(if n == 0 { name } else { format!("{name} #{}", n + 1) });
    names.last().unwrap().clone()
}
/// 손을 이만큼(도) 기울여 본다. 받침대에서 28 cm 넘게 먼 물체 위에는 50° 는 기울여야 물러선 자세가 닿는다
const TILTS: [f64; 5] = [50.0, 35.0, 22.0, 10.0, 0.0];
/// 기울기마다 볼 물기 후보
const PER_TILT: usize = 12;

/// 고른 것을 재는 세계 n 개: 고를 때의 세계([`WORLDS`] 개)와 하나도 같지 않다. 같은 판에서 고르고 재면 운 좋게 된 방법이 실력으로 보인다.
/// `perturbations` 는 씨앗이 하나라 개수가 같으면 같은 세계를 낸다: 늘 다른 개수로 뽑은 것의 앞쪽을 쓴다
fn unseen(n: usize, bearing: f64) -> Vec<phys::Perturb> {
    let mut v = phys::perturbations(n + 10 * WORLDS, bearing);
    v.truncate(n);
    v
}

/// `rl bench --choose`: 장면마다 고른 방법과 정책만을, 고를 때와 다른 세계들에서 견준다
pub(crate) fn bench(scenes: &[crate::rlbench::Job], net: &[u8], xml: &Path, near: usize, then: Option<&str>, out: Option<&String>) -> Result<Value, String> {
    let mut robot = kin::load(xml)?;
    robot.limits[4] = kin::ROLL;
    robot.apply_calib(&crate::calib::default_path())?;
    let off = robot.joint_offset;
    let robot = robot.in_model();
    let vol = robot.arm_volume(&xml.parent().unwrap_or(Path::new(".")).join("assets"), -0.012, &["base"])?;
    let home = ticks(&robot, &HOME);
    let (mut rows, mut sum, mut ms) = (vec![], [0usize; 3], vec![]);
    for s in scenes {
        let objs = s.objs()?;
        let o = objs.first().ok_or("no object in the scene")?;
        let pick = Pick::new(net, robot.clone(), vol.clone(), &objs, o.id).ok();
        let ask = || -> Result<Ask, String> {
            let (carry, onto) = then.map(|t| crate::seq::then(t, &robot, xml, &objs)).transpose()?.map_or((None, vec![]), |x| (Some(x.0), x.1));
            Ok(Ask { from: home, robot: robot.clone(), xml: xml.into(), objs: objs.clone(), id: o.id, pick: pick.clone(), onto, carry })
        };
        let a = ask()?;
        let t0 = Instant::now();
        let c = Choosing::start(ask()?);
        let (v, note) = c.wait(Duration::from_secs(60));
        // note 의 ms 는 판을 다 돈 때만 있다: 답이 나온 때까지를 잰다
        ms.push((t0.elapsed().as_secs_f64() * 1e3).round());
        let mut sc = sim::empty_scene();
        sc.objs = objs.iter().filter(|b| b.id == o.id || !solid::sheet(b)).filter_map(|b| solid::solid(b, &b.name)).collect();
        let model = phys::Model::new(xml, &sc)?;
        let worlds = unseen(near, o.c[1].atan2(o.c[0])).into_iter().map(|p| Ok((model.perturbed(0, &p)?, p))).collect::<Result<Vec<_>, String>>()?;
        // 차리지 못한 세계는 오류고, 돌다가 선 판(서보가 막힘)은 못 든 판이다
        let count = |how: &How| -> Result<usize, String> {
            let run = |(m, p): &(phys::Model, phys::Perturb)| {
                let shift = Some((0, p.dxy, p.yaw));
                Trial::new(m, &home, off, shift).map_err(|e| format!("{}: {e}", s.name()))?;
                Ok(usize::from(one(m, &home, off, shift, how, &a).unwrap_or_default().ok))
            };
            worlds.par_iter().map(run).sum()
        };
        let old = if pick.is_some() { count(&How::Policy)? } else { 0 };
        let new = v.first().map_or(Ok(0), |x| if matches!(x.how, How::Policy) { Ok(old) } else { count(&x.how) })?;
        sum = [sum[0] + near, sum[1] + old, sum[2] + new];
        rows.push(json!({"scene": s.name(), "object": format!("O{} {}", o.id, o.name), "wait_ms": ms.last(), "policy": old, "chosen": new, "how": v.first().map(|x| x.name.clone()), "note": note}));
    }
    ms.sort_by(f64::total_cmp);
    if let Some(f) = out {
        std::fs::write(f, rows.iter().map(|r| format!("{r}\n")).collect::<String>()).map_err(|e| format!("{f}: {e}"))?;
    }
    Ok(json!({"ok": true, "tried": sum[0], "policy": sum[1], "chosen": sum[2], "choose_ms": {"median": ms.get(ms.len() / 2), "p90": ms.get(ms.len() * 9 / 10), "max": ms.last()}}))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 고를 때 본 세계로 재지 않는다
    #[test]
    fn the_judging_worlds_are_not_the_choosing_ones() {
        let key = |p: &phys::Perturb| [p.dxy[0], p.dxy[1], p.yaw, p.mass, p.friction, p.grip_force].map(f64::to_bits);
        let seen: Vec<_> = phys::perturbations(WORLDS, 0.3).iter().map(key).collect();
        for n in [1, WORLDS, 12, 32] {
            let u: Vec<_> = unseen(n, 0.3).iter().map(key).collect();
            assert!(u.len() == n && (0..6).all(|d| u.iter().all(|x| seen.iter().all(|y| x[d] != y[d]))), "{n}");
        }
        assert_eq!(unseen(6, 0.3).iter().map(key).collect::<Vec<_>>(), unseen(6, 0.3).iter().map(key).collect::<Vec<_>>());
    }

    /// 섭동의 배율 하나하나가 정말 물리에 걸린다: 책상을 누르는 무게, 옆으로 미는 힘에 밀리나, 밖에서 벌리는 힘에 버티는 집게, 팔이 가는 자취, 관절이 서는 자리
    #[test]
    fn every_perturbation_reaches_the_physics() {
        use phys::{Kind, Perturb, PhysScene};
        let f = std::env::temp_dir().join(format!("pam_perturb_{}.txt", std::process::id()));
        std::fs::write(&f, "box 0.24 0.0 0 0.03 0.05 0.05 200 40 40\n").unwrap();
        let sc = sim::load_scene(&f).unwrap();
        let _ = std::fs::remove_file(f);
        let model = phys::Model::new(&crate::calib::real_xml(), &sc).unwrap();
        let q0 = kin::model_from_ticks(&[0.0; 6], &crate::source::REST);
        // [무게(N), 무게의 0.3 배로 0.4 s 민 물체가 간 거리(m), 힘 한계의 0.7 배로 벌린 집게가 밀린 각], 어깨를 움직인 지 0.2 s 의 관절, 서 있는 관절
        let see = |p: Perturb| {
            let m = model.perturbed(0, &p).unwrap();
            let mut ps = PhysScene::new(&m, &q0).unwrap();
            let (v, stood) = (ps.w.dofadr(ps.w.id(Kind::Joint, "o0").unwrap()), ps.arm());
            let weight = ps.w.bias()[v + 2].abs();
            let mut push = vec![0.0; ps.w.nv];
            push[v] = 0.3 * weight;
            ps.w.set_applied(&push);
            ps.run_servo(200);
            let slid = ps.moved(0);
            let mut pry = vec![0.0; ps.w.nv];
            pry[ps.idx.v[5]] = 0.7 * ps.servo_params().limit[5] / p.grip_force;
            ps.w.set_applied(&pry);
            ps.run_servo(200);
            let open = ps.arm()[5] - stood[5];
            ps.w.set_applied(&vec![0.0; ps.w.nv]);
            ps.servo.command(&std::array::from_fn(|k| if k == 1 { q0[1] - 0.3 } else { q0[k] }));
            ps.run_servo(100);
            ([weight, slid, open], ps.arm(), stood)
        };
        let one = Perturb::NONE;
        let (n, way, stood) = see(one);
        assert!(n[0] > 0.01 && n[1] < 1e-3 && n[2] < 0.3, "{n:?}");
        let near = |a: f64, b: f64| (a / b - 1.0).abs() < 0.02;
        let (m, _, _) = see(Perturb { mass: 2.0, ..one });
        assert!(near(m[0], 2.0 * n[0]), "무게 {m:?} {n:?}");
        let (m, _, _) = see(Perturb { friction: 0.05, ..one });
        assert!(m[1] > 0.02 && near(m[0], n[0]), "마찰 {m:?} {n:?}");
        let (m, _, _) = see(Perturb { grip_force: 0.1, ..one });
        assert!(m[2] > 2.0 * n[2], "집게 힘 {m:?} {n:?}");
        for (what, p) in [("kp", Perturb { kp: [0.5; 6], ..one }), ("정지 마찰", Perturb { frictionloss: [3.0; 6], ..one })] {
            let (_, w, _) = see(p);
            assert!((w[1] - way[1]).abs() > 2e-3, "{what} {w:?} {way:?}");
        }
        let (_, _, s) = see(Perturb { joint_off: [0.02, 0.0, 0.0, 0.0, 0.0], ..one });
        assert!((s[0] - stood[0] - 0.02).abs() < 2e-3, "영점 {s:?} {stood:?}");
    }

    /// 하나가 모두 되면 거기서 끝나고, 놓친 것은 뒤로 간다
    #[test]
    fn stops_at_the_first_way_that_never_misses() {
        let row = |how| Tried::new(String::new(), how);
        let play = |ok| Play { held: ok, ok, ..Default::default() };
        let mut b = Board { rows: vec![row(How::Policy), row(How::Bite(vec![], [0.0; 3])), row(How::Bite(vec![], [0.0; 3]))], begun: vec![0; 3], ..Default::default() };
        assert_eq!(b.next(), Some((0, 0)));
        b.done(0, play(false), 1.0);
        for w in 0..WORLDS {
            assert_eq!(b.next(), Some((1, w)));
            b.done(1, play(true), 2.0);
        }
        assert!(b.next().is_none() && b.ms == 2.0);
        let v = b.best();
        // 다 된 것, 해 보지 못한 것, 놓친 것
        assert_eq!(v.iter().map(|r| (r.ok, r.of)).collect::<Vec<_>>(), [(WORLDS, WORLDS), (0, 0), (0, 1)]);
    }

    /// 한 번 놓친 정책은 물기 후보를 보고 나서 답하고, 한 번도 안 놓친 것은 바로 답한다
    #[test]
    fn a_way_that_missed_once_waits_for_the_others() {
        let row = |ok: usize, of: usize| Tried { ok, of, ..Tried::new(String::new(), How::Policy) };
        let mut b = Board { rows: vec![row(5, 6)], begun: vec![6], loading: true, ..Default::default() };
        assert!(!b.sure());
        (b.loading, b.rows, b.begun) = (false, vec![row(5, 6), row(1, 1)], vec![6, 2]);
        assert!(!b.sure());
        b.rows[1] = row(1, 2);
        assert!(b.sure());
        (b.loading, b.rows[0]) = (true, row(4, 4));
        assert!(b.sure());
    }

    /// 놓을 자리가 막혔으면 기다리지 않고 잘 쥐는 것을 고르며, 안 된 까닭을 적는다
    #[test]
    fn a_blocked_goal_does_not_look_like_a_bad_grasp() {
        let play = |held, why| Play { held, why, rise: 0.05, ..Default::default() };
        let (mut a, mut b) = (Tried::new("a".into(), How::Policy), Tried::new("b".into(), How::Policy));
        (a.of, a.held, a.plays) = (SURE, 1, [vec![play(true, Some(NO_ROOM))], vec![play(false, Some(NO_LIFT)); SURE - 1]].concat());
        (b.of, b.held, b.plays) = (SURE, SURE, vec![play(true, Some(NO_ROOM)); SURE]);
        let c = Choosing(Arc::new((Mutex::new(Board { rows: vec![a, Tried::new("not tried".into(), How::Policy), b], begun: vec![SURE, 0, SURE], loading: true, ..Default::default() }), Condvar::new())));
        let t = Instant::now();
        let (v, note) = c.wait(Duration::from_secs(5));
        assert!(v.iter().map(|r| r.name.as_str()).eq(["b", "not tried", "a"]) && t.elapsed().as_secs() < 1, "{note}");
        assert_eq!(note["worlds"][1]["missed"], json!({NO_LIFT: SURE - 1, NO_ROOM: 1}));
    }

    /// 물리에는 손이 닿을 데의 물체만 넣고, 포개지지 않은 것만 덩어리로 한다
    #[test]
    fn only_what_the_hand_can_reach_is_in_the_world() {
        let scene = std::env::temp_dir().join(format!("pam_near_{}.txt", std::process::id()));
        std::fs::write(&scene, "box 0.24 0.05 0 0.04 0.04 0.05 200 40 40 0.02\nbox 0.24 0.05 0 0.16 0.12 0.02 40 40 200\nbox 0.24 0.11 0 0.04 0.04 0.05 40 200 40 0.02\nbox 0.20 -0.22 0 0.04 0.04 0.05 40 200 200\n").unwrap();
        let o = crate::rl::map(&scene).unwrap();
        let _ = std::fs::remove_file(scene);
        assert_eq!([1, 2, 3].map(|i| in_the_way(&o[0], &o[i], [0.2, 0.0])), [true, true, false]);
        assert_eq!([1, 2].map(|i| apart(&o[0], &o[i])), [false, true]);
    }

    /// 정책이 배운 자리 밖의 상자도 셈한 물기로는 들 수 있다고 답한다
    #[test]
    fn finds_a_bite_without_the_policy() {
        let scene = std::env::temp_dir().join(format!("pam_choose_{}.txt", std::process::id()));
        std::fs::write(&scene, "box 0.24 0.05 0.3 0.03 0.05 0.05 200 40 40\n").unwrap();
        let objs = crate::rl::map(&scene).unwrap();
        let xml = crate::calib::real_xml();
        let mut robot = kin::load(&xml).unwrap();
        robot.limits[4] = kin::ROLL;
        robot.apply_calib(&crate::calib::default_path()).unwrap();
        let c = Choosing::start(Ask { from: ticks(&robot.clone().in_model(), &HOME), robot: robot.in_model(), xml, id: objs[0].id, objs, pick: None, onto: vec![], carry: None });
        let (v, note) = c.wait(Duration::from_secs(120));
        assert!(v.first().is_some_and(|x| x.of >= SURE && 6 * x.ok >= 5 * x.of && matches!(x.how, How::Bite(..))), "{note}");
        let _ = std::fs::remove_file(scene);
    }
}
