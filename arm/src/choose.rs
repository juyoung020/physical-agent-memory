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
/// 물리에서 해 보는 물기 후보 수: 손 기울기마다 가장 나은 것부터
const BITES: usize = 10;
/// 한꺼번에 도는 판 수
const THREADS: usize = 8;
/// 정책 한 판의 시간 한계(s, 물리 시계). 든 판은 대개 2 초 안에 끝난다
const SECS: f64 = 3.5;
/// 흔든 뒤 물체가 이만큼(m) 떠 있어야 든 것이고, 다른 물체는 이만큼까지만 움직여야 한다
const UP: f64 = 0.025;
const HIT: f64 = 0.01;
/// 든 뒤 옮기듯 흔드는 폭(틱): 회전, 어깨
const SWING: (f64, f64) = (200.0, 60.0);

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
    /// 된 판 · 끝난 판
    pub(crate) ok: usize,
    pub(crate) of: usize,
}

/// 무엇을 집나
pub(crate) struct Ask {
    pub(crate) robot: Robot,
    pub(crate) xml: PathBuf,
    pub(crate) objs: Vec<Obj>,
    pub(crate) id: u64,
    /// 켤 정책. 정책이 배운 자리 밖이면 None
    pub(crate) pick: Option<Pick>,
    /// 쥔 뒤의 일이 되나(문 순간의 관절, 든 뒤의 관절, 문 때 밀린 만큼). 안 되는 것은 못 집은 것과 같게 친다
    pub(crate) fits: Fits,
}

pub(crate) type Fits = Option<Box<dyn Fn(&[f64; 6], &[f64; 6], V3) -> bool + Send + Sync>>;

#[derive(Default)]
struct Board {
    rows: Vec<Tried>,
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
    /// 도는 판도 더 볼 것도 없나
    fn idle(&self) -> bool {
        !self.loading && (0..self.rows.len()).all(|h| !self.open(h) && self.rows[h].of == self.begun[h])
    }
    /// 다음에 돌릴 판(방법, 세계): 덜 놓친 것부터, 정책 먼저, 이미 많이 돈 것 먼저(하나가 모두 되면 끝나므로)
    fn next(&mut self) -> Option<(usize, usize)> {
        if self.over {
            return None;
        }
        let key = |h: &usize| (self.rows[*h].of - self.rows[*h].ok, usize::from(!matches!(self.rows[*h].how, How::Policy)), WORLDS - self.begun[*h], *h);
        let h = (0..self.rows.len()).filter(|&h| self.open(h)).min_by_key(key)?;
        self.begun[h] += 1;
        Some((h, self.begun[h] - 1))
    }
    fn done(&mut self, h: usize, ok: bool, ms: f64) {
        let r = &mut self.rows[h];
        (r.ok, r.of) = (r.ok + usize::from(ok), r.of + 1);
        // 하나가 모두 되면 더 나은 것은 없다
        let won = r.ok == WORLDS;
        self.over |= won || self.idle();
        if self.over && self.ms == 0.0 {
            self.ms = ms;
        }
    }
    /// 좋은 것부터. 비기면 정책, 그다음은 셈한 차례
    fn best(&self) -> Vec<Tried> {
        let mut v = self.rows.clone();
        let rate = |r: &Tried| (r.ok as f64 + 0.5) / (r.of as f64 + 1.0);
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
    /// 많아야 wait 만큼 기다려 지금까지 본 것 가운데 좋은 것부터, 그리고 적어 둘 것
    pub(crate) fn wait(&self, wait: Duration) -> (Vec<Tried>, Value) {
        let b = self.0.0.lock().unwrap();
        let (b, _) = self.0.1.wait_timeout_while(b, wait, |b| !b.over).unwrap();
        let v = b.best();
        let note = json!({"tried": v.iter().filter(|r| r.of > 0).take(4).map(|r| format!("{} {}/{}", r.name, r.ok, r.of)).collect::<Vec<_>>(), "ready_ms": b.ready_ms.round(), "ms": b.ms.round()});
        (v, note)
    }
}

fn work(a: &Ask, s: &Shared, t0: Instant) -> Result<(), String> {
    let home = ticks(&a.robot, &HOME);
    let o = a.objs.iter().find(|o| o.id == a.id).ok_or("no such object")?;
    let off = kin::load(&a.xml).and_then(|mut r| r.apply_calib(&crate::calib::default_path()).map(|_| r.joint_offset))?;
    let mut b = s.0.lock().unwrap();
    b.loading = true;
    if a.pick.is_some() {
        b.rows.push(Tried { name: "policy".into(), how: How::Policy, ok: 0, of: 0 });
        b.begun.push(0);
    }
    drop(b);
    // 집는 물체가 0 번
    let mut sc = sim::empty_scene();
    let all: Vec<&Obj> = std::iter::once(o).chain(a.objs.iter().filter(|b| b.id != a.id)).collect();
    solid::solid(o, "target").ok_or("the map has no shape of this object yet")?;
    sc.objs = all.par_iter().filter_map(|b| solid::solid(b, &b.name)).collect();
    let model = phys::Model::new(&a.xml, &sc)?;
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
                    let ok = one(&models[w], &home, off, Some((0, set[w].dxy, set[w].yaw)), &how, a).unwrap_or(false);
                    b = s.0.lock().unwrap();
                    b.done(h, ok, t0.elapsed().as_secs_f64() * 1e3);
                    s.1.notify_all();
                }
            });
        }
    });
    Ok(())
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

/// 물리에서 한 판: 집어 들고 옮기듯 흔든 뒤에도 쥐고 있나
pub(crate) fn one(m: &phys::Model, home: &[f64; 6], off: [f64; 6], shift: Option<(usize, [f64; 2], f64)>, how: &How, a: &Ask) -> Result<bool, String> {
    let mut t = Trial::new(m, home, off, shift)?;
    let up = match how {
        How::Policy => {
            let bite = t.policy(&mut a.pick.clone().ok_or("no policy")?, SECS)?;
            let end = t.read()?;
            bite.is_some_and(|b| a.fits.as_ref().is_none_or(|f| f(&b, &end, [0.0; 3])))
        }
        How::Bite(w, _) => {
            let (shut, lift) = w.split_at(w.len() - 1);
            t.keys(shut, true)?;
            let ok = t.arm.gripped();
            t.keys(lift, false)?;
            ok
        }
    };
    if !up || t.ps.rise(0) < UP {
        return Ok(false);
    }
    let q = t.read()?;
    let to = |s: f64| ("swing", [q[0] + s * SWING.0, q[1] - SWING.1, q[2], q[3], q[4], kin::GRIP_TICK0]);
    t.keys(&[to(1.0), to(-1.0)], false)?;
    let shut = crate::held::shut_empty(t.read()?[5]);
    Ok(t.arm.holds() && !shut && t.ps.rise(0) > UP && (1..t.ps.objects()).all(|i| t.ps.moved(i) < HIT))
}

/// 물체의 면에서 셈한 물기 가운데 길이 막히지 않는 것, 좋은 것부터 판에 올린다
fn bites(a: &Ask, o: &Obj, home: &[f64; 6], s: &Shared) -> Result<(), String> {
    let (jm, _) = crate::drive::jaw_cached(&a.xml, &crate::calib::default_path(), Path::new("data/cache"))?;
    let me = solid::solid(o, "target").ok_or("the map has no shape of this object yet")?;
    let mut check = crate::rl::Check::new(&a.robot, &a.xml, &a.objs)?;
    check.target(a.id);
    let seed = model_q(&a.robot, &crate::moveto::HOVER);
    // 긴 물체는 가운데 토막부터, 거기서 못 물면 나머지
    let mut cuts = solid::slices(o, &me);
    let mid = cuts.remove(cuts.len() / 2);
    for cuts in [vec![mid], cuts] {
        let mut out: Vec<(f64, String, Vec<Way>, V3)> = cuts
            .par_iter()
            .flat_map_iter(|m| crate::drive::grasps_of(m, &a.robot, &jm, &seed, PER_TILT, &TILTS).0)
            .filter_map(|c| {
                let mut w = crate::moveto::ways(&a.robot, &c, o.c, o.c, 0.0)?;
                w.truncate(5);
                let slid = crate::moveto::slide(&c).unwrap_or([0.0; 3]);
                let (askew, off) = crate::moveto::askew(&c, o);
                let cost = crate::moveto::timed(home, &w).last()?.0 + askew / 5.0 + off * 100.0;
                Some((cost, format!("{} {:.0}°", c["kind"].as_str().unwrap_or("bite"), c["tilt_deg"].as_f64().unwrap_or(0.0)), w, slid))
            })
            .collect();
        out.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut far: Vec<(String, Vec<Way>, V3)> = vec![];
        for (_, name, w, slid) in out {
            // 비슷한 손 자세는 하나만
            let near = |v: &Vec<Way>| (0..5).all(|j| (v[v.len() - 4].1[j] - w[1].1[j]).abs() < 90.0);
            if far.len() == BITES || far.iter().any(|y| near(&y.1)) {
                continue;
            }
            // 바로 가는 길이 물체를 치면 손을 든 채 돌린 뒤 내려간다
            let p = w[0].1;
            let over = ("over", [p[0], crate::moveto::UP[1], crate::moveto::UP[2], crate::moveto::UP[3], p[4], p[5]]);
            let clear = [vec![], vec![over]].into_iter().map(|v| [v, w.clone()].concat()).find(|w| {
                let f: Vec<Way> = std::iter::once(("start", *home)).chain(w[..w.len() - 3].iter().copied()).collect();
                check.path(&a.robot, &f, json!({"ok": true}))["ok"] == true
            });
            let fits = |w: &Vec<Way>| a.fits.as_ref().is_none_or(|f| f(&w[w.len() - 2].1, &w[w.len() - 1].1, slid));
            far.extend(clear.filter(fits).map(|w| (name, w, slid)));
        }
        let mut b = s.0.lock().unwrap();
        b.begun.extend(far.iter().map(|_| 0));
        b.rows.extend(far.into_iter().map(|(name, w, d)| Tried { name, how: How::Bite(w, d), ok: 0, of: 0 }));
        s.1.notify_all();
        if b.over || b.rows.iter().any(|r| matches!(r.how, How::Bite(..))) {
            break;
        }
    }
    Ok(())
}
/// 손을 이만큼(도) 기울여 본다. 받침대에서 28 cm 넘게 먼 물체 위에는 50° 는 기울여야 물러선 자세가 닿는다
const TILTS: [f64; 5] = [50.0, 35.0, 22.0, 10.0, 0.0];
/// 기울기마다 볼 물기 후보
const PER_TILT: usize = 12;

/// `rl bench --choose`: 장면마다 고른 방법과 정책만을, 고를 때와 다른 세계들에서 견준다
pub(crate) fn bench(scenes: &[PathBuf], net: &[u8], xml: &Path, near: usize, out: Option<&String>) -> Result<Value, String> {
    let mut robot = kin::load(xml)?;
    robot.limits[4] = kin::ROLL;
    robot.apply_calib(&crate::calib::default_path())?;
    let off = robot.joint_offset;
    let robot = robot.in_model();
    let vol = robot.arm_volume(&xml.parent().unwrap_or(Path::new(".")).join("assets"), -0.012, &["base"])?;
    let home = ticks(&robot, &HOME);
    let (mut rows, mut sum, mut ms) = (vec![], [0usize; 3], vec![]);
    for s in scenes {
        let objs = crate::rl::map(s)?;
        let o = objs.first().ok_or("no object in the scene")?;
        let pick = Pick::new(net, robot.clone(), vol.clone(), &objs, o.id).ok();
        let ask = || Ask { robot: robot.clone(), xml: xml.into(), objs: objs.clone(), id: o.id, pick: pick.clone(), fits: None };
        let (c, a) = (Choosing::start(ask()), ask());
        let (v, note) = c.wait(Duration::from_secs(60));
        let mut sc = sim::empty_scene();
        sc.objs = objs.iter().filter_map(|b| solid::solid(b, &b.name)).collect();
        let model = phys::Model::new(xml, &sc)?;
        let set = phys::perturbations(near, o.c[1].atan2(o.c[0]));
        let count = |how: &How| set.par_iter().filter(|p| model.perturbed(0, p).and_then(|m| one(&m, &home, off, Some((0, p.dxy, p.yaw)), how, &a)).unwrap_or(false)).count();
        let old = if pick.is_some() { count(&How::Policy) } else { 0 };
        let new = v.first().map_or(0, |x| if matches!(x.how, How::Policy) { old } else { count(&x.how) });
        sum = [sum[0] + near, sum[1] + old, sum[2] + new];
        ms.push(note["ms"].as_f64().unwrap_or(0.0));
        rows.push(json!({"scene": s.file_stem().map(|x| x.to_string_lossy().into_owned()), "policy": old, "chosen": new, "how": v.first().map(|x| x.name.clone()), "note": note}));
    }
    ms.sort_by(f64::total_cmp);
    if let Some(f) = out {
        std::fs::write(f, rows.iter().map(|r| format!("{r}\n")).collect::<String>()).map_err(|e| format!("{f}: {e}"))?;
    }
    Ok(json!({"ok": true, "tried": sum[0], "policy": sum[1], "chosen": sum[2], "choose_ms": {"median": ms.get(ms.len() / 2), "max": ms.last()}}))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 하나가 모두 되면 거기서 끝나고, 놓친 것은 뒤로 간다
    #[test]
    fn stops_at_the_first_way_that_never_misses() {
        let row = |how| Tried { name: String::new(), how, ok: 0, of: 0 };
        let mut b = Board { rows: vec![row(How::Policy), row(How::Bite(vec![], [0.0; 3])), row(How::Bite(vec![], [0.0; 3]))], begun: vec![0; 3], ..Default::default() };
        assert_eq!(b.next(), Some((0, 0)));
        b.done(0, false, 1.0);
        for w in 0..WORLDS {
            assert_eq!(b.next(), Some((1, w)));
            b.done(1, true, 2.0);
        }
        assert!(b.next().is_none() && b.ms == 2.0);
        let v = b.best();
        // 다 된 것, 해 보지 못한 것, 놓친 것
        assert_eq!(v.iter().map(|r| (r.ok, r.of)).collect::<Vec<_>>(), [(WORLDS, WORLDS), (0, 0), (0, 1)]);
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
        let c = Choosing::start(Ask { robot: robot.in_model(), xml, id: objs[0].id, objs, pick: None, fits: None });
        let (v, note) = c.wait(Duration::from_secs(120));
        assert!(v.first().is_some_and(|x| x.ok == WORLDS && matches!(x.how, How::Bite(..))), "{note}");
        let _ = std::fs::remove_file(scene);
    }
}
