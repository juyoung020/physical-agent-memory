//! 팔을 움직이기 전에 물리에서 해 본다: 지도의 물체들로 된 장면에 서보 서버의 동작 코드(motion.rs)와 쌍둥이 팔(twin.rs)을 가상 시계로 맞물려,
//! 기다리지 않고 집기 하나를 끝까지 돌린다. `rl bench` 와 `seq` 의 집기 고르기가 쓴다.
use crate::act::Obj;
use crate::moveto::{Way, solid};
use crate::rl::{DT, Policy, Step};
use crate::rlpick::Pick;
use crate::source::{model_q, ticks};
use crate::{motion, phys, sim, twin};
use std::path::Path;
use std::sync::{Arc, Mutex};

/// 물리의 팔 하나
pub(crate) struct Trial<'m> {
    pub(crate) ps: phys::PhysScene<'m>,
    pub(crate) arm: Arc<motion::Arm<twin::TwinBus>>,
    io: Arc<Mutex<twin::Io>>,
    phy: twin::Stepper,
    k: u64,
    /// 닿기만 해도 안 되는 물체
    keep: Vec<usize>,
    /// 손목 카메라가 닿았거나 팔이 `keep` 에 닿은 물체
    bumped: Option<usize>,
}

impl Drop for Trial<'_> {
    fn drop(&mut self) {
        motion::CLOCK.set(None);
    }
}

impl<'m> Trial<'m> {
    /// 팔이 관절 at(틱)에 서 있고, 물체 하나를 shift 만큼 옮겨 둔 세계. off = 관절 영점 보정(rad)
    pub(crate) fn new(model: &'m phys::Model, at: &[f64; 6], off: [f64; 6], shift: Option<(usize, [f64; 2], f64)>) -> Result<Trial<'m>, String> {
        let ps = phys::PhysScene::placed(model, &kin::model_from_ticks(&off, at), shift)?;
        let (bus, io) = twin::TwinBus::new(ps.arm(), off);
        let arm = motion::Arm::new(bus, motion::open_log(if cfg!(windows) { "NUL" } else { "/dev/null" })?);
        motion::CLOCK.set(Some(0.0));
        let t = Trial { ps, arm, io, phy: twin::Stepper::default(), k: 0, keep: vec![], bumped: None };
        let p = t.read()?;
        motion::Bus::enable(&mut *t.arm.bus(), &p.map(|x| x as u16));
        Ok(t)
    }
    /// 지금 관절(틱)
    pub(crate) fn read(&self) -> Result<[f64; 6], String> {
        Ok(self.arm.read().ok_or("no joints")?.0.map(f64::from))
    }
    /// 한 칸(20 ms)
    pub(crate) fn tick(&mut self) {
        self.k += 1;
        self.phy.to(self.k * (DT * phys::STEPS_PER_S as f64) as u64, &mut self.ps, &self.io, |_| {});
        motion::CLOCK.set(Some(self.k as f64 * DT));
        self.bumped = self.bumped.or_else(|| self.ps.bumps(&self.keep));
    }
    /// 닿으면 안 되는 것에 닿았으면 그 까닭
    fn bump(&self, sc: &sim::Scene) -> Result<(), String> {
        self.bumped.map_or(Ok(()), |i| Err(format!("the arm or its camera bumps into {}", sc.objs[i].name)))
    }
    /// 경유점들을 지난다. until_hold 면 집게가 쥔 순간 끝난다. 서보 서버의 키 실행과 같은 차례(motion::Arm::run_keys)
    pub(crate) fn keys(&mut self, w: &[Way], until_hold: bool) -> Result<(), String> {
        let from = self.read()?;
        let keys = crate::moveto::timed(&from, w);
        let end = keys.last().map_or(0.0, |x| x.0) + motion::TAIL + if until_hold { 0.4 } else { 0.0 };
        let (mut k, mut a5, mut closing, mut watch) = (usize::MAX, from[5], false, self.arm.watch());
        for i in 0..(end / DT) as usize {
            let t = i as f64 * DT;
            let p = self.read()?;
            let now = keys.iter().position(|x| t < x.0 + motion::BLEND).unwrap_or(keys.len() - 1);
            let goal = keys[now].1;
            if now != k {
                if !(closing && now > 0 && goal[5] == keys[now - 1].1[5]) {
                    (a5, closing) = (p[5], goal[5] < p[5] - motion::CLOSE_KEY && goal[5] < motion::SHUT);
                }
                k = now;
            }
            let mut g = motion::goal_at(&from, &keys, t);
            if self.arm.holds() && goal[5] < motion::SHUT {
                g[5] = goal[5];
            }
            g[5] = self.arm.grip_exec(g[5], p[5] as u16, closing, a5, motion::STILL);
            self.arm.set_goal(&g);
            let (p, l) = self.arm.read().ok_or("no joints")?;
            if let Some(why) = watch.stop(&g, p, l) {
                return Err(why.into());
            }
            self.tick();
            // 문 뒤 0.3 s 조이면 쥔 것이다
            if until_hold && self.arm.gripped() {
                break;
            }
        }
        Ok(())
    }
    /// 정책을 켠다. 답: 스스로 다 들었다고 끝냈으면 물체를 문 순간의 관절(틱)
    pub(crate) fn policy(&mut self, p: &mut dyn Policy, secs: f64) -> Result<Option<[f64; 6]>, String> {
        let at = self.read()?;
        let mut was = model_q(p.robot(), &at);
        p.begin(&was);
        let (mut flow, mut watch) = (motion::Flow::new(&at.map(|x| x as u16)), self.arm.watch());
        let mut bite = None;
        for _ in 0..(secs / DT) as usize {
            let at = self.read()?;
            bite = if self.arm.holds() { bite.or(Some(at)) } else { None };
            let q = model_q(p.robot(), &at);
            let qd = std::array::from_fn(|a| (q[a] - was[a]) / DT);
            was = q;
            let held = p.holds(&q, self.arm.holds());
            match p.step(&q, &qd, held) {
                Step::Go(g) => {
                    let cmd = self.arm.flow_goal(&mut flow, &ticks(p.robot(), &g));
                    self.arm.set_goal(&cmd);
                    let (t, l) = self.arm.read().ok_or("no joints")?;
                    if let Some(why) = watch.stop(&cmd, t, l) {
                        return Err(why.into());
                    }
                    self.tick();
                }
                Step::Done => return Ok(bite),
                Step::Stop(_) => return Ok(None),
            }
        }
        Ok(None)
    }
}

/// 든 물체가 이만큼(m) 넘게 떠 있으면 든 것이고, 옆 물체가 이만큼(m) 넘게 움직였으면 친 것이다
pub(crate) const UP: f64 = 0.025;
pub(crate) const HIT: f64 = 0.01;
/// 해 보는 판 수와, 판마다 물체를 지도 자리에서 옮겨 두는 거리(m)
const TRIES: usize = 4;
const SHIFT: f64 = 0.005;

/// 지도의 물체들로 된 물리 장면. 집는 물체 id 가 0 번.
/// 지도의 두 물체는 가장자리가 겹칠 수 있지만 진짜 물체는 겹치지 않는다: 겹친 채 두면 물리가 둘을 한 덩어리로 끌고 간다.
/// 겹친 쪽을 잘라 내고, 반 넘게 겹친 것(같은 물체를 둘로 그린 것 · 밑에 깔린 종이)은 `move` 처럼 뺀다
pub(crate) fn world(objs: &[Obj], id: u64) -> Result<sim::Scene, String> {
    use rayon::prelude::*;
    let shape = |o: &Obj| solid::solid(o, &format!("O{} {}", o.id, o.name));
    let me = objs.iter().find(|o| o.id == id).and_then(shape).ok_or("the map has no shape of this object yet")?;
    let rest: Vec<sim::MeshObj> = objs
        .par_iter()
        .filter(|o| o.id != id && !solid::bends(o) && !solid::sheet(o))
        .filter_map(|o| {
            let mut m = shape(o)?;
            let (parts, share) = solid::trimmed(&m.parts, &me.parts, 0.001);
            m.parts = parts;
            (share >= 0.5).then_some(m)
        })
        .collect();
    let mut sc = sim::empty_scene();
    sc.objs = std::iter::once(me).chain(rest).collect();
    Ok(sc)
}

/// 책상에서 이보다(m) 높이 선 것(모니터 · 스탠드)은 넘어지거나 깨진다: 밀리지 않아도 닿으면 안 된다
const TALL: f64 = 0.15;
fn tall(sc: &sim::Scene) -> Vec<usize> {
    (1..sc.objs.len()).filter(|&i| sc.objs[i].center[2] + 0.5 * sc.objs[i].extent[2] - kin::DESK_Z > TALL).collect()
}

/// 정책의 집기를 물리에서 해 본 결과
#[derive(Default, Debug)]
pub(crate) struct Tries {
    /// 옆 물체를 치지 않고 든 판 · 해 본 판
    pub(crate) ok: usize,
    pub(crate) of: usize,
    /// 안 된 판의 까닭 하나
    pub(crate) why: Option<String>,
    /// 팔이 지도의 자리에 들어갔지만 밀지는 않은 둘레 물체(`Pick` 의 번호)
    pub(crate) met: Vec<usize>,
}

/// 물체를 지도 자리에서 5 mm 씩 네 쪽으로 옮겨 두고, 관절 start(틱)에서 켜기 전 길 way 를 간 뒤 정책 p 를 돌려 본다.
/// 길부터 가는 까닭: 팔은 서보의 데드밴드만큼 못 미친 자리에서 정책을 시작하고, 그 차이로 드는 것과 못 드는 것이 갈리기도 한다
pub(crate) fn tries(p: &Pick, objs: &[Obj], id: u64, start: &[f64; 6], way: &[Way], robot_xml: &Path, secs: f64) -> Result<Tries, String> {
    let mut robot = kin::load(robot_xml)?;
    robot.apply_calib(&crate::calib::default_path())?;
    let off = robot.joint_offset;
    let sc = world(objs, id)?;
    let model = phys::Model::new(robot_xml, &sc)?;
    let one = |k: usize| -> Result<Vec<usize>, String> {
        let a = std::f64::consts::FRAC_PI_2 * (k as f64 + 0.5);
        let mut t = Trial::new(&model, start, off, Some((0, [SHIFT * a.cos(), SHIFT * a.sin()], 0.0)))?;
        t.keep = tall(&sc);
        t.keys(way, false)?;
        let mut p = p.clone();
        p.told = Some(vec![]);
        let up = t.policy(&mut p, secs)?.is_some();
        t.bump(&sc)?;
        let (far, who) = struck(&t.ps, &sc, None);
        if far > HIT {
            return Err(format!("it pushes {} by {:.0} mm", who.unwrap_or(""), far * 1e3));
        }
        if !up || t.ps.rise(0) < UP {
            return Err("it does not lift the object".into());
        }
        Ok(p.met)
    };
    let got: Vec<_> = std::thread::scope(|s| {
        let run: Vec<_> = (0..TRIES).map(|k| { let one = &one; s.spawn(move || one(k)) }).collect();
        run.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("the physics stopped".into()))).collect()
    });
    let mut r = Tries { of: TRIES, ..Default::default() };
    for g in got {
        match g {
            Ok(m) => (r.ok, r.met) = (r.ok + 1, [r.met, m].concat()),
            Err(w) => r.why = r.why.or(Some(w)),
        }
    }
    Ok(r)
}

/// 관절 start(틱)에서 경유점 w 로 물체(0 번, 지도의 자리 from)를 옮겨 본 것: 놓인 자리가 to 에서 벗어난 거리(m), 가장 많이 밀린 옆 물체, 중간에 선 까닭
pub(crate) struct Carried<'a> {
    pub(crate) off: f64,
    pub(crate) hit: (f64, Option<&'a str>),
    pub(crate) stopped: Option<String>,
    pub(crate) holds: bool,
}
impl Carried<'_> {
    /// 놓인 자리가 이 안(m)이면 옮긴 것이다
    pub(crate) fn there(&self) -> bool {
        const PUT: f64 = 0.03;
        self.stopped.is_none() && !self.holds && self.off < PUT
    }
}
pub(crate) fn carry<'a>(m: &phys::Model, sc: &'a sim::Scene, start: &[f64; 6], off: [f64; 6], shift: [f64; 2], w: &[Way], from: [f64; 2], to: [f64; 2]) -> Result<Carried<'a>, String> {
    let mut t = Trial::new(m, start, off, (shift != [0.0; 2]).then_some((0, shift, 0.0)))?;
    t.keep = tall(sc);
    let shut = w.iter().position(|x| x.0 == "hold").ok_or("no hold")? + 1;
    let run = t.keys(&w[..shut], true).and_then(|_| if t.arm.holds() { t.keys(&w[shut..], false) } else { Err("the jaws closed on nothing".into()) }).and_then(|_| t.bump(sc));
    let c = sc.objs[0].center;
    let p = t.ps.where_is(0, c);
    // 놓을 자리는 물체의 가운데를 to 에 둔 것
    let d = [p[0] - to[0] - c[0] + from[0], p[1] - to[1] - c[1] + from[1]];
    Ok(Carried { off: d[0].hypot(d[1]), hit: struck(&t.ps, sc, None), stopped: run.err(), holds: t.arm.holds() })
}

/// 옮기는 길들을 차례로 물리에서 해 본다: 물체를 5 mm 씩 네 쪽으로 옮겨 둔 네 판 가운데 셋에서 아무것도 치지 않고 옮긴 첫 길. 없으면 앞 길이 안 된 까닭
pub(crate) fn first_that_carries(ways: &[Vec<Way>], objs: &[Obj], id: u64, start: &[f64; 6], to: [f64; 2], robot_xml: &Path) -> Result<usize, String> {
    use rayon::prelude::*;
    let mut robot = kin::load(robot_xml)?;
    robot.apply_calib(&crate::calib::default_path())?;
    let off = robot.joint_offset;
    let from = objs.iter().find(|o| o.id == id).ok_or("no such object")?.c;
    let sc = world(objs, id)?;
    let model = phys::Model::new(robot_xml, &sc)?;
    let one = |w: &Vec<Way>, k: usize| -> Result<(), String> {
        let a = std::f64::consts::FRAC_PI_2 * (k as f64 + 0.5);
        let r = carry(&model, &sc, start, off, [SHIFT * a.cos(), SHIFT * a.sin()], w, from, to)?;
        match r.hit {
            (d, Some(who)) if d > HIT => Err(format!("it pushes {who} by {:.0} mm", d * 1e3)),
            _ if r.there() => Ok(()),
            _ => Err(r.stopped.unwrap_or_else(|| format!("the object ends {:.0} mm beside the goal", r.off * 1e3))),
        }
    };
    let runs: Vec<(usize, usize)> = (0..ways.len()).flat_map(|i| (0..TRIES).map(move |k| (i, k))).collect();
    let got: Vec<Result<(), String>> = runs.par_iter().map(|&(i, k)| one(&ways[i], k)).collect();
    let ok = got.chunks(TRIES).position(|g| 4 * g.iter().filter(|r| r.is_ok()).count() >= 3 * TRIES);
    ok.ok_or_else(|| got.into_iter().find_map(Result::err).unwrap_or_default())
}

/// 가장 많이 움직인 옆 물체(둘 곳은 빼고)의 거리(m)와 이름
pub(crate) fn struck<'a>(ps: &phys::PhysScene, sc: &'a sim::Scene, onto: Option<usize>) -> (f64, Option<&'a str>) {
    (1..sc.objs.len()).filter(|i| Some(*i) != onto).map(|i| (ps.moved(i), Some(sc.objs[i].name.as_str()))).fold((0.0, None), |a, b| if b.0 > a.0 { b } else { a })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// 자리 at 에 선 가로 l · 세로 w · 높이 h(m) 상자
    fn block(id: u64, at: [f64; 2], l: f64, w: f64, h: f64) -> Obj {
        let v = |i: usize| [at[0] + l * ((i & 1) as f64 - 0.5), at[1] + w * ((i >> 1 & 1) as f64 - 0.5), kin::DESK_Z + h * (i >> 2) as f64];
        let faces = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
        let tris = faces.iter().flat_map(|f| [[v(f[0]), v(f[1]), v(f[2])], [v(f[0]), v(f[2]), v(f[3])]]).collect();
        Obj { id, name: "box".into(), c: at, len: l.max(w), wid: l.min(w), top: kin::DESK_Z + h, bottom: kin::DESK_Z, tris, ..Default::default() }
    }

    /// 겹쳐 그려진 옆 물체는 겹친 쪽만 잘리고, 거의 다 겹친 것은 빠진다
    #[test]
    fn things_drawn_into_each_other_stand_apart() {
        let sc = world(&[block(1, [0.30, 0.0], 0.08, 0.04, 0.03), block(7, [0.25, 0.0], 0.04, 0.04, 0.06), block(9, [0.25, 0.0], 0.05, 0.05, 0.03)], 7).unwrap();
        assert_eq!(sc.objs.iter().map(|o| o.name.as_str()).collect::<Vec<_>>(), ["O7 box", "O1 box"]);
        let x = sc.objs[1].parts.iter().flatten().map(|p| p[0]).fold(f64::MAX, f64::min);
        assert!((x - 0.271).abs() < 1e-3, "{x}");
        assert!(world(&[block(1, [0.3, 0.0], 0.04, 0.04, 0.04)], 7).is_err());
    }

    /// 옆 물체가 겹쳐 그려져 미리 돌리기가 닿는다고 한 집기는 물리가 켜 주고, 정말 막아선 물체는 까닭을 달아 거절한다
    #[test]
    fn physics_decides_whether_the_policy_really_hits_something() {
        let xml = crate::calib::real_xml();
        let mut robot = kin::load(&xml).unwrap();
        robot.limits[4] = kin::ROLL;
        robot.apply_calib(&crate::calib::default_path()).unwrap();
        let robot = robot.in_model();
        let vol = robot.arm_volume(&xml.parent().unwrap().join("assets"), -0.012, &["base"]).unwrap();
        let net = std::fs::read(kin::find_data("rl/pick.bin").unwrap()).unwrap();
        let ask = |other: Obj| {
            let objs = [block(7, [0.25, 0.0], 0.04, 0.04, 0.06), other];
            let mut p = Pick::new(&net, robot.clone(), vol.clone(), &objs, 7).unwrap();
            let mut check = crate::rl::Check::new(&robot, &xml, &objs).unwrap();
            check.target(7);
            let r = json!({"ok": false, "why": "the arm came to an object at (250, 0) mm"});
            let (r, way) = crate::rl::ask_physics(&mut p, &mut check, &xml, &objs, 7, &crate::source::REST, 4.0, (r, vec![]));
            (r, way.len(), p.pass)
        };
        let (r, n, _) = ask(block(9, [0.25, 0.30], 0.04, 0.04, 0.04));
        assert!(r["ok"] == true && n > 0 && r["touches"].is_string(), "{r}");
        let (r, n, pass) = ask(block(9, [0.25, 0.045], 0.12, 0.04, 0.12));
        assert!(r["ok"] == false && n == 0 && pass.is_empty() && r["physics"].as_str().unwrap().contains("of 4"), "{r}");
        // 높이 선 것에는 닿기만 해도 안 된다
        let (r, _, _) = ask(block(9, [0.26, 0.035], 0.02, 0.02, 0.16));
        assert!(r["ok"] == false && r["physics"].as_str().unwrap().contains("bumps into O9"), "{r}");
    }
}
