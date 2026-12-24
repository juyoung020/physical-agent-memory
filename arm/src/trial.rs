//! 팔을 움직이기 전에 물리에서 해 본다: 지도의 물체들로 된 장면에 서보 서버의 동작 코드(motion.rs)와 쌍둥이 팔(twin.rs `--slow`)을 가상 시계로 맞물려,
//! 기다리지 않고 집기 하나를 끝까지 돌린다. `rl bench` 와 `seq` 의 집기 고르기가 쓴다.
use crate::moveto::Way;
use crate::rl::{DT, Policy, Step};
use crate::source::{model_q, ticks};
use crate::{motion, phys, twin};
use std::sync::{Arc, Mutex};

/// 물리의 팔 하나
pub(crate) struct Trial<'m> {
    pub(crate) ps: phys::PhysScene<'m>,
    pub(crate) arm: Arc<motion::Arm<twin::TwinBus>>,
    io: Arc<Mutex<twin::Io>>,
    phy: twin::Stepper,
    k: u64,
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
        let t = Trial { ps, arm, io, phy: twin::Stepper::new(true), k: 0 };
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
