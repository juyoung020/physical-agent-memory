//! `pam-arm seq` 의 어림: 놓기 전에 놓은 뒤를 물리로 미리 돌려 본다.
//!
//! 정책은 물체를 몇 cm 밀며 물고 물체는 손 안에서 기운다. 그래서 지도의 자리만으로는 물체가 손의 어디에 들렸는지 모른다(가상 팔 31 장면: 문 순간 그릇이 40–90 mm 밀려 있었다).
//! 집은 동작의 기록([`Lab::replay`])을 지도의 물체로 된 물리에서 되풀이해 손 안의 자세를 얻고, 거기서 놓는 길을 끝까지 돌려([`Hand::drop`]) 물체가 서는지 본다.
//! 되풀이한 물리에서 물체가 들리지 않거나 집게가 실제와 다르게 다물렸으면 모르는 것이다: 아무것도 말하지 않는다.
use crate::act::Obj;
use crate::motion::{self, Bus};
use crate::{phys, sim, twin};
use kin::{M3, Robot, V3};
use rayon::prelude::*;
use serde_json::Value;
use std::path::Path;
use std::sync::Mutex;

/// 되풀이한 집게가 실제와 이만큼(틱) 안이어야 같은 데를 문 것이다
const SAME_JAW: f64 = 40.0;
/// 지도는 테이프 벽처럼 얇은 것을 실제보다 두껍게 그린다: 되풀이한 집게가 실제보다 이만큼(틱) 더 벌어져 있어도 같은 데를 문 것이다
const THICK: f64 = 150.0;
/// 이만큼(m) 넘게 들려야 든 것이다
const UP: f64 = 0.02;
/// 지도의 자리에서 못 들면 물체를 이만큼(m, rad) 옮기고 돌려 가며 다시: 지도는 10 mm 쯤 틀린다
const NEAR_BY: [([f64; 2], f64); 12] = {
    let (a, b, t) = (0.007, 0.012, 0.09);
    [([a, 0.0], 0.0), ([-a, 0.0], 0.0), ([0.0, a], 0.0), ([0.0, -a], 0.0), ([0.0, 0.0], t), ([0.0, 0.0], -t), ([b, 0.0], 0.0), ([-b, 0.0], 0.0), ([0.0, b], 0.0), ([0.0, -b], 0.0), ([a, a], t), ([-a, -a], -t)]
};
/// 되풀이하는 팔을 실제 팔에 맞추려 더 거는 한계(틱)
const FOLLOW: f64 = 60.0;
/// 집은 동작이 끝난 뒤 팔이 마지막 목표에 이르는 시간(s)
const SETTLE: f64 = 0.3;
/// 요청 사이에 팔이 서 있던 시간은 이만큼(s)만 되풀이한다
const STILL: f64 = 1.0;
/// 놓은 뒤 지켜보는 시간(s)
const AFTER: f64 = 0.7;
/// 이보다 기울었거나(rad) 바닥이 놓을 면에서 이만큼(m) 떨어져 있으면 선 것이 아니다
const LEAN: f64 = 0.17;
const OFF_Z: f64 = 0.012;
/// 벌리기 전에 물체가 손에서 이만큼(m) 넘게 빠졌으면 놓친 것
const SLIP: f64 = 0.03;
/// 빠르게 옮겨도 되는지는 지도의 어림보다 무겁고 미끄러운 물체로 본다: 질량 · 마찰의 배
const SLICK: (f64, f64) = (1.3, 0.8);
/// 다른 물체를 이만큼(m) 넘게 밀면 친 것이다. 놓을 물체도 놓으며 몇 mm 밀린다
const SHOVE: f64 = 0.015;
/// 명령 간격(s)
const DT: f64 = 0.02;

/// 지도의 물체들로 된 물리
pub(crate) struct Lab {
    model: phys::Model,
    /// 무겁고 미끄러운 같은 장면([`SLICK`])
    slick: phys::Model,
    zero: [f64; 6],
    /// 물체들이 자리 잡을 때의 팔
    q0: [f64; 6],
    /// 집는 물체: 물리에서의 번호, 지도의 것
    who: usize,
    o: Obj,
    /// 물리에서 그 물체의 원점(상자 가운데)
    mid: V3,
}

/// 기록 한 줄: 건 시각, 건 틱, 읽은 틱, 쥐는 힘으로 줄였나
#[derive(Clone)]
pub(crate) struct Row {
    pub(crate) t: f64,
    pub(crate) cmd: [u16; 6],
    pub(crate) read: [f64; 6],
    hold: bool,
}

/// 이어진 기록들(jsonl 글, 요청마다 하나) → 시작 틱과 줄들. 요청 사이 서 있던 시간은 많아야 STILL
pub(crate) fn rows(traces: &[String]) -> Option<([f64; 6], Vec<Row>)> {
    let (mut start, mut base, mut rows) = (None, 0.0, Vec::<Row>::new());
    for text in traces {
        let mut lines = text.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok());
        let head = lines.next()?;
        let unix = head["unix"].as_f64().unwrap_or(0.0);
        if start.is_none() {
            (start, base) = (Some(six(&head["start"])?), unix);
        } else if let Some(l) = rows.last() {
            base = base.max(unix - l.t - STILL);
        }
        rows.extend(lines.filter_map(|r| Some(Row { t: unix - base + r["tc"].as_f64()?, cmd: six(&r["cmd"])?.map(|x| x as u16), read: six(&r["read"])?, hold: r["grip"] == "hold" })));
    }
    Some((start?, rows))
}

/// 한 번 되풀이한 끝
struct Grasp {
    /// 물체를 옮겨 놓은 만큼(m, rad)
    shift: ([f64; 2], f64),
    /// 들려서 팔에 닿아 있나
    held: bool,
    /// 끝에 집게가 실제보다 더 벌어져 있는 틱, 되풀이하는 동안 실제와 다르게 있던 틱(평균)
    jaw: f64,
    off: f64,
    state: (Vec<f64>, Vec<f64>),
    drive: Drive,
    q: [f64; 6],
    r: M3,
    t: V3,
}

impl Grasp {
    /// 실제와 같이 들었나
    fn real(&self) -> bool {
        self.held && (-SAME_JAW..THICK).contains(&self.jaw)
    }
}

/// 되풀이해 얻은, 물체를 든 손
pub(crate) struct Hand {
    lab: Lab,
    g: Grasp,
    /// 팔(모델 rad)과, 지도의 자리에서 지금 자리로 물체가 간 변환
    pub(crate) q: [f64; 6],
    pub(crate) r: M3,
    pub(crate) t: V3,
}

/// 놓은 뒤
#[derive(Clone, Copy, Debug)]
pub(crate) struct Rest {
    /// 선 자세에서 기운 각(rad)
    pub(crate) lean: f64,
    /// 바닥 가운데
    pub(crate) foot: V3,
    /// 벌리기 전까지 손 안에서 미끄러진 가장 큰 거리(m)
    pub(crate) slid: f64,
    /// 이 길이 민 다른 물체 가운데 가장 많이 밀린 거리(m)
    pub(crate) shove: f64,
}

impl Rest {
    /// to 에 놓으려던 것이 거기 서 있나
    pub(crate) fn stands(&self, to: V3) -> bool {
        self.lean < LEAN && (self.foot[2] - to[2]).abs() < OFF_Z && self.off(to) < super::NEAR
    }
    /// 옆 물체를 치지 않고 서나
    pub(crate) fn clean(&self, to: V3) -> bool {
        self.stands(to) && !self.shoves()
    }
    pub(crate) fn shoves(&self) -> bool {
        self.shove > SHOVE
    }
    pub(crate) fn off(&self, to: V3) -> f64 {
        (self.foot[0] - to[0]).hypot(self.foot[1] - to[1])
    }
}

/// 물리의 팔 하나: 서보 줄로 움직인다
struct Puppet<'a> {
    ps: phys::PhysScene<'a>,
    bus: twin::TwinBus,
    io: std::sync::Arc<Mutex<twin::Io>>,
    step: twin::Stepper,
    /// step 이 이미 밟은 시간(s)
    t0: f64,
}

/// 서보의 상태: 이어서 돌릴 때 쥐는 힘이 한순간도 풀리지 않게 그대로 물려준다
#[derive(Clone)]
struct Drive {
    servo: crate::dynamics::ServoSim,
    step: twin::Stepper,
    /// 밟은 시간(s), 마지막으로 건 목표(틱)
    t: f64,
    cmd: [u16; 6],
}

impl<'a> Puppet<'a> {
    fn new(ps: phys::PhysScene<'a>, zero: [f64; 6]) -> Puppet<'a> {
        let (mut bus, io) = twin::TwinBus::new(ps.arm(), zero);
        let at = kin::ticks_from_model(&zero, &ps.arm()).map(|x| x.round() as u16);
        bus.enable(&at);
        Puppet { ps, bus, io, step: twin::Stepper::default(), t0: 0.0 }
    }
    /// 쥔 채 이어서
    fn go_on(ps: phys::PhysScene<'a>, zero: [f64; 6], d: &Drive) -> Puppet<'a> {
        let mut p = Puppet::new(ps, zero);
        (p.ps.servo, p.step, p.t0) = (d.servo.clone(), d.step.clone(), d.t);
        p.bus.enable(&d.cmd);
        p.bus.grip_limit(motion::HOLD_FRAC);
        p
    }
    /// 시각 t(s)까지
    fn to(&mut self, t: f64) {
        self.step.to(((self.t0 + t) * phys::STEPS_PER_S as f64).round() as u64, &mut self.ps, &self.io, |_| {});
    }
    /// 기록의 한 줄을 건다. 실제 팔이 지나간 자리를 따라가게: 서보 모형과의 차이만큼 더 건다. 집게는 힘이라 건 그대로
    fn follow(&mut self, r: &Row, zero: &[f64; 6]) {
        self.bus.grip_limit(if r.hold { motion::HOLD_FRAC } else { 1.0 });
        let s = kin::ticks_from_model(zero, &self.ps.arm());
        self.bus.sync_goal(&std::array::from_fn(|k| if k < 5 { (r.cmd[k] as f64 + (r.read[k] - s[k]).clamp(-FOLLOW, FOLLOW)).round() as u16 } else { r.cmd[k] }));
    }
    fn jaw(&self, zero: &[f64; 6]) -> f64 {
        kin::ticks_from_model(zero, &self.ps.arm())[5]
    }
    /// 물체가 처음 자리에서 간 변환
    fn went(&self, who: usize) -> (M3, V3) {
        match self.ps.deltas()[who] {
            Some(d) => ([[d[0], d[1], d[2]], [d[3], d[4], d[5]], [d[6], d[7], d[8]]], [d[9], d[10], d[11]]),
            None => ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.0; 3]),
        }
    }
}

fn six(v: &Value) -> Option<[f64; 6]> {
    v.as_array()?.iter().filter_map(Value::as_f64).collect::<Vec<_>>().try_into().ok()
}

impl Lab {
    /// 물체 id 를 집을 물리. 팔은 from(틱) 둘레에서 시작한다
    pub(crate) fn new(robot: &Robot, xml: &Path, objs: &[Obj], id: u64, from: &[f64; 6]) -> Option<Lab> {
        let (mut sc, mut who) = (sim::empty_scene(), None);
        for o in objs {
            if let Some(m) = crate::moveto::solid::solid(o, &o.name) {
                if o.id == id {
                    who = Some((sc.objs.len(), o.clone(), m.center));
                }
                sc.objs.push(m);
            }
        }
        let (who, o, mid) = who?;
        let zero = crate::source::zero(robot);
        let model = phys::Model::new(xml, &sc).ok()?;
        let slick = model.perturbed(who, &phys::Perturb { mass: SLICK.0, friction: SLICK.1, ..phys::Perturb::NONE }).ok()?;
        let l = Lab { model, slick, zero, q0: kin::model_from_ticks(&zero, from), who, o, mid };
        // 자리 잡은 상태가 모델에 남는다
        phys::PhysScene::new(&l.model, &l.q0).ok()?;
        phys::PhysScene::new(&l.slick, &l.q0).ok()?;
        Some(l)
    }

    /// 집은 동작의 기록들(jsonl 글, 이어진 요청마다 하나)을 되풀이한다. 물체를 실제와 같이 들지 못하면 None
    pub(crate) fn replay(self, traces: &[String]) -> Option<Hand> {
        let (start, rows) = rows(traces)?;
        let start = kin::model_from_ticks(&self.zero, &start);
        // 지도 그대로가 먼저. 안 들리면 둘레에서, 집게가 실제와 가장 비슷하게 닫힌 것
        let g = self.grasp(&start, &rows, None).filter(Grasp::real).or_else(|| NEAR_BY.par_iter().filter_map(|s| self.grasp(&start, &rows, Some(*s)).filter(Grasp::real)).min_by(|a, b| a.off.total_cmp(&b.off)))?;
        Some(self.hand(g))
    }

    fn hand(self, g: Grasp) -> Hand {
        Hand { q: g.q, r: g.r, t: g.t, g, lab: self }
    }

    /// 든 뒤의 기록(rows: 놓을 때까지)을 마저 되풀이한다. 답: 물체가 지도의 자리에서 선 자리로 간 변환
    fn ride(&self, g: &Grasp, rows: &[Row]) -> Option<(M3, V3)> {
        let zero = &self.zero;
        let mut ps = phys::PhysScene::new(&self.model, &self.q0).ok()?;
        ps.w.set_state(Some(&g.state.0), Some(&g.state.1), None);
        ps.w.forward();
        let mut p = Puppet::go_on(ps, *zero, &g.drive);
        let t0 = rows.first()?.t;
        for r in rows {
            p.to(r.t - t0);
            p.follow(r, zero);
        }
        p.to(rows.last()?.t - t0 + AFTER);
        Some(p.went(self.who))
    }

    /// 물체를 shift(옮김, 돌림)만큼 옮겨 놓고 한 번
    fn grasp(&self, start: &[f64; 6], rows: &[Row], shift: Option<([f64; 2], f64)>) -> Option<Grasp> {
        let mut ps = phys::PhysScene::placed(&self.model, &self.q0, shift.map(|(d, a)| (self.who, d, a))).ok()?;
        let mut qp = ps.w.qpos();
        (0..6).for_each(|k| qp[ps.idx.q[k]] = start[k]);
        ps.w.set_state(Some(&qp), None, None);
        ps.w.forward();
        let mut p = Puppet::new(ps, self.zero);
        let mut off = 0.0;
        for r in rows {
            p.to(r.t);
            off += (p.jaw(&self.zero) - r.read[5]).abs() / rows.len() as f64;
            p.follow(r, &self.zero);
        }
        // 스트림이 끝난 뒤 팔은 마지막 목표까지 마저 간다
        let last = rows.last()?;
        let end = last.t + SETTLE;
        p.to(end);
        let held = p.ps.rise(self.who) > UP && p.ps.arm_touch().iter().any(|t| t.0 == self.who);
        let jaw = p.jaw(&self.zero) - last.read[5];
        let (r, t) = p.went(self.who);
        // 옮겨 놓은 것까지가 지도의 자리에서 간 변환
        let (r, t) = match shift {
            Some((d, a)) => {
                let (s, c) = a.sin_cos();
                let turn = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]];
                let mid = self.mid;
                let by = kin::sub(kin::add(mid, [d[0], d[1], 0.0]), kin::mv(&turn, mid));
                (kin::mm(&r, &turn), kin::add(kin::mv(&r, by), t))
            }
            None => (r, t),
        };
        Some(Grasp { shift: shift.unwrap_or_default(), held, jaw, off, state: (p.ps.w.qpos(), p.ps.w.qvel()), drive: Drive { servo: p.ps.servo.clone(), step: p.step.clone(), t: (end * phys::STEPS_PER_S as f64).round() / phys::STEPS_PER_S as f64, cmd: last.cmd }, q: p.ps.arm(), r, t })
    }
}

impl Hand {
    /// 어떻게 알았나(채점 표에)
    pub(crate) fn how(&self) -> Value {
        serde_json::json!({"jaw_off": self.g.off.round(), "jaw": self.g.jaw.round(), "shift_mm": self.g.shift.0.map(|x| (x * 1e3).round()), "turn_deg": self.g.shift.1.to_degrees().round()})
    }
    pub(crate) fn ride(&self, rows: &[Row]) -> Option<(M3, V3)> {
        self.lab.ride(&self.g, rows)
    }
    /// 물체의 바닥 가운데가 지금 있는 곳
    pub(crate) fn foot(&self) -> V3 {
        let o = &self.lab.o;
        kin::add(kin::mv(&self.r, [o.c[0], o.c[1], o.bottom]), self.t)
    }
    /// 물체의 꼭짓점들이 지금 있는 곳
    pub(crate) fn points(&self) -> Vec<V3> {
        crate::moveto::solid::faces(&self.lab.o).iter().flatten().map(|p| kin::add(kin::mv(&self.r, *p), self.t)).collect()
    }

    /// 자세 from(틱)에서 키를 따라가 시각 end 까지, 그 뒤 AFTER 동안. slick 이면 무겁고 미끄러운 물체로. 벌리기 전에 물체가 빠지면(어림이 실제와 다르다) None
    pub(crate) fn drop(&self, robot: &Robot, from: &[f64; 6], keys: &[(f64, [f64; 6])], end: f64, slick: bool) -> Option<Rest> {
        let zero = &self.lab.zero;
        let mut ps = phys::PhysScene::new(if slick { &self.lab.slick } else { &self.lab.model }, &self.lab.q0).ok()?;
        ps.w.set_state(Some(&self.g.state.0), Some(&self.g.state.1), None);
        ps.w.forward();
        let mut p = Puppet::go_on(ps, *zero, &self.g.drive);
        let mut hold = Some(p.jaw(zero));
        // 손에서 본 바닥 가운데
        let o = &self.lab.o;
        let in_hand = |p: &Puppet| {
            let ((r, t), h) = (p.went(self.lab.who), robot.tcp(&p.ps.arm()));
            kin::mtv(&h.r, kin::sub(kin::add(kin::mv(&r, [o.c[0], o.c[1], o.bottom]), t), h.p))
        };
        let (at0, mut slid) = (in_hand(&p), 0.0f64);
        let moved = |p: &Puppet| -> Vec<f64> { (0..p.ps.objects()).map(|i| if i == self.lab.who { 0.0 } else { p.ps.moved(i) }).collect() };
        let was = moved(&p);
        for i in 0..((end + AFTER) / DT) as usize {
            let t = i as f64 * DT;
            p.to(t);
            let mut g = motion::goal_at(from, keys, t.min(end));
            if let Some(at) = hold {
                slid = slid.max(kin::norm(kin::sub(in_hand(&p), at0)));
                if g[5] > at + motion::RELEASE {
                    if slid > SLIP {
                        return None;
                    }
                    hold = None;
                    p.bus.grip_limit(1.0);
                } else {
                    g[5] = g[5].max(p.jaw(zero) - motion::HOLD_STEP);
                }
            }
            p.bus.sync_goal(&g.map(|x| x.round().clamp(0.0, 4095.0) as u16));
        }
        let (r, t) = p.went(self.lab.who);
        Some(Rest { lean: r[2][2].clamp(-1.0, 1.0).acos(), foot: kin::add(kin::mv(&r, [o.c[0], o.c[1], o.bottom]), t), slid, shove: moved(&p).iter().zip(&was).map(|(a, b)| a - b).fold(0.0, f64::max) })
    }
}
