//! `pam-arm rl on pick <물체>`: 집기 정책(`rl/pick.bin`)이 물체로 가서 쥐고 5 cm 든다. 켜기 · 끄기 · 스트림은 [`crate::rl`] 이 한다.
//!
//! 물체의 자리와 메시는 켤 때 지도에서 읽고 쥘 때까지 그대로 둔다(학습도 그렇게 했다). 쥔 뒤에는 집게와 함께 움직인다고 본다.
use crate::act::Obj;
use crate::rl::{ACT, LEAD, Policy, Step};
use crate::rlgrasp::{Body, Hand, Net, Shape, observe};
use crate::source::ticks;
use kin::{M3, Robot, V3, add, col, mm, mtv, mv, norm, sub};
use serde_json::{Value, json};

/// 학습이 시작한 자세(모델 rad)
pub(crate) const HOME: [f64; 6] = [0.0, -0.9, 0.6, 1.3, 0.0, 0.6];
/// 학습이 물체를 둔 자리: 받침대에서 15–30 cm, 앞 ±49°. 이만큼 더 벗어나면 켜지 않는다
const REACH: (f64, f64) = (0.13, 0.33);
const SIDE: f64 = 0.95;
/// 지시문의 유사도: 학습 범위의 가운데 값(집기 · 놓기, 고른 물체, 나머지)
const COS_ACT: [f64; 2] = [0.94, 0.84];
const COS: f64 = 0.095;
const COS_REST: f64 = 0.042;
/// 성공: 가장 낮은 점이 책상에서 이만큼(m) 위로 들린 채 이어진 칸 수
const LIFT: f64 = 0.05;
const LIFT_N: u32 = 15;
/// 빈손으로 닫으면 1339–1354 틱에서 멈춘다. 펜은 1369, 면도기는 1364 부터
const HELD_TICK: f64 = 1358.0;
/// 손끝의 가장 낮은 자리(책상에서, m). 손가락 끝은 손끝 점보다 12 mm 아래다. 학습에서는 책상이 막았다
const FLOOR: f64 = 0.013;
/// 집게 목표의 범위(모델 rad): 학습과 같다
const JAW: (f64, f64) = (-0.16094, 1.97);
/// 서보에 보내는 목표가 관절을 앞서는 한계(rad, 111 틱). 부하가 앞섬에 비례해(130 틱이면 955) 이보다 크면 서보 서버가 충돌로 보고 멈춘다(900)
const PUSH: f64 = 0.17;
/// 한계의 80 % 넘게 미는데 이보다 느린(rad/s) 관절이 이만큼 이어지면 무엇에 막힌 것이다. 힘을 줄여 서버의 부하 정지가 걸리지 않으므로 여기서 멈춘다
const STUCK_V: f64 = 0.1;
const STUCK_N: u32 = 10;

pub(crate) struct Pick {
    net: Net,
    robot: Robot,
    vol: kin::ArmVolume,
    t: Shape,
    /// 켤 때의 자리(미리 돌려 본 뒤 되돌린다)
    from: (V3, M3),
    others: Vec<Shape>,
    goal: [f64; 6],
    last: [f64; 6],
    /// 쥔 순간 집게 틀에서 본 물체의 자세
    rel: Option<(V3, M3)>,
    up: u32,
    /// 관절마다 밀어도 안 움직인 칸 수
    stuck: [u32; 5],
    skip: Vec<V3>,
}

impl Pick {
    pub(crate) fn new(net: &[u8], robot: Robot, vol: kin::ArmVolume, objs: &[Obj], id: u64) -> Result<Pick, String> {
        let shape = |o: &Obj, cos| Shape::from_tris(&o.tris, cos);
        let o = objs.iter().find(|o| o.id == id).ok_or("no such object")?;
        let t = shape(o, COS).ok_or("the map has no mesh of this object yet: look at it once more")?;
        let (r, a) = (t.p[0].hypot(t.p[1]), t.p[1].atan2(t.p[0]));
        if r < REACH.0 || r > REACH.1 || a.abs() > SIDE {
            return Err(format!("the object is {:.0} mm away at {:.0}°; pick was trained for {:.0} to {:.0} mm within {:.0}°", r * 1e3, a.to_degrees(), REACH.0 * 1e3, REACH.1 * 1e3, SIDE.to_degrees()));
        }
        let others = objs.iter().filter(|o| o.id != id).filter_map(|o| shape(o, COS_REST)).collect();
        Ok(Pick { net: Net::read(net)?, robot, vol, from: (t.p, t.r), t, others, goal: HOME, last: [0.0; 6], rel: None, up: 0, stuck: [0; 5], skip: vec![] })
    }
    fn touching(&self, q: &[f64; 6]) -> Vec<V3> {
        let a = self.vol.at(&self.robot, q);
        self.others.iter().flat_map(|o| o.far.iter().map(move |g| add(o.p, mv(&o.r, [g.0[0], g.0[1], g.0[2]])))).filter(|p| a.contains(*p)).collect()
    }
    fn points(&self) -> impl Iterator<Item = V3> + '_ {
        self.t.far.iter().map(|g| add(self.t.p, mv(&self.t.r, [g.0[0], g.0[1], g.0[2]])))
    }
    /// 물체의 가장 낮은 점(책상에서)
    fn low(&self) -> f64 {
        self.points().map(|p| p[2]).fold(f64::MAX, f64::min) - kin::DESK_Z
    }
    /// 두 턱 사이에 든 물체의 폭: 없으면 0
    fn between(&self, h: &Hand) -> f64 {
        let (mut lo, mut hi) = (f64::MAX, f64::MIN);
        for p in self.points() {
            let d = mtv(&h.grip, sub(p, h.fixed));
            if d[0] > -0.002 && d[0] < h.gap + 0.004 && d[1].abs() < 0.012 && d[2].abs() < 0.02 {
                (lo, hi) = (lo.min(d[0]), hi.max(d[0]));
            }
        }
        (hi - lo).max(0.0)
    }
}

impl Policy for Pick {
    fn robot(&self) -> &Robot {
        &self.robot
    }
    fn begin(&mut self, q: &[f64; 6]) {
        (self.goal, self.last, self.rel, self.up, self.stuck) = (*q, [0.0; 6], None, 0, [0; 5]);
        (self.t.p, self.t.r) = self.from;
        self.skip = self.touching(q);
    }
    fn step(&mut self, q: &[f64; 6], qd: &[f64; 6], hold: bool) -> Step {
        if let Some(p) = self.touching(q).into_iter().find(|p| !self.skip.contains(p)) {
            return Step::Stop(format!("the arm came to an object at ({:.0}, {:.0}) mm", p[0] * 1e3, p[1] * 1e3));
        }
        let hand = Hand::of(&self.robot, q);
        let back = |v: V3| mtv(&hand.grip, v);
        let turn = |r: &M3| -> M3 {
            let c: [V3; 3] = std::array::from_fn(|j| back(col(r, j)));
            std::array::from_fn(|i| std::array::from_fn(|j| c[j][i]))
        };
        // 쥐면 집게를 따라가고, 놓치면 놓친 자리에 있다고 본다
        if let Some((p, r)) = &self.rel {
            (self.t.p, self.t.r) = (add(hand.tip, mv(&hand.grip, *p)), mm(&hand.grip, r));
        } else if hold {
            self.rel = Some((back(sub(self.t.p, hand.tip)), turn(&self.t.r)));
        }
        if !hold {
            self.rel = None;
        }
        self.up = if hold && self.low() > LIFT { self.up + 1 } else { 0 };
        if self.up >= LIFT_N {
            return Step::Done;
        }
        let b = Body { q: *q, qd: *qd, goal: self.goal, last: self.last, hand, desk: kin::DESK_Z, held: hold, act: COS_ACT };
        let a = self.net.run(&observe(&b, &self.t, None, &self.others.iter().collect::<Vec<_>>()));
        self.last = a.map(|x| x.clamp(-1.0, 1.0));
        for i in 0..6 {
            let (lo, hi) = self.robot.limits.get(i).copied().unwrap_or(JAW);
            self.goal[i] = (self.goal[i] + ACT[i] * self.last[i]).clamp(q[i] - LEAD, q[i] + LEAD).clamp(lo, hi);
        }
        // 목표가 책상 밑이면 책상에 닿는 데까지만 보낸다. 정책이 보는 목표는 그대로 둔다
        let part = |k: f64| -> [f64; 6] { std::array::from_fn(|i| if i < 5 { q[i] + k * (self.goal[i] - q[i]).clamp(-PUSH, PUSH) } else { self.goal[5] }) };
        let deep = |g: &[f64; 6]| Hand::of(&self.robot, g).tip[2] - kin::DESK_Z < FLOOR.min(hand.tip[2] - kin::DESK_Z);
        let k = (0..=8).rev().map(|k| k as f64 / 8.0).find(|&k| !deep(&part(k))).unwrap_or(0.0);
        let go = part(k);
        for i in 0..5 {
            self.stuck[i] = if (go[i] - q[i]).abs() > 0.8 * PUSH && qd[i].abs() < STUCK_V { self.stuck[i] + 1 } else { 0 };
            if self.stuck[i] >= STUCK_N {
                return Step::Stop(format!("joint {} pushes but does not move: something is in the way", i + 1));
            }
        }
        Step::Go(go)
    }
    fn view(&self, q: &[f64; 6]) -> Value {
        let h = Hand::of(&self.robot, q);
        let d = self.points().map(|p| norm(sub(p, h.tip))).fold(f64::MAX, f64::min);
        json!({"tip_to_object_mm": (d * 1e3).round(), "lifted_mm": (self.low().max(0.0) * 1e3).round(), "tip_over_desk_mm": ((h.tip[2] - kin::DESK_Z) * 1e3).round(), "grip_ticks": ticks(&self.robot, q)[5].round()})
    }
    fn holds(&self, q: &[f64; 6], says: bool) -> bool {
        says && ticks(&self.robot, q)[5] > HELD_TICK
    }
    fn grips(&self) -> bool {
        true
    }
    /// 물체를 두 턱 사이에 둔 채 닫으면 그 폭에서 막힌다. 미끄러짐 · 밀림은 보지 않는다
    fn squeeze(&self, q: &[f64; 6], next: &mut [f64; 6]) -> bool {
        let w = self.between(&Hand::of(&self.robot, q));
        let shut = next[5] <= q[5] && w > 0.002 && Hand::of(&self.robot, next).gap < w + 0.001;
        if shut {
            next[5] = q[5];
        }
        shut
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 자리 at 에 선 가로세로 4 cm, 높이 6 cm 상자를 집는 정책
    fn pick(at: [f64; 2]) -> Result<Pick, String> {
        let xml = kin::robot_xml();
        let robot = kin::load(&xml).unwrap();
        let vol = robot.arm_volume(&xml.parent().unwrap().join("assets"), -0.012, &["base"]).unwrap();
        let v = |i: usize| [at[0] + 0.04 * (i & 1) as f64 - 0.02, at[1] + 0.04 * (i >> 1 & 1) as f64 - 0.02, kin::DESK_Z + 0.06 * (i >> 2) as f64];
        let faces = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
        let tris = faces.iter().flat_map(|f| [[v(f[0]), v(f[1]), v(f[2])], [v(f[0]), v(f[2]), v(f[3])]]).collect();
        let o = Obj { id: 7, name: "box".into(), state: String::new(), last_seen: 0.0, n_obs: 0, moved_from: None, c: at, yaw: 0.0, len: 0.04, wid: 0.04, top: kin::DESK_Z + 0.06, bottom: kin::DESK_Z, n_pts: 0, from_mesh: true, outline: vec![], tris };
        Pick::new(&std::fs::read(kin::find_data("rl/pick.bin").unwrap()).unwrap(), robot, vol, &[o], 7)
    }

    #[test]
    fn refuses_what_it_was_not_trained_for() {
        assert!(pick([0.25, 0.0]).is_ok());
        for at in [[0.40, 0.0], [0.10, 0.0], [0.05, 0.25]] {
            assert!(pick(at).err().unwrap().contains("trained for"));
        }
    }

    #[test]
    fn stays_under_the_load_stop_and_gives_up_when_stuck() {
        let mut p = pick([0.25, 0.0]).unwrap();
        p.begin(&HOME);
        // 팔이 전혀 따라오지 않는다: 목표는 PUSH 안에 머물고, 막힌 것으로 보고 멈춘다
        for i in 0..100 {
            p.goal[1] = HOME[1] + LEAD;
            match p.step(&HOME, &[0.0; 6], false) {
                Step::Go(g) => assert!((0..5).all(|k| (g[k] - HOME[k]).abs() < PUSH + 1e-9)),
                Step::Stop(why) => {
                    assert!(why.contains("does not move") && i >= STUCK_N as usize - 1, "{i}: {why}");
                    return;
                }
                Step::Done => panic!("쥐지 않고 끝남"),
            }
        }
        panic!("막혔는데 멈추지 않음");
    }
}
