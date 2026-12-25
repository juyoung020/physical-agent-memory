//! `pam-arm rl on pick <물체>`: 집기 정책(`rl/pick.bin`)이 물체로 가서 쥐고 5 cm 든다. 켜기 · 끄기 · 스트림은 [`crate::rl`] 이 한다.
//! `pam-arm rl on place <물체> --on <물체>`: 집기가 든 뒤 같은 물체를 놓기 정책(`rl/place.bin`)이 이어받아 다른 물체 위에 놓는다.
//!
//! 물체의 자리와 메시는 켤 때 지도에서 읽고 쥘 때까지 그대로 둔다(학습도 그렇게 했다). 쥔 뒤에는 집게와 함께 움직인다고 본다.
use crate::act::Obj;
use crate::rl::{ACT, LEAD, Policy, Step};
use crate::rlgrasp::{Body, Hand, Net, Shape, observe};
use crate::source::ticks;
use kin::{M3, Robot, V3, add, col, dot, mm, mtv, mv, norm, scale, sub};
use serde_json::{Value, json};

/// 학습이 시작한 자세(모델 rad)
pub(crate) const HOME: [f64; 6] = [0.0, -0.9, 0.6, 1.3, 0.0, 0.6];
/// 정책이 되는 자리(물리에서 잰 것, 테이프 · 고리 · 상자 90 판씩: 12 cm 45, 20 cm 87, 34 cm 84, 38 cm 73, 42 cm 24, 옆으로 90° 까지는 앞과 같고 105° 부터 반).
/// 학습은 15–30 cm, 앞 ±49° 에서만 했지만 거기서 끊으면 되는 것을 거절한다(실물 2026-12-25: 331 mm 의 테이프)
const REACH: (f64, f64) = (0.12, 0.42);
const SIDE: f64 = 1.66;
/// 그 밖이라도 이 안이면 물리에서 해 보고 정할 수 있다([`Pick::wide`]). 더 먼 것은 손이 닿지 않는다
const WIDE: (f64, f64) = (0.08, 0.47);
const WIDE_SIDE: f64 = 2.1;
/// 지시문의 유사도: 학습 범위의 가운데 값(집기 · 놓기, 고른 물체, 나머지)
const COS_ACT: [f64; 2] = [0.94, 0.84];
const COS: f64 = 0.095;
const COS_REST: f64 = 0.042;
/// 성공: 가장 낮은 점이 책상에서 이만큼(m) 위로 들린 채 이어진 칸 수
const LIFT: f64 = 0.05;
const LIFT_N: u32 = 15;
/// 쥐었다는 신호 없이 집게가 빈손 자리(held::shut_empty)에 이만큼(칸) 머물면 빈손으로 닫은 것이다. 정책은 물체를 켤 때 본 자리로만 알아 스스로 다시 찾지 못하므로 끝내고 다시 보게 한다
const EMPTY_N: u32 = 8;
/// 쥐었다는 신호 없이 이 틱 아래까지 닫았다가 이만큼(틱) 다시 열어도 빈손이다. 실물에서 놓친 네 판은 모두 1359–1395 까지 닫았다가 1.4–1.6 초에 다시 열었고, 든 두 판은 한 번도 다시 열지 않았다. 가상 팔에서는 1454 에서 다시 열고 바로 든 판이 있다
const SHUT_TICK: f64 = 1400.0;
const REOPEN: f64 = 40.0;
/// 쥔 뒤 집게가 이만큼(틱) 더 닫히면 물체가 빠져나간 것이다. 가상 팔에서 들린 판은 22 틱까지, 빠져나간 판은 144 틱부터였다
const SLIP: f64 = 100.0;
/// 성공으로 세는 동안(LIFT_N 칸) 집게가 이보다(틱) 더 닫히면 미끄러지는 중이라 처음부터 다시 센다
const STILL: f64 = 20.0;
/// 손끝의 가장 낮은 자리(책상에서, m). 손가락 끝은 손끝 점보다 12 mm 아래다. 학습에서는 책상이 막았다
const FLOOR: f64 = 0.013;
/// 집게 목표의 범위(모델 rad): 학습과 같다
const JAW: (f64, f64) = (-0.16094, 1.97);
/// 서보에 보내는 목표가 관절을 앞서는 한계(rad, 111 틱). 부하가 앞섬에 비례해(130 틱이면 955) 이보다 크면 서보 서버가 충돌로 보고 멈춘다(900)
const PUSH: f64 = 0.17;
/// 한계의 80 % 넘게 미는데 이보다 느린(rad/s) 관절이 이만큼(칸) 이어지면 무엇에 막힌 것이다. 힘을 줄여 서버의 부하 정지가 걸리지 않으므로 여기서 멈춘다.
/// 2 s 인 까닭: 물체를 물며 책상이나 물체를 잠깐 누르는 것은 흔하다. 0.2 s 면 막힌 37 판 가운데 28 판이, 2 s 면 8 판 가운데 1 판이 물리에서는 들렸다(`rl bench`)
const STUCK_V: f64 = 0.1;
const STUCK_N: u32 = 100;
/// 놓기: 놓은 물체의 가운데가 둘 곳 가운데에서 이 안(m)이고, 손끝이 물체에서 이만큼(m) 떨어진 채 이만큼(칸) 이어지면 끝난 것이다. 학습의 성공과 같다
pub(crate) const PLACE_R: f64 = 0.045;
const AWAY: f64 = 0.03;
const AWAY_N: u32 = 15;
/// 둘 곳이 되는 범위(물리에서 잰 것, 든 48 판 가운데 놓인 것: 14 cm 30, 18 cm 43, 38 cm 46, 42 cm 33, 옆으로 95° 까지 47, 110° 29). 배운 것은 15–34 cm, 74° 안
const ONTO: (f64, f64) = (0.12, 0.42);
const ONTO_SIDE: f64 = 1.75;
/// 놓기: 집게가 정말로 이만큼(틱) 벌어져야 놓은 것이다. 서보 서버는 목표가 벌어지면 바로 놓았다고 하는데, 턱은 0.1 s 뒤에야 열리고 그 사이 손은 3 cm 내려간다
const OPEN: f64 = 8.0;
/// 쥠 신호는 두 턱이 물체를 문 뒤 2–3칸에 오고 그 사이 손은 이미 물체를 든다. 집게가 그 뒤로 이만큼(틱) 안에서만 움직인 첫 칸을 문 때로 본다
const BITE: f64 = 7.0;
const BITE_N: usize = 12;

/// 이어서 놓을 곳
#[derive(Clone)]
struct Onto {
    net: std::sync::Arc<Net>,
    /// `Pick::others` 안의 번호
    at: usize,
    /// 놓기 정책이 맡았나
    on: bool,
    away: u32,
    /// 이어받을 때의 집게(틱)
    jaw: f64,
}

#[derive(Clone)]
pub(crate) struct Pick {
    net: std::sync::Arc<Net>,
    robot: Robot,
    vol: kin::ArmVolume,
    t: Shape,
    /// 집을 물체의 메시(물체 틀)
    tris: Vec<[V3; 3]>,
    /// 미리 돌려 볼 때 턱에 밀려 지도 자리에서 벗어난 만큼. 정책은 실물에서처럼 이를 모른다
    slid: V3,
    /// 켤 때의 자리(미리 돌려 본 뒤 되돌린다)
    from: (V3, M3),
    others: Vec<Shape>,
    goal: [f64; 6],
    last: [f64; 6],
    /// 쥔 순간 집게 틀에서 본 물체의 자세
    rel: Option<(V3, M3)>,
    /// 지난 자세(새것이 뒤), 많아야 `BITE_N`
    was: std::collections::VecDeque<[f64; 6]>,
    /// 놓기로 넘길 때의 `rel`
    kept: Option<(V3, M3)>,
    up: u32,
    /// 세기 시작한 때의 집게(틱)
    up_at: f64,
    /// 서버가 쥐었다고 한 순간의 집게(틱)
    pinch: Option<f64>,
    /// 빈손으로 닫혀 있은 칸 수
    empty: u32,
    /// 쥐지 않은 채 집게가 가장 많이 닫힌 틱
    low_grip: f64,
    /// 관절마다 밀어도 안 움직인 칸 수
    stuck: [u32; 5],
    skip: Vec<V3>,
    /// 닿은 둘레 물체(`others` 번호, `told` 가 Some 일 때만 모은다)
    pub(crate) met: Vec<usize>,
    /// 지도의 자리에 들어가도 밀지 않는다고 물리가 본 둘레 물체(`others` 번호): 닿아도 서지 않는다
    pub(crate) pass: Vec<usize>,
    /// 물체가 잰 범위 밖이라는 까닭
    pub(crate) far: Option<String>,
    onto: Option<Onto>,
    /// 칸마다 신경망이 받은 것과 낸 것을 적을 곳(`rl on --obs`)
    log: Option<std::sync::Arc<std::fs::File>>,
    /// Some 이면 멈추는 규칙이 멈추지 않고 까닭만 여기 적는다(규칙이 맞는지 재는 `rl bench`)
    pub(crate) told: Option<Vec<String>>,
}

impl Pick {
    fn halt(&mut self, why: String) -> Option<Step> {
        match &mut self.told {
            Some(v) => {
                v.push(why);
                None
            }
            None => Some(Step::Stop(why)),
        }
    }
    pub(crate) fn new(net: &[u8], robot: Robot, vol: kin::ArmVolume, objs: &[Obj], id: u64) -> Result<Pick, String> {
        let p = Pick::wide(net, robot, vol, objs, id)?;
        match p.far.clone() {
            Some(why) => Err(why),
            None => Ok(p),
        }
    }
    /// 잰 범위 밖의 물체도 받는다: 그때는 `far` 에 까닭이 남고, 켜기 전에 물리에서 해 봐야 한다
    pub(crate) fn wide(net: &[u8], robot: Robot, vol: kin::ArmVolume, objs: &[Obj], id: u64) -> Result<Pick, String> {
        let shape = |o: &Obj, cos| Shape::from_tris(&o.tris, cos);
        let o = objs.iter().find(|o| o.id == id).ok_or("no such object")?;
        let t = shape(o, COS).ok_or("the map has no mesh of this object yet: look at it once more")?;
        let (r, a) = (t.p[0].hypot(t.p[1]), t.p[1].atan2(t.p[0]));
        let out = |(lo, hi): (f64, f64), side: f64| r < lo || r > hi || a.abs() > side;
        let far = out(REACH, SIDE).then(|| format!("the object is {:.0} mm away at {:.0}°; pick reaches {:.0} to {:.0} mm within {:.0}°", r * 1e3, a.to_degrees(), REACH.0 * 1e3, REACH.1 * 1e3, SIDE.to_degrees()));
        if let Some(why) = far.as_ref().filter(|_| out(WIDE, WIDE_SIDE)) {
            return Err(why.clone());
        }
        let (others, soft): (Vec<Shape>, Vec<bool>) = objs.iter().filter(|o| o.id != id).filter_map(|o| Some((shape(o, COS_REST)?, crate::moveto::solid::bends(o) || crate::moveto::solid::sheet(o)))).unzip();
        let pass = soft.iter().enumerate().filter(|x| *x.1).map(|x| x.0).collect();
        let tris = o.tris.iter().map(|f| f.map(|v| sub(v, t.p))).collect();
        Ok(Pick { net: Net::read(net)?.into(), robot, vol, from: (t.p, t.r), t, tris, slid: [0.0; 3], others, goal: HOME, last: [0.0; 6], rel: None, was: Default::default(), kept: None, up: 0, up_at: 0.0, pinch: None, empty: 0, low_grip: f64::MAX, stuck: [0; 5], skip: vec![], met: vec![], pass, far, onto: None, log: None, told: None })
    }
    /// 든 뒤 물체 `on` 위에 놓을 것이다
    pub(crate) fn then_place(&mut self, net: &[u8], objs: &[Obj], id: u64, on: u64) -> Result<(), String> {
        let o = objs.iter().find(|o| o.id == on).filter(|_| on != id).ok_or("place needs another object to put it on")?;
        let w = Shape::from_tris(&o.tris, COS_REST).ok_or("the map has no mesh of the object to put it on yet: look at it once more")?;
        let (r, a) = (w.p[0].hypot(w.p[1]), w.p[1].atan2(w.p[0]));
        if r < ONTO.0 || r > ONTO.1 || a.abs() > ONTO_SIDE {
            return Err(format!("the object to put it on is {:.0} mm away at {:.0}°; place reaches {:.0} to {:.0} mm within {:.0}°", r * 1e3, a.to_degrees(), ONTO.0 * 1e3, ONTO.1 * 1e3, ONTO_SIDE.to_degrees()));
        }
        let at = self.others.iter().position(|s| s.p == w.p && s.zlo == w.zlo).ok_or("no such object to put it on")?;
        self.onto = Some(Onto { net: Net::read(net)?.into(), at, on: false, away: 0, jaw: 0.0 });
        Ok(())
    }
    /// 두 턱이 물체를 문 때의 손
    fn bite(&self) -> Option<Hand> {
        let jaw = |q: &[f64; 6]| ticks(&self.robot, q)[5];
        let end = jaw(self.was.back()?);
        let q = self.was.iter().rev().take_while(|q| (jaw(q) - end).abs() <= BITE).last()?;
        Some(Hand::of(&self.robot, q))
    }
    fn placing(&self) -> Option<usize> {
        self.onto.as_ref().filter(|o| o.on).map(|o| o.at)
    }
    /// 놓기 정책이 맡은 동안의 끝: 아직이면 None
    fn placed(&mut self, tip: V3, hold: bool) -> Option<Step> {
        let w = self.placing()?;
        let far = self.points().map(|p| norm(sub(p, tip))).fold(f64::MAX, f64::min) > AWAY;
        let o = self.onto.as_mut()?;
        o.away = if !hold && far { o.away + 1 } else { 0 };
        if o.away < AWAY_N {
            return None;
        }
        let d = sub(self.t.p, self.others[w].p);
        let d = d[0].hypot(d[1]);
        Some(if d < PLACE_R { Step::Done } else { Step::Stop(format!("the object was let go {:.0} mm beside the middle of the other one", d * 1e3)) })
    }
    /// 팔이 들어간 둘레 물체의 점들(번호와 함께)
    fn touching(&self, q: &[f64; 6]) -> Vec<(usize, V3)> {
        let a = self.vol.at(&self.robot, q);
        let on = self.placing();
        self.others.iter().enumerate().filter(|(i, _)| Some(*i) != on && !self.pass.contains(i)).flat_map(|(i, o)| o.far.iter().map(move |g| (i, add(o.p, mv(&o.r, [g.0[0], g.0[1], g.0[2]]))))).filter(|p| a.contains(p.1)).collect()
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
            let d = mtv(&h.grip, sub(add(p, self.slid), h.fixed));
            if d[0] > -0.002 && d[0] < h.gap + 0.004 && d[1].abs() < 0.012 && d[2].abs() < 0.02 {
                (lo, hi) = (lo.min(d[0]), hi.max(d[0]));
            }
        }
        (hi - lo).max(0.0)
    }
    /// 두 턱 패드를 지나는 줄마다, 줄이 메시 속을 지나는 구간들(고정 턱 패드에서, m)
    fn walls(&self, h: &Hand) -> Vec<Vec<[f64; 2]>> {
        let local = |v: V3| mtv(&self.t.r, v);
        let (at, x, y, z) = (local(sub(h.fixed, add(self.t.p, self.slid))), local(col(&h.grip, 0)), local(col(&h.grip, 1)), local(col(&h.grip, 2)));
        let near: Vec<[V3; 3]> = self.tris.iter().map(|f| f.map(|v| [dot(sub(v, at), x), dot(sub(v, at), y), dot(sub(v, at), z)])).filter(|f| (1..3).all(|k| f.iter().any(|v| v[k] > -0.017) && f.iter().any(|v| v[k] < 0.009))).collect();
        let line = |y: f64, z: f64| {
            let mut hit: Vec<f64> = near.iter().filter_map(|f| cross(f, y, z)).collect();
            hit.sort_by(f64::total_cmp);
            hit.dedup_by(|a, b| (*a - *b).abs() < 1e-4);
            hit.chunks_exact(2).map(|s| [s[0], s[1]]).filter(|s| s[1] - s[0] > 0.002).collect()
        };
        LINES_Y.iter().flat_map(|y| LINES_Z.map(|z| (*y, z))).map(|(y, z)| line(y, z)).collect()
    }
    /// 손이 `a` 에서 `b` 로 갈 때 두 턱 사이에 있던 벽을 턱이 만큼 밀고, 두 턱에 다 닿았으면 참. 미는 힘에 물체가 버티거나 넘어지는 것은 보지 않는다
    fn shove(&mut self, a: &Hand, b: &Hand) -> bool {
        const TOUCH: f64 = 0.002;
        let (was, now) = (self.walls(a), self.walls(b));
        let (mut push, mut pull, mut shut) = (0f64, 0f64, false);
        for (was, now) in was.iter().zip(&now) {
            for w in was.iter().filter(|w| w[0] > -TOUCH && w[1] < a.gap + TOUCH) {
                let off = |s: &&[f64; 2]| (s[0] - w[0]).abs();
                let Some(s) = now.iter().min_by(|x, y| off(x).total_cmp(&off(y))).filter(|s| off(s) < STEP) else { continue };
                (push, pull) = (push.max(-s[0]), pull.max(s[1] - b.gap));
                shut |= s[1] - s[0] > b.gap - 0.001;
            }
        }
        let d = scale(col(&b.grip, 0), if push > 0.0 { push } else { -pull });
        self.slid = add(self.slid, [d[0], d[1], 0.0]);
        shut
    }
}

/// 한 칸에 손이 물체에 대해 움직이는 거리의 한계(m): 다음 칸에서 같은 벽을 찾는 데 쓴다
const STEP: f64 = 0.012;
/// 두 턱 패드를 지나는 줄들의 자리(고정 턱 패드에서, m). z 는 손끝 쪽이 음수다
const LINES_Y: [f64; 3] = [-0.0071, 0.0003, 0.0071];
const LINES_Z: [f64; 4] = [-0.0161, -0.0082, 0.0003, 0.0082];

/// x 축과 나란한 줄 (y, z) 이 삼각형을 지나는 x
fn cross(f: &[V3; 3], y: f64, z: f64) -> Option<f64> {
    let side = |a: V3, b: V3| (b[1] - a[1]) * (z - a[2]) - (b[2] - a[2]) * (y - a[1]);
    let w = [side(f[1], f[2]), side(f[2], f[0]), side(f[0], f[1])];
    let s = w[0] + w[1] + w[2];
    (s != 0.0 && w.iter().all(|v| v * s >= 0.0)).then(|| (0..3).map(|i| w[i] * f[i][0]).sum::<f64>() / s)
}

impl Policy for Pick {
    fn robot(&self) -> &Robot {
        &self.robot
    }
    fn begin(&mut self, q: &[f64; 6]) {
        (self.goal, self.last, self.up, self.empty, self.low_grip, self.stuck) = (*q, [0.0; 6], 0, 0, f64::MAX, [0; 5]);
        if let Some(o) = self.onto.as_mut().filter(|o| o.on) {
            // 미리 돌려 볼 때 놓은 것을 되돌린다
            (o.away, o.jaw, self.rel) = (0, ticks(&self.robot, q)[5], self.kept);
        } else {
            (self.rel, self.slid, (self.t.p, self.t.r)) = (None, [0.0; 3], self.from);
        }
        self.was.clear();
        self.skip = self.touching(q).into_iter().map(|p| p.1).collect();
    }
    fn step(&mut self, q: &[f64; 6], qd: &[f64; 6], hold: bool) -> Step {
        // 물려고 집게를 끝까지 닫는 동안 닿은 것은 넘긴다: 손은 이미 거기 있고 남은 것은 드는 것이다. 실물에서 테이프 벽을 문 채 옆 종이 때문에 섰다(2026-12-25)
        let near = self.touching(q);
        if self.rel.is_none() && self.goal[5] <= JAW.0 {
            self.skip.extend(near.into_iter().map(|p| p.1));
        } else if let Some((i, p)) = near.into_iter().find(|p| !self.skip.contains(&p.1)) {
            if self.told.is_some() {
                self.met.push(i);
            }
            if let Some(s) = self.halt(format!("the arm came to an object at ({:.0}, {:.0}) mm", p[0] * 1e3, p[1] * 1e3)) {
                return s;
            }
        }
        let hand = Hand::of(&self.robot, q);
        if self.was.len() == BITE_N {
            self.was.pop_front();
        }
        self.was.push_back(*q);
        // 쥐면 집게를 따라가고, 놓치면 놓친 자리에 있다고 본다
        if let Some((p, r)) = &self.rel {
            (self.t.p, self.t.r) = (add(hand.tip, mv(&hand.grip, *p)), mm(&hand.grip, r));
        } else if let Some(h) = self.bite().filter(|_| hold) {
            let c: [V3; 3] = std::array::from_fn(|j| mtv(&h.grip, col(&self.t.r, j)));
            self.rel = Some((mtv(&h.grip, sub(self.t.p, h.tip)), std::array::from_fn(|i| std::array::from_fn(|j| c[j][i]))));
        }
        if !hold {
            self.rel = None;
        }
        let grip = ticks(&self.robot, q)[5];
        if let Some(end) = self.placed(hand.tip, hold) {
            return end;
        }
        let on = self.placing();
        if on.is_none() && (self.empty >= EMPTY_N || self.low_grip < SHUT_TICK && grip > self.low_grip + REOPEN) {
            if let Some(s) = self.halt("the jaws closed on nothing: look at the object again, then turn pick on again".into()) {
                return s;
            }
        }
        if !(hold && self.low() > LIFT) {
            self.up = 0;
        } else if self.up == 0 || grip < self.up_at - STILL {
            (self.up, self.up_at) = (1, grip);
        } else {
            self.up += 1;
        }
        if on.is_none() && self.up >= LIFT_N {
            return Step::Done;
        }
        let b = Body { q: *q, qd: *qd, goal: self.goal, last: self.last, hand, desk: kin::DESK_Z, held: hold, act: if on.is_some() { [COS_ACT[1], COS_ACT[0]] } else { COS_ACT } };
        let others: Vec<&Shape> = self.others.iter().enumerate().filter(|(i, _)| Some(*i) != on).map(|(_, o)| o).collect();
        let net = self.onto.as_ref().filter(|o| o.on).map_or(&self.net, |o| &o.net);
        let seen = observe(&b, &self.t, on.map(|i| (&self.others[i], COS)), &others);
        let a = net.run(&seen);
        if let Some(f) = &self.log {
            let line = json!({"t": crate::source::now(), "q": q, "qd": qd, "hold": hold, "goal": self.goal, "raw": seen.raw, "sets": seen.sets, "act": a});
            let _ = std::io::Write::write_all(&mut &**f, format!("{line}\n").as_bytes());
        }
        self.last = a.map(|x| x.clamp(-1.0, 1.0));
        for i in 0..6 {
            let (lo, hi) = self.robot.limits.get(i).copied().unwrap_or(JAW);
            self.goal[i] = (self.goal[i] + ACT[i] * self.last[i]).clamp(q[i] - LEAD, q[i] + LEAD).clamp(lo, hi);
        }
        // 정책이 가장 닫은 목표는 실물 틱으로 1353 이라 거기 걸면 얇은 벽과 빈손이 몇 틱 차이로 선다: 서보의 끝까지 닫게 한다. 정책이 보는 목표는 그대로다
        let shut = if self.goal[5] <= JAW.0 { kin::model_from_ticks(&crate::source::zero(&self.robot), &[kin::GRIP_TICK0; 6])[5] } else { self.goal[5] };
        // 목표가 책상 밑이면 책상에 닿는 데까지만 보낸다. 정책이 보는 목표는 그대로 둔다
        let part = |k: f64| -> [f64; 6] { std::array::from_fn(|i| if i < 5 { q[i] + k * (self.goal[i] - q[i]).clamp(-PUSH, PUSH) } else { shut }) };
        let deep = |g: &[f64; 6]| Hand::of(&self.robot, g).tip[2] - kin::DESK_Z < FLOOR.min(hand.tip[2] - kin::DESK_Z);
        let k = (0..=8).rev().map(|k| k as f64 / 8.0).find(|&k| !deep(&part(k))).unwrap_or(0.0);
        let go = part(k);
        for i in 0..5 {
            self.stuck[i] = if (go[i] - q[i]).abs() > 0.8 * PUSH && qd[i].abs() < STUCK_V { self.stuck[i] + 1 } else { 0 };
            if self.stuck[i] >= STUCK_N {
                if let Some(s) = self.halt(format!("joint {} pushes but does not move: something is in the way", i + 1)) {
                    return s;
                }
            }
        }
        Step::Go(go)
    }
    fn record(&mut self, to: std::fs::File) {
        self.log = Some(to.into());
    }
    fn view(&self, q: &[f64; 6]) -> Value {
        let h = Hand::of(&self.robot, q);
        let d = self.points().map(|p| norm(sub(p, h.tip))).fold(f64::MAX, f64::min);
        json!({"tip_to_object_mm": (d * 1e3).round(), "lifted_mm": (self.low().max(0.0) * 1e3).round(), "tip_over_desk_mm": ((h.tip[2] - kin::DESK_Z) * 1e3).round(), "grip_ticks": ticks(&self.robot, q)[5].round()})
    }
    /// 빈손으로 닫았는지도 여기서 센다. 미리 돌려 볼 때는 부르지 않는다: 그때의 쥠은 어림이라 빈손으로 치면 들 수 있는 것까지 막는다
    fn holds(&mut self, q: &[f64; 6], says: bool) -> bool {
        let t = ticks(&self.robot, q)[5];
        let shut = self.rel.is_some() && self.onto.as_ref().is_some_and(|o| o.on && t < o.jaw + OPEN);
        let says = says || shut;
        if !says {
            self.pinch = None;
        }
        let held = says && !crate::held::shut_empty(t) && t > *self.pinch.get_or_insert(t) - SLIP;
        self.empty = if !held && crate::held::shut_empty(t) { self.empty + 1 } else { 0 };
        self.low_grip = if held { f64::MAX } else { self.low_grip.min(t) };
        held
    }
    fn grips(&self) -> bool {
        true
    }
    fn lets_go(&self) -> bool {
        self.placing().is_some()
    }
    /// 손 안의 자세는 쥔 순간의 것을 잇는다
    fn hand(&mut self, place: bool) -> Result<(), String> {
        if place && self.rel.is_none() {
            return Err("nothing is held to place".into());
        }
        self.kept = self.rel;
        self.onto.as_mut().ok_or("no object to put it on")?.on = place;
        Ok(())
    }
    /// 물체를 두 턱 사이에 둔 채 닫으면 그 폭에서 막힌다. 쥔 뒤에는 여는 명령이 올 때까지 놓치지 않는다
    fn squeeze(&mut self, q: &[f64; 6], next: &mut [f64; 6]) -> bool {
        if let (Some(o), true) = (self.onto.as_ref().filter(|o| o.on), self.rel.is_some()) {
            // 이어받아 쥐고 있다: 더 닫히지 않고, 조금 벌어진 것은 놓은 것이 아니다
            next[5] = next[5].max(q[5]);
            return ticks(&self.robot, next)[5] < o.jaw + OPEN;
        }
        let (a, b) = (Hand::of(&self.robot, q), Hand::of(&self.robot, next));
        let (w, wall) = (self.between(&a), self.rel.is_none() && self.shove(&a, &b));
        let shut = next[5] <= q[5] && (self.rel.is_some() || wall || w > 0.002 && b.gap < w + 0.001);
        if shut {
            next[5] = q[5];
        }
        shut
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 자리 at 에 선 가로세로 w, 높이 h(m) 상자
    fn block(id: u64, at: [f64; 2], w: f64, h: f64) -> Obj {
        let v = |i: usize| [at[0] + w * ((i & 1) as f64 - 0.5), at[1] + w * ((i >> 1 & 1) as f64 - 0.5), kin::DESK_Z + h * (i >> 2) as f64];
        let faces = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
        let tris = faces.iter().flat_map(|f| [[v(f[0]), v(f[1]), v(f[2])], [v(f[0]), v(f[2]), v(f[3])]]).collect();
        Obj { id, name: "box".into(), state: String::new(), last_seen: 0.0, n_obs: 0, moved_from: None, c: at, yaw: 0.0, len: w, wid: w, top: kin::DESK_Z + h, bottom: kin::DESK_Z, n_pts: 0, from_mesh: true, by: 0, outline: vec![], tris }
    }
    fn weights(name: &str) -> Vec<u8> {
        std::fs::read(kin::find_data(format!("rl/{name}.bin")).unwrap()).unwrap()
    }
    fn pick_of(objs: &[Obj]) -> Result<Pick, String> {
        let xml = kin::robot_xml();
        let robot = kin::load(&xml).unwrap();
        let vol = robot.arm_volume(&xml.parent().unwrap().join("assets"), -0.012, &["base"]).unwrap();
        Pick::new(&weights("pick"), robot, vol, objs, 7)
    }
    /// 자리 at 에 선 가로세로 4 cm, 높이 6 cm 상자를 집는 정책
    fn pick(at: [f64; 2]) -> Result<Pick, String> {
        pick_of(&[block(7, at, 0.04, 0.06)])
    }

    /// 손끝 앞에 있는 것이 전선이면 서지 않는다. 손끝만큼 높은 것은 이름이 종이여도 선다
    #[test]
    fn a_cable_does_not_stop_the_hand() {
        let tip = Hand::of(&pick([0.25, 0.0]).unwrap().robot, &HOME).tip;
        let stops = |name: &str| {
            let other = Obj { name: name.into(), ..block(9, [tip[0], tip[1]], 0.06, tip[2] - kin::DESK_Z + 0.03) };
            let mut p = pick_of(&[block(7, [0.25, 0.0], 0.04, 0.06), other]).unwrap();
            p.begin(&HOME);
            p.skip = vec![];
            matches!(p.step(&HOME, &[0.0; 6], false), Step::Stop(w) if w.contains("came to an object"))
        };
        assert!(stops("box") && !stops("cable") && stops("paper"));
    }

    /// 다가가다 옆 물체에 닿으면 서지만, 물려고 닫는 동안 닿은 것은 넘기고 든다
    #[test]
    fn a_neighbour_does_not_stop_a_closing_hand() {
        let tip = Hand::of(&pick([0.25, 0.0]).unwrap().robot, &HOME).tip;
        let mut p = pick_of(&[block(7, [0.25, 0.0], 0.04, 0.06), block(9, [tip[0], tip[1]], 0.06, tip[2] - kin::DESK_Z + 0.03)]).unwrap();
        let mut run = |goal: f64| {
            p.begin(&HOME);
            (p.skip, p.goal[5]) = (vec![], goal);
            [p.step(&HOME, &[0.0; 6], false), p.step(&HOME, &[0.0; 6], true)].iter().any(|s| matches!(s, Step::Stop(w) if w.contains("came to an object")))
        };
        assert!(run(1.0) && !run(JAW.0));
    }

    /// 집기가 끝난 자리에서 놓기가 이어받는다: 손 안의 자세를 잇고, 놓고 물러난 뒤 가운데에서 어긋난 거리로 끝을 가른다
    #[test]
    fn hands_the_held_object_over_to_place() {
        let objs = [block(7, [0.25, 0.0], 0.04, 0.06), block(3, [0.22, 0.12], 0.10, 0.02), block(9, [0.22, -0.12], 0.05, 0.05), block(5, [-0.1, 0.22], 0.10, 0.02), block(6, [0.45, 0.0], 0.10, 0.02)];
        let mut p = pick_of(&objs).unwrap();
        assert!(p.hand(true).is_err());
        assert!(p.then_place(&weights("place"), &objs, 7, 7).is_err() && p.then_place(&weights("place"), &objs, 7, 4).is_err());
        for far in [5, 6] {
            assert!(p.then_place(&weights("place"), &objs, 7, far).unwrap_err().contains("reaches"));
        }
        p.then_place(&weights("place"), &objs, 7, 3).unwrap();
        assert!(p.hand(true).is_err() && !p.lets_go());
        let rel = ([0.01, 0.02, 0.03], p.t.r);
        p.rel = Some(rel);
        p.hand(true).unwrap();
        assert_eq!(p.others[p.placing().unwrap()].p, Shape::from_tris(&objs[1].tris, COS_REST).unwrap().p);
        for (off, good) in [(0.03, true), (0.06, false)] {
            p.rel = None;
            p.begin(&HOME);
            assert!(p.lets_go() && p.rel.is_some_and(|r| r.0 == rel.0));
            p.t.p = [0.22 + off, 0.12, 0.05];
            let away = [0.22, 0.12, 0.30];
            // 쥔 동안과 손끝이 가까운 동안은 끝이 아니다
            assert!((0..2 * AWAY_N).all(|_| p.placed(away, true).is_none() && p.placed(p.t.p, false).is_none()));
            let end = (0..AWAY_N).find_map(|_| p.placed(away, false));
            assert!(matches!((&end, good), (Some(Step::Done), true) | (Some(Step::Stop(_)), false)), "{off}");
        }
        // 조금 벌어진 것은 놓은 것이 아니고, 닫는 명령에는 물체에 막혀 선다
        p.begin(&HOME);
        let zero = crate::source::zero(&p.robot);
        let jaw = ticks(&p.robot, &HOME)[5];
        let mut held = |t: f64| {
            let mut next = HOME;
            next[5] = kin::model_from_ticks(&zero, &[jaw + t; 6])[5];
            (p.squeeze(&HOME, &mut next), next[5] == HOME[5])
        };
        assert!(held(-20.0) == (true, true) && held(5.0) == (true, false) && held(12.0) == (false, false));
        // 서버가 놓았다고 해도 턱이 아직 닫혀 있으면 쥔 것이다. 턱이 열리면 놓은 것이다
        let at = |t: f64| -> [f64; 6] { std::array::from_fn(|i| if i == 5 { kin::model_from_ticks(&zero, &[jaw + t; 6])[5] } else { HOME[i] }) };
        assert!(p.holds(&at(0.0), false) && p.holds(&at(5.0), false) && !p.holds(&at(12.0), false));
        p.hand(false).unwrap();
        p.begin(&HOME);
        assert!(p.rel.is_none() && !p.lets_go());
    }

    /// 신호가 올 때까지 손이 올라간 만큼은 손 안의 자세에 들어가지 않는다
    #[test]
    fn remembers_the_object_where_the_jaws_closed_on_it() {
        let mut p = pick([0.25, 0.0]).unwrap();
        let zero = crate::source::zero(&p.robot);
        // 닫히다가 1375 틱에서 막히고, 그 뒤 두 칸은 손목이 움직인다
        let at = |jaw: f64, up: f64| -> [f64; 6] { std::array::from_fn(|i| if i == 5 { kin::model_from_ticks(&zero, &[jaw; 6])[5] } else if i == 1 { HOME[1] - up } else { HOME[i] }) };
        let (bite, end) = (at(1377.0, 0.02), at(1373.0, 0.06));
        p.begin(&HOME);
        for q in [at(1420.0, 0.0), at(1398.0, 0.01), bite, at(1374.0, 0.04)] {
            p.step(&q, &[1.0; 6], false);
        }
        let from = p.t.p;
        p.step(&end, &[1.0; 6], true);
        let (h, rel) = (Hand::of(&p.robot, &bite), p.rel.unwrap().0);
        assert!(norm(sub(add(h.tip, mv(&h.grip, rel)), from)) < 1e-9);
        assert!(norm(sub(Hand::of(&p.robot, &end).tip, h.tip)) > 0.003);
    }

    #[test]
    fn refuses_only_what_is_out_of_reach() {
        assert!([[0.25, 0.0], [0.40, 0.0], [0.05, 0.25]].iter().all(|at| pick(*at).is_ok()));
        for at in [[0.44, 0.0], [0.10, 0.0], [-0.10, 0.25]] {
            assert!(pick(at).err().unwrap().contains("reaches"));
        }
    }

    /// 쥔 뒤 조금 눌리는 것은 쥔 것이고, 많이 더 닫히면 빈손 자리에 못 미쳐도 빠져나간 것이다. 펴고 다시 쥐면 새로 센다
    #[test]
    fn jaws_that_keep_closing_have_lost_the_object() {
        let mut p = pick([0.25, 0.0]).unwrap();
        let at = |t: f64| std::array::from_fn(|i| if i == 5 { kin::model_from_ticks(&crate::source::zero(&p.robot), &[t; 6])[5] } else { HOME[i] });
        let (a, b, c) = (at(1688.0), at(1666.0), at(1446.0));
        assert!(p.holds(&a, true) && p.holds(&b, true) && !p.holds(&c, true));
        assert!(!p.holds(&c, false) && p.holds(&c, true));
    }

    /// 턱 틀에서 x 가 a 와 b 사이인 벽을 두고 HOME 에서 닫을 때 막힌 폭과 벽이 밀린 거리. turn = 한 칸에 받침을 돌리는 각(고정 턱이 벽 쪽으로 간다)
    fn shut_on(a: f64, b: f64, turn: f64) -> Option<(f64, f64)> {
        let mut p = pick([0.25, 0.0]).unwrap();
        let h = Hand::of(&p.robot, &HOME);
        let v = |i: usize| sub(add(h.fixed, mv(&h.grip, [[a, b][i & 1], [-0.05, 0.05][i >> 1 & 1], [-0.05, 0.05][i >> 2]])), p.t.p);
        let faces = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
        p.tris = faces.iter().flat_map(|f| [[v(f[0]), v(f[1]), v(f[2])], [v(f[0]), v(f[2]), v(f[3])]]).collect();
        // 성긴 점(상자)은 손에서 먼 곳에 있어 재는 데 끼지 않는다
        let mut q = HOME;
        while q[5] > JAW.0 {
            let mut next = q;
            (next[0], next[5]) = (next[0] + turn, next[5] - 0.05);
            if p.squeeze(&q, &mut next) {
                return Some((Hand::of(&p.robot, &q).gap, norm(p.slid)));
            }
            q = next;
        }
        None
    }

    #[test]
    fn jaws_push_a_thin_wall_until_both_touch_it() {
        let toward = |t: f64| {
            let p = pick([0.25, 0.0]).unwrap();
            let (a, b) = (Hand::of(&p.robot, &HOME), Hand::of(&p.robot, &[t, HOME[1], HOME[2], HOME[3], HOME[4], HOME[5]]));
            dot(sub(b.fixed, a.fixed), col(&a.grip, 0)) > 0.0
        };
        let turn = if toward(0.01) { 0.01 } else { -0.01 };
        for (a, turn) in [(0.0, 0.0), (0.008, 0.0), (0.02, turn), (0.004, turn)] {
            let (w, slid) = shut_on(a, a + 0.012, turn).unwrap_or_else(|| panic!("{a} {turn}: 놓침"));
            assert!((0.010..0.018).contains(&w), "{a} {turn}: {w}");
            assert!(a > 0.0 || slid < 0.003, "{slid}");
        }
        // 턱이 통째로 박힌 덩어리와 턱 밖의 벽은 쥔 것이 아니다
        assert_eq!(shut_on(-0.05, 0.10, 0.0), None);
        assert_eq!(shut_on(0.10, 0.112, 0.0), None);
    }

    /// 빈손으로 닫힌 채 머물면 다시 보라고 끝낸다. 쥐었거나 잠깐 닫힌 것은 끝내지 않는다
    #[test]
    fn gives_up_when_the_jaws_close_on_nothing() {
        let mut p = pick([0.25, 0.0]).unwrap();
        let zero = crate::source::zero(&p.robot);
        let at = |t: f64| -> [f64; 6] { std::array::from_fn(|i| if i == 5 { kin::model_from_ticks(&zero, &[t; 6])[5] } else { HOME[i] }) };
        let (shut, wall) = (at(1343.0), at(1359.0));
        let mut run = |q: &[f64; 6], hold: bool, n: u32| {
            p.begin(q);
            (0..n).find_map(|_| {
                let held = p.holds(q, hold);
                if let Step::Stop(why) = p.step(q, &[1.0; 6], held) { Some(why) } else { None }
            })
        };
        // 얇은 벽은 1359 틱에 선다
        assert!(run(&shut, false, EMPTY_N).unwrap().contains("closed on nothing"));
        assert_eq!(run(&shut, false, EMPTY_N - 1), None);
        assert_eq!(run(&wall, true, 3 * EMPTY_N), None);
        assert_eq!(run(&wall, false, 3 * EMPTY_N), None);
        // 닫았다가 다시 연다: 쥔 적이 없으면 끝낸다. 넓게 열린 채 여닫는 것과 쥔 동안의 흔들림은 아니다
        let mut reopen = |low: f64, high: f64, hold: bool| {
            p.begin(&HOME);
            p.holds(&at(low), hold);
            let held = p.holds(&at(high), hold);
            matches!(p.step(&at(high), &[1.0; 6], held), Step::Stop(w) if w.contains("closed on nothing"))
        };
        assert!(reopen(1359.0, 1410.0, false) && reopen(1395.0, 1440.0, false));
        assert!(!reopen(1395.0, 1430.0, false) && !reopen(1454.0, 1510.0, false) && !reopen(1395.0, 1440.0, true));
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
