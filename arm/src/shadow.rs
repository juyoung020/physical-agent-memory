//! 그림자 물리: 실물 팔의 읽은 관절값을 지도의 물체로 된 물리에서 그대로 따라가, 집고 옮기고 놓는 동안 물체가 어디에 어떤 자세로 있는지 안다.
//!
//! - 팔 다섯 관절은 읽은 자리를 단단히 따라가고, 집게는 실물이 쥐는 힘으로만 다문다(지도의 모양이 실물과 몇 mm 다르다).
//! - 물체는 접촉 · 마찰 · 중력으로만 움직인다. 놓은 뒤에는 설 때까지.
//! - 실물은 쥐고 있는데 물리에서는 놓쳤으면 물체를 조금씩 옮긴 후보([`NEAR_BY`])로 되풀이해, 집게가 실물과 가장 비슷하게 닫힌 것을 쓴다([`search`]).
//!   쥔 채 옮기다 빠졌고 후보도 없으면 마지막에 쥐고 있던 자세를 놓을 때까지 붙든다. 처음부터 쥔 적이 없으면 그 물체는 내지 않는다.
//! - 후보로 바꿀 때는 [`BLEND`] 동안 이어서 옮긴다.
use crate::act::Obj;
use crate::{held, phys, sim};
use crate::moveto::solid::{KEEP, far};
use crate::source::Jaw;
use kin::{M3, Robot, V3};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

pub const HELP: &str = "pam-arm shadow <map folder> <servo_trace.jsonl>... [--put O<id> <x mm> <y mm> [turn deg]]... [--id <id>] [--late <s>]
  follows the recorded joint readings in the physics of the map and prints where the objects end (JSON);
  rigid_mm is where the object would be if it had been fixed to the gripper from the bite to the release
  --put: the object stood here before the first trace (the map folder is of another time); --id: the object the jaws take
  --late: the answer of the search for the pose in the hand comes this much later, as on the live arm (negative: as long as it took)";

/// 관절을 따라가는 이득(N·m/rad, N·m·s/rad)
const KP: f64 = 600.0;
const KD: f64 = 9.0;
/// 집게 부하 1000 = 이 토크(N·m): 서보 kp × 출력이 다 차는 오차(dynamics 의 CLIP, 123 틱)
const FULL: f64 = 28.49 * 123.0 * std::f64::consts::TAU / 4096.0;
/// 쥐는 힘(N·m): 부하가 잠깐 0 으로 읽힐 때 · 부하를 모를 때
const GRIP_NM: std::ops::Range<f64> = 0.5..2.345;
/// 패드 상자(집게 몸체 · 움직이는 턱의 틀): so101_task_robot.xml 의 fixed_jaw_pad · moving_jaw_pad
const PADS: [(&str, V3, V3); 2] = [("gripper", [-0.0174, -0.0002, -0.0842], [0.0095, 0.0086, 0.0202]), ("moving_jaw_so101_v1", [-0.0033, -0.0609, 0.0192], [0.0090, 0.0211, 0.0084])];
/// 쥔 집게는 읽은 자리보다 이만큼(rad) 더 다물려 한다: 지도의 물체가 실물보다 얇아도 문다
const PINCH: f64 = 0.061;
/// 놓은 뒤 집게가 이만큼(rad) 벌어지는 동안 물리와 실물의 집게 차이를 없앤다
const OPEN: f64 = 0.4;
/// 되풀이한 집게(rad)가 실물보다 이만큼 넘게 다물렸거나 벌어졌으면 같은 데를 문 것이 아니다(stand.rs 의 40 · 150 틱)
const JAW: std::ops::Range<f64> = -0.061..0.23;
/// 집게가 이만큼(rad) 닫히다 이 속도(rad/s) 아래로 느려지면 무엇을 누르는 것, 이만큼(rad) 벌어지면 놓는 것
const CLOSED: f64 = 0.2;
const CREEP: f64 = 0.8;
const LET_GO: f64 = 0.015;
/// 문 뒤 이만큼(s) 있다가 물렸나 본다
const CHECK: f64 = 0.15;
/// 손 안에서 이만큼(m) 넘게 옮겨 갔으면 놓친 것
const SLIP: f64 = 0.03;
/// 후보로 바꿀 때 잇는 시간(s)
const BLEND: f64 = 0.3;
/// 후보를 찾는 것은 한 번 쥘 때 이만큼까지
const TRIES: usize = 2;
/// 후보의 비용: 집게 각 차이(rad) · 옮긴 거리(m) · 돌린 각(rad)의 크기
const SIGMA: (f64, f64, f64) = (0.023, 0.010, 0.15);
/// 지도의 두께가 실제 집게보다 이만큼(m) 넘게 두꺼우면 고친다
const SAME_WIDTH: f64 = 0.002;
/// 되풀이는 건드리기 이만큼(걸음) 앞에서, 길어도 물기 이만큼 앞에서 시작한다
const LEAD: usize = 15;
const BACK: usize = 120;
/// 놓고 이만큼(s) 지나도 서지 않으면 안 낸다
const UNREST: f64 = 3.0;
/// 한 세계에서 두께를 고칠 수 있는 번 수
const THIN: usize = 6;
/// 물체를 이만큼(m, rad) 넘게 움직여야 싣는다
const MOVED: (f64, f64) = (0.002, 0.05);
/// 이보다 느리면(m/s, rad/s) 선 것. STILL_S 동안 그래야 한다
const SLOW: (f64, f64) = (0.005, 0.15);
const STILL_S: f64 = 0.12;
/// 읽기 사이가 이보다(s) 길면 팔이 서 있던 것으로 보고 이만큼만 돌린다
const GAP: f64 = 0.5;
/// 문 자리에서 이 안(m)에 있는 물체라야 문 것이다
const NEAR: f64 = 0.03;
/// 팔이 건드린 물체는 이 안(m)
const FAR: f64 = 0.10;
/// 자리 잡으며 이만큼(m) 넘게 움직인 물체는 지도의 모양이 틀린 것: 내지 않는다
const UNFIT: f64 = 0.015;
/// 다른 것에 얹힌 물체의 겹침은 이만큼(m)까지 들어 올려 푼다
const RAISE: f64 = 0.012;
/// 지도의 자리에서 못 물면 이만큼(m, rad) 옮기고 돌려 가며(stand.rs 와 같음)
const NEAR_BY: [([f64; 2], f64); 13] = {
    let (a, b, t) = (0.007, 0.012, 0.09);
    [([0.0, 0.0], 0.0), ([a, 0.0], 0.0), ([-a, 0.0], 0.0), ([0.0, a], 0.0), ([0.0, -a], 0.0), ([0.0, 0.0], t), ([0.0, 0.0], -t), ([b, 0.0], 0.0), ([-b, 0.0], 0.0), ([0.0, b], 0.0), ([0.0, -b], 0.0), ([a, a], t), ([-a, -a], -t)]
};

pub use slam::stream::Moved;

/// 읽은 관절값 하나
#[derive(Clone, Copy, Debug)]
pub struct Reading {
    pub t: f64,
    pub ticks: [f64; 6],
    pub jaw: Jaw,
}

/// 물리에 넣는 한 걸음: 관절 목표(모델 rad), 집게가 무엇을 누르나([`Press`]), 단계 수
#[derive(Clone, Copy)]
struct Cmd {
    q: [f64; 6],
    hold: bool,
    /// 쥔 집게의 힘(N·m)
    nm: f64,
    n: usize,
}

type At = (V3, M3);

/// 손이 책상에 닿으면 읽은 각은 링크보다 몇 mm 더 간다. 그대로 따라가면 물리의 팔이 책상을 누르며 끌린다: 패드가 책상 밑이면 손을 기울기 그대로 곧장 올린 각
fn above_desk(robot: &Robot, q: &[f64; 6]) -> [f64; 6] {
    let w = robot.frames(q);
    let low = PADS.iter().filter_map(|(n, p, s)| {
        let b = w[robot.body_index(n)?];
        Some(kin::add(b.p, kin::mv(&b.r, *p))[2] - (0..3).map(|k| (b.r[2][k] * s[k]).abs()).sum::<f64>())
    }).fold(f64::MAX, f64::min);
    let up = kin::DESK_Z + 0.0003 - low;
    if up <= 0.0 {
        return *q;
    }
    let t = robot.tcp_in(&w);
    match robot.tcp_ik(kin::add(t.p, [0.0, 0.0, up]), kin::col(&t.r, 0), &[q[0], q[1], q[2], q[3], q[4]]) {
        Some((a, e)) if e < 0.001 && (0..5).all(|k| (a[k] - q[k]).abs() < 0.15) => [a[0], a[1], a[2], a[3], a[4], q[5]],
        _ => *q,
    }
}

/// 집게 틀의 자세 rel 을 세계로
fn out_of(g: &At, rel: &At) -> At {
    (kin::add(g.0, kin::mv(&g.1, rel.0)), kin::mm(&g.1, &rel.1))
}
fn angle(a: &M3, b: &M3) -> f64 {
    let tr: f64 = (0..3).map(|i| (0..3).map(|k| a[k][i] * b[k][i]).sum::<f64>()).sum();
    ((tr - 1.0) / 2.0).clamp(-1.0, 1.0).acos()
}
/// a 에서 b 로 k(0–1)만큼
fn between(a: &At, b: &At, k: f64) -> At {
    let (p, mut q) = (kin::mat_quat(&a.1), kin::mat_quat(&b.1));
    if (0..4).map(|i| p[i] * q[i]).sum::<f64>() < 0.0 {
        q = q.map(|x| -x);
    }
    (std::array::from_fn(|i| a.0[i] + k * (b.0[i] - a.0[i])), kin::quat_mat(std::array::from_fn(|i| p[i] + k * (q[i] - p[i]))))
}

/// 집게가 닫히다 느려졌나: 무엇에 막혀 누르고 있는 것이다. 서보 서버의 신호는 문 뒤 0.3 초쯤에 오고 그 사이 팔은 이미 든다
#[derive(Default)]
struct Press {
    /// 최근 1.5 초의 (시각, 집게 rad)
    seen: std::collections::VecDeque<(f64, f64)>,
    /// 누르는 동안 가장 다물린 각
    least: Option<f64>,
}
impl Press {
    fn see(&mut self, t: f64, g: f64) -> bool {
        let speed = self.seen.back().map_or(0.0, |b| (g - b.1) / (t - b.0).max(1e-3));
        self.seen.push_back((t, g));
        while self.seen.front().is_some_and(|x| t - x.0 > 1.5) {
            self.seen.pop_front();
        }
        self.least = match self.least {
            // 벌린다
            Some(l) if g > l + LET_GO => None,
            Some(l) => Some(l.min(g)),
            None => {
                let top = self.seen.iter().map(|x| x.1).fold(f64::MIN, f64::max);
                (top - g > CLOSED && speed.abs() < CREEP).then_some(g)
            }
        };
        self.least.is_some()
    }
}

/// 지도의 물체로 지은 물리. 한 번 짓고 여러 번 쓴다
pub struct World {
    model: phys::Model,
    xml: PathBuf,
    scene: sim::Scene,
    hulls: phys::Hulls,
    objs: Vec<Obj>,
    /// 물체들이 자리 잡을 때의 팔(모델 rad)
    q0: [f64; 6],
    /// 자리 잡으며 너무 움직인 물체
    unfit: Vec<bool>,
    /// 자리 잡은 자세: 옮겨 간 만큼은 여기서부터 잰다
    rest: Vec<At>,
    /// 지도의 판의 시각(view.json 의 stamp)
    pub base_t: f64,
    /// 지도가 아직 옛 자리인 물체: 앞 그림자가 옮긴 만큼과 그때의 기준 시각. 변환은 그 기준에서 잇는다
    prior: Vec<Option<(M3, V3, f64)>>,
    /// 물체 하나를 실제 집게가 잰 두께로 고친 같은 세계들(후보 찾기가 짓는다)
    thin: [std::sync::OnceLock<phys::Model>; THIN],
}

impl World {
    /// 팔이 ticks 에 있을 때의 지도 objs 로. 전선은 넣지 않는다
    pub fn new(xml: &Path, robot: &Robot, objs: &[Obj], ticks: &[f64; 6], base_t: f64) -> Result<World, String> {
        let (mut scene, mut kept) = (sim::empty_scene(), vec![]);
        for o in objs.iter().filter(|o| !crate::moveto::solid::bends(o)) {
            if let Some(mut m) = crate::moveto::solid::solid(o, &o.name) {
                m.name = format!("O{} {}", o.id, o.name);
                if let Some((p, _)) = staves(&m.triangles().copied().collect::<Vec<_>>(), None) {
                    m.parts = p;
                }
                scene.objs.push(m);
                kept.push(o.clone());
            }
        }
        let mut hulls = phys::hulls(&scene);
        let mut model = phys::Model::from_hulls(xml, &scene, &hulls, None)?;
        if apart(&mut scene, &model.overlaps) {
            hulls = phys::hulls(&scene);
            model = phys::Model::from_hulls(xml, &scene, &hulls, None)?;
        }
        let q0 = crate::source::model_q(robot, ticks);
        let ps = phys::PhysScene::new(&model, &q0)?;
        let unfit = (0..kept.len()).map(|i| ps.settled_off(i, scene.objs[i].center) > UNFIT).collect();
        let rest = (0..kept.len()).map(|i| ps.pose(i)).collect();
        Ok(World { prior: vec![None; kept.len()], rest, base_t, thin: Default::default(), model, xml: xml.to_path_buf(), scene, hulls, objs: kept, q0, unfit })
    }
    /// 물체 i 의 자리 잡은 자세 → 자세 at 변환
    fn went(&self, i: usize, at: &At) -> (M3, V3) {
        let (p, r) = &self.rest[i];
        let d: M3 = std::array::from_fn(|a| std::array::from_fn(|b| (0..3).map(|k| at.1[a][k] * r[b][k]).sum()));
        (d, kin::sub(at.0, kin::mv(&d, *p)))
    }
}

/// 겹쳐 놓인 두 물체를 떼어 놓는다. 겹친 채 지으면 둘은 끝까지 서로 닿지 않아, 하나를 다른 것 위에 놓으면 통과한다.
/// 얹힌 것은 [`RAISE`] 안에서 들어 올리고(자리 잡으며 내려앉는다), 옆으로 겹친 것은 덜 잘리는 쪽을 자른다. 반 넘게 잘리는 것(그릇 속의 것 · 같은 것을 둘로 그린 것)은 그대로 둔다
fn apart(sc: &mut sim::Scene, pairs: &[(String, String)]) -> bool {
    let mut any = false;
    for (a, b) in pairs {
        let at = |n: &String| sc.objs.iter().position(|o| o.name == *n);
        let (Some(a), Some(b)) = (at(a), at(b)) else { continue };
        let span = |i: usize| sc.objs[i].vertices().map(|p| p[2]).fold((f64::MAX, f64::MIN), |s, z| (s.0.min(z), s.1.max(z)));
        let (hi, lo) = if span(a).0 > span(b).0 { (a, b) } else { (b, a) };
        let up = span(lo).1 - span(hi).0;
        let new = if span(hi).0 > 0.5 * (span(lo).0 + span(lo).1) && up < RAISE {
            let lift = |p: &V3| [p[0], p[1], p[2] + up];
            let o = &sc.objs[hi];
            Some((hi, sim::MeshObj::solid(&o.name, o.triangles().map(|t| t.map(|p| lift(&p))).collect(), o.parts.iter().map(|c| c.iter().map(lift).collect()).collect())))
        } else {
            let cut = |i: usize, by: usize| (i, crate::moveto::solid::trimmed(&sc.objs[i].parts, &sc.objs[by].parts, 0.001));
            let best = if cut(a, b).1.1 > cut(b, a).1.1 { cut(a, b) } else { cut(b, a) };
            (best.1.1 >= 0.5).then(|| (best.0, sim::MeshObj::solid(&sc.objs[best.0].name, sc.objs[best.0].triangles().copied().collect(), best.1.0)))
        };
        if let Some((i, m)) = new {
            sc.objs[i] = m;
            any = true;
        }
    }
    any
}

/// 물리의 팔 하나: 읽은 관절값을 따라간다
struct Puppet<'w> {
    ps: phys::PhysScene<'w>,
    /// 지난 목표
    q: [f64; 6],
    limit: [f64; 6],
    /// 집게 관절의 감쇠와 마찰: 무게 보상에 들어 있지 않아 빠르게 닫을 때 힘을 다 먹는다
    drag: (f64, f64),
    /// 물리의 집게 − 읽은 집게(쥔 동안 잼)와 그때 읽은 집게
    off: f64,
    open_from: f64,
}

impl<'w> Puppet<'w> {
    fn new(mut ps: phys::PhysScene<'w>, q: &[f64; 6]) -> Puppet<'w> {
        let d = ps.servo_params();
        let (limit, drag) = (d.limit, (d.j[5].damping, d.j[5].frictionloss));
        let mut qp = ps.w.qpos();
        (0..6).for_each(|k| qp[ps.idx.q[k]] = q[k]);
        ps.w.set_state(Some(&qp), None, None);
        ps.w.forward();
        Puppet { ps, q: *q, limit, drag, off: 0.0, open_from: 0.0 }
    }
    fn jaw(&self) -> f64 {
        self.ps.arm()[5]
    }
    fn set_jaw(&mut self, g: f64) {
        let mut qp = self.ps.w.qpos();
        qp[self.ps.idx.q[5]] = g;
        self.ps.w.set_state(Some(&qp), None, None);
    }
    /// 한 걸음. 답: 늘어난 경고 수(상태가 깨져 처음으로 돌아갔거나 접촉이 넘침)
    fn run(&mut self, c: &Cmd) -> usize {
        self.pinned(c, None)
    }
    /// 한 걸음. pin = 이 물체를 집게 틀의 이 자세에 붙든 채로
    fn pinned(&mut self, c: &Cmd, pin: Option<(usize, &At)>) -> usize {
        let from = self.q;
        let idx = self.ps.idx;
        let fade = (1.0 - (c.q[5] - self.open_from) / OPEN).clamp(0.0, 1.0);
        let shift = if c.hold { -PINCH } else { self.off * fade };
        let mut warn = 0;
        let (mut ctrl, mut tau) = (vec![0.0; self.ps.w.nu], vec![0.0; self.ps.w.nv]);
        for i in 0..c.n {
            let (qp, qv, b) = (self.ps.w.qpos(), self.ps.w.qvel(), self.ps.w.bias());
            let a = (i + 1) as f64 / c.n as f64;
            for k in 0..6 {
                let v = (c.q[k] - from[k]) / (c.n as f64 * phys::STEP_S);
                let to = from[k] + a * (c.q[k] - from[k]) + if k == 5 { shift } else { 0.0 };
                let (q, qd) = (qp[idx.q[k]], qv[idx.v[k]]);
                // 쥔 집게는 실물이 내는 힘까지만, 그 밖에는 서보의 힘으로 읽은 자리를 따라간다
                let grips = k == 5 && c.hold;
                let m = if grips { c.nm } else { self.limit[k] };
                let v = if grips { 0.0 } else { v };
                let lead = if k == 5 && !grips && v != 0.0 { self.drag.0 * v + self.drag.1 * v.signum() } else { 0.0 };
                tau[idx.v[k]] = b[idx.v[k]] + (lead + KP * (to - q) + KD * (v - qd)).clamp(-m, m);
                // 구동기는 힘을 내지 않게
                ctrl[idx.u[k]] = q;
            }
            self.ps.w.set_applied(&tau);
            warn += self.ps.w.step(Some(&ctrl), 1);
            if let Some((who, rel)) = pin {
                let (p, r) = out_of(&self.ps.grip(), rel);
                self.ps.put(who, p, &r, &[0.0; 6]);
            }
        }
        self.ps.w.forward();
        self.q = c.q;
        if c.hold {
            (self.off, self.open_from) = (self.jaw() - c.q[5], c.q[5]);
        } else if fade == 0.0 {
            self.off = 0.0;
        }
        warn
    }
    /// 두 턱 패드가 물체에 닿았나
    fn bites(&self, who: usize) -> bool {
        let t = self.ps.arm_touch();
        t.contains(&(who, 0)) && t.contains(&(who, 1))
    }
}

/// 고리의 벽 조각 수: 반지름 45 mm 에서 면과 원의 차이 0.4 mm
const STAVES: usize = 24;
/// 두 패드의 틈이 지도의 벽보다 이만큼(m) 넘게 넓으면 벽이 아니라 바깥 지름을 문 것이다
const RIM: f64 = 0.005;
/// 문 자리에서 이만큼(m) 떨어지면 지도의 두께 그대로. 토막 두께
const TAPER: f64 = 0.03;
const SLAB: f64 = 0.01;

/// 뚫린 고리(테이프)의 벽을 메시의 바깥 둘레를 따라 자른 조각들과 메시의 벽 두께. 볼록 조각 나누기는 구멍 쪽을 몇 mm 메운다.
/// wall = 집게가 잰 두께: 바깥면은 카메라가 본 것이라 두고 안쪽 면만 옮긴다. 고리가 아니면 None
fn staves(t: &[[V3; 3]], wall: Option<f64>) -> Option<(Vec<Vec<V3>>, f64)> {
    let (lo, hi) = t.iter().flatten().fold((f64::MAX, f64::MIN), |s, p| (s.0.min(p[2]), s.1.max(p[2])));
    let middle = |mut v: Vec<f64>| { v.sort_by(f64::total_cmp); v[v.len() / 2] };
    let slice = |z: f64| -> Vec<[[f64; 2]; 2]> {
        t.iter().filter_map(|t| {
            let p: Vec<[f64; 2]> = (0..3).filter_map(|k| {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                ((a[2] > z) != (b[2] > z)).then(|| { let f = (z - a[2]) / (b[2] - a[2]); [a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])] })
            }).collect();
            (p.len() == 2).then(|| [p[0], p[1]])
        }).collect()
    };
    let cuts = [0.3, 0.5, 0.7].map(|f| slice(lo + f * (hi - lo)));
    if cuts.iter().any(|c| c.len() < 8) {
        return None;
    }
    let mid: [f64; 2] = std::array::from_fn(|k| {
        let (a, b) = cuts[0].iter().flatten().fold((f64::MAX, f64::MIN), |s, p| (s.0.min(p[k]), s.1.max(p[k])));
        0.5 * (a + b)
    });
    let way = |k: usize| { let a = std::f64::consts::TAU * (k % STAVES) as f64 / STAVES as f64; [a.cos(), a.sin()] };
    // 방향마다 안 · 바깥 반지름: 가운데에서 나간 선이 면을 짝수 번 지나야 속이 빈 것이다
    let ray = |c: &[[[f64; 2]; 2]], d: [f64; 2]| -> Option<(f64, f64)> {
        let mut r: Vec<f64> = c.iter().filter_map(|[p, q]| {
            let (e, w) = ([q[0] - p[0], q[1] - p[1]], [p[0] - mid[0], p[1] - mid[1]]);
            let den = d[0] * e[1] - d[1] * e[0];
            if den.abs() < 1e-15 { return None; }
            let (r, u) = ((w[0] * e[1] - w[1] * e[0]) / den, (w[0] * d[1] - w[1] * d[0]) / den);
            (r > 0.0 && (0.0..1.0).contains(&u)).then_some(r)
        }).collect();
        r.sort_by(f64::total_cmp);
        (r.len() >= 2 && r.len() % 2 == 0 && r[0] > 0.008).then(|| (r[0], r[r.len() - 1]))
    };
    let got: Vec<Vec<(f64, f64)>> = (0..STAVES).map(|k| cuts.iter().filter_map(|c| ray(c, way(k))).collect()).collect();
    let open: usize = got.iter().map(Vec::len).sum();
    if got.iter().any(Vec::is_empty) || (open as f64) < 0.95 * (3 * STAVES) as f64 {
        return None;
    }
    // 밑이 막힌 것(컵)은 고리가 아니다: 가운데를 덮는 면이 있나
    let covers = |t: &[V3; 3]| {
        let s: [f64; 3] = std::array::from_fn(|k| { let (a, b) = (t[k], t[(k + 1) % 3]); (b[0] - a[0]) * (mid[1] - a[1]) - (b[1] - a[1]) * (mid[0] - a[0]) });
        s.iter().all(|x| *x > 0.0) || s.iter().all(|x| *x < 0.0)
    };
    if t.iter().any(covers) {
        return None;
    }
    // 위아래 폭이 다르면(원뿔 · 화분) 곧은 벽이 아니다
    let wide = |c: &Vec<[[f64; 2]; 2]>| middle((0..STAVES).filter_map(|k| ray(c, way(k)).map(|x| x.1)).collect());
    let w: Vec<f64> = cuts.iter().map(wide).collect();
    if w.iter().any(|x| (x - w[0]).abs() > 0.003) {
        return None;
    }
    let r: Vec<(f64, f64)> = got.into_iter().map(|v| (middle(v.iter().map(|x| x.0).collect()), middle(v.iter().map(|x| x.1).collect()))).collect();
    let own = middle(r.iter().map(|x| x.1 - x.0).collect());
    let parts = (0..STAVES).map(|k| {
        [k, k + 1].into_iter().flat_map(|j| {
            let ((a, b), d) = (r[j % STAVES], way(j));
            let a = wall.map_or(a, |w| b - w.max(0.001).min(b - a));
            [a, b].into_iter().flat_map(move |r| [lo, hi].map(|z| [mid[0] + r * d[0], mid[1] + r * d[1], z]))
        }).collect()
    }).collect();
    Some((parts, own))
}

/// 속이 찬 물체를 문 자리만 실제 두께 real 로, TAPER 에 걸쳐 지도의 두께 wide 로 돌아가게. u = 닫는 방향, c = 두께의 가운데(u 위), along = 물체를 따라가는 가로 방향
fn nipped(parts: &[Vec<V3>], mid: V3, u: V3, along: V3, c: f64, wide: f64, real: f64) -> Vec<Vec<V3>> {
    let at = |p: &V3| kin::dot(kin::sub(*p, mid), along);
    // 자를 때마다 점을 추린다: 모든 짝을 이으므로 둥근 물체(깡통)는 두 번 자르면 점이 수만 개가 되어 물리가 멈춘다
    let half = |p: &[V3], s: f64, h: f64| -> Vec<V3> {
        let (a, b): (Vec<V3>, Vec<V3>) = p.iter().copied().partition(|q| s * at(q) >= h);
        let mut r = a.clone();
        for x in &a {
            for y in &b {
                let (dx, dy) = (s * at(x) - h, s * at(y) - h);
                r.push(kin::add(*x, kin::scale(kin::sub(*y, *x), dx / (dx - dy))));
            }
        }
        far(&r, KEEP)
    };
    let (lo, hi) = parts.iter().flatten().map(at).fold((f64::MAX, f64::MIN), |s, x| (s.0.min(x), s.1.max(x)));
    let n = (TAPER / SLAB).round() as i32;
    let mut e: Vec<f64> = (-n..=n).map(|k| k as f64 * SLAB).filter(|x| *x > lo && *x < hi).collect();
    e.insert(0, lo);
    e.push(hi);
    let mut out = vec![];
    for w in e.windows(2) {
        for p in parts {
            let q = half(&half(&far(p, KEEP), 1.0, w[0]), -1.0, -w[1]);
            if q.len() < 4 || q.iter().map(at).fold(f64::MIN, f64::max) - q.iter().map(at).fold(f64::MAX, f64::min) < 1e-4 {
                continue;
            }
            out.push(q.iter().map(|x| {
                let k = real / wide + (1.0 - real / wide) * (at(x).abs() / TAPER).min(1.0);
                kin::add(*x, kin::scale(u, (k - 1.0) * (kin::dot(*x, u) - c)))
            }).collect());
        }
    }
    out
}

/// 물체를 실제 집게가 잰 두께로 고친 조각들. 집게 패드 사이를 지나는 곧은 선으로 지도의 면에서 두께를 잰다:
/// 선 하나에 덩어리가 하나면 문 자리만 그 방향으로 줄이고, 여럿이면(고리 · 컵) 벽 조각만 제 얇은 방향으로 줄인다. 답: 조각들, 지도의 두께
fn thinned(o: &sim::MeshObj, parts: &[Vec<V3>], mid: V3, u: V3, side: V3, real: f64) -> Option<(Vec<Vec<V3>>, f64)> {
    let ahead = kin::unit(kin::cross(u, side));
    let tris: Vec<&[V3; 3]> = o.triangles().collect();
    let mut found = vec![];
    for (a, b) in (-1..=1).flat_map(|a| (-2..=2).map(move |b| (a as f64 * 0.005, b as f64 * 0.005))) {
        let from = kin::add(mid, kin::add(kin::scale(side, a), kin::scale(ahead, b)));
        let mut at: Vec<f64> = tris.iter().filter_map(|t| cross_line(t, from, u)).collect();
        at.sort_by(f64::total_cmp);
        at.dedup_by(|a, b| (*a - *b).abs() < 1e-5);
        if at.is_empty() || at.len() % 2 > 0 {
            continue;
        }
        // 가운데에서 가장 가까운 덩어리
        let best = at.chunks(2).map(|c| (if c[0] <= 0.0 && c[1] >= 0.0 { 0.0 } else { c[0].abs().min(c[1].abs()) }, c[1] - c[0], 0.5 * (c[0] + c[1]))).min_by(|a, b| a.0.total_cmp(&b.0))?;
        if best.0 < 0.03 && best.1 > 0.0005 {
            found.push((best.1, best.2, at.len() == 2));
        }
    }
    if found.is_empty() {
        return None;
    }
    found.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (wide, c, _) = found[found.len() / 2];
    let solid = found.iter().filter(|f| f.2).count() * 2 > found.len();
    let real = real.max(0.001);
    if wide - real < SAME_WIDTH {
        return Some((parts.to_vec(), wide));
    }
    let k = real / wide;
    let squeeze = |p: &[V3], n: V3, m: f64, k: f64| -> Vec<V3> { p.iter().map(|q| kin::add(*q, kin::scale(n, (k - 1.0) * (kin::dot(*q, n) - m)))).collect() };
    let out = if solid {
        nipped(parts, mid, u, side, kin::dot(mid, u) + c, wide, real)
    } else {
        parts.iter().map(|p| {
            // 가장 얇은 가로 방향
            let (w, m, n) = (0..32).map(|i| {
                let a = std::f64::consts::PI * i as f64 / 32.0;
                let n = [a.cos(), a.sin(), 0.0];
                let (lo, hi) = p.iter().map(|q| kin::dot(*q, n)).fold((f64::MAX, f64::MIN), |s, x| (s.0.min(x), s.1.max(x)));
                (hi - lo, 0.5 * (hi + lo), n)
            }).min_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
            if w < 1.8 * wide { squeeze(p, n, m, k.max(0.1)) } else { p.clone() }
        }).collect()
    };
    Some((out, wide))
}

/// 곧은 선 from + s·u 가 삼각형을 지나는 s
fn cross_line(t: &[V3; 3], from: V3, u: V3) -> Option<f64> {
    let (e1, e2) = (kin::sub(t[1], t[0]), kin::sub(t[2], t[0]));
    let p = kin::cross(u, e2);
    let d = kin::dot(e1, p);
    if d.abs() < 1e-14 {
        return None;
    }
    let s = kin::sub(from, t[0]);
    let a = kin::dot(s, p) / d;
    let q = kin::cross(s, e1);
    let b = kin::dot(u, q) / d;
    (a >= 0.0 && b >= 0.0 && a + b <= 1.0).then(|| kin::dot(e2, q) / d)
}

/// 후보를 찾을 거리: 누구를, 어디 있던 것을, 닿기 전부터의 걸음들
#[derive(Clone)]
pub struct Query {
    who: usize,
    /// 걸음이 시작할 때의 팔과 물체
    from: [f64; 6],
    at: At,
    log: Vec<Cmd>,
    /// 문 순간의 팔(모델 rad)과 두 패드의 틈(m)
    bit: [f64; 6],
    gap: f64,
}

/// 찾은 것: 집게 틀에서 본 물체, 집게 각, 고친 두께의 세계(World::thin)
#[derive(Clone, Copy, Debug)]
pub struct Win {
    rel: At,
    jaw: f64,
    thin: Option<usize>,
    /// 고른 까닭: 비용, 집게 각 차이(rad), 물고 있던 후보 수, 비슷하게 맞은 후보들이 손 안에서 벌어진 거리(m)
    pub cost: f64,
    pub miss: f64,
    pub bit: usize,
    pub spread: f64,
}

/// 물체를 조금씩 옮겨 가며 걸음을 되풀이해, 끝까지 물고 있는 것 가운데 집게가 실물과 비슷하게 닫히고 지도의 자리에서 덜 옮긴 것. 그 물체만 있는 세계라 빠르다
pub fn search(w: &World, q: &Query) -> (Option<Win>, Value) {
    let mut note = json!({"gap_mm": (q.gap * 1e4).round() / 10.0});
    (hunt(w, q, &mut note), note)
}

fn hunt(w: &World, q: &Query, note: &mut Value) -> Option<Win> {
    let mut hulls = w.hulls.clone();
    let o = &w.scene.objs[q.who];
    // 문 순간의 패드 사이 선을, 지도에 놓인 물체의 틀로
    let (mut wide, mut fixed) = (0.0, false);
    if phys::soft(&o.name).is_none() {
        let mut p = Puppet::new(phys::PhysScene::new(&w.model, &w.q0).ok()?, &q.bit);
        p.ps.w.forward();
        let [a, b] = p.ps.pads_at();
        let (r, t) = w.went(q.who, &q.at);
        let back = |x: V3| kin::mtv(&r, kin::sub(x, t));
        let u = kin::unit(kin::sub(back(b), back(a)));
        let side = kin::unit(kin::cross(u, if u[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] }));
        let own = phys::hull_pieces(o).1;
        let c = phys::hull_pieces(o).0;
        let own: Vec<Vec<V3>> = own.iter().map(|p| p.iter().map(|x| kin::add(*x, c)).collect()).collect();
        let mid = kin::scale(kin::add(back(a), back(b)), 0.5);
        // 어디를 물었나: 물체 가운데에서 두 패드까지(가로, mm)와 높이
        note["pads_mm"] = json!([back(a), back(b)].map(|p| [p[0] - o.center[0], p[1] - o.center[1], p[2] - o.center[2]].map(|x| (x * 1e3).round())));
        let ring = staves(&o.triangles().copied().collect::<Vec<_>>(), Some(q.gap)).filter(|r| q.gap < r.1 + RIM);
        note["ring"] = json!(ring.is_some());
        if let Some((parts, was)) = ring.or_else(|| thinned(o, &own, mid, u, side, q.gap)) {
            wide = was;
            fixed = was - q.gap >= SAME_WIDTH;
            if fixed {
                hulls.reshape(q.who, &parts);
            }
        }
        note["map_wide_mm"] = json!((wide * 1e4).round() / 10.0);
    }
    let model = phys::Model::from_hulls(&w.xml, &w.scene, &hulls, Some(&[q.who])).ok()?;
    // 자리 잡은 상태가 모델에 남는다
    phys::PhysScene::new(&model, &w.q0).ok()?;
    let (mut all, mut tried): (Vec<(f64, f64, At, f64)>, Vec<Value>) = (vec![], vec![]);
    for (d, a) in NEAR_BY {
        let Ok(ps) = phys::PhysScene::new(&model, &w.q0) else { continue };
        let mut p = Puppet::new(ps, &q.from);
        let turn = kin::axis_angle([0.0, 0.0, 1.0], a);
        p.ps.put(0, kin::add(q.at.0, [d[0], d[1], 0.0]), &kin::mm(&turn, &q.at.1), &[0.0; 6]);
        p.ps.w.forward();
        let (mut miss, mut n, mut rel0) = (0.0, 0, None);
        for c in &q.log {
            if p.run(c) > 0 {
                rel0 = None;
                break;
            }
            if c.hold {
                miss += (p.jaw() - c.q[5]).abs();
                n += 1;
                if n == 5 {
                    rel0 = Some(p.ps.in_grip(0));
                }
            } else {
                (miss, n, rel0) = (0.0, 0, None);
            }
        }
        let rel = p.ps.in_grip(0);
        let last = q.log.last().map_or(0.0, |c| c.q[5]);
        let kept = rel0.is_some_and(|r| kin::norm(kin::sub(r.0, rel.0)) < SLIP);
        let miss = miss / n.max(1) as f64;
        tried.push(json!([d[0] * 1e3, d[1] * 1e3, (a.to_degrees()).round(), kept, p.bites(0), (651.9 * (p.jaw() - last)).round()]));
        if kept && p.bites(0) && JAW.contains(&(p.jaw() - last)) {
            all.push(((miss / SIGMA.0).powi(2) + (d[0].hypot(d[1]) / SIGMA.1).powi(2) + (a / SIGMA.2).powi(2), miss, rel, p.jaw()));
        }
    }
    all.sort_by(|a, b| a.0.total_cmp(&b.0));
    if all.is_empty() {
        note["tried"] = json!(tried);
    }
    let &(cost, miss, rel, jaw) = all.first()?;
    let spread = all.iter().filter(|c| c.0 < cost + 2.0).map(|c| kin::norm(kin::sub(c.2.0, rel.0))).fold(0.0, f64::max);
    // 놓을 때도 같은 두께로: 물체가 모두 있는 세계를 다시 짓는다
    let thin = if fixed {
        let k = w.thin.iter().position(|t| t.get().is_none())?;
        let m = phys::Model::from_hulls(&w.xml, &w.scene, &hulls, None).ok()?;
        phys::PhysScene::new(&m, &w.q0).ok()?;
        w.thin[k].set(m).ok()?;
        Some(k)
    } else {
        None
    };
    Some(Win { rel, jaw, thin, cost, miss, bit: all.len(), spread })
}

/// 쥔 물체의 상태
#[derive(Clone, Copy, PartialEq, Debug)]
enum Grip {
    /// 문 지 얼마 안 됨
    Fresh,
    /// 후보를 찾는 중: 문 순간의 자세로 집게에 붙여 보인다
    Asked,
    /// 물리도 물고 있음
    Good,
    /// 물리는 놓쳤지만 마지막 자세로 붙듦
    Pinned,
}

struct Grasp {
    who: usize,
    t0: f64,
    /// 물기 전 자리에서 그대로 붙었다면 집게 틀에서 본 자세
    rigid: At,
    good: Option<At>,
    state: Grip,
    tries: usize,
}

/// 집고 놓는 일 한 토막
pub struct Episode<'w> {
    w: &'w World,
    robot: &'w Robot,
    arm: Puppet<'w>,
    hold: held::RealTracker,
    pads: Vec<(f64, f64)>,
    t: f64,
    start: [f64; 6],
    /// 걸음들과, 걸음 뒤 물체들의 자세
    log: Vec<Cmd>,
    poses: Vec<Vec<At>>,
    /// 물체마다: 마지막으로 놓은 뒤 팔이 처음 건드린 걸음, 건드려졌나(팔 · 움직인 물체), 냈나, 안 내기로 했나, 선 시간, 얼린 자세, 놓은 때
    first: Vec<Option<usize>>,
    touched: Vec<bool>,
    told: Vec<bool>,
    lost: Vec<bool>,
    quiet: Vec<f64>,
    frozen: Vec<Option<At>>,
    free_at: Vec<f64>,
    grasp: Option<Grasp>,
    /// 실물이 쥐고 있나, 무엇을(물리가 놓쳐 안 내기로 해도 남는다)
    holding: bool,
    real: Option<usize>,
    press: Press,
    /// 누르기 시작한 때: 걸음, 팔, 집게 몸체의 자세
    bit: Option<(usize, [f64; 6], At)>,
    /// 물리가 깨졌거나 접촉이 넘쳤다: 이 토막은 아무것도 내지 않는다
    pub broken: bool,
    /// 보이는 자세를 바꾼 뒤 잇기: 물체, 앞 자세(집게 틀), 시작 시각
    blend: Option<(usize, At, f64)>,
    /// 후보 찾기에 건 것(찾은 쪽이 [`Episode::answer`])
    pub ask: Option<Query>,
    /// 읽은 각을 못 따라간 가장 큰 것: 안 쥔 집게(rad), 집게 끝(m)
    pub lag: [f64; 2],
    /// 견줄 것: 문 물체가 집게에 굳은 몸으로 붙었다면(물체, 집게 틀), 물체마다 마지막으로 있을 자세
    stiff: Option<(usize, At)>,
    pub stuck: Vec<Option<At>>,
    /// 물리를 얼마나 믿을 만한가: 있었던 일마다 한 줄
    pub notes: Vec<Value>,
}

impl<'w> Episode<'w> {
    pub fn new(w: &'w World, robot: &'w Robot, pads: Vec<(f64, f64)>, empty_tick: f64, r: &Reading) -> Result<Episode<'w>, String> {
        let q = above_desk(robot, &crate::source::model_q(robot, &r.ticks));
        let arm = Puppet::new(phys::PhysScene::new(&w.model, &w.q0)?, &q);
        let n = w.objs.len();
        let mut hold = held::RealTracker::new(pads.clone());
        hold.empty_tick = empty_tick;
        Ok(Episode { w, robot, arm, hold, pads, t: r.t, start: q, log: vec![], poses: vec![], first: vec![None; n], touched: vec![false; n], told: vec![false; n], lost: vec![false; n], quiet: vec![0.0; n], frozen: vec![None; n], free_at: vec![f64::MAX; n], grasp: None, holding: false, real: None, press: Press::default(), bit: None, broken: false, blend: None, ask: None, lag: [0.0; 2], stiff: None, stuck: vec![None; n], notes: vec![] })
    }

    /// 읽은 관절값 하나만큼 나아간다
    pub fn step(&mut self, r: &Reading) {
        let n = (((r.t - self.t).clamp(0.0, GAP)) * phys::STEPS_PER_S as f64).round() as usize;
        if n == 0 || self.broken {
            return;
        }
        self.t = r.t;
        let q = crate::source::model_q(self.robot, &r.ticks);
        let held = self.hold.update(r.t, &q, &r.jaw, &self.robot.camera(&q), &self.robot.tcp(&q));
        let nm = r.jaw.load.map_or(GRIP_NM.end, |l| (l * FULL / 1000.0).clamp(GRIP_NM.start, GRIP_NM.end));
        let c = Cmd { q: above_desk(self.robot, &q), hold: self.press.see(r.t, q[5]), nm, n };
        let q = c.q;
        let pin = self.grasp.as_ref().filter(|g| matches!(g.state, Grip::Pinned | Grip::Asked) && c.hold).map(|g| (g.who, g.good.unwrap_or(g.rigid)));
        let warn = self.arm.pinned(&c, pin.as_ref().map(|(who, rel)| (*who, rel)));
        if warn > 0 {
            self.broken = true;
            self.note(json!({"broken": warn}));
            return;
        }
        let at = self.arm.ps.arm();
        if !c.hold && self.arm.off == 0.0 {
            self.lag[0] = self.lag[0].max((at[5] - q[5]).abs());
        }
        self.lag[1] = self.lag[1].max(kin::norm(kin::sub(self.robot.tcp(&at).p, self.robot.tcp(&q).p)));
        let now: Vec<At> = (0..self.w.objs.len()).map(|i| self.arm.ps.pose(i)).collect();
        let dt = n as f64 * phys::STEP_S;
        let hand = self.arm.ps.arm_touch();
        for i in 0..now.len() {
            // 팔에 닿아 있으면 선 것이 아니다
            let on = hand.iter().any(|h| h.0 == i);
            if on && self.free_at[i] != f64::MAX {
                self.free_at[i] = self.t;
            }
            let was = self.poses.last().map_or(&self.w.rest, |p| p);
            let slow = kin::norm(kin::sub(now[i].0, was[i].0)) < SLOW.0 * dt && angle(&now[i].1, &was[i].1) < SLOW.1 * dt;
            self.quiet[i] = if slow && !on { self.quiet[i] + dt } else { 0.0 };
        }
        self.log.push(c);
        self.poses.push(now);
        let k = self.log.len() - 1;
        if !c.hold {
            self.bit = None;
        } else if self.bit.is_none() {
            self.bit = Some((k, q, self.arm.ps.grip()));
        }
        for (i, _) in hand {
            self.touched[i] = true;
            self.first[i].get_or_insert(k);
        }
        for (a, b) in self.arm.ps.pairs() {
            let far = |i: usize| self.touched[i] && kin::norm(kin::sub(self.poses[k][i].0, self.w.rest[i].0)) > MOVED.0;
            let (x, y) = (far(a), far(b));
            self.touched[a] |= y;
            self.touched[b] |= x;
        }
        match (&held, std::mem::replace(&mut self.holding, held.is_some())) {
            (Some(h), false) => self.bite(h.grasp.id),
            (None, true) => self.release(),
            _ => {}
        }
        if let Some((who, rel)) = &self.stiff {
            self.stuck[*who] = Some(out_of(&self.arm.ps.grip(), rel));
        }
        self.watch();
    }

    fn note(&mut self, mut v: Value) {
        v["t"] = json!(self.t);
        self.notes.push(v);
    }

    /// 실물이 물었다: 무엇을
    fn bite(&mut self, id: u32) {
        let k = self.log.len() - 1;
        let (at, q, grip) = self.bit.unwrap_or((k, self.log[k].q, self.arm.ps.grip()));
        let tip = self.robot.tcp(&q).p;
        // 물기 전에 서 있던 자리: 팔이 건드리기 조금 앞
        let before = |s: &Self, i: usize| -> At { s.first[i].map_or(k, |f| f).min(at).checked_sub(LEAD).map_or(s.w.rest[i], |j| s.poses[j][i]) };
        let who = if id != slam::stream::GRASP_ANY {
            self.w.objs.iter().position(|o| o.id == id as u64)
        } else {
            // 물체의 면에서 집게 끝까지. 물리에서는 물리지 않고 밀려났을 수 있으므로 놓여 있던 자리에서도 재고, 팔이 건드린 것이 먼저다
            let d = |i: usize| {
                let ((r, t), (r0, t0)) = (self.w.went(i, &self.poses[k][i]), self.w.went(i, &before(self, i)));
                let far = |r: &M3, t: V3, p: V3| kin::norm(kin::sub(kin::add(kin::mv(r, p), t), tip));
                self.w.scene.objs[i].vertices().map(|p| far(&r, t, p).min(far(&r0, t0, p))).fold(f64::MAX, f64::min)
            };
            (0..self.w.objs.len()).map(|i| (self.first[i].is_none(), d(i), i)).filter(|x| x.1 < if x.0 { NEAR } else { FAR }).min_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1))).map(|x| x.2)
        };
        self.real = who;
        let Some(who) = who else { return };
        let (p, r) = before(self, who);
        let inv = |x: V3| kin::mtv(&grip.1, x);
        let rigid = (inv(kin::sub(p, grip.0)), std::array::from_fn(|a| std::array::from_fn(|b| (0..3).map(|k| grip.1[k][a] * r[k][b]).sum())));
        self.stiff = Some((who, rigid));
        if self.lost[who] {
            return;
        }
        self.frozen[who] = None;
        self.free_at[who] = f64::MAX;
        self.grasp = Some(Grasp { who, t0: self.t, rigid, good: None, state: Grip::Fresh, tries: 0 });
    }

    /// 실물이 놓았다
    fn release(&mut self) {
        if let Some(g) = self.grasp.take() {
            self.free_at[g.who] = self.t;
            self.quiet[g.who] = 0.0;
            if matches!(g.state, Grip::Asked | Grip::Fresh) {
                match g.good {
                    // 후보를 다시 찾던 중: 마지막에 물고 있던 자세에서 떨어진다
                    Some(rel) => {
                        let (p, r) = out_of(&self.arm.ps.grip(), &rel);
                        self.arm.ps.put(g.who, p, &r, &[0.0; 6]);
                        self.arm.ps.w.forward();
                    }
                    // 손 안의 자세를 아직 모른다
                    None => self.drop_out(g.who, "released before the search ended"),
                }
            }
        }
        (self.real, self.ask, self.stiff) = (None, None, None);
        self.first.fill(None);
    }

    /// 물체를 안 내기로 한다. 옆 물체를 건드리지 않게 멀리 치운다
    fn drop_out(&mut self, who: usize, why: &str) {
        self.lost[who] = true;
        let (p, r) = self.arm.ps.pose(who);
        self.arm.ps.put(who, [2.0 + 0.5 * who as f64, 0.0, p[2].max(0.05)], &r, &[0.0; 6]);
        self.arm.ps.w.forward();
        self.note(json!({"id": self.w.objs[who].id, "lost": why}));
    }

    /// 보이는 자세를 지금 것에서 새것으로 잇기 시작한다
    fn switch(&mut self, who: usize) {
        let (at, g) = (self.shown(who), self.arm.ps.grip());
        let rel = (kin::mtv(&g.1, kin::sub(at.0, g.0)), std::array::from_fn(|a| std::array::from_fn(|b| (0..3).map(|k| g.1[k][a] * at.1[k][b]).sum())));
        self.blend = Some((who, rel, self.t));
    }

    /// 물면 언제나 후보를 찾고, 물리도 물고 있나 본다
    fn watch(&mut self) {
        let Some(g) = &self.grasp else { return };
        let who = g.who;
        if !matches!(g.state, Grip::Fresh | Grip::Good) || self.t - g.t0 < CHECK {
            return;
        }
        let rel = self.arm.ps.in_grip(who);
        let ok = g.good.is_some_and(|b| kin::norm(kin::sub(rel.0, b.0)) < SLIP) && self.arm.bites(who) && JAW.contains(&self.arm.off);
        if ok {
            self.grasp.as_mut().unwrap().state = Grip::Good;
            return;
        }
        if g.tries >= TRIES {
            let id = self.w.objs[who].id;
            self.switch(who);
            self.grasp.as_mut().unwrap().state = Grip::Pinned;
            return self.note(json!({"id": id, "pinned": true}));
        }
        let Some((at, bit, _)) = self.bit else { return };
        let k = self.first[who].unwrap_or(at).min(at).saturating_sub(LEAD).max(at.saturating_sub(BACK));
        let (from, pose) = if k == 0 { (self.start, self.w.rest[who]) } else { (self.log[k - 1].q, self.poses[k - 1][who]) };
        self.ask = Some(Query { who, from, at: pose, log: self.log[k..].to_vec(), bit, gap: self.gap(bit[5].min(self.log.last().unwrap().q[5])) });
        self.switch(who);
        let g = self.grasp.as_mut().unwrap();
        (g.state, g.tries) = (Grip::Asked, g.tries + 1);
    }

    /// 집게 각(rad) → 두 패드의 틈(m)
    fn gap(&self, g: f64) -> f64 {
        let t = &self.pads;
        let k = t.partition_point(|x| x.0 <= g).clamp(1, t.len() - 1);
        let (a, b) = (t[k - 1], t[k]);
        a.1 + (b.1 - a.1) * ((g - a.0) / (b.0 - a.0).max(1e-9)).clamp(0.0, 1.0)
    }

    /// 후보 찾기의 답. 그 사이 놓았으면 버린다
    pub fn answer(&mut self, (win, note): (Option<Win>, Value)) {
        let Some(g) = self.grasp.as_ref().filter(|g| g.state == Grip::Asked) else { return };
        let (who, had) = (g.who, g.good);
        let id = self.w.objs[who].id;
        self.note(note);
        let Some(win) = win else {
            if had.is_some() {
                self.switch(who);
                self.grasp.as_mut().unwrap().state = Grip::Pinned;
                self.note(json!({"id": id, "pinned": true}));
            } else {
                self.grasp = None;
                self.drop_out(who, "no candidate holds it");
            }
            return;
        };
        self.switch(who);
        if let Some(m) = win.thin.and_then(|k| self.w.thin[k].get()) {
            let Ok(ps) = phys::PhysScene::new(m, &self.w.q0) else { return };
            let mut p = Puppet::new(ps, &self.arm.q);
            p.ps.w.set_state(Some(&self.arm.ps.w.qpos()), Some(&self.arm.ps.w.qvel()), None);
            p.ps.w.forward();
            (p.off, p.open_from) = (self.arm.off, self.arm.open_from);
            self.arm = p;
        }
        let (p, r) = out_of(&self.arm.ps.grip(), &win.rel);
        self.arm.set_jaw(win.jaw);
        self.arm.ps.put(who, p, &r, &[0.0; 6]);
        self.arm.ps.w.forward();
        self.touched[who] = true;
        let t = self.t;
        let g = self.grasp.as_mut().unwrap();
        (g.state, g.good, g.t0) = (Grip::Good, Some(win.rel), t);
        let far = kin::norm(kin::sub(win.rel.0, g.rigid.0));
        let mm = |x: f64| (x * 1e4).round() / 10.0;
        self.note(json!({"id": id, "cost": (win.cost * 100.0).round() / 100.0, "jaw_miss_ticks": (win.miss * 651.9).round(), "holding": win.bit, "spread_mm": mm(win.spread), "thinned": win.thin.is_some(), "from_rigid_mm": mm(far)}));
    }

    /// 보일 자세: 문 순간부터 후보를 찾는 동안은 집게에 붙은 채(그사이 물리에서는 지도보다 좁게 다문 턱이 둥근 물체를 튕겨 낸다), 바꾼 뒤에는 이어서
    fn shown(&self, i: usize) -> At {
        let grip = self.arm.ps.grip();
        let at = match self.grasp.as_ref().filter(|g| g.who == i && matches!(g.state, Grip::Fresh | Grip::Asked)) {
            Some(g) => out_of(&grip, &g.good.unwrap_or(g.rigid)),
            None => self.arm.ps.pose(i),
        };
        match &self.blend {
            Some((who, rel, t0)) if *who == i && self.t - t0 < BLEND => between(&out_of(&grip, rel), &at, (self.t - t0) / BLEND),
            _ => at,
        }
    }

    /// 지도의 자리에서 옮겨 간 물체들
    pub fn moved(&mut self) -> Vec<Moved> {
        let mut out = vec![];
        if self.broken {
            return out;
        }
        for i in 0..self.w.objs.len() {
            if self.lost[i] || self.w.unfit[i] || !self.touched[i] {
                continue;
            }
            let mine = self.grasp.as_ref().is_some_and(|g| g.who == i);
            let mut at = self.shown(i);
            // 선 뒤에 아주 천천히 흐르는 것은 싣지 않는다
            if let Some(f) = &self.frozen[i] {
                if !mine && kin::norm(kin::sub(f.0, at.0)) < MOVED.0 && angle(&f.1, &at.1) < MOVED.1 {
                    at = *f;
                } else {
                    self.frozen[i] = None;
                }
            }
            if !mine && self.quiet[i] >= STILL_S && self.frozen[i].is_none() {
                self.frozen[i] = Some(at);
            }
            let still = self.frozen[i].is_some();
            let (rd, t) = self.w.went(i, &at);
            self.told[i] |= kin::norm(kin::sub(at.0, self.w.rest[i].0)) > MOVED.0 || angle(&at.1, &self.w.rest[i].1) > MOVED.1;
            // 놓은 지 오래인데 서지 않는다: 지도에 맡긴다
            if !still && self.t - self.free_at[i] > UNREST {
                self.lost[i] = true;
                self.note(json!({"id": self.w.objs[i].id, "lost": "does not come to rest"}));
                continue;
            }
            if self.told[i] {
                let (rd, t, base_t) = match &self.w.prior[i] {
                    Some((r0, t0, b)) => (kin::mm(&rd, r0), kin::add(kin::mv(&rd, *t0), t), *b),
                    None => (rd, t, self.w.base_t),
                };
                out.push(Moved { id: self.w.objs[i].id as u32, r: std::array::from_fn(|k| rd[k / 3][k % 3]), t, still, base_t });
            }
        }
        out
    }

    /// 다 섰고 팔이 아무것도 건드리지 않나: 이 토막은 끝
    pub fn done(&self) -> bool {
        self.broken || !self.holding && self.arm.ps.arm_touch().is_empty() && (0..self.told.len()).all(|i| !self.told[i] || self.lost[i] || self.frozen[i].is_some())
    }
    /// 아직 아무것도 건드리지 않았나
    pub fn fresh(&self) -> bool {
        !self.holding && !self.touched.iter().any(|t| *t)
    }
}

/// 지도의 물체를 (r, t) 만큼 옮긴 것(넘어진 것도)
fn carried(o: &Obj, r: &M3, t: V3) -> Obj {
    let at = |p: V3| kin::add(kin::mv(r, p), t);
    let tris: Vec<[V3; 3]> = o.tris.iter().map(|x| x.map(at)).collect();
    let c = at([o.c[0], o.c[1], 0.5 * (o.top + o.bottom)]);
    let (lo, hi) = tris.iter().flatten().fold((f64::MAX, f64::MIN), |s, p| (s.0.min(p[2]), s.1.max(p[2])));
    Obj { c: [c[0], c[1]], bottom: if lo < f64::MAX { lo } else { o.bottom }, top: if lo < f64::MAX { hi } else { o.top }, state: "seen".into(), tris, ..o.clone() }
}

/// 앞 그림자가 남긴 것: 물체마다 지도의 모양, 기준에서 옮겨 간 만큼, 기준 시각, 선 때
type Left = std::collections::HashMap<u64, (Obj, M3, V3, f64, f64)>;

/// 실시간 그림자: 서보 서버의 관절값과 도는 지도로 따로 스레드에서 돈다
pub struct Live {
    /// 최근 1 초의 자세들(시각, 옮겨 간 물체)
    recent: std::sync::Mutex<std::collections::VecDeque<(f64, Vec<Moved>)>>,
}

/// 읽는 시각은 지금보다 이만큼(s) 앞: 서버의 읽기(20 ms 마다) 둘이 지나 있어 늘 사이값이다
const BEHIND: f64 = 0.045;
/// 관절이 0.3 초에 이만큼(틱) 움직이면 팔이 움직이는 것
const STIR: f64 = 8.0;
/// 다 선 뒤 이만큼(s) 더 실어 보낸다
const LINGER: f64 = 1.0;
const LOG_DIR: &str = "data/logs";

impl Live {
    /// state = 서보 서버의 상태 주소(읽기만), mem = 도는 지도의 기억 폴더
    pub fn start(state: String, mem: PathBuf) -> std::sync::Arc<Live> {
        let me = std::sync::Arc::new(Live { recent: Default::default() });
        let (tx, rx) = std::sync::mpsc::channel::<Reading>();
        let _ = std::thread::Builder::new().name("shadow-read".into()).spawn(move || read_arm(&state, &tx));
        let l = me.clone();
        let _ = std::thread::Builder::new().name("shadow".into()).spawn(move || {
            if let Err(e) = l.run(&rx, &mem) {
                eprintln!("shadow: {e}: the map goes on without it");
            }
            l.recent.lock().unwrap().clear();
        });
        me
    }

    /// 시각 t 의 자세. 앞뒤 둘 사이는 잇고, t 까지 아직 못 갔으면 가장 새것
    pub fn at(&self, t: f64) -> Vec<Moved> {
        let q = self.recent.lock().unwrap();
        let k = q.partition_point(|x| x.0 <= t);
        match (k.checked_sub(1).map(|i| &q[i]), q.get(k)) {
            (Some(a), Some(b)) => blend(a, b, t),
            (Some(a), None) if t - a.0 < 1.0 => a.1.clone(),
            _ => vec![],
        }
    }

    /// 장면을 찍은 시각의 자세를 싣는다
    pub fn board(&self, f: &mut slam::stream::OutFrame) {
        f.moved = self.at(f.t);
        f.moved.truncate(slam::stream::MAX_MOVED);
    }

    fn push(&self, t: f64, m: Vec<Moved>) {
        let mut q = self.recent.lock().unwrap();
        q.push_back((t, m));
        while q.front().is_some_and(|x| t - x.0 > 1.0) {
            q.pop_front();
        }
    }

    fn run(&self, rx: &std::sync::mpsc::Receiver<Reading>, mem: &Path) -> Result<(), String> {
        let (robot, xml) = real()?;
        let pads = crate::drive::pad_gaps(&kin::robot_xml())?;
        // 짓기 · 후보 찾기는 한 번에 하나, 스레드 하나로
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().map_err(|e| e.to_string())?;
        let mut left = Left::new();
        let mut last: std::collections::VecDeque<Reading> = Default::default();
        let mut next: Option<(World, Reading)> = None;
        loop {
            let (w, first) = match next.take() {
                Some(x) => x,
                None => {
                    let Ok(r) = rx.recv() else { return Ok(()) };
                    self.push(r.t, vec![]);
                    last.push_back(r);
                    while last.front().is_some_and(|x| r.t - x.t > 0.3) {
                        last.pop_front();
                    }
                    if !last.iter().any(|x| (0..6).any(|k| (x.ticks[k] - r.ticks[k]).abs() > STIR)) {
                        continue;
                    }
                    last.clear();
                    match pool.install(|| build(&xml, &robot, mem, &r, &left)) {
                        Ok(w) => (w, r),
                        Err(e) => {
                            eprintln!("shadow: {e}");
                            continue;
                        }
                    }
                }
            };
            next = self.follow(&w, first, &robot, &xml, &pads, mem, rx, &pool, &mut left)?;
        }
    }

    /// 세계 하나를 따라간다. 아무것도 건드리기 전에 지도가 바뀌면 새로 지은 세계를 돌려준다
    #[allow(clippy::too_many_arguments)]
    fn follow(&self, w: &World, first: Reading, robot: &Robot, xml: &Path, pads: &[(f64, f64)], mem: &Path, rx: &std::sync::mpsc::Receiver<Reading>, pool: &rayon::ThreadPool, left: &mut Left) -> Result<Option<(World, Reading)>, String> {
        let mut e = Episode::new(w, robot, pads.to_vec(), held::grip_empty_tick(), &first)?;
        let out = std::thread::scope(|s| {
            let mut hunt: Option<std::thread::ScopedJoinHandle<(Option<Win>, Value)>> = None;
            let mut make: Option<(std::thread::ScopedJoinHandle<Result<Option<World>, String>>, Reading)> = None;
            let (mut idle, mut moved_at, mut anchor, mut asked) = (first.t, first.t, first.ticks, first.t);
            // 밀린 읽기는 쉬지 않고 따라잡는다
            while let Ok(r) = rx.recv() {
                if hunt.as_ref().is_some_and(|h| h.is_finished()) {
                    e.answer(hunt.take().unwrap().join().unwrap_or((None, json!({"search": "failed"}))));
                }
                e.step(&r);
                self.push(r.t, e.moved());
                if hunt.is_none() {
                    if let Some(q) = e.ask.take() {
                        hunt = Some(s.spawn(move || pool.install(|| search(w, &q))));
                    }
                }
                if (0..6).any(|k| (r.ticks[k] - anchor[k]).abs() > STIR) {
                    (anchor, moved_at) = (r.ticks, r.t);
                }
                if !e.done() {
                    idle = r.t;
                }
                if e.fresh() {
                    if make.as_ref().is_some_and(|m| m.0.is_finished()) {
                        let (h, at) = make.take().unwrap();
                        if let Ok(Ok(Some(new))) = h.join() {
                            return Some((new, r)).filter(|_| r.t >= at.t);
                        }
                    }
                    // 팔이 다시 섰다: 지도가 새로 보게 두고 처음으로
                    if r.t - moved_at > 3.0 {
                        break;
                    }
                    if make.is_none() && r.t - asked > 1.0 && crate::source::now() - r.t < 0.5 {
                        asked = r.t;
                        let left = &*left;
                        make = Some((s.spawn(move || pool.install(|| rebuild(w, xml, robot, mem, &r, left))), r));
                    }
                } else if r.t - idle > LINGER {
                    break;
                }
            }
            None
        });
        // 다음 세계가 이어 쓸 것과, 얼마나 믿을 만했나
        let end = e.moved();
        for m in &end {
            if let Some(i) = w.objs.iter().position(|o| o.id == m.id as u64).filter(|_| m.still) {
                let r: M3 = std::array::from_fn(|a| std::array::from_fn(|b| m.r[3 * a + b]));
                let o = w.prior[i].as_ref().and_then(|_| left.get(&(m.id as u64)).map(|l| l.0.clone())).unwrap_or_else(|| w.objs[i].clone());
                left.insert(m.id as u64, (o, r, m.t, m.base_t, e.t));
            }
        }
        if !e.fresh() {
            let line = json!({"unix": crate::source::now(), "base_t": w.base_t, "in_world": w.objs.len(), "overlaps": w.model.overlaps, "broken": e.broken, "notes": e.notes, "jaw_lag_ticks": (e.lag[0] * 651.9).round(), "tip_lag_mm": (e.lag[1] * 1e4).round() / 10.0, "left": end.iter().map(|m| json!({"id": m.id, "still": m.still, "r": m.r, "t": m.t})).collect::<Vec<_>>()});
            let _ = std::fs::create_dir_all(LOG_DIR);
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(Path::new(LOG_DIR).join("shadow.jsonl")) {
                let _ = std::io::Write::write_all(&mut f, format!("{line}\n").as_bytes());
            }
        }
        Ok(out)
    }
}

/// 상태 서버를 20 ms 마다 읽는다(끊기면 다시 잇는다)
fn read_arm(state: &str, tx: &std::sync::mpsc::Sender<Reading>) {
    let nap = |s: f64| std::thread::sleep(std::time::Duration::from_secs_f64(s));
    let mut was = 0.0;
    loop {
        let Ok(mut r) = crate::source::StateReader::connect(state) else {
            nap(2.0);
            continue;
        };
        loop {
            let t = crate::source::now() - BEHIND;
            let got = r.state_at(t).and_then(|p| r.state_hold().map(|h| (p, h.1)));
            let Ok((p, jaw)) = got else { break };
            if let (Ok(ticks), true) = (<[f64; 6]>::try_from(p), t > was) {
                was = t;
                if tx.send(Reading { t, ticks, jaw }).is_err() {
                    return;
                }
            }
            nap(0.02);
        }
        // 끊겼다: 곧바로 다시 붙지 않는다
        nap(0.5);
    }
}

/// 지금 지도로 세계를 짓는다. 앞 그림자가 옮긴 뒤 지도가 아직 다시 못 본 물체는 앞 그림자가 둔 자리에서
fn build(xml: &Path, robot: &Robot, mem: &Path, r: &Reading, left: &Left) -> Result<World, String> {
    let (objs, stamp) = crate::act::load_at(mem, kin::DESK_Z)?;
    make(xml, robot, objs, stamp, r, left)
}
fn make(xml: &Path, robot: &Robot, mut objs: Vec<Obj>, stamp: f64, r: &Reading, left: &Left) -> Result<World, String> {
    let stale = |o: &Obj| left.get(&o.id).filter(|l| o.state == "held" || o.last_seen < l.4);
    let prior: std::collections::HashMap<u64, (M3, V3, f64)> = objs.iter().filter_map(|o| stale(o).map(|l| (o.id, (l.1, l.2, l.3)))).collect();
    objs = objs.into_iter().filter_map(|o| match stale(&o) {
        Some(l) => Some(carried(&l.0, &l.1, l.2)),
        // 손에 있다는데 앞 그림자가 모르는 것은 어디 있는지 모른다
        None => (o.state != "held").then_some(o),
    }).collect();
    let mut w = World::new(xml, robot, &objs, &r.ticks, stamp)?;
    w.prior = w.objs.iter().map(|o| prior.get(&o.id).copied()).collect();
    Ok(w)
}
/// 지도가 w 를 지은 때와 다르면 새로 짓는다
fn rebuild(w: &World, xml: &Path, robot: &Robot, mem: &Path, r: &Reading, left: &Left) -> Result<Option<World>, String> {
    let (objs, stamp) = crate::act::load_at(mem, kin::DESK_Z)?;
    let sum = |o: &Obj| (o.id, o.tris.len(), o.tris.iter().flatten().fold([0.0; 3], |s, p| kin::add(s, *p)));
    let mine: Vec<_> = objs.iter().filter(|o| w.objs.iter().any(|x| x.id == o.id)).map(sum).collect();
    let was: Vec<_> = w.objs.iter().filter(|o| w.prior[w.objs.iter().position(|x| x.id == o.id).unwrap()].is_none()).map(sum).collect();
    // 꼭짓점 평균이 1 mm 넘게 옮겨 갔거나 모양이 바뀐 물체
    let same = |a: &(u64, usize, V3)| mine.iter().any(|b| a.0 == b.0 && a.1 == b.1 && kin::norm(kin::sub(a.2, b.2)) < 0.001 * (3 * a.1.max(1)) as f64);
    if was.iter().all(same) && mine.len() == w.objs.len() && objs.iter().filter(|o| !o.tris.is_empty() && !crate::moveto::solid::bends(o)).all(|o| w.objs.iter().any(|x| x.id == o.id)) {
        return Ok(None);
    }
    make(xml, robot, objs, stamp, r, left).map(Some)
}

/// 두 때의 자세 사이
fn blend(a: &(f64, Vec<Moved>), b: &(f64, Vec<Moved>), t: f64) -> Vec<Moved> {
    let k = ((t - a.0) / (b.0 - a.0).max(1e-6)).clamp(0.0, 1.0);
    let m3 = |r: &[f64; 9]| -> M3 { std::array::from_fn(|i| std::array::from_fn(|j| r[3 * i + j])) };
    b.1.iter().map(|y| match a.1.iter().find(|x| x.id == y.id && x.base_t == y.base_t) {
        Some(x) => {
            let (t, r) = between(&(x.t, m3(&x.r)), &(y.t, m3(&y.r)), k);
            Moved { r: std::array::from_fn(|i| r[i / 3][i % 3]), t, still: x.still, ..y.clone() }
        }
        None => y.clone(),
    }).collect()
}

fn six(v: &Value) -> Option<[f64; 6]> {
    v.as_array()?.iter().filter_map(Value::as_f64).collect::<Vec<_>>().try_into().ok()
}

/// 동작 기록(servo_trace/*.jsonl) 하나의 읽은 관절값들
fn readings(path: &Path, id: Option<u64>) -> Result<Vec<Reading>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut rows = text.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok());
    let t0 = rows.next().and_then(|h| h["unix"].as_f64()).ok_or(format!("{}: no start time", path.display()))?;
    Ok(rows.filter_map(|r| Some(Reading { t: t0 + r["tr"].as_f64()?, ticks: six(&r["read"])?, jaw: Jaw { load: r["load"][5].as_f64(), bites: Some(r["grip"] != "free"), id } })).collect())
}

/// 실물 보정을 얹은 로봇(모델 각)과 그 모델 파일
fn real() -> Result<(Robot, PathBuf), String> {
    let xml = crate::calib::real_xml();
    let mut robot = kin::load(&xml)?;
    robot.apply_calib(&crate::calib::default_path())?;
    Ok((robot.in_model(), xml))
}

pub fn run(v: &[String]) -> Result<(), String> {
    let (mut files, mut puts, mut id, mut late, mut i) = (vec![], vec![], None, 0.0, 1);
    let num = |i: usize| v.get(i).and_then(|x| x.trim_start_matches('O').parse::<f64>().ok()).ok_or(HELP.to_string());
    while i < v.len() {
        match v[i].as_str() {
            "--put" => {
                let turn = num(i + 4);
                puts.push((num(i + 1)? as u64, [num(i + 2)? / 1e3, num(i + 3)? / 1e3], turn.as_ref().map_or(0.0, |a| a.to_radians())));
                i += if turn.is_ok() { 4 } else { 3 };
            }
            "--id" => {
                id = Some(num(i + 1)? as u64);
                i += 1;
            }
            "--late" => {
                late = num(i + 1)?;
                i += 1;
            }
            x if x.starts_with("--") => return Err(HELP.into()),
            x => files.push(PathBuf::from(x)),
        }
        i += 1;
    }
    if files.len() < 2 {
        return Err(HELP.into());
    }
    let (robot, xml) = real()?;
    let clock = std::time::Instant::now();
    let (mut objs, base_t) = crate::act::load_at(&files[0], kin::DESK_Z)?;
    let load_ms = clock.elapsed().as_secs_f64() * 1e3;
    for (id, at, turn) in puts {
        let o = objs.iter_mut().find(|o| o.id == id).ok_or(format!("no O{id} in the map"))?;
        *o = o.moved(at, turn);
    }
    let mut rows = vec![];
    for f in &files[1..] {
        rows.extend(readings(f, id)?);
    }
    let first = *rows.first().ok_or("the traces have no readings")?;
    // 끝난 뒤 물체가 설 시간
    let last = *rows.last().unwrap();
    rows.extend((1..=200).map(|k| Reading { t: last.t + 0.02 * k as f64, ..last }));
    let clock = std::time::Instant::now();
    let w = World::new(&xml, &robot, &objs, &first.ticks, base_t)?;
    let build_ms = clock.elapsed().as_secs_f64() * 1e3;
    let mut j = replay(&w, &robot, &rows, late)?;
    (j["load_ms"], j["build_ms"]) = (json!(load_ms.round()), json!(build_ms.round()));
    println!("{}", serde_json::to_string_pretty(&j).unwrap());
    Ok(())
}

/// 기록 하나를 끝까지. late = 후보 찾기의 답이 기록의 시간으로 이만큼(s) 늦게 온다(음수면 실제로 걸린 만큼). 답은 JSON
fn replay(w: &World, robot: &Robot, rows: &[Reading], late: f64) -> Result<Value, String> {
    let pads = crate::drive::pad_gaps(&kin::robot_xml())?;
    let mut e = Episode::new(w, robot, pads, held::grip_empty_tick(), &rows[0])?;
    let (mut spent, mut simmed, mut worst, mut found, mut jump) = (0.0f64, 0.0f64, 0.0f64, vec![], 0.0f64);
    let mut prev: Vec<Moved> = vec![];
    let mut out = vec![];
    let mut due: Option<(f64, (Option<Win>, Value))> = None;
    for r in &rows[1..] {
        if due.as_ref().is_some_and(|d| r.t >= d.0) {
            e.answer(due.take().unwrap().1);
        }
        let (clock, t, tip) = (std::time::Instant::now(), e.t, e.arm.ps.grip().0);
        e.step(r);
        out = e.moved();
        let s = clock.elapsed().as_secs_f64();
        let dt = (r.t - t).clamp(0.0, GAP);
        (spent, simmed) = (spent + s, simmed + dt);
        // 0.033 s 만큼 도는 데 걸린 시간
        worst = worst.max(s / dt.max(0.01) * 0.033);
        if let Some(q) = e.ask.take() {
            let clock = std::time::Instant::now();
            let a = search(w, &q);
            let s = clock.elapsed().as_secs_f64();
            found.push(json!({"ms": (s * 1e3).round(), "found": a.0.is_some()}));
            due = Some((r.t + if late < 0.0 { s } else { late }, a));
        }
        // 한 장면에 물체가 간 거리에서 집게가 간 거리를 뺀 것
        let went = kin::norm(kin::sub(e.arm.ps.grip().0, tip));
        for m in &out {
            if let (Some(p), Some(i)) = (prev.iter().find(|p| p.id == m.id), w.objs.iter().position(|o| o.id == m.id as u64)) {
                let c = w.scene.objs[i].center;
                jump = jump.max(kin::norm(kin::sub(moved_to(m, c), moved_to(p, c))) - went);
            }
        }
        prev = out.clone();
    }
    let mm = |p: V3| p.map(|x| (x * 1e4).round() / 10.0);
    let list: Vec<Value> = w.objs.iter().enumerate().filter_map(|(i, o)| {
        let m = out.iter().find(|m| m.id as u64 == o.id);
        if m.is_none() && e.stuck[i].is_none() {
            return None;
        }
        let c = w.scene.objs[i].center;
        Some(json!({
            "id": o.id, "name": o.name, "from_mm": mm(c),
            "to_mm": m.map(|m| mm(moved_to(m, c))),
            "lean_deg": m.map(|m| (m.r[8].clamp(-1.0, 1.0).acos().to_degrees() * 10.0).round() / 10.0),
            "still": m.map(|m| m.still), "lost": e.lost[i], "unfit": w.unfit[i],
            "rigid_mm": e.stuck[i].map(|at| { let (r, t) = w.went(i, &at); mm(kin::add(kin::mv(&r, c), t)) }),
        }))
    }).collect();
    let moved: Vec<Value> = out.iter().map(|m| json!({"id": m.id, "r": m.r, "t": m.t, "still": m.still, "base_t": m.base_t})).collect();
    Ok(json!({"moved": moved, "objects": list, "in_world": w.objs.len(), "overlaps": w.model.overlaps, "broken": e.broken, "notes": e.notes, "sim_s": (simmed * 10.0).round() / 10.0, "ms_per_33ms": (spent / simmed.max(1e-9) * 330.0).round() / 10.0, "worst_ms_per_33ms": (worst * 1e4).round() / 10.0, "searches": found, "jaw_lag_ticks": (e.lag[0] * 651.9).round(), "tip_lag_mm": (e.lag[1] * 1e4).round() / 10.0, "biggest_step_mm": (jump * 1e4).round() / 10.0, "done": e.done()}))
}

fn moved_to(m: &Moved, c: V3) -> V3 {
    let r: M3 = std::array::from_fn(|i| std::array::from_fn(|k| m.r[3 * i + k]));
    kin::add(kin::mv(&r, c), m.t)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 고리: 바깥 반지름 ro, 안 ri, 책상 위 40 mm
    fn ring(ro: f64, ri: f64) -> Vec<[V3; 3]> {
        let n = 48;
        let at = |r: f64, k: usize, z: f64| -> V3 { let a = std::f64::consts::TAU * (k % n) as f64 / n as f64 + 0.01; [0.3 + r * a.cos(), 0.1 + r * a.sin(), z] };
        let (z0, z1) = (kin::DESK_Z, kin::DESK_Z + 0.04);
        let mut t = vec![];
        let mut quad = |a: V3, b: V3, c: V3, d: V3| t.extend([[a, b, c], [a, c, d]]);
        for k in 0..n {
            quad(at(ro, k, z0), at(ro, k + 1, z0), at(ro, k + 1, z1), at(ro, k, z1));
            quad(at(ri, k + 1, z0), at(ri, k, z0), at(ri, k, z1), at(ri, k + 1, z1));
            quad(at(ro, k, z1), at(ro, k + 1, z1), at(ri, k + 1, z1), at(ri, k, z1));
            quad(at(ri, k, z0), at(ri, k + 1, z0), at(ro, k + 1, z0), at(ro, k, z0));
        }
        t
    }

    /// 벽만 실제 두께로 얇아지고 바깥면은 그대로다
    #[test]
    fn a_ring_gets_the_wall_the_jaws_measured() {
        let t = ring(0.045, 0.037);
        let (_, own) = staves(&t, None).unwrap();
        assert!((own - 0.008).abs() < 5e-4, "{own}");
        let (parts, _) = staves(&t, Some(0.003)).unwrap();
        let far: Vec<f64> = parts.iter().flatten().map(|p| (p[0] - 0.3).hypot(p[1] - 0.1)).collect();
        let (lo, hi) = far.iter().fold((f64::MAX, f64::MIN), |s, x| (s.0.min(*x), s.1.max(*x)));
        assert!(hi > 0.0444 && lo > 0.041, "{lo} {hi}");
    }

    /// 닫히다 느려지면 누르는 것이고 벌어지면 놓는 것이다. 가만히 있는 집게는 누르지 않는다
    /// 옆면이 많은 깡통도 토막마다 점이 몇 안 되고, 문 자리만 얇아진다
    #[test]
    fn a_can_is_nipped_without_piling_up_points() {
        let can: Vec<V3> = (0..720).map(|k| { let a = std::f64::consts::TAU * (k / 2) as f64 / 360.0; [0.03 * a.cos(), if k % 2 > 0 { 0.055 } else { -0.055 }, 0.03 * a.sin()] }).collect();
        let out = nipped(&[can], [0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.0, 0.06, 0.05);
        assert!(out.len() > 6 && out.iter().all(|p| p.len() <= KEEP));
        let wide = |y: f64| out.iter().flatten().filter(|p| (p[1] - y).abs() < 1e-6).fold((f64::MAX, f64::MIN), |s, p| (s.0.min(p[0]), s.1.max(p[0])));
        let (mid, end) = (wide(0.0), wide(0.055));
        assert!((mid.1 - mid.0 - 0.05).abs() < 0.002 && (end.1 - end.0 - 0.06).abs() < 0.002, "{mid:?} {end:?}");
    }

    #[test]
    fn the_jaws_press_when_they_stop_closing() {
        let mut p = Press::default();
        let g = [0.8, 0.8, 0.7, 0.6, 0.5, 0.4, 0.395, 0.394, 0.394, 0.394, 0.44, 0.5];
        let got: Vec<bool> = g.iter().enumerate().map(|(k, g)| p.see(0.02 * k as f64, *g)).collect();
        assert_eq!(got, [false, false, false, false, false, false, true, true, true, true, false, false]);
    }

    /// 장면의 시각에는 앞뒤 자세의 사이가 실리고, 멈춤은 앞의 것도 멈췄을 때만
    #[test]
    fn a_frame_gets_the_pose_of_its_own_time() {
        let l = Live { recent: Default::default() };
        let m = |x: f64, still: bool| vec![Moved { id: 3, r: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], t: [x, 0.0, 0.0], still, base_t: 5.0 }];
        l.push(10.0, m(0.0, false));
        l.push(10.02, m(0.004, true));
        let a = l.at(10.005);
        assert!((a[0].t[0] - 0.001).abs() < 1e-12 && !a[0].still && a[0].base_t == 5.0);
        assert!(l.at(10.03)[0].still && l.at(9.0).is_empty() && l.at(20.0).is_empty());
    }

    /// 물체를 물어 들고 옆으로 돌려 놓는다: 물체는 집게를 따라가 거기 서고, 찾는 중에 놓으면 아무것도 내지 않는다
    #[test]
    fn a_block_goes_where_the_arm_puts_it() {
        let (robot, xml) = real().unwrap();
        let side = 0.024;
        let spot = [0.24, 0.0];
        // 벌린 고정 턱이 물체 옆으로 내려오게 물체는 집게 끝에서 조금 앞에
        let block = [spot[0] + 0.0125, spot[1]];
        let tube: Vec<V3> = (0..32).map(|k| { let a = std::f64::consts::TAU * (k / 2) as f64 / 16.0; [block[0] + 0.5 * side * a.cos(), block[1] + 0.5 * side * a.sin(), if k % 2 > 0 { kin::DESK_Z + 0.035 } else { kin::DESK_Z }] }).collect();
        let o = Obj { id: 7, name: "thing".into(), c: block, len: side, wid: side, top: kin::DESK_Z + 0.035, bottom: kin::DESK_Z, tris: crate::drive::geom::hull_faces(&tube).unwrap(), ..Default::default() };
        let pads = crate::drive::pad_gaps(&kin::robot_xml()).unwrap();
        let shut = { let k = pads.partition_point(|x| x.1 < 0.8 * side); pads[k].0 };
        let at = |z: f64| [spot[0], spot[1], kin::DESK_Z + z];
        let down = robot.reach_seeds(at(0.03), [-0.4, 0.6, 1.2]).iter().find_map(|x| robot.tcp_ik_free(at(0.03), &x.1)).expect("the arm reaches the block").0;
        let up = robot.tcp_ik_free(at(0.11), &down).expect("the arm lifts the block").0;
        let turn = 0.4;
        let q = |a: &[f64; 5], pan: f64, g: f64| [a[0] + pan, a[1], a[2], a[3], a[4], g];
        // (걸리는 시간, 자세)
        let keys = [(0.0, q(&up, 0.0, 0.6)), (0.8, q(&down, 0.0, 0.6)), (0.4, q(&down, 0.0, shut)), (0.6, q(&down, 0.0, shut)), (0.8, q(&up, 0.0, shut)), (0.8, q(&up, turn, shut)), (0.8, q(&down, turn, shut)), (0.4, q(&down, turn, 0.6)), (0.8, q(&up, turn, 0.6)), (0.6, q(&up, turn, 0.6))];
        let mut rows = vec![];
        let mut t = 0.0;
        for k in 1..keys.len() {
            let n = (keys[k].0 / 0.02) as usize;
            for i in 0..n {
                let a = i as f64 / n as f64;
                let g: [f64; 6] = std::array::from_fn(|j| keys[k - 1].1[j] + a * (keys[k].1[j] - keys[k - 1].1[j]));
                rows.push(Reading { t: t + 0.02 * i as f64, ticks: kin::ticks_from_model(&crate::source::zero(&robot), &g), jaw: Jaw { load: Some(200.0), bites: Some((3..=6).contains(&k)), id: Some(7) } });
            }
            t += 0.02 * n as f64;
        }
        let w = World::new(&xml, &robot, &[o], &rows[0].ticks, 5.0).unwrap();
        let j = replay(&w, &robot, &rows, 0.0).unwrap();
        let got: Vec<f64> = j["objects"][0]["to_mm"].as_array().unwrap_or_else(|| panic!("{j}")).iter().filter_map(Value::as_f64).collect();
        // 회전 관절만 돌렸으니 굳은 몸으로 붙은 것과 거의 같은 자리
        let to: Vec<f64> = j["objects"][0]["rigid_mm"].as_array().unwrap().iter().filter_map(Value::as_f64).collect();
        assert!((got[0] - to[0]).hypot(got[1] - to[1]) < 20.0 && got[1].abs() > 60.0 && j["moved"][0]["still"] == true && j["moved"][0]["base_t"] == 5.0, "{j}");
        // 답이 놓은 뒤에 온다
        let j = replay(&w, &robot, &rows, 60.0).unwrap();
        assert!(j["moved"].as_array().unwrap().is_empty(), "{j}");
        // 닿지 않고 지나가면 아무것도 없다
        let still: Vec<Reading> = rows.iter().map(|r| Reading { ticks: rows[0].ticks, jaw: Jaw::default(), ..*r }).collect();
        assert!(replay(&w, &robot, &still, 0.0).unwrap()["moved"].as_array().unwrap().is_empty());
    }
}
