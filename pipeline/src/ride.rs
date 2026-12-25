//! 물리가 낸 물체 자세를 지도와 뷰어가 따라감(스트림의 [`Moved`], docs/objects.md).
//!
//! 스트림에는 "그림자 물리가 지도를 읽은 때(base_t)의 자리 → 지금" 변환이 장면마다 온다. 받는 스레드가 물체마다 이어 붙여([`Track`]) 장면에 달아 두면,
//! 본 스레드가 그 장면까지의 움직임을 물체 기억에 옮기고([`Riders`]), 받는 스레드는 처리를 기다리지 않고 뷰어에 바로 낸다([`Quicks`]).
//! 두 쪽 모두 바뀐 만큼만 지금 자세에 곱한다: 사이에 카메라가 자리를 고쳤어도 그 위에서 이어진다. 쥔 물체만은 물리가 지도를 읽은 때의 자세에서 시작한다
//! (손 안의 자리는 물리가 낸 것이 절대값이다).
//! 움직이는 물체는 쥔 물체처럼 관측 · 빈 자리 · 병합에서 빠지고, 있던 자리와 지나는 자리의 깊이는 지워 새 물체가 나지 않는다.

use crate::geom::*;
use crate::maps::{Memory, compose, inverse};
use slam::stream::Moved;
use std::collections::{HashMap, VecDeque};

pub type Pose = (M3, V3);
const HERE: Pose = crate::maps::HERE;

/// 끝난 움직임을 장면에 계속 다는 시간(초): 처리가 받는 쪽보다 이만큼 늦어도 놓치지 않게. 분할이 밀리는 시간(수 초)보다 넉넉히
const KEEP_S: f64 = 30.0;
/// 물체의 지난 자세를 두는 시간(초): 물리가 지도를 읽고 집을 때까지
const PAST_S: f64 = 120.0;
/// 둘레에서 깊이를 지울 최근 자세 수(15 장/초에서 0.3 초: 사진과 관절값 · 물리의 시각 차)
const TRAIL: usize = 5;
/// 멈춘 것으로 본 뒤 다시 움직였다고 볼 거리(m) · 각(rad)
const AGAIN: (f64, f64) = (0.001, 0.0175);
/// 멈춘 채 한 장면에 이만큼 넘게 뛰면(m · rad) 그 사이 움직인 장면이 버려진 것: 흐르는 것과 가름
const JUMP: (f64, f64) = (0.002, 0.035);
/// 이보다 적게 바뀐 자세는 같은 자세(m · rad): 물리의 떨림으로 화면을 다시 그리지 않게
const SAME: (f64, f64) = (0.0003, 0.0035);
/// 깊이를 지우는 상자 여유(m)
const MARGIN: f64 = 0.01;
/// 변환 둘을 견주는 점(m): 팔이 닿는 가운데쯤
const REACH: V3 = [0.3, 0.0, 0.0];

/// 물체 하나의 한 번 움직임(목록에 나타나서, 빠지거나 기준 시각이 바뀔 때까지)
#[derive(Clone, Debug)]
pub struct Ride {
    /// 움직임 번호(받은 차례)
    pub n: u64,
    pub id: u32,
    /// 물리가 지도를 읽은 때: 변환은 그때 자리에서 센 것
    pub base_t: f64,
    /// 아직 목록에 있음
    pub open: bool,
    pub still: bool,
    /// 멈춘 횟수: 멈춘 채 조금씩 흐르는 것은 다시 움직인 것이 아니다
    halts: u32,
    /// 자세가 마지막으로 바뀐 장면 시각 · 마지막으로 실려 온 시각
    pub t_turn: f64,
    t_last: f64,
    /// 시작 자리 → 지금(받은 좌표)
    pub now: Pose,
    /// 같은 기준(base_t)에서 센 앞 움직임이 끝난 변환. 카메라가 아직 못 본 물체를 또 움직이면 물리는 옛 기준에서 이어 세므로, 이만큼은 이미 옮긴 것이다
    since: Pose,
    /// 마지막으로 실려 온 장면의 집게 틀 자세(받은 좌표, 쥐고 있었으면): 물리가 끊기면 물체는 그때의 집게에 붙는다
    grip: Option<Pose>,
    /// 최근 자세들(지금 것까지)
    trail: VecDeque<Pose>,
}

/// 점 at 이 두 변환에서 벌어진 거리와 두 변환의 각 차가 lim 안인가
fn near(a: &Pose, b: &Pose, at: &V3, lim: (f64, f64)) -> bool {
    let d = norm(&sub(&add(&mv(&a.0, at), &a.1), &add(&mv(&b.0, at), &b.1)));
    let tr: f64 = (0..3).map(|i| dot(&a.0[i], &b.0[i])).sum();
    d <= lim.0 && ((tr - 1.0) / 2.0).clamp(-1.0, 1.0).acos() <= lim.1
}

/// 받는 스레드: 장면마다 실려 온 것을 물체별 움직임으로
#[derive(Default)]
pub struct Track {
    rides: Vec<Ride>,
    /// 물체마다 마지막으로 실려 온 기준 시각과 변환
    ends: HashMap<u32, (f64, Pose)>,
    n: u64,
}

impl Track {
    /// 장면 하나(시각 t)에 실려 온 것. grip: 이 장면의 집게 틀 자세(쥐고 있으면). from: 지도를 지운 때 — 그보다 앞서 읽은 지도에서 센 것은 버린다(번호가 새 지도의 다른 물체다).
    /// 답: 지금까지의 움직임들(시작한 차례, 끝난 것은 KEEP_S 동안)
    pub fn see(&mut self, t: f64, moved: &[Moved], grip: Option<Pose>, from: f64) -> Vec<Ride> {
        let moved = || moved.iter().filter(|m| m.base_t >= from && m.r.iter().chain(&m.t).all(|x| x.is_finite()));
        // 시각이 거꾸로 가면(이어 부은 스트림) 앞 것은 버림
        self.rides.retain(|r| r.t_last <= t && (r.open || t - r.t_last <= KEEP_S));
        for r in self.rides.iter_mut().filter(|r| r.open && !moved().any(|m| m.id == r.id && m.base_t == r.base_t)) {
            r.open = false;
        }
        for m in moved() {
            let now: Pose = (std::array::from_fn(|i| std::array::from_fn(|j| m.r[3 * i + j])), m.t);
            let i = self.rides.iter().position(|r| r.open && r.id == m.id).unwrap_or_else(|| {
                self.n += 1;
                self.rides.push(Ride { n: self.n, id: m.id, base_t: m.base_t, open: true, still: false, halts: 0, t_turn: t, t_last: t, now, since: self.ends.get(&m.id).filter(|e| e.0 == m.base_t).map_or(HERE, |e| e.1), grip, trail: VecDeque::new() });
                self.rides.len() - 1
            });
            let r = &mut self.rides[i];
            if !near(&r.now, &now, &REACH, SAME) {
                r.t_turn = t;
            }
            r.halts += (m.still && (!r.still || !near(&r.now, &now, &REACH, JUMP))) as u32;
            (r.now, r.still, r.t_last, r.grip) = (now, m.still, t, grip);
            if r.trail.len() == TRAIL {
                r.trail.pop_front();
            }
            r.trail.push_back(now);
            self.ends.insert(m.id, (m.base_t, now));
        }
        self.rides.clone()
    }
}

/// 물리가 쥔(놓은) 물체 id 의 자세를 맡고 있나. since: 이 쥠이 시작한 시각(그 전에 멈춘 움직임은 이 쥠의 것이 아니다).
/// until: 놓았으면 마지막으로 쥔 시각 — 그 뒤에 멈추고 끝난 움직임도 이 놓음의 것이다. 쥔 채 물리가 끊긴 것은 아니다
pub fn drives(rides: &[Ride], id: u32, since: f64, until: Option<f64>) -> bool {
    rides.iter().any(|r| r.id == id && match (r.open, r.still) {
        (true, false) => true,
        (true, true) => r.t_turn >= since,
        (false, true) => r.t_turn >= since && until.is_some_and(|u| r.t_last >= u),
        (false, false) => false,
    })
}

/// 받은 좌표의 변환 → 지도 좌표(수평 맞춤 회전 fix, 바닥 높이 z0)
fn to_map(p: &Pose, fix: &M3, z0: f64) -> Pose {
    let f: Pose = (*fix, [0.0, 0.0, -z0]);
    compose(&compose(&f, p), &inverse(&f))
}

/// 받은 좌표의 자세 → 지도 좌표(변환이 아니라 자세라 왼쪽에서만 곱한다)
fn pose_to_map(p: &Pose, fix: &M3, z0: f64) -> Pose {
    compose(&(*fix, [0.0, 0.0, -z0]), p)
}

/// 깊이를 지울 상자: 세계 → 물체 틀, 물체 틀 상자의 가운데 · 반폭(여유 포함), 세계에서 감싸는 상자
pub struct Zone {
    inv: Pose,
    c: V3,
    h: V3,
    lo: V3,
    hi: V3,
}

impl Zone {
    fn new(pose: &Pose, c: &V3, size: &V3) -> Zone {
        let h = size.map(|s| s / 2.0 + MARGIN);
        let q = add(&mv(&pose.0, c), &pose.1);
        let e: V3 = std::array::from_fn(|i| (0..3).map(|j| pose.0[i][j].abs() * h[j]).sum());
        Zone { inv: inverse(pose), c: *c, h, lo: sub(&q, &e), hi: add(&q, &e) }
    }
    pub fn has(&self, q: &V3) -> bool {
        (0..3).all(|k| q[k] >= self.lo[k] && q[k] <= self.hi[k]) && {
            let b = add(&mv(&self.inv.0, q), &self.inv.1);
            (0..3).all(|k| (b[k] - self.c[k]).abs() <= self.h[k])
        }
    }
}

/// 물체 기억에 옮긴 한 움직임
struct On {
    id: u32,
    /// 마지막으로 옮긴 변환과 그때 물체 자세(지도 좌표)
    last: Pose,
    pose: Pose,
    start: Pose,
    /// 따라가는 중(관측에서 뺌) · 자리에 둔 때의 멈춘 횟수
    up: bool,
    halts: u32,
}

/// 물체의 지난 자세: (그 자세가 된 장면 시각, 몸의 틀([`crate::maps::Obj::mold`]), 자세)
type Past = HashMap<u32, Vec<(f64, (u32, u32), Pose)>>;

/// 본 스레드: 움직임을 물체 기억에
#[derive(Default)]
pub struct Riders {
    on: HashMap<u64, On>,
    past: Past,
}

/// 한 장면을 옮긴 뒤
#[derive(Default)]
pub struct Step {
    /// 자리에 놓인 물체가 있음
    pub put: bool,
    /// 집게가 놓았는데 멈추기 전에 물리가 끊긴 물체: 부르는 쪽이 물리 없을 때처럼 세운다
    pub cut: Vec<u32>,
    pub zones: Vec<Zone>,
}

/// 움직임이 끝난 물체를 지금 자리에. 멈추기 전에 끊긴 쥔 물체는 부르는 쪽이 세운다
fn land(mem: &mut Memory, id: u32, still: bool, out: &mut Step) {
    if !still && mem.objs.iter().any(|o| o.id == id && o.state == "held") {
        out.cut.push(id);
    } else {
        common::info!("물리: 물체 O{id} 가 {}, 이 자리에 둠", if still { "멈춰 섬" } else { "멈추기 전에 끊김" });
        mem.alight(id, still);
    }
    out.put = true;
}

/// 물리가 지도를 읽은 때(base_t = 그 판 view.json 의 stamp) 물체 id 의 자세. 그 뒤 몸을 새로 쌓았으면(mold) 모름
fn at_base(past: &Past, id: u32, mold: (u32, u32), base_t: f64) -> Option<Pose> {
    past.get(&id)?.iter().rev().find(|x| x.0 <= base_t + 1e-6).filter(|x| x.1 == mold).map(|x| x.2)
}

impl Riders {
    /// 장면 끝마다 놓여 있는 물체의 자세를, 그 자세가 된 장면 시각과 함께 적어 둠(움직이지 않은 물체의 줄은 늘지 않는다)
    pub fn note(&mut self, mem: &Memory, t: f64) {
        self.past.retain(|id, _| mem.objs.iter().any(|o| o.id == *id));
        for o in mem.objs.iter().filter(|o| o.carry.is_none()) {
            let p = self.past.entry(o.id).or_default();
            // 시각이 거꾸로 가면 앞 것은 버림
            p.retain(|x| x.0 <= t);
            if p.last().is_none_or(|x| (x.1, x.2) != (o.mold(), o.pose)) {
                p.push((if o.pose_ver > 0 { o.pose_t } else { f64::NEG_INFINITY }, o.mold(), o.pose));
            }
            // 그 시각까지 통했던 것(다음 줄이 PAST_S 안)은 남김
            while p.len() > 1 && t - p[1].0 > PAST_S {
                p.remove(0);
            }
        }
    }

    /// hold: 집게가 쥔 물체와 그 집게 틀 자세(세계)
    pub fn step(&mut self, mem: &mut Memory, rides: &[Ride], hold: Option<(u32, Pose)>, fix: &M3, z0: f64) -> Step {
        let mut out = Step::default();
        // 목록에서 빠진 움직임(시각이 거꾸로 간 스트림, KEEP_S 넘게 밀린 처리)을 잊기 전에 내려놓는다: 두면 관측 · 병합에서 영영 빠진다
        let mut old: Vec<u64> = self.on.keys().copied().filter(|n| !rides.iter().any(|r| r.n == *n)).collect();
        old.sort_unstable();
        for on in old.into_iter().filter_map(|n| self.on.remove(&n)).filter(|on| on.up) {
            // 집게가 쥐고 있으면 굳은 몸으로 이어 간다
            if hold.is_none_or(|h| h.0 != on.id) && mem.objs.iter().any(|o| o.id == on.id && o.carry.is_some()) {
                land(mem, on.id, false, &mut out);
            }
        }
        for r in rides {
            // 그 사이 다른 기록에 합쳐졌으면 남은 번호로. 변환은 세계의 것이라 틀이 달라도 그대로 곱한다
            let id = mem.survivor(r.id);
            let Some(o) = mem.objs.iter().find(|o| o.id == id && !o.off_desk()) else { continue };
            let t = to_map(&r.now, fix, z0);
            let new = !self.on.contains_key(&r.n);
            // 같은 물체의 새 움직임이 뒤에 있음(물리가 세계를 새로 지음): 앞의 것은 자리에 두지 않고 넘겨준다
            let next = rides.iter().any(|q| q.n > r.n && mem.survivor(q.id) == id);
            // 쥔 물체의 시작 자리: 물리가 지도를 읽은 때의 자세, 모르면 턱이 앉히기 전 자리. 밀린 물체는 지금 자리에서
            let base = o.carry0.as_ref().and_then(|_| at_base(&self.past, id, o.mold(), r.base_t)).filter(|_| new);
            let from = base.or(o.carry0.as_ref().map(|g| g.start)).unwrap_or(o.pose);
            let since = if base.is_some() { HERE } else { to_map(&r.since, fix, z0) };
            // 처음 보는데 이미 끊긴 움직임이고, 집게가 그 사이 놓은 물체: 물리 없이 놓은 자리(release_on)가 말한다
            if new && !r.open && !r.still && o.carry.is_none() && (r.grip.is_some() || o.pose_by == 0 && o.settle.is_some() && o.pose_t == mem.clock) {
                continue;
            }
            let on = self.on.entry(r.n).or_insert(On { id, last: since, pose: from, start: from, up: false, halts: 0 });
            // 물리가 끊겨 그 사이 굳은 몸으로 놓였음
            if on.up && o.carry.is_none() {
                (on.up, on.halts) = (false, r.halts);
                continue;
            }
            if !on.up {
                if !new && if r.still { r.halts == on.halts } else { !r.open || near(&t, &on.last, &REACH, AGAIN) } {
                    continue;
                }
                if !new {
                    (on.pose, on.start) = (from, from);
                }
                on.up = true;
                mem.ride(id);
            }
            let q = compose(&compose(&t, &inverse(&on.last)), &on.pose);
            (on.last, on.pose) = (t, q);
            mem.ride_to(id, q);
            if let Some((_, g)) = hold.filter(|h| h.0 == id) {
                // 물리가 끊기면 끊긴 때의 집게에 굳은 몸으로 붙어 지금 집게까지 간다(처리 장면 사이에 집게는 수 cm 를 간다)
                mem.relink(id, r.grip.filter(|_| !r.open).map_or(g, |q| pose_to_map(&q, fix, z0)));
                if !r.open {
                    mem.carry_to(id, g);
                }
                (on.up, on.halts) = (r.open, r.halts);
            } else if r.still || !r.open {
                (on.up, on.halts) = (false, r.halts);
                if !next || r.still {
                    land(mem, id, r.still, &mut out);
                }
            }
            if on.up {
                let o = mem.objs.iter().find(|o| o.id == id).unwrap();
                let back = inverse(&t);
                out.zones.push(Zone::new(&on.start, &o.ctr, &o.size));
                out.zones.extend(r.trail.iter().map(|p| Zone::new(&compose(&compose(&to_map(p, fix, z0), &back), &q), &o.ctr, &o.size)));
            }
        }
        out
    }
}

/// 처리한 장면의 물체 자세(받는 스레드가 봄)
pub struct Seen {
    pub t: f64,
    pub objs: HashMap<u32, SeenObj>,
    /// 합쳐진 번호 → 남은 번호
    pub joined: HashMap<u32, u32>,
    past: Past,
}
#[derive(Clone, Copy)]
pub struct SeenObj {
    pub pose: Pose,
    /// 쥔 물체: 턱이 앉히기 전 자세
    pub start: Option<Pose>,
    pub frame: u32,
    pub ctr: V3,
    mold: (u32, u32),
}
impl Seen {
    pub fn of(mem: &Memory, riders: &Riders, t: f64) -> Seen {
        let objs = mem.objs.iter().filter(|o| !o.off_desk() && o.n_obs >= crate::SHOW_OBS);
        Seen { t, objs: objs.map(|o| (o.id, SeenObj { pose: o.pose, start: o.carry0.as_ref().map(|g| g.start), frame: o.frame, ctr: o.ctr, mold: o.mold() })).collect(), joined: mem.joined.clone(), past: riders.past.clone() }
    }
}
pub static SEEN: std::sync::Mutex<Option<std::sync::Arc<Seen>>> = std::sync::Mutex::new(None);

/// 뷰어에 보내는 자세의 표시(칸 11 의 flags). 표시가 없으면 움직인 적 없거나, 물리 없이 놓여 카메라를 기다리는 자리
/// R, p 가 그려진 집게 링크에 대한 자세(없으면 세계 자세)
pub const IN_GRIP: u32 = 1;
/// 물리가 말한 자리: 카메라가 아직 확인하지 않음
pub const BY_PHYSICS: u32 = 2;
/// 옮긴 뒤 카메라가 본 것에 맞춘 자리
pub const BY_CAMERA: u32 = 4;
/// 물리가 멈췄다고 함(BY_PHYSICS 와 함께)
pub const STILL: u32 = 8;

/// 뷰어에 바로 내는 자세 하나
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quick {
    pub id: u32,
    pub frame: u32,
    pub flags: u32,
    pub t: f64,
    pub pose: Pose,
    n: u64,
    last: Pose,
    world: Pose,
    still: bool,
    halts: u32,
    /// 이 자세로 쥔 쥠이 시작한 시각(쥔 적 없으면 NaN)
    hold: f64,
}

/// 받는 스레드: 움직이는 물체들의 지금 자세
#[derive(Default)]
pub struct Quicks {
    at: Vec<Quick>,
}

impl Quicks {
    /// link: 이 때의 집게 링크(지도 좌표), held: 집게가 쥔 물체, since: 마지막 쥠이 시작한 시각
    #[allow(clippy::too_many_arguments)]
    pub fn step(&mut self, rides: &[Ride], seen: &Seen, fix: &M3, z0: f64, link: Option<&Pose>, held: Option<u32>, since: f64, t: f64) -> &[Quick] {
        for r in rides {
            let id = crate::maps::survivor(&seen.joined, r.id);
            let Some(o) = seen.objs.get(&id) else { continue };
            let now = to_map(&r.now, fix, z0);
            let old = self.at.iter().position(|q| q.id == id);
            // 지난 움직임이거나, 이미 끝난 움직임을 처음 봄: 처리한 자세가 말한다
            if old.is_some_and(|i| self.at[i].n > r.n) || !r.open && old.is_none_or(|i| self.at[i].n != r.n) {
                continue;
            }
            let i = old.unwrap_or_else(|| {
                self.at.push(Quick { id, frame: o.frame, flags: 0, t: f64::NEG_INFINITY, pose: o.pose, n: 0, last: HERE, world: o.pose, still: true, halts: 0, hold: f64::NAN });
                self.at.len() - 1
            });
            let q = &mut self.at[i];
            let grip = link.filter(|_| held == Some(id));
            // 쥔 채 물리가 끊김: 손 안의 마지막 자세 그대로 집게에 굳은 몸으로, 놓으면 그 자리에
            if !r.open && (!r.still || q.flags & IN_GRIP != 0) {
                match grip {
                    Some(l) if q.flags & IN_GRIP != 0 && q.hold == since => (q.flags, q.world) = (IN_GRIP, compose(l, &q.pose)),
                    None if q.flags & IN_GRIP != 0 => (q.flags, q.pose, q.t) = (0, q.world, t),
                    _ => {}
                }
                continue;
            }
            // 새 움직임, 또는 멈췄다 다시 움직임: 처리한 자세가 내가 낸 것보다 새로우면 거기서부터
            let first = q.n != r.n;
            let again = if r.still { q.halts != r.halts } else { !near(&now, &q.last, &REACH, AGAIN) };
            if first || q.still && again {
                let mut since = to_map(&r.since, fix, z0);
                if seen.t >= q.t {
                    // 본 스레드(Riders)와 같은 시작 자리
                    let read = at_base(&seen.past, id, o.mold, r.base_t).filter(|_| first && (held == Some(id) || o.start.is_some()));
                    if read.is_some() {
                        since = HERE;
                    }
                    q.world = read.or(o.start).unwrap_or(o.pose);
                }
                q.frame = o.frame;
                if first {
                    (q.n, q.last) = (r.n, since);
                }
            } else if q.still {
                continue;
            }
            q.world = compose(&compose(&now, &inverse(&q.last)), &q.world);
            (q.last, q.still, q.halts) = (now, r.still && held != Some(id), r.halts);
            let by = BY_PHYSICS | if q.still { STILL } else { 0 };
            let (flags, pose) = match grip {
                Some(l) => (by | IN_GRIP, compose(&inverse(l), &q.world)),
                None => (by, q.world),
            };
            if grip.is_some() {
                q.hold = since;
            }
            if first || flags != q.flags || !near(&pose, &q.pose, &o.ctr, SAME) || q.still && pose != q.pose {
                (q.flags, q.pose, q.t) = (flags, pose, t);
            }
        }
        // 물리가 맡지 않은 새 쥠이 시작되면 예전 자세는 비킨다
        self.at.retain(|q| rides.iter().any(|r| r.n == q.n) && (held != Some(q.id) || q.hold == since || drives(rides, q.id, since, None)));
        &self.at
    }
}

/// 받는 쪽의 빠른 길: 분할 · 처리를 기다리지 않고 움직이는 물체들의 자세를 낸다. 관절 블록에 실려 오면 관절 블록 주기로, 아니면 장면마다
#[derive(Default)]
pub struct Fast {
    track: Track,
    quicks: Quicks,
    /// 관절 블록에 실려 온 적이 있음: 그 뒤로 (늦게 오는) 장면의 것은 뷰어에 쓰지 않는다
    blocks: bool,
}
pub static FAST: std::sync::LazyLock<std::sync::Mutex<Fast>> = std::sync::LazyLock::new(Default::default);

impl Fast {
    /// 이 입력(관절 블록인가)이 뷰어 자세를 맡나
    pub fn takes(&mut self, block: bool, moved: &[Moved]) -> bool {
        self.blocks |= block && !moved.is_empty();
        self.blocks == block
    }
    #[allow(clippy::too_many_arguments)]
    pub fn step(&mut self, t: f64, moved: &[Moved], from: f64, fix: &M3, z0: f64, link: Option<&Pose>, held: Option<u32>, since: f64) -> &[Quick] {
        let rides = self.track.see(t, moved, None, from);
        match SEEN.lock().unwrap().clone() {
            Some(seen) if !rides.is_empty() => self.quicks.step(&rides, &seen, fix, z0, link, held.map(|h| crate::maps::survivor(&seen.joined, h)), since, t),
            _ => &[],
        }
    }
}
