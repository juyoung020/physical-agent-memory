//! `pam-arm rl on <정책> <물체>`: 강화학습 정책 하나를 켠다. 끝나거나(성공 · 시간 · 위험) `pam-arm rl off` 하면 꺼진다.
//!
//! 정책은 `rl/<이름>.bin`(가중치, 형식은 docs/rl.md). 50 Hz 로 관절값을 읽고 → 관측 → 신경망(CPU) → 목표 관절각을 동작 포트의 스트림으로 보낸다.
//! 물체 자리는 켤 때 지도에서 읽는다. 그림은 쓰지 않는다: 물체 자리와 카메라 자세(FK)에서 화면 자리를 바로 셈한다.
//! 꺼져도 팔은 그 자리에 토크를 켠 채 선다(`pam-arm rest` 가 내려놓는다).
use crate::act::Obj;
use crate::moveto::{HOVER, LIFT, REST_NEAR, UP, Way, pp, solid};
use crate::source::{ArmAddr, REAL_ARM, model_q, ticks};
use kin::{Robot, V3, add, dot, norm, scale, sub};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub const HELP: &str = "pam-arm rl on focus|pick <O<id>|name|x y> [--mem <memory folder>] [--arm host:port] [--weights <file>] [--secs s] [--tries n] [--obs <file>] [--go]
pam-arm rl on place <O<id>|name|x y> --on <O<id>|name> [same options]
pam-arm rl off       turn the running policy off: the arm stops where it is and keeps its torque
pam-arm rl back      put the object the last pick holds down where it was grasped: back along the way it was lifted, open, up again
pam-arm rl status    which policy runs, on what, and how the last one ended; after a pick also whether the object is still in the jaws (holding)

pam-arm rl bench <scene.txt | map folder> … [--weights <file>] … [--near <n>] [--place] [--secs s] [--out <jsonl>]
    no arm: picks the first object of every scene in the physics, many at once and without waiting, and counts for every refusing or stopping rule
    how often it said no and how often the object was lifted all the same (docs/rl.md, Measuring a policy and its rules)
    a map folder: every object of the map that could be picked, with the map's meshes as the physics. --move: the same for pam-arm move, to two free places per object
    --choose: how often `pam-arm seq` lifts the object the way it chooses, against the policy alone, in --near <n> worlds it did not choose in
      with --then \"<place step of pam-arm seq>\": how often the object ends up standing there

  Turns a learned policy on for one object and answers in one JSON line when it is off again (reached, time over, rl off, or stopped for safety).
  focus: turns the wrist camera to the object and stops with it in the middle of the picture at a distance that fits its size. The jaws do not move.
  pick: grasps the object and lifts it 5 cm (12 to 42 cm from the base, within 95 degrees of straight ahead; the object needs a mesh). The arm keeps holding it afterwards.
    When the jaws close on nothing, the time runs out or the object slips, the arm looks at the object again and tries again where the map then has it, 3 tries in all (--tries).
    The answer has hold, grip_ticks and max_load (the highest load of each joint, 1000 = all it can give).
  place: picks the object as above, then a second policy sets it down on the object given by --on. Between the two the arm stands still and the way from there is checked;
    when that check fails the object goes back to where it was grasped. Look at the object afterwards: the answer says where the policy let go, not where the object came to rest.
  --obs writes what the network got and gave at every step (pick and place, 50 lines a second, JSON).
  Without --go: runs the policy on the arm model only and says whether it would stay clear of the objects. rehearsal: did not hold it = the model without
    physics did not close on the object; that is no reason to refuse and --go tries it.
    pick: when the arm would touch something or the object is outside those distances, the pick is run four times in the physics and refused only if fewer than three lift it
    without moving anything else (plan.physics).
  With --go the real arm moves (default 127.0.0.1:7755; the twin arm is --arm 127.0.0.1:17755). After it, pam-arm rest puts the arm down.";

/// 제어 주기와 학습 때의 수(시뮬 `src/task.h` · `deskfocus.h` 와 같은 값)
pub(crate) const DT: f64 = 0.02;
pub(crate) const ACT: [f64; 6] = [0.05, 0.05, 0.05, 0.05, 0.08, 0.08];
/// 정책 하나를 켜 두는 시간(s)
const SECS: f64 = 6.0;
/// 목표가 실제 관절보다 앞서는 한계(rad), 학습과 같은 값(서보 서버의 충돌 정지 22° 안)
pub(crate) const LEAD: f64 = 0.2;
const TAN_V: f64 = 0.39040;
const ASPECT: f64 = 4.0 / 3.0;
/// 도달: 가운데 오차(화면 반 높이 = 1, 0.15 = 36 화소), 거리 차, 이어진 칸 수. 학습은 0.10 · −3..+5 cm: 정책이 그 안으로 가려 하고, 여기서는 물체를 잘 볼 수 있으면 됐다고 본다
const SEE_R: f64 = 0.15;
const SEE_DZ: (f64, f64) = (-0.05, 0.08);
const SEE_N: u32 = 10;
/// 정책 가중치 뒤에 붙는 점 인코더(7 → 48 → 64)의 크기: focus 는 쓰지 않는다
const ENC: usize = 7 * 48 + 49 * 64;
/// 물체 하나를 나타내는 점 수
const PTS: usize = 32;
/// 켜져 있는 동안 표시 · 끄기 파일
/// 켠 정책의 상태를 두는 폴더: 실물은 data/rl, 다른 팔(쌍둥이)은 그 안의 포트 이름 폴더. 하나를 같이 쓰면 가상 팔 시험이 실물의 마지막 집기를 덮어써
/// 든 물체를 내려놓지 못한다(2026-12-24)
static DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

fn dir() -> &'static Path {
    DIR.get_or_init(|| "data/rl".into())
}

pub(crate) fn dir_of(arm: &ArmAddr) -> PathBuf {
    let port = arm.state.rsplit(':').next().unwrap_or_default();
    if REAL_ARM.ends_with(port) { "data/rl".into() } else { Path::new("data/rl").join(port) }
}

/// 가중치 하나: 입력 정규화 + ELU 층(열 우선, 끝 입력은 치우침 1)
pub struct Net {
    mu: Vec<f32>,
    sd: Vec<f32>,
    layers: Vec<(usize, usize, Vec<f32>)>,
}

impl Net {
    /// 파일: [표식, 입력 수, 정책 가중치 수, 가치 가중치 수] i32, 평균 · 표준편차, 행동 log 표준편차 6, 정책 · 가치 가중치(f32)
    pub fn read(b: &[u8], sizes: &[usize]) -> Result<Net, String> {
        let int = |i: usize| b.get(4 * i..4 * i + 4).map(|x| i32::from_le_bytes(x.try_into().unwrap()));
        let (Some(0x4b53_4544), Some(dim), Some(np), Some(nv)) = (int(0), int(1), int(2), int(3)) else { return Err("정책 파일이 아님".into()) };
        let (dim, np, nv) = (dim as usize, np as usize, nv as usize);
        let want: usize = sizes.windows(2).map(|w| (w[0] + 1) * w[1]).sum();
        if dim != sizes[0] || np != want + ENC || b.len() != 16 + 4 * (2 * dim + 6 + np + nv) {
            return Err(format!("정책 크기가 다름: 입력 {dim} · 가중치 {np} (맞는 값 {} · {})", sizes[0], want + ENC));
        }
        let f: Vec<f32> = b[16..].chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect();
        if f.iter().any(|x| !x.is_finite()) {
            return Err("정책에 유한하지 않은 값".into());
        }
        let mut at = 2 * dim + 6;
        let layers = sizes
            .windows(2)
            .map(|w| {
                let n = (w[0] + 1) * w[1];
                at += n;
                (w[0], w[1], f[at - n..at].to_vec())
            })
            .collect();
        Ok(Net { mu: f[..dim].to_vec(), sd: f[dim..2 * dim].to_vec(), layers })
    }
    pub fn run(&self, x: &[f64]) -> Vec<f64> {
        let mut a: Vec<f32> = x.iter().zip(self.mu.iter().zip(&self.sd)).map(|(&x, (m, s))| ((x as f32 - m) / s).clamp(-6.0, 6.0)).collect();
        for (l, (n, m, w)) in self.layers.iter().enumerate() {
            a.push(1.0);
            let mut y = vec![0f32; *m];
            for j in 0..=*n {
                for i in 0..*m {
                    y[i] += w[j * m + i] * a[j];
                }
            }
            if l + 1 < self.layers.len() {
                y.iter_mut().for_each(|v| if *v < 0.0 { *v = v.exp() - 1.0 });
            }
            a = y;
        }
        a.into_iter().map(f64::from).collect()
    }
}

/// 정책이 보는 물체: 둘레 상자의 가운데, 가로 반지름, 가운데에서 윗면까지, 고르게 떨어진 표면 점
pub(crate) struct Thing {
    pub(crate) id: u64,
    pub(crate) p: V3,
    rad: f64,
    top: f64,
    pts: Vec<V3>,
}

pub(crate) fn thing(o: &Obj) -> Thing {
    let mut v: Vec<V3> = o.tris.iter().flatten().copied().collect();
    if v.len() < 12 {
        v = o.outline.iter().flat_map(|q| [o.bottom, (o.bottom + o.top) / 2.0, o.top].map(|z| [o.c[0] + q[0], o.c[1] + q[1], z])).collect();
    }
    if v.is_empty() {
        let (s, c) = o.yaw.sin_cos();
        for (a, b) in [(-0.5, -0.5), (-0.5, 0.5), (0.5, -0.5), (0.5, 0.5)] {
            let (u, w) = (a * o.len, b * o.wid);
            v.extend([o.bottom, o.top].map(|z| [o.c[0] + c * u - s * w, o.c[1] + s * u + c * w, z]));
        }
    }
    let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
    for p in &v {
        for k in 0..3 {
            (lo[k], hi[k]) = (lo[k].min(p[k]), hi[k].max(p[k]));
        }
    }
    // 가장 먼 점 고르기
    let mut d = vec![f64::MAX; v.len()];
    let mut pts = vec![v[0]];
    while pts.len() < PTS.min(v.len()) {
        let last = *pts.last().unwrap();
        d.iter_mut().zip(&v).for_each(|(d, p)| *d = d.min(norm(sub(*p, last))));
        pts.push(v[(0..v.len()).max_by(|&a, &b| d[a].total_cmp(&d[b])).unwrap()]);
    }
    Thing { id: o.id, p: scale(add(lo, hi), 0.5), rad: 0.5 * (hi[0] - lo[0]).hypot(hi[1] - lo[1]), top: (hi[2] - lo[2]) / 2.0, pts }
}

/// 손목 카메라에서 본 대상
#[derive(Clone, Copy, Debug)]
pub(crate) struct See {
    r: V3,
    pub(crate) u: f64,
    pub(crate) v: f64,
    pub(crate) err: f64,
    pub(crate) dz: f64,
    pub(crate) want: f64,
    pub(crate) vis: f64,
    pub(crate) inside: bool,
    /// 카메라 자리와 보는 쪽
    cam: V3,
    f: V3,
    x: V3,
    y: V3,
}

pub(crate) fn see(robot: &Robot, q: &[f64; 6], t: &Thing, others: &[Thing]) -> See {
    let c = robot.camera(q);
    let (x, y, f) = (kin::col(&c.r, 0), kin::col(&c.r, 1), scale(kin::col(&c.r, 2), -1.0));
    let of = |p: V3| {
        let d = sub(p, c.p);
        [dot(d, x), dot(d, y), dot(d, f)]
    };
    let r = of(t.p);
    let z = r[2].max(0.02);
    let (u, v) = ((r[0] / (z * TAN_V * ASPECT)).clamp(-3.0, 3.0), (r[1] / (z * TAN_V)).clamp(-3.0, 3.0));
    let want = (t.rad / 0.33).clamp(0.17, 0.32);
    // 보이는 점의 비율: 화면 밖이거나 다른 물체의 점이 1.5 cm 안에서 앞을 가리면 안 보임
    // 카메라가 위에 있으면 시선은 물체 점에서 위로만 가므로 그보다 낮은 점(밑에 깔린 종이)은 가리지 못한다
    let cover: Vec<(V3, f64)> = others.iter().flat_map(|o| o.pts.iter().map(|p| (of(*p), p[2]))).filter(|o| o.0[2] >= 0.03).collect();
    let mine: Vec<(V3, f64)> = t.pts.iter().step_by(2).map(|p| (of(*p), p[2])).collect();
    let ok = mine.iter().filter(|(p, h)| {
        let w = p[2];
        if w < 0.03 {
            return false;
        }
        let (a, b) = (p[0] / w, p[1] / w);
        a.abs() <= TAN_V * ASPECT && b.abs() <= TAN_V && !cover.iter().any(|(o, z)| (*z > h + 0.003 || c.p[2] <= *h) && o[2] <= w - 0.01 && (o[0] - a * o[2]).hypot(o[1] - b * o[2]) < 0.015)
    });
    let vis = ok.count() as f64 / mine.len().max(1) as f64;
    See { r, u, v, err: (u * ASPECT).hypot(v), dz: r[2] - want, want, vis, inside: r[2] > 0.05 && u.abs() < 1.0 && v.abs() < 1.0, cam: c.p, f, x, y }
}

/// 관측 50 개(시뮬 `observe_focus` 와 같은 차례)
fn observe(s: &See, q: &[f64; 6], goal: &[f64; 6], qd: &[f64; 6], t: &Thing, others: &[Thing]) -> Vec<f64> {
    let mut o = Vec::with_capacity(50);
    o.extend(q);
    o.extend((0..6).map(|i| (goal[i] - q[i]) * 5.0));
    o.extend(qd.map(|v| v * 0.2));
    o.extend([s.u, s.v, s.dz * 10.0, f64::from(u8::from(s.inside)), s.vis]);
    o.extend(s.r.map(|v| v * 5.0));
    o.extend([s.want * 5.0, t.rad * 10.0, t.top * 10.0, (t.p[0] - 0.2) * 5.0, t.p[1] * 5.0]);
    o.extend(s.f);
    o.push((s.cam[2] - kin::DESK_Z) * 5.0);
    // 대상에서 30 cm 안의 가까운 물체 셋
    let mut near: Vec<(f64, &Thing)> = others.iter().map(|b| (norm(sub(b.p, t.p)), b)).filter(|b| b.0 < 0.3).collect();
    near.sort_by(|a, b| a.0.total_cmp(&b.0));
    for k in 0..3 {
        match near.get(k) {
            Some((_, b)) => {
                let d = sub(b.p, s.cam);
                o.extend([dot(d, s.x) * 5.0, dot(d, s.y) * 5.0, dot(d, s.f) * 5.0, b.rad * 10.0, b.top * 10.0]);
            }
            None => o.extend([0.0; 5]),
        }
    }
    o.iter_mut().for_each(|v| *v = v.clamp(-5.0, 5.0));
    o
}

/// 켠 정책 하나의 판단: 관절값을 받아 다음 목표를 낸다
struct Focus {
    net: Net,
    robot: Robot,
    vol: kin::ArmVolume,
    t: Thing,
    others: Vec<Thing>,
    goal: [f64; 6],
    held: u32,
    /// 처음부터 팔 상자 안에 있던 점(쉬는 자세 둘레의 물체): 부딪침으로 보지 않는다
    skip: Vec<V3>,
}

pub(crate) enum Step {
    /// 다음 목표(모델 rad)
    Go([f64; 6]),
    Done,
    Stop(String),
}

/// 켤 수 있는 기술 하나
pub(crate) trait Policy {
    fn robot(&self) -> &Robot;
    /// 이 자세에서 새로 시작한다
    fn begin(&mut self, q: &[f64; 6]);
    /// hold = 집게가 물체를 쥐고 있다
    fn step(&mut self, q: &[f64; 6], qd: &[f64; 6], hold: bool) -> Step;
    /// 이제부터 칸마다 신경망이 받은 것과 낸 것을 적는다
    fn record(&mut self, _to: std::fs::File) {}
    /// 지금 어디까지 왔나(답에 싣는 값)
    fn view(&self, q: &[f64; 6]) -> Value;
    /// 서보 서버가 쥐었다고 할 때 정말 쥔 것인가: 빈손으로 닫혀도 쥐었다고 한다
    fn holds(&mut self, _q: &[f64; 6], _says: bool) -> bool {
        false
    }
    /// 집게를 움직이고 물체에 닿는가
    fn grips(&self) -> bool {
        false
    }
    /// 쥔 물체를 놓기 정책에 넘기거나(true) 집기로 되돌린다
    fn hand(&mut self, _place: bool) -> Result<(), String> {
        Err("this policy holds nothing".into())
    }
    /// 쥔 채 켜져서 놓고 끝나는가
    fn lets_go(&self) -> bool {
        false
    }
    /// 팔 모델에서 돌려 볼 때: 물체에 막혀 집게가 덜 닫히게 next 를 고치고, 쥐었는지 답한다
    fn squeeze(&mut self, _q: &[f64; 6], _next: &mut [f64; 6]) -> bool {
        false
    }
}

impl Focus {
    fn touching(&self, q: &[f64; 6]) -> Vec<V3> {
        let a = self.vol.at(&self.robot, q);
        std::iter::once(&self.t).chain(&self.others).flat_map(|o| &o.pts).filter(|p| a.contains(**p)).copied().collect()
    }
}

impl Policy for Focus {
    fn robot(&self) -> &Robot {
        &self.robot
    }
    fn begin(&mut self, q: &[f64; 6]) {
        (self.goal, self.held, self.skip) = (*q, 0, self.touching(q));
    }
    fn view(&self, q: &[f64; 6]) -> Value {
        view_json(&see(&self.robot, q, &self.t, &self.others))
    }
    fn step(&mut self, q: &[f64; 6], qd: &[f64; 6], _: bool) -> Step {
        let s = see(&self.robot, q, &self.t, &self.others);
        // 상자로 어림한 팔을 12 mm 줄여 본다: 자세한 검사는 켜기 전에 계획기가 했고, 여기서는 크게 어긋난 것만 잡는다
        if let Some(p) = self.touching(q).into_iter().find(|p| !self.skip.contains(p)) {
            return Step::Stop(format!("the arm came to an object at ({:.0}, {:.0}) mm", p[0] * 1e3, p[1] * 1e3));
        }
        let speed = qd[..5].iter().map(|v| v * v).sum::<f64>().sqrt();
        let ok = s.inside && s.err < SEE_R && s.dz > SEE_DZ.0 && s.dz < SEE_DZ.1 && s.vis > 0.7 && speed < 0.25;
        self.held = if ok { self.held + 1 } else { 0 };
        if self.held >= SEE_N {
            return Step::Done;
        }
        let a = self.net.run(&observe(&s, q, &self.goal, qd, &self.t, &self.others));
        for i in 0..5 {
            let (lo, hi) = self.robot.limits[i];
            self.goal[i] = (self.goal[i] + ACT[i] * a[i].clamp(-1.0, 1.0)).clamp(q[i] - LEAD, q[i] + LEAD).clamp(lo, hi);
        }
        if self.robot.tcp(&self.goal).p[2] < kin::DESK_Z + 0.02 && self.robot.tcp(&self.goal).p[2] < self.robot.tcp(q).p[2] {
            return Step::Stop("the gripper would come within 20 mm of the desk".into());
        }
        Step::Go(self.goal)
    }
}

/// 화면 가운데에서 벗어난 화소(640 × 480)와 거리
pub(crate) fn view_json(s: &See) -> Value {
    json!({"off_px": (s.err * 240.0).round(), "distance_mm": (s.r[2] * 1e3).round(), "want_mm": (s.want * 1e3).round(), "visible": (s.vis * 100.0).round() / 100.0})
}

fn put_status(v: &Value) {
    let p = dir();
    let _ = std::fs::create_dir_all(p);
    // 읽는 쪽이 쓰다 만 파일을 보지 않게
    if std::fs::write(p.join("status.tmp"), v.to_string()).is_ok() {
        let _ = std::fs::rename(p.join("status.tmp"), p.join("status.json"));
    }
}
fn status() -> Value {
    let mut v: Value = std::fs::read_to_string(dir().join("status.json")).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(json!({"on": false}));
    // 1.5 초 넘게 소식이 없으면 돌던 프로그램이 죽은 것
    if v["on"] == true && crate::source::now() - v["at"].as_f64().unwrap_or(0.0) > 1.5 {
        v["on"] = json!(false);
        v["why"] = json!("the program that ran it is gone");
    }
    v
}

/// 마지막으로 든 물체가 아직 손에 있나: 서버가 문 것이 없다고 하거나 집게가 빈손 자리까지 닫혔으면 놓친 것(지도의 쥠과 같은 기준, held.rs)
fn holding(hold: bool, grip: f64, empty: f64) -> bool {
    hold && grip > empty + crate::held::DROP_OVER_EMPTY
}

/// 지금 이 팔의 집게에 물체가 있나
pub(crate) fn in_jaws(arm: &ArmAddr) -> Result<bool, String> {
    let q = ArmAddr::ask(&arm.state, &json!({"cmd": "state"}), 2)?;
    Ok(holding(q["hold"] == true, q["pos"][5].as_f64().ok_or("no gripper reading")?, crate::held::grip_empty_tick()))
}

/// [`status`] 에, 물체를 든 채 끝난 집기면 지금도 들고 있는지("holding")를 더한다. 정책이 끝난 뒤에는 아무도 보고 있지 않다
fn status_now(v: &[String]) -> Result<Value, String> {
    let mut s = status();
    if s["on"] != true && s["policy"] == "pick" && s["hold"] == true {
        s["holding"] = json!(in_jaws(&ArmAddr::from_args(v, REAL_ARM)?)?);
    }
    Ok(s)
}

/// 끝까지 이어진 쥠에서 턱이 물체에 닿아 선 줄. rows = 줄마다 (집게 틱, 쥐었나). 스쳐 물었다 놓은 것이 앞에 있어도 마지막에 문 때, 끝에 쥐고 있지 않으면 None.
/// 쥐었다는 신호는 턱이 서고 두세 줄 뒤에 오고 그사이 손은 1–2 cm 올라간다: 그 자리에서 놓으면 물체가 그 높이에서 떨어진다(실물 2026-12-25: 어깨 13–34 틱)
fn last_catch(rows: &[(f64, bool)]) -> Option<usize> {
    let sign = rows.iter().enumerate().fold(None, |at, (i, r)| if r.1 { at.or(Some(i)) } else { None })?;
    Some((0..sign).rev().take_while(|&i| (rows[i].0 - rows[sign].0).abs() <= 7.0).last().unwrap_or(sign))
}

/// 집기 기록(관절 읽은 값과 집게 상태)에서 내려놓는 길: 끝에서 쥔 순간까지 거꾸로 `STEP` 줄마다, 거기서 벌리고, 어깨를 들어 물러남.
/// 벌릴 때까지는 끝까지 닫으라고 한다: 서보 서버가 그만큼 쥐는 힘을 다 낸다. grip = 지금 집게(쥔 채), 쥔 적이 없으면 None
fn way_back(rows: &[([f64; 6], bool)], grip: f64) -> Option<Vec<Way>> {
    const STEP: usize = 16;
    let caught = last_catch(&rows.iter().map(|r| (r.0[5], r.1)).collect::<Vec<_>>())?;
    let with = |q: [f64; 6], g: f64| [q[0], q[1], q[2], q[3], q[4], g];
    let mut w: Vec<Way> = (caught + 1..rows.len()).rev().skip(STEP - 1).step_by(STEP).map(|i| ("back", with(rows[i].0, kin::GRIP_TICK0))).collect();
    let at = rows[caught].0;
    w.push(("back", with(at, kin::GRIP_TICK0)));
    w.push(("open", with(at, grip + 330.0)));
    let mut up = with(at, grip + 330.0);
    up[1] -= 260.0;
    w.push(("back", up));
    Some(w)
}

/// 마지막 집기가 든 물체를 집은 자리에 내려놓는다. 물체가 있던 자리라 비어 있고, 방금 지나온 길이라 따로 검사하지 않는다
fn back(v: &[String]) -> Result<Value, String> {
    let last = status();
    if last["policy"] != "pick" || last["ok"] != true || last["hold"] != true {
        return Err("the last policy run was not a pick that holds an object".into());
    }
    let arm = ArmAddr::from_args(v, REAL_ARM)?;
    let now = arm.state()?;
    let end: Vec<f64> = last["ticks"].as_array().into_iter().flatten().filter_map(Value::as_f64).collect();
    if end.len() != 6 || (0..6).any(|i| (end[i] - now[i]).abs() > 40.0) {
        return Err("the arm is no longer where the pick ended: use pam-arm rest or pam-arm move".into());
    }
    let path = last["trace"].as_str().ok_or("the pick left no trace")?;
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let rows: Vec<([f64; 6], bool)> = text.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()).filter_map(|r| {
        let q: Vec<f64> = r["read"].as_array()?.iter().filter_map(Value::as_f64).collect();
        Some((q.try_into().ok()?, r["grip"] != "free"))
    }).collect();
    let w = way_back(&rows, now[5]).ok_or("the trace has no grasp")?;
    let id = last["object"].as_str().and_then(|o| o.trim_start_matches('O').split(' ').next()?.parse().ok());
    let at = crate::moveto::send_from(&arm, &now, &w, false, id)?;
    let r = json!({"ok": true, "policy": "back", "object": last["object"], "on": false, "ticks": at, "at": crate::source::now()});
    put_status(&r);
    Ok(r)
}

/// 다시 보고 집을 만한 실패인가: 빈손으로 닫았거나 시간 안에 못 들었거나 든 뒤 놓쳤다
pub(crate) fn missed(r: &Value) -> bool {
    r["ok"] == false && r["moved"] != false && r["why"].as_str().is_some_and(|w| ["closed on nothing", "not reached within", "slipped out"].iter().any(|k| w.contains(k)))
}

/// 빈손으로 닫았거나 시간 안에 못 들었거나 든 뒤 놓친 집기를 다시: 물체를 다시 보고(헛집을 때마다 몇 cm 밀린다) 지도가 새로 준 자리에서 켠다. 앞 시도들은 답의 tries 에
fn again(v: &[String], mut on: impl FnMut(&[String]) -> Result<Value, String>, mut look: impl FnMut(&[String]) -> Result<Value, String>) -> Result<Value, String> {
    let n: usize = v.iter().position(|a| a == "--tries").and_then(|i| v.get(i + 1)).map_or(Ok(3), |s| s.parse()).map_err(|_| "--tries <number>")?;
    let mut past: Vec<Value> = vec![];
    let mut args = v.to_vec();
    loop {
        let mut r = on(&args)?;
        // 놓기까지 갔다가 시간이 다 된 것은 물체를 든 채다: 다시 집으러 가며 벌리면 높은 데서 떨어진다
        let holds = r["pick"].is_object() && r["hold"] == true;
        if !missed(&r) || holds || past.len() + 1 >= n {
            if !past.is_empty() {
                r["tries"] = json!(past);
            }
            return Ok(r);
        }
        // 이름 · 자리로 불렀어도 다음부터는 번호로(밀려난 뒤에도 같은 물체)
        let id = r["object"].as_str().and_then(|o| o.split(' ').next()).unwrap_or_default().to_string();
        let opts = args[3..].iter().skip_while(|a| !a.starts_with("--")).cloned();
        let rest: Vec<String> = opts.collect();
        args = ["rl", "on", &args[2], &id].map(String::from).into_iter().chain(rest.clone()).collect();
        let seen = look(&["look".to_string(), id].into_iter().chain(rest).collect::<Vec<_>>())?;
        past.push(json!({"why": r["why"], "s": r["s"], "trace": r["trace"], "then_at_mm": seen["place_mm"]}));
        if seen["ok"] != true {
            (r["tries"], r["look"]) = (json!(past), seen["why"].clone());
            return Ok(r);
        }
    }
}

pub fn run(v: &[String], robot_xml: &Path) -> i32 {
    // 도움말을 물었으면 어느 명령이든 움직이지 않는다
    let help = v.iter().any(|a| a == "--help" || a == "-h");
    if let Ok(a) = ArmAddr::from_args(v, REAL_ARM) {
        let _ = DIR.set(dir_of(&a));
    }
    let r = match v.get(1).map(String::as_str).filter(|_| !help) {
        Some("on") => empty_jaws(v).and_then(|_| again(v, |v| on(v, robot_xml), |v| crate::look::job(v, robot_xml))),
        Some("off") => Ok(off()),
        Some("back") => back(v),
        Some("status") => status_now(v),
        Some("bench") => crate::rlbench::run(v, robot_xml),
        _ => {
            println!("{HELP}");
            return if help { 0 } else { 2 };
        }
    };
    let r = r.unwrap_or_else(|e| json!({"ok": false, "why": e}));
    println!("{r}");
    i32::from(r["ok"] == false)
}

/// 집기는 집게를 벌리며 시작한다: 든 물체가 있으면 떨어진다. 다시 집을 때(again)는 보지 않는다: 못 든 채 문 것을 놓고 새로 집는다
fn empty_jaws(v: &[String]) -> Result<(), String> {
    let picks = v.get(2).is_some_and(|n| n == "pick" || n == "place") && v.iter().any(|a| a == "--go");
    if picks && in_jaws(&ArmAddr::from_args(v, REAL_ARM)?)? { Err(crate::moveto::HOLDS.into()) } else { Ok(()) }
}

/// 다른 명령의 한 단계로 집을 때(seq.rs) 한 번만 읽어 두는 것
pub(crate) struct Kit {
    net: Vec<u8>,
    robot: Robot,
    vol: kin::ArmVolume,
    /// 켠 정책의 상태를 쓰는 팔
    arm: ArmAddr,
}

/// 켤 준비가 된 집기: 켜기 전까지 갈 길(`before`)과 정책. 정책이 배운 자리 밖이면 정책 대신 까닭
pub(crate) struct Ready {
    pub(crate) p: Result<Box<crate::rlpick::Pick>, String>,
    pub(crate) before: Vec<Way>,
    id: u64,
    label: String,
}

impl Kit {
    pub(crate) fn new(robot: &Robot, robot_xml: &Path, arm: &ArmAddr) -> Result<Kit, String> {
        let _ = DIR.set(dir_of(arm));
        let file = kin::find_data("rl/pick.bin".to_string())?;
        let net = std::fs::read(&file).map_err(|e| format!("{}: {e}", file.display()))?;
        let vol = robot.arm_volume(&robot_xml.parent().unwrap_or(Path::new(".")).join("assets"), -0.012, &["base"])?;
        Ok(Kit { net, robot: robot.clone(), vol, arm: arm.clone() })
    }
    /// 관절 start(틱)에서 물체 o 를 집으러 가는 길을 찾는다
    pub(crate) fn ready(&self, objs: &[Obj], check: &mut Check, o: &Obj, start: &[f64; 6]) -> Result<Ready, String> {
        check.touch = check.find(o.id);
        let tries = to_home(check, &self.robot, start);
        let p = crate::rlpick::Pick::new(&self.net, self.robot.clone(), self.vol.clone(), objs, o.id).map(Box::new);
        // 정책으로 될지는 여기서 보지 않는다: 고르는 물리([`crate::choose`])가 옆 물체까지 넣고 해 본다.
        // 집기를 시작할 자세 자체가 막히면 옆으로 돌린 자세에서
        let aside = [0.3, -0.3, 0.6, -0.6].map(|pan| ticks(&self.robot, &std::array::from_fn(|i| crate::rlpick::HOME[i] + if i == 0 { pan } else { 0.0 })));
        let aside: Vec<Vec<Way>> = tries.iter().flat_map(|w| aside.map(|q| [&w[..w.len() - 1], &[("home", q)]].concat())).collect();
        let mut why = None;
        let mut free = |w: &&Vec<Way>| {
            let r = check.path(&self.robot, &[&[("start", *start)], &w[..]].concat(), json!({"ok": true}));
            let ok = r["ok"] == true || brushes(&r);
            if !ok && why.is_none() {
                why = r["why"].as_str().map(str::to_string);
            }
            ok
        };
        let before = tries.iter().chain(&aside).find(&mut free).cloned();
        let before = before.ok_or_else(|| why.unwrap_or("the pick has no clear way".into()))?;
        Ok(Ready { p, before, id: o.id, label: format!("O{} {}", o.id, o.name) })
    }
    /// 정책을 켜서 집는다. 팔은 `before` 의 끝에 있다. 든 뒤 서기를 기다리지 않는다
    pub(crate) fn fly(&self, r: Ready) -> Value {
        let _ = std::fs::remove_file(dir().join("off"));
        let mut a = r.p.and_then(|mut p| drive(p.as_mut(), &self.arm, SECS, "pick", &r.label, r.id, false)).unwrap_or_else(|e| json!({"ok": false, "why": e}));
        (a["policy"], a["object"], a["on"], a["at"]) = (json!("pick"), json!(r.label), json!(false), json!(crate::source::now()));
        put_status(&a);
        a
    }
}

/// 집기의 답에서, 물체를 문 순간의 관절(틱)
pub(crate) fn bite(r: &Value) -> Option<[f64; 6]> {
    let text = std::fs::read_to_string(r["trace"].as_str()?).ok()?;
    let rows: Vec<Value> = text.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()).filter(|r| r["grip"].is_string()).collect();
    let jaw: Vec<(f64, bool)> = rows.iter().map(|r| (r["read"][5].as_f64().unwrap_or(0.0), r["grip"] != "free")).collect();
    rows[last_catch(&jaw)?]["read"].as_array()?.iter().filter_map(Value::as_f64).collect::<Vec<_>>().try_into().ok()
}

fn off() -> Value {
    if status()["on"] != true {
        return json!({"ok": true, "on": false});
    }
    let _ = std::fs::write(dir().join("off"), "");
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_secs(4) {
        if status()["on"] != true {
            return json!({"ok": true, "on": false});
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    json!({"ok": false, "why": "the policy did not turn off within 4 s"})
}

fn on(v: &[String], robot_xml: &Path) -> Result<Value, String> {
    let name = v.get(2).filter(|x| !x.starts_with("--")).ok_or(HELP)?;
    if !["focus", "pick", "place"].contains(&name.as_str()) {
        return Err(format!("{name}: only focus, pick and place can be switched on (docs/rl.md)"));
    }
    let what: Vec<&str> = v[3..].iter().take_while(|x| !x.starts_with("--")).map(String::as_str).collect();
    let opt = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1));
    let go = v.iter().any(|a| a == "--go");
    let secs = opt("--secs").and_then(|s| s.parse::<f64>().ok()).unwrap_or(SECS).clamp(0.5, 30.0);
    let mem = opt("--mem").map_or_else(|| PathBuf::from("data/memory/desk"), PathBuf::from);
    let arm = ArmAddr::from_args(v, REAL_ARM)?;
    let weights = |name: &str| -> Result<Vec<u8>, String> {
        let file = opt("--weights").filter(|_| name == v[2]).map_or_else(|| kin::find_data(format!("rl/{name}.bin")), |p| Ok(PathBuf::from(p)))?;
        std::fs::read(&file).map_err(|e| format!("{}: {e}", file.display()))
    };
    // 놓기는 집기로 시작한다
    let net = weights(if name == "place" { "pick" } else { name })?;
    let mut robot = kin::load(robot_xml)?;
    robot.limits[4] = kin::ROLL;
    robot.apply_calib(&crate::calib::default_path())?;
    let robot = robot.in_model();
    let vol = robot.arm_volume(&robot_xml.parent().unwrap_or(Path::new(".")).join("assets"), -0.012, &["base"])?;
    let objs = map(&mem)?;
    let o = crate::moveto::find(&objs, &what)?;
    let (id, label) = (o.id, format!("O{} {}", o.id, o.name));
    let onto = match opt("--on") {
        Some(w) if name == "place" => Some(crate::moveto::find(&objs, &[w.as_str()])?),
        None if name == "place" => return Err("place needs --on <the object to put it on>".into()),
        _ => None,
    };
    let start = match arm.state() {
        Ok(s) => s,
        Err(_) if !go => crate::source::REST,
        Err(e) => return Err(e),
    };
    let mut check = Check::new(&robot, robot_xml, &objs)?;
    let tries = if name == "focus" { rises(&mut check, &robot, &start) } else { to_home(&mut check, &robot, &start) };
    let mut picked = None;
    let mut p: Box<dyn Policy> = if name != "focus" {
        check.touch = check.find(id);
        let new = if onto.is_some() { crate::rlpick::Pick::new } else { crate::rlpick::Pick::wide };
        let mut p = new(&net, robot, vol, &objs, id)?;
        if let Some(on) = onto {
            p.then_place(&weights("place")?, &objs, id, on.id)?;
        } else {
            picked = Some(p.clone());
        }
        Box::new(p)
    } else {
        let (mine, others): (Vec<Thing>, Vec<Thing>) = objs.iter().map(thing).partition(|x| x.id == id);
        Box::new(Focus { net: Net::read(&net, &[50, 128, 128, 64, 6])?, robot, vol, t: mine.into_iter().next().ok_or("no such object")?, others, goal: [0.0; 6], held: 0, skip: vec![] })
    };
    let (plan, before) = choose(p.as_mut(), &mut check, tries, &start, secs, |p, check, end, plan| {
        // 놓기까지 미리 돌려 본다. 쥔 뒤의 실제 자세에서 한 번 더 한다
        if let Some(on) = onto {
            let r = place_plan(p, check, *end, secs, id, on.id);
            p.hand(false)?;
            check.touch = check.find(id);
            (plan["ok"], plan["why"], plan["place"]) = (r["ok"].clone(), r["why"].clone(), r);
        }
        Ok(())
    })?;
    let (plan, before) = match picked {
        Some(mut one) => {
            let r = ask_physics(&mut one, &mut check, robot_xml, &objs, id, &start, secs, (plan, before));
            p = Box::new(one);
            r
        }
        None => (plan, before),
    };
    let head = json!({"policy": name, "object": label, "plan": plan});
    if !go || plan["ok"] != true {
        let mut r = head;
        r["ok"] = plan["ok"].clone();
        if plan["ok"] != true {
            r["why"] = plan["why"].clone();
        }
        r["moved"] = json!(false);
        return Ok(r);
    }
    if status()["on"] == true {
        return Err("a policy is already on: pam-arm rl off".into());
    }
    let _ = std::fs::remove_file(dir().join("off"));
    // 미리 돌리기는 적지 않는다
    if let Some(f) = opt("--obs") {
        p.record(std::fs::File::create(&f).map_err(|e| format!("{f}: {e}"))?);
    }
    let mut r = (|| {
        if !before.is_empty() {
            put_status(&json!({"on": true, "policy": name, "object": label, "at": crate::source::now() + 10.0}));
            crate::moveto::send_from(&arm, &start, &before, false, None)?;
        }
        let mut r = drive(p.as_mut(), &arm, secs, if onto.is_some() { "pick" } else { name }, &label, id, true)?;
        let Some(on) = onto.filter(|_| r["ok"] == true) else { return Ok(r) };
        // 든 채 서 있다: 실제 손 안의 자세와 팔 자세에서 놓기를 다시 돌려 보고, 막히면 온 길로 되돌려 놓는다
        let plan = place_plan(p.as_mut(), &mut check, arm.state()?, secs, id, on.id);
        if plan["ok"] != true {
            (r["policy"], r["object"], r["on"]) = (json!("pick"), json!(label), json!(false));
            put_status(&r);
            let b = back(v).unwrap_or_else(|e| json!({"ok": false, "why": e}));
            return Ok(json!({"ok": false, "why": plan["why"], "pick": r, "plan": plan, "put_back": b}));
        }
        let mut done = drive(p.as_mut(), &arm, secs, name, &label, id, true)?;
        (done["pick"], done["placed_on"]) = (r, json!(format!("O{} {}", on.id, on.name)));
        Ok(done)
    })()
    .unwrap_or_else(|e: String| json!({"ok": false, "why": e}));
    r["policy"] = json!(name);
    r["object"] = json!(label);
    r["on"] = json!(false);
    r["at"] = json!(crate::source::now());
    put_status(&r);
    Ok(r)
}

/// 정책을 켤 만한 높이까지 드는 길 후보. 쉬는 자세나 낮은 자세면 먼저 든다. 막히면 더 높은 자세를 거친다
fn rises(check: &mut Check, robot: &Robot, start: &[f64; 6]) -> Vec<Vec<Way>> {
    let mut tries = climbs_clear(check, robot, start);
    if robot.tcp(&model_q(robot, start)).p[2] > kin::DESK_Z + LIFT / 1e3 {
        tries.insert(0, vec![]);
    }
    tries
}

/// [`rises`] 뒤에 집기 학습이 시작한 자세로
pub(crate) fn to_home(check: &mut Check, robot: &Robot, start: &[f64; 6]) -> Vec<Vec<Way>> {
    let home = ("home", ticks(robot, &crate::rlpick::HOME));
    rises(check, robot, start).into_iter().map(|w| w.into_iter().chain([home]).collect()).collect()
}

/// 길 후보마다 끝에서 정책을 미리 돌려 보고 길 전체를 검사해 처음 되는 것. 답: 검사의 답과 고른 길.
/// also = 되는 길을 찾은 뒤 더 볼 것(미리 돌린 끝 자세와 검사의 답을 받아 답을 고친다)
pub(crate) fn choose(p: &mut dyn Policy, check: &mut Check, tries: Vec<Vec<Way>>, start: &[f64; 6], secs: f64, mut also: impl FnMut(&mut dyn Policy, &mut Check, &[f64; 6], &mut Value) -> Result<(), String>) -> Result<(Value, Vec<Way>), String> {
    let (mut plan, mut before) = (Value::Null, vec![]);
    // 같은 자세에서는 한 번만 돌려 본다
    let mut done: Option<([f64; 6], (Value, Vec<[f64; 6]>))> = None;
    for w in tries {
        let at = w.last().map_or(*start, |x| x.1);
        let (r, path) = match &done {
            Some((q, x)) if *q == at => x.clone(),
            _ => {
                let q = model_q(p.robot(), &at);
                let x = rehearse(p, q, secs);
                done = Some((at, x.clone()));
                x
            }
        };
        let mut full: Vec<Way> = vec![("start", *start)];
        full.extend(&w);
        full.extend(path.iter().step_by(4).chain(path.last()).map(|q| (POLICY, *q)));
        // 집을 수 있는지는 해 봐야 안다: 미리 돌리기에는 물리가 없어(물체가 밀리지 않고 쥠은 어림) 거기서 못 쥔 것은 막지 않고, 부딪히는지만 본다
        let sure = r["ok"] == true;
        let r = if sure { check.path(p.robot(), &full, r) } else if p.grips() && r["late"] == true { check.path(p.robot(), &full, json!({"ok": true, "rehearsal": "did not hold it"})) } else { r };
        let r = if brushes(&r) { json!({"ok": true, "touches": r["why"], "rehearsal": r["rehearsal"]}) } else { r };
        // 첫 까닭을 남긴다. 미리 돌려 쥔 시작 자세가 먼저
        if plan.is_null() || r["ok"] == true && (sure || plan["ok"] != true) {
            (plan, before) = (r, w);
        }
        if sure && plan["ok"] == true {
            if let Some(end) = path.last() {
                also(p, check, end, &mut plan)?;
                done = None;
            }
            if plan["ok"] == true {
                break;
            }
        }
    }
    Ok((plan, before))
}

/// 정책이 움직이는 동안 닿는다고 막힌 집기는 물리에서 해 보고 정한다. 지도의 물체는 실제보다 크고 서로 겹치며 미리 돌리기에는 막는 힘이 없어,
/// 닿는다고 나와도 아무것도 밀지 않고 드는 것이 있다. 잰 범위 밖의 물체(`Pick::far`)도 그렇게 정한다. 네 판 가운데 셋이 그러면 켠다. 켜기 전의 길이 막힌 것은 그대로 거절한다
#[allow(clippy::too_many_arguments)]
pub(crate) fn ask_physics(p: &mut crate::rlpick::Pick, check: &mut Check, robot_xml: &Path, objs: &[Obj], id: u64, start: &[f64; 6], secs: f64, (mut plan, before): (Value, Vec<Way>)) -> (Value, Vec<Way>) {
    if let Some(far) = p.far.clone().filter(|_| plan["ok"] == true) {
        plan = json!({"ok": false, "why": far});
    }
    let why = plan["why"].as_str().unwrap_or("").to_string();
    // 미리 돌리기가 스스로 섰거나("segment" 없음), 막힌 구간이 정책의 것
    if plan["ok"] == true || !(plan["segment"].is_null() || why.contains(&format!(" on {POLICY} ("))) {
        return (plan, before);
    }
    let robot = p.robot().clone();
    let free = to_home(check, &robot, start).into_iter().find(|w| {
        let r = check.path(&robot, &[&[("start", *start)], &w[..]].concat(), json!({"ok": true}));
        r["ok"] == true || brushes(&r)
    });
    let Some(way) = free else { return (plan, before) };
    match crate::trial::tries(p, objs, id, start, &way, robot_xml, secs) {
        Ok(t) if 4 * t.ok >= 3 * t.of => {
            p.pass.extend(t.met);
            (json!({"ok": true, "touches": why, "physics": format!("lifted without moving anything else in {} of {} tries", t.ok, t.of)}), way)
        }
        Ok(t) => {
            plan["physics"] = json!(format!("{} of {} tries worked: {}", t.ok, t.of, t.why.unwrap_or_default()));
            (plan, before)
        }
        Err(e) => {
            plan["physics"] = json!(e);
            (plan, before)
        }
    }
}

/// 쥔 물체를 놓는 정책을 자세 at(틱)에서 미리 돌려 보고 길을 검사한다. 쥔 물체 자체가 둘레에 닿는지는 보지 않는다
fn place_plan(p: &mut dyn Policy, check: &mut Check, at: [f64; 6], secs: f64, held: u64, on: u64) -> Value {
    if let Err(why) = p.hand(true) {
        return json!({"ok": false, "why": why});
    }
    let q0 = model_q(p.robot(), &at);
    let (r, path) = rehearse(p, q0, secs);
    if r["ok"] != true {
        return r;
    }
    (check.touch, check.gone) = (check.find(on), check.find(held));
    let mut full: Vec<Way> = vec![("start", at)];
    full.extend(path.iter().step_by(4).chain(path.last()).map(|q| (POLICY, *q)));
    let r = check.path(p.robot(), &full, r);
    check.gone = None;
    r
}

/// 쉬는 자세(start)에서 드는 길 후보: 바로, 더 높은 자세를 거쳐, 손목을 둔 채 곧게 든 뒤(앞에 물체가 있을 때)
pub(crate) fn climbs(start: &[f64; 6]) -> Vec<Vec<Way>> {
    let to = |w: [f64; 6]| -> Way { ("up", std::array::from_fn(|i| if i == 5 { start[5] } else { w[i] })) };
    let straight: Way = ("up", [start[0], UP[1], UP[2], start[3], start[4], start[5]]);
    // 턱 옆에 물체가 붙어 있으면 그 자리에서 오므리고, 접은 채 위로 든 뒤에 편다
    let shut = |w: [f64; 6]| -> Way { ("up", [w[0], w[1], w[2], w[3], w[4], start[5].min(kin::GRIP_EMPTY_TICK)]) };
    let fold = [start[0], UP[1], start[2] - 40.0, start[3] - 250.0, start[4], 0.0];
    vec![vec![to(UP)], vec![to(UP), to(HOVER)], vec![straight, to(UP)], vec![shut(*start), shut(straight.1), shut(UP)], vec![shut(*start), shut(fold), shut(UP)]]
}

/// 턱 바로 앞에 물체가 있어 [`climbs`] 가 모두 막힐 때: 오므린 손을 옆으로 돌리며 든 뒤에 돌아온다
fn climbs_aside(start: &[f64; 6]) -> Vec<Vec<Way>> {
    let jaw = start[5].min(kin::GRIP_EMPTY_TICK);
    let to = |pan: f64, q: [f64; 3]| -> Way { ("up", [start[0] + pan, q[0], q[1], q[2], start[4], jaw]) };
    [100.0, 200.0, 350.0, 500.0]
        .into_iter()
        .flat_map(|d| [d, -d])
        .flat_map(|d| [[UP[1], UP[2], start[3]], [UP[1], start[2] - 40.0, start[3] - 250.0], [start[1] - 40.0, start[2] - 40.0, start[3]]].map(|q| (d, q)))
        .map(|(d, q)| vec![to(0.0, [start[1], start[2], start[3]]), to(d, q), to(d, [UP[1], UP[2], UP[3]]), ("up", [UP[0], UP[1], UP[2], UP[3], UP[4], jaw])])
        .collect()
}

/// [`climbs`] 를, 쉬는 턱 바로 옆 물체까지 피하는 것부터. 보통 검사는 그 물체를 첫 구간에서 빼는데(지도의 물체는 실제보다 커서 늘 닿는다),
/// 그렇게 통과한 42 판 가운데 11 판이 물리에서 옆 물체를 13–25 mm 밀었다
pub(crate) fn climbs_clear(check: &mut Check, robot: &Robot, start: &[f64; 6]) -> Vec<Vec<Way>> {
    let near = std::mem::replace(&mut check.near, -1);
    let mut look = |w: Vec<Way>| -> (bool, Vec<Way>) {
        let full: Vec<Way> = std::iter::once(("start", *start)).chain(w.iter().copied()).collect();
        (check.path(robot, &full, json!({"ok": true}))["ok"] != true, w)
    };
    let mut all: Vec<(bool, Vec<Way>)> = climbs(start).into_iter().map(&mut look).collect();
    if all.iter().all(|x| x.0) {
        all.extend(climbs_aside(start).into_iter().map(&mut look).find(|x| !x.0));
    }
    check.near = near;
    all.sort_by_key(|x| x.0);
    all.into_iter().map(|x| x.1).collect()
}

/// 드는 길에 턱 패드가 집을 물체를 스칠 뿐이면 막지 않는다: 물리에서 그런 108 판의 75 % 가 그래도 들렸다(`rl bench`, 2026-12-24).
/// 손이나 카메라가 닿는 54 판은 하나만 들렸다
pub(crate) fn brushes(r: &Value) -> bool {
    r["ok"] != true && r["target"] == true && r["why"].as_str().is_some_and(|w| w.starts_with("moving_jaw_pad"))
}

/// 지도의 물체들(면까지)
pub(crate) fn map(mem: &Path) -> Result<Vec<Obj>, String> {
    let mut objs = crate::moveto::live(mem)?;
    if mem.is_file() {
        // 시뮬 장면은 물체의 면을 싣지 않고 온다: 정책은 면을 본다
        for (o, m) in objs.iter_mut().zip(&crate::sim::load_scene(mem)?.objs) {
            o.tris = m.triangles().copied().collect();
        }
    }
    solid::ground(&mut objs);
    Ok(objs)
}

/// 켜기 전 검사: 물체 메시(볼록 조각)와 팔 · 책상의 사이를 길 전체에서 잰다(`pam-arm sweep` 과 같은 계획기)
pub(crate) struct Check {
    pl: pp::Planner,
    near: i32,
    /// 검사 장면의 물체 번호 → 지도 번호
    ids: Vec<u64>,
    /// 장면에 넣을 때의 물체(가운데, 밑면, 방향)와 지금 자세(옮김, 돌림)
    was: Vec<([f64; 2], f64, f64)>,
    pose: Vec<(V3, f64)>,
    /// 깔린 종이([`solid::sheet`]): 손에 들렸을 때만 장면에 있다
    sheet: Vec<bool>,
    /// 정책이 집는 물체(장면 번호): 정책 구간에서는 닿아도 되고 두 턱이 책상을 스쳐도 된다
    touch: Option<i32>,
    /// 이미 쥐고 있어 그 자리에 없는 물체(장면 번호)
    gone: Option<i32>,
    /// 쥐고 옮기는 물체(장면 번호): 벌리는 구간까지 손에 붙어 간다
    carry: Option<i32>,
    /// 쥔 물체를 내려놓을 받침(장면 번호): 내리고 벌리고 물러나는 동안은 닿는다
    under: Option<i32>,
    /// 쥔 것과 한 몸으로 움직이는 물체(장면 번호, 손잡이의 서랍)
    mate: Option<i32>,
}
/// 정책이 움직이는 동안 두 턱 패드가 책상에 들어가도 되는 깊이(m). 팔 모형에는 책상이 막는 힘이 없어 실제보다 깊게 나온다. 실물에서 막히면 정책이 스스로 멈춘다
const POLICY_DESK: f64 = 0.010;
/// 놓일 자리를 볼 때 물체를 이만큼(m) 들어 본다: 지도의 밑면은 몇 mm 낮다
const OVER_DESK: f64 = 0.003;
/// 장면 밖
const AWAY: V3 = [10.0, 0.0, 0.0];
/// 정책이 움직이는 구간의 이름
pub(crate) const POLICY: &str = "policy";
impl Check {
    pub(crate) fn new(robot: &Robot, robot_xml: &Path, objs: &[Obj]) -> Result<Check, String> {
        Check::wide(robot, robot_xml, objs, 1)
    }
    /// 길 여럿을 스레드 threads 개로 한꺼번에 보는 검사([`clear`](Self::clear))
    pub(crate) fn wide(robot: &Robot, robot_xml: &Path, objs: &[Obj], threads: usize) -> Result<Check, String> {
        let model = pp::model_file(robot_xml, Path::new("data/cache"))?;
        let mut pl = pp::Planner::open(&model, threads, kin::DESK_Z)?;
        let (mut ids, mut was, mut sheet) = (vec![], vec![], vec![]);
        for o in objs.iter().filter(|o| !solid::bends(o)) {
            let Some(m) = solid::solid(o, "other") else { continue };
            pl.add(&format!("O{} {}", o.id, o.name), &m.parts, [0.0; 3], 0.0)?;
            ids.push(o.id);
            was.push((o.c, o.bottom, o.yaw));
            sheet.push(solid::sheet(o));
        }
        let mut c = Check { pl, near: -1, sheet, pose: vec![([0.0; 3], 0.0); ids.len()], ids, was, touch: None, gone: None, carry: None, under: None, mate: None };
        c.follow(robot, objs);
        Ok(c)
    }
    /// 같은 물체들이 옮겨 간 자리(objs)로. 아무것도 쥐거나 집지 않은 상태로 되돌린다
    pub(crate) fn follow(&mut self, robot: &Robot, objs: &[Obj]) {
        (self.touch, self.gone, self.carry, self.under, self.mate) = (None, None, None, None, None);
        let tip = robot.tcp(&model_q(robot, &crate::source::REST)).p;
        let mut near = (-1, REST_NEAR);
        for o in objs {
            let Some(k) = self.find(o.id) else { continue };
            let (c, bottom, yaw) = self.was[k as usize];
            let turn = o.yaw - yaw;
            let (sn, cs) = turn.sin_cos();
            let to = [o.c[0] - cs * c[0] + sn * c[1], o.c[1] - sn * c[0] - cs * c[1], o.bottom - bottom];
            self.pose[k as usize] = (to, turn);
            if self.sheet[k as usize] {
                self.pl.set_pose(k, AWAY, 0.0);
                continue;
            }
            self.pl.set_pose(k, to, turn);
            let d = (o.c[0] - tip[0]).hypot(o.c[1] - tip[1]) - o.len.max(o.wid) / 2.0;
            if d < near.1 {
                near = (k, d);
            }
        }
        self.near = near.0;
    }
    fn find(&self, id: u64) -> Option<i32> {
        self.ids.iter().position(|&x| x == id).map(|k| k as i32)
    }
    /// 쥔 물체(번호, 지금 관절, 물 때의 관절; 모델 rad)를 손에 붙인다. None 이면 뗀다
    pub(crate) fn carry(&mut self, h: Option<(u64, [f64; 6], [f64; 6])>, under: Option<u64>, mate: Option<u64>, robot: &Robot) {
        (self.under, self.mate) = (under.and_then(|id| self.find(id)), mate.and_then(|id| self.find(id)));
        self.carry = h.and_then(|(id, now, bite)| {
            let k = self.find(id)?;
            // 물 때의 손 → 지금 손의 변환에서 세로축 돌림과 옮김만(계획기의 물체 자세가 그것만 받는다)
            let (a, b) = (robot.tcp(&bite), robot.tcp(&now));
            let turn = |p: &kin::Pose| { let c = kin::col(&p.r, 1); c[1].atan2(c[0]) };
            let yaw = turn(&b) - turn(&a);
            let (s, c) = yaw.sin_cos();
            // 물 때 물체는 pose 에 있었다
            let (t, own) = self.pose[k as usize];
            let d = sub(t, a.p);
            self.pl.set_pose(k, [b.p[0] + c * d[0] - s * d[1], b.p[1] + s * d[0] + c * d[1], b.p[2] + d[2]], yaw + own);
            Some(k)
        });
    }
    /// [`carry`](Self::carry) 뒤에, 쥔 물체가 손 안에서 지도의 것과 다르게 있음을 알 때: 바닥 가운데가 foot 에, 지도에서 turn 만큼 돌아 있다
    pub(crate) fn hold_at(&mut self, foot: V3, turn: f64) {
        let Some(k) = self.carry else { return };
        let (c, bottom, _) = self.was[k as usize];
        let turn = self.pose[k as usize].1 + turn;
        let (s, co) = turn.sin_cos();
        self.pl.set_pose(k, [foot[0] - co * c[0] + s * c[1], foot[1] - s * c[0] - co * c[1], foot[2] - bottom], turn);
    }
    /// 닿아도 되는 물체들(미는 길에 있는 것)을 장면 밖으로 치운다. 다음 [`follow`](Self::follow) 가 되돌린다
    pub(crate) fn ignore(&mut self, ids: &[u64]) {
        for k in ids.iter().filter_map(|id| self.find(*id)).collect::<Vec<_>>() {
            self.pl.set_pose(k, AWAY, 0.0);
        }
    }
    /// 물체 o(같은 번호의 것이 옮겨 간 뒤)가 거기 있으면 겹치는 다른 물체의 번호. on = 그 밑의 받침
    pub(crate) fn blocked(&mut self, o: &Obj, on: Option<u64>) -> Option<u64> {
        let k = self.find(o.id)?;
        let (c, bottom, yaw) = self.was[k as usize];
        let turn = o.yaw - yaw;
        let (s, co) = turn.sin_cos();
        let at = [o.c[0] - co * c[0] + s * c[1], o.c[1] - s * c[0] - co * c[1], o.bottom - bottom + OVER_DESK];
        // 계획기는 처음 자리에서 겹치던 것을 뺀다: 제자리에서 치워 두고 묻는다
        self.pl.set_pose(k, AWAY, 0.0);
        let on = on.and_then(|id| self.find(id)).map(|u| (u, self.pose[u as usize]));
        if let Some((u, _)) = on {
            self.pl.set_pose(u, AWAY, 0.0);
        }
        let hit = self.pl.place_blocked(k, at, turn);
        if let Some((u, p)) = on {
            self.pl.set_pose(u, p.0, p.1);
        }
        let own = self.pose[k as usize];
        self.pl.set_pose(k, own.0, own.1);
        hit.and_then(|h| self.ids.get(usize::try_from(h).ok()?).copied())
    }
    /// 정책이 집는 물체
    pub(crate) fn target(&mut self, id: u64) {
        self.touch = self.find(id);
    }
    /// 길마다 아무것도 치지 않나
    pub(crate) fn clear(&mut self, robot: &Robot, ways: &[Vec<Way>]) -> Vec<bool> {
        let p: Vec<pp::Path6> = ways.iter().map(|w| self.swept(robot, w)).collect();
        self.pl.sweep(&p).iter().map(|s| s.ok).collect()
    }
    /// 계획기에 넣을 길: 구간마다 닿아도 되는 것
    fn swept(&self, robot: &Robot, w: &[Way]) -> pp::Path6 {
        let (mut p, _) = crate::moveto::sweep_path(robot, w, self.near);
        for (k, to) in w.iter().skip(1).enumerate() {
            // sweep_path 는 옮기기의 번호(0 = 대상, 1 = 놓인 대상)로 뺀다. 여기의 0 · 1 은 다른 물체다
            p.skip[k][0] = -1;
            if let Some(g) = self.gone {
                p.skip[k][1] = g;
            }
            if let Some(c) = self.carry {
                // 손과 쥔(방금 놓은) 물체는 닿아 있다
                p.skip[k][1] = c;
                if !w[1..=k + 1].iter().any(|x| x.0 == "open") {
                    p.carry[k] = c;
                }
                if let (Some(u), "lower" | "open" | "back" | crate::moveto::GLIDE) = (self.under, to.0) {
                    p.skip[k][0] = u;
                }
                if let Some(m) = self.mate {
                    p.skip[k][0] = m;
                }
            }
            if let (POLICY | "close" | "hold", Some(t)) = (to.0, self.touch) {
                (p.skip[k][0], p.pad_desk[k]) = (t, POLICY_DESK);
            }
        }
        p
    }
    pub(crate) fn path(&mut self, robot: &Robot, w: &[Way], mut r: Value) -> Value {
        let p = self.swept(robot, w);
        let s = self.pl.sweep(&[p]).remove(0);
        r["clearance_mm"] = json!((s.min_clearance * 1e4).round() / 10.0);
        r["closest"] = json!(self.pl.name(s.who));
        if !s.ok {
            r["ok"] = json!(false);
            let k = s.segment.max(0) as usize;
            r["segment"] = json!(k);
            r["target"] = json!(self.touch == Some(s.who));
            r["why"] = json!(format!("{} would hit {} on {} ({} of {})", s.arm_part, self.pl.name(s.who), w.get(k + 1).map_or("", |x| x.0), k + 1, w.len() - 1));
        }
        r
    }
}

/// 실물 관절이 명령을 따르는 모습. 단위는 틱 · 초. 계단 · 경사 명령(76 초)과 실물 정책 두 번(치약 · 테이프)의 기록에 맞춤(2026-12-23).
/// 정책 기록과의 차이는 3–30 틱으로, 한 칸에 남은 차이의 일정 몫만큼 간다고 볼 때(7–75 틱)의 절반쯤이다
pub struct Servo {
    /// 목표가 늦게 닿는 칸 수
    pub late: usize,
    /// 따라가는 빠르기(rad/s)
    w: f64,
    /// 이만큼 남으면 더 가지 않는다(서보의 I 이득이 0)
    dead: f64,
    /// 틱이 느는 · 주는 쪽 속도 한계
    fast: (f64, f64),
}
pub const fn servo(late: usize, w: f64, dead: f64, up: f64, down: f64) -> Servo {
    Servo { late, w, dead, fast: (up, down) }
}
const SERVO: [Servo; 6] = [
    servo(5, 51.0, 2.0, 450.0, 674.0),
    servo(4, 53.0, 8.0, 946.0, 532.0),
    servo(3, 60.0, 19.0, 1100.0, 617.0),
    servo(3, 60.0, 0.0, 991.0, 450.0),
    servo(2, 25.0, 0.0, 1062.0, 746.0),
    servo(5, 60.0, 18.0, 906.0, 918.0),
];
impl Servo {
    /// 한 칸(DT) 뒤의 (자리, 속도)
    fn step(&self, x: f64, v: f64, goal: f64) -> (f64, f64) {
        (0..4).fold((x, v), |(x, v), _| self.quarter(x, v, goal))
    }
    /// 5 ms(DT 의 4 분의 1) 뒤의 (자리, 속도)
    pub fn quarter(&self, x: f64, v: f64, goal: f64) -> (f64, f64) {
        const H: f64 = DT / 4.0;
        let e = goal - x;
        let e = e.signum() * (e.abs() - self.dead).max(0.0);
        let v = ((v + H * self.w * self.w * e) / (1.0 + 2.0 * H * self.w)).clamp(-self.fast.1, self.fast.0);
        (x + H * v, v)
    }
}

/// 팔 모델에서만 돌려 본다. 답과 지난 자세(틱)
pub(crate) fn rehearse(p: &mut dyn Policy, q0: [f64; 6], secs: f64) -> (Value, Vec<[f64; 6]>) {
    let (mut q, mut qd, mut hold, mut path) = (q0, [0.0; 6], p.lets_go(), vec![]);
    let mut sent = std::collections::VecDeque::from([ticks(p.robot(), &q0); 6]);
    let mut v = [0.0; 6];
    p.begin(&q0);
    let mut end = json!({"ok": false, "why": format!("not reached within {secs} s"), "late": true});
    for k in 0..(secs / DT) as usize {
        let s = (k as f64 * DT * 100.0).round() / 100.0;
        match p.step(&q, &qd, hold) {
            Step::Go(g) => {
                path.push(ticks(p.robot(), &q));
                sent.push_front(ticks(p.robot(), &g));
                sent.truncate(6);
                // 자리는 반올림하지 않은 틱으로
                let now = kin::ticks_from_model(&crate::source::zero(p.robot()), &q);
                let mut next = now;
                for (i, s) in SERVO.iter().enumerate() {
                    (next[i], v[i]) = s.step(now[i], v[i], sent[s.late][i]);
                }
                let mut next = model_q(p.robot(), &next);
                hold = p.squeeze(&q, &mut next);
                if hold && next[5] == q[5] {
                    v[5] = 0.0;
                }
                qd = std::array::from_fn(|i| (next[i] - q[i]) / DT);
                q = next;
            }
            Step::Done => {
                end = json!({"ok": true, "s": s});
                break;
            }
            Step::Stop(why) => {
                end = json!({"ok": false, "why": why, "s": s});
                break;
            }
        }
    }
    end["view"] = p.view(&q);
    (end, path)
}

/// 동작 포트의 스트림으로 실제 팔을 움직인다. settle 이면 끝에서 팔이 서기를 기다린다
fn drive(p: &mut dyn Policy, arm: &ArmAddr, secs: f64, name: &str, label: &str, id: u64, settle: bool) -> Result<Value, String> {
    let bad = |e: std::io::Error| format!("motion port: {e}");
    let mut w = TcpStream::connect(&arm.motion).map_err(bad)?;
    w.set_nodelay(true).ok();
    w.set_read_timeout(Some(Duration::from_secs(4))).ok();
    let mut r = BufReader::new(w.try_clone().map_err(bad)?);
    let mut ask = |m: Value| -> Result<Value, String> {
        // 한 번에 보냄: 조각내 쓰면 받는 쪽 확인을 40 ms 기다린다
        w.write_all(format!("{m}\n").as_bytes()).map_err(bad)?;
        let mut l = String::new();
        r.read_line(&mut l).map_err(bad)?;
        serde_json::from_str(&l).map_err(|e| e.to_string())
    };
    let a = ask(if p.grips() { json!({"stream": true, "hold_id": id}) } else { json!({"stream": true}) })?;
    if a["stream"] != true {
        return Err(format!("this servo server has no stream request, restart it with the new pam-arm: {a}"));
    }
    // 관절(틱), 관절마다 부하
    let six = |a: &Value, k: &str| -> Option<[f64; 6]> { a[k].as_array()?.iter().filter_map(Value::as_f64).collect::<Vec<_>>().try_into().ok() };
    let read = |a: &Value| -> Result<[f64; 6], String> {
        six(a, "pos").ok_or_else(|| format!("no joint positions in {a}"))
    };
    let ts = read(&a)?;
    let q0 = model_q(p.robot(), &ts);
    p.begin(&q0);
    // 집게를 안 쓰는 정책은 그대로 두되, 든 물체가 있으면 계속 조인다
    let grip = if in_jaws(arm)? { kin::GRIP_TICK0 } else { ts[5] };
    let mut load = [0f64; 6];
    let (mut q_prev, mut t_prev, mut qd) = (q0, Instant::now(), [0.0; 6]);
    let (t0, mut k) = (Instant::now(), 0u32);
    let (mut why, mut done) = (None, false);
    // 서버가 마지막으로 답한 쥠
    let mut says = false;
    while t0.elapsed().as_secs_f64() < secs {
        let now = ask(json!({"read": true}))?;
        // 서버가 스트림을 이미 끝냈으면(끊김 · 충돌 정지) 그 까닭을 답한다
        if now["ok"] == false {
            return Ok(json!({"ok": false, "why": now["why"], "view": p.view(&q_prev), "s": t0.elapsed().as_secs_f64(), "max_load": load}));
        }
        let q = model_q(p.robot(), &read(&now)?);
        if let Some(l) = six(&now, "load") {
            load = std::array::from_fn(|i| load[i].max(l[i]));
        }
        let dt = t_prev.elapsed().as_secs_f64();
        if k > 0 && dt > 0.005 {
            qd = std::array::from_fn(|i| (q[i] - q_prev[i]) / dt);
        }
        (q_prev, t_prev) = (q, Instant::now());
        if k % 10 == 0 {
            put_status(&json!({"on": true, "policy": name, "object": label, "s": t0.elapsed().as_secs_f64(), "at": crate::source::now(), "view": p.view(&q)}));
        }
        if dir().join("off").exists() {
            let _ = std::fs::remove_file(dir().join("off"));
            why = Some("turned off".to_string());
            break;
        }
        says = now["hold"] == true;
        let held = p.holds(&q, says);
        match p.step(&q, &qd, held) {
            Step::Go(g) => {
                let mut g = ticks(p.robot(), &g);
                if !p.grips() {
                    g[5] = grip;
                }
                let a = ask(json!({"goal": g}))?;
                if a["ok"] == false {
                    return Ok(json!({"ok": false, "why": a["why"], "view": p.view(&q), "s": t0.elapsed().as_secs_f64(), "max_load": load}));
                }
            }
            Step::Done => {
                done = true;
                break;
            }
            Step::Stop(w) => {
                why = Some(w);
                break;
            }
        }
        k += 1;
        let next = Duration::from_secs_f64(k as f64 * DT);
        std::thread::sleep(next.saturating_sub(t0.elapsed()));
    }
    let took = t0.elapsed().as_secs_f64();
    let end = ask(json!({"end": true, "settle": settle}))?;
    // 끝난 뒤에 다시 잰 값
    let q = model_q(p.robot(), &read(&end)?);
    let mut out = json!({"s": (took * 100.0).round() / 100.0, "hz": (k as f64 / took).round(), "view": p.view(&q), "ticks": end["pos"], "trace": end["trace"], "max_load": load});
    if p.grips() {
        // 끝난 뒤에도 쥐고 있어야 집은 것
        let hold = p.holds(&q, says);
        if done && !hold && !p.lets_go() {
            (done, why) = (false, Some("the object slipped out after the lift".into()));
        }
        out["hold"] = json!(hold);
    }
    // 끝내는 동안 서버가 알린 것(전원이 꺼졌다 켜짐)
    if end["ok"] == false {
        (done, why) = (false, end["why"].as_str().map(String::from).or(why));
    }
    out["ok"] = json!(done);
    if !done {
        out["why"] = json!(why.unwrap_or(format!("not reached within {secs} s")));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZES: [usize; 5] = [50, 128, 128, 64, 6];

    #[test]
    fn the_way_back_ends_where_the_object_was_caught() {
        let rows: Vec<([f64; 6], bool)> = (0..60).map(|i| ([2000.0, 2000.0 - i as f64, 2000.0, 2000.0, 2000.0, 1369.0 + 30.0 * (17.0 - i as f64).max(0.0)], i >= 20)).collect();
        // 턱은 17 줄에 섰고 쥐었다는 신호는 20 줄에 왔다
        let w = way_back(&rows, 1369.0).unwrap();
        let lift: Vec<f64> = w.iter().map(|x| x.1[1]).collect();
        assert_eq!(lift, [1956.0, 1972.0, 1983.0, 1983.0, 1723.0]);
        assert!(w[..3].iter().all(|x| x.1[5] == kin::GRIP_TICK0) && w[3..].iter().all(|x| x.1[5] == 1699.0) && w[3].0 == "open");
        assert!(way_back(&rows[..20], 1369.0).is_none());
        // 앞에서 한 번 스쳐 물었다 놓은 것은 문 자리가 아니다
        let twice: Vec<_> = rows.iter().enumerate().map(|(i, r)| (r.0, r.1 || i == 5)).collect();
        assert_eq!(way_back(&twice, 1369.0).unwrap()[2].1[1], 1983.0);
        let f = std::env::temp_dir().join(format!("pam_bite_{}.jsonl", std::process::id()));
        std::fs::write(&f, twice.iter().map(|r| json!({"read": r.0, "grip": if r.1 { "hold" } else { "free" }}).to_string() + "\n").collect::<String>()).unwrap();
        assert_eq!(bite(&json!({"trace": f})).unwrap()[1], 1983.0);
        let _ = std::fs::remove_file(f);
    }

    /// 집게에 물체가 있으면 집기를 켜지 않는다. 초점 맞추기와 미리 돌리기는 막지 않는다
    #[test]
    fn a_pick_does_not_start_with_full_jaws() {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let at = l.local_addr().unwrap().to_string();
        std::thread::spawn(move || {
            for mut c in l.incoming().flatten() {
                BufReader::new(c.try_clone().unwrap()).read_line(&mut String::new()).unwrap();
                writeln!(c, "{}", json!({"pos": [2047, 1500, 2300, 2900, 2072, 1600], "load": [0, 0, 0, 0, 0, 0], "hold": true})).unwrap();
            }
        });
        let ask = |s: &str| empty_jaws(&s.split(' ').map(String::from).chain(["--arm".into(), at.clone()]).collect::<Vec<_>>());
        assert!(ask("rl on pick O1 --go").unwrap_err().contains("hold"));
        assert!(ask("rl on place O1 --on O2 --go").is_err() && ask("rl on focus O1 --go").is_ok() && ask("rl on pick O1").is_ok());
    }

    #[test]
    fn each_arm_has_its_own_record() {
        let of = |a: &str| dir_of(&ArmAddr::new(a).unwrap());
        assert_eq!((of(REAL_ARM), of("127.0.0.1:17755")), (PathBuf::from("data/rl"), PathBuf::from("data/rl/17755")));
    }

    /// 실물 틱: 빈손 1341, 든 테이프 벽 1369, 빈손으로 끝까지 닫힌 것 1344
    #[test]
    fn a_dropped_object_is_noticed_after_the_pick() {
        assert_eq!([(true, 1369.0), (true, 1350.0), (true, 1344.0), (false, 1700.0)].map(|(h, g)| holding(h, g, 1341.0)), [true, true, false, false]);
    }

    #[test]
    fn an_empty_grasp_is_tried_again_where_the_object_now_is() {
        let v: Vec<String> = "rl on pick tape --mem m --go".split(' ').map(String::from).collect();
        let empty = || json!({"ok": false, "why": "the jaws closed on nothing: look", "object": "O6 tape"});
        let go = |fails: usize, sees: bool, args: &[String]| {
            let (mut calls, mut looks) = (vec![], 0);
            let r = again(args, |a| { calls.push(a.join(" ")); Ok(if calls.len() <= fails { empty() } else { json!({"ok": true}) }) }, |a| {
                looks += 1;
                assert_eq!(a.join(" "), "look O6 --mem m --go");
                Ok(json!({"ok": sees, "place_mm": [1, 2], "why": "not seen"}))
            }).unwrap();
            (r, calls, looks)
        };
        let (r, calls, looks) = go(1, true, &v);
        assert!(r["ok"] == true && r["tries"].as_array().unwrap().len() == 1 && looks == 1);
        assert_eq!(calls, ["rl on pick tape --mem m --go", "rl on pick O6 --mem m --go"]);
        // 세 번까지, 못 보면 그만, 미리 돌리기에서 끝난 것(움직이지 않음)은 다시 하지 않음
        assert_eq!((go(9, true, &v).1.len(), go(9, false, &v).1.len()), (3, 1));
        let mut n = 0;
        again(&v, |_| { n += 1; Ok(json!({"ok": false, "moved": false, "why": "the jaws closed on nothing"})) }, |_| unreachable!()).unwrap();
        assert_eq!(n, 1);
    }

    /// 정책이 다 됐다고 한 뒤 서버가 끝내다가 알린 실패(전원이 꺼졌다 켜짐)는 됨이 아니다
    #[test]
    fn a_power_dip_at_the_end_is_not_a_success() {
        struct Now(Robot);
        impl Policy for Now {
            fn robot(&self) -> &Robot {
                &self.0
            }
            fn begin(&mut self, _: &[f64; 6]) {}
            fn step(&mut self, _: &[f64; 6], _: &[f64; 6], _: bool) -> Step {
                Step::Done
            }
            fn view(&self, _: &[f64; 6]) -> Value {
                Value::Null
            }
        }
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let at = l.local_addr().unwrap().to_string();
        std::thread::spawn(move || {
            for mut c in l.incoming().flatten() {
                std::thread::spawn(move || {
                    for line in BufReader::new(c.try_clone().unwrap()).lines().map_while(Result::ok) {
                        let end = line.contains("\"end\"");
                        let a = json!({"ok": !end, "why": "the servos did not answer for 1.6 s", "stream": true, "pos": [2047, 1500, 2300, 2900, 2072, 1600], "load": [0, 0, 0, 0, 0, 0], "hold": false});
                        writeln!(c, "{a}").unwrap();
                    }
                });
            }
        });
        let arm = ArmAddr { state: at.clone(), camera: at.clone(), motion: at };
        let r = drive(&mut Now(kin::load(&kin::robot_xml()).unwrap()), &arm, 1.0, "test", "O1", 1, true).unwrap();
        assert!(r["ok"] == false && r["why"].as_str().unwrap().contains("did not answer"), "{r}");
    }

    /// 놓기 정책이 시간 안에 놓지 못하면 물체는 아직 손에 있다: 다시 집으러 가며 떨어뜨리지 않는다. 놓았거나 놓친 뒤면 다시 집는다
    #[test]
    fn a_place_out_of_time_does_not_drop_what_it_holds() {
        let v: Vec<String> = "rl on place O1 --on O2 --go".split(' ').map(String::from).collect();
        for (hold, calls) in [(true, 1), (false, 3)] {
            let mut n = 0;
            let r = again(&v, |_| { n += 1; Ok(json!({"ok": false, "why": "not reached within 6 s", "object": "O1 box", "hold": hold, "pick": {"ok": true}})) }, |_| Ok(json!({"ok": true}))).unwrap();
            assert_eq!((r["ok"] == false, n), (true, calls));
        }
    }

    /// 60 틱 계단에 실물처럼 답한다(2026-12-23 에 잰 관절마다의 끝 자리): 60 ms 까지 멈춰 있고, 280 ms 뒤 끝 자리 둘레
    #[test]
    fn servo_model_answers_like_the_real_arm() {
        for (i, (s, end)) in SERVO.iter().zip([53.0, 55.0, 45.0, 53.0, 56.0, 48.0]).enumerate() {
            let (mut x, mut v, mut path) = (0.0, 0.0, vec![]);
            for k in 0..20 {
                path.push(x);
                (x, v) = s.step(x, v, if k < s.late { 0.0 } else { 60.0 });
            }
            assert!(path[2] < 3.0 && (path[14] - end).abs() < 8.0, "관절 {i}: {path:?}");
        }
    }

    /// 밑에 깔린 종이는 펜을 가리지 않고, 앞에 선 상자는 가린다(실물 O15 펜이 보임 0.56 으로 거절되던 것)
    #[test]
    fn paper_underneath_does_not_hide_the_pen() {
        let robot = kin::load(&kin::robot_xml()).unwrap();
        let bx = |id, c, len, wid, lo: f64, hi: f64| thing(&Obj { id, c, len, wid, bottom: kin::DESK_Z + lo, top: kin::DESK_Z + hi, ..Default::default() });
        let q = [0.0, -0.9, 0.6, 1.3, 0.0, 0.6];
        let c = robot.camera(&q);
        let f = scale(kin::col(&c.r, 2), -1.0);
        let k = (kin::DESK_Z + 0.02 - c.p[2]) / f[2];
        let at = [c.p[0] + f[0] * k, c.p[1] + f[1] * k];
        let mut pen = bx(1, at, 0.12, 0.01, 0.012, 0.022);
        pen.pts = (0..32).map(|i| [at[0] - 0.05 + 0.1 * i as f64 / 31.0, at[1], kin::DESK_Z + 0.018]).collect();
        let mut paper = bx(2, at, 0.2, 0.2, 0.0, 0.012);
        paper.pts = (0..400).map(|i| [at[0] - 0.1 + 0.01 * (i % 20) as f64, at[1] - 0.1 + 0.01 * (i / 20) as f64, kin::DESK_Z + 0.012]).collect();
        assert!(see(&robot, &q, &pen, std::slice::from_ref(&paper)).vis > 0.95);
        paper.pts.iter_mut().for_each(|p| *p = add(scale(*p, 0.5), scale(c.p, 0.5)));
        assert!(see(&robot, &q, &pen, &[paper]).vis < 0.2);
    }

    /// 저장소의 focus 가중치가 읽히고, 관측 수가 입력 수와 같고, 답이 유한하다. 잘린 파일은 거절한다
    #[test]
    fn focus_weights_fit_the_observation() {
        let b = std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("../rl/focus.bin")).unwrap();
        let net = Net::read(&b, &SIZES).unwrap();
        assert!(Net::read(&b[..b.len() - 4], &SIZES).is_err() && Net::read(b"x", &SIZES).is_err());
        let t = thing(&Obj { c: [0.25, 0.05], len: 0.08, wid: 0.05, top: kin::DESK_Z + 0.06, bottom: kin::DESK_Z, ..Default::default() });
        assert!((t.rad - 0.0472).abs() < 1e-3 && (t.top - 0.03).abs() < 1e-9 && t.pts.len() == 8);
        let robot = kin::load(&kin::robot_xml()).unwrap();
        let q = [0.0, -0.9, 0.6, 1.3, 0.0, 0.6];
        let s = see(&robot, &q, &t, &[]);
        let o = observe(&s, &q, &q, &[0.0; 6], &t, &[]);
        let a = net.run(&o);
        assert!(o.len() == SIZES[0] && a.len() == 6 && a.iter().all(|x| x.is_finite()));
    }
}
