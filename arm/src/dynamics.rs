//! 서보 동역학 모델(STS3215 6 개): 식은 이 파일, 값은 arm/calib/so101_dyn.json 하나. 쌍둥이 · rl bench · plan pick · drive · sysid 가 모두 이것으로 돌고,
//! 다른 PC 의 시뮬과 식도 값도 같다.
//!
//! - 식(관절마다, 물리 한 단계 2 ms 마다, [`ServoSim`]):
//!   명령이 latency_s 뒤에 닿는다. 서보는 자리 r 을 가속 a · 최고 속도 [`V_MAX`] 의 사다리꼴로 목표까지 옮기며 그것을 좇는다. a = acc × 가속 레지스터 / 50.
//!   토크 = kp · clip(r + [`LEAD`]·ṙ − q, ±[`CLIP`]) − damping·q̇ (q = 엔코더 = 출력축). 집게는 [`GRIP_LIMIT`] 로 자른다.
//!   정지 마찰 = frictionloss + friction_load·|팔의 무게가 이 관절을 돌리는 토크|, 회전자 관성 armature.
//!   creep(멈춤 흐름) = 정지 마찰 구속의 무름 (1 − d)/d, d = MJCF solimpfriction: 짐을 진 채 멈춘 관절이 미끄러지는 빠르기가 이에 비례.
//! - kp · damping · frictionloss · armature · creep · 힘 한계는 로봇 MJCF 글에 써 넣고(구동기 · 관절), 나머지는 ServoSim 이 단계마다 ctrl 과 관절 정지 마찰로 낸다.
//! - 파일에 없는 값은 로봇 MJCF 의 값, 지연 0. acc 가 0 이면 r = 목표.
//! - 토크 상한 몫 frac(집게가 쥘 때 70 %): P 출력을 frac·힘 한계로 자른다. 토크 끔: P 출력 0. 실물 서보 서버와 같은 몫을 쌍둥이 팔(`twin.rs`)이 [`ServoSim::torque`] 로 건다.
use crate::phys::{ArmIdx, Kind, STEP_S, World};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};

/// 틱 → 각(rad)
const TICK: f64 = std::f64::consts::TAU / 4096.0;
/// 서보가 자리를 옮기는 최고 속도(rad/s): 3000 틱/s
const V_MAX: f64 = 3000.0 * TICK;
/// 옮기는 속도만큼 앞서 거는 시간(s)
const LEAD: f64 = 0.012;
/// 출력이 다 차는 오차(rad): 123 틱
const CLIP: f64 = 123.0 * TICK;
/// 집게의 힘 한계(N·m)
const GRIP_LIMIT: f64 = 3.35;
/// 지금 실물 팔의 가속 레지스터(41). 2026-12-25 04:28 앞의 실물은 [`REG_LIMITED`] 로 움직였다(85 는 41 을 한 번 써야 먹는다)
pub const REG: f64 = 254.0;
pub const REG_LIMITED: f64 = 50.0;

/// 관절 하나의 서보 매개변수
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct JointDyn {
    pub kp: f64,
    pub damping: f64,
    pub frictionloss: f64,
    pub armature: f64,
    pub latency_s: f64,
    /// 가속 레지스터가 50 일 때(틱/s²)
    pub acc: f64,
    pub creep: f64,
    pub friction_load: f64,
}

/// 책상에 닿은 손이 밀릴 때 읽는 각이 링크보다 앞서는 무름(N·m/rad): 어깨 들기 · 손목 굽힘만, 나머지는 단단함.
/// 실물은 손끝이 책상에 닿은 뒤에도 관절이 짐 없이 10 mm 넘게 더 간다(`pam-arm touch` 기록 11 개). 어깨 · 받침 가운데 무엇이 무른지는 모른다(docs/sysid.md)
pub const TOUCH_K: [f64; 6] = [f64::INFINITY, 8.0, f64::INFINITY, 4.0, f64::INFINITY, f64::INFINITY];

/// 매개변수 이름(파일 · 보고 순서)
pub const KEYS: [&str; 8] = ["kp", "damping", "frictionloss", "armature", "latency_s", "acc", "creep", "friction_load"];

/// MuJoCo 정지 마찰 구속의 기본 임피던스 d(solimpfriction 의 dmin): creep = (1 − d)/d
const D_DEFAULT: f64 = 0.9;

impl JointDyn {
    /// 정지 마찰(N·m): weight = 팔의 무게가 이 관절을 돌리는 토크
    pub fn friction(&self, weight: f64) -> f64 {
        self.frictionloss + self.friction_load * weight.abs()
    }
    pub fn get(&self, k: usize) -> f64 {
        [self.kp, self.damping, self.frictionloss, self.armature, self.latency_s, self.acc, self.creep, self.friction_load][k]
    }
    pub fn set(&mut self, k: usize, v: f64) {
        *[&mut self.kp, &mut self.damping, &mut self.frictionloss, &mut self.armature, &mut self.latency_s, &mut self.acc, &mut self.creep, &mut self.friction_load][k] = v;
    }
    fn to_json(self) -> Value {
        Value::Object(KEYS.iter().enumerate().map(|(k, n)| (n.to_string(), json!(self.get(k)))).collect())
    }
}

/// 팔 6 관절(kin::JOINTS 순)의 서보 매개변수와 서보 힘 한계(N·m, 파일에 쓰지 않는다: [`Dyn::limits`])
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dyn {
    pub j: [JointDyn; 6],
    pub limit: [f64; 6],
}

/// 기본 파일: 저장소 arm/calib/so101_dyn.json(빌드한 저장소 자리에서 그때그때 읽음)
pub fn default_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("calib").join("so101_dyn.json")
}

// ------------------------------------------------------------------ MJCF 글 다루기(속성 읽기 · 쓰기)

/// MJCF 글에서 `<tag ... name="name" ...>` 요소의 (여는 '<' 자리, 닫는 '>' 자리)
fn elem(t: &str, tag: &str, name: &str) -> Option<(usize, usize)> {
    let open = format!("<{tag} ");
    let key = format!(" name=\"{name}\"");
    let mut from = 0;
    while let Some(i) = t[from..].find(&open) {
        let a = from + i;
        let b = a + t[a..].find('>')?;
        if t[a..b].contains(&key) {
            return Some((a, b));
        }
        from = b;
    }
    None
}

/// 요소 글 안 attr 의 값(따옴표 안 글)
fn attr_in<'a>(el: &'a str, attr: &str) -> Option<&'a str> {
    let key = format!(" {attr}=\"");
    let a = el.find(&key)? + key.len();
    Some(&el[a..a + el[a..].find('"')?])
}

/// 서보 class(sts3215) 기본값 안 `<tag ...>` 의 attr
pub fn class_attr<'a>(t: &'a str, tag: &str, attr: &str) -> Option<&'a str> {
    let i = t.find("<default class=\"sts3215\"")?;
    let end = i + t[i..].find("</default>")?;
    let open = format!("<{tag} ");
    let a = i + t[i..end].find(&open)?;
    let b = a + t[a..].find('>')?;
    attr_in(&t[a..b], attr)
}

/// 관절 이름 name 인 `<tag>` 요소의 attr, 없으면 서보 class 값
pub fn mjcf_attr<'a>(t: &'a str, tag: &str, name: &str, attr: &str) -> Option<&'a str> {
    elem(t, tag, name).and_then(|(a, b)| attr_in(&t[a..b], attr)).or_else(|| class_attr(t, tag, attr))
}

/// 첫 수
pub fn mjcf_num(t: &str, tag: &str, name: &str, attr: &str) -> Option<f64> {
    mjcf_attr(t, tag, name, attr)?.split_whitespace().next()?.parse().ok()
}

/// name 인 `<tag>` 요소의 attr 을 v 로(없으면 넣는다)
fn set_attr(t: &mut String, tag: &str, name: &str, attr: &str, v: &str) -> Result<(), String> {
    let (a, b) = elem(t, tag, name).ok_or(format!("로봇 MJCF 에 <{tag} name=\"{name}\"> 없음"))?;
    let key = format!(" {attr}=\"");
    match t[a..b].find(&key) {
        Some(i) => {
            let s = a + i + key.len();
            let e = s + t[s..].find('"').ok_or("속성 끝")?;
            t.replace_range(s..e, v);
        }
        None => t.insert_str(a + 1 + tag.len(), &format!(" {attr}=\"{v}\"")),
    }
    Ok(())
}

impl Dyn {
    /// 로봇 MJCF 글의 값(구동기 kp · 힘 한계, 관절 damping · frictionloss · armature), 지연 0, 목표에 바로
    pub fn from_mjcf(t: &str) -> Dyn {
        Dyn {
            limit: crate::phys::servo_limits(t),
            j: std::array::from_fn(|k| {
                let n = kin::JOINTS[k];
                JointDyn {
                    kp: mjcf_num(t, "position", n, "kp").unwrap_or(998.22),
                    damping: mjcf_num(t, "joint", n, "damping").unwrap_or(0.0),
                    frictionloss: mjcf_num(t, "joint", n, "frictionloss").unwrap_or(0.0),
                    armature: mjcf_num(t, "joint", n, "armature").unwrap_or(0.0),
                    latency_s: 0.0,
                    acc: 0.0,
                    creep: (1.0 - mjcf_num(t, "joint", n, "solimpfriction").unwrap_or(D_DEFAULT)) / mjcf_num(t, "joint", n, "solimpfriction").unwrap_or(D_DEFAULT),
                    friction_load: 0.0,
                }
            }),
        }
    }

    /// 파일의 관절 값으로 덮어쓴다(`{"joints": {"<관절>": {"kp": …, …}}}`, 빠진 값은 그대로)
    pub fn apply_file(&mut self, path: &Path) -> Result<(), String> {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?).map_err(|e| format!("{}: {e}", path.display()))?;
        for (k, n) in kin::JOINTS.iter().enumerate() {
            for (p, key) in KEYS.iter().enumerate() {
                if let Some(x) = v["joints"][n][key].as_f64() {
                    self.j[k].set(p, x);
                }
            }
        }
        self.limits();
        Ok(())
    }

    /// 이 식의 힘 한계: 팔은 [`CLIP`] 에서 내는 힘, 집게는 [`GRIP_LIMIT`]
    pub fn limits(&mut self) {
        self.limit = std::array::from_fn(|k| if k < 5 { self.j[k].kp * CLIP } else { GRIP_LIMIT });
    }

    /// 지금 쓰는 값: 로봇 MJCF 위에 arm/calib/so101_dyn.json(있으면)
    pub fn current(t: &str) -> Result<Dyn, String> {
        let mut d = Dyn::from_mjcf(t);
        let p = default_path();
        if p.exists() {
            d.apply_file(&p)?;
        }
        Ok(d)
    }

    /// 로봇 MJCF 글에 써 넣은 글
    pub fn apply(&self, t: &str) -> Result<String, String> {
        let base = Dyn::from_mjcf(t);
        let mut x = t.to_string();
        for (k, n) in kin::JOINTS.iter().enumerate() {
            let j = &self.j[k];
            set_attr(&mut x, "position", n, "kp", &j.kp.to_string())?;
            set_attr(&mut x, "position", n, "kv", "0")?;
            set_attr(&mut x, "position", n, "forcerange", &format!("-{0} {0}", self.limit[k]))?;
            set_attr(&mut x, "joint", n, "damping", &j.damping.to_string())?;
            set_attr(&mut x, "joint", n, "frictionloss", &j.frictionloss.to_string())?;
            set_attr(&mut x, "joint", n, "armature", &j.armature.to_string())?;
            // 정지 마찰 구속(위치 0)의 임피던스는 dmin: dmin = dmax = d 로 두 값을 같게(MJCF 값 그대로면 쓰지 않는다)
            if j.creep != base.j[k].creep {
                let d = 1.0 / (1.0 + j.creep);
                set_attr(&mut x, "joint", n, "solimpfriction", &format!("{d} {d} 0.001 0.5 2"))?;
            }
        }
        Ok(x)
    }

    /// path 에 쓴다: 관절마다 값과 덧붙임(맞춘 결과 보고). 지금 파일의 나머지(속도 계획)는 그대로
    pub fn save(&self, path: &Path, extra: Value) -> Result<(), String> {
        update(path, |k| self.j[k].to_json(), extra)
    }

    /// 파일 글: 관절마다 값 + 덧붙임(맞춘 결과 보고)
    pub fn to_json(&self, extra: Value) -> Value {
        let joints: serde_json::Map<String, Value> = kin::JOINTS.iter().enumerate().map(|(k, n)| (n.to_string(), self.j[k].to_json())).collect();
        let mut v = json!({"joints": joints});
        if let Value::Object(m) = extra {
            for (k, x) in m {
                v[k] = x;
            }
        }
        v
    }

    /// 지연 · 가속 · 짐 몫 마찰이 모두 0 이면 서보는 ctrl = 목표 그대로
    fn ideal(&self) -> bool {
        self.j.iter().all(|j| j.latency_s == 0.0 && j.acc == 0.0 && j.friction_load == 0.0)
    }
}

/// 지금 파일(default_path)의 글에서 관절마다 joint(k) 의 칸과 맨 위의 extra 칸만 바꿔 path 에 쓴다
pub fn update(path: &Path, joint: impl Fn(usize) -> Value, extra: Value) -> Result<(), String> {
    fn put(to: &mut Value, v: Value) {
        for (k, x) in v.as_object().into_iter().flatten() {
            to[k] = x.clone();
        }
    }
    let mut all: Value = std::fs::read_to_string(default_path()).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_else(|| json!({}));
    kin::JOINTS.iter().enumerate().for_each(|(k, n)| put(&mut all["joints"][n], joint(k)));
    put(&mut all, extra);
    if let Some(d) = path.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    std::fs::write(path, serde_json::to_string_pretty(&all).map_err(|e| e.to_string())? + "\n").map_err(|e| format!("{}: {e}", path.display()))
}

// ------------------------------------------------------------------ 물리 한 단계마다 서보 법칙

/// 서보 상태: 보낸 명령(시각, 목표), 서보가 옮기는 자리, 시각. 같은 상태 + 같은 명령 → 같은 결과
#[derive(Clone, Debug)]
pub struct ServoSim {
    d: Dyn,
    ideal: bool,
    /// 보낸 명령(보낸 시각 s, 관절 6 목표 rad), 시각 순. 맨 앞은 모든 관절에 이미 닿은 마지막 명령
    sent: VecDeque<(f64, [f64; 6])>,
    /// 서보가 옮기는 자리 r 과 그 속도(rad, rad/s)
    at: [(f64, f64); 6],
    /// 가속 레지스터 / 50
    pace: f64,
    /// 출력이 다 차는 것의 몇 배로 미나(0–1): 부하 레지스터가 읽는 값
    pub load: [f64; 6],
    t: f64,
    /// 토크 켬, 관절마다 토크 상한 몫(0–1)
    on: bool,
    frac: [f64; 6],
    /// 물리 모델에 써 넣은 kp 에 대한 이 서보 kp 의 배(위치 구동기 ctrl 의 오차에 곱한다; 섭동 세계만 1 아님)
    gain: [f64; 6],
    /// 관절 영점 어긋남(rad): 서보는 명령 + 이것을 향한다(실물 관절 = 명령 + 이것; 섭동 세계만 0 아님)
    off: [f64; 6],
    /// 정지 마찰이 물리 모델 값과 달라 단계마다 넣어야 하나
    set_fl: bool,
    /// 책상에 닿은 동안의 무름([`ServoSim::as_real`]): 책상 geom 과 손의 geom 들
    soft: Option<(usize, Vec<usize>)>,
    touch: bool,
    /// 서보가 읽는 각 − 링크 각(rad): 책상에 닿은 동안만 0 이 아님
    pub bend: [f64; 6],
}

impl ServoSim {
    /// 목표 g0 에 멈춰 있는 서보
    pub fn new(d: &Dyn, g0: &[f64; 6]) -> ServoSim {
        let mut sent = VecDeque::new();
        sent.push_back((f64::NEG_INFINITY, *g0));
        ServoSim { d: *d, ideal: d.ideal(), sent, at: g0.map(|g| (g, 0.0)), pace: REG / REG_LIMITED, load: [0.0; 6], t: 0.0, on: true, frac: [1.0; 6], gain: [1.0; 6], off: [0.0; 6], set_fl: false, soft: None, touch: false, bend: [0.0; 6] }
    }

    /// 물리 모델(구동기 kp · 관절 정지 마찰)에 써 넣은 값이 compiled 이고 이 서보의 값(new 의 d)은 그와 다른 세계: 관절 영점 off 와 함께.
    /// 섭동 세계가 모델을 다시 짓지 않고 서보 값만 바꾸는 길(kp 는 ctrl 의 오차 배로, 정지 마찰은 단계마다 dof_frictionloss 로)
    pub fn on_model(mut self, compiled: &Dyn, off: [f64; 6]) -> ServoSim {
        self.gain = std::array::from_fn(|k| self.d.j[k].kp / compiled.j[k].kp);
        self.set_fl = (0..6).any(|k| self.d.j[k].frictionloss != compiled.j[k].frictionloss);
        self.off = off;
        (0..6).for_each(|k| self.at[k].0 += off[k]);
        self.ideal = self.ideal && self.gain == [1.0; 6] && off == [0.0; 6] && !self.set_fl;
        self
    }

    /// 가속 레지스터의 값(지금 팔은 [`REG`])
    pub fn register(&mut self, v: f64) {
        self.pace = v / REG_LIMITED;
    }

    /// 실물처럼(쌍둥이 · sysid): 손이 책상에 닿은 동안 어깨와 손목이 [`TOUCH_K`] 만큼 무르게: 서보가 읽는 각 = 링크 각 + 서보 토크 / k. 접촉은 단단한 채다
    pub fn as_real(&mut self, w: &World) {
        let (Some(desk), gb) = (w.id(Kind::Geom, "desk"), w.geom_bodies()) else { return };
        let hand: Vec<usize> = ["gripper", "moving_jaw_so101_v1"].iter().filter_map(|n| w.id(Kind::Body, n)).collect();
        self.soft = Some((desk, (0..gb.len()).filter(|&g| hand.contains(&gb[g])).collect()));
        self.ideal = false;
    }
    pub fn is_real(&self) -> bool {
        self.soft.is_some()
    }

    /// 토크 켬 · 끔과 관절마다 토크 상한 몫(서보 레지스터의 토크 켬 · 토크 상한)
    pub fn torque(&mut self, on: bool, frac: [f64; 6]) {
        (self.on, self.frac) = (on, frac);
    }

    /// 마지막으로 보낸 목표
    pub fn last(&self) -> [f64; 6] {
        self.sent.back().map_or([0.0; 6], |s| s.1)
    }

    /// 지금 목표 g 를 보낸다(지연이 지나면 서보에 닿는다)
    pub fn command(&mut self, g: &[f64; 6]) {
        if self.sent.back().is_some_and(|s| s.1 == *g) {
            return;
        }
        // 지연이 없으면 마지막 명령 하나만 있으면 된다
        if self.ideal {
            self.sent.clear();
        }
        self.sent.push_back((self.t, *g));
    }

    /// 관절 k 에 지금 닿아 있는 목표(관절 자리, 영점 어긋남 포함)
    fn goal(&self, k: usize) -> f64 {
        let due = self.t - self.d.j[k].latency_s;
        self.sent.iter().rev().find(|s| s.0 <= due + 1e-12).map_or(self.sent[0].1[k], |s| s.1[k]) + self.off[k]
    }

    /// 서보가 옮기는 자리를 한 단계 옮긴다: 가속 acc 로 빨라졌다가 목표에 서도록 미리 줄인다. 답: 자리 + LEAD × 속도
    fn plan(&mut self, k: usize) -> f64 {
        let (goal, acc) = (self.goal(k), self.d.j[k].acc * self.pace * TICK);
        if acc == 0.0 {
            return goal;
        }
        let (r, v) = self.at[k];
        let x = goal - r;
        // 여기서부터 줄여 목표에 딱 서는 속도(단계로 쪼갠 만큼 √(2·a·x) 보다 조금 작다)
        let h = 0.5 * acc * STEP_S;
        let to = x.signum() * ((h * h + 2.0 * acc * x.abs()).sqrt() - h).min(V_MAX);
        let v = to.clamp(v - acc * STEP_S, v + acc * STEP_S);
        self.at[k] = (r + v * STEP_S, v);
        self.at[k].0 + LEAD * v
    }

    /// 관절 k 의 서보 법칙 한 단계(모듈 설명): 위치 구동기 ctrl. 구동기의 토크는 kp·(ctrl − q)
    fn law(&mut self, k: usize, q: f64) -> f64 {
        if !self.on {
            (self.at[k], self.bend[k], self.load[k]) = ((q, 0.0), 0.0, 0.0);
            return q;
        }
        let j = self.d.j[k];
        let e = self.plan(k) - q;
        // 읽는 각 = q + τ/k 와 τ = kp·(목표 − 읽는 각) 을 함께 풀면 오차는 1/(1 + kp/k) 배
        self.bend[k] = if self.touch { e - e / (1.0 + j.kp / TOUCH_K[k]) } else { 0.0 };
        let e = e - self.bend[k];
        self.load[k] = (e.abs() / CLIP).min(self.frac[k]);
        let m = self.frac[k] * self.d.limit[k] / j.kp;
        // 물리 구동기의 kp 는 j.kp / gain: 오차를 gain 배로 넣어 이 서보 kp 의 힘을 낸다
        q + self.gain[k] * e.clamp(-m, m)
    }

    /// 물리 n 단계: 단계마다 서보 법칙으로 ctrl 을 넣는다. 반환: 늘어난 경고 수
    pub fn run(&mut self, w: &mut World, idx: &ArmIdx, n: usize) -> usize {
        let mut c = vec![0.0; w.nu];
        if self.ideal && self.on && self.frac == [1.0; 6] {
            for k in 0..6 {
                c[idx.u[k]] = self.last()[k];
            }
            self.t += n as f64 * STEP_S;
            return w.step(Some(&c), n);
        }
        let mut warn = 0;
        for _ in 0..n {
            let (qp, weight) = (w.qpos(), w.bias());
            if let Some((desk, hand)) = &self.soft {
                self.touch = w.contacts().iter().any(|c| c.geom.contains(desk) && c.geom.iter().any(|g| hand.contains(g)));
            }
            for k in 0..6 {
                let j = self.d.j[k];
                c[idx.u[k]] = self.law(k, qp[idx.q[k]]);
                if j.friction_load != 0.0 || self.set_fl {
                    w.set_frictionloss(idx.v[k], j.friction(weight[idx.v[k]]));
                }
            }
            warn += w.step(Some(&c), 1);
            self.t += STEP_S;
        }
        // 모든 관절에 닿은 명령은 맨 마지막 하나만 남긴다
        let lat = self.d.j.iter().map(|j| j.latency_s).fold(0.0, f64::max);
        while self.sent.len() > 1 && self.sent[1].0 <= self.t - lat {
            self.sent.pop_front();
        }
        warn
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const T: &str = r#"<default class="sts3215"><joint damping="0.6" frictionloss="0.2" armature="0.028"/><position kp="25" kv="0.068" forcerange="-2.94 2.94"/></default>
<joint axis="0 0 1" name="shoulder_pan" type="hinge"/><joint axis="0 0 1" name="shoulder_lift" frictionloss="0.367"/><joint name="elbow_flex"/><joint name="wrist_flex"/><joint name="wrist_roll"/><joint name="gripper"/>
<position class="sts3215" name="shoulder_pan" joint="shoulder_pan"/><position class="sts3215" name="shoulder_lift" joint="shoulder_lift" kp="36.7" kv="0.0998"/>
<position class="sts3215" name="elbow_flex" joint="elbow_flex"/><position class="sts3215" name="wrist_flex" joint="wrist_flex"/><position class="sts3215" name="wrist_roll" joint="wrist_roll"/><position class="sts3215" name="gripper" joint="gripper"/>"#;

    #[test]
    fn latency_applies_goals_late() {
        let mut d = Dyn::from_mjcf(T);
        d.j.iter_mut().for_each(|j| j.latency_s = 0.03);
        d.j[1].latency_s = 0.0;
        let mut s = ServoSim::new(&d, &[0.0; 6]);
        s.command(&[1.0; 6]);
        s.t = 0.02;
        s.command(&[2.0; 6]);
        s.t = 0.025;
        // 지연 30 ms 관절은 아직 처음 목표, 지연 0 관절은 마지막 목표
        assert_eq!(s.goal(0), 0.0);
        assert_eq!(s.goal(1), 2.0);
        s.t = 0.031;
        assert_eq!(s.goal(0), 1.0);
        s.t = 0.05;
        assert_eq!(s.goal(0), 2.0);
        assert!(!d.ideal() && Dyn::from_mjcf(T).ideal());
    }

    /// 자리를 옮기는 사다리꼴: 큰 계단은 정한 가속으로 오르내려 지나치지 않고 목표에 선다
    #[test]
    fn plan_accelerates_and_stops_at_the_goal() {
        let mut d = Dyn::from_mjcf(T);
        d.j.iter_mut().for_each(|j| j.acc = 5000.0);
        let mut s = ServoSim::new(&d, &[0.0; 6]);
        s.register(REG_LIMITED);
        s.command(&[400.0 * TICK; 6]);
        let (mut v0, mut top) = (0.0f64, 0.0f64);
        for i in 0..400 {
            s.plan(0);
            let (r, v) = (s.at[0].0 / TICK, s.at[0].1 / TICK);
            assert!((v - v0).abs() <= 5000.0 * STEP_S + 1e-6 && r <= 400.1, "{i} {r} {v}");
            (v0, top) = (v, top.max(v));
        }
        assert!((s.at[0].0 / TICK - 400.0).abs() < 0.5 && (1350.0..1420.0).contains(&top), "{} {top}", s.at[0].0 / TICK);
    }

    #[test]
    fn law_torque_limit_and_off() {
        let d = Dyn::from_mjcf(T);
        let mut s = ServoSim::new(&d, &[0.0; 6]);
        // 작은 목표는 그대로, 큰 목표는 P 출력을 토크 상한 몫 × 힘 한계로 자름
        s.command(&[0.05; 6]);
        assert!((s.law(0, 0.0) - 0.05).abs() < 1e-12);
        s.command(&[1.0; 6]);
        s.torque(true, [1.0, 1.0, 1.0, 1.0, 1.0, 0.7]);
        assert!((d.j[0].kp * s.law(0, 0.0) - d.limit[0]).abs() < 1e-9);
        assert!((d.j[5].kp * s.law(5, 0.0) - 0.7 * d.limit[5]).abs() < 1e-9);
        // 토크 끔: ctrl = 지금 자리
        s.torque(false, [1.0; 6]);
        assert_eq!(s.law(2, 0.3), 0.3);
    }

    /// 기어 마찰이 재는 무게 토크: 물리의 값이 팔 모형의 중력 토크와 같고, 짐이 실린 관절일수록 마찰이 크다
    #[test]
    fn friction_grows_with_the_weight_on_the_joint() {
        let xml = crate::calib::real_xml();
        let (text, d) = crate::phys::robot_model(&xml).unwrap();
        let mut w = crate::phys::arm_world(&text, &xml).unwrap();
        let idx = ArmIdx::of(&w).unwrap();
        let q = [0.3, -0.4, 0.2, 1.0, 0.5, 0.3];
        let mut qp = w.qpos();
        (0..6).for_each(|k| qp[idx.q[k]] = q[k]);
        w.set_state(Some(&qp), None, None);
        w.forward();
        let want = kin::load(&xml).unwrap().gravity_signed(&q, &[]);
        for k in 0..5 {
            assert!((w.bias()[idx.v[k]] + want[k]).abs() < 0.02, "{k}: {} {}", w.bias()[idx.v[k]], want[k]);
        }
        assert!(d.j[1].friction(want[1]) > d.j[1].friction(0.0));
    }

    #[test]
    fn mjcf_values_and_write_back() {
        let d = Dyn::from_mjcf(T);
        assert_eq!(d.j[0].kp, 25.0);
        assert_eq!(d.j[1].kp, 36.7);
        assert_eq!(d.j[1].damping, 0.6);
        assert_eq!(d.j[1].frictionloss, 0.367);
        assert_eq!(d.j[2].armature, 0.028);
        let mut e = d;
        e.j[0].kp = 41.5;
        e.j[2].frictionloss = 0.31;
        e.j[5].armature = 0.05;
        e.j[3].creep = 0.004;
        let back = Dyn::from_mjcf(&e.apply(T).unwrap());
        for k in 0..6 {
            for p in 0..KEYS.len() {
                assert!((back.j[k].get(p) - e.j[k].get(p)).abs() < 1e-12, "{k} {p}");
            }
        }
    }
}
