//! 서보 동역학 모델(STS3215 6 개): 관절마다 매개변수(arm/calib/so101_dyn.json)와 물리 한 단계(2 ms)마다 서보 법칙.
//!
//! - 매개변수(관절마다): kp(N·m/rad, 위치 이득) · kv(N·m·s/rad, 서보의 속도 되먹임: 구동기 힘이라 힘 한계 안에 든다) ·
//!   frictionloss(N·m, 정지 마찰) · armature(kg·m², 모터 쪽 회전 관성) · latency_s(명령이 서보에 닿는 지연) ·
//!   deadband_rad(펌웨어 데드밴드: 오차가 이 안이면 P 출력 0) · backlash_rad(모터와 출력축 사이 기어 유격) ·
//!   creep(멈춤 흐름: 정지 마찰 구속의 무름 (1 − d)/d, d = MJCF solimpfriction. 짐을 진 채 멈춘 관절이 미끄러지는 빠르기가 이에 비례) ·
//!   friction_load(기어 마찰의 짐 몫: 정지 마찰 = frictionloss + friction_load × |서보 토크|, 이 사이 맞물림 힘에 비례하는 기어 마찰).
//!   kp · kv · frictionloss · armature · creep 은 로봇 MJCF 에 써 넣고(구동기 kp · kv, 관절 frictionloss · armature · solimpfriction),
//!   지연 · 데드밴드 · 유격은 [`ServoSim`] 이 ctrl 로, 짐 몫 마찰은 단계마다 관절 정지 마찰(dof_frictionloss)로 넣는다.
//! - 파일이 없거나 값이 빠지면 로봇 MJCF 의 값(solimpfriction 이 없으면 MuJoCo 기본 d = 0.9), 지연 · 데드밴드 · 유격은 0(= 위치 서보 그대로).
//! - 서보 법칙(물리 한 단계마다): 목표 g = 지연만큼 지난 명령, e = g − q(엔코더 = 출력축 = 관절), |e| ≤ 데드밴드면 e = 0.
//!   힘 = kp·e − kv·q̇ 을 MuJoCo 위치 구동기(ctrl = q + e)가 내고 힘 한계로 자른다.
//!   유격: e 의 부호가 바뀌면 모터가 유격을 무부하 속도(STS3215 12 V: 0.222 s/60°)로 건너는 동안 힘 0(ctrl = q + kv·q̇/kp).
//!   마찰: 이 단계 서보 토크 τ 로 관절 정지 마찰 = frictionloss + friction_load·|τ|.
//!   토크 상한 몫 frac(집게가 쥘 때 70 %): P 출력 kp·e 를 frac·힘 한계로 자른다. 토크 끔: P 출력 0(ctrl = q, 구동기 속도 되먹임만 남음).
//!   실물 서보 서버와 같은 몫을 쌍둥이 팔(`twin.rs`)이 [`ServoSim::torque`] 로 건다.
use crate::phys::{ArmIdx, Kind, STEP_S, World};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};

/// 무부하 속도(rad/s): STS3215 12 V 0.222 s/60°
const V_NOLOAD: f64 = std::f64::consts::PI / 3.0 / 0.222;

/// 관절 하나의 서보 매개변수
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct JointDyn {
    pub kp: f64,
    pub kv: f64,
    pub frictionloss: f64,
    pub armature: f64,
    pub latency_s: f64,
    pub deadband_rad: f64,
    pub backlash_rad: f64,
    pub creep: f64,
    pub friction_load: f64,
}

/// 책상에 닿은 손이 밀릴 때 읽는 각이 링크보다 앞서는 무름(N·m/rad): 어깨 들기 · 손목 굽힘만, 나머지는 단단함.
/// 실물은 손끝이 책상에 닿은 뒤에도 관절이 짐 없이 10 mm 넘게 더 간다(`pam-arm touch` 기록 11 개). 어깨 · 받침 가운데 무엇이 무른지는 모른다(docs/sysid.md)
pub const TOUCH_K: [f64; 6] = [f64::INFINITY, 8.0, f64::INFINITY, 4.0, f64::INFINITY, f64::INFINITY];

/// 관절 k 의 이득이 kp 일 때 실물 서보의 출력이 끝까지 차는 오차에서 내는 힘(N·m). 부하 레지스터는 오차 1 틱에 [`crate::twin::LOAD_LAW`] 의 a 씩 커져
/// 1000 에서 차므로(100 틱 남짓) 그 앞에서는 오차에 비례해 민다. 정지 토크 2.94 N·m 로 자르면 어깨가 39 틱에서 차, 뻗은 팔을 빨리 드는 동안 실물의 부하가
/// 460 인데도 40 – 60 틱 뒤처졌다
fn full_force(k: usize, kp: f64) -> f64 {
    kp * TICK * 1000.0 / crate::twin::LOAD_LAW[k].0
}

/// 매개변수 이름(파일 · 보고 순서)
pub const KEYS: [&str; 9] = ["kp", "kv", "frictionloss", "armature", "latency_s", "deadband_rad", "backlash_rad", "creep", "friction_load"];

/// MuJoCo 정지 마찰 구속의 기본 임피던스 d(solimpfriction 의 dmin): creep = (1 − d)/d
const D_DEFAULT: f64 = 0.9;

impl JointDyn {
    pub fn get(&self, k: usize) -> f64 {
        [self.kp, self.kv, self.frictionloss, self.armature, self.latency_s, self.deadband_rad, self.backlash_rad, self.creep, self.friction_load][k]
    }
    pub fn set(&mut self, k: usize, v: f64) {
        *[&mut self.kp, &mut self.kv, &mut self.frictionloss, &mut self.armature, &mut self.latency_s, &mut self.deadband_rad, &mut self.backlash_rad, &mut self.creep, &mut self.friction_load][k] = v;
    }
    fn to_json(self) -> Value {
        Value::Object(KEYS.iter().enumerate().map(|(k, n)| (n.to_string(), json!(self.get(k)))).collect())
    }
}

/// 팔 6 관절(kin::JOINTS 순)의 서보 매개변수와 서보 힘 한계(N·m, 로봇 MJCF 값: 파일에 쓰지 않는다)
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
    /// 로봇 MJCF 글의 값(구동기 kp · kv, 관절 frictionloss · armature), 지연 · 데드밴드 · 유격 0
    pub fn from_mjcf(t: &str) -> Dyn {
        Dyn {
            limit: crate::phys::servo_limits(t),
            j: std::array::from_fn(|k| {
                let n = kin::JOINTS[k];
                JointDyn {
                    kp: mjcf_num(t, "position", n, "kp").unwrap_or(998.22),
                    kv: mjcf_num(t, "position", n, "kv").unwrap_or(0.0),
                    frictionloss: mjcf_num(t, "joint", n, "frictionloss").unwrap_or(0.0),
                    armature: mjcf_num(t, "joint", n, "armature").unwrap_or(0.0),
                    latency_s: 0.0,
                    deadband_rad: 0.0,
                    backlash_rad: 0.0,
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
        Ok(())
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

    /// 로봇 MJCF 글에 써 넣은 글(구동기 kp · kv, 관절 frictionloss · armature)
    pub fn apply(&self, t: &str) -> Result<String, String> {
        let base = Dyn::from_mjcf(t);
        let mut x = t.to_string();
        for (k, n) in kin::JOINTS.iter().enumerate() {
            let j = &self.j[k];
            set_attr(&mut x, "position", n, "kp", &j.kp.to_string())?;
            set_attr(&mut x, "position", n, "kv", &j.kv.to_string())?;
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

    /// 지연 · 데드밴드 · 유격 · 짐 몫 마찰이 모두 0 이면 서보는 ctrl = 목표 그대로
    fn ideal(&self) -> bool {
        self.j.iter().all(|j| j.latency_s == 0.0 && j.deadband_rad == 0.0 && j.backlash_rad == 0.0 && j.friction_load == 0.0)
    }
}

// ------------------------------------------------------------------ 물리 한 단계마다 서보 법칙

/// 서보 상태: 보낸 명령(시각, 목표), 모터 쪽 유격 자리, 시각. 같은 상태 + 같은 명령 → 같은 결과
#[derive(Clone, Debug)]
pub struct ServoSim {
    d: Dyn,
    ideal: bool,
    /// 보낸 명령(보낸 시각 s, 관절 6 목표 rad), 시각 순. 맨 앞은 모든 관절에 이미 닿은 마지막 명령
    sent: VecDeque<(f64, [f64; 6])>,
    /// 모터 쪽이 출력축보다 앞선 각(유격 안, ±유격/2)
    lash: [f64; 6],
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
    /// 물리 모델에 써 넣은 kv 를 대신할 값(kv 와 같으면 그대로)
    kv: [f64; 6],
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
        ServoSim { d: *d, ideal: d.ideal(), sent, lash: [0.0; 6], t: 0.0, on: true, frac: [1.0; 6], gain: [1.0; 6], off: [0.0; 6], set_fl: false, kv: d.j.map(|j| j.kv), soft: None, touch: false, bend: [0.0; 6] }
    }

    /// 물리 모델(구동기 kp · 관절 정지 마찰)에 써 넣은 값이 compiled 이고 이 서보의 값(new 의 d)은 그와 다른 세계: 관절 영점 off 와 함께.
    /// 섭동 세계가 모델을 다시 짓지 않고 서보 값만 바꾸는 길(kp 는 ctrl 의 오차 배로, 정지 마찰은 단계마다 dof_frictionloss 로)
    pub fn on_model(mut self, compiled: &Dyn, off: [f64; 6]) -> ServoSim {
        self.gain = std::array::from_fn(|k| self.d.j[k].kp / compiled.j[k].kp);
        self.set_fl = (0..6).any(|k| self.d.j[k].frictionloss != compiled.j[k].frictionloss);
        self.off = off;
        self.ideal = self.ideal && self.gain == [1.0; 6] && off == [0.0; 6] && !self.set_fl;
        self
    }

    /// 실물처럼(쌍둥이 `--slow`): 팔 관절의 힘 한계는 [`full_force`] 로, 속도 되먹임은 r.kv 로, 손이 책상에 닿은 동안 어깨와 손목이 [`TOUCH_K`] 만큼 무르게: 서보가 읽는 각 = 링크 각 + 서보 토크 / k. 접촉은 단단한 채다
    pub fn as_real(&mut self, w: &mut World, r: &Response) {
        let (Some(desk), gb) = (w.id(Kind::Geom, "desk"), w.geom_bodies()) else { return };
        let hand: Vec<usize> = ["gripper", "moving_jaw_so101_v1"].iter().filter_map(|n| w.id(Kind::Body, n)).collect();
        self.soft = Some((desk, (0..gb.len()).filter(|&g| hand.contains(&gb[g])).collect()));
        (self.kv, self.ideal) = (r.kv, false);
        for (k, n) in kin::JOINTS.iter().enumerate().take(5) {
            self.d.limit[k] = full_force(k, self.d.j[k].kp).max(self.d.limit[k]);
            if let Some(u) = w.id(Kind::Actuator, n) {
                w.set_force_limit(u, self.d.limit[k]);
            }
        }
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

    /// 관절 k 의 서보 법칙 한 단계(모듈 설명): (위치 구동기 ctrl, 서보 토크 = 구동기와 같은 식 kp·(ctrl − q) − kv·q̇ 를 힘 한계로 자른 것)
    fn law(&mut self, k: usize, q: f64, qd: f64) -> (f64, f64) {
        let j = self.d.j[k];
        let mut e = self.goal(k) - q;
        // 읽는 각 = q + τ/k 와 τ = kp·(목표 − 읽는 각) 을 함께 풀면 오차는 1/(1 + kp/k) 배
        self.bend[k] = if self.touch && self.on { e - e / (1.0 + j.kp / TOUCH_K[k]) } else { 0.0 };
        e -= self.bend[k];
        let m = if self.on { self.frac[k] * self.d.limit[k] / j.kp } else { 0.0 };
        let e = if e.abs() <= j.deadband_rad { 0.0 } else { e.clamp(-m, m) };
        // 유격: P 출력 방향 쪽 끝에 닿을 때까지 모터가 건너는 동안 힘 0
        let crossing = j.backlash_rad > 0.0 && e != 0.0 && {
            let gap = e.signum() * 0.5 * j.backlash_rad - self.lash[k];
            let cross = gap.abs() > 1e-12;
            self.lash[k] += gap.clamp(-V_NOLOAD * STEP_S, V_NOLOAD * STEP_S);
            cross
        };
        // 물리 구동기 kp = j.kp / gain: 오차를 gain 배로 넣어 이 서보 kp 의 힘을 낸다
        let kp_model = j.kp / self.gain[k];
        let ctrl = if crossing { q + j.kv * qd / kp_model } else { q + self.gain[k] * e + (j.kv - self.kv[k]) * qd / kp_model };
        (ctrl, (kp_model * (ctrl - q) - j.kv * qd).clamp(-self.d.limit[k], self.d.limit[k]))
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
            let (qp, qv) = (w.qpos(), w.qvel());
            if let Some((desk, hand)) = &self.soft {
                self.touch = w.contacts().iter().any(|c| c.geom.contains(desk) && c.geom.iter().any(|g| hand.contains(g)));
            }
            for k in 0..6 {
                let (q, qd, j) = (qp[idx.q[k]], qv[idx.v[k]], self.d.j[k]);
                let (ctrl, tau) = self.law(k, q, qd);
                c[idx.u[k]] = ctrl;
                if j.friction_load != 0.0 || self.set_fl {
                    w.set_frictionloss(idx.v[k], j.frictionloss + j.friction_load * tau.abs());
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

// ------------------------------------------------------------------ 서보 안의 속도 계획(가속 레지스터 85)

/// 서보가 목표를 좇는 모습: 목표에 바로 가지 않고, 정해진 가속으로 빨라졌다가 목표에 서도록 미리 줄이는 자리 r 을 5 ms 마다 만들어 그것을 향한다.
/// x = (late 앞의 목표) − r, m = max(|x| − dead, 0), 속도 v 는 sign(x)·min(√(2·acc·m), m / 5 ms) 로 한 번에 acc·5 ms 까지만 바뀌고 r += v·5 ms.
/// 구동기에 주는 목표 = r. kv 는 서보 모델의 속도 되먹임을 대신하는 값: 느린 들뜸 프로그램에서 맞춘 kv 는 빠른 움직임을 너무 붙든다. 단위는 틱 · 초, 값은 arm/calib/so101_response.json([`LIMITED`] · [`FREE`] 한 벌씩, `pam-arm sysid response` 가 맞춤)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Response {
    /// 목표가 늦게 닿는 5 ms 칸 수
    pub late: [usize; 6],
    pub acc: [f64; 6],
    pub dead: [f64; 6],
    pub kv: [f64; 6],
}
/// 가속이 묶인 팔(2026-12-25 04:28 앞의 기록)과 풀린 팔(지금). 가장 큰 가속(레지스터 85)은 254 로 써도 레지스터 41 을 한 번 써야 먹어서, 그 앞에는 50 으로 움직였다
pub const LIMITED: &str = "limited";
pub const FREE: &str = "free";
/// 속도 계획의 한 칸(s)과 물리 단계로 초마다 몇 번
pub const PLAN_S: f64 = 0.005;
pub const PLANS_PER_S: usize = 200;
/// 틱 → 각(rad)
const TICK: f64 = std::f64::consts::TAU / 4096.0;

pub fn response_path() -> PathBuf {
    default_path().with_file_name("so101_response.json")
}

impl Response {
    /// set = [`LIMITED`] · [`FREE`]
    pub fn load(path: &Path, set: &str) -> Result<Response, String> {
        let bad = |e: String| format!("{}: {e}", path.display());
        let v: Value = serde_json::from_str(&std::fs::read_to_string(path).map_err(|e| bad(e.to_string()))?).map_err(|e| bad(e.to_string()))?;
        let mut r = Response { late: [0; 6], acc: [0.0; 6], dead: [0.0; 6], kv: [0.0; 6] };
        for (k, n) in kin::JOINTS.iter().enumerate() {
            let at = |key: &str| v[set][n][key].as_f64().ok_or_else(|| bad(format!("{set} · {n} · {key} 없음")));
            r.late[k] = (at("late_ms")? / 1e3 / PLAN_S).round() as usize;
            (r.acc[k], r.dead[k], r.kv[k]) = (at("acc")?, at("dead")?, at("kv")?);
        }
        Ok(r)
    }

    pub fn to_json(&self) -> Value {
        let r2 = |x: f64| (x * 100.0).round() / 100.0;
        Value::Object(kin::JOINTS.iter().enumerate().map(|(k, n)| (n.to_string(), json!({"late_ms": self.late[k] * 5, "acc": self.acc[k].round(), "dead": r2(self.dead[k]), "kv": r2(self.kv[k])}))).collect())
    }
}

/// 속도 계획의 상태
#[derive(Clone)]
pub struct Plan {
    r: Response,
    /// 5 ms 마다의 목표(틱), 앞이 최근
    sent: VecDeque<[f64; 6]>,
    /// 관절마다 (자리 틱, 속도 틱/s)
    at: [(f64, f64); 6],
}
impl Plan {
    /// 관절이 q(rad)에 멈춰 있고 목표는 g(rad)
    pub fn new(r: Response, g: &[f64; 6]) -> Plan {
        let g = g.map(|x| x / TICK);
        Plan { r, sent: VecDeque::from(vec![g; 1 + r.late.into_iter().max().unwrap_or(0)]), at: g.map(|x| (x, 0.0)) }
    }
    /// 서보가 지금 좇는 자리(rad): 계획한 자리에, dead 때문에 서 있는 만큼을 더한 것(멈추면 목표 그대로). 서보의 출력(부하)은 이것과의 차이에서 나온다
    pub fn aim(&self) -> [f64; 6] {
        std::array::from_fn(|k| {
            let (r, d) = (self.at[k].0, self.r.dead[k]);
            (r + (self.sent[self.r.late[k]][k] - r).clamp(-d, d)) * TICK
        })
    }
    /// 5 ms 뒤 구동기에 줄 목표(rad)
    pub fn step(&mut self, goal: &[f64; 6]) -> [f64; 6] {
        self.sent.pop_back();
        self.sent.push_front(goal.map(|x| x / TICK));
        std::array::from_fn(|k| {
            let (r, v) = self.at[k];
            let (acc, x) = (self.r.acc[k], self.sent[self.r.late[k]][k] - r);
            let m = (x.abs() - self.r.dead[k]).max(0.0);
            let to = x.signum() * (2.0 * acc * m).sqrt().min(m / PLAN_S);
            let v = to.clamp(v - acc * PLAN_S, v + acc * PLAN_S);
            self.at[k] = (r + v * PLAN_S, v);
            self.at[k].0 * TICK
        })
    }
}

#[cfg(test)]
mod tests {
    /// 속도 계획: 큰 계단은 정한 가속으로 오르내려 목표에서 dead 안에 서고, 1 틱 넘게 지나치지 않는다
    #[test]
    fn plan_accelerates_and_stops_at_the_goal() {
        let r = Response { late: [2; 6], acc: [5000.0; 6], dead: [3.0; 6], kv: [0.0; 6] };
        let mut p = Plan::new(r, &[0.0; 6]);
        let (mut x, mut v, mut top) = (0.0, 0.0f64, 0.0f64);
        for i in 0..200 {
            let y = p.step(&[400.0 * TICK; 6])[0] / TICK;
            let w = (y - x) / PLAN_S;
            assert!((w - v).abs() <= 5000.0 * PLAN_S + 1e-6 && y <= 401.0, "{i} {y} {w}");
            assert!(i > 1 || y == 0.0);
            (x, v, top) = (y, w, top.max(w));
        }
        assert!((x - 400.0).abs() <= 3.0 && (1300.0..1420.0).contains(&top), "{x} {top}");
    }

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

    #[test]
    fn law_deadband_torque_limit_and_off() {
        let mut d = Dyn::from_mjcf(T);
        d.j.iter_mut().for_each(|j| j.deadband_rad = 0.002);
        let mut s = ServoSim::new(&d, &[0.001; 6]);
        // 데드밴드 안의 목표는 서지 않음(P 출력 0)
        assert_eq!(s.law(0, 0.0, 0.0), (0.0, 0.0));
        // 작은 목표는 그대로, 큰 목표는 P 출력을 토크 상한 몫 × 힘 한계로 자름
        s.command(&[0.05; 6]);
        assert!((s.law(0, 0.0, 0.0).0 - 0.05).abs() < 1e-12);
        s.command(&[1.0; 6]);
        s.torque(true, [1.0, 1.0, 1.0, 1.0, 1.0, 0.7]);
        assert!((d.j[0].kp * s.law(0, 0.0, 0.0).0 - d.limit[0]).abs() < 1e-9);
        assert!((d.j[5].kp * s.law(5, 0.0, 0.0).0 - 0.7 * d.limit[5]).abs() < 1e-9);
        // 토크 끔: ctrl = 지금 자리
        s.torque(false, [1.0; 6]);
        assert_eq!(s.law(2, 0.3, 0.0).0, 0.3);
    }

    /// 실물처럼 도는 서보는 80 틱 뒤처져도 오차에 비례해 민다(실물의 부하 약 680). 정지 토크에서 자르면 39 틱에서 찬다. 집게의 한계는 그대로다
    #[test]
    fn as_real_pushes_until_the_load_register_is_full() {
        let xml = crate::calib::real_xml();
        let (text, d) = crate::phys::robot_model(&xml).unwrap();
        let mut w = crate::phys::arm_world(&text, &xml).unwrap();
        let idx = ArmIdx::of(&w).unwrap();
        let q = idx.q(&w);
        let mut s = ServoSim::new(&d, &q);
        s.as_real(&mut w, &Response::load(&response_path(), FREE).unwrap());
        s.command(&std::array::from_fn(|k| q[k] + if k == 1 { 80.0 * TICK } else { 0.0 }));
        s.run(&mut w, &idx, 1);
        let f = w.actuator_force()[idx.u[1]];
        assert!((f / (d.j[1].kp * 80.0 * TICK) - 1.0).abs() < 0.02, "{f}");
        assert_eq!(s.d.limit[5], d.limit[5]);
    }

    #[test]
    fn mjcf_values_and_write_back() {
        let d = Dyn::from_mjcf(T);
        assert_eq!(d.j[0].kp, 25.0);
        assert_eq!(d.j[1].kp, 36.7);
        assert_eq!(d.j[1].kv, 0.0998);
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
