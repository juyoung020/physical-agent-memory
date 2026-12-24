//! `pam-arm sysid`: 같은 명령 → 같은 관절 움직임을 재고, 시뮬 서보 모델(dynamics::Dyn)을 실물 팔 기록에 맞춘다.
//!
//! - `record-plan`: 들뜸 프로그램(작은 계단 · 느린 · 빠른 움직임 · 방향 바꿈 · 중력 짐이 다른 자세에서 멈춤 · 허공에서 집게 열고 닫기)을
//!   7757 요청 한 줄(JSON)로 쓴다. 쉬는 자세에서 시작해 쉬는 자세에서 끝나고 토크를 끈다. 쓰기 전에 물리로 돌려 책상 · 자기 충돌,
//!   책상 위 높이, 추종 오차 · 힘(충돌 정지 문턱)을 본다.
//! - `fit <기록>...`: 서보 서버 기록(servo_trace/*.jsonl)의 명령을 기록된 시각 그대로 물리(팔 + 책상)에 넣어 처음 읽은 자세에서 다시 돌리고,
//!   관절마다 kp · kv · frictionloss · armature · latency_s · deadband_rad · backlash_rad 를 읽은 틱과의 차이가 가장 작게 맞춘다
//!   (사전값 = 지금 모델, 사후 최대(MAP) 레벤버그–마쿼트, 처음에 지연 격자). 데이터로 정해지지 않는 방향은 사전값에 머문다.
//! - `check <기록>...`: 로봇 MJCF 값만 쓴 모델과 지금 모델(arm/calib/so101_dyn.json)의 관절 RMSE · 멈춤 중 흐름(creep).
//! - `synth [폴더]`: 알려진 매개변수로 만든 시뮬 기록에서 매개변수를 되찾는지(맞추개 검증).
//! - `send <plan.json> [--arm host:port]`: 들뜸 프로그램을 물리로 다시 검사하고, 팔이 쉬는 자세(관절마다 40 틱 안)일 때만 동작 포트로 보낸다(실물 · 쌍둥이). 답(기록 경로 trace 포함)을 찍는다.
use crate::dynamics::{Dyn, FREE, JointDyn, KEYS, LIMITED, PLANS_PER_S, Plan, Response, ServoSim, response_path};
use crate::{motion, phys, source};
use kin::Robot;
use rayon::prelude::*;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

/// 시작 자세(모델 도, 관절 5 개): 실물 쉬는 자세에서 들어 올린 자세
const START_DEG: [f64; 5] = [0.0, -76.94, 52.97, 85.85, 0.0];
pub const HELP: &str = "pam-arm sysid record-plan [--out <json>]   (기본 data/sysid/plan.json: 7757 요청 한 줄)
pam-arm sysid fit <기록.jsonl>... [--out <json>]   (기본 arm/calib/so101_dyn.json)
pam-arm sysid check <기록.jsonl>... [--dyn <json>] [--slow [--response <json>]] [--held <g>] [--csv <표>]   (로봇 MJCF 값 모델과 지금 모델(또는 --dyn 파일)의 RMSE, --slow 면 쌍둥이 --slow 의 늦음을 더한 것도, 읽은 줄마다 표. --held = 쥔 물체의 무게, 집게가 닫거나 쥔 동안 실린다)
pam-arm sysid response <기록.jsonl>... [--out <json>]   (서보의 속도 계획을 맞춘다, 기록의 날짜에 따라 limited 나 free 자리에. 기본 arm/calib/so101_response.json)
pam-arm sysid synth [<폴더>]   (기본 data/sysid/synth: 시뮬 기록 + 되찾기 표)
pam-arm sysid send <plan.json> [--arm host:port]   (실물 팔(기본 127.0.0.1:7755) 또는 쌍둥이: 물리 검사 · 쉬는 자세 확인 뒤 동작 포트로, 실물은 사용자 확인 뒤에만)";

/// 틱 → 각(rad)
const TICK: f64 = std::f64::consts::TAU / 4096.0;

// ------------------------------------------------------------------ 기록

/// 명령 한 번: 보낸 시각(s) · 틱, 읽은 시각 · 틱(없으면 None), 집게 실행기가 놓아 둔 상태(free)인가
#[derive(Clone, Debug)]
pub struct Row {
    pub tc: f64,
    pub cmd: [f64; 6],
    pub tr: f64,
    pub read: Option<[f64; 6]>,
    pub grip_free: bool,
}

/// 이때(유닉스 ms, 2026-12-25 04:28)부터의 실물 기록은 가속이 풀린 팔의 것
const FREE_MS: f64 = 1_798_140_480_000.0;

/// 동작 하나의 기록: 시작 틱과 명령들(tc 순)
#[derive(Clone, Debug)]
pub struct Trace {
    pub name: String,
    pub start: [f64; 6],
    pub rows: Vec<Row>,
    /// 서보 펌웨어 데드밴드 레지스터(틱, 첫 줄 registers 의 cw_dead)
    pub dead_reg: Option<[f64; 6]>,
    /// 그때 팔의 가속([`LIMITED`] · [`FREE`])과, 레지스터 41 로 더 늦췄으면 그 몫(41 의 값 / 254)
    pub set: &'static str,
    pub ease: f64,
    /// 정책이 이어 보낸 목표(첫 줄 stream)
    pub stream: bool,
}

fn arr6(v: &Value) -> Option<[f64; 6]> {
    let a = v.as_array().filter(|a| a.len() == 6)?;
    let mut o = [0.0; 6];
    for i in 0..6 {
        o[i] = a[i].as_f64()?;
    }
    Some(o)
}

impl Trace {
    /// 서보 서버 기록(jsonl): 첫 줄 {"start": 틱 6, ...}, 줄마다 {tc, cmd, tr, read?, grip?}, 끝 줄 {"end": …}
    pub fn load(path: &Path) -> Result<Trace, String> {
        let t = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut start = None;
        let mut dead_reg = None;
        let (mut ms, mut ease, mut stream) = (0.0, 1.0, false);
        let mut rows = vec![];
        for (n, l) in t.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
            let v: Value = serde_json::from_str(l).map_err(|e| format!("{}:{}: {e}", path.display(), n + 1))?;
            if let Some(s) = arr6(&v["start"]) {
                start = Some(s);
                ms = v["unix"].as_f64().unwrap_or(0.0) * 1e3;
                ease = v["registers"][0]["acc"].as_f64().filter(|a| *a > 0.0).map_or(1.0, |a| a / 254.0);
                stream = v["stream"] == true;
                dead_reg = v["registers"].as_array().filter(|a| a.len() == 6).and_then(|a| {
                    let d: Vec<f64> = a.iter().filter_map(|r| r["cw_dead"].as_f64()).collect();
                    (d.len() == 6).then(|| std::array::from_fn(|i| d[i]))
                });
            } else if let (Some(tc), Some(cmd)) = (v["tc"].as_f64(), arr6(&v["cmd"])) {
                rows.push(Row { tc, cmd, tr: v["tr"].as_f64().unwrap_or(tc), read: arr6(&v["read"]), grip_free: v["grip"].as_str().is_none_or(|g| g == "free") });
            }
        }
        rows.sort_by(|a, b| a.tc.total_cmp(&b.tc));
        let name = path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        Ok(Trace { name, start: start.ok_or(format!("{}: 첫 줄에 start 없음", path.display()))?, rows, dead_reg, set: if ms < FREE_MS { LIMITED } else { FREE }, ease, stream })
    }

    fn write(&self, path: &Path, keys: &[(f64, [f64; 6])]) -> Result<(), String> {
        use std::fmt::Write;
        let mut s = format!("{}\n", json!({"start": self.start, "keys": keys, "torque_off_end": true}));
        for r in &self.rows {
            let _ = writeln!(s, "{}", json!({"tc": r.tc, "cmd": r.cmd, "tr": r.tr, "read": r.read, "grip": "free"}));
        }
        std::fs::write(path, s).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// 그때 팔의 속도 계획
    fn response(&self, path: &Path) -> Result<Response, String> {
        let mut r = Response::load(path, self.set)?;
        r.acc = r.acc.map(|a| a * self.ease);
        Ok(r)
    }

    /// 읽은 줄 수
    fn n_read(&self) -> usize {
        self.rows.iter().filter(|r| r.read.is_some()).count()
    }
}

// ------------------------------------------------------------------ 다시 돌리기(물리)

/// 다시 돌리기 재료: 로봇 MJCF 글(서보 값 쓰기 전), 경로, 관절 영점(틱 ↔ 모델 각)
pub struct Bench {
    base: String,
    robot_xml: PathBuf,
    pub robot: Robot,
    /// 집게가 닫거나 쥔 동안 패드 사이에 실리는 무게(kg)
    pub held: f64,
}

/// 여러 스레드가 함께 복사하는 세계: 복사(모델 읽기)만 한다. MJCF 읽기는 한 번에 하나씩만 돌아 느리다
struct Shared(phys::World);
unsafe impl Sync for Shared {}
impl Shared {
    fn copy(&self) -> Result<phys::World, String> {
        self.0.copy()
    }
}

/// 다시 돌린 결과: 줄마다 시뮬 관절각(모델 rad, 읽은 줄만 Some)과 구동기 힘 · 접촉 기록
pub struct Replay {
    pub q: Vec<Option<[f64; 6]>>,
    /// 가장 큰 |구동기 힘| / 힘 한계와 그 시각(s)
    pub force_frac: [f64; 6],
    pub force_t: [f64; 6],
    /// 팔 geom 이 책상에 닿아 있던 시각들(s, 명령 한 번 간격), 가장 낮은 팔 몸체 원점의 책상 위 높이(m)
    pub desk_hit: Vec<f64>,
    pub min_clear: f64,
}

impl Bench {
    pub fn new(robot_xml: &Path) -> Result<Bench, String> {
        let mut robot = kin::load(robot_xml)?;
        robot.apply_calib(&crate::calib::default_path())?;
        Ok(Bench { base: phys::robot_base(robot_xml)?, robot_xml: robot_xml.to_path_buf(), robot, held: 0.0 })
    }

    /// 지금 모델: 로봇 MJCF + arm/calib/so101_dyn.json
    pub fn current(&self) -> Result<Dyn, String> {
        Dyn::current(&self.base)
    }

    /// 로봇 MJCF 값만(지연 · 데드밴드 · 유격 0)
    pub fn mjcf(&self) -> Dyn {
        Dyn::from_mjcf(&self.base)
    }

    pub fn model(&self, t: &[f64; 6]) -> [f64; 6] {
        kin::model_from_ticks(&self.robot.joint_offset, t)
    }

    /// 기록의 명령을 기록된 시각(2 ms 칸)에 서보로 보내며 돌리고, 읽은 시각마다 시뮬 관절각(앞뒤 단계 사이 보간)
    pub fn replay(&self, d: &Dyn, tr: &Trace) -> Result<Replay, String> {
        self.replay_with(d, tr, None)
    }

    /// replay 와 같고, lag 가 있으면 쌍둥이 `--slow` 처럼 명령을 그 속도 계획으로 거른 뒤 서보에 준다
    pub fn replay_with(&self, d: &Dyn, tr: &Trace, lag: Option<Response>) -> Result<Replay, String> {
        self.replay_in(self.world(d)?.0, d, tr, lag)
    }

    /// 서보 값 d 를 써 넣은 세계(팔 + 책상)
    fn world(&self, d: &Dyn) -> Result<Shared, String> {
        Ok(Shared(phys::arm_world(&d.apply(&self.base)?, &self.robot_xml)?))
    }

    /// w = world(d) 또는 그 사본
    fn replay_in(&self, mut w: phys::World, d: &Dyn, tr: &Trace, lag: Option<Response>) -> Result<Replay, String> {
        let idx = phys::ArmIdx::of(&w)?;
        let q0 = self.model(&tr.start);
        let mut qp = w.qpos();
        let mut c = vec![0.0; w.nu];
        for k in 0..6 {
            qp[idx.q[k]] = q0[k];
            c[idx.u[k]] = q0[k];
        }
        w.set_state(Some(&qp), Some(&vec![0.0; w.nv]), Some(&c));
        let mut sv = ServoSim::new(d, &q0);
        let lim = phys::servo_limits(&d.apply(&self.base)?);
        if let Some(r) = &lag {
            sv.as_real(&mut w, r);
        }
        // 읽은 줄(읽은 시각 순)
        let mut reads: Vec<(f64, usize)> = tr.rows.iter().enumerate().filter(|(_, r)| r.read.is_some()).map(|(i, r)| (r.tr, i)).collect();
        reads.sort_by(|a, b| a.0.total_cmp(&b.0));
        let t_end = reads.last().map_or(0.0, |r| r.0).max(tr.rows.last().map_or(0.0, |r| r.tc));
        let desk = w.id(phys::Kind::Geom, "desk").ok_or("책상 geom")?;
        let gb = w.geom_bodies();
        let bodies: Vec<usize> = ["upper_arm", "lower_arm", "wrist", "gripper", "d435", "moving_jaw_so101_v1"].iter().filter_map(|n| w.id(phys::Kind::Body, n)).collect();
        let mut out = Replay { q: vec![None; tr.rows.len()], force_frac: [0.0; 6], force_t: [0.0; 6], desk_hit: vec![], min_clear: f64::INFINITY };
        let (mut ic, mut ir) = (0usize, 0usize);
        let arm = self.robot.in_model();
        let mut prev = idx.q(&w);
        let mut step = 0usize;
        let (mut goal, mut tick) = (q0, 0);
        let mut plan = lag.map(|r| Plan::new(r, &q0));
        loop {
            let t = step as f64 * phys::STEP_S;
            while ic < tr.rows.len() && tr.rows[ic].tc <= t + 1e-9 {
                goal = self.model(&tr.rows[ic].cmd);
                if plan.is_none() {
                    sv.command(&goal);
                }
                ic += 1;
            }
            // 쌍둥이의 Stepper 와 같은 때(5 ms 마다)
            let k = step * PLANS_PER_S / phys::STEPS_PER_S;
            if let Some(p) = plan.as_mut().filter(|_| k != tick) {
                tick = k;
                sv.command(&p.step(&goal));
            }
            if self.held > 0.0 {
                let mut f = vec![0.0; w.nv];
                if ic > 0 && !tr.rows[ic - 1].grip_free {
                    let q = idx.q(&w);
                    let (with, without) = (arm.gravity_signed(&q, &[(self.held, arm.tcp(&q).p)]), arm.gravity_signed(&q, &[]));
                    (0..5).for_each(|k| f[idx.v[k]] = with[k] - without[k]);
                }
                w.set_applied(&f);
            }
            sv.run(&mut w, &idx, 1);
            step += 1;
            let t1 = step as f64 * phys::STEP_S;
            let link = idx.q(&w);
            let q: [f64; 6] = std::array::from_fn(|k| link[k] + sv.bend[k]);
            while ir < reads.len() && reads[ir].0 <= t1 {
                let a = ((reads[ir].0 - t) / phys::STEP_S).clamp(0.0, 1.0);
                out.q[reads[ir].1] = Some(std::array::from_fn(|k| prev[k] + a * (q[k] - prev[k])));
                ir += 1;
            }
            prev = q;
            // 검사(명령 한 번 = 10 단계마다): 구동기 힘, 책상 접촉, 몸체 높이
            if step % 10 == 0 {
                let f = w.actuator_force();
                for k in 0..6 {
                    if f[idx.u[k]].abs() / lim[k] > out.force_frac[k] {
                        out.force_frac[k] = f[idx.u[k]].abs() / lim[k];
                        out.force_t[k] = t1;
                    }
                }
                if w.contacts().iter().any(|c| (c.geom[0] == desk && gb[c.geom[1]] != 0) || (c.geom[1] == desk && gb[c.geom[0]] != 0)) {
                    out.desk_hit.push(t1);
                }
                for &b in &bodies {
                    out.min_clear = out.min_clear.min(w.body_pose(b).0[2] - kin::DESK_Z);
                }
            }
            if t1 > t_end + phys::STEP_S {
                break;
            }
        }
        Ok(out)
    }
}

/// 관절마다 차이(시뮬 − 실물, rad): 읽은 줄만, 집게는 실행기가 놓아 둔 줄만
fn residuals(b: &Bench, tr: &Trace, rp: &Replay) -> [Vec<f64>; 6] {
    let mut r: [Vec<f64>; 6] = Default::default();
    for (row, q) in tr.rows.iter().zip(&rp.q) {
        if let (Some(rd), Some(q)) = (row.read, q) {
            let m = b.model(&rd);
            for k in 0..6 {
                if k < 5 || row.grip_free {
                    r[k].push(q[k] - m[k]);
                }
            }
        }
    }
    r
}

fn rms(v: &[f64]) -> f64 {
    if v.is_empty() { 0.0 } else { (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt() }
}

/// 여러 기록을 한꺼번에(병렬) 다시 돌린 관절마다 차이(기록을 이어 붙임)
fn residuals_all(b: &Bench, d: &Dyn, trs: &[Trace]) -> Result<[Vec<f64>; 6], String> {
    let parts: Vec<[Vec<f64>; 6]> = trs.par_iter().map(|t| b.replay(d, t).map(|rp| residuals(b, t, &rp))).collect::<Result<_, _>>()?;
    Ok(join(parts))
}

fn join(parts: Vec<[Vec<f64>; 6]>) -> [Vec<f64>; 6] {
    let mut out: [Vec<f64>; 6] = Default::default();
    for p in parts {
        for k in 0..6 {
            out[k].extend_from_slice(&p[k]);
        }
    }
    out
}

// ------------------------------------------------------------------ 맞추기(MAP 레벤버그–마쿼트)

/// 매개변수 하나의 좌표: 양수 값(kp · kv · frictionloss · armature · creep)은 로그, 지연 · 데드밴드 · 유격은 그대로.
/// (아래 한계, 위 한계, 사전 표준편차(좌표 단위), 유한 차분 걸음, 로그 좌표, 맞추나).
/// 유격은 맞추지 않고 사전값에 둔다: 엔코더가 출력축에 있어 유격은 힘 방향이 바뀔 때 모터가 건너는 2–4 ms 의 힘 끊김뿐이라
/// 50 Hz 엔코더 기록에 틱 반올림보다 작게 남는다(docs/sysid.md 'Backlash').
/// 멈춤 흐름(creep)은 로그 좌표로 사전(MuJoCo 기본 0.11) ×/÷ 10, 짐 몫 마찰(friction_load)은 0–0.6(사전 표준편차 0.15).
const SPACE: [(f64, f64, f64, f64, bool, bool); NP] = [
    (3.0, 300.0, 1.386, 0.05, true, true),
    (0.001, 5.0, 1.386, 0.10, true, true),
    (0.002, 2.0, 1.386, 0.08, true, true),
    (0.0005, 0.3, 1.386, 0.10, true, true),
    (0.0, 0.15, 0.04, 0.004, false, true),
    (0.0, 0.03, 0.0015, 0.0006, false, true),
    (0.0, 0.035, 0.01, 0.0015, false, false),
    (1e-4, 0.5, 2.303, 0.2, true, true),
    (0.0, 0.6, 0.15, 0.02, false, true),
];
/// 관절 하나의 매개변수 수
const NP: usize = KEYS.len();

fn to_z(d: &Dyn) -> Vec<f64> {
    let mut z = Vec::with_capacity(6 * NP);
    for j in &d.j {
        for (p, s) in SPACE.iter().enumerate() {
            let v = j.get(p).clamp(s.0, s.1);
            z.push(if s.4 { v.ln() } else { v });
        }
    }
    z
}

fn clamp_z(z: &mut [f64]) {
    for (i, x) in z.iter_mut().enumerate() {
        let s = SPACE[i % NP];
        *x = if s.4 { x.clamp(s.0.ln(), s.1.ln()) } else { x.clamp(s.0, s.1) };
    }
}

fn from_z(z: &[f64], lim: [f64; 6]) -> Dyn {
    let mut d = Dyn { j: [JointDyn::default(); 6], limit: lim };
    for k in 0..6 {
        for p in 0..NP {
            let x = z[NP * k + p];
            d.j[k].set(p, if SPACE[p].4 { x.exp() } else { x });
        }
    }
    d
}

/// 관절마다 차이의 이웃 상관으로 본 실효 표본 비율 τ = (1 + ρ) / (1 − ρ)(ρ = 이웃 상관, 0–0.98)
fn tau(r: &[f64]) -> f64 {
    if r.len() < 3 {
        return 1.0;
    }
    let m = r.iter().sum::<f64>() / r.len() as f64;
    let (mut num, mut den) = (0.0, 0.0);
    for i in 0..r.len() {
        den += (r[i] - m).powi(2);
        if i > 0 {
            num += (r[i] - m) * (r[i - 1] - m);
        }
    }
    let rho = if den > 0.0 { (num / den).clamp(0.0, 0.98) } else { 0.0 };
    (1.0 + rho) / (1.0 - rho)
}

/// 대칭 양의 정부호 n×n 풀기(촐레스키). a 는 행 우선
fn solve_spd(a: &[f64], b: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let s: f64 = a[i * n + j] - (0..j).map(|k| l[i * n + k] * l[j * n + k]).sum::<f64>();
            if i == j {
                if s <= 0.0 {
                    return None;
                }
                l[i * n + i] = s.sqrt();
            } else {
                l[i * n + j] = s / l[j * n + j];
            }
        }
    }
    let mut y = vec![0.0; n];
    for i in 0..n {
        y[i] = (b[i] - (0..i).map(|k| l[i * n + k] * y[k]).sum::<f64>()) / l[i * n + i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        x[i] = (y[i] - (i + 1..n).map(|k| l[k * n + i] * x[k]).sum::<f64>()) / l[i * n + i];
    }
    Some(x)
}

/// 움직임에만 드러나는 매개변수(kv · armature · latency_s): 움직임 중 읽기가 MOTION_MIN 줄 넘는 관절만 맞춘다
const DYNAMIC: [usize; 3] = [1, 3, 4];
const MOTION_MIN: usize = 100;
/// 명령이 바뀐 뒤 이 시간 안의 읽기 = 움직임 중 읽기(s)
const MOTION_WINDOW: f64 = 0.5;

/// 관절마다 (움직임 중 읽기 수, 명령이 바뀐 수): 그 관절 명령이 1 틱 넘게 바뀐 뒤 MOTION_WINDOW 안에 읽은 줄
fn motion_reads(trs: &[Trace]) -> ([usize; 6], [usize; 6]) {
    let (mut n, mut moved) = ([0usize; 6], [0usize; 6]);
    for tr in trs {
        let mut last = [f64::NEG_INFINITY; 6];
        for (i, r) in tr.rows.iter().enumerate() {
            if i > 0 {
                for k in 0..6 {
                    if (r.cmd[k] - tr.rows[i - 1].cmd[k]).abs() > 1.0 {
                        last[k] = r.tc;
                        moved[k] += 1;
                    }
                }
            }
            if r.read.is_some() {
                for k in 0..6 {
                    n[k] += (r.tr - last[k] <= MOTION_WINDOW && (k < 5 || r.grip_free)) as usize;
                }
            }
        }
    }
    (n, moved)
}

/// 맞추는 매개변수(관절 × NP 번호): 유격 빼고, 명령이 한 번도 바뀌지 않은 관절은 모두 빼고, 움직임 중 읽기가 모자란 관절의 kv · armature · latency_s 빼고
fn active(motion: &[usize; 6], moved: &[usize; 6]) -> Vec<usize> {
    (0..6 * NP).filter(|&i| SPACE[i % NP].5 && moved[i / NP] > 0 && (!DYNAMIC.contains(&(i % NP)) || motion[i / NP] >= MOTION_MIN)).collect()
}

/// 사전값: 지금 모델, 데드밴드는 기록 첫 줄의 펌웨어 레지스터(정수 틱 비교 |오차| ≤ 레지스터 → 연속 각으로 레지스터 + 0.5 틱)
pub fn prior_for(current: &Dyn, trs: &[Trace]) -> Dyn {
    let mut d = *current;
    if let Some(reg) = trs.iter().find_map(|t| t.dead_reg) {
        for k in 0..6 {
            d.j[k].deadband_rad = (reg[k] + 0.5) * TICK;
        }
    }
    d
}

/// 매개변수 하나를 맞췄나: "fitted", 맞추지 않는 유격 "fixed", 움직임(중 읽기)이 모자라 사전값에 둔 "no-motion"
fn status(i: usize, act: &[usize]) -> &'static str {
    if !SPACE[i % NP].5 {
        "fixed"
    } else if !act.contains(&i) {
        "no-motion"
    } else {
        "fitted"
    }
}

/// 맞춘 결과
pub struct Fit {
    pub d: Dyn,
    /// 관절마다 RMSE(rad): 시작 모델 · 맞춘 모델
    pub rmse0: [f64; 6],
    pub rmse: [f64; 6],
    /// 매개변수마다(관절 × NP) 국소 사후 표준편차(좌표 단위: 로그 값은 비율, 마지막 자코비안의 가우스–뉴턴 근사)와 status
    pub sd: Vec<f64>,
    pub status: Vec<&'static str>,
    pub iters: usize,
}

/// 데이터 항(관절마다 차이² × 무게)의 합 + 사전 항((z − z0) / 사전 표준편차)²
fn objective(r: &[Vec<f64>; 6], w: &[f64; 6], z: &[f64], z0: &[f64]) -> f64 {
    let data: f64 = (0..6).map(|k| r[k].iter().map(|x| x * x).sum::<f64>() * w[k]).sum();
    let prior: f64 = z.iter().zip(z0).enumerate().map(|(i, (a, b))| ((a - b) / SPACE[i % NP].2).powi(2)).sum();
    data + prior
}

/// 정규 방정식(맞추는 매개변수만): A = Jᵀ W J + P, g = Jᵀ W r + P (z − z0). jac[c][k] = 열 c 의 관절 k 차이 미분
fn normal(jac: &[[Vec<f64>; 6]], r: &[Vec<f64>; 6], w: &[f64; 6], act: &[usize], z: &[f64], z0: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let m = act.len();
    let mut a = vec![0.0; m * m];
    let mut g = vec![0.0; m];
    for c in 0..m {
        for e in c..m {
            let s: f64 = (0..6).map(|k| w[k] * jac[c][k].iter().zip(&jac[e][k]).map(|(x, y)| x * y).sum::<f64>()).sum();
            a[c * m + e] = s;
            a[e * m + c] = s;
        }
        let ps = SPACE[act[c] % NP].2.powi(2);
        g[c] = (0..6).map(|k| w[k] * jac[c][k].iter().zip(&r[k]).map(|(x, y)| x * y).sum::<f64>()).sum::<f64>() + (z[act[c]] - z0[act[c]]) / ps;
        a[c * m + c] += 1.0 / ps;
    }
    (a, g)
}

pub fn fit(b: &Bench, trs: &[Trace], prior: &Dyn, log: bool) -> Result<Fit, String> {
    let z0 = to_z(prior);
    let (motion, moved) = motion_reads(trs);
    let act = active(&motion, &moved);
    let m = act.len();
    if log {
        eprintln!("sysid: 읽기 {} 줄, 움직임 중 읽기 {motion:?}, 맞추는 매개변수 {m} 개", trs.iter().map(|t| t.n_read()).sum::<usize>());
    }
    let r0 = residuals_all(b, prior, trs)?;
    let rmse0: [f64; 6] = std::array::from_fn(|k| rms(&r0[k]));
    // 1. 지연 격자(0–120 ms): 지연을 맞추는 관절은 가장 작은 RMSE 의 지연에서 시작(지연은 비용에 국소 최소가 많다)
    let grid: Vec<f64> = (0..=8).map(|i| i as f64 * 0.015).collect();
    let lat_fit = act.iter().any(|i| i % NP == 4);
    let rg: Vec<[Vec<f64>; 6]> = grid
        .par_iter()
        .filter(|_| lat_fit)
        .map(|&l| {
            let mut d = *prior;
            d.j.iter_mut().for_each(|j| j.latency_s = l);
            residuals_all(b, &d, trs)
        })
        .collect::<Result<_, _>>()?;
    let mut z = z0.clone();
    for k in (0..6).filter(|k| act.contains(&(NP * k + 4))) {
        let best = (0..grid.len()).min_by(|&a, &c| rms(&rg[a][k]).total_cmp(&rms(&rg[c][k]))).unwrap_or(0);
        z[NP * k + 4] = grid[best];
    }
    if log && lat_fit {
        eprintln!("sysid: 지연 격자 → {:?} ms", (0..6).map(|k| (z[NP * k + 4] * 1000.0).round()).collect::<Vec<_>>());
    }
    // 2. 레벤버그–마쿼트: 반복마다 기본 + 매개변수마다 유한 차분(병렬, 다른 관절에 미치는 영향까지 전체 자코비안), 그다음 λ 세 가지(병렬)
    let (mut lambda, mut iters, mut stall) = (1e-2, 0, 0);
    let (mut jac, mut wts, mut r): (Vec<[Vec<f64>; 6]>, [f64; 6], [Vec<f64>; 6]) = (vec![], [0.0; 6], Default::default());
    for it in 0..60 {
        iters = it + 1;
        let mut cands: Vec<Vec<f64>> = vec![z.clone()];
        for &p in &act {
            let mut zp = z.clone();
            let h = SPACE[p % NP].3;
            zp[p] += h;
            clamp_z(&mut zp);
            // 위 한계에 붙어 있으면 아래로
            if zp[p] == z[p] {
                zp[p] -= h;
                clamp_z(&mut zp);
            }
            cands.push(zp);
        }
        let res: Vec<[Vec<f64>; 6]> = cands.par_iter().map(|c| residuals_all(b, &from_z(c, prior.limit), trs)).collect::<Result<_, _>>()?;
        r = res[0].clone();
        // 무게: 관절마다 1 / (RMSE² · τ)(RMSE 바닥 0.5 틱, τ = 이웃 상관으로 준 실효 표본 비율)
        wts = std::array::from_fn(|k| 1.0 / (rms(&r[k]).max(0.5 * TICK).powi(2) * tau(&r[k])));
        let f0 = objective(&r, &wts, &z, &z0);
        jac = (0..m)
            .map(|c| {
                let dz = cands[c + 1][act[c]] - z[act[c]];
                std::array::from_fn(|k| res[c + 1][k].iter().zip(&r[k]).map(|(x, y)| (x - y) / dz).collect())
            })
            .collect();
        let (a, g) = normal(&jac, &r, &wts, &act, &z, &z0);
        let props: Vec<(f64, Vec<f64>)> = [lambda * 0.1, lambda, lambda * 10.0]
            .iter()
            .filter_map(|&l| {
                let mut al = a.clone();
                for c in 0..m {
                    al[c * m + c] *= 1.0 + l;
                }
                let dz = solve_spd(&al, &g, m)?;
                let mut zn = z.clone();
                for c in 0..m {
                    zn[act[c]] -= dz[c];
                }
                clamp_z(&mut zn);
                Some((l, zn))
            })
            .collect();
        let pres: Vec<(f64, f64, Vec<f64>)> = props
            .par_iter()
            .map(|(l, zn)| residuals_all(b, &from_z(zn, prior.limit), trs).map(|rr| (*l, objective(&rr, &wts, zn, &z0), zn.clone())))
            .collect::<Result<_, _>>()?;
        let best = pres.iter().min_by(|x, y| x.1.total_cmp(&y.1)).ok_or("LM 제안 없음")?;
        if log {
            eprintln!("sysid: 반복 {iters} 목적 {f0:.1} → {:.1} (λ {:.0e}) RMSE {:?} 틱", best.1, best.0, (0..6).map(|k| (rms(&r[k]) / TICK * 100.0).round() / 100.0).collect::<Vec<_>>());
        }
        if best.1 < f0 {
            // 목적은 χ² 단위(무게 = 1/분산): 1 보다 작게 줄면 의미 없는 개선
            stall = if f0 - best.1 < 1.0 { stall + 1 } else { 0 };
            z = best.2.clone();
            lambda = (best.0 * 0.3).max(1e-6);
        } else {
            // 세 제안이 모두 나빴다: 다음 제안은 그 위 구간(10λ–1000λ)
            lambda = (lambda * 100.0).min(1e6);
            stall += 1;
        }
        if stall >= 3 {
            break;
        }
    }
    // 끝 모델의 RMSE 와 사후 표준편차(마지막 자코비안: 공분산 = (Jᵀ W J + P)⁻¹ 의 대각)
    let d = from_z(&z, prior.limit);
    let rf = residuals_all(b, &d, trs)?;
    let (a, _) = normal(&jac, &r, &wts, &act, &z, &z0);
    let mut sd: Vec<f64> = (0..6 * NP).map(|i| SPACE[i % NP].2).collect();
    for c in 0..m {
        let mut e = vec![0.0; m];
        e[c] = 1.0;
        if let Some(x) = solve_spd(&a, &e, m) {
            sd[act[c]] = x[c].max(0.0).sqrt();
        }
    }
    let status = (0..6 * NP).map(|i| status(i, &act)).collect();
    Ok(Fit { d, rmse0, rmse: std::array::from_fn(|k| rms(&rf[k])), sd, status, iters })
}

// ------------------------------------------------------------------ 속도 계획 맞추기

/// 관절마다 손실: 기록 갈래(정책 · 키 동작) × 빈손의 빠르기 갈래(멈춤 · 느림 · 빠름)마다 후버 손실(틱², 문턱 HUBER)의 평균을 더한 것.
/// 갈래마다 같은 무게라 드문 빠른 움직임도, 흔한 느린 움직임도 묻히지 않는다. 후버: 책상 · 물체에 막힌 몇 줄이 값을 끌고 가지 않게
const HUBER: f64 = 15.0;
fn plan_loss(b: &Bench, w: &Shared, d: &Dyn, trs: &[Trace], paces: &[Vec<usize>], r: &Response) -> Result<[f64; 6], String> {
    let reps: Vec<Replay> = trs.par_iter().map(|t| b.replay_in(w.copy()?, d, t, Some(*r))).collect::<Result<_, _>>()?;
    let mut sum = [[(0.0, 0usize); 6]; 6];
    for ((tr, rp), pc) in trs.iter().zip(&reps).zip(paces) {
        for ((row, q), p) in tr.rows.iter().zip(&rp.q).zip(pc).filter(|x| *x.1 < 3) {
            let (Some(rd), Some(q)) = (row.read, q) else { continue };
            let m = b.model(&rd);
            for k in 0..6 {
                let e = ((q[k] - m[k]) / TICK).abs();
                let s = &mut sum[p + 3 * usize::from(tr.stream)][k];
                *s = (s.0 + if e < HUBER { e * e } else { HUBER * (2.0 * e - HUBER) }, s.1 + 1);
            }
        }
    }
    Ok(std::array::from_fn(|k| sum.iter().map(|g| g[k].0 / g[k].1.max(1) as f64).sum()))
}

/// 속도 계획의 값을 맞춘다: 관절마다 늦음(5 ms 칸) · 가속 · dead · kv 를 한 걸음씩 옮겨 보고 나아지면 그쪽으로(모든 관절을 한 번의 다시 돌리기로 함께),
/// 나아지지 않으면 걸음을 반으로
fn fit_plan(b: &Bench, d: &Dyn, trs: &[Trace]) -> Result<(Response, [f64; 6]), String> {
    let paces: Vec<Vec<usize>> = trs.iter().map(|t| (0..t.rows.len()).map(|i| pace(t, i)).collect()).collect();
    let mut best = Response { late: [2; 6], acc: [6000.0; 6], dead: [2.0; 6], kv: [0.3; 6] };
    let w = b.world(d)?;
    let mut loss = plan_loss(b, &w, d, trs, &paces, &best)?;
    // 늦음은 먼저 격자로(0–150 ms): 집게는 100 ms 넘게 늦어 한 걸음씩으로는 오래 걸린다
    for late in (0..=30).step_by(3) {
        let r = Response { late: [late; 6], ..best };
        let l = plan_loss(b, &w, d, trs, &paces, &r)?;
        for k in 0..6 {
            if l[k] < loss[k] {
                (best.late[k], loss[k]) = (late, l[k]);
            }
        }
    }
    let mut size = [1.0f64; 6];
    for round in 0..40 {
        let moved = |r: &mut Response, k: usize, c: usize, s: f64| match c {
            0 => r.late[k] = (r.late[k] as f64 + s.signum() * (3.0 * s.abs()).ceil()).clamp(0.0, 40.0) as usize,
            1 => r.acc[k] = (r.acc[k] * (0.4 * s).exp()).clamp(500.0, 60000.0),
            2 => r.dead[k] = (r.dead[k] + 3.0 * s).clamp(0.0, 30.0),
            _ => r.kv[k] = (r.kv[k] + 0.6 * s).clamp(0.0, 4.0),
        };
        let mut better = [false; 6];
        for c in 0..4 {
            for sign in [1.0, -1.0] {
                let mut r = best;
                (0..6).for_each(|k| moved(&mut r, k, c, sign * size[k]));
                let l = plan_loss(b, &w, d, trs, &paces, &r)?;
                for k in 0..6 {
                    if l[k] >= loss[k] * 0.998 {
                        continue;
                    }
                    (best.late[k], best.acc[k], best.dead[k], best.kv[k]) = (r.late[k], r.acc[k], r.dead[k], r.kv[k]);
                    (loss[k], better[k]) = (l[k], true);
                }
            }
        }
        // 다른 관절이 함께 옮겨 간 뒤의 손실로 다시 잰다
        loss = plan_loss(b, &w, d, trs, &paces, &best)?;
        eprintln!("sysid response: {round} 손실 {:?} {}", loss.map(r2), best.to_json());
        (0..6).filter(|&k| !better[k]).for_each(|k| size[k] /= 2.0);
        if size.iter().all(|&s| s < 0.05) {
            break;
        }
    }
    Ok((best, loss))
}

// ------------------------------------------------------------------ 들뜸 프로그램

/// 들뜸 프로그램(모델 각 rad, 키 = (앞 키에서 걸리는 초, 자세 6)): 쉬는 자세 → 들기 → 세 자세(중력 짐 다름)에서 계단 · 멈춤,
/// 가운데 자세에서 관절마다 느린 · 빠른 움직임 · 방향 바꿈, 허공에서 집게 열고 닫기 → 들기 → 쉬는 자세
fn excitation(b: &Bench) -> Vec<(f64, [f64; 6])> {
    let d2r = |x: f64| x.to_radians();
    let rest = b.model(&source::REST);
    let pose = |deg: [f64; 5], g: f64| -> [f64; 6] { [d2r(deg[0]), d2r(deg[1]), d2r(deg[2]), d2r(deg[3]), d2r(deg[4]), g] };
    let g_rest = rest[5];
    let rise = pose(START_DEG, g_rest);
    // 중력 짐이 다른 세 자세(모델 도): 높이 접음 · 앞으로 반쯤 · 앞으로 뻗음
    let anchors = [pose([0.0, -60.0, 45.0, 75.0, 0.0], g_rest), pose([0.0, -35.0, 15.0, 80.0, 0.0], g_rest), pose([0.0, -25.0, -5.0, 85.0, 0.0], g_rest)];
    let mut ks: Vec<(f64, [f64; 6])> = vec![(1.0, rest), (3.0, rise), (1.0, rise)];
    let at = |a: &[f64; 6], j: usize, deg: f64| -> [f64; 6] {
        let mut q = *a;
        q[j] += d2r(deg);
        q
    };
    // 계단: +1.2° · 0 · −1.2° · 0 (0.2 s 에, 1 s 멈춤): 멈춤마다 위 · 아래에서 다가간 정지 오차
    let steps = |ks: &mut Vec<(f64, [f64; 6])>, a: &[f64; 6], j: usize| {
        for s in [1.2, 0.0, -1.2, 0.0] {
            ks.push((0.2, at(a, j, s)));
            ks.push((1.0, at(a, j, s)));
        }
    };
    for (i, a) in anchors.iter().enumerate() {
        ks.push((2.5, *a));
        ks.push((1.5, *a));
        for j in 1..4 {
            steps(&mut ks, a, j);
        }
        if i == 1 {
            for j in 0..5 {
                if j == 0 || j == 4 {
                    steps(&mut ks, a, j);
                }
                // 느리게: +12° 2 s, −12° 4 s(방향 바꿈), 0 2 s
                for (dt, s) in [(2.0, 12.0), (0.5, 12.0), (4.0, -12.0), (0.5, -12.0), (2.0, 0.0), (0.5, 0.0)] {
                    ks.push((dt, at(a, j, s)));
                }
                // 빠르게: ±6° 0.7 s
                for (dt, s) in [(0.7, 6.0), (0.6, 6.0), (1.4, -6.0), (0.6, -6.0), (0.7, 0.0), (0.6, 0.0)] {
                    ks.push((dt, at(a, j, s)));
                }
                // 방향 바꿈: ±1.5° 0.8 s 씩 네 번
                for s in [1.5, -1.5, 1.5, -1.5, 0.0] {
                    ks.push((0.8, at(a, j, s)));
                }
                ks.push((0.8, *a));
            }
        }
    }
    // 집게(허공, 첫 자세): 계단, 느리게 열고 닫기, 빠르게(닫는 끝 5°: 두 턱이 닿지 않게)
    let a = anchors[0];
    let gq = |deg: f64| -> [f64; 6] {
        let mut q = a;
        q[5] = d2r(deg);
        q
    };
    ks.push((2.5, a));
    for (dt, g) in [(0.8, 20.0), (1.0, 20.0), (0.1, 24.0), (1.0, 24.0), (0.1, 20.0), (1.0, 20.0), (2.0, 60.0), (1.0, 60.0), (2.0, 5.0), (1.0, 5.0), (0.4, 40.0), (0.8, 40.0), (0.4, 5.0), (0.8, 5.0)] {
        ks.push((dt, gq(g)));
    }
    ks.push((1.0, a));
    ks.push((2.5, rise));
    ks.push((0.5, rise));
    ks.push((3.0, rest));
    ks
}

/// 프로그램 → 7757 키(누적 시각 s, 틱 6)
fn to_keys(b: &Bench, prog: &[(f64, [f64; 6])]) -> Vec<(f64, [f64; 6])> {
    let mut t = 0.0;
    prog.iter()
        .map(|(dt, q)| {
            t += dt;
            ((t * 1000.0).round() / 1000.0, kin::ticks_from_model(&b.robot.joint_offset, q).map(|x| x.round()))
        })
        .collect()
}

/// 결정적 의사 난수(0–1, 선형 합동)
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// 서버가 키를 돌리듯 명령 줄(주기 period + 0–jitter s, 명령 뒤 read_lag s 에 읽음)과 끝 정착 1 s. read 는 비움
fn command_rows(start: &[f64; 6], keys: &[(f64, [f64; 6])], period: f64, jitter: f64, read_lag: f64) -> Vec<Row> {
    let t_end = keys.last().map_or(0.0, |k| k.0) + motion::TAIL + 1.0;
    let mut rng = Lcg(7);
    let mut rows = vec![];
    let mut tc = 0.0;
    while tc <= t_end {
        rows.push(Row { tc, cmd: motion::goal_at(start, keys, tc).map(|x| x.round().clamp(0.0, 4095.0)), tr: tc + read_lag, read: None, grip_free: true });
        tc += period + jitter * rng.next();
    }
    rows
}

/// 자기 충돌: 팔 충돌 geom 끼리도 닿게 한 세계에서 프로그램 자세마다(부모–자식 몸체는 MuJoCo 가 거른다) 닿은 몸체 쌍
fn self_contacts(b: &Bench, d: &Dyn, qs: &[[f64; 6]]) -> Result<Vec<(String, String)>, String> {
    let t = d.apply(&b.base)?.replace("<geom group=\"3\" contype=\"1\" conaffinity=\"0\"/>", "<geom group=\"3\" contype=\"1\" conaffinity=\"1\"/>");
    let mut w = phys::arm_world(&t, &b.robot_xml)?;
    let idx = phys::ArmIdx::of(&w)?;
    let desk = w.id(phys::Kind::Geom, "desk").ok_or("책상 geom")?;
    let gb = w.geom_bodies();
    let mut out = vec![];
    for q in qs {
        let mut qp = w.qpos();
        for k in 0..6 {
            qp[idx.q[k]] = q[k];
        }
        w.set_state(Some(&qp), None, None);
        w.forward();
        for c in w.contacts() {
            if c.geom[0] != desk && c.geom[1] != desk && gb[c.geom[0]] != 0 && gb[c.geom[1]] != 0 && c.dist < 0.0 {
                let names = |g: usize| body_name(&w, gb[g]);
                let p = (names(c.geom[0]), names(c.geom[1]));
                if !out.contains(&p) {
                    out.push(p);
                }
            }
        }
    }
    Ok(out)
}

fn body_name(w: &phys::World, b: usize) -> String {
    crate::drive::name_of(w.ptr(), 0, b)
}

/// 서버 충돌 정지 문턱(servo.rs): 목표–실제 80 틱, 부하 600/1000
const STOP_ERR_TICKS: f64 = 80.0;
/// 시뮬 힘 / 힘 한계의 상한: 서버 부하 문턱 0.6 에서 움직일 때의 역기전력 몫(부하 = PWM 듀티)을 남긴다
const STOP_LOAD_FRAC: f64 = 0.45;
/// 팔 몸체 원점의 책상 위 높이 하한(m)
const MIN_CLEAR: f64 = 0.06;

/// 프로그램을 물리로 돌려 본 검사: 책상 접촉 · 자기 충돌 · 높이 · 추종 오차 · 힘. 반환 (통과, 보고)
fn check_plan(b: &Bench, keys: &[(f64, [f64; 6])]) -> Result<(bool, Value), String> {
    let d = b.current()?;
    let start = source::REST;
    let mut tr = Trace { name: "plan".into(), start, rows: command_rows(&start, keys, 0.02, 0.0, 0.0), dead_reg: None, set: FREE, ease: 1.0, stream: false };
    // 읽기 칸: 명령마다 시뮬 자세(추종 오차를 재려고)
    tr.rows.iter_mut().for_each(|r| r.read = Some(r.cmd));
    let rp = b.replay(&d, &tr)?;
    let (mut err, mut err_t) = ([0.0f64; 6], [0.0f64; 6]);
    for (row, q) in tr.rows.iter().zip(&rp.q) {
        if let Some(q) = q {
            let m = b.model(&row.cmd);
            for k in 0..6 {
                if (q[k] - m[k]).abs() > err[k] {
                    err[k] = (q[k] - m[k]).abs();
                    err_t[k] = row.tc;
                }
            }
        }
    }
    let poses: Vec<[f64; 6]> = keys.iter().map(|k| b.model(&k.1)).collect();
    // 쉬는 자세(처음 · 끝 키)는 접힌 자세라 원래 닿아 있는 쌍이 있을 수 있다(보고만). 검사는 그 사이 키 자세
    let rest_pairs = self_contacts(b, &d, &[b.model(&source::REST)])?;
    let selfc = self_contacts(b, &d, &poses[1..poses.len().saturating_sub(1)])?;
    let err_ticks = err.map(|e| e / TICK);
    // 쉬는 자세는 책상 · 자기 몸에 기대어 있다: 쉬는 자세와 잇는 구간(처음 두 키까지 · 마지막 두 키부터) 밖에서만 본다
    let (t_a, t_b) = (keys.get(1).map_or(0.0, |k| k.0), keys.get(keys.len().saturating_sub(2)).map_or(0.0, |k| k.0));
    let desk: Vec<f64> = rp.desk_hit.iter().copied().filter(|&t| t > t_a && t < t_b).collect();
    let ok = desk.is_empty() && selfc.is_empty() && rp.min_clear >= MIN_CLEAR && err_ticks[..5].iter().all(|&e| e < 0.75 * STOP_ERR_TICKS) && rp.force_frac[..5].iter().all(|&f| f < STOP_LOAD_FRAC);
    let rep = json!({
        "ok": ok,
        "seconds": keys.last().map_or(0.0, |k| k.0),
        "keys": keys.len(),
        "desk_contact_s": desk.iter().map(|&t| r1(t)).collect::<Vec<_>>(),
        "self_contact": selfc.iter().map(|(a, c)| format!("{a}/{c}")).collect::<Vec<_>>(),
        "rest_pose_contacts": rest_pairs.iter().map(|(a, c)| format!("{a}/{c}")).collect::<Vec<_>>(),
        "min_body_height_above_desk_mm": (rp.min_clear * 1000.0).round(),
        "max_tracking_error_ticks": err_ticks.map(|e| e.round()),
        "max_tracking_error_at_s": err_t.map(r1),
        "max_force_over_limit": rp.force_frac.map(|f| (f * 100.0).round() / 100.0),
        "max_force_at_s": rp.force_t.map(r1),
        "limits": {"tracking_error_ticks": 0.75 * STOP_ERR_TICKS, "force_over_limit": STOP_LOAD_FRAC, "min_body_height_mm": MIN_CLEAR * 1000.0},
    });
    Ok((ok, rep))
}

// ------------------------------------------------------------------ 보고

/// 멈춤 중 흐름(틱): 명령이 1 s 넘게 그대로인 구간마다 0.2 s 뒤 → 끝 사이 읽은 틱 변화(관절마다 절댓값 평균), 실물 · 시뮬
fn creep(b: &Bench, tr: &Trace, rp: &Replay) -> ([f64; 6], [f64; 6]) {
    let (mut real_c, mut sim_c, mut n) = ([0.0; 6], [0.0; 6], [0usize; 6]);
    let mut i = 0;
    while i < tr.rows.len() {
        let mut j = i;
        while j + 1 < tr.rows.len() && tr.rows[j + 1].cmd == tr.rows[i].cmd {
            j += 1;
        }
        if tr.rows[j].tc - tr.rows[i].tc >= 1.0 {
            let t_a = tr.rows[i].tc + 0.2;
            let a = (i..=j).find(|&x| tr.rows[x].tc >= t_a && tr.rows[x].read.is_some());
            let e = (i..=j).rev().find(|&x| tr.rows[x].read.is_some());
            if let (Some(a), Some(e)) = (a, e) {
                if let (Some(ra), Some(re), Some(sa), Some(se)) = (tr.rows[a].read, tr.rows[e].read, rp.q[a], rp.q[e]) {
                    let (ma, me) = (b.model(&ra), b.model(&re));
                    for k in 0..6 {
                        if k < 5 || (tr.rows[a].grip_free && tr.rows[e].grip_free) {
                            real_c[k] += (me[k] - ma[k]).abs() / TICK;
                            sim_c[k] += (se[k] - sa[k]).abs() / TICK;
                            n[k] += 1;
                        }
                    }
                }
            }
        }
        i = j + 1;
    }
    (std::array::from_fn(|k| real_c[k] / n[k].max(1) as f64), std::array::from_fn(|k| sim_c[k] / n[k].max(1) as f64))
}

fn r1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

fn r2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

/// 읽은 줄의 갈래: 빈손이면 빠르기(앞뒤 0.1 s 동안 팔 관절 명령이 가장 많이 바뀐 만큼, 틱/s), 집게가 닫거나 쥔 동안은 holding(다시 돌리기에는 물체가 없고, 무게만 --held 로 준다)
const PACE: [&str; 4] = ["still", "slow", "fast", "holding"];
fn pace(tr: &Trace, i: usize) -> usize {
    if !tr.rows[i].grip_free {
        return 3;
    }
    let t = tr.rows[i].tr;
    let a = tr.rows[..=i].iter().rposition(|r| r.tc <= t - 0.1).unwrap_or(0);
    let b = tr.rows[i..].iter().position(|r| r.tc >= t + 0.1).map_or(tr.rows.len() - 1, |k| i + k);
    let v = (0..5).map(|k| (tr.rows[b].cmd[k] - tr.rows[a].cmd[k]).abs()).fold(0.0, f64::max) / (tr.rows[b].tc - tr.rows[a].tc).max(0.02);
    if v < 20.0 { 0 } else if v < FAST { 1 } else { 2 }
}
/// 패드 기준점(TCP)에서 접근 축으로 손끝까지(m)
const TIP: f64 = 0.006;
/// 이보다 빠른 명령(틱/s)이 fast
const FAST: f64 = 300.0;

/// 빠르기 갈래마다 읽은 줄 수, 관절마다 RMSE(틱), 손끝 오차(실물 각과 시뮬 각의 FK 가 떨어진 거리)의 RMS · 가운데값(mm)
fn by_pace(b: &Bench, trs: &[Trace], reps: &[Replay]) -> Value {
    let mut sq = [[(0.0, 0usize); 6]; 5];
    let mut tip: [Vec<f64>; 5] = Default::default();
    // robot 은 영점 보정을 FK 에서 더한다: 모델 각을 그대로 받는 팔로
    let arm = b.robot.in_model();
    for (tr, rp) in trs.iter().zip(reps) {
        for (i, (row, q)) in tr.rows.iter().zip(&rp.q).enumerate() {
            let (Some(rd), Some(q)) = (row.read, q) else { continue };
            let m = b.model(&rd);
            let at = |q: &[f64; 6]| { let p = arm.tcp(q); std::array::from_fn(|k| p.p[k] + TIP * p.r[k][0]) };
            let e = kin::norm(kin::sub(at(q), at(&m))) * 1e3;
            for c in [pace(tr, i), 4] {
                tip[c].push(e);
                for k in (0..6).filter(|&k| k < 5 || row.grip_free) {
                    sq[c][k].0 += ((q[k] - m[k]) / TICK).powi(2);
                    sq[c][k].1 += 1;
                }
            }
        }
    }
    let one = |c: usize| {
        let mut t = tip[c].clone();
        t.sort_by(f64::total_cmp);
        json!({"reads": t.len(), "rmse_ticks": sq[c].map(|(s, n)| r1((s / n.max(1) as f64).sqrt())), "tip_rms_mm": r2(rms(&t)), "tip_median_mm": r2(t.get(t.len() / 2).copied().unwrap_or(0.0))})
    };
    json!({PACE[0]: one(0), PACE[1]: one(1), PACE[2]: one(2), PACE[3]: one(3), "all": one(4)})
}

/// 두 모델(로봇 MJCF 값 · 지금 모델 또는 dyn 파일)과, slow 면 지금 모델에 쌍둥이 `--slow` 의 늦음을 더한 것의 관절 RMSE(틱) · 멈춤 흐름
fn check_report(b: &Bench, trs: &[Trace], dyn_file: Option<&Path>, slow: bool, resp: &Path, csv: Option<&Path>) -> Result<Value, String> {
    let other = match dyn_file {
        Some(p) => {
            let mut d = b.mjcf();
            d.apply_file(p)?;
            d
        }
        None => b.current()?,
    };
    let mut models = vec![("mjcf", b.mjcf(), false), (if dyn_file.is_some() { "dyn" } else { "current" }, other, false)];
    if slow {
        models.push(("slow", other, true));
    }
    let mut out = json!({"traces": trs.iter().map(|t| json!({"name": t.name, "reads": t.n_read()})).collect::<Vec<_>>()});
    let mut all = vec![];
    for &(name, d, slow) in &models {
        let w = b.world(&d)?;
        let reps: Vec<Replay> = trs.par_iter().map(|t| b.replay_in(w.copy()?, &d, t, slow.then(|| t.response(resp)).transpose()?)).collect::<Result<_, _>>()?;
        let r = join(trs.iter().zip(&reps).map(|(t, rp)| residuals(b, t, rp)).collect());
        let (mut cr, mut cs) = ([0.0; 6], [0.0; 6]);
        for (t, rp) in trs.iter().zip(&reps) {
            let (a, s) = creep(b, t, rp);
            for k in 0..6 {
                cr[k] += a[k] / trs.len() as f64;
                cs[k] += s[k] / trs.len() as f64;
            }
        }
        out[name] = json!({
            "rmse_ticks": std::array::from_fn::<f64, 6, _>(|k| r1(rms(&r[k]) / TICK)),
            "rmse_deg": std::array::from_fn::<f64, 6, _>(|k| (rms(&r[k]).to_degrees() * 1000.0).round() / 1000.0),
            "hold_creep_ticks": {"real": cr.map(r1), "sim": cs.map(r1)},
            "by_pace": by_pace(b, trs, &reps),
        });
        all.push(reps);
    }
    // 읽은 줄마다 표(관절마다 명령 · 실물 · 두 모델 시뮬, 틱)
    if let Some(p) = csv {
        use std::fmt::Write;
        let mut s = String::from("trace,tr");
        for n in kin::JOINTS {
            let _ = write!(s, ",{n}_cmd,{n}_real");
            for m in &models {
                let _ = write!(s, ",{n}_sim_{}", m.0);
            }
        }
        s.push('\n');
        for (i, t) in trs.iter().enumerate() {
            for (j, row) in t.rows.iter().enumerate() {
                let Some(rd) = row.read else { continue };
                let sim: Vec<[f64; 6]> = all.iter().filter_map(|r| Some(kin::ticks_from_model(&b.robot.joint_offset, &r[i].q[j]?))).collect();
                let _ = write!(s, "{},{:.4}", t.name, row.tr);
                for k in 0..6 {
                    let _ = write!(s, ",{},{}", row.cmd[k], rd[k]);
                    for q in &sim {
                        let _ = write!(s, ",{:.2}", q[k]);
                    }
                }
                s.push('\n');
            }
        }
        std::fs::write(p, s).map_err(|e| format!("{}: {e}", p.display()))?;
    }
    Ok(out)
}

fn fit_json(f: &Fit, trs: &[Trace]) -> Value {
    let joints: serde_json::Map<String, Value> = kin::JOINTS
        .iter()
        .enumerate()
        .map(|(k, n)| {
            let st: serde_json::Map<String, Value> = KEYS.iter().enumerate().map(|(p, key)| (key.to_string(), json!(f.status[NP * k + p]))).collect();
            let sd: serde_json::Map<String, Value> = KEYS.iter().enumerate().map(|(p, key)| (key.to_string(), json!((f.sd[NP * k + p] * 1000.0).round() / 1000.0))).collect();
            (n.to_string(), json!({"rmse_ticks_before": r2(f.rmse0[k] / TICK), "rmse_ticks_after": r2(f.rmse[k] / TICK), "status": st, "sd_local": sd}))
        })
        .collect();
    json!({"traces": trs.iter().map(|t| t.name.clone()).collect::<Vec<_>>(), "reads": trs.iter().map(|t| t.n_read()).sum::<usize>(), "iterations": f.iters, "joints": joints})
}

fn print_fit(prior: &Dyn, f: &Fit, truth: Option<&Dyn>) {
    eprintln!("관절         매개변수        사전      맞춤{}    국소 sd(좌표)  상태", if truth.is_some() { "      정답" } else { "" });
    for k in 0..6 {
        for p in 0..NP {
            let tv = truth.map_or(String::new(), |t| format!(" {:>9.4}", t.j[k].get(p)));
            eprintln!("{:<12} {:<14} {:>9.4} {:>9.4}{tv}  {:>8.3}       {}", kin::JOINTS[k], KEYS[p], prior.j[k].get(p), f.d.j[k].get(p), f.sd[NP * k + p], f.status[NP * k + p]);
        }
        eprintln!("{:<12} RMSE 틱        {:>9.2} {:>9.2}", kin::JOINTS[k], f.rmse0[k] / TICK, f.rmse[k] / TICK);
    }
}

// ------------------------------------------------------------------ 시뮬 기록(맞추개 검증)

/// 알려진 서보 값 truth 로 프로그램을 시뮬에서 돌린 기록: 실물 서버처럼 명령 22–28 ms 마다, 읽기는 명령 6 ms 뒤,
/// 엔코더 잡음(읽기 다섯에 하나 ±1 틱) 뒤 틱으로 반올림
fn synth_trace(b: &Bench, truth: &Dyn, name: &str, keys: &[(f64, [f64; 6])]) -> Result<Trace, String> {
    let start = source::REST;
    let mut tr = Trace { name: name.into(), start, rows: command_rows(&start, keys, 0.022, 0.006, 0.006), dead_reg: None, set: FREE, ease: 1.0, stream: false };
    tr.rows.iter_mut().for_each(|r| r.read = Some(r.cmd));
    let rp = b.replay(truth, &tr)?;
    let mut rng = Lcg(11);
    for (row, q) in tr.rows.iter_mut().zip(&rp.q) {
        row.read = q.map(|q| {
            kin::ticks_from_model(&b.robot.joint_offset, &q).map(|x| {
                let u = rng.next();
                (x + if u < 0.1 { -1.0 } else if u < 0.2 { 1.0 } else { 0.0 }).round()
            })
        });
    }
    Ok(tr)
}

/// 정답 서보 값: 지금 모델에서 관절마다 다르게 옮긴 것(kp ×0.8–1.3, kv ×0.5–2, 마찰 ×0.6–1.5, armature ×0.7–1.6, 지연 15–45 ms, 데드밴드 0.8–3.3 틱, 유격 0.3–1°, 멈춤 흐름 ×0.1–0.5, 짐 몫 마찰 0.05–0.25)
fn synth_truth(prior: &Dyn) -> Dyn {
    let mut d = *prior;
    let f = [
        [1.3, 2.0, 0.7, 1.5, 0.030, 1.7, 0.5, 0.3, 0.05],
        [0.8, 1.6, 1.4, 0.8, 0.020, 2.6, 0.3, 0.1, 0.25],
        [1.2, 0.6, 0.6, 1.6, 0.040, 0.8, 0.8, 0.5, 0.15],
        [0.9, 1.8, 1.5, 0.7, 0.025, 3.3, 1.0, 0.2, 0.2],
        [1.25, 0.5, 0.8, 1.3, 0.045, 2.2, 0.6, 0.4, 0.1],
        [1.1, 1.4, 1.2, 1.2, 0.015, 2.9, 0.4, 0.25, 0.1],
    ];
    for k in 0..6 {
        let j = &mut d.j[k];
        j.kp *= f[k][0];
        j.kv *= f[k][1];
        j.frictionloss *= f[k][2];
        j.armature *= f[k][3];
        j.latency_s = f[k][4];
        j.deadband_rad = f[k][5] * TICK;
        j.backlash_rad = f[k][6].to_radians();
        j.creep *= f[k][7];
        j.friction_load = f[k][8];
    }
    d
}

// ------------------------------------------------------------------ 명령

fn opt(v: &[String], k: &str) -> Option<String> {
    v.iter().position(|x| x == k).and_then(|i| v.get(i + 1)).cloned()
}

fn files(v: &[String]) -> Vec<PathBuf> {
    let mut out = vec![];
    let mut i = 2;
    while i < v.len() {
        if v[i].starts_with("--") {
            i += if v[i] == "--slow" { 1 } else { 2 };
            continue;
        }
        out.push(PathBuf::from(&v[i]));
        i += 1;
    }
    out
}

fn write_json(path: &Path, v: &Value) -> Result<(), String> {
    if let Some(d) = path.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    std::fs::write(path, serde_json::to_string_pretty(v).map_err(|e| e.to_string())? + "\n").map_err(|e| format!("{}: {e}", path.display()))
}

pub fn run(v: &[String], robot_xml: &Path) -> Result<(), String> {
    // 기본 로봇이면 쌍둥이처럼 보정한 받침 높이의 것으로(책상에 닿는 때가 맞게)
    let real = (robot_xml == kin::robot_xml()).then(crate::calib::real_xml);
    let mut b = Bench::new(real.as_deref().unwrap_or(robot_xml))?;
    if let Some(g) = opt(v, "--held") {
        b.held = g.parse::<f64>().ok().filter(|g| (0.0..=1000.0).contains(g)).ok_or("--held <g>: 쥔 물체의 무게(0–1000 g)")? / 1000.0;
    }
    match v.get(1).map(String::as_str) {
        Some("record-plan") => {
            let out = opt(v, "--out").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("data/sysid/plan.json"));
            let keys = to_keys(&b, &excitation(&b));
            let (ok, rep) = check_plan(&b, &keys)?;
            eprintln!("sysid record-plan: 물리 검사 {rep}");
            if !ok {
                let rej = out.with_extension("rejected.json");
                write_json(&rej, &json!({"keys": keys, "check": rep}))?;
                return Err(format!("들뜸 프로그램이 물리 검사를 통과하지 못함(위 보고, 프로그램 {})", rej.display()));
            }
            write_json(&out, &json!({"keys": keys, "torque_off_end": true, "check": rep}))?;
            println!("{}", out.display());
            Ok(())
        }
        Some("fit") => {
            let trs: Vec<Trace> = files(v).iter().map(|p| Trace::load(p)).collect::<Result<_, _>>()?;
            if trs.is_empty() {
                return Err(HELP.into());
            }
            let prior = prior_for(&b.current()?, &trs);
            let f = fit(&b, &trs, &prior, true)?;
            print_fit(&prior, &f, None);
            let out = opt(v, "--out").map(PathBuf::from).unwrap_or_else(crate::dynamics::default_path);
            write_json(&out, &f.d.to_json(json!({"fit": fit_json(&f, &trs)})))?;
            println!("{}", out.display());
            Ok(())
        }
        Some("response") => {
            let trs: Vec<Trace> = files(v).iter().map(|p| Trace::load(p)).collect::<Result<_, _>>()?;
            let set = trs.first().ok_or(HELP)?.set;
            if trs.iter().any(|t| t.set != set || t.ease < 1.0) {
                return Err("가속이 묶인 기록과 풀린 기록이 섞여 있거나, 레지스터 41 로 늦춘 기록이 있음".into());
            }
            let (r, _) = fit_plan(&b, &b.current()?, &trs)?;
            let out = opt(v, "--out").map(PathBuf::from).unwrap_or_else(response_path);
            let mut all: Value = std::fs::read_to_string(&out).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_else(|| json!({}));
            all[set] = r.to_json();
            write_json(&out, &all)?;
            println!("{}", out.display());
            Ok(())
        }
        Some("send") => {
            let p = v.get(2).filter(|x| !x.starts_with("--")).map(PathBuf::from).ok_or(HELP)?;
            let plan: Value = serde_json::from_str(&std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?).map_err(|e| format!("{}: {e}", p.display()))?;
            let keys: Vec<(f64, [f64; 6])> = plan["keys"].as_array().ok_or("keys 없음")?.iter().filter_map(|k| Some((k.get(0)?.as_f64()?, arr6(k.get(1)?)?))).collect();
            let (ok, rep) = check_plan(&b, &keys)?;
            if !ok || keys.first().is_none_or(|k| k.1 != source::REST) || keys.last().is_none_or(|k| k.1 != source::REST) {
                return Err(format!("보내지 않음: 물리 검사 · 쉬는 자세에서 시작하고 끝나는지 {rep}"));
            }
            let a = crate::source::ArmAddr::from_args(v, crate::source::REAL_ARM)?;
            let now = a.state()?;
            if (0..6).any(|i| (now[i] - source::REST[i]).abs() > 40.0) {
                return Err(format!("보내지 않음: 팔이 쉬는 자세가 아님 (지금 {now:?}, 쉬는 자세 {:?})", source::REST));
            }
            eprintln!("sysid send: {} 키 · {:.0} s, {} 로 보냄 …", keys.len(), keys.last().map_or(0.0, |k| k.0), a.motion);
            println!("{}", a.request(&json!({"keys": keys, "torque_off_end": true}))?);
            Ok(())
        }
        Some("check") => {
            let trs: Vec<Trace> = files(v).iter().map(|p| Trace::load(p)).collect::<Result<_, _>>()?;
            if trs.is_empty() {
                return Err(HELP.into());
            }
            let dyn_file = opt(v, "--dyn").map(PathBuf::from);
            let csv = opt(v, "--csv").map(PathBuf::from);
            println!("{}", serde_json::to_string_pretty(&check_report(&b, &trs, dyn_file.as_deref(), v.iter().any(|x| x == "--slow"), &opt(v, "--response").map_or_else(response_path, PathBuf::from), csv.as_deref())?).map_err(|e| e.to_string())?);
            Ok(())
        }
        Some("synth") => {
            let dir = v.get(2).filter(|x| !x.starts_with("--")).map(PathBuf::from).unwrap_or_else(|| PathBuf::from("data/sysid/synth"));
            std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
            // 사전 = 로봇 MJCF 값(설치된 맞춤과 상관없이 같은 시험)
            let prior = b.mjcf();
            let truth = synth_truth(&prior);
            let keys = to_keys(&b, &excitation(&b));
            let t0 = std::time::Instant::now();
            let tr = synth_trace(&b, &truth, "synth.jsonl", &keys)?;
            tr.write(&dir.join("synth.jsonl"), &keys)?;
            eprintln!("sysid synth: 기록 {} 줄 ({:.1} s), 맞추기 …", tr.rows.len(), t0.elapsed().as_secs_f64());
            let f = fit(&b, std::slice::from_ref(&tr), &prior, true)?;
            print_fit(&prior, &f, Some(&truth));
            // 유격이 엔코더 기록에 남기는 크기: 정답 모델과 유격만 0 으로 한 모델의 시뮬 관절각 차이(틱 RMSE)
            let mut no_lash = truth;
            no_lash.j.iter_mut().for_each(|j| j.backlash_rad = 0.0);
            let (ra, rb) = (b.replay(&truth, &tr)?, b.replay(&no_lash, &tr)?);
            let mut dl: [Vec<f64>; 6] = Default::default();
            for (x, y) in ra.q.iter().zip(&rb.q) {
                if let (Some(x), Some(y)) = (x, y) {
                    (0..6).for_each(|k| dl[k].push(x[k] - y[k]));
                }
            }
            let lash = dl.map(|v| r2(rms(&v) / TICK));
            eprintln!("유격이 엔코더 기록에 남기는 크기(틱 RMSE): {lash:?}");
            let errs: serde_json::Map<String, Value> = kin::JOINTS
                .iter()
                .enumerate()
                .map(|(k, n)| (n.to_string(), Value::Object(KEYS.iter().enumerate().map(|(p, key)| (key.to_string(), json!(r2(if p == 4 { (f.d.j[k].get(p) - truth.j[k].get(p)) * 1000.0 } else if p == 5 || p == 6 { (f.d.j[k].get(p) - truth.j[k].get(p)) / TICK } else if p == 8 { f.d.j[k].get(p) - truth.j[k].get(p) } else { 100.0 * (f.d.j[k].get(p) / truth.j[k].get(p) - 1.0) })))).collect())))
                .collect();
            let rep = json!({"truth": truth.to_json(json!({})), "fit": f.d.to_json(json!({})), "error": {"note": "kp · kv · frictionloss · armature · creep %, latency_s ms, deadband · backlash ticks, friction_load absolute", "joints": errs}, "backlash_effect_rmse_ticks": lash, "report": fit_json(&f, std::slice::from_ref(&tr)), "seconds": t0.elapsed().as_secs_f64()});
            write_json(&dir.join("recovery.json"), &rep)?;
            println!("{}", dir.join("recovery.json").display());
            Ok(())
        }
        _ => Err(HELP.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn z_roundtrip_and_bounds() {
        let mut d = Dyn { j: [JointDyn { kp: 30.0, kv: 0.08, frictionloss: 0.2, armature: 0.028, latency_s: 0.02, deadband_rad: 0.003, backlash_rad: 0.01, creep: 0.05, friction_load: 0.1 }; 6], limit: [2.94; 6] };
        let z = to_z(&d);
        let back = from_z(&z, d.limit);
        for k in 0..6 {
            for p in 0..NP {
                assert!((back.j[k].get(p) - d.j[k].get(p)).abs() < 1e-12);
            }
        }
        d.j[0].kp = 1e6;
        let mut z = to_z(&d);
        clamp_z(&mut z);
        assert!((from_z(&z, d.limit).j[0].kp - SPACE[0].1).abs() < 1e-9);
    }

    #[test]
    fn spd_solve() {
        let a = [4.0, 1.0, 1.0, 3.0];
        let x = solve_spd(&a, &[1.0, 2.0], 2).unwrap();
        assert!((4.0 * x[0] + x[1] - 1.0).abs() < 1e-12 && (x[0] + 3.0 * x[1] - 2.0).abs() < 1e-12);
    }
}
