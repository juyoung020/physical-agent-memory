//! 물리: pam-physics 세계 C ABI(`physics/include/pamphys/sim.h`, CPU FP64, MuJoCo `mj_step` 과 비트 단위로 같음)의 안전한 감싸기,
//! 시뮬 장면 → 물리 장면(팔 + 책상 + 물체마다 freejoint 볼록 몸체), 집기 실행과 훑기 중 물체 자세.
//!
//! - 물체 모양: 높이 켜(12 mm 안팎, 10 켜까지)마다 메쉬를 잘라 방향 102 개로 가장 먼 점을 고르고(껍질 위 점) MuJoCo 가 켜마다 볼록 껍질로 만든다.
//! - 질량: 상자 부피 × 0.5 × 300 kg/m³, 0.03–1.5 kg. 마찰 1(책상 · 물체), 집게 패드는 로봇 MJCF 그대로(1.5).
//! - 팔: 로봇 MJCF 의 위치 서보(ctrl = 관절 목표각)로 경유점 사이를 선형 보간해 움직인다.
//! - 그리기: 물체가 자리 잡은 자세에서 1 mm 또는 1° 넘게 움직였을 때만 그 변환을 렌더러에 넘긴다(가만히 있으면 장면 그대로).
use crate::sim::{MeshObj, Scene};
use kin::V3;
use rayon::prelude::*;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int};
use std::path::Path;

#[repr(C)]
struct RawWorld {
    _p: [u8; 0],
}

unsafe extern "C" {
    fn pp_sim_abi_version() -> c_int;
    fn pp_world_load_string(xml: *const c_char, dir: *const c_char, err: *mut c_char, errlen: c_int) -> *mut RawWorld;
    fn pp_world_destroy(w: *mut RawWorld);
    fn pp_world_copy(src: *const RawWorld, err: *mut c_char, errlen: c_int) -> *mut RawWorld;
    fn pp_world_size(w: *const RawWorld, which: c_int) -> c_int;
    fn pp_world_id(w: *const RawWorld, kind: c_int, name: *const c_char) -> c_int;
    fn pp_world_joint_qposadr(w: *const RawWorld, joint: c_int) -> c_int;
    fn pp_world_reset(w: *mut RawWorld);
    fn pp_world_set_state(w: *mut RawWorld, qpos: *const f64, qvel: *const f64, ctrl: *const f64);
    fn pp_world_step(w: *mut RawWorld, ctrl: *const f64, nstep: c_int) -> c_int;
    fn pp_world_forward(w: *mut RawWorld);
    fn pp_world_qpos(w: *const RawWorld, out: *mut f64) -> c_int;
    fn pp_world_qvel(w: *const RawWorld, out: *mut f64) -> c_int;
    fn pp_world_time(w: *const RawWorld) -> f64;
    fn pp_world_body_pose(w: *const RawWorld, body: c_int, pos: *mut f64, quat: *mut f64) -> c_int;
    fn pp_world_ncon(w: *const RawWorld) -> c_int;
    fn pp_world_contact(w: *const RawWorld, i: c_int, geom: *mut c_int, dist: *mut f64, pos: *mut f64, normal: *mut f64) -> c_int;
}

/// sim.h 의 PP_SIM_ABI_VERSION
const ABI: c_int = 1;

/// 이름 찾기 종류
#[derive(Clone, Copy)]
pub enum Kind {
    Body = 0,
    Joint = 1,
    Geom = 2,
    Actuator = 3,
}

/// 접촉 하나(마지막 forward 기준): geom 두 개, 거리(음수 = 파고듦), 위치, 법선(geom[0] → geom[1])
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub struct Contact {
    pub geom: [usize; 2],
    pub dist: f64,
    pub pos: V3,
    pub normal: V3,
}

/// MJCF 장면 하나(물리 세계). 한 스레드에서 쓰고, 다른 스레드로 넘길 수는 있다
pub struct World {
    raw: *mut RawWorld,
    pub nq: usize,
    pub nv: usize,
    pub nu: usize,
}

// 세계는 자기 메모리만 쓰므로 스레드 사이로 옮겨도 된다(동시에 두 스레드가 쓰지는 않는다: &mut 로만 바뀐다)
unsafe impl Send for World {}

impl World {
    /// MJCF 문자열에서. dir: include · meshdir 상대 경로의 기준 폴더
    pub fn load_str(xml: &str, dir: &Path) -> Result<World, String> {
        if unsafe { pp_sim_abi_version() } != ABI {
            return Err("물리 엔진 ABI 버전이 다름".into());
        }
        let x = CString::new(xml).map_err(|e| e.to_string())?;
        let d = CString::new(dir.to_string_lossy().replace('\\', "/")).map_err(|e| e.to_string())?;
        let mut e = vec![0 as c_char; 1024];
        let raw = unsafe { pp_world_load_string(x.as_ptr(), d.as_ptr(), e.as_mut_ptr(), e.len() as c_int) };
        if raw.is_null() {
            let s = unsafe { CStr::from_ptr(e.as_ptr()) }.to_string_lossy().into_owned();
            return Err(format!("물리 장면 읽기 실패: {s}"));
        }
        let sz = |k| unsafe { pp_world_size(raw, k) } as usize;
        Ok(World { raw, nq: sz(0), nv: sz(1), nu: sz(2) })
    }

    /// 같은 모델의 세계를 하나 더(모델 복사, 초기 상태)
    pub fn copy(&self) -> Result<World, String> {
        let mut e = vec![0 as c_char; 1024];
        let raw = unsafe { pp_world_copy(self.raw, e.as_mut_ptr(), e.len() as c_int) };
        if raw.is_null() {
            return Err(format!("물리 세계 복사 실패: {}", unsafe { CStr::from_ptr(e.as_ptr()) }.to_string_lossy()));
        }
        Ok(World { raw, nq: self.nq, nv: self.nv, nu: self.nu })
    }

    pub fn id(&self, kind: Kind, name: &str) -> Option<usize> {
        let n = CString::new(name).ok()?;
        let i = unsafe { pp_world_id(self.raw, kind as c_int, n.as_ptr()) };
        (i >= 0).then_some(i as usize)
    }

    /// 관절의 qpos 시작 칸
    pub fn qposadr(&self, joint: usize) -> usize {
        unsafe { pp_world_joint_qposadr(self.raw, joint as c_int) as usize }
    }

    /// 모델 초기 상태로
    pub fn reset(&mut self) {
        unsafe { pp_world_reset(self.raw) }
    }

    /// 상태 쓰기(None = 그대로). 길이는 nq · nv · nu
    pub fn set_state(&mut self, qpos: Option<&[f64]>, qvel: Option<&[f64]>, ctrl: Option<&[f64]>) {
        assert!(qpos.is_none_or(|x| x.len() == self.nq) && qvel.is_none_or(|x| x.len() == self.nv) && ctrl.is_none_or(|x| x.len() == self.nu));
        let p = |x: Option<&[f64]>| x.map_or(std::ptr::null(), |x| x.as_ptr());
        unsafe { pp_world_set_state(self.raw, p(qpos), p(qvel), p(ctrl)) }
    }

    /// ctrl(None = 그대로)을 넣고 n 단계. 반환: 그동안 늘어난 경고 수
    pub fn step(&mut self, ctrl: Option<&[f64]>, n: usize) -> usize {
        assert!(ctrl.is_none_or(|x| x.len() == self.nu));
        unsafe { pp_world_step(self.raw, ctrl.map_or(std::ptr::null(), |x| x.as_ptr()), n as c_int) as usize }
    }

    /// 현재 상태로 자세 · 접촉을 다시 계산
    pub fn forward(&mut self) {
        unsafe { pp_world_forward(self.raw) }
    }

    pub fn qpos(&self) -> Vec<f64> {
        let mut v = vec![0.0; self.nq];
        unsafe { pp_world_qpos(self.raw, v.as_mut_ptr()) };
        v
    }

    pub fn qvel(&self) -> Vec<f64> {
        let mut v = vec![0.0; self.nv];
        unsafe { pp_world_qvel(self.raw, v.as_mut_ptr()) };
        v
    }

    pub fn time(&self) -> f64 {
        unsafe { pp_world_time(self.raw) }
    }

    /// 몸체 자세(전역, 마지막 forward 기준): 위치 · 쿼터니언(w x y z)
    pub fn body_pose(&self, body: usize) -> (V3, [f64; 4]) {
        let (mut p, mut q) = ([0.0; 3], [1.0, 0.0, 0.0, 0.0]);
        unsafe { pp_world_body_pose(self.raw, body as c_int, p.as_mut_ptr(), q.as_mut_ptr()) };
        (p, q)
    }

    /// 접촉 전부(마지막 forward 기준)
    pub fn contacts(&self) -> Vec<Contact> {
        let n = unsafe { pp_world_ncon(self.raw) }.max(0);
        (0..n)
            .map(|i| {
                let (mut g, mut d, mut p, mut nr) = ([0 as c_int; 2], 0.0, [0.0; 3], [0.0; 3]);
                unsafe { pp_world_contact(self.raw, i, g.as_mut_ptr(), &mut d, p.as_mut_ptr(), nr.as_mut_ptr()) };
                Contact { geom: [g[0] as usize, g[1] as usize], dist: d, pos: p, normal: nr }
            })
            .collect()
    }
}

impl Drop for World {
    fn drop(&mut self) {
        unsafe { pp_world_destroy(self.raw) }
    }
}

/// 한 단계 2 ms(초당 500 단계)
pub const STEPS_PER_S: usize = 500;
/// 팔 명령 간격(단계): 20 ms = 50 Hz. 물리에 넣는 ctrl 이 곧 실물 팔에 보낼 궤적 한 줄
const CHUNK: usize = 10;
pub const CMD_HZ: usize = STEPS_PER_S / CHUNK;
/// 관절 속도(rad/s): 경유점 사이 걸리는 시간 = 가장 많이 도는 관절 기준, 구간마다 0.2 s 이상.
/// 물체에서 먼 구간(시작 → 올라서기 → 접근 앞)은 2 rad/s, 물체 가까이(벌리기 · 내려가기 · 쥐기 · 들기)는 1 rad/s
const JOINT_SPEED: f64 = 1.0;
const JOINT_SPEED_FREE: f64 = 2.0;
/// 물체가 자리 잡는 시간: 1 s
const SETTLE_STEPS: usize = STEPS_PER_S;
/// 그리기에 넘기는 움직임 문턱: 1 mm, 1°
const MOVE_EPS: f64 = 0.001;
const TURN_EPS_DEG: f64 = 1.0;
/// 집기 판정: 든 높이(올린 거리의 절반 이상), 다른 물체 흔들림 상한
const LIFT_OK: f64 = 0.06;
pub const DISTURB_OK: f64 = 0.005;
/// 쥐기 전에 집을 물체를 이만큼 넘게 밀면 실패로 끝낸다
const KNOCK: f64 = 0.015;

/// 방향 n 개(피보나치 구) + 축 6 개
fn directions(n: usize) -> Vec<V3> {
    let mut d: Vec<V3> = (0..n)
        .map(|i| {
            let z = 1.0 - (2.0 * i as f64 + 1.0) / n as f64;
            let r = (1.0 - z * z).sqrt();
            let a = i as f64 * std::f64::consts::PI * (3.0 - 5f64.sqrt());
            [r * a.cos(), r * a.sin(), z]
        })
        .collect();
    d.extend([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]);
    d
}

/// 점들 가운데 방향마다 가장 먼 점(모두 볼록 껍질 위 점)
fn support(pts: &[V3], dirs: &[V3]) -> Vec<V3> {
    let mut pick: Vec<usize> = dirs
        .iter()
        .map(|d| {
            let mut best = (f64::NEG_INFINITY, 0);
            for (i, p) in pts.iter().enumerate() {
                let s = kin::dot(*d, *p);
                if s > best.0 {
                    best = (s, i);
                }
            }
            best.1
        })
        .collect();
    pick.sort_unstable();
    pick.dedup();
    pick.iter().map(|&i| pts[i]).collect()
}

/// 물체 하나의 모양: 몸체 원점(세계, 놓인 상자 가운데)과 높이 켜마다 볼록 껍질 점(몸체 틀).
/// 켜(두께 12 mm 안팎, 10 켜까지)마다 그 높이 안의 꼭짓점과 삼각형 변이 켜 경계를 지나는 점으로 껍질을 만들어,
/// 아래가 벌어진 물체(다리 · 손잡이)도 위쪽은 제 굵기로 잡힌다
fn hull_slabs(o: &MeshObj) -> (V3, Vec<Vec<V3>>) {
    let vs: Vec<V3> = o.vertices().collect();
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in &vs {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let c = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])];
    let h = hi[2] - lo[2];
    let ns = ((h / 0.012).round() as usize).clamp(1, 10);
    let zb: Vec<f64> = (0..=ns).map(|k| if k == ns { hi[2] } else { lo[2] + h * k as f64 / ns as f64 }).collect();
    let mut slabs: Vec<Vec<V3>> = vec![vec![]; ns];
    let slab_of = |z: f64| (((z - lo[2]) / h * ns as f64).floor().max(0.0) as usize).min(ns - 1);
    for p in &vs {
        slabs[slab_of(p[2])].push(kin::sub(*p, c));
    }
    // 켜 경계(안쪽)를 지나는 삼각형 변: 지나는 점을 위아래 두 켜에
    for t in vs.chunks_exact(3) {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let (za, zb2) = (a[2].min(b[2]), a[2].max(b[2]));
            for (k, &z) in zb.iter().enumerate().take(ns).skip(1) {
                if za < z && z < zb2 {
                    let f = (z - a[2]) / (b[2] - a[2]);
                    let p = kin::sub([a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), z], c);
                    slabs[k - 1].push(p);
                    slabs[k].push(p);
                }
            }
        }
    }
    let dirs = directions(96);
    (c, slabs.iter().filter(|s| s.len() >= 4).map(|s| support(s, &dirs)).collect())
}

/// 물체마다 (몸체 원점, 켜 껍질 점들, 질량) → MJCF. 켜마다 mesh geom 하나, 질량은 켜 상자 부피 비율로 나눈다.
/// excl: 서로 닿지 않게 할 물체 쌍(장면에서 처음부터 겹쳐 놓인 것)
fn scene_xml(robot_file: &str, objs: &[(V3, Vec<Vec<V3>>, f64)], excl: &[(usize, usize)]) -> String {
    use std::fmt::Write;
    let mut s = String::new();
    let _ = writeln!(s, "<mujoco model=\"pam_sim\">\n  <include file=\"{robot_file}\"/>");
    s += "  <option timestep=\"0.002\" integrator=\"implicitfast\" cone=\"elliptic\" impratio=\"10\"/>\n  <asset>\n";
    for (i, (_, slabs, _)) in objs.iter().enumerate() {
        for (k, pts) in slabs.iter().enumerate() {
            let _ = write!(s, "    <mesh name=\"o{i}_{k}\" vertex=\"");
            for p in pts {
                let _ = write!(s, "{:.6} {:.6} {:.6} ", p[0], p[1], p[2]);
            }
            s += "\"/>\n";
        }
    }
    let _ = writeln!(s, "  </asset>\n  <worldbody>\n    <geom name=\"desk\" type=\"plane\" pos=\"0 0 {}\" size=\"0 0 0.05\" friction=\"1 0.005 0.0001\" solref=\"0.005 1\"/>", kin::DESK_Z);
    let bvol = |pts: &[V3]| -> f64 {
        (0..3).map(|k| pts.iter().map(|p| p[k]).fold(f64::NEG_INFINITY, f64::max) - pts.iter().map(|p| p[k]).fold(f64::INFINITY, f64::min)).product::<f64>().max(1e-9)
    };
    for (i, (c, slabs, m)) in objs.iter().enumerate() {
        let _ = writeln!(s, "    <body name=\"o{i}\" pos=\"{:.6} {:.6} {:.6}\">\n      <freejoint name=\"o{i}\"/>", c[0], c[1], c[2]);
        let tot: f64 = slabs.iter().map(|p| bvol(p)).sum();
        for (k, pts) in slabs.iter().enumerate() {
            let _ = writeln!(s, "      <geom name=\"o{i}_{k}\" type=\"mesh\" mesh=\"o{i}_{k}\" mass=\"{:.5}\" condim=\"6\" friction=\"1 0.01 0.002\" solref=\"0.005 1\"/>", m * bvol(pts) / tot);
        }
        s += "    </body>\n";
    }
    s += "  </worldbody>\n";
    if !excl.is_empty() {
        s += "  <contact>\n";
        for (a, b) in excl {
            let _ = writeln!(s, "    <exclude body1=\"o{a}\" body2=\"o{b}\"/>");
        }
        s += "  </contact>\n";
    }
    s += "</mujoco>\n";
    s
}

/// 복사 원본 세계: 복사(모델 읽기)만 하므로 여러 스레드가 함께 써도 된다
struct Base(World);
unsafe impl Sync for Base {}

/// 물리 장면 모델: 장면 하나에서 한 번 만들고(껍질 · MJCF · 겹침 쌍), 세계는 여기서 여러 개 연다(후보마다 · 스레드마다)
pub struct Model {
    /// 처음 연 세계: 세계는 이것을 복사해 연다(XML 읽기는 MuJoCo 안에서 한 번에 하나씩만 돌아 느리다)
    base: Base,
    /// 자리 잡은 상태 (q0, qpos, qvel, ctrl): 처음 잰 세계가 남기고 나머지 세계는 그대로 쓴다
    settled: std::sync::OnceLock<([f64; 6], Vec<f64>, Vec<f64>, Vec<f64>)>,
    names: Vec<String>,
    nslab: Vec<usize>,
    pub mass: Vec<f64>,
    /// 장면에서 처음부터 1 mm 넘게 겹쳐 놓여 서로 닿지 않게 한 물체 쌍(이름)
    pub overlaps: Vec<(String, String)>,
}

impl Model {
    /// 팔(robot_xml 을 include) + 책상 + 장면 물체
    pub fn new(robot_xml: &Path, scene: &Scene) -> Result<Model, String> {
        let objs: Vec<(V3, Vec<Vec<V3>>, f64)> = scene
            .objs
            .par_iter()
            .map(|o| {
                let (c, pts) = hull_slabs(o);
                let m = (o.extent[0] * o.extent[1] * o.extent[2] * 0.5 * 300.0).clamp(0.03, 1.5);
                (c, pts, m)
            })
            .collect();
        let dir = robot_xml.parent().unwrap_or(Path::new(".")).to_path_buf();
        let file = robot_xml.file_name().and_then(|x| x.to_str()).ok_or("로봇 MJCF 이름")?;
        // 장면에서 처음부터 1 mm 넘게 겹쳐 놓인 물체 쌍은 서로 닿지 않게 한다(겹침을 풀며 튕겨 나가지 않게)
        let mut w = World::load_str(&scene_xml(file, &objs, &[]), &dir)?;
        w.forward();
        let mut gobj = HashMap::new();
        for (i, o) in objs.iter().enumerate() {
            for k in 0..o.1.len() {
                gobj.insert(w.id(Kind::Geom, &format!("o{i}_{k}")).ok_or("물체 geom")?, i);
            }
        }
        let mut excl: Vec<(usize, usize)> = w
            .contacts()
            .iter()
            .filter(|c| c.dist < -0.001)
            .filter_map(|c| match (gobj.get(&c.geom[0]), gobj.get(&c.geom[1])) {
                (Some(&a), Some(&b)) if a != b => Some((a.min(b), a.max(b))),
                _ => None,
            })
            .collect();
        excl.sort_unstable();
        excl.dedup();
        if !excl.is_empty() {
            w = World::load_str(&scene_xml(file, &objs, &excl), &dir)?;
        }
        Ok(Model {
            base: Base(w),
            settled: Default::default(),
            names: scene.objs.iter().map(|o| o.name.clone()).collect(),
            nslab: objs.iter().map(|o| o.1.len()).collect(),
            mass: objs.iter().map(|o| o.2).collect(),
            overlaps: excl.iter().map(|&(a, b)| (scene.objs[a].name.clone(), scene.objs[b].name.clone())).collect(),
        })
    }
}

/// 그릴 장 하나: 팔 관절값(물리가 실제로 간 곳)과 물체마다 놓인 자리 → 지금 자리 변환, 집게 두 턱이 집는 물체에 닿아 있나(쥠)
#[derive(Clone)]
pub struct Frame {
    pub q: [f64; 6],
    pub objs: Vec<Option<[f64; 12]>>,
    pub held: bool,
}

/// 물리 실행 결과: 판정 JSON, 그릴 장(rec > 0 일 때), 팔에 보낸 명령 궤적(CMD_HZ 마다 관절 6 개, 마지막 = 집게)
pub struct Run {
    pub json: Value,
    pub ok: bool,
    pub frames: Vec<Frame>,
    pub traj: Vec<[f64; 6]>,
    /// 순위 열쇠: 다른 물체 최대 흔들림(m)
    pub disturb: f64,
}

/// 물리 세계 하나: 물체 몸체 · 팔 관절 · 집게 패드 번호와 자리 잡은 자세
pub struct PhysScene<'m> {
    pub w: World,
    m: &'m Model,
    arm_q: [usize; 6],
    arm_u: [usize; 6],
    obj_body: Vec<usize>,
    geom_obj: HashMap<usize, usize>,
    desk: usize,
    pads: [usize; 2],
    /// 자리 잡은 자세(위치 · 회전 행렬)
    rest: Vec<(V3, kin::M3)>,
    warnings: usize,
    /// 자리 잡은 상태: (q0, qpos, qvel, ctrl)
    settled: Option<([f64; 6], Vec<f64>, Vec<f64>, Vec<f64>)>,
}

impl<'m> PhysScene<'m> {
    /// 세계를 열고 팔을 q0 에 두고 물체가 자리 잡게 한다
    pub fn new(m: &'m Model, q0: &[f64; 6]) -> Result<PhysScene<'m>, String> {
        let w = m.base.0.copy()?;
        let jid = |n: &str| w.id(Kind::Joint, n).ok_or(format!("물리 장면에 관절 {n} 없음"));
        let mut arm_q = [0; 6];
        let mut arm_u = [0; 6];
        for (k, n) in kin::JOINTS.iter().enumerate() {
            arm_q[k] = w.qposadr(jid(n)?);
            arm_u[k] = w.id(Kind::Actuator, n).ok_or(format!("물리 장면에 구동기 {n} 없음"))?;
        }
        let mut obj_body = vec![];
        let mut geom_obj = HashMap::new();
        for (i, &ns) in m.nslab.iter().enumerate() {
            obj_body.push(w.id(Kind::Body, &format!("o{i}")).ok_or("물체 몸체")?);
            for k in 0..ns {
                geom_obj.insert(w.id(Kind::Geom, &format!("o{i}_{k}")).ok_or("물체 geom")?, i);
            }
        }
        let desk = w.id(Kind::Geom, "desk").ok_or("책상 geom")?;
        let pads = [w.id(Kind::Geom, "fixed_jaw_pad").ok_or("fixed_jaw_pad 없음")?, w.id(Kind::Geom, "moving_jaw_pad").ok_or("moving_jaw_pad 없음")?];
        let mut ps = PhysScene { w, m, arm_q, arm_u, obj_body, geom_obj, desk, pads, rest: vec![], warnings: 0, settled: None };
        ps.restart(q0);
        Ok(ps)
    }

    /// 처음부터 다시: 모델 초기 상태 → 팔을 q0 에(목표도 q0) → 물체가 1 s 자리 잡는다. 같은 q0 면 언제나 같은 상태
    /// 자리 잡은 상태는 q0 마다 한 번 재고 저장해 두었다가, 다음부터는 초기화 + 그 상태 쓰기로 바로 돌아간다
    pub fn restart(&mut self, q0: &[f64; 6]) {
        self.w.reset();
        match self.m.settled.get().or(self.settled.as_ref()) {
            Some((q, qp, qv, c)) if q == q0 => {
                let (qp, qv, c) = (qp.clone(), qv.clone(), c.clone());
                self.w.set_state(Some(&qp), Some(&qv), Some(&c));
                self.warnings = 0;
            }
            _ => {
                let mut qp = self.w.qpos();
                for k in 0..6 {
                    qp[self.arm_q[k]] = q0[k];
                }
                let ctrl = self.ctrl(q0);
                self.w.set_state(Some(&qp), None, Some(&ctrl));
                self.warnings = self.w.step(None, SETTLE_STEPS);
                let st = (*q0, self.w.qpos(), self.w.qvel(), ctrl);
                if self.m.settled.get().is_none() {
                    let _ = self.m.settled.set(st.clone());
                }
                self.settled = Some(st);
                // 저장한 상태에서 다시 시작(언제나 같은 처음 상태: 초기화 + 상태 쓰기)
                return self.restart(q0);
            }
        }
        self.w.forward();
        self.rest = (0..self.obj_body.len()).map(|i| self.pose(i)).collect();
    }

    fn ctrl(&self, q: &[f64; 6]) -> Vec<f64> {
        let mut c = vec![0.0; self.w.nu];
        for k in 0..6 {
            c[self.arm_u[k]] = q[k];
        }
        c
    }

    /// 물체 i 의 지금 자세(위치, 회전 행렬)
    fn pose(&self, i: usize) -> (V3, kin::M3) {
        let (p, q) = self.w.body_pose(self.obj_body[i]);
        (p, kin::quat_mat(q))
    }

    /// 팔 관절값(물리)
    pub fn arm(&self) -> [f64; 6] {
        let qp = self.w.qpos();
        std::array::from_fn(|k| qp[self.arm_q[k]])
    }

    /// 자리 잡은 뒤 물체 i 가 옮겨 간 거리(m)
    fn moved(&self, i: usize) -> f64 {
        kin::norm(kin::sub(self.pose(i).0, self.rest[i].0))
    }

    /// 물체마다 자리 잡은 자세 → 지금 자세 변환(세계 → 세계, R 9 · p 3). 1 mm · 1° 안이면 None
    pub fn deltas(&self) -> Vec<Option<[f64; 12]>> {
        (0..self.obj_body.len())
            .map(|i| {
                let (p, r) = self.pose(i);
                let (ps, rs) = &self.rest[i];
                // Rd = R · Rsᵀ, td = p − Rd · ps
                let rd: kin::M3 = std::array::from_fn(|a| std::array::from_fn(|b| (0..3).map(|k| r[a][k] * rs[b][k]).sum()));
                let cos = ((rd[0][0] + rd[1][1] + rd[2][2] - 1.0) / 2.0).clamp(-1.0, 1.0);
                if kin::norm(kin::sub(p, *ps)) <= MOVE_EPS && cos >= TURN_EPS_DEG.to_radians().cos() {
                    return None;
                }
                let t = kin::sub(p, kin::mv(&rd, *ps));
                Some([rd[0][0], rd[0][1], rd[0][2], rd[1][0], rd[1][1], rd[1][2], rd[2][0], rd[2][1], rd[2][2], t[0], t[1], t[2]])
            })
            .collect()
    }

    /// 관절 목표를 a → b 로 n 단계에 걸쳐 선형으로 옮긴다(CHUNK 단계 = 명령 한 번마다). 명령마다 each(self, 그 명령)
    fn segment(&mut self, a: &[f64; 6], b: &[f64; 6], n: usize, each: &mut dyn FnMut(&mut PhysScene, &[f64; 6])) {
        let n = n.div_ceil(CHUNK) * CHUNK;
        let mut k = 0;
        while k < n {
            k += CHUNK;
            let t = k as f64 / n as f64;
            let q: [f64; 6] = std::array::from_fn(|j| a[j] + (b[j] - a[j]) * t);
            let c = self.ctrl(&q);
            self.warnings += self.w.step(Some(&c), CHUNK);
            each(self, &q);
        }
    }

    /// 훑기: 팔 목표를 장면 사이 0.1 s 씩 옮기며 장마다 물체 변환. 끝까지 아무것도 안 움직였으면 None. from: 지금 팔 목표(new 의 q0)
    pub fn sweep(&mut self, from: &[f64; 6], path: &[[f64; 6]]) -> Option<Vec<Vec<Option<[f64; 12]>>>> {
        let mut out = vec![];
        let mut any = false;
        let mut prev = *from;
        for q in path {
            self.segment(&prev, q, STEPS_PER_S / 10, &mut |_, _| {});
            self.w.forward();
            let d = self.deltas();
            any |= d.iter().any(|x| x.is_some());
            out.push(d);
            prev = *q;
        }
        any.then_some(out)
    }

    /// 경유점을 물리로 따라간다(팔은 이미 wps[0] 에서 자리 잡음). target: 집는 물체 번호. rec > 0 이면 rec 단계마다 그릴 장을 남긴다
    pub fn execute(&mut self, wps: &[(&str, [f64; 6])], target: usize, rec: usize) -> Run {
        let n_obj = self.obj_body.len();
        // 팔이 닿은 다른 물체: 물체마다 (처음 시각 s, 명령 수, 가장 깊이 m). 팔(패드 말고)이 책상에 닿은 명령 수
        let mut touch: Vec<Option<(f64, usize, f64)>> = vec![None; n_obj];
        let mut desk_hits = 0usize;
        let mut disturb = vec![0.0f64; n_obj];
        let mut frames = vec![];
        let mut traj = vec![wps[0].1];
        if rec > 0 {
            frames.push(Frame { q: self.arm(), objs: self.deltas(), held: false });
        }
        let mut since = 0usize;
        let t0 = self.w.time();
        // 되돌릴 수 없는 실패(다른 물체에 닿음 · 팔이 책상에 닿음 · 다른 물체를 DISTURB_OK 넘게 흔듦): 그릴 장을 남기지 않을 때는
        // 그 구간 끝에서 멈춘다(성공 판정은 같고, fail 은 처음 생긴 이 이유)
        let fatal: std::cell::Cell<Option<&'static str>> = std::cell::Cell::new(None);
        let mut each = |ps: &mut PhysScene, q: &[f64; 6]| {
            traj.push(*q);
            let mut on_desk = false;
            // 두 턱 패드가 집는 물체에 닿았나(그릴 장의 쥠 표시)
            let mut pad_hit = [false; 2];
            for c in ps.w.contacts() {
                for k in 0..2 {
                    pad_hit[k] |= (c.geom[0] == ps.pads[k] && ps.geom_obj.get(&c.geom[1]) == Some(&target)) || (c.geom[1] == ps.pads[k] && ps.geom_obj.get(&c.geom[0]) == Some(&target));
                }
                let (a, b) = (ps.geom_obj.get(&c.geom[0]).copied(), ps.geom_obj.get(&c.geom[1]).copied());
                // 팔 geom = 책상도 물체도 아닌 것
                let arm = |g: usize, o: Option<usize>| o.is_none() && g != ps.desk;
                let hit = match (a, b) {
                    (Some(i), None) if arm(c.geom[1], b) => Some(i),
                    (None, Some(i)) if arm(c.geom[0], a) => Some(i),
                    _ => None,
                };
                if let Some(i) = hit.filter(|&i| i != target) {
                    if fatal.get().is_none() {
                        fatal.set(Some("arm_contact"));
                    }
                    let e = touch[i].get_or_insert((ps.w.time() - t0, 0, 0.0));
                    e.1 += 1;
                    e.2 = e.2.max(-c.dist);
                }
                let other = if c.geom[0] == ps.desk { Some(c.geom[1]) } else if c.geom[1] == ps.desk { Some(c.geom[0]) } else { None };
                if let Some(g) = other {
                    on_desk |= !ps.geom_obj.contains_key(&g) && !ps.pads.contains(&g);
                }
            }
            desk_hits += on_desk as usize;
            if on_desk && fatal.get().is_none() {
                fatal.set(Some("desk_contact"));
            }
            for i in (0..n_obj).filter(|&i| i != target) {
                disturb[i] = disturb[i].max(ps.moved(i));
                if disturb[i] > DISTURB_OK && fatal.get().is_none() {
                    fatal.set(Some("disturbed"));
                }
            }
            since += CHUNK;
            if rec > 0 && since >= rec {
                since -= rec;
                ps.w.forward();
                frames.push(Frame { q: ps.arm(), objs: ps.deltas(), held: pad_hit[0] && pad_hit[1] });
            }
        };
        let z0 = self.rest[target].0[2];
        let w0 = self.warnings;
        let mut knocked = false;
        let mut stopped = None;
        for s in 1..wps.len() {
            let (a, b) = (wps[s - 1].1, wps[s].1);
            let big = (0..6).map(|j| (b[j] - a[j]).abs()).fold(0.0, f64::max);
            let v = if matches!(wps[s].0, "rise" | "pre") { JOINT_SPEED_FREE } else { JOINT_SPEED };
            let n = ((big / v * STEPS_PER_S as f64).ceil() as usize).max(STEPS_PER_S / 5);
            self.segment(&a, &b, n, &mut each);
            // 쥐고 0.2 s, 끝에서 0.3 s 그대로
            let hold = match wps[s].0 {
                "close" => STEPS_PER_S / 5,
                _ if s + 1 == wps.len() => STEPS_PER_S * 3 / 10,
                _ => 0,
            };
            if hold > 0 {
                self.segment(&b, &b, hold, &mut each);
            }
            // 쥐기 전에 집을 물체를 15 mm 넘게 밀었으면(턱이 얹힘 · 쓰러뜨림) 거기서 멈춘다: 남은 구간은 볼 필요가 없다
            if s + 1 < wps.len() && wps[s].0 != "close" && wps[s].0 != "lift" && self.moved(target) > KNOCK {
                knocked = true;
                break;
            }
            if rec == 0 && s + 1 < wps.len() && fatal.get().is_some() {
                stopped = Some(wps[s].0);
                break;
            }
        }
        self.w.forward();
        let cs = self.w.contacts();
        let on = |g: usize| cs.iter().any(|c| (c.geom[0] == g && self.geom_obj.get(&c.geom[1]) == Some(&target)) || (c.geom[1] == g && self.geom_obj.get(&c.geom[0]) == Some(&target)));
        let pads = [on(self.pads[0]), on(self.pads[1])];
        let on_desk = on(self.desk);
        let lift = self.pose(target).0[2] - z0;
        let held = pads[0] && pads[1] && !on_desk;
        let lifted = lift >= LIFT_OK;
        let dmax = disturb.iter().copied().fold(0.0, f64::max);
        let unstable = self.w.qvel().iter().any(|v| !v.is_finite() || v.abs() > 50.0);
        let hit_any = touch.iter().any(|t| t.is_some());
        let fail = if unstable {
            Some("unstable")
        } else if knocked {
            Some("knocked")
        } else if let (Some(_), Some(f)) = (stopped, fatal.get()) {
            Some(f)
        } else if !held {
            Some("not_held")
        } else if !lifted {
            Some("not_lifted")
        } else if dmax > DISTURB_OK {
            Some("disturbed")
        } else if hit_any {
            Some("arm_contact")
        } else if desk_hits > 0 {
            Some("desk_contact")
        } else {
            None
        };
        let r1 = |x: f64| (x * 10.0).round() / 10.0;
        let names = &self.m.names;
        let disturbed: Vec<Value> = (0..n_obj)
            .filter(|&i| i != target && disturb[i] > MOVE_EPS)
            .map(|i| json!({"id": i, "name": names[i], "max_mm": r1(disturb[i] * 1000.0), "end_mm": r1(self.moved(i) * 1000.0)}))
            .collect();
        let contacts: Vec<Value> = (0..n_obj)
            .filter_map(|i| touch[i].map(|(t, n, d)| json!({"id": i, "name": names[i], "first_s": (t * 100.0).round() / 100.0, "commands": n, "max_depth_mm": r1(d * 1000.0)})))
            .collect();
        let json = json!({
            "ok": fail.is_none(),
            "fail": fail,
            "held": held,
            "jaw_pads_touching": pads,
            "lifted": lifted,
            "lift_mm": r1(lift * 1000.0),
            "mass_kg": (self.m.mass[target] * 1000.0).round() / 1000.0,
            "disturbed_max_mm": r1(dmax * 1000.0),
            "disturbed": disturbed,
            "arm_contacts": contacts,
            "arm_desk_commands": desk_hits,
            "duration_s": ((self.w.time() - t0) * 1000.0).round() / 1000.0,
            "warnings": self.warnings - w0,
            "stopped_after": stopped,
        });
        Run { json, ok: fail.is_none(), frames, traj, disturb: dmax }
    }
}

/// 후보 경로 여러 개를 물리 세계 여러 개에서 나눠 돌린다(일 묶음마다 세계 하나, 후보마다 restart 로 같은 처음 상태).
/// 결과는 후보 순서대로
pub fn batch(m: &Model, q0: &[f64; 6], cands: &[Vec<(&str, [f64; 6])>], target: usize) -> Result<Vec<Run>, String> {
    // 자리 잡기는 한 번만: 처음 세계가 잰 상태를 나머지 세계가 그대로 쓴다
    if m.settled.get().is_none() {
        PhysScene::new(m, q0)?;
    }
    // 후보마다 걸리는 시간이 크게 달라(일찍 멈춤) 일을 훔쳐 나눈다. 세계는 rayon 일 묶음마다 하나(map_init),
    // 후보마다 restart 로 같은 처음 상태(갓 만든 세계는 이미 그 상태)
    cands
        .par_iter()
        .map_init(
            || (PhysScene::new(m, q0), true),
            |(ps, fresh), c| {
                let ps = ps.as_mut().map_err(|e| e.clone())?;
                if !*fresh {
                    ps.restart(q0);
                }
                *fresh = false;
                Ok(ps.execute(c, target, 0))
            },
        )
        .collect()
}
