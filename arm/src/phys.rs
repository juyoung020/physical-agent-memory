//! 물리: pam-physics 세계 C ABI(`physics/include/pamphys/sim.h`, CPU FP64, MuJoCo `mj_step` 과 비트 단위로 같음)의 안전한 감싸기,
//! 시뮬 장면 → 물리 장면(팔 + 책상 + 물체마다 볼록 몸체: 자유 · 붙박이 · 미닫이), 집기 실행과 훑기 중 물체 자세.
//!
//! - 물체 모양: 메쉬를 볼록 조각(physics/src/decomp.cpp, 오목 허용 4 mm, 64 개까지)으로 나눠 조각마다 mesh geom 하나(MuJoCo 가 볼록 껍질로 만든다).
//!   컵 속 · 손잡이 구멍은 비어 있다. 조각은 메쉬마다 한 번 계산해 data/hull 에 둔다.
//! - 질량: 이름 낱말 밀도(DENSITY) × 상자 부피, 0.004–3 kg. 미끄럼 마찰: 책상 · 굳은 물체 0.35, 폼 0.7, 집게 패드는 로봇 MJCF 그대로(0.6).
//! - 팔: 로봇 MJCF 의 위치 서보(ctrl = 관절 목표각)로 경유점 사이를 선형 보간해 움직인다.
//! - 판정: 쥐고 들었나에 더해 쥔 뒤 미끄럼(쥔 자리에서 물체가 옮겨 간 거리) · 처짐(집게 틀에서 물체가 돈 각)과 들고 흔든 뒤에도 쥐고 있나.
//!   섭동 관문은 집는 물체 자리 · 질량 · 마찰 · 집게 힘 · 서보 값 · 관절 영점을 바꾼 섭동 세계(Model::perturbed, perturbations)에서 같은 후보를 다시 돌린다.
//! - 그리기: 물체가 자리 잡은 자세에서 1 mm 또는 1° 넘게 움직였을 때만 그 변환을 렌더러에 넘긴다(가만히 있으면 장면 그대로).
use crate::sim::{Joint, MeshObj, Scene};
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
    fn pp_world_copy_scaled(src: *const RawWorld, n: c_int, field: *const c_int, id: *const c_int, k: *const f64, err: *mut c_char, errlen: c_int) -> *mut RawWorld;
    fn pp_world_size(w: *const RawWorld, which: c_int) -> c_int;
    fn pp_world_id(w: *const RawWorld, kind: c_int, name: *const c_char) -> c_int;
    fn pp_world_joint_qposadr(w: *const RawWorld, joint: c_int) -> c_int;
    fn pp_world_joint_dofadr(w: *const RawWorld, joint: c_int) -> c_int;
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
    fn pp_world_actuator_force(w: *const RawWorld, out: *mut f64) -> c_int;
    fn pp_world_bias(w: *const RawWorld, out: *mut f64) -> c_int;
    fn pp_world_geom(w: *const std::ffi::c_void, g: c_int, pos: *mut f64, mat: *mut f64, aabb: *mut f64, body: *mut c_int) -> c_int;
    fn pp_world_set_dof_frictionloss(w: *mut RawWorld, dof: c_int, v: f64) -> c_int;
    fn pp_world_set_applied(w: *mut RawWorld, qfrc: *const f64) -> c_int;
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

/// 섭동 세계에서 곱해 바꾸는 모델 칸(sim.h pp_world_copy_scaled 의 field)
#[derive(Clone, Copy)]
pub enum Field {
    /// 몸체 질량(관성 함께)
    BodyMass = 0,
    /// geom 미끄럼 마찰
    GeomFriction = 1,
    /// 구동기 힘 한계
    ForceRange = 4,
}

/// 접촉 하나(마지막 forward 기준): geom 두 개, 거리(음수 = 파고듦), 위치, 법선(geom[0] → geom[1])
#[derive(Clone, Copy, Debug)]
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

    /// 모델 값을 곱해 바꾼 세계(섭동 세계, 초기 상태): (칸 종류, 번호, 배율)마다. 질량에 딸린 상수는 엔진이 다시 계산한다
    pub fn copy_scaled(&self, edits: &[(Field, usize, f64)]) -> Result<World, String> {
        let f: Vec<c_int> = edits.iter().map(|e| e.0 as c_int).collect();
        let i: Vec<c_int> = edits.iter().map(|e| e.1 as c_int).collect();
        let k: Vec<f64> = edits.iter().map(|e| e.2).collect();
        let mut e = vec![0 as c_char; 1024];
        let raw = unsafe { pp_world_copy_scaled(self.raw, edits.len() as c_int, f.as_ptr(), i.as_ptr(), k.as_ptr(), e.as_mut_ptr(), e.len() as c_int) };
        if raw.is_null() {
            return Err(format!("섭동 세계 만들기 실패: {}", unsafe { CStr::from_ptr(e.as_ptr()) }.to_string_lossy()));
        }
        Ok(World { raw, nq: self.nq, nv: self.nv, nu: self.nu })
    }

    /// C ABI 세계 포인터(이 감싸기에 없는 sim.h 함수를 부를 때, `crate::drive`)
    pub fn ptr(&self) -> *mut std::ffi::c_void {
        self.raw.cast()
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

    /// 관절의 qvel 시작 칸
    pub fn dofadr(&self, joint: usize) -> usize {
        unsafe { pp_world_joint_dofadr(self.raw, joint as c_int) as usize }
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

    /// 구동기 힘(nu 칸)
    pub fn actuator_force(&self) -> Vec<f64> {
        let mut v = vec![0.0; self.nu];
        unsafe { pp_world_actuator_force(self.raw, v.as_mut_ptr()) };
        v
    }

    /// 자유도마다 무게(와 원심력)를 버티는 데 드는 토크(nv 칸, 마지막 forward 기준)
    pub fn bias(&self) -> Vec<f64> {
        let mut v = vec![0.0; self.nv];
        unsafe { pp_world_bias(self.raw, v.as_mut_ptr()) };
        v
    }

    /// 몸체 자세(전역, 마지막 forward 기준): 위치 · 쿼터니언(w x y z)
    pub fn body_pose(&self, body: usize) -> (V3, [f64; 4]) {
        let (mut p, mut q) = ([0.0; 3], [1.0, 0.0, 0.0, 0.0]);
        unsafe { pp_world_body_pose(self.raw, body as c_int, p.as_mut_ptr(), q.as_mut_ptr()) };
        (p, q)
    }

    /// geom 마다 몸체 번호
    pub fn geom_bodies(&self) -> Vec<usize> {
        let n = unsafe { pp_world_size(self.raw, 4) }.max(0);
        (0..n)
            .map(|g| {
                let mut b: c_int = 0;
                unsafe { pp_world_geom(self.raw.cast(), g, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), &mut b) };
                b.max(0) as usize
            })
            .collect()
    }

    /// 자유도 dof 의 정지 마찰(N·m)을 다음 단계부터 v 로(모델 값이 0 이 아니고 v > 0 일 때만)
    pub fn set_frictionloss(&mut self, dof: usize, v: f64) {
        unsafe { pp_world_set_dof_frictionloss(self.raw, dof as c_int, v) };
    }

    /// 다음 단계부터 자유도마다 더해지는 바깥 토크(nv 칸)
    pub fn set_applied(&mut self, qfrc: &[f64]) {
        assert_eq!(qfrc.len(), self.nv);
        unsafe { pp_world_set_applied(self.raw, qfrc.as_ptr()) };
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

/// 팔 관절 6 개(kin::JOINTS 순)의 qpos · qvel 칸과 구동기 번호
#[derive(Clone, Copy, Debug)]
pub struct ArmIdx {
    pub q: [usize; 6],
    pub v: [usize; 6],
    pub u: [usize; 6],
}

impl ArmIdx {
    pub fn of(w: &World) -> Result<ArmIdx, String> {
        let mut x = ArmIdx { q: [0; 6], v: [0; 6], u: [0; 6] };
        for (k, n) in kin::JOINTS.iter().enumerate() {
            let j = w.id(Kind::Joint, n).ok_or(format!("물리 장면에 관절 {n} 없음"))?;
            x.q[k] = w.qposadr(j);
            x.v[k] = w.dofadr(j);
            x.u[k] = w.id(Kind::Actuator, n).ok_or(format!("물리 장면에 구동기 {n} 없음"))?;
        }
        Ok(x)
    }
    /// 팔 관절값 · 관절 속도
    pub fn q(&self, w: &World) -> [f64; 6] {
        let qp = w.qpos();
        std::array::from_fn(|k| qp[self.q[k]])
    }
}

/// 한 단계 2 ms(초당 500 단계)
pub const STEPS_PER_S: usize = 500;
pub const STEP_S: f64 = 1.0 / STEPS_PER_S as f64;
/// 팔 명령 간격(단계): 20 ms = 50 Hz. 물리에 넣는 ctrl 이 곧 실물 팔에 보낼 궤적 한 줄
const CHUNK: usize = 10;
pub const CMD_HZ: usize = STEPS_PER_S / CHUNK;
/// 관절 속도(rad/s): 움직임의 최소 저크 꼭대기 속도 상한([`stream`]). 실물 팔은 쉬는 자세에서 일어설 때 1 rad/s 꼭대기로도
/// 팔꿈치가 83 틱 밀려 충돌 정지가 났다(2026-12-20, 부하 31 %). 0.5 rad/s 로 그 절반
const JOINT_SPEED: f64 = 0.5;
/// 닫기(쥐기) 구간 속도(rad/s): 실물에서 쥔 집기는 집게를 3 s 에 걸쳐 닫았다(빨리 닫으면 가벼운 물체를 굴린다)
pub const GRIP_CLOSE_SPEED: f64 = 0.5;
/// 물체가 자리 잡는 시간: 1 s
const SETTLE_STEPS: usize = STEPS_PER_S;
/// 그리기에 넘기는 움직임 문턱: 1 mm, 1°
const MOVE_EPS: f64 = 0.001;
const TURN_EPS_DEG: f64 = 1.0;
/// 집기 판정: 든 높이(책상에서 4 cm: 실물처럼 무른 서보는 처져서 명령보다 덜 오른다), 다른 물체 흔들림 상한
const LIFT_OK: f64 = 0.04;
pub const DISTURB_OK: f64 = 0.005;
/// 쥐기 전에 집을 물체를 이만큼 넘게 밀면 실패로 끝낸다
const KNOCK: f64 = 0.015;
/// 흔들기 확인(명령 궤적 밖, 실물 팔에는 보내지 않음): 든 자세에서 들어 올린 길의 SHAKE_FRAC 만큼(관절 보간, 방금 지나온 길)
/// SHAKE_STEPS 에 내렸다 올리기를 두 번, 그다음 CHECK_HOLD 그대로
const SHAKE_FRAC: f64 = 0.4;
const SHAKE_STEPS: usize = 80;
const CHECK_HOLD: usize = STEPS_PER_S * 6 / 10;
/// 미끄럼 판정: 쥔 뒤(닫고 0.2 s) 집게 틀에서 본 물체 가운데가 SLIP_OK 넘게 옮겨 가면 slipped, SAG_OK_DEG 넘게 돌면 sagged
const SLIP_OK: f64 = 0.010;
const SAG_OK_DEG: f64 = 15.0;

/// 볼록 분해(physics/src/decomp.cpp, `pamphys/decomp.h`)
#[repr(C)]
struct RawPieces {
    _p: [u8; 0],
}
unsafe extern "C" {
    fn pp_decomp_version() -> c_int;
    fn pp_decompose(tris: *const f64, ntri: c_int, voxel: f64, tol: f64, maxpiece: c_int) -> *mut RawPieces;
    fn pp_pieces_count(p: *const RawPieces) -> c_int;
    fn pp_pieces_get(p: *const RawPieces, i: c_int, pts: *mut f64, cap: c_int, weight: *mut f64) -> c_int;
    fn pp_pieces_free(p: *mut RawPieces);
}

/// 볼록 조각 허용 오목 깊이(m): 조각 껍질이 실물의 빈 곳(속 · 손잡이 구멍)을 이보다 깊이 덮지 않는다
const PIECE_TOL: f64 = 0.004;
/// 물체 하나의 조각 수 상한
const MAX_PIECES: i32 = 64;
/// 조각 캐시 폴더(git 밖): 메시(놓기 전 원래 틀)와 분해 설정이 같으면 다시 계산하지 않는다
const PIECE_CACHE: &str = "data/hull";

/// 원래 틀(놓기 전) 메시를 볼록 조각으로: 조각마다 점(원래 틀). 캐시에 있으면 읽는다
fn pieces_local(tris: &[f64], scale: f64) -> Vec<Vec<V3>> {
    let ver = unsafe { pp_decomp_version() };
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in tris.chunks_exact(3) {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let ext = (0..3).map(|k| hi[k] - lo[k]).fold(0.0, f64::max);
    // 칸: 세계 2 mm 이상, 긴 변 / 128. 허용 깊이는 세계 기준
    let s = scale.max(1e-9);
    let voxel = (0.002 / s).max(ext / 128.0);
    let tol = PIECE_TOL / s;
    // FNV-1a 64: 메시 + 설정
    let mut h: u64 = 0xcbf29ce484222325;
    let mut eat = |x: u64| {
        for b in x.to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        }
    };
    eat(ver as u64);
    eat(voxel.to_bits());
    eat(tol.to_bits());
    eat(MAX_PIECES as u64);
    for x in tris {
        eat(x.to_bits());
    }
    let path = Path::new(PIECE_CACHE).join(format!("{h:016x}.bin"));
    if let Ok(b) = std::fs::read(&path) {
        if let Some(v) = read_pieces(&b) {
            return v;
        }
    }
    let out = decompose(tris, voxel, tol);
    // 캐시 쓰기: 조각 수(u32), 조각마다 점 수(u32) + 점(f64 × 3)
    let mut b: Vec<u8> = (out.len() as u32).to_le_bytes().to_vec();
    for pc in &out {
        b.extend((pc.len() as u32).to_le_bytes());
        for p in pc {
            for x in p {
                b.extend(x.to_le_bytes());
            }
        }
    }
    if std::fs::create_dir_all(PIECE_CACHE).is_ok() {
        let tmp = path.with_extension(format!("tmp{}", std::process::id()));
        if std::fs::write(&tmp, &b).is_ok() {
            let _ = std::fs::rename(&tmp, &path);
        }
    }
    out
}

/// 지도에서 온 메시(세계, m)를 볼록 조각으로(같은 메시면 캐시에서)
pub(crate) fn mesh_pieces(t: &[[V3; 3]]) -> Vec<Vec<V3>> {
    pieces_local(&t.iter().flatten().flatten().copied().collect::<Vec<f64>>(), 1.0)
}

/// 삼각형(xyz × 3 씩 펼친 목록)을 볼록 조각으로(캐시 없이): 조각마다 점
pub(crate) fn decompose(tris: &[f64], voxel: f64, tol: f64) -> Vec<Vec<V3>> {
    let raw = unsafe { pp_decompose(tris.as_ptr(), (tris.len() / 9) as c_int, voxel, tol, MAX_PIECES) };
    if raw.is_null() {
        return vec![];
    }
    let n = unsafe { pp_pieces_count(raw) };
    let mut out = vec![];
    for i in 0..n {
        let np = unsafe { pp_pieces_get(raw, i, std::ptr::null_mut(), 0, std::ptr::null_mut()) };
        if np < 4 {
            continue;
        }
        let mut buf = vec![0.0f64; 3 * np as usize];
        unsafe { pp_pieces_get(raw, i, buf.as_mut_ptr(), np, std::ptr::null_mut()) };
        out.push(buf.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect::<Vec<V3>>());
    }
    unsafe { pp_pieces_free(raw) };
    out
}

fn read_pieces(b: &[u8]) -> Option<Vec<Vec<V3>>> {
    let u32_at = |o: usize| b.get(o..o + 4).map(|x| u32::from_le_bytes(x.try_into().unwrap()) as usize);
    let f64_at = |o: usize| b.get(o..o + 8).map(|x| f64::from_le_bytes(x.try_into().unwrap()));
    let n = u32_at(0)?;
    let mut o = 4;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let np = u32_at(o)?;
        o += 4;
        let mut pc = Vec::with_capacity(np);
        for _ in 0..np {
            pc.push([f64_at(o)?, f64_at(o + 8)?, f64_at(o + 16)?]);
            o += 24;
        }
        out.push(pc);
    }
    (o == b.len()).then_some(out)
}

/// 물체 하나의 충돌 모양: 몸체 원점(세계, 놓인 상자 가운데)과 볼록 조각마다 점(몸체 틀).
/// 조각은 원래 틀(놓기 전) 메시에서 한 번 나누고(data/hull 캐시), 놓기 변환(배율 · z 회전 · 자리)으로 옮긴다.
/// 컵 속 · 그릇 속 · 손잡이 구멍은 비어 있다(조각 껍질이 빈 곳을 PIECE_TOL 넘게 덮지 않는다)
pub(crate) fn hull_pieces(o: &MeshObj) -> (V3, Vec<Vec<V3>>) {
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in o.vertices() {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let c = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])];
    if !o.parts.is_empty() {
        return (c, o.parts.iter().map(|pc| pc.iter().map(|p| kin::sub(*p, c)).collect()).collect());
    }
    // 세계 → 원래 틀: p = Rz(-yaw)(w - off) / scale
    let (sn, cs) = o.yaw.sin_cos();
    let s = o.scale.max(1e-9);
    let mut local = Vec::with_capacity(9 * 3 * 1024);
    for p in o.vertices() {
        let d = kin::sub(p, o.off);
        // 0.1 µm 로 맞춰 놓은 자리가 달라도 같은 캐시 열쇠가 되게
        local.extend([(cs * d[0] + sn * d[1]) / s, (-sn * d[0] + cs * d[1]) / s, d[2] / s].map(|x| (x * 1e7).round() / 1e7));
    }
    let pcs = pieces_local(&local, o.scale);
    let to_body = |p: &V3| -> V3 { kin::sub([o.off[0] + s * (cs * p[0] - sn * p[1]), o.off[1] + s * (sn * p[0] + cs * p[1]), o.off[2] + s * p[2]], c) };
    (c, pcs.iter().map(|pc| pc.iter().map(to_body).collect()).collect())
}

/// 시뮬에 쓰는 로봇 MJCF 글과 서보 동역학: [`robot_base`] 에 지금 서보 매개변수(dynamics::Dyn::current, arm/calib/so101_dyn.json)를 써 넣은 것.
/// 물리 · drive 의 토크 한계 · 집게 힘 · 처짐 보상이 모두 이 글을 읽는다
pub fn robot_model(robot_xml: &Path) -> Result<(String, crate::dynamics::Dyn), String> {
    let base = robot_base(robot_xml)?;
    let d = crate::dynamics::Dyn::current(&base)?;
    Ok((d.apply(&base)?, d))
}

pub fn robot_text(robot_xml: &Path) -> Result<String, String> {
    Ok(robot_model(robot_xml)?.0)
}

/// 로봇 MJCF 글(서보 매개변수를 덮어쓰기 전): 구동기마다 덧쓴 forcerange 를 지워 서보 class(sts3215) 의 힘 한계 하나로(STS3215 정지 토크 2.94 N·m)
pub fn robot_base(robot_xml: &Path) -> Result<String, String> {
    let x = std::fs::read_to_string(robot_xml).map_err(|e| format!("{}: {e}", robot_xml.display()))?;
    let mut out = String::with_capacity(x.len());
    for (i, el) in x.split('<').enumerate() {
        if i > 0 {
            out.push('<');
        }
        if el.starts_with("position class=") && !el.starts_with("position class=\"sts3215\" kp") {
            match el.find(" forcerange=\"").and_then(|a| el[a + 13..].find('"').map(|b| (a, a + 14 + b))) {
                Some((a, b)) => {
                    out += &el[..a];
                    out += &el[b..];
                }
                None => out += el,
            }
        } else {
            out += el;
        }
    }
    Ok(out)
}

/// MJCF 글의 <mujoco ...> 와 </mujoco> 사이(include 와 같은 내용)
fn mujoco_body(x: &str) -> Result<String, String> {
    let a = x.find("<mujoco").and_then(|i| x[i..].find('>').map(|j| i + j + 1)).ok_or("로봇 MJCF <mujoco>")?;
    let b = x.rfind("</mujoco>").ok_or("로봇 MJCF </mujoco>")?;
    Ok(x[a..b].to_string())
}

/// 로봇 MJCF 글에서 관절마다 서보 위치 이득 kp(N·m/rad): 구동기의 kp, 없으면 서보 class(sts3215) 의 kp
pub fn servo_kp(t: &str) -> [f64; 6] {
    crate::dynamics::Dyn::from_mjcf(t).j.map(|j| j.kp)
}

/// 로봇 MJCF 글에서 관절 구동기마다 힘 한계(N·m): 구동기의 forcerange, 없으면 그 class(기본값 position) 의 forcerange
pub fn servo_limits(t: &str) -> [f64; 6] {
    let hi = |el: &str| el.split(" forcerange=\"").nth(1).and_then(|s| s.split('"').next()).and_then(|f| f.split_whitespace().nth(1)?.parse::<f64>().ok());
    // class 기본값: <default class="sts3215"> 안의 <position ...>
    let class_hi = t.find("<default class=\"sts3215\"").and_then(|i| t[i..].split('<').skip(1).take(6).find(|e| e.starts_with("position ")).and_then(hi)).unwrap_or(2.94);
    let mut out = [class_hi; 6];
    for el in t.split('<').filter(|e| e.starts_with("position class=") || e.starts_with("motor ")) {
        let name = el.split(" name=\"").nth(1).and_then(|s| s.split('"').next());
        if let Some(i) = name.and_then(|n| kin::JOINTS.iter().position(|j| *j == n)) {
            out[i] = hi(el).unwrap_or(class_hi);
        }
    }
    out
}

/// 물체마다 (몸체 원점, 볼록 조각 점들, 질량) → MJCF. 조각마다 mesh geom 하나, 질량은 조각 상자 부피 비율로 나눈다.
/// joints: 물체마다 움직이는 법(짧으면 나머지는 자유 물체). 함께 움직이는 미닫이 물체는 첫 물체의 몸체에 붙은 몸체다(관절은 첫 물체에 하나).
/// robot: 로봇 MJCF include 줄 또는 본문. excl: 서로 닿지 않게 할 물체 쌍(장면에서 처음부터 겹쳐 놓인 것)
fn scene_xml(robot: &str, objs: &[(V3, Vec<Vec<V3>>, f64)], names: &[String], joints: &[Joint], excl: &[(usize, usize)]) -> String {
    use std::fmt::Write;
    let mut s = String::new();
    let _ = writeln!(s, "<mujoco model=\"pam_sim\">\n  {robot}");
    // impratio(마찰 대 수직 임피던스 비) 15: 10 에서는 가벼운 얇은 벽 물체(병뚜껑 2–3 g)가 쥔 채 흔들기에서 무른 마찰로 기어 나와 빠졌다
    // (섭동 관문 질량 ×0.55 에서 16/32, ×2 는 32/32: 실물과 거꾸로). 15 에서 ×0.55 31/32, 병뚜껑 x 180–285 mm 31–32/32
    // 보이기만 하는 geom 과 그 메시는 물리에 싣지 않는다: 모델이 작아져 읽기와 세계 복사가 빠르다
    s += "  <compiler discardvisual=\"true\"/>\n";
    s += "  <option timestep=\"0.002\" integrator=\"implicitfast\" cone=\"elliptic\" impratio=\"15\"/>\n  <asset>\n";
    for (i, (_, pieces, _)) in objs.iter().enumerate() {
        for (k, pts) in pieces.iter().enumerate() {
            let _ = write!(s, "    <mesh name=\"o{i}_{k}\" vertex=\"");
            for p in pts {
                let _ = write!(s, "{:.6} {:.6} {:.6} ", p[0], p[1], p[2]);
            }
            s += "\"/>\n";
        }
    }
    let _ = writeln!(s, "  </asset>\n  <worldbody>\n    <geom name=\"desk\" type=\"plane\" pos=\"0 0 {}\" size=\"0 0 0.05\" friction=\"{DESK_MU} 0.005 0.0001\" solref=\"0.005 1\"/>", kin::DESK_Z);
    let free = Joint::Free;
    let joint = |i: usize| joints.get(i).unwrap_or(&free);
    let body = |s: &mut String, i: usize, at: V3| {
        let (_, pieces, m) = &objs[i];
        let _ = writeln!(s, "    <body name=\"o{i}\" pos=\"{:.6} {:.6} {:.6}\">", at[0], at[1], at[2]);
        match joint(i) {
            Joint::Free => { let _ = writeln!(s, "      <freejoint name=\"o{i}\"/>"); }
            Joint::Slide(j) if lead(joints, i) == i => {
                let [x, y, z] = j.axis;
                let _ = writeln!(s, "      <joint name=\"o{i}\" type=\"slide\" axis=\"{x:.9} {y:.9} {z:.9}\" limited=\"true\" range=\"0 {}\" frictionloss=\"{}\" stiffness=\"{}\" springref=\"0\" damping=\"0\" armature=\"0\" {SLIDE_SOL}/>", j.range, j.friction, j.spring);
            }
            _ => {}
        }
        let share = shares(pieces);
        let name = names.get(i).map_or("", |n| n.as_str());
        let contact = soft(name).unwrap_or(HARD);
        let mu = if soft(name).is_some() { SOFT_MU } else { HARD_MU };
        for k in 0..pieces.len() {
            let _ = writeln!(s, "      <geom name=\"o{i}_{k}\" type=\"mesh\" mesh=\"o{i}_{k}\" mass=\"{:.5}\" condim=\"6\" friction=\"{mu} 0.01 0.002\" {contact}/>", m * share[k]);
        }
    };
    for i in (0..objs.len()).filter(|&i| lead(joints, i) == i) {
        body(&mut s, i, objs[i].0);
        for k in (i + 1..objs.len()).filter(|&k| lead(joints, k) == i) {
            body(&mut s, k, kin::sub(objs[k].0, objs[i].0));
            s += "    </body>\n";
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

/// 조각마다 질량 몫(합 1): 볼록 껍질의 부피 비율. 축에 나란한 상자로 나누면 비스듬히 선 얇은 벽이 몇 배 무거워져
/// 같은 컵도 놓인 방향에 따라 무게중심이 달라진다
fn shares(pieces: &[Vec<V3>]) -> Vec<f64> {
    let v: Vec<f64> = pieces.iter().map(|p| hull_volume(p).max(1e-12)).collect();
    let tot: f64 = v.iter().sum();
    v.iter().map(|x| x / tot).collect()
}
/// 볼록 껍질의 부피(m³). 점이 한 평면에 몰리면 0
fn hull_volume(p: &[V3]) -> f64 {
    crate::drive::geom::hull_faces(p).map_or(0.0, |f| f.iter().map(|t| kin::dot(kin::sub(t[0], p[0]), kin::cross(kin::sub(t[1], p[0]), kin::sub(t[2], p[0]))) / 6.0).sum())
}

/// 물체 i 와 함께 움직이는 물체 가운데 첫째(미닫이 관절이 달린 몸체). 미닫이가 아니면 i
fn lead(joints: &[Joint], i: usize) -> usize {
    let body = |k: usize| match joints.get(k) { Some(Joint::Slide(s)) => Some(&s.body), _ => None };
    body(i).and_then(|b| (0..i).find(|&k| body(k) == Some(b))).unwrap_or(i)
}

/// 자리 잡은 상태: (q0, qpos, qvel, ctrl, 서보)
type Settled = ([f64; 6], Vec<f64>, Vec<f64>, Vec<f64>, crate::dynamics::ServoSim);

/// 팔 + 책상만 있는 세계(물체 없음): robot = 로봇 MJCF 글(robot_text · dynamics::Dyn::apply), robot_xml = 메쉬 경로의 기준
pub fn arm_world(robot: &str, robot_xml: &Path) -> Result<World, String> {
    World::load_str(&scene_xml(&mujoco_body(robot)?, &[], &[], &[], &[]), robot_xml.parent().unwrap_or(Path::new(".")))
}

/// 복사 원본 세계: 복사(모델 읽기)만 하므로 여러 스레드가 함께 써도 된다
struct Base(World);
unsafe impl Sync for Base {}

/// 물리 장면 모델: 장면 하나에서 한 번 만들고(껍질 · MJCF · 겹침 쌍), 세계는 여기서 여러 개 연다(후보마다 · 스레드마다)
pub struct Model {
    /// 처음 연 세계: 세계는 이것을 복사해 연다(XML 읽기는 MuJoCo 안에서 한 번에 하나씩만 돌아 느리다). 섭동 모델과 함께 쓴다
    base: std::sync::Arc<Base>,
    /// 섭동 모델: 세계를 열 때 곱해 바꾸는 모델 칸(비면 그대로 복사)
    edits: Vec<(Field, usize, f64)>,
    /// 칸을 바꾼 세계: 처음 여는 판이 만들고 나머지는 이것을 복사한다. 판마다 모델(60 MB)을 베끼면 물체 하나인 장면에서 걸음보다 오래 걸린다
    made: std::sync::OnceLock<Result<Base, String>>,
    /// 자리 잡기는 모델마다 한 스레드만
    settling: std::sync::Mutex<()>,
    /// 자리 잡은 상태 (q0, qpos, qvel, ctrl): 처음 잰 세계가 남기고 나머지 세계는 그대로 쓴다
    settled: std::sync::OnceLock<Settled>,
    names: Vec<String>,
    joints: Vec<Joint>,
    npiece: Vec<usize>,
    pub mass: Vec<f64>,
    /// 장면에서 처음부터 1 mm 넘게 겹쳐 놓여 서로 닿지 않게 한 물체 쌍(이름)
    pub overlaps: Vec<(String, String)>,
    /// 쥐고 있을 때 집게 명령 = 지금 각 − 이것(rad): 힘 한계의 drive::HOLD_FRAC 만큼(서보 kp 로 나눔). 실물 집게 실행기와 같은 명령이라
    /// 섭동 세계에서도 그대로(힘은 그 세계의 kp · 힘 한계가 정한다)
    hold_step: f64,
    /// 서보 동역학(지연 · 데드밴드 · 유격은 세계마다 ServoSim 이 쓴다). 섭동 모델은 kp · 정지 마찰 · 집게 힘 한계를 곱한 값
    pub dynp: crate::dynamics::Dyn,
    /// 물리 모델(base)에 써 넣은 서보 값: 섭동 모델의 ServoSim 이 dynp 와의 차이를 단계마다 낸다
    dyn_mjcf: crate::dynamics::Dyn,
    /// 섭동 세계: 관절 영점 어긋남(실물 관절 = 명령 + 이것, rad). ServoSim 명령 길에 넣는다
    joint_off: [f64; 6],
}

/// 섭동 세계 하나: 계획이 모르는 실물 불확실성 한 벌(docs/sim.md 의 섭동 관문). 배율은 모델 값에 곱한다
#[derive(Clone, Copy, Debug)]
pub struct Perturb {
    /// 집는 물체의 실제 자리 − 계획이 아는 자리(x, y m): 무작위 어긋남 + 카메라 편향(받침에서 물체 쪽)
    pub dxy: [f64; 2],
    /// 집는 물체 세로축 돌림(rad)
    pub yaw: f64,
    /// 집는 물체 질량 배율
    pub mass: f64,
    /// 모든 geom 미끄럼 마찰 배율(접촉 마찰 = 두 geom 가운데 큰 값이라 모든 접촉이 같은 배율)
    pub friction: f64,
    /// 집게 힘 한계 배율
    pub grip_force: f64,
    /// 관절마다 서보 kp · 정지 마찰 배율
    pub kp: [f64; 6],
    pub frictionloss: [f64; 6],
    /// 팔 관절 다섯 영점 어긋남(rad): 실물 관절 = 명령 + 이것
    pub joint_off: [f64; 5],
}
impl Perturb {
    /// 어긋남 없음
    pub const NONE: Perturb = Perturb { dxy: [0.0; 2], yaw: 0.0, mass: 1.0, friction: 1.0, grip_force: 1.0, kp: [1.0; 6], frictionloss: [1.0; 6], joint_off: [0.0; 5] };
}

/// 물체 제 틀(놓을 때 돌린 yaw 를 되돌린) 상자 크기(m): 돌려 놓아도 질량이 같게
pub(crate) fn own_extent(o: &crate::sim::MeshObj) -> V3 {
    let (sn, cs) = o.yaw.sin_cos();
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in o.vertices() {
        let d = kin::sub(p, o.off);
        let l = [cs * d[0] + sn * d[1], -sn * d[0] + cs * d[1], d[2]];
        for k in 0..3 {
            lo[k] = lo[k].min(l[k]);
            hi[k] = hi[k].max(l[k]);
        }
    }
    kin::sub(hi, lo)
}

/// 이름 낱말 → 상자 부피당 질량(kg/m³, 겉 상자 부피로 나눈 실물 질량: 머그 0.3 kg, 시리얼 상자 0.35 kg 따위)
const DENSITY: &[(&[&str], f64)] = &[
    (&["mug", "cup"], 200.0),
    (&["bowl"], 170.0),
    (&["teapot", "kettle"], 200.0),
    (&["pan", "skillet"], 290.0),
    (&["toaster"], 110.0),
    (&["cereal"], 90.0),
    (&["crayon"], 600.0),
    (&["tape"], 300.0),
    (&["pencil", "case", "pouch"], 60.0),
    (&["shoe", "sneaker"], 100.0),
    (&["backpack", "bag"], 50.0),
    (&["foam", "sponge"], 150.0),
    // 아래는 잰 질량 ÷ 상자 부피. M = Matheus · Dollar IROS 2010 표 III, Y = Calli 외 RAM 2015 표 1(YCB)
    // 치약: M 새것 191.4 g / 30 × 30 × 210 mm 는 1010. 실물 책상의 쓰던 것은 팔에 걸린 짐이 40 g 쯤(지도 상자 41 × 141 × 15 mm)이라 480
    (&["toothpaste"], 500.0),
    (&["toothbrush"], 860.0),    // M 16.4 g / 190 × 10 × 10
    (&["scissors"], 400.0),      // M 89.7 g / 220 × 90 × 10 = 453, Y 82 g / 87 × 200 × 14 = 337
    (&["marker"], 600.0),        // M 10.2 g / ⌀10 × 140 = 730, Y 15.8 g / ⌀18 × 121 = 400 · 8.2 g / ⌀8 × 135 = 950
    (&["pen"], 300.0),           // M 4.6 g / ⌀10 × 150
    (&["remote"], 370.0),        // M 149.7 g / 170 × 60 × 40
    (&["stapler"], 1300.0),      // M 423.1 g / 180 × 30 × 60
    (&["glasses", "eyeglasses"], 200.0), // M 24.9 g / 140 × 30 × 30
    (&["glass"], 330.0),         // M 402.3 g / ⌀90 × 150
];

/// 이름에 낱말 k 가 있나. 세 글자까지는 낱말 하나가 통째로 같아야 한다(open 은 pen 이 아니다)
fn has_word(name: &str, k: &str) -> bool {
    if k.len() > 3 { name.contains(k) } else { name.split(|c: char| !c.is_alphanumeric()).any(|w| w == k || w.strip_suffix('s') == Some(k)) }
}

/// 무른 재질(이름에 든 낱말) → 접촉 무름: 폼은 집게에 눌려 들어간다(실물 폼 덩어리는 31 mm 가 쥐면 약 6 mm).
/// 굳은 물체는 solref 0.005
pub fn soft(name: &str) -> Option<&'static str> {
    let n = name.to_lowercase();
    ["foam", "sponge"].iter().any(|k| n.contains(k)).then_some(SOFT)
}
/// 단단한 물체 접촉: 가벼운 물체(병뚜껑 3 g)에서도 패드가 1 mm 넘게 파고들지 않게 임피던스를 높게(기본 0.9–0.95 은 24 N 에 10 mm)
const HARD: &str = "solref=\"0.005 1\" solimp=\"0.97 0.995 0.001\"";
/// 미끄럼 마찰(MuJoCo 는 두 geom 가운데 큰 값): 책상 · 플라스틱 물체 0.35, 폼 0.7. 집게 패드(테이프) 는 로봇 MJCF 에서 0.6
const DESK_MU: f64 = 0.35;
/// 미닫이의 마찰과 끝 멈춤의 굳기. MuJoCo 기본값의 마찰은 힘이 모자라도 흐른다(1.5 N 서랍을 1.35 N 으로 당기면 10 s 에 80 mm 다 열림): 이 값으로 0.1 mm 아래.
/// 끝 멈춤은 굳은 물체 접촉(HARD)과 같게
const SLIDE_SOL: &str = "solreffriction=\"0.004 1\" solimpfriction=\"0.9999 0.9999 0.001\" solreflimit=\"0.005 1\" solimplimit=\"0.97 0.995 0.001\"";

const HARD_MU: f64 = 0.35;
const SOFT_MU: f64 = 0.7;
const SOFT: &str = "solref=\"0.01 1\" solimp=\"0.6 0.95 0.005\"";

/// 물체 질량(kg): 이름(장면 폴더 이름 · 기억 물체 이름)에 든 낱말로 DENSITY, 없으면 150 kg/m³ × 상자 부피. 0.004–3 kg(실물 폼 원통 약 5 g).
/// 시뮬 물리와 기억 물체의 쥐기 계산(실물 팔이 아는 것)이 같은 규칙을 쓴다
pub fn mass_of(name: &str, extent: V3) -> f64 {
    let n = name.to_lowercase();
    let rho = DENSITY.iter().find(|(ks, _)| ks.iter().any(|k| has_word(&n, k))).map_or(150.0, |x| x.1);
    (extent[0] * extent[1] * extent[2] * rho).clamp(0.004, 3.0)
}

/// 처짐 보상: 위치 서보(P 만)는 멈춘 자리에서 중력 토크 τ 와 정지 마찰 τf 를 함께 받아 (τ − s·τf) / kp 만큼 비껴 선다
/// (s = 그 관절이 움직여 온 방향의 부호: 마찰은 움직임 반대로). 목표 q 에 서려면 그만큼 거슬러 명령한다.
/// 실물 STS3215 도 같다(실측: 팔꿈치가 들어 올릴 때 1.93°, 내릴 때 0.14° 처짐 → 이 식이 0.01° 안으로 맞춤).
/// prev = 앞 자세(움직임 방향). plan pick 의 물리 실행과 내보내는 프로그램이 이 명령을 쓴다. 팔 관절 5 개만, 집게는 그대로
pub fn sag_comp(robot: &kin::Robot, d: &crate::dynamics::Dyn, prev: &[f64; 6], q: &[f64; 6]) -> [f64; 6] {
    let t = robot.gravity_signed(q, &[]);
    std::array::from_fn(|k| {
        if k >= 5 {
            return q[k];
        }
        let turn = q[k] - prev[k];
        let s = if turn.abs() < 1e-4 { 0.0 } else { turn.signum() };
        q[k] - (t[k] - s * d.j[k].friction(t[k])) / d.j[k].kp
    })
}

impl Model {
    /// 섭동 세계 모델: 세계를 열 때마다 처음 연 세계를 복사해 질량(집는 물체 target) · 마찰 · 서보 값을 곱해 바꾸고(XML 을 다시 읽지 않음,
    /// 세계를 따로 들고 있지 않음), 관절 영점을 p 만큼 옮긴다. 물체 자리(p.dxy · p.yaw)는 세계를 열 때 PhysScene::placed 로. 자리 잡기는 모델마다 한 번
    pub fn perturbed(&self, target: usize, p: &Perturb) -> Result<Model, String> {
        let w = &self.base.0;
        let mut ed = vec![(Field::BodyMass, w.id(Kind::Body, &format!("o{target}")).ok_or("물체 몸체")?, p.mass)];
        let ngeom = unsafe { pp_world_size(w.raw, 4) } as usize;
        ed.extend((0..ngeom).map(|g| (Field::GeomFriction, g, p.friction)));
        // 집게 힘 한계는 물리 구동기의 forcerange 에도(서보 법칙의 자르기와 함께)
        ed.push((Field::ForceRange, w.id(Kind::Actuator, kin::JOINTS[5]).ok_or("물리 장면에 집게 구동기 없음")?, p.grip_force));
        // 서보 kp · 정지 마찰 · 집게 힘은 서보 매개변수로(ServoSim::on_model)
        let mut dynp = self.dynp;
        for k in 0..6 {
            dynp.j[k].kp *= p.kp[k];
            dynp.j[k].frictionloss *= p.frictionloss[k];
        }
        dynp.limit[5] *= p.grip_force;
        let mut mass = self.mass.clone();
        mass[target] *= p.mass;
        Ok(Model {
            base: self.base.clone(),
            edits: ed,
            made: Default::default(),
            settling: Default::default(),
            settled: Default::default(),
            names: self.names.clone(),
            joints: self.joints.clone(),
            npiece: self.npiece.clone(),
            mass,
            overlaps: self.overlaps.clone(),
            hold_step: self.hold_step,
            dynp,
            dyn_mjcf: self.dyn_mjcf,
            joint_off: std::array::from_fn(|k| if k < 5 { p.joint_off[k] } else { 0.0 }),
        })
    }

    /// 이 모델의 팔 서보: 목표 g0 에 멈춰 있고, 섭동 모델이면 서보 값 차이와 관절 영점을 ServoSim 이 낸다
    pub fn servo(&self, g0: &[f64; 6]) -> crate::dynamics::ServoSim {
        crate::dynamics::ServoSim::new(&self.dynp, g0).on_model(&self.dyn_mjcf, self.joint_off)
    }

    /// 팔(robot_xml 을 include) + 책상 + 장면 물체
    pub fn new(robot_xml: &Path, scene: &Scene) -> Result<Model, String> {
        Model::from_hulls(robot_xml, scene, &hulls(scene), None)
    }

    /// [`hulls`] 로 미리 만든 물체 껍질로 모델을 만든다. keep = 넣을 장면 물체 번호(차례대로, None = 모두): 모델의 물체 i 는 keep[i]
    pub fn from_hulls(robot_xml: &Path, scene: &Scene, hulls: &Hulls, keep: Option<&[usize]>) -> Result<Model, String> {
        let idx: Vec<usize> = keep.map_or_else(|| (0..scene.objs.len()).collect(), <[usize]>::to_vec);
        let names: Vec<String> = idx.iter().map(|&i| scene.objs[i].name.clone()).collect();
        let objs: Vec<(V3, Vec<Vec<V3>>, f64)> = idx.iter().map(|&i| hulls.0[i].clone()).collect();
        let joints: Vec<Joint> = idx.iter().map(|&i| scene.objs[i].joint.clone()).collect();
        let dir = robot_xml.parent().unwrap_or(Path::new(".")).to_path_buf();
        // 장면에서 처음부터 1 mm 넘게 겹쳐 놓인 물체 쌍은 서로 닿지 않게 한다(겹침을 풀며 튕겨 나가지 않게)
        let (rt, dynp) = robot_model(robot_xml)?;
        let inc = mujoco_body(&rt)?;
        let hold_step = crate::drive::HOLD_FRAC * servo_limits(&rt)[5] / servo_kp(&rt)[5];
        let mut w = World::load_str(&scene_xml(&inc, &objs, &names, &joints, &[]), &dir)?;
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
            w = World::load_str(&scene_xml(&inc, &objs, &names, &joints, &excl), &dir)?;
        }
        let overlaps = excl.iter().map(|&(a, b)| (names[a].clone(), names[b].clone())).collect();
        Ok(Model {
            base: std::sync::Arc::new(Base(w)),
            edits: vec![],
            made: Default::default(),
            settling: Default::default(),
            settled: Default::default(),
            names,
            joints,
            npiece: objs.iter().map(|o| o.1.len()).collect(),
            mass: objs.iter().map(|o| o.2).collect(),
            overlaps,
            hold_step,
            dynp,
            dyn_mjcf: dynp,
            joint_off: [0.0; 6],
        })
    }
}

/// 장면 물체마다 물리 껍질(볼록 조각 가운데 · 조각들)과 질량: 모델 만들기에서 가장 오래 걸리는 몫이라 따로(계획과 겹쳐) 만든다
#[derive(Clone)]
pub struct Hulls(Vec<(V3, Vec<Vec<V3>>, f64)>);
impl Hulls {
    /// 물체 i 의 조각을 parts(세계, m)로 바꾼다. 몸체 원점과 질량은 그대로
    pub(crate) fn reshape(&mut self, i: usize, parts: &[Vec<V3>]) {
        let c = self.0[i].0;
        self.0[i].1 = parts.iter().map(|p| p.iter().map(|q| kin::sub(*q, c)).collect()).collect();
    }
    /// 물체 i 를 통째로 볼록한 덩어리 하나로: 밖에서 부딪히기만 하는 물체에 쓴다. 조각 수십 개가 저마다 책상과 닿지 않아 빠르다
    pub fn lump(&mut self, i: usize) {
        self.0[i].1 = vec![self.0[i].1.concat()];
    }
}

pub fn hulls(scene: &Scene) -> Hulls {
    Hulls(
        scene
            .objs
            .par_iter()
            .map(|o| {
                let (c, pts) = hull_pieces(o);
                (c, pts, mass_of(&o.name, own_extent(o)))
            })
            .collect(),
    )
}

/// 그릴 장 하나: 팔 관절값(물리가 실제로 간 곳)과 물체마다 놓인 자리 → 지금 자리 변환, 집게 두 턱이 집는 물체에 닿아 있나(쥠)
#[derive(Clone)]
pub struct Frame {
    pub q: [f64; 6],
    pub objs: Vec<Option<[f64; 12]>>,
    pub held: bool,
}

/// 다시 보기 머묾(명령 수): "open"(준비 자세에서 벌린 뒤) · "look"(내리기 선의 다시 보기 자리) · "grasp"(집는 높이) 끝에서 팔이 이만큼 그대로 선다.
pub const RELOOK_HOLD: usize = CMD_HZ / 2;

/// 50 Hz 명령 흐름: 물리 실행과 실물 서보가 똑같이 받는 위치 목표. q[0] = 경유점 0(시작 자세), 그 뒤 명령마다 하나(1/CMD_HZ 초).
/// wp[k] = 명령 k 가 속한 경유점(그 경유점으로 가는 구간과 그 뒤 머묾). 명령 k 는 (k−1)/CMD_HZ ~ k/CMD_HZ 초 동안 그대로 걸린다
#[derive(Clone, Debug, Default)]
pub struct Stream {
    pub q: Vec<[f64; 6]>,
    pub wp: Vec<usize>,
}

/// 곧은 선 · 올라서기의 사이 경유점: 이 이름 다음 경유점까지 한 움직임으로 잇는다
const THROUGH: [&str; 3] = ["rise", "descend", "raise"];

/// 경유점 → 명령 흐름. 움직임 하나 = 사이 경유점(THROUGH)을 거쳐 다음 멈춤 경유점까지(올라서기 선 + 준비 자세, 곧은 내리기 선 하나,
/// 들기 선 하나, 벌리기 · 닫기는 저마다 하나). 움직임 안은 관절 공간 꺾은선을 따라가고, 길이(가장 크게 도는 관절 합)를 최소 저크로 나눈다:
/// 멈춘 데서 부드럽게 출발해 멈춘다(속도가 한 번에 뛰지 않아 실물 서보가 밀리지 않는다). 시간 = 구간마다 (가장 크게 도는 관절 ÷ 관절 속도,
/// 0.2 s 아래로는 줄이지 않음)의 합, 최소 저크 꼭대기 속도(평균의 1.875 배)가 관절 속도를 넘으면 그만큼 늘림.
/// 관절 속도: close 는 GRIP_CLOSE_SPEED, 그 밖 JOINT_SPEED. 머묾: close 뒤 0.2 s, open · look · grasp 뒤 RELOOK_HOLD, 마지막 뒤 0.3 s
pub fn stream(wps: &[(&str, [f64; 6])]) -> Stream {
    let mut out = Stream { q: vec![wps[0].1], wp: vec![0] };
    let big = |k: usize| (0..6).map(|j| (wps[k].1[j] - wps[k - 1].1[j]).abs()).fold(0.0, f64::max);
    let speed = |k: usize| if wps[k].0 == "close" { GRIP_CLOSE_SPEED } else { JOINT_SPEED };
    let mut s = 1;
    while s < wps.len() {
        let mut e = s;
        while e + 1 < wps.len() && THROUGH.contains(&wps[e].0) {
            e += 1;
        }
        let lens: Vec<f64> = (s..=e).map(big).collect();
        let total: f64 = lens.iter().sum();
        let t_seg: f64 = (s..=e).map(|k| (big(k) / speed(k)).max(0.2)).sum();
        let t_peak = (s..=e).map(|k| 1.875 * total / speed(k)).fold(0.0, f64::max);
        let nc = ((t_seg.max(t_peak) * CMD_HZ as f64).ceil() as usize).max(1);
        for j in 1..=nc {
            let a = j as f64 / nc as f64;
            let u = total * a * a * a * (10.0 - 15.0 * a + 6.0 * a * a);
            // 길이 u 가 놓인 구간 k 와 그 안 몫 f
            let (mut k, mut acc) = (0usize, 0.0);
            while k + 1 < lens.len() && acc + lens[k] < u {
                acc += lens[k];
                k += 1;
            }
            let f = if lens[k] > 1e-12 { ((u - acc) / lens[k]).clamp(0.0, 1.0) } else { 1.0 };
            let (p0, p1) = (wps[s + k - 1].1, wps[s + k].1);
            out.q.push(std::array::from_fn(|i| p0[i] + (p1[i] - p0[i]) * f));
            out.wp.push(s + k);
        }
        let hold = match wps[e].0 {
            "close" => CMD_HZ / 5,
            "open" | "look" | "grasp" => RELOOK_HOLD,
            _ if e + 1 == wps.len() => CMD_HZ * 3 / 10,
            _ => 0,
        };
        for _ in 0..hold {
            out.q.push(wps[e].1);
            out.wp.push(e);
        }
        s = e + 1;
    }
    out
}

/// 물리 실행 결과: 판정 JSON, 그릴 장(rec > 0 일 때), 팔에 보낸 명령 흐름(집게 실행기를 거치기 전, [`stream`])
pub struct Run {
    pub json: Value,
    pub ok: bool,
    pub frames: Vec<Frame>,
    pub traj: Stream,
    /// 순위 열쇠: 다른 물체 최대 흔들림(m)
    pub disturb: f64,
}

/// 미닫이가 놓인 자리에서 움직인 거리와 움직일 수 있는 거리(m)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Slid {
    pub at: f64,
    pub range: f64,
}
impl Slid {
    /// 끝까지 갔나(0.5 mm 안): 버튼이 다 눌림 · 서랍이 다 열림
    pub fn end(&self) -> bool {
        self.at >= self.range - 5e-4
    }
}

/// 물리 세계 하나: 물체 몸체 · 팔 관절 · 집게 패드 번호와 자리 잡은 자세
pub struct PhysScene<'m> {
    pub w: World,
    m: &'m Model,
    pub idx: ArmIdx,
    /// 팔 서보(명령 → 물리 단계마다 ctrl)
    pub servo: crate::dynamics::ServoSim,
    obj_body: Vec<usize>,
    /// 물체 관절의 qpos 시작 칸: 자유 물체는 7 칸(위치 3 + 쿼터니언 4), 미닫이는 1 칸(m, 함께 움직이는 물체는 같은 칸), 붙은 물체는 None
    obj_q: Vec<Option<usize>>,
    geom_obj: HashMap<usize, usize>,
    desk: usize,
    pads: [usize; 2],
    /// 손목 카메라
    camera: Option<usize>,
    /// 집게 몸체(고정 턱): 미끄럼은 이 틀에서 본 물체 자세로 잰다
    grip_body: usize,
    /// 자리 잡은 자세(위치 · 회전 행렬)
    rest: Vec<(V3, kin::M3)>,
    warnings: usize,
    /// 자리 잡은 상태: (q0, qpos, qvel, ctrl)
    settled: Option<Settled>,
    /// 집게 실행기(drive 와 같은 차례): 닫아 조인 뒤 쥐고 있는 동안 Some(쥔 각). 명령이 그보다 열면 놓음
    grip_held: Option<f64>,
    /// 자리 잡은 뒤 물체 하나를 옮겨 놓기(물체 번호, x · y m, 세로축 돌림 rad): 섭동 세계의 물체 자리
    shift: Option<(usize, [f64; 2], f64)>,
}

impl<'m> PhysScene<'m> {
    /// 세계를 열고 팔을 q0 에 두고 물체가 자리 잡게 한다
    pub fn new(m: &'m Model, q0: &[f64; 6]) -> Result<PhysScene<'m>, String> {
        Self::placed(m, q0, None)
    }

    /// new 와 같고, 자리 잡은 물체 shift.0 을 x · y 로 옮기고 세로축으로 돌려 놓는다(restart 마다)
    pub fn placed(m: &'m Model, q0: &[f64; 6], shift: Option<(usize, [f64; 2], f64)>) -> Result<PhysScene<'m>, String> {
        if let Some((i, ..)) = shift.filter(|s| m.joints[s.0] != Joint::Free) {
            return Err(format!("{} 은 책상에 붙어 있어 옮겨 놓을 수 없음", m.names[i]));
        }
        let w = if m.edits.is_empty() { m.base.0.copy()? } else { m.made.get_or_init(|| m.base.0.copy_scaled(&m.edits).map(Base)).as_ref().map_err(Clone::clone)?.0.copy()? };
        let idx = ArmIdx::of(&w)?;
        let mut obj_body = vec![];
        let mut obj_q = vec![];
        let mut geom_obj = HashMap::new();
        for (i, &ns) in m.npiece.iter().enumerate() {
            obj_body.push(w.id(Kind::Body, &format!("o{i}")).ok_or("물체 몸체")?);
            obj_q.push(match m.joints[i] {
                Joint::Fixed => None,
                _ => Some(w.qposadr(w.id(Kind::Joint, &format!("o{}", lead(&m.joints, i))).ok_or("물체 관절")?)),
            });
            for k in 0..ns {
                geom_obj.insert(w.id(Kind::Geom, &format!("o{i}_{k}")).ok_or("물체 geom")?, i);
            }
        }
        let desk = w.id(Kind::Geom, "desk").ok_or("책상 geom")?;
        let camera = w.id(Kind::Geom, "d435_box");
        let pads = [w.id(Kind::Geom, "fixed_jaw_pad").ok_or("fixed_jaw_pad 없음")?, w.id(Kind::Geom, "moving_jaw_pad").ok_or("moving_jaw_pad 없음")?];
        let grip_body = w.id(Kind::Body, "gripper").ok_or("gripper 몸체 없음")?;
        let mut ps = PhysScene { servo: m.servo(q0), w, m, idx, obj_body, obj_q, geom_obj, desk, pads, camera, grip_body, rest: vec![], warnings: 0, settled: None, grip_held: None, shift };
        ps.restart(q0);
        Ok(ps)
    }

    /// 처음부터 다시: 모델 초기 상태 → 팔을 q0 에(목표도 q0) → 물체가 1 s 자리 잡는다. 같은 q0 면 언제나 같은 상태
    /// 자리 잡은 상태는 q0 마다 한 번 재고 저장해 두었다가, 다음부터는 초기화 + 그 상태 쓰기로 바로 돌아간다
    pub fn restart(&mut self, q0: &[f64; 6]) {
        self.w.reset();
        // 이 q0 로 자리 잡은 상태: 모델에 남긴 것(처음 잰 q0) 또는 이 세계가 잰 것
        let found = [self.m.settled.get(), self.settled.as_ref()].into_iter().flatten().find(|st| st.0 == *q0).cloned();
        match found {
            Some((_, mut qp, qv, c, sv)) => {
                // 놓인 자리 옮기기: 자리 잡은 물체를 책상 위에서 x · y 로 밀고 세로축으로 돌린다(freejoint 위치 3 + 쿼터니언 4).
                // 평평한 책상 위라 그 자리에서 자리 잡은 것과 같다(자리 잡기는 모델마다 한 번)
                if let Some((a, d, yaw)) = self.shift.and_then(|(i, d, yaw)| Some((self.obj_q[i]?, d, yaw))) {
                    qp[a] += d[0];
                    qp[a + 1] += d[1];
                    let (s, c) = (yaw / 2.0).sin_cos();
                    let q = [qp[a + 3], qp[a + 4], qp[a + 5], qp[a + 6]];
                    // (c, 0, 0, s) ⊗ q
                    let r = [c * q[0] - s * q[3], c * q[1] - s * q[2], c * q[2] + s * q[1], c * q[3] + s * q[0]];
                    qp[a + 3..a + 7].copy_from_slice(&r);
                }
                self.servo = sv;
                self.w.set_state(Some(&qp), Some(&qv), Some(&c));
                self.warnings = 0;
            }
            _ => {
                let m = self.m;
                let _one = m.settling.lock().unwrap_or_else(|e| e.into_inner());
                if m.settled.get().is_some_and(|st| st.0 == *q0) {
                    drop(_one);
                    return self.restart(q0);
                }
                let mut qp = self.w.qpos();
                for k in 0..6 {
                    qp[self.idx.q[k]] = q0[k] + self.m.joint_off[k];
                }
                let mut ctrl = vec![0.0; self.w.nu];
                for k in 0..6 {
                    ctrl[self.idx.u[k]] = q0[k] + self.m.joint_off[k];
                }
                self.w.set_state(Some(&qp), None, Some(&ctrl));
                self.servo = self.m.servo(q0);
                self.warnings = self.servo.run(&mut self.w, &self.idx, SETTLE_STEPS);
                let st = (*q0, self.w.qpos(), self.w.qvel(), ctrl, self.servo.clone());
                if self.m.settled.get().is_none() {
                    let _ = self.m.settled.set(st.clone());
                }
                self.settled = Some(st);
                drop(_one);
                // 저장한 상태에서 다시 시작(언제나 같은 처음 상태: 초기화 + 상태 쓰기)
                return self.restart(q0);
            }
        }
        self.w.forward();
        self.rest = (0..self.obj_body.len()).map(|i| self.pose(i)).collect();
    }

    /// 물체 i 의 지금 자세(위치, 회전 행렬)
    pub(crate) fn pose(&self, i: usize) -> (V3, kin::M3) {
        let (p, q) = self.w.body_pose(self.obj_body[i]);
        (p, kin::quat_mat(q))
    }

    /// 이 장면 모델의 서보 매개변수
    pub fn servo_params(&self) -> crate::dynamics::Dyn {
        self.m.dynp
    }

    /// 팔 관절값(물리)
    pub fn arm(&self) -> [f64; 6] {
        self.idx.q(&self.w)
    }

    /// 서보(dynamics::ServoSim)로 n 단계(2 ms 씩): 보낸 목표 · 토크 상태 그대로. 반환: 늘어난 경고 수
    pub fn run_servo(&mut self, n: usize) -> usize {
        self.servo.run(&mut self.w, &self.idx, n)
    }

    /// 자리 잡은 뒤 물체 i 가 옮겨 간 거리(m)
    pub fn moved(&self, i: usize) -> f64 {
        kin::norm(kin::sub(self.pose(i).0, self.rest[i].0))
    }

    /// 자유 물체 i 를 자세 (p, r) 와 속도(세계 선속도 3 · 몸체 각속도 3)에 둔다. 자유 물체가 아니면 그대로
    pub(crate) fn put(&mut self, i: usize, p: V3, r: &kin::M3, vel: &[f64; 6]) {
        let (Some(a), Joint::Free) = (self.obj_q[i], &self.m.joints[i]) else { return };
        let (mut q, mut v) = (self.w.qpos(), self.w.qvel());
        q[a..a + 3].copy_from_slice(&p);
        q[a + 3..a + 7].copy_from_slice(&kin::mat_quat(r));
        if let Some(d) = self.w.id(Kind::Joint, &format!("o{i}")).map(|j| self.w.dofadr(j)) {
            v[d..d + 6].copy_from_slice(vel);
        }
        self.w.set_state(Some(&q), Some(&v), None);
    }

    /// 집게 몸체의 자세(위치, 회전 행렬)
    pub(crate) fn grip(&self) -> (V3, kin::M3) {
        let (p, q) = self.w.body_pose(self.grip_body);
        (p, kin::quat_mat(q))
    }

    /// 두 턱 패드의 가운데(고정 · 움직이는, 마지막 forward 기준)
    pub(crate) fn pads_at(&self) -> [V3; 2] {
        self.pads.map(|g| {
            let mut p = [0.0; 3];
            unsafe { pp_world_geom(self.w.raw.cast(), g as c_int, p.as_mut_ptr(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()) };
            p
        })
    }

    /// 서로 닿은 물체 쌍
    pub(crate) fn pairs(&self) -> Vec<(usize, usize)> {
        let mut v: Vec<(usize, usize)> = self.w.contacts().iter().filter_map(|c| Some((*self.geom_obj.get(&c.geom[0])?, *self.geom_obj.get(&c.geom[1])?))).filter(|(a, b)| a != b).map(|(a, b)| (a.min(b), a.max(b))).collect();
        v.sort_unstable();
        v.dedup();
        v
    }

    /// 집게 틀에서 본 물체 i 의 자세: Rgᵀ(p − pg), Rgᵀ R
    pub(crate) fn in_grip(&self, i: usize) -> (V3, kin::M3) {
        let (pg, qg) = self.w.body_pose(self.grip_body);
        let rg = kin::quat_mat(qg);
        let (p, r) = self.pose(i);
        let d = kin::sub(p, pg);
        let p: V3 = std::array::from_fn(|a| (0..3).map(|k| rg[k][a] * d[k]).sum());
        (p, std::array::from_fn(|a| std::array::from_fn(|b| (0..3).map(|k| rg[k][a] * r[k][b]).sum())))
    }

    /// 쥔 자리: 두 턱 패드와 집는 물체가 닿은 점들의 가운데(집게 틀). 닿은 점이 없으면 물체 가운데
    fn grasp_point(&self, target: usize) -> V3 {
        let (mut s, mut n) = ([0.0; 3], 0.0);
        for c in self.w.contacts() {
            let pad = self.pads.contains(&c.geom[0]) || self.pads.contains(&c.geom[1]);
            if pad && (self.geom_obj.get(&c.geom[0]) == Some(&target) || self.geom_obj.get(&c.geom[1]) == Some(&target)) {
                s = kin::add(s, c.pos);
                n += 1.0;
            }
        }
        let p = if n > 0.0 { kin::scale(s, 1.0 / n) } else { self.pose(target).0 };
        let (pg, qg) = self.w.body_pose(self.grip_body);
        let rg = kin::quat_mat(qg);
        let d = kin::sub(p, pg);
        std::array::from_fn(|a| (0..3).map(|k| rg[k][a] * d[k]).sum())
    }

    /// 집는 물체 상태: 두 턱 패드가 닿았나, 책상에 닿았나(마지막 forward 기준)
    fn grip_state(&self, target: usize) -> ([bool; 2], bool) {
        let cs = self.w.contacts();
        let on = |g: usize| cs.iter().any(|c| (c.geom[0] == g && self.geom_obj.get(&c.geom[1]) == Some(&target)) || (c.geom[1] == g && self.geom_obj.get(&c.geom[0]) == Some(&target)));
        ([on(self.pads[0]), on(self.pads[1])], on(self.desk))
    }

    /// 자리 잡으며 장면에 적힌 자리(가운데 at)에서 가로로 옮겨 간 거리(m)
    pub fn settled_off(&self, i: usize, at: V3) -> f64 {
        let p = self.rest[i].0;
        (p[0] - at[0]).hypot(p[1] - at[1])
    }

    /// 자리 잡은 때 세계 점 at 에 있던 물체 i 의 점이 지금 있는 곳
    pub fn where_is(&self, i: usize, at: V3) -> V3 {
        let ((p, r), (ps, rs)) = (self.pose(i), &self.rest[i]);
        let l = kin::sub(at, *ps);
        let l: V3 = std::array::from_fn(|k| (0..3).map(|a| rs[a][k] * l[a]).sum());
        let w = kin::mv(&r, l);
        std::array::from_fn(|k| p[k] + w[k])
    }

    /// 자리 잡은 뒤 물체 i 가 올라간 높이(m)
    pub fn rise(&self, i: usize) -> f64 {
        self.pose(i).0[2] - self.rest[i].0[2]
    }

    /// 장면 물체 수
    pub fn objects(&self) -> usize {
        self.obj_body.len()
    }

    /// 미닫이 물체 i(서랍 · 버튼 · 그 손잡이)가 지금 얼마나 움직였나. 미닫이가 아니면 None
    pub fn slid(&self, i: usize) -> Option<Slid> {
        match &self.m.joints[i] {
            Joint::Slide(s) => Some(Slid { at: self.w.qpos()[self.obj_q[i]?], range: s.range }),
            _ => None,
        }
    }

    /// 지금 손목 카메라가 닿은 옆 물체, 또는 팔 어디든 닿은 옆 물체 가운데 `keep` 에 있는 것. 집는 물체(0 번)는 보지 않는다
    pub fn bumps(&self, keep: &[usize]) -> Option<usize> {
        self.w.contacts().iter().find_map(|c| {
            let [a, b] = c.geom;
            let (o, g) = match (self.geom_obj.get(&a), self.geom_obj.get(&b)) { (Some(o), None) => (*o, b), (None, Some(o)) => (*o, a), _ => return None };
            (o != 0 && g != self.desk && (Some(g) == self.camera || keep.contains(&o))).then_some(o)
        })
    }

    /// 물체에 닿은 팔의 자리: (물체, 고정 패드 0 · 움직이는 패드 1 · 다른 데 2)
    pub fn arm_touch(&self) -> Vec<(usize, usize)> {
        let mut v: Vec<(usize, usize)> = self.w.contacts().iter().filter_map(|c| {
            let [a, b] = c.geom;
            let (o, g) = match (self.geom_obj.get(&a), self.geom_obj.get(&b)) { (Some(o), None) => (*o, b), (None, Some(o)) => (*o, a), _ => return None };
            (g != self.desk).then(|| (o, self.pads.iter().position(|p| *p == g).unwrap_or(2)))
        }).collect();
        v.sort_unstable();
        v.dedup();
        v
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
            let q = self.command(&std::array::from_fn(|j| a[j] + (b[j] - a[j]) * t));
            each(self, &q);
        }
    }

    /// 명령 하나(1/CMD_HZ 초): 집게 실행기를 거쳐 CHUNK 단계 돈다. 실제로 건 목표를 돌려준다.
    /// 쥐고 있기: 지금 집게 각 − hold_step(토크 한계를 낮추고 끝까지 닫은 서보처럼). 명령이 쥔 각보다 열리면 놓음
    pub fn command(&mut self, q: &[f64; 6]) -> [f64; 6] {
        let mut q = *q;
        if let Some(h) = self.grip_held {
            let g = self.arm()[5];
            if q[5] > g.max(h) + 0.05 {
                self.grip_held = None;
            } else {
                q[5] = q[5].max(g - self.m.hold_step);
            }
        }
        self.servo.command(&q);
        self.warnings += self.run_servo(CHUNK);
        q
    }

    /// 집게 실행기를 쥠으로: 닫는 명령(0.2 s 머묾 포함)이 끝난 뒤 지금 집게 각으로 쥔다(실물 서보 서버의 닿음 → 조임 → 쥠과 같은 자리)
    pub fn hold_grip(&mut self) {
        self.grip_held = Some(self.arm()[5]);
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
        let traj = stream(wps);
        if rec > 0 {
            frames.push(Frame { q: self.arm(), objs: self.deltas(), held: false });
        }
        let mut since = 0usize;
        let t0 = self.w.time();
        // 되돌릴 수 없는 실패(다른 물체에 닿음 · 팔이 책상에 닿음 · 다른 물체를 DISTURB_OK 넘게 흔듦): 그릴 장을 남기지 않을 때는
        // 그 구간 끝에서 멈춘다(성공 판정은 같고, fail 은 처음 생긴 이 이유)
        let fatal: std::cell::Cell<Option<&'static str>> = std::cell::Cell::new(None);
        // 미끄럼: 쥔 뒤 집게 틀에서 본 물체 자세(rel0: 위치 · 회전, 쥔 자리 g, 그 자리의 물체 틀 좌표 x)에서
        // 물체의 그 점이 쥔 자리에서 가장 멀리 옮겨 간 거리(slip) · 물체가 가장 크게 돈 각(sag), 놓인 자세에서 위 축이 가장 크게 기운 각(tilt).
        // checking = 흔들기 확인 중(명령 궤적 · 그릴 장에 넣지 않음)
        use std::cell::Cell;
        let rel0: Cell<Option<(kin::M3, V3, V3)>> = Cell::new(None);
        let (slip, sag, tilt, checking) = (Cell::new(0.0f64), Cell::new(0.0f64), Cell::new(0.0f64), Cell::new(false));
        let rest_up = kin::col(&self.rest[target].1, 2);
        let mut each = |ps: &mut PhysScene, _q: &[f64; 6]| {
            if let Some((r0, g, x)) = rel0.get() {
                let (p, r) = ps.in_grip(target);
                slip.set(slip.get().max(kin::norm(kin::sub(kin::add(p, kin::mv(&r, x)), g))));
                // r0ᵀ r 의 회전각
                let tr: f64 = (0..3).map(|a| (0..3).map(|k| r0[k][a] * r[k][a]).sum::<f64>()).sum();
                sag.set(sag.get().max(((tr - 1.0) / 2.0).clamp(-1.0, 1.0).acos()));
                tilt.set(tilt.get().max(kin::dot(rest_up, kin::col(&ps.pose(target).1, 2)).clamp(-1.0, 1.0).acos()));
            }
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
            if rec > 0 && since >= rec && !checking.get() {
                since -= rec;
                ps.w.forward();
                frames.push(Frame { q: ps.arm(), objs: ps.deltas(), held: pad_hit[0] && pad_hit[1] });
            }
        };
        self.grip_held = None;
        let z0 = self.rest[target].0[2];
        let w0 = self.warnings;
        let mut knocked = false;
        let mut stopped = None;
        // 닫아 쥔 순간의 집게 틱. 빈손 닫힘 + 문턱(kin::grip_holds) 안이면 빈손으로 보고 거기서 멈춘다(실물은 다시 벌린다)
        let mut closed_tick = None;
        let mut closed_empty = false;
        // 닫기 전 구간(그 뒤는 물체가 집게와 함께 움직인다)
        let close_k = wps.iter().position(|w| w.0 == "close").unwrap_or(wps.len());
        let mut i = 1;
        for s in 1..wps.len() {
            // 이 경유점의 명령(구간 + 머묾): 실물 서보가 받는 흐름 그대로
            while i < traj.q.len() && traj.wp[i] == s {
                let q = self.command(&traj.q[i]);
                each(self, &q);
                i += 1;
            }
            // 닫아 조인 뒤(끝까지 닫는 명령 0.2 s)부터는 쥐고 있기: 과부하 보호(80 %, 2 s) 아래 힘으로
            if wps[s].0 == "close" {
                self.hold_grip();
                let g = self.arm()[5];
                closed_tick = Some(kin::grip_rad_to_ticks(g));
                if !kin::grip_holds(g) {
                    closed_empty = true;
                    break;
                }
            }
            // 쥐고 0.2 s 뒤 집게 틀에서 본 물체 자세가 미끄럼 기준
            if wps[s].0 == "close" {
                self.w.forward();
                let ((p0, r0), g) = (self.in_grip(target), self.grasp_point(target));
                // 쥔 자리의 물체 틀 좌표 x = r0ᵀ(g − p0)
                let d = kin::sub(g, p0);
                rel0.set(Some((r0, g, std::array::from_fn(|a| (0..3).map(|k| r0[k][a] * d[k]).sum()))));
            }
            // 쥐기 전에 집을 물체를 15 mm 넘게 밀었으면(턱이 얹힘 · 쓰러뜨림) 거기서 멈춘다: 남은 구간은 볼 필요가 없다
            if s + 1 < wps.len() && s < close_k && self.moved(target) > KNOCK {
                knocked = true;
                break;
            }
            if rec == 0 && s + 1 < wps.len() && fatal.get().is_some() {
                stopped = Some(wps[s].0);
                break;
            }
        }
        self.w.forward();
        let (pads, on_desk) = self.grip_state(target);
        let lift = self.pose(target).0[2] - z0;
        // 쥠 = 두 패드가 물체에 닿고 물체가 책상에서 떨어졌고, 집게가 빈손 닫힘보다 벌어져 멈춤(실물에서 든 뒤 보는 것과 같은 판정)
        let held = pads[0] && pads[1] && !on_desk && kin::grip_holds(self.arm()[5]);
        let lifted = lift >= LIFT_OK;
        let t_main = self.w.time() - t0;
        // 흔들기 확인: 들었고 아직 실패가 없을 때만. 든 자세 ↔ 쥔 자리 쪽 SHAKE_FRAC 두 번, 그다음 그대로. 끝에도 쥐고 들려 있어야 한다
        let close = wps.iter().find(|w| w.0 == "close").map(|w| w.1);
        let mut after_shake = None;
        if let (true, true, false, None, None, Some(c), Some(&(_, l))) = (held, lifted, knocked, stopped, fatal.get(), close, wps.last()) {
            checking.set(true);
            let dn: [f64; 6] = std::array::from_fn(|j| if j == 5 { l[5] } else { l[j] + SHAKE_FRAC * (c[j] - l[j]) });
            for _ in 0..2 {
                self.segment(&l, &dn, SHAKE_STEPS, &mut each);
                self.segment(&dn, &l, SHAKE_STEPS, &mut each);
            }
            self.segment(&l, &l, CHECK_HOLD, &mut each);
            self.w.forward();
            let (p, d) = self.grip_state(target);
            after_shake = Some(p[0] && p[1] && !d && self.pose(target).0[2] - z0 >= LIFT_OK);
        }
        let (slip, sag, tilt) = (slip.get(), sag.get().to_degrees(), tilt.get().to_degrees());
        let dmax = disturb.iter().copied().fold(0.0, f64::max);
        let unstable = self.w.qvel().iter().any(|v| !v.is_finite() || v.abs() > 50.0);
        let hit_any = touch.iter().any(|t| t.is_some());
        let fail = if unstable {
            Some("unstable")
        } else if knocked {
            Some("knocked")
        } else if let (Some(_), Some(f)) = (stopped, fatal.get()) {
            Some(f)
        } else if closed_empty {
            Some("closed_empty")
        } else if !held {
            Some("not_held")
        } else if !lifted {
            Some("not_lifted")
        } else if after_shake == Some(false) {
            Some("dropped")
        } else if slip > SLIP_OK {
            Some("slipped")
        } else if sag > SAG_OK_DEG && soft(&self.m.names[target]).is_none() {
            // 무른 물체는 실물에서 눌려 넓게 닿아 쥔 채 돌지 않는다(물리 접촉은 점이라 돈다): 돈 각은 판정에서 뺀다
            Some("sagged")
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
            "closed_grip_tick": closed_tick.map(|t| t.round()),
            "held_after_shake": after_shake,
            "slip_mm": r1(slip * 1000.0),
            "sag_deg": r1(sag),
            "tilt_deg": r1(tilt),
            "mass_kg": (self.m.mass[target] * 1000.0).round() / 1000.0,
            "disturbed_max_mm": r1(dmax * 1000.0),
            "disturbed": disturbed,
            "arm_contacts": contacts,
            "arm_desk_commands": desk_hits,
            "duration_s": (t_main * 1000.0).round() / 1000.0,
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

/// 섭동 관문(docs/sim.md#perturbation-gate): 후보마다 실물 불확실성을 담은 섭동 세계 ROBUST_N 개. 범위는 실측에서:
/// 세로축 ±5°(가로 주축 PCA) · 질량 0.5–2 배(이름 낱말 밀도) · 마찰 0.6–1.2 배 · 집게 힘 0.7–1 배 ·
/// 서보 kp · 정지 마찰 ±20 %(관절마다 실측 맞춤의 흩어짐) · 관절 영점 ±0.5°(보정 뒤 책상 높이 MAE 0.99 mm · 턱–카메라 잔차 1–3.4 mm:
/// 관절마다 ±0.5° 면 20 cm 뻗음에서 턱이 3 mm 안, ±1° 면 8 mm 까지 옮겨 잰 잔차보다 크다).
pub const ROBUST_N: usize = 32;
const YAW_ERR_DEG: f64 = 5.0;
const MASS_RANGE: (f64, f64) = (0.5, 2.0);
const FRICTION_RANGE: (f64, f64) = (0.6, 1.2);
const GRIP_FORCE_RANGE: (f64, f64) = (0.7, 1.0);
const SERVO_ERR: f64 = 0.2;
const JOINT_OFF_DEG: f64 = 0.5;

/// 닫을 때 턱과 물체 사이에 남는 자리 오차(±m): 기억 · 카메라로 잰 자리 오차(카메라–턱 정합 잔차 1–3.4 mm + 닫힘 밀림)
pub const POS_ERR: f64 = 0.005;
/// 카메라 편향(±m, 받침에서 물체 쪽, z_eff 2.4 mm)
pub const CAM_BIAS: f64 = 0.003;

/// 섭동 세계 n 개(언제나 같은 값): 차원마다 n 칸으로 나눠 칸마다 하나씩(라틴 하이퍼큐브), 고정 씨앗.
/// bearing = 받침에서 물체 쪽 방위(rad): 카메라 편향은 이 방향으로
pub fn perturbations(n: usize, bearing: f64) -> Vec<Perturb> {
    // splitmix64
    let mut st: u64 = 0x5eed_0f_a11_c0de;
    let mut next = || {
        st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = st;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    };
    // 차원: dx dy yaw 편향 질량 마찰 집게힘 kp×6 정지마찰×6 영점×5
    const DIMS: usize = 7 + 6 + 6 + 5;
    let mut u = vec![[0.0; DIMS]; n];
    for d in 0..DIMS {
        let mut perm: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            perm.swap(i, (next() * (i + 1) as f64) as usize % (i + 1));
        }
        for i in 0..n {
            u[i][d] = (perm[i] as f64 + next()) / n as f64;
        }
    }
    let sym = |x: f64, r: f64| (2.0 * x - 1.0) * r;
    let lin = |x: f64, (a, b): (f64, f64)| a + x * (b - a);
    let (bs, bc) = bearing.sin_cos();
    u.iter()
        .map(|x| {
            let bias = sym(x[3], CAM_BIAS);
            Perturb {
                dxy: [sym(x[0], POS_ERR) + bias * bc, sym(x[1], POS_ERR) + bias * bs],
                yaw: sym(x[2], YAW_ERR_DEG.to_radians()),
                // 질량은 배율이 대칭이도록 로그 고르게
                mass: (MASS_RANGE.0.ln() + x[4] * (MASS_RANGE.1 / MASS_RANGE.0).ln()).exp(),
                friction: lin(x[5], FRICTION_RANGE),
                grip_force: lin(x[6], GRIP_FORCE_RANGE),
                kp: std::array::from_fn(|k| 1.0 + sym(x[7 + k], SERVO_ERR)),
                frictionloss: std::array::from_fn(|k| 1.0 + sym(x[13 + k], SERVO_ERR)),
                joint_off: std::array::from_fn(|k| sym(x[19 + k], JOINT_OFF_DEG.to_radians())),
            }
        })
        .collect()
}

/// 섭동 세계가 시작하는 짧은 경로: 내리기 바로 앞 open(준비 자세, 집게 벌림)에 팔 관절마다 그 자세로 들어온 방향을 거슬러 APPROACH_BACK
/// 물러선 자리에서 시작해 open 으로 들어가고, 그 뒤는 같은 경유점. 정지 마찰이 잡는 자리는 들어온 방향에 따라 다르므로(처짐 보상과 같은 까닭)
/// 앞 경로(시작 → 올라서기 → 준비)를 다 돌지 않고도 그 방향으로 들어와 선 팔 상태가 된다. open 이 없으면 경로 그대로
fn approach_tail<'a>(c: &[(&'a str, [f64; 6])]) -> Vec<(&'a str, [f64; 6])> {
    let Some(o) = c.iter().position(|w| w.0 == "open") else { return c.to_vec() };
    // 준비 자세로 들어온 움직임: pre 의 앞 경유점 → pre
    let p = c.iter().position(|w| w.0 == "pre").unwrap_or(o);
    let (a, b) = (c[p.saturating_sub(1)].1, c[p].1);
    let q = c[o].1;
    let back: [f64; 6] = std::array::from_fn(|k| if k < 5 && (b[k] - a[k]).abs() > 1e-4 { q[k] - APPROACH_BACK * (b[k] - a[k]).signum() } else { q[k] });
    std::iter::once(("start", back)).chain(c[o..].iter().copied()).collect()
}

/// 섭동 세계의 들어오기 길이(rad, 관절마다)
const APPROACH_BACK: f64 = 0.05;

/// 섭동 관문: 섭동 모델(값만, 세계는 없음)을 만들어 두고 후보 경로를 앞에서부터 하나씩 모든 섭동 세계에서 함께 돌린다
/// (세계 하나 = 일감 하나, ROBUST_N 개가 스레드에 고르게; 세계는 일감마다 열고 닫아 메모리는 기본 세계 배치와 같다).
/// 섭동 세계는 내리기 바로 앞 open 에서 시작한다([`approach_tail`]): 들어오기 자리의 명령에 팔을 두고 그 세계의 서보(관절 영점 · kp · 정지 마찰)로
/// 1 s 자리 잡은 뒤 open 으로 들어가 같은 명령 흐름을 따른다. 섭동은 내리기 · 닫기 · 들기 · 흔들기에서 판정을 가르고, 시작 → 준비 자세
/// 이동은 기본 세계가 본다.
/// 모든 세계를 통과한 후보가 나오면 멈춘다: 뒤 후보는 통과율이 더 높을 수 없다.
/// 결과: 후보마다 세계 순서대로 판정(돌리지 않은 후보는 비었다; 그릴 장 · 명령 궤적은 비움)
pub fn robust(m: &Model, cands: &[Vec<(&str, [f64; 6])>], target: usize, set: &[Perturb]) -> Result<Vec<Vec<Run>>, String> {
    let models: Vec<Model> = set.iter().map(|p| m.perturbed(target, p)).collect::<Result<_, String>>()?;
    let mut out: Vec<Vec<Run>> = vec![];
    for c in cands {
        let path = approach_tail(c);
        let start = path[0].1;
        let runs: Vec<Run> = models
            .par_iter()
            .zip(set)
            .map(|(pm, p)| {
                let (d, yaw) = (p.dxy, p.yaw);
                PhysScene::placed(pm, &start, Some((target, d, yaw))).map(|mut s| Run { frames: vec![], traj: Default::default(), ..s.execute(&path, target, 0) })
            })
            .collect::<Result<_, String>>()?;
        let all = runs.iter().all(|r| r.ok);
        out.push(runs);
        if all {
            break;
        }
    }
    out.resize_with(cands.len(), Vec::new);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 한 모델을 함께 쓰는 세계들은 정지 마찰을 따로 갖는다: 하나를 바꿔도 다른 하나의 걸음은 비트까지 그대로다
    #[test]
    fn worlds_of_one_model_do_not_share_friction() {
        let xml = crate::calib::real_xml();
        let base = arm_world(&robot_text(&xml).unwrap(), &xml).unwrap();
        let idx = ArmIdx::of(&base).unwrap();
        let (mut a, mut b, mut c) = (base.copy().unwrap(), base.copy().unwrap(), base.copy().unwrap());
        drop(base);
        c.set_frictionloss(idx.v[1], 5.0);
        let goal = vec![0.4; a.nu];
        for w in [&mut a, &mut c, &mut b] {
            w.step(Some(&goal), 200);
        }
        assert_eq!(a.qpos(), b.qpos());
        assert_ne!(a.qpos(), c.qpos());
        // 복사한 세계는 바뀐 마찰을 이어받는다
        let mut d = c.copy().unwrap();
        d.step(Some(&goal), 200);
        assert_eq!(d.qpos(), c.qpos());
    }

    /// 보정한 팔의 같은 틱에서, 배운 정책이 보는 손과 물리 속의 손이 같은 자리에 있다. 영점을 두 번 더하던 동안 정책은 손을 14 mm 높게 알고 있었다
    #[test]
    fn the_policy_sees_the_hand_where_physics_has_it() {
        let xml = crate::calib::real_xml();
        let mut robot = kin::load(&xml).unwrap();
        robot.apply_calib(&crate::calib::default_path()).unwrap();
        let robot = robot.in_model();
        assert!(robot.zero.iter().any(|z| z.abs() > 0.05), "보정이 없으면 이 검사는 뜻이 없다: {:?}", robot.zero);
        let mut w = arm_world(&robot_text(&xml).unwrap(), &xml).unwrap();
        let idx = ArmIdx::of(&w).unwrap();
        for t in [[2045.0, 1423.0, 2534.0, 2883.0, 2012.0, 1845.0], [1871.0, 1507.0, 2053.0, 3109.0, 1004.0, 2500.0], [2200.0, 1800.0, 2100.0, 2950.0, 2300.0, 1369.0]] {
            let q = crate::source::model_q(&robot, &t);
            let mut qp = w.qpos();
            for k in 0..6 {
                qp[idx.q[k]] = q[k];
            }
            w.set_state(Some(&qp), None, None);
            w.forward();
            let (p, r) = w.body_pose(w.id(Kind::Body, "gripper").unwrap());
            let tip = kin::add(kin::mv(&kin::quat_mat(r), [0.0046, -0.0002, -0.0920]), p);
            let hand = crate::rlgrasp::Hand::of(&robot, &q);
            assert!(kin::norm(kin::sub(tip, hand.tip)) < 2e-4, "{t:?}: 물리 {tip:?} 정책 {:?}", hand.tip);
        }
    }

    #[test]
    fn stream_lines_are_one_smooth_motion() {
        // 시작 → 벌림 → 내리기 선(경유점 3) → 집는 자리: 각 움직임은 경유점에서 시작해 마지막 경유점에서 끝나고, 처음 · 끝 명령 걸음이 작다(최소 저크)
        let p = |x: f64, g: f64| [x, 0.0, 0.0, 0.0, 0.0, g];
        let wps = [("start", p(0.0, 0.0)), ("open", p(0.0, 1.0)), ("descend", p(0.1, 1.0)), ("descend", p(0.2, 1.0)), ("grasp", p(0.3, 1.0))];
        let s = stream(&wps);
        assert_eq!(s.q.len(), s.wp.len());
        let last_of = |w: usize| s.wp.iter().rposition(|&x| x == w).unwrap();
        assert_eq!(s.q[last_of(1)], wps[1].1);
        assert_eq!(s.q[last_of(4)], wps[4].1);
        // 머묾: open · grasp 뒤 RELOOK_HOLD 명령이 그대로
        let g = last_of(4);
        assert!(s.q[g + 1 - RELOOK_HOLD..=g].iter().all(|q| *q == wps[4].1));
        // 내리기 선은 한 움직임: 처음 걸음이 꼭대기 걸음보다 훨씬 작다(멈춘 데서 부드럽게 출발)
        let line: Vec<f64> = s.q.iter().zip(&s.wp).filter(|(_, w)| (2..=4).contains(*w)).map(|(q, _)| q[0]).collect();
        let steps: Vec<f64> = line.windows(2).map(|w| w[1] - w[0]).collect();
        assert!(steps.iter().all(|&d| d >= -1e-12), "곧은 선은 앞으로만");
        let peak = steps.iter().copied().fold(0.0, f64::max);
        assert!(steps[0] < 0.2 * peak && peak > 0.0, "처음 {} 꼭대기 {peak}", steps[0]);
        // 꼭대기 속도 ≤ JOINT_SPEED
        assert!(steps.iter().all(|&d| d * CMD_HZ as f64 <= JOINT_SPEED + 1e-9));
    }

    #[test]
    fn perturbations_fixed_and_in_range() {
        let a = perturbations(ROBUST_N, 0.3);
        let b = perturbations(ROBUST_N, 0.3);
        assert_eq!(a.len(), ROBUST_N);
        // 언제나 같은 세계
        assert!(a.iter().zip(&b).all(|(x, y)| x.dxy == y.dxy && x.mass == y.mass && x.joint_off == y.joint_off));
        let lim = POS_ERR + CAM_BIAS + 1e-12;
        for p in &a {
            assert!(p.dxy.iter().all(|d| d.abs() <= lim) && p.yaw.abs() <= YAW_ERR_DEG.to_radians());
            assert!(p.mass >= MASS_RANGE.0 && p.mass <= MASS_RANGE.1 && p.friction >= FRICTION_RANGE.0 && p.friction <= FRICTION_RANGE.1);
            assert!(p.grip_force >= GRIP_FORCE_RANGE.0 && p.grip_force <= GRIP_FORCE_RANGE.1);
            assert!(p.kp.iter().chain(&p.frictionloss).all(|k| (k - 1.0).abs() <= SERVO_ERR));
            assert!(p.joint_off.iter().all(|o| o.abs() <= JOINT_OFF_DEG.to_radians()));
        }
        // 라틴 하이퍼큐브: 집게 힘 범위를 ROBUST_N 칸으로 나누면 칸마다 하나
        let mut cell: Vec<usize> = a.iter().map(|p| ((p.grip_force - GRIP_FORCE_RANGE.0) / (GRIP_FORCE_RANGE.1 - GRIP_FORCE_RANGE.0) * ROBUST_N as f64) as usize).collect();
        cell.sort_unstable();
        assert_eq!(cell, (0..ROBUST_N).collect::<Vec<_>>());
    }

    /// 팔 메쉬(`pam-arm models fetch`)가 있을 때만: 배율 1 · 옮김 0 섭동 세계는 기본 세계와 판정이 같고, 옮긴 세계는 물체가 그만큼 옮겨 놓인다
    #[test]
    fn arm_world_loads_from_a_worktree_without_meshes() {
        // 이 시험은 git worktree 에서도 돈다: kin::robot_xml 이 메쉬가 모두 있는 저장소(본 저장소)를 골라 물리 장면이 메쉬를 연다.
        // 메쉬를 받은 저장소가 하나도 없으면(새 클론) 건너뜀
        let roots = kin::data_roots();
        let Some(robot) = kin::robot_xml_in(&roots) else {
            eprintln!("메쉬 있는 저장소 없음(찾은 곳 {roots:?}): 건너뜀");
            return;
        };
        assert_eq!(kin::robot_xml(), robot);
        let w = arm_world(&robot_text(&robot).unwrap(), &robot);
        assert!(w.is_ok(), "물리 장면 읽기 실패: {:?}", w.err());
        // 메쉬가 빠진 가짜 worktree 뿌리만으로는 고르지 않음
        let t = std::env::temp_dir().join(format!("pam_wt_{}", std::process::id()));
        std::fs::create_dir_all(t.join("kin").join("so101").join("assets")).unwrap();
        std::fs::copy(&robot, t.join("kin").join("so101").join("so101_task_robot.xml")).unwrap();
        assert!(kin::robot_xml_in(std::slice::from_ref(&t)).is_none());
        assert_eq!(kin::robot_xml_in(&[t.clone(), robot.parent().unwrap().parent().unwrap().parent().unwrap().to_path_buf()]), Some(robot.clone()));
        let _ = std::fs::remove_dir_all(&t);
    }

    /// 조각이 많은 물체로 찬 책상에서도 모두 책상 위에 선다(접촉 수가 모자라면 뒤의 것이 책상을 뚫고 떨어진다)
    #[test]
    fn a_full_desk_holds_every_object() {
        let f = std::env::temp_dir().join(format!("pam_full_{}.txt", std::process::id()));
        let cups: String = (0..15).map(|i| format!("cup {:.3} {:.3} 0.06 0.07 0.003 240 240 240\n", 0.24 + 0.1 * (i / 5) as f64, -0.24 + 0.12 * (i % 5) as f64)).collect();
        std::fs::write(&f, cups + "box 0.55 0.0 0 0.05 0.05 0.05 200 40 40\n").unwrap();
        let sc = crate::sim::load_scene(&f).unwrap();
        let _ = std::fs::remove_file(f);
        let m = Model::new(&crate::calib::real_xml(), &sc).unwrap();
        let ps = PhysScene::new(&m, &kin::model_from_ticks(&[0.0; 6], &crate::source::REST)).unwrap();
        let off: Vec<f64> = sc.objs.iter().enumerate().map(|(i, o)| ps.settled_off(i, o.center)).collect();
        let n = ps.w.contacts().len();
        assert!(n > 256 && off.iter().all(|d| *d < 0.005), "{n} {off:?}");
    }

    unsafe extern "C" {
        fn pp_world_set_applied(w: *mut std::ffi::c_void, qfrc: *const f64) -> c_int;
    }

    /// 미닫이 하나를 f(시각 s) N 으로 secs 동안 민 자취(m, 단계마다). 팔은 쉬는 자세
    fn push(ps: &mut PhysScene, i: usize, secs: f64, f: impl Fn(f64) -> f64) -> Vec<f64> {
        let v = ps.w.dofadr(ps.w.id(Kind::Joint, &format!("o{i}")).unwrap());
        (0..(secs / STEP_S).round() as usize)
            .map(|k| {
                let mut q = vec![0.0; ps.w.nv];
                q[v] = f(k as f64 * STEP_S);
                unsafe { pp_world_set_applied(ps.w.ptr(), q.as_ptr()) };
                ps.run_servo(1);
                ps.slid(i).unwrap().at
            })
            .collect()
    }

    fn open(name: &str) -> (Scene, Model) {
        let sc = crate::sim::load_scene(Path::new(&format!("scenes/{name}.txt"))).unwrap();
        let m = Model::new(&kin::robot_xml(), &sc).unwrap();
        (sc, m)
    }

    const DRAWERS: [&str; 4] = ["drawer_low", "drawer_mid", "drawer_high", "drawer_yaw"];
    const BUTTONS: [&str; 3] = ["button_soft", "button_mid", "button_stiff"];

    fn slide_of(sc: &Scene, i: usize) -> crate::sim::Slide {
        match &sc.objs[i].joint { Joint::Slide(s) => s.clone(), j => panic!("{j:?}") }
    }

    /// 건드리지 않으면 10 s 동안 그대로이고, 쌍둥이가 장면을 거절하지 않는다(쉬는 팔과 닿지 않고 자리 잡으며 움직이지 않음)
    #[test]
    fn slides_stay_put() {
        for n in DRAWERS.iter().chain(&BUTTONS) {
            let (sc, m) = open(n);
            let mut ps = PhysScene::new(&m, &sc.q0).unwrap();
            assert!(ps.arm_touch().is_empty(), "{n}: {:?}", ps.arm_touch());
            assert!((0..sc.objs.len()).all(|i| ps.settled_off(i, sc.objs[i].center) < 1e-6), "{n}");
            assert!(ps.slid(0).is_none() && ps.slid(1).unwrap().at.abs() < 1e-5, "{n}: {:?}", ps.slid(1));
            let x = push(&mut ps, 1, 10.0, |_| 0.0);
            ps.w.forward();
            assert!(x.iter().all(|x| x.abs() < 1e-4) && ps.deltas().iter().all(Option::is_none), "{n}: {:?}", x.last());
        }
    }

    /// 서랍을 정한 힘 f 로 끈다: 마찰보다 작으면 서 있고, 크면 x = (f − 마찰) / 질량 · dt² · n(n + 1) / 2(단계마다 속도 먼저), 끝에서 멈춘다.
    /// 손잡이는 서랍과 함께 간다
    #[test]
    fn drawer_moves_as_far_as_the_hand_calculation() {
        for n in DRAWERS {
            let (sc, m) = open(n);
            let (j, mass) = (slide_of(&sc, 1), m.mass[1] + m.mass[2]);
            let mut ps = PhysScene::new(&m, &sc.q0).unwrap();
            let x = *push(&mut ps, 1, 10.0, |_| 0.9 * j.friction).last().unwrap();
            assert!(x < 1e-4, "{n}: 마찰의 90 % 에 {x} m");
            ps.restart(&sc.q0);
            let x = push(&mut ps, 1, 0.2, |_| j.friction + 0.2);
            for k in [50usize, 100] {
                let hand = 0.2 / mass * STEP_S * STEP_S * (k * (k + 1) / 2) as f64;
                assert!((x[k - 1] - hand).abs() < 1e-5, "{n}: {k} 단계 {} 손셈 {hand}", x[k - 1]);
            }
            assert!(!ps.slid(1).unwrap().end());
            push(&mut ps, 1, 2.0, |_| j.friction + 0.2);
            ps.w.forward();
            let s = ps.slid(1).unwrap();
            assert!(s.end() && (s.at - j.range).abs() < 1e-3 && ps.slid(2) == Some(s), "{n}: {s:?}");
            // 마지막 변환은 세 물체 가운데 서랍과 손잡이만, 축을 따라 그만큼
            let d = ps.deltas();
            assert!(d[0].is_none() && [1, 2].iter().all(|&i| { let t = d[i].unwrap(); (0..3).all(|k| (t[9 + k] - s.at * j.axis[k]).abs() < 1e-6) }), "{n}: {d:?}");
        }
    }

    /// 버튼을 천천히 누르면 x = (힘 + 무게 − 마찰) / 용수철, 끝까지 누르면 다 눌림, 놓으면 마찰이 남기는 (마찰 + 무게) / 용수철 안으로 돌아온다
    #[test]
    fn button_sinks_as_far_as_the_hand_calculation() {
        for n in BUTTONS {
            let (sc, m) = open(n);
            let (j, w) = (slide_of(&sc, 1), m.mass[1] * 9.81);
            let mut ps = PhysScene::new(&m, &sc.q0).unwrap();
            let f = 0.003 * j.spring + j.friction - w;
            let x = *push(&mut ps, 1, 1.5, |t| f * t.min(1.0)).last().unwrap();
            assert!((x - 0.003).abs() < 1e-4 && !ps.slid(1).unwrap().end(), "{n}: {x}");
            push(&mut ps, 1, 1.0, |t| f * (1.0 + t));
            let s = ps.slid(1).unwrap();
            assert!(s.end() && s.at < s.range + 2e-4, "{n}: {s:?}");
            let x = *push(&mut ps, 1, 0.5, |_| 0.0).last().unwrap();
            assert!(x.abs() < (j.friction + w) / j.spring + 1e-5, "{n}: {x}");
        }
    }

    /// 집게 끝을 길목마다 곧게 옮긴다: (집게 끝 m, 집게 rad, 걸리는 s). 고정 턱에서 움직이는 턱 쪽이 세계에서 way(rad)를 보게 손목을 돌린다.
    /// 실물에서 카메라 줄이 걸리지 않는 돌림(kin::ROLL)을 벗어나면 실패다
    fn drive_tip(ps: &mut PhysScene, robot: &kin::Robot, q: &mut [f64; 6], way: f64, path: &[(V3, f64, f64)], see: &mut dyn FnMut(&PhysScene)) {
        for &(to, grip, secs) in path {
            let mut g = if q[1] == crate::sim::REST_Q[1] { robot.reach_seeds(to, crate::sim::IK_SEED)[0].1 } else { std::array::from_fn(|k| q[k]) };
            for _ in 0..8 {
                let z = kin::col(&robot.tcp(&[g[0], g[1], g[2], g[3], g[4], 0.0]).r, 2);
                let off = (way - z[1].atan2(z[0]) + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;
                // 위에서 내려다보는 손: 돌림이 커지면 닫는 축도 세계에서 그만큼 돈다
                g[4] += off;
                g = robot.tcp_ik_free(to, &g).unwrap_or_else(|| panic!("닿지 않음 {to:?}")).0;
            }
            let t = robot.tcp(&[g[0], g[1], g[2], g[3], g[4], 0.0]);
            let z = kin::col(&t.r, 2);
            assert!(kin::norm(kin::sub(t.p, to)) < 0.001 && (z[1].atan2(z[0]) - way).cos() > 0.999, "{to:?} {:?} {z:?}", t.p);
            assert!((kin::ROLL.0..=kin::ROLL.1).contains(&g[4]), "손목 돌림 {} rad 는 실물이 못 간다", g[4]);
            let b = [g[0], g[1], g[2], g[3], g[4], grip];
            ps.segment(q, &b, (secs * STEPS_PER_S as f64) as usize, &mut |ps, _| see(ps));
            *q = b;
        }
    }

    /// 가상 팔이 정말 할 수 있는 일인가, 실물 손목이 도는 범위 안에서: 손잡이 막대를 길이 쪽(50 mm)으로 양 끝에서 쥐고 끌면 50 mm 넘게 열려
    /// 손을 떼도 그대로이고, 닫은 집게로 누르면 버튼이 끝까지 눌린다. 그동안 팔은 손잡이(두 패드로만) · 버튼에만 닿는다
    #[test]
    fn the_arm_can_pull_and_press_them() {
        let robot = kin::load(&kin::robot_xml()).unwrap();
        let d = kin::DESK_Z;
        for n in DRAWERS {
            let (sc, m) = open(n);
            let a = slide_of(&sc, 1).axis;
            let bar = &sc.objs[2].parts[0];
            let bar = kin::scale(bar.iter().copied().fold([0.0; 3], kin::add), 1.0 / bar.len() as f64);
            // 막대 길이 방향에서 10° 비낀 두 쪽: 똑바로면 돌림이 범위 끝(±90° 안팎)에 걸린다. 장면마다 손목이 갈 수 있는 쪽
            let way = (-a[1]).atan2(-a[0]) - 80f64.to_radians();
            let u = [way.cos(), way.sin(), 0.0];
            // 고정 턱과 막대 끝 사이 8 mm 에서 ±4 mm 틀려도 된다
            for room in [0.004, 0.008, 0.012] {
                let mut ps = PhysScene::new(&m, &sc.q0).unwrap();
                let (mut q, mut t) = (sc.q0, vec![]);
                let mut see = |ps: &PhysScene| t.extend(ps.arm_touch());
                let at = |pull: f64, h: f64| { let p = kin::add(bar, kin::add(kin::scale(a, pull), kin::scale(u, -0.0257 - room))); [p[0], p[1], d + h] };
                let (h, wide, shut) = (0.040, 1.58, -0.15);
                drive_tip(&mut ps, &robot, &mut q, way, &[(at(0.0, 0.11), wide, 3.0), (at(0.0, h), wide, 2.0), (at(0.0, h), shut, 1.5)], &mut see);
                ps.hold_grip();
                drive_tip(&mut ps, &robot, &mut q, way, &[(at(0.07, h), shut, 3.0)], &mut see);
                ps.grip_held = None;
                drive_tip(&mut ps, &robot, &mut q, way, &[(at(0.07, h), wide, 1.0), (at(0.07, 0.10), wide, 2.0)], &mut see);
                let s = ps.slid(1).unwrap();
                assert!(s.at > 0.05 && ps.arm_touch().is_empty(), "{n} {room}: {s:?}");
                assert!(t.iter().all(|t| t.0 == 2 && t.1 < 2), "{n} {room}: 손잡이 말고도 닿음 {:?}", t.iter().collect::<std::collections::BTreeSet<_>>());
            }
        }
        for n in BUTTONS {
            let (sc, m) = open(n);
            for way in [-75.0f64, 0.0, 75.0] {
                let mut ps = PhysScene::new(&m, &sc.q0).unwrap();
                let (mut q, mut t, mut end) = (sc.q0, vec![], false);
                let mut see = |ps: &PhysScene| { t.extend(ps.arm_touch()); end |= ps.slid(1).unwrap().end(); };
                let at = |h: f64| [0.24, 0.0, d + h];
                // `seq press` 처럼 손끝(기준점 6 mm 아래)을 윗면(40 mm)에서 12 mm 아래로: 딱딱한 버튼의 4 N 은 어깨를 7 mm 쯤 처지게 한다
                let down = 0.034;
                drive_tip(&mut ps, &robot, &mut q, way.to_radians(), &[(at(0.08), -0.15, 3.0), (at(down), -0.15, 2.0), (at(down), -0.15, 0.5), (at(0.08), -0.15, 2.0)], &mut see);
                assert!(end && ps.slid(1).unwrap().at < 1e-3 && t.iter().all(|t| t.0 == 1), "{n} {way}: {:?} {t:?}", ps.slid(1));
            }
        }
    }

    /// 물리에 손잡이만 넣어도(집는 물체 둘레만 남길 때) 미닫이는 그대로다
    #[test]
    fn a_handle_alone_still_slides() {
        let sc = crate::sim::load_scene(Path::new("scenes/drawer_low.txt")).unwrap();
        let m = Model::from_hulls(&kin::robot_xml(), &sc, &hulls(&sc), Some(&[2])).unwrap();
        let mut ps = PhysScene::new(&m, &sc.q0).unwrap();
        push(&mut ps, 0, 1.0, |_| 1.0);
        assert!(ps.slid(0).unwrap().end());
        assert!(PhysScene::placed(&m, &sc.q0, Some((0, [0.01, 0.0], 0.0))).is_err());
    }

    #[test]
    fn identity_perturbation_matches_nominal() {
        let robot = kin::robot_xml();
        if kin::load(&robot).is_err() {
            eprintln!("{} 없음: 건너뜀", robot.display());
            return;
        }
        let sc = crate::sim::load_scene(Path::new("scenes/real_foam.txt")).unwrap();
        let m = Model::new(&robot, &sc).unwrap();
        let one = Perturb::NONE;
        // 물체 위로 갔다 내려와 닫고 드는 짧은 길(맞고 틀림은 상관없이 두 세계가 같아야 한다)
        let up = [0.0, -0.6, 0.6, 1.2, 0.0, 1.5];
        let wps = vec![("start", sc.q0), ("pre", up), ("grasp", [0.0, -0.3, 0.8, 0.9, 0.0, 1.5]), ("close", [0.0, -0.3, 0.8, 0.9, 0.0, -0.19]), ("lift", [0.0, -0.6, 0.6, 1.2, 0.0, -0.19])];
        let a = batch(&m, &sc.q0, std::slice::from_ref(&wps), 0).unwrap().remove(0);
        let b = batch(&m.perturbed(0, &one).unwrap(), &sc.q0, std::slice::from_ref(&wps), 0).unwrap().remove(0);
        assert_eq!(a.json, b.json);
        assert_eq!((&a.traj.q, &a.traj.wp), (&b.traj.q, &b.traj.wp));
        let (p0, p1) = (PhysScene::new(&m, &sc.q0).unwrap().pose(0).0, PhysScene::placed(&m, &sc.q0, Some((0, [0.004, -0.003], 0.0))).unwrap().pose(0).0);
        assert!((p1[0] - p0[0] - 0.004).abs() < 5e-4 && (p1[1] - p0[1] + 0.003).abs() < 5e-4);
    }

    /// 물체만 있는 세계(팔 없음). 책상을 deg 만큼 기울인 것과 같게 중력을 +x 로 기울인다
    fn toys(objs: Vec<Toy>, names: &[&str], deg: f64) -> World {
        let (s, c) = deg.to_radians().sin_cos();
        let names: Vec<String> = names.iter().map(|n| n.to_string()).collect();
        let robot = format!("<option gravity=\"{} 0 {}\"/>", 9.81 * s, -9.81 * c);
        let mut w = World::load_str(&scene_xml(&robot, &objs, &names, &[], &[]), Path::new(".")).unwrap();
        w.forward();
        w
    }
    type Toy = (V3, Vec<Vec<V3>>, f64);
    /// 몸체 틀의 점들을 돌린다(y 축으로 deg)
    fn lean(ps: Vec<Vec<V3>>, deg: f64) -> Vec<Vec<V3>> {
        let (s, c) = deg.to_radians().sin_cos();
        ps.into_iter().map(|p| p.into_iter().map(|[x, y, z]| [c * x + s * z, y, -s * x + c * z]).collect()).collect()
    }
    /// 가장 낮은 점이 책상에서 gap 위에 오게 놓는다
    fn above(ps: Vec<Vec<V3>>, gap: f64, m: f64) -> Toy {
        let lo = ps.iter().flatten().map(|p| p[2]).fold(f64::INFINITY, f64::min);
        ([0.0, 0.0, kin::DESK_Z + gap - lo], ps, m)
    }
    fn block(x: f64, y: f64, z: f64) -> Vec<Vec<V3>> {
        vec![(0..8).map(|i| [if i & 1 == 0 { -0.5 } else { 0.5 } * x, if i & 2 == 0 { -0.5 } else { 0.5 } * y, if i & 4 == 0 { -0.5 } else { 0.5 } * z]).collect()]
    }
    /// 축이 z 인 고리(테이프 롤): 바깥 · 안 반지름, 폭. n 조각
    fn ring(ro: f64, ri: f64, wid: f64, n: usize) -> Vec<Vec<V3>> {
        let at = |r: f64, k: usize, z: f64| { let t = std::f64::consts::TAU * k as f64 / n as f64; [r * t.cos(), r * t.sin(), z] };
        (0..n).map(|k| [ro, ri].iter().flat_map(|&r| [k, k + 1].into_iter().flat_map(move |j| [at(r, j, -wid / 2.0), at(r, j, wid / 2.0)])).collect()).collect()
    }
    /// 축이 y 인 꽉 찬 원통(n 각기둥)
    fn rod(r: f64, len: f64, n: usize) -> Vec<Vec<V3>> {
        vec![(0..n).flat_map(|k| { let t = std::f64::consts::TAU * (k as f64 + 0.5) / n as f64; [[r * t.sin(), -len / 2.0, -r * t.cos()], [r * t.sin(), len / 2.0, -r * t.cos()]] }).collect()]
    }
    /// 물체 i 의 몸체 원점과 세운 축(몸체 z)의 기울기(도)
    fn at(w: &World, i: usize) -> (V3, f64) {
        let (p, q) = w.body_pose(w.id(Kind::Body, &format!("o{i}")).unwrap());
        (p, kin::quat_mat(q)[2][2].clamp(-1.0, 1.0).acos().to_degrees())
    }

    /// 비탈: 놓인 물체는 atan(마찰) 가까이에서 미끄러지기 시작한다
    #[test]
    fn a_block_slides_at_the_friction_angle() {
        let slid = |name: &str, deg: f64| {
            let mut w = toys(vec![above(block(0.05, 0.05, 0.02), 0.0, 0.05)], &[name], deg);
            w.step(None, STEPS_PER_S);
            let a = at(&w, 0).0[0];
            w.step(None, STEPS_PER_S);
            at(&w, 0).0[0] - a
        };
        for (n, mu) in [("block", HARD_MU), ("foam", SOFT_MU)] {
            let a = mu.atan().to_degrees();
            println!("{n}: {:.2}° | {:?} mm", a, [-3.0, -1.0, 1.0, 3.0].map(|d| slid(n, a + d) * 1e3));
            assert!(slid(n, a - 1.0) < 0.001 && slid(n, a + 1.0) > 0.03, "{n}");
        }
    }

    /// 5 mm 위에서 놓기: 튀는 높이와 멈춰 서는 데 걸린 시간
    #[test]
    fn a_dropped_thing_does_not_bounce() {
        let things: Vec<(&str, Vec<Vec<V3>>, f64)> = vec![
            ("block", block(0.05, 0.05, 0.03), 0.05),
            ("tape", ring(0.045, 0.038, 0.044, 24), 0.1),
            ("tape", lean(ring(0.045, 0.038, 0.044, 24), 90.0), 0.1),
            ("pen", rod(0.005, 0.14, 24), 0.005),
            ("toothpaste", block(0.04, 0.14, 0.015), 0.08),
            ("cap", ring(0.015, 0.0135, 0.012, 24), 0.004),
            ("foam", block(0.05, 0.05, 0.05), 0.02),
        ];
        for (n, ps, m) in things {
            let mut w = toys(vec![above(ps, 0.005, m)], &[n], 0.0);
            let z0 = at(&w, 0).0[2] - 0.005;
            let (mut hit, mut up) = (None, 0.0f64);
            let mut way = vec![];
            for k in 0..2 * STEPS_PER_S {
                w.step(None, 1);
                let z = at(&w, 0).0[2] - z0;
                if z < 1e-4 && hit.is_none() { hit = Some(k); }
                if hit.is_some() { up = up.max(z); }
                way.push(at(&w, 0));
            }
            // 끝 자리에서 0.1 mm · 0.5° 안에 든 채로 남는 때. 속도로 보면 안 된다: 접촉이 많은 가벼운 것은 한 단계짜리 0.02 m/s 떨림(0.03 mm)이 남는다
            let end = way[way.len() - 1];
            let last = way.iter().rposition(|p| kin::norm(kin::sub(p.0, end.0)) > 1e-4 || (p.1 - end.1).abs() > 0.5).unwrap_or(0);
            let t = (last as f64 - hit.unwrap() as f64).max(0.0) * STEP_S;
            println!("{n}: 튄 높이 {:.2} mm, 닿은 뒤 {:.3} s 에 섬, 끝 높이 {:.2} mm", up * 1e3, t, (at(&w, 0).0[2] - z0) * 1e3);
            assert!(up < 0.001 && t < 0.3, "{n}: {up} {t}");
        }
    }

    /// 쌓은 것과 조금 겹쳐 놓인 것: 튕겨 나가지 않는다
    #[test]
    fn stacked_things_stay() {
        for lap in [0.0, 0.0009, 0.003] {
            let h = 0.03;
            let mut objs = vec![above(block(0.06, 0.06, h), 0.0, 0.1)];
            objs.push(above(ring(0.03, 0.025, 0.02, 24), h - lap, 0.03));
            objs.push(above(block(0.05, 0.05, 0.02), h + 0.02 - 2.0 * lap, 0.02));
            let start: Vec<V3> = objs.iter().map(|o| o.0).collect();
            let mut w = toys(objs, &["block", "tape", "box"], 0.0);
            let mut fast = 0.0f64;
            for _ in 0..STEPS_PER_S {
                w.step(None, 1);
                fast = fast.max(w.qvel().chunks(6).map(|v| kin::norm([v[0], v[1], v[2]])).fold(0.0, f64::max));
            }
            let off = (0..3).map(|i| kin::norm(kin::sub(at(&w, i).0, start[i]))).fold(0.0, f64::max);
            println!("겹침 {:.1} mm: 가장 빠를 때 {fast:.3} m/s, 1 s 뒤 {:.2} mm", lap * 1e3, off * 1e3);
            assert!(fast < 0.5 && off < 0.002 + 2.0 * lap, "{lap}: {fast} {off}");
        }
    }

    /// 볼록 조각으로 나눈 것의 무게중심 · 관성이 손으로 셈한 값과 맞나: 책상에 놓고 힘을 주지 않은 채 MuJoCo 가 센 값
    #[test]
    fn hollow_things_weigh_like_hollow_things() {
        // 컵: 바깥 지름 70, 높이 60, 벽 · 바닥 3 mm(sim::cup_mesh 와 같은 조각)
        let (ro, ri, h, t) = (0.035, 0.032, 0.06, 0.003);
        let mut cup: Vec<Vec<V3>> = ring(ro, ri, h, 24);
        cup.push(ring(ri, ri * 0.999, t, 24).concat().into_iter().map(|p| [p[0], p[1], p[2] - h / 2.0 + t / 2.0]).collect());
        let k = (std::f64::consts::TAU / 24.0).sin() / (std::f64::consts::TAU / 24.0);
        let (wall, base) = (k * (ro * ro - ri * ri) * h, k * ri * ri * t);
        let com = base * (-h / 2.0 + t / 2.0) / (wall + base);
        let ws = shares(&cup);
        let got = ws.iter().zip(&cup).map(|(w, p)| w * p.iter().map(|q| q[2]).sum::<f64>() / p.len() as f64).sum::<f64>();
        println!("컵 무게중심 높이: 셈 {:.2} mm, 조각 {:.2} mm", (com + h / 2.0) * 1e3, (got + h / 2.0) * 1e3);
        assert!((got - com).abs() < 0.0005);
    }
}
