//! pam-physics 계획기(physics/include/pamphys/plan.h)의 경로 스윕 감싸기: 장면(볼록 물체) + 관절 경로 → 최소 간격 · 부딪는 것 · 구간.
//! 물리 시뮬 없이 기구학 + GJK 만 쓴다. 로봇 모델은 처음 한 번 MJCF 를 컴파일해 data/cache/*.mjb 로 두고 다음부터는 그것을 연다.
use kin::V3;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};

const ABI: c_int = 7;

#[repr(C)]
struct RawPath {
    n: c_int,
    q: *const f64,
    skip: *const c_int,
    pad_desk: *const f64,
    carry: *const c_int,
    margin: f64,
}

#[repr(C)]
struct RawSweep {
    status: c_int,
    detail: c_int,
    who: c_int,
    segment: c_int,
    t: f64,
    min_clearance: f64,
    start_overlap: c_int,
    arm_part: [c_char; 48],
    reason: [c_char; 128],
    time_us: f64,
}

unsafe extern "C" {
    fn pp_abi_version() -> c_int;
    fn pp_sizeof(which: c_int) -> std::ffi::c_ulong;
    fn pp_planner_create(xml: *const c_char, nthread: c_int, err: *mut c_char, errlen: c_int) -> *mut c_void;
    fn pp_planner_destroy(p: *mut c_void);
    fn pp_planner_set_desk_z(p: *mut c_void, z: f64);
    fn pp_scene_add_convex(p: *mut c_void, name: *const c_char, verts: *const f32, piece_nvert: *const c_int, npiece: c_int, pos: *const f64, quat: *const f64) -> c_int;
    fn pp_scene_set_pose(p: *mut c_void, object: c_int, pos: *const f64, quat: *const f64) -> c_int;
    fn pp_sweep(p: *mut c_void, paths: *const RawPath, n: c_int, out: *mut RawSweep) -> c_int;
    fn pp_place_blocked(p: *mut c_void, object: c_int, pos: *const f64, quat: *const f64) -> c_int;
    fn pp_model_save(xml: *const c_char, mjb: *const c_char, err: *mut c_char, errlen: c_int) -> c_int;
}

/// 경로 하나: 경유점(모델 관절각 rad), 구간마다 뺄 물체 둘 · 턱 패드 책상 여유(m) · 들린 물체
#[derive(Clone, Debug, Default)]
pub struct Path6 {
    pub q: Vec<[f64; 6]>,
    pub skip: Vec<[i32; 2]>,
    pub pad_desk: Vec<f64>,
    pub carry: Vec<i32>,
    pub margin: f64,
}

/// 스윕 결과
#[derive(Clone, Debug)]
pub struct Sweep {
    pub ok: bool,
    /// 가장 가까웠던 것: 물체 번호, -1 책상, -2 점 지도
    pub who: i32,
    pub segment: i32,
    pub min_clearance: f64,
    pub start_overlap: i32,
    pub arm_part: String,
}

pub struct Planner {
    p: *mut c_void,
    names: Vec<String>,
}
// 플래너는 한 번에 한 스레드에서만 부른다(&mut self), 안의 일꾼 스레드는 C++ 가 다룬다
unsafe impl Send for Planner {}

fn cstr(b: &[c_char]) -> String {
    unsafe { CStr::from_ptr(b.as_ptr()) }.to_string_lossy().into_owned()
}

/// z 축 둘레 yaw 의 사원수(w x y z)
fn quat_z(yaw: f64) -> [f64; 4] {
    let (s, c) = (0.5 * yaw).sin_cos();
    [c, 0.0, 0.0, s]
}

/// 로봇 MJCF 의 컴파일된 모델 파일: data/cache/plan_<MJCF 글 · 메쉬 크기 해시>.mjb, 없으면 만든다
pub fn model_file(robot_xml: &Path, cache: &Path) -> Result<PathBuf, String> {
    let text = std::fs::read(robot_xml).map_err(|e| format!("{}: {e}", robot_xml.display()))?;
    let mut h = crate::moveto::Fnv::new();
    h.eat(&text);
    h.eat(robot_xml.to_string_lossy().as_bytes());
    // 메쉬 파일이 바뀌면 다시: 모델 폴더 안 파일 크기 · 고친 때
    if let Ok(rd) = std::fs::read_dir(robot_xml.parent().unwrap_or(Path::new(".")).join("assets")) {
        let mut v: Vec<(String, u64, u64)> = rd
            .filter_map(|e| e.ok())
            .filter_map(|e| {
                let m = e.metadata().ok()?;
                let t = m.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_secs();
                Some((e.file_name().to_string_lossy().into_owned(), m.len(), t))
            })
            .collect();
        v.sort();
        for (n, l, t) in v {
            h.eat(n.as_bytes());
            h.eat(&l.to_le_bytes());
            h.eat(&t.to_le_bytes());
        }
    }
    h.eat(&ABI.to_le_bytes());
    let out = cache.join(format!("plan_{:016x}.mjb", h.0));
    if out.is_file() {
        return Ok(out);
    }
    std::fs::create_dir_all(cache).map_err(|e| format!("{}: {e}", cache.display()))?;
    let tmp = cache.join(format!("plan_{:016x}.{}.part", h.0, std::process::id()));
    let (x, m) = (CString::new(robot_xml.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?, CString::new(tmp.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?);
    let mut err = [0 as c_char; 512];
    if unsafe { pp_model_save(x.as_ptr(), m.as_ptr(), err.as_mut_ptr(), 512) } != 0 || !tmp.is_file() {
        return Err(format!("{}: {}", robot_xml.display(), cstr(&err)));
    }
    std::fs::rename(&tmp, &out).map_err(|e| e.to_string())?;
    Ok(out)
}

impl Planner {
    /// model: 로봇 MJCF 또는 .mjb. 책상 높이 desk_z
    pub fn open(model: &Path, nthread: usize, desk_z: f64) -> Result<Planner, String> {
        unsafe {
            if pp_abi_version() != ABI || pp_sizeof(3) as usize != std::mem::size_of::<RawPath>() || pp_sizeof(4) as usize != std::mem::size_of::<RawSweep>() {
                return Err(format!("pamphys plan ABI {} (want {ABI}) or struct sizes differ: rebuild", pp_abi_version()));
            }
        }
        let x = CString::new(model.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
        let mut err = [0 as c_char; 512];
        let p = unsafe { pp_planner_create(x.as_ptr(), nthread.max(1) as c_int, err.as_mut_ptr(), 512) };
        if p.is_null() {
            return Err(format!("{}: {}", model.display(), cstr(&err)));
        }
        unsafe { pp_planner_set_desk_z(p, desk_z) };
        Ok(Planner { p, names: vec![] })
    }

    /// 볼록 조각들(물체 틀 점) 물체를 pos · yaw 에: 물체 번호
    pub fn add(&mut self, name: &str, pieces: &[Vec<V3>], pos: V3, yaw: f64) -> Result<i32, String> {
        let verts: Vec<f32> = pieces.iter().flatten().flat_map(|p| p.map(|x| x as f32)).collect();
        let nv: Vec<c_int> = pieces.iter().map(|p| p.len() as c_int).collect();
        let n = CString::new(name).map_err(|e| e.to_string())?;
        let q = quat_z(yaw);
        let i = unsafe { pp_scene_add_convex(self.p, n.as_ptr(), verts.as_ptr(), nv.as_ptr(), nv.len() as c_int, pos.as_ptr(), q.as_ptr()) };
        if i < 0 {
            return Err(format!("{name}: no convex pieces"));
        }
        self.names.push(name.to_string());
        Ok(i)
    }

    /// 상자(반치수)
    #[cfg(test)]
    pub fn add_box(&mut self, name: &str, half: V3, pos: V3, yaw: f64) -> Result<i32, String> {
        let c: Vec<V3> = (0..8).map(|k| [if k & 1 != 0 { half[0] } else { -half[0] }, if k & 2 != 0 { half[1] } else { -half[1] }, if k & 4 != 0 { half[2] } else { -half[2] }]).collect();
        self.add(name, &[c], pos, yaw)
    }

    pub fn set_pose(&mut self, obj: i32, pos: V3, yaw: f64) {
        let q = quat_z(yaw);
        unsafe { pp_scene_set_pose(self.p, obj, pos.as_ptr(), q.as_ptr()) };
    }

    pub fn name(&self, who: i32) -> String {
        match who {
            -1 => "desk".into(),
            -2 => "point map".into(),
            w if w >= 0 => self.names.get(w as usize).cloned().unwrap_or_default(),
            _ => String::new(),
        }
    }

    /// 경로들을 나눠 스윕
    pub fn sweep(&mut self, paths: &[Path6]) -> Vec<Sweep> {
        let flat: Vec<(Vec<f64>, Vec<c_int>, Vec<f64>, Vec<c_int>)> = paths
            .iter()
            .map(|p| {
                let ns = p.q.len().saturating_sub(1);
                let get = |v: &Vec<[i32; 2]>, k: usize| v.get(k).copied().unwrap_or([-1, -1]);
                (
                    p.q.iter().flatten().copied().collect(),
                    (0..ns).flat_map(|k| get(&p.skip, k)).collect(),
                    (0..ns).map(|k| p.pad_desk.get(k).copied().unwrap_or(0.0)).collect(),
                    (0..ns).map(|k| p.carry.get(k).copied().unwrap_or(-1)).collect(),
                )
            })
            .collect();
        let raw: Vec<RawPath> = paths.iter().zip(&flat).map(|(p, f)| RawPath { n: p.q.len() as c_int, q: f.0.as_ptr(), skip: f.1.as_ptr(), pad_desk: f.2.as_ptr(), carry: f.3.as_ptr(), margin: p.margin }).collect();
        let mut out: Vec<RawSweep> = (0..paths.len()).map(|_| unsafe { std::mem::zeroed() }).collect();
        unsafe { pp_sweep(self.p, raw.as_ptr(), raw.len() as c_int, out.as_mut_ptr()) };
        out.iter().map(|r| Sweep { ok: r.status == 0, who: r.who, segment: r.segment, min_clearance: r.min_clearance, start_overlap: r.start_overlap, arm_part: cstr(&r.arm_part) }).collect()
    }

    /// 물체 obj 를 pos · yaw 에 놓으면 겹치는 물체(점 지도 = -2), 비었으면 None
    pub fn place_blocked(&mut self, obj: i32, pos: V3, yaw: f64) -> Option<i32> {
        let q = quat_z(yaw);
        let r = unsafe { pp_place_blocked(self.p, obj, pos.as_ptr(), q.as_ptr()) };
        (r != -100).then_some(r)
    }
}

impl Drop for Planner {
    fn drop(&mut self) {
        unsafe { pp_planner_destroy(self.p) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn planner() -> Option<Planner> {
        let xml = kin::robot_xml();
        if !xml.is_file() {
            return None;
        }
        let dir = std::env::temp_dir().join(format!("pam_pp_test_{}", std::process::id()));
        let m = model_file(&xml, &dir).ok()?;
        let p = Planner::open(&m, 4, kin::DESK_Z).ok();
        let _ = std::fs::remove_dir_all(&dir);
        p
    }

    #[test]
    fn sweep_sees_a_box_in_the_way_and_skips_it_when_asked() {
        let Some(mut p) = planner() else { return };
        let robot = kin::load(&kin::robot_xml()).unwrap();
        // 집게 끝이 앞으로 내려가는 길: 그 끝자리에 상자
        let a = crate::source::model_q(&robot, &[2048.0, 1300.0, 2800.0, 2810.0, 2072.0, 1503.0]);
        let b = crate::source::model_q(&robot, &[2048.0, 2000.0, 2100.0, 2810.0, 2072.0, 1503.0]);
        let tip = robot.tcp(&b).p;
        p.add_box("block", [0.02, 0.02, 0.02], tip, 0.0).unwrap();
        let path = Path6 { q: vec![a, b], ..Default::default() };
        let r = p.sweep(&[path.clone(), Path6 { skip: vec![[0, -1]], ..path.clone() }]);
        assert!(!r[0].ok && r[0].who == 0 && r[0].segment == 0, "{r:?}");
        assert!(r[1].ok || r[1].who != 0, "{r:?}");
        // 같은 상자를 멀리 옮기면 통과, 놓을 자리 검사는 겹치는 상자를 낸다
        p.set_pose(0, [0.6, -0.4, 0.0], 0.0);
        assert!(p.sweep(&[path])[0].ok);
        p.add_box("other", [0.02, 0.02, 0.02], [0.3, 0.2, kin::DESK_Z + 0.02], 0.0).unwrap();
        assert_eq!(p.place_blocked(0, [0.31, 0.2, kin::DESK_Z + 0.02], 0.3), Some(1));
        assert_eq!(p.place_blocked(0, [0.4, 0.2, kin::DESK_Z + 0.02], 0.0), None);
    }

    /// 숫자가 아닌 관절값은 통과가 아니다(거리 비교가 모두 거짓이라 "충돌 없음"으로 나오던 것)
    #[test]
    fn a_path_that_is_not_a_number_is_refused() {
        let Some(mut p) = planner() else { return };
        let robot = kin::load(&kin::robot_xml()).unwrap();
        let a = crate::source::model_q(&robot, &[2048.0, 1300.0, 2800.0, 2810.0, 2072.0, 1503.0]);
        for (k, bad) in [(1, f64::NAN), (0, f64::INFINITY), (5, f64::NAN)] {
            let mut b = a;
            b[k] = bad;
            let r = p.sweep(&[Path6 { q: vec![a, b], ..Default::default() }, Path6 { q: vec![a, a], ..Default::default() }]);
            assert!(!r[0].ok && r[1].ok, "{k} {bad}: {r:?}");
        }
    }

    #[test]
    fn a_carried_box_hits_what_it_passes() {
        let Some(mut p) = planner() else { return };
        let robot = kin::load(&kin::robot_xml()).unwrap();
        let a = crate::source::model_q(&robot, &[2048.0, 1700.0, 2300.0, 2810.0, 2072.0, 1503.0]);
        let mut b = a;
        b[0] += 0.6;
        let ta = robot.tcp(&a).p;
        // 집게 끝에 매단 상자, 어깨를 돌린 길 중간에 다른 상자: 집게(팔)는 그 위로 지나가고 매단 상자만 닿는다
        p.add_box("held", [0.015, 0.015, 0.03], [ta[0], ta[1], ta[2] - 0.05], 0.0).unwrap();
        let mid = robot.tcp(&{ let mut m = a; m[0] += 0.3; m }).p;
        p.add_box("wall", [0.02, 0.02, 0.01], [mid[0], mid[1], ta[2] - 0.06], 0.0).unwrap();
        let path = Path6 { q: vec![a, b], skip: vec![[0, -1]], ..Default::default() };
        assert!(p.sweep(&[path.clone()])[0].ok, "{:?}", p.sweep(&[path.clone()]));
        let r = p.sweep(&[Path6 { carry: vec![0], ..path }]);
        assert!(!r[0].ok && r[0].who == 1 && r[0].arm_part == "carried object", "{r:?}");
    }
}
