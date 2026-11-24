//! 물리 잡기 계획(pam-physics `libpamplan.so`, `physics/include/pamphys/plan.h`)을 감싸기만: 기억 물체 → 장면 상자, 기억의 잡기 후보 → pp_candidate,
//! pp_plan 결과(후보별 판정 · 이유 · 관절 경유점 8 개 · 최소 간격)를 JSON 으로. 좌표는 계획기가 책상 z = 0, PAM 은 z = −0.015 라 z 만 옮김.
//! 계획기 하나는 한 스레드에서만 부른다(전용 스레드 + 요청 통로). 라이브러리는 실행 때 dlopen(없으면 /api/twin/plan 이 이유를 답함).

use serde_json::{Value, json};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::sync::mpsc::{Sender, channel};

const NWP: usize = 8;
const MAXQ: usize = 16;

#[repr(C)]
#[derive(Clone, Copy)]
struct Cand {
    object: c_int,
    pos: [f64; 3],
    approach: [f64; 3],
    width_dir: [f64; 3],
    width: f64,
    /// 0 = pos 가 두 패드 접촉점 가운데(기본), 1 = gripperframe
    tcp: c_int,
}
#[repr(C)]
struct PlanRes {
    status: c_int,
    detail: c_int,
    reason: [c_char; 128],
    nq: c_int,
    waypoint: [[f64; MAXQ]; NWP],
    min_clearance: f64,
    track_error: f64,
    time_us: [f64; 3],
    /// 가장 낮은 턱이 책상에 닿지 않게 접근 반대로 올린 거리(m, 얇은 물체)
    grasp_raise: f64,
    ik_pos_err: f64,
    ik_ori_err: f64,
    /// 기준점까지 수평 거리(m)
    reach: f64,
    /// 실제로 쓴 접근 방향(자동 앞 기울임이면 기울인 것 — 실행은 이 방향으로)
    approach_used: [f64; 3],
    tilt_deg: f64,
    /// 롤아웃 끝 대상 물체 자세 x, y, z, yaw(통과 못 한 후보는 NaN)
    object_end: [f64; 4],
}

/// physics/include/pamphys/plan.h PP_ABI_VERSION 과 같아야 함(구조체를 맞춘 판)
const ABI: c_int = 6;
const MAXPUSH: usize = 192;
#[repr(C)]
struct PushRes {
    status: c_int,
    detail: c_int,
    reason: [c_char; 128],
    nq: c_int,
    /// path 의 점 수: 시작점 위 6 cm → 시작점(1 cm 마다) → 목표까지 1 cm 마다 → 목표 위 6 cm
    npath: c_int,
    path: [[f64; MAXQ]; MAXPUSH],
    min_clearance: f64,
    object_end: [f64; 4],
    time_us: f64,
    /// 집게를 수직에서 앞쪽으로 기울인 각(자동 기울임, 도)
    tilt_deg: f64,
}

/// 점 지도(xyz, 칸 크기, 책상 위 floor m 이하 버림, 칸에 점 min_points 개 미만이면 비움)
type SetPoints = unsafe extern "C" fn(*mut c_void, *const f32, c_int, f64, f64, c_int) -> c_int;
type Push = unsafe extern "C" fn(*mut c_void, c_int, *const f64, *const f64, *const f64, *mut PushRes) -> c_int;
type Create = unsafe extern "C" fn(*const c_char, c_int, *mut c_char, c_int) -> *mut c_void;
type Clear = unsafe extern "C" fn(*mut c_void);
type AddBox = unsafe extern "C" fn(*mut c_void, *const c_char, *const f64, *const f64, *const f64) -> c_int;
type SetDesk = unsafe extern "C" fn(*mut c_void, f64);
type Plan = unsafe extern "C" fn(*mut c_void, *const Cand, c_int, *const f64, *const f64, *mut PlanRes) -> c_int;

struct Lib {
    clear: Clear,
    add_box: AddBox,
    plan: Plan,
    set_points: SetPoints,
    push: Push,
    p: *mut c_void,
}

/// 계획 요청: 장면 물체(이름, 반치수, 중심, yaw — PAM 좌표), 대상 번호, 후보들, 놓을 자리, 시작 관절값
pub struct Req {
    pub objects: Vec<(String, [f64; 3], [f64; 3], f64)>,
    pub target: usize,
    pub cands: Vec<memory::geom::Grasp3>,
    pub place: [f64; 3],
    pub q: Option<[f64; 6]>,
    /// 점 지도(로봇 기준 xyz): 상자로 없는 장애물(책상 위 2 mm 넘는 점, 5 mm 칸 높이 격자로). 비면 점 지도 없이
    pub points: std::sync::Arc<Vec<[f32; 3]>>,
    /// 점 지도 장애물을 쓸지(PAM_TWIN_PMAP=1 또는 시험용 점을 직접 줌)
    pub points_on: bool,
    /// 밀기: 닫은 집게 끝(턱 끝 가운데) 시작 · 목표(로봇 기준). 있으면 잡기 계획 대신 pp_push
    pub push: Option<([f64; 3], [f64; 3])>,
    pub reply: Sender<Value>,
}

/// 계획기 일꾼 하나(전용 스레드). 계획 하나가 멈추면(계획기 안 교착) 그 일꾼은 버리고 새 계획기로 갈아 끼움
struct Worker {
    tx: Sender<Req>,
    /// 지금 계획 중이면 시작 시각(ms, 0 = 놂)
    busy_since: std::sync::Arc<std::sync::atomic::AtomicU64>,
}
pub struct Twin {
    lib: String,
    xml: String,
    w: std::sync::Mutex<Worker>,
}
fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

fn sym<T: Copy>(h: *mut c_void, n: &str) -> Result<T, String> {
    let c = CString::new(n).unwrap();
    let f = unsafe { libc::dlsym(h, c.as_ptr()) };
    if f.is_null() { Err(format!("libpamplan: no {n}")) } else { Ok(unsafe { std::mem::transmute_copy(&f) }) }
}

fn open(lib: &str, xml: &str) -> Result<Lib, String> {
    let c = CString::new(lib).unwrap();
    let h = unsafe { libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    if h.is_null() {
        let e = unsafe { CStr::from_ptr(libc::dlerror()) }.to_string_lossy().into_owned();
        return Err(format!("{lib}: {e}"));
    }
    // ABI 확인(physics plan.h PP_ABI_VERSION · pp_sizeof): 구조체 크기가 다르면 계획기를 쓰지 않음(어긋난 채 쓰면 메모리가 깨짐)
    let ver: unsafe extern "C" fn() -> c_int = sym(h, "pp_abi_version").map_err(|_| format!("{lib}: old planner without pp_abi_version (needs ABI {ABI})"))?;
    let size: unsafe extern "C" fn(c_int) -> std::ffi::c_ulong = sym(h, "pp_sizeof").map_err(|_| format!("{lib}: old planner without pp_sizeof"))?;
    let v = unsafe { ver() };
    let want = [std::mem::size_of::<Cand>(), std::mem::size_of::<PlanRes>(), std::mem::size_of::<PushRes>()];
    let got: Vec<usize> = (0..3).map(|i| unsafe { size(i) } as usize).collect();
    if v != ABI || got != want {
        return Err(format!("{lib}: planner ABI mismatch (library v{v} sizes {got:?}, PAM expects v{ABI} sizes {want:?}) — rebuild PAM against physics/include/pamphys/plan.h"));
    }
    let create: Create = sym(h, "pp_planner_create")?;
    let set_desk: SetDesk = sym(h, "pp_planner_set_desk_z")?;
    let mut err = [0 as c_char; 512];
    let x = CString::new(xml).unwrap();
    let p = unsafe { create(x.as_ptr(), 3, err.as_mut_ptr(), err.len() as c_int) };
    if p.is_null() {
        return Err(unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy().into_owned());
    }
    // 책상 높이는 계획기에 알려 주고 좌표는 로봇 기준 그대로(자동 앞 기울임은 계획기 기본으로 켜짐)
    unsafe { set_desk(p, kin::DESK_Z) };
    Ok(Lib { clear: sym(h, "pp_scene_clear")?, add_box: sym(h, "pp_scene_add_box")?, plan: sym(h, "pp_plan")?, set_points: sym(h, "pp_scene_set_points_ex")?, push: sym(h, "pp_push")?, p })
}

fn quat_yaw(yaw: f64) -> [f64; 4] {
    [(yaw / 2.0).cos(), 0.0, 0.0, (yaw / 2.0).sin()]
}
/// 좌표는 로봇 기준 그대로(책상 높이는 pp_planner_set_desk_z 로)
fn up(p: [f64; 3]) -> [f64; 3] {
    p
}

impl Twin {
    pub fn start(lib: String, xml: String) -> Twin {
        let w = Self::spawn(&lib, &xml);
        Twin { lib, xml, w: std::sync::Mutex::new(w) }
    }
    fn spawn(lib: &str, xml: &str) -> Worker {
        let (tx, rx) = channel::<Req>();
        let busy = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let (b2, lib, xml) = (busy.clone(), lib.to_string(), xml.to_string());
        std::thread::Builder::new()
            .name("twin-plan".into())
            .spawn(move || {
                let l = open(&lib, &xml);
                if let Err(e) = &l {
                    eprintln!("twin: {e}");
                }
                while let Ok(r) = rx.recv() {
                    b2.store(now_ms(), std::sync::atomic::Ordering::SeqCst);
                    let out = match &l {
                        Err(e) => json!({"error": e}),
                        Ok(l) => plan(l, &r),
                    };
                    b2.store(0, std::sync::atomic::Ordering::SeqCst);
                    let _ = r.reply.send(out);
                }
            })
            .unwrap();
        Worker { tx, busy_since: busy }
    }
    /// 계획 하나를 맡김. 앞 계획이 3 s 넘게 끝나지 않았으면(계획기 안에서 멈춤) 그 일꾼은 버리고 새 계획기를 열어 맡김 —
    /// 멈춘 계획 하나가 뒤 요청(채팅 세션 포함)을 모두 막지 않게
    pub fn request(&self, r: Req) -> bool {
        let mut w = self.w.lock().unwrap();
        let b = w.busy_since.load(std::sync::atomic::Ordering::SeqCst);
        if b != 0 && now_ms().saturating_sub(b) > 3000 {
            eprintln!("twin: 계획기가 {} ms 째 답이 없음 — 새 계획기로 바꿈(멈춘 스레드는 버림)", now_ms() - b);
            *w = Self::spawn(&self.lib, &self.xml);
        }
        w.tx.send(r).is_ok()
    }
}

fn plan(l: &Lib, r: &Req) -> Value {
    unsafe { (l.clear)(l.p) };
    let mut idx = vec![];
    for (name, half, ctr, yaw) in &r.objects {
        let n = CString::new(name.as_str()).unwrap_or_default();
        let (pos, q) = (up(*ctr), quat_yaw(*yaw));
        idx.push(unsafe { (l.add_box)(l.p, n.as_ptr(), half.as_ptr(), pos.as_ptr(), q.as_ptr()) });
    }
    let Some(&obj) = idx.get(r.target) else { return json!({"error": "target not in scene"}) };
    // 점 지도 장애물(경로 스윕 · 밀기 · 놓을 자리), PAM_TWIN_PMAP=1 일 때만: 지금 실시간 점 지도는 책상 위 수 mm 잡음 점이 많아
    // 모든 후보가 '점 지도 충돌'(−20 ~ −28 mm)로 막힘. 대상 물체가 찍힌 자리는 계획기가 뺌. 빈 목록이면 지난 격자를 지움
    let pc = r.points_on;
    let n_pts = if pc { r.points.len() } else { 0 };
    // 점은 PAM 쪽에서 정리됨(HeightMap::plan_points: 5 mm 격자 · 책상 잡음 띠 · 외딴 기둥 · 물체 발자국 뺌) → 계획기 거르기는 기본(2 mm, 1 점).
    // 조정은 PAM_TWIN_PMAP_FLOOR(m) · PAM_TWIN_PMAP_MIN(칸 최소 점 수)
    let floor = std::env::var("PAM_TWIN_PMAP_FLOOR").ok().and_then(|v| v.parse().ok()).unwrap_or(0.002);
    let minp = std::env::var("PAM_TWIN_PMAP_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let hm = unsafe { (l.set_points)(l.p, r.points.as_ptr() as *const f32, n_pts as c_int, 0.005, floor, minp) };
    if let Some((s, g)) = r.push {
        return push(l, obj, s, g, r, n_pts, hm);
    }
    let cands: Vec<Cand> = r
        .cands
        .iter()
        .map(|g| {
            let d = kin::unit(kin::sub(g.contacts[1], g.contacts[0]));
            Cand { object: obj, pos: up(g.center), approach: g.approach, width_dir: d, width: g.open, tcp: 0 }
        })
        .collect();
    if cands.is_empty() {
        return json!({"error": "no grasp candidates for this object"});
    }
    let mut out: Vec<PlanRes> = (0..cands.len()).map(|_| unsafe { std::mem::zeroed() }).collect();
    let place = up(r.place);
    let best = unsafe { (l.plan)(l.p, cands.as_ptr(), cands.len() as c_int, place.as_ptr(), r.q.as_ref().map_or(std::ptr::null(), |q| q.as_ptr()), out.as_mut_ptr()) };
    let names = ["ok", "ik_fail", "collision", "tracking", "bad_input", "unreachable"];
    let res: Vec<Value> = out
        .iter()
        .zip(&r.cands)
        .map(|(o, g)| {
            let nq = (o.nq.max(0) as usize).min(MAXQ);
            json!({"status": names.get(o.status as usize).copied().unwrap_or("?"), "detail": o.detail,
                "reason": unsafe { CStr::from_ptr(o.reason.as_ptr()) }.to_string_lossy(),
                "waypoints": o.waypoint.iter().map(|w| w[..nq].to_vec()).collect::<Vec<_>>(),
                "min_clearance": o.min_clearance, "track_error": o.track_error, "time_us": o.time_us, "grasp_raise": o.grasp_raise,
                "ik_pos_err": o.ik_pos_err, "ik_ori_err": o.ik_ori_err, "reach_m": o.reach, "approach_used": o.approach_used, "tilt_deg": o.tilt_deg,
                "object_end": if o.object_end.iter().all(|x| x.is_finite()) { json!(o.object_end) } else { Value::Null },
                "grasp": {"center": g.center, "approach": g.approach, "contacts": g.contacts, "open": g.open}})
        })
        .collect();
    // 요약: 모든 후보가 닿지 않으면 '닿지 않음(거리 X mm)'(뷰어 · 에이전트가 그대로 씀)
    let unreachable = out.iter().all(|o| o.status == 5);
    let reach_mm = out.iter().map(|o| o.reach).fold(0.0, f64::max) * 1e3;
    let summary = if best >= 0 {
        format!("ok (tilt {:.0}°)", out[best as usize].tilt_deg)
    } else if unreachable {
        format!("닿지 않음(거리 {reach_mm:.0} mm)")
    } else {
        names.get(out[0].status as usize).copied().unwrap_or("?").to_string()
    };
    if let Some(id) = r.objects.get(r.target).map(|o| o.0.trim_start_matches('O').parse::<u32>().unwrap_or(0)) {
        REACH.lock().unwrap().insert(id, (best >= 0, unreachable, reach_mm));
    }
    json!({"best": best, "summary": summary, "pointmap": {"points": n_pts, "ok": hm == 0}, "unreachable": unreachable, "reach_mm": reach_mm.round(), "candidates": res, "frame": "robot base (desk z = -0.015, set in the planner)",
        "waypoint_names": ["start", "above", "lower", "close", "lift", "carry", "place", "retreat"]})
}

/// 밀기 경로(pp_push): 닫은 집게 끝을 수평 직선으로. 관절 경로(rad, 집게 포함) · 판정 · 밀린 뒤 물체 자세
fn push(l: &Lib, obj: c_int, s: [f64; 3], g: [f64; 3], r: &Req, n_pts: usize, hm: c_int) -> Value {
    let mut o: Box<PushRes> = Box::new(unsafe { std::mem::zeroed() });
    let st = unsafe { (l.push)(l.p, obj, s.as_ptr(), g.as_ptr(), r.q.as_ref().map_or(std::ptr::null(), |q| q.as_ptr()), &mut *o) };
    let names = ["ok", "ik_fail", "collision", "tracking", "bad_input", "unreachable"];
    let nq = (o.nq.max(0) as usize).min(MAXQ);
    let np = (o.npath.max(0) as usize).min(MAXPUSH);
    let status = names.get(st as usize).copied().unwrap_or("?");
    json!({"ok": st == 0, "status": status, "detail": o.detail, "reason": unsafe { CStr::from_ptr(o.reason.as_ptr()) }.to_string_lossy(),
        "path": o.path[..np].iter().map(|w| w[..nq].to_vec()).collect::<Vec<_>>(), "min_clearance": o.min_clearance,
        "object_end": if o.object_end.iter().all(|x| x.is_finite()) { json!(o.object_end) } else { Value::Null }, "time_us": o.time_us, "tilt_deg": o.tilt_deg,
        "start": s, "goal": g, "pointmap": {"points": n_pts, "ok": hm == 0},
        "frame": "robot base; path = above start (6 cm, 1 cm steps) → start → goal (1 cm) → above goal (6 cm), gripper closed"})
}

/// 프로세스에 하나(계획기는 한 스레드): `pam run` 이 처음에 띄움
pub static TWIN: std::sync::OnceLock<Twin> = std::sync::OnceLock::new();

/// 물체마다 마지막 계획 결과(통과, 닿지 않음, 거리 mm): 뷰어가 표시
pub static REACH: std::sync::LazyLock<std::sync::Mutex<std::collections::HashMap<u32, (bool, bool, f64)>>> = std::sync::LazyLock::new(Default::default);
