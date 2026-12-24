//! pam-arm drive: 시뮬 팔(SO-101) 관절 6 개를 에이전트가 직접 짠 관절 프로그램으로 돌리는 세션.
//!
//! 쓰는 쪽: 추론이 강한 에이전트(Claude). 그래서 일부러 낮은 수준이다 — 계획기 · 정해 둔 몸짓 · 자동 동작 없이 관절값 · 시간 · 집게만 받고,
//! 물리가 낸 수치(접촉 · 힘 · 포화 · 물체 자세)를 숨김없이 돌려준다. 작은 로컬 LLM 의 높은 수준 도구(`plan pick`, `objects`)와 따로다.
//!
//! - 핵심 = `run`: 키프레임(라벨 · 시각 · 관절 6 개, 집게 포함) 또는 50 Hz 배열로 쓴 작업 전체를 한 번에 물리로 돌리고(한 CPU 스레드, 그리기 없음)
//!   층으로 나눈 보고(1 판정 줄 · 2 사건 시간표 · 3 키프레임 표 · 4 물체 결과 · 5 자코비안 고침 힌트 · 6 촘촘한 기록)를 돌려준다.
//!   레벨을 안 주면 짧은 보고(fast::compact), 첫 실패에서 멈춘다(`full` 이면 끝까지). 고치기 고리는 도구 안에서(`solve` · `draft`, fast.rs).
//!   변형 N 개(`variants` · `sweep`)는 스레드마다 나눠 돌려 표 하나로.
//! - 물리: `phys::Model` 세계. 팔은 MJCF 위치 서보, 명령 하나 = 20 ms(50 Hz, 10 단계 × 2 ms 같은 ctrl) — `plan pick` 의
//!   `physics.trajectory` 를 돌린 것과 같다. 그래서 프로그램의 50 Hz 명령(`export`)은 실물 팔 재생 형식 그대로다(실물 실행은 사용자 확인 뒤 `pam` 서버만).
//! - 한 걸음씩(move · traj · grip · wait · moveto)은 지금 상태에서 짧은 프로그램을 돌려 세션 상태로 삼는 것(`run` 과 같은 엔진 · 보고).
//! - 보기(look) · 뷰어 생중계(replay)는 이미 계산한 실행을 다시 돌리며 그린다(같은 시작 상태 → 같은 결과).
//! - 입출력: 명령 한 줄(JSON 객체 또는 배열 = 차례로) → 답 한 줄(JSON). 표준 입력 또는 `--port` TCP(127.0.0.1), `pam-arm drive-send` 가 보내고 찍는다.
//! 단위: 길이 mm, 각 deg(`config units rad`), 시간 s. 좌표 = 팔 받침(x 앞, y 왼쪽, z 위), 책상 윗면 z = −15 mm.
mod fast;
pub(crate) mod geom;
mod liquid;

use crate::{act, grip, held, phys, sim};
use geom::{Geo, Jaw, Pinch, Shape};
pub use geom::{GRIP_MARGIN, margin_for};
use kin::{M3, Pose, Robot, V3};
use rayon::prelude::*;
use serde_json::{Value, json};
use slam::stream::{OutFrame, Writer};
use std::collections::BTreeMap;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

// sim.h 가운데 phys::World 가 감싸지 않은 것
unsafe extern "C" {
    fn pp_world_contact_force(w: *const c_void, i: c_int, force: *mut f64, normal: *mut f64) -> c_int;
    fn pp_world_set_applied(w: *mut c_void, qfrc: *const f64) -> c_int;
    fn pp_world_geom(w: *const c_void, g: c_int, pos: *mut f64, mat: *mut f64, aabb: *mut f64, body: *mut c_int) -> c_int;
    fn pp_world_name(w: *const c_void, kind: c_int, id: c_int, buf: *mut c_char, len: c_int) -> c_int;
}

pub const HELP: &str = "pam-arm drive <scene.txt> [--port N] [--view P | --stream <file|->] [--stream-speed x] [--out <dir>] [--robot <MJCF>] [--memory <dir> [--floor-z m]]
pam-arm drive <scene.txt> --run <program.json> [--view P] [--memory <dir>]   one-shot: run one program, print the report (and show it on the viewer)
pam-arm drive-send <port> [<json> | @<file> | -]

For an agent that designs arm motions from report numbers alone, down to a small local language model: every answer is one line of JSON
with `ok`, and the verdict names the first failure. Units: degrees, mm, s; frame: arm base, x forward, y left, z up, desk top z = -15.
  Safe by default: keys are slowed to the speed limits, a run that misses its last key or holds a joint at its torque limit fails,
  a failed live move (move, moveto, grip, wait, traj) stops at its first failure and leaves the session as it was,
  grip close closes until the jaws stop on something and holds it, export writes only OK runs within the limits.
  Unknown fields and malformed joint lists are errors that list what is accepted.

Core: {\"cmd\":\"run\", \"keys\":[{\"label\":\"approach\",\"t\":1.5,\"q\":[pan,lift,elbow,wflex,wroll,grip]},...],
       \"goal\":{\"target\":0,\"lift_mm\":100,\"place_mm\":[x,y],\"place_yaw_deg\":0}}  -> compact report (verdict, first failure, fix); \"level\":1-6 for the layered one
Fast loop: {\"cmd\":\"draft\",\"target\":0,\"place_mm\":[x,y]} builds and checks a program from data; {\"cmd\":\"solve\",\"program\":{..},\"free\":[\"lower\",\"down.pan\"]} fixes one in the tool
Batch: \"variants\":[{\"name\":..,\"keys\":{\"<label>\":{\"q\":{..}}}}] or \"sweep\":{\"kf\":\"grasp\",\"joint\":\"lift\",\"add\":[-4,-2,0,2]}
Geometry: {\"cmd\":\"shape\",\"id\":3} {\"cmd\":\"grasps\",\"id\":3} {\"cmd\":\"probe\",\"from_mm\":[..],\"dir\":[..]} {\"cmd\":\"reach\",\"xyz_mm\":[..]}
Memory objects (--memory <dir>): \"mem\":\"O5\" in shape / grasps, \"target\":\"O5\" in draft and goal (physics judges the matched sim object)
Live: move traj grip wait moveto state look fk replay reset undo mark restore export info config sheet quit
Docs: docs/agent-cli.md (\"Joint-level drive\").";

/// 명령 하나 = 20 ms(50 Hz), 그동안 물리 단계 수
const DT: f64 = 1.0 / phys::CMD_HZ as f64;
const SUB: usize = phys::STEPS_PER_S / phys::CMD_HZ;
/// 짧은 이름(관절 순서 = kin::JOINTS)
const SHORT: [&str; 6] = ["pan", "lift", "elbow", "wflex", "wroll", "grip"];
/// 집게 관절 범위(rad, MJCF)
const GRIP_RANGE: (f64, f64) = (kin::GRIP_RAD0, 2.0);
/// 기본 속도 · 가속 한계(rad/s, rad/s²): STS3215 무부하 약 4.7 rad/s 의 2/3. 키 프로그램은 넘는 구간을 늘 늘리고, 날 50 Hz 열은 넘으면 받지 않는다
const VMAX: f64 = 3.0;
const AMAX: f64 = 20.0;
/// 포화: 구동기 힘이 한계의 98 % 이상
const SAT: f64 = 0.98;
/// 포화 사건으로 칠 뒤처짐(명령 − 실제, rad): 3°
const LAG: f64 = 0.05236;
/// 쥐는 세기: 닫다가 물체에 닿은(집게가 막혀 멈춘) 틈에서 이만큼(m) 더 닫게 명령한다(SQUEEZE_S 동안), 그 뒤 HOLD_FRAC 힘으로 버틴다.
/// 실물 팔의 실행기도 같은 차례: 닿음 → 2.5 mm 조임 → 힘을 낮춰 쥐고 있기
pub const SQUEEZE: f64 = 0.0025;
/// 조이는 시간(s): 서보 과부하 보호(OVERLOAD_S)보다 훨씬 짧게
const SQUEEZE_S: f64 = 0.3;
/// 쥐고 있는 동안 집게 힘: 힘 한계의 이 몫(과부하 문턱 OVERLOAD_FRAC 아래). 실물 서보에서는 토크 한계를 이 몫으로 낮추고 끝까지 닫는 것과 같다
pub const HOLD_FRAC: f64 = 0.7;
/// 닿음 판정(실물 팔처럼 집게 각만으로): 명령보다 이만큼(rad, 1°) 넘게 열린 채 STALL_N 명령(0.1 s) 동안 STALL_MOVE(rad, 0.5°) 안으로만 움직임
const STALL_LAG: f64 = 0.01745;
const STALL_MOVE: f64 = 0.0087;
const STALL_N: usize = 5;
/// 쥠 확인: 닿은 틈이 쥘 자리 폭과 이만큼(m) 또는 폭의 GRASP_TOL_K 배 가운데 큰 것보다 다르면 다른 것을 쥔 것
const GRASP_TOL: f64 = 0.010;
const GRASP_TOL_K: f64 = 0.4;
/// STS3215 과부하 보호(데이터시트 기본값: 과부하 문턱 80 %, 보호 시간 2 s → 출력이 보호 토크 20 % 로 떨어짐):
/// 어느 관절이든 힘 한계의 OVERLOAD_FRAC 이상을 OVERLOAD_S 넘게 내면 실패
const OVERLOAD_FRAC: f64 = 0.8;
const OVERLOAD_S: f64 = 2.0;
/// 포화가 이보다 길게 이어지면 실패(s)
const SAT_FAIL_S: f64 = 1.0;
/// 프로그램 끝에서 마지막 키와 팔 관절 차이가 이보다 크면 실패(rad, 3°)
const END_ERR: f64 = 0.05236;
/// 쥠 · 공중 상태가 바뀌려면 이어져야 할 명령 수(0.1 s)
const DEB: usize = 5;
/// 미끄러짐: 쥔 물체가 집게 틀에서 이만큼 넘게 움직임(m)
const SLIP: f64 = 0.002;
/// 쥐기 전에 대상이 이만큼 넘게 밀리면 실패(m), 다른 물체 흔들림 상한(m)
const KNOCK: f64 = 0.015;
const DISTURB: f64 = 0.005;
/// 쓰러짐: 기울기(deg)
const TOPPLE_DEG: f64 = 30.0;
/// 팔 – 책상 접촉 실패 문턱: 법선 힘(N) 또는 파고듦(m)
const DESK_N: f64 = 1.0;
/// 움직이는 턱 – 책상 접촉 문턱(N): 집게 서보 힘으로만 누르므로 팔이 누르는 것보다 크게 둔다
/// (실물 병뚜껑 집기는 잡는 높이 10 mm 에서 닫을 때 턱 끝이 책상을 눌러도 쥐고 들었다. 시뮬은 같은 명령에서 17 N, 집게 서보 끝힘은 약 50 N)
const DESK_N_JAW: f64 = 50.0;
const DESK_DEPTH: f64 = 0.002;
/// 생중계 간격(명령 수): 0.1 s
const STREAM_EVERY: usize = 5;
/// 밖 카메라 기본: 오른쪽 앞 높은 곳에서 받침 앞쪽을 내려다봄(mm, 큰 물체에 덜 가림)
const OVER_EYE: V3 = [450.0, -450.0, 950.0];
const OVER_AT: V3 = [60.0, 0.0, 0.0];
const OVER_FOV: f64 = 50.0;

pub struct Opt {
    scene: PathBuf,
    robot: PathBuf,
    port: Option<u16>,
    stream: Option<String>,
    /// 뷰어 포트: ondevice 를 띄워 장면 훑기(정답 깊이)를 먼저 붓고, 실행을 그리로 생중계
    view: Option<u16>,
    /// 생중계 배속(1 = 시뮬 시각 그대로, 0 = 기다리지 않음)
    stream_speed: f64,
    out: PathBuf,
    run: Option<PathBuf>,
    /// 기억 폴더(물체 메쉬)와 그 바닥 높이(m)
    memory: Option<PathBuf>,
    floor_z: f64,
}

/// pam-arm drive <장면> [--port N] [--view P | --stream <파일|->] [--stream-speed x] [--out <폴더>] [--robot <MJCF>] [--run <프로그램>]
pub fn parse(v: &[String], robot: PathBuf) -> Option<Opt> {
    if v.iter().any(|x| x == "--help" || x == "-h") {
        println!("{HELP}");
        std::process::exit(0);
    }
    let scene = PathBuf::from(v.get(1)?);
    let opt = |k: &str| v.iter().position(|x| x == k).and_then(|i| v.get(i + 1)).cloned();
    let stem = scene.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    Some(Opt {
        port: opt("--port").and_then(|x| x.parse().ok()),
        stream: opt("--stream"),
        view: opt("--view").and_then(|x| x.parse().ok()),
        stream_speed: opt("--stream-speed").and_then(|x| x.parse().ok()).unwrap_or(1.0),
        out: opt("--out").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("data/drive").join(stem)),
        robot: opt("--robot").map(PathBuf::from).unwrap_or(robot),
        run: opt("--run").map(PathBuf::from),
        memory: opt("--memory").map(PathBuf::from),
        floor_z: opt("--floor-z").and_then(|x| x.parse().ok()).unwrap_or(kin::DESK_Z),
        scene,
    })
}

fn r1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}
fn r2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}
fn r3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}
fn mm3(p: V3) -> [f64; 3] {
    p.map(|x| r1(x * 1000.0))
}
fn d1(x: f64) -> f64 {
    r1(x.to_degrees())
}
fn degs(q: &[f64; 6]) -> [f64; 6] {
    q.map(d1)
}

// ------------------------------------------------------------------ 세계 표(한 번 만들고 모든 세계가 같이 씀)

/// geom 하나가 무엇인가
#[derive(Clone, Copy, PartialEq)]
enum Part {
    Desk,
    Obj(usize),
    /// 팔(몸체 번호)
    Arm(usize),
    World,
}

pub(crate) fn name_of(w: *const c_void, kind: c_int, id: usize) -> String {
    let mut b = [0 as c_char; 128];
    if unsafe { pp_world_name(w, kind, id as c_int, b.as_mut_ptr(), 128) } < 0 {
        return String::new();
    }
    unsafe { CStr::from_ptr(b.as_ptr()) }.to_string_lossy().into_owned()
}

struct Info {
    jq: [usize; 6],
    jv: [usize; 6],
    ju: [usize; 6],
    nu: usize,
    parts: Vec<Part>,
    /// geom 마다 보고용 이름: 팔 = 몸체(이름 있는 geom 은 몸체/geom), 물체 = o<i>:<이름>
    pname: Vec<String>,
    /// 거리 재는 팔 geom(받침 몸체 빼고)과 제 틀 경계 상자
    arm_geoms: Vec<(usize, [f64; 6])>,
    obj_body: Vec<usize>,
    /// 자유 물체의 qpos · qvel 시작 칸(재우기 · 흔들기). 붙은 물체 · 미닫이는 None: 재우지도 흔들지도 않는다
    obj_adr: Vec<Option<(usize, usize)>>,
    pads: [usize; 2],
    /// 물체 몸체의 처음(놓인) 위치 = 장면 상자 가운데, 회전 없음
    placed: Vec<V3>,
    frange: [f64; 6],
    /// 서보 위치 이득(N·m/rad, class 값): 쥐고 있을 때 힘(HOLD_FRAC) → 각 차이
    kp: f64,
    range: [(f64, f64); 6],
    names: Vec<String>,
    /// 놓인 자리의 바닥 가운데 · 주축 · 길이 · 폭 · 윗면 · 밑면
    shape: Vec<act::Obj>,
    mass: Vec<f64>,
    /// 물체마다 생김새: 메쉬(진짜 모양)와 물리 충돌 모양(볼록 조각), 물체 틀 = 놓인 자리 세계
    geo: Vec<ObjGeo>,
    /// 집게 턱 크기 · 벌림 표 · 닫는 축(세션을 열 때 잰다)
    jaw: JawModel,
    /// 물(장면 `liquid` 줄): 알갱이 모델과 가라앉힌 처음 상태
    liq: Option<liquid::Liquid>,
    liq0: Vec<f64>,
}

/// 장면 물체 하나의 생김새
struct ObjGeo {
    mesh: Geo,
    phys: Geo,
    ms: Shape,
    ps: Shape,
}

/// 집게: 턱 크기(geom::Jaw), 집게 각(rad) → 두 패드 틈(m) 표, 집게 기준점 틀의 닫는 축(고정 턱 → 움직이는 턱), 패드 마찰 · 비틀림 마찰(m), 집게 힘 한계(N·m)
#[derive(Clone, Copy)]
pub(crate) struct JawModel {
    jaw: Jaw,
    table: [(f64, f64); 64],
    n: usize,
    c_tcp: V3,
    mu: f64,
    mu_t: f64,
    tau: f64,
}

impl Default for JawModel {
    fn default() -> Self {
        JawModel { jaw: Jaw { thick_f: 0.019, thick_m: 0.018, half_w: 0.0085, below: 0.006, len: 0.034, max_open: 0.0935, mov: [[0.0, 0.0]; 16] }, table: [(0.0, 0.0); 64], n: 0, c_tcp: [0.0, 0.0, 1.0], mu: 1.5, mu_t: 0.02, tau: 2.94 }
    }
}

impl JawModel {
    fn gap(&self, g: f64) -> f64 {
        let t = &self.table[..self.n];
        let k = t.partition_point(|x| x.0 <= g).clamp(1, self.n - 1);
        let (a, b) = (t[k - 1], t[k]);
        a.1 + (b.1 - a.1) * ((g - a.0) / (b.0 - a.0)).clamp(0.0, 1.0)
    }
    /// 틈이 w 이상인 가장 작은 집게 각
    fn open_for(&self, w: f64) -> Option<f64> {
        self.table[..self.n].iter().find(|x| x.1 >= w).map(|x| x.0)
    }
    /// 틈이 w 가 되는 집게 각(닫힌 끝까지 못 가면 가장 닫힌 각)
    fn angle_for(&self, w: f64) -> f64 {
        let t = &self.table[..self.n];
        match t.iter().position(|x| x.1 >= w) {
            Some(0) | None => if t[0].1 >= w { t[0].0 } else { t[self.n - 1].0 },
            Some(k) => t[k - 1].0 + (t[k].0 - t[k - 1].0) * (w - t[k - 1].1) / (t[k].1 - t[k - 1].1).max(1e-9),
        }
    }
    /// 집게 각 g 에서 패드 끝 힘(N): 힘 한계 ÷ (틈 / 각)
    fn force(&self, g: f64) -> f64 {
        let d = (self.gap(g + 0.02) - self.gap(g - 0.02)) / 0.04;
        self.tau / d.max(0.01)
    }
}

impl Info {
    fn new(w: &phys::World, robot: &Robot, robot_xml: &Path, scene: &sim::Scene, model: &phys::Model) -> Result<Info, String> {
        let p = w.ptr();
        let phys::ArmIdx { q: jq, v: jv, u: ju } = phys::ArmIdx::of(w)?;
        let obj_body: Vec<usize> = (0..scene.objs.len()).map(|i| w.id(phys::Kind::Body, &format!("o{i}")).ok_or("물체 몸체")).collect::<Result<_, _>>()?;
        let obj_adr = scene.objs.iter().enumerate()
            .map(|(i, o)| match o.joint {
                sim::Joint::Free => w.id(phys::Kind::Joint, &format!("o{i}")).map(|j| Some((w.qposadr(j), w.dofadr(j)))).ok_or("물체 freejoint"),
                _ => Ok(None),
            })
            .collect::<Result<_, _>>()?;
        let desk = w.id(phys::Kind::Geom, "desk").ok_or("책상 geom")?;
        let pads = [w.id(phys::Kind::Geom, "fixed_jaw_pad").ok_or("fixed_jaw_pad")?, w.id(phys::Kind::Geom, "moving_jaw_pad").ok_or("moving_jaw_pad")?];
        let base = w.id(phys::Kind::Body, "base");
        let (mut parts, mut pname, mut arm_geoms) = (vec![], vec![], vec![]);
        for g in 0.. {
            let (mut b, mut bb) = (0 as c_int, [0.0; 6]);
            if unsafe { pp_world_geom(p, g, std::ptr::null_mut(), std::ptr::null_mut(), bb.as_mut_ptr(), &mut b) } < 0 {
                break;
            }
            let (b, g) = (b as usize, g as usize);
            let part = if g == desk {
                Part::Desk
            } else if let Some(i) = obj_body.iter().position(|&x| x == b) {
                Part::Obj(i)
            } else if b == 0 {
                Part::World
            } else {
                Part::Arm(b)
            };
            let gn = name_of(p, 2, g);
            pname.push(match part {
                Part::Desk => "desk".into(),
                Part::Obj(i) => format!("o{i}:{}", scene.objs[i].name),
                Part::Arm(b) => {
                    let bn = name_of(p, 0, b);
                    if gn.is_empty() { bn } else { format!("{bn}/{gn}") }
                }
                Part::World => "world".into(),
            });
            if matches!(part, Part::Arm(_)) && Some(b) != base {
                arm_geoms.push((g, bb));
            }
            parts.push(part);
        }
        let mut w0 = w.copy()?;
        w0.forward();
        let placed = obj_body.iter().map(|&b| w0.body_pose(b).0).collect();
        let lim = robot.limits;
        let geo: Vec<ObjGeo> = scene
            .objs
            .par_iter()
            .map(|o| {
                let mesh = Geo::mesh(o.triangles().copied().collect());
                let (c, pieces) = phys::hull_pieces(o);
                let phys = Geo::pieces(c, &pieces);
                let (ms, ps) = rayon::join(|| Shape::new(&mesh), || Shape::new(&phys));
                ObjGeo { mesh, phys, ms, ps }
            })
            .collect();
        Ok(Info {
            jq,
            jv,
            ju,
            nu: w.nu,
            parts,
            pname,
            arm_geoms,
            obj_body,
            obj_adr,
            pads,
            placed,
            frange: phys::servo_limits(&phys::robot_text(robot_xml)?),
            kp: phys::servo_kp(&phys::robot_text(robot_xml)?)[5],
            range: [lim[0], lim[1], lim[2], lim[3], lim[4], GRIP_RANGE],
            names: scene.objs.iter().map(|o| o.name.clone()).collect(),
            shape: act::load_scene(scene),
            mass: model.mass.clone(),
            geo,
            jaw: JawModel::default(),
            liq: None,
            liq0: vec![],
        })
    }

    fn kind(&self, a: usize, b: usize) -> &'static str {
        use Part::*;
        match (self.parts[a], self.parts[b]) {
            (Arm(_), Obj(_)) | (Obj(_), Arm(_)) => "arm-object",
            (Arm(_), Desk) | (Desk, Arm(_)) => "arm-desk",
            (Arm(_), Arm(_)) => "self",
            (Obj(_), Desk) | (Desk, Obj(_)) => "object-desk",
            (Obj(_), Obj(_)) => "object-object",
            _ => "other",
        }
    }

    fn obj(&self, g: usize) -> Option<usize> {
        if let Part::Obj(i) = self.parts[g] { Some(i) } else { None }
    }
}

// ------------------------------------------------------------------ 물리 세계 하나

/// 시작 상태: 물리 상태와 팔 목표(ctrl)
#[derive(Clone)]
struct Snap {
    qpos: Vec<f64>,
    qvel: Vec<f64>,
    target: [f64; 6],
    /// 물 알갱이 상태(위치 3 + 속도 3 씩, 물이 없으면 빈 것)
    liq: Vec<f64>,
    /// 팔 서보 상태(보낸 명령 · 유격)
    servo: crate::dynamics::ServoSim,
}

/// 접촉 하나: geom 둘, 파고듦(m), 위치, 법선 힘(N)
struct Con {
    a: usize,
    b: usize,
    depth: f64,
    pos: V3,
    normal: V3,
    force: V3,
    n: f64,
}

struct Rig<'m> {
    ps: phys::PhysScene<'m>,
    info: &'m Info,
    /// 재운 물체: 이번 실행 동안 팔이 닿을 수 없는 거리라 먼 곳(충돌 없음)에 두고 돌리지 않는다. (원래 자세, 원래 qpos 7 칸)
    parked: Vec<Option<(V3, M3, [f64; 7])>>,
    /// 물 알갱이 상태(Snap.liq 와 같은 꼴)
    liq: Vec<f64>,
}

impl<'m> Rig<'m> {
    fn new(model: &'m phys::Model, info: &'m Info, q0: &[f64; 6]) -> Result<Rig<'m>, String> {
        Ok(Rig { ps: phys::PhysScene::new(model, q0)?, info, parked: vec![None; info.obj_body.len()], liq: info.liq0.clone() })
    }
    fn ptr(&self) -> *mut c_void {
        self.ps.w.ptr()
    }
    /// 처음 상태로 비우고(풀이 웜스타트도 0) 상태를 쓴다: 같은 Snap 이면 언제나 같은 결과
    fn load(&mut self, s: &Snap) {
        let mut ctrl = vec![0.0; self.info.nu];
        for k in 0..6 {
            ctrl[self.info.ju[k]] = s.target[k];
        }
        self.ps.w.reset();
        self.ps.w.set_state(Some(&s.qpos), Some(&s.qvel), Some(&ctrl));
        self.ps.servo = s.servo.clone();
        self.ps.w.forward();
        self.parked.iter_mut().for_each(|p| *p = None);
        self.liq.clone_from(&s.liq);
    }
    /// 물체를 재운다(load 바로 뒤에): 자세를 적어 두고 먼 곳(물체마다 다른 자리, 높이 1 km)에 둔다
    fn park(&mut self, ids: &[usize]) {
        let qp = self.ps.w.qpos();
        for &i in ids {
            let (p, r) = self.obj_pose(i);
            let Some((a, _)) = self.info.obj_adr[i] else { continue };
            self.parked[i] = Some((p, r, std::array::from_fn(|k| qp[a + k])));
        }
        self.hold_parked();
        self.ps.w.forward();
    }
    /// 재운 물체를 먼 자리에 붙잡아 둔다(명령마다: 그 사이 떨어진 2 mm 를 되돌림)
    fn hold_parked(&mut self) {
        if self.parked.iter().all(|p| p.is_none()) {
            return;
        }
        let (mut qp, mut qv) = (self.ps.w.qpos(), self.ps.w.qvel());
        for (i, p) in self.parked.iter().enumerate() {
            if let (Some(_), Some((a, v))) = (p, self.info.obj_adr[i]) {
                qp[a..a + 7].copy_from_slice(&[1000.0 + 5.0 * i as f64, 1000.0, 1000.0, 1.0, 0.0, 0.0, 0.0]);
                qv[v..v + 6].fill(0.0);
            }
        }
        self.ps.w.set_state(Some(&qp), Some(&qv), None);
    }
    fn snap(&self, target: [f64; 6]) -> Snap {
        let (mut qpos, mut qvel) = (self.ps.w.qpos(), self.ps.w.qvel());
        for (i, p) in self.parked.iter().enumerate() {
            if let (Some((_, _, q7)), Some((a, v))) = (p, self.info.obj_adr[i]) {
                qpos[a..a + 7].copy_from_slice(q7);
                qvel[v..v + 6].fill(0.0);
            }
        }
        // 서보: 마지막 명령이 target 이면 그 상태 그대로(지연 중인 명령 · 유격 포함), 아니면 target 에 멈춰 있는 서보
        let servo = if self.ps.servo.last() == target { self.ps.servo.clone() } else { crate::dynamics::ServoSim::new(&self.ps.servo_params(), &target) };
        Snap { qpos, qvel, target, liq: self.liq.clone(), servo }
    }
    fn q(&self) -> [f64; 6] {
        let qp = self.ps.w.qpos();
        std::array::from_fn(|k| qp[self.info.jq[k]])
    }
    fn qd(&self) -> [f64; 6] {
        let qv = self.ps.w.qvel();
        std::array::from_fn(|k| qv[self.info.jv[k]])
    }
    fn torque(&self) -> [f64; 6] {
        let f = self.ps.w.actuator_force();
        std::array::from_fn(|k| f[self.info.ju[k]])
    }
    /// 명령 하나(20 ms): 서보에 목표 q 를 보내고(dynamics::ServoSim) 물리 단계마다 포화 수
    fn step(&mut self, q: &[f64; 6], sat: &mut [usize; 6]) {
        self.ps.servo.command(q);
        self.water_weight();
        for _ in 0..SUB {
            let idx = self.ps.idx;
            self.ps.servo.run(&mut self.ps.w, &idx, 1);
            let f = self.torque();
            for j in 0..6 {
                sat[j] += (f[j].abs() >= SAT * self.info.frange[j]) as usize;
            }
            self.liquid_step();
        }
    }
    /// 물체 i 를 쥐고 있을 때 집게에 실린 짐: (물체 질량, 무게 가운데) + 그 속 물(알갱이 무게, 가운데). 세계 m
    fn load_of(&self, i: usize) -> Vec<(f64, V3)> {
        let info = self.info;
        let mut out = vec![(info.mass[i], self.to_world(i, info.geo[i].ps.com))];
        if let Some(l) = &info.liq {
            let m_p = 1000.0 * (2.0 * l.r).powi(3);
            let (mut n, mut c) = (0usize, [0.0; 3]);
            for p in self.liq.chunks(6) {
                let w = [p[0], p[1], p[2]];
                if liquid::inside(&info.geo[i].ms, self.to_obj(i, w)) {
                    n += 1;
                    c = kin::add(c, w);
                }
            }
            if n > 0 {
                out.push((m_p * n as f64, kin::scale(c, 1.0 / n as f64)));
            }
        }
        out
    }
    /// 물의 무게: 그릇마다 속에 든 알갱이 무게(알갱이 하나 = 지름 정육면체만큼의 물)를 그 알갱이들 가운데에 아래로 건다(명령마다)
    fn water_weight(&mut self) {
        let Some(l) = &self.info.liq else { return };
        let m_p = 1000.0 * (2.0 * l.r).powi(3);
        let info = self.info;
        let mut qf = vec![0.0; self.ps.w.qvel().len()];
        for i in (0..info.obj_body.len()).filter(|&i| info.geo[i].ms.hollow.is_some() && self.parked[i].is_none()) {
            let Some((_, v)) = info.obj_adr[i] else { continue };
            let (mut n, mut c) = (0usize, [0.0; 3]);
            for p in self.liq.chunks(6) {
                let w = [p[0], p[1], p[2]];
                if liquid::inside(&info.geo[i].ms, self.to_obj(i, w)) {
                    n += 1;
                    c = kin::add(c, w);
                }
            }
            if n == 0 {
                continue;
            }
            let c = kin::scale(c, 1.0 / n as f64);
            let f = [0.0, 0.0, -m_p * 9.81 * n as f64];
            // 자유 관절: 옮김 3 칸 = 세계 힘, 돌림 3 칸 = 몸체 틀 비틀림(몸체 원점 기준)
            let (o, r) = self.obj_pose(i);
            let tw = kin::cross(kin::sub(c, o), f);
            let tb = kin::mtv(&r, tw);
            qf[v..v + 3].copy_from_slice(&f);
            qf[v + 3..v + 6].copy_from_slice(&tb);
        }
        unsafe { pp_world_set_applied(self.ps.w.ptr(), qf.as_ptr()) };
    }
    /// 물 한 단계(물리 한 단계와 같은 길이): 물체 자세를 넘긴다
    fn liquid_step(&mut self) {
        let Some(l) = &self.info.liq else { return };
        let tf: Vec<f64> = (0..self.info.obj_body.len())
            .flat_map(|i| {
                let (r, t) = self.obj_tf(i);
                [r[0][0], r[0][1], r[0][2], r[1][0], r[1][1], r[1][2], r[2][0], r[2][1], r[2][2], t[0], t[1], t[2]]
            })
            .collect();
        l.step(&mut self.liq, &tf, DT / SUB as f64);
    }
    /// 물 알갱이 세기: 그릇마다 속에 든 수(물체 번호, 수), 책상에 떨어진 수, 책상 밖 바닥으로 떨어진 수, 그 밖(공중 · 다른 물체 위)
    fn liquid_count(&self) -> (Vec<(usize, usize)>, usize, usize, usize) {
        let info = self.info;
        let vessels: Vec<usize> = (0..info.obj_body.len()).filter(|&i| info.geo[i].ms.hollow.is_some()).collect();
        let mut cnt = vec![0usize; vessels.len()];
        let (mut desk, mut floor, mut air) = (0, 0, 0);
        for p in self.liq.chunks(6) {
            let w = [p[0], p[1], p[2]];
            match vessels.iter().position(|&i| liquid::inside(&info.geo[i].ms, self.to_obj(i, w))) {
                Some(k) => cnt[k] += 1,
                None if w[2] < kin::DESK_Z - 0.05 => floor += 1,
                None if w[2] < kin::DESK_Z + 0.012 => desk += 1,
                None => air += 1,
            }
        }
        (vessels.into_iter().zip(cnt).collect(), desk, floor, air)
    }
    fn contacts(&self) -> Vec<Con> {
        self.ps
            .w
            .contacts()
            .into_iter()
            .enumerate()
            .map(|(i, c)| {
                let (mut f, mut n) = ([0.0; 3], 0.0);
                unsafe { pp_world_contact_force(self.ptr(), i as c_int, f.as_mut_ptr(), &mut n) };
                Con { a: c.geom[0], b: c.geom[1], depth: -c.dist, pos: c.pos, normal: c.normal, force: f, n }
            })
            .collect()
    }
    fn obj_pose(&self, i: usize) -> (V3, M3) {
        if let Some((p, r, _)) = &self.parked[i] {
            return (*p, *r);
        }
        let (p, q) = self.ps.w.body_pose(self.info.obj_body[i]);
        (p, kin::quat_mat(q))
    }
    /// 물체마다 놓인 자리 → 지금 변환(렌더러 · 스트림)
    fn deltas(&self) -> Vec<Option<[f64; 12]>> {
        (0..self.info.obj_body.len())
            .map(|i| {
                let (p, r) = self.obj_pose(i);
                let t = kin::sub(p, kin::mv(&r, self.info.placed[i]));
                Some([r[0][0], r[0][1], r[0][2], r[1][0], r[1][1], r[1][2], r[2][0], r[2][1], r[2][2], t[0], t[1], t[2]])
            })
            .collect()
    }
    fn geom(&self, g: usize) -> (V3, [f64; 9]) {
        let (mut p, mut m) = ([0.0; 3], [0.0; 9]);
        unsafe { pp_world_geom(self.ptr(), g as c_int, p.as_mut_ptr(), m.as_mut_ptr(), std::ptr::null_mut(), std::ptr::null_mut()) };
        (p, m)
    }
    /// 팔 geom 의 세계 축 정렬 상자(가장 작은, 가장 큰)
    fn arm_box(&self, g: usize, bb: &[f64; 6]) -> (V3, V3) {
        let (p, m) = self.geom(g);
        let c: V3 = std::array::from_fn(|i| p[i] + (0..3).map(|j| m[3 * i + j] * bb[j]).sum::<f64>());
        let h: V3 = std::array::from_fn(|i| (0..3).map(|j| m[3 * i + j].abs() * bb[3 + j]).sum::<f64>());
        (kin::sub(c, h), kin::add(c, h))
    }
    /// 두 패드 사이 틈(m): 고정 패드 x 축(턱이 닫히는 축)을 따라 두 상자 사이
    fn pad_gap(&self) -> f64 {
        let i = self.info;
        let bb = |g: usize| i.arm_geoms.iter().find(|x| x.0 == g).map(|x| x.1).unwrap_or([0.0; 6]);
        let (pf, mf) = self.geom(i.pads[0]);
        let (pm, mm) = self.geom(i.pads[1]);
        let ax = [mf[0], mf[3], mf[6]];
        let ext = |m: &[f64; 9], b: &[f64; 6]| (0..3).map(|k| (ax[0] * m[k] + ax[1] * m[3 + k] + ax[2] * m[6 + k]).abs() * b[3 + k]).sum::<f64>();
        kin::dot(kin::sub(pm, pf), ax).abs() - ext(&mf, &bb(i.pads[0])) - ext(&mm, &bb(i.pads[1]))
    }
    /// 물체 i 의 지금 틀: 원점(놓인 바닥 가운데 높이 중간), 주축 · 부축 · 위 축, 반 높이
    fn obj_frame(&self, i: usize) -> (V3, V3, V3, V3, f64) {
        let s = &self.info.shape[i];
        let (p, r) = self.obj_pose(i);
        let t = kin::sub(p, kin::mv(&r, self.info.placed[i]));
        let o0 = [s.c[0], s.c[1], 0.5 * (s.top + s.bottom)];
        let (sy, cy) = s.yaw.sin_cos();
        (kin::add(kin::mv(&r, o0), t), kin::mv(&r, [cy, sy, 0.0]), kin::mv(&r, [-sy, cy, 0.0]), kin::col(&r, 2), 0.5 * (s.top - s.bottom))
    }
    /// 물체 i 의 지금 세계 축 정렬 상자(놓인 모양 상자를 돌린 것)
    fn obj_box(&self, i: usize) -> (V3, V3) {
        let s = &self.info.shape[i];
        let (o, l, w, z, hh) = self.obj_frame(i);
        let h: V3 = std::array::from_fn(|k| l[k].abs() * s.len / 2.0 + w[k].abs() * s.wid / 2.0 + z[k].abs() * hh);
        (kin::sub(o, h), kin::add(o, h))
    }
    /// 물체 i 의 지금 변환: 세계 = R · (물체 틀 점) + t (물체 틀 = 놓인 자리 세계)
    fn obj_tf(&self, i: usize) -> (M3, V3) {
        let (p, r) = self.obj_pose(i);
        (r, kin::sub(p, kin::mv(&r, self.info.placed[i])))
    }
    fn to_obj(&self, i: usize, p: V3) -> V3 {
        let (r, t) = self.obj_tf(i);
        kin::mtv(&r, kin::sub(p, t))
    }
    fn to_world(&self, i: usize, p: V3) -> V3 {
        let (r, t) = self.obj_tf(i);
        kin::add(kin::mv(&r, p), t)
    }
    /// 세계 점 p 가 물체 i 의 어느 부위인가(진짜 메쉬 모양 기준, 물리 껍질이 메운 곳이면 그렇게 적는다)
    fn part_of(&self, i: usize, p: V3) -> String {
        let g = &self.info.geo[i];
        g.ms.part(self.to_obj(i, p), Some(&g.ps))
    }
    /// 관절만 놓아 본다(물리 없이, 물체는 그대로): 운동학 검사용. 끝나면 load 로 되돌릴 것
    fn kin_set(&mut self, q: &[f64; 6]) {
        let mut qp = self.ps.w.qpos();
        for k in 0..6 {
            qp[self.info.jq[k]] = q[k];
        }
        self.ps.w.set_state(Some(&qp), None, None);
        self.ps.w.forward();
    }
    /// 지금 닫는 축(세계, 고정 턱 → 움직이는 턱)
    fn close_axis(&self, robot: &Robot, q: &[f64; 6]) -> V3 {
        kin::mv(&robot.tcp(q).r, self.info.jaw.c_tcp)
    }
    /// 패드마다 닿은 물체와 부위("o3 rim top")
    fn pad_parts(&self) -> [Option<String>; 2] {
        let info = self.info;
        let mut out = [None, None];
        for c in self.contacts() {
            for k in 0..2 {
                let other = if c.a == info.pads[k] { c.b } else if c.b == info.pads[k] { c.a } else { continue };
                if let Some(i) = info.obj(other) {
                    if out[k].is_none() {
                        out[k] = Some(format!("o{i} {}", self.part_of(i, c.pos)));
                    }
                }
            }
        }
        out
    }
}

/// 집게를 잰다(쉬는 자세, 관절만 놓아 봄): 집게 각마다 패드 틈, 패드 상자를 집게 기준점 틀로 옮겨 턱 두께 · 옆 폭 · 기준점 아래 손끝 · 패드 길이, 닫는 축
fn jaw_model(rig: &mut Rig, robot: &Robot, q0: &[f64; 6], xml: &Path) -> JawModel {
    let info = rig.info;
    let mut jm = JawModel::default();
    let n = jm.table.len();
    for k in 0..n {
        let g = GRIP_RANGE.0 + (GRIP_RANGE.1 - GRIP_RANGE.0) * k as f64 / (n - 1) as f64;
        let mut q = *q0;
        q[5] = g;
        rig.kin_set(&q);
        jm.table[k] = (g, rig.pad_gap());
    }
    jm.n = n;
    // 움직이는 패드가 닿는 높이: 집게 각마다 패드 상자(9×9×9 격자 점)에서 닫는 축으로 고정 패드에 가장 가까운 점의 (닫는 축 거리, 접근 축 자리).
    // 벌릴수록 움직이는 패드는 경첩 쪽(기준점 위)으로 올라가므로, 넓은 물체는 고정 패드보다 높은 곳에서 닿는다
    let pm_k = info.arm_geoms.iter().find(|x| x.0 == info.pads[1]).map(|x| x.1).unwrap_or([0.0; 6]);
    let mut mov = vec![];
    for k in 0..n {
        let mut q = *q0;
        q[5] = jm.table[k].0;
        rig.kin_set(&q);
        let tcp = robot.tcp(&q);
        let (pf, mf) = rig.geom(info.pads[0]);
        let (pm, mm) = rig.geom(info.pads[1]);
        let mut ax = [mf[0], mf[3], mf[6]];
        if kin::dot(kin::sub(pm, pf), ax) < 0.0 {
            ax = kin::scale(ax, -1.0);
        }
        let a = kin::col(&tcp.r, 0);
        let mut pts = vec![];
        for i in 0..=8 {
            for j in 0..=8 {
                for l in 0..=8 {
                    let loc = [pm_k[0] + pm_k[3] * (i as f64 / 4.0 - 1.0), pm_k[1] + pm_k[4] * (j as f64 / 4.0 - 1.0), pm_k[2] + pm_k[5] * (l as f64 / 4.0 - 1.0)];
                    let w: V3 = std::array::from_fn(|r| pm[r] + (0..3).map(|c| mm[3 * r + c] * loc[c]).sum::<f64>());
                    let d = kin::sub(w, tcp.p);
                    pts.push((kin::dot(d, ax), kin::dot(d, a)));
                }
            }
        }
        // 닿는 띠: 가장 가까운 면에서 2 mm 안 점들의 접근 축 자리 평균(거의 나란한 패드는 패드 가운데, 기운 패드는 가까운 끝)
        let cmin = pts.iter().map(|x| x.0).fold(f64::INFINITY, f64::min);
        let band: Vec<f64> = pts.iter().filter(|x| x.0 <= cmin + 0.002).map(|x| x.1).collect();
        mov.push((cmin, band.iter().sum::<f64>() / band.len().max(1) as f64));
    }
    // 틈 → 닿는 높이 표(틈이 커지는 차례로 16 칸)
    for (s, k) in (0..16).map(|s| (s, s * (n - 1) / 15)) {
        jm.jaw.mov[s] = [mov[k].0, mov[k].1];
    }
    let mut q = *q0;
    q[5] = GRIP_RANGE.1;
    rig.kin_set(&q);
    let tcp = robot.tcp(&q);
    let bb = |g: usize| info.arm_geoms.iter().find(|x| x.0 == g).map(|x| x.1).unwrap_or([0.0; 6]);
    // 패드 상자: 집게 기준점 틀(x = 접근, 닫는 축, 옆)의 가운데와 반 길이
    let pad = |g: usize| -> (V3, V3, [f64; 9]) {
        let (p, m) = rig.geom(g);
        let b = bb(g);
        let c: V3 = std::array::from_fn(|i| p[i] + (0..3).map(|j| m[3 * i + j] * b[j]).sum::<f64>());
        (c, [b[3], b[4], b[5]], m)
    };
    let (cf, hf, mf) = pad(info.pads[0]);
    let (cm, hm, mm) = pad(info.pads[1]);
    let mut ax = [mf[0], mf[3], mf[6]];
    if kin::dot(kin::sub(cm, cf), ax) < 0.0 {
        ax = kin::scale(ax, -1.0);
    }
    jm.c_tcp = kin::mtv(&tcp.r, ax);
    let a = kin::col(&tcp.r, 0);
    let h = kin::cross(a, ax);
    let ext = |m: &[f64; 9], hb: V3, d: V3| (0..3).map(|k| (d[0] * m[k] + d[1] * m[3 + k] + d[2] * m[6 + k]).abs() * hb[k]).sum::<f64>();
    jm.jaw.thick_f = 2.0 * ext(&mf, hf, ax);
    // 움직이는 패드 두께: 상자의 가장 얇은 변(벌린 각에서 닫는 축 투영은 비스듬한 상자의 길이라 크게 나온다)
    jm.jaw.thick_m = 2.0 * hm[0].min(hm[1]).min(hm[2]);
    let _ = (&mm, ext(&mm, hm, ax));
    jm.jaw.half_w = ext(&mf, hf, h).max(ext(&mm, hm, h));
    let fa = kin::dot(kin::sub(cf, tcp.p), a);
    jm.jaw.below = (fa + ext(&mf, hf, a)).max(0.0);
    jm.jaw.len = -(fa - ext(&mf, hf, a));
    jm.jaw.max_open = jm.table[..n].iter().map(|x| x.1).fold(0.0, f64::max);
    // 패드 마찰(MJCF fixed_jaw_pad friction: 미끄럼 · 비틀림), 물체 마찰(1, 0.01)과 큰 쪽
    let t = std::fs::read_to_string(xml).unwrap_or_default();
    if let Some(el) = t.split('<').find(|e| e.contains("name=\"fixed_jaw_pad\"")) {
        if let Some(f) = el.split(" friction=\"").nth(1).and_then(|s| s.split('"').next()) {
            let v: Vec<f64> = f.split_whitespace().filter_map(|x| x.parse().ok()).collect();
            jm.mu = v.first().copied().unwrap_or(1.0).max(1.0);
            jm.mu_t = v.get(1).copied().unwrap_or(0.01).max(0.01);
        }
    }
    jm.tau = info.frange[5];
    jm
}

/// 재울 물체 고르기: 명령 자세를 관절만 놓아 보며(물리 없이) 팔 상자가 5 cm, 집게 끝이 5 cm + 목표 물체 대각선(들고 옮기는 몫) 안으로 오는 물체,
/// 목표 물체, 그 물체들과 1 cm 안에 붙어 있는 물체는 깨워 두고 나머지를 재운다. 결과는 프로그램만으로 정해진다(같은 프로그램 = 같은 결과).
fn park_plan(rig: &mut Rig, robot: &Robot, start: &Snap, p: &Prog, goal: &Goal) -> Vec<usize> {
    let info = rig.info;
    let n = info.obj_body.len();
    rig.load(start);
    let boxes: Vec<(V3, V3)> = (0..n).map(|i| rig.obj_box(i)).collect();
    let mut awake = vec![false; n];
    if let Some(t) = goal.target {
        if t < n {
            awake[t] = true;
        }
    }
    if info.liq.is_some() {
        (0..n).filter(|&i| info.geo[i].ms.hollow.is_some()).for_each(|i| awake[i] = true);
    }
    let carry = 0.05 + goal.target.filter(|&t| t < n).map_or(0.05, |t| {
        let s = &info.shape[t];
        (s.len * s.len + s.wid * s.wid + (s.top - s.bottom).powi(2)).sqrt()
    });
    let mut qp = rig.ps.w.qpos();
    let mut check = |q: &[f64; 6], rig: &mut Rig, awake: &mut Vec<bool>| {
        for k in 0..6 {
            qp[info.jq[k]] = q[k];
        }
        rig.ps.w.set_state(Some(&qp), None, None);
        rig.ps.w.forward();
        let tip = robot.tcp(q).p;
        let tb = (tip.map(|x| x - carry), tip.map(|x| x + carry));
        for i in 0..n {
            if awake[i] {
                continue;
            }
            if box_dist(&tb, &boxes[i]) <= 0.0 || info.arm_geoms.iter().any(|(g, bb)| box_dist(&rig.arm_box(*g, bb), &boxes[i]) < 0.05) {
                awake[i] = true;
            }
        }
    };
    check(&start.target, rig, &mut awake);
    for (k, q) in p.cmds.iter().enumerate() {
        if k % 2 == 1 || k + 1 == p.cmds.len() {
            check(q, rig, &mut awake);
        }
    }
    loop {
        let more: Vec<usize> = (0..n).filter(|&i| !awake[i] && (0..n).any(|j| awake[j] && box_dist(&boxes[i], &boxes[j]) < 0.01)).collect();
        if more.is_empty() {
            break;
        }
        more.iter().for_each(|&i| awake[i] = true);
    }
    rig.load(start);
    (0..n).filter(|&i| !awake[i]).collect()
}

/// 재우기를 고르고 돌린다. 재운 물체에 팔 · 움직인 물체가 다가오면 그 물체를 깨워 처음부터 다시(결과는 깨운 채 돌린 것과 같다)
fn simulate_auto(rig: &mut Rig, robot: &Robot, start: &Snap, rest: &[(V3, M3)], p: &Prog, goal: &Goal, o: &RunOpt) -> (Out, Vec<usize>) {
    let mut park = park_plan(rig, robot, start, p, goal);
    loop {
        let out = simulate(rig, robot, start, rest, p, goal, o, &park, None);
        if out.wake.is_empty() {
            return (out, park);
        }
        park.retain(|i| !out.wake.contains(i));
    }
}

fn box_dist(a: &(V3, V3), b: &(V3, V3)) -> f64 {
    (0..3).map(|k| (a.0[k] - b.1[k]).max(b.0[k] - a.1[k]).max(0.0).powi(2)).sum::<f64>().sqrt()
}

// ------------------------------------------------------------------ 프로그램

/// 키프레임 구간 하나: 라벨, 시작 · 끝 시각(실행 시작부터 s), 끝에서 닿을 관절값
#[derive(Clone)]
struct Seg {
    label: String,
    t0: f64,
    t1: f64,
    q: [f64; 6],
}

#[derive(Clone)]
struct Prog {
    cmds: Vec<[f64; 6]>,
    segs: Vec<Seg>,
    speed: Value,
}

#[derive(Clone, Default)]
struct Goal {
    target: Option<usize>,
    lift: Option<f64>,
    place: Option<[f64; 2]>,
    place_yaw: Option<f64>,
    /// 놓은 뒤 바라는 기울기(°, 처음 자세의 위 축에서): 0 = 그대로 눕힘 · 세움, 90 = 누운 긴 물체를 세움(`place_tilt_deg`)
    place_tilt: f64,
    tol: f64,
    /// 에이전트가 정한 쥘 자리(`goal.grasp`): 고침 힌트 · 키프레임 표가 물체 가운데가 아니라 이 자리를 기준으로 잰다
    grasp: Option<Decl>,
    /// 물을 부을 그릇(`goal.pour_into`)과 끝에 그 속에 있어야 할 몫(`pour_min`, 기본 0.8)
    pour_into: Option<usize>,
    pour_min: f64,
}

/// 정한 쥘 자리(세계 m): 이름, 집게 기준점, 닫는 축(고정 → 움직이는 턱), 접근 축
#[derive(Clone)]
struct Decl {
    id: String,
    tip: V3,
    u: V3,
    approach: Option<V3>,
    /// 쥘 자리 폭(m): 닫은 뒤 쥠 확인이 턱 틈과 견준다
    width: Option<f64>,
}

#[derive(Clone, Default)]
struct RunOpt {
    level: u8,
    /// 촘촘한 기록: 시작 · 끝(s), 간격(명령 수)
    trace: Option<(f64, f64, usize)>,
    /// 접촉이 생기면 멈춤: 종류("object" · "desk" · "self" · "any" · 물체 번호)와 법선 힘 문턱
    until: Option<(Vec<String>, f64)>,
    /// 첫 실패 뒤에도 끝까지 돌림(`"full": true`, 세션 상태를 바꾸는 실행). 기본은 첫 실패에서 멈춤
    full: bool,
}

/// 명령마다 받는 필드(cmd · units 는 모두). 모르는 필드는 오류: 오타가 조용히 무시되지 않게
const RUN_F: &[&str] = &["keys", "q50", "labels", "rel", "interp", "goal", "level", "trace", "until", "full", "from", "commit", "variants", "sweep", "detail", "export"];
const LIVE_F: &[&str] = &["goal", "level", "trace", "until", "duration", "speed", "joint_duration", "joint_delay", "profile", "hold_s"];
const STATE_F: &[&str] = &["contacts", "objects", "fk"];
const CAM_F: &[&str] = &["cam", "eye_mm", "at_mm", "fov_deg", "depth", "name"];
const CMDS: &[(&str, &[&[&str]])] = &[
    ("info", &[]),
    ("state", &[STATE_F]),
    ("run", &[RUN_F]),
    ("traj", &[RUN_F]),
    ("solve", &[&["program", "goal", "free", "max_deg"]]),
    ("robust", &[&["program"]]),
    ("draft", &[&["target", "place_mm", "lift_mm", "place_yaw_deg", "place_tilt_deg", "place_z_mm", "place_tol_mm", "grasp", "tilt_deg", "pour_into", "pour_min"]]),
    ("move", &[LIVE_F, &["q", "dq"]]),
    ("grip", &[LIVE_F, &["to"]]),
    ("wait", &[LIVE_F, &["s"]]),
    ("moveto", &[LIVE_F, &["xyz_mm", "approach", "dry"]]),
    ("shape", &[&["id", "mem"]]),
    ("grasps", &[&["id", "mem", "n", "tilt_deg"]]),
    ("probe", &[&["from_mm", "dir", "to_mm"]]),
    ("reach", &[&["xyz_mm", "close_dir", "tilt_deg"]]),
    ("fk", &[&["q"]]),
    ("look", &[CAM_F]),
    ("replay", &[CAM_F, &["at_s", "every_s", "stream", "cols", "scale"]]),
    ("sheet", &[&["images", "out", "cols", "scale"]]),
    ("reset", &[STATE_F]),
    ("undo", &[STATE_F, &["n"]]),
    ("mark", &[&["name"]]),
    ("restore", &[STATE_F, &["name"]]),
    ("export", &[&["path", "run", "from"]]),
    ("config", &[&["vmax", "amax"]]),
    ("quit", &[]),
];

fn fields_of(c: &str) -> Option<Vec<&'static str>> {
    CMDS.iter().find(|x| x.0 == c).map(|x| x.1.iter().flat_map(|f| f.iter().copied()).collect())
}

/// 객체의 필드가 모두 아는 것인가(cmd · units 는 늘 받음)
fn known(v: &Value, what: &str, ok: &[&str]) -> Result<(), String> {
    let Some(m) = v.as_object() else { return Err(format!("{what}: expected a JSON object")) };
    for k in m.keys() {
        if k != "cmd" && k != "units" && !ok.contains(&k.as_str()) {
            return Err(format!("{what}: unknown field {k:?}; fields: {}", ok.join(" ")));
        }
    }
    Ok(())
}

fn joint_index(n: &str) -> Option<usize> {
    SHORT.iter().position(|s| *s == n).or_else(|| kin::JOINTS.iter().position(|s| *s == n))
}

/// 관절값 읽기: 배열 6 칸(null = base 그대로) 또는 {이름: 값}. rel 이면 base 에 더함
fn joints(v: &Value, base: &[f64; 6], rel: bool, deg: bool) -> Result<[f64; 6], String> {
    let conv = |x: f64| if deg { x.to_radians() } else { x };
    let mut q = *base;
    let mut set = |k: usize, x: f64| q[k] = if rel { base[k] + conv(x) } else { conv(x) };
    match v {
        Value::Array(a) => {
            if a.len() != 6 {
                return Err(format!("joints: exactly 6 values [pan, lift, elbow, wflex, wroll, grip] (null keeps the previous value), got {}; or an object {{\"pan\": 10}} for some joints", a.len()));
            }
            for (k, x) in a.iter().enumerate() {
                match x {
                    Value::Null => {}
                    _ => set(k, x.as_f64().ok_or(format!("joints: {} = {x} is not a number", SHORT[k]))?),
                }
            }
        }
        Value::Object(m) => {
            for (n, x) in m {
                let k = joint_index(n).ok_or(format!("joints: unknown joint {n:?}; names {SHORT:?}"))?;
                set(k, x.as_f64().ok_or(format!("joints: {n} = {x} is not a number"))?);
            }
        }
        _ => return Err("joints: an array of 6 values or an object {joint: value}".into()),
    }
    Ok(q)
}

/// 키프레임 보간: minjerk(키마다 멈춤) · spline(C2, 끝 속도 0) · pchip(넘침 없음) · hermite(이웃 기울기, 키의 v 우선) · linear
#[allow(clippy::type_complexity)]
fn curve(kind: &str, ts: &[f64], ys: &[[f64; 6]], vs: &[Option<[Option<f64>; 6]>]) -> Result<Box<dyn Fn(f64) -> [f64; 6] + Send + Sync>, String> {
    let n = ts.len();
    let h: Vec<f64> = (0..n - 1).map(|i| ts[i + 1] - ts[i]).collect();
    let mut m = vec![[0.0f64; 6]; n];
    for j in 0..6 {
        let d: Vec<f64> = (0..n - 1).map(|i| (ys[i + 1][j] - ys[i][j]) / h[i]).collect();
        match kind {
            "spline" if n > 2 => {
                // 끝 기울기 0 으로 묶은 3 차 스플라인: 안쪽 기울기의 삼중 대각 방정식(토마스 풀이)
                let k = n - 2;
                let (mut aa, mut bb, mut cc, mut rr) = (vec![0.0; k], vec![0.0; k], vec![0.0; k], vec![0.0; k]);
                for i in 1..n - 1 {
                    let r = i - 1;
                    aa[r] = h[i];
                    bb[r] = 2.0 * (h[i - 1] + h[i]);
                    cc[r] = h[i - 1];
                    rr[r] = 3.0 * (h[i] * d[i - 1] + h[i - 1] * d[i]);
                }
                for r in 1..k {
                    let w = aa[r] / bb[r - 1];
                    bb[r] -= w * cc[r - 1];
                    rr[r] -= w * rr[r - 1];
                }
                let mut x = vec![0.0; k];
                x[k - 1] = rr[k - 1] / bb[k - 1];
                for r in (0..k - 1).rev() {
                    x[r] = (rr[r] - cc[r] * x[r + 1]) / bb[r];
                }
                for i in 1..n - 1 {
                    m[i][j] = x[i - 1];
                }
            }
            "spline" | "pchip" => {
                for i in 1..n - 1 {
                    if d[i - 1] * d[i] > 0.0 {
                        let (w1, w2) = (2.0 * h[i] + h[i - 1], h[i] + 2.0 * h[i - 1]);
                        m[i][j] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i]);
                    }
                }
            }
            "hermite" => {
                for i in 1..n - 1 {
                    m[i][j] = (ys[i + 1][j] - ys[i - 1][j]) / (ts[i + 1] - ts[i - 1]);
                }
                for i in 0..n {
                    if let Some(Some(v)) = vs[i].map(|v| v[j]) {
                        m[i][j] = v;
                    }
                }
            }
            "linear" | "minjerk" => {}
            _ => return Err(format!("interp {kind}: minjerk · spline · pchip · hermite · linear")),
        }
    }
    let (ts, ys, kind) = (ts.to_vec(), ys.to_vec(), kind.to_string());
    Ok(Box::new(move |t: f64| {
        let i = ts.partition_point(|&x| x <= t).clamp(1, ts.len() - 1) - 1;
        let hh = ts[i + 1] - ts[i];
        let s = ((t - ts[i]) / hh).clamp(0.0, 1.0);
        std::array::from_fn(|j| {
            let (y0, y1) = (ys[i][j], ys[i + 1][j]);
            match kind.as_str() {
                "linear" => y0 + (y1 - y0) * s,
                "minjerk" => y0 + (y1 - y0) * s * s * s * (10.0 - 15.0 * s + 6.0 * s * s),
                _ => {
                    let (s2, s3) = (s * s, s * s * s);
                    (2.0 * s3 - 3.0 * s2 + 1.0) * y0 + (s3 - 2.0 * s2 + s) * hh * m[i][j] + (-2.0 * s3 + 3.0 * s2) * y1 + (s3 - s2) * hh * m[i + 1][j]
                }
            }
        })
    }))
}

/// 50 Hz 목표 열의 관절마다 가장 큰 속도 · 가속, 한계 넘음, 맞추려면 늘릴 시간 배율
fn speed_check(from: &[f64; 6], cmds: &[[f64; 6]], vmax: &[f64; 6], amax: &[f64; 6]) -> (Value, f64) {
    let (mut v, mut acc) = ([0.0f64; 6], [0.0f64; 6]);
    let (mut prev, mut pv) = (*from, [0.0; 6]);
    for c in cmds {
        for j in 0..6 {
            let vel = (c[j] - prev[j]) / DT;
            v[j] = v[j].max(vel.abs());
            acc[j] = acc[j].max(((vel - pv[j]) / DT).abs());
            pv[j] = vel;
        }
        prev = *c;
    }
    let k = (0..6).map(|j| (v[j] / vmax[j]).max((acc[j] / amax[j]).sqrt())).fold(0.0, f64::max);
    let over: Vec<&str> = (0..6).filter(|&j| v[j] > vmax[j] * 1.001 || acc[j] > amax[j] * 1.001).map(|j| SHORT[j]).collect();
    (json!({"vmax_deg_s": degs(&v), "amax_deg_s2": acc.map(|x| r1(x.to_degrees()).round()), "over_limit": over, "time_scale_to_fit": r2(k.max(1.0))}), k)
}

/// 프로그램 JSON → 50 Hz 명령과 구간. keys = [{label?, t | dt, q | dq, v?}] (보간 interp, 기본 minjerk), 또는 q50 = 50 Hz 배열 + labels [{t, label}]
fn compile(a: &Value, from: &[f64; 6], deg: bool, vmax: &[f64; 6], amax: &[f64; 6]) -> Result<Prog, String> {
    if let Some(Value::Array(rows)) = a.get("q50") {
        let rel = a.get("rel").and_then(Value::as_bool) == Some(true);
        let mut prev = *from;
        let mut cmds = vec![];
        for r in rows {
            let q = joints(r, &prev, rel, deg)?;
            cmds.push(q);
            prev = q;
        }
        if cmds.is_empty() {
            return Err("q50: empty".into());
        }
        let dur = cmds.len() as f64 * DT;
        let mut marks: Vec<(f64, String)> = a.get("labels").and_then(Value::as_array).map(|v| v.iter().filter_map(|x| Some((x.get("t")?.as_f64()?, x.get("label")?.as_str()?.to_string()))).collect()).unwrap_or_default();
        marks.retain(|m| m.0 > 0.0 && m.0 <= dur + 1e-9);
        marks.sort_by(|x, y| x.0.total_cmp(&y.0));
        if marks.last().is_none_or(|m| m.0 < dur - 1e-9) {
            marks.push((dur, "end".into()));
        }
        let mut segs = vec![];
        let mut t0 = 0.0;
        for (t, l) in marks {
            let k = ((t / DT).round() as usize).clamp(1, cmds.len()) - 1;
            segs.push(Seg { label: l, t0, t1: t, q: cmds[k] });
            t0 = t;
        }
        let (speed, k) = speed_check(from, &cmds, vmax, amax);
        // 날 50 Hz 열은 시간을 늘려 줄 수 없다: 한계를 넘으면 받지 않는다(실물 재생 형식이라)
        if k > 1.001 {
            return Err(format!("q50 rows exceed the speed limits ({}; {:.1}x too fast): spread the rows {:.1}x longer, or send keys, which are timed to the limits automatically",
                over_text(&speed), k, k));
        }
        return Ok(Prog { cmds, segs, speed });
    }
    let keys = a.get("keys").and_then(Value::as_array).ok_or("program: keys or q50")?;
    let interp = a.get("interp").and_then(Value::as_str).unwrap_or("minjerk");
    let mut ts = vec![0.0];
    let mut ys = vec![*from];
    let mut vs: Vec<Option<[Option<f64>; 6]>> = vec![Some([Some(0.0); 6])];
    let mut labels = vec![];
    for (i, k) in keys.iter().enumerate() {
        known(k, &format!("keys[{i}]"), &["label", "t", "dt", "q", "dq", "v"])?;
        let last = *ts.last().unwrap();
        let t = match (k.get("t").and_then(Value::as_f64), k.get("dt").and_then(Value::as_f64)) {
            (Some(t), _) => t,
            (None, Some(d)) => last + d,
            _ => return Err(format!("keys[{i}]: t (s from start) or dt (s after previous key)")),
        };
        if t <= last + 1e-9 {
            return Err(format!("keys[{i}]: time must increase ({t} <= {last})"));
        }
        let base = *ys.last().unwrap();
        let q = match (k.get("q"), k.get("dq")) {
            (Some(v), _) => joints(v, &base, false, deg)?,
            (None, Some(v)) => joints(v, &base, true, deg)?,
            _ => base,
        };
        let v = match k.get("v") {
            Some(v) => Some(joints(v, &[f64::NAN; 6], false, deg)?.map(|x| (!x.is_nan()).then_some(x))),
            None => None,
        };
        labels.push(k.get("label").and_then(Value::as_str).map(String::from).unwrap_or_else(|| format!("k{i}")));
        ts.push(t);
        ys.push(q);
        vs.push(v);
    }
    // 라디안을 도 자리에 쓴 실수: 모든 키 q 값이 ±π 안, 0 아닌 값이 있고, 키끼리 4° 도 안 움직이면 거절
    if deg {
        let raw: Vec<Vec<Option<f64>>> = keys.iter().filter_map(|k| k.get("q")?.as_array().map(|a| a.iter().map(Value::as_f64).collect())).collect();
        let vals = raw.iter().flatten().flatten();
        if raw.len() == keys.len() && vals.clone().all(|x| x.abs() <= std::f64::consts::PI) && vals.clone().any(|x| *x != 0.0)
            && (0..6).all(|j| {
                let c: Vec<f64> = raw.iter().filter_map(|r| r.get(j).copied().flatten()).collect();
                c.iter().cloned().fold(f64::NEG_INFINITY, f64::max) - c.iter().cloned().fold(f64::INFINITY, f64::min) < 4.0
            })
        {
            return Err("keys: the q values look like radians; q is in degrees (or send {\"cmd\":\"config\",\"units\":\"rad\"} first)".into());
        }
    }
    if vs.last().unwrap().is_none() {
        *vs.last_mut().unwrap() = Some([Some(0.0); 6]);
    }
    // 속도 · 가속 한계: 넘는 구간만 그 구간 배율만큼 늘린다(늘 켜짐). 이웃 구간이 엮이는 보간(spline 등)은 몇 번 되풀이하고,
    // 그래도 남으면 전체를 한 번 늘린다. 늘린 구간과 늘어난 시간은 speed.retimed 에 적는다
    let ts0 = ts.clone();
    let mut tsc = ts.clone();
    let build = |tsc: &[f64]| -> Result<Vec<[f64; 6]>, String> {
        let f = curve(interp, tsc, &ys, &vs)?;
        let dur = *tsc.last().unwrap();
        let n = (dur / DT).round().max(1.0) as usize;
        Ok((1..=n).map(|i| f((i as f64 * DT).min(dur))).collect())
    };
    let mut cmds = build(&tsc)?;
    for round in 0..5 {
        let (_, k) = speed_check(from, &cmds, vmax, amax);
        if k <= 1.0 {
            break;
        }
        if round == 4 {
            let s = k * 1.02;
            tsc = tsc.iter().map(|t| t * s).collect();
            cmds = build(&tsc)?;
            break;
        }
        // 구간마다 배율: 그 구간 명령만 본다(앞 구간 끝 명령에서 시작)
        let mut d: Vec<f64> = tsc.windows(2).map(|w| w[1] - w[0]).collect();
        for (i, di) in d.iter_mut().enumerate() {
            let a0 = ((tsc[i] / DT).round() as usize).min(cmds.len());
            let a1 = ((tsc[i + 1] / DT).round() as usize).min(cmds.len());
            if a1 <= a0 {
                continue;
            }
            let prev = if a0 == 0 { *from } else { cmds[a0 - 1] };
            let (_, ks) = speed_check(&prev, &cmds[a0..a1], vmax, amax);
            if ks > 1.0 {
                *di *= ks * 1.02;
            }
        }
        let mut acc = 0.0;
        tsc = std::iter::once(0.0).chain(d.iter().map(|x| {
            acc += x;
            acc
        })).collect();
        cmds = build(&tsc)?;
    }
    let (mut speed, _) = speed_check(from, &cmds, vmax, amax);
    let added = tsc.last().unwrap() - ts0.last().unwrap();
    if added > 1e-6 {
        let segs_x: serde_json::Map<String, Value> = (1..ts.len())
            .filter_map(|i| {
                let f = (tsc[i] - tsc[i - 1]) / (ts0[i] - ts0[i - 1]);
                (f > 1.001).then(|| (labels[i - 1].clone(), json!(r2(f))))
            })
            .collect();
        speed["retimed"] = json!({"added_s": r2(added), "stretched": segs_x, "note": "segments too fast for the speed limits were slowed down; key times after them moved by the same amount"});
    }
    let segs = (1..ts.len()).map(|i| Seg { label: labels[i - 1].clone(), t0: tsc[i - 1], t1: tsc[i], q: ys[i] }).collect();
    Ok(Prog { cmds, segs, speed })
}

/// 한계를 넘은 관절 글: "pan 1653°/s > 172°/s, lift …"
fn over_text(speed: &Value) -> String {
    let names = speed["over_limit"].as_array().cloned().unwrap_or_default();
    names
        .iter()
        .filter_map(|n| {
            let j = SHORT.iter().position(|s| Some(*s) == n.as_str())?;
            Some(format!("{} {:.0}°/s, {:.0}°/s²", SHORT[j], speed["vmax_deg_s"][j].as_f64().unwrap_or(0.0), speed["amax_deg_s2"][j].as_f64().unwrap_or(0.0)))
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn goal_of(a: &Value) -> Goal {
    let g = a.get("goal").unwrap_or(&Value::Null);
    let num = |k: &str| g.get(k).and_then(Value::as_f64);
    Goal {
        target: g.get("target").and_then(Value::as_u64).map(|x| x as usize),
        lift: num("lift_mm").map(|x| x / 1000.0),
        place: g.get("place_mm").and_then(|x| serde_json::from_value::<[f64; 2]>(x.clone()).ok()).map(|p| p.map(|x| x / 1000.0)),
        place_yaw: num("place_yaw_deg").map(f64::to_radians),
        place_tilt: num("place_tilt_deg").unwrap_or(0.0),
        tol: num("place_tol_mm").unwrap_or(20.0) / 1000.0,
        grasp: g.get("grasp").and_then(|x| {
            let v3 = |k: &str| serde_json::from_value::<[f64; 3]>(x.get(k)?.clone()).ok();
            Some(Decl { id: "given".into(), tip: v3("tip_mm")?.map(|c| c / 1000.0), u: kin::unit(v3("close_dir")?), approach: v3("approach").map(kin::unit), width: x.get("width_mm").and_then(Value::as_f64).map(|w| w / 1000.0) })
        }),
        pour_into: g.get("pour_into").and_then(Value::as_u64).map(|x| x as usize),
        pour_min: num("pour_min").unwrap_or(0.8),
    }
}

fn runopt_of(a: &Value) -> RunOpt {
    let tr = a.get("trace").filter(|x| !x.is_null()).map(|t| {
        let n = |k: &str, d: f64| t.get(k).and_then(Value::as_f64).unwrap_or(d);
        (n("from_s", 0.0), n("to_s", 1e9), ((1.0 / n("rate_hz", 50.0)) / DT).round().max(1.0) as usize)
    });
    let until = a.get("until").filter(|x| !x.is_null()).map(|u| {
        let what = match u.get("contact") {
            Some(Value::String(s)) => vec![s.clone()],
            Some(Value::Array(v)) => v.iter().map(|x| x.as_str().map(String::from).unwrap_or_else(|| x.to_string())).collect(),
            Some(Value::Number(n)) => vec![n.to_string()],
            _ => vec!["any".into()],
        };
        (what, u.get("force_n").and_then(Value::as_f64).unwrap_or(0.3))
    });
    let level = a.get("level").and_then(Value::as_u64).unwrap_or(if tr.is_some() { 6 } else { 4 }) as u8;
    RunOpt { level, trace: tr, until, full: a.get("full").and_then(Value::as_bool) == Some(true) }
}

// ------------------------------------------------------------------ 실행 · 보고

/// 실행 결과: 보고, 끝 상태, 돌린 명령 수, 한 줄 판정, 표 한 줄
struct Out {
    report: Value,
    end: Snap,
    done: usize,
    ok: bool,
    row: Value,
    /// 재웠는데 팔 · 움직인 물체가 다가온 물체: 깨워서 다시 돌려야 함
    wake: Vec<usize>,
}

struct Fail {
    t: f64,
    seg: usize,
    why: String,
    /// 고칠 집게 끝 이동(세계 m): 자코비안 힌트용
    fix: Option<V3>,
}

/// 쓰는 쪽(보기 · 생중계): 명령마다 (세계, 명령 번호)
type Hook<'a> = &'a mut dyn FnMut(&Rig, usize);

/// 프로그램 하나를 물리로 돌리며 사건 · 키프레임 · 물체 결과를 잰다(한 스레드, 그리기 없음)
#[allow(clippy::too_many_arguments)]
fn simulate(rig: &mut Rig, robot: &Robot, start: &Snap, rest: &[(V3, M3)], p: &Prog, goal: &Goal, o: &RunOpt, park: &[usize], hook: Option<Hook>) -> Out {
    let wall = Instant::now();
    let info = rig.info;
    let mut hook = hook;
    rig.load(start);
    rig.park(park);
    // 재운 물체 상자: 팔 · 움직인 물체가 30 mm 안으로 오면 깨워 다시 돌린다(Out.wake)
    let pboxes: Vec<(usize, (V3, V3))> = park.iter().map(|&i| (i, rig.obj_box(i))).collect();
    let mut wake: Vec<usize> = vec![];
    let n_obj = info.obj_body.len();
    let tg = goal.target.filter(|&i| i < n_obj);
    let start_pose: Vec<(V3, M3)> = (0..n_obj).map(|i| rig.obj_pose(i)).collect();
    let mut events: Vec<(f64, usize, Value)> = vec![];
    let mut fails: Vec<Fail> = vec![];
    // 접촉 쌍: (시작 시각, 마지막 명령, 최대 법선 힘, 최대 파고듦, 종류, 시작 구간)
    let mut active: BTreeMap<(usize, usize), (f64, usize, f64, f64, &'static str, usize, V3)> = BTreeMap::new();
    // 시작 때 이미 닿아 있던 쌍(쉬는 자세의 집게 – 책상 등)은 떨어졌다 다시 닿기 전까지 실패로 치지 않는다
    let mut pre: Vec<(usize, usize)> = rig.contacts().iter().map(|c| (c.a.min(c.b), c.a.max(c.b))).collect();
    let mut failed_pair: Vec<(usize, usize)> = vec![];
    let mut sat = [0usize; 6];
    // 포화 구간: (시작 시각, 시작 구간, 그동안 가장 큰 뒤처짐 rad). 위치 서보 kp 가 커서 움직일 때마다 잠깐 포화하므로 뒤처짐이 LAG 넘는 구간만 사건
    let mut sat_run: [Option<(f64, usize, f64)>; 6] = [None; 6];
    let mut prev_sat = [0usize; 6];
    let mut sat_failed = [false; 6];
    // 서보 과부하: 관절마다 힘 한계의 OVERLOAD_FRAC 이상이 이어진 시간(s)
    let mut over_s = [0.0f64; 6];
    let mut over_failed = [false; 6];
    // 집게 실행기: 닿음 전(None) · 조임(닿은 각, 시작 시각, None) · 쥐고 있기(…, Some(쥐기 시작한 각)). 프로그램 명령이 쥔 각보다 열리면 놓음
    let mut grip_phase: Option<(f64, f64, Option<f64>)> = None;
    let mut grip_hist: std::collections::VecDeque<f64> = Default::default();
    let mut grip_checked = false;
    let prog_grip = |k: usize| p.cmds[k.min(p.cmds.len() - 1)][5];
    let mut held = false;
    let mut ever_held: Option<f64> = None;
    let mut grasp_rel: Option<V3> = None;
    let mut grip_at_grasp = 0.0;
    let mut released: Option<f64> = None;
    let mut first_target_touch = false;
    // 쥠 바뀜 후보(이어진 명령 수, 처음 시각) · 쥔 채 공중인가 · 그 바뀜 후보 수
    let mut flip: (usize, Option<f64>) = (0, None);
    let (mut air, mut air_n) = (false, 0usize);
    let mut rest_seen = false;
    let mut still = 0usize;
    let mut last_tp = tg.map(|i| rig.obj_pose(i).0);
    let (mut max_lift, mut max_lift_t) = (0.0f64, 0.0);
    let mut other_max = vec![0.0f64; n_obj];
    let mut knocked = false;
    let mut clipped_seen = [false; 6];
    // 구간마다: 닿은 시각, 책상 · 다른 물체 최소 틈(m, 이름), 막힘(팔 접촉) · 포화
    let ns = p.segs.len();
    let mut reach: Vec<Option<f64>> = vec![None; ns];
    let mut clear_desk = vec![f64::INFINITY; ns];
    let mut clear_obj: Vec<(f64, usize)> = vec![(f64::INFINITY, 0); ns];
    let mut blocked: Vec<Option<String>> = vec![None; ns];
    let mut seg_sat: Vec<[bool; 6]> = vec![[false; 6]; ns];
    let mut rows: Vec<Value> = vec![];
    let mut trace = vec![];
    let ends: Vec<usize> = p.segs.iter().map(|s| ((s.t1 / DT).round() as usize).clamp(1, p.cmds.len()) - 1).collect();
    let mut si = 0usize;
    let mut done = 0usize;
    let mut stopped: Option<Value> = None;
    let mut target = start.target;
    let mut unstable = false;
    let mut phys_s = 0.0;
    // 물: 처음 그릇에 든 수, 붓기 시작(처음 그릇에서 나간 알갱이 2 % 넘음) · 부을 그릇에 첫 알갱이 · 흘림 시작 시각
    let liq_src = info.liq.as_ref().map(|l| l.src);
    let liq_count0 = if info.liq.is_some() { Some(rig.liquid_count()) } else { None };
    let in_of = |c: &(Vec<(usize, usize)>, usize, usize, usize), i: Option<usize>| i.and_then(|i| c.0.iter().find(|x| x.0 == i)).map_or(0, |x| x.1);
    let (mut pour_t, mut in_t, mut spill_t): (Option<f64>, Option<f64>, Option<f64>) = (None, None, None);
    let mut early = false;
    for (k, cmd) in p.cmds.iter().enumerate() {
        let t = (k + 1) as f64 * DT;
        while si + 1 < ns && k > ends[si] {
            si += 1;
        }
        let mut q = *cmd;
        for j in 0..6 {
            let c = q[j].clamp(info.range[j].0, info.range[j].1);
            let (lo, hi) = info.range[j];
            // 0.01° 여유: 도(deg)로 쓴 한계값(−10°)이 MJCF 라디안 한계와 반올림만큼 다른 것
            if (q[j] < lo - 2e-4 || q[j] > hi + 2e-4) && !clipped_seen[j] {
                clipped_seen[j] = true;
                fails.push(Fail { t, seg: si, why: format!("{} commanded {:.1}° beyond its limit [{:.1}, {:.1}]°", SHORT[j], q[j].to_degrees(), info.range[j].0.to_degrees(), info.range[j].1.to_degrees()), fix: None });
            }
            q[j] = c;
        }
        // 프로그램이 낸 집게 명령(쥠 · 놓음 판정은 이것으로: 실행기가 바꾼 명령이 아니라)
        let pq5 = q[5];
        // 집게 실행기(실물 팔도 같은 차례): 닫는 명령이 물체에 막혀 멈추면 그 각에서 SQUEEZE 만큼 더 조이고(SQUEEZE_S),
        // 그 뒤 힘 한계의 HOLD_FRAC 로 쥐고 있는다(명령마다 지금 각 − HOLD_FRAC 힘만큼: 토크 한계를 낮추고 끝까지 닫은 서보와 같다). 프로그램이 쥔 각보다 열면 놓음
        {
            let jm = &info.jaw;
            let qm0 = rig.q();
            let pg = q[5];
            match grip_phase {
                None => {
                    grip_hist.push_back(qm0[5]);
                    if grip_hist.len() > STALL_N {
                        grip_hist.pop_front();
                    }
                    let still = grip_hist.len() == STALL_N && grip_hist.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b)) - grip_hist.iter().fold(f64::INFINITY, |a, &b| a.min(b)) < STALL_MOVE;
                    if still && pg < qm0[5] - STALL_LAG && pg <= prog_grip(k.saturating_sub(1)) + 1e-9 {
                        grip_hist.clear();
                        grip_phase = Some((qm0[5], t, None));
                        events.push((t, si, json!({"ev": "gripper_contact", "gap_mm": r1(jm.gap(qm0[5]) * 1000.0)})));
                    }
                }
                Some((ac, t0, None)) => {
                    if pg > ac + 0.05 {
                        grip_phase = None;
                    } else if t - t0 >= SQUEEZE_S {
                        grip_phase = Some((ac, t0, Some(qm0[5])));
                        let gap = jm.gap(qm0[5]);
                        events.push((t, si, json!({"ev": "gripper_hold", "gap_mm": r1(gap * 1000.0)})));
                        // 쥠 확인: 닿은 틈이 쥘 자리 폭과 맞나(실물 팔은 집게 각만 안다)
                        if !grip_checked && tg.is_some() {
                            grip_checked = true;
                            if let Some(w) = goal.grasp.as_ref().and_then(|d| d.width) {
                                if (gap - w).abs() > GRASP_TOL.max(GRASP_TOL_K * w) {
                                    fails.push(Fail { t, seg: si, why: format!("grasp check: the jaws stopped at {:.0} mm but the grasp is {:.0} mm wide (holding something else or the wrong part); open, lift, re-scan and retry", gap * 1000.0, w * 1000.0), fix: None });
                                }
                            }
                        }
                    }
                }
                Some((_, _, Some(h))) => {
                    if pg > qm0[5].max(h) + 0.05 {
                        grip_phase = None;
                    }
                }
            }
            match grip_phase {
                Some((ac, _, None)) => q[5] = q[5].max(jm.angle_for(jm.gap(ac) - SQUEEZE)).max(GRIP_RANGE.0),
                Some((_, _, Some(_))) => q[5] = q[5].max(qm0[5] - HOLD_FRAC * info.frange[5] / info.kp),
                None => {}
            }
            // 빈손 닫힘: 아직 쥔 적 없이 닫는 키가 끝났는데 닿음이 없다(집게가 명령 각까지 닫힘)
            if k == ends[si] && !grip_checked && tg.is_some() && ever_held.is_none() && grip_phase.is_none() && si > 0 && p.segs[si].q[5] < p.segs[si - 1].q[5] - 0.1745 {
                grip_checked = true;
                fails.push(Fail { t, seg: si, why: format!("grasp check: the gripper closed to {:.0} mm without meeting anything (missed the object); open, lift, re-scan and retry", jm.gap(qm0[5]) * 1000.0), fix: None });
            }
        }
        target = q;
        let ts = Instant::now();
        rig.step(&q, &mut sat);
        rig.hold_parked();
        phys_s += ts.elapsed().as_secs_f64();
        done = k + 1;
        if let (Some(l), Some(c0)) = (&info.liq, &liq_count0) {
            if k % 5 == 4 {
                let c = rig.liquid_count();
                let n0 = in_of(c0, liq_src);
                if pour_t.is_none() && in_of(&c, liq_src) + l.n / 50 < n0 {
                    pour_t = Some(t);
                    events.push((t, si, json!({"ev": "pour_start", "left_source": n0 - in_of(&c, liq_src)})));
                }
                if in_t.is_none() && goal.pour_into.is_some() && in_of(&c, goal.pour_into) > in_of(c0, goal.pour_into) {
                    in_t = Some(t);
                    events.push((t, si, json!({"ev": "first_in_target", "into": goal.pour_into})));
                }
                if spill_t.is_none() && c.1 + c.2 > c0.1 + c0.2 {
                    spill_t = Some(t);
                    events.push((t, si, json!({"ev": "spill_start", "on_desk": c.1, "off_desk": c.2})));
                    // 붓기는 한 알갱이도 흘리지 않아야 된다(실물은 책상에 물)
                    if goal.pour_into.is_some() {
                        fails.push(Fail { t, seg: si, why: format!("spilled water ({} on the desk, {} off it)", c.1.saturating_sub(c0.1), c.2.saturating_sub(c0.2)), fix: None });
                    }
                }
            }
        }
        if rig.ps.w.qvel().iter().any(|v| !v.is_finite() || v.abs() > 100.0) {
            unstable = true;
            fails.push(Fail { t, seg: si, why: "physics unstable (velocity blew up)".into(), fix: None });
            break;
        }
        let qm = rig.q();
        // 서보 과부하: 팔 관절은 그 자세에서 중력을 버티는 토크(링크 + 쥔 물체 + 그 속 물, kin::gravity_torque — 위치 서보가 움직이며 잠깐 한계까지 쓰는 힘은 빼고),
        // 집게는 실제 구동기 힘(쥐는 힘)
        let tq = {
            let loads = match tg {
                Some(ti) if held => rig.load_of(ti),
                _ => vec![],
            };
            let g = robot.gravity_torque(&qm, &loads);
            let f = rig.torque();
            [g[0], g[1], g[2], g[3], g[4], f[5]]
        };
        for j in 0..6 {
            over_s[j] = if tq[j].abs() >= OVERLOAD_FRAC * info.frange[j] { over_s[j] + DT } else { 0.0 };
            if over_s[j] > OVERLOAD_S && !over_failed[j] {
                over_failed[j] = true;
                fails.push(Fail { t, seg: si, why: format!("{} overloaded: over {:.0} % of its {:.2} N·m for {OVERLOAD_S:.0} s (the STS3215 protection cuts its torque)", SHORT[j], OVERLOAD_FRAC * 100.0, info.frange[j]), fix: None });
            }
        }
        // 포화 구간(집게 포함: 쥐고 있을 때는 실행기가 힘을 낮춘다)
        for j in 0..6 {
            let now = sat[j] > prev_sat[j];
            let lag = (q[j] - qm[j]).abs();
            if now && lag > LAG {
                seg_sat[si][j] = true;
            }
            match (now, &mut sat_run[j]) {
                (true, None) => sat_run[j] = Some((t, si, lag)),
                (true, Some(r)) => {
                    r.2 = r.2.max(lag);
                    // 힘 한계에서 뒤처진 채 1 s 넘게: 무엇에 막혔거나 너무 무겁다(실물 서보는 과부하로 멈춘다)
                    if !sat_failed[j] && r.2 > LAG && lag > LAG && t - r.0 > SAT_FAIL_S {
                        sat_failed[j] = true;
                        fails.push(Fail { t, seg: si, why: format!("{} held at its torque limit for over {SAT_FAIL_S:.0} s, {:.0}° behind its command (blocked or overloaded)", SHORT[j], lag.to_degrees()), fix: None });
                    }
                }
                (false, Some((t0, s0, l))) => {
                    if *l > LAG {
                        events.push((*t0, *s0, json!({"ev": "saturated", "joint": SHORT[j], "to": r2(t), "max_lag_deg": d1(*l)})));
                    }
                    sat_run[j] = None;
                }
                _ => {}
            }
        }
        prev_sat = sat;
        // 접촉
        let cs = rig.contacts();
        let mut pad_on = [false; 2];
        let mut tg_desk = false;
        let mut seen: Vec<(usize, usize)> = vec![];
        let mut hit: Option<Value> = None;
        for c in &cs {
            let kd = info.kind(c.a, c.b);
            for k2 in 0..2 {
                if c.a == info.pads[k2] || c.b == info.pads[k2] {
                    let other = if c.a == info.pads[k2] { c.b } else { c.a };
                    if tg.is_some() && info.obj(other) == tg {
                        pad_on[k2] = true;
                    }
                }
            }
            if kd == "object-desk" {
                if tg.is_some() && (info.obj(c.a) == tg || info.obj(c.b) == tg) {
                    tg_desk = true;
                }
                continue;
            }
            if kd == "other" {
                continue;
            }
            let key = (c.a.min(c.b), c.a.max(c.b));
            if seen.contains(&key) {
                if let Some(e) = active.get_mut(&key) {
                    if c.n > e.2 {
                        (e.2, e.6) = (c.n, c.pos);
                    }
                    e.3 = e.3.max(c.depth);
                }
                continue;
            }
            seen.push(key);
            let e = active.entry(key).or_insert((t, k, 0.0, 0.0, kd, si, c.pos));
            e.1 = k;
            if c.n > e.2 {
                (e.2, e.6) = (c.n, c.pos);
            }
            e.3 = e.3.max(c.depth);
            let is_tg = tg.is_some() && (info.obj(c.a) == tg || info.obj(c.b) == tg);
            if kd == "arm-object" && is_tg && !first_target_touch {
                first_target_touch = true;
                events.push((t, si, json!({"ev": "first_contact_target", "link": info.pname[if info.obj(c.a).is_some() { c.b } else { c.a }], "pos_mm": mm3(c.pos), "part": rig.part_of(tg.unwrap(), c.pos)})));
            }
            // 실패가 되는 접촉(쌍마다 한 번)
            let bad = match kd {
                "arm-desk" => {
                    let link = &info.pname[if info.parts[c.a] == Part::Desk { c.b } else { c.a }];
                    let lim = if link.starts_with("moving_jaw") { DESK_N_JAW } else { DESK_N };
                    c.n > lim || c.depth > DESK_DEPTH
                }
                .then(|| format!("{} hit the desk ({:.1} N, {:.1} mm deep)", info.pname[if info.parts[c.a] == Part::Desk { c.b } else { c.a }], c.n, c.depth * 1000.0)),
                "arm-object" if !is_tg && c.n > 0.1 => Some(format!("{} hit {} ({:.1} N)", info.pname[if info.obj(c.a).is_some() { c.b } else { c.a }], info.pname[if info.obj(c.a).is_some() { c.a } else { c.b }], c.n)),
                "self" if c.n > 0.1 => Some(format!("self-collision {} / {} ({:.1} N)", info.pname[c.a], info.pname[c.b], c.n)),
                _ => None,
            };
            if let Some(why) = bad {
                if !failed_pair.contains(&key) && !pre.contains(&key) {
                    failed_pair.push(key);
                    let fix = (kd == "arm-desk").then_some([0.0, 0.0, c.depth + 0.005]);
                    fails.push(Fail { t, seg: si, why, fix });
                }
            }
            if kd != "object-object" {
                blocked[si].get_or_insert_with(|| match info.obj(c.a).or(info.obj(c.b)) {
                    Some(i) => format!("{} touching {} ({})", info.pname[c.a], info.pname[c.b], rig.part_of(i, c.pos)),
                    None => format!("{} touching {}", info.pname[c.a], info.pname[c.b]),
                });
            }
            if let Some((what, f)) = &o.until {
                let ok = what.iter().any(|w| match w.as_str() {
                    "any" => kd != "object-object",
                    "object" => kd == "arm-object",
                    "desk" => kd == "arm-desk",
                    "self" => kd == "self",
                    s => kd == "arm-object" && s.trim_start_matches('o').parse::<usize>().ok().is_some_and(|i| info.obj(c.a) == Some(i) || info.obj(c.b) == Some(i)),
                });
                if ok && c.n >= *f && hit.is_none() {
                    hit = Some(json!({"t": r2(t), "a": info.pname[c.a], "b": info.pname[c.b], "kind": kd, "normal_n": r2(c.n)}));
                }
            }
        }
        // 끝난 접촉(5 명령 = 0.1 s 넘게 안 보이면)
        let gone: Vec<(usize, usize)> = active.iter().filter(|(_, e)| k > e.1 + 5).map(|(key, _)| *key).collect();
        for key in gone {
            let e = active.remove(&key).unwrap();
            pre.retain(|x| *x != key);
            events.push((e.0, e.5, contact_ev(rig, key, &e, json!(r2((e.1 + 1) as f64 * DT)))));
        }
        // 쥠 · 미끄러짐 · 놓음 · 떨어뜨림
        if let Some(ti) = tg {
            let (tp, tr) = rig.obj_pose(ti);
            let tcp = robot.tcp(&qm);
            let rel = kin::mtv(&tcp.r, kin::sub(tp, tcp.p));
            // 쥠 · 공중 상태는 DEB 명령(0.1 s) 이어져야 바뀐다: 닫는 동안 · 내려놓는 동안의 깜빡임을 사건으로 치지 않는다
            let both = pad_on[0] && pad_on[1];
            if both != held {
                flip.0 += 1;
                flip.1.get_or_insert(t);
            } else {
                flip = (0, None);
            }
            if flip.0 >= DEB {
                let t0 = flip.1.unwrap_or(t);
                flip = (0, None);
                held = both;
                if held {
                    events.push((t0, si, json!({"ev": "grasp_established", "pad_gap_mm": r1(rig.pad_gap() * 1000.0)})));
                    ever_held.get_or_insert(t0);
                    grasp_rel = Some(rel);
                    grip_at_grasp = pq5;
                    (air, air_n) = (false, 0);
                } else if pq5 > grip_at_grasp + 0.05 {
                    released = Some(t0);
                    events.push((t0, si, json!({"ev": "release", "pos_mm": mm3(tp), "height_mm": r1((tp[2] - rest[ti].0[2]) * 1000.0)})));
                } else if !tg_desk {
                    events.push((t0, si, json!({"ev": "drop", "pos_mm": mm3(tp)})));
                    fails.push(Fail { t: t0, seg: si, why: format!("dropped the target at {:.0} mm height", (tp[2] - rest[ti].0[2]) * 1000.0), fix: None });
                } else {
                    events.push((t0, si, json!({"ev": "grip_lost_on_desk", "pos_mm": mm3(tp)})));
                }
            }
            if held {
                // 미끄러짐은 집게를 여는 동안(놓는 중)은 세지 않는다
                if let Some(r0) = grasp_rel.filter(|_| pq5 <= grip_at_grasp + 0.05) {
                    let d = kin::norm(kin::sub(rel, r0));
                    if d > SLIP {
                        events.push((t, si, json!({"ev": "slip", "mm": r1(d * 1000.0)})));
                        grasp_rel = Some(rel);
                    }
                }
                if !tg_desk != air {
                    air_n += 1;
                } else {
                    air_n = 0;
                }
                if air_n >= DEB {
                    (air, air_n) = (!air, 0);
                    events.push((t, si, if air { json!({"ev": "lifted_off"}) } else { json!({"ev": "set_down", "pos_mm": mm3(tp)}) }));
                }
            }
            let lift = tp[2] - rest[ti].0[2];
            if lift > max_lift {
                (max_lift, max_lift_t) = (lift, t);
            }
            // 닫는 구간에서 턱이 물체를 고정 턱 쪽으로 미는 것은 가운데 맞추기(쥘 자리 여유만큼): 밀림으로 치지 않는다
            let closing = si > 0 && p.segs[si].q[5] < p.segs[si - 1].q[5] - 0.1745;
            if ever_held.is_none() && !knocked && !closing && kin::norm(kin::sub(tp, start_pose[ti].0)) > KNOCK {
                knocked = true;
                fails.push(Fail { t, seg: si, why: format!("pushed the target {:.0} mm before grasping it", kin::norm(kin::sub(tp, start_pose[ti].0)) * 1000.0), fix: None });
            }
            // 놓은 뒤 멈춤
            if (released.is_some() || (ever_held.is_some() && !held)) && !rest_seen {
                let v = last_tp.map_or(1.0, |l| kin::norm(kin::sub(tp, l)) / DT);
                still = if v < 0.005 && tg_desk { still + 1 } else { 0 };
                if still >= 10 {
                    rest_seen = true;
                    let tilt = kin::dot(kin::col(&tr, 2), kin::col(&rest[ti].1, 2)).clamp(-1.0, 1.0).acos().to_degrees();
                    events.push((t - 9.0 * DT, si, json!({"ev": "target_at_rest", "pos_mm": mm3(tp), "tilt_deg": r1(tilt)})));
                    if (tilt - goal.place_tilt).abs() > TOPPLE_DEG {
                        events.push((t, si, json!({"ev": "toppled", "tilt_deg": r1(tilt)})));
                    }
                }
            }
            last_tp = Some(tp);
        }
        // 다른 물체 흔들림
        for i in (0..n_obj).filter(|&i| Some(i) != tg) {
            let d = kin::norm(kin::sub(rig.obj_pose(i).0, start_pose[i].0));
            if d > DISTURB && other_max[i] <= DISTURB {
                fails.push(Fail { t, seg: si, why: format!("o{i}:{} moved {:.0} mm", info.names[i], d * 1000.0), fix: None });
            }
            other_max[i] = other_max[i].max(d);
        }
        // 틈: 팔 geom 상자 ↔ 책상 · 다른 물체 상자
        let boxes: Vec<(usize, (V3, V3))> = (0..n_obj).filter(|&i| Some(i) != tg).map(|i| (i, rig.obj_box(i))).collect();
        for (i, pb) in &pboxes {
            for j in (0..n_obj).filter(|&j| rig.parked[j].is_none() && kin::norm(kin::sub(rig.obj_pose(j).0, start_pose[j].0)) > 0.002) {
                if box_dist(&rig.obj_box(j), pb) < 0.03 && !wake.contains(i) {
                    wake.push(*i);
                }
            }
        }
        for (g, bb) in &info.arm_geoms {
            let ab = rig.arm_box(*g, bb);
            for (i, pb) in &pboxes {
                if box_dist(&ab, pb) < 0.03 && !wake.contains(i) {
                    wake.push(*i);
                }
            }
            clear_desk[si] = clear_desk[si].min(ab.0[2] - kin::DESK_Z);
            for (i, ob) in &boxes {
                let d = box_dist(&ab, ob);
                if d < clear_obj[si].0 {
                    clear_obj[si] = (d, *i);
                }
            }
        }
        // 키프레임 닿음: 팔 관절 5 개가 모두 1° 안
        if reach[si].is_none() && (0..5).all(|j| (qm[j] - p.segs[si].q[j]).abs() < 1f64.to_radians()) {
            reach[si] = Some(t - p.segs[si].t0);
        }
        if o.trace.is_some_and(|(a, b, e)| t >= a - 1e-9 && t <= b + 1e-9 && k % e == 0) {
            let tp = tg.map(|i| mm3(rig.obj_pose(i).0));
            let fsum = |pad: usize| cs.iter().filter(|c| c.a == pad || c.b == pad).map(|c| c.n).sum::<f64>();
            trace.push(json!([r2(t), degs(&qm), degs(&rig.qd()), degs(&q), rig.torque().map(r2), r2(fsum(info.pads[0])), r2(fsum(info.pads[1])), tp]));
        }
        if let Some(h) = hook.as_mut() {
            h(rig, k);
        }
        // 키프레임 끝: 표 한 줄 · 빈손으로 닫힘 판정
        if k == ends[si] {
            rows.push(key_row(rig, robot, p, si, &qm, tg, goal, ever_held.is_some(), reach[si], &blocked[si], &seg_sat[si], clear_desk[si], clear_obj[si], &mut fails, t));
        }
        if let Some(h) = hit {
            stopped = Some(h);
            for j in 0..5 {
                target[j] = qm[j];
            }
            break;
        }
        // 첫 실패에서 멈춤: 그 뒤를 더 돌려도 첫 실패는 그대로다(물리 시간 아낌)
        if !o.full && !fails.is_empty() {
            early = true;
            stopped = Some(json!({"t": r2(t), "at": "first failure (\"full\": true runs to the end)"}));
            for j in 0..5 {
                target[j] = qm[j];
            }
            break;
        }
    }
    let t_end = done as f64 * DT;
    // 끝까지 돌았는데 마지막 키에 못 닿음: 막혔거나 너무 빠르다
    if !early && !unstable && stopped.is_none() && done == p.cmds.len() {
        if let Some(s) = p.segs.last() {
            let qm = rig.q();
            if let Some(j) = (0..5).max_by(|&a, &b| (qm[a] - s.q[a]).abs().total_cmp(&(qm[b] - s.q[b]).abs())).filter(|&j| (qm[j] - s.q[j]).abs() > END_ERR) {
                let why = match &blocked[ns - 1] {
                    Some(b) => format!("blocked: {b}"),
                    None if seg_sat[ns - 1].iter().any(|x| *x) => "at its torque limit".into(),
                    None => "still moving".into(),
                };
                fails.push(Fail { t: t_end, seg: ns - 1, why: format!("ended {:.0}° from the last key ({} {:.1}° vs {:.1}°, {why})", (qm[j] - s.q[j]).abs().to_degrees(), SHORT[j], qm[j].to_degrees(), s.q[j].to_degrees()), fix: None });
            }
        }
    }
    for (key, e) in std::mem::take(&mut active) {
        events.push((e.0, e.5, contact_ev(rig, key, &e, json!("end"))));
    }
    for j in 0..6 {
        if let Some((t0, s0, l)) = sat_run[j] {
            if l > LAG {
                events.push((t0, s0, json!({"ev": "saturated", "joint": SHORT[j], "to": "end", "max_lag_deg": d1(l)})));
            }
        }
    }
    // 물체 결과 · 목표 판정
    let last_seg = ns.saturating_sub(1).min(si);
    let mut tj = Value::Null;
    if let Some(ti) = tg {
        let (tp, tr) = rig.obj_pose(ti);
        let (_, l, ..) = rig.obj_frame(ti);
        let tilt = kin::dot(kin::col(&tr, 2), kin::col(&rest[ti].1, 2)).clamp(-1.0, 1.0).acos().to_degrees();
        let yaw = l[1].atan2(l[0]);
        let gm = &info.geo[ti].ms;
        // 놓은 자리 기준: 눕힌 · 세운 그대로면 몸통 가운데 밑면, 기울여 놓는 목표(place_tilt_deg)면 몸통 가운데(밑면이 옆으로 감)
        let tilted_goal = goal.place_tilt.abs() > TOPPLE_DEG;
        let bc = rig.to_world(ti, [gm.c[0], gm.c[1], if tilted_goal { 0.5 * (gm.lo[2] + gm.hi[2]) } else { gm.lo[2] }]);
        let orient_ok = (tilt - goal.place_tilt).abs() <= TOPPLE_DEG;
        let mut j = json!({"id": ti, "name": info.names[ti], "start_mm": mm3(start_pose[ti].0), "max_lift_mm": r1(max_lift * 1000.0), "max_lift_t": r2(max_lift_t),
            "final_mm": mm3(tp), "body_center_final_mm": mm3(bc), "final_yaw_deg": r1(yaw.to_degrees()), "tilt_deg": r1(tilt), "upright": tilt <= TOPPLE_DEG, "orientation_ok": orient_ok, "held_at_end": held,
            "grasped_at": ever_held.map(r2), "released_at": released.map(r2)});
        if ever_held.is_none() && !unstable && !early {
            fails.push(Fail { t: t_end, seg: last_seg, why: "never grasped the target".into(), fix: None });
        }
        if let Some(need) = goal.lift.filter(|_| !early) {
            if ever_held.is_some() && max_lift < need {
                let s = p.segs.iter().position(|s| s.t1 >= max_lift_t - 1e-9).unwrap_or(last_seg);
                fails.push(Fail { t: max_lift_t, seg: s, why: format!("lifted only {:.0} mm (goal {:.0} mm)", max_lift * 1000.0, need * 1000.0), fix: Some([0.0, 0.0, need - max_lift]) });
            }
        }
        // 쓰러짐을 놓은 자리보다 먼저 적는다(쓰러진 물체의 자리 오차는 옮겨서 고칠 것이 아니다)
        let toppled = ever_held.is_some() && !held && !orient_ok && !early;
        if toppled {
            let why = if tilted_goal {
                format!("target toppled (tilt {tilt:.0}°, goal {:.0}°): turn it by the goal tilt about the closing axis before setting it down, then lower it straight", goal.place_tilt)
            } else {
                format!("target toppled (tilt {tilt:.0}°): set it down lower and slower, upright (place pose = grasp pose turned about the vertical)")
            };
            fails.push(Fail { t: released.unwrap_or(t_end), seg: last_seg, why, fix: None });
        }
        if let Some(pl) = goal.place {
            // 놓은 자리 = 몸통 가운데 밑면(손잡이 · 튀어나온 곳이 끌어당긴 경계 상자 가운데가 아니라)
            let e = [pl[0] - bc[0], pl[1] - bc[1]];
            let d = (e[0] * e[0] + e[1] * e[1]).sqrt();
            j["place_err_mm"] = json!(r1(d * 1000.0));
            j["place_err_xy_mm"] = json!([r1(e[0] * 1000.0), r1(e[1] * 1000.0)]);
            if let Some(gy) = goal.place_yaw {
                let dy = (yaw - gy + std::f64::consts::FRAC_PI_2).rem_euclid(std::f64::consts::PI) - std::f64::consts::FRAC_PI_2;
                j["yaw_err_deg"] = json!(r1(dy.to_degrees()));
            }
            let tr = released.unwrap_or(t_end);
            let s = p.segs.iter().position(|s| s.t1 >= tr - 1e-9).unwrap_or(last_seg);
            if early {
            } else if held {
                fails.push(Fail { t: t_end, seg: last_seg, why: "still holding the target at the end (no release)".into(), fix: None });
            } else if ever_held.is_some() && d > goal.tol {
                fails.push(Fail { t: tr, seg: s, why: format!("placed {:.0} mm from the goal (dx {:+.0}, dy {:+.0} mm)", d * 1000.0, e[0] * 1000.0, e[1] * 1000.0), fix: (!toppled).then_some([e[0], e[1], 0.0]) });
            }
        }
        tj = j;
    }
    // 물 결과: 그릇마다 든 수, 흘린 수(책상 · 바닥), 부을 그릇 몫
    let mut liq_j = Value::Null;
    let mut poured: Option<(usize, usize, usize)> = None;
    if let (Some(l), Some(c0)) = (&info.liq, &liq_count0) {
        let c = rig.liquid_count();
        let v: Vec<Value> = c.0.iter().map(|&(i, k)| json!({"id": i, "name": info.names[i], "start": in_of(c0, Some(i)), "end": k})).collect();
        let out0 = c0.1 + c0.2 + c0.3;
        let spilled = (c.1 + c.2 + c.3).saturating_sub(out0);
        liq_j = json!({"particles": l.n, "radius_mm": r1(l.r * 1000.0), "source": l.src, "vessels": v, "spilled": spilled, "on_desk": c.1, "off_desk": c.2, "elsewhere": c.3,
            "pour_start_t": pour_t.map(r2), "first_in_target_t": in_t.map(r2), "spill_start_t": spill_t.map(r2)});
        if let Some(pi) = goal.pour_into {
            let got = in_of(&c, Some(pi)).saturating_sub(in_of(c0, Some(pi)));
            liq_j["poured"] = json!({"into": pi, "count": got, "share": r3(got as f64 / l.n as f64), "goal_share": goal.pour_min});
            poured = Some((pi, got, spilled));
            if (spilled > 0 || (got as f64) < goal.pour_min * l.n as f64) && !early {
                fails.push(Fail { t: t_end, seg: last_seg, why: format!("poured {got} of {} particles into o{pi} ({:.0} %, goal {:.0} %), {spilled} spilled", l.n, 100.0 * got as f64 / l.n as f64, goal.pour_min * 100.0), fix: None });
            }
        }
    }
    let others: Vec<Value> = (0..n_obj).filter(|&i| Some(i) != tg && other_max[i] > 0.001).map(|i| json!({"id": i, "name": info.names[i], "max_mm": r1(other_max[i] * 1000.0)})).collect();
    fails.sort_by(|a, b| a.t.total_cmp(&b.t));
    events.sort_by(|a, b| a.0.total_cmp(&b.0));
    let wall_ms = wall.elapsed().as_secs_f64() * 1000.0;
    let ok = fails.is_empty();
    let lbl = |s: usize| p.segs.get(s).map(|x| x.label.as_str()).unwrap_or("-");
    let verdict = match fails.first() {
        None => {
            let mut v = format!("OK sim={t_end:.2}s wall={wall_ms:.0}ms");
            if let (Some(ti), Some(g)) = (tg, ever_held) {
                let _ = ti;
                v += &format!(" held@{g:.2}s lift={:.0}mm", max_lift * 1000.0);
                if let Some(e) = tj.get("place_err_mm") {
                    v += &format!(" placed {e}mm from goal");
                }
                if tj.get("upright") == Some(&json!(true)) {
                    v += " upright";
                }
            }
            if let Some((pi, got, sp)) = poured {
                v += &format!(" poured {got}/{} into o{pi} spilled {sp}", info.liq.as_ref().map_or(0, |l| l.n));
            }
            v
        }
        Some(f) => format!("FAIL t={:.2}s kf={}: {}  (sim={t_end:.2}s wall={wall_ms:.0}ms)", f.t, lbl(f.seg), f.why),
    };
    // 속도 한계로 늘린 시간도 판정 줄에(키 시각이 보낸 것과 다르다)
    let verdict = match p.speed.get("retimed").and_then(|r| r["added_s"].as_f64()) {
        Some(s) => format!("{verdict} [slowed to the speed limits: +{s:.2}s]"),
        None => verdict,
    };
    let mut rep = json!({"verdict": verdict, "ok": ok, "parked": park, "sim_s": r2(t_end), "wall_ms": r1(wall_ms), "physics_ms": r1(phys_s * 1000.0), "realtime_x": r1(t_end / (wall_ms / 1000.0).max(1e-9))});
    if !liq_j.is_null() {
        rep["liquid"] = liq_j;
    }
    if let Some(f) = fails.first() {
        rep["first_failure"] = json!({"t": r2(f.t), "kf": lbl(f.seg), "why": f.why, "fix_mm": f.fix.map(mm3)});
    }
    if o.level >= 2 {
        if fails.len() > 1 {
            rep["failures"] = json!(fails.iter().take(6).map(|f| format!("t={:.2}s kf={}: {}", f.t, lbl(f.seg), f.why)).collect::<Vec<_>>());
        }
        let cap = 30;
        rep["events"] = json!(events
            .iter()
            .take(cap)
            .map(|(t, s, e)| {
                let mut e = e.clone();
                let m = e.as_object_mut().unwrap();
                let mut o = serde_json::Map::new();
                o.insert("t".into(), json!(r2(*t)));
                o.insert("kf".into(), json!(lbl(*s)));
                o.append(m);
                Value::Object(o)
            })
            .collect::<Vec<_>>());
        if events.len() > cap {
            rep["events_more"] = json!(events.len() - cap);
        }
        if let Some(s) = stopped {
            rep["stopped"] = s;
        }
    }
    if o.level >= 3 {
        rep["keys"] = json!(rows);
        if p.speed["over_limit"].as_array().is_some_and(|v| !v.is_empty()) || p.speed.get("retimed").is_some() {
            rep["speed"] = p.speed.clone();
        }
    }
    if o.level >= 4 {
        if !tj.is_null() {
            rep["target"] = tj;
        }
        rep["others_moved"] = json!(others);
    }
    if o.level >= 5 {
        if let Some(f) = fails.iter().find(|f| f.fix.is_some()) {
            if let Some(s) = p.segs.get(f.seg) {
                rep["hint"] = hint(robot, &s.q, f.fix.unwrap(), &s.label);
            }
        }
    }
    if o.level >= 6 && !trace.is_empty() {
        rep["trace"] = json!({"columns": ["t", "q_deg", "qd_deg_s", "ctrl_deg", "torque_nm", "fixed_pad_n", "moving_pad_n", "target_mm"], "rows": trace});
    }
    let row = json!({"verdict": rep["verdict"], "ok": ok, "grasped_at": ever_held.map(r2), "max_lift_mm": r1(max_lift * 1000.0),
        "place_err_mm": rep.get("target").and_then(|t| t.get("place_err_mm")).cloned(), "others_max_mm": r1(other_max.iter().copied().fold(0.0, f64::max) * 1000.0), "wall_ms": r1(wall_ms)});
    let mut row = row;
    if let Some((_, got, sp)) = poured {
        row["poured"] = json!(got);
        row["spilled"] = json!(sp);
    }
    Out { report: rep, end: rig.snap(target), done, ok, row, wake }
}

/// 접촉 사건 한 줄: 두 geom, 종류, 끝, 가장 센 법선 힘 · 파고듦, 팔 – 물체면 가장 센 곳의 물체 부위
fn contact_ev(rig: &Rig, key: (usize, usize), e: &(f64, usize, f64, f64, &'static str, usize, V3), to: Value) -> Value {
    let info = rig.info;
    let mut j = json!({"ev": "contact", "a": info.pname[key.0], "b": info.pname[key.1], "kind": e.4, "to": to, "max_n": r2(e.2), "depth_mm": r1(e.3 * 1000.0)});
    if e.4 == "arm-object" {
        if let Some(i) = info.obj(key.0).or(info.obj(key.1)) {
            j["part"] = json!(rig.part_of(i, e.6));
        }
    }
    j
}

/// 키프레임 표 한 줄(구간 끝에서): 명령 · 닿은 관절, 닿은 시각, 집게 끝 자세와 대상 물체 틀에서의 자리, 턱 틈 여유, 구간 최소 틈.
/// 집게를 닫는 구간인데 두 턱이 대상에 없으면 실패(빈손 닫힘)를 넣는다
#[allow(clippy::too_many_arguments)]
fn key_row(rig: &Rig, robot: &Robot, p: &Prog, si: usize, qm: &[f64; 6], tg: Option<usize>, goal: &Goal, holding: bool, reach: Option<f64>, blocked: &Option<String>, sat: &[bool; 6], cd: f64, co: (f64, usize), fails: &mut Vec<Fail>, t: f64) -> Value {
    let info = rig.info;
    let s = &p.segs[si];
    let tcp = robot.tcp(qm);
    let ax = kin::col(&tcp.r, 0);
    let err = (0..5).map(|j| (qm[j] - s.q[j]).abs()).fold(0.0, f64::max);
    let reached = match reach {
        Some(r) => json!(r2(r)),
        None => {
            let why = if let Some(b) = blocked {
                format!("not reached (blocked: {b})")
            } else if let Some(j) = (0..5).find(|&j| sat[j]) {
                format!("not reached (saturated {})", SHORT[j])
            } else {
                "not reached (still moving)".into()
            };
            json!(why)
        }
    };
    let cax = rig.close_axis(robot, qm);
    let mut row = json!({"kf": s.label, "t": r2(s.t1), "cmd": degs(&s.q), "got": degs(qm), "err_deg": d1(err), "grip_err_deg": d1(qm[5] - s.q[5]),
        "reach_s": reached, "tip_mm": mm3(tcp.p), "tilt_deg": r1((-ax[2]).clamp(-1.0, 1.0).acos().to_degrees()), "close_dir": cax.map(r3),
        "clear_desk_mm": r1(cd * 1000.0)});
    if co.0.is_finite() {
        row["clear_obj"] = json!([format!("o{}:{}", co.1, info.names[co.1]), r1(co.0 * 1000.0)]);
    }
    // 정한 쥘 자리와 지금 집게 기준점 · 닫는 축의 차이
    if let Some(d) = goal.grasp.as_ref().filter(|_| !holding) {
        let a = d.approach.unwrap_or(ax);
        let lat = kin::unit(kin::cross(a, d.u));
        let e = kin::sub(tcp.p, d.tip);
        let roll = kin::dot(cax, d.u).clamp(-1.0, 1.0).acos().to_degrees();
        row["tip_vs_grasp"] = json!({"grasp": d.id, "along_close_mm": r1(kin::dot(e, d.u) * 1000.0), "lateral_mm": r1(kin::dot(e, lat) * 1000.0),
            "along_approach_mm": r1(kin::dot(e, a) * 1000.0), "dist_mm": r1(kin::norm(e) * 1000.0), "close_dir_err_deg": r1(roll),
            "approach_err_deg": r1(kin::dot(ax, a).clamp(-1.0, 1.0).acos().to_degrees())});
    }
    let pads = rig.pad_parts();
    if pads.iter().any(|x| x.is_some()) {
        row["pads_on"] = json!({"fixed": pads[0], "moving": pads[1]});
    }
    if let Some(ti) = tg {
        let sh = &info.shape[ti];
        let (o, l, w, z, hh) = rig.obj_frame(ti);
        let d = kin::sub(tcp.p, o);
        let (dl, dw, dz) = (kin::dot(d, l), kin::dot(d, w), kin::dot(d, z));
        let gap = rig.pad_gap();
        let g = &info.geo[ti];
        let tip_o = rig.to_obj(ti, tcp.p);
        let bc = rig.to_world(ti, [g.ms.c[0], g.ms.c[1], tip_o[2]]);
        let db = kin::sub(tcp.p, bc);
        row["tip_in_target"] = json!({"along_long_mm": r1(dl * 1000.0), "along_short_mm": r1(dw * 1000.0), "above_top_mm": r1((dz - hh) * 1000.0), "above_center_mm": r1(dz * 1000.0),
            "from_body_center_xy_mm": [r1(db[0] * 1000.0), r1(db[1] * 1000.0)]});
        row["jaw_gap_mm"] = json!(r1(gap * 1000.0));
        row["pads_mm"] = json!([mm3(rig.geom(info.pads[0]).0), mm3(rig.geom(info.pads[1]).0)]);
        // 두 턱 사이 재료 폭(물리 모양, 기준점 높이): 두 패드 가운데를 지나 닫는 축으로 그 가운데에 가장 가까운 덩어리 하나. 틈 − 폭
        let uo = kin::mtv(&rig.obj_tf(ti).0, cax);
        let un = uo[0].hypot(uo[1]).max(1e-9);
        let u2 = [uo[0] / un, uo[1] / un];
        let mid = rig.to_obj(ti, kin::add(tcp.p, kin::scale(cax, gap / 2.0)));
        let zc = tip_o[2].clamp(g.ps.lo[2], g.ps.hi[2]);
        let wz = g.ps.run_at(zc, [mid[0], mid[1]], u2).map_or(sh.wid, |e| e.1 - e.0);
        row["width_between_jaws_mm"] = json!(r1(wz * 1000.0));
        row["gap_minus_width_mm"] = json!(r1((gap - wz) * 1000.0));
        // 빈손 닫힘: 이 구간에서 집게를 10° 넘게, 20° 아래까지 닫았는데 두 턱이 대상에 없음
        // (벌린 채 벌림만 줄이는 것은 닫기가 아님: 실물 집기는 위에서 89° → 69° 로 줄인 뒤 내려간다)
        let prev_g = if si == 0 { None } else { Some(p.segs[si - 1].q[5]) };
        if s.q[5] < 20f64.to_radians() && prev_g.is_some_and(|g| g - s.q[5] > 10f64.to_radians()) {
            let mut on = [false; 2];
            for c in rig.contacts() {
                for k in 0..2 {
                    if (c.a == info.pads[k] && info.obj(c.b) == Some(ti)) || (c.b == info.pads[k] && info.obj(c.a) == Some(ti)) {
                        on[k] = true;
                    }
                }
            }
            if !(on[0] && on[1]) {
                // 고칠 곳: 정한 쥘 자리가 있으면 그 집게 기준점, 없으면 지금 닫는 축으로 몸통 가운데를 가로지르는 쥠
                // (기준점 = 고정 패드 안쪽 면이므로 몸통 가운데가 아니라 고정 쪽 겉면에서 여유만큼 바깥)
                let fix = match &goal.grasp {
                    Some(d) => kin::sub(d.tip, tcp.p),
                    None => {
                        let ps = &g.ps;
                        let hgt = ps.hi[2] - ps.lo[2];
                        let zt = (ps.hi[2] - (0.025f64).min(0.6 * hgt)).max(ps.lo[2] + info.jaw.jaw.below + 0.003);
                        let (s0, s1) = ps.extent_through(zt, g.ms.c, u2).unwrap_or((-sh.wid / 2.0, sh.wid / 2.0));
                        let cl = geom::margin_for(s1 - s0, info.jaw.jaw.max_open).unwrap_or(geom::GRIP_MARGIN / 4.0);
                        let want = [g.ms.c[0] + u2[0] * (s0 - cl), g.ms.c[1] + u2[1] * (s0 - cl), zt];
                        kin::sub(rig.to_world(ti, want), tcp.p)
                    }
                };
                let what = if !on[0] && !on[1] { "jaws closed on air" } else if on[0] { "only the fixed jaw touches the target" } else { "only the moving jaw touches the target" };
                let mut parts = vec![];
                if dz - hh > 0.0 {
                    parts.push((dz - hh, format!("tip {:.0} mm above the object top", (dz - hh) * 1000.0)));
                }
                if wz > info.jaw.jaw.max_open {
                    parts.push((1.0, format!("the target is {:.0} mm wide along the closing axis here, the jaws open {:.0} mm at most", wz * 1000.0, info.jaw.jaw.max_open * 1000.0)));
                }
                if let Some(d) = &goal.grasp {
                    let e = kin::sub(tcp.p, d.tip);
                    parts.push((kin::norm(e), format!("tip {:.0} mm from grasp {} (along close {:+.0}, approach {:+.0} mm)", kin::norm(e) * 1000.0, d.id, kin::dot(e, d.u) * 1000.0, kin::dot(e, d.approach.unwrap_or(ax)) * 1000.0)));
                }
                parts.sort_by(|a, b| b.0.total_cmp(&a.0));
                let detail = parts.first().map(|x| x.1.clone()).unwrap_or_else(|| format!("jaw gap {:.0} mm vs width {:.0} mm", gap * 1000.0, wz * 1000.0));
                let on_txt = match &pads {
                    [Some(f), Some(m)] => format!(" (fixed pad on {f}, moving pad on {m})"),
                    [Some(f), None] => format!(" (fixed pad on {f})"),
                    [None, Some(m)] => format!(" (moving pad on {m})"),
                    _ => String::new(),
                };
                fails.push(Fail { t, seg: si, why: format!("{what}{on_txt}, {detail}"), fix: Some(fix) });
            }
        }
    }
    row
}

/// 고침 힌트: 키프레임 관절값 q 에서 집게 끝을 c(세계 m)만큼 옮길 관절 변화. 최소 제곱(5 관절) · 기울기 유지 · 관절 하나만
fn hint(robot: &Robot, q: &[f64; 6], c: V3, label: &str) -> Value {
    let tip = |q: &[f64; 6]| robot.tcp(q).p;
    let ax = |q: &[f64; 6]| kin::col(&robot.tcp(q).r, 0)[2];
    let (p0, a0) = (tip(q), ax(q));
    let mut jp = [[0.0; 5]; 3];
    let mut ja = [0.0; 5];
    for j in 0..5 {
        let mut q2 = *q;
        q2[j] += 1e-5;
        let (p1, a1) = (tip(&q2), ax(&q2));
        for i in 0..3 {
            jp[i][j] = (p1[i] - p0[i]) / 1e-5;
        }
        ja[j] = (a1 - a0) / 1e-5;
    }
    // 최소 노름 풀이: dq = Jᵀ (J Jᵀ + λI)⁻¹ c
    let solve = |rows: &[[f64; 5]], rhs: &[f64]| -> [f64; 5] {
        let n = rows.len();
        let mut a = vec![vec![0.0; n + 1]; n];
        for i in 0..n {
            for k in 0..n {
                a[i][k] = (0..5).map(|j| rows[i][j] * rows[k][j]).sum::<f64>() + if i == k { 1e-6 } else { 0.0 };
            }
            a[i][n] = rhs[i];
        }
        for i in 0..n {
            let piv = (i..n).max_by(|x, y| a[*x][i].abs().total_cmp(&a[*y][i].abs())).unwrap();
            a.swap(i, piv);
            for r in 0..n {
                if r != i {
                    let f = a[r][i] / a[i][i];
                    for cidx in i..=n {
                        a[r][cidx] -= f * a[i][cidx];
                    }
                }
            }
        }
        let y: Vec<f64> = (0..n).map(|i| a[i][n] / a[i][i]).collect();
        std::array::from_fn(|j| (0..n).map(|i| rows[i][j] * y[i]).sum())
    };
    let fmt = |dq: &[f64; 5]| -> String {
        let mut v: Vec<(usize, f64)> = (0..5).map(|j| (j, dq[j].to_degrees())).filter(|x| x.1.abs() >= 0.1).collect();
        v.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
        v.iter().map(|(j, d)| format!("{} {:+.1}°", SHORT[*j], d)).collect::<Vec<_>>().join(", ")
    };
    // 범위 끝을 넘게 하는 관절은 빼고 다시 푼다(남은 관절로)
    let lim = robot.limits;
    let solve_in = |rows: &[[f64; 5]], rhs: &[f64]| -> [f64; 5] {
        let mut use_j = [true; 5];
        let mut dq = [0.0; 5];
        for _ in 0..5 {
            let masked: Vec<[f64; 5]> = rows.iter().map(|r| std::array::from_fn(|j| if use_j[j] { r[j] } else { 0.0 })).collect();
            dq = solve(&masked, rhs);
            let bad: Vec<usize> = (0..5).filter(|&j| use_j[j] && (q[j] + dq[j] < lim[j].0 - 1e-6 || q[j] + dq[j] > lim[j].1 + 1e-6)).collect();
            if bad.is_empty() {
                break;
            }
            bad.iter().for_each(|&j| use_j[j] = false);
        }
        dq
    };
    let ls = solve_in(&jp, &c);
    let keep = solve_in(&[jp[0], jp[1], jp[2], ja.map(|x| x * 0.3)], &[c[0], c[1], c[2], 0.0]);
    let cn = kin::norm(c);
    let mut alone = vec![];
    for j in 0..5 {
        let col = [jp[0][j], jp[1][j], jp[2][j]];
        let n2 = kin::dot(col, col);
        if n2 < 1e-9 {
            continue;
        }
        let s = kin::dot(col, c) / n2;
        let res = kin::norm(kin::sub(c, kin::scale(col, s)));
        let to = q[j] + s;
        if res < 0.5 * cn && to >= lim[j].0 - 1e-6 && to <= lim[j].1 + 1e-6 {
            alone.push((res, format!("{} {:+.1}° alone (misses by {:.0} mm)", SHORT[j], s.to_degrees(), res * 1000.0)));
        }
    }
    alone.sort_by(|a, b| a.0.total_cmp(&b.0));
    json!({"at_kf": label, "move_tip_mm": mm3(c), "least_squares": fmt(&ls), "keep_tilt": fmt(&keep), "single_joint": alone.into_iter().take(2).map(|x| x.1).collect::<Vec<_>>(),
        "jacobian_mm_per_deg": (0..5).map(|j| format!("{}: [{:.1} {:.1} {:.1}]", SHORT[j], jp[0][j] * 1000.0 * 0.017453, jp[1][j] * 1000.0 * 0.017453, jp[2][j] * 1000.0 * 0.017453)).collect::<Vec<_>>()})
}

// ------------------------------------------------------------------ 그리기 · 생중계

/// 밖 카메라 자세(MuJoCo 틀: x 오른쪽, y 위, z 뒤): eye 에서 at 을 보고 위쪽은 세계 z
fn look_at(eye: V3, at: V3) -> Pose {
    let f = kin::unit(kin::sub(at, eye));
    let x = kin::unit(kin::cross(f, [0.0, 0.0, 1.0]));
    let y = kin::cross(x, f);
    let z = kin::scale(f, -1.0);
    Pose { p: eye, r: [[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]] }
}

fn jet(t: f64) -> [u8; 3] {
    let c = |x: f64| ((1.5 - x.abs()).clamp(0.0, 1.0) * 255.0) as u8;
    [c(4.0 * t - 3.0), c(4.0 * t - 2.0), c(4.0 * t - 1.0)]
}

/// 그리기 쪽 묶음(렌더러는 처음 쓸 때 만든다)
struct View<'m> {
    robot: Robot,
    robot_xml: PathBuf,
    scene: &'m sim::Scene,
    rd: Option<sim::Renderer>,
    grip_mask: Option<grip::Grip>,
    stream: Option<Writer>,
    stream_speed: f64,
    stream_t0: Option<(Instant, f64)>,
    seq: u64,
    out: PathBuf,
    /// 뷰어 기억 폴더의 liquid.json(--view 일 때): 생중계 장면마다 물 알갱이 위치를 쓴다, 뷰어가 읽어 그린다
    liquid_file: Option<PathBuf>,
}

/// 물 알갱이 위치를 뷰어용 JSON 으로(임시 파일에 쓰고 바꿔 넣어 반쯤 쓴 파일을 읽지 않게): {t, r_mm, p: [x, y, z mm …]}
fn write_liquid(path: &Path, t: f64, r: f64, st: &[f64]) {
    let p: Vec<i64> = st.chunks(6).flat_map(|c| [c[0], c[1], c[2]]).map(|x| (x * 10000.0).round() as i64).collect();
    let j = json!({"t": r2(t), "r_mm": r1(r * 1000.0), "scale": 0.1, "p": p});
    if let Some(d) = path.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    let tmp = path.with_extension("json.tmp");
    if std::fs::write(&tmp, j.to_string()).is_ok() {
        let _ = std::fs::rename(&tmp, path);
    }
}

/// 보기 선택: 카메라("wrist" · "over"), 밖 카메라 자리, 깊이 붙이기
#[derive(Clone)]
struct Cam {
    name: String,
    eye: V3,
    at: V3,
    fov: f64,
    depth: bool,
}

fn cam_of(a: &Value, default: &str, depth: bool) -> Vec<Cam> {
    let v3 = |k: &str, d: V3| -> V3 { a.get(k).and_then(|x| serde_json::from_value::<[f64; 3]>(x.clone()).ok()).unwrap_or(d) };
    let c = a.get("cam").and_then(Value::as_str).unwrap_or(default);
    let names: Vec<&str> = if c == "both" { vec!["wrist", "over"] } else { vec![c] };
    names
        .into_iter()
        .map(|n| Cam {
            name: n.to_string(),
            eye: v3("eye_mm", OVER_EYE).map(|x| x / 1000.0),
            at: v3("at_mm", OVER_AT).map(|x| x / 1000.0),
            fov: a.get("fov_deg").and_then(Value::as_f64).unwrap_or(OVER_FOV),
            depth: a.get("depth").and_then(Value::as_bool).unwrap_or(depth),
        })
        .collect()
}

impl<'m> View<'m> {
    fn render(&mut self, rig: &Rig, c: &Cam) -> Result<(sim::Shot, Pose, kin::Intr), String> {
        if c.name != "wrist" && c.name != "over" {
            return Err(format!("cam {}: wrist · over · both", c.name));
        }
        let q = rig.q();
        let objs = rig.deltas();
        let (pose, intr) = if c.name == "wrist" { (self.robot.camera(&q), self.robot.intrinsics(640, 480)) } else { (look_at(c.eye, c.at), kin::Intr::new(640, 480, c.fov)) };
        if self.rd.is_none() {
            let mut rd = sim::Renderer::new(&self.robot_xml, 640, 480)?;
            rd.prepare(&self.robot, self.scene);
            self.rd = Some(rd);
        }
        let rd = self.rd.as_mut().unwrap();
        rd.submit_from(&self.robot, self.scene, &q, &objs, &pose, &intr);
        Ok((rd.finish(), pose, intr))
    }

    /// 사진 한 장(RGB | 깊이 색) 저장, 보이는 물체 화소 자리
    fn shoot(&mut self, rig: &Rig, cams: &[Cam], name: &str) -> Result<Vec<Value>, String> {
        std::fs::create_dir_all(&self.out).map_err(|e| e.to_string())?;
        let mut out = vec![];
        for c in cams {
            let (shot, pose, intr) = self.render(rig, c)?;
            let w = if c.depth { 1280 } else { 640 };
            let mut img = vec![0u8; w * 480 * 3];
            for y in 0..480 {
                img[y * w * 3..y * w * 3 + 640 * 3].copy_from_slice(&shot.rgb[y * 640 * 3..(y + 1) * 640 * 3]);
                if c.depth {
                    for x in 0..640 {
                        let d = shot.depth_mm[y * 640 + x];
                        let col = if d == 0 { [0, 0, 0] } else { jet(1.0 - ((d as f64 - 100.0) / 1100.0).clamp(0.0, 1.0)) };
                        img[(y * w + 640 + x) * 3..(y * w + 641 + x) * 3].copy_from_slice(&col);
                    }
                }
            }
            let path = self.out.join(format!("{name}_{}.png", c.name));
            image::save_buffer(&path, &img, w as u32, 480, image::ExtendedColorType::Rgb8).map_err(|e| e.to_string())?;
            let mut vis = vec![];
            for i in 0..rig.info.obj_body.len() {
                let p = rig.obj_pose(i).0;
                if let Some((u, v, z)) = intr.project(&pose, p) {
                    if (0.0..640.0).contains(&u) && (0.0..480.0).contains(&v) {
                        vis.push(json!({"id": i, "px": [u.round(), v.round()], "dist_mm": r1(z * 1000.0), "depth_at_px_mm": shot.depth_mm[v as usize * 640 + u as usize]}));
                    }
                }
            }
            let mut sorted: Vec<u16> = shot.depth_mm.iter().copied().filter(|&d| d > 0).collect();
            sorted.sort_unstable();
            out.push(json!({"cam": c.name, "png": path, "layout": if c.depth { "rgb | depth (red near, blue far, 0.1-1.2 m)" } else { "rgb" },
                "depth_mm": {"center": shot.depth_mm[240 * 640 + 320], "min": sorted.first(), "median": sorted.get(sorted.len() / 2)}, "objects_in_view": vis}));
        }
        Ok(out)
    }

    /// 시뮬 시각대로(배속 stream_speed) 보내 사람이 제 속도로 본다
    fn pace(&mut self, t: f64) {
        if self.stream_speed > 0.0 {
            let (w0, t0) = *self.stream_t0.get_or_insert((Instant::now(), t));
            let due = (t - t0) / self.stream_speed;
            let now = w0.elapsed().as_secs_f64();
            if due > now {
                std::thread::sleep(std::time::Duration::from_secs_f64((due - now).min(1.0)));
            } else if now - due > 0.5 || t < t0 {
                self.stream_t0 = Some((Instant::now(), t));
            }
        }
    }

    /// 관절 블록(명령마다, 50 Hz): 뷰어 팔이 물리 궤적을 장면 사이에도 따라감
    fn push_arm(&mut self, rig: &Rig, t: f64) {
        if self.stream.is_none() {
            return;
        }
        self.pace(t);
        if !self.stream.as_ref().unwrap().push(OutFrame::arm(t, crate::stream_joints(&self.robot, &rig.q()))) {
            self.stream = None;
        }
    }

    fn push_stream(&mut self, rig: &Rig, t: f64, held_id: Option<usize>) {
        if self.stream.is_none() {
            return;
        }
        let q = rig.q();
        let wrist = Cam { name: "wrist".into(), eye: OVER_EYE, at: OVER_AT, fov: OVER_FOV, depth: true };
        let Ok((shot, cam, intr)) = self.render(rig, &wrist) else { return };
        let d = rig.deltas();
        let hd = held_id.map(|i| held::Held::sim(i, &cam, self.scene.objs[i].center, self.scene.objs[i].extent, d[i].as_ref()));
        let mut depth = shot.depth_mm;
        if let Some(g) = &self.grip_mask {
            g.clear(&self.robot, &q, &intr, &mut depth);
        }
        if let Some(h) = &hd {
            h.clear(&intr, &mut depth);
        }
        self.seq += 1;
        let f = OutFrame {
            seq: self.seq,
            t,
            pose: crate::opencv_pose(&cam),
            fx: intr.f,
            fy: intr.fy,
            cx: intr.cx - 0.5,
            cy: intr.cy - 0.5,
            width: 640,
            height: 480,
            color: shot.rgb,
            color_is_rgb: true,
            flags: slam::stream::GRAVITY,
            joints: crate::stream_joints(&self.robot, &q),
            grasp: hd.map(|h| h.grasp),
            depth_per_m: 1000.0,
            depth: depth.into(),
            self_mask: self.grip_mask.as_ref().map(|g| g.bits(&self.robot, &q, &intr)).unwrap_or_default(),
            ..Default::default()
        };
        if let (Some(lf), Some(l)) = (&self.liquid_file, &rig.info.liq) {
            write_liquid(lf, t, l.r, &rig.liq);
        }
        if !self.stream.as_ref().unwrap().push(f) {
            eprintln!("drive: 스트림 받는 쪽이 닫힘, 생중계 끔");
            self.stream = None;
        }
    }
}

/// 두 패드가 같은 물체에 닿고 그 물체가 책상에서 떨어져 있으면 그 물체(스트림 머리의 쥔 물체)
fn held_now(rig: &Rig) -> Option<usize> {
    let info = rig.info;
    let mut pad = [None, None];
    let mut desk = vec![false; info.obj_body.len()];
    for c in rig.contacts() {
        for k in 0..2 {
            if c.a == info.pads[k] {
                pad[k] = info.obj(c.b).or(pad[k]);
            }
            if c.b == info.pads[k] {
                pad[k] = info.obj(c.a).or(pad[k]);
            }
        }
        if info.kind(c.a, c.b) == "object-desk" {
            if let Some(i) = info.obj(c.a).or(info.obj(c.b)) {
                desk[i] = true;
            }
        }
    }
    pad[0].filter(|&i| pad[1] == Some(i) && !desk[i])
}

/// 두 패드 사이에 든 물체와 그 폭(m): 고정 패드 가운데 → 움직이는 패드 가운데 반직선이 물리 모양에 들어가고 나오는 곳. 가장 가까운 것
fn pads_span(rig: &Rig) -> Option<(usize, f64)> {
    let info = rig.info;
    let (pf, pm) = (rig.geom(info.pads[0]).0, rig.geom(info.pads[1]).0);
    let len = kin::norm(kin::sub(pm, pf));
    if len < 1e-6 {
        return None;
    }
    let d = kin::scale(kin::sub(pm, pf), 1.0 / len);
    let mut best: Option<(usize, f64, f64)> = None;
    for i in 0..info.obj_body.len() {
        let (r, t) = rig.obj_tf(i);
        let g = &info.geo[i];
        let into = g.phys.ray(kin::mtv(&r, kin::sub(pf, t)), kin::mtv(&r, d)).map(|x| x.0);
        let back = g.phys.ray(kin::mtv(&r, kin::sub(pm, t)), kin::mtv(&r, kin::scale(d, -1.0))).map(|x| x.0);
        if let (Some(a), Some(b)) = (into, back) {
            if a < len && b < len && a + b < len && best.is_none_or(|x| a < x.2) {
                best = Some((i, len - a - b, a));
            }
        }
    }
    best.map(|x| (x.0, x.1))
}

fn between_pads(rig: &Rig) -> Option<usize> {
    pads_span(rig).map(|x| x.0)
}

/// PNG 여러 장을 cols 칸 격자로(각 장 scale 배). 크기는 첫 장 기준
fn make_sheet(files: &[PathBuf], cols: usize, scale: f64, out: &Path) -> Result<(u32, u32), String> {
    let imgs: Vec<image::RgbImage> = files.iter().map(|p| image::open(p).map(|i| i.to_rgb8()).map_err(|e| format!("{}: {e}", p.display()))).collect::<Result<_, _>>()?;
    let first = imgs.first().ok_or("sheet: no images")?;
    let (w, h) = (((first.width() as f64) * scale) as u32, ((first.height() as f64) * scale) as u32);
    let cols = cols.clamp(1, imgs.len()) as u32;
    let rows = (imgs.len() as u32).div_ceil(cols);
    let mut sheet = image::RgbImage::from_pixel(cols * w + (cols - 1) * 4, rows * h + (rows - 1) * 4, image::Rgb([255, 255, 255]));
    for (i, im) in imgs.iter().enumerate() {
        let s = image::imageops::resize(im, w, h, image::imageops::FilterType::Triangle);
        let (c, r) = (i as u32 % cols, i as u32 / cols);
        image::imageops::overlay(&mut sheet, &s, (c * (w + 4)) as i64, (r * (h + 4)) as i64);
    }
    if let Some(d) = out.parent() {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    sheet.save(out).map_err(|e| e.to_string())?;
    Ok((sheet.width(), sheet.height()))
}

// ------------------------------------------------------------------ 세션

/// 다시 돌릴 수 있게 남긴 실행: 시작 상태와 프로그램(같은 시작 → 같은 결과)
#[derive(Clone)]
struct Rec {
    start: Snap,
    start_t: f64,
    prog: Prog,
    goal: Goal,
    park: Vec<usize>,
    /// 판정이 됨(OK)인가: 내보내기는 됨인 실행만
    ok: bool,
}

struct Sess<'m> {
    robot: Robot,
    model: &'m phys::Model,
    info: &'m Info,
    scene: &'m sim::Scene,
    rig: Rig<'m>,
    view: View<'m>,
    /// 지금 상태(세션 시각 t)
    cur: Snap,
    t: f64,
    rest: Vec<(V3, M3)>,
    reset_snap: Snap,
    /// reset 뒤 세션이 실제로 낸 50 Hz 명령(첫 칸 = 시작 목표)
    log: Vec<[f64; 6]>,
    undo: Vec<(Snap, f64, usize)>,
    marks: BTreeMap<String, (Snap, f64, usize)>,
    last: Option<Rec>,
    deg: bool,
    vmax: [f64; 6],
    amax: [f64; 6],
    n_look: usize,
    n_film: usize,
    phys_sim: f64,
    phys_wall: f64,
    /// `--memory` 기억 폴더의 물체(실물 팔이 가질 모양)
    mem: Vec<MemObj>,
    mem_dir: Option<PathBuf>,
    /// 기억의 바닥 높이 · 읽은 view.json 의 고친 시각(바뀌면 명령 앞에서 다시 읽음)
    mem_floor: f64,
    mem_stamp: Option<std::time::SystemTime>,
    /// 마지막 `grasps` 의 후보(`goal.grasp: "g3"`)
    grasps: Vec<Decl>,
}

/// shape · grasps 의 대상
enum Tg {
    Scene(usize),
    Mem(usize),
}

/// 기억 물체 하나: 이름, 물체 메쉬 모양(세계 m), 가장 가까운 장면 물체
struct MemObj {
    id: String,
    name: String,
    shape: Shape,
    geo: Geo,
    matched: Option<usize>,
}

/// 기억 폴더 view.json 의 고친 시각
fn view_stamp(dir: &Path) -> Option<std::time::SystemTime> {
    std::fs::metadata(dir.join("view.json")).and_then(|m| m.modified()).ok()
}

impl Sess<'_> {
    /// `--memory` 의 view.json 이 바뀌었으면 기억 물체를 다시 읽는다(명령마다 앞에서: 나중에 지도에 들어온 물체도 찾음)
    fn refresh_mem(&mut self) {
        let Some(d) = self.mem_dir.clone() else { return };
        let st = view_stamp(&d);
        if st.is_none() || st == self.mem_stamp {
            return;
        }
        match load_memory(&d, self.mem_floor, &self.rest) {
            Ok(m) => {
                eprintln!("drive: memory {} changed, reloaded: {} objects (was {})", d.display(), m.len(), self.mem.len());
                self.mem = m;
                self.mem_stamp = st;
            }
            Err(e) => eprintln!("drive: memory {} changed but could not be read ({e}); keeping the last one", d.display()),
        }
    }
}

/// 기억 폴더의 물체 메쉬(view.json 의 objects, 사라진 것 빼고). floor_z = 기억의 바닥 높이(책상 윗면)
fn load_memory(dir: &Path, floor_z: f64, rest: &[(V3, M3)]) -> Result<Vec<MemObj>, String> {
    let vp = dir.join("view.json");
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&vp).map_err(|e| format!("{}: {e}", vp.display()))?).map_err(|e| e.to_string())?;
    let objs = v["objects"].as_array().ok_or("view.json: objects")?;
    let out: Vec<MemObj> = objs
        .par_iter()
        .filter(|o| !matches!(o["state"].as_str(), Some("gone" | "carried")))
        .filter_map(|o| {
            let path = o["mesh"]["path"].as_str()?;
            let tris = geom::read_ply_mesh(&std::fs::read(dir.join(path)).ok()?, floor_z).ok()?;
            if tris.len() < 20 {
                return None;
            }
            let geo = Geo::mesh(tris);
            let shape = Shape::new(&geo);
            let matched = rest.iter().enumerate().map(|(i, r)| (i, (r.0[0] - shape.c[0]).hypot(r.0[1] - shape.c[1]))).filter(|x| x.1 < 0.05).min_by(|a, b| a.1.total_cmp(&b.1)).map(|x| x.0);
            Some(MemObj { id: format!("O{}", o["id"].as_u64()?), name: o["name"].as_str().unwrap_or("").to_string(), shape, geo, matched })
        })
        .collect();
    Ok(out)
}

/// 쥘 자세 IK: 집게 기준점 p(세계 m), 닫는 축 u(고정 → 움직이는 턱). 접근 축은 u 에 수직이고 기울기는 풀이가 정한다(아래로 곧게를 약하게 당김).
/// 씨앗마다 손목 돌림을 먼저 u 에 맞춘 뒤 감쇠 최소제곱. (관절 5 개, 위치 오차 m) — 위치 3 mm · 닫는 축 10° · 접근 축이 u 와 6° 안으로 수직 · 아래쪽 접근만
fn ik_pinch(robot: &Robot, c_tcp: V3, p: V3, u: V3, seeds: &[[f64; 5]], tilt: Option<f64>) -> Option<([f64; 5], f64)> {
    // 기울기: 주면 그 기울기로 세게 당기고(5° 안만 받음), 없으면 아래로 곧게를 약하게
    let (cz, wz) = match tilt {
        Some(t) => (t.to_radians().cos(), 0.05),
        None => (1.0, 0.004),
    };
    let f = |q: &[f64; 5]| -> [f64; 6] {
        let t = robot.tcp(&[q[0], q[1], q[2], q[3], q[4], 0.0]);
        let ax = kin::col(&t.r, 0);
        let c = kin::mv(&t.r, c_tcp);
        let ep = kin::sub(p, t.p);
        [ep[0], ep[1], ep[2], 0.05 * kin::dot(ax, u), 0.05 * kin::dot(c, kin::cross(ax, u)), wz * (ax[2] + cz)]
    };
    let lim = robot.limits;
    let mut best: Option<([f64; 5], f64, f64)> = None;
    for s in seeds {
        let mut q = *s;
        // 손목 돌림: 닫는 축이 u 에 가장 맞는 값
        let (mut bd, mut br) = (-2.0, q[4]);
        let mut r = lim[4].0;
        while r <= lim[4].1 {
            let t = robot.tcp(&[q[0], q[1], q[2], q[3], r, 0.0]);
            let d = kin::dot(kin::mv(&t.r, c_tcp), u);
            if d > bd {
                (bd, br) = (d, r);
            }
            r += 0.05;
        }
        q[4] = br;
        for _ in 0..200 {
            let e = f(&q);
            if e.iter().take(5).map(|x| x * x).sum::<f64>() < 1e-10 {
                break;
            }
            let mut jac = [[0.0; 5]; 6];
            for k in 0..5 {
                let mut q2 = q;
                q2[k] += 1e-5;
                let e2 = f(&q2);
                for i in 0..6 {
                    jac[i][k] = (e2[i] - e[i]) / 1e-5;
                }
            }
            // 감쇠 최소제곱. 범위 끝에 닿아 더 밖으로 밀리는 관절은 기둥을 빼고 다시 푼다(나머지 관절이 대신 움직이게)
            let mut free = [true; 5];
            let mut dq = [0.0f64; 5];
            for _ in 0..3 {
                let mut a = [[0.0f64; 6]; 5];
                for r in 0..5 {
                    for c in 0..5 {
                        a[r][c] = if free[r] && free[c] { (0..6).map(|i| jac[i][r] * jac[i][c]).sum::<f64>() } else { 0.0 } + if r == c { 1e-6 } else { 0.0 };
                    }
                    a[r][5] = if free[r] { -(0..6).map(|i| jac[i][r] * e[i]).sum::<f64>() } else { 0.0 };
                }
                for i in 0..5 {
                    let piv = (i..5).max_by(|x, y| a[*x][i].abs().total_cmp(&a[*y][i].abs())).unwrap();
                    a.swap(i, piv);
                    for r in 0..5 {
                        if r != i {
                            let fct = a[r][i] / a[i][i];
                            for c in i..6 {
                                a[r][c] -= fct * a[i][c];
                            }
                        }
                    }
                }
                dq = std::array::from_fn(|i| a[i][5] / a[i][i]);
                let mut again = false;
                for k in 0..5 {
                    if free[k] && ((q[k] <= lim[k].0 + 1e-9 && dq[k] < 0.0) || (q[k] >= lim[k].1 - 1e-9 && dq[k] > 0.0)) {
                        free[k] = false;
                        again = true;
                    }
                }
                if !again {
                    break;
                }
            }
            let m = dq.iter().map(|x| x.abs()).fold(0.0, f64::max);
            if m > 0.2 {
                dq = dq.map(|x| x * 0.2 / m);
            }
            for k in 0..5 {
                q[k] = (q[k] + dq[k]).clamp(lim[k].0, lim[k].1);
            }
        }
        let t = robot.tcp(&[q[0], q[1], q[2], q[3], q[4], 0.0]);
        let ax = kin::col(&t.r, 0);
        let c = kin::mv(&t.r, c_tcp);
        let pe = kin::norm(kin::sub(p, t.p));
        let ok = pe < 0.003 && kin::dot(ax, u).abs() < 0.1 && kin::dot(c, u) > 10f64.to_radians().cos() && ax[2] < -0.1 && tilt.is_none_or(|t| ((-ax[2]).clamp(-1.0, 1.0).acos().to_degrees() - t).abs() < 5.0);
        // 고르기: 덜 기운 해, 같으면 씨앗에서 덜 도는 해
        let cost = ((-ax[2]).clamp(-1.0, 1.0).acos() - tilt.unwrap_or(0.0).to_radians()).abs() + 0.05 * (0..5).map(|k| (q[k] - seeds[0][k]).abs()).sum::<f64>();
        if ok && best.is_none_or(|b| cost < b.2) {
            best = Some((q, pe, cost));
        }
    }
    best.map(|b| (b.0, b.1))
}


/// 잡기 후보와 순위(grasps 의 몸통, 물리 세계 없이): 진짜 모양 sh(변환 r, t), 물리 모양 ph(있으면 그 모양 · 변환), 질량, 집게, 시작 관절(IK 씨앗).
/// 답: (점수 · 후보 JSON · IK 자세와 선언, 못 쓴 쥠 까닭, 쓴 질량, 무게 가운데)
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn score_grasps(sh: &Shape, ph: Option<(&Shape, (M3, V3))>, (r, t): (M3, V3), mass: Option<f64>, jm: &JawModel, robot: &Robot, cur5: [f64; 5], want_tilt: Option<f64>) -> (Vec<(f64, Value, Option<([f64; 6], Decl)>)>, Vec<(String, usize)>, f64, V3) {
        let jm = *jm;
        let jaw = jm.jaw;
        let w = |p: V3| kin::add(kin::mv(&r, p), t);
        let wv = |u: [f64; 2]| kin::mv(&r, [u[0], u[1], 0.0]);
        let (cands, why) = sh.candidates(&jaw);
        let mass_used = mass.unwrap_or(0.2);
        let com_w = match &ph {
            Some((ps, (pr, pt))) => kin::add(kin::mv(pr, ps.com), *pt),
            None => w(sh.com),
        };
        // 물리 모양(시뮬에서 턱이 닿는 면)에서 같은 쥠: 되면 그 쥠(물리 틀)과 세계 변환, 안 되면 까닭
        let phys_pinch = |p: &Pinch| -> Option<Result<(Pinch, (M3, V3)), String>> {
            let (ps, (pr, pt)) = ph.as_ref()?;
            let mo = kin::mtv(pr, kin::sub(w([p.m[0], p.m[1], p.z_tip]), *pt));
            let uo = kin::mtv(pr, wv(p.u));
            Some(ps.pinch(p.kind, mo[2], [mo[0], mo[1]], [uo[0], uo[1]], (p.a - 0.0005, p.b + 0.0005), &jaw).map(|q| (q, (*pr, *pt))))
        };
        let scored: Vec<(f64, Value, Option<([f64; 6], Decl)>)> = cands
            .par_iter()
            .map(|p0| {
                // 시뮬에서는 물리 모양의 쥠으로 기준점 · 벌림 · 닿는 점을 정한다(진짜 모양 값은 real_object 에)
                let phys = phys_pinch(p0);
                let phys_ok = !matches!(phys, Some(Err(_)));
                let (p, (pr, pt)) = match &phys {
                    Some(Ok((q, tf))) => (q.clone(), *tf),
                    _ => (p0.clone(), (r, t)),
                };
                let pw = |x: V3| kin::add(kin::mv(&pr, x), pt);
                let tip = pw(p.tip());
                let u = kin::mv(&pr, [p.u[0], p.u[1], 0.0]);
                let (fw, mw) = (pw(p.fixed_pt), pw(p.moving_pt));
                let width = p.width();
                // 닿는 점의 부위: 진짜 모양 틀로 옮겨 이름
                let part = |x: V3| sh.part(kin::mtv(&r, kin::sub(x, t)), ph.as_ref().map(|q| q.0));
                // 시뮬 충돌 모양이 메운 면(손잡이 구멍 · 오목한 곳)에 턱이 닿는 쥠은 실물에서 빈 곳을 쥔다: 버린다
                let filled = [fw, mw].iter().any(|&x| part(x).contains("filled in physics"));
                let phys_ok = phys_ok && !filled;
                let gopen = jm.open_for(width + 2.0 * p.clear).unwrap_or(GRIP_RANGE.1);
                // 닫는 명령은 끝까지: 실행기가 닿은 각에서 SQUEEZE 만큼 조인 뒤 HOLD_FRAC 힘으로 쥔다(기억 폭이 틀려도 닿는 데서 멈춤)
                let gclose = GRIP_RANGE.0;
                let force = HOLD_FRAC * jm.force(jm.angle_for(width));
                // 미끄러짐 추정: 무게 가운데가 두 닿는 점 가운데에서 떨어진 만큼의 무게 비틀림 ↔ 쥔 힘이 버티는 비틀림
                let midp = kin::scale(kin::add(fw, mw), 0.5);
                let wt = mass_used * 9.81;
                let tau = kin::cross(kin::sub(com_w, midp), [0.0, 0.0, -wt]);
                let tu = kin::dot(tau, u).abs();
                let tp = kin::norm(kin::sub(tau, kin::scale(u, kin::dot(tau, u))));
                let lat = p.patch_f[0].min(p.patch_m[0]);
                let vert = p.patch_f[1].min(p.patch_m[1]);
                let cap_u = 2.0 * force * (jm.mu_t + jm.mu * (lat + vert) / 6.0);
                let cap_p = force * (vert / 2.0 + jm.mu * width);
                let ratio = (tu / cap_u).max(tp / cap_p).max(wt / (2.0 * jm.mu * force));
                let risk = if ratio < 0.25 { "low" } else if ratio < 0.6 { "medium" } else { "high" };
                let mut seeds = vec![cur5];
                seeds.extend(robot.reach_seeds(tip, [-0.3, 0.6, 1.2]).into_iter().map(|x| x.1));
                let ik = ik_pinch(robot, jm.c_tcp, tip, u, &seeds, want_tilt);
                let mut j = json!({"kind": p.kind, "width_mm": r1(width * 1000.0), "open_needed_mm": r1((width + 2.0 * p.clear) * 1000.0), "margin_mm": r1(p.clear * 1000.0), "moving_contact_above_tip_mm": r1(jaw.moving_above_tip(width) * 1000.0),
                    "tip_mm": mm3(tip), "close_dir": u.map(r3),
                    "contacts": {"fixed_mm": mm3(fw), "moving_mm": mm3(mw), "fixed_part": part(fw), "moving_part": part(mw),
                        "patch_mm": {"fixed": [r1(p.patch_f[0] * 1000.0), r1(p.patch_f[1] * 1000.0)], "moving": [r1(p.patch_m[0] * 1000.0), r1(p.patch_m[1] * 1000.0)]}},
                    "grip_open_deg": d1(gopen), "grip_close_deg": d1(gclose),
                    "slip": {"grip_force_n": r1(force), "torque_about_close_axis_nm": r3(tu), "holds_nm": r3(cap_u), "tilt_torque_nm": r3(tp), "holds_tilt_nm": r3(cap_p), "risk": risk, "ratio": r2(ratio)}});
                match &phys {
                    Some(Ok(_)) if filled => j["physics"] = json!({"ok": false, "why": "a jaw would press on a face the sim collision model fills in (open on the real object)"}),
                    Some(Ok(_)) => {
                        j["physics"] = json!({"ok": true, "note": "tip, width and contacts are on the sim collision model"});
                        j["real_object"] = json!({"width_mm": r1(p0.width() * 1000.0), "tip_mm": mm3(w(p0.tip())), "fixed_part": sh.part(p0.fixed_pt, None), "moving_part": sh.part(p0.moving_pt, None)});
                    }
                    Some(Err(e)) => j["physics"] = json!({"ok": false, "why": e}),
                    None => {}
                }
                let mut tilt = 0.0;
                let decl;
                match ik {
                    Some((q5, err)) => {
                        let q = [q5[0], q5[1], q5[2], q5[3], q5[4], gopen];
                        let tcp = robot.tcp(&q);
                        let ax = kin::col(&tcp.r, 0);
                        tilt = (-ax[2]).clamp(-1.0, 1.0).acos().to_degrees();
                        let pre_tip = kin::sub(tip, kin::scale(ax, 0.06));
                        let mut ps = vec![q5];
                        ps.extend(robot.reach_seeds(pre_tip, [-0.3, 0.6, 1.2]).into_iter().map(|x| x.1));
                        // 물러선 자세: 같은 닫는 축으로, 안 되면 접근 축만 맞춘 IK(손목 돌림은 그대로 두고 닫는 축이 얼마나 도는지 적는다)
                        let pre = ik_pinch(robot, jm.c_tcp, pre_tip, u, &ps, want_tilt).or_else(|| ik_pinch(robot, jm.c_tcp, pre_tip, u, &ps, None)).or_else(|| {
                            let (pq, e) = robot.tcp_ik(pre_tip, ax, &q5)?;
                            Some((pq, e))
                        });
                        j["approach"] = json!(ax.map(r3));
                        j["tilt_deg"] = json!(r1(tilt));
                        j["q_deg"] = json!(degs(&q));
                        j["ik_err_mm"] = json!(r1(err * 1000.0));
                        j["pre"] = match pre {
                            Some((pq, _)) => {
                                let pq6 = [pq[0], pq[1], pq[2], pq[3], pq[4], gopen];
                                let cu = kin::mv(&robot.tcp(&pq6).r, jm.c_tcp);
                                json!({"tip_mm": mm3(pre_tip), "q_deg": degs(&pq6), "close_dir_err_deg": r1(kin::dot(cu, u).clamp(-1.0, 1.0).acos().to_degrees())})
                            }
                            None => json!({"tip_mm": mm3(pre_tip), "q_deg": null}),
                        };
                        decl = Some((q, Decl { id: String::new(), tip, u, approach: Some(ax), width: Some(width) }));
                    }
                    None => {
                        let sh0 = robot.body_index("shoulder").map_or([0.0; 3], |i| robot.frames(&[0.0; 6])[i].p);
                        j["reach"] = json!(format!("no IK with this closing axis ({:.0} mm from the shoulder)", kin::norm(kin::sub(tip, sh0)) * 1000.0));
                        decl = None;
                    }
                }
                // 순위: 물리에서 되는가, 닿는가, 미끄러짐, 기울기
                // 여유가 GRIP_MARGIN 보다 1 mm 모자랄 때마다 0.6(기억 · 팔 오차에 견디는 쥠이 먼저)
                let score = (!phys_ok) as u8 as f64 * 100.0 + decl.is_none() as u8 as f64 * 50.0 + ratio.min(5.0) * 4.0 + tilt / 30.0 + (geom::GRIP_MARGIN - p.clear) * 600.0;
                (score, j, decl)
            })
            .collect();
        (scored, why, mass_used, com_w)
}

impl<'m> Sess<'m> {
    fn ang(&self, x: f64) -> f64 {
        if self.deg { d1(x) } else { (x * 1e4).round() / 1e4 }
    }
    fn angs(&self, q: &[f64; 6]) -> Vec<f64> {
        q.iter().map(|&x| self.ang(x)).collect()
    }
    fn units_deg(&self, a: &Value) -> bool {
        match a.get("units").and_then(Value::as_str) {
            Some("rad") => false,
            Some("deg") => true,
            _ => self.deg,
        }
    }

    fn reset(&mut self) {
        self.cur = self.reset_snap.clone();
        self.t = 0.0;
        self.log = vec![self.cur.target];
        self.undo.clear();
        self.rig.load(&self.cur);
    }

    /// 시작 상태 고르기: "reset" · "current" · 표시 이름
    fn start_of(&self, a: &Value, default: &str) -> Result<(Snap, f64), String> {
        match a.get("from").and_then(Value::as_str).unwrap_or(default) {
            "reset" => Ok((self.reset_snap.clone(), 0.0)),
            "current" => Ok((self.cur.clone(), self.t)),
            m => self.marks.get(m).map(|x| (x.0.clone(), x.1)).ok_or(format!("mark {m} not found: {:?}", self.marks.keys().collect::<Vec<_>>())),
        }
    }

    /// 목표 읽기 + goal.grasp = "g<k>"(마지막 grasps 의 후보)
    fn goal_full(&self, a: &Value) -> Result<Goal, String> {
        if let Some(g) = a.get("goal").filter(|g| !g.is_null()) {
            known(g, "goal", &["target", "lift_mm", "place_mm", "place_yaw_deg", "place_tilt_deg", "place_tol_mm", "grasp", "pour_into", "pour_min"])?;
        }
        let mut goal = goal_of(a);
        if let Some(t) = a.get("goal").and_then(|g| g.get("target")).filter(|t| !t.is_null()) {
            goal.target = Some(self.scene_index(t, "goal.target")?);
        }
        if let Some(t) = a.get("goal").and_then(|g| g.get("pour_into")).filter(|t| !t.is_null()) {
            goal.pour_into = Some(self.scene_index(t, "goal.pour_into")?);
        }
        if let Some(id) = a.get("goal").and_then(|g| g.get("grasp")).and_then(Value::as_str) {
            let d = self.grasps.iter().find(|d| d.id == id).ok_or(format!("goal.grasp {id}: run {{\"cmd\":\"grasps\"}} first (have {})", self.grasps.len()))?;
            if !d.tip[0].is_finite() {
                return Err(format!("goal.grasp {id} has no IK solution"));
            }
            goal.grasp = Some(d.clone());
        }
        Ok(goal)
    }

    /// 물체 번호 읽기: 장면 번호(0, "o3") 또는 기억 물체("O5", 맞춘 시뮬 물체로 물리를 본다)
    fn scene_index(&self, v: &Value, what: &str) -> Result<usize, String> {
        let n = self.info.obj_body.len();
        let i = match v {
            Value::Number(x) => x.as_u64().map(|x| x as usize).ok_or(format!("{what}: object id {x} is not a whole number"))?,
            Value::String(s) if s.starts_with('O') => {
                let m = self.mem.iter().find(|m| m.id == *s).ok_or(format!("{what}: memory object {s} not found (memory objects: {:?}; start the session with --memory <dir>)", self.mem.iter().map(|m| &m.id).collect::<Vec<_>>()))?;
                m.matched.ok_or(format!("{what}: memory object {s} has no matching sim object, so physics cannot judge it; use shape, grasps and probe on it"))?
            }
            Value::String(s) => s.trim_start_matches('o').parse::<usize>().map_err(|_| format!("{what}: {s:?} is not an object id (scene: 0..{}, memory: \"O<n>\")", n.saturating_sub(1)))?,
            _ => return Err(format!("{what}: object id (scene number or memory \"O<n>\")")),
        };
        if i >= n {
            return Err(format!("{what}: object {i} does not exist; the scene has objects 0..{} (see info)", n.saturating_sub(1)));
        }
        Ok(i)
    }

    /// 프로그램 하나 돌리기(+ 변형 표). commit 이면 됨일 때만 끝 상태를 세션 상태로(실패하면 첫 실패에서 멈추고 되돌린다)
    fn run(&mut self, a: &Value, default_from: &str, commit: bool) -> Result<Value, String> {
        let deg = self.units_deg(a);
        let (start, t0) = self.start_of(a, default_from)?;
        let mut goal = self.goal_full(a)?;
        // 지금 상태에서 잇는 움직임에 대상이 없으면: 쥔 물체, 없으면 두 패드 사이 물체를 대상으로(패드가 그 물체에 닿는 것은 부딪힘이 아니다)
        if commit && goal.target.is_none() {
            goal.target = held_now(&self.rig).or_else(|| between_pads(&self.rig));
        }
        let mut o = runopt_of(a);
        let compact = a.get("level").is_none() && o.trace.is_none();
        if compact {
            o.level = 5;
        }
        // 변형: variants = [{name, keys: {라벨: {q | dq | t | dt}}}], sweep = {kf, joint, set | add: [값]}
        let mut vars: Vec<(String, Value)> = vec![];
        if let Some(Value::Array(vs)) = a.get("variants") {
            for (i, v) in vs.iter().enumerate() {
                vars.push((v.get("name").and_then(Value::as_str).map(String::from).unwrap_or_else(|| format!("v{i}")), patch(a, v.get("keys").unwrap_or(&Value::Null))?));
            }
        }
        if let Some(sw) = a.get("sweep") {
            let kf = sw.get("kf").and_then(Value::as_str).ok_or("sweep: kf")?;
            let jn = sw.get("joint").and_then(Value::as_str).ok_or("sweep: joint")?;
            let (mode, vals) = match (sw.get("set"), sw.get("add")) {
                (Some(Value::Array(v)), _) => ("q", v.clone()),
                (_, Some(Value::Array(v))) => ("dq_key", v.clone()),
                _ => return Err("sweep: set or add = [values]".into()),
            };
            for x in vals {
                let name = format!("{kf}.{jn}{}{}", if mode == "q" { "=" } else { "+" }, x);
                vars.push((name, patch(a, &json!({kf: {mode: {jn: x}}}))?));
            }
        }
        if !vars.is_empty() {
            if commit {
                return Err("variants run from a fixed start and do not change the session; use cmd run".into());
            }
            let progs: Vec<(String, Prog)> = vars.iter().map(|(n, v)| compile(v, &start.target, deg, &self.vmax, &self.amax).map(|p| (n.clone(), p))).collect::<Result<_, _>>()?;
            let wall = Instant::now();
            let (model, info, robot, rest, q0) = (self.model, self.info, &self.robot, &self.rest, self.scene.q0);
            let row_o = RunOpt { level: 4, trace: None, until: o.until.clone(), full: o.full };
            let outs: Vec<Result<(Value, Value), String>> = progs
                .par_iter()
                .map(|(n, p)| {
                    let mut rig = Rig::new(model, info, &q0)?;
                    let (out, _) = simulate_auto(&mut rig, robot, &start, rest, p, &goal, &row_o);
                    let mut r = out.row;
                    r["name"] = json!(n);
                    Ok((r, out.report))
                })
                .collect();
            let mut rows = vec![];
            let mut reps = vec![];
            for x in outs {
                let (r, rep) = x?;
                rows.push(r);
                reps.push(rep);
            }
            let wall_ms = wall.elapsed().as_secs_f64() * 1000.0;
            let mut j = json!({"variants": rows, "n": progs.len(), "threads": rayon::current_num_threads(), "wall_ms_total": r1(wall_ms)});
            if let Some(d) = a.get("detail").and_then(Value::as_u64) {
                j["detail"] = reps.get(d as usize).cloned().unwrap_or(Value::Null);
            }
            return Ok(j);
        }
        let prog = compile(a, &start.target, deg, &self.vmax, &self.amax)?;
        let (out, park) = simulate_auto(&mut self.rig, &self.robot, &start, &self.rest, &prog, &goal, &o);
        self.phys_sim += out.done as f64 * DT;
        self.phys_wall += out.report["wall_ms"].as_f64().unwrap_or(0.0) / 1000.0;
        let mut rep = if compact { self.compact(&out.report, &prog) } else { out.report };
        let mut prog_done = prog.clone();
        prog_done.cmds.truncate(out.done);
        self.last = Some(Rec { start: start.clone(), start_t: t0, prog: prog_done.clone(), goal: goal.clone(), park, ok: out.ok });
        if commit && !out.ok {
            // 실패한 움직임은 세션에 남기지 않는다: 첫 실패에서 멈춘 뒤 움직이기 전 상태 그대로
            self.rig.load(&self.cur);
            rep["rolled_back"] = json!(true);
            rep["state"] = json!(format!("unchanged: the move stopped at its first failure and the session is back at t={:.2}s as before it; change the command and send it again", self.t));
        } else if commit {
            self.undo.push((self.cur.clone(), self.t, self.log.len()));
            if self.undo.len() > 200 {
                self.undo.remove(0);
            }
            self.cur = out.end;
            self.t = t0 + out.done as f64 * DT;
            self.log.extend_from_slice(&prog_done.cmds);
            rep["t_session"] = json!(r2(self.t));
            rep["undo_depth"] = json!(self.undo.len());
            if self.view.stream.is_some() {
                let _ = self.replay(&json!({"stream": true}));
            }
            self.rig.load(&self.cur);
        } else {
            // 세계는 세션 상태로 되돌려 둔다(state · look 이 지금 상태를 본다)
            self.rig.load(&self.cur);
        }
        if a.get("export").is_some() {
            if !out.ok {
                return Err("export: the run failed; only an OK run is exported".into());
            }
            rep["export"] = self.export_rows(&[&[start.target][..], &prog_done.cmds[..]].concat(), a.get("export").and_then(Value::as_str))?;
        }
        Ok(rep)
    }

    /// 마지막 실행을 다시 돌리며 보기 · 생중계: at_s = [시각](그 시각 사진), every_s = 찍기 간격(+ 격자 한 장), stream = 뷰어로
    fn replay(&mut self, a: &Value) -> Result<Value, String> {
        let rec = self.last.clone().ok_or("no run to replay yet")?;
        let mut at: Vec<usize> = a.get("at_s").and_then(Value::as_array).map(|v| v.iter().filter_map(Value::as_f64).map(|t| ((t / DT).round() as usize).saturating_sub(1)).collect()).unwrap_or_default();
        let every = a.get("every_s").and_then(Value::as_f64).map(|s| ((s / DT).round() as usize).max(1));
        if let Some(e) = every {
            at.extend((0..rec.prog.cmds.len()).filter(|k| (k + 1) % e == 0));
            at.push(rec.prog.cmds.len() - 1);
        }
        at.sort_unstable();
        at.dedup();
        let stream = a.get("stream").and_then(Value::as_bool) == Some(true) && self.view.stream.is_some();
        if at.is_empty() && !stream {
            return Err("replay: at_s, every_s or stream (session started with --stream)".into());
        }
        let cams = cam_of(a, if every.is_some() { "over" } else { "both" }, every.is_none());
        let tag = a.get("name").and_then(Value::as_str).map(String::from).unwrap_or_else(|| {
            self.n_film += 1;
            format!("replay{:02}", self.n_film)
        });
        let mut shots = vec![];
        let mut err = None;
        let view = &mut self.view;
        let t0 = rec.start_t;
        let mut hook = |rig: &Rig, k: usize| {
            if err.is_some() {
                return;
            }
            let t = (k + 1) as f64 * DT;
            if at.binary_search(&k).is_ok() {
                match view.shoot(rig, &cams, &format!("{tag}_t{:05.2}", t)) {
                    Ok(v) => shots.push(json!({"t": r2(t), "images": v.iter().map(|x| x["png"].clone()).collect::<Vec<_>>()})),
                    Err(e) => err = Some(e),
                }
            }
            if stream {
                view.push_arm(rig, t0 + t);
                if (k + 1) % STREAM_EVERY == 0 {
                    view.push_stream(rig, t0 + t, held_now(rig));
                }
            }
        };
        let o = RunOpt { level: 1, ..Default::default() };
        let out = simulate(&mut self.rig, &self.robot, &rec.start, &self.rest, &rec.prog, &rec.goal, &o, &rec.park, Some(&mut hook));
        self.rig.load(&self.cur);
        if let Some(e) = err {
            return Err(e);
        }
        let mut j = json!({"replayed": out.report["verdict"], "frames": shots.len()});
        if every.is_some() && !shots.is_empty() {
            let files: Vec<PathBuf> = shots.iter().filter_map(|s| s["images"][0].as_str().map(PathBuf::from)).collect();
            let sheet = self.view.out.join(format!("{tag}_sheet.png"));
            let cols = a.get("cols").and_then(Value::as_u64).unwrap_or(6) as usize;
            make_sheet(&files, cols, a.get("scale").and_then(Value::as_f64).unwrap_or(0.5), &sheet)?;
            j["sheet"] = json!(sheet);
            j["first"] = shots[0].clone();
        } else {
            j["shots"] = json!(shots);
        }
        Ok(j)
    }

    fn state(&self, a: &Value) -> Value {
        let rig = &self.rig;
        let q = rig.q();
        let info = self.info;
        let tq = rig.torque();
        let tcp = self.robot.tcp(&q);
        let ax = kin::col(&tcp.r, 0);
        let col = |j: usize| [r3(tcp.r[0][j]), r3(tcp.r[1][j]), r3(tcp.r[2][j])];
        let cs = rig.contacts();
        let all = a.get("contacts").and_then(Value::as_str) == Some("all");
        let held = held_now(rig);
        let objs_all = a.get("objects").and_then(Value::as_str) == Some("all");
        let objs: Vec<Value> = (0..info.obj_body.len())
            .filter_map(|i| {
                let (p, r) = rig.obj_pose(i);
                let (p0, r0) = &self.rest[i];
                let disp = kin::norm(kin::sub(p, *p0));
                let tilt = kin::dot(kin::col(&r, 2), kin::col(r0, 2)).clamp(-1.0, 1.0).acos().to_degrees();
                (objs_all || disp > 0.001 || tilt > 1.0).then(|| json!({"id": i, "name": info.names[i], "pos_mm": mm3(p), "moved_mm": r1(disp * 1000.0), "dz_mm": r1((p[2] - p0[2]) * 1000.0), "tilt_deg": r1(tilt)}))
            })
            .collect();
        let mut j = json!({
            "t": r2(self.t), "q": self.angs(&q), "target": self.angs(&self.cur.target), "qd": self.angs(&rig.qd()), "torque_nm": tq.map(r3),
            "torque_frac": (0..6).map(|k| r2(tq[k] / info.frange[k])).collect::<Vec<_>>(),
            "tip": {"pos_mm": mm3(tcp.p), "approach": col(0), "y_axis": col(1), "z_axis": col(2), "tilt_deg": r1((-ax[2]).clamp(-1.0, 1.0).acos().to_degrees())},
            "jaw_gap_mm": r1(rig.pad_gap() * 1000.0), "pads_mm": {"fixed": mm3(rig.geom(info.pads[0]).0), "moving": mm3(rig.geom(info.pads[1]).0)}, "held": held.map(|i| format!("o{i}:{}", info.names[i])),
            "objects": objs,
            "contacts": cs.iter().filter(|c| all || info.kind(c.a, c.b) != "object-desk").map(|c| {
                let mut j = json!({"a": info.pname[c.a], "b": info.pname[c.b], "kind": info.kind(c.a, c.b), "pos_mm": mm3(c.pos), "normal": c.normal.map(r3), "depth_mm": r1(c.depth * 1000.0), "force_n": c.force.map(r3), "normal_n": r3(c.n)});
                if let Some(i) = info.obj(c.a).or(info.obj(c.b)) {
                    j["part"] = json!(rig.part_of(i, c.pos));
                }
                j
            }).collect::<Vec<_>>(),
        });
        if a.get("fk").and_then(Value::as_bool) == Some(true) {
            j["links"] = self.links(&q);
        }
        j
    }

    fn links(&self, q: &[f64; 6]) -> Value {
        let cam = self.robot.camera(q);
        let mut l: Vec<Value> = self.robot.body_poses(q).into_iter().map(|(n, p, qt)| json!({"name": n, "pos_mm": mm3(p), "quat": qt.map(|x| (x * 1e4).round() / 1e4)})).collect();
        let look = [-cam.r[0][2], -cam.r[1][2], -cam.r[2][2]].map(r3);
        l.push(json!({"name": "wrist_camera", "pos_mm": mm3(cam.p), "look": look}));
        json!(l)
    }

    /// 대상: id = 장면 물체 번호, mem(또는 id 가 "O<n>") = 기억 물체
    fn target_of(&self, a: &Value) -> Result<Tg, String> {
        let m = a.get("mem").and_then(Value::as_str).or(a.get("id").and_then(Value::as_str));
        if let Some(m) = m {
            return self.mem.iter().position(|x| x.id == m).map(Tg::Mem).ok_or(format!("memory object {m} not found (start with --memory <dir>; have {:?})", self.mem.iter().map(|x| &x.id).collect::<Vec<_>>()));
        }
        let i = a.get("id").and_then(Value::as_u64).ok_or("id: scene object number, or mem: \"O<n>\" (with --memory)")? as usize;
        if i >= self.info.obj_body.len() {
            return Err(format!("object {i}: the scene has {}", self.info.obj_body.len()));
        }
        Ok(Tg::Scene(i))
    }

    /// 대상의 모양 · 변환(세계 = R x + t) · 물리 모양과 그 변환 · 질량 · 이름 · 모양 출처
    #[allow(clippy::type_complexity)]
    fn target_geo(&self, tg: &Tg) -> (&Shape, &Geo, (M3, V3), Option<(&Shape, &Geo, (M3, V3), usize)>, Option<f64>, String, String) {
        let id3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        match *tg {
            Tg::Scene(i) => {
                let g = &self.info.geo[i];
                let tf = self.rig.obj_tf(i);
                (&g.ms, &g.mesh, tf, Some((&g.ps, &g.phys, tf, i)), Some(self.info.mass[i]), format!("o{i}:{}", self.info.names[i]), "sim scene mesh (true shape)".into())
            }
            Tg::Mem(k) => {
                // 기억 물체는 기억이 가진 것만: 모양 · 쥘 자리 · 질량(이름 · 크기로 어림)을 기억 메쉬에서. 진짜 모양은 물리 접촉에서만 쓴다
                let m = &self.mem[k];
                let src = format!("memory object mesh {}/objects ({})", self.mem_dir.as_ref().map(|d| d.display().to_string()).unwrap_or_default(), m.id);
                let ext = kin::sub(m.shape.hi, m.shape.lo);
                (&m.shape, &m.geo, (id3, [0.0; 3]), None, Some(phys::mass_of(&m.name, ext)), format!("{}:{}", m.id, m.name), src)
            }
        }
    }

    /// shape: 물체 생김새를 숫자로
    fn shape_cmd(&self, a: &Value) -> Result<Value, String> {
        let tg = self.target_of(a)?;
        let (sh, geo, (r, t), ph, mass, name, src) = self.target_geo(&tg);
        let w = |p: V3| mm3(kin::add(kin::mv(&r, p), t));
        let wdir = |ang: f64| {
            let v = kin::mv(&r, [ang.cos(), ang.sin(), 0.0]);
            r1(v[1].atan2(v[0]).to_degrees())
        };
        let jaw = self.info.jaw.jaw;
        let bbc = [0.5 * (sh.lo[0] + sh.hi[0]), 0.5 * (sh.lo[1] + sh.hi[1]), sh.lo[2]];
        let bc = [sh.c[0], sh.c[1], sh.lo[2]];
        let rb = |z: f64| sh.prof.iter().min_by(|a, b| (a.z - z).abs().total_cmp(&(b.z - z).abs())).map(|p| p.r_body).unwrap_or(0.0);
        let mid = 0.5 * (sh.lo[2] + sh.hi[2]);
        let mut j = json!({
            "target": name, "source": {"shape": src, "physics": ph.as_ref().map(|_| "sim collision model: convex pieces of the mesh (cavities and handle holes stay open; concave parts are covered at most 4 mm deep; the jaws touch this surface in the sim)")},
            "frame": "world mm (arm base: x forward, y left, z up); directions are world bearings in deg (0 = +x, 90 = +y)",
            "base_z_mm": w(sh.lo)[2], "top_z_mm": w([sh.c[0], sh.c[1], sh.hi[2]])[2], "height_mm": r1((sh.hi[2] - sh.lo[2]) * 1000.0),
            "bbox_center_mm": w(bbc), "body_center_mm": w(bc),
            "body_center_minus_bbox_center_mm": [r1((sh.c[0] - bbc[0]) * 1000.0), r1((sh.c[1] - bbc[1]) * 1000.0)],
            "round": sh.round,
        });
        if sh.round {
            j["body_radius_mm"] = json!({"bottom": r1(rb(sh.lo[2] + 0.005) * 1000.0), "middle": r1(rb(mid) * 1000.0), "top": r1(rb(sh.hi[2] - 0.003) * 1000.0), "circle_fit_rms_mm": r2(sh.fit_rms * 1000.0)});
        }
        j["hollow"] = match &sh.hollow {
            Some(h) => json!({"open_top": true, "inner_radius_mm": r1(h.r_in * 1000.0), "opening_mm": r1(2.0 * h.r_in * 1000.0), "wall_mm": r1(h.wall * 1000.0), "rim_z_mm": w([sh.c[0], sh.c[1], h.rim_z])[2], "inside_floor_z_mm": w([sh.c[0], sh.c[1], h.floor_z])[2], "depth_mm": r1((h.rim_z - h.floor_z) * 1000.0),
                "jaw_fits_inside": 2.0 * h.r_in > jaw.thick_f.max(jaw.thick_m) + 2.0 * geom::GRIP_MARGIN / 4.0}),
            None => json!(false),
        };
        j["handle"] = match &sh.handle {
            Some(h) => {
                let d = [h.bearing.cos(), h.bearing.sin(), 0.0];
                let tip = [sh.c[0] + d[0] * h.out_r, sh.c[1] + d[1] * h.out_r, 0.5 * (h.z0 + h.z1)];
                json!({"bearing_deg": wdir(h.bearing), "span_deg": r1(h.span_deg), "z_mm": [w([0.0, 0.0, h.z0])[2], w([0.0, 0.0, h.z1])[2]], "sticks_out_mm": r1(h.reach * 1000.0),
                    "outer_point_mm": w(tip), "bar_thickness_mm": r1(h.bar * 1000.0), "width_mm": r1(h.width * 1000.0),
                    "hole": h.hole.map(|x| json!({"gap_mm": r1(x.0 * 1000.0), "z_mm": [w([0.0, 0.0, x.1])[2], w([0.0, 0.0, x.2])[2]], "jaw_fits_through": x.0 > jaw.thick_f.min(jaw.thick_m) + geom::GRIP_MARGIN / 4.0}))})
            }
            None => json!(false),
        };
        if let Some(m) = mass {
            j["mass_kg"] = json!(r3(m));
        }
        j["com_mm"] = json!(w(ph.as_ref().map_or(sh.com, |p| p.0.com)));
        if ph.is_some() {
            j["mesh_com_mm"] = json!(w(sh.com));
        }
        if let Some((up, dn, side, peaks)) = geo.normals() {
            j["normals"] = json!({"up": r2(up), "down": r2(dn), "side": r2(side), "flat_sides_deg": peaks.iter().map(|p| json!([wdir(p.0.to_radians()), r2(p.1)])).collect::<Vec<_>>()});
        }
        // 단면 표: 10 mm 마다
        let mut rows = vec![];
        let mut hz = 0.005;
        while sh.lo[2] + hz < sh.hi[2] + 0.002 {
            let z = (sh.lo[2] + hz).min(sh.hi[2] - 0.001);
            let p = sh.prof.iter().min_by(|a, b| (a.z - z).abs().total_cmp(&(b.z - z).abs())).unwrap();
            let (mn, ang, mx) = sh.widths(p.z);
            let mut row = json!({"h_mm": r1((p.z - sh.lo[2]) * 1000.0), "z_mm": w([0.0, 0.0, p.z])[2], "area_mm2": (p.area * 1e6).round(), "min_width_mm": r1(mn * 1000.0), "min_width_dir_deg": wdir(ang.to_radians()), "max_width_mm": r1(mx * 1000.0)});
            if sh.round {
                row["body_radius_mm"] = json!(r1(p.r_body * 1000.0));
            }
            if let Some(ri) = p.r_in {
                row["inner_radius_mm"] = json!(r1(ri * 1000.0));
                row["wall_mm"] = json!(p.wall.map(|x| r1(x * 1000.0)));
            }
            if let Some((ps, _, (pr, pt), _)) = &ph {
                // 물리 모양을 같은 세계 높이에서
                let zw = kin::add(kin::mv(&r, [0.0, 0.0, p.z]), t)[2];
                let zo = kin::mtv(pr, kin::sub([0.0, 0.0, zw], *pt))[2];
                if zo >= ps.lo[2] && zo <= ps.hi[2] {
                    let (pmn, pang, _) = ps.widths(zo);
                    row["physics_min_width_mm"] = json!(r1(pmn * 1000.0));
                    row["physics_min_width_dir_deg"] = json!(wdir(pang.to_radians()));
                }
            }
            rows.push(row);
            hz += 0.010;
        }
        j["sections"] = json!(rows);
        let shp = ph.as_ref().map_or(sh, |p| p.0);
        let zg = (shp.hi[2] - (0.025f64).min(0.6 * (shp.hi[2] - shp.lo[2]))).max(shp.lo[2] + jaw.below + 0.003);
        let (mn, ang, _) = shp.widths(zg);
        j["across"] = json!({"at_z_mm": w([0.0, 0.0, zg])[2], "narrowest_mm": r1(mn * 1000.0), "dir_deg": wdir(ang.to_radians()), "max_open_mm": r1(jaw.max_open * 1000.0),
            "fits": geom::margin_for(mn, jaw.max_open).is_some(), "of": if ph.is_some() { "physics shape" } else { "shape" }});
        Ok(j)
    }

    /// grasps: 두 턱이 들어가는 쥘 자리 후보(몸통 가로 · 그릇 벽 · 손잡이), 닿는 점 · 부위, 기준점 자세 · 닫는 축 · 집게 각, IK 관절, 미끄러짐 추정, 이웃과 틈
    fn grasps_cmd(&mut self, a: &Value) -> Result<Value, String> {
        let wall = Instant::now();
        let tg = self.target_of(a)?;
        let n_out = a.get("n").and_then(Value::as_u64).unwrap_or(3) as usize;
        let want_tilt = a.get("tilt_deg").and_then(Value::as_f64);
        let jm = self.info.jaw;
        let jaw = jm.jaw;
        let (scored, why, ph_idx, name, src, mass, mass_used, com_w) = {
        let (sh, _, tf, ph, mass, name, src) = self.target_geo(&tg);
        let cur5 = [self.cur.target[0], self.cur.target[1], self.cur.target[2], self.cur.target[3], self.cur.target[4]];
        let (scored, why, mass_used, com_w) = score_grasps(sh, ph.as_ref().map(|p| (p.0, p.2)), tf, mass, &jm, &self.robot, cur5, want_tilt);
        (scored, why, ph.as_ref().map(|p| p.3), name, src, mass, mass_used, com_w)
        };
        let mut scored = scored;
        scored.sort_by(|a, b| a.0.total_cmp(&b.0));
        // 위 후보만 이웃 · 책상 틈(관절만 놓아 봄, 팔 geom 상자)
        let tgt_scene = match &tg {
            Tg::Scene(i) => Some(*i),
            _ => ph_idx,
        };
        let n_obj = self.info.obj_body.len();
        let mut out = vec![];
        self.grasps.clear();
        for (k, (_, mut j, decl)) in scored.into_iter().enumerate() {
            let id = format!("g{k}");
            if let Some((q, mut d)) = decl {
                if k < n_out {
                    self.rig.kin_set(&q);
                    // 집게 쪽 geom(손목 돌림 몸체 · 턱) 상자와 다른 물체 상자의 틈, 그 자세에서 이미 겹친 것(물리 충돌 검사)
                    let mut near = (f64::INFINITY, usize::MAX);
                    let mut desk = f64::INFINITY;
                    for (g, bb) in &self.info.arm_geoms {
                        let ab = self.rig.arm_box(*g, bb);
                        let pn = &self.info.pname[*g];
                        if !(pn.starts_with("gripper") || pn.starts_with("moving_jaw")) {
                            continue;
                        }
                        desk = desk.min(ab.0[2] - kin::DESK_Z);
                        for i in (0..n_obj).filter(|&i| Some(i) != tgt_scene) {
                            let d2 = box_dist(&ab, &self.rig.obj_box(i));
                            if d2 < near.0 {
                                near = (d2, i);
                            }
                        }
                    }
                    // 닿은 것: 같은 쌍 · 부위는 한 줄에 개수로
                    let mut touching: Vec<(String, usize)> = vec![];
                    for c in self.rig.contacts().iter().filter(|c| matches!(self.info.kind(c.a, c.b), "arm-object" | "arm-desk")) {
                        let l = match self.info.obj(c.a).or(self.info.obj(c.b)) {
                            Some(i) => format!("{} / {} ({})", self.info.pname[c.a], self.info.pname[c.b], self.rig.part_of(i, c.pos)),
                            None => format!("{} / {}", self.info.pname[c.a], self.info.pname[c.b]),
                        };
                        match touching.iter_mut().find(|x| x.0 == l) {
                            Some(x) => x.1 += 1,
                            None => touching.push((l, 1)),
                        }
                    }
                    let touching: Vec<String> = touching.into_iter().map(|(l, n)| if n > 1 { format!("{l} x{n}") } else { l }).collect();
                    let near_txt = (near.1 != usize::MAX).then(|| json!([format!("o{}:{}", near.1, self.info.names[near.1]), r1(near.0 * 1000.0)]));
                    j["clearance"] = match &tg {
                        Tg::Scene(_) => json!({"gripper_above_desk_mm": r1(desk * 1000.0), "touching_at_grasp_pose": touching, "nearest_other": near_txt}),
                        // 기억 물체: 이웃은 다른 기억 물체(실물 팔이 아는 것), 시뮬 정답과의 비교는 따로
                        Tg::Mem(k) => {
                            let mut nm = (f64::INFINITY, String::new());
                            for (g, bb) in &self.info.arm_geoms {
                                let pn = &self.info.pname[*g];
                                if !(pn.starts_with("gripper") || pn.starts_with("moving_jaw")) {
                                    continue;
                                }
                                let ab = self.rig.arm_box(*g, bb);
                                for (_, m) in self.mem.iter().enumerate().filter(|x| x.0 != *k) {
                                    let d2 = box_dist(&ab, &(m.shape.lo, m.shape.hi));
                                    if d2 < nm.0 {
                                        nm = (d2, format!("{}:{}", m.id, m.name));
                                    }
                                }
                            }
                            json!({"gripper_above_desk_mm": r1(desk * 1000.0), "nearest_other": nm.0.is_finite().then(|| json!([nm.1, r1(nm.0 * 1000.0)])),
                                "sim_truth": {"note": "checked against the sim's true objects, which the real arm does not have", "touching_at_grasp_pose": touching, "nearest_object": near_txt}})
                        }
                    };
                }
                d.id = id.clone();
                self.grasps.push(d);
            } else {
                self.grasps.push(Decl { id: id.clone(), tip: [f64::NAN; 3], u: [0.0; 3], approach: None, width: None });
            }
            if k < n_out {
                let mut o = serde_json::Map::new();
                o.insert("id".into(), json!(id));
                o.append(j.as_object_mut().unwrap());
                out.push(Value::Object(o));
            }
        }
        self.rig.load(&self.cur);
        let found = self.grasps.len();
        let reachable = self.grasps.iter().filter(|d| d.tip[0].is_finite()).count();
        Ok(json!({"target": name, "source": src, "physics_checked_on": ph_idx.map(|i| format!("o{i}:{} collision model", self.info.names[i])),
            "max_open_mm": r1(jaw.max_open * 1000.0), "jaw": {"fixed_thick_mm": r1(jaw.thick_f * 1000.0), "moving_thick_mm": r1(jaw.thick_m * 1000.0), "pad_width_mm": r1(2.0 * jaw.half_w * 1000.0), "tip_to_fingertip_mm": r1(jaw.below * 1000.0), "pad_above_tip_mm": r1(jaw.len * 1000.0), "margin_mm": r1(geom::GRIP_MARGIN * 1000.0)},
            "mass_kg": r3(mass_used), "mass_known": mass.is_some(), "com_mm": mm3(com_w),
            "tried": found + why.iter().map(|x| x.1).sum::<usize>(), "fit": found, "reachable": reachable,
            "rejected": why.iter().map(|x| json!([x.0, x.1])).collect::<Vec<_>>(),
            "candidates": out,
            "use": "tip_mm = gripperframe (the inner face of the fixed pad); close_dir points from the fixed jaw to the moving jaw; q_deg has the gripper open; put \"goal\":{\"grasp\":\"g<k>\"} in run for reports and hints relative to this grasp",
            "wall_ms": r1(wall.elapsed().as_secs_f64() * 1000.0)}))
    }

    /// probe: 반직선(from_mm + dir 또는 to_mm)이 닿는 물체 면: 메쉬(진짜) · 물리 모양, 부위, 책상
    fn probe_cmd(&self, a: &Value) -> Result<Value, String> {
        let v3 = |k: &str| a.get(k).and_then(|x| serde_json::from_value::<[f64; 3]>(x.clone()).ok());
        let o = v3("from_mm").ok_or("probe: from_mm [x, y, z] and dir [dx, dy, dz] or to_mm")?.map(|x| x / 1000.0);
        let d = match (v3("dir"), v3("to_mm")) {
            (Some(d), _) => kin::unit(d),
            (None, Some(p)) => kin::unit(kin::sub(p.map(|x| x / 1000.0), o)),
            _ => return Err("probe: dir or to_mm".into()),
        };
        let mut hits: Vec<(f64, Value)> = vec![];
        for i in 0..self.info.obj_body.len() {
            let g = &self.info.geo[i];
            let (r, t) = self.rig.obj_tf(i);
            let (oo, dd) = (kin::mtv(&r, kin::sub(o, t)), kin::mtv(&r, d));
            let one = |h: Option<(f64, V3)>, phys: bool| -> Option<(f64, Value)> {
                let (s, n) = h?;
                let po = kin::add(oo, kin::scale(dd, s));
                let part = if phys { g.ms.part(po, Some(&g.ps)) } else { g.ms.part(po, None) };
                Some((s, json!({"dist_mm": r1(s * 1000.0), "pos_mm": mm3(kin::add(o, kin::scale(d, s))), "normal": kin::mv(&r, n).map(r3), "part": part})))
            };
            let (m, p) = (one(g.mesh.ray(oo, dd), false), one(g.phys.ray(oo, dd), true));
            if m.is_some() || p.is_some() {
                let s = m.as_ref().map_or(f64::INFINITY, |x| x.0).min(p.as_ref().map_or(f64::INFINITY, |x| x.0));
                hits.push((s, json!({"object": format!("o{i}:{}", self.info.names[i]), "mesh": m.map(|x| x.1), "physics": p.map(|x| x.1)})));
            }
        }
        for mo in &self.mem {
            if let Some((s, n)) = mo.geo.ray(o, d) {
                let po = kin::add(o, kin::scale(d, s));
                hits.push((s, json!({"object": format!("{}:{}", mo.id, mo.name), "memory_mesh": {"dist_mm": r1(s * 1000.0), "pos_mm": mm3(po), "normal": n.map(r3), "part": mo.shape.part(po, None)}})));
            }
        }
        if d[2] < -1e-9 {
            let s = (kin::DESK_Z - o[2]) / d[2];
            if s > 0.0 {
                hits.push((s, json!({"object": "desk", "dist_mm": r1(s * 1000.0), "pos_mm": mm3(kin::add(o, kin::scale(d, s)))})));
            }
        }
        hits.sort_by(|a, b| a.0.total_cmp(&b.0));
        Ok(json!({"from_mm": mm3(o), "dir": d.map(r3), "hits": hits.into_iter().map(|x| x.1).collect::<Vec<_>>()}))
    }

    /// reach: 집게 기준점을 그 점에 둘 수 있는 닫는 축(가로 30° 마다 또는 close_dir)과 그때 기울기 · 관절
    fn reach_cmd(&self, a: &Value) -> Result<Value, String> {
        let p: V3 = a.get("xyz_mm").and_then(|x| serde_json::from_value::<[f64; 3]>(x.clone()).ok()).ok_or("reach: xyz_mm [x, y, z]")?.map(|x| x / 1000.0);
        let dirs: Vec<V3> = match a.get("close_dir").and_then(|x| serde_json::from_value::<[f64; 3]>(x.clone()).ok()) {
            Some(u) => vec![kin::unit(u)],
            None => (0..12).map(|k| (k as f64 * 30.0).to_radians()).map(|b| [b.cos(), b.sin(), 0.0]).collect(),
        };
        let cur5 = [self.cur.target[0], self.cur.target[1], self.cur.target[2], self.cur.target[3], self.cur.target[4]];
        let mut seeds = vec![cur5];
        seeds.extend(self.robot.reach_seeds(p, [-0.3, 0.6, 1.2]).into_iter().map(|x| x.1));
        let (robot, c_tcp, g5) = (&self.robot, self.info.jaw.c_tcp, self.cur.target[5]);
        let want_tilt = a.get("tilt_deg").and_then(Value::as_f64);
        let rows: Vec<Value> = dirs
            .par_iter()
            .map(|u| {
                let b = r1(u[1].atan2(u[0]).to_degrees());
                match ik_pinch(robot, c_tcp, p, *u, &seeds, want_tilt) {
                    Some((q5, _)) => {
                        let q = [q5[0], q5[1], q5[2], q5[3], q5[4], g5];
                        let ax = kin::col(&robot.tcp(&q).r, 0);
                        json!({"close_dir_deg": b, "tilt_deg": r1((-ax[2]).clamp(-1.0, 1.0).acos().to_degrees()), "approach": ax.map(r3), "q_deg": degs(&q)})
                    }
                    None => {
                        // 왜 안 되나: 같은 x, y 에서 위아래 5 mm 씩 150 mm 까지 풀리는 가장 가까운 높이
                        let near = (1..=30).flat_map(|k| [k as f64 * 0.005, -(k as f64) * 0.005]).find(|dz| p[2] + dz > kin::DESK_Z && ik_pinch(robot, c_tcp, kin::add(p, [0.0, 0.0, *dz]), *u, &seeds, want_tilt).is_some());
                        match near {
                            Some(dz) => json!({"close_dir_deg": b, "reach": false, "why": "joint limits at this height (wrist flex usually)", "nearest_z_mm": r1((p[2] + dz) * 1000.0)}),
                            None => json!({"close_dir_deg": b, "reach": false, "why": "no reachable height within 150 mm at this x, y with this closing direction and tilt; try another close_dir, tilt or point"}),
                        }
                    }
                }
            })
            .collect();
        let sh = self.robot.body_index("shoulder").map_or([0.0; 3], |i| self.robot.frames(&[0.0; 6])[i].p);
        Ok(json!({"xyz_mm": mm3(p), "from_shoulder_mm": r1(kin::norm(kin::sub(p, sh)) * 1000.0), "reachable": rows.iter().filter(|r| r.get("q_deg").is_some()).count(), "by_close_dir": rows}))
    }

    fn info_json(&self) -> Value {
        let info = self.info;
        let jm = info.jaw.jaw;
        let mov_h: Vec<Value> = [20.0, 30.0, 40.0, 50.0, 60.0].iter().map(|w: &f64| json!({"width_mm": w, "above_tip_mm": r1(jm.moving_above_tip(w / 1000.0) * 1000.0)})).collect();
        let objs: Vec<Value> = (0..info.obj_body.len())
            .map(|i| {
                let s = &info.shape[i];
                let p = self.rest[i].0;
                let g = &info.geo[i];
                let jaw = info.jaw.jaw;
                let bc = self.rig.to_world(i, [g.ms.c[0], g.ms.c[1], g.ms.lo[2]]);
                let zg = (g.ps.hi[2] - (0.025f64).min(0.6 * (g.ps.hi[2] - g.ps.lo[2]))).max(g.ps.lo[2] + jaw.below + 0.003);
                let narrow = g.ps.widths(zg).0;
                let mut kind = vec![if g.ms.round { "round" } else { "not round" }];
                if g.ms.hollow.is_some() {
                    kind.push("open hollow");
                }
                if g.ms.handle.is_some() {
                    kind.push("handle");
                }
                json!({"id": i, "name": info.names[i], "center_mm": mm3(p), "long_axis_deg": r1(s.yaw.to_degrees()), "len_wid_h_mm": [r1(s.len * 1000.0), r1(s.wid * 1000.0), r1((s.top - s.bottom) * 1000.0)],
                    "top_z_mm": r1(s.top * 1000.0), "mass_kg": r3(info.mass[i]), "dist_mm": r1((p[0] * p[0] + p[1] * p[1]).sqrt() * 1000.0), "bearing_deg": r1(p[1].atan2(p[0]).to_degrees()),
                    "body_center_mm": [r1(bc[0] * 1000.0), r1(bc[1] * 1000.0)], "form": kind.join(", "), "narrowest_across_mm": r1(narrow * 1000.0), "fits_across_jaws": geom::margin_for(narrow, jaw.max_open).is_some()})
            })
            .collect();
        let liquid = info.liq.as_ref().map(|l| {
            let (v, desk, floor, _) = self.rig.liquid_count();
            json!({"particles": l.n, "radius_mm": r1(l.r * 1000.0), "source": l.src,
                "in_vessels": v.iter().map(|&(i, k)| json!({"id": i, "count": k})).collect::<Vec<_>>(), "on_desk": desk, "off_desk": floor,
                "model": "spheres pushed apart pairwise, colliding with every object's true mesh (vessel insides included) and the desk; objects are not pushed by the water",
                "report": "goal.pour_into <id> (and pour_min, share that must end inside, default 0.8) adds poured/spilled to the verdict and fails below it"})
        });
        json!({
            "liquid": liquid,
            "joints": SHORT, "joint_names": kin::JOINTS, "units": if self.deg { "deg" } else { "rad" },
            "range": info.range.iter().map(|r| [self.ang(r.0), self.ang(r.1)]).collect::<Vec<_>>(),
            "torque_limit_nm": info.frange, "vmax": self.angs(&self.vmax), "amax": self.angs(&self.amax),
            "rate_hz": phys::CMD_HZ, "physics_dt_s": 1.0 / phys::STEPS_PER_S as f64,
            "frame": "arm base: x forward, y left, z up (mm); desk top z = -15; tip = gripperframe site, approach = its x axis",
            "home_q": self.angs(&self.scene.q0), "home_tip_mm": mm3(self.robot.tcp(&self.scene.q0).p),
            "gripper": {"max_open_mm": r1(jm.max_open * 1000.0), "fixed_pad_thick_mm": r1(jm.thick_f * 1000.0), "moving_pad_thick_mm": r1(jm.thick_m * 1000.0), "pad_width_mm": r1(2.0 * jm.half_w * 1000.0),
                "tip_to_fingertip_mm": r1(jm.below * 1000.0), "pad_above_tip_mm": r1(jm.len * 1000.0), "grip_force_n": r1(info.jaw.force(0.3)), "pad_friction": info.jaw.mu,
                "moving_contact_above_tip_mm": mov_h,
                "tip": "gripperframe = the inner face of the fixed pad, 6 mm above the fingertip; the moving jaw closes toward it (close_dir in state and key rows)"},
            "objects": objs,
            "memory_objects": self.mem.iter().map(|m| json!({"id": m.id, "name": m.name, "body_center_mm": [r1(m.shape.c[0] * 1000.0), r1(m.shape.c[1] * 1000.0)], "top_z_mm": r1(m.shape.hi[2] * 1000.0), "scene_match": m.matched})).collect::<Vec<_>>(),
            "geometry": "per-object numbers: {\"cmd\":\"shape\",\"id\":i}; grasp candidates: {\"cmd\":\"grasps\",\"id\":i}; surface along a ray: probe; reachable closing axes at a point: reach",
            "sim_speed": {"physics_sim_s": r2(self.phys_sim), "physics_wall_s": r3(self.phys_wall), "realtime_x": r1(self.phys_sim / self.phys_wall.max(1e-9))},
        })
    }

    fn export_rows(&self, rows: &[[f64; 6]], path: Option<&str>) -> Result<Value, String> {
        let path = path.filter(|p| !p.is_empty() && *p != "true").map(PathBuf::from).unwrap_or_else(|| self.view.out.join("trajectory.json"));
        let (sc, k) = speed_check(&rows[0], &rows[1..], &self.vmax, &self.amax);
        // 실물 재생 형식: 속도 · 가속 한계를 넘는 열은 쓰지 않는다
        if k > 1.001 {
            return Err(format!("export: the commands exceed the speed limits ({}; {:.1}x too fast); nothing written", over_text(&sc), k));
        }
        let j = json!({"rate_hz": phys::CMD_HZ, "joints": kin::JOINTS, "units": "rad", "q_rad": rows.iter().map(|q| q.map(|x| (x * 1e5).round() / 1e5)).collect::<Vec<_>>()});
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
        }
        std::fs::write(&path, serde_json::to_string(&j).unwrap()).map_err(|e| e.to_string())?;
        Ok(json!({"path": path, "commands": rows.len(), "duration_s": r2(rows.len() as f64 * DT), "speed": sc, "note": "written only; running it on the real arm needs the user's confirmation"}))
    }

    /// move 의 시간 짜기: 관절마다 길이(duration · speed · joint_duration)와 늦춤(joint_delay), 모양(profile) → 50 Hz 열
    fn timed(&self, a: &Value, from: &[f64; 6], to: &[f64; 6], deg: bool) -> Result<Vec<[f64; 6]>, String> {
        let prof = a.get("profile").and_then(Value::as_str).unwrap_or("minjerk");
        let peak = match prof {
            "minjerk" => 1.875,
            "cubic" => 1.5,
            "linear" => 1.0,
            _ => return Err(format!("profile {prof}: minjerk · cubic · linear")),
        };
        let conv = |x: f64| if deg { x.to_radians() } else { x };
        let speed = a.get("speed").and_then(Value::as_f64).map(conv);
        let dur = a.get("duration").and_then(Value::as_f64);
        let per = |k: &str| -> Result<[Option<f64>; 6], String> {
            let mut o = [None; 6];
            if let Some(Value::Object(m)) = a.get(k) {
                for (n, x) in m {
                    o[joint_index(n).ok_or(format!("{k}: joint {n}"))?] = x.as_f64();
                }
            }
            Ok(o)
        };
        let (pd, pdel) = (per("joint_duration")?, per("joint_delay")?);
        let mut t = [0.0; 6];
        for j in 0..6 {
            let dist = (to[j] - from[j]).abs();
            let auto = peak * dist / speed.unwrap_or(self.vmax[j] * 0.5);
            t[j] = pd[j].or(dur).unwrap_or(auto);
        }
        if pd.iter().all(|x| x.is_none()) && dur.is_none() {
            let m = t.iter().copied().fold(0.0, f64::max).max(0.1);
            t = [m; 6];
        }
        let mut d0 = pdel.map(|x| x.unwrap_or(0.0).max(0.0));
        // 속도 · 가속 한계: 넘으면 시간 전체를 그만큼 늘린다(늘 켜짐)
        let mut rows = self.timed_rows(prof, from, to, &t, &d0);
        for _ in 0..6 {
            let (_, k) = speed_check(from, &rows, &self.vmax, &self.amax);
            if k <= 1.0 {
                break;
            }
            t = t.map(|x| x * k * 1.02);
            d0 = d0.map(|x| x * k * 1.02);
            rows = self.timed_rows(prof, from, to, &t, &d0);
        }
        Ok(rows)
    }

    fn timed_rows(&self, prof: &str, from: &[f64; 6], to: &[f64; 6], t: &[f64; 6], d0: &[f64; 6]) -> Vec<[f64; 6]> {
        let total = (0..6).map(|j| d0[j] + t[j]).fold(0.0, f64::max).max(DT);
        let n = (total / DT).round().max(1.0) as usize;
        (1..=n)
            .map(|i| {
                let x = i as f64 * DT;
                std::array::from_fn(|j| {
                    let s = if t[j] <= 0.0 { 1.0 } else { ((x - d0[j]) / t[j]).clamp(0.0, 1.0) };
                    let e = match prof {
                        "minjerk" => s * s * s * (10.0 - 15.0 * s + 6.0 * s * s),
                        "cubic" => s * s * (3.0 - 2.0 * s),
                        _ => s,
                    };
                    from[j] + (to[j] - from[j]) * e
                })
            })
            .collect()
    }

    /// 한 걸음 움직임(move · grip · wait · moveto): 50 Hz 열을 q50 프로그램으로 지금 상태에서 돌리고 세션 상태로
    fn step_run(&mut self, a: &Value, cmds: Vec<[f64; 6]>, label: &str) -> Result<Value, String> {
        // 명령 열은 라디안 그대로 넘긴다(도 0.1 반올림 없이)
        let mut b = a.clone();
        b["units"] = json!("rad");
        let hold = (a.get("hold_s").and_then(Value::as_f64).unwrap_or(0.0) / DT).round() as usize;
        let last = *cmds.last().unwrap_or(&self.cur.target);
        let mut all = cmds;
        all.extend(std::iter::repeat_n(last, hold));
        let n = all.len();
        b["q50"] = json!(all);
        b["labels"] = json!([{"t": n as f64 * DT, "label": label}]);
        b.as_object_mut().unwrap().remove("keys");
        if b.get("level").is_none() {
            b["level"] = json!(3);
        }
        self.run(&b, "current", true)
    }

    fn cmd(&mut self, a: &Value) -> Value {
        let c = a.get("cmd").and_then(Value::as_str).unwrap_or("");
        let r: Result<Value, String> = (|| match fields_of(c) {
            Some(f) => known(a, c, &f),
            None => Err(format!("unknown cmd {c:?}; commands: {}", CMDS.iter().map(|x| x.0).collect::<Vec<_>>().join(" "))),
        })()
        .and_then(|_| match c {
            "info" => Ok(self.info_json()),
            "state" => Ok(self.state(a)),
            "run" => self.run(a, "reset", a.get("commit").and_then(Value::as_bool) == Some(true)),
            "solve" => self.solve_cmd(a),
            "robust" => self.robust_cmd(a),
            "draft" => self.draft_cmd(a),
            "traj" => self.run(a, "current", true),
            "move" => {
                let deg = self.units_deg(a);
                let from = self.cur.target;
                let rel = a.get("dq").is_some();
                let to = joints(a.get("q").or(a.get("dq")).ok_or("move: q or dq")?, &from, rel, deg)?;
                let cmds = self.timed(a, &from, &to, deg)?;
                self.step_run(a, cmds, "move")
            }
            "grip" => {
                let deg = self.units_deg(a);
                let to = match a.get("to") {
                    Some(Value::String(s)) if s == "open" => GRIP_RANGE.1,
                    // 닫기: 끝까지 명령하고, 물체에 막히면 실행기가 닿은 틈 − SQUEEZE 로 조인 뒤 HOLD_FRAC 힘으로 쥔다
                    Some(Value::String(s)) if s == "close" => GRIP_RANGE.0,
                    Some(Value::Number(n)) => n.as_f64().map(|x| if deg { x.to_radians() } else { x }).unwrap(),
                    _ => return Err("grip: to = \"open\", \"close\" (closes until the jaws meet the object, squeezes 2.5 mm, then holds at half the servo torque) or an angle".into()),
                };
                let from = self.cur.target;
                let mut q = from;
                q[5] = to;
                let mut b = a.clone();
                if b.get("duration").is_none() && b.get("speed").is_none() {
                    b["duration"] = json!(0.6);
                }
                if b.get("hold_s").is_none() {
                    b["hold_s"] = json!(0.2);
                }
                let cmds = self.timed(&b, &from, &q, deg)?;
                self.step_run(&b, cmds, "grip")
            }
            "wait" => {
                let n = (a.get("s").and_then(Value::as_f64).unwrap_or(0.5) / DT).round().max(1.0) as usize;
                let t = self.cur.target;
                self.step_run(a, vec![t; n], "wait")
            }
            "moveto" => self.moveto(a),
            "shape" => self.shape_cmd(a),
            "grasps" => self.grasps_cmd(a),
            "probe" => self.probe_cmd(a),
            "reach" => self.reach_cmd(a),
            "fk" => {
                let deg = self.units_deg(a);
                let q = joints(a.get("q").unwrap_or(&Value::Null), &self.rig.q(), false, deg)?;
                let t = self.robot.tcp(&q);
                Ok(json!({"q": self.angs(&q), "tip_mm": mm3(t.p), "approach": kin::col(&t.r, 0).map(r3), "links": self.links(&q)}))
            }
            "look" => {
                self.n_look += 1;
                let name = a.get("name").and_then(Value::as_str).map(String::from).unwrap_or_else(|| format!("look{:03}", self.n_look));
                let cams = cam_of(a, "both", true);
                let v = self.view.shoot(&self.rig, &cams, &name)?;
                Ok(json!({"t": r2(self.t), "images": v}))
            }
            "replay" => self.replay(a),
            "sheet" => {
                let files: Vec<PathBuf> = a.get("images").and_then(Value::as_array).map(|v| v.iter().filter_map(|x| x.as_str().map(PathBuf::from)).collect()).unwrap_or_default();
                let out = a.get("out").and_then(Value::as_str).map(PathBuf::from).unwrap_or_else(|| self.view.out.join("sheet.png"));
                let (w, h) = make_sheet(&files, a.get("cols").and_then(Value::as_u64).unwrap_or(4) as usize, a.get("scale").and_then(Value::as_f64).unwrap_or(0.5), &out)?;
                Ok(json!({"png": out, "size": [w, h]}))
            }
            "reset" => {
                self.reset();
                Ok(self.state(a))
            }
            "undo" => {
                let n = a.get("n").and_then(Value::as_u64).unwrap_or(1) as usize;
                if n == 0 || n > self.undo.len() {
                    return Err(format!("{} moves can be undone", self.undo.len()));
                }
                let (s, t, l) = self.undo[self.undo.len() - n].clone();
                self.undo.truncate(self.undo.len() - n);
                (self.cur, self.t) = (s, t);
                self.log.truncate(l);
                self.rig.load(&self.cur);
                Ok(self.state(a))
            }
            "mark" => {
                let n = a.get("name").and_then(Value::as_str).unwrap_or("m").to_string();
                self.marks.insert(n.clone(), (self.cur.clone(), self.t, self.log.len()));
                Ok(json!({"mark": n, "t": r2(self.t)}))
            }
            "restore" => {
                let n = a.get("name").and_then(Value::as_str).unwrap_or("m");
                let (s, t, l) = self.marks.get(n).cloned().ok_or(format!("mark {n} not found"))?;
                self.undo.push((self.cur.clone(), self.t, self.log.len()));
                (self.cur, self.t) = (s, t);
                self.log.truncate(l);
                self.rig.load(&self.cur);
                Ok(self.state(a))
            }
            "export" => {
                let path = a.get("path").and_then(Value::as_str);
                if a.get("run").and_then(Value::as_str) == Some("last") {
                    let r = self.last.as_ref().ok_or("export: no run yet; send a run first")?;
                    if !r.ok {
                        return Err("export: the last run failed; only an OK run can be exported (fix it with solve, run it again, then export)".into());
                    }
                    let rows = [&[r.start.target][..], &r.prog.cmds[..]].concat();
                    return self.export_rows(&rows, path);
                }
                let from = match a.get("from").and_then(Value::as_str) {
                    None | Some("reset") => 0,
                    Some(m) => self.marks.get(m).map(|x| x.2 - 1).ok_or(format!("mark {m} not found"))?,
                };
                self.export_rows(&self.log[from..], path)
            }
            "config" => {
                if let Some(u) = a.get("units").and_then(Value::as_str) {
                    self.deg = u != "rad";
                }
                let deg = self.deg;
                if let Some(v) = a.get("vmax") {
                    self.vmax = joints(v, &self.vmax, false, deg)?;
                }
                if let Some(v) = a.get("amax") {
                    self.amax = joints(v, &self.amax, false, deg)?;
                }
                Ok(json!({"units": if self.deg { "deg" } else { "rad" }, "vmax": self.angs(&self.vmax), "amax": self.angs(&self.amax)}))
            }
            _ => unreachable!(),
        });
        let mut j = r.unwrap_or_else(|e| json!({"ok": false, "error": e}));
        if j.get("ok").is_none() {
            j["ok"] = json!(true);
        }
        j["cmd"] = json!(c);
        j
    }

    /// 집게 기준점 자리 IK(요청 때만): 지금 자세 · 앞 · 뒤(받침 위로 넘김) 씨앗 가운데 지금 자세에서 가장 덜 도는 해
    fn moveto(&mut self, a: &Value) -> Result<Value, String> {
        let p: V3 = a.get("xyz_mm").and_then(|x| serde_json::from_value::<[f64; 3]>(x.clone()).ok()).ok_or("moveto: xyz_mm [x, y, z]")?.map(|x| x / 1000.0);
        let appr = a.get("approach").and_then(|x| serde_json::from_value::<[f64; 3]>(x.clone()).ok());
        let cur = self.cur.target;
        let mut seeds = vec![("current", [cur[0], cur[1], cur[2], cur[3], cur[4]])];
        seeds.extend(self.robot.reach_seeds(p, [-0.3, 0.6, 1.2]));
        let mut best: Option<(&str, [f64; 5], f64, f64)> = None;
        for (n, s) in &seeds {
            let sol = match appr {
                Some(v) => self.robot.tcp_ik(p, v, s),
                None => self.robot.tcp_ik_free(p, s),
            };
            if let Some((q, e)) = sol {
                let cost: f64 = (0..5).map(|j| (q[j] - cur[j]).abs()).sum();
                if best.is_none_or(|b| cost < b.3) {
                    best = Some((n, q, e, cost));
                }
            }
        }
        let Some((seed, q5, err, _)) = best else {
            let sh = self.robot.body_index("shoulder").map_or([0.0; 3], |i| self.robot.frames(&[0.0; 6])[i].p);
            return Err(format!("no IK solution inside the joint limits for that point/approach ({:.0} mm from the shoulder)", kin::norm(kin::sub(p, sh)) * 1000.0));
        };
        let to = [q5[0], q5[1], q5[2], q5[3], q5[4], cur[5]];
        let ik = json!({"q": self.angs(&to), "seed": seed, "err_mm": r1(err * 1000.0), "tip_mm": mm3(self.robot.tcp(&to).p)});
        if a.get("dry").and_then(Value::as_bool) == Some(true) {
            return Ok(json!({"ik": ik}));
        }
        let deg = self.units_deg(a);
        let cmds = self.timed(a, &cur, &to, deg)?;
        let mut j = self.step_run(a, cmds, "moveto")?;
        j["ik"] = ik;
        Ok(j)
    }
}

/// 프로그램 사본에 키 덮어쓰기: {라벨: {q | dq | dq_key | t | dt}}. dq_key = 그 키 값에 더함
fn patch(base: &Value, keys: &Value) -> Result<Value, String> {
    let mut b = base.clone();
    b.as_object_mut().map(|m| {
        m.remove("variants");
        m.remove("sweep");
    });
    let Some(over) = keys.as_object() else { return Ok(b) };
    let ks = b.get_mut("keys").and_then(Value::as_array_mut).ok_or("variants need a keys program")?;
    for (label, ch) in over {
        let k = ks.iter_mut().find(|k| k.get("label").and_then(Value::as_str) == Some(label)).ok_or(format!("no key labelled {label}"))?;
        for (f, v) in ch.as_object().ok_or("variant key change must be an object")? {
            match f.as_str() {
                "dq_key" => {
                    let q = k.get_mut("q").ok_or(format!("{label}: dq_key needs q in the key"))?;
                    for (jn, d) in v.as_object().ok_or("dq_key: {joint: delta}")? {
                        let j = joint_index(jn).ok_or(format!("joint {jn}"))?;
                        let d = d.as_f64().unwrap_or(0.0);
                        match q {
                            Value::Array(arr) => {
                                let x = arr.get(j).and_then(Value::as_f64).ok_or(format!("{label}: q[{j}] missing"))?;
                                arr[j] = json!(x + d);
                            }
                            Value::Object(m) => {
                                let key = m.keys().find(|n| joint_index(n) == Some(j)).cloned().ok_or(format!("{label}: q has no {jn}"))?;
                                let x = m[&key].as_f64().unwrap_or(0.0);
                                m.insert(key, json!(x + d));
                            }
                            _ => return Err("q must be array or object".into()),
                        }
                    }
                }
                "q" => {
                    if let (Some(Value::Array(arr)), Some(m)) = (k.get_mut("q"), v.as_object()) {
                        for (jn, x) in m {
                            let j = joint_index(jn).ok_or(format!("joint {jn}"))?;
                            arr[j] = x.clone();
                        }
                    } else {
                        k["q"] = v.clone();
                    }
                }
                _ => k[f] = v.clone(),
            }
        }
    }
    Ok(b)
}

/// 한 줄(객체 또는 배열) → 답 한 줄
fn line(s: &mut Sess, l: &str, quit: &mut bool) -> Option<String> {
    let l = l.trim();
    if l.is_empty() || l.starts_with('#') {
        return None;
    }
    let v: Value = match serde_json::from_str(l) {
        Ok(v) => v,
        Err(e) => return Some(json!({"ok": false, "error": format!("JSON: {e}")}).to_string()),
    };
    s.refresh_mem();
    let mut one = |a: &Value| -> Value {
        if a.get("cmd").and_then(Value::as_str) == Some("quit") {
            *quit = true;
            return json!({"ok": true, "cmd": "quit"});
        }
        s.cmd(a)
    };
    let out = match &v {
        Value::Array(cs) => {
            let mut out = vec![];
            for a in cs {
                let r = one(a);
                let stop = r.get("ok") == Some(&json!(false)) && a.get("continue_on_error") != Some(&json!(true));
                out.push(r);
                if stop {
                    break;
                }
            }
            json!(out)
        }
        a => one(a),
    };
    Some(out.to_string())
}

/// 집게 각마다 두 물리 패드 사이 틈(rad, m): 물체 없는 장면의 쉬는 자세에서 잰다(팔 자세와 무관). objects · plan pick 이 쓴다
pub fn pad_gaps(robot_xml: &Path) -> Result<Vec<(f64, f64)>, String> {
    let robot = kin::load(robot_xml)?;
    let scene = sim::Scene { q0: sim::REST_Q, objs: vec![], path: "grid".into(), desk: sim::DESK_RECT, look: None, hold: 1, script: Default::default(), desk_rgb: None, arm_rgb: None };
    let model = phys::Model::new(robot_xml, &scene)?;
    let tmp = phys::PhysScene::new(&model, &scene.q0)?;
    let info = Info::new(&tmp.w, &robot, robot_xml, &scene, &model)?;
    drop(tmp);
    let mut r = Rig::new(&model, &info, &scene.q0)?;
    let jm = jaw_model(&mut r, &robot, &scene.q0, robot_xml);
    Ok(jm.table[..jm.n].to_vec())
}

/// 집게 모델 캐시 판: 저장 형식이나 jaw_model 이 바뀌면 올린다
const JAW_CACHE_VER: u64 = 1;

impl JawModel {
    fn to_vec(&self) -> Vec<f64> {
        let j = &self.jaw;
        let mut v = vec![j.thick_f, j.thick_m, j.half_w, j.below, j.len, j.max_open];
        v.extend(j.mov.iter().flatten());
        v.extend(self.table.iter().flat_map(|x| [x.0, x.1]));
        v.push(self.n as f64);
        v.extend(self.c_tcp);
        v.extend([self.mu, self.mu_t, self.tau]);
        v
    }
    fn from_vec(v: &[f64]) -> Option<JawModel> {
        if v.len() != 6 + 32 + 128 + 1 + 3 + 3 {
            return None;
        }
        let mut jm = JawModel::default();
        let j = &mut jm.jaw;
        [j.thick_f, j.thick_m, j.half_w, j.below, j.len, j.max_open] = [v[0], v[1], v[2], v[3], v[4], v[5]];
        for k in 0..16 {
            j.mov[k] = [v[6 + 2 * k], v[7 + 2 * k]];
        }
        for k in 0..64 {
            jm.table[k] = (v[38 + 2 * k], v[39 + 2 * k]);
        }
        jm.n = v[166] as usize;
        jm.c_tcp = [v[167], v[168], v[169]];
        [jm.mu, jm.mu_t, jm.tau] = [v[170], v[171], v[172]];
        (jm.n >= 2 && jm.n <= 64).then_some(jm)
    }
}

/// 집게 모델(jaw_model: 물리 장면에서 잰 턱 크기 · 벌림 표 · 닫는 축)을 cache/jaw_<해시>.json 에서. 해시 = 로봇 MJCF · 서보 매개변수를 넣은
/// 시뮬 로봇 글 · 보정 파일. 없거나 입력이 바뀌었으면 물체 없는 물리 장면을 한 번 열어 재고 써 둔다. 답: (집게 모델, 새로 쟀나)
pub(crate) fn jaw_cached(robot_xml: &Path, calib: &Path, cache: &Path) -> Result<(JawModel, bool), String> {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut eat = |b: &[u8]| {
        for x in b {
            h = (h ^ *x as u64).wrapping_mul(0x100000001b3);
        }
    };
    eat(&JAW_CACHE_VER.to_le_bytes());
    eat(phys::robot_text(robot_xml)?.as_bytes());
    eat(&std::fs::read(calib).unwrap_or_default());
    let file = cache.join(format!("jaw_{h:016x}.json"));
    if let Some(jm) = std::fs::read_to_string(&file).ok().and_then(|t| serde_json::from_str::<Vec<f64>>(&t).ok()).and_then(|v| JawModel::from_vec(&v)) {
        return Ok((jm, false));
    }
    let robot = kin::load(robot_xml)?;
    let scene = sim::Scene { q0: sim::REST_Q, objs: vec![], path: "grid".into(), desk: sim::DESK_RECT, look: None, hold: 1, script: Default::default(), desk_rgb: None, arm_rgb: None };
    let model = phys::Model::new(robot_xml, &scene)?;
    let tmp = phys::PhysScene::new(&model, &scene.q0)?;
    let info = Info::new(&tmp.w, &robot, robot_xml, &scene, &model)?;
    drop(tmp);
    let mut r = Rig::new(&model, &info, &scene.q0)?;
    let jm = jaw_model(&mut r, &robot, &scene.q0, robot_xml);
    std::fs::create_dir_all(cache).map_err(|e| format!("{}: {e}", cache.display()))?;
    let part = cache.join(format!("jaw_{h:016x}.{}.part", std::process::id()));
    std::fs::write(&part, json!(jm.to_vec()).to_string()).and_then(|_| std::fs::rename(&part, &file)).map_err(|e| format!("{}: {e}", file.display()))?;
    Ok((jm, true))
}

/// 장면 물체 하나(놓인 자리 그대로)의 잡기 후보: 기울기마다 `drive grasps`(id = 그 물체, n, tilt_deg) 의 candidates 와 같은 것을 물리 세계 없이,
/// 기울기 차례로 이어 붙여. robot = drive 와 같은 모델(보정 없음), start = IK 씨앗(장면 q 줄). 모양은 한 번만 만든다
/// 집기 후보(기울기마다 가장 나은 n_out 개)와 모든 기울기를 합친 거절 까닭(까닭, 수)
pub(crate) fn grasps_of(o: &sim::MeshObj, robot: &Robot, jm: &JawModel, start: &[f64; 6], n_out: usize, tilts: &[f64]) -> (Vec<Value>, Vec<(String, usize)>) {
    let id3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mesh = Geo::mesh(o.triangles().copied().collect());
    let (c, pieces) = phys::hull_pieces(o);
    let pg = Geo::pieces(c, &pieces);
    let (ms, ps) = rayon::join(|| Shape::new(&mesh), || Shape::new(&pg));
    let mass = phys::mass_of(&o.name, phys::own_extent(o));
    let cur5 = [start[0], start[1], start[2], start[3], start[4]];
    let per: Vec<(Vec<Value>, Vec<(String, usize)>)> = tilts
        .par_iter()
        .map(|t| {
            let (mut scored, why, ..) = score_grasps(&ms, Some((&ps, (id3, [0.0; 3]))), (id3, [0.0; 3]), Some(mass), jm, robot, cur5, Some(*t));
            scored.sort_by(|a, b| a.0.total_cmp(&b.0));
            let out = scored
                .into_iter()
                .take(n_out)
                .enumerate()
                .map(|(k, (_, mut j, _))| {
                    let mut m = serde_json::Map::new();
                    m.insert("id".into(), json!(format!("g{k}")));
                    m.append(j.as_object_mut().unwrap());
                    Value::Object(m)
                })
                .collect();
            (out, why)
        })
        .collect();
    let mut why: Vec<(String, usize)> = vec![];
    for (w, n) in per.iter().flat_map(|p| p.1.iter()) {
        match why.iter_mut().find(|x| &x.0 == w) {
            Some(x) => x.1 += n,
            None => why.push((w.clone(), *n)),
        }
    }
    why.sort_by(|a, b| b.1.cmp(&a.1));
    (per.into_iter().flat_map(|p| p.0).collect(), why)
}

pub fn run(o: &Opt) -> Result<(), String> {
    let robot = kin::load(&o.robot)?;
    let t0 = Instant::now();
    let scene = sim::load_scene(&o.scene)?;
    if o.stream.is_some() || o.view.is_some() {
        gpu::warm_up();
        scene.prefetch_textures();
    }
    let model = phys::Model::new(&o.robot, &scene)?;
    let tmp = phys::PhysScene::new(&model, &scene.q0)?;
    let mut info = Info::new(&tmp.w, &robot, &o.robot, &scene, &model)?;
    drop(tmp);
    if let Some(j) = (0..6).find(|&j| scene.q0[j] < info.range[j].0 || scene.q0[j] > info.range[j].1) {
        return Err(format!("{}: start pose {} = {:.1}° is outside its limits [{:.1}, {:.1}]°; fix the scene's q line or drop it (rest pose)", o.scene.display(), SHORT[j], scene.q0[j].to_degrees(), info.range[j].0.to_degrees(), info.range[j].1.to_degrees()));
    }
    // 물: 장면 `liquid <물체> <수> [반지름 mm]` 이면 그 그릇을 채우고 가라앉힌 상태가 처음 상태
    if let Some((src, n, r)) = liquid::spec(&o.scene)? {
        if src >= scene.objs.len() {
            return Err(format!("liquid: no object {src}"));
        }
        let meshes: Vec<Vec<[V3; 3]>> = scene.objs.iter().map(|m| m.triangles().copied().collect()).collect();
        let l = liquid::Liquid::new(src, n, r, kin::DESK_Z, scene.desk, &meshes);
        info.liq0 = l.fill(&info.geo[src].ms, scene.objs.len())?;
        info.liq = Some(l);
    }
    let jm = {
        let mut r = Rig::new(&model, &info, &scene.q0)?;
        jaw_model(&mut r, &robot, &scene.q0, &o.robot)
    };
    info.jaw = jm;
    let mut rig = Rig::new(&model, &info, &scene.q0)?;
    rig.ps.w.forward();
    let rest: Vec<(V3, M3)> = (0..info.obj_body.len()).map(|i| rig.obj_pose(i)).collect();
    let reset_snap = rig.snap(scene.q0);
    let mem = match &o.memory {
        Some(d) => load_memory(d, o.floor_z, &rest)?,
        None => vec![],
    };
    // --view: 뷰어를 띄우고 장면 훑기(모델 깊이, 지도 · 물체)를 먼저 부은 뒤 그 입력을 생중계 통로로
    let mut viewer = None;
    let mut liquid_file = None;
    let stream = match (o.view, &o.stream) {
        (Some(port), _) => {
            let stem = o.scene.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            let mem = PathBuf::from("data/memory").join(format!("drive_{stem}"));
            let (od, mut sink, log, log_path) = crate::view::viewer(port, &mem)?;
            eprintln!("drive: viewer http://127.0.0.1:{port}/ (memory {} · log {}), streaming the scene sweep …", mem.display(), log_path.display());
            // 물은 훑기 전부터: 찬 컵이 처음부터 보이게
            if let Some(l) = &info.liq {
                let f = mem.join("liquid.json");
                write_liquid(&f, 0.0, l.r, &info.liq0);
                liquid_file = Some(f);
            }
            crate::view::pour(&o.scene, crate::depth::DEFAULT, &o.robot, &[], &mut sink, &log)?;
            viewer = Some(od);
            Some(Writer::new("ondevice", Some(pipe_file(sink)), 4, true)?)
        }
        (None, Some(s)) => Some(Writer::new(s, crate::stdout_file(s), 4, true)?),
        (None, None) => None,
    };
    let view = View { robot: robot.clone(), robot_xml: o.robot.clone(), scene: &scene, rd: None, grip_mask: grip::Grip::open(&robot, &o.robot), stream, stream_speed: o.stream_speed, stream_t0: None, seq: 0, out: o.out.clone(), liquid_file };
    let mut s = Sess {
        robot,
        model: &model,
        info: &info,
        scene: &scene,
        rig,
        view,
        cur: reset_snap.clone(),
        t: 0.0,
        rest,
        reset_snap,
        log: vec![],
        undo: vec![],
        marks: BTreeMap::new(),
        last: None,
        deg: true,
        vmax: [VMAX; 6],
        amax: [AMAX; 6],
        n_look: 0,
        n_film: 0,
        phys_sim: 0.0,
        phys_wall: 0.0,
        mem,
        mem_dir: o.memory.clone(),
        mem_floor: o.floor_z,
        mem_stamp: o.memory.as_ref().and_then(|d| view_stamp(d)),
        grasps: vec![],
    };
    s.reset();
    eprintln!("drive: {} · {} objects · ready in {:.1} s", o.scene.display(), scene.objs.len(), t0.elapsed().as_secs_f64());
    if let Some(p) = &o.run {
        let t = std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
        let mut quit = false;
        let mut failed = false;
        if let Some(a) = line(&mut s, &t.replace(['\r', '\n'], " "), &mut quit) {
            println!("{a}");
            failed = !answer_ok(&a);
        }
        if failed && s.view.stream.is_none() {
            std::process::exit(1);
        }
        if s.view.stream.is_some() && s.last.is_some() {
            s.replay(&json!({"stream": true}))?;
        }
        return finish(&mut s, viewer);
    }
    let mut quit = false;
    match o.port {
        None => {
            if o.stream.as_deref() == Some("-") {
                return Err("stdin session answers on stdout: use --port with --stream -, or --stream <file>".into());
            }
            let stdin = std::io::stdin();
            let mut out = std::io::stdout();
            for l in stdin.lock().lines() {
                let l = l.map_err(|e| e.to_string())?;
                if let Some(a) = line(&mut s, &l, &mut quit) {
                    let _ = writeln!(out, "{a}");
                    let _ = out.flush();
                }
                if quit {
                    break;
                }
            }
        }
        Some(port) => {
            let ls = std::net::TcpListener::bind(("127.0.0.1", port)).map_err(|e| format!("127.0.0.1:{port}: {e}"))?;
            eprintln!("drive: listening on 127.0.0.1:{port} (pam-arm drive-send {port} '<json>')");
            for c in ls.incoming() {
                let Ok(c) = c else { continue };
                let Ok(mut w) = c.try_clone() else { continue };
                for l in std::io::BufReader::new(c).lines() {
                    let Ok(l) = l else { break };
                    if let Some(a) = line(&mut s, &l, &mut quit) {
                        if writeln!(w, "{a}").is_err() {
                            break;
                        }
                    }
                    if quit {
                        break;
                    }
                }
                if quit {
                    break;
                }
            }
        }
    }
    finish(&mut s, viewer)
}

/// 생중계를 닫고, 뷰어를 띄웠으면 그 프로세스가 끝날 때까지(Ctrl-C) 기다린다
fn finish(s: &mut Sess, viewer: Option<std::process::Child>) -> Result<(), String> {
    if let Some(mut w) = s.view.stream.take() {
        w.close();
    }
    if let Some(mut od) = viewer {
        eprintln!("drive: input done, the viewer stays up (Ctrl-C ends it)");
        od.wait().map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// 자식 표준 입력 → 파일(스트림 Writer 가 쓰는 꼴)
fn pipe_file(p: std::process::ChildStdin) -> std::fs::File {
    #[cfg(windows)]
    return std::fs::File::from(std::os::windows::io::OwnedHandle::from(p));
    #[cfg(unix)]
    return std::fs::File::from(std::os::fd::OwnedFd::from(p));
}

/// 답 한 줄(객체 또는 배열)이 모두 ok 인가
fn answer_ok(a: &str) -> bool {
    match serde_json::from_str::<Value>(a) {
        Ok(Value::Array(v)) => v.iter().all(|x| x["ok"] != json!(false)),
        Ok(v) => v["ok"] != json!(false),
        Err(_) => false,
    }
}

/// pam-arm drive-send <port> [<json> | @<파일> | -]: 보내고 답을 한 줄 JSON 으로 찍는다. 답 가운데 ok:false 가 있으면 끝 코드 1.
/// 파일 · 표준 입력이 JSON 하나면 한 줄로, 아니면 줄마다 보낸다
pub fn send(v: &[String]) -> Result<(), String> {
    let port: u16 = v.get(1).and_then(|x| x.parse().ok()).ok_or("drive-send <port> <json|@file|->")?;
    let arg = v.get(2).cloned().unwrap_or_else(|| "-".into());
    let text = if arg == "-" {
        let mut s = String::new();
        std::io::Read::read_to_string(&mut std::io::stdin(), &mut s).map_err(|e| e.to_string())?;
        s
    } else if let Some(p) = arg.strip_prefix('@') {
        std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?
    } else {
        arg
    };
    let lines: Vec<String> = match serde_json::from_str::<Value>(&text) {
        Ok(v) => vec![v.to_string()],
        Err(_) => text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).map(String::from).collect(),
    };
    let c = std::net::TcpStream::connect(("127.0.0.1", port)).map_err(|e| format!("127.0.0.1:{port}: {e} (is `pam-arm drive <scene> --port {port}` running?)"))?;
    let mut w = c.try_clone().map_err(|e| e.to_string())?;
    let mut r = std::io::BufReader::new(c);
    let mut all_ok = true;
    for l in &lines {
        writeln!(w, "{l}").map_err(|e| e.to_string())?;
        let mut a = String::new();
        r.read_line(&mut a).map_err(|e| e.to_string())?;
        print!("{a}");
        all_ok &= answer_ok(&a);
    }
    if !all_ok {
        let _ = std::io::stdout().flush();
        std::process::exit(1);
    }
    Ok(())
}
