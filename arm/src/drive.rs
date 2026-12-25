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
//!
//! 모듈: table(세계 표) · rig(물리 세계) · prog(관절 프로그램) · exec(돌리기 · 보고) · grasp(쥘 자리) · draw(그리기 · 생중계) · sess(세션 명령) ·
//! fast(짧은 보고 · solve · draft) · geom(물체 생김새) · liquid(물). 이 파일은 도움말 · 상수 · 인자 · 세션 열기(`run`) · `drive-send`.
mod draw;
mod exec;
mod fast;
pub(crate) mod geom;
mod grasp;
mod liquid;
mod prog;
mod rig;
mod sess;
mod table;

use crate::{act, grip, held, phys, sim};
use draw::*;
use exec::*;
use geom::{Geo, Jaw, Pinch, Shape};
pub use geom::{GRIP_MARGIN, margin_for};
use grasp::*;
pub use grasp::pad_gaps;
pub(crate) use grasp::{grasps_of, jaw_cached};
use prog::*;
use rig::*;
use sess::*;
pub(crate) use table::name_of;
use table::*;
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
/// 닿음 판정(실물 팔처럼 집게 각만으로): 명령보다 이만큼(rad, 1°) 넘게 열린 채 STALL_N 명령(0.1 s) 동안 STALL_MOVE(rad, 0.5°) 안으로만 움직임.
/// 닫기 시작한 뒤 motion::MOVED 만큼은 움직였어야 한다: 막 출발하는 집게는 닿은 것이 아니다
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

pub(crate) fn r1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}
pub(crate) fn r2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}
pub(crate) fn r3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}
pub(crate) fn mm3(p: V3) -> [f64; 3] {
    p.map(|x| r1(x * 1000.0))
}
fn d1(x: f64) -> f64 {
    r1(x.to_degrees())
}
fn degs(q: &[f64; 6]) -> [f64; 6] {
    q.map(d1)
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
