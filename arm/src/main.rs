//! pam-arm: 팔 입력 → 온디바이스 장면 스트림(MMF1, `slam::stream`).
//!
//! 장면마다 손목 카메라 사진, 그 순간의 관절값으로 구한 카메라 자세(FK, OpenCV 카메라 → 팔 받침 세계), 내부 파라미터, 깊이를 보낸다.
//! 받는 쪽은 바뀌지 않은 온디바이스 물체 기억 · 뷰어다:
//!
//! ```text
//! pam-arm --replay <기록> --depth cam | ondevice --stream - --max-depth 1.2 --out data/memory/desk --serve "8092 ..."
//! pam-arm --live --arm 192.168.219.106:7755 --depth <공급자> | ondevice --stream - ...   (--arm 바탕 주소: 상태 = 포트, 카메라 = +1; 쌍둥이 팔은 127.0.0.1:17755)
//! pam-arm --sim arm/scenes/desk.txt --out - | ondevice --stream - --floor-z -0.015 ...   (시뮬: 모델 깊이, --depth gt 면 정답 깊이)
//! pam-arm view arm/scenes/pick.txt --pick 0   (시뮬 훑기 + 집기를 ondevice 뷰어 8092 에 바로 띄움)
//! ```
//!
//! 세계 좌표 = 팔 받침(MJCF 세계: x 앞, y 왼쪽, z 위). 위치 추적 대신 FK 라 지도 보정 · 그래프 블록은 보내지 않는다.
mod act;
mod apart;
mod around;
mod bench;
mod calib;
mod calib_depth;
mod camera;
mod check;
mod choose;
mod da3;
mod depth;
mod drive;
mod dynamics;
mod eval;
mod export;
mod forget;
mod grip;
mod held;
mod live;
mod models;
mod motion;
mod movebench;
mod moveto;
mod moved;
mod carried;
mod objbench;
mod phys;
mod posebench;
mod quality;
mod look;
mod rl;
mod rlbench;
mod rlgrasp;
mod rlpick;
mod rscam;
mod scan;
mod servo;
mod shadow;
mod shapecheck;
mod sysid;
mod trial;
mod twin;
mod view;
mod seq;
mod sim;
mod source;

use slam::stream::{OutFrame, Writer};
use std::path::{Path, PathBuf};

struct Args {
    replay: Vec<PathBuf>,
    /// --live: 팔 서버 주소(--arm, 기본 실물)
    live: Option<source::ArmAddr>,
    sim: Option<PathBuf>,
    sim_save: Option<PathBuf>,
    /// --sim 에서 이 물체(장면 순서 번호)를 물리로 집는 장면을 보낸다
    pick: Option<u64>,
    /// --pick-at: 쥘 자리(물체 가운데에서 긴 축을 따라 mm)
    pick_at: f64,
    robot: PathBuf,
    calib: Option<PathBuf>,
    /// --memory: 이 지도의 물체로 그림자 물리를 돌린다(--live)
    memory: Option<PathBuf>,
    depth: String,
    out: String,
    every: usize,
}

/// 제 도움말이 따로 있는 명령
const HELPS: [&str; 11] = ["posebench", "drive", "move", "rest", "sweep", "touch", "grip-cal", "look", "rl", "seq", "live"];
/// 도움말만 물었나: 제 도움말이 없는 명령에 --help 를 붙이면 servo 는 그것을 포트로 받고 camera · scan · view 는 그대로 켜졌다
fn asks_help(v: &[String]) -> bool {
    v.iter().any(|a| a == "--help" || a == "-h") && !v.first().is_some_and(|c| HELPS.contains(&c.as_str()))
}

fn usage() -> ! {
    eprintln!(
        "pam-arm drive <장면> [--port N] [--stream <파일|->] [--run <프로그램>]   (관절 수준 시뮬, pam-arm drive --help)
         pam-arm objects <기억 폴더 | 장면> [--floor-z m]
         pam-arm plan pick <기억 폴더 | 장면> <id> [--scene <장면>] [--shots <폴더>] [--at mm] [--floor-z m]
         pam-arm plan score <장면> <계획 JSON>   (plan pick 이 낸 계획을 기본 세계 · 섭동 세계에서 다시 판정)
         pam-arm check <장면> <기억 폴더> [--floor-z m] [--dets <검출 기록>]
         pam-arm bench <장면.txt> <기억 폴더> [--floor-z m]   (물체 기억 벤치: IoU · P/R/F1 · mAP · 위치 AP · 크기 %)
         pam-arm movebench <계획.txt> [--map off|on] [--dry]   (팔이 직접 물체를 옮기고 지도를 채점)
         pam-arm posebench [<장면.txt>...] [--worlds <n>] [--save <폴더>] [--moved <폴더>] [--out <json>]   (집고 옮기고 놓는 동안 지도가 말하는 자세를 정답과 견줌, docs/posebench.md)
         pam-arm moved <대본 장면> <기억 폴더> [<끝 장면>]
         pam-arm carried <녹화.mmf> <기억 폴더>... [--json <파일>]   (팔이 옮긴 물체마다 지도의 자리 · 높이 · 유령 · 번호 · 이름)
         pam-arm shadow <지도 폴더> <servo_trace>... [--put O<번호> <x mm> <y mm>] [--id <번호>]   (기록의 관절값을 지도의 물리에서 따라가 물체가 놓인 자리를 냄)
         pam-arm depth-bench <폴더>... [--depth <공급자>] [--every N] [--note 글]
         pam-arm sim-export <장면> <폴더>
         pam-arm scan <장면> [--name N] [--depth <제공자>] [--ports 모델,정답] [--vox 칸 m] [--then <장면 B> [--then-part a:b]] [--pass <메쉬> [--pass-part a:b] [--pass-line x0,y0:x1,y1 [--pass-yaw rad]]] [--hold n] [--loops n] [--restart-at 장] [--exit]
         pam-arm calib <기록 폴더 | 장면.txt>... | --live [--arm host:port] [--secs 180] [--out <json>]
         pam-arm move <O번호|이름|x y> --to <x mm> <y mm> [--yaw <도>] [--grip <x> <y>] [--tries n] [--then …] [--mem <기억 폴더>] [--arm host:port] [--go]   (실물: 지도의 물체를 다른 자리로. --go 없으면 계획 · 충돌 검사만. docs/agent-cli.md)
         pam-arm look <O번호|이름|x y> [--on <물체>] [--mem <기억 폴더>] [--arm host:port] [--go]   (실물: 물체를 다시 보고 지금 자리를 답함. 이미 잘 보이면 안 움직임)
         pam-arm sweep [--mem <기억 폴더>] [--arm host:port] [--go]   (실물: 책상을 훑어보고 쉬는 자세로. --go 없으면 충돌 검사만)
         pam-arm seq \"pick O3; place 220 60; push 250 0 30 to 300 0 30\" [--mem <기억 폴더>] [--arm host:port] [--go]   (여러 동작을 한 번에 받아 이어 함)
         pam-arm rl on focus|pick|place <O번호|이름|x y> [--on <물체>] [--go] | off | back | status | bench   (학습한 정책을 켜고 끔: 보기 · 집기 · 다른 물체 위에 놓기. docs/rl.md)
         pam-arm rest [--arm host:port]  ·  pam-arm grip-cal [--arm host:port]  ·  pam-arm touch <x> <y> [--go]   (실물이 움직임: 쉬는 자세로 가서 토크 끔 · 집게 빈손 닫힘 재기. pam-arm move --help)
         pam-arm models [check [--remote] | fetch [--optional] [--only <글,…>] [--to <폴더>] [--src <체크포인트>] | ls <체크포인트>]   (모델 · 팔 메쉬 · 시뮬 물체 확인 · 받기, docs/setup.md)
         pam-arm live [--arm host:port] [--port 8092] [--out <기억 폴더>] [-- <ondevice 인자>]   (실물 팔 실시간 책상 지도 + 뷰어 한 명령)
         pam-arm servo <직렬 포트> [--log <파일>] [--acc <0-254>]  ·  pam-arm camera [--lib <realsense2>] [--check]   (실물 팔 서버 127.0.0.1:7755 · 7756 · 7757)
         pam-arm twin <장면.txt> [--arm host:port] [--robot <MJCF>] [--calib <json>] [--log <파일>]   (쌍둥이 팔 서버, 기본 127.0.0.1:17755 · 17756 · 17757)
         pam-arm sysid record-plan | send | fit <기록>... | check <기록>... | synth   (서보 모델 맞추기, docs/sysid.md)
         pam-arm quality <장면> <기억 폴더> [--floor-z m] [--robot <MJCF>] [--depth-eval <json>]
         pam-arm view <장면> [--pick <id> [--pick-at mm]] [--depth <공급자>] [--port 8092] [--out <기억 폴더>] [--robot <MJCF>]
\n         pam-arm (--replay <기록>... | --live [--arm host:port] | --sim <장면> [--pick <id> [--pick-at mm]] [--sim-save <폴더>]) [--robot <MJCF>] [--calib <json>]\n\
         \x20       [--depth none|gt|cam|da3:<safetensors>[#raw|#scale]] [--out -|<파일>] [--every N]   (--sim 깊이 기본 = 모델 깊이)"
    );
    std::process::exit(2)
}

fn args() -> Args {
    let mut a = Args {
        replay: vec![],
        live: None,
        sim: None,
        sim_save: None,
        pick: None,
        pick_at: 0.0,
        robot: kin::robot_xml(),
        calib: None,
        memory: None,
        depth: "none".into(),
        out: "-".into(),
        every: 1,
    };
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    let next = |i: &mut usize| -> String {
        *i += 1;
        v.get(*i).cloned().unwrap_or_else(|| usage())
    };
    while i < v.len() {
        match v[i].as_str() {
            "--replay" => a.replay.push(next(&mut i).into()),
            "--live" => a.live = Some(source::ArmAddr::from_args(&v, source::REAL_ARM).unwrap_or_else(|e| fail(&e))),
            "--arm" => i += 1,
            "--sim" => a.sim = Some(next(&mut i).into()),
            "--sim-save" => a.sim_save = Some(next(&mut i).into()),
            "--pick" => a.pick = Some(next(&mut i).parse::<u64>().unwrap_or_else(|_| usage())),
            "--pick-at" => a.pick_at = next(&mut i).parse::<f64>().unwrap_or_else(|_| usage()),
            "--robot" => a.robot = next(&mut i).into(),
            "--calib" => a.calib = Some(next(&mut i).into()),
            "--memory" => a.memory = Some(next(&mut i).into()),
            "--depth" => a.depth = next(&mut i),
            "--out" => a.out = next(&mut i),
            "--every" => a.every = next(&mut i).parse::<usize>().unwrap_or_else(|_| usage()).max(1),
            _ => usage(),
        }
        i += 1;
    }
    if [!a.replay.is_empty(), a.live.is_some(), a.sim.is_some()].iter().filter(|x| **x).count() != 1 {
        usage();
    }
    // 깊이 기본: 시뮬은 모델 깊이(depth::DEFAULT, 정답 깊이는 --depth gt), 기록 · 실물 입력은 없음(none)
    if a.sim.is_some() && !v.iter().any(|x| x == "--depth") {
        a.depth = depth::DEFAULT.into();
    }
    a
}

/// MuJoCo 카메라(x 오른쪽, y 위, z 뒤) → OpenCV 카메라(x 오른쪽, y 아래, z 앞): 둘째 · 셋째 열 부호를 바꾼 3×4 행 우선
fn opencv_pose(c: &kin::Pose) -> [f64; 12] {
    let r = &c.r;
    [
        r[0][0], -r[0][1], -r[0][2], c.p[0], //
        r[1][0], -r[1][1], -r[1][2], c.p[1], //
        r[2][0], -r[2][1], -r[2][2], c.p[2],
    ]
}

/// 스트림에 싣는 관절값: 관절 영점 보정을 더한 각(뷰어 팔 모델이 보정 없이 이 값으로 그리면 카메라 FK 와 같은 자세)
fn stream_joints(robot: &kin::Robot, q: &[f64; 6]) -> Vec<f32> {
    (0..6).map(|i| (q[i] + robot.joint_offset[i]) as f32).collect()
}

/// 장면 하나를 OutFrame 으로: 사진 풀기 · FK 자세 · 내부 파라미터 · 깊이(mm, u16) · 쥔 물체(집게 각 · 부하로 판정, 그 화소는 깊이에서 지움)
#[allow(clippy::too_many_arguments)]
fn frame(robot: &kin::Robot, grip: Option<&grip::Grip>, hold: &mut held::RealTracker, dp: &mut depth::Provider, seq: u64, t: f64, jpg: &[u8], name: &str, q: &[f64; 6], jaw: source::Jaw) -> Result<OutFrame, String> {
    let img = image::load_from_memory(jpg).map_err(|e| format!("{name}: {e}"))?.to_rgb8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    // 보정한 내부 파라미터는 그 가로세로비의 사진에만 맞는다(잘라 낸 화면이면 주점 · 화각이 다름)
    if let Some(k) = &robot.cam_k {
        if w * k.h != h * k.w {
            return Err(format!("{name}: 사진 {w}×{h} 은 보정({}×{})과 가로세로비가 달라 쓰지 않음(카메라 서버를 --width {} --height {} 로)", k.w, k.h, k.w, k.h));
        }
    }
    let cam = robot.camera(q);
    let intr = robot.intrinsics(w, h);
    let rgb = img.into_raw();
    let mut d = dp.depth(&rgb, w, h, name, &cam, &intr)?;
    if let (Some(g), Some(mm)) = (grip, d.as_mut()) {
        g.clear(robot, q, &intr, mm);
    }
    let hd = hold.update(t, q, &jaw, &cam, &robot.tcp(q));
    if let (Some(hd), Some(mm)) = (&hd, d.as_mut()) {
        hd.clear(&intr, mm);
    }
    let mut f = OutFrame {
        seq,
        t,
        pose: opencv_pose(&cam),
        // kin::Intr 는 화소 중심이 u + 0.5, 스트림(OpenCV)은 u
        fx: intr.f,
        fy: intr.fy,
        cx: intr.cx - 0.5,
        cy: intr.cy - 0.5,
        width: w as u32,
        height: h as u32,
        color: rgb,
        color_is_rgb: true,
        // FK 자세는 중력(받침 z 위)에 맞춰져 있다: 받는 쪽은 수평 합의 없이 그대로 쓴다
        flags: slam::stream::GRAVITY,
        joints: stream_joints(robot, q),
        grasp: hd.map(|h| h.grasp),
        // 집게 화소 비트: 받는 쪽이 집게(손목 카메라에 늘 보이는 턱)에 그려진 분할 마스크를 물체로 넣지 않게
        self_mask: grip.map(|g| g.bits(robot, q, &intr)).unwrap_or_default(),
        ..Default::default()
    };
    // 쥔 물체 번호가 기억 물체 번호(hold_id)면 받는 쪽에 알림
    if f.grasp.is_some_and(|g| g.id != slam::stream::GRASP_ANY) {
        f.flags |= slam::stream::GRASP_MEM_ID;
    }
    if let Some(mm) = d {
        f.flags |= dp.stream_flag();
        f.depth_per_m = 1000.0;
        f.depth = mm.into();
    }
    Ok(f)
}

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    match v.first().map(String::as_str) {
        _ if !asks_help(&v) => {}
        Some("twin") => return println!("{}", twin::HELP),
        Some("sysid") => return println!("{}", sysid::HELP),
        _ => usage(),
    }
    // pam-arm drive <장면> … · pam-arm drive-send <port> …: 관절 수준 시뮬 세션(drive.rs)
    if v.first().map(String::as_str) == Some("drive") {
        let o = drive::parse(&v, kin::robot_xml()).unwrap_or_else(|| {
            eprintln!("{}", drive::HELP);
            std::process::exit(2)
        });
        drive::run(&o).unwrap_or_else(|e| fail(&e));
        return;
    }
    if v.first().map(String::as_str) == Some("drive-send") {
        drive::send(&v).unwrap_or_else(|e| fail(&e));
        return;
    }
    // pam-arm check <장면> <기억 폴더> [--floor-z m] [--dets <검출 기록>]
    if v.first().map(String::as_str) == Some("check") {
        let (Some(sc), Some(mem)) = (v.get(1), v.get(2)) else { usage() };
        let fz = v.iter().position(|x| x == "--floor-z").and_then(|i| v.get(i + 1)).and_then(|x| x.parse().ok()).unwrap_or(kin::DESK_Z);
        let dets = v.iter().position(|x| x == "--dets").and_then(|i| v.get(i + 1)).map(Path::new);
        let j = check::run(Path::new(sc), Path::new(mem), fz, dets).unwrap_or_else(|e| fail(&e));
        check::print(&j);
        let _ = std::fs::write(Path::new(mem).join("check.json"), serde_json::to_string_pretty(&j).unwrap());
        return;
    }
    // pam-arm bench <장면.txt> <기억 폴더> [--floor-z m]: 물체 기억 벤치(objbench.rs), 결과 <기억>/bench.json
    if v.first().map(String::as_str) == Some("bench") {
        let (Some(sc), Some(mem)) = (v.get(1), v.get(2)) else { usage() };
        let fz = v.iter().position(|x| x == "--floor-z").and_then(|i| v.get(i + 1)).and_then(|x| x.parse().ok()).unwrap_or(kin::DESK_Z);
        let j = objbench::run(Path::new(sc), Path::new(mem), fz).unwrap_or_else(|e| fail(&e));
        objbench::print(&j);
        let _ = std::fs::write(Path::new(mem).join("bench.json"), serde_json::to_string_pretty(&j).unwrap());
        return;
    }
    // pam-arm moved <대본 장면> <기억 폴더> [<끝 장면>]: 옮김 판정표(moved.json)를 다시 냄(끝 장면 기본 = 대본 장면)
    if v.first().map(String::as_str) == Some("moved") {
        let (Some(sc), Some(mem)) = (v.get(1), v.get(2)) else { usage() };
        let s = sim::load_scene(Path::new(sc)).unwrap_or_else(|e| fail(&e));
        let j = moved::run(&s, Path::new(v.get(3).unwrap_or(sc)), Path::new(mem)).unwrap_or_else(|e| fail(&e));
        moved::print(&j);
        let _ = std::fs::write(Path::new(mem).join("moved.json"), serde_json::to_string_pretty(&j).unwrap());
        return;
    }
    // pam-arm carried <녹화.mmf> <기억 폴더>...: 팔이 옮긴 물체마다 지도의 자리 · 높이 · 유령 · 번호 · 이름을 녹화의 깊이와 견줌(carried.rs)
    if v.first().map(String::as_str) == Some("carried") {
        carried::run(&v).unwrap_or_else(|e| fail(&e));
        return;
    }
    // pam-arm posebench: 옮긴 물체의 자세를 처음부터 끝까지 정답과 견줌(posebench.rs)
    if v.first().map(String::as_str) == Some("posebench") {
        posebench::run(&v).unwrap_or_else(|e| fail(&e));
        return;
    }
    // pam-arm shadow <지도 폴더> <servo_trace>...: 읽은 관절값을 지도의 물리에서 따라가 물체가 놓인 자리를 냄(shadow.rs)
    if v.first().map(String::as_str) == Some("shadow") {
        shadow::run(&v).unwrap_or_else(|e| fail(&e));
        return;
    }
    // pam-arm movebench <계획.txt> [--map off|on]: 팔이 직접 물체를 옮기고 그 앞뒤 지도를 채점(movebench.rs)
    if v.first().map(String::as_str) == Some("movebench") {
        movebench::run(&v).unwrap_or_else(|e| fail(&e));
        return;
    }
    // pam-arm depth-bench <폴더>... [--depth <공급자>] [--every N] [--note 글]
    if v.first().map(String::as_str) == Some("depth-bench") {
        let o = bench::parse(&v).unwrap_or_else(|| usage());
        let j = bench::run(&o).unwrap_or_else(|e| fail(&e));
        bench::print(&j);
        return;
    }
    // pam-arm sim-export <장면> <폴더> [--robot <MJCF>]
    if v.first().map(String::as_str) == Some("sim-export") {
        let (Some(sc), Some(out)) = (v.get(1), v.get(2)) else { usage() };
        let robot = v.iter().position(|x| x == "--robot").and_then(|i| v.get(i + 1)).map(PathBuf::from).unwrap_or_else(|| kin::robot_xml());
        let n = export::run(Path::new(sc), Path::new(out), &robot).unwrap_or_else(|e| fail(&e));
        eprintln!("내보냄: 장면 {n} 장 → {out}");
        return;
    }
    // pam-arm move <물체> --to <x mm> <y mm> [--go] · pam-arm rest: 지도의 물체를 다른 자리로(moveto.rs)
    if v.first().map(String::as_str) == Some("move") {
        std::process::exit(moveto::run(&v, calib::real_xml()));
    }
    // pam-arm sweep [--go]: 책상을 한 번 훑어보고 쉬는 자세로
    if v.first().map(String::as_str) == Some("sweep") {
        std::process::exit(moveto::sweep(&v, &calib::real_xml()));
    }
    if v.first().map(String::as_str) == Some("rest") {
        moveto::rest(&v).unwrap_or_else(|e| fail(&e));
        return;
    }
    // pam-arm look <물체> [--go]: 손목 카메라로 물체를 다시 보고 지금 자리를 답함(look.rs)
    if v.first().map(String::as_str) == Some("look") {
        std::process::exit(look::run(&v, &calib::real_xml()));
    }
    // pam-arm rl on <정책> <물체> [--go] | off | status: 강화학습 정책 켜고 끄기(rl.rs)
    if v.first().map(String::as_str) == Some("rl") {
        std::process::exit(rl::run(&v, &calib::real_xml()));
    }
    // pam-arm seq "<단계>; …" [--go]: 순서를 한 번에 받아 이어 한다(seq.rs)
    if v.first().map(String::as_str) == Some("seq") {
        std::process::exit(seq::run(&v, &calib::real_xml()));
    }
    // pam-arm grip-cal: 위에서 빈손으로 집게를 닫아 빈손 닫힘 틱을 잼(held::GRIP_EMPTY_FILE)
    if v.first().map(String::as_str) == Some("grip-cal") {
        moveto::grip_cal(&v).unwrap_or_else(|e| fail(&e));
        return;
    }
    // pam-arm touch <x mm> <y mm> [--go]: 빈 책상에 손끝을 한 번 대어 높이를 잼
    if v.first().map(String::as_str) == Some("touch") {
        moveto::touch(&v).unwrap_or_else(|e| fail(&e));
        return;
    }
    // pam-arm twin <장면> [--arm host:port] [--robot <MJCF>] [--calib <json>] [--log <파일>]: 쌍둥이 팔 서버(twin.rs)
    if v.first().map(String::as_str) == Some("twin") {
        twin::run(&v, calib::real_xml()).unwrap_or_else(|e| fail(&e));
        return;
    }
    // pam-arm live [--arm host:port] [--port 8092] [--out <기억 폴더>] [-- <ondevice 인자>]: 실물 팔 실시간 책상 지도 한 명령(live.rs)
    if v.first().map(String::as_str) == Some("live") {
        live::run(&v).unwrap_or_else(|e| fail(&e));
        return;
    }
    // pam-arm models [check | fetch | ls]: 기본 파이프라인 · 팔 · 시뮬 파일 확인 · 받기(models/)
    if v.first().map(String::as_str) == Some("models") {
        models::run(&v).unwrap_or_else(|e| fail(&e));
        return;
    }
    // pam-arm camera [--lib <realsense2>] [--check]: 손목 D435 카메라 서버(7756, rscam.rs)
    if v.first().map(String::as_str) == Some("camera") {
        rscam::run(&v).unwrap_or_else(|e| fail(&e));
        return;
    }
    // pam-arm servo <직렬 포트> [--log <파일>]: 실물 서보 서버(7755 상태 · 7757 동작, servo.rs)
    if v.first().map(String::as_str) == Some("servo") {
        servo::run(&v).unwrap_or_else(|e| fail(&e));
        return;
    }
    // pam-arm sysid record-plan | fit | check | synth: 서보 모델을 실물 팔 기록에 맞춤(sysid.rs, docs/sysid.md)
    if v.first().map(String::as_str) == Some("sysid") {
        let robot = v.iter().position(|x| x == "--robot").and_then(|i| v.get(i + 1)).map(PathBuf::from).unwrap_or_else(|| kin::robot_xml());
        sysid::run(&v, &robot).unwrap_or_else(|e| fail(&e));
        return;
    }
    // pam-arm view <장면> [--pick <id> [--pick-at mm]] [--depth <공급자>] [--port 8092] [--out <기억 폴더>]
    if v.first().map(String::as_str) == Some("view") {
        let o = view::parse(&v, kin::robot_xml()).unwrap_or_else(|| usage());
        view::run(&o).unwrap_or_else(|e| fail(&e));
        return;
    }
    // pam-arm calib <기록 | 장면>... | --live [--arm host:port]: 손목 카메라 보정(calib.rs)
    if v.first().map(String::as_str) == Some("calib") {
        calib::run(&v, kin::robot_xml()).unwrap_or_else(|e| fail(&e));
        return;
    }
    // pam-arm scan <장면> [--name N] [--depth <제공자>] [--ports 모델,정답] [--vox 칸 m] [--robot <MJCF>] [--loops n] [--restart-at 장] [--exit]
    if v.first().map(String::as_str) == Some("scan") {
        let o = scan::parse(&v, kin::robot_xml()).unwrap_or_else(|| usage());
        scan::run(&o).unwrap_or_else(|e| fail(&e));
        return;
    }
    // pam-arm quality <장면> <기억 폴더> [--floor-z m] [--robot <MJCF>] [--depth-eval <json>]
    if v.first().map(String::as_str) == Some("quality") {
        let (Some(sc), Some(mem)) = (v.get(1), v.get(2)) else { usage() };
        let opt = |k: &str| v.iter().position(|x| x == k).and_then(|i| v.get(i + 1)).cloned();
        let fz = opt("--floor-z").and_then(|x| x.parse().ok()).unwrap_or(kin::DESK_Z);
        let robot = opt("--robot").map(PathBuf::from).unwrap_or_else(|| kin::robot_xml());
        let de = opt("--depth-eval").map(PathBuf::from);
        let j = quality::run(Path::new(sc), Path::new(mem), fz, &robot, de.as_deref()).unwrap_or_else(|e| fail(&e));
        quality::print(&j);
        return;
    }
    // pam-arm objects <기억 폴더 | 장면> … · pam-arm plan pick <기억 폴더 | 장면> <id> [--scene <장면>] [--shots <폴더>] [--at mm] [--floor-z m] [--robot <MJCF>]
    // · pam-arm plan score <장면> <계획 JSON> [--robot <MJCF>]
    if matches!(v.first().map(String::as_str), Some("objects" | "plan")) {
        let opt = |k: &str| v.iter().position(|x| x == k).and_then(|i| v.get(i + 1)).cloned();
        let fz = opt("--floor-z").and_then(|x| x.parse().ok()).unwrap_or(kin::DESK_Z);
        let robot = opt("--robot").map(PathBuf::from).unwrap_or_else(|| kin::robot_xml());
        let j = if v[0] == "objects" {
            let Some(mem) = v.get(1) else { usage() };
            act::objects(Path::new(mem), fz, &robot)
        } else if v.get(1).map(String::as_str) == Some("score") {
            let (Some(scene), Some(plan)) = (v.get(2), v.get(3)) else { usage() };
            act::score(&robot, Path::new(scene), Path::new(plan))
        } else {
            let (Some("pick"), Some(mem), Some(id)) = (v.get(1).map(String::as_str), v.get(2), v.get(3).and_then(|x| x.trim_start_matches('O').parse().ok())) else { usage() };
            let sc = opt("--scene").map(PathBuf::from);
            let shots = opt("--shots").map(PathBuf::from);
            act::plan_pick(&act::PickOpt { mem: Path::new(mem), id, floor_z: fz, robot: &robot, scene: sc.as_deref(), shots: shots.as_deref(), record: 0, at: opt("--at").and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0) / 1000.0 })
        };
        println!("{}", serde_json::to_string(&j.unwrap_or_else(|e| fail(&e))).unwrap());
        return;
    }
    let a = args();
    // 시뮬은 CUDA 문맥 만들기를 처음부터 다른 스레드에서(장면 · 메쉬 읽기와 겹침)
    if a.sim.is_some() {
        gpu::warm_up();
    }
    let mut robot = kin::load(&a.robot).unwrap_or_else(|e| fail(&e));
    // 실물 사진(실시간 · 기록)은 보정 파일로 자세 · 내부 파라미터 · 지연을 맞춘다. 시뮬은 MJCF 가 곧 정답 팔이라 그대로
    if a.sim.is_none() {
        let c = a.calib.clone().unwrap_or_else(calib::default_path);
        if !c.is_file() {
            fail(&format!("보정 파일 없음: {}\nnext: {}", c.display(), calib::NEXT));
        }
        robot.apply_calib(&c).unwrap_or_else(|e| fail(&e));
        eprintln!("보정: {}", c.display());
    }
    let mut dp = depth::Provider::open(&a.depth).unwrap_or_else(|e| fail(&e));
    let grip = grip::Grip::open(&robot, &a.robot);
    let w = Writer::new(&a.out, stdout_file(&a.out), 4, a.live.is_none()).unwrap_or_else(|e| fail(&e));
    let mut seq = 0u64;
    if let Some(sp) = &a.sim {
        // 장면(물체 OBJ)과 팔 메쉬(STL)를 함께 읽고, 텍스처는 바로 풀기 시작한다(경로 계산과 겹침)
        let (scene, rd) = std::thread::scope(|sc| {
            let h = sc.spawn(|| sim::Renderer::new(&a.robot, 640, 480));
            (sim::load_scene(sp), h.join().unwrap_or_else(|_| Err("팔 메쉬 읽기 실패".into())))
        });
        let scene = scene.unwrap_or_else(|e| fail(&e));
        scene.prefetch_textures();
        let mut rd = rd.unwrap_or_else(|e| fail(&e));
        // 렌더러 준비(삼각형 · 텍스처를 GPU 로)를 다른 스레드에서 경로 계산 · 물리와 겹친다.
        // 훑기: 팔 목표를 경로대로 물리로 움직여, 물체가 밀리거나 넘어지면 그 자세로 그린다(아무것도 안 움직이면 장면 그대로).
        // --pick: 계획한 집기를 물리로 따라가며 0.1 s 마다 한 장(팔은 물리가 실제로 간 관절값)
        let t_phys = std::time::Instant::now();
        let frames: Vec<phys::Frame> = std::thread::scope(|sc| {
            sc.spawn(|| rd.prepare(&robot, &scene));
            if let Some(id) = a.pick {
                let o = act::PickOpt { mem: sp, id, floor_z: kin::DESK_Z, robot: &a.robot, scene: None, shots: None, record: phys::STEPS_PER_S / 10, at: a.pick_at / 1000.0 };
                let (j, f) = act::plan_pick_run(&o).unwrap_or_else(|e| fail(&e));
                eprintln!("{}", serde_json::to_string_pretty(&j).unwrap());
                if f.is_empty() {
                    fail(&format!("물리로 집을 경로가 없음: status {}", j["status"]));
                }
                return f;
            }
            let hp = sc.spawn(|| phys::Model::new(&a.robot, &scene));
            let path = sim::path(&robot, &scene);
            let m = hp.join().unwrap().unwrap_or_else(|e| fail(&e));
            let mut ps = phys::PhysScene::new(&m, &scene.q0).unwrap_or_else(|e| fail(&e));
            let objs = ps.sweep(&scene.q0, &path);
            path.iter().enumerate().map(|(k, q)| phys::Frame { q: *q, objs: objs.as_ref().map(|o| o[k].clone()).unwrap_or_default(), held: false }).collect()
        });
        let moved = frames.iter().filter(|f| !f.objs.is_empty() && f.objs.iter().any(|o| o.is_some())).count();
        // 훑는 동안 한 번이라도 움직인 물체(이름)
        let moved_objs: Vec<&str> = (0..scene.objs.len()).filter(|&i| frames.iter().any(|f| f.objs.get(i).is_some_and(|o| o.is_some()))).map(|i| scene.objs[i].name.as_str()).collect();
        eprintln!("시뮬: 물체 {} 개 · 장면 {} 장 · 물체가 움직인 장 {} · 움직인 물체 {} {:?} · 경로 · 물리 {:.0} ms", scene.objs.len(), frames.len(), moved, moved_objs.len(), moved_objs, t_phys.elapsed().as_secs_f64() * 1e3);
        if let Some(d) = &a.sim_save {
            std::fs::create_dir_all(d).unwrap_or_else(|e| fail(&e.to_string()));
            let _ = std::fs::remove_file(d.join("poses.txt"));
            let _ = std::fs::remove_file(d.join("held.txt"));
        }
        let mut ev = eval::DepthEval::default();
        // 그릴 장은 every 장마다 하나. 두 장을 미리 GPU 에 올려 두어, 한 장을 받는 동안에도 GPU 가 다음 장을 그린다
        // (한 장만 올려 두면 받고 · 다시 올리는 지연만큼 GPU 가 논다)
        let every = a.every;
        for f in frames.iter().step_by(every).take(2) {
            rd.submit_objs(&robot, &scene, &f.q, &f.objs);
        }
        // 파이프(--out -)는 생중계: 장면을 시뮬 시각(0.1 s 간격)에 맞춰 보내고, 깊이가 밀려 다음 장면 시각이 이미 지났으면
        // 이 장면은 깊이 · 장면 없이 넘긴다(가장 새 장면이 이김). 팔(관절 블록)은 따로 스레드가 제 시각에 빠짐없이 보낸다. 파일은 모든 장면을 바로
        let live = a.out == "-";
        let w0 = std::time::Instant::now();
        std::thread::scope(|sc| {
        if live {
            sc.spawn(|| {
                for (k, fr) in frames.iter().enumerate() {
                    let ahead = k as f64 * 0.1 - w0.elapsed().as_secs_f64();
                    if ahead > 0.0 {
                        std::thread::sleep(std::time::Duration::from_secs_f64(ahead));
                    }
                    if !w.push(OutFrame::arm(k as f64 * 0.1, stream_joints(&robot, &fr.q))) {
                        break;
                    }
                }
            });
        }
        for (k, fr) in frames.iter().enumerate() {
            let q = &fr.q;
            let t = k as f64 * 0.1;
            if live {
                let ahead = t - w0.elapsed().as_secs_f64();
                if ahead > 0.0 {
                    std::thread::sleep(std::time::Duration::from_secs_f64(ahead));
                }
            } else if !w.push(OutFrame::arm(t, stream_joints(&robot, q))) {
                break;
            }
            seq += 1;
            if (seq - 1) % a.every as u64 != 0 {
                continue;
            }
            let shot = rd.finish();
            if let Some(n) = frames.get(k + 2 * every) {
                rd.submit_objs(&robot, &scene, &n.q, &n.objs);
            }
            if live && k + 1 < frames.len() && w0.elapsed().as_secs_f64() > t + 0.1 {
                continue;
            }
            if let Some(d) = &a.sim_save {
                let _ = image::save_buffer(d.join(format!("f_{k:04}.png")), &shot.rgb, 640, 480, image::ExtendedColorType::Rgb8);
                let dimg: Vec<u8> = shot.depth_mm.iter().flat_map(|v| v.to_le_bytes()).collect();
                let _ = std::fs::write(d.join(format!("d_{k:04}.u16")), dimg);
            }
            let cam = robot.camera(q);
            let intr = robot.intrinsics(640, 480);
            if let Some(d) = &a.sim_save {
                // 장면마다 카메라(MuJoCo 틀: x 오른쪽, y 위, z 뒤) 자세 · 내부 값: 깊이 모델 비교 도구가 책상 평면을 FK 로 안다
                use std::io::Write;
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(d.join("poses.txt")) {
                    let r = &cam.r;
                    let _ = writeln!(f, "{k} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {}", intr.f, intr.fy, intr.cx, intr.cy,
                        cam.p[0], cam.p[1], cam.p[2], r[0][0], r[0][1], r[0][2], r[1][0], r[1][1], r[1][2], r[2][0], r[2][1], r[2][2]);
                }
            }
            let gt = shot.depth_mm;
            let mut d = match &a.depth[..] {
                "gt" => Some(gt),
                "none" => None,
                _ => {
                    // 모델 깊이 · 시뮬 D435 깊이(cam): 정답과 비교해 쌓고, 뷰어에는 그 깊이를 보낸다
                    if dp.is_camera() {
                        dp.give(Some(&depth::d435_sim(&gt, &shot.rgb, 640, 480, intr.f)));
                    }
                    let p = dp.depth(&shot.rgb, 640, 480, &format!("sim/{k}"), &cam, &intr).unwrap_or_else(|e| fail(&e));
                    if let Some(p) = &p {
                        ev.frame(p, &gt, 640, 480, &cam, &intr);
                        if let Some(dir) = &a.sim_save {
                            let pb: Vec<u8> = p.iter().flat_map(|v| v.to_le_bytes()).collect();
                            let _ = std::fs::write(dir.join(format!("p_{k:04}.u16")), pb);
                        }
                    }
                    p
                }
            };
            // 집는 중 두 턱이 물체에 닿아 있으면 쥔 물체(물리 자세): 머리에 싣고 그 화소는 깊이에서 지움
            let hd = a.pick.filter(|_| fr.held).map(|id| {
                let (i, o) = (id as usize, &scene.objs[id as usize]);
                held::Held::sim(i, &cam, o.center, o.extent, fr.objs.get(i).and_then(|x| x.as_ref()))
            });
            if let (Some(dir), Some(id)) = (&a.sim_save, a.pick) {
                // 집는 물체의 물리 자세(세계, 3×4 행 우선: 놓인 중심을 원점으로) 와 쥠: 뷰어가 그린 자리와 견주는 데 쓴다
                use std::io::Write;
                let (r, p) = held::sim_pose(scene.objs[id as usize].center, fr.objs.get(id as usize).and_then(|x| x.as_ref()));
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("held.txt")) {
                    let _ = writeln!(f, "{k} {} {} {} {} {} {} {} {} {} {} {} {} {}", fr.held as u8, r[0][0], r[0][1], r[0][2], p[0], r[1][0], r[1][1], r[1][2], p[1], r[2][0], r[2][1], r[2][2], p[2]);
                }
            }
            let mut f = OutFrame {
                seq,
                t,
                pose: opencv_pose(&cam),
                fx: intr.f,
                fy: intr.fy,
                cx: intr.cx - 0.5,
                cy: intr.cy - 0.5,
                width: 640,
                height: 480,
                color: shot.rgb,
                color_is_rgb: true,
                flags: slam::stream::GRAVITY,
                joints: stream_joints(&robot, q),
                grasp: hd.as_ref().map(|h| h.grasp),
                ..Default::default()
            };
            if let Some(g) = &grip {
                if let Some(mm) = d.as_mut() {
                    g.clear(&robot, q, &intr, mm);
                }
                f.self_mask = g.bits(&robot, q, &intr);
            }
            if let (Some(hd), Some(mm)) = (&hd, d.as_mut()) {
                hd.clear(&intr, mm);
            }
            if let Some(mm) = d {
                f.flags |= dp.stream_flag();
                f.depth_per_m = 1000.0;
                f.depth = mm.into();
            }
            if !w.push(f) {
                break;
            }
        }
        });
        if ev.frames > 0 {
            let j = ev.json();
            eprintln!("깊이 평가(모델 vs 시뮬 정답): {}", serde_json::to_string_pretty(&j).unwrap());
            if let Some(dir) = &a.sim_save {
                let _ = std::fs::write(dir.join("depth_eval.json"), serde_json::to_string_pretty(&j).unwrap());
            }
        }
    } else if !a.replay.is_empty() {
        let mut hold = held::RealTracker::new(drive::pad_gaps(&a.robot).unwrap_or_else(|e| fail(&e)));
        for r in &a.replay {
            let items = source::load(r, robot.cam_lag_s).unwrap_or_else(|e| fail(&e));
            eprintln!("{}: {} 장", r.display(), items.len());
            for it in items {
                seq += 1;
                if (seq - 1) % a.every as u64 != 0 {
                    continue;
                }
                let jpg = match std::fs::read(&it.jpg) {
                    Ok(b) => b,
                    Err(e) => {
                        eprintln!("{}: {e}", it.jpg.display());
                        continue;
                    }
                };
                let name = it.jpg.to_string_lossy().into_owned();
                // 깊이 카메라 기록(d_<n>.u16)이면 --depth cam 이 그 깊이를 씀
                dp.give(source::read_depth(&it.jpg).as_deref());
                match frame(&robot, grip.as_ref(), &mut hold, &mut dp, seq, it.t, &jpg, &name, &kin::rec_to_rad(&it.state), source::Jaw::default()) {
                    Ok(f) => {
                        if !w.push(f) {
                            break;
                        }
                    }
                    Err(e) => eprintln!("{e}"),
                }
            }
        }
    } else if let Some(arm) = &a.live {
        let live = source::start_live(arm.state.clone(), arm.camera.clone());
        let mut hold = held::RealTracker::new(drive::pad_gaps(&a.robot).unwrap_or_else(|e| fail(&e)));
        hold.empty_tick = held::grip_empty_tick();
        eprintln!("grip: empty close at {:.0} ticks", hold.empty_tick);
        let mut empty_read = std::time::Instant::now();
        let shade = a.memory.as_ref().map(|m| shadow::Live::start(arm.state.clone(), m.clone()));
        let mut last = 0u64;
        let stop = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|sc| {
        // 관절 블록: 새 관절 상태(~30 Hz)를 받는 대로 사진 · 깊이를 기다리지 않고 보냄(뷰어 팔이 실제 팔을 바로 따라감)
        sc.spawn(|| {
            let mut sent = 0.0;
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                let got = live.states.lock().unwrap().back().cloned();
                if let Some((ts, ticks)) = got.filter(|s| s.0 > sent && s.1.len() >= 6) {
                    sent = ts;
                    let q = kin::ticks_to_rad(&ticks);
                    // 물리가 움직인 물체도 팔과 같은 빠르기로: 사진에만 실으면 뷰어에서 끊겨 움직인다
                    let mut f = OutFrame::arm(ts, stream_joints(&robot, &q));
                    if let Some(s) = &shade {
                        s.board(&mut f);
                    }
                    if !w.push(f) {
                        break;
                    }
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        });
        loop {
            let got = live.frame.lock().unwrap().clone();
            let Some((t, jpg, n, pos, depth)) = got else {
                std::thread::sleep(std::time::Duration::from_millis(20));
                continue;
            };
            if n == last {
                std::thread::sleep(std::time::Duration::from_millis(10));
                continue;
            }
            last = n;
            seq += 1;
            if (seq - 1) % a.every as u64 != 0 {
                continue;
            }
            // 관절값: 카메라 서버가 사진 찍은 시각에 맞춰 준 값(pos_at_frame). 없으면 받은 시각 − 보정 지연(cam_lag_s)의 상태 보간
            let Some(ticks) = pos.or_else(|| live.state_at(t - robot.cam_lag_s)) else { continue };
            if ticks.len() < 6 {
                continue;
            }
            dp.give(depth.as_deref().map(|d| d.as_slice()));
            // 빈손 닫힘 잰 값: 10 초마다 다시 읽음(grip-cal 이 재면 바뀜)
            if empty_read.elapsed().as_secs() >= 10 {
                hold.empty_tick = held::grip_empty_tick();
                empty_read = std::time::Instant::now();
            }
            match frame(&robot, grip.as_ref(), &mut hold, &mut dp, seq, t, &jpg, &format!("live/{n}"), &kin::ticks_to_rad(&ticks), *live.jaw.lock().unwrap()) {
                Ok(mut f) => {
                    if let Some(s) = &shade {
                        s.board(&mut f);
                    }
                    if !w.push(f) {
                        break;
                    }
                }
                Err(e) => eprintln!("{e}"),
            }
        }
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        });
    }
    let mut w = w;
    w.close();
    eprintln!("보낸 장면 {} · 버린 장면 {}", w.written(), w.dropped());
}

/// "-" = 표준출력을 파일로 복제해 넘김(Writer 는 경로면 파일을 만든다)
fn stdout_file(out: &str) -> Option<std::fs::File> {
    if out != "-" {
        return None;
    }
    #[cfg(unix)]
    let h = std::os::fd::AsFd::as_fd(&std::io::stdout()).try_clone_to_owned();
    #[cfg(windows)]
    let h = std::os::windows::io::AsHandle::as_handle(&std::io::stdout()).try_clone_to_owned();
    Some(std::fs::File::from(h.unwrap_or_else(|e| fail(&format!("표준출력: {e}")))))
}

fn fail(e: &str) -> ! {
    eprintln!("pam-arm: {e}");
    std::process::exit(1)
}

#[cfg(test)]
mod tests {
    #[test]
    fn help_does_not_start_anything() {
        let ask = |s: &str| super::asks_help(&s.split(' ').map(String::from).collect::<Vec<_>>());
        assert!(["servo --help", "camera -h", "scan --help", "view --help", "sysid synth --help", "--help"].iter().all(|s| ask(s)));
        assert!(!ask("move --help") && !ask("servo /dev/ttyACM0"));
    }
}
