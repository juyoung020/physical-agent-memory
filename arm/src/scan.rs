//! `pam-arm scan <장면>`: 시뮬 장면 하나를 팔로 훑어 지도 두 개(정답 깊이 · 모델 깊이)를 만들고, 깊이 · 지도 · 물체를 진짜 장면과 비교한다.
//!
//! 1. 장면의 훑기 경로(`path grid | ring`)를 따라 손목 카메라 사진 · 정답 깊이를 그리고, 깊이 모델을 돌려 두 스트림을 쓴다:
//!    `data/sim/<이름>/gt.mmf`(정답 깊이) · `model.mmf`(모델 깊이). 장면마다 모델 깊이를 정답과 비교해 `depth_eval.json`.
//! 2. `ondevice` 둘을 띄워 각 스트림으로 기억을 쌓는다(`data/memory/<이름>_gt` · `_model`, 뷰어 포트 둘).
//! 3. 다 쌓이면 기억마다 물체 검사(`check.json`)와 표면 품질(`quality/`)을 내고 두 지도를 한 표로 견준다.
//! 4. 뷰어는 띄운 채로 둔다(`--exit` 면 측정 뒤 끝냄).
use crate::{check, depth, eval, quality, sim};
use slam::stream::{OutFrame, Writer};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

pub struct Opt {
    pub scene: PathBuf,
    pub name: String,
    pub robot: PathBuf,
    pub depth: String,
    /// [정답 지도 포트, 모델 지도 포트]
    pub ports: [u16; 2],
    pub exit: bool,
    /// 점 지도 칸(m)
    pub vox: f64,
}

pub fn parse(v: &[String], robot: PathBuf) -> Option<Opt> {
    let scene = PathBuf::from(v.get(1)?);
    let get = |k: &str| v.iter().position(|x| x == k).and_then(|i| v.get(i + 1)).cloned();
    let name = get("--name").unwrap_or_else(|| scene.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or("scan".into()));
    let ports = match get("--ports") {
        Some(p) => {
            let (a, b) = p.split_once(',')?;
            // 인자 순서는 모델, 정답(주 뷰어 = 모델 깊이)
            [b.parse().ok()?, a.parse().ok()?]
        }
        None => [8093, 8092],
    };
    Some(Opt {
        scene,
        name,
        robot: get("--robot").map(PathBuf::from).unwrap_or(robot),
        depth: get("--depth").unwrap_or(crate::depth::DEFAULT.into()),
        ports,
        exit: v.iter().any(|x| x == "--exit"),
        vox: get("--vox").and_then(|s| s.parse().ok()).unwrap_or(VOX),
    })
}

/// 1. 그리기 + 두 스트림 + 깊이 평가. 장면 수
fn render(o: &Opt, dir: &Path) -> Result<usize, String> {
    let robot = kin::load(&o.robot)?;
    let scene = sim::load_scene(&o.scene)?;
    let mut rd = sim::Renderer::new(&o.robot, 640, 480)?;
    let mut dp = depth::Provider::open(&o.depth)?;
    let path = sim::path(&robot, &scene);
    eprintln!("훑기: 물체 {} 개 · 경로 {} · 장면 {} 장", scene.objs.len(), scene.path, path.len());
    let p = |f: &str| dir.join(f).to_string_lossy().into_owned();
    let mut wg = Writer::new(&p("gt.mmf"), None, 4, true)?;
    let mut wm = Writer::new(&p("model.mmf"), None, 4, true)?;
    let mut ev = eval::DepthEval::default();
    let intr = robot.intrinsics(640, 480);
    let t0 = Instant::now();
    for (k, q) in path.iter().enumerate() {
        let shot = rd.render(&robot, &scene, q);
        let cam = robot.camera(q);
        let pred = dp.depth(&shot.rgb, 640, 480, &format!("scan/{k}"), &cam, &intr)?.ok_or("깊이 모델이 깊이를 내지 않음(--depth)")?;
        ev.frame(&pred, &shot.depth_mm, 640, 480, &cam, &intr);
        if k % 10 == 0 {
            let _ = image::save_buffer(dir.join(format!("f_{k:04}.jpg")), &shot.rgb, 640, 480, image::ExtendedColorType::Rgb8);
        }
        let base = OutFrame {
            seq: k as u64 + 1,
            t: k as f64 * 0.1,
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
            depth_per_m: 1000.0,
            ..Default::default()
        };
        let mut fm = base.clone();
        fm.depth = pred.into();
        let mut fg = base;
        fg.depth = shot.depth_mm.into();
        if !wg.push(fg) || !wm.push(fm) {
            return Err("스트림 쓰기 실패".into());
        }
        if (k + 1) % 40 == 0 {
            eprintln!("  {}/{} 장 · {:.0} 초", k + 1, path.len(), t0.elapsed().as_secs_f64());
        }
    }
    wg.close();
    wm.close();
    let j = ev.json();
    std::fs::write(dir.join("depth_eval.json"), serde_json::to_string_pretty(&j).unwrap()).map_err(|e| e.to_string())?;
    Ok(path.len())
}

fn ondevice_exe() -> PathBuf {
    let me = std::env::current_exe().unwrap_or_default();
    me.with_file_name(if cfg!(windows) { "ondevice.exe" } else { "ondevice" })
}

/// 점 지도 칸 기본값(m)
pub const VOX: f64 = 0.002;

/// 2. 기억 쌓기(뷰어 포함)
fn spawn(o: &Opt, stream: &Path, mem: &Path, port: u16, log: &Path) -> Result<Child, String> {
    let _ = std::fs::remove_dir_all(mem);
    let f = std::fs::File::create(log).map_err(|e| e.to_string())?;
    let mut c = Command::new(ondevice_exe());
    c.args(["--stream", &stream.to_string_lossy(), "--stream-rate", "1", "--every", "1", "--scene-vox", &o.vox.to_string(), "--no-drop", "--max-depth", "1.2", "--min-depth", "0.1"])
        .args(["--floor-z", &kin::DESK_Z.to_string(), "--out", &mem.to_string_lossy(), "--serve", &port.to_string()]);
    if o.exit {
        c.arg("--serve-exit");
    }
    c.stdout(Stdio::null()).stderr(f).spawn().map_err(|e| format!("ondevice 실행 실패({}): {e}", ondevice_exe().display()))
}

/// 입력을 다 먹고 기억 폴더를 쓸 때까지
fn wait_done(log: &Path, child: &mut Child) -> Result<(), String> {
    let t0 = Instant::now();
    loop {
        if std::fs::read_to_string(log).map(|s| s.contains("입력 끝")).unwrap_or(false) {
            return Ok(());
        }
        if let Ok(Some(st)) = child.try_wait() {
            return if st.success() { Ok(()) } else { Err(format!("ondevice 가 끝남({st}), 로그 {}", log.display())) };
        }
        if t0.elapsed() > Duration::from_secs(1800) {
            return Err("30 분 안에 지도가 다 쌓이지 않음".into());
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}

pub fn run(o: &Opt) -> Result<(), String> {
    let dir = PathBuf::from("data/sim").join(&o.name);
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let n = render(o, &dir)?;
    let mems = [PathBuf::from(format!("data/memory/{}_gt", o.name)), PathBuf::from(format!("data/memory/{}_model", o.name))];
    let streams = [dir.join("gt.mmf"), dir.join("model.mmf")];
    let logs = [dir.join("ondevice_gt.log"), dir.join("ondevice_model.log")];
    let mut kids = vec![];
    for i in 0..2 {
        kids.push(spawn(o, &streams[i], &mems[i], o.ports[i], &logs[i])?);
    }
    eprintln!("기억 쌓는 중(장면 {n} 장, 초당 10 장): 뷰어 http://<pc>:{}/?desk (모델 깊이) · :{}/?desk (정답 깊이)", o.ports[1], o.ports[0]);
    for i in 0..2 {
        wait_done(&logs[i], &mut kids[i])?;
    }
    let mut res = vec![];
    for (i, mem) in mems.iter().enumerate() {
        let c = check::run(&o.scene, mem, kin::DESK_Z)?;
        std::fs::write(mem.join("check.json"), serde_json::to_string_pretty(&c).unwrap()).map_err(|e| e.to_string())?;
        let de = (i == 1).then(|| dir.join("depth_eval.json"));
        let q = quality::run(&o.scene, mem, kin::DESK_Z, &o.robot, de.as_deref())?;
        println!("\n== {} ({})", if i == 0 { "정답 깊이 지도" } else { "모델 깊이 지도" }, mem.display());
        check::print(&c);
        quality::print(&q);
        res.push((c, q));
    }
    summary(&res);
    if o.exit {
        for k in &mut kids {
            let _ = k.wait();
        }
    } else {
        eprintln!("뷰어 띄워 둠: 모델 깊이 :{} · 정답 깊이 :{} (Ctrl-C 로 끝냄)", o.ports[1], o.ports[0]);
        for k in &mut kids {
            let _ = k.wait();
        }
    }
    Ok(())
}

/// 두 지도를 한 표로
fn summary(r: &[(serde_json::Value, serde_json::Value)]) {
    let pc = |v: &serde_json::Value| v.as_f64().map(|x| format!("{:.0} %", x * 100.0)).unwrap_or("-".into());
    let mm = |v: &serde_json::Value| v.as_f64().map(|x| format!("{x:.0} mm")).unwrap_or("-".into());
    println!("\n{:28} {:>14} {:>14}", "", "정답 깊이", "모델 깊이");
    let row = |name: &str, f: &dyn Fn(&serde_json::Value, &serde_json::Value) -> String| {
        println!("{name:28} {:>14} {:>14}", f(&r[0].0, &r[0].1), f(&r[1].0, &r[1].1));
    };
    row("깊이 오차 중앙", &|_, q| mm(&q["depth"]["all"]["median_abs_mm"]));
    row("지도→진짜 표면 중앙", &|_, q| mm(&q["all"]["accuracy"]["median_mm"]));
    row("진짜 표면 덮음(2 cm)", &|_, q| pc(&q["all"]["completeness"]["within_2cm"]));
    row("F-점수 2 cm", &|_, q| pc(&q["all"]["f_2cm"]));
    row("영역 밖 점", &|_, q| pc(&serde_json::json!(q["map_points_outside"].as_f64().unwrap_or(0.0) / q["map_points"].as_f64().unwrap_or(1.0).max(1.0))));
    row("물체 찾음", &|c, _| format!("{} / {}", c["found"], c["truth"]));
    row("물체 위치 오차(가로)", &|c, _| mm(&c["mean_xy_err_mm"]));
}
