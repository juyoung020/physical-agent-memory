//! `pam-arm scan <장면>`: 시뮬 장면 하나를 팔로 훑어 지도 두 개(정답 깊이 · 모델 깊이)를 만들고, 깊이 · 지도 · 물체를 진짜 장면과 비교한다.
//!
//! 1. 장면의 훑기 경로(`path grid | ring`)를 따라 손목 카메라 사진 · 정답 깊이를 그리고, 깊이 모델을 돌려 두 스트림을 쓴다:
//!    `data/sim/<이름>/gt.mmf`(정답 깊이) · `model.mmf`(모델 깊이). 장면마다 모델 깊이를 정답과 비교해 `depth_eval.json`.
//! 2. `ondevice` 를 스트림마다 차례로 띄워(정답 → 모델 깊이) 기억을 쌓는다(`data/memory/<이름>_gt` · `_model`, 뷰어 포트 둘).
//! 3. 다 쌓이면 기억마다 물체 검사(`check.json`)와 표면 품질(`quality/`)을 내고 두 지도를 한 표로 견준다.
//! 4. 뷰어는 띄운 채로 둔다(`--exit` 면 측정 뒤 끝냄).
//!
//! `--then <장면 B> [--then-part a:b]`: 장면 A 를 훑은 뒤 같은 스트림에 바뀐 장면 B 를 이어 훑는다(다시 보기).
//! B 는 경로의 a–b 몫(0–1)만 훑을 수 있다(일부만 다시 봄). 끝나면 B 로 물체 검사를 하고 지움 · 옮김 판정표(`forget.json`)를 낸다.
//!
//! `--loops n`: 그린 스트림을 n 번 이어 부어 긴 세션을 흉내 낸다(시각 · 순번을 이어 밀고 장면 시각대로 붓는다, 스트림 파일은 한 벌).
//! `--restart-at k`: 이어 붓는 k 번째 장에서 입력을 닫아 ondevice 를 끝내고(기억 저장) 같은 기억 폴더로 다시 띄워 나머지를 붓는다.
//! 둘 중 하나라도 있으면 `ondevice --stream -` 로 붓고 `<기억>/session.json` 에 부은 장 수 · 스트림 시간 · 걸린 시간을 남긴다.
use crate::{check, depth, eval, grip, quality, sim};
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
    /// 이어 훑을 바뀐 장면(다시 보기)
    pub then: Option<PathBuf>,
    /// 이어 훑기 경로 중 쓸 몫(0–1)
    pub then_part: (f64, f64),
    /// 지나가는 물체(유령 시험): 메쉬 이름, 첫 훑기 경로 중 나타나는 몫(0–1)
    pub pass: Option<(String, (f64, f64))>,
    /// 지나가는 물체 길(--pass-line): 시작 · 끝 책상 점과 방향(rad). 있으면 카메라와 상관없이 이 직선을 같은 빠르기로 지나감
    pub pass_line: Option<([f64; 2], [f64; 2], f64)>,
    /// 경로 자세마다 머무는 장 수(--hold, 장면의 hold 대신): 가만히 선 카메라로 다시 보기
    pub hold: Option<usize>,
    /// 스트림을 이어 붓는 횟수(--loops, 긴 세션)
    pub loops: usize,
    /// 이 장에서 ondevice 를 다시 띄움(--restart-at, 재시작 뒤 기억 이어받기)
    pub restart_at: Option<usize>,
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
        None => {
            // 기본 포트가 쓰이면 위로 빈 포트(두 뷰어가 같은 포트를 잡지 않게 앞에 고른 것은 건넘)
            let a = common::port::pick("127.0.0.1", 8093, false, &[]).ok()?;
            [a, common::port::pick("127.0.0.1", 8092, false, &[a]).ok()?]
        }
    };
    Some(Opt {
        scene,
        name,
        robot: get("--robot").map(PathBuf::from).unwrap_or(robot),
        depth: get("--depth").unwrap_or(crate::depth::DEFAULT.into()),
        ports,
        exit: v.iter().any(|x| x == "--exit"),
        vox: get("--vox").and_then(|s| s.parse().ok()).unwrap_or(VOX),
        then: get("--then").map(PathBuf::from),
        then_part: match get("--then-part") {
            Some(p) => {
                let (a, b) = p.split_once(':')?;
                (a.parse().ok()?, b.parse().ok()?)
            }
            None => (0.0, 1.0),
        },
        pass: match get("--pass") {
            Some(m) => Some((m, match get("--pass-part") {
                Some(p) => {
                    let (a, b) = p.split_once(':')?;
                    (a.parse().ok()?, b.parse().ok()?)
                }
                None => (0.3, 0.5),
            })),
            None => None,
        },
        pass_line: match get("--pass-line") {
            Some(p) => {
                let v: Vec<f64> = p.split([',', ':']).map(|x| x.parse().ok()).collect::<Option<_>>()?;
                if v.len() != 4 {
                    return None;
                }
                Some(([v[0], v[1]], [v[2], v[3]], get("--pass-yaw").map_or(Some(0.0), |s| s.parse().ok())?))
            }
            None => None,
        },
        hold: get("--hold").and_then(|s| s.parse().ok()),
        loops: get("--loops").map_or(Some(1), |s| s.parse().ok())?.max(1),
        restart_at: match get("--restart-at") {
            Some(k) => Some(k.parse().ok()?),
            None => None,
        },
    })
}

/// 1. 그리기 + 두 스트림 + 깊이 평가. 장면 수와 훑기 단계마다 물체 자리를 가리지 않고 본 장 수(`--then` 판정용, `phases.json`)
fn render(o: &Opt, dir: &Path) -> Result<(usize, serde_json::Value), String> {
    let nominal = kin::load(&o.robot)?;
    let mut first = sim::load_scene(&o.scene)?;
    // 장면의 arm_error: 진짜 팔(그리는 팔)이 MJCF 와 다름 → 실물 절차처럼 이 훑기의 사진으로 보정을 풀어 그 값을 믿는 팔로 쓴다
    let (truth, robot) = match crate::calib::arm_error(&o.scene) {
        Some(err) => {
            let grip0 = grip::Grip::open(&nominal, &o.robot);
            let shots = crate::calib::scene_shots(&nominal, grip0.as_ref(), &o.robot, &o.scene, &err)?;
            let (p, info) = crate::calib::solve(&nominal, &shots);
            let j = crate::calib::to_json(&nominal, &p, 0.0, info);
            eprintln!("보정(이 훑기 사진으로): {}", j["solve"]);
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
            std::fs::write(dir.join("calib.json"), serde_json::to_string_pretty(&j).unwrap()).map_err(|e| e.to_string())?;
            (crate::calib::apply(&nominal, &err).0, crate::calib::apply(&nominal, &p))
        }
        None => (nominal.clone(), (nominal.clone(), nominal.intrinsics(640, 480))),
    };
    let (robot, intr) = robot;
    if let Some(h) = o.hold {
        first.hold = h.max(1);
    }
    // 대본(옮김 · 손)을 그릴 장면: 장면 물체 + 손 메쉬(맨 끝). 물체마다 장마다 그리기 변환으로 옮긴다
    let scripted = (!first.script.is_empty()).then(|| sim::load_scene(&o.scene)).transpose()?.map(|mut s| {
        s.objs.push(sim::hand_mesh());
        s
    });
    let then = o.then.as_ref().map(|p| sim::load_scene(p)).transpose()?;
    // 본 장 수를 셀 자리: 두 장면의 물체 모두(A 의 옛 자리 · B 의 새 자리)
    let places: Vec<(String, kin::V3, kin::V3)> = first.objs.iter().chain(then.iter().flat_map(|t| t.objs.iter())).map(|m| (m.name.clone(), m.center, m.extent)).collect();
    let mut rd = sim::Renderer::new(&o.robot, 640, 480)?;
    let mut dp = depth::Provider::open(&o.depth)?;
    let grip = grip::Grip::open(&robot, &o.robot);
    let p = |f: &str| dir.join(f).to_string_lossy().into_owned();
    let mut wg = Writer::new(&p("gt.mmf"), None, 4, true)?;
    let mut wm = Writer::new(&p("model.mmf"), None, 4, true)?;
    let mut ev = eval::DepthEval::default();
    let t0 = Instant::now();
    let mut k = 0usize;
    let mut phases = vec![];
    let mut grip_px = 0usize;
    let mut movers = vec![];
    for (pi, scene) in std::iter::once(&first).chain(then.as_ref()).enumerate() {
        let mut path = sim::path(&robot, scene);
        if pi == 1 {
            let n = path.len() as f64;
            let (a, b) = ((o.then_part.0.clamp(0.0, 1.0) * n) as usize, (o.then_part.1.clamp(0.0, 1.0) * n) as usize);
            path = path[a..b.max(a)].to_vec();
        }
        eprintln!("훑기 {}: 물체 {} 개 · 경로 {} · 장면 {} 장", pi + 1, scene.objs.len(), scene.path, path.len());
        let k0 = k;
        let mut viewed = vec![0u32; places.len()];
        // 지나가는 물체: 첫 훑기의 정한 몫 동안 PASS_HOLD 장마다 카메라가 바라보는 책상 점으로 옮겨 놓은 장면(지나간 뒤에는 없음)
        let pass_win = o.pass.as_ref().filter(|_| pi == 0).map(|(m, (a, b))| (m, (a * path.len() as f64) as usize, (b * path.len() as f64) as usize));
        let mut cur: Option<sim::Scene> = None;
    for (i, q) in path.iter().enumerate() {
        match pass_win {
            Some((m, a, b)) if (a..b).contains(&i) => {
                // 직선 길: 장마다 같은 거리씩 · 바라보는 점: PASS_HOLD 장마다 그 점으로
                let place = match o.pass_line {
                    Some((p0, p1, yaw)) => {
                        let s = (i - a) as f64 / (b - a).saturating_sub(1).max(1) as f64;
                        Some(([p0[0] + s * (p1[0] - p0[0]), p0[1] + s * (p1[1] - p0[1])], yaw))
                    }
                    None => ((i - a) % PASS_HOLD == 0).then(|| (look_point(&robot.camera(q)), 0.0)),
                };
                if let Some((at, yaw)) = place {
                    let sc = with_mesh(&o.scene, m, at, yaw, dir.join(format!("pass_{i:04}.txt")))?;
                    let mo = sc.objs.last().unwrap();
                    movers.push(serde_json::json!({"frame": k, "center": mo.center, "extent": mo.extent}));
                    cur = Some(sc);
                }
            }
            _ => cur = None,
        }
        let scene = cur.as_ref().unwrap_or(scene);
        let shot = match scripted.as_ref().filter(|_| pi == 0 && cur.is_none()) {
            Some(rs) => {
                rd.submit_objs(&truth, rs, q, &script_poses(&first, i));
                rd.finish()
            }
            None => rd.render(&truth, scene, q),
        };
        let mut shot = shot;
        // 조명(대본 light 줄): 사진 밝기만 바꾼다(정답 깊이는 그대로, 모델 깊이는 바뀐 사진으로)
        let gain = if pi == 0 { first.script.gain_at(i) } else { 1.0 };
        if gain != 1.0 {
            shot.rgb.iter_mut().for_each(|c| *c = (*c as f64 * gain).round().clamp(0.0, 255.0) as u8);
        }
        crate::camera::c270(&mut shot.rgb, 640, 480, &shot.depth_mm, &truth.camera(q), &truth.intrinsics(640, 480), k);
        // 사진 시각과 관절 시각의 남은 어긋남(서버가 사진 시각에 맞춰 준 관절값의 흔들림): 장면마다 ±JITTER_S 고른 값만큼 다음 자세 쪽으로
        let qn = path.get(i + 1).unwrap_or(q);
        let a = jitter(k) / 0.1;
        let qb: [f64; 6] = std::array::from_fn(|j| q[j] + a * (qn[j] - q[j]));
        let q = &qb;
        let cam = robot.camera(q);
        if dp.is_camera() {
            dp.give(Some(&crate::depth::d435_sim(&shot.depth_mm, &shot.rgb, 640, 480, intr.f)));
        }
        // 깊이 카메라는 유효 화소가 모자란 장(너무 가까움)을 깊이 없이 보낸다: 그 장은 건너뛴다(실물 --live 와 같음)
        let mut pred = match dp.depth(&shot.rgb, 640, 480, &format!("scan/{k}"), &cam, &intr)? {
            Some(p) => p,
            None if dp.is_camera() => continue,
            None => return Err("깊이 모델이 깊이를 내지 않음(--depth)".into()),
        };
        ev.frame(&pred, &shot.depth_mm, 640, 480, &cam, &intr);
        for (j, (_, c, e)) in places.iter().enumerate() {
            viewed[j] += place_viewed(&cam, &intr, &shot.depth_mm, [c[0], c[1], c[2] + 0.5 * e[2]]) as u32;
        }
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
            // 실물 팔 스트림처럼 관절값을 싣는다(ondevice 가 팔 스트림으로 다룸: 자세가 FK 라 다시 쌓기용 장면 보관 없음)
            joints: crate::stream_joints(&robot, q),
            ..Default::default()
        };
        // 집게 화소는 두 스트림 모두 깊이 없음으로(평가 · 본 장 수는 지우기 전 깊이로 위에서 셈)
        // 집게 화소 비트도 실어 받는 쪽이 집게에 그려진 분할 마스크를 물체로 넣지 않게
        let mut gt = shot.depth_mm;
        let mut base = base;
        if let Some(g) = &grip {
            g.clear(&robot, q, &intr, &mut pred);
            grip_px += g.clear(&robot, q, &intr, &mut gt);
            base.self_mask = g.bits(&robot, q, &intr);
        }
        let mut fm = base.clone();
        fm.depth = pred.into();
        // 모델 깊이 스트림 표시(받는 쪽이 센서 전용 규칙을 끄고 깊이 모델 규칙을 씀)
        fm.flags |= slam::stream::MODEL_DEPTH;
        let mut fg = base;
        fg.depth = gt.into();
        if !wg.push(fg) || !wm.push(fm) {
            return Err("스트림 쓰기 실패".into());
        }
        k += 1;
        if (k - k0) % 40 == 0 {
            eprintln!("  {}/{} 장 · {:.0} 초", k - k0, path.len(), t0.elapsed().as_secs_f64());
        }
    }
        let src = if pi == 0 { &o.scene } else { o.then.as_ref().unwrap() };
        phases.push(serde_json::json!({"scene": src.to_string_lossy(), "frames": [k0, k],
            "viewed": places.iter().zip(&viewed).map(|((n, c, _), v)| serde_json::json!({"name": n, "at": [c[0], c[1]], "frames": v})).collect::<Vec<_>>()}));
    }
    wg.close();
    wm.close();
    eprintln!("집게 화소(깊이 지움): 장면마다 평균 {:.1} %", 100.0 * grip_px as f64 / (k.max(1) * 640 * 480) as f64);
    let j = ev.json();
    std::fs::write(dir.join("depth_eval.json"), serde_json::to_string_pretty(&j).unwrap()).map_err(|e| e.to_string())?;
    let ph = serde_json::json!({"phases": phases, "movers": movers});
    std::fs::write(dir.join("phases.json"), serde_json::to_string_pretty(&ph).unwrap()).map_err(|e| e.to_string())?;
    Ok((k, ph))
}

/// 지나가는 물체를 놓아 두는 장 수(그동안 제자리, 그다음 카메라가 바라보는 새 자리로)
const PASS_HOLD: usize = 4;

/// 카메라 가운데 시선이 책상에 닿는 점(x, y)
fn look_point(cam: &kin::Pose) -> [f64; 2] {
    // OpenGL 카메라: 시선 = −(r 의 열 2)
    let d = [-cam.r[0][2], -cam.r[1][2], -cam.r[2][2]];
    let t = if d[2] < -1e-3 { (kin::DESK_Z - cam.p[2]) / d[2] } else { 0.3 };
    [cam.p[0] + t * d[0], cam.p[1] + t * d[1]]
}

/// 장면 파일에 메쉬 한 줄(x, y, 방향 rad)을 더한 장면: 물체 폴더(assets)는 절대 경로로 바꿔 out 에 쓰고 읽는다
fn with_mesh(scene: &Path, mesh: &str, at: [f64; 2], yaw: f64, out: PathBuf) -> Result<sim::Scene, String> {
    let t = std::fs::read_to_string(scene).map_err(|e| format!("{}: {e}", scene.display()))?;
    let base = std::path::absolute(scene.parent().unwrap_or(Path::new("."))).map_err(|e| e.to_string())?;
    let mut s = String::new();
    for l in t.lines() {
        match l.strip_prefix("assets ") {
            Some(rel) => s += &format!("assets {}\n", base.join(rel.trim()).display()),
            None => s += &format!("{l}\n"),
        }
    }
    s += &format!("mesh {mesh} {:.4} {:.4} {yaw:.4}\n", at[0], at[1]);
    std::fs::write(&out, s).map_err(|e| e.to_string())?;
    sim::load_scene(&out)
}

/// 세계 점 p 가 이 장면에서 가리지 않고 보였나(정답 깊이로): 화면 안쪽 90 % 에 들고, 그 화소 정답 깊이가 p 보다 1.5 cm 넘게 앞서지 않음.
/// 물체가 빠진 자리면 p(옛 물체 윗면 높이)를 지나 책상이 보이므로 본 것으로 센다
fn place_viewed(cam: &kin::Pose, intr: &kin::Intr, depth_mm: &[u16], p: kin::V3) -> bool {
    let d = [p[0] - cam.p[0], p[1] - cam.p[1], p[2] - cam.p[2]];
    let r = &cam.r;
    // OpenCV 카메라 축 = (r 의 열 0, −열 1, −열 2)
    let col = |j: usize| r[0][j] * d[0] + r[1][j] * d[1] + r[2][j] * d[2];
    let (x, y, z) = (col(0), -col(1), -col(2));
    if z < 0.05 {
        return false;
    }
    let (u, v) = (intr.f * x / z + intr.cx - 0.5, intr.fy * y / z + intr.cy - 0.5);
    let (w, h) = (intr.w as f64, intr.h as f64);
    if !(0.05 * w..0.95 * w).contains(&u) || !(0.05 * h..0.95 * h).contains(&v) {
        return false;
    }
    let dz = depth_mm[v as usize * intr.w + u as usize] as f64 / 1000.0;
    dz > 0.0 && dz >= z - 0.015
}

pub fn ondevice_exe() -> PathBuf {
    let me = std::env::current_exe().unwrap_or_default();
    me.with_file_name(if cfg!(windows) { "ondevice.exe" } else { "ondevice" })
}

/// 점 지도 칸 기본값(m)
pub const VOX: f64 = 0.002;

/// 2. 기억 쌓기(뷰어 포함). stream = None 이면 표준 입력으로 받음(이어 붓기). exit: 입력이 끝나면 저장하고 끝냄. 로그는 이어 씀
fn spawn(o: &Opt, stream: Option<&Path>, mem: &Path, port: u16, log: &Path, exit: bool) -> Result<Child, String> {
    let f = std::fs::OpenOptions::new().create(true).append(true).open(log).map_err(|e| e.to_string())?;
    let mut c = Command::new(ondevice_exe());
    match stream {
        Some(s) => c.args(["--stream", &s.to_string_lossy(), "--stream-rate", "1"]),
        None => c.args(["--stream", "-"]).stdin(Stdio::piped()),
    };
    c.args(["--every", "1", "--scene-vox", &o.vox.to_string(), "--no-drop", "--max-depth", "1.2", "--min-depth", "0.1"])
        .args(["--floor-z", &kin::DESK_Z.to_string(), "--out", &mem.to_string_lossy(), "--serve", &port.to_string()]);
    if exit {
        c.arg("--serve-exit");
    }
    c.stdout(Stdio::null()).stderr(f).spawn().map_err(|e| format!("ondevice 실행 실패({}): {e}", ondevice_exe().display()))
}

/// 이어 붓기(--loops · --restart-at): 스트림 파일을 loops 번 읽어 장마다 시각 = 장 번호 × 0.1 s · 순번을 이어 밀고, 그 시각이 될 때까지 기다려 붓는다
/// (ondevice 가 밀리면 파이프가 막혀 붓기도 늦어진다: 걸린 시간 > 스트림 시간). restart 장에서 입력을 닫아 ondevice 를 끝내고(저장) 다시 띄운다.
/// 반환: 마지막 ondevice, 부은 장 수, 걸린 시간(초)
fn feed(o: &Opt, stream: &Path, mem: &Path, port: u16, log: &Path) -> Result<(Child, usize, f64), String> {
    use std::io::{Read, Write};
    let mut child = spawn(o, None, mem, port, log, o.exit || o.restart_at.is_some())?;
    let mut input = child.stdin.take().ok_or("ondevice 입력 없음")?;
    let t0 = Instant::now();
    let mut g = 0usize;
    for _ in 0..o.loops {
        let mut f = std::io::BufReader::with_capacity(1 << 22, std::fs::File::open(stream).map_err(|e| e.to_string())?);
        let mut head = [0u8; 8];
        while f.read_exact(&mut head).is_ok() {
            let len = u32::from_le_bytes(head[4..8].try_into().unwrap()) as usize;
            let mut b = head.to_vec();
            match &head[..4] {
                b"MMF1" => {
                    b.resize(len, 0);
                    f.read_exact(&mut b[8..]).map_err(|e| e.to_string())?;
                    let wh = u32::from_le_bytes(b[160..164].try_into().unwrap()) as usize * u32::from_le_bytes(b[164..168].try_into().unwrap()) as usize;
                    b.resize(len + 5 * wh, 0);
                    f.read_exact(&mut b[len..]).map_err(|e| e.to_string())?;
                    let t = g as f64 * 0.1;
                    b[16..24].copy_from_slice(&(g as u64 + 1).to_le_bytes());
                    b[24..32].copy_from_slice(&t.to_le_bytes());
                    if o.restart_at == Some(g) {
                        // 재시작: 입력을 닫으면 ondevice 가 기억을 저장하고 끝난다. 같은 기억 폴더로 다시 띄움
                        drop(input);
                        let st = child.wait().map_err(|e| e.to_string())?;
                        eprintln!("재시작: 장 {g} 에서 ondevice 끝남({st}), 같은 기억 폴더로 다시 띄움");
                        child = spawn(o, None, mem, port, log, o.exit)?;
                        input = child.stdin.take().ok_or("ondevice 입력 없음")?;
                    }
                    let wait = t - t0.elapsed().as_secs_f64();
                    if wait > 0.0 {
                        std::thread::sleep(Duration::from_secs_f64(wait));
                    }
                    g += 1;
                }
                b"MMJ1" => {
                    b.resize(len, 0);
                    f.read_exact(&mut b[8..]).map_err(|e| e.to_string())?;
                    b[8..16].copy_from_slice(&((g as f64 - 1.0).max(0.0) * 0.1).to_le_bytes());
                }
                m => return Err(format!("{}: 스트림 블록 {m:?} 를 이어 붓지 못함", stream.display())),
            }
            if input.write_all(&b).is_err() {
                return Err(format!("ondevice 가 입력을 받지 않음(로그 {})", log.display()));
            }
        }
    }
    drop(input);
    Ok((child, g, t0.elapsed().as_secs_f64()))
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
    crate::models::require_default()?;
    let dir = PathBuf::from("data/sim").join(&o.name);
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let (n, phases) = render(o, &dir)?;
    let mems = [PathBuf::from(format!("data/memory/{}_gt", o.name)), PathBuf::from(format!("data/memory/{}_model", o.name))];
    let streams = [dir.join("gt.mmf"), dir.join("model.mmf")];
    let logs = [dir.join("ondevice_gt.log"), dir.join("ondevice_model.log")];
    for i in 0..2 {
        let _ = std::fs::remove_dir_all(&mems[i]);
        let _ = std::fs::remove_file(&logs[i]);
    }
    let mut kids = vec![];
    if o.loops > 1 || o.restart_at.is_some() {
        eprintln!("기억 쌓는 중(장면 {n} 장 × {} 번 이어 붓기{}): 뷰어 http://<pc>:{}/?desk (모델 깊이) · :{}/?desk (정답 깊이)", o.loops,
            o.restart_at.map_or(String::new(), |k| format!(", 장 {k} 에서 다시 띄움")), o.ports[1], o.ports[0]);
        let res: Vec<Result<(Child, usize, f64), String>> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..2).map(|i| { let (st, me, lg) = (&streams[i], &mems[i], &logs[i]); sc.spawn(move || feed(o, st, me, o.ports[i], lg)) }).collect();
            hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("붓기 실패".into()))).collect()
        });
        for (i, r) in res.into_iter().enumerate() {
            let (c, frames, secs) = r?;
            kids.push(c);
            wait_done(&logs[i], &mut kids[i])?;
            // 부은 장 · 스트림 시간 · 다 쌓기까지 걸린 시간: 걸린 시간이 스트림 시간보다 길면 실시간을 못 따라감
            let done = secs.max(0.0);
            let j = serde_json::json!({"frames": frames, "stream_s": frames as f64 * 0.1, "fed_s": done, "loops": o.loops, "restart_at": o.restart_at});
            std::fs::write(mems[i].join("session.json"), serde_json::to_string_pretty(&j).unwrap()).map_err(|e| e.to_string())?;
            eprintln!("이어 붓기 {}: 장 {frames} · 스트림 {:.0} 초 · 부은 시간 {done:.0} 초", ["정답", "모델"][i], frames as f64 * 0.1);
        }
    } else {
        // 정답 깊이 → 모델 깊이 차례로(RADIO → SAM 3 분할이 한 프로세스에 GPU 약 5 GB: 둘을 함께 띄우면 GPU 를 나눠 쓰는 다른 작업이 밀림)
        eprintln!("기억 쌓는 중(장면 {n} 장, 초당 10 장, 정답 → 모델 깊이 차례로): 뷰어 http://<pc>:{}/?desk (모델 깊이) · :{}/?desk (정답 깊이)", o.ports[1], o.ports[0]);
        for i in 0..2 {
            kids.push(spawn(o, Some(&streams[i]), &mems[i], o.ports[i], &logs[i], o.exit)?);
            wait_done(&logs[i], &mut kids[i])?;
            if o.exit {
                let _ = kids[i].wait(); // 다음 것을 띄우기 전에 GPU 를 돌려받음
            }
        }
    }
    // 대본이 물체를 옮긴 장면: 끝 자리로 놓은 장면 파일(final.txt)이 판정의 진짜 장면
    let script = sim::load_scene(&o.scene)?;
    let fin = (!script.script.is_empty()).then(|| final_scene(&o.scene, &script, dir.join("final.txt"))).transpose()?;
    let mut res = vec![];
    for (i, mem) in mems.iter().enumerate() {
        let last = o.then.as_deref().or(fin.as_deref()).unwrap_or(&o.scene);
        let c = check::run(last, mem, kin::DESK_Z, None)?;
        std::fs::write(mem.join("check.json"), serde_json::to_string_pretty(&c).unwrap()).map_err(|e| e.to_string())?;
        let de = (i == 1).then(|| dir.join("depth_eval.json"));
        let q = quality::run(last, mem, kin::DESK_Z, &o.robot, de.as_deref())?;
        println!("\n== {} ({})", if i == 0 { "정답 깊이 지도" } else { "모델 깊이 지도" }, mem.display());
        check::print(&c);
        quality::print(&q);
        if o.then.is_some() {
            let f = crate::forget::run(&o.scene, last, mem, &phases)?;
            std::fs::write(mem.join("forget.json"), serde_json::to_string_pretty(&f).unwrap()).map_err(|e| e.to_string())?;
            crate::forget::print(&f);
        }
        if o.pass.is_some() {
            let g = crate::forget::ghosts(last, mem, kin::DESK_Z, &phases["movers"])?;
            std::fs::write(mem.join("ghosts.json"), serde_json::to_string_pretty(&g).unwrap()).map_err(|e| e.to_string())?;
            crate::forget::print_ghosts(&g);
        }
        if fin.is_some() || o.hold.is_some() {
            let v = crate::moved::run(&script, last, mem)?;
            std::fs::write(mem.join("moved.json"), serde_json::to_string_pretty(&v).unwrap()).map_err(|e| e.to_string())?;
            crate::moved::print(&v);
        }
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
    let f1 = |v: &serde_json::Value| v.as_f64().map(|x| format!("{x:.1} mm")).unwrap_or("-".into());
    row("가려진 부분 CD(관측 점만)", &|c, _| f1(&c["hidden_cd_obs_mm"]));
    row("가려진 부분 CD(완성 모양)", &|c, _| f1(&c["hidden_cd_shape_mm"]));
    row("완성 시간(물체당 중앙)", &|c, _| c["shape_ms_median"].as_f64().map(|x| format!("{x:.1} ms")).unwrap_or("-".into()));
}

/// 대본의 장 i 그리기 변환(장면 물체 + 끝의 손): 손이 든 물체는 손바닥 아래에, 옮긴 · 놓은 물체는 그 자리에, 사라진 물체는 책상 아래에,
/// 책상 밀림(shift)은 모든 물체에 더함
fn script_poses(s: &sim::Scene, i: usize) -> Vec<Option<[f64; 12]>> {
    let sc = &s.script;
    let tip = sc.hand_at(i);
    let d = sc.shift_at(i);
    let mut xf: Vec<Option<[f64; 12]>> = s
        .objs
        .iter()
        .enumerate()
        .map(|(j, o)| {
            if sc.held(i) == Some(j) {
                // 손바닥 밑면에 물체 윗면이 닿게 매달림(손이 없으면 책상 아래)
                let c = tip.map_or([0.0, 0.0, -2.0], |t| [t[0], t[1], t[2] - 0.5 * o.extent[2]]);
                return Some(sim::obj_pose(o, c, 0.0));
            }
            if sc.removed(j, i) {
                return Some(sim::obj_pose(o, [0.0, 0.0, -2.0], 0.0));
            }
            let at = sc.placed(j, i);
            (at.is_some() || d != [0.0; 2]).then(|| {
                let at = at.unwrap_or([o.center[0], o.center[1], o.yaw]);
                sim::obj_pose(o, [at[0] + d[0], at[1] + d[1], o.center[2]], at[2] - o.yaw)
            })
        })
        .collect();
    xf.push(Some(sim::hand_pose(tip, sc.person)));
    xf
}

/// 대본이 끝난 뒤의 진짜 장면 파일: 옮긴 물체의 mesh · box 줄을 끝 자리로(책상 밀림 더함) 바꾸고, 사라진 물체 줄과
/// 대본 줄(hold · move · hand · carry · person · remove · shift · light)은 뺀다.
/// 물체 폴더(assets)는 절대 경로로. 반환: 쓴 파일
fn final_scene(scene: &Path, s: &sim::Scene, out: PathBuf) -> Result<PathBuf, String> {
    let t = std::fs::read_to_string(scene).map_err(|e| format!("{}: {e}", scene.display()))?;
    let base = std::path::absolute(scene.parent().unwrap_or(Path::new("."))).map_err(|e| e.to_string())?;
    let mut txt = String::new();
    let mut j = 0;
    for l in t.lines() {
        let w: Vec<&str> = l.split_whitespace().collect();
        match w.first().copied() {
            Some("assets") => txt += &format!("assets {}\n", base.join(l.trim_start()["assets".len()..].trim()).display()),
            Some("hold" | "move" | "hand" | "carry" | "person" | "remove" | "shift" | "light") => {}
            Some(kind @ ("mesh" | "box")) => {
                let d = s.script.shift_at(usize::MAX);
                // 자리 칸: mesh 는 이름 뒤(1 = 이름), box 는 바로(x 가 1 번째)
                let at0 = if kind == "mesh" { 2 } else { 1 };
                if !s.script.removed(j, usize::MAX) {
                    let o = &s.objs[j];
                    let at = s.script.placed(j, usize::MAX).unwrap_or([o.center[0], o.center[1], o.yaw]);
                    let mut w: Vec<String> = w.iter().map(|x| x.to_string()).collect();
                    (w[at0], w[at0 + 1], w[at0 + 2]) = (format!("{:.4}", at[0] + d[0]), format!("{:.4}", at[1] + d[1]), format!("{:.4}", at[2]));
                    txt += &format!("{}\n", w.join(" "));
                }
                j += 1;
            }
            _ => txt += &format!("{l}\n"),
        }
    }
    std::fs::write(&out, txt).map_err(|e| e.to_string())?;
    Ok(out)
}

/// 사진 · 관절 시각 어긋남 상한(s): 카메라 서버가 드라이버 캡처 시각에 맞춰 관절값을 보간해 주므로 남는 것은 노출 길이(자동 노출 ≤ 33 ms)의 반쯤
const JITTER_S: f64 = 0.015;

/// 장면 k 의 시각 어긋남(−JITTER_S..JITTER_S, 장면 번호로 정해짐)
fn jitter(k: usize) -> f64 {
    let mut x = (k as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 29;
    JITTER_S * (2.0 * (x >> 11) as f64 / (1u64 << 53) as f64 - 1.0)
}
