//! `pam-arm pick-check <장면.txt> [--trials N] [--seed S] [--offset mm]`: `pam-arm pick-real` 의 집기(`real::pick`, 같은 코드)를 시뮬 팔로 끝까지 돌려 본다.
//!
//! 장면의 물체 하나가 믿는 자리다. 시도마다 진짜 물체를 ±offset(기본 15 mm) · ±15° 안에서 무작위로 옮겨 놓고(믿는 자리는 그대로),
//! 시뮬 팔([`SimArm`])이 실물 서보 서버와 같은 규약으로 움직인다:
//! - 흐름: 받은 틱 명령을 모델 각으로 되돌려 50 Hz 마다 물리(`phys::PhysScene::command`)에 그대로 건다. 서보 서버처럼 목표–실제가
//!   80 틱 넘게 세 번 이어지면 멈추고, 닫는 흐름 뒤에는 집게 실행기가 쥐며, 끝에 정착을 기다린다.
//! - 사진: 지금 물리 자세 · 물체 자리로 손목 카메라를 그린다(`sim::Renderer`). 카메라 보정 오차(시도마다 무작위 1 mm · 0.3°),
//!   빛 하나의 그림자(빛 쪽에서 그린 깊이로 그림자 지도), 흐림 · 잡음, D435 깊이(`depth::d435_sim`: 17 cm 안 없음 · 가짜 덩어리)를 얹는다.
//!
//! 끝에 성공(쥐고 40 mm 넘게 들림) 수, 그만둔 까닭, 다시 보기마다 찾은 자리와 그 순간 진짜 자리의 차(준비 · 집는 높이 따로)를 낸다.
//! 시도 FAR 번은 물체를 넓게 찾는 범위 밖(90 mm)에 놓아 그만두는지(그림자 · 집게를 물체로 잡지 않는지) 본다.
use crate::grip::Grip;
use crate::locate::Shape;
use crate::phys;
use crate::real::{self, Arm, Photo, Target};
use crate::sim::{self, Renderer};
use kin::{Intr, M3, Pose, Robot, V3};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

/// 서보 서버와 같은 충돌 정지(틱) · 닫는 흐름 문턱(틱)
const STOP_ERR: f64 = 80.0;
const STOP_N: u32 = 3;
const CLOSE_KEY: f64 = 100.0;
/// 들렸다 = 물체가 이만큼(m) 넘게 올라감(phys 의 LIFT_OK 와 같음)
const LIFT_OK: f64 = 0.04;
/// 닫기 전에 물체가 이만큼(m) 넘게 밀리면 쳐냄
const KNOCK: f64 = 0.015;
/// 그림자 밝기 배율 · 그림자 지도 치우침(m)
const SHADOW: f64 = 0.4;
const SHADOW_BIAS: f64 = 0.004;
/// 사진 잡음(±, 0–255) · 카메라 보정 오차(1 σ, m · rad)
const NOISE: f64 = 6.0;
const CAM_ERR_P: f64 = 0.001;
const CAM_ERR_R: f64 = 0.0052;

/// 시작 자세(모델 도, 관절 5 개): 실물 쉬는 자세에서 들어 올린 자세
pub(crate) const START_DEG: [f64; 5] = [0.0, -76.94, 52.97, 85.85, 0.0];
/// 자리 잡기(1 s) 동안 물체가 이보다 많이 움직이면(m) 장면이 틀림(쉬는 팔과 겹침 등)
const SETTLE_MOVE: f64 = 0.001;
/// 찾는 범위 밖 시도 수 · 거리(m)
const FAR: usize = 2;
const FAR_D: f64 = 0.09;

/// 결정적 난수(xorshift)
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    /// −1 … 1
    fn sym(&mut self) -> f64 {
        2.0 * self.next() - 1.0
    }
    /// 표준 정규(Box–Muller)
    fn gauss(&mut self) -> f64 {
        let (a, b) = (self.next().max(1e-12), self.next());
        (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
    }
}

fn hash(i: u64, salt: u64) -> f64 {
    let mut x = i.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ salt.wrapping_mul(0xD1B5_4A32_D192_ED03);
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 29;
    (x >> 11) as f64 / (1u64 << 53) as f64
}

/// 밖 카메라 자세(MuJoCo 틀): eye 에서 at 을 봄, 위쪽은 세계 x
fn look_at(eye: V3, at: V3) -> Pose {
    let f = kin::unit(kin::sub(at, eye));
    let x = kin::unit(kin::cross(f, [1.0, 0.0, 0.0]));
    let y = kin::cross(x, f);
    let z = kin::scale(f, -1.0);
    Pose { p: eye, r: [[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]] }
}

/// 시뮬 팔: 물리 + 손목 카메라 그리기, 실물 서보 · 카메라 서버와 같은 규약([`Arm`])
pub struct SimArm<'m> {
    robot: &'m Robot,
    ps: phys::PhysScene<'m>,
    scene: &'m sim::Scene,
    rd: &'m mut Renderer,
    target: usize,
    cam_err: (V3, M3),
    light: Pose,
    light_intr: Intr,
    shots: u64,
    /// 한 번이라도 닫는 흐름을 받았나
    closed: bool,
    z0: f64,
    /// 사진마다 그 순간 진짜 물체(x, y, 방향)
    pub truth: Vec<[f64; 3]>,
    /// 가장 높이 들린 높이(m) · 닫기 전 가장 크게 밀린 거리(m)
    pub max_lift: f64,
    pub knock: f64,
    /// 보낸 명령 수
    pub samples: usize,
}

impl<'m> SimArm<'m> {
    fn yaw0(&self) -> f64 {
        self.scene.objs[self.target].yaw
    }
    fn track(&mut self) {
        let p = self.ps.obj_pos(self.target);
        self.max_lift = self.max_lift.max(p[2] - self.z0);
        if !self.closed {
            self.knock = self.knock.max(self.ps.obj_moved(self.target));
        }
    }
}

impl Arm for SimArm<'_> {
    fn state(&mut self) -> Result<[f64; 6], String> {
        Ok(real::ticks(self.robot, &self.ps.arm()))
    }

    fn stream(&mut self, t: &[[f64; 6]], _torque_off: bool) -> Result<[f64; 6], String> {
        let now = self.state()?;
        let gap = (0..5).map(|i| (t[0][i] - now[i]).abs()).fold(0.0, f64::max);
        if gap > STOP_ERR {
            return Err(format!("stream start is {gap:.0} ticks from the current pose"));
        }
        let closing = t[t.len() - 1][5] < now[5] - CLOSE_KEY;
                // 닫는 동안 움직이는 턱이 물체를 고정 턱 쪽으로 미는 것은 계획한 일: 쳐냄은 처음 닫기 전까지만 잰다
        if closing {
            self.closed = true;
        }
        let mut bad = 0;
        for k in 1..t.len() {
            let g = self.ps.command(&real::model_q(self.robot, &t[k]));
            self.samples += 1;
            self.track();
            let a = self.state()?;
            let gt = real::ticks(self.robot, &g);
            let err = (0..5).map(|i| (gt[i] - a[i]).abs()).fold(0.0, f64::max);
            bad = if err > STOP_ERR { bad + 1 } else { 0 };
            if bad >= STOP_N {
                let here = self.ps.arm();
                for _ in 0..25 {
                    self.ps.command(&here);
                }
                return Err(format!("collision stop sample {k} err {err:.0}"));
            }
        }
        if closing {
            self.ps.hold_grip();
        }
        // 정착: 팔 관절이 0.2 s(10 명령) 동안 3 틱 안으로 멈출 때까지(1.5 s 까지) 마지막 명령 그대로
        let last = real::model_q(self.robot, &t[t.len() - 1]);
        let (mut prev, mut still) = (self.state()?, 0);
        for _ in 0..75 {
            self.ps.command(&last);
            self.track();
            let p = self.state()?;
            still = if (0..5).all(|i| (p[i] - prev[i]).abs() <= 3.0) { still + 1 } else { 0 };
            prev = p;
            if still >= 10 {
                break;
            }
        }
        self.state()
    }

    fn photo(&mut self) -> Result<Photo, String> {
        let q = self.ps.arm();
        let ticks = real::ticks(self.robot, &q);
        let qs = kin::ticks_to_rad(&ticks);
        let deltas = self.ps.deltas();
        let (w, h) = (self.rd.w, self.rd.h);
        let intr = self.robot.intrinsics(w, h);
        let c0 = self.robot.camera(&qs);
        let cam = Pose { p: kin::add(c0.p, self.cam_err.0), r: kin::mm(&c0.r, &self.cam_err.1) };
        self.rd.submit_from(self.robot, self.scene, &qs, &deltas, &cam, &intr);
        let shot = self.rd.finish();
        self.rd.submit_from(self.robot, self.scene, &qs, &deltas, &self.light, &self.light_intr);
        let lit = self.rd.finish();
        let mut rgb = shot.rgb.clone();
        // 그림자: 화소의 세계 점을 빛 카메라에 비춰, 빛 쪽 깊이보다 뒤면 그림자
        for v in 0..h {
            for u in 0..w {
                let i = v * w + u;
                let z = shot.depth_mm[i];
                if z == 0 {
                    continue;
                }
                let dir = intr.cam_dir(u as f64 + 0.5, v as f64 + 0.5);
                let p = kin::add(cam.p, kin::mv(&cam.r, kin::scale(dir, z as f64 * 1e-3)));
                let pc = kin::mtv(&self.light.r, kin::sub(p, self.light.p));
                let Some((lu, lv)) = self.light_intr.project_cam(pc) else { continue };
                if lu < 0.0 || lv < 0.0 || lu >= w as f64 || lv >= h as f64 {
                    continue;
                }
                let dl = lit.depth_mm[lv as usize * w + lu as usize];
                if dl > 0 && (dl as f64) * 1e-3 < -pc[2] - SHADOW_BIAS {
                    for c in 0..3 {
                        rgb[3 * i + c] = (rgb[3 * i + c] as f64 * SHADOW) as u8;
                    }
                }
            }
        }
        // 흐림(3 × 3) + 잡음
        let mut out = rgb.clone();
        self.shots += 1;
        for v in 0..h {
            for u in 0..w {
                for c in 0..3 {
                    let mut s = 0.0;
                    let mut n = 0.0;
                    for dv in -1i64..=1 {
                        for du in -1i64..=1 {
                            let (uu, vv) = (u as i64 + du, v as i64 + dv);
                            if uu >= 0 && vv >= 0 && (uu as usize) < w && (vv as usize) < h {
                                s += rgb[3 * (vv as usize * w + uu as usize) + c] as f64;
                                n += 1.0;
                            }
                        }
                    }
                    let i = 3 * (v * w + u) + c;
                    out[i] = (s / n + NOISE * (2.0 * hash(i as u64, self.shots) - 1.0)).clamp(0.0, 255.0) as u8;
                }
            }
        }
        let depth = crate::depth::d435_sim(&shot.depth_mm, &out, w, h, intr.f);
        let p = self.ps.obj_pos(self.target);
        self.truth.push([p[0], p[1], self.yaw0() + self.ps.obj_yaw(self.target)]);
        Ok(Photo { rgb: out, w, h, depth: Some(depth), ticks, id: self.truth.len() as u64 })
    }
}

/// 장면 파일의 첫 물체 줄 → (모양, 자리, 방향, 색, 이름)
fn first_object(path: &Path) -> Result<(Shape, [f64; 2], f64, [u8; 3], String), String> {
    let t = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    for line in t.lines() {
        let w: Vec<&str> = line.split_whitespace().collect();
        let n = |i: usize| w.get(i).and_then(|x| x.parse::<f64>().ok()).ok_or(format!("{}: 숫자 아님: {line}", path.display()));
        let col = |i: usize| -> Result<[u8; 3], String> { Ok([n(i)? as u8, n(i + 1)? as u8, n(i + 2)? as u8]) };
        match w.first().copied() {
            Some("cup") => return Ok((Shape::Cup { d: n(3)?, h: n(4)? }, [n(1)?, n(2)?], 0.0, col(6)?, w.get(10).unwrap_or(&"cup").to_string())),
            Some("cyl") => return Ok((Shape::Lying { len: n(4)?, wid: n(5)?, hei: n(6)? }, [n(1)?, n(2)?], n(3)?, col(7)?, w.get(11).unwrap_or(&"cylinder").to_string())),
            Some("box") => return Ok((Shape::Box { lx: n(4)?, ly: n(5)?, lz: n(6)? }, [n(1)?, n(2)?], n(3)?, col(7)?, w.get(11).unwrap_or(&"box").to_string())),
            _ => {}
        }
    }
    Err(format!("{}: cup · cyl · box 줄이 없음", path.display()))
}

fn stats(v: &mut [f64]) -> Value {
    if v.is_empty() {
        return json!(null);
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q = |f: f64| (v[((v.len() - 1) as f64 * f).round() as usize] * 10.0).round() / 10.0;
    json!({"n": v.len(), "median_mm": q(0.5), "p95_mm": q(0.95), "max_mm": q(1.0)})
}

pub fn run(v: &[String], robot_xml: PathBuf) -> Result<(), String> {
    let scene_path = PathBuf::from(v.get(1).ok_or("pam-arm pick-check <장면.txt> [--trials N] [--seed S] [--offset mm]")?);
    let opt = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1)).and_then(|s| s.parse::<u64>().ok());
    let trials = opt("--trials").unwrap_or(20) as usize;
    let off = opt("--offset").unwrap_or(15) as f64 / 1000.0;
    let mut rng = Rng(opt("--seed").unwrap_or(1).max(1).wrapping_mul(0x2545_F491_4F6C_DD1D));
    let (shape, c0, yaw0, col, name) = first_object(&scene_path)?;
    // 장면의 책상 · 팔 색 줄은 진짜 장면에 그대로(실물 흰 책상처럼 그린다)
    let extra: String = std::fs::read_to_string(&scene_path).map_err(|e| e.to_string())?.lines().filter(|l| l.starts_with("desk_color") || l.starts_with("arm_color") || l.starts_with("desk ")).map(|l| format!("{l}\n")).collect();
    let mut robot = kin::load(&robot_xml)?;
    robot.apply_calib(&crate::calib::default_path())?;
    let grip = Grip::open(&robot, &robot_xml);
    let stem = scene_path.file_stem().map_or("scene".into(), |s| s.to_string_lossy().into_owned());
    let root = PathBuf::from("data/pickcheck").join(format!("{stem}_{}", crate::source::now() as u64));
    std::fs::create_dir_all(&root).map_err(|e| e.to_string())?;
    let mut rows = vec![];
    // 시작 자세: 실물이 쉬는 자세에서 앞으로 나가기 전 들어 올리는 자세(START_DEG, 집게는 쉬는 자세 그대로). 쉬는 자세 그대로면
    // 쉬는 집게 · 카메라 몸통이 책상 6 mm 위 x 110–175 mm 에 있어 옮겨 놓은 물체와 겹친다
    let rest = real::model_q(&robot, &real::REST);
    let q0 = [START_DEG[0].to_radians(), START_DEG[1].to_radians(), START_DEG[2].to_radians(), START_DEG[3].to_radians(), START_DEG[4].to_radians(), rest[5]];
    let (mut err_pre, mut err_grasp) = (vec![], vec![]);
    let (mut ok_n, mut far_safe) = (0usize, 0usize);
    let mut fails: std::collections::BTreeMap<String, usize> = Default::default();
    for k in 0..trials + FAR {
        let far = k >= trials;
        // 진짜 물체: 시도 0 = 믿는 자리 그대로, 나머지 ±offset · ±15°, 끝 FAR 번 = 넓게 찾는 범위 밖
        let (dx, dy, dyaw) = if far {
            let a = rng.next() * std::f64::consts::TAU;
            (FAR_D * a.cos(), FAR_D * a.sin(), 0.0)
        } else if k == 0 {
            (0.0, 0.0, 0.0)
        } else {
            (off * rng.sym(), off * rng.sym(), 15f64.to_radians() * rng.sym())
        };
        let cam_err = (
            [CAM_ERR_P * rng.gauss(), CAM_ERR_P * rng.gauss(), CAM_ERR_P * rng.gauss()],
            kin::mm(&kin::mm(&kin::axis_angle([1.0, 0.0, 0.0], CAM_ERR_R * rng.gauss()), &kin::axis_angle([0.0, 1.0, 0.0], CAM_ERR_R * rng.gauss())), &kin::axis_angle([0.0, 0.0, 1.0], CAM_ERR_R * rng.gauss())),
        );
        // 빛: 물체 위 0.8 m, 높이각 50–75°, 방위 무작위
        let (el, az) = ((50.0 + 25.0 * rng.next()).to_radians(), rng.next() * std::f64::consts::TAU);
        let at = [c0[0], c0[1], kin::DESK_Z];
        let eye = kin::add(at, kin::scale([el.cos() * az.cos(), el.cos() * az.sin(), el.sin()], 0.8));
        let dir = root.join(format!("t{k:02}"));
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let truth_c = [c0[0] + dx, c0[1] + dy];
        let truth_file = dir.join("truth.txt");
        std::fs::write(&truth_file, format!("{extra}q {}\n{}\n", q0.map(|x| format!("{x:.6}")).join(" "), shape.scene_line(truth_c, yaw0 + dyaw, col, &name))).map_err(|e| e.to_string())?;
        let scene = sim::load_scene(&truth_file)?;
        let model = phys::Model::new(&robot_xml, &scene)?;
        let ps = phys::PhysScene::new(&model, &scene.q0)?;
        let p0 = ps.obj_pos(0);
        let z0 = p0[2];
        // 그림은 놓인 자리 + 자리 잡은 뒤 옮긴 만큼이라, 자리 잡기에서 물체가 옮겨지면 그림과 물리가 어긋난다
        let settle = (p0[0] - scene.objs[0].center[0]).hypot(p0[1] - scene.objs[0].center[1]);
        if settle > SETTLE_MOVE {
            return Err(format!("{}: 자리 잡기에서 물체가 {:.1} mm 옮겨짐(쉬는 팔과 겹침?)", truth_file.display(), settle * 1000.0));
        }
        // 렌더러는 장면 주소로 올린 장면을 알아본다: 시도마다 새로 만든다(같은 주소에 새 장면이 놓여도 옛 장면을 그리지 않게)
        let mut rd = Renderer::new(&robot_xml, 640, 480)?;
        let mut arm = SimArm {
            robot: &robot,
            ps,
            scene: &scene,
            rd: &mut rd,
            target: 0,
            cam_err,
            light: look_at(eye, at),
            light_intr: Intr::new(640, 480, 40.0),
            shots: k as u64 * 1000,
            closed: false,
            z0,
            truth: vec![],
            max_lift: 0.0,
            knock: 0.0,
            samples: 0,
        };
        let belief = Target { shape, c: c0, yaw: yaw0, name: name.clone(), others: vec![] };
        let mut log = vec![];
        let t0 = std::time::Instant::now();
        let r = real::pick(&mut arm, &robot, &robot_xml, grip.as_ref(), &dir, belief, None, &mut log);
        let secs = t0.elapsed().as_secs_f64();
        // 다시 보기 사진마다 찾은 자리 − 그 순간 진짜 자리
        let mut errs = vec![];
        for e in &log {
            let Some(tag) = e["look"].as_str() else { continue };
            let tr = e["photo"].as_u64().and_then(|i| arm.truth.get(i as usize - 1)).copied();
            let (Some(tr), Some(f)) = (tr, e["found"]["c_mm"].as_array()) else { continue };
            let d = (f[0].as_f64().unwrap_or(0.0) / 1000.0 - tr[0]).hypot(f[1].as_f64().unwrap_or(0.0) / 1000.0 - tr[1]) * 1000.0;
            errs.push(json!({"look": tag, "err_mm": (d * 10.0).round() / 10.0}));
            if tag.starts_with("grasp") {
                err_grasp.push(d);
            } else {
                err_pre.push(d);
            }
        }
        let held = r.as_ref().ok().and_then(|x| x["held"].as_bool()).unwrap_or(false);
        let success = held && arm.max_lift >= LIFT_OK;
        let knocked = arm.knock > KNOCK;
        let why = match &r {
            Ok(x) => x["why"].as_str().map(String::from),
            Err(e) => Some(e.clone()),
        };
        if far {
            // 범위 밖: 그만두고 물체를 건드리지 않아야 한다
            if !held && !knocked {
                far_safe += 1;
            }
        } else if success {
            ok_n += 1;
        } else {
            *fails.entry(if knocked { "knocked".into() } else { why.clone().unwrap_or_else(|| "not_lifted".into()) }).or_default() += 1;
        }
        let row = json!({"trial": k, "far": far, "truth_offset_mm": [(dx * 10000.0).round() / 10.0, (dy * 10000.0).round() / 10.0], "truth_dyaw_deg": (dyaw.to_degrees() * 10.0).round() / 10.0,
            "success": success, "held": held, "lift_mm": (arm.max_lift * 10000.0).round() / 10.0, "knock_mm": (arm.knock * 10000.0).round() / 10.0, "why": why,
            "back_to_start": r.as_ref().ok().map(|x| x["back_to_start"].clone()), "samples": arm.samples, "loc": errs, "secs": (secs * 10.0).round() / 10.0});
        eprintln!("{stem} 시도 {k}: {}", row);
        std::fs::write(dir.join("log.json"), serde_json::to_string_pretty(&json!({"row": row, "log": log, "truth": arm.truth})).unwrap()).ok();
        rows.push(row);
    }
    let out = json!({"scene": scene_path, "trials": trials, "success": ok_n, "success_rate": ok_n as f64 / trials.max(1) as f64, "fails": fails,
        "far_trials": FAR, "far_safe_abort": far_safe, "loc_error_look": stats(&mut err_pre), "loc_error_grasp": stats(&mut err_grasp), "dir": root, "rows": rows});
    std::fs::write(root.join("summary.json"), serde_json::to_string_pretty(&out).unwrap()).ok();
    let mut short = out.clone();
    short.as_object_mut().unwrap().remove("rows");
    println!("{}", serde_json::to_string(&short).unwrap());
    Ok(())
}
