//! `pam-arm pick-real <x mm> <y mm> [--shape box|cup|cyl] [--d mm] [--l mm] [--w mm] [--h mm] [--yaw deg] [--name 낱말] [--arm host:port] [--go]`:
//! 시뮬이 검증한 집기를 실물 팔로 그대로 옮긴다.
//!
//! 1. 지금 자세(서보 틱)를 시작으로, 물체 자리 · 모양으로 만든 장면에서 `plan pick` 을 돌린다. 물리가 검증한 50 Hz 명령 흐름
//!    (`physics.trajectory`: 올라서기 선 → 준비 → 벌림 → 접근 축을 따라 곧게 내리기(중간에 다시 보기 자리 look) → 닫기 → 곧게 들기)을
//!    틱으로 바꿔 서보 서버의 흐름 실행(7757 `stream`)으로 그대로 보낸다. 흐름은 물리의 다시 보기 머묾(look · grasp 끝)에서 끊어 보낸다.
//! 2. look(물체가 손목 사진 안에 다 들어오고 두 턱이 윗면 위인 내리기 선의 점)에서 물체를 모델 맞추기로 다시 찾는다(`crate::locate`).
//!    PRE_TOL 넘게 다르면 내려온 선을 거꾸로 준비 자세로 올라가 그 자리로 다시 계획 · 검증하고 다시 간다. 못 찾으면 같은 사진을 넓게(70 mm,
//!    물체 12 % 만 보여도) 찾고, 없으면 준비 자세 사진으로 넓게 찾아 그 자리로 카메라를 옮겨(다시 계획) 다시 잰다. 믿는 자리에서 계획이 안 서면
//!    둘레 10–30 mm 자리의 계획으로 찾으러 간다.
//! 3. 곧게 내려가 집는 높이에서 닫기 전 확인: 계획한 물체 자리(두 턱 사이)와 찾은 자리를 견준다. GRASP_TOL 안이면 닫고,
//!    ABORT_TOL 안이면 내려온 선을 거꾸로 올라가 다시 계획 · 검증해 다시 look 으로, 그 밖이거나 못 찾으면 그만둔다(다시 계획은 REPLANS 번까지).
//! 4. 닫는다. 집게 틱이 빈손 닫힘(EMPTY_CLOSED) + HELD_MARGIN 아래면 빈손. 곧게 들어 다시 본다. 든 길을 거꾸로 내려놓고 벌린다.
//! 5. 어떻게 끝났든 지금까지 간 명령 흐름을 거꾸로 되짚어 시작 자세로 가서 토크를 끈다.
//!
//! 팔과는 [`Arm`] 의 세 함수(상태 · 흐름 · 사진)로만 이야기한다: [`Tcp`] = 서버 셋(`--arm` 바탕 주소: 상태 · 카메라 · 동작 = 포트, +1, +2.
//! 기본 실물 127.0.0.1:7755, 쌍둥이 팔 `pam-arm twin` 이면 127.0.0.1:17755), 시뮬 안 팔 = `crate::pickcheck`.
//! `--go` 가 없으면 계획만 보여 주고 팔은 움직이지 않는다.
use crate::grip::Grip;
use crate::locate::{self, Found, Shape, View};
use kin::Robot;
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// 집게: 빈손으로 끝까지 닫으면 멈추는 틱(테이프 감은 패드), 그보다 이만큼 넘게 벌어져 있으면 쥠(섭동 관문의 물리 판정과 같은 문턱)
const EMPTY_CLOSED: f64 = kin::GRIP_EMPTY_TICK;
const HELD_MARGIN: f64 = kin::GRIP_HELD_MARGIN;
/// 다시 보기 자리(look): 이보다 멀면(m) 그 자리로 다시 계획, 방향은 이보다 크게(rad) 다르면
const PRE_TOL: f64 = 0.002;
const PRE_YAW_TOL: f64 = 0.0873;
/// 닫기 전 확인: 이 안이면(m) 닫음, 이 밖이면 그만둠, 그 사이면 올라가 다시 계획.
/// 닫는 문턱은 계획의 섭동 관문이 relook 으로 견딘 자리 오차(phys::Exec::Relook)와 같다
const GRASP_TOL: f64 = crate::phys::Exec::Relook.residual().0;
const ABORT_TOL: f64 = 0.020;
/// 다시 계획 횟수 상한(look · 닫기 전 확인 합쳐)
const REPLANS: usize = 4;
/// 믿는 자리에서 계획이 안 설 때 대신 계획해 볼 둘레(m)
const NEAR_RINGS: [f64; 3] = [0.01, 0.02, 0.03];
/// 찾는 범위(m): 다시 보기 자리(계획 자리 둘레) · 집는 높이
const PRE_RADIUS: f64 = 0.030;
const GRASP_RADIUS: f64 = 0.025;
/// 다시 보기마다 사진 수(가운데 값)
const SHOTS: usize = 3;

/// 손목 사진 한 장: RGB8, 깊이 mm(컬러에 맞춤, 없으면 None), 찍은 때 서보 틱
pub struct Photo {
    pub rgb: Vec<u8>,
    pub w: usize,
    pub h: usize,
    pub depth: Option<Vec<u16>>,
    pub ticks: [f64; 6],
    /// 사진 번호(팔이 매김, 기록에서 사진을 가리킨다)
    pub id: u64,
}

/// 팔: 상태 · 50 Hz 흐름 실행 · 손목 사진. 흐름의 첫 줄은 지금 자리(서버가 80 틱 넘게 다르면 거절), 끝나면 정착한 자세(틱)
pub trait Arm {
    fn state(&mut self) -> Result<[f64; 6], String>;
    fn stream(&mut self, ticks: &[[f64; 6]], torque_off: bool) -> Result<[f64; 6], String>;
    fn photo(&mut self) -> Result<Photo, String>;
}

/// 실물(또는 같은 규약의 쌍둥이 서버): 상태 · 동작 · 카메라 주소
pub struct Tcp {
    pub state: String,
    pub motion: String,
    pub camera: String,
}

impl Tcp {
    /// 동작 요청 한 줄 → 동작 포트, 끝나면 답 한 줄(기록 경로 "trace" 포함)
    pub fn request(&self, req: &Value) -> Result<Value, String> {
        let mut s = TcpStream::connect(&self.motion).map_err(|e| format!("서보 서버 {}: {e}", self.motion))?;
        s.set_read_timeout(Some(Duration::from_secs(600))).ok();
        writeln!(s, "{req}").map_err(|e| e.to_string())?;
        let mut l = String::new();
        BufReader::new(s).read_line(&mut l).map_err(|e| e.to_string())?;
        serde_json::from_str(&l).map_err(|e| e.to_string())
    }
}

impl Arm for Tcp {
    fn state(&mut self) -> Result<[f64; 6], String> {
        let mut s = TcpStream::connect(&self.state).map_err(|e| format!("서보 서버 {}: {e}", self.state))?;
        s.set_read_timeout(Some(Duration::from_secs(2))).ok();
        s.write_all(b"{\"cmd\":\"state\"}\n").map_err(|e| e.to_string())?;
        let mut l = String::new();
        BufReader::new(s).read_line(&mut l).map_err(|e| e.to_string())?;
        let v: Value = serde_json::from_str(&l).map_err(|e| e.to_string())?;
        let p = v["pos"].as_array().filter(|a| a.len() == 6).ok_or("서보 상태 없음")?;
        Ok(std::array::from_fn(|i| p[i].as_f64().unwrap_or(2047.0)))
    }
    fn stream(&mut self, ticks: &[[f64; 6]], torque_off: bool) -> Result<[f64; 6], String> {
        let v = self.request(&json!({"stream": ticks, "dt": 1.0 / crate::phys::CMD_HZ as f64, "torque_off_end": torque_off}))?;
        if v["ok"] != true {
            return Err(format!("서보 서버가 멈춤: {}", v["why"]));
        }
        let p = v["pos"].as_array().filter(|a| a.len() == 6).ok_or("자세 없음")?;
        Ok(std::array::from_fn(|i| p[i].as_f64().unwrap_or(2047.0)))
    }
    fn photo(&mut self) -> Result<Photo, String> {
        // 서보 서버는 정착(0.2 s 멈춤)을 보고 답한다. 카메라 노출 · 전송 지연만큼 더 기다린 뒤 찍는다
        std::thread::sleep(Duration::from_millis(300));
        let (jpg, pos, depth) = crate::source::grab_frame(&self.camera).map_err(|e| format!("카메라 {}: {e}", self.camera))?;
        let img = image::load_from_memory(&jpg).map_err(|e| e.to_string())?.to_rgb8();
        let (w, h) = (img.width() as usize, img.height() as usize);
        let ticks = match pos {
            Some(p) => std::array::from_fn(|i| p[i]),
            None => self.state()?,
        };
        // 사진 번호: 이 프로세스에서 찍은 차례
        static SHOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let id = SHOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        Ok(Photo { rgb: img.into_raw(), w, h, depth: depth.filter(|d| d.len() == w * h), ticks, id })
    }
}

/// 쉬는 자세(틱): 실물 팔이 토크 끈 채 놓이는 자세. 쌍둥이 팔도 여기서 시작한다
pub const REST: [f64; 6] = [2045.0, 1424.0, 2962.0, 2810.0, 2072.0, 1477.0];

/// 모델 관절각(rad, 6; plan pick 의 단위) → 서보가 받는 정수 틱(관절 영점 보정 뺌)
pub fn ticks(robot: &Robot, q: &[f64; 6]) -> [f64; 6] {
    let mut t = kin::ticks_from_model(&robot.joint_offset, q);
    t[5] = t[5].clamp(kin::GRIP_TICK0, 2768.0);
    t.map(f64::round)
}

/// 서보 틱 → 모델 관절각(ticks 의 거꿀)
pub fn model_q(robot: &Robot, t: &[f64; 6]) -> [f64; 6] {
    kin::model_from_ticks(&robot.joint_offset, t)
}

/// 집을 물체(믿는 자리 · 방향 · 모양 · 물리 재질 이름)
#[derive(Clone, Debug)]
pub struct Target {
    pub shape: Shape,
    pub c: [f64; 2],
    pub yaw: f64,
    pub name: String,
    /// 책상의 다른 물체(기억 폴더 `--mem` 의 살아 있는 물체): 집기 · 놓기 계획의 물리 장면과 옮기기 길 검사에 장애물로 넣는다
    pub others: Vec<crate::act::Obj>,
}

impl Target {
    /// 자리 c 둘레(이 물체 반지름 + OTHER_CLEAR) 밖의 다른 물체: 집을 물체 자신 · 그 조각은 장애물에서 뺀다
    fn others_away(&self, c: [f64; 2]) -> Vec<crate::act::Obj> {
        let r = self.shape.half_width() + OTHER_CLEAR;
        self.others.iter().filter(|o| (o.c[0] - c[0]).hypot(o.c[1] - c[1]) > r + 0.5 * o.wid.min(o.len)).cloned().collect()
    }
    /// 든 물체 상자: (가로 반너비, 집게 끝 아래 깊이, 위 높이) m
    fn held_box(&self) -> (f64, f64, f64) {
        (self.shape.half_width() + 0.005, self.shape.height() + 0.005, 0.01)
    }
}

/// 장애물로 넣지 않는 둘레(m): 집을 물체 반지름 밖으로 이만큼(기억의 그 물체 조각 · 자리 오차)
const OTHER_CLEAR: f64 = 0.015;

/// 검증한 계획: 틱 흐름, 명령마다 경유점 번호, 경유점 이름, 계획 JSON 의 grasp
pub struct Plan {
    pub q: Vec<[f64; 6]>,
    pub wp: Vec<usize>,
    pub names: Vec<String>,
    pub grasp: Value,
    /// 이 계획이 집으러 가는 물체 자리 · 방향
    pub c: [f64; 2],
    pub yaw: f64,
}

impl Plan {
    fn idx(&self, name: &str) -> Result<usize, String> {
        self.names.iter().position(|n| n == name).ok_or(format!("계획에 {name} 없음"))
    }
    /// 첫 다시 보기 자리: 내리기 선의 look(없으면 open)
    fn look(&self) -> Result<usize, String> {
        self.idx("look").or_else(|_| self.idx("open"))
    }
    /// 경유점 a(제외) ~ b(포함) 의 명령, 앞에 a 끝 명령(흐름의 첫 줄 = 서 있는 자리)
    fn chunk(&self, a: Option<usize>, b: usize) -> Vec<[f64; 6]> {
        let s = match a {
            None => 0,
            Some(a) => self.wp.iter().rposition(|&w| w <= a).unwrap_or(0),
        };
        let e = self.wp.iter().rposition(|&w| w <= b).unwrap_or(0);
        self.q[s..=e].to_vec()
    }
}


/// 계획 · 보기 장면 글(`sim::load_scene` 형식): 시작 자세(rad) q0, 물체 t(첫 물체 = 집을 것), 다른 물체는 기억 상자 그대로(밑 높이 · 키, 이름 other<id>)
fn scene_text(t: &Target, q0: &[f64; 6]) -> String {
    let mut text = format!("q {}\n{}\n", q0.map(|x| format!("{x:.6}")).join(" "), t.shape.scene_line(t.c, t.yaw, [30, 120, 220], &t.name));
    for o in t.others_away(t.c) {
        let z = (o.bottom - kin::DESK_Z).max(0.0);
        text += &format!("box {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} 128 128 128 {z:.4} other{}\n", o.c[0], o.c[1], o.yaw, o.len.max(0.005), o.wid.max(0.005), (o.top - o.bottom).max(0.005), o.id);
    }
    text
}

/// 책상 점 보기(지도가 그 자리를 깊이로 보게): 손목 카메라가 그 점을 내려다보는 자세로 가서 LOOK_HOLD_S 머문다. 놓은 물체는 집게 턱
/// 바로 아래라 깊이 최소 거리 안이고, 높은 훑기는 받침 가까운 책상(x 180 mm 둘레)을 못 본다.
/// 보기 자세는 실물 높은 훑기 자세의 무리(어깨 들기 LOOK_LIFT · 팔꿈치 LOOK_ELBOW · 손목 굽힘 LOOK_FLEX 틱 범위, 손목 돌림은 쉬는 자세 그대로,
/// 어깨 회전은 그 점 쪽) 격자에서, 그 점이 사진 가운데에 가장 가깝고(가장자리 LOOK_EDGE 몫 안) 카메라에서 LOOK_Z 범위인 것.
/// 가는 길은 옮기기와 같은 검사(act::carry_path: 팔 메쉬가 책상 · 물체에서 떨어짐, 닿으면 올라 지남). 못 찾으면 건너뜀(false).
/// IK 로 푼 보기 자세(around::safe_path)는 어깨를 뒤로 젖히고 손목을 −90° 돌려(쌍둥이 팔 955 · 1004 틱) 손목 돌림 부하 608 로
/// 되짚기 첫머리에 충돌 정지했다
const LOOK_LIFT: (f64, f64) = (1450.0, 1850.0);
const LOOK_ELBOW: (f64, f64) = (1750.0, 2650.0);
const LOOK_FLEX: (f64, f64) = (2700.0, 3117.0);
const LOOK_GRID: usize = 9;
const LOOK_PAN: f64 = 0.3;
const LOOK_PAN_N: usize = 7;
const LOOK_HOLD_S: f64 = 5.0;
const LOOK_EDGE: f64 = 0.1;
const LOOK_Z: (f64, f64) = (0.17, 0.45);
/// 보는 동안 집게 틱(벌림): 집기 계획의 벌림(2080–2103)과 같은 쪽
const LOOK_GRIP: f64 = 2100.0;
#[allow(clippy::too_many_arguments)]
fn look_at_spot(arm: &mut dyn Arm, robot: &Robot, robot_xml: &Path, grip: Option<&Grip>, dir: &Path, t: &Target, spot: [f64; 2], path: &mut Path_, log: &mut Vec<Value>, what: &str) -> Result<bool, String> {
    let here = arm.state()?;
    let intr = robot.intrinsics(640, 480);
    let p = [spot[0], spot[1], kin::DESK_Z];
    // 어깨 회전: 그 점 방위(모델 각) 둘레 ±LOOK_PAN rad(카메라가 집게 옆에 달려 가운데가 비켜 있음)
    let mut q_pan = model_q(robot, &REST);
    let az = spot[1].atan2(spot[0]);
    let g = |r: (f64, f64), k: usize| r.0 + (r.1 - r.0) * k as f64 / (LOOK_GRID - 1) as f64;
    // 집게 턱이 가리는 화소(카메라가 집게에 붙어 턱 자리는 집게 각으로만 정해짐): 그 점의 물체 둘레가 턱에 걸리는 자세는 뺀다
    // 보는 동안 집게는 벌린다(LOOK_GRIP 틱 이상): 닫힌 턱은 사진 가운데를 가린다. 가는 길에 팔이 움직이며 벌리고, 되짚으면 움직이며 닫는다
    let grip_t = here[5].max(LOOK_GRIP);
    let jaw: Option<Vec<bool>> = grip.map(|gp| {
        let mut d = vec![1u16; 640 * 480];
        let mut gq = REST;
        gq[5] = grip_t;
        gp.clear(robot, &model_q(robot, &gq), &intr, &mut d);
        d.iter().map(|&x| x == 0).collect()
    });
    let rad = t.shape.half_width() + 0.01;
    let mut best: Option<(f64, [f64; 6])> = None;
    for a in 0..LOOK_PAN_N {
        q_pan[0] = az + LOOK_PAN * (2.0 * a as f64 / (LOOK_PAN_N - 1) as f64 - 1.0);
        let pan = ticks(robot, &q_pan)[0];
        for i in 0..LOOK_GRID {
            for j in 0..LOOK_GRID {
                for k in 0..LOOK_GRID {
                    let tk = [pan, g(LOOK_LIFT, i), g(LOOK_ELBOW, j), g(LOOK_FLEX, k), REST[4], grip_t];
                    let q = model_q(robot, &tk);
                    let Some((u, v, z)) = intr.project(&robot.camera(&q), p) else { continue };
                    let inside = u > LOOK_EDGE * 640.0 && u < (1.0 - LOOK_EDGE) * 640.0 && v > LOOK_EDGE * 480.0 && v < (1.0 - LOOK_EDGE) * 480.0;
                    if !inside || z < LOOK_Z.0 || z > LOOK_Z.1 || robot.tcp(&q).p[2] < kin::DESK_Z + 0.08 {
                        continue;
                    }
                    if let Some(m) = &jaw {
                        let rp = (intr.f * rad / z).ceil() as i64;
                        let hit = (-rp..=rp).step_by(2).any(|dy| (-rp..=rp).step_by(2).any(|dx| {
                            let (x, y) = (u as i64 + dx, v as i64 + dy);
                            dx * dx + dy * dy <= rp * rp && (0..640).contains(&x) && (0..480).contains(&y) && m[(y * 640 + x) as usize]
                        }));
                        if hit {
                            continue;
                        }
                    }
                    let off = (u - 320.0).hypot(v - 240.0);
                    if best.is_none_or(|b| off < b.0) {
                        best = Some((off, tk));
                    }
                }
            }
        }
    }
    let Some((off, view)) = best else {
        log.push(json!({"look_spot": what, "spot_mm": [spot[0] * 1000.0, spot[1] * 1000.0], "skipped": "보기 자세 없음"}));
        return Ok(false);
    };
    // 가는 길 검사: 다른 물체와 그 점의 물체(놓인 것)를 장애물로
    let u = Target { c: spot, ..t.clone() };
    let f = dir.join("look_scene.txt");
    std::fs::write(&f, scene_text(&u, &model_q(robot, &here))).map_err(|e| e.to_string())?;
    let objs = crate::act::source(&f, kin::DESK_Z)?.0;
    let rd = crate::sim::Renderer::new(robot_xml, 4, 4)?;
    // 길은 집게를 닫은 채로 찾고(책상 가까운 시작 자세에서 벌리면 움직이는 턱이 책상 · 물체 쪽으로 쓸린다), 마지막 길의 뒤쪽 절반에서 벌린다
    let mut vc = view;
    vc[5] = here[5];
    let found = crate::act::carry_path(robot, &rd, model_q(robot, &here), model_q(robot, &vc), &objs, (0.0, 0.0, 0.0)).and_then(|(w, info)| {
        let mut wt: Vec<[f64; 6]> = w.iter().enumerate().map(|(i, q)| if i == 0 { here } else { let mut x = ticks(robot, q); x[5] = here[5]; x }).collect();
        let pre = wt[wt.len() - 2];
        let last = wt.len() - 1;
        wt[last] = std::array::from_fn(|j| if j == 5 { here[5] } else { 0.5 * (pre[j] + vc[j]) });
        wt.push(view);
        let wr: Vec<[f64; 6]> = wt.iter().map(|x| model_q(robot, x)).collect();
        match crate::act::carry_hits(robot, &rd, &wr, &objs, (0.0, 0.0, 0.0)) {
            (0, _) => Ok((wt, info)),
            (_, h) => Err(format!("집게를 벌리는 길이 닿음: {}", h.unwrap_or(Value::Null))),
        }
    });
    let (wt, info) = match found {
        Ok(x) => x,
        Err(e) => {
            log.push(json!({"look_spot": what, "spot_mm": [spot[0] * 1000.0, spot[1] * 1000.0], "skipped": format!("가는 길 없음: {e}")}));
            return Ok(false);
        }
    };
    let mut s = vec![here];
    for k in 1..wt.len() {
        let a = *s.last().unwrap();
        s.extend(carry_line(&a, &wt[k]).into_iter().skip(1));
    }
    let last = *s.last().unwrap();
    s.extend(std::iter::repeat_n(last, (LOOK_HOLD_S * crate::phys::CMD_HZ as f64) as usize));
    path.forward(arm, &s, log, what)?;
    log.push(json!({"look_spot": what, "spot_mm": [spot[0] * 1000.0, spot[1] * 1000.0], "view_ticks": view.map(|x| x.round()), "center_off_px": off.round(), "path": info}));
    Ok(true)
}

/// 지금 자세(틱)에서 물체를 집는 계획을 세우고 물리로 검증한다(plan pick 과 같은 계산). 검증을 통과한 것만
pub fn plan(dir: &Path, robot_xml: &Path, robot: &Robot, t: &Target, start: &[f64; 6]) -> Result<(Value, Plan), String> {
    let scene = dir.join("scene.txt");
    let q0 = model_q(robot, start);
    let text = scene_text(t, &q0);
    std::fs::write(&scene, text).map_err(|e| e.to_string())?;
    let j = crate::act::plan_pick(&crate::act::PickOpt { mem: &scene, id: 0, floor_z: kin::DESK_Z, robot: robot_xml, scene: None, shots: None, record: 0, at: 0.0, exec: crate::phys::Exec::Relook })?;
    if j["status"] != "ok" || j["physics"]["ok"] != true {
        return Err(format!("계획 실패: {} (물리 {})", j["status"], j["physics"]["ok"]));
    }
    let tr = &j["physics"]["trajectory"];
    let qs = tr["q_rad"].as_array().ok_or("계획에 trajectory 없음")?;
    let mut q: Vec<[f64; 6]> = qs
        .iter()
        .map(|r| {
            let a = r.as_array().filter(|a| a.len() == 6).ok_or("trajectory 줄")?;
            Ok(ticks(robot, &std::array::from_fn(|i| a[i].as_f64().unwrap_or(0.0))))
        })
        .collect::<Result<_, String>>()?;
    // 첫 줄 = 서 있는 자리 그대로(되돌린 틱의 반올림 차이 없이)
    q[0] = *start;
    let wp = tr["wp"].as_array().ok_or("trajectory 에 wp 없음")?.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect();
    let names = tr["waypoints"].as_array().ok_or("trajectory 에 waypoints 없음")?.iter().map(|x| x.as_str().unwrap_or("").to_string()).collect();
    let p = Plan { q, wp, names, grasp: j["grasp"].clone(), c: t.c, yaw: t.yaw };
    Ok((j, p))
}

/// 계획 JSON 의 물리 검증 요약(기록용): 후보 · 성공 수, 고른 후보의 힘 여유 · 결과
fn plan_summary(j: &Value) -> Value {
    let p = &j["physics"];
    json!({"candidates": p["candidates"], "succeeded": p["succeeded"], "margin": p["margin"], "lift_mm": p["result"]["lift_mm"], "slip_mm": p["result"]["slip_mm"]})
}

/// 간 길: 지금까지 보낸 명령(틱)을 차례대로 쌓는다. 거꾸로 가는 흐름은 쌓인 것을 덜어 낸다
struct Path_ {
    q: Vec<[f64; 6]>,
}

impl Path_ {
    /// 앞으로: 흐름(첫 줄 = 서 있던 자리)을 보내고 쌓는다. 서보가 멈췄으면 지금 자세에 가장 가까운 명령까지만 쌓는다
    fn forward(&mut self, arm: &mut dyn Arm, s: &[[f64; 6]], log: &mut Vec<Value>, what: &str) -> Result<[f64; 6], String> {
        let r = arm.stream(s, false);
        let upto = match &r {
            Ok(_) => s.len(),
            Err(_) => arm.state().map(|p| nearest(s, &p) + 1).unwrap_or(1),
        };
        if self.q.is_empty() {
            self.q.push(s[0]);
        }
        self.q.extend_from_slice(&s[1..upto]);
        log.push(json!({"move": what, "samples": s.len(), "ok": r.is_ok(), "pos": r.as_ref().ok(), "why": r.as_ref().err()}));
        r
    }
    /// 거꾸로 n 명령 되짚기(쌓인 끝에서). 첫 줄 = 지금 쌓인 끝
    fn back(&mut self, arm: &mut dyn Arm, n: usize, torque_off: bool, log: &mut Vec<Value>, what: &str) -> Result<[f64; 6], String> {
        let k = self.q.len().saturating_sub(n + 1);
        let s: Vec<[f64; 6]> = self.q[k..].iter().rev().copied().collect();
        let r = arm.stream(&s, torque_off);
        log.push(json!({"move": what, "samples": s.len(), "ok": r.is_ok(), "pos": r.as_ref().ok(), "why": r.as_ref().err()}));
        if r.is_ok() {
            self.q.truncate(k + 1);
        }
        r
    }
}

/// 되짚기 흐름(끝에서 앞으로 보낸다)의 집게: 한 번 벌린 뒤로는 다시 닫지 않는다(지금 읽은 끝 명령은 그대로).
/// 집기 길은 준비 자세에서 팔이 선 채 집게만 벌렸다: 그대로 거꾸로 하면 같은 자리에서 팔이 선 채 집게를 시작 틱까지 닫고 멈춰,
/// 손목 흐름의 쥠 판정(held.rs)이 쥠으로 보아 지도가 방금 놓은 물체를 들고 갔다(쌍둥이 팔). 쥔 채 되짚을 때 내려놓기 · 벌리기 전 명령은 그대로
fn keep_open(q: &mut [[f64; 6]]) {
    let mut m = f64::NEG_INFINITY;
    for c in q.iter_mut().rev().skip(1) {
        m = m.max(c[5]);
        c[5] = m;
    }
}

/// 흐름에서 자세 p 에 가장 가까운 명령 번호(관절 6 개 · 집게 포함 최대 차, 같으면 나중 명령).
/// 든 자세는 팔 관절이 준비 자세(벌린 집게)와 같다: 집게를 빼고 재면 앞의 준비 자세로 잘라 되짚기 첫 명령이 든 높이에서 집게를 벌렸다
fn nearest(s: &[[f64; 6]], p: &[f64; 6]) -> usize {
    (0..s.len()).min_by_key(|&i| ((0..6).map(|j| (s[i][j] - p[j]).abs()).fold(0.0, f64::max) as i64, std::cmp::Reverse(i))).unwrap_or(0)
}

/// 다시 보기 한 번: SHOTS 장을 찍어 모델 맞추기(sr). 찍은 사진도 돌려준다(못 찾았을 때 같은 사진으로 넓게 찾기)
#[allow(clippy::too_many_arguments)]
fn look(arm: &mut dyn Arm, robot: &Robot, grip: Option<&Grip>, t: &Target, sr: &locate::Search, dir: &Path, tag: &str, log: &mut Vec<Value>) -> Result<(Option<Found>, Vec<Photo>), String> {
    let mut photos = vec![];
    for _ in 0..SHOTS {
        photos.push(arm.photo()?);
    }
    let f = find(robot, grip, &photos, t, sr, dir, tag, log);
    Ok((f, photos))
}

/// 사진들에서 모델 맞추기(sr): 장마다 기록, 찾은 장이 반 넘으면 자리 · 방향의 가운데 값. 첫 장의 사진 · 확인 그림을 남긴다
#[allow(clippy::too_many_arguments)]
fn find(robot: &Robot, grip: Option<&Grip>, photos: &[Photo], t: &Target, sr: &locate::Search, dir: &Path, tag: &str, log: &mut Vec<Value>) -> Option<Found> {
    let mut found = vec![];
    for (k, ph) in photos.iter().enumerate() {
        let v = View { rgb: &ph.rgb, w: ph.w, h: ph.h, depth: ph.depth.as_deref(), q: kin::ticks_to_rad(&ph.ticks) };
        let r = locate::locate(robot, grip, &v, &t.shape, t.c, t.yaw, sr);
        log.push(json!({"look": tag, "shot": k, "photo": ph.id, "ticks": ph.ticks, "want_mm": [t.c[0] * 1000.0, t.c[1] * 1000.0], "radius_mm": sr.radius * 1000.0,
            "found": r.as_ref().map(|f| f.json()).ok(), "why": r.as_ref().err()}));
        if k == 0 {
            image::save_buffer(dir.join(format!("{tag}.png")), &ph.rgb, ph.w as u32, ph.h as u32, image::ExtendedColorType::Rgb8).ok();
            let ov = locate::overlay(robot, grip, &v, &t.shape, r.as_ref().ok(), (t.c, t.yaw));
            image::save_buffer(dir.join(format!("{tag}_seen.png")), &ov, ph.w as u32, ph.h as u32, image::ExtendedColorType::Rgb8).ok();
        }
        if let Ok(f) = r {
            found.push(f);
        }
    }
    if found.len() * 2 <= photos.len() {
        return None;
    }
    let med = |mut v: Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let mut f = found[0].clone();
    f.c = [med(found.iter().map(|x| x.c[0]).collect()), med(found.iter().map(|x| x.c[1]).collect())];
    f.yaw = med(found.iter().map(|x| x.yaw).collect());
    Some(f)
}

/// 믿는 자리에서 계획이 안 서면(믿는 자리가 틀려 쉬는 팔과 겹치거나 팔이 못 닿는 곳 · 물리 실패) 둘레 NEAR_RINGS × 8 방향 자리에서 계획한다.
/// 그 계획은 물체를 찾으러 가는 길(look 자리에서 넓게 찾기)로만 쓰고, 찾은 자리로 다시 계획한다
fn plan_near(dir: &Path, robot_xml: &Path, robot: &Robot, t: &Target, start: &[f64; 6], log: &mut Vec<Value>) -> Result<(Value, Plan), String> {
    let first = match plan(dir, robot_xml, robot, t, start) {
        Ok(x) => return Ok(x),
        Err(e) => e,
    };
    for r in NEAR_RINGS {
        for k in 0..8 {
            let a = std::f64::consts::TAU * k as f64 / 8.0;
            let mut u = t.clone();
            u.c = [t.c[0] + r * a.cos(), t.c[1] + r * a.sin()];
            if let Ok(x) = plan(dir, robot_xml, robot, &u, start) {
                log.push(json!({"plan_at_belief": first, "approach_via_mm": [u.c[0] * 1000.0, u.c[1] * 1000.0]}));
                return Ok(x);
            }
        }
    }
    Err(format!("{first} (믿는 자리 둘레 {} mm 안에서도 계획 없음)", NEAR_RINGS[NEAR_RINGS.len() - 1] * 1000.0))
}

/// 방향 차(대칭 주기 안에서 가장 작은 것, rad)
fn yaw_gap(s: &Shape, a: f64, b: f64) -> f64 {
    match s.period() {
        None => 0.0,
        Some(p) => {
            let d = (a - b).rem_euclid(p);
            d.min(p - d)
        }
    }
}

/// 집기 한 번(위 모듈 설명 2–5). 결과 JSON(held · lifted · why …)
pub fn pick(arm: &mut dyn Arm, robot: &Robot, robot_xml: &Path, grip: Option<&Grip>, dir: &Path, belief: Target, place: Option<[f64; 2]>, log: &mut Vec<Value>) -> Result<Value, String> {
    let mut path = Path_ { q: vec![] };
    let result = (|| -> Result<Value, String> {
        let mut t = belief.clone();
        let start = arm.state()?;
        // 놓을 자리는 집기 전에 쉬는 자세에서 계획 · 검증: 서지 않으면 물체를 들지 않고 그만둔다(든 채 돌아가지 않게)
        let place = match place {
            Some(at) => Some(place_plan(dir, robot_xml, robot, &t, at, &start, log)?),
            None => None,
        };
        let (j, mut p) = plan_near(dir, robot_xml, robot, &t, &start, log)?;
        // 옮기기 길도 집기 전에: 두 계획의 든 자세 사이에 안 닿는 길이 없으면 집지 않는다
        if let Some((at, p2)) = &place {
            let a = *p.q.last().ok_or("집기 계획이 비었음")?;
            let mut b = *p2.q.last().ok_or("놓기 계획이 비었음")?;
            b[5] = a[5];
            carry_plan(robot, robot_xml, &t, *at, &a, &b, log).map_err(|e| format!("옮기기 길 없음, 집지 않음: {e}"))?;
        }
        // 계획이 다 선 뒤, 집기 전에 그 자리를 내려다보고 시작 자세로 돌아온다: 지도에 없던 물체도 들어와 집기 · 옮김이 씬그래프 사건으로 남는다
        if look_at_spot(arm, robot, robot_xml, grip, dir, &t, t.c, &mut path, log, "look_pick_spot")? {
            let n = path.q.len() - 1;
            path.back(arm, n, false, log, "look_back")?;
        }
        path.q.clear();
        log.push(json!({"plan": 0, "grasp": p.grasp, "physics": plan_summary(&j), "target_mm": [t.c[0] * 1000.0, t.c[1] * 1000.0], "samples": p.q.len()}));
        path.forward(arm, &p.chunk(None, p.look()?), log, "to_look")?;
        // 다시 보기 자리(look)에서 보고, 맞으면 곧게 내려가 닫기 전에 한 번 더 본다. 어긋나면 내려온 선을 거꾸로 올라가
        // 준비 자세에서 찾은 자리로 다시 계획 · 검증하고 다시 look 으로(REPLANS 번까지)
        let mut ok = false;
        let mut replans = 0;
        let mut k = 0;
        // 집는 높이에서 잰 자리로 다시 계획했으면 look 에서는 다시 재지 않는다: 가까이서 두 턱 사이로 본 값이 더 정확하다
        let mut from_grasp = false;
        let why: Option<String> = loop {
            k += 1;
            let (o, l, g) = (p.idx("open")?, p.look()?, p.idx("grasp")?);
            let mut seen = None;
            // 준비 자세(open)로 이미 올라와 있나(넓게 찾기 사진을 그 자리에서 찍었으면)
            let mut at_open = false;
            if !from_grasp {
                let (f, photos) = look(arm, robot, grip, &t, &locate::Search::precise(PRE_RADIUS), dir, &format!("look_{k}"), log)?;
                match f {
                    Some(f) => {
                        // 견주는 것은 이 계획이 집으러 가는 자리(믿는 자리 둘레에서 대신 세운 계획이면 그 자리)
                        let d = (f.c[0] - p.c[0]).hypot(f.c[1] - p.c[1]);
                        let dy = yaw_gap(&t.shape, f.yaw, p.yaw);
                        log.push(json!({"relook": "look", "round": k, "seen_mm": [f.c[0] * 1000.0, f.c[1] * 1000.0], "shift_mm": d * 1000.0, "yaw_deg": dy.to_degrees(), "visible": f.visible}));
                        if d >= PRE_TOL || dy >= PRE_YAW_TOL {
                            seen = Some(f);
                        }
                    }
                    None => {
                        // 못 찾음: 물체가 믿는 자리에서 수 cm 벗어나 사진 가장자리에 걸렸을 수 있다. 같은 사진을 넓게 찾고, 없으면
                        // 준비 자세(더 멀리 보인다)로 올라가 찍어 넓게 찾는다. 찾은 자리로 카메라를 옮겨(다시 계획) 다시 잰다
                        let mut f = find(robot, grip, &photos, &t, &locate::Search::WIDE, dir, &format!("look_{k}_wide"), log);
                        if f.is_none() {
                            let up = p.chunk(Some(o), l).len() - 1;
                            if up > 0 {
                                path.back(arm, up, false, log, "to_open")?;
                            }
                            at_open = true;
                            f = look(arm, robot, grip, &t, &locate::Search::WIDE, dir, &format!("open_{k}_wide"), log)?.0;
                        }
                        let Some(f) = f else {
                            break Some("다시 보기 자리 · 준비 자세 사진에서 물체를 못 찾음(넓게 찾기 70 mm 안)".into());
                        };
                        log.push(json!({"search": k, "seen_mm": [f.c[0] * 1000.0, f.c[1] * 1000.0], "shift_mm": (f.c[0] - t.c[0]).hypot(f.c[1] - t.c[1]) * 1000.0, "visible": f.visible}));
                        seen = Some(f);
                    }
                }
            }
            if seen.is_none() {
                // 곧게 내려가 닫기 전 확인
                let down = p.chunk(Some(l), g);
                path.forward(arm, &down, log, "descend")?;
                let Some(f) = look(arm, robot, grip, &t, &locate::Search::precise(GRASP_RADIUS), dir, &format!("grasp_{k}"), log)?.0 else {
                    break Some("집는 높이 사진에서 물체를 못 찾음".into());
                };
                let d = (f.c[0] - p.c[0]).hypot(f.c[1] - p.c[1]);
                // 두 턱 사이 확인: 닫는 축(고정 턱 → 움직이는 턱) 방향 · 옆 방향 차. 고정 턱은 물체 가장자리에서 FIX_GAP(5 mm) 밖
                let ax = p.grasp["close_axis"].as_array().map(|a| [a[0].as_f64().unwrap_or(0.0), a[1].as_f64().unwrap_or(0.0)]).unwrap_or([0.0, 1.0]);
                let n = ax[0].hypot(ax[1]).max(1e-9);
                let (ax, e) = ([ax[0] / n, ax[1] / n], [f.c[0] - p.c[0], f.c[1] - p.c[1]]);
                log.push(json!({"relook": "grasp", "round": k, "seen_mm": [f.c[0] * 1000.0, f.c[1] * 1000.0], "shift_mm": d * 1000.0,
                    "along_close_mm": (e[0] * ax[0] + e[1] * ax[1]) * 1000.0, "side_mm": (-e[0] * ax[1] + e[1] * ax[0]) * 1000.0, "seen_px": f.px}));
                if d < GRASP_TOL {
                    ok = true;
                    break None;
                }
                if d > ABORT_TOL {
                    break Some(format!("닫기 전 사진에서 물체가 계획 자리에서 {:.1} mm", d * 1000.0));
                }
                // 내려온 선을 거꾸로 올라간다(턱이 물체 옆을 그대로 지난다)
                path.back(arm, down.len() - 1, false, log, "ascend")?;
                from_grasp = true;
                seen = Some(f);
            } else {
                from_grasp = false;
            }
            let seen = seen.unwrap();
            if replans == REPLANS {
                break Some("다시 계획 횟수를 넘겨도 물체 자리가 맞지 않음".into());
            }
            replans += 1;
            // look 에서 준비 자세(open)로 거꾸로 올라가 찾은 자리로 다시 계획
            let up = p.chunk(Some(o), l).len() - 1;
            if up > 0 && !at_open {
                path.back(arm, up, false, log, "to_open")?;
            }
            (t.c, t.yaw) = (seen.c, seen.yaw);
            let here = arm.state()?;
            let (j, np) = plan(dir, robot_xml, robot, &t, &here)?;
            p = np;
            log.push(json!({"plan": replans, "grasp": p.grasp, "physics": plan_summary(&j), "target_mm": [t.c[0] * 1000.0, t.c[1] * 1000.0], "samples": p.q.len()}));
            path.forward(arm, &p.chunk(None, p.look()?), log, "to_look")?;
        };
        if !ok {
            return Ok(json!({"held": false, "why": why}));
        }
        let (g, c) = (p.idx("grasp")?, p.idx("close")?);
        let close = p.chunk(Some(g), c);
        let pc = path.forward(arm, &close, log, "close")?;
        let held = pc[5] > EMPTY_CLOSED + HELD_MARGIN;
        log.push(json!({"closed_ticks": pc[5], "held": held}));
        if !held {
            path.back(arm, close.len() - 1, false, log, "reopen")?;
            return Ok(json!({"held": false, "why": format!("닫은 집게 틱 {} (빈손 {})", pc[5], EMPTY_CLOSED)}));
        }
        let up = p.chunk(Some(c), p.names.len() - 1);
        let pl = path.forward(arm, &up, log, "lift")?;
        let held_up = pl[5] > EMPTY_CLOSED + HELD_MARGIN;
        if let Ok(ph) = arm.photo() {
            image::save_buffer(dir.join("lifted.png"), &ph.rgb, ph.w as u32, ph.h as u32, image::ExtendedColorType::Rgb8).ok();
        }
        log.push(json!({"lifted_ticks": pl[5], "held": held_up}));
        if let (Some((at, p2)), true) = (&place, held_up) {
            place_at(arm, robot, robot_xml, &t, *at, p2, dir, &mut path, log)?;
            // 놓은 자리를 내려다봄(벌린 집게 그대로): 놓기 계획의 내리기를 거꾸로 준비 자세까지 올라간 뒤(집는 자세에서는 손목이 놓은 물체 여유 안이라
            // 길 검사가 곧바로 닿음) 보기 자세로. 지도가 새 자리의 물체를 깊이로 본다. 되짚기가 이 길을 거꾸로 돌아간다
            keep_open(&mut path.q);
            let up = path.q.len().saturating_sub(p2.chunk(None, p2.idx("pre")?).len());
            if up > 0 {
                path.back(arm, up, false, log, "place_up")?;
            }
            look_at_spot(arm, robot, robot_xml, grip, dir, &t, *at, &mut path, log, "look_place_spot")?;
            return Ok(json!({"held": true, "grip_ticks": pl[5], "placed_mm": [at[0] * 1000.0, at[1] * 1000.0]}));
        }
        // 든 길을 거꾸로 내려놓고 닫은 길을 거꾸로 벌린다
        path.back(arm, up.len() - 1, false, log, "put_down")?;
        path.back(arm, close.len() - 1, false, log, "release")?;
        Ok(json!({"held": held_up, "grip_ticks": pl[5]}))
    })();
    // 어떻게 끝났든 간 길을 거꾸로 되짚어 시작 자세로 · 토크 끔(멈춘 자리가 쌓인 길 끝과 다르면 가장 가까운 명령부터)
    let back = (|| -> Result<(), String> {
        let now = arm.state()?;
        if path.q.len() > 1 {
            let k = nearest(&path.q, &now);
            path.q.truncate(k + 1);
            path.q[k] = now;
            keep_open(&mut path.q);
            let n = path.q.len() - 1;
            path.back(arm, n, true, log, "home")?;
        }
        Ok(())
    })();
    // 계획 실패 · 서보 정지 같은 오류도 결과로(그만둔 까닭): 돌아왔는지와 함께
    let mut r = result.unwrap_or_else(|e| json!({"held": false, "why": e, "error": true}));
    r["back_to_start"] = json!(back.is_ok());
    if let Err(e) = back {
        r["back_error"] = json!(e);
    }
    Ok(r)
}

/// 옮겨 놓기 한 칸의 관절 최대 차(틱): 50 Hz 에서 꼭대기 초당 약 300 틱(26°)
const CARRY_STEP: f64 = 6.0;

/// 든 자세 a → b 관절 직선, 최소 저크 시간 곡선(멈춤에서 출발해 멈춤으로): 꼭대기 한 칸이 CARRY_STEP.
/// 같은 빠르기로 곧장 출발하면 첫 칸부터 어깨가 부하 672 · 차 39 틱으로 충돌 정지했다(쌍둥이 팔, 258 → 180 mm)
fn carry_line(a: &[f64; 6], b: &[f64; 6]) -> Vec<[f64; 6]> {
    // 최소 저크 s(t) = 10t³ − 15t⁴ + 6t⁵ 의 꼭대기 기울기 1.875
    let d = (0..5).map(|k| (b[k] - a[k]).abs()).fold(0.0, f64::max);
    let n = ((1.875 * d / CARRY_STEP).ceil() as usize).max(1);
    (0..=n)
        .map(|i| {
            let t = i as f64 / n as f64;
            let s = t * t * t * (10.0 - 15.0 * t + 6.0 * t * t);
            std::array::from_fn(|k| a[k] + (b[k] - a[k]) * s)
        })
        .collect()
}

/// 놓을 자리(at, m)의 계획: 쉬는 자세(start)에서 그 자리 물체를 집는 계획(물리 검증 · 섭동 관문). 집기 전에 세운다
fn place_plan(dir: &Path, robot_xml: &Path, robot: &Robot, t: &Target, at: [f64; 2], start: &[f64; 6], log: &mut Vec<Value>) -> Result<([f64; 2], Plan), String> {
    let mut u = t.clone();
    u.c = at;
    let (j, p2) = plan(dir, robot_xml, robot, &u, start).map_err(|e| format!("놓을 자리 ({:.0}, {:.0}) mm 계획 실패, 집지 않음: {e}", at[0] * 1000.0, at[1] * 1000.0))?;
    log.push(json!({"plan": "place", "grasp": p2.grasp, "physics": plan_summary(&j), "target_mm": [at[0] * 1000.0, at[1] * 1000.0]}));
    Ok((at, p2))
}

/// 든 자세(틱) a → 놓기 계획의 든 자세 b 로 옮기는 흐름(틱): 팔 메쉬와 든 물체가 책상 · 다른 물체에 안 닿는 길(act::carry_path:
/// 곧은 관절 선, 닿으면 두 끝에서 곧게 올라 지남)을 경유점마다 최소 저크로. 안 닿는 길이 없으면 Err
fn carry_plan(robot: &Robot, robot_xml: &Path, t: &Target, at: [f64; 2], a: &[f64; 6], b: &[f64; 6], log: &mut Vec<Value>) -> Result<Vec<[f64; 6]>, String> {
    let rd = crate::sim::Renderer::new(robot_xml, 4, 4)?;
    // 장애물: 집은 자리 · 놓을 자리 둘 다의 둘레 밖
    let away = Target { others: t.others_away(t.c), ..t.clone() };
    let objs = away.others_away(at);
    let (w, info) = crate::act::carry_path(robot, &rd, model_q(robot, a), model_q(robot, b), &objs, t.held_box())?;
    log.push(json!({"carry_path": info, "waypoints": w.len(), "obstacles": objs.len()}));
    let wt: Vec<[f64; 6]> = w.iter().enumerate().map(|(i, q)| if i == 0 { *a } else if i == w.len() - 1 { *b } else { let mut x = ticks(robot, q); x[5] = a[5]; x }).collect();
    let mut out = vec![wt[0]];
    for k in 1..wt.len() {
        out.extend(carry_line(&wt[k - 1], &wt[k]).into_iter().skip(1));
    }
    Ok(out)
}

/// 든 물체를 놓기 계획(p2)의 자리에 내려놓는다: 지금 든 자세에서 그 계획의 든 자세(lift)로 옮기기([`carry_plan`], 집게는 쥔 그대로)
/// → 그 계획의 닫기 · 들기를 거꾸로(내려놓고 벌림). 간 길은 그 계획의 쉬는 자세 → 집는 자세로 바꿔 두어,
/// 끝의 되짚기가 벌린 집게로 그 길을 거꾸로 올라 쉬는 자세로 간다
#[allow(clippy::too_many_arguments)]
fn place_at(arm: &mut dyn Arm, robot: &Robot, robot_xml: &Path, t: &Target, at: [f64; 2], p2: &Plan, dir: &Path, path: &mut Path_, log: &mut Vec<Value>) -> Result<(), String> {
    let (g2, c2, l2) = (p2.idx("grasp")?, p2.idx("close")?, p2.names.len() - 1);
    let lift2 = p2.chunk(Some(c2), l2);
    let close2 = p2.chunk(Some(g2), c2);
    let here = arm.state()?;
    let held = here[5];
    let mut goal = *lift2.last().ok_or("놓기 계획에 들기 없음")?;
    goal[5] = held;
    let carry = carry_plan(robot, robot_xml, t, at, &here, &goal, log)?;
    path.forward(arm, &carry, log, "carry")?;
    // 놓기 계획의 들기 · 닫기를 거꾸로: 들린 높이에서 곧게 내려놓고 벌린다(집게 명령은 내려가는 동안 쥔 값)
    let mut down: Vec<[f64; 6]> = lift2.iter().rev().copied().collect();
    for q in down.iter_mut() {
        q[5] = held;
    }
    down[0] = goal;
    path.forward(arm, &down, log, "place_down")?;
    let mut open: Vec<[f64; 6]> = close2.iter().rev().copied().collect();
    open[0][5] = held;
    path.forward(arm, &open, log, "place_release")?;
    if let Ok(ph) = arm.photo() {
        image::save_buffer(dir.join("placed.png"), &ph.rgb, ph.w as u32, ph.h as u32, image::ExtendedColorType::Rgb8).ok();
    }
    // 되짚을 길 = 놓기 계획의 쉬는 자세 → 집는 자세(벌린 집게)
    path.q = p2.chunk(None, g2);
    Ok(())
}

/// 명령줄의 물체: 자리(mm) · 모양 인자
pub fn target_of(v: &[String], at: usize) -> Result<Target, String> {
    let num = |i: usize| v.get(i).and_then(|x| x.parse::<f64>().ok());
    let (Some(x), Some(y)) = (num(at), num(at + 1)) else { return Err("물체 자리 <x mm> <y mm> 가 없음".into()) };
    let opt = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1)).cloned();
    let mm = |k: &str, d: f64| opt(k).and_then(|s| s.parse::<f64>().ok()).unwrap_or(d) / 1000.0;
    let shape = match opt("--shape").as_deref().unwrap_or("box") {
        "cup" => Shape::Cup { d: mm("--d", 34.0), h: mm("--h", 13.0) },
        "cyl" => Shape::Lying { len: mm("--l", 40.0), wid: mm("--w", 31.0), hei: mm("--h", 21.0) },
        "box" => {
            let d = mm("--d", 34.0);
            Shape::Box { lx: mm("--l", d * 1000.0), ly: mm("--w", d * 1000.0), lz: mm("--h", 13.0) }
        }
        s => return Err(format!("모양 {s}: cup · box · cyl")),
    };
    let yaw = opt("--yaw").and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0).to_radians();
    Ok(Target { shape, c: [x / 1000.0, y / 1000.0], yaw, name: opt("--name").unwrap_or_else(|| "target".into()), others: vec![] })
}

pub const USAGE: &str = "pam-arm pick-real <x mm> <y mm> [--shape box|cup|cyl] [--d mm] [--l mm] [--w mm] [--h mm] [--yaw deg] [--name 낱말] [--place <x mm> <y mm>] [--mem <기억 폴더>] [--arm host:port] [--go]";

/// --place <x mm> <y mm>: 든 물체를 놓을 자리(m)
fn place_of(v: &[String]) -> Result<Option<[f64; 2]>, String> {
    let Some(i) = v.iter().position(|a| a == "--place") else { return Ok(None) };
    let num = |k: usize| v.get(k).and_then(|x| x.parse::<f64>().ok());
    match (num(i + 1), num(i + 2)) {
        (Some(x), Some(y)) => Ok(Some([x / 1000.0, y / 1000.0])),
        _ => Err("--place <x mm> <y mm>".into()),
    }
}

pub fn run(v: &[String], robot_xml: PathBuf) -> Result<(), String> {
    let mut t = target_of(v, 1).map_err(|e| format!("{e}\n{USAGE}"))?;
    // --mem <기억 폴더>: 책상의 다른 물체(살아 있는 것)를 장애물로
    if let Some(m) = v.iter().position(|a| a == "--mem").and_then(|i| v.get(i + 1)) {
        let (objs, _) = crate::act::source(Path::new(m), kin::DESK_Z)?;
        t.others = objs.into_iter().filter(|o| !matches!(o.state.as_str(), "gone" | "carried" | "held")).collect();
    }
    let go = v.iter().any(|a| a == "--go");
    let place = place_of(v)?;
    let a = crate::source::ArmAddr::from_args(v, crate::source::REAL_ARM)?;
    let mut arm = Tcp { state: a.state, motion: a.motion, camera: a.camera };
    let mut robot = kin::load(&robot_xml)?;
    robot.apply_calib(&crate::calib::default_path())?;
    let grip = Grip::open(&robot, &robot_xml);
    let dir = PathBuf::from("data/real").join(format!("{}", crate::source::now() as u64));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    if go {
        let mut log: Vec<Value> = vec![json!({"target": {"c_mm": [t.c[0] * 1000.0, t.c[1] * 1000.0], "yaw_deg": t.yaw.to_degrees(), "shape": format!("{:?}", t.shape), "name": t.name}})];
        let r = pick(&mut arm, &robot, &robot_xml, grip.as_ref(), &dir, t, place, &mut log);
        let out = json!({"result": r.as_ref().map_err(|e| e.clone()), "log": log, "dir": dir});
        std::fs::write(dir.join("log.json"), serde_json::to_string_pretty(&out).unwrap()).ok();
        println!("{}", serde_json::to_string(&json!({"result": out["result"], "dir": dir})).unwrap());
        return r.map(|_| ());
    }
    let start = arm.state()?;
    let mut log = vec![];
    let (j, p) = plan_near(&dir, &robot_xml, &robot, &t, &start, &mut log)?;
    eprintln!("계획: tilt {}° · 고정 턱 자리 {} mm · 벌림 {} mm · 명령 {} 개({:.1} s)", j["grasp"]["tilt_deg"], j["grasp"]["tcp_mm"], j["grasp"]["open_mm"], p.q.len(), p.q.len() as f64 / crate::phys::CMD_HZ as f64);
    println!("{}", json!({"plan": j["grasp"], "physics": j["physics"]["result"], "waypoints": p.names, "samples": p.q.len(), "plan_target_mm": [p.c[0] * 1000.0, p.c[1] * 1000.0], "log": log, "note": "--go 를 붙이면 실물로 실행"}));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn home_keeps_the_jaws_open() {
        // 시작(집게 1468) → 준비(1468) → 벌림(2103) → 집는 자세 → 닫음(1333) → 듦(1333) → 지금(쥔 채 1601)
        let mut q = vec![[0.0, 0.0, 0.0, 0.0, 0.0, 1468.0], [1.0, 0.0, 0.0, 0.0, 0.0, 1468.0], [1.0, 0.0, 0.0, 0.0, 0.0, 2103.0], [2.0, 0.0, 0.0, 0.0, 0.0, 2103.0], [2.0, 0.0, 0.0, 0.0, 0.0, 1333.0], [1.0, 0.0, 0.0, 0.0, 0.0, 1333.0], [1.0, 0.0, 0.0, 0.0, 0.0, 1601.0]];
        keep_open(&mut q);
        let g: Vec<f64> = q.iter().map(|c| c[5]).collect();
        // 쥔 채 내려놓을 때는 닫는 명령 그대로, 벌린 뒤로는 시작 자세까지 벌린 채
        assert_eq!(g, [2103.0, 2103.0, 2103.0, 2103.0, 1333.0, 1333.0, 1601.0]);
    }

    #[test]
    fn nearest_keeps_the_closed_jaws() {
        // 쉬는 자세 → 준비 자세(벌린 집게 2103) → 집는 자세 → 닫음(1603) → 준비 자세로 들기(쥔 집게). 든 자리(집게 1536 을 읽음)에서
        // 되짚기를 자를 곳은 든 명령(쥔 집게)이지 앞의 준비 자세(벌린 집게)가 아니다
        let s = [
            [2045.0, 1427.0, 2953.0, 2821.0, 2069.0, 1465.0],
            [2073.0, 2109.0, 1999.0, 3102.0, 2014.0, 2103.0],
            [2073.0, 2196.0, 2217.0, 2789.0, 2014.0, 2103.0],
            [2073.0, 2196.0, 2217.0, 2789.0, 2014.0, 1603.0],
            [2073.0, 2109.0, 1999.0, 3102.0, 2014.0, 1603.0],
        ];
        assert_eq!(nearest(&s, &[2073.0, 2109.0, 1999.0, 3102.0, 2014.0, 1536.0]), 4);
        // 같은 거리면 나중 명령
        let t = [[0.0; 6], [0.0; 6]];
        assert_eq!(nearest(&t, &[0.0; 6]), 1);
    }

    /// 상태만 주고 보낸 흐름 수를 세는 팔
    struct Count(usize);
    impl Arm for Count {
        fn state(&mut self) -> Result<[f64; 6], String> {
            Ok(REST)
        }
        fn stream(&mut self, t: &[[f64; 6]], _: bool) -> Result<[f64; 6], String> {
            self.0 += 1;
            Ok(*t.last().unwrap())
        }
        fn photo(&mut self) -> Result<Photo, String> {
            Err("사진 없음".into())
        }
    }

    #[test]
    fn carry_starts_and_ends_at_rest() {
        let (a, b) = ([2074.0, 2098.0, 2015.0, 3098.0, 2014.0, 1601.0], [2050.0, 1900.0, 2300.0, 3000.0, 2014.0, 1601.0]);
        let c = carry_line(&a, &b);
        assert_eq!((c[0], *c.last().unwrap()), (a, b));
        let step = |i: usize| (0..5).map(|k| (c[i + 1][k] - c[i][k]).abs()).fold(0.0, f64::max);
        let steps: Vec<f64> = (0..c.len() - 1).map(step).collect();
        assert!(steps.iter().all(|&s| s <= CARRY_STEP + 1e-9) && steps[0] < 0.5 && steps[steps.len() - 1] < 0.5, "{steps:?}");
    }

    #[test]
    fn carry_rises_over_an_obstacle() {
        // 병뚜껑을 258 에서 180 mm 로: 그 사이(218, −10)에 두께 1 cm · 키 6 cm 판이 있으면 곧은 옮기기는(든 병뚜껑이) 닿고, 올려 지나는 길은 안 닿는다. 키 25 cm 면 길 없음
        let home = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")).unwrap_or_default();
        let xml = PathBuf::from(home).join("skillarm/models/so101/so101_task_robot.xml");
        if !xml.exists() {
            return;
        }
        let mut robot = kin::load(&xml).unwrap();
        robot.apply_calib(&crate::calib::default_path()).unwrap();
        let dir = std::env::temp_dir().join("pam_carry");
        std::fs::create_dir_all(&dir).unwrap();
        let cap = |x: f64| Target { shape: Shape::Cup { d: 0.034, h: 0.013 }, c: [x, -0.01], yaw: 0.0, name: "cap".into(), others: vec![] };
        let (_, p1) = plan(&dir, &xml, &robot, &cap(0.258), &REST).unwrap();
        let (_, p2) = plan(&dir, &xml, &robot, &cap(0.180), &REST).unwrap();
        let (a, mut b) = (*p1.q.last().unwrap(), *p2.q.last().unwrap());
        b[5] = a[5];
        let rd = crate::sim::Renderer::new(&xml, 4, 4).unwrap();
        let wall = |h: f64| {
            let f = dir.join("wall.txt");
            std::fs::write(&f, format!("box 0.218 -0.010 0 0.01 0.06 {h} 128 128 128 0 wall\n")).unwrap();
            crate::act::source(&f, kin::DESK_Z).unwrap().0
        };
        let held = cap(0.258).held_box();
        let (qa, qb) = (model_q(&robot, &a), model_q(&robot, &b));
        let low = wall(0.06);
        assert!(crate::act::carry_hits(&robot, &rd, &[qa, qb], &low, held).0 > 0);
        let (w, info) = crate::act::carry_path(&robot, &rd, qa, qb, &low, held).unwrap();
        assert!(info["via_z_mm"].as_f64().is_some() && crate::act::carry_hits(&robot, &rd, &w, &low, held).0 == 0, "{info}");
        assert!(crate::act::carry_path(&robot, &rd, qa, qb, &wall(0.25), held).is_err());
        // 장애물이 없으면 곧은 관절 선 그대로
        assert_eq!(crate::act::carry_path(&robot, &rd, qa, qb, &[], held).unwrap().0.len(), 2);
    }

    #[test]
    fn blocked_carry_refuses_before_moving() {
        // 집을 자리와 놓을 자리 사이에 넘을 수 없는 판(키 25 cm, 기억의 다른 물체): 팔은 한 번도 움직이지 않고 그만둔다
        let home = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")).unwrap_or_default();
        let xml = PathBuf::from(home).join("skillarm/models/so101/so101_task_robot.xml");
        if !xml.exists() {
            return;
        }
        let mut robot = kin::load(&xml).unwrap();
        robot.apply_calib(&crate::calib::default_path()).unwrap();
        let dir = std::env::temp_dir().join("pam_carry_block");
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("wall.txt");
        std::fs::write(&f, "box 0.218 -0.010 0 0.01 0.06 0.25 128 128 128 0 wall\n").unwrap();
        let others = crate::act::source(&f, kin::DESK_Z).unwrap().0;
        let t = Target { shape: Shape::Cup { d: 0.034, h: 0.013 }, c: [0.258, -0.01], yaw: 0.0, name: "cap".into(), others };
        let mut arm = Count(0);
        let mut log = vec![];
        let r = pick(&mut arm, &robot, &xml, None, &dir, t, Some([0.18, -0.01]), &mut log).unwrap();
        assert_eq!(arm.0, 0);
        // 판이 놓기 계획 길도 막아 놓기 계획에서 먼저 그만둔다(어느 관문이든 집기 전)
        assert!(r["held"] == json!(false) && r["why"].as_str().is_some_and(|w| w.contains("집지 않음")), "{r}");
    }

    /// 흐름을 모두 기억하는 팔
    struct Rec(Vec<[f64; 6]>);
    impl Arm for Rec {
        fn state(&mut self) -> Result<[f64; 6], String> {
            Ok(self.0.last().copied().unwrap_or(REST))
        }
        fn stream(&mut self, t: &[[f64; 6]], _: bool) -> Result<[f64; 6], String> {
            self.0.extend_from_slice(t);
            Ok(*t.last().unwrap())
        }
        fn photo(&mut self) -> Result<Photo, String> {
            Err("사진 없음".into())
        }
    }

    #[test]
    fn look_at_spot_sees_the_spot() {
        // 쉬는 자세에서 놓을 자리(200, −10)를 내려다보는 자세로: 마지막 자세 사진 가장자리 10 % 안쪽에 그 점, 카메라에서 17 cm 넘게(D435 깊이).
        // 받침에 더 가까운 180 mm 는 손목 카메라가 볼 자세가 없다(그 점을 가운데로 보는 자세가 안 풀리고, 바깥 점을 보면 사진 아래 밖)
        let home = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")).unwrap_or_default();
        let xml = PathBuf::from(home).join("skillarm/models/so101/so101_task_robot.xml");
        if !xml.exists() {
            return;
        }
        let mut robot = kin::load(&xml).unwrap();
        robot.apply_calib(&crate::calib::default_path()).unwrap();
        let dir = std::env::temp_dir().join("pam_look");
        std::fs::create_dir_all(&dir).unwrap();
        let t = Target { shape: Shape::Cup { d: 0.034, h: 0.013 }, c: [0.258, -0.01], yaw: 0.0, name: "cap".into(), others: vec![] };
        let grip = Grip::open(&robot, &xml);
        let mut arm = Rec(vec![]);
        let (mut path, mut log) = (Path_ { q: vec![] }, vec![]);
        let ok = look_at_spot(&mut arm, &robot, &xml, grip.as_ref(), &dir, &t, [0.20, -0.01], &mut path, &mut log, "look").unwrap();
        assert!(ok, "{log:?}");
        assert!(!look_at_spot(&mut Rec(vec![]), &robot, &xml, grip.as_ref(), &dir, &t, [0.18, -0.01], &mut Path_ { q: vec![] }, &mut vec![], "look").unwrap());
        let last = *arm.0.last().unwrap();
        // 실물 훑기 자세 무리 안(손목 돌림은 쉬는 자세 그대로)
        assert!(last[1] >= LOOK_LIFT.0 && last[1] <= LOOK_LIFT.1 && last[4] == REST[4], "{last:?}");
        let q = model_q(&robot, &last);
        let cam = robot.camera(&q);
        let intr = robot.intrinsics(640, 480);
        let (u, v, z) = intr.project(&cam, [0.20, -0.01, kin::DESK_Z]).unwrap();
        assert!((64.0..576.0).contains(&u) && (48.0..432.0).contains(&v) && z > 0.17, "{u} {v} {z}");
        // 끝은 LOOK_HOLD_S 동안 같은 자세
        let n = (LOOK_HOLD_S * crate::phys::CMD_HZ as f64) as usize;
        assert!(arm.0[arm.0.len() - n..].iter().all(|x| x == arm.0.last().unwrap()));
    }

    #[test]
    fn place_is_planned_before_the_pick() {
        // 팔이 못 닿는 놓을 자리: 집으러 가기 전에 그만두고 팔은 한 번도 움직이지 않는다
        let home = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")).unwrap_or_default();
        let xml = PathBuf::from(home).join("skillarm/models/so101/so101_task_robot.xml");
        if !xml.exists() {
            return;
        }
        let robot = kin::load(&xml).unwrap();
        let dir = std::env::temp_dir().join("pam_place_first");
        std::fs::create_dir_all(&dir).unwrap();
        let t = Target { shape: Shape::Cup { d: 0.034, h: 0.013 }, c: [0.26, -0.01], yaw: 0.0, name: "cap".into(), others: vec![] };
        let mut arm = Count(0);
        let mut log = vec![];
        let r = pick(&mut arm, &robot, &xml, None, &dir, t, Some([1.5, 0.0]), &mut log).unwrap();
        assert_eq!(arm.0, 0);
        assert!(r["held"] == json!(false) && r["why"].as_str().is_some_and(|w| w.contains("놓을 자리")), "{r}");
    }

    #[test]
    fn cap_at_258_is_reachable_straight_down() {
        // 실물 병뚜껑 자리(258, −10): 곧게 내려 집는 후보의 들기 선이 끝 높이(9 cm)에서 IK 오차 3.2 mm 로 안 풀려 후보가 모두 빠졌다
        let home = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")).unwrap_or_default();
        let xml = PathBuf::from(home).join("skillarm/models/so101/so101_task_robot.xml");
        if !xml.exists() {
            return;
        }
        let mut robot = kin::load(&xml).unwrap();
        robot.apply_calib(&crate::calib::default_path()).unwrap();
        let dir = std::env::temp_dir().join("pam_cap258");
        std::fs::create_dir_all(&dir).unwrap();
        let t = Target { shape: Shape::Cup { d: 0.034, h: 0.013 }, c: [0.258, -0.01], yaw: 0.0, name: "cap".into(), others: vec![] };
        let scene = dir.join("scene.txt");
        std::fs::write(&scene, format!("q {}\n{}\n", model_q(&robot, &REST).map(|x| format!("{x:.6}")).join(" "), t.shape.scene_line(t.c, t.yaw, [30, 120, 220], &t.name))).unwrap();
        let j = crate::act::plan_pick(&crate::act::PickOpt { mem: &scene, id: 0, floor_z: kin::DESK_Z, robot: &xml, scene: None, shots: None, record: 0, at: 0.0, exec: crate::phys::Exec::Relook }).unwrap();
        let tried = j["physics"]["tried"].as_array().unwrap();
        assert!(tried.iter().any(|x| x["tilt_deg"] == json!(0.0) && x["fail"].is_null()), "{}", j["physics"]["tried"]);
    }

    #[test]
    #[ignore]
    fn robust_grid() {
        // 놓인 병뚜껑 자리 × 시작 자세(쉬는 자세 집게 1477 · 실물에서 읽힌 1766)로 계획: 통과 여부와 까닭
        let home = std::env::var("USERPROFILE").unwrap_or_default();
        let xml = PathBuf::from(home).join("skillarm/models/so101/so101_task_robot.xml");
        let mut robot = kin::load(&xml).unwrap();
        robot.apply_calib(&crate::calib::default_path()).unwrap();
        let dir = std::env::temp_dir().join("pam_grid");
        std::fs::create_dir_all(&dir).unwrap();
        let xs: Vec<f64> = std::env::var("GRID_X").unwrap_or("180,200,220,240,250,258,265,273,285,300".into()).split(',').map(|v| v.parse().unwrap()).collect();
        let ys: Vec<f64> = std::env::var("GRID_Y").unwrap_or("-10".into()).split(',').map(|v| v.parse().unwrap()).collect();
        let gs: Vec<f64> = std::env::var("GRID_G").unwrap_or("1477,1766".into()).split(',').map(|v| v.parse().unwrap()).collect();
        for g in &gs {
            for y in &ys {
                for x in &xs {
                    let mut st = REST;
                    st[5] = *g;
                    let t = Target { shape: Shape::Cup { d: 0.034, h: 0.013 }, c: [x / 1000.0, y / 1000.0], yaw: 0.0, name: "cap".into(), others: vec![] };
                    let scene = dir.join("scene.txt");
                    let q0 = model_q(&robot, &st);
                    std::fs::write(&scene, format!("q {}\n{}\n", q0.map(|x| format!("{x:.6}")).join(" "), t.shape.scene_line(t.c, t.yaw, [30, 120, 220], &t.name))).unwrap();
                    let j = crate::act::plan_pick(&crate::act::PickOpt { mem: &scene, id: 0, floor_z: kin::DESK_Z, robot: &xml, scene: None, shots: None, record: 0, at: 0.0, exec: crate::phys::Exec::Relook }).unwrap_or(Value::Null);
                    let mut ph = j["physics"].clone();
                    if let Some(o) = ph.as_object_mut() {
                        o.remove("trajectory");
                        o.remove("program");
                    }
                    std::fs::write(dir.join(format!("grid_{g}_{x}_{y}.json")), serde_json::to_string_pretty(&json!({"status": j["status"], "grasp": j["grasp"], "physics": ph, "candidates": j["candidates"]})).unwrap()).ok();
                    println!("GRID g {g} x {x} y {y} status {} grasp {} physics {}", j["status"], j["grasp"], ph.to_string().chars().take(900).collect::<String>());
                }
            }
        }
    }
}
