//! `pam-arm pick-real <x mm> <y mm> [--shape cup|box] [--d mm] [--h mm] [--go] [--arm host:port]`: 시뮬에서 고른 집기를 실물 팔로 옮긴다.
//!
//! 1. 물체 자리 · 크기로 장면을 만들어 `plan pick`(물리 후보 · 처짐 보상)을 돌린다.
//! 2. 준비 자세(집게 벌림, 물체 위)로 가서 손목 사진으로 물체 자리를 다시 잰다: 사진에서 책상(밝고 색이 옅음)과 집게(자기 마스크)가 아닌 화소 덩어리를
//!    물체 높이 1/3 평면에 비춘 가운데. 깊이는 쓰지 않는다(D435 는 17 cm 안에서 가짜 깊이를 낸다). 3 mm 넘게 다르면 그 자리로 다시 계획(두 번까지).
//! 3. 집는 높이까지 내려가 멈추고 한 번 더 잰다. 3 mm 넘게 비껴 있으면 15 mm 들어 옮긴 뒤 다시 내려간다(두 번까지). 15 mm 넘게 비끼거나 못 찾으면 그만둔다.
//! 4. 닫는다. 집게 틱이 빈손 닫힘(1354) + 30 아래면 빈손. 들어 올려 다시 본다.
//! 5. 제자리에 내려놓고 벌린 뒤 쉬는 자세로 가서 토크를 끈다(실패해도 같은 길로 돌아간다).
//! `--go` 가 없으면 계획과 첫 자세만 보여 주고 팔은 움직이지 않는다. 팔 명령은 서보 서버 동작 포트로만 보낸다.
//! `--arm` = 팔 서버 바탕 주소(상태 · 카메라 · 동작 = 포트, +1, +2): 기본 실물 127.0.0.1:7755, 쌍둥이 팔(`pam-arm twin`)이면 127.0.0.1:17755.
use crate::source::ArmAddr;
use crate::{act, grip};
use kin::{Robot, V3};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// 쉬는 자세(틱): 실물 팔이 토크 끈 채 놓이는 자세. 쌍둥이 팔도 여기서 시작한다
pub const REST: [f64; 6] = [2045.0, 1424.0, 2962.0, 2810.0, 2072.0, 1477.0];
/// 위로 들기 자세(모델 도): 쉬는 자세에서 앞으로 나가기 전
const RISE: [f64; 5] = [0.0, -76.94, 52.97, 85.85, 0.0];
/// 집게: 빈손으로 끝까지 닫으면 멈추는 틱(테이프 감은 패드), 그보다 이만큼 넘게 벌어져 있으면 쥠
const EMPTY_CLOSED: f64 = 1354.0;
const HELD_MARGIN: f64 = 30.0;
/// 다시 재기: 이보다 멀면 다시 계획(m), 이보다 멀면 그만둠
const RELOOK_TOL: f64 = 0.003;
const ABORT_TOL: f64 = 0.015;

/// 모델 각(rad, 6) → 서보 틱(관절 영점 보정 뺌)
fn ticks(robot: &Robot, q: &[f64; 6]) -> [f64; 6] {
    let mut t = kin::ticks_from_model(&robot.joint_offset, q);
    t[5] = t[5].clamp(kin::GRIP_TICK0, 2768.0);
    t
}

fn state(arm: &ArmAddr) -> Result<[f64; 6], String> {
    let mut s = TcpStream::connect(&arm.state).map_err(|e| format!("서보 서버 {}: {e}", arm.state))?;
    s.set_read_timeout(Some(Duration::from_secs(2))).ok();
    s.write_all(b"{\"cmd\":\"state\"}\n").map_err(|e| e.to_string())?;
    let mut l = String::new();
    BufReader::new(s).read_line(&mut l).map_err(|e| e.to_string())?;
    let v: Value = serde_json::from_str(&l).map_err(|e| e.to_string())?;
    let p = v["pos"].as_array().filter(|a| a.len() == 6).ok_or("서보 상태 없음")?;
    Ok(std::array::from_fn(|i| p[i].as_f64().unwrap_or(2047.0)))
}

/// 키(앞 키에서 걸리는 초, 틱 6) → 서보 서버. 지금 자세에서 시작
fn send(arm: &ArmAddr, keys: &[(f64, [f64; 6])], torque_off: bool, log: &mut Vec<Value>) -> Result<[f64; 6], String> {
    let now = state(arm)?;
    let mut t = 0.3;
    let mut ks = vec![json!([t, now])];
    for (dt, q) in keys {
        t += dt;
        ks.push(json!([t, q.map(|x| x.round())]));
    }
    let mut s = TcpStream::connect(&arm.motion).map_err(|e| format!("서보 서버 {}: {e}", arm.motion))?;
    s.set_read_timeout(Some(Duration::from_secs(600))).ok();
    writeln!(s, "{}", json!({"keys": ks, "torque_off_end": torque_off})).map_err(|e| e.to_string())?;
    let mut l = String::new();
    BufReader::new(s).read_line(&mut l).map_err(|e| e.to_string())?;
    let v: Value = serde_json::from_str(&l).map_err(|e| e.to_string())?;
    log.push(json!({"move": ks.len() - 1, "answer": v}));
    if v["ok"] != true {
        return Err(format!("서보 서버가 멈춤: {}", v["why"]));
    }
    let p = v["pos"].as_array().filter(|a| a.len() == 6).ok_or("자세 없음")?;
    Ok(std::array::from_fn(|i| p[i].as_f64().unwrap_or(2047.0)))
}

/// 사진 한 장(RGB, 찍은 때 관절 틱)
fn photo(arm: &ArmAddr) -> Result<(Vec<u8>, usize, usize, [f64; 6]), String> {
    let (jpg, pos, _) = crate::source::grab_frame(&arm.camera).map_err(|e| format!("카메라 {}: {e}", arm.camera))?;
    let img = image::load_from_memory(&jpg).map_err(|e| e.to_string())?.to_rgb8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    let t = match pos {
        Some(p) => std::array::from_fn(|i| p[i]),
        None => state(arm)?,
    };
    Ok((img.into_raw(), w, h, t))
}

/// 사진에서 물체 가운데(세계 m, 평면 z 위)와 화소 수: 책상 · 집게가 아닌 화소 덩어리 가운데 기대 자리에 가장 가까운 것
fn locate(robot: &Robot, g: Option<&grip::Grip>, rgb: &[u8], w: usize, h: usize, t: &[f64; 6], z: f64, want: [f64; 2]) -> Option<([f64; 2], usize)> {
    let q = kin::ticks_to_rad(t);
    let cam = robot.camera(&q);
    let intr = robot.intrinsics(w, h);
    let ray = |u: f64, v: f64| -> Option<V3> {
        let d = kin::mv(&cam.r, [(u - intr.cx) / intr.f, -(v - intr.cy) / intr.fy, -1.0]);
        (d[2] < -1e-6).then(|| {
            let s = (z - cam.p[2]) / d[2];
            kin::add(cam.p, kin::scale(d, s))
        })
    };
    let gm = g.map(|g| g.mask(robot, q[5], &intr));
    // 2 화소 칸(320 × 240)에서 물체 후보: 색이 짙거나(채도) 어두움, 집게 아님
    let (cw, ch) = (w / 2, h / 2);
    let mut cand = vec![false; cw * ch];
    for y in 0..ch {
        for x in 0..cw {
            let i = (2 * y * w + 2 * x) * 3;
            let (r, gg, b) = (rgb[i] as f64, rgb[i + 1] as f64, rgb[i + 2] as f64);
            let mx = r.max(gg).max(b);
            let sat = if mx > 0.0 { (mx - r.min(gg).min(b)) / mx } else { 0.0 };
            let on_grip = gm.as_ref().is_some_and(|(m, s)| m.get((2 * y / s) * (w / s) + 2 * x / s).is_some_and(|&b| b != 0));
            cand[y * cw + x] = !on_grip && (sat > 0.35 || mx < 70.0);
        }
    }
    // 덩어리(4 이웃)마다 평면 위 가운데
    let mut lab = vec![0u32; cw * ch];
    let mut best: Option<(f64, [f64; 2], usize)> = None;
    let mut next = 0u32;
    for s0 in 0..cw * ch {
        if !cand[s0] || lab[s0] != 0 {
            continue;
        }
        next += 1;
        let mut stack = vec![s0];
        lab[s0] = next;
        let (mut sx, mut sy, mut n) = (0.0, 0.0, 0usize);
        while let Some(i) = stack.pop() {
            let (x, y) = (i % cw, i / cw);
            if let Some(p) = ray(2.0 * x as f64 + 1.0, 2.0 * y as f64 + 1.0) {
                sx += p[0];
                sy += p[1];
                n += 1;
            }
            for (dx, dy) in [(1i64, 0i64), (-1, 0), (0, 1), (0, -1)] {
                let (nx, ny) = (x as i64 + dx, y as i64 + dy);
                if nx < 0 || ny < 0 || nx >= cw as i64 || ny >= ch as i64 {
                    continue;
                }
                let j = ny as usize * cw + nx as usize;
                if cand[j] && lab[j] == 0 {
                    lab[j] = next;
                    stack.push(j);
                }
            }
        }
        if n < 150 {
            continue;
        }
        let c = [sx / n as f64, sy / n as f64];
        let d = (c[0] - want[0]).hypot(c[1] - want[1]);
        if d < 0.06 && best.is_none_or(|b| d < b.0) {
            best = Some((d, c, n));
        }
    }
    best.map(|b| (b.1, b.2))
}

/// 집기 계획(물체 자리 c m, 모양) → 단계별 모델 각(rad): open(준비 · 벌림), grasp, close, lift
fn plan(dir: &Path, robot_xml: &Path, c: [f64; 2], shape: &str, d: f64, h: f64) -> Result<(Value, Vec<(String, [f64; 6])>), String> {
    let scene = dir.join("scene.txt");
    let line = match shape {
        "cup" => format!("cup {:.4} {:.4} {d:.4} {h:.4} 0.0015 30 120 220 0 target\n", c[0], c[1]),
        _ => format!("box {:.4} {:.4} 0 {d:.4} {d:.4} {h:.4} 30 120 220 0 target\n", c[0], c[1]),
    };
    std::fs::write(&scene, line).map_err(|e| e.to_string())?;
    let j = act::plan_pick(&act::PickOpt { mem: &scene, id: 0, floor_z: kin::DESK_Z, robot: robot_xml, scene: None, shots: None, record: 0, at: 0.0 })?;
    if j["status"] != "ok" {
        return Err(format!("계획 실패: {}", j["status"]));
    }
    let keys = j["physics"]["program"]["keys"].as_array().ok_or("계획에 program 없음")?;
    let ks = keys
        .iter()
        .filter_map(|k| {
            let q = k["q"].as_array()?;
            (q.len() == 6).then(|| (k["label"].as_str().unwrap_or("").to_string(), std::array::from_fn(|i| q[i].as_f64().unwrap_or(0.0).to_radians())))
        })
        .collect();
    Ok((j, ks))
}

fn key<'a>(ks: &'a [(String, [f64; 6])], name: &str) -> Result<&'a [f64; 6], String> {
    ks.iter().find(|k| k.0 == name).map(|k| &k.1).ok_or(format!("계획에 {name} 없음"))
}

pub fn run(v: &[String], robot_xml: PathBuf) -> Result<(), String> {
    let num = |i: usize| v.get(i).and_then(|x| x.parse::<f64>().ok());
    let (Some(x), Some(y)) = (num(1), num(2)) else {
        return Err("pam-arm pick-real <x mm> <y mm> [--shape cup|box] [--d mm] [--h mm] [--go] [--arm host:port]".into());
    };
    let opt = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1)).cloned();
    let shape = opt("--shape").unwrap_or_else(|| "box".into());
    let d = opt("--d").and_then(|s| s.parse::<f64>().ok()).unwrap_or(34.0) / 1000.0;
    let h = opt("--h").and_then(|s| s.parse::<f64>().ok()).unwrap_or(13.0) / 1000.0;
    let go = v.iter().any(|a| a == "--go");
    let arm = ArmAddr::from_args(v, crate::source::REAL_ARM)?;
    let mut robot = kin::load(&robot_xml)?;
    robot.apply_calib(&crate::calib::default_path())?;
    let g = grip::Grip::open(&robot, &robot_xml);
    let dir = PathBuf::from("data/real").join(format!("{}", crate::source::now() as u64));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let zp = kin::DESK_Z + h / 3.0;
    let mut c = [x / 1000.0, y / 1000.0];
    let (j0, mut ks) = plan(&dir, &robot_xml, c, &shape, d, h)?;
    eprintln!("계획: tilt {}° · 고정 턱 자리 {} mm · 벌림 {} mm", j0["grasp"]["tilt_deg"], j0["grasp"]["tcp_mm"], j0["grasp"]["open_mm"]);
    if !go {
        println!("{}", json!({"plan": j0["grasp"], "keys_deg": ks.iter().map(|k| json!({"label": k.0, "q": k.1.map(|x| (x.to_degrees() * 10.0).round() / 10.0)})).collect::<Vec<_>>(), "note": "--go 를 붙이면 실물로 실행"}));
        return Ok(());
    }
    let mut log: Vec<Value> = vec![json!({"start_mm": [x, y], "arm": arm.state, "shape": shape, "d_mm": d * 1000.0, "h_mm": h * 1000.0})];
    let rise = |gq: f64| -> [f64; 6] { [RISE[0].to_radians(), RISE[1].to_radians(), RISE[2].to_radians(), RISE[3].to_radians(), RISE[4].to_radians(), gq] };
    let shut = -0.164;
    let result = (|| -> Result<Value, String> {
        // 준비 자세로(벌림)
        let open = *key(&ks, "open")?;
        send(&arm, &[(4.0, ticks(&robot, &rise(shut))), (3.0, ticks(&robot, &[open[0], open[1], open[2], open[3], open[4], shut])), (1.5, ticks(&robot, &open))], false, &mut log)?;
        // 준비 자세에서 다시 재기
        for k in 0..2 {
            std::thread::sleep(Duration::from_millis(600));
            let (rgb, w, hh, t) = photo(&arm)?;
            let Some((m, n)) = locate(&robot, g.as_ref(), &rgb, w, hh, &t, zp, c) else { return Err("준비 자세 사진에서 물체를 못 찾음".into()) };
            let dd = (m[0] - c[0]).hypot(m[1] - c[1]);
            log.push(json!({"relook": "pre", "round": k, "seen_mm": [m[0] * 1000.0, m[1] * 1000.0], "px": n, "shift_mm": dd * 1000.0}));
            eprintln!("준비 자세에서 잰 자리 ({:.1}, {:.1}) mm, {:.1} mm 차이", m[0] * 1000.0, m[1] * 1000.0, dd * 1000.0);
            if dd < RELOOK_TOL {
                break;
            }
            c = m;
            ks = plan(&dir, &robot_xml, c, &shape, d, h)?.1;
            send(&arm, &[(2.0, ticks(&robot, key(&ks, "open")?))], false, &mut log)?;
        }
        // 집는 높이로 내려가 닫기 전 확인
        let mut grasp = *key(&ks, "grasp")?;
        send(&arm, &[(3.0, ticks(&robot, &grasp))], false, &mut log)?;
        let mut ok = false;
        for k in 0..3 {
            std::thread::sleep(Duration::from_millis(600));
            let (rgb, w, hh, t) = photo(&arm)?;
            image::save_buffer(dir.join(format!("grasp_{k}.png")), &rgb, w as u32, hh as u32, image::ExtendedColorType::Rgb8).ok();
            let Some((m, n)) = locate(&robot, g.as_ref(), &rgb, w, hh, &t, zp, c) else { return Err("집는 높이 사진에서 물체를 못 찾음".into()) };
            let dd = (m[0] - c[0]).hypot(m[1] - c[1]);
            log.push(json!({"relook": "grasp", "round": k, "seen_mm": [m[0] * 1000.0, m[1] * 1000.0], "px": n, "shift_mm": dd * 1000.0}));
            eprintln!("집는 높이에서 잰 자리 ({:.1}, {:.1}) mm, {:.1} mm 차이", m[0] * 1000.0, m[1] * 1000.0, dd * 1000.0);
            if dd < RELOOK_TOL {
                ok = true;
                break;
            }
            if dd > ABORT_TOL || k == 2 {
                break;
            }
            // 15 mm 들어 옮긴 뒤 다시 내려감(고정 턱이 물체를 치지 않게)
            c = m;
            let up = |q: &[f64; 6]| -> Result<[f64; 6], String> {
                let p = robot.tcp(q).p;
                let ik = robot.tcp_ik([p[0], p[1], p[2] + 0.015], kin::mv(&robot.tcp(q).r, [1.0, 0.0, 0.0]), &[q[0], q[1], q[2], q[3], q[4]]).ok_or("들기 IK 실패")?.0;
                Ok([ik[0], ik[1], ik[2], ik[3], ik[4], q[5]])
            };
            let lifted = up(&grasp)?;
            ks = plan(&dir, &robot_xml, c, &shape, d, h)?.1;
            grasp = *key(&ks, "grasp")?;
            let over = up(&grasp)?;
            send(&arm, &[(1.0, ticks(&robot, &lifted)), (1.5, ticks(&robot, &over)), (1.5, ticks(&robot, &grasp))], false, &mut log)?;
        }
        if !ok {
            return Ok(json!({"held": false, "why": "닫기 전 사진에서 물체가 집게 사이에 맞지 않음"}));
        }
        let close = *key(&ks, "close")?;
        let p = send(&arm, &[(2.5, ticks(&robot, &close))], false, &mut log)?;
        let held = p[5] > EMPTY_CLOSED + HELD_MARGIN;
        log.push(json!({"closed_ticks": p[5], "held": held}));
        if !held {
            return Ok(json!({"held": false, "why": format!("닫은 집게 틱 {} (빈손 {})", p[5], EMPTY_CLOSED)}));
        }
        let lift = *key(&ks, "lift")?;
        let p = send(&arm, &[(3.0, ticks(&robot, &lift)), (1.5, ticks(&robot, &lift))], false, &mut log)?;
        let held_up = p[5] > EMPTY_CLOSED + HELD_MARGIN;
        if let Ok((rgb, w, hh, _)) = photo(&arm) {
            image::save_buffer(dir.join("lifted.png"), &rgb, w as u32, hh as u32, image::ExtendedColorType::Rgb8).ok();
        }
        log.push(json!({"lifted_ticks": p[5], "held": held_up}));
        // 내려놓기
        send(&arm, &[(3.0, ticks(&robot, &close)), (1.5, ticks(&robot, &grasp))], false, &mut log)?;
        Ok(json!({"held": held_up, "grip_ticks": p[5]}))
    })();
    // 어떻게 끝났든 벌린 채 위로 → 쉬는 자세 · 토크 끔
    let back = (|| -> Result<(), String> {
        let open = *key(&ks, "open")?;
        send(&arm, &[(2.5, ticks(&robot, &open)), (1.5, ticks(&robot, &[open[0], open[1], open[2], open[3], open[4], shut])), (4.0, ticks(&robot, &rise(shut))), (3.5, REST)], true, &mut log)?;
        Ok(())
    })();
    let out = json!({"result": result.as_ref().map_err(|e| e.clone()), "back_to_rest": back.as_ref().map_err(|e| e.clone()).is_ok(), "log": log, "dir": dir});
    std::fs::write(dir.join("log.json"), serde_json::to_string_pretty(&out).unwrap()).ok();
    println!("{}", serde_json::to_string(&json!({"result": out["result"], "back_to_rest": out["back_to_rest"], "dir": dir})).unwrap());
    back?;
    result.map(|_| ())
}
