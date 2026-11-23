//! 인식 캐시: 기록의 사진마다 PAM 과 같은 한 장 인식(SAM 3 글 프롬프트 → 자기 마스크 거르기 → 책상 발자국)을 한 번 돌려
//! JSON 줄로 남긴다. 두 조건(기억 없음 · PAM)이 같은 검출을 쓰게 하고, 나머지 실험은 이 캐시만 읽어 CPU 로 돈다.
//! 사진의 책상 발자국(네 모서리 광선이 책상과 만나는 다각형)도 함께 남겨 "그 자세에서 무엇이 보이는가"를 판정한다.

use serde_json::{Value, json};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub struct Frame {
    pub src: String,
    pub idx: usize,
    pub jpg: PathBuf,
    pub t: f64,
    pub state: [f64; 6],
    pub ep: Option<usize>,
    pub gt: Option<[f64; 2]>,
    pub phase: i64,
}

fn st6(v: &Value) -> [f64; 6] {
    let mut s = [0.0, 0.0, 0.0, 0.0, 0.0, 0.66];
    if let Some(a) = v.as_array() {
        for (i, x) in a.iter().take(6).enumerate() {
            s[i] = x.as_f64().unwrap_or(0.0);
        }
    }
    s
}

/// 기록 폴더 → 사진들. 쓸기(index.json) · 데모 묶음(ep_*/meta.json, 사진 지연 0.23 s 를 관절값에 반영)
pub fn frames(spec: &Path, every: usize) -> Vec<Frame> {
    let name = spec.file_name().unwrap().to_string_lossy().into_owned();
    let mut out = vec![];
    if spec.join("index.json").exists() {
        let idx: Vec<Value> = serde_json::from_slice(&std::fs::read(spec.join("index.json")).unwrap()).unwrap();
        for (i, e) in idx.iter().enumerate() {
            let f = e["frame"].as_u64().unwrap_or(i as u64) as usize;
            let jpg = spec.join(format!("rgb_{f:05}.jpg"));
            if jpg.exists() {
                out.push(Frame { src: name.clone(), idx: f, jpg, t: i as f64 * 2.0, state: st6(&e["state"]), ep: None, gt: None, phase: -1 });
            }
        }
        return out;
    }
    let mut eps: Vec<PathBuf> = std::fs::read_dir(spec).unwrap().flatten().map(|d| d.path()).filter(|p| p.join("meta.json").exists()).collect();
    eps.sort();
    for d in eps {
        let m: Value = serde_json::from_slice(&std::fs::read(d.join("meta.json")).unwrap()).unwrap();
        let ep: usize = d.file_name().unwrap().to_string_lossy().trim_start_matches("ep_").parse().unwrap();
        let fps = m["fps"].as_f64().unwrap_or(30.0);
        let states = m["state"].as_array().cloned().unwrap_or_default();
        let phase = m["phase"].as_array().cloned().unwrap_or_default();
        let gt = m["eraser_ctr"].as_array().map(|a| [a[0].as_f64().unwrap(), a[1].as_f64().unwrap()]);
        let lag = (0.233 * fps).round() as usize;
        let mut steps: Vec<usize> = (0..states.len()).filter(|s| d.join(format!("rgb_{s:04}.jpg")).exists()).collect();
        // 첫 사진(시작 자세)은 늘 넣고, 나머지는 every 장마다
        let first = steps.first().copied();
        steps.retain(|s| Some(*s) == first || (s / 2) % every == 0);
        for s in steps {
            out.push(Frame {
                src: name.clone(),
                idx: ep * 10000 + s,
                jpg: d.join(format!("rgb_{s:04}.jpg")),
                t: s as f64 / fps,
                state: st6(&states[s.saturating_sub(lag)]),
                ep: Some(ep),
                gt,
                phase: phase.get(s).and_then(|v| v.as_i64()).unwrap_or(-1),
            });
        }
    }
    out
}

/// 사진 네 모서리(조금 안쪽)의 책상 교점. 하나라도 책상에 안 닿으면 None
pub fn view_poly(cam: &kin::Pose, intr: &kin::Intr) -> Option<Vec<[f64; 2]>> {
    let dp = kin::DeskPlane { desk_z: kin::DESK_Z };
    use kin::DepthSource;
    let (w, h) = (intr.w as f64, intr.h as f64);
    let mut p = vec![];
    for (u, v) in [(0.04, 0.04), (0.96, 0.04), (0.96, 0.80), (0.04, 0.80)] {
        // 아래 20 % 는 집게가 가림
        let x = dp.point(cam, intr, u * w, v * h, 0.0)?;
        p.push([x[0], x[1]]);
    }
    Some(p)
}

#[cfg(feature = "gpu")]
pub fn run(out: &Path, specs: &[PathBuf], every: usize) {
    let robot = crate::load_robot();
    let meshdir = crate::home("~/skillarm/models/so101/assets");
    let grip_sm = kin::SelfMask::new(&robot, &meshdir, &["gripper", "moving_jaw_so101_v1"], 4).expect("self mask");
    let arm_sm = kin::SelfMask::new(&robot, &meshdir, &["base", "shoulder", "upper_arm", "lower_arm", "wrist"], 4).ok();
    let prompts = crate::home("~/pam/vocab/sam3_prompts.txt");
    let mut sam = vision::sam3::Sam3::new(&crate::home("~/pam/models/sam3"), &prompts, 0.3).expect("sam3");
    eprintln!("sam3 prompts: {:?}", sam.prompts);
    // 이어 하기: 이미 쓴 사진은 건너뜀
    let mut done = std::collections::HashSet::new();
    if let Ok(t) = std::fs::read_to_string(out) {
        for l in t.lines() {
            if let Ok(v) = serde_json::from_str::<Value>(l) {
                done.insert(v["jpg"].as_str().unwrap_or("").to_string());
            }
        }
    }
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(out).unwrap();
    let all: Vec<Frame> = specs.iter().flat_map(|s| frames(s, every)).collect();
    eprintln!("frames: {} (done {})", all.len(), done.len());
    let t0 = Instant::now();
    let mut n = 0;
    for fr in &all {
        let key = fr.jpg.to_string_lossy().into_owned();
        if done.contains(&key) {
            continue;
        }
        let im = image::open(&fr.jpg).unwrap().to_rgb8();
        let (w, h) = (im.width() as usize, im.height() as usize);
        let rgb = im.into_raw();
        let q = kin::rec_to_rad(&fr.state);
        let cam = robot.camera(&q);
        let intr = robot.intrinsics(w, h);
        let fwd_z = -cam.r[2][2];
        let looking = fwd_z <= -0.34 && cam.p[2] - kin::DESK_Z >= 0.06;
        let poly = view_poly(&cam, &intr);
        let mut dets = vec![];
        let mut seg_ms = 0.0;
        if looking {
            let ts = Instant::now();
            let r = sam.run(&rgb, w, h).unwrap_or_default();
            seg_ms = ts.elapsed().as_secs_f64() * 1e3;
            let gm = grip_sm.mask(&robot, q[5], &intr);
            let am = arm_sm.as_ref().map(|a| a.render(&robot, &q, &intr));
            let s = grip_sm.scale;
            let mw = w / s;
            let ex = |x: usize, y: usize| {
                let k = (y / s) * mw + x / s;
                gm.get(k).copied().unwrap_or(0) == 1 || am.as_ref().is_some_and(|a| a.get(k).copied().unwrap_or(0) == 1)
            };
            let dp = kin::DeskPlane { desk_z: kin::DESK_Z };
            for (d, pi) in r {
                if d.area >= w * h * 3 / 10 {
                    continue;
                }
                let (mut nn, mut en) = (0, 0);
                for y in (d.y0..d.y1).step_by(4) {
                    for x in (d.x0..d.x1).step_by(4) {
                        if d.at(x, y) {
                            nn += 1;
                            if ex(x, y) {
                                en += 1;
                            }
                        }
                    }
                }
                if nn == 0 || en * 10 >= nn * 3 {
                    continue;
                }
                let Some(fp) = memory::geom::footprint(&d.mask, [d.x0, d.y0, d.x1, d.y1], &cam, &intr, &dp, 0.006) else { continue };
                if !(fp.len >= 0.012 && fp.len <= 0.30 && fp.wid >= 0.004) {
                    continue;
                }
                let partial = d.x0 <= 3 || d.y0 <= 3 || d.x1 + 3 >= w || d.y1 + 3 >= h;
                dets.push(json!({
                    "label": sam.prompts.get(pi).cloned().unwrap_or_default(),
                    "score": d.score, "ctr": [fp.ctr[0], fp.ctr[1]], "yaw": fp.yaw, "len": fp.len, "wid": fp.wid,
                    "bbox": [d.x0, d.y0, d.x1, d.y1], "partial": partial,
                }));
            }
        }
        let rec = json!({
            "src": fr.src, "idx": fr.idx, "jpg": key, "t": fr.t, "state": fr.state, "ep": fr.ep, "gt": fr.gt, "phase": fr.phase,
            "w": w, "h": h, "cam_p": cam.p, "fwd_z": fwd_z, "looking": looking, "view": poly, "seg_ms": seg_ms, "dets": dets,
        });
        writeln!(f, "{rec}").unwrap();
        n += 1;
        if n % 50 == 0 {
            eprintln!("[{n}] {:.1} s, {:.0} ms/frame", t0.elapsed().as_secs_f64(), t0.elapsed().as_secs_f64() * 1e3 / n as f64);
        }
    }
    eprintln!("percept → {} ({n} new frames)", out.display());
}
