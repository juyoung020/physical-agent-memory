//! `pam-arm depth-bench <폴더>... [--depth <공급자>] [--every N] [--note 글]`: 깊이 평가기.
//!
//! 폴더마다(`pam-arm sim-export` + Blender 사진) `f_<k>.png`(사실적 사진) · `d_<k>.u16`(정답 깊이) · `poses.txt`(카메라 자세 · 내부 값)를 읽어,
//! 깊이 공급자가 뷰어에 보낼 깊이(책상 평면 맞춤 포함, 실물과 같은 경로)를 정답과 화소마다 비교한다.
//! 정답 0.12–1.2 m 화소만(집게 · 먼 곳 뺌), 높이로 책상(5 mm 아래) · 물체를 나눈다.
//!
//! 합격(가까운 물체 위주): 물체 중앙 오차 ≤ 10 mm · 전체 중앙 ≤ 8 mm · 전체 p90 ≤ 30 mm · 덮은 몫 ≥ 95 %.
//! 결과는 화면 · `data/depthbench/leaderboard.jsonl`(한 줄 = 시도 하나)에.
use crate::{depth, eval};
use std::io::Write;
use std::path::{Path, PathBuf};

pub struct Opt {
    pub dirs: Vec<PathBuf>,
    pub depth: String,
    pub every: usize,
    pub note: String,
}

pub fn parse(v: &[String]) -> Option<Opt> {
    let mut o = Opt { dirs: vec![], depth: depth::DEFAULT.into(), every: 1, note: String::new() };
    let mut i = 1;
    while i < v.len() {
        match v[i].as_str() {
            "--depth" => (o.depth, i) = (v.get(i + 1)?.clone(), i + 1),
            "--every" => (o.every, i) = (v.get(i + 1)?.parse().ok()?, i + 1),
            "--note" => (o.note, i) = (v.get(i + 1)?.clone(), i + 1),
            d => o.dirs.push(d.into()),
        }
        i += 1;
    }
    (!o.dirs.is_empty()).then_some(o)
}

/// poses.txt 한 줄 → (장면 번호, 카메라, 내부 값)
fn pose_line(l: &str) -> Option<(usize, kin::Pose, kin::Intr)> {
    let v: Vec<f64> = l.split_whitespace().filter_map(|x| x.parse().ok()).collect();
    if v.len() < 17 {
        return None;
    }
    let intr = kin::Intr { w: 640, h: 480, f: v[1], fy: v[2], cx: v[3], cy: v[4], dist: [0.0; 5] };
    let cam = kin::Pose { p: [v[5], v[6], v[7]], r: [[v[8], v[9], v[10]], [v[11], v[12], v[13]], [v[14], v[15], v[16]]] };
    Some((v[0] as usize, cam, intr))
}

fn pass(j: &serde_json::Value) -> bool {
    let g = |a: &str, b: &str| j[a][b].as_f64().unwrap_or(f64::MAX);
    g("objects", "median_abs_mm") <= 10.0 && g("all", "median_abs_mm") <= 8.0 && g("all", "p90_abs_mm") <= 30.0 && j["coverage"].as_f64().unwrap_or(0.0) >= 0.95
}

pub fn run(o: &Opt) -> Result<serde_json::Value, String> {
    depth::Provider::open(&o.depth)?;
    let mut total = eval::DepthEval::default();
    let mut per = serde_json::Map::new();
    let t0 = std::time::Instant::now();
    let mut n = 0usize;
    let mut unaligned = 0usize;
    let mut wob = vec![];
    for d in &o.dirs {
        // 장면마다 새 공급자(다시점 기록이 장면을 넘지 않게)
        let mut dp = depth::Provider::open(&o.depth)?;
        let mut ev = eval::DepthEval::default();
        let txt = std::fs::read_to_string(d.join("poses.txt")).map_err(|e| format!("{}: {e}", d.display()))?;
        for (k, cam, intr) in txt.lines().filter_map(pose_line) {
            let fp = d.join(format!("f_{k:04}.png"));
            let Ok(img) = image::open(&fp) else { continue };
            let rgb = img.to_rgb8().into_raw();
            if k % o.every != 0 {
                // 평가하지 않는 사진도 다시점 이웃으로(실물처럼 모든 사진이 지나간다)
                dp.observe(&rgb, 640, 480, &cam);
                continue;
            }
            let gb = std::fs::read(d.join(format!("d_{k:04}.u16"))).map_err(|e| e.to_string())?;
            let gt: Vec<u16> = gb.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            let name = format!("{}/{k}", d.display());
            let Some(pred) = dp.depth(&rgb, 640, 480, &name, &cam, &intr)? else { continue };
            ev.frame(&pred, &gt, 640, 480, &cam, &intr);
            total.frame(&pred, &gt, 640, 480, &cam, &intr);
            n += 1;
        }
        let name = d.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let w = eval::wobble(&ev.obj_scale);
        let mut sj = short(&ev.json());
        sj["wobble"] = eval::wobble_json(&w);
        wob.extend(w);
        sj["unaligned"] = serde_json::json!(dp.unaligned());
        unaligned += dp.unaligned();
        per.insert(name, sj);
    }
    if n == 0 {
        return Err("평가할 사진 없음(f_<k>.png)".into());
    }
    let tj = total.json();
    let mut j = short(&tj);
    j["pass"] = serde_json::json!(pass(&tj));
    // 흔들림은 장면 안에서만(장면 경계 쌍 뺌)
    j["wobble"] = eval::wobble_json(&wob);
    j["depth"] = serde_json::json!(o.depth);
    j["note"] = serde_json::json!(o.note);
    j["frames"] = serde_json::json!(n);
    j["unaligned"] = serde_json::json!(unaligned);
    j["ms_per_frame"] = serde_json::json!(t0.elapsed().as_secs_f64() * 1000.0 / n as f64);
    j["scenes"] = serde_json::Value::Object(per);
    j["time"] = serde_json::json!(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0));
    let lb = Path::new("data/depthbench/leaderboard.jsonl");
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(lb) {
        let _ = writeln!(f, "{}", serde_json::to_string(&j).unwrap());
    }
    Ok(j)
}

/// 핵심 수만: 덮은 몫, 전체 · 책상 · 물체의 중앙 · p90 · AbsRel · δ<1.05 (흔들림은 run 이 붙임)
fn short(j: &serde_json::Value) -> serde_json::Value {
    let part = |k: &str| {
        let a = &j[k];
        serde_json::json!({"median_abs_mm": a["median_abs_mm"], "p90_abs_mm": a["p90_abs_mm"], "abs_rel": a["abs_rel"], "delta105": a["delta105"]})
    };
    serde_json::json!({"coverage": j["coverage"], "all": part("all"), "desk": part("desk"), "objects": part("objects")})
}

pub fn print(j: &serde_json::Value) {
    let f = |v: &serde_json::Value| v.as_f64().unwrap_or(f64::NAN);
    let line = |name: &str, a: &serde_json::Value| {
        println!("  {name:10} 중앙 {:6.1} mm  p90 {:6.1} mm  AbsRel {:.3}  δ<1.05 {:4.0} %", f(&a["median_abs_mm"]), f(&a["p90_abs_mm"]), f(&a["abs_rel"]), f(&a["delta105"]) * 100.0);
    };
    println!("깊이 평가: {} · 사진 {} 장(책상에 못 맞춤 {}) · 장당 {:.0} ms · 덮은 몫 {:.1} % · 합격 {}", j["depth"].as_str().unwrap_or(""), j["frames"], j["unaligned"], f(&j["ms_per_frame"]), f(&j["coverage"]) * 100.0,
        if j["pass"].as_bool() == Some(true) { "예" } else { "아니오" });
    line("전체", &j["all"]);
    line("책상", &j["desk"]);
    line("물체", &j["objects"]);
    let wb = &j["wobble"];
    println!("  물체 배율 흔들림(이웃 장) 중앙 {:.1} % · p95 {:.1} % · 최대 {:.1} %(쌍 {})", f(&wb["median_pct"]), f(&wb["p95_pct"]), f(&wb["max_pct"]), wb["pairs"]);
    if let Some(m) = j["scenes"].as_object() {
        for (k, v) in m {
            println!("  [{k}] 전체 중앙 {:.1} mm · 물체 중앙 {:.1} · p90 {:.1} mm · 덮은 몫 {:.0} % · 흔들림 p95 {:.1} %", f(&v["all"]["median_abs_mm"]), f(&v["objects"]["median_abs_mm"]), f(&v["objects"]["p90_abs_mm"]), f(&v["coverage"]) * 100.0, f(&v["wobble"]["p95_pct"]));
        }
    }
}
