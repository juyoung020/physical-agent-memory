//! `pam-bench real`: 실팔 시도 기록(data/real_trials/<시각>/trial.json · joints.jsonl · 사진)을 검토해 원인을 다시 나누고,
//! 원인마다 고칠 담당 · 고칠 것을 붙이고, 수정 전/후(같은 과제) 성공률 표를 docs/results/real_failure_review.md 로 쓴다.
//!
//! arm.rs 의 자동 분류(cause)는 오류 문자열만 본다. 여기서는 기록된 수치로 더 나눈다:
//! - 빈손: 내리다 접촉으로 일찍 멈춤(계획보다 8 mm 넘게 높음) → 턱이 물체 위 · 모서리에 걸림
//!         다시 본 기억 자리가 10 mm 넘게 바뀜 → 기억 위치 오차(크기 · 방향)
//!         그 밖 → 잡기 중심 · 턱 오프셋(기억은 맞았음)
//! - 들어 올린 뒤 집게가 더 닫힘 → 미끄러짐, 놓은 뒤 목표에서 20 mm 넘게 → 놓기 오차, 서보 60 °C → 과열
//! - 사람이 적은 `cause_review` 가 있으면 그것을 씀(사진을 보고 판정한 것)

use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;

pub struct Review {
    pub key: String,
    pub ok: bool,
    pub task: String,
    pub fix: String,
    pub cause: String,
    pub detail: String,
    pub auto: String,
    pub issues: Vec<(String, String, String)>,
}

/// 원인 → (고칠 담당, 고칠 것)
pub fn owner(cause: &str) -> (&'static str, &'static str) {
    if cause.starts_with("memory position error") {
        ("map / pose (`kin`, `memory/src/geom.rs`)", "object height in the footprint, ChArUco calibration by default, re-look from straight above before closing")
    } else if cause.starts_with("jaw landed on the object") {
        ("arm skill (`pam/src/arm.rs`) + grasp (`pam/src/grasp.rs`)", "approach from 3 cm above the remembered top, centre the fixed jaw offset (~2 cm) on the closing axis, open wider on small objects")
    } else if cause.starts_with("empty grasp, memory was right") {
        ("grasp (`pam/src/grasp.rs`, `/api/grasp` tcp_target)", "use the fixed-jaw reference point for the TCP target, close along the measured short axis, check the opening against the object width")
    } else if cause.starts_with("slipped") {
        ("arm skill (`pam/src/arm.rs`)", "lower to the object's mid-height before closing, slower lift, hold torque during lift")
    } else if cause.starts_with("placement error") {
        ("arm skill + planner (`physics/`)", "lower until contact before opening, re-look after release")
    } else if cause.starts_with("overheat guard false trip") {
        ("servo server (`skillarm/servo`) + scripts", "debounce the temperature reading (1 s, done in 48a67c4); every script stops on a refused command instead of reading it as contact")
    } else if cause.starts_with("overheat") {
        ("servo / session (`skillarm/servo`)", "rest pose with torque off between trials, cap duty cycle, check the shoulder temperature before each trial")
    } else if cause.starts_with("plan failed") {
        ("planner (`physics/`)", "reachability of the grasp pose, tilt, desk height")
    } else if cause.starts_with("unknown") {
        ("integration (`pam/src/arm.rs` trial log)", "record gripper ticks, joints and the wrist photos for every manual run")
    } else {
        ("integration", "inspect the photos")
    }
}

fn f(v: &Value) -> Option<f64> {
    v.as_f64()
}

fn xy(v: &Value) -> Option<[f64; 2]> {
    Some([v[0].as_f64()?, v[1].as_f64()?])
}

pub fn review(key: &str, t: &Value, robot: &kin::Robot) -> Review {
    let ev = t["events"].as_array().cloned().unwrap_or_default();
    let stage = |n: &str| ev.iter().filter(|e| e["stage"].as_str().is_some_and(|s| s.starts_with(n))).cloned().collect::<Vec<_>>();
    let mut detail = vec![];
    // 다시 본 뒤 기억 자리 변화(mm · 방향)
    let mut relook = None;
    for e in stage("reobserve") {
        if let (Some(a), Some(b)) = (xy(&e["pam_before"]), xy(&e["pam_after"])) {
            let (dx, dy) = ((b[0] - a[0]) * 1e3, (b[1] - a[1]) * 1e3);
            relook = Some((dx.hypot(dy), dx, dy));
            detail.push(format!("re-look moved {:.0} mm (dx {:+.0}, dy {:+.0})", dx.hypot(dy), dx, dy));
        }
    }
    // 접촉 높이: 접촉에서 멈춘 자세와 계획한 내림 자세의 집게 끝 높이 차(mm)
    let mut early = None;
    for e in stage("contact") {
        let (Some(p), Some(q)) = (e["ticks"].as_array(), e["planned_lower"].as_array()) else { continue };
        let p: Vec<f64> = p.iter().filter_map(|x| x.as_f64()).collect();
        let q: Vec<f64> = q.iter().filter_map(|x| x.as_f64()).collect();
        if p.len() >= 6 && q.len() >= 6 {
            let zp = robot.tcp(&kin::ticks_to_rad(&p)).p[2];
            let zq = robot.tcp(&kin::ticks_to_rad(&q)).p[2];
            let mm = (zp - zq) * 1e3;
            early = Some(mm);
            if e["contact"] == true {
                detail.push(format!("contact stop {mm:.0} mm above the planned depth"));
            }
        }
    }
    let grips: Vec<f64> = stage("close").iter().filter_map(|e| f(&e["grip_ticks"])).collect();
    if !grips.is_empty() {
        detail.push(format!("gripper stopped at {}", grips.iter().map(|g| format!("{g:.0}")).collect::<Vec<_>>().join(" / ")));
    }
    let lift = stage("lift").first().and_then(|e| f(&e["grip_ticks"]));
    let place_err = f(&t["result"]["target_error_mm"]);
    let temp = f(&t["temp_max"]).unwrap_or(0.0);
    if temp > 0.0 {
        detail.push(format!("max servo {temp:.0} °C"));
    }
    let err = t["error"].as_str().unwrap_or("").to_lowercase();
    let auto = t["cause"].as_str().or_else(|| t["cause_manual"].as_str()).unwrap_or("").to_string();
    let ok = t["ok"] == true && place_err.is_none_or(|e| e <= 20.0);
    let cause = if let Some(c) = t["cause_review"].as_str() {
        c.to_string()
    } else if ok {
        "success".into()
    } else if temp >= 60.0 || err.contains("thermal") {
        "overheat (servo guard parked the arm)".into()
    } else if t["stage"] == "plan" || err.contains("planner") || err.contains("no collision-free") {
        "plan failed".into()
    } else if err.contains("object moved") {
        "memory position error (moved > 3 cm between plan and re-look)".into()
    } else if err.contains("empty grasp") {
        if early.is_some_and(|m| m > 8.0) {
            "jaw landed on the object (contact stop above the planned depth)".into()
        } else if relook.is_some_and(|r| r.0 > 10.0) {
            format!("memory position error ({:.0} mm at the re-look)", relook.unwrap().0)
        } else {
            "empty grasp, memory was right (grasp centre / jaw offset)".into()
        }
    } else if err.contains("slipped") {
        format!("slipped after lift (gripper {} ticks)", lift.map(|g| format!("{g:.0}")).unwrap_or_default())
    } else if t["ok"] == true && place_err.is_some_and(|e| e > 20.0) {
        format!("placement error ({:.0} mm)", place_err.unwrap())
    } else {
        "unknown (no gripper / joint record)".into()
    };
    for k in ["note", "review_note"] {
        if let Some(n) = t[k].as_str() {
            detail.push(n.to_string());
        }
    }
    let task = t["task"].as_str().or_else(|| t["meta"]["command"].as_str()).unwrap_or("").to_string();
    let fix = t["fix"].as_str().or_else(|| t["meta"]["fix"].as_str()).unwrap_or("baseline").to_string();
    let issues = t["issues"]
        .as_array()
        .map(|a| a.iter().map(|x| (x[0].as_str().unwrap_or("").to_string(), x[1].as_str().unwrap_or("").to_string(), x[2].as_str().unwrap_or("").to_string())).collect())
        .unwrap_or_default();
    Review { key: key.into(), ok, task, fix, cause, detail: detail.join("; "), auto, issues }
}

pub fn run(root: &Path, out: &Path) {
    let robot = crate::load_robot();
    let mut rows = vec![];
    if let Ok(rd) = std::fs::read_dir(root) {
        for d in rd.flatten() {
            if let Ok(b) = std::fs::read(d.path().join("trial.json")) {
                if let Ok(v) = serde_json::from_slice::<Value>(&b) {
                    rows.push(review(&d.file_name().to_string_lossy(), &v, &robot));
                }
            }
        }
    }
    rows.sort_by(|a, b| a.key.cmp(&b.key));
    let n = rows.len();
    let fails: Vec<&Review> = rows.iter().filter(|r| !r.ok).collect();
    let mut md = format!(
        "# Real-arm failure review\n\nRebuilt by `pam-bench real` from `data/real_trials/*/trial.json` ({n} trials, {} failed). \
         Causes are re-derived from the recorded numbers (re-look shift, contact depth, gripper ticks, lift, placement error, servo temperature) \
         or taken from `cause_review` when a person judged the photos. The automatic class from `pam/src/arm.rs` is kept for comparison.\n\n",
        fails.len()
    );
    // 원인별 · 담당 · 고칠 것(건수 순)
    let mut by: BTreeMap<String, Vec<&Review>> = BTreeMap::new();
    for r in &fails {
        let k = r.cause.split(" (").next().unwrap_or(&r.cause).to_string();
        by.entry(k).or_default().push(r);
    }
    let mut v: Vec<_> = by.into_iter().collect();
    v.sort_by(|a, b| b.1.len().cmp(&a.1.len()));
    md += "## Causes, owners and fixes (most frequent first)\n\n| # | Cause | Failures | Share | Owner | Fix | Trials |\n|---|---|---|---|---|---|---|\n";
    for (i, (c, rs)) in v.iter().enumerate() {
        let (o, fx) = owner(c);
        md += &format!(
            "| {} | {c} | {} | {:.0} % | {o} | {fx} | {} |\n",
            i + 1,
            rs.len(),
            100.0 * rs.len() as f64 / fails.len().max(1) as f64,
            rs.iter().map(|r| format!("`{}`", r.key)).collect::<Vec<_>>().join(" ")
        );
    }
    // 수정 전 · 후: 같은 과제끼리, 수정 이름(trial.json 의 fix) 순서는 처음 나온 차례
    let mut fixes: Vec<String> = vec![];
    for r in &rows {
        if !fixes.contains(&r.fix) {
            fixes.push(r.fix.clone());
        }
    }
    let mut tasks: Vec<String> = rows.iter().map(|r| r.task.clone()).collect();
    tasks.sort();
    tasks.dedup();
    md += "\n## Success before / after each fix (same task)\n\n| Task |";
    for fx in &fixes {
        md += &format!(" {fx} |");
    }
    md += "\n|---|";
    for _ in &fixes {
        md += "---|";
    }
    md += "\n";
    for t in tasks.iter().chain(std::iter::once(&"all".to_string())) {
        md += &format!("| {t} |");
        for fx in &fixes {
            let s: Vec<&Review> = rows.iter().filter(|r| &r.fix == fx && (t == "all" || &r.task == t)).collect();
            let ok = s.iter().filter(|r| r.ok).count();
            md += &if s.is_empty() { " – |".to_string() } else { format!(" {ok}/{} ({:.0} %) |", s.len(), 100.0 * ok as f64 / s.len() as f64) };
        }
        md += "\n";
    }
    md += "\n## Other issues seen (not the primary cause of a failure)\n\n| Trial | Issue | Owner | Fix |\n|---|---|---|---|\n";
    for r in &rows {
        for (i, o, fx) in &r.issues {
            md += &format!("| `{}` | {i} | {o} | {fx} |\n", r.key);
        }
    }
    md += "\n## Trials\n\n| Trial | Task | Fix | OK | Reviewed cause | arm.rs class | Evidence |\n|---|---|---|---|---|---|---|\n";
    for r in &rows {
        md += &format!("| `{}` | {} | {} | {} | {} | {} | {} |\n", r.key, r.task.replace('|', "/"), r.fix, if r.ok { "yes" } else { "no" }, r.cause, r.auto, r.detail.replace('|', "/"));
    }
    std::fs::write(out, &md).unwrap();
    println!("{md}");
    let _ = json!(null);
}
