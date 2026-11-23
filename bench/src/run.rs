//! `pam-bench run`: 캐시 · 재생 평가 · 질의 결과를 읽어 모든 실험을 돌리고 표(Markdown) · JSON · 그림을 쓴다.

use crate::data::*;
use crate::sim::*;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

pub struct Paths {
    pub data: PathBuf,
    pub eval: PathBuf,
    pub out_png: PathBuf,
}

fn eval_before(p: &Path) -> HashMap<usize, Value> {
    let v: Value = serde_json::from_slice(&std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))).unwrap();
    v["per_episode"].as_array().unwrap().iter().map(|e| (e["ep"].as_u64().unwrap() as usize, e["before"].clone())).collect()
}

pub const CONDS: [&str; 4] = ["A no memory", "B PAM", "C PAM, no persistence", "B PAM (answer only)"];

pub fn agg(trials: &[Trial]) -> BTreeMap<(String, String), Value> {
    let mut m: BTreeMap<(String, String), Vec<&Trial>> = BTreeMap::new();
    for t in trials {
        m.entry((t.family.clone(), t.cond.clone())).or_default().push(t);
    }
    m.into_iter()
        .map(|(k, v)| {
            let n = v.len();
            let ok = v.iter().filter(|t| t.ok).count();
            (
                k,
                json!({
                    "n": n, "success": ok as f64 / n as f64,
                    // 서로 다른 과제 수(지우개는 에피소드마다 10 번 굴림 → 구간은 과제 수로)
                    "n_tasks": v.iter().map(|t| t.task.as_str()).collect::<std::collections::HashSet<_>>().len(),
                    "time_s_median": median(v.iter().map(|t| t.time_s).collect()),
                    "time_s_p90": pct(v.iter().map(|t| t.time_s).collect(), 0.9),
                    "views_median": median(v.iter().map(|t| t.views as f64).collect()),
                    "views_mean": v.iter().map(|t| t.views as f64).sum::<f64>() / n as f64,
                    "joint_rad_median": median(v.iter().map(|t| t.joint_rad).collect()),
                    "cam_m_median": median(v.iter().map(|t| t.cam_m).collect()),
                    "err_cm_median": median(v.iter().map(|t| t.err_cm).filter(|e| e.is_finite()).collect()),
                }),
            )
        })
        .collect()
}

pub fn run(p: &Paths) {
    let cache = load_cache(&p.data.join("percept.jsonl"));
    let demo_root = crate::home("~/skillarm/vla/data/real_demo/eraser_1123");
    let omega = measure_omega(&demo_root);
    let seg = median(cache.iter().filter(|r| r.looking).map(|r| r.seg_ms).collect());
    let tm = TimeModel { omega, settle_s: 0.5, percept_s: seg / 1e3 };
    let w1 = World::new("sweep_1123", cache.iter().filter(|r| r.src == "sweep_1123").cloned().collect());
    let w2 = World::new("sweep_1123b", cache.iter().filter(|r| r.src == "sweep_1123b").cloned().collect());
    let demo: Vec<Rec> = cache.iter().filter(|r| r.ep.is_some()).cloned().collect();
    let gt1 = pseudo_gt(&w1);
    let gt2 = pseudo_gt(&w2);
    let (recall, errs, n_in_view) = eraser_detector_stats(&demo);
    let r_verify = median(w1.recs.iter().map(|r| inradius(r.view.as_ref().unwrap())).collect());
    eprintln!(
        "time model: omega {omega:.2} rad/s, perception {seg:.0} ms/view; W1 {} views, survey {}; W2 {} views, survey {}; gt objects W1 {} W2 {}; eraser recall {recall:.2} ({n_in_view} in-view frames), r_verify {:.1} cm",
        w1.recs.len(),
        w1.survey.len(),
        w2.recs.len(),
        w2.survey.len(),
        gt1.len(),
        gt2.len(),
        r_verify * 100.0
    );
    // 기억 폴더 이름(질의 결과 키): 같은 세션 W1 · W2, 앞 세션(다음 날). 환경 변수로 바꿈(재사용 실행)
    // 실물 팔 규약용: 둘러보기 자세(관절 rad · 서보 틱)와 보기 중심
    let poses: Vec<Value> = [&w1, &w2]
        .iter()
        .flat_map(|w| {
            w.survey.iter().map(move |&i| {
                let r = &w.recs[i];
                let q5 = [r.state[0], r.state[1], r.state[2], r.state[3], r.state[4]];
                json!({"world": w.name, "frame": r.idx, "joints_rad": q5, "ticks": kin::rad_to_ticks(&q5), "view_centre_m": centroid(r.view.as_ref().unwrap())})
            })
        })
        .collect();
    std::fs::write(p.data.join("survey_poses.json"), serde_json::to_vec_pretty(&poses).unwrap()).unwrap();
    let qres = load_queries(&std::env::var("BENCH_QUERIES").map(|s| crate::home(&s)).unwrap_or_else(|_| p.data.join("queries.json")));
    let mem_key = |k: &str, d: &str| std::env::var(k).unwrap_or_else(|_| d.to_string());
    let (k_w1, k_w2, k_a) = (mem_key("BENCH_MEM_W1", "mW1"), mem_key("BENCH_MEM_W2", "mW2"), mem_key("BENCH_MEM_A", "mA"));
    let q_ms = median(qres.values().flat_map(|m| m.values().map(|q| q.ms)).collect());
    let mut trials: Vec<Trial> = vec![];

    // E1 지우개 44 에피소드: B = 기억 이어 감(A.json 0–21, B.json 22–43), C = 재시작에 지움(A.json 0–21, C.json 22–43)
    let ea = eval_before(&p.eval.join("A.json"));
    let eb = eval_before(&p.eval.join("B.json"));
    let ec = eval_before(&p.eval.join("C.json"));
    let mut before = HashMap::new();
    for (e, v) in &ea {
        before.insert(("B".to_string(), *e), v.clone());
        before.insert(("C".to_string(), *e), v.clone());
    }
    for (e, v) in &eb {
        before.insert(("B".to_string(), *e), v.clone());
    }
    for (e, v) in &ec {
        before.insert(("C".to_string(), *e), v.clone());
    }
    for f in ["A.json", "B.json"] {
        let v: Value = serde_json::from_slice(&std::fs::read(p.eval.join(f)).unwrap()).unwrap();
        for e in v["per_episode"].as_array().unwrap() {
            before.insert(("pre".to_string(), e["ep"].as_u64().unwrap() as usize), e["pre"].clone());
        }
    }
    for pt in [11usize, 33] {
        for (k, f) in [("B", format!("B{pt}.json")), ("C", format!("C{pt}.json"))] {
            if p.eval.join(&f).exists() {
                for (e, v) in eval_before(&p.eval.join(&f)) {
                    before.insert((format!("{k}@{pt}"), e), v);
                }
            }
        }
    }
    let ecx = EraserCtx { recs: &demo, w1: &w1, tm: &tm, recall, errs: errs.clone(), r_verify, q_ms, before, rank_fix: false, gate_now: false, fuse: false };
    let mut rng = Rng(42);
    // 흉내 부분(둘러보기 · 확인 보기에서의 검출 여부)의 우연을 줄이려고 에피소드마다 10 번 굴림
    let main = EraserRun { key_b: "B", key_c: "C", eps: None, family: None, extra_starts: 4 };
    let mut e1: Vec<Trial> = (0..10).flat_map(|d| eraser_trials(&ecx, d, &main)).collect();
    // 재시작(다음 날) 뒤 처음 4 과제: B 는 어제 기억을 읽고, C 는 빈 기억에서. 재시작 지점 22(+ 있으면 11 · 33)
    for (pt, kb, kc) in [(22usize, "B", "C"), (11, "B@11", "C@11"), (33, "B@33", "C@33")] {
        if !ecx.before.contains_key(&(kb.to_string(), pt)) || !ecx.before.contains_key(&(kc.to_string(), pt)) {
            continue;
        }
        let r = EraserRun { key_b: kb, key_c: kc, eps: Some(pt..pt + 4), family: Some("5 after restart (next day)"), extra_starts: 0 };
        e1.extend((0..10).flat_map(|d| eraser_trials(&ecx, d, &r)));
    }
    for t in e1.iter_mut() {
        t.family = format!("eraser: {}", t.family);
    }
    trials.extend(e1);

    // 7 찾기 → 집기 계획(지우개, 진짜 정답): 집게가 닫히기 직전, B = 기억의 잡기(여러 장 모은 모양), A = 그 순간 사진 한 장의 발자국.
    // 성공 = 고른 물체가 지우개 · 중심 1.5 cm 안 · 닫는 축 15° 안 · 벌림 폭(물체 폭) 27 ± 5 mm
    let pre_a: HashMap<usize, Value> = {
        let mut m = HashMap::new();
        for f in ["A.json", "B.json"] {
            let v: Value = serde_json::from_slice(&std::fs::read(p.eval.join(f)).unwrap()).unwrap();
            for e in v["per_episode"].as_array().unwrap() {
                m.insert(e["ep"].as_u64().unwrap() as usize, e.clone());
            }
        }
        m
    };
    for (e, ev) in &pre_a {
        let Some(pre) = ev.get("pre").filter(|x| !x.is_null()) else { continue };
        let short = [ev["short"][0].as_f64().unwrap_or(0.0), ev["short"][1].as_f64().unwrap_or(1.0)];
        let gt = [ev["gt"][0].as_f64().unwrap_or(0.0), ev["gt"][1].as_f64().unwrap_or(0.0)];
        let right = pre["en_id"].is_u64() && pre["en_id"] == pre["nearest_id"] && pre["nearest_cm"].as_f64().unwrap_or(99.0) <= 3.0;
        let (gc, ax, wd) = (pre["grasp_cm"].as_f64().unwrap_or(99.0), pre["axis_deg"].as_f64().unwrap_or(99.0), pre["grasp_width_mm"].as_f64().unwrap_or(0.0));
        let ok_b = right && gc <= 1.5 && ax <= 15.0 && (wd - 27.0).abs() <= 5.0;
        let cause_b = if ok_b {
            String::new()
        } else if !right {
            "ranking wrong (query picks another object)".to_string()
        } else if gc > 1.5 {
            "grasp centre > 1.5 cm (pose / shape)".to_string()
        } else if ax > 15.0 {
            "closing axis > 15° (shape)".to_string()
        } else {
            "width off by > 5 mm (shape)".to_string()
        };
        trials.push(Trial { family: "eraser: 7 find → grasp plan".into(), cond: "B PAM".into(), task: format!("ep{e:02} grasp"), ok: ok_b, err_cm: gc, time_s: q_ms / 1e3, views: 0, joint_rad: 0.0, cam_m: 0.0,
            note: format!("query picks eraser {right}, centre {gc:.1} cm, axis {ax:.0}°, width {wd:.0} mm"), cause: cause_b });
        // A: 단계 0·1 의 마지막 사진(닫기 직전)에서 가장 점수 높은 지우개 검출
        let last = demo.iter().filter(|r| r.ep == Some(*e) && r.phase >= 0 && r.phase <= 1).max_by_key(|r| r.idx);
        let det = last.and_then(|r| r.dets.iter().filter(|d| d.label == "white eraser" && d.score >= SCORE_THR).max_by(|a, b| a.score.total_cmp(&b.score)).cloned());
        let (ok_a, note, ec) = match det {
            Some(d) => {
                let c = d2(d.ctr, gt) * 100.0;
                let close = [-d.yaw.sin(), d.yaw.cos()];
                let ax = (close[0] * short[0] + close[1] * short[1]).abs().min(1.0).acos().to_degrees();
                let w = d.wid * 1000.0;
                (c <= 1.5 && ax <= 15.0 && (w - 27.0).abs() <= 5.0, format!("centre {c:.1} cm, axis {ax:.0}°, width {w:.0} mm"), c)
            }
            None => (false, "no eraser detection in the last frame".into(), f64::INFINITY),
        };
        trials.push(Trial { family: "eraser: 7 find → grasp plan".into(), cond: "A no memory".into(), task: format!("ep{e:02} grasp"), ok: ok_a, err_cm: ec, time_s: tm.percept_s, views: 1, joint_rad: 0.0, cam_m: 0.0, note, cause: String::new() });
    }

    // E2 쓸기 세계: 같은 세션 기억(mW1 · mW2)
    let empty = HashMap::new();
    for (world, gt, mem) in [(&w1, &gt1, k_w1.as_str()), (&w2, &gt2, k_w2.as_str())] {
        let Some(q) = qres.get(mem) else {
            eprintln!("{}: 같은 세션 기억 {mem} 없음, 건너뜀", world.name);
            continue;
        };
        let cx = SweepCtx { world, gt, tm: &tm, queries: q, family: String::new(), hide: false, cond_b: "B PAM".into(), all_gt: gt };
        trials.extend(sweep_trials(&cx, &mut rng, 6, None));
        // 3 가려짐(흉내): 기억에는 있고 지금은 어디서도 안 보임
        let mut one: Vec<GtObj> = vec![];
        for g in gt.iter() {
            if !one.iter().any(|x| x.label == g.label) {
                one.push(g.clone());
            }
        }
        let cx = SweepCtx { world, gt: &one, tm: &tm, queries: q, family: "3 occluded (emulated)".into(), hide: true, cond_b: "B PAM".into(), all_gt: gt };
        trials.extend(sweep_trials(&cx, &mut rng, 6, Some(false)));
    }
    // 다음 세션: W2 세계에서 앞 세션 기억(mA = 쓸기 1 + 데모 0–21). 물체마다 W1 에서 같은 이름 가장 가까운 자리와 견줘 가족을 나눔
    let qa = qres.get(&k_a).unwrap_or(&empty);
    let mut fam_of = vec![];
    for o in &gt2 {
        let d = gt1.iter().filter(|g| g.label == o.label).map(|g| d2(g.pos, o.pos)).fold(f64::INFINITY, f64::min);
        fam_of.push(if d <= 0.03 { "5 after restart (next day)" } else if d.is_finite() && d <= 0.25 { "4 moved since last seen" } else { "4b new since last session" });
    }
    for fam in ["5 after restart (next day)", "4 moved since last seen", "4b new since last session"] {
        let sub: Vec<GtObj> = gt2.iter().zip(&fam_of).filter(|(_, f)| **f == fam).map(|(g, _)| g.clone()).collect();
        if sub.is_empty() {
            continue;
        }
        // 정답 판정은 같은 이름 모든 물체(세계 전체)로: sub 만 과제로 고름
        for (cond, q) in [("B PAM", qa), ("C PAM, no persistence", &empty)] {
            let cx = SweepCtx { world: &w2, gt: &sub, tm: &tm, queries: q, family: fam.into(), hide: false, cond_b: cond.into(), all_gt: &gt2 };
            let mut r = Rng(7);
            let mut ts = sweep_trials(&cx, &mut r, 6, Some(false));
            if cond.starts_with('C') {
                ts.retain(|t| t.cond == cond);
            }
            trials.extend(ts);
        }
    }

    // 세션: W2 에서 질의 10 개를 잇달아(5 번 반복, 순서 · 시작 무작위)
    let mut sess = vec![];
    for rep in 0..5u64 {
        let mut r = Rng(100 + rep);
        let mut order: Vec<usize> = (0..gt2.len()).collect();
        for i in (1..order.len()).rev() {
            let j = (r.next() * (i + 1) as f64) as usize;
            order.swap(i, j.min(i));
        }
        order.truncate(10);
        let start = (r.next() * w2.recs.len() as f64) as usize;
        sess.extend(session_trials(&w2, &gt2, &tm, None, "A no memory", &order, start));
        sess.extend(session_trials(&w2, &gt2, &tm, Some(&empty), "C PAM, no persistence", &order, start));
        sess.extend(session_trials(&w2, &gt2, &tm, Some(qa), "B PAM", &order, start));
    }
    trials.extend(sess);

    // 속성 질의: W2 세계, B = mW2 기억 표
    let (at, at_detail) = match std::env::var("BENCH_ATTR_MEM").map(|s| crate::home(&s)).ok().or_else(|| Some(p.data.join("mW2")).filter(|d| d.exists())) {
        Some(d) => {
            let (w, g) = if std::env::var("BENCH_ATTR_WORLD").as_deref() == Ok("w1") { (&w1, &gt1) } else { (&w2, &gt2) };
            attribute_trials(w, g, &tm, &mem_objects(&d), 0)
        }
        None => (vec![], json!(null)),
    };
    trials.extend(at);

    // 묶기 · 쓰기
    let a = agg(&trials);
    let fams: Vec<String> = {
        let mut f: Vec<String> = a.keys().map(|k| k.0.clone()).collect();
        f.dedup();
        f
    };
    let mut md = String::new();
    md.push_str("| Task family | Condition | tasks | Success (95 % CI) | Median time (s) | Median views | Median joint travel (rad) | Median camera path (m) |\n|---|---|---|---|---|---|---|---|\n");
    // 속성 질의는 집합 F1 로 따로(attribute_detail) — 성공률 표에서 뺌
    for f in fams.iter().filter(|f| !f.starts_with("6 ")) {
        for c in CONDS {
            if let Some(v) = a.get(&(f.clone(), c.to_string())) {
                md.push_str(&format!(
                    "| {f} | {c} | {} | {} | {:.2} | {} | {:.2} | {:.2} |\n",
                    v["n_tasks"],
                    {
                        let (s, n) = (v["success"].as_f64().unwrap_or(f64::NAN), v["n_tasks"].as_f64().unwrap_or(1.0));
                        let (lo, hi) = wilson(s, n);
                        format!("{:.0} % ({:.0}–{:.0})", s * 100.0, lo * 100.0, hi * 100.0)
                    },
                    v["time_s_median"].as_f64().unwrap_or(f64::NAN),
                    v["views_median"].as_f64().map(|x| format!("{x:.0}")).unwrap_or_default(),
                    v["joint_rad_median"].as_f64().unwrap_or(f64::NAN),
                    v["cam_m_median"].as_f64().unwrap_or(f64::NAN)
                ));
            }
        }
    }
    // 실패 원인(B PAM, 답만 포함): 지우개 · 책상 따로, 몫
    let mut cause_md = String::from("| Group | Condition | Failures | Cause | Share |\n|---|---|---|---|---|\n");
    let mut cause_json = vec![];
    for (grp, pick) in [("eraser (real GT)", true), ("desk (consensus GT)", false)] {
        for cond in ["B PAM", "B PAM (answer only)"] {
            let fails: Vec<&Trial> = trials.iter().filter(|t| t.cond == cond && !t.ok && t.family.starts_with("eraser: ") == pick && !t.family.contains("attribute") && !t.family.contains("grasp") && !t.family.starts_with("session")).collect();
            let mut c: BTreeMap<String, usize> = BTreeMap::new();
            for t in &fails {
                *c.entry(if t.cause.is_empty() { "other".into() } else { t.cause.clone() }).or_default() += 1;
            }
            let mut v: Vec<(String, usize)> = c.into_iter().collect();
            v.sort_by(|a, b| b.1.cmp(&a.1));
            for (k, n) in &v {
                cause_md += &format!("| {grp} | {cond} | {} | {k} | {:.0} % |\n", fails.len(), *n as f64 / fails.len().max(1) as f64 * 100.0);
                cause_json.push(json!({"group": grp, "cond": cond, "failures": fails.len(), "cause": k, "n": n}));
            }
        }
    }
    // 반사실(지우개 시야 밖): 검출 재현율 0.42 → 0.8, 질의 순위 고침, 둘 다
    let mut whatif_md = String::from("| What if | A no memory | B PAM | B PAM (answer only) |\n|---|---|---|---|\n");
    for (name, rc, fix, gate, fuse) in [
        ("as measured", recall, false, false, false),
        ("current-frame detection checked against memory", recall, false, true, false),
        ("confirmed view fused into memory (answer = fused position)", recall, false, false, true),
        ("query ranking fixed", recall, true, false, false),
        ("detector recall 0.42 → 0.80", 0.80, false, false, false),
        ("all four", 0.80, true, true, true),
    ] {
        let cx2 = EraserCtx { recs: &demo, w1: &w1, tm: &tm, recall: rc, errs: errs.clone(), r_verify, q_ms, before: ecx.before.clone(), rank_fix: fix, gate_now: gate, fuse };
        let ts: Vec<Trial> = (0..10).flat_map(|d| eraser_trials(&cx2, d, &main)).filter(|t| t.family.starts_with("2 out of view")).collect();
        let rate = |c: &str| {
            let v: Vec<&Trial> = ts.iter().filter(|t| t.cond == c).collect();
            let ok = v.iter().filter(|t| t.ok).count();
            format!("{:.0} % ({:.1} s)", ok as f64 / v.len().max(1) as f64 * 100.0, median(v.iter().map(|t| t.time_s).collect()))
        };
        whatif_md += &format!("| {name} | {} | {} | {} |\n", rate("A no memory"), rate("B PAM"), rate("B PAM (answer only)"));
    }
    // 전/후 비교(BENCH_COMPARE="이름=평가.json,이름=평가.json", 지우개 0–21): 같은 굴림으로 B · 답만 · B + 지금 사진 기억 대조
    let mut cmp_md = String::new();
    if let Ok(spec) = std::env::var("BENCH_COMPARE") {
        cmp_md += "| Memory / code | eps | B PAM | B PAM (answer only) | B PAM + current frame checked against memory |\n|---|---|---|---|---|\n";
        for item in spec.split(',') {
            let (name, f) = item.split_once('=').unwrap();
            let ev = eval_before(&crate::home(f));
            let mut b2 = HashMap::new();
            for (e, v) in &ev {
                b2.insert(("B".to_string(), *e), v.clone());
                b2.insert(("C".to_string(), *e), v.clone());
            }
            let n = ev.len();
            let run_ = EraserRun { key_b: "B", key_c: "C", eps: Some(0..n), family: None, extra_starts: 4 };
            let mut cells = vec![];
            for gate in [false, true] {
                let cx2 = EraserCtx { recs: &demo, w1: &w1, tm: &tm, recall, errs: errs.clone(), r_verify, q_ms, before: b2.clone(), rank_fix: false, gate_now: gate, fuse: false };
                let ts: Vec<Trial> = (0..10).flat_map(|d| eraser_trials(&cx2, d, &run_)).filter(|t| t.family.starts_with("2 out of view")).collect();
                for c in ["B PAM", "B PAM (answer only)"] {
                    let v: Vec<&Trial> = ts.iter().filter(|t| t.cond == c).collect();
                    cells.push(format!("{:.0} % ({:.1} s)", v.iter().filter(|t| t.ok).count() as f64 / v.len().max(1) as f64 * 100.0, median(v.iter().map(|t| t.time_s).collect())));
                }
            }
            cmp_md += &format!("| {name} | 0–{} | {} | {} | {} |\n", n - 1, cells[0], cells[1], cells[2]);
        }
    }
    // 질의 1 위가 2 cm 밖인 에피소드(집게 닫기 직전 pre 스냅)의 원인: 1 일차(A.json) · 다음 날(B.json)
    let mut day_md = String::from("| Day | Episodes | Top-1 within 2 cm | Right object, 2–3 cm off | Other object ranked first | Not observed at the new place (moved, ≤ 1 observation) | Other |\n|---|---|---|---|---|---|---|\n");
    for (day, f) in [("1 (session 1)", "A.json"), ("2 (restart, +1 day)", "B.json")] {
        let Ok(b) = std::fs::read(p.eval.join(f)) else { continue };
        let v: Value = serde_json::from_slice(&b).unwrap();
        let eps = v["per_episode"].as_array().cloned().unwrap_or_default();
        let (mut ok, mut loc, mut rank, mut unseen, mut other) = (0, 0, 0, 0, 0);
        for e in &eps {
            let pre = &e["pre"];
            let en = pre["en_cm"].as_f64().unwrap_or(99.0);
            if en <= 2.0 {
                ok += 1;
            } else if e["obs_n"].as_u64().unwrap_or(0) <= 1 {
                unseen += 1;
            } else if pre["en_id"] != pre["nearest_id"] && pre["nearest_cm"].as_f64().unwrap_or(99.0) <= 2.0 {
                rank += 1;
            } else if en <= 3.0 {
                loc += 1;
            } else {
                other += 1;
            }
        }
        day_md += &format!("| {day} | {} | {ok} | {loc} | {rank} | {unseen} | {other} |\n", eps.len());
    }
    md += &format!("\n{cause_md}\n{whatif_md}\n{cmp_md}\n{day_md}");
    let meta = json!({
        "failure_causes": cause_json,
        "time_model": tm, "eraser_detector_recall": recall, "eraser_in_view_frames": n_in_view, "verify_radius_m": r_verify,
        "query_ms_median": q_ms,
        "worlds": [{"name": w1.name, "views": w1.recs.len(), "survey": w1.survey.len(), "cells_cm2": w1.cover_cells, "gt_objects": gt1},
                   {"name": w2.name, "views": w2.recs.len(), "survey": w2.survey.len(), "cells_cm2": w2.cover_cells, "gt_objects": gt2}],
        "attribute_detail": at_detail,
    });
    let res = json!({"meta": meta, "summary": a.iter().map(|(k, v)| json!({"family": k.0, "cond": k.1, "stats": v})).collect::<Vec<_>>(), "trials": trials});
    // BENCH_TAG=<이름>: 전/후 비교용으로 results_<이름>.{json,md} 도 남김(굴림 · 시드는 고정이라 같은 과제끼리 견줌)
    std::fs::write(p.data.join("results.json"), serde_json::to_vec_pretty(&res).unwrap()).unwrap();
    std::fs::write(p.data.join("results.md"), &md).unwrap();
    if let Ok(tag) = std::env::var("BENCH_TAG") {
        std::fs::write(p.data.join(format!("results_{tag}.json")), serde_json::to_vec_pretty(&res).unwrap()).unwrap();
        std::fs::write(p.data.join(format!("results_{tag}.md")), &md).unwrap();
    }
    println!("{md}");
    println!("{}", serde_json::to_string_pretty(&res["meta"]["attribute_detail"]).unwrap());

    // 그림: 지우개(진짜 정답) · 책상 전체(가짜 정답) 따로
    crate::plot::init_font();
    let plot_conds = ["A no memory", "B PAM", "C PAM, no persistence", "B PAM (answer only)"];
    std::fs::create_dir_all(&p.out_png).unwrap();
    for (tag, pick) in [("eraser", true), ("desk", false)] {
        let fams_p: Vec<String> = fams
            .iter()
            .filter(|f| f.starts_with("eraser: ") == pick && !f.starts_with("6 ") && plot_conds.iter().filter(|c| a.contains_key(&((*f).clone(), c.to_string()))).count() >= 2)
            .cloned()
            .collect();
        let short: Vec<String> = fams_p.iter().map(|f| f.trim_start_matches("eraser: ").to_string()).collect();
        let ser = |key: &str, scale: f64| -> Vec<(String, Vec<f64>)> {
            plot_conds
                .iter()
                .map(|c| (c.to_string(), fams_p.iter().map(|f| a.get(&(f.clone(), c.to_string())).and_then(|v| v[key].as_f64()).map(|x| x * scale).unwrap_or(f64::NAN)).collect()))
                .collect()
        };
        let what = if pick { "eraser, 44 real episodes, measured ground truth" } else { "whole desk, 2 real sweeps, detector-consensus ground truth" };
        crate::plot::grouped_bars(&p.out_png.join(format!("bench_{tag}_success.png")), &format!("Task success, correct object within 2 cm ({what})"), "success %", &short, &ser("success", 100.0), false, Some(115.0));
        crate::plot::grouped_bars(&p.out_png.join(format!("bench_{tag}_time.png")), &format!("Median time to a verified answer, s, log scale ({what})"), "seconds", &short, &ser("time_s_median", 1.0), true, None);
        crate::plot::grouped_bars(&p.out_png.join(format!("bench_{tag}_views.png")), &format!("Mean camera views per task ({what})"), "views", &short, &ser("views_mean", 1.0), false, None);
    }
}

/// 성공률 95 % Wilson 구간
pub fn wilson(p: f64, n: f64) -> (f64, f64) {
    let z = 1.96f64;
    let d = 1.0 + z * z / n;
    let c = (p + z * z / (2.0 * n)) / d;
    let h = z * ((p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt()) / d;
    ((c - h).max(0.0), (c + h).min(1.0))
}
