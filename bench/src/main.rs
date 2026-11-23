//! pam-bench: PAM 이 있을 때와 없을 때를 같은 기록 · 같은 인식으로 견주는 벤치(README.md 의 규약).
//!   pam-bench percept <out.jsonl> [--every N] <기록 폴더...>   (GPU, SAM 3 한 장 인식 캐시)
//!   pam-bench run <설정 폴더>                                    (CPU, 조건 A/B/C × 과제군, 결과 JSON · 표 · 그림)
//!   pam-bench llm <설정 폴더> [--models ...] [--budget USD]        (Claude 도구 고리, 비용 측정)

mod data;
mod llm;
mod percept;
mod plot;
mod query;
mod real;
mod run;
mod sim;

use std::path::{Path, PathBuf};

pub const MJCF: &str = "~/skillarm/models/so101/so101_task_robot.xml";

pub fn home(p: &str) -> PathBuf {
    PathBuf::from(p.replacen('~', &std::env::var("HOME").unwrap_or_default(), 1))
}

pub fn load_robot() -> kin::Robot {
    let mut r = kin::load(&home(MJCF)).unwrap_or_else(|e| panic!("{e}"));
    r.attach_mesh_mm("gripper", "../accessories/c270_wrist_mount").unwrap_or_else(|e| panic!("{e}"));
    r
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().cloned().unwrap_or_default();
    match cmd.as_str() {
        #[cfg(feature = "gpu")]
        "percept" => {
            let out = home(&args[1]);
            let mut every = 3;
            let mut specs = vec![];
            let mut i = 2;
            while i < args.len() {
                if args[i] == "--every" {
                    every = args[i + 1].parse().unwrap();
                    i += 2;
                } else {
                    specs.push(home(&args[i]));
                    i += 1;
                }
            }
            percept::run(&out, &specs, every);
        }
        #[cfg(feature = "gpu")]
        "query" => {
            // pam-bench query <out.json> <질의 파일(줄마다)> <기억 폴더...>
            let out = home(&args[1]);
            let qs: Vec<String> = std::fs::read_to_string(home(&args[2])).unwrap().lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).map(String::from).collect();
            let mems: Vec<PathBuf> = args[3..].iter().map(|a| home(a)).collect();
            query::run(&out, &mems, &qs, std::env::var("BENCH_T").ok().and_then(|v| v.parse().ok()));
        }
        #[cfg(feature = "gpu")]
        "embed" => {
            let mems: Vec<PathBuf> = args[2..].iter().map(|a| home(a)).collect();
            query::embed(&home(&args[1]), &mems);
        }
        #[cfg(feature = "gpu")]
        "llm" => llm_cmd(&args[1..]),
        "real" => real::run(&home("~/pam/data/real_trials"), &home(args.get(1).map(|s| s.as_str()).unwrap_or("~/pam/docs/results/real_failure_review.md"))),
        "llm-report" => llm::report(&home("~/pam/data/bench"), &home("~/pam/docs/results")),
        "run" => {
            let data = home(args.get(1).map(|s| s.as_str()).unwrap_or("~/pam/data/bench"));
            let eval = std::env::var("BENCH_EVAL_DIR").map(|s| home(&s)).unwrap_or_else(|_| data.clone());
            run::run(&run::Paths { data, eval, out_png: home("~/pam/docs/results") });
        }
        _ => {
            let _ = Path::new("");
            eprintln!("usage: pam-bench percept|run|llm ...");
        }
    }
}

/// pam-bench llm [--models m:effort,...] [--budget USD] [--dry]
#[cfg(feature = "gpu")]
fn llm_cmd(args: &[String]) {
    use data::*;
    use std::sync::Arc;
    let mut models = vec![("claude-haiku-5-5".to_string(), "low".to_string()), ("claude-sonnet-5-5".to_string(), "medium".to_string())];
    let mut budget = 2.5;
    let mut dry = false;
    let mut only: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--models" => {
                models = args[i + 1].split(',').map(|m| { let (a, b) = m.split_once(':').unwrap(); (a.to_string(), b.to_string()) }).collect();
                i += 1;
            }
            "--budget" => {
                budget = args[i + 1].parse().unwrap();
                i += 1;
            }
            "--only" => {
                only = Some(args[i + 1].clone());
                i += 1;
            }
            "--dry" => dry = true,
            _ => {}
        }
        i += 1;
    }
    let data_dir = home("~/pam/data/bench");
    let cache = load_cache(&data_dir.join("percept.jsonl"));
    let w1 = World::new("sweep_1123", cache.iter().filter(|r| r.src == "sweep_1123").cloned().collect());
    let w2 = World::new("sweep_1123b", cache.iter().filter(|r| r.src == "sweep_1123b").cloned().collect());
    let gt1 = pseudo_gt(&w1);
    let gt2 = pseudo_gt(&w2);
    // 과제 세계 · 기억: BENCH_LLM_WORLD=w1(기본, 같은 세션 기억 BENCH_LLM_MEM) | w2(기억 mW2), 다음 날 과제는 W2 + BENCH_LLM_MEM_PREV
    let use_w1 = std::env::var("BENCH_LLM_WORLD").map(|v| v != "w2").unwrap_or(true);
    let mem_same = std::env::var("BENCH_LLM_MEM").unwrap_or_else(|_| if use_w1 { "~/pam/data/sam3_A".into() } else { "~/pam/data/bench/mW2".into() });
    let mem_prev = std::env::var("BENCH_LLM_MEM_PREV").unwrap_or_else(|_| "~/pam/data/sam3_A".into());
    let (w, gtw, gto) = if use_w1 { (&w1, &gt1, &gt2) } else { (&w2, &gt2, &gt1) };
    let _ = gto;
    // 과제: 세계의 이름마다(가장 잘 보인 물체 순 5 개) "그 이름의 물체 아무거나" 찾기, 시작은 그 이름 물체가 하나도 안 보이는 자세
    let mut labels: Vec<(&str, usize)> = vec![];
    for g in gtw.iter() {
        match labels.iter_mut().find(|l| l.0 == g.label) {
            Some(l) => l.1 = l.1.max(g.support),
            None => labels.push((g.label.as_str(), g.support)),
        }
    }
    labels.sort_by(|a, b| b.1.cmp(&a.1));
    let ko = |l: &str| match l {
        "tape" => "테이프", "magnifier" => "돋보기", "pen" => "펜", "plastic bag" => "비닐봉지", "stapler" => "스테이플러",
        "box" => "상자", "phone" => "휴대폰", "white eraser" => "지우개", "white block" => "흰 블록", _ => l,
    }.to_string();
    let en = |l: &str| if l == "white eraser" { "eraser".to_string() } else { l.to_string() };
    let mut rng = Rng(5);
    let mut tasks = vec![];
    for (k, (label, _)) in labels.iter().take(6).enumerate() {
        let gts: Vec<[f64; 2]> = gtw.iter().filter(|g| g.label == *label).map(|g| g.pos).collect();
        let notvis: Vec<usize> = (0..w.recs.len()).filter(|&i| gts.iter().all(|p| !inside(w.recs[i].view.as_ref().unwrap(), *p, 0.0))).collect();
        if notvis.is_empty() {
            continue;
        }
        let start = rng.pick(&notvis);
        let best = gtw.iter().filter(|g| g.label == *label).max_by_key(|g| g.support).unwrap();
        tasks.push(llm::Task { id: format!("find {label}"), family: "2 out of view".into(),
            prompt: if k % 2 == 0 { format!("{} 어디 있어? 위치를 cm 로 알려 줘.", ko(label)) } else { format!("Where is the {}? Give its position in cm.", en(label)) },
            followup: None, start, gt: gts.clone(), mem: mem_same.clone() });
        if k == 0 {
            tasks.push(llm::Task { id: format!("follow-up graspable {label}"), family: "8 pronoun follow-up".into(),
                prompt: format!("{} 찾아 줘.", ko(label)),
                followup: Some(("그거 이 집게(최대 45 mm 벌림)로 집을 수 있어? 짧은 변이 40 mm 보다 작으면 집을 수 있어.".into(), best.wid < 0.040)),
                start, gt: vec![best.pos], mem: mem_same.clone() });
        }
        let static_since = !use_w1 && gts.iter().any(|p| gt1.iter().any(|g| g.label == *label && d2(g.pos, *p) <= 0.03));
        if static_since && tasks.iter().all(|t| t.family != "5 after restart (next day)") {
            tasks.push(llm::Task { id: format!("next-day {label}"), family: "5 after restart (next day)".into(),
                prompt: format!("어제 본 {} 지금 어디 있어? cm 로.", ko(label)), followup: None, start, gt: gts.clone(), mem: mem_prev.clone() });
        }
    }
    if let Ok(f) = std::env::var("BENCH_LLM_FAMILY") {
        for t in tasks.iter_mut().filter(|t| t.family == "2 out of view") {
            t.family = f.clone();
        }
    }
    for t in &tasks {
        eprintln!("task {} [{}] start {} gt ({:.1},{:.1}) mem {}", t.id, t.family, t.start, t.gt[0][0] * 100.0, t.gt[0][1] * 100.0, t.mem);
    }
    if dry {
        return;
    }
    let vocab = vision::text::Vocab::read(&home("~/pam/vocab/desk.voc")).expect("vocab");
    let qv: Vec<(String, Arc<Vec<f32>>)> = vocab.names.iter().cloned().zip(vocab.vecs.iter().cloned()).collect();
    let env = llm::Env { world: w, robot: load_robot(), emb: query::EmbCache::load(&data_dir.join("emb_cache.json")), al: query::Aliases::load(), qv };
    let key = llm::key();
    assert!(!key.is_empty(), "no API key in ~/pam/.env");
    let out = data_dir.join("llm.jsonl");
    // 이미 쓴 비용을 이어서 셈
    let mut spent: f64 = std::fs::read_to_string(&out).unwrap_or_default().lines().filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok()).map(|v| v["cost"].as_f64().unwrap_or(0.0)).sum();
    for (m, eff) in &models {
        for t in &tasks {
            if only.as_ref().is_some_and(|o| !t.id.contains(o.as_str())) {
                continue;
            }
            for (cond, pam) in [("B PAM", true), ("A no memory", false)] {
                if spent > budget {
                    eprintln!("budget reached (${spent:.3})");
                    return;
                }
                let o = llm::run_task(&env, t, m, eff, pam, &key);
                spent += o.cost;
                eprintln!("{m} {cond} {}: ok {} calls {} images {} tok {}/{} ${:.4} {:.1}s {:?} (total ${spent:.3})", t.id, o.ok, o.calls, o.images, o.in_tok, o.out_tok, o.cost, o.secs, o.err);
                llm::write_row(&out, t, m, cond, &o);
            }
        }
    }
}
