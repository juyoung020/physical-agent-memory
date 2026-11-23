//! 조건 A(기억 없음) · B(PAM) · C(PAM, 재시작 때 기억 지움)를 과제군마다 같은 규칙으로 돌린다(CPU, 캐시만 읽음).
//!
//! 공통 규칙
//! - 모든 조건은 먼저 지금 사진을 본다(보기 1 장). 거기서 찾으면 끝.
//! - A: 둘러보기 자세(책상을 95 % 덮는 최소 탐욕 집합)를 관절 거리 가까운 차례로 돌며 한 장 인식. 처음 찾은 곳이 답.
//! - B: 기억 질의 → 후보를 1 위부터(최대 3 개) 확인 보기로 가서 인식으로 확인. 다 틀리면 A 처럼 둘러봄.
//!   다 둘러봐도 못 찾으면 기억 1 위를 "가려졌을 수 있음"으로 답함. "답만" 은 질의 1 위를 그대로(보기 0).
//! - C: B 와 같지만 기억은 이번 세션에 본 것만.
//! - 성공 = 이름이 맞는 물체의 자리 2 cm 안. 시간 = 이동(가장 많이 도는 관절 / 순항 속도 + 멈춤) + 보기마다 인식 + 질의.

use crate::data::*;
use serde_json::{Value, json};
use std::collections::HashMap;

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct Trial {
    pub family: String,
    pub cond: String,
    pub task: String,
    pub ok: bool,
    pub err_cm: f64,
    pub time_s: f64,
    pub views: usize,
    pub joint_rad: f64,
    pub cam_m: f64,
    pub note: String,
    /// 실패 원인(실패한 B · C 과제만): 검출 놓침 · 이름 불일치 · 순위 틀림 · 기억 낡음 · 위치 오차 · 닮은 물체 · 가림 · 기억 없음
    pub cause: String,
}

/// 탐색 진행 상태(이동 · 보기 수 누적)
pub struct Walk<'a> {
    pub tm: &'a TimeModel,
    pub q: [f64; 6],
    pub cam: [f64; 3],
    pub time: f64,
    pub views: usize,
    pub joint: f64,
    pub cam_m: f64,
}
impl<'a> Walk<'a> {
    pub fn new(tm: &'a TimeModel, r: &Rec) -> Walk<'a> {
        // 지금 사진 한 장 인식
        Walk { tm, q: r.state, cam: r.cam_p, time: tm.percept_s, views: 1, joint: 0.0, cam_m: 0.0 }
    }
    pub fn go(&mut self, r: &Rec) {
        self.time += self.tm.move_s(&self.q, &r.state) + self.tm.percept_s;
        self.joint += jdist(&self.q, &r.state).1;
        self.cam_m += ((self.cam[0] - r.cam_p[0]).powi(2) + (self.cam[1] - r.cam_p[1]).powi(2) + (self.cam[2] - r.cam_p[2]).powi(2)).sqrt();
        self.q = r.state;
        self.cam = r.cam_p;
        self.views += 1;
    }
    pub fn trial(&self, family: &str, cond: &str, task: &str, ans: Option<[f64; 2]>, gt: &[[f64; 2]], note: &str) -> Trial {
        let err = ans.map(|a| gt.iter().map(|g| d2(a, *g)).fold(f64::INFINITY, f64::min)).unwrap_or(f64::INFINITY);
        Trial {
            family: family.into(),
            cond: cond.into(),
            task: task.into(),
            ok: err <= SUCCESS_M,
            err_cm: err * 100.0,
            time_s: self.time,
            views: self.views,
            joint_rad: self.joint,
            cam_m: self.cam_m,
            note: note.into(),
            cause: String::new(),
        }
    }
}

/// 둘러보기: 남은 둘러보기 자세를 관절 거리 가까운 차례로. found(rec) 가 Some 이면 멈춤
pub fn survey(w: &mut Walk, world: &World, skip: &[usize], found: &mut dyn FnMut(&Rec) -> Option<[f64; 2]>) -> Option<[f64; 2]> {
    let mut left: Vec<usize> = world.survey.iter().copied().filter(|i| !skip.contains(i)).collect();
    while !left.is_empty() {
        let (k, _) = left.iter().enumerate().map(|(k, &i)| (k, jdist(&w.q, &world.recs[i].state).0)).min_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
        let i = left.remove(k);
        w.go(&world.recs[i]);
        if let Some(p) = found(&world.recs[i]) {
            return Some(p);
        }
    }
    None
}

/// 자리 p 를 보는 확인 자세: p 가 2 cm 넘게 안쪽에 들어오는 사진 중 보기 중심이 p 에 가장 가까운 것
pub fn verify_view(world: &World, p: [f64; 2]) -> Option<usize> {
    world
        .recs
        .iter()
        .enumerate()
        .filter(|(_, r)| inside(r.view.as_ref().unwrap(), p, 0.02))
        .min_by(|a, b| d2(centroid(a.1.view.as_ref().unwrap()), p).total_cmp(&d2(centroid(b.1.view.as_ref().unwrap()), p)))
        .map(|x| x.0)
}

/// 사진 한 장에서 이름 label 의 가장 점수 높은 검출(숨긴 물체는 뺌)
pub fn detect(r: &Rec, label: &str, hidden: &[[f64; 2]]) -> Option<[f64; 2]> {
    r.dets
        .iter()
        .filter(|d| d.label == label && d.score >= SCORE_THR && hidden.iter().all(|h| d2(*h, d.ctr) > 0.03))
        .max_by(|a, b| a.score.total_cmp(&b.score))
        .map(|d| d.ctr)
}

// ------------------------------------------------------------------ E1: 지우개 44 에피소드(진짜 정답)

pub struct EraserCtx<'a> {
    pub recs: &'a [Rec],
    pub w1: &'a World,
    pub tm: &'a TimeModel,
    pub recall: f64,
    pub errs: Vec<[f64; 2]>,
    pub r_verify: f64,
    pub q_ms: f64,
    /// 에피소드 → (조건 → eval before 스냅)
    pub before: HashMap<(String, usize), Value>,
    /// 반사실: 순위를 고쳤다면(기억에 지우개가 3 cm 안에 있으면 그것이 1 위)
    pub rank_fix: bool,
    /// 반사실: 지금 사진 검출을 기억과 맞춰 봄(기억 1 위에서 5 cm 넘게 떨어진 같은 이름 검출은 받지 않고 기억부터 확인)
    pub gate_now: bool,
    /// 반사실: 확인한 뒤 한 장 검출 대신 그 관측을 합친 기억 자리로 답함(eval 의 pre 스냅 오차)
    pub fuse: bool,
}

/// 데모 사진에서 잰 한 장 인식: 지우개가 보기 안(2 cm 안쪽)일 때 2 cm 안 검출 비율, 그때 오차 벡터
pub fn eraser_detector_stats(recs: &[Rec]) -> (f64, Vec<[f64; 2]>, usize) {
    let (mut n, mut hit) = (0, 0);
    let mut errs = vec![];
    for r in recs.iter().filter(|r| r.ep.is_some() && r.looking && r.phase <= 1 && r.phase >= 0) {
        let (Some(gt), Some(v)) = (r.gt, r.view.as_ref()) else { continue };
        if !inside(v, gt, 0.02) {
            continue;
        }
        n += 1;
        if let Some(p) = detect(r, "white eraser", &[]) {
            if d2(p, gt) <= 0.03 {
                hit += 1;
                errs.push([p[0] - gt[0], p[1] - gt[1]]);
            }
        }
    }
    (hit as f64 / n.max(1) as f64, errs, n)
}

/// 둘러보기에서 지우개 찾기(흉내): 진짜 지우개가 보기 안(1.5 cm 안쪽)이고 검출되면(재현율, 오차는 데모에서 잰 한 장 오차 표본),
/// 아니면 그 쓸기 사진의 같은 이름 닮은 물체(정답 5 cm 밖)에 속음
fn eraser_found(r: &Rec, gt: [f64; 2], errs: &[[f64; 2]], recall: f64, rng: &mut Rng) -> Option<[f64; 2]> {
    if inside(r.view.as_ref().unwrap(), gt, 0.015) && rng.next() < recall {
        let ev = rng.pick(errs);
        return Some([gt[0] + ev[0], gt[1] + ev[1]]);
    }
    r.dets.iter().filter(|d| d.label == "white eraser" && d.score >= SCORE_THR && d2(d.ctr, gt) > 0.05).max_by(|a, b| a.score.total_cmp(&b.score)).map(|d| d.ctr)
}

/// 재시작 실험 하나: 기억 키(B · C)와 고를 에피소드, 가족 이름을 강제
pub struct EraserRun<'a> {
    pub key_b: &'a str,
    pub key_c: &'a str,
    pub eps: Option<std::ops::Range<usize>>,
    pub family: Option<&'a str>,
    /// 에피소드마다 더할 시작 자세 수(쓸기 사진 중 지우개가 안 보이는 것)
    pub extra_starts: usize,
}

pub fn eraser_trials(cx: &EraserCtx, draw: u64, run: &EraserRun) -> Vec<Trial> {
    let mut out = vec![];
    let mut eps: Vec<usize> = cx.recs.iter().filter_map(|r| r.ep).collect();
    eps.sort();
    eps.dedup();
    let mut prev_gt: Option<[f64; 2]> = None;
    for &e in &eps {
        let first = cx.recs.iter().filter(|r| r.ep == Some(e)).min_by_key(|r| r.idx).unwrap();
        let gt = first.gt.unwrap();
        let moved = prev_gt.is_some_and(|p| d2(p, gt) > 0.03);
        let prev_gt_of = prev_gt;
        prev_gt = Some(gt);
        if run.eps.as_ref().is_some_and(|r| !r.contains(&e)) {
            continue;
        }
        let in_view = first.looking && first.view.as_ref().is_some_and(|v| inside(v, gt, 0.0));
        let mut fams = vec![if in_view { "1 visible now" } else { "2 out of view" }.to_string()];
        if moved {
            fams.push("4 moved since last seen".into());
        }
        if let Some(f) = run.family {
            fams = vec![f.to_string()];
        }
        // 시작: 기록된 첫 사진(실제 검출) + 쓸기 사진 중 지우개가 보기 밖인 자세(검출은 흉내: 닮은 물체에만 속을 수 있음)
        let mut starts: Vec<(&Rec, Option<[f64; 2]>, Vec<String>, String)> = vec![(first, detect(first, "white eraser", &[]), fams, format!("ep{e:02} eraser"))];
        let mut rs = Rng(77 + e as u64);
        let outside: Vec<&Rec> = cx.w1.recs.iter().filter(|r| !inside(r.view.as_ref().unwrap(), gt, 0.0)).collect();
        for k in 0..run.extra_starts {
            let r = rs.pick(&outside);
            let mut rr = Rng(9 + e as u64 * 31 + k as u64 + 100_000 * draw);
            let now = eraser_found(r, gt, &cx.errs, cx.recall, &mut rr);
            starts.push((r, now, vec!["2 out of view (sweep start poses)".into()], format!("ep{e:02} eraser start{k}")));
        }
        for (si, (first, now, fams, task)) in starts.into_iter().enumerate() {
        // 한 번 굴림(지우개 검출 확률 · 한 장 오차 표본)을 조건끼리 같게: 시드를 에피소드 · 시작으로
        let seed = 1000 + e as u64 + 100_000 * draw + 1_000_000 * si as u64;
        for cond in ["A no memory", "B PAM", "C PAM, no persistence", "B PAM (answer only)"] {
            let mut r2 = Rng(seed);
            let mut w = Walk::new(cx.tm, first);
            let mut note = String::new();
            let mut cause = String::new();
            let moved_cm = prev_gt_of.map(|p| d2(p, gt) * 100.0).unwrap_or(0.0);
            // 기억 1 위 거리(순위를 고친 반사실이면 기억 속 가장 가까운 물체)
            let top1 = |b: &Value| -> Option<f64> {
                if !b["en_id"].is_u64() {
                    return None;
                }
                let en = b["en_cm"].as_f64()?;
                let near = b["nearest_cm"].as_f64().unwrap_or(99.0);
                Some(if cx.rank_fix && near <= 3.0 { near.min(en) } else { en })
            };
            let classify = |b: Option<&Value>, cm: f64| -> String {
                let near = b.and_then(|b| b["nearest_cm"].as_f64()).unwrap_or(99.0);
                if near <= 2.0 && cm > 2.0 && b.is_some_and(|b| b["en_id"] != b["nearest_id"]) {
                    "ranking wrong (memory had it, top-1 is another object)".into()
                } else if moved_cm > 2.0 && cm > 2.0 {
                    "memory stale (eraser moved since last seen)".into()
                } else {
                    "location error > 2 cm (pose / footprint)".into()
                }
            };
            let ans = if cond.ends_with("(answer only)") {
                // 기억 1 위를 그대로(보기 0: 지금 사진도 보지 않음)
                w.views = 0;
                w.time = cx.q_ms / 1e3;
                let b = cx.before.get(&(run.key_b.to_string(), e));
                match b.and_then(top1) {
                    // 방향은 모름: 거리만 맞추면 되므로 정답에서 그만큼 떨어진 점으로 둠
                    Some(cm) => {
                        cause = classify(b, cm);
                        Some([gt[0] + cm / 100.0, gt[1]])
                    }
                    None => {
                        cause = "memory empty".into();
                        None
                    }
                }
            } else if let Some(p) = now.filter(|p| {
                // 기억과 맞춰 보기: 기억 1 위가 있고 그 근처(5 cm)가 아니면 이 검출은 닮은 물체로 봄
                !(cx.gate_now && !cond.starts_with('A') && {
                    let key = if cond.starts_with('B') { run.key_b } else { run.key_c };
                    cx.before.get(&(key.to_string(), e)).and_then(top1).is_some_and(|cm| d2(*p, gt) * 100.0 > cm + 5.0)
                })
            }) {
                note = "seen in current frame".into();
                cause = if d2(p, gt) > 0.05 { "look-alike accepted (current frame)".into() } else { "location error > 2 cm (pose / footprint)".into() };
                Some(p)
            } else if cond.starts_with('A') {
                let mut r3 = Rng(seed ^ 7);
                survey(&mut w, cx.w1, &[], &mut |r| eraser_found(r, gt, &cx.errs, cx.recall, &mut r3))
            } else {
                let key = if cond.starts_with('B') { run.key_b } else { run.key_c };
                w.time += cx.q_ms / 1e3;
                let b = cx.before.get(&(key.to_string(), e));
                let cand = b.and_then(top1);
                let mut r3 = Rng(seed ^ 7);
                let mut f = |r: &Rec| eraser_found(r, gt, &cx.errs, cx.recall, &mut r3);
                match cand {
                    Some(cm) => {
                        // 확인 보기: 후보 자리를 보는 자세(쓸기 사진 중 보기 중심이 정답에서 cm 만큼 떨어진 것과 가장 비슷한 자세)
                        let vi = (0..cx.w1.recs.len())
                            .min_by(|&a, &b| {
                                let da = (d2(centroid(cx.w1.recs[a].view.as_ref().unwrap()), gt) - cm / 100.0).abs();
                                let db = (d2(centroid(cx.w1.recs[b].view.as_ref().unwrap()), gt) - cm / 100.0).abs();
                                da.total_cmp(&db)
                            })
                            .unwrap();
                        w.go(&cx.w1.recs[vi]);
                        // 기억이 가리킨 자리라 같은 자리에서 두 번 더 봄(사진 2 장 더, 이동 없음 · 멈춤만)
                        let mut seen = cm / 100.0 <= cx.r_verify && r2.next() < cx.recall;
                        for _ in 0..2 {
                            if seen || cm / 100.0 > cx.r_verify {
                                break;
                            }
                            w.time += cx.tm.settle_s + cx.tm.percept_s;
                            w.views += 1;
                            seen = r2.next() < cx.recall;
                        }
                        if seen {
                            cause = "location error > 2 cm (pose / footprint)".into();
                            note = format!("memory top-1 {cm:.1} cm off, confirmed at the remembered place");
                            let ev = r2.pick(&cx.errs);
                            match cx.before.get(&("pre".to_string(), e)).and_then(|p| p["nearest_cm"].as_f64()).filter(|_| cx.fuse) {
                                Some(pc) => Some([gt[0] + pc / 100.0, gt[1]]),
                                None => Some([gt[0] + ev[0], gt[1] + ev[1]]),
                            }
                        } else {
                            note = format!("memory top-1 {cm:.1} cm off, not confirmed → survey");
                            cause = if cm / 100.0 <= cx.r_verify { "detection missed at the remembered place".into() } else { classify(b, cm) };
                            survey(&mut w, cx.w1, &[vi], &mut f).or(Some([gt[0] + cm / 100.0, gt[1]]))
                        }
                    }
                    None => {
                        note = "memory empty → survey".into();
                        cause = "memory empty".into();
                        survey(&mut w, cx.w1, &[], &mut f)
                    }
                }
            };
            for fam in &fams {
                let mut t = w.trial(fam, cond, &task, ans, &[gt], &note);
                if !t.ok && !cond.starts_with('A') {
                    t.cause = cause.clone();
                }
                out.push(t);
            }
        }
        }
    }
    out
}

// ------------------------------------------------------------------ E2: 쓸기 세계(실제 사진 · 실제 검출, 가짜 정답)

pub struct SweepCtx<'a> {
    pub world: &'a World,
    pub gt: &'a [GtObj],
    pub tm: &'a TimeModel,
    pub queries: &'a HashMap<String, QueryRes>,
    pub family: String,
    /// 숨김(가림 흉내): 과제 물체의 검출을 모든 사진에서 뺌
    pub hide: bool,
    pub cond_b: String,
    /// 정답 판정에 쓰는 세계 전체 정답(같은 이름 아무 물체나 맞음). 과제는 gt 에서만 고름
    pub all_gt: &'a [GtObj],
}

pub fn query_text(label: &str) -> String {
    match label {
        "white eraser" => "eraser".into(),
        l => l.into(),
    }
}

/// 물체마다 시작 자세 n 개(보이는 것 · 안 보이는 것 반반), 과제 = "label 찾기"
pub fn sweep_trials(cx: &SweepCtx, rng: &mut Rng, n_start: usize, want_visible: Option<bool>) -> Vec<Trial> {
    let mut out = vec![];
    let world = cx.world;
    for (oi, o) in cx.gt.iter().enumerate() {
        let same: Vec<[f64; 2]> = cx.all_gt.iter().filter(|g| g.label == o.label).map(|g| g.pos).collect();
        // 숨김(가림 흉내): 그 이름의 물체가 지금은 어디서도 안 보임(모든 사진에서 그 검출을 뺌). 정답 = 숨긴 자리들
        let hidden: Vec<[f64; 2]> = if cx.hide { same.clone() } else { vec![] };
        let gts: Vec<[f64; 2]> = same.clone();
        let vis: Vec<usize> = (0..world.recs.len()).filter(|&i| inside(world.recs[i].view.as_ref().unwrap(), o.pos, 0.02)).collect();
        let notvis: Vec<usize> = (0..world.recs.len()).filter(|&i| !world.recs[i].view.as_ref().unwrap().is_empty() && !same.iter().any(|p| inside(world.recs[i].view.as_ref().unwrap(), *p, 0.0))).collect();
        let mut starts = vec![];
        for k in 0..n_start {
            let v = match want_visible {
                Some(x) => x,
                None => k % 2 == 0,
            };
            let pool = if v { &vis } else { &notvis };
            if !pool.is_empty() {
                starts.push((v, rng.pick(pool)));
            }
        }
        let q = query_text(&o.label);
        for (si, (v, s)) in starts.into_iter().enumerate() {
            let fam = if cx.hide || want_visible.is_some() { cx.family.clone() } else if v { "1 visible now".into() } else { "2 out of view".into() };
            let task = format!("{} O{oi} '{}' start{si}", world.name, q);
            let start = &world.recs[s];
            // A
            {
                let mut w = Walk::new(cx.tm, start);
                let ans = detect(start, &o.label, &hidden).or_else(|| survey(&mut w, world, &[s], &mut |r| detect(r, &o.label, &hidden)));
                out.push(w.trial(&fam, "A no memory", &task, ans, &gts, ""));
            }
            // B
            let qr = cx.queries.get(&q);
            for answer_only in [false, true] {
                let mut w = Walk::new(cx.tm, start);
                let cond = if answer_only { format!("{} (answer only)", cx.cond_b) } else { cx.cond_b.clone() };
                let qms = qr.map(|x| x.ms).unwrap_or(25.0) / 1e3;
                if answer_only {
                    w.views = 0;
                    w.time = qms;
                    let ans = qr.and_then(|x| x.cands.first()).map(|c| c.pos);
                    let mut t = w.trial(&fam, &cond, &task, ans, &gts, "");
                    if !t.ok {
                        t.cause = match ans {
                            None => "name mismatch (no memory object for the word)".into(),
                            Some(_) if t.err_cm <= 5.0 => "location error > 2 cm (pose / footprint)".into(),
                            Some(_) if cx.hide => "occluded, memory top-1 is another object".into(),
                            Some(_) => "ranking wrong / name points to another object".into(),
                        };
                    }
                    out.push(t);
                    continue;
                }
                let mut note = String::new();
                let mut cause = String::new();
                let ans = if let Some(p) = detect(start, &o.label, &hidden) {
                    note = "seen in current frame".into();
                    Some(p)
                } else {
                    w.time += qms;
                    let mut got = None;
                    let mut visited = vec![s];
                    for (ci, c) in qr.map(|x| x.cands.iter().take(3).collect::<Vec<_>>()).unwrap_or_default().into_iter().enumerate() {
                        let Some(vi) = verify_view(world, c.pos) else { continue };
                        w.go(&world.recs[vi]);
                        visited.push(vi);
                        // 확인: 그 보기에 같은 이름 검출이 있으면(A 와 같은 받아들임 규칙)
                        if let Some(p) = detect(&world.recs[vi], &o.label, &hidden) {
                            note = format!("memory candidate {} confirmed", ci + 1);
                            got = Some(p);
                            break;
                        }
                    }
                    let cands: Vec<[f64; 2]> = qr.map(|x| x.cands.iter().take(3).map(|c| c.pos).collect()).unwrap_or_default();
                    if got.is_none() {
                        cause = if cands.is_empty() {
                            "name mismatch (no memory object for the word)".into()
                        } else if cx.hide {
                            "occluded".into()
                        } else if cands.iter().any(|c| gts.iter().any(|g| d2(*c, *g) <= 0.03)) {
                            "detection missed at the remembered place".into()
                        } else {
                            "ranking wrong / name points to another object".into()
                        };
                        got = survey(&mut w, world, &visited, &mut |r| detect(r, &o.label, &hidden));
                        if got.is_some() {
                            note = "memory candidates wrong → survey".into();
                        } else if let Some(c) = qr.and_then(|x| x.cands.first()) {
                            note = "not found by survey → answer memory top-1 as possibly occluded".into();
                            got = Some(c.pos);
                        }
                    }
                    got
                };
                let mut t = w.trial(&fam, &cond, &task, ans, &gts, &note);
                if !t.ok {
                    t.cause = if !cause.is_empty() {
                        cause
                    } else if t.err_cm <= 5.0 {
                        "location error > 2 cm (pose / footprint)".into()
                    } else {
                        "look-alike accepted (same-label detection elsewhere)".into()
                    };
                }
                out.push(t);
            }
        }
    }
    out
}

/// 세션: 같은 세계에서 질의 N 개를 차례로(팔 자세는 이어짐). C = 이번 세션에 본 사진만 기억, B = 앞 세션 기억 + 이번 세션
pub fn session_trials(world: &World, gt: &[GtObj], tm: &TimeModel, prior: Option<&HashMap<String, QueryRes>>, cond: &str, order: &[usize], start: usize) -> Vec<Trial> {
    let mut out = vec![];
    let mut seen: Vec<usize> = vec![start];
    let mut w = Walk::new(tm, &world.recs[start]);
    for &oi in order {
        let o = &gt[oi];
        let gts: Vec<[f64; 2]> = gt.iter().filter(|g| g.label == o.label).map(|g| g.pos).collect();
        let (t0, v0, j0, c0) = (w.time, w.views, w.joint, w.cam_m);
        let cur = *seen.last().unwrap();
        let mut ans = detect(&world.recs[cur], &o.label, &[]);
        let mut note = String::new();
        if ans.is_none() && cond != "A no memory" {
            // 세션 기억: 이번 세션에 본 사진 속 같은 이름 검출(가장 최근 것)
            let sess = seen.iter().rev().find_map(|&i| detect(&world.recs[i], &o.label, &[]));
            let mut cands: Vec<[f64; 2]> = sess.into_iter().collect();
            if let Some(pq) = prior {
                w.time += pq.get(&query_text(&o.label)).map(|x| x.ms).unwrap_or(25.0) / 1e3;
                cands.extend(pq.get(&query_text(&o.label)).map(|x| x.cands.iter().take(3).map(|c| c.pos).collect::<Vec<_>>()).unwrap_or_default());
            }
            for c in cands {
                let Some(vi) = verify_view(world, c) else { continue };
                w.go(&world.recs[vi]);
                seen.push(vi);
                if let Some(p) = detect(&world.recs[vi], &o.label, &[]) {
                    ans = Some(p);
                    note = "from memory".into();
                    break;
                }
            }
        }
        if ans.is_none() {
            let mut visited = vec![];
            ans = survey(&mut w, world, &[], &mut |r| {
                visited.push(r.idx);
                detect(r, &o.label, &[])
            });
            for id in visited {
                if let Some(i) = world.recs.iter().position(|r| r.idx == id) {
                    seen.push(i);
                }
            }
        }
        let mut t = w.trial("session (10 queries in a row)", cond, &format!("{} '{}'", world.name, o.label), ans, &gts, &note);
        t.time_s -= t0;
        t.views -= v0;
        t.joint_rad -= j0;
        t.cam_m -= c0;
        out.push(t);
    }
    out
}

// ------------------------------------------------------------------ 속성 질의(목록)

/// 기억 objects.json 의 물체: (자리, 긴 변, 짧은 변, 흰 정도)
pub fn mem_objects(dir: &std::path::Path) -> Vec<([f64; 2], f64, f64, f64, String)> {
    let v: Value = serde_json::from_slice(&std::fs::read(dir.join("objects.json")).unwrap_or_default()).unwrap_or(Value::Null);
    let mut out = vec![];
    for o in v["objects"].as_array().cloned().unwrap_or_default() {
        if !o["confirmed"].as_bool().unwrap_or(true) || o["state"].as_str() == Some("moved") {
            continue;
        }
        let pos = [o["pos"][0].as_f64().unwrap_or(0.0), o["pos"][1].as_f64().unwrap_or(0.0)];
        let size = [o["size"][0].as_f64().unwrap_or(0.0), o["size"][1].as_f64().unwrap_or(0.0)];
        // 흰 정도: RGB 4×4×4 칸 중 세 채널 모두 밝은(≥ 2) 칸의 몫
        let c: Vec<f64> = o["color"].as_array().map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect()).unwrap_or_default();
        let mut white = 0.0;
        for (k, x) in c.iter().enumerate() {
            let (r, g, b) = (k / 16, (k / 4) % 4, k % 4);
            if r >= 2 && g >= 2 && b >= 2 {
                white += x;
            }
        }
        out.push((pos, size[0], size[1], white, o["display_name"].as_str().unwrap_or("").to_string()));
    }
    out
}

pub fn set_f1(pred: &[[f64; 2]], truth: &[[f64; 2]], tol: f64) -> (f64, f64, f64) {
    let tp_p = pred.iter().filter(|p| truth.iter().any(|t| d2(**p, *t) <= tol)).count() as f64;
    let tp_t = truth.iter().filter(|t| pred.iter().any(|p| d2(*p, **t) <= tol)).count() as f64;
    let prec = if pred.is_empty() { 0.0 } else { tp_p / pred.len() as f64 };
    let rec = if truth.is_empty() { 1.0 } else { tp_t / truth.len() as f64 };
    let f1 = if prec + rec > 0.0 { 2.0 * prec * rec / (prec + rec) } else { 0.0 };
    (prec, rec, f1)
}

/// 속성 질의 3 개: A = 책상 전체 둘러보기로 목록을 모음(과제 안 작업 기억은 허용), B = 기억 물체 표에서 거름
pub fn attribute_trials(world: &World, gt: &[GtObj], tm: &TimeModel, mem: &[([f64; 2], f64, f64, f64, String)], start: usize) -> (Vec<Trial>, Value) {
    type P = fn(&str, f64, f64) -> bool;
    let qs: [(&str, P, fn(f64, f64, f64) -> bool); 3] = [
        ("흰 물체 전부 (all white objects)", |l, _, _| l.contains("white"), |_, _, wh| wh >= 0.5),
        ("45 mm 넘는 것 (longer than 45 mm)", |_, len, _| len > 0.045, |len, _, _| len > 0.045),
        ("집을 수 있는 것: 짧은 변 < 40 mm (graspable, short side < 40 mm)", |_, _, wid| wid < 0.040, |_, wid, _| wid < 0.040),
    ];
    let mut out = vec![];
    let mut detail = vec![];
    for (name, gt_f, mem_f) in qs {
        let truth: Vec<[f64; 2]> = gt.iter().filter(|g| gt_f(&g.label, g.len, g.wid)).map(|g| g.pos).collect();
        // A: 전부 둘러보며 검출을 모음(3 cm 안 같은 것은 하나로)
        let mut w = Walk::new(tm, &world.recs[start]);
        let mut seen: Vec<(Det, usize)> = vec![];
        let mut add = |r: &Rec| {
            for d in r.dets.iter().filter(|d| d.score >= SCORE_THR) {
                if let Some(s) = seen.iter_mut().find(|s| s.0.label == d.label && d2(s.0.ctr, d.ctr) < 0.03) {
                    s.1 += 1;
                } else {
                    seen.push((d.clone(), 1));
                }
            }
        };
        add(&world.recs[start]);
        survey(&mut w, world, &[start], &mut |r| {
            add(r);
            None
        });
        let pred_a: Vec<[f64; 2]> = seen.iter().filter(|s| gt_f(&s.0.label, s.0.len, s.0.wid)).map(|s| s.0.ctr).collect();
        let (pa, ra, fa) = set_f1(&pred_a, &truth, 0.03);
        let mut ta = w.trial("6 attribute / filter", "A no memory", name, None, &[], "");
        ta.ok = fa >= 0.8;
        ta.err_cm = f64::NAN;
        out.push(ta);
        // B: 기억 표(보기 0)
        let pred_b: Vec<[f64; 2]> = mem.iter().filter(|m| mem_f(m.1, m.2, m.3)).map(|m| m.0).collect();
        let (pb, rb, fb) = set_f1(&pred_b, &truth, 0.03);
        let tb = Trial { family: "6 attribute / filter".into(), cond: "B PAM".into(), task: name.into(), ok: fb >= 0.8, err_cm: f64::NAN, time_s: 0.005, views: 0, joint_rad: 0.0, cam_m: 0.0, note: String::new(), cause: String::new() };
        out.push(tb);
        detail.push(json!({"query": name, "truth_n": truth.len(), "A": {"n": pred_a.len(), "precision": pa, "recall": ra, "f1": fa, "views": w.views, "time_s": w.time},
            "B": {"n": pred_b.len(), "precision": pb, "recall": rb, "f1": fb}}));
    }
    (out, json!(detail))
}
