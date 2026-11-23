//! 재생 검증(데모 정답 eraser_ctr 과 견줌)과 카메라 지연 훑기.
//!
//! 에피소드마다 두 번 찍는다:
//!   before = 그 에피소드 첫 장면 직전(전 에피소드까지의 기억) — 지우개가 옮겨졌으면 옛 자리
//!   pre    = 집게가 닫히기 직전(단계 0·1 장면을 모두 본 뒤) — 새 자리로 고쳐졌어야 함
//! 각 찍기: 정답에 가장 가까운 기억 물체(번호 · 거리), "eraser" · "지우개" 질의 1 등(번호 · 거리 · 이유),
//! objects.json 의 잡기 정보만으로 계산한 집기 목표(중심 · 닫는 축) 오차.

use crate::pipe::Perception;
use crate::source::Item;
use memory::Memory;
use serde_json::{Value, json};
use std::sync::Arc;

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct Snap {
    pub nearest_id: Option<u32>,
    pub nearest_cm: f64,
    pub nearest_name: String,
    pub grasp_cm: f64,
    pub axis_deg: f64,
    /// 모양에서 구한 1 위 잡기의 물체 폭(mm, 정답 27)
    pub grasp_width_mm: f64,
    /// 두 접촉점과 정답 접촉점(중심 ± 짧은 축 × 13.5 mm)의 평균 거리(mm, xy)
    pub contact_mm: f64,
    pub en_id: Option<u32>,
    pub en_cm: f64,
    pub en_reason: String,
    pub ko_id: Option<u32>,
    pub ko_cm: f64,
}

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct EpRec {
    pub ep: usize,
    pub gt: [f64; 2],
    pub short: [f64; 2],
    pub before: Option<Snap>,
    pub pre: Option<Snap>,
    /// 단계 0·1 장면에서 지우개로 짝지은 관측 중심(정지 물체 → 퍼짐 = 자세 기인 오차)
    #[serde(skip)]
    pub obs: Vec<[f64; 2]>,
    pub obs_n: usize,
    pub obs_spread_cm: f64,
    pub obs_bias_cm: f64,
    pub frames: usize,
}

#[derive(Default)]
pub struct Eval {
    pub eps: Vec<EpRec>,
    /// 합쳐진 번호 → 남은 번호(history.jsonl 의 merged · moved_here 메모)
    pub alias: std::collections::HashMap<u32, u32>,
    final_mem: Option<(usize, usize)>,
    query_ms: Vec<f64>,
    cur: Option<usize>,
    pre_done: bool,
}

/// 질의를 API 와 같게: 한국어 등 별칭을 영어 이름으로 바꾼 뒤(`/api/query` 와 같은 길)
pub static TR: std::sync::OnceLock<Arc<vision::text::TextEnc>> = std::sync::OnceLock::new();

fn d2(a: [f64; 2], b: [f64; 2]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

fn snap(m: &Memory, gt: [f64; 2], short: [f64; 2], t: f64, enc: memory::query::Encode, qv: &[(String, Arc<Vec<f32>>)]) -> Snap {
    let mut s = Snap::default();
    if let Some(o) = m.objects.iter().filter(|o| o.confirmed && o.state != memory::State::Moved).min_by(|a, b| {
        d2([a.pos[0], a.pos[1]], gt).total_cmp(&d2([b.pos[0], b.pos[1]], gt))
    }) {
        s.nearest_id = Some(o.id);
        s.nearest_cm = d2([o.pos[0], o.pos[1]], gt) * 100.0;
        s.nearest_name = o.name.clone();
        let g = memory::store::grasp(o);
        let gc = [g["center"][0].as_f64().unwrap_or(0.0), g["center"][1].as_f64().unwrap_or(0.0)];
        s.grasp_cm = d2(gc, gt) * 100.0;
        let ax = [g["closing_axis"][0].as_f64().unwrap_or(0.0), g["closing_axis"][1].as_f64().unwrap_or(1.0)];
        s.axis_deg = (ax[0] * short[0] + ax[1] * short[1]).abs().min(1.0).acos().to_degrees();
        s.grasp_width_mm = g["object_width_m"].as_f64().unwrap_or(f64::NAN) * 1000.0;
        s.contact_mm = match g["contacts"].as_array() {
            Some(c) if c.len() == 2 => {
                let p = |k: usize| [c[k][0].as_f64().unwrap_or(0.0), c[k][1].as_f64().unwrap_or(0.0)];
                let (g1, g2) = ([gt[0] + short[0] * 0.0135, gt[1] + short[1] * 0.0135], [gt[0] - short[0] * 0.0135, gt[1] - short[1] * 0.0135]);
                let a = (d2(p(0), g1) + d2(p(1), g2)) / 2.0;
                let b = (d2(p(0), g2) + d2(p(1), g1)) / 2.0;
                a.min(b) * 1000.0
            }
            _ => f64::NAN,
        };
    }
    let q = |text: &str| -> Option<(u32, f64, String, Value)> {
        let text = TR.get().map(|tx| tx.translate(text)).unwrap_or_else(|| text.to_string());
        let r = memory::query::query(m, &text, t, enc, qv, 3, 0.0, true);
        let c = r["candidates"].get(0)?.clone();
        Some((c["id"].as_u64()? as u32, d2([c["x"].as_f64()?, c["y"].as_f64()?], gt) * 100.0, c["reason"].as_str()?.to_string(), c))
    };
    if let Some((id, cm, why, c)) = q("eraser") {
        s.en_id = Some(id);
        s.en_cm = cm;
        s.en_reason = why;
        let _ = &c;
    }
    if let Some((id, cm, _, _)) = q("지우개") {
        s.ko_id = Some(id);
        s.ko_cm = cm;
    }
    s
}

impl Eval {
    pub fn before_frame(&mut self, it: &Item, m: &Memory, t: f64, enc: memory::query::Encode, qv: &[(String, Arc<Vec<f32>>)]) {
        let Some((ep, gt, short, ph)) = it.gt else { return };
        if self.cur != Some(ep) {
            self.close(m, t, enc, qv);
            self.eps.push(EpRec { ep, gt, short, before: Some(snap(m, gt, short, t, enc, qv)), ..Default::default() });
            self.cur = Some(ep);
            self.pre_done = false;
        } else if ph >= 2 && !self.pre_done {
            let r = self.eps.last_mut().unwrap();
            r.pre = Some(snap(m, gt, short, t, enc, qv));
            self.pre_done = true;
        }
    }
    fn close(&mut self, m: &Memory, t: f64, enc: memory::query::Encode, qv: &[(String, Arc<Vec<f32>>)]) {
        if let Some(r) = self.eps.last_mut() {
            if r.pre.is_none() {
                r.pre = Some(snap(m, r.gt, r.short, t, enc, qv));
            }
            let n = r.obs.len();
            r.obs_n = n;
            if n > 0 {
                let mx = r.obs.iter().map(|p| p[0]).sum::<f64>() / n as f64;
                let my = r.obs.iter().map(|p| p[1]).sum::<f64>() / n as f64;
                r.obs_spread_cm = (r.obs.iter().map(|p| (p[0] - mx).powi(2) + (p[1] - my).powi(2)).sum::<f64>() / n as f64).sqrt() * 100.0;
                r.obs_bias_cm = d2([mx, my], r.gt) * 100.0;
            }
        }
    }
    pub fn after_frame(&mut self, it: &Item, _m: &Memory, out: &crate::pipe::Out, _t: f64) {
        let Some((_, gt, _, ph)) = it.gt else { return };
        let Some(r) = self.eps.last_mut() else { return };
        r.frames += 1;
        if ph <= 1 {
            // 정답에서 6 cm 안 가장 가까운 관측
            if let Some(c) = out.dets.iter().filter_map(|d| d.ctr).filter(|c| d2(*c, gt) < 0.06).min_by(|a, b| d2(*a, gt).total_cmp(&d2(*b, gt))) {
                r.obs.push(c);
            }
        }
    }
    pub fn finish(&mut self, m: &Memory, t: f64, enc: memory::query::Encode, qv: &[(String, Arc<Vec<f32>>)]) {
        self.close(m, t, enc, qv);
        let mut cnt = std::collections::HashMap::new();
        for e in &self.eps {
            if let Some(p) = &e.pre {
                if p.nearest_cm < 2.0 {
                    if let Some(i) = p.nearest_id {
                        *cnt.entry(i).or_insert(0) += 1;
                    }
                }
            }
        }
        let main = cnt.into_iter().max_by_key(|x| x.1).map(|x| x.0);
        let conf: Vec<&memory::Object> = m.objects.iter().filter(|o| o.confirmed).collect();
        let dups = match main.and_then(|id| conf.iter().find(|o| o.id == id)) {
            Some(er) => conf
                .iter()
                .filter(|o| o.id != er.id && o.size[0] > 0.045 && o.size[0] < 0.11 && o.size[1] > 0.015 && o.size[1] < 0.045 && memory::cos(&o.emb, &er.emb) >= 0.8)
                .count(),
            None => 0,
        };
        self.final_mem = Some((conf.len(), dups));
        for q in ["eraser", "지우개", "pen", "magnifier"] {
            let t0 = std::time::Instant::now();
            let _ = memory::query::query(m, q, t, enc, qv, 3, 0.2, false);
            self.query_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        }
    }

    pub fn report(&self) -> Value {
        let pre: Vec<&Snap> = self.eps.iter().filter_map(|e| e.pre.as_ref()).collect();
        let n = pre.len().max(1) as f64;
        let med = |mut v: Vec<f64>| {
            v.sort_by(|a, b| a.total_cmp(b));
            if v.is_empty() { f64::NAN } else { v[v.len() / 2] }
        };
        let within = |v: &[f64], th: f64| v.iter().filter(|x| **x < th).count();
        let en: Vec<f64> = pre.iter().map(|s| if s.en_id.is_some() { s.en_cm } else { 99.0 }).collect();
        let ko: Vec<f64> = pre.iter().map(|s| if s.ko_id.is_some() { s.ko_cm } else { 99.0 }).collect();
        let near: Vec<f64> = pre.iter().map(|s| s.nearest_cm).collect();
        let grasp: Vec<f64> = pre.iter().map(|s| s.grasp_cm).collect();
        let axis: Vec<f64> = pre.iter().map(|s| s.axis_deg).collect();
        // 재식별: 지우개로 본 기억 물체 번호(가장 가까운 물체, 2 cm 안일 때)
        let res = |mut i: u32| {
            for _ in 0..50 {
                match self.alias.get(&i) {
                    Some(&j) if j != i => i = j,
                    _ => break,
                }
            }
            i
        };
        let ids: Vec<u32> = pre.iter().filter(|s| s.nearest_cm < 2.0).filter_map(|s| s.nearest_id).map(res).collect();
        let mut cnt = std::collections::HashMap::new();
        for i in &ids {
            *cnt.entry(*i).or_insert(0) += 1;
        }
        let modal = cnt.values().copied().max().unwrap_or(0);
        let en_ids: Vec<u32> = pre.iter().filter(|s| s.en_cm < 2.0).filter_map(|s| s.en_id).map(res).collect();
        let mut cnt2 = std::collections::HashMap::new();
        for i in &en_ids {
            *cnt2.entry(*i).or_insert(0) += 1;
        }
        // 옮겨짐 갱신: 전 에피소드보다 3 cm 넘게 옮겨진 에피소드
        let mut moved = (0, 0, 0);
        let mut stale = vec![];
        for w in self.eps.windows(2) {
            if d2(w[0].gt, w[1].gt) > 0.03 {
                moved.0 += 1;
                if let (Some(b), Some(p)) = (&w[1].before, &w[1].pre) {
                    stale.push(b.en_cm);
                    if p.en_cm < 2.0 {
                        moved.1 += 1;
                    }
                    if p.nearest_cm < 2.0 {
                        moved.2 += 1;
                    }
                }
            }
        }
        let spreads: Vec<f64> = self.eps.iter().filter(|e| e.obs_n >= 3).map(|e| e.obs_spread_cm).collect();
        let biases: Vec<f64> = self.eps.iter().filter(|e| e.obs_n >= 3).map(|e| e.obs_bias_cm).collect();
        // 잔상 · 중복: 남은 굳은 물체 수, 지우개 복제(가장 많이 지우개로 잡힌 물체와 생김새 코사인 ≥ 0.8 · 크기가 지우개 같은 다른 물체)
        let (n_obj, dups) = match self.final_mem.as_ref() {
            Some((n, d)) => (*n, *d),
            None => (0, 0),
        };
        let named: Vec<&&Snap> = pre.iter().filter(|s| s.nearest_cm < 2.0).collect();
        let name_share = if named.is_empty() { 0.0 } else { named.iter().filter(|s| s.nearest_name == "eraser").count() as f64 / named.len() as f64 };
        json!({
            "objects_confirmed": n_obj,
            "name_eraser_share": name_share,
            "eraser_duplicates": dups,
            "query_ms_median": med(self.query_ms.clone()),
            "episodes": self.eps.len(),
            "location_err_cm": {"query_en_median": med(en.clone()), "query_en_within_2cm": within(&en, 2.0), "query_ko_median": med(ko.clone()), "query_ko_within_2cm": within(&ko, 2.0), "nearest_median": med(near.clone()), "nearest_within_2cm": within(&near, 2.0)},
            "grasp_from_metadata": {"contact_err_mm_median": med(pre.iter().filter(|s| s.nearest_cm < 2.0).map(|s| s.contact_mm).filter(|x| x.is_finite()).collect()), "object_width_mm_median": med(pre.iter().map(|s| s.grasp_width_mm).filter(|x| x.is_finite()).collect()), "width_within_5mm_of_27": pre.iter().filter(|s| (s.grasp_width_mm - 27.0).abs() <= 5.0).count(), "center_err_cm_median": med(grasp.clone()), "center_within_1_5cm": within(&grasp, 1.5), "axis_err_deg_median": med(axis.clone()), "axis_within_15deg": within(&axis, 15.0)},
            "reid": {"merges_resolved": self.alias.len(), "episodes_with_eraser_object": ids.len(), "distinct_ids": cnt.len(), "modal_id_share": if ids.is_empty() { 0.0 } else { modal as f64 / ids.len() as f64 }, "query_top_distinct_ids": cnt2.len()},
            "moved_update": {"moved_episodes": moved.0, "query_updated_within_2cm": moved.1, "nearest_updated_within_2cm": moved.2, "stale_err_cm_median": med(stale)},
            "pose_stationary": {"spread_cm_median": med(spreads), "bias_cm_median": med(biases)},
            "n": n,
            "per_episode": self.eps,
        })
    }
}

/// 카메라 지연 훑기: 데모 에피소드의 단계 0·1 장면에서 정답 근처 마스크의 책상 중심을, 지연 L 의 관절값(30 Hz 보간)으로 구해
/// 에피소드 안 퍼짐(정지 물체 → 0 이어야 함)과 정답 거리를 L 별로. 분할은 한 번만 돌린다.
pub fn lagscan(per: &mut Perception, root: &std::path::Path, robot: &kin::Robot) {
    let mut eps: Vec<std::path::PathBuf> = std::fs::read_dir(root).unwrap().flatten().map(|d| d.path()).filter(|p| p.join("meta.json").exists()).collect();
    eps.sort();
    struct F {
        step: usize,
        masks: Vec<vision::seg::Det>,
    }
    let mut data = vec![];
    for e in &eps {
        let m: Value = serde_json::from_slice(&std::fs::read(e.join("meta.json")).unwrap()).unwrap();
        let st: Vec<[f64; 6]> = m["state"].as_array().unwrap().iter().map(|s| {
            let a = s.as_array().unwrap();
            [0, 1, 2, 3, 4, 5].map(|k| a[k].as_f64().unwrap())
        }).collect();
        let ph: Vec<i64> = m["phase"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
        let gt = [m["eraser_ctr"][0].as_f64().unwrap(), m["eraser_ctr"][1].as_f64().unwrap()];
        let mut fr = vec![];
        for step in 0..st.len() {
            let p = e.join(format!("rgb_{step:04}.jpg"));
            if ph[step] > 1 || !p.exists() {
                continue;
            }
            let jpg = std::fs::read(&p).unwrap();
            let (rgb, w, h) = crate::pipe::decode(&jpg).unwrap();
            let masks = per.seg_now(&jpg, &rgb, w, h).unwrap().into_iter().filter(|d| d.area < w * h * 3 / 10).collect();
            fr.push(F { step, masks });
        }
        eprintln!("lagscan: {} frames {}", e.display(), fr.len());
        data.push((st, gt, fr));
    }
    let dp = kin::DeskPlane { desk_z: kin::DESK_Z };
    let intr = robot.intrinsics(640, 480);
    let eval = |lag: f64, dpan: f64, dlift: f64, moving_only: Option<bool>| -> (f64, f64, usize) {
        let (mut sp, mut bi, mut n) = (vec![], vec![], 0);
        for (st, gt, fr) in &data {
            let mut cs = vec![];
            for f in fr {
                let x = f.step as f64 - lag * 30.0;
                if x < 0.0 {
                    continue;
                }
                let (i0, a) = (x.floor() as usize, x.fract());
                let i1 = (i0 + 1).min(st.len() - 1);
                let s: Vec<f64> = (0..6).map(|k| st[i0][k] * (1.0 - a) + st[i1][k] * a).collect();
                let sp3 = &st[f.step.saturating_sub(3)];
                let speed = (0..5).map(|k| (st[f.step][k] - sp3[k]).abs()).fold(0.0, f64::max) * 10.0;
                if let Some(mo) = moving_only {
                    if (speed > 0.6) != mo {
                        continue;
                    }
                }
                let mut q = kin::rec_to_rad(&s);
                q[0] += dpan.to_radians();
                q[1] += dlift.to_radians();
                let cam = robot.camera(&q);
                let best = f
                    .masks
                    .iter()
                    .filter_map(|d| memory::geom::footprint(&d.mask, [d.x0, d.y0, d.x1, d.y1], &cam, &intr, &dp, 0.006))
                    .filter(|fp| fp.len > 0.04 && fp.len < 0.11)
                    .map(|fp| [fp.ctr[0], fp.ctr[1]])
                    .filter(|c| d2(*c, *gt) < 0.06)
                    .min_by(|a, b| d2(*a, *gt).total_cmp(&d2(*b, *gt)));
                if let Some(c) = best {
                    cs.push(c);
                }
            }
            if cs.len() >= 3 {
                let k = cs.len() as f64;
                let (mx, my) = (cs.iter().map(|c| c[0]).sum::<f64>() / k, cs.iter().map(|c| c[1]).sum::<f64>() / k);
                sp.push((cs.iter().map(|c| (c[0] - mx).powi(2) + (c[1] - my).powi(2)).sum::<f64>() / k).sqrt() * 100.0);
                bi.push(cs.iter().map(|c| d2(*c, *gt)).sum::<f64>() / k * 100.0);
                n += cs.len();
            }
        }
        let med = |mut v: Vec<f64>| {
            v.sort_by(|a, b| a.total_cmp(b));
            if v.is_empty() { f64::NAN } else { v[v.len() / 2] }
        };
        (med(sp), med(bi), n)
    };
    println!("| 지연 s | 퍼짐 cm(중앙) | 정답 거리 cm(중앙) | 관측 수 | 움직일 때 퍼짐 | 멈췄을 때 퍼짐 |");
    println!("|---|---|---|---|---|---|");
    let mut best = (f64::MAX, 0.0);
    for k in 0..=12 {
        let lag = k as f64 / 30.0;
        let (s, b, n) = eval(lag, 0.0, 0.0, None);
        let (sm, _, _) = eval(lag, 0.0, 0.0, Some(true));
        let (ss, _, _) = eval(lag, 0.0, 0.0, Some(false));
        println!("| {lag:.3} | {s:.2} | {b:.2} | {n} | {sm:.2} | {ss:.2} |");
        if s < best.0 {
            best = (s, lag);
        }
    }
    println!("\n가장 작은 퍼짐: 지연 {:.3} s\n", best.1);
    println!("| pan 보정° | lift 보정° | 퍼짐 cm | 정답 거리 cm |");
    println!("|---|---|---|---|");
    for dp in [-4.0, -2.0, 0.0, 2.0, 4.0] {
        for dl in [-4.0, -2.0, 0.0, 2.0, 4.0] {
            let (s, b, _) = eval(best.1, dp, dl, None);
            println!("| {dp} | {dl} | {s:.2} | {b:.2} |");
        }
    }
}

/// 단안 깊이 비교: 데모 단계 0·1 장면(3 장에 1 장)에서 책상 평면 기하 정답 대비 깊이 오차와 지우개(72×27×12 mm) 윗면 높이 · 중심 오차.
pub fn depthcmp(per: &mut Perception, root: &std::path::Path, robot: &kin::Robot, models: &[(String, crate::depth::Kind, Option<f64>)], lag: f64) {
    use crate::depth::{Mono, align};
    let ex = crate::pipe::Excl::new(robot, &crate::home("~/skillarm/models/so101/assets"));
    let mut monos: Vec<Mono> = models
        .iter()
        .map(|(p, k, g)| {
            let mut m = Mono::new(&crate::home(p), *k, 8).unwrap_or_else(|e| panic!("{e}"));
            m.gamma = *g;
            m.name = match g { Some(g) => format!("{} · FK 평면 × 비^{g}", m.name), None => format!("{} · 책상 화소 선형 맞춤", m.name) };
            m
        })
        .collect();
    let mut eps: Vec<std::path::PathBuf> = std::fs::read_dir(root).unwrap().flatten().map(|d| d.path()).filter(|p| p.join("meta.json").exists()).collect();
    eps.sort();
    // 방법마다: 책상 상대 오차(전체 · 0.10–0.35 m), 지우개 높이 오차 mm, 중심 오차 cm, 지연 ms
    let n = monos.len() + 1;
    let mut desk_all = vec![vec![]; n];
    let mut desk_near = vec![vec![]; n];
    let mut h_err = vec![vec![]; n];
    let mut c_err = vec![vec![]; n];
    let mut ms = vec![vec![]; n];
    // 에피소드(정지 지우개)마다 여러 관측의 높이 중앙값 → 오차
    let mut h_ep = vec![vec![]; n];
    // 지우개 평면 발자국(높이 12 mm 윗면) 긴 변 · 짧은 변 mm(실물 72 × 27 기준 배율 확인)
    let (mut e_len, mut e_wid) = (vec![], vec![]);
    // 평면 발자국 중심 ↔ 쥔 순간 집게 끝(cm), 메타 정답 ↔ 쥔 순간 집게 끝(cm)
    let (mut c_tcp, mut tcp_off) = (vec![], vec![]);
    for e in &eps {
        let mut h_this: Vec<Vec<f64>> = vec![vec![]; n];
        let m: Value = serde_json::from_slice(&std::fs::read(e.join("meta.json")).unwrap()).unwrap();
        let st = m["state"].as_array().unwrap();
        let ph: Vec<i64> = m["phase"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
        let gt = [m["eraser_ctr"][0].as_f64().unwrap(), m["eraser_ctr"][1].as_f64().unwrap()];
        // 집게 기준 정답: 집게가 지우개를 쥔 순간(집게 값이 처음 0.12 아래)의 집게 끝 xy(같은 로봇 모델 · 보정으로 — 카메라가 본 자리와 손이 간 자리의 일치)
        let tcp_gt = st.iter().position(|s| s[5].as_f64().unwrap_or(1.0) < 0.12).map(|i| {
            let s6: Vec<f64> = st[i].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
            let p = robot.tcp(&kin::rec_to_rad(&s6)).p;
            [p[0], p[1]]
        });
        if let Some(t) = tcp_gt {
            tcp_off.push(d2(t, gt) * 100.0);
        }
        let lagk = (lag * 30.0).round() as usize;
        for step in (0..st.len()).step_by(6) {
            let p = e.join(format!("rgb_{step:04}.jpg"));
            if ph[step] > 1 || !p.exists() {
                continue;
            }
            let s6: Vec<f64> = st[step.saturating_sub(lagk)].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
            let q = kin::rec_to_rad(&s6);
            let cam = robot.camera(&q);
            if cam.p[2] - kin::DESK_Z < 0.06 || -cam.r[2][2] > -0.34 {
                continue;
            }
            let jpg = std::fs::read(&p).unwrap();
            let (rgb, w, h) = crate::pipe::decode(&jpg).unwrap();
            let intr = robot.intrinsics(w, h);
            let dets = per.seg_now(&jpg, &rgb, w, h).unwrap();
            let exn = ex.now(robot, q[5], &intr);
            let dp = kin::DeskPlane { desk_z: kin::DESK_Z };
            // 지우개 마스크: 평면 발자국이 정답 4 cm 안 · 길이 4–11 cm
            let er = dets.iter().filter(|d| d.area < w * h * 3 / 10).filter_map(|d| {
                memory::geom::footprint(&d.mask, [d.x0, d.y0, d.x1, d.y1], &cam, &intr, &dp, 0.006).map(|fp| (d, fp))
            }).filter(|(_, fp)| fp.len > 0.04 && fp.len < 0.11 && d2([fp.ctr[0], fp.ctr[1]], gt) < 0.04)
              .min_by(|a, b| d2([a.1.ctr[0], a.1.ctr[1]], gt).total_cmp(&d2([b.1.ctr[0], b.1.ctr[1]], gt)));
            let Some((er, fp)) = er else { continue };
            // 지우개 마스크 안쪽(가장자리 4 px 뺌): 윗면 위주
            let inner = |x: usize, y: usize| er.at(x, y) && er.at(x.saturating_sub(4), y) && er.at(x + 4, y) && er.at(x, y.saturating_sub(4)) && er.at(x, y + 4);
            let desk = |u: usize, v: usize| !exn.contains(u as f64, v as f64) && !dets.iter().any(|d| d.at(u, v));
            // 0 = 책상 평면(높이 6 mm 가정)
            if let Some(f2) = memory::geom::footprint(&er.mask, [er.x0, er.y0, er.x1, er.y1], &cam, &intr, &dp, 0.012) {
                if !(er.x0 <= 3 || er.y0 <= 3 || er.x1 + 3 >= w || er.y1 + 3 >= h) {
                    e_len.push(f2.len * 1000.0);
                    e_wid.push(f2.wid * 1000.0);
                }
            }
            h_err[0].push((0.006f64 - 0.012).abs() * 1000.0);
            c_err[0].push(d2([fp.ctr[0], fp.ctr[1]], gt) * 100.0);
            if let Some(t) = tcp_gt {
                c_tcp.push(d2([fp.ctr[0], fp.ctr[1]], t) * 100.0);
            }
            for (k, mo) in monos.iter_mut().enumerate() {
                let t0 = std::time::Instant::now();
                let (raw, ow, oh) = match &mo.file {
                    Some(f) => match f.get(&p) { Some(x) => x, None => continue },
                    None => mo.run(&rgb, w, h).unwrap(),
                };
                let mut ho = vec![];
                let Some(al) = align(&raw, ow, oh, mo.kind, &cam, &intr, &desk, Some(&mut ho), mo.gamma) else { continue };
                ms[k + 1].push(t0.elapsed().as_secs_f64() * 1e3);
                for (z, pz) in &ho {
                    let r = (z - pz).abs() / pz;
                    desk_all[k + 1].push(r);
                    if (0.10..0.35).contains(pz) {
                        desk_near[k + 1].push(r);
                    }
                }
                let mut hs = vec![];
                let (mut sx, mut sy, mut sn) = (0.0, 0.0, 0.0);
                for y in (er.y0..er.y1).step_by(2) {
                    for x in (er.x0..er.x1).step_by(2) {
                        if inner(x, y) {
                            if let Some(pw) = al.point(&cam, &intr, x as f64 + 0.5, y as f64 + 0.5) {
                                hs.push(pw[2] - kin::DESK_Z);
                                sx += pw[0];
                                sy += pw[1];
                                sn += 1.0;
                            }
                        }
                    }
                }
                if hs.len() > 10 {
                    hs.sort_by(|a, b| a.total_cmp(b));
                    h_err[k + 1].push((hs[hs.len() / 2] - 0.012).abs() * 1000.0);
                    h_this[k + 1].push(hs[hs.len() / 2]);
                    // 윗면 중심 → 지우개 중심(정답은 윗면 12 mm 기준으로 잰 값)
                    c_err[k + 1].push(d2([sx / sn, sy / sn], gt) * 100.0);
                }
            }
        }
        for k in 1..n {
            let mut v = h_this[k].clone();
            if v.len() >= 3 {
                v.sort_by(|a, b| a.total_cmp(b));
                h_ep[k].push((v[v.len() / 2] - 0.012).abs() * 1000.0);
            }
        }
        eprintln!("depthcmp {} ok ({} frames so far)", e.display(), h_err[0].len());
    }
    let med = |v: &Vec<f64>| {
        let mut s = v.clone();
        s.sort_by(|a, b| a.total_cmp(b));
        if s.is_empty() { f64::NAN } else { s[s.len() / 2] }
    };
    println!("지우개 중심(평면 발자국) ↔ 쥔 순간 집게 끝: {:.2} cm ({} 장) · 메타 정답 ↔ 집게 끝 {:.2} cm", med(&c_tcp), c_tcp.len(), med(&tcp_off));
    println!("지우개 발자국(12 mm 면) 중앙값: 긴 변 {:.1} mm · 짧은 변 {:.1} mm ({} 장, 실물 72 × 27)", med(&e_len), med(&e_wid), e_len.len());
    println!("| 방법 | 책상 AbsRel(0.10–0.35 m) | 지우개 높이 오차 mm(장면마다) | 지우개 높이 오차 mm(에피소드 중앙값) | 지우개 중심 오차 cm | 깊이 지연 ms | 장면 |");
    println!("|---|---|---|---|---|---|---|");
    println!("| 책상 평면(높이 6 mm 가정) | 0(정의) | {:.1} | {:.1} | {:.2} | 0 | {} |", med(&h_err[0]), med(&h_err[0]), med(&c_err[0]), h_err[0].len());
    for (k, mo) in monos.iter().enumerate() {
        let _ = &desk_all;
        println!(
            "| {} | {:.3} | {:.1} | {:.1} | {:.2} | {:.1} | {} |",
            mo.name, med(&desk_near[k + 1]), med(&h_err[k + 1]), med(&h_ep[k + 1]), med(&c_err[k + 1]), med(&ms[k + 1]), h_err[k + 1].len()
        );
    }
}
