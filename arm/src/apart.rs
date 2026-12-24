//! 붙은 물체를 따로 두었나(`pam-arm check` 의 "나눔" 줄): 기억 물체의 점마다 가장 가까운 진짜 물체를 찾아, 어느 기록이 어느 진짜 물체를 담았는지 센다.
//!
//! - 담음: 기록이 그 진짜 물체 점(모든 기록에서 센 것)의 HOLD 이상을 가짐.
//! - 합쳐진 짝: 한 기록이 두 진짜 물체를 다 담음. 닿은 짝 = 진짜 표면 사이 틈이 TOUCH_M 안.
//! - 놓친 물체: 자기 점이 가장 많은 기록이 하나도 없음 — 합쳐짐(다른 물체 기록 안에 담김) · 못 봄(어느 기록에도 거의 없음)으로 가름.
//! - 나뉜 조각: 점 대부분이 한 진짜 물체인 기록이 둘 이상일 때 첫 기록 밖의 것 수. 유령: 점 대부분이 어느 진짜 물체에도 가깝지 않은 기록.
//!
//! `--dets <파일>`(`ondevice` 를 `PAM_DETS=<파일>` 로 돌린 검출 기록)이 있으면 합쳐진 까닭도 가른다: 두 물체를 한 마스크가 덮음(mask) ·
//! 한 물체의 마스크가 다른 물체 기록에 붙음(attach) · 두 기록을 합침(merge).
use crate::{shapecheck, sim};
use infer::nn::Grid;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::Path;

/// 이 안의 가장 가까운 진짜 표면이 그 점의 물체(m, 모델 깊이 오차까지)
const NEAR_M: f32 = 0.02;
/// 닿은 짝: 두 진짜 표면 사이 틈(m)
const TOUCH_M: f32 = 0.01;
/// 기록이 진짜 물체를 담았다고 보는 몫 · 물체마다 있어야 할 점 수
const HOLD: f64 = 0.5;
const MIN_PTS: f64 = 60.0;
/// 마스크가 두 물체를 덮음: 둘째 물체의 몫
const SPAN: f64 = 0.2;

/// 진짜 물체 표면 점 하나하나와 그 물체 번호
struct Truth {
    grid: Grid,
    of: Vec<usize>,
    n: usize,
}

impl Truth {
    fn new(sc: &sim::Scene) -> Truth {
        let (mut pts, mut of) = (vec![], vec![]);
        for (i, o) in sc.objs.iter().enumerate() {
            let s = shapecheck::surface(o, 12000);
            of.resize(of.len() + s.len(), i);
            pts.extend(s);
        }
        Truth { grid: Grid::new(&pts, 0.005), of, n: sc.objs.len() }
    }

    /// 점마다 가장 가까운 진짜 물체의 수(끝 칸 = 어느 물체에도 가깝지 않음)
    fn count(&self, pts: &[[f32; 3]]) -> Vec<f64> {
        let mut c = vec![0.0; self.n + 1];
        for p in pts {
            c[self.grid.nearest_within(p, NEAR_M).map_or(self.n, |x| self.of[x.0])] += 1.0;
        }
        c
    }
}

fn top(c: &[f64]) -> usize {
    (0..c.len()).max_by(|&a, &b| c[a].total_cmp(&c[b]).then(b.cmp(&a))).unwrap_or(0)
}

/// 두 진짜 물체 표면 사이 틈(m)
fn gaps(sc: &sim::Scene) -> Vec<(usize, usize, f32)> {
    let s: Vec<Vec<[f32; 3]>> = sc.objs.iter().map(|o| shapecheck::surface(o, 12000)).collect();
    let g: Vec<Grid> = s.iter().map(|p| Grid::new(p, 0.005)).collect();
    let mut out = vec![];
    for i in 0..s.len() {
        for j in i + 1..s.len() {
            let d = s[i].iter().filter_map(|p| g[j].nearest_within(p, 0.05)).map(|x| x.1).fold(f32::MAX, f32::min);
            if d < 0.05 {
                out.push((i, j, d));
            }
        }
    }
    out
}

pub fn run(sc: &sim::Scene, mem: &Path, objs: &[(u64, [f64; 3], [f64; 3], Value)], floor_z: f64, dets: Option<&Path>) -> Value {
    let tr = Truth::new(sc);
    let recs: Vec<(usize, Vec<f64>)> = objs
        .iter()
        .enumerate()
        .filter_map(|(k, o)| Some((k, tr.count(&shapecheck::read_ply(&mem.join(o.3["points"]["path"].as_str()?), floor_z)?))))
        .collect();
    let total: Vec<f64> = (0..tr.n).map(|i| recs.iter().map(|r| r.1[i]).sum()).collect();
    let holds = |r: &[f64], i: usize| total[i] >= MIN_PTS && r[i] >= HOLD * total[i];
    // 기록마다 가장 많은 물체, 물체마다 제 기록 수
    let own: Vec<usize> = recs.iter().map(|r| top(&r.1)).collect();
    let n_own: Vec<usize> = (0..tr.n).map(|i| own.iter().filter(|&&o| o == i).count()).collect();
    let short = |i: usize| format!("{}@{:.0},{:.0}", &sc.objs[i].name[..sc.objs[i].name.len().min(14)], sc.objs[i].center[0] * 1e3, sc.objs[i].center[1] * 1e3);
    let gap = gaps(sc);
    let touch: Vec<&(usize, usize, f32)> = gap.iter().filter(|g| g.2 <= TOUCH_M).collect();
    let why = dets.and_then(|p| causes(p, &tr, floor_z));
    let mut merged = vec![];
    for (k, r) in &recs {
        for i in 0..tr.n {
            for j in i + 1..tr.n {
                if !(holds(r, i) && holds(r, j)) {
                    continue;
                }
                let o = &objs[*k];
                // 합쳐진 상자를 두 물체 각각에 견줌: 가운데가 얼마나 떨어졌고 긴 변이 몇 배인가
                let off = |t: usize| (sc.objs[t].center[0] - o.1[0]).hypot(sc.objs[t].center[1] - o.1[1]) * 1e3;
                let grow = |t: usize| o.2[0].max(o.2[1]) / sc.objs[t].extent[0].max(sc.objs[t].extent[1]);
                let area = |t: usize| o.2[0] * o.2[1] / (sc.objs[t].extent[0] * sc.objs[t].extent[1]);
                let g = gap.iter().find(|g| (g.0, g.1) == (i, j)).map(|g| g.2 as f64 * 1e3);
                let minor = if r[i] < r[j] { i } else { j };
                merged.push(json!({"id": o.0, "a": short(i), "b": short(j), "gap_mm": g, "touching": g.is_some_and(|g| g <= TOUCH_M as f64 * 1e3),
                    "off_mm": [off(i), off(j)], "long_side_x": [grow(i), grow(j)], "area_x": [area(i), area(j)],
                    "why": why.as_ref().map(|w| w.why(o.0, minor))}));
            }
        }
    }
    let missing: Vec<Value> = (0..tr.n)
        .filter(|&i| n_own[i] == 0)
        .map(|i| {
            let inside = recs.iter().find(|r| holds(&r.1, i)).map(|r| (objs[r.0].0, short(own[recs.iter().position(|q| q.0 == r.0).unwrap()].min(tr.n - 1))));
            let kind = if inside.is_some() { "merged" } else if total[i] < MIN_PTS { "unseen" } else { "spread" };
            json!({"object": short(i), "kind": kind, "in": inside, "points": total[i], "masks": why.as_ref().map(|w| w.masks[i])})
        })
        .collect();
    let split: Vec<Value> = (0..tr.n).filter(|&i| n_own[i] > 1).map(|i| json!({"object": short(i), "records": recs.iter().zip(&own).filter(|(_, o)| **o == i).map(|(r, _)| (objs[r.0].0, r.1[i])).collect::<Vec<_>>()})).collect();
    let ghosts: Vec<u64> = recs.iter().zip(&own).filter(|(_, o)| **o == tr.n).map(|(r, _)| objs[r.0].0).collect();
    // 제 기록의 섞임: 다른 진짜 물체의 점 몫
    let foreign: Vec<f64> = recs.iter().zip(&own).filter(|(_, o)| **o < tr.n).map(|(r, o)| { let s: f64 = r.1[..tr.n].iter().sum(); 1.0 - r.1[*o] / s.max(1.0) }).collect();
    json!({
        "touching_pairs": touch.len(), "touching_merged": merged.iter().filter(|m| m["touching"] == true).count(), "merged_pairs": merged.len(),
        "touching": touch.iter().map(|g| json!([short(g.0), short(g.1), g.2 * 1e3])).collect::<Vec<_>>(),
        "missing": missing.len(), "split_extra": n_own.iter().map(|n| n.saturating_sub(1)).sum::<usize>(), "ghosts": ghosts.len(), "records": recs.len(),
        "mixed": foreign.iter().filter(|&&f| f > 0.1).count(),
        "merged": merged, "missing_objects": missing, "split": split, "ghost_ids": ghosts,
        "merges": why.as_ref().map(|w| w.merges.iter().map(|w| json!([w.0, w.1, w.2, short(w.3), short(w.4)])).collect::<Vec<_>>()),
        "wrong_merges": why.as_ref().map(|w| w.merges.iter().filter(|w| w.3 != w.4).count()),
        "cuts": why.as_ref().map(|w| w.cuts.iter().map(|w| json!([w.0, w.1, w.2, short(w.3), short(w.4)])).collect::<Vec<_>>()),
        "wrong_attach": why.as_ref().map(|w| w.attach),
        "masks": why.as_ref().map(|w| (0..tr.n).map(|i| json!([short(i), w.masks[i]])).collect::<Vec<_>>()),
    })
}

/// 검출 기록에서 센 것: 물체마다 [제 물체만 덮은 마스크, 다른 물체와 함께 덮은 마스크], 기록 × 물체마다 점이 들어온 길
struct Causes {
    masks: Vec<[u32; 2]>,
    /// (기록, 물체) → [제 기록에 바로, mask, attach, merge] 점 수
    way: HashMap<(u64, usize), [f64; 4]>,
    /// 두 기록을 합친 일: (장면, 남은 기록, 없어진 기록, 두 기록의 물체)
    merges: Vec<(u64, u64, u64, usize, usize)>,
    /// 기록을 둘로 가른 일: (장면, 옛 기록, 새 기록, 두 기록의 물체)
    cuts: Vec<(u64, u64, u64, usize, usize)>,
    /// 물체가 다른 기록에 붙은 마스크 · 한 물체만 덮은 마스크 수
    attach: [u32; 2],
}

impl Causes {
    fn why(&self, id: u64, t: usize) -> Value {
        let w = self.way.get(&(id, t)).copied().unwrap_or_default();
        let s: f64 = w.iter().sum::<f64>().max(1.0);
        json!({"clean": w[0] / s, "mask": w[1] / s, "attach": w[2] / s, "merge": w[3] / s})
    }
}

fn causes(p: &Path, tr: &Truth, floor_z: f64) -> Option<Causes> {
    let mut c = Causes { masks: vec![[0; 2]; tr.n], way: HashMap::new(), merges: vec![], cuts: vec![], attach: [0; 2] };
    let major = |way: &HashMap<(u64, usize), [f64; 4]>, id: u64| (0..tr.n).map(|t| (t, way.get(&(id, t)).map_or(0.0, |w| w.iter().sum::<f64>()))).filter(|x| x.1 > 0.0).max_by(|a, b| a.1.total_cmp(&b.1)).map(|x| x.0);
    for l in std::fs::read_to_string(p).ok()?.lines() {
        let Ok(v) = serde_json::from_str::<Value>(l) else { continue };
        if let Some(m) = v["merge"].as_array() {
            let (to, from) = (m[0].as_u64()?, m[1].as_u64()?);
            let (a, b) = (major(&c.way, to), major(&c.way, from));
            let same = a == b;
            if let (Some(a), Some(b)) = (a, b) {
                c.merges.push((v["seg"].as_u64().unwrap_or(0), to, from, a, b));
            }
            for t in 0..tr.n {
                if let Some(w) = c.way.remove(&(from, t)) {
                    let e = c.way.entry((to, t)).or_default();
                    if same {
                        (0..4).for_each(|k| e[k] += w[k]);
                    } else {
                        e[3] += w.iter().sum::<f64>();
                    }
                }
            }
            continue;
        }
        let Some(q) = v["pts"].as_array() else { continue };
        let q: Vec<[f32; 3]> = q.chunks_exact(3).map(|c| [0, 1, 2].map(|k| c[k].as_f64().unwrap_or(0.0) as f32 / 1000.0 + if k == 2 { floor_z as f32 } else { 0.0 })).collect();
        let n = tr.count(&q);
        let s: f64 = n[..tr.n].iter().sum();
        if s < 0.5 * q.len() as f64 {
            continue; // 책상 · 유령
        }
        // 기록을 둘로 가름: 새 기록의 점이 가장 많은 물체의 몫이 옮겨 감
        if let Some(m) = v["cut"].as_array() {
            let (from, to, t) = (m[0].as_u64()?, m[1].as_u64()?, top(&n[..tr.n]));
            c.cuts.push((v["seg"].as_u64().unwrap_or(0), from, to, major(&c.way, from).unwrap_or(t), t));
            if let Some(w) = c.way.remove(&(from, t)) {
                c.way.insert((to, t), w);
            }
            continue;
        }
        let Some(id) = v["id"].as_u64() else { continue };
        let on: Vec<usize> = (0..tr.n).filter(|&t| n[t] >= SPAN * s).collect();
        let span = on.len() > 1;
        on.iter().for_each(|&t| c.masks[t][span as usize] += 1);
        let was = major(&c.way, id);
        if !span {
            c.attach[0] += was.is_some_and(|w| w != on[0]) as u32;
            c.attach[1] += 1;
        }
        let k = v["n"].as_f64().unwrap_or(1.0) / q.len() as f64;
        for t in on {
            let way = if span { 1 } else if was.is_some_and(|w| w != t) { 2 } else { 0 };
            c.way.entry((id, t)).or_default()[way] += n[t] * k;
        }
    }
    Some(c)
}

pub fn print(j: &Value) {
    let n = |k: &str| j[k].as_u64().unwrap_or(0);
    println!("나눔: 닿은 짝 {} 가운데 합쳐짐 {} · 모든 합쳐진 짝 {} · 제 기록 없는 물체 {} · 나뉜 조각 {} · 유령 {} · 섞인 기록 {} / {}",
        n("touching_pairs"), n("touching_merged"), n("merged_pairs"), n("missing"), n("split_extra"), n("ghosts"), n("mixed"), n("records"));
    if j["wrong_attach"].is_array() {
        println!("  까닭: 다른 물체의 두 기록을 합침 {} / {} 번 · 다른 물체 기록에 붙은 마스크 {} / {}", j["wrong_merges"], j["merges"].as_array().map_or(0, |a| a.len()), j["wrong_attach"][0], j["wrong_attach"][1]);
    }
    let f = |v: &Value| v.as_f64().map_or("-".into(), |x| format!("{x:.1}"));
    for m in j["merged"].as_array().into_iter().flatten() {
        println!("  합쳐짐 #{} {} + {}: 틈 {} mm · 가운데 어긋남 {}/{} mm · 긴 변 {}/{} 배{}", m["id"], m["a"].as_str().unwrap_or(""), m["b"].as_str().unwrap_or(""), f(&m["gap_mm"]),
            f(&m["off_mm"][0]), f(&m["off_mm"][1]), f(&m["long_side_x"][0]), f(&m["long_side_x"][1]),
            if m["why"].is_object() { format!(" · 길 mask {} attach {} merge {}", f(&m["why"]["mask"]), f(&m["why"]["attach"]), f(&m["why"]["merge"])) } else { String::new() });
    }
    for m in j["missing_objects"].as_array().into_iter().flatten() {
        println!("  제 기록 없음 {}: {} (점 {}, 기록 {}, 마스크 혼자/함께 {})", m["object"].as_str().unwrap_or(""), m["kind"].as_str().unwrap_or(""), m["points"], m["in"], m["masks"]);
    }
    for m in j["split"].as_array().into_iter().flatten() {
        println!("  나뉨 {}: {}", m["object"].as_str().unwrap_or(""), m["records"]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// 점마다 가까운 물체를 세고, 어느 물체에도 멀면 끝 칸
    #[test]
    fn points_go_to_the_nearest_true_object() {
        let line = |x: f32| (0..50).map(move |i| [x, i as f32 * 0.002, 0.0]);
        let pts: Vec<[f32; 3]> = line(0.0).chain(line(0.05)).collect();
        let t = Truth { grid: Grid::new(&pts, 0.005), of: (0..100).map(|i| i / 50).collect(), n: 2 };
        assert_eq!(t.count(&[[0.004, 0.02, 0.0], [0.046, 0.02, 0.0], [0.047, 0.03, 0.0], [0.2, 0.0, 0.0]]), vec![1.0, 2.0, 1.0]);
        assert_eq!((top(&[1.0, 2.0, 1.0]), top(&[3.0, 3.0])), (1, 0));
    }
}
