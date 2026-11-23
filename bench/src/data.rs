//! 캐시 · 정답 · 세계(같은 장면을 찍은 사진 묶음) · 시간 모형.

use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;

pub const SCORE_THR: f32 = 0.4;
pub const SUCCESS_M: f64 = 0.02;

#[derive(Clone, Debug)]
pub struct Det {
    pub label: String,
    pub score: f32,
    pub ctr: [f64; 2],
    pub yaw: f64,
    pub len: f64,
    pub wid: f64,
}

#[derive(Clone, Debug)]
pub struct Rec {
    pub src: String,
    pub idx: usize,
    pub jpg: String,
    pub ep: Option<usize>,
    pub gt: Option<[f64; 2]>,
    pub phase: i64,
    pub state: [f64; 6],
    pub cam_p: [f64; 3],
    pub looking: bool,
    pub view: Option<Vec<[f64; 2]>>,
    pub seg_ms: f64,
    pub dets: Vec<Det>,
}

pub fn load_cache(p: &Path) -> Vec<Rec> {
    let t = std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    let f2 = |v: &Value| [v[0].as_f64().unwrap_or(0.0), v[1].as_f64().unwrap_or(0.0)];
    t.lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .map(|v| {
            let mut st = [0.0; 6];
            for i in 0..6 {
                st[i] = v["state"][i].as_f64().unwrap_or(0.0);
            }
            Rec {
                src: v["src"].as_str().unwrap_or("").into(),
                idx: v["idx"].as_u64().unwrap_or(0) as usize,
                jpg: v["jpg"].as_str().unwrap_or("").into(),
                ep: v["ep"].as_u64().map(|x| x as usize),
                gt: v["gt"].as_array().map(|_| f2(&v["gt"])),
                phase: v["phase"].as_i64().unwrap_or(-1),
                state: st,
                cam_p: [v["cam_p"][0].as_f64().unwrap_or(0.0), v["cam_p"][1].as_f64().unwrap_or(0.0), v["cam_p"][2].as_f64().unwrap_or(0.0)],
                looking: v["looking"].as_bool().unwrap_or(false),
                view: v["view"].as_array().map(|a| a.iter().map(f2).collect()),
                seg_ms: v["seg_ms"].as_f64().unwrap_or(0.0),
                dets: v["dets"]
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .map(|d| Det {
                                label: d["label"].as_str().unwrap_or("").into(),
                                score: d["score"].as_f64().unwrap_or(0.0) as f32,
                                ctr: f2(&d["ctr"]),
                                yaw: d["yaw"].as_f64().unwrap_or(0.0),
                                len: d["len"].as_f64().unwrap_or(0.0),
                                wid: d["wid"].as_f64().unwrap_or(0.0),
                            })
                            .collect()
                    })
                    .unwrap_or_default(),
            }
        })
        .collect()
}

pub fn d2(a: [f64; 2], b: [f64; 2]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

/// 점이 볼록(또는 단순) 다각형 안인지, 경계에서 margin(m) 안쪽까지만
pub fn inside(poly: &[[f64; 2]], p: [f64; 2], margin: f64) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut c = false;
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + 1) % n]);
        if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0] {
            c = !c;
        }
    }
    if !c || margin <= 0.0 {
        return c;
    }
    // 모든 변까지 거리가 margin 넘음
    (0..n).all(|i| seg_dist(poly[i], poly[(i + 1) % n], p) >= margin)
}

fn seg_dist(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> f64 {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let l2 = dx * dx + dy * dy;
    let t = if l2 > 0.0 { (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2).clamp(0.0, 1.0) } else { 0.0 };
    d2(p, [a[0] + t * dx, a[1] + t * dy])
}

pub fn centroid(poly: &[[f64; 2]]) -> [f64; 2] {
    let n = poly.len().max(1) as f64;
    [poly.iter().map(|p| p[0]).sum::<f64>() / n, poly.iter().map(|p| p[1]).sum::<f64>() / n]
}

/// 다각형 중심에서 변까지 가장 가까운 거리(보기 확인 반경)
pub fn inradius(poly: &[[f64; 2]]) -> f64 {
    let c = centroid(poly);
    (0..poly.len()).map(|i| seg_dist(poly[i], poly[(i + 1) % poly.len()], c)).fold(f64::INFINITY, f64::min)
}

/// 관절 5 개 거리: 가장 많이 도는 관절(이동 시간), 합(관절 이동량)
pub fn jdist(a: &[f64; 6], b: &[f64; 6]) -> (f64, f64) {
    let mut mx: f64 = 0.0;
    let mut sum = 0.0;
    for k in 0..5 {
        let d = (a[k] - b[k]).abs();
        mx = mx.max(d);
        sum += d;
    }
    (mx, sum)
}

pub fn median(mut v: Vec<f64>) -> f64 {
    v.retain(|x| x.is_finite());
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
}

pub fn pct(mut v: Vec<f64>, p: f64) -> f64 {
    v.retain(|x| x.is_finite());
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() - 1) as f64 * p).round() as usize]
}

/// 결정적 난수(LCG)
pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
    pub fn pick<T: Clone>(&mut self, v: &[T]) -> T {
        v[((self.next() * v.len() as f64) as usize).min(v.len() - 1)].clone()
    }
}

/// 팔 시간 모형: 보기 자세 사이 이동 = 가장 많이 도는 관절 / 순항 속도 + 멈춤, 보기마다 인식 시간
#[derive(Clone, Debug, serde::Serialize)]
pub struct TimeModel {
    pub omega: f64,
    pub settle_s: f64,
    pub percept_s: f64,
}
impl TimeModel {
    pub fn move_s(&self, a: &[f64; 6], b: &[f64; 6]) -> f64 {
        let (mx, _) = jdist(a, b);
        if mx < 1e-6 { 0.0 } else { mx / self.omega + self.settle_s }
    }
}

/// 데모 기록(사람이 아닌 스크립트 정책, 30 Hz)의 실제 관절 속도: 움직이는 단계의 가장 빠른 관절 각속도 중앙값
pub fn measure_omega(demo_root: &Path) -> f64 {
    let mut speeds = vec![];
    let mut eps: Vec<_> = std::fs::read_dir(demo_root).unwrap().flatten().map(|d| d.path()).filter(|p| p.join("meta.json").exists()).collect();
    eps.sort();
    for d in eps {
        let m: Value = serde_json::from_slice(&std::fs::read(d.join("meta.json")).unwrap()).unwrap();
        let fps = m["fps"].as_f64().unwrap_or(30.0);
        let st: Vec<Vec<f64>> = m["state"].as_array().unwrap().iter().map(|s| s.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()).collect();
        for w in st.windows(4) {
            let v = (0..5).map(|k| (w[3][k] - w[0][k]).abs()).fold(0.0, f64::max) * fps / 3.0;
            if v > 0.1 {
                speeds.push(v);
            }
        }
    }
    median(speeds)
}

/// 세계 = 같은 때 같은 장면을 본 사진 묶음(쓸기 하나). 둘러보기 자세 목록 = 책상 칸(1 cm)을 95 % 덮는 최소 탐욕 집합
pub struct World {
    pub name: String,
    pub recs: Vec<Rec>,
    pub survey: Vec<usize>,
    pub cover_cells: usize,
}

pub const ROI: [f64; 4] = [0.05, 0.55, -0.35, 0.35];

pub fn cells(poly: &[[f64; 2]]) -> Vec<(i32, i32)> {
    let mut out = vec![];
    let (x0, x1) = (poly.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min), poly.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max));
    let (y0, y1) = (poly.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min), poly.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max));
    let (x0, x1, y0, y1) = (x0.max(ROI[0]), x1.min(ROI[1]), y0.max(ROI[2]), y1.min(ROI[3]));
    let mut i = (x0 * 100.0).floor() as i32;
    while (i as f64) * 0.01 <= x1 {
        let mut j = (y0 * 100.0).floor() as i32;
        while (j as f64) * 0.01 <= y1 {
            let c = [(i as f64 + 0.5) * 0.01, (j as f64 + 0.5) * 0.01];
            if inside(poly, c, 0.0) {
                out.push((i, j));
            }
            j += 1;
        }
        i += 1;
    }
    out
}

impl World {
    pub fn new(name: &str, recs: Vec<Rec>) -> World {
        let recs: Vec<Rec> = recs.into_iter().filter(|r| r.looking && r.view.is_some()).collect();
        let cs: Vec<std::collections::HashSet<(i32, i32)>> = recs.iter().map(|r| cells(r.view.as_ref().unwrap()).into_iter().collect()).collect();
        let all: std::collections::HashSet<(i32, i32)> = cs.iter().flatten().cloned().collect();
        let target = (all.len() as f64 * 0.95) as usize;
        let mut got: std::collections::HashSet<(i32, i32)> = Default::default();
        let mut survey = vec![];
        while got.len() < target {
            let (bi, bn) = cs.iter().enumerate().map(|(i, c)| (i, c.difference(&got).count())).max_by_key(|x| x.1).unwrap();
            if bn == 0 {
                break;
            }
            survey.push(bi);
            got.extend(cs[bi].iter().cloned());
        }
        World { name: name.into(), recs, survey, cover_cells: all.len() }
    }
}

/// 정답 물체(가짜 정답): 한 세계의 여러 사진에서 같은 이름 검출이 3 cm 안에 모인 무리. 5 장 넘게, 보인 사진(3 장 넘게)의 절반 넘게 검출된 것만
#[derive(Clone, Debug, serde::Serialize)]
pub struct GtObj {
    pub label: String,
    pub pos: [f64; 2],
    pub len: f64,
    pub wid: f64,
    pub support: usize,
    pub visible: usize,
}

pub fn pseudo_gt(w: &World) -> Vec<GtObj> {
    struct Cl {
        label: String,
        pts: Vec<[f64; 2]>,
        lens: Vec<f64>,
        wids: Vec<f64>,
        frames: std::collections::HashSet<usize>,
    }
    let mut all: Vec<(usize, &Det)> = w.recs.iter().enumerate().flat_map(|(i, r)| r.dets.iter().filter(|d| d.score >= SCORE_THR).map(move |d| (i, d))).collect();
    all.sort_by(|a, b| b.1.score.total_cmp(&a.1.score));
    let mut cl: Vec<Cl> = vec![];
    for (fi, d) in all {
        let c = cl.iter_mut().filter(|c| c.label == d.label).map(|c| {
            let m = [median(c.pts.iter().map(|p| p[0]).collect()), median(c.pts.iter().map(|p| p[1]).collect())];
            (d2(m, d.ctr), c)
        }).filter(|x| x.0 < 0.03).min_by(|a, b| a.0.total_cmp(&b.0));
        match c {
            Some((_, c)) => {
                c.pts.push(d.ctr);
                c.lens.push(d.len);
                c.wids.push(d.wid);
                c.frames.insert(fi);
            }
            None => cl.push(Cl { label: d.label.clone(), pts: vec![d.ctr], lens: vec![d.len], wids: vec![d.wid], frames: [fi].into_iter().collect() }),
        }
    }
    let mut out = vec![];
    for c in cl {
        let pos = [median(c.pts.iter().map(|p| p[0]).collect()), median(c.pts.iter().map(|p| p[1]).collect())];
        let visible = w.recs.iter().filter(|r| inside(r.view.as_ref().unwrap(), pos, 0.02)).count();
        let support = c.frames.len();
        if support >= 5 && visible >= 3 && (support as f64) >= 0.5 * visible as f64 {
            out.push(GtObj { label: c.label, pos, len: median(c.lens), wid: median(c.wids), support, visible });
        }
    }
    out
}

/// 질의 결과(pam-bench query): 기억 폴더 → 질의 → 후보(자리 · 이름 · 크기 · 이유)와 시간
#[derive(Clone, Debug)]
pub struct Cand {
    pub id: u32,
    pub name: String,
    pub pos: [f64; 2],
    pub reason: String,
    pub size: [f64; 2],
}
pub struct QueryRes {
    pub ms: f64,
    pub cands: Vec<Cand>,
}
pub fn load_queries(p: &Path) -> HashMap<String, HashMap<String, QueryRes>> {
    let mut out = HashMap::new();
    let Ok(b) = std::fs::read(p) else {
        eprintln!("{}: 없음(기억 질의 없이)", p.display());
        return out;
    };
    let v: Value = serde_json::from_slice(&b).unwrap();
    for (dir, m) in v.as_object().unwrap() {
        let key = Path::new(dir).file_name().unwrap().to_string_lossy().into_owned();
        let mut qs = HashMap::new();
        for (q, r) in m["queries"].as_object().unwrap() {
            let cands = r["result"]["candidates"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .map(|c| Cand {
                            id: c["id"].as_u64().unwrap_or(0) as u32,
                            name: c["name"].as_str().unwrap_or("").into(),
                            pos: [c["x"].as_f64().unwrap_or(0.0), c["y"].as_f64().unwrap_or(0.0)],
                            reason: c["reason"].as_str().unwrap_or("").into(),
                            size: [c["size"][0].as_f64().unwrap_or(0.0), c["size"][1].as_f64().unwrap_or(0.0)],
                        })
                        .collect()
                })
                .unwrap_or_default();
            qs.insert(q.clone(), QueryRes { ms: r["ms"].as_f64().unwrap_or(0.0), cands });
        }
        out.insert(key, qs);
    }
    out
}
