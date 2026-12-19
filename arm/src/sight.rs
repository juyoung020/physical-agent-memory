//! 정답 물체가 화면에 든 때와 기억에 등록된 때(`sight.json` · 등록 지연).
//!
//! `pam-arm scan` 이 장면을 그릴 때 장마다 책상 위 정답 물체(놓인 자리 하나 = 한 차례: 옮기거나 놓으면 새 차례)의 보이는 화소를 센다:
//! 정답 깊이 화소를 세계 점으로 되돌려 그 물체 상자(5 mm 넓힘, 책상 위 3 mm 보다 높음) 안이면 그 물체 화소(가려진 쪽은 깊이에 없으니 저절로 빠짐).
//! 화면의 1 %(MIN_PX) 이상이 0.5 초(CLEAR_RUN 장) 잇달아 보인 첫 장이 "뚜렷이 보임". 결과는 스트림 폴더와 두 기억 폴더의 `sight.json`.
//! `pam-arm bench` 는 기억의 물체 사건(`events.jsonl`, 생김 · 자리 · 크기 바뀜)을 시각 순으로 먹여, 차례마다 뚜렷이 보인 뒤
//! 그 차례 안에서 맞는 기억 물체(살아 있고, 가운데가 3 cm 안 · 정답 바닥 자리 안이거나 상자 IoU 0.25 이상)가 차례 끝까지 줄곧 있게 된 때까지의 초를 잰다.
use crate::act::Obj;
use crate::objbench;
use crate::sim::MeshObj;
use serde_json::{json, Value};
use std::path::Path;

/// 뚜렷이 보임: 화면(640 × 480)의 1 %
pub const MIN_PX: u32 = 3072;
/// 뚜렷이 보임: MIN_PX 이상이 잇달아 이만큼(장, 0.5 초). 훑기 끝에서 몇 장 스친 가장자리는 뚜렷이 본 것이 아님
pub const CLEAR_RUN: usize = 5;
/// 장 하나의 스트림 시각(초)
pub const DT: f64 = 0.1;
/// 등록으로 보는 가운데 거리(m) · 상자 IoU
pub const REG_M: f64 = 0.03;
pub const REG_IOU: f64 = 0.25;
/// 같은 자리로 잇는 가운데 거리(m): 장마다 옮김 변환이 같으면 0
const SAME_M: f64 = 0.01;
/// 물체 상자를 넓히는 여유(m) · 책상 위 화소 문턱(m)
const PAD: f64 = 0.005;
const ABOVE: f64 = 0.003;

/// 물체 하나가 한 자리에 놓인 차례
pub struct Inst {
    pub name: String,
    pub b: Obj,
    /// 놓인 자리(메시 축 정렬 가운데를 옮긴 곳, 차례 잇기용)
    pub at: [f64; 2],
    pub from: usize,
    pub until: usize,
    /// 장마다 보인 화소(from 부터)
    pub px: Vec<u32>,
}

impl Inst {
    /// 뚜렷이 보인 첫 장(CLEAR_RUN 장 잇달아 MIN_PX 이상인 첫 묶음의 첫 장)
    pub fn first_clear(&self) -> Option<usize> {
        self.px.windows(CLEAR_RUN).position(|w| w.iter().all(|&p| p >= MIN_PX)).map(|i| self.from + i)
    }
    pub fn max_px(&self) -> u32 {
        self.px.iter().copied().max().unwrap_or(0)
    }
}

#[derive(Default)]
pub struct Sight {
    pub insts: Vec<Inst>,
}

/// 옮김 변환(행 우선 3 × 3 + 이동) 적용
fn xf(t: &Option<[f64; 12]>, v: kin::V3) -> kin::V3 {
    match t {
        None => v,
        Some(m) => [0, 1, 2].map(|r| m[3 * r] * v[0] + m[3 * r + 1] * v[1] + m[3 * r + 2] * v[2] + m[9 + r]),
    }
}

impl Sight {
    /// 장 k: objs = 책상 위 물체(메시, 놓인 자리 변환), cam · intr = 그린 카메라, depth = 정답 깊이(mm, 집게 지운 뒤)
    pub fn frame(&mut self, k: usize, objs: &[(&MeshObj, Option<[f64; 12]>)], cam: &kin::Pose, intr: &kin::Intr, depth: &[u16]) {
        // 이번 장의 차례(앞 장에서 같은 자리에 있던 것은 잇고, 새 자리는 새 차례)
        let mut act = vec![];
        for (m, t) in objs {
            let c = xf(t, m.center);
            let hit = self.insts.iter().position(|s| s.name == m.name && s.until + 1 == k && (s.at[0] - c[0]).hypot(s.at[1] - c[1]) < SAME_M);
            let i = match hit {
                Some(i) => i,
                None => {
                    let v: Vec<kin::V3> = m.vertices().map(|p| xf(t, p)).collect();
                    let base = Obj { id: self.insts.len() as u64, name: m.name.clone(), state: "truth".into(), last_seen: 0.0, n_obs: 0, moved_from: None, c: [c[0], c[1]], yaw: 0.0, len: m.extent[0], wid: m.extent[1], top: c[2] + m.extent[2] / 2.0, bottom: c[2] - m.extent[2] / 2.0, n_pts: 0, from_mesh: false };
                    self.insts.push(Inst { name: m.name.clone(), b: objbench::mesh_box(&base, &v), at: [c[0], c[1]], from: k, until: k, px: vec![] });
                    self.insts.len() - 1
                }
            };
            self.insts[i].until = k;
            act.push(i);
        }
        // 화소 세기: 깊이 화소 → 세계 점 → 차례 상자
        let boxes: Vec<([f64; 2], f64, f64, f64, f64, f64)> = act
            .iter()
            .map(|&i| {
                let b = &self.insts[i].b;
                let (s, c) = b.yaw.sin_cos();
                (b.c, c, s, b.len / 2.0 + PAD, b.wid / 2.0 + PAD, b.top + PAD)
            })
            .collect();
        let mut px = vec![0u32; boxes.len()];
        let r = &cam.r;
        let col = |j: usize| [r[0][j], r[1][j], r[2][j]];
        let (c0, c1, c2) = (col(0), col(1), col(2));
        for v in 0..intr.h {
            for u in 0..intr.w {
                let d = depth[v * intr.w + u];
                if d == 0 {
                    continue;
                }
                // OpenCV 카메라 축 = (r 의 열 0, −열 1, −열 2), 깊이 = 광축 거리
                let z = d as f64 / 1000.0;
                let (x, y) = ((u as f64 - intr.cx + 0.5) * z / intr.f, (v as f64 - intr.cy + 0.5) * z / intr.fy);
                let p: kin::V3 = std::array::from_fn(|a| cam.p[a] + c0[a] * x - c1[a] * y - c2[a] * z);
                if p[2] < kin::DESK_Z + ABOVE {
                    continue;
                }
                for (n, (bc, co, si, hu, hv, top)) in boxes.iter().enumerate() {
                    let (dx, dy) = (p[0] - bc[0], p[1] - bc[1]);
                    if p[2] < *top && (co * dx + si * dy).abs() < *hu && (-si * dx + co * dy).abs() < *hv {
                        px[n] += 1;
                    }
                }
            }
        }
        for (n, &i) in act.iter().enumerate() {
            self.insts[i].px.push(px[n]);
        }
    }

    pub fn json(&self, frames: usize) -> Value {
        json!({
            "min_px": MIN_PX, "clear_run": CLEAR_RUN, "dt": DT, "frames": frames,
            "objects": self.insts.iter().map(|s| json!({
                "name": s.name, "from": s.from, "until": s.until, "first_clear": s.first_clear(), "max_px": s.max_px(),
                "box": {"c": s.b.c, "yaw": s.b.yaw, "len": s.b.len, "wid": s.b.wid, "top": s.b.top, "bottom": s.b.bottom},
                "px": s.px,
            })).collect::<Vec<_>>(),
        })
    }

    /// 정답 물체(이름, 상자 가운데)가 어느 차례에서든 뚜렷이 보였나
    pub fn seen(&self, name: &str, c: [f64; 2]) -> bool {
        self.insts.iter().any(|s| s.name == name && (s.b.c[0] - c[0]).hypot(s.b.c[1] - c[1]) < 0.02 && s.first_clear().is_some())
    }
}

/// 기억 폴더의 sight.json(없으면 None). 뚜렷이 보임은 장마다 화소로 다시 센다
pub fn read(mem: &Path) -> Option<Sight> {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(mem.join("sight.json")).ok()?).ok()?;
    let f = |x: &Value| x.as_f64().unwrap_or(0.0);
    let insts = v["objects"]
        .as_array()?
        .iter()
        .map(|o| {
            let b = &o["box"];
            let name = o["name"].as_str().unwrap_or("").to_string();
            let c = [f(&b["c"][0]), f(&b["c"][1])];
            Inst {
                b: Obj { id: 0, name: name.clone(), state: "truth".into(), last_seen: 0.0, n_obs: 0, moved_from: None, c, yaw: f(&b["yaw"]), len: f(&b["len"]), wid: f(&b["wid"]), top: f(&b["top"]), bottom: f(&b["bottom"]), n_pts: 0, from_mesh: false },
                name,
                at: c,
                from: o["from"].as_u64().unwrap_or(0) as usize,
                until: o["until"].as_u64().unwrap_or(0) as usize,
                px: o["px"].as_array().map_or(vec![], |a| a.iter().map(|x| x.as_u64().unwrap_or(0) as u32).collect()),
            }
        })
        .collect();
    Some(Sight { insts })
}

/// 기억 물체(사건으로 쌓은 지금 상태): 살아 있나 · 가운데 · 크기(세계 축)
#[derive(Clone, Copy)]
struct MemObj {
    live: bool,
    pos: kin::V3,
    ext: Option<kin::V3>,
    /// 마지막으로 자리 · 상태가 적힌 시각
    t: f64,
}

fn matches(s: &Inst, o: &MemObj, t0: f64) -> bool {
    // 놓인 뒤에 보고 적은 물체만(새 물체가 덮은 자리의 옛 물체는 그 물체가 아님)
    if !o.live || o.t < t0 - 1e-6 {
        return false;
    }
    let (dx, dy) = (o.pos[0] - s.b.c[0], o.pos[1] - s.b.c[1]);
    if dx.hypot(dy) <= REG_M {
        return true;
    }
    // 기억 가운데가 정답 바닥 자리 안(보인 쪽부터 자라는 큰 물체의 조각도 그 물체에 등록된 것)
    let (si, co) = s.b.yaw.sin_cos();
    if (co * dx + si * dy).abs() <= s.b.len / 2.0 && (-si * dx + co * dy).abs() <= s.b.wid / 2.0 {
        return true;
    }
    o.ext.is_some_and(|e| {
        let m = Obj { c: [o.pos[0], o.pos[1]], yaw: 0.0, len: e[0], wid: e[1], top: o.pos[2] + e[2] / 2.0, bottom: kin::DESK_Z, ..s.b.clone() };
        objbench::box_iou(&s.b, &m) >= REG_IOU
    })
}

fn quant(v: &mut [f64], q: f64) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let k = ((v.len() - 1) as f64 * q).round() as usize;
    Some(v[k])
}

/// 차례마다 등록 지연(초 · 장). 기억 물체 상태는 events.jsonl 을 시각 순으로 먹여 쌓는다
pub fn latency(s: &Sight, mem: &Path) -> Result<Value, String> {
    let p = mem.join("events.jsonl");
    let txt = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    let evs: Vec<Value> = txt.lines().filter_map(|l| serde_json::from_str(l).ok()).collect();
    let v3 = |x: &Value| -> Option<kin::V3> { let a = x.as_array()?; Some([a.first()?.as_f64()?, a.get(1)?.as_f64()?, a.get(2)?.as_f64()?]) };
    // 사건 시각마다 기억 상태(같은 시각 사건을 다 먹인 뒤)
    let mut world: std::collections::BTreeMap<u64, MemObj> = Default::default();
    let mut snaps: Vec<(f64, Vec<(u64, MemObj)>)> = vec![];
    let mut k = 0;
    while k < evs.len() {
        let t = evs[k]["t"].as_f64().unwrap_or(0.0);
        while k < evs.len() && (evs[k]["t"].as_f64().unwrap_or(0.0) - t).abs() < 1e-6 {
            let e = &evs[k];
            k += 1;
            let Some(id) = e["id"].as_u64() else { continue };
            let ev = e["ev"].as_str().unwrap_or("");
            if ev == "forget" {
                world.remove(&id);
                continue;
            }
            let o = world.entry(id).or_insert(MemObj { live: true, pos: [f64::NAN; 3], ext: None, t });
            o.t = t;
            if let Some(p) = v3(&e["pos"]) {
                o.pos = p;
            }
            if let Some(x) = v3(&e["ext"]) {
                o.ext = Some(x);
            }
            match ev {
                "carried" | "gone" => o.live = false,
                "seen" | "held" | "new" | "unconfirmed" => o.live = e["state"].as_str().is_none_or(|st| st != "gone" && st != "carried"),
                _ => {}
            }
        }
        snaps.push((t, world.iter().map(|(i, o)| (*i, *o)).collect()));
    }
    let frame_t = |k: usize| k as f64 * DT;
    // 차례마다 (등록 시각, 기억 id): 차례 안에서 맞는 기억 물체가 그때부터 차례 끝까지 줄곧 있게 된 첫 시각(잠깐 생겼다 지워진 조각은 셈하지 않음)
    let reg: Vec<Option<(f64, u64)>> = s
        .insts
        .iter()
        .map(|st| {
            let (t0, t1) = (frame_t(st.from), frame_t(st.until) + DT / 2.0);
            // 놓인 때의 상태(그 전 마지막 사건 뒤) + 차례 안 사건마다
            let start = snaps.iter().rposition(|(t, _)| *t <= t0 + 1e-6);
            let mut since: Option<(f64, u64)> = None;
            for (t, objs) in start.map_or(&snaps[..0], |i| &snaps[i..i + 1]).iter().chain(snaps.iter().filter(|(t, _)| *t > t0 + 1e-6 && *t <= t1)) {
                match objs.iter().find(|(_, o)| matches(st, o, t0)) {
                    Some((id, _)) => {
                        since.get_or_insert((t.max(t0), *id));
                    }
                    None => since = None,
                }
            }
            since
        })
        .collect();
    let mut rows = vec![];
    let (mut all, mut new) = (vec![], vec![]);
    let (mut n, mut never, mut n_new, mut never_new) = (0, 0, 0, 0);
    for (i, st) in s.insts.iter().enumerate() {
        let Some(fc) = st.first_clear() else {
            rows.push(json!({"name": st.name, "from_s": r1(frame_t(st.from)), "clear_s": null, "max_px": st.max_px()}));
            continue;
        };
        let late = st.from > 0;
        n += 1;
        n_new += late as usize;
        let lat = reg[i].map(|(t, _)| (t - frame_t(fc)).max(0.0));
        match lat {
            Some(l) => {
                all.push(l);
                if late {
                    new.push(l);
                }
            }
            None => {
                never += 1;
                never_new += late as usize;
            }
        }
        rows.push(json!({
            "name": st.name, "from_s": r1(frame_t(st.from)), "clear_s": r1(frame_t(fc)), "until_s": r1(frame_t(st.until)), "max_px": st.max_px(),
            "reg_s": reg[i].map(|r| r1(r.0)), "id": reg[i].map(|r| r.1), "latency_s": lat.map(r1), "latency_frames": lat.map(|l| (l / DT).round() as u64),
        }));
    }
    let q = |v: &mut Vec<f64>, x: f64| quant(v, x).map(r1);
    Ok(json!({
        "rule": format!("clear = first frame of {CLEAR_RUN} frames in a row with >= {MIN_PX} visible truth pixels; registered = from then to the end of the placement a live memory object has its centre within {:.0} cm of the truth centre or inside the truth footprint, or box IoU >= {REG_IOU}", REG_M * 100.0),
        "summary": {"n": n, "median_s": q(&mut all, 0.5), "p90_s": q(&mut all, 0.9), "never": never,
                    "new_n": n_new, "new_median_s": q(&mut new, 0.5), "new_p90_s": q(&mut new, 0.9), "new_never": never_new},
        "objects": rows,
    }))
}

fn r1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

pub fn print(r: &Value) {
    println!("registration (clear in view -> in memory):");
    for o in r["objects"].as_array().into_iter().flatten() {
        let nm: String = o["name"].as_str().unwrap_or("").chars().take(28).collect();
        if o["clear_s"].is_null() {
            println!("  {nm:<28} from {:>5.1} s  never clearly in view (max {} px)", o["from_s"].as_f64().unwrap_or(0.0), o["max_px"]);
            continue;
        }
        let lat = o["latency_s"].as_f64().map_or("never".to_string(), |l| format!("{l:.1} s ({} frames)", o["latency_frames"]));
        println!("  {nm:<28} from {:>5.1} s  clear {:>5.1} s  -> {lat}", o["from_s"].as_f64().unwrap_or(0.0), o["clear_s"].as_f64().unwrap_or(0.0));
    }
    let s = &r["summary"];
    let f = |v: &Value| v.as_f64().map_or("-".to_string(), |x| format!("{x:.1}"));
    println!("  all: {} clear, median {} s, p90 {} s, never {} | appeared mid-session: {}, median {} s, p90 {} s, never {}", s["n"], f(&s["median_s"]), f(&s["p90_s"]), s["never"], s["new_n"], f(&s["new_median_s"]), f(&s["new_p90_s"]), s["new_never"]);
}
