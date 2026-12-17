//! 완성 모양 평가(시뮬): 짝지은 기억 물체마다 진짜 메쉬 표면(넓이에 고르게 20,000 점)을 기억의 관측 점(`O<id>_points.ply`)과
//! 완성 점(`O<id>_shape.ply`)에 견준다.
//! - 가려진 부분 = 관측 점에서 HID_M 넘게 떨어진 진짜 표면 점(어느 시점에서도 못 본 면: 뒷면 · 밑 · 가려진 옆).
//! - 기준(관측 점만): 가려진 진짜 점 → 관측 점 평균 거리.
//! - 완성: (가려진 진짜 점 → 관측 점 ∪ 완성 점 평균 거리, 관측 점에서 5 mm 넘게 떨어진 완성 점 → 진짜 표면 평균 거리)의 평균
//!   (shape-complete eval 의 가려진 부분 CD 와 같은 식).
use crate::sim;
use infer::nn::Grid;
use std::path::Path;

/// 관측 점에서 이만큼 넘게 떨어진 진짜 표면을 가려진 부분으로(m)
const HID_M: f32 = 0.006;
/// 완성 점 가운데 관측 점에서 이만큼 넘게 떨어진 것을 채운 점으로(m)
const NEW_M: f32 = 0.005;
const GT_N: usize = 20000;

/// PLY(f32 xyz + u8 rgb) 점, 기억 좌표 z 를 바닥 원점만큼 되돌림
pub fn read_ply(p: &Path, floor_z: f64) -> Option<Vec<[f32; 3]>> {
    let b = std::fs::read(p).ok()?;
    let h = b.windows(11).position(|w| w == b"end_header\n").map(|i| i + 11)?;
    let n = String::from_utf8_lossy(&b[..h]).lines().find_map(|l| l.strip_prefix("element vertex ").and_then(|x| x.trim().parse::<usize>().ok())).unwrap_or(0);
    let mut v = Vec::with_capacity(n);
    for i in 0..n {
        let o = h + 15 * i;
        if o + 15 > b.len() {
            break;
        }
        let f = |k: usize| f32::from_le_bytes(b[o + 4 * k..o + 4 * k + 4].try_into().unwrap());
        v.push([f(0), f(1), f(2) + floor_z as f32]);
    }
    Some(v)
}

/// 메쉬 표면 점(넓이에 고르게, 정해진 씨앗)
fn surface(o: &sim::MeshObj, n: usize) -> Vec<[f32; 3]> {
    let tris: Vec<[[f64; 3]; 3]> = o.triangles().copied().collect();
    let area = |t: &[[f64; 3]; 3]| {
        let (a, b) = ([0, 1, 2].map(|k| t[1][k] - t[0][k]), [0, 1, 2].map(|k| t[2][k] - t[0][k]));
        let c = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        0.5 * (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt()
    };
    let mut cum = Vec::with_capacity(tris.len());
    let mut s = 0.0;
    for t in &tris {
        s += area(t);
        cum.push(s);
    }
    let mut r = 0x2545_F491_4F6C_DD1Du64;
    let mut rnd = || {
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        (r >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut out = Vec::with_capacity(n);
    if tris.is_empty() || s <= 0.0 {
        return out;
    }
    for _ in 0..n {
        let x = rnd() * s;
        let i = cum.partition_point(|&c| c < x).min(tris.len() - 1);
        let t = &tris[i];
        let (r1, r2) = (rnd().sqrt(), rnd());
        let p = [0, 1, 2].map(|k| t[0][k] * (1.0 - r1) + t[1][k] * (r1 * (1.0 - r2)) + t[2][k] * (r1 * r2));
        out.push(p.map(|v| v as f32));
    }
    out
}

/// 물체 하나 평가: (가려진 몫, 기준 mm, 완성 mm). 관측 점 파일이 없으면 None, 완성 점이 없으면 완성 mm 도 None
pub fn eval(o: &sim::MeshObj, mem: &Path, vo: &serde_json::Value, floor_z: f64) -> Option<serde_json::Value> {
    let obs = read_ply(&mem.join(vo["points"]["path"].as_str()?), floor_z)?;
    if obs.len() < 10 {
        return None;
    }
    let gt = surface(o, GT_N);
    let go = Grid::new(&obs, 0.005);
    let d_obs: Vec<f32> = gt.iter().map(|p| go.nearest(p).map_or(f32::MAX, |x| x.1)).collect();
    let hid: Vec<usize> = (0..gt.len()).filter(|&i| d_obs[i] > HID_M).collect();
    let mean = |v: &[f32]| v.iter().map(|&x| x as f64).sum::<f64>() / v.len().max(1) as f64 * 1000.0;
    let base = mean(&hid.iter().map(|&i| d_obs[i]).collect::<Vec<_>>());
    let mut j = serde_json::json!({"hidden_frac": hid.len() as f64 / gt.len().max(1) as f64, "hid_obs_mm": base});
    if let Some(sh) = vo["shape"]["path"].as_str().and_then(|p| read_ply(&mem.join(p), floor_z)) {
        let all: Vec<[f32; 3]> = obs.iter().chain(sh.iter()).copied().collect();
        let ga = Grid::new(&all, 0.005);
        let comp = mean(&hid.iter().map(|&i| ga.nearest(&gt[i]).map_or(0.0, |x| x.1)).collect::<Vec<_>>());
        let gg = Grid::new(&gt, 0.005);
        let newp: Vec<f32> = sh.iter().filter(|p| go.nearest(p).is_some_and(|x| x.1 > NEW_M)).map(|p| gg.nearest(p).map_or(0.0, |x| x.1)).collect();
        let acc = if newp.is_empty() { comp } else { mean(&newp) };
        j["hid_shape_mm"] = serde_json::json!(0.5 * (comp + acc));
        j["hid_comp_mm"] = serde_json::json!(comp);
        j["hid_acc_mm"] = serde_json::json!(acc);
        j["shape_ms"] = vo["shape"]["ms"].clone();
    }
    // 겉면 전체(물체를 무엇으로 그리나): 관측 점 · 관측 점 + 완성 점 · 메시 면 점 → 진짜 표면
    let gg = Grid::new(&gt, 0.005);
    let sh = vo["shape"]["path"].as_str().and_then(|p| read_ply(&mem.join(p), floor_z));
    let mut both = obs.clone();
    both.extend(sh.iter().flatten().copied());
    j["surf_obs"] = surf(&obs, &gt, &gg);
    j["surf_both"] = surf(&both, &gt, &gg);
    let mesh = match std::env::var("PAM_MESHX").ok() {
        // 실험: 기억 파일(관측 점 · 완성 점)로 메시를 다시 짬
        Some(x) => {
            let op = infer::mesh::Opts::parse(&x);
            let shape_on = !x.split(',').any(|k| k == "noshape");
            let ob: Vec<([f32; 3], [u8; 3])> = obs.iter().map(|p| (*p, [128, 128, 128])).collect();
            let t0 = std::time::Instant::now();
            let m = infer::mesh::build_with(if shape_on { sh.as_deref() } else { None }, &ob, Some(kin::DESK_Z as f32), &op);
            j["mesh_ms"] = serde_json::json!(t0.elapsed().as_secs_f64() * 1e3);
            m
        }
        // 기억의 메시 파일: z 를 바닥 원점만큼 되돌림
        None => vo["mesh"]["path"].as_str().and_then(|p| std::fs::read(mem.join(p)).ok()).and_then(|b| infer::mesh::read_ply(&b)).map(|mut m| {
            for v in &mut m.v {
                v[2] += floor_z as f32;
            }
            m
        }),
    };
    if let Some(m) = mesh.filter(|m| !m.t.is_empty()) {
        let ms = infer::mesh::sample(&m, GT_N);
        j["surf_mesh"] = surf(&ms, &gt, &gg);
        // 가려진 부분 CD(완성 모양과 같은 식): 가려진 진짜 점 → 관측 점 ∪ 메시, 관측에서 먼 메시 점 → 진짜 표면
        let all: Vec<[f32; 3]> = obs.iter().chain(ms.iter()).copied().collect();
        let ga = Grid::new(&all, 0.005);
        let comp = mean(&hid.iter().map(|&i| ga.nearest(&gt[i]).map_or(0.0, |x| x.1)).collect::<Vec<_>>());
        let newp: Vec<f32> = ms.iter().filter(|p| go.nearest(p).is_some_and(|x| x.1 > NEW_M)).map(|p| gg.nearest(p).map_or(0.0, |x| x.1)).collect();
        let acc = if newp.is_empty() { comp } else { mean(&newp) };
        j["hid_mesh_mm"] = serde_json::json!(0.5 * (comp + acc));
        // 크기(긴 변 · 짧은 변 · 높이, mm): 메시 면 점과 진짜 표면 점을 같은 식으로
        if o.center[2] - o.extent[2] / 2.0 < kin::DESK_Z + 0.01 {
            j["dims_mesh_mm"] = serde_json::json!(dims(&ms));
            j["dims_true_mm"] = serde_json::json!(dims(&gt));
        }
    }
    Some(j)
}

/// 크기: 가로 주축(PCA)으로 돌려 1–99 % 폭 두 개(긴 · 짧은) + 책상에서 99 % 높이(mm)
pub fn dims(p: &[[f32; 3]]) -> [f64; 3] {
    let p: Vec<[f64; 3]> = p.iter().map(|q| q.map(|x| x as f64)).filter(|q| q[2] > kin::DESK_Z + 0.004).collect();
    if p.len() < 30 {
        return [0.0; 3];
    }
    let n = p.len() as f64;
    let (mx, my) = (p.iter().map(|q| q[0]).sum::<f64>() / n, p.iter().map(|q| q[1]).sum::<f64>() / n);
    let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
    for q in &p {
        let (dx, dy) = (q[0] - mx, q[1] - my);
        (sxx, syy, sxy) = (sxx + dx * dx, syy + dy * dy, sxy + dx * dy);
    }
    let yaw = 0.5 * (2.0 * sxy).atan2(sxx - syy);
    let (s, c) = yaw.sin_cos();
    let pc = |mut v: Vec<f64>, f: f64| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[((v.len() - 1) as f64 * f).round() as usize]
    };
    let us: Vec<f64> = p.iter().map(|q| c * q[0] + s * q[1]).collect();
    let vs: Vec<f64> = p.iter().map(|q| -s * q[0] + c * q[1]).collect();
    let zs: Vec<f64> = p.iter().map(|q| q[2]).collect();
    let (a, b) = (pc(us.clone(), 0.99) - pc(us, 0.01), pc(vs.clone(), 0.99) - pc(vs, 0.01));
    [a.max(b) * 1e3, a.min(b) * 1e3, (pc(zs, 0.99) - kin::DESK_Z) * 1e3].map(|x| x.round())
}

/// 겉면 맞음: acc = 그린 점 → 진짜 표면 평균(mm), comp = 진짜 표면 → 그린 점 평균(mm), f5 = 5 mm 안 F 점수
fn surf(rep: &[[f32; 3]], gt: &[[f32; 3]], gg: &Grid) -> serde_json::Value {
    if rep.is_empty() {
        return serde_json::Value::Null;
    }
    let gr = Grid::new(rep, 0.005);
    let a: Vec<f32> = rep.iter().map(|p| gg.nearest(p).map_or(0.05, |x| x.1)).collect();
    let c: Vec<f32> = gt.iter().map(|p| gr.nearest(p).map_or(0.05, |x| x.1)).collect();
    let mean = |v: &[f32]| v.iter().map(|&x| x as f64).sum::<f64>() / v.len() as f64 * 1000.0;
    let frac = |v: &[f32]| v.iter().filter(|&&x| x <= 0.005).count() as f64 / v.len() as f64;
    let (p, r) = (frac(&a), frac(&c));
    serde_json::json!({"acc": mean(&a), "comp": mean(&c), "f5": if p + r > 0.0 { 2.0 * p * r / (p + r) } else { 0.0 }})
}
