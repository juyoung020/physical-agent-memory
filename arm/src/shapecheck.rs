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
    Some(j)
}
