//! `pam-arm bench <장면.txt> <기억 폴더> [--floor-z m]`: 물체 기억 벤치(정답 = 시뮬 장면의 진짜 물체).
//!
//! 정답 · 기억 물체 모두 `pam-arm objects` 와 같은 상자(바닥 가운데 · 주축 방향 · 긴 · 짧은 변 · 밑면 · 윗면, 팔 바탕 좌표)로 놓고
//! - 쌍마다 기울어진 3D 상자 IoU(책상 위 돌린 직사각형 겹침 넓이 × 높이 겹침),
//! - 정답 ↔ 기억 1:1 짝짓기는 IoU 합이 가장 큰 헝가리안,
//! - IoU 0.25 · 0.5 에서 TP · FP · FN · 정밀도 · 재현율 · F1,
//! - 기억의 관측 횟수(`n_obs`, 같으면 `score`)를 믿음 점수로 한 AP(COCO 식 101 점) · IoU 0.25:0.05:0.75 평균 mAP,
//! - 가운데 xy 거리 2 cm · 1 cm 안이면 맞음으로 친 위치 AP,
//! - 짝지은 물체마다 가운데 오차 · 크기 비(기억/정답, %) · 이름 맞음 · 1 cm 칸 모양 IoU(메시 둘 다 있을 때)
//!
//! 를 낸다. 결과는 화면 표와 `<기억 폴더>/bench.json`.
use crate::act::{self, Obj};
use crate::{check, sim};
use serde_json::{Value, json};
use std::path::Path;

/// 개수 · 정밀도 · 재현율을 내는 IoU 문턱
pub const COUNT_IOU: [f64; 2] = [0.25, 0.5];
/// 위치 AP 의 가운데 xy 거리 문턱(m)
pub const POS_M: [f64; 2] = [0.02, 0.01];
/// 모양 IoU 칸(m)
pub const VOX_M: f64 = 0.01;
/// 모양 IoU 칸 한 변을 나누는 세로 광선 수(얇은 벽도 칸에 걸리게)
const VOX_SUB: usize = 4;

/// mAP 문턱: 0.25, 0.30, … 0.75
pub fn map_thresholds() -> Vec<f64> {
    (0..=10).map(|k| 0.25 + 0.05 * k as f64).collect()
}

/// 평균 · 크기 비를 내는 짝의 IoU 문턱(이 아래 짝은 스친 엉뚱한 짝이라 물체 줄에만 남김)
pub const GOOD_IOU: f64 = 0.25;

/// xy 볼록 껍질(반시계, 단조 사슬)
fn hull(p: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut v = p.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v.dedup();
    if v.len() < 3 {
        return v;
    }
    let cross = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    let mut h: Vec<[f64; 2]> = vec![];
    for pass in 0..2 {
        let start = h.len();
        let it: Box<dyn Iterator<Item = &[f64; 2]>> = if pass == 0 { Box::new(v.iter()) } else { Box::new(v.iter().rev()) };
        for &q in it {
            while h.len() >= start + 2 && cross(h[h.len() - 2], h[h.len() - 1], q) <= 0.0 {
                h.pop();
            }
            h.push(q);
        }
        h.pop();
    }
    h
}

/// 메시 꼭짓점을 모두 담는 가장 작은 상자: 바닥 = 볼록 껍질 변마다 돌려 본 가장 작은 넓이의 직사각형(꼭짓점 밀도와 무관),
/// 윗면 = 가장 높은 꼭짓점, 밑면 = 가장 낮은 꼭짓점(책상 아래는 책상). 정답 · 기억 메시에 같은 규칙. 점이 3 개 미만이면 base 그대로
pub fn mesh_box(base: &Obj, pts: &[[f64; 3]]) -> Obj {
    let h = hull(&pts.iter().map(|p| [p[0], p[1]]).collect::<Vec<_>>());
    if h.len() < 3 {
        return base.clone();
    }
    // (넓이, yaw, 가운데, 긴 변, 짧은 변)
    let mut best = (f64::INFINITY, 0.0, [0.0; 2], 0.0, 0.0);
    for i in 0..h.len() {
        let (a, b) = (h[i], h[(i + 1) % h.len()]);
        let yaw = (b[1] - a[1]).atan2(b[0] - a[0]);
        let (s, c) = yaw.sin_cos();
        let (mut u0, mut u1, mut v0, mut v1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
        for p in &h {
            let (u, v) = (c * p[0] + s * p[1], -s * p[0] + c * p[1]);
            (u0, u1, v0, v1) = (u0.min(u), u1.max(u), v0.min(v), v1.max(v));
        }
        let ar = (u1 - u0) * (v1 - v0);
        if ar < best.0 - 1e-12 {
            let (uc, vc) = ((u0 + u1) / 2.0, (v0 + v1) / 2.0);
            let ctr = [c * uc - s * vc, s * uc + c * vc];
            // 긴 변이 주축(yaw)이 되게
            best = if u1 - u0 >= v1 - v0 { (ar, yaw, ctr, u1 - u0, v1 - v0) } else { (ar, yaw + std::f64::consts::FRAC_PI_2, ctr, v1 - v0, u1 - u0) };
        }
    }
    let top = pts.iter().map(|p| p[2]).fold(f64::MIN, f64::max);
    let bottom = pts.iter().map(|p| p[2]).fold(f64::MAX, f64::min).max(kin::DESK_Z);
    Obj { c: best.2, yaw: best.1, len: best.3, wid: best.4, top, bottom, n_pts: pts.len(), ..base.clone() }
}

/// 시뮬 장면의 정답 상자(메시 꼭짓점 전부로 [`mesh_box`])
pub fn truth_boxes(sc: &sim::Scene) -> Vec<Obj> {
    act::load_scene(sc).into_iter().zip(&sc.objs).map(|(b, m)| mesh_box(&b, &m.vertices().collect::<Vec<_>>())).collect()
}

/// 상자 꼭짓점(바닥 직사각형, 반시계)
fn corners(o: &Obj) -> [[f64; 2]; 4] {
    let (s, c) = o.yaw.sin_cos();
    let (a, b) = (o.len / 2.0, o.wid / 2.0);
    [(-a, -b), (a, -b), (a, b), (-a, b)].map(|(u, v)| [o.c[0] + c * u - s * v, o.c[1] + s * u + c * v])
}

/// 다각형 넓이(부호 없음)
fn area(p: &[[f64; 2]]) -> f64 {
    let n = p.len();
    (0..n).map(|i| p[i][0] * p[(i + 1) % n][1] - p[(i + 1) % n][0] * p[i][1]).sum::<f64>().abs() / 2.0
}

/// 볼록 다각형 a 를 볼록 다각형 b(반시계)의 변마다 잘라 겹친 다각형을 낸다(서덜랜드–호지먼)
fn clip(a: &[[f64; 2]], b: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut out = a.to_vec();
    for i in 0..b.len() {
        if out.is_empty() {
            break;
        }
        let (p, q) = (b[i], b[(i + 1) % b.len()]);
        // 변 p→q 의 왼쪽(안쪽)이면 양수
        let side = |x: &[f64; 2]| (q[0] - p[0]) * (x[1] - p[1]) - (q[1] - p[1]) * (x[0] - p[0]);
        let inp = std::mem::take(&mut out);
        for k in 0..inp.len() {
            let (cur, nxt) = (inp[k], inp[(k + 1) % inp.len()]);
            let (sc, sn) = (side(&cur), side(&nxt));
            if sc >= 0.0 {
                out.push(cur);
            }
            if (sc >= 0.0) != (sn >= 0.0) {
                let t = sc / (sc - sn);
                out.push([cur[0] + t * (nxt[0] - cur[0]), cur[1] + t * (nxt[1] - cur[1])]);
            }
        }
    }
    out
}

/// 기울어진 3D 상자 겹침: (교집합 부피, a 부피, b 부피)
fn box_overlap(a: &Obj, b: &Obj) -> (f64, f64, f64) {
    let va = a.len * a.wid * (a.top - a.bottom);
    let vb = b.len * b.wid * (b.top - b.bottom);
    let h = (a.top.min(b.top) - a.bottom.max(b.bottom)).max(0.0);
    let inter = if h > 0.0 { area(&clip(&corners(a), &corners(b))) * h } else { 0.0 };
    (inter, va, vb)
}

/// 기울어진 3D 상자 IoU: 바닥 직사각형 겹침 넓이 × 높이 겹침 / 합집합 부피
pub fn box_iou(a: &Obj, b: &Obj) -> f64 {
    let (inter, va, vb) = box_overlap(a, b);
    let u = va + vb - inter;
    if u > 0.0 { (inter / u).clamp(0.0, 1.0) } else { 0.0 }
}

/// 덮음 · 넘침: 덮음 = 교집합 / 정답 부피(정답을 얼마나 덮었나), 넘침 = 1 − 교집합 / 기억 부피(기억이 정답 밖으로 얼마나 나갔나)
fn cover_spill(inter: f64, vt: f64, vm: f64) -> (f64, f64) {
    let c = if vt > 0.0 { (inter / vt).clamp(0.0, 1.0) } else { 0.0 };
    let s = if vm > 0.0 { (1.0 - inter / vm).clamp(0.0, 1.0) } else { 0.0 };
    (c, s)
}

/// 정답 t · 기억 m 상자의 덮음 · 넘침
pub fn box_cover_spill(t: &Obj, m: &Obj) -> (f64, f64) {
    let (inter, vt, vm) = box_overlap(t, m);
    cover_spill(inter, vt, vm)
}

/// 헝가리안(최소 비용 배정, 정사각으로 채움): 행마다 짝 열(채운 칸에 배정되면 None)
pub fn hungarian(cost: &[Vec<f64>], cols: usize) -> Vec<Option<usize>> {
    let rows = cost.len();
    let n = rows.max(cols);
    if n == 0 {
        return vec![];
    }
    let c = |i: usize, j: usize| if i < rows && j < cols { cost[i][j] } else { 0.0 };
    // 1 부터 세는 퍼텐셜 방식(O(n³))
    let (mut u, mut v) = (vec![0.0; n + 1], vec![0.0; n + 1]);
    let (mut p, mut way) = (vec![0usize; n + 1], vec![0usize; n + 1]);
    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0;
        let mut minv = vec![f64::INFINITY; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[j0] = true;
            let (i0, mut delta, mut j1) = (p[j0], f64::INFINITY, 0);
            for j in 1..=n {
                if !used[j] {
                    let cur = c(i0 - 1, j - 1) - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=n {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }
    let mut out = vec![None; rows];
    for j in 1..=n {
        if p[j] >= 1 && p[j] <= rows && j <= cols {
            out[p[j] - 1] = Some(j - 1);
        }
    }
    out
}

/// AP(COCO 식 101 점 보간). hits = 믿음 높은 차례의 맞음 여부, n_truth = 정답 수. 정답이 없으면 None
pub fn ap(hits: &[bool], n_truth: usize) -> Option<f64> {
    if n_truth == 0 {
        return None;
    }
    let (mut tp, mut rec, mut prec) = (0usize, vec![], vec![]);
    for (k, &h) in hits.iter().enumerate() {
        tp += h as usize;
        rec.push(tp as f64 / n_truth as f64);
        prec.push(tp as f64 / (k + 1) as f64);
    }
    // 정밀도 겉싸개(뒤에서부터 최댓값)
    for k in (0..prec.len().saturating_sub(1)).rev() {
        prec[k] = prec[k].max(prec[k + 1]);
    }
    let s: f64 = (0..=100)
        .map(|r| {
            let r = r as f64 / 100.0;
            rec.iter().position(|&x| x >= r - 1e-12).map_or(0.0, |k| prec[k])
        })
        .sum();
    Some(s / 101.0)
}

/// 믿음 차례대로 정답에 욕심껏 짝짓기(COCO): 기억 k 는 아직 짝 없는 정답 중 good(점수) 이 가장 큰 것. 반환 = 차례마다 맞음
fn greedy_hits(order: &[usize], n_truth: usize, good: impl Fn(usize, usize) -> Option<f64>) -> Vec<bool> {
    let mut taken = vec![false; n_truth];
    order
        .iter()
        .map(|&k| {
            let best = (0..n_truth).filter(|&i| !taken[i]).filter_map(|i| good(i, k).map(|g| (g, i))).max_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            if let Some((_, i)) = best {
                taken[i] = true;
            }
            best.is_some()
        })
        .collect()
}

/// 메시 하나를 세로 광선으로 칸에 채운다(속 = 광선이 면을 지난 횟수의 홀짝). 칸 하나에 VOX_SUB² 광선, 하나라도 지나면 찬 칸
fn voxelize(tris: &[[[f64; 3]; 3]], lo: [f64; 3], dims: [usize; 3]) -> Vec<bool> {
    let [nx, ny, nz] = dims;
    let mut occ = vec![false; nx * ny * nz];
    // 삼각형을 칸 기둥에 나눠 둠
    let mut bins: Vec<Vec<usize>> = vec![vec![]; nx * ny];
    let cell = |x: f64, k: usize, n: usize| (((x - lo[k]) / VOX_M).floor().max(0.0) as usize).min(n - 1);
    for (t, tr) in tris.iter().enumerate() {
        let (x0, x1) = (tr.iter().map(|p| p[0]).fold(f64::MAX, f64::min), tr.iter().map(|p| p[0]).fold(f64::MIN, f64::max));
        let (y0, y1) = (tr.iter().map(|p| p[1]).fold(f64::MAX, f64::min), tr.iter().map(|p| p[1]).fold(f64::MIN, f64::max));
        for ix in cell(x0, 0, nx)..=cell(x1, 0, nx) {
            for iy in cell(y0, 1, ny)..=cell(y1, 1, ny) {
                bins[ix * ny + iy].push(t);
            }
        }
    }
    let step = VOX_M / VOX_SUB as f64;
    let mut zs: Vec<f64> = vec![];
    for ix in 0..nx {
        for iy in 0..ny {
            let b = &bins[ix * ny + iy];
            if b.is_empty() {
                continue;
            }
            for sx in 0..VOX_SUB {
                for sy in 0..VOX_SUB {
                    // 꼭짓점 · 모서리를 정확히 지나지 않게 아주 조금 비낌
                    let x = lo[0] + ix as f64 * VOX_M + (sx as f64 + 0.5) * step + 1.37e-7;
                    let y = lo[1] + iy as f64 * VOX_M + (sy as f64 + 0.5) * step + 2.71e-7;
                    zs.clear();
                    for &t in b {
                        let [a, bb, c] = tris[t];
                        let d = (bb[1] - c[1]) * (a[0] - c[0]) + (c[0] - bb[0]) * (a[1] - c[1]);
                        if d.abs() < 1e-15 {
                            continue;
                        }
                        let w0 = ((bb[1] - c[1]) * (x - c[0]) + (c[0] - bb[0]) * (y - c[1])) / d;
                        let w1 = ((c[1] - a[1]) * (x - c[0]) + (a[0] - c[0]) * (y - c[1])) / d;
                        let w2 = 1.0 - w0 - w1;
                        if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                            zs.push(w0 * a[2] + w1 * bb[2] + w2 * c[2]);
                        }
                    }
                    zs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    zs.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
                    // 홀수 번이면(열린 면) 마지막 하나는 버림
                    for w in zs.chunks_exact(2) {
                        // 칸 경계에 딱 놓인 끝은 안쪽 칸으로
                        let (k0, k1) = (cell(w[0] + 1e-9, 2, nz), cell(w[1] - 1e-9, 2, nz).max(cell(w[0] + 1e-9, 2, nz)));
                        for iz in k0..=k1 {
                            occ[(ix * ny + iy) * nz + iz] = true;
                        }
                    }
                }
            }
        }
    }
    occ
}

/// 1 cm 칸 모양 비교(두 메시의 속을 채운 칸): (IoU, 덮음, 넘침), a = 정답 · b = 기억
pub fn voxel_cmp(a: &[[[f64; 3]; 3]], b: &[[[f64; 3]; 3]]) -> Option<(f64, f64, f64)> {
    if a.is_empty() || b.is_empty() {
        return None;
    }
    let all = a.iter().chain(b).flatten();
    let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
    for p in all {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let dims = [0, 1, 2].map(|k| (((hi[k] - lo[k]) / VOX_M).floor() as usize + 1).min(400));
    let (va, vb) = (voxelize(a, lo, dims), voxelize(b, lo, dims));
    let inter = va.iter().zip(&vb).filter(|(x, y)| **x && **y).count();
    let uni = va.iter().zip(&vb).filter(|(x, y)| **x || **y).count();
    let (nt, nm) = (va.iter().filter(|x| **x).count(), vb.iter().filter(|x| **x).count());
    let (c, s) = cover_spill(inter as f64, nt as f64, nm as f64);
    (uni > 0).then(|| (inter as f64 / uni as f64, c, s))
}

fn r1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}
fn r3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}
fn opt3(x: Option<f64>) -> Value {
    x.map_or(Value::Null, |v| json!(r3(v)))
}
fn pct(m: f64, t: f64) -> f64 {
    if t > 0.0 { (m / t - 1.0) * 100.0 } else { 0.0 }
}

/// 기억 폴더의 물체 메시(id → 삼각형, z 를 바닥 원점만큼 되돌림). 메시가 없으면 빈 것
fn mem_meshes(mem: &Path, view: &Value, floor_z: f64) -> std::collections::HashMap<u64, Vec<[[f64; 3]; 3]>> {
    view["objects"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|o| {
            let m = o["mesh"]["path"].as_str().and_then(|p| std::fs::read(mem.join(p)).ok()).and_then(|b| infer::mesh::read_ply(&b))?;
            let tris = m.t.iter().filter(|t| t.iter().all(|&i| (i as usize) < m.v.len())).map(|t| t.map(|i| { let v = m.v[i as usize]; [v[0] as f64, v[1] as f64, v[2] as f64 + floor_z] })).collect();
            Some((o["id"].as_u64()?, tris))
        })
        .collect()
}

pub fn run(scene: &Path, mem: &Path, floor_z: f64) -> Result<Value, String> {
    let sc = sim::load_scene(scene)?;
    let truth = truth_boxes(&sc);
    let names = check::name_table(scene);
    let vp = mem.join("view.json");
    let view: Value = serde_json::from_str(&std::fs::read_to_string(&vp).map_err(|e| format!("{}: {e}", vp.display()))?).map_err(|e| e.to_string())?;
    let meshes = mem_meshes(mem, &view, floor_z);
    let no_mesh = vec![];
    let mesh_of = |id: u64| meshes.get(&id).unwrap_or(&no_mesh);
    // 기억 상자: 메시가 있으면 정답과 같은 규칙(메시 꼭짓점 전부), 없으면 관측 점(`pam-arm objects` 와 같은 3–97 % 폭)
    let pred: Vec<Obj> = act::load(mem, floor_z)?
        .into_iter()
        .map(|p| {
            let v: Vec<[f64; 3]> = mesh_of(p.id).iter().flatten().copied().collect();
            if v.len() >= 30 { mesh_box(&p, &v) } else { p }
        })
        .collect();
    let (nt, np) = (truth.len(), pred.len());
    let iou: Vec<Vec<f64>> = truth.iter().map(|t| pred.iter().map(|p| box_iou(t, p)).collect()).collect();
    let dxy = |i: usize, k: usize| (truth[i].c[0] - pred[k].c[0]).hypot(truth[i].c[1] - pred[k].c[1]);

    // 1:1 짝(IoU 합 최대), IoU 0 짝은 짝 없음
    let cost: Vec<Vec<f64>> = iou.iter().map(|r| r.iter().map(|x| -x).collect()).collect();
    let pair: Vec<Option<usize>> = hungarian(&cost, np).into_iter().enumerate().map(|(i, k)| k.filter(|&k| iou[i][k] > 0.0)).collect();

    // 화면에 뚜렷이 든 적 있는 정답(스캔이 쓴 sight.json 이 있을 때): 팔이 못 본 물체는 재현율을 따로 셈
    let sight = crate::sight::read(mem);
    let seen: Vec<Option<bool>> = truth.iter().map(|t| sight.as_ref().map(|s| s.seen(&t.name, t.c))).collect();

    // 문턱마다 개수
    let mut counts = serde_json::Map::new();
    for &th in &COUNT_IOU {
        let hit = |i: usize| pair[i].is_some_and(|k| iou[i][k] >= th);
        let tp = (0..nt).filter(|&i| hit(i)).count();
        let (fp, fn_) = (np - tp, nt - tp);
        let p = if np > 0 { tp as f64 / np as f64 } else { 0.0 };
        let r = if nt > 0 { tp as f64 / nt as f64 } else { 0.0 };
        let f1 = if p + r > 0.0 { 2.0 * p * r / (p + r) } else { 0.0 };
        let n_seen = seen.iter().filter(|s| **s == Some(true)).count();
        let r_seen = (sight.is_some() && n_seen > 0).then(|| (0..nt).filter(|&i| seen[i] == Some(true) && hit(i)).count() as f64 / n_seen as f64);
        counts.insert(format!("{th:.2}"), json!({"tp": tp, "fp": fp, "fn": fn_, "precision": r3(p), "recall": r3(r), "f1": r3(f1), "recall_seen": opt3(r_seen)}));
    }

    // AP: 믿음 = 관측 횟수(같으면 감지 점수, 그다음 id)
    let score: Vec<f64> = view["objects"].as_array().map_or(vec![], |a| pred.iter().map(|p| a.iter().find(|o| o["id"].as_u64() == Some(p.id)).and_then(|o| o["score"].as_f64()).unwrap_or(0.0)).collect());
    let mut order: Vec<usize> = (0..np).collect();
    order.sort_by(|&a, &b| pred[b].n_obs.cmp(&pred[a].n_obs).then(score.get(b).partial_cmp(&score.get(a)).unwrap()).then(pred[a].id.cmp(&pred[b].id)));
    let ap_iou = |th: f64| ap(&greedy_hits(&order, nt, |i, k| (iou[i][k] >= th).then_some(iou[i][k])), nt);
    let ths = map_thresholds();
    let aps: Vec<Option<f64>> = ths.iter().map(|&t| ap_iou(t)).collect();
    let map = if nt > 0 { Some(aps.iter().flatten().sum::<f64>() / aps.len() as f64) } else { None };
    let ap_by: serde_json::Map<String, Value> = ths.iter().zip(&aps).map(|(t, a)| (format!("{t:.2}"), opt3(*a))).collect();
    let pos_ap: Vec<Option<f64>> = POS_M.iter().map(|&m| ap(&greedy_hits(&order, nt, |i, k| (dxy(i, k) <= m).then(|| -dxy(i, k))), nt)).collect();

    // 물체마다(짝 모두), 평균은 IoU GOOD_IOU 이상인 짝만
    let mut rows = vec![];
    let (mut s_size, mut s_xy, mut s_z, mut s_iou, mut s_vox, mut n_vox, mut n_good, mut n_m) = (0.0, 0.0, 0.0, 0.0, 0.0, 0usize, 0usize, 0usize);
    let (mut n_named, mut n_right) = (0usize, 0usize);
    let (mut s_cov, mut s_spill, mut s_vcov, mut s_vspill) = (0.0, 0.0, 0.0, 0.0);
    for (i, t) in truth.iter().enumerate() {
        let Some(k) = pair[i] else {
            rows.push(json!({"truth": t.name, "id": null, "seen": seen[i]}));
            continue;
        };
        n_m += 1;
        let p = &pred[k];
        let (ht, hp) = (t.top - t.bottom, p.top - p.bottom);
        let size = [pct(p.len, t.len), pct(p.wid, t.wid), pct(hp, ht), pct(p.len * p.wid * hp, t.len * t.wid * ht)];
        let ez = (p.top + p.bottom) / 2.0 - (t.top + t.bottom) / 2.0;
        let right = names.get(&t.name).map(|ok| ok.contains(&p.name.to_lowercase()));
        if let Some(r) = right {
            n_named += 1;
            n_right += r as usize;
        }
        let tt: Vec<[[f64; 3]; 3]> = sc.objs[i].triangles().copied().collect();
        let vc = voxel_cmp(&tt, mesh_of(p.id));
        let (cov, spill) = box_cover_spill(t, p);
        let good = iou[i][k] >= GOOD_IOU;
        if good {
            if let Some((v, c, sp)) = vc {
                s_vox += v;
                s_vcov += c;
                s_vspill += sp;
                n_vox += 1;
            }
            s_cov += cov;
            s_spill += spill;
            s_size += (size[0].abs() + size[1].abs() + size[2].abs()) / 3.0;
            s_xy += dxy(i, k);
            s_z += ez.abs();
            s_iou += iou[i][k];
            n_good += 1;
        }
        rows.push(json!({
            "truth": t.name, "id": p.id, "name": p.name, "name_ok": right, "n_obs": p.n_obs, "seen": seen[i], "in_means": good,
            "iou": r3(iou[i][k]), "vox_iou": opt3(vc.map(|v| v.0)),
            "cover": r3(cov), "spill": r3(spill), "vox_cover": opt3(vc.map(|v| v.1)), "vox_spill": opt3(vc.map(|v| v.2)),
            "xy_err_mm": r1(dxy(i, k) * 1000.0), "z_err_mm": r1(ez * 1000.0),
            "truth_mm": {"long": r1(t.len * 1000.0), "short": r1(t.wid * 1000.0), "height": r1(ht * 1000.0)},
            "mem_mm": {"long": r1(p.len * 1000.0), "short": r1(p.wid * 1000.0), "height": r1(hp * 1000.0)},
            "size_pct": {"long": r1(size[0]), "short": r1(size[1]), "height": r1(size[2]), "volume": r1(size[3])},
        }));
    }
    let paired: std::collections::HashSet<usize> = pair.iter().flatten().copied().collect();
    let extra: Vec<Value> = (0..np).filter(|k| !paired.contains(k)).map(|k| json!({"id": pred[k].id, "name": pred[k].name, "n_obs": pred[k].n_obs, "center_mm": [r1(pred[k].c[0] * 1000.0), r1(pred[k].c[1] * 1000.0)]})).collect();
    let mean = |s: f64, n: usize| if n > 0 { json!(r3(s / n as f64)) } else { Value::Null };
    let c = |th: &str, k: &str| counts[th][k].clone();
    // 등록 지연: 정답이 화면에 뚜렷이 든 첫 장부터 기억에 맞는 물체가 생길 때까지
    let lat = match &sight {
        Some(s) => crate::sight::latency(s, mem)?,
        None => Value::Null,
    };
    let ls = |k: &str| lat["summary"][k].clone();
    Ok(json!({
        "scene": scene.display().to_string(), "memory": mem.display().to_string(),
        "confidence": "n_obs (frames the object was observed in), ties by detection score",
        "summary": {
            "n_truth": nt, "n_mem": np, "n_paired": n_m, "n_good": n_good,
            "n_unseen": sight.as_ref().map(|_| seen.iter().filter(|s| **s == Some(false)).count()),
            "p25": c("0.25", "precision"), "r25": c("0.25", "recall"), "f1_25": c("0.25", "f1"), "r25_seen": c("0.25", "recall_seen"),
            "p50": c("0.50", "precision"), "r50": c("0.50", "recall"), "f1_50": c("0.50", "f1"),
            "map": opt3(map), "ap25": opt3(aps[0]), "ap50": opt3(aps[5]),
            "pos_ap20": opt3(pos_ap[0]), "pos_ap10": opt3(pos_ap[1]),
            "mean_abs_size_pct": mean(s_size, n_good), "mean_xy_mm": mean(s_xy * 1000.0, n_good), "mean_abs_z_mm": mean(s_z * 1000.0, n_good),
            "mean_iou": mean(s_iou, n_good), "mean_vox_iou": mean(s_vox, n_vox), "n_vox": n_vox,
            "mean_cover": mean(s_cov, n_good), "mean_spill": mean(s_spill, n_good), "mean_vox_cover": mean(s_vcov, n_vox), "mean_vox_spill": mean(s_vspill, n_vox),
            "names_right": n_right, "names_judged": n_named,
            "reg_n": ls("n"), "reg_med_s": ls("median_s"), "reg_p90_s": ls("p90_s"), "reg_never": ls("never"),
            "reg_new_n": ls("new_n"), "reg_new_med_s": ls("new_median_s"), "reg_new_p90_s": ls("new_p90_s"), "reg_new_never": ls("new_never"),
        },
        "counts": counts, "ap": ap_by,
        "objects": rows, "extra_objects": extra,
        "registration": lat,
    }))
}

pub fn print(j: &Value) {
    let s = &j["summary"];
    let f = |v: &Value| v.as_f64().map_or("-".to_string(), |x| format!("{x:.3}"));
    let g = |v: &Value, d: usize| v.as_f64().map_or("-".to_string(), |x| format!("{x:+.*}", d));
    println!("{:<28} {:>3} {:>12} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>7} {:>7} {:>7} {:>7}  name", "truth", "id", "mem name", "IoU", "cover", "spill", "voxIoU", "xy mm", "z mm", "long%", "short%", "height%", "vol%", "n_obs");
    for o in j["objects"].as_array().into_iter().flatten() {
        let t: String = o["truth"].as_str().unwrap_or("").chars().take(28).collect();
        if o["id"].is_null() {
            println!("{t:<28}   - (missed{})", if o["seen"] == Value::Bool(false) { ", never clearly in view" } else { "" });
            continue;
        }
        let sp = &o["size_pct"];
        let nm: String = o["name"].as_str().unwrap_or("").chars().take(12).collect();
        let ok = match o["name_ok"].as_bool() { Some(true) => "ok", Some(false) => "wrong", None => "?" };
        println!(
            "{t:<28} {:>3} {nm:>12} {:>6} {:>6} {:>6} {:>6} {:>6.1} {:>6} {:>6} {:>7} {:>7} {:>7} {:>7}  {ok}",
            o["id"], f(&o["iou"]), f(&o["cover"]), f(&o["spill"]), f(&o["vox_iou"]), o["xy_err_mm"].as_f64().unwrap_or(0.0), g(&o["z_err_mm"], 1), g(&sp["long"], 0), g(&sp["short"], 0), g(&sp["height"], 0), g(&sp["volume"], 0), o["n_obs"]
        );
    }
    for e in j["extra_objects"].as_array().into_iter().flatten() {
        println!("extra (no truth): id {} {} n_obs {} at {}", e["id"], e["name"].as_str().unwrap_or(""), e["n_obs"], e["center_mm"]);
    }
    for th in ["0.25", "0.50"] {
        let c = &j["counts"][th];
        println!("IoU {th}: TP {} FP {} FN {}  P {} R {} F1 {}", c["tp"], c["fp"], c["fn"], f(&c["precision"]), f(&c["recall"]), f(&c["f1"]));
    }
    println!(
        "mAP(0.25:0.75) {}  AP25 {}  AP50 {}  posAP 2cm {}  1cm {}  | paired {}/{} truth ({} with IoU >= 0.25: means over these), {} memory  mean IoU {} (cover {} spill {})  voxIoU {} (cover {} spill {}, {})  |size| {}%  xy {} mm  |z| {} mm  names {}/{}",
        f(&s["map"]), f(&s["ap25"]), f(&s["ap50"]), f(&s["pos_ap20"]), f(&s["pos_ap10"]), s["n_paired"], s["n_truth"], s["n_good"], s["n_mem"], f(&s["mean_iou"]), f(&s["mean_cover"]), f(&s["mean_spill"]), f(&s["mean_vox_iou"]), f(&s["mean_vox_cover"]), f(&s["mean_vox_spill"]), s["n_vox"],
        s["mean_abs_size_pct"].as_f64().map_or("-".into(), |x| format!("{x:.1}")), s["mean_xy_mm"].as_f64().map_or("-".into(), |x| format!("{x:.1}")), s["mean_abs_z_mm"].as_f64().map_or("-".into(), |x| format!("{x:.1}")), s["names_right"], s["names_judged"]
    );
    if !j["registration"].is_null() {
        crate::sight::print(&j["registration"]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bx(c: [f64; 2], yaw: f64, len: f64, wid: f64, bottom: f64, top: f64) -> Obj {
        Obj { id: 0, name: String::new(), state: String::new(), last_seen: 0.0, n_obs: 0, moved_from: None, c, yaw, len, wid, top, bottom, n_pts: 0, from_mesh: false }
    }

    #[test]
    fn iou_identical_disjoint_contained() {
        let a = bx([0.0, 0.0], 0.3, 0.2, 0.1, 0.0, 0.1);
        assert!((box_iou(&a, &a) - 1.0).abs() < 1e-9);
        let far = bx([1.0, 0.0], 0.3, 0.2, 0.1, 0.0, 0.1);
        assert_eq!(box_iou(&a, &far), 0.0);
        // 높이가 겹치지 않음
        let above = bx([0.0, 0.0], 0.3, 0.2, 0.1, 0.2, 0.3);
        assert_eq!(box_iou(&a, &above), 0.0);
        // 안에 든 상자: 부피 비
        let small = bx([0.01, 0.0], 0.3, 0.1, 0.05, 0.0, 0.05);
        assert!((box_iou(&a, &small) - (0.1 * 0.05 * 0.05) / (0.2 * 0.1 * 0.1)).abs() < 1e-9);
    }

    #[test]
    fn iou_rotated() {
        // 같은 정사각형을 45° 돌림: 겹침 = 정팔각형(내접원 반지름 0.5) 넓이 8·0.25·tan 22.5° → IoU 1/√2
        let a = bx([0.0, 0.0], 0.0, 1.0, 1.0, 0.0, 1.0);
        let b = bx([0.0, 0.0], std::f64::consts::FRAC_PI_4, 1.0, 1.0, 0.0, 1.0);
        assert!((box_iou(&a, &b) - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-9);
        // 2×1 직사각형과 90° 돌린 것: 겹침 1, 합 3
        let c = bx([0.0, 0.0], 0.0, 2.0, 1.0, 0.0, 1.0);
        let d = bx([0.0, 0.0], std::f64::consts::FRAC_PI_2, 2.0, 1.0, 0.0, 1.0);
        assert!((box_iou(&c, &d) - 1.0 / 3.0).abs() < 1e-9);
        // 180° 돌림은 같은 상자
        let e = bx([0.0, 0.0], std::f64::consts::PI, 2.0, 1.0, 0.0, 1.0);
        assert!((box_iou(&c, &e) - 1.0).abs() < 1e-9);
        // 높이 반만 겹침: 0.5 / 1.5
        let f = bx([0.0, 0.0], 0.0, 2.0, 1.0, 0.5, 1.5);
        assert!((box_iou(&c, &f) - 1.0 / 3.0).abs() < 1e-9);
    }

    #[test]
    fn hungarian_beats_greedy() {
        // 욕심 짝은 (0,0) 0.9 만, 헝가리안은 (0,1) 0.8 + (1,0) 0.85
        let iou = [[0.9, 0.8], [0.85, 0.0]];
        let cost: Vec<Vec<f64>> = iou.iter().map(|r| r.iter().map(|x| -x).collect()).collect();
        assert_eq!(hungarian(&cost, 2), vec![Some(1), Some(0)]);
        // 직사각(정답 3, 기억 1)
        let cost = vec![vec![-0.1], vec![-0.7], vec![-0.3]];
        assert_eq!(hungarian(&cost, 1), vec![None, Some(0), None]);
        // 직사각(정답 1, 기억 3)
        let cost = vec![vec![-0.1, -0.2, -0.6]];
        assert_eq!(hungarian(&cost, 3), vec![Some(2)]);
    }

    #[test]
    fn ap_101() {
        assert_eq!(ap(&[true, true], 2), Some(1.0));
        assert_eq!(ap(&[], 2), Some(0.0));
        assert_eq!(ap(&[true], 0), None);
        // 맞음 · 틀림 · 맞음, 정답 2: 재현율 0–0.5 는 정밀도 1(51 점), 0.51–1 은 2/3(50 점)
        let a = ap(&[true, false, true], 2).unwrap();
        assert!((a - (51.0 + 50.0 * 2.0 / 3.0) / 101.0).abs() < 1e-9);
        // 정답 2 중 하나만 찾음
        let a = ap(&[true], 2).unwrap();
        assert!((a - 51.0 / 101.0).abs() < 1e-9);
    }

    #[test]
    fn greedy_by_confidence() {
        // 믿음 높은 기억 1 이 정답 0 을 먼저 가져감 → 기억 0 은 남은 정답 1 과 문턱 미달이면 틀림
        let iou = [[0.6, 0.7], [0.3, 0.0]];
        let h = greedy_hits(&[1, 0], 2, |i, k| (iou[i][k] >= 0.5).then_some(iou[i][k]));
        assert_eq!(h, vec![true, false]);
    }

    /// 축에 맞춘 상자 메시(삼각형 12 개, 닫힘)
    fn cube(lo: [f64; 3], hi: [f64; 3]) -> Vec<[[f64; 3]; 3]> {
        let p = |i: usize| [if i & 1 > 0 { hi[0] } else { lo[0] }, if i & 2 > 0 { hi[1] } else { lo[1] }, if i & 4 > 0 { hi[2] } else { lo[2] }];
        let f = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]];
        f.iter().flat_map(|q| [[p(q[0]), p(q[1]), p(q[2])], [p(q[0]), p(q[2]), p(q[3])]]).collect()
    }

    #[test]
    fn voxel_iou_boxes() {
        let a = cube([0.0, 0.0, 0.0], [0.1, 0.1, 0.1]);
        assert!((voxel_cmp(&a, &a).unwrap().0 - 1.0).abs() < 1e-9);
        let far = cube([0.5, 0.5, 0.0], [0.6, 0.6, 0.1]);
        assert_eq!(voxel_cmp(&a, &far).map(|v| v.0), Some(0.0));
        // 반만 겹침(x 쪽 0.05 비낌): 5/15 칸 근처
        let b = cube([0.05, 0.0, 0.0], [0.15, 0.1, 0.1]);
        let v = voxel_cmp(&a, &b).unwrap().0;
        assert!((v - 1.0 / 3.0).abs() < 0.08, "{v}");
    }

    #[test]
    fn cover_spill_bigger_and_smaller() {
        // 정답 10 cm 정육면체, 기억이 두 배로 커서 정답을 다 덮음: IoU 0.5 · 덮음 1 · 넘침 0.5
        let t = bx([0.0, 0.0], 0.0, 0.1, 0.1, 0.0, 0.1);
        let big = bx([0.05, 0.0], 0.0, 0.2, 0.1, 0.0, 0.1);
        assert!((box_iou(&t, &big) - 0.5).abs() < 1e-9);
        let (c, s) = box_cover_spill(&t, &big);
        assert!((c - 1.0).abs() < 1e-9 && (s - 0.5).abs() < 1e-9);
        // 기억이 정답 안쪽 절반: IoU 0.5 · 덮음 0.5 · 넘침 0
        let small = bx([0.0, 0.0], 0.0, 0.1, 0.1, 0.0, 0.05);
        let (c, s) = box_cover_spill(&t, &small);
        assert!((c - 0.5).abs() < 1e-9 && s.abs() < 1e-9);
        // 칸 비교도 같은 뜻
        let (vi, vc, vs) = voxel_cmp(&cube([0.0, 0.0, 0.0], [0.1, 0.1, 0.1]), &cube([0.0, 0.0, 0.0], [0.2, 0.1, 0.1])).unwrap();
        assert!((vi - 0.5).abs() < 0.08 && vc > 0.9 && (vs - 0.5).abs() < 0.08, "{vi} {vc} {vs}");
    }

    /// 정답 메시를 물체마다 바꿔(f: 물체 번호, 정답 상자, 꼭짓점 → 꼭짓점, None = 기억에 없음) 기억 폴더를 쓰고 벤치를 돌린다(물체 → 상자 → 짝 → 지표 전부)
    fn bench_with(scene: &Path, tag: &str, extra: bool, f: impl Fn(usize, &Obj, [f64; 3]) -> Option<[f64; 3]>) -> Value {
        let sc = sim::load_scene(scene).unwrap();
        let truth = truth_boxes(&sc);
        let dir = std::env::temp_dir().join(format!("pam_objbench_{}_{tag}_{}", scene.file_stem().unwrap().to_string_lossy(), std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("objects")).unwrap();
        let fz = kin::DESK_Z;
        let mut objs = vec![];
        let mut put = |id: usize, tris: Vec<[[f64; 3]; 3]>, name: &str| {
            let mut m = infer::mesh::Mesh { v: vec![], c: vec![], t: vec![] };
            for t in &tris {
                let b = m.v.len() as u32;
                m.v.extend(t.iter().map(|p| [p[0] as f32, p[1] as f32, (p[2] - fz) as f32]));
                m.c.extend([[128u8; 3]; 3]);
                m.t.push([b, b + 1, b + 2]);
            }
            let path = format!("objects/O{id}_mesh.ply");
            std::fs::write(dir.join(&path), infer::mesh::ply(&m)).unwrap();
            let (lo, hi) = tris.iter().flatten().fold(([f64::MAX; 3], [f64::MIN; 3]), |(l, h), p| (std::array::from_fn(|k| l[k].min(p[k])), std::array::from_fn(|k| h[k].max(p[k]))));
            objs.push(json!({"id": id, "name": name, "state": "seen", "n_obs": 10, "score": 0.5,
                "pos": [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0 - fz], "extent": [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]], "mesh": {"path": path}}));
        };
        for (i, o) in sc.objs.iter().enumerate() {
            let tris: Option<Vec<[[f64; 3]; 3]>> = o.triangles().map(|t| t.iter().map(|p| f(i, &truth[i], *p)).collect::<Option<Vec<_>>>().map(|v| [v[0], v[1], v[2]])).collect();
            if let Some(t) = tris {
                put(i, t, &o.name);
            }
        }
        if extra {
            // 정답 0 을 1.5 m 옆에 하나 더(정답 없는 기억 물체)
            put(sc.objs.len(), sc.objs[0].triangles().map(|t| t.map(|p| [p[0], p[1] + 1.5, p[2]])).collect(), "extra");
        }
        std::fs::write(dir.join("view.json"), json!({"objects": objs}).to_string()).unwrap();
        let j = run(scene, &dir, fz).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        j
    }

    /// 정답 상자 b 의 주축 방향 단위 벡터
    fn axis(b: &Obj) -> [f64; 2] {
        [b.yaw.cos(), b.yaw.sin()]
    }

    fn sanity(scene: &Path, tol_scale: f64) {
        let near = |a: &Value, b: f64, tol: f64| assert!((a.as_f64().unwrap() - b).abs() <= tol, "{}: {a} != {b}", scene.display());
        let n = sim::load_scene(scene).unwrap().objs.len() as f64;
        // 정답 그대로: IoU 1 · P = R = F1 = 1 · mAP 1 · 덮음 1 · 넘침 0
        let j = bench_with(scene, "same", false, |_, _, p| Some(p));
        let s = &j["summary"];
        for k in ["p25", "r25", "f1_25", "p50", "r50", "f1_50", "map", "pos_ap10", "mean_iou", "mean_cover"] {
            near(&s[k], 1.0, 1e-9);
        }
        near(&s["mean_spill"], 0.0, 1e-9);
        near(&s["mean_abs_size_pct"], 0.0, 1e-9);
        // 칸 비교는 f32 로 쓴 메시가 칸 경계에 걸쳐 한 층쯤 갈릴 수 있음
        assert!(s["mean_vox_iou"].as_f64().unwrap() > 0.95, "{}", s["mean_vox_iou"]);
        // 주축으로 d 밀림: 물체마다 IoU = (긴 변 − d) / (긴 변 + d)
        let d = 0.01;
        let j = bench_with(scene, "shift", false, |_, b, p| { let a = axis(b); Some([p[0] + d * a[0], p[1] + d * a[1], p[2]]) });
        let truth = truth_boxes(&sim::load_scene(scene).unwrap());
        for (o, t) in j["objects"].as_array().unwrap().iter().zip(&truth) {
            near(&o["iou"], (t.len - d) / (t.len + d), 1.5e-3);
            near(&o["xy_err_mm"], 10.0, 0.06);
        }
        // 주축으로 두 배(가운데 기준): IoU 0.5 · 덮음 1 · 넘침 0.5
        let j = bench_with(scene, "scale", false, |_, b, p| {
            let a = axis(b);
            let u = (p[0] - b.c[0]) * a[0] + (p[1] - b.c[1]) * a[1];
            Some([p[0] + u * a[0], p[1] + u * a[1], p[2]])
        });
        for o in j["objects"].as_array().unwrap() {
            near(&o["iou"], 0.5, tol_scale);
            near(&o["cover"], 1.0, tol_scale);
            near(&o["spill"], 0.5, tol_scale);
        }
        // 하나 빠짐: 재현율만 줄고 정밀도는 그대로
        let s = bench_with(scene, "miss", false, |i, _, p| (i != 0).then_some(p))["summary"].clone();
        near(&s["p25"], 1.0, 1e-9);
        near(&s["r25"], (n - 1.0) / n, 1e-3);
        // 하나 더: 정밀도만 줄고 재현율은 그대로
        let s = bench_with(scene, "extra", true, |_, _, p| Some(p))["summary"].clone();
        near(&s["r25"], 1.0, 1e-9);
        near(&s["p25"], n / (n + 1.0), 1e-3);
    }

    #[test]
    fn sanity_box_scene() {
        // 돌려 놓은 상자들(물체 폴더 없이 그려지는 box 줄)
        let p = std::env::temp_dir().join(format!("pam_objbench_boxes_{}.txt", std::process::id()));
        std::fs::write(&p, "box 0.30 -0.20 0.4 0.12 0.05 0.08 200 0 0\nbox 0.35 0.00 -0.9 0.20 0.10 0.02 0 200 0\nbox 0.25 0.20 1.3 0.07 0.07 0.15 0 0 200\n").unwrap();
        sanity(&p, 1.5e-3);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn sanity_real_scenes() {
        // 진짜 장면 메시(data/sim/gso 가 있을 때: git 밖 자료)
        for s in ["scenes/desk.txt", "scenes/ring.txt", "scenes/clutter.txt"] {
            let p = Path::new(env!("CARGO_MANIFEST_DIR")).join(s);
            if sim::load_scene(&p).is_ok() {
                // 늘린 메시는 가장 작은 바닥 직사각형이 조금 돌 수 있어(상자가 아닌 껍질) 늘림 시험만 여유 3 %
                sanity(&p, 0.03);
            } else {
                eprintln!("{s}: 물체 폴더 없음, 건너뜀");
            }
        }
    }

    #[test]
    fn mesh_box_exact() {
        // 꼭짓점이 한쪽에 몰려도(밀도 고르지 않음) 상자는 메시 끝까지
        let mut pts = vec![[0.0, 0.0, -0.015], [0.2, 0.0, -0.015], [0.2, 0.1, 0.05], [0.0, 0.1, 0.05]];
        pts.extend((0..500).map(|k| [0.01 + 0.0001 * k as f64, 0.05, 0.0]));
        let b0 = bx([0.0, 0.0], 0.0, 0.0, 0.0, 0.0, 0.0);
        let b = mesh_box(&b0, &pts);
        assert!((b.len - 0.2).abs() < 1e-9 && (b.wid - 0.1).abs() < 1e-9 && (b.top - 0.05).abs() < 1e-9 && (b.bottom + 0.015).abs() < 1e-9);
        assert!((b.c[0] - 0.1).abs() < 1e-9 && (b.c[1] - 0.05).abs() < 1e-9);
    }
}
