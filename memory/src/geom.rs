//! 마스크 → 책상 위 발자국. 깊이 센서 없이 마스크 화소 광선을 깊이 공급자(지금은 책상 평면 + 높이)와 만나게 해 점을 얻고,
//! 그 점들의 주성분으로 중심 · 긴 축(yaw) · 긴 변 · 짧은 변을 구한다(균일한 직사각형이면 변 = √12 · 표준편차).

use kin::{DepthSource, Intr, Pose, V3};

/// 화면 마스크(상자 안, 행 우선) 하나의 발자국
#[derive(Clone, Debug)]
pub struct Footprint {
    pub ctr: V3,
    pub yaw: f64,
    pub len: f64,
    pub wid: f64,
    pub n: usize,
    /// 마스크 중심 화소의 광선(카메라 위치, 방향)
    pub ray: (V3, V3),
    pub off_center: f64,
    /// 위에서 본 외곽선(볼록 다각형, 꼭짓점 16 개 이하)
    pub hull: Vec<[f64; 2]>,
}

/// `h` = 마스크 화소가 놓였다고 보는 면의 책상 위 높이(m)
pub fn footprint(
    mask: &[u8], bx: [usize; 4], cam: &Pose, intr: &Intr, depth: &dyn DepthSource, h: f64,
) -> Option<Footprint> {
    let mw = bx[2] - bx[0];
    let step = (((bx[2] - bx[0]) * (bx[3] - bx[1])) as f64 / 1500.0).sqrt().max(1.0) as usize;
    let (mut pts, mut su, mut sv, mut np) = (Vec::with_capacity(2000), 0.0, 0.0, 0.0);
    for y in (bx[1]..bx[3]).step_by(step) {
        for x in (bx[0]..bx[2]).step_by(step) {
            if mask[(y - bx[1]) * mw + (x - bx[0])] == 0 {
                continue;
            }
            su += x as f64;
            sv += y as f64;
            np += 1.0;
            if let Some(p) = depth.point(cam, intr, x as f64 + 0.5, y as f64 + 0.5, h) {
                pts.push([p[0], p[1]]);
            }
        }
    }
    if pts.len() < 8 || (pts.len() as f64) < 0.8 * np {
        return None;
    }
    let n = pts.len() as f64;
    let (mx, my) = (pts.iter().map(|p| p[0]).sum::<f64>() / n, pts.iter().map(|p| p[1]).sum::<f64>() / n);
    let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
    for p in &pts {
        let (dx, dy) = (p[0] - mx, p[1] - my);
        sxx += dx * dx;
        syy += dy * dy;
        sxy += dx * dy;
    }
    let (sxx, syy, sxy) = (sxx / n, syy / n, sxy / n);
    let tr = sxx + syy;
    let det = sxx * syy - sxy * sxy;
    let disc = (tr * tr / 4.0 - det).max(0.0).sqrt();
    let (l1, l2) = (tr / 2.0 + disc, (tr / 2.0 - disc).max(0.0));
    let yaw = crate::wrap_yaw(0.5 * (2.0 * sxy).atan2(sxx - syy));
    let k = 12f64.sqrt();
    let (u0, v0) = (su / np + 0.5, sv / np + 0.5);
    let ray = (cam.p, intr.ray(cam, u0, v0));
    let off = (((u0 - intr.cx) / intr.cx).powi(2) + ((v0 - intr.cy) / intr.cy).powi(2)).sqrt();
    let hull = simplify(convex_hull(&pts), 16);
    Some(Footprint { ctr: [mx, my, kin::DESK_Z + h], yaw, len: k * l1.sqrt(), wid: k * l2.sqrt(), n: pts.len(), ray, off_center: off, hull })
}

/// 광선 여럿에 가장 가까운 점의 z(최소제곱). 광선 방향이 10° 넘게 벌어져야 값이 있음
pub fn triangulate_z(rays: &[(V3, V3)]) -> Option<f64> {
    if rays.len() < 3 {
        return None;
    }
    let mut spread: f64 = 0.0;
    for a in rays {
        for b in rays {
            spread = spread.max(kin::dot(a.1, b.1).clamp(-1.0, 1.0).acos());
        }
    }
    if spread < 20f64.to_radians() {
        return None;
    }
    // Σ (I − d dᵀ) x = Σ (I − d dᵀ) c
    let mut a = [[0.0; 3]; 3];
    let mut b = [0.0; 3];
    for (c, d) in rays {
        for i in 0..3 {
            for j in 0..3 {
                let m = if i == j { 1.0 } else { 0.0 } - d[i] * d[j];
                a[i][j] += m;
                b[i] += m * c[j];
            }
        }
    }
    let det = |m: &[[f64; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let d0 = det(&a);
    if d0.abs() < 1e-9 {
        return None;
    }
    let mut az = a;
    for i in 0..3 {
        az[i][2] = b[i];
    }
    let mut ax = a;
    let mut ay = a;
    for i in 0..3 {
        ax[i][0] = b[i];
        ay[i][1] = b[i];
    }
    let x = [det(&ax) / d0, det(&ay) / d0, det(&az) / d0];
    // 광선까지 거리 RMS 가 1 cm 를 넘으면(다른 자리 · 움직인 물체가 섞임) 버림
    let rms = (rays.iter().map(|(c, d)| {
        let v = kin::sub(x, *c);
        let along = kin::dot(v, *d);
        (kin::dot(v, v) - along * along).max(0.0)
    }).sum::<f64>() / rays.len() as f64).sqrt();
    (rms < 0.004).then_some(x[2])
}

/// 색 분포: 마스크 화소 RGB 4×4×4 칸, 합 1
pub fn color_hist(rgb: &[u8], w: usize, mask: &[u8], bx: [usize; 4]) -> Vec<f32> {
    let mut h = vec![0f32; 64];
    let mw = bx[2] - bx[0];
    let mut n = 0.0;
    for y in (bx[1]..bx[3]).step_by(2) {
        for x in (bx[0]..bx[2]).step_by(2) {
            if mask[(y - bx[1]) * mw + (x - bx[0])] == 0 {
                continue;
            }
            let p = &rgb[(y * w + x) * 3..(y * w + x) * 3 + 3];
            h[(p[0] as usize >> 6) * 16 + (p[1] as usize >> 6) * 4 + (p[2] as usize >> 6)] += 1.0;
            n += 1.0;
        }
    }
    if n > 0.0 {
        h.iter_mut().for_each(|v| *v /= n);
    }
    h
}

/// 볼록 껍질(단조 사슬), 반시계
pub fn convex_hull(p: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut v = p.to_vec();
    v.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    v.dedup();
    if v.len() < 3 {
        return v;
    }
    let cr = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    let mut h: Vec<[f64; 2]> = Vec::with_capacity(v.len() * 2);
    for &q in &v {
        while h.len() >= 2 && cr(h[h.len() - 2], h[h.len() - 1], q) <= 0.0 {
            h.pop();
        }
        h.push(q);
    }
    let lo = h.len() + 1;
    for &q in v.iter().rev().skip(1) {
        while h.len() >= lo && cr(h[h.len() - 2], h[h.len() - 1], q) <= 0.0 {
            h.pop();
        }
        h.push(q);
    }
    h.pop();
    h
}

/// 다각형 꼭짓점을 n 개 이하로: 넓이에 가장 덜 보태는 꼭짓점부터 뺌
pub fn simplify(mut p: Vec<[f64; 2]>, n: usize) -> Vec<[f64; 2]> {
    while p.len() > n {
        let m = p.len();
        let area = |i: usize| {
            let (a, b, c) = (p[(i + m - 1) % m], p[i], p[(i + 1) % m]);
            ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs()
        };
        let i = (0..m).min_by(|&x, &y| area(x).total_cmp(&area(y))).unwrap();
        p.remove(i);
    }
    p
}

/// 외곽선에서 위에서 내려 잡는 후보: 닫는 방향을 10° 씩 돌려 그 방향 폭(외곽선 투영 길이)과 턱과 나란한 길이를 재고,
/// 폭이 집게 최대 개도(maxw) 안이면 점수 = 폭이 좁을수록 + 턱 방향 길이가 2 cm 이상일수록 + 단면이 고를수록(평행 면).
/// (중심, 닫는 각, 폭, 점수) 점수 큰 순, 20° 넘게 다른 것만
pub fn grasp_candidates(hull: &[[f64; 2]], maxw: f64) -> Vec<([f64; 2], f64, f64, f64)> {
    if hull.len() < 3 {
        return vec![];
    }
    let n = hull.len() as f64;
    let c = [hull.iter().map(|p| p[0]).sum::<f64>() / n, hull.iter().map(|p| p[1]).sum::<f64>() / n];
    let mut out: Vec<([f64; 2], f64, f64, f64)> = vec![];
    for k in 0..18 {
        let a = (k as f64 * 10.0).to_radians();
        let (d, e) = ([a.cos(), a.sin()], [-a.sin(), a.cos()]);
        let pd: Vec<f64> = hull.iter().map(|p| (p[0] - c[0]) * d[0] + (p[1] - c[1]) * d[1]).collect();
        let pe: Vec<f64> = hull.iter().map(|p| (p[0] - c[0]) * e[0] + (p[1] - c[1]) * e[1]).collect();
        let w = pd.iter().cloned().fold(f64::MIN, f64::max) - pd.iter().cloned().fold(f64::MAX, f64::min);
        let len = pe.iter().cloned().fold(f64::MIN, f64::max) - pe.iter().cloned().fold(f64::MAX, f64::min);
        if w > maxw || w < 0.004 {
            continue;
        }
        // 단면 고르기: 턱 방향으로 ±len/4 자리의 폭과 가운데 폭 비(볼록 외곽선을 가로지르는 선분 길이)
        let slice = |t: f64| -> f64 {
            let (mut lo, mut hi) = (f64::MAX, f64::MIN);
            for i in 0..hull.len() {
                let (p, q) = (i, (i + 1) % hull.len());
                let (e0, e1) = (pe[p], pe[q]);
                if (e0 - t) * (e1 - t) <= 0.0 && (e1 - e0).abs() > 1e-9 {
                    let s = (t - e0) / (e1 - e0);
                    let x = pd[p] + s * (pd[q] - pd[p]);
                    lo = lo.min(x);
                    hi = hi.max(x);
                }
            }
            if hi > lo { hi - lo } else { 0.0 }
        };
        let (w0, w1, w2) = (slice(0.0), slice(-len / 4.0), slice(len / 4.0));
        let even = if w0 > 0.0 { (w1.min(w2) / w0).clamp(0.0, 1.0) } else { 0.0 };
        let score = (1.0 - w / maxw) + 0.5 * (len / 0.02).min(1.0) + 0.5 * even;
        out.push((c, crate::wrap_yaw(a), w, score));
    }
    out.sort_by(|a, b| b.3.total_cmp(&a.3));
    let mut pick: Vec<([f64; 2], f64, f64, f64)> = vec![];
    for g in out {
        if pick.iter().all(|p| (crate::wrap_yaw(p.1 - g.1)).abs() > 20f64.to_radians()) {
            pick.push(g);
        }
        if pick.len() == 3 {
            break;
        }
    }
    pick
}

/// 점에서 구한 평행 집게 잡기(위에서 접근): 두 턱 접촉점 · 닫는 방향 · 폭 · 집는 높이 · 점수
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Grasp3 {
    /// 두 턱이 닿는 점(책상 좌표, m)과 그 자리 바깥 법선(닫는 방향의 반대)
    pub contacts: [[f64; 3]; 2],
    pub normals: [[f64; 3]; 2],
    pub center: [f64; 3],
    /// 집게가 다가오는 방향(단위, 위에서 = [0,0,−1])
    pub approach: [f64; 3],
    pub closing_yaw: f64,
    /// 물체 폭(접촉점 사이), 추천 집게 개도(폭 + 1.5 cm)
    pub width: f64,
    pub open: f64,
    pub score: f64,
}

/// 물체 점(여러 관측 누적)에서 잡기 후보: 닫는 방향을 5° 씩 돌려, 집게 패드 폭(±8 mm) 띠 안 점들의 닫는 방향 양 끝을 접촉점으로.
/// 점수 = 폭이 좁을수록 + 접촉 면이 평평할수록(띠를 셋으로 나눈 끝점의 흩어짐이 작을수록) + 턱 방향 길이가 충분할수록. 20° 넘게 다른 것 3 개까지
pub fn grasps_from_points(pts: &[[f64; 3]], maxw: f64) -> Vec<Grasp3> {
    let desk = kin::DESK_Z;
    let p: Vec<[f64; 3]> = pts.iter().copied().filter(|q| q[2] > desk + 0.002).collect();
    if p.len() < 30 {
        return vec![];
    }
    let mut zs: Vec<f64> = p.iter().map(|q| q[2]).collect();
    zs.sort_by(|a, b| a.total_cmp(b));
    let top = zs[(zs.len() as f64 * 0.95) as usize];
    let h = (top - desk).max(0.004);
    let zg = desk + (0.5 * h).clamp(0.003, (h - 0.002).max(0.003));
    let n = p.len() as f64;
    let c = [p.iter().map(|q| q[0]).sum::<f64>() / n, p.iter().map(|q| q[1]).sum::<f64>() / n];
    let mut out: Vec<Grasp3> = vec![];
    for k in 0..36 {
        let a = (k as f64 * 5.0).to_radians();
        let (d, e) = ([a.cos(), a.sin()], [-a.sin(), a.cos()]);
        let sd = |q: &[f64; 3]| (q[0] - c[0]) * d[0] + (q[1] - c[1]) * d[1];
        let se = |q: &[f64; 3]| (q[0] - c[0]) * e[0] + (q[1] - c[1]) * e[1];
        let band: Vec<&[f64; 3]> = p.iter().filter(|q| se(q).abs() < 0.008).collect();
        if band.len() < 10 {
            continue;
        }
        let (mut lo, mut hi) = (f64::MAX, f64::MIN);
        for q in &band {
            let s = sd(q);
            lo = lo.min(s);
            hi = hi.max(s);
        }
        let w = hi - lo;
        if w > maxw || w < 0.004 {
            continue;
        }
        // 접촉 면 평평함: 띠를 턱 방향으로 셋(각 ±2.7 mm)으로 나눠 끝점 흩어짐
        let mut ends = vec![];
        for off in [-0.0053, 0.0, 0.0053] {
            let sub: Vec<f64> = band.iter().filter(|q| (se(q) - off).abs() < 0.0027).map(|q| sd(q)).collect();
            if sub.len() >= 3 {
                ends.push((sub.iter().cloned().fold(f64::MAX, f64::min), sub.iter().cloned().fold(f64::MIN, f64::max)));
            }
        }
        let flat = if ends.len() >= 2 {
            let (a1, b1): (Vec<f64>, Vec<f64>) = ends.iter().cloned().unzip();
            let sp = |v: &[f64]| v.iter().cloned().fold(f64::MIN, f64::max) - v.iter().cloned().fold(f64::MAX, f64::min);
            sp(&a1).max(sp(&b1))
        } else {
            0.01
        };
        let len_e = p.iter().map(|q| se(q)).fold(f64::MIN, f64::max) - p.iter().map(|q| se(q)).fold(f64::MAX, f64::min);
        let score = 0.6 * (1.0 - w / maxw) + 0.4 * (-flat / 0.003).exp() + 0.3 * (len_e / 0.02).min(1.0);
        let at = |s: f64| [c[0] + d[0] * s, c[1] + d[1] * s, zg];
        out.push(Grasp3 {
            contacts: [at(lo), at(hi)],
            normals: [[-d[0], -d[1], 0.0], [d[0], d[1], 0.0]],
            center: at((lo + hi) / 2.0),
            approach: [0.0, 0.0, -1.0],
            closing_yaw: crate::wrap_yaw(a),
            width: w,
            open: (w + 0.015).min(maxw + 0.015),
            score,
        });
    }
    out.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut pick: Vec<Grasp3> = vec![];
    for g in out {
        if pick.iter().all(|q| crate::wrap_yaw(q.closing_yaw - g.closing_yaw).abs() > 20f64.to_radians()) {
            pick.push(g);
        }
        if pick.len() == 3 {
            break;
        }
    }
    pick
}
