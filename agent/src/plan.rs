//! 계획 사전 검증(서버 쪽 계산): 위에서 집기 IK, 물체 발자국(외곽선) 사이 거리, 관계 말("옆" · "왼쪽" …) → 놓을 자리.
//! 좌표는 로봇 베이스(x 앞 = 팔에서 멀어지는 쪽, y 왼쪽, z 위), m. 왼쪽 · 오른쪽 · 앞 · 뒤는 로봇 받침에서 책상을 보는 쪽 기준:
//! 왼쪽 = +y, 오른쪽 = −y, 앞(in_front_of) = 로봇 쪽(−x), 뒤(behind) = 먼 쪽(+x).
use kin::{Robot, V3};
use memory::{Memory, Object, State};

pub type P2 = [f64; 2];

/// 물체 발자국(볼록 껍질, 반시계). 외곽선이 없으면 크기 · yaw 로 만든 직사각형
pub fn footprint(o: &Object) -> Vec<P2> {
    let r = rect([o.pos[0], o.pos[1]], o.yaw, o.size[0], o.size[1]);
    if o.shape.len() >= 3 {
        let h = hull(&o.shape);
        // 외곽선이 크기보다 훨씬 크면(번진 외곽선: 넓이 2.5 배 넘게) 크기 · yaw 직사각형을 씀
        if area(&h) <= 2.5 * (o.size[0] * o.size[1]).max(1e-6) {
            return h;
        }
    }
    r
}

/// 다각형 넓이(신발끈)
pub fn area(p: &[P2]) -> f64 {
    let n = p.len();
    (0..n).map(|i| p[i][0] * p[(i + 1) % n][1] - p[(i + 1) % n][0] * p[i][1]).sum::<f64>().abs() / 2.0
}

pub fn rect(c: P2, yaw: f64, l: f64, w: f64) -> Vec<P2> {
    let (s, co) = yaw.sin_cos();
    let (a, b) = (l / 2.0, w / 2.0);
    let v: Vec<P2> = [(a, b), (-a, b), (-a, -b), (a, -b)].iter().map(|&(x, y)| [c[0] + co * x - s * y, c[1] + s * x + co * y]).collect();
    hull(&v)
}

fn cross(o: P2, a: P2, b: P2) -> f64 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

/// 볼록 껍질(Andrew), 반시계
pub fn hull(p: &[P2]) -> Vec<P2> {
    let mut v: Vec<P2> = p.to_vec();
    v.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    v.dedup();
    if v.len() < 3 {
        return v;
    }
    let mut lo: Vec<P2> = vec![];
    for &q in &v {
        while lo.len() >= 2 && cross(lo[lo.len() - 2], lo[lo.len() - 1], q) <= 0.0 {
            lo.pop();
        }
        lo.push(q);
    }
    let mut up: Vec<P2> = vec![];
    for &q in v.iter().rev() {
        while up.len() >= 2 && cross(up[up.len() - 2], up[up.len() - 1], q) <= 0.0 {
            up.pop();
        }
        up.push(q);
    }
    lo.pop();
    up.pop();
    lo.extend(up);
    lo
}

pub fn centroid(p: &[P2]) -> P2 {
    let n = p.len().max(1) as f64;
    [p.iter().map(|q| q[0]).sum::<f64>() / n, p.iter().map(|q| q[1]).sum::<f64>() / n]
}

pub fn shift(p: &[P2], d: P2) -> Vec<P2> {
    p.iter().map(|q| [q[0] + d[0], q[1] + d[1]]).collect()
}

/// 방향 d 로 가장 먼 점까지(중심 c 기준)
fn support(p: &[P2], c: P2, d: P2) -> f64 {
    p.iter().map(|q| (q[0] - c[0]) * d[0] + (q[1] - c[1]) * d[1]).fold(f64::MIN, f64::max)
}

fn inside(p: &[P2], q: P2) -> bool {
    p.len() >= 3 && (0..p.len()).all(|i| cross(p[i], p[(i + 1) % p.len()], q) >= 0.0)
}

fn seg_pt(a: P2, b: P2, q: P2) -> f64 {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let l2 = dx * dx + dy * dy;
    let t = if l2 > 0.0 { (((q[0] - a[0]) * dx + (q[1] - a[1]) * dy) / l2).clamp(0.0, 1.0) } else { 0.0 };
    ((a[0] + t * dx - q[0]).powi(2) + (a[1] + t * dy - q[1]).powi(2)).sqrt()
}

/// 볼록 다각형 사이 최소 거리(겹치면 0)
pub fn poly_dist(a: &[P2], b: &[P2]) -> f64 {
    if a.iter().any(|&q| inside(b, q)) || b.iter().any(|&q| inside(a, q)) {
        return 0.0;
    }
    let mut d = f64::MAX;
    for (p, q) in [(a, b), (b, a)] {
        for i in 0..p.len() {
            let (s0, s1) = (p[i], p[(i + 1) % p.len()]);
            for &v in q {
                d = d.min(seg_pt(s0, s1, v));
            }
        }
    }
    // 변끼리 엇갈림(꼭짓점이 안에 없이 겹침)
    for i in 0..a.len() {
        for j in 0..b.len() {
            let (p1, p2, q1, q2) = (a[i], a[(i + 1) % a.len()], b[j], b[(j + 1) % b.len()]);
            if cross(p1, p2, q1) * cross(p1, p2, q2) < 0.0 && cross(q1, q2, p1) * cross(q1, q2, p2) < 0.0 {
                return 0.0;
            }
        }
    }
    d
}

/// 위에서 집기 IK 결과
#[derive(Clone, Debug, serde::Serialize)]
pub struct Reach {
    pub ok: bool,
    pub pos_err_mm: f64,
    pub tilt_deg: f64,
    pub joints_rad: [f64; 5],
}

fn solve6(mut a: [[f64; 6]; 6], mut b: [f64; 6]) -> [f64; 6] {
    for i in 0..6 {
        let p = (i..6).max_by(|&x, &y| a[x][i].abs().total_cmp(&a[y][i].abs())).unwrap();
        a.swap(i, p);
        b.swap(i, p);
        let d = a[i][i];
        if d.abs() < 1e-15 {
            continue;
        }
        for r in 0..6 {
            if r != i {
                let f = a[r][i] / d;
                for c in i..6 {
                    a[r][c] -= f * a[i][c];
                }
                b[r] -= f * b[i];
            }
        }
    }
    let mut x = [0.0; 6];
    for i in 0..6 {
        x[i] = if a[i][i].abs() < 1e-15 { 0.0 } else { b[i] / a[i][i] };
    }
    x
}

/// 집게 기준점(gripperframe)을 target 에, 접근 축(+x)을 아래(−z)로. 닫는 축(z)은 closing_yaw 에 약하게 맞춤.
/// 감쇠 최소제곱(수치 자코비안), 씨앗 여러 개 중 가장 좋은 것
pub fn reach_top_down(r: &Robot, target: V3, closing_yaw: f64, pos_tol_m: f64, tilt_tol_deg: f64) -> Reach {
    let close_want = [closing_yaw.cos(), closing_yaw.sin(), 0.0];
    let f = |q: &[f64; 5]| -> [f64; 6] {
        let t = r.tcp(&[q[0], q[1], q[2], q[3], q[4], 0.0]);
        let ep = kin::sub(target, t.p);
        let ax = kin::col(&t.r, 0);
        let er = kin::cross(ax, [0.0, 0.0, -1.0]);
        // 닫는 축: 부호 무관(±)
        let cz = kin::col(&t.r, 2);
        let s = if kin::dot(cz, close_want) >= 0.0 { 1.0 } else { -1.0 };
        let ec = kin::cross(cz, kin::scale(close_want, s));
        [ep[0], ep[1], ep[2], 0.08 * er[0] + 0.02 * ec[0], 0.08 * er[1] + 0.02 * ec[1], 0.08 * er[2] + 0.02 * ec[2]]
    };
    let pan = target[1].atan2(target[0]);
    let mut best: Option<Reach> = None;
    for seed in [[pan, 0.0, 0.0, 1.4, 0.0], [pan, -0.5, 0.8, 1.2, 0.0], [pan, 0.4, -0.4, 1.5, 0.0], [pan, 0.8, -1.0, 1.3, 1.5]] {
        let mut q = seed;
        for _ in 0..150 {
            let e = f(&q);
            let mut jac = [[0.0; 5]; 6];
            for j in 0..5 {
                let mut q2 = q;
                q2[j] += 1e-5;
                let e2 = f(&q2);
                for i in 0..6 {
                    jac[i][j] = -(e2[i] - e[i]) / 1e-5;
                }
            }
            let mut a = [[0.0; 6]; 6];
            for i in 0..6 {
                for k in 0..6 {
                    a[i][k] = (0..5).map(|j| jac[i][j] * jac[k][j]).sum::<f64>() + if i == k { 1e-5 } else { 0.0 };
                }
            }
            let y = solve6(a, e);
            let mut small = true;
            for j in 0..5 {
                let d: f64 = (0..6).map(|i| jac[i][j] * y[i]).sum();
                q[j] = (q[j] + d.clamp(-0.2, 0.2)).clamp(r.limits[j].0, r.limits[j].1);
                if d.abs() > 1e-7 {
                    small = false;
                }
            }
            if small {
                break;
            }
        }
        let t = r.tcp(&[q[0], q[1], q[2], q[3], q[4], 0.0]);
        let pe = kin::norm(kin::sub(target, t.p));
        let tilt = kin::dot(kin::col(&t.r, 0), [0.0, 0.0, -1.0]).clamp(-1.0, 1.0).acos().to_degrees();
        let cand = Reach { ok: pe <= pos_tol_m && tilt <= tilt_tol_deg, pos_err_mm: (pe * 1e4).round() / 10.0, tilt_deg: tilt.round(), joints_rad: q.map(|x| (x * 1e3).round() / 1e3) };
        let better = best.as_ref().is_none_or(|b| (cand.ok && !b.ok) || (cand.ok == b.ok && pe + 0.002 * tilt < b.pos_err_mm / 1e3 + 0.002 * b.tilt_deg));
        if better {
            best = Some(cand);
        }
        if best.as_ref().is_some_and(|b| b.ok && b.pos_err_mm < 2.0 && b.tilt_deg < 5.0) {
            break;
        }
    }
    best.unwrap()
}

/// 관계 → 방향(단위). next_to 는 None(네 방향을 차례로)
pub fn rel_dir(rel: &str) -> Option<P2> {
    match rel {
        "left_of" => Some([0.0, 1.0]),
        "right_of" => Some([0.0, -1.0]),
        "in_front_of" => Some([-1.0, 0.0]),
        "behind" => Some([1.0, 0.0]),
        _ => None,
    }
}

pub fn dir_name(d: P2) -> &'static str {
    if d[1] > 0.5 {
        "left_of"
    } else if d[1] < -0.5 {
        "right_of"
    } else if d[0] < 0.0 {
        "in_front_of"
    } else {
        "behind"
    }
}

/// 놓을 자리 후보 하나의 검사 결과
#[derive(Clone, Debug)]
pub struct Spot {
    pub c: P2,
    pub dir: Option<P2>,
    pub min_clear_m: f64,
    pub blocker: Option<u32>,
}

/// 물체 o 를 (같은 yaw 로) 중심 c 에 놓았을 때 다른 물체와 가장 가까운 거리 · 가장 가까운 물체
pub fn clearance(m: &Memory, o: &Object, c: P2) -> (f64, Option<u32>) {
    let fp = footprint(o);
    let fc = centroid(&fp);
    let moved = shift(&fp, [c[0] - fc[0], c[1] - fc[1]]);
    let mut best = (f64::MAX, None);
    for b in m.objects.iter().filter(|b| b.confirmed && b.id != o.id && b.state != State::Moved) {
        let Some(fb) = footprint_now(b) else { continue };
        let d = poly_dist(&moved, &fb);
        if d < best.0 {
            best = (d, Some(b.id));
        }
    }
    best
}

/// 관계 자리 찾기: ref 발자국 가장자리 + o 반폭 + 틈만큼 dir 쪽으로, 막히면 1 cm 씩 더 · 옆으로 ±2/4 cm.
/// reach_ok: 그 자리에 놓을 수 있는지(IK)
pub fn place_near(m: &Memory, o: &Object, r: &Object, dirs: &[P2], clear_m: f64, reach_ok: &dyn Fn(P2) -> bool) -> (Option<Spot>, Vec<Spot>) {
    let fo = footprint(o);
    let co = centroid(&fo);
    let fr = footprint_now(r).unwrap_or_else(|| footprint(r));
    let cr = centroid(&fr);
    let mut tried = vec![];
    for &d in dirs {
        let base = support(&fr, cr, d) + support(&fo, co, [-d[0], -d[1]]) + clear_m;
        let lat = [-d[1], d[0]];
        for extra in 0..8 {
            for side in [0.0, 0.02, -0.02, 0.04, -0.04] {
                let k = base + 0.01 * extra as f64;
                let c = [cr[0] + d[0] * k + lat[0] * side, cr[1] + d[1] * k + lat[1] * side];
                let (cl, bl) = clearance(m, o, c);
                let s = Spot { c, dir: Some(d), min_clear_m: cl, blocker: bl };
                // 기준 물체와 너무 멀어지면 "옆"이 아님
                if cl >= clear_m * 0.999 && reach_ok(c) {
                    return (Some(s), tried);
                }
                if extra == 0 && side == 0.0 {
                    tried.push(s);
                }
            }
        }
    }
    (None, tried)
}

// ------------------------------------------------------------------ 시뮬 장면(dry-run 실행이 바꾼 자리)
/// 물체 하나의 시뮬 상태: 그대로 · 집게에 쥠(책상에 없음) · 새 자리(x, y, m)
#[derive(Clone, Copy, Debug)]
pub enum Ov {
    Held,
    At(P2),
}

thread_local! {
    static OV: std::cell::RefCell<std::collections::HashMap<u32, Ov>> = Default::default();
}

/// 도구 하나를 실행하는 동안 시뮬 장면을 덮어씀(발자국 · 틈 · 자리 계산이 모두 이것을 봄)
pub fn with_overrides<R>(ov: std::collections::HashMap<u32, Ov>, f: impl FnOnce() -> R) -> R {
    OV.with(|c| *c.borrow_mut() = ov);
    let r = f();
    OV.with(|c| c.borrow_mut().clear());
    r
}

pub fn ov_of(id: u32) -> Option<Ov> {
    OV.with(|c| c.borrow().get(&id).copied())
}

/// 지금(시뮬 반영) 자리: 쥔 물체는 None
pub fn pos_now(o: &Object) -> Option<P2> {
    match ov_of(o.id) {
        Some(Ov::Held) => None,
        Some(Ov::At(p)) => Some(p),
        None => Some([o.pos[0], o.pos[1]]),
    }
}

/// 지금 발자국(시뮬 반영): 쥔 물체는 None
pub fn footprint_now(o: &Object) -> Option<Vec<P2>> {
    let f = footprint(o);
    match ov_of(o.id) {
        Some(Ov::Held) => None,
        Some(Ov::At(p)) => {
            let c = [o.pos[0], o.pos[1]];
            Some(shift(&f, [p[0] - c[0], p[1] - c[1]]))
        }
        None => Some(f),
    }
}

/// 방향으로 밀어 놓을 자리: 지금 자리 p0 에서 d 쪽으로 s(최소 s_min ~ 최대 s_max, s_pref 에 가까울수록 좋음),
/// 옆으로 t(±5 cm 까지). 항상 d 쪽으로 나아가는 자리만(뒤로 가는 자리 없음). 비용 |s − s_pref| + 0.7 |t|
pub fn shift_spot(m: &Memory, o: &Object, p0: P2, d: P2, s_min: f64, s_pref: f64, s_max: f64, clear_m: f64, reach_ok: &dyn Fn(P2) -> bool) -> Option<Spot> {
    let lat = [-d[1], d[0]];
    let mut cands: Vec<(f64, P2)> = vec![];
    let mut s = s_min.max(0.005);
    while s <= s_max + 1e-9 {
        for t in [0.0, 0.01, -0.01, 0.02, -0.02, 0.03, -0.03, 0.04, -0.04, 0.05, -0.05] {
            // 옆으로 비킨 만큼 앞으로도: 움직임이 요청 방향에서 45° 안
            if f64::abs(t) > s + 1e-9 {
                continue;
            }
            let q = [p0[0] + d[0] * s + lat[0] * t, p0[1] + d[1] * s + lat[1] * t];
            cands.push(((s - s_pref).abs() + 0.7 * f64::abs(t), q));
        }
        s += 0.005;
    }
    cands.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (_, q) in cands {
        let (cl, bl) = clearance(m, o, q);
        if cl >= clear_m && reach_ok(q) {
            return Some(Spot { c: q, dir: Some(d), min_clear_m: cl, blocker: bl });
        }
    }
    None
}
