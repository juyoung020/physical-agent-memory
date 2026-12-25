//! 면의 치수: 벽 두께 · 뚫린 속 지름 · 높이(CPU). 지도의 메시와 진짜 메시를 같은 자로 잰다.
use crate::mesh::Mesh;

/// 두께를 재는 면 위 점 수 · 옆면으로 볼 법선의 세로 성분 상한
const RAYS: usize = 400;
const SIDE_NZ: f32 = 0.35;
/// 속 지름을 재는 가로 칸(m)
const PX: f32 = 0.001;

/// 물체 하나의 치수(mm)
#[derive(Clone, Copy, Debug, Default)]
pub struct Gauge {
    /// 옆면에서 안으로 들어가 처음 나오는 면까지: 가운데 값 · 25 % 분위
    pub wall: f32,
    pub wall_lo: f32,
    /// 높이 절반에서 자른 자리의, 둘러싸인 가장 큰 빈 곳과 넓이가 같은 원의 지름(없으면 0)
    pub hole: f32,
    /// 같은 자리에서 물체가 찬 넓이(cm²)
    pub area: f32,
    pub height: f32,
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// 점 o 에서 방향 d 로 삼각형까지의 거리(뒤 · 비켜 감은 None)
fn hit(o: [f32; 3], d: [f32; 3], t: &[[f32; 3]; 3]) -> Option<f32> {
    let (e1, e2) = (sub(t[1], t[0]), sub(t[2], t[0]));
    let p = cross(d, e2);
    let det = dot(e1, p);
    if det.abs() < 1e-14 {
        return None;
    }
    let s = sub(o, t[0]);
    let u = dot(s, p) / det;
    let q = cross(s, e1);
    let v = dot(d, q) / det;
    (u >= 0.0 && v >= 0.0 && u + v <= 1.0).then(|| dot(e2, q) / det).filter(|&x| x > 2e-4)
}

pub fn gauge(m: &Mesh) -> Gauge {
    let tri: Vec<[[f32; 3]; 3]> = m.t.iter().map(|t| t.map(|i| m.v[i as usize])).collect();
    let (lo, hi) = m.v.iter().fold((f32::MAX, f32::MIN), |a, p| (a.0.min(p[2]), a.1.max(p[2])));
    if tri.is_empty() {
        return Gauge::default();
    }
    let h = hi - lo;
    // 면 위 점: 옆면 삼각형을 넓이에 고르게(저차 수열)
    let n: Vec<[f32; 3]> = tri.iter().map(|t| cross(sub(t[1], t[0]), sub(t[2], t[0]))).collect();
    let mut cum = vec![];
    let mut s = 0f64;
    for (t, n) in tri.iter().zip(&n) {
        let (l, z) = (dot(*n, *n).sqrt(), (t[0][2] + t[1][2] + t[2][2]) / 3.0);
        if l > 0.0 && n[2].abs() < SIDE_NZ * l && z > lo + 0.2 * h && z < lo + 0.8 * h {
            s += l as f64;
        }
        cum.push(s);
    }
    let mut w = vec![];
    for i in 0..RAYS {
        let k = cum.partition_point(|&c| c <= (i as f64 + 0.5) / RAYS as f64 * s);
        if k >= tri.len() {
            break;
        }
        let (a, b) = ((i as f32 * 0.754_877_7).fract().sqrt(), (i as f32 * 0.569_840_3).fract());
        let o = [0, 1, 2].map(|c| tri[k][0][c] * (1.0 - a) + tri[k][1][c] * a * (1.0 - b) + tri[k][2][c] * a * b);
        let l = dot(n[k], n[k]).sqrt();
        let d = n[k].map(|x| -x / l);
        if let Some(x) = tri.iter().filter_map(|t| hit(o, d, t)).min_by(f32::total_cmp) {
            w.push(x);
        }
    }
    w.sort_by(f32::total_cmp);
    let at = |f: f32| w.get(((w.len().max(1) - 1) as f32 * f) as usize).map_or(0.0, |x| x * 1e3);
    let (hole, area) = cut(&tri, lo + 0.5 * h);
    Gauge { wall: at(0.5), wall_lo: at(0.25), hole, area, height: h * 1e3 }
}

/// 높이 z 에서 자른 자리: (둘러싸인 가장 큰 빈 곳의 지름 mm, 찬 넓이 cm²)
fn cut(tri: &[[[f32; 3]; 3]], z: f32) -> (f32, f32) {
    let mut seg = vec![];
    for t in tri {
        let mut p = vec![];
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            if (a[2] > z) != (b[2] > z) {
                let f = (z - a[2]) / (b[2] - a[2]);
                p.push([a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])]);
            }
        }
        if p.len() == 2 {
            seg.push([p[0], p[1]]);
        }
    }
    let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
    for p in seg.iter().flatten() {
        for k in 0..2 {
            (lo[k], hi[k]) = (lo[k].min(p[k]), hi[k].max(p[k]));
        }
    }
    if seg.is_empty() {
        return (0.0, 0.0);
    }
    let n = [0, 1].map(|k| ((hi[k] - lo[k]) / PX) as usize + 3);
    // 줄마다 가로지른 자리의 홀짝으로 찬 칸
    let mut full = vec![false; n[0] * n[1]];
    for j in 0..n[1] {
        let y = lo[1] + (j as f32 - 0.493) * PX;
        let mut x: Vec<f32> = seg.iter().filter(|s| (s[0][1] > y) != (s[1][1] > y)).map(|s| s[0][0] + (y - s[0][1]) / (s[1][1] - s[0][1]) * (s[1][0] - s[0][0])).collect();
        x.sort_by(f32::total_cmp);
        for i in 0..n[0] {
            let a = lo[0] + (i as f32 - 0.5) * PX;
            full[j * n[0] + i] = x.partition_point(|&q| q < a) % 2 == 1;
        }
    }
    let area = full.iter().filter(|&&f| f).count() as f32 * PX * PX * 1e4;
    // 테두리에 안 닿는 가장 큰 빈 덩어리
    let mut seen = full;
    let mut best = 0;
    for s in 0..seen.len() {
        if seen[s] {
            continue;
        }
        seen[s] = true;
        let (mut st, mut c, mut open) = (vec![s], 0usize, false);
        while let Some(i) = st.pop() {
            c += 1;
            let (x, y) = (i % n[0], i / n[0]);
            if x == 0 || y == 0 || x + 1 == n[0] || y + 1 == n[1] {
                open = true;
                continue;
            }
            for j in [i - 1, i + 1, i - n[0], i + n[0]] {
                if !seen[j] {
                    seen[j] = true;
                    st.push(j);
                }
            }
        }
        if !open {
            best = best.max(c);
        }
    }
    (2e3 * (best as f32 * PX * PX / std::f32::consts::PI).sqrt(), area)
}
