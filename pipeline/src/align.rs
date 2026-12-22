//! 옮긴 물체의 몸을 새로 본 것에 맞춤(점–면 거리, 6 자유도 최대 사후 확률). 놓은 물체는 거칠게 맞춘 자세([`crate::settle`])에서 몇 mm 어긋나 있고, 그대로 새 점을
//! 더하면 벽이 두 겹이 된다. 한계 대신 잰 잡음이 정한다:
//! - 앞 자세의 믿음: 몸의 칸 크기(거칠게 맞춘 자세의 거칠기). 볼 것이 없는 방향(고리의 돎)은 그대로 남는다.
//! - 깊이 잡음: 본 점들이 제 둘레 면에서 벗어난 두께의 중앙값. 맞추는 동안은 남은 어긋남의 중앙값.
//! - 짝 찾는 거리: 지금 자세 불확실도 + 잡음의 CONF 배(맞을수록 좁아짐).
//! - 받아들임: 움직인 만큼이 앞 자세의 믿음에서(χ²), 남은 어긋남이 깊이 잡음과 몸의 칸에서 나올 만한가. 아니면 아무것도 더하지 않는다.

use crate::geom::*;

/// 면 칸(m): 해상도. 손목 카메라의 화소 간격(0.4 mm)을 평균하는 크기
const VOX: f64 = 0.003;
/// 법선을 구하는 둘레(m): 칸 세 개 남짓
const PATCH: f64 = 0.008;
/// 99.9 %: 정규분포 배수와 자유도 6 의 χ²
const CONF: f64 = 3.3;
const CHI6: f64 = 22.46;
/// 한 번에 쓰는 점 수(계산량)
const N: usize = 2000;
const ITER: usize = 40;

type Key = [i32; 3];
type M6 = [[f64; 6]; 6];
/// 무게(1/분산) 합과 무게 곱한 자리 합
#[derive(Clone, Copy)]
struct Cell {
    sum: V3,
    w: f64,
}

/// 새로 본 면
#[derive(Default)]
pub struct View {
    cells: FastMap<Key, Cell>,
    /// 깊이 잡음의 분산(m²)
    noise: f64,
}

const I: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn cell(p: &V3, vox: f64) -> Key {
    p.map(|x| (x / vox).floor() as i32)
}

/// 돌림 벡터 → 회전
fn rot(v: &V3) -> M3 {
    let t = norm(v);
    if t < 1e-12 {
        return I;
    }
    let a = v.map(|x| x / t);
    let k = [[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]];
    let kk = mm(&k, &k);
    std::array::from_fn(|i| std::array::from_fn(|j| I[i][j] + t.sin() * k[i][j] + (1.0 - t.cos()) * kk[i][j]))
}

/// 대칭 양의 6×6 풀기(콜레스키)
fn solve6(a: &[[f64; 6]; 6], b: &[f64; 6]) -> Option<[f64; 6]> {
    let mut l = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..=i {
            let s = a[i][j] - (0..j).map(|k| l[i][k] * l[j][k]).sum::<f64>();
            l[i][j] = if i == j { (s > 0.0).then(|| s.sqrt())? } else { s / l[j][j] };
        }
    }
    let mut y = [0.0; 6];
    for i in 0..6 {
        y[i] = (b[i] - (0..i).map(|k| l[i][k] * y[k]).sum::<f64>()) / l[i][i];
    }
    for i in (0..6).rev() {
        y[i] = (y[i] - (i + 1..6).map(|k| l[k][i] * y[k]).sum::<f64>()) / l[i][i];
    }
    Some(y)
}


/// 쌓은 면의 점 · 분산과 버킷, 쓸 때 구하는 법선(법선, 둘레의 두께 분산, 둘레 점 수)
struct Near {
    pts: Vec<V3>,
    var: Vec<f64>,
    at: FastMap<Key, Vec<u32>>,
    size: f64,
    nrm: Vec<Option<Option<(V3, f64, f64)>>>,
}

impl Near {
    fn new(pts: Vec<V3>, var: Vec<f64>, size: f64) -> Near {
        let mut at: FastMap<Key, Vec<u32>> = FastMap::default();
        for (i, p) in pts.iter().enumerate() {
            at.entry(cell(p, size)).or_default().push(i as u32);
        }
        Near { nrm: vec![None; pts.len()], pts, var, at, size }
    }
    fn around(&self, p: &V3, r: f64, mut f: impl FnMut(u32, f64)) {
        let (lo, hi) = (cell(&p.map(|x| x - r), self.size), cell(&p.map(|x| x + r), self.size));
        for x in lo[0]..=hi[0] {
            for y in lo[1]..=hi[1] {
                for z in lo[2]..=hi[2] {
                    for &j in self.at.get(&[x, y, z]).into_iter().flatten() {
                        let d = sub(&self.pts[j as usize], p);
                        let d = dot(&d, &d);
                        if d <= r * r {
                            f(j, d);
                        }
                    }
                }
            }
        }
    }
    fn closest(&self, p: &V3, r: f64) -> Option<usize> {
        let mut b = (f64::MAX, u32::MAX);
        self.around(p, r, |j, d| if (d, j) < b { b = (d, j) });
        (b.1 != u32::MAX).then_some(b.1 as usize)
    }
    fn normal(&mut self, i: usize) -> Option<(V3, f64, f64)> {
        if let Some(n) = self.nrm[i] {
            return n;
        }
        let (mut m, mut s, mut k) = ([[0.0; 3]; 3], [0.0; 3], 0.0);
        let o = self.pts[i];
        self.around(&o, PATCH, |j, _| {
            let d = sub(&self.pts[j as usize], &o);
            for a in 0..3 {
                s[a] += d[a];
                for b in 0..3 {
                    m[a][b] += d[a] * d[b];
                }
            }
            k += 1.0;
        });
        // 면 하나를 정하는 데 드는 세 점보다 많아야 두께를 잰다
        let n = (k > 3.0).then(|| {
            for a in 0..3 {
                for b in 0..3 {
                    m[a][b] = (m[a][b] - s[a] * s[b] / k) / (k - 3.0);
                }
            }
            let (w, v) = eig_sym(&m);
            ([v[0][0], v[1][0], v[2][0]], w[0].max(0.0), k)
        });
        self.nrm[i] = Some(n);
        n
    }
}

/// 자세 불확실도 cov 가 가운데에서 l 떨어진 점에 주는 자리 분산(세 축 합)
fn spread(cov: &M6, l: &V3) -> f64 {
    // 자리 = [l]ᵀ× 돎 + 이동
    let j = [[0.0, l[2], -l[1], 1.0, 0.0, 0.0], [-l[2], 0.0, l[0], 0.0, 1.0, 0.0], [l[1], -l[0], 0.0, 0.0, 0.0, 1.0]];
    j.iter().map(|r| (0..6).map(|a| (0..6).map(|b| r[a] * cov[a][b] * r[b]).sum::<f64>()).sum::<f64>()).sum::<f64>().max(0.0)
}

fn inv6(a: &M6) -> Option<M6> {
    let mut o = [[0.0; 6]; 6];
    for c in 0..6 {
        let mut e = [0.0; 6];
        e[c] = 1.0;
        let x = solve6(a, &e)?;
        for r in 0..6 {
            o[r][c] = x[r];
        }
    }
    Some(o)
}

impl View {
    /// 답: (돎, 이동, 돌림 벡터, 불확실도, 짝 수)
    fn solve(&mut self, src: &[V3], c: &V3, prior: (f64, f64)) -> (M3, V3, V3, M6, usize) {
        let mut cov = [[0.0; 6]; 6];
        for i in 0..3 {
            (cov[i][i], cov[i + 3][i + 3]) = (prior.1, prior.0);
        }
        let reach = |cov: &M6, l: &V3, v: f64| CONF * (spread(cov, l) + v).sqrt();
        let most = src.iter().map(|p| reach(&cov, &sub(p, c), self.noise)).fold(0.0, f64::max);
        let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
        for p in src {
            for k in 0..3 {
                (lo[k], hi[k]) = (lo[k].min(p[k] - most), hi[k].max(p[k] + most));
            }
        }
        let mut old: Vec<(Key, V3, f64)> = self.cells.iter().map(|(k, c)| (*k, c.sum.map(|x| x / c.w), 1.0 / c.w)).filter(|(_, q, _)| (0..3).all(|k| q[k] > lo[k] && q[k] < hi[k])).collect();
        old.sort_unstable_by_key(|x| x.0);
        let mut near = Near::new(old.iter().map(|x| x.1).collect(), old.iter().map(|x| x.2).collect(), PATCH);
        let set: Vec<V3> = src.iter().step_by(src.len().div_ceil(N).max(1)).copied().collect();
        let each = src.len() as f64 / set.len() as f64;
        let (mut dr, mut dp, mut dv) = (I, [0.0; 3], [0.0; 3]);
        let mut n = 0;
        for _ in 0..ITER {
            // 짝: (야코비, 어긋남, 어긋남 말고의 분산, 이 짝이 대신하는 서로 다른 면 조각의 몫)
            let mut row: Vec<([f64; 6], f64, f64, f64)> = vec![];
            for q in &set {
                let l0 = add(&mv(&dr, &sub(q, c)), &dp);
                let x = add(&l0, c);
                let Some(i) = near.closest(&x, reach(&cov, &l0, self.noise)) else { continue };
                let Some((nn, thick, k)) = near.normal(i) else { continue };
                let l = cross(&l0, &nn);
                row.push(([l[0], l[1], l[2], nn[0], nn[1], nn[2]], dot(&sub(&x, &near.pts[i]), &nn), near.var[i] + thick, (each / k).min(1.0)));
            }
            n = row.len();
            // 잡음: 어긋남의 중앙값(정규분포의 0.6745 σ)에서 면 쪽 몫을 뺌
            let mut e: Vec<f64> = row.iter().map(|x| x.1.abs()).collect();
            e.sort_unstable_by(f64::total_cmp);
            if let Some(m) = e.get(e.len() / 2) {
                self.noise = (m / 0.6745).powi(2).max(1e-6 / 12.0);
            }
            let mut a = [[0.0; 6]; 6];
            let mut b = [0.0; 6];
            for (j, e, v, share) in &row {
                let v = self.noise + v;
                // 코시 무게: 옮겨진 물체 · 새 물체의 점이 끌지 못하게
                let wt = share / v / (1.0 + e * e / v);
                for m in 0..6 {
                    b[m] -= wt * j[m] * e;
                    for n in 0..6 {
                        a[m][n] += wt * j[m] * j[n];
                    }
                }
            }
            for m in 0..3 {
                a[m][m] += 1.0 / prior.1;
                b[m] -= dv[m] / prior.1;
                a[m + 3][m + 3] += 1.0 / prior.0;
                b[m + 3] -= dp[m] / prior.0;
            }
            let (Some(s), Some(v)) = (solve6(&a, &b), inv6(&a)) else { break };
            cov = v;
            let turn = [s[0], s[1], s[2]];
            let d = rot(&turn);
            dr = mm(&d, &dr);
            dp = add(&mv(&d, &dp), &[s[3], s[4], s[5]]);
            dv = add(&dv, &turn);
            // 불확실도의 1/10 보다 덜 움직이면 끝
            if (0..6).all(|i| s[i] * s[i] < 0.01 * cov[i][i]) {
                break;
            }
        }
        (dr, dp, dv, cov, n)
    }
}

/// 물체를 본 점을 그 몸에 합칠 때: 몸의 작은 움직임(x → R x + t)과 더할 점
pub struct Join {
    pub r: M3,
    pub t: V3,
    /// 몸 가운데의 움직임(m), 잡음보다 큼
    pub shift: f64,
    pub moved: bool,
    /// 점마다 더하나: 몸의 면과 잡음 안에서 같은 면이거나 몸에 면이 없던 자리. 몸의 면 곁에 나란한 둘째 겹은 뺀다
    pub add: Vec<bool>,
}

/// 옮긴 적 있는 물체의 몸(지금 자세의 칸 점)을 새로 본 점에 맞춘다. cell_m: 몸의 칸(m) = 앞 자세의 거칠기.
/// 볼 것이 없는 방향(고리의 돎)은 그대로. 맞춘 뒤에도 잡음 · 칸보다 어긋나면 자세를 모르는 것(아무것도 더하지 않음): Err(남은 어긋남 m, 나올 만한 어긋남 m, χ²)
pub fn join(body: &[V3], obs: &[V3], cell_m: f64) -> Result<Join, (f64, f64, f64)> {
    if body.is_empty() || obs.is_empty() {
        return Err((0.0, 0.0, 0.0));
    }
    let mut v = View::default();
    for p in obs {
        let e = v.cells.entry(cell(p, VOX)).or_insert(Cell { sum: [0.0; 3], w: 0.0 });
        e.sum = add(&e.sum, p);
        e.w += 1.0;
    }
    // 깊이 잡음: 본 칸들이 제 둘레 면에서 벗어난 두께의 중앙값, 깊이 한 단(1 mm)의 반올림이 바닥
    let mut seen: Vec<(Key, V3)> = v.cells.iter().map(|(k, c)| (*k, c.sum.map(|x| x / c.w))).collect();
    seen.sort_unstable_by_key(|x| x.0);
    let n = seen.len();
    let mut near = Near::new(seen.into_iter().map(|x| x.1).collect(), vec![0.0; n], PATCH);
    let mut thick: Vec<f64> = (0..n).step_by(n.div_ceil(N)).filter_map(|i| near.normal(i).map(|x| x.1)).collect();
    thick.sort_unstable_by(f64::total_cmp);
    let sensor = thick.get(thick.len() / 2).copied().unwrap_or(0.0).max(1e-6 / 12.0);
    v.noise = sensor;
    for c in v.cells.values_mut() {
        (c.sum, c.w) = (c.sum.map(|x| x / sensor), c.w / sensor);
    }
    let c = body.iter().fold([0.0; 3], |a, p| add(&a, p)).map(|x| x / body.len() as f64);
    let far = body.iter().map(|p| norm(&sub(p, &c))).fold(cell_m, f64::max);
    let prior = (cell_m * cell_m, (cell_m / far).powi(2));
    let (r, dp, dv, _, n) = v.solve(body, &c, prior);
    let chi = dot(&dp, &dp) / prior.0 + dot(&dv, &dv) / prior.1;
    // 나올 만한 어긋남: 본 점의 깊이 잡음과, 칸 하나로 뭉뚱그린 몸의 자리(칸 / √12)
    let expect = sensor + cell_m * cell_m / 12.0;
    if n == 0 || chi > CHI6 || v.noise > expect {
        return Err((v.noise.sqrt(), expect.sqrt(), chi));
    }
    let t = sub(&add(&c, &dp), &mv(&r, &c));
    let mut near = Near::new(body.iter().map(|p| add(&mv(&r, p), &t)).collect(), vec![0.0; body.len()], PATCH);
    let add = obs.iter().map(|x| {
        let Some(i) = near.closest(x, PATCH) else { return true };
        let Some((n, thick, _)) = near.normal(i) else { return true };
        dot(&sub(x, &near.pts[i]), &n).powi(2) <= CONF * CONF * (v.noise + thick)
    }).collect();
    let shift = norm(&dp);
    Ok(Join { r, t, shift, moved: shift * shift > v.noise, add })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 6 × 4 × 5 cm 상자의 윗면과 두 옆면(칸 step)
    fn faces(step: f64) -> Vec<V3> {
        let n = |l: f64| (l / step).round() as i32;
        let mut p = vec![];
        for i in 0..=n(0.06) {
            for j in 0..=n(0.04) {
                p.push([i as f64 * step, j as f64 * step, 0.05]);
            }
            for k in 0..=n(0.05) {
                p.push([i as f64 * step, 0.0, k as f64 * step]);
            }
        }
        for j in 0..=n(0.04) {
            for k in 0..=n(0.05) {
                p.push([0.0, j as f64 * step, k as f64 * step]);
            }
        }
        p
    }

    #[test]
    fn a_body_is_drawn_onto_the_view_and_takes_no_second_layer() {
        // 몸이 본 것에서 3 mm · 2° 어긋남: 붙인 뒤 같은 면의 점은 더하고 어긋난 겹은 만들지 않음
        let r = rot(&[0.0, 0.0, 0.035]);
        let obs = faces(0.0015);
        let body: Vec<V3> = faces(0.006).iter().map(|p| add(&mv(&r, p), &[0.002, -0.002, 0.001])).collect();
        let j = join(&body, &obs, 0.006).unwrap_or_else(|e| panic!("{e:?}"));
        assert!(j.moved);
        let off = faces(0.006).iter().zip(&body).map(|(a, b)| norm(&sub(a, &add(&mv(&j.r, b), &j.t)))).fold(0.0, f64::max);
        assert!(off < 0.0015, "{off}");
        assert!(j.add.iter().filter(|x| **x).count() * 10 > obs.len() * 9);
        // 몸 곁 4 mm 에 나란한 겹은 더하지 않음, 몸에서 먼 새 면은 더함
        let mut more = obs.clone();
        let (a, b) = (more.len(), 100);
        more.extend((0..b).map(|i| [0.01 + 0.003 * (i % 10) as f64, 0.01 + 0.002 * (i / 10) as f64, 0.054]));
        more.extend((0..b).map(|i| [0.01 + 0.003 * (i % 10) as f64, 0.055, 0.002 * (i / 10) as f64]));
        let j = join(&body, &more, 0.006).unwrap_or_else(|e| panic!("{e:?}"));
        assert!(j.add[a..a + b].iter().all(|x| !x) && j.add[a + b..].iter().all(|x| *x));
        // 딴 물체(3 cm 옆)에는 붙지 않음
        let far: Vec<V3> = faces(0.0015).iter().map(|p| add(p, &[0.0, 0.0, 0.03])).filter(|p| p[2] > 0.079).collect();
        assert!(join(&body, &far, 0.006).is_err());
    }
}
