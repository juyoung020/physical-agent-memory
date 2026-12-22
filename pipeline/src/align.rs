//! 고정 팔의 장면을 이미 본 것에 맞춤: 관절값 × 손목 카메라 보정으로 구한 카메라 자세는 팔 모양에 따라 몇 mm 어긋난다
//! (실물 chain3: 세 자리에서 본 같은 테이프 고리가 5–11 mm 떨어져 보임). 그대로 더하면 물체가 자리마다 겹쳐 커지고, 한 물체가 둘로
//! 갈렸다가 합쳐지며 모양이 깨진다.
//!
//! 장면마다 깊이 점을 앞 장면들이 쌓은 면(VOX 칸)에 점–면 거리로 맞춰 카메라 자세를 고친다(6 자유도 최대 사후 확률). 정해 둔 한계 대신 잰 잡음이 정한다:
//! - 관절값 자세의 믿음 [`POSE`]: 여러 자리에서 잰 어긋남의 퍼짐. 볼 것이 없는 방향(맨 책상의 가로)은 관절값에 남는다.
//! - 깊이 잡음: 그 장면의 남은 어긋남(중앙값)에서.
//! - 짝 찾는 거리: 지금 자세 불확실도 + 잡음의 CONF 배(맞을수록 좁아짐).
//! - 받아들임: 고친 만큼이 POSE 에서 나올 만한가(χ²). 아니면 관절값 자세를 그대로 쓰고 면에 더하지 않는다.
//! - 지도의 자리: 본 자세들의 관절값 어긋남이 무게 평균으로 0 이 되는 곳([`View::center`]). 첫 자세의 어긋남을 떠안지 않아 팔의 좌표에 머문다.
//! - 기준이 되는 장면: 움직임 × 시각 어긋남(LAG)이 깊이 잡음보다 작을 때(카메라가 서 있음)만 면에 더함.

use crate::depth::{Depth, NEAR};
use crate::geom::*;

/// 면 칸(m): 해상도. 손목 카메라의 화소 간격(0.4 mm)을 평균하는 크기
const VOX: f64 = 0.003;
/// 법선을 구하는 둘레(m): 칸 세 개 남짓
const PATCH: f64 = 0.008;
/// 관절값 자세의 표준편차(m · rad): 실물 자리들에서 잰 어긋남
pub const POSE: (f64, f64) = (0.005, 0.015);
/// 깊이와 관절값의 시각 어긋남(초): 실물에서 잰 퍼짐
const LAG: f64 = 0.03;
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

/// 앞 장면들이 쌓은 면
#[derive(Default)]
pub struct View {
    cells: FastMap<Key, Cell>,
    /// 깊이 잡음의 분산(m²), 장면마다 새로 잰 값
    noise: f64,
    /// 기준이 된 자세들(서로 다른 팔 모양)
    poses: Vec<Seen>,
}

/// 기준이 된 자세 하나: 카메라 자리와 보는 쪽(관절값), 본 것의 점 넷(가운데 · 퍼진 만큼 떨어진 셋)의 관절값 자리 → 지도 자리, 무게(1/분산)
struct Seen {
    p: V3,
    z: V3,
    at: [(V3, V3); 4],
    w: f64,
}

/// 한 장면을 맞춘 결과
#[derive(Clone, Copy, Debug)]
pub struct Fit {
    /// 고친 카메라 → 세계
    pub r: M3,
    pub p: V3,
    /// 본 것의 가운데에서 움직인 자리(m) · 돌림 벡터(rad)
    pub shift: V3,
    pub turn: V3,
    /// 깊이 잡음(m) · 짝 수 · χ²
    pub noise: f64,
    pub n: usize,
    pub chi: f64,
    /// 맞춘 자세를 씀(아니면 r · p 는 받은 그대로)
    pub ok: bool,
    /// 면에 더함
    pub kept: bool,
    /// 지도를 이만큼 옮겨야 함(x → R x + t): 자세들의 평균 자리로. r · p 에는 이미 들어 있음
    pub shift_all: Option<(M3, V3)>,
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

/// 깊이 → 카메라 좌표 점(VOX 칸 평균, 화소 수). skip: 쓰지 않을 화소(로봇 자신)
fn cloud(depth: &Depth, k: [f64; 4], w: usize, h: usize, far: f64, skip: &dyn Fn(usize) -> bool) -> Vec<(V3, f64)> {
    let mut m: FastMap<Key, (V3, f64)> = FastMap::default();
    for v in (1..h).step_by(2) {
        for u in (1..w).step_by(2) {
            let i = v * w + u;
            let z = depth.at(i) as f64;
            if !(NEAR..far).contains(&z) || skip(i) {
                continue;
            }
            let p = [(u as f64 - k[2]) / k[0] * z, (v as f64 - k[3]) / k[1] * z, z];
            let e = m.entry(cell(&p, VOX)).or_insert(([0.0; 3], 0.0));
            e.0 = add(&e.0, &p);
            e.1 += 1.0;
        }
    }
    // 화소 하나뿐인 칸은 물체 가장자리에서 날아다니는 점
    let mut c: Vec<(Key, V3, f64)> = m.into_iter().filter(|x| x.1.1 > 1.0).map(|(k, (s, n))| (k, s.map(|x| x / n), n)).collect();
    c.sort_unstable_by_key(|x| x.0);
    c.into_iter().map(|x| (x.1, x.2)).collect()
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
    /// 장면을 쌓은 면에 맞춘다. r · p: 관절값으로 구한 카메라 → 세계, far: 쓰는 깊이 끝(m), speed: 카메라 빠르기(m/s)
    #[allow(clippy::too_many_arguments)]
    pub fn fit(&mut self, depth: &Depth, k: [f64; 4], w: usize, h: usize, far: f64, skip: &dyn Fn(usize) -> bool, r: &M3, p: &V3, speed: f64) -> Fit {
        // 깊이 한 단(1 mm)의 반올림 잡음이 바닥
        let step = 0.001f64;
        self.noise = self.noise.max(step * step / 12.0);
        let mut out = Fit { r: *r, p: *p, shift: [0.0; 3], turn: [0.0; 3], noise: self.noise.sqrt(), n: 0, chi: 0.0, ok: false, kept: false, shift_all: None };
        let cam = cloud(depth, k, w, h, far, skip);
        if cam.is_empty() {
            return out;
        }
        // 움직이는 동안의 시각 어긋남이 자세를 더 흐리게 한다
        let blur = speed * LAG;
        let prior = (POSE.0 * POSE.0 + blur * blur, POSE.1 * POSE.1);
        let world: Vec<V3> = cam.iter().map(|q| add(&mv(r, &q.0), p)).collect();
        let c = world.iter().fold([0.0; 3], |a, p| add(&a, p)).map(|x| x / world.len() as f64);
        let mut cov = [[0.0; 6]; 6];
        let fresh = self.cells.is_empty();
        if !fresh {
            let (dr, dp, dv, cv, n) = self.solve(&world, &c, prior);
            (cov, out.n, out.noise) = (cv, n, self.noise.sqrt());
            out.chi = dot(&dp, &dp) / prior.0 + dot(&dv, &dv) / prior.1;
            (out.shift, out.turn, out.ok) = (dp, dv, out.chi <= CHI6);
            if out.ok {
                (out.r, out.p) = (mm(&dr, r), add(&add(&mv(&dr, &sub(p, &c)), &c), &dp));
            }
        }
        if (fresh || out.ok) && blur * blur < self.noise {
            out.kept = true;
            self.put(depth, k, w, h, skip, &cam, &out, &c, &cov);
            self.center(&world, &c, r, p, &mut out, prior.0 + spread(&cov, &[0.0; 3]) / 3.0);
        }
        out
    }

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

    /// 새 팔 모양이면 기준에 넣고, 자세들의 어긋남이 평균 0 이 되게 지도를 옮긴다
    fn center(&mut self, world: &[V3], c: &V3, r: &M3, p: &V3, out: &mut Fit, var: f64) {
        let sd: V3 = std::array::from_fn(|k| (world.iter().map(|x| (x[k] - c[k]).powi(2)).sum::<f64>() / world.len() as f64).sqrt());
        let to = |x: &V3| add(&mv(&out.r, &mv(&transpose(r), &sub(x, p))), &out.p);
        let at = [[0.0; 3], [sd[0], 0.0, 0.0], [0.0, sd[1], 0.0], [0.0, 0.0, sd[2].max(sd[0]).max(sd[1])]].map(|d| add(c, &d)).map(|x| (x, to(&x)));
        let now = Seen { p: *p, z: [r[0][2], r[1][2], r[2][2]], at, w: 1.0 / var };
        // 관절값 자세의 믿음보다 덜 움직인 카메라는 같은 팔 모양(어긋남도 같음): 새로 잰 것으로 바꿈
        let same = |s: &Seen| norm(&sub(&s.p, &now.p)) < CONF * POSE.0 && norm(&sub(&s.z, &now.z)) < CONF * POSE.1;
        match self.poses.iter().position(same) {
            Some(i) => self.poses[i] = now,
            None => self.poses.push(now),
        }
        // Σ w |G(지도 자리) − 관절값 자리|² 를 가장 작게 하는 작은 돎 · 이동 G
        let n = self.poses.len() as f64;
        let o = self.poses.iter().fold([0.0; 3], |a, s| add(&a, &s.at[0].1)).map(|x| x / n);
        let (mut a, mut b) = ([[0.0; 6]; 6], [0.0; 6]);
        for s in &self.poses {
            for (x, y) in &s.at {
                let (l, e) = (sub(y, &o), sub(x, y));
                let j = [[0.0, l[2], -l[1], 1.0, 0.0, 0.0], [-l[2], 0.0, l[0], 0.0, 1.0, 0.0], [l[1], -l[0], 0.0, 0.0, 0.0, 1.0]];
                for (j, e) in j.iter().zip(e) {
                    for m in 0..6 {
                        b[m] += s.w * j[m] * e;
                        for n in 0..6 {
                            a[m][n] += s.w * j[m] * j[n];
                        }
                    }
                }
            }
        }
        let Some(g) = solve6(&a, &b) else { return };
        let gr = rot(&[g[0], g[1], g[2]]);
        let gt = sub(&add(&o, &[g[3], g[4], g[5]]), &mv(&gr, &o));
        let go = |x: &V3| add(&mv(&gr, x), &gt);
        // 깊이 잡음보다 덜 옮길 것이면 둔다
        if self.poses.iter().flat_map(|s| &s.at).all(|(_, y)| norm(&sub(&go(y), y)).powi(2) < self.noise) {
            return;
        }
        for s in &mut self.poses {
            for q in &mut s.at {
                q.1 = go(&q.1);
            }
        }
        let mut old: Vec<(Key, Cell)> = self.cells.drain().collect();
        old.sort_unstable_by_key(|x| x.0);
        for (_, e) in old {
            let x = go(&e.sum.map(|x| x / e.w));
            let n = self.cells.entry(cell(&x, VOX)).or_insert(Cell { sum: [0.0; 3], w: 0.0 });
            n.sum = add(&n.sum, &x.map(|v| v * e.w));
            n.w += e.w;
        }
        (out.r, out.p) = (mm(&gr, &out.r), go(&out.p));
        out.shift_all = Some((gr, gt));
    }

    /// 맞춘 장면을 면에 더하고, 시선이 지나간 면은 지움
    #[allow(clippy::too_many_arguments)]
    fn put(&mut self, depth: &Depth, k: [f64; 4], w: usize, h: usize, skip: &dyn Fn(usize) -> bool, cam: &[(V3, f64)], at: &Fit, c: &V3, cov: &M6) {
        let rt = transpose(&at.r);
        let noise = self.noise;
        self.cells.retain(|_, e| {
            let x = e.sum.map(|x| x / e.w);
            let q = mv(&rt, &sub(&x, &at.p));
            if q[2] < NEAR {
                return true;
            }
            let (u, v) = (k[0] * q[0] / q[2] + k[2], k[1] * q[1] / q[2] + k[3]);
            if u < 0.0 || v < 0.0 || u >= w as f64 || v >= h as f64 {
                return true;
            }
            let i = v as usize * w + u as usize;
            let z = depth.at(i) as f64;
            // 칸 크기만큼은 같은 면
            z <= 0.0 || skip(i) || z <= q[2] + VOX + CONF * (noise + 1.0 / e.w + spread(cov, &sub(&x, c))).sqrt()
        });
        for (q, n) in cam {
            let x = add(&mv(&at.r, q), &at.p);
            let wt = 1.0 / (noise / n + spread(cov, &sub(&x, c)));
            let e = self.cells.entry(cell(&x, VOX)).or_insert(Cell { sum: [0.0; 3], w: 0.0 });
            e.sum = add(&e.sum, &x.map(|v| v * wt));
            e.w += wt;
        }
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

/// 옮긴 적 있는 물체의 몸(지금 자세의 칸 점)을 새로 본 점에 맞춘다. cell_m: 몸의 칸(m) = 앞 자세의 거칠기, sensor: 깊이 잡음의 분산(m²).
/// 볼 것이 없는 방향(고리의 돎)은 그대로. 맞춘 뒤에도 잡음보다 어긋나면 자세를 모르는 것: None(아무것도 더하지 않음)
pub fn join(body: &[V3], obs: &[V3], cell_m: f64, sensor: f64) -> Option<Join> {
    if body.is_empty() || obs.is_empty() {
        return None;
    }
    let mut v = View { noise: sensor, ..Default::default() };
    for p in obs {
        let e = v.cells.entry(cell(p, VOX)).or_insert(Cell { sum: [0.0; 3], w: 0.0 });
        e.sum = add(&e.sum, &p.map(|x| x / sensor));
        e.w += 1.0 / sensor;
    }
    let c = body.iter().fold([0.0; 3], |a, p| add(&a, p)).map(|x| x / body.len() as f64);
    let far = body.iter().map(|p| norm(&sub(p, &c))).fold(cell_m, f64::max);
    let prior = (cell_m * cell_m, (cell_m / far).powi(2));
    let (r, dp, dv, _, n) = v.solve(body, &c, prior);
    let chi = dot(&dp, &dp) / prior.0 + dot(&dv, &dv) / prior.1;
    if n == 0 || chi > CHI6 || v.noise > CONF * CONF * sensor {
        return None;
    }
    let t = sub(&add(&c, &dp), &mv(&r, &c));
    let mut near = Near::new(body.iter().map(|p| add(&mv(&r, p), &t)).collect(), vec![0.0; body.len()], PATCH);
    let add = obs.iter().map(|x| {
        let Some(i) = near.closest(x, PATCH) else { return true };
        let Some((n, thick, _)) = near.normal(i) else { return true };
        dot(&sub(x, &near.pts[i]), &n).powi(2) <= CONF * CONF * (v.noise + thick)
    }).collect();
    let shift = norm(&dp);
    Some(Join { r, t, shift, moved: shift * shift > v.noise, add })
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 320;
    const H: usize = 240;
    const K: [f64; 4] = [307.0, 307.0, 160.0, 120.0];

    /// 책상(z = 0)과 상자들(가운데 x · y, 반 크기, 높이)을 자세 (r, p) 에서 본 깊이(1 mm 단)
    fn look(r: &M3, p: &V3, boxes: &[([f64; 2], [f64; 2], f64)]) -> Depth {
        let d = (0..W * H).map(|i| {
            let ray = mv(r, &[((i % W) as f64 - K[2]) / K[0], ((i / W) as f64 - K[3]) / K[1], 1.0]);
            let mut z = -p[2] / ray[2];
            for (c, h, top) in boxes {
                // 축에 나란한 상자와 만나는 가장 가까운 자리
                let (lo, hi) = ([c[0] - h[0], c[1] - h[1], 0.0], [c[0] + h[0], c[1] + h[1], *top]);
                let (mut a, mut b) = (0.0f64, f64::MAX);
                for k in 0..3 {
                    let (s, e) = ((lo[k] - p[k]) / ray[k], (hi[k] - p[k]) / ray[k]);
                    (a, b) = (a.max(s.min(e)), b.min(s.max(e)));
                }
                if a < b {
                    z = z.min(a);
                }
            }
            (z * 1000.0).round() as u16
        }).collect::<Vec<u16>>();
        Depth::Raw { d: d.into(), per_m: 1000.0, model: false }
    }
    /// (x, y, 0) 를 dist 떨어져 기울여 보는 자세
    fn cam(x: f64, y: f64, lean: [f64; 2], dist: f64) -> (M3, V3) {
        let down = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];
        let r = mm(&rot(&[lean[0], lean[1], 0.0]), &down);
        (r, [x - dist * r[0][2], y - dist * r[1][2], -dist * r[2][2]])
    }
    /// 관절값 자세의 어긋남: 본 자리 (x, y, 0) 둘레로 dv 돌고 dp 옮김
    fn off(c: &(M3, V3), at: [f64; 2], dv: V3, dp: V3) -> (M3, V3) {
        let (d, o) = (rot(&dv), [at[0], at[1], 0.0]);
        (mm(&d, &c.0), add(&add(&mv(&d, &sub(&c.1, &o)), &o), &dp))
    }
    /// 참 자세와 다른 만큼: 본 자리에서의 이동(m)
    fn miss(f: (&M3, &V3), c: &(M3, V3), x: &V3) -> f64 {
        let q = mv(&transpose(&c.0), &sub(x, &c.1));
        norm(&sub(&add(&mv(f.0, &q), f.1), x))
    }
    const SCENE: [([f64; 2], [f64; 2], f64); 3] = [([0.25, 0.0], [0.03, 0.02], 0.04), ([0.31, 0.05], [0.02, 0.03], 0.025), ([0.22, 0.07], [0.015, 0.025], 0.06)];

    #[test]
    fn a_view_from_another_posture_is_brought_onto_the_first() {
        let (a, b) = (cam(0.26, 0.03, [0.0, 0.0], 0.27), cam(0.27, 0.03, [0.35, -0.2], 0.27));
        let mut v = View::default();
        assert!(v.fit(&look(&a.0, &a.1, &SCENE), K, W, H, 0.6, &|_| false, &a.0, &a.1, 0.0).kept);
        // 5 mm · 1° 어긋난 둘째 자세
        let bad = off(&b, [0.26, 0.03], [0.01, 0.0, 0.014], [0.003, -0.004, 0.002]);
        let f = v.fit(&look(&b.0, &b.1, &SCENE), K, W, H, 0.6, &|_| false, &bad.0, &bad.1, 0.0);
        assert!(f.ok && f.kept, "{f:?}");
        // 둘이 하나로 겹치고, 지도는 두 자세의 가운데에: 첫 자세도 둘째도 어긋남을 반씩
        let (g, t) = f.shift_all.expect("평균 자리로 옮김");
        let x = [0.26, 0.03, 0.02];
        let first = sub(&add(&mv(&g, &x), &t), &x);
        let q = mv(&transpose(&b.0), &sub(&x, &b.1));
        let second = sub(&add(&mv(&f.r, &q), &f.p), &x);
        assert!(norm(&sub(&first, &second)) < 0.001, "{first:?} {second:?}");
        let full = miss((&bad.0, &bad.1), &b, &x);
        assert!((norm(&first) - full / 2.0).abs() < 0.001, "{} / {full}", norm(&first));
        // 같은 두 자세를 되풀이해 봐도 지도가 밀리지 않음
        let at = |v: &View| v.poses[0].at[0].1;
        let was = at(&v);
        for _ in 0..30 {
            v.fit(&look(&a.0, &a.1, &SCENE), K, W, H, 0.6, &|_| false, &a.0, &a.1, 0.0);
            v.fit(&look(&b.0, &b.1, &SCENE), K, W, H, 0.6, &|_| false, &bad.0, &bad.1, 0.0);
        }
        assert!(norm(&sub(&at(&v), &was)) < 0.0005, "{:?} → {:?}", was, at(&v));
    }

    #[test]
    fn what_the_view_cannot_tell_stays_with_the_joints() {
        // 맨 책상: 높이 · 기울기는 고치고 가로는 관절값대로
        let c = cam(0.26, 0.03, [0.2, 0.0], 0.27);
        let mut v = View::default();
        v.fit(&look(&c.0, &c.1, &[]), K, W, H, 0.6, &|_| false, &c.0, &c.1, 0.0);
        let bad = off(&c, [0.26, 0.03], [0.0; 3], [0.004, 0.0, 0.003]);
        let f = v.fit(&look(&c.0, &c.1, &[]), K, W, H, 0.6, &|_| false, &bad.0, &bad.1, 0.0);
        assert!(f.ok && f.shift[0].abs() < 0.001 && (f.shift[2] + 0.003).abs() < 0.0007, "{f:?}");
    }

    #[test]
    fn a_moved_object_does_not_pull_and_a_moving_camera_is_no_reference() {
        let c = cam(0.26, 0.03, [0.2, 0.0], 0.27);
        let mut v = View::default();
        // 움직이는 카메라의 장면은 기준이 되지 않음
        assert!(!v.fit(&look(&c.0, &c.1, &SCENE), K, W, H, 0.6, &|_| false, &c.0, &c.1, 0.2).kept && v.cells.is_empty());
        v.fit(&look(&c.0, &c.1, &SCENE), K, W, H, 0.6, &|_| false, &c.0, &c.1, 0.0);
        let mut moved = SCENE;
        moved[0].0 = [0.257, 0.004];
        let f = v.fit(&look(&c.0, &c.1, &moved), K, W, H, 0.6, &|_| false, &c.0, &c.1, 0.0);
        assert!(f.ok && norm(&f.shift) < 0.0015, "{f:?}");
    }
}
