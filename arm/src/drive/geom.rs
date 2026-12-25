//! 물체 생김새를 데이터로(pam-arm drive 의 shape · grasps · probe · 접촉 부위 이름). 좌표는 물체 틀 = 놓인 자리의 세계(m).
//!
//! - 모양 출처 둘: 메쉬(시뮬 장면의 진짜 메쉬, 또는 기억의 물체 메쉬 = 실물 팔이 가질 모양)와 물리 충돌 모양(볼록 조각들, `phys::hull_pieces`).
//!   물리 조각은 속 빈 곳 · 손잡이 구멍을 비워 두고, 오목한 곳을 4 mm 안쪽까지만 덮는다: 시뮬에서 턱이 실제로 닿는 면은 물리 쪽이다.
//! - 높이 3 mm 마다 1 mm 격자 단면(메쉬 = 짝홀 채우기, 물리 = 조각마다 자른 볼록 다각형의 합) → 몸통 가운데(높이마다 원 맞춤), 바깥 · 안쪽 반지름, 벽 두께,
//!   테 높이, 손잡이(방위 · 높이 · 튀어나옴 · 구멍), 부피 가운데.
//! - 쥘 자리(pinch): 위에서 내려오는 두 턱 기준으로, 턱 사이에 들 재료 구간(씨앗 구간에 걸친 재료 덩어리)과 그 양쪽 턱 자리(턱 두께 + 여유)가
//!   손끝 높이부터 물체 꼭대기까지 비었는지 본다. 닿는 점 · 닿는 면 크기 · 필요한 벌림을 낸다.
use kin::V3;

/// 단면 격자 칸(m)
pub const RES: f64 = 0.001;
/// 단면 높이 간격(m)
const STEP_Z: f64 = 0.003;
/// 방위 수(5°)
const NB: usize = 72;
/// 반지름 따라 걷는 걸음(m)
const DR: f64 = 0.0005;

// ------------------------------------------------------------------ 단면 격자

#[derive(Clone)]
pub struct Grid {
    x0: f64,
    y0: f64,
    nx: usize,
    ny: usize,
    m: Vec<bool>,
}

impl Grid {
    fn empty(lo: V3, hi: V3) -> Grid {
        let pad = 4.0 * RES;
        let (x0, y0) = (lo[0] - pad, lo[1] - pad);
        let nx = ((hi[0] - lo[0] + 2.0 * pad) / RES).ceil() as usize + 1;
        let ny = ((hi[1] - lo[1] + 2.0 * pad) / RES).ceil() as usize + 1;
        Grid { x0, y0, nx, ny, m: vec![false; nx * ny] }
    }
    pub fn at(&self, x: f64, y: f64) -> bool {
        let (i, j) = (((x - self.x0) / RES).floor(), ((y - self.y0) / RES).floor());
        if i < 0.0 || j < 0.0 {
            return false;
        }
        let (i, j) = (i as usize, j as usize);
        i < self.nx && j < self.ny && self.m[j * self.nx + i]
    }
    fn cy(&self, j: usize) -> f64 {
        self.y0 + (j as f64 + 0.5) * RES
    }
    /// 한 줄(j)을 짝홀 규칙으로 채운다: 정렬한 교차 x 의 (0,1) (2,3) … 사이 칸 가운데
    fn fill_row(&mut self, j: usize, xs: &mut [f64]) {
        xs.sort_by(f64::total_cmp);
        for k in (0..xs.len().saturating_sub(1)).step_by(2) {
            let i0 = ((xs[k] - self.x0) / RES - 0.5).ceil().max(0.0) as usize;
            let i1 = ((xs[k + 1] - self.x0) / RES - 0.5).floor();
            if i1 < 0.0 {
                continue;
            }
            for i in i0..=(i1 as usize).min(self.nx - 1) {
                self.m[j * self.nx + i] = true;
            }
        }
    }
    /// 2 차원 선분들(닫힌 고리)을 짝홀로 채운다
    fn fill_segments(&mut self, segs: &[[f64; 4]]) {
        let mut rows: Vec<Vec<f64>> = vec![vec![]; self.ny];
        for s in segs {
            let (ya, yb) = (s[1].min(s[3]), s[1].max(s[3]));
            let j0 = ((ya - self.y0) / RES - 0.5).ceil().max(0.0) as usize;
            let j1 = ((yb - self.y0) / RES - 0.5).floor();
            if j1 < 0.0 {
                continue;
            }
            for j in j0..=(j1 as usize).min(self.ny - 1) {
                let y = self.cy(j);
                if (s[1] > y) != (s[3] > y) {
                    rows[j].push(s[0] + (y - s[1]) / (s[3] - s[1]) * (s[2] - s[0]));
                }
            }
        }
        for (j, mut xs) in rows.into_iter().enumerate() {
            if xs.len() >= 2 {
                self.fill_row(j, &mut xs);
            }
        }
    }
    pub fn area(&self) -> f64 {
        self.m.iter().filter(|&&b| b).count() as f64 * RES * RES
    }
    /// 재료 칸 가운데들
    fn cells(&self) -> impl Iterator<Item = [f64; 2]> + '_ {
        self.m.iter().enumerate().filter(|(_, b)| **b).map(|(k, _)| [self.x0 + ((k % self.nx) as f64 + 0.5) * RES, self.y0 + ((k / self.nx) as f64 + 0.5) * RES])
    }
    fn centroid(&self) -> Option<[f64; 2]> {
        let (mut sx, mut sy, mut n) = (0.0, 0.0, 0.0);
        for p in self.cells() {
            (sx, sy, n) = (sx + p[0], sy + p[1], n + 1.0);
        }
        (n > 0.0).then(|| [sx / n, sy / n])
    }
    /// 방향 u(가로 단위) 따라 재료의 (가장 작은, 가장 큰) 투영(칸 반 폭 포함)
    fn support(&self, u: [f64; 2]) -> Option<(f64, f64)> {
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for p in self.cells() {
            let s = p[0] * u[0] + p[1] * u[1];
            (lo, hi) = (lo.min(s), hi.max(s));
        }
        lo.is_finite().then_some((lo - RES / 2.0, hi + RES / 2.0))
    }
    /// 점 o 에서 방향 d 로 걸은 재료 구간들(시작, 끝 거리 m), 길이 len 까지
    fn runs(&self, o: [f64; 2], d: [f64; 2], from: f64, len: f64) -> Vec<(f64, f64)> {
        let mut out = vec![];
        let mut cur: Option<f64> = None;
        let n = ((len - from) / DR).ceil() as usize;
        for k in 0..=n {
            let s = from + k as f64 * DR;
            let inside = self.at(o[0] + d[0] * s, o[1] + d[1] * s);
            match (inside, cur) {
                (true, None) => cur = Some(s),
                (false, Some(a)) => {
                    out.push((a, s - DR));
                    cur = None;
                }
                _ => {}
            }
        }
        if let Some(a) = cur {
            out.push((a, len));
        }
        out
    }
}

// ------------------------------------------------------------------ 모양 출처

/// 볼록 조각 하나: 점들의 볼록 껍질 면(n · x ≤ h)
struct Piece {
    planes: Vec<(V3, f64)>,
    z0: f64,
    z1: f64,
}

/// 방향 n 개(피보나치 구) + 축 6 개
fn directions(n: usize) -> Vec<V3> {
    let mut d: Vec<V3> = (0..n)
        .map(|i| {
            let z = 1.0 - (2.0 * i as f64 + 1.0) / n as f64;
            let r = (1.0 - z * z).sqrt();
            let a = i as f64 * std::f64::consts::PI * (3.0 - 5f64.sqrt());
            [r * a.cos(), r * a.sin(), z]
        })
        .collect();
    d.extend([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]);
    d
}

/// 볼록 껍질의 바깥 법선 단위 면 평면 (n, h)
fn hull3d(p: &[V3]) -> Option<Vec<(V3, f64)>> {
    let f = hull_faces(p)?;
    Some(f.iter().map(|t| { let m = kin::unit(kin::cross(kin::sub(t[1], t[0]), kin::sub(t[2], t[0]))); (m, kin::dot(m, t[0])) }).collect())
}

/// 3 차원 볼록 껍질(점 하나씩 더하기)의 면(바깥으로 감김). 점이 한 평면에 몰리면 None
pub fn hull_faces(p: &[V3]) -> Option<Vec<[V3; 3]>> {
    let n = p.len();
    if n < 4 {
        return None;
    }
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for q in p {
        for k in 0..3 {
            lo[k] = lo[k].min(q[k]);
            hi[k] = hi[k].max(q[k]);
        }
    }
    let scale = (0..3).map(|k| hi[k] - lo[k]).fold(0.0, f64::max);
    let eps = 1e-9 * scale.max(1e-6);
    // 처음 사면체: 가장 먼 두 점 → 그 선에서 가장 먼 점 → 그 면에서 가장 먼 점
    let i0 = 0;
    let i1 = (0..n).max_by(|&a, &b| kin::norm(kin::sub(p[a], p[i0])).total_cmp(&kin::norm(kin::sub(p[b], p[i0])))).unwrap();
    let d01 = kin::sub(p[i1], p[i0]);
    let i2 = (0..n).max_by(|&a, &b| kin::norm(kin::cross(d01, kin::sub(p[a], p[i0]))).total_cmp(&kin::norm(kin::cross(d01, kin::sub(p[b], p[i0]))))).unwrap();
    let nn = kin::cross(d01, kin::sub(p[i2], p[i0]));
    if kin::norm(nn) < eps * scale {
        return None;
    }
    let i3 = (0..n).max_by(|&a, &b| kin::dot(nn, kin::sub(p[a], p[i0])).abs().total_cmp(&kin::dot(nn, kin::sub(p[b], p[i0])).abs())).unwrap();
    if kin::dot(nn, kin::sub(p[i3], p[i0])).abs() < eps * kin::norm(nn) {
        return None;
    }
    let mut faces: Vec<[usize; 3]> = vec![];
    let cen = kin::scale(kin::add(kin::add(p[i0], p[i1]), kin::add(p[i2], p[i3])), 0.25);
    let orient = |f: [usize; 3]| -> [usize; 3] {
        let m = kin::cross(kin::sub(p[f[1]], p[f[0]]), kin::sub(p[f[2]], p[f[0]]));
        if kin::dot(m, kin::sub(p[f[0]], cen)) < 0.0 { [f[0], f[2], f[1]] } else { f }
    };
    for f in [[i0, i1, i2], [i0, i1, i3], [i0, i2, i3], [i1, i2, i3]] {
        faces.push(orient(f));
    }
    let above = |f: &[usize; 3], q: V3| -> f64 {
        let m = kin::cross(kin::sub(p[f[1]], p[f[0]]), kin::sub(p[f[2]], p[f[0]]));
        kin::dot(m, kin::sub(q, p[f[0]])) / kin::norm(m).max(1e-300)
    };
    for (k, &q) in p.iter().enumerate() {
        if [i0, i1, i2, i3].contains(&k) {
            continue;
        }
        let vis: Vec<bool> = faces.iter().map(|f| above(f, q) > eps).collect();
        if !vis.iter().any(|&v| v) {
            continue;
        }
        let mut edges: Vec<(usize, usize)> = vec![];
        for (f, _) in faces.iter().zip(&vis).filter(|(_, v)| **v) {
            for e in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
                edges.push(e);
            }
        }
        let horizon: Vec<(usize, usize)> = edges.iter().copied().filter(|&(a, b)| !edges.contains(&(b, a))).collect();
        faces = faces.into_iter().zip(vis).filter(|(_, v)| !v).map(|(f, _)| f).collect();
        for (a, b) in horizon {
            faces.push([a, b, k]);
        }
    }
    Some(faces.iter().map(|f| f.map(|i| p[i])).collect())
}

impl Piece {
    /// 점들의 볼록 껍질. 한 평면에 몰린 점은 방향 dirs 의 지지 평면으로
    fn new(pts: &[V3], dirs: &[V3]) -> Piece {
        let planes = hull3d(pts).unwrap_or_else(|| dirs.iter().map(|d| (*d, pts.iter().map(|p| kin::dot(*d, *p)).fold(f64::NEG_INFINITY, f64::max))).collect());
        let z0 = pts.iter().map(|p| p[2]).fold(f64::INFINITY, f64::min);
        let z1 = pts.iter().map(|p| p[2]).fold(f64::NEG_INFINITY, f64::max);
        Piece { planes, z0, z1 }
    }
    /// 높이 z 의 단면(반시계 볼록 다각형): 넉넉한 네모를 평면마다 잘라 낸다
    fn slice(&self, z: f64, lo: V3, hi: V3) -> Vec<[f64; 2]> {
        let mut poly: Vec<[f64; 2]> = vec![[lo[0] - 0.01, lo[1] - 0.01], [hi[0] + 0.01, lo[1] - 0.01], [hi[0] + 0.01, hi[1] + 0.01], [lo[0] - 0.01, hi[1] + 0.01]];
        for (n, h) in &self.planes {
            let (a, b, c) = (n[0], n[1], h - n[2] * z);
            if a.hypot(b) < 1e-9 {
                if c < 0.0 {
                    return vec![];
                }
                continue;
            }
            let f = |p: &[f64; 2]| a * p[0] + b * p[1] - c;
            let mut out = Vec::with_capacity(poly.len() + 1);
            for k in 0..poly.len() {
                let (p, q) = (poly[k], poly[(k + 1) % poly.len()]);
                let (fp, fq) = (f(&p), f(&q));
                if fp <= 0.0 {
                    out.push(p);
                }
                if (fp <= 0.0) != (fq <= 0.0) {
                    let t = fp / (fp - fq);
                    out.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]);
                }
            }
            poly = out;
            if poly.len() < 3 {
                return vec![];
            }
        }
        poly
    }
}

enum Src {
    Mesh(Vec<[V3; 3]>),
    Pieces(Vec<Piece>),
}

/// 물체 하나의 모양(물체 틀, m)
pub struct Geo {
    src: Src,
    pub lo: V3,
    pub hi: V3,
}

impl Geo {
    pub fn mesh(tris: Vec<[V3; 3]>) -> Geo {
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for t in &tris {
            for v in t {
                for k in 0..3 {
                    lo[k] = lo[k].min(v[k]);
                    hi[k] = hi[k].max(v[k]);
                }
            }
        }
        Geo { src: Src::Mesh(tris), lo, hi }
    }
    /// 물리 볼록 조각(`phys::hull_pieces` 의 몸체 원점 c 와 조각마다 점, 몸체 틀)
    pub fn pieces(c: V3, pieces: &[Vec<V3>]) -> Geo {
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        let dirs = directions(96);
        let ps: Vec<Piece> = pieces
            .iter()
            .filter(|p| !p.is_empty())
            .map(|pts| {
                let w: Vec<V3> = pts.iter().map(|p| kin::add(*p, c)).collect();
                for p in &w {
                    for k in 0..3 {
                        lo[k] = lo[k].min(p[k]);
                        hi[k] = hi[k].max(p[k]);
                    }
                }
                Piece::new(&w, &dirs)
            })
            .collect();
        Geo { src: Src::Pieces(ps), lo, hi }
    }
    /// 물리 충돌 모양(볼록 조각)인가
    pub fn physics(&self) -> bool {
        matches!(self.src, Src::Pieces(_))
    }
    /// 높이 z 의 단면
    pub fn grid(&self, z: f64) -> Grid {
        let mut g = Grid::empty(self.lo, self.hi);
        let mut segs: Vec<[f64; 4]> = vec![];
        match &self.src {
            Src::Mesh(tris) => {
                for t in tris {
                    let up = t.map(|v| v[2] > z);
                    if up[0] == up[1] && up[1] == up[2] {
                        continue;
                    }
                    let mut pts = [[0.0; 2]; 2];
                    let mut n = 0;
                    for (a, b) in [(0, 1), (1, 2), (2, 0)] {
                        if up[a] != up[b] && n < 2 {
                            // 변 끝 순서를 정해 두 삼각형이 같은 변에서 비트까지 같은 점을 내게
                            let (p, q) = if (t[a][0], t[a][1], t[a][2]) < (t[b][0], t[b][1], t[b][2]) { (t[a], t[b]) } else { (t[b], t[a]) };
                            let f = (z - p[2]) / (q[2] - p[2]);
                            pts[n] = [p[0] + f * (q[0] - p[0]), p[1] + f * (q[1] - p[1])];
                            n += 1;
                        }
                    }
                    if n == 2 {
                        segs.push([pts[0][0], pts[0][1], pts[1][0], pts[1][1]]);
                    }
                }
            }
            Src::Pieces(ps) => {
                for s in ps.iter().filter(|s| z >= s.z0 - 1e-9 && z <= s.z1 + 1e-9) {
                    let poly = s.slice(z, self.lo, self.hi);
                    let n = poly.len();
                    if n < 3 {
                        continue;
                    }
                    let segs1: Vec<[f64; 4]> = (0..n).map(|k| [poly[k][0], poly[k][1], poly[(k + 1) % n][0], poly[(k + 1) % n][1]]).collect();
                    // 조각이 겹치는 곳: 조각들의 합집합(따로 채워 OR)
                    let mut g1 = Grid::empty(self.lo, self.hi);
                    g1.fill_segments(&segs1);
                    for (a, b) in g.m.iter_mut().zip(g1.m) {
                        *a |= b;
                    }
                }
                return g;
            }
        }
        g.fill_segments(&segs);
        g
    }
    /// 반직선 o + s·d(d 단위)가 처음 닿는 거리(m)와 바깥 법선
    pub fn ray(&self, o: V3, d: V3) -> Option<(f64, V3)> {
        let mut best: Option<(f64, V3)> = None;
        match &self.src {
            Src::Mesh(tris) => {
                for t in tris {
                    let (e1, e2) = (kin::sub(t[1], t[0]), kin::sub(t[2], t[0]));
                    let p = kin::cross(d, e2);
                    let det = kin::dot(e1, p);
                    if det.abs() < 1e-14 {
                        continue;
                    }
                    let s = kin::sub(o, t[0]);
                    let u = kin::dot(s, p) / det;
                    if !(0.0..=1.0).contains(&u) {
                        continue;
                    }
                    let q = kin::cross(s, e1);
                    let v = kin::dot(d, q) / det;
                    if v < 0.0 || u + v > 1.0 {
                        continue;
                    }
                    let tt = kin::dot(e2, q) / det;
                    if tt > 1e-6 && best.is_none_or(|b| tt < b.0) {
                        let mut n = kin::unit(kin::cross(e1, e2));
                        if kin::dot(n, d) > 0.0 {
                            n = kin::scale(n, -1.0);
                        }
                        best = Some((tt, n));
                    }
                }
            }
            Src::Pieces(ps) => {
                // 조각마다 지지 평면 교집합 자르기(Cyrus–Beck)
                for s in ps {
                    let planes = s.planes.iter().copied();
                    let (mut t0, mut t1, mut nin) = (f64::NEG_INFINITY, f64::INFINITY, [0.0; 3]);
                    let mut ok = true;
                    for (nn, c) in planes {
                        let den = kin::dot(nn, d);
                        let num = c - kin::dot(nn, o);
                        if den.abs() < 1e-14 {
                            if num < 0.0 {
                                ok = false;
                                break;
                            }
                            continue;
                        }
                        let t = num / den;
                        if den < 0.0 {
                            if t > t0 {
                                (t0, nin) = (t, nn);
                            }
                        } else {
                            t1 = t1.min(t);
                        }
                    }
                    if ok && t0 <= t1 && t0 > 1e-6 && best.is_none_or(|b| t0 < b.0) {
                        best = Some((t0, nin));
                    }
                }
            }
        }
        best
    }
    /// 메쉬 면 방향 요약(넓이 비율): 위 · 아래 · 옆, 옆면 방위 봉우리(평평한 옆면 방향)
    pub fn normals(&self) -> Option<(f64, f64, f64, Vec<(f64, f64)>)> {
        let Src::Mesh(tris) = &self.src else { return None };
        let (mut up, mut dn, mut side, mut tot) = (0.0, 0.0, 0.0, 0.0);
        let mut hist = [0.0f64; 36];
        for t in tris {
            let c = kin::cross(kin::sub(t[1], t[0]), kin::sub(t[2], t[0]));
            let a = kin::norm(c) / 2.0;
            if a <= 0.0 {
                continue;
            }
            let n = kin::scale(c, 0.5 / a);
            tot += a;
            if n[2] > 0.7 {
                up += a;
            } else if n[2] < -0.7 {
                dn += a;
            } else {
                side += a;
                let b = (n[1].atan2(n[0]).to_degrees().rem_euclid(360.0) / 10.0) as usize % 36;
                hist[b] += a;
            }
        }
        if tot <= 0.0 {
            return None;
        }
        let mut peaks: Vec<(f64, f64)> = (0..36)
            .filter(|&k| hist[k] >= 0.08 * side && hist[k] >= hist[(k + 35) % 36] && hist[k] >= hist[(k + 1) % 36])
            .map(|k| (k as f64 * 10.0 + 5.0, hist[k] / side))
            .collect();
        peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
        peaks.truncate(4);
        Some((up / tot, dn / tot, side / tot, peaks))
    }
}

// ------------------------------------------------------------------ 모양 재기

/// 높이 하나의 둥근 몸통 단면 재기: 방위마다 재료 구간
#[derive(Clone)]
pub struct Prof {
    pub z: f64,
    pub area: f64,
    /// 방위(5°)마다 가운데에서 걸은 재료 구간들
    runs: Vec<Vec<(f64, f64)>>,
    /// 몸통 바깥 반지름(방위마다 첫 구간 끝의 가운데값)
    pub r_body: f64,
    /// 속이 빈 높이면 안쪽 반지름 · 벽 두께
    pub r_in: Option<f64>,
    pub wall: Option<f64>,
    /// 몸통보다 4 mm 넘게 튀어나온 방위
    protr: Vec<usize>,
}

#[derive(Clone)]
pub struct Hollow {
    pub r_in: f64,
    pub wall: f64,
    /// 속 바닥 높이 · 테 높이(m)
    pub floor_z: f64,
    pub rim_z: f64,
}

#[derive(Clone)]
pub struct Handle {
    /// 몸통 가운데에서 본 방위(rad, 물체 틀)와 퍼진 각(도)
    pub bearing: f64,
    pub span_deg: f64,
    pub z0: f64,
    pub z1: f64,
    /// 몸통 겉면에서 튀어나온 길이, 가운데에서 가장 먼 거리
    pub reach: f64,
    pub out_r: f64,
    /// 바깥 막대의 지름 방향 두께, 옆(접선) 폭
    pub bar: f64,
    pub width: f64,
    /// 몸통과 손잡이 사이 구멍: (지름 방향 틈, 아래 높이, 위 높이)
    pub hole: Option<(f64, f64, f64)>,
}

#[derive(Clone)]
pub struct Shape {
    pub lo: V3,
    pub hi: V3,
    /// 물리 충돌 모양(볼록 조각)에서 잰 모양인가
    pub physics: bool,
    lv: Vec<(f64, Grid)>,
    /// 몸통 가운데(xy), 둥근가와 원 맞춤 잔차(m)
    pub c: [f64; 2],
    pub round: bool,
    pub fit_rms: f64,
    pub prof: Vec<Prof>,
    pub hollow: Option<Hollow>,
    pub handle: Option<Handle>,
    /// 재료 부피 가운데(고른 밀도)
    pub com: V3,
}

fn dir(b: usize) -> [f64; 2] {
    let a = b as f64 * std::f64::consts::TAU / NB as f64;
    [a.cos(), a.sin()]
}

fn median(mut v: Vec<f64>) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    Some(v[v.len() / 2])
}

/// 원 맞춤(Kasa): 가운데, 반지름, 잔차 rms
fn circle(p: &[[f64; 2]]) -> Option<([f64; 2], f64, f64)> {
    if p.len() < 8 {
        return None;
    }
    let n = p.len() as f64;
    let (mx, my) = (p.iter().map(|q| q[0]).sum::<f64>() / n, p.iter().map(|q| q[1]).sum::<f64>() / n);
    let (mut suu, mut svv, mut suv, mut suuu, mut svvv, mut suvv, mut svuu) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for q in p {
        let (u, v) = (q[0] - mx, q[1] - my);
        suu += u * u;
        svv += v * v;
        suv += u * v;
        suuu += u * u * u;
        svvv += v * v * v;
        suvv += u * v * v;
        svuu += v * u * u;
    }
    let det = suu * svv - suv * suv;
    if det.abs() < 1e-18 {
        return None;
    }
    let (r1, r2) = (0.5 * (suuu + suvv), 0.5 * (svvv + svuu));
    let (uc, vc) = ((r1 * svv - r2 * suv) / det, (suu * r2 - suv * r1) / det);
    let c = [uc + mx, vc + my];
    let r = (uc * uc + vc * vc + (suu + svv) / n).sqrt();
    let rms = (p.iter().map(|q| ((q[0] - c[0]).hypot(q[1] - c[1]) - r).powi(2)).sum::<f64>() / n).sqrt();
    Some((c, r, rms))
}

impl Shape {
    pub fn new(g: &Geo) -> Shape {
        let (lo, hi) = (g.lo, g.hi);
        let mut zs: Vec<f64> = vec![];
        let mut z = lo[2] + STEP_Z / 2.0;
        while z < hi[2] - 0.0005 {
            zs.push(z);
            z += STEP_Z;
        }
        zs.push(hi[2] - 0.001);
        let lv: Vec<(f64, Grid)> = zs.iter().map(|&z| (z, g.grid(z))).collect();
        let rmax = (hi[0] - lo[0]).hypot(hi[1] - lo[1]) + 0.01;
        // 부피 가운데
        let mut m = [0.0; 3];
        for (z, gr) in &lv {
            let a = gr.area();
            if let Some(c) = gr.centroid() {
                m = [m[0] + a * c[0], m[1] + a * c[1], m[2] + a * z];
            }
        }
        let ta: f64 = lv.iter().map(|x| x.1.area()).sum();
        let com = if ta > 0.0 { m.map(|x| x / ta) } else { [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])] };
        // 몸통 가운데: 가장 넓은 단면의 재료 가운데에서 시작해 높이마다 원 맞춤을 되풀이
        let widest = lv.iter().max_by(|a, b| a.1.area().total_cmp(&b.1.area())).map(|x| x.1.centroid()).flatten().unwrap_or([com[0], com[1]]);
        let mut c = widest;
        let mut round = false;
        let mut fit_rms = f64::NAN;
        let prof_at = |c: [f64; 2]| -> Vec<Prof> {
            lv.iter()
                .map(|(z, gr)| {
                    let runs: Vec<Vec<(f64, f64)>> = (0..NB).map(|b| gr.runs(c, dir(b), 0.0, rmax)).collect();
                    // 몸통 바깥 = 방위마다 마지막 재료 끝의 가운데값(손잡이는 방위 몇 개뿐이라 가운데값을 못 움직인다)
                    let r_body = median(runs.iter().filter_map(|r| r.last().map(|x| x.1)).collect()).unwrap_or(0.0);
                    Prof { z: *z, area: gr.area(), runs, r_body, r_in: None, wall: None, protr: vec![] }
                })
                .collect()
        };
        for _ in 0..4 {
            let pf = prof_at(c);
            let mut acc = (0.0, 0.0, 0.0, 0.0);
            for p in &pf {
                let tol = (0.003f64).max(0.08 * p.r_body);
                let pts: Vec<[f64; 2]> = (0..NB).filter_map(|b| p.runs[b].last().filter(|r| (r.1 - p.r_body).abs() < tol).map(|r| [c[0] + dir(b)[0] * r.1, c[1] + dir(b)[1] * r.1])).collect();
                if pts.len() >= NB * 2 / 3 {
                    if let Some((cc, _, rms)) = circle(&pts) {
                        if rms < 0.0015 {
                            let w = pts.len() as f64;
                            acc = (acc.0 + w * cc[0], acc.1 + w * cc[1], acc.2 + w, acc.3 + w * rms);
                        }
                    }
                }
            }
            if acc.2 >= 2.0 * NB as f64 * 2.0 / 3.0 {
                let nc = [acc.0 / acc.2, acc.1 / acc.2];
                round = true;
                fit_rms = acc.3 / acc.2;
                let moved = (nc[0] - c[0]).hypot(nc[1] - c[1]);
                c = nc;
                if moved < 0.0002 {
                    break;
                }
            } else {
                round = false;
                break;
            }
        }
        if !round {
            // 둥글지 않은 몸통: 높이마다 재료 가운데의 넓이 무게 평균
            let (mut sx, mut sy, mut sw) = (0.0, 0.0, 0.0);
            for (_, gr) in &lv {
                if let Some(q) = gr.centroid() {
                    let a = gr.area();
                    (sx, sy, sw) = (sx + a * q[0], sy + a * q[1], sw + a);
                }
            }
            if sw > 0.0 {
                c = [sx / sw, sy / sw];
            }
        }
        let mut prof = prof_at(c);
        // 높이마다: 속 빔(방위 85 % 이상에서 첫 재료가 가운데에서 2 mm 넘게 떨어짐), 튀어나온 방위(둥근 몸통만)
        for p in prof.iter_mut() {
            let with: Vec<usize> = (0..NB).filter(|&b| !p.runs[b].is_empty()).collect();
            if with.is_empty() {
                continue;
            }
            if round {
                p.protr = with.iter().copied().filter(|&b| p.runs[b].last().unwrap().1 > p.r_body + 0.004).collect();
                // 방위 1/3 넘게 튀어나오면 손잡이가 아니라 몸통 모양(굽 · 테)
                if p.protr.len() > NB / 3 {
                    p.protr.clear();
                }
            }
            let off = with.iter().filter(|&&b| p.runs[b][0].0 > 0.002).count();
            if off as f64 >= 0.85 * NB as f64 {
                let body: Vec<usize> = with.iter().copied().filter(|b| !p.protr.contains(b)).collect();
                p.r_in = median(body.iter().map(|&b| p.runs[b][0].0).collect());
                p.wall = median(body.iter().map(|&b| p.runs[b][0].1 - p.runs[b][0].0).collect());
            }
        }
        // 속 빈 그릇: 꼭대기 6 mm 안 높이가 비어 있어야(위가 열림)
        let top_open = prof.iter().rev().take_while(|p| p.z > hi[2] - 0.0065).any(|p| p.r_in.is_some());
        let hollow = if top_open {
            // 꼭대기에서 아래로 이어진 빈 높이들
            let mut floor = hi[2];
            for p in prof.iter().rev() {
                if p.r_in.is_some() {
                    floor = p.z - STEP_Z / 2.0;
                } else if p.z < hi[2] - 0.0065 {
                    break;
                }
            }
            let upper: Vec<&Prof> = prof.iter().filter(|p| p.r_in.is_some() && p.z > floor + 0.5 * (hi[2] - floor)).collect();
            Some(Hollow {
                r_in: median(upper.iter().filter_map(|p| p.r_in).collect()).unwrap_or(0.0),
                wall: median(upper.iter().filter_map(|p| p.wall).collect()).unwrap_or(0.0),
                floor_z: floor,
                rim_z: hi[2],
            })
        } else {
            None
        };
        // 손잡이(둥근 몸통의 튀어나온 방위 묶음)
        let handle = if round {
            let mut sx = 0.0;
            let mut sy = 0.0;
            let mut nlev = 0;
            for p in &prof {
                if !p.protr.is_empty() {
                    nlev += 1;
                }
                for &b in &p.protr {
                    let w = p.runs[b].last().unwrap().1 - p.r_body;
                    sx += w * dir(b)[0];
                    sy += w * dir(b)[1];
                }
            }
            (nlev >= 2 && sx.hypot(sy) > 0.0).then(|| {
                let bearing = sy.atan2(sx);
                let near = |b: usize| {
                    let d = (b as f64 * std::f64::consts::TAU / NB as f64 - bearing + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;
                    d.abs() < 60f64.to_radians()
                };
                let (mut z0, mut z1, mut out_r, mut span) = (f64::INFINITY, f64::NEG_INFINITY, 0.0f64, 0usize);
                let mut rb = vec![];
                let (mut hole, mut bars) = (None::<(f64, f64, f64)>, vec![]);
                for p in &prof {
                    let bs: Vec<usize> = p.protr.iter().copied().filter(|&b| near(b)).collect();
                    if bs.is_empty() {
                        continue;
                    }
                    rb.push(p.r_body);
                    span = span.max(bs.len());
                    z0 = z0.min(p.z - STEP_Z / 2.0);
                    z1 = z1.max(p.z + STEP_Z / 2.0);
                    for &b in &bs {
                        let r = &p.runs[b];
                        out_r = out_r.max(r.last().unwrap().1);
                        if r.len() >= 2 {
                            let gap = r[1].0 - r[0].1;
                            if gap > 0.001 {
                                hole = Some(match hole {
                                    None => (gap, p.z - STEP_Z / 2.0, p.z + STEP_Z / 2.0),
                                    Some(h) => (h.0.max(gap), h.1.min(p.z - STEP_Z / 2.0), h.2.max(p.z + STEP_Z / 2.0)),
                                });
                                bars.push(r.last().unwrap().1 - r.last().unwrap().0);
                            }
                        }
                    }
                }
                let r_body = median(rb).unwrap_or(0.0);
                // 옆 폭: 몸통 바깥 2 mm 너머 재료를 손잡이 방위 접선에 투영
                let t = [-bearing.sin(), bearing.cos()];
                let mut ws = vec![];
                for (z, gr) in &lv {
                    if *z < z0 || *z > z1 {
                        continue;
                    }
                    let (mut a, mut b2) = (f64::INFINITY, f64::NEG_INFINITY);
                    for q in gr.cells() {
                        let (dx, dy) = (q[0] - c[0], q[1] - c[1]);
                        let r = dx.hypot(dy);
                        let ang = (dy.atan2(dx) - bearing + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;
                        if r > r_body + 0.002 && ang.abs() < 60f64.to_radians() {
                            let s = dx * t[0] + dy * t[1];
                            (a, b2) = (a.min(s), b2.max(s));
                        }
                    }
                    if a.is_finite() {
                        ws.push(b2 - a + RES);
                    }
                }
                Handle {
                    bearing,
                    span_deg: span as f64 * 360.0 / NB as f64,
                    z0,
                    z1,
                    reach: out_r - r_body,
                    out_r,
                    bar: median(bars).unwrap_or(0.0),
                    width: median(ws).unwrap_or(0.0),
                    hole,
                }
            })
        } else {
            None
        };
        Shape { lo, hi, physics: g.physics(), lv, c, round, fit_rms, prof, hollow, handle, com }
    }

    /// 높이 z 에 가장 가까운 단면
    fn level(&self, z: f64) -> &Grid {
        &self.lv.iter().min_by(|a, b| (a.0 - z).abs().total_cmp(&(b.0 - z).abs())).unwrap().1
    }
    fn prof_at(&self, z: f64) -> Option<&Prof> {
        self.prof.iter().min_by(|a, b| (a.z - z).abs().total_cmp(&(b.z - z).abs()))
    }
    /// 높이 z 에서 가장 좁은 폭과 그 방향(도, 0..180), 가장 넓은 폭
    pub fn widths(&self, z: f64) -> (f64, f64, f64) {
        let g = self.level(z);
        let (mut mn, mut ang, mut mx) = (f64::INFINITY, 0.0, 0.0f64);
        for k in 0..36 {
            let a = (k as f64 * 5.0).to_radians();
            if let Some((l, h)) = g.support([a.cos(), a.sin()]) {
                if h - l < mn {
                    (mn, ang) = (h - l, k as f64 * 5.0);
                }
                mx = mx.max(h - l);
            }
        }
        (if mn.is_finite() { mn } else { 0.0 }, ang, mx)
    }
    /// 높이 z 에서 점 p 를 지나 방향 u 로 잰 재료 끝(가장 작은, 가장 큰 투영)
    pub fn extent_through(&self, z: f64, p: [f64; 2], u: [f64; 2]) -> Option<(f64, f64)> {
        let s = 0.5 * (self.hi[0] - self.lo[0]).hypot(self.hi[1] - self.lo[1]) + (p[0] - 0.5 * (self.lo[0] + self.hi[0])).hypot(p[1] - 0.5 * (self.lo[1] + self.hi[1])) + 0.01;
        let r = self.level(z).runs([p[0] - u[0] * s, p[1] - u[1] * s], u, 0.0, 2.0 * s);
        Some((r.first()?.0 - s, r.last()?.1 - s))
    }
    /// 높이 z 에서 점 p 를 지나 방향 u 로, p 를 품거나 p 에 가장 가까운 재료 덩어리 하나(p 에서 u 따라 시작, 끝)
    pub fn run_at(&self, z: f64, p: [f64; 2], u: [f64; 2]) -> Option<(f64, f64)> {
        let s = 0.5 * (self.hi[0] - self.lo[0]).hypot(self.hi[1] - self.lo[1]) + (p[0] - 0.5 * (self.lo[0] + self.hi[0])).hypot(p[1] - 0.5 * (self.lo[1] + self.hi[1])) + 0.01;
        let r = self.level(z).runs([p[0] - u[0] * s, p[1] - u[1] * s], u, 0.0, 2.0 * s);
        r.into_iter().map(|(a, b)| (a - s, b - s)).min_by(|x, y| {
            let d = |r: &(f64, f64)| if r.0 <= 0.0 && r.1 >= 0.0 { 0.0 } else { r.0.abs().min(r.1.abs()) };
            d(x).total_cmp(&d(y))
        })
    }

    /// 물체 틀의 점이 어느 부위인가: rim top · top · base · inner wall · inside bottom · handle · outer wall · side.
    /// fill = 물리 모양(볼록 조각): 점이 이 모양(메쉬)의 빈 곳이면 "(filled in physics)" 를 붙인다
    pub fn part(&self, p: V3, fill: Option<&Shape>) -> String {
        let (dx, dy) = (p[0] - self.c[0], p[1] - self.c[1]);
        let r = dx.hypot(dy);
        let ang = dy.atan2(dx);
        let pr = self.prof_at(p[2]);
        let rb = pr.map_or(0.0, |x| x.r_body);
        let mut name: String = if let Some(h) = self.handle.as_ref().filter(|h| {
            let d = (ang - h.bearing + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;
            d.abs().to_degrees() < h.span_deg / 2.0 + 10.0 && r > rb + 0.002 && p[2] > h.z0 - 0.003 && p[2] < h.z1 + 0.003
        }) {
            let _ = h;
            "handle".into()
        } else if p[2] >= self.hi[2] - 0.003 {
            match &self.hollow {
                Some(ho) if r < ho.r_in - 0.0015 => "over the opening".into(),
                Some(_) => "rim top".into(),
                None => "top".into(),
            }
        } else if p[2] <= self.lo[2] + 0.003 {
            "base".into()
        } else if let Some(ho) = self.hollow.as_ref().filter(|ho| r < ho.r_in + 0.0025 && p[2] > ho.floor_z) {
            if p[2] < ho.floor_z + 0.003 { "inside bottom".into() } else { "inner wall".into() }
        } else if self.round {
            "outer wall".into()
        } else {
            "side".into()
        };
        // 물리 모양(볼록 조각)에서 난 점이 메쉬 재료에서 3 mm 넘게 떨어져 있으면: 실물은 비어 있는 곳(조각 껍질이 덮은 오목한 곳)
        if fill.is_some() && !self.physics && !self.near_material(p, 0.003) {
            if self.hollow.as_ref().is_some_and(|ho| r < ho.r_in && p[2] > ho.floor_z && p[2] < self.hi[2] - 0.003) {
                name = "inside the cavity".into();
            }
            name += " (filled in physics; open on the real object)";
        }
        name
    }

    /// 점 둘레 d 안(높이 ±3 mm, 가로 1 mm 간격)에 재료가 있나
    fn near_material(&self, p: V3, d: f64) -> bool {
        let n = (d / RES).ceil() as i32;
        [-STEP_Z, 0.0, STEP_Z].iter().any(|dz| {
            let z = p[2] + dz;
            if z < self.lo[2] - STEP_Z || z > self.hi[2] + STEP_Z {
                return false;
            }
            let g = self.level(z);
            (-n..=n).any(|i| (-n..=n).any(|j| g.at(p[0] + i as f64 * RES, p[1] + j as f64 * RES)))
        })
    }
}

// ------------------------------------------------------------------ 쥘 자리

/// 쥘 때 두 턱 바깥 여유(m, 턱마다 같은 값): 기억 물체의 가운데 오차(모델 깊이 1–2 cm)와 팔 오차를 덮는다.
/// plan pick · grasps · draft · drive 가 모두 이 값 하나를 쓴다. 벌림이 모자라면 남는 만큼(두 턱 같게), 그것이 이 값의 1/4 보다 작으면 못 쥔다
pub const GRIP_MARGIN: f64 = 0.015;

/// 폭 w 를 가장 큰 벌림 max_open 으로 쥘 때 턱마다 여유(m): GRIP_MARGIN, 모자라면 남는 만큼. 못 쥐면 None
pub fn margin_for(w: f64, max_open: f64) -> Option<f64> {
    let c = GRIP_MARGIN.min(0.5 * (max_open - w));
    (c >= GRIP_MARGIN / 4.0).then_some(c)
}

/// 집게 턱 크기(m, 집게 기준점 틀): 고정 · 움직이는 턱 두께(닫는 축), 옆 반 폭, 기준점 아래 손끝까지, 기준점 위 패드 길이, 가장 큰 벌림
#[derive(Clone, Copy)]
pub struct Jaw {
    pub thick_f: f64,
    pub thick_m: f64,
    pub half_w: f64,
    pub below: f64,
    pub len: f64,
    pub max_open: f64,
    /// 움직이는 패드: 집게 각 차례로 (고정 패드 면에서 닫는 축 거리, 그 가장 가까운 점의 접근 축 자리 — 양수 = 기준점보다 손끝 쪽)
    pub mov: [[f64; 2]; 16],
    /// 집게 각([`Jaw::angle`])마다, 손끝에서 [`LOW_STEP`] × 칸 높이까지만 볼 때의 가장 좁은 틈(m). 턱은 손끝으로 갈수록 벌어져서 낮은 물체는 max_open 보다 넓어도 들어간다
    pub low: [[f64; LOW_N]; 64],
}
/// `Jaw::low` 의 높이 칸(m)과 칸 수(60 mm 까지: 그 위는 max_open)
pub const LOW_STEP: f64 = 0.0025;
pub const LOW_N: usize = 25;
/// `Jaw::low`: 움직이는 턱이 이 높이보다 위에만 있다(m)
pub const NO_JAW: f64 = 1.0;

impl Jaw {
    /// `low` 의 k 째 집게 각(rad)
    pub fn angle(k: usize) -> f64 {
        super::GRIP_RANGE.0 + (super::GRIP_RANGE.1 - super::GRIP_RANGE.0) * k as f64 / 63.0
    }
    /// 재료의 (손끝 위 높이, 고정 턱 면에서 움직이는 턱 쪽 끝까지)들이 집게 각마다 턱 안에 드는 남는 틈(m, 두 턱을 합쳐)과 가장 먼저 닿는 높이
    fn spare(&self, k: usize, prof: &[(f64, f64)]) -> (f64, f64) {
        let at = |h: f64| self.low[k].get((h.max(0.0) / LOW_STEP).ceil() as usize).copied();
        // 너무 벌리면 움직이는 턱이 물체보다 높이 올라가, 닫을 때 옆이 아니라 위를 누른다
        let top = prof.iter().map(|p| p.0).fold(0.0, f64::max);
        if at(top).is_none_or(|g| g >= NO_JAW) {
            return (f64::NEG_INFINITY, top);
        }
        prof.iter().map(|&(h, w)| (at(h).map_or(f64::NEG_INFINITY, |g| g - w), h)).min_by(|a, b| a.0.total_cmp(&b.0)).unwrap_or((f64::NEG_INFINITY, 0.0))
    }
    /// 높이마다의 폭 prof 를 쥘 때 턱마다 여유(m)와 벌릴 집게 각(rad), 닫을 때 움직이는 턱이 닿는 손끝 위 높이(m). 못 쥐면 None
    fn low_open(&self, prof: &[(f64, f64)]) -> Option<(f64, f64, f64)> {
        let s: Vec<(f64, f64)> = (0..64).map(|k| self.spare(k, prof)).collect();
        let want = s.iter().map(|x| x.0).fold(f64::NEG_INFINITY, f64::max).min(2.0 * GRIP_MARGIN);
        let k = s.iter().position(|x| x.0 >= want)?;
        let hit = s[..k].iter().rev().find(|x| x.0 <= 0.0).map_or(0.0, |x| x.1);
        (0.5 * want >= GRIP_MARGIN / 4.0).then_some((0.5 * want, Jaw::angle(k), hit))
    }
    /// 폭 w 를 쥘 때 움직이는 패드가 닿는 점의 기준점 위 높이(위에서 내려올 때, m)
    pub fn moving_above_tip(&self, w: f64) -> f64 {
        let m = &self.mov;
        let k = m.iter().position(|x| x[0] >= w).unwrap_or(15).max(1);
        let (a, b) = (m[k - 1], m[k]);
        let f = ((w - a[0]) / (b[0] - a[0]).max(1e-9)).clamp(0.0, 1.0);
        -(a[1] + f * (b[1] - a[1]))
    }
}

/// 쥘 자리 하나(물체 틀): 종류, 기준점 높이, 지나는 점 m, 닫는 방향 u(고정 턱 → 움직이는 턱), 재료 끝 a · b(m 에서 u 따라), 닿는 점 · 닿는 면(옆, 높이),
/// 턱마다 여유 clear(GRIP_MARGIN, 벌림 · 옆 재료가 모자라면 남는 만큼)
#[derive(Clone)]
pub struct Pinch {
    pub clear: f64,
    pub kind: &'static str,
    pub z_tip: f64,
    pub m: [f64; 2],
    pub u: [f64; 2],
    pub a: f64,
    pub b: f64,
    pub fixed_pt: V3,
    pub moving_pt: V3,
    pub patch_f: [f64; 2],
    pub patch_m: [f64; 2],
    /// 벌릴 집게 각(rad): 가장 좁은 틈(max_open)으로는 모자라 낮은 물체로 보고 정한 것. None 이면 폭 + 여유로
    pub open: Option<f64>,
}

impl Pinch {
    pub fn width(&self) -> f64 {
        self.b - self.a
    }
    /// 집게 기준점(고정 패드 안쪽 면) 자리: 고정 쪽 닿는 점에서 여유만큼 바깥, 높이 z_tip
    pub fn tip(&self) -> V3 {
        let s = self.a - self.clear;
        [self.m[0] + self.u[0] * s, self.m[1] + self.u[1] * s, self.z_tip]
    }
}

impl Shape {
    /// 쥘 자리 검사: 손끝(z_tip − below)부터 꼭대기까지 높이마다, 턱 옆 폭 안의 평행선마다 재료 구간을 걷는다.
    /// 씨앗 구간 [s0, s1](m 에서 u 따라)에 걸친 재료 덩어리(그 사이 것 포함)가 턱 사이에 들고, 그 바깥 턱 자리(두께 + 여유)는 비어야 한다
    pub fn pinch(&self, kind: &'static str, z_tip: f64, m: [f64; 2], u: [f64; 2], seed: (f64, f64), jaw: &Jaw) -> Result<Pinch, String> {
        let t = [-u[1], u[0]];
        let zf = z_tip - jaw.below;
        if zf < self.lo[2] + 0.002 {
            return Err("fingertips would reach the desk".into());
        }
        let span = 0.5 * (self.hi[0] - self.lo[0]).hypot(self.hi[1] - self.lo[1]) + (m[0] - 0.5 * (self.lo[0] + self.hi[0])).hypot(m[1] - 0.5 * (self.lo[1] + self.hi[1])) + 0.04;
        let n_off = ((2.0 * jaw.half_w) / 0.002).ceil().max(1.0) as usize;
        let offs: Vec<f64> = (0..=n_off).map(|k| -jaw.half_w + 2.0 * jaw.half_w * k as f64 / n_off as f64).collect();
        // (높이, 옆, 덩어리 끝 a, b, 다른 구간들)
        let mut rows: Vec<(f64, f64, Option<(f64, f64)>, Vec<(f64, f64)>)> = vec![];
        for (z, g) in self.lv.iter().filter(|x| x.0 >= zf - STEP_Z / 2.0) {
            for &o in &offs {
                let p0 = [m[0] + t[0] * o - u[0] * span, m[1] + t[1] * o - u[1] * span];
                let rs: Vec<(f64, f64)> = g.runs(p0, u, 0.0, 2.0 * span).into_iter().map(|(a, b)| (a - span, b - span)).collect();
                let hit: Vec<usize> = (0..rs.len()).filter(|&k| rs[k].1 >= seed.0 && rs[k].0 <= seed.1).collect();
                let ext = (!hit.is_empty()).then(|| (rs[hit[0]].0, rs[*hit.last().unwrap()].1));
                let others = rs.iter().copied().filter(|r| ext.is_none_or(|e| r.1 < e.0 || r.0 > e.1)).collect();
                rows.push((*z, o, ext, others));
            }
        }
        let pad_top = z_tip + jaw.len;
        let in_pad = |z: f64| z >= zf - STEP_Z / 2.0 && z <= pad_top;
        // 고정 패드 띠에서 a, 움직이는 패드가 닿는 띠(폭에 따라 기준점 위로 올라감, ±9 mm)에서 b. 폭이 닿는 높이를 정하므로 두 번 되풀이
        let (mut a, mut b) = (f64::INFINITY, f64::NEG_INFINITY);
        for (z, _, e, _) in &rows {
            if let (true, Some(e)) = (in_pad(*z), e) {
                (a, b) = (a.min(e.0), b.max(e.1));
            }
        }
        if !a.is_finite() {
            return Err("no material between the jaws at the pad height".into());
        }
        // 여유가 max_open 으로 다 나오지 않으면 높이마다의 폭으로 다시 본다
        let prof = |a: f64| -> Vec<(f64, f64)> { rows.iter().filter_map(|(z, _, e, _)| Some((z - zf, e.as_ref()?.1 - a))).collect() };
        let too_wide = |a: f64, b: f64| format!("too wide: {:.0} mm + clearance > max opening {:.0} mm", (b - a) * 1000.0, jaw.max_open * 1000.0);
        let wide = b - a > jaw.max_open;
        let mut zm = z_tip;
        if margin_for(b - a, jaw.max_open).is_none() {
            let Some((_, _, h)) = jaw.low_open(&prof(a)) else { return Err(too_wide(a, b)) };
            zm = zf + h;
        }
        for _ in 0..if wide { 0 } else { 2 } {
            zm = z_tip + jaw.moving_above_tip(b - a);
            let mut nb = f64::NEG_INFINITY;
            for (z, _, e, _) in &rows {
                if let (true, Some(e)) = ((z - zm).abs() <= 0.009 + STEP_Z / 2.0, e) {
                    nb = nb.max(e.1);
                }
            }
            if !nb.is_finite() {
                // 낮고 납작한 물체: 움직이는 턱의 가장 가까운 점은 재료 위를 지나지만, 턱은 더 닫히며 그 아래(손끝 쪽) 부분으로 재료 끝에 닿는다.
                // 패드 띠 안 그 높이 아래의 재료 중 가장 높은 줄을 닿는 높이로(실물: 170 × 28 × 7 mm 봉지를 28 mm 쪽으로 쥠)
                let z0 = zm;
                let low: Vec<_> = rows.iter().filter(|(z, _, e, _)| e.is_some() && in_pad(*z) && *z < z0).collect();
                let zt = low.iter().map(|r| r.0).fold(f64::NEG_INFINITY, f64::max);
                if !zt.is_finite() {
                    return Err(format!("the moving pad would close {:.0} mm above the tip, above the material there", (z0 - z_tip) * 1000.0));
                }
                zm = zt;
                b = low.iter().filter(|r| (r.0 - zt).abs() <= 0.009 + STEP_Z / 2.0).filter_map(|r| r.2.map(|e| e.1)).fold(f64::NEG_INFINITY, f64::max);
                break;
            }
            b = nb;
        }
        let in_mov = |z: f64| (z - zm).abs() <= 0.009 + STEP_Z / 2.0;
        // 턱 자리 여유: 고정 턱 바깥(a 쪽) · 움직이는 턱 바깥(b 쪽)으로 가장 가까운 재료까지 − 턱 두께. 패드 위(턱 몸)에서 덩어리가 a · b 밖으로 넓어지는 것도 막힘
        let (mut room_f, mut room_m) = ((f64::INFINITY, 0.0), (f64::INFINITY, 0.0));
        for (z, _, e, others) in &rows {
            let h = (z - self.lo[2]) * 1000.0;
            let below_mov = *z < zm - 0.009 - STEP_Z / 2.0;
            let mut all = others.clone();
            if let Some(e) = e {
                all.push(*e);
            }
            for r in &all {
                if r.0 <= a - 0.0005 {
                    let g = if r.1 >= a - 0.0005 { 0.0 } else { a - r.1 } - jaw.thick_f;
                    if g < room_f.0 {
                        room_f = (g, h);
                    }
                }
                if !below_mov && r.1 >= b + 0.0005 {
                    let g = if r.0 <= b + 0.0005 { 0.0 } else { r.0 - b } - jaw.thick_m;
                    if g < room_m.0 {
                        room_m = (g, h);
                    }
                }
            }
        }
        let floor = GRIP_MARGIN / 4.0;
        if room_f.0 < floor {
            return Err(format!("fixed-jaw side blocked by material {:.0} mm above the base", room_f.1));
        }
        if room_m.0 < floor {
            return Err(format!("moving-jaw side blocked by material {:.0} mm above the base", room_m.1));
        }
        let (open_c, open) = match margin_for(b - a, jaw.max_open).filter(|c| *c >= GRIP_MARGIN) {
            Some(c) => (c, None),
            None => match (jaw.low_open(&prof(a)), margin_for(b - a, jaw.max_open)) {
                (Some((c, g, _)), m) if m.is_none_or(|m| c > m) => (c, Some(g)),
                (_, Some(m)) => (m, None),
                _ => return Err(too_wide(a, b)),
            },
        };
        let clear = open_c.min(room_f.0).min(room_m.0);
        // 닿는 곳: 끝에서 1.5 mm 안의 (높이, 옆) 범위
        let patch = |fixed: bool| -> (V3, [f64; 2]) {
            let (mut z0, mut z1, mut o0, mut o1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
            for (z, o, e, _) in &rows {
                if let (true, Some(e)) = (if fixed { in_pad(*z) } else { in_mov(*z) }, e) {
                    let near = if fixed { e.0 <= a + 0.0015 } else { e.1 >= b - 0.0015 };
                    if near {
                        (z0, z1, o0, o1) = (z0.min(*z), z1.max(*z), o0.min(*o), o1.max(*o));
                    }
                }
            }
            let s = if fixed { a } else { b };
            let (om, zm) = (0.5 * (o0 + o1), 0.5 * (z0 + z1));
            ([m[0] + u[0] * s + t[0] * om, m[1] + u[1] * s + t[1] * om, zm], [o1 - o0 + 0.002, z1 - z0 + STEP_Z])
        };
        let (fp, pf) = patch(true);
        let (mp, pm) = patch(false);
        Ok(Pinch { clear, kind, z_tip, m, u, a, b, fixed_pt: fp, moving_pt: mp, patch_f: pf, patch_m: pm, open })
    }

    /// 쥘 자리 후보 전부(물체 틀): across(몸통 가로질러, 방향 10° 마다 · 두 턱 바꿔), rim(열린 그릇의 벽, 방위 15° 마다), handle(손잡이 막대를 옆으로 · 구멍으로).
    /// 반환: 통과한 것, 못 간 이유별 수
    pub fn candidates(&self, jaw: &Jaw) -> (Vec<Pinch>, Vec<(String, usize)>) {
        let mut tries: Vec<(&'static str, f64, [f64; 2], [f64; 2], (f64, f64))> = vec![];
        let h = self.hi[2] - self.lo[2];
        let z_a = (self.hi[2] - (0.025f64).min(0.6 * h)).max(self.lo[2] + jaw.below + 0.003);
        let mut zs = vec![z_a];
        let z_b = self.lo[2] + jaw.below + 0.004;
        if z_b < z_a - 0.015 {
            zs.push(z_b);
        }
        let mut centres = vec![self.c];
        if (self.com[0] - self.c[0]).hypot(self.com[1] - self.c[1]) > 0.008 {
            centres.push([self.com[0], self.com[1]]);
        }
        for &z in &zs {
            for &c in &centres {
                for k in 0..36 {
                    let a = (k as f64 * 10.0).to_radians();
                    tries.push(("across", z, c, [a.cos(), a.sin()], (-1.0, 1.0)));
                }
            }
        }
        if let Some(ho) = &self.hollow {
            let depth = ho.rim_z - ho.floor_z;
            let z = ho.rim_z - (0.015f64).min(depth - jaw.below - 0.003).max(0.004);
            for k in 0..24 {
                let a = (k as f64 * 15.0).to_radians();
                let d = [a.cos(), a.sin()];
                let r = ho.r_in + ho.wall / 2.0;
                let m = [self.c[0] + d[0] * r, self.c[1] + d[1] * r];
                let s = (-ho.wall / 2.0 - 0.0015, ho.wall / 2.0 + 0.0015);
                tries.push(("rim", z, m, d, s));
                tries.push(("rim", z, m, [-d[0], -d[1]], s));
            }
        }
        if let Some(hd) = &self.handle {
            let d = [hd.bearing.cos(), hd.bearing.sin()];
            let t = [-d[1], d[0]];
            let zm = hd.hole.map_or(0.5 * (hd.z0 + hd.z1), |x| 0.5 * (x.1 + x.2));
            let r = hd.out_r - hd.bar.max(0.004) / 2.0;
            let m = [self.c[0] + d[0] * r, self.c[1] + d[1] * r];
            for z in [zm, hd.z1 - 0.004] {
                tries.push(("handle", z, m, t, (-0.002, 0.002)));
                tries.push(("handle", z, m, [-t[0], -t[1]], (-0.002, 0.002)));
                let s = (-hd.bar / 2.0 - 0.001, hd.bar / 2.0 + 0.001);
                tries.push(("handle", z, m, d, s));
                tries.push(("handle", z, m, [-d[0], -d[1]], s));
            }
        }
        use rayon::prelude::*;
        let res: Vec<Result<Pinch, String>> = tries.par_iter().map(|(k, z, m, u, s)| self.pinch(k, *z, *m, *u, *s, jaw)).collect();
        let mut ok = vec![];
        let mut why: Vec<(String, usize)> = vec![];
        for (r, tr) in res.into_iter().zip(&tries) {
            match r {
                Ok(p) => ok.push(p),
                Err(e) => {
                    // 높이 · 폭 숫자는 묶음 이름에서 뺀다
                    let key = format!("{}: {}", tr.0, e.split(|c: char| c.is_ascii_digit()).next().unwrap_or(&e).trim_end());
                    match why.iter_mut().find(|x| x.0 == key) {
                        Some(x) => x.1 += 1,
                        None => why.push((key, 1)),
                    }
                }
            }
        }
        (ok, why)
    }
}

// ------------------------------------------------------------------ 기억 물체 메쉬(PLY)

/// 기억의 물체 메쉬 PLY(이진: 꼭짓점 xyz f32 + rgb u8, 면 uchar 개수 + int 번호) → 삼각형(z 에 floor_z 더함)
pub fn read_ply_mesh(b: &[u8], floor_z: f64) -> Result<Vec<[V3; 3]>, String> {
    let h = b.windows(11).position(|w| w == b"end_header\n").map(|i| i + 11).ok_or("PLY header")?;
    let head = String::from_utf8_lossy(&b[..h]);
    let num = |k: &str| head.lines().find_map(|l| l.strip_prefix(k).and_then(|x| x.trim().parse::<usize>().ok())).unwrap_or(0);
    let (nv, nf) = (num("element vertex "), num("element face "));
    let props = head.lines().skip_while(|l| !l.starts_with("element vertex")).skip(1).take_while(|l| l.starts_with("property")).count();
    let stride = if props == 6 { 15 } else { 12 };
    let mut vs = Vec::with_capacity(nv);
    let mut o = h;
    for _ in 0..nv {
        if o + stride > b.len() {
            return Err("PLY vertices".into());
        }
        let f = |k: usize| f32::from_le_bytes(b[o + 4 * k..o + 4 * k + 4].try_into().unwrap()) as f64;
        vs.push([f(0), f(1), f(2) + floor_z]);
        o += stride;
    }
    let mut tris = Vec::with_capacity(nf);
    for _ in 0..nf {
        let n = *b.get(o).ok_or("PLY faces")? as usize;
        o += 1;
        if o + 4 * n > b.len() {
            return Err("PLY faces".into());
        }
        let idx: Vec<usize> = (0..n).map(|k| i32::from_le_bytes(b[o + 4 * k..o + 4 * k + 4].try_into().unwrap()) as usize).collect();
        o += 4 * n;
        for k in 1..n.saturating_sub(1) {
            if let (Some(a), Some(b2), Some(c)) = (vs.get(idx[0]), vs.get(idx[k]), vs.get(idx[k + 1])) {
                tris.push([*a, *b2, *c]);
            }
        }
    }
    Ok(tris)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 원 둘레 점
    fn ring(r: f64, z: f64, n: usize) -> Vec<V3> {
        (0..n).map(|k| {
            let a = k as f64 * std::f64::consts::TAU / n as f64;
            [r * a.cos(), r * a.sin(), z]
        }).collect()
    }

    /// 두 고리 사이 띠(삼각형 2 개씩)
    fn band(a: &[V3], b: &[V3], out: &mut Vec<[V3; 3]>) {
        let n = a.len();
        for k in 0..n {
            let j = (k + 1) % n;
            out.push([a[k], a[j], b[k]]);
            out.push([a[j], b[j], b[k]]);
        }
    }

    /// 컵: 바깥 40 mm · 안 35 mm 반지름, 높이 80 mm, 속 바닥 10 mm, +x 쪽 손잡이(지름 방향 50–58 mm, 옆 ±6 mm, 높이 20–60 mm) — 닫힌 메쉬
    fn cup() -> Vec<[V3; 3]> {
        let n = 96;
        let (ro, ri, zf, zt) = (0.040, 0.035, 0.010, 0.080);
        let mut t = vec![];
        band(&ring(ro, 0.0, n), &ring(ro, zt, n), &mut t);
        band(&ring(ri, zf, n), &ring(ri, zt, n), &mut t);
        band(&ring(ro, zt, n), &ring(ri, zt, n), &mut t);
        band(&ring(ro, 0.0, n), &ring(1e-6, 0.0, n), &mut t);
        band(&ring(ri, zf, n), &ring(1e-6, zf, n), &mut t);
        // 손잡이: 몸통에서 떨어진 막대(50–58 mm) + 위아래 팔(39–58 mm)
        let boxm = |x0: f64, x1: f64, z0: f64, z1: f64, t: &mut Vec<[V3; 3]>| {
            let (y0, y1) = (-0.006, 0.006);
            let p = |i: usize| [if i & 1 == 0 { x0 } else { x1 }, if i & 2 == 0 { y0 } else { y1 }, if i & 4 == 0 { z0 } else { z1 }];
            for f in [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]] {
                t.push([p(f[0]), p(f[1]), p(f[2])]);
                t.push([p(f[0]), p(f[2]), p(f[3])]);
            }
        };
        boxm(0.050, 0.058, 0.020, 0.060, &mut t);
        boxm(0.039, 0.050, 0.020, 0.028, &mut t);
        boxm(0.039, 0.050, 0.052, 0.060, &mut t);
        t
    }

    #[test]
    fn cup_shape_and_grasps() {
        let g = Geo::mesh(cup());
        let s = Shape::new(&g);
        assert!(s.round, "round body");
        assert!(s.c[0].abs() < 0.002 && s.c[1].abs() < 0.002, "body centre {:?} (bbox centre is pulled +x by the handle)", s.c);
        let h = s.hollow.as_ref().expect("open hollow");
        assert!((h.r_in - 0.035).abs() < 0.0015 && (h.wall - 0.005).abs() < 0.0015, "inner {} wall {}", h.r_in, h.wall);
        assert!((h.floor_z - 0.010).abs() < 0.004, "floor {}", h.floor_z);
        let hd = s.handle.as_ref().expect("handle");
        assert!(hd.bearing.abs() < 0.1, "handle bearing {}", hd.bearing);
        assert!((hd.out_r - 0.058).abs() < 0.002 && hd.hole.is_some(), "handle out {} hole {:?}", hd.out_r, hd.hole);
        assert_eq!(s.part([0.0375, 0.0, 0.0795], None), "rim top");
        assert_eq!(s.part([0.0, 0.0, 0.0795], None), "over the opening");
        assert_eq!(s.part([0.0, 0.0405, 0.04], None), "outer wall");
        assert_eq!(s.part([0.0, 0.0348, 0.04], None), "inner wall");
        assert_eq!(s.part([0.058, 0.0, 0.04], None), "handle");
        let jaw = Jaw { thick_f: 0.019, thick_m: 0.017, half_w: 0.0085, below: 0.006, len: 0.034, max_open: 0.068, mov: std::array::from_fn(|k| [k as f64 * 0.005, -(0.005 + 0.002 * k as f64)]), low: [[0.0; LOW_N]; 64] };
        let (ok, why) = s.candidates(&jaw);
        assert!(why.iter().any(|w| w.0.starts_with("across: too wide")), "80 mm body is wider than 68 mm: {why:?}");
        let rim = ok.iter().find(|p| p.kind == "rim").unwrap_or_else(|| panic!("rim pinch: {why:?}"));
        assert!((rim.width() - 0.005).abs() < 0.002, "rim width {}", rim.width());
        assert!(ok.iter().any(|p| p.kind == "handle" && (p.width() - 0.012).abs() < 0.002), "handle pinch across its 12 mm side");
        // 물리 모양(볼록 조각)은 속과 손잡이 구멍을 비워 둔다: 같은 테 쥠이 되고, 위에서 내린 반직선은 둘 다 속 바닥에 닿는다
        let flat: Vec<f64> = cup().iter().flatten().flatten().copied().collect();
        let pieces = crate::phys::decompose(&flat, 0.002, 0.004);
        assert!(pieces.len() > 1, "a cup is more than one convex piece");
        let pg = Geo::pieces([0.0; 3], &pieces);
        let ps = Shape::new(&pg);
        let ph = ps.hollow.as_ref().expect("physics keeps the opening");
        assert!((ph.r_in - 0.035).abs() < 0.004, "physics inner {}", ph.r_in);
        assert!(ps.handle.as_ref().is_some_and(|h| h.hole.is_some()), "physics keeps the handle hole");
        assert!(ps.pinch("rim", rim.z_tip, rim.m, rim.u, (rim.a, rim.b), &jaw).is_ok());
        let (dm, _) = g.ray([0.01, 0.003, 0.2], [0.0, 0.0, -1.0]).unwrap();
        assert!((0.2 - dm - 0.010).abs() < 1e-6, "mesh hits the inside floor at {}", 0.2 - dm);
        let (dp, n) = pg.ray([0.01, 0.003, 0.2], [0.0, 0.0, -1.0]).unwrap();
        assert!((0.2 - dp - 0.010).abs() < 0.004 && n[2] > 0.9, "physics hits the inside floor at {}", 0.2 - dp);
        assert!(s.part([0.01, 0.003, 0.2 - dp], Some(&ps)).starts_with("inside"));
    }
    /// 납작한 봉지(170 × 28 × 7 mm, 책상 z = 0): 긴 쪽은 너무 넓고, 좁은 28 mm 쪽을 가로질러 쥐는 후보가 있다(실물 팔에서 된 쥠)
    #[test]
    fn long_flat_object_is_pinched_across_its_narrow_side() {
        let (lx, ly, lz) = (0.085, 0.014, 0.007);
        let p = |i: usize| [if i & 1 == 0 { -lx } else { lx }, if i & 2 == 0 { -ly } else { ly }, if i & 4 == 0 { 0.0 } else { lz }];
        let mut t = vec![];
        for f in [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]] {
            t.push([p(f[0]), p(f[1]), p(f[2])]);
            t.push([p(f[0]), p(f[2]), p(f[3])]);
        }
        let s = Shape::new(&Geo::mesh(t));
        let jaw = Jaw { thick_f: 0.019, thick_m: 0.017, half_w: 0.0085, below: 0.006, len: 0.034, max_open: 0.068, mov: std::array::from_fn(|k| [k as f64 * 0.005, -(0.005 + 0.002 * k as f64)]), low: [[0.0; LOW_N]; 64] };
        let (ok, why) = s.candidates(&jaw);
        let narrow: Vec<&Pinch> = ok.iter().filter(|p| p.kind == "across" && (p.width() - 0.028).abs() < 0.003).collect();
        assert!(!narrow.is_empty(), "a pinch across the 28 mm side: {why:?}");
        assert!(narrow.iter().all(|p| p.u[0].abs() < 0.2), "closing along y (the narrow side)");
        assert!(narrow.iter().all(|p| p.moving_pt[2] <= lz + 0.002 && p.fixed_pt[2] <= lz + 0.002), "both pads touch the 7 mm body");
        assert!(!ok.iter().any(|p| p.width() > 0.1), "never across the 170 mm side");
    }
}
