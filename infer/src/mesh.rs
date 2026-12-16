//! 물체 메시: 완성 점 + 믿을 만한 관측 점 → 매끈한 닫힌 면(CPU, 물체 하나 수 ms – 수십 ms).
//!
//! 1. 완성 점과 그 6 mm 안의 관측 점(밖은 모델 깊이 번짐)을 칸(물체 가장 긴 변 / 50, 2.5–8 mm)에 찍는다. 바닥 발자국(위에서 본 칸, 구멍 메움)은 맨 아래 점 층에 깐다.
//! 2. 두 칸 부풀려 틈을 막은 껍질의 바깥에서 6 이웃으로 채워 들어가 닿지 않은 칸 = 속(닫힌 부피). 부풀린 만큼 깎는다.
//! 3. 속 칸을 1-2-1 로 두 번 흐려 0.6 등면을 surface nets 로 뽑고 Taubin 으로 다듬는다(줄지 않게).
//! 4. 꼭짓점 색 = 가까운 관측 점 색(거리 가중), 관측이 없는 곳(못 본 뒷면 · 밑면)은 물체 평균 색을 회색 쪽으로 옅게.
//!
//! 실험용 다른 길([`Opts`]): 부호 거리(점 법선 평균 면, Hoppe) 등면 · 점에서 먼 면 지우기. 견준 수치는 docs/shape.md.
use std::collections::HashMap;

pub struct Mesh {
    pub v: Vec<[f32; 3]>,
    pub c: Vec<[u8; 3]>,
    pub t: Vec<[u32; 3]>,
}

/// 짜는 방법. 기본값이 기억에 쓰는 것
#[derive(Clone, Debug)]
pub struct Opts {
    /// 칸 크기 = 물체 가장 긴 변 / div, [vmin, vmax] 안
    pub div: f32,
    pub vmin: f32,
    pub vmax: f32,
    /// 껍질 부풀림(칸): 점 사이 틈을 막는다. 속을 채운 뒤 같은 만큼 깎는다
    pub dilate: i32,
    /// 완성 점에서 이만큼(m) 안의 관측 점만 함께 쓴다(그 밖은 모델 깊이 번짐). 음수 = 관측 점 모두, 0 = 완성 점만
    pub obs_near: f32,
    /// 속 칸 흐림 횟수 · Taubin 횟수
    pub blur: usize,
    pub taubin: usize,
    /// 부호 거리(점 법선 평균 면, Hoppe): 점 구름 잡음의 가운데를 지나는 면. 아니면 칸 채움 껍질(점 바깥 둘레)
    pub sdf: bool,
    /// 부호 거리를 잴 이웃 반경(칸 배수) · 법선 이웃 수
    pub sdf_r: f32,
    pub knn: usize,
    /// 점에서 이만큼(칸 배수) 넘게 떨어진 면은 지움(그릇 · 컵 입구처럼 점이 없는 곳을 덮지 않게). 0 = 다 둠
    pub trim: f32,
    /// 부호 거리 전에 점을 칸 크기 × ds 칸마다 평균 하나로
    pub ds: f32,
    /// 부호 거리 무게 exp(−d² / (sigma × 칸)²)
    pub sigma: f32,
    /// 칸 채움: 흐린 속 값의 등면(0.5 = 칸 경계, 클수록 안쪽)
    pub iso: f32,
}

impl Default for Opts {
    fn default() -> Self {
        Opts { div: 50.0, vmin: 0.0025, vmax: 0.008, dilate: 2, obs_near: 0.006, blur: 2, taubin: 4, sdf: false, sdf_r: 2.5, knn: 12, trim: 0.0, ds: 1.0, sigma: 1.0, iso: 0.6 }
    }
}
/// 꼭짓점 색을 가져올 관측 점 반경(m, 칸 크기의 배수와 큰 쪽)
const COL_R: f32 = 0.008;
/// 못 본 쪽 색: 물체 평균 색과 이 회색을 반씩
const UNSEEN: [f32; 3] = [175.0, 180.0, 190.0];

impl Opts {
    /// `키=값,…` 로 기본값 바꾸기(실험: 환경 변수 PAM_MESHX). 키: div vmin vmax dil near blur taubin sdf sdfr knn trim ds sig iso
    pub fn parse(x: &str) -> Opts {
        let mut op = Opts::default();
        for kv in x.split(',').filter(|s| !s.is_empty()) {
            let (k, v) = kv.split_once('=').unwrap_or((kv, "1"));
            let f = v.parse::<f32>().unwrap_or(0.0);
            match k {
                "div" => op.div = f,
                "vmin" => op.vmin = f,
                "vmax" => op.vmax = f,
                "dil" => op.dilate = f as i32,
                "near" => op.obs_near = f,
                "blur" => op.blur = f as usize,
                "taubin" => op.taubin = f as usize,
                "sdf" => op.sdf = f > 0.5,
                "sdfr" => op.sdf_r = f,
                "knn" => op.knn = f as usize,
                "trim" => op.trim = f,
                "ds" => op.ds = f,
                "sig" => op.sigma = f,
                "iso" => op.iso = f,
                _ => {}
            }
        }
        op
    }

    /// 기본값, PAM_MESHX 가 있으면 그것으로 바꾼 값
    pub fn from_env() -> Opts {
        std::env::var("PAM_MESHX").map_or_else(|_| Opts::default(), |x| Opts::parse(&x))
    }
}

/// shape: 완성 점(없으면 관측 점만), obs: 관측 점과 색
pub fn build(shape: Option<&[[f32; 3]]>, obs: &[([f32; 3], [u8; 3])]) -> Option<Mesh> {
    static OP: std::sync::OnceLock<Opts> = std::sync::OnceLock::new();
    build_with(shape, obs, OP.get_or_init(Opts::from_env))
}

pub fn build_with(shape: Option<&[[f32; 3]]>, obs: &[([f32; 3], [u8; 3])], op: &Opts) -> Option<Mesh> {
    let pts: Vec<[f32; 3]> = match shape {
        Some(s) if s.len() >= 32 => {
            let near = Hash::new(s.iter().copied(), op.obs_near.max(1e-3));
            let keep = |p: &[f32; 3]| op.obs_near < 0.0 || (op.obs_near > 0.0 && near.any_within(p, op.obs_near));
            s.iter().copied().chain(obs.iter().map(|o| o.0).filter(|p| keep(p))).collect()
        }
        _ => obs.iter().map(|o| o.0).collect(),
    };
    let (dil, pad) = (op.dilate, op.dilate + 3);
    if pts.len() < 32 {
        return None;
    }
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for p in &pts {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let ext = (0..3).map(|k| hi[k] - lo[k]).fold(0f32, f32::max);
    let h = (ext / op.div).clamp(op.vmin, op.vmax);
    let o = [0, 1, 2].map(|k| lo[k] - pad as f32 * h);
    let n = [0, 1, 2].map(|k| ((hi[k] - lo[k]) / h).ceil() as i32 + 1 + 2 * pad);
    if n.iter().any(|&x| x > 400) {
        return None;
    }
    let g = Grid { n };
    let mut occ = vec![false; g.len()];
    for p in &pts {
        let c = [0, 1, 2].map(|k| ((p[k] - o[k]) / h).round() as i32);
        occ[g.at(c)] = true;
    }
    // 바닥 발자국: 위에서 본 점 칸(구멍 메움)을 맨 아래 점 층에
    let z0 = pad;
    let mut foot = vec![false; (n[0] * n[1]) as usize];
    for x in 0..n[0] {
        for y in 0..n[1] {
            foot[(x * n[1] + y) as usize] = (0..n[2]).any(|z| occ[g.at([x, y, z])]);
        }
    }
    let foot = fill_holes_2d(&foot, n[0], n[1]);
    for x in 0..n[0] {
        for y in 0..n[1] {
            if foot[(x * n[1] + y) as usize] {
                occ[g.at([x, y, z0])] = true;
            }
        }
    }
    let shell = dilate(&g, &occ, dil);
    let mut solid = inside(&g, &shell);
    for _ in 0..dil {
        solid = erode(&g, &solid);
    }
    let (f, iso) = if op.sdf {
        // 바닥 발자국 점(법선 아래)을 더해 밑을 닫는다
        let mut bp = vec![];
        for x in 0..n[0] {
            for y in 0..n[1] {
                if foot[(x * n[1] + y) as usize] {
                    bp.push([o[0] + x as f32 * h, o[1] + y as f32 * h, lo[2]]);
                }
            }
        }
        let sp = if op.ds > 0.0 { thin(&pts, op.ds * h) } else { pts.clone() };
        let mut f = signed(&g, o, h, &sp, &bp, &solid, op);
        for _ in 0..op.blur {
            for ax in 0..3 {
                f = blur(&g, &f, ax);
            }
        }
        (f, 0.0)
    } else {
        let mut f: Vec<f32> = solid.iter().map(|&b| b as u8 as f32).collect();
        for _ in 0..op.blur {
            for ax in 0..3 {
                f = blur(&g, &f, ax);
            }
        }
        (f, op.iso)
    };
    let (mut v, t) = surface_nets(&g, &f, iso);
    if t.is_empty() {
        return None;
    }
    taubin(&mut v, &t, op.taubin);
    let v: Vec<[f32; 3]> = v.iter().map(|q| [o[0] + q[0] * h, o[1] + q[1] * h, o[2] + q[2] * h]).collect();
    let (v, t) = if op.trim > 0.0 {
        // 점에서 먼 면(입구 덮개)을 지움. 바닥 층은 둠
        let d = op.trim * h;
        let hp = Hash::new(pts.iter().copied(), d);
        let keep: Vec<bool> = v.iter().map(|p| p[2] < lo[2] + 1.5 * h || hp.any_within(p, d)).collect();
        let t: Vec<[u32; 3]> = t.into_iter().filter(|f| f.iter().all(|&i| keep[i as usize])).collect();
        (v, t)
    } else {
        (v, t)
    };
    // 색
    let r = COL_R.max(1.5 * h);
    let oh = Hash::new(obs.iter().map(|x| x.0), r);
    let mean = {
        let mut s = [0f32; 3];
        for x in obs {
            for k in 0..3 {
                s[k] += x.1[k] as f32;
            }
        }
        let m = obs.len().max(1) as f32;
        s.map(|x| x / m)
    };
    let unseen = [0, 1, 2].map(|k| (0.5 * mean[k] + 0.5 * UNSEEN[k]) as u8);
    let c = v
        .iter()
        .map(|p| {
            let (mut s, mut w) = ([0f32; 3], 0f32);
            oh.each_within(p, r, |i, d| {
                let wi = 1.0 - d / r;
                for k in 0..3 {
                    s[k] += wi * obs[i].1[k] as f32;
                }
                w += wi;
            });
            if w > 0.0 {
                let a = (w / 2.0).min(1.0);
                [0, 1, 2].map(|k| (a * s[k] / w + (1.0 - a) * unseen[k] as f32) as u8)
            } else {
                unseen
            }
        })
        .collect();
    Some(Mesh { v, c, t })
}

/// 면 위 점(넓이에 고르게, 정해진 씨앗): 평가용
pub fn sample(m: &Mesh, n: usize) -> Vec<[f32; 3]> {
    let area = |t: &[u32; 3]| {
        let (a, b, c) = (m.v[t[0] as usize], m.v[t[1] as usize], m.v[t[2] as usize]);
        let (u, w) = ([0, 1, 2].map(|k| b[k] - a[k]), [0, 1, 2].map(|k| c[k] - a[k]));
        let x = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
        0.5 * (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt()
    };
    let mut cum = Vec::with_capacity(m.t.len());
    let mut s = 0f64;
    for t in &m.t {
        s += area(t) as f64;
        cum.push(s);
    }
    let mut r = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = || {
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        (r >> 11) as f64 / (1u64 << 53) as f64
    };
    if m.t.is_empty() || s <= 0.0 {
        return vec![];
    }
    (0..n)
        .map(|_| {
            let i = cum.partition_point(|&c| c < rnd() * s).min(m.t.len() - 1);
            let t = m.t[i];
            let (r1, r2) = (rnd().sqrt() as f32, rnd() as f32);
            let (a, b, c) = (m.v[t[0] as usize], m.v[t[1] as usize], m.v[t[2] as usize]);
            [0, 1, 2].map(|k| a[k] * (1.0 - r1) + b[k] * (r1 * (1.0 - r2)) + c[k] * (r1 * r2))
        })
        .collect()
}

/// 이진 PLY(꼭짓점 xyz f32 + rgb u8, 면 uchar 3 + i32 3) 읽기
pub fn read_ply(b: &[u8]) -> Option<Mesh> {
    let h = b.windows(11).position(|w| w == b"end_header\n").map(|i| i + 11)?;
    let head = String::from_utf8_lossy(&b[..h]);
    let num = |k: &str| head.lines().find_map(|l| l.strip_prefix(k).and_then(|x| x.trim().parse::<usize>().ok())).unwrap_or(0);
    let (nv, nf) = (num("element vertex "), num("element face "));
    if b.len() < h + nv * 15 + nf * 13 {
        return None;
    }
    let f = |o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let v = (0..nv).map(|i| [f(h + 15 * i), f(h + 15 * i + 4), f(h + 15 * i + 8)]).collect();
    let c = (0..nv).map(|i| [b[h + 15 * i + 12], b[h + 15 * i + 13], b[h + 15 * i + 14]]).collect();
    let o = h + 15 * nv;
    let iu = |p: usize| i32::from_le_bytes(b[p..p + 4].try_into().unwrap()) as u32;
    let t = (0..nf).map(|i| [iu(o + 13 * i + 1), iu(o + 13 * i + 5), iu(o + 13 * i + 9)]).collect();
    Some(Mesh { v, c, t })
}

/// 이진 PLY(꼭짓점 xyz f32 + rgb u8, 면 uchar 3 + i32 3)
pub fn ply(m: &Mesh) -> Vec<u8> {
    let mut b = format!(
        "ply\nformat binary_little_endian 1.0\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement face {}\nproperty list uchar int vertex_indices\nend_header\n",
        m.v.len(),
        m.t.len()
    )
    .into_bytes();
    b.reserve(m.v.len() * 15 + m.t.len() * 13);
    for (p, c) in m.v.iter().zip(&m.c) {
        for x in p {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b.extend_from_slice(c);
    }
    for t in &m.t {
        b.push(3);
        for i in t {
            b.extend_from_slice(&(*i as i32).to_le_bytes());
        }
    }
    b
}

struct Grid {
    n: [i32; 3],
}

impl Grid {
    fn len(&self) -> usize {
        (self.n[0] * self.n[1] * self.n[2]) as usize
    }
    fn at(&self, c: [i32; 3]) -> usize {
        ((c[0] * self.n[1] + c[1]) * self.n[2] + c[2]) as usize
    }
    fn inb(&self, c: [i32; 3]) -> bool {
        (0..3).all(|k| c[k] >= 0 && c[k] < self.n[k])
    }
}

/// 점을 크기 c 칸마다 평균 하나로
fn thin(p: &[[f32; 3]], c: f32) -> Vec<[f32; 3]> {
    let mut m: HashMap<[i32; 3], ([f32; 3], f32)> = HashMap::new();
    for q in p {
        let e = m.entry(q.map(|a| (a / c).floor() as i32)).or_insert(([0.0; 3], 0.0));
        e.0 = [e.0[0] + q[0], e.0[1] + q[1], e.0[2] + q[2]];
        e.1 += 1.0;
    }
    m.into_values().map(|(s, n)| s.map(|a| a / n)).collect()
}

/// 3×3 대칭 행렬의 가장 작은 고유값 쪽 벡터(야코비 회전)
fn smallest_eig(mut a: [[f32; 3]; 3]) -> [f32; 3] {
    let mut v = [[1.0f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..8 {
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            if a[p][q].abs() < 1e-12 {
                continue;
            }
            let th = 0.5 * (2.0 * a[p][q]).atan2(a[q][q] - a[p][p]);
            let (s, c) = th.sin_cos();
            for k in 0..3 {
                let (akp, akq) = (a[k][p], a[k][q]);
                a[k][p] = c * akp - s * akq;
                a[k][q] = s * akp + c * akq;
            }
            for k in 0..3 {
                let (apk, aqk) = (a[p][k], a[q][k]);
                a[p][k] = c * apk - s * aqk;
                a[q][k] = s * apk + c * aqk;
            }
            for k in 0..3 {
                let (vkp, vkq) = (v[k][p], v[k][q]);
                v[k][p] = c * vkp - s * vkq;
                v[k][q] = s * vkp + c * vkq;
            }
        }
    }
    let i = (0..3).min_by(|&x, &y| a[x][x].partial_cmp(&a[y][y]).unwrap()).unwrap();
    [v[0][i], v[1][i], v[2][i]]
}

/// 부호 거리 칸(속 음수 → 부호를 바꿔 속 양수로 돌려줌): 칸 둘레 r 안 점들의 n·(x − p) 가중 평균(Hoppe).
/// 법선 = 이웃 knn 점 PCA, 칸 채움 속(solid)의 무게 중심 축에서 바깥쪽으로. 바닥 발자국 점은 법선 아래.
/// 점이 r 안에 없는 칸은 칸 채움 속이면 속, 아니면 밖
fn signed(g: &Grid, o: [f32; 3], h: f32, pts: &[[f32; 3]], bottom: &[[f32; 3]], solid: &[bool], op: &Opts) -> Vec<f32> {
    // 속 무게 중심(가로) · 높이 가운데
    let (mut c, mut m) = ([0f32; 3], 0f32);
    for x in 0..g.n[0] {
        for y in 0..g.n[1] {
            for z in 0..g.n[2] {
                if solid[g.at([x, y, z])] {
                    c = [c[0] + x as f32, c[1] + y as f32, c[2] + z as f32];
                    m += 1.0;
                }
            }
        }
    }
    let c = if m > 0.0 { [o[0] + c[0] / m * h, o[1] + c[1] / m * h, o[2] + c[2] / m * h] } else { [o[0], o[1], o[2]] };
    let rn = 2.0 * h;
    let hp = Hash::new(pts.iter().copied(), rn);
    let mut nrm: Vec<[f32; 3]> = Vec::with_capacity(pts.len() + bottom.len());
    let mut near: Vec<(f32, usize)> = vec![];
    for p in pts {
        near.clear();
        hp.each_within(p, rn, |i, d| near.push((d, i)));
        if near.len() > op.knn {
            near.select_nth_unstable_by(op.knn, |a, b| a.0.partial_cmp(&b.0).unwrap());
            near.truncate(op.knn);
        }
        let mut n = if near.len() >= 4 {
            let k = near.len() as f32;
            let mu = near.iter().fold([0f32; 3], |s, &(_, i)| [s[0] + pts[i][0] / k, s[1] + pts[i][1] / k, s[2] + pts[i][2] / k]);
            let mut cv = [[0f32; 3]; 3];
            for &(_, i) in &near {
                let d = [pts[i][0] - mu[0], pts[i][1] - mu[1], pts[i][2] - mu[2]];
                for a in 0..3 {
                    for b in 0..3 {
                        cv[a][b] += d[a] * d[b];
                    }
                }
            }
            smallest_eig(cv)
        } else {
            [p[0] - c[0], p[1] - c[1], p[2] - c[2]]
        };
        let out = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
        if n[0] * out[0] + n[1] * out[1] + n[2] * out[2] < 0.0 {
            n = n.map(|x| -x);
        }
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-9);
        nrm.push(n.map(|x| x / l));
    }
    nrm.extend(bottom.iter().map(|_| [0.0, 0.0, -1.0]));
    let all: Vec<[f32; 3]> = pts.iter().chain(bottom).copied().collect();
    let r = op.sdf_r * h;
    let s2 = (op.sigma * h).powi(2);
    // 점마다 둘레 r 안 칸에 뿌림(모으기보다 빠름): 무게 합 · 무게 × 부호 거리 합
    let (mut sw, mut sd) = (vec![0f32; g.len()], vec![0f32; g.len()]);
    let rc = op.sdf_r.ceil() as i32;
    for (p, n) in all.iter().zip(&nrm) {
        let c = [0, 1, 2].map(|k| ((p[k] - o[k]) / h).round() as i32);
        for dx in -rc..=rc {
            for dy in -rc..=rc {
                for dz in -rc..=rc {
                    let q = [c[0] + dx, c[1] + dy, c[2] + dz];
                    if !g.inb(q) {
                        continue;
                    }
                    let x = [o[0] + q[0] as f32 * h - p[0], o[1] + q[1] as f32 * h - p[1], o[2] + q[2] as f32 * h - p[2]];
                    let d2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
                    if d2 > r * r {
                        continue;
                    }
                    let w = (-d2 / s2).exp();
                    let k = g.at(q);
                    sw[k] += w;
                    sd[k] += w * (n[0] * x[0] + n[1] * x[1] + n[2] * x[2]);
                }
            }
        }
    }
    let f: Vec<f32> = (0..g.len()).map(|k| if sw[k] > 1e-6 { -sd[k] / sw[k] } else if solid[k] { r } else { -r }).collect();
    let mut f = f;
    // 바닥 아래는 밖
    for x in 0..g.n[0] {
        for y in 0..g.n[1] {
            for z in 0..g.n[2] {
                let k = g.at([x, y, z]);
                if o[2] + z as f32 * h < bottom.first().map_or(f32::MIN, |b| b[2]) - 0.5 * h {
                    f[k] = f[k].min(-0.5 * h);
                }
            }
        }
    }
    f
}

/// 상자 모양 부풀림(축마다 따로: r 칸)
fn dilate(g: &Grid, a: &[bool], r: i32) -> Vec<bool> {
    let mut cur = a.to_vec();
    for ax in 0..3 {
        let mut nxt = vec![false; cur.len()];
        for x in 0..g.n[0] {
            for y in 0..g.n[1] {
                for z in 0..g.n[2] {
                    let c = [x, y, z];
                    if !cur[g.at(c)] {
                        continue;
                    }
                    for d in -r..=r {
                        let mut q = c;
                        q[ax] += d;
                        if g.inb(q) {
                            nxt[g.at(q)] = true;
                        }
                    }
                }
            }
        }
        cur = nxt;
    }
    cur
}

/// 26 이웃 깎기(한 칸)
fn erode(g: &Grid, a: &[bool]) -> Vec<bool> {
    let mut out = a.to_vec();
    for x in 0..g.n[0] {
        for y in 0..g.n[1] {
            for z in 0..g.n[2] {
                if !a[g.at([x, y, z])] {
                    continue;
                }
                let keep = (-1..=1).all(|dx| (-1..=1).all(|dy| (-1..=1).all(|dz| {
                    let q = [x + dx, y + dy, z + dz];
                    g.inb(q) && a[g.at(q)]
                })));
                if !keep {
                    out[g.at([x, y, z])] = false;
                }
            }
        }
    }
    out
}

/// 바깥에서 6 이웃으로 껍질 아닌 칸을 따라 들어가 닿지 않은 칸 = 속(껍질 포함)
fn inside(g: &Grid, shell: &[bool]) -> Vec<bool> {
    let mut out = vec![false; shell.len()];
    let mut st = vec![];
    for x in 0..g.n[0] {
        for y in 0..g.n[1] {
            for z in 0..g.n[2] {
                let c = [x, y, z];
                if (0..3).any(|k| c[k] == 0 || c[k] == g.n[k] - 1) && !shell[g.at(c)] && !out[g.at(c)] {
                    out[g.at(c)] = true;
                    st.push(c);
                }
            }
        }
    }
    while let Some(c) = st.pop() {
        for (ax, d) in [(0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1)] {
            let mut q = c;
            q[ax] += d;
            if g.inb(q) && !shell[g.at(q)] && !out[g.at(q)] {
                out[g.at(q)] = true;
                st.push(q);
            }
        }
    }
    out.iter().map(|&e| !e).collect()
}

/// 2D 구멍 메움: 가장자리에서 4 이웃으로 닿지 않는 빈칸을 채움
fn fill_holes_2d(a: &[bool], w: i32, h: i32) -> Vec<bool> {
    let mut ext = vec![false; a.len()];
    let mut st = vec![];
    let id = |x: i32, y: i32| (x * h + y) as usize;
    for x in 0..w {
        for y in 0..h {
            if (x == 0 || y == 0 || x == w - 1 || y == h - 1) && !a[id(x, y)] {
                ext[id(x, y)] = true;
                st.push((x, y));
            }
        }
    }
    while let Some((x, y)) = st.pop() {
        for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
            let (u, v) = (x + dx, y + dy);
            if u >= 0 && v >= 0 && u < w && v < h && !a[id(u, v)] && !ext[id(u, v)] {
                ext[id(u, v)] = true;
                st.push((u, v));
            }
        }
    }
    ext.iter().map(|&e| !e).collect()
}

/// 축 하나 1-2-1 흐림
fn blur(g: &Grid, f: &[f32], ax: usize) -> Vec<f32> {
    let mut out = vec![0f32; f.len()];
    for x in 0..g.n[0] {
        for y in 0..g.n[1] {
            for z in 0..g.n[2] {
                let c = [x, y, z];
                let get = |d: i32| {
                    let mut q = c;
                    q[ax] += d;
                    if g.inb(q) { f[g.at(q)] } else { 0.0 }
                };
                out[g.at(c)] = 0.25 * get(-1) + 0.5 * get(0) + 0.25 * get(1);
            }
        }
    }
    out
}

/// surface nets: 등면이 지나는 칸마다 꼭짓점 하나(칸 모서리 교차점 평균), 부호가 바뀌는 격자 모서리마다 둘레 네 칸의 사각형(삼각형 둘).
/// 좌표는 칸 단위(격자점 i 의 자리 = i)
fn surface_nets(g: &Grid, f: &[f32], iso: f32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let cn = [g.n[0] - 1, g.n[1] - 1, g.n[2] - 1];
    let cid = |c: [i32; 3]| ((c[0] * cn[1] + c[1]) * cn[2] + c[2]) as usize;
    let mut vid = vec![u32::MAX; (cn[0] * cn[1] * cn[2]).max(0) as usize];
    let mut v = vec![];
    const E: [[usize; 2]; 12] = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
    for x in 0..cn[0] {
        for y in 0..cn[1] {
            for z in 0..cn[2] {
                let corner = |i: usize| [x + (i & 1) as i32, y + ((i >> 1) & 1) as i32, z + ((i >> 2) & 1) as i32];
                let val: [f32; 8] = std::array::from_fn(|i| f[g.at(corner(i))] - iso);
                let pos = val.iter().filter(|&&a| a > 0.0).count();
                if pos == 0 || pos == 8 {
                    continue;
                }
                let (mut s, mut m) = ([0f32; 3], 0f32);
                for [a, b] in E {
                    if (val[a] > 0.0) != (val[b] > 0.0) {
                        let t = val[a] / (val[a] - val[b]);
                        let (pa, pb) = (corner(a), corner(b));
                        for k in 0..3 {
                            s[k] += pa[k] as f32 + t * (pb[k] - pa[k]) as f32;
                        }
                        m += 1.0;
                    }
                }
                vid[cid([x, y, z])] = v.len() as u32;
                v.push(s.map(|a| a / m));
            }
        }
    }
    let mut t = vec![];
    for ax in 0..3 {
        let (u, w) = ((ax + 1) % 3, (ax + 2) % 3);
        for x in 0..g.n[0] {
            for y in 0..g.n[1] {
                for z in 0..g.n[2] {
                    let p = [x, y, z];
                    let mut q = p;
                    q[ax] += 1;
                    if q[ax] >= g.n[ax] || p[u] < 1 || p[w] < 1 || p[u] >= cn[u] || p[w] >= cn[w] {
                        continue;
                    }
                    let (a, b) = (f[g.at(p)] > iso, f[g.at(q)] > iso);
                    if a == b {
                        continue;
                    }
                    let cell = |du: i32, dw: i32| {
                        let mut c = p;
                        c[u] += du;
                        c[w] += dw;
                        vid[cid(c)]
                    };
                    let (c00, c10, c11, c01) = (cell(-1, -1), cell(0, -1), cell(0, 0), cell(-1, 0));
                    if [c00, c10, c11, c01].contains(&u32::MAX) {
                        continue;
                    }
                    // 속(a)에서 밖으로 ax 양의 방향: (u, w) 오른손 차례가 바깥을 보게
                    if a {
                        t.push([c00, c10, c11]);
                        t.push([c00, c11, c01]);
                    } else {
                        t.push([c00, c11, c10]);
                        t.push([c00, c01, c11]);
                    }
                }
            }
        }
    }
    (v, t)
}

/// Taubin 다듬기(λ 0.5 · μ −0.53): 줄지 않게 매끈히
fn taubin(v: &mut [[f32; 3]], t: &[[u32; 3]], iters: usize) {
    // 이웃(모서리) CSR
    let mut e: Vec<(u32, u32)> = Vec::with_capacity(t.len() * 6);
    for tri in t {
        for k in 0..3 {
            let (a, b) = (tri[k], tri[(k + 1) % 3]);
            e.push((a, b));
            e.push((b, a));
        }
    }
    e.sort_unstable();
    e.dedup();
    let mut start = vec![0usize; v.len() + 1];
    for &(a, _) in &e {
        start[a as usize + 1] += 1;
    }
    for i in 0..v.len() {
        start[i + 1] += start[i];
    }
    let mut old = v.to_vec();
    for _ in 0..iters {
        for lam in [0.5f32, -0.53] {
            old.copy_from_slice(v);
            for i in 0..v.len() {
                let ns = &e[start[i]..start[i + 1]];
                if ns.is_empty() {
                    continue;
                }
                let mut m = [0f32; 3];
                for &(_, j) in ns {
                    for k in 0..3 {
                        m[k] += old[j as usize][k];
                    }
                }
                let c = ns.len() as f32;
                for k in 0..3 {
                    v[i][k] = old[i][k] + lam * (m[k] / c - old[i][k]);
                }
            }
        }
    }
}

/// 점 찾기 칸(크기 r, 조밀 CSR): 반경 r 안 점은 둘레 27 칸에
struct Hash {
    r: f32,
    pts: Vec<[f32; 3]>,
    start: Vec<u32>,
    idx: Vec<u32>,
    lo: [i32; 3],
    n: [i32; 3],
}

impl Hash {
    fn new(p: impl Iterator<Item = [f32; 3]>, r: f32) -> Hash {
        let pts: Vec<[f32; 3]> = p.collect();
        let cell = |q: &[f32; 3]| q.map(|a| (a / r).floor() as i32);
        let (mut lo, mut hi) = ([i32::MAX; 3], [i32::MIN; 3]);
        for q in &pts {
            let c = cell(q);
            for k in 0..3 {
                lo[k] = lo[k].min(c[k]);
                hi[k] = hi[k].max(c[k]);
            }
        }
        if pts.is_empty() {
            return Hash { r, pts, start: vec![0], idx: vec![], lo: [0; 3], n: [0; 3] };
        }
        let n = [0, 1, 2].map(|k| hi[k] - lo[k] + 1);
        let lin = |c: [i32; 3]| (((c[0] - lo[0]) * n[1] + (c[1] - lo[1])) * n[2] + (c[2] - lo[2])) as usize;
        let nc = (n[0] * n[1] * n[2]) as usize;
        let mut start = vec![0u32; nc + 1];
        let cs: Vec<usize> = pts.iter().map(|q| lin(cell(q))).collect();
        for &c in &cs {
            start[c + 1] += 1;
        }
        for c in 0..nc {
            start[c + 1] += start[c];
        }
        let mut fill = start.clone();
        let mut idx = vec![0u32; pts.len()];
        for (i, &c) in cs.iter().enumerate() {
            idx[fill[c] as usize] = i as u32;
            fill[c] += 1;
        }
        Hash { r, pts, start, idx, lo, n }
    }
    fn each_within(&self, p: &[f32; 3], d: f32, mut f: impl FnMut(usize, f32)) {
        let c = p.map(|a| (a / self.r).floor() as i32);
        let d2 = d * d;
        for x in (c[0] - 1).max(self.lo[0])..=(c[0] + 1).min(self.lo[0] + self.n[0] - 1) {
            for y in (c[1] - 1).max(self.lo[1])..=(c[1] + 1).min(self.lo[1] + self.n[1] - 1) {
                let base = (((x - self.lo[0]) * self.n[1] + (y - self.lo[1])) * self.n[2]) as usize;
                let (z0, z1) = ((c[2] - 1).max(self.lo[2]), (c[2] + 1).min(self.lo[2] + self.n[2] - 1));
                if z0 > z1 {
                    continue;
                }
                let (a, b) = (self.start[base + (z0 - self.lo[2]) as usize], self.start[base + (z1 - self.lo[2]) as usize + 1]);
                for &i in &self.idx[a as usize..b as usize] {
                    let q = &self.pts[i as usize];
                    let e2 = (q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2) + (q[2] - p[2]).powi(2);
                    if e2 <= d2 {
                        f(i as usize, e2.sqrt());
                    }
                }
            }
        }
    }
    fn any_within(&self, p: &[f32; 3], d: f32) -> bool {
        let mut hit = false;
        self.each_within(p, d, |_, _| hit = true);
        hit
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 상자 겉면 점(한쪽 면만 본 관측 + 완성 점) → 닫힌 메시, 상자 크기 그대로
    #[test]
    fn box_surface_makes_closed_mesh() {
        let (a, b, c) = (0.06f32, 0.10f32, 0.12f32);
        let mut s = vec![];
        let st = 0.004;
        let mut i = 0.0;
        while i <= 1.0 {
            let mut j = 0.0;
            while j <= 1.0 {
                s.push([i * a, j * b, 0.0]);
                s.push([i * a, j * b, c]);
                s.push([i * a, 0.0, j * c]);
                s.push([i * a, b, j * c]);
                s.push([0.0, i * b, j * c]);
                s.push([a, i * b, j * c]);
                j += st / c;
            }
            i += st / b;
        }
        let obs: Vec<([f32; 3], [u8; 3])> = s.iter().filter(|p| p[0] == 0.0).map(|p| (*p, [200, 30, 30])).collect();
        let t0 = std::time::Instant::now();
        let m = build(Some(&s), &obs).expect("메시");
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        // 닫힘: 모든 모서리를 삼각형 둘이 나눔
        let mut e: HashMap<(u32, u32), u32> = HashMap::new();
        for t in &m.t {
            for k in 0..3 {
                let (x, y) = (t[k], t[(k + 1) % 3]);
                *e.entry((x.min(y), x.max(y))).or_default() += 1;
            }
        }
        assert!(e.values().all(|&n| n == 2), "열린 모서리");
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for p in &m.v {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        for (k, want) in [a, b, c].iter().enumerate() {
            assert!(((hi[k] - lo[k]) - want).abs() < 0.008, "축 {k}: {} vs {want}", hi[k] - lo[k]);
        }
        // 본 면(x = 0)은 빨강, 못 본 면은 옅은 색
        let red = m.v.iter().zip(&m.c).filter(|(p, _)| p[0] < 0.005).all(|(_, c)| c[0] > c[1]);
        assert!(red);
        // 면 점 → 상자 겉면 거리
        let d = |p: &[f32; 3]| {
            let q = [p[0].clamp(0.0, a), p[1].clamp(0.0, b), p[2].clamp(0.0, c)];
            let inside = q == *p;
            if inside { [p[0], a - p[0], p[1], b - p[1], p[2], c - p[2]].into_iter().fold(f32::MAX, f32::min) } else { ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt() }
        };
        let smp = sample(&m, 5000);
        let md = smp.iter().map(d).sum::<f32>() / smp.len() as f32;
        eprintln!("꼭짓점 {} · 삼각형 {} · {ms:.1} ms · 겉면 거리 평균 {:.2} mm", m.v.len(), m.t.len(), md * 1e3);
        assert!(md < 0.002, "겉면 거리 {md}");
    }
}
