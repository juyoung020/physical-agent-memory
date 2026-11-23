//! sam3d 실측 평가: 손목 사진 에피소드마다
//!   단계 A 생성(첫 시점) → A' 미터 맞춤(DA3 깊이 점) → B 여러 시점 다듬기(FK 자세 + DA3 깊이) → C 집게 접촉(닫힌 턱 폭)
//! 정답 물체(가로×세로×높이 mm, 둥근 모서리 무시한 상자)와 견줌: 주축 치수 오차 · 대칭 Chamfer · IoU · 보이는/추정 부분 거리.
//! 결과: <out>/eval.md(표) · <out>/<에피소드>.png(실제 사진 · 메쉬 겹침 · 물체 틀 렌더)
//!
//! cargo run --release -- --root <에피소드 폴더> --dl <DA3 덤프 .dl> --object eraser:72x27x12 [--eps 0,1,2] [--steps 2,8] [--out data/sam3d/eval]
use std::collections::BTreeMap;
use std::ffi::{CStr, CString, c_char, c_int};
use std::path::{Path, PathBuf};

use pam_sam3d::{Contact, GenOpts, Generator, Mesh, View};

type V3 = [f64; 3];
fn sub(a: V3, b: V3) -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn add(a: V3, b: V3) -> V3 { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
fn mul(a: V3, s: f64) -> V3 { [a[0] * s, a[1] * s, a[2] * s] }
fn dot(a: V3, b: V3) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn cross(a: V3, b: V3) -> V3 { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
fn norm(a: V3) -> f64 { dot(a, a).sqrt() }
fn unit(a: V3) -> V3 { mul(a, 1.0 / norm(a).max(1e-12)) }

// ---------- SAM 3(C ABI, sam3.h) ----------
#[repr(C)]
struct Sam3Opts { max_prompts: c_int, max_objs: c_int, tracker: c_int, max_tracks: c_int, mem_frames: c_int, img: c_int, f16_accum: c_int, work_mb: usize, _pad: [u64; 4] }
#[repr(C)]
struct Sam3Inst { prompt: c_int, score: f32, bx: [f32; 4], x0: c_int, y0: c_int, x1: c_int, y1: c_int, track_id: c_int, mask: *mut u8 }
unsafe extern "C" {
    fn sam3_open(dir: *const c_char, o: *const Sam3Opts, err: *mut c_char, n: usize) -> *mut u8;
    fn sam3_close(c: *mut u8);
    fn sam3_error(c: *mut u8) -> *const c_char;
    fn sam3_segment(c: *mut u8, rgb: *const u8, w: c_int, h: c_int, np: c_int, p: *const *const c_char, thr: f32, out: *mut *mut Sam3Inst, n: *mut c_int) -> c_int;
    fn sam3_free(x: *mut Sam3Inst, n: c_int);
}

/// 씨앗 점(물체 세계 위치를 사진에 투영)에서 밝고 채도 낮은 화소를 이어 키운 마스크(SAM 3 를 못 열 때, 흰 물체용)
fn seed_mask(rgb: &[u8], seed: (f64, f64)) -> Option<(Vec<u8>, f32)> {
    let (w, h) = (640usize, 480usize);
    let ok = |i: usize| {
        let (r, g, b) = (rgb[3 * i] as f32, rgb[3 * i + 1] as f32, rgb[3 * i + 2] as f32);
        let mx = r.max(g).max(b);
        let mn = r.min(g).min(b);
        mx > 150.0 && (mx - mn) / (mx + 1.0) < 0.25
    };
    // 씨앗 둘레 15 화소 안에서 조건 맞는 화소
    let (sx, sy) = (seed.0 as i64, seed.1 as i64);
    let mut start = None;
    'f: for r in 0..15i64 {
        for dy in -r..=r {
            for dx in -r..=r {
                let (x, y) = (sx + dx, sy + dy);
                if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h && ok(y as usize * w + x as usize) {
                    start = Some(y as usize * w + x as usize);
                    break 'f;
                }
            }
        }
    }
    let start = start?;
    let mut m = vec![0u8; w * h];
    let mut st = vec![start];
    m[start] = 1;
    while let Some(i) = st.pop() {
        let (x, y) = (i % w, i / w);
        for (dx, dy) in [(1i64, 0i64), (-1, 0), (0, 1), (0, -1)] {
            let (nx, ny) = (x as i64 + dx, y as i64 + dy);
            if nx < 0 || ny < 0 || nx as usize >= w || ny as usize >= h {
                continue;
            }
            let j = ny as usize * w + nx as usize;
            if m[j] == 0 && ok(j) {
                m[j] = 1;
                st.push(j);
            }
        }
    }
    Some((m, 0.0))
}

/// 가장 점수 높은 인스턴스 마스크(w*h, 0/1)와 점수. SAM 3 를 열 수 없으면 None
fn segment_all(dir: &str, frames: &[(PathBuf, Vec<u8>)], prompt: &str) -> Option<Vec<Option<(Vec<u8>, f32)>>> {
    let d = CString::new(dir).unwrap();
    let mut err = vec![0 as c_char; 512];
    let o = Sam3Opts { max_prompts: 4, max_objs: 6, tracker: 0, max_tracks: 16, mem_frames: 7, img: 0, f16_accum: 0, work_mb: 0, _pad: [0; 4] };
    let c = unsafe { sam3_open(d.as_ptr(), &o, err.as_mut_ptr(), err.len()) };
    if c.is_null() {
        eprintln!("sam3 열기 실패: {}", unsafe { CStr::from_ptr(err.as_ptr()).to_string_lossy() });
        return None;
    }
    let p = CString::new(prompt).unwrap();
    let ps = [p.as_ptr()];
    let mut out = vec![];
    for (_, rgb) in frames {
        let mut inst: *mut Sam3Inst = std::ptr::null_mut();
        let mut n: c_int = 0;
        let rc = unsafe { sam3_segment(c, rgb.as_ptr(), 640, 480, 1, ps.as_ptr(), 0.25, &mut inst, &mut n) };
        if rc != 0 {
            eprintln!("sam3 분할 실패: {}", unsafe { CStr::from_ptr(sam3_error(c)).to_string_lossy() });
            unsafe { sam3_close(c) };
            return None;
        }
        let list = unsafe { std::slice::from_raw_parts(inst, n as usize) };
        let best = list.iter().max_by(|a, b| a.score.partial_cmp(&b.score).unwrap());
        out.push(best.map(|b| {
            let mut m = vec![0u8; 640 * 480];
            let bw = (b.x1 - b.x0) as usize;
            let src = unsafe { std::slice::from_raw_parts(b.mask, bw * (b.y1 - b.y0) as usize) };
            for y in b.y0..b.y1 {
                for x in b.x0..b.x1 {
                    m[y as usize * 640 + x as usize] = src[(y - b.y0) as usize * bw + (x - b.x0) as usize];
                }
            }
            (m, b.score)
        }));
        unsafe { sam3_free(inst, n) };
    }
    unsafe { sam3_close(c) };
    Some(out)
}

// ---------- DA3 깊이 덤프(DA3L0001) ----------
fn read_dl(p: &Path) -> BTreeMap<String, Vec<f32>> {
    let b = std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    assert_eq!(&b[0..8], b"DA3L0001");
    let n = u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize;
    let mut o = 12;
    let mut m = BTreeMap::new();
    for _ in 0..n {
        let l = u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
        o += 4;
        let name = String::from_utf8(b[o..o + l].to_vec()).unwrap();
        o += l;
        let h = u16::from_le_bytes([b[o], b[o + 1]]) as usize;
        let w = u16::from_le_bytes([b[o + 2], b[o + 3]]) as usize;
        o += 4;
        let d: Vec<f32> = (0..w * h).map(|i| half(u16::from_le_bytes([b[o + 2 * i], b[o + 2 * i + 1]]))).collect();
        o += w * h * 2 + w * h;
        m.insert(name, d);
    }
    m
}
fn half(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1f) as i32;
    let f = (h & 0x3ff) as u32;
    let v = if e == 0 { (f as f32) * 2f32.powi(-24) } else if e == 31 { f32::INFINITY } else { (1.0 + f as f32 / 1024.0) * 2f32.powi(e - 15) };
    if s == 1 { -v } else { v }
}

// ---------- 자세 ----------
/// kin 카메라 자세(OpenGL 축) → OpenCV T_wc(행 우선 4×4)
fn twc(c: &kin::Pose) -> [[f64; 4]; 4] {
    let r = c.r;
    let mut t = [[0.0; 4]; 4];
    for i in 0..3 {
        t[i][0] = r[i][0];
        t[i][1] = -r[i][1];
        t[i][2] = -r[i][2];
        t[i][3] = c.p[i];
    }
    t[3][3] = 1.0;
    t
}
fn inv(t: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut o = [[0.0; 4]; 4];
    for i in 0..3 {
        for j in 0..3 {
            o[i][j] = t[j][i];
        }
        o[i][3] = -(0..3).map(|k| t[k][i] * t[k][3]).sum::<f64>();
    }
    o[3][3] = 1.0;
    o
}
fn mm4(a: &[[f64; 4]; 4], b: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut o = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            o[i][j] = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    o
}
fn apply(t: &[[f64; 4]; 4], p: V3) -> V3 {
    [0, 1, 2].map(|i| t[i][0] * p[0] + t[i][1] * p[1] + t[i][2] * p[2] + t[i][3])
}
fn to16(t: &[[f64; 4]; 4]) -> [f32; 16] {
    let mut o = [0f32; 16];
    for i in 0..4 {
        for j in 0..4 {
            o[i * 4 + j] = t[i][j] as f32;
        }
    }
    o
}
fn from16(t: &[f32; 16]) -> [[f64; 4]; 4] {
    let mut o = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            o[i][j] = t[i * 4 + j] as f64;
        }
    }
    o
}

// ---------- 메쉬 도구 ----------
fn verts(m: &Mesh) -> Vec<V3> { m.verts.iter().map(|v| [v[0] as f64, v[1] as f64, v[2] as f64]).collect() }
fn area_samples(v: &[V3], f: &[[u32; 3]], n: usize, seed: u64) -> Vec<V3> {
    let mut cum = Vec::with_capacity(f.len());
    let mut acc = 0.0;
    for t in f {
        acc += norm(cross(sub(v[t[1] as usize], v[t[0] as usize]), sub(v[t[2] as usize], v[t[0] as usize])));
        cum.push(acc);
    }
    let mut s = seed;
    let mut rnd = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..n)
        .map(|_| {
            let r = rnd() * acc;
            let k = cum.partition_point(|&c| c < r).min(f.len() - 1);
            let t = f[k];
            let (mut a, mut b) = (rnd(), rnd());
            if a + b > 1.0 {
                a = 1.0 - a;
                b = 1.0 - b;
            }
            let (p0, p1, p2) = (v[t[0] as usize], v[t[1] as usize], v[t[2] as usize]);
            add(p0, add(mul(sub(p1, p0), a), mul(sub(p2, p0), b)))
        })
        .collect()
}
/// 주축(PCA, 넓이 가중) 축 · 가운데
fn pca(p: &[V3]) -> (V3, [V3; 3]) {
    let n = p.len() as f64;
    let c = mul(p.iter().fold([0.0; 3], |a, &b| add(a, b)), 1.0 / n);
    let mut m = [[0.0; 3]; 3];
    for q in p {
        let d = sub(*q, c);
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] += d[i] * d[j] / n;
            }
        }
    }
    // 야코비
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..50 {
        for (pp, qq) in [(0, 1), (0, 2), (1, 2)] {
            if m[pp][qq].abs() < 1e-30 {
                continue;
            }
            let th = (m[qq][qq] - m[pp][pp]) / (2.0 * m[pp][qq]);
            let t = th.signum() / (th.abs() + (th * th + 1.0).sqrt());
            let t = if th == 0.0 { 1.0 } else { t };
            let (cc, ss) = (1.0 / (t * t + 1.0).sqrt(), t / (t * t + 1.0).sqrt());
            for k in 0..3 {
                let (a, b) = (m[k][pp], m[k][qq]);
                m[k][pp] = cc * a - ss * b;
                m[k][qq] = ss * a + cc * b;
            }
            for k in 0..3 {
                let (a, b) = (m[pp][k], m[qq][k]);
                m[pp][k] = cc * a - ss * b;
                m[qq][k] = ss * a + cc * b;
            }
            for k in 0..3 {
                let (a, b) = (v[k][pp], v[k][qq]);
                v[k][pp] = cc * a - ss * b;
                v[k][qq] = ss * a + cc * b;
            }
        }
    }
    let mut ax: Vec<(f64, V3)> = (0..3).map(|k| (m[k][k], [v[0][k], v[1][k], v[2][k]])).collect();
    ax.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    let e2 = unit(cross(ax[0].1, ax[1].1));
    (c, [ax[0].1, ax[1].1, e2])
}

/// 정답 상자(가운데 0, 축 정렬, 치수 d) 표면 표본
fn box_samples(d: V3, n: usize) -> Vec<V3> {
    let h = mul(d, 0.5);
    let areas = [d[1] * d[2], d[1] * d[2], d[0] * d[2], d[0] * d[2], d[0] * d[1], d[0] * d[1]];
    let tot: f64 = areas.iter().sum();
    let mut out = vec![];
    let mut s = 12345u64;
    let mut rnd = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    };
    for (k, a) in areas.iter().enumerate() {
        let m = (n as f64 * a / tot) as usize;
        let ax = k / 2;
        let sg = if k % 2 == 0 { -1.0 } else { 1.0 };
        for _ in 0..m {
            let mut p = [rnd() * h[0], rnd() * h[1], rnd() * h[2]];
            p[ax] = sg * h[ax];
            out.push(p);
        }
    }
    out
}
/// 상자 표면까지 거리(상자 틀)
fn box_dist(p: V3, d: V3) -> f64 {
    let h = mul(d, 0.5);
    let q = [p[0].abs() - h[0], p[1].abs() - h[1], p[2].abs() - h[2]];
    let out = norm([q[0].max(0.0), q[1].max(0.0), q[2].max(0.0)]);
    let ins = q[0].max(q[1]).max(q[2]).min(0.0);
    out + ins.abs()
}

/// 격자 해시 최근접
struct Grid { cell: f64, map: std::collections::HashMap<(i64, i64, i64), Vec<usize>>, p: Vec<V3> }
impl Grid {
    fn new(p: Vec<V3>, cell: f64) -> Self {
        let mut map: std::collections::HashMap<(i64, i64, i64), Vec<usize>> = Default::default();
        for (i, q) in p.iter().enumerate() {
            map.entry(Self::k(q, cell)).or_default().push(i);
        }
        Grid { cell, map, p }
    }
    fn k(q: &V3, c: f64) -> (i64, i64, i64) { ((q[0] / c).floor() as i64, (q[1] / c).floor() as i64, (q[2] / c).floor() as i64) }
    fn nearest_idx(&self, q: V3) -> (Option<usize>, f64) {
        let (x, y, z) = Self::k(&q, self.cell);
        let mut best = (None, f64::INFINITY);
        for r in 1..6 {
            for dx in -r..=r {
                for dy in -r..=r {
                    for dz in -r..=r {
                        if let Some(l) = self.map.get(&(x + dx, y + dy, z + dz)) {
                            for &i in l {
                                let e = norm(sub(self.p[i], q));
                                if e < best.1 {
                                    best = (Some(i), e);
                                }
                            }
                        }
                    }
                }
            }
            if best.1 < (r as f64) * self.cell {
                break;
            }
        }
        best
    }
    fn nearest(&self, q: V3) -> f64 {
        let (x, y, z) = Self::k(&q, self.cell);
        let mut best = f64::INFINITY;
        for r in 1i64..40 {
            for dx in -r..=r {
                for dy in -r..=r {
                    for dz in -r..=r {
                        if dx.abs() != r && dy.abs() != r && dz.abs() != r {
                            continue;
                        }
                        if let Some(l) = self.map.get(&(x + dx, y + dy, z + dz)) {
                            for &i in l {
                                best = best.min(norm(sub(self.p[i], q)));
                            }
                        }
                    }
                }
            }
            if best < (r as f64) * self.cell {
                break;
            }
        }
        best
    }
}

/// 상자를 메쉬 점에 맞춤: 주축 정렬(부호 8 가지) + 강체 ICP(상자 → 점 거리 최소). 결과 = 메쉬 점을 상자 틀로 옮기는 (R, c)
fn fit_box(pts: &[V3], d: V3) -> ([V3; 3], V3) {
    let (c0, ax) = pca(pts);
    let mut best = (f64::INFINITY, ax, c0);
    for sg in 0..8 {
        let s = [if sg & 1 == 1 { -1.0 } else { 1.0 }, if sg & 2 == 2 { -1.0 } else { 1.0 }, 1.0];
        let mut r = [mul(ax[0], s[0]), mul(ax[1], s[1]), [0.0; 3]];
        r[2] = cross(r[0], r[1]);
        let mut c = c0;
        // 대칭 ICP: (메쉬 점 → 상자 표면) + (상자 표본 → 가장 가까운 메쉬 점), 강체 Kabsch
        let bs = box_samples(d, 4000);
        let step = (pts.len() / 4000).max(1);
        let sub_pts: Vec<V3> = pts.iter().step_by(step).cloned().collect();
        for _ in 0..30 {
            let local: Vec<V3> = sub_pts.iter().map(|p| { let q = sub(*p, c); [dot(q, r[0]), dot(q, r[1]), dot(q, r[2])] }).collect();
            let mut a: Vec<V3> = local.clone();
            let mut b: Vec<V3> = local.iter().map(|q| closest_on_box(*q, d)).collect();
            let g = Grid::new(local.clone(), 0.003);
            for q in &bs {
                let (i, _) = g.nearest_idx(*q);
                if let Some(i) = i {
                    a.push(local[i]);
                    b.push(*q);
                }
            }
            let (rr, tt) = kabsch(&a, &b);
            let nr = [0, 1, 2].map(|i| [0usize, 1, 2].iter().fold([0.0; 3], |acc, &k| add(acc, mul(r[k], rr[i][k]))));
            let r2 = [nr[0], nr[1], nr[2]];
            let shift = [0usize, 1, 2].iter().fold([0.0; 3], |acc, &k| add(acc, mul(r2[k], tt[k])));
            c = sub(c, shift);
            r = r2;
        }
        let e: f64 = pts.iter().map(|p| { let q = sub(*p, c); box_dist([dot(q, r[0]), dot(q, r[1]), dot(q, r[2])], d) }).sum::<f64>() / pts.len() as f64;
        if e < best.0 {
            best = (e, r, c);
        }
    }
    (best.1, best.2)
}
fn closest_on_box(q: V3, d: V3) -> V3 {
    let h = mul(d, 0.5);
    let mut p = [q[0].clamp(-h[0], h[0]), q[1].clamp(-h[1], h[1]), q[2].clamp(-h[2], h[2])];
    if (0..3).all(|k| q[k].abs() < h[k]) {
        // 안쪽: 가장 가까운 면으로
        let k = (0..3).min_by(|&a, &b| (h[a] - q[a].abs()).partial_cmp(&(h[b] - q[b].abs())).unwrap()).unwrap();
        p[k] = h[k] * q[k].signum();
    }
    p
}
fn kabsch(a: &[V3], b: &[V3]) -> ([[f64; 3]; 3], V3) {
    let n = a.len() as f64;
    let ca = mul(a.iter().fold([0.0; 3], |s, &x| add(s, x)), 1.0 / n);
    let cb = mul(b.iter().fold([0.0; 3], |s, &x| add(s, x)), 1.0 / n);
    let mut s = [[0.0; 3]; 3];
    for (p, q) in a.iter().zip(b) {
        let (x, y) = (sub(*p, ca), sub(*q, cb));
        for i in 0..3 {
            for j in 0..3 {
                s[i][j] += x[i] * y[j];
            }
        }
    }
    // Horn 사원수
    let nm = [
        [s[0][0] + s[1][1] + s[2][2], s[1][2] - s[2][1], s[2][0] - s[0][2], s[0][1] - s[1][0]],
        [s[1][2] - s[2][1], s[0][0] - s[1][1] - s[2][2], s[0][1] + s[1][0], s[2][0] + s[0][2]],
        [s[2][0] - s[0][2], s[0][1] + s[1][0], -s[0][0] + s[1][1] - s[2][2], s[1][2] + s[2][1]],
        [s[0][1] - s[1][0], s[2][0] + s[0][2], s[1][2] + s[2][1], -s[0][0] - s[1][1] + s[2][2]],
    ];
    // 거듭제곱으로 가장 큰 고유벡터(대각 이동)
    let mut q = [1.0, 0.0, 0.0, 0.0];
    let sh = nm.iter().map(|r| r.iter().map(|x: &f64| x.abs()).sum::<f64>()).fold(0.0, f64::max);
    for _ in 0..200 {
        let mut nq = [0.0; 4];
        for i in 0..4 {
            nq[i] = (0..4).map(|k| nm[i][k] * q[k]).sum::<f64>() + sh * q[i];
        }
        let l = nq.iter().map(|x| x * x).sum::<f64>().sqrt();
        q = nq.map(|x| x / l);
    }
    let r = kin::quat_mat([q[0], q[1], q[2], q[3]]);
    let rca = [0, 1, 2].map(|i| dot(r[i], ca));
    (r, sub(cb, rca))
}

/// 정답 상자 대비 지표(메쉬 점은 미터, 상자는 mm → m)
struct Metrics { dims: V3, chamfer: f64, iou: f64, vis: f64, inf: f64 }
fn evaluate(v: &[V3], f: &[[u32; 3]], vis: Option<&[bool]>, gt_mm: V3) -> Metrics {
    let d = mul(gt_mm, 1e-3);
    let s = area_samples(v, f, 30000, 7);
    let (r, c) = fit_box(&s, d);
    let to_box = |p: V3| { let q = sub(p, c); [dot(q, r[0]), dot(q, r[1]), dot(q, r[2])] };
    let sb: Vec<V3> = s.iter().map(|p| to_box(*p)).collect();
    // 치수: 상자 축으로 잰 범위(98% 구간, 떠 있는 조각 무시)
    let mut dims = [0.0; 3];
    for k in 0..3 {
        let mut a: Vec<f64> = sb.iter().map(|p| p[k]).collect();
        a.sort_by(|x, y| x.partial_cmp(y).unwrap());
        dims[k] = (a[a.len() * 995 / 1000] - a[a.len() * 5 / 1000]) * 1e3;
    }
    // Chamfer: 메쉬 → 상자 표면(해석적), 상자 표본 → 메쉬 표본
    let m2b = sb.iter().map(|p| box_dist(*p, d)).sum::<f64>() / sb.len() as f64;
    let g = Grid::new(sb.clone(), 0.002);
    let bs = box_samples(d, 30000);
    let b2m = bs.iter().map(|p| g.nearest(*p)).sum::<f64>() / bs.len() as f64;
    let chamfer = 0.5 * (m2b + b2m) * 1e3;
    // IoU: 1 mm 칸, 메쉬 안쪽 = z 방향 광선 교차 짝수
    // IoU: 생성 메쉬에 떠 있는 안쪽 조각이 있으면 홀짝 세기가 틀리므로 닫기(res 128)로 다시 짠 메쉬로
    let mut mm = Mesh { verts: v.iter().map(|p| p.map(|x| x as f32)).collect(), faces: f.to_vec(), labels: vec![] };
    let wt = mm.watertight(128).unwrap();
    let vb: Vec<V3> = verts(&wt).iter().map(|p| to_box(*p)).collect();
    let iou = voxel_iou(&vb, &wt.faces, d, 0.001);
    // 보이는 / 추정 꼭짓점 → 상자 표면 평균 거리(mm)
    let (mut sv, mut nv, mut si, mut ni) = (0.0, 0, 0.0, 0);
    if let Some(vis) = vis {
        for (i, p) in vb.iter().enumerate() {
            let e = box_dist(*p, d);
            if vis[i] {
                sv += e;
                nv += 1;
            } else {
                si += e;
                ni += 1;
            }
        }
    }
    Metrics { dims, chamfer, iou, vis: if nv > 0 { sv / nv as f64 * 1e3 } else { f64::NAN }, inf: if ni > 0 { si / ni as f64 * 1e3 } else { f64::NAN } }
}
fn voxel_iou(v: &[V3], f: &[[u32; 3]], d: V3, h: f64) -> f64 {
    let mut lo = mul(d, -0.5);
    let mut hi = mul(d, 0.5);
    for p in v {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let nx = ((hi[0] - lo[0]) / h).ceil() as usize + 1;
    let ny = ((hi[1] - lo[1]) / h).ceil() as usize + 1;
    let nz = ((hi[2] - lo[2]) / h).ceil() as usize + 1;
    // 열마다 z 교차
    let mut cols: Vec<Vec<f64>> = vec![vec![]; nx * ny];
    for t in f {
        let (a, b, c) = (v[t[0] as usize], v[t[1] as usize], v[t[2] as usize]);
        let x0 = ((a[0].min(b[0]).min(c[0]) - lo[0]) / h).floor().max(0.0) as usize;
        let x1 = (((a[0].max(b[0]).max(c[0]) - lo[0]) / h).ceil() as usize).min(nx - 1);
        let y0 = ((a[1].min(b[1]).min(c[1]) - lo[1]) / h).floor().max(0.0) as usize;
        let y1 = (((a[1].max(b[1]).max(c[1]) - lo[1]) / h).ceil() as usize).min(ny - 1);
        let den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]);
        if den.abs() < 1e-20 {
            continue;
        }
        for ix in x0..=x1 {
            for iy in y0..=y1 {
                let (px, py) = (lo[0] + (ix as f64 + 0.5) * h, lo[1] + (iy as f64 + 0.5) * h);
                let l0 = ((b[1] - c[1]) * (px - c[0]) + (c[0] - b[0]) * (py - c[1])) / den;
                let l1 = ((c[1] - a[1]) * (px - c[0]) + (a[0] - c[0]) * (py - c[1])) / den;
                let l2 = 1.0 - l0 - l1;
                if l0 < 0.0 || l1 < 0.0 || l2 < 0.0 {
                    continue;
                }
                cols[ix * ny + iy].push(l0 * a[2] + l1 * b[2] + l2 * c[2]);
            }
        }
    }
    let hd = mul(d, 0.5);
    let (mut inter, mut uni) = (0usize, 0usize);
    for ix in 0..nx {
        for iy in 0..ny {
            let col = &mut cols[ix * ny + iy];
            col.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let (px, py) = (lo[0] + (ix as f64 + 0.5) * h, lo[1] + (iy as f64 + 0.5) * h);
            for iz in 0..nz {
                let pz = lo[2] + (iz as f64 + 0.5) * h;
                let inside_m = col.iter().filter(|&&z| z < pz).count() % 2 == 1;
                let inside_b = px.abs() <= hd[0] && py.abs() <= hd[1] && pz.abs() <= hd[2];
                if inside_m && inside_b {
                    inter += 1;
                }
                if inside_m || inside_b {
                    uni += 1;
                }
            }
        }
    }
    if std::env::var("S3D_IOUDBG").is_ok() {
        let mut vol = 0.0;
        for t in f {
            vol += dot(v[t[0] as usize], cross(v[t[1] as usize], v[t[2] as usize])) / 6.0;
        }
        let nin: usize = (0..nx * ny).map(|i| { let _ = i; 0 }).sum();
        let _ = nin;
        eprintln!("IoU: 메쉬 부피 {:.2} cm³, 상자 {:.2} cm³, 교 {} 합 {} 칸", vol * 1e6, d[0] * d[1] * d[2] * 1e6, inter, uni);
    }
    inter as f64 / uni.max(1) as f64
}

// ---------- 렌더(소프트웨어 래스터) ----------
struct Canvas { w: usize, h: usize, rgb: Vec<[f32; 3]>, z: Vec<f32> }
impl Canvas {
    fn new(w: usize, h: usize, bg: [f32; 3]) -> Self { Canvas { w, h, rgb: vec![bg; w * h], z: vec![f32::INFINITY; w * h] } }
    /// 카메라 틀 점(OpenCV) 메쉬를 K 로 그림(램버트, 색 col(face))
    fn mesh(&mut self, v: &[V3], f: &[[u32; 3]], k: [f64; 4], col: &dyn Fn(usize) -> [f32; 3], alpha: f32) {
        let pr: Vec<(f64, f64, f64)> = v.iter().map(|p| (k[0] * p[0] / p[2] + k[2], k[1] * p[1] / p[2] + k[3], p[2])).collect();
        for (fi, t) in f.iter().enumerate() {
            let (a, b, c) = (pr[t[0] as usize], pr[t[1] as usize], pr[t[2] as usize]);
            if a.2 <= 0.0 || b.2 <= 0.0 || c.2 <= 0.0 {
                continue;
            }
            let n = unit(cross(sub(v[t[1] as usize], v[t[0] as usize]), sub(v[t[2] as usize], v[t[0] as usize])));
            let shade = (0.35 + 0.65 * (-n[2]).max(0.0)) as f32;
            let cc = col(fi).map(|x| x * shade);
            let x0 = a.0.min(b.0).min(c.0).floor().max(0.0) as usize;
            let x1 = (a.0.max(b.0).max(c.0).ceil() as usize).min(self.w - 1);
            let y0 = a.1.min(b.1).min(c.1).floor().max(0.0) as usize;
            let y1 = (a.1.max(b.1).max(c.1).ceil() as usize).min(self.h - 1);
            let den = (b.1 - c.1) * (a.0 - c.0) + (c.0 - b.0) * (a.1 - c.1);
            if den.abs() < 1e-12 || x0 > x1 || y0 > y1 {
                continue;
            }
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
                    let l0 = ((b.1 - c.1) * (px - c.0) + (c.0 - b.0) * (py - c.1)) / den;
                    let l1 = ((c.1 - a.1) * (px - c.0) + (a.0 - c.0) * (py - c.1)) / den;
                    let l2 = 1.0 - l0 - l1;
                    if l0 < 0.0 || l1 < 0.0 || l2 < 0.0 {
                        continue;
                    }
                    let z = (l0 * a.2 + l1 * b.2 + l2 * c.2) as f32;
                    let i = y * self.w + x;
                    if z < self.z[i] {
                        self.z[i] = z;
                        self.rgb[i] = [0, 1, 2].map(|q| self.rgb[i][q] * (1.0 - alpha) + cc[q] * alpha);
                    }
                }
            }
        }
    }
    fn line(&mut self, a: (f64, f64), b: (f64, f64), col: [f32; 3]) {
        let n = ((b.0 - a.0).abs().max((b.1 - a.1).abs()) as usize).max(1);
        for i in 0..=n {
            let t = i as f64 / n as f64;
            let (x, y) = (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
            if x >= 0.0 && y >= 0.0 && (x as usize) < self.w && (y as usize) < self.h {
                self.rgb[y as usize * self.w + x as usize] = col;
            }
        }
    }
}
fn photo_canvas(rgb: &[u8]) -> Canvas {
    let mut c = Canvas::new(640, 480, [0.0; 3]);
    for i in 0..640 * 480 {
        c.rgb[i] = [rgb[3 * i] as f32 / 255.0, rgb[3 * i + 1] as f32 / 255.0, rgb[3 * i + 2] as f32 / 255.0];
    }
    c
}
/// 물체 틀(미터) 메쉬를 비스듬한 가상 카메라로(정답 상자 선 같이)
fn object_view(v: &[V3], f: &[[u32; 3]], col: &dyn Fn(usize) -> [f32; 3], box_r: ([V3; 3], V3), gt: V3, title_tint: [f32; 3]) -> Canvas {
    let mut cv = Canvas::new(640, 480, [0.12, 0.12, 0.14]);
    let (r, c) = box_r;
    // 상자 틀 좌표로 옮겨 그림 → 가상 카메라: 위 비스듬히
    let to_box = |p: V3| { let q = sub(p, c); [dot(q, r[0]), dot(q, r[1]), dot(q, r[2])] };
    let yaw: f64 = 0.6;
    let pitch: f64 = 0.9;
    let rot = |p: V3| {
        let (cy, sy, cp, sp) = (yaw.cos(), yaw.sin(), pitch.cos(), pitch.sin());
        let a = [cy * p[0] - sy * p[1], sy * p[0] + cy * p[1], p[2]];
        [a[0], cp * a[1] - sp * a[2], sp * a[1] + cp * a[2] + 0.25]
    };
    let vb: Vec<V3> = v.iter().map(|p| rot(to_box(*p))).collect();
    let k = [1400.0, 1400.0, 320.0, 240.0];
    cv.mesh(&vb, f, k, col, 1.0);
    let h = mul(gt, 0.5e-3);
    let corners: Vec<V3> = (0..8).map(|i| [if i & 1 == 1 { h[0] } else { -h[0] }, if i & 2 == 2 { h[1] } else { -h[1] }, if i & 4 == 4 { h[2] } else { -h[2] }]).collect();
    let pj = |p: V3| { let q = rot(p); (k[0] * q[0] / q[2] + k[2], k[1] * q[1] / q[2] + k[3]) };
    for a in 0..8 {
        for bit in [1, 2, 4] {
            let b = a ^ bit;
            if b > a {
                cv.line(pj(corners[a]), pj(corners[b]), title_tint);
            }
        }
    }
    cv
}
fn save_row(rows: &[Vec<Canvas>], path: &Path) {
    let (cw, ch) = (640usize, 480usize);
    let ncol = rows.iter().map(|r| r.len()).max().unwrap();
    let (w, h) = (cw * ncol / 2, ch * rows.len() / 2);
    let mut img = image::RgbImage::new(w as u32, h as u32);
    for (ri, row) in rows.iter().enumerate() {
        for (ci, c) in row.iter().enumerate() {
            for y in 0..ch / 2 {
                for x in 0..cw / 2 {
                    let mut a = [0.0f32; 3];
                    for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                        let p = c.rgb[(2 * y + dy) * cw + 2 * x + dx];
                        for q in 0..3 {
                            a[q] += p[q] * 0.25;
                        }
                    }
                    img.put_pixel((ci * cw / 2 + x) as u32, (ri * ch / 2 + y) as u32, image::Rgb(a.map(|v| (v.clamp(0.0, 1.0) * 255.0) as u8)));
                }
            }
        }
    }
    img.save(path).unwrap();
}

/// 집게 두 턱 안쪽 면 가운데(세계) · 벌림 폭: 고정 턱 · 움직이는 턱 패드 상자(so101_task_robot.xml)
fn jaw_contact(r: &kin::Robot, q: &[f64; 6]) -> (V3, V3, f64) {
    let bp = r.body_poses(q);
    let g = bp.iter().find(|b| b.0 == "gripper").unwrap();
    let m = bp.iter().find(|b| b.0 == "moving_jaw_so101_v1").unwrap();
    let (gr, mr) = (kin::quat_mat(g.2), kin::quat_mat(m.2));
    let w = |p: V3, rr: &[[f64; 3]; 3], o: V3| add(o, [0, 1, 2].map(|i| dot(rr[i], p)));
    let cf = w([-0.0174, -0.0002, -0.0842], &gr, g.1);
    let cm = w([-0.0033, -0.0609, 0.0192], &mr, m.1);
    let a = unit(sub(cm, cf));
    // 상자 반 크기를 축 a 로 투영
    let hf: f64 = [[0.0095, 0.0, 0.0], [0.0, 0.0086, 0.0], [0.0, 0.0, 0.0202]].iter().map(|e| dot(a, [0, 1, 2].map(|i| dot(gr[i], *e))).abs()).sum();
    let hm: f64 = [[0.0090, 0.0, 0.0], [0.0, 0.0211, 0.0], [0.0, 0.0, 0.0084]].iter().map(|e| dot(a, [0, 1, 2].map(|i| dot(mr[i], *e))).abs()).sum();
    let p1 = add(cf, mul(a, hf));
    let p2 = sub(cm, mul(a, hm));
    (p1, p2, dot(sub(p2, p1), a).max(0.0))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |k: &str, d: &str| -> String { args.iter().position(|a| a == k).map(|i| args[i + 1].clone()).unwrap_or_else(|| d.to_string()) };
    let home = std::env::var("HOME").unwrap();
    let root = PathBuf::from(arg("--root", &format!("{home}/skillarm/vla/data/real_demo/eraser_1123")));
    let dl = PathBuf::from(arg("--dl", &format!("{home}/pam/data/da3mv/L_k8s_umeyama.dl")));
    let weights = arg("--weights", &format!("{home}/pam/models/sam3d/sam3d.safetensors"));
    let sam3dir = arg("--sam3", &format!("{home}/pam/models/sam3"));
    let out = PathBuf::from(arg("--out", &format!("{home}/pam/data/sam3d/eval")));
    let obj = arg("--object", "eraser:72x27x12");
    let (oname, odims) = obj.split_once(':').unwrap();
    let dv: Vec<f64> = odims.split('x').map(|x| x.parse().unwrap()).collect();
    let mut gt = [dv[0], dv[1], dv[2]];
    gt.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let steps: Vec<i32> = arg("--steps", "2,8").split(',').map(|x| x.parse().unwrap()).collect();
    let eps: Vec<usize> = arg("--eps", "0,1,2,3,4,5,6,7").split(',').map(|x| x.parse().unwrap()).collect();
    let nviews: usize = arg("--views", "4").parse().unwrap();
    std::fs::create_dir_all(&out).unwrap();
    let robot = kin::load(&PathBuf::from(format!("{home}/skillarm/models/so101/so101_task_robot.xml"))).unwrap();
    let intr = robot.intrinsics(640, 480);
    let kk = [intr.f as f32, 0.0, intr.cx as f32, 0.0, intr.f as f32, intr.cy as f32, 0.0, 0.0, 1.0];
    if std::env::var("S3D_JAW").is_ok() {
        let st0 = [0.0f64, 0.0, 0.0, 0.0, 0.0, 0.0];
        for g in [0.0, 0.0063, 0.05, 0.1, 0.15, 0.3, 0.66] {
            let mut s = st0;
            s[5] = g;
            let q = kin::rec_to_rad(&s);
            let (_, _, w) = jaw_contact(&robot, &q);
            eprintln!("집게 {g:.4} → q {:.3} rad, 폭 {:.1} mm", q[5], w * 1e3);
        }
        return;
    }
    if std::env::var("S3D_SELFTEST").is_ok() {
        // 정답 상자 메쉬(돌림)로 지표 확인: 치수 = 정답, Chamfer ≈ 0, IoU ≈ 1
        let d = mul(gt, 1e-3);
        let mut v = vec![];
        let mut f = vec![];
        let n = 20;
        let h = mul(d, 0.5);
        let mut idx = std::collections::HashMap::new();
        let mut vid = |p: [i32; 3], v: &mut Vec<V3>| -> u32 {
            *idx.entry(p).or_insert_with(|| { v.push([p[0] as f64 / n as f64 * d[0] - h[0], p[1] as f64 / n as f64 * d[1] - h[1], p[2] as f64 / n as f64 * d[2] - h[2]]); (v.len() - 1) as u32 })
        };
        for ax in 0..3 {
            for side in 0..2 {
                for a in 0..n {
                    for b in 0..n {
                        let mk = |u: i32, w: i32| { let mut c = [0; 3]; c[ax] = side * n; c[(ax + 1) % 3] = u; c[(ax + 2) % 3] = w; c };
                        let q = [mk(a, b), mk(a + 1, b), mk(a + 1, b + 1), mk(a, b + 1)].map(|c| vid(c, &mut v));
                        if side == 1 { f.push([q[0], q[1], q[2]]); f.push([q[0], q[2], q[3]]); } else { f.push([q[0], q[2], q[1]]); f.push([q[0], q[3], q[2]]); }
                    }
                }
            }
        }
        let r = kin::quat_mat([0.9, 0.2, 0.3, 0.1]);
        let vr: Vec<V3> = v.iter().map(|p| add([0, 1, 2].map(|i| dot(r[i], *p)), [0.1, 0.2, 0.3])).collect();
        let m = evaluate(&vr, &f, None, gt);
        eprintln!("자체 시험: 치수 {:?} Chamfer {:.3} IoU {:.3}", m.dims, m.chamfer, m.iou);
        return;
    }
    eprintln!("깊이 덤프 읽는 중");
    let depth = read_dl(&dl);
    // 에피소드마다 프레임(깊이가 있는 것, 집기 전 단계)
    struct Ep { name: String, state: Vec<[f64; 6]>, phase: Vec<i64>, frames: Vec<(usize, PathBuf)>, ctr: V3 }
    let mut list = vec![];
    for &e in &eps {
        let dir = root.join(format!("ep_{e:06}"));
        let Ok(meta) = std::fs::read(dir.join("meta.json")) else { continue };
        let m: serde_json::Value = serde_json::from_slice(&meta).unwrap();
        let state: Vec<[f64; 6]> = m["state"].as_array().unwrap().iter().map(|s| { let a = s.as_array().unwrap(); [0, 1, 2, 3, 4, 5].map(|k| a[k].as_f64().unwrap()) }).collect();
        let phase: Vec<i64> = m["phase"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
        let mut frames = vec![];
        for step in 0..state.len() {
            let p = dir.join(format!("rgb_{step:04}.jpg"));
            if phase[step] <= 1 && depth.contains_key(p.to_str().unwrap()) {
                frames.push((step, p));
            }
        }
        let ctr = [m["eraser_ctr"][0].as_f64().unwrap_or(0.0), m["eraser_ctr"][1].as_f64().unwrap_or(0.0), kin::DESK_Z + 0.006];
        list.push(Ep { name: format!("ep_{e:06}"), state, phase, frames, ctr });
    }
    // 1) SAM 3 마스크(모든 후보 프레임 한 번에, 끝나면 GPU 풀어 줌)
    let mut all: Vec<(PathBuf, Vec<u8>)> = vec![];
    for e in &list {
        for (_, p) in &e.frames {
            let im = image::open(p).unwrap().to_rgb8().into_raw();
            all.push((p.clone(), im));
        }
    }
    eprintln!("SAM 3 마스크: {} 장", all.len());
    let masks = segment_all(&sam3dir, &all, oname);
    let seg_kind = if masks.is_some() { "SAM 3" } else { "씨앗 점 영역 키우기(meta 물체 위치 투영)" };
    let mut mask_of: BTreeMap<PathBuf, (Vec<u8>, f32)> = BTreeMap::new();
    let lag0 = (kin::CAM_LAG_S * 30.0).round() as usize;
    let mut k = 0;
    for e in &list {
        for (s, p) in &e.frames {
            let m = match &masks {
                Some(ms) => ms[k].clone(),
                None => {
                    let c = twc(&robot.camera(&kin::rec_to_rad(&e.state[s.saturating_sub(lag0)])));
                    let pc = apply(&inv(&c), e.ctr);
                    if pc[2] > 0.02 { seed_mask(&all[k].1, (intr.f * pc[0] / pc[2] + intr.cx, intr.f * pc[1] / pc[2] + intr.cy)) } else { None }
                }
            };
            if let Some(m) = m {
                mask_of.insert(p.clone(), m);
            }
            k += 1;
        }
    }
    let rgb_of: BTreeMap<PathBuf, Vec<u8>> = all.into_iter().collect();
    // 2) 생성기
    let mut g = Generator::open(&weights, &GenOpts { ss_steps: steps[0], slat_steps: steps[1], mem_limit_mb: 3000, ..Default::default() }).unwrap();
    let mut rows: Vec<String> = vec![];
    let mut table: Vec<(String, [Metrics; 4], f64, f64, [f32; 6])> = vec![];
    for e in &list {
        // 첫 시점: 마스크가 크고 가장자리에 닿지 않는 첫 프레임
        let good = |p: &PathBuf| -> bool {
            let Some((m, _)) = mask_of.get(p) else { return false };
            let n: usize = m.iter().map(|&x| x as usize).sum();
            if n < 800 {
                return false;
            }
            let (mut x0, mut y0, mut x1, mut y1) = (640, 480, 0, 0);
            for y in 0..480 {
                for x in 0..640 {
                    if m[y * 640 + x] > 0 {
                        x0 = x0.min(x);
                        x1 = x1.max(x);
                        y0 = y0.min(y);
                        y1 = y1.max(y);
                    }
                }
            }
            let _ = (x0, y0, x1, y1);
            true
        };
        let usable: Vec<&(usize, PathBuf)> = e.frames.iter().filter(|(_, p)| good(p)).collect();
        let extra: Vec<&(usize, PathBuf)> = e.frames.iter().filter(|(_, p)| mask_of.get(p).map(|m| m.0.iter().map(|&x| x as usize).sum::<usize>() >= 600).unwrap_or(false)).collect();
        if usable.is_empty() {
            eprintln!("{}: 쓸 만한 시점 없음(후보 {} 장, 마스크 {} 장)", e.name, e.frames.len(), e.frames.iter().filter(|(_, p)| mask_of.contains_key(p)).count());
            continue;
        }
        let (s0, p0) = usable[0];
        let lag = (kin::CAM_LAG_S * 30.0).round() as usize;
        let cam = |s: usize| twc(&robot.camera(&kin::rec_to_rad(&e.state[s.saturating_sub(lag)])));
        let rgb0 = &rgb_of[p0];
        let (m0, sc0) = &mask_of[p0];
        let d0 = &depth[p0.to_str().unwrap()];
        let gn = g.generate(rgb0, m0, d0, &kk, 640, 480).unwrap();
        // A: 생성 그대로(모델 자세 · 크기)
        let mut mesh = gn.mesh;
        let mut t0 = gn.t_cam_obj;
        let mut s0m = gn.scale;
        let v_obj = verts(&mesh);
        let f = mesh.faces.clone();
        let tc = from16(&t0);
        let vis0 = |v_cam: &[V3]| visible(v_cam, &f, [intr.f, intr.f, intr.cx, intr.cy]);
        let cam_pts = |s: f64, t: &[[f64; 4]; 4]| -> Vec<V3> { v_obj.iter().map(|p| apply(t, mul(*p, s))).collect() };
        let vc_a = cam_pts(s0m as f64, &tc);
        let vis_a = vis0(&vc_a);
        let met_a: Vec<V3> = v_obj.iter().map(|p| mul(*p, s0m as f64)).collect();
        let ma = evaluate(&met_a, &f, Some(&vis_a), gt);
        // A': 미터 맞춤(보이는 부분 ↔ DA3 깊이 점)
        let pts = pam_sam3d::depth_points(d0, Some(m0), 640, 480, &kk, 2).unwrap();
        let fit = mesh.align(&pts, &kk, 640, 480, false, &mut t0, &mut s0m).unwrap();
        let tc1 = from16(&t0);
        let met_b: Vec<V3> = v_obj.iter().map(|p| mul(*p, s0m as f64)).collect();
        let vc_b = cam_pts(s0m as f64, &tc1);
        let vis_b = vis0(&vc_b);
        let mb = evaluate(&met_b, &f, Some(&vis_b), gt);
        // B: 여러 시점(첫 시점 + 뒤 프레임 고루), 물체 틀 미터 메쉬로
        mesh.bake_scale(s0m);
        let t_w_obj = mm4(&cam(*s0), &tc1);
        let pick: Vec<&&(usize, PathBuf)> = if extra.len() <= nviews { extra.iter().collect() } else { (0..nviews).map(|i| &extra[i * (extra.len() - 1) / (nviews - 1)]).collect() };
        let views: Vec<View> = pick
            .iter()
            .map(|(s, p)| {
                let t = mm4(&inv(&cam(*s)), &t_w_obj);
                View { depth: &depth[p.to_str().unwrap()], mask: Some(&mask_of[p].0), w: 640, h: 480, k: kk, t_cam_obj: to16(&t) }
            })
            .collect();
        let (mut mv, nmeas) = mesh.refine_with_views(&views, 96, 0.0).unwrap();
        let vm = verts(&mv);
        let lab: Vec<bool> = mv.labels.iter().map(|&l| l != 0).collect();
        let mc = evaluate(&vm, &mv.faces, Some(&lab), gt);
        // C: 집게 접촉(닫힌 턱 폭, 정지한 첫 순간)
        let gmin = e.state.iter().map(|s| s[5]).fold(f64::INFINITY, f64::min);
        let sg = (0..e.state.len()).find(|&i| e.state[i][5] < gmin + 0.004 && e.phase[i] >= 2).unwrap_or(e.state.len() - 1);
        let (p1, p2, width) = jaw_contact(&robot, &kin::rec_to_rad(&e.state[sg]));
        let t_obj_w = inv(&t_w_obj);
        let (o1, o2) = (apply(&t_obj_w, p1), apply(&t_obj_w, p2));
        eprintln!("  접촉 단계 {sg}: 턱 가운데(물체 틀) {:?} mm, 폭 {:.1} mm, 물체 중심(세계) {:?}, 메쉬 면 {} → {}", mul(add(o1, o2), 500.0).map(|x| x.round()), width * 1e3, apply(&t_w_obj, [0.0; 3]).map(|x| (x * 1e3).round()), f.len(), mv.faces.len());
        for (k, m) in [&ma, &mb, &mc].iter().enumerate() {
            eprintln!("  단계 {k}: 치수 {:?} Chamfer {:.2} IoU {:.3} 보임 {:.2} 추정 {:.2}", m.dims.map(|x| (x * 10.0).round() / 10.0), m.chamfer, m.iou, m.vis, m.inf);
        }
        let mut mcm = mv.clone();
        let rep = mcm.refine_with_contact(&[Contact { p1: o1.map(|x| x as f32), p2: o2.map(|x| x as f32), width: width as f32 }]).unwrap();
        let vcm = verts(&mcm);
        let labc: Vec<bool> = mcm.labels.iter().map(|&l| l != 0).collect();
        let md = evaluate(&vcm, &mcm.faces, Some(&labc), gt);
        eprintln!(
            "{}: 시점 {} → {:?} mm, 맞춤 rms {:.1} mm, 시점 {} 장 잰 꼭짓점 {}, 접촉 폭 {:.1} mm(축 두께 {:.1} → {:.1})",
            e.name, s0, mb.dims.map(|x| x.round()), fit.rms * 1e3, views.len(), nmeas, width * 1e3, rep.before * 1e3, rep.after * 1e3
        );
        // 렌더: 사진 | 사진 + 생성 메쉬 | 물체 틀(보임 초록 · 추정 주황) + 정답 상자 / 여러 시점 · 접촉 뒤
        let mut ph = photo_canvas(rgb0);
        for y in 1..479 {
            for x in 1..639 {
                let i = y * 640 + x;
                if m0[i] > 0 && (m0[i - 1] == 0 || m0[i + 1] == 0 || m0[i - 640] == 0 || m0[i + 640] == 0) {
                    ph.rgb[i] = [1.0, 0.2, 0.2];
                }
            }
        }
        let mut ov = photo_canvas(rgb0);
        let colv = |vis: &Vec<bool>, f: &Vec<[u32; 3]>| {
            let vis = vis.clone();
            let f = f.clone();
            move |fi: usize| if f[fi].iter().all(|&k| vis[k as usize]) { [0.3f32, 0.9, 0.4] } else { [1.0f32, 0.6, 0.2] }
        };
        ov.mesh(&vc_b, &f, [intr.f, intr.f, intr.cx, intr.cy], &colv(&vis_b, &f), 0.6);
        let bx = |p: &[V3], ff: &[[u32; 3]]| fit_box(&area_samples(p, ff, 20000, 3), mul(gt, 1e-3));
        let o1v = object_view(&met_b, &f, &colv(&vis_b, &f), bx(&met_b, &f), gt, [0.4, 0.7, 1.0]);
        let o2v = object_view(&vm, &mv.faces, &colv(&lab, &mv.faces), bx(&vm, &mv.faces), gt, [0.4, 0.7, 1.0]);
        let o3v = object_view(&vcm, &mcm.faces, &colv(&labc, &mcm.faces), bx(&vcm, &mcm.faces), gt, [0.4, 0.7, 1.0]);
        save_row(&[vec![ph, ov, o1v], vec![photo_canvas(&rgb_of[&pick[pick.len() - 1].1]), o2v, o3v]], &out.join(format!("{}.png", e.name)));
        mv.labels.clear();
        let _ = sc0;
        table.push((e.name.clone(), [ma, mb, mc, md], fit.rms as f64 * 1e3, width * 1e3, gn.ms));
        rows.push(e.name.clone());
    }
    // 표
    let mut md = String::new();
    md.push_str(&format!("# sam3d 실측 평가 — {oname} 정답 {:.0}×{:.0}×{:.0} mm\n\n", gt[0], gt[1], gt[2]));
    md.push_str(&format!("SS {} · SLAT {} 단계, 시점 최대 {nviews}, 마스크 {seg_kind}, 깊이 DA3 여러 시점(Umeyama), 자세 FK.\n\n", steps[0], steps[1]));
    md.push_str("| 에피소드 | 단계 | 치수 mm | 치수 오차 mm | Chamfer mm | IoU | 보이는 면 mm | 추정 면 mm |\n|---|---|---|---|---|---|---|---|\n");
    let names = ["A 생성", "A' + 미터 맞춤", "B + 여러 시점", "C + 집게 접촉"];
    let mut agg: Vec<Vec<[f64; 6]>> = vec![vec![]; 4];
    for (n, ms, _rms, _w, _) in &table {
        for (k, m) in ms.iter().enumerate() {
            let err = [0, 1, 2].map(|i| m.dims[i] - gt[i]);
            md.push_str(&format!(
                "| {n} | {} | {:.1}×{:.1}×{:.1} | {:+.1} {:+.1} {:+.1} | {:.2} | {:.3} | {:.2} | {:.2} |\n",
                names[k], m.dims[0], m.dims[1], m.dims[2], err[0], err[1], err[2], m.chamfer, m.iou, m.vis, m.inf
            ));
            agg[k].push([err[0].abs(), err[1].abs(), err[2].abs(), m.chamfer, m.iou, m.inf]);
        }
    }
    md.push_str("\n## 에피소드 평균 ± 표준편차\n\n| 단계 | |치수 오차| 길이 · 너비 · 두께 mm | Chamfer mm | IoU | 추정 면 mm |\n|---|---|---|---|---|\n");
    for k in 0..4 {
        let n = agg[k].len() as f64;
        if n == 0.0 {
            continue;
        }
        let st = |j: usize| {
            let m = agg[k].iter().map(|a| a[j]).sum::<f64>() / n;
            let sd = (agg[k].iter().map(|a| (a[j] - m).powi(2)).sum::<f64>() / n).sqrt();
            (m, sd)
        };
        let (a, b, c, d, i, f) = (st(0), st(1), st(2), st(3), st(4), st(5));
        md.push_str(&format!(
            "| {} | {:.1}±{:.1} · {:.1}±{:.1} · {:.1}±{:.1} | {:.2}±{:.2} | {:.3}±{:.3} | {:.2}±{:.2} |\n",
            names[k], a.0, a.1, b.0, b.1, c.0, c.1, d.0, d.1, i.0, i.1, f.0, f.1
        ));
    }
    let tms: Vec<f32> = table.iter().map(|t| t.4.iter().sum()).collect();
    md.push_str(&format!("\n생성 시간 ms(에피소드마다): {:?}\n", tms.iter().map(|x| x.round()).collect::<Vec<_>>()));
    md.push_str(&format!("맞춤 rms mm: {:?}, 접촉 폭 mm: {:?}\n", table.iter().map(|t| (t.2 * 10.0).round() / 10.0).collect::<Vec<_>>(), table.iter().map(|t| (t.3 * 10.0).round() / 10.0).collect::<Vec<_>>()));
    std::fs::write(out.join("eval.md"), &md).unwrap();
    println!("{md}");
}

/// 카메라 틀 꼭짓점 중 보이는 것(깊이 버퍼, 1/2 해상도)
fn visible(v: &[V3], f: &[[u32; 3]], k: [f64; 4]) -> Vec<bool> {
    let (w, h) = (320usize, 240usize);
    let mut zb = vec![f32::INFINITY; w * h];
    let pr: Vec<(f64, f64, f64)> = v.iter().map(|p| ((k[0] * p[0] / p[2] + k[2]) / 2.0, (k[1] * p[1] / p[2] + k[3]) / 2.0, p[2])).collect();
    for t in f {
        let (a, b, c) = (pr[t[0] as usize], pr[t[1] as usize], pr[t[2] as usize]);
        let x0 = a.0.min(b.0).min(c.0).floor().max(0.0) as usize;
        let x1 = (a.0.max(b.0).max(c.0).ceil().max(0.0) as usize).min(w - 1);
        let y0 = a.1.min(b.1).min(c.1).floor().max(0.0) as usize;
        let y1 = (a.1.max(b.1).max(c.1).ceil().max(0.0) as usize).min(h - 1);
        let den = (b.1 - c.1) * (a.0 - c.0) + (c.0 - b.0) * (a.1 - c.1);
        if den.abs() < 1e-12 {
            continue;
        }
        for y in y0..=y1 {
            for x in x0..=x1 {
                let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
                let l0 = ((b.1 - c.1) * (px - c.0) + (c.0 - b.0) * (py - c.1)) / den;
                let l1 = ((c.1 - a.1) * (px - c.0) + (a.0 - c.0) * (py - c.1)) / den;
                let l2 = 1.0 - l0 - l1;
                if l0 < -1e-6 || l1 < -1e-6 || l2 < -1e-6 {
                    continue;
                }
                let z = (l0 * a.2 + l1 * b.2 + l2 * c.2) as f32;
                let i = y * w + x;
                zb[i] = zb[i].min(z);
            }
        }
    }
    pr.iter()
        .map(|&(x, y, z)| {
            if x < 0.0 || y < 0.0 || x >= w as f64 || y >= h as f64 {
                return false;
            }
            let i = y as usize * w + x as usize;
            (z as f32) <= zb[i] + 0.002
        })
        .collect()
}
