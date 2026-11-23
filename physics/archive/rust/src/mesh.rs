//! 메시 자산: STL 읽기, MuJoCo `mjCMesh::Process` 와 같은 관성 · 중심 맞춤, 볼록 껍질 그래프, 다각형 면.
//! 껍질은 qhull 대신 자체 quickhull(삼각형 출력)로 만든다. 껍질 꼭짓점 집합은 같고 순서만 다르다.

use crate::math::MINVAL;

const MJEPS: f64 = 1e-14;

/// 컴파일된 메시 하나
#[derive(Clone, Debug, Default)]
pub struct MeshData {
    pub name: String,
    pub vert: Vec<f32>,
    pub face: Vec<i32>,
    /// MuJoCo mesh_graph 형식: numvert, numface, vert_edgeadr[], vert_globalid[], edge_localid[], face_globalid[]
    pub graph: Vec<i32>,
    pub polygons: Vec<Vec<i32>>,
    pub polygon_normals: Vec<f64>,
    pub polygon_map: Vec<Vec<i32>>,
    pub pos: [f64; 3],
    pub quat: [f64; 4],
    pub scale: [f64; 3],
    pub volume: f64,
    pub boxsz: [f64; 3],
    pub aamm: [f64; 6],
}

/// 처리 전 메시 입력
pub struct MeshSpec {
    pub name: String,
    pub vert: Vec<f32>,
    pub face: Vec<i32>,
    pub scale: [f64; 3],
    pub maxhullvert: i32,
    pub needhull: bool,
}

/// 이진 STL 을 읽는다. 꼭짓점은 비트가 같은 것끼리 합친다(stl_decoder 와 같음, 처음 나온 순서).
pub fn load_stl(bytes: &[u8]) -> Result<(Vec<f32>, Vec<i32>), String> {
    if bytes.len() < 84 {
        return Err("STL 머리말이 짧음".into());
    }
    let nf = u32::from_le_bytes(bytes[80..84].try_into().unwrap()) as usize;
    if nf < 1 || nf > 200000 || nf * 50 != bytes.len() - 84 {
        return Err("이진 STL 이 아니거나 크기가 맞지 않음".into());
    }
    let mut map: std::collections::HashMap<[u32; 3], i32> = std::collections::HashMap::with_capacity(nf * 2);
    let mut vert = Vec::new();
    let mut face = vec![0i32; 3 * nf];
    for i in 0..nf {
        for j in 0..3 {
            let o = 84 + 50 * i + 12 * (j + 1);
            let k = [0, 1, 2].map(|c| u32::from_le_bytes(bytes[o + 4 * c..o + 4 * c + 4].try_into().unwrap()));
            let n = vert.len() as i32 / 3;
            let id = *map.entry(k).or_insert_with(|| {
                vert.extend(k.iter().map(|b| f32::from_bits(*b)));
                n
            });
            face[3 * i + j] = id;
        }
    }
    Ok((vert, face))
}

fn triangle(normal: Option<&mut [f64; 3]>, center: Option<&mut [f64; 3]>, v1: &[f64], v2: &[f64], v3: &[f64]) -> f64 {
    if let Some(c) = center {
        c[0] = (v1[0] + v2[0] + v3[0]) / 3.0;
        c[1] = (v1[1] + v2[1] + v3[1]) / 3.0;
        c[2] = (v1[2] + v2[2] + v3[2]) / 3.0;
    }
    let b = [v2[0] - v1[0], v2[1] - v1[1], v2[2] - v1[2]];
    let c = [v3[0] - v1[0], v3[1] - v1[1], v3[2] - v1[2]];
    let n = [b[1] * c[2] - b[2] * c[1], b[2] * c[0] - b[0] * c[2], b[0] * c[1] - b[1] * c[0]];
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if let Some(out) = normal {
        *out = n;
        if len < MINVAL {
            return 0.0;
        }
        out[0] /= len;
        out[1] /= len;
        out[2] /= len;
    }
    if len < MINVAL {
        return 0.0;
    }
    0.5 * len
}

/// mjuu_quat2mat (컴파일러판: 대각 합 순서가 엔진과 다르다)
pub fn uu_quat2mat(q: &[f64]) -> [f64; 9] {
    if q[0] == 1.0 && q[1] == 0.0 && q[2] == 0.0 && q[3] == 0.0 {
        return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    }
    let q00 = q[0] * q[0];
    let q01 = q[0] * q[1];
    let q02 = q[0] * q[2];
    let q03 = q[0] * q[3];
    let q11 = q[1] * q[1];
    let q12 = q[1] * q[2];
    let q13 = q[1] * q[3];
    let q22 = q[2] * q[2];
    let q23 = q[2] * q[3];
    let q33 = q[3] * q[3];
    [
        q00 + q11 - q22 - q33,
        2.0 * (q12 - q03),
        2.0 * (q13 + q02),
        2.0 * (q12 + q03),
        q00 - q11 + q22 - q33,
        2.0 * (q23 - q01),
        2.0 * (q13 - q02),
        2.0 * (q23 + q01),
        q00 - q11 - q22 + q33,
    ]
}
pub fn uu_normvec(v: &mut [f64]) -> f64 {
    let mut n = 0.0;
    for x in v.iter() {
        n += x * x;
    }
    if n < MJEPS {
        return 0.0;
    }
    n = n.sqrt();
    if (n - 1.0).abs() > MJEPS {
        for x in v.iter_mut() {
            *x /= n;
        }
    }
    n
}
pub fn uu_mulquat(a: &[f64], b: &[f64]) -> [f64; 4] {
    let mut t = [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ];
    uu_normvec(&mut t);
    t
}
pub fn uu_mulmat(a: &[f64], b: &[f64]) -> [f64; 9] {
    crate::math::mul_mat_mat3(a, b)
}
pub fn uu_mulvecmat(v: &[f64], m: &[f64]) -> [f64; 3] {
    crate::math::mul_mat_vec3(m, v)
}

/// mjuu_eig3 (컴파일러판)
pub fn uu_eig3(eigval: &mut [f64; 3], quat: &mut [f64; 4], mat: &[f64; 9], reltol: f64) {
    const TOL: f64 = 4e-15;
    const EPS: f64 = 1e-12;
    let mut scale: f64 = 0.0;
    for x in mat {
        scale = scale.max(x.abs());
    }
    let tol = scale * reltol.max(TOL);
    *quat = [1.0, 0.0, 0.0, 0.0];
    for _ in 0..500 {
        let ev = uu_quat2mat(quat);
        let t2 = crate::math::transpose3(&ev);
        let tmp = uu_mulmat(&t2, mat);
        let d = uu_mulmat(&tmp, &ev);
        eigval[0] = d[0];
        eigval[1] = d[4];
        eigval[2] = d[8];
        let (rk, ck, rotk) = if d[1].abs() > d[2].abs() && d[1].abs() > d[5].abs() {
            (0, 1, 2)
        } else if d[2].abs() > d[5].abs() {
            (0, 2, 1)
        } else {
            (1, 2, 0)
        };
        if d[3 * rk + ck].abs() <= tol {
            break;
        }
        let tau = (d[4 * ck] - d[4 * rk]) / (2.0 * d[3 * rk + ck]);
        let t = if tau >= 0.0 { 1.0 / (tau + (1.0 + tau * tau).sqrt()) } else { -1.0 / (-tau + (1.0 + tau * tau).sqrt()) };
        let h = t / (1.0 + (1.0 + t * t).sqrt());
        let mut r = [0.0; 4];
        r[0] = 1.0 / (1.0 + h * h).sqrt();
        r[rotk + 1] = (if rotk == 1 { h } else { -h }) * r[0];
        *quat = uu_mulquat(quat, &r);
        uu_normvec(quat);
    }
    let eps = scale * reltol.max(EPS);
    for j in 0..3 {
        let j1 = j % 2;
        if eigval[j1] + eps < eigval[j1 + 1] {
            eigval.swap(j1, j1 + 1);
            let mut r = [0.0; 4];
            r[0] = 0.707106781186548;
            r[(j1 + 2) % 3 + 1] = r[0];
            *quat = uu_mulquat(quat, &r);
            uu_normvec(quat);
        }
    }
}

/// 메시 처리 (mjCMesh::Process, inertia="legacy")
pub fn process(spec: MeshSpec) -> Result<MeshData, String> {
    let nv = spec.vert.len() / 3;
    if nv < 4 {
        return Err(format!("메시 {}: 꼭짓점이 4개보다 적음", spec.name));
    }
    let mut dvert: Vec<f64> = spec.vert.iter().map(|&x| x as f64).collect();
    let mut m = MeshData { name: spec.name.clone(), face: spec.face.clone(), scale: spec.scale, ..Default::default() };
    m.aamm = [1e10, 1e10, 1e10, -1e10, -1e10, -1e10];

    if spec.needhull || m.face.is_empty() {
        m.graph = make_graph(&dvert, nv, spec.maxhullvert)?;
        if m.face.is_empty() {
            let nvh = m.graph[0] as usize;
            let nfh = m.graph[1] as usize;
            m.face = m.graph[2 + 3 * nvh + 3 * nfh..2 + 3 * nvh + 6 * nfh].to_vec();
        }
    }
    if !m.graph.is_empty() {
        make_polygons(&mut m, &dvert, nv);
    } else {
        m.polygon_map = vec![Vec::new(); nv];
    }
    let s = spec.scale;
    if s[0] * s[1] * s[2] <= 0.0 {
        return Err("음의 scale 은 지원하지 않음".into());
    }
    if s != [1.0, 1.0, 1.0] {
        for i in 0..nv {
            dvert[3 * i] *= s[0];
            dvert[3 * i + 1] *= s[1];
            dvert[3 * i + 2] *= s[2];
        }
    }
    let nface = m.face.len() / 3;
    let fv = |f: &[i32], i: usize, k: usize| 3 * f[3 * i + k] as usize;
    // 면 중심
    let mut facecen = [0.0; 3];
    let mut area_tot = 0.0;
    for i in 0..nface {
        let mut c = [0.0; 3];
        let a = triangle(None, Some(&mut c), &dvert[fv(&m.face, i, 0)..], &dvert[fv(&m.face, i, 1)..], &dvert[fv(&m.face, i, 2)..]);
        facecen[0] += a * c[0];
        facecen[1] += a * c[1];
        facecen[2] += a * c[2];
        area_tot += a;
    }
    if area_tot < MINVAL {
        return Err(format!("메시 {}: 표면적이 너무 작음", m.name));
    }
    facecen[0] /= area_tot;
    facecen[1] /= area_tot;
    facecen[2] /= area_tot;
    // 부피 · 질량 중심 (legacy: 부피는 항상 양수)
    let mut com = [0.0; 3];
    let mut vol = 0.0;
    for i in 0..nface {
        let mut n = [0.0; 3];
        let mut c = [0.0; 3];
        let a = triangle(Some(&mut n), Some(&mut c), &dvert[fv(&m.face, i, 0)..], &dvert[fv(&m.face, i, 1)..], &dvert[fv(&m.face, i, 2)..]);
        let v = [c[0] - facecen[0], c[1] - facecen[1], c[2] - facecen[2]];
        let volume = ((v[0] * n[0] + v[1] * n[1] + v[2] * n[2]) * a / 3.0).abs();
        vol += volume;
        com[0] += volume * (c[0] * 3.0 / 4.0 + facecen[0] / 4.0);
        com[1] += volume * (c[1] * 3.0 / 4.0 + facecen[1] / 4.0);
        com[2] += volume * (c[2] * 3.0 / 4.0 + facecen[2] / 4.0);
    }
    if vol >= MINVAL {
        com[0] /= vol;
        com[1] /= vol;
        com[2] /= vol;
    } else {
        return Err(format!("메시 {}: 부피가 너무 작음", m.name));
    }
    // 관성
    let cent: Vec<f64> = (0..nv).flat_map(|i| [dvert[3 * i] - com[0], dvert[3 * i + 1] - com[1], dvert[3 * i + 2] - com[2]]).collect();
    const K: [[usize; 2]; 6] = [[0, 0], [1, 1], [2, 2], [0, 1], [0, 2], [1, 2]];
    let mut p = [0.0; 6];
    let mut vol2 = 0.0;
    for i in 0..nface {
        let d = &cent[fv(&m.face, i, 0)..];
        let e = &cent[fv(&m.face, i, 1)..];
        let f = &cent[fv(&m.face, i, 2)..];
        let mut n = [0.0; 3];
        let mut c = [0.0; 3];
        let a = triangle(Some(&mut n), Some(&mut c), d, e, f);
        let volume = ((c[0] * n[0] + c[1] * n[1] + c[2] * n[2]) * a / 3.0).abs();
        vol2 += volume;
        for j in 0..6 {
            let (k0, k1) = (K[j][0], K[j][1]);
            p[j] += volume / 20.0
                * (2.0 * (d[k0] * d[k1] + e[k0] * e[k1] + f[k0] * f[k1])
                    + d[k0] * e[k1]
                    + d[k1] * e[k0]
                    + d[k0] * f[k1]
                    + d[k1] * f[k0]
                    + e[k0] * f[k1]
                    + e[k1] * f[k0]);
        }
    }
    m.volume = vol2;
    let inert = [p[1] + p[2], p[0] + p[2], p[0] + p[1], -p[3], -p[4], -p[5]];
    let full = [inert[0], inert[3], inert[4], inert[3], inert[1], inert[5], inert[4], inert[5], inert[2]];
    let mut eig = [0.0; 3];
    let mut q = [0.0; 4];
    uu_eig3(&mut eig, &mut q, &full, 1e-7);
    if eig[2] <= 0.0 {
        return Err(format!("메시 {}: 관성 고윳값이 양수가 아님", m.name));
    }
    m.boxsz = [
        0.5 * (6.0 * (eig[1] + eig[2] - eig[0]) / vol2).sqrt(),
        0.5 * (6.0 * (eig[0] + eig[2] - eig[1]) / vol2).sqrt(),
        0.5 * (6.0 * (eig[0] + eig[1] - eig[2]) / vol2).sqrt(),
    ];
    // 질량 중심으로 옮기고 주축으로 돌린다
    for i in 0..nv {
        dvert[3 * i] -= com[0];
        dvert[3 * i + 1] -= com[1];
        dvert[3 * i + 2] -= com[2];
    }
    let mat = uu_quat2mat(&[q[0], -q[1], -q[2], -q[3]]);
    for i in 0..nv {
        let r = uu_mulvecmat(&dvert[3 * i..3 * i + 3], &mat);
        dvert[3 * i..3 * i + 3].copy_from_slice(&r);
        for k in 0..3 {
            m.aamm[k] = m.aamm[k].min(r[k]);
            m.aamm[k + 3] = m.aamm[k + 3].max(r[k]);
        }
    }
    m.pos = com;
    m.quat = q;
    // 다각형 법선 (Newell)
    m.polygon_normals = Vec::with_capacity(3 * m.polygons.len());
    for poly in &m.polygons {
        let mut n = [0.0; 3];
        let k = poly.len();
        for j in 0..k {
            let v0 = &dvert[3 * poly[j] as usize..];
            let v1 = &dvert[3 * poly[(j + 1) % k] as usize..];
            n[0] += (v0[1] - v1[1]) * (v0[2] + v1[2]);
            n[1] += (v0[2] - v1[2]) * (v0[0] + v1[0]);
            n[2] += (v0[0] - v1[0]) * (v0[1] + v1[1]);
        }
        let nrm = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if nrm < f64::EPSILON {
            m.polygon_normals.extend([1.0, 0.0, 0.0]);
        } else {
            m.polygon_normals.extend([n[0] / nrm, n[1] / nrm, n[2] / nrm]);
        }
    }
    m.vert = dvert.iter().map(|&x| x as f32).collect();
    Ok(m)
}

// ------------------------------------------------------------------ 볼록 껍질 (quickhull)

struct HFace {
    v: [usize; 3],
    n: [f64; 3],
    off: f64,
    outside: Vec<usize>,
    alive: bool,
}

fn plane(p: &[f64], a: usize, b: usize, c: usize) -> ([f64; 3], f64) {
    let pa = &p[3 * a..3 * a + 3];
    let pb = &p[3 * b..3 * b + 3];
    let pc = &p[3 * c..3 * c + 3];
    let u = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
    let w = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
    let mut n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
    let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if l > 0.0 {
        n = [n[0] / l, n[1] / l, n[2] / l];
    }
    let off = n[0] * pa[0] + n[1] * pa[1] + n[2] * pa[2];
    (n, off)
}

/// 볼록 껍질 그래프를 만든다. maxhullvert > -1 이면 초기 사면체 뒤에 (maxhullvert-4)개까지만 더한다(qhull Q9 TA).
pub fn make_graph(p: &[f64], np: usize, maxhullvert: i32) -> Result<Vec<i32>, String> {
    let dist = |a: usize, x: &[f64; 3], off: f64| x[0] * p[3 * a] + x[1] * p[3 * a + 1] + x[2] * p[3 * a + 2] - off;
    let mut scale: f64 = 0.0;
    for x in &p[..3 * np] {
        scale = scale.max(x.abs());
    }
    let eps = scale * 1e-12;
    // 초기 사면체: x 극점 두 개, 그 직선에서 가장 먼 점, 그 평면에서 가장 먼 점
    let (mut i0, mut i1) = (0, 0);
    for i in 0..np {
        if p[3 * i] < p[3 * i0] {
            i0 = i;
        }
        if p[3 * i] > p[3 * i1] {
            i1 = i;
        }
    }
    if i0 == i1 {
        // 모든 x 가 같으면 다른 축으로
        for i in 0..np {
            if p[3 * i + 1] < p[3 * i0 + 1] {
                i0 = i;
            }
            if p[3 * i + 1] > p[3 * i1 + 1] {
                i1 = i;
            }
        }
    }
    let a = &p[3 * i0..3 * i0 + 3];
    let d = [p[3 * i1] - a[0], p[3 * i1 + 1] - a[1], p[3 * i1 + 2] - a[2]];
    let mut i2 = usize::MAX;
    let mut best = 0.0;
    for i in 0..np {
        let w = [p[3 * i] - a[0], p[3 * i + 1] - a[1], p[3 * i + 2] - a[2]];
        let c = [d[1] * w[2] - d[2] * w[1], d[2] * w[0] - d[0] * w[2], d[0] * w[1] - d[1] * w[0]];
        let l = c[0] * c[0] + c[1] * c[1] + c[2] * c[2];
        if l > best {
            best = l;
            i2 = i;
        }
    }
    if i2 == usize::MAX {
        return Err("메시 꼭짓점이 한 직선 위에 있음".into());
    }
    let (n0, o0) = plane(p, i0, i1, i2);
    let mut i3 = usize::MAX;
    let mut best = eps;
    for i in 0..np {
        let dd = dist(i, &n0, o0).abs();
        if dd > best {
            best = dd;
            i3 = i;
        }
    }
    if i3 == usize::MAX {
        return Err("메시 꼭짓점이 한 평면 위에 있음".into());
    }
    let mut faces: Vec<HFace> = Vec::new();
    let mut is_vert = vec![false; np];
    for &v in &[i0, i1, i2, i3] {
        is_vert[v] = true;
    }
    let tet = if dist(i3, &n0, o0) > 0.0 {
        [[i0, i2, i1], [i0, i1, i3], [i1, i2, i3], [i2, i0, i3]]
    } else {
        [[i0, i1, i2], [i0, i3, i1], [i1, i3, i2], [i2, i3, i0]]
    };
    for t in tet {
        let (n, off) = plane(p, t[0], t[1], t[2]);
        faces.push(HFace { v: t, n, off, outside: Vec::new(), alive: true });
    }
    for i in 0..np {
        if is_vert[i] {
            continue;
        }
        let mut bf = usize::MAX;
        let mut bd = eps;
        for (fi, f) in faces.iter().enumerate() {
            let dd = dist(i, &f.n, f.off);
            if dd > bd {
                bd = dd;
                bf = fi;
            }
        }
        if bf != usize::MAX {
            faces[bf].outside.push(i);
        }
    }
    let mut added = 0i32;
    loop {
        if maxhullvert > -1 && added >= maxhullvert - 4 {
            break;
        }
        // 전역 최원점 (Q9)
        let mut eye = usize::MAX;
        let mut ed = 0.0;
        for f in faces.iter().filter(|f| f.alive) {
            for &i in &f.outside {
                let dd = dist(i, &f.n, f.off);
                if dd > ed {
                    ed = dd;
                    eye = i;
                }
            }
        }
        if eye == usize::MAX {
            break;
        }
        // 보이는 면
        let visible: Vec<usize> = (0..faces.len()).filter(|&fi| faces[fi].alive && dist(eye, &faces[fi].n, faces[fi].off) > eps).collect();
        let mut vis = vec![false; faces.len()];
        for &fi in &visible {
            vis[fi] = true;
        }
        // 지평선 모서리: 보이는 면의 모서리 중 반대 모서리가 보이지 않는 면에 있는 것
        let mut edge_count: std::collections::HashMap<(usize, usize), usize> = std::collections::HashMap::new();
        for &fi in &visible {
            let v = faces[fi].v;
            for k in 0..3 {
                edge_count.insert((v[k], v[(k + 1) % 3]), fi);
            }
        }
        let mut horizon = Vec::new();
        for &fi in &visible {
            let v = faces[fi].v;
            for k in 0..3 {
                let (a, b) = (v[k], v[(k + 1) % 3]);
                if !edge_count.contains_key(&(b, a)) {
                    horizon.push((a, b));
                }
            }
        }
        let mut orphan = Vec::new();
        for &fi in &visible {
            faces[fi].alive = false;
            orphan.append(&mut faces[fi].outside);
        }
        is_vert[eye] = true;
        added += 1;
        let first_new = faces.len();
        for (a, b) in horizon {
            let (n, off) = plane(p, a, b, eye);
            faces.push(HFace { v: [a, b, eye], n, off, outside: Vec::new(), alive: true });
        }
        for i in orphan {
            if i == eye {
                continue;
            }
            let mut bf = usize::MAX;
            let mut bd = eps;
            for fi in first_new..faces.len() {
                let dd = dist(i, &faces[fi].n, faces[fi].off);
                if dd > bd {
                    bd = dd;
                    bf = fi;
                }
            }
            if bf != usize::MAX {
                faces[bf].outside.push(i);
            }
        }
        // 죽은 면 정리 (가끔)
        if faces.len() > 4096 && faces.iter().filter(|f| !f.alive).count() > faces.len() / 2 {
            faces.retain(|f| f.alive);
        }
    }
    let faces: Vec<[usize; 3]> = faces.iter().filter(|f| f.alive).map(|f| f.v).collect();
    // 그래프 조립: 꼭짓점은 점 번호 순서
    let mut hullid = vec![-1i32; np];
    let mut verts = Vec::new();
    for f in &faces {
        for &v in f {
            if hullid[v] < 0 {
                hullid[v] = 0;
            }
        }
    }
    for i in 0..np {
        if hullid[i] == 0 {
            hullid[i] = verts.len() as i32;
            verts.push(i);
        }
    }
    let nvh = verts.len();
    let nfh = faces.len();
    let mut nbr: Vec<Vec<i32>> = vec![Vec::new(); nvh];
    for f in &faces {
        for k in 0..3 {
            let a = hullid[f[k]] as usize;
            for j in 1..3 {
                let b = hullid[f[(k + j) % 3]];
                if !nbr[a].contains(&b) {
                    nbr[a].push(b);
                }
            }
        }
    }
    let mut g = vec![0i32; 2 + 3 * nvh + 6 * nfh];
    g[0] = nvh as i32;
    g[1] = nfh as i32;
    let mut adr = 0usize;
    for (i, &pid) in verts.iter().enumerate() {
        g[2 + i] = adr as i32;
        g[2 + nvh + i] = pid as i32;
        for &b in &nbr[i] {
            g[2 + 2 * nvh + adr] = b;
            adr += 1;
        }
        g[2 + 2 * nvh + adr] = -1;
        adr += 1;
    }
    if adr != nvh + 3 * nfh {
        return Err("볼록 껍질 그래프 크기가 맞지 않음(오일러 조건)".into());
    }
    let fo = 2 + 3 * nvh + 3 * nfh;
    for (i, f) in faces.iter().enumerate() {
        for k in 0..3 {
            g[fo + 3 * i + k] = f[k] as i32;
        }
    }
    Ok(g)
}

// ------------------------------------------------------------------ 다각형 면 (mjCMesh::MakePolygons)

fn polygon_key(v1: &[f64], v2: &[f64], v3: &[f64], tol: f64) -> Option<(f64, f64)> {
    let a = [v2[0] - v1[0], v2[1] - v1[1], v2[2] - v1[2]];
    let b = [v3[0] - v1[0], v3[1] - v1[1], v3[2] - v1[2]];
    let mut n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let norm = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if norm < MINVAL {
        return None;
    }
    n = [n[0] / norm + 0.0, n[1] / norm + 0.0, n[2] / norm + 0.0];
    if n[2].abs() > 1.0 - 1e-7 {
        let rphi = if n[2] < 0.0 { (crate::math::PI / tol).round() } else { 0.0 };
        return Some((0.0, rphi));
    }
    Some(((n[1].atan2(n[0]) / tol).round(), (n[2].acos() / tol).round()))
}

struct Poly {
    edges: Vec<(i32, i32)>,
    islands: Vec<i32>,
    nisland: i32,
    normal: [f64; 3],
}

impl Poly {
    fn combine(&mut self, i1: &mut i32, i2: &mut i32) {
        if *i2 < *i1 {
            std::mem::swap(i1, i2);
        }
        for k in 0..self.islands.len() {
            if self.islands[k] == *i2 {
                self.islands[k] = *i1;
            } else if self.islands[k] > *i2 {
                self.islands[k] -= 1;
            }
        }
    }
    fn insert(&mut self, v1: i32, v2: i32, v3: i32) {
        let (mut add1, mut add2, mut add3) = (true, true, true);
        let mut island = -1;
        if let Some(i) = self.edges.iter().position(|e| *e == (v2, v1)) {
            add1 = false;
            island = self.islands[i];
            self.edges.remove(i);
            self.islands.remove(i);
        }
        for (w, add) in [((v3, v2), &mut add2), ((v1, v3), &mut add3)] {
            if let Some(i) = self.edges.iter().position(|e| *e == w) {
                let mut i2 = self.islands[i];
                if island == -1 {
                    island = i2;
                } else if i2 != island {
                    self.nisland -= 1;
                    self.combine(&mut island, &mut i2);
                }
                *add = false;
                self.edges.remove(i);
                self.islands.remove(i);
            }
        }
        if island == -1 {
            island = self.nisland;
            self.nisland += 1;
        }
        if add1 {
            self.edges.push((v1, v2));
            self.islands.push(island);
        }
        if add2 {
            self.edges.push((v2, v3));
            self.islands.push(island);
        }
        if add3 {
            self.edges.push((v3, v1));
            self.islands.push(island);
        }
    }
    fn paths(&self) -> Vec<Vec<i32>> {
        let mut out = Vec::new();
        for i in 0..self.nisland {
            let mut path = Vec::new();
            for j in 0..self.edges.len() {
                if self.islands[j] == i {
                    path.push(self.edges[j].0);
                    path.push(self.edges[j].1);
                    break;
                }
            }
            if path.is_empty() {
                continue;
            }
            let mut next = *path.last().unwrap();
            for _ in 0..self.edges.len() {
                let mut finished = false;
                for k in 1..self.edges.len() {
                    if self.islands[k] == i && self.edges[k].0 == next {
                        next = self.edges[k].1;
                        if next == path[0] {
                            out.push(path.clone());
                            finished = true;
                            break;
                        }
                        path.push(next);
                        break;
                    }
                }
                if finished {
                    break;
                }
            }
        }
        out
    }
}

fn make_polygons(m: &mut MeshData, dvert: &[f64], nv: usize) {
    const TOL: f64 = 0.01;
    let nvh = m.graph[0] as usize;
    let nfh = m.graph[1] as usize;
    let fo = 2 + 3 * nvh + 3 * nfh;
    let mut keys: Vec<(i64, i64)> = Vec::new();
    let mut polys: Vec<Poly> = Vec::new();
    let mut index: std::collections::HashMap<(i64, i64), usize> = std::collections::HashMap::new();
    for i in 0..nfh {
        let (a, b, c) = (m.graph[fo + 3 * i], m.graph[fo + 3 * i + 1], m.graph[fo + 3 * i + 2]);
        let Some(key) = polygon_key(&dvert[3 * a as usize..], &dvert[3 * b as usize..], &dvert[3 * c as usize..], TOL) else {
            continue;
        };
        let k = (key.0 as i64, key.1 as i64);
        match index.get(&k) {
            Some(&pi) => polys[pi].insert(a, b, c),
            None => {
                let theta = TOL * key.0;
                let phi = TOL * key.1;
                index.insert(k, polys.len());
                keys.push(k);
                polys.push(Poly {
                    edges: vec![(a, b), (b, c), (c, a)],
                    islands: vec![0, 0, 0],
                    nisland: 1,
                    normal: [theta.cos() * phi.sin(), theta.sin() * phi.sin(), phi.cos()],
                });
            }
        }
    }
    m.polygons.clear();
    for p in &polys {
        for path in p.paths() {
            if path.len() < 3 {
                continue;
            }
            m.polygons.push(path);
            let _ = p.normal;
        }
    }
    m.polygon_map = vec![Vec::new(); nv];
    for (i, poly) in m.polygons.iter().enumerate() {
        for &v in poly {
            m.polygon_map[v as usize].push(i as i32);
        }
    }
}

/// 볼록 점 집합에서 바로 메시를 만든다(실행 중 물체 추가용). 면은 껍질에서 얻는다.
pub fn convex_from_points(name: &str, pts: &[f32]) -> Result<MeshData, String> {
    process(MeshSpec { name: name.into(), vert: pts.to_vec(), face: Vec::new(), scale: [1.0; 3], maxhullvert: -1, needhull: true })
}
