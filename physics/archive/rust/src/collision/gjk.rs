//! MuJoCo nativeccd (engine_collision_gjk.c): GJK 거리, EPA 침투 깊이, 다각형 자르기 다점 접촉.

use super::convex::{CcdObj, Support};
use crate::math::{normalize3, MAXVAL, MINVAL};
use crate::spec::*;

const MINVAL2: f64 = MINVAL * MINVAL;
const MAX_LIMIT: f64 = f64::MAX;
const MINDIST2: f64 = MINVAL2;
const MINEPATOL: f64 = MINVAL;
const MINEPATOL2: f64 = MINEPATOL * MINEPATOL;
const FACE_TOL: f64 = 0.996;
const EDGE_TOL: f64 = 0.0888;
const MAXCONPAIR: usize = 50;

pub const EPA_NOCONTACT: i32 = -1;

pub struct CcdConfig {
    pub max_iterations: i32,
    pub tolerance: f64,
    pub max_contacts: i32,
    pub dist_cutoff: f64,
    pub npolygonmax: i32,
    pub nmeshdegmax: i32,
    pub has_buffer: bool,
}

pub struct CcdStatus {
    pub separated: bool,
    pub dist: [f64; MAXCONPAIR],
    pub x1: [f64; 3 * MAXCONPAIR],
    pub x2: [f64; 3 * MAXCONPAIR],
    pub nx: usize,
    pub max_iterations: i32,
    pub tolerance: f64,
    pub max_contacts: i32,
    pub dist_cutoff: f64,
    pub gjk_iterations: i32,
    pub epa_iterations: i32,
    pub epa_status: i32,
}

impl Default for CcdStatus {
    fn default() -> Self {
        CcdStatus {
            separated: false,
            dist: [0.0; MAXCONPAIR],
            x1: [0.0; 3 * MAXCONPAIR],
            x2: [0.0; 3 * MAXCONPAIR],
            nx: 0,
            max_iterations: 0,
            tolerance: 0.0,
            max_contacts: 0,
            dist_cutoff: 0.0,
            gjk_iterations: 0,
            epa_iterations: 0,
            epa_status: EPA_NOCONTACT,
        }
    }
}

type V = [f64; 3];

#[inline]
fn add3(a: &[f64], b: &[f64]) -> V {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
fn sub3(a: &[f64], b: &[f64]) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn dot3(a: &[f64], b: &[f64]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
fn norm3(a: &[f64]) -> f64 {
    dot3(a, a).sqrt()
}
#[inline]
fn scl3(a: &[f64], s: f64) -> V {
    [s * a[0], s * a[1], s * a[2]]
}
#[inline]
fn add_scl3(a: &[f64], b: &[f64], s: f64) -> V {
    [a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2]]
}
#[inline]
fn cross3(a: &[f64], b: &[f64]) -> V {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline]
fn det3(v1: &[f64], v2: &[f64], v3: &[f64]) -> f64 {
    v1[0] * (v2[1] * v3[2] - v2[2] * v3[1]) + v1[1] * (v2[2] * v3[0] - v2[0] * v3[2]) + v1[2] * (v2[0] * v3[1] - v2[1] * v3[0])
}

#[derive(Clone, Copy, Default)]
struct Vertex {
    vert: V,
    vert1: V,
    vert2: V,
    index1: i32,
    index2: i32,
}

fn discrete_geom(o: &CcdObj) -> bool {
    if o.margin != 0.0 {
        return false;
    }
    if o.support == Support::Point || o.support == Support::Line {
        return true;
    }
    o.geom_type == GEOM_MESH || o.geom_type == GEOM_BOX
}

/// support(): Minkowski 차 지지점
fn support(o1: &mut CcdObj, o2: &mut CcdObj, dir: &V, dir_neg: &V) -> Vertex {
    let mut v1 = o1.support(dir);
    if o1.margin > 0.0 && o1.geom >= 0 {
        let mg = 0.5 * o1.margin;
        v1[0] += dir[0] * mg;
        v1[1] += dir[1] * mg;
        v1[2] += dir[2] * mg;
    }
    let mut v2 = o2.support(dir_neg);
    if o2.margin > 0.0 && o2.geom >= 0 {
        let mg = 0.5 * o2.margin;
        v2[0] += dir_neg[0] * mg;
        v2[1] += dir_neg[1] * mg;
        v2[2] += dir_neg[2] * mg;
    }
    Vertex { vert: sub3(&v1, &v2), vert1: v1, vert2: v2, index1: o1.vertindex, index2: o2.vertindex }
}

fn gjk_support(o1: &mut CcdObj, o2: &mut CcdObj, x: &V, xn: f64) -> Vertex {
    let dir_neg = scl3(x, 1.0 / xn);
    let dir = scl3(&dir_neg, -1.0);
    support(o1, o2, &dir, &dir_neg)
}

fn lincomb(c: &[f64], n: usize, v1: &[f64], v2: &[f64], v3: &[f64], v4: &[f64]) -> V {
    match n {
        1 => [c[0] * v1[0], c[0] * v1[1], c[0] * v1[2]],
        2 => [c[0] * v1[0] + c[1] * v2[0], c[0] * v1[1] + c[1] * v2[1], c[0] * v1[2] + c[1] * v2[2]],
        3 => [
            c[0] * v1[0] + c[1] * v2[0] + c[2] * v3[0],
            c[0] * v1[1] + c[1] * v2[1] + c[2] * v3[1],
            c[0] * v1[2] + c[1] * v2[2] + c[2] * v3[2],
        ],
        4 => [
            c[0] * v1[0] + c[1] * v2[0] + c[2] * v3[0] + c[3] * v4[0],
            c[0] * v1[1] + c[1] * v2[1] + c[2] * v3[1] + c[3] * v4[1],
            c[0] * v1[2] + c[1] * v2[2] + c[2] * v3[2] + c[3] * v4[2],
        ],
        _ => [0.0; 3],
    }
}

const Z3: [f64; 3] = [0.0; 3];

/// 0 이면 성공, 1 이면 실패
fn project_origin_plane(res: &mut V, v1: &[f64], v2: &[f64], v3: &[f64]) -> bool {
    let d21 = sub3(v2, v1);
    let d31 = sub3(v3, v1);
    let d32 = sub3(v3, v2);
    let n = cross3(&d32, &d21);
    let nv = dot3(&n, v2);
    let nn = dot3(&n, &n);
    if nn == 0.0 {
        return true;
    }
    if nv != 0.0 && nn > MINVAL {
        *res = scl3(&n, nv / nn);
        return false;
    }
    let n = cross3(&d21, &d31);
    let nv = dot3(&n, v1);
    let nn = dot3(&n, &n);
    if nn == 0.0 {
        return true;
    }
    if nv != 0.0 && nn > MINVAL {
        *res = scl3(&n, nv / nn);
        return false;
    }
    let n = cross3(&d31, &d32);
    let nv = dot3(&n, v3);
    let nn = dot3(&n, &n);
    if nn == 0.0 {
        return true;
    }
    *res = scl3(&n, nv / nn);
    false
}

fn project_origin_line(res: &mut V, v1: &[f64], v2: &[f64]) -> bool {
    let diff = sub3(v2, v1);
    let dd = dot3(&diff, &diff);
    if dd < MINVAL2 {
        return true;
    }
    let scl = -(dot3(v2, &diff) / dd);
    *res = [v2[0] + scl * diff[0], v2[1] + scl * diff[1], v2[2] + scl * diff[2]];
    false
}

fn same_sign2(a: f64, b: f64) -> i32 {
    if a > 0.0 && b > 0.0 {
        1
    } else if a < 0.0 && b < 0.0 {
        -1
    } else {
        0
    }
}

fn subdistance(lambda: &mut [f64; 4], n: usize, s: &[f64; 12]) {
    *lambda = [0.0; 4];
    match n {
        4 => s3d(lambda, &s[0..3], &s[3..6], &s[6..9], &s[9..12]),
        3 => {
            let mut l = [0.0; 3];
            s2d(&mut l, &s[0..3], &s[3..6], &s[6..9]);
            lambda[..3].copy_from_slice(&l);
        }
        2 => {
            let mut l = [0.0; 2];
            s1d(&mut l, &s[0..3], &s[3..6]);
            lambda[..2].copy_from_slice(&l);
        }
        _ => lambda[0] = 1.0,
    }
}

fn s3d(lambda: &mut [f64; 4], s1: &[f64], s2: &[f64], s3: &[f64], s4: &[f64]) {
    let c41 = -det3(s2, s3, s4);
    let c42 = det3(s1, s3, s4);
    let c43 = -det3(s1, s2, s4);
    let c44 = det3(s1, s2, s3);
    let m_det = c41 + c42 + c43 + c44;
    let comp1 = same_sign2(m_det, c41);
    let comp2 = same_sign2(m_det, c42);
    let comp3 = same_sign2(m_det, c43);
    let comp4 = same_sign2(m_det, c44);
    if comp1 != 0 && comp2 != 0 && comp3 != 0 && comp4 != 0 {
        *lambda = [c41 / m_det, c42 / m_det, c43 / m_det, c44 / m_det];
        return;
    }
    let mut dmin = MAX_LIMIT;
    if comp1 == 0 {
        let mut l = [0.0; 3];
        s2d(&mut l, s2, s3, s4);
        let x = lincomb(&l, 3, s2, s3, s4, &Z3);
        let d = dot3(&x, &x);
        *lambda = [0.0, l[0], l[1], l[2]];
        dmin = d;
    }
    if comp2 == 0 {
        let mut l = [0.0; 3];
        s2d(&mut l, s1, s3, s4);
        let x = lincomb(&l, 3, s1, s3, s4, &Z3);
        let d = dot3(&x, &x);
        if d < dmin {
            *lambda = [l[0], 0.0, l[1], l[2]];
            dmin = d;
        }
    }
    if comp3 == 0 {
        let mut l = [0.0; 3];
        s2d(&mut l, s1, s2, s4);
        let x = lincomb(&l, 3, s1, s2, s4, &Z3);
        let d = dot3(&x, &x);
        if d < dmin {
            *lambda = [l[0], l[1], 0.0, l[2]];
            dmin = d;
        }
    }
    if comp4 == 0 {
        let mut l = [0.0; 3];
        s2d(&mut l, s1, s2, s3);
        let x = lincomb(&l, 3, s1, s2, s3, &Z3);
        let d = dot3(&x, &x);
        if d < dmin {
            *lambda = [l[0], l[1], l[2], 0.0];
        }
    }
}

fn s2d(lambda: &mut [f64; 3], s1: &[f64], s2: &[f64], s3: &[f64]) {
    let (mut comp1, mut comp2, mut comp3) = (0, 0, 0);
    let mut p_o = [0.0; 3];
    if !project_origin_plane(&mut p_o, s1, s2, s3) {
        let d21 = sub3(s2, s1);
        let d31 = sub3(s3, s1);
        let m14 = d21[1] * d31[2] - d21[2] * d31[1];
        let m24 = d21[0] * d31[2] - d21[2] * d31[0];
        let m34 = d21[0] * d31[1] - d21[1] * d31[0];
        let (mu1, mu2, mu3) = (m14.abs(), m24.abs(), m34.abs());
        let (mmax, x, y) = if mu1 >= mu2 && mu1 >= mu3 {
            (m14, 1, 2)
        } else if mu2 >= mu3 {
            (m24, 0, 2)
        } else {
            (m34, 0, 1)
        };
        let d1 = [s1[x] - p_o[x], s1[y] - p_o[y]];
        let d2 = [s2[x] - p_o[x], s2[y] - p_o[y]];
        let d3 = [s3[x] - p_o[x], s3[y] - p_o[y]];
        let c31 = d2[0] * d3[1] - d3[0] * d2[1];
        let c32 = d3[0] * d1[1] - d1[0] * d3[1];
        let c33 = d1[0] * d2[1] - d2[0] * d1[1];
        comp1 = same_sign2(mmax, c31);
        comp2 = same_sign2(mmax, c32);
        comp3 = same_sign2(mmax, c33);
        if comp1 != 0 && comp2 != 0 && comp3 != 0 {
            let m_det = c31 + c32 + c33;
            *lambda = [c31 / m_det, c32 / m_det, c33 / m_det];
            return;
        }
    }
    let mut dmin = MAX_LIMIT;
    if comp1 == 0 {
        let mut l = [0.0; 2];
        s1d(&mut l, s2, s3);
        let x = lincomb(&l, 2, s2, s3, &Z3, &Z3);
        let d = dot3(&x, &x);
        *lambda = [0.0, l[0], l[1]];
        dmin = d;
    }
    if comp2 == 0 {
        let mut l = [0.0; 2];
        s1d(&mut l, s1, s3);
        let x = lincomb(&l, 2, s1, s3, &Z3, &Z3);
        let d = dot3(&x, &x);
        if d < dmin {
            *lambda = [l[0], 0.0, l[1]];
            dmin = d;
        }
    }
    if comp3 == 0 {
        let mut l = [0.0; 2];
        s1d(&mut l, s1, s2);
        let x = lincomb(&l, 2, s1, s2, &Z3, &Z3);
        let d = dot3(&x, &x);
        if d < dmin {
            *lambda = [l[0], l[1], 0.0];
        }
    }
}

fn s1d(lambda: &mut [f64; 2], s1: &[f64], s2: &[f64]) {
    let mut p_o = [0.0; 3];
    if project_origin_line(&mut p_o, s1, s2) {
        *lambda = [0.0, 1.0];
        return;
    }
    let mut mu = s1[0] - s2[0];
    let mut mu_max = mu;
    let mut index = 0;
    mu = s1[1] - s2[1];
    if mu.abs() >= mu_max.abs() {
        mu_max = mu;
        index = 1;
    }
    mu = s1[2] - s2[2];
    if mu.abs() >= mu_max.abs() {
        mu_max = mu;
        index = 2;
    }
    let c1 = p_o[index] - s2[index];
    let c2 = s1[index] - p_o[index];
    let comp1 = same_sign2(mu_max, c1);
    let comp2 = same_sign2(mu_max, c2);
    if comp1 != 0 && comp2 != 0 {
        *lambda = [c1 / mu_max, c2 / mu_max];
    } else if comp1 != 0 {
        *lambda = [1.0, 0.0];
    } else {
        *lambda = [0.0, 1.0];
    }
}

/// GJK
fn gjk(st: &mut CcdStatus, o1: &mut CcdObj, o2: &mut CcdObj) {
    let get_dist = st.dist_cutoff > 0.0;
    let mut simplex = [0.0; 12];
    let mut n = 0usize;
    let mut k = 0;
    let kmax = st.max_iterations;
    let mut x_k = [0.0; 3];
    let mut lambda = [0.0; 4];
    let tol2 = st.tolerance * st.tolerance;
    st.separated = false;
    o1.nsupp = 0;
    o2.nsupp = 0;
    let discrete = discrete_geom(o1) && discrete_geom(o2);
    let epsilon = if discrete { 0.0 } else { 0.5 * tol2 };
    let min_norm = if discrete || get_dist { MINVAL } else { st.tolerance };
    x_k = sub3(&st.x1[0..3], &st.x2[0..3]);
    let mut x_norm = norm3(&x_k);
    if x_norm < MINVAL {
        x_k = [1.0, 0.0, 0.0];
        x_norm = 1.0;
    }
    while k < kmax {
        let v = gjk_support(o1, o2, &x_k, x_norm);
        simplex[3 * n..3 * n + 3].copy_from_slice(&v.vert);
        o1.suppvert[3 * n..3 * n + 3].copy_from_slice(&v.vert1);
        o2.suppvert[3 * n..3 * n + 3].copy_from_slice(&v.vert2);
        o1.suppind[n] = v.index1;
        o2.suppind[n] = v.index2;
        let s_k = v.vert;
        let lower = dot3(&x_k, &s_k);
        if !get_dist {
            if lower > 0.0 {
                st.separated = true;
                st.gjk_iterations = k;
                st.nx = 0;
                st.dist[0] = MAX_LIMIT;
                return;
            }
        } else if lower > 0.0 {
            st.separated = true;
            if st.dist_cutoff < MAX_LIMIT && lower >= st.dist_cutoff * x_norm {
                st.gjk_iterations = k;
                st.nx = 0;
                st.dist[0] = MAX_LIMIT;
                return;
            }
        }
        if k > 0 {
            let diff = sub3(&x_k, &s_k);
            if dot3(&x_k, &diff) < epsilon {
                break;
            }
        }
        subdistance(&mut lambda, n + 1, &simplex);
        n = 0;
        for i in 0..4 {
            if lambda[i] == 0.0 {
                continue;
            }
            if n != i {
                simplex.copy_within(3 * i..3 * i + 3, 3 * n);
                o1.suppvert.copy_within(3 * i..3 * i + 3, 3 * n);
                o2.suppvert.copy_within(3 * i..3 * i + 3, 3 * n);
                o1.suppind[n] = o1.suppind[i];
                o2.suppind[n] = o2.suppind[i];
            }
            lambda[n] = lambda[i];
            n += 1;
        }
        if n < 1 {
            st.gjk_iterations = k;
            st.nx = 0;
            st.dist[0] = MAX_LIMIT;
            st.separated = true;
            return;
        }
        if n == 4 {
            if !st.separated {
                x_norm = 0.0;
            }
            break;
        }
        let mut x_next = [0.0; 3];
        let mut fallback = true;
        if n == 3 {
            fallback = project_origin_plane(&mut x_next, &simplex[0..3], &simplex[3..6], &simplex[6..9]);
        } else if n == 2 {
            fallback = project_origin_line(&mut x_next, &simplex[0..3], &simplex[3..6]);
        }
        if fallback {
            x_next = lincomb(&lambda, n, &simplex[0..3], &simplex[3..6], &simplex[6..9], &simplex[9..12]);
        }
        let xnn = norm3(&x_next);
        let tol = if n > 1 { min_norm } else { MINVAL };
        if xnn < tol || (k > 0 && (xnn - x_norm).abs() < MINVAL) {
            x_k = x_next;
            x_norm = xnn;
            break;
        }
        x_k = x_next;
        x_norm = xnn;
        k += 1;
    }
    if n > 0 {
        let s1 = o1.suppvert;
        let s2 = o2.suppvert;
        let a = lincomb(&lambda, n, &s1[0..3], &s1[3..6], &s1[6..9], &s1[9..12]);
        let b = lincomb(&lambda, n, &s2[0..3], &s2[3..6], &s2[6..9], &s2[9..12]);
        st.x1[0..3].copy_from_slice(&a);
        st.x2[0..3].copy_from_slice(&b);
    }
    if !st.separated && n < 4 && x_norm >= MINVAL {
        let t = gjk_support(o1, o2, &x_k, x_norm);
        if dot3(&x_k, &t.vert) > 0.0 {
            st.separated = true;
        }
    }
    st.nx = 1;
    st.gjk_iterations = k;
    o1.nsupp = n as i32;
    o2.nsupp = n as i32;
    st.dist[0] = x_norm;
}

// ------------------------------------------------------------------ EPA

#[derive(Clone, Copy, Default)]
struct Face {
    verts: [usize; 3],
    adj: [usize; 3],
    v: V,
    dist2: f64,
    index: i32,
}

struct Polytope {
    verts: Vec<Vertex>,
    faces: Vec<Face>,
    maxfaces: usize,
    center: V,
    map: Vec<usize>,
    hz_idx: Vec<usize>,
    hz_edge: Vec<usize>,
    hz_n: usize,
    hz_max: usize,
    hz_w: V,
}

impl Polytope {
    fn insert_vertex(&mut self, o1: &CcdObj, o2: &CcdObj, i: usize) -> usize {
        let v1 = [o1.suppvert[3 * i], o1.suppvert[3 * i + 1], o1.suppvert[3 * i + 2]];
        let v2 = [o2.suppvert[3 * i], o2.suppvert[3 * i + 1], o2.suppvert[3 * i + 2]];
        self.verts.push(Vertex { vert: sub3(&v1, &v2), vert1: v1, vert2: v2, index1: o1.suppind[i], index2: o2.suppind[i] });
        self.verts.len() - 1
    }
    fn reset(&mut self) {
        self.faces.clear();
        self.verts.clear();
        self.map.clear();
    }
    fn attach_face(&mut self, v1: usize, v2: usize, v3: usize, a1: usize, a2: usize, a3: usize) -> f64 {
        let mut f = Face { verts: [v1, v2, v3], adj: [a1, a2, a3], v: [0.0; 3], dist2: 0.0, index: -1 };
        let fail = project_origin_plane(&mut f.v, &self.verts[v3].vert, &self.verts[v2].vert, &self.verts[v1].vert);
        if fail {
            self.faces.push(f);
            return 0.0;
        }
        let outward = sub3(&self.verts[v1].vert, &self.center);
        if dot3(&f.v, &outward) < 0.0 {
            f.v = scl3(&f.v, -1.0);
        }
        f.dist2 = dot3(&f.v, &f.v);
        f.index = -1;
        let d = f.dist2;
        self.faces.push(f);
        d
    }
    fn delete_face(&mut self, fi: usize) {
        let idx = self.faces[fi].index;
        if idx >= 0 {
            let last = self.map.pop().unwrap();
            if (idx as usize) < self.map.len() {
                self.map[idx as usize] = last;
                self.faces[last].index = idx;
            }
        }
        self.faces[fi].index = -2;
    }
    fn add_edge(&mut self, index: usize, edge: usize) -> bool {
        let i = self.hz_n;
        self.hz_n += 1;
        if i < self.hz_max {
            self.hz_edge.push(edge);
            self.hz_idx.push(index);
            return true;
        }
        false
    }
    fn get_edge(&self, fi: usize, vertex: usize) -> usize {
        let v = self.faces[fi].verts;
        if v[0] == vertex {
            0
        } else if v[1] == vertex {
            1
        } else {
            2
        }
    }
    fn horizon_rec(&mut self, fi: usize, e: usize) -> i32 {
        let f = self.faces[fi];
        let tol = MINEPATOL * f.dist2.sqrt();
        let vis_tol = if tol > MINVAL { tol } else { MINVAL };
        if dot3(&f.v, &self.hz_w) - f.dist2 > vis_tol {
            let verts = f.verts;
            self.delete_face(fi);
            let mut ret = 1;
            for k in 1..3 {
                let i = (e + k) % 3;
                let adj = self.faces[fi].adj[i];
                if self.faces[adj].index > -2 {
                    let ae = self.get_edge(adj, verts[(i + 1) % 3]);
                    let r = self.horizon_rec(adj, ae);
                    if r < 0 || (r == 0 && !self.add_edge(adj, ae)) {
                        ret = -1;
                    }
                }
            }
            return ret;
        }
        0
    }
    fn horizon(&mut self, fi: usize) -> i32 {
        self.delete_face(fi);
        let verts = self.faces[fi].verts;
        let mut ret = 0;
        for i in 0..3 {
            let adj = self.faces[fi].adj[i];
            if self.faces[adj].index > -2 {
                let ae = self.get_edge(adj, verts[(i + 1) % 3]);
                let r = self.horizon_rec(adj, ae);
                if r < 0 || (r == 0 && !self.add_edge(adj, ae)) {
                    ret = -1;
                }
            }
        }
        ret
    }
    fn populate_map(&mut self) {
        self.map.clear();
        for i in 0..self.faces.len() {
            self.map.push(i);
            self.faces[i].index = i as i32;
        }
    }
}

fn epa_support(pt: &mut Polytope, o1: &mut CcdObj, o2: &mut CcdObj, d: &V, dnorm: f64) -> usize {
    let mut dir = [1.0, 0.0, 0.0];
    let mut dir_neg = [-1.0, 0.0, 0.0];
    if dnorm > MINVAL {
        dir = [d[0] / dnorm, d[1] / dnorm, d[2] / dnorm];
        dir_neg = scl3(&dir, -1.0);
    }
    let v = support(o1, o2, &dir, &dir_neg);
    pt.verts.push(v);
    pt.verts.len() - 1
}

fn replace_simplex2(pt: &mut Polytope, o1: &mut CcdObj, o2: &mut CcdObj, v1: usize, v2: usize) {
    o1.nsupp = 2;
    o2.nsupp = 2;
    for (j, &vi) in [v1, v2].iter().enumerate() {
        let v = pt.verts[vi];
        o1.suppvert[3 * j..3 * j + 3].copy_from_slice(&v.vert1);
        o2.suppvert[3 * j..3 * j + 3].copy_from_slice(&v.vert2);
        o1.suppind[j] = v.index1;
        o2.suppind[j] = v.index2;
    }
    pt.reset();
}

fn origin_on_edge(v1: &V, v2: &V) -> bool {
    let mut p = [0.0; 3];
    if dot3(v1, v2) < 0.0 && !project_origin_line(&mut p, v1, v2) {
        return dot3(&p, &p) < MINEPATOL2;
    }
    false
}

fn replace_simplex3(pt: &mut Polytope, o1: &mut CcdObj, o2: &mut CcdObj, v1: usize, v2: usize, v3: usize) {
    o1.nsupp = 3;
    o2.nsupp = 3;
    for (j, &vi) in [v1, v2, v3].iter().enumerate() {
        let v = pt.verts[vi];
        o1.suppvert[3 * j..3 * j + 3].copy_from_slice(&v.vert1);
        o2.suppvert[3 * j..3 * j + 3].copy_from_slice(&v.vert2);
        o1.suppind[j] = v.index1;
        o2.suppind[j] = v.index2;
    }
    pt.reset();
}

fn replace_best_simplex3(pt: &mut Polytope, o1: &mut CcdObj, o2: &mut CcdObj, v1i: usize, v2i: usize, vai: usize, vbi: usize) {
    let v1 = pt.verts[v1i].vert;
    let v2 = pt.verts[v2i].vert;
    let va = pt.verts[vai].vert;
    let vb = pt.verts[vbi].vert;
    let n1 = cross3(&sub3(&va, &v1), &sub3(&vb, &v1));
    let nn1 = dot3(&n1, &n1);
    let n2 = cross3(&sub3(&vb, &v2), &sub3(&va, &v2));
    let nn2 = dot3(&n2, &n2);
    if nn1 < MINVAL && nn2 >= MINVAL {
        replace_simplex3(pt, o1, o2, v2i, vbi, vai);
        return;
    }
    if nn2 < MINVAL && nn1 >= MINVAL {
        replace_simplex3(pt, o1, o2, v1i, vai, vbi);
        return;
    }
    let mut l1 = [0.0; 3];
    s2d(&mut l1, &v1, &va, &vb);
    let p1 = lincomb(&l1, 3, &v1, &va, &vb, &Z3);
    let d1 = dot3(&p1, &p1);
    let mut l2 = [0.0; 3];
    s2d(&mut l2, &v2, &vb, &va);
    let p2 = lincomb(&l2, 3, &v2, &vb, &va, &Z3);
    let d2 = dot3(&p2, &p2);
    if d2 < d1 {
        replace_simplex3(pt, o1, o2, v2i, vbi, vai);
    } else {
        replace_simplex3(pt, o1, o2, v1i, vai, vbi);
    }
}

fn same_side(p0: &[f64], p1: &[f64], p2: &[f64], p3: &[f64]) -> bool {
    let n = cross3(&sub3(p1, p0), &sub3(p2, p0));
    let dot1 = dot3(&n, &sub3(p3, p0));
    let dot2 = dot3(&n, &scl3(p0, -1.0));
    (dot1 > 0.0 && dot2 > 0.0) || (dot1 < 0.0 && dot2 < 0.0)
}

fn test_tetra(p0: &[f64], p1: &[f64], p2: &[f64], p3: &[f64]) -> bool {
    same_side(p0, p1, p2, p3) && same_side(p1, p2, p3, p0) && same_side(p2, p3, p0, p1) && same_side(p3, p0, p1, p2)
}

fn rotmat(axis: &V) -> [f64; 9] {
    let n = norm3(axis);
    let (u1, u2, u3) = (axis[0] / n, axis[1] / n, axis[2] / n);
    let s = 0.86602540378;
    let c = -0.5;
    [
        c + u1 * u1 * (1.0 - c),
        u1 * u2 * (1.0 - c) - u3 * s,
        u1 * u3 * (1.0 - c) + u2 * s,
        u2 * u1 * (1.0 - c) + u3 * s,
        c + u2 * u2 * (1.0 - c),
        u2 * u3 * (1.0 - c) - u1 * s,
        u1 * u3 * (1.0 - c) - u2 * s,
        u2 * u3 * (1.0 - c) + u1 * s,
        c + u3 * u3 * (1.0 - c),
    ]
}

fn ray_triangle(det: &mut [f64; 3], v1: &V, v2: &V, v3: &V, v4: &V, v5: &V, tol: f64) -> i32 {
    let d12 = sub3(v2, v1);
    let d13 = sub3(v3, v1);
    let d14 = sub3(v4, v1);
    let d15 = sub3(v5, v1);
    det[0] = det3(&d13, &d14, &d12);
    det[1] = det3(&d14, &d15, &d12);
    det[2] = det3(&d15, &d13, &d12);
    if det[0] >= tol && det[1] >= tol && det[2] >= tol {
        return 1;
    }
    if det[0] <= -tol && det[1] <= -tol && det[2] <= -tol {
        return -1;
    }
    0
}

fn mul_mat_vec3(m: &[f64; 9], v: &V) -> V {
    let t = [m[0] * v[0] + m[1] * v[1] + m[2] * v[2], m[3] * v[0] + m[4] * v[1] + m[5] * v[2], m[6] * v[0] + m[7] * v[1] + m[8] * v[2]];
    t
}

fn polytope2(pt: &mut Polytope, st: &mut CcdStatus, o1: &mut CcdObj, o2: &mut CcdObj) -> i32 {
    let v1i = pt.insert_vertex(o1, o2, 0);
    let v2i = pt.insert_vertex(o1, o2, 1);
    let v1 = pt.verts[v1i].vert;
    let v2 = pt.verts[v2i].vert;
    let diff = sub3(&v2, &v1);
    let mut value = MAX_LIMIT;
    let mut index = 0;
    for i in 0..3 {
        if diff[i].abs() < value {
            value = diff[i].abs();
            index = i;
        }
    }
    let mut e = [0.0; 3];
    e[index] = 1.0;
    let d1 = cross3(&e, &diff);
    let r = rotmat(&diff);
    let d2 = mul_mat_vec3(&r, &d1);
    let d3 = mul_mat_vec3(&r, &d2);
    let v3i = epa_support(pt, o1, o2, &d1, norm3(&d1));
    let v4i = epa_support(pt, o1, o2, &d2, norm3(&d2));
    let v5i = epa_support(pt, o1, o2, &d3, norm3(&d3));
    let mut det = [0.0; 3];
    let diff2 = dot3(&diff, &diff);
    let tol = MINVAL * diff2 * diff2.sqrt();
    {
        let (v3, v4, v5) = (pt.verts[v3i].vert, pt.verts[v4i].vert, pt.verts[v5i].vert);
        if ray_triangle(&mut det, &v1, &v2, &v3, &v4, &v5, tol) == 0 {
            let (mut vai, mut vbi, mut vci) = (v5i, v3i, v4i);
            if det[0] <= det[1] && det[0] <= det[2] {
                vai = v3i;
                vbi = v4i;
                vci = v5i;
            } else if det[1] <= det[0] && det[1] <= det[2] {
                vai = v4i;
                vbi = v5i;
                vci = v3i;
            }
            let va = pt.verts[vai].vert;
            let vb = pt.verts[vbi].vert;
            let vc = pt.verts[vci].vert;
            let edge = sub3(&vb, &va);
            let d1c = sub3(&vc, &v1);
            let mut d4 = cross3(&edge, &diff);
            let sign = if dot3(&d1c, &diff) >= 0.5 * diff2 { 1e-3 } else { -1e-3 };
            d4 = add_scl3(&d4, &diff, sign * norm3(&edge));
            let v6i = epa_support(pt, o1, o2, &d4, norm3(&d4));
            let v6 = pt.verts.pop().unwrap();
            let _ = v6i;
            let mut dd = [0.0; 3];
            if ray_triangle(&mut dd, &v1, &v2, &v6.vert, &vb, &vc, tol) != 0 {
                pt.verts[vai] = v6;
            } else if ray_triangle(&mut dd, &v1, &v2, &va, &v6.vert, &vc, tol) != 0 {
                pt.verts[vbi] = v6;
            } else if ray_triangle(&mut dd, &v1, &v2, &va, &vb, &v6.vert, tol) != 0 {
                pt.verts[vci] = v6;
            }
        }
    }
    let (v3, v4, v5) = (pt.verts[v3i].vert, pt.verts[v4i].vert, pt.verts[v5i].vert);
    for i in 0..3 {
        pt.center[i] = 0.2 * (v1[i] + v2[i] + v3[i] + v4[i] + v5[i]);
    }
    if pt.attach_face(v1i, v3i, v4i, 1, 3, 2) < MINDIST2 {
        replace_best_simplex3(pt, o1, o2, v1i, v2i, v3i, v4i);
        return polytope3(pt, st, o1, o2, false);
    }
    if pt.attach_face(v1i, v5i, v3i, 2, 4, 0) < MINDIST2 {
        replace_best_simplex3(pt, o1, o2, v1i, v2i, v5i, v3i);
        return polytope3(pt, st, o1, o2, false);
    }
    if pt.attach_face(v1i, v4i, v5i, 0, 5, 1) < MINDIST2 {
        replace_best_simplex3(pt, o1, o2, v1i, v2i, v4i, v5i);
        return polytope3(pt, st, o1, o2, false);
    }
    if pt.attach_face(v2i, v4i, v3i, 5, 0, 4) < MINDIST2 {
        replace_best_simplex3(pt, o1, o2, v1i, v2i, v3i, v4i);
        return polytope3(pt, st, o1, o2, false);
    }
    if pt.attach_face(v2i, v3i, v5i, 3, 1, 5) < MINDIST2 {
        replace_best_simplex3(pt, o1, o2, v1i, v2i, v5i, v3i);
        return polytope3(pt, st, o1, o2, false);
    }
    if pt.attach_face(v2i, v5i, v4i, 4, 2, 3) < MINDIST2 {
        replace_best_simplex3(pt, o1, o2, v1i, v2i, v4i, v5i);
        return polytope3(pt, st, o1, o2, false);
    }
    let mut dd = [0.0; 3];
    if ray_triangle(&mut dd, &v1, &v2, &v3, &v4, &v5, 0.0) == 0 {
        for i in 0..6 {
            if pt.faces[i].dist2 < MINEPATOL2 {
                let vai = if i % 3 == 0 { v3i } else if i % 3 == 1 { v5i } else { v4i };
                let vbi = if i % 3 == 0 { v4i } else if i % 3 == 1 { v3i } else { v5i };
                replace_best_simplex3(pt, o1, o2, v1i, v2i, vai, vbi);
                return polytope3(pt, st, o1, o2, false);
            }
        }
        return 2; // P2_NONCONVEX
    }
    pt.populate_map();
    0
}

fn tri_affine_coord(v1: &V, v2: &V, v3: &V, p: &V) -> [f64; 3] {
    let d21 = sub3(v2, v1);
    let d31 = sub3(v3, v1);
    let m14 = d21[1] * d31[2] - d21[2] * d31[1];
    let m24 = d21[0] * d31[2] - d21[2] * d31[0];
    let m34 = d21[0] * d31[1] - d21[1] * d31[0];
    let (mu1, mu2, mu3) = (m14.abs(), m24.abs(), m34.abs());
    let (x, y) = if mu1 >= mu2 && mu1 >= mu3 {
        (1, 2)
    } else if mu2 >= mu3 {
        (0, 2)
    } else {
        (0, 1)
    };
    let d1 = [v1[x] - p[x], v1[y] - p[y]];
    let d2 = [v2[x] - p[x], v2[y] - p[y]];
    let d3 = [v3[x] - p[x], v3[y] - p[y]];
    let c31 = d2[0] * d3[1] - d3[0] * d2[1];
    let c32 = d3[0] * d1[1] - d1[0] * d3[1];
    let c33 = d1[0] * d2[1] - d2[0] * d1[1];
    let m_det = c31 + c32 + c33;
    [c31 / m_det, c32 / m_det, c33 / m_det]
}

fn tri_point_intersect(v1: &V, v2: &V, v3: &V, p: &V) -> bool {
    let l = tri_affine_coord(v1, v2, v3, p);
    if l[0] < 0.0 || l[1] < 0.0 || l[2] < 0.0 {
        return false;
    }
    let pr = [
        v1[0] * l[0] + v2[0] * l[1] + v3[0] * l[2],
        v1[1] * l[0] + v2[1] * l[1] + v3[1] * l[2],
        v1[2] * l[0] + v2[2] * l[1] + v3[2] * l[2],
    ];
    norm3(&sub3(&pr, p)) < MINVAL
}

fn recover_hexa(idx: &mut [usize; 5], det: &[f64; 3]) -> bool {
    let [i1, i2, i3, i4, i5] = *idx;
    if det[0] > 0.0 && det[1] < -MINVAL && det[2] < -MINVAL {
        *idx = [i3, i5, i4, i1, i2];
        return true;
    }
    if det[1] > 0.0 && det[2] < -MINVAL && det[0] < -MINVAL {
        *idx = [i1, i5, i4, i2, i3];
        return true;
    }
    if det[2] > 0.0 && det[0] < -MINVAL && det[1] < -MINVAL {
        *idx = [i2, i5, i4, i3, i1];
        return true;
    }
    if det[0] <= det[1] && det[0] <= det[2] {
        idx[0] = i1;
        idx[1] = i2;
    } else if det[1] <= det[0] && det[1] <= det[2] {
        idx[0] = i2;
        idx[1] = i3;
    } else {
        idx[0] = i3;
        idx[1] = i1;
    }
    false
}

fn polytope3(pt: &mut Polytope, st: &mut CcdStatus, o1: &mut CcdObj, o2: &mut CcdObj, allow_p2: bool) -> i32 {
    let v1i = pt.insert_vertex(o1, o2, 0);
    let v2i = pt.insert_vertex(o1, o2, 1);
    let v3i = pt.insert_vertex(o1, o2, 2);
    let (mut v1, mut v2, mut v3) = (pt.verts[v1i].vert, pt.verts[v2i].vert, pt.verts[v3i].vert);
    let n = cross3(&sub3(&v2, &v1), &sub3(&v3, &v1));
    let n_norm = norm3(&n);
    if n_norm < MINVAL {
        return 4; // P3_BAD_NORMAL
    }
    let n_neg = scl3(&n, -1.0);
    let v5i = epa_support(pt, o1, o2, &n_neg, n_norm);
    let v4i = epa_support(pt, o1, o2, &n, n_norm);
    let mut v4 = pt.verts[v4i].vert;
    let mut v5 = pt.verts[v5i].vert;
    if tri_point_intersect(&v1, &v2, &v3, &v4) {
        return 5;
    }
    if tri_point_intersect(&v1, &v2, &v3, &v5) {
        return 6;
    }
    let d4 = sub3(&v4, &v1);
    let d5 = sub3(&v5, &v1);
    if dot3(&n, &d4) < MINEPATOL * n_norm || dot3(&n_neg, &d5) < MINEPATOL * n_norm {
        return 8; // P3_ORIGIN_ON_FACE
    }
    let mut det = [0.0; 3];
    let mut idx = [v1i, v2i, v3i, v4i, v5i];
    let mut is_hexa = true;
    if ray_triangle(&mut det, &v4, &v5, &v1, &v2, &v3, 0.0) == 0 {
        is_hexa = recover_hexa(&mut idx, &det);
        v1 = pt.verts[idx[0]].vert;
        v2 = pt.verts[idx[1]].vert;
        v3 = pt.verts[idx[2]].vert;
        v4 = pt.verts[idx[3]].vert;
        v5 = pt.verts[idx[4]].vert;
    }
    let (d0, d1, d2, d3, mut d4_, mut d5_) = (0.0, 0.0, 0.0, 0.0, MAX_LIMIT, MAX_LIMIT);
    let (d0, d1, d2, d3) = if is_hexa {
        for i in 0..3 {
            pt.center[i] = 0.2 * (v1[i] + v2[i] + v3[i] + v4[i] + v5[i]);
        }
        let a = pt.attach_face(idx[3], idx[0], idx[1], 1, 3, 2);
        let b = pt.attach_face(idx[3], idx[2], idx[0], 2, 4, 0);
        let c = pt.attach_face(idx[3], idx[1], idx[2], 0, 5, 1);
        let e = pt.attach_face(idx[4], idx[1], idx[0], 5, 0, 4);
        d4_ = pt.attach_face(idx[4], idx[0], idx[2], 3, 1, 5);
        d5_ = pt.attach_face(idx[4], idx[2], idx[1], 4, 2, 3);
        let _ = (d0, d1, d2, d3);
        (a, b, c, e)
    } else {
        let c = add3(&add3(&add3(&v1, &v2), &v4), &v5);
        pt.center = scl3(&c, 0.25);
        let a = pt.attach_face(idx[0], idx[1], idx[3], 1, 3, 2);
        let b = pt.attach_face(idx[0], idx[4], idx[1], 2, 3, 0);
        let c = pt.attach_face(idx[0], idx[3], idx[4], 0, 3, 1);
        let e = pt.attach_face(idx[4], idx[3], idx[1], 2, 0, 1);
        (a, b, c, e)
    };
    if d0 < MINDIST2 || d1 < MINDIST2 || d2 < MINDIST2 || d3 < MINDIST2 || d4_ < MINDIST2 || d5_ < MINDIST2 {
        if allow_p2 {
            let (a, b, c) = (pt.verts[v1i].vert, pt.verts[v2i].vert, pt.verts[v3i].vert);
            if origin_on_edge(&a, &b) {
                replace_simplex2(pt, o1, o2, v1i, v2i);
                return polytope2(pt, st, o1, o2);
            }
            if origin_on_edge(&b, &c) {
                replace_simplex2(pt, o1, o2, v2i, v3i);
                return polytope2(pt, st, o1, o2);
            }
            if origin_on_edge(&c, &a) {
                replace_simplex2(pt, o1, o2, v3i, v1i);
                return polytope2(pt, st, o1, o2);
            }
        }
        return 8;
    }
    let tol2 = st.tolerance * st.tolerance;
    if is_hexa {
        if (!same_side(&v4, &v1, &v2, &v3) && d0 >= tol2)
            || (!same_side(&v4, &v3, &v1, &v2) && d1 >= tol2)
            || (!same_side(&v4, &v2, &v3, &v1) && d2 >= tol2)
            || (!same_side(&v5, &v2, &v1, &v3) && d3 >= tol2)
            || (!same_side(&v5, &v1, &v3, &v2) && d4_ >= tol2)
            || (!same_side(&v5, &v3, &v2, &v1) && d5_ >= tol2)
        {
            return 7;
        }
    } else if (!same_side(&v1, &v2, &v4, &v5) && d0 >= tol2)
        || (!same_side(&v1, &v5, &v2, &v4) && d1 >= tol2)
        || (!same_side(&v1, &v4, &v5, &v2) && d2 >= tol2)
        || (!same_side(&v5, &v4, &v2, &v1) && d3 >= tol2)
    {
        return 7;
    }
    pt.populate_map();
    0
}

fn polytope4(pt: &mut Polytope, st: &mut CcdStatus, o1: &mut CcdObj, o2: &mut CcdObj) -> i32 {
    let v1 = pt.insert_vertex(o1, o2, 0);
    let v2 = pt.insert_vertex(o1, o2, 1);
    let v3 = pt.insert_vertex(o1, o2, 2);
    let v4 = pt.insert_vertex(o1, o2, 3);
    let c = add3(&add3(&add3(&pt.verts[v1].vert, &pt.verts[v2].vert), &pt.verts[v3].vert), &pt.verts[v4].vert);
    pt.center = scl3(&c, 0.25);
    let dist0 = pt.attach_face(v1, v2, v3, 1, 3, 2);
    if dist0 < MINDIST2 {
        replace_simplex3(pt, o1, o2, v1, v2, v3);
        return polytope3(pt, st, o1, o2, true);
    }
    let dist1 = pt.attach_face(v1, v4, v2, 2, 3, 0);
    if dist1 < MINDIST2 {
        replace_simplex3(pt, o1, o2, v1, v4, v2);
        return polytope3(pt, st, o1, o2, true);
    }
    let dist2 = pt.attach_face(v1, v3, v4, 0, 3, 1);
    if dist2 < MINDIST2 {
        replace_simplex3(pt, o1, o2, v1, v3, v4);
        return polytope3(pt, st, o1, o2, true);
    }
    let dist3 = pt.attach_face(v4, v3, v2, 2, 0, 1);
    if dist3 < MINDIST2 {
        replace_simplex3(pt, o1, o2, v4, v3, v2);
        return polytope3(pt, st, o1, o2, true);
    }
    if !test_tetra(&pt.verts[v1].vert, &pt.verts[v2].vert, &pt.verts[v3].vert, &pt.verts[v4].vert) {
        let mut dmin = dist0;
        let (mut t1, mut t2, mut t3) = (v1, v2, v3);
        if dist1 < dmin {
            dmin = dist1;
            t1 = v1;
            t2 = v4;
            t3 = v2;
        }
        if dist2 < dmin {
            dmin = dist2;
            t1 = v1;
            t2 = v3;
            t3 = v4;
        }
        if dist3 < dmin {
            dmin = dist3;
            t1 = v4;
            t2 = v3;
            t3 = v2;
        }
        if dmin < MINEPATOL2 {
            replace_simplex3(pt, o1, o2, t1, t2, t3);
            return polytope3(pt, st, o1, o2, true);
        }
        return 9;
    }
    pt.populate_map();
    0
}

fn epa_witness(pt: &Polytope, fi: usize, x1: &mut [f64], x2: &mut [f64]) -> f64 {
    let f = &pt.faces[fi];
    let (a, b, c) = (&pt.verts[f.verts[0]], &pt.verts[f.verts[1]], &pt.verts[f.verts[2]]);
    let l = tri_affine_coord(&a.vert, &b.vert, &c.vert, &f.v);
    let p1 = lincomb(&l, 3, &a.vert1, &b.vert1, &c.vert1, &Z3);
    let p2 = lincomb(&l, 3, &a.vert2, &b.vert2, &c.vert2, &Z3);
    x1[..3].copy_from_slice(&p1);
    x2[..3].copy_from_slice(&p2);
    -f.dist2.sqrt()
}

fn epa(st: &mut CcdStatus, pt: &mut Polytope, o1: &mut CcdObj, o2: &mut CcdObj) -> Option<usize> {
    let mut upper = MAX_LIMIT;
    let mut upper2 = MAX_LIMIT;
    let mut face: Option<usize> = None;
    let discrete = discrete_geom(o1) && discrete_geom(o2);
    let tolerance = if discrete { MINEPATOL } else { st.tolerance };
    let kmax = if st.max_iterations < 1000 { st.max_iterations } else { 1000 };
    let mut k = 0;
    while k < kmax {
        let pface = face;
        let mut lower2 = MAX_LIMIT;
        for &fi in &pt.map {
            if pt.faces[fi].dist2 < lower2 {
                face = Some(fi);
                lower2 = pt.faces[fi].dist2;
            }
        }
        if lower2 > upper2 || face.is_none() {
            face = pface;
            break;
        }
        let fi = face.unwrap();
        if lower2 <= 0.0 {
            break;
        }
        let lower = lower2.sqrt();
        let fv = pt.faces[fi].v;
        let wi = epa_support(pt, o1, o2, &fv, lower);
        let w = pt.verts[wi];
        let upper_k = dot3(&fv, &w.vert) / lower;
        if upper_k < upper {
            upper = upper_k;
            upper2 = upper * upper;
        }
        if upper_k - lower < tolerance {
            if k == 0 && upper < lower - tolerance {
                face = None;
                st.epa_status = EPA_NOCONTACT;
            }
            break;
        }
        if discrete {
            let nverts = pt.verts.len() - 1;
            let rep = (0..nverts).any(|i| w.index1 == pt.verts[i].index1 && w.index2 == pt.verts[i].index2);
            if rep {
                break;
            }
        }
        pt.hz_w = w.vert;
        if pt.horizon(fi) < 0 {
            face = None;
            break;
        }
        if pt.hz_n < 3 {
            face = None;
            break;
        }
        let nfaces = pt.faces.len();
        let nedges = pt.hz_n;
        if nedges > pt.maxfaces - nfaces {
            break;
        }
        let hi = pt.hz_idx[0];
        let he = pt.hz_edge[0];
        let hv = pt.faces[hi].verts;
        let (v1, v2) = (hv[he], hv[(he + 1) % 3]);
        pt.faces[hi].adj[he] = nfaces;
        let dist2 = pt.attach_face(wi, v2, v1, nfaces + nedges - 1, hi, nfaces + 1);
        if dist2 == 0.0 {
            break;
        }
        if dist2 >= lower2 && dist2 <= upper2 {
            let l = pt.faces.len() - 1;
            pt.faces[l].index = pt.map.len() as i32;
            pt.map.push(l);
        }
        for i in 1..nedges {
            let cur = nfaces + i;
            let next = nfaces + (i + 1) % nedges;
            let hi = pt.hz_idx[i];
            let he = pt.hz_edge[i];
            let hv = pt.faces[hi].verts;
            let (v1, v2) = (hv[he], hv[(he + 1) % 3]);
            pt.faces[hi].adj[he] = cur;
            let dist2 = pt.attach_face(wi, v2, v1, cur - 1, hi, next);
            if dist2 == 0.0 {
                pt.map.clear();
                break;
            }
            if dist2 >= lower2 && dist2 <= upper2 {
                let l = pt.faces.len() - 1;
                pt.faces[l].index = pt.map.len() as i32;
                pt.map.push(l);
            }
        }
        pt.hz_n = 0;
        pt.hz_idx.clear();
        pt.hz_edge.clear();
        if pt.map.is_empty() {
            break;
        }
        k += 1;
    }
    st.epa_iterations = k;
    match face {
        Some(fi) => {
            let (mut a, mut b) = ([0.0; 3], [0.0; 3]);
            st.dist[0] = epa_witness(pt, fi, &mut a, &mut b);
            st.x1[..3].copy_from_slice(&a);
            st.x2[..3].copy_from_slice(&b);
            st.nx = 1;
            let fv = pt.faces[fi].verts;
            o1.nsupp = 3;
            o2.nsupp = 3;
            for i in 0..3 {
                let v = pt.verts[fv[i]];
                o1.suppvert[3 * i..3 * i + 3].copy_from_slice(&v.vert1);
                o2.suppvert[3 * i..3 * i + 3].copy_from_slice(&v.vert2);
                o1.suppind[i] = v.index1;
                o2.suppind[i] = v.index2;
            }
        }
        None => {
            st.nx = 0;
            st.dist[0] = 0.0;
        }
    }
    face
}

// ------------------------------------------------------------------ 다점 (MultiCCD)

fn area4(h: &[f64], a: usize, b: usize, c: usize, d: usize) -> f64 {
    let ca = sub3(&h[3 * a..], &h[3 * c..]);
    let db = sub3(&h[3 * b..], &h[3 * d..]);
    0.5 * norm3(&cross3(&ca, &db))
}

fn hull4(res: &mut [usize; 4], h: &[f64], n: usize) {
    let (mut a, mut b, mut c, mut d) = (0usize, 1usize, 2usize, 3usize);
    *res = [0, 1, 2, 3];
    let mut m = area4(h, a, b, c, d);
    while a < n {
        loop {
            let dn = (d + 1) % n;
            let mn = area4(h, a, b, c, dn);
            if mn <= m {
                break;
            }
            d = dn;
            m = mn;
            *res = [a, b, c, d];
            loop {
                let cn = (c + 1) % n;
                let mn = area4(h, a, b, cn, d);
                if mn <= m {
                    break;
                }
                c = cn;
                m = mn;
                *res = [a, b, c, d];
            }
            loop {
                let bn = (b + 1) % n;
                let mn = area4(h, a, bn, c, d);
                if mn <= m {
                    break;
                }
                b = bn;
                m = mn;
                *res = [a, b, c, d];
            }
        }
        if b == a {
            b = (b + 1) % n;
            if c == b {
                c = (c + 1) % n;
                if d == c {
                    d = (d + 1) % n;
                }
            }
        }
        a += 1;
    }
}

fn plane_normal(res: &mut [f64], v1: &[f64], v2: &[f64], n: &[f64]) -> f64 {
    let v3 = add3(v1, n);
    let d1 = sub3(v2, v1);
    let d2 = sub3(&v3, v1);
    let mut r = cross3(&d1, &d2);
    normalize3(&mut r);
    res[..3].copy_from_slice(&r);
    dot3(&r, v1)
}

fn halfspace(a: &[f64], n: &[f64], p: &[f64]) -> bool {
    let diff = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    dot3(&diff, n) > -MINVAL
}

fn witness_on_face(w1: &mut [f64], w2: &mut [f64], v: &[f64], p: &[f64], n: &[f64], dir: &[f64]) -> f64 {
    let d = [v[0] - p[0], v[1] - p[1], v[2] - p[2]];
    let a = add_scl3(v, n, -dot3(&d, n));
    w1[..3].copy_from_slice(&a);
    let d = sub3(&a, v);
    let dist = dot3(&d, dir);
    let b = add_scl3(&a, dir, -dist);
    w2[..3].copy_from_slice(&b);
    dist
}

fn polygon_clip(x1: &mut [f64], x2: &mut [f64], dist: &mut [f64], nconmax: usize, face1: &[f64], nface1: usize, face2: &[f64], nface2: usize, n: &[f64], dir: &[f64], margin: f64) -> usize {
    if nface1 != 0 && nface1 < 3 {
        return 0;
    }
    let mut pn = vec![0.0; 3 * nface1.max(1)];
    let mut pd = vec![0.0; nface1.max(1)];
    if nface1 > 0 {
        for i in 0..nface1 - 1 {
            pd[i] = plane_normal(&mut pn[3 * i..], &face1[3 * i..], &face1[3 * i + 3..], n);
        }
        pd[nface1 - 1] = plane_normal(&mut pn[3 * (nface1 - 1)..], &face1[3 * (nface1 - 1)..], &face1[0..], n);
    }
    let _ = pd;
    let mut polygon: Vec<[f64; 3]> = (0..nface2).map(|i| [face2[3 * i], face2[3 * i + 1], face2[3 * i + 2]]).collect();
    let mut clipped: Vec<[f64; 3]> = Vec::new();
    let mut e = 0;
    while e < 3 * nface1 {
        let np = polygon.len();
        for i in 0..np {
            let p = polygon[i];
            let q = if i < np - 1 { polygon[i + 1] } else { polygon[0] };
            let pq = sub3(&q, &p);
            let in1 = halfspace(&face1[e..], &pn[e..], &p);
            let in2 = halfspace(&face1[e..], &pn[e..], &q);
            if !in1 && !in2 {
                continue;
            }
            if in1 && in2 {
                clipped.push(q);
                continue;
            }
            let dp = [p[0] - face1[e], p[1] - face1[e + 1], p[2] - face1[e + 2]];
            let dq = [q[0] - face1[e], q[1] - face1[e + 1], q[2] - face1[e + 2]];
            let distp = dot3(&dp, &pn[e..]);
            let distq = dot3(&dq, &pn[e..]);
            let denom = distp - distq;
            if denom != 0.0 {
                let t = distp / denom;
                if (0.0..=1.0).contains(&t) {
                    clipped.push(add_scl3(&p, &pq, t));
                }
            }
            if in2 {
                clipped.push(q);
            }
        }
        std::mem::swap(&mut polygon, &mut clipped);
        clipped.clear();
        e += 3;
    }
    polygon.retain(|p| {
        let diff = sub3(p, face1);
        dot3(&diff, n) <= margin
    });
    let np = polygon.len();
    if np < 1 {
        return 0;
    }
    if nconmax < 5 && np > 4 {
        let flat: Vec<f64> = polygon.iter().flat_map(|p| *p).collect();
        let mut idx = [0usize; 4];
        hull4(&mut idx, &flat, np);
        for i in 0..4 {
            dist[i] = witness_on_face(&mut x1[3 * i..], &mut x2[3 * i..], &polygon[idx[i]], face1, n, dir);
        }
        return 4;
    }
    if nface2 == 2 && np > 2 {
        let (mut b1, mut b2) = (0, 1);
        let mut dd = 0.0;
        for i in 0..np {
            for j in i + 1..np {
                let df = sub3(&polygon[j], &polygon[i]);
                let d2 = dot3(&df, &df);
                if d2 > dd {
                    dd = d2;
                    b1 = i;
                    b2 = j;
                }
            }
        }
        dist[0] = witness_on_face(&mut x1[0..], &mut x2[0..], &polygon[b1], face1, n, dir);
        dist[1] = witness_on_face(&mut x1[3..], &mut x2[3..], &polygon[b2], face1, n, dir);
        return 2;
    }
    let np = np.min(nconmax);
    for i in 0..np {
        dist[i] = witness_on_face(&mut x1[3 * i..], &mut x2[3 * i..], &polygon[i], face1, n, dir);
    }
    np
}

fn globalcoord(mat: &[f64; 9], pos: Option<&[f64; 3]>, l1: f64, l2: f64, l3: f64) -> V {
    let mut r = [mat[0] * l1 + mat[1] * l2 + mat[2] * l3, mat[3] * l1 + mat[4] * l2 + mat[5] * l3, mat[6] * l1 + mat[7] * l2 + mat[8] * l3];
    if let Some(p) = pos {
        r[0] += p[0];
        r[1] += p[1];
        r[2] += p[2];
    }
    r
}

fn intersect(res: &mut [i32; 2], a1: &[i32], a2: &[i32]) -> usize {
    let mut c = 0;
    for &x in a1 {
        for &y in a2 {
            if x == y {
                res[c] = x;
                c += 1;
                if c == 2 {
                    return 2;
                }
            }
        }
    }
    c
}

fn mesh_normals(res: &mut Vec<f64>, resind: &mut Vec<i32>, dim: usize, o: &CcdObj, vi: &[i32; 3]) -> usize {
    let me = o.mesh.unwrap();
    let pm = |v: i32| {
        let a = me.mpolymapadr[v as usize] as usize;
        let n = me.mpolymapnum[v as usize] as usize;
        &me.polymap[a..a + n]
    };
    let push = |res: &mut Vec<f64>, resind: &mut Vec<i32>, idx: i32| {
        let nn = &me.polynormal[3 * idx as usize..];
        res.extend(globalcoord(&o.mat, None, nn[0], nn[1], nn[2]));
        resind.push(idx);
    };
    match dim {
        3 => {
            let mut edge = [0; 2];
            let n = intersect(&mut edge, pm(vi[0]), pm(vi[1]));
            if n == 0 {
                return 0;
            }
            let mut face = [0; 2];
            let n = intersect(&mut face, &edge[..n], pm(vi[2]));
            if n == 0 {
                return 0;
            }
            push(res, resind, face[0]);
            1
        }
        2 => {
            let mut edge = [0; 2];
            let n = intersect(&mut edge, pm(vi[0]), pm(vi[1]));
            for &e in &edge[..n] {
                push(res, resind, e);
            }
            n
        }
        1 => {
            let l = pm(vi[0]);
            for &e in l {
                push(res, resind, e);
            }
            l.len()
        }
        _ => 0,
    }
}

fn mesh_edge_normals(res: &mut Vec<f64>, endverts: &mut Vec<f64>, dim: usize, o: &CcdObj, v: &mut [f64; 9], vi: &[i32; 3]) -> usize {
    let me = o.mesh.unwrap();
    let vt = me.vert;
    let gv = |k: usize| globalcoord(&o.mat, Some(&o.pos), vt[3 * k] as f64, vt[3 * k + 1] as f64, vt[3 * k + 2] as f64);
    let v1 = gv(vi[0] as usize);
    v[0..3].copy_from_slice(&v1);
    if dim == 2 {
        let v2 = gv(vi[1] as usize);
        v[3..6].copy_from_slice(&v2);
        endverts.extend(v2);
        let mut r = sub3(&v2, &v1);
        normalize3(&mut r);
        res.extend(r);
        return 1;
    }
    if dim == 1 {
        let a = me.mpolymapadr[vi[0] as usize] as usize;
        let n = me.mpolymapnum[vi[0] as usize] as usize;
        for i in 0..n {
            let idx = me.polymap[a + i] as usize;
            let adr = me.polyvertadr[idx] as usize;
            let nv = me.polyvertnum[idx] as usize;
            let mut found = false;
            for j in 0..nv {
                if me.polyvert[adr + j] == vi[0] {
                    let k = if j == 0 { nv - 1 } else { j - 1 };
                    let ev = gv(me.polyvert[adr + k] as usize);
                    endverts.extend(ev);
                    let mut r = sub3(&ev, &v1);
                    normalize3(&mut r);
                    res.extend(r);
                    found = true;
                    break;
                }
            }
            if !found {
                endverts.extend([0.0; 3]);
                res.extend([0.0; 3]);
            }
        }
        return n;
    }
    0
}

fn box_normals2(res: &mut Vec<f64>, resind: &mut Vec<i32>, mat: &[f64; 9], n: &V) -> usize {
    const NS: [[f64; 3]; 6] = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]];
    let mut l = [
        mat[0] * n[0] + mat[3] * n[1] + mat[6] * n[2],
        mat[1] * n[0] + mat[4] * n[1] + mat[7] * n[2],
        mat[2] * n[0] + mat[5] * n[1] + mat[8] * n[2],
    ];
    l = scl3(&l, 1.0 / dot3(&l, &l).sqrt());
    for (i, nn) in NS.iter().enumerate() {
        if dot3(&l, nn) > FACE_TOL {
            res.clear();
            resind.clear();
            res.extend(globalcoord(mat, None, nn[0], nn[1], nn[2]));
            resind.push(i as i32);
            return 1;
        }
    }
    0
}

fn box_normals(res: &mut Vec<f64>, resind: &mut Vec<i32>, dim: usize, o: &CcdObj, vi: &[i32; 3], dir: &V) -> usize {
    let (v1, v2, v3) = (vi[0], vi[1], vi[2]);
    let mat = &o.mat;
    let b = |v: i32, k: i32| v & k != 0;
    if dim == 3 {
        let x = (b(v1, 1) && b(v2, 1) && b(v3, 1)) as i32 - (!b(v1, 1) && !b(v2, 1) && !b(v3, 1)) as i32;
        let y = (b(v1, 2) && b(v2, 2) && b(v3, 2)) as i32 - (!b(v1, 2) && !b(v2, 2) && !b(v3, 2)) as i32;
        let z = (b(v1, 4) && b(v2, 4) && b(v3, 4)) as i32 - (!b(v1, 4) && !b(v2, 4) && !b(v3, 4)) as i32;
        res.extend(globalcoord(mat, None, x as f64, y as f64, z as f64));
        let sgn = x + y + z;
        let mut c = 0;
        let mut ri = [0i32; 3];
        if x != 0 {
            ri[c] = 0;
            c += 1;
        }
        if y != 0 {
            ri[c] = 2;
            c += 1;
        }
        if z != 0 {
            ri[c] = 4;
            c += 1;
        }
        if sgn == -1 {
            ri[0] += 1;
        }
        resind.extend(&ri[..c.max(1)]);
        return if c == 1 { 1 } else { box_normals2(res, resind, mat, dir) };
    }
    if dim == 2 {
        let x = (b(v1, 1) && b(v2, 1)) as i32 - (!b(v1, 1) && !b(v2, 1)) as i32;
        let y = (b(v1, 2) && b(v2, 2)) as i32 - (!b(v1, 2) && !b(v2, 2)) as i32;
        let z = (b(v1, 4) && b(v2, 4)) as i32 - (!b(v1, 4) && !b(v2, 4)) as i32;
        let mut c = 0;
        if x != 0 {
            res.extend(globalcoord(mat, None, x as f64, 0.0, 0.0));
            resind.push(if x > 0 { 0 } else { 1 });
            c += 1;
        }
        if y != 0 {
            res.extend(globalcoord(mat, None, 0.0, y as f64, 0.0));
            resind.push(if y > 0 { 2 } else { 3 });
            c += 1;
        }
        if z != 0 {
            res.extend(globalcoord(mat, None, 0.0, 0.0, z as f64));
            resind.push(if z > 0 { 4 } else { 5 });
            c += 1;
        }
        return if c > 0 { c } else { box_normals2(res, resind, mat, dir) };
    }
    if dim == 1 {
        let x = if v1 & 1 != 0 { 1.0 } else { -1.0 };
        let y = if v1 & 2 != 0 { 1.0 } else { -1.0 };
        let z = if v1 & 4 != 0 { 1.0 } else { -1.0 };
        res.extend(globalcoord(mat, None, x, 0.0, 0.0));
        res.extend(globalcoord(mat, None, 0.0, y, 0.0));
        res.extend(globalcoord(mat, None, 0.0, 0.0, z));
        resind.extend([if x > 0.0 { 0 } else { 1 }, if y > 0.0 { 2 } else { 3 }, if z > 0.0 { 4 } else { 5 }]);
        return 3;
    }
    0
}

fn box_edge_normals(res: &mut Vec<f64>, endverts: &mut Vec<f64>, dim: usize, o: &CcdObj, v: &mut [f64; 9], vi: &[i32; 3]) -> usize {
    let (mat, pos, s) = (&o.mat, &o.pos, &o.size);
    let x = if vi[0] & 1 != 0 { s[0] } else { -s[0] };
    let y = if vi[0] & 2 != 0 { s[1] } else { -s[1] };
    let z = if vi[0] & 4 != 0 { s[2] } else { -s[2] };
    let v1 = globalcoord(mat, Some(pos), x, y, z);
    v[0..3].copy_from_slice(&v1);
    if dim == 2 {
        let x2 = if vi[1] & 1 != 0 { s[0] } else { -s[0] };
        let y2 = if vi[1] & 2 != 0 { s[1] } else { -s[1] };
        let z2 = if vi[1] & 4 != 0 { s[2] } else { -s[2] };
        let v2 = globalcoord(mat, Some(pos), x2, y2, z2);
        v[3..6].copy_from_slice(&v2);
        endverts.extend(v2);
        let mut r = sub3(&v2, &v1);
        normalize3(&mut r);
        res.extend(r);
        return 1;
    }
    if dim == 1 {
        for e in [globalcoord(mat, Some(pos), -x, y, z), globalcoord(mat, Some(pos), x, -y, z), globalcoord(mat, Some(pos), x, y, -z)] {
            endverts.extend(e);
            let mut r = sub3(&e, &v1);
            normalize3(&mut r);
            res.extend(r);
        }
        return 3;
    }
    0
}

fn cylinder_edge(res: &mut [f64], o: &CcdObj, normal: &[f64]) -> usize {
    let radius = o.size[0];
    let halflen = o.size[1];
    let axis = [o.mat[2], o.mat[5], o.mat[8]];
    let proj = add_scl3(normal, &axis, -dot3(normal, &axis));
    let n = norm3(&proj);
    if n < MINVAL {
        return 0;
    }
    let scl = -radius / n;
    let center = add_scl3(&o.pos, &proj, scl);
    res[0..3].copy_from_slice(&add_scl3(&center, &axis, -halflen));
    res[3..6].copy_from_slice(&add_scl3(&center, &axis, halflen));
    2
}

fn capsule_edge_normals(res: &mut Vec<f64>, endverts: &mut Vec<f64>, o: &CcdObj, v: &mut [f64; 9], w: &[f64]) -> usize {
    let r = [o.mat[2], o.mat[5], o.mat[8]];
    let tmp = sub3(w, &o.pos);
    let pr = dot3(&tmp, &r);
    let length = o.size[1];
    let a = add_scl3(w, &r, -pr - length);
    v[0..3].copy_from_slice(&a);
    endverts.extend(add_scl3(w, &r, -pr + length));
    res.extend(r);
    1
}

fn cylinder_face(o: &CcdObj, idx: i32) -> Vec<f64> {
    const C16: [f64; 16] = [
        1.000000000000000, 0.923879532511287, 0.707106781186548, 0.382683432365090, 0.000000000000000, -0.382683432365090, -0.707106781186547,
        -0.923879532511287, -1.000000000000000, -0.923879532511287, -0.707106781186548, -0.382683432365090, 0.000000000000000, 0.382683432365090,
        0.707106781186547, 0.923879532511287,
    ];
    const S16: [f64; 16] = [
        0.000000000000000, 0.382683432365090, 0.707106781186547, 0.923879532511287, 1.000000000000000, 0.923879532511287, 0.707106781186548,
        0.382683432365090, 0.000000000000000, -0.382683432365090, -0.707106781186547, -0.923879532511287, -1.000000000000000, -0.923879532511287,
        -0.707106781186548, -0.382683432365090,
    ];
    let sgn = if idx != 0 { -1.0 } else { 1.0 };
    let mut r = Vec::with_capacity(48);
    for i in 0..16 {
        let x = C16[i] * o.size[0];
        let y = -S16[i] * o.size[0] * sgn;
        r.extend(globalcoord(&o.mat, Some(&o.pos), x, y, sgn * o.size[1]));
    }
    r
}

fn box_face(o: &CcdObj, idx: i32) -> Vec<f64> {
    let s = o.size;
    let c: [[f64; 3]; 4] = match idx {
        0 => [[s[0], s[1], s[2]], [s[0], s[1], -s[2]], [s[0], -s[1], -s[2]], [s[0], -s[1], s[2]]],
        1 => [[-s[0], s[1], -s[2]], [-s[0], s[1], s[2]], [-s[0], -s[1], s[2]], [-s[0], -s[1], -s[2]]],
        2 => [[-s[0], s[1], -s[2]], [s[0], s[1], -s[2]], [s[0], s[1], s[2]], [-s[0], s[1], s[2]]],
        3 => [[-s[0], -s[1], s[2]], [s[0], -s[1], s[2]], [s[0], -s[1], -s[2]], [-s[0], -s[1], -s[2]]],
        4 => [[-s[0], s[1], s[2]], [s[0], s[1], s[2]], [s[0], -s[1], s[2]], [-s[0], -s[1], s[2]]],
        5 => [[s[0], s[1], -s[2]], [-s[0], s[1], -s[2]], [-s[0], -s[1], -s[2]], [s[0], -s[1], -s[2]]],
        _ => return Vec::new(),
    };
    c.iter().flat_map(|p| globalcoord(&o.mat, Some(&o.pos), p[0], p[1], p[2])).collect()
}

fn mesh_face(o: &CcdObj, idx: i32) -> Vec<f64> {
    let me = o.mesh.unwrap();
    let adr = me.polyvertadr[idx as usize] as usize;
    let nv = me.polyvertnum[idx as usize] as usize;
    let mut r = Vec::with_capacity(3 * nv);
    for i in (0..nv).rev() {
        let k = me.polyvert[adr + i] as usize;
        r.extend(globalcoord(&o.mat, Some(&o.pos), me.vert[3 * k] as f64, me.vert[3 * k + 1] as f64, me.vert[3 * k + 2] as f64));
    }
    r
}

fn aligned_faces(res: &mut [usize; 2], v: &[f64], nv: usize, w: &[f64], nw: usize, dir: &V, face_tol: f64) -> bool {
    let mut found = false;
    let mut best = -face_tol;
    let dir_tol = EDGE_TOL * norm3(dir);
    for i in 0..nv {
        if dot3(&v[3 * i..], dir) >= -dir_tol {
            continue;
        }
        for j in 0..nw {
            if dot3(&w[3 * j..], dir) <= dir_tol {
                continue;
            }
            let t = dot3(&v[3 * i..], &w[3 * j..]);
            if t < best {
                best = t;
                *res = [i, j];
                found = true;
            }
        }
    }
    found
}

fn aligned_face_edge(res: &mut [usize; 2], edge: &[f64], nedge: usize, face: &[f64], nface: usize, dir: &V) -> bool {
    for i in 0..nface {
        if dot3(&face[3 * i..], dir) <= MINVAL {
            continue;
        }
        for j in 0..nedge {
            if dot3(&edge[3 * j..], &face[3 * i..]).abs() < EDGE_TOL {
                *res = [j, i];
                return true;
            }
        }
    }
    false
}

fn simplex_dim(vi: &mut [i32; 3], v: &mut [f64; 9]) -> usize {
    if vi[0] != vi[1] {
        return if vi[2] == vi[0] || vi[2] == vi[1] { 2 } else { 3 };
    }
    if vi[0] != vi[2] {
        vi[1] = vi[2];
        v.copy_within(6..9, 3);
        return 2;
    }
    1
}

fn inflate(nx: usize, x1: &mut [f64], x2: &mut [f64], dist: &mut [f64], m1: f64, m2: f64, normal: Option<&V>) {
    if m1 == 0.0 && m2 == 0.0 {
        return;
    }
    let n = match normal {
        Some(n) => *n,
        None => {
            let mut n = sub3(&x2[0..3], &x1[0..3]);
            normalize3(&mut n);
            n
        }
    };
    for i in 0..nx {
        if m1 != 0.0 {
            let a = add_scl3(&x1[3 * i..], &n, m1);
            x1[3 * i..3 * i + 3].copy_from_slice(&a);
        }
        if m2 != 0.0 {
            let a = add_scl3(&x2[3 * i..], &n, -m2);
            x2[3 * i..3 * i + 3].copy_from_slice(&a);
        }
        dist[i] -= m1 + m2;
    }
}

fn geom_edge_normals(res: &mut Vec<f64>, endverts: &mut Vec<f64>, dim: usize, o: &CcdObj, tri: &mut [f64; 9], trii: &[i32; 3], x: &[f64]) -> usize {
    match o.geom_type {
        GEOM_BOX => box_edge_normals(res, endverts, dim, o, tri, trii),
        GEOM_MESH => mesh_edge_normals(res, endverts, dim, o, tri, trii),
        GEOM_CYLINDER => {
            if dim == 1 || dim == 2 {
                res.extend([o.mat[2], o.mat[5], o.mat[8]]);
                1
            } else {
                0
            }
        }
        GEOM_CAPSULE => capsule_edge_normals(res, endverts, o, tri, x),
        _ => 0,
    }
}

fn face_normals(o: &CcdObj, n: &mut Vec<f64>, idx: &mut Vec<i32>, nface: usize, tri: &[i32; 3], dir: &V) -> usize {
    match o.geom_type {
        GEOM_BOX => box_normals(n, idx, nface, o, tri, dir),
        GEOM_MESH => mesh_normals(n, idx, nface, o, tri),
        GEOM_CYLINDER => {
            if nface == 1 {
                n.extend(globalcoord(&o.mat, None, 0.0, 0.0, if tri[0] != 0 { -1.0 } else { 1.0 }));
                idx.push(tri[0]);
                1
            } else {
                0
            }
        }
        _ => 0,
    }
}

fn geom_face(o: &CcdObj, ind: i32) -> Vec<f64> {
    match o.geom_type {
        GEOM_BOX => box_face(o, ind),
        GEOM_MESH => mesh_face(o, ind),
        GEOM_CYLINDER => cylinder_face(o, ind),
        _ => Vec::new(),
    }
}

/// mjc_multicontact (평면 obj 는 쓰지 않으므로 평면 분기는 뺐다)
fn multicontact(o1: &mut CcdObj, o2: &mut CcdObj, x1: &mut [f64], x2: &mut [f64], dist: &mut [f64], nconmax: usize) -> usize {
    if o1.nsupp < 1 || o2.nsupp < 1 {
        return 1;
    }
    if o1.geom_type == GEOM_MESH && o1.mesh.map(|x| x.polynum).unwrap_or(0) == 0 {
        return 1;
    }
    if o2.geom_type == GEOM_MESH && o2.mesh.map(|x| x.polynum).unwrap_or(0) == 0 {
        return 1;
    }
    let tri = |o: &CcdObj| -> ([i32; 3], [f64; 9], usize) {
        let s1 = if o.nsupp > 1 { 1 } else { 0 };
        let s2 = if o.nsupp > 2 { 2 } else { 0 };
        let mut ti = [o.suppind[0], o.suppind[s1], o.suppind[s2]];
        let mut t = [0.0; 9];
        t[0..3].copy_from_slice(&o.suppvert[0..3]);
        t[3..6].copy_from_slice(&o.suppvert[3 * s1..3 * s1 + 3]);
        t[6..9].copy_from_slice(&o.suppvert[3 * s2..3 * s2 + 3]);
        let n = simplex_dim(&mut ti, &mut t);
        (ti, t, n)
    };
    let (t1i, mut t1, mut nface1) = tri(o1);
    let (t2i, mut t2, mut nface2) = tri(o2);
    let dir = sub3(&x2[0..3], &x1[0..3]);
    let dir_neg = sub3(&x1[0..3], &x2[0..3]);
    let mut n1 = Vec::new();
    let mut n2 = Vec::new();
    let mut idx1 = Vec::new();
    let mut idx2 = Vec::new();
    let nn1 = face_normals(o1, &mut n1, &mut idx1, nface1, &t1i, &dir_neg);
    let nn2 = face_normals(o2, &mut n2, &mut idx2, nface2, &t2i, &dir);
    let mut res = [0usize; 2];
    let (mut ec1, mut ec2) = (false, false);
    let mut edge = Vec::new();
    let mut endverts = Vec::new();
    if !aligned_faces(&mut res, &n1, nn1, &n2, nn2, &dir, FACE_TOL) {
        let mut order = [1, 2];
        if (nface2 < nface1 || nn2 == 0) && nface2 < 3 && nn1 > 0 {
            order = [2, 1];
        }
        for k in order {
            if k == 1 && nface1 < 3 && nn2 > 0 {
                edge.clear();
                endverts.clear();
                let ne = geom_edge_normals(&mut edge, &mut endverts, nface1, o1, &mut t1, &t1i, &x1[0..3]);
                if aligned_face_edge(&mut res, &edge, ne, &n2, nn2, &dir) {
                    ec1 = true;
                    break;
                }
            } else if k == 2 && nface2 < 3 && nn1 > 0 {
                edge.clear();
                endverts.clear();
                let ne = geom_edge_normals(&mut edge, &mut endverts, nface2, o2, &mut t2, &t2i, &x2[0..3]);
                if aligned_face_edge(&mut res, &edge, ne, &n1, nn1, &dir_neg) {
                    ec2 = true;
                    break;
                }
            }
        }
        if !ec1 && !ec2 {
            return 1;
        }
    }
    let (i, j) = (res[0], res[1]);
    let face1: Vec<f64> = if ec1 {
        if o1.geom_type == GEOM_CYLINDER {
            let mut f = vec![0.0; 6];
            nface1 = cylinder_edge(&mut f, o1, &n2[3 * j..]);
            if nface1 == 0 {
                return 1;
            }
            f
        } else {
            nface1 = 2;
            let mut f = t1[0..3].to_vec();
            f.extend_from_slice(&endverts[3 * i..3 * i + 3]);
            f
        }
    } else {
        let ind = if ec2 { idx1[j] } else { idx1[i] };
        let f = geom_face(o1, ind);
        nface1 = f.len() / 3;
        f
    };
    let face2: Vec<f64> = if ec2 {
        if o2.geom_type == GEOM_CYLINDER {
            let mut f = vec![0.0; 6];
            nface2 = cylinder_edge(&mut f, o2, &n1[3 * j..]);
            if nface2 == 0 {
                return 1;
            }
            f
        } else {
            nface2 = 2;
            let mut f = t2[0..3].to_vec();
            f.extend_from_slice(&endverts[3 * i..3 * i + 3]);
            f
        }
    } else {
        let f = geom_face(o2, idx2[j]);
        nface2 = f.len() / 3;
        f
    };
    let m1 = if o1.geom >= 0 && o1.geom_type != GEOM_CAPSULE { 0.5 * o1.margin } else { 0.0 };
    let m2 = if o2.geom >= 0 && o2.geom_type != GEOM_CAPSULE { 0.5 * o2.margin } else { 0.0 };
    let margin = m1 + m2;
    let nx;
    let normal: V;
    if ec1 {
        let wd = scl3(&n2[3 * j..], -1.0);
        normal = wd;
        nx = polygon_clip(x2, x1, dist, nconmax, &face2, nface2, &face1, nface1, &n2[3 * j..3 * j + 3], &wd, margin);
    } else if ec2 {
        let ind = j;
        let wd = scl3(&n1[3 * ind..], -1.0);
        normal = [n1[3 * ind], n1[3 * ind + 1], n1[3 * ind + 2]];
        nx = polygon_clip(x1, x2, dist, nconmax, &face1, nface1, &face2, nface2, &n1[3 * ind..3 * ind + 3], &wd, margin);
    } else {
        let wd = [n2[3 * j], n2[3 * j + 1], n2[3 * j + 2]];
        normal = scl3(&wd, -1.0);
        nx = polygon_clip(x1, x2, dist, nconmax, &face1, nface1, &face2, nface2, &n1[3 * i..3 * i + 3], &wd, margin);
    }
    if nx > 0 {
        inflate(nx, x1, x2, dist, m1, m2, Some(&normal));
        return nx;
    }
    1
}

/// mjc_ccd: 양수 = 거리, 음수 = 침투
pub fn ccd(cfg: &CcdConfig, st: &mut CcdStatus, o1: &mut CcdObj, o2: &mut CcdObj) -> f64 {
    let c1 = o1.center();
    let c2 = o2.center();
    st.x1[..3].copy_from_slice(&c1);
    st.x2[..3].copy_from_slice(&c2);
    st.gjk_iterations = 0;
    st.epa_iterations = 0;
    st.epa_status = EPA_NOCONTACT;
    st.tolerance = cfg.tolerance;
    st.max_iterations = cfg.max_iterations;
    st.max_contacts = cfg.max_contacts.min(MAXCONPAIR as i32);
    st.dist_cutoff = cfg.dist_cutoff;

    if o1.geom_type == GEOM_SPHERE
        || o2.geom_type == GEOM_SPHERE
        || o1.geom_type == GEOM_CAPSULE
        || o2.geom_type == GEOM_CAPSULE
        || (o1.geom >= 0 && o2.geom >= 0 && (o1.margin > 0.0 || o2.margin > 0.0))
    {
        let (sup1, sup2) = (o1.support, o2.support);
        let (mut fm1, mut fm2) = (0.0, 0.0);
        let (mg1, mg2) = (o1.margin, o2.margin);
        if o1.geom >= 0 {
            fm1 = 0.5 * mg1;
            o1.margin = 0.0;
        }
        if o1.geom_type == GEOM_SPHERE {
            fm1 += o1.size[0];
            o1.support = Support::Point;
        } else if o1.geom_type == GEOM_CAPSULE {
            fm1 += o1.size[0];
            o1.support = Support::Line;
        }
        if o2.geom >= 0 {
            fm2 = 0.5 * mg2;
            o2.margin = 0.0;
        }
        if o2.geom_type == GEOM_SPHERE {
            fm2 += o2.size[0];
            o2.support = Support::Point;
        } else if o2.geom_type == GEOM_CAPSULE {
            fm2 += o2.size[0];
            o2.support = Support::Line;
        }
        st.dist_cutoff += fm1 + fm2;
        gjk(st, o1, o2);
        st.dist_cutoff = cfg.dist_cutoff;
        o1.margin = mg1;
        o2.margin = mg2;
        o1.support = sup1;
        o2.support = sup2;
        if st.dist[0] > st.tolerance {
            let nx = st.nx;
            let (x1, x2, dd) = (&mut st.x1, &mut st.x2, &mut st.dist);
            inflate(nx, x1, x2, dd, fm1, fm2, None);
            if st.dist[0] > st.dist_cutoff {
                st.dist[0] = MAX_LIMIT;
            } else if cfg.max_contacts > 1 && st.dist[0] < 0.0 && cfg.has_buffer && o1.nsupp > 0 {
                let mc = st.max_contacts as usize;
                let nx = multicontact(o1, o2, &mut st.x1, &mut st.x2, &mut st.dist, mc);
                st.nx = nx;
                let mut md = st.dist[0];
                for i in 1..st.nx {
                    if st.dist[i] < md {
                        md = st.dist[i];
                    }
                }
                return md;
            }
            return st.dist[0];
        }
        if cfg.max_contacts == 0 {
            st.nx = 0;
            st.dist[0] = 0.0;
            return 0.0;
        }
        st.gjk_iterations = 0;
        let c1 = o1.center();
        let c2 = o2.center();
        st.x1[..3].copy_from_slice(&c1);
        st.x2[..3].copy_from_slice(&c2);
    }
    gjk(st, o1, o2);
    if cfg.max_contacts == 0 {
        return st.dist[0];
    }
    if st.dist[0] <= cfg.tolerance && o1.nsupp > 1 && cfg.has_buffer && !st.separated {
        let gjk_dist = st.dist[0];
        st.dist[0] = 0.0;
        let n = cfg.max_iterations.max(0) as usize;
        let mut pt = Polytope {
            verts: Vec::with_capacity(5 + n),
            faces: Vec::with_capacity(6 * n),
            maxfaces: 6 * n,
            center: [0.0; 3],
            map: Vec::with_capacity(6 * n),
            hz_idx: Vec::new(),
            hz_edge: Vec::new(),
            hz_n: 0,
            hz_max: 24 + n.saturating_sub(35),
            hz_w: [0.0; 3],
        };
        let ret = match o1.nsupp {
            2 => polytope2(&mut pt, st, o1, o2),
            3 => polytope3(&mut pt, st, o1, o2, true),
            _ => polytope4(&mut pt, st, o1, o2),
        };
        st.epa_status = ret;
        if ret == 0 {
            let face = epa(st, &mut pt, o1, o2);
            if cfg.max_contacts > 1 && face.is_some() {
                let mc = st.max_contacts as usize;
                st.nx = multicontact(o1, o2, &mut st.x1, &mut st.x2, &mut st.dist, mc);
            }
            if face.is_none() && cfg.dist_cutoff > 0.0 && st.epa_status == EPA_NOCONTACT {
                st.nx = 1;
                st.dist[0] = gjk_dist;
            }
        }
    }
    let mut md = st.dist[0];
    for i in 1..st.nx {
        if st.dist[i] < md {
            md = st.dist[i];
        }
    }
    md
}

#[allow(dead_code)]
const _UNUSED: f64 = MAXVAL;
