//! 원시 도형 충돌 (MuJoCo engine_collision_primitive.c): 평면 · 구 · 캡슐 · 원기둥.

use super::PreContact;
use crate::data::Data;
use crate::math::*;
use crate::model::Model;

fn geom<'a>(m: &'a Model, d: &'a Data, g: usize) -> (&'a [f64], &'a [f64], &'a [f64]) {
    (&d.geom_xpos[3 * g..3 * g + 3], &d.geom_xmat[9 * g..9 * g + 9], &m.geom_size[3 * g..3 * g + 3])
}

pub(crate) fn raw_plane_sphere(con: &mut Vec<PreContact>, margin: f64, pos1: &[f64], mat1: &[f64], pos2: &[f64], size2: &[f64]) -> usize {
    let normal = [mat1[2], mat1[5], mat1[8]];
    let tmp = sub3(pos2, pos1);
    let cdist = dot3(&tmp, &normal);
    if cdist > margin + size2[0] {
        return 0;
    }
    let dist = cdist - size2[0];
    let t = scl3(&normal, -dist / 2.0 - size2[0]);
    con.push(PreContact { dist, pos: add3(pos2, &t), normal, tangent: [0.0; 3] });
    1
}

pub fn plane_sphere(m: &Model, d: &Data, con: &mut Vec<PreContact>, g1: usize, g2: usize, margin: f64) -> usize {
    let (p1, m1, _) = geom(m, d, g1);
    let (p2, _, s2) = geom(m, d, g2);
    raw_plane_sphere(con, margin, p1, m1, p2, s2)
}

pub fn plane_capsule(m: &Model, d: &Data, con: &mut Vec<PreContact>, g1: usize, g2: usize, margin: f64) -> usize {
    let (p1, m1, _) = geom(m, d, g1);
    let (p2, m2, s2) = geom(m, d, g2);
    let axis = [m2[2], m2[5], m2[8]];
    let seg = [s2[1] * axis[0], s2[1] * axis[1], s2[1] * axis[2]];
    let start = con.len();
    let e1 = add3(p2, &seg);
    let n1 = raw_plane_sphere(con, margin, p1, m1, &e1, s2);
    let e2 = sub3(p2, &seg);
    let n2 = raw_plane_sphere(con, margin, p1, m1, &e2, s2);
    if n1 > 0 {
        con[start].tangent = axis;
    }
    if n2 > 0 {
        con[start + n1].tangent = axis;
    }
    n1 + n2
}

pub fn plane_cylinder(m: &Model, d: &Data, con: &mut Vec<PreContact>, g1: usize, g2: usize, margin: f64) -> usize {
    let (p1, m1, _) = geom(m, d, g1);
    let (p2, m2, s2) = geom(m, d, g2);
    let normal = [m1[2], m1[5], m1[8]];
    let mut axis = [m2[2], m2[5], m2[8]];
    let mut prjaxis = dot3(&normal, &axis);
    if prjaxis > 0.0 {
        axis = scl3(&axis, -1.0);
        prjaxis = -prjaxis;
    }
    let mut vec = sub3(p2, p1);
    let dist0 = dot3(&vec, &normal);
    vec = scl3(&axis, prjaxis);
    sub_from3(&mut vec, &normal);
    let len_sqr = dot3(&vec, &vec);
    if len_sqr >= MINVAL * MINVAL {
        let scl = s2[0] / len_sqr.sqrt();
        vec[0] *= scl;
        vec[1] *= scl;
        vec[2] *= scl;
    } else {
        vec = [m2[0] * s2[0], m2[3] * s2[0], m2[6] * s2[0]];
    }
    let prjvec = dot3(&vec, &normal);
    axis = scl3(&axis, s2[1]);
    prjaxis *= s2[1];
    let mut cnt = 0;
    if dist0 + prjaxis + prjvec <= margin {
        let dist = dist0 + prjaxis + prjvec;
        let mut pos = add3(p2, &vec);
        add_to3(&mut pos, &axis);
        add_to_scl3(&mut pos, &normal, -dist * 0.5);
        con.push(PreContact { dist, pos, normal, tangent: [0.0; 3] });
        cnt += 1;
    } else {
        return 0;
    }
    if dist0 - prjaxis + prjvec <= margin {
        let dist = dist0 - prjaxis + prjvec;
        let mut pos = add3(p2, &vec);
        sub_from3(&mut pos, &axis);
        add_to_scl3(&mut pos, &normal, -dist * 0.5);
        con.push(PreContact { dist, pos, normal, tangent: [0.0; 3] });
        cnt += 1;
    }
    let prjvec1 = -prjvec * 0.5;
    if dist0 + prjaxis + prjvec1 <= margin {
        let mut vec1 = cross(&vec, &axis);
        normalize3(&mut vec1);
        vec1 = scl3(&vec1, s2[0] * 3.0f64.sqrt() / 2.0);
        let dist = dist0 + prjaxis + prjvec1;
        let mut pos = add3(p2, &vec1);
        add_to3(&mut pos, &axis);
        add_to_scl3(&mut pos, &vec, -0.5);
        add_to_scl3(&mut pos, &normal, -dist * 0.5);
        con.push(PreContact { dist, pos, normal, tangent: [0.0; 3] });
        let mut pos = sub3(p2, &vec1);
        add_to3(&mut pos, &axis);
        add_to_scl3(&mut pos, &vec, -0.5);
        add_to_scl3(&mut pos, &normal, -dist * 0.5);
        con.push(PreContact { dist, pos, normal, tangent: [0.0; 3] });
        cnt += 2;
    }
    cnt
}

pub fn plane_box(m: &Model, d: &Data, con: &mut Vec<PreContact>, g1: usize, g2: usize, margin: f64) -> usize {
    let (p1, m1, _) = geom(m, d, g1);
    let (p2, m2, s2) = geom(m, d, g2);
    let norm = [m1[2], m1[5], m1[8]];
    let dif = sub3(p2, p1);
    let dist = dot3(&dif, &norm);
    let mut cnt = 0;
    for i in 0..8 {
        let vec = [
            if i & 1 != 0 { s2[0] } else { -s2[0] },
            if i & 2 != 0 { s2[1] } else { -s2[1] },
            if i & 4 != 0 { s2[2] } else { -s2[2] },
        ];
        let mut corner = mul_mat_vec3(m2, &vec);
        let ldist = dot3(&norm, &corner);
        if dist + ldist > margin || ldist > 0.0 {
            continue;
        }
        let cd = dist + ldist;
        add_to3(&mut corner, p2);
        let v = scl3(&norm, -cd / 2.0);
        con.push(PreContact { dist: cd, pos: add3(&corner, &v), normal: norm, tangent: [0.0; 3] });
        cnt += 1;
        if cnt >= 4 {
            return 4;
        }
    }
    cnt
}

pub(crate) fn raw_sphere_sphere(con: &mut Vec<PreContact>, margin: f64, pos1: &[f64], mat1: &[f64], size1: &[f64], pos2: &[f64], mat2: &[f64], size2: &[f64]) -> usize {
    let dif = sub3(pos1, pos2);
    let cdist_sqr = dot3(&dif, &dif);
    let min_dist = margin + size1[0] + size2[0];
    if cdist_sqr > min_dist * min_dist {
        return 0;
    }
    let dist = cdist_sqr.sqrt() - size1[0] - size2[0];
    let mut normal = sub3(pos2, pos1);
    let len = normalize3(&mut normal);
    if len < MINVAL {
        let a1 = [mat1[2], mat1[5], mat1[8]];
        let a2 = [mat2[2], mat2[5], mat2[8]];
        normal = cross(&a1, &a2);
        normalize3(&mut normal);
    }
    let mut pos = scl3(&normal, size1[0] + dist / 2.0);
    add_to3(&mut pos, pos1);
    con.push(PreContact { dist, pos, normal, tangent: [0.0; 3] });
    1
}

pub fn sphere_sphere(m: &Model, d: &Data, con: &mut Vec<PreContact>, g1: usize, g2: usize, margin: f64) -> usize {
    let (p1, m1, s1) = geom(m, d, g1);
    let (p2, m2, s2) = geom(m, d, g2);
    raw_sphere_sphere(con, margin, p1, m1, s1, p2, m2, s2)
}

fn raw_sphere_capsule(con: &mut Vec<PreContact>, margin: f64, pos1: &[f64], mat1: &[f64], size1: &[f64], pos2: &[f64], mat2: &[f64], size2: &[f64]) -> usize {
    let len = size2[1];
    let axis = [mat2[2], mat2[5], mat2[8]];
    let vec = sub3(pos1, pos2);
    let x = clip(dot3(&axis, &vec), -len, len);
    let mut v = scl3(&axis, x);
    add_to3(&mut v, pos2);
    raw_sphere_sphere(con, margin, pos1, mat1, size1, &v, mat2, size2)
}

pub fn sphere_capsule(m: &Model, d: &Data, con: &mut Vec<PreContact>, g1: usize, g2: usize, margin: f64) -> usize {
    let (p1, m1, s1) = geom(m, d, g1);
    let (p2, m2, s2) = geom(m, d, g2);
    raw_sphere_capsule(con, margin, p1, m1, s1, p2, m2, s2)
}

pub fn sphere_cylinder(m: &Model, d: &Data, con: &mut Vec<PreContact>, g1: usize, g2: usize, margin: f64) -> usize {
    let (p1, m1, s1) = geom(m, d, g1);
    let (p2, m2, s2) = geom(m, d, g2);
    let radius = s2[0];
    let height = s2[1];
    let axis = [m2[2], m2[5], m2[8]];
    let mut vec = sub3(p1, p2);
    let x = dot3(&axis, &vec);
    let mut a_proj = scl3(&axis, x);
    let mut p_proj = sub3(&vec, &a_proj);
    let p_proj_sqr = dot3(&p_proj, &p_proj);
    let mut side = x.abs() < height;
    let mut cap = p_proj_sqr < radius * radius;
    if side && cap {
        let dist_cap = height - x.abs();
        let dist_radius = radius - p_proj_sqr.sqrt();
        if dist_cap < dist_radius {
            side = false;
        } else {
            cap = false;
        }
    }
    if side {
        add_to3(&mut a_proj, p2);
        return raw_sphere_sphere(con, margin, p1, m1, s1, &a_proj, m2, s2);
    }
    if cap {
        let flip = [-m2[0], m2[1], -m2[2], -m2[3], m2[4], -m2[5], -m2[6], m2[7], -m2[8]];
        let (pos_cap, mat_cap): ([f64; 3], &[f64]) = if x > 0.0 { (add_scl3(p2, &axis, height), m2) } else { (add_scl3(p2, &axis, -height), &flip) };
        let start = con.len();
        let n = raw_plane_sphere(con, margin, &pos_cap, mat_cap, p1, s1);
        if n > 0 {
            con[start].normal = scl3(&con[start].normal, -1.0);
        }
        return n;
    }
    p_proj = scl3(&p_proj, s2[0] / p_proj_sqr.sqrt());
    vec = scl3(&axis, if x > 0.0 { height } else { -height });
    add_to3(&mut vec, &p_proj);
    add_to3(&mut vec, p2);
    raw_sphere_sphere(con, margin, p1, m1, s1, &vec, m2, &[0.0])
}

/// mjc_segWeights: 두 선분의 가장 가까운 점 무게 (평행이면 2 쌍)
pub fn seg_weights(w: &mut [f64; 4], a: &[f64], b: &[f64], c: &[f64], dd: &[f64]) -> usize {
    let sin2 = 1e-8;
    let ab = sub3(b, a);
    let cd = sub3(dd, c);
    let ca = sub3(a, c);
    let dot1 = dot3(&ab, &ab);
    let dot2 = dot3(&cd, &cd);
    let dot3_ = dot3(&cd, &ca);
    let dot4 = dot3(&ab, &ca);
    let dot5 = dot3(&ab, &cd);
    if dot1 <= MINVAL && dot2 <= MINVAL {
        w[0] = 0.0;
        w[1] = 0.0;
        return 1;
    }
    if dot1 <= MINVAL {
        w[0] = 0.0;
        w[1] = clip(dot3_ / dot2, 0.0, 1.0);
        return 1;
    }
    if dot2 <= MINVAL {
        w[0] = clip(-dot4 / dot1, 0.0, 1.0);
        w[1] = 0.0;
        return 1;
    }
    let s0 = -dot4 / dot1;
    let s1 = (dot5 - dot4) / dot1;
    let cr = cross(&ab, &cd);
    let det = dot3(&cr, &cr);
    let clamp = |w: &mut [f64], s: f64, t: f64| {
        if t < 0.0 {
            w[0] = clip(s0, 0.0, 1.0);
            w[1] = 0.0;
        } else if t > 1.0 {
            w[0] = clip(s1, 0.0, 1.0);
            w[1] = 1.0;
        } else {
            w[0] = s;
            w[1] = t;
        }
    };
    if det > sin2 * dot1 * dot2 {
        let cca = cross(&cd, &ca);
        let s = clip(dot3(&cr, &cca) / det, 0.0, 1.0);
        clamp(&mut w[0..2], s, (dot5 * s + dot3_) / dot2);
        return 1;
    }
    clamp(&mut w[0..2], 0.0, dot3_ / dot2);
    clamp(&mut w[2..4], 1.0, (dot5 + dot3_) / dot2);
    2
}

pub fn capsule_capsule(m: &Model, d: &Data, con: &mut Vec<PreContact>, g1: usize, g2: usize, margin: f64) -> usize {
    let (pos1, mat1, size1) = geom(m, d, g1);
    let (pos2, mat2, size2) = geom(m, d, g2);
    let a1 = [mat1[2] * size1[1], mat1[5] * size1[1], mat1[8] * size1[1]];
    let a2 = [mat2[2] * size2[1], mat2[5] * size2[1], mat2[8] * size2[1]];
    let p1 = sub3(pos1, &a1);
    let p2 = add3(pos1, &a1);
    let q1 = sub3(pos2, &a2);
    let q2 = add3(pos2, &a2);
    let mut w = [0.0; 4];
    let n = seg_weights(&mut w, &p1, &p2, &q1, &q2);
    let mut ncon = 0;
    for i in 0..n {
        let mut v1 = [0.0; 3];
        let mut v2 = [0.0; 3];
        for k in 0..3 {
            v1[k] = p1[k] + w[2 * i] * (p2[k] - p1[k]);
            v2[k] = q1[k] + w[2 * i + 1] * (q2[k] - q1[k]);
        }
        ncon += raw_sphere_sphere(con, margin, &v1, mat1, size1, &v2, mat2, size2);
    }
    ncon
}
