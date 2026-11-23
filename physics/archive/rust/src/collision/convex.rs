//! 볼록 충돌 (MuJoCo engine_collision_convex.c): 지지 함수, mjc_Convex (nativeccd GJK/EPA + 다점),
//! mjc_PlaneConvex (평면-메시: 가장 깊은 꼭짓점 + 그 다각형 면을 4점으로).

use super::gjk::{self, CcdConfig, CcdStatus};
use super::PreContact;
use crate::data::Data;
use crate::math::*;
use crate::model::*;
use crate::spec::*;

const HILLCLIMB_MIN: i32 = 10;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Support {
    Sphere,
    Capsule,
    Ellipsoid,
    Cylinder,
    Box,
    Mesh,
    Hill,
    Point,
    Line,
    None,
}

/// 메시 자료 (모델 배열의 조각)
#[derive(Clone, Copy)]
pub struct MeshRef<'a> {
    pub nvert: usize,
    pub polynum: i32,
    pub vert: &'a [f32],
    pub mpolymapadr: &'a [i32],
    pub mpolymapnum: &'a [i32],
    pub polymap: &'a [i32],
    pub polyvertadr: &'a [i32],
    pub polyvertnum: &'a [i32],
    pub polyvert: &'a [i32],
    pub polynormal: &'a [f64],
    pub graph: Option<&'a [i32]>,
    pub extrema: &'a [i32],
}

/// mjCCDObj
#[derive(Clone)]
pub struct CcdObj<'a> {
    pub geom: i32,
    pub geom_type: i32,
    pub size: [f64; 4],
    pub pos: [f64; 3],
    pub mat: [f64; 9],
    pub vertindex: i32,
    pub meshindex: i32,
    pub margin: f64,
    pub suppvert: [f64; 12],
    pub suppind: [i32; 4],
    pub nsupp: i32,
    pub mesh: Option<MeshRef<'a>>,
    pub support: Support,
}

impl<'a> CcdObj<'a> {
    /// mjc_initCCDObj
    pub fn new(m: &'a Model, d: &Data, g: usize, margin: f64) -> CcdObj<'a> {
        let gt = m.geom_type[g];
        let s = &m.geom_size[3 * g..];
        let mut o = CcdObj {
            geom: g as i32,
            geom_type: gt,
            size: [s[0], s[1], s[2], 0.0],
            pos: v3(&d.geom_xpos[3 * g..]),
            mat: m9(&d.geom_xmat[9 * g..]),
            vertindex: -1,
            meshindex: -1,
            margin,
            suppvert: [0.0; 12],
            suppind: [0; 4],
            nsupp: 0,
            mesh: None,
            support: Support::None,
        };
        o.support = match gt {
            GEOM_ELLIPSOID => Support::Ellipsoid,
            GEOM_SPHERE => Support::Sphere,
            GEOM_CAPSULE => Support::Capsule,
            GEOM_CYLINDER => Support::Cylinder,
            GEOM_BOX => Support::Box,
            GEOM_MESH => {
                let id = m.geom_dataid[g];
                if id < 0 {
                    Support::None
                } else {
                    let id = id as usize;
                    let va = m.mesh_vertadr[id] as usize;
                    let nv = m.mesh_vertnum[id] as usize;
                    let pa = m.mesh_polyadr[id] as usize;
                    let ga = m.mesh_graphadr[id];
                    let hill = ga >= 0 && m.mesh_vertnum[id] >= HILLCLIMB_MIN;
                    o.mesh = Some(MeshRef {
                        nvert: nv,
                        polynum: m.mesh_polynum[id],
                        vert: &m.mesh_vert[3 * va..3 * (va + nv)],
                        mpolymapadr: &m.mesh_polymapadr[va..va + nv],
                        mpolymapnum: &m.mesh_polymapnum[va..va + nv],
                        polymap: &m.mesh_polymap,
                        polyvertadr: &m.mesh_polyvertadr[pa..],
                        polyvertnum: &m.mesh_polyvertnum[pa..],
                        polyvert: &m.mesh_polyvert,
                        polynormal: &m.mesh_polynormal[3 * pa..],
                        graph: if hill { Some(&m.mesh_graph[ga as usize..]) } else { None },
                        extrema: &m.mesh_extrema[27 * id..27 * id + 27],
                    });
                    if hill { Support::Hill } else { Support::Mesh }
                }
            }
            _ => Support::None,
        };
        o
    }

    /// mjc_center
    pub fn center(&self) -> [f64; 3] {
        self.pos
    }

    /// 지지점 (geom 지지 함수, margin 제외)
    pub fn support(&mut self, dir: &[f64; 3]) -> [f64; 3] {
        let mat = self.mat;
        let pos = self.pos;
        let ltg = |l: &[f64; 3]| -> [f64; 3] {
            [
                mat[0] * l[0] + mat[1] * l[1] + mat[2] * l[2] + pos[0],
                mat[3] * l[0] + mat[4] * l[1] + mat[5] * l[2] + pos[1],
                mat[6] * l[0] + mat[7] * l[1] + mat[8] * l[2] + pos[2],
            ]
        };
        let ld = || -> [f64; 3] {
            [
                mat[0] * dir[0] + mat[3] * dir[1] + mat[6] * dir[2],
                mat[1] * dir[0] + mat[4] * dir[1] + mat[7] * dir[2],
                mat[2] * dir[0] + mat[5] * dir[1] + mat[8] * dir[2],
            ]
        };
        match self.support {
            Support::Point => pos,
            Support::Sphere => {
                let r = self.size[0];
                [r * dir[0] + pos[0], r * dir[1] + pos[1], r * dir[2] + pos[2]]
            }
            Support::Line => {
                let dot = mat[2] * dir[0] + mat[5] * dir[1] + mat[8] * dir[2];
                let scl = if dot >= 0.0 { self.size[1] } else { -self.size[1] };
                [mat[2] * scl + pos[0], mat[5] * scl + pos[1], mat[8] * scl + pos[2]]
            }
            Support::Capsule => {
                let l = ld();
                let r = self.size[0];
                let mut s = [l[0] * r, l[1] * r, l[2] * r];
                s[2] += if l[2] >= 0.0 { self.size[1] } else { -self.size[1] };
                ltg(&s)
            }
            Support::Ellipsoid => {
                let l = ld();
                let sz = self.size;
                let mut s = [l[0] * sz[0], l[1] * sz[1], l[2] * sz[2]];
                let n2 = s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
                if n2 < MINVAL * MINVAL {
                    return [mat[0] * sz[0] + pos[0], mat[3] * sz[0] + pos[1], mat[6] * sz[0] + pos[2]];
                }
                let inv = 1.0 / n2.sqrt();
                s[0] *= inv * sz[0];
                s[1] *= inv * sz[1];
                s[2] *= inv * sz[2];
                ltg(&s)
            }
            Support::Cylinder => {
                let l = ld();
                let n2 = l[0] * l[0] + l[1] * l[1];
                let scl = if n2 >= MINVAL * MINVAL { self.size[0] / n2.sqrt() } else { 0.0 };
                let s = [scl * l[0], scl * l[1], if l[2] >= 0.0 { self.size[1] } else { -self.size[1] }];
                self.vertindex = if l[2] >= 0.0 { 0 } else { 1 };
                ltg(&s)
            }
            Support::Box => {
                let l = ld();
                let sz = self.size;
                let s = [
                    if l[0] >= 0.0 { sz[0] } else { -sz[0] },
                    if l[1] >= 0.0 { sz[1] } else { -sz[1] },
                    if l[2] >= 0.0 { sz[2] } else { -sz[2] },
                ];
                self.vertindex = (s[0] > 0.0) as i32 | ((s[1] > 0.0) as i32) << 1 | ((s[2] > 0.0) as i32) << 2;
                ltg(&s)
            }
            Support::Mesh => {
                let me = self.mesh.unwrap();
                let l = ld();
                let vt = me.vert;
                let dot3f = |i: usize| l[0] * vt[3 * i] as f64 + l[1] * vt[3 * i + 1] as f64 + l[2] * vt[3 * i + 2] as f64;
                let mut max = -(f32::MAX as f64);
                let mut imax = 0usize;
                if self.vertindex >= 0 {
                    imax = self.vertindex as usize;
                    max = dot3f(imax);
                }
                for i in 0..me.nvert {
                    let v = dot3f(i);
                    if v > max {
                        max = v;
                        imax = i;
                    }
                }
                self.vertindex = imax as i32;
                let s = [vt[3 * imax] as f64, vt[3 * imax + 1] as f64, vt[3 * imax + 2] as f64];
                ltg(&s)
            }
            Support::Hill => {
                let me = self.mesh.unwrap();
                let g = me.graph.unwrap();
                let nv = g[0] as usize;
                let edgeadr = &g[2..2 + nv];
                let gid = &g[2 + nv..2 + 2 * nv];
                let eloc = &g[2 + 2 * nv..];
                let vt = me.vert;
                let l = ld();
                let dot3f = |i: usize| l[0] * vt[3 * i] as f64 + l[1] * vt[3 * i + 1] as f64 + l[2] * vt[3 * i + 2] as f64;
                let cx = (l[0] > 0.4) as usize + 1 - (l[0] < -0.4) as usize;
                let cy = (l[1] > 0.4) as usize + 1 - (l[1] < -0.4) as usize;
                let cz = (l[2] > 0.4) as usize + 1 - (l[2] < -0.4) as usize;
                let grid = me.extrema[cx * 9 + cy * 3 + cz] as usize;
                let mut imax = if self.meshindex >= 0 {
                    let cached = dot3f(gid[self.meshindex as usize] as usize);
                    let seed = dot3f(gid[grid] as usize);
                    if seed > cached { grid } else { self.meshindex as usize }
                } else {
                    grid
                };
                let mut max = dot3f(gid[imax] as usize);
                let mut prev = usize::MAX;
                while imax != prev {
                    prev = imax;
                    let mut i = edgeadr[imax] as usize;
                    loop {
                        let sub = eloc[i];
                        if sub < 0 {
                            break;
                        }
                        let v = dot3f(gid[sub as usize] as usize);
                        if v > max {
                            max = v;
                            imax = sub as usize;
                        }
                        i += 1;
                    }
                }
                self.meshindex = imax as i32;
                let gi = gid[imax] as usize;
                self.vertindex = gi as i32;
                let s = [vt[3 * gi] as f64, vt[3 * gi + 1] as f64, vt[3 * gi + 2] as f64];
                ltg(&s)
            }
            Support::None => [0.0; 3],
        }
    }
}

/// mjc_penetration (nativeccd)
fn penetration(m: &Model, o1: &mut CcdObj, o2: &mut CcdObj, con: &mut Vec<PreContact>, nconmax: usize, margin: f64) -> usize {
    let cfg = CcdConfig {
        max_iterations: m.opt.ccd_iterations,
        tolerance: m.opt.ccd_tolerance,
        max_contacts: nconmax as i32,
        dist_cutoff: 0.0,
        npolygonmax: m.npolygonmax as i32,
        nmeshdegmax: m.nmeshdegmax as i32,
        has_buffer: true,
    };
    let mut st = CcdStatus::default();
    let dist = gjk::ccd(&cfg, &mut st, o1, o2);
    if dist < 0.0 {
        for i in 0..st.nx {
            let x1 = &st.x1[3 * i..3 * i + 3];
            let x2 = &st.x2[3 * i..3 * i + 3];
            let mut pos = add3(x1, x2);
            pos = scl3(&pos, 0.5);
            let mut normal = sub3(x1, x2);
            normalize3(&mut normal);
            con.push(PreContact { dist: margin + st.dist[i], pos, normal, tangent: [0.0; 3] });
        }
        return st.nx;
    }
    0
}

fn rotate_frame(origin: &[f64], rot: &[f64; 9], xmat: &mut [f64; 9], xpos: &mut [f64; 3]) {
    *xmat = mul_mat_mat3(rot, xmat);
    let rel = sub3(origin, xpos);
    let mut v = mul_mat_vec3(rot, &rel);
    sub_from3(&mut v, &rel);
    sub_from3(xpos, &v);
}

fn max_contacts(m: &Model, t1: i32, t2: i32) -> usize {
    if t1 == GEOM_BOX && t2 == GEOM_BOX {
        return 8;
    }
    if m.disabled(DSBL_MULTICCD) {
        return 1;
    }
    let f1 = t1 == GEOM_BOX || t1 == GEOM_MESH || t1 == GEOM_CYLINDER;
    let f2 = t2 == GEOM_BOX || t2 == GEOM_MESH || t2 == GEOM_CYLINDER;
    let e1 = t1 == GEOM_CAPSULE;
    let e2 = t2 == GEOM_CAPSULE;
    if f1 && f2 {
        return 4;
    }
    if (e1 && f2) || (f1 && e2) || (e1 && e2) {
        return 2;
    }
    1
}

/// mjc_Convex
pub fn convex(m: &Model, d: &Data, con: &mut Vec<PreContact>, g1: usize, g2: usize, margin: f64) -> usize {
    let mut o1 = CcdObj::new(m, d, g1, margin);
    let mut o2 = CcdObj::new(m, d, g2, margin);
    let maxc = max_contacts(m, o1.geom_type, o2.geom_type);
    let ell1 = o1.geom_type == GEOM_ELLIPSOID || o1.geom_type == GEOM_SPHERE;
    let ell2 = o2.geom_type == GEOM_ELLIPSOID || o2.geom_type == GEOM_SPHERE;
    let start = con.len();
    let mut ncon = penetration(m, &mut o1, &mut o2, con, maxc, margin);
    if maxc > 1 || ell1 || ell2 {
        return ncon;
    }
    if ncon == 1 && !m.disabled(DSBL_MULTICCD) {
        let tolerance = 1e-3 * mju_min(m.geom_rbound[g1], m.geom_rbound[g2]);
        let mut frame = [0.0; 9];
        frame[..3].copy_from_slice(&con[start].normal);
        make_frame(&mut frame);
        let axes = [v3(&frame[3..6]), v3(&frame[6..9])];
        let angles = [-1e-3, 1e-3];
        for axis in &axes {
            for &angle in &angles {
                let q = axis_angle2quat(axis, angle);
                let rot = quat2mat(&q);
                let p0 = con[start].pos;
                rotate_frame(&p0, &rot, &mut o1.mat, &mut o1.pos);
                let inv = transpose3(&rot);
                rotate_frame(&p0, &inv, &mut o2.mat, &mut o2.pos);
                let n = penetration(m, &mut o1, &mut o2, con, 1, margin);
                if n > 0 {
                    let last = con[con.len() - 1].pos;
                    let distinct = con[start..con.len() - 1].iter().all(|c| dist3(&c.pos, &last) > tolerance);
                    if distinct {
                        let d0 = con[start].dist;
                        let l = con.len() - 1;
                        con[l].dist = d0;
                        ncon += 1;
                    } else {
                        con.pop();
                    }
                }
                o1.pos = v3(&d.geom_xpos[3 * g1..]);
                o1.mat = m9(&d.geom_xmat[9 * g1..]);
                o2.pos = v3(&d.geom_xpos[3 * g2..]);
                o2.mat = m9(&d.geom_xmat[9 * g2..]);
            }
        }
    }
    ncon
}

fn area4f(hull: &[f32], idx: &[i32], a: usize, b: usize, c: usize, dd: usize) -> f64 {
    let p = |k: usize| [hull[3 * idx[k] as usize] as f64, hull[3 * idx[k] as usize + 1] as f64, hull[3 * idx[k] as usize + 2] as f64];
    let ca = sub3(&p(a), &p(c));
    let db = sub3(&p(b), &p(dd));
    let cr = cross(&ca, &db);
    0.5 * norm3(&cr)
}

fn hull4f(res: &mut [usize; 4], hull: &[f32], idx: &[i32], n: usize, a: usize) -> usize {
    let (mut b, mut c, mut dd) = ((a + 1) % n, (a + 2) % n, (a + 3) % n);
    *res = [a, b, c, dd];
    if n <= 4 {
        return n;
    }
    let mut mm = area4f(hull, idx, a, b, c, dd);
    loop {
        let dn = (dd + 1) % n;
        let mn = area4f(hull, idx, a, b, c, dn);
        if mn <= mm {
            break;
        }
        dd = dn;
        mm = mn;
        *res = [a, b, c, dd];
        loop {
            let cn = (c + 1) % n;
            let mn = area4f(hull, idx, a, b, cn, dd);
            if mn <= mm {
                break;
            }
            c = cn;
            mm = mn;
            *res = [a, b, c, dd];
        }
        loop {
            let bn = (b + 1) % n;
            let mn = area4f(hull, idx, a, bn, c, dd);
            if mn <= mm {
                break;
            }
            b = bn;
            mm = mn;
            *res = [a, b, c, dd];
        }
    }
    4
}

/// mjc_PlaneConvex
pub fn plane_convex(m: &Model, d: &Data, con: &mut Vec<PreContact>, g1: usize, g2: usize, margin: f64) -> usize {
    let pos1 = &d.geom_xpos[3 * g1..3 * g1 + 3];
    let mat1 = &d.geom_xmat[9 * g1..9 * g1 + 9];
    let pos2 = v3(&d.geom_xpos[3 * g2..]);
    let mat2 = m9(&d.geom_xmat[9 * g2..]);
    let normal = [mat1[2], mat1[5], mat1[8]];
    let mut obj = CcdObj::new(m, d, g2, 0.0);
    let dir = [-mat1[2], -mat1[5], -mat1[8]];
    let v = obj.support(&dir);
    let diff = sub3(&v, pos1);
    let dist = dot3(&normal, &diff);
    if dist > margin {
        return 0;
    }
    let mut p = v;
    add_to_scl3(&mut p, &normal, -0.5 * dist);
    con.push(PreContact { dist, pos: p, normal, tangent: [0.0; 3] });
    let did = m.geom_dataid[g2];
    if did == -1 || obj.mesh.map(|x| x.polynum).unwrap_or(0) == 0 || obj.vertindex < 0 {
        return 1;
    }
    let did = did as usize;
    let vertadr = m.mesh_vertadr[did] as usize;
    let polyadr = m.mesh_polyadr[did] as usize;
    let pmadr = m.mesh_polymapadr[vertadr + obj.vertindex as usize] as usize;
    let pmnum = m.mesh_polymapnum[vertadr + obj.vertindex as usize] as usize;
    let mut best_poly = -1i32;
    let mut best_dot = 1.0;
    let ln = mul_mat_t_vec3(&mat2, &normal);
    for i in 0..pmnum {
        let idx = m.mesh_polymap[pmadr + i] as usize;
        let pn = &m.mesh_polynormal[3 * (polyadr + idx)..];
        let nd = pn[0] * ln[0] + pn[1] * ln[1] + pn[2] * ln[2];
        if nd < best_dot {
            best_dot = nd;
            best_poly = idx as i32;
        }
    }
    if best_poly < 0 {
        return 1;
    }
    let fva = m.mesh_polyvertadr[polyadr + best_poly as usize] as usize;
    let fvn = m.mesh_polyvertnum[polyadr + best_poly as usize] as usize;
    let vd = &m.mesh_vert[3 * vertadr..];
    let fpv = &m.mesh_polyvert[fva..fva + fvn];
    let mut a = 0;
    for i in 0..fvn {
        if fpv[i] == obj.vertindex {
            a = i;
            break;
        }
    }
    let mut ind = [0usize; 4];
    let n = hull4f(&mut ind, vd, fpv, fvn, a);
    let mut ncon = 1;
    for i in 1..n {
        let k = fpv[ind[i]] as usize;
        let lv = [vd[3 * k] as f64, vd[3 * k + 1] as f64, vd[3 * k + 2] as f64];
        let mut pnt = mul_mat_vec3(&mat2, &lv);
        add_to3(&mut pnt, &pos2);
        let df = sub3(&pnt, pos1);
        let vdist = dot3(&normal, &df);
        let df2 = sub3(&pnt, &pos2);
        if vdist > margin || dot3(&normal, &df2) > 0.0 {
            continue;
        }
        let mut p = pnt;
        add_to_scl3(&mut p, &normal, -0.5 * vdist);
        con.push(PreContact { dist: vdist, pos: p, normal, tangent: [0.0; 3] });
        ncon += 1;
    }
    ncon
}
