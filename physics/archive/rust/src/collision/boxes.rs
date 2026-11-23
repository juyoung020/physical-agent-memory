//! 상자 충돌 (MuJoCo engine_collision_box.c): 구-상자, 캡슐-상자, 상자-상자.

use super::PreContact;
use crate::data::Data;
use crate::math::*;
use crate::model::Model;

fn geom<'a>(m: &'a Model, d: &'a Data, g: usize) -> (&'a [f64], &'a [f64], &'a [f64]) {
    (&d.geom_xpos[3 * g..3 * g + 3], &d.geom_xmat[9 * g..9 * g + 9], &m.geom_size[3 * g..3 * g + 3])
}

pub(crate) fn raw_sphere_box(con: &mut Vec<PreContact>, margin: f64, pos1: &[f64], size1: &[f64], pos2: &[f64], mat2: &[f64], size2: &[f64]) -> usize {
    let tmp = sub3(pos1, pos2);
    let center = mul_mat_t_vec3(mat2, &tmp);
    let mut clamped = center;
    for i in 0..3 {
        if size2[i] > 0.0 {
            clamped[i] = clip(clamped[i], -size2[i], size2[i]);
        }
    }
    let mut deepest = center;
    let mut t = sub3(&clamped, &center);
    let mut dist = normalize3(&mut t);
    if dist - size1[0] > margin {
        return 0;
    }
    let pos;
    let normal;
    if dist <= MINVAL {
        let mut closest = (size2[0] + size2[1] + size2[2]) * 2.0;
        let mut k = 0;
        for i in 0..6 {
            let v = ((if i % 2 != 0 { 1.0 } else { -1.0 }) * size2[i / 2] - center[i / 2]).abs();
            if closest > v {
                closest = v;
                k = i;
            }
        }
        let mut nearest = [0.0; 3];
        nearest[k / 2] = if k % 2 != 0 { -1.0 } else { 1.0 };
        let mut p = center;
        add_to_scl3(&mut p, &nearest, (size1[0] - closest) / 2.0);
        pos = p;
        normal = mul_mat_vec3(mat2, &nearest);
        dist = -closest;
    } else {
        add_to_scl3(&mut deepest, &t, size1[0]);
        let mut p = [0.0; 3];
        add_to_scl3(&mut p, &clamped, 0.5);
        add_to_scl3(&mut p, &deepest, 0.5);
        pos = p;
        normal = mul_mat_vec3(mat2, &t);
    }
    let tt = mul_mat_vec3(mat2, &pos);
    con.push(PreContact { dist: dist - size1[0], pos: add3(&tt, pos2), normal, tangent: [0.0; 3] });
    1
}

pub fn sphere_box(m: &Model, d: &Data, con: &mut Vec<PreContact>, g1: usize, g2: usize, margin: f64) -> usize {
    let (p1, _, s1) = geom(m, d, g1);
    let (p2, m2, s2) = geom(m, d, g2);
    raw_sphere_box(con, margin, p1, s1, p2, m2, s2)
}

/// mjraw_CapsuleBox (C 코드의 분기를 그대로)
pub fn capsule_box(m: &Model, d: &Data, con: &mut Vec<PreContact>, g1: usize, g2: usize, margin: f64) -> usize {
    let (pos1, mat1, size1) = geom(m, d, g1);
    let (pos2, mat2, size2) = geom(m, d, g2);
    let halflength = size1[1];
    let mut secondpos = -4.0;
    let t = sub3(pos1, pos2);
    let pos = mul_mat_t_vec3(mat2, &t);
    let ax = [mat1[2], mat1[5], mat1[8]];
    let axis = mul_mat_t_vec3(mat2, &ax);
    let halfaxis = scl3(&axis, halflength);
    let mut axisdir = 0;
    if halfaxis[0] > 0.0 {
        axisdir += 1;
    }
    if halfaxis[1] > 0.0 {
        axisdir += 2;
    }
    if halfaxis[2] > 0.0 {
        axisdir += 4;
    }
    let mut bestdistmax = margin + 2.0 * (size1[0] + halflength + size2[0] + size2[1] + size2[2]);
    bestdistmax *= bestdistmax;
    let mut bestdist = bestdistmax;
    let mut bestsegmentpos = 0.0;
    let mut cltype = -4i32;
    let mut clface = 0i32;
    let mut clcorner = 0i32;
    let mut cledge = 0usize;
    let mut bestboxpos = 0.0;

    let mut i = -1i32;
    while i <= 1 {
        let mut tmp1 = pos;
        add_to_scl3(&mut tmp1, &halfaxis, i as f64);
        let tmp2 = tmp1;
        let mut c1 = 0;
        let mut c2 = -1i32;
        for j in 0..3 {
            if tmp1[j] < -size2[j] {
                c1 += 1;
                c2 = j as i32;
                tmp1[j] = -size2[j];
            } else if tmp1[j] > size2[j] {
                c1 += 1;
                c2 = j as i32;
                tmp1[j] = size2[j];
            }
        }
        if c1 <= 1 {
            sub_from3(&mut tmp1, &tmp2);
            let dist = dot3(&tmp1, &tmp1);
            if dist < bestdist {
                bestdist = dist;
                bestsegmentpos = i as f64;
                cltype = -2 + i;
                clface = c2;
            }
        }
        i += 2;
    }

    for j in 0..3usize {
        for i in 0..8i32 {
            if (i & (1 << j)) != 0 {
                continue;
            }
            let mut tmp3 = [
                (if i & 1 != 0 { 1.0 } else { -1.0 }) * size2[0],
                (if i & 2 != 0 { 1.0 } else { -1.0 }) * size2[1],
                (if i & 4 != 0 { 1.0 } else { -1.0 }) * size2[2],
            ];
            tmp3[j] = 0.0;
            let dif = sub3(&tmp3, &pos);
            let ma = size2[j] * size2[j];
            let mb = -size2[j] * halfaxis[j];
            let mc = size1[1] * size1[1];
            let u = -size2[j] * dif[j];
            let v = dot3(&halfaxis, &dif);
            let det = ma * mc - mb * mb;
            if det.abs() < MINVAL {
                continue;
            }
            let idet = 1.0 / det;
            let mut x1 = (mc * u - mb * v) * idet;
            let mut x2 = (ma * v - mb * u) * idet;
            let mut s1 = 1;
            let mut s2 = 1;
            if x1 > 1.0 {
                x1 = 1.0;
                s1 = 2;
                x2 = (v - mb) * (1.0 / mc);
            } else if x1 < -1.0 {
                x1 = -1.0;
                s1 = 0;
                x2 = (v + mb) * (1.0 / mc);
            }
            if x2 > 1.0 {
                x2 = 1.0;
                s2 = 2;
                x1 = (u - mb) * (1.0 / ma);
                if x1 > 1.0 {
                    x1 = 1.0;
                    s1 = 2;
                } else if x1 < -1.0 {
                    x1 = -1.0;
                    s1 = 0;
                }
            } else if x2 < -1.0 {
                x2 = -1.0;
                s2 = 0;
                x1 = (u + mb) * (1.0 / ma);
                if x1 > 1.0 {
                    x1 = 1.0;
                    s1 = 2;
                } else if x1 < -1.0 {
                    x1 = -1.0;
                    s1 = 0;
                }
            }
            let mut dif = sub3(&tmp3, &pos);
            add_to_scl3(&mut dif, &halfaxis, -x2);
            dif[j] += size2[j] * x1;
            let dd = dot3(&dif, &dif);
            let c1 = s1 * 3 + s2;
            if dd < bestdist - MINVAL {
                bestdist = dd;
                bestsegmentpos = x2;
                bestboxpos = x1;
                let c2 = c1 / 6;
                clcorner = i + (1 << j) * c2;
                cledge = j;
                cltype = c1;
            }
        }
    }
    let _ = bestdist;

    if cltype == -4 {
        return 0;
    }

    'skip: {
        if cltype >= 0 && cltype / 3 != 1 {
            let mut c1 = axisdir ^ clcorner;
            if c1 == 0 || c1 == 7 {
                break 'skip;
            }
            let (mut mul, mut de, mut dp) = (0.0, 0.0, 0.0);
            if c1 == 1 || c1 == 2 || c1 == 4 {
                mul = 1.0;
                de = 1.0 - bestsegmentpos;
                dp = 1.0 + bestsegmentpos;
            }
            if c1 == 3 || c1 == 5 || c1 == 6 {
                mul = -1.0;
                c1 = 7 - c1;
                dp = 1.0 - bestsegmentpos;
                de = 1.0 + bestsegmentpos;
            }
            let (ax_, ax1, ax2) = match c1 {
                1 => (0, 1, 2),
                2 => (1, 2, 0),
                _ => (2, 0, 1),
            };
            if axis[ax_] * axis[ax_] > 0.5 {
                secondpos = de;
                let e1 = 2.0 * size2[ax_] / halfaxis[ax_].abs();
                if e1 < secondpos {
                    secondpos = e1;
                }
                secondpos *= mul;
            } else {
                secondpos = dp;
                let e1 = 2.0 * size2[ax1] / halfaxis[ax1].abs();
                if e1 < secondpos {
                    secondpos = e1;
                }
                let e1 = 2.0 * size2[ax2] / halfaxis[ax2].abs();
                if e1 < secondpos {
                    secondpos = e1;
                }
                secondpos *= -mul;
            }
        } else if cltype >= 0 && cltype / 3 == 1 {
            let mut c1 = axisdir ^ clcorner;
            c1 &= 7 - (1 << cledge);
            if c1 != 1 && c1 != 2 && c1 != 4 {
                break 'skip;
            }
            let (mut ax1, mut ax2) = match cledge {
                0 => (1usize, 2usize),
                1 => (2, 0),
                _ => (0, 1),
            };
            let ax_ = cledge;
            if axis[ax1].abs() > axis[ax2].abs() {
                ax1 = ax2;
            }
            ax2 = 3 - ax_ - ax1;
            let mul;
            if c1 & (1 << ax2) != 0 {
                mul = 1.0;
                secondpos = 1.0 - bestsegmentpos;
            } else {
                mul = -1.0;
                secondpos = 1.0 + bestsegmentpos;
            }
            let e1 = 2.0 * size2[ax2] / halfaxis[ax2].abs();
            if e1 < secondpos {
                secondpos = e1;
            }
            let e2 = if ((axisdir & (1 << ax_)) != 0) == ((c1 & (1 << ax2)) != 0) { 1.0 - bestboxpos } else { 1.0 + bestboxpos };
            let e1 = size2[ax_] * e2 / halfaxis[ax_].abs();
            if e1 < secondpos {
                secondpos = e1;
            }
            secondpos *= mul;
        } else if cltype < 0 {
            if clface == -1 {
                break 'skip;
            }
            let mul = if cltype == -3 { 1.0 } else { -1.0 };
            secondpos = 2.0;
            let mut tmp1 = pos;
            add_to_scl3(&mut tmp1, &halfaxis, -mul);
            for i in 0..3 {
                if i as i32 != clface {
                    let e1 = (size2[i] - tmp1[i]) / halfaxis[i] * mul;
                    if e1 > 0.0 && e1 < secondpos {
                        secondpos = e1;
                    }
                    let e1 = (-size2[i] - tmp1[i]) / halfaxis[i] * mul;
                    if e1 > 0.0 && e1 < secondpos {
                        secondpos = e1;
                    }
                }
            }
            secondpos *= mul;
        }
    }

    let mut tmp1 = pos;
    add_to_scl3(&mut tmp1, &halfaxis, bestsegmentpos);
    let mut tmp2 = mul_mat_vec3(mat2, &tmp1);
    add_to3(&mut tmp2, pos2);
    let mut n = raw_sphere_box(con, margin, &tmp2, size1, pos2, mat2, size2);
    if secondpos > -3.0 {
        let mut tmp1 = pos;
        add_to_scl3(&mut tmp1, &halfaxis, secondpos + bestsegmentpos);
        let mut tmp2 = mul_mat_vec3(mat2, &tmp1);
        add_to3(&mut tmp2, pos2);
        n += raw_sphere_box(con, margin, &tmp2, size1, pos2, mat2, size2);
    }
    n
}

const SEPEPS: f64 = 1e-13;
const PAREPS: f64 = 1e-16;
const SGNEPS: f64 = 1e-9;
const DUPEPS: f64 = 1e-14;
const EDGEBIAS: f64 = 1e-6;
const MAXVERT: usize = 12;

/// clipHalfPlane: 모두 안이면 그대로, 아니면 새 다각형
fn clip_half_plane(inp: &mut Vec<[f64; 3]>, coord: usize, sign: f64, limit: f64) {
    let n = inp.len();
    let d: Vec<f64> = inp.iter().map(|p| sign * p[coord] - limit).collect();
    if d.iter().all(|&x| x <= 0.0) {
        return;
    }
    let mut out = Vec::with_capacity(MAXVERT);
    for k in 0..n {
        let p = inp[k];
        let k1 = if k + 1 == n { 0 } else { k + 1 };
        let (dp, dq) = (d[k], d[k1]);
        if dp <= 0.0 && out.len() < MAXVERT {
            out.push(p);
        }
        if ((dp < 0.0 && dq > 0.0) || (dp > 0.0 && dq < 0.0)) && out.len() < MAXVERT {
            let q = inp[k1];
            let t = dp / (dp - dq);
            out.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]), p[2] + t * (q[2] - p[2])]);
        }
    }
    *inp = out;
}

pub fn box_box(m: &Model, d: &Data, con: &mut Vec<PreContact>, g1: usize, g2: usize, margin: f64) -> usize {
    let (pos1, mat1, size1) = geom(m, d, g1);
    let (pos2, mat2, size2) = geom(m, d, g2);
    let t = sub3(pos2, pos1);
    let pos21 = mul_mat_t_vec3(mat1, &t);
    let t = sub3(pos1, pos2);
    let pos12 = mul_mat_t_vec3(mat2, &t);
    let rot = mul_mat_t_mat3(mat1, mat2);
    let rotabs: [f64; 9] = rot.map(|x| x.abs());
    let septol = margin + SEPEPS * (size1[0] + size1[1] + size1[2] + size2[0] + size2[1] + size2[2]);
    let mut sep_best = -MAXVAL;
    let mut code: i32 = -1;
    for i in 0..3 {
        let r2 = rotabs[3 * i] * size2[0] + rotabs[3 * i + 1] * size2[1] + rotabs[3 * i + 2] * size2[2];
        let sep = pos21[i].abs() - size1[i] - r2;
        if sep > septol {
            return 0;
        }
        if sep > sep_best {
            sep_best = sep;
            code = i as i32;
        }
    }
    for j in 0..3 {
        let r1 = rotabs[j] * size1[0] + rotabs[3 + j] * size1[1] + rotabs[6 + j] * size1[2];
        let sep = pos12[j].abs() - size2[j] - r1;
        if sep > septol {
            return 0;
        }
        if sep > sep_best {
            sep_best = sep;
            code = 3 + j as i32;
        }
    }
    let sep_face = sep_best;
    let code_face = code;
    for i in 0..3 {
        for j in 0..3 {
            let i1 = (i + 1) % 3;
            let i2 = (i + 2) % 3;
            let mut ax1 = -rot[3 * i2 + j];
            let mut ax2 = rot[3 * i1 + j];
            let norm2 = ax1 * ax1 + ax2 * ax2;
            if norm2 < PAREPS {
                continue;
            }
            let inv = 1.0 / norm2.sqrt();
            ax1 *= inv;
            ax2 *= inv;
            let r1 = size1[i1] * ax1.abs() + size1[i2] * ax2.abs();
            let j1 = (j + 1) % 3;
            let j2 = (j + 2) % 3;
            let a21 = ax1 * rot[3 * i1 + j1] + ax2 * rot[3 * i2 + j1];
            let a22 = ax1 * rot[3 * i1 + j2] + ax2 * rot[3 * i2 + j2];
            let r2 = size2[j1] * a21.abs() + size2[j2] * a22.abs();
            let sep = (ax1 * pos21[i1] + ax2 * pos21[i2]).abs() - r1 - r2;
            if sep > septol {
                return 0;
            }
            if sep - EDGEBIAS * sep.abs() > sep_best && sep > sep_face {
                sep_best = sep;
                code = 6 + 3 * i as i32 + j as i32;
            }
        }
    }
    if code < 0 {
        return 0;
    }
    if code >= 6 {
        let i = ((code - 6) / 3) as usize;
        let j = ((code - 6) % 3) as usize;
        let i1 = (i + 1) % 3;
        let i2 = (i + 2) % 3;
        let mut axis = [0.0; 3];
        axis[i1] = -rot[3 * i2 + j];
        axis[i2] = rot[3 * i1 + j];
        normalize3(&mut axis);
        let face_dot = if code_face < 3 {
            axis[code_face as usize].abs()
        } else {
            let f = (code_face - 3) as usize;
            (axis[0] * rot[f] + axis[1] * rot[3 + f] + axis[2] * rot[6 + f]).abs()
        };
        if face_dot > 0.99 && sep_best < sep_face + 0.05 * sep_face.abs() + MINVAL {
            code = code_face;
            sep_best = sep_face;
        }
    }
    let _ = sep_best;

    if code >= 6 {
        let i = ((code - 6) / 3) as usize;
        let j = ((code - 6) % 3) as usize;
        let i1 = (i + 1) % 3;
        let i2 = (i + 2) % 3;
        let j1 = (j + 1) % 3;
        let j2 = (j + 2) % 3;
        let mut axis = [0.0; 3];
        axis[i1] = -rot[3 * i2 + j];
        axis[i2] = rot[3 * i1 + j];
        normalize3(&mut axis);
        if dot3(&axis, &pos21) < 0.0 {
            axis = [-axis[0], -axis[1], -axis[2]];
        }
        let a2 = [
            axis[0] * rot[0] + axis[1] * rot[3] + axis[2] * rot[6],
            axis[0] * rot[1] + axis[1] * rot[4] + axis[2] * rot[7],
            axis[0] * rot[2] + axis[1] * rot[5] + axis[2] * rot[8],
        ];
        let mut amb1: i32 = -1;
        let mut amb2: i32 = -1;
        if axis[i1].abs() < SGNEPS {
            amb1 = i1 as i32;
        } else if axis[i2].abs() < SGNEPS {
            amb1 = i2 as i32;
        }
        if a2[j1].abs() < SGNEPS {
            amb2 = j1 as i32;
        } else if a2[j2].abs() < SGNEPS {
            amb2 = j2 as i32;
        }
        let d2 = [rot[j], rot[3 + j], rot[6 + j]];
        let b = d2[i];
        let denom = 1.0 - b * b;
        let mut w1 = [0.0; 3];
        let mut w2 = [0.0; 3];
        let mut best_d2 = MAXVAL;
        for v1 in 0..(if amb1 >= 0 { 2 } else { 1 }) {
            for v2 in 0..(if amb2 >= 0 { 2 } else { 1 }) {
                let mut c1 = [0.0; 3];
                c1[i1] = if axis[i1] >= 0.0 { size1[i1] } else { -size1[i1] };
                c1[i2] = if axis[i2] >= 0.0 { size1[i2] } else { -size1[i2] };
                if amb1 >= 0 && v1 != 0 {
                    c1[amb1 as usize] = -c1[amb1 as usize];
                }
                let mut cc = [0.0; 3];
                cc[j1] = if a2[j1] >= 0.0 { -size2[j1] } else { size2[j1] };
                cc[j2] = if a2[j2] >= 0.0 { -size2[j2] } else { size2[j2] };
                if amb2 >= 0 && v2 != 0 {
                    cc[amb2 as usize] = -cc[amb2 as usize];
                }
                let mut c2 = mul_mat_vec3(&rot, &cc);
                add_to3(&mut c2, &pos21);
                let e = sub3(&c2, &c1);
                let d1e = e[i];
                let d2e = dot3(&d2, &e);
                let mut s = if denom < MINVAL { 0.0 } else { (d1e - b * d2e) / denom };
                s = clip(s, -size1[i], size1[i]);
                let tt = clip(b * s - d2e, -size2[j], size2[j]);
                s = clip(d1e + b * tt, -size1[i], size1[i]);
                let mut p1 = c1;
                p1[i] += s;
                let mut p2 = c2;
                add_to_scl3(&mut p2, &d2, tt);
                let gap = sub3(&p2, &p1);
                let gap2 = dot3(&gap, &gap);
                if gap2 < best_d2 {
                    best_d2 = gap2;
                    w1 = p1;
                    w2 = p2;
                }
            }
        }
        let gap = sub3(&w2, &w1);
        let dist = dot3(&gap, &axis);
        if dist > septol {
            return 0;
        }
        let mid = [0.5 * (w1[0] + w2[0]), 0.5 * (w1[1] + w2[1]), 0.5 * (w1[2] + w2[2])];
        let t = mul_mat_vec3(mat1, &mid);
        con.push(PreContact { dist, pos: add3(&t, pos1), normal: mul_mat_vec3(mat1, &axis), tangent: [0.0; 3] });
        return 1;
    }

    // 면 접촉
    let ref1 = code < 3;
    let a = if ref1 { code as usize } else { (code - 3) as usize };
    let sizeref = if ref1 { size1 } else { size2 };
    let sizeinc = if ref1 { size2 } else { size1 };
    let posref = if ref1 { pos1 } else { pos2 };
    let matref = if ref1 { mat1 } else { mat2 };
    let posoi = if ref1 { pos21 } else { pos12 };
    let rinc = if ref1 { rot } else { transpose3(&rot) };
    let sgn = if posoi[a] >= 0.0 { 1.0 } else { -1.0 };
    let mut binc = 0;
    for k in 1..3 {
        if rinc[3 * a + k].abs() > rinc[3 * a + binc].abs() {
            binc = k;
        }
    }
    let tinc = if sgn * rinc[3 * a + binc] > 0.0 { -1.0 } else { 1.0 };
    let ax = (a + 1) % 3;
    let ay = (a + 2) % 3;
    let bu = (binc + 1) % 3;
    let bv = (binc + 2) % 3;
    let mut cx = [0.0; 3];
    let mut du = [0.0; 3];
    let mut dv = [0.0; 3];
    for r in 0..3 {
        let c = if r == 0 { ax } else if r == 1 { ay } else { a };
        cx[r] = posoi[c] + tinc * sizeinc[binc] * rinc[3 * c + binc];
        du[r] = sizeinc[bu] * rinc[3 * c + bu];
        dv[r] = sizeinc[bv] * rinc[3 * c + bv];
    }
    cx[2] = sgn * cx[2] - sizeref[a];
    du[2] *= sgn;
    dv[2] *= sgn;
    const CS: [[f64; 2]; 4] = [[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]];
    let mut poly: Vec<[f64; 3]> = Vec::with_capacity(MAXVERT);
    for k in 0..4 {
        let (su, sv) = (CS[k][0], CS[k][1]);
        poly.push([cx[0] + su * du[0] + sv * dv[0], cx[1] + su * du[1] + sv * dv[1], cx[2] + su * du[2] + sv * dv[2]]);
    }
    clip_half_plane(&mut poly, 0, 1.0, sizeref[ax]);
    clip_half_plane(&mut poly, 0, -1.0, sizeref[ax]);
    clip_half_plane(&mut poly, 1, 1.0, sizeref[ay]);
    clip_half_plane(&mut poly, 1, -1.0, sizeref[ay]);
    let mut acc: Vec<[f64; 3]> = Vec::with_capacity(MAXVERT);
    let dupe2 = DUPEPS * (sizeref[ax] * sizeref[ax] + sizeref[ay] * sizeref[ay]);
    for v in &poly {
        if v[2] > margin {
            continue;
        }
        let dupe = acc.iter().any(|q| {
            let dx = q[0] - v[0];
            let dy = q[1] - v[1];
            dx * dx + dy * dy < dupe2
        });
        if !dupe {
            acc.push(*v);
        }
    }
    if acc.is_empty() {
        return 0;
    }
    let nsign = if ref1 { sgn } else { -sgn };
    let normal = [nsign * matref[a], nsign * matref[3 + a], nsign * matref[6 + a]];
    for v in &acc {
        let mut posc = [0.0; 3];
        posc[ax] = v[0];
        posc[ay] = v[1];
        posc[a] = sgn * (sizeref[a] + 0.5 * v[2]);
        let t = mul_mat_vec3(matref, &posc);
        con.push(PreContact { dist: v[2], pos: add3(&t, posref), normal, tangent: [0.0; 3] });
    }
    acc.len()
}
