//! 충돌 검출 (MuJoCo engine_collision_driver.c): 넓은 단계(SAP) → 몸체 쌍 거르기 → 중간 단계 → 좁은 단계.
//! 접촉 순서 · 매개변수는 mj_collision 과 같다.
//!
//! 중간 단계: MuJoCo 는 몸체 BVH 를 내려가며 잎(geom) 쌍을 고른 뒤 (g1, g2) 순으로 정렬한다.
//! 내부 노드 상자는 자식 상자를 감싸므로 잎 시험(경계구 + OBB)을 통과한 쌍은 내부 노드에서 걸러지지 않는다.
//! 그래서 여기서는 모든 충돌 geom 쌍에 잎 시험을 직접 하고 같은 키로 정렬한다 (같은 쌍 집합, 같은 순서).

pub mod boxes;
pub mod convex;
pub mod gjk;
pub mod primitive;

use crate::data::{Contact, Data};
use crate::math::*;
use crate::model::*;
use crate::spec::*;

pub const MINMU: f64 = 1e-5;

/// 좁은 단계 함수가 내는 접촉 (mjPreContact)
#[derive(Clone, Copy, Debug, Default)]
pub struct PreContact {
    pub dist: f64,
    pub pos: [f64; 3],
    pub normal: [f64; 3],
    pub tangent: [f64; 3],
}

/// 좁은 단계 함수 형태: (모델, 데이터, 출력, g1, g2, margin) → 접촉 수
pub type CollideFn = fn(&Model, &Data, &mut Vec<PreContact>, usize, usize, f64) -> usize;

/// mjCOLLISIONFUNC 표 (type1 <= type2)
pub fn collision_func(t1: i32, t2: i32) -> Option<CollideFn> {
    use convex::{convex, plane_convex};
    use primitive::*;
    let f: CollideFn = match (t1, t2) {
        (GEOM_PLANE, GEOM_SPHERE) => plane_sphere,
        (GEOM_PLANE, GEOM_CAPSULE) => plane_capsule,
        (GEOM_PLANE, GEOM_ELLIPSOID) => plane_convex,
        (GEOM_PLANE, GEOM_CYLINDER) => plane_cylinder,
        (GEOM_PLANE, GEOM_BOX) => plane_box,
        (GEOM_PLANE, GEOM_MESH) => plane_convex,
        (GEOM_SPHERE, GEOM_SPHERE) => sphere_sphere,
        (GEOM_SPHERE, GEOM_CAPSULE) => sphere_capsule,
        (GEOM_SPHERE, GEOM_ELLIPSOID) => convex,
        (GEOM_SPHERE, GEOM_CYLINDER) => sphere_cylinder,
        (GEOM_SPHERE, GEOM_BOX) => boxes::sphere_box,
        (GEOM_SPHERE, GEOM_MESH) => convex,
        (GEOM_CAPSULE, GEOM_CAPSULE) => capsule_capsule,
        (GEOM_CAPSULE, GEOM_ELLIPSOID) => convex,
        (GEOM_CAPSULE, GEOM_CYLINDER) => convex,
        (GEOM_CAPSULE, GEOM_BOX) => boxes::capsule_box,
        (GEOM_CAPSULE, GEOM_MESH) => convex,
        (GEOM_ELLIPSOID, GEOM_ELLIPSOID | GEOM_CYLINDER | GEOM_BOX | GEOM_MESH) => convex,
        (GEOM_CYLINDER, GEOM_CYLINDER | GEOM_BOX | GEOM_MESH) => convex,
        (GEOM_BOX, GEOM_BOX) => boxes::box_box,
        (GEOM_BOX, GEOM_MESH) => convex,
        (GEOM_MESH, GEOM_MESH) => convex,
        _ => return None,
    };
    Some(f)
}

#[inline]
fn assign_margin(m: &Model, s: f64) -> f64 {
    if m.enabled(ENBL_OVERRIDE) { m.opt.o_margin } else { s }
}

fn filter_bitmask(ct1: i32, ca1: i32, ct2: i32, ca2: i32) -> bool {
    (ct1 & ca2) == 0 && (ct2 & ca1) == 0
}

fn plane_geom_dist(d: &Data, g1: usize, g2: usize) -> f64 {
    let mat1 = &d.geom_xmat[9 * g1..];
    let norm = [mat1[2], mat1[5], mat1[8]];
    let dif = sub3(&d.geom_xpos[3 * g2..], &d.geom_xpos[3 * g1..]);
    dot3(&dif, &norm)
}

/// mj_filterSphere (speculative 없음): 1 이면 버린다
fn filter_sphere(m: &Model, d: &Data, g1: usize, g2: usize, margin: f64) -> bool {
    if m.geom_rbound[g1] > 0.0 && m.geom_rbound[g2] > 0.0 {
        let bound = m.geom_rbound[g1] + m.geom_rbound[g2] + margin;
        let p1 = &d.geom_xpos[3 * g1..];
        let p2 = &d.geom_xpos[3 * g2..];
        let diff = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
        return diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2] > bound * bound;
    }
    if m.geom_type[g1] == GEOM_PLANE && m.geom_rbound[g2] > 0.0 && plane_geom_dist(d, g1, g2) > margin + m.geom_rbound[g2] {
        return true;
    }
    if m.geom_type[g2] == GEOM_PLANE && m.geom_rbound[g1] > 0.0 && plane_geom_dist(d, g2, g1) > margin + m.geom_rbound[g1] {
        return true;
    }
    false
}

/// filterCollisionPair (정의된 pair 없음): 남기면 true
fn keep_pair(m: &Model, d: &Data, g1: usize, g2: usize) -> bool {
    if filter_bitmask(m.geom_contype[g1], m.geom_conaffinity[g1], m.geom_contype[g2], m.geom_conaffinity[g2]) {
        return false;
    }
    let margin = assign_margin(m, m.geom_margin[g1] + m.geom_margin[g2]);
    let gap = m.geom_gap[g1] + m.geom_gap[g2];
    if filter_sphere(m, d, g1, g2, margin + gap) {
        return false;
    }
    let t1 = m.geom_type[g1].min(m.geom_type[g2]);
    let t2 = m.geom_type[g1].max(m.geom_type[g2]);
    collision_func(t1, t2).is_some()
}

/// mj_collideOBB (product == NULL 판): 겹치면 true
fn collide_obb(aabb1: &[f64], aabb2: &[f64], xpos1: &[f64], xmat1: &[f64], xpos2: &[f64], xmat2: &[f64], margin: f64) -> bool {
    let inf1 = [aabb1[3] >= MAXVAL, aabb1[4] >= MAXVAL, aabb1[5] >= MAXVAL];
    let inf2 = [aabb2[3] >= MAXVAL, aabb2[4] >= MAXVAL, aabb2[5] >= MAXVAL];
    if (inf1[0] && inf1[1] && inf1[2]) || (inf2[0] && inf2[1] && inf2[2]) {
        return true;
    }
    let aabb = [aabb1, aabb2];
    let xmat = [xmat1, xmat2];
    let xpos = [xpos1, xpos2];
    let infinite = [inf1[0] || inf1[1] || inf1[2], inf2[0] || inf2[1] || inf2[2]];
    let mut xcenter = [[0.0; 3]; 2];
    let mut normal = [[[0.0; 3]; 3]; 2];
    for i in 0..2 {
        let mut c = mul_mat_vec3(xmat[i], aabb[i]);
        add_to3(&mut c, xpos[i]);
        xcenter[i] = c;
        for j in 0..3 {
            for k in 0..3 {
                normal[i][j][k] = xmat[i][3 * k + j];
            }
        }
    }
    for j in 0..2 {
        if infinite[1 - j] {
            continue;
        }
        for k in 0..3 {
            let mut proj = [0.0; 2];
            let mut radius = [0.0; 2];
            for i in 0..2 {
                proj[i] = dot3(&xcenter[i], &normal[j][k]);
                radius[i] = (aabb[i][3] * dot3(&normal[i][0], &normal[j][k])).abs()
                    + (aabb[i][4] * dot3(&normal[i][1], &normal[j][k])).abs()
                    + (aabb[i][5] * dot3(&normal[i][2], &normal[j][k])).abs();
            }
            if radius[0] + radius[1] + margin < (proj[1] - proj[0]).abs() {
                return false;
            }
        }
    }
    true
}

fn can_collide(m: &Model, b: usize) -> bool {
    m.body_contype[b] != 0 || m.body_conaffinity[b] != 0
}

fn has_plane(m: &Model, b: usize) -> bool {
    let a = m.body_geomadr[b];
    (0..m.body_geomnum[b] as usize).any(|i| m.geom_type[a as usize + i] == GEOM_PLANE)
}

/// filterBodyPair (수면 없음): 버리면 true
fn filter_body_pair(m: &Model, w1: usize, pw1: usize, n1: i32, w2: usize, pw2: usize, n2: i32) -> bool {
    if w1 == w2 {
        return true;
    }
    if n1 == 0 && n2 == 0 {
        return true;
    }
    !m.disabled(DSBL_FILTERPARENT) && w1 != 0 && w2 != 0 && (w1 == pw2 || w2 == pw1)
}

fn body_mask(m: &Model, b: usize) -> (i32, i32) {
    let a = m.body_geomadr[b];
    let (mut ct, mut ca) = (0, 0);
    for i in 0..m.body_geomnum[b] as usize {
        ct |= m.geom_contype[a as usize + i];
        ca |= m.geom_conaffinity[a as usize + i];
    }
    (ct, ca)
}

fn add_pair(m: &Model, b1: usize, b2: usize, out: &mut Vec<(usize, usize)>) {
    let (ct1, ca1) = body_mask(m, b1);
    let (ct2, ca2) = body_mask(m, b2);
    if (ct1 & ca2) == 0 && (ct2 & ca1) == 0 {
        return;
    }
    out.push((b1.min(b2), b1.max(b2)));
}

/// makeAAMM: 몸체의 geom 들을 frame 축에 투영한 상자
fn make_aamm(m: &Model, d: &Data, b: usize, frame: &[f64; 9]) -> [f64; 6] {
    let omargin = if m.enabled(ENBL_OVERRIDE) { 0.5 * m.opt.o_margin } else { 0.0 };
    let mut aamm = [0.0; 6];
    for i in 0..m.body_geomnum[b] as usize {
        let g = m.body_geomadr[b] as usize + i;
        let margin = if omargin != 0.0 { omargin } else { m.geom_margin[g] + m.geom_gap[g] };
        let aabb = &m.geom_aabb[6 * g..];
        let size = &m.geom_aabb[6 * g + 3..];
        let xpos = &d.geom_xpos[3 * g..];
        let xmat = &d.geom_xmat[9 * g..];
        let mut pos = mul_mat_vec3(xmat, aabb);
        add_to3(&mut pos, xpos);
        let axis = transpose3(xmat);
        let r_half = m.geom_rbound[g];
        let mut a = [0.0; 6];
        for j in 0..3 {
            let fj = &frame[3 * j..3 * j + 3];
            let cen = dot3(&pos, fj);
            let half = (size[0] * dot3(&axis[0..3], fj)).abs() + (size[1] * dot3(&axis[3..6], fj)).abs() + (size[2] * dot3(&axis[6..9], fj)).abs() + 0.0;
            let rc = dot3(xpos, fj);
            let lo = mju_max(rc - r_half, cen - half);
            let hi = mju_min(rc + r_half, cen + half);
            a[j] = lo - margin;
            a[j + 3] = hi + margin;
        }
        if i == 0 {
            aamm = a;
        } else {
            for j in 0..3 {
                aamm[j] = mju_min(aamm[j], a[j]);
                aamm[j + 3] = mju_max(aamm[j + 3], a[j + 3]);
            }
        }
    }
    aamm
}

/// mj_SAP: 첫 축으로 정렬 후 쓸고, 나머지 두 축으로 거른다. (id1, id2) 목록
fn sap(aamm: &[[f64; 6]], ax: usize) -> Vec<(usize, usize)> {
    let n = aamm.len();
    // (값, id | ismax<<16): f32 값으로 비교, 같으면 min 먼저
    let mut sb: Vec<(f32, u32)> = Vec::with_capacity(2 * n);
    for (i, a) in aamm.iter().enumerate() {
        sb.push((a[ax] as f32, i as u32));
        sb.push((a[ax + 3] as f32, i as u32 + 0x10000));
    }
    sb.sort_by(|p, q| p.0.partial_cmp(&q.0).unwrap_or(std::cmp::Ordering::Equal).then((p.1 & 0x10000).cmp(&(q.1 & 0x10000))));
    let (ay, az) = match ax {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    };
    let mut active: Vec<u32> = Vec::new();
    let mut out = Vec::new();
    for &(_, idm) in &sb {
        if idm & 0x10000 == 0 {
            let id2 = idm as usize;
            for &a in &active {
                let id1 = a as usize;
                let (p, q) = (&aamm[id1], &aamm[id2]);
                if p[ay] > q[ay + 3] || q[ay] > p[ay + 3] || p[az] > q[az + 3] || q[az] > p[az + 3] {
                    continue;
                }
                out.push((id1, id2));
            }
            active.push(idm);
        } else {
            let r = idm & 0xFFFF;
            if let Some(j) = active.iter().position(|&x| x == r) {
                active.remove(j);
            }
        }
    }
    out
}

/// mj_broadphase: 정렬된 몸체 쌍 (중복 가능)
fn broadphase(m: &Model, d: &Data) -> Vec<(usize, usize)> {
    let nbody = m.nbody;
    let mut pairs = Vec::new();
    for b1 in 0..nbody {
        if !can_collide(m, b1) {
            continue;
        }
        let w1 = m.body_weldid[b1] as usize;
        if (b1 == 0 && m.body_geomnum[b1] > 0) || (m.body_dofnum[w1] == 0 && has_plane(m, b1)) {
            let pw1 = m.body_weldid[m.body_parentid[w1] as usize] as usize;
            let n1 = m.body_dofnum[w1];
            for b2 in 0..nbody {
                if !can_collide(m, b2) {
                    continue;
                }
                let w2 = m.body_weldid[b2] as usize;
                let pw2 = m.body_weldid[m.body_parentid[w2] as usize] as usize;
                if filter_body_pair(m, w1, pw1, n1, w2, pw2, m.body_dofnum[w2]) {
                    continue;
                }
                add_pair(m, b1, b2, &mut pairs);
            }
        }
    }
    // body 아닌 world geom 이 아닌 geom 들의 중심 · 공분산
    let mut cen = [0.0; 3];
    let mut cnt = 0;
    for i in 0..m.ngeom {
        if m.geom_bodyid[i] != 0 {
            add_to3(&mut cen, &d.geom_xpos[3 * i..]);
            cnt += 1;
        }
    }
    if cnt > 0 {
        cen = scl3(&cen, 1.0 / cnt as f64);
        let mut cov = [0.0; 9];
        for i in 0..m.ngeom {
            if m.geom_bodyid[i] != 0 {
                let v = &d.geom_xpos[3 * i..];
                let dif = [v[0] - cen[0], v[1] - cen[1], v[2] - cen[2]];
                let d00 = dif[0] * dif[0];
                let d01 = dif[0] * dif[1];
                let d02 = dif[0] * dif[2];
                let d11 = dif[1] * dif[1];
                let d12 = dif[1] * dif[2];
                let d22 = dif[2] * dif[2];
                cov[0] += d00;
                cov[1] += d01;
                cov[2] += d02;
                cov[3] += d01;
                cov[4] += d11;
                cov[5] += d12;
                cov[6] += d02;
                cov[7] += d12;
                cov[8] += d22;
            }
        }
        let s = 1.0 / cnt as f64;
        for x in &mut cov {
            *x *= s;
        }
        let mut ev = [0.0; 3];
        let mut evec = [0.0; 9];
        let mut q = [0.0; 4];
        eig3(&mut ev, &mut evec, &mut q, &cov, 1e-3);
        let frame = transpose3(&evec);
        let bfid: Vec<usize> = (1..nbody).filter(|&i| can_collide(m, i)).collect();
        if bfid.len() > 1 {
            let aamm: Vec<[f64; 6]> = bfid.iter().map(|&b| make_aamm(m, d, b, &frame)).collect();
            for (i1, i2) in sap(&aamm, 0) {
                let (b1, b2) = (bfid[i1], bfid[i2]);
                let w1 = m.body_weldid[b1] as usize;
                let w2 = m.body_weldid[b2] as usize;
                let pw1 = m.body_weldid[m.body_parentid[w1] as usize] as usize;
                let pw2 = m.body_weldid[m.body_parentid[w2] as usize] as usize;
                if filter_body_pair(m, w1, pw1, m.body_dofnum[w1], w2, pw2, m.body_dofnum[w2]) {
                    continue;
                }
                add_pair(m, b1, b2, &mut pairs);
            }
        }
    }
    pairs.sort();
    pairs
}

/// 좁은 단계 후보 geom 쌍 목록 (MuJoCo 와 같은 순서)
pub fn candidate_pairs(m: &Model, d: &Data) -> Vec<(usize, usize)> {
    let mut cand: Vec<(usize, usize)> = Vec::new();
    let mut last: Option<(usize, usize)> = None;
    let mut exadr = 0;
    let push = |g1: usize, g2: usize, out: &mut Vec<(usize, usize)>| {
        if m.geom_type[g1] > m.geom_type[g2] { out.push((g2, g1)) } else { out.push((g1, g2)) }
    };
    for (b1, b2) in broadphase(m, d) {
        if last == Some((b1, b2)) {
            continue;
        }
        last = Some((b1, b2));
        let (ct1, ca1) = (m.body_contype[b1], m.body_conaffinity[b1]);
        let (ct2, ca2) = (m.body_contype[b2], m.body_conaffinity[b2]);
        if filter_bitmask(ct1, ca1, ct2, ca2) {
            continue;
        }
        let sig = ((b1 as i64) << 32) + b2 as i64;
        let ex = &m.exclude_signature;
        while exadr < ex.len() && ex[exadr] < sig {
            exadr += 1;
        }
        if exadr < ex.len() && ex[exadr] == sig {
            continue;
        }
        let a1 = m.body_geomadr[b1] as usize;
        let a2 = m.body_geomadr[b2] as usize;
        let n1 = m.body_geomnum[b1] as usize;
        let n2 = m.body_geomnum[b2] as usize;
        if n1 == 1 && n2 == 1 {
            if keep_pair(m, d, a1, a2) {
                push(a1, a2, &mut cand);
            }
        } else if !m.disabled(DSBL_MIDPHASE) {
            // 중간 단계와 같은 잎 시험 + 정렬
            let start = cand.len();
            for g1 in a1..a1 + n1 {
                if m.geom_contype[g1] == 0 && m.geom_conaffinity[g1] == 0 {
                    continue;
                }
                for g2 in a2..a2 + n2 {
                    if m.geom_contype[g2] == 0 && m.geom_conaffinity[g2] == 0 {
                        continue;
                    }
                    let margin = assign_margin(m, m.geom_margin[g1] + m.geom_margin[g2]);
                    let gap = m.geom_gap[g1] + m.geom_gap[g2];
                    if filter_sphere(m, d, g1, g2, margin + gap) {
                        continue;
                    }
                    if !collide_obb(&m.geom_aabb[6 * g1..], &m.geom_aabb[6 * g2..], &d.geom_xpos[3 * g1..], &d.geom_xmat[9 * g1..], &d.geom_xpos[3 * g2..], &d.geom_xmat[9 * g2..], margin + gap) {
                        continue;
                    }
                    if keep_pair(m, d, g1, g2) {
                        push(g1, g2, &mut cand);
                    }
                }
            }
            cand[start..].sort();
        } else {
            for g1 in a1..a1 + n1 {
                for g2 in a2..a2 + n2 {
                    if keep_pair(m, d, g1, g2) {
                        push(g1, g2, &mut cand);
                    }
                }
            }
        }
    }
    cand
}

/// mj_contactParam (geom 쌍)
fn contact_param(m: &Model, g1: usize, g2: usize) -> (i32, [f64; 2], [f64; 5], [f64; 5]) {
    let (p1, p2) = (m.geom_priority[g1], m.geom_priority[g2]);
    let mut solref = [0.0; 2];
    let mut solimp = [0.0; 5];
    let mut fri = [0.0; 3];
    let condim;
    let pick = |g: usize, solref: &mut [f64; 2], solimp: &mut [f64; 5], fri: &mut [f64; 3]| {
        solref.copy_from_slice(&m.geom_solref[2 * g..2 * g + 2]);
        solimp.copy_from_slice(&m.geom_solimp[5 * g..5 * g + 5]);
        fri.copy_from_slice(&m.geom_friction[3 * g..3 * g + 3]);
    };
    if p1 > p2 {
        condim = m.geom_condim[g1];
        pick(g1, &mut solref, &mut solimp, &mut fri);
    } else if p1 < p2 {
        condim = m.geom_condim[g2];
        pick(g2, &mut solref, &mut solimp, &mut fri);
    } else {
        condim = m.geom_condim[g1].max(m.geom_condim[g2]);
        let (s1, s2) = (m.geom_solmix[g1], m.geom_solmix[g2]);
        let mix = if s1 >= MINVAL && s2 >= MINVAL {
            s1 / (s1 + s2)
        } else if s1 < MINVAL && s2 < MINVAL {
            0.5
        } else if s1 < MINVAL {
            0.0
        } else {
            1.0
        };
        let r1 = &m.geom_solref[2 * g1..];
        let r2 = &m.geom_solref[2 * g2..];
        if r1[0] > 0.0 && r2[0] > 0.0 {
            for i in 0..2 {
                solref[i] = mix * r1[i] + (1.0 - mix) * r2[i];
            }
        } else {
            for i in 0..2 {
                solref[i] = mju_min(r1[i], r2[i]);
            }
        }
        for i in 0..5 {
            solimp[i] = mix * m.geom_solimp[5 * g1 + i] + (1.0 - mix) * m.geom_solimp[5 * g2 + i];
        }
        for i in 0..3 {
            fri[i] = mju_max(m.geom_friction[3 * g1 + i], m.geom_friction[3 * g2 + i]);
        }
    }
    (condim, solref, solimp, [fri[0], fri[0], fri[1], fri[2], fri[2]])
}

/// mj_collision: d.contact 를 채운다
pub fn collision(m: &Model, d: &mut Data) {
    d.contact.clear();
    if m.disabled(DSBL_CONSTRAINT) || m.disabled(DSBL_CONTACT) || m.nbody < 2 {
        return;
    }
    let cand = candidate_pairs(m, d);
    let mut buf: Vec<PreContact> = Vec::new();
    for (g1, g2) in cand {
        let f = collision_func(m.geom_type[g1], m.geom_type[g2]).unwrap();
        let margin = assign_margin(m, m.geom_margin[g1] + m.geom_margin[g2]);
        let gap = m.geom_gap[g1] + m.geom_gap[g2];
        buf.clear();
        let n = f(m, d, &mut buf, g1, g2, margin + gap);
        if n == 0 {
            continue;
        }
        let (condim, solref, solimp, friction) = contact_param(m, g1, g2);
        for pc in buf.iter().take(n) {
            let mut c = Contact { dist: pc.dist, pos: pc.pos, geom: [g1 as i32, g2 as i32], ..Default::default() };
            c.frame[..3].copy_from_slice(&pc.normal);
            c.frame[3..6].copy_from_slice(&pc.tangent);
            c.dim = condim;
            c.includemargin = margin;
            if m.enabled(ENBL_OVERRIDE) {
                c.solref = m.opt.o_solref;
                c.solimp = m.opt.o_solimp;
                for i in 0..5 {
                    c.friction[i] = mju_max(MINMU, m.opt.o_friction[i]);
                }
            } else {
                c.solref = solref;
                c.solimp = solimp;
                for i in 0..5 {
                    c.friction[i] = mju_max(MINMU, friction[i]);
                }
            }
            c.solreffriction = if m.enabled(ENBL_OVERRIDE) { m.opt.o_solref } else { [0.0; 2] };
            c.exclude = (c.dist >= margin) as i32;
            make_frame(&mut c.frame);
            c.efc_address = -1;
            c.mu = 0.0;
            c.h = vec![0.0; 36];
            d.contact.push(c);
        }
    }
}
