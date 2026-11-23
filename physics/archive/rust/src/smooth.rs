//! 매끄러운 동역학: 운동학, CoM 좌표 관성, 복합 강체 관성(CRB), M 분해, RNE, 전달, 수동 힘.
//! MuJoCo engine_core_smooth.c · engine_passive.c 를 그대로 옮겼다 (수면 기능 없음).

use crate::data::Data;
use crate::math::*;
use crate::model::*;
use crate::spec::*;

/// mj_local2GlobalQuat
fn local2global(d: &Data, pos: &[f64], quat: &[f64], body: usize, sf: u8) -> (V3, Q4, M9) {
    let xpos = match sf {
        SAMEFRAME_BODY => v3(&d.xpos[3 * body..]),
        SAMEFRAME_INERTIA => v3(&d.xipos[3 * body..]),
        _ => {
            let mut p = mul_mat_vec3(&d.xmat[9 * body..], pos);
            add_to3(&mut p, &d.xpos[3 * body..]);
            p
        }
    };
    match sf {
        SAMEFRAME_NONE => {
            let q = mul_quat(&d.xquat[4 * body..], quat);
            (xpos, q, quat2mat(&q))
        }
        SAMEFRAME_BODY | SAMEFRAME_BODYROT => (xpos, q4(&d.xquat[4 * body..]), m9(&d.xmat[9 * body..])),
        _ => (xpos, q4(&d.xiquat[4 * body..]), m9(&d.ximat[9 * body..])),
    }
}

/// mj_kinematics: body · geom · site · camera 의 전역 자세
pub fn kinematics(m: &Model, d: &mut Data) {
    d.xpos[..3].fill(0.0);
    d.xquat[..4].copy_from_slice(&[1.0, 0.0, 0.0, 0.0]);
    d.xipos[..3].fill(0.0);
    d.xiquat[..4].copy_from_slice(&[1.0, 0.0, 0.0, 0.0]);
    d.xmat[..9].copy_from_slice(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    d.ximat[..9].copy_from_slice(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    for i in 1..m.nbody {
        let jntadr = m.body_jntadr[i];
        let jntnum = m.body_jntnum[i] as usize;
        let mut xpos: V3;
        let mut xquat: Q4;
        if jntnum == 1 && m.jnt_type[jntadr as usize] == JNT_FREE {
            let j = jntadr as usize;
            let q = m.jnt_qposadr[j] as usize;
            xpos = v3(&d.qpos[q..]);
            xquat = q4(&d.qpos[q + 3..]);
            normalize4(&mut xquat);
            d.xanchor[3 * j..3 * j + 3].copy_from_slice(&xpos);
            let ax = v3(&m.jnt_axis[3 * j..]);
            d.xaxis[3 * j..3 * j + 3].copy_from_slice(&ax);
        } else {
            let pid = m.body_parentid[i] as usize;
            let bpos = &m.body_pos[3 * i..3 * i + 3];
            let bquat = &m.body_quat[4 * i..4 * i + 4];
            if pid != 0 {
                xpos = mul_mat_vec3(&d.xmat[9 * pid..], bpos);
                add_to3(&mut xpos, &d.xpos[3 * pid..]);
                xquat = mul_quat(&d.xquat[4 * pid..], bquat);
            } else {
                xpos = v3(bpos);
                xquat = q4(bquat);
            }
            for jj in 0..jntnum {
                let j = jntadr as usize + jj;
                let qa = m.jnt_qposadr[j] as usize;
                let jt = m.jnt_type[j];
                let xaxis = rot_vec_quat_i(&m.jnt_axis[3 * j..], &xquat);
                let mut xanchor = rot_vec_quat_i(&m.jnt_pos[3 * j..], &xquat);
                add_to3(&mut xanchor, &xpos);
                match jt {
                    JNT_SLIDE => add_to_scl3(&mut xpos, &xaxis, d.qpos[qa] - m.qpos0[qa]),
                    JNT_BALL | JNT_HINGE => {
                        let qloc = if jt == JNT_BALL {
                            let mut q = q4(&d.qpos[qa..]);
                            normalize4(&mut q);
                            q
                        } else {
                            axis_angle2quat(&m.jnt_axis[3 * j..], d.qpos[qa] - m.qpos0[qa])
                        };
                        xquat = mul_quat(&xquat, &qloc);
                        let v = rot_vec_quat_i(&m.jnt_pos[3 * j..], &xquat);
                        xpos = sub3(&xanchor, &v);
                    }
                    _ => {}
                }
                d.xanchor[3 * j..3 * j + 3].copy_from_slice(&xanchor);
                d.xaxis[3 * j..3 * j + 3].copy_from_slice(&xaxis);
            }
        }
        normalize4(&mut xquat);
        d.xquat[4 * i..4 * i + 4].copy_from_slice(&xquat);
        d.xpos[3 * i..3 * i + 3].copy_from_slice(&xpos);
        let mat = quat2mat(&xquat);
        d.xmat[9 * i..9 * i + 9].copy_from_slice(&mat);
    }
    // 2부: 관성틀, geom, site
    for i in 1..m.nbody {
        let (p, q, mat) = local2global(d, &m.body_ipos[3 * i..], &m.body_iquat[4 * i..], i, m.body_sameframe[i]);
        d.xipos[3 * i..3 * i + 3].copy_from_slice(&p);
        d.xiquat[4 * i..4 * i + 4].copy_from_slice(&q);
        d.ximat[9 * i..9 * i + 9].copy_from_slice(&mat);
    }
    for g in 0..m.ngeom {
        let b = m.geom_bodyid[g] as usize;
        let (p, q, mat) = local2global(d, &m.geom_pos[3 * g..], &m.geom_quat[4 * g..], b, m.geom_sameframe[g]);
        d.geom_xpos[3 * g..3 * g + 3].copy_from_slice(&p);
        d.geom_xquat[4 * g..4 * g + 4].copy_from_slice(&q);
        d.geom_xmat[9 * g..9 * g + 9].copy_from_slice(&mat);
    }
    for s in 0..m.nsite {
        let b = m.site_bodyid[s] as usize;
        let (p, q, mat) = local2global(d, &m.site_pos[3 * s..], &m.site_quat[4 * s..], b, m.site_sameframe[s]);
        d.site_xpos[3 * s..3 * s + 3].copy_from_slice(&p);
        d.site_xquat[4 * s..4 * s + 4].copy_from_slice(&q);
        d.site_xmat[9 * s..9 * s + 9].copy_from_slice(&mat);
    }
    for c in 0..m.ncam {
        let b = m.cam_bodyid[c] as usize;
        let (p, _, mat) = local2global(d, &m.cam_pos[3 * c..], &m.cam_quat[4 * c..], b, SAMEFRAME_NONE);
        d.cam_xpos[3 * c..3 * c + 3].copy_from_slice(&p);
        d.cam_xmat[9 * c..9 * c + 9].copy_from_slice(&mat);
    }
}

/// mj_comPos
pub fn com_pos(m: &Model, d: &mut Data) {
    let nb = m.nbody;
    for i in 0..nb {
        let s = scl3(&d.xipos[3 * i..], m.body_mass[i]);
        d.subtree_com[3 * i..3 * i + 3].copy_from_slice(&s);
    }
    for i in (1..nb).rev() {
        let p = m.body_parentid[i] as usize;
        let c = v3(&d.subtree_com[3 * i..]);
        add_to3(&mut d.subtree_com[3 * p..], &c);
    }
    for i in 0..nb {
        if m.body_subtreemass[i] < MINVAL {
            let x = v3(&d.xipos[3 * i..]);
            d.subtree_com[3 * i..3 * i + 3].copy_from_slice(&x);
        } else {
            let s = scl3(&d.subtree_com[3 * i..], 1.0 / m.body_subtreemass[i]);
            d.subtree_com[3 * i..3 * i + 3].copy_from_slice(&s);
        }
    }
    d.cinert[..10].fill(0.0);
    for i in 1..nb {
        let root = m.body_rootid[i] as usize;
        let off = sub3(&d.xipos[3 * i..], &d.subtree_com[3 * root..]);
        let mut ci = [0.0; 10];
        inert_com(&mut ci, &m.body_inertia[3 * i..], &d.ximat[9 * i..], &off, m.body_mass[i]);
        d.cinert[10 * i..10 * i + 10].copy_from_slice(&ci);
    }
    for i in 1..nb {
        let jn = m.body_jntnum[i] as usize;
        if jn == 0 {
            continue;
        }
        let root = m.body_rootid[i] as usize;
        for j in m.body_jntadr[i] as usize..m.body_jntadr[i] as usize + jn {
            let da = 6 * m.jnt_dofadr[j] as usize;
            let off = sub3(&d.subtree_com[3 * root..], &d.xanchor[3 * j..]);
            match m.jnt_type[j] {
                JNT_FREE => {
                    d.cdof[da..da + 18].fill(0.0);
                    d.cdof[da + 3] = 1.0;
                    d.cdof[da + 3 + 7] = 1.0;
                    d.cdof[da + 3 + 14] = 1.0;
                    for k in 0..3 {
                        let axis = [d.xmat[9 * i + k], d.xmat[9 * i + k + 3], d.xmat[9 * i + k + 6]];
                        dof_com(&mut d.cdof[da + 18 + 6 * k..], &axis, Some(&off));
                    }
                }
                JNT_BALL => {
                    for k in 0..3 {
                        let axis = [d.xmat[9 * i + k], d.xmat[9 * i + k + 3], d.xmat[9 * i + k + 6]];
                        dof_com(&mut d.cdof[da + 6 * k..], &axis, Some(&off));
                    }
                }
                JNT_SLIDE => {
                    let ax = v3(&d.xaxis[3 * j..]);
                    dof_com(&mut d.cdof[da..], &ax, None);
                }
                _ => {
                    let ax = v3(&d.xaxis[3 * j..]);
                    dof_com(&mut d.cdof[da..], &ax, Some(&off));
                }
            }
        }
    }
}

/// mj_crb: 복합 강체 관성 → M (희소 하삼각)
pub fn crb(m: &Model, d: &mut Data) {
    d.crb.copy_from_slice(&d.cinert);
    for i in (0..m.nbody).rev() {
        let p = m.body_parentid[i] as usize;
        if p > 0 {
            for k in 0..10 {
                d.crb[10 * p + k] += d.crb[10 * i + k];
            }
        }
    }
    d.M.fill(0.0);
    for i in 0..m.nv {
        let adr = m.M_rowadr[i] as usize;
        if m.dof_simplenum[i] != 0 {
            d.M[adr] = m.dof_M0[i];
            continue;
        }
        let mut madr = adr + m.M_rownnz[i] as usize - 1;
        d.M[madr] = m.dof_armature[i];
        let b = m.dof_bodyid[i] as usize;
        let buf = mul_inert_vec(&d.crb[10 * b..], &d.cdof[6 * i..]);
        let mut j = i as i32;
        while j >= 0 {
            d.M[madr] += dot6(&d.cdof[6 * j as usize..], &buf);
            madr = madr.wrapping_sub(1);
            j = m.dof_parentid[j as usize];
        }
    }
}

/// mj_factorI: 희소 L'DL 분해. 고정된 피벗이 있으면 그 dof 를 돌려준다.
pub fn factor_i(m: &Model, mat: &mut [f64], diaginv: &mut [f64]) -> i32 {
    let mut clamped = -1;
    for k in (0..m.nv).rev() {
        let start = m.M_rowadr[k] as usize;
        let diag = m.M_rownnz[k] as usize - 1;
        let end = start + diag;
        if mat[end] < MINVAL {
            mat[end] = MINVAL;
            if clamped < 0 {
                clamped = k as i32;
            }
        }
        let inv = 1.0 / mat[end];
        diaginv[k] = inv;
        for adr in (start..end).rev() {
            let i = m.M_colind[adr] as usize;
            let s = -mat[adr] * inv;
            let ri = m.M_rowadr[i] as usize;
            let n = m.M_rownnz[i] as usize;
            for t in 0..n {
                let v = mat[start + t];
                mat[ri + t] += v * s;
            }
        }
        for t in 0..diag {
            mat[start + t] *= inv;
        }
    }
    clamped
}

pub fn factor_m(m: &Model, d: &mut Data) {
    d.qLD.copy_from_slice(&d.M);
    let mut ld = std::mem::take(&mut d.qLD);
    let mut di = std::mem::take(&mut d.qLDiagInv);
    if factor_i(m, &mut ld, &mut di) >= 0 {
        d.warnings += 1;
    }
    d.qLD = ld;
    d.qLDiagInv = di;
}

#[inline]
fn dot_sparse(v1: &[f64], v2: &[f64], nnz: usize, ind: &[i32]) -> f64 {
    let mut i = 0;
    let (mut r0, mut r1, mut r2, mut r3) = (0.0, 0.0, 0.0, 0.0);
    while i + 4 <= nnz {
        r0 += v1[i] * v2[ind[i] as usize];
        r1 += v1[i + 1] * v2[ind[i + 1] as usize];
        r2 += v1[i + 2] * v2[ind[i + 2] as usize];
        r3 += v1[i + 3] * v2[ind[i + 3] as usize];
        i += 4;
    }
    let mut r = (r0 + r2) + (r1 + r3);
    while i < nnz {
        r += v1[i] * v2[ind[i] as usize];
        i += 1;
    }
    r
}

/// mj_solveLD: x <- inv(L'DL) x, n 개 벡터 (x 는 n*nv)
pub fn solve_ld(m: &Model, x: &mut [f64], ld: &[f64], diaginv: &[f64], n: usize) {
    let nv = m.nv;
    for i in (0..nv).rev() {
        if m.M_rownnz[i] == 1 {
            continue;
        }
        let start = m.M_rowadr[i] as usize;
        let end = start + m.M_rownnz[i] as usize - 1;
        for off in (0..n * nv).step_by(nv.max(1)) {
            let xi = x[i + off];
            if xi != 0.0 {
                for adr in start..end {
                    x[off + m.M_colind[adr] as usize] -= ld[adr] * xi;
                }
            }
        }
    }
    for i in 0..nv {
        for off in (0..n * nv).step_by(nv.max(1)) {
            x[i + off] *= diaginv[i];
        }
    }
    for i in 0..nv {
        if m.M_rownnz[i] == 1 {
            continue;
        }
        let dn = m.M_rownnz[i] as usize - 1;
        if dn > 0 {
            let adr = m.M_rowadr[i] as usize;
            for off in (0..n * nv).step_by(nv.max(1)) {
                let s = dot_sparse(&ld[adr..], &x[off..], dn, &m.M_colind[adr..]);
                x[i + off] -= s;
            }
        }
    }
}

pub fn solve_m(m: &Model, d: &Data, x: &mut [f64], n: usize) {
    solve_ld(m, x, &d.qLD, &d.qLDiagInv, n);
}

/// mj_jac: 점 Jacobian (jacp, jacr: 3 x nv)
pub fn jac(m: &Model, d: &Data, jacp: Option<&mut [f64]>, jacr: Option<&mut [f64]>, point: &[f64], body: usize) {
    let nv = m.nv;
    let mut jp = jacp;
    let mut jr = jacr;
    let mut offset = [0.0; 3];
    if let Some(p) = jp.as_deref_mut() {
        p[..3 * nv].fill(0.0);
        offset = sub3(point, &d.subtree_com[3 * m.body_rootid[body] as usize..]);
    }
    if let Some(r) = jr.as_deref_mut() {
        r[..3 * nv].fill(0.0);
    }
    let b = m.body_weldid[body] as usize;
    if m.body_dofnum[b] == 0 {
        return;
    }
    let mut i = (m.body_dofadr[b] + m.body_dofnum[b] - 1) as i32;
    while i >= 0 {
        let iu = i as usize;
        let cd = &d.cdof[6 * iu..6 * iu + 6];
        if let Some(r) = jr.as_deref_mut() {
            r[iu] = cd[0];
            r[iu + nv] = cd[1];
            r[iu + 2 * nv] = cd[2];
        }
        if let Some(p) = jp.as_deref_mut() {
            let t = cross(cd, &offset);
            p[iu] = cd[3] + t[0];
            p[iu + nv] = cd[4] + t[1];
            p[iu + 2 * nv] = cd[5] + t[2];
        }
        i = m.dof_parentid[iu];
    }
}

/// mju_mulDofVec: res = dof(6 x n 전치) * vec
fn mul_dof_vec(dof: &[f64], vec: &[f64], n: usize) -> [f64; 6] {
    let mut r = [0.0; 6];
    if n == 1 {
        for k in 0..6 {
            r[k] = dof[k] * vec[0];
        }
    } else if n > 1 {
        for j in 0..n {
            let t = vec[j];
            if t != 0.0 {
                for k in 0..6 {
                    r[k] += dof[6 * j + k] * t;
                }
            }
        }
    }
    r
}

/// mj_comVel
pub fn com_vel(m: &Model, d: &mut Data) {
    d.cvel[..6].fill(0.0);
    for i in 1..m.nbody {
        let p = m.body_parentid[i] as usize;
        let mut cvel = [0.0; 6];
        cvel.copy_from_slice(&d.cvel[6 * p..6 * p + 6]);
        let dofnum = m.body_dofnum[i] as usize;
        let bda = m.body_dofadr[i].max(0) as usize;
        let mut cdofdot = [0.0; 36];
        let mut j = 0;
        while j < dofnum {
            match m.jnt_type[m.dof_jntid[bda + j] as usize] {
                JNT_FREE => {
                    let t = mul_dof_vec(&d.cdof[6 * bda..], &d.qvel[bda..], 3);
                    for k in 0..6 {
                        cvel[k] += t[k];
                    }
                    j += 3;
                    for k in 0..3 {
                        let c = cross_motion(&cvel, &d.cdof[6 * (bda + j + k)..]);
                        cdofdot[6 * (j + k)..6 * (j + k) + 6].copy_from_slice(&c);
                    }
                    let t = mul_dof_vec(&d.cdof[6 * (bda + j)..], &d.qvel[bda + j..], 3);
                    for k in 0..6 {
                        cvel[k] += t[k];
                    }
                    j += 3;
                }
                JNT_BALL => {
                    for k in 0..3 {
                        let c = cross_motion(&cvel, &d.cdof[6 * (bda + j + k)..]);
                        cdofdot[6 * (j + k)..6 * (j + k) + 6].copy_from_slice(&c);
                    }
                    let t = mul_dof_vec(&d.cdof[6 * (bda + j)..], &d.qvel[bda + j..], 3);
                    for k in 0..6 {
                        cvel[k] += t[k];
                    }
                    j += 3;
                }
                _ => {
                    let c = cross_motion(&cvel, &d.cdof[6 * (bda + j)..]);
                    cdofdot[6 * j..6 * j + 6].copy_from_slice(&c);
                    let t = mul_dof_vec(&d.cdof[6 * (bda + j)..], &d.qvel[bda + j..], 1);
                    for k in 0..6 {
                        cvel[k] += t[k];
                    }
                    j += 1;
                }
            }
        }
        d.cvel[6 * i..6 * i + 6].copy_from_slice(&cvel);
        if dofnum > 0 {
            d.cdof_dot[6 * bda..6 * bda + 6 * dofnum].copy_from_slice(&cdofdot[..6 * dofnum]);
        }
    }
}

/// mj_rne (가속도 없이): qfrc_bias
pub fn rne_bias(m: &Model, d: &mut Data) {
    let nb = m.nbody;
    let mut cacc = vec![0.0; 6 * nb];
    let mut cfrc = vec![0.0; 6 * nb];
    if !m.disabled(DSBL_GRAVITY) {
        let g = scl3(&m.opt.gravity, -1.0);
        cacc[3..6].copy_from_slice(&g);
    }
    for i in 1..nb {
        let bda = m.body_dofadr[i].max(0) as usize;
        let dn = m.body_dofnum[i] as usize;
        let t = if dn > 0 { mul_dof_vec(&d.cdof_dot[6 * bda..], &d.qvel[bda..], dn) } else { [0.0; 6] };
        let p = m.body_parentid[i] as usize;
        for k in 0..6 {
            cacc[6 * i + k] = cacc[6 * p + k] + t[k];
        }
        let f = mul_inert_vec(&d.cinert[10 * i..], &cacc[6 * i..]);
        let t2 = mul_inert_vec(&d.cinert[10 * i..], &d.cvel[6 * i..]);
        let t1 = cross_force(&d.cvel[6 * i..], &t2);
        for k in 0..6 {
            cfrc[6 * i + k] = f[k] + t1[k];
        }
    }
    cfrc[..6].fill(0.0);
    for i in (1..nb).rev() {
        let j = m.body_parentid[i] as usize;
        if j != 0 {
            for k in 0..6 {
                cfrc[6 * j + k] += cfrc[6 * i + k];
            }
        }
    }
    for v in 0..m.nv {
        let b = m.dof_bodyid[v] as usize;
        d.qfrc_bias[v] = dot6(&d.cdof[6 * v..], &cfrc[6 * b..]);
    }
}

/// mj_transmission (관절 전달만)
pub fn transmission(m: &Model, d: &mut Data) {
    for i in 0..m.nu {
        let j = m.actuator_trnid[2 * i] as usize;
        let g = m.actuator_gear[6 * i];
        d.actuator_length[i] = d.qpos[m.jnt_qposadr[j] as usize] * g;
    }
}

/// actuator_velocity = moment * qvel
pub fn actuator_velocity(m: &Model, d: &mut Data) {
    for i in 0..m.nu {
        let j = m.actuator_trnid[2 * i] as usize;
        let g = m.actuator_gear[6 * i];
        d.actuator_velocity[i] = 0.0 + g * d.qvel[m.jnt_dofadr[j] as usize];
    }
}

/// mj_passive: 관절 스프링 · dof 감쇠
pub fn passive(m: &Model, d: &mut Data) {
    let nv = m.nv;
    d.qfrc_spring.fill(0.0);
    d.qfrc_damper.fill(0.0);
    d.qfrc_passive.fill(0.0);
    if m.disabled(DSBL_SPRING) && m.disabled(DSBL_DAMPER) {
        return;
    }
    if !m.disabled(DSBL_SPRING) {
        for j in 0..m.njnt {
            let k = m.jnt_stiffness[j];
            if k == 0.0 {
                continue;
            }
            let padr = m.jnt_qposadr[j] as usize;
            let dadr = m.jnt_dofadr[j] as usize;
            match m.jnt_type[j] {
                JNT_FREE => {
                    let dif = sub3(&d.qpos[padr..], &m.qpos_spring[padr..]);
                    add_to_scl3(&mut d.qfrc_spring[dadr..], &dif, -k);
                    let mut q = q4(&d.qpos[padr + 3..]);
                    normalize4(&mut q);
                    let dif = sub_quat(&q, &m.qpos_spring[padr + 3..]);
                    add_to_scl3(&mut d.qfrc_spring[dadr + 3..], &dif, -k);
                }
                JNT_BALL => {
                    let mut q = q4(&d.qpos[padr..]);
                    normalize4(&mut q);
                    let dif = sub_quat(&q, &m.qpos_spring[padr..]);
                    add_to_scl3(&mut d.qfrc_spring[dadr..], &dif, -k);
                }
                _ => {
                    let x = d.qpos[padr] - m.qpos_spring[padr];
                    d.qfrc_spring[dadr] = -x * k;
                }
            }
        }
    }
    if !m.disabled(DSBL_DAMPER) {
        for i in 0..nv {
            let damping = m.dof_damping[i];
            if damping != 0.0 {
                let v = d.qvel[i];
                d.qfrc_damper[i] = -v * damping;
            }
        }
    }
    for i in 0..nv {
        d.qfrc_passive[i] = d.qfrc_spring[i] + d.qfrc_damper[i];
    }
}
