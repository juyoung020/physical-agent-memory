//! 구속 만들기 (MuJoCo engine_core_constraint.c): dof 마찰 손실 · 관절 한계 · 접촉(피라미드/타원 원뿔),
//! 근사 대각(diagApprox), 임피던스(solref/solimp → K·B·I·P, R, D), 기준 가속도 aref.
//! Jacobian 은 조밀(nefc x nv) 행렬 하나다.

use crate::data::*;
use crate::math::*;
use crate::model::*;
use crate::smooth;
use crate::spec::{JNT_HINGE, JNT_SLIDE};

struct Builder<'a> {
    d: &'a mut Data,
    nv: usize,
}

impl Builder<'_> {
    /// mj_addConstraint (조밀): 접촉이 아닌데 Jacobian 이 모두 0 이면 버린다
    fn add(&mut self, jac: &[f64], pos: Option<&[f64]>, margin: Option<&[f64]>, frictionloss: f64, size: usize, typ: i32, id: i32) {
        let nv = self.nv;
        let contact = typ == CNSTR_CONTACT_FRICTIONLESS || typ == CNSTR_CONTACT_PYRAMIDAL || typ == CNSTR_CONTACT_ELLIPTIC;
        if !contact && jac[..size * nv].iter().all(|&x| x == 0.0) {
            return;
        }
        let d = &mut *self.d;
        d.efc_J.extend_from_slice(&jac[..size * nv]);
        for i in 0..size {
            d.efc_pos.push(pos.map(|p| p[i]).unwrap_or(0.0));
            d.efc_margin.push(margin.map(|p| p[i]).unwrap_or(0.0));
            d.efc_frictionloss.push(frictionloss);
            d.efc_type.push(typ);
            d.efc_id.push(id);
        }
        d.nefc += size;
        if typ == CNSTR_EQUALITY {
            d.ne += size;
        } else if typ == CNSTR_FRICTION_DOF || typ == CNSTR_FRICTION_TENDON {
            d.nf += size;
        } else if typ == CNSTR_LIMIT_JOINT || typ == CNSTR_LIMIT_TENDON {
            d.nl += size;
        }
    }
}

fn clear(d: &mut Data) {
    d.ne = 0;
    d.nf = 0;
    d.nl = 0;
    d.nefc = 0;
    d.efc_J.clear();
    d.efc_pos.clear();
    d.efc_margin.clear();
    d.efc_frictionloss.clear();
    d.efc_type.clear();
    d.efc_id.clear();
}

/// mj_makeConstraint
pub fn make_constraint(m: &Model, d: &mut Data) {
    clear(d);
    if !m.disabled(DSBL_CONSTRAINT) {
        let nv = m.nv;
        let mut b = Builder { d, nv };
        let mut jac = vec![0.0; 6 * nv.max(1)];
        // dof 마찰 손실
        if !m.disabled(DSBL_FRICTIONLOSS) {
            for i in 0..nv {
                if m.dof_frictionloss[i] == 0.0 {
                    continue;
                }
                jac[..nv].fill(0.0);
                jac[i] = 1.0;
                b.add(&jac, None, None, m.dof_frictionloss[i], 1, CNSTR_FRICTION_DOF, i as i32);
            }
        }
        // 관절 한계
        if !m.disabled(DSBL_LIMIT) {
            for i in 0..m.njnt {
                if m.jnt_limited[i] == 0 {
                    continue;
                }
                let margin = m.jnt_margin[i];
                let t = m.jnt_type[i];
                if t == JNT_SLIDE || t == JNT_HINGE {
                    let value = b.d.qpos[m.jnt_qposadr[i] as usize];
                    for side in [-1i32, 1] {
                        let dist = side as f64 * (m.jnt_range[2 * i + ((side + 1) / 2) as usize] - value);
                        if dist < margin {
                            jac[..nv].fill(0.0);
                            jac[m.jnt_dofadr[i] as usize] = -(side as f64);
                            b.add(&jac, Some(&[dist]), Some(&[margin]), 0.0, 1, CNSTR_LIMIT_JOINT, i as i32);
                        }
                    }
                }
                // ball 관절 한계는 이 모델들에 없다
            }
        }
        // 접촉
        instantiate_contact(m, &mut b);
        let d = b.d;
        if d.nefc > 0 {
            diag_approx(m, d);
            make_impedance(m, d);
        }
    }
    let n = d.nefc;
    d.efc_vel.resize(n, 0.0);
    d.efc_aref.resize(n, 0.0);
    d.efc_b.resize(n, 0.0);
    d.efc_force.resize(n, 0.0);
    d.efc_state.resize(n, 0);
}

fn instantiate_contact(m: &Model, b: &mut Builder) {
    let nv = m.nv;
    if m.disabled(DSBL_CONTACT) || b.d.contact.is_empty() || nv == 0 {
        return;
    }
    let pyramid = m.opt.cone == CONE_PYRAMIDAL;
    let mut jac1p = vec![0.0; 3 * nv];
    let mut jac2p = vec![0.0; 3 * nv];
    let mut jac1r = vec![0.0; 3 * nv];
    let mut jac2r = vec![0.0; 3 * nv];
    let mut jacdifp = vec![0.0; 3 * nv];
    let mut jacdifr = vec![0.0; 3 * nv];
    let mut jac = vec![0.0; 6 * nv];
    for i in 0..b.d.contact.len() {
        if b.d.contact[i].exclude != 0 {
            continue;
        }
        let con = b.d.contact[i].clone();
        let dim = con.dim as usize;
        b.d.contact[i].efc_address = b.d.nefc as i32;
        // mj_contactJacobian: 몸체 하나씩
        let b1 = m.geom_bodyid[con.geom[0] as usize] as usize;
        let b2 = m.geom_bodyid[con.geom[1] as usize] as usize;
        let w1 = if m.body_treeid[b1] >= 0 { m.body_weldid[b1] } else { 0 };
        let w2 = if m.body_treeid[b2] >= 0 { m.body_weldid[b2] } else { 0 };
        if w1 == w2 {
            b.d.contact[i].efc_address = -1;
            b.d.contact[i].exclude = 3;
            continue;
        }
        {
            let d = &*b.d;
            if dim > 3 {
                smooth::jac(m, d, Some(&mut jac1p), Some(&mut jac1r), &con.pos, b1);
                smooth::jac(m, d, Some(&mut jac2p), Some(&mut jac2r), &con.pos, b2);
                for k in 0..3 * nv {
                    jacdifr[k] = jac2r[k] - jac1r[k];
                }
            } else {
                smooth::jac(m, d, Some(&mut jac1p), None, &con.pos, b1);
                smooth::jac(m, d, Some(&mut jac2p), None, &con.pos, b2);
            }
            for k in 0..3 * nv {
                jacdifp[k] = jac2p[k] - jac1p[k];
            }
        }
        // 접촉 좌표로 회전: jac = frame * jacdif (mju_mulMatMat)
        let rows = if dim > 1 { 3 } else { 1 };
        mul_mat_mat(&mut jac[..rows * nv], &con.frame, &jacdifp, rows, 3, nv);
        if dim > 3 {
            mul_mat_mat(&mut jac[3 * nv..3 * nv + (dim - 3) * nv], &con.frame, &jacdifr, dim - 3, 3, nv);
        }
        if dim == 1 {
            b.add(&jac, Some(&[con.dist]), Some(&[con.includemargin]), 0.0, 1, CNSTR_CONTACT_FRICTIONLESS, i as i32);
        } else if pyramid {
            let cpos = [con.dist, con.dist];
            let cmargin = [con.includemargin, con.includemargin];
            let mut pair = vec![0.0; 2 * nv];
            for k in 1..dim {
                let f = con.friction[k - 1];
                for c in 0..nv {
                    pair[c] = jac[c] + jac[k * nv + c] * f;
                    pair[nv + c] = jac[c] + jac[k * nv + c] * -f;
                }
                b.add(&pair, Some(&cpos), Some(&cmargin), 0.0, 2, CNSTR_CONTACT_PYRAMIDAL, i as i32);
            }
        } else {
            let mut cpos = [0.0; 6];
            let mut cmargin = [0.0; 6];
            cpos[0] = con.dist;
            cmargin[0] = con.includemargin;
            b.add(&jac, Some(&cpos), Some(&cmargin), 0.0, dim, CNSTR_CONTACT_ELLIPTIC, i as i32);
        }
    }
}

/// mju_mulMatMat: res(r1 x c2) = mat1(r1 x c1) * mat2(c1 x c2)
fn mul_mat_mat(res: &mut [f64], m1: &[f64], m2: &[f64], r1: usize, c1: usize, c2: usize) {
    res[..r1 * c2].fill(0.0);
    for i in 0..r1 {
        for k in 0..c1 {
            let t = m1[i * c1 + k];
            if t != 0.0 {
                for j in 0..c2 {
                    res[i * c2 + j] += m2[k * c2 + j] * t;
                }
            }
        }
    }
}

/// mj_diagApprox
fn diag_approx(m: &Model, d: &mut Data) {
    let n = d.nefc;
    d.efc_diagApprox.resize(n, 0.0);
    let mut i = 0;
    while i < n {
        let id = d.efc_id[i] as usize;
        match d.efc_type[i] {
            CNSTR_FRICTION_DOF => d.efc_diagApprox[i] = m.dof_invweight0[id],
            CNSTR_LIMIT_JOINT => d.efc_diagApprox[i] = m.dof_invweight0[m.jnt_dofadr[id] as usize],
            CNSTR_CONTACT_FRICTIONLESS | CNSTR_CONTACT_PYRAMIDAL | CNSTR_CONTACT_ELLIPTIC => {
                let con = &d.contact[id];
                let dim = con.dim as usize;
                let mut tran = 0.0;
                let mut rot = 0.0;
                for side in 0..2 {
                    let bid = m.geom_bodyid[con.geom[side] as usize] as usize;
                    tran += m.body_invweight0[2 * bid] * 1.0;
                    rot += m.body_invweight0[2 * bid + 1] * 1.0;
                }
                let t = d.efc_type[i];
                if t == CNSTR_CONTACT_FRICTIONLESS {
                    d.efc_diagApprox[i] = tran;
                } else if t == CNSTR_CONTACT_ELLIPTIC {
                    for j in 0..dim {
                        d.efc_diagApprox[i + j] = if j < 3 { tran } else { rot };
                    }
                    i += dim - 1;
                } else {
                    for j in 0..dim - 1 {
                        let fri = con.friction[j];
                        let v = tran + fri * fri * (if j < 2 { tran } else { rot });
                        d.efc_diagApprox[i + 2 * j] = v;
                        d.efc_diagApprox[i + 2 * j + 1] = v;
                    }
                    i += 2 * dim - 3;
                }
            }
            _ => {}
        }
        i += 1;
    }
}

fn getsolparam(m: &Model, d: &Data, i: usize) -> ([f64; 2], [f64; 2], [f64; 5]) {
    let id = d.efc_id[i] as usize;
    let mut srf = [0.0; 2];
    let (mut sr, mut si) = match d.efc_type[i] {
        CNSTR_LIMIT_JOINT => ([m.jnt_solref[2 * id], m.jnt_solref[2 * id + 1]], m.jnt_solimp[5 * id..5 * id + 5].try_into().unwrap()),
        CNSTR_FRICTION_DOF => ([m.dof_solref[2 * id], m.dof_solref[2 * id + 1]], m.dof_solimp[5 * id..5 * id + 5].try_into().unwrap()),
        _ => {
            let c = &d.contact[id];
            srf = c.solreffriction;
            (c.solref, c.solimp)
        }
    };
    if (sr[0] > 0.0) ^ (sr[1] > 0.0) {
        sr = crate::spec::DEFAULT_SOLREF;
    }
    if !m.disabled(DSBL_REFSAFE) && sr[0] > 0.0 {
        sr[0] = mju_max(sr[0], 2.0 * m.opt.timestep);
    }
    if (srf[0] > 0.0) ^ (srf[1] > 0.0) {
        srf = [0.0; 2];
    }
    if !m.disabled(DSBL_REFSAFE) && srf[0] > 0.0 {
        srf[0] = mju_max(srf[0], 2.0 * m.opt.timestep);
    }
    si[0] = mju_min(MAXIMP, mju_max(MINIMP, si[0]));
    si[1] = mju_min(MAXIMP, mju_max(MINIMP, si[1]));
    si[2] = mju_max(0.0, si[2]);
    si[3] = mju_min(MAXIMP, mju_max(MINIMP, si[3]));
    si[4] = mju_max(1.0, si[4]);
    (sr, srf, si)
}

fn power(a: f64, b: f64) -> f64 {
    if b == 1.0 {
        a
    } else if b == 2.0 {
        a * a
    } else {
        pow(a, b)
    }
}

fn getimpedance(si: &[f64; 5], pos: f64, margin: f64) -> (f64, f64) {
    if si[0] == si[1] || si[2] <= MINVAL {
        return (0.5 * (si[0] + si[1]), 0.0);
    }
    let mut x = (pos - margin) / si[2];
    let mut sgn = 1.0;
    if x < 0.0 {
        x = -x;
        sgn = -1.0;
    }
    if x >= 1.0 || x <= 0.0 {
        return (if x >= 1.0 { si[1] } else { si[0] }, 0.0);
    }
    let (y, yp);
    if si[4] == 1.0 {
        y = x;
        yp = 1.0;
    } else if x <= si[3] {
        let a = 1.0 / power(si[3], si[4] - 1.0);
        y = a * power(x, si[4]);
        yp = si[4] * a * power(x, si[4] - 1.0);
    } else {
        let b = 1.0 / power(1.0 - si[3], si[4] - 1.0);
        y = 1.0 - b * power(1.0 - x, si[4]);
        yp = si[4] * b * power(1.0 - x, si[4] - 1.0);
    }
    (si[0] + y * (si[1] - si[0]), yp * sgn * (si[1] - si[0]) / si[2])
}

/// mj_makeImpedance
fn make_impedance(m: &Model, d: &mut Data) {
    let n = d.nefc;
    d.efc_R.resize(n, 0.0);
    d.efc_D.resize(n, 0.0);
    d.efc_KBIP.resize(4 * n, 0.0);
    let mut i = 0;
    while i < n {
        let (sr, srf, si) = getsolparam(m, d, i);
        let id = d.efc_id[i] as usize;
        let mut pos = d.efc_pos[i];
        let dim = match d.efc_type[i] {
            CNSTR_CONTACT_ELLIPTIC => d.contact[id].dim as usize,
            CNSTR_CONTACT_PYRAMIDAL => 2 * (d.contact[id].dim as usize - 1),
            _ => 1,
        };
        let _ = &mut pos;
        let (imp, impp) = getimpedance(&si, pos, d.efc_margin[i]);
        for j in 0..dim {
            d.efc_R[i + j] = mju_max(MINVAL, (1.0 - imp) * d.efc_diagApprox[i + j] / imp);
            let tp = d.efc_type[i + j];
            let ef = tp == CNSTR_CONTACT_ELLIPTIC && j > 0;
            let r = if ef && (srf[0] != 0.0 || srf[1] != 0.0) { srf } else { sr };
            let k = &mut d.efc_KBIP[4 * (i + j)..4 * (i + j) + 4];
            if tp == CNSTR_FRICTION_DOF || tp == CNSTR_FRICTION_TENDON || ef {
                k[0] = 0.0;
            } else if r[0] > 0.0 {
                k[0] = 1.0 / mju_max(MINVAL, si[1] * si[1] * r[0] * r[0] * r[1] * r[1]);
            } else {
                k[0] = -r[0] / mju_max(MINVAL, si[1] * si[1]);
            }
            if r[1] > 0.0 {
                k[1] = 2.0 / mju_max(MINVAL, si[1] * r[0]);
            } else {
                k[1] = -r[1] / mju_max(MINVAL, si[1]);
            }
            k[2] = imp;
            k[3] = impp;
        }
        i += dim;
    }
    let mut i = d.ne + d.nf;
    while i < n {
        let t = d.efc_type[i];
        if t == CNSTR_CONTACT_PYRAMIDAL || t == CNSTR_CONTACT_ELLIPTIC {
            let id = d.efc_id[i] as usize;
            let dim = d.contact[id].dim as usize;
            let fr = d.contact[id].friction;
            d.efc_R[i + 1] = d.efc_R[i] / mju_max(MINVAL, m.opt.impratio);
            d.contact[id].mu = fr[0] * sqrt(d.efc_R[i + 1] / d.efc_R[i]);
            if t == CNSTR_CONTACT_ELLIPTIC {
                for j in 1..dim - 1 {
                    d.efc_R[i + j + 1] = d.efc_R[i + 1] * fr[0] * fr[0] / (fr[j] * fr[j]);
                }
                i += dim - 1;
            } else {
                let mu = d.contact[id].mu;
                let rpy = 2.0 * mu * mu * d.efc_R[i];
                for j in 0..2 * (dim - 1) {
                    d.efc_R[i + j] = rpy;
                }
                i += 2 * (dim - 1) - 1;
            }
        }
        i += 1;
    }
    for i in 0..n {
        d.efc_D[i] = 1.0 / d.efc_R[i];
    }
    for i in 0..n {
        d.efc_diagApprox[i] = d.efc_R[i] * d.efc_KBIP[4 * i + 2] / (1.0 - d.efc_KBIP[4 * i + 2]);
    }
}

/// mj_referenceConstraint: efc_vel = J*qvel, aref = -B*vel - K*I*(pos-margin)
pub fn reference_constraint(m: &Model, d: &mut Data) {
    let n = d.nefc;
    let nv = m.nv;
    for i in 0..n {
        d.efc_vel[i] = dot(&d.efc_J[i * nv..], &d.qvel, nv);
    }
    for i in 0..n {
        let k = &d.efc_KBIP[4 * i..4 * i + 4];
        d.efc_aref[i] = -k[1] * d.efc_vel[i] - k[0] * k[2] * (d.efc_pos[i] - d.efc_margin[i] + 0.0 * d.efc_vel[i]);
    }
}
