//! 전방 동역학(mj_forward)과 적분(mj_step: Euler · implicitfast). MuJoCo engine_forward.c 순서 그대로.

use crate::data::Data;
use crate::math::*;
use crate::model::*;
use crate::smooth;
use crate::spec::JNT_FREE;

fn bad(v: &[f64]) -> bool {
    v.iter().any(|&x| is_bad(x))
}

/// mj_checkPos / mj_checkVel / mj_checkAcc: 나쁜 값이면 상태를 되돌린다 (MuJoCo autoreset)
fn check(m: &Model, d: &mut Data, which: u8) {
    let b = match which {
        0 => bad(&d.qpos),
        1 => bad(&d.qvel),
        _ => bad(&d.qacc),
    };
    if b {
        d.warnings += 1;
        if !m.disabled(DSBL_AUTORESET_) {
            let ctrl = d.ctrl.clone();
            d.reset(m);
            d.ctrl = ctrl;
        }
        if which == 2 {
            fwd_position(m, d);
            fwd_velocity(m, d);
            fwd_actuation(m, d);
            fwd_acceleration(m, d);
            crate::solver::fwd_constraint(m, d);
        }
    }
}
const DSBL_AUTORESET_: i32 = 1 << 16;

pub fn fwd_position(m: &Model, d: &mut Data) {
    smooth::kinematics(m, d);
    smooth::com_pos(m, d);
    smooth::crb(m, d);
    smooth::factor_m(m, d);
    crate::collision::collision(m, d);
    crate::constraint::make_constraint(m, d);
    crate::solver::island(m, d);
    smooth::transmission(m, d);
}

pub fn fwd_velocity(m: &Model, d: &mut Data) {
    if !m.disabled(DSBL_ACTUATION) {
        smooth::actuator_velocity(m, d);
    } else {
        d.actuator_velocity.fill(0.0);
    }
    smooth::com_vel(m, d);
    smooth::passive(m, d);
    crate::constraint::reference_constraint(m, d);
    smooth::rne_bias(m, d);
}

/// mj_fwdActuation (위치 구동기: gain 고정 + affine bias)
pub fn fwd_actuation(m: &Model, d: &mut Data) {
    let nu = m.nu;
    d.actuator_force.fill(0.0);
    if nu == 0 || m.disabled(DSBL_ACTUATION) {
        d.qfrc_actuator.fill(0.0);
        return;
    }
    let mut ctrl = d.ctrl.clone();
    if !m.disabled(DSBL_CLAMPCTRL) {
        for i in 0..nu {
            if m.actuator_ctrllimited[i] != 0 {
                ctrl[i] = clip(ctrl[i], m.actuator_ctrlrange[2 * i], m.actuator_ctrlrange[2 * i + 1]);
            }
        }
    }
    if ctrl.iter().any(|&x| is_bad(x)) {
        d.warnings += 1;
        ctrl.fill(0.0);
    }
    for i in 0..nu {
        let gain = m.actuator_gainprm[10 * i];
        let mut f = gain * ctrl[i];
        let bp = &m.actuator_biasprm[10 * i..];
        let bias = if m.actuator_biastype[i] == 1 { bp[0] + bp[1] * d.actuator_length[i] + bp[2] * d.actuator_velocity[i] } else { 0.0 };
        f += bias;
        d.actuator_force[i] = f;
    }
    for i in 0..nu {
        if m.actuator_forcelimited[i] != 0 {
            d.actuator_force[i] = clip(d.actuator_force[i], m.actuator_forcerange[2 * i], m.actuator_forcerange[2 * i + 1]);
        }
    }
    d.qfrc_actuator.fill(0.0);
    for i in 0..nu {
        let s = d.actuator_force[i];
        if s == 0.0 {
            continue;
        }
        let dof = m.jnt_dofadr[m.actuator_trnid[2 * i] as usize] as usize;
        d.qfrc_actuator[dof] += m.actuator_gear[6 * i] * s;
    }
}

/// mj_fwdAcceleration
pub fn fwd_acceleration(m: &Model, d: &mut Data) {
    for i in 0..m.nv {
        d.qfrc_smooth[i] = d.qfrc_passive[i] - d.qfrc_bias[i];
    }
    for i in 0..m.nv {
        d.qfrc_smooth[i] += d.qfrc_applied[i];
    }
    for i in 0..m.nv {
        d.qfrc_smooth[i] += d.qfrc_actuator[i];
    }
    xfrc_accumulate(m, d);
    d.qacc_smooth.copy_from_slice(&d.qfrc_smooth);
    let mut x = std::mem::take(&mut d.qacc_smooth);
    smooth::solve_m(m, d, &mut x, 1);
    d.qacc_smooth = x;
}

/// mj_xfrcAccumulate: body 에 건 외력(xfrc_applied) 을 관절 공간으로
fn xfrc_accumulate(m: &Model, d: &mut Data) {
    let nv = m.nv;
    let mut jacp = vec![0.0; 3 * nv];
    let mut jacr = vec![0.0; 3 * nv];
    for b in 1..m.nbody {
        let f = &d.xfrc_applied[6 * b..6 * b + 6];
        if f.iter().all(|&x| x == 0.0) {
            continue;
        }
        let f = [f[0], f[1], f[2], f[3], f[4], f[5]];
        let p = v3(&d.xipos[3 * b..]);
        smooth::jac(m, d, Some(&mut jacp), Some(&mut jacr), &p, b);
        for i in 0..nv {
            let mut s = 0.0;
            for k in 0..3 {
                s += jacp[k * nv + i] * f[k] + jacr[k * nv + i] * f[3 + k];
            }
            d.qfrc_smooth[i] += s;
        }
    }
}

pub fn forward(m: &Model, d: &mut Data) {
    fwd_position(m, d);
    fwd_velocity(m, d);
    fwd_actuation(m, d);
    fwd_acceleration(m, d);
    crate::solver::fwd_constraint(m, d);
}

/// 다음 상태로: qvel += h*qacc, qpos 적분, 시간, warmstart 저장
fn advance(m: &Model, d: &mut Data, qacc: &[f64]) {
    let h = m.opt.timestep;
    for i in 0..m.nv {
        d.qvel[i] += qacc[i] * h;
    }
    for b in 1..m.nbody {
        let start = m.body_jntadr[b];
        for j in 0..m.body_jntnum[b] as usize {
            let j = start as usize + j;
            let padr = m.jnt_qposadr[j] as usize;
            let vadr = m.jnt_dofadr[j] as usize;
            match m.jnt_type[j] {
                JNT_FREE => {
                    for i in 0..3 {
                        d.qpos[padr + i] += h * d.qvel[vadr + i];
                    }
                    let v = v3(&d.qvel[vadr + 3..]);
                    quat_integrate(&mut d.qpos[padr + 3..padr + 7], &v, h);
                }
                1 => {
                    let v = v3(&d.qvel[vadr..]);
                    quat_integrate(&mut d.qpos[padr..padr + 4], &v, h);
                }
                _ => d.qpos[padr] += h * d.qvel[vadr],
            }
        }
    }
    d.time += h;
    d.qacc_warmstart.copy_from_slice(&d.qacc);
}

fn euler(m: &Model, d: &mut Data) {
    let nv = m.nv;
    let damping = !m.disabled(DSBL_EULERDAMP) && !m.disabled(DSBL_DAMPER) && m.dof_damping.iter().any(|&x| x > 0.0);
    if !damping {
        let qacc = d.qacc.clone();
        advance(m, d, &qacc);
        return;
    }
    d.qH.copy_from_slice(&d.M);
    for i in 0..nv {
        let adr = (m.M_rowadr[i] + m.M_rownnz[i] - 1) as usize;
        d.qH[adr] += m.opt.timestep * m.dof_damping[i];
    }
    let mut qh = std::mem::take(&mut d.qH);
    let mut qhd = std::mem::take(&mut d.qHDiagInv);
    if smooth::factor_i(m, &mut qh, &mut qhd) >= 0 {
        d.warnings += 1;
    }
    let mut qacc: Vec<f64> = (0..nv).map(|i| d.qfrc_smooth[i] + d.qfrc_constraint[i]).collect();
    smooth::solve_ld(m, &mut qacc, &qh, &qhd, 1);
    d.qH = qh;
    d.qHDiagInv = qhd;
    advance(m, d, &qacc);
}

/// mjd_actuatorDerivSkip: 힘이 forcerange 에 걸렸으면 도함수를 뺀다
fn actuator_deriv_skip(m: &Model, d: &Data, i: usize) -> bool {
    if m.actuator_forcelimited[i] != 0 {
        let f = d.actuator_force[i];
        if f <= m.actuator_forcerange[2 * i] || f >= m.actuator_forcerange[2 * i + 1] {
            return true;
        }
    }
    false
}

fn implicitfast(m: &Model, d: &mut Data) {
    let nv = m.nv;
    let h = m.opt.timestep;
    let qfrc: Vec<f64> = (0..nv).map(|i| d.qfrc_smooth[i] + d.qfrc_constraint[i]).collect();
    // qDeriv 대각: 구동기 kv, dof 감쇠 (이 모델들에서 비대각은 0)
    d.qDeriv_diag.fill(0.0);
    if !m.disabled(DSBL_ACTUATION) {
        for i in 0..m.nu {
            if actuator_deriv_skip(m, d, i) {
                continue;
            }
            let bias_vel = if m.actuator_biastype[i] == 1 { m.actuator_biasprm[10 * i + 2] } else { 0.0 };
            if bias_vel != 0.0 {
                let dof = m.jnt_dofadr[m.actuator_trnid[2 * i] as usize] as usize;
                let g = m.actuator_gear[6 * i];
                d.qDeriv_diag[dof] += g * (g * bias_vel);
            }
        }
    }
    if !(m.disabled(DSBL_SPRING) && m.disabled(DSBL_DAMPER)) && !m.disabled(DSBL_DAMPER) {
        for i in 0..nv {
            d.qDeriv_diag[i] -= m.dof_damping[i];
        }
    }
    // qH = M - h*qDeriv
    for i in 0..nv {
        let a = m.M_rowadr[i] as usize;
        let n = m.M_rownnz[i] as usize;
        for k in 0..n {
            let v = if k == n - 1 { d.qDeriv_diag[i] } else { 0.0 };
            d.qH[a + k] = d.M[a + k] + v * -h;
        }
    }
    // 독립 free body: 행을 M 으로
    let free: Vec<usize> = (0..m.njnt).filter(|&j| m.jnt_type[j] == JNT_FREE && is_free_body(m, m.jnt_bodyid[j] as usize)).collect();
    for &j in &free {
        let adr = m.jnt_dofadr[j] as usize;
        for r in 0..6 {
            let a = m.M_rowadr[adr + r] as usize;
            let n = m.M_rownnz[adr + r] as usize;
            d.qH[a..a + n].copy_from_slice(&d.M[a..a + n]);
        }
    }
    let mut qh = std::mem::take(&mut d.qH);
    let mut qhd = std::mem::take(&mut d.qHDiagInv);
    if smooth::factor_i(m, &mut qh, &mut qhd) >= 0 {
        d.warnings += 1;
    }
    let mut qacc = qfrc.clone();
    smooth::solve_ld(m, &mut qacc, &qh, &qhd, 1);
    d.qH = qh;
    d.qHDiagInv = qhd;
    for &j in &free {
        let mut a = free_mhat(m, d, j, h);
        let mut piv = [0usize; 6];
        if factor_lu6(&mut a, &mut piv) {
            let adr = m.jnt_dofadr[j] as usize;
            let x = solve_lu6(&a, &qfrc[adr..adr + 6], &piv);
            qacc[adr..adr + 6].copy_from_slice(&x);
        }
    }
    advance(m, d, &qacc);
}

/// mj_isFreeBody
pub fn is_free_body(m: &Model, body: usize) -> bool {
    if m.body_jntnum[body] != 1 || m.jnt_type[m.body_jntadr[body] as usize] != JNT_FREE {
        return false;
    }
    let adr = m.jnt_dofadr[m.body_jntadr[body] as usize] as usize;
    m.tree_dofnum[m.dof_treeid[adr] as usize] == 6
}

/// mjd_freeMhat (implicit 계열)
fn free_mhat(m: &Model, d: &Data, jnt: usize, h: f64) -> [f64; 36] {
    let body = m.jnt_bodyid[jnt] as usize;
    let adr = m.jnt_dofadr[jnt] as usize;
    let mut a = [0.0; 36];
    for r in 0..6 {
        let ra = m.M_rowadr[adr + r] as usize;
        for k in 0..m.M_rownnz[adr + r] as usize {
            let c = m.M_colind[ra + k] as usize - adr;
            a[6 * r + c] = d.M[ra + k];
            a[6 * c + r] = d.M[ra + k];
        }
    }
    // A -= h*qDeriv (자유 물체 블록: 대각만)
    for r in 0..6 {
        for c in 0..6 {
            let q = if r == c { d.qDeriv_diag[adr + r] } else { 0.0 };
            a[6 * r + c] -= h * q;
        }
    }
    // mjd_freeBias_vel
    let crb = &d.crb[10 * body..];
    let mass = crb[9];
    let iw = [crb[0], crb[3], crb[4], crb[3], crb[1], crb[5], crb[4], crb[5], crb[2]];
    let s = sub3(&d.subtree_com[3 * body..], &d.xpos[3 * body..]);
    let rm = &d.xmat[9 * body..9 * body + 9];
    let w = mul_mat_vec3(rm, &d.qvel[adr + 3..]);
    let ws = cross(&w, &s);
    let iww = mul_mat_vec3(&iw, &w);
    let wds = w[0] * s[0] + w[1] * s[1] + w[2] * s[2];
    let k = [
        s[0] * w[0] - wds,
        s[0] * w[1] - ws[2],
        s[0] * w[2] + ws[1],
        s[1] * w[0] + ws[2],
        s[1] * w[1] - wds,
        s[1] * w[2] - ws[0],
        s[2] * w[0] - ws[1],
        s[2] * w[1] + ws[0],
        s[2] * w[2] - wds,
    ];
    let lin = mul_mat_mat3(&k, rm);
    let mut cm = [0.0; 9];
    for c in 0..3 {
        let sk0 = s[1] * k[6 + c] - s[2] * k[3 + c];
        let sk1 = s[2] * k[c] - s[0] * k[6 + c];
        let sk2 = s[0] * k[3 + c] - s[1] * k[c];
        let wi0 = w[1] * iw[6 + c] - w[2] * iw[3 + c];
        let wi1 = w[2] * iw[c] - w[0] * iw[6 + c];
        let wi2 = w[0] * iw[3 + c] - w[1] * iw[c];
        cm[c] = -mass * sk0 + wi0 + (if c == 1 { iww[2] } else if c == 2 { -iww[1] } else { 0.0 });
        cm[3 + c] = -mass * sk1 + wi1 + (if c == 0 { -iww[2] } else if c == 2 { iww[0] } else { 0.0 });
        cm[6 + c] = -mass * sk2 + wi2 + (if c == 0 { iww[1] } else if c == 1 { -iww[0] } else { 0.0 });
    }
    let tmp = mul_mat_t_mat3(rm, &cm);
    let rot = mul_mat_mat3(&tmp, rm);
    let mut b = [0.0; 36];
    for r in 0..3 {
        for c in 0..3 {
            b[6 * r + 3 + c] = -mass * lin[3 * r + c];
            b[6 * (r + 3) + 3 + c] = rot[3 * r + c];
        }
    }
    for i in 0..36 {
        a[i] += b[i] * h;
    }
    a
}

fn factor_lu6(a: &mut [f64; 36], piv: &mut [usize; 6]) -> bool {
    for k in 0..6 {
        piv[k] = k;
        let mut maxv = a[k * 6 + k].abs();
        let mut maxr = k;
        for i in k + 1..6 {
            let v = a[i * 6 + k].abs();
            if v > maxv {
                maxv = v;
                maxr = i;
            }
        }
        if maxv < MINVAL {
            return false;
        }
        if maxr != k {
            piv[k] = maxr;
            for j in 0..6 {
                a.swap(k * 6 + j, maxr * 6 + j);
            }
        }
        let dinv = 1.0 / a[k * 6 + k];
        for i in k + 1..6 {
            a[i * 6 + k] *= dinv;
            let aik = a[i * 6 + k];
            for j in k + 1..6 {
                a[i * 6 + j] -= aik * a[k * 6 + j];
            }
        }
    }
    true
}

fn solve_lu6(lu: &[f64; 36], b: &[f64], piv: &[usize; 6]) -> [f64; 6] {
    let mut x = [b[0], b[1], b[2], b[3], b[4], b[5]];
    for i in 0..6 {
        if piv[i] != i {
            x.swap(i, piv[i]);
        }
        for j in 0..i {
            x[i] -= lu[i * 6 + j] * x[j];
        }
    }
    for i in (0..6).rev() {
        for j in i + 1..6 {
            x[i] -= lu[i * 6 + j] * x[j];
        }
        x[i] /= lu[i * 6 + i];
    }
    x
}

/// mj_step
pub fn step(m: &Model, d: &mut Data) {
    check(m, d, 0);
    check(m, d, 1);
    forward(m, d);
    check(m, d, 2);
    match m.opt.integrator {
        INT_IMPLICITFAST => implicitfast(m, d),
        _ => euler(m, d),
    }
}
