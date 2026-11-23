//! 구속 풀이: 섬(island) 찾기 · warmstart · Newton (MuJoCo engine_island.c, engine_forward.c
//! fwdConstraint, engine_solver.c mj_solPrimal, engine_core_constraint.c mj_constraintUpdate).
//! Jacobian 은 항상 조밀(nefc x nv)이다. MuJoCo 는 nv >= 60 이면 희소 경로를 쓰므로 그때는
//! 덧셈 순서가 달라 마지막 자리까지 같지는 않다(알고리즘은 같다).

use crate::data::*;
use crate::math::{dot, norm, MINVAL};
use crate::model::*;

const NISLAND: usize = 20;

/// 섬 구조 (MuJoCo mjData 의 island 배열들)
#[derive(Clone, Debug, Default)]
pub struct Islands {
    pub nidof: usize,
    pub tree_island: Vec<i32>,
    pub island_nv: Vec<usize>,
    pub island_idofadr: Vec<usize>,
    pub island_ne: Vec<usize>,
    pub island_nf: Vec<usize>,
    pub island_nefc: Vec<usize>,
    pub island_iefcadr: Vec<usize>,
    pub dof_island: Vec<i32>,
    pub map_dof2idof: Vec<usize>,
    pub map_idof2dof: Vec<usize>,
    pub efc_island: Vec<i32>,
    pub map_efc2iefc: Vec<usize>,
    pub map_iefc2efc: Vec<usize>,
    /// 섬별 Newton 반복 수 (앞 20 개)
    pub solver_niter: Vec<i32>,
}

// ------------------------------------------------------------------ mj_island

fn dsu_root(parent: &mut [i32], mut tree: usize) -> usize {
    let mut root = tree;
    while parent[root] as usize != root {
        root = parent[root] as usize;
    }
    while parent[tree] as usize != tree {
        let next = parent[tree] as usize;
        parent[tree] = root as i32;
        tree = next;
    }
    root
}

fn dsu_merge(parent: &mut [i32], mut t1: i32, mut t2: i32) {
    if t1 == -1 && t2 == -1 {
        return;
    }
    if t1 == -1 {
        t1 = t2;
    }
    if t2 == -1 {
        t2 = t1;
    }
    let (a, b) = (t1 as usize, t2 as usize);
    if parent[a] == -1 {
        parent[a] = t1;
    }
    if parent[b] == -1 {
        parent[b] = t2;
    }
    if parent[a] == parent[b] {
        return;
    }
    let r1 = dsu_root(parent, a);
    let r2 = dsu_root(parent, b);
    if r1 < r2 {
        parent[r2] = r1 as i32;
    } else if r2 < r1 {
        parent[r1] = r2 as i32;
    }
}

/// 구속 행 i 가 닿는 트리들 (treeIterInit + treeNext, 조밀 Jacobian)
fn constraint_trees(m: &Model, d: &Data, i: usize) -> Vec<i32> {
    let t = d.efc_type[i];
    let id = d.efc_id[i] as usize;
    if t == CNSTR_FRICTION_DOF {
        return vec![m.dof_treeid[id]];
    }
    if t == CNSTR_LIMIT_JOINT {
        return vec![m.dof_treeid[m.jnt_dofadr[id] as usize]];
    }
    // 일반 훑기
    let nv = m.nv;
    let row = &d.efc_J[i * nv..i * nv + nv];
    let mut out = Vec::new();
    let mut prev = -1i32;
    let mut j = 0usize;
    while j < nv {
        if row[j] != 0.0 {
            let tj = m.dof_treeid[j];
            if tj != prev {
                out.push(tj);
                prev = tj;
                j += 1;
                continue;
            }
            j = (m.tree_dofadr[tj as usize] + m.tree_dofnum[tj as usize] - 1) as usize;
        }
        j += 1;
    }
    out
}

pub fn island(m: &Model, d: &mut Data) {
    let nv = m.nv;
    let nefc = d.nefc;
    let ntree = m.ntree;
    let isl = &mut d.isl;
    isl.nidof = 0;
    d.nisland = 0;
    if m.disabled(DSBL_ISLAND) || nefc == 0 {
        return;
    }
    let mut efc_tree = vec![-1i32; nefc];
    let mut parent = vec![-1i32; ntree];
    let (mut ptype, mut pid) = (-1, -1);
    for i in 0..nefc {
        if i > 0 && ptype == d.efc_type[i] && pid == d.efc_id[i] {
            efc_tree[i] = efc_tree[i - 1];
            continue;
        }
        ptype = d.efc_type[i];
        pid = d.efc_id[i];
        if ptype == CNSTR_CONTACT_FRICTIONLESS || ptype == CNSTR_CONTACT_PYRAMIDAL || ptype == CNSTR_CONTACT_ELLIPTIC {
            let con = &d.contact[pid as usize];
            let mut t1 = m.body_treeid[m.geom_bodyid[con.geom[0] as usize] as usize];
            let mut t2 = m.body_treeid[m.geom_bodyid[con.geom[1] as usize] as usize];
            if t1 < 0 {
                t1 = t2;
                t2 = -1;
            }
            if t1 >= 0 {
                dsu_merge(&mut parent, t1, t2);
            }
            efc_tree[i] = t1;
            continue;
        }
        let trees = constraint_trees(m, d, i);
        if trees.is_empty() {
            continue;
        }
        let t1 = trees[0];
        efc_tree[i] = if t1 >= 0 { t1 } else { trees.get(1).copied().unwrap_or(-1) };
        if trees.len() == 1 {
            dsu_merge(&mut parent, t1, -1);
        } else {
            for w in trees.windows(2) {
                dsu_merge(&mut parent, w[0], w[1]);
            }
        }
    }
    // dsuAssign
    let mut tree_island = vec![-1i32; ntree];
    let mut nisland = 0usize;
    let mut nidof = 0usize;
    for t in 0..ntree {
        if parent[t] == -1 {
            tree_island[t] = -1;
            continue;
        }
        if parent[t] as usize == t {
            tree_island[t] = nisland as i32;
            nisland += 1;
        } else {
            parent[t] = parent[parent[t] as usize];
            tree_island[t] = tree_island[parent[t] as usize];
        }
        nidof += m.tree_dofnum[t] as usize;
    }
    d.nisland = nisland;
    let isl = &mut d.isl;
    if nisland == 0 {
        return;
    }
    isl.nidof = nidof;
    isl.tree_island = tree_island.clone();
    // dof
    isl.island_nv = vec![0; nisland];
    isl.dof_island = vec![-1; nv];
    for i in 0..nv {
        let is = tree_island[m.dof_treeid[i] as usize];
        isl.dof_island[i] = is;
        if is >= 0 {
            isl.island_nv[is as usize] += 1;
        }
    }
    isl.island_idofadr = vec![0; nisland];
    for i in 1..nisland {
        isl.island_idofadr[i] = isl.island_idofadr[i - 1] + isl.island_nv[i - 1];
    }
    let mut cnt = vec![0usize; nisland + 1];
    isl.map_dof2idof = vec![0; nv];
    isl.map_idof2dof = vec![0; nv];
    for dof in 0..nv {
        let is = isl.dof_island[dof];
        let idof = if is >= 0 {
            let r = isl.island_idofadr[is as usize] + cnt[is as usize];
            cnt[is as usize] += 1;
            r
        } else {
            let r = nidof + cnt[nisland];
            cnt[nisland] += 1;
            r
        };
        isl.map_dof2idof[dof] = idof;
        isl.map_idof2dof[idof] = dof;
    }
    // efc
    isl.island_ne = vec![0; nisland];
    isl.island_nf = vec![0; nisland];
    isl.island_nefc = vec![0; nisland];
    isl.efc_island = vec![0; nefc];
    for i in 0..nefc {
        let is = tree_island[efc_tree[i] as usize];
        isl.efc_island[i] = is;
        let is = is as usize;
        isl.island_nefc[is] += 1;
        match d.efc_type[i] {
            CNSTR_EQUALITY => isl.island_ne[is] += 1,
            CNSTR_FRICTION_DOF | CNSTR_FRICTION_TENDON => isl.island_nf[is] += 1,
            _ => {}
        }
    }
    isl.island_iefcadr = vec![0; nisland];
    for i in 1..nisland {
        isl.island_iefcadr[i] = isl.island_iefcadr[i - 1] + isl.island_nefc[i - 1];
    }
    let mut cnt = vec![0usize; nisland];
    isl.map_efc2iefc = vec![0; nefc];
    isl.map_iefc2efc = vec![0; nefc];
    for c in 0..nefc {
        let is = isl.efc_island[c] as usize;
        let ic = isl.island_iefcadr[is] + cnt[is];
        cnt[is] += 1;
        isl.map_efc2iefc[c] = ic;
        isl.map_iefc2efc[ic] = c;
    }
}

// ------------------------------------------------------------------ 작은 선형대수

/// mju_mulMatVec (조밀)
fn mul_mat_vec(res: &mut [f64], mat: &[f64], vec: &[f64], nr: usize, nc: usize) {
    for r in 0..nr {
        res[r] = dot(&mat[r * nc..], vec, nc);
    }
}

/// mju_mulMatTVec (조밀)
fn mul_mat_t_vec(res: &mut [f64], mat: &[f64], vec: &[f64], nr: usize, nc: usize) {
    res[..nc].fill(0.0);
    for r in 0..nr {
        let t = vec[r];
        if t != 0.0 {
            let row = &mat[r * nc..r * nc + nc];
            for k in 0..nc {
                res[k] += row[k] * t;
            }
        }
    }
}

/// 희소 하삼각 대칭 행렬 (M 형식)
struct SymSparse {
    rownnz: Vec<usize>,
    rowadr: Vec<usize>,
    colind: Vec<usize>,
}

/// mju_mulSymVecSparse
fn mul_sym_vec_sparse(res: &mut [f64], mat: &[f64], vec: &[f64], n: usize, s: &SymSparse) {
    res[..n].fill(0.0);
    for i in 0..n {
        let adr = s.rowadr[i];
        let diag = s.rownnz[i] - 1;
        res[i] = mat[adr + diag] * vec[i];
        for k in (0..diag).rev() {
            let j = s.colind[adr + k];
            let v = mat[adr + k];
            res[i] += v * vec[j];
            res[j] += v * vec[i];
        }
    }
}

fn dot_sparse(v1: &[f64], v2: &[f64], nnz: usize, ind: &[usize]) -> f64 {
    let mut i = 0;
    let (mut r0, mut r1, mut r2, mut r3) = (0.0, 0.0, 0.0, 0.0);
    while i + 4 <= nnz {
        r0 += v1[i] * v2[ind[i]];
        r1 += v1[i + 1] * v2[ind[i + 1]];
        r2 += v1[i + 2] * v2[ind[i + 2]];
        r3 += v1[i + 3] * v2[ind[i + 3]];
        i += 4;
    }
    let mut r = (r0 + r2) + (r1 + r3);
    while i < nnz {
        r += v1[i] * v2[ind[i]];
        i += 1;
    }
    r
}

/// mj_solveLD (벡터 하나)
fn solve_ld(x: &mut [f64], ld: &[f64], dinv: &[f64], n: usize, s: &SymSparse) {
    for i in (0..n).rev() {
        if s.rownnz[i] == 1 {
            continue;
        }
        let xi = x[i];
        if xi != 0.0 {
            let start = s.rowadr[i];
            let end = start + s.rownnz[i] - 1;
            for adr in start..end {
                x[s.colind[adr]] -= ld[adr] * xi;
            }
        }
    }
    for i in 0..n {
        x[i] *= dinv[i];
    }
    for i in 0..n {
        if s.rownnz[i] == 1 {
            continue;
        }
        let dn = s.rownnz[i] - 1;
        if dn > 0 {
            let adr = s.rowadr[i];
            let v = dot_sparse(&ld[adr..], x, dn, &s.colind[adr..]);
            x[i] -= v;
        }
    }
}

/// mju_cholFactor (조밀, 하삼각)
fn chol_factor(mat: &mut [f64], n: usize, mindiag: f64) -> usize {
    let mut rank = n;
    for j in 0..n {
        let mut tmp = mat[j * (n + 1)];
        if j > 0 {
            tmp -= dot(&mat[j * n..], &mat[j * n..], j);
        }
        let deficient = !(tmp >= mindiag);
        if deficient {
            tmp = mindiag;
            rank -= 1;
        }
        mat[j * (n + 1)] = tmp.sqrt();
        if deficient {
            for i in j + 1..n {
                mat[i * n + j] = 0.0;
            }
        } else {
            let t = 1.0 / mat[j * (n + 1)];
            for i in j + 1..n {
                let dd = dot(&mat[i * n..], &mat[j * n..], j);
                mat[i * n + j] = (mat[i * n + j] - dd) * t;
            }
        }
    }
    rank
}

/// mju_cholSolve
fn chol_solve(res: &mut [f64], mat: &[f64], vec: &[f64], n: usize) {
    res[..n].copy_from_slice(&vec[..n]);
    for i in 0..n {
        if i > 0 {
            let dd = dot(&mat[i * n..], res, i);
            res[i] -= dd;
        }
        res[i] /= mat[i * (n + 1)];
    }
    for i in (0..n).rev() {
        res[i] /= mat[i * (n + 1)];
        if i > 0 && res[i] != 0.0 {
            let s = -res[i];
            for k in 0..i {
                res[k] += mat[i * n + k] * s;
            }
        }
    }
}

/// mju_cholUpdate: L*L' +/- x*x', 계수(rank)
fn chol_update(mat: &mut [f64], x: &mut [f64], n: usize, plus: bool) -> usize {
    let mut rank = n;
    for k in 0..n {
        if x[k] != 0.0 {
            let lkk = mat[k * (n + 1)];
            let mut tmp = lkk * lkk + if plus { x[k] * x[k] } else { -x[k] * x[k] };
            if !(tmp >= MINVAL) {
                tmp = MINVAL;
                rank -= 1;
            }
            let r = tmp.sqrt();
            let c = r / lkk;
            let cinv = 1.0 / c;
            let s = x[k] / lkk;
            mat[k * (n + 1)] = r;
            let ss = if plus { s } else { -s };
            for i in k + 1..n {
                let mm = (mat[i * n + k] + ss * x[i]) * cinv;
                mat[i * n + k] = mm;
                x[i] = c * x[i] - s * mm;
            }
        }
    }
    rank
}

// ------------------------------------------------------------------ mj_constraintUpdate

/// mj_constraintUpdate_impl. cone_h: 접촉 번호별 원뿔 Hessian (dim*dim) 을 채울 곳
fn constraint_update_impl(
    ne: usize,
    nf: usize,
    nefc: usize,
    dd: &[f64],
    rr: &[f64],
    floss: &[f64],
    jar: &[f64],
    typ: &[i32],
    id: &[i32],
    contact: &[Contact],
    state: &mut [i32],
    force: &mut [f64],
    cost: Option<&mut f64>,
    mut cone_h: Option<&mut [[f64; 36]]>,
) {
    let mut s = 0.0;
    let want = cost.is_some();
    if nefc == 0 {
        if let Some(c) = cost {
            *c = 0.0;
        }
        return;
    }
    for i in 0..nefc {
        force[i] = -dd[i] * jar[i];
    }
    let mut i = 0;
    while i < nefc {
        if i < ne {
            if want {
                s += 0.5 * dd[i] * jar[i] * jar[i];
            }
            state[i] = CNSTRSTATE_QUADRATIC;
            i += 1;
            continue;
        }
        if i < ne + nf {
            if jar[i] <= -rr[i] * floss[i] {
                if want {
                    s += -0.5 * rr[i] * floss[i] * floss[i] - floss[i] * jar[i];
                }
                force[i] = floss[i];
                state[i] = CNSTRSTATE_LINEARNEG;
            } else if jar[i] >= rr[i] * floss[i] {
                if want {
                    s += -0.5 * rr[i] * floss[i] * floss[i] + floss[i] * jar[i];
                }
                force[i] = -floss[i];
                state[i] = CNSTRSTATE_LINEARPOS;
            } else {
                if want {
                    s += 0.5 * dd[i] * jar[i] * jar[i];
                }
                state[i] = CNSTRSTATE_QUADRATIC;
            }
            i += 1;
            continue;
        }
        if typ[i] != CNSTR_CONTACT_ELLIPTIC {
            if jar[i] >= 0.0 {
                force[i] = 0.0;
                state[i] = CNSTRSTATE_SATISFIED;
            } else {
                if want {
                    s += 0.5 * dd[i] * jar[i] * jar[i];
                }
                state[i] = CNSTRSTATE_QUADRATIC;
            }
            i += 1;
            continue;
        }
        // 타원 원뿔
        let cid = id[i] as usize;
        let con = &contact[cid];
        let mu = con.mu;
        let fr = &con.friction;
        let dim = con.dim as usize;
        let mut u = [0.0; 6];
        u[0] = jar[i] * mu;
        for j in 1..dim {
            u[j] = jar[i + j] * fr[j - 1];
        }
        let n = u[0];
        let t = norm(&u[1..], dim - 1);
        if n >= mu * t || (t <= 0.0 && n >= 0.0) {
            for j in 0..dim {
                force[i + j] = 0.0;
            }
            state[i] = CNSTRSTATE_SATISFIED;
        } else if mu * n + t <= 0.0 || (t <= 0.0 && n < 0.0) {
            if want {
                for j in 0..dim {
                    s += 0.5 * dd[i + j] * jar[i + j] * jar[i + j];
                }
            }
            state[i] = CNSTRSTATE_QUADRATIC;
        } else {
            let dm = dd[i] / (mu * mu * (1.0 + mu * mu));
            let nmt = n - mu * t;
            if want {
                s += 0.5 * dm * nmt * nmt;
            }
            let mut uhat = [0.0; 5];
            for j in 1..dim {
                uhat[j - 1] = u[j] / t;
            }
            force[i] = -dm * nmt * mu;
            for j in 1..dim {
                force[i + j] = -force[i] * uhat[j - 1] * fr[j - 1];
            }
            state[i] = CNSTRSTATE_CONE;
            if let Some(hs) = cone_h.as_deref_mut() {
                let h = &mut hs[cid];
                h[0] = 1.0;
                for j in 1..dim {
                    h[j] = -mu * uhat[j - 1];
                }
                let mut scl = mu * (n / t);
                for k in 1..dim {
                    for j in k..dim {
                        h[k * dim + j] = scl * uhat[j - 1] * uhat[k - 1];
                    }
                }
                scl = mu * mu - scl;
                for j in 1..dim {
                    h[j * (dim + 1)] += scl;
                }
                for k in 0..dim {
                    let sc = dm * (if k == 0 { mu } else { fr[k - 1] });
                    for j in k..dim {
                        h[k * dim + j] *= sc * (if j == 0 { mu } else { fr[j - 1] });
                    }
                }
                for k in 0..dim {
                    for j in k + 1..dim {
                        h[j * dim + k] = h[k * dim + j];
                    }
                }
            }
        }
        for j in 1..dim {
            state[i + j] = state[i];
        }
        i += dim;
    }
    if let Some(c) = cost {
        *c = s;
    }
}

/// mj_constraintUpdate (전체 d 에 대해): efc_state, efc_force, qfrc_constraint, 비용
fn constraint_update(m: &Model, d: &mut Data, jar: &[f64]) -> f64 {
    let mut cost = 0.0;
    let nefc = d.nefc;
    constraint_update_impl(
        d.ne,
        d.nf,
        nefc,
        &d.efc_D,
        &d.efc_R,
        &d.efc_frictionloss,
        jar,
        &d.efc_type,
        &d.efc_id,
        &d.contact,
        &mut d.efc_state,
        &mut d.efc_force,
        Some(&mut cost),
        None,
    );
    let mut qfc = std::mem::take(&mut d.qfrc_constraint);
    mul_mat_t_vec(&mut qfc, &d.efc_J, &d.efc_force, nefc, m.nv);
    d.qfrc_constraint = qfc;
    cost
}

// ------------------------------------------------------------------ Newton (mj_solPrimal)

#[derive(Clone, Copy, Default)]
struct Pnt {
    alpha: f64,
    cost: f64,
    deriv: [f64; 2],
}

struct Ctx<'a> {
    nv: usize,
    ne: usize,
    nf: usize,
    nefc: usize,
    elliptic: bool,
    contact: &'a [Contact],
    cone_h: Vec<[f64; 36]>,
    // dof
    qfrc_smooth: Vec<f64>,
    qacc_smooth: Vec<f64>,
    qacc: Vec<f64>,
    qfrc_constraint: Vec<f64>,
    // M
    ms: SymSparse,
    mm: Vec<f64>,
    qld: Vec<f64>,
    qldinv: Vec<f64>,
    // efc
    efc_d: Vec<f64>,
    efc_r: Vec<f64>,
    floss: Vec<f64>,
    aref: Vec<f64>,
    id: Vec<i32>,
    typ: Vec<i32>,
    force: Vec<f64>,
    state: Vec<i32>,
    j: Vec<f64>,
    // 작업 배열
    jaref: Vec<f64>,
    jv: Vec<f64>,
    ma: Vec<f64>,
    mv: Vec<f64>,
    grad: Vec<f64>,
    mgrad: Vec<f64>,
    search: Vec<f64>,
    quad: Vec<f64>,
    oldstate: Vec<i32>,
    dvec: Vec<f64>,
    cholupd: Vec<f64>,
    ltj: Vec<f64>,
    l: Vec<f64>,
    lcone: Vec<f64>,
    cost: f64,
    quad_gauss: [f64; 3],
    scale: f64,
    nactive: usize,
    ncone: usize,
    nupdate: usize,
    lsiter: i32,
}

impl Ctx<'_> {
    /// PrimalUpdateConstraint
    fn update_constraint(&mut self, flg_cone: bool) {
        let (nefc, nv) = (self.nefc, self.nv);
        let mut cost = 0.0;
        constraint_update_impl(
            self.ne,
            self.nf,
            nefc,
            &self.efc_d,
            &self.efc_r,
            &self.floss,
            &self.jaref,
            &self.typ,
            &self.id,
            self.contact,
            &mut self.state,
            &mut self.force,
            Some(&mut cost),
            if flg_cone { Some(&mut self.cone_h) } else { None },
        );
        self.cost = cost;
        mul_mat_t_vec(&mut self.qfrc_constraint, &self.j, &self.force, nefc, nv);
        self.nactive = 0;
        self.ncone = 0;
        for i in 0..nefc {
            self.nactive += (self.state[i] != CNSTRSTATE_SATISFIED) as usize;
            self.ncone += (self.state[i] == CNSTRSTATE_CONE) as usize;
        }
        let mut g = 0.0;
        for i in 0..nv {
            g += 0.5 * (self.ma[i] - self.qfrc_smooth[i]) * (self.qacc[i] - self.qacc_smooth[i]);
        }
        self.quad_gauss[0] = g;
        self.cost += g;
    }

    fn update_grad(&mut self) {
        for i in 0..self.nv {
            self.grad[i] = self.ma[i] - self.qfrc_smooth[i] - self.qfrc_constraint[i];
        }
    }

    fn update_mgrad(&mut self, newton: bool) {
        let nv = self.nv;
        if newton {
            let l = if self.ncone > 0 { &self.lcone } else { &self.l };
            chol_solve(&mut self.mgrad, l, &self.grad, nv);
        } else {
            self.mgrad[..nv].copy_from_slice(&self.grad[..nv]);
            solve_ld(&mut self.mgrad, &self.qld, &self.qldinv, nv, &self.ms);
        }
    }

    /// MakeHessian + 조밀 H = M + J'DJ (L 에)
    fn make_hessian(&mut self) {
        for i in 0..self.nefc {
            self.dvec[i] = if self.state[i] == CNSTRSTATE_QUADRATIC { self.efc_d[i] } else { 0.0 };
        }
        self.build_h();
    }

    fn build_h(&mut self) {
        let (nv, nefc) = (self.nv, self.nefc);
        // mju_sqrMatTD_impl (하삼각)
        self.l.fill(0.0);
        for jr in 0..nefc {
            let dj = self.dvec[jr];
            if dj != 0.0 {
                let row = &self.j[jr * nv..jr * nv + nv];
                for i in 0..nv {
                    let t = row[i];
                    if t != 0.0 {
                        let s = t * dj;
                        for k in 0..=i {
                            self.l[i * nv + k] += row[k] * s;
                        }
                    }
                }
            }
        }
        // mju_addToSymSparse (하삼각)
        for i in 0..nv {
            let st = self.ms.rowadr[i];
            for adr in st..st + self.ms.rownnz[i] {
                let jj = self.ms.colind[adr];
                self.l[i * nv + jj] += self.mm[adr];
            }
        }
    }

    /// FactorizeHessian (조밀)
    fn factorize_hessian(&mut self, recompute: bool) {
        if recompute {
            for i in 0..self.nefc {
                self.dvec[i] = if self.state[i] == CNSTRSTATE_QUADRATIC { self.efc_d[i] } else { 0.0 };
            }
            self.build_h();
        }
        chol_factor(&mut self.l, self.nv, MINVAL);
        if self.ncone > 0 {
            self.hessian_cone();
        }
        self.nupdate = self.nefc;
    }

    /// HessianConeUpdate (조밀)
    fn hessian_cone(&mut self) {
        let (nv, nefc) = (self.nv, self.nefc);
        self.lcone.copy_from_slice(&self.l);
        let mut i = 0;
        while i < nefc {
            if self.state[i] == CNSTRSTATE_CONE {
                let cid = self.id[i] as usize;
                let dim = self.contact[cid].dim as usize;
                let mut local = [0.0; 36];
                local[..dim * dim].copy_from_slice(&self.cone_h[cid][..dim * dim]);
                chol_factor(&mut local, dim, MINVAL);
                self.ltj[..dim * nv].fill(0.0);
                for r in 0..dim {
                    for c in 0..=r {
                        let s = local[r * dim + c];
                        for k in 0..nv {
                            self.ltj[c * nv + k] += self.j[(i + r) * nv + k] * s;
                        }
                    }
                }
                for r in 0..dim {
                    chol_update(&mut self.lcone, &mut self.ltj[r * nv..r * nv + nv], nv, true);
                }
                self.nupdate += dim;
                i += dim;
            } else {
                i += 1;
            }
        }
    }

    /// HessianIncremental (조밀)
    fn hessian_incremental(&mut self) {
        let nv = self.nv;
        self.nupdate = 0;
        for i in 0..self.nefc {
            let old = self.oldstate[i];
            let new = self.state[i];
            let flag = if old != CNSTRSTATE_QUADRATIC && new == CNSTRSTATE_QUADRATIC {
                1
            } else if old == CNSTRSTATE_QUADRATIC && new != CNSTRSTATE_QUADRATIC {
                0
            } else {
                -1
            };
            if flag != -1 {
                let s = self.efc_d[i].sqrt();
                for k in 0..nv {
                    self.cholupd[k] = self.j[i * nv + k] * s;
                }
                let rank = chol_update(&mut self.l, &mut self.cholupd, nv, flag == 1);
                self.nupdate += 1;
                if rank < nv {
                    self.factorize_hessian(true);
                    return;
                }
            }
        }
        if self.ncone > 0 {
            self.hessian_cone();
        }
    }

    /// PrimalPrepare
    fn prepare(&mut self) {
        let (nv, nefc) = (self.nv, self.nefc);
        let v = &self.search;
        self.quad_gauss[1] = dot(v, &self.ma, nv) - dot(&self.qfrc_smooth, v, nv);
        self.quad_gauss[2] = 0.5 * dot(v, &self.mv, nv);
        let mut i = 0;
        while i < nefc {
            let dd = &self.efc_d[i..];
            let jv = &self.jv[i..];
            let ja = &self.jaref[i..];
            let q = 3 * i;
            let dj0 = dd[0] * ja[0];
            self.quad[q] = ja[0] * dj0;
            self.quad[q + 1] = jv[0] * dj0;
            self.quad[q + 2] = jv[0] * dd[0] * jv[0];
            let mut step = 1;
            if self.typ[i] == CNSTR_CONTACT_ELLIPTIC {
                let con = &self.contact[self.id[i] as usize];
                let dim = con.dim as usize;
                let mu = con.mu;
                let mut uu = 0.0;
                for j in 1..dim {
                    let djj = dd[j] * ja[j];
                    self.quad[q] += ja[j] * djj;
                    self.quad[q + 1] += jv[j] * djj;
                    self.quad[q + 2] += jv[j] * dd[j] * jv[j];
                    let uj = ja[j] * con.friction[j - 1];
                    uu += uj * uj;
                }
                self.quad[q + 3] = ja[0] * mu;
                self.quad[q + 4] = jv[0] * mu;
                self.quad[q + 5] = uu.sqrt();
                self.quad[q + 6] = dd[0] / ((mu * mu) * (1.0 + (mu * mu)));
                step = dim;
            }
            self.quad[q] *= 0.5;
            self.quad[q + 2] *= 0.5;
            i += step;
        }
    }

    /// PrimalEval
    fn eval(&mut self, p: &mut Pnt) {
        let (ne, nf, nefc) = (self.ne, self.nf, self.nefc);
        let alpha = p.alpha;
        let mut cost = 0.0;
        let mut deriv = [0.0, 0.0];
        let mut qt = [0.0, self.quad_gauss[1], self.quad_gauss[2]];
        let mut i = 0;
        while i < nefc {
            if i < ne {
                qt[1] += self.quad[3 * i + 1];
                qt[2] += self.quad[3 * i + 2];
                i += 1;
                continue;
            }
            if i < ne + nf {
                let start = self.jaref[i];
                let dir = self.jv[i];
                let x = start + alpha * dir;
                let f = self.floss[i];
                let dd = self.efc_d[i];
                let rf = self.efc_r[i] * f;
                cost += friction_cost_dif(start, x, f, rf, dd);
                if -rf < x && x < rf {
                    deriv[0] += dd * x * dir;
                    deriv[1] += dd * dir * dir;
                } else if x <= -rf {
                    deriv[0] += -f * dir;
                } else {
                    deriv[0] += f * dir;
                }
                i += 1;
                continue;
            }
            if self.typ[i] == CNSTR_CONTACT_ELLIPTIC {
                let con = &self.contact[self.id[i] as usize];
                let fr = &con.friction;
                let dim = con.dim as usize;
                let mu = con.mu;
                let quad = &self.quad[3 * i..3 * i + 7];
                let (u0, v0, dm) = (quad[3], quad[4], quad[6]);
                let n = u0 + alpha * v0;
                let mut vv = [0.0; 5];
                let mut ww = [0.0; 5];
                let (mut tsqr, mut wv, mut tsqr_delta) = (0.0, 0.0, 0.0);
                for j in 0..dim - 1 {
                    let uj = self.jaref[i + j + 1] * fr[j];
                    let vj = self.jv[i + j + 1] * fr[j];
                    let wj = uj + alpha * vj;
                    vv[j] = vj;
                    ww[j] = wj;
                    tsqr += wj * wj;
                    wv += wj * vj;
                    tsqr_delta += alpha * vj * (uj + wj);
                }
                let t = tsqr.sqrt();
                cost += elliptic_cost_dif(quad, alpha, mu, n, t, tsqr_delta);
                if tsqr <= 0.0 {
                    if n < 0.0 {
                        deriv[0] += 2.0 * alpha * quad[2] + quad[1];
                        deriv[1] += 2.0 * quad[2];
                    }
                } else if n >= mu * t {
                } else if mu * n + t <= 0.0 {
                    deriv[0] += 2.0 * alpha * quad[2] + quad[1];
                    deriv[1] += 2.0 * quad[2];
                } else {
                    let mut what = [0.0; 5];
                    for j in 0..dim - 1 {
                        what[j] = ww[j] / t;
                    }
                    let mut det = 0.0;
                    for j in 0..dim - 1 {
                        for k in j + 1..dim - 1 {
                            let djk = what[j] * vv[k] - what[k] * vv[j];
                            det += djk * djk;
                        }
                    }
                    let n1 = v0;
                    let t1 = wv / t;
                    deriv[0] += dm * (n - mu * t) * (n1 - mu * t1);
                    deriv[1] += dm * ((n1 - mu * t1) * (n1 - mu * t1) + (n / t - mu) * (-mu * det));
                }
                i += dim;
            } else {
                let start = self.jaref[i];
                let x = start + alpha * self.jv[i];
                let cost0 = if start < 0.0 { self.quad[3 * i] } else { 0.0 };
                if x < 0.0 {
                    qt[0] += self.quad[3 * i] - cost0;
                    qt[1] += self.quad[3 * i + 1];
                    qt[2] += self.quad[3 * i + 2];
                } else {
                    cost -= cost0;
                }
                i += 1;
            }
        }
        cost += alpha * alpha * qt[2] + alpha * qt[1] + qt[0];
        deriv[0] += 2.0 * alpha * qt[2] + qt[1];
        deriv[1] += 2.0 * qt[2];
        if deriv[1] <= 0.0 {
            deriv[1] = MINVAL;
        }
        p.cost = cost;
        p.deriv = deriv;
        self.lsiter += 1;
    }

    fn update_bracket(&mut self, p: &mut Pnt, cand: &[Pnt; 3], pnext: &mut Pnt) -> i32 {
        let mut flag = 0;
        for c in cand {
            if p.deriv[0] < 0.0 && c.deriv[0] < 0.0 && p.deriv[0] < c.deriv[0] {
                *p = *c;
                flag = 1;
            } else if p.deriv[0] > 0.0 && c.deriv[0] > 0.0 && p.deriv[0] > c.deriv[0] {
                *p = *c;
                flag = 2;
            }
        }
        if flag != 0 {
            pnext.alpha = p.alpha - p.deriv[0] / p.deriv[1];
            self.eval(pnext);
        }
        flag
    }

    /// PrimalSearch: alpha 와 개선량
    fn search(&mut self, tolerance: f64, ls_iterations: i32) -> (f64, f64) {
        let (nv, nefc) = (self.nv, self.nefc);
        self.lsiter = 0;
        let snorm = norm(&self.search, nv);
        if snorm < MINVAL {
            return (0.0, 0.0);
        }
        let gtol = tolerance * snorm / self.scale;
        let mut mv = std::mem::take(&mut self.mv);
        mul_sym_vec_sparse(&mut mv, &self.mm, &self.search, nv, &self.ms);
        self.mv = mv;
        let mut jv = std::mem::take(&mut self.jv);
        mul_mat_vec(&mut jv, &self.j, &self.search, nefc, nv);
        self.jv = jv;
        self.prepare();
        let mut p0 = Pnt::default();
        self.eval(&mut p0);
        let mut p1 = Pnt { alpha: p0.alpha - p0.deriv[0] / p0.deriv[1], ..Default::default() };
        self.eval(&mut p1);
        if p1.deriv[0].abs() < gtol && (p1.alpha == 0.0 || p1.cost < 0.0) {
            return (p1.alpha, -p1.cost);
        }
        let dir = if p1.deriv[0] < 0.0 { 1.0 } else { -1.0 };
        let mut p2 = p0;
        let mut p2update = true;
        let _ = &mut p2update;
        while p1.deriv[0] * dir <= -gtol && self.lsiter < ls_iterations {
            p2 = p1;
            p2update = true;
            p1.alpha -= p1.deriv[0] / p1.deriv[1];
            self.eval(&mut p1);
            if p1.deriv[0].abs() < gtol && p1.cost < 0.0 {
                return (p1.alpha, -p1.cost);
            }
        }
        if self.lsiter >= ls_iterations {
            return (p1.alpha, -p1.cost);
        }
        if !p2update {
            return (p1.alpha, -p1.cost);
        }
        let mut p2next = p1;
        let mut p1next = Pnt { alpha: p1.alpha - p1.deriv[0] / p1.deriv[1], ..Default::default() };
        self.eval(&mut p1next);
        while self.lsiter < ls_iterations {
            let mut pmid = Pnt { alpha: 0.5 * (p1.alpha + p2.alpha), ..Default::default() };
            self.eval(&mut pmid);
            let cand = [p1next, p2next, pmid];
            let mut bestcost = 0.0;
            let mut bestind: i32 = -1;
            for (k, c) in cand.iter().enumerate() {
                if c.deriv[0].abs() < gtol && (bestind == -1 || c.cost < bestcost) {
                    bestcost = c.cost;
                    bestind = k as i32;
                }
            }
            if bestind >= 0 {
                let c = cand[bestind as usize];
                return (c.alpha, -c.cost);
            }
            let b1 = self.update_bracket(&mut p1, &cand, &mut p1next);
            let b2 = self.update_bracket(&mut p2, &cand, &mut p2next);
            if b1 == 0 && b2 == 0 {
                return (pmid.alpha, -pmid.cost);
            }
        }
        if p1.cost <= p2.cost && p1.cost < 0.0 {
            (p1.alpha, -p1.cost)
        } else if p2.cost <= p1.cost && p2.cost < 0.0 {
            (p2.alpha, -p2.cost)
        } else {
            (0.0, 0.0)
        }
    }
}

fn friction_cost(x: f64, f: f64, rf: f64, d: f64) -> f64 {
    if -rf < x && x < rf {
        0.5 * d * x * x
    } else if x <= -rf {
        f * (-0.5 * rf - x)
    } else {
        f * (-0.5 * rf + x)
    }
}

fn friction_cost_dif(start: f64, x: f64, f: f64, rf: f64, d: f64) -> f64 {
    let ss = if -rf < start && start < rf { 0 } else if start <= -rf { -1 } else { 1 };
    let sx = if -rf < x && x < rf { 0 } else if x <= -rf { -1 } else { 1 };
    if ss == 0 && sx == 0 {
        return 0.5 * d * (x - start) * (x + start);
    }
    if ss == -1 && sx == -1 {
        return f * (start - x);
    }
    if ss == 1 && sx == 1 {
        return f * (x - start);
    }
    friction_cost(x, f, rf, d) - friction_cost(start, f, rf, d)
}

fn elliptic_cost_dif(quad: &[f64], alpha: f64, mu: f64, n: f64, t: f64, tsqr_delta: f64) -> f64 {
    let (u0, v0, t0, dm) = (quad[3], quad[4], quad[5], quad[6]);
    let zone0 = if t0 <= 0.0 {
        if u0 < 0.0 { 2 } else { 1 }
    } else if u0 >= mu * t0 {
        1
    } else if mu * u0 + t0 <= 0.0 {
        2
    } else {
        3
    };
    let za = if t <= 0.0 {
        if n < 0.0 { 2 } else { 1 }
    } else if n >= mu * t {
        1
    } else if mu * n + t <= 0.0 {
        2
    } else {
        3
    };
    match (zone0, za) {
        (1, 1) => 0.0,
        (2, 2) => alpha * alpha * quad[2] + alpha * quad[1],
        (3, 3) => {
            let td = tsqr_delta / (t + t0);
            let rd = alpha * v0 - mu * td;
            let r0 = u0 - mu * t0;
            0.5 * dm * rd * (2.0 * r0 + rd)
        }
        (3, 2) => {
            let dq = alpha * (alpha * quad[2] + quad[1]);
            let b0 = mu * u0 + t0;
            dq + 0.5 * dm * b0 * b0
        }
        (2, 3) => {
            let dq = alpha * (alpha * quad[2] + quad[1]);
            let b = mu * n + t;
            dq - 0.5 * dm * b * b
        }
        (1, 2) => alpha * alpha * quad[2] + alpha * quad[1] + quad[0],
        (1, 3) => {
            let r = n - mu * t;
            0.5 * dm * r * r
        }
        (3, 1) => {
            let r0 = u0 - mu * t0;
            -0.5 * dm * r0 * r0
        }
        (2, 1) => -quad[0],
        _ => 0.0,
    }
}
// ------------------------------------------------------------------ 섬 하나 / 전체 풀이

/// mj_solPrimal (Newton). island < 0 이면 전체. 반복 수를 돌려준다.
fn sol_newton(m: &Model, d: &mut Data, island: i32, maxiter: i32) -> i32 {
    let nvall = m.nv;
    let (nv, ne, nf, nefc, dofs, efcs): (usize, usize, usize, usize, Vec<usize>, Vec<usize>) = if island < 0 {
        (nvall, d.ne, d.nf, d.nefc, (0..nvall).collect(), (0..d.nefc).collect())
    } else {
        let is = island as usize;
        let i = &d.isl;
        let (da, na) = (i.island_idofadr[is], i.island_nv[is]);
        let (ea, nb) = (i.island_iefcadr[is], i.island_nefc[is]);
        (na, i.island_ne[is], i.island_nf[is], nb, i.map_idof2dof[da..da + na].to_vec(), i.map_iefc2efc[ea..ea + nb].to_vec())
    };
    let gather = |v: &[f64], ind: &[usize]| -> Vec<f64> { ind.iter().map(|&k| v[k]).collect() };
    // M 블록 (mju_blockSparse): 열 = 섬 안 번호
    let mut dof2loc = vec![usize::MAX; nvall];
    for (k, &g) in dofs.iter().enumerate() {
        dof2loc[g] = k;
    }
    let mut ms = SymSparse { rownnz: vec![0; nv], rowadr: vec![0; nv], colind: Vec::new() };
    let mut mm = Vec::new();
    let mut qld = Vec::new();
    for (r, &g) in dofs.iter().enumerate() {
        let n = m.M_rownnz[g] as usize;
        let a = m.M_rowadr[g] as usize;
        ms.rownnz[r] = n;
        ms.rowadr[r] = if r == 0 { 0 } else { ms.rowadr[r - 1] + ms.rownnz[r - 1] };
        for k in 0..n {
            ms.colind.push(dof2loc[m.M_colind[a + k] as usize]);
            mm.push(d.M[a + k]);
            qld.push(d.qLD[a + k]);
        }
    }
    // J 블록 (조밀)
    let mut jj = vec![0.0; nefc * nv];
    for (r, &e) in efcs.iter().enumerate() {
        for (c, &g) in dofs.iter().enumerate() {
            jj[r * nv + c] = d.efc_J[e * nvall + g];
        }
    }
    let elliptic = m.opt.cone == CONE_ELLIPTIC;
    let contact = std::mem::take(&mut d.contact);
    let ncon = contact.len();
    let mut c = Ctx {
        nv,
        ne,
        nf,
        nefc,
        elliptic,
        contact: &contact,
        cone_h: vec![[0.0; 36]; if elliptic { ncon } else { 0 }],
        qfrc_smooth: gather(&d.qfrc_smooth, &dofs),
        qacc_smooth: gather(&d.qacc_smooth, &dofs),
        qacc: gather(&d.qacc, &dofs),
        qfrc_constraint: vec![0.0; nv],
        ms,
        mm,
        qld,
        qldinv: gather(&d.qLDiagInv, &dofs),
        efc_d: gather(&d.efc_D, &efcs),
        efc_r: gather(&d.efc_R, &efcs),
        floss: gather(&d.efc_frictionloss, &efcs),
        aref: gather(&d.efc_aref, &efcs),
        id: efcs.iter().map(|&e| d.efc_id[e]).collect(),
        typ: efcs.iter().map(|&e| d.efc_type[e]).collect(),
        force: gather(&d.efc_force, &efcs),
        state: efcs.iter().map(|&e| d.efc_state[e]).collect(),
        j: jj,
        jaref: vec![0.0; nefc],
        jv: vec![0.0; nefc],
        ma: vec![0.0; nv],
        mv: vec![0.0; nv],
        grad: vec![0.0; nv],
        mgrad: vec![0.0; nv],
        search: vec![0.0; nv],
        quad: vec![0.0; 3 * nefc + 4],
        oldstate: vec![0; nefc],
        dvec: vec![0.0; nefc],
        cholupd: vec![0.0; nv],
        ltj: vec![0.0; 6 * nv],
        l: vec![0.0; nv * nv],
        lcone: vec![0.0; nv * nv],
        cost: 0.0,
        quad_gauss: [0.0; 3],
        scale: 0.0,
        nactive: 0,
        ncone: 0,
        nupdate: 0,
        lsiter: 0,
    };
    let _ = c.elliptic;
    let mut iter = 0;
    if island >= 0 && nefc == 0 {
        c.qacc.copy_from_slice(&c.qacc_smooth);
    } else {
        let tol = m.opt.tolerance;
        mul_sym_vec_sparse(&mut c.ma, &c.mm, &c.qacc, nv, &c.ms);
        mul_mat_vec(&mut c.jaref, &c.j, &c.qacc, nefc, nv);
        for i in 0..nefc {
            c.jaref[i] -= c.aref[i];
        }
        c.update_constraint(elliptic);
        c.update_grad();
        // inertiaScale
        let mut trace = 0.0;
        for &g in &dofs {
            trace += d.M[(m.M_rowadr[g] + m.M_rownnz[g] - 1) as usize];
        }
        c.scale = 1.0 / MINVAL.max(trace);
        let scale = c.scale;
        c.update_mgrad(false);
        let flg_gap = (0.5 * scale * dot(&c.grad, &c.mgrad, nv)).max(0.0) < tol;
        let flg_gradient = scale * norm(&c.grad, nv) < tol;
        let mut done = flg_gap && flg_gradient;
        if !done {
            c.make_hessian();
            c.factorize_hessian(false);
            c.update_mgrad(true);
            done = flg_gradient && (0.5 * scale * dot(&c.grad, &c.mgrad, nv)).max(0.0) < tol;
        }
        if !done {
            for i in 0..nv {
                c.search[i] = c.mgrad[i] * -1.0;
            }
        }
        while !done && iter < maxiter {
            let (alpha, ls_impr) = c.search(tol * m.opt.ls_tolerance, m.opt.ls_iterations);
            if alpha == 0.0 {
                break;
            }
            for i in 0..nv {
                c.qacc[i] += c.search[i] * alpha;
            }
            for i in 0..nv {
                c.ma[i] += c.mv[i] * alpha;
            }
            for i in 0..nefc {
                c.jaref[i] += c.jv[i] * alpha;
            }
            c.oldstate.copy_from_slice(&c.state);
            c.update_constraint(elliptic);
            c.hessian_incremental();
            c.update_grad();
            c.update_mgrad(true);
            let improvement = scale * ls_impr;
            let gradient = scale * norm(&c.grad, nv);
            let decrement = (0.5 * scale * dot(&c.grad, &c.mgrad, nv)).max(0.0);
            iter += 1;
            if (improvement > 0.0 && improvement < tol) || gradient < tol || decrement < tol {
                break;
            }
            for i in 0..nv {
                c.search[i] = c.mgrad[i] * -1.0;
            }
        }
    }
    // 결과 되돌리기
    let (qacc, qfc, force, state) = (c.qacc, c.qfrc_constraint, c.force, c.state);
    d.contact = contact;
    for (k, &g) in dofs.iter().enumerate() {
        d.qacc[g] = qacc[k];
        d.qfrc_constraint[g] = qfc[k];
    }
    for (k, &e) in efcs.iter().enumerate() {
        d.efc_force[e] = force[k];
        // 섬 풀이: MuJoCo 는 efc_state 를 되돌리지 않는다 (warmstart 의 값이 남는다)
        if island < 0 {
            d.efc_state[e] = state[k];
        }
    }
    iter
}

/// warmstart: qacc_warmstart 와 qacc_smooth 중 비용이 작은 것으로 시작
fn warmstart(m: &Model, d: &mut Data) {
    let (nv, nefc) = (m.nv, d.nefc);
    if !m.disabled(DSBL_WARMSTART) {
        d.qacc.copy_from_slice(&d.qacc_warmstart);
        let mut jar = vec![0.0; nefc];
        mul_mat_vec(&mut jar, &d.efc_J, &d.qacc_warmstart, nefc, nv);
        for i in 0..nefc {
            jar[i] -= d.efc_aref[i];
        }
        let mut cost_ws = constraint_update(m, d, &jar);
        let da: Vec<f64> = (0..nv).map(|i| d.qacc_warmstart[i] - d.qacc_smooth[i]).collect();
        let ms = SymSparse {
            rownnz: m.M_rownnz.iter().map(|&x| x as usize).collect(),
            rowadr: m.M_rowadr.iter().map(|&x| x as usize).collect(),
            colind: m.M_colind.iter().map(|&x| x as usize).collect(),
        };
        let mut mda = vec![0.0; nv];
        mul_sym_vec_sparse(&mut mda, &d.M, &da, nv, &ms);
        cost_ws += 0.5 * dot(&da, &mda, nv);
        let b = d.efc_b.clone();
        let cost_sm = constraint_update(m, d, &b);
        if cost_ws > cost_sm {
            d.qacc.copy_from_slice(&d.qacc_smooth);
        }
        if d.nisland > 0 {
            for i in d.isl.nidof..nv {
                let dof = d.isl.map_idof2dof[i];
                d.qacc[dof] = d.qacc_smooth[dof];
            }
        }
    } else {
        d.qacc.copy_from_slice(&d.qacc_smooth);
        d.efc_force[..nefc].fill(0.0);
    }
}

/// fwdConstraint: efc_b, warmstart, 섬별(또는 전체) Newton
pub fn fwd_constraint(m: &Model, d: &mut Data) {
    let (nv, nefc) = (m.nv, d.nefc);
    d.qfrc_constraint.fill(0.0);
    d.isl.solver_niter = vec![0; NISLAND];
    d.solver_niter = 0;
    if nefc == 0 {
        d.qacc.copy_from_slice(&d.qacc_smooth);
        return;
    }
    if d.efc_b.len() != nefc {
        d.efc_b = vec![0.0; nefc];
    }
    let mut b = std::mem::take(&mut d.efc_b);
    mul_mat_vec(&mut b, &d.efc_J, &d.qacc_smooth, nefc, nv);
    for i in 0..nefc {
        b[i] -= d.efc_aref[i];
    }
    d.efc_b = b;
    if d.efc_force.len() != nefc {
        d.efc_force = vec![0.0; nefc];
    }
    if d.efc_state.len() != nefc {
        d.efc_state = vec![0; nefc];
    }
    warmstart(m, d);
    let maxiter = m.opt.iterations;
    if !m.disabled(DSBL_ISLAND) && d.nisland > 0 {
        // 섬 밖 dof 의 qfrc_constraint 는 warmstart 의 J'f (= 0) 그대로
        for is in 0..d.nisland {
            let it = sol_newton(m, d, is as i32, maxiter);
            if is < NISLAND {
                d.isl.solver_niter[is] += it;
            }
        }
    } else {
        let it = sol_newton(m, d, -1, maxiter);
        d.isl.solver_niter[0] += it;
    }
    d.solver_niter = d.isl.solver_niter[0];
}
