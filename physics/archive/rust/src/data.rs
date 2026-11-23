//! 시뮬레이션 상태(MuJoCo `mjData` 의 쓰는 부분). 필드 이름은 MuJoCo 와 같다.

use crate::model::Model;

#[derive(Clone, Debug, Default)]
pub struct Contact {
    pub dist: f64,
    pub pos: [f64; 3],
    pub frame: [f64; 9],
    pub includemargin: f64,
    pub friction: [f64; 5],
    pub solref: [f64; 2],
    pub solreffriction: [f64; 2],
    pub solimp: [f64; 5],
    pub mu: f64,
    pub h: Vec<f64>,
    pub dim: i32,
    pub geom: [i32; 2],
    pub exclude: i32,
    pub efc_address: i32,
}

pub const CNSTR_EQUALITY: i32 = 0;
pub const CNSTR_FRICTION_DOF: i32 = 1;
pub const CNSTR_FRICTION_TENDON: i32 = 2;
pub const CNSTR_LIMIT_JOINT: i32 = 3;
pub const CNSTR_LIMIT_TENDON: i32 = 4;
pub const CNSTR_CONTACT_FRICTIONLESS: i32 = 5;
pub const CNSTR_CONTACT_PYRAMIDAL: i32 = 6;
pub const CNSTR_CONTACT_ELLIPTIC: i32 = 7;

pub const CNSTRSTATE_SATISFIED: i32 = 0;
pub const CNSTRSTATE_QUADRATIC: i32 = 1;
pub const CNSTRSTATE_LINEARNEG: i32 = 2;
pub const CNSTRSTATE_LINEARPOS: i32 = 3;
pub const CNSTRSTATE_CONE: i32 = 4;

#[derive(Clone, Debug, Default)]
pub struct Data {
    pub time: f64,
    pub qpos: Vec<f64>,
    pub qvel: Vec<f64>,
    pub ctrl: Vec<f64>,
    pub qfrc_applied: Vec<f64>,
    pub xfrc_applied: Vec<f64>,
    pub qacc: Vec<f64>,
    pub qacc_warmstart: Vec<f64>,

    pub xpos: Vec<f64>,
    pub xquat: Vec<f64>,
    pub xmat: Vec<f64>,
    pub xipos: Vec<f64>,
    pub xiquat: Vec<f64>,
    pub ximat: Vec<f64>,
    pub xanchor: Vec<f64>,
    pub xaxis: Vec<f64>,
    pub geom_xpos: Vec<f64>,
    pub geom_xquat: Vec<f64>,
    pub geom_xmat: Vec<f64>,
    pub site_xpos: Vec<f64>,
    pub site_xquat: Vec<f64>,
    pub site_xmat: Vec<f64>,
    pub cam_xpos: Vec<f64>,
    pub cam_xmat: Vec<f64>,
    pub subtree_com: Vec<f64>,
    pub cdof: Vec<f64>,
    pub cinert: Vec<f64>,
    pub crb: Vec<f64>,
    pub M: Vec<f64>,
    pub qLD: Vec<f64>,
    pub qLDiagInv: Vec<f64>,
    pub qH: Vec<f64>,
    pub qHDiagInv: Vec<f64>,
    pub qDeriv_diag: Vec<f64>,

    pub actuator_length: Vec<f64>,
    pub actuator_velocity: Vec<f64>,
    pub actuator_force: Vec<f64>,
    pub cvel: Vec<f64>,
    pub cdof_dot: Vec<f64>,
    pub qfrc_bias: Vec<f64>,
    pub qfrc_spring: Vec<f64>,
    pub qfrc_damper: Vec<f64>,
    pub qfrc_passive: Vec<f64>,
    pub qfrc_actuator: Vec<f64>,
    pub qfrc_smooth: Vec<f64>,
    pub qacc_smooth: Vec<f64>,
    pub qfrc_constraint: Vec<f64>,

    pub contact: Vec<Contact>,
    pub ne: usize,
    pub nf: usize,
    pub nl: usize,
    pub nefc: usize,
    pub efc_type: Vec<i32>,
    pub efc_id: Vec<i32>,
    /// 조밀 Jacobian (nefc x nv)
    pub efc_J: Vec<f64>,
    pub efc_pos: Vec<f64>,
    pub efc_margin: Vec<f64>,
    pub efc_frictionloss: Vec<f64>,
    pub efc_diagApprox: Vec<f64>,
    pub efc_KBIP: Vec<f64>,
    pub efc_D: Vec<f64>,
    pub efc_R: Vec<f64>,
    pub efc_vel: Vec<f64>,
    pub efc_aref: Vec<f64>,
    pub efc_b: Vec<f64>,
    pub efc_state: Vec<i32>,
    pub efc_force: Vec<f64>,

    pub nisland: usize,
    pub solver_niter: i32,
    /// 경고 수 (불량 값 등)
    pub warnings: u32,
    /// 구속 섬(island) 구조와 섬별 풀이 반복 수 (solver.rs)
    pub isl: crate::solver::Islands,
}

impl Data {
    pub fn new(m: &Model) -> Data {
        let (nq, nv, nu, nb, nj, ng, ns, nc) = (m.nq, m.nv, m.nu, m.nbody, m.njnt, m.ngeom, m.nsite, m.ncam);
        let mut d = Data {
            qpos: m.qpos0.clone(),
            qvel: vec![0.0; nv],
            ctrl: vec![0.0; nu],
            qfrc_applied: vec![0.0; nv],
            xfrc_applied: vec![0.0; 6 * nb],
            qacc: vec![0.0; nv],
            qacc_warmstart: vec![0.0; nv],
            xpos: vec![0.0; 3 * nb],
            xquat: vec![0.0; 4 * nb],
            xmat: vec![0.0; 9 * nb],
            xipos: vec![0.0; 3 * nb],
            xiquat: vec![0.0; 4 * nb],
            ximat: vec![0.0; 9 * nb],
            xanchor: vec![0.0; 3 * nj],
            xaxis: vec![0.0; 3 * nj],
            geom_xpos: vec![0.0; 3 * ng],
            geom_xquat: vec![0.0; 4 * ng],
            geom_xmat: vec![0.0; 9 * ng],
            site_xpos: vec![0.0; 3 * ns],
            site_xquat: vec![0.0; 4 * ns],
            site_xmat: vec![0.0; 9 * ns],
            cam_xpos: vec![0.0; 3 * nc],
            cam_xmat: vec![0.0; 9 * nc],
            subtree_com: vec![0.0; 3 * nb],
            cdof: vec![0.0; 6 * nv],
            cinert: vec![0.0; 10 * nb],
            crb: vec![0.0; 10 * nb],
            M: vec![0.0; m.nC],
            qLD: vec![0.0; m.nC],
            qLDiagInv: vec![0.0; nv],
            qH: vec![0.0; m.nC],
            qHDiagInv: vec![0.0; nv],
            qDeriv_diag: vec![0.0; nv],
            actuator_length: vec![0.0; nu],
            actuator_velocity: vec![0.0; nu],
            actuator_force: vec![0.0; nu],
            cvel: vec![0.0; 6 * nb],
            cdof_dot: vec![0.0; 6 * nv],
            qfrc_bias: vec![0.0; nv],
            qfrc_spring: vec![0.0; nv],
            qfrc_damper: vec![0.0; nv],
            qfrc_passive: vec![0.0; nv],
            qfrc_actuator: vec![0.0; nv],
            qfrc_smooth: vec![0.0; nv],
            qacc_smooth: vec![0.0; nv],
            qfrc_constraint: vec![0.0; nv],
            ..Default::default()
        };
        let _ = nq;
        // mj_resetData: xquat 등 단위 쿼터니언은 kinematics 가 채운다
        crate::smooth::kinematics(m, &mut d);
        d
    }

    /// 상태를 qpos0 · 0 으로 되돌린다
    pub fn reset(&mut self, m: &Model) {
        *self = Data::new(m);
    }

    pub fn ncon(&self) -> usize {
        self.contact.len()
    }

    /// 비교용: MuJoCo 이름 그대로 (이름, 값들)
    pub fn fields(&self) -> Vec<(&'static str, Vec<f64>)> {
        fn f<T: Copy + Into<f64>>(v: &[T]) -> Vec<f64> {
            v.iter().map(|&x| x.into()).collect()
        }
        vec![
            ("qpos", f(&self.qpos)),
            ("qvel", f(&self.qvel)),
            ("qacc", f(&self.qacc)),
            ("qacc_warmstart", f(&self.qacc_warmstart)),
            ("xpos", f(&self.xpos)),
            ("xquat", f(&self.xquat)),
            ("xmat", f(&self.xmat)),
            ("xipos", f(&self.xipos)),
            ("ximat", f(&self.ximat)),
            ("xanchor", f(&self.xanchor)),
            ("xaxis", f(&self.xaxis)),
            ("geom_xpos", f(&self.geom_xpos)),
            ("geom_xmat", f(&self.geom_xmat)),
            ("site_xpos", f(&self.site_xpos)),
            ("site_xmat", f(&self.site_xmat)),
            ("subtree_com", f(&self.subtree_com)),
            ("cdof", f(&self.cdof)),
            ("cinert", f(&self.cinert)),
            ("crb", f(&self.crb)),
            ("M", f(&self.M)),
            ("qLD", f(&self.qLD)),
            ("qLDiagInv", f(&self.qLDiagInv)),
            ("actuator_length", f(&self.actuator_length)),
            ("actuator_velocity", f(&self.actuator_velocity)),
            ("actuator_force", f(&self.actuator_force)),
            ("cvel", f(&self.cvel)),
            ("cdof_dot", f(&self.cdof_dot)),
            ("qfrc_bias", f(&self.qfrc_bias)),
            ("qfrc_passive", f(&self.qfrc_passive)),
            ("qfrc_actuator", f(&self.qfrc_actuator)),
            ("qfrc_smooth", f(&self.qfrc_smooth)),
            ("qacc_smooth", f(&self.qacc_smooth)),
            ("qfrc_constraint", f(&self.qfrc_constraint)),
            ("efc_type", f(&self.efc_type)),
            ("efc_id", f(&self.efc_id)),
            ("efc_pos", f(&self.efc_pos)),
            ("efc_margin", f(&self.efc_margin)),
            ("efc_D", f(&self.efc_D)),
            ("efc_R", f(&self.efc_R)),
            ("efc_vel", f(&self.efc_vel)),
            ("efc_aref", f(&self.efc_aref)),
            ("efc_b", f(&self.efc_b)),
            ("efc_state", f(&self.efc_state)),
            ("efc_force", f(&self.efc_force)),
        ]
    }
}
