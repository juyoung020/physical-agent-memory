//! 컴파일된 모델(MuJoCo `mjModel` 의 쓰는 부분). 필드 이름은 MuJoCo 와 같다.

use crate::spec::Spec;

#[derive(Clone, Debug)]
pub struct Opt {
    pub timestep: f64,
    pub impratio: f64,
    pub tolerance: f64,
    pub ls_tolerance: f64,
    pub noslip_tolerance: f64,
    pub ccd_tolerance: f64,
    pub gravity: [f64; 3],
    pub o_margin: f64,
    pub o_solref: [f64; 2],
    pub o_solimp: [f64; 5],
    pub o_friction: [f64; 5],
    pub integrator: i32,
    pub cone: i32,
    pub jacobian: i32,
    pub solver: i32,
    pub iterations: i32,
    pub ls_iterations: i32,
    pub noslip_iterations: i32,
    pub ccd_iterations: i32,
    pub disableflags: i32,
    pub enableflags: i32,
}

pub const DSBL_CONSTRAINT: i32 = 1 << 0;
pub const DSBL_EQUALITY: i32 = 1 << 1;
pub const DSBL_FRICTIONLOSS: i32 = 1 << 2;
pub const DSBL_LIMIT: i32 = 1 << 3;
pub const DSBL_CONTACT: i32 = 1 << 4;
pub const DSBL_SPRING: i32 = 1 << 5;
pub const DSBL_DAMPER: i32 = 1 << 6;
pub const DSBL_GRAVITY: i32 = 1 << 7;
pub const DSBL_CLAMPCTRL: i32 = 1 << 8;
pub const DSBL_WARMSTART: i32 = 1 << 9;
pub const DSBL_FILTERPARENT: i32 = 1 << 10;
pub const DSBL_ACTUATION: i32 = 1 << 11;
pub const DSBL_REFSAFE: i32 = 1 << 12;
pub const DSBL_MIDPHASE: i32 = 1 << 14;
pub const DSBL_EULERDAMP: i32 = 1 << 15;
pub const DSBL_NATIVECCD: i32 = 1 << 17;
pub const DSBL_ISLAND: i32 = 1 << 18;
pub const DSBL_MULTICCD: i32 = 1 << 19;
pub const ENBL_OVERRIDE: i32 = 1 << 0;

pub const INT_EULER: i32 = 0;
pub const INT_IMPLICITFAST: i32 = 3;
pub const CONE_PYRAMIDAL: i32 = 0;
pub const CONE_ELLIPTIC: i32 = 1;

pub const SAMEFRAME_NONE: u8 = 0;
pub const SAMEFRAME_BODY: u8 = 1;
pub const SAMEFRAME_INERTIA: u8 = 2;
pub const SAMEFRAME_BODYROT: u8 = 3;
pub const SAMEFRAME_INERTIAROT: u8 = 4;

#[derive(Clone, Debug, Default)]
pub struct Stat {
    pub meaninertia: f64,
    pub meanmass: f64,
    pub meansize: f64,
    pub extent: f64,
    pub center: [f64; 3],
}

#[derive(Clone, Debug)]
pub struct Model {
    pub spec: Spec,
    pub opt: Opt,
    pub stat: Stat,

    pub nq: usize,
    pub nv: usize,
    pub nu: usize,
    pub nbody: usize,
    pub njnt: usize,
    pub ngeom: usize,
    pub nsite: usize,
    pub ncam: usize,
    pub nmesh: usize,
    pub ntree: usize,
    pub nM: usize,
    pub nC: usize,
    pub nD: usize,
    pub npolygonmax: usize,
    pub nmeshdegmax: usize,

    pub qpos0: Vec<f64>,
    pub qpos_spring: Vec<f64>,

    pub body_parentid: Vec<i32>,
    pub body_rootid: Vec<i32>,
    pub body_weldid: Vec<i32>,
    pub body_jntnum: Vec<i32>,
    pub body_jntadr: Vec<i32>,
    pub body_dofnum: Vec<i32>,
    pub body_dofadr: Vec<i32>,
    pub body_treeid: Vec<i32>,
    pub body_geomnum: Vec<i32>,
    pub body_geomadr: Vec<i32>,
    pub body_simple: Vec<u8>,
    pub body_sameframe: Vec<u8>,
    pub body_pos: Vec<f64>,
    pub body_quat: Vec<f64>,
    pub body_ipos: Vec<f64>,
    pub body_iquat: Vec<f64>,
    pub body_mass: Vec<f64>,
    pub body_subtreemass: Vec<f64>,
    pub body_inertia: Vec<f64>,
    pub body_invweight0: Vec<f64>,
    pub body_contype: Vec<i32>,
    pub body_conaffinity: Vec<i32>,
    pub body_margin: Vec<f64>,

    pub jnt_type: Vec<i32>,
    pub jnt_qposadr: Vec<i32>,
    pub jnt_dofadr: Vec<i32>,
    pub jnt_bodyid: Vec<i32>,
    pub jnt_limited: Vec<u8>,
    pub jnt_solref: Vec<f64>,
    pub jnt_solimp: Vec<f64>,
    pub jnt_pos: Vec<f64>,
    pub jnt_axis: Vec<f64>,
    pub jnt_stiffness: Vec<f64>,
    pub jnt_range: Vec<f64>,
    pub jnt_margin: Vec<f64>,

    pub dof_bodyid: Vec<i32>,
    pub dof_jntid: Vec<i32>,
    pub dof_parentid: Vec<i32>,
    pub dof_treeid: Vec<i32>,
    pub dof_Madr: Vec<i32>,
    pub dof_simplenum: Vec<i32>,
    pub dof_solref: Vec<f64>,
    pub dof_solimp: Vec<f64>,
    pub dof_frictionloss: Vec<f64>,
    pub dof_armature: Vec<f64>,
    pub dof_damping: Vec<f64>,
    pub dof_invweight0: Vec<f64>,
    pub dof_M0: Vec<f64>,
    pub dof_length: Vec<f64>,

    pub tree_bodyadr: Vec<i32>,
    pub tree_bodynum: Vec<i32>,
    pub tree_dofadr: Vec<i32>,
    pub tree_dofnum: Vec<i32>,

    pub geom_type: Vec<i32>,
    pub geom_contype: Vec<i32>,
    pub geom_conaffinity: Vec<i32>,
    pub geom_condim: Vec<i32>,
    pub geom_bodyid: Vec<i32>,
    pub geom_dataid: Vec<i32>,
    pub geom_group: Vec<i32>,
    pub geom_priority: Vec<i32>,
    pub geom_sameframe: Vec<u8>,
    pub geom_solmix: Vec<f64>,
    pub geom_solref: Vec<f64>,
    pub geom_solimp: Vec<f64>,
    pub geom_size: Vec<f64>,
    pub geom_aabb: Vec<f64>,
    pub geom_rbound: Vec<f64>,
    pub geom_pos: Vec<f64>,
    pub geom_quat: Vec<f64>,
    pub geom_friction: Vec<f64>,
    pub geom_margin: Vec<f64>,
    pub geom_gap: Vec<f64>,
    pub geom_rgba: Vec<f32>,

    pub site_bodyid: Vec<i32>,
    pub site_sameframe: Vec<u8>,
    pub site_pos: Vec<f64>,
    pub site_quat: Vec<f64>,
    pub site_size: Vec<f64>,

    pub cam_bodyid: Vec<i32>,
    pub cam_pos: Vec<f64>,
    pub cam_quat: Vec<f64>,
    pub cam_fovy: Vec<f64>,

    pub mesh_vertadr: Vec<i32>,
    pub mesh_vertnum: Vec<i32>,
    pub mesh_faceadr: Vec<i32>,
    pub mesh_facenum: Vec<i32>,
    pub mesh_graphadr: Vec<i32>,
    pub mesh_extrema: Vec<i32>,
    pub mesh_vert: Vec<f32>,
    pub mesh_face: Vec<i32>,
    pub mesh_graph: Vec<i32>,
    pub mesh_scale: Vec<f64>,
    pub mesh_pos: Vec<f64>,
    pub mesh_quat: Vec<f64>,
    pub mesh_polynum: Vec<i32>,
    pub mesh_polyadr: Vec<i32>,
    pub mesh_polynormal: Vec<f64>,
    pub mesh_polyvertadr: Vec<i32>,
    pub mesh_polyvertnum: Vec<i32>,
    pub mesh_polyvert: Vec<i32>,
    pub mesh_polymapadr: Vec<i32>,
    pub mesh_polymapnum: Vec<i32>,
    pub mesh_polymap: Vec<i32>,

    pub actuator_trnid: Vec<i32>,
    pub actuator_gainprm: Vec<f64>,
    pub actuator_biastype: Vec<i32>,
    pub actuator_biasprm: Vec<f64>,
    pub actuator_ctrllimited: Vec<u8>,
    pub actuator_ctrlrange: Vec<f64>,
    pub actuator_forcelimited: Vec<u8>,
    pub actuator_forcerange: Vec<f64>,
    pub actuator_gear: Vec<f64>,
    pub actuator_acc0: Vec<f64>,
    pub actuator_length0: Vec<f64>,

    pub M_rownnz: Vec<i32>,
    pub M_rowadr: Vec<i32>,
    pub M_colind: Vec<i32>,

    /// (body1, body2) 충돌 제외 쌍, body1 <= body2 로 정렬
    pub exclude_signature: Vec<i64>,

    pub names_body: Vec<String>,
    pub names_jnt: Vec<String>,
    pub names_geom: Vec<String>,
    pub names_site: Vec<String>,
    pub names_cam: Vec<String>,
    pub names_actuator: Vec<String>,
    pub names_mesh: Vec<String>,
}

impl Model {
    pub fn disabled(&self, flag: i32) -> bool {
        self.opt.disableflags & flag != 0
    }
    pub fn enabled(&self, flag: i32) -> bool {
        self.opt.enableflags & flag != 0
    }
    /// mj_isSparse: jacobian=auto 면 nv >= 60 일 때 희소
    pub fn is_sparse(&self) -> bool {
        self.opt.jacobian == 1 || (self.opt.jacobian == 2 && self.nv >= 60)
    }
    pub fn body_id(&self, name: &str) -> Option<usize> {
        self.names_body.iter().position(|n| n == name)
    }
    pub fn joint_id(&self, name: &str) -> Option<usize> {
        self.names_jnt.iter().position(|n| n == name)
    }
    pub fn geom_id(&self, name: &str) -> Option<usize> {
        self.names_geom.iter().position(|n| n == name)
    }
    pub fn site_id(&self, name: &str) -> Option<usize> {
        self.names_site.iter().position(|n| n == name)
    }
    pub fn actuator_id(&self, name: &str) -> Option<usize> {
        self.names_actuator.iter().position(|n| n == name)
    }
    pub fn camera_id(&self, name: &str) -> Option<usize> {
        self.names_cam.iter().position(|n| n == name)
    }

    /// 비교용: MuJoCo 이름 그대로 (이름, 값들)
    pub fn fields(&self) -> Vec<(&'static str, Vec<f64>)> {
        fn f<T: Copy + Into<f64>>(v: &[T]) -> Vec<f64> {
            v.iter().map(|&x| x.into()).collect()
        }
        vec![
            ("qpos0", f(&self.qpos0)),
            ("body_parentid", f(&self.body_parentid)),
            ("body_rootid", f(&self.body_rootid)),
            ("body_weldid", f(&self.body_weldid)),
            ("body_jntnum", f(&self.body_jntnum)),
            ("body_jntadr", f(&self.body_jntadr)),
            ("body_dofnum", f(&self.body_dofnum)),
            ("body_dofadr", f(&self.body_dofadr)),
            ("body_treeid", f(&self.body_treeid)),
            ("body_geomnum", f(&self.body_geomnum)),
            ("body_geomadr", f(&self.body_geomadr)),
            ("body_simple", f(&self.body_simple)),
            ("body_sameframe", f(&self.body_sameframe)),
            ("body_pos", f(&self.body_pos)),
            ("body_quat", f(&self.body_quat)),
            ("body_ipos", f(&self.body_ipos)),
            ("body_iquat", f(&self.body_iquat)),
            ("body_mass", f(&self.body_mass)),
            ("body_subtreemass", f(&self.body_subtreemass)),
            ("body_inertia", f(&self.body_inertia)),
            ("body_invweight0", f(&self.body_invweight0)),
            ("body_contype", f(&self.body_contype)),
            ("body_conaffinity", f(&self.body_conaffinity)),
            ("body_margin", f(&self.body_margin)),
            ("jnt_type", f(&self.jnt_type)),
            ("jnt_qposadr", f(&self.jnt_qposadr)),
            ("jnt_dofadr", f(&self.jnt_dofadr)),
            ("jnt_bodyid", f(&self.jnt_bodyid)),
            ("jnt_limited", f(&self.jnt_limited)),
            ("jnt_solref", f(&self.jnt_solref)),
            ("jnt_solimp", f(&self.jnt_solimp)),
            ("jnt_pos", f(&self.jnt_pos)),
            ("jnt_axis", f(&self.jnt_axis)),
            ("jnt_range", f(&self.jnt_range)),
            ("jnt_margin", f(&self.jnt_margin)),
            ("dof_bodyid", f(&self.dof_bodyid)),
            ("dof_jntid", f(&self.dof_jntid)),
            ("dof_parentid", f(&self.dof_parentid)),
            ("dof_treeid", f(&self.dof_treeid)),
            ("dof_Madr", f(&self.dof_Madr)),
            ("dof_simplenum", f(&self.dof_simplenum)),
            ("dof_frictionloss", f(&self.dof_frictionloss)),
            ("dof_armature", f(&self.dof_armature)),
            ("dof_damping", f(&self.dof_damping)),
            ("dof_invweight0", f(&self.dof_invweight0)),
            ("dof_M0", f(&self.dof_M0)),
            ("dof_length", f(&self.dof_length)),
            ("geom_type", f(&self.geom_type)),
            ("geom_contype", f(&self.geom_contype)),
            ("geom_conaffinity", f(&self.geom_conaffinity)),
            ("geom_condim", f(&self.geom_condim)),
            ("geom_bodyid", f(&self.geom_bodyid)),
            ("geom_dataid", f(&self.geom_dataid)),
            ("geom_sameframe", f(&self.geom_sameframe)),
            ("geom_solref", f(&self.geom_solref)),
            ("geom_solimp", f(&self.geom_solimp)),
            ("geom_size", f(&self.geom_size)),
            ("geom_aabb", f(&self.geom_aabb)),
            ("geom_rbound", f(&self.geom_rbound)),
            ("geom_pos", f(&self.geom_pos)),
            ("geom_quat", f(&self.geom_quat)),
            ("geom_friction", f(&self.geom_friction)),
            ("geom_margin", f(&self.geom_margin)),
            ("site_bodyid", f(&self.site_bodyid)),
            ("site_sameframe", f(&self.site_sameframe)),
            ("site_pos", f(&self.site_pos)),
            ("site_quat", f(&self.site_quat)),
            ("mesh_vertnum", f(&self.mesh_vertnum)),
            ("mesh_pos", f(&self.mesh_pos)),
            ("mesh_quat", f(&self.mesh_quat)),
            ("mesh_vert", f(&self.mesh_vert)),
            ("actuator_gainprm", f(&self.actuator_gainprm)),
            ("actuator_biasprm", f(&self.actuator_biasprm)),
            ("actuator_ctrlrange", f(&self.actuator_ctrlrange)),
            ("actuator_forcerange", f(&self.actuator_forcerange)),
            ("actuator_acc0", f(&self.actuator_acc0)),
            ("M_rownnz", f(&self.M_rownnz)),
            ("M_rowadr", f(&self.M_rowadr)),
            ("M_colind", f(&self.M_colind)),
        ]
    }
}
