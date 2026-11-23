//! 컴파일 전 모델 설명(Spec). MJCF 에서 읽거나 코드로 만들고, `Model::compile` 이 바꾼다.
//! 메시는 한 번 처리하면 `MeshAsset::data` 에 남아 다시 컴파일할 때 그대로 쓴다.

use crate::mesh::{MeshData, MeshSpec};

pub const JNT_FREE: i32 = 0;
pub const JNT_BALL: i32 = 1;
pub const JNT_SLIDE: i32 = 2;
pub const JNT_HINGE: i32 = 3;

pub const GEOM_PLANE: i32 = 0;
pub const GEOM_SPHERE: i32 = 2;
pub const GEOM_CAPSULE: i32 = 3;
pub const GEOM_ELLIPSOID: i32 = 4;
pub const GEOM_CYLINDER: i32 = 5;
pub const GEOM_BOX: i32 = 6;
pub const GEOM_MESH: i32 = 7;

pub const DEFAULT_SOLREF: [f64; 2] = [0.02, 1.0];
pub const DEFAULT_SOLIMP: [f64; 5] = [0.9, 0.95, 0.001, 0.5, 2.0];

#[derive(Clone, Debug)]
pub struct OptSpec {
    pub timestep: f64,
    pub impratio: f64,
    pub tolerance: f64,
    pub ls_tolerance: f64,
    pub noslip_tolerance: f64,
    pub ccd_tolerance: f64,
    pub gravity: [f64; 3],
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
impl Default for OptSpec {
    fn default() -> Self {
        OptSpec {
            timestep: 0.002,
            impratio: 1.0,
            tolerance: 1e-8,
            ls_tolerance: 0.01,
            noslip_tolerance: 1e-6,
            ccd_tolerance: 1e-6,
            gravity: [0.0, 0.0, -9.81],
            integrator: 0,
            cone: 0,
            jacobian: 2,
            solver: 2,
            iterations: 100,
            ls_iterations: 50,
            noslip_iterations: 0,
            ccd_iterations: 35,
            disableflags: 0,
            enableflags: 0,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct InertialSpec {
    pub pos: [f64; 3],
    pub quat: [f64; 4],
    pub mass: f64,
    pub diag: Option<[f64; 3]>,
    pub full: Option<[f64; 6]>,
}

#[derive(Clone, Debug)]
pub struct JointSpec {
    pub name: String,
    pub jtype: i32,
    pub pos: [f64; 3],
    pub axis: [f64; 3],
    pub range: [f64; 2],
    pub limited: bool,
    pub damping: f64,
    pub frictionloss: f64,
    pub armature: f64,
    pub stiffness: f64,
    pub springref: f64,
    pub jref: f64,
    pub margin: f64,
    pub solref_limit: [f64; 2],
    pub solimp_limit: [f64; 5],
    pub solref_friction: [f64; 2],
    pub solimp_friction: [f64; 5],
}
impl Default for JointSpec {
    fn default() -> Self {
        JointSpec {
            name: String::new(),
            jtype: JNT_HINGE,
            pos: [0.0; 3],
            axis: [0.0, 0.0, 1.0],
            range: [0.0; 2],
            limited: false,
            damping: 0.0,
            frictionloss: 0.0,
            armature: 0.0,
            stiffness: 0.0,
            springref: 0.0,
            jref: 0.0,
            margin: 0.0,
            solref_limit: DEFAULT_SOLREF,
            solimp_limit: DEFAULT_SOLIMP,
            solref_friction: DEFAULT_SOLREF,
            solimp_friction: DEFAULT_SOLIMP,
        }
    }
}

#[derive(Clone, Debug)]
pub struct GeomSpec {
    pub name: String,
    pub gtype: i32,
    pub size: [f64; 3],
    pub pos: [f64; 3],
    pub quat: [f64; 4],
    pub mesh: Option<usize>,
    pub contype: i32,
    pub conaffinity: i32,
    pub condim: i32,
    pub group: i32,
    pub priority: i32,
    pub friction: [f64; 3],
    pub solmix: f64,
    pub solref: [f64; 2],
    pub solimp: [f64; 5],
    pub margin: f64,
    pub gap: f64,
    pub mass: Option<f64>,
    pub density: f64,
    pub rgba: [f32; 4],
}
impl Default for GeomSpec {
    fn default() -> Self {
        GeomSpec {
            name: String::new(),
            gtype: GEOM_SPHERE,
            size: [0.0; 3],
            pos: [0.0; 3],
            quat: [1.0, 0.0, 0.0, 0.0],
            mesh: None,
            contype: 1,
            conaffinity: 1,
            condim: 3,
            group: 0,
            priority: 0,
            friction: [1.0, 0.005, 0.0001],
            solmix: 1.0,
            solref: DEFAULT_SOLREF,
            solimp: DEFAULT_SOLIMP,
            margin: 0.0,
            gap: 0.0,
            mass: None,
            density: 1000.0,
            rgba: [0.5, 0.5, 0.5, 1.0],
        }
    }
}

#[derive(Clone, Debug)]
pub struct SiteSpec {
    pub name: String,
    pub pos: [f64; 3],
    pub quat: [f64; 4],
    pub size: [f64; 3],
}
impl Default for SiteSpec {
    fn default() -> Self {
        SiteSpec { name: String::new(), pos: [0.0; 3], quat: [1.0, 0.0, 0.0, 0.0], size: [0.005; 3] }
    }
}

#[derive(Clone, Debug)]
pub struct CameraSpec {
    pub name: String,
    pub pos: [f64; 3],
    pub quat: [f64; 4],
    pub fovy: f64,
}
impl Default for CameraSpec {
    fn default() -> Self {
        CameraSpec { name: String::new(), pos: [0.0; 3], quat: [1.0, 0.0, 0.0, 0.0], fovy: 45.0 }
    }
}

#[derive(Clone, Debug, Default)]
pub struct BodySpec {
    pub name: String,
    pub pos: [f64; 3],
    pub quat: [f64; 4],
    pub inertial: Option<InertialSpec>,
    pub joints: Vec<JointSpec>,
    pub geoms: Vec<GeomSpec>,
    pub sites: Vec<SiteSpec>,
    pub cameras: Vec<CameraSpec>,
    pub children: Vec<BodySpec>,
}

#[derive(Clone, Debug)]
pub struct ActuatorSpec {
    pub name: String,
    pub joint: String,
    pub gear: [f64; 6],
    pub ctrlrange: [f64; 2],
    pub ctrllimited: bool,
    pub forcerange: [f64; 2],
    pub forcelimited: bool,
    pub gainprm: [f64; 10],
    pub biastype: i32,
    pub biasprm: [f64; 10],
}
impl Default for ActuatorSpec {
    fn default() -> Self {
        ActuatorSpec {
            name: String::new(),
            joint: String::new(),
            gear: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ctrlrange: [0.0; 2],
            ctrllimited: false,
            forcerange: [0.0; 2],
            forcelimited: false,
            gainprm: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            biastype: 0,
            biasprm: [0.0; 10],
        }
    }
}

#[derive(Clone, Debug)]
pub struct MeshAsset {
    pub name: String,
    /// 처리 전 원본 (파일에서 읽은 것). 실행 중 만든 볼록 메시는 None.
    pub raw: Option<MeshSpec>,
    /// 처리 결과
    pub data: Option<MeshData>,
}

impl Clone for MeshSpec {
    fn clone(&self) -> Self {
        MeshSpec { name: self.name.clone(), vert: self.vert.clone(), face: self.face.clone(), scale: self.scale, maxhullvert: self.maxhullvert, needhull: self.needhull }
    }
}
impl std::fmt::Debug for MeshSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MeshSpec({} verts)", self.vert.len() / 3)
    }
}

#[derive(Clone, Debug, Default)]
pub struct Spec {
    pub model: String,
    pub opt: OptSpec,
    pub boundmass: f64,
    pub boundinertia: f64,
    pub meshes: Vec<MeshAsset>,
    pub world: BodySpec,
    pub actuators: Vec<ActuatorSpec>,
    pub excludes: Vec<(String, String)>,
}
