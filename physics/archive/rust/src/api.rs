//! 바깥에 보이는 API: 모델 읽기, 단계 진행, 상태 읽고 쓰기, 실행 중 물체 추가.

use crate::data::Data;
use crate::model::Model;
use crate::spec::Spec;
use std::collections::HashMap;

impl Model {
    /// MJCF 파일에서 읽는다. include · 메시 경로는 파일 디렉터리 기준.
    pub fn from_mjcf(path: &str) -> Result<Model, String> {
        let p = std::path::Path::new(path);
        let dir = p.parent().map(|x| x.to_path_buf()).unwrap_or_default();
        let src = std::fs::read_to_string(p).map_err(|e| format!("{path}: {e}"))?;
        let read = move |f: &str| std::fs::read(dir.join(f)).map_err(|e| format!("{f}: {e}"));
        Model::from_mjcf_str(&src, &read)
    }

    /// MJCF 텍스트 + 파일 읽기 함수 (wasm 은 메모리 VFS 를 넘긴다)
    pub fn from_mjcf_str(src: &str, read: &dyn Fn(&str) -> Result<Vec<u8>, String>) -> Result<Model, String> {
        let spec = crate::mjcf::parse_mjcf(src, read)?;
        crate::compile::compile(spec)
    }

    /// 메모리 VFS (이름 → 바이트) 로 읽는다
    pub fn from_mjcf_vfs(main: &str, vfs: &HashMap<String, Vec<u8>>) -> Result<Model, String> {
        let src = String::from_utf8(vfs.get(main).ok_or_else(|| format!("VFS 에 {main} 없음"))?.clone()).map_err(|_| "UTF-8 아님")?;
        let read = |f: &str| vfs.get(f).cloned().ok_or_else(|| format!("VFS 에 {f} 없음"));
        Model::from_mjcf_str(&src, &read)
    }

    /// Spec 을 다시 컴파일 (메시는 이미 처리된 것을 그대로 쓴다)
    pub fn from_spec(spec: Spec) -> Result<Model, String> {
        crate::compile::compile(spec)
    }
}

impl Data {
    /// mj_step
    pub fn step(&mut self, m: &Model) {
        crate::forward::step(m, self);
    }
    /// mj_forward
    pub fn forward(&mut self, m: &Model) {
        crate::forward::forward(m, self);
    }
}

/// 실행 중 추가하는 자유 물체의 도형
#[derive(Clone, Debug)]
pub enum Shape {
    /// 반치수 (m)
    Box([f64; 3]),
    Sphere(f64),
    /// 볼록 메시: 점들 (몸체 좌표, m). 볼록 껍질을 만든다.
    Convex(Vec<f32>),
}

/// 자유 물체 설명
#[derive(Clone, Debug)]
pub struct FreeBody {
    pub name: String,
    pub shape: Shape,
    pub pos: [f64; 3],
    pub quat: [f64; 4],
    pub mass: f64,
    pub friction: [f64; 3],
    pub condim: i32,
}

impl FreeBody {
    pub fn new(name: &str, shape: Shape, pos: [f64; 3], mass: f64) -> Self {
        FreeBody { name: name.into(), shape, pos, quat: [1.0, 0.0, 0.0, 0.0], mass, friction: [1.0, 0.005, 0.0001], condim: 3 }
    }
}

impl Model {
    /// 자유 물체를 더하거나(같은 이름이면 바꿔) 다시 컴파일한 새 모델을 돌려준다.
    /// 메시 처리는 새 물체만 한다(팔 메시는 Spec 에 처리된 채로 남아 있다).
    pub fn with_free_body(&self, fb: &FreeBody) -> Result<Model, String> {
        let mut spec = self.spec.clone();
        add_free_body(&mut spec, fb)?;
        Model::from_spec(spec)
    }

    /// 여러 물체를 한 번에 (재컴파일 한 번)
    pub fn with_free_bodies(&self, fbs: &[FreeBody]) -> Result<Model, String> {
        let mut spec = self.spec.clone();
        for fb in fbs {
            add_free_body(&mut spec, fb)?;
        }
        Model::from_spec(spec)
    }

    /// 이름으로 자유 물체를 뺀다
    pub fn without_body(&self, name: &str) -> Result<Model, String> {
        let mut spec = self.spec.clone();
        spec.world.children.retain(|b| b.name != name);
        Model::from_spec(spec)
    }
}

pub fn add_free_body(spec: &mut Spec, fb: &FreeBody) -> Result<(), String> {
    use crate::spec::*;
    spec.world.children.retain(|b| b.name != fb.name);
    let mut g = GeomSpec { name: fb.name.clone(), friction: fb.friction, condim: fb.condim, mass: Some(fb.mass), ..Default::default() };
    match &fb.shape {
        Shape::Box(h) => {
            g.gtype = GEOM_BOX;
            g.size = *h;
        }
        Shape::Sphere(r) => {
            g.gtype = GEOM_SPHERE;
            g.size = [*r, 0.0, 0.0];
        }
        Shape::Convex(pts) => {
            let mname = format!("{}__hull", fb.name);
            spec.meshes.retain(|m| m.name != mname);
            let data = crate::mesh::convex_from_points(&mname, pts)?;
            spec.meshes.push(MeshAsset { name: mname, raw: None, data: Some(data) });
            g.gtype = GEOM_MESH;
            g.mesh = Some(spec.meshes.len() - 1);
        }
    }
    let body = BodySpec {
        name: fb.name.clone(),
        pos: fb.pos,
        quat: fb.quat,
        joints: vec![JointSpec { name: fb.name.clone(), jtype: JNT_FREE, ..Default::default() }],
        geoms: vec![g],
        ..Default::default()
    };
    spec.world.children.push(body);
    Ok(())
}

impl Data {
    /// 이전 상태에서 이름이 같은 관절의 qpos/qvel, 구동기 ctrl 을 옮긴다 (재컴파일 뒤)
    pub fn carry_from(&mut self, m_new: &Model, m_old: &Model, old: &Data) {
        for (jn, name) in m_new.names_jnt.iter().enumerate() {
            if let Some(jo) = m_old.joint_id(name) {
                let (qn, qo) = (m_new.jnt_qposadr[jn] as usize, m_old.jnt_qposadr[jo] as usize);
                let (vn, vo) = (m_new.jnt_dofadr[jn] as usize, m_old.jnt_dofadr[jo] as usize);
                let (nq, nv) = match m_new.jnt_type[jn] {
                    0 => (7, 6),
                    1 => (4, 3),
                    _ => (1, 1),
                };
                self.qpos[qn..qn + nq].copy_from_slice(&old.qpos[qo..qo + nq]);
                self.qvel[vn..vn + nv].copy_from_slice(&old.qvel[vo..vo + nv]);
            }
        }
        for (an, name) in m_new.names_actuator.iter().enumerate() {
            if let Some(ao) = m_old.actuator_id(name) {
                self.ctrl[an] = old.ctrl[ao];
            }
        }
        self.time = old.time;
    }
}
