//! Spec → Model 컴파일 (MuJoCo `mjCModel::Compile` + `mj_setConst` 의 필요한 부분).

use crate::data::Data;
use crate::math::*;
use crate::mesh::{uu_eig3, uu_mulquat, uu_mulvecmat, uu_normvec, uu_quat2mat};
use crate::model::*;
use crate::spec::*;

const MJEPS: f64 = 1e-14;
const FRAME_EPS: f64 = 1e-6;

struct FlatBody<'a> {
    b: &'a BodySpec,
    parent: usize,
}

fn flatten<'a>(b: &'a BodySpec, parent: usize, out: &mut Vec<FlatBody<'a>>) {
    let id = out.len();
    out.push(FlatBody { b, parent });
    for c in &b.children {
        flatten(c, id, out);
    }
}

fn null_pose(pos: &[f64], quat: Option<&[f64]>) -> bool {
    if pos[0].abs() >= FRAME_EPS || pos[1].abs() >= FRAME_EPS || pos[2].abs() >= FRAME_EPS {
        return false;
    }
    if let Some(q) = quat {
        let plus = (q[0] - 1.0).abs() < FRAME_EPS && q[1].abs() < FRAME_EPS && q[2].abs() < FRAME_EPS && q[3].abs() < FRAME_EPS;
        let minus = (q[0] + 1.0).abs() < FRAME_EPS && q[1].abs() < FRAME_EPS && q[2].abs() < FRAME_EPS && q[3].abs() < FRAME_EPS;
        return plus || minus;
    }
    true
}

/// mjuu_frameaccum
fn frameaccum(pos: &mut [f64; 3], quat: &mut [f64; 4], cpos: &[f64], cquat: &[f64]) {
    let mat = uu_quat2mat(quat);
    let v = uu_mulvecmat(cpos, &mat);
    pos[0] += v[0];
    pos[1] += v[1];
    pos[2] += v[2];
    *quat = uu_mulquat(quat, cquat);
}

/// mjuu_fullInertia: (iquat, 주관성) 과 오류 여부
fn full_inertia(f: &[f64; 6]) -> ([f64; 4], [f64; 3], bool) {
    let full = [f[0], f[3], f[4], f[3], f[1], f[5], f[4], f[5], f[2]];
    let mut ev = [0.0; 3];
    let mut q = [0.0; 4];
    uu_eig3(&mut ev, &mut q, &full, 4e-15);
    (q, ev, ev[2] < MJEPS)
}

/// mjuu_globalinertia
fn global_inertia(local: &[f64; 3], quat: &[f64; 4]) -> [f64; 6] {
    let mat = uu_quat2mat(quat);
    let t = [
        mat[0] * local[0],
        mat[3] * local[0],
        mat[6] * local[0],
        mat[1] * local[1],
        mat[4] * local[1],
        mat[7] * local[1],
        mat[2] * local[2],
        mat[5] * local[2],
        mat[8] * local[2],
    ];
    [
        mat[0] * t[0] + mat[1] * t[3] + mat[2] * t[6],
        mat[3] * t[1] + mat[4] * t[4] + mat[5] * t[7],
        mat[6] * t[2] + mat[7] * t[5] + mat[8] * t[8],
        mat[0] * t[1] + mat[1] * t[4] + mat[2] * t[7],
        mat[0] * t[2] + mat[1] * t[5] + mat[2] * t[8],
        mat[3] * t[2] + mat[4] * t[5] + mat[5] * t[8],
    ]
}

/// 컴파일된 geom 하나 (mjCGeom::Compile 결과)
struct CGeom {
    pos: [f64; 3],
    quat: [f64; 4],
    size: [f64; 3],
    aabb: [f64; 6],
    rbound: f64,
    mass: f64,
    inertia: [f64; 3],
}

fn compile_geom(spec: &Spec, g: &GeomSpec, infer: bool) -> Result<CGeom, String> {
    let mut c = CGeom { pos: g.pos, quat: g.quat, size: g.size, aabb: [0.0; 6], rbound: 0.0, mass: 0.0, inertia: [0.0; 3] };
    uu_normvec(&mut c.quat);
    let mesh = match g.mesh {
        Some(i) => Some(spec.meshes[i].data.as_ref().ok_or("메시가 처리되지 않음")?),
        None => None,
    };
    if g.gtype == GEOM_MESH && mesh.is_none() {
        return Err(format!("mesh geom '{}' 에 mesh 가 없음", g.name));
    }
    if let Some(me) = mesh {
        let center = [0.0; 3];
        let mut meshpos = crate::mesh::uu_quat2mat(&me.quat);
        let _ = &mut meshpos;
        let mut mp = rot_vec_quat(&center, &me.quat);
        mp[0] += me.pos[0];
        mp[1] += me.pos[1];
        mp[2] += me.pos[2];
        frameaccum(&mut c.pos, &mut c.quat, &mp, &me.quat);
    }
    // 크기 확인
    let ninfo = match g.gtype {
        GEOM_PLANE => 0,
        GEOM_SPHERE => 1,
        GEOM_CAPSULE | GEOM_CYLINDER => 2,
        GEOM_ELLIPSOID | GEOM_BOX => 3,
        _ => 0,
    };
    if g.gtype == GEOM_PLANE && c.size[2] <= 0.0 {
        return Err("plane size(3) 는 양수".into());
    }
    for i in 0..ninfo {
        if c.size[i] <= 0.0 {
            return Err(format!("geom '{}': size {i} 는 양수", g.name));
        }
    }
    if let Some(me) = mesh {
        let a = me.aamm;
        c.size = [a[0].abs().max(a[3].abs()), a[1].abs().max(a[4].abs()), a[2].abs().max(a[5].abs())];
        c.rbound = (c.size[0] * c.size[0] + c.size[1] * c.size[1] + c.size[2] * c.size[2]).sqrt();
    }
    // aabb (컴파일러판; setBound 가 원시 도형은 다시 쓴다)
    let aamm: [f64; 6] = match g.gtype {
        GEOM_SPHERE => [-c.size[0], -c.size[0], -c.size[0], c.size[0], c.size[0], c.size[0]],
        GEOM_CAPSULE => [-c.size[0], -c.size[0], -(c.size[0] + c.size[1]), c.size[0], c.size[0], c.size[0] + c.size[1]],
        GEOM_CYLINDER => [-c.size[0], -c.size[0], -c.size[1], c.size[0], c.size[0], c.size[1]],
        GEOM_MESH => mesh.unwrap().aamm,
        GEOM_PLANE => [-MAXVAL, -MAXVAL, -MAXVAL, MAXVAL, MAXVAL, 0.0],
        _ => [-c.size[0], -c.size[1], -c.size[2], c.size[0], c.size[1], c.size[2]],
    };
    c.aabb = [
        (aamm[3] + aamm[0]) / 2.0,
        (aamm[4] + aamm[1]) / 2.0,
        (aamm[5] + aamm[2]) / 2.0,
        (aamm[3] - aamm[0]) / 2.0,
        (aamm[4] - aamm[1]) / 2.0,
        (aamm[5] - aamm[2]) / 2.0,
    ];
    if infer {
        let volume = match g.gtype {
            GEOM_MESH => mesh.unwrap().volume,
            GEOM_SPHERE => 4.0 * PI * c.size[0] * c.size[0] * c.size[0] / 3.0,
            GEOM_CAPSULE => {
                let h = 2.0 * c.size[1];
                let r = c.size[0];
                PI * (r * r * h + 4.0 * r * r * r / 3.0)
            }
            GEOM_CYLINDER => {
                let h = 2.0 * c.size[1];
                let r = c.size[0];
                PI * r * r * h
            }
            GEOM_ELLIPSOID => 4.0 * PI * c.size[0] * c.size[1] * c.size[2] / 3.0,
            GEOM_BOX => c.size[0] * c.size[1] * c.size[2] * 8.0,
            _ => 0.0,
        };
        let mut set = false;
        match g.mass {
            Some(m) => {
                if m == 0.0 {
                    c.mass = 0.0;
                } else if volume > MJEPS {
                    c.mass = m;
                    set = true;
                }
            }
            None => {
                if g.density == 0.0 {
                    c.mass = 0.0;
                } else {
                    c.mass = g.density * volume;
                    set = true;
                }
            }
        }
        if set {
            let m = c.mass;
            let s = c.size;
            c.inertia = match g.gtype {
                GEOM_MESH => {
                    let b = mesh.unwrap().boxsz;
                    [m * (b[1] * b[1] + b[2] * b[2]) / 3.0, m * (b[0] * b[0] + b[2] * b[2]) / 3.0, m * (b[0] * b[0] + b[1] * b[1]) / 3.0]
                }
                GEOM_SPHERE => {
                    let i = 2.0 * m * s[0] * s[0] / 5.0;
                    [i, i, i]
                }
                GEOM_CAPSULE => {
                    let (r, h) = (s[0], 2.0 * s[1]);
                    let sm = m * 4.0 * r / (4.0 * r + 3.0 * h);
                    let cm = m - sm;
                    let mut i = [cm * (3.0 * r * r + h * h) / 12.0, 0.0, cm * r * r / 2.0];
                    i[1] = i[0];
                    let si = 2.0 * sm * r * r / 5.0;
                    i[0] += si + sm * h * (3.0 * r + 2.0 * h) / 8.0;
                    i[1] += si + sm * h * (3.0 * r + 2.0 * h) / 8.0;
                    i[2] += si;
                    i
                }
                GEOM_CYLINDER => {
                    let (r, h) = (s[0], 2.0 * s[1]);
                    let a = m * (3.0 * r * r + h * h) / 12.0;
                    [a, a, m * r * r / 2.0]
                }
                GEOM_ELLIPSOID => {
                    let (s00, s11, s22) = (s[0] * s[0], s[1] * s[1], s[2] * s[2]);
                    [m * (s11 + s22) / 5.0, m * (s00 + s22) / 5.0, m * (s00 + s11) / 5.0]
                }
                GEOM_BOX => {
                    let (s00, s11, s22) = (s[0] * s[0], s[1] * s[1], s[2] * s[2]);
                    [m * (s11 + s22) / 3.0, m * (s00 + s22) / 3.0, m * (s00 + s11) / 3.0]
                }
                _ => [0.0; 3],
            };
        }
    }
    Ok(c)
}

pub fn compile(mut spec: Spec) -> Result<Model, String> {
    // 메시: 충돌하는 geom 이 쓰는 메시만 볼록 껍질
    let mut need = vec![false; spec.meshes.len()];
    fn mark(b: &BodySpec, need: &mut [bool]) {
        for g in &b.geoms {
            if let Some(i) = g.mesh {
                if g.gtype == GEOM_MESH && (g.contype != 0 || g.conaffinity != 0) {
                    need[i] = true;
                }
            }
        }
        for c in &b.children {
            mark(c, need);
        }
    }
    mark(&spec.world, &mut need);
    crate::mjcf::process_meshes(&mut spec, &need)?;

    let mut flat = Vec::new();
    flatten(&spec.world, 0, &mut flat);
    let nbody = flat.len();
    let o = &spec.opt;
    let opt = Opt {
        timestep: o.timestep,
        impratio: o.impratio,
        tolerance: o.tolerance,
        ls_tolerance: o.ls_tolerance,
        noslip_tolerance: o.noslip_tolerance,
        ccd_tolerance: o.ccd_tolerance,
        gravity: o.gravity,
        o_margin: 0.0,
        o_solref: DEFAULT_SOLREF,
        o_solimp: DEFAULT_SOLIMP,
        o_friction: [1.0, 1.0, 0.005, 0.0001, 0.0001],
        integrator: o.integrator,
        cone: o.cone,
        jacobian: o.jacobian,
        solver: o.solver,
        iterations: o.iterations,
        ls_iterations: o.ls_iterations,
        noslip_iterations: o.noslip_iterations,
        ccd_iterations: o.ccd_iterations,
        disableflags: o.disableflags,
        enableflags: o.enableflags,
    };
    if o.noslip_iterations > 0 {
        return Err("noslip 은 지원하지 않음".into());
    }

    let mut m = Model {
        spec: Spec::default(),
        opt,
        stat: Stat::default(),
        nq: 0,
        nv: 0,
        nu: 0,
        nbody,
        njnt: 0,
        ngeom: 0,
        nsite: 0,
        ncam: 0,
        nmesh: 0,
        ntree: 0,
        nM: 0,
        nC: 0,
        nD: 0,
        npolygonmax: 0,
        nmeshdegmax: 0,
        qpos0: vec![],
        qpos_spring: vec![],
        body_parentid: vec![0; nbody],
        body_rootid: vec![0; nbody],
        body_weldid: vec![0; nbody],
        body_jntnum: vec![0; nbody],
        body_jntadr: vec![-1; nbody],
        body_dofnum: vec![0; nbody],
        body_dofadr: vec![-1; nbody],
        body_treeid: vec![-1; nbody],
        body_geomnum: vec![0; nbody],
        body_geomadr: vec![-1; nbody],
        body_simple: vec![0; nbody],
        body_sameframe: vec![0; nbody],
        body_pos: vec![0.0; 3 * nbody],
        body_quat: vec![0.0; 4 * nbody],
        body_ipos: vec![0.0; 3 * nbody],
        body_iquat: vec![0.0; 4 * nbody],
        body_mass: vec![0.0; nbody],
        body_subtreemass: vec![0.0; nbody],
        body_inertia: vec![0.0; 3 * nbody],
        body_invweight0: vec![0.0; 2 * nbody],
        body_contype: vec![0; nbody],
        body_conaffinity: vec![0; nbody],
        body_margin: vec![0.0; nbody],
        jnt_type: vec![],
        jnt_qposadr: vec![],
        jnt_dofadr: vec![],
        jnt_bodyid: vec![],
        jnt_limited: vec![],
        jnt_solref: vec![],
        jnt_solimp: vec![],
        jnt_pos: vec![],
        jnt_axis: vec![],
        jnt_stiffness: vec![],
        jnt_range: vec![],
        jnt_margin: vec![],
        dof_bodyid: vec![],
        dof_jntid: vec![],
        dof_parentid: vec![],
        dof_treeid: vec![],
        dof_Madr: vec![],
        dof_simplenum: vec![],
        dof_solref: vec![],
        dof_solimp: vec![],
        dof_frictionloss: vec![],
        dof_armature: vec![],
        dof_damping: vec![],
        dof_invweight0: vec![],
        dof_M0: vec![],
        dof_length: vec![],
        tree_bodyadr: vec![],
        tree_bodynum: vec![],
        tree_dofadr: vec![],
        tree_dofnum: vec![],
        geom_type: vec![],
        geom_contype: vec![],
        geom_conaffinity: vec![],
        geom_condim: vec![],
        geom_bodyid: vec![],
        geom_dataid: vec![],
        geom_group: vec![],
        geom_priority: vec![],
        geom_sameframe: vec![],
        geom_solmix: vec![],
        geom_solref: vec![],
        geom_solimp: vec![],
        geom_size: vec![],
        geom_aabb: vec![],
        geom_rbound: vec![],
        geom_pos: vec![],
        geom_quat: vec![],
        geom_friction: vec![],
        geom_margin: vec![],
        geom_gap: vec![],
        geom_rgba: vec![],
        site_bodyid: vec![],
        site_sameframe: vec![],
        site_pos: vec![],
        site_quat: vec![],
        site_size: vec![],
        cam_bodyid: vec![],
        cam_pos: vec![],
        cam_quat: vec![],
        cam_fovy: vec![],
        mesh_vertadr: vec![],
        mesh_vertnum: vec![],
        mesh_faceadr: vec![],
        mesh_facenum: vec![],
        mesh_graphadr: vec![],
        mesh_extrema: vec![],
        mesh_vert: vec![],
        mesh_face: vec![],
        mesh_graph: vec![],
        mesh_scale: vec![],
        mesh_pos: vec![],
        mesh_quat: vec![],
        mesh_polynum: vec![],
        mesh_polyadr: vec![],
        mesh_polynormal: vec![],
        mesh_polyvertadr: vec![],
        mesh_polyvertnum: vec![],
        mesh_polyvert: vec![],
        mesh_polymapadr: vec![],
        mesh_polymapnum: vec![],
        mesh_polymap: vec![],
        actuator_trnid: vec![],
        actuator_gainprm: vec![],
        actuator_biastype: vec![],
        actuator_biasprm: vec![],
        actuator_ctrllimited: vec![],
        actuator_ctrlrange: vec![],
        actuator_forcelimited: vec![],
        actuator_forcerange: vec![],
        actuator_gear: vec![],
        actuator_acc0: vec![],
        actuator_length0: vec![],
        M_rownnz: vec![],
        M_rowadr: vec![],
        M_colind: vec![],
        exclude_signature: vec![],
        names_body: flat.iter().map(|f| f.b.name.clone()).collect(),
        names_jnt: vec![],
        names_geom: vec![],
        names_site: vec![],
        names_cam: vec![],
        names_actuator: vec![],
        names_mesh: spec.meshes.iter().map(|x| x.name.clone()).collect(),
    };

    // ---------------------------------------------------- 몸체별 컴파일 (mjCBody::Compile)
    let mut lastdof = vec![-1i32; nbody];
    let mut nq = 0usize;
    let mut nv = 0usize;
    for (i, fb) in flat.iter().enumerate() {
        let b = fb.b;
        let parent = fb.parent;
        m.body_parentid[i] = if i == 0 { 0 } else { parent as i32 };
        // weldid: 관절이 있으면 자기, 아니면 부모의 weldid
        m.body_weldid[i] = if i == 0 || !b.joints.is_empty() { i as i32 } else { m.body_weldid[parent] };
        m.body_rootid[i] = if i == 0 || parent == 0 { i as i32 } else { m.body_rootid[parent] };
        let mut quat = b.quat;
        uu_normvec(&mut quat);
        m.body_pos[3 * i..3 * i + 3].copy_from_slice(&b.pos);
        m.body_quat[4 * i..4 * i + 4].copy_from_slice(&quat);

        // 관성
        let mut ipos: Option<[f64; 3]> = None;
        let mut iquat = [1.0, 0.0, 0.0, 0.0];
        let mut mass = 0.0;
        let mut inertia = [0.0; 3];
        if let Some(inr) = &b.inertial {
            ipos = Some(inr.pos);
            iquat = inr.quat;
            uu_normvec(&mut iquat);
            mass = inr.mass;
            if let Some(f) = inr.full {
                let mat = uu_quat2mat(&iquat);
                let full = [f[0], f[3], f[4], f[3], f[1], f[5], f[4], f[5], f[2]];
                // mjuu_mulRMRT
                let mut t = [0.0; 9];
                for r in 0..3 {
                    for c in 0..3 {
                        t[3 * r + c] = mat[3 * r] * full[c] + mat[3 * r + 1] * full[3 + c] + mat[3 * r + 2] * full[6 + c];
                    }
                }
                let mut fb2 = [0.0; 9];
                for r in 0..3 {
                    for c in 0..3 {
                        fb2[3 * r + c] = t[3 * r] * mat[3 * c] + t[3 * r + 1] * mat[3 * c + 1] + t[3 * r + 2] * mat[3 * c + 2];
                    }
                }
                let fbody = [fb2[0], fb2[4], fb2[8], fb2[1], fb2[2], fb2[5]];
                let (q, ev, err) = full_inertia(&fbody);
                if err && (i == 0 || spec.boundinertia <= 0.0) {
                    return Err(format!("body '{}': fullinertia 고윳값이 양수가 아님", b.name));
                }
                iquat = q;
                inertia = ev;
            } else if let Some(d) = inr.diag {
                inertia = d;
            }
        }
        let explicit = b.inertial.is_some();
        // geom 컴파일
        let mut cgeoms = Vec::with_capacity(b.geoms.len());
        for g in &b.geoms {
            let infer = i > 0 && !explicit && g.group >= 0 && g.group <= 5;
            cgeoms.push(compile_geom(&spec, g, infer)?);
        }
        if i > 0 && ipos.is_none() {
            // InertiaFromGeom
            let sel: Vec<&CGeom> = cgeoms.iter().zip(&b.geoms).filter(|(c, g)| g.group >= 0 && g.group <= 5 && c.mass > MJEPS).map(|(c, _)| c).collect();
            if sel.len() == 1 {
                ipos = Some(sel[0].pos);
                iquat = sel[0].quat;
                mass = sel[0].mass;
                inertia = sel[0].inertia;
            } else if sel.len() > 1 {
                let mut com = [0.0; 3];
                mass = 0.0;
                for c in &sel {
                    mass += c.mass;
                    com[0] += c.mass * c.pos[0];
                    com[1] += c.mass * c.pos[1];
                    com[2] += c.mass * c.pos[2];
                }
                if mass < MJEPS {
                    return Err(format!("body '{}': 질량이 너무 작음", b.name));
                }
                let ip = [com[0] / mass, com[1] / mass, com[2] / mass];
                let mut toti = [0.0; 6];
                for c in &sel {
                    let dp = [c.pos[0] - ip[0], c.pos[1] - ip[1], c.pos[2] - ip[2]];
                    let i0 = global_inertia(&c.inertia, &c.quat);
                    let mm = c.mass;
                    let i1 = [
                        mm * (dp[1] * dp[1] + dp[2] * dp[2]),
                        mm * (dp[0] * dp[0] + dp[2] * dp[2]),
                        mm * (dp[0] * dp[0] + dp[1] * dp[1]),
                        -mm * dp[0] * dp[1],
                        -mm * dp[0] * dp[2],
                        -mm * dp[1] * dp[2],
                    ];
                    for j in 0..6 {
                        toti[j] = toti[j] + i0[j] + i1[j];
                    }
                }
                let (q, ev, err) = full_inertia(&toti);
                if err && (spec.boundinertia <= 0.0 || ev[2] < -MJEPS * ev[0].max(1.0)) {
                    return Err(format!("body '{}': 관성 주축 계산 실패", b.name));
                }
                ipos = Some(ip);
                iquat = q;
                inertia = ev;
            }
        }
        let ipos = match ipos {
            Some(p) => p,
            None => {
                iquat = quat;
                b.pos
            }
        };
        if i > 0 {
            mass = mass.max(spec.boundmass);
            for k in 0..3 {
                inertia[k] = inertia[k].max(spec.boundinertia);
            }
            if mass < 0.0 || inertia.iter().any(|&x| x < 0.0) {
                return Err(format!("body '{}': 질량 · 관성이 음수", b.name));
            }
            if inertia[0] + inertia[1] < inertia[2] || inertia[0] + inertia[2] < inertia[1] || inertia[1] + inertia[2] < inertia[0] {
                return Err(format!("body '{}': 관성이 A + B >= C 를 만족하지 않음", b.name));
            }
        }
        m.body_ipos[3 * i..3 * i + 3].copy_from_slice(&ipos);
        m.body_iquat[4 * i..4 * i + 4].copy_from_slice(&iquat);
        m.body_mass[i] = mass;
        m.body_inertia[3 * i..3 * i + 3].copy_from_slice(&inertia);

        // 관절 · dof
        let dofs: usize = b.joints.iter().map(|j| match j.jtype {
            JNT_FREE => 6,
            JNT_BALL => 3,
            _ => 1,
        }).sum();
        if dofs > 6 {
            return Err(format!("body '{}': dof 가 6 보다 많음", b.name));
        }
        if b.joints.iter().any(|j| j.jtype == JNT_FREE) && (b.joints.len() > 1 || parent != 0) {
            return Err("free joint 는 world 의 자식에 혼자만".into());
        }
        m.body_jntnum[i] = b.joints.len() as i32;
        m.body_jntadr[i] = if b.joints.is_empty() { -1 } else { m.njnt as i32 };
        m.body_dofnum[i] = dofs as i32;
        m.body_dofadr[i] = if dofs > 0 { nv as i32 } else { -1 };
        lastdof[i] = if i == 0 { -1 } else { lastdof[parent] };
        for j in &b.joints {
            let jid = m.njnt;
            m.njnt += 1;
            m.names_jnt.push(j.name.clone());
            m.jnt_type.push(j.jtype);
            m.jnt_qposadr.push(nq as i32);
            m.jnt_dofadr.push(nv as i32);
            m.jnt_bodyid.push(i as i32);
            m.jnt_limited.push(j.limited as u8);
            m.jnt_solref.extend(j.solref_limit);
            m.jnt_solimp.extend(j.solimp_limit);
            m.jnt_pos.extend(j.pos);
            m.jnt_axis.extend(j.axis);
            m.jnt_stiffness.push(j.stiffness);
            m.jnt_range.extend(j.range);
            m.jnt_margin.push(j.margin);
            let _ = jid;
            match j.jtype {
                JNT_FREE => {
                    m.qpos0.extend(b.pos);
                    m.qpos0.extend(quat);
                    m.qpos_spring.extend(b.pos);
                    m.qpos_spring.extend(quat);
                    nq += 7;
                }
                JNT_BALL => {
                    m.qpos0.extend([1.0, 0.0, 0.0, 0.0]);
                    m.qpos_spring.extend([1.0, 0.0, 0.0, 0.0]);
                    nq += 4;
                }
                _ => {
                    m.qpos0.push(j.jref);
                    m.qpos_spring.push(j.springref);
                    nq += 1;
                }
            }
            let jnv = match j.jtype {
                JNT_FREE => 6,
                JNT_BALL => 3,
                _ => 1,
            };
            for _ in 0..jnv {
                m.dof_bodyid.push(i as i32);
                m.dof_jntid.push(jid as i32);
                m.dof_solref.extend(j.solref_friction);
                m.dof_solimp.extend(j.solimp_friction);
                m.dof_frictionloss.push(j.frictionloss);
                m.dof_armature.push(j.armature);
                m.dof_damping.push(j.damping);
                m.dof_parentid.push(lastdof[i]);
                lastdof[i] = nv as i32;
                nv += 1;
            }
        }

        // geom 배열
        m.body_geomnum[i] = b.geoms.len() as i32;
        m.body_geomadr[i] = if b.geoms.is_empty() { -1 } else { m.ngeom as i32 };
        for (g, c) in b.geoms.iter().zip(&cgeoms) {
            m.ngeom += 1;
            m.names_geom.push(g.name.clone());
            m.geom_type.push(g.gtype);
            m.geom_contype.push(g.contype);
            m.geom_conaffinity.push(g.conaffinity);
            m.geom_condim.push(g.condim);
            m.geom_bodyid.push(i as i32);
            m.geom_dataid.push(if g.gtype == GEOM_MESH { g.mesh.map(|x| x as i32).unwrap_or(-1) } else { -1 });
            m.geom_group.push(g.group);
            m.geom_priority.push(g.priority);
            m.geom_solmix.push(g.solmix);
            m.geom_solref.extend(g.solref);
            m.geom_solimp.extend(g.solimp);
            m.geom_size.extend(c.size);
            m.geom_aabb.extend(c.aabb);
            m.geom_rbound.push(c.rbound);
            m.geom_pos.extend(c.pos);
            m.geom_quat.extend(c.quat);
            m.geom_friction.extend(g.friction);
            m.geom_margin.push(g.margin);
            m.geom_gap.push(g.gap);
            m.geom_rgba.extend(g.rgba);
            if g.gtype == GEOM_PLANE && m.body_weldid[i] != 0 {
                return Err("plane 은 움직이지 않는 body 에만".into());
            }
        }
        for s in &b.sites {
            m.nsite += 1;
            m.names_site.push(s.name.clone());
            m.site_bodyid.push(i as i32);
            m.site_pos.extend(s.pos);
            m.site_quat.extend(s.quat);
            m.site_size.extend(s.size);
        }
        for c in &b.cameras {
            m.ncam += 1;
            m.names_cam.push(c.name.clone());
            m.cam_bodyid.push(i as i32);
            m.cam_pos.extend(c.pos);
            m.cam_quat.extend(c.quat);
            m.cam_fovy.push(c.fovy);
        }
    }
    m.nq = nq;
    m.nv = nv;

    // ---------------------------------------------------- body_simple (CopyTree + 사전 계산과 같은 규칙)
    for i in 0..nbody {
        let pid = m.body_parentid[i] as usize;
        let ipos = &m.body_ipos[3 * i..3 * i + 3];
        let iq = &m.body_iquat[4 * i..4 * i + 4];
        m.body_simple[i] = (null_pose(ipos, Some(iq)) && (m.body_rootid[i] as usize == i || (m.body_parentid[pid] == 0 && m.body_dofnum[pid] == 0))) as u8;
        if i > 0 && m.body_parentid[i] > 0 {
            m.body_simple[pid] = 0;
        }
        let mut rotfound = false;
        let ja = m.body_jntadr[i];
        for j in 0..m.body_jntnum[i] as usize {
            let jid = ja as usize + j;
            let ax = &m.jnt_axis[3 * jid..3 * jid + 3];
            let aligned = (ax[0].abs() > MJEPS) as i32 + (ax[1].abs() > MJEPS) as i32 + (ax[2].abs() > MJEPS) as i32 == 1;
            let t = m.jnt_type[jid];
            if rotfound || !null_pose(&m.jnt_pos[3 * jid..3 * jid + 3], None) || ((t == JNT_HINGE || t == JNT_SLIDE) && !aligned) {
                m.body_simple[i] = 0;
            }
            if t == JNT_BALL || t == JNT_HINGE {
                rotfound = true;
            }
        }
        if m.body_simple[i] != 0 && m.body_dofnum[i] != 0 {
            m.body_simple[i] = 2;
            for j in 0..m.body_jntnum[i] as usize {
                if m.jnt_type[ja as usize + j] != JNT_SLIDE {
                    m.body_simple[i] = 1;
                    break;
                }
            }
        }
    }
    // 부모가 된 몸체는 simple 이 아니다 (나중 자식이 부모를 내린다)
    for i in 1..nbody {
        if m.body_parentid[i] > 0 {
            m.body_simple[m.body_parentid[i] as usize] = 0;
        }
    }
    // dof_simplenum
    m.dof_simplenum = vec![0; nv];
    let mut count = 0;
    for i in (0..nv).rev() {
        if m.body_simple[m.dof_bodyid[i] as usize] != 0 {
            count += 1;
        } else {
            count = 0;
        }
        m.dof_simplenum[i] = count;
    }
    // trees
    m.dof_treeid = vec![0; nv];
    let mut ntree = 0;
    for i in 0..nv {
        if m.dof_parentid[i] == -1 {
            ntree += 1;
        }
        m.dof_treeid[i] = ntree - 1;
    }
    m.ntree = ntree as usize;
    // M 구조
    m.dof_Madr = vec![0; nv];
    let mut nm = 0;
    for i in 0..nv {
        m.dof_Madr[i] = nm;
        let mut j = i as i32;
        while j >= 0 {
            nm += 1;
            j = m.dof_parentid[j as usize];
        }
    }
    m.nM = nm as usize;
    m.nD = 2 * m.nM - nv;
    m.M_rownnz = vec![0; nv];
    m.M_rowadr = vec![0; nv];
    for i in (0..nv).rev() {
        m.M_rownnz[i] += 1;
        if m.dof_simplenum[i] == 0 {
            let mut j = i as i32;
            loop {
                j = m.dof_parentid[j as usize];
                if j < 0 {
                    break;
                }
                m.M_rownnz[i] += 1;
            }
        }
    }
    for i in 1..nv {
        m.M_rowadr[i] = m.M_rowadr[i - 1] + m.M_rownnz[i - 1];
    }
    m.nC = if nv > 0 { (m.M_rowadr[nv - 1] + m.M_rownnz[nv - 1]) as usize } else { 0 };
    m.M_colind = vec![0; m.nC];
    let mut rem = m.M_rownnz.clone();
    for i in (0..nv).rev() {
        rem[i] -= 1;
        m.M_colind[(m.M_rowadr[i] + rem[i]) as usize] = i as i32;
        if m.dof_simplenum[i] == 0 {
            let mut j = i as i32;
            loop {
                j = m.dof_parentid[j as usize];
                if j < 0 {
                    break;
                }
                rem[i] -= 1;
                m.M_colind[(m.M_rowadr[i] + rem[i]) as usize] = j;
            }
        }
    }

    // ---------------------------------------------------- 메시 배열
    let mut vadr = 0;
    let mut fadr = 0;
    let mut gadr = 0;
    let mut padr = 0;
    let mut pvadr = 0;
    let mut pmadr = 0;
    for me in &spec.meshes {
        let d = me.data.as_ref().unwrap();
        let nvm = d.vert.len() / 3;
        m.nmesh += 1;
        m.mesh_vertadr.push(vadr as i32);
        m.mesh_vertnum.push(nvm as i32);
        m.mesh_faceadr.push(fadr as i32);
        m.mesh_facenum.push((d.face.len() / 3) as i32);
        m.mesh_vert.extend(&d.vert);
        m.mesh_face.extend(&d.face);
        m.mesh_scale.extend(d.scale);
        m.mesh_pos.extend(d.pos);
        m.mesh_quat.extend(d.quat);
        let mut ext = [0i32; 27];
        if !d.graph.is_empty() {
            m.mesh_graphadr.push(gadr as i32);
            m.mesh_graph.extend(&d.graph);
            gadr += d.graph.len();
            let ng = d.graph[0] as usize;
            let mut maxv = [f32::MIN; 27];
            for local in 0..ng {
                let gid = d.graph[2 + ng + local] as usize;
                let (x, y, z) = (d.vert[3 * gid], d.vert[3 * gid + 1], d.vert[3 * gid + 2]);
                let mut k = 0;
                for cx in -1..=1 {
                    for cy in -1..=1 {
                        for cz in -1..=1 {
                            let dot = x * cx as f32 + y * cy as f32 + z * cz as f32;
                            if dot > maxv[k] {
                                maxv[k] = dot;
                                ext[k] = local as i32;
                            }
                            k += 1;
                        }
                    }
                }
            }
        } else {
            m.mesh_graphadr.push(-1);
        }
        m.mesh_extrema.extend(ext);
        m.mesh_polynum.push(d.polygons.len() as i32);
        m.mesh_polyadr.push(padr as i32);
        m.mesh_polynormal.extend(&d.polygon_normals);
        for p in &d.polygons {
            m.mesh_polyvertadr.push(pvadr as i32);
            m.mesh_polyvertnum.push(p.len() as i32);
            m.mesh_polyvert.extend(p);
            pvadr += p.len();
        }
        padr += d.polygons.len();
        for v in 0..nvm {
            let pm = d.polygon_map.get(v).map(|x| x.as_slice()).unwrap_or(&[]);
            m.mesh_polymapadr.push(pmadr as i32);
            m.mesh_polymapnum.push(pm.len() as i32);
            m.mesh_polymap.extend(pm);
            pmadr += pm.len();
        }
        vadr += nvm;
        fadr += d.face.len() / 3;
    }
    m.npolygonmax = m.mesh_polyvertnum.iter().copied().max().unwrap_or(0) as usize;
    m.nmeshdegmax = m.mesh_polymapnum.iter().copied().max().unwrap_or(0) as usize;

    // ---------------------------------------------------- 구동기
    for a in &spec.actuators {
        let jid = m.joint_id(&a.joint).ok_or_else(|| format!("actuator '{}': joint '{}' 없음", a.name, a.joint))?;
        let t = m.jnt_type[jid];
        if t != JNT_HINGE && t != JNT_SLIDE {
            return Err("구동기는 hinge/slide 관절만".into());
        }
        if a.ctrllimited && a.ctrlrange[0] >= a.ctrlrange[1] {
            return Err("ctrlrange 가 잘못됨".into());
        }
        m.nu += 1;
        m.names_actuator.push(a.name.clone());
        m.actuator_trnid.extend([jid as i32, -1]);
        m.actuator_gainprm.extend(a.gainprm);
        m.actuator_biastype.push(a.biastype);
        m.actuator_biasprm.extend(a.biasprm);
        m.actuator_ctrllimited.push(a.ctrllimited as u8);
        m.actuator_ctrlrange.extend(a.ctrlrange);
        m.actuator_forcelimited.push(a.forcelimited as u8);
        m.actuator_forcerange.extend(a.forcerange);
        m.actuator_gear.extend(a.gear);
    }
    m.actuator_acc0 = vec![0.0; m.nu];
    m.actuator_length0 = vec![0.0; m.nu];

    // 충돌 제외
    for (b1, b2) in &spec.excludes {
        let i1 = m.body_id(b1).ok_or_else(|| format!("exclude: body '{b1}' 없음"))? as i64;
        let i2 = m.body_id(b2).ok_or_else(|| format!("exclude: body '{b2}' 없음"))? as i64;
        m.exclude_signature.push((i1.min(i2) << 32) + i1.max(i2));
    }
    m.exclude_signature.sort();

    m.spec = spec;
    set_const(&mut m)?;
    Ok(m)
}

fn is_null_vec(v: &[f64]) -> bool {
    v[0].abs() < 1e-6 && v[1].abs() < 1e-6 && v[2].abs() < 1e-6
}
fn is_null_quat(q: &[f64]) -> bool {
    let p = (q[0] - 1.0).abs() < 1e-6 && q[1].abs() < 1e-6 && q[2].abs() < 1e-6 && q[3].abs() < 1e-6;
    let n = (q[0] + 1.0).abs() < 1e-6 && q[1].abs() < 1e-6 && q[2].abs() < 1e-6 && q[3].abs() < 1e-6;
    p || n
}
fn same_vec(a: &[f64], b: &[f64]) -> bool {
    (a[0] - b[0]).abs() < 1e-6 && (a[1] - b[1]).abs() < 1e-6 && (a[2] - b[2]).abs() < 1e-6
}
fn same_quat(a: &[f64], b: &[f64]) -> bool {
    let p = (0..4).all(|k| (a[k] - b[k]).abs() < 1e-6);
    let n = (0..4).all(|k| (a[k] + b[k]).abs() < 1e-6);
    p || n
}
fn frame_kind(pos: &[f64], quat: &[f64], ipos: &[f64], iquat: &[f64]) -> u8 {
    if is_null_vec(pos) && is_null_quat(quat) {
        SAMEFRAME_BODY
    } else if is_null_quat(quat) {
        SAMEFRAME_BODYROT
    } else if same_vec(pos, ipos) && same_quat(quat, iquat) {
        SAMEFRAME_INERTIA
    } else if same_quat(quat, iquat) {
        SAMEFRAME_INERTIAROT
    } else {
        SAMEFRAME_NONE
    }
}

/// mj_setConst (컴파일 판)
fn set_const(m: &mut Model) -> Result<(), String> {
    let nbody = m.nbody;
    // sameframe
    m.body_sameframe[0] = SAMEFRAME_BODY;
    for i in 1..nbody {
        let ip = &m.body_ipos[3 * i..3 * i + 3];
        let iq = &m.body_iquat[4 * i..4 * i + 4];
        m.body_sameframe[i] = if is_null_vec(ip) && is_null_quat(iq) {
            SAMEFRAME_BODY
        } else if is_null_quat(iq) {
            SAMEFRAME_BODYROT
        } else {
            SAMEFRAME_NONE
        };
    }
    m.geom_sameframe = (0..m.ngeom)
        .map(|i| {
            let b = m.geom_bodyid[i] as usize;
            frame_kind(&m.geom_pos[3 * i..], &m.geom_quat[4 * i..], &m.body_ipos[3 * b..], &m.body_iquat[4 * b..])
        })
        .collect();
    m.site_sameframe = (0..m.nsite)
        .map(|i| {
            let b = m.site_bodyid[i] as usize;
            frame_kind(&m.site_pos[3 * i..], &m.site_quat[4 * i..], &m.body_ipos[3 * b..], &m.body_iquat[4 * b..])
        })
        .collect();
    for i in 1..nbody {
        if m.body_simple[i] > 0 && m.body_sameframe[i] != SAMEFRAME_BODY {
            return Err(format!("body {i}: simple 인데 sameframe 이 아님"));
        }
    }
    // setBound: 원시 도형의 aabb · rbound
    for i in 0..m.ngeom {
        let s = [m.geom_size[3 * i], m.geom_size[3 * i + 1], m.geom_size[3 * i + 2]];
        let (aamm, rb): ([f64; 6], f64) = match m.geom_type[i] {
            GEOM_MESH => continue,
            GEOM_PLANE => ([-MAXVAL, -MAXVAL, -MAXVAL, MAXVAL, MAXVAL, 0.0], 0.0),
            GEOM_SPHERE => ([-s[0], -s[0], -s[0], s[0], s[0], s[0]], s[0]),
            GEOM_CAPSULE => ([-s[0], -s[0], -(s[0] + s[1]), s[0], s[0], s[0] + s[1]], s[0] + s[1]),
            GEOM_CYLINDER => ([-s[0], -s[0], -s[1], s[0], s[0], s[1]], (s[0] * s[0] + s[1] * s[1]).sqrt()),
            GEOM_ELLIPSOID => ([-s[0], -s[1], -s[2], s[0], s[1], s[2]], mju_max(mju_max(s[0], s[1]), s[2])),
            GEOM_BOX => ([-s[0], -s[1], -s[2], s[0], s[1], s[2]], (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt()),
            _ => ([-s[0], -s[1], -s[2], s[0], s[1], s[2]], 0.0),
        };
        for k in 0..3 {
            m.geom_aabb[6 * i + k] = (aamm[k + 3] + aamm[k]) / 2.0;
            m.geom_aabb[6 * i + k + 3] = (aamm[k + 3] - aamm[k]) / 2.0;
        }
        m.geom_rbound[i] = rb;
    }
    for i in 0..nbody {
        let (mut ct, mut ca, mut mg) = (0, 0, 0.0);
        let a = m.body_geomadr[i];
        for g in 0..m.body_geomnum[i] as usize {
            let g = a as usize + g;
            ct |= m.geom_contype[g];
            ca |= m.geom_conaffinity[g];
            mg = mju_max(mg, m.geom_margin[g] + m.geom_gap[g]);
        }
        m.body_contype[i] = ct;
        m.body_conaffinity[i] = ca;
        m.body_margin[i] = mg;
    }
    // setFixed
    for i in 0..nbody {
        m.body_subtreemass[i] = m.body_mass[i];
    }
    for i in (1..nbody).rev() {
        let p = m.body_parentid[i] as usize;
        m.body_subtreemass[p] += m.body_subtreemass[i];
    }
    for i in 0..nbody {
        let w = m.body_weldid[i] as usize;
        m.body_treeid[i] = if m.body_dofnum[w] != 0 { m.dof_treeid[m.body_dofadr[w] as usize] } else { -1 };
    }
    m.tree_bodyadr = vec![0; m.ntree];
    m.tree_bodynum = vec![0; m.ntree];
    m.tree_dofadr = vec![0; m.ntree];
    m.tree_dofnum = vec![0; m.ntree];
    let mut cur = -1i32;
    for i in 1..nbody {
        let t = m.body_treeid[i];
        if t != -1 {
            if t > cur {
                cur += 1;
                m.tree_bodyadr[cur as usize] = i as i32;
            }
            m.tree_bodynum[cur as usize] += 1;
        }
    }
    cur = -1;
    for i in 0..m.nv {
        if m.dof_treeid[i] > cur {
            cur += 1;
            m.tree_dofadr[cur as usize] = i as i32;
        }
        m.tree_dofnum[cur as usize] += 1;
    }

    // qpos0 에서의 운동학
    let mut d = Data::new(m);
    d.qpos.copy_from_slice(&m.qpos0);
    crate::smooth::kinematics(m, &mut d);
    crate::smooth::com_pos(m, &mut d);
    crate::smooth::transmission(m, &mut d);
    m.actuator_length0 = d.actuator_length.clone();
    // dof_length
    let bsize = body_size(m, &d);
    m.dof_length = vec![1.0; m.nv];
    for i in 0..m.nv {
        let j = m.dof_jntid[i] as usize;
        let t = m.jnt_type[j];
        let off = i - m.jnt_dofadr[j] as usize;
        if t == JNT_BALL || t == JNT_HINGE || (t == JNT_FREE && off >= 3) {
            m.dof_length[i] = bsize[m.dof_bodyid[i] as usize];
        }
    }
    // setInertia0
    set_m0(m, &mut d);
    crate::smooth::crb(m, &mut d);
    crate::smooth::factor_m(m, &mut d);
    let nv = m.nv;
    let mut jac = vec![0.0; 6 * nv];
    let mut tmp = vec![0.0; 6 * nv];
    m.body_invweight0[0] = 0.0;
    m.body_invweight0[1] = 0.0;
    for i in 1..nbody {
        if m.body_dofnum[m.body_weldid[i] as usize] == 0 {
            m.body_invweight0[2 * i] = 0.0;
            m.body_invweight0[2 * i + 1] = 0.0;
        } else if m.body_simple[i] == 2 {
            m.body_invweight0[2 * i] = 1.0 / mju_max(MINVAL, m.body_mass[i]);
            m.body_invweight0[2 * i + 1] = 0.0;
        } else {
            let mut a = [0.0; 36];
            if nv > 0 {
                let p = v3(&d.xipos[3 * i..]);
                crate::smooth::jac(m, &d, Some(&mut jac[..3 * nv]), None, &p, i);
                {
                    let (jp, jr) = jac.split_at_mut(3 * nv);
                    crate::smooth::jac(m, &d, None, Some(jr), &p, i);
                    let _ = jp;
                }
                tmp.copy_from_slice(&jac);
                crate::smooth::solve_m(m, &d, &mut tmp, 6);
                for r in 0..6 {
                    for c in 0..6 {
                        a[6 * r + c] = dot(&jac[r * nv..], &tmp[c * nv..], nv);
                    }
                }
            }
            m.body_invweight0[2 * i] = (a[0] + a[7] + a[14]) / 3.0;
            m.body_invweight0[2 * i + 1] = (a[21] + a[28] + a[35]) / 3.0;
        }
    }
    m.dof_invweight0 = vec![0.0; nv];
    for j in 0..m.njnt {
        let id = m.jnt_dofadr[j] as usize;
        let bi = m.jnt_bodyid[j] as usize;
        if m.body_simple[bi] == 2 {
            m.dof_invweight0[id] = 1.0 / mju_max(MINVAL, m.body_mass[bi]);
            continue;
        }
        let dnum = match m.jnt_type[j] {
            JNT_FREE => 6,
            JNT_BALL => 3,
            _ => 1,
        };
        let mut a = [0.0; 36];
        jac[..dnum * nv].fill(0.0);
        for k in 0..dnum {
            jac[k * (nv + 1) + id] = 1.0;
        }
        tmp[..dnum * nv].copy_from_slice(&jac[..dnum * nv]);
        crate::smooth::solve_m(m, &d, &mut tmp, dnum);
        for r in 0..dnum {
            for c in 0..dnum {
                a[dnum * r + c] = dot(&jac[r * nv..], &tmp[c * nv..], nv);
            }
        }
        if dnum == 6 {
            let t = (a[0] + a[7] + a[14]) / 3.0;
            let r = (a[21] + a[28] + a[35]) / 3.0;
            for k in 0..3 {
                m.dof_invweight0[id + k] = t;
                m.dof_invweight0[id + 3 + k] = r;
            }
        } else if dnum == 3 {
            let t = (a[0] + a[4] + a[8]) / 3.0;
            for k in 0..3 {
                m.dof_invweight0[id + k] = t;
            }
        } else {
            m.dof_invweight0[id] = a[0];
        }
    }
    // actuator_acc0
    for i in 0..m.nu {
        let mut mom = vec![0.0; nv];
        let dof = m.jnt_dofadr[m.actuator_trnid[2 * i] as usize] as usize;
        mom[dof] = m.actuator_gear[6 * i];
        crate::smooth::solve_m(m, &d, &mut mom, 1);
        m.actuator_acc0[i] = norm(&mom, nv);
    }
    // setStat
    let mut xmin = [1e10; 3];
    let mut xmax = [-1e10; 3];
    let mut upd = |p: &[f64], r: f64| {
        for k in 0..3 {
            xmin[k] = if xmin[k] < p[k] - r { xmin[k] } else { p[k] - r };
            xmax[k] = if xmax[k] > p[k] + r { xmax[k] } else { p[k] + r };
        }
    };
    for i in 1..nbody {
        upd(&d.xpos[3 * i..], 0.0);
        upd(&d.xipos[3 * i..], 0.0);
    }
    for j in 0..m.njnt {
        upd(&d.xanchor[3 * j..], 0.0);
    }
    for s in 0..m.nsite {
        upd(&d.site_xpos[3 * s..], 0.0);
    }
    for g in 0..m.ngeom {
        let mut rb = 0.0;
        if m.geom_rbound[g] > 0.0 {
            rb = m.geom_rbound[g];
        } else if m.geom_type[g] == GEOM_PLANE {
            let (s0, s1) = (m.geom_size[3 * g], m.geom_size[3 * g + 1]);
            rb = if s0 != 0.0 || s1 != 0.0 { s0.max(s1) * 0.1 } else { 0.01 };
        }
        upd(&d.geom_xpos[3 * g..], rb);
    }
    m.stat.center = [(xmin[0] + xmax[0]) * 0.5, (xmin[1] + xmax[1]) * 0.5, (xmin[2] + xmax[2]) * 0.5];
    if xmax[0] > xmin[0] {
        m.stat.extent = mju_max(1e-5, mju_max(xmax[0] - xmin[0], mju_max(xmax[1] - xmin[1], xmax[2] - xmin[2])));
    }
    if nbody > 1 {
        m.stat.meansize = 0.0;
        for i in 1..nbody {
            m.stat.meansize += bsize[i] / (nbody - 1) as f64;
        }
        m.stat.meanmass = 0.0;
        for i in 1..nbody {
            m.stat.meanmass += m.body_mass[i];
        }
        m.stat.meanmass /= (nbody - 1) as f64;
    }
    m.stat.extent = mju_max(m.stat.extent, 2.0 * m.stat.meansize);
    if nv > 0 {
        m.stat.meaninertia = 0.0;
        for i in 0..nv {
            m.stat.meaninertia += d.M[(m.M_rowadr[i] + m.M_rownnz[i] - 1) as usize];
        }
        m.stat.meaninertia /= nv as f64;
    } else {
        m.stat.meaninertia = 1.0;
    }
    Ok(())
}

fn body_size(m: &Model, d: &Data) -> Vec<f64> {
    let mut body = vec![0.0; m.nbody];
    for j in 0..m.njnt {
        let mut id = m.jnt_bodyid[j] as usize;
        body[id] = mju_max(body[id], dist3(&d.xipos[3 * id..], &d.xanchor[3 * j..]));
        id = m.body_parentid[id] as usize;
        body[id] = mju_max(body[id], dist3(&d.xipos[3 * id..], &d.xanchor[3 * j..]));
    }
    body[0] = 0.0;
    for i in 1..m.nbody {
        let a = m.body_geomadr[i];
        for g in 0..m.body_geomnum[i] as usize {
            let g = a as usize + g;
            if m.geom_rbound[g] > 0.0 {
                body[i] = mju_max(body[i], m.geom_rbound[g] + dist3(&d.xipos[3 * i..], &d.geom_xpos[3 * g..]));
            }
        }
    }
    for i in 1..m.nbody {
        body[i] = mju_max(body[i], 1e-5);
    }
    body
}

/// mj_setM0
fn set_m0(m: &mut Model, d: &mut Data) {
    let mut crb = d.cinert.clone();
    for i in (1..m.nbody).rev() {
        let p = m.body_parentid[i] as usize;
        if p > 0 {
            for k in 0..10 {
                crb[10 * p + k] += crb[10 * i + k];
            }
        }
    }
    m.dof_M0 = vec![0.0; m.nv];
    for i in 0..m.nv {
        let b = m.dof_bodyid[i] as usize;
        let buf = mul_inert_vec(&crb[10 * b..], &d.cdof[6 * i..]);
        m.dof_M0[i] = m.dof_armature[i] + dot(&d.cdof[6 * i..], &buf, 6);
    }
}
