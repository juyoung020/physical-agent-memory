//! MJCF 읽기: include 풀기, default 클래스 상속, 요소를 [`Spec`] 으로 옮긴다.
//! 지원 요소: compiler · option(flag) · default · asset/mesh · worldbody/body/inertial/joint/freejoint/geom/site/camera
//! · actuator/position · contact/exclude. 나머지(visual, texture, material, light, keyframe 등)는 읽고 넘긴다.

use crate::mesh::{self, MeshData, MeshSpec, uu_mulquat, uu_normvec, uu_quat2mat};
use crate::spec::*;
use crate::xml::{self, Element};
use std::collections::HashMap;

/// 파일 읽기 함수: 모델 디렉터리 기준 상대 경로 → 바이트
pub type Reader<'a> = dyn Fn(&str) -> Result<Vec<u8>, String> + 'a;

type Attrs = Vec<(String, String)>;
type ClassMap = HashMap<String, HashMap<String, Attrs>>; // class → 요소 종류 → 속성

struct Ctx<'a> {
    read: &'a Reader<'a>,
    classes: ClassMap,
    parent_of: HashMap<String, String>,
    degree: bool,
    eulerseq: [u8; 3],
    meshdir: String,
    autolimits: bool,
    mesh_cache: HashMap<String, (Vec<f32>, Vec<i32>)>,
}

/// include 를 펼친 뒤 하나의 트리로
fn expand(el: &Element, read: &Reader, depth: usize) -> Result<Element, String> {
    if depth > 16 {
        return Err("include 가 너무 깊음".into());
    }
    let mut out = Element { name: el.name.clone(), attrs: el.attrs.clone(), children: Vec::new() };
    for c in &el.children {
        if c.name == "include" {
            let f = c.attr("file").ok_or("include 에 file 없음")?;
            let bytes = read(f)?;
            let src = String::from_utf8(bytes).map_err(|_| format!("{f}: UTF-8 아님"))?;
            let root = xml::parse(&src).map_err(|e| format!("{f}: {e}"))?;
            let root = expand(&root, read, depth + 1)?;
            out.children.extend(root.children);
        } else {
            out.children.push(expand(c, read, depth + 1)?);
        }
    }
    Ok(out)
}

/// MJCF 텍스트를 Spec 으로
pub fn parse_mjcf(src: &str, read: &Reader) -> Result<Spec, String> {
    let root = xml::parse(src)?;
    if root.name != "mujoco" {
        return Err("최상위 요소가 <mujoco> 가 아님".into());
    }
    let root = expand(&root, read, 0)?;
    let mut ctx = Ctx {
        read,
        classes: HashMap::new(),
        parent_of: HashMap::new(),
        degree: true,
        eulerseq: *b"xyz",
        meshdir: String::new(),
        autolimits: true,
        mesh_cache: HashMap::new(),
    };
    ctx.classes.insert("main".into(), HashMap::new());
    let mut spec = Spec { model: root.attr("model").unwrap_or("").to_string(), ..Default::default() };

    // 1차: compiler · default (body 보다 먼저 필요)
    for c in &root.children {
        match c.name.as_str() {
            "compiler" => {
                if let Some(a) = c.attr("angle") {
                    ctx.degree = a != "radian";
                }
                if let Some(s) = c.attr("eulerseq") {
                    let b = s.as_bytes();
                    if b.len() == 3 {
                        ctx.eulerseq = [b[0], b[1], b[2]];
                    }
                }
                if let Some(d) = c.attr("meshdir") {
                    ctx.meshdir = d.to_string();
                }
                if let Some(a) = c.attr("autolimits") {
                    ctx.autolimits = a == "true";
                }
                if let Some(a) = c.attr("boundmass") {
                    spec.boundmass = a.parse().unwrap_or(0.0);
                }
                if let Some(a) = c.attr("boundinertia") {
                    spec.boundinertia = a.parse().unwrap_or(0.0);
                }
            }
            "default" => read_default(&mut ctx, c, "main", None)?,
            _ => {}
        }
    }
    // 2차: option · asset
    for c in &root.children {
        match c.name.as_str() {
            "option" => read_option(&mut spec.opt, c)?,
            "size" => {}
            "asset" => {
                for a in &c.children {
                    if a.name == "mesh" {
                        let ms = read_mesh(&mut ctx, a)?;
                        spec.meshes.push(ms);
                    }
                }
            }
            _ => {}
        }
    }
    // 3차: worldbody · actuator · contact
    let mut world = BodySpec { name: "world".into(), quat: [1.0, 0.0, 0.0, 0.0], ..Default::default() };
    for c in &root.children {
        match c.name.as_str() {
            "worldbody" => {
                for e in &c.children {
                    read_body_child(&mut ctx, &spec, e, &mut world, None)?;
                }
            }
            "actuator" => {
                for a in &c.children {
                    spec.actuators.push(read_actuator(&ctx, a)?);
                }
            }
            "contact" => {
                for a in &c.children {
                    if a.name == "exclude" {
                        let b1 = a.attr("body1").ok_or("exclude 에 body1 없음")?.to_string();
                        let b2 = a.attr("body2").ok_or("exclude 에 body2 없음")?.to_string();
                        spec.excludes.push((b1, b2));
                    }
                }
            }
            _ => {}
        }
    }
    spec.world = world;
    Ok(spec)
}

fn read_body_child(ctx: &mut Ctx, spec: &Spec, e: &Element, world: &mut BodySpec, childclass: Option<&str>) -> Result<(), String> {
    match e.name.as_str() {
        "body" => world.children.push(read_body(ctx, spec, e, childclass)?),
        "geom" => world.geoms.push(read_geom(ctx, spec, e, childclass)?),
        "site" => world.sites.push(read_site(ctx, e, childclass)?),
        "camera" => world.cameras.push(read_camera(ctx, e, childclass)?),
        "frame" => return Err("<frame> 는 지원하지 않음".into()),
        _ => {}
    }
    Ok(())
}

// ------------------------------------------------------------------ default

fn read_default(ctx: &mut Ctx, el: &Element, name: &str, parent: Option<&str>) -> Result<(), String> {
    let mut map: HashMap<String, Attrs> = match parent {
        Some(p) => ctx.classes.get(p).cloned().unwrap_or_default(),
        None => ctx.classes.get(name).cloned().unwrap_or_default(),
    };
    if let Some(p) = parent {
        ctx.parent_of.insert(name.to_string(), p.to_string());
    }
    for c in &el.children {
        if c.name == "default" {
            continue;
        }
        let kind = match c.name.as_str() {
            "position" | "general" | "motor" | "velocity" => "actuator".to_string(),
            k => k.to_string(),
        };
        let entry = map.entry(kind).or_default();
        for (k, v) in &c.attrs {
            if let Some(x) = entry.iter_mut().find(|(a, _)| a == k) {
                x.1 = v.clone();
            } else {
                entry.push((k.clone(), v.clone()));
            }
        }
        if c.name == "position" {
            entry.retain(|(a, _)| a != "__type");
            entry.push(("__type".into(), "position".into()));
        }
    }
    ctx.classes.insert(name.to_string(), map);
    for c in &el.children {
        if c.name == "default" {
            let cname = c.attr("class").ok_or("default 에 class 없음")?.to_string();
            read_default(ctx, c, &cname, Some(name))?;
        }
    }
    Ok(())
}

/// 속성 조회: 요소 자신 → 클래스 기본값
struct Look<'a> {
    el: &'a Element,
    def: Option<&'a Attrs>,
}
impl<'a> Look<'a> {
    fn new(ctx: &'a Ctx, el: &'a Element, kind: &str, childclass: Option<&'a str>) -> Result<Self, String> {
        let class = el.attr("class").or(childclass).unwrap_or("main");
        let cm = ctx.classes.get(class).ok_or_else(|| format!("default 클래스 '{class}' 없음"))?;
        Ok(Look { el, def: cm.get(kind) })
    }
    fn get(&self, k: &str) -> Option<&'a str> {
        self.el.attr(k).or_else(|| self.def.and_then(|d| d.iter().find(|(a, _)| a == k).map(|(_, v)| v.as_str())))
    }
    fn own(&self, k: &str) -> Option<&'a str> {
        self.el.attr(k)
    }
    fn f(&self, k: &str, d: f64) -> Result<f64, String> {
        match self.get(k) {
            Some(s) => s.trim().parse().map_err(|_| format!("{k}='{s}' 숫자가 아님")),
            None => Ok(d),
        }
    }
    fn v(&self, k: &str, out: &mut [f64]) -> Result<bool, String> {
        match self.get(k) {
            Some(s) => {
                let vals = nums(s)?;
                for (i, x) in vals.iter().enumerate().take(out.len()) {
                    out[i] = *x;
                }
                Ok(true)
            }
            None => Ok(false),
        }
    }
    fn i(&self, k: &str, d: i32) -> Result<i32, String> {
        match self.get(k) {
            Some(s) => s.trim().parse().map_err(|_| format!("{k}='{s}' 정수가 아님")),
            None => Ok(d),
        }
    }
    fn tri(&self, k: &str) -> i32 {
        match self.get(k) {
            Some("true") => 1,
            Some("false") => 0,
            _ => 2,
        }
    }
}

fn nums(s: &str) -> Result<Vec<f64>, String> {
    s.split_whitespace().map(|t| t.parse::<f64>().map_err(|_| format!("'{t}' 숫자가 아님"))).collect()
}

// ------------------------------------------------------------------ 방향

/// ResolveOrientation + quat 정규화. 지정이 없으면 None.
fn orientation(ctx: &Ctx, l: &Look) -> Result<Option<[f64; 4]>, String> {
    let mut q = [1.0, 0.0, 0.0, 0.0];
    let mut set = false;
    let mut t = [0.0; 6];
    if l.v("quat", &mut q)? {
        set = true;
    }
    if l.v("axisangle", &mut t[..4])? {
        let mut aa = [t[0], t[1], t[2], t[3]];
        if ctx.degree {
            aa[3] = aa[3] / 180.0 * crate::math::PI;
        }
        if uu_normvec(&mut aa[..3]) < 1e-14 {
            return Err("axisangle 가 너무 작음".into());
        }
        let h = aa[3] / 2.0;
        q = [h.cos(), h.sin() * aa[0], h.sin() * aa[1], h.sin() * aa[2]];
        set = true;
    }
    if l.v("xyaxes", &mut t)? {
        let mut x = [t[0], t[1], t[2]];
        let mut y = [t[3], t[4], t[5]];
        if uu_normvec(&mut x) < 1e-14 {
            return Err("xyaxes x 가 너무 작음".into());
        }
        let d = x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
        y[0] -= x[0] * d;
        y[1] -= x[1] * d;
        y[2] -= x[2] * d;
        uu_normvec(&mut y);
        let mut z = crate::math::cross(&x, &y);
        uu_normvec(&mut z);
        q = frame2quat(&x, &y, &z);
        set = true;
    }
    if l.v("zaxis", &mut t[..3])? {
        let mut z = [t[0], t[1], t[2]];
        uu_normvec(&mut z);
        q = z2quat(&z);
        set = true;
    }
    if l.v("euler", &mut t[..3])? {
        let mut e = [t[0], t[1], t[2]];
        if ctx.degree {
            for x in &mut e {
                *x = *x / 180.0 * crate::math::PI;
            }
        }
        q = [1.0, 0.0, 0.0, 0.0];
        for i in 0..3 {
            let mut r = [(e[i] / 2.0).cos(), 0.0, 0.0, 0.0];
            let sa = (e[i] / 2.0).sin();
            let c = ctx.eulerseq[i];
            match c.to_ascii_lowercase() {
                b'x' => r[1] = sa,
                b'y' => r[2] = sa,
                _ => r[3] = sa,
            }
            q = if c.is_ascii_lowercase() { uu_mulquat(&q, &r) } else { uu_mulquat(&r, &q) };
        }
        uu_normvec(&mut q);
        set = true;
    }
    Ok(if set { Some(q) } else { None })
}

/// mjuu_frame2quat
fn frame2quat(x: &[f64; 3], y: &[f64; 3], z: &[f64; 3]) -> [f64; 4] {
    let mat = [x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]];
    let mut q = [0.0; 4];
    if mat[0] + mat[4] + mat[8] > 0.0 {
        q[0] = 0.5 * (1.0 + mat[0] + mat[4] + mat[8]).sqrt();
        q[1] = 0.25 * (mat[7] - mat[5]) / q[0];
        q[2] = 0.25 * (mat[2] - mat[6]) / q[0];
        q[3] = 0.25 * (mat[3] - mat[1]) / q[0];
    } else if mat[0] > mat[4] && mat[0] > mat[8] {
        q[1] = 0.5 * (1.0 + mat[0] - mat[4] - mat[8]).sqrt();
        q[0] = 0.25 * (mat[7] - mat[5]) / q[1];
        q[2] = 0.25 * (mat[1] + mat[3]) / q[1];
        q[3] = 0.25 * (mat[2] + mat[6]) / q[1];
    } else if mat[4] > mat[8] {
        q[2] = 0.5 * (1.0 - mat[0] + mat[4] - mat[8]).sqrt();
        q[0] = 0.25 * (mat[2] - mat[6]) / q[2];
        q[1] = 0.25 * (mat[1] + mat[3]) / q[2];
        q[3] = 0.25 * (mat[5] + mat[7]) / q[2];
    } else {
        q[3] = 0.5 * (1.0 - mat[0] - mat[4] + mat[8]).sqrt();
        q[0] = 0.25 * (mat[3] - mat[1]) / q[3];
        q[1] = 0.25 * (mat[2] + mat[6]) / q[3];
        q[2] = 0.25 * (mat[5] + mat[7]) / q[3];
    }
    uu_normvec(&mut q);
    q
}

/// mjuu_z2quat
pub fn z2quat(vec: &[f64; 3]) -> [f64; 4] {
    let z = [0.0, 0.0, 1.0];
    let mut axis = crate::math::cross(&z, vec);
    let s = uu_normvec(&mut axis);
    if s < 1e-14 {
        return if vec[2] < 0.0 { [0.0, 1.0, 0.0, 0.0] } else { [1.0, 0.0, 0.0, 0.0] };
    }
    let a = s.atan2(vec[2]);
    [(a / 2.0).cos(), axis[0] * (a / 2.0).sin(), axis[1] * (a / 2.0).sin(), axis[2] * (a / 2.0).sin()]
}

// ------------------------------------------------------------------ 요소들

fn read_option(o: &mut OptSpec, el: &Element) -> Result<(), String> {
    let l = Look { el, def: None };
    o.timestep = l.f("timestep", o.timestep)?;
    o.impratio = l.f("impratio", o.impratio)?;
    o.tolerance = l.f("tolerance", o.tolerance)?;
    o.ls_tolerance = l.f("ls_tolerance", o.ls_tolerance)?;
    o.noslip_tolerance = l.f("noslip_tolerance", o.noslip_tolerance)?;
    o.ccd_tolerance = l.f("ccd_tolerance", o.ccd_tolerance)?;
    l.v("gravity", &mut o.gravity)?;
    o.iterations = l.i("iterations", o.iterations)?;
    o.ls_iterations = l.i("ls_iterations", o.ls_iterations)?;
    o.noslip_iterations = l.i("noslip_iterations", o.noslip_iterations)?;
    o.ccd_iterations = l.i("ccd_iterations", o.ccd_iterations)?;
    if let Some(s) = l.own("integrator") {
        o.integrator = match s {
            "Euler" => 0,
            "RK4" => return Err("RK4 는 지원하지 않음".into()),
            "implicit" => return Err("implicit 는 지원하지 않음(implicitfast 사용)".into()),
            "implicitfast" => 3,
            _ => return Err(format!("integrator '{s}' 지원 안 함")),
        };
    }
    if let Some(s) = l.own("cone") {
        o.cone = if s == "elliptic" { 1 } else { 0 };
    }
    if let Some(s) = l.own("solver") {
        o.solver = match s {
            "Newton" => 2,
            "CG" => 1,
            "PGS" => 0,
            _ => return Err(format!("solver '{s}'")),
        };
        if o.solver != 2 {
            return Err("Newton 외 solver 는 지원하지 않음".into());
        }
    }
    if let Some(s) = l.own("jacobian") {
        o.jacobian = match s {
            "dense" => 0,
            "sparse" => 1,
            _ => 2,
        };
    }
    for f in &el.children {
        if f.name != "flag" {
            continue;
        }
        const DIS: [(&str, i32); 20] = [
            ("constraint", 1 << 0),
            ("equality", 1 << 1),
            ("frictionloss", 1 << 2),
            ("limit", 1 << 3),
            ("contact", 1 << 4),
            ("spring", 1 << 5),
            ("damper", 1 << 6),
            ("gravity", 1 << 7),
            ("clampctrl", 1 << 8),
            ("warmstart", 1 << 9),
            ("filterparent", 1 << 10),
            ("actuation", 1 << 11),
            ("refsafe", 1 << 12),
            ("sensor", 1 << 13),
            ("midphase", 1 << 14),
            ("eulerdamp", 1 << 15),
            ("autoreset", 1 << 16),
            ("nativeccd", 1 << 17),
            ("island", 1 << 18),
            ("multiccd", 1 << 19),
        ];
        for (k, v) in &f.attrs {
            if let Some((_, bit)) = DIS.iter().find(|(n, _)| n == k) {
                if v == "disable" {
                    o.disableflags |= bit;
                } else {
                    o.disableflags &= !bit;
                }
            } else if k == "override" && v == "enable" {
                o.enableflags |= 1;
            }
        }
    }
    Ok(())
}

fn read_mesh(ctx: &mut Ctx, el: &Element) -> Result<MeshAsset, String> {
    let l = Look::new(ctx, el, "mesh", None)?;
    let file = el.attr("file").ok_or("mesh 에 file 없음 (vertex 메시는 런타임 API 로)")?;
    let name = match el.attr("name") {
        Some(n) => n.to_string(),
        None => {
            let base = file.rsplit('/').next().unwrap_or(file);
            base.rsplit_once('.').map(|(a, _)| a).unwrap_or(base).to_string()
        }
    };
    let mut scale = [1.0; 3];
    l.v("scale", &mut scale)?;
    let maxhullvert = l.i("maxhullvert", -1)?;
    let path = if ctx.meshdir.is_empty() { file.to_string() } else { format!("{}/{}", ctx.meshdir.trim_end_matches('/'), file) };
    let (vert, face) = match ctx.mesh_cache.get(&path) {
        Some(v) => v.clone(),
        None => {
            let bytes = (ctx.read)(&path)?;
            let lower = path.to_ascii_lowercase();
            if !lower.ends_with(".stl") {
                return Err(format!("{path}: STL 만 지원"));
            }
            let v = mesh::load_stl(&bytes).map_err(|e| format!("{path}: {e}"))?;
            ctx.mesh_cache.insert(path.clone(), v.clone());
            v
        }
    };
    Ok(MeshAsset { name, raw: Some(MeshSpec { name: String::new(), vert, face, scale, maxhullvert, needhull: false }), data: None })
}

fn read_inertial(ctx: &Ctx, el: &Element) -> Result<InertialSpec, String> {
    let l = Look { el, def: None };
    let mut s = InertialSpec { mass: l.f("mass", 0.0)?, ..Default::default() };
    l.v("pos", &mut s.pos)?;
    s.quat = orientation(ctx, &l)?.unwrap_or([1.0, 0.0, 0.0, 0.0]);
    let mut d = [0.0; 3];
    if l.v("diaginertia", &mut d)? {
        s.diag = Some(d);
    }
    let mut f = [0.0; 6];
    if l.v("fullinertia", &mut f)? {
        s.full = Some(f);
    }
    Ok(s)
}

fn read_body(ctx: &mut Ctx, spec: &Spec, el: &Element, childclass: Option<&str>) -> Result<BodySpec, String> {
    let l = Look { el, def: None };
    let mut b = BodySpec { name: el.attr("name").unwrap_or("").to_string(), quat: [1.0, 0.0, 0.0, 0.0], ..Default::default() };
    l.v("pos", &mut b.pos)?;
    if let Some(q) = orientation(ctx, &l)? {
        b.quat = q;
    }
    if el.attr("mocap") == Some("true") {
        return Err("mocap body 는 지원하지 않음".into());
    }
    let cc_owned = el.attr("childclass").map(|s| s.to_string());
    let cc = cc_owned.as_deref().or(childclass);
    for c in &el.children {
        match c.name.as_str() {
            "inertial" => b.inertial = Some(read_inertial(ctx, c)?),
            "joint" => b.joints.push(read_joint(ctx, c, cc, false)?),
            "freejoint" => b.joints.push(read_joint(ctx, c, cc, true)?),
            "geom" => b.geoms.push(read_geom(ctx, spec, c, cc)?),
            "site" => b.sites.push(read_site(ctx, c, cc)?),
            "camera" => b.cameras.push(read_camera(ctx, c, cc)?),
            "body" => b.children.push(read_body(ctx, spec, c, cc)?),
            "frame" => return Err("<frame> 는 지원하지 않음".into()),
            _ => {}
        }
    }
    Ok(b)
}

fn read_joint(ctx: &Ctx, el: &Element, cc: Option<&str>, free: bool) -> Result<JointSpec, String> {
    let l = Look::new(ctx, el, "joint", cc)?;
    let mut j = JointSpec { name: el.attr("name").unwrap_or("").to_string(), ..Default::default() };
    j.jtype = if free {
        JNT_FREE
    } else {
        match l.get("type").unwrap_or("hinge") {
            "free" => JNT_FREE,
            "ball" => JNT_BALL,
            "slide" => JNT_SLIDE,
            "hinge" => JNT_HINGE,
            t => return Err(format!("joint type '{t}'")),
        }
    };
    if !free {
        l.v("pos", &mut j.pos)?;
        l.v("axis", &mut j.axis)?;
        l.v("range", &mut j.range)?;
        let lim = l.tri("limited");
        let hasrange = !(j.range[0] == 0.0 && j.range[1] == 0.0);
        if lim == 2 && !ctx.autolimits && hasrange {
            return Err("joint 에 range 가 있고 limited 가 없음 (autolimits=false)".into());
        }
        j.limited = j.jtype != JNT_FREE && (lim == 1 || (lim == 2 && j.range[0] < j.range[1]));
        j.damping = l.f("damping", 0.0)?;
        j.frictionloss = l.f("frictionloss", 0.0)?;
        j.armature = l.f("armature", 0.0)?;
        j.stiffness = l.f("stiffness", 0.0)?;
        j.springref = l.f("springref", 0.0)?;
        j.jref = l.f("ref", 0.0)?;
        j.margin = l.f("margin", 0.0)?;
        l.v("solreflimit", &mut j.solref_limit)?;
        l.v("solimplimit", &mut j.solimp_limit)?;
        l.v("solreffriction", &mut j.solref_friction)?;
        l.v("solimpfriction", &mut j.solimp_friction)?;
        if j.limited && ctx.degree && (j.jtype == JNT_HINGE || j.jtype == JNT_BALL) {
            if j.range[0] != 0.0 {
                j.range[0] *= crate::math::PI / 180.0;
            }
            if j.range[1] != 0.0 {
                j.range[1] *= crate::math::PI / 180.0;
            }
        }
        if ctx.degree && j.jtype == JNT_HINGE {
            j.jref *= crate::math::PI / 180.0;
            j.springref *= crate::math::PI / 180.0;
        }
    } else {
        // freejoint 는 클래스 기본값 중 damping · armature 만 받는다
        let l2 = Look { el, def: None };
        j.damping = l2.f("damping", 0.0)?;
        j.armature = l2.f("armature", 0.0)?;
    }
    if j.jtype == JNT_FREE || j.jtype == JNT_BALL {
        j.axis = [0.0, 0.0, 1.0];
    }
    if uu_normvec(&mut j.axis) < 1e-14 {
        return Err("joint axis 가 너무 작음".into());
    }
    if j.jtype == JNT_FREE {
        j.pos = [0.0; 3];
        j.limited = false;
    }
    Ok(j)
}

fn read_geom(ctx: &Ctx, spec: &Spec, el: &Element, cc: Option<&str>) -> Result<GeomSpec, String> {
    let l = Look::new(ctx, el, "geom", cc)?;
    let mut g = GeomSpec { name: el.attr("name").unwrap_or("").to_string(), ..Default::default() };
    g.gtype = match l.get("type").unwrap_or("sphere") {
        "plane" => GEOM_PLANE,
        "sphere" => GEOM_SPHERE,
        "capsule" => GEOM_CAPSULE,
        "ellipsoid" => GEOM_ELLIPSOID,
        "cylinder" => GEOM_CYLINDER,
        "box" => GEOM_BOX,
        "mesh" => GEOM_MESH,
        t => return Err(format!("geom type '{t}' 지원 안 함")),
    };
    l.v("size", &mut g.size)?;
    l.v("pos", &mut g.pos)?;
    if let Some(q) = orientation(ctx, &l)? {
        g.quat = q;
    }
    let mut ft = [0.0; 6];
    if l.v("fromto", &mut ft)? {
        // capsule/cylinder/box/ellipsoid 의 fromto
        let mut vec = [ft[0] - ft[3], ft[1] - ft[4], ft[2] - ft[5]];
        g.size[1] = uu_normvec(&mut vec) / 2.0;
        if g.gtype == GEOM_ELLIPSOID || g.gtype == GEOM_BOX {
            g.size[2] = g.size[1];
            g.size[1] = g.size[0];
        }
        g.pos = [(ft[0] + ft[3]) / 2.0, (ft[1] + ft[4]) / 2.0, (ft[2] + ft[5]) / 2.0];
        g.quat = z2quat(&vec);
    }
    uu_normvec(&mut g.quat);
    if let Some(m) = l.get("mesh") {
        if g.gtype != GEOM_MESH {
            return Err("mesh 로 다른 도형 맞추기(fitting)는 지원하지 않음".into());
        }
        g.mesh = Some(spec.meshes.iter().position(|x| x.name == m).ok_or_else(|| format!("mesh '{m}' 없음"))?);
    }
    g.contype = l.i("contype", 1)?;
    g.conaffinity = l.i("conaffinity", 1)?;
    g.condim = l.i("condim", 3)?;
    g.group = l.i("group", 0)?;
    g.priority = l.i("priority", 0)?;
    let mut fr = [1.0, 0.005, 0.0001];
    l.v("friction", &mut fr)?;
    g.friction = fr;
    g.solmix = l.f("solmix", 1.0)?;
    l.v("solref", &mut g.solref)?;
    l.v("solimp", &mut g.solimp)?;
    g.margin = l.f("margin", 0.0)?;
    g.gap = l.f("gap", 0.0)?;
    g.mass = match l.get("mass") {
        Some(s) => Some(s.trim().parse().map_err(|_| "geom mass 가 숫자가 아님")?),
        None => None,
    };
    g.density = l.f("density", 1000.0)?;
    let mut rgba = [0.5, 0.5, 0.5, 1.0];
    l.v("rgba", &mut rgba)?;
    g.rgba = rgba.map(|x| x as f32);
    if l.get("shellinertia") == Some("true") {
        return Err("shellinertia 는 지원하지 않음".into());
    }
    if g.condim != 1 && g.condim != 3 && g.condim != 4 && g.condim != 6 {
        return Err("condim 은 1, 3, 4, 6".into());
    }
    Ok(g)
}

fn read_site(ctx: &Ctx, el: &Element, cc: Option<&str>) -> Result<SiteSpec, String> {
    let l = Look::new(ctx, el, "site", cc)?;
    let mut s = SiteSpec { name: el.attr("name").unwrap_or("").to_string(), size: [0.005, 0.005, 0.005], ..Default::default() };
    l.v("pos", &mut s.pos)?;
    l.v("size", &mut s.size)?;
    if let Some(q) = orientation(ctx, &l)? {
        s.quat = q;
    }
    uu_normvec(&mut s.quat);
    Ok(s)
}

fn read_camera(ctx: &Ctx, el: &Element, cc: Option<&str>) -> Result<CameraSpec, String> {
    let l = Look::new(ctx, el, "camera", cc)?;
    let mut c = CameraSpec { name: el.attr("name").unwrap_or("").to_string(), fovy: l.f("fovy", 45.0)?, ..Default::default() };
    l.v("pos", &mut c.pos)?;
    if let Some(q) = orientation(ctx, &l)? {
        c.quat = q;
    }
    uu_normvec(&mut c.quat);
    Ok(c)
}

fn read_actuator(ctx: &Ctx, el: &Element) -> Result<ActuatorSpec, String> {
    let l = Look::new(ctx, el, "actuator", None)?;
    if el.name != "position" && el.name != "motor" {
        return Err(format!("actuator <{}> 지원 안 함 (position, motor)", el.name));
    }
    let mut a = ActuatorSpec { name: el.attr("name").unwrap_or("").to_string(), ..Default::default() };
    a.joint = l.get("joint").ok_or("actuator 에 joint 없음 (joint 전달만 지원)")?.to_string();
    l.v("gear", &mut a.gear[..1])?;
    l.v("ctrlrange", &mut a.ctrlrange)?;
    l.v("forcerange", &mut a.forcerange)?;
    let cl = l.tri("ctrllimited");
    let fl = l.tri("forcelimited");
    a.ctrllimited = cl == 1 || (cl == 2 && a.ctrlrange[0] < a.ctrlrange[1]);
    a.forcelimited = fl == 1 || (fl == 2 && a.forcerange[0] < a.forcerange[1]);
    if el.name == "position" {
        let kp = l.f("kp", 1.0)?;
        let kv = l.f("kv", 0.0)?;
        a.gainprm[0] = kp;
        a.biastype = 1;
        a.biasprm[1] = -kp;
        a.biasprm[2] = -kv;
    } else {
        a.gainprm[0] = 1.0;
        a.biastype = 0;
    }
    Ok(a)
}

/// 메시 자산을 처리한다 (필요하면 볼록 껍질 포함). compile 이 부른다.
pub fn process_meshes(spec: &mut Spec, need: &[bool]) -> Result<(), String> {
    for (i, m) in spec.meshes.iter_mut().enumerate() {
        let needhull = need.get(i).copied().unwrap_or(false);
        let redo = match &m.data {
            None => true,
            Some(d) => needhull && d.graph.is_empty() && m.raw.is_some(),
        };
        if redo {
            let raw = m.raw.as_ref().ok_or("처리 전 메시 데이터가 없음")?;
            let ms = MeshSpec { name: m.name.clone(), vert: raw.vert.clone(), face: raw.face.clone(), scale: raw.scale, maxhullvert: raw.maxhullvert, needhull };
            let mut d: MeshData = mesh::process(ms)?;
            d.name = m.name.clone();
            m.data = Some(d);
        }
    }
    Ok(())
}

#[allow(dead_code)]
fn _unused() {
    let _ = uu_quat2mat(&[1.0, 0.0, 0.0, 0.0]);
}
