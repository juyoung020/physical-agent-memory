//! 세계 표: geom 마다 무엇인지 · 물체 생김새 · 집게 모델. 한 번 만들고 모든 세계가 같이 쓴다.
use super::*;

/// geom 하나가 무엇인가
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Part {
    Desk,
    Obj(usize),
    /// 팔(몸체 번호)
    Arm(usize),
    World,
}

pub(crate) fn name_of(w: *const c_void, kind: c_int, id: usize) -> String {
    let mut b = [0 as c_char; 128];
    if unsafe { pp_world_name(w, kind, id as c_int, b.as_mut_ptr(), 128) } < 0 {
        return String::new();
    }
    unsafe { CStr::from_ptr(b.as_ptr()) }.to_string_lossy().into_owned()
}

pub(super) struct Info {
    pub(super) jq: [usize; 6],
    pub(super) jv: [usize; 6],
    pub(super) ju: [usize; 6],
    pub(super) nu: usize,
    pub(super) parts: Vec<Part>,
    /// geom 마다 보고용 이름: 팔 = 몸체(이름 있는 geom 은 몸체/geom), 물체 = o<i>:<이름>
    pub(super) pname: Vec<String>,
    /// 거리 재는 팔 geom(받침 몸체 빼고)과 제 틀 경계 상자
    pub(super) arm_geoms: Vec<(usize, [f64; 6])>,
    pub(super) obj_body: Vec<usize>,
    /// 자유 물체의 qpos · qvel 시작 칸(재우기 · 흔들기). 붙은 물체 · 미닫이는 None: 재우지도 흔들지도 않는다
    pub(super) obj_adr: Vec<Option<(usize, usize)>>,
    pub(super) pads: [usize; 2],
    /// 물체 몸체의 처음(놓인) 위치 = 장면 상자 가운데, 회전 없음
    pub(super) placed: Vec<V3>,
    pub(super) frange: [f64; 6],
    /// 서보 위치 이득(N·m/rad, class 값): 쥐고 있을 때 힘(HOLD_FRAC) → 각 차이
    pub(super) kp: f64,
    pub(super) range: [(f64, f64); 6],
    pub(super) names: Vec<String>,
    /// 놓인 자리의 바닥 가운데 · 주축 · 길이 · 폭 · 윗면 · 밑면
    pub(super) shape: Vec<act::Obj>,
    pub(super) mass: Vec<f64>,
    /// 물체마다 생김새: 메쉬(진짜 모양)와 물리 충돌 모양(볼록 조각), 물체 틀 = 놓인 자리 세계
    pub(super) geo: Vec<ObjGeo>,
    /// 집게 턱 크기 · 벌림 표 · 닫는 축(세션을 열 때 잰다)
    pub(super) jaw: JawModel,
    /// 물(장면 `liquid` 줄): 알갱이 모델과 가라앉힌 처음 상태
    pub(super) liq: Option<liquid::Liquid>,
    pub(super) liq0: Vec<f64>,
}

/// 장면 물체 하나의 생김새
pub(super) struct ObjGeo {
    pub(super) mesh: Geo,
    pub(super) phys: Geo,
    pub(super) ms: Shape,
    pub(super) ps: Shape,
}

/// 집게: 턱 크기(geom::Jaw), 집게 각(rad) → 두 패드 틈(m) 표, 집게 기준점 틀의 닫는 축(고정 턱 → 움직이는 턱), 패드 마찰 · 비틀림 마찰(m), 집게 힘 한계(N·m)
#[derive(Clone, Copy)]
pub(crate) struct JawModel {
    pub(super) jaw: Jaw,
    pub(super) table: [(f64, f64); 64],
    pub(super) n: usize,
    pub(super) c_tcp: V3,
    pub(super) mu: f64,
    pub(super) mu_t: f64,
    pub(super) tau: f64,
}

impl Default for JawModel {
    fn default() -> Self {
        JawModel { jaw: Jaw { thick_f: 0.019, thick_m: 0.018, half_w: 0.0085, below: 0.006, len: 0.034, max_open: 0.0935, mov: [[0.0, 0.0]; 16], low: [[0.0; geom::LOW_N]; 64] }, table: [(0.0, 0.0); 64], n: 0, c_tcp: [0.0, 0.0, 1.0], mu: 1.5, mu_t: 0.02, tau: 2.94 }
    }
}

impl JawModel {
    pub(super) fn gap(&self, g: f64) -> f64 {
        let t = &self.table[..self.n];
        let k = t.partition_point(|x| x.0 <= g).clamp(1, self.n - 1);
        let (a, b) = (t[k - 1], t[k]);
        a.1 + (b.1 - a.1) * ((g - a.0) / (b.0 - a.0)).clamp(0.0, 1.0)
    }
    /// 틈이 w 이상인 가장 작은 집게 각
    pub(super) fn open_for(&self, w: f64) -> Option<f64> {
        self.table[..self.n].iter().find(|x| x.1 >= w).map(|x| x.0)
    }
    /// 틈이 w 가 되는 집게 각(닫힌 끝까지 못 가면 가장 닫힌 각)
    pub(super) fn angle_for(&self, w: f64) -> f64 {
        let t = &self.table[..self.n];
        match t.iter().position(|x| x.1 >= w) {
            Some(0) | None => if t[0].1 >= w { t[0].0 } else { t[self.n - 1].0 },
            Some(k) => t[k - 1].0 + (t[k].0 - t[k - 1].0) * (w - t[k - 1].1) / (t[k].1 - t[k - 1].1).max(1e-9),
        }
    }
    /// 집게 각 g 에서 패드 끝 힘(N): 힘 한계 ÷ (틈 / 각)
    pub(super) fn force(&self, g: f64) -> f64 {
        let d = (self.gap(g + 0.02) - self.gap(g - 0.02)) / 0.04;
        self.tau / d.max(0.01)
    }
}

impl Info {
    pub(super) fn new(w: &phys::World, robot: &Robot, robot_xml: &Path, scene: &sim::Scene, model: &phys::Model) -> Result<Info, String> {
        let p = w.ptr();
        let phys::ArmIdx { q: jq, v: jv, u: ju } = phys::ArmIdx::of(w)?;
        let obj_body: Vec<usize> = (0..scene.objs.len()).map(|i| w.id(phys::Kind::Body, &format!("o{i}")).ok_or("물체 몸체")).collect::<Result<_, _>>()?;
        let obj_adr = scene.objs.iter().enumerate()
            .map(|(i, o)| match o.joint {
                sim::Joint::Free => w.id(phys::Kind::Joint, &format!("o{i}")).map(|j| Some((w.qposadr(j), w.dofadr(j)))).ok_or("물체 freejoint"),
                _ => Ok(None),
            })
            .collect::<Result<_, _>>()?;
        let desk = w.id(phys::Kind::Geom, "desk").ok_or("책상 geom")?;
        let pads = [w.id(phys::Kind::Geom, "fixed_jaw_pad").ok_or("fixed_jaw_pad")?, w.id(phys::Kind::Geom, "moving_jaw_pad").ok_or("moving_jaw_pad")?];
        let base = w.id(phys::Kind::Body, "base");
        let (mut parts, mut pname, mut arm_geoms) = (vec![], vec![], vec![]);
        for g in 0.. {
            let (mut b, mut bb) = (0 as c_int, [0.0; 6]);
            if unsafe { pp_world_geom(p, g, std::ptr::null_mut(), std::ptr::null_mut(), bb.as_mut_ptr(), &mut b) } < 0 {
                break;
            }
            let (b, g) = (b as usize, g as usize);
            let part = if g == desk {
                Part::Desk
            } else if let Some(i) = obj_body.iter().position(|&x| x == b) {
                Part::Obj(i)
            } else if b == 0 {
                Part::World
            } else {
                Part::Arm(b)
            };
            let gn = name_of(p, 2, g);
            pname.push(match part {
                Part::Desk => "desk".into(),
                Part::Obj(i) => format!("o{i}:{}", scene.objs[i].name),
                Part::Arm(b) => {
                    let bn = name_of(p, 0, b);
                    if gn.is_empty() { bn } else { format!("{bn}/{gn}") }
                }
                Part::World => "world".into(),
            });
            if matches!(part, Part::Arm(_)) && Some(b) != base {
                arm_geoms.push((g, bb));
            }
            parts.push(part);
        }
        let mut w0 = w.copy()?;
        w0.forward();
        let placed = obj_body.iter().map(|&b| w0.body_pose(b).0).collect();
        let lim = robot.limits;
        let geo: Vec<ObjGeo> = scene
            .objs
            .par_iter()
            .map(|o| {
                let mesh = Geo::mesh(o.triangles().copied().collect());
                let (c, pieces) = phys::hull_pieces(o);
                let phys = Geo::pieces(c, &pieces);
                let (ms, ps) = rayon::join(|| Shape::new(&mesh), || Shape::new(&phys));
                ObjGeo { mesh, phys, ms, ps }
            })
            .collect();
        Ok(Info {
            jq,
            jv,
            ju,
            nu: w.nu,
            parts,
            pname,
            arm_geoms,
            obj_body,
            obj_adr,
            pads,
            placed,
            frange: phys::servo_limits(&phys::robot_text(robot_xml)?),
            kp: phys::servo_kp(&phys::robot_text(robot_xml)?)[5],
            range: [lim[0], lim[1], lim[2], lim[3], lim[4], GRIP_RANGE],
            names: scene.objs.iter().map(|o| o.name.clone()).collect(),
            shape: act::load_scene(scene),
            mass: model.mass.clone(),
            geo,
            jaw: JawModel::default(),
            liq: None,
            liq0: vec![],
        })
    }

    pub(super) fn kind(&self, a: usize, b: usize) -> &'static str {
        use Part::*;
        match (self.parts[a], self.parts[b]) {
            (Arm(_), Obj(_)) | (Obj(_), Arm(_)) => "arm-object",
            (Arm(_), Desk) | (Desk, Arm(_)) => "arm-desk",
            (Arm(_), Arm(_)) => "self",
            (Obj(_), Desk) | (Desk, Obj(_)) => "object-desk",
            (Obj(_), Obj(_)) => "object-object",
            _ => "other",
        }
    }

    pub(super) fn obj(&self, g: usize) -> Option<usize> {
        if let Part::Obj(i) = self.parts[g] { Some(i) } else { None }
    }
}
