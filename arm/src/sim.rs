//! 시뮬 입력: 실물 팔 없이 책상 장면을 손목 카메라로 훑은 사진 + 정답 깊이를 만든다.
//!
//! - 팔: kin 의 FK 로 MJCF 보이는 메쉬(STL)를 놓는다(집게 턱이 사진 아래에 보인다).
//! - 책상: z = `kin::DESK_Z` 평면, 나뭇결 무늬.
//! - 물체: 질감 있는 스캔 메쉬(OBJ + 텍스처 PNG, Google Scanned Objects 폴더 형식 `<이름>/meshes/model.obj`).
//! - 그리기: GPU 래스터화(`gpu::Raster`, 가시성 버퍼 + 원근 보정 텍스처). 깊이는 OpenCV 카메라 z(앞 거리) mm.
//!
//! 장면 파일 줄:
//! ```text
//! assets <폴더>                       물체 폴더들이 있는 곳(장면 파일 기준 상대 경로 또는 절대 경로)
//! q <관절 6 개 rad>                   시작 자세(훑기 씨앗)
//! mesh <폴더 이름> x y yaw [배율]      물체: 바닥을 책상에 놓고 xy(m) · z 축 회전(rad)
//! path grid | ring                     훑기 경로(기본 grid): grid = 앞 책상 격자, ring = 어깨 회전 끝에서 끝까지 한 바퀴
//! ```
use kin::{Pose, Robot, V3};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// 질감 있는 메쉬 물체(세계 좌표로 이미 옮긴 꼭짓점)
pub struct MeshObj {
    pub name: String,
    /// 세계 축 정렬 상자: 중심 · 크기(m)
    pub center: V3,
    pub extent: V3,
    /// 놓기 변환(세계 = off + 배율 × z 회전(yaw) × 원래 꼭짓점)과 원본 폴더: 다른 렌더러(Blender)가 같은 자리에 놓는다
    pub dir: PathBuf,
    pub scale: f64,
    pub yaw: f64,
    pub off: V3,
    /// 삼각형마다 꼭짓점 3 개(세계, m)와 UV
    tris: Vec<([V3; 3], [[f32; 2]; 3])>,
    /// 텍스처 PNG: 그릴 때 처음 한 번 읽는다(계획 · 검사는 모양만 쓴다). 그릴 쪽은 [`Scene::prefetch_textures`] 로 미리 풀기 시작한다
    tex_path: PathBuf,
    tex: std::sync::Arc<std::sync::OnceLock<Result<Texture, String>>>,
}

struct Texture {
    w: usize,
    h: usize,
    rgb: Vec<u8>,
}


pub struct Scene {
    pub q0: [f64; 6],
    pub objs: Vec<MeshObj>,
    /// 훑기 경로: "grid"(앞 책상 격자) · "ring"(어깨 회전 끝에서 끝까지 한 바퀴)
    pub path: String,
}

pub fn load_scene(path: &Path) -> Result<Scene, String> {
    let t = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let base = path.parent().unwrap_or(Path::new("."));
    let mut assets = base.to_path_buf();
    let mut s = Scene { q0: [0.0, -1.79, 1.67, 1.14, 0.0, -0.16], objs: vec![], path: "grid".into() };
    let mut todo = vec![];
    for line in t.lines() {
        let w: Vec<&str> = line.split_whitespace().collect();
        let num = |i: usize| -> Result<f64, String> { w.get(i).and_then(|x| x.parse().ok()).ok_or(format!("{}: 숫자 아님: {line}", path.display())) };
        match w.first().copied() {
            // 폴더 이름에 빈칸이 있을 수 있어 줄 나머지 전부
            Some("assets") => assets = base.join(Some(line.trim_start()["assets".len()..].trim()).filter(|p| !p.is_empty()).ok_or("assets 에 폴더 없음")?),
            Some("q") => {
                for k in 0..6 {
                    s.q0[k] = num(1 + k)?;
                }
            }
            Some("path") => s.path = w.get(1).ok_or("path 에 이름 없음")?.to_string(),
            Some("mesh") => {
                let name = w.get(1).ok_or("mesh 에 이름 없음")?.to_string();
                let scale = if w.len() > 5 { num(5)? } else { 1.0 };
                todo.push((assets.join(&name), name, num(2)?, num(3)?, num(4)?, scale));
            }
            _ => {}
        }
    }
    // 물체 OBJ 는 따로따로 읽는다(스레드 하나씩)
    let got: Vec<Result<MeshObj, String>> = std::thread::scope(|sc| {
        let hs: Vec<_> = todo.iter().map(|(d, n, x, y, yaw, k)| sc.spawn(move || load_mesh(d, n, *x, *y, *yaw, *k))).collect();
        hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("물체 읽기 실패".into()))).collect()
    });
    for o in got {
        s.objs.push(o?);
    }
    Ok(s)
}

/// `<폴더>/meshes/model.obj` + mtl 의 map_Kd(없으면 materials/textures/texture.png)
fn load_mesh(dir: &Path, name: &str, x: f64, y: f64, yaw: f64, scale: f64) -> Result<MeshObj, String> {
    let objp = dir.join("meshes").join("model.obj");
    let txt = std::fs::read_to_string(&objp).map_err(|e| format!("{}: {e}", objp.display()))?;
    let (mut vs, mut vts) = (Vec::<V3>::new(), Vec::<[f32; 2]>::new());
    // 면은 읽으면서 부채꼴 삼각형 (꼭짓점, UV) 번호 셋으로 편다(면마다 Vec 을 만들지 않게)
    let mut tri_ix: Vec<[(usize, Option<usize>); 3]> = vec![];
    let mut corners: Vec<(usize, Option<usize>)> = vec![];
    let mut mtl: Option<PathBuf> = None;
    for l in txt.lines() {
        let mut it = l.split_whitespace();
        match it.next() {
            Some("v") => {
                let mut p = it.take(3).filter_map(|x| x.parse::<f64>().ok());
                let (a, b, c) = (p.next(), p.next(), p.next());
                vs.push([a.unwrap(), b.unwrap(), c.unwrap()]);
            }
            Some("vt") => {
                let mut p = it.take(2).filter_map(|x| x.parse::<f32>().ok());
                let (a, b) = (p.next(), p.next());
                vts.push([a.unwrap(), b.unwrap_or(0.0)]);
            }
            Some("f") => {
                let idx = |s: &str, n: usize| -> Option<usize> {
                    let i: i64 = s.parse().ok()?;
                    Some(if i < 0 { (n as i64 + i) as usize } else { i as usize - 1 })
                };
                corners.clear();
                corners.extend(it.map(|c| {
                    let mut p = c.split('/');
                    let vi = idx(p.next().unwrap_or(""), vs.len()).unwrap_or(0);
                    let ti = p.next().and_then(|t| idx(t, vts.len()));
                    (vi, ti)
                }));
                for k in 1..corners.len().saturating_sub(1) {
                    tri_ix.push([corners[0], corners[k], corners[k + 1]]);
                }
            }
            Some("mtllib") => mtl = it.next().map(|m| objp.parent().unwrap().join(m)),
            _ => {}
        }
    }
    // 텍스처
    let mut texp = dir.join("materials").join("textures").join("texture.png");
    if let Some(m) = mtl.as_ref().and_then(|m| std::fs::read_to_string(m).ok()) {
        if let Some(k) = m.lines().find_map(|l| l.trim().strip_prefix("map_Kd ").map(|s| s.trim().to_string())) {
            let p = objp.parent().unwrap().join(&k);
            if p.exists() {
                texp = p;
            }
        }
    }
    // 놓기: 배율 → z 회전 → 바닥(가장 낮은 점)을 책상에, 가로 중심을 (x, y) 에
    let (c, s) = (yaw.cos(), yaw.sin());
    let rot = |p: V3| -> V3 { [scale * (c * p[0] - s * p[1]), scale * (s * p[0] + c * p[1]), scale * p[2]] };
    let rv: Vec<V3> = vs.iter().map(|p| rot(*p)).collect();
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in &rv {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let off = [x - 0.5 * (lo[0] + hi[0]), y - 0.5 * (lo[1] + hi[1]), kin::DESK_Z - lo[2]];
    let wv = |i: usize| -> V3 { kin::add(rv[i], off) };
    let tris: Vec<([V3; 3], [[f32; 2]; 3])> = tri_ix
        .iter()
        .map(|ix| {
            let uv = ix.map(|(_, t)| t.and_then(|t| vts.get(t).copied()).unwrap_or([0.0, 0.0]));
            (ix.map(|(v, _)| wv(v)), uv)
        })
        .collect();
    let center = [x, y, kin::DESK_Z + 0.5 * (hi[2] - lo[2])];
    let extent = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    Ok(MeshObj { name: name.to_string(), center, extent, dir: dir.to_path_buf(), scale, yaw, off, tris, tex_path: texp, tex: Default::default() })
}

/// 이진 STL → 삼각형(꼭짓점 3 개씩, m)
fn load_stl(path: &Path) -> Result<Vec<[[f32; 3]; 3]>, String> {
    let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if b.len() < 84 {
        return Err(format!("{}: STL 이 짧음", path.display()));
    }
    let n = u32::from_le_bytes([b[80], b[81], b[82], b[83]]) as usize;
    if b.len() < 84 + 50 * n {
        return Err(format!("{}: 이진 STL 이 아님", path.display()));
    }
    let f = |o: usize| f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
    Ok((0..n)
        .map(|i| {
            let o = 84 + 50 * i + 12;
            [[f(o), f(o + 4), f(o + 8)], [f(o + 12), f(o + 16), f(o + 20)], [f(o + 24), f(o + 28), f(o + 32)]]
        })
        .collect())
}

/// 책상 사각형 [x0, x1, y0, y1](m), 높이 kin::DESK_Z
pub const DESK_RECT: [f64; 4] = [-0.6, 1.1, -1.0, 1.0];

pub struct Renderer {
    meshes: HashMap<String, Vec<[[f32; 3]; 3]>>,
    /// 메쉬마다 제 틀에서 꼭짓점을 모두 담는 상자(가장 작은, 가장 큰), 충돌 검사의 빠른 거르기용
    bounds: HashMap<String, [V3; 2]>,
    pub w: usize,
    pub h: usize,
    /// GPU 렌더러: (장면 열쇠, 팔 메쉬 이름 순서, 렌더러)
    gpu: Option<(usize, Vec<String>, gpu::Raster)>,
    /// GPU 에 올려 두고 아직 안 받은 장의 호스트 칸(올린 차례), 다음에 쓸 칸
    pending: std::collections::VecDeque<usize>,
    slot: usize,
}

/// 그림 한 장: RGB8 과 깊이(mm, 0 = 없음)
pub struct Shot {
    pub rgb: Vec<u8>,
    pub depth_mm: Vec<u16>,
}


impl Renderer {
    /// 로봇 MJCF 옆 `assets/` 의 STL 을 모두 읽는다
    pub fn new(robot_xml: &Path, w: usize, h: usize) -> Result<Renderer, String> {
        let dir = robot_xml.parent().unwrap_or(Path::new(".")).join("assets");
        let mut files = vec![];
        for e in std::fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))? {
            let p = e.map_err(|e| e.to_string())?.path();
            if p.extension().and_then(|x| x.to_str()).map(|x| x.eq_ignore_ascii_case("stl")) == Some(true) {
                files.push(p);
            }
        }
        // STL 은 파일마다 스레드 하나로 읽는다
        let got: Vec<Result<Vec<[[f32; 3]; 3]>, String>> = std::thread::scope(|sc| {
            let hs: Vec<_> = files.iter().map(|p| sc.spawn(move || load_stl(p))).collect();
            hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("STL 읽기 실패".into()))).collect()
        });
        let (mut meshes, mut bounds) = (HashMap::new(), HashMap::new());
        for (p, m) in files.iter().zip(got) {
            let m = m?;
            let name = p.file_stem().unwrap().to_string_lossy().into_owned();
            let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
            for v in m.iter().flatten() {
                for k in 0..3 {
                    lo[k] = lo[k].min(v[k] as f64);
                    hi[k] = hi[k].max(v[k] as f64);
                }
            }
            bounds.insert(name.clone(), [lo, hi]);
            meshes.insert(name, m);
        }
        Ok(Renderer { meshes, bounds, w, h, gpu: None, pending: Default::default(), slot: 0 })
    }

    /// 장면 삼각형(책상 · 물체 · 팔)을 그리는 순서대로 GPU 에 올린다
    fn upload(&mut self, scene: &Scene, arm: &[(String, Pose)]) -> Result<(), String> {
        let z = kin::DESK_Z;
        let [x0, x1, y0, y1] = DESK_RECT;
        let d = [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]];
        let mut tris = vec![];
        let t = |v: [V3; 3], uv: [[f32; 2]; 3], mat: i32| gpu::Tri { v, uv, mat, pad: 0 };
        tris.push(t([d[0], d[1], d[2]], [[0.0; 2]; 3], 0));
        tris.push(t([d[0], d[2], d[3]], [[0.0; 2]; 3], 0));
        for (i, o) in scene.objs.iter().enumerate() {
            tris.extend(o.tris.iter().map(|(v, uv)| t(*v, *uv, 1 + i as i32)));
        }
        let mut names = vec![];
        for (name, _) in arm {
            let Some(m) = self.meshes.get(name) else { continue };
            let s = -1 - names.len() as i32;
            tris.extend(m.iter().map(|tr| t(tr.map(|v| [v[0] as f64, v[1] as f64, v[2] as f64]), [[0.0; 2]; 3], s)));
            names.push(name.clone());
        }
        // 텍스처는 물체마다 스레드 하나로 푼다(이미 시작했으면 그대로). 렌더러를 먼저 만들고, 풀리는 대로 하나씩 올린다
        scene.prefetch_textures();
        let mut r = gpu::Raster::new(self.w, self.h, &tris, scene.objs.len())?;
        for (i, o) in scene.objs.iter().enumerate() {
            let t = o.texture()?;
            r.texture(i, &gpu::Texture { w: t.w, h: t.h, rgb: &t.rgb })?;
        }
        self.gpu = Some((scene as *const Scene as usize, names, r));
        Ok(())
    }

    pub fn render(&mut self, robot: &Robot, scene: &Scene, q: &[f64; 6]) -> Shot {
        self.submit(robot, scene, q);
        self.finish()
    }

    /// 한 장을 GPU 에 올린다(기다리지 않음). [`Renderer::finish`] 가 올린 차례대로 받는다. 한 번에 둘까지 올려 둘 수 있다
    pub fn submit(&mut self, robot: &Robot, scene: &Scene, q: &[f64; 6]) {
        self.submit_objs(robot, scene, q, &[]);
    }

    /// submit 과 같고, 물체 i 는 놓인 자리에서 objs[i] 변환(물리가 옮긴 만큼, [`crate::phys`])만큼 옮겨 그린다. None · 빈 목록 = 그대로
    pub fn submit_objs(&mut self, robot: &Robot, scene: &Scene, q: &[f64; 6], objs: &[Option<[f64; 12]>]) {
        assert!(self.pending.len() < 2, "받지 않은 장이 둘");
        let cam = robot.camera(q);
        let intr = robot.intrinsics(self.w, self.h);
        let arm = robot.visual_meshes(q);
        self.ensure(scene, &arm);
        let (_, names, r) = self.gpu.as_mut().unwrap();
        let mut poses = vec![];
        let mut cols = vec![];
        for (name, p) in &arm {
            if !names.contains(name) {
                continue;
            }
            poses.push([p.r[0][0], p.r[0][1], p.r[0][2], p.r[1][0], p.r[1][1], p.r[1][2], p.r[2][0], p.r[2][1], p.r[2][2], p.p[0], p.p[1], p.p[2]]);
            cols.push(if name.starts_with("sts3215") { [0.1, 0.1, 0.1] } else { [1.0, 0.82, 0.12] });
        }
        let cr = [cam.r[0][0], cam.r[0][1], cam.r[0][2], cam.r[1][0], cam.r[1][1], cam.r[1][2], cam.r[2][0], cam.r[2][1], cam.r[2][2]];
        let k = [intr.f, intr.fy, intr.cx, intr.cy];
        if objs.iter().any(|o| o.is_some()) {
            r.submit_objs(self.slot, &cr, &cam.p, &k, &poses, &cols, objs).expect("GPU 렌더");
        } else {
            r.submit(self.slot, &cr, &cam.p, &k, &poses, &cols).expect("GPU 렌더");
        }
        self.pending.push_back(self.slot);
        self.slot ^= 1;
    }

    /// GPU 렌더러를 미리 만든다(삼각형 · 텍스처 올리기). 다른 스레드에서 경로 계산과 겹쳐 부른다
    pub fn prepare(&mut self, robot: &Robot, scene: &Scene) {
        let arm = robot.visual_meshes(&scene.q0);
        self.ensure(scene, &arm);
    }

    /// 장면이나 팔 메쉬 목록이 바뀌었으면 렌더러를 새로 만든다(받지 않은 장은 버린다)
    fn ensure(&mut self, scene: &Scene, arm: &[(String, Pose)]) {
        let key = scene as *const Scene as usize;
        let arm_names: Vec<&String> = arm.iter().map(|(n, _)| n).filter(|n| self.meshes.contains_key(*n)).collect();
        if self.gpu.as_ref().is_none_or(|(k, names, _)| *k != key || names.iter().ne(arm_names.iter().copied())) {
            self.pending.clear();
            self.gpu = None;
            self.upload(scene, arm).expect("GPU 렌더러");
        }
    }

    /// 가장 먼저 올린 장을 기다려 받는다
    pub fn finish(&mut self) -> Shot {
        let b = self.pending.pop_front().expect("올린 장이 없음");
        let (_, _, r) = self.gpu.as_mut().unwrap();
        let (rgb, depth_mm) = r.wait(b).expect("GPU 렌더");
        Shot { rgb, depth_mm }
    }
}

/// 장면이 고른 훑기 경로
pub fn path(robot: &Robot, scene: &Scene) -> Vec<[f64; 6]> {
    match scene.path.as_str() {
        "ring" => ring(robot, scene, 6),
        _ => sweep(robot, scene, 8),
    }
}

/// 한 바퀴 훑기의 카메라 (책상 점 위 높이, 베이스 쪽 물러섬)(m) 후보, 앞에서부터: 키 큰 물체(0.2 m 남짓) 위로 지나며 비스듬히 내려다본다.
/// 물체에 가까운 후보는 건너뛰고 다음(더 높은) 후보로
const RING_VIEW: [(f64, f64); 14] = [
    (0.32, 0.12), (0.30, 0.10), (0.34, 0.14), (0.28, 0.08), (0.26, 0.06), (0.38, 0.14), (0.42, 0.16), (0.46, 0.18),
    (0.36, 0.20), (0.40, 0.22), (0.30, 0.18), (0.44, 0.24), (0.34, 0.02), (0.40, 0.06),
];

/// 카메라가 물체 표면에서 떨어져야 하는 거리(m)
const CLEAR: f64 = 0.06;

/// 카메라가 책상을 내려다보고, 모든 물체 상자 밖이고 표면(메쉬 꼭짓점)에서 CLEAR 넘게 떨어졌나(실물 팔이 부딪히지 않고 갈 수 있는 자세)
fn clear(robot: &Robot, scene: &Scene, q: &[f64; 6]) -> bool {
    let c = robot.camera(q);
    let p = c.p;
    // 책상을 내려다보지 않는 자세(시선이 수평 가까이 · 위)는 뺀다
    if -c.r[2][2] > -0.3 {
        return false;
    }
    scene.objs.iter().all(|o| {
        // 상자에서 멀면 꼭짓점을 볼 것도 없다
        let d2: f64 = (0..3).map(|i| ((p[i] - o.center[i]).abs() - 0.5 * o.extent[i]).max(0.0).powi(2)).sum();
        let inside = (0..3).all(|i| (p[i] - o.center[i]).abs() < 0.5 * o.extent[i]);
        d2.sqrt() > CLEAR || !inside && o.tris.iter().all(|(v, _)| v.iter().all(|x| (0..3).map(|i| (x[i] - p[i]).powi(2)).sum::<f64>() > CLEAR * CLEAR))
    })
}

/// 한 바퀴 훑기: 팔 받침 둘레 반지름 0.18 · 0.28 · 0.38 m 원 위 책상 점을 어깨 회전 −105° … +105°(15° 간격)로 차례로 바라본다.
/// 원마다 방향을 바꿔(지그재그) 이웃 자세끼리 잇는다. IK 가 못 푸는 점은 건너뛴다
pub fn ring(robot: &Robot, scene: &Scene, steps: usize) -> Vec<[f64; 6]> {
    let q0 = &scene.q0;
    let mut targets = vec![];
    for (r, rad) in [0.18, 0.28, 0.38].iter().enumerate() {
        let mut angs: Vec<f64> = (0..15).map(|k| (-105.0 + 15.0 * k as f64).to_radians()).collect();
        if r % 2 == 1 {
            angs.reverse();
        }
        for a in angs {
            targets.push([rad * a.cos(), rad * a.sin(), kin::DESK_Z]);
        }
    }
    let ok = |q: &[f64; 6]| clear(robot, scene, q);
    join_views(robot, q0, &targets, steps, &RING_VIEW, &ok)
}

/// 바라볼 책상 점들을 차례로 IK 로 풀고(앞 해를 씨앗으로, 후보 (높이, 물러섬) 가운데 ok 인 첫 해),
/// 이웃 자세 사이를 steps 칸으로 고르게 잇는다(사이 자세도 ok 인 것만)
fn join_views(robot: &Robot, q0: &[f64; 6], targets: &[V3], steps: usize, hb: &[(f64, f64)], ok: &(dyn Fn(&[f64; 6]) -> bool + Sync)) -> Vec<[f64; 6]> {
    use rayon::prelude::*;
    let full = |j: &[f64; 5]| [j[0], j[1], j[2], j[3], j[4], q0[5]];
    let mut keys: Vec<[f64; 5]> = Vec::new();
    let mut seed = [q0[0], q0[1], q0[2], q0[3], q0[4]];
    for t in targets {
        // 어깨 회전은 목표 방향으로 먼저 돌려 씨앗을 줌(반대쪽 해로 빠지지 않게)
        seed[0] = t[1].atan2(t[0]);
        // 앞 해에서 못 풀면 시작 자세를 씨앗으로 다시
        let mut home = [q0[0], q0[1], q0[2], q0[3], q0[4]];
        home[0] = seed[0];
        // 후보(씨앗 × (높이, 물러섬))를 함께 풀고 차례상 첫 성공을 고른다(하나씩 풀던 것과 같은 해)
        let cands: Vec<([f64; 5], (f64, f64))> = [seed, home].iter().flat_map(|sd| hb.iter().map(|c| (*sd, *c))).collect();
        let sol = cands.par_iter().find_map_first(|(sd, c)| robot.view_ik_at(*t, sd, std::slice::from_ref(c)).filter(|s| s.pos_err_m < 0.01 && ok(&full(&s.joints))));
        if let Some(sol) = sol {
            seed = sol.joints;
            keys.push(sol.joints);
        }
    }
    let mut out = Vec::new();
    for k in 0..keys.len().saturating_sub(1) {
        for i in 0..steps {
            let t = i as f64 / steps as f64;
            let mut q = [0.0; 6];
            for j in 0..5 {
                q[j] = keys[k][j] + t * (keys[k + 1][j] - keys[k][j]);
            }
            q[5] = q0[5];
            if ok(&q) {
                out.push(q);
            }
        }
    }
    out
}

/// 훑기 경로: 책상 위 격자점을 지그재그로 바라보는 IK 자세들 사이를 고르게 잇는다
pub fn sweep(robot: &Robot, scene: &Scene, steps: usize) -> Vec<[f64; 6]> {
    let mut targets = vec![];
    for (r, &x) in [0.22, 0.32, 0.42, 0.52].iter().enumerate() {
        let mut ys: Vec<f64> = (0..8).map(|k| -0.35 + 0.1 * k as f64).collect();
        if r % 2 == 1 {
            ys.reverse();
        }
        targets.extend(ys.into_iter().map(|y| [x, y, kin::DESK_Z]));
    }
    let ok = |q: &[f64; 6]| clear(robot, scene, q);
    join_views(robot, &scene.q0, &targets, steps, &GRID_VIEW, &ok)
}

/// 격자 훑기의 카메라 (높이, 물러섬)(m) 후보, 앞에서부터: 가까이 내려다보고, 물체에 가까우면 더 높이
const GRID_VIEW: [(f64, f64); 10] = [(0.20, 0.08), (0.18, 0.06), (0.22, 0.10), (0.16, 0.05), (0.24, 0.12), (0.20, 0.0), (0.28, 0.10), (0.32, 0.12), (0.38, 0.14), (0.44, 0.16)];

impl Scene {
    /// 텍스처 PNG 를 물체마다 스레드 하나로 풀기 시작한다(기다리지 않음). 이미 풀었거나 푸는 중이면 그 스레드는 바로 끝난다
    pub fn prefetch_textures(&self) {
        for o in &self.objs {
            if o.tex.get().is_some() {
                continue;
            }
            let (lock, p) = (o.tex.clone(), o.tex_path.clone());
            std::thread::spawn(move || {
                lock.get_or_init(|| read_texture(&p));
            });
        }
    }
}

/// PNG → RGB8. 8 비트 RGB 는 png 로 출력 버퍼에 바로 푼다(복사 없음), 다른 형식은 image 로 RGB8 로 바꾼다
fn read_texture(p: &Path) -> Result<Texture, String> {
    let b = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
    let mut d = png::Decoder::new(std::io::Cursor::new(&b[..]));
    // image 와 같은 변환(팔레트 · tRNS 펼치기)
    d.set_transformations(png::Transformations::EXPAND);
    if let Ok(mut r) = d.read_info() {
        if r.output_color_type() == (png::ColorType::Rgb, png::BitDepth::Eight) {
            let (w, h) = (r.info().width as usize, r.info().height as usize);
            let mut rgb = vec![0u8; w * h * 3];
            r.next_frame(&mut rgb).map_err(|e| format!("{}: {e}", p.display()))?;
            return Ok(Texture { w, h, rgb });
        }
    }
    let img = image::load_from_memory(&b).map_err(|e| format!("{}: {e}", p.display()))?.into_rgb8();
    Ok(Texture { w: img.width() as usize, h: img.height() as usize, rgb: img.into_raw() })
}

impl MeshObj {
    fn texture(&self) -> Result<&Texture, String> {
        self.tex.get_or_init(|| read_texture(&self.tex_path)).as_ref().map_err(|e| e.clone())
    }

    /// 꼭짓점(세계, m)
    pub fn vertices(&self) -> impl Iterator<Item = V3> + '_ {
        self.tris.iter().flat_map(|(v, _)| v.iter().copied())
    }
}

impl Renderer {
    /// 이름으로 팔 메쉬 삼각형(메쉬 틀, m)
    pub fn mesh(&self, name: &str) -> Option<&[[[f32; 3]; 3]]> {
        self.meshes.get(name).map(|v| v.as_slice())
    }

    /// 팔 메쉬 꼭짓점(세계, m)마다 f(메쉬 이름, 점). 삼각형 stride 개마다 하나, only 면 그 메쉬만 — 충돌 · 집게 벌림 검사용
    pub fn arm_points(&self, robot: &Robot, q: &[f64; 6], stride: usize, only: Option<&[&str]>, mut f: impl FnMut(&str, V3)) {
        for (name, pose) in robot.visual_meshes(q) {
            if only.is_some_and(|o| !o.contains(&name.as_str())) {
                continue;
            }
            let Some(tris) = self.meshes.get(&name) else { continue };
            for t in tris.iter().step_by(stride.max(1)) {
                for v in t {
                    f(&name, kin::add(pose.p, kin::mv(&pose.r, [v[0] as f64, v[1] as f64, v[2] as f64])));
                }
            }
        }
    }

    /// 팔 메쉬마다 (메쉬 이름, 세계 자세, 삼각형, 제 틀 상자). arm_points 와 같은 순서 — 충돌 검사가 메쉬째 거른 뒤 점을 직접 돈다
    pub fn arm_parts<'a>(&'a self, robot: &Robot, q: &[f64; 6]) -> Vec<(&'a str, Pose, &'a [[[f32; 3]; 3]], [V3; 2])> {
        robot
            .visual_meshes(q)
            .into_iter()
            .filter_map(|(name, pose)| {
                let (k, tris) = self.meshes.get_key_value(&name)?;
                Some((k.as_str(), pose, tris.as_slice(), self.bounds[k]))
            })
            .collect()
    }
}
