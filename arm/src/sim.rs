//! 시뮬 입력: 실물 팔 없이 책상 장면을 손목 카메라로 훑은 사진 + 정답 깊이를 만든다.
//!
//! - 팔: kin 의 FK 로 MJCF 보이는 메쉬(STL)를 놓는다(집게 턱이 사진 아래에 보인다).
//! - 책상: z = `kin::DESK_Z` 평면, 나뭇결 무늬.
//! - 물체: 질감 있는 스캔 메쉬(OBJ + 텍스처 PNG, Google Scanned Objects 폴더 형식 `<이름>/meshes/model.obj`).
//! - 그리기: CPU 삼각형 래스터화 + z-버퍼(원근 보정 텍스처). 깊이는 OpenCV 카메라 z(앞 거리) mm.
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
    tex: Texture,
}

struct Texture {
    w: usize,
    h: usize,
    rgb: Vec<f32>,
}

impl Texture {
    fn at(&self, u: f32, v: f32) -> [f32; 3] {
        let x = ((u - u.floor()) * self.w as f32) as usize % self.w;
        let y = (((1.0 - (v - v.floor())) * self.h as f32) as usize).min(self.h - 1);
        let o = (y * self.w + x) * 3;
        [self.rgb[o], self.rgb[o + 1], self.rgb[o + 2]]
    }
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
    for line in t.lines() {
        let w: Vec<&str> = line.split_whitespace().collect();
        let num = |i: usize| -> Result<f64, String> { w.get(i).and_then(|x| x.parse().ok()).ok_or(format!("{}: 숫자 아님: {line}", path.display())) };
        match w.first().copied() {
            Some("assets") => assets = base.join(w.get(1).ok_or("assets 에 폴더 없음")?),
            Some("q") => {
                for k in 0..6 {
                    s.q0[k] = num(1 + k)?;
                }
            }
            Some("path") => s.path = w.get(1).ok_or("path 에 이름 없음")?.to_string(),
            Some("mesh") => {
                let name = w.get(1).ok_or("mesh 에 이름 없음")?;
                let scale = if w.len() > 5 { num(5)? } else { 1.0 };
                s.objs.push(load_mesh(&assets.join(name), name, num(2)?, num(3)?, num(4)?, scale)?);
            }
            _ => {}
        }
    }
    Ok(s)
}

/// `<폴더>/meshes/model.obj` + mtl 의 map_Kd(없으면 materials/textures/texture.png)
fn load_mesh(dir: &Path, name: &str, x: f64, y: f64, yaw: f64, scale: f64) -> Result<MeshObj, String> {
    let objp = dir.join("meshes").join("model.obj");
    let txt = std::fs::read_to_string(&objp).map_err(|e| format!("{}: {e}", objp.display()))?;
    let (mut vs, mut vts) = (Vec::<V3>::new(), Vec::<[f32; 2]>::new());
    let mut faces: Vec<Vec<(usize, Option<usize>)>> = vec![];
    let mut mtl: Option<PathBuf> = None;
    for l in txt.lines() {
        let mut it = l.split_whitespace();
        match it.next() {
            Some("v") => {
                let p: Vec<f64> = it.take(3).filter_map(|x| x.parse().ok()).collect();
                vs.push([p[0], p[1], p[2]]);
            }
            Some("vt") => {
                let p: Vec<f32> = it.take(2).filter_map(|x| x.parse().ok()).collect();
                vts.push([p[0], *p.get(1).unwrap_or(&0.0)]);
            }
            Some("f") => {
                let idx = |s: &str, n: usize| -> Option<usize> {
                    let i: i64 = s.parse().ok()?;
                    Some(if i < 0 { (n as i64 + i) as usize } else { i as usize - 1 })
                };
                let f = it
                    .map(|c| {
                        let mut p = c.split('/');
                        let vi = idx(p.next().unwrap_or(""), vs.len()).unwrap_or(0);
                        let ti = p.next().and_then(|t| idx(t, vts.len()));
                        (vi, ti)
                    })
                    .collect();
                faces.push(f);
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
    let img = image::open(&texp).map_err(|e| format!("{}: {e}", texp.display()))?.to_rgb8();
    let tex = Texture {
        w: img.width() as usize,
        h: img.height() as usize,
        rgb: img.into_raw().iter().map(|&b| b as f32 / 255.0).collect(),
    };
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
    let mut tris = vec![];
    for f in &faces {
        for k in 1..f.len().saturating_sub(1) {
            let ix = [f[0], f[k], f[k + 1]];
            let uv = ix.map(|(_, t)| t.and_then(|t| vts.get(t).copied()).unwrap_or([0.0, 0.0]));
            tris.push((ix.map(|(v, _)| wv(v)), uv));
        }
    }
    let center = [x, y, kin::DESK_Z + 0.5 * (hi[2] - lo[2])];
    let extent = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    Ok(MeshObj { name: name.to_string(), center, extent, dir: dir.to_path_buf(), scale, yaw, off, tris, tex })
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

#[derive(Clone, Copy)]
enum Mat<'a> {
    Flat([f32; 3]),
    Desk,
    Tex(&'a Texture),
}

/// 책상 사각형 [x0, x1, y0, y1](m), 높이 kin::DESK_Z
pub const DESK_RECT: [f64; 4] = [-0.6, 1.1, -1.0, 1.0];

pub struct Renderer {
    meshes: HashMap<String, Vec<[[f32; 3]; 3]>>,
    pub w: usize,
    pub h: usize,
    zbuf: Vec<f32>,
    rgb: Vec<f32>,
}

/// 그림 한 장: RGB8 과 깊이(mm, 0 = 없음)
pub struct Shot {
    pub rgb: Vec<u8>,
    pub depth_mm: Vec<u16>,
}

const NEAR: f64 = 0.01;
const LIGHT: V3 = [0.29, 0.19, 0.94];

/// 꼭짓점 하나: 세계 위치 + UV
type Vtx = (V3, [f32; 2]);

struct Ctx {
    cam: Pose,
    f: f64,
    fy: f64,
    cx: f64,
    cy: f64,
}

impl Renderer {
    /// 로봇 MJCF 옆 `assets/` 의 STL 을 모두 읽는다
    pub fn new(robot_xml: &Path, w: usize, h: usize) -> Result<Renderer, String> {
        let dir = robot_xml.parent().unwrap_or(Path::new(".")).join("assets");
        let mut meshes = HashMap::new();
        for e in std::fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))? {
            let p = e.map_err(|e| e.to_string())?.path();
            if p.extension().and_then(|x| x.to_str()).map(|x| x.eq_ignore_ascii_case("stl")) == Some(true) {
                let name = p.file_stem().unwrap().to_string_lossy().into_owned();
                meshes.insert(name, load_stl(&p)?);
            }
        }
        Ok(Renderer { meshes, w, h, zbuf: vec![0.0; w * h], rgb: vec![0.0; w * h * 3] })
    }

    pub fn render(&mut self, robot: &Robot, scene: &Scene, q: &[f64; 6]) -> Shot {
        let cam = robot.camera(q);
        let intr = robot.intrinsics(self.w, self.h);
        self.zbuf.fill(f32::INFINITY);
        // 배경(책상 밖): 어두운 회색 바닥
        for px in self.rgb.chunks_mut(3) {
            px.copy_from_slice(&[0.25, 0.25, 0.27]);
        }
        let ctx = Ctx { cam, f: intr.f, fy: intr.fy, cx: intr.cx, cy: intr.cy };
        let z0 = [0.0f32; 2];

        // 책상: 큰 사각형 둘
        let z = kin::DESK_Z;
        let [x0, x1, y0, y1] = DESK_RECT;
        let d = [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]];
        self.tri(&ctx, [(d[0], z0), (d[1], z0), (d[2], z0)], Mat::Desk);
        self.tri(&ctx, [(d[0], z0), (d[2], z0), (d[3], z0)], Mat::Desk);

        // 물체 메쉬
        for o in &scene.objs {
            for (v, uv) in &o.tris {
                self.tri(&ctx, [(v[0], uv[0]), (v[1], uv[1]), (v[2], uv[2])], Mat::Tex(&o.tex));
            }
        }

        // 팔 메쉬 전부(Blender 로 그린 사진과 같은 기하)
        for (name, pose) in robot.visual_meshes(q) {
            let Some(tris) = self.meshes.get(&name) else { continue };
            let col = if name.starts_with("sts3215") { [0.1, 0.1, 0.1] } else { [1.0, 0.82, 0.12] };
            let tris = tris.clone();
            for t in &tris {
                let wv = |v: [f32; 3]| -> Vtx { (kin::add(pose.p, kin::mv(&pose.r, [v[0] as f64, v[1] as f64, v[2] as f64])), z0) };
                self.tri(&ctx, [wv(t[0]), wv(t[1]), wv(t[2])], Mat::Flat(col));
            }
        }

        let rgb = self.rgb.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8).collect();
        let depth_mm = self.zbuf.iter().map(|&z| if z.is_finite() { (z * 1000.0).round().clamp(0.0, 65535.0) as u16 } else { 0 }).collect();
        Shot { rgb, depth_mm }
    }

    /// 세계 삼각형 하나: 카메라 틀로 옮기고 가까운 면에서 자른 뒤 그린다
    fn tri(&mut self, c: &Ctx, w: [Vtx; 3], m: Mat) {
        let n = kin::unit(kin::cross(kin::sub(w[1].0, w[0].0), kin::sub(w[2].0, w[0].0)));
        let lam = kin::dot(n, kin::unit(LIGHT)).abs();
        // 카메라 틀(MuJoCo: x 오른쪽, y 위, −z 앞) → 앞 거리 zf = −z
        let cv: Vec<(V3, Vtx)> = w.iter().map(|v| (kin::mtv(&c.cam.r, kin::sub(v.0, c.cam.p)), *v)).collect();
        let zf = |v: &V3| -v[2];
        if cv.iter().all(|(v, _)| zf(v) < NEAR) {
            return;
        }
        // 가까운 면(zf = NEAR) 자르기
        let mut poly: Vec<(V3, Vtx)> = Vec::with_capacity(4);
        for i in 0..3 {
            let (a, b) = (cv[i], cv[(i + 1) % 3]);
            let (ia, ib) = (zf(&a.0) >= NEAR, zf(&b.0) >= NEAR);
            if ia {
                poly.push(a);
            }
            if ia != ib {
                let t = (NEAR - zf(&a.0)) / (zf(&b.0) - zf(&a.0));
                let lerp = |x: V3, y: V3| [x[0] + t * (y[0] - x[0]), x[1] + t * (y[1] - x[1]), x[2] + t * (y[2] - x[2])];
                let tf = t as f32;
                let uv = [a.1.1[0] + tf * (b.1.1[0] - a.1.1[0]), a.1.1[1] + tf * (b.1.1[1] - a.1.1[1])];
                poly.push((lerp(a.0, b.0), (lerp(a.1.0, b.1.0), uv)));
            }
        }
        for k in 1..poly.len().saturating_sub(1) {
            self.raster(c, [poly[0], poly[k], poly[k + 1]], m, lam);
        }
    }

    fn raster(&mut self, c: &Ctx, v: [(V3, Vtx); 3], m: Mat, lam: f64) {
        // 화소 좌표: kin::Intr 규칙(화소 (u, v) 중심 = u + 0.5)
        let mut s = [[0.0f64; 3]; 3]; // sx, sy, 1/zf
        for i in 0..3 {
            let p = v[i].0;
            let z = -p[2];
            s[i] = [c.cx + c.f * p[0] / z, c.cy - c.fy * p[1] / z, 1.0 / z];
        }
        let area = (s[1][0] - s[0][0]) * (s[2][1] - s[0][1]) - (s[2][0] - s[0][0]) * (s[1][1] - s[0][1]);
        if area.abs() < 1e-12 {
            return;
        }
        let minx = s.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min).floor().max(0.0) as i64;
        let maxx = s.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max).ceil().min(self.w as f64) as i64;
        let miny = s.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min).floor().max(0.0) as i64;
        let maxy = s.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max).ceil().min(self.h as f64) as i64;
        if minx >= maxx || miny >= maxy {
            return;
        }
        let shade = (0.45 + 0.55 * lam) as f32;
        for y in miny..maxy {
            let py = y as f64 + 0.5;
            for x in minx..maxx {
                let px = x as f64 + 0.5;
                let e = |a: usize, b: usize| (s[b][0] - s[a][0]) * (py - s[a][1]) - (s[b][1] - s[a][1]) * (px - s[a][0]);
                let (w0, w1, w2) = (e(1, 2) / area, e(2, 0) / area, e(0, 1) / area);
                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                    continue;
                }
                let iz = w0 * s[0][2] + w1 * s[1][2] + w2 * s[2][2];
                let z = (1.0 / iz) as f32;
                let idx = y as usize * self.w + x as usize;
                if z >= self.zbuf[idx] {
                    continue;
                }
                self.zbuf[idx] = z;
                // 원근 보정 가중치
                let k = [w0 * s[0][2] / iz, w1 * s[1][2] / iz, w2 * s[2][2] / iz];
                let base = match m {
                    Mat::Flat(rgb) => rgb,
                    Mat::Desk => {
                        let wx = k[0] * v[0].1.0[0] + k[1] * v[1].1.0[0] + k[2] * v[2].1.0[0];
                        let wy = k[0] * v[0].1.0[1] + k[1] * v[1].1.0[1] + k[2] * v[2].1.0[1];
                        wood(wx, wy)
                    }
                    Mat::Tex(t) => {
                        let kf = k.map(|x| x as f32);
                        let u = kf[0] * v[0].1.1[0] + kf[1] * v[1].1.1[0] + kf[2] * v[2].1.1[0];
                        let vv = kf[0] * v[0].1.1[1] + kf[1] * v[1].1.1[1] + kf[2] * v[2].1.1[1];
                        t.at(u, vv)
                    }
                };
                // 텍스처 스캔은 빛이 이미 구워져 있어 음영을 약하게
                let sh = if matches!(m, Mat::Tex(_)) { 0.75 + 0.25 * shade } else { shade };
                let o = idx * 3;
                for ch in 0..3 {
                    self.rgb[o + ch] = base[ch] * sh;
                }
            }
        }
    }
}

fn hash(i: i64, j: i64) -> f64 {
    let mut h = (i.wrapping_mul(374761393) ^ j.wrapping_mul(668265263)) as u64;
    h = (h ^ (h >> 13)).wrapping_mul(1274126177);
    ((h ^ (h >> 16)) & 0xffff) as f64 / 65535.0
}

fn noise(x: f64, y: f64) -> f64 {
    let (i, j) = (x.floor() as i64, y.floor() as i64);
    let (fx, fy) = (x - x.floor(), y - y.floor());
    let (ux, uy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let a = hash(i, j) + ux * (hash(i + 1, j) - hash(i, j));
    let b = hash(i, j + 1) + ux * (hash(i + 1, j + 1) - hash(i, j + 1));
    a + uy * (b - a)
}

/// 밝은 나무 책상: 결은 y 방향, 잡무늬
fn wood(x: f64, y: f64) -> [f32; 3] {
    let g = (x * 90.0 + 6.0 * noise(x * 8.0, y * 3.0) + 2.0 * noise(x * 40.0, y * 2.0)).sin() * 0.5 + 0.5;
    let fine = noise(x * 300.0, y * 25.0);
    let t = (0.75 * g + 0.25 * fine) as f32;
    [0.78 - 0.12 * t, 0.62 - 0.12 * t, 0.45 - 0.10 * t]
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
fn join_views(robot: &Robot, q0: &[f64; 6], targets: &[V3], steps: usize, hb: &[(f64, f64)], ok: &dyn Fn(&[f64; 6]) -> bool) -> Vec<[f64; 6]> {
    let full = |j: &[f64; 5]| [j[0], j[1], j[2], j[3], j[4], q0[5]];
    let mut keys: Vec<[f64; 5]> = Vec::new();
    let mut seed = [q0[0], q0[1], q0[2], q0[3], q0[4]];
    for t in targets {
        // 어깨 회전은 목표 방향으로 먼저 돌려 씨앗을 줌(반대쪽 해로 빠지지 않게)
        seed[0] = t[1].atan2(t[0]);
        // 앞 해에서 못 풀면 시작 자세를 씨앗으로 다시
        let mut home = [q0[0], q0[1], q0[2], q0[3], q0[4]];
        home[0] = seed[0];
        let sol = [seed, home].iter().find_map(|sd| hb.iter().find_map(|c| robot.view_ik_at(*t, sd, std::slice::from_ref(c)).filter(|s| s.pos_err_m < 0.01 && ok(&full(&s.joints)))));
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

impl MeshObj {
    /// 꼭짓점(세계, m)
    pub fn vertices(&self) -> impl Iterator<Item = V3> + '_ {
        self.tris.iter().flat_map(|(v, _)| v.iter().copied())
    }
}

impl Renderer {
    /// 팔 메쉬 꼭짓점(세계, m): (메쉬 이름, 점). 삼각형 stride 개마다 하나, only 면 그 메쉬만 — 충돌 · 집게 벌림 검사용
    pub fn arm_points(&self, robot: &Robot, q: &[f64; 6], stride: usize, only: Option<&[&str]>) -> Vec<(String, V3)> {
        let mut out = vec![];
        for (name, pose) in robot.visual_meshes(q) {
            if only.is_some_and(|o| !o.contains(&name.as_str())) {
                continue;
            }
            let Some(tris) = self.meshes.get(&name) else { continue };
            for t in tris.iter().step_by(stride.max(1)) {
                for v in t {
                    out.push((name.clone(), kin::add(pose.p, kin::mv(&pose.r, [v[0] as f64, v[1] as f64, v[2] as f64]))));
                }
            }
        }
        out
    }
}
