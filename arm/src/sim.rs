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
//! mesh <폴더 이름> x y yaw [배율] [z]  물체: 바닥을 책상(위로 z m, 쌓기 · 컵 속)에 놓고 xy(m) · z 축 회전(rad)
//! box x y yaw lx ly lz r g b [z]       한 색 직육면체(폰 · 종이 · 펜, 크기 m, 색 0–255), 이름 box
//! fixed x y yaw lx ly lz r g b [z] [이름]   책상에 붙어 움직이지 않는 상자(인자는 box 와 같음, 이름 fixed): 서랍 틀 · 버튼 받침
//! slide x y yaw lx ly lz r g b z 이름  ax ay az 범위 마찰 용수철
//!                                     미닫이 상자: 놓인 자리 0 에서 축(팔 틀)을 따라 범위(m)까지만 움직인다. 마찰(N) · 용수철(N/m, 놓인 자리로 되돌림).
//!                                     이름이 같은 fixed · slide 줄은 한 물체로 합친다(틀의 다섯 판, 손잡이의 막대와 다리).
//!                                     이름의 첫 점 앞이 같은 slide 물체는 함께 움직인다(drawer 와 drawer.handle: 따로 보이는 물체 둘, 미닫이 하나)
//! desk x0 x1 y0 y1                    책상 사각형(m, 기본 DESK_RECT: 팔 뒤 0.6 m · 앞 1.1 m)
//! path grid | ring | around | still [x y]  훑기 경로(기본 grid): grid = 앞 책상 격자, ring = 어깨 회전 끝에서 끝까지 한 바퀴,
//!                                      around = 받침 둘레 360°(뒤쪽은 팔을 받침 위로 넘겨, `crate::around`), still = 책상 점 (x, y)를 내려다보는 자세 한 곳(없으면 시작 자세)
//! hold <n>                             경로 자세마다 n 장씩 머묾(가만히 선 카메라)
//! move <장> <폴더 이름> x y yaw          그 장부터 물체를 (x, y, 방향 rad)으로 옮겨 놓음(손 없이 순간 이동)
//! hand <장> x y z                      사람 손(코드로 만든 팔뚝 + 손바닥, [`hand_mesh`]) 손바닥 끝의 길목 점(m): 길목 사이는 곧게,
//!                                      첫 길목 전 · 끝 길목 뒤에는 화면에 없음
//! carry <폴더 이름> <집는 장> <놓는 장> x y yaw
//!                                      손이 그 물체를 집어(손바닥 아래에 매달려 함께 움직임) 놓는 장에 (x, y, 방향)으로 놓음.
//!                                      여러 줄이면 차례로(두 물체 바꿔 놓기, 화면 밖에 둔 물체를 들여와 새로 놓기)
//! person x y                           사람이 선 곳(팔뚝이 이쪽으로 뻗음, 기본 0.9 0)
//! remove <장> <폴더 이름>                그 장부터 물체가 없음(손 없이 사라짐)
//! shift <장> dx dy                     그 장부터 모든 물체가 (dx, dy)(m) 밀림(책상이 통째로 밀림)
//! light <장> <밝기>                     그 장부터 사진 밝기 × 밝기(깊이 모델도 이 사진을 봄)
//! ```
//! 장 번호는 첫 훑기의 장(0 부터, 스트림 시각 = 장 × 0.1 s).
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
    /// 물리 충돌 모양을 직접 준 볼록 조각(세계, m). 비면 메쉬를 볼록 분해한다(phys::hull_pieces)
    pub parts: Vec<Vec<V3>>,
    /// 책상 위에서 어떻게 움직이나
    pub joint: Joint,
}

/// 물체가 움직이는 법
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Joint {
    /// 책상에 놓여 어디로든(mesh · box · cyl · cup)
    #[default]
    Free,
    /// 책상에 붙음(fixed)
    Fixed,
    /// 곧은 길 하나(slide)
    Slide(Slide),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Slide {
    /// 함께 움직이는 몸체 이름: 물체 이름의 첫 점 앞
    pub body: String,
    /// 움직이는 방향(세계, 길이 1)
    pub axis: V3,
    /// 놓인 자리에서 이만큼까지(m)
    pub range: f64,
    /// 마찰(N)
    pub friction: f64,
    /// 용수철(N/m): 놓인 자리로 되돌린다
    pub spring: f64,
}

struct Texture {
    w: usize,
    h: usize,
    rgb: Vec<u8>,
}


pub struct Scene {
    pub q0: [f64; 6],
    pub objs: Vec<MeshObj>,
    /// 훑기 경로: "grid"(앞 책상 격자) · "ring"(어깨 회전 끝에서 끝까지 한 바퀴) · "around"(받침 둘레 360°)
    pub path: String,
    /// 책상 사각형 [x0, x1, y0, y1](m)
    pub desk: [f64; 4],
    /// still 경로가 바라보는 책상 점(x, y). 없으면 시작 자세 그대로
    pub look: Option<[f64; 2]>,
    /// 경로 자세마다 머무는 장 수(1 = 머물지 않음)
    pub hold: usize,
    /// 물체 옮김 · 사람 손 대본
    pub script: Script,
    /// 책상 색(RGB 0–255): 있으면 그 색 한 가지(실물 흰 책상), 없으면 나뭇결
    pub desk_rgb: Option<[u8; 3]>,
    /// 팔 출력 부품 색(RGB 0–255): 없으면 노랑. 서보는 언제나 검정
    pub arm_rgb: Option<[u8; 3]>,
}

/// 물체를 옮겨 놓음: frame 장부터 물체 obj 를 at = (x, y, 방향 rad)에
#[derive(Clone, Debug)]
pub struct Move {
    pub frame: usize,
    pub obj: usize,
    pub at: [f64; 3],
}

/// 장면 대본(장 번호는 첫 훑기의 장)
#[derive(Clone, Debug, Default)]
pub struct Script {
    /// 순간 이동
    pub moves: Vec<Move>,
    /// 손바닥 끝 길목(장, 세계 점), 장 순
    pub hand: Vec<(usize, V3)>,
    /// 손이 나르는 물체: (물체, 집는 장, 놓는 장, 놓을 자리 x y 방향), 대본 차례(여러 번 · 여러 물체: 바꿔 놓기 · 화면 밖에서 들여옴)
    pub carry: Vec<(usize, usize, usize, [f64; 3])>,
    /// 사람이 선 곳(x, y)
    pub person: [f64; 2],
    /// 사라지는 물체: (장, 물체)
    pub removes: Vec<(usize, usize)>,
    /// 모든 물체 밀림: (장, dx, dy)
    pub shifts: Vec<(usize, f64, f64)>,
    /// 사진 밝기: (장, 배)
    pub lights: Vec<(usize, f64)>,
}

impl Script {
    pub fn is_empty(&self) -> bool {
        self.moves.is_empty() && self.hand.is_empty() && self.carry.is_empty() && self.removes.is_empty() && self.shifts.is_empty() && self.lights.is_empty()
    }

    /// 그 장에 물체 i 가 이미 사라졌나
    pub fn removed(&self, i: usize, k: usize) -> bool {
        self.removes.iter().any(|r| r.1 == i && r.0 <= k)
    }

    /// 그 장까지 쌓인 모든 물체 밀림(dx, dy)
    pub fn shift_at(&self, k: usize) -> [f64; 2] {
        self.shifts.iter().filter(|s| s.0 <= k).fold([0.0; 2], |a, s| [a[0] + s.1, a[1] + s.2])
    }

    /// 그 장의 사진 밝기(마지막 light 줄, 없으면 1)
    pub fn gain_at(&self, k: usize) -> f64 {
        self.lights.iter().filter(|l| l.0 <= k).max_by_key(|l| l.0).map_or(1.0, |l| l.1)
    }

    /// 그 장의 손바닥 끝(길목 사이 곧게). 첫 길목 전 · 끝 길목 뒤는 None
    pub fn hand_at(&self, k: usize) -> Option<V3> {
        let (f, l) = (self.hand.first()?, self.hand.last()?);
        if k < f.0 || k > l.0 {
            return None;
        }
        let i = self.hand.iter().rposition(|h| h.0 <= k)?;
        let (a, b) = (self.hand[i], self.hand.get(i + 1).copied().unwrap_or(self.hand[i]));
        let s = if b.0 > a.0 { (k - a.0) as f64 / (b.0 - a.0) as f64 } else { 0.0 };
        Some(std::array::from_fn(|j| a.1[j] + s * (b.1[j] - a.1[j])))
    }

    /// 그 장에 물체 i 가 놓인 자리(x, y, 방향): 마지막으로 옮긴 곳, 손이 놓은 뒤면 놓은 곳. 옮기지 않았으면 None
    pub fn placed(&self, i: usize, k: usize) -> Option<[f64; 3]> {
        let mv = self.moves.iter().filter(|m| m.obj == i && m.frame <= k).max_by_key(|m| m.frame).map(|m| (m.frame, m.at));
        let put = self.carry.iter().filter(|c| c.0 == i && c.2 <= k).max_by_key(|c| c.2).map(|c| (c.2, c.3));
        match (mv, put) {
            (Some(a), Some(b)) => Some(if a.0 > b.0 { a.1 } else { b.1 }),
            (a, b) => a.or(b).map(|x| x.1),
        }
    }

    /// 손이 그 장에 물체를 들고 있나(집는 장 ≤ 장 < 놓는 장): 그 물체
    pub fn held(&self, k: usize) -> Option<usize> {
        self.carry.iter().find(|c| (c.1..c.2).contains(&k)).map(|c| c.0)
    }
}

/// 물체 없는 책상 장면(쉬는 자세에서 시작, 격자 훑기): 장면 파일 줄이 없을 때의 값
pub fn empty_scene() -> Scene {
    Scene { q0: REST_Q, objs: vec![], path: "grid".into(), desk: DESK_RECT, look: None, hold: 1, script: Script { person: [0.9, 0.0], ..Default::default() }, desk_rgb: None, arm_rgb: None }
}

pub fn load_scene(path: &Path) -> Result<Scene, String> {
    let t = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let base = path.parent().unwrap_or(Path::new("."));
    let mut assets = base.to_path_buf();
    let mut s = empty_scene();
    // 물체 이름으로 적은 대본 줄(물체를 다 읽은 뒤 번호로): (장, 이름, x, y, 방향) · (이름, 집는 장, 놓는 장, x, y, 방향)
    let (mut moves, mut carry, mut removes) = (vec![], vec![], vec![]);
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
            Some("path") => {
                s.path = w.get(1).ok_or("path 에 이름 없음")?.to_string();
                if w.len() >= 4 {
                    s.look = Some([num(2)?, num(3)?]);
                }
            }
            Some("desk") => s.desk = [num(1)?, num(2)?, num(3)?, num(4)?],
            Some("desk_color") => s.desk_rgb = Some([num(1)? as u8, num(2)? as u8, num(3)? as u8]),
            Some("arm_color") => s.arm_rgb = Some([num(1)? as u8, num(2)? as u8, num(3)? as u8]),
            Some("hold") => s.hold = (num(1)? as usize).max(1),
            Some("move") => moves.push((num(1)? as usize, w.get(2).ok_or("move 에 물체 이름 없음")?.to_string(), num(3)?, num(4)?, num(5)?)),
            Some("hand") => s.script.hand.push((num(1)? as usize, [num(2)?, num(3)?, num(4)?])),
            Some("carry") => carry.push((w.get(1).ok_or("carry 에 물체 이름 없음")?.to_string(), num(2)? as usize, num(3)? as usize, num(4)?, num(5)?, num(6)?)),
            Some("person") => s.script.person = [num(1)?, num(2)?],
            Some("remove") => removes.push((num(1)? as usize, w.get(2).ok_or("remove 에 물체 이름 없음")?.to_string())),
            Some("shift") => s.script.shifts.push((num(1)? as usize, num(2)?, num(3)?)),
            Some("light") => s.script.lights.push((num(1)? as usize, num(2)?)),
            Some("mesh") => {
                let name = w.get(1).ok_or("mesh 에 이름 없음")?.to_string();
                let scale = if w.len() > 5 { num(5)? } else { 1.0 };
                let z = if w.len() > 6 { num(6)? } else { 0.0 };
                todo.push(Todo::Mesh(assets.join(&name), name, [num(2)?, num(3)?, num(4)?, scale, z]));
            }
            Some("cyl") => {
                let c = |i: usize| num(i).map(|v| v.clamp(0.0, 255.0) as u8);
                let z = if w.len() > 10 { num(10)? } else { 0.0 };
                let name = w.get(11).map_or("cylinder", |v| v).to_string();
                todo.push(Todo::Cyl([num(1)?, num(2)?, num(3)?, num(4)?, num(5)?, num(6)?, z], [c(7)?, c(8)?, c(9)?], name));
            }
            Some("cup") => {
                // cup x y 지름 높이 벽 r g b [z] [이름]
                let c = |i: usize| num(i).map(|v| v.clamp(0.0, 255.0) as u8);
                let z = if w.len() > 9 { num(9)? } else { 0.0 };
                let name = w.get(10).map_or("cup", |v| v).to_string();
                todo.push(Todo::Cup([num(1)?, num(2)?, num(3)?, num(4)?, num(5)?, z], [c(6)?, c(7)?, c(8)?], name));
            }
            Some("box") => {
                let c = |i: usize| num(i).map(|v| v.clamp(0.0, 255.0) as u8);
                let z = if w.len() > 10 { num(10)? } else { 0.0 };
                // 11 번째 낱말 = 이름(재질 낱말이 물리 무게 · 무름을 정한다: phys::DENSITY, phys::SOFT)
                let name = w.get(11).map_or("box", |v| v).to_string();
                todo.push(Todo::Box([num(1)?, num(2)?, num(3)?, num(4)?, num(5)?, num(6)?, z], [c(7)?, c(8)?, c(9)?], name));
            }
            Some(kind @ ("fixed" | "slide")) => {
                let c = |i: usize| num(i).map(|v| v.clamp(0.0, 255.0) as u8);
                let bad = |why: &str| format!("{}: {why}: {line}", path.display());
                let (z, name, joint) = if kind == "fixed" {
                    (if w.len() > 10 { num(10)? } else { 0.0 }, w.get(11).map_or("fixed", |v| v).to_string(), Joint::Fixed)
                } else {
                    let name = w.get(11).ok_or(bad("slide 에 이름 없음"))?.to_string();
                    let (axis, range, friction, spring) = ([num(12)?, num(13)?, num(14)?], num(15)?, num(16)?, num(17)?);
                    if !(kin::norm(axis) > 1e-9 && range > 0.0 && friction >= 0.0 && spring >= 0.0) {
                        return Err(bad("slide 의 축 · 범위는 0 보다 크고 마찰 · 용수철은 0 이상"));
                    }
                    let body = name.split('.').next().unwrap_or(&name).to_string();
                    (num(10)?, name, Joint::Slide(Slide { body, axis: kin::unit(axis), range, friction, spring }))
                };
                let b = ([num(1)?, num(2)?, num(3)?, num(4)?, num(5)?, num(6)?, z], [c(7)?, c(8)?, c(9)?]);
                // 함께 움직이는 것은 미닫이 값이 같아야 한다
                if let Joint::Slide(s) = &joint {
                    if todo.iter().any(|t| matches!(t, Todo::Boxes(_, _, Joint::Slide(o)) if o.body == s.body && o != s)) {
                        return Err(bad("함께 움직이는 slide 줄의 축 · 범위 · 마찰 · 용수철이 다름"));
                    }
                }
                match todo.iter_mut().find_map(|t| match t { Todo::Boxes(v, n, j) if *n == name && *j == joint => Some(v), _ => None }) {
                    Some(v) => v.push(b),
                    None => todo.push(Todo::Boxes(vec![b], name, joint)),
                }
            }
            _ => {}
        }
    }
    // 물체 OBJ 는 따로따로 읽는다(스레드 하나씩)
    let got: Vec<Result<MeshObj, String>> = std::thread::scope(|sc| {
        let hs: Vec<_> = todo
            .iter()
            .map(|t| {
                sc.spawn(move || match t {
                    Todo::Mesh(d, n, [x, y, yaw, k, z]) => load_mesh(d, n, *x, *y, *yaw, *k, *z),
                    Todo::Box(g, col, name) => Ok(box_mesh(*g, *col, name)),
                    Todo::Boxes(b, name, joint) => Ok(boxes_mesh(b, name, joint)),
                    Todo::Cyl(g, col, name) => Ok(cyl_mesh(*g, *col, name)),
                    Todo::Cup(g, col, name) => Ok(cup_mesh(*g, *col, name)),
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("물체 읽기 실패".into()))).collect()
    });
    for o in got {
        s.objs.push(o?);
    }
    let find = |n: &str| s.objs.iter().position(|o| o.name == n).ok_or(format!("{}: 대본의 물체 {n} 가 장면에 없음", path.display()));
    let moves: Vec<Move> = moves.into_iter().map(|(f, n, x, y, yaw)| Ok(Move { frame: f, obj: find(&n)?, at: [x, y, yaw] })).collect::<Result<_, String>>()?;
    let carry = carry.into_iter().map(|(n, a, b, x, y, yaw)| find(&n).map(|i| (i, a, b, [x, y, yaw]))).collect::<Result<Vec<_>, _>>()?;
    let removes: Vec<(usize, usize)> = removes.into_iter().map(|(f, n)| find(&n).map(|i| (f, i))).collect::<Result<_, String>>()?;
    (s.script.moves, s.script.carry, s.script.removes) = (moves, carry, removes);
    s.script.hand.sort_by_key(|h| h.0);
    Ok(s)
}

/// `<폴더>/meshes/model.obj` + mtl 의 map_Kd(없으면 materials/textures/texture.png)
/// 장면 파일의 물체 줄: 메쉬 폴더(폴더, 이름, [x, y, 방향, 배율, z]) · 한 색 상자([x, y, 방향, lx, ly, lz, z], 색)
enum Todo {
    Mesh(PathBuf, String, [f64; 5]),
    Box([f64; 7], [u8; 3], String),
    /// fixed · slide: 이름이 같은 줄의 상자들
    Boxes(Vec<([f64; 7], [u8; 3])>, String, Joint),
    Cyl([f64; 7], [u8; 3], String),
    Cup([f64; 6], [u8; 3], String),
}

/// 한 색 선 컵(속 빈 원통, 위가 열림, 바닥 두께 = 벽 두께): 뒤집힌 병뚜껑 · 컵. [x, y, 바깥 지름, 높이, 벽 두께, z].
/// 물리 모양은 벽 조각 N 개와 바닥판(볼록 조각을 직접 줌): 얇은 벽은 볼록 분해 격자(2 mm)로는 속이 메워진다
fn cup_mesh([x, y, d, hei, wall, z]: [f64; 6], col: [u8; 3], name: &str) -> MeshObj {
    const N: usize = 24;
    let z0 = kin::DESK_Z + z;
    let (ro, ri) = (0.5 * d, (0.5 * d - wall).max(0.0005));
    let at = |r: f64, k: usize, h: f64| -> V3 {
        let t = std::f64::consts::TAU * k as f64 / N as f64;
        [x + r * t.cos(), y + r * t.sin(), z0 + h]
    };
    let mut tris = vec![];
    let mut quad = |a: V3, b: V3, c: V3, e: V3| {
        tris.push(([a, b, c], [[0.5f32; 2]; 3]));
        tris.push(([a, c, e], [[0.5f32; 2]; 3]));
    };
    let mut parts = vec![];
    for k in 0..N {
        let k1 = (k + 1) % N;
        quad(at(ro, k, 0.0), at(ro, k1, 0.0), at(ro, k1, hei), at(ro, k, hei));
        quad(at(ri, k1, wall), at(ri, k, wall), at(ri, k, hei), at(ri, k1, hei));
        quad(at(ro, k, hei), at(ro, k1, hei), at(ri, k1, hei), at(ri, k, hei));
        quad(at(ri, k, wall), at(ri, k1, wall), [x, y, z0 + wall], [x, y, z0 + wall]);
        quad(at(ro, k1, 0.0), at(ro, k, 0.0), [x, y, z0], [x, y, z0]);
        parts.push(vec![at(ro, k, 0.0), at(ro, k1, 0.0), at(ri, k, 0.0), at(ri, k1, 0.0), at(ro, k, hei), at(ro, k1, hei), at(ri, k, hei), at(ri, k1, hei)]);
    }
    parts.push((0..N).flat_map(|k| [at(ri, k, 0.0), at(ri, k, wall)]).collect());
    let tex = std::sync::Arc::new(std::sync::OnceLock::new());
    let _ = tex.set(Ok(Texture { w: 1, h: 1, rgb: col.to_vec() }));
    MeshObj { name: name.into(), center: [x, y, z0 + 0.5 * hei], extent: [d, d, hei], dir: PathBuf::new(), scale: 1.0, yaw: 0.0, off: [x, y, z0], tris, tex_path: PathBuf::new(), tex, parts, joint: Joint::Free }
}

/// 한 색 누운 타원 원통(축 = 가로 yaw 방향, 길이 len, 단면 폭 wid · 높이 hei, 바닥을 책상 위 z 에): 누운 폼 원통 · 캔
fn cyl_mesh([x, y, yaw, len, wid, hei, z]: [f64; 7], col: [u8; 3], name: &str) -> MeshObj {
    const N: usize = 24;
    let (c, s) = (yaw.cos(), yaw.sin());
    let z0 = kin::DESK_Z + z;
    let zc = z0 + 0.5 * hei;
    let v = |end: usize, k: usize| -> V3 {
        let t = std::f64::consts::TAU * k as f64 / N as f64;
        let (a, b, h) = (if end == 0 { -0.5 } else { 0.5 } * len, 0.5 * wid * t.cos(), 0.5 * hei * t.sin());
        [x + c * a - s * b, y + s * a + c * b, zc + h]
    };
    let ctr = [x, y, zc];
    let cap = |end: usize| -> V3 { kin::add(ctr, kin::scale([c, s, 0.0], if end == 0 { -0.5 } else { 0.5 } * len)) };
    let mut tris = vec![];
    // 바깥을 향하게 감기(세 점의 법선이 중심 반대쪽)
    let mut push = |p: [V3; 3]| {
        let n = kin::cross(kin::sub(p[1], p[0]), kin::sub(p[2], p[0]));
        let m = kin::scale(kin::add(kin::add(p[0], p[1]), p[2]), 1.0 / 3.0);
        let q = if kin::dot(n, kin::sub(m, ctr)) >= 0.0 { p } else { [p[0], p[2], p[1]] };
        tris.push((q, [[0.5f32; 2]; 3]));
    };
    for k in 0..N {
        let k1 = (k + 1) % N;
        push([v(0, k), v(1, k), v(1, k1)]);
        push([v(0, k), v(1, k1), v(0, k1)]);
        push([cap(0), v(0, k), v(0, k1)]);
        push([cap(1), v(1, k), v(1, k1)]);
    }
    let tex = std::sync::Arc::new(std::sync::OnceLock::new());
    let _ = tex.set(Ok(Texture { w: 1, h: 1, rgb: col.to_vec() }));
    let ex = [len * c.abs() + wid * s.abs(), len * s.abs() + wid * c.abs(), hei];
    MeshObj { name: name.into(), center: [x, y, zc], extent: ex, dir: PathBuf::new(), scale: 1.0, yaw, off: [x, y, z0], tris, tex_path: PathBuf::new(), tex, parts: vec![], joint: Joint::Free }
}

/// 한 색 직육면체(바닥을 책상 위 z 에, 가로 중심 (x, y), z 축 회전 yaw): 폰 · 종이 · 펜처럼 납작하거나 가는 물체
fn box_mesh([x, y, yaw, lx, ly, lz, z]: [f64; 7], col: [u8; 3], name: &str) -> MeshObj {
    let (c, s) = (yaw.cos(), yaw.sin());
    let z0 = kin::DESK_Z + z;
    let v = |i: usize| -> V3 {
        let (a, b, h) = (if i & 1 == 0 { -0.5 } else { 0.5 } * lx, if i & 2 == 0 { -0.5 } else { 0.5 } * ly, if i & 4 == 0 { 0.0 } else { lz });
        [x + c * a - s * b, y + s * a + c * b, z0 + h]
    };
    // 면마다 두 삼각형, 바깥이 앞(정책은 면의 방향을 본다). 꼭짓점 번호: 비트 0 = x, 1 = y, 2 = z
    const FACES: [[usize; 4]; 6] = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
    let tris = FACES.iter().flat_map(|f| [([v(f[0]), v(f[1]), v(f[2])], [[0.5f32; 2]; 3]), ([v(f[0]), v(f[2]), v(f[3])], [[0.5f32; 2]; 3])]).collect();
    let tex = std::sync::Arc::new(std::sync::OnceLock::new());
    let _ = tex.set(Ok(Texture { w: 1, h: 1, rgb: col.to_vec() }));
    let ex = [lx * c.abs() + ly * s.abs(), lx * s.abs() + ly * c.abs(), lz];
    MeshObj { name: name.into(), center: [x, y, z0 + 0.5 * lz], extent: ex, dir: PathBuf::new(), scale: 1.0, yaw, off: [x, y, z0], tris, tex_path: PathBuf::new(), tex, parts: vec![], joint: Joint::Free }
}

/// 상자 여럿을 한 물체로(fixed · slide): 물리 조각은 상자 그대로(볼록 분해의 2 mm 칸은 좁은 틈을 메운다), 색은 상자마다 텍스처 한 칸
fn boxes_mesh(boxes: &[([f64; 7], [u8; 3])], name: &str, joint: &Joint) -> MeshObj {
    let one: Vec<MeshObj> = boxes.iter().map(|(g, col)| box_mesh(*g, *col, name)).collect();
    let n = one.len();
    let parts = one.iter().map(|o| { let mut p: Vec<V3> = o.vertices().collect(); p.sort_by(|a, b| a.partial_cmp(b).unwrap()); p.dedup(); p }).collect();
    let tris = one.iter().enumerate().flat_map(|(k, o)| o.triangles().map(move |t| (*t, [[(k as f32 + 0.5) / n as f32, 0.5]; 3]))).collect();
    let (lo, hi): (V3, V3) = (std::array::from_fn(|k| one.iter().map(|o| o.center[k] - 0.5 * o.extent[k]).fold(f64::INFINITY, f64::min)), std::array::from_fn(|k| one.iter().map(|o| o.center[k] + 0.5 * o.extent[k]).fold(f64::NEG_INFINITY, f64::max)));
    let tex = std::sync::Arc::new(std::sync::OnceLock::new());
    let _ = tex.set(Ok(Texture { w: n, h: 1, rgb: boxes.iter().flat_map(|b| b.1).collect() }));
    MeshObj { center: kin::scale(kin::add(lo, hi), 0.5), extent: kin::sub(hi, lo), tris, tex, parts, joint: joint.clone(), ..box_mesh(boxes[0].0, boxes[0].1, name) }
}

fn load_mesh(dir: &Path, name: &str, x: f64, y: f64, yaw: f64, scale: f64, z: f64) -> Result<MeshObj, String> {
    let mut objp = dir.join("meshes").join("model.obj");
    if !objp.is_file() {
        // 장면의 assets 폴더에 없으면 저장소들의 data/sim/gso(실행 파일 · 작업 폴더의 저장소, git worktree 면 본 저장소)
        let folder = dir.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
        let rel = Path::new("data").join("sim").join("gso").join(&folder).join("meshes").join("model.obj");
        objp = kin::find_data(&rel).map_err(|e| format!("{} missing, and {e}", objp.display()))?;
    }
    let dir = objp.parent().and_then(Path::parent).unwrap_or(dir);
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
    let off = [x - 0.5 * (lo[0] + hi[0]), y - 0.5 * (lo[1] + hi[1]), kin::DESK_Z + z - lo[2]];
    let wv = |i: usize| -> V3 { kin::add(rv[i], off) };
    let tris: Vec<([V3; 3], [[f32; 2]; 3])> = tri_ix
        .iter()
        .map(|ix| {
            let uv = ix.map(|(_, t)| t.and_then(|t| vts.get(t).copied()).unwrap_or([0.0, 0.0]));
            (ix.map(|(v, _)| wv(v)), uv)
        })
        .collect();
    let center = [x, y, kin::DESK_Z + z + 0.5 * (hi[2] - lo[2])];
    let extent = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    Ok(MeshObj { name: name.to_string(), center, extent, dir: dir.to_path_buf(), scale, yaw, off, tris, tex_path: texp, tex: Default::default(), parts: vec![], joint: Joint::Free })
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

/// 기본 책상 사각형 [x0, x1, y0, y1](m), 높이 kin::DESK_Z(장면 `desk` 줄이 바꾼다)
/// 쉬는 자세(rad): 관절 범위 안, 패드가 책상 위로 떠 있는 접힌 자세. 장면 파일의 `q` 줄이 없을 때와 기억만으로 계획할 때
pub const REST_Q: [f64; 6] = [0.0, -1.72, 1.60, 1.20, 0.0, -0.164];
/// 보기 · 집기 IK 의 접힌 씨앗(어깨 들기 · 팔꿈치 · 손목 굽힘, rad): 쉬는 자세와 따로 둔다(쉬는 자세를 바꿔도 훑기 보기 자세가 그대로)
pub const IK_SEED: [f64; 3] = [-1.79, 1.674, 1.14];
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
        let [x0, x1, y0, y1] = scene.desk;
        let d = [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]];
        let mut tris = vec![];
        let t = |v: [V3; 3], uv: [[f32; 2]; 3], mat: i32| gpu::Tri { v, uv, mat, pad: 0 };
        // 책상: 나뭇결(재질 0) 또는 한 가지 색(desk_color: 물체 뒤 텍스처 칸 하나, 움직이지 않음)
        let n_obj = scene.objs.len();
        let desk_mat = if scene.desk_rgb.is_some() { 1 + n_obj as i32 } else { 0 };
        tris.push(t([d[0], d[1], d[2]], [[0.0; 2]; 3], desk_mat));
        tris.push(t([d[0], d[2], d[3]], [[0.0; 2]; 3], desk_mat));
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
        let mut r = gpu::Raster::new(self.w, self.h, &tris, n_obj + scene.desk_rgb.is_some() as usize)?;
        for (i, o) in scene.objs.iter().enumerate() {
            let t = o.texture()?;
            r.texture(i, &gpu::Texture { w: t.w, h: t.h, rgb: &t.rgb })?;
        }
        if let Some(c) = scene.desk_rgb {
            r.texture(n_obj, &gpu::Texture { w: 1, h: 1, rgb: &c })?;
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
        let (cam, intr) = (robot.camera(q), robot.intrinsics(self.w, self.h));
        self.submit_from(robot, scene, q, objs, &cam, &intr);
    }

    /// submit_objs 와 같고, 카메라만 손목 대신 cam(MuJoCo 틀: x 오른쪽, y 위, z 뒤) · intr 로(밖에서 보는 고정 카메라, `crate::drive`)
    pub fn submit_from(&mut self, robot: &Robot, scene: &Scene, q: &[f64; 6], objs: &[Option<[f64; 12]>], cam: &Pose, intr: &kin::Intr) {
        assert!(self.pending.len() < 2, "받지 않은 장이 둘");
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
            cols.push(if name.starts_with("sts3215") { [0.1, 0.1, 0.1] } else { scene.arm_rgb.map_or([1.0, 0.82, 0.12], |c| c.map(|x| x as f32 / 255.0)) });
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
    let p = match scene.path.as_str() {
        "ring" => ring(robot, scene, 6),
        "around" => crate::around::path(robot, scene, 6),
        // 가만히 선 카메라: 실물처럼 쉬는 자세에서 그 자세로 다가온 뒤(한 장씩) 마지막 자세에서 hold 장
        "still" => {
            let mut ap = match scene.look {
                Some(l) => crate::around::safe_path(robot, scene, &[("front", [l[0], l[1], kin::DESK_Z])], &STILL_VIEW, 1),
                None => vec![scene.q0],
            };
            let last = ap.pop().unwrap_or(scene.q0);
            ap.extend(std::iter::repeat_n(last, scene.hold));
            return ap;
        }
        _ => sweep(robot, scene, 8),
    };
    p.into_iter().flat_map(|q| std::iter::repeat_n(q, scene.hold)).collect()
}

/// 사람 손(팔뚝 + 손바닥) 메쉬: 손바닥 끝이 원점, 팔뚝은 +x 로 뻗으며 올라감(사람 쪽). 살색 질감(마디 무늬).
/// 그릴 때 [`hand_pose`] 로 놓는다. 손바닥 0.10 × 0.09 × 0.03 m, 팔뚝 0.32 m 를 0.12 m 올라가는 0.07 × 0.06 m 막대
pub fn hand_mesh() -> MeshObj {
    // 육면체 하나: 아래 네 점 · 위 네 점(각 x0 쪽 둘, x1 쪽 둘) → 삼각형 12 개
    fn hexa(out: &mut Vec<([V3; 3], [[f32; 2]; 3])>, x0: f64, x1: f64, hw: f64, z0: [f64; 2], z1: [f64; 2]) {
        let p = |x: f64, y: f64, top: bool| -> V3 {
            let zz = if x == x0 { z0 } else { z1 };
            [x, y, if top { zz[1] } else { zz[0] }]
        };
        let c = |x: f64, y: f64, t: bool| p(x, y, t);
        let quads = [
            [c(x0, -hw, true), c(x1, -hw, true), c(x1, hw, true), c(x0, hw, true)],
            [c(x0, -hw, false), c(x0, hw, false), c(x1, hw, false), c(x1, -hw, false)],
            [c(x0, -hw, false), c(x1, -hw, false), c(x1, -hw, true), c(x0, -hw, true)],
            [c(x0, hw, false), c(x0, hw, true), c(x1, hw, true), c(x1, hw, false)],
            [c(x0, -hw, false), c(x0, -hw, true), c(x0, hw, true), c(x0, hw, false)],
            [c(x1, -hw, false), c(x1, hw, false), c(x1, hw, true), c(x1, -hw, true)],
        ];
        let uv = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        for q in quads {
            out.push(([q[0], q[1], q[2]], [uv[0], uv[1], uv[2]]));
            out.push(([q[0], q[2], q[3]], [uv[0], uv[2], uv[3]]));
        }
    }
    let mut tris = vec![];
    hexa(&mut tris, 0.0, 0.10, 0.045, [0.0, 0.03], [0.0, 0.03]);
    hexa(&mut tris, 0.09, 0.41, 0.035, [0.0, 0.06], [0.12, 0.18]);
    // 살색에 손금 · 마디처럼 어두운 줄(분할 · 깊이 모델이 맨 색 면보다 물체처럼 보게)
    let (w, h) = (32usize, 32usize);
    let rgb: Vec<u8> = (0..w * h)
        .flat_map(|i| {
            let (x, y) = (i % w, i / w);
            let d = if x % 8 == 0 || (y % 11 == 0 && x > 4) { 0.82 } else { 1.0 };
            [(224.0 * d) as u8, (172.0 * d) as u8, (140.0 * d) as u8]
        })
        .collect();
    let tex = std::sync::Arc::new(std::sync::OnceLock::new());
    let _ = tex.set(Ok(Texture { w, h, rgb }));
    MeshObj { name: "hand".into(), center: [0.2, 0.0, 0.09], extent: [0.41, 0.09, 0.18], dir: PathBuf::new(), scale: 1.0, yaw: 0.0, off: [0.0; 3], tris, tex_path: PathBuf::new(), tex, parts: vec![], joint: Joint::Free }
}

/// 손 메쉬 놓기(그리기 변환, R 9 · p 3): 손바닥 끝을 tip 에, 팔뚝을 사람 쪽(person)으로. None 이면 책상 아래(안 보임)
pub fn hand_pose(tip: Option<V3>, person: [f64; 2]) -> [f64; 12] {
    let Some(t) = tip else { return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -2.0] };
    let a = (person[1] - t[1]).atan2(person[0] - t[0]);
    let (c, s) = (a.cos(), a.sin());
    [c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0, t[0], t[1], t[2]]
}

/// 물체 o 를 처음 놓인 자리에서 가운데가 c(세계)로, z 축으로 dyaw 만큼 돌려 옮기는 그리기 변환
pub fn obj_pose(o: &MeshObj, c: V3, dyaw: f64) -> [f64; 12] {
    let (cs, sn) = (dyaw.cos(), dyaw.sin());
    // v' = R (v − c0) + c
    let r = [[cs, -sn, 0.0], [sn, cs, 0.0], [0.0, 0.0, 1.0]];
    let rc = kin::mv(&r, o.center);
    [cs, -sn, 0.0, sn, cs, 0.0, 0.0, 0.0, 1.0, c[0] - rc[0], c[1] - rc[1], c[2] - rc[2]]
}

/// 한 바퀴 훑기의 카메라 (책상 점 위 높이, 베이스 쪽 물러섬)(m) 후보, 앞에서부터: 키 큰 물체(0.2 m 남짓) 위로 지나며 비스듬히 내려다본다.
/// 물체에 가까운 후보는 건너뛰고 다음(더 높은) 후보로
pub(crate) const RING_VIEW: [(f64, f64); 14] = [
    (0.32, 0.12), (0.30, 0.10), (0.34, 0.14), (0.28, 0.08), (0.26, 0.06), (0.38, 0.14), (0.42, 0.16), (0.46, 0.18),
    (0.36, 0.20), (0.40, 0.22), (0.30, 0.18), (0.44, 0.24), (0.34, 0.02), (0.40, 0.06),
];

/// 카메라가 물체 표면에서 떨어져야 하는 거리(m)
const CLEAR: f64 = 0.06;

/// 카메라가 책상을 내려다보고, 모든 물체 상자 밖이고 표면(메쉬 꼭짓점)에서 CLEAR 넘게 떨어졌나(실물 팔이 부딪히지 않고 갈 수 있는 자세)
pub(crate) fn clear(robot: &Robot, scene: &Scene, q: &[f64; 6]) -> bool {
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
    let targets: Vec<(&'static str, V3)> = targets.into_iter().map(|t| ("front", t)).collect();
    crate::around::safe_path(robot, scene, &targets, &RING_VIEW, steps)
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
    let targets: Vec<(&'static str, V3)> = targets.into_iter().map(|t| ("front", t)).collect();
    crate::around::safe_path(robot, scene, &targets, &GRID_VIEW, steps)
}

/// 가만히 선 카메라(still)의 (높이, 물러섬)(m) 후보: 책상 0.45 × 0.35 m 쯤을 한 화면에
const STILL_VIEW: [(f64, f64); 4] = [(0.50, 0.16), (0.46, 0.14), (0.54, 0.18), (0.42, 0.12)];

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
    /// 놓인 자리의 면과 볼록 조각을 그대로 준 물체(지도의 메시)
    pub fn solid(name: &str, tris: Vec<[V3; 3]>, parts: Vec<Vec<V3>>) -> MeshObj {
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        tris.iter().flatten().for_each(|p| (0..3).for_each(|k| (lo[k], hi[k]) = (lo[k].min(p[k]), hi[k].max(p[k]))));
        let tex = std::sync::Arc::new(std::sync::OnceLock::new());
        let _ = tex.set(Ok(Texture { w: 1, h: 1, rgb: vec![230, 230, 225] }));
        let tris = tris.into_iter().map(|t| (t, [[0.5f32; 2]; 3])).collect();
        MeshObj { name: name.into(), center: std::array::from_fn(|k| 0.5 * (lo[k] + hi[k])), extent: std::array::from_fn(|k| hi[k] - lo[k]), dir: PathBuf::new(), scale: 1.0, yaw: 0.0, off: [0.0; 3], tris, tex_path: PathBuf::new(), tex, parts, joint: Joint::Free }
    }

    fn texture(&self) -> Result<&Texture, String> {
        self.tex.get_or_init(|| read_texture(&self.tex_path)).as_ref().map_err(|e| e.clone())
    }

    /// 꼭짓점(세계, m)
    pub fn vertices(&self) -> impl Iterator<Item = V3> + '_ {
        self.tris.iter().flat_map(|(v, _)| v.iter().copied())
    }

    /// 삼각형(세계, m)
    pub fn triangles(&self) -> impl Iterator<Item = &[V3; 3]> + '_ {
        self.tris.iter().map(|(v, _)| v)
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

#[cfg(test)]
mod tests {
    use super::*;

    fn text(t: &str) -> Result<Scene, String> {
        let p = std::env::temp_dir().join(format!("pam_slide_{}_{:x}.txt", std::process::id(), t.len()));
        std::fs::write(&p, t).unwrap();
        let s = load_scene(&p);
        let _ = std::fs::remove_file(&p);
        s
    }

    /// 틀 · 서랍 · 손잡이가 따로 보이고, 면은 바깥이 앞이고, 계획기가 보는 틀의 속은 비어 있다
    #[test]
    fn a_drawer_is_three_objects() {
        let sc = load_scene(Path::new("scenes/drawer_mid.txt")).unwrap();
        let names: Vec<&str> = sc.objs.iter().map(|o| o.name.as_str()).collect();
        assert_eq!(names, ["cabinet", "drawer", "drawer.handle"]);
        assert_eq!(sc.objs[0].joint, Joint::Fixed);
        assert!(sc.objs[1].joint != Joint::Free && sc.objs[1].joint == sc.objs[2].joint);
        // 상자들의 부피 합 = 면이 바깥을 볼 때의 부피
        let vol = |o: &MeshObj| -> f64 { o.triangles().map(|t| kin::dot(t[0], kin::cross(t[1], t[2])) / 6.0).sum() };
        assert!((vol(&sc.objs[2]) - (0.012 * 0.050 * 0.015 + 2.0 * 0.045 * 0.008 * 0.015)).abs() < 1e-9);
        assert_eq!(sc.objs[2].parts.len(), 3);
        let map = crate::act::load_scene(&sc);
        let inside = [0.386, 0.0, kin::DESK_Z + 0.045];
        for p in &crate::moveto::solid::solid(&map[0], "cabinet").unwrap().parts {
            let hit = (0..3).all(|k| p.iter().any(|v| v[k] < inside[k]) && p.iter().any(|v| v[k] > inside[k]));
            assert!(!hit, "틀의 속을 메운 조각 {p:?}");
        }
        assert!((map[2].bottom - kin::DESK_Z - 0.035).abs() < 1e-6, "{}", map[2].bottom);
    }

    #[test]
    fn slide_lines_that_move_together_must_agree() {
        let a = "slide 0.3 0 0 0.1 0.1 0.05 9 9 9 0 d";
        assert_eq!(text(&format!("{a} -2 0 0 0.05 1 0\nslide 0.2 0 0 0.02 0.02 0.02 9 9 9 0 d.knob -1 0 0 0.05 1 0\n")).unwrap().objs.len(), 2);
        for bad in [" -1 0 0 0.05 1", " 0 0 0 0.05 1 0", " -1 0 0 0 1 0", " -1 0 0 0.05 -1 0"] {
            assert!(text(&format!("{a}{bad}\n")).is_err(), "{bad}");
        }
        assert!(text(&format!("{a} -1 0 0 0.05 1 0\nslide 0.2 0 0 0.02 0.02 0.02 9 9 9 0 d.knob -1 0 0 0.05 2 0\n")).is_err());
        // box 줄은 이름이 같아도 따로다
        assert_eq!(text("box 0.2 0 0 0.02 0.02 0.02 9 9 9 0 a\nbox 0.3 0 0 0.02 0.02 0.02 9 9 9 0 a\n").unwrap().objs.len(), 2);
    }
}
