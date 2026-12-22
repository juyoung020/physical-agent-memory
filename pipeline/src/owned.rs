//! 물체가 제 점을 가짐: 점 지도에는 책상 · 벽처럼 아무 물체의 것도 아닌 점만 남는다.
//!
//! 화면에 낸 물체마다 제 틀의 점 지도([`ChunkMap`], 점 지도와 같은 칸 크기 · 같은 TSDF)를 둔다. 장면의 깊이 점은 들어올 때 물체 칸 둘레
//! (REACH)에 드는지로 임자를 정해([`Owners`]) 그 물체의 점 지도에 물체 틀로 녹이고, 나머지만 점 지도로 간다. 그래서 물체를 옮기고 놓고 맞추는 일은
//! 자세만 바꾸고 점은 건드리지 않는다. 물체가 새로 나거나 칸이 크게 늘면 점 지도에 이미 있던 그 물체의 점도 넘겨받는다([`Bodies::claim`]).
//! 합치기 · 옮김 잇기(되돌리기까지) · 잊기는 물체 기억이 남긴 일([`Own`])을 차례대로 따른다.

use crate::chunks::{ChunkMap, Frame};
use crate::geom::*;
use std::collections::HashMap;

/// 물체 → 세계 자세
pub type Pose = (M3, V3);

/// 물체 기억에서 일어난, 점의 임자가 바뀌는 일(일어난 차례)
#[derive(Clone, Debug, PartialEq)]
pub enum Own {
    /// from 의 점을 to 의 틀로
    Merge { from: u32, to: u32, from_pose: Pose, to_pose: Pose },
    /// 새 자리에서 본 물체 new 가 옛 번호 old 를 받음. old 의 점은 이음이 굳을 때까지 따로 둔다
    Link { new: u32, old: u32 },
    /// 이음을 되돌림: 따로 둔 점은 id 로, 지금 점은 번호 new 로
    Unlink { id: u32, new: u32 },
    /// 이음이 굳음: 따로 둔 점을 버림
    Settled { id: u32 },
    /// 잊음: 물체가 아니던 것(책상 · 받침 면 조각)이면 back 자세로 점 지도에 돌려줌, 아니면 버림
    Forget { id: u32, back: Option<Pose> },
}

/// 임자를 찾는 세계 칸(m)
const CELL: f64 = 0.008;
/// 물체 칸에서 이만큼(m) 안의 점까지 그 물체 것(마스크 침식 · 솎은 관측 점 사이를 메움)
const REACH: f64 = 0.006;
/// 책상 면 위 이만큼부터(책상 면 점은 점 지도에)
const FLOOR_KEEP: f64 = 0.004;
/// 물체 칸이 지난번보다 이 몫 넘게 늘면 점 지도에서 다시 넘겨받음
const GROW: f64 = 0.05;

fn cell(p: &V3) -> u64 {
    p.iter().fold(0u64, |k, x| (k << 21) | (((x / CELL).floor() as i64 + (1 << 20)) as u64 & 0x1F_FFFF))
}

/// 점의 임자 하나
pub struct One {
    pub pose: Pose,
    /// 물체 칸 수 · 물체 틀 번호
    pub cells: usize,
    pub frame: u32,
    /// 점을 녹여도 되나: 놓은 뒤 자세가 아직 맞지 않은 물체의 점은 점 지도에도 몸에도 넣지 않는다(어긋난 채 넣으면 몸이 두 겹)
    pub fuse: bool,
    /// 이 물체의 점이 있을 수 있는 세계 상자
    pub zone: (V3, V3),
}

/// 세계 자리 → 임자 물체
pub struct Owners {
    /// 칸 → (물체, 물체 칸이 바로 든 칸인가)
    at: FastMap<u64, (u32, bool)>,
    pub objs: HashMap<u32, One>,
    /// 책상 하나의 높이(둘레에 잰 바닥이 없을 때) · 자리마다의 바닥
    floor_z: f64,
    floor: std::sync::Arc<crate::floor::Filled>,
}

impl Owners {
    /// objs: (번호, 자세, 물체 틀 번호, 점을 녹여도 되나, 세계 칸 점들). 두 물체가 맞닿은 칸은 물체 칸이 바로 든 쪽, 둘 다면 앞의 것
    pub fn new<I: Iterator<Item = V3>>(objs: impl Iterator<Item = (u32, Pose, u32, bool, I)>, floor_z: f64, floor: std::sync::Arc<crate::floor::Filled>) -> Owners {
        let mut o = Owners { at: FastMap::default(), objs: HashMap::new(), floor_z, floor };
        for (id, pose, frame, fuse, pts) in objs {
            let (mut n, mut lo, mut hi) = (0, [f64::MAX; 3], [f64::MIN; 3]);
            for p in pts {
                n += 1;
                for k in 0..3 {
                    (lo[k], hi[k]) = (lo[k].min(p[k]), hi[k].max(p[k]));
                }
                let own = cell(&p);
                for i in 0..8 {
                    let q = [0, 1, 2].map(|k| p[k] + if i >> k & 1 == 0 { -REACH } else { REACH });
                    o.at.entry(cell(&q)).or_insert((id, false));
                }
                let e = o.at.entry(own).or_insert((id, true));
                if !e.1 {
                    *e = (id, true);
                }
            }
            o.objs.insert(id, One { pose, cells: n, frame, fuse, zone: (lo.map(|x| x - REACH - CELL), hi.map(|x| x + REACH + CELL)) });
        }
        o
    }
    /// 물체 둘레 점의 임자: (물체, 그 물체의 것인가). 바닥보다 뚜렷이 높으면(99.9 %) 물체의 것, 바닥 잡음 안(1 σ)이면 점 지도의 것(None),
    /// 그 사이(false)는 어느 쪽인지 모르는 점이라 버린다: 바닥에 남기면 물체를 옮긴 뒤 옛 자리에 물체 밑동이 떠 있다
    pub fn of(&self, p: &V3) -> Option<(u32, bool)> {
        let id = self.at.get(&cell(p))?.0;
        let (floor, top) = self.floor.at(p[0], p[1]).map_or((self.floor_z + FLOOR_KEEP, self.floor_z + FLOOR_KEEP), |f| (f.z + f.sd, f.top()));
        (p[2] >= top || p[2] > floor).then_some((id, p[2] >= top))
    }
}

/// 물체 하나의 점
struct Body {
    map: ChunkMap,
    /// 마지막으로 점 지도에서 넘겨받은 때의 물체 칸 수
    claimed: usize,
    /// 물체 틀 번호(처음 난 때의 물체 번호): 번호를 이어받아도 몸을 따라간다
    frame: u32,
    /// 마지막 기록 뒤 점이 더해졌나 · 쓴 판과 그때의 점 수 · 모양 판
    touched: bool,
    ver: u32,
    wrote: (usize, u32),
    /// 마지막으로 쓴 파일의 물체 번호(번호가 바뀌면 다시 씀)
    at: Option<u32>,
}

/// 몸 기록에 넣는 물체의 나머지(물체 틀)
pub struct Part {
    pub id: u32,
    pub shape: Option<std::sync::Arc<Vec<[f32; 3]>>>,
    pub shape_ver: u32,
    /// 물체 칸(완성 모양의 어느 점이 본 겉면인가)
    pub cells: std::sync::Arc<FastMap<u64, crate::maps::OV>>,
    pub ctr: V3,
    pub size: V3,
}

/// 몸의 점이 이 몫 넘게 바뀌면 새 판(매 장면 조금씩 느는 것으로 통째로 다시 보내지 않게)
const REWRITE: f64 = 0.05;

/// 몸 하나 → 바이트(/bstream 칸 10 의 물체 몫, viewer/sgview/src/delta.rs)
pub fn encode(ctr: &V3, size: &V3, pts: &[(V3, [u8; 3])], shape: &[([f32; 3], bool)]) -> Vec<u8> {
    let far = pts.iter().flat_map(|p| p.0).map(f64::abs).chain(shape.iter().flat_map(|p| p.0).map(|x| x.abs() as f64)).fold(0.0, f64::max);
    // 0.1 mm, 물체 틀에서 3.2 m 넘게 먼 점이 있으면 그만큼 성기게
    let unit = (far / 32000.0).max(1e-4);
    let mut b = Vec::with_capacity(48 + pts.len() * 9 + shape.len() * 7);
    let q = |b: &mut Vec<u8>, p: [f64; 3]| p.iter().for_each(|x| b.extend(((x / unit).round() as i16).to_le_bytes()));
    b.extend((unit as f32).to_le_bytes());
    ctr.iter().chain(size).for_each(|x| b.extend((*x as f32).to_le_bytes()));
    b.extend((pts.len() as u32).to_le_bytes());
    pts.iter().for_each(|p| q(&mut b, p.0));
    pts.iter().for_each(|p| b.extend(p.1));
    b.extend([0u8; 8]); // 꼭짓점 · 삼각형 0 개: 페이지는 점과 완성 모양만 그림
    b.extend((shape.len() as u32).to_le_bytes());
    shape.iter().for_each(|p| q(&mut b, p.0.map(|x| x as f64)));
    shape.iter().for_each(|p| b.push(p.1 as u8));
    b
}

/// 물체들의 점(물체 틀)
pub struct Bodies {
    objs: HashMap<u32, Body>,
    /// 되돌릴 수 있는 이음: 번호 → 옛 물체의 점
    aside: HashMap<u32, Body>,
    /// 마지막으로 준 몸 판: 물체를 통틀어 하나씩 늘어(번호를 이어받은 몸이 앞 몸과 같은 판이 되지 않게), 시작은 켠 시각(초)
    ver: u32,
    vox: f64,
    min_obs: u8,
}

impl Bodies {
    pub fn new(vox: f64, min_obs: u8) -> Bodies {
        Bodies { objs: HashMap::new(), aside: HashMap::new(), ver: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs() as u32), vox, min_obs }
    }
    fn body(&mut self, id: u32) -> &mut Body {
        let (vox, min_obs) = (self.vox, self.min_obs);
        self.objs.entry(id).or_insert_with(|| Body { map: ChunkMap::new(vox, min_obs), claimed: 0, frame: id, touched: true, ver: 0, wrote: (0, 0), at: None })
    }

    /// 물체 기억에서 일어난 일을 따름. 점 지도로 돌려줄 점은 world 에 넣는다
    pub fn follow(&mut self, log: &[Own], world: &mut ChunkMap) {
        for e in log {
            match e {
                Own::Merge { from, to, from_pose, to_pose } => {
                    let Some(mut b) = self.objs.remove(from) else { continue };
                    let pts: Vec<_> = b.map.points().into_iter().map(|(p, c)| (from_world(to_pose, &to_world(from_pose, &p)), c)).collect();
                    let a = self.body(*to);
                    a.map.put(&pts);
                    a.touched = true;
                }
                Own::Link { new, old } => {
                    if let Some(b) = self.objs.remove(old) {
                        self.aside.insert(*old, b);
                    }
                    if let Some(b) = self.objs.remove(new) {
                        self.objs.insert(*old, b);
                    }
                }
                Own::Unlink { id, new } => {
                    if let Some(b) = self.objs.remove(id) {
                        self.objs.insert(*new, b);
                    }
                    if let Some(mut b) = self.aside.remove(id) {
                        b.at = None; // 그 번호의 파일은 그사이 다른 몸
                        self.objs.insert(*id, b);
                    }
                }
                Own::Settled { id } => {
                    self.aside.remove(id);
                }
                Own::Forget { id, back } => {
                    self.aside.remove(id);
                    if let (Some(mut b), Some(pose)) = (self.objs.remove(id), back) {
                        world.put(&b.map.points().into_iter().map(|(p, c)| (to_world(pose, &p), c)).collect::<Vec<_>>());
                    }
                }
            }
        }
    }

    /// 새로 난 물체 · 칸이 크게 는 물체가 있으면 점 지도에 든 그 점들을 넘겨받음: 넘겨받은 점 수
    pub fn claim(&mut self, own: &Owners, world: &mut ChunkMap) -> usize {
        let due: std::collections::HashSet<u32> = own.objs.iter().filter(|(id, x)| x.fuse && self.objs.get(id).is_none_or(|b| x.cells as f64 > b.claimed as f64 * (1.0 + GROW))).map(|x| *x.0).collect();
        if due.is_empty() {
            return 0;
        }
        let mut got: HashMap<u32, Vec<(V3, [u8; 3])>> = HashMap::new();
        let zone: Vec<(V3, V3)> = due.iter().map(|id| own.objs[id].zone).collect();
        for (p, c, id) in world.take(&zone, |p| own.of(p).filter(|x| due.contains(&x.0))) {
            let (id, true) = id else { continue };
            got.entry(id).or_default().push((from_world(&own.objs[&id].pose, &p), c));
        }
        let mut n = 0;
        for id in due {
            let One { cells, frame, .. } = own.objs[&id];
            let b = self.body(id);
            (b.claimed, b.frame, b.touched) = (cells, frame, true);
            if let Some(pts) = got.remove(&id) {
                n += pts.len();
                b.map.put(&pts);
            }
        }
        n
    }

    /// 장면 하나의 점 격자에서 물체의 점을 그 물체에 녹이고 격자에서 뺀다(잰 깊이 free 는 남겨 점 지도의 빈 곳 지우기가 그대로 봄).
    /// r, pwc: 카메라 → 세계
    pub fn route(&mut self, own: &Owners, f: &Frame, d: &mut [f32], r: &M3, pwc: &V3, carve_at: [f64; 3]) {
        let [fx, fy, cx, cy] = f.k;
        // 물체 → (격자 상자, 점 자리)
        let mut hit: HashMap<u32, ([usize; 4], Vec<u32>)> = HashMap::new();
        for gy in 0..f.gh {
            for gx in 0..f.gw {
                let i = gy * f.gw + gx;
                let z = d[i] as f64;
                if z <= 0.0 {
                    continue;
                }
                let pc = [((f.off[0] + gx * f.step) as f64 - cx) / fx * z, ((f.off[1] + gy * f.step) as f64 - cy) / fy * z, z];
                let Some((id, sure)) = own.of(&add(&mv(r, &pc), pwc)) else { continue };
                if !sure {
                    d[i] = 0.0;
                    continue;
                }
                let e = hit.entry(id).or_insert(([gx, gy, gx, gy], vec![]));
                e.0 = [e.0[0].min(gx), e.0[1].min(gy), e.0[2].max(gx), e.0[3].max(gy)];
                e.1.push(i as u32);
            }
        }
        for (id, ([x0, y0, x1, y1], at)) in hit {
            let (w, h) = (x1 - x0 + 1, y1 - y0 + 1);
            let mut cut = vec![0f32; w * h];
            for i in at {
                let i = i as usize;
                cut[(i / f.gw - y0) * w + i % f.gw - x0] = d[i];
                d[i] = 0.0;
            }
            let rows = |v: &[f32]| -> Vec<f32> { (y0..=y1).flat_map(|y| v[y * f.gw + x0..y * f.gw + x1 + 1].iter().copied()).collect() };
            let rgb: Vec<u8> = (y0..=y1).flat_map(|y| f.rgb[(y * f.gw + x0) * 3..(y * f.gw + x1 + 1) * 3].iter().copied()).collect();
            let free = if f.free.is_empty() { cut.clone() } else { rows(f.free) };
            let One { pose, fuse, .. } = own.objs[&id];
            if !fuse {
                continue;
            }
            let rt = transpose(&pose.0);
            let b = self.body(id);
            b.map.carve_at = carve_at;
            b.touched = true;
            b.map.add(None, &mm(&rt, r), &from_world(&pose, pwc), &Frame { k: f.k, step: f.step, off: [f.off[0] + x0 * f.step, f.off[1] + y0 * f.step], gw: w, gh: h, d: &cut, rgb: &rgb, free: &free });
        }
    }

    /// 바뀐 몸을 dir/bodies/<run>/b<번호>.bin 으로 쓰고 목록을 돌려줌: {"dir", "list": [[번호, 판, 틀 번호]]}.
    /// 청크 목록과 같은 기록에 실려, 점이 점 지도에서 빠진 것과 물체의 몸이 한 판으로 간다
    pub fn write(&mut self, dir: &std::path::Path, run: u64, parts: &[Part]) -> serde_json::Value {
        let sub = format!("bodies/{run}");
        let mut list = vec![];
        for p in parts {
            let Some(b) = self.objs.get_mut(&p.id) else { continue };
            let mut pts = None;
            if b.touched {
                let v = b.map.points();
                let was = b.wrote.0 as f64;
                if b.ver == 0 || (v.len() as f64 - was).abs() > REWRITE * was {
                    pts = Some(v);
                } else {
                    b.touched = false;
                }
            }
            if pts.is_some() || b.wrote.1 != p.shape_ver || b.at != Some(p.id) {
                let v = pts.unwrap_or_else(|| b.map.points());
                let near = |q: &[f32; 3]| (0..27).any(|i| p.cells.contains_key(&crate::maps::cell_key(&std::array::from_fn(|k| q[k] as f64 + 0.006 * ((i / 3i32.pow(k as u32)) % 3 - 1) as f64))));
                let shape: Vec<_> = p.shape.iter().flat_map(|s| s.iter()).map(|q| (*q, near(q))).collect();
                let bytes = encode(&p.ctr, &p.size, &v, &shape);
                self.ver += 1;
                (b.ver, b.wrote, b.at, b.touched) = (self.ver, (v.len(), p.shape_ver), Some(p.id), false);
                let dst = dir.join(format!("{sub}/b{}.bin", p.id));
                // 청크 조각과 같은 길로(목록이 먼저 나가고 몸이 늦지 않게)
                if crate::out::memory_only() {
                    crate::out::write_direct(&dst, bytes);
                } else {
                    crate::out::write_owned(&dst, bytes);
                }
            }
            list.push(serde_json::json!([p.id, b.ver, b.frame]));
        }
        serde_json::json!({"dir": sub, "list": list})
    }

    /// 물체 id 의 점(물체 틀)과 색
    pub fn points(&mut self, id: u32) -> Vec<(V3, [u8; 3])> {
        self.objs.get_mut(&id).map_or(vec![], |b| b.map.points())
    }
}

fn to_world(p: &Pose, v: &V3) -> V3 {
    add(&mv(&p.0, v), &p.1)
}
fn from_world(p: &Pose, v: &V3) -> V3 {
    mv(&transpose(&p.0), &sub(v, &p.1))
}

#[cfg(test)]
mod tests {
    use super::*;

    const HERE: Pose = ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.0; 3]);
    const K: [f64; 4] = [300.0, 300.0, 80.0, 60.0];
    const W: usize = 160;
    const H: usize = 120;
    const DOWN: M3 = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];

    /// 책상(z = 0)과 그 위 상자(가운데 c, 6 × 4 × 5 cm, 세로축으로 yaw 도)를 위에서 본 깊이와 색(상자는 빨강)
    fn look(cam: &V3, c: &[f64; 2], yaw: f64) -> (Vec<f32>, Vec<u8>) {
        let (sn, cs) = yaw.to_radians().sin_cos();
        let inside = |x: f64, y: f64| {
            let (u, v) = (x - c[0], y - c[1]);
            (cs * u + sn * v).abs() < 0.03 && (cs * v - sn * u).abs() < 0.02
        };
        let (mut d, mut rgb) = (vec![0f32; W * H], vec![40u8; W * H * 3]);
        for i in 0..W * H {
            let ray = [((i % W) as f64 - K[2]) / K[0], -((i / W) as f64 - K[3]) / K[1]];
            let z = cam[2] - 0.05;
            let top = inside(cam[0] + ray[0] * z, cam[1] + ray[1] * z);
            d[i] = if top { z as f32 } else { cam[2] as f32 };
            if top {
                rgb[i * 3..i * 3 + 3].copy_from_slice(&[200, 0, 0]);
            }
        }
        (d, rgb)
    }
    /// 상자 윗면 칸 점(세계)
    fn cells(pose: &Pose) -> Vec<V3> {
        (0..11 * 8).map(|i| [-0.03 + 0.006 * (i % 11) as f64, -0.02 + 0.0057 * (i / 11) as f64, 0.05]).map(|p| to_world(pose, &p)).collect()
    }
    fn owners(id: u32, pose: &Pose) -> Owners {
        Owners::new([(id, *pose, id, true, cells(pose).into_iter())].into_iter(), 0.0, Default::default())
    }
    fn at(x: f64, y: f64, yaw: f64) -> Pose {
        let (s, c) = yaw.to_radians().sin_cos();
        ([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], [x, y, 0.0])
    }
    /// 장면 하나를 점 줄과 같은 차례로
    fn step(b: &mut Bodies, m: &mut ChunkMap, own: Option<&Owners>, cam: V3, c: [f64; 2], yaw: f64) {
        let (mut d, rgb) = look(&cam, &c, yaw);
        let free = d.clone();
        if let Some(o) = own {
            b.claim(o, m);
            let f = Frame { k: K, step: 1, off: [0, 0], gw: W, gh: H, d: &[], rgb: &rgb, free: &free };
            b.route(o, &f, &mut d, &DOWN, &cam, crate::chunks::CARVE_FINE);
        }
        m.add(None, &DOWN, &cam, &Frame { k: K, step: 1, off: [0, 0], gw: W, gh: H, d: &d, rgb: &rgb, free: &free });
    }
    fn red(p: &[(V3, [u8; 3])]) -> usize {
        p.iter().filter(|x| x.1[0] > 150).count()
    }

    #[test]
    fn the_map_keeps_only_what_no_object_owns() {
        let (mut b, mut m) = (Bodies::new(0.002, 1), ChunkMap::new(0.002, 1));
        let home = at(0.3, 0.0, 0.0);
        // 물체가 나기 전: 상자도 점 지도에
        for i in 0..3 {
            step(&mut b, &mut m, None, [0.3 + 0.002 * i as f64, 0.0, 0.35], [0.3, 0.0], 0.0);
        }
        let before = red(&m.points());
        assert!(before > 300, "{before}");
        // 물체가 나는 장면에서 이미 있던 점까지 넘겨받음: 같은 장면에 지도에는 없고 물체에는 있음
        let own = owners(7, &home);
        step(&mut b, &mut m, Some(&own), [0.31, 0.0, 0.35], [0.3, 0.0], 0.0);
        assert_eq!(red(&m.points()), 0);
        let n = b.points(7).len();
        assert!(n as f64 > 0.9 * before as f64, "{before} → {n}");
        assert!(m.points().len() > 5000, "책상은 남음");
        for i in 0..4 {
            step(&mut b, &mut m, Some(&own), [0.312 + 0.002 * i as f64, 0.0, 0.35], [0.3, 0.0], 0.0);
        }
        assert_eq!(red(&m.points()), 0);
        let n = b.points(7).len();
        // 옮겨 돌려 놓음: 자세만 바뀌고 점은 그대로, 새 자리에서 본 점도 같은 몸에 쌓여 겹이 늘지 않음
        let moved = at(0.33, 0.03, 35.0);
        assert_eq!(b.points(7).len(), n);
        let own = owners(7, &moved);
        for i in 0..4 {
            step(&mut b, &mut m, Some(&own), [0.32 + 0.003 * i as f64, 0.01, 0.35], [0.33, 0.03], 35.0);
        }
        // 돌아간 모서리 화소 한둘은 칸 둘레 밖일 수 있음
        assert!(red(&m.points()) <= 2, "{}", red(&m.points()));
        let p = b.points(7);
        assert!(p.len() as f64 <= 2.5 * n as f64, "{n} → {}", p.len());
        let out: Vec<_> = p.iter().filter(|(q, _)| !(q[0].abs() < 0.034 && q[1].abs() < 0.024 && (0.036..0.054).contains(&q[2]))).collect(); // 옆면 위쪽도 TSDF 에 잡힘
        assert!(out.len() * 100 <= p.len(), "물체 틀 밖 {} / {}: {:?}", out.len(), p.len(), &out[..out.len().min(6)]);
    }

    #[test]
    fn a_body_takes_no_points_while_its_pose_is_unsure() {
        let (mut b, mut m) = (Bodies::new(0.002, 1), ChunkMap::new(0.002, 1));
        let own = owners(7, &at(0.3, 0.0, 0.0));
        for i in 0..4 {
            step(&mut b, &mut m, Some(&own), [0.3 + 0.002 * i as f64, 0.0, 0.35], [0.3, 0.0], 0.0);
        }
        let n = b.points(7).len();
        // 놓은 자리의 자세가 5 mm 어긋남: 맞을 때까지 몸도 점 지도도 그 점을 받지 않음
        let bad = at(0.335, 0.03, 0.0);
        let own = Owners::new([(7, bad, 7, false, cells(&bad).into_iter())].into_iter(), 0.0, Default::default());
        for i in 0..4 {
            step(&mut b, &mut m, Some(&own), [0.33 + 0.002 * i as f64, 0.03, 0.35], [0.33, 0.03], 0.0);
        }
        assert_eq!(b.points(7).len(), n);
        // 물체 칸 둘레를 벗어난 가장자리 몇 점은 자세가 맞은 뒤 넘겨받음
        assert!(red(&m.points()) * 10 < n, "{} / {n}", red(&m.points()));
    }

    #[test]
    fn a_point_between_floor_and_object_belongs_to_nobody() {
        // 매트(3 mm, 퍼짐 약 0.5 mm) 위 물체 둘레: 매트의 점은 지도, 물체의 점은 물체, 그 사이는 버림. 물체에서 먼 점은 모두 지도
        let mut f = crate::floor::Floor::default();
        let d = crate::depth::Depth::Raw { d: vec![347u16; W * H].into(), per_m: 1000.0, model: false };
        for _ in 0..3 {
            f.frame(&d, K, W, H, &DOWN, &[0.3, 0.0, 0.35], 0.1, 1.2, 0.0, |_| Some(false));
        }
        let g = f.now().at(0.3, 0.0).unwrap();
        let low: Vec<V3> = (0..100).map(|i| [0.28 + 0.004 * (i % 10) as f64, -0.02 + 0.004 * (i / 10) as f64, 0.008]).collect();
        let o = Owners::new([(7, crate::maps::HERE, 7, true, low.into_iter())].into_iter(), 0.0, f.now());
        let at = |z: f64| o.of(&[0.3, 0.0, z]);
        assert_eq!((at(g.z), at(0.5 * (g.z + g.sd + g.top())), at(g.top() + 0.001)), (None, Some((7, false)), Some((7, true))));
        assert_eq!(o.of(&[0.36, 0.0, 0.5 * (g.z + g.sd + g.top())]), None);
    }

    #[test]
    fn points_follow_merge_link_and_forget() {
        let (mut b, mut m) = (Bodies::new(0.002, 1), ChunkMap::new(0.002, 1));
        let (p1, p2) = (at(0.3, 0.0, 0.0), at(0.3, 0.1, 90.0));
        let put = |b: &mut Bodies, id: u32| b.body(id).map.put(&(0..100).map(|i| ([0.0005 * i as f64, 0.0, 0.02], [id as u8, 0, 0])).collect::<Vec<_>>());
        for id in [1, 2, 3] {
            put(&mut b, id);
        }
        // 2 가 1 에 합쳐짐: 세계 자리는 그대로
        let w2: Vec<V3> = b.points(2).iter().map(|x| to_world(&p2, &x.0)).collect();
        b.follow(&[Own::Merge { from: 2, to: 1, from_pose: p2, to_pose: p1 }], &mut m);
        assert!(b.points(2).is_empty());
        let got: Vec<V3> = b.points(1).iter().filter(|x| x.1[0] == 2).map(|x| to_world(&p1, &x.0)).collect();
        assert_eq!(got.len(), w2.len());
        assert!(got.iter().zip(&w2).all(|(a, b)| norm(&sub(a, b)) < 0.0015));
        // 새 물체 3 이 옛 번호 1 을 받음, 책상 조각이던 것은 점 지도로 돌아감
        b.follow(&[Own::Link { new: 3, old: 1 }], &mut m);
        assert!(b.points(3).is_empty() && b.points(1).iter().all(|x| x.1[0] == 3));
        // 이음을 되돌리면 둘 다 제 점으로, 다시 잇고 굳으면 옛 점은 없어짐
        b.follow(&[Own::Unlink { id: 1, new: 3 }], &mut m);
        assert!(b.points(3).iter().all(|x| x.1[0] == 3) && b.points(1).iter().all(|x| x.1[0] < 3) && b.points(1).len() == 200);
        b.follow(&[Own::Link { new: 3, old: 1 }, Own::Settled { id: 1 }, Own::Unlink { id: 1, new: 3 }], &mut m);
        assert!(b.points(1).is_empty() && b.points(3).len() == 100);
        b.follow(&[Own::Link { new: 3, old: 1 }, Own::Forget { id: 1, back: Some(p1) }], &mut m);
        assert!(b.points(1).is_empty() && m.points().iter().all(|x| x.1[0] == 3) && m.points().len() == 100);
        put(&mut b, 4);
        b.follow(&[Own::Forget { id: 4, back: None }], &mut m);
        assert!(b.points(4).is_empty() && m.points().len() == 100);
    }
}
