//! 물체가 제 점을 가짐: 점 지도에는 책상 · 벽처럼 아무 물체의 것도 아닌 점만 남는다.
//!
//! 화면에 낸 물체마다 제 틀의 점 지도([`ChunkMap`], 점 지도와 같은 칸 크기 · 같은 TSDF)를 둔다. 장면의 깊이 점은 들어올 때 물체 칸 둘레
//! (REACH)에 드는지로 임자를 정해([`Owners`]) 그 물체의 점 지도에 물체 틀로 녹이고, 나머지만 점 지도로 간다. 그래서 물체를 옮기고 놓고 맞추는 일은
//! 자세만 바꾸고 점은 건드리지 않는다. 물체가 새로 나거나 칸이 크게 늘면 점 지도에 이미 있던 그 물체의 점도 넘겨받는다([`Bodies::claim`]).
//! 합치기 · 번호 바뀜 · 잊기는 물체 기억이 남긴 일([`Own`])을 차례대로 따른다.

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
    /// 새 자리에서 본 물체 from 이 옛 번호 to 를 받음(to 의 옛 점은 버림)
    Rename { from: u32, to: u32 },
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

/// 세계 자리 → 임자 물체
pub struct Owners {
    /// 칸 → (물체, 물체 칸이 바로 든 칸인가)
    at: FastMap<u64, (u32, bool)>,
    /// 물체 → (자세, 물체 칸 수)
    pub objs: HashMap<u32, (Pose, usize)>,
    floor_z: f64,
}

impl Owners {
    /// objs: (번호, 자세, 세계 칸 점들). 두 물체가 맞닿은 칸은 물체 칸이 바로 든 쪽, 둘 다면 앞의 것
    pub fn new<I: Iterator<Item = V3>>(objs: impl Iterator<Item = (u32, Pose, I)>, floor_z: f64) -> Owners {
        let mut o = Owners { at: FastMap::default(), objs: HashMap::new(), floor_z };
        for (id, pose, pts) in objs {
            let mut n = 0;
            for p in pts {
                n += 1;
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
            o.objs.insert(id, (pose, n));
        }
        o
    }
    pub fn of(&self, p: &V3) -> Option<u32> {
        if p[2] < self.floor_z + FLOOR_KEEP {
            return None;
        }
        self.at.get(&cell(p)).map(|x| x.0)
    }
}

/// 물체 하나의 점
struct Body {
    map: ChunkMap,
    /// 마지막으로 점 지도에서 넘겨받은 때의 물체 칸 수
    claimed: usize,
}

/// 물체들의 점(물체 틀)
pub struct Bodies {
    objs: HashMap<u32, Body>,
    vox: f64,
    min_obs: u8,
}

impl Bodies {
    pub fn new(vox: f64, min_obs: u8) -> Bodies {
        Bodies { objs: HashMap::new(), vox, min_obs }
    }
    fn body(&mut self, id: u32) -> &mut Body {
        let (vox, min_obs) = (self.vox, self.min_obs);
        self.objs.entry(id).or_insert_with(|| Body { map: ChunkMap::new(vox, min_obs), claimed: 0 })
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
                }
                Own::Rename { from, to } => {
                    self.objs.remove(to);
                    if let Some(b) = self.objs.remove(from) {
                        self.objs.insert(*to, b);
                    }
                }
                Own::Forget { id, back } => {
                    if let (Some(mut b), Some(pose)) = (self.objs.remove(id), back) {
                        world.put(&b.map.points().into_iter().map(|(p, c)| (to_world(pose, &p), c)).collect::<Vec<_>>());
                    }
                }
            }
        }
    }

    /// 새로 난 물체 · 칸이 크게 는 물체가 있으면 점 지도에 든 그 점들을 넘겨받음: 넘겨받은 점 수
    pub fn claim(&mut self, own: &Owners, world: &mut ChunkMap) -> usize {
        let due: std::collections::HashSet<u32> = own.objs.iter().filter(|(id, (_, n))| self.objs.get(id).is_none_or(|b| *n as f64 > b.claimed as f64 * (1.0 + GROW))).map(|x| *x.0).collect();
        if due.is_empty() {
            return 0;
        }
        let mut got: HashMap<u32, Vec<(V3, [u8; 3])>> = HashMap::new();
        for (p, c, id) in world.take(|p| own.of(p).filter(|id| due.contains(id))) {
            got.entry(id).or_default().push((from_world(&own.objs[&id].0, &p), c));
        }
        let mut n = 0;
        for id in due {
            let cells = own.objs[&id].1;
            let b = self.body(id);
            b.claimed = cells;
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
                let Some(id) = own.of(&add(&mv(r, &pc), pwc)) else { continue };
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
            let pose = own.objs[&id].0;
            let rt = transpose(&pose.0);
            let b = self.body(id);
            b.map.carve_at = carve_at;
            b.map.add(None, &mm(&rt, r), &from_world(&pose, pwc), &Frame { k: f.k, step: f.step, off: [f.off[0] + x0 * f.step, f.off[1] + y0 * f.step], gw: w, gh: h, d: &cut, rgb: &rgb, free: &free });
        }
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
        Owners::new([(id, *pose, cells(pose).into_iter())].into_iter(), 0.0)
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
    fn points_follow_merge_rename_and_forget() {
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
        b.follow(&[Own::Rename { from: 3, to: 1 }, Own::Forget { id: 1, back: Some(p1) }], &mut m);
        assert!(b.points(1).is_empty() && m.points().iter().all(|x| x.1[0] == 3) && m.points().len() == 100);
        put(&mut b, 4);
        b.follow(&[Own::Forget { id: 4, back: None }], &mut m);
        assert!(b.points(4).is_empty() && m.points().len() == 100);
    }
}
