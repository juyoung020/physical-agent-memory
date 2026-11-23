//! 책상 표면 지도: TSDF 융합 + Surface Nets(웹캠 + 딥러닝 깊이 시절 ondevice `pipeline/src/tsdf.rs`, af5d303 을 옮김).
//! 장면마다 걸러진 깊이(지도 표본: 범위 · 깊이 경계 · 책상 맞춤을 거친 2 px 격자)를 칸 격자에 '표면까지의 잘린 부호 거리'로
//! 누적 평균한다(여러 장면이 겹칠수록 단안 깊이 잡음이 광선 방향으로 평균됨). 거리가 0 을 지나는 곳에서 매끄러운 삼각형 면을
//! 만든다. 칸은 표면 근처 블록(8×8×8)만 해시로 잡고, 면은 구역(블록 4×4×4)마다 `mesh/r_<x>_<y>_<z>.ply` 로 바뀐 것만 쓴다.
//! 무게는 원본처럼 균일(관측 수, 상한 64), 2 번 넘게 본 칸만 면에 쓴다.

use std::collections::{HashMap, HashSet};

const B: i32 = 8;
const R: i32 = 4;

type K3 = (i32, i32, i32);

struct Block {
    d: Vec<f32>,
    w: Vec<f32>,
    c: Vec<[f32; 3]>,
}

pub struct Tsdf {
    pub vox: f64,
    trunc: f64,
    blocks: HashMap<K3, Block>,
    dirty: HashSet<K3>,
    pub ver: HashMap<K3, u32>,
    pub run: u64,
}

/// 걸러진 깊이 격자(지도 표본): gw×gh, 칸 (gx, gy) = 화소 (gx·s + s/2, gy·s + s/2), 값 = 광축 거리(m, 0 = 없음)
pub struct Grid<'a> {
    pub z: &'a [f32],
    pub gw: usize,
    pub gh: usize,
    pub s: usize,
}

impl Tsdf {
    pub fn new(vox: f64, trunc: f64) -> Tsdf {
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        Tsdf { vox, trunc, blocks: HashMap::new(), dirty: HashSet::new(), ver: HashMap::new(), run: t }
    }
    /// 한 장면 더하기
    pub fn integrate(&mut self, g: &Grid, rgb: &[u8], w: usize, cam: &kin::Pose, intr: &kin::Intr) {
        let vs = self.vox;
        let bs = vs * B as f64;
        // 1) 표면 근처 블록(표본 2 개 간격, 표면 앞뒤 trunc)
        let mut touch: HashSet<K3> = HashSet::new();
        for gy in (0..g.gh).step_by(2) {
            for gx in (0..g.gw).step_by(2) {
                let z = g.z[gy * g.gw + gx] as f64;
                if z <= 0.0 {
                    continue;
                }
                let (u, v) = ((gx * g.s + g.s / 2) as f64 + 0.5, (gy * g.s + g.s / 2) as f64 + 0.5);
                let d = intr.cam_dir(u, v);
                for s in [-self.trunc, 0.0, self.trunc] {
                    let x = kin::add(cam.p, kin::mv(&cam.r, kin::scale(d, z + s)));
                    touch.insert(((x[0] / bs).floor() as i32, (x[1] / bs).floor() as i32, (x[2] / bs).floor() as i32));
                }
            }
        }
        // 2) 잡은 블록의 칸마다 칸 중심을 투영해 표본 깊이와 비교(블록끼리 독립: 코어마다)
        let n = (B * B * B) as usize;
        let trunc = self.trunc;
        let mut work: Vec<(K3, Block, bool)> = touch
            .into_iter()
            .map(|key| {
                let blk = self.blocks.remove(&key).unwrap_or_else(|| Block { d: vec![1.0; n], w: vec![0.0; n], c: vec![[0.0; 3]; n] });
                (key, blk, false)
            })
            .collect();
        let one = |key: K3, blk: &mut Block| -> bool {
            let mut changed = false;
            for i in 0..n {
                let (ix, iy, iz) = ((i as i32) % B, (i as i32 / B) % B, i as i32 / (B * B));
                let xw = [(key.0 * B + ix) as f64 * vs + vs * 0.5, (key.1 * B + iy) as f64 * vs + vs * 0.5, (key.2 * B + iz) as f64 * vs + vs * 0.5];
                let pc = kin::mtv(&cam.r, kin::sub(xw, cam.p));
                let zc = -pc[2];
                if zc < 0.05 {
                    continue;
                }
                let Some((u, v)) = intr.project_cam(pc) else { continue };
                if u < 0.0 || v < 0.0 {
                    continue;
                }
                let (gx, gy) = ((u as usize) / g.s, (v as usize) / g.s);
                if gx >= g.gw || gy >= g.gh {
                    continue;
                }
                let z = g.z[gy * g.gw + gx] as f64;
                if z <= 0.0 {
                    continue;
                }
                let sdf = z - zc;
                if sdf < -trunc {
                    continue;
                }
                let t = (sdf / trunc).min(1.0) as f32;
                let w0 = blk.w[i];
                blk.d[i] = (blk.d[i] * w0 + t) / (w0 + 1.0);
                if t.abs() < 1.0 {
                    let o = ((v as usize).min(intr.h - 1) * w + (u as usize).min(w - 1)) * 3;
                    for q in 0..3 {
                        blk.c[i][q] = (blk.c[i][q] * w0 + rgb[o + q] as f32) / (w0 + 1.0);
                    }
                }
                blk.w[i] = (w0 + 1.0).min(64.0);
                changed = true;
            }
            changed
        };
        let nth = std::thread::available_parallelism().map_or(4, |x| x.get()).min(8);
        let per = work.len().div_ceil(nth).max(1);
        std::thread::scope(|sc| {
            for part in work.chunks_mut(per) {
                sc.spawn(|| {
                    for (key, blk, ch) in part.iter_mut() {
                        *ch = one(*key, blk);
                    }
                });
            }
        });
        for (key, blk, ch) in work {
            if ch {
                self.dirty.insert((key.0.div_euclid(R), key.1.div_euclid(R), key.2.div_euclid(R)));
            }
            self.blocks.insert(key, blk);
        }
    }
    pub fn has_dirty(&self) -> bool {
        !self.dirty.is_empty()
    }
    /// 바뀐 구역 면(꼭짓점 색은 `col`, 없으면 TSDF 평균색)을 `mesh/r_<x>_<y>_<z>.ply` 로 쓰고 판 번호를 올림. 돌려줌: 쓴 구역 수
    pub fn write_dirty(&mut self, dir: &std::path::Path, col: &(dyn Fn([f32; 3]) -> Option<[u8; 3]> + Sync)) -> std::io::Result<usize> {
        let regions: Vec<K3> = self.dirty.drain().collect();
        let md = dir.join("mesh");
        std::fs::create_dir_all(&md)?;
        let nth = std::thread::available_parallelism().map_or(4, |x| x.get()).min(8);
        let per = regions.len().div_ceil(nth).max(1);
        let this = &*self;
        let out: Vec<(K3, Vec<u8>)> = std::thread::scope(|sc| {
            let hs: Vec<_> = regions.chunks(per).map(|part| sc.spawn(move || part.iter().map(|&r| (r, this.region_ply(r, col))).collect::<Vec<_>>())).collect();
            hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
        });
        for (r, b) in &out {
            let p = md.join(format!("r_{}_{}_{}.ply", r.0, r.1, r.2));
            let tmp = p.with_extension("ply.tmp");
            std::fs::write(&tmp, b)?;
            std::fs::rename(&tmp, &p)?;
            *self.ver.entry(*r).or_insert(0) += 1;
        }
        Ok(out.len())
    }
    /// view.json scene_points.surface
    pub fn json(&self) -> serde_json::Value {
        let regions: Vec<[i64; 4]> = self.ver.iter().map(|(k, v)| [k.0 as i64, k.1 as i64, k.2 as i64, *v as i64]).collect();
        serde_json::json!({"run": self.run, "vox": self.vox, "regions": regions})
    }
    fn region_ply(&self, reg: K3, col: &(dyn Fn([f32; 3]) -> Option<[u8; 3]> + Sync)) -> Vec<u8> {
        let (mut v, t) = self.mesh_region(reg);
        // 꼭짓점 색: 점 지도의 가까운 관측 화소색(있으면) — TSDF 색은 모든 장면 평균이라 흐림
        for (p, c) in v.iter_mut() {
            if let Some(cc) = col(*p) {
                *c = cc;
            }
        }
        use std::io::Write;
        let mut b = Vec::with_capacity(v.len() * 15 + t.len() * 13 + 300);
        write!(b, "ply\nformat binary_little_endian 1.0\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement face {}\nproperty list uchar int vertex_indices\nend_header\n", v.len(), t.len()).unwrap();
        for (p, c) in &v {
            for q in p {
                b.extend_from_slice(&q.to_le_bytes());
            }
            b.extend_from_slice(c);
        }
        for tr in &t {
            b.push(3);
            for i in tr {
                b.extend_from_slice(&(*i as i32).to_le_bytes());
            }
        }
        b
    }
    /// 면의 꼭짓점(위치 · 색)만(점 지도 · 측정용)
    pub fn vertices(&self) -> Vec<([f32; 3], [u8; 3])> {
        let regs: HashSet<K3> = self.blocks.keys().map(|k| (k.0.div_euclid(R), k.1.div_euclid(R), k.2.div_euclid(R))).collect();
        regs.into_iter().flat_map(|r| self.mesh_region(r).0).collect()
    }

    /// Surface Nets: 칸 8 개 상자마다 부호가 바뀌면 그 안에 꼭짓점 하나(변의 0 지점 평균), 부호가 바뀌는 변마다 둘러싼 상자 4 개로 사각형
    fn mesh_region(&self, reg: K3) -> (Vec<([f32; 3], [u8; 3])>, Vec<[u32; 3]>) {
        let n = B * R;
        let (x0, y0, z0) = (reg.0 * n, reg.1 * n, reg.2 * n);
        let vs = self.vox as f32;
        let m = n + 3;
        let li = |x: i32, y: i32, z: i32| (((z + 1) * m + (y + 1)) * m + (x + 1)) as usize;
        let mut loc: Vec<Option<(f32, [f32; 3])>> = vec![None; (m * m * m) as usize];
        let (bx0, bx1) = ((x0 - 1).div_euclid(B), (x0 + n + 1).div_euclid(B));
        let (by0, by1) = ((y0 - 1).div_euclid(B), (y0 + n + 1).div_euclid(B));
        let (bz0, bz1) = ((z0 - 1).div_euclid(B), (z0 + n + 1).div_euclid(B));
        for bz in bz0..=bz1 {
            for by in by0..=by1 {
                for bx in bx0..=bx1 {
                    let Some(blk) = self.blocks.get(&(bx, by, bz)) else { continue };
                    for i in 0..(B * B * B) as usize {
                        if blk.w[i] < 2.0 {
                            continue;
                        }
                        let (ix, iy, iz) = ((i as i32) % B, (i as i32 / B) % B, i as i32 / (B * B));
                        let (x, y, z) = (bx * B + ix - x0, by * B + iy - y0, bz * B + iz - z0);
                        if x < -1 || y < -1 || z < -1 || x > n + 1 || y > n + 1 || z > n + 1 {
                            continue;
                        }
                        loc[li(x, y, z)] = Some((blk.d[i], blk.c[i]));
                    }
                }
            }
        }
        let at = |x: i32, y: i32, z: i32| loc[li(x, y, z)];
        let idx = |x: i32, y: i32, z: i32| (((z + 1) * (n + 1) + (y + 1)) * (n + 1) + (x + 1)) as usize;
        let mut cell_v = vec![u32::MAX; ((n + 1) * (n + 1) * (n + 1)) as usize];
        let mut verts: Vec<([f32; 3], [u8; 3])> = vec![];
        const CORN: [(i32, i32, i32); 8] = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1)];
        const EDGES: [(usize, usize); 12] = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)];
        for z in -1..n {
            for y in -1..n {
                for x in -1..n {
                    let mut c = [(0f32, [0f32; 3]); 8];
                    let mut ok = true;
                    for (k, &(dx, dy, dz)) in CORN.iter().enumerate() {
                        match at(x + dx, y + dy, z + dz) {
                            Some(v) => c[k] = v,
                            None => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if !ok {
                        continue;
                    }
                    let neg = c.iter().filter(|v| v.0 < 0.0).count();
                    if neg == 0 || neg == 8 {
                        continue;
                    }
                    if !EDGES.iter().any(|&(a, b)| (c[a].0 < 0.0) != (c[b].0 < 0.0) && c[a].0.abs() <= 0.95 && c[b].0.abs() <= 0.95) {
                        continue;
                    }
                    let (mut s, mut mm) = ([0f32; 3], 0f32);
                    let mut col = [0f32; 3];
                    for &(a, b) in &EDGES {
                        let (da, db) = (c[a].0, c[b].0);
                        if (da < 0.0) == (db < 0.0) || da.abs() > 0.95 || db.abs() > 0.95 {
                            continue;
                        }
                        let t = da / (da - db);
                        let (pa, pb) = (CORN[a], CORN[b]);
                        s[0] += pa.0 as f32 + t * (pb.0 - pa.0) as f32;
                        s[1] += pa.1 as f32 + t * (pb.1 - pa.1) as f32;
                        s[2] += pa.2 as f32 + t * (pb.2 - pa.2) as f32;
                        for q in 0..3 {
                            col[q] += c[a].1[q] * (1.0 - t) + c[b].1[q] * t;
                        }
                        mm += 1.0;
                    }
                    let pos = [0, 1, 2].map(|q| ([x0 + x, y0 + y, z0 + z][q] as f32 + 0.5 + s[q] / mm) * vs);
                    cell_v[idx(x, y, z)] = verts.len() as u32;
                    verts.push((pos, col.map(|q| (q / mm).clamp(0.0, 255.0) as u8)));
                }
            }
        }
        let mut tris = vec![];
        for z in 0..n {
            for y in 0..n {
                for x in 0..n {
                    let Some((d0, _)) = at(x, y, z) else { continue };
                    for ax in 0..3 {
                        let (dx, dy, dz) = [(1, 0, 0), (0, 1, 0), (0, 0, 1)][ax];
                        let Some((d1, _)) = at(x + dx, y + dy, z + dz) else { continue };
                        if (d0 < 0.0) == (d1 < 0.0) || d0.abs() > 0.95 || d1.abs() > 0.95 {
                            continue;
                        }
                        let (b, c2) = [(1, 2), (2, 0), (0, 1)][ax];
                        let cell = |ob: i32, oc: i32| {
                            let mut q = [x, y, z];
                            q[b] -= ob;
                            q[c2] -= oc;
                            cell_v[idx(q[0], q[1], q[2])]
                        };
                        let (v00, v10, v01, v11) = (cell(1, 1), cell(0, 1), cell(1, 0), cell(0, 0));
                        if [v00, v10, v01, v11].contains(&u32::MAX) {
                            continue;
                        }
                        // 원본과 반대 축 방향(PAM 은 카메라 −z 앞): 바깥(양수) 쪽이 앞면
                        if d0 < 0.0 {
                            tris.push([v00, v10, v11]);
                            tris.push([v00, v11, v01]);
                        } else {
                            tris.push([v00, v11, v10]);
                            tris.push([v00, v01, v11]);
                        }
                    }
                }
            }
        }
        (verts, tris)
    }
}

impl Default for Tsdf {
    /// 책상 표면: 칸 2 mm, 잘림 8 mm(단안 깊이 잡음 몇 mm 를 덮음)
    fn default() -> Tsdf {
        Tsdf::new(0.002, 0.008)
    }
}
