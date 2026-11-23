//! 책상 점 지도: 장면마다 손목 카메라 화소를 깊이 공급자(책상에 맞춘 단안 깊이, 없으면 책상 평면)로 책상 좌표에 올려
//! 4 mm 3D 칸 점 지도(칸마다 가장 새 점 · 색)에 쌓는다. 관측 광선이 지나간 칸은 비워 옮겨진 물체의 옛 점이 지워진다.
//! 원본 뷰어(sgview)가 읽는 PLY(`scene_points.ply`, 물체별 `objects/O<id>_points.ply`)로 쓴다.

use std::collections::HashMap;

pub const CELL: f64 = 0.002;

/// 3D 표면 점 지도(surfel): 2 mm 칸은 저장 단위일 뿐이고, 칸마다 들어온 점들의 평균 위치(칸 중심으로 양자화하지 않음) · 평균 색 ·
/// 관측 수를 둔다. 관측 광선이 지나간 칸(맞은 점 1 cm 앞까지)은 비움 — 옮겨진 물체의 옛 점이 지워진다.
/// 내보낼 때는 서로 다른 장면 2 번 이상 들어온 칸 + 방금 들어온 칸(한 장면의 깊이 오류로 떠 있는 점은 30 장 뒤 빠짐).
#[derive(Default)]
pub struct HeightMap {
    cells: HashMap<(i32, i32, i32), Surfel>,
    frame: u32,
    pub changed: bool,
    /// 바뀐 칸(다음 조각에 실을 것), 이번 판 시작 뒤 지운 칸 수, 판 번호 · 조각 수(뷰어는 조각을 덧붙여 받음)
    dirty: std::collections::HashSet<(i32, i32, i32)>,
    removed: usize,
    pub run: u32,
    pub chunks: u32,
}

#[derive(Clone, Copy)]
struct Surfel {
    sum: [f64; 3],
    col: [f64; 3],
    n: f64,
    /// 들어온 장면 수, 마지막 장면 번호
    frames: u32,
    last: u32,
}

/// 쓸 화소인가: 가장자리 8 px · 자기 마스크(집게) 밖
pub type Skip<'a> = &'a dyn Fn(usize, usize) -> bool;

fn key(p: kin::V3) -> (i32, i32, i32) {
    ((p[0] / CELL).floor() as i32, (p[1] / CELL).floor() as i32, (p[2] / CELL).floor() as i32)
}
fn in_box(p: kin::V3) -> bool {
    (-0.15..0.6).contains(&p[0]) && (-0.45..0.45).contains(&p[1]) && (kin::DESK_Z - 0.01..kin::DESK_Z + 0.30).contains(&p[2])
}

impl HeightMap {
    /// 장면 하나를 쌓는다: 2 px 마다 점(칸에 평균으로), 9 px 마다 광선 비우기. 쌓은 점 수
    pub fn integrate(&mut self, rgb: &[u8], w: usize, h: usize, cam: &kin::Pose, intr: &kin::Intr, depth: &dyn kin::DepthSource, skip: Skip) -> usize {
        self.frame += 1;
        let fr = self.frame;
        let mut n = 0;
        for v in (8..h - 8).step_by(9) {
            for u in (8..w - 8).step_by(9) {
                if skip(u, v) {
                    continue;
                }
                let Some(p) = depth.point(cam, intr, u as f64 + 0.5, v as f64 + 0.5, 0.0) else { continue };
                let d = kin::sub(p, cam.p);
                let len = kin::norm(d);
                if len < 0.03 {
                    continue;
                }
                let dir = kin::scale(d, 1.0 / len);
                let mut t = 0.0;
                while t < len - 0.01 {
                    let q = kin::add(cam.p, kin::scale(dir, t));
                    if in_box(q) && self.cells.remove(&key(q)).is_some() {
                        self.changed = true;
                        self.removed += 1;
                    }
                    t += CELL;
                }
            }
        }
        for v in (8..h - 8).step_by(2) {
            for u in (8..w - 8).step_by(2) {
                if skip(u, v) {
                    continue;
                }
                let Some(p) = depth.point(cam, intr, u as f64 + 0.5, v as f64 + 0.5, 0.0) else { continue };
                if !in_box(p) {
                    continue;
                }
                // 튀는 점(깊이 경계에 걸친 화소): 오른쪽 · 아래 이웃과 거리 차가 카메라 거리의 3 % 넘으면 버림
                let r = kin::norm(kin::sub(p, cam.p));
                let near = |du: usize, dv: usize| {
                    depth.point(cam, intr, (u + du) as f64 + 0.5, (v + dv) as f64 + 0.5, 0.0).map(|q| (kin::norm(kin::sub(q, cam.p)) - r).abs() < 0.03 * r + 0.001)
                };
                if near(2, 0) == Some(false) || near(0, 2) == Some(false) {
                    continue;
                }
                let o = (v * w + u) * 3;
                let c = [rgb[o] as f64, rgb[o + 1] as f64, rgb[o + 2] as f64];
                self.dirty.insert(key(p));
                let e = self.cells.entry(key(p)).or_insert(Surfel { sum: [0.0; 3], col: [0.0; 3], n: 0.0, frames: 0, last: 0 });
                // 최근 관측 쪽으로 무게(오래된 평균이 새 관측을 막지 않게): 30 점 넘으면 이동 평균
                if e.n >= 30.0 {
                    let k = 29.0 / 30.0;
                    for i in 0..3 {
                        e.sum[i] *= k;
                        e.col[i] *= k;
                    }
                    e.n *= k;
                }
                for i in 0..3 {
                    e.sum[i] += p[i];
                    e.col[i] += c[i];
                }
                e.n += 1.0;
                if e.last != fr {
                    e.frames += 1;
                    e.last = fr;
                }
                n += 1;
            }
        }
        if n > 0 {
            self.changed = true;
        }
        n
    }
    /// 내보낼 칸: 세 장면 넘게 들어왔거나 방금(30 장 안) 들어온 것, 그리고 6 이웃 중 둘 이상이 차 있음(공중에 홀로 뜬 점 · 작은 덩어리를 거름)
    fn shown_at(&self, k: &(i32, i32, i32), s: &Surfel) -> bool {
        if !(s.frames >= 3 || self.frame.saturating_sub(s.last) <= 30) {
            return false;
        }
        let nb = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
            .iter()
            .filter(|d| self.cells.contains_key(&(k.0 + d.0, k.1 + d.1, k.2 + d.2)))
            .count();
        nb >= 2
    }
    fn shown(&self, s: &Surfel) -> bool {
        s.frames >= 3 || self.frame.saturating_sub(s.last) <= 30
    }
    fn pt(s: &Surfel) -> ([f32; 3], [u8; 3]) {
        let k = 1.0 / s.n;
        ([(s.sum[0] * k) as f32, (s.sum[1] * k) as f32, (s.sum[2] * k) as f32], [(s.col[0] * k) as u8, (s.col[1] * k) as u8, (s.col[2] * k) as u8])
    }
    /// 뷰어 조각 쓰기(바뀐 칸만, 원자적): 처음 · 지운 칸이 40,000 넘음 · 조각 200 개면 새 판(전체 한 조각, 옛 판 파일 지움),
    /// 아니면 바뀐 칸을 다음 조각으로. 돌려줌: 쓴 점 수
    pub fn flush(&mut self, dir: &std::path::Path) -> std::io::Result<usize> {
        let sd = dir.join("scene");
        std::fs::create_dir_all(&sd)?;
        let write = |p: std::path::PathBuf, pts: &[([f32; 3], [u8; 3])]| -> std::io::Result<()> {
            let tmp = p.with_extension("ply.tmp");
            std::fs::write(&tmp, common::img::ply(pts))?;
            std::fs::rename(&tmp, &p)
        };
        if self.run == 0 || self.removed > 40000 || self.chunks >= 200 {
            let old = self.run;
            self.run += 1;
            let pts: Vec<_> = self.cells.iter().filter(|(k, s)| self.shown_at(k, s)).map(|(_, s)| Self::pt(s)).collect();
            write(sd.join(format!("r{}_0.ply", self.run)), &pts)?;
            if old > 0 {
                for c in 0..200 {
                    let _ = std::fs::remove_file(sd.join(format!("r{old}_{c}.ply")));
                }
            }
            self.chunks = 1;
            self.removed = 0;
            self.dirty.clear();
            self.changed = false;
            return Ok(pts.len());
        }
        if self.dirty.is_empty() {
            return Ok(0);
        }
        let pts: Vec<_> = self.dirty.iter().filter_map(|k| self.cells.get(k).filter(|s| self.shown_at(k, s)).map(Self::pt)).collect();
        self.dirty.clear();
        self.changed = false;
        if pts.is_empty() {
            return Ok(0);
        }
        write(sd.join(format!("r{}_{}.ply", self.run, self.chunks)), &pts)?;
        self.chunks += 1;
        Ok(pts.len())
    }
    /// 여러 자세 스테레오 점(실제 기하): 무게 3, 두 장면 이상 본 것으로 침
    pub fn add_points(&mut self, pts: &[(kin::V3, [u8; 3])]) {
        let fr = self.frame;
        for (p, c) in pts {
            if !in_box(*p) {
                continue;
            }
            self.dirty.insert(key(*p));
            let e = self.cells.entry(key(*p)).or_insert(Surfel { sum: [0.0; 3], col: [0.0; 3], n: 0.0, frames: 0, last: 0 });
            for i in 0..3 {
                e.sum[i] += 3.0 * p[i];
                e.col[i] += 3.0 * c[i] as f64;
            }
            e.n += 3.0;
            e.frames = e.frames.max(3);
            e.last = fr;
            self.changed = true;
        }
    }
    /// 저장해 둔 점 지도(scene_points.ply)를 읽어 이어 감: 점마다 surfel 하나(무게 2, 두 장면 본 것으로)
    pub fn load_ply(&mut self, p: &std::path::Path) -> usize {
        let Ok(b) = std::fs::read(p) else { return 0 };
        let Some(i) = b.windows(11).position(|w| w == b"end_header\n").map(|i| i + 11) else { return 0 };
        let mut n = 0;
        for c in b[i..].chunks_exact(15) {
            let f = |k: usize| f32::from_le_bytes([c[k], c[k + 1], c[k + 2], c[k + 3]]) as f64;
            let q = [f(0), f(4), f(8)];
            let e = self.cells.entry(key(q)).or_insert(Surfel { sum: [0.0; 3], col: [0.0; 3], n: 0.0, frames: 0, last: 0 });
            for k in 0..3 {
                e.sum[k] += 2.0 * q[k];
                e.col[k] += 2.0 * c[12 + k] as f64;
            }
            e.n += 2.0;
            e.frames = e.frames.max(3);
            n += 1;
        }
        n
    }
    pub fn len(&self) -> usize {
        self.cells.values().filter(|s| self.shown(s)).count()
    }
    pub fn ply(&self) -> Vec<u8> {
        let pts: Vec<([f32; 3], [u8; 3])> = self.cells.iter().filter(|(k, s)| self.shown_at(k, s)).map(|(_, s)| Self::pt(s)).collect();
        common::img::ply(&pts)
    }
}

/// 물체 원시 점: 최근 관측 4 번의 마스크 점을 1.5 mm 칸 평균으로 합침(오래된 관측까지 쌓으면 자세 흔들림만큼 번짐). 옮겨지면 비움
#[derive(Default, Clone)]
pub struct ObjPoints {
    frames: std::collections::VecDeque<Vec<([f32; 3], [u8; 3])>>,
    cells: HashMap<(i32, i32, i32), ([f64; 3], [f64; 3], f64)>,
}
impl ObjPoints {
    pub fn add(&mut self, pts: &[([f32; 3], [u8; 3])]) {
        const C: f64 = 0.0015;
        self.frames.push_back(pts.to_vec());
        while self.frames.len() > 4 {
            self.frames.pop_front();
        }
        self.cells.clear();
        for f in &self.frames {
            for (p, c) in f {
                let k = ((p[0] as f64 / C).floor() as i32, (p[1] as f64 / C).floor() as i32, (p[2] as f64 / C).floor() as i32);
                let e = self.cells.entry(k).or_insert(([0.0; 3], [0.0; 3], 0.0));
                for i in 0..3 {
                    e.0[i] += p[i] as f64;
                    e.1[i] += c[i] as f64;
                }
                e.2 += 1.0;
            }
        }
    }
    pub fn clear(&mut self) {
        self.frames.clear();
        self.cells.clear();
    }
    pub fn points(&self) -> Vec<([f32; 3], [u8; 3])> {
        self.cells
            .values()
            .map(|(s, c, n)| ([(s[0] / n) as f32, (s[1] / n) as f32, (s[2] / n) as f32], [(c[0] / n) as u8, (c[1] / n) as u8, (c[2] / n) as u8]))
            .collect()
    }
    pub fn xyz(&self) -> Vec<[f64; 3]> {
        self.cells.values().map(|(s, _, n)| [s[0] / n, s[1] / n, s[2] / n]).collect()
    }
}

/// 물체 마스크 화소의 점(최대 4000, 마스크 가장자리 3 px 는 뺌: 경계 깊이가 섞임)
pub fn mask_points(
    rgb: &[u8], w: usize, d: &vision::seg::Det, cam: &kin::Pose, intr: &kin::Intr, depth: &dyn kin::DepthSource, h: f64,
) -> Vec<([f32; 3], [u8; 3])> {
    let mut out = vec![];
    let step = (((d.w() * d.h()) as f64 / 4000.0).sqrt().ceil() as usize).max(2);
    for y in (d.y0..d.y1).step_by(step) {
        for x in (d.x0..d.x1).step_by(step) {
            if !(d.at(x, y) && d.at(x.saturating_sub(3), y) && d.at(x + 3, y) && d.at(x, y.saturating_sub(3)) && d.at(x, y + 3)) {
                continue;
            }
            if let Some(p) = depth.point(cam, intr, x as f64 + 0.5, y as f64 + 0.5, h) {
                let o = (y * w + x) * 3;
                out.push(([p[0] as f32, p[1] as f32, p[2] as f32], [rgb[o], rgb[o + 1], rgb[o + 2]]));
            }
        }
    }
    out
}
