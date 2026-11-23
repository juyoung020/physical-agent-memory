//! 책상 점 지도: 장면마다 손목 카메라 화소를 깊이 공급자(책상에 맞춘 단안 깊이, 없으면 책상 평면)로 책상 좌표에 올려
//! 4 mm 3D 칸 점 지도(칸마다 가장 새 점 · 색)에 쌓는다. 관측 광선이 지나간 칸은 비워 옮겨진 물체의 옛 점이 지워진다.
//! 원본 뷰어(sgview)가 읽는 PLY(`scene_points.ply`, 물체별 `objects/O<id>_points.ply`)로 쓴다.

use std::collections::HashMap;

pub const CELL: f64 = 0.004;

/// 3D 칸 점 지도: 칸(4 mm 정육면체)마다 가장 새 점 · 색. 관측 광선이 지나간 칸(맞은 점 1 cm 앞까지)은 비움 —
/// 옮겨진 물체의 옛 점이 지워지고(잔상 없음), 같은 칸은 새 관측으로 바뀐다.
#[derive(Default)]
pub struct HeightMap {
    cells: HashMap<(i32, i32, i32), ([f32; 3], [u8; 3])>,
    pub changed: bool,
}

/// 쓸 화소인가: 가장자리 8 px · 자기 마스크(집게) 밖
pub type Skip<'a> = &'a dyn Fn(usize, usize) -> bool;

fn key(p: kin::V3) -> (i32, i32, i32) {
    ((p[0] / CELL).floor() as i32, (p[1] / CELL).floor() as i32, (p[2] / CELL).floor() as i32)
}
fn in_box(p: kin::V3) -> bool {
    (-0.15..0.6).contains(&p[0]) && (-0.45..0.45).contains(&p[1]) && (kin::DESK_Z - 0.01..kin::DESK_Z + 0.25).contains(&p[2])
}

impl HeightMap {
    /// 장면 하나를 쌓는다: 3 px 마다 점, 9 px 마다 광선 비우기. 쌓은 점 수
    pub fn integrate(&mut self, rgb: &[u8], w: usize, h: usize, cam: &kin::Pose, intr: &kin::Intr, depth: &dyn kin::DepthSource, skip: Skip) -> usize {
        let mut n = 0;
        // 비우기: 카메라 → 맞은 점 1 cm 앞까지, 책상 상자 안 칸만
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
                    }
                    t += CELL;
                }
            }
        }
        for v in (8..h - 8).step_by(3) {
            for u in (8..w - 8).step_by(3) {
                if skip(u, v) {
                    continue;
                }
                let Some(p) = depth.point(cam, intr, u as f64 + 0.5, v as f64 + 0.5, 0.0) else { continue };
                if !in_box(p) {
                    continue;
                }
                let o = (v * w + u) * 3;
                self.cells.insert(key(p), ([p[0] as f32, p[1] as f32, p[2] as f32], [rgb[o], rgb[o + 1], rgb[o + 2]]));
                n += 1;
            }
        }
        if n > 0 {
            self.changed = true;
        }
        n
    }
    pub fn len(&self) -> usize {
        self.cells.len()
    }
    pub fn ply(&self) -> Vec<u8> {
        let pts: Vec<([f32; 3], [u8; 3])> = self.cells.values().copied().collect();
        common::img::ply(&pts)
    }
}

/// 물체 마스크 화소의 점(2 px 마다, 최대 4000)
pub fn mask_points(
    rgb: &[u8], w: usize, d: &vision::seg::Det, cam: &kin::Pose, intr: &kin::Intr, depth: &dyn kin::DepthSource, h: f64,
) -> Vec<([f32; 3], [u8; 3])> {
    let mut out = vec![];
    let step = (((d.w() * d.h()) as f64 / 4000.0).sqrt().ceil() as usize).max(2);
    for y in (d.y0..d.y1).step_by(step) {
        for x in (d.x0..d.x1).step_by(step) {
            if !d.at(x, y) {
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
