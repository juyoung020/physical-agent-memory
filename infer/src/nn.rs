//! 점 구름 가장 가까운 점 찾기(CPU): 고른 격자(칸 하나 = cell m)에 점 번호를 담고, 둘레 칸을 껍질마다 넓혀 가며 찾는다.
//! 완성 모양 정합 · 채점 · 평가가 같이 쓴다.
use std::collections::HashMap;

pub struct Grid {
    cell: f32,
    pts: Vec<[f32; 3]>,
    map: HashMap<(i32, i32, i32), Vec<u32>>,
    lo: [i32; 3],
    hi: [i32; 3],
}

impl Grid {
    pub fn new(pts: &[[f32; 3]], cell: f32) -> Grid {
        let mut map: HashMap<(i32, i32, i32), Vec<u32>> = HashMap::new();
        let (mut lo, mut hi) = ([i32::MAX; 3], [i32::MIN; 3]);
        for (i, p) in pts.iter().enumerate() {
            let c = Self::cell_of(p, cell);
            for (k, v) in [c.0, c.1, c.2].into_iter().enumerate() {
                lo[k] = lo[k].min(v);
                hi[k] = hi[k].max(v);
            }
            map.entry(c).or_default().push(i as u32);
        }
        Grid { cell, pts: pts.to_vec(), map, lo, hi }
    }
    fn cell_of(p: &[f32; 3], cell: f32) -> (i32, i32, i32) {
        ((p[0] / cell).floor() as i32, (p[1] / cell).floor() as i32, (p[2] / cell).floor() as i32)
    }
    pub fn len(&self) -> usize {
        self.pts.len()
    }
    pub fn is_empty(&self) -> bool {
        self.pts.is_empty()
    }
    pub fn point(&self, i: usize) -> [f32; 3] {
        self.pts[i]
    }
    /// 가장 가까운 점(번호, 거리). 점이 없으면 None
    pub fn nearest(&self, q: &[f32; 3]) -> Option<(usize, f32)> {
        self.nearest_within(q, f32::INFINITY)
    }
    /// lim(m) 안의 가장 가까운 점
    pub fn nearest_within(&self, q: &[f32; 3], lim: f32) -> Option<(usize, f32)> {
        if self.pts.is_empty() {
            return None;
        }
        let c = Self::cell_of(q, self.cell);
        let cc = [c.0, c.1, c.2];
        // 점 상자 전체를 덮는 껍질 수 · 거리 한계가 덮는 껍질 수 중 작은 쪽까지
        let cover = (0..3).map(|k| (cc[k] - self.lo[k]).abs().max((cc[k] - self.hi[k]).abs())).max().unwrap();
        let rmax = if lim.is_finite() { cover.min((lim / self.cell).ceil() as i32 + 1) } else { cover };
        let (mut best, mut bd) = (usize::MAX, f32::INFINITY);
        let visit = |x: i32, y: i32, z: i32, best: &mut usize, bd: &mut f32| {
            if let Some(v) = self.map.get(&(x, y, z)) {
                for &i in v {
                    let p = &self.pts[i as usize];
                    let d = (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2);
                    if d < *bd {
                        (*bd, *best) = (d, i as usize);
                    }
                }
            }
        };
        for r in 0..=rmax {
            // 껍질 r: 최대 좌표 차가 정확히 r 인 칸
            for dx in -r..=r {
                for dy in -r..=r {
                    if dx.abs() == r || dy.abs() == r {
                        for dz in -r..=r {
                            visit(c.0 + dx, c.1 + dy, c.2 + dz, &mut best, &mut bd);
                        }
                    } else {
                        visit(c.0 + dx, c.1 + dy, c.2 - r, &mut best, &mut bd);
                        if r > 0 {
                            visit(c.0 + dx, c.1 + dy, c.2 + r, &mut best, &mut bd);
                        }
                    }
                }
            }
            // 껍질 r 까지 다 봤으면 r·cell 안의 점은 모두 본 것
            if best != usize::MAX && bd.sqrt() <= r as f32 * self.cell {
                break;
            }
        }
        let d = bd.sqrt();
        (best != usize::MAX && d <= lim).then_some((best, d))
    }
}

/// 정해진 씨앗의 무작위 n 개 고르기(n 보다 적으면 모두). 같은 입력이면 늘 같은 결과
pub fn subsample(p: &[[f32; 3]], n: usize, seed: u64) -> Vec<[f32; 3]> {
    if p.len() <= n {
        return p.to_vec();
    }
    let mut idx: Vec<u32> = (0..p.len() as u32).collect();
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for i in 0..n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let j = i + (s % (p.len() - i) as u64) as usize;
        idx.swap(i, j);
    }
    idx[..n].iter().map(|&i| p[i as usize]).collect()
}
