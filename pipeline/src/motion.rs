//! 움직이는 것 찾기: 조금 전 깊이 장면이 빈 곳으로 본 자리에 지금 표면이 있으면, 그 표면은 그 사이 그리로 옮겨 온 것이다.
//!
//! 화소마다 지금 표면 점을 최근 WINDOW_S 초의 깊이 장면들에 투영한다: 어느 장면이든 그 점 너머를 봤으면(깊이가 [`step`] 넘게 더 멂) 그때 비어 있던 자리,
//! 바로 앞 장면에서도 같은 자리에 표면이 있었으면 이미 멈춘 것. 가려져 있었거나 화면 밖이던 자리는 모르는 자리라 움직임으로 치지 않는다.
//! 카메라가 지나가며 물체의 한쪽만 보여도(보이는 중심이 흘러도) 표면은 세계에서 제자리이므로 걸리지 않고, 분할 마스크 · 물체 번호 · 트랙에 기대지 않는다.
use crate::geom::{M3, V3, norm, sub};
use rayon::prelude::*;
use std::collections::VecDeque;

/// 견주는 앞 장면: 이 시간(s) 안
const WINDOW_S: f64 = 1.5;
/// 견주는 앞 장면 사이 간격(s): 바로 앞 장면도 이만큼은 앞서야 함(장면이 잦은 입력에서 천천히 옮기는 것도 보이게)
const GAP_S: f64 = 0.25;
/// 이보다 먼 표면은 보지 않음(m)
const FAR: f32 = 6.0;
/// 덩어리 최소 화소(3×3 열기 뒤) · 넓이(m²): 스테레오 깊이가 빈 곳 둘레에 내는 잘못된 조각(책상 거리에서 거의 모두 1 cm² 안)보다 큰 표면만
const MIN_PX: usize = 20;
const MIN_AREA: f64 = 4e-4;
/// 마스크 하나가 움직이는 물체: 깊이 화소 가운데 움직이는 화소 몫
const MASK_SHARE: f64 = 0.3;
/// 앞 장면의 덩어리와 같은 것으로 잇는 거리: 이 자리(m) + 이 속도(m/s) × 시간
const JOIN_M: f64 = 0.3;
const JOIN_V: f64 = 1.5;
/// 기억에 없는 움직이는 것의 번호 시작(지도 물체 번호와 겹치지 않게)
const FREE_ID: u32 = 1 << 30;

/// 빈 곳으로 치는 깊이 차(m): 카메라 자세 오차 POSE_M(실물 팔 훑기에서 가만히 있는 책상을 두 번 본 깊이 차의 99 % 가 이 안) +
/// 스테레오 깊이 잡음의 3 배(두 장면의 차라 √2, σ = 0.05 화소 · z² / (초점 거리 385 화소 · 두 눈 사이 0.05 m) = 0.0026 z²)
const POSE_M: f32 = 0.01;
fn step(z: f32) -> f32 {
    POSE_M + 0.011 * z * z
}

/// 앞 장면을 볼 때 둘레에서 가장 가까운 깊이를 찾는 반지름(화소): 지금 표면에서 POSE_M 이 화면에 보이는 크기 이상인 가장 작은 것.
/// 자세가 POSE_M 만큼 틀려도 물체 테두리 너머 · 비스듬한 면의 먼 쪽을 보고 비었다고 치지 않게
const RADII: [usize; 5] = [1, 2, 4, 8, 16];

/// 앞 장면: 반지름마다 둘레에서 가장 가까운 깊이([`nearest`])와 카메라
#[derive(Clone)]
struct Shot {
    t: f64,
    z: Vec<Vec<f32>>,
    p: V3,
    r: M3,
}

/// 움직이는 것 하나
#[derive(Clone, Debug)]
pub struct Mover {
    /// 지도 물체 번호, 기억에 없으면 제 번호(FREE_ID 부터)
    pub id: u32,
    pub t: f64,
    /// 움직이는 화소의 세계 점 중앙값
    pub c: V3,
    /// 움직이는 화소(영상 자리, 차례대로)
    pub px: Vec<u32>,
}

#[derive(Clone, Default)]
pub struct Motion {
    shots: VecDeque<Shot>,
    wh: (usize, usize),
    movers: Vec<Mover>,
    /// 최근 WINDOW_S 초 안에 움직인 것의 마지막 모습(번호 잇기)
    trail: Vec<Mover>,
    next: u32,
}

impl Motion {
    /// 지금 움직이는 것(마지막 장면)
    pub fn movers(&self) -> &[Mover] {
        &self.movers
    }

    /// 카메라 자세가 뛰거나 놓침: 앞 장면과 견줄 수 없음
    pub fn reset(&mut self) {
        self.shots.clear();
        self.movers.clear();
        self.trail.clear();
    }

    /// 장면 하나: k = (fx, fy, cx, cy), r = 카메라 → 세계, skip = 보지 않을 화소(집게 · 손), dets · ids = 이 장면 마스크와 그 관측이 들어간 지도 물체
    #[allow(clippy::too_many_arguments)]
    pub fn frame(&mut self, t: f64, k: [f64; 4], p: &V3, r: &M3, (w, h): (usize, usize), depth: impl Fn(usize) -> f32 + Sync, skip: impl Fn(usize) -> bool + Sync,
                 dets: &[crate::seg::Det], ids: &[Option<u32>]) {
        if self.wh != (w, h) || self.shots.back().is_some_and(|s| s.t > t) {
            self.reset();
            self.wh = (w, h);
        }
        while self.shots.front().is_some_and(|s| t - s.t > WINDOW_S + 1e-6) {
            self.shots.pop_front();
        }
        let z: Vec<f32> = (0..w * h).into_par_iter().with_min_len(w).map(&depth).collect();
        let blobs = self.blobs(t, k, p, r, &z, skip);
        self.name(t, blobs, &z, dets, ids);
        if self.shots.back().is_none_or(|s| t - s.t >= GAP_S - 1e-6) {
            self.shots.push_back(Shot { t, z: nearest(&z, w, h), p: *p, r: *r });
        }
    }

    /// 움직이는 화소 덩어리(3×3 열기, 8 이웃): 화소 자리와 세계 점 중앙값
    fn blobs(&self, t: f64, k: [f64; 4], p: &V3, r: &M3, z: &[f32], skip: impl Fn(usize) -> bool + Sync) -> Vec<(Vec<u32>, V3)> {
        let (w, h) = self.wh;
        // 지금 카메라 → 앞 장면 카메라(새 장면부터): 회전 · 자리
        let refs: Vec<(&Shot, [[f32; 3]; 3], [f32; 3])> = self.shots.iter().rev().filter(|s| t - s.t >= GAP_S - 1e-6).map(|s| {
            let d = sub(p, &s.p);
            let a = std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|n| s.r[n][i] * r[n][j]).sum::<f64>() as f32));
            (s, a, std::array::from_fn(|i| (0..3).map(|n| s.r[n][i] * d[n]).sum::<f64>() as f32))
        }).collect();
        let [fx, fy, cx, cy] = k.map(|v| v as f32);
        let on: Vec<bool> = z.par_iter().with_min_len(w).enumerate().map(|(i, &z)| {
            if z <= 0.0 || z > FAR {
                return false;
            }
            let c = [((i % w) as f32 - cx) / fx * z, ((i / w) as f32 - cy) / fy * z, z];
            let reach = POSE_M * fx / z;
            let level = RADII.iter().position(|&n| n as f32 >= reach).unwrap_or(RADII.len() - 1);
            let mut empty = false;
            for (n, (s, a, b)) in refs.iter().enumerate() {
                let q: [f32; 3] = std::array::from_fn(|i| a[i][0] * c[0] + a[i][1] * c[1] + a[i][2] * c[2] + b[i]);
                if q[2] <= 0.1 {
                    continue;
                }
                let (u, v) = ((q[0] / q[2] * fx + cx).round(), (q[1] / q[2] * fy + cy).round());
                if u < 0.0 || v < 0.0 || u >= w as f32 || v >= h as f32 {
                    continue;
                }
                let d = s.z[level][v as usize * w + u as usize];
                if d <= 0.0 {
                    continue;
                }
                // 바로 앞 장면에 이 표면이 있었음: 지금은 멈춰 있음
                if n == 0 && (d - q[2]).abs() <= step(q[2]) {
                    empty = false;
                    break;
                }
                if d > q[2] + step(q[2]) {
                    empty = true;
                    break;
                }
            }
            empty && !skip(i)
        }).collect();
        let (all, any) = (|m: &[bool], i: usize| near(i, w, h).is_some_and(|mut n| n.all(|j| m[j])), |m: &[bool], i: usize| near(i, w, h).is_some_and(|mut n| n.any(|j| m[j])));
        let core: Vec<bool> = (0..w * h).into_par_iter().with_min_len(w).map(|i| on[i] && all(&on, i)).collect();
        let mut open: Vec<bool> = (0..w * h).into_par_iter().with_min_len(w).map(|i| on[i] && any(&core, i)).collect();
        let mut out = vec![];
        for i in 0..w * h {
            if !std::mem::take(&mut open[i]) {
                continue;
            }
            let mut px = vec![i as u32];
            let mut n = 0;
            while n < px.len() {
                if let Some(q) = near(px[n] as usize, w, h) {
                    px.extend(q.filter(|&j| std::mem::take(&mut open[j])).map(|j| j as u32));
                }
                n += 1;
            }
            let area: f64 = px.iter().map(|&i| (z[i as usize] as f64).powi(2)).sum::<f64>() / (k[0] * k[1]);
            if px.len() < MIN_PX || area < MIN_AREA {
                continue;
            }
            px.sort_unstable();
            let c = std::array::from_fn(|a| {
                let mut v: Vec<f64> = px.iter().map(|&i| {
                    let z = z[i as usize] as f64;
                    let c = [((i as usize % w) as f64 - k[2]) / k[0] * z, ((i as usize / w) as f64 - k[3]) / k[1] * z, z];
                    p[a] + r[a][0] * c[0] + r[a][1] * c[1] + r[a][2] * c[2]
                }).collect();
                let m = v.len() / 2;
                *v.select_nth_unstable_by(m, |x, y| x.total_cmp(y)).1
            });
            out.push((px, c));
        }
        out.sort_by_key(|b| std::cmp::Reverse(b.0.len()));
        out
    }

    /// 덩어리에 번호를 붙인다: 조금 전 가까이서 움직이던 것의 지도 물체(들고 가는 동안 새 조각이 생겨도 처음 번호를 지킴), 이 장면에서 움직이는
    /// 마스크(MASK_SHARE)의 지도 물체, 조금 전 것의 제 번호, 새 번호 차례로.
    /// 번호가 같은 덩어리는 하나로(큰 것의 자리)
    fn name(&mut self, t: f64, blobs: Vec<(Vec<u32>, V3)>, z: &[f32], dets: &[crate::seg::Det], ids: &[Option<u32>]) {
        let w = self.wh.0;
        self.trail.retain(|m| t - m.t <= WINDOW_S);
        let mut now: Vec<Mover> = vec![];
        for (px, c) in blobs {
            let inside = |d: &crate::seg::Det| {
                let [x1, y1, x2, y2] = d.box_.map(|v| v as usize);
                px.iter().filter(|&&i| {
                    let (u, v) = (i as usize % w, i as usize / w);
                    u >= x1 && u < x2 && v >= y1 && v < y2 && d.mask[(v - y1) * (x2 - x1) + u - x1]
                }).count()
            };
            let held = dets.iter().zip(ids).filter_map(|(d, id)| {
                let n = inside(d);
                let [x1, y1, x2, _] = d.box_.map(|v| v as usize);
                let all = d.mask.iter().enumerate().filter(|&(i, &m)| m && z[(y1 + i / (x2 - x1)) * w + x1 + i % (x2 - x1)] > 0.0).count();
                (2 * n >= px.len() && n as f64 >= MASK_SHARE * all as f64).then_some((n, (*id)?))
            }).max_by_key(|x| x.0).map(|x| x.1);
            let was = self.trail.iter().map(|m| (norm(&sub(&m.c, &c)), m)).filter(|(d, m)| *d <= JOIN_M + JOIN_V * (t - m.t)).min_by(|a, b| a.0.total_cmp(&b.0)).map(|x| x.1.id);
            let id = was.filter(|&i| i < FREE_ID).or(held).or(was).unwrap_or_else(|| {
                self.next += 1;
                FREE_ID + self.next - 1
            });
            match now.iter_mut().find(|m| m.id == id) {
                Some(m) => m.px.extend(px),
                None => now.push(Mover { id, t, c, px }),
            }
        }
        self.trail.retain(|m| !now.iter().any(|n| n.id == m.id));
        self.trail.extend(now.iter().cloned());
        self.movers = now;
    }
}

/// 화소 i 와 여덟 이웃(가장자리 화소면 None)
fn near(i: usize, w: usize, h: usize) -> Option<impl Iterator<Item = usize>> {
    let (u, v) = (i % w, i / w);
    (u > 0 && v > 0 && u + 1 < w && v + 1 < h).then(|| (0..9).map(move |n| (v + n / 3 - 1) * w + u + n % 3 - 1))
}

/// RADII 마다 (2r+1)² 창 안에서 가장 가까운 깊이. 바로 이웃에 빈 화소가 있거나 가장자리면 0 = 모름(스테레오 깊이는 빈 곳 둘레에서 틀림)
fn nearest(z: &[f32], w: usize, h: usize) -> Vec<Vec<f32>> {
    let known: Vec<bool> = (0..w * h).into_par_iter().with_min_len(w).map(|i| near(i, w, h).is_some_and(|mut n| n.all(|j| z[j] > 0.0))).collect();
    let mut m: Vec<f32> = z.iter().map(|&z| if z > 0.0 { z } else { f32::INFINITY }).collect();
    let mut a = 0; // m 의 창 반지름
    RADII.iter().map(|&r| {
        // 반지름 a 창 네(처음은 아홉) 개를 겹쳐 반지름 r 창
        let off: &[isize] = if a == 0 { &[-1, 0, 1] } else { &[-(a as isize), a as isize] };
        let at = |v: usize, d: isize, n: usize| (v as isize + d).clamp(0, n as isize - 1) as usize;
        let row: Vec<f32> = (0..w * h).into_par_iter().with_min_len(w).map(|i| off.iter().map(|&d| m[i / w * w + at(i % w, d, w)]).fold(f32::INFINITY, f32::min)).collect();
        m = (0..w * h).into_par_iter().with_min_len(w).map(|i| off.iter().map(|&d| row[at(i / w, d, h) * w + i % w]).fold(f32::INFINITY, f32::min)).collect();
        a = r;
        m.iter().zip(&known).map(|(&z, &k)| if k { z } else { 0.0 }).collect()
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    const K: [f64; 4] = [100.0, 100.0, 80.0, 60.0];
    const W: usize = 160;
    const H: usize = 120;
    const EYE: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    /// 3 m 벽 앞 2 m 에 폭 0.4 m 판(왼쪽 끝 x0): 카메라가 x = cam 에서 본 깊이
    fn scene(cam: f64, x0: f64) -> Vec<f32> {
        (0..W * H).map(|i| {
            let x = ((i % W) as f64 - K[2]) / K[0] * 2.0 + cam;
            if x >= x0 && x < x0 + 0.4 && (30..90).contains(&(i / W)) { 2.0 } else { 3.0 }
        }).collect()
    }

    fn run(f: impl Fn(usize) -> (f64, f64), n: usize, dets: &[crate::seg::Det], ids: &[Option<u32>]) -> Vec<Vec<Mover>> {
        let mut m = Motion::default();
        (0..n).map(|i| {
            let (cam, x0) = f(i);
            let z = scene(cam, x0);
            m.frame(0.3 * i as f64, K, &[cam, 0.0, 0.0], &EYE, (W, H), |i| z[i], |_| false, dets, ids);
            m.movers().to_vec()
        }).collect()
    }

    /// 카메라가 지나가 한쪽부터 보이는 물체(보이는 중심이 흐름)는 가만히 있는 것
    #[test]
    fn camera_passing_a_still_object_sees_no_motion() {
        assert!(run(|i| (0.25 * i as f64 - 1.5, 0.6), 12, &[], &[]).iter().all(|m| m.is_empty()));
    }

    /// 카메라도 물체도 움직임: 옮기는 동안 한 번호로 이어지고, 멈추면 끝
    #[test]
    fn carried_object_moves_under_one_id_until_it_stops() {
        let r = run(|i| (0.05 * i as f64, -0.8 + 0.2 * i.min(5) as f64), 8, &[], &[]);
        for (i, m) in r.iter().enumerate().take(6).skip(1) {
            assert_eq!(m.len(), 1, "장면 {i}");
            assert_eq!(m[0].id, r[1][0].id);
            assert!((m[0].c[0] - (-0.6 + 0.2 * i as f64)).abs() < 0.25 && (m[0].c[2] - 2.0).abs() < 1e-6, "{:?}", m[0].c);
        }
        assert!(r[6].is_empty() && r[7].is_empty(), "멈춘 뒤");
    }

    /// 움직이는 마스크의 지도 물체 번호를 씀, 화면 거의 전체인 가만히 있는 마스크(벽)의 번호는 아님
    #[test]
    fn mover_takes_the_id_of_the_moving_mask() {
        let det = |b: [i32; 4]| crate::seg::Det { cls: 0, score: 1.0, box_: b, mask: vec![true; ((b[2] - b[0]) * (b[3] - b[1])) as usize], id: 0 };
        // 둘째 장면의 판: x = -0.6 .. -0.2 m → 화소 50 .. 70
        let r = run(|i| (0.0, -0.8 + 0.2 * i as f64), 2, &[det([0, 0, W as i32, H as i32]), det([50, 30, 70, 90])], &[Some(3), Some(7)]);
        assert_eq!(r[1].iter().map(|m| m.id).collect::<Vec<_>>(), vec![7]);
    }
}
