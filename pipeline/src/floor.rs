//! 바닥 지도: 물체가 서는 면의 높이를 자리마다(CELL 칸). 책상은 한 높이가 아니다: 나무 위에 깔린 매트가 몇 mm 높아, 책상 하나의 높이로 자르면
//! 매트 점이 물체에 붙고(물체 점의 16–47 %) 매트 조각이 물체로 기록된다.
//!
//! 장면마다 어느 검출의 마스크도 · 로봇도 · 손도 아닌 점으로 칸의 높이를 한 번 잰다. 칸의 높이 = 장면마다 잰 값의 중앙값, 퍼짐 = 1.4826 × MAD.
//! 마스크에 덮인 장면이 그렇지 않은 장면보다 많은 칸은 물체가 있는 자리라 바닥으로 치지 않는다. 물체가 가린 자리의 높이는 가장 가까운 잰 칸의 것
//! (매트와 나무에 걸친 물체는 밑의 점마다 제 쪽 면)이고, 그 둘레의 잰 칸들이
//! 서로 다른 만큼 퍼진다. 잰 곳에서 먼 자리는 이 지도에서 그만큼 떨어진 칸끼리 높이가 다른 만큼([`apart`]).
//! 책상 하나의 높이는 아무것도 재기 전의 처음 값.

use crate::geom::*;

/// 칸(m)
pub const CELL: f64 = 0.01;
/// 받은 책상 높이에서 이만큼(m) 안의 점만 바닥 후보
const BAND: f64 = 0.02;
/// 깊이 점 간격(화소)
const STEP: usize = 4;
/// 칸마다 들고 있는 최근 값 수
const HIST: usize = 15;
/// 잰 자리 둘레로 채워 두는 너비(칸). 그 밖은 가장자리 칸에서 거리만큼 더 퍼진 값
const EDGE: i32 = 10;
/// 장면 사이 퍼짐을 믿는 장면 수. 그 전에는 다른 칸들의 중앙값, 그것도 없으면 FIRST_SD
const SURE: usize = 3;
/// 장면 사이 퍼짐을 아직 모를 때의 값(σ, m): 0.25 m 에서 5 mm + 거리의 1 % 를 99.9 % 로 본 것
const FIRST_SD: f64 = 0.0023;
/// 파일을 내는 가장 짧은 사이(초)
const WRITE_S: f64 = 1.0;
/// 정규분포 99.9 % 배수
const CONF: f64 = 3.3;

#[derive(Default, Clone)]
struct Cell {
    z: Vec<f32>,
    /// 칸 안 점들의 퍼짐(σ)을 장면마다
    sd: Vec<f32>,
    /// 바닥으로 잰 장면 수 · 마스크에 덮인 장면 수
    n: u32,
    hid: u32,
}

fn mid(v: &[f32]) -> f32 {
    let mut s = v.to_vec();
    s.sort_unstable_by(f32::total_cmp);
    s[s.len() / 2]
}

/// 자리의 바닥: 높이(지도 z) · 퍼짐(σ), m
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct At {
    pub z: f64,
    pub sd: f64,
}
impl At {
    /// 면의 점이 잡음으로 닿는 높이: 이보다 높아야 물체의 점
    pub fn top(&self) -> f64 {
        self.z + CONF * self.sd
    }
    /// d 칸 떨어진 자리에서 가져온 값: 그 거리에서 높이가 다른 만큼 더 퍼짐
    fn further(self, apart: &[f64], d: i32) -> At {
        let v = apart.get((d as usize).min(apart.len().saturating_sub(1))).copied().unwrap_or(0.0);
        At { sd: (self.sd * self.sd + v).sqrt(), ..self }
    }
}

/// 칸 거리마다(0, 1, 2, …) 잰 칸끼리 높이가 다른 분산(m²): 축을 따라 그만큼 떨어진 짝의 제곱평균(매트 가장자리의 단차도 들어감),
/// 거리와 함께 줄지 않게
fn apart(m: &FastMap<(i32, i32), f64>, most: i32) -> Vec<f64> {
    let mut out = vec![0.0f64];
    for d in 1..=most {
        let e: Vec<f64> = m.iter().flat_map(|(k, z)| [(k.0 + d, k.1), (k.0, k.1 + d)].into_iter().filter_map(|q| m.get(&q)).map(move |y| (y - z) * (y - z))).collect();
        let v = if e.is_empty() { 0.0 } else { e.iter().sum::<f64>() / e.len() as f64 };
        out.push(v.max(*out.last().unwrap()));
    }
    out
}

/// 칸마다 채운 바닥(잰 칸 + 가장 가까운 잰 칸)
#[derive(Default)]
pub struct Filled {
    x0: i32,
    y0: i32,
    w: i32,
    h: i32,
    at: Vec<Option<At>>,
    apart: Vec<f64>,
}
impl Filled {
    /// 자리의 바닥. 하나라도 쟀으면 늘 값이 있음(멀면 퍼짐이 큼)
    pub fn at(&self, x: f64, y: f64) -> Option<At> {
        if self.at.is_empty() {
            return None;
        }
        let (i, j) = ((x / CELL).floor() as i32 - self.x0, (y / CELL).floor() as i32 - self.y0);
        let (a, b) = (i.clamp(0, self.w - 1), j.clamp(0, self.h - 1));
        self.at[(b * self.w + a) as usize].map(|f| f.further(&self.apart, (i - a).abs() + (j - b).abs()))
    }

    /// 물체 하나가 덮은 자리들의 바닥: 칸마다의 높이의 중앙값과, 칸의 퍼짐 · 칸끼리 다른 만큼을 합친 퍼짐(두 면에 걸치면 넓다)
    pub fn under(&self, foot: impl Iterator<Item = (f64, f64)>) -> Option<At> {
        let c: std::collections::BTreeSet<(i32, i32)> = foot.map(|(x, y)| ((x / CELL).floor() as i32, (y / CELL).floor() as i32)).collect();
        let v: Vec<At> = c.iter().filter_map(|c| self.at((c.0 as f64 + 0.5) * CELL, (c.1 as f64 + 0.5) * CELL)).collect();
        if v.is_empty() {
            return None;
        }
        let z = mid(&v.iter().map(|f| f.z as f32).collect::<Vec<_>>()) as f64;
        let var = v.iter().map(|f| f.sd * f.sd + (f.z - z).powi(2)).sum::<f64>() / v.len() as f64;
        Some(At { z, sd: var.sqrt() })
    }
}

#[derive(Default)]
#[derive(Clone)]
pub struct Floor {
    cells: FastMap<(i32, i32), Cell>,
    now: std::sync::Arc<Filled>,
    /// 마지막으로 낸 파일의 칸들과 그 시각
    wrote: FastMap<(i32, i32), f64>,
    wrote_t: f64,
}

impl Floor {
    pub fn now(&self) -> std::sync::Arc<Filled> {
        self.now.clone()
    }

    /// 장면 하나. state(화소): None = 안 씀(로봇 · 손), Some(true) = 마스크에 덮임. desk: 책상 하나의 높이(지도 z)
    #[allow(clippy::too_many_arguments)]
    pub fn frame(&mut self, depth: &crate::depth::Depth, [fx, fy, cx, cy]: [f64; 4], w: usize, h: usize, r: &M3, pwc: &V3, min_d: f64, max_d: f64, desk: f64, state: impl Fn(usize) -> Option<bool>) {
        let mut got: FastMap<(i32, i32), (Vec<f32>, u32)> = FastMap::default();
        for v in (STEP / 2..h).step_by(STEP) {
            for u in (STEP / 2..w).step_by(STEP) {
                let i = v * w + u;
                let z = depth.at(i) as f64;
                if !(z > min_d && z < max_d) {
                    continue;
                }
                let Some(hid) = state(i) else { continue };
                let q = add(&mv(r, &[(u as f64 - cx) / fx * z, (v as f64 - cy) / fy * z, z]), pwc);
                let e = got.entry(((q[0] / CELL).floor() as i32, (q[1] / CELL).floor() as i32)).or_default();
                if hid || (q[2] - desk).abs() >= BAND {
                    e.1 += 1;
                } else {
                    e.0.push(q[2] as f32);
                }
            }
        }
        for (k, (z, hid)) in got {
            let c = self.cells.entry(k).or_default();
            if hid as usize >= z.len() {
                c.hid += 1;
                continue;
            }
            let m = mid(&z);
            let sd = 1.4826 * mid(&z.iter().map(|x| (x - m).abs()).collect::<Vec<_>>());
            c.n += 1;
            for (v, x) in [(&mut c.z, m), (&mut c.sd, sd)] {
                if v.len() == HIST {
                    v.remove(0);
                }
                v.push(x);
            }
        }
        self.fill();
    }

    /// 잰 칸의 바닥. 퍼짐 = 장면 사이 퍼짐과 칸 안 퍼짐의 합, 깊이 한 단(1 mm)의 반올림이 바닥
    fn measured(&self) -> Vec<((i32, i32), At, u32)> {
        let over = |c: &Cell| {
            let z = mid(&c.z);
            1.4826 * mid(&c.z.iter().map(|x| (x - z).abs()).collect::<Vec<_>>())
        };
        let sure: Vec<f32> = self.cells.values().filter(|c| c.n > c.hid && c.z.len() >= SURE).map(over).collect();
        let usual = if sure.is_empty() { FIRST_SD } else { mid(&sure) as f64 };
        let mut v: Vec<_> = self.cells.iter().filter(|(_, c)| c.n > c.hid).map(|(k, c)| {
            // 몇 장뿐인 칸의 퍼짐은 우연히 작을 수 있어 다른 칸들의 것보다 작게 보지 않음
            let o = if c.z.len() < SURE { usual } else { (over(c) as f64).max(usual) };
            let within = mid(&c.sd) as f64;
            (*k, At { z: mid(&c.z) as f64, sd: (o * o + within * within + 1e-6 / 12.0).sqrt() }, c.n)
        }).collect();
        v.sort_unstable_by_key(|x| x.0);
        v
    }

    fn fill(&mut self) {
        let m = self.measured();
        let Some(first) = m.first() else { return };
        let b = m.iter().fold((first.0.0, first.0.0, first.0.1, first.0.1), |b, (k, _, _)| (b.0.min(k.0), b.1.max(k.0), b.2.min(k.1), b.3.max(k.1)));
        let (x0, y0, w, h) = (b.0 - EDGE, b.2 - EDGE, b.1 - b.0 + 1 + 2 * EDGE, b.3 - b.2 + 1 + 2 * EDGE);
        let apart = apart(&m.iter().map(|x| (x.0, x.1.z)).collect(), w.max(h));
        let mut at = vec![None; (w * h) as usize];
        let mut far = vec![0; (w * h) as usize];
        // 잰 칸에서 넓혀 가장 가까운 것으로(네 이웃 차례, 같은 거리면 먼저 닿은 것)
        let mut q = std::collections::VecDeque::new();
        for (k, a, _) in &m {
            let i = ((k.1 - y0) * w + k.0 - x0) as usize;
            at[i] = Some(*a);
            q.push_back((k.0 - x0, k.1 - y0, 0));
        }
        while let Some((x, y, d)) = q.pop_front() {
            // 가져오는 값은 잰 칸의 것 그대로 두고 거리는 끝에 한 번 더함
            let a = at[(y * w + x) as usize];
            far[(y * w + x) as usize] = d;
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let (i, j) = (x + dx, y + dy);
                if i >= 0 && j >= 0 && i < w && j < h && at[(j * w + i) as usize].is_none() {
                    at[(j * w + i) as usize] = a;
                    q.push_back((i, j, d + 1));
                }
            }
        }
        // 물체에 가린 자리: 그 둘레(가장 가까운 잰 칸보다 한 칸 더)의 잰 칸들이 서로 다른 만큼 퍼짐. 한 면 위면 좁고, 매트 가장자리에 걸치면 넓다
        let got: FastMap<(i32, i32), f64> = m.iter().map(|x| ((x.0.0 - x0, x.0.1 - y0), x.1.z)).collect();
        for (i, a) in at.iter_mut().enumerate() {
            let (x, y, d) = (i as i32 % w, i as i32 / w, far[i]);
            let Some(f) = a.filter(|_| d > 0) else { continue };
            if d > EDGE {
                *a = Some(f.further(&apart, d));
                continue;
            }
            let (mut s, mut n) = (0.0, 0.0);
            for v in y - d - 1..=y + d + 1 {
                for u in x - d - 1..=x + d + 1 {
                    if let Some(z) = got.get(&(u, v)).filter(|_| (u - x).abs() + (v - y).abs() <= d + 1) {
                        (s, n) = (s + (z - f.z).powi(2), n + 1.0);
                    }
                }
            }
            *a = Some(At { sd: (f.sd * f.sd + if n > 0.0 { s / n } else { 0.0 }).sqrt(), ..f });
        }
        self.now = std::sync::Arc::new(Filled { x0, y0, w, h, at, apart });
    }

    /// 새로 잰 칸이 있거나 어느 칸이 제 퍼짐보다 많이 달라졌으면 파일 내용(1 초에 한 번까지, t: 장면 시각). 잰 칸만 값이 있고 나머지는 null
    pub fn file(&mut self, t: f64) -> Option<serde_json::Value> {
        if (t - self.wrote_t).abs() < WRITE_S {
            return None;
        }
        let m = self.measured();
        if m.is_empty() || (m.len() == self.wrote.len() && m.iter().all(|(k, a, _)| self.wrote.get(k).is_some_and(|z| (z - a.z).abs() <= a.sd))) {
            return None;
        }
        self.wrote = m.iter().map(|x| (x.0, x.1.z)).collect();
        self.wrote_t = t;
        let b = m.iter().fold((i32::MAX, i32::MIN, i32::MAX, i32::MIN), |b, (k, _, _)| (b.0.min(k.0), b.1.max(k.0), b.2.min(k.1), b.3.max(k.1)));
        let (w, h) = ((b.1 - b.0 + 1) as usize, (b.3 - b.2 + 1) as usize);
        let (mut z, mut sd, mut n) = (vec![serde_json::Value::Null; w * h], vec![serde_json::Value::Null; w * h], vec![0u32; w * h]);
        let mm = |x: f64| serde_json::json!((x * 1e4).round() / 10.0);
        for (k, a, c) in &m {
            let i = (k.1 - b.2) as usize * w + (k.0 - b.0) as usize;
            (z[i], sd[i], n[i]) = (mm(a.z), mm(a.sd), *c);
        }
        Some(serde_json::json!({
            "version": 1,
            "frame": "same as objects[].pos: metres, x forward, y left, z up",
            "origin": [b.0 as f64 * CELL, b.2 as f64 * CELL], "cell": CELL, "w": w, "h": h,
            "order": "index = row * w + col; cell (col, row) covers x = origin[0] + col * cell .. + cell, y = origin[1] + row * cell .. + cell",
            "z_mm": z, "sd_mm": sd, "n": n,
            "unseen": "z_mm and sd_mm null, n 0",
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 320;
    const H: usize = 240;
    const K: [f64; 4] = [307.0, 307.0, 160.0, 120.0];
    const DOWN: M3 = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];

    /// 0.35 m 위에서 똑바로 본 깊이: 나무 0, x > 0.3 은 5 mm 매트, 경계(x = 0.3)에 걸친 물체(높이 2 cm, 화소는 마스크)
    fn look() -> (crate::depth::Depth, Vec<bool>, V3) {
        let cam = [0.3, 0.0, 0.35];
        let mut mask = vec![false; W * H];
        let d: Vec<u16> = (0..W * H).map(|i| {
            let ray = [((i % W) as f64 - K[2]) / K[0], -((i / W) as f64 - K[3]) / K[1]];
            let (x, y) = (cam[0] + ray[0] * cam[2], cam[1] + ray[1] * cam[2]);
            let on = (0.27..0.33).contains(&x) && y.abs() < 0.04;
            mask[i] = on;
            ((cam[2] - if on { 0.02 } else if x > 0.3 { 0.005 } else { 0.0 }) * 1000.0).round() as u16
        }).collect();
        (crate::depth::Depth::Raw { d: d.into(), per_m: 1000.0, model: false }, mask, cam)
    }

    #[test]
    fn a_mat_has_its_own_height_and_an_object_across_its_edge_has_both() {
        let (d, mask, cam) = look();
        let mut f = Floor::default();
        for _ in 0..3 {
            f.frame(&d, K, W, H, &DOWN, &cam, 0.1, 1.2, 0.0, |i| Some(mask[i]));
        }
        let g = f.now();
        let z = |x: f64, y: f64| (g.at(x, y).unwrap().z * 1000.0).round();
        assert_eq!((z(0.2, 0.0), z(0.4, 0.0)), (0.0, 5.0));
        // 물체 밑: 제 쪽의 면
        assert_eq!((z(0.275, 0.0), z(0.325, 0.0)), (0.0, 5.0));
        assert!(g.at(0.4, 0.0).unwrap().top() < 0.0085);
        // 물체 하나의 값: 매트 위에 다 있으면 매트의 것, 가장자리에 걸치면 두 높이의 차만큼 퍼짐
        let on = |x0: i32| g.under((0..8).map(|i| (0.005 + 0.01 * (x0 + i) as f64, 0.0))).unwrap();
        let (one, two) = (on(37), on(26));
        assert!((one.z - 0.005).abs() < 5e-4 && one.sd < 0.0011, "{} {}", one.z, one.sd);
        assert!(two.sd > 0.002, "{} {}", two.z, two.sd);
        // 재지 않은 먼 자리도 값은 있고 퍼짐이 큼, 아무것도 재기 전에는 없음
        let (near, away) = (g.at(0.4, 0.0).unwrap().sd, g.at(2.0, 0.0).unwrap().sd);
        assert!(away > 0.002 && away > near, "{near} {away}");
        assert!(Filled::default().at(0.0, 0.0).is_none());
        // 파일: 한 번 내고, 그대로면 다시 내지 않음. 물체 자리는 비어 있음
        let j = f.file(10.0).unwrap();
        let (w, o) = (j["w"].as_u64().unwrap() as usize, &j["origin"]);
        let at = |x: f64, y: f64| ((y - o[1].as_f64().unwrap()) / CELL).floor() as usize * w + ((x - o[0].as_f64().unwrap()) / CELL).floor() as usize;
        assert!(j["z_mm"][at(0.405, 0.005)].as_f64().unwrap() == 5.0 && j["z_mm"][at(0.305, 0.005)].is_null() && j["n"][at(0.305, 0.005)] == 0);
        assert!(f.file(10.5).is_none() && f.file(12.0).is_none());
        // 매트를 걷어 낸 자리: 칸이 제 퍼짐보다 달라지면 다시 냄
        let flat = crate::depth::Depth::Raw { d: vec![350u16; W * H].into(), per_m: 1000.0, model: false };
        for _ in 0..HIST {
            f.frame(&flat, K, W, H, &DOWN, &cam, 0.1, 1.2, 0.0, |_| Some(false));
        }
        assert!(f.file(13.0).is_some());
    }
}
