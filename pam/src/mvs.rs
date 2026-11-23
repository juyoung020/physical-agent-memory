//! 여러 자세 스테레오(plane sweep): 카메라 자세를 FK 로 정확히 아니까, 지금 사진과 최근 사진 둘(카메라 2–12 cm 떨어짐)을
//! 책상과 나란한 높이 평면들(z = 책상 + h, h = −4 … 200 mm, 2 mm 간격)로 맞대어 화소마다 가장 잘 맞는 높이를 고른다.
//! 맞춤 = 5×5 조각 NCC(밝기 · 대비에 둔감)의 두 이웃 평균. 무늬 없는 곳 · 애매한 곳은 버린다. 단안 깊이 없이 실제 높이가 나온다.

use kin::{Intr, Pose, V3};

/// 절반 해상도 회색 사진과 자세
pub struct Key {
    pub g: Vec<f32>,
    pub w: usize,
    pub h: usize,
    pub cam: Pose,
    pub intr: Intr,
    pub rgb: Vec<u8>,
}

impl Key {
    pub fn new(rgb: &[u8], w: usize, h: usize, cam: Pose, intr: Intr) -> Key {
        let (w2, h2) = (w / 2, h / 2);
        let mut g = vec![0f32; w2 * h2];
        let mut c = vec![0u8; w2 * h2 * 3];
        for y in 0..h2 {
            for x in 0..w2 {
                let mut s = [0u32; 3];
                for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    let o = ((2 * y + dy) * w + 2 * x + dx) * 3;
                    for k in 0..3 {
                        s[k] += rgb[o + k] as u32;
                    }
                }
                for k in 0..3 {
                    c[(y * w2 + x) * 3 + k] = (s[k] / 4) as u8;
                }
                g[y * w2 + x] = (s[0] + s[1] + s[2]) as f32 / 12.0;
            }
        }
        let intr2 = Intr { w: w2, h: h2, f: intr.f / 2.0, cx: intr.cx / 2.0, cy: intr.cy / 2.0 };
        Key { g, w: w2, h: h2, cam, intr: intr2, rgb: c }
    }
    fn sample(&self, u: f64, v: f64) -> Option<f32> {
        if u < 0.0 || v < 0.0 || u >= (self.w - 1) as f64 || v >= (self.h - 1) as f64 {
            return None;
        }
        let (x, y) = (u as usize, v as usize);
        let (fx, fy) = ((u - x as f64) as f32, (v - y as f64) as f32);
        let g = |xx: usize, yy: usize| self.g[yy * self.w + xx];
        Some((g(x, y) * (1.0 - fx) + g(x + 1, y) * fx) * (1.0 - fy) + (g(x, y + 1) * (1.0 - fx) + g(x + 1, y + 1) * fx) * fy)
    }
}

/// 이웃 고르기: 기준과 카메라 거리 2–12 cm, 보는 방향 차 35° 안, 거리 큰 순 둘
pub fn pick_neighbors<'a>(r: &Key, ring: &'a [Key]) -> Vec<&'a Key> {
    let fr = kin::col(&r.cam.r, 2);
    let mut c: Vec<(&Key, f64)> = ring
        .iter()
        .filter_map(|k| {
            let b = kin::norm(kin::sub(k.cam.p, r.cam.p));
            let ang = kin::dot(fr, kin::col(&k.cam.r, 2)).clamp(-1.0, 1.0).acos();
            ((0.02..0.12).contains(&b) && ang < 35f64.to_radians()).then_some((k, b))
        })
        .collect();
    c.sort_by(|a, b| b.1.total_cmp(&a.1));
    c.into_iter().take(2).map(|x| x.0).collect()
}

/// 기준 사진의 화소(절반 해상도 `step` 칸마다) 높이 고르기 → (세계 점, 색). `skip(u, v)` 는 원래 해상도 화소
pub fn sweep(r: &Key, nb: &[&Key], step: usize, skip: &dyn Fn(usize, usize) -> bool) -> Vec<(V3, [u8; 3])> {
    if nb.is_empty() {
        return vec![];
    }
    const R: i64 = 2; // 5×5
    let hs: Vec<f64> = (0..103).map(|k| -0.004 + 0.002 * k as f64).collect();
    let mut out = vec![];
    let n = ((2 * R + 1) * (2 * R + 1)) as f32;
    for v in ((R as usize + 2)..r.h - R as usize - 2).step_by(step) {
        for u in ((R as usize + 2)..r.w - R as usize - 2).step_by(step) {
            if skip(2 * u, 2 * v) {
                continue;
            }
            // 기준 조각: 평균 · 표준편차(무늬 없는 곳은 버림)
            let mut a = [0f32; 25];
            let mut k = 0;
            for dy in -R..=R {
                for dx in -R..=R {
                    a[k] = r.g[((v as i64 + dy) as usize) * r.w + (u as i64 + dx) as usize];
                    k += 1;
                }
            }
            let ma = a.iter().sum::<f32>() / n;
            let sa = (a.iter().map(|x| (x - ma) * (x - ma)).sum::<f32>() / n).sqrt();
            if sa < 4.0 {
                continue;
            }
            let ray = r.intr.ray(&r.cam, u as f64 + 0.5, v as f64 + 0.5);
            if ray[2] > -0.05 {
                continue;
            }
            let (mut best, mut second, mut bh) = (-2f32, -2f32, f64::NAN);
            let mut last_best_k = 0usize;
            for (ki, &hh) in hs.iter().enumerate() {
                let t = (kin::DESK_Z + hh - r.cam.p[2]) / ray[2];
                if t <= 0.02 {
                    continue;
                }
                let x = kin::add(r.cam.p, kin::scale(ray, t));
                let mut tot = 0f32;
                let mut cnt = 0;
                for q in nb {
                    // 조각 중심을 투영하고, 조각 화소는 이웃 사진에서 같은 칸 간격으로(작은 조각 · 가까운 시점이라 근사)
                    let Some((pu, pv, _)) = q.intr.project(&q.cam, x) else { continue };
                    let mut b = [0f32; 25];
                    let mut ok = true;
                    let mut k = 0;
                    for dy in -R..=R {
                        for dx in -R..=R {
                            match q.sample(pu - 0.5 + dx as f64, pv - 0.5 + dy as f64) {
                                Some(s) => b[k] = s,
                                None => ok = false,
                            }
                            k += 1;
                        }
                    }
                    if !ok {
                        continue;
                    }
                    let mb = b.iter().sum::<f32>() / n;
                    let sb = (b.iter().map(|x| (x - mb) * (x - mb)).sum::<f32>() / n).sqrt();
                    if sb < 1.0 {
                        continue;
                    }
                    let c: f32 = a.iter().zip(&b).map(|(x, y)| (x - ma) * (y - mb)).sum::<f32>() / (n * sa * sb);
                    tot += c;
                    cnt += 1;
                }
                if cnt < nb.len().min(2) {
                    continue; // 이웃 모두에서 보여야
                }
                let s = tot / cnt as f32;
                if s > best {
                    if ki > last_best_k + 2 {
                        second = best;
                    }
                    best = s;
                    bh = hh;
                    last_best_k = ki;
                } else if s > second && ki > last_best_k + 2 {
                    second = s;
                }
            }
            // 믿을 만한 높이: NCC 0.9 이상, 다른 높이(3 칸 넘게 떨어진)의 최고보다 0.15 넘게 높음
            if best < 0.9 || best - second < 0.15 || !bh.is_finite() {
                continue;
            }
            let t = (kin::DESK_Z + bh - r.cam.p[2]) / ray[2];
            let o = (v * r.w + u) * 3;
            out.push((kin::add(r.cam.p, kin::scale(ray, t)), [r.rgb[o], r.rgb[o + 1], r.rgb[o + 2]]));
        }
    }
    out
}
