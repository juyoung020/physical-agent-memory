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
        let intr2 = intr.scaled(0.5);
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

/// 이웃 고르기: 카메라 거리 1.5–10 cm, 보는 방향 차 30° 안, 책상 평면 겹침 50 % 이상 중 겹침 × (기준선 4 cm 근처) 점수 상위 셋
pub fn pick_neighbors<'a>(r: &Key, ring: &'a [Key]) -> Vec<&'a Key> {
    let fr = kin::col(&r.cam.r, 2);
    // 겹침: 기준 사진 5×5 격자 화소의 책상 평면 점이 이웃 사진 안에 들어가는 비율
    let grid: Vec<V3> = (0..25)
        .filter_map(|k| {
            let (u, v) = ((k % 5) as f64 * 0.2 + 0.1, (k / 5) as f64 * 0.2 + 0.1);
            let ry = r.intr.ray(&r.cam, u * r.w as f64, v * r.h as f64);
            (ry[2] < -0.05).then(|| kin::add(r.cam.p, kin::scale(ry, (kin::DESK_Z - r.cam.p[2]) / ry[2])))
        })
        .collect();
    let mut c: Vec<(&Key, f64)> = ring
        .iter()
        .filter_map(|k| {
            let b = kin::norm(kin::sub(k.cam.p, r.cam.p));
            let ang = kin::dot(fr, kin::col(&k.cam.r, 2)).clamp(-1.0, 1.0).acos();
            if !(0.015..0.10).contains(&b) || ang > 30f64.to_radians() || grid.is_empty() {
                return None;
            }
            let inside = grid
                .iter()
                .filter(|p| k.intr.project(&k.cam, **p).is_some_and(|(u, v, _)| u > 4.0 && v > 4.0 && u < k.w as f64 - 4.0 && v < k.h as f64 - 4.0))
                .count() as f64
                / grid.len() as f64;
            // 점수: 겹침 × 기준선이 4 cm 근처일수록
            (inside >= 0.5).then_some((k, inside * (-((b - 0.04) / 0.03).powi(2)).exp()))
        })
        .collect();
    c.sort_by(|a, b| b.1.total_cmp(&a.1));
    c.into_iter().take(3).map(|x| x.0).collect()
}

/// 기준 사진의 화소(절반 해상도 `step` 칸마다) 높이 고르기 → (세계 점, 색). `skip(u, v)` 는 원래 해상도 화소
pub fn sweep(r: &Key, nb: &[&Key], step: usize, skip: &dyn Fn(usize, usize) -> bool) -> Vec<(V3, [u8; 3])> {
    let mut out = vec![];
    sweep_each(r, nb, step, skip, &mut |u, v, best, margin, bh, ray| {
        // 믿을 만한 높이: NCC 0.9 이상, 다른 높이(3 칸 넘게 떨어진)의 최고보다 0.15 넘게 높음
        if best < 0.9 || margin < 0.15 {
            return;
        }
        let t = (kin::DESK_Z + bh - r.cam.p[2]) / ray[2];
        let o = (v * r.w + u) * 3;
        out.push((kin::add(r.cam.p, kin::scale(ray, t)), [r.rgb[o], r.rgb[o + 1], r.rgb[o + 2]]));
    });
    out
}

/// 화소마다(무늬 있고 이웃 둘 이상이 본 곳) 가장 잘 맞는 높이: f(u, v, 최고 NCC, 다른 높이 최고와의 차, 높이, 광선)
pub fn sweep_each(r: &Key, nb: &[&Key], step: usize, skip: &dyn Fn(usize, usize) -> bool, f: &mut dyn FnMut(usize, usize, f32, f32, f64, V3)) {
    if nb.is_empty() {
        return;
    }
    const R: i64 = 2; // 5×5
    let hs: Vec<f64> = (0..103).map(|k| -0.004 + 0.002 * k as f64).collect();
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
                    // 조각 중심과 오른쪽 · 아래 한 칸의 평면 위 점을 이웃 사진에 투영 → 조각을 아핀으로 옮김(이웃이 광축 둘레로 돌아도 맞음)
                    let Some((pu, pv, _)) = q.intr.project(&q.cam, x) else { continue };
                    let on_plane = |du: f64, dv: f64| -> Option<(f64, f64)> {
                        let ry = r.intr.ray(&r.cam, u as f64 + 0.5 + du, v as f64 + 0.5 + dv);
                        let tt = (kin::DESK_Z + hh - r.cam.p[2]) / ry[2];
                        q.intr.project(&q.cam, kin::add(r.cam.p, kin::scale(ry, tt))).map(|(a, b, _)| (a - pu, b - pv))
                    };
                    let (Some(ex), Some(ey)) = (on_plane(1.0, 0.0), on_plane(0.0, 1.0)) else { continue };
                    let mut b = [0f32; 25];
                    let mut ok = true;
                    let mut k = 0;
                    for dy in -R..=R {
                        for dx in -R..=R {
                            match q.sample(pu - 0.5 + ex.0 * dx as f64 + ey.0 * dy as f64, pv - 0.5 + ex.1 * dx as f64 + ey.1 * dy as f64) {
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
                    continue; // 이웃 둘 이상에서 보여야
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
            if bh.is_finite() {
                f(u, v, best, best - second, bh, ray);
            }
        }
    }
}

/// 기선을 고른 이웃: 카메라 거리 bmin–bmax, 보는 방향 차 30° 안, 책상 평면 겹침 50 % 이상 중 기선이 큰 순 셋
/// (기선이 클수록 높이 1 mm 당 시차가 커서 낮은 물체 높이가 잘 나옴)
pub fn pick_wide<'a>(r: &Key, ring: &'a [Key], bmin: f64, bmax: f64) -> Vec<&'a Key> {
    let fr = kin::col(&r.cam.r, 2);
    let grid: Vec<V3> = (0..25)
        .filter_map(|k| {
            let (u, v) = ((k % 5) as f64 * 0.2 + 0.1, (k / 5) as f64 * 0.2 + 0.1);
            let ry = r.intr.ray(&r.cam, u * r.w as f64, v * r.h as f64);
            (ry[2] < -0.05).then(|| kin::add(r.cam.p, kin::scale(ry, (kin::DESK_Z - r.cam.p[2]) / ry[2])))
        })
        .collect();
    let mut c: Vec<(&Key, f64)> = ring
        .iter()
        .filter_map(|k| {
            let b = kin::norm(kin::sub(k.cam.p, r.cam.p));
            let ang = kin::dot(fr, kin::col(&k.cam.r, 2)).clamp(-1.0, 1.0).acos();
            if !(bmin..bmax).contains(&b) || ang > 30f64.to_radians() || grid.is_empty() {
                return None;
            }
            let inside = grid.iter().filter(|p| k.intr.project(&k.cam, **p).is_some_and(|(u, v, _)| u > 4.0 && v > 4.0 && u < k.w as f64 - 4.0 && v < k.h as f64 - 4.0)).count() as f64 / grid.len() as f64;
            (inside >= 0.5).then_some((k, b))
        })
        .collect();
    c.sort_by(|a, b| b.1.total_cmp(&a.1));
    c.into_iter().take(3).map(|x| x.0).collect()
}

/// 정면 평행 깊이 평면 훑기(카메라 광축 거리 0.08–1.2 m, 로그 간격 80 평면): 책상과 나란하지 않은 면(모니터 · 세로 구조)도 됨.
/// 화소(절반 해상도 `step` 칸마다)마다 믿을 만한(NCC ≥ 0.85, 다른 깊이 최고보다 0.1 넘게) 깊이 → f(u, v, 깊이 m)
pub fn sweep_depth(r: &Key, nb: &[&Key], step: usize, f: &mut dyn FnMut(usize, usize, f64)) {
    if nb.is_empty() {
        return;
    }
    const R: i64 = 2;
    let n = ((2 * R + 1) * (2 * R + 1)) as f32;
    let ds: Vec<f64> = (0..80).map(|k| 0.08 * (1.2f64 / 0.08).powf(k as f64 / 79.0)).collect();
    for v in ((R as usize + 2)..r.h - R as usize - 2).step_by(step) {
        for u in ((R as usize + 2)..r.w - R as usize - 2).step_by(step) {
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
            if sa < 5.0 {
                continue;
            }
            let pt = |du: f64, dv: f64, d: f64| kin::add(r.cam.p, kin::mv(&r.cam.r, kin::scale(r.intr.cam_dir(u as f64 + 0.5 + du, v as f64 + 0.5 + dv), d)));
            let (mut best, mut second, mut bd, mut bk) = (-2f32, -2f32, f64::NAN, 0usize);
            for (ki, &d) in ds.iter().enumerate() {
                let x = pt(0.0, 0.0, d);
                let (mut tot, mut cnt) = (0f32, 0);
                for q in nb {
                    let Some((pu, pv, _)) = q.intr.project(&q.cam, x) else { continue };
                    let off = |du: f64, dv: f64| q.intr.project(&q.cam, pt(du, dv, d)).map(|(a, b, _)| (a - pu, b - pv));
                    let (Some(ex), Some(ey)) = (off(1.0, 0.0), off(0.0, 1.0)) else { continue };
                    let mut b = [0f32; 25];
                    let mut ok = true;
                    let mut k = 0;
                    for dy in -R..=R {
                        for dx in -R..=R {
                            match q.sample(pu - 0.5 + ex.0 * dx as f64 + ey.0 * dy as f64, pv - 0.5 + ex.1 * dx as f64 + ey.1 * dy as f64) {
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
                    tot += a.iter().zip(&b).map(|(x, y)| (x - ma) * (y - mb)).sum::<f32>() / (n * sa * sb);
                    cnt += 1;
                }
                if cnt == 0 {
                    continue;
                }
                let s = tot / cnt as f32;
                if s > best {
                    if ki > bk + 2 {
                        second = best;
                    }
                    best = s;
                    bd = d;
                    bk = ki;
                } else if s > second && ki > bk + 2 {
                    second = s;
                }
            }
            if best >= ncc_min() && best - second >= margin_min() && bd.is_finite() {
                f(2 * u + 1, 2 * v + 1, bd);
            }
        }
    }
}

fn ncc_min() -> f32 {
    std::env::var("PAM_STEREO_NCC").ok().and_then(|s| s.parse().ok()).unwrap_or(0.85)
}
fn margin_min() -> f32 {
    std::env::var("PAM_STEREO_MARGIN").ok().and_then(|s| s.parse().ok()).unwrap_or(0.1)
}
