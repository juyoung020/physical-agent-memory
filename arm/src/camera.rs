//! 시뮬 손목 사진을 실물 C270 처럼(`pam-arm scan` 이 늘 거침): 그림자 · 초점 흐림 · 자동 노출 · 화이트 밸런스 흔들림 · 센서 잡음 · MJPEG 압축.
//! 깊이 모델 · 분할은 이 사진을 받고, 정답 깊이는 그대로다. 같은 장면 번호면 같은 결과(관문이 늘 같은 값을 냄).
//!
//! - 그림자: 책상 화소의 세계 점에서 빛 쪽(렌더러 빛 방향)으로 0.5 cm 씩 20 cm 까지 가며 그 점을 사진에 비춰, 정답 깊이가 그 점보다
//!   5 mm 넘게 앞이면(물체가 가림) 그림자(밝기 SHADOW 배).
//! - 초점 흐림: C270 은 초점 고정이라 0.1–0.3 m 의 물체가 무르다. 3 × 3 상자 흐림 두 번(σ ≈ 1.2 화소).
//! - 자동 노출 · 화이트 밸런스: 장면마다 천천히 바뀌는 밝기 ± 8 %, 빨강 · 파랑 ± 4 %.
//! - 잡음: 화소 · 색마다 정규 분포 σ = 3(8 비트).
//! - MJPEG: 품질 85 로 압축했다 풂(640 × 480 장당 약 35 KB, 카메라 서버가 받는 크기).
use kin::{Intr, Pose};

const SHADOW: f32 = 0.6;
/// 렌더러(raster.cu)의 빛 방향(세계, 단위로 맞춤)
const LIGHT: [f64; 3] = [0.29, 0.19, 0.94];
const BLUR_PASSES: usize = 2;
const GAIN: f64 = 0.08;
const WB: f64 = 0.04;
const NOISE: f64 = 3.0;
const JPEG_Q: u8 = 85;

/// 장면 번호 k 의 사진(RGB, w × h)을 C270 처럼. depth_mm · cam · intr 는 이 사진의 정답 깊이와 진짜 카메라(그림자용)
pub fn c270(rgb: &mut [u8], w: usize, h: usize, depth_mm: &[u16], cam: &Pose, intr: &Intr, k: usize) {
    let mut f: Vec<f32> = rgb.iter().map(|&x| x as f32).collect();
    shadows(&mut f, w, h, depth_mm, cam, intr);
    for _ in 0..BLUR_PASSES {
        blur3(&mut f, w, h);
    }
    let kf = k as f64;
    let g = 1.0 + GAIN * (kf * 2.0 * std::f64::consts::PI / 97.0).sin();
    let wb = [1.0 + WB * (kf * 2.0 * std::f64::consts::PI / 131.0).sin(), 1.0, 1.0 + WB * (kf * 2.0 * std::f64::consts::PI / 151.0).cos()];
    let mut seed = (k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for (i, (p, x)) in rgb.iter_mut().zip(&f).enumerate() {
        let v = *x as f64 * g * wb[i % 3] + NOISE * gauss(&mut seed);
        *p = v.round().clamp(0.0, 255.0) as u8;
    }
    let mut b = vec![];
    if image::codecs::jpeg::JpegEncoder::new_with_quality(&mut b, JPEG_Q).encode(rgb, w as u32, h as u32, image::ExtendedColorType::Rgb8).is_ok() {
        if let Ok(d) = image::load_from_memory(&b) {
            rgb.copy_from_slice(d.to_rgb8().as_raw());
        }
    }
}

/// 정규 분포 하나(xorshift + 상자–뮐러)
fn gauss(s: &mut u64) -> f64 {
    let mut u = || {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let (a, b) = (u(), u());
    (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
}

fn blur3(f: &mut [f32], w: usize, h: usize) {
    let src = f.to_vec();
    for v in 0..h {
        for u in 0..w {
            for c in 0..3 {
                let (mut s, mut n) = (0f32, 0f32);
                for y in v.saturating_sub(1)..(v + 2).min(h) {
                    for x in u.saturating_sub(1)..(u + 2).min(w) {
                        s += src[(y * w + x) * 3 + c];
                        n += 1.0;
                    }
                }
                f[(v * w + u) * 3 + c] = s / n;
            }
        }
    }
}

/// 책상 화소 가운데 빛 쪽으로 물체에 가린 화소를 어둡게
fn shadows(f: &mut [f32], w: usize, h: usize, depth_mm: &[u16], cam: &Pose, intr: &Intr) {
    use rayon::prelude::*;
    let ln = kin::norm(LIGHT);
    let l = [LIGHT[0] / ln, LIGHT[1] / ln, LIGHT[2] / ln];
    // 줄마다 그림자 화소 표시(스레드 나눔)
    let dark: Vec<bool> = (0..h)
        .into_par_iter()
        .flat_map_iter(|v| {
            (0..w).map(move |u| {
                let z = depth_mm[v * w + u] as f64 / 1000.0;
                if z <= 0.0 {
                    return false;
                }
                // 화소의 세계 점(광축 깊이 z)
                let d = intr.cam_dir(u as f64 + 0.5, v as f64 + 0.5);
                let x = kin::add(cam.p, kin::mv(&cam.r, [d[0] * z, d[1] * z, d[2] * z]));
                if (x[2] - kin::DESK_Z).abs() > 0.003 {
                    return false;
                }
                // 가린 것은 그 점 가까이(15 cm 안)에 있어야 함: 카메라 바로 앞 집게는 그림자를 그 자리에 드리우지 않음
                (1..=40).any(|s| {
                    let p = kin::add(x, kin::scale(l, 0.005 * s as f64));
                    intr.project(cam, p).is_some_and(|(pu, pv, pz)| {
                        pu >= 0.0 && pv >= 0.0 && (pu as usize) < w && (pv as usize) < h && {
                            let dz = depth_mm[pv as usize * w + pu as usize] as f64 / 1000.0;
                            dz > 0.0 && dz < pz - 0.005 && dz > pz - 0.15
                        }
                    })
                })
            })
        })
        .collect();
    for (i, _) in dark.iter().enumerate().filter(|(_, d)| **d) {
        for c in 0..3 {
            f[i * 3 + c] *= SHADOW;
        }
    }
}
