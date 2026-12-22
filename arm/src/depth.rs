//! 깊이 공급자: 장면마다 사진 크기 깊이 지도(카메라 광축 거리, mm, u16, 0 = 모름)를 낸다.
//! - `none`: 깊이 없이 보냄(물체 기억은 사진 · 자세만)
//! - `gt`: 시뮬 정답 깊이(`--sim` 에서만)
//! - `cam`: 깊이 카메라(D435)가 사진과 함께 보낸 깊이(`--live`, 카메라 서버의 `depth_bytes`). 모델 · 평면 맞춤 없이, 혼자 튀는 화소만 지운다
//!   ([`clean_cam`]). 유효 화소가 CAM_MIN_VALID 보다 적은 장(쉬는 자세처럼 카메라가 최소 거리보다 가까움)은 깊이 없이 보낸다
//! - `da3:<safetensors>[#맞춤]`(기본): Depth Anything 3 any-view(ViT-L, 직접 짠 CUDA `gpu::Da3`)에 지난 사진들과 FK 카메라 자세를
//!   함께 넣어 지금 사진의 깊이를 낸다. 맞춤(`raw` · `scale`, 기본 scale): FK 로 아는 책상 평면에 배율을 맞춘다(GPU, `gpu::Depth`).
//!   그 뒤 평면 자르기 · 붙이기 · 불연속 화소 지우기([`crate::da3`]). 책상 평면이 보이지 않아 맞추지 못한 장은 깊이를 모두 0(모름)으로
//!   낸다([`Provider::unaligned`] 가 센다). 기본값은 [`DEFAULT`]
use std::path::Path;

/// 기본 깊이: DA3 any-view ViT-L(지난 사진 8 장 + FK 자세) + 책상 평면 배율 + 평면 자르기 · 붙이기 · 불연속 지우기([`crate::da3`])
pub const DEFAULT: &str = "da3:models/depth/da3_large.safetensors#scale";

pub enum Provider {
    None,
    /// 깊이 카메라: 이번 장면에 받은 깊이([`Provider::give`])
    Camera(Option<Vec<u16>>),
    /// 모델 · 평면 맞춤
    Net(Net, Align),
}

pub use gpu::Align;

impl Provider {
    pub fn open(spec: &str) -> Result<Provider, String> {
        let (spec, align) = match spec.split_once('#') {
            Some((a, b)) => (a, match b {
                "raw" => Align::Raw,
                "scale" => Align::Scale,
                _ => return Err(format!("맞춤 모름: {b} (raw | scale)")),
            }),
            None => (spec, Align::Scale),
        };
        match spec.split_once(':') {
            // gt: 시뮬 정답 깊이(시뮬 입력에서만, 깊이는 main 이 렌더러에서 받음)
            _ if spec == "none" || spec == "gt" => Ok(Provider::None),
            _ if spec == "cam" => Ok(Provider::Camera(None)),
            Some(("da3", p)) => Ok(Provider::Net(Net::open(p)?, align)),
            _ => Err(format!("깊이 공급자 모름: {spec} (none | cam | da3:<safetensors>[#맞춤])")),
        }
    }

    /// 사진 하나의 깊이(mm, w × h). 이 장면 깊이를 모르면 None
    pub fn depth(&mut self, rgb: &[u8], w: usize, h: usize, name: &str, cam: &kin::Pose, intr: &kin::Intr) -> Result<Option<Vec<u16>>, String> {
        match self {
            Provider::None => Ok(None),
            Provider::Camera(d) => match d.take() {
                Some(mut d) if d.len() == w * h => Ok((clean_cam(&mut d, w, h) >= CAM_MIN_VALID).then_some(d)),
                Some(d) => Err(format!("{name}: 깊이 {} 화소는 사진 {w}×{h} 과 크기가 다름(카메라 서버가 깊이를 컬러에 맞춰 보내야 함)", d.len())),
                None => Ok(None),
            },
            Provider::Net(m, al) => Ok(Some(m.depth(rgb, w, h, cam, intr, *al)?)),
        }
    }

    /// 이 공급자의 깊이를 실은 장면의 스트림 표시: 모델이 추정한 깊이면 MODEL_DEPTH(센서 · 시뮬 정답은 0)
    pub fn stream_flag(&self) -> u32 {
        if matches!(self, Provider::Net(..)) { slam::stream::MODEL_DEPTH } else { 0 }
    }

    /// 깊이 카메라 공급자인가(시뮬은 정답 깊이로 만든 D435 깊이를 넘긴다: d435_sim)
    pub fn is_camera(&self) -> bool {
        matches!(self, Provider::Camera(_))
    }

    /// 깊이 카메라 공급자에 이번 장면의 깊이를 넘긴다(다른 공급자는 무시)
    pub fn give(&mut self, d: Option<&[u16]>) {
        if let Provider::Camera(slot) = self {
            *slot = d.map(|d| d.to_vec());
        }
    }

    /// 책상 평면에 못 맞춰 깊이를 비운 장 수(모델 깊이만)
    pub fn unaligned(&self) -> usize {
        match self {
            Provider::Net(m, ..) => m.unaligned,
            _ => 0,
        }
    }

    /// 깊이를 묻지 않는 사진도 지난 사진으로 기록한다
    pub fn observe(&mut self, rgb: &[u8], w: usize, h: usize, cam: &kin::Pose) {
        if let Provider::Net(m, _) = self
            && let Err(e) = m.observe(rgb, w, h, cam)
        {
            eprintln!("{e}");
        }
    }
}

/// 시뮬 D435 깊이: 정답 깊이(mm)를 실물 D435(컬러에 맞춘 깊이, 640×480)처럼 망가뜨린다. 실물 팔(`--depth cam`)과 같은 길을 시뮬에서 탄다.
/// - 최소 거리 D435_MIN_MM 보다 가깝거나 3 m 보다 멀면 0
/// - 어두운 화소(밝기 < 40, 검은 폼 · 검은 천): 적외선 무늬가 안 맺혀 D435_DARK_DROP 몫이 0 (실물 검은 폼 58–84 %)
/// - 스테레오 가림: 왼쪽 적외선 눈에만 보이는 띠(앞 물체 왼쪽 가장자리 너머 f·B·(1/z_앞 − 1/z_뒤) 화소)가 0
/// - 가장자리 날림 점: 앞뒤 차이가 3 % 넘는 경계 화소의 절반이 앞뒤 사이 값
/// 무작위는 화소 번호 해시라 같은 장면이면 같은 결과
pub fn d435_sim(gt: &[u16], rgb: &[u8], w: usize, h: usize, f: f64) -> Vec<u16> {
    const D435_MIN_MM: u16 = 170;
    const D435_MAX_MM: u16 = 3000;
    const D435_DARK_DROP: f64 = 0.7;
    const BASELINE_M: f64 = 0.05;
    const NEAR_JUNK_BLOCK: f64 = 0.03;
    let hash = |i: usize, salt: u64| -> f64 {
        let mut x = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ salt;
        x ^= x >> 31;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 29;
        (x >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut out = gt.to_vec();
    for v in 0..h {
        for u in 0..w {
            let i = v * w + u;
            let z = gt[i];
            if z == 0 {
                continue;
            }
            if z > D435_MAX_MM {
                out[i] = 0;
                continue;
            }
            // 최소 거리 안: 대부분 0 이지만 8 × 8 덩어리 몇 개는 스테레오 오매칭으로 170–570 mm 가짜 깊이
            // (실물 책상 위 7 cm 사진의 1.1 % 화소가 164–3519 mm, 중앙 338 mm. 10–14 cm 에서 병뚜껑이 z −94 mm 로 찍혔다)
            if z < D435_MIN_MM {
                let blk = (v / 8) * (w / 8 + 1) + u / 8;
                out[i] = if hash(blk, 4) < NEAR_JUNK_BLOCK && hash(i, 5) < 0.4 { D435_MIN_MM + (hash(blk, 6) * 400.0) as u16 } else { 0 };
                continue;
            }
            let lum = (rgb[3 * i] as u32 * 3 + rgb[3 * i + 1] as u32 * 6 + rgb[3 * i + 2] as u32) / 10;
            if lum < 40 && hash(i, 1) < D435_DARK_DROP {
                out[i] = 0;
                continue;
            }
            // 가림 띠: 오른쪽으로 앞 물체가 있고 그 시차 차이 안이면 왼쪽 눈만 본다
            let zf = z as f64 * 1e-3;
            let reach = ((f * BASELINE_M * (1.0 / 0.17 - 1.0 / zf)).max(0.0) as usize).min(120);
            let shadow = (1..=reach).take_while(|k| u + k < w).any(|k| {
                let z2 = gt[i + k];
                z2 != 0 && (z2 as f64) < z as f64 * 0.97 && (k as f64) < f * BASELINE_M * (1.0 / (z2 as f64 * 1e-3) - 1.0 / zf)
            });
            if shadow {
                out[i] = 0;
                continue;
            }
            // 가장자리 날림 점
            if u + 1 < w && gt[i + 1] != 0 {
                let z2 = gt[i + 1];
                if (z2 as f64 - z as f64).abs() > 0.03 * z.min(z2) as f64 && hash(i, 2) < 0.5 {
                    let t = hash(i, 3);
                    out[i] = (z as f64 * (1.0 - t) + z2 as f64 * t).round() as u16;
                }
            }
        }
    }
    out
}

/// 깊이 카메라 장의 유효 화소 몫이 이보다 작으면 그 장은 깊이 없이 보냄: 최소 거리(D435 약 15 cm)보다 가까우면 화면 대부분이 0 이고
/// 남은 몇 %는 스테레오 엇맞춤이라 책상 아래 수십 cm 에 점으로 박힌다(쉬는 자세: 유효 1 %)
const CAM_MIN_VALID: f64 = 0.25;

/// 깊이 카메라 깊이에서 이웃 8 화소 가운데 CAM_SUPPORT 개 넘게 3 % 안으로 맞지 않는 화소를 지운다(스테레오 엇맞춤 · 물체 가장자리 날림 점).
/// → 남은 유효 화소 몫
fn clean_cam(d: &mut [u16], w: usize, h: usize) -> f64 {
    const CAM_SUPPORT: usize = 4;
    let src = d.to_vec();
    let mut n = 0usize;
    for v in 0..h {
        for u in 0..w {
            let z = src[v * w + u] as i32;
            if z == 0 {
                continue;
            }
            let mut ok = 0;
            for dv in -1i32..=1 {
                for du in -1i32..=1 {
                    let (uu, vv) = (u as i32 + du, v as i32 + dv);
                    if (du, dv) == (0, 0) || uu < 0 || vv < 0 || uu >= w as i32 || vv >= h as i32 {
                        continue;
                    }
                    let y = src[vv as usize * w + uu as usize] as i32;
                    if y > 0 && (y - z).abs() * 33 <= z {
                        ok += 1;
                    }
                }
            }
            if ok < CAM_SUPPORT {
                d[v * w + u] = 0;
            } else {
                n += 1;
            }
        }
    }
    n as f64 / (w * h) as f64
}

/// 깊이 모델: DA3 any-view ViT-L(safetensors, 직접 짠 CUDA, [`crate::da3`]) + 책상 평면 맞춤(`gpu::Depth`)
pub struct Net {
    path: String,
    /// 평면 맞춤 GPU 체인 · DA3: 사진 크기가 정해질 때 만든다
    gpu: Option<gpu::Depth>,
    da3: Option<crate::da3::Da3Net>,
    /// 책상 평면에 못 맞춰 깊이를 비운 장 수
    pub unaligned: usize,
}

impl Net {
    pub fn open(path: &str) -> Result<Net, String> {
        // `models/…` 는 작업 폴더에 없으면 모델 폴더들(common::models)에서 찾음
        let path = common::models::resolve(path);
        if !Path::new(&path[..]).exists() {
            return Err(format!("{path}: depth model not found; run `pam-arm models fetch` (docs/setup.md)"));
        }
        Ok(Net { path: path.to_string(), gpu: None, da3: None, unaligned: 0 })
    }

    /// 사진 한 장 → 책상 평면에 맞춘 깊이 mm
    pub fn depth(&mut self, rgb: &[u8], w: usize, h: usize, cam: &kin::Pose, intr: &kin::Intr, al: Align) -> Result<Vec<u16>, String> {
        let model = self.da3_net(w, h)?.model(rgb, cam, intr)?;
        if self.gpu.as_ref().is_none_or(|g| g.size() != (w, h)) {
            self.gpu = None;
            self.gpu = Some(gpu::Depth::new(w, h)?);
        }
        let g = self.gpu.as_mut().unwrap();
        let mut d = g.run(&model, al, &flat(&cam.r), &cam.p, &[intr.f, intr.fy, intr.cx, intr.cy], kin::DESK_Z)?;
        let mut aligned = al == Align::Raw || g.aligned();
        let n = self.da3.as_mut().unwrap();
        // 책상 맞춤이 실패한 장은 대신 맞춤([`crate::da3::Da3Net::fallback`])
        if !aligned && let Some(fd) = n.fallback(&model, cam, intr) {
            d = fd;
            aligned = true;
        }
        if aligned {
            n.post(&mut d, cam, intr);
        } else {
            self.unaligned += 1;
        }
        Ok(d)
    }

    /// DA3(사진 크기가 바뀌면 새로)
    fn da3_net(&mut self, w: usize, h: usize) -> Result<&mut crate::da3::Da3Net, String> {
        if self.da3.as_ref().is_none_or(|n| n.size() != (w, h)) {
            self.da3 = None;
            self.da3 = Some(crate::da3::Da3Net::open(&self.path, w, h)?);
        }
        Ok(self.da3.as_mut().unwrap())
    }

    /// 깊이를 묻지 않는 사진도 지난 사진으로 기록
    pub fn observe(&mut self, rgb: &[u8], w: usize, h: usize, cam: &kin::Pose) -> Result<(), String> {
        self.da3_net(w, h)?.observe(rgb, cam)
    }
}

fn flat(r: &[[f64; 3]; 3]) -> [f64; 9] {
    [r[0][0], r[0][1], r[0][2], r[1][0], r[1][1], r[1][2], r[2][0], r[2][1], r[2][2]]
}
