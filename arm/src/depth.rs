//! 깊이 공급자: 장면마다 사진 크기 깊이 지도(카메라 광축 거리, mm, u16, 0 = 모름)를 낸다.
//! - `none`: 깊이 없이 보냄(물체 기억은 사진 · 자세만)
//! - `gt`: 시뮬 정답 깊이(`--sim` 에서만)
//! - `cam`: 깊이 카메라(D435)가 사진과 함께 보낸 깊이(`--live`, 카메라 서버의 `depth_bytes`). 모델 · 평면 맞춤 없이, 혼자 튀는 화소만 지운다
//!   ([`clean_cam`]). 유효 화소가 CAM_MIN_VALID 보다 적은 장(쉬는 자세처럼 카메라가 최소 거리보다 가까움)은 깊이 없이 보낸다
//! - `da3file:<파일>`: 미리 계산한 DA3 깊이 파일(`DA3L0001`: u32 개수, 사진마다 u32 이름 길이 · 이름 · u16 h · u16 w ·
//!   fp16 깊이[h·w] · u8 하늘[h·w]). 사진은 전체 경로로, 없으면 경로 끝 두 조각(에피소드/파일)으로 찾는다
//! - `da3:<safetensors>[#맞춤][+mvf]`(기본): Depth Anything 3 any-view(ViT-L, 직접 짠 CUDA `gpu::Da3`)에 지난 사진들과 FK 카메라 자세를
//!   함께 넣어 지금 사진의 깊이를 낸다. 책상 평면 맞춤 뒤 평면 자르기 · 붙이기 · 불연속 화소 지우기, `+mvf` 는 다시점 일치 거르기([`crate::da3`])
//! - `<모델>:<onnx>[#맞춤][+mvs]`: 깊이 모델 사진 한 장 → 미터 깊이. MoGe-2 는 직접 짠 CUDA(`gpu::Moge`, 가중치는 ONNX 파일에서),
//!   나머지는 ONNX Runtime(그래픽카드 DirectML).
//!   모델 `metric3d` · `moge` · `unidepth` · `da3m` · `dav2`([`Kind`]).
//!   맞춤(`raw` · `scale` · `affine` · `affine_inv`, 기본 scale): FK 로 아는 책상 평면에 배율(· 이동)을 맞춘다(GPU, `gpu::Depth`).
//!   책상 평면이 보이지 않아 맞추지 못한 장은 깊이를 모두 0(모름)으로 낸다([`Provider::unaligned`] 가 센다).
//!   `+mvs`: 지난 사진들과 다시점 스테레오로 고친다(`stereo`). 모델 뒤 맞춤 · 보정은 한 장마다 GPU 안에서 이어 돈다. 기본값은 [`DEFAULT`]
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// 기본 깊이: DA3 any-view ViT-L(지난 사진 8 장 + FK 자세) + 책상 평면 배율 + 평면 자르기 · 붙이기 · 불연속 지우기([`crate::da3`])
pub const DEFAULT: &str = "da3:models/depth/da3_large.safetensors#scale";

pub enum Provider {
    None,
    /// 깊이 카메라: 이번 장면에 받은 깊이([`Provider::give`])
    Camera(Option<Vec<u16>>),
    File(Da3File),
    /// 모델 · 평면 맞춤 · 다시점 보정(`+mvs`)
    Net(Net, Align, Option<crate::stereo::Hist>),
}

pub use gpu::Align;

impl Provider {
    pub fn open(spec: &str) -> Result<Provider, String> {
        let (spec, mvf) = match spec.strip_suffix("+mvf") {
            Some(s) => (s, true),
            None => (spec, false),
        };
        let (spec, mvs) = match spec.strip_suffix("+mvs") {
            Some(s) => (s, true),
            None => (spec, false),
        };
        let (spec, align) = match spec.split_once('#') {
            Some((a, b)) => (a, match b {
                "raw" => Align::Raw,
                "scale" => Align::Scale,
                "affine" => Align::Affine,
                "affine_inv" => Align::AffineInv,
                _ => return Err(format!("맞춤 모름: {b} (raw | scale | affine | affine_inv)")),
            }),
            None => (spec, Align::Scale),
        };
        match spec.split_once(':') {
            // gt: 시뮬 정답 깊이(시뮬 입력에서만, 깊이는 main 이 렌더러에서 받음)
            _ if spec == "none" || spec == "gt" => Ok(Provider::None),
            _ if spec == "cam" => Ok(Provider::Camera(None)),
            Some(("da3file", p)) => Ok(Provider::File(Da3File::open(Path::new(p))?)),
            Some((k, p)) => {
                let kind = Kind::parse(k)?;
                if mvf && kind != Kind::Da3 {
                    return Err("+mvf 는 da3 에만".into());
                }
                let mut net = Net::open(kind, p)?;
                net.mvf = mvf;
                Ok(Provider::Net(net, align, mvs.then(crate::stereo::Hist::new)))
            }
            _ => Err(format!("깊이 공급자 모름: {spec} (none | cam | da3file:<파일> | da3:<safetensors>[#맞춤][+mvf] | metric3d|moge|unidepth|da3m|dav2:<onnx>[#맞춤])")),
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
            Provider::File(f) => Ok(f.get(name).map(|(d, dw, dh)| to_mm(&d, dw, dh, w, h))),
            Provider::Net(m, al, hist) => Ok(Some(m.depth(rgb, w, h, cam, intr, *al, hist.as_mut())?)),
        }
    }

    /// 이 공급자의 깊이를 실은 장면의 스트림 표시: 모델이 추정한 깊이면 MODEL_DEPTH(센서 · 시뮬 정답은 0)
    pub fn stream_flag(&self) -> u32 {
        if matches!(self, Provider::File(_) | Provider::Net(..)) { slam::stream::MODEL_DEPTH } else { 0 }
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

    /// 깊이를 묻지 않는 사진도 다시점 보정의 이웃으로 기록한다
    pub fn observe(&mut self, rgb: &[u8], w: usize, h: usize, cam: &kin::Pose) {
        if let Provider::Net(m, _, hist) = self {
            let r = m.observe_da3(rgb, w, h, cam).and_then(|_| match hist {
                Some(hs) => m.observe(rgb, w, h, cam, hs),
                None => Ok(()),
            });
            if let Err(e) = r {
                eprintln!("{e}");
            }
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

/// 미터 깊이(dw × dh) → 사진 크기 mm(가장 가까운 칸, 지도는 사진 전체를 늘려 덮음)
fn to_mm(d: &[f32], dw: usize, dh: usize, w: usize, h: usize) -> Vec<u16> {
    let mut out = vec![0u16; w * h];
    for v in 0..h {
        let sv = (v * dh / h).min(dh - 1);
        for u in 0..w {
            let z = d[sv * dw + (u * dw / w).min(dw - 1)];
            out[v * w + u] = if z.is_finite() && z > 0.0 { (z * 1000.0).round().min(65535.0) as u16 } else { 0 };
        }
    }
    out
}

pub struct Da3File {
    file: std::fs::File,
    index: HashMap<String, (u64, usize, usize)>,
}

/// 경로 끝 두 조각("ep_036/rgb_0012.jpg"): 다른 기계에서 만든 파일도 찾게
fn tail(p: &str) -> String {
    let v: Vec<&str> = p.split(['/', '\\']).filter(|s| !s.is_empty()).collect();
    v[v.len().saturating_sub(2)..].join("/")
}

impl Da3File {
    pub fn open(p: &Path) -> Result<Da3File, String> {
        let mut f = std::fs::File::open(p).map_err(|e| format!("{}: {e}", p.display()))?;
        let mut head = [0u8; 12];
        f.read_exact(&mut head).map_err(|e| e.to_string())?;
        if &head[..8] != b"DA3L0001" {
            return Err(format!("{}: DA3L0001 아님", p.display()));
        }
        let n = u32::from_le_bytes([head[8], head[9], head[10], head[11]]) as usize;
        let mut index = HashMap::new();
        let mut pos = 12u64;
        for _ in 0..n {
            let mut b4 = [0u8; 4];
            f.read_exact(&mut b4).map_err(|e| e.to_string())?;
            let nl = u32::from_le_bytes(b4) as usize;
            let mut name = vec![0u8; nl];
            f.read_exact(&mut name).map_err(|e| e.to_string())?;
            let mut hw = [0u8; 4];
            f.read_exact(&mut hw).map_err(|e| e.to_string())?;
            let (h, w) = (u16::from_le_bytes([hw[0], hw[1]]) as usize, u16::from_le_bytes([hw[2], hw[3]]) as usize);
            pos += 4 + nl as u64 + 4;
            let name = String::from_utf8_lossy(&name).into_owned();
            index.insert(tail(&name), (pos, h, w));
            index.insert(name, (pos, h, w));
            pos += (h * w * 3) as u64;
            f.seek(SeekFrom::Start(pos)).map_err(|e| e.to_string())?;
        }
        Ok(Da3File { file: f, index })
    }

    /// 그 사진의 깊이 지도(미터, w × h)
    fn get(&mut self, name: &str) -> Option<(Vec<f32>, usize, usize)> {
        let &(off, h, w) = self.index.get(name).or_else(|| self.index.get(&tail(name)))?;
        if h == 0 || w == 0 {
            return None;
        }
        let mut b = vec![0u8; h * w * 2];
        self.file.seek(SeekFrom::Start(off)).ok()?;
        self.file.read_exact(&mut b).ok()?;
        Some((b.chunks_exact(2).map(|c| f16(u16::from_le_bytes([c[0], c[1]]))).collect(), w, h))
    }
}

fn f16(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as u32, (h & 0x3ff) as u32);
    let v = if e == 0 { (m as f32) * 2f32.powi(-24) } else if e == 31 { f32::INFINITY } else { f32::from_bits(((e + 112) << 23) | (m << 13)) };
    if s == 1 { -v } else { v }
}

/// 깊이 모델 종류(ONNX 입출력 규약)
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind {
    /// Metric3D v2: pixel_values 0–255 RGB(672 × 504, 14 의 배수) → predicted_depth(초점 1000 화소 기준)
    Metric3d,
    /// MoGe-2: image 0–1 RGB(사진 크기 그대로) + num_tokens → points(x, y, z) × metric_scale
    Moge,
    /// UniDepth v2: image ImageNet 정규화(644 × 364) → depth(m)
    Unidepth,
    /// Depth Anything 3 Metric: image ImageNet 정규화(504 × 504) → depth(초점 300 화소 기준)
    Da3m,
    /// Depth Anything V2 Metric(Hypersim): image ImageNet 정규화(518 × 518) → depth(m)
    Dav2,
    /// Depth Anything 3 any-view ViT-L(safetensors, 직접 짠 CUDA): 지난 사진들 + 카메라 자세 → 배율 임의 깊이([`crate::da3`])
    Da3,
}

impl Kind {
    fn parse(k: &str) -> Result<Kind, String> {
        Ok(match k {
            "metric3d" => Kind::Metric3d,
            "moge" => Kind::Moge,
            "unidepth" => Kind::Unidepth,
            "da3m" => Kind::Da3m,
            "dav2" => Kind::Dav2,
            "da3" => Kind::Da3,
            _ => return Err(format!("깊이 모델 종류 모름: {k}")),
        })
    }
}

/// 깊이 모델 하나: MoGe-2 는 직접 짠 CUDA(`gpu::Moge`), 나머지는 ONNX Runtime(DirectML)
pub struct Net {
    sess: Option<ort::session::Session>,
    /// 맞춤 · 보정(· MoGe) GPU 체인, 사진 크기마다
    gpu: Option<gpu::Depth>,
    path: String,
    kind: Kind,
    /// 책상 평면에 못 맞춰 깊이를 비운 장 수
    pub unaligned: usize,
    /// DA3(사진 크기가 정해질 때 만든다) · 다시점 일치 거르기
    da3: Option<crate::da3::Da3Net>,
    mvf: bool,
}

const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

impl Net {
    pub fn open(kind: Kind, path: &str) -> Result<Net, String> {
        // `models/…` 는 작업 폴더에 없으면 모델 폴더들(common::models)에서 찾음
        let path = &common::models::resolve(path)[..];
        if kind == Kind::Moge || kind == Kind::Da3 {
            if !Path::new(path).exists() {
                return Err(format!("{path}: depth model not found; run `pam-arm models fetch` (docs/setup.md)"));
            }
            return Ok(Net { sess: None, gpu: None, path: path.into(), kind, unaligned: 0, da3: None, mvf: false });
        }
        let b = ort::session::Session::builder(common::ort::env()).map_err(|e| e.to_string())?;
        #[cfg(windows)]
        let mut b = b.with_execution_providers([ort::ep::DirectML::default().build()]).map_err(|e| e.to_string())?;
        #[cfg(not(windows))]
        let mut b = b;
        let sess = b.commit_from_file(path).map_err(|e| format!("{path}: {e}"))?;
        Ok(Net { sess: Some(sess), gpu: None, path: path.into(), kind, unaligned: 0, da3: None, mvf: false })
    }

    /// 넣을 크기로 줄인 NCHW. norm: ImageNet 정규화, unit: 0–1(아니면 0–255)
    fn input(rgb: &[u8], w: usize, h: usize, iw: usize, ih: usize, norm: bool, unit: bool) -> Result<Vec<f32>, String> {
        let img = image::RgbImage::from_raw(w as u32, h as u32, rgb.to_vec()).ok_or("사진 크기")?;
        let r = if (iw, ih) == (w, h) { img } else { image::imageops::resize(&img, iw as u32, ih as u32, image::imageops::FilterType::CatmullRom) };
        let mut x = vec![0f32; 3 * iw * ih];
        for (i, p) in r.pixels().enumerate() {
            for c in 0..3 {
                let v = p[c] as f32;
                x[c * iw * ih + i] = if norm { (v / 255.0 - MEAN[c]) / STD[c] } else if unit { v / 255.0 } else { v };
            }
        }
        Ok(x)
    }

    /// GPU 체인(사진 크기가 바뀌면 새로, 그때 다시점 기록도 비운다)
    fn dev(&mut self, w: usize, h: usize, hist: Option<&mut crate::stereo::Hist>) -> Result<&mut gpu::Depth, String> {
        if self.gpu.as_ref().is_none_or(|g| g.size() != (w, h)) {
            self.gpu = None;
            let moge = if self.kind == Kind::Moge { Some(gpu::Moge::open(&self.path, w, h, MOGE_TOKENS as usize)?) } else { None };
            self.gpu = Some(gpu::Depth::new(w, h, moge, hist.is_some())?);
            if let Some(hs) = hist {
                hs.clear();
            }
        }
        Ok(self.gpu.as_mut().unwrap())
    }

    /// 사진 한 장 → 책상 평면에 맞추고(· 다시점으로 고친) 깊이 mm
    #[allow(clippy::too_many_arguments)]
    pub fn depth(&mut self, rgb: &[u8], w: usize, h: usize, cam: &kin::Pose, intr: &kin::Intr, al: Align, mut hist: Option<&mut crate::stereo::Hist>) -> Result<Vec<u16>, String> {
        let model = if self.kind == Kind::Da3 {
            Some(self.da3_net(w, h)?.model(rgb, cam, intr)?)
        } else if self.sess.is_some() {
            Some(self.model(rgb, w, h, intr)?)
        } else {
            None
        };
        self.dev(w, h, hist.as_deref_mut())?;
        let mvs = hist.map(|hs| hs.refine(cam, intr));
        let mv = mvs.as_ref().map(|(slot, nb, k)| gpu::Mvs { slot: *slot, nb, kh: k[0], kq: k[1], kf: k[2] });
        let g = self.gpu.as_mut().unwrap();
        let mut d = g.run(rgb, model.as_deref(), al, &flat(&cam.r), &cam.p, &[intr.f, intr.fy, intr.cx, intr.cy], kin::DESK_Z, mv.as_ref())?;
        let mut aligned = al == Align::Raw || g.aligned();
        // DA3: 책상 맞춤이 실패한 장은 대신 맞춤([`crate::da3::Da3Net::fallback`])
        if !aligned && al != Align::Raw {
            if let (Some(n), Some(m)) = (self.da3.as_ref(), model.as_deref()) {
                if let Some(fd) = n.fallback(m, cam, intr) {
                    d = fd;
                    aligned = true;
                }
            }
        }
        if !aligned {
            self.unaligned += 1;
        }
        if let Some(n) = self.da3.as_mut().filter(|_| aligned) {
            n.post(&mut d, cam, intr);
        }
        Ok(d)
    }

    /// DA3(사진 크기가 바뀌면 새로)
    fn da3_net(&mut self, w: usize, h: usize) -> Result<&mut crate::da3::Da3Net, String> {
        if self.da3.as_ref().is_none_or(|n| n.size() != (w, h)) {
            self.da3 = None;
            self.da3 = Some(crate::da3::Da3Net::open(&self.path, w, h, self.mvf)?);
        }
        Ok(self.da3.as_mut().unwrap())
    }

    /// DA3 면 깊이를 묻지 않는 사진도 지난 사진으로 기록
    pub fn observe_da3(&mut self, rgb: &[u8], w: usize, h: usize, cam: &kin::Pose) -> Result<(), String> {
        if self.kind != Kind::Da3 {
            return Ok(());
        }
        self.da3_net(w, h)?.observe(rgb, cam)
    }

    /// 깊이 없이 다시점 이웃으로만 기록
    pub fn observe(&mut self, rgb: &[u8], w: usize, h: usize, cam: &kin::Pose, hist: &mut crate::stereo::Hist) -> Result<(), String> {
        self.dev(w, h, Some(&mut *hist))?;
        let s = hist.observe(cam);
        self.gpu.as_mut().unwrap().observe(rgb, s)
    }

    /// ONNX Runtime 모델의 사진 크기 미터 깊이(0 = 모름)
    fn model(&mut self, rgb: &[u8], w: usize, h: usize, intr: &kin::Intr) -> Result<Vec<f32>, String> {
        let fpx = 0.5 * (intr.f + intr.fy);
        let e = |e: ort::Error| e.to_string();
        let sess = self.sess.as_mut().unwrap();
        let (m, dw, dh): (Vec<f32>, usize, usize) = match self.kind {
            Kind::Metric3d => {
                let (iw, ih) = (((w as f64 * M3D_SCALE / 14.0).round() as usize) * 14, ((h as f64 * M3D_SCALE / 14.0).round() as usize) * 14);
                let x = Self::input(rgb, w, h, iw, ih, false, false)?;
                let t = ort::value::TensorRef::from_array_view(([1usize, 3, ih, iw], &x[..])).map_err(e)?;
                let out = sess.run(ort::inputs!["pixel_values" => t]).map_err(e)?;
                let (sh, d) = out["predicted_depth"].try_extract_tensor::<f32>().map_err(e)?;
                // 초점 1000 화소 기준 → 넣은 크기의 초점 거리
                let k = (fpx * iw as f64 / w as f64 / 1000.0) as f32;
                (d.iter().map(|z| z * k).collect(), sh[sh.len() - 1] as usize, sh[sh.len() - 2] as usize)
            }
            Kind::Moge => {
                let x = Self::input(rgb, w, h, w, h, false, true)?;
                let t = ort::value::TensorRef::from_array_view(([1usize, 3, h, w], &x[..])).map_err(e)?;
                let nt = ort::value::Tensor::from_array(((), vec![MOGE_TOKENS])).map_err(e)?;
                let out = sess.run(ort::inputs!["image" => t, "num_tokens" => nt]).map_err(e)?;
                let sname = if out.contains_key("metric_scale") { "metric_scale" } else { "scale" };
                let s = out[sname].try_extract_tensor::<f32>().map_err(e)?.1[0];
                let (sh, p) = out["points"].try_extract_tensor::<f32>().map_err(e)?;
                let (ph, pw) = (sh[1] as usize, sh[2] as usize);
                // 유효 마스크는 버린다: 무늬가 단순한 책상을 무효로 표시해 화소를 비우지만, 그 자리 깊이도 평면 맞춤 · 다시점 보정으로 쓸 만하다
                ((0..ph * pw).map(|i| p[3 * i + 2] * s).collect(), pw, ph)
            }
            Kind::Da3 => unreachable!("DA3 는 da3_net"),
            Kind::Unidepth | Kind::Da3m | Kind::Dav2 => {
                let (iw, ih) = match self.kind {
                    Kind::Unidepth => (644, 364),
                    Kind::Da3m => (504, 504),
                    _ => (518, 518),
                };
                let x = Self::input(rgb, w, h, iw, ih, true, true)?;
                let t = ort::value::TensorRef::from_array_view(([1usize, 3, ih, iw], &x[..])).map_err(e)?;
                let out = sess.run(ort::inputs!["image" => t]).map_err(e)?;
                let (sh, d) = out["depth"].try_extract_tensor::<f32>().map_err(e)?;
                // DA3 Metric: 깊이 = 초점(넣은 크기, 화소) × 출력 / 300
                let k = if self.kind == Kind::Da3m { (0.5 * (intr.f * iw as f64 / w as f64 + intr.fy * ih as f64 / h as f64) / 300.0) as f32 } else { 1.0 };
                (d.iter().map(|z| z * k).collect(), sh[sh.len() - 1] as usize, sh[sh.len() - 2] as usize)
            }
        };
        Ok(resize_bilinear(&m, dw, dh, w, h))
    }
}

/// MoGe-2 토큰 수(1200–3600, 많을수록 세밀 · 느림)
const MOGE_TOKENS: i64 = 1800;

/// 640 × 480 사진 → 672 × 504(14 의 배수, 1.05 배)
const M3D_SCALE: f64 = 1.05;

fn flat(r: &[[f64; 3]; 3]) -> [f64; 9] {
    [r[0][0], r[0][1], r[0][2], r[1][0], r[1][1], r[1][2], r[2][0], r[2][1], r[2][2]]
}

/// 미터 깊이(dw × dh) → 사진 크기 미터(쌍선형, 0 이 섞인 칸은 가장 가까운 값)
fn resize_bilinear(d: &[f32], dw: usize, dh: usize, w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0f32; w * h];
    for v in 0..h {
        let fy = ((v as f32 + 0.5) * dh as f32 / h as f32 - 0.5).clamp(0.0, (dh - 1) as f32);
        let (y0, ty) = (fy.floor() as usize, fy - fy.floor());
        let y1 = (y0 + 1).min(dh - 1);
        for u in 0..w {
            let fx = ((u as f32 + 0.5) * dw as f32 / w as f32 - 0.5).clamp(0.0, (dw - 1) as f32);
            let (x0, tx) = (fx.floor() as usize, fx - fx.floor());
            let x1 = (x0 + 1).min(dw - 1);
            let c = [d[y0 * dw + x0], d[y0 * dw + x1], d[y1 * dw + x0], d[y1 * dw + x1]];
            out[v * w + u] = if c.iter().all(|z| *z > 0.0) {
                (c[0] * (1.0 - tx) + c[1] * tx) * (1.0 - ty) + (c[2] * (1.0 - tx) + c[3] * tx) * ty
            } else {
                d[(if ty < 0.5 { y0 } else { y1 }) * dw + if tx < 0.5 { x0 } else { x1 }]
            };
        }
    }
    out
}
