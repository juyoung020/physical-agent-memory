//! 깊이 공급자: 장면마다 사진 크기 깊이 지도(카메라 광축 거리, mm, u16, 0 = 모름)를 낸다.
//! - `none`: 깊이 없이 보냄(물체 기억은 사진 · 자세만)
//! - `gt`: 시뮬 정답 깊이(`--sim` 에서만)
//! - `da3file:<파일>`: 미리 계산한 DA3 깊이 파일(`DA3L0001`: u32 개수, 사진마다 u32 이름 길이 · 이름 · u16 h · u16 w ·
//!   fp16 깊이[h·w] · u8 하늘[h·w]). 사진은 전체 경로로, 없으면 경로 끝 두 조각(에피소드/파일)으로 찾는다
//! - `<모델>:<onnx>[#맞춤][+mvs]`: 깊이 모델 사진 한 장 → 미터 깊이. MoGe-2 는 직접 짠 CUDA(`gpu::Moge`, 가중치는 ONNX 파일에서),
//!   나머지는 ONNX Runtime(그래픽카드 DirectML).
//!   모델 `metric3d` · `moge` · `unidepth` · `da3m` · `dav2`([`Kind`]).
//!   맞춤(`raw` · `scale` · `affine` · `affine_inv`, 기본 scale): FK 로 아는 책상 평면에 배율(· 이동)을 맞춘다([`plane_scale`]).
//!   `+mvs`: 지난 사진들과 다시점 스테레오로 고친다(`stereo`, GPU). 기본값은 [`DEFAULT`]
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// 기본 깊이: MoGe-2 ViT-B + 책상 평면 맞춤(배율 · 이동) + 다시점 보정(`stereo`). 평가 `pam-arm depth-bench` 합격 설정
pub const DEFAULT: &str = "moge:models/depth/moge2_b.onnx#affine+mvs";

pub enum Provider {
    None,
    File(Da3File),
    /// 모델 · 평면 맞춤 · 다시점 보정(`+mvs`)
    Net(Net, Align, Option<crate::stereo::Stereo>),
}

/// 모델 깊이를 FK 로 아는 책상 평면에 맞추는 법(`<모델>:<onnx>#<맞춤>`, 기본 scale)
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Align {
    /// 맞추지 않음(모델 미터 그대로)
    Raw,
    /// 배율 하나([`plane_scale`])
    Scale,
    /// 배율 + 이동(깊이 공간, 평면 화소로 반복 최소제곱)
    Affine,
    /// 배율 + 이동(역깊이 공간)
    AffineInv,
}

impl Provider {
    pub fn open(spec: &str) -> Result<Provider, String> {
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
            Some(("da3file", p)) => Ok(Provider::File(Da3File::open(Path::new(p))?)),
            Some((k, p)) => Ok(Provider::Net(Net::open(Kind::parse(k)?, p)?, align, mvs.then(crate::stereo::Stereo::new))),
            _ => Err(format!("깊이 공급자 모름: {spec} (none | da3file:<파일> | metric3d|moge|unidepth|da3m|dav2:<onnx>[#맞춤])")),
        }
    }

    /// 사진 하나의 깊이(mm, w × h). 이 장면 깊이를 모르면 None
    pub fn depth(&mut self, rgb: &[u8], w: usize, h: usize, name: &str, cam: &kin::Pose, intr: &kin::Intr) -> Result<Option<Vec<u16>>, String> {
        match self {
            Provider::None => Ok(None),
            Provider::File(f) => Ok(f.get(name).map(|(d, dw, dh)| to_mm(&d, dw, dh, w, h))),
            Provider::Net(m, al, st) => {
                let mut d = align(m.run(rgb, w, h, intr)?, w, h, cam, intr, *al);
                if let Some(st) = st {
                    st.refine(&mut d, rgb, w, h, cam, intr)?;
                }
                Ok(Some(to_u16(&d)))
            }
        }
    }

    /// 깊이를 묻지 않는 사진도 다시점 보정의 이웃으로 기록한다
    pub fn observe(&mut self, rgb: &[u8], w: usize, h: usize, cam: &kin::Pose) {
        if let Provider::Net(_, _, Some(st)) = self {
            if let Err(e) = st.observe(rgb, w, h, cam) {
                eprintln!("{e}");
            }
        }
    }
}

fn to_u16(d: &[f32]) -> Vec<u16> {
    d.iter().map(|&z| if z.is_finite() && z > 0.0 { (z * 1000.0).round().min(65535.0) as u16 } else { 0 }).collect()
}

/// 모델 미터 깊이(사진 크기) → 책상 평면에 맞춘 미터 깊이
fn align(mut d: Vec<f32>, w: usize, h: usize, cam: &kin::Pose, intr: &kin::Intr, al: Align) -> Vec<f32> {
    if al == Align::Raw {
        return d;
    }
    let pd = plane_depth(w, h, cam, intr);
    let Some(s) = plane_scale(&d, &pd) else { return d };
    match al {
        Align::Scale | Align::Raw => d.iter_mut().for_each(|z| *z *= s as f32),
        Align::Affine | Align::AffineInv => {
            let inv = al == Align::AffineInv;
            // 평면 화소(맞춘 깊이가 평면과 tol 안)로 y = a x + b 를 다시 푼다. 역깊이면 x, y 가 1/깊이
            let (mut a, mut b) = if inv { (1.0 / s, 0.0) } else { (s, 0.0) };
            for tol in [0.08, 0.04, 0.02, 0.02] {
                let (mut sx, mut sy, mut sxx, mut sxy, mut n) = (0.0, 0.0, 0.0, 0.0, 0.0);
                for i in (0..w * h).step_by(3) {
                    let (z, p) = (d[i] as f64, pd[i]);
                    if !(z > 0.0 && p > 0.0) {
                        continue;
                    }
                    let fit = if inv { 1.0 / (a / z + b) } else { a * z + b };
                    if (fit - p).abs() < tol * p {
                        let (x, y) = if inv { (1.0 / z, 1.0 / p) } else { (z, p) };
                        (sx, sy, sxx, sxy, n) = (sx + x, sy + y, sxx + x * x, sxy + x * y, n + 1.0);
                    }
                }
                if n < 300.0 {
                    break;
                }
                let den = n * sxx - sx * sx;
                if den.abs() < 1e-12 {
                    break;
                }
                a = (n * sxy - sx * sy) / den;
                b = (sy - a * sx) / n;
            }
            for z in d.iter_mut() {
                let x = *z as f64;
                *z = if x <= 0.0 { 0.0 } else if inv { (1.0 / (a / x + b).max(1e-3)) as f32 } else { (a * x + b) as f32 };
            }
        }
    }
    d
}

/// 화소마다 광선이 책상 평면(z = DESK_Z)에 닿는 광축 거리(m, 안 닿거나 0.12 m 안이면 0)
fn plane_depth(w: usize, h: usize, cam: &kin::Pose, intr: &kin::Intr) -> Vec<f64> {
    let mut out = vec![0.0; w * h];
    for v in 0..h {
        for u in 0..w {
            let ray = [(u as f64 + 0.5 - intr.cx) / intr.f, -(v as f64 + 0.5 - intr.cy) / intr.fy, -1.0];
            let dz = cam.r[2][0] * ray[0] + cam.r[2][1] * ray[1] + cam.r[2][2] * ray[2];
            if dz > -1e-3 {
                continue;
            }
            let t = (kin::DESK_Z - cam.p[2]) / dz;
            if t > 0.12 {
                out[v * w + u] = t;
            }
        }
    }
    out
}

/// 책상 평면 배율. 화소마다 r = 평면 깊이 / 모델 깊이. 책상 화소는 r = 참 배율, 책상 위 물체 화소는 늘 그보다 크다
/// (책상 아래엔 아무것도 없다). 그래서 r 이 촘촘히 모인 구간(±3 %) 가운데 가장 작은 것을 책상으로 보고,
/// 그 구간 ±5 % 안 화소의 중앙값으로 두 번 다듬는다. 책상과 평행한 물체 윗면(상자 위 등)에 걸리지 않는다
fn plane_scale(d: &[f32], pd: &[f64]) -> Option<f64> {
    let mut r: Vec<f64> = (0..d.len()).step_by(4).filter(|&i| d[i] > 0.0 && pd[i] > 0.0).map(|i| pd[i] / d[i] as f64).collect();
    if r.len() < 500 {
        return None;
    }
    r.sort_by(|a, b| a.partial_cmp(b).unwrap());
    // 촘촘함 기준: 화소 수의 8 % 또는 300 개
    let need = (r.len() as f64 * 0.08).max(300.0) as usize;
    let mut s = None;
    let mut hi = 0;
    for lo in 0..r.len() {
        while hi < r.len() && r[hi] <= r[lo] * 1.06 {
            hi += 1;
        }
        if hi - lo >= need {
            s = Some(r[(lo + hi) / 2]);
            break;
        }
    }
    let mut s = s?;
    let med = |v: &mut Vec<f64>| -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    for _ in 0..2 {
        let mut inl: Vec<f64> = r.iter().copied().filter(|x| (x / s - 1.0).abs() < 0.05).collect();
        if inl.len() < 300 {
            return None;
        }
        s = med(&mut inl);
    }
    Some(s)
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
}

impl Kind {
    fn parse(k: &str) -> Result<Kind, String> {
        Ok(match k {
            "metric3d" => Kind::Metric3d,
            "moge" => Kind::Moge,
            "unidepth" => Kind::Unidepth,
            "da3m" => Kind::Da3m,
            "dav2" => Kind::Dav2,
            _ => return Err(format!("깊이 모델 종류 모름: {k}")),
        })
    }
}

/// 깊이 모델 하나: MoGe-2 는 직접 짠 CUDA(`gpu::Moge`), 나머지는 ONNX Runtime(DirectML)
pub struct Net {
    sess: Option<ort::session::Session>,
    moge: Option<gpu::Moge>,
    path: String,
    kind: Kind,
}

const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

impl Net {
    pub fn open(kind: Kind, path: &str) -> Result<Net, String> {
        if kind == Kind::Moge {
            if !Path::new(path).exists() {
                return Err(format!("{path}: 파일 없음"));
            }
            return Ok(Net { sess: None, moge: None, path: path.into(), kind });
        }
        let b = ort::session::Session::builder(common::ort::env()).map_err(|e| e.to_string())?;
        let mut b = b.with_execution_providers([ort::ep::DirectML::default().build()]).map_err(|e| e.to_string())?;
        let sess = b.commit_from_file(path).map_err(|e| format!("{path}: {e}"))?;
        Ok(Net { sess: Some(sess), moge: None, path: path.into(), kind })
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

    /// 사진 크기 미터 깊이(0 = 모름)
    pub fn run(&mut self, rgb: &[u8], w: usize, h: usize, intr: &kin::Intr) -> Result<Vec<f32>, String> {
        let fpx = 0.5 * (intr.f + intr.fy);
        let e = |e: ort::Error| e.to_string();
        if self.kind == Kind::Moge && self.sess.is_none() {
            if self.moge.as_ref().is_none_or(|m| m.size() != (w, h)) {
                self.moge = None;
                self.moge = Some(gpu::Moge::open(&self.path, w, h, MOGE_TOKENS as usize)?);
            }
            return self.moge.as_mut().unwrap().run(rgb);
        }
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
