//! 깊이 공급자: 장면마다 사진 크기 깊이 지도(카메라 광축 거리, mm, u16, 0 = 모름)를 낸다.
//! - `none`: 깊이 없이 보냄(물체 기억은 사진 · 자세만)
//! - `gt`: 시뮬 정답 깊이(`--sim` 에서만)
//! - `da3file:<파일>`: 미리 계산한 DA3 깊이 파일(`DA3L0001`: u32 개수, 사진마다 u32 이름 길이 · 이름 · u16 h · u16 w ·
//!   fp16 깊이[h·w] · u8 하늘[h·w]). 사진은 전체 경로로, 없으면 경로 끝 두 조각(에피소드/파일)으로 찾는다
//! - `metric3d:<onnx>`: Metric3D v2 사진 한 장 → 미터 깊이(ONNX Runtime, 그래픽카드 DirectML). 모델은 초점 1000 화소
//!   기준 깊이를 내므로 넣은 크기의 초점 거리 / 1000 을 곱한다. 손목 카메라 거리(0.1–0.4 m)에서는 배율이 장면마다
//!   0.45–0.72 배 흔들려(docs/sim.md), 장면마다 FK 로 아는 책상 평면에 배율을 맞춘다([`plane_scale`])
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

pub enum Provider {
    None,
    File(Da3File),
    Metric3d(Metric3d),
}

impl Provider {
    pub fn open(spec: &str) -> Result<Provider, String> {
        match spec.split_once(':') {
            // gt: 시뮬 정답 깊이(시뮬 입력에서만, 깊이는 main 이 렌더러에서 받음)
            _ if spec == "none" || spec == "gt" => Ok(Provider::None),
            Some(("da3file", p)) => Ok(Provider::File(Da3File::open(Path::new(p))?)),
            Some(("metric3d", p)) => Ok(Provider::Metric3d(Metric3d::open(p)?)),
            _ => Err(format!("깊이 공급자 모름: {spec} (none | da3file:<파일> | metric3d:<onnx>)")),
        }
    }

    /// 사진 하나의 깊이(mm, w × h). 이 장면 깊이를 모르면 None
    pub fn depth(&mut self, rgb: &[u8], w: usize, h: usize, name: &str, cam: &kin::Pose, intr: &kin::Intr) -> Result<Option<Vec<u16>>, String> {
        match self {
            Provider::None => Ok(None),
            Provider::File(f) => Ok(f.get(name).map(|(d, dw, dh)| to_mm(&d, dw, dh, w, h))),
            Provider::Metric3d(m) => {
                let mut d = m.run(rgb, w, h, intr)?;
                if let Some(s) = plane_scale(&d, w, h, cam, intr) {
                    for z in d.iter_mut() {
                        *z = (*z as f64 * s).round().min(65535.0) as u16;
                    }
                }
                Ok(Some(d))
            }
        }
    }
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

/// Metric3D v2 (ONNX, 입력 pixel_values = 0–255 RGB NCHW, 정규화는 모델 안). 넣는 크기는 14 의 배수
pub struct Metric3d {
    sess: ort::session::Session,
}

/// 640 × 480 사진 → 672 × 504(14 의 배수, 1.05 배)
const M3D_SCALE: f64 = 1.05;

impl Metric3d {
    pub fn open(path: &str) -> Result<Metric3d, String> {
        let b = ort::session::Session::builder(common::ort::env()).map_err(|e| e.to_string())?;
        let mut b = b.with_execution_providers([ort::ep::DirectML::default().build()]).map_err(|e| e.to_string())?;
        let sess = b.commit_from_file(path).map_err(|e| format!("{path}: {e}"))?;
        Ok(Metric3d { sess })
    }

    pub fn run(&mut self, rgb: &[u8], w: usize, h: usize, intr: &kin::Intr) -> Result<Vec<u16>, String> {
        let (iw, ih) = (((w as f64 * M3D_SCALE / 14.0).round() as usize) * 14, ((h as f64 * M3D_SCALE / 14.0).round() as usize) * 14);
        let img = image::RgbImage::from_raw(w as u32, h as u32, rgb.to_vec()).ok_or("사진 크기")?;
        let r = image::imageops::resize(&img, iw as u32, ih as u32, image::imageops::FilterType::CatmullRom);
        let mut x = vec![0f32; 3 * iw * ih];
        for (i, p) in r.pixels().enumerate() {
            for c in 0..3 {
                x[c * iw * ih + i] = p[c] as f32;
            }
        }
        let t = ort::value::TensorRef::from_array_view(([1usize, 3, ih, iw], &x[..])).map_err(|e| e.to_string())?;
        let out = self.sess.run(ort::inputs!["pixel_values" => t]).map_err(|e| e.to_string())?;
        let (sh, d) = out["predicted_depth"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        let (dh, dw) = (sh[1] as usize, sh[2] as usize);
        // 초점 1000 화소 기준 → 이 크기의 초점 거리(가로 · 세로 평균)
        let f = 0.5 * (intr.f + intr.fy) * iw as f64 / w as f64;
        let k = (f / 1000.0) as f32;
        let m: Vec<f32> = d.iter().map(|z| z * k).collect();
        Ok(to_mm_bilinear(&m, dw, dh, w, h))
    }
}

/// 미터 깊이(dw × dh) → 사진 크기 mm(쌍선형)
fn to_mm_bilinear(d: &[f32], dw: usize, dh: usize, w: usize, h: usize) -> Vec<u16> {
    let mut out = vec![0u16; w * h];
    for v in 0..h {
        let fy = ((v as f32 + 0.5) * dh as f32 / h as f32 - 0.5).clamp(0.0, (dh - 1) as f32);
        let (y0, ty) = (fy.floor() as usize, fy - fy.floor());
        let y1 = (y0 + 1).min(dh - 1);
        for u in 0..w {
            let fx = ((u as f32 + 0.5) * dw as f32 / w as f32 - 0.5).clamp(0.0, (dw - 1) as f32);
            let (x0, tx) = (fx.floor() as usize, fx - fx.floor());
            let x1 = (x0 + 1).min(dw - 1);
            let a = d[y0 * dw + x0] * (1.0 - tx) + d[y0 * dw + x1] * tx;
            let b = d[y1 * dw + x0] * (1.0 - tx) + d[y1 * dw + x1] * tx;
            let z = a * (1.0 - ty) + b * ty;
            out[v * w + u] = if z.is_finite() && z > 0.0 { (z * 1000.0).round().min(65535.0) as u16 } else { 0 };
        }
    }
    out
}

/// 책상 평면 배율: 화소 광선이 책상 평면(z = `kin::DESK_Z`)에 닿는 광축 거리 / 모델 깊이.
/// 물체 화소는 평면보다 가까워 비율이 커지므로 중앙값에서 시작해 평면과 5 % 안에 드는 화소로 두 번 다시 잰다.
/// 집게(카메라 0.12 m 안)는 뺀다. 책상이 거의 안 보이면(평면 화소 2,000 개 미만) None
pub fn plane_scale(d: &[u16], w: usize, h: usize, cam: &kin::Pose, intr: &kin::Intr) -> Option<f64> {
    let mut r = Vec::with_capacity(w * h / 16);
    for v in (0..h).step_by(2) {
        for u in (0..w).step_by(2) {
            let z = d[v * w + u] as f64 / 1000.0;
            if z <= 0.0 {
                continue;
            }
            let ray = [(u as f64 + 0.5 - intr.cx) / intr.f, -(v as f64 + 0.5 - intr.cy) / intr.fy, -1.0];
            let dz = cam.r[2][0] * ray[0] + cam.r[2][1] * ray[1] + cam.r[2][2] * ray[2];
            if dz > -1e-3 {
                continue;
            }
            let t = (kin::DESK_Z - cam.p[2]) / dz;
            if t > 0.12 {
                r.push(t / z);
            }
        }
    }
    if r.len() < 500 {
        return None;
    }
    let med = |v: &mut Vec<f64>| -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let mut s = med(&mut r.clone());
    let mut n = 0;
    for _ in 0..2 {
        let mut inl: Vec<f64> = r.iter().copied().filter(|x| (x / s - 1.0).abs() < 0.05).collect();
        n = inl.len();
        if n < 100 {
            return None;
        }
        s = med(&mut inl);
    }
    (n >= 500).then_some(s)
}
