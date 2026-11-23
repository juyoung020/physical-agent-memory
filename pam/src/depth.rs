//! 단안 깊이(선택): 신경망이 낸 상대 깊이를 장면마다 FK 로 아는 책상 평면에 맞춰 미터로 바꾼다.
//!   - 시차 모델(Depth Anything V2): a · 출력 + b ≈ 1 / 평면 깊이 (책상 화소로 최소제곱, 큰 잔차 버리고 한 번 더)
//!   - 깊이 모델(Metric3D v2): a · 출력 + b ≈ 평면 깊이
//! 책상 화소 = 물체 마스크 · 집게 밖이고 평면 깊이가 0.08–0.8 m 인 곳. 맞춤 잔차(책상 AbsRel)가 신뢰도다.
//! 깊이는 카메라 광축 거리(z)다.

use std::path::Path;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Disparity,
    Depth,
}

/// 미리 계산한 DA3 Metric-L 깊이(`da3.dl`, ObjectSAM depth/tools/da3_label: "DA3L0001", u32 개수, 사진마다
/// u32 이름 길이 · 이름 · u16 h · u16 w · fp16 깊이[h·w] · u8 하늘[h·w], 지도는 사진 전체를 늘려 덮음). 재생 검증용
pub struct Da3File {
    file: std::sync::Mutex<std::fs::File>,
    index: std::collections::HashMap<String, (u64, usize, usize)>,
}
impl Da3File {
    pub fn open(p: &Path) -> Result<Da3File, String> {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = std::fs::File::open(p).map_err(|e| format!("{}: {e}", p.display()))?;
        let mut head = [0u8; 12];
        f.read_exact(&mut head).map_err(|e| e.to_string())?;
        if &head[..8] != b"DA3L0001" {
            return Err(format!("{}: not DA3L0001", p.display()));
        }
        let n = u32::from_le_bytes([head[8], head[9], head[10], head[11]]) as usize;
        let mut index = std::collections::HashMap::new();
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
            index.insert(String::from_utf8_lossy(&name).into_owned(), (pos, h, w));
            pos += (h * w * 3) as u64;
            f.seek(SeekFrom::Start(pos)).map_err(|e| e.to_string())?;
        }
        Ok(Da3File { file: std::sync::Mutex::new(f), index })
    }
    /// 그 사진의 깊이 지도(f32, w × h)
    pub fn get(&self, path: &Path) -> Option<(Vec<f32>, usize, usize)> {
        use std::io::{Read, Seek, SeekFrom};
        let &(off, h, w) = self.index.get(path.to_str()?)?;
        if h == 0 || w == 0 {
            return None;
        }
        let mut b = vec![0u8; h * w * 2];
        let mut f = self.file.lock().unwrap();
        f.seek(SeekFrom::Start(off)).ok()?;
        f.read_exact(&mut b).ok()?;
        Some((b.chunks_exact(2).map(|c| f16(u16::from_le_bytes([c[0], c[1]]))).collect(), w, h))
    }
}
fn f16(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as u32, (h & 0x3ff) as u32);
    let v = if e == 0 { (m as f32) * 2f32.powi(-24) } else if e == 31 { f32::INFINITY } else { f32::from_bits(((e + 112) << 23) | (m << 13)) };
    if s == 1 { -v } else { v }
}

pub struct Mono {
    /// 실시간 여러 시점 깊이(있으면 모델 · 파일 대신). 쓰기 전 `pose` 에 지금 자세를 넣음
    pub mv: Option<Da3MvLive>,
    pub pose: Option<(kin::Pose, kin::Intr)>,
    /// 마지막 책상 맞춤 a · b(책상이 안 보이는 장면용)
    pub last_fit: Option<(f64, f64)>,
    /// 실시간 여러 시점 깊이 일꾼(있으면 지도는 이 결과로만, 장면 고리는 기다리지 않음)
    pub worker: Option<Da3MvWorker>,
    /// 미리 계산한 깊이 파일(있으면 모델 대신)
    pub file: Option<Da3File>,
    sess: Option<ort::session::Session>,
    pub kind: Kind,
    pub name: String,
    /// 비 보정 지수: Some(γ) 면 깊이 = FK 책상 평면 깊이 × (모델 깊이 / 모델 자체 책상 평면 깊이)^γ (책상 화소는 FK 그대로)
    pub gamma: Option<f64>,
    mw: usize,
    mh: usize,
    buf: Vec<f32>,
}

impl Mono {
    /// 실시간 여러 시점 깊이(DA3 any-view, K 장): 책상 선형 맞춤(gamma None)
    pub fn da3mv(dir: &Path, k: usize) -> Result<Mono, String> {
        let mv = Da3MvLive::open(dir, k, 2048)?;
        Ok(Mono { mv: Some(mv), pose: None, last_fit: None, worker: None, file: None, sess: None, kind: Kind::Depth, gamma: None, name: format!("da3mv K={k}"), mw: 0, mh: 0, buf: vec![] })
    }
    /// 실시간 여러 시점 깊이(비동기 일꾼, K 장)
    pub fn da3mv_async(dir: &Path, k: usize) -> Result<Mono, String> {
        let w = Da3MvWorker::start(dir, k)?;
        Ok(Mono { mv: None, pose: None, last_fit: None, worker: Some(w), file: None, sess: None, kind: Kind::Depth, gamma: None, name: format!("da3mv K={k} (async)"), mw: 0, mh: 0, buf: vec![] })
    }
    pub fn new(path: &Path, kind: Kind, threads: usize) -> Result<Mono, String> {
        if path.extension().is_some_and(|e| e == "dl") {
            return Ok(Mono { mv: None, pose: None, last_fit: None, worker: None, file: Some(Da3File::open(path)?), sess: None, kind: Kind::Depth, gamma: Some(1.0), name: "da3-metric-large(file)".into(), mw: 0, mh: 0, buf: vec![] });
        }
        Ok(Mono {
            mv: None,
            pose: None,
            last_fit: None,
            worker: None,
            file: None,
            sess: Some(vision::session(path, threads)?),
            kind,
            gamma: None,
            name: path.file_stem().unwrap().to_string_lossy().into_owned(),
            mw: 518,
            // PAM_DEPTH_SQUARE=1: 정사각으로 늘려 넣기(웹캠 시절 ondevice 768² 와 같은 생각)
            mh: if std::env::var("PAM_DEPTH_SQUARE").is_ok() { 518 } else { 392 },
            buf: vec![],
        })
    }
    /// RGB w×h → 모델 출력(mw' × mh' 격자, 값 그대로)과 그 크기
    pub fn run(&mut self, rgb: &[u8], w: usize, h: usize) -> Result<(Vec<f32>, usize, usize), String> {
        if let (Some(mv), Some((cam, intr))) = (self.mv.as_mut(), self.pose) {
            return mv.run(rgb, w, h, &cam, &intr);
        }
        let (mw, mh) = (self.mw, self.mh);
        self.buf.resize(3 * mw * mh, 0.0);
        let (mean, std) = ([0.485f32, 0.456, 0.406], [0.229f32, 0.224, 0.225]);
        for y in 0..mh {
            let sy = ((y as f32 + 0.5) * h as f32 / mh as f32) as usize;
            for x in 0..mw {
                let sx = ((x as f32 + 0.5) * w as f32 / mw as f32) as usize;
                for c in 0..3 {
                    let v = rgb[(sy.min(h - 1) * w + sx.min(w - 1)) * 3 + c] as f32;
                    self.buf[c * mw * mh + y * mw + x] = match self.kind {
                        Kind::Disparity => (v / 255.0 - mean[c]) / std[c],
                        Kind::Depth => v, // Metric3D ONNX 는 0..255 를 받아 안에서 정규화
                    };
                }
            }
        }
        let t = ort::value::TensorRef::from_array_view(([1usize, 3, mh, mw], &self.buf[..])).map_err(|e| e.to_string())?;
        let out = self.sess.as_mut().ok_or("no session")?.run(ort::inputs![t]).map_err(|e| e.to_string())?;
        let (s, v) = out["predicted_depth"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        let (oh, ow) = (s[s.len() - 2] as usize, s[s.len() - 1] as usize);
        Ok((v.to_vec(), ow, oh))
    }
}

/// 책상에 맞춘 깊이 지도(화면 w×h, 광축 거리 m)와 맞춤 정보
pub struct Aligned {
    pub z: Vec<f32>,
    pub w: usize,
    pub h: usize,
    /// 맞춤에 쓴 책상 화소의 상대 오차 중앙값(신뢰도)
    pub fit_absrel: f64,
    /// 맞춘 a · b(모델값 → 목표, 시차 모델은 1/깊이). 책상이 안 보이는 장면에 다시 씀
    pub ab: (f64, f64),
    #[allow(dead_code)]
    pub n_fit: usize,
}

/// 평면 광축 거리: 화소 광선과 책상 평면 교점의 카메라 z 거리(없으면 0)
pub fn plane_z(cam: &kin::Pose, intr: &kin::Intr, u: f64, v: f64) -> f64 {
    let d = intr.ray(cam, u, v);
    if d[2] > -0.02 {
        return 0.0;
    }
    let t = (kin::DESK_Z - cam.p[2]) / d[2];
    let pc = kin::mtv(&cam.r, kin::scale(d, t));
    -pc[2]
}

/// 모델 출력 → 화면 크기 깊이. `desk(u,v)` 가 참인 화소(표본)로 맞춘다. 맞춤용은 짝수 칸, 평가용은 홀수 칸(`holdout`)
pub fn align(
    raw: &[f32], ow: usize, oh: usize, kind: Kind, cam: &kin::Pose, intr: &kin::Intr, desk: &dyn Fn(usize, usize) -> bool,
    holdout: Option<&mut Vec<(f64, f64)>>, gamma: Option<f64>,
) -> Option<Aligned> {
    let (w, h) = (intr.w, intr.h);
    let sample = |u: usize, v: usize| -> f64 {
        let x = ((u as f64 + 0.5) * ow as f64 / w as f64) as usize;
        let y = ((v as f64 + 0.5) * oh as f64 / h as f64) as usize;
        raw[y.min(oh - 1) * ow + x.min(ow - 1)] as f64
    };
    let mut pts: Vec<(f64, f64, bool)> = vec![]; // (모델값, 목표, 맞춤용?)
    let step = 8;
    for v in (step / 2..h).step_by(step) {
        for u in (step / 2..w).step_by(step) {
            if !desk(u, v) {
                continue;
            }
            let pz = plane_z(cam, intr, u as f64 + 0.5, v as f64 + 0.5);
            if !(0.08..0.8).contains(&pz) {
                continue;
            }
            let m = sample(u, v);
            let target = if kind == Kind::Disparity { 1.0 / pz } else { pz };
            pts.push((m, target, ((u / step) + (v / step)) % 2 == 0));
        }
    }
    if pts.iter().filter(|p| p.2).count() < 30 {
        return None;
    }
    // 최소제곱 a·m + b ≈ target, 두 번째는 잔차 상위 20 % 를 빼고
    let fit = |use_: &dyn Fn(&(f64, f64, bool)) -> bool| -> (f64, f64) {
        let (mut sm, mut st, mut smm, mut smt, mut n) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for p in pts.iter().filter(|p| p.2 && use_(p)) {
            sm += p.0;
            st += p.1;
            smm += p.0 * p.0;
            smt += p.0 * p.1;
            n += 1.0;
        }
        let a = (n * smt - sm * st) / (n * smm - sm * sm).max(1e-12);
        (a, (st - a * sm) / n)
    };
    let (a0, b0) = fit(&|_| true);
    let mut res: Vec<f64> = pts.iter().filter(|p| p.2).map(|p| (a0 * p.0 + b0 - p.1).abs()).collect();
    res.sort_by(|x, y| x.total_cmp(y));
    let cut = res[(res.len() as f64 * 0.8) as usize];
    let (a, b) = fit(&|p| (a0 * p.0 + b0 - p.1).abs() <= cut);
    let to_z = |m: f64| -> f64 {
        let y = a * m + b;
        if kind == Kind::Disparity { if y > 1e-3 { 1.0 / y } else { 0.0 } } else { y }
    };
    let mut rel: Vec<f64> = vec![];
    let mut ho = holdout;
    for p in &pts {
        let pz = if kind == Kind::Disparity { 1.0 / p.1 } else { p.1 };
        let z = to_z(p.0);
        if p.2 {
            rel.push((z - pz).abs() / pz);
        } else if let Some(hv) = ho.as_deref_mut() {
            hv.push((z, pz));
        }
    }
    rel.sort_by(|x, y| x.total_cmp(y));
    let mut z = vec![0f32; w * h];
    for v in 0..h {
        for u in 0..w {
            z[v * w + u] = to_z(sample(u, v)) as f32;
        }
    }
    if let Some(g) = gamma {
        // 모델 자체 책상 평면: 책상 화소의 모델 3D 점에 z = p0 + p1·X + p2·Y 를 맞춤 → 화소 광선에서 z = p0 / (1 − p1·xn − p2·yn)
        let (mut a, mut bb) = ([[0f64; 3]; 3], [0f64; 3]);
        for vv in (4..h).step_by(8) {
            for uu in (4..w).step_by(8) {
                if !desk(uu, vv) || plane_z(cam, intr, uu as f64 + 0.5, vv as f64 + 0.5) <= 0.0 {
                    continue;
                }
                let zz = z[vv * w + uu] as f64;
                if !(0.03..2.0).contains(&zz) {
                    continue;
                }
                let dc = intr.cam_dir(uu as f64 + 0.5, vv as f64 + 0.5);
                let (xn, yn) = (dc[0], -dc[1]);
                let r = [1.0, xn * zz, yn * zz];
                for i in 0..3 {
                    for j in 0..3 {
                        a[i][j] += r[i] * r[j];
                    }
                    bb[i] += r[i] * zz;
                }
            }
        }
        let p = solve3(a, bb)?;
        for vv in 0..h {
            for uu in 0..w {
                let pz = plane_z(cam, intr, uu as f64 + 0.5, vv as f64 + 0.5);
                let dc = intr.cam_dir(uu as f64 + 0.5, vv as f64 + 0.5);
                let (xn, yn) = (dc[0], -dc[1]);
                let den = 1.0 - p[1] * xn - p[2] * yn;
                let zp = if den > 1e-3 { p[0] / den } else { 0.0 };
                let zm = z[vv * w + uu] as f64;
                z[vv * w + uu] = if pz > 0.0 && zp > 0.0 && zm > 0.0 { (pz * (zm / zp).powf(g)) as f32 } else { 0.0 };
            }
        }
    }
    Some(Aligned { z, w, h, fit_absrel: rel[rel.len() / 2], ab: (a, b), n_fit: rel.len() })
}

/// 책상이 안 보이는 장면(앞 · 옆을 봄): 마지막으로 책상에 맞춘 a · b 를 그대로 써 모델값 → 광축 거리(같은 카메라 · 비슷한 장면이면 축척이 이어짐)
pub fn apply_fit(raw: &[f32], ow: usize, oh: usize, kind: Kind, w: usize, h: usize, ab: (f64, f64)) -> Aligned {
    let mut z = vec![0f32; w * h];
    for v in 0..h {
        for u in 0..w {
            let x = ((u as f64 + 0.5) * ow as f64 / w as f64) as usize;
            let y = ((v as f64 + 0.5) * oh as f64 / h as f64) as usize;
            let m = raw[y.min(oh - 1) * ow + x.min(ow - 1)] as f64;
            let t = ab.0 * m + ab.1;
            z[v * w + u] = if kind == Kind::Disparity { if t > 1e-3 { (1.0 / t) as f32 } else { 0.0 } } else { t as f32 };
        }
    }
    Aligned { z, w, h, fit_absrel: f64::NAN, ab, n_fit: 0 }
}

impl Aligned {
    /// 화소의 세계 점(깊이 = 광축 거리)
    pub fn point(&self, cam: &kin::Pose, intr: &kin::Intr, u: f64, v: f64) -> Option<kin::V3> {
        let zz = self.z[(v as usize).min(self.h - 1) * self.w + (u as usize).min(self.w - 1)] as f64;
        if !(0.03..1.5).contains(&zz) {
            return None;
        }
        let pc = kin::scale(intr.cam_dir(u, v), zz);
        Some(kin::add(cam.p, kin::mv(&cam.r, pc)))
    }
}

/// 깊이 공급자: 책상에 맞춘 단안 깊이(맞춤 실패 · 범위 밖이면 책상 평면)
pub struct MonoSource {
    pub a: Option<Aligned>,
}
impl kin::DepthSource for MonoSource {
    fn point(&self, cam: &kin::Pose, intr: &kin::Intr, u: f64, v: f64, h: f64) -> Option<kin::V3> {
        if let Some(a) = &self.a {
            if let Some(p) = a.point(cam, intr, u, v) {
                if p[2] >= kin::DESK_Z - 0.01 && p[2] < kin::DESK_Z + 0.25 {
                    return Some(p);
                }
            }
        }
        kin::DeskPlane { desk_z: kin::DESK_Z }.point(cam, intr, u, v, h)
    }
    fn name(&self) -> &'static str {
        "mono-aligned"
    }
}

fn solve3(a: [[f64; 3]; 3], b: [f64; 3]) -> Option<[f64; 3]> {
    let det = |m: &[[f64; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let d = det(&a);
    if d.abs() < 1e-12 {
        return None;
    }
    let mut x = [0.0; 3];
    for k in 0..3 {
        let mut m = a;
        for i in 0..3 {
            m[i][k] = b[i];
        }
        x[k] = det(&m) / d;
    }
    Some(x)
}

/// 실시간 여러 시점 깊이(DA3 any-view, pam-infer `da3mv`): 지금 사진 + 최근 키 사진(카메라 2 cm · 5° 넘게 움직일 때, 최대 12 장) 중
/// 지금과 기선 ≥ 5 cm · 서로 ≥ 5 cm · 25 cm 안 · 광축 40° 안을 먼 순으로 K−1 장, FK 자세 · 내부 파라미터를 함께 넣어 미터 깊이.
/// 지금 사진의 깊이만 돌려줌(책상 선형 맞춤은 align 이 함)
pub struct Da3MvLive {
    m: pam_infer::Model,
    ring: std::collections::VecDeque<(Vec<u8>, kin::Pose)>,
    pub k: usize,
    pub last_ms: f64,
}
impl Da3MvLive {
    pub fn open(dir: &Path, k: usize, mem_mb: usize) -> Result<Da3MvLive, String> {
        let m = pam_infer::Model::open("da3mv", &dir.to_string_lossy(), mem_mb, &crate::home("~/pam/models/.cache").to_string_lossy())?;
        Ok(Da3MvLive { m, ring: Default::default(), k: k.clamp(1, 8), last_ms: 0.0 })
    }
    fn k9(i: &kin::Intr) -> [f32; 9] {
        [i.f as f32, 0.0, i.cx as f32, 0.0, i.fy as f32, i.cy as f32, 0.0, 0.0, 1.0]
    }
    /// OpenCV 카메라(x 오른쪽, y 아래, z 앞) → 세계, 행 우선 4×4
    fn t_wc(c: &kin::Pose) -> [f32; 16] {
        let r = c.r;
        [
            r[0][0] as f32, -r[0][1] as f32, -r[0][2] as f32, c.p[0] as f32,
            r[1][0] as f32, -r[1][1] as f32, -r[1][2] as f32, c.p[1] as f32,
            r[2][0] as f32, -r[2][1] as f32, -r[2][2] as f32, c.p[2] as f32,
            0.0, 0.0, 0.0, 1.0,
        ]
    }
    pub fn run(&mut self, rgb: &[u8], w: usize, h: usize, cam: &kin::Pose, intr: &kin::Intr) -> Result<(Vec<f32>, usize, usize), String> {
        let t0 = std::time::Instant::now();
        let fwd = |c: &kin::Pose| kin::col(&c.r, 2);
        let mut pick: Vec<usize> = vec![];
        let mut cand: Vec<(usize, f64)> = self
            .ring
            .iter()
            .enumerate()
            .filter_map(|(i, (_, c))| {
                let b = kin::norm(kin::sub(c.p, cam.p));
                let ang = kin::dot(fwd(c), fwd(cam)).clamp(-1.0, 1.0).acos();
                ((0.05..0.25).contains(&b) && ang < 40f64.to_radians()).then_some((i, b))
            })
            .collect();
        cand.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (i, _) in cand {
            if pick.len() + 1 >= self.k {
                break;
            }
            if pick.iter().all(|&j| kin::norm(kin::sub(self.ring[j].1.p, self.ring[i].1.p)) >= 0.05) {
                pick.push(i);
            }
        }
        let mut ims: Vec<&[u8]> = vec![rgb];
        let mut ks = vec![Self::k9(intr)];
        let mut ts = vec![Self::t_wc(cam)];
        for &i in &pick {
            ims.push(&self.ring[i].0);
            ks.push(Self::k9(intr));
            ts.push(Self::t_wc(&self.ring[i].1));
        }
        let mut d = self.m.depth_mv(&ims, w, h, &ks, &ts)?;
        let z = d.swap_remove(0);
        // 키 사진 더하기
        if self.ring.back().is_none_or(|(_, c)| kin::norm(kin::sub(c.p, cam.p)) > 0.02 || kin::dot(fwd(c), fwd(cam)).clamp(-1.0, 1.0).acos() > 5f64.to_radians()) {
            self.ring.push_back((rgb.to_vec(), *cam));
            while self.ring.len() > 12 {
                self.ring.pop_front();
            }
        }
        self.last_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok((z, w, h))
    }
}

/// 실시간 여러 시점 깊이를 장면 고리 밖 일꾼 스레드에서: 비어 있으면 지금 장면을 맡기고, 끝난 결과를 다음 장면들이 받아 지도에 넣는다
/// (카메라 15 장/초 중 처리할 수 있는 가장 새 장면만, 지도는 결과가 도착한 순서로)
pub struct DepthJob {
    pub rgb: Vec<u8>,
    pub w: usize,
    pub h: usize,
    pub cam: kin::Pose,
    pub intr: kin::Intr,
    pub q: [f64; 6],
    pub t: f64,
}
pub struct DepthDone {
    pub job: DepthJob,
    /// 미터 깊이(광축 거리, w×h)
    pub z: Vec<f32>,
    pub ms: f64,
}
pub struct Da3MvWorker {
    tx: std::sync::mpsc::Sender<DepthJob>,
    rx: std::sync::mpsc::Receiver<DepthDone>,
    busy: std::sync::Arc<std::sync::atomic::AtomicBool>,
}
impl Da3MvWorker {
    pub fn start(dir: &Path, k: usize) -> Result<Da3MvWorker, String> {
        let (tx, jrx) = std::sync::mpsc::channel::<DepthJob>();
        let (dtx, rx) = std::sync::mpsc::channel::<DepthDone>();
        let busy = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let b2 = busy.clone();
        let (otx, orx) = std::sync::mpsc::channel::<Result<(), String>>();
        let dir = dir.to_path_buf();
        std::thread::Builder::new()
            .name("da3mv".into())
            .spawn(move || {
                let mut mv = match Da3MvLive::open(&dir, k, 2048) {
                    Ok(m) => {
                        let _ = otx.send(Ok(()));
                        m
                    }
                    Err(e) => {
                        let _ = otx.send(Err(e));
                        return;
                    }
                };
                while let Ok(job) = jrx.recv() {
                    let t0 = std::time::Instant::now();
                    if let Ok((z, _, _)) = mv.run(&job.rgb, job.w, job.h, &job.cam, &job.intr) {
                        let _ = dtx.send(DepthDone { job, z, ms: t0.elapsed().as_secs_f64() * 1e3 });
                    }
                    b2.store(false, std::sync::atomic::Ordering::SeqCst);
                }
            })
            .map_err(|e| e.to_string())?;
        orx.recv().map_err(|e| e.to_string())??;
        Ok(Da3MvWorker { tx, rx, busy })
    }
    /// 일꾼이 비어 있으면 맡김(참), 바쁘면 건너뜀
    pub fn submit(&self, job: DepthJob) -> bool {
        if self.busy.swap(true, std::sync::atomic::Ordering::SeqCst) {
            return false;
        }
        self.tx.send(job).is_ok()
    }
    pub fn drain(&self) -> Vec<DepthDone> {
        self.rx.try_iter().collect()
    }
}

/// 미터 깊이(여러 시점) → 책상 선형 맞춤(`desk` 화소, 실패하면 미터 그대로)
pub fn align_metric(z: &[f32], w: usize, h: usize, cam: &kin::Pose, intr: &kin::Intr, desk: &dyn Fn(usize, usize) -> bool) -> Vec<f32> {
    match align(z, w, h, Kind::Depth, cam, intr, desk, None, None) {
        Some(a) if a.fit_absrel < 0.06 => a.z,
        _ => z.to_vec(),
    }
}
