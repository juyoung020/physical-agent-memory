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
    /// 빈 파일(실시간 깊이만 쓸 때): 어떤 사진도 없음
    pub fn empty() -> Da3File {
        Da3File { file: std::sync::Mutex::new(std::fs::File::open("/dev/null").expect("/dev/null")), index: Default::default() }
    }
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
    /// SLAM(원본 ondevice 위치 루프 + FK 사전): 있으면 깊이 결과를 SLAM 에 넣고 SLAM 자세로 지도에(PAM_SLAM=0 이면 끔)
    pub slam: Option<std::sync::Mutex<crate::slamrun::SlamRun>>,
    /// 미리 계산한 깊이 파일(있으면 모델 대신)
    pub file: Option<Da3File>,
    pub kind: Kind,
    pub name: String,
    /// 비 보정 지수: Some(γ) 면 깊이 = FK 책상 평면 깊이 × (모델 깊이 / 모델 자체 책상 평면 깊이)^γ (책상 화소는 FK 그대로)
    pub gamma: Option<f64>,
}

impl Mono {
    /// 실시간 여러 시점 깊이(DA3 any-view, K 장): 책상 선형 맞춤(gamma None)
    pub fn da3mv(dir: &Path, k: usize) -> Result<Mono, String> {
        let mv = Da3MvLive::open(dir, k, 2048)?;
        Ok(Mono { mv: Some(mv), pose: None, last_fit: None, worker: None, slam: None, file: None, kind: Kind::Depth, gamma: None, name: format!("da3mv K={k}") })
    }
    /// 실시간 여러 시점 깊이(비동기 일꾼, K 장)
    pub fn da3mv_async(dir: &Path, k: usize) -> Result<Mono, String> {
        let w = Da3MvWorker::start(dir, k)?;
        let slam = if std::env::var("PAM_SLAM").is_ok_and(|v| v == "0") { None } else { Some(std::sync::Mutex::new(crate::slamrun::SlamRun::start()?)) };
        Ok(Mono { mv: None, pose: None, last_fit: None, worker: Some(w), slam, file: None, kind: Kind::Depth, gamma: None, name: format!("da3mv K={k} (async)") })
    }
    /// 미리 계산한 DA3 깊이 파일(`.dl`, 재생 검증용)
    pub fn file(path: &Path) -> Result<Mono, String> {
        Ok(Mono { mv: None, pose: None, last_fit: None, worker: None, slam: None, file: Some(Da3File::open(path)?), kind: Kind::Depth, gamma: Some(1.0), name: "da3-metric-large(file)".into() })
    }
    /// RGB w×h → 모델 출력(격자, 값 그대로)과 그 크기: 실시간 DA3(동기)만
    pub fn run(&mut self, rgb: &[u8], w: usize, h: usize) -> Result<(Vec<f32>, usize, usize), String> {
        match (self.mv.as_mut(), self.pose) {
            (Some(mv), Some((cam, intr))) => mv.run(rgb, w, h, &cam, &intr),
            _ => Err("depth: no live DA3 model".into()),
        }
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

pub(crate) fn solve3(a: [[f64; 3]; 3], b: [f64; 3]) -> Option<[f64; 3]> {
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
/// 실시간 여러 시점 깊이(DA3 any-view 스트리밍, pam-infer `Model::depth_step`): 엔진이 키프레임 링(인코딩 캐시)과 시점 고르기를 맡고,
/// 장면마다 지금 사진만 새로 인코딩해 K 장(지금 + 링 K−1)으로 지금 사진의 미터 깊이 · 신뢰도를 낸다. 책상 선형 맞춤은 align 이 함
pub struct Da3MvLive {
    m: pam_infer::Model,
    pub k: usize,
    pub last_ms: f64,
    /// 마지막 장면의 신뢰도(w×h, 0..1 로 줄인 것)
    pub conf: Vec<f32>,
    /// 마지막 장면의 미터 배율(Umeyama) · 쓴 시점 수
    pub last_scale: f32,
    pub last_views: i32,
}
impl Da3MvLive {
    pub fn open(dir: &Path, k: usize, mem_mb: usize) -> Result<Da3MvLive, String> {
        // 메모리 상한은 프로세스 공용 풀(다른 모델과 같은 값을 써야 줄이지 않음)
        let _ = mem_mb;
        let mut m = pam_infer::Model::open("da3mv", &dir.to_string_lossy(), vision::GPU_MEM_MB, "")?;
        // 시점 고르기 최소 기선(PAM_DA3MV_BASE m, 기본 엔진값 0.01) · 새 키프레임 2 cm · 8°
        if let Some(b) = std::env::var("PAM_DA3MV_BASE").ok().and_then(|s| s.parse::<f32>().ok()) {
            m.depth_config(&pam_infer::DepthStreamOpts { kf_min_dist: 0.02, kf_min_angle_deg: 8.0, min_baseline: b, max_dist: 0.25, max_angle_deg: 40.0 })?;
        }
        Ok(Da3MvLive { m, k: k.clamp(1, 8), last_ms: 0.0, conf: vec![], last_scale: 0.0, last_views: 0 })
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
        let (z, c, info) = self.m.depth_step(rgb, w, h, &Self::k9(intr), &Self::t_wc(cam), self.k)?;
        self.last_scale = info.scale;
        self.last_views = info.views;
        // 신뢰도(exp + 1 ≥ 1) → 0..1
        self.conf = c.iter().map(|x| ((x - 1.0) / 4.0).clamp(0.05, 1.0)).collect();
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
    /// 신뢰도 0..1(w×h)
    pub conf: Vec<f32>,
    /// 엔진 미터 배율 · 시점 수
    pub scale: f32,
    pub views: i32,
    /// FK 기선 스테레오로 곱한 배율(NaN = 못 구함) · 스테레오 점 수
    pub fk_scale: f64,
    pub n_stereo: usize,
    /// 맞춤 안쪽 스테레오 점(세계, 색): 지도에 높은 무게로
    pub stereo_pts: Vec<(kin::V3, [u8; 3])>,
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
                let mut keys: std::collections::VecDeque<crate::mvs::Key> = Default::default();
                while let Ok(job) = jrx.recv() {
                    let t0 = std::time::Instant::now();
                    if let Ok((mut z, _, _)) = mv.run(&job.rgb, job.w, job.h, &job.cam, &job.intr) {
                        let conf = std::mem::take(&mut mv.conf);
                        let sf = stereo_fit(&mut keys, &job.rgb, job.w, job.h, &job.cam, &job.intr, &mut z);
                        // 잔차가 작을 때만 믿음(2 % 안)
                        let fk_scale = if sf.rel_res < 0.02 { sf.a } else { f64::NAN };
                        let n_stereo = sf.inliers;
                        let stereo_pts = if fk_scale.is_finite() { sf.points } else { vec![] };
                        FK_LOG.lock().unwrap().insert(job.t.to_bits(), (fk_scale, n_stereo));
                        let _ = dtx.send(DepthDone { job, z, conf, scale: mv.last_scale, views: mv.last_views, fk_scale, n_stereo, stereo_pts, ms: t0.elapsed().as_secs_f64() * 1e3 });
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

/// 실시간 미터 깊이의 책상 맞춤(장면마다): 책상이 보이면 선형 맞춤 a · b 를 기억해 쓰고, 안 보이면 마지막 a · b(없으면 미터 그대로).
/// 장면마다 (시각, 엔진 배율, 시점 수, a, b, 책상 오차, 맞춤 여부)를 `data/depth_scale.jsonl` 에 남김(원인 분리용)
pub fn align_metric_track(z: &[f32], w: usize, h: usize, cam: &kin::Pose, intr: &kin::Intr, desk: &dyn Fn(usize, usize) -> bool, t: f64, scale: f32, views: i32) -> Vec<f32> {
    // 최근 책상 맞춤 a · b(최대 30)와 최근 엔진 배율(30): 책상이 안 보이는 장면은 맞춤 중앙값, 엔진 배율이 중앙값 ±10 % 안이면 믿음
    static FITS: std::sync::Mutex<std::collections::VecDeque<(f64, f64)>> = std::sync::Mutex::new(std::collections::VecDeque::new());
    static SCALES: std::sync::Mutex<std::collections::VecDeque<f32>> = std::sync::Mutex::new(std::collections::VecDeque::new());
    static LOG: std::sync::Mutex<Option<std::fs::File>> = std::sync::Mutex::new(None);
    // 마지막 맞춤 성공 여부(depth_ok 가 읽음)
    // 맞춤 수락: 책상 잔차(상대) PAM_FIT_RES(기본 0.05) 안, 기울기 a 가 PAM_FIT_AMIN..PAM_FIT_AMAX(기본 0.6..1.3) 안
    let envf = |k: &str, d: f64| std::env::var(k).ok().and_then(|x| x.parse::<f64>().ok()).unwrap_or(d);
    let (res_max, a_min, a_max) = (envf("PAM_FIT_RES", 0.05), envf("PAM_FIT_AMIN", 0.6), envf("PAM_FIT_AMAX", 1.3));
    let raw = align(z, w, h, Kind::Depth, cam, intr, desk, None, None);
    // 버린 맞춤도 기록(원인 분리): 날 a · b · 잔차
    let raw_fit = raw.as_ref().map(|a| (a.ab.0, a.ab.1, a.fit_absrel));
    let a = raw.filter(|a| a.fit_absrel < res_max && (a_min..=a_max).contains(&a.ab.0));
    let (out, ab, rel, fit) = match a {
        Some(a) => {
            let mut f = FITS.lock().unwrap();
            f.push_back(a.ab);
            while f.len() > 30 {
                f.pop_front();
            }
            (a.z, a.ab, a.fit_absrel, true)
        }
        None => {
            let f = FITS.lock().unwrap();
            if f.is_empty() {
                (z.to_vec(), (1.0, 0.0), f64::NAN, false)
            } else {
                let mut va: Vec<f64> = f.iter().map(|x| x.0).collect();
                let mut vb: Vec<f64> = f.iter().map(|x| x.1).collect();
                va.sort_by(|x, y| x.total_cmp(y));
                vb.sort_by(|x, y| x.total_cmp(y));
                let ab = (va[va.len() / 2], vb[vb.len() / 2]);
                (apply_fit(z, w, h, Kind::Depth, w, h, ab).z, ab, f64::NAN, false)
            }
        }
    };
    // 저차 보정장(PAM_FIT_LOWFREQ=1 평면 · 2 이차): 선형 맞춤 뒤 남는 장면 전체 기울기 · 휨을 책상 화소(짝수 칸)로 맞춤.
    // 맞추기 전 · 뒤 책상 상대 오차 중앙값을 홀수 칸(맞춤에 안 쓴 칸)에서 재서 기록
    let mut out = out;
    let lf = lowfreq_order();
    let res_before = desk_res(&out, w, h, cam, intr, desk);
    let lf_ok = lf > 0 && lowfreq_fit(&mut out, w, h, cam, intr, desk, lf).is_some();
    let res_after = if lf_ok { desk_res(&out, w, h, cam, intr, desk) } else { res_before };
    // 엔진 배율 일관성(최근 30 장 중앙값 ±10 %, PAM_SCALE_TOL)
    let consistent = {
        let mut s = SCALES.lock().unwrap();
        let mut v: Vec<f32> = s.iter().copied().collect();
        v.sort_by(|x, y| x.total_cmp(y));
        let tol: f32 = std::env::var("PAM_SCALE_TOL").ok().and_then(|x| x.parse().ok()).unwrap_or(0.10);
        // 시점 1 장(키프레임 링이 비었을 때)의 엔진 배율은 자리값이라 세지 않음
        let ok = views >= 2 && v.len() >= 10 && scale > 0.0 && (scale / v[v.len() / 2] - 1.0).abs() < tol;
        if scale > 0.0 && views >= 2 {
            s.push_back(scale);
            while s.len() > 30 {
                s.pop_front();
            }
        }
        ok
    };
    // 깊이 믿음: 책상 선형 맞춤, 또는 저차 보정 뒤 맞춤에 안 쓴 책상 칸 오차 < 3 %(PAM_FIT_LOWFREQ), 또는 배율 일치 — 배율 일치는
    // 책상이 안 보일 때만(책상이 보이는데 맞춤이 안 되면 그 장면 깊이가 책상과 어긋난다는 증거라 믿지 않음; PAM_DESK_VETO, 기본 켜짐)
    let fit_lf = lf_ok && res_after < 0.03;
    let veto = desk_veto() && raw_fit.is_some();
    LAST_FIT_OK.store(fit || fit_lf || (consistent && !veto), std::sync::atomic::Ordering::Relaxed);
    let fkv = FK_LOG.lock().unwrap().remove(&t.to_bits()).map(|x| (if x.0.is_finite() { serde_json::json!(x.0) } else { serde_json::Value::Null }, x.1)).unwrap_or((serde_json::Value::Null, 0));
    let mut lg = LOG.lock().unwrap();
    if lg.is_none() {
        *lg = std::fs::OpenOptions::new().create(true).append(true).open(crate::home(&std::env::var("PAM_DEPTH_LOG").unwrap_or_else(|_| "~/pam/data/depth_scale.jsonl".into()))).ok();
    }
    if let Some(f) = lg.as_mut() {
        use std::io::Write;
        let _ = writeln!(f, "{}", serde_json::json!({"t": t, "scale": scale, "views": views, "a": ab.0, "b": ab.1, "desk_absrel": rel, "fit": fit, "consistent": consistent, "cam_z": cam.p[2], "fk_scale": fkv.0, "n_stereo": fkv.1, "raw_fit": raw_fit.map(|r| [r.0, r.1, r.2]), "desk_res_holdout": [res_before, res_after], "lowfreq": lf_ok, "fit_lf": fit_lf, "veto": veto}));
    }
    out
}

/// 스테레오 기준 깊이 맞춤('스테레오가 기준, DA3 는 채우기'): 최근 키 사진(기선 3–12 cm)과 정면 평행 깊이 훑기로 얻은 믿을 만한 점 중
/// DA3 깊이가 매끈한 곳(이웃 ±4 px 깊이 차 2 % 안, 물체 가장자리 번짐 제외)에서 스테레오 깊이 = a · DA3 + b 를 RANSAC(150 번, 안쪽 = 잔차
/// 1.5 % + 2 mm)으로 맞추고 안쪽 점으로 다시 최소제곱. 안쪽 30 점 넘고 비율 50 % 넘고 a 0.4–2.5 면 z 를 고침.
/// 키 사진 고리도 갱신. 돌려줌: (a, 안쪽 점 수, 잔차 중앙값 상대, 안쪽 스테레오 점(세계, 색))
pub fn fk_scale_fix(keys: &mut std::collections::VecDeque<crate::mvs::Key>, rgb: &[u8], w: usize, h: usize, cam: &kin::Pose, intr: &kin::Intr, z: &mut [f32]) -> (f64, usize) {
    let r = stereo_fit(keys, rgb, w, h, cam, intr, z);
    (r.a, r.inliers)
}

pub struct StereoFit {
    pub a: f64,
    pub b: f64,
    pub inliers: usize,
    pub rel_res: f64,
    pub points: Vec<(kin::V3, [u8; 3])>,
}

pub fn stereo_fit(keys: &mut std::collections::VecDeque<crate::mvs::Key>, rgb: &[u8], w: usize, h: usize, cam: &kin::Pose, intr: &kin::Intr, z: &mut [f32]) -> StereoFit {
    let key = crate::mvs::Key::new(rgb, w, h, *cam, *intr);
    let nb = crate::mvs::pick_wide(&key, keys.make_contiguous(), 0.03, 0.12);
    let zat = |u: usize, v: usize| z[v.min(h - 1) * w + u.min(w - 1)] as f64;
    let mut pairs: Vec<(f64, f64, usize, usize)> = vec![];
    crate::mvs::sweep_depth(&key, &nb, 4, &mut |u, v, d| {
        let zz = zat(u, v);
        if zz <= 0.05 || u < 5 || v < 5 || u + 5 >= w || v + 5 >= h {
            return;
        }
        let smooth = [(4i64, 0i64), (-4, 0), (0, 4), (0, -4)].iter().all(|(dx, dy)| (zat((u as i64 + dx) as usize, (v as i64 + dy) as usize) - zz).abs() < smooth_tol() * zz);
        if smooth {
            pairs.push((zz, d, u, v));
        }
    });
    let mut out = StereoFit { a: f64::NAN, b: 0.0, inliers: 0, rel_res: f64::NAN, points: vec![] };
    if std::env::var("PAM_STEREO_DEBUG").is_ok() {
        eprintln!("stereo_fit: nb {} smooth pairs {}", nb.len(), pairs.len());
    }
    if pairs.len() >= 30 {
        let inl = |a: f64, b: f64, p: &(f64, f64, usize, usize)| (a * p.0 + b - p.1).abs() < 0.015 * p.1 + 0.002;
        let mut seed = 0x9E37_79B9u64;
        let mut rnd = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        let (mut best, mut ba, mut bb) = (0usize, 1.0, 0.0);
        for _ in 0..150 {
            let (i, j) = (rnd(pairs.len()), rnd(pairs.len()));
            let (p, q) = (pairs[i], pairs[j]);
            if (p.0 - q.0).abs() < 0.01 {
                // 깊이가 비슷한 두 점: 원점 지나는 비율로
                let a = p.1 / p.0;
                let c = pairs.iter().filter(|x| inl(a, 0.0, x)).count();
                if c > best {
                    (best, ba, bb) = (c, a, 0.0);
                }
                continue;
            }
            let a = (p.1 - q.1) / (p.0 - q.0);
            let b = p.1 - a * p.0;
            let c = pairs.iter().filter(|x| inl(a, b, x)).count();
            if c > best {
                (best, ba, bb) = (c, a, b);
            }
        }
        let ins: Vec<&(f64, f64, usize, usize)> = pairs.iter().filter(|x| inl(ba, bb, x)).collect();
        if std::env::var("PAM_STEREO_DEBUG").is_ok() {
            let mut rr: Vec<f64> = pairs.iter().map(|p| p.1 / p.0).collect();
            rr.sort_by(|a, b| a.total_cmp(b));
            eprintln!("ransac: pairs {} best {} a {:.3} b {:.4} ratio p10 {:.2} p50 {:.2} p90 {:.2}", pairs.len(), ins.len(), ba, bb, rr[rr.len() / 10], rr[rr.len() / 2], rr[rr.len() * 9 / 10]);
        }
        if ins.len() >= 30 && ins.len() * 2 >= pairs.len() {
            // 안쪽 점 최소제곱
            let n = ins.len() as f64;
            let (sx, sy) = (ins.iter().map(|p| p.0).sum::<f64>(), ins.iter().map(|p| p.1).sum::<f64>());
            let (sxx, sxy) = (ins.iter().map(|p| p.0 * p.0).sum::<f64>(), ins.iter().map(|p| p.0 * p.1).sum::<f64>());
            let den = n * sxx - sx * sx;
            let (a, b) = if den.abs() > 1e-9 { let a = (n * sxy - sx * sy) / den; (a, (sy - a * sx) / n) } else { (ba, bb) };
            if (0.4..2.5).contains(&a) {
                let mut res: Vec<f64> = ins.iter().map(|p| ((a * p.0 + b - p.1) / p.1).abs()).collect();
                res.sort_by(|x, y| x.total_cmp(y));
                if res[res.len() / 2] >= 0.02 {
                    out.rel_res = res[res.len() / 2];
                    out.inliers = ins.len();
                    return finish(keys, key, cam, out);
                }
                for x in z.iter_mut() {
                    if *x > 0.0 {
                        *x = (a * *x as f64 + b) as f32;
                    }
                }
                let points = ins
                    .iter()
                    .map(|p| {
                        let d = intr.cam_dir(p.2 as f64 + 0.5, p.3 as f64 + 0.5);
                        let wp = kin::add(cam.p, kin::mv(&cam.r, kin::scale(d, p.1)));
                        let o = (p.3 * w + p.2) * 3;
                        (wp, [rgb[o], rgb[o + 1], rgb[o + 2]])
                    })
                    .collect();
                out = StereoFit { a, b, inliers: ins.len(), rel_res: res[res.len() / 2], points };
            }
        }
    }
    finish(keys, key, cam, out)
}

fn finish(keys: &mut std::collections::VecDeque<crate::mvs::Key>, key: crate::mvs::Key, cam: &kin::Pose, out: StereoFit) -> StereoFit {
    if keys.back().is_none_or(|k| kin::norm(kin::sub(k.cam.p, cam.p)) > 0.015) {
        keys.push_back(key);
        while keys.len() > 24 {
            keys.pop_front();
        }
    }
    out
}

static LAST_FIT_OK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// 이 깊이 결과의 배율을 믿을 수 있는가: FK 기선 스테레오 배율을 구했거나, 바로 앞 `align_metric_track` 의 책상 맞춤이 됨
pub fn depth_ok(d: &DepthDone) -> bool {
    d.fk_scale.is_finite() || LAST_FIT_OK.load(std::sync::atomic::Ordering::Relaxed)
}

/// 장면 시각 → (FK 기선 배율, 스테레오 점 수): 일꾼이 쓰고 align_metric_track 이 기록에 붙임
static FK_LOG: std::sync::Mutex<std::collections::BTreeMap<u64, (f64, usize)>> = std::sync::Mutex::new(std::collections::BTreeMap::new());

fn smooth_tol() -> f64 {
    std::env::var("PAM_STEREO_SMOOTH").ok().and_then(|s| s.parse().ok()).unwrap_or(0.02)
}

/// 마지막 장면의 깊이 믿음(책상 맞춤 또는 배율 일치) — 오프라인 재생용
pub fn last_fit_ok() -> bool {
    LAST_FIT_OK.load(std::sync::atomic::Ordering::Relaxed)
}

/// 저차 보정장 차수(PAM_FIT_LOWFREQ: 0 끔 · 1 평면 · 2 이차(기본))
fn lowfreq_order() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PAM_FIT_LOWFREQ").ok().and_then(|s| s.parse().ok()).unwrap_or(2))
}

/// 장면 깊이의 저차 왜곡 보정: d' = (a + c·x + e·y [+ f·x² + g·y² + k·x·y])·d + b 를 책상 화소의 평면 깊이에 강건 최소제곱으로 맞춰
/// 화면 전체에 적용(x, y = 정규 화소 좌표). 책상 표본이 화면 한쪽에만 몰리면(넓이 부족) 기울기 항을 믿을 수 없어 맞추지 않음.
/// 돌려줌: (맞춘 뒤 책상 상대 잔차 중앙값, 표본 수)
pub fn lowfreq_fit(z: &mut [f32], w: usize, h: usize, cam: &kin::Pose, intr: &kin::Intr, desk: &dyn Fn(usize, usize) -> bool, order: usize) -> Option<(f64, usize)> {
    let np = if order >= 2 { 7 } else { 4 };
    let feat = |x: f64, y: f64, d: f64| -> Vec<f64> {
        let mut f = vec![d, x * d, y * d, 1.0];
        if np == 7 {
            f.extend([x * x * d, y * y * d, x * y * d]);
        }
        f
    };
    let mut pts: Vec<(Vec<f64>, f64)> = vec![];
    let (mut umin, mut umax, mut vmin, mut vmax) = (w, 0, h, 0);
    for v in (4..h).step_by(8) {
        for u in (4..w).step_by(8) {
            if (u / 8 + v / 8) % 2 != 0 || !desk(u, v) {
                continue;
            }
            let d = z[v * w + u] as f64;
            let pz = plane_z(cam, intr, u as f64 + 0.5, v as f64 + 0.5);
            if !(0.08..0.8).contains(&pz) || !(0.05..2.0).contains(&d) {
                continue;
            }
            let dc = intr.cam_dir(u as f64 + 0.5, v as f64 + 0.5);
            pts.push((feat(dc[0], -dc[1], d), pz));
            (umin, umax, vmin, vmax) = (umin.min(u), umax.max(u), vmin.min(v), vmax.max(v));
        }
    }
    if pts.len() < 100 || (umax - umin) < w / 3 || (vmax - vmin) < h / 4 {
        return None;
    }
    // 강건: 두 번 풀고, 두 번째는 첫 잔차 상위 25 % 를 뺌
    let solve = |use_: &dyn Fn(usize) -> bool| -> Option<Vec<f64>> {
        let mut a = vec![vec![0f64; np]; np];
        let mut b = vec![0f64; np];
        for (i, (f, t)) in pts.iter().enumerate() {
            if !use_(i) {
                continue;
            }
            for r in 0..np {
                for c in 0..np {
                    a[r][c] += f[r] * f[c];
                }
                b[r] += f[r] * t;
            }
        }
        for r in 0..np {
            a[r][r] += 1e-9;
        }
        solve_n(a, b)
    };
    let pred = |p: &[f64], f: &[f64]| -> f64 { p.iter().zip(f).map(|(a, b)| a * b).sum() };
    let p0 = solve(&|_| true)?;
    let mut r: Vec<f64> = pts.iter().map(|(f, t)| (pred(&p0, f) - t).abs()).collect();
    let mut rs = r.clone();
    rs.sort_by(|a, b| a.total_cmp(b));
    let cut = rs[(rs.len() as f64 * 0.75) as usize];
    let p = solve(&|i| r[i] <= cut)?;
    // 보정이 터무니없으면(배율 0.3 배 아래 · 3 배 위) 버림 — 받아들일지는 부르는 쪽이 맞춤에 안 쓴 칸의 오차로 정함
    if !(0.3..3.0).contains(&p[0]) {
        return None;
    }
    r = pts.iter().map(|(f, t)| (pred(&p, f) - t).abs() / t).collect();
    r.sort_by(|a, b| a.total_cmp(b));
    for v in 0..h {
        for u in 0..w {
            let d = z[v * w + u] as f64;
            if d <= 0.0 {
                continue;
            }
            let dc = intr.cam_dir(u as f64 + 0.5, v as f64 + 0.5);
            let nd = pred(&p, &feat(dc[0], -dc[1], d));
            z[v * w + u] = if nd > 0.0 { nd as f32 } else { 0.0 };
        }
    }
    Some((r[r.len() / 2], pts.len()))
}

/// n×n 가우스 소거(부분 피벗)
fn solve_n(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for c in 0..n {
        let piv = (c..n).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
        if a[piv][c].abs() < 1e-12 {
            return None;
        }
        a.swap(c, piv);
        b.swap(c, piv);
        for r in c + 1..n {
            let f = a[r][c] / a[c][c];
            for k in c..n {
                a[r][k] -= f * a[c][k];
            }
            b[r] -= f * b[c];
        }
    }
    let mut x = vec![0f64; n];
    for r in (0..n).rev() {
        let s: f64 = (r + 1..n).map(|k| a[r][k] * x[k]).sum();
        x[r] = (b[r] - s) / a[r][r];
    }
    Some(x)
}

/// 책상 화소(홀수 칸 = 맞춤에 안 쓴 칸)의 깊이 상대 오차 중앙값(평면 깊이 기준). 표본 50 미만이면 NaN
fn desk_res(z: &[f32], w: usize, h: usize, cam: &kin::Pose, intr: &kin::Intr, desk: &dyn Fn(usize, usize) -> bool) -> f64 {
    let mut r = vec![];
    for v in (4..h).step_by(8) {
        for u in (4..w).step_by(8) {
            if (u / 8 + v / 8) % 2 != 1 || !desk(u, v) {
                continue;
            }
            let pz = plane_z(cam, intr, u as f64 + 0.5, v as f64 + 0.5);
            let d = z[v * w + u] as f64;
            if (0.08..0.8).contains(&pz) && d > 0.0 {
                r.push((d - pz).abs() / pz);
            }
        }
    }
    if r.len() < 50 {
        return f64::NAN;
    }
    r.sort_by(|a, b| a.total_cmp(b));
    r[r.len() / 2]
}

/// 책상이 보이는데 맞춤이 안 된 장면은 배율 일치로도 믿지 않음(PAM_DESK_VETO, 기본 켜짐, 0 이면 끔)
fn desk_veto() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PAM_DESK_VETO").map(|s| s != "0").unwrap_or(true))
}
