//! 물체 정체(TrackGraph 식): C-RADIOv4-SO400M 등뼈 패치 특징으로 분할 마스크마다 생김새(프로토타입)를 내고, 장면 사이 마스크 번호(트랙)를 잇는다.
//!
//! - 장면마다 등뼈 한 번(gpu::vit, [`features`]: 스트림은 분할 단계 스레드에서 돌려 본 스레드를 막지 않는다). 분할한 장면(키프레임)이 아니면 앞 장면들의 패치 번호를 특징 유사도로 옮겨 온다(전파: 기준 칸 = 마지막
//!   키프레임 · 바로 앞 장면, 패치마다 반경 PROP_R 패치 안 위 5 개, 온도 PROP_TEMP 소프트맥스, 번호마다 무게 합).
//! - 키프레임: 마스크마다 패치 덮인 몫(집게 화소 뺌)으로 특징 평균 → 길이 1 = 프로토타입. 전파된 트랙 마스크와
//!   점수 = IOU_W · IoU + (1 − IOU_W) · 코사인(IoU ≥ IOU_GATE, 점수 ≥ MATCH_MIN)으로 짝짓고(점수 큰 짝부터), 짝 없는 마스크는 새 트랙.
//!   트랙 프로토타입은 키프레임에서만 EMA(α = EMA_A, 집게가 많이 가린 마스크는 빼고).
//! - 짝 없는 트랙은 GRACE 키프레임 동안 남는다(집게 뒤로 가려진 물체가 돌아오면 같은 트랙): 그동안 전파 번호를 이어 간다.
//! - 트랙은 기억 물체 id 에 묶인다([`Ident::bind`]): 다음 키프레임에 같은 트랙이면 그 물체로 바로(maps::Memory::update 의 힌트).
//!
//! PAM_OVERLAY_DIR 이 있으면 키프레임마다 [왼쪽: 장면 안 마스크 번호 색 | 오른쪽: 기억 물체 id 색] 사진(집게 화소는 회색)을 그 폴더에 쓴다.
use crate::seg::Det;
#[cfg(target_arch = "x86_64")]
use gpu::vit::{Prop, TOPK, Vit};
#[cfg(not(target_arch = "x86_64"))]
use nogpu::{Prop, TOPK, Vit};

/// GPU(CUDA) 없는 보드: 특징 모델 없이(늘 끔)
#[cfg(not(target_arch = "x86_64"))]
mod nogpu {
    pub const TOPK: usize = 5;
    pub struct Vit {
        pub dim: usize,
        pub w: usize,
        pub h: usize,
        pub pw: usize,
        pub ph: usize,
    }
    impl Vit {
        pub fn open(_p: &str, _w: usize, _h: usize) -> Result<Vit, String> {
            Err("CUDA 없음".into())
        }
        pub fn run(&mut self, _rgb: &[u8]) -> Result<&[f32], String> {
            Err("CUDA 없음".into())
        }
        pub fn keep(&mut self, _s: usize) -> Result<(), String> {
            Err("CUDA 없음".into())
        }
        pub fn last(&self) -> &[f32] {
            &[]
        }
        pub fn prop(&mut self, _n: usize, _r: usize) -> Result<(&[i32], &[f32]), String> {
            Err("CUDA 없음".into())
        }
    }
    pub struct Prop {
        pub pw: usize,
        pub ph: usize,
        pub dim: usize,
    }
    impl Prop {
        pub fn new(_pw: usize, _ph: usize, _dim: usize) -> Result<Prop, String> {
            Err("CUDA 없음".into())
        }
        pub fn step(&mut self, _f: &[f32], _n: usize, _r: usize, _k: bool) -> Result<(Vec<i32>, Vec<f32>), String> {
            Err("CUDA 없음".into())
        }
    }
}
use rayon::prelude::*;
use std::sync::Arc;

/// 전파 반경(패치) · 온도
const PROP_R: usize = 12;
const PROP_TEMP: f32 = 0.2;
/// 짝짓기: IoU 몫 · IoU 문턱 · 점수 문턱
const IOU_W: f32 = 0.5;
const IOU_GATE: f32 = 0.15;
const MATCH_MIN: f32 = 0.35;
/// 프로토타입 EMA
const EMA_A: f32 = 0.2;
/// 마스크에서 집게 화소 몫이 이 이상이면 생김새를 믿지 않음(갱신 · 새 시점 기록에서 뺌)
pub const JAW_MAX: f32 = 0.3;
/// 짝 없는 트랙을 남겨 두는 키프레임 수
const GRACE: u32 = 4;
/// 패치가 마스크에 속하는 덮인 몫
const COVER: f32 = 0.5;

/// 키프레임 마스크 하나의 정체 정보(dets 와 같은 차례)
#[derive(Clone, Default)]
pub struct Look {
    /// 트랙 번호(1 부터)
    pub track: u32,
    /// 트랙이 묶인 기억 물체(앞 키프레임에서)
    pub hint: Option<u32>,
    /// 생김새 프로토타입(길이 1), 패치가 하나도 안 덮이면 None
    pub proto: Option<Arc<[f32]>>,
    /// 마스크 화소 중 집게 화소 몫
    pub jaw: f32,
    /// 마스크 화소 수
    pub px: u32,
    /// SigLIP2-giant 사진 벡터(길이 1, 같은 RADIO 의 siglip2-g 머리를 마스크로 풀링, `--embed radio`)
    pub sig: Option<Arc<[f32]>>,
}

#[derive(Clone)]
struct Track {
    id: u32,
    proto: Option<Vec<f32>>,
    obj: Option<u32>,
    miss: u32,
}

/// 장면 하나를 마친 정체기 기록(오버레이 · 측정)
#[derive(Default, Clone, Copy)]
pub struct Stat {
    pub ms_vit: f64,
    pub ms_prop: f64,
    /// 이름 · 검색 벡터 풀링(키프레임마다 모든 마스크)
    pub ms_sig: f64,
    pub frames: u64,
    pub keyframes: u64,
}

/// 장면 하나의 특징(분할 단계가 만들어 장면과 함께 넘김): 패치 특징(길이 1), 기준 칸들과의 이웃 위 TOPK(없으면 빈), 키프레임 여부
pub struct Feat {
    pub feat: Vec<f32>,
    /// 마스크마다 모은 생김새(`Det::id` 차례): 남긴 특징을 읽은 장면(분할 대역)만, 있으면 feat 대신 씀
    protos: Option<Vec<Option<Vec<f32>>>>,
    pub top_i: Vec<i32>,
    pub top_s: Vec<f32>,
    pub key: bool,
    pub ms: f64,
    pub ms_prop: f64,
    /// 마스크마다 SigLIP2-giant 사진 벡터(`Det::id` 차례, `--embed radio`: 분할 단계가 같은 RADIO 의 siglip2-g 머리로 풀링) · 그 시간
    pub sigs: Vec<Option<Arc<[f32]>>>,
    pub ms_sig: f64,
    w: usize,
    h: usize,
    /// 패치 격자(사진을 늘려 돌린 등뼈면 그 격자: 1152² → 72 × 72, 사진 화소 x → 패치 x · pw / w)
    pw: usize,
    ph: usize,
}

/// 파일로 남기기(분할 대역 `--seg-cache`): 특징은 반정밀도(키프레임당 약 11 MB). 읽은 특징으로 도는 재생끼리는 비트까지 같다
impl Feat {
    /// dets = 그 장면 마스크. own 이 없는 입력(all = false)은 패치 특징 대신 마스크마다 모은 생김새만 남긴다(약 0.4 MB):
    /// 집게 화소를 빼고 모으는 팔 입력은 패치 특징 전부
    pub fn pack(&self, dets: &[Det], all: bool, b: &mut Vec<u8>) {
        let feat = if all { &self.feat[..] } else { &[] };
        for v in [self.w, self.h, self.pw, self.ph, self.key as usize, feat.len(), self.top_i.len(), self.sigs.len(), if all { 0 } else { dets.len() + 1 }] {
            b.extend_from_slice(&(v as u32).to_le_bytes());
        }
        let half = |b: &mut Vec<u8>, v: &[f32]| v.iter().for_each(|v| b.extend_from_slice(&f32_to_f16(*v).to_le_bytes()));
        half(b, feat);
        for d in dets.iter().filter(|_| !all) {
            let p = self.pool(&patch_cover(d, self.w, self.h, self.pw, self.ph)).unwrap_or_default();
            [d.id, p.len() as u32].iter().for_each(|v| b.extend_from_slice(&v.to_le_bytes()));
            half(b, &p);
        }
        self.top_i.iter().for_each(|v| b.extend_from_slice(&v.to_le_bytes()));
        self.top_s.iter().for_each(|v| b.extend_from_slice(&v.to_le_bytes()));
        for s in &self.sigs {
            let s = s.as_deref().unwrap_or(&[]);
            b.extend_from_slice(&(s.len() as u32).to_le_bytes());
            s.iter().for_each(|v| b.extend_from_slice(&v.to_le_bytes()));
        }
    }

    /// 마스크가 덮은 패치(번호, 몫)로 모은 길이 1 생김새
    fn pool(&self, cover: &[(usize, f32)]) -> Option<Vec<f32>> {
        let dim = self.feat.len() / (self.pw * self.ph).max(1);
        let (mut pr, mut wsum) = (vec![0f32; dim], 0.0);
        for &(p, f) in cover {
            for (a, b) in pr.iter_mut().zip(&self.feat[p * dim..(p + 1) * dim]) {
                *a += f * b;
            }
            wsum += f;
        }
        (wsum > 0.0).then(|| unit(pr))
    }

    /// [`Feat::pack`] 의 반대. 이 특징을 쓰는 실행은 분할기가 특징을 내는 실행과 같다([`shared`])
    pub fn unpack(b: &[u8]) -> Option<Feat> {
        fn take<'a>(b: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
            let (x, r) = b.split_at_checked(n)?;
            *b = r;
            Some(x)
        }
        let f32s = |x: &[u8]| x.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>();
        let b = &mut &b[..];
        let mut n = [0usize; 9];
        for v in n.iter_mut() {
            *v = u32::from_le_bytes(take(b, 4)?.try_into().ok()?) as usize;
        }
        let half = |x: &[u8]| x.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect::<Vec<_>>();
        let feat = half(take(b, 2 * n[5])?);
        let mut protos = vec![];
        for _ in 1..n[8] {
            let h = take(b, 8)?;
            let (id, m) = (u32::from_le_bytes(h[..4].try_into().ok()?) as usize, u32::from_le_bytes(h[4..].try_into().ok()?) as usize);
            let v = half(take(b, 2 * m)?);
            protos.resize(protos.len().max(id + 1), None);
            protos[id] = (m > 0).then_some(v);
        }
        let top_i = take(b, 4 * n[6])?.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
        let top_s = f32s(take(b, 4 * n[6])?);
        let mut sigs = vec![];
        for _ in 0..n[7] {
            let m = u32::from_le_bytes(take(b, 4)?.try_into().ok()?) as usize;
            let v = f32s(take(b, 4 * m)?);
            sigs.push((m > 0).then(|| v.into()));
        }
        SHARED.store(true, std::sync::atomic::Ordering::Relaxed);
        Some(Feat { feat, protos: (n[8] > 0).then_some(protos), top_i, top_s, key: n[4] != 0, ms: 0.0, ms_prop: 0.0, sigs, ms_sig: 0.0, w: n[0], h: n[1], pw: n[2], ph: n[3] })
    }
}

/// f32 → IEEE 반정밀도(가장 가까운 값, 같으면 짝수)
fn f32_to_f16(v: f32) -> u16 {
    let b = v.to_bits();
    let (s, a) = (((b >> 16) & 0x8000) as u16, f32::from_bits(b & 0x7fff_ffff));
    if a >= 65520.0 {
        return s | 0x7c00;
    }
    // 정규 수의 끝자리(2^(지수 − 10)), 작은 수는 2^−24
    let e = (((a.to_bits() >> 23) as i32) - 127).max(-14);
    let q = (a * 2f32.powi(10 - e)).round_ties_even() as u32;
    s | (((e + 14) as u32) * 1024 + q) as u16
}

fn f16_to_f32(h: u16) -> f32 {
    let (s, e, m) = (if h >> 15 != 0 { -1.0 } else { 1.0 }, ((h >> 10) & 31) as i32, (h & 1023) as f32);
    s * match e {
        0 => m * 2f32.powi(-24),
        31 => f32::INFINITY,
        _ => (1024.0 + m) * 2f32.powi(e - 25),
    }
}

#[cfg(test)]
impl Feat {
    pub fn top_i(&self) -> &[i32] {
        &self.top_i
    }
    /// 시험용: 패치 1 개짜리 빈 특징
    pub fn test(w: usize, h: usize) -> Feat {
        Feat { feat: vec![1.0], protos: None, top_i: vec![], top_s: vec![], key: true, ms: 0.0, ms_prop: 0.0, sigs: vec![], ms_sig: 0.0, w, h, pw: 1, ph: 1 }
    }
}

/// 분할기가 돌린 RADIO(사진을 1152² 로 늘려 돌린 것, 번호 잇기 특징 = dino_v3_7b 머리)가 특징을 내고 있음: 그 장면은 이 특징을 쓰고,
/// 정체 쪽 등뼈(사진 크기)는 싣지도 돌리지도 않는다(RADIO 한 번이 마스크 · 정체 · 이름을 함께)
static SHARED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn shared() -> bool {
    SHARED.load(std::sync::atomic::Ordering::Relaxed)
}

/// 분할기가 막 돌린 RADIO(vit, 사진 w × h 를 늘려 돌림)의 번호 잇기 특징 → [`Feat`](분할한 장면 = 키프레임). nref = 그 RADIO 의 기준 칸 수(분할기가 들고 있음)
/// dets = 그 장면 마스크(`--embed radio` 면 마스크마다 SigLIP2-giant 사진 벡터를 여기서, 분할 단계 스레드가 냄)
pub fn from_vit(vit: &mut Vit, w: usize, h: usize, sh: &mut Share, dets: &[Det]) -> Option<Feat> {
    SHARED.store(true, std::sync::atomic::Ordering::Relaxed);
    let c = std::time::Instant::now();
    // 2 × 2 로 모아 길이 1(72 × 72 → 36 × 36): 번호 잇기 · 프로토타입 모두 이 격자. 같은 반경 계산이 1/16
    let (pw, ph, dim) = (vit.pw / POOL, vit.ph / POOL, vit.dim);
    let src = vit.last();
    let mut feat = vec![0f32; pw * ph * dim];
    {
        feat.par_chunks_mut(dim).enumerate().for_each(|(p, out)| {
            let (px, py) = (p % pw, p / pw);
            for dy in 0..POOL {
                for dx in 0..POOL {
                    let q = (py * POOL + dy) * vit.pw + px * POOL + dx;
                    for (o, v) in out.iter_mut().zip(&src[q * dim..(q + 1) * dim]) {
                        *o += v;
                    }
                }
            }
            let n = out.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            out.iter_mut().for_each(|x| *x /= n);
        });
    }
    let prop = match &mut sh.prop {
        Some(p) if p.pw == pw && p.ph == ph && p.dim == dim => p,
        slot => {
            *slot = Prop::new(pw, ph, dim).ok();
            sh.nref = 0;
            slot.as_mut()?
        }
    };
    let (top_i, top_s) = prop.step(&feat, sh.nref, PROP_R_POOL, true).unwrap_or_default();
    sh.nref = 2;
    let ms_prop = c.elapsed().as_secs_f64() * 1e3;
    // 이름 · 검색 벡터: siglip2-g 패치 머리(72 × 72, 모으지 않음)를 마스크마다 풀링
    let c = std::time::Instant::now();
    #[cfg(not(target_arch = "x86_64"))]
    let sigs: Vec<Option<Arc<[f32]>>> = vec![];
    #[cfg(target_arch = "x86_64")]
    let sigs = sig_vectors(vit, w, h, dets);
    let ms_sig = c.elapsed().as_secs_f64() * 1e3;
    Some(Feat { feat, protos: None, top_i, top_s, key: true, ms: 0.0, ms_prop, sigs, ms_sig, w, h, pw, ph })
}

/// RADIO 의 siglip2-g 패치 머리 → 마스크마다 SigLIP2-giant 사진 벡터(`Det::id` 차례, 풀링 머리가 없으면 빈)
#[cfg(target_arch = "x86_64")]
fn sig_vectors(vit: &Vit, w: usize, h: usize, dets: &[Det]) -> Vec<Option<Arc<[f32]>>> {
    let Some(m) = crate::embed::region::get() else { return vec![] };
    let Some(f) = vit.heads().into_iter().find(|h| h.name == "siglip2-g" && h.fdim == crate::embed::region::D).and_then(|h| h.feat) else { return vec![] };
    let n = dets.iter().map(|d| d.id as usize + 1).max().unwrap_or(0);
    let (pw, ph) = (vit.pw, vit.ph);
    let covers: Vec<Vec<(usize, f32)>> = dets.par_iter().map(|d| patch_cover(d, w, h, pw, ph)).collect();
    // GPU 판이 있으면 RADIO 출력을 장치에서 바로, 없으면 CPU(같은 값)
    let dev = vit.head_dev("siglip2-g").and_then(|(x, _)| crate::embed::region::pool_dev(x, pw * ph, &covers));
    let dbg = std::env::var_os("PAM_SIGDBG").is_some();
    let pooled = match dev {
        Some(g) if !dbg => g,
        dev => {
            let logits = m.logits(f);
            let cpu = m.pool_many(f, &logits, &covers);
            // 확인(PAM_SIGDBG): 모든 패치 풀링 · RADIO 의 siglip2-g 요약(공식 영샷 벡터) 코사인, GPU 판 · CPU 판 가장 낮은 코사인
            if dbg {
                if let (Some(s), Some(p)) = (
                    vit.heads().into_iter().find(|h| h.name == "siglip2-g").and_then(|h| h.summary),
                    m.pool(f, &logits, &(0..pw * ph).map(|i| (i, 1.0)).collect::<Vec<_>>()),
                ) {
                    common::info!("sigdbg: 전체 풀링 · 요약 코사인 {:.4}", dot(&p, &unit(s.to_vec())));
                }
                if let Some(g) = &dev {
                    let lo = g.iter().zip(&cpu).filter_map(|(a, b)| Some(dot(a.as_ref()?, b.as_ref()?))).fold(1f32, f32::min);
                    common::info!("sigdbg: GPU · CPU 풀링 가장 낮은 코사인 {lo:.6} (마스크 {})", covers.len());
                }
            }
            dev.unwrap_or(cpu)
        }
    };
    let mut out = vec![None; n];
    for (d, v) in dets.iter().zip(pooled) {
        out[d.id as usize] = v.map(Into::into);
    }
    out
}

/// 분할기가 들고 있는 번호 잇기 상태(모은 격자의 기준 칸)
#[derive(Default)]
pub struct Share {
    prop: Option<Prop>,
    nref: usize,
}

/// 분할기 특징을 모으는 칸(한 변) · 모은 격자의 번호 잇기 반경(패치, 사진 폭의 약 1/6 = 640 격자 반경 PROP_R 과 같은 넓이)
const POOL: usize = 2;
const PROP_R_POOL: usize = 6;

/// 등뼈 모델과 기준 칸 상태(프로세스에 하나): 특징을 내는 쪽(분할 단계 · 본 스레드)이 같은 규칙으로 기준 칸을 채운다
struct Stage {
    vit: Vit,
    nref: usize,
}
static STAGE: std::sync::Mutex<Option<Stage>> = std::sync::Mutex::new(None);

/// 등뼈를 싣는다(이미 같은 크기로 실렸으면 그대로) · 기준 칸을 비운다(새 실행). 반환: 실렸나
pub fn open(path: &str, w: usize, h: usize) -> bool {
    let mut g = STAGE.lock().unwrap();
    if !g.as_ref().is_some_and(|s| s.vit.w == w && s.vit.h == h) {
        *g = match Vit::open(path, w, h) {
            Ok(v) => {
                common::info!("물체 생김새 모델 {path}: 패치 {} × {} · {} 차원", v.pw, v.ph, v.dim);
                Some(Stage { vit: v, nref: 0 })
            }
            Err(e) => {
                common::info!("물체 생김새 모델 끔: {e}");
                None
            }
        };
    }
    if let Some(s) = g.as_mut() {
        s.nref = 0;
    }
    g.is_some()
}

/// 등뼈가 실렸고 이 크기 사진을 받나
pub fn ready(w: usize, h: usize) -> bool {
    STAGE.lock().unwrap().as_ref().is_some_and(|s| s.vit.w == w && s.vit.h == h)
}

/// 사진 한 장 → [`Feat`]. key = 분할한 장면(키프레임). 기준 칸 규칙: 이웃 위 TOPK 를 잰 뒤 키프레임이면 두 칸 모두, 아니면 앞 장면 칸(1)에 이 장면
pub fn features(rgb: &[u8], w: usize, h: usize, key: bool) -> Option<Feat> {
    let mut g = STAGE.lock().unwrap();
    let s = g.as_mut().filter(|s| s.vit.w == w && s.vit.h == h)?;
    let c = std::time::Instant::now();
    let feat = match s.vit.run(rgb) {
        Ok(f) => f.to_vec(),
        Err(e) => {
            common::info!("{e}");
            return None;
        }
    };
    let ms = c.elapsed().as_secs_f64() * 1e3;
    let c = std::time::Instant::now();
    let (mut top_i, mut top_s) = (vec![], vec![]);
    if s.nref > 0
        && let Ok((ti, ts)) = s.vit.prop(s.nref, PROP_R)
    {
        (top_i, top_s) = (ti.to_vec(), ts.to_vec());
    }
    let ok = if key { s.vit.keep(0).is_ok() && s.vit.keep(1).is_ok() } else { s.nref > 0 && s.vit.keep(1).is_ok() };
    if ok {
        s.nref = 2;
    }
    let (pw, ph) = (s.vit.pw, s.vit.ph);
    Some(Feat { feat, protos: None, top_i, top_s, key, ms, ms_prop: c.elapsed().as_secs_f64() * 1e3, sigs: vec![], ms_sig: 0.0, w, h, pw, ph })
}

#[derive(Clone)]
pub struct Ident {
    on: bool,
    /// 사진 크기 등뼈(정체 쪽): 분할기 특징이 없는 장면이 처음 올 때 싣는다
    path: Option<String>,
    opened: bool,
    tracks: Vec<Track>,
    next: u32,
    /// 기준 칸마다 패치 번호(0 = 배경)와 믿음
    lab: [Vec<(u32, f32)>; 2],
    /// 지금 장면의 패치 번호
    cur: Vec<(u32, f32)>,
    pub stat: Stat,
    overlay: Option<std::path::PathBuf>,
    n_kf: u64,
    /// 오버레이 오른쪽에 그릴 마지막 키프레임: (사진, 마스크 목록, 트랙 목록)
    last_kf: Option<(Vec<u8>, usize, usize, Vec<Det>, Vec<u32>, Vec<u8>)>,
}

/// 모델 기본 자리: C-RADIOv4-SO400M 등뼈 + DINOv3-7B 적응 머리(공식 선생 공간)의 패치 출력을 생김새 · 번호 잇기 특징으로
pub fn model() -> String {
    let d = common::models::find("radio/C-RADIOv4-SO400M");
    format!("{}+{}@dino_v3_7b#dino_v3_7b", d.join("model.safetensors").display(), d.join("adaptors.safetensors").display())
}

impl Ident {
    /// path = None 이면 끔(프로토타입 · 트랙 없음). 등뼈 모델은 프로세스에 하나(리셋 · 다시 실행이 다시 쓰고 기준 칸은 비움)
    pub fn new(path: Option<&str>, _w: usize, _h: usize) -> Ident {
        if let Some(s) = STAGE.lock().unwrap().as_mut() {
            s.nref = 0;
        }
        Ident {
            on: path.is_some(),
            path: path.map(Into::into),
            opened: false,
            tracks: vec![],
            next: 1,
            lab: [vec![], vec![]],
            cur: vec![],
            stat: Stat::default(),
            overlay: std::env::var_os("PAM_OVERLAY_DIR").map(|d| {
                let d = std::path::PathBuf::from(d);
                std::fs::create_dir_all(&d).ok();
                d
            }),
            n_kf: 0,
            last_kf: None,
        }
    }

    /// 장면 하나. f = 이 장면 특징(분할 단계가 만든 것, None 이면 여기서 [`features`]). dets 가 있으면 키프레임 마스크: 마스크마다 [`Look`](같은 차례).
    /// own = 집게 자기 화소 비트(비면 없음)
    pub fn frame(&mut self, f: Option<Feat>, rgb: &[u8], w: usize, h: usize, own: &[u8], dets: Option<&[Det]>) -> Vec<Look> {
        let none = |dets: Option<&[Det]>| dets.map_or(vec![], |ds| ds.iter().map(|_| Look::default()).collect());
        if !self.on {
            return none(dets);
        }
        // 분할기 특징이 없는 장면: 분할기가 특징을 내는 실행이면 건너뜀(다른 격자 · 공간을 섞지 않게), 아니면 사진 크기 등뼈를 처음 쓸 때 실어 돌림
        let f = match f.filter(|f| f.w == w && f.h == h) {
            Some(f) => Some(f),
            None if shared() => None,
            None => {
                if !self.opened {
                    self.opened = true;
                    self.on = self.path.as_deref().is_some_and(|p| open(p, w, h));
                }
                if self.on { features(rgb, w, h, dets.is_some()) } else { None }
            }
        };
        let Some(f) = f else {
            return none(dets);
        };
        let (pw, ph) = (f.pw, f.ph);
        let np = pw * ph;
        self.stat.ms_vit += f.ms;
        self.stat.ms_prop += f.ms_prop;
        self.stat.frames += 1;
        // 전파: 기준 칸 패치 번호를 지금 장면으로
        self.cur = vec![(0, 0.0); np];
        if !f.top_i.is_empty() && self.lab[0].len() == np && self.lab[1].len() == np {
            let (ti, ts) = (&f.top_i, &f.top_s);
            for p in 0..np {
                let mut votes: Vec<(u32, f32)> = vec![];
                let top = &ti[p * TOPK..(p + 1) * TOPK];
                let sim = &ts[p * TOPK..(p + 1) * TOPK];
                let m = sim[0];
                let mut tot = 0.0;
                for k in 0..TOPK {
                    if top[k] < 0 {
                        continue;
                    }
                    let wgt = ((sim[k] - m) / PROP_TEMP).exp();
                    tot += wgt;
                    let r = top[k] as usize;
                    let (l, cf) = self.lab[r / np][r % np];
                    let v = wgt * if l == 0 { 1.0 } else { cf };
                    match votes.iter_mut().find(|v| v.0 == l) {
                        Some(x) => x.1 += v,
                        None => votes.push((l, v)),
                    }
                }
                if let Some(b) = votes.iter().max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0))) {
                    self.cur[p] = (b.0, if tot > 0.0 { b.1 / tot } else { 0.0 });
                }
            }
        }
        let Some(dets) = dets else {
            // 마스크 없는 장면: 기준 칸 규칙([`features`])대로 번호를 남김(키프레임이었으면 두 칸, 아니면 앞 장면 칸)
            if f.key {
                self.lab = [self.cur.clone(), self.cur.clone()];
            } else if self.lab[0].len() == np {
                self.lab[1] = self.cur.clone();
            }
            return vec![];
        };
        self.stat.keyframes += 1;
        // 마스크마다 패치 덮인 몫 · 집게 몫 · 프로토타입(마스크끼리 나란히)
        let (mut looks, cover): (Vec<Look>, Vec<Vec<(usize, f32)>>) = common::rt::each(dets.len(), 1, |i| {
                let det = &dets[i];
                let (cv, n, jaw) = mask_cover(det, w, h, pw, ph, |o| !own.is_empty() && slam::stream::self_px(own, o));
                let proto = match &f.protos {
                    Some(p) => p.get(det.id as usize).cloned().flatten(),
                    None => f.pool(&cv),
                };
                (Look { track: 0, hint: None, proto: proto.map(Into::into), jaw: if n > 0 { jaw as f32 / n as f32 } else { 0.0 }, px: n, sig: None }, cv)
            })
            .into_iter()
            .unzip();
        // 이름 · 검색 벡터: 분할 단계가 마스크마다 낸 것(Det::id 로)
        for (l, det) in looks.iter_mut().zip(dets) {
            l.sig = f.sigs.get(det.id as usize).cloned().flatten();
        }
        self.stat.ms_sig += f.ms_sig;
        // 짝짓기: 전파된 트랙 마스크(패치)와 IoU + 코사인
        // 트랙마다 옮겨 온 패치 수는 한 번만 세고, 마스크는 제 패치에 있는 트랙만 봄
        let at: std::collections::HashMap<u32, usize> = self.tracks.iter().enumerate().map(|(i, t)| (t.id, i)).collect();
        let mut n_cur = vec![0usize; self.tracks.len()];
        for i in self.cur.iter().filter_map(|x| at.get(&x.0)) {
            n_cur[*i] += 1;
        }
        let mut pairs: Vec<(f32, usize, usize)> = common::rt::each(cover.len(), 1, |i| {
                let cv = &cover[i];
                let mut hit: Vec<(usize, usize)> = vec![]; // (트랙 자리, 겹친 패치 수)
                let mut n = 0;
                for &(p, _) in cv.iter().filter(|x| x.1 >= COVER) {
                    n += 1;
                    if let Some(&ti) = at.get(&self.cur[p].0) {
                        match hit.iter_mut().find(|h| h.0 == ti) {
                            Some(h) => h.1 += 1,
                            None => hit.push((ti, 1)),
                        }
                    }
                }
                let look = &looks[i];
                hit.into_iter()
                    .filter_map(|(ti, inter)| {
                        let iou = inter as f32 / (n + n_cur[ti] - inter) as f32;
                        if iou < IOU_GATE {
                            return None;
                        }
                        let cos = match (&look.proto, &self.tracks[ti].proto) {
                            (Some(a), Some(b)) => dot(a, b),
                            _ => 0.0,
                        };
                        let s = IOU_W * iou + (1.0 - IOU_W) * cos;
                        (s >= MATCH_MIN).then_some((s, i, ti))
                    })
                    .collect::<Vec<_>>()
            })
            .into_iter()
            .flatten()
            .collect();
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then((a.1, a.2).cmp(&(b.1, b.2))));
        let (mut used_d, mut used_t) = (vec![false; dets.len()], vec![false; self.tracks.len()]);
        for (_, i, ti) in pairs {
            if used_d[i] || used_t[ti] {
                continue;
            }
            (used_d[i], used_t[ti]) = (true, true);
            let t = &mut self.tracks[ti];
            looks[i].track = t.id;
            looks[i].hint = t.obj;
            t.miss = 0;
            if looks[i].jaw < JAW_MAX
                && let Some(p) = &looks[i].proto
            {
                t.proto = Some(match t.proto.take() {
                    Some(o) => unit(o.iter().zip(p.iter()).map(|(a, b)| (1.0 - EMA_A) * a + EMA_A * b).collect()),
                    None => p.to_vec(),
                });
            }
        }
        for (i, l) in looks.iter_mut().enumerate().filter(|(i, _)| !used_d[*i]) {
            let _ = i;
            l.track = self.next;
            self.tracks.push(Track { id: self.next, proto: l.proto.as_ref().map(|p| p.to_vec()), obj: None, miss: 0 });
            self.next += 1;
            used_t.push(true);
        }
        // 짝 없는 트랙: 남은 동안 전파 번호를 이어 감
        for (ti, t) in self.tracks.iter_mut().enumerate() {
            if !used_t[ti] {
                t.miss += 1;
            }
        }
        let alive: std::collections::HashSet<u32> = self.tracks.iter().filter(|t| t.miss <= GRACE).map(|t| t.id).collect();
        self.tracks.retain(|t| alive.contains(&t.id));
        // 키프레임 패치 번호: 마스크가 덮은 패치는 그 트랙(믿음 1), 나머지는 남은 트랙의 전파 번호(믿음 그대로) 또는 배경
        let mut kl: Vec<(u32, f32)> = self.cur.iter().map(|&(l, cf)| if l != 0 && alive.contains(&l) { (l, cf) } else { (0, 1.0) }).collect();
        let mut best = vec![0f32; np];
        for (i, cv) in cover.iter().enumerate() {
            for &(p, f) in cv {
                if f >= COVER && f > best[p] {
                    best[p] = f;
                    kl[p] = (looks[i].track, 1.0);
                }
            }
        }
        self.lab = [kl.clone(), kl];
        self.n_kf += 1;
        if self.overlay.is_some() {
            self.last_kf = Some((rgb.to_vec(), w, h, dets.iter().map(|d| Det { cls: d.cls, score: d.score, box_: d.box_, mask: d.mask.clone(), id: d.id }).collect(), looks.iter().map(|l| l.track).collect(), own.to_vec()));
        }
        looks
    }

    /// 트랙 → 기억 물체 id(관측이 들어간 물체). objs[i] = dets[i] 가 들어간 물체(없으면 None), t = 장면 시각(오버레이 기록)
    pub fn bind(&mut self, looks: &[Look], objs: &[Option<u32>], t: f64) {
        for (l, o) in looks.iter().zip(objs) {
            if let (Some(o), Some(t)) = (o, self.tracks.iter_mut().find(|t| t.id == l.track)) {
                t.obj = Some(*o);
            }
        }
        if let (Some(dir), Some((rgb, w, h, dets, tracks, own))) = (&self.overlay, self.last_kf.take()) {
            write_overlay(&dir.join(format!("kf_{:05}.jpg", self.n_kf)), &rgb, w, h, &dets, objs, &own);
            // 키프레임마다 한 줄: 검출 상자 · 트랙 · 물체(번호 바뀜 재기)
            let row: Vec<serde_json::Value> = dets
                .iter()
                .zip(&tracks)
                .zip(objs)
                .enumerate()
                .map(|(i, ((d, t), o))| serde_json::json!({"i": i, "box": d.box_, "track": t, "obj": o}))
                .collect();
            use std::io::Write;
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("ids.jsonl")) {
                let _ = writeln!(f, "{}", serde_json::json!({"kf": self.n_kf, "t": t, "dets": row}));
            }
        }
    }
}

impl Drop for Ident {
    fn drop(&mut self) {
        let st = self.stat;
        if st.frames > 0 {
            common::info!("물체 정체: 장면 {} (키프레임 {}) · 등뼈 평균 {:.1} ms · 번호 잇기 평균 {:.2} ms · 이름 벡터 풀링 키프레임당 {:.1} ms · 트랙 {}", st.frames, st.keyframes, st.ms_vit / st.frames as f64, st.ms_prop / st.frames as f64, st.ms_sig / st.keyframes.max(1) as f64, self.next - 1);
        }
    }
}

/// 마스크가 패치 격자 pw × ph 의 칸마다 덮은 몫(패치 번호 차례). 집게가 많이 덮은 마스크는 기억 쪽이 뺀다(JAW_MAX)
#[cfg(target_arch = "x86_64")]
pub fn patch_cover(det: &Det, w: usize, h: usize, pw: usize, ph: usize) -> Vec<(usize, f32)> {
    mask_cover(det, w, h, pw, ph, |_| false).0
}

/// [`patch_cover`] 에서 skip 인 화소(집게)를 뺀 것 · 마스크 화소 수 · 뺀 화소 수
fn mask_cover(det: &Det, w: usize, h: usize, pw: usize, ph: usize, skip: impl Fn(usize) -> bool) -> (Vec<(usize, f32)>, u32, u32) {
    let [x1, y1, x2, _] = det.box_.map(|v| v.max(0) as usize);
    let bw = x2.saturating_sub(x1).max(1);
    // 상자가 걸친 패치 칸만 센다(행 우선 조각 격자)
    let (px0, py0) = (x1 * pw / w, y1 * ph / h);
    let gw = pw - px0.min(pw);
    let mut cnt = vec![0u32; gw * (ph - py0.min(ph))];
    let (mut n, mut out) = (0, 0);
    for (y, row) in det.mask.chunks(bw).enumerate() {
        let y = y1 + y;
        let py = y * ph / h;
        for (x, _) in row.iter().enumerate().filter(|(_, b)| **b) {
            let x = x1 + x;
            n += 1;
            if skip(y * w + x) {
                out += 1;
                continue;
            }
            let px = x * pw / w;
            if px < pw && py < ph {
                cnt[(py - py0) * gw + px - px0] += 1;
            }
        }
    }
    let area = (w as f32 / pw as f32) * (h as f32 / ph as f32);
    let cv = cnt.iter().enumerate().filter(|(_, k)| **k > 0).map(|(i, &k)| ((py0 + i / gw) * pw + px0 + i % gw, (k as f32 / area).min(1.0))).collect();
    (cv, n, out)
}

pub fn unit(mut v: Vec<f32>) -> Vec<f32> {
    let n = dot(&v, &v).sqrt().max(1e-12);
    v.iter_mut().for_each(|x| *x /= n);
    v
}

pub fn dot3(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// 안쪽 곱: 32 줄로 나눠 더한 뒤 줄끼리 짝지어 더함. 차례가 정해져 있어 결과가 늘 같고(mapcore 의 장치 셈과도 비트까지),
/// 한 줄로 차례대로 더할 때와 달리 여러 칸을 한 번에 셈
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    const L: usize = 32;
    let mut s = [0f32; L];
    let (mut p, mut q) = (a.chunks_exact(L), b.chunks_exact(L));
    for (x, y) in p.by_ref().zip(q.by_ref()) {
        for i in 0..L {
            s[i] += x[i] * y[i];
        }
    }
    for (i, (x, y)) in p.remainder().iter().zip(q.remainder()).enumerate() {
        s[i] += x * y;
    }
    let mut k = L / 2;
    while k > 0 {
        for i in 0..k {
            s[i] += s[i + k];
        }
        k /= 2;
    }
    s[0]
}

/// 번호 → 색(황금비 색상환: 이웃 번호도 색이 크게 다름)
pub fn id_color(id: u32) -> [u8; 3] {
    let hue = (id as f32 * 0.618_034).fract() * 6.0;
    let (i, f) = (hue.floor() as i32, hue.fract());
    let (v, s) = (235.0, 0.85);
    let (p, q, t) = (v * (1.0 - s), v * (1.0 - s * f), v * (1.0 - s * (1.0 - f)));
    let c = match i {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    };
    [c.0 as u8, c.1 as u8, c.2 as u8]
}

/// [왼쪽: 마스크 차례 색 | 오른쪽: 기억 물체 id 색], 집게 화소는 회색
fn write_overlay(path: &std::path::Path, rgb: &[u8], w: usize, h: usize, dets: &[Det], objs: &[Option<u32>], own: &[u8]) {
    let mut img = vec![0u8; w * 2 * h * 3];
    for y in 0..h {
        for half in 0..2 {
            let o = (y * w * 2 + half * w) * 3;
            img[o..o + w * 3].copy_from_slice(&rgb[y * w * 3..(y + 1) * w * 3]);
        }
    }
    let mut paint = |half: usize, x: usize, y: usize, c: [u8; 3], a: f32| {
        let o = (y * w * 2 + half * w + x) * 3;
        for k in 0..3 {
            img[o + k] = (img[o + k] as f32 * (1.0 - a) + c[k] as f32 * a) as u8;
        }
    };
    for (i, d) in dets.iter().enumerate() {
        let [x1, y1, x2, _] = d.box_.map(|v| v.max(0) as usize);
        let bw = x2.saturating_sub(x1).max(1);
        for (j, _) in d.mask.iter().enumerate().filter(|(_, b)| **b) {
            let (x, y) = (x1 + j % bw, y1 + j / bw);
            if x >= w || y >= h {
                continue;
            }
            paint(0, x, y, id_color(i as u32 + 1), 0.55);
            if let Some(o) = objs.get(i).copied().flatten() {
                paint(1, x, y, id_color(o + 1), 0.55);
            }
        }
    }
    if !own.is_empty() {
        for y in 0..h {
            for x in 0..w {
                if slam::stream::self_px(own, y * w + x) {
                    paint(0, x, y, [128, 128, 128], 0.6);
                    paint(1, x, y, [128, 128, 128], 0.6);
                }
            }
        }
    }
    let _ = image::save_buffer(path, &img, (w * 2) as u32, h as u32, image::ColorType::Rgb8);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stored_features_come_back() {
        // 반정밀도 값은 모두 제 값으로, 묶음은 그대로
        for h in (0..0x7c00u16).chain(0x8001..0xfc00) {
            assert_eq!(f32_to_f16(f16_to_f32(h)), h);
        }
        assert_eq!((f32_to_f16(1.0 / 3.0), f32_to_f16(1e-9)), (0x3555, 0));
        let f = Feat { feat: vec![0.5, -0.25], top_i: vec![-1, 7], top_s: vec![0.1, 0.9], sigs: vec![None, Some(vec![0.3f32, 0.4].into())], ..Feat::test(4, 3) };
        let mut b = vec![];
        f.pack(&[], true, &mut b);
        let g = Feat::unpack(&b).unwrap();
        assert_eq!((&g.feat, &g.top_i, &g.top_s, &g.sigs, g.w, g.h, g.pw, g.key), (&f.feat, &f.top_i, &f.top_s, &f.sigs, f.w, f.h, f.pw, f.key));
        assert!(Feat::unpack(&b[..b.len() - 1]).is_none());
        // 마스크마다 모은 것만 남겨도 같은 생김새(반정밀도 안)
        let f = Feat { feat: vec![1.0, 0.0, 0.0, 1.0], pw: 2, ph: 1, sigs: vec![], ..Feat::test(32, 16) };
        let d = Det { cls: 0, score: 1.0, box_: [0, 0, 24, 16], mask: vec![true; 24 * 16], id: 3 };
        let mut b = vec![];
        f.pack(&[d], false, &mut b);
        let p = Feat::unpack(&b).unwrap().protos.unwrap();
        let v = p[3].as_ref().unwrap();
        assert!(p.len() == 4 && p[0].is_none() && (v[0] - 0.894427).abs() < 1e-3 && (v[1] - 0.447214).abs() < 1e-3, "{v:?}");
        SHARED.store(false, std::sync::atomic::Ordering::Relaxed);
    }
}
