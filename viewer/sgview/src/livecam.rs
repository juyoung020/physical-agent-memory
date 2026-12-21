//! 실시간 층(`/lstream`): 받은 장면마다 작은 컬러(JPEG) · 깊이 · 카메라 위치 · 보정값을 한 덩어리로 짜 가장 새 것 하나만 둔다.
//! 서버는 보낼 바이트가 다 빠진 페이지에만 가장 새 덩어리를 보낸다(밀린 장면은 버림, 줄 세우지 않음).
//!
//! 덩어리(리틀 엔디언): u32 길이(뒤 바이트 수, 0 = 살아 있음 신호), 그 뒤
//! f64 t(찍은 시각) · f64 wall(받은 때, 유닉스 ms) · f32 enc_ms(짜는 데 든 ms) · u32 seq · u16 w · u16 h · f32 per_m(깊이 값/m) ·
//! f32 fx fy cx cy(이 크기 기준) · f32 R[9](OpenCV 카메라 → 세계, 행 우선) · f32 p[3] · u32 JPEG 길이 · u32 깊이 길이 · JPEG · 깊이 · 움직인 물체들([`set_objs`], 끝까지).
//! 깊이: w×h u16 을 행마다 왼쪽 값과의 차(첫 칸은 윗줄 첫 칸과)로 바꿔 지그재그, 낮은 바이트 면 · 높은 바이트 면 순서로 raw deflate(빠름).
use std::io::Write;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

/// 머리 바이트 수(길이 칸 뒤)
pub const HEAD: usize = 104;

static LATEST: Mutex<Option<(u64, Arc<Vec<u8>>)>> = Mutex::new(None);
static SEQ: AtomicU64 = AtomicU64::new(0);
static WATCH: AtomicUsize = AtomicUsize::new(0);
/// 물체 따라가기 결과(물체마다 20 바이트: u32 id · u32 상태 1 움직임 · 2 없어짐 · f32 자리 3)
static OBJS: Mutex<Vec<u8>> = Mutex::new(Vec::new());

pub fn set_objs(b: &[u8]) {
    let mut g = OBJS.lock().unwrap();
    g.clear();
    g.extend_from_slice(b);
}

static WAKER: OnceLock<Arc<common::rt::Waker>> = OnceLock::new();

/// 장면 하나(파이프라인이 받은 그대로 + 뷰어 세계 기준 카메라 위치)
pub struct Cam<'a> {
    pub t: f64,
    pub wall: f64,
    /// OpenCV 카메라 → 세계(뷰어 좌표)
    pub r: [[f64; 3]; 3],
    pub p: [f64; 3],
    /// 원본 크기 기준 fx fy cx cy
    pub k: [f64; 4],
    pub w: usize,
    pub h: usize,
    pub depth: &'a [u16],
    pub per_m: f32,
    /// 줄인 크기(w / f × h / f) 컬러 JPEG
    pub jpg: &'a [u8],
    /// 줄인 배수
    pub f: usize,
}

/// 보는 페이지가 있나(없으면 파이프라인은 짜지 않음)
pub fn watching() -> bool {
    WATCH.load(Ordering::Relaxed) > 0
}

pub(crate) fn watch(on: bool) {
    if on {
        WATCH.fetch_add(1, Ordering::Relaxed);
    } else {
        WATCH.fetch_sub(1, Ordering::Relaxed);
    }
}

pub(crate) fn set_waker(w: Arc<common::rt::Waker>) {
    let _ = WAKER.set(w);
}

/// 가장 새 덩어리(seq, 길이 칸 포함 바이트)
pub(crate) fn latest() -> Option<(u64, Arc<Vec<u8>>)> {
    LATEST.lock().unwrap().clone()
}

/// 장면을 짜서 가장 새 칸에 건다(옛 것은 덮어씀) · 서버 루프를 깨움. t0: 짜기 시작한 때(JPEG 포함). 짠 바이트 수
pub fn publish(c: &Cam, t0: Instant) -> usize {
    let s = SEQ.fetch_add(1, Ordering::Relaxed) + 1;
    let b = pack(c, t0, s);
    let n = b.len();
    *LATEST.lock().unwrap() = Some((s, Arc::new(b)));
    if let Some(w) = WAKER.get() {
        w.wake();
    }
    n
}

fn pack(c: &Cam, t0: Instant, seq: u64) -> Vec<u8> {
    let f = c.f.max(1);
    let (w2, h2) = (c.w / f, c.h / f);
    let dz = if c.depth.len() >= c.w * c.h { depth_z(c.depth, c.w, w2, h2, f) } else { Vec::new() };
    let objs = OBJS.lock().unwrap();
    let mut b = Vec::with_capacity(4 + HEAD + c.jpg.len() + dz.len() + objs.len());
    b.extend_from_slice(&((HEAD + c.jpg.len() + dz.len() + objs.len()) as u32).to_le_bytes());
    b.extend_from_slice(&c.t.to_le_bytes());
    b.extend_from_slice(&c.wall.to_le_bytes());
    let enc_at = b.len();
    b.extend_from_slice(&0f32.to_le_bytes());
    b.extend_from_slice(&(seq as u32).to_le_bytes());
    b.extend_from_slice(&(w2 as u16).to_le_bytes());
    b.extend_from_slice(&(h2 as u16).to_le_bytes());
    b.extend_from_slice(&c.per_m.to_le_bytes());
    // 줄인 깊이 칸 x 는 원본 x·f + f/2 자리
    let o = (f / 2) as f64;
    for v in [c.k[0] / f as f64, c.k[1] / f as f64, (c.k[2] - o) / f as f64, (c.k[3] - o) / f as f64] {
        b.extend_from_slice(&(v as f32).to_le_bytes());
    }
    for row in &c.r {
        for v in row {
            b.extend_from_slice(&(*v as f32).to_le_bytes());
        }
    }
    for v in &c.p {
        b.extend_from_slice(&(*v as f32).to_le_bytes());
    }
    b.extend_from_slice(&(c.jpg.len() as u32).to_le_bytes());
    b.extend_from_slice(&(dz.len() as u32).to_le_bytes());
    debug_assert_eq!(b.len(), 4 + HEAD);
    b.extend_from_slice(c.jpg);
    b.extend_from_slice(&dz);
    b.extend_from_slice(&objs);
    let ms = t0.elapsed().as_secs_f32() * 1e3;
    b[enc_at..enc_at + 4].copy_from_slice(&ms.to_le_bytes());
    b
}

/// 깊이를 f 배 줄여(칸 가운데 하나를 그대로, 평균 내면 경계가 번짐) 차분 · 지그재그 · 바이트 면 · deflate
fn depth_z(d: &[u16], w: usize, w2: usize, h2: usize, f: usize) -> Vec<u8> {
    let n = w2 * h2;
    let mut planes = vec![0u8; n * 2];
    let (lo, hi) = planes.split_at_mut(n);
    let mut first = 0u16;
    for y in 0..h2 {
        let row = &d[(y * f + f / 2) * w..];
        let mut prev = first;
        for x in 0..w2 {
            let v = row[x * f + f / 2];
            if x == 0 {
                first = v;
            }
            let dl = v.wrapping_sub(prev) as i16;
            let z = ((dl << 1) ^ (dl >> 15)) as u16;
            lo[y * w2 + x] = z as u8;
            hi[y * w2 + x] = (z >> 8) as u8;
            prev = v;
        }
    }
    let mut e = flate2::write::DeflateEncoder::new(Vec::with_capacity(n / 2), flate2::Compression::fast());
    let _ = e.write_all(&planes);
    e.finish().unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use std::io::Read;

    /// 페이지가 푸는 것과 같은 식으로 되돌리면 줄인 깊이가 그대로
    #[test]
    fn depth_roundtrip() {
        let (w, h, f) = (64, 48, 2);
        let d: Vec<u16> = (0..w * h).map(|i| if i % 7 == 0 { 0 } else { (300 + (i * 37) % 900) as u16 }).collect();
        let z = super::depth_z(&d, w, w / f, h / f, f);
        let mut raw = vec![];
        flate2::read::DeflateDecoder::new(&z[..]).read_to_end(&mut raw).unwrap();
        let n = (w / f) * (h / f);
        let mut first = 0u16;
        for y in 0..h / f {
            let mut prev = first;
            for x in 0..w / f {
                let i = y * (w / f) + x;
                let zz = raw[i] as u16 | (raw[n + i] as u16) << 8;
                let dl = ((zz >> 1) as i16) ^ -((zz & 1) as i16);
                let v = prev.wrapping_add(dl as u16);
                if x == 0 {
                    first = v;
                }
                prev = v;
                assert_eq!(v, d[(y * f + 1) * w + x * f + 1]);
            }
        }
    }
}
