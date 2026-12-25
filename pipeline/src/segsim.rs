//! 분할 대역(`--seg-cache <폴더>`): 장면별 분할 결과와 물체 정체 특징을 파일로 남겨 두고, 있으면 모델 대신 그 파일을 읽어 쓴다(GPU 없이 규칙만 바꿔 다시 재생 · 보드 흉내).
//! 같은 장면은 늘 같은 검출이 나와 실행끼리 물체 수를 견주기도 쉽다.
//! 파일 이름은 사진 내용이라 앞부분이 같은 시퀀스들은 폴더 하나를 함께 쓴다(다른 장면만 돌림). 분할 모델 · 설정을 바꾸면 새 폴더에.
use crate::seg::{Det, SegIn, SegRaw, Segmenter};
use std::path::{Path, PathBuf};

type Make = Box<dyn FnOnce() -> Box<dyn Segmenter + Send> + Send>;

pub struct CachedSeg {
    make: Option<Make>, // 파일이 없는 장면이 처음 나올 때 진짜 모델을 만든다(모두 있으면 모델을 올리지 않음)
    inner: Option<Box<dyn Segmenter + Send>>,
    dir: PathBuf,
    /// 팔 입력이 올 수 있음(스트림): 패치 특징을 통째로 남김
    all: bool,
    hits: u32,
    misses: u32,
    /// 앞 분할 장면: 열쇠와 사진(정체 특징의 번호 잇기 표는 앞 장면과 견준 것이라 앞 장면 열쇠도 파일 이름에 든다)
    prev: Option<(u64, Vec<u8>)>,
    /// 모델이 마지막으로 돌린 장면의 열쇠
    ran: Option<u64>,
}

impl CachedSeg {
    pub fn new(dir: &Path, all: bool, make: Make) -> CachedSeg {
        std::fs::create_dir_all(dir).expect("--seg-cache 폴더");
        CachedSeg { make: Some(make), inner: None, dir: dir.to_path_buf(), all, hits: 0, misses: 0, prev: None, ran: None }
    }
    /// 진짜 모델(처음 쓸 때 만든다)
    fn model(&mut self) -> &mut (dyn Segmenter + Send) {
        if let Some(make) = self.make.take() {
            self.inner = Some(make());
        }
        self.inner.as_deref_mut().expect("분할 모델")
    }

    fn infer_one(&mut self, rgb: &[u8], w: usize, h: usize) -> (Vec<Det>, Option<crate::ident::Feat>) {
        let m = self.model();
        let (mut inp, mut raw) = std::mem::take(m.scratch());
        crate::seg::seg_pre(rgb, w, h, &mut inp);
        m.infer(&inp, &mut raw);
        // 실패한 장면을 "물체 없음"으로 남기면 다음 재생이 모두 그것을 읽는다
        assert!(!raw.stopped, "--seg-cache: the segmentation of a photo failed, nothing was stored for it");
        let (dets, f) = (std::mem::take(&mut raw.dets), raw.look.take());
        *m.scratch() = (inp, raw);
        (dets, f)
    }
}

/// 여러 실행이 같은 폴더를 써도 반쯤 쓴 파일을 읽지 않게 임시 이름으로 쓴 뒤 바꿈(먼저 쓴 쪽이 있으면 그대로)
fn write(path: &Path, b: &[u8]) {
    let tmp = path.with_extension(format!("tmp{}", std::process::id()));
    std::fs::write(&tmp, b).unwrap_or_else(|e| panic!("--seg-cache {}: {e}", tmp.display()));
    if std::fs::rename(&tmp, path).is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
}

/// 장면 열쇠에 드는 고정값: 이미 남긴 폴더의 파일 이름이 이 값으로 만들어져 있음
const SALT: f32 = 0.35;

/// 장면 열쇠: 화소 5 개마다 하나 + 크기 + [`SALT`](FNV-1a)
fn key(rgb: &[u8], w: usize, h: usize) -> u64 {
    let mut x = 0xcbf29ce484222325u64;
    let mut eat = |b: u8| x = (x ^ b as u64).wrapping_mul(0x100000001b3);
    for b in (w as u32).to_le_bytes().into_iter().chain((h as u32).to_le_bytes()).chain(SALT.to_le_bytes()) {
        eat(b);
    }
    for &b in rgb.iter().step_by(5) {
        eat(b);
    }
    x
}

fn pack(dets: &[Det]) -> Vec<u8> {
    let mut b = (dets.len() as u32).to_le_bytes().to_vec();
    for d in dets {
        b.extend_from_slice(&(d.cls as u32).to_le_bytes());
        b.extend_from_slice(&d.score.to_le_bytes());
        for v in d.box_ {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend(d.mask.iter().map(|&m| m as u8));
    }
    lz4_flex::compress_prepend_size(&b)
}

fn unpack(z: &[u8]) -> Option<Vec<Det>> {
    let b = lz4_flex::decompress_size_prepended(z).ok()?;
    let u32_at = |i: usize| Some(u32::from_le_bytes(b.get(i..i + 4)?.try_into().ok()?));
    let (n, mut i) = (u32_at(0)? as usize, 4);
    let mut dets = Vec::with_capacity(n);
    for _ in 0..n {
        let (cls, score) = (u32_at(i)? as usize, f32::from_bits(u32_at(i + 4)?));
        let mut box_ = [0i32; 4];
        for (j, v) in box_.iter_mut().enumerate() {
            *v = u32_at(i + 8 + j * 4)? as i32;
        }
        i += 24;
        let len = ((box_[2] - box_[0]) * (box_[3] - box_[1])) as usize;
        let mask = b.get(i..i + len)?.iter().map(|&m| m != 0).collect();
        i += len;
        dets.push(Det { cls, score, box_, mask, id: dets.len() as u32 });
    }
    Some(dets)
}

impl Segmenter for CachedSeg {
    fn infer(&mut self, inp: &SegIn, raw: &mut SegRaw) {
        self.model().infer(inp, raw)
    }
    fn scratch(&mut self) -> &mut (SegIn, SegRaw) {
        self.model().scratch()
    }
    fn direct(&mut self, rgb: &[u8], w: usize, h: usize, look: &mut Option<crate::ident::Feat>) -> Option<Vec<Det>> {
        *look = None;
        let k = key(rgb, w, h);
        let path = self.dir.join(format!("{k:016x}.seg"));
        let prev = self.prev.take();
        let look_at = self.dir.join(format!("{k:016x}_{:016x}.look", prev.as_ref().map_or(0, |p| p.0)));
        let kept = std::fs::read(&path).ok().and_then(|z| unpack(&z));
        *look = std::fs::read(&look_at).ok().and_then(|b| crate::ident::Feat::unpack(&b));
        let dets = match kept {
            Some(dets) if look.is_some() => {
                self.hits += 1;
                dets
            }
            _ => {
                // 앞 장면을 파일에서 읽었으면 모델은 그 장면을 본 적이 없다: 번호 잇기가 앞 장면과 견주게 먼저 돌린다
                if let Some((pk, prgb)) = prev.as_ref().filter(|p| self.ran != Some(p.0)) {
                    self.infer_one(prgb, w, h);
                    self.ran = Some(*pk);
                }
                let (dets, f) = self.infer_one(rgb, w, h);
                self.ran = Some(k);
                if let Some(f) = f {
                    // 처음 실행도 읽어 쓰는 실행과 같은 값을 쓰게 남긴 것을 되읽음
                    let mut b = vec![];
                    f.pack(&dets, self.all, &mut b);
                    write(&look_at, &b);
                    *look = crate::ident::Feat::unpack(&b);
                }
                write(&path, &pack(&dets));
                self.misses += 1;
                dets
            }
        };
        let mut keep = prev.map_or(vec![], |p| p.1);
        keep.clear();
        keep.extend_from_slice(rgb);
        self.prev = Some((k, keep));
        Some(dets)
    }
}

impl Drop for CachedSeg {
    fn drop(&mut self) {
        common::info!("분할 대역(--seg-cache): 읽어 옴 {} 번, 모델로 돌려 남김 {} 번", self.hits, self.misses);
    }
}

/// 실시간 분할 흉내(`--seg sim:<ms>[:<분할 대역 폴더>]`): 사진마다 그 시간이 걸리고, 폴더에 그 사진이 있으면 남겨 둔 마스크 · 특징을 낸다(없으면 검출 없음).
/// 사진 고르기 · 지연(`--delay-log`) · 그때의 지도를 GPU 없이 되풀이해 잴 때 쓴다. 폴더는 같은 녹화를 `--no-drop --every N --seg-cache` 로 만들고 같은 N 으로 재생
pub struct Timed {
    whole: bool,
    ms: u64,
    tx: std::sync::mpsc::Sender<(u64, u64)>,
    job: Option<TimedJob>,
    /// 멈출 작업의 표
    stop: std::sync::Arc<std::sync::atomic::AtomicU64>,
    out: std::sync::Arc<std::sync::Mutex<Option<SegRaw>>>,
    scratch: (SegIn, SegRaw),
}
/// 흉내 스레드가 쓰는 것: 할 일 줄, 사진 열쇠 → 남긴 정체 특징 파일
struct TimedJob {
    rx: std::sync::mpsc::Receiver<(u64, u64)>,
    kept: Kept,
}
/// 분할 대역 폴더를 아무 차례로나 읽기: 번호 잇기 표는 이 차례의 앞 사진과 다시 견줌
struct Kept {
    dir: Option<PathBuf>,
    looks: std::collections::HashMap<u64, PathBuf>,
    /// 앞에 읽은 사진의 특징
    prev: Vec<f32>,
}
impl Kept {
    fn read(&mut self, k: u64) -> (Vec<Det>, Option<crate::ident::Feat>) {
        let dets = self.dir.as_ref().and_then(|d| unpack(&std::fs::read(d.join(format!("{k:016x}.seg"))).ok()?)).unwrap_or_default();
        let look = self.looks.get(&k).and_then(|p| crate::ident::Feat::unpack(&std::fs::read(p).ok()?)).map(|mut f| {
            f.relink(&self.prev);
            self.prev.clone_from(&f.feat);
            f
        });
        (dets, look)
    }
}
impl Timed {
    /// arg = <ms>[:<폴더>]
    /// whole: 모든 장면을 차례대로(`--no-drop`)
    pub fn new(arg: &str, whole: bool) -> Timed {
        let (ms, dir) = arg.split_once(':').map_or((arg, None), |(a, b)| (a, Some(PathBuf::from(b))));
        let looks = dir.iter().flat_map(|d| std::fs::read_dir(d).expect("--seg sim: 폴더").flatten()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "look"))
            .filter_map(|p| Some((u64::from_str_radix(p.file_name()?.to_str()?.get(..16)?, 16).ok()?, p))).collect();
        let (tx, rx) = std::sync::mpsc::channel();
        Timed { whole, ms: ms.parse().expect("--seg sim:<ms>"), tx, job: Some(TimedJob { rx, kept: Kept { dir, looks, prev: vec![] } }), stop: Default::default(), out: Default::default(), scratch: Default::default() }
    }
}
impl Segmenter for Timed {
    fn infer(&mut self, _: &SegIn, _: &mut SegRaw) {
        unreachable!("direct 가 늘 결과를 줌");
    }
    fn scratch(&mut self) -> &mut (SegIn, SegRaw) {
        &mut self.scratch
    }
    /// 기다리지 않는 재생(`--no-drop`): 시간은 흉내 내지 않고 남겨 둔 것을 바로
    fn direct(&mut self, rgb: &[u8], w: usize, h: usize, look: &mut Option<crate::ident::Feat>) -> Option<Vec<Det>> {
        let (dets, f) = self.job.as_mut()?.kept.read(key(rgb, w, h));
        *look = f;
        Some(dets)
    }
    fn submit(&mut self, inp: &SegIn, _: &mut SegRaw, tag: u64) -> Option<i32> {
        self.tx.send((tag, key(&inp.rgb, inp.wh.0, inp.wh.1))).ok().map(|_| tag as i32)
    }
    fn stop(&mut self, tag: u64) {
        self.stop.store(tag, std::sync::atomic::Ordering::Relaxed);
    }
    fn set_notify(&mut self, n: crate::seg::Notify) -> bool {
        if self.whole {
            return false;
        }
        let Some(TimedJob { rx, mut kept }) = self.job.take() else { return true };
        let (stop, out, ms) = (self.stop.clone(), self.out.clone(), std::time::Duration::from_millis(self.ms));
        std::thread::spawn(move || {
            for (tag, k) in rx {
                let c = std::time::Instant::now();
                // 진짜 실행기처럼 30 ms 쯤마다 멈춤 신호를 봄
                let halted = |until: std::time::Duration| {
                    while c.elapsed() < until && stop.load(std::sync::atomic::Ordering::Relaxed) != tag {
                        std::thread::sleep(std::time::Duration::from_millis(30).min(until.saturating_sub(c.elapsed())));
                    }
                    stop.load(std::sync::atomic::Ordering::Relaxed) == tag
                };
                let mut raw = SegRaw { stopped: halted(ms / 2), ..Default::default() };
                if !raw.stopped {
                    (raw.dets, raw.look) = kept.read(k);
                    halted(ms);
                }
                *out.lock().unwrap() = Some(raw);
                n(tag);
            }
        });
        true
    }
    fn take(&mut self, _: i32, raw: &mut SegRaw) {
        *raw = self.out.lock().unwrap().take().unwrap_or_default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_roundtrip() {
        let dets = vec![
            Det { cls: 56, score: 0.81, box_: [3, 4, 8, 6], mask: (0..10).map(|i| i % 3 == 0).collect(), id: 0 },
            Det { cls: 0, score: 0.4, box_: [0, 0, 1, 1], mask: vec![true], id: 1 },
        ];
        let back = unpack(&pack(&dets)).unwrap();
        assert_eq!(back.len(), 2);
        for (a, b) in dets.iter().zip(&back) {
            assert_eq!((a.cls, a.score, a.box_, &a.mask), (b.cls, b.score, b.box_, &b.mask));
        }
        assert!(unpack(&[1, 2, 3]).is_none());
    }

    /// 돌린 사진의 첫 화소를 적고, 정체 특징 top_i 에 앞에 돌린 사진의 첫 화소를 넣는 가짜 모델
    struct Fake((SegIn, SegRaw), std::sync::Arc<std::sync::Mutex<Vec<i32>>>);
    impl Segmenter for Fake {
        fn infer(&mut self, inp: &SegIn, raw: &mut SegRaw) {
            let mut l = self.1.lock().unwrap();
            let last = l.last().copied().unwrap_or(-1);
            l.push(inp.rgb.iter().copied().max().unwrap() as i32);
            raw.dets.clear();
            let mut f = crate::ident::Feat::test(16, 16);
            (f.top_i, f.top_s) = (vec![last], vec![0.0]);
            raw.look = Some(f);
        }
        fn scratch(&mut self) -> &mut (SegIn, SegRaw) {
            &mut self.0
        }
    }

    #[test]
    fn one_folder_serves_sequences_that_part_ways() {
        let dir = std::env::temp_dir().join(format!("segsim_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        // 돌린 사진 차례와, 장면마다 받은 앞 장면 번호
        let run = |ids: &[u8]| {
            let log = std::sync::Arc::new(std::sync::Mutex::new(vec![]));
            let l = log.clone();
            let mut c = CachedSeg::new(&dir, true, Box::new(move || Box::new(Fake(Default::default(), l))));
            let links: Vec<i32> = ids.iter().map(|&i| {
                let mut look = None;
                c.direct(&[i; 16 * 16 * 3], 16, 16, &mut look).unwrap();
                look.unwrap().top_i()[0]
            }).collect();
            (log.lock().unwrap().len(), links)
        };
        let (n, a) = run(&[10, 20, 30]);
        assert_eq!((n, a[0]), (3, -1));
        assert_eq!(run(&[10, 20, 30]), (0, a.clone()));
        // 갈라진 뒤 장면만 돌되, 그 앞 장면을 먼저 돌려 번호 잇기가 맞음
        let (n, b) = run(&[10, 20, 40]);
        assert_eq!((n, &b[..2]), (2, &a[..2]));
        assert_eq!(b[2], a[2], "앞 장면은 둘 다 20");
        // 같은 사진이 다른 장면 뒤에 오면 따로 남김
        let (n, c) = run(&[10, 30]);
        assert_eq!(n, 2);
        assert!(c[1] != a[2]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// `--seg none`: 분할 없이(검출 0 개) 위치 추적 · 점 지도만 돌린다. 분할 모델이 없는 PC 에서 위치 추적을 시험할 때
#[derive(Default)]
pub struct NoSeg((SegIn, SegRaw));

impl Segmenter for NoSeg {
    fn infer(&mut self, _inp: &SegIn, _raw: &mut SegRaw) {}
    fn scratch(&mut self) -> &mut (SegIn, SegRaw) {
        &mut self.0
    }
    fn direct(&mut self, _rgb: &[u8], _w: usize, _h: usize, _look: &mut Option<crate::ident::Feat>) -> Option<Vec<Det>> {
        Some(Vec::new())
    }
}
