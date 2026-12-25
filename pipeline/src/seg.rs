//! 물체 분할(클래스 없는 물체 1 클래스). 이름은 분할이 아니라 SigLIP2 사진 벡터(embed.rs)가 붙인다.
//! C-RADIOv4 → SAM 3(RadioSam3): RADIO 등뼈를 사진을 1152² 로 늘려 돌린 sam3 적응 머리 출력을 SAM 3 등뼈 자리에, SAM 3 점 · 상자 과제를
//! 32 × 32 점 격자로(SAM 2 자동 마스크 생성기 기본값) 돌려 글 없이 모든 물체 마스크(infer::sam3::Sam3::everything). `--seg` 에 SAM 3 모델 폴더(models/sam3)
use infer::sam3::{RADIO_AMG as RADIO_SAM3_AMG, RADIO_BATCH as RADIO_SAM3_BATCH, RADIO_IN as RADIO_SAM3_IN};

#[derive(Clone)]
pub struct Det {
    pub cls: usize,
    pub score: f32,
    pub box_: [i32; 4], // 영상 화소 x1 y1 x2 y2 (잘라 맞춤)
    pub mask: Vec<bool>, // 상자 크기 (x2-x1)*(y2-y1), 행 우선
    /// 마스크 번호: 분할이 이 장면에 붙인 번호(점수 순). 키 장면 사이에 같은 물체를 잇는 단계가 이 번호로 마스크를 가리킨다
    pub id: u32,
}

/// 추론 입력: 사진 그대로(크기 바꿈은 GPU 첫 연산이 함). 버퍼는 장면마다 다시 쓴다
#[derive(Default)]
pub struct SegIn {
    pub rgb: Vec<u8>,
    pub wh: (usize, usize),
}

/// 추론 결과. 버퍼는 장면마다 다시 쓴다
#[derive(Default)]
pub struct SegRaw {
    pub dets: Vec<Det>,
    /// 같은 RADIO 한 번에서 낸 물체 정체 특징(dino_v3_7b 머리, 72 × 72, ident::from_vit): 정체 쪽이 RADIO 를 또 돌리지 않게
    pub look: Option<crate::ident::Feat>,
    /// 도중에 멈췄거나(`Segmenter::stop`) 실행에 실패함: 결과 없음, 이 장면은 버린다
    pub stopped: bool,
}

/// 전처리 단계: 사진 복사. 추론과 다른 스레드에서 돌려도 된다
pub fn seg_pre(rgb: &[u8], w: usize, h: usize, inp: &mut SegIn) {
    inp.rgb.clear();
    inp.rgb.extend_from_slice(rgb);
    inp.wh = (w, h);
}

/// 검출이 로봇 부분(자기 화소 덩어리 하나: 손목 카메라의 두 턱)과 겹친 몫이 이 이상이면 그 검출은 로봇이다.
/// 겹친 몫 = 겹친 화소 / (마스크 · 덩어리 중 작은 쪽 화소): 턱 하나를 덮고 옆으로 번진 마스크(1 에 가까움)와 턱 일부만 잡은 마스크(1)는 로봇,
/// 턱 가장자리에 조금 걸친 물체 마스크(작음)는 물체
pub const SELF_OVL: f32 = 0.5;
/// 두 턱 사이 칸에 든 몫이 이 이상이고 사진 아래 가장자리에 닿은 마스크는 턱 사이로 보이는 책상
pub const BETWEEN_JAWS: f32 = 0.8;
/// 턱으로 치는 자기 화소 덩어리의 최소 크기(사진 화소의 몫)
const JAW_MIN: f32 = 0.01;

/// 로봇 자기 화소(slam::stream::SELF_MASK 비트, w × h 영상)에 그려진 검출을 뺀다: 분할 모델은 손목 카메라에 늘 보이는 턱을 물체로 잡고
/// 그 마스크는 턱 옆에 보이는 것(책상 위 여러 물체)까지 번진다. 턱 화소는 깊이가 지워져 있어 번진 화소만 남아 여러 물체를 한 물체로 묶었다.
/// 두 턱 사이로 보이는 책상 쐐기 마스크도 뺀다(BETWEEN_JAWS). 반환: 뺀 검출 수
pub fn drop_self(dets: &mut Vec<Det>, bits: &[u8], w: usize, h: usize) -> usize {
    if bits.is_empty() || dets.is_empty() {
        return 0;
    }
    // 자기 화소 덩어리(4 이웃): 화소 → 덩어리 번호, 덩어리마다 화소 수
    let mut comp = vec![u32::MAX; w * h];
    let mut size: Vec<usize> = vec![];
    let mut stack = vec![];
    for s in 0..w * h {
        if comp[s] != u32::MAX || !slam::stream::self_px(bits, s) {
            continue;
        }
        let id = size.len() as u32;
        let mut n = 0;
        comp[s] = id;
        stack.push(s);
        while let Some(o) = stack.pop() {
            n += 1;
            let (x, y) = (o % w, o / w);
            for (nx, ny) in [(x.wrapping_sub(1), y), (x + 1, y), (x, y.wrapping_sub(1)), (x, y + 1)] {
                if nx < w && ny < h && comp[ny * w + nx] == u32::MAX && slam::stream::self_px(bits, ny * w + nx) {
                    comp[ny * w + nx] = id;
                    stack.push(ny * w + nx);
                }
            }
        }
        size.push(n);
    }
    // 두 턱 사이: 가장 큰 덩어리 둘이 한 줄에 함께 있으면 그 줄에서 왼 턱 오른 끝과 오른 턱 왼 끝 사이 칸(줄마다 [l, r), 없으면 빈 구간)
    let mut gap = vec![(0usize, 0usize); h];
    let mut big: Vec<usize> = (0..size.len()).filter(|&c| size[c] as f32 >= JAW_MIN * (w * h) as f32).collect();
    big.sort_by(|&a, &b| size[b].cmp(&size[a]));
    if big.len() >= 2 {
        let (ca, cb) = (big[0] as u32, big[1] as u32);
        for (y, g) in gap.iter_mut().enumerate() {
            let row = &comp[y * w..(y + 1) * w];
            let (mut a0, mut a1, mut b0, mut b1) = (usize::MAX, 0, usize::MAX, 0);
            for (x, &c) in row.iter().enumerate() {
                if c == ca {
                    (a0, a1) = (a0.min(x), x);
                } else if c == cb {
                    (b0, b1) = (b0.min(x), x);
                }
            }
            if a0 == usize::MAX || b0 == usize::MAX {
                continue;
            }
            *g = if a1 < b0 { (a1 + 1, b0) } else if b1 < a0 { (b1 + 1, a0) } else { (0, 0) };
        }
    }
    let before = dets.len();
    let mut hit = vec![0usize; size.len()];
    dets.retain(|d| {
        let [x1, y1, x2, _] = d.box_.map(|v| v.max(0) as usize);
        let bw = x2.saturating_sub(x1).max(1);
        hit.iter_mut().for_each(|c| *c = 0);
        let (mut n, mut between, mut edge) = (0, 0, false);
        for (j, _) in d.mask.iter().enumerate().filter(|(_, b)| **b) {
            n += 1;
            let (x, y) = (x1 + j % bw, y1 + j / bw);
            let c = comp[y * w + x];
            if c != u32::MAX {
                hit[c as usize] += 1;
            }
            if (gap[y].0..gap[y].1).contains(&x) {
                between += 1;
            }
            edge |= y + 1 >= h;
        }
        // 두 턱 사이로 보이는 책상(아래 가장자리까지 이어진 쐐기): 분할이 물체로 내고, 모델 깊이는 턱 가까이에서 책상을 몇 cm 띄워 물체로 남았다
        let wedge = edge && between as f32 >= BETWEEN_JAWS * n.max(1) as f32;
        !wedge && !hit.iter().zip(&size).any(|(&i, &p)| i as f32 >= SELF_OVL * n.min(p).max(1) as f32)
    });
    before - dets.len()
}

/// 분할 실행기. 사진 복사(`seg_pre`)와 추론(`infer`) 두 단계.
/// 작업 끝 알림: 올릴 때 준 표(tag)를 받는다
pub type Notify = std::sync::Arc<dyn Fn(u64) + Send + Sync>;

pub trait Segmenter: Send {
    /// 추론만. 결과는 raw 에 담는다.
    fn infer(&mut self, inp: &SegIn, raw: &mut SegRaw);
    /// 다시 쓰는 버퍼
    fn scratch(&mut self) -> &mut (SegIn, SegRaw);
    /// 단계를 거치지 않고 결과를 바로 줄 수 있으면 준다(분할 대역 `--seg-cache`, 물체 정체 특징은 look 에). 주면 `infer` 는 부르지 않는다.
    fn direct(&mut self, _rgb: &[u8], _w: usize, _h: usize, _look: &mut Option<crate::ident::Feat>) -> Option<Vec<Det>> {
        None
    }
    /// 추론을 올려만 두고 바로 돌아올 수 있으면 작업 번호를 준다. 끝나면 `set_notify` 로 단 함수가
    /// notify(tag) 를 부른다(어느 스레드에서든). 알림을 받으면 `take` 로 결과를 맞춘다.
    /// inp · raw 버퍼는 `take` 까지 옮겨도 되지만(힙 자리 그대로) 크기를 바꾸면 안 된다
    fn submit(&mut self, _inp: &SegIn, _raw: &mut SegRaw, _tag: u64) -> Option<i32> {
        None
    }
    /// 올린 작업(표 tag)을 도중에 멈춤: 곧 끝 알림이 오고 결과의 `stopped` 가 참. 이미 끝났으면 아무 일도 없음
    fn stop(&mut self, _tag: u64) {}
    /// 작업 끝 알림을 단다(`submit` 한 작업마다 한 번). 비동기 실행기만 true
    fn set_notify(&mut self, _n: Notify) -> bool {
        false
    }
    /// 끝 알림을 받은 작업의 결과를 raw 에 맞춘다(기다리지 않음)
    fn take(&mut self, _id: i32, _raw: &mut SegRaw) {}
}

/// C-RADIOv4 → SAM 3(공식 sam3-radio 구조): RADIO 등뼈를 사진을 1152 × 1152 로 늘려 돌린 `sam3` 적응 머리 출력(72 × 72 × 1024)이
/// SAM 3 등뼈 자리에 들어가고, SAM 3 의 점 · 상자 과제(추적기 목 · 마스크 디코더)를 점 격자로 돌려 글 없이 모든 물체 마스크를 낸다
/// (SAM 2 자동 마스크 생성기 기본값: 32 × 32 점, 예측 IoU > 0.8, 안정성 ≥ 0.95, 상자 NMS 0.7). 점수 = 예측 IoU
struct RadioSam3 {
    sam: infer::sam3::Sam3,
    /// RADIO 가중치(등뼈 + 적응 머리 파일, `+` 로 이음)
    radio: String,
    /// 사진 크기마다 한 번 실음
    vit: Option<gpu::vit::Vit>,
    amg: infer::sam3::Amg,
    /// 장면 수 · 단계별 ms 합(STAGES 차례, 20 장마다 · 끝에 한 줄)
    n: usize,
    ms: [f64; 8],
    /// 물체 정체 번호 잇기 상태(모은 격자의 기준 칸)
    share: crate::ident::Share,
    /// 참이 되면 도는 사진을 도중에 멈춤
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
}
impl RadioSam3 {
    /// 사진 한 장(RGB, 크기 wh) → raw(마스크 · 정체 특징). 도중에 멈췄으면 false. 모델을 처음 못 실으면 끝내고, 도는 중의 GPU 오류는 돌려준다
    fn run(&mut self, nhwc: &[u8], wh: (usize, usize), raw: &mut SegRaw) -> Result<bool, String> {
        if self.stop.load(std::sync::atomic::Ordering::Relaxed) {
            return Ok(false);
        }
        let (w, h) = wh;
        if self.vit.as_ref().is_none_or(|v| (v.w, v.h) != wh) {
            let v = gpu::vit::Vit::open_at(&self.radio, w, h, RADIO_SAM3_IN, RADIO_SAM3_IN).unwrap_or_else(|e| panic!("{e}"));
            common::info!("seg: RADIO → SAM 3, 사진 {w}x{h} → {RADIO_SAM3_IN}², 패치 {} × {}, 점 격자 {}²", v.pw, v.ph, self.amg.points_per_side);
            self.vit = Some(v);
        }
        let vit = self.vit.as_mut().unwrap();
        let c = std::time::Instant::now();
        if !vit.run_until(nhwc, &self.stop)? {
            return Ok(false);
        }
        let (feat, _) = vit.head_dev("sam3").filter(|f| f.1 * vit.patches() == infer::sam3::FEAT).expect("RADIO 적응 머리 sam3");
        let c2 = std::time::Instant::now();
        let Some(inst) = self.sam.everything_dev(feat, w, h, &self.amg, Some(&self.stop))? else {
            return Ok(false);
        };
        let c3 = std::time::Instant::now();
        let dets: Vec<Det> = inst
            .into_iter()
            .enumerate()
            .filter(|(_, i)| i.x1 > i.x0 && i.y1 > i.y0)
            .map(|(k, i)| Det { cls: 0, score: i.score, box_: [i.x0, i.y0, i.x1, i.y1], mask: i.mask.iter().map(|&m| m != 0).collect(), id: k as u32 })
            .collect();
        // 물체 정체: 같은 RADIO 의 dino_v3_7b 머리(72 × 72)로 프로토타입 · 번호 잇기, siglip2-g 머리로 마스크마다 이름 · 검색 벡터
        raw.look = crate::ident::from_vit(vit, w, h, &mut self.share, &dets);
        // 단계 시간: RADIO 등뼈 · 적응 머리(GPU), RADIO 전체(벽시계), SAM 3 사진 쪽 · 점 디코드 · NMS + 마스크, SAM 3 전체, 이름 · 정체 모으기
        let (bb, ada) = vit.timing();
        let t = self.sam.timing();
        let ms = [bb as f64, ada as f64, (c2 - c).as_secs_f64() * 1e3, t.vision as f64, t.decode as f64, t.nms as f64, (c3 - c2).as_secs_f64() * 1e3, c3.elapsed().as_secs_f64() * 1e3];
        self.ms.iter_mut().zip(ms).for_each(|(a, b)| *a += b);
        self.n += 1;
        if self.n % 20 == 0 {
            self.log();
        }
        raw.dets = dets;
        Ok(true)
    }
}

/// 분할 실행의 끝을 raw 에: 멈췄거나 실패한 장면은 결과를 비우고 stopped(부른 쪽이 그 장면만 버림). fails = 잇달아 실패한 수(1 · 2 · 4 · 8 … 째에 한 줄)
fn close_run(r: Result<bool, String>, raw: &mut SegRaw, fails: &mut u32) {
    raw.stopped = !matches!(r, Ok(true));
    if raw.stopped {
        raw.dets.clear();
        raw.look = None;
    }
    match r {
        Ok(true) => *fails = 0,
        Ok(false) => {}
        Err(e) => {
            *fails += 1;
            if fails.is_power_of_two() {
                common::info!("seg: photo dropped, the GPU run failed ({fails} in a row): {e}{}", if *fails >= 8 { "; the map no longer changes, restart it" } else { "" });
            }
        }
    }
}

impl RadioSam3 {
    /// 지금까지 장면당 단계 평균 한 줄
    fn log(&self) {
        let n = self.n.max(1) as f64;
        let m = self.ms.map(|v| v / n);
        common::info!(
            "RADIO → SAM 3: 장면 {} 개, 장면당 ms: RADIO {:.0} (등뼈 {:.0} · 적응 머리 {:.0}), SAM 3 {:.0} (사진 쪽 {:.0} · 점 {} 개 디코드 {:.0} · NMS · 마스크 {:.0}), 이름 · 정체 {:.0}; SAM 3 GPU {:.0} MB",
            self.n, m[2], m[0], m[1], m[6], m[3], self.amg.points_per_side * self.amg.points_per_side, m[4], m[5], m[7], self.sam.gpu_bytes() as f64 / 1048576.0
        );
    }
}

impl Drop for RadioSam3 {
    fn drop(&mut self) {
        if self.n > 0 {
            self.log();
        }
    }
}

type Pools = std::sync::Arc<std::sync::Mutex<(Vec<Vec<u8>>, Vec<SegRaw>)>>;

/// 분할 실행기: RADIO → SAM 3 을 직접 짠 CUDA 로 돌린다.
/// 추론은 실행 스레드 하나에 올리고 결과는 올린 순서대로 받는다. 입력 · 출력 버퍼는 돌려쓴다
pub struct PcSeg {
    tx: Option<std::sync::mpsc::Sender<(i32, u64, Vec<u8>, (usize, usize))>>,
    notify: std::sync::Arc<std::sync::OnceLock<Notify>>,
    rx: std::sync::Arc<std::sync::Mutex<std::sync::mpsc::Receiver<(i32, SegRaw)>>>,
    /// 입력 사진 버퍼 줄, 출력 줄
    pool: Pools,
    th: Option<std::thread::JoinHandle<()>>,
    next: i32,
    scratch: (SegIn, SegRaw),
    /// 마지막으로 올린 작업의 표와 멈춤 신호
    last: u64,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
}
impl PcSeg {
    /// path = SAM 3 모델 폴더(가중치 · 토크나이저). 등뼈는 C-RADIOv4(sam3 적응 머리)
    pub fn new(path: &str) -> PcSeg {
        if !["model.safetensors", "vocab.json"].iter().all(|f| std::path::Path::new(path).join(f).exists()) {
            eprintln!("--seg {path}: not a SAM 3 model folder (model.safetensors, vocab.json); run `pam-arm models fetch` (docs/setup.md)");
            std::process::exit(1);
        }
        let mb = std::env::var("PAM_GPU_MEM_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(4096);
        let sam = infer::sam3::Sam3::open(path, &infer::sam3::Opts::everything(RADIO_SAM3_BATCH), mb).unwrap_or_else(|e| panic!("sam3 {path}: {e}"));
        let radio = [common::models::find("radio/C-RADIOv4-SO400M/model.safetensors"), common::models::find("radio/C-RADIOv4-SO400M/adaptors.safetensors")]
            .map(|p| p.to_string_lossy().into_owned())
            .join("+")
            + "#dino_v3_7b";
        common::info!("seg: SAM 3 {path} + RADIO {radio}, SAM 3 GPU {:.0} MB", sam.gpu_bytes() as f64 / 1048576.0);
        let mut eng = RadioSam3 { sam, radio, vit: None, amg: RADIO_SAM3_AMG, n: 0, ms: [0.0; 8], share: Default::default(), stop: Default::default() };
        let stop = eng.stop.clone();
        let (tx, rx_in) = std::sync::mpsc::channel::<(i32, u64, Vec<u8>, (usize, usize))>();
        let (tx_out, rx) = std::sync::mpsc::channel::<(i32, SegRaw)>();
        let pool: Pools = Default::default();
        let pool_w = pool.clone();
        let notify: std::sync::Arc<std::sync::OnceLock<Notify>> = Default::default();
        let notify_w = notify.clone();
        let th = std::thread::Builder::new().name("seg-gpu".into()).spawn(move || {
            crate::out::thread_role(crate::out::Role::Infer);
            common::prof::track_thread();
            let mut fails = 0;
            for (id, tag, f, wh) in rx_in {
                let mut raw = pool_w.lock().unwrap().1.pop().unwrap_or_default();
                let r = eng.run(&f, wh, &mut raw);
                close_run(r, &mut raw, &mut fails);
                pool_w.lock().unwrap().0.push(f);
                if tx_out.send((id, raw)).is_err() {
                    break;
                }
                if let Some(n) = notify_w.get() {
                    n(tag);
                }
            }
        }).unwrap();
        PcSeg { tx: Some(tx), notify, rx: std::sync::Arc::new(std::sync::Mutex::new(rx)), pool, th: Some(th), next: 0, scratch: Default::default(), last: 0, stop }
    }
}
/// 올린 순서대로 결과 하나를 받아 raw 로(바꿔 끼움: 복사 없음, 옛 것은 줄로)
fn pc_take(rx: &std::sync::Mutex<std::sync::mpsc::Receiver<(i32, SegRaw)>>, pool: &Pools, id: i32, raw: &mut SegRaw) {
    let (got, mut o) = rx.lock().unwrap().recv().expect("분할 실행 스레드");
    assert_eq!(got, id, "분할 결과 순서");
    std::mem::swap(raw, &mut o);
    pool.lock().unwrap().1.push(o);
}
impl Segmenter for PcSeg {
    fn scratch(&mut self) -> &mut (SegIn, SegRaw) {
        &mut self.scratch
    }
    fn infer(&mut self, inp: &SegIn, raw: &mut SegRaw) {
        let id = self.submit(inp, raw, 0).unwrap();
        pc_take(&self.rx, &self.pool, id, raw);
    }
    /// 실행 스레드가 끝나면 notify(표)
    fn submit(&mut self, inp: &SegIn, _raw: &mut SegRaw, tag: u64) -> Option<i32> {
        let mut f = self.pool.lock().unwrap().0.pop().unwrap_or_default();
        f.clear();
        f.extend_from_slice(&inp.rgb);
        let id = self.next;
        self.next = self.next.wrapping_add(1);
        self.last = tag;
        self.stop.store(false, std::sync::atomic::Ordering::Relaxed);
        self.tx.as_ref().unwrap().send((id, tag, f, inp.wh)).expect("분할 실행 스레드");
        Some(id)
    }
    /// 실시간은 한 장씩만 올리므로 마지막에 올린 것이 도는 것
    fn stop(&mut self, tag: u64) {
        if tag == self.last {
            self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
    fn set_notify(&mut self, n: Notify) -> bool {
        let _ = self.notify.set(n);
        true
    }
    fn take(&mut self, id: i32, raw: &mut SegRaw) {
        pc_take(&self.rx, &self.pool, id, raw);
    }
}
impl Drop for PcSeg {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(th) = self.th.take() {
            let _ = th.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 상자(x1, y1, x2, y2) 를 꽉 채운 마스크 검출
    fn rect(x1: i32, y1: i32, x2: i32, y2: i32) -> Det {
        Det { cls: 0, score: 0.9, box_: [x1, y1, x2, y2], mask: vec![true; ((x2 - x1) * (y2 - y1)) as usize], id: 0 }
    }

    /// 실패한 장면은 앞 장면의 결과를 물려받지 않고 버려지며, 되는 장면이 오면 다시 센다
    #[test]
    fn a_failed_run_drops_only_its_photo() {
        let mut raw = SegRaw { dets: vec![rect(0, 0, 2, 2)], ..Default::default() };
        let mut fails = 0;
        for n in 1..=3 {
            close_run(Err("CUDA".into()), &mut raw, &mut fails);
            assert!(raw.stopped && raw.dets.is_empty() && fails == n);
        }
        raw.dets.push(rect(0, 0, 2, 2));
        close_run(Ok(true), &mut raw, &mut fails);
        assert!(!raw.stopped && raw.dets.len() == 1 && fails == 0);
        close_run(Ok(false), &mut raw, &mut fails);
        assert!(raw.stopped && raw.dets.is_empty() && fails == 0);
    }

    #[test]
    fn detections_drawn_on_the_gripper_are_dropped() {
        // 20 × 10 영상, 턱 둘: 왼쪽 x 0–3, 오른쪽 x 14–19(아래 5 줄)
        let (w, h) = (20usize, 10usize);
        let mut bits = vec![0u8; slam::stream::self_mask_bytes(w, h)];
        for y in 5..h {
            for x in (0..4).chain(14..20) {
                let i = y * w + x;
                bits[i / 8] |= 1 << (i % 8);
            }
        }
        let mut d = vec![
            rect(12, 0, 20, 10), // 오른쪽 턱 전부 + 위로 번짐(턱 30 칸 모두 덮음): 로봇
            rect(1, 6, 3, 8),    // 왼쪽 턱 안의 작은 조각: 로봇
            rect(5, 2, 10, 6),   // 턱에 안 닿은 물체
            rect(8, 0, 15, 10),  // 오른쪽 턱 가장자리 한 줄에만 걸친 물체(70 화소 중 5): 물체
        ];
        assert_eq!(drop_self(&mut d, &bits, w, h), 2);
        assert_eq!(d.iter().map(|d| d.box_[0]).collect::<Vec<_>>(), vec![5, 8]);
        // 자기 화소가 없는 입력(실물 팔이 아닌 스트림)은 그대로
        let mut e = vec![rect(0, 0, 20, 10)];
        assert_eq!(drop_self(&mut e, &[], w, h), 0);
        // 두 턱 사이로 보이는 책상(아래 가장자리까지 이어진 쐐기)은 뺌, 턱 끝 사이의 물체(아래 가장자리에 안 닿음)는 남김
        let mut f = vec![rect(4, 5, 14, 10), rect(5, 5, 13, 8)];
        assert_eq!(drop_self(&mut f, &bits, w, h), 1);
        assert_eq!(f[0].box_, [5, 5, 13, 8]);
    }
}
