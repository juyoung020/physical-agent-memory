//! 물체 사진 → 검색용 벡터. SigLIP2 영상 인코더(PC: vision_model.onnx, 보드 NPU: .dxnn)가 사진 한 장을 768 차원 벡터로 바꾸고,
//! 길이를 1 로 맞춰 `objects/O<id>_emb.bin`(f32 리틀 엔디언 768 개)에 남긴다. 뷰어의 검색이 글 벡터와 내적해 닮은 물체를 찾는다.
//! 지도 쌓기와 따로 도는 스레드 하나가 맡는다: 사진이 바뀐 물체만 받아, 밀리면 물체마다 가장 새 사진만 계산한다.
use std::path::{Path, PathBuf};

/// 인코더 입력 한 변(화소)
pub const SIZE: usize = 256;
/// 벡터 차원
pub const DIM: usize = 768;

/// w×h RGB 를 256×256 으로 늘려(작아질 땐 넓게 평균) NCHW, 값 −1..1 (SigLIP 전처리: (x/255 − 0.5)/0.5)
#[cfg_attr(not(test), allow(dead_code))]
pub fn preprocess(rgb: &[u8], w: u32, h: u32, out: &mut Vec<f32>) {
    preprocess_into(rgb, w, h, false, out)
}

/// 사진(RGB w×h) → 256×256 쌍선형으로 줄여 (값 / 127.5 − 1) 을 out 에 바로 쓴다(중간 사진 없음).
/// patches = false: [3, 256, 256] (채널, 행, 열). true: 32×32 조각 64 개 [64, 3·32·32] (조각 = 행 우선, 안은 채널·행·열) —
/// 조각 나누기 합성곱을 행렬곱으로 바꿔 NPU 에 다 올린 모델(입력 `patches`)이 받는 배치
pub fn preprocess_into(rgb: &[u8], w: u32, h: u32, patches: bool, out: &mut Vec<f32>) {
    let (w, h) = (w as usize, h as usize);
    let n = SIZE * SIZE;
    out.resize(3 * n, 0.0);
    let axis = |dst: usize, src: usize| -> (usize, usize, f32) {
        let f = ((dst as f32 + 0.5) * src as f32 / SIZE as f32 - 0.5).max(0.0);
        let a = (f as usize).min(src - 1);
        (a, (a + 1).min(src - 1), f - a as f32)
    };
    // 가로 위치·가중(열마다 한 번). 한 행의 가로 섞기를 먼저 채널별 배열로 만든 뒤 세로 섞기를 32 칸씩 이어서 쓴다
    // (곱·더하기 순서는 화소마다 하던 식과 같아 값이 비트까지 같다. 세로 섞기 고리는 컴파일러가 NEON 으로 묶음)
    let (mut ix0, mut ix1, mut wx0, mut wx1) = ([0usize; SIZE], [0usize; SIZE], [0f32; SIZE], [0f32; SIZE]);
    for x in 0..SIZE {
        let (a, b, f) = axis(x, w);
        (ix0[x], ix1[x], wx0[x], wx1[x]) = (a * 3, b * 3, 1.0 - f, f);
    }
    const K: f32 = 1.0 / 127.5;
    let (mut top, mut bot) = ([0f32; SIZE], [0f32; SIZE]);
    for y in 0..SIZE {
        let (y0, y1, fy) = axis(y, h);
        let (r0, r1) = (&rgb[y0 * w * 3..(y0 + 1) * w * 3], &rgb[y1 * w * 3..(y1 + 1) * w * 3]);
        let (wy0, wy1) = (1.0 - fy, fy);
        for c in 0..3 {
            for x in 0..SIZE {
                top[x] = r0[ix0[x] + c] as f32 * wx0[x] + r0[ix1[x] + c] as f32 * wx1[x];
                bot[x] = r1[ix0[x] + c] as f32 * wx0[x] + r1[ix1[x] + c] as f32 * wx1[x];
            }
            for px in 0..SIZE / 32 {
                let o = if patches { ((y / 32) * 8 + px) * 3072 + c * 1024 + (y % 32) * 32 } else { c * n + y * SIZE + px * 32 };
                let (d, t, b) = (&mut out[o..o + 32], &top[px * 32..px * 32 + 32], &bot[px * 32..px * 32 + 32]);
                for k in 0..32 {
                    d[k] = (t[k] * wy0 + b[k] * wy1) * K - 1.0;
                }
            }
        }
    }
}

/// 길이 1 로 맞춤(0 벡터는 그대로)
pub fn normalize(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        v.iter_mut().for_each(|x| *x /= n);
    }
}

/// 물체 번호 → 지금까지 계산한 사진 벡터의 합(이름 고르기용)
static SUMS: std::sync::Mutex<Option<std::collections::HashMap<u32, Vec<f32>>>> = std::sync::Mutex::new(None);

/// 물체 번호 → 그 물체 사진 벡터들의 평균 방향(길이 1) · 바뀐 물체 기록((순번, 물체 번호), 순번은 차례로 늘고 리셋해도 이어 감).
/// 계산 스레드가 채우고 물체 병합(maps::Memory::merge_pass)이 지난번 뒤에 바뀐 것만 가져간다
type Fresh = (std::collections::HashMap<u32, std::sync::Arc<[f32]>>, Vec<(u64, u32)>);
static MEANS: std::sync::Mutex<Option<Fresh>> = std::sync::Mutex::new(None);
/// 마지막 순번(바뀐 것이 없으면 잠그지 않고 끝내려고 따로 둠)
static GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// 순번 since 뒤에 평균 벡터가 바뀐 물체와 그 벡터(물체마다 하나, 나눠 쓰는 Arc). 반환: (지금 순번, 목록)
pub fn fresh_since(since: u64) -> (u64, Vec<(u32, std::sync::Arc<[f32]>)>) {
    if GEN.load(std::sync::atomic::Ordering::Acquire) == since {
        return (since, vec![]);
    }
    let g = MEANS.lock().unwrap();
    let now = GEN.load(std::sync::atomic::Ordering::Acquire);
    let Some((means, log)) = g.as_ref() else { return (now, vec![]) };
    let from = log.partition_point(|x| x.0 <= since);
    let mut ids: Vec<u32> = log[from..].iter().map(|x| x.1).collect();
    ids.sort_unstable();
    ids.dedup();
    (now, ids.into_iter().filter_map(|id| Some((id, means.get(&id)?.clone()))).collect())
}

/// SigLIP2 base patch32-256: 로짓 = SCALE · 코사인 (체크포인트의 logit_scale = e^4.717)
const SCALE: f32 = 111.83;
/// 이름 고르기의 로짓 배율 · 치우침: 사진 벡터가 RADIO 의 siglip2-g 머리면 SigLIP2-giant 체크포인트 값([`region`]), 아니면 SigLIP2 base 값
static LOGIT: std::sync::OnceLock<(f32, f32)> = std::sync::OnceLock::new();
fn scale() -> f32 {
    LOGIT.get().map_or(SCALE, |l| l.0)
}
fn bias() -> f32 {
    LOGIT.get().map_or(LOGIT_BIAS, |l| l.1)
}
/// 1 등 이름과 2 등 이름의 코사인 차가 이보다 작으면 이름을 붙이지 않는다. fr1_desk 물체 23 개(사람이 이름을 단 것)에서
/// 몫 0.15 만 쓸 때 맞은 이름 비율 0.52, 차 0.003 을 더하면 0.67(이름 붙은 물체 15 개)
pub const NAME_MARGIN: f32 = 0.003;

/// 구조물 낱말(가장 닮은 구조물 표 낱말이 이 넷 중 하나면 벽 · 바닥 · 천장 면)
pub const STRUCTURAL: [&str; 4] = ["floor", "wall", "ceiling", "baseboard"];
/// SigLIP2 의 글 · 사진 한 쌍 확률 p = sigmoid(SCALE · cos + LOGIT_BIAS) (체크포인트 logit_bias)
pub const LOGIT_BIAS: f32 = -16.766876;
/// 구조물로 보는 가장 낮은 p(docs/search_direct.md "구조물 판정용 최소 단어": 바닥 · 벽 조각 0.87 맞춤, 물체 59 개 중 0 개를 구조물로)
pub const STRUCT_MIN_P: f32 = 0.003;

/// 이름 목록과 그 글 벡터(`--vocab`): PC 에서 `sgview --encode-vocab` 로 한 번 만들어 둔 파일이라 글 인코더 없이 쓴다
static VOCAB: std::sync::OnceLock<(Vec<String>, Vec<f32>)> = std::sync::OnceLock::new();
/// 구조물 판정 표(`--structural`, 기본 vocab/structural.voc: floor wall ceiling baseboard object furniture window door)
static STRUCT_VOCAB: std::sync::OnceLock<(Vec<String>, Vec<f32>)> = std::sync::OnceLock::new();
/// 물체 번호 → 이름표 전체의 코사인(이름 고르기는 크기와 함께 [`name`] 에서)
static NAMES: std::sync::Mutex<Option<std::collections::HashMap<u32, std::sync::Arc<Vec<f32>>>>> = std::sync::Mutex::new(None);
/// 이름마다 흔한 크기(vocab/sizes.txt): 가장 긴 변 [lo, hi] m, 있으면 높이 / 가로 상한
static SIZES: std::sync::OnceLock<Vec<Option<Size>>> = std::sync::OnceLock::new();

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Size {
    pub lo: f32,
    pub hi: f32,
    /// 높이 / 가로(긴 변) 상한: 그릇 · 접시처럼 낮고 넓은 것
    pub flat: Option<f32>,
    /// 높이 / 가로(긴 변) 하한: 테이프 롤처럼 납작한 판일 수 없는 것
    pub tall: Option<f32>,
}

/// 크기가 맞지 않는 이름의 코사인 감점: SIZE_W × ln(벗어난 배율). 물체 사진은 크기를 모른다(머그를 위에서 보면 양동이 · 그릇,
/// 상자 앞면은 책 · 봉투 · 포스터): 잰 크기로 그런 이름을 밀어낸다. 수치는 docs/objects.md
pub const SIZE_W: f32 = 0.2;
/// 너무 작다는 감점의 상한(ln 배율, SIZE_W 를 곱하면 코사인 0.04)
pub const SIZE_LO_MAX: f32 = 0.2;
/// 모델 깊이는 물체를 작게 잰다(가장자리가 뒤로 번져 잘림, 재생에서 진짜의 약 0.8): 아래 끝은 이만큼 넉넉히
pub const SIZE_LO_SLACK: f32 = 1.25;

impl Size {
    /// 잰 상자 크기(m, x · y · z)에 대한 감점(ln 배율, 맞으면 0)
    pub fn penalty(&self, ext: &[f64; 3]) -> f32 {
        let mut d = 0.0;
        let r = ext[2] as f32 / (ext[0].max(ext[1]) as f32).max(1e-3);
        if let Some(f) = self.flat
            && r > f
        {
            d += (r / f).ln();
        }
        if let Some(t) = self.tall
            && r < t
        {
            d += (t / r.max(1e-3)).ln();
        }
        let mut e = ext.map(|x| x as f32);
        e.sort_by(f32::total_cmp);
        let l = e[2].max(1e-3);
        // 너무 작다는 감점은 SIZE_LO_MAX 까지: 손목 카메라는 큰 물체를 조각으로 자주 본다(키보드 조각 2–5 cm 가 keys · keypad 이던 것)
        if l < self.lo / SIZE_LO_SLACK {
            d += (self.lo / SIZE_LO_SLACK / l).ln().min(SIZE_LO_MAX);
        }
        if l > self.hi {
            d += (l / self.hi).ln();
        }
        d
    }
}

/// sizes.txt: `<이름> <긴 변 lo> <긴 변 hi> [h<높이/가로 상한] [h>높이/가로 하한]`(m), # 뒤는 주석. 이름표 차례로(없으면 None)
pub fn parse_sizes(text: &str, names: &[String]) -> Vec<Option<Size>> {
    let mut m = std::collections::HashMap::new();
    for l in text.lines().map(|l| l.split('#').next().unwrap_or("").trim()).filter(|l| !l.is_empty()) {
        let mut w: Vec<&str> = l.split_whitespace().collect();
        let (mut flat, mut tall) = (None, None);
        while let Some(x) = w.last().copied() {
            if let Some(v) = x.strip_prefix("h<").and_then(|x| x.parse::<f32>().ok()) {
                flat = Some(v);
            } else if let Some(v) = x.strip_prefix("h>").and_then(|x| x.parse::<f32>().ok()) {
                tall = Some(v);
            } else {
                break;
            }
            w.pop();
        }
        let mut v = vec![];
        while let Some(x) = w.last().and_then(|x| x.parse::<f32>().ok()) {
            v.insert(0, x);
            w.pop();
        }
        if v.len() >= 2 {
            m.insert(w.join(" "), Size { lo: v[0], hi: v[1], flat, tall });
        }
    }
    names.iter().map(|n| m.get(n).copied()).collect()
}

/// 이름마다 흔한 크기 파일(sizes.txt)을 읽어 둔다(없으면 크기 없이 사진만으로)
pub fn load_sizes(path: &Path) {
    let Some((names, _)) = VOCAB.get() else { return };
    let s = std::fs::read_to_string(path).map(|t| parse_sizes(&t, names)).unwrap_or_default();
    let _ = SIZES.set(s);
}
/// 물체 번호 → 구조물 낱말(벽 · 바닥 · 천장 면이면)
static STRUCTS: std::sync::Mutex<Option<std::collections::HashMap<u32, &'static str>>> = std::sync::Mutex::new(None);

/// 글 벡터 파일(첫 줄 `SGVOC 1 <n> <차원>`, 이름 n 줄, 이어서 f32 n·차원 개): (이름, 벡터)
fn read_voc(path: &str, opt: &str) -> (Vec<String>, Vec<f32>) {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{opt} {path}: {e}"));
    let mut pos = 0;
    let mut line = || {
        let end = pos + b[pos..].iter().position(|c| *c == b'\n').unwrap_or_else(|| panic!("{opt} {path}: 글 벡터 파일이 아님"));
        let s = std::str::from_utf8(&b[pos..end]).unwrap_or_else(|_| panic!("{opt} {path}: 글 벡터 파일이 아님")).to_string();
        pos = end + 1;
        s
    };
    let head = line();
    let h: Vec<&str> = head.split(' ').collect();
    assert!(h.len() == 4 && h[0] == "SGVOC" && h[1] == "1", "{opt} {path}: 글 벡터 파일이 아님");
    let (n, dim): (usize, usize) = (h[2].parse().unwrap_or_else(|_| panic!("{opt} {path}: 글 벡터 파일이 아님")), h[3].parse().unwrap_or_else(|_| panic!("{opt} {path}: 글 벡터 파일이 아님")));
    let names: Vec<String> = (0..n).map(|_| line()).collect();
    assert_eq!(b.len(), pos + n * dim * 4, "{opt} {path}: 벡터 수가 이름 수와 다름");
    (names, b[pos..].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// 지도 이름표용 이름 목록(`--vocab`)을 읽어 둔다. 이름 목록을 돌려준다
pub fn load_vocab(path: &str) -> Vec<String> {
    let (names, v) = read_voc(path, "--vocab");
    let _ = VOCAB.set((names.clone(), v));
    renamed();
    names
}

/// 구조물 판정 표(`--structural`)를 읽어 둔다
pub fn load_structural(path: &str) {
    let _ = STRUCT_VOCAB.set(read_voc(path, "--structural"));
    renamed();
}

/// 표를 읽기 전에 벡터가 들어온 물체(지난 실행에서 이어받은 기억)도 이름 · 구조물 판정을 다시 고른다
fn renamed() {
    let means: Vec<(u32, std::sync::Arc<[f32]>)> = MEANS.lock().unwrap().as_ref().map_or(vec![], |(m, _)| m.iter().map(|(id, v)| (*id, v.clone())).collect());
    for (id, mean) in means {
        name_and_structure(id, &mean);
    }
}

/// 구조물 판정: 표에서 가장 닮은 낱말이 STRUCTURAL 중 하나이고 p ≥ STRUCT_MIN_P 이면 그 낱말
fn look_structure(names: &[String], vecs: &[f32], e: &[f32]) -> Option<&'static str> {
    let (i, c) = cosines(vecs, e).into_iter().enumerate().max_by(|a, b| a.1.total_cmp(&b.1))?;
    let p = 1.0 / (1.0 + (-(scale() * c + bias())).exp());
    STRUCTURAL.iter().find(|s| **s == names[i]).copied().filter(|_| p >= STRUCT_MIN_P)
}

/// 그 물체가 벽 · 바닥 · 천장 면이면 그 낱말(`--structural` 표, 사진 벡터 평균으로 판정). 표가 없거나 벡터 계산 전이면 None
pub fn structure(id: u32) -> Option<&'static str> {
    common::prof::lock(&STRUCTS, common::prof::W::LockEmbed).as_ref()?.get(&id).copied()
}

/// 이름마다 사진 코사인(글 벡터 차원 = 사진 벡터 차원)
fn cosines(vecs: &[f32], e: &[f32]) -> Vec<f32> {
    vecs.chunks(e.len().max(1)).map(|t| t.iter().zip(e).map(|(a, b)| a * b).sum::<f32>()).collect()
}

/// 가장 닮은 이름과 그 몫: 코사인에서 크기 감점(SIZE_W × ln 배율, sizes 가 있고 ext 가 주어질 때)을 뺀 값으로 고르고, 몫은 이름 전체에 대한
/// softmax(SCALE · 그 값). 1 등과 2 등의 차가 NAME_MARGIN 보다 작으면(두 이름 사이에서 갈팡질팡) 몫을 0 으로
fn pick_name(names: &[String], cos: &[f32], sizes: &[Option<Size>], ext: Option<&[f64; 3]>) -> Option<(String, f32)> {
    let l: Vec<f32> = cos
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let pen = match (ext, sizes.get(i).copied().flatten()) {
                (Some(e), Some(s)) => SIZE_W * s.penalty(e),
                _ => 0.0,
            };
            scale() * (c - pen)
        })
        .collect();
    let (i, m) = l.iter().cloned().enumerate().max_by(|a, b| a.1.total_cmp(&b.1))?;
    let second = l.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, x)| *x).fold(f32::NEG_INFINITY, f32::max);
    let z: f32 = l.iter().map(|x| (x - m).exp()).sum();
    let share = if (m - second) / scale() >= NAME_MARGIN { 1.0 / z } else { 0.0 };
    Some((names[i].clone(), share))
}

/// 사진 벡터(길이 1)가 가장 닮은 이름과 그 몫(크기 없이)
#[cfg_attr(not(test), allow(dead_code))]
fn look_name(names: &[String], vecs: &[f32], e: &[f32]) -> Option<(String, f32)> {
    pick_name(names, &cosines(vecs, e), &[], None)
}

/// 이름 굳히기: 사진 벡터 LOCK_VIEWS 장 이상으로 몫 LOCK_P 이상인 이름이 나오면 그 이름으로 굳힌다(다시 볼 때마다 이름이 바뀌지 않게).
/// 몫 0.6 · 3 장에서 굳히면 틀린 이름(그릇 → cardboard 0.75, 시리얼 상자 → ruler 0.69)도 굳어 desk 이름이 9/9 → 4/9 로 떨어졌다.
/// 사진 인코더 길만: `--embed radio` 는 키프레임마다 마스크 벡터가 하나씩 쌓여 처음 몇 장면의 작은 조각(작은 크기 → bottle cap)이 굳었다
/// (관문 desk 정답 깊이 굳힘 7/10 · 안 굳힘 10/10). 그 길은 모든 마스크의 평균이 이미 흔들리지 않는다
pub const LOCK_P: f32 = 0.9;
pub const LOCK_VIEWS: u32 = 5;
/// 물체 번호 → 굳힌 이름과 몫
static LOCKED: std::sync::Mutex<Option<std::collections::HashMap<u32, (String, f32)>>> = std::sync::Mutex::new(None);

/// 그 물체의 이름(가장 닮은 이름, 몫): 사진 코사인 − 잰 크기(ext, 세 변 m)에 맞지 않는 이름의 감점. 굳힌 이름이 있으면 그것.
/// `--vocab` 이 없거나 벡터 계산 전이면 None
pub fn name(id: u32, ext: &[f64; 3]) -> Option<(String, f32)> {
    if let Some(l) = LOCKED.lock().unwrap().as_ref().and_then(|m| m.get(&id).cloned()) {
        return Some(l);
    }
    let (names, _) = VOCAB.get()?;
    let cos = common::prof::lock(&NAMES, common::prof::W::LockEmbed).as_ref()?.get(&id).cloned()?; // 기준 없이 가장 닮은 이름을 늘 붙임(사용자 결정 26-11-15)
    let n = pick_name(names, &cos, SIZES.get().map_or(&[], |v| v.as_slice()), Some(ext))?;
    let views = NCOUNT.lock().unwrap().as_ref().and_then(|c| c.get(&id).copied()).unwrap_or(0);
    if n.1 >= LOCK_P && views >= LOCK_VIEWS && !radio() {
        LOCKED.lock().unwrap().get_or_insert_with(Default::default).insert(id, n.clone());
    }
    Some(n)
}
#[cfg_attr(not(any(feature = "onnx", feature = "dxrt")), allow(dead_code))]
/// 벡터 하나를 그 물체에 더함(weight: 그 사진의 화소 수 — 크게 · 온전히 본 사진일수록 이름에 크게, 반쯤 본 작은 사진은 작게).
/// 돌려줌: 지금까지 사진 벡터의 가중 평균 방향(길이 1, 검색 줄 · 이름 · 구조물 판정이 쓰는 벡터)
fn put(id: u32, v: Vec<f32>, weight: f32) -> Vec<f32> {
    // 이름은 그 물체의 사진 벡터를 모두 더한 평균 방향으로(사진 한 장의 흔들림·어두움에 덜 휘둘림)
    let mean = {
        let mut sums = SUMS.lock().unwrap();
        let s = sums.get_or_insert_with(Default::default).entry(id).or_insert_with(|| vec![0.0; v.len()]);
        s.iter_mut().zip(&v).for_each(|(a, b)| *a += weight * b);
        *NCOUNT.lock().unwrap().get_or_insert_with(Default::default).entry(id).or_insert(0) += 1;
        let mut m = s.clone();
        normalize(&mut m);
        m
    };
    publish(id, &mean);
    mean
}

/// 물체 병합(maps::Memory::absorb): 흡수된 물체(drop)의 사진 벡터 합을 남는 물체(keep)에 더해 이름 · 구조물 · 평균을 다시 고른다
/// (반씩 따로 잡혔다가 합쳐진 물체가 양쪽에서 본 사진 모두로 이름을 받음). 남는 물체의 검색 줄 파일은 병합 뒤 다시 계산하는 사진에서 새로 씀
pub fn merge_ids(keep: u32, drop: u32) {
    let mean = {
        let mut g = SUMS.lock().unwrap();
        let Some(sums) = g.as_mut() else { return };
        let Some(d) = sums.remove(&drop) else { return };
        let s = sums.entry(keep).or_insert_with(|| vec![0.0; d.len()]);
        s.iter_mut().zip(&d).for_each(|(a, b)| *a += b);
        let mut m = s.clone();
        normalize(&mut m);
        m
    };
    if let Some(c) = NCOUNT.lock().unwrap().as_mut() {
        let n = c.remove(&drop).unwrap_or(0);
        *c.entry(keep).or_insert(0) += n;
    }
    if let Some(m) = common::prof::lock(&NAMES, common::prof::W::LockEmbed).as_mut() {
        m.remove(&drop);
    }
    if let Some(m) = LOCKED.lock().unwrap().as_mut() {
        m.remove(&drop);
    }
    if let Some(m) = common::prof::lock(&STRUCTS, common::prof::W::LockEmbed).as_mut() {
        m.remove(&drop);
    }
    publish(keep, &mean);
}

/// 지난 실행 기억의 사진 벡터(평균 방향 mean, 쌓인 무게 w)를 그 물체에 들인다(재시작 뒤 이름 · 검색 · 옮겨짐 잇기가 이어짐)
/// 지난 실행에서 굳힌 이름(locked)도 그대로 굳힌다
pub fn restore(id: u32, mean: &[f32], w: f32, locked: Option<(String, f32)>) {
    let s: Vec<f32> = mean.iter().map(|x| x * w.max(1.0)).collect();
    SUMS.lock().unwrap().get_or_insert_with(Default::default).insert(id, s);
    if let Some(l) = locked.filter(|_| !radio()) {
        LOCKED.lock().unwrap().get_or_insert_with(Default::default).insert(id, l);
    }
    publish(id, mean);
}

/// 화면에 낸 이름 바뀜 기록(ONDEVICE_NAME_DEBUG 끝 줄 `namechg`): 물체 → (낸 이름들(마지막이 지금), 바뀐 횟수, 앞에 낸 이름으로 되돌아간 횟수, 처음 · 마지막 시각)
type Shown = (Vec<String>, u32, u32, f64, f64);
static SHOWN: std::sync::Mutex<Option<std::collections::HashMap<u32, Shown>>> = std::sync::Mutex::new(None);

/// 화면(view.json)에 그 물체 이름을 냄
pub fn note_shown(id: u32, name: &str, t: f64) {
    let mut g = SHOWN.lock().unwrap();
    let e = g.get_or_insert_with(Default::default).entry(id).or_insert_with(|| (vec![name.to_string()], 0, 0, t, t));
    if e.0.last().is_some_and(|l| l != name) {
        e.1 += 1;
        if e.0.iter().any(|x| x == name) {
            e.2 += 1;
        }
        e.0.push(name.to_string());
    }
    e.4 = t;
}

/// 물체마다 (번호, 이름 바뀐 횟수, 되돌아간 횟수, 화면에 있은 시간 s)
pub fn shown_changes() -> Vec<(u32, u32, u32, f64)> {
    let mut v: Vec<(u32, u32, u32, f64)> = SHOWN.lock().unwrap().as_ref().map_or(vec![], |m| m.iter().map(|(id, e)| (*id, e.1, e.2, e.4 - e.3)).collect());
    v.sort_unstable_by_key(|x| x.0);
    v
}

/// 굳힌 이름이 있나(view.json `name_locked`)
pub fn locked(id: u32) -> bool {
    LOCKED.lock().unwrap().as_ref().is_some_and(|m| m.contains_key(&id))
}

/// 그 물체 사진 벡터 합의 길이(쌓인 무게): view.json 에 남겨 재시작 때 [`restore`] 로 되돌림
pub fn weight(id: u32) -> Option<f32> {
    SUMS.lock().unwrap().as_ref()?.get(&id).map(|s| s.iter().map(|x| x * x).sum::<f32>().sqrt())
}

/// 평균 방향이 바뀐 물체: 이름 · 구조물 판정을 다시 고르고, 병합이 가져갈 평균 · 바뀐 기록에 남김
fn publish(id: u32, mean: &[f32]) {
    name_and_structure(id, mean);
    // 병합도 같은 평균 방향을 본다(한 장의 흔들림에 덜 휘둘림)
    let mut g = common::prof::lock(&MEANS, common::prof::W::LockEmbed);
    let (means, log) = g.get_or_insert_with(Default::default);
    means.insert(id, mean.into());
    let s = GEN.load(std::sync::atomic::Ordering::Acquire) + 1; // 리셋해도 이어 감(기억이 가진 순번이 거꾸로 가지 않게)
    log.push((s, id));
    GEN.store(s, std::sync::atomic::Ordering::Release);
}

/// 평균 방향으로 이름표 코사인 · 구조물 판정을 다시 고른다
fn name_and_structure(id: u32, mean: &[f32]) {
    // 표와 폭이 다른 벡터(다른 모델로 만든 지난 기억)는 이름 · 구조물을 고르지 않음
    if let Some((_, vecs)) = VOCAB.get().filter(|(n, v)| v.len() == n.len() * mean.len()) {
        let c = std::sync::Arc::new(cosines(vecs, mean));
        common::prof::lock(&NAMES, common::prof::W::LockEmbed).get_or_insert_with(Default::default).insert(id, c);
    }
    if let Some((names, vecs)) = STRUCT_VOCAB.get().filter(|(n, v)| v.len() == n.len() * mean.len()) {
        let mut g = common::prof::lock(&STRUCTS, common::prof::W::LockEmbed);
        let m = g.get_or_insert_with(Default::default);
        match look_structure(names, vecs, mean) {
            Some(s) => m.insert(id, s),
            None => m.remove(&id),
        };
    }
}

/// 리셋: 물체 id 가 처음부터 다시 쓰이므로 id 별 이름·벡터 합을 비운다
pub fn clear() {
    *SUMS.lock().unwrap() = None;
    *MEANS.lock().unwrap() = None;
    *NAMES.lock().unwrap() = None;
    *STRUCTS.lock().unwrap() = None;
    *NCOUNT.lock().unwrap() = None;
    *LOCKED.lock().unwrap() = None;
}

/// 이름 고르기 확인(ONDEVICE_NAME_DEBUG): 그 물체의 평균 벡터에서 상위 4 이름 · 코사인 · 사진 수
pub fn debug_name(id: u32) {
    let Some((names, vecs)) = VOCAB.get() else { return };
    let Some(mut m) = SUMS.lock().unwrap().as_ref().and_then(|s| s.get(&id).cloned()) else { return };
    let n = NCOUNT.lock().unwrap().as_ref().and_then(|c| c.get(&id).cloned()).unwrap_or(0);
    normalize(&mut m);
    let mut l: Vec<(f32, &str)> = vecs.chunks(m.len().max(1)).zip(names).map(|(t, nm)| (t.iter().zip(&m).map(|(a, b)| a * b).sum::<f32>(), nm.as_str())).collect();
    l.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!("namedbg O{id} n{n} top {}", l.iter().take(10).map(|(c, nm)| format!("{nm}:{c:.4}")).collect::<Vec<_>>().join(" "));
}
static NCOUNT: std::sync::Mutex<Option<std::collections::HashMap<u32, u32>>> = std::sync::Mutex::new(None);

/// 벡터 파일 경로(기억 폴더 기준 상대 경로)
pub fn rel_path(id: u32) -> String {
    format!("objects/O{id}_emb.bin")
}

/// 사진 벡터를 분할 RADIO 의 siglip2-g 머리에서 받는 실행인가(`--embed radio`): 사진 인코더 없이 [`add`] 가 마스크마다 벡터를 넣는다
static RADIO: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn radio() -> bool {
    RADIO.load(std::sync::atomic::Ordering::Relaxed)
}

/// 마스크 하나의 사진 벡터(길이 1, [`region::Map::pool`])를 그 물체에 더한다(weight = 마스크 화소 수)
pub fn add(id: u32, v: &[f32], weight: f32) {
    put(id, v.to_vec(), weight);
}

/// 지난번 뒤에 평균 방향이 바뀐 물체의 검색 줄 파일(`objects/O<id>_emb.bin`)을 쓴다(`--embed radio`: 기록 회차마다)
pub fn write_fresh(dir: &Path) {
    static WRITTEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let (g, fresh) = fresh_since(WRITTEN.load(std::sync::atomic::Ordering::Relaxed));
    WRITTEN.store(g, std::sync::atomic::Ordering::Relaxed);
    for (id, mean) in fresh {
        let path = dir.join(rel_path(id));
        let bytes: Vec<u8> = mean.iter().flat_map(|x| x.to_le_bytes()).collect();
        if crate::out::memory_only() {
            crate::out::publish(&path, bytes);
        } else {
            let tmp = path.with_extension("bin.tmp");
            if std::fs::write(&tmp, &bytes).is_ok() && std::fs::rename(&tmp, &path).is_ok() {
                crate::out::publish(&path, bytes);
            }
        }
    }
}

/// 마스크 → SigLIP2-giant 사진 벡터: C-RADIOv4 의 `siglip2-g` 패치 머리 출력(선생 SigLIP2-g 사진 탑의 마지막 토큰 자리)에
/// 선생의 풀링 머리(SigLIP MAP 머리: 탐침 질의 하나의 16 머리 주의 → 출력 투영 → LN · MLP 잔차)를 마스크가 덮은 패치만 보고 돌린다.
/// 공식 영(0)샷(RADIO README)은 사진 전체의 siglip2-g 요약을 글 벡터와 코사인으로 견준다: 같은 풀링을 마스크 안 토큰에 한정한 것.
/// 탐침이 하나라 키 투영은 머리마다 벡터 하나로 접힌다(로짓 = (W_kᵀ q_h) · x / √96), 값 투영은 가중 평균 뒤에 한 번
pub mod region {
    /// 사진 탑 폭 · 머리 수 · MLP 폭
    pub const D: usize = 1536;
    const NH: usize = 16;
    const HD: usize = D / NH;
    const FF: usize = 6144;

    pub struct Map {
        /// 머리마다 접힌 키 벡터 [NH][D]
        kq: Vec<f32>,
        wv: Vec<f32>,
        bv: Vec<f32>,
        wo: Vec<f32>,
        bo: Vec<f32>,
        lnw: Vec<f32>,
        lnb: Vec<f32>,
        w1: Vec<f32>,
        b1: Vec<f32>,
        w2: Vec<f32>,
        b2: Vec<f32>,
    }

    static MAP: std::sync::OnceLock<Map> = std::sync::OnceLock::new();
    /// 같은 머리의 GPU 판(gpu/cuda/sigpool.cu)
    #[cfg(target_arch = "x86_64")]
    static GPU: std::sync::OnceLock<std::sync::Mutex<gpu::sigpool::SigPool>> = std::sync::OnceLock::new();

    /// GPU 로: x = 장치 패치 특징 [np][D](`gpu::vit::Vit::head_dev`) → 마스크마다 사진 벡터(길이 1, [`Map::pool`] 과 같은 값). GPU 판이 없으면 None
    #[cfg(target_arch = "x86_64")]
    pub fn pool_dev(x: *const f32, np: usize, covers: &[Vec<(usize, f32)>]) -> Option<Vec<Option<Vec<f32>>>> {
        let mut g = GPU.get()?.lock().unwrap();
        match g.run(x, np, covers) {
            Ok(v) => Some(v.into_iter().map(|o| o.map(|mut v| {
                super::normalize(&mut v);
                v
            })).collect()),
            Err(e) => {
                common::info!("{e}");
                None
            }
        }
    }

    pub fn get() -> Option<&'static Map> {
        MAP.get()
    }

    /// 행렬 [o][i] · x
    fn mv(w: &[f32], b: &[f32], x: &[f32]) -> Vec<f32> {
        w.chunks_exact(x.len()).zip(b).map(|(r, b)| r.iter().zip(x).map(|(a, c)| a * c).sum::<f32>() + b).collect()
    }

    /// 풀링 머리 가중치(SigLIP2-giant `vision_model.head.*` 와 `logit_scale` · `logit_bias`, F32 safetensors)를 싣고 이름 고르기 로짓을 그 모델 값으로
    #[cfg(target_arch = "x86_64")]
    pub fn load(path: &std::path::Path) -> Result<(), String> {
        let mut t: std::collections::HashMap<String, Vec<f32>> = Default::default();
        infer::read_safetensors(path, |k, v| {
            if let Some(k) = k.strip_prefix("vision_model.head.").or(Some(k).filter(|k| k.starts_with("logit_"))) {
                t.insert(k.to_string(), v.to_vec());
            }
        })?;
        let (m, (ls, lb)) = Map::build(t).map_err(|e| format!("{}: {e}", path.display()))?;
        // 같은 머리를 GPU 에도(장면마다 RADIO 출력을 장치에서 바로 풀링). 못 올리면 CPU 로
        let w = gpu::sigpool::Weights { kq: &m.kq, wv: &m.wv, bv: &m.bv, wo: &m.wo, bo: &m.bo, lnw: &m.lnw, lnb: &m.lnb, w1: &m.w1, b1: &m.b1, w2: &m.w2, b2: &m.b2 };
        match gpu::sigpool::SigPool::new(&w) {
            Ok(g) => {
                let _ = GPU.set(std::sync::Mutex::new(g));
            }
            Err(e) => common::info!("이름 벡터 풀링 CPU 로: {e}"),
        }
        let _ = super::LOGIT.set((ls.exp(), lb));
        let _ = MAP.set(m);
        super::RADIO.store(true, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    impl Map {
        /// 이름 → 값(머리 접두어를 뗀 이름: probe, attention.in_proj_weight, …, logit_scale, logit_bias) → 머리와 (logit_scale(로그), logit_bias)
        pub fn build(mut t: std::collections::HashMap<String, Vec<f32>>) -> Result<(Map, (f32, f32)), String> {
            let mut g = |k: &str| t.remove(k).ok_or_else(|| format!("{k} 없음"));
            let (probe, inw, inb) = (g("probe")?, g("attention.in_proj_weight")?, g("attention.in_proj_bias")?);
            if probe.len() != D || inw.len() != 3 * D * D {
                return Err(format!("폭이 {D} 가 아님"));
            }
            // q = W_q · 탐침 + b_q, 머리 h 의 접힌 키 = W_k[h 줄]ᵀ q_h / √HD (키 치우침은 토큰마다 같아 소프트맥스에서 빠짐)
            let q = mv(&inw[..D * D], &inb[..D], &probe);
            let wk = &inw[D * D..2 * D * D];
            let mut kq = vec![0f32; NH * D];
            let s = 1.0 / (HD as f32).sqrt();
            for h in 0..NH {
                for r in 0..HD {
                    let (qq, row) = (q[h * HD + r] * s, &wk[(h * HD + r) * D..(h * HD + r + 1) * D]);
                    for (o, w) in kq[h * D..(h + 1) * D].iter_mut().zip(row) {
                        *o += qq * w;
                    }
                }
            }
            let m = Map {
                kq,
                wv: inw[2 * D * D..].to_vec(),
                bv: inb[2 * D..].to_vec(),
                wo: g("attention.out_proj.weight")?,
                bo: g("attention.out_proj.bias")?,
                lnw: g("layernorm.weight")?,
                lnb: g("layernorm.bias")?,
                w1: g("mlp.fc1.weight")?,
                b1: g("mlp.fc1.bias")?,
                w2: g("mlp.fc2.weight")?,
                b2: g("mlp.fc2.bias")?,
            };
            if m.w1.len() != FF * D || m.w2.len() != D * FF {
                return Err(format!("MLP 폭이 {FF} 가 아님"));
            }
            Ok((m, (g("logit_scale")?[0], g("logit_bias")?[0])))
        }

        /// 모든 패치의 머리마다 로짓 [n][NH] (feat = [n][D], 장면마다 한 번)
        pub fn logits(&self, feat: &[f32]) -> Vec<f32> {
            use rayon::prelude::*;
            let mut l = vec![0f32; feat.len() / D * NH];
            l.par_chunks_mut(NH).zip(feat.par_chunks(D)).for_each(|(o, x)| {
                for (h, o) in o.iter_mut().enumerate() {
                    *o = self.kq[h * D..(h + 1) * D].iter().zip(x).map(|(a, b)| a * b).sum();
                }
            });
            l
        }

        /// 마스크가 덮은 패치(패치 번호, 덮인 몫) → 사진 벡터(길이 1). 덮인 몫은 주의 무게에 곱한다. 덮인 패치가 없으면 None
        pub fn pool(&self, feat: &[f32], logits: &[f32], cover: &[(usize, f32)]) -> Option<Vec<f32>> {
            self.pool_many(feat, logits, &[cover.to_vec()]).pop().flatten()
        }

        /// 마스크 여럿을 한꺼번에([`Map::pool`] 과 같은 값): 마스크마다 머리별 가중 평균을 낸 뒤, 값 투영 · 출력 투영 · MLP 는
        /// 가중치 줄마다 모든 마스크에 곱한다(가중치 약 60 MB 를 마스크마다 다시 읽지 않음)
        pub fn pool_many(&self, feat: &[f32], logits: &[f32], covers: &[Vec<(usize, f32)>]) -> Vec<Option<Vec<f32>>> {
            use rayon::prelude::*;
            // 마스크마다 머리별 가중 평균 [NH][D]
            let means: Vec<Option<Vec<f32>>> = covers
                .par_iter()
                .map(|cover| {
                    if cover.is_empty() {
                        return None;
                    }
                    let mut xs = vec![0f32; NH * D];
                    for h in 0..NH {
                        let m = cover.iter().map(|&(p, _)| logits[p * NH + h]).fold(f32::NEG_INFINITY, f32::max);
                        let x = &mut xs[h * D..(h + 1) * D];
                        let mut z = 0.0;
                        for &(p, f) in cover {
                            let a = f * (logits[p * NH + h] - m).exp();
                            z += a;
                            for (o, v) in x.iter_mut().zip(&feat[p * D..(p + 1) * D]) {
                                *o += a * v;
                            }
                        }
                        if z <= 0.0 {
                            return None;
                        }
                        x.iter_mut().for_each(|v| *v /= z);
                    }
                    Some(xs)
                })
                .collect();
            let live: Vec<usize> = (0..covers.len()).filter(|&i| means[i].is_some()).collect();
            if live.is_empty() {
                return vec![None; covers.len()];
            }
            let xs: Vec<&[f32]> = live.iter().map(|&i| means[i].as_deref().unwrap()).collect();
            // 머리 h 의 값 = W_v[h 줄] · 머리 h 가중 평균 + b_v (줄 r 은 머리 r / HD)
            let att = rows(&self.wv, &self.bv, D, |m, r| &xs[m][(r / HD) * D..(r / HD + 1) * D], xs.len());
            let o = rows(&self.wo, &self.bo, D, |m, _| &att[m], att.len());
            // LN(eps 1e-6) → fc1 → GELU(tanh) → fc2, 잔차
            let n: Vec<Vec<f32>> = o
                .iter()
                .map(|o| {
                    let mu = o.iter().sum::<f32>() / D as f32;
                    let var = o.iter().map(|x| (x - mu) * (x - mu)).sum::<f32>() / D as f32;
                    let r = 1.0 / (var + 1e-6).sqrt();
                    o.iter().zip(&self.lnw).zip(&self.lnb).map(|((x, w), b)| (x - mu) * r * w + b).collect()
                })
                .collect();
            let mut hdn = rows(&self.w1, &self.b1, D, |m, _| &n[m], n.len());
            hdn.iter_mut().flatten().for_each(|x| *x = 0.5 * *x * (1.0 + (0.797_884_6 * (*x + 0.044715 * *x * *x * *x)).tanh()));
            let y = rows(&self.w2, &self.b2, FF, |m, _| &hdn[m], hdn.len());
            let mut out = vec![None; covers.len()];
            for (k, &i) in live.iter().enumerate() {
                let mut v: Vec<f32> = o[k].iter().zip(&y[k]).map(|(a, b)| a + b).collect();
                super::normalize(&mut v);
                out[i] = Some(v);
            }
            out
        }
    }

    /// 행렬 w [줄][폭] 의 줄 r 마다 입력 m 개(x(m, r), 길이 폭)와 내적 + b[r] → 입력마다 [줄 수]. 줄 묶음을 일꾼에 나눠 줄을 한 번만 읽는다
    fn rows<'a>(w: &[f32], b: &[f32], width: usize, x: impl Fn(usize, usize) -> &'a [f32] + Sync, n: usize) -> Vec<Vec<f32>> {
        use rayon::prelude::*;
        let nr = b.len();
        const BLK: usize = 32;
        let cols: Vec<Vec<f32>> = (0..nr.div_ceil(BLK))
            .into_par_iter()
            .map(|c| {
                let (r0, r1) = (c * BLK, ((c + 1) * BLK).min(nr));
                let mut out = vec![0f32; (r1 - r0) * n];
                for r in r0..r1 {
                    let row = &w[r * width..(r + 1) * width];
                    for m in 0..n {
                        out[(r - r0) * n + m] = row.iter().zip(x(m, r)).map(|(a, c)| a * c).sum::<f32>() + b[r];
                    }
                }
                out
            })
            .collect();
        let mut res = vec![vec![0f32; nr]; n];
        for (c, blk) in cols.iter().enumerate() {
            for (k, v) in blk.iter().enumerate() {
                res[k % n][c * BLK + k / n] = *v;
            }
        }
        res
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn rnd(seed: &mut u64, n: usize, a: f32) -> Vec<f32> {
            (0..n)
                .map(|_| {
                    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (((*seed >> 40) as f32) / (1u64 << 24) as f32 - 0.5) * 2.0 * a
                })
                .collect()
        }

        fn weights(seed: &mut u64) -> std::collections::HashMap<String, Vec<f32>> {
            let s = 1.0 / (D as f32).sqrt();
            [
                ("probe", D, 1.0),
                ("attention.in_proj_weight", 3 * D * D, s),
                ("attention.in_proj_bias", 3 * D, 0.1),
                ("attention.out_proj.weight", D * D, s),
                ("attention.out_proj.bias", D, 0.1),
                ("layernorm.weight", D, 1.0),
                ("layernorm.bias", D, 0.1),
                ("mlp.fc1.weight", FF * D, s),
                ("mlp.fc1.bias", FF, 0.1),
                ("mlp.fc2.weight", D * FF, 1.0 / (FF as f32).sqrt()),
                ("mlp.fc2.bias", D, 0.1),
                ("logit_scale", 1, 1.0),
                ("logit_bias", 1, 1.0),
            ]
            .into_iter()
            .map(|(k, n, a)| (k.to_string(), rnd(seed, n, a)))
            .collect()
        }

        /// 공식 MAP 머리(nn.MultiheadAttention: 질의 = 탐침, 키 · 값 = 고른 토큰, 머리 16) 그대로 계산
        fn reference(w: &std::collections::HashMap<String, Vec<f32>>, x: &[f32], pick: &[usize]) -> Vec<f32> {
            let (inw, inb) = (&w["attention.in_proj_weight"], &w["attention.in_proj_bias"]);
            let q = mv(&inw[..D * D], &inb[..D], &w["probe"]);
            let ks: Vec<Vec<f32>> = pick.iter().map(|&p| mv(&inw[D * D..2 * D * D], &inb[D..2 * D], &x[p * D..(p + 1) * D])).collect();
            let vs: Vec<Vec<f32>> = pick.iter().map(|&p| mv(&inw[2 * D * D..], &inb[2 * D..], &x[p * D..(p + 1) * D])).collect();
            let mut att = vec![0f32; D];
            for h in 0..NH {
                let r = h * HD..(h + 1) * HD;
                let l: Vec<f32> = ks.iter().map(|k| q[r.clone()].iter().zip(&k[r.clone()]).map(|(a, b)| a * b).sum::<f32>() / (HD as f32).sqrt()).collect();
                let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = l.iter().map(|x| (x - m).exp()).collect();
                let z: f32 = e.iter().sum();
                for (a, v) in e.iter().zip(&vs) {
                    for i in r.clone() {
                        att[i] += a / z * v[i];
                    }
                }
            }
            let o = mv(&w["attention.out_proj.weight"], &w["attention.out_proj.bias"], &att);
            let mu = o.iter().sum::<f32>() / D as f32;
            let var = o.iter().map(|x| (x - mu) * (x - mu)).sum::<f32>() / D as f32;
            let n: Vec<f32> = o.iter().zip(&w["layernorm.weight"]).zip(&w["layernorm.bias"]).map(|((x, g), b)| (x - mu) / (var + 1e-6).sqrt() * g + b).collect();
            let hd: Vec<f32> = mv(&w["mlp.fc1.weight"], &w["mlp.fc1.bias"], &n).into_iter().map(|x| 0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh())).collect();
            let y = mv(&w["mlp.fc2.weight"], &w["mlp.fc2.bias"], &hd);
            let mut out: Vec<f32> = o.iter().zip(&y).map(|(a, b)| a + b).collect();
            super::super::normalize(&mut out);
            out
        }

        /// 접은 키 · 가중 평균 뒤 값 투영이 공식 MAP 머리(마스크 안 토큰만)와 같은 벡터를 냄, 덮인 몫 0 인 패치는 없는 것과 같음
        #[test]
        fn pool_matches_official_head() {
            let mut seed = 7u64;
            let w = weights(&mut seed);
            let (m, _) = Map::build(w.clone()).unwrap();
            let n = 64;
            let x = rnd(&mut seed, n * D, 1.0);
            let l = m.logits(&x);
            let pick: Vec<usize> = (0..n).filter(|i| i % 3 != 1).collect();
            let got = m.pool(&x, &l, &pick.iter().map(|&p| (p, 1.0)).collect::<Vec<_>>()).unwrap();
            let want = reference(&w, &x, &pick);
            let cos: f32 = got.iter().zip(&want).map(|(a, b)| a * b).sum();
            assert!(cos > 0.99999, "코사인 {cos}");
            assert!(m.pool(&x, &l, &[]).is_none());
            // 여럿 한꺼번에 = 하나씩(빈 마스크는 None)
            let cvs = vec![pick.iter().map(|&p| (p, 1.0)).collect::<Vec<_>>(), vec![], vec![(3, 0.5), (9, 1.0)]];
            let many = m.pool_many(&x, &l, &cvs);
            assert!(many[1].is_none());
            for k in [0, 2] {
                let one = m.pool(&x, &l, &cvs[k]).unwrap();
                let c: f32 = one.iter().zip(many[k].as_ref().unwrap()).map(|(a, b)| a * b).sum();
                assert!(c > 0.99999, "{k}: {c}");
            }
        }

        /// 물체 하나 풀링 CPU 시간(패치 400 개 ≈ 사진 1/13): cargo test --release -- --ignored --nocapture pool_time
        #[test]
        #[ignore]
        fn pool_time() {
            let mut seed = 3u64;
            let (m, _) = Map::build(weights(&mut seed)).unwrap();
            let x = rnd(&mut seed, 72 * 72 * D, 1.0);
            let t = std::time::Instant::now();
            let l = m.logits(&x);
            let ml = t.elapsed().as_secs_f64() * 1e3;
            let cv: Vec<(usize, f32)> = (0..400).map(|i| (i * 7, 1.0)).collect();
            let t = std::time::Instant::now();
            for _ in 0..20 {
                std::hint::black_box(m.pool(&x, &l, &cv));
            }
            println!("로짓 72 × 72: {ml:.1} ms, 물체 하나(패치 400): {:.2} ms", t.elapsed().as_secs_f64() * 1e3 / 20.0);
            // 한 장면 마스크 80 개(패치 150 개씩) 한꺼번에
            let cvs: Vec<Vec<(usize, f32)>> = (0..80).map(|k| (0..150).map(|i| ((k * 61 + i * 3) % (72 * 72), 1.0)).collect()).collect();
            let t = std::time::Instant::now();
            std::hint::black_box(m.pool_many(&x, &l, &cvs));
            println!("마스크 80 개 한꺼번에: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
        }
    }
}

#[cfg(any(feature = "onnx", feature = "dxrt"))]
mod worker {
    use super::*;
    use std::sync::Mutex;

    struct Job {
        id: u32,
        path: PathBuf,
        w: u32,
        h: u32,
        rgb: std::sync::Arc<Vec<u8>>, // 물체 사진(기억의 사진과 나눠 씀)
        n: u64,                       // 맡긴 차례(결과를 늘 같게 하는 재생은 이 차례대로 반영)
    }
    /// 사진 벡터 줄(작업 풀에서 차례대로 도는 일): 전처리 · NPU 올리기 · 끝난 결과 정리. 스레드 없음(NPU 끝 알림이 이 줄에 일을 넣음)
    static LANE: Mutex<Option<common::rt::SharedLane<St>>> = Mutex::new(None);
    /// 맡겼지만 아직 끝나지 않은 사진 수
    static PENDING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    /// 결과를 늘 같게(재생): 끝난 벡터를 바로 반영하지 않고 쌓아 두었다가, 맡긴 회차에서 DET_LAG 회차 뒤 기록 회차 앞(`sync_round`)에 맡긴 차례대로 반영.
    /// 그 사이 회차에 같은 물체의 더 새 사진이 맡겨졌으면 앞 사진은 건너뜀(반영 규칙이 회차 번호로만 정해져 실행마다 같음).
    /// 루프는 묶음이 DET_LAG 회차 넘게 밀릴 때만 기다린다(사진 벡터 계산이 장면 처리와 겹쳐 돎)
    #[derive(Default)]
    struct Det {
        /// 끝난 벡터: (차례, 물체, 파일, 벡터, 가중치)
        staged: Vec<(u64, u32, PathBuf, Vec<f32>, f32)>,
        /// 맡겼고 아직 반영 · 건너뜀을 정하지 않은 사진: (차례, 회차, 물체)
        log: Vec<(u64, u64, u32)>,
        /// 건너뛸 차례(줄이 아직 시작 전이면 계산하지 않음)
        cancel: std::collections::HashSet<u64>,
    }
    static DETS: Mutex<Option<Det>> = Mutex::new(None);
    static DET_CV: std::sync::Condvar = std::sync::Condvar::new();
    static ROUND: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    /// 반영을 미루는 회차 수
    const DET_LAG: u64 = 4;
    static DET: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    static NEXT_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    /// 맡긴 사진이 다 끝났다는 알림(drain 이 잠들어 기다림)
    static DRAINED: (Mutex<()>, std::sync::Condvar) = (Mutex::new(()), std::sync::Condvar::new());
    fn dec_pending() {
        if PENDING.fetch_sub(1, std::sync::atomic::Ordering::SeqCst) == 1 {
            let _g = DRAINED.0.lock().unwrap();
            DRAINED.1.notify_all();
        }
    }

    /// NPU 에 함께 올리는 사진 수(`--embed-jobs`, 기본 3 = DX-M1 NPU 코어 수). 밀린 사진을 이만큼 한꺼번에 올려 올린 순서대로 받는다
    pub static JOBS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(3);

    /// 인코더 실행기: 입력 NCHW f32(−1..1) 256×256 → 768 차원
    enum Net {
        #[cfg(feature = "onnx")]
        Onnx(ort::session::Session),
        /// DX-M1: 입력·출력 모두 f32(조각 배치 입력, NPU 작업 하나)
        #[cfg(feature = "dxrt")]
        Dx(crate::seg::dx::Engine),
    }
    impl Net {
        fn open(model: &str) -> Net {
            #[cfg(feature = "dxrt")]
            if model.ends_with(".dxnn") {
                // 함께 올릴 수만큼 DXRT 입출력 버퍼를 잡는다(모자라면 올리기가 DXRT 안에서 기다림)
                let jobs = JOBS.load(std::sync::atomic::Ordering::Relaxed).max(1) as i32;
                let e = crate::seg::dx::Engine::try_open(model, crate::seg::dx::EMBED_BOUND.load(std::sync::atomic::Ordering::Relaxed),
                    crate::seg::dx::BUFFERS.load(std::sync::atomic::Ordering::Relaxed).max(jobs)).unwrap_or_else(|e| panic!("{e}"));
                assert_eq!(e.out_len, DIM * 4, "embed model output");
                common::info!("embed: NPU 모델 {model}, 출력 {}, 함께 올림 {jobs}", e.tensors[0].0);
                return Net::Dx(e);
            }
            #[cfg(feature = "onnx")]
            {
                // 지도 쌓기·분할과 코어를 다투지 않게 스레드 둘만
                let sess = ort::session::Session::builder(common::ort::env()).unwrap().with_intra_threads(2).unwrap()
                    .commit_from_file(model).unwrap_or_else(|e| panic!("embed model {model}: {e}"));
                Net::Onnx(sess)
            }
            #[cfg(not(feature = "onnx"))]
            panic!("--embed {model}: 이 빌드는 NPU 모델(.dxnn)을 받는다");
        }
        /// 입력이 조각 배치(`patches`)인 NPU 모델인가
        fn patches(&self) -> bool {
            match self {
                #[cfg(feature = "dxrt")]
                Net::Dx(e) => e.input == "patches",
                #[allow(unreachable_patterns)]
                _ => false,
            }
        }
        /// 끝 알림을 단다(NPU 만: `--npu-wake thread` = 기다림 스레드 npu-wait-emb, `callback` = DXRT 콜백)
        #[allow(unused_variables)]
        fn on_done(&mut self, notify: crate::seg::Notify) {
            #[cfg(feature = "dxrt")]
            if let Net::Dx(e) = self {
                e.on_done(crate::seg::dx::wake(), "emb", notify);
            }
        }
        /// 한 장 올리기(표 = 버퍼 자리): NPU 는 결과가 out 에 바로 쓰이고 끝나면 알림. CPU(ONNX)는 여기서 계산해 out 에 둠(None)
        #[allow(unused_variables)]
        fn submit(&mut self, buf: &[f32], out: &mut Vec<f32>, tag: u64) -> Option<i32> {
            match self {
                #[cfg(feature = "dxrt")]
                Net::Dx(e) => {
                    let bytes = unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const u8, buf.len() * 4) };
                    Some(e.submit_tagged(bytes, out, tag))
                }
                #[allow(unreachable_patterns)]
                _ => {
                    self.run(buf, out);
                    None
                }
            }
        }
        /// 끝 알림을 받은 작업의 자리를 놓음(콜백 길만, 이미 끝나 바로 돌아옴)
        #[allow(unused_variables)]
        fn release(&mut self, id: Option<i32>) {
            #[cfg(feature = "dxrt")]
            if let (Net::Dx(e), Some(id)) = (self, id) {
                if e.callback_mode() {
                    e.waiter().wait(id);
                }
            }
        }
        fn run(&mut self, buf: &[f32], v: &mut Vec<f32>) {
            match self {
                #[cfg(feature = "onnx")]
                Net::Onnx(sess) => {
                    let inp = ort::value::TensorRef::from_array_view(([1usize, 3, SIZE, SIZE], buf)).unwrap();
                    let out = sess.run(ort::inputs![inp]).expect("embed run");
                    let (_, o) = out["pooler_output"].try_extract_tensor::<f32>().unwrap();
                    assert_eq!(o.len(), DIM, "embed model output");
                    v.clear();
                    v.extend_from_slice(o);
                }
                #[cfg(feature = "dxrt")]
                Net::Dx(e) => {
                    let bytes = unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const u8, buf.len() * 4) };
                    e.run_into(bytes, v);
                }
            }
        }
    }

    #[derive(Default)]
    struct Stat {
        n: u32,
        pre: f64,
        net: f64,
        write: f64,
        batches: u32,
        max_batch: usize,
    }
    /// 올린 사진 하나: 일, 작업 번호(NPU), 올린 때, 전처리 시간
    struct Flight {
        job: Job,
        id: Option<i32>,
        t0: std::time::Instant,
        pre: f64,
    }
    /// 사진 벡터 줄의 상태
    struct St {
        net: Option<Net>,
        patches: bool,
        /// 입력 · 출력 버퍼 k 벌(올린 사진마다 한 벌, 받으면 그 자리를 다음 사진이 씀)
        ins: Vec<Vec<f32>>,
        outs: Vec<Vec<f32>>,
        /// 자리마다 올린 사진(None = 빈 자리)
        fly: Vec<Option<Flight>>,
        queue: std::collections::VecDeque<Job>,
        st: Stat,
        /// 열 보호로 늦출 때: 지난 묶음 올린 때, 늦춤을 무시하고 올림(끝 · 회차 맞추기)
        last_pump: std::time::Instant,
        force: bool,
        /// CPU 실행기(올리면 그 자리에서 계산)
        cpu: bool,
    }
    impl St {
        /// 빈 자리만큼 밀린 사진을 전처리(여럿이면 풀에서 함께)해 올린다. CPU(ONNX)는 그 자리에서 계산까지 끝냄
        fn pump(&mut self) {
            // 비상 열 보호 2 단: 묶음 사이를 THROTTLE_GAP 넘게 띄움(밀린 사진은 물체마다 가장 새 것만 남아 기다림)
            let det = DET.load(std::sync::atomic::Ordering::Relaxed);
            if THROTTLE.load(std::sync::atomic::Ordering::Relaxed) && !det && !self.force && self.last_pump.elapsed() < THROTTLE_GAP {
                return;
            }
            self.last_pump = std::time::Instant::now();
            loop {
                if det {
                    // 건너뛰기로 정해진 사진은 계산하지 않음
                    let g = DETS.lock().unwrap();
                    if let Some(d) = g.as_ref() {
                        self.queue.retain(|j| {
                            let skip = d.cancel.contains(&j.n);
                            if skip {
                                dec_pending();
                            }
                            !skip
                        });
                    }
                }
                // CPU 실행기는 한 장씩(그 사이 건너뛰기 표시를 다시 봄)
                let cap = if self.cpu { 1 } else { self.queue.len() };
                let free: Vec<usize> = (0..self.fly.len()).filter(|i| self.fly[*i].is_none()).take(self.queue.len().min(cap)).collect();
                if free.is_empty() {
                    return;
                }
                let jobs: Vec<Job> = self.queue.drain(..free.len()).collect();
                let t = std::time::Instant::now();
                {
                    use rayon::prelude::*;
                    let patches = self.patches;
                    let mut bufs: Vec<(usize, Vec<f32>)> = free.iter().map(|&i| (i, std::mem::take(&mut self.ins[i]))).collect();
                    bufs.par_iter_mut().zip(&jobs).for_each(|((_, b), j)| preprocess_into(&j.rgb, j.w, j.h, patches, b));
                    for (i, b) in bufs {
                        self.ins[i] = b;
                    }
                }
                let pre = t.elapsed().as_secs_f64() * 1e3 / jobs.len() as f64;
                for (slot, j) in free.into_iter().zip(jobs) {
                    common::prof::copy(common::prof::C::EmbedIn, self.ins[slot].len() * 4);
                    let id = self.net.as_mut().expect("embed 모델").submit(&self.ins[slot], &mut self.outs[slot], slot as u64);
                    self.fly[slot] = Some(Flight { job: j, id, t0: t, pre });
                    if id.is_none() {
                        self.done(slot); // CPU: 이미 계산함
                    }
                }
            }
        }
        /// 자리 slot 의 사진이 끝남: 정규화 · 반영(또는 재생이면 쌓아 둠)
        fn done(&mut self, slot: usize) {
            let Some(f) = self.fly[slot].take() else { return };
            if let Some(n) = self.net.as_mut() {
                n.release(f.id);
            }
            let t1 = std::time::Instant::now();
            let mut v = self.outs[slot].clone();
            v.truncate(DIM);
            normalize(&mut v);
            if DET.load(std::sync::atomic::Ordering::Relaxed) {
                let mut g = DETS.lock().unwrap();
                let d = g.get_or_insert_with(Default::default);
                if !d.cancel.contains(&f.job.n) {
                    d.staged.push((f.job.n, f.job.id, f.job.path, v, (f.job.w * f.job.h) as f32));
                }
                DET_CV.notify_all();
            } else {
                apply(f.job.id, &f.job.path, v, (f.job.w * f.job.h) as f32);
            }
            self.st.n += 1;
            self.st.pre += f.pre;
            self.st.net += (t1 - f.t0).as_secs_f64() * 1e3;
            self.st.write += t1.elapsed().as_secs_f64() * 1e3;
            dec_pending();
        }
    }

    /// 벡터 하나를 물체에 반영: 검색 줄(벡터 파일) = 이 물체를 본 각도 모두의 사진 크기 가중 평균 방향(길이 1). weight: 사진 화소 수
    fn apply(id: u32, path: &Path, v: Vec<f32>, weight: f32) {
        let mean = put(id, v, weight);
        let bytes: Vec<u8> = mean.iter().flat_map(|x| x.to_le_bytes()).collect();
        common::prof::copy(common::prof::C::EmbedBytes, bytes.len());
        if crate::out::memory_only() {
            crate::out::publish(path, bytes); // --serve: 기억 폴더는 메모리에만(끝에 · 저장 버튼으로 디스크에)
        } else {
            // 임시 파일에 쓰고 이름을 바꿔, 읽는 쪽이 반쯤 쓴 파일을 보지 않게
            let tmp = path.with_extension("bin.tmp");
            common::prof::copy(common::prof::C::EmbedDisk, bytes.len());
            if std::fs::write(&tmp, &bytes).is_ok() && std::fs::rename(&tmp, path).is_ok() {
                crate::out::publish(path, bytes);
            }
        }
    }

    /// det = 결과를 늘 같게(최대 속도 재생): 끝난 벡터는 다음 기록 회차 앞에서 맡긴 차례대로 반영
    pub fn start(model: &str, det: bool) {
        DET.store(det, std::sync::atomic::Ordering::Relaxed);
        let mut net = Net::open(model);
        let patches = net.patches();
        let k = JOBS.load(std::sync::atomic::Ordering::Relaxed).max(1);
        let st = St { net: None, patches, ins: vec![Vec::new(); k], outs: vec![Vec::new(); k], fly: (0..k).map(|_| None).collect(), queue: Default::default(), st: Stat::default(), last_pump: std::time::Instant::now(), force: false, cpu: !model.ends_with(".dxnn") };
        let lane = common::rt::SharedLane::new("embed", st, 0, None);
        // NPU 끝 알림(기다림 스레드 또는 DXRT 콜백) → 이 줄에 "자리 slot 끝" 일
        let l2 = lane.clone();
        net.on_done(std::sync::Arc::new(move |slot: u64| {
            l2.push(move |s: &mut St| {
                s.done(slot as usize);
                s.pump();
            })
        }));
        lane.push(move |s: &mut St| s.net = Some(net));
        *LANE.lock().unwrap() = Some(lane);
    }

    /// 함께 올릴 사진 수(`--embed-jobs`, start 전에)
    pub fn set_jobs(k: usize) {
        JOBS.store(k.max(1), std::sync::atomic::Ordering::Relaxed);
    }

    /// 사진 벡터가 나오는 실행인가(사진 인코더 줄 또는 `--embed radio`)
    pub fn on() -> bool {
        super::radio() || LANE.lock().unwrap().is_some()
    }

    /// 폴더의 사진(png·jpg, 이름 순)을 벡터로 바꿔 `vec_file` 에 쓴다. 파일이 이미 있으면 그 벡터와 코사인을 견준다
    /// (PC 의 ONNX 벡터를 기준으로 보드 NPU 벡터를 확인): `memmap --embed-check <모델> <사진 폴더> <벡터 파일>`
    pub fn check(model: &str, dir: &str, vec_file: &str) {
        let mut net = Net::open(model);
        let mut files: Vec<PathBuf> = std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{dir}: {e}")).filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| matches!(p.extension().and_then(|e| e.to_str()), Some("png" | "jpg" | "jpeg"))).collect();
        files.sort();
        let (mut buf, mut all, mut ms) = (Vec::new(), Vec::<f32>::new(), 0.0f64);
        for (i, f) in files.iter().enumerate() {
            let img = image::open(f).unwrap_or_else(|e| panic!("{}: {e}", f.display())).to_rgb8();
            preprocess_into(img.as_raw(), img.width(), img.height(), net.patches(), &mut buf);
            let t = std::time::Instant::now();
            let mut v = Vec::new();
            net.run(&buf, &mut v);
            if i > 0 {
                ms += t.elapsed().as_secs_f64() * 1e3; // 첫 장은 모델 올리는 시간이 섞여 뺌
            }
            normalize(&mut v);
            all.extend(v);
        }
        println!("embed check: 사진 {} 장, 추론 {:.1} ms/장", files.len(), ms / (files.len().max(2) - 1) as f64);
        match std::fs::read(vec_file) {
            Ok(b) => {
                let r: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                assert_eq!(r.len(), all.len(), "{vec_file}: 사진 수가 다름");
                let cos: Vec<f32> = all.chunks(DIM).zip(r.chunks(DIM)).map(|(x, y)| x.iter().zip(y).map(|(p, q)| p * q).sum()).collect();
                let mean = cos.iter().sum::<f32>() / cos.len().max(1) as f32;
                println!("기준 벡터와의 코사인: 평균 {mean:.4}, 최소 {:.4}", cos.iter().cloned().fold(f32::INFINITY, f32::min));
            }
            Err(_) => {
                let bytes: Vec<u8> = all.iter().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write(vec_file, bytes).unwrap_or_else(|e| panic!("{vec_file}: {e}"));
                println!("기준 벡터를 {vec_file} 에 씀");
            }
        }
    }

    /// 한 기록 회차에 바뀐 물체 사진(번호, 폭, 높이, 화소)을 한 묶음으로 사진 벡터 줄에. 밀린 사진은 물체(파일)마다 가장 새 것만
    pub fn submit(dir: &Path, items: Vec<(u32, u32, u32, std::sync::Arc<Vec<u8>>)>) {
        if items.is_empty() {
            return;
        }
        let Some(lane) = LANE.lock().unwrap().clone() else { return };
        PENDING.fetch_add(items.len(), std::sync::atomic::Ordering::SeqCst);
        let jobs: Vec<Job> = items.into_iter().map(|(id, w, h, rgb)| Job { id, path: dir.join(rel_path(id)), w, h, rgb, n: NEXT_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) }).collect();
        if DET.load(std::sync::atomic::Ordering::Relaxed) {
            // 같은 물체의 앞 회차 사진(아직 반영 전)은 건너뜀으로 표시하고 이 묶음을 기록
            let r = ROUND.load(std::sync::atomic::Ordering::Relaxed);
            let mut g = DETS.lock().unwrap();
            let d = g.get_or_insert_with(Default::default);
            for j in &jobs {
                for e in d.log.iter().filter(|e| e.2 == j.id) {
                    d.cancel.insert(e.0);
                }
                d.log.retain(|e| e.2 != j.id);
                d.log.push((j.n, r, j.id));
            }
            d.staged.retain(|x| !d.cancel.contains(&x.0));
        }
        lane.push(move |s: &mut St| {
            s.st.batches += 1;
            s.st.max_batch = s.st.max_batch.max(jobs.len());
            for j in jobs {
                match s.queue.iter_mut().find(|x| x.path == j.path) {
                    Some(x) => {
                        *x = j; // 앞 사진은 버림(셈에서 뺌)
                        dec_pending();
                    }
                    None => s.queue.push_back(j),
                }
            }
            s.pump();
        });
    }

    /// 비상 열 보호: 사진 벡터 묶음을 늦춤(켬) · 되돌림(끔)
    pub fn throttle(on: bool) {
        THROTTLE.store(on, std::sync::atomic::Ordering::Relaxed);
    }
    static THROTTLE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    const THROTTLE_GAP: std::time::Duration = std::time::Duration::from_secs(2);

    /// 맡긴 사진이 모두 벡터가 될 때까지 기다린다(쌓아 둔 것도 반영)
    pub fn drain() {
        if let Some(lane) = LANE.lock().unwrap().clone() {
            lane.push(|s: &mut St| {
                s.force = true;
                s.pump();
                s.force = false;
            });
        }
        if rayon::current_thread_index().is_some() {
            common::rt::wait_until(|| PENDING.load(std::sync::atomic::Ordering::SeqCst) == 0);
        } else {
            let mut g = DRAINED.0.lock().unwrap();
            while PENDING.load(std::sync::atomic::Ordering::SeqCst) > 0 {
                g = DRAINED.1.wait(g).unwrap();
            }
        }
        commit(u64::MAX);
    }

    /// 회차 upto 까지 맡긴 사진의 벡터를 맡긴 차례대로 반영(끝나지 않은 것은 기다림)
    fn commit(upto: u64) {
        let mut g = DETS.lock().unwrap();
        let Some(d) = g.as_mut() else { return };
        let need: Vec<u64> = d.log.iter().filter(|e| e.1 <= upto).map(|e| e.0).collect();
        if need.is_empty() {
            return;
        }
        let c = std::time::Instant::now();
        let ready = |d: &Det| need.iter().all(|n| d.staged.iter().any(|x| x.0 == *n));
        if rayon::current_thread_index().is_some() {
            // 풀 일꾼에서 기다림(물체 기억 일): 사진 벡터 줄을 이 일꾼이 대신 돌 수 있게 잠금을 놓고 기다림
            drop(g);
            common::rt::wait_until(|| DETS.lock().unwrap().as_ref().is_some_and(&ready));
            g = DETS.lock().unwrap();
        } else {
            while !ready(g.as_ref().unwrap()) {
                g = DET_CV.wait(g).unwrap();
            }
        }
        common::prof::wait(common::prof::W::EmbedNpu, c);
        let d = g.as_mut().unwrap();
        let mut v: Vec<_> = Vec::new();
        let mut rest = Vec::new();
        for x in d.staged.drain(..) {
            if need.contains(&x.0) { v.push(x) } else { rest.push(x) }
        }
        d.staged = rest;
        d.log.retain(|e| !need.contains(&e.0));
        if d.log.is_empty() {
            d.cancel.clear();
        }
        drop(g);
        v.sort_by_key(|x| x.0);
        for (_, id, path, e, wt) in v {
            apply(id, &path, e, wt);
        }
    }

    /// 기록 회차 앞(결과를 늘 같게 하는 재생): DET_LAG 회차 앞에 맡긴 묶음을 반영(덜 끝났으면 기다림). 실시간은 아무것도 안 함(끝나는 대로 반영됨)
    pub fn sync_round() {
        if DET.load(std::sync::atomic::Ordering::Relaxed) && on() {
            let r = ROUND.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if r > DET_LAG {
                commit(r - DET_LAG);
            }
        }
    }

    pub fn finish() {
        drain();
        if let Some(lane) = LANE.lock().unwrap().take() {
            lane.wait_idle();
            let (jobs, busy) = lane.stats();
            lane.push(move |s: &mut St| {
                let n = s.st.n.max(1) as f64;
                common::info!("embed: {} vectors({} 묶음, 가장 큰 묶음 {}), 전처리 {:.1} ms · 모델(올림 → 받음) {:.1} ms · 정리 {:.2} ms 씩, 줄 일 {jobs} 번 {busy:.2} 초",
                    s.st.n, s.st.batches, s.st.max_batch, s.st.pre / n, s.st.net / n, s.st.write / n);
                s.net = None; // 엔진(과 기다림 스레드)을 여기서 닫음
            });
            lane.wait_idle();
        }
    }
}

/// 인코더를 올리고 계산 스레드를 띄운다(`--embed <vision_model.onnx | .dxnn>`)
#[cfg(any(feature = "onnx", feature = "dxrt"))]
pub use worker::{check, drain, finish, on, set_jobs, start, submit, sync_round, throttle};

#[cfg(not(any(feature = "onnx", feature = "dxrt")))]
pub fn start(_model: &str, _det: bool) {
    panic!("--embed: 이 빌드에는 모델 실행기가 없다(onnx 또는 dxrt 기능으로 빌드)");
}
#[cfg(not(any(feature = "onnx", feature = "dxrt")))]
pub fn check(model: &str, _dir: &str, _vec_file: &str) {
    start(model, false);
}
#[cfg(not(any(feature = "onnx", feature = "dxrt")))]
pub fn sync_round() {}
#[cfg(not(any(feature = "onnx", feature = "dxrt")))]
pub fn throttle(_on: bool) {}
#[cfg(not(any(feature = "onnx", feature = "dxrt")))]
pub fn set_jobs(_k: usize) {}
#[cfg(not(any(feature = "onnx", feature = "dxrt")))]
pub fn on() -> bool {
    radio()
}
#[cfg(not(any(feature = "onnx", feature = "dxrt")))]
pub fn submit(_dir: &Path, _items: Vec<(u32, u32, u32, std::sync::Arc<Vec<u8>>)>) {}
#[cfg(not(any(feature = "onnx", feature = "dxrt")))]
pub fn finish() {}
#[cfg(not(any(feature = "onnx", feature = "dxrt")))]
pub fn drain() {}

#[cfg(test)]
mod tests {
    use super::*;

    /// 화소마다 하던 원래 식(기준)
    fn preprocess_ref(rgb: &[u8], w: usize, h: usize, patches: bool) -> Vec<f32> {
        let n = SIZE * SIZE;
        let mut out = vec![0.0; 3 * n];
        let axis = |dst: usize, src: usize| -> (usize, usize, f32) {
            let f = ((dst as f32 + 0.5) * src as f32 / SIZE as f32 - 0.5).max(0.0);
            let a = (f as usize).min(src - 1);
            (a, (a + 1).min(src - 1), f - a as f32)
        };
        for y in 0..SIZE {
            let (y0, y1, fy) = axis(y, h);
            for x in 0..SIZE {
                let (x0, x1, fx) = axis(x, w);
                for c in 0..3 {
                    let p = |yy: usize, xx: usize| rgb[(yy * w + xx) * 3 + c] as f32;
                    let top = p(y0, x0) * (1.0 - fx) + p(y0, x1) * fx;
                    let bot = p(y1, x0) * (1.0 - fx) + p(y1, x1) * fx;
                    let i = if patches { ((y / 32) * 8 + x / 32) * 3072 + c * 1024 + (y % 32) * 32 + x % 32 } else { c * n + y * SIZE + x };
                    out[i] = (top * (1.0 - fy) + bot * fy) * (1.0 / 127.5) - 1.0;
                }
            }
        }
        out
    }

    #[test]
    fn preprocess_same_as_reference() {
        let mut s = 7u64;
        for &(w, h) in &[(37usize, 211usize), (640, 480), (256, 256), (3, 900)] {
            let rgb: Vec<u8> = (0..w * h * 3).map(|_| { s = s.wrapping_mul(6364136223846793005).wrapping_add(1); (s >> 56) as u8 }).collect();
            for patches in [false, true] {
                let mut out = vec![];
                preprocess_into(&rgb, w as u32, h as u32, patches, &mut out);
                let want = preprocess_ref(&rgb, w, h, patches);
                assert!(out.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "{w}x{h} {patches}");
            }
        }
    }

    #[test]
    fn preprocess_range_and_layout() {
        // 왼쪽 절반 빨강, 오른쪽 절반 파랑인 4×2 사진
        let mut rgb = vec![];
        for _ in 0..2 {
            for x in 0..4 {
                rgb.extend_from_slice(if x < 2 { &[255, 0, 0] } else { &[0, 0, 255] });
            }
        }
        let mut out = vec![];
        preprocess(&rgb, 4, 2, &mut out);
        let n = SIZE * SIZE;
        assert_eq!(out.len(), 3 * n);
        let at = |c: usize, x: usize, y: usize| out[c * n + y * SIZE + x];
        assert!((at(0, 10, 100) - 1.0).abs() < 1e-4 && (at(2, 10, 100) + 1.0).abs() < 1e-4);
        assert!((at(0, 245, 100) + 1.0).abs() < 1e-4 && (at(2, 245, 100) - 1.0).abs() < 1e-4);
        assert!(out.iter().all(|v| (-1.0..=1.0).contains(v)));
    }

    /// `cargo test -p ondevice --release -- --ignored --nocapture name_time`: 물체 하나 이름 붙이기(실내 낱말 104 개와 견줌) 시간
    #[test]
    #[ignore]
    fn name_time() {
        let mut s = 3u64;
        let mut rnd = || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((s >> 40) as f32) / (1u64 << 24) as f32 - 0.5 };
        let names: Vec<String> = (0..104).map(|i| format!("n{i}")).collect();
        let vecs: Vec<f32> = (0..104 * DIM).map(|_| rnd()).collect();
        let es: Vec<Vec<f32>> = (0..1000).map(|_| { let mut e: Vec<f32> = (0..DIM).map(|_| rnd()).collect(); normalize(&mut e); e }).collect();
        let c = std::time::Instant::now();
        for e in &es {
            std::hint::black_box(look_name(&names, &vecs, e));
        }
        println!("이름 붙이기(낱말 104 개): {:.1} µs/물체", c.elapsed().as_secs_f64() * 1e6 / es.len() as f64);
    }

    #[test]
    fn structure_needs_closest_structural_word_and_p() {
        // 낱말 셋이 축 0 · 1 · 2 를 가리킴: floor, wall, furniture
        let names: Vec<String> = ["floor", "wall", "furniture"].iter().map(|s| s.to_string()).collect();
        let mut vecs = vec![0.0; 3 * DIM];
        for i in 0..3 {
            vecs[i * DIM + i] = 1.0;
        }
        let pic = |ax: usize, c: f32| { let mut e = vec![0.0; DIM]; e[ax] = c; e[9] = (1.0 - c * c).sqrt(); e };
        assert_eq!(look_structure(&names, &vecs, &pic(1, 0.2)), Some("wall")); // p = 0.99
        assert_eq!(look_structure(&names, &vecs, &pic(2, 0.2)), None); // 가장 닮은 낱말이 가구
        assert_eq!(look_structure(&names, &vecs, &pic(0, 0.05)), None); // floor 이지만 p < 0.003
    }

    #[test]
    fn look_name_picks_the_closest_word() {
        // 이름 셋이 축 0·1·2 를 가리키고, 사진은 축 1 쪽으로 조금 기움(글·사진 코사인은 실제 모델에서도 작다)
        let names: Vec<String> = ["chair", "monitor", "cup"].iter().map(|s| s.to_string()).collect();
        let mut vecs = vec![0.0; 3 * DIM];
        for i in 0..3 {
            vecs[i * DIM + i] = 1.0;
        }
        let mut e = vec![0.0; DIM];
        (e[1], e[9]) = (0.1, 0.995);
        let (n, p) = look_name(&names, &vecs, &e).unwrap();
        assert_eq!(n, "monitor");
        assert!(p > 0.99, "{p}");
        // 어느 이름도 닮지 않은 사진: 1 등과 2 등의 차가 NAME_MARGIN 아래라 몫 0(이름 안 붙음)
        e[1] = 0.0;
        assert_eq!(look_name(&names, &vecs, &e).unwrap().1, 0.0);
    }

    #[test]
    fn size_pushes_out_names_that_do_not_fit() {
        let names: Vec<String> = ["bucket", "cup", "bowl", "envelope", "box"].iter().map(|s| s.to_string()).collect();
        let sizes = parse_sizes("# 주석\nbucket 0.2 0.5\ncup 0.05 0.18\nbowl 0.08 0.35 h<0.6\nenvelope 0.1 0.35\nbox 0.04 1\n", &names);
        assert_eq!(sizes[3], Some(Size { lo: 0.1, hi: 0.35, flat: None, tall: None }));
        assert_eq!(sizes[2].unwrap().flat, Some(0.6));
        // 머그(12 × 11 × 9 cm): 사진은 양동이 · 그릇 쪽이어도 크기로 컵
        let mug = [0.12, 0.11, 0.09];
        let cos = [0.12, 0.10, 0.115, 0.0, 0.0];
        assert_eq!(pick_name(&names, &cos, &sizes, Some(&mug)).unwrap().0, "cup");
        assert_eq!(pick_name(&names, &cos, &sizes, None).unwrap().0, "bucket");
        // 긴 변 4 cm 짜리: 봉투(10 cm 이상)가 아니라 상자
        let cos = [0.0, 0.0, 0.0, 0.095, 0.085];
        assert_eq!(pick_name(&names, &cos, &sizes, Some(&[0.03, 0.02, 0.04])).unwrap().0, "box");
        // 맞는 크기면 감점 없음
        assert_eq!(sizes[1].unwrap().penalty(&[0.1, 0.08, 0.1]), 0.0);
    }

    #[test]
    fn flat_piece_is_not_a_tape_roll() {
        // 실물 sweep_182c5b1 O11: 구겨진 흰 종이(58 × 65 × 10 mm)의 마스크 벡터가 옆 테이프 롤을 보고 tape 0.102 · paper 0.044.
        // 테이프 롤은 높이 / 가로 ≥ 0.25(h>0.25): 납작한 판은 paper, 롤(78 × 79 × 48)과 납작한 시뮬 테이프(33 × 33 × 8)는 tape
        let names: Vec<String> = ["tape", "paper"].iter().map(|s| s.to_string()).collect();
        let sizes = parse_sizes("tape 0.04 0.16 h>0.25\npaper 0.03 0.5\n", &names);
        assert_eq!(sizes[0].unwrap().tall, Some(0.25));
        let cos = [0.102, 0.044];
        assert_eq!(pick_name(&names, &cos, &sizes, Some(&[0.058, 0.065, 0.010])).unwrap().0, "paper");
        assert_eq!(pick_name(&names, &cos, &sizes, Some(&[0.078, 0.079, 0.048])).unwrap().0, "tape");
        assert_eq!(pick_name(&names, &cos, &sizes, Some(&[0.033, 0.033, 0.008])).unwrap().0, "tape");
    }

    /// 이어받은 기억: 이름표를 읽기 전에 들어온 벡터(restore)도 표를 읽으면 이름이 생기고, 새 벡터 없이(쉬는 자세 · 책상 안 보임) 몇 번을
    /// 물어도 그대로다
    #[test]
    fn restored_names_survive_without_new_views() {
        let dir = std::env::temp_dir().join(format!("pam_voc_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.voc");
        let mut b = b"SGVOC 1 2 4\nbolt\npaper\n".to_vec();
        for v in [[1f32, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]] {
            b.extend(v.iter().flat_map(|x| x.to_le_bytes()));
        }
        std::fs::write(&p, b).unwrap();
        let mean = [0.9f32, 0.1, 0.0, 0.0];
        restore(9001, &mean, 3.0, None);
        load_vocab(p.to_str().unwrap());
        for _ in 0..5 {
            assert_eq!(name(9001, &[0.02, 0.02, 0.01]).map(|n| n.0).as_deref(), Some("bolt"));
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn normalize_unit_length() {
        let mut v = vec![3.0, 4.0];
        normalize(&mut v);
        assert!((v[0] - 0.6).abs() < 1e-6 && (v[1] - 0.8).abs() < 1e-6);
        let mut z = vec![0.0; 4];
        normalize(&mut z);
        assert!(z.iter().all(|x| *x == 0.0));
    }
}
