//! 물체 → 이름 · 검색용 벡터. 분할 RADIO 의 siglip2-g 머리를 마스크로 풀링한 SigLIP2-giant 벡터(1536, `--embed radio`, [`region`])를
//! 물체마다 평균해 길이 1 로 `objects/O<id>_emb.bin`(f32 리틀 엔디언)에 남기고, 뷰어의 검색이 글 벡터와 내적해 닮은 물체를 찾는다.
use crate::laps::{LANES, Lanes};
use std::path::Path;

/// 길이 1 로 맞춤(0 벡터는 그대로)
pub fn normalize(v: &mut [f32]) {
    let n = crate::ident::dot(v, v).sqrt();
    if n > 0.0 {
        v.iter_mut().for_each(|x| *x /= n);
    }
}

/// 물체별 표 한 벌(이름 · 벡터 합 · 구조물): 시퀀스가 갈라질 때 다른 갈래로 옮김(laps.rs)
#[derive(Clone)]
pub struct Kept(Option<std::collections::HashMap<u32, Vec<f32>>>, Option<Fresh>, u64, Option<std::collections::HashMap<u32, std::sync::Arc<Vec<f32>>>>,
                Option<std::collections::HashMap<u32, &'static str>>,
                Option<std::collections::HashMap<u32, Shown>>, Option<std::collections::HashMap<u32, u32>>, Option<std::collections::HashMap<u32, usize>>);

/// 지금 갈래의 표를 베낌
pub fn keep() -> Kept {
    fn get<T: Clone>(m: &std::sync::Mutex<T>) -> T {
        m.lock().unwrap().clone()
    }
    Kept(get(&SUMS), get(&MEANS), GEN.load(std::sync::atomic::Ordering::Acquire), get(&NAMES), get(&STRUCTS), get(&SHOWN), get(&NCOUNT), get(&GIVEN))
}

/// 베낀 표를 지금 갈래에 놓음
pub fn hold(k: Kept) {
    *SUMS.lock().unwrap() = k.0;
    *MEANS.lock().unwrap() = k.1;
    GEN.store(k.2, std::sync::atomic::Ordering::Release);
    *NAMES.lock().unwrap() = k.3;
    *STRUCTS.lock().unwrap() = k.4;
    *SHOWN.lock().unwrap() = k.5;
    *NCOUNT.lock().unwrap() = k.6;
    *GIVEN.lock().unwrap() = k.7;
}

/// 물체 번호 → 지금까지 계산한 사진 벡터의 합(이름 고르기용)
static SUMS: Lanes<std::sync::Mutex<Option<std::collections::HashMap<u32, Vec<f32>>>>> = Lanes([const { std::sync::Mutex::new(None) }; LANES]);

/// 물체 번호 → 그 물체 사진 벡터들의 평균 방향(길이 1) · 바뀐 물체 기록((순번, 물체 번호), 순번은 차례로 늘고 리셋해도 이어 감).
/// 계산 스레드가 채우고 물체 병합(maps::Memory::merge_pass)이 지난번 뒤에 바뀐 것만 가져간다
type Fresh = (std::collections::HashMap<u32, std::sync::Arc<[f32]>>, Vec<(u64, u32)>);
static MEANS: Lanes<std::sync::Mutex<Option<Fresh>>> = Lanes([const { std::sync::Mutex::new(None) }; LANES]);
/// 마지막 순번(바뀐 것이 없으면 잠그지 않고 끝내려고 따로 둠)
static GEN: Lanes<std::sync::atomic::AtomicU64> = Lanes([const { std::sync::atomic::AtomicU64::new(0) }; LANES]);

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

/// 이름 고르기의 로짓 배율 · 치우침: SigLIP2-giant 체크포인트 값([`region`]). 머리를 싣기 전에는 SigLIP2 base 값(로짓 = SCALE · 코사인 + LOGIT_BIAS)
static LOGIT: std::sync::OnceLock<(f32, f32)> = std::sync::OnceLock::new();
const SCALE: f32 = 111.83;
fn scale() -> f32 {
    LOGIT.get().map_or(SCALE, |l| l.0)
}
fn bias() -> f32 {
    LOGIT.get().map_or(LOGIT_BIAS, |l| l.1)
}
/// 1 등 이름과 2 등 이름의 코사인 차가 이보다 작으면 이름을 붙이지 않는다. fr1_desk 물체 23 개(사람이 이름을 단 것)에서
/// 몫 0.15 만 쓸 때 맞은 이름 비율 0.52, 차 0.003 을 더하면 0.67(이름 붙은 물체 15 개)
pub const NAME_MARGIN: f32 = 0.003;
/// 사진 한 장의 1 등 · 2 등 이름 코사인 차가 흩어진 정도(표준편차): 실물 녹화 11 개에서 8 장 넘게 본 물체들의 가운뎃값
const VIEW_SD: f32 = 0.011;

/// 구조물 낱말(가장 닮은 구조물 표 낱말이 이 넷 중 하나면 벽 · 바닥 · 천장 면)
pub const STRUCTURAL: [&str; 4] = ["floor", "wall", "ceiling", "baseboard"];
/// SigLIP2 의 글 · 사진 한 쌍 확률 p = sigmoid(SCALE · cos + LOGIT_BIAS) (체크포인트 logit_bias)
pub const LOGIT_BIAS: f32 = -16.766876;
/// 구조물로 보는 가장 낮은 p(바닥 · 벽 조각 0.87 맞춤, 물체 59 개 중 0 개를 구조물로)
pub const STRUCT_MIN_P: f32 = 0.003;

/// 이름 목록과 그 글 벡터(`--vocab`): PC 에서 `sgview --encode-vocab` 로 한 번 만들어 둔 파일이라 글 인코더 없이 쓴다
static VOCAB: std::sync::OnceLock<(Vec<String>, Vec<f32>)> = std::sync::OnceLock::new();
/// 구조물 판정 표(`--structural`, 기본 vocab/structural.voc: floor wall ceiling baseboard object furniture window door)
static STRUCT_VOCAB: std::sync::OnceLock<(Vec<String>, Vec<f32>)> = std::sync::OnceLock::new();
/// 물체 번호 → 이름표 전체의 코사인(이름 고르기는 크기와 함께 [`name`] 에서)
static NAMES: Lanes<std::sync::Mutex<Option<std::collections::HashMap<u32, std::sync::Arc<Vec<f32>>>>>> = Lanes([const { std::sync::Mutex::new(None) }; LANES]);
/// 이름마다 흔한 크기(vocab/sizes.txt): 가장 긴 변 [lo, hi] m, 있으면 높이 / 가로 상한
static SIZES: std::sync::OnceLock<Vec<Option<Size>>> = std::sync::OnceLock::new();
/// 이름마다 대신 쓸 이름의 차례(같은 물건의 다른 이름, sizes.txt 의 `<이름> = <이름>`)
static ALIAS: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();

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
    /// 잰 상자 크기(m, x · y · z)에 대한 감점(ln 배율, 맞으면 0). tall: 물체 키의 위쪽 한도(책상에서 꼭대기까지, m). 상자의 높이는 본 점의 두께라 키의 아래쪽
    /// 한도일 뿐이다: 위에서만 본 테이프 롤은 윗테 1 cm 만 남아 `h>` 로 테이프가 아닌 것이 되고 이름이 paper 로 뒤집혔다(실물 2026-12-25, 사진 점수는
    /// tape 0.113 · paper 0.033). 너무 납작하다는 감점은 키가 아무리 커도 납작할 때만
    pub fn penalty(&self, ext: &[f64; 3], tall: f64) -> f32 {
        let mut d = 0.0;
        let wide = (ext[0].max(ext[1]) as f32).max(1e-3);
        let (r, most) = (ext[2] as f32 / wide, ext[2].max(tall) as f32 / wide);
        if let Some(f) = self.flat
            && r > f
        {
            d += (r / f).ln();
        }
        if let Some(t) = self.tall
            && most < t
        {
            d += (t / most.max(1e-3)).ln();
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

/// sizes.txt 의 `<이름> = <이름>` 줄: 앞의 것은 뒤의 것의 다른 이름. 이름표 차례로 그 이름이 쓰일 이름의 차례(줄이 없거나 표에 없으면 자기)
pub fn parse_alias(text: &str, names: &[String]) -> Vec<usize> {
    let at = |n: &str| names.iter().position(|x| x == n.trim());
    let mut a: Vec<usize> = (0..names.len()).collect();
    for (x, y) in text.lines().filter_map(|l| l.split('#').next()?.split_once('=')) {
        if let (Some(i), Some(j)) = (at(x), at(y)) {
            a[i] = a[j];
        }
    }
    a
}

/// 이름마다 흔한 크기와 같은 물건의 다른 이름 파일(sizes.txt)을 읽어 둔다(없으면 크기 없이 사진만으로)
pub fn load_sizes(path: &Path) {
    let Some((names, _)) = VOCAB.get() else { return };
    let t = std::fs::read_to_string(path).unwrap_or_default();
    let _ = SIZES.set(parse_sizes(&t, names));
    let _ = ALIAS.set(parse_alias(&t, names));
}
/// 물체 번호 → 구조물 낱말(벽 · 바닥 · 천장 면이면)
static STRUCTS: Lanes<std::sync::Mutex<Option<std::collections::HashMap<u32, &'static str>>>> = Lanes([const { std::sync::Mutex::new(None) }; LANES]);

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
    vecs.chunks(e.len().max(1)).map(|t| crate::ident::dot(t, e)).collect()
}

/// 가장 닮은 이름과 그 몫: 코사인에서 크기 감점(SIZE_W × ln 배율, sizes 가 있고 ext 가 주어질 때)을 뺀 값으로 고르고, 몫은 이름 전체에 대한
/// softmax(SCALE · 그 값). 같은 물건의 두 이름(alias, [`parse_alias`])은 겨루지 않고 높은 쪽 값으로 한 이름이 된다. 1 등과 2 등의 차가 NAME_MARGIN 보다 작으면(두 이름 사이에서 갈팡질팡) 몫을 0 으로.
/// was: 지금 붙어 있는 이름(차례)과 바꾸는 데 드는 코사인 차. ext: 잰 상자와 키의 위쪽 한도([`Size::penalty`]). 답: (이름 차례, 몫)
fn pick_name(cos: &[f32], sizes: &[Option<Size>], alias: &[usize], ext: Option<(&[f64; 3], f64)>, was: Option<(usize, f32)>) -> Option<(usize, f32)> {
    let mut l: Vec<f32> = cos
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let pen = match (ext, sizes.get(i).copied().flatten()) {
                (Some((e, tall)), Some(s)) => SIZE_W * s.penalty(e, tall),
                _ => 0.0,
            };
            scale() * (c - pen)
        })
        .collect();
    for (i, &a) in alias.iter().enumerate().take(l.len()).filter(|(i, a)| *i != **a) {
        l[a] = l[a].max(std::mem::replace(&mut l[i], f32::NEG_INFINITY));
    }
    let (top, m) = l.iter().cloned().enumerate().max_by(|a, b| a.1.total_cmp(&b.1))?;
    let i = was.filter(|&(w, lead)| w < l.len() && (m - l[w]) / scale() < lead).map_or(top, |w| w.0);
    let second = l.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, x)| *x).fold(f32::NEG_INFINITY, f32::max);
    let z: f32 = l.iter().map(|x| (x - m).exp()).sum();
    let share = if (l[i] - second) / scale() >= NAME_MARGIN { 1.0 / z } else { 0.0 };
    Some((i, share))
}

/// 사진 벡터(길이 1)가 가장 닮은 이름과 그 몫(크기 없이)
#[cfg(test)]
fn look_name(names: &[String], vecs: &[f32], e: &[f32]) -> Option<(String, f32)> {
    pick_name(&cosines(vecs, e), &[], &[], None, None).map(|(i, p)| (names[i].clone(), p))
}

/// 물체 번호 → 지금 붙어 있는 이름(이름표 차례)
static GIVEN: Lanes<std::sync::Mutex<Option<std::collections::HashMap<u32, usize>>>> = Lanes([const { std::sync::Mutex::new(None) }; LANES]);

/// 물체들이 놓인 책상 높이(세계 z, f64 비트). 모르면 NaN
static DESK: Lanes<std::sync::atomic::AtomicU64> = Lanes([const { std::sync::atomic::AtomicU64::new(f64::NAN.to_bits()) }; LANES]);
pub fn set_desk(z: f64) {
    DESK.store(z.to_bits(), std::sync::atomic::Ordering::Relaxed);
}

/// 그 물체의 이름(가장 닮은 이름, 몫): 사진 코사인 − 잰 크기(ext, 세 변 m, 꼭대기 높이 top)에 맞지 않는 이름의 감점. 한 번 붙은 이름은 다른 이름이
/// 사진 수에서 나오는 흔들림(VIEW_SD / √사진 수) 넘게 앞설 때만 바뀐다. `--vocab` 이 없거나 벡터 계산 전이면 None
pub fn name(id: u32, ext: &[f64; 3], top: f64) -> Option<(String, f32)> {
    let (names, _) = VOCAB.get()?;
    let cos = common::prof::lock(&NAMES, common::prof::W::LockEmbed).as_ref()?.get(&id).cloned()?; // 기준 없이 가장 닮은 이름을 늘 붙임(사용자 결정 26-11-15)
    // 책상을 모르면 NaN: 키의 위쪽 한도는 잰 두께
    let tall = top - f64::from_bits(DESK.load(std::sync::atomic::Ordering::Relaxed));
    let n = NCOUNT.lock().unwrap().as_ref().and_then(|c| c.get(&id).copied()).unwrap_or(1).max(1);
    let mut given = GIVEN.lock().unwrap();
    let given = given.get_or_insert_with(Default::default);
    let (i, p) = pick_name(&cos, SIZES.get().map_or(&[], |v| v.as_slice()), ALIAS.get().map_or(&[], |v| v.as_slice()), Some((ext, tall)), given.get(&id).map(|&i| (i, VIEW_SD / (n as f32).sqrt())))?;
    given.insert(id, i);
    Some((names[i].clone(), p))
}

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

/// 물체의 이름 벡터를 비움(두 물체가 섞인 기록을 가를 때: 덩이마다의 마스크 벡터로 다시 더한다)
pub fn reset(id: u32) {
    if let Some(m) = SUMS.lock().unwrap().as_mut() {
        m.remove(&id);
    }
    if let Some(m) = NCOUNT.lock().unwrap().as_mut() {
        m.remove(&id);
    }
    if let Some(m) = GIVEN.lock().unwrap().as_mut() {
        m.remove(&id);
    }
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
    if let Some(m) = GIVEN.lock().unwrap().as_mut() {
        m.remove(&drop);
    }
    if let Some(m) = common::prof::lock(&STRUCTS, common::prof::W::LockEmbed).as_mut() {
        m.remove(&drop);
    }
    publish(keep, &mean);
}

/// 지난 실행 기억의 사진 벡터(평균 방향 mean, 쌓인 무게 w)를 그 물체에 들인다(재시작 뒤 이름 · 검색 · 옮겨짐 잇기가 이어짐)
pub fn restore(id: u32, mean: &[f32], w: f32) {
    let s: Vec<f32> = mean.iter().map(|x| x * w.max(1.0)).collect();
    SUMS.lock().unwrap().get_or_insert_with(Default::default).insert(id, s);
    publish(id, mean);
}

/// 화면에 낸 이름 바뀜 기록(ONDEVICE_NAME_DEBUG 끝 줄 `namechg`): 물체 → (낸 이름들(마지막이 지금), 바뀐 횟수, 앞에 낸 이름으로 되돌아간 횟수, 처음 · 마지막 시각)
type Shown = (Vec<String>, u32, u32, f64, f64);
static SHOWN: Lanes<std::sync::Mutex<Option<std::collections::HashMap<u32, Shown>>>> = Lanes([const { std::sync::Mutex::new(None) }; LANES]);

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
    *GIVEN.lock().unwrap() = None;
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
static NCOUNT: Lanes<std::sync::Mutex<Option<std::collections::HashMap<u32, u32>>>> = Lanes([const { std::sync::Mutex::new(None) }; LANES]);

/// 벡터 파일 경로(기억 폴더 기준 상대 경로)
pub fn rel_path(id: u32) -> String {
    format!("objects/O{id}_emb.bin")
}

/// 이름 · 검색 벡터를 내는 실행인가(`--embed radio`): [`add`] 가 마스크마다 벡터를 넣는다
static RADIO: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn on() -> bool {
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
    static GPU: std::sync::OnceLock<std::sync::Mutex<gpu::sigpool::SigPool>> = std::sync::OnceLock::new();

    /// GPU 로: x = 장치 패치 특징 [np][D](`gpu::vit::Vit::head_dev`) → 마스크마다 사진 벡터(길이 1, [`Map::pool`] 과 같은 값). GPU 판이 없으면 None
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

#[cfg(test)]
mod tests {
    use super::*;

    /// 시험 벡터의 차원
    const DIM: usize = 768;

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
        assert_eq!(names[pick_name(&cos, &sizes, &[], Some((&mug, 0.0)), None).unwrap().0], "cup");
        assert_eq!(names[pick_name(&cos, &sizes, &[], None, None).unwrap().0], "bucket");
        // 긴 변 4 cm 짜리: 봉투(10 cm 이상)가 아니라 상자
        let cos = [0.0, 0.0, 0.0, 0.095, 0.085];
        assert_eq!(names[pick_name(&cos, &sizes, &[], Some((&[0.03, 0.02, 0.04], 0.0)), None).unwrap().0], "box");
        // 맞는 크기면 감점 없음
        assert_eq!(sizes[1].unwrap().penalty(&[0.1, 0.08, 0.1], 0.0), 0.0);
    }

    /// 같은 물건의 두 이름은 서로 겨루지 않는다: 거의 같은 두 값이 몫을 0 으로 만들지도, 이름을 번갈아 바꾸지도 않는다(실물 치약: toothpaste 0.119 · tube 0.118)
    #[test]
    fn two_names_of_one_thing_do_not_compete() {
        let names: Vec<String> = ["toothpaste", "tube", "bottle"].iter().map(|s| s.to_string()).collect();
        let alias = parse_alias("# 주석\ntoothpaste 0.05 0.22\ntube = toothpaste\nnone = bottle\n", &names);
        assert_eq!(alias, [0, 0, 2]);
        let ask = |cos: [f32; 3], alias: &[usize]| pick_name(&cos, &[], alias, None, None).unwrap();
        assert_eq!(ask([0.119, 0.118, 0.038], &[]), (0, 0.0));
        for cos in [[0.119, 0.118, 0.038], [0.117, 0.119, 0.038]] {
            let (i, p) = ask(cos, &alias);
            assert!(i == 0 && p > 0.99, "{i} {p}");
        }
        assert_eq!(ask([0.03, 0.04, 0.09], &alias).0, 2);
    }

    /// 저장소의 크기 표가 이름표와 맞는다: 모든 줄의 이름이 이름표에 있고, 모든 이름에 크기나 대신 쓸 이름이 있고, 글 벡터 파일의 차례가 이름표와 같다
    #[test]
    fn the_name_table_and_its_sizes_agree() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../vocab");
        let read = |f: &str| std::fs::read_to_string(dir.join(f)).unwrap();
        let names: Vec<String> = read("indoor.txt").lines().filter(|l| !l.trim().is_empty()).map(|l| l.split(':').next().unwrap().trim().to_string()).collect();
        assert_eq!(read_voc(dir.join("siglip2-g/indoor.voc").to_str().unwrap(), "").0, names);
        let text = read("sizes.txt");
        let (sizes, alias) = (parse_sizes(&text, &names), parse_alias(&text, &names));
        let lines = text.lines().filter(|l| !l.split('#').next().unwrap().trim().is_empty()).count();
        assert_eq!(sizes.iter().flatten().count() + alias.iter().enumerate().filter(|(i, a)| i != *a).count(), lines, "이름표에 없는 줄");
        let bare: Vec<&String> = names.iter().enumerate().filter(|(i, _)| sizes[alias[*i]].is_none()).map(|x| x.1).collect();
        assert!(bare.is_empty(), "크기가 없는 이름 {bare:?}");
    }

    #[test]
    fn flat_piece_is_not_a_tape_roll() {
        // 실물 sweep_182c5b1 O11: 구겨진 흰 종이(58 × 65 × 10 mm)의 마스크 벡터가 옆 테이프 롤을 보고 tape 0.102 · paper 0.044.
        // 테이프 롤은 높이 / 가로 ≥ 0.25(h>0.25): 납작한 판은 paper, 롤(78 × 79 × 48)과 납작한 시뮬 테이프(33 × 33 × 8)는 tape
        let names: Vec<String> = ["tape", "paper"].iter().map(|s| s.to_string()).collect();
        let sizes = parse_sizes("tape 0.04 0.16 h>0.25\npaper 0.03 0.5\n", &names);
        assert_eq!(sizes[0].unwrap().tall, Some(0.25));
        let cos = [0.102, 0.044];
        assert_eq!(names[pick_name(&cos, &sizes, &[], Some((&[0.058, 0.065, 0.010], 0.0)), None).unwrap().0], "paper");
        assert_eq!(names[pick_name(&cos, &sizes, &[], Some((&[0.078, 0.079, 0.048], 0.0)), None).unwrap().0], "tape");
        assert_eq!(names[pick_name(&cos, &sizes, &[], Some((&[0.033, 0.033, 0.008], 0.0)), None).unwrap().0], "tape");
        // 실물 name_1225 O2: 위에서만 본 롤은 본 점이 윗테 1 cm 뿐(60 × 92 × 10)이지만 꼭대기는 책상 위 48 mm. 종이의 꼭대기는 책상 가까이
        assert_eq!(names[pick_name(&[0.113, 0.033], &sizes, &[], Some((&[0.060, 0.092, 0.010], 0.048)), None).unwrap().0], "tape");
        assert_eq!(names[pick_name(&cos, &sizes, &[], Some((&[0.058, 0.065, 0.010], 0.011)), None).unwrap().0], "paper");
        assert_eq!(names[pick_name(&cos, &sizes, &[], Some((&[0.058, 0.065, 0.010], f64::NAN)), None).unwrap().0], "paper");
    }

    /// 붙은 이름은 새 이름이 드는 차(사진이 많을수록 작다)보다 앞서야 바뀐다. 뚜렷이 틀렸으면 바로 바뀐다
    #[test]
    fn a_given_name_changes_only_for_a_clear_lead() {
        let ask = |b: f32, lead: f32| pick_name(&[0.100, b, 0.0], &[], &[], None, Some((0, lead))).unwrap();
        assert_eq!(ask(0.102, 0.003), (0, 0.0));
        assert_eq!(ask(0.102, 0.001).0, 1);
        let (i, p) = ask(0.140, 0.011);
        assert!(i == 1 && p > 0.9);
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
        restore(9001, &mean, 3.0);
        load_vocab(p.to_str().unwrap());
        for _ in 0..5 {
            assert_eq!(name(9001, &[0.02, 0.02, 0.01], 0.01).map(|n| n.0).as_deref(), Some("bolt"));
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
