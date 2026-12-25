//! 분할(RADIO → SAM 3 점 격자) 견줌: 녹화 사진을 지도와 같은 설정으로 돌려 마스크 · 시간을 남기고, 두 판의 결과를 견준다.
//!   segbench run <출력 폴더> <녹화.mmf | 사진 폴더(png · jpg)>... [--every 60] [--max 12] [--reps 1] [--feat] [--from <폴더>]
//!     녹화마다 every 장에 한 장씩 max 장까지. <출력>/<녹화>_<장면>.seg = 마스크, --feat 면 .sam3(RADIO sam3 머리) · .look(정체 특징) · .pool(그것을 2 × 2 로 모은 것) 도.
//!     reps = 사진마다 되풀이(시간은 가운데 값). --from = RADIO 대신 그 폴더의 .sam3 를 씀(SAM 3 만 견줌)
//!   segbench cmp <옛 폴더> <새 폴더> [--iou 0.9]
//!     점수 큰 순이 아니라 IoU 큰 짝부터 하나씩 짝지어 마스크 IoU · 빠진 것 · 더 나온 것 · 바이트까지 같은 사진 수
use infer::sam3::{Opts, RADIO_AMG, RADIO_BATCH, RADIO_IN, Sam3};
use std::path::{Path, PathBuf};

struct Mask {
    score: f32,
    b: [i32; 4],
    m: Vec<u8>,
}

fn opt<T: std::str::FromStr>(a: &[String], k: &str, d: T) -> T {
    a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn photos(p: &Path, every: usize, max: usize) -> Vec<(String, Vec<u8>, usize, usize)> {
    let stem = p.file_stem().unwrap().to_string_lossy().into_owned();
    let mut out = vec![];
    if p.is_dir() {
        let mut fs: Vec<_> = std::fs::read_dir(p).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "png" || x == "jpg")).collect();
        fs.sort();
        for f in fs.into_iter().step_by(every).take(max) {
            let i = image::open(&f).unwrap().to_rgb8();
            let (w, h) = (i.width() as usize, i.height() as usize);
            out.push((format!("{stem}_{}", f.file_stem().unwrap().to_string_lossy()), i.into_raw(), w, h));
        }
        return out;
    }
    let mut r = slam::stream::Reader::new(std::io::BufReader::with_capacity(1 << 20, std::fs::File::open(p).unwrap()));
    let mut n = 0;
    while let Some(mut f) = r.recv() {
        if f.width == 0 {
            continue;
        }
        if n % every == every / 2 {
            if !f.color_is_rgb {
                f.color.chunks_exact_mut(3).for_each(|c| c.swap(0, 2));
            }
            out.push((format!("{stem}_{n:05}"), f.color, f.width as usize, f.height as usize));
            if out.len() >= max {
                break;
            }
        }
        n += 1;
    }
    out
}

fn med(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
}

fn run(a: &[String]) {
    let out = PathBuf::from(&a[0]);
    std::fs::create_dir_all(&out).unwrap();
    let (every, max, reps) = (opt(a, "--every", 60usize), opt(a, "--max", 12usize), opt(a, "--reps", 1usize));
    let from = opt(a, "--from", String::new());
    let feat = a.iter().any(|x| x == "--feat") && from.is_empty();
    let ins = a[1..].iter().take_while(|x| !x.starts_with("--"));
    let mb = std::env::var("PAM_GPU_MEM_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(4096);
    let mut sam = Sam3::open(&common::models::find("sam3").to_string_lossy(), &Opts::everything(RADIO_BATCH), mb).unwrap_or_else(|e| panic!("{e}"));
    let radio = ["radio/C-RADIOv4-SO400M/model.safetensors", "radio/C-RADIOv4-SO400M/adaptors.safetensors"].map(|p| common::models::find(p).to_string_lossy().into_owned()).join("+") + "#dino_v3_7b";
    let mut vit: Option<gpu::vit::Vit> = None;
    let mut t: [Vec<f64>; 7] = Default::default();
    let mut masks = 0;
    let mut count = 0;
    for p in ins {
        for (name, rgb, w, h) in photos(Path::new(p), every, max) {
            if from.is_empty() && vit.as_ref().is_none_or(|v| (v.w, v.h) != (w, h)) {
                vit = Some(gpu::vit::Vit::open_at(&radio, w, h, RADIO_IN, RADIO_IN).unwrap_or_else(|e| panic!("{e}")));
            }
            let kept: Vec<f32> = if from.is_empty() { vec![] } else { std::fs::read(Path::new(&from).join(format!("{name}.sam3"))).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
            for rep in 0..reps {
                let c = std::time::Instant::now();
                if let Some(v) = &mut vit {
                    v.run(&rgb).unwrap_or_else(|e| panic!("{e}"));
                }
                let c1 = std::time::Instant::now();
                let inst = match &vit {
                    Some(v) => sam.everything_dev(v.head_dev("sam3").unwrap().0, w, h, &RADIO_AMG, None).map(Option::unwrap),
                    None => sam.everything(&kept, w, h, &RADIO_AMG),
                }
                .unwrap_or_else(|e| panic!("{e}"));
                let ms = c1.elapsed().as_secs_f64() * 1e3;
                let (bb, ada) = vit.as_ref().map_or((0.0, 0.0), |v| v.timing());
                let s = sam.timing();
                for (t, x) in t.iter_mut().zip([(c1 - c).as_secs_f64() * 1e3, bb as f64, ada as f64, ms, s.vision as f64, s.decode as f64, s.nms as f64]) {
                    t.push(x);
                }
                if rep > 0 {
                    continue;
                }
                count += 1;
                masks += inst.len();
                let mut b = (inst.len() as u32).to_le_bytes().to_vec();
                for i in &inst {
                    b.extend(i.score.to_le_bytes());
                    [i.x0, i.y0, i.x1, i.y1].iter().for_each(|x| b.extend(x.to_le_bytes()));
                    b.extend(&i.mask);
                }
                std::fs::write(out.join(format!("{name}.seg")), b).unwrap();
                if let Some(v) = vit.as_ref().filter(|_| feat) {
                    let le = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
                    std::fs::write(out.join(format!("{name}.sam3")), le(v.head_feat("sam3").unwrap())).unwrap();
                    std::fs::write(out.join(format!("{name}.look")), le(v.last())).unwrap();
                    std::fs::write(out.join(format!("{name}.pool")), le(v.pooled().unwrap())).unwrap();
                }
            }
        }
    }
    let m = t.each_mut().map(|v| med(v));
    println!(
        "{count} photos, {:.1} masks each, median ms: RADIO {:.0} (backbone {:.0}, heads {:.0}), SAM 3 {:.0} (image side {:.0}, points {:.0}, NMS and masks {:.0}), both {:.0}; SAM 3 GPU {:.0} MB",
        masks as f64 / count.max(1) as f64, m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[0] + m[3], sam.gpu_bytes() as f64 / 1048576.0
    );
}

fn load(p: &Path) -> Vec<Mask> {
    let b = std::fs::read(p).unwrap();
    let at = |i: usize| <[u8; 4]>::try_from(&b[i..i + 4]).unwrap();
    let mut i = 4;
    (0..u32::from_le_bytes(at(0)))
        .map(|_| {
            let score = f32::from_le_bytes(at(i));
            let bx: [i32; 4] = std::array::from_fn(|j| i32::from_le_bytes(at(i + 4 + 4 * j)));
            let n = ((bx[2] - bx[0]).max(0) * (bx[3] - bx[1]).max(0)) as usize;
            let m = b[i + 20..i + 20 + n].to_vec();
            i += 20 + n;
            Mask { score, b: bx, m }
        })
        .collect()
}

fn iou(a: &Mask, b: &Mask) -> f64 {
    let (x0, y0, x1, y1) = (a.b[0].max(b.b[0]), a.b[1].max(b.b[1]), a.b[2].min(b.b[2]), a.b[3].min(b.b[3]));
    let at = |m: &Mask, x: i32, y: i32| m.m[((y - m.b[1]) * (m.b[2] - m.b[0]) + x - m.b[0]) as usize] as usize;
    let mut n = 0;
    for y in y0..y1 {
        for x in x0..x1 {
            n += at(a, x, y) & at(b, x, y);
        }
    }
    let s = |m: &Mask| m.m.iter().map(|&v| v as usize).sum::<usize>();
    let u = s(a) + s(b) - n;
    if u == 0 { 1.0 } else { n as f64 / u as f64 }
}

fn cmp(a: &[String]) {
    let (old, new) = (Path::new(&a[0]), Path::new(&a[1]));
    let thr = opt(a, "--iou", 0.9f64);
    let mut fs: Vec<_> = std::fs::read_dir(old).unwrap().flatten().map(|e| e.file_name()).filter(|f| f.to_string_lossy().ends_with(".seg")).collect();
    fs.sort();
    let (mut n, mut same, mut no, mut nn, mut ious, mut ds) = (0, 0, 0, 0, vec![], 0f64);
    // 짝이 없거나 약한 마스크: (사진, 옛 · 새, 화소, 점수, 가장 좋은 IoU)
    let mut lone: Vec<(String, bool, usize, f32, f64)> = vec![];
    for f in fs {
        if !new.join(&f).exists() {
            continue;
        }
        n += 1;
        let name = f.to_string_lossy().into_owned();
        if std::fs::read(old.join(&f)).unwrap() == std::fs::read(new.join(&f)).unwrap() {
            same += 1;
        }
        let (o, w) = (load(&old.join(&f)), load(&new.join(&f)));
        (no, nn) = (no + o.len(), nn + w.len());
        let mut pairs: Vec<(f64, usize, usize)> = o.iter().enumerate().flat_map(|(i, x)| w.iter().enumerate().map(move |(j, y)| (iou(x, y), i, j))).collect();
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
        let (mut uo, mut uw) = (vec![false; o.len()], vec![false; w.len()]);
        for &(v, i, j) in &pairs {
            if v >= thr && !uo[i] && !uw[j] {
                (uo[i], uw[j]) = (true, true);
                ious.push(v);
                ds = ds.max((o[i].score - w[j].score).abs() as f64);
            }
        }
        let best = |i: usize, old: bool| pairs.iter().filter(|p| if old { p.1 == i } else { p.2 == i }).map(|p| p.0).fold(0.0, f64::max);
        for (u, v, is_old) in [(&uo, &o, true), (&uw, &w, false)] {
            for (i, m) in v.iter().enumerate().filter(|(i, _)| !u[*i]) {
                lone.push((name.clone(), is_old, m.m.iter().map(|&v| v as usize).sum(), m.score, best(i, is_old)));
            }
        }
    }
    ious.sort_by(f64::total_cmp);
    let q = |p: f64| ious.get(((ious.len() as f64 - 1.0) * p) as usize).copied().unwrap_or(f64::NAN);
    println!("{n} photos ({same} byte-identical), masks {no} old, {nn} new; matched at IoU >= {thr}: {}, mean IoU {:.5}, 1st percentile {:.4}, lowest {:.4}, largest score difference {ds:.5}",
        ious.len(), ious.iter().sum::<f64>() / ious.len().max(1) as f64, q(0.01), q(0.0));
    println!("missed {} (only old), extra {} (only new)", lone.iter().filter(|l| l.1).count(), lone.iter().filter(|l| !l.1).count());
    for (f, o, px, s, b) in lone {
        println!("  {} {f}: {px} px, score {s:.3}, best IoU on the other side {b:.3}", if o { "missed" } else { "extra " });
    }
    // RADIO 특징(--feat 로 남긴 것): 행마다 코사인
    for ext in ["sam3", "look"] {
        let (mut lo, mut sum, mut k) = (1f64, 0f64, 0usize);
        for e in std::fs::read_dir(old).unwrap().flatten().filter(|e| e.path().extension().is_some_and(|x| x == ext)) {
            let Ok(b) = std::fs::read(new.join(e.file_name())) else { continue };
            let f = |b: &[u8]| b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64).collect::<Vec<_>>();
            let (x, y) = (f(&std::fs::read(e.path()).unwrap()), f(&b));
            let d = x.len() / (72 * 72);
            for (p, q) in x.chunks(d).zip(y.chunks(d)) {
                let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
                let c = dot(p, q) / (dot(p, p) * dot(q, q)).sqrt();
                (lo, sum, k) = (lo.min(c), sum + c, k + 1);
            }
        }
        if k > 0 {
            println!("{ext} features: cosine per patch mean {:.6}, lowest {lo:.6} ({k} patches)", sum / k as f64);
        }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match a.first().map(String::as_str) {
        Some("run") if a.len() >= 3 => run(&a[1..]),
        Some("cmp") if a.len() >= 3 => cmp(&a[1..]),
        _ => {
            eprintln!("usage: segbench run <out dir> <recording.mmf | photo dir>... [--every 60] [--max 12] [--reps 1] [--feat | --from <dir>]\n       segbench cmp <old dir> <new dir> [--iou 0.9]");
            std::process::exit(2);
        }
    }
}
