//! SAM 3 를 기록 폴더의 사진들(f_*.jpg)에 돌려 프롬프트별 인스턴스 수 · 장면 시간 · GPU 메모리를 적고, 마스크를 칠한 사진을 남긴다.
//!   cargo run --release -p pam-infer --example sam3_run -- <모델 폴더> <프롬프트 파일> <기록 폴더> <출력 폴더> [문턱 0.35] [장면 간격 1]
use infer::sam3::{Opts, Sam3};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 5 {
        eprintln!("usage: sam3_run <model dir> <prompts> <recording dir> <out dir> [thr 0.35] [every 1]");
        std::process::exit(2);
    }
    let thr: f32 = a.get(5).and_then(|v| v.parse().ok()).unwrap_or(0.35);
    let every: usize = a.get(6).and_then(|v| v.parse().ok()).unwrap_or(1);
    let prompts: Vec<String> =
        std::fs::read_to_string(&a[2]).unwrap().lines().map(|l| l.split('@').next().unwrap().trim().to_string()).filter(|l| !l.is_empty() && !l.starts_with('#')).collect();
    let names: Vec<&str> = prompts.iter().map(String::as_str).collect();
    let mb = std::env::var("PAM_GPU_MEM_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(3072);
    let mut m = Sam3::open(&a[1], &Opts::default(), mb).unwrap_or_else(|e| panic!("{e}"));
    let out = std::path::Path::new(&a[4]);
    std::fs::create_dir_all(out).unwrap();
    let mut frames: Vec<_> = std::fs::read_dir(&a[3]).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "jpg")).collect();
    frames.sort();
    let mut per = vec![0usize; prompts.len()];
    let mut ms = vec![];
    for f in frames.iter().step_by(every) {
        let img = image::open(f).unwrap().to_rgb8();
        let (w, h) = (img.width() as usize, img.height() as usize);
        let rgb = img.into_raw();
        let c = std::time::Instant::now();
        let v = m.segment(&rgb, w, h, &names, thr).unwrap_or_else(|e| panic!("{e}"));
        ms.push(c.elapsed().as_secs_f64() * 1e3);
        // 마스크를 인스턴스마다 다른 색으로 반쯤 칠함
        let mut o = rgb.clone();
        let mut line = String::new();
        for (k, i) in v.iter().enumerate() {
            per[i.prompt] += 1;
            line += &format!(" {}:{:.2}", prompts[i.prompt], i.score);
            let col = [(k * 97 % 255) as u8, (k * 57 % 255) as u8 + 60, (k * 151 % 255) as u8];
            let bw = (i.x1 - i.x0) as usize;
            for (j, _) in i.mask.iter().enumerate().filter(|(_, b)| **b != 0) {
                let p = ((i.y0 as usize + j / bw) * w + i.x0 as usize + j % bw) * 3;
                for c in 0..3 {
                    o[p + c] = ((o[p + c] as u16 + col[c] as u16) / 2) as u8;
                }
            }
        }
        let name = f.file_stem().unwrap().to_string_lossy().into_owned();
        image::RgbImage::from_raw(w as u32, h as u32, o).unwrap().save(out.join(format!("{name}.png"))).unwrap();
        println!("{name} {} ms {}{line}", ms.last().unwrap().round(), v.len());
    }
    ms.sort_by(f64::total_cmp);
    let t = m.timing();
    println!("frames {} median {:.0} ms (vision {:.0}, text {:.0}, detect {:.0}) gpu {:.0} MB", ms.len(), ms[ms.len() / 2], t.vision, t.text, t.detect, m.gpu_bytes() as f64 / 1048576.0);
    for (p, n) in prompts.iter().zip(&per) {
        println!("  {p}: {n}");
    }
}
