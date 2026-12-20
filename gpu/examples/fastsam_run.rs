//! FastSAM-x 를 사진들(PNG · JPG)에 돌려 마스크를 파일로 남기고(수치 맞춤 확인용) 장면 시간 · GPU 메모리를 적는다.
//!   cargo run --release -p pam-gpu --example fastsam_run -- <FastSAM-x.safetensors> <사진 폴더> <출력 폴더>
//! 출력 <이름>.bin: 수 u32, 마스크마다 점수 f32 · 상자 xyxy f32×4 · x0 y0 x1 y1 i32×4 · 마스크 u8((x1-x0)·(y1-y0), 행 우선)
use gpu::fastsam;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("usage: fastsam_run <FastSAM-x.safetensors> <image dir> <out dir>");
        std::process::exit(2);
    }
    let out = std::path::Path::new(&a[3]);
    std::fs::create_dir_all(out).unwrap();
    let mut files: Vec<_> = std::fs::read_dir(&a[2]).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "png" || x == "jpg")).collect();
    files.sort();
    let mut seg: Option<gpu::seg::Seg> = None;
    let (mut t_run, mut t_post) = (vec![], vec![]);
    for f in &files {
        let img = image::open(f).unwrap().to_rgb8();
        let (w, h) = (img.width() as usize, img.height() as usize);
        if seg.as_ref().is_none_or(|s| s.prep.src != (w, h)) {
            let c = std::time::Instant::now();
            let s = fastsam::open(&a[1], w, h).unwrap_or_else(|e| panic!("{e}"));
            println!("open {:.1} s, input {}x{}, activations {:.0} MB, weights {:.0} MB, device used {:.0} MB",
                c.elapsed().as_secs_f64(), s.prep.dst.0, s.prep.dst.1, s.act_bytes as f64 / 1048576.0, s.w_bytes as f64 / 1048576.0, gpu_used_mb());
            seg = Some(s);
        }
        let s = seg.as_mut().unwrap();
        let hd = fastsam::Heads::of(s);
        let c = std::time::Instant::now();
        let buf = s.run(img.as_raw()).unwrap_or_else(|e| panic!("{e}")).to_vec();
        t_run.push(c.elapsed().as_secs_f64() * 1e3);
        let c = std::time::Instant::now();
        let v = fastsam::post(&buf, &hd, w, h, fastsam::CONF, fastsam::IOU);
        t_post.push(c.elapsed().as_secs_f64() * 1e3);
        let mut b = (v.len() as u32).to_le_bytes().to_vec();
        for i in &v {
            b.extend(i.score.to_le_bytes());
            i.bbox.iter().for_each(|x| b.extend(x.to_le_bytes()));
            [i.x0, i.y0, i.x1, i.y1].iter().for_each(|x| b.extend(x.to_le_bytes()));
            b.extend(i.mask.iter().map(|&m| m as u8));
        }
        std::fs::write(out.join(format!("{}.bin", f.file_stem().unwrap().to_string_lossy())), b).unwrap();
        println!("{} {} masks, gpu {:.1} ms, post {:.1} ms", f.file_name().unwrap().to_string_lossy(), v.len(), t_run.last().unwrap(), t_post.last().unwrap());
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    println!("median gpu {:.1} ms, post {:.1} ms over {} frames", med(&mut t_run), med(&mut t_post), files.len());
}

/// 장치 메모리 사용(MB, 장치 전체 = nvidia-smi 와 같은 값)
fn gpu_used_mb() -> f64 {
    let o = std::process::Command::new("nvidia-smi").args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"]).output();
    o.ok().and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse().ok()).unwrap_or(f64::NAN)
}
