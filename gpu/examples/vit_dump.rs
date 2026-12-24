//! RADIO 패치 특징 내보내기(수치 일치 확인 · 시간 재기): vit_dump <등뼈.safetensors[+적응 머리.safetensors]> <rgb8 원시 파일> <w> <h> <출력 f32 파일> [반복 수]
//! 출력 = 길이 1 패치 특징 [h/16 · w/16][dim] (f32 LE), 적응 머리가 있으면 <출력>.<선생>.feat · .summary(raw). 반복 수가 있으면 run 한 번의 평균 시간(ms)을 찍는다
fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 6 {
        eprintln!("vit_dump <model.safetensors> <rgb8 raw> <w> <h> <out.f32> [반복]");
        std::process::exit(2);
    }
    let (w, h): (usize, usize) = (a[3].parse().unwrap(), a[4].parse().unwrap());
    let rgb = std::fs::read(&a[2]).unwrap();
    // VIT_NET=<nw>x<nh>: 처리 크기(사진을 늘려 돌림, SAM3 는 1152x1152)
    let (nw, nh) = std::env::var("VIT_NET").ok().and_then(|v| v.split_once('x').map(|(x, y)| (x.parse().unwrap(), y.parse().unwrap()))).unwrap_or((w, h));
    let mut d = gpu::vit::Vit::open_at(&a[1], w, h, nw, nh).unwrap_or_else(|e| panic!("{e}"));
    d.run(&rgb).unwrap();
    let put = |p: &str, v: &[f32]| std::fs::write(p, v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    put(&a[5], d.last());
    // 적응 머리 출력(raw): <출력>.<선생>.feat · .summary
    for hd in d.heads() {
        if let Some(v) = d.head_feat(&hd.name) {
            put(&format!("{}.{}.feat", a[5], hd.name), v);
        }
        if let Some(v) = hd.summary {
            put(&format!("{}.{}.summary", a[5], hd.name), v);
        }
    }
    if let Some(n) = a.get(6).map(|s| s.parse::<usize>().unwrap()) {
        let t = std::time::Instant::now();
        for _ in 0..n {
            d.run(&rgb).unwrap();
        }
        let (bb, ada) = d.timing();
        println!("run {:.2} ms (last run on the GPU: backbone {bb:.1} ms, adaptor heads {ada:.1} ms)", t.elapsed().as_secs_f64() * 1e3 / n as f64);
        let t = std::time::Instant::now();
        d.keep(0).unwrap();
        d.keep(1).unwrap();
        for _ in 0..n {
            d.prop(2, 12).unwrap();
        }
        println!("prop {:.2} ms", t.elapsed().as_secs_f64() * 1e3 / n as f64);
    }
}
