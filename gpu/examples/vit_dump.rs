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
    // VIT_SHARE=<nw>x<nh>: 같은 가중치를 나눠 쓰는 작은 인스턴스가 따로 연 것과 같은 특징을 내는지 · 시간
    if let Some((nw, nh)) = std::env::var("VIT_SHARE").ok().and_then(|v| v.split_once('x').map(|(x, y)| (x.parse().unwrap(), y.parse().unwrap()))) {
        let mut s = d.share(w, h, nw, nh).unwrap();
        let a1 = s.run(&rgb).unwrap().to_vec();
        let mut o = gpu::vit::Vit::open_at(&a[1], w, h, nw, nh).unwrap();
        let b1 = o.run(&rgb).unwrap();
        println!("나눠 쓴 특징과 가장 큰 차 {:.2e}", a1.iter().zip(b1).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max));
        let t = std::time::Instant::now();
        for _ in 0..20 {
            s.run(&rgb).unwrap();
        }
        println!("나눠 쓴 run {:.1} ms", t.elapsed().as_secs_f64() * 50.0);
    }
    let f = d.run(&rgb).unwrap().to_vec();
    let put = |p: &str, v: &[f32]| std::fs::write(p, v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    put(&a[5], &f);
    // 적응 머리 출력(raw): <출력>.<선생>.feat · .summary
    for hd in d.heads() {
        if let Some(v) = hd.feat {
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
