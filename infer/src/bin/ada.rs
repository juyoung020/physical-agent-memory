//! AdaPoinTr 확인 · 재기: `ada <safetensors> [--in x.bin --out y.bin] [--batch B] [--iters N] [--eager]`
//! x.bin = f32 [B][2048][3](리틀 엔디언), y.bin = f32 [B][16384][3]. 입력이 없으면 무작위 점으로 시간만 잰다.
use infer::{ADA_IN, ADA_OUT, Ada, Pinned};
use std::time::Instant;

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    let get = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let model = a.get(1).ok_or("사용: ada <safetensors> [--in x.bin --out y.bin] [--batch B] [--iters N] [--eager]")?;
    let eager = a.iter().any(|x| x == "--eager");
    let input: Option<Vec<f32>> = get("--in").map(|p| std::fs::read(&p).map(|b| b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())).transpose().map_err(|e| e.to_string())?;
    let b = match &input {
        Some(v) => v.len() / (ADA_IN * 3),
        None => get("--batch").map_or(8, |s| s.parse().unwrap()),
    };
    let iters: usize = get("--iters").map_or(20, |s| s.parse().unwrap());
    let (u0, _) = infer::mem_mb();
    let t0 = Instant::now();
    let mut m = Ada::open(std::path::Path::new(model), b)?;
    eprintln!("불러오기 {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    let mut x = Pinned::<f32>::new(b * ADA_IN * 3)?;
    match &input {
        Some(v) => x.copy_from_slice(v),
        None => {
            let mut s = 12345u32;
            for v in x.iter_mut() {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                *v = (s as f32 / u32::MAX as f32) - 0.5;
            }
        }
    }
    let mut y = Pinned::<f32>::new(b * ADA_OUT * 3)?;
    // 확인용: --rank r.bin(i32 [B][512]) 이면 그 순위로(그래프 없이)
    let eager = eager || get("--rank").is_some();
    if let Some(p) = get("--rank") {
        let r: Vec<i32> = std::fs::read(&p).map_err(|e| e.to_string())?.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
        m.debug_rank(Some(&r), b);
    }
    // 처음 한 번(그래프 잡기 · 예열)
    let t1 = Instant::now();
    m.upload(&x, b)?;
    m.forward(b, eager)?;
    m.sync()?;
    eprintln!("첫 실행(그래프 잡기 포함) {:.1} ms", t1.elapsed().as_secs_f64() * 1e3);
    let mut ts = vec![];
    for _ in 0..iters {
        let t = Instant::now();
        m.upload(&x, b)?;
        m.forward(b, eager)?;
        m.download(&mut y, b)?;
        m.sync()?;
        ts.push(t.elapsed().as_secs_f64() * 1e3);
    }
    ts.sort_by(|p, q| p.partial_cmp(q).unwrap());
    let (u1, _) = infer::mem_mb();
    println!("배치 {b}: 중앙 {:.2} ms(최소 {:.2}) = 표본당 {:.2} ms, 장치 메모리 +{:.0} MB", ts[ts.len() / 2], ts[0], ts[ts.len() / 2] / b as f64, u1 - u0);
    if let Some(p) = get("--dump") {
        for (w, name) in [(0, "coarse"), (1, "score"), (2, "gf"), (3, "fps"), (4, "knn")] {
            let v = m.debug_get(w, b);
            std::fs::write(format!("{p}_{name}.bin"), v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).map_err(|e| e.to_string())?;
        }
    }
    if let Some(p) = get("--out") {
        let bytes: Vec<u8> = y[..b * ADA_OUT * 3].iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(&p, bytes).map_err(|e| e.to_string())?;
    }
    Ok(())
}
