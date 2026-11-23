//! 확인용: 한 장면의 깊이 파일에서 지우개(정답 자리) 둘레 점들의 책상 위 높이 분포와 높이 지도(PGM)를 낸다.
//! usage: mvpeek <depth.dl> <episode dir> <step> <out.pgm>
#[path = "util/mod.rs"]
mod util;
use std::io::{Read, Seek, SeekFrom, Write};
fn half(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as u32, (h & 0x3ff) as u32);
    let v = if e == 0 { (m as f32) * 2f32.powi(-24) } else if e == 31 { f32::INFINITY } else { f32::from_bits(((e + 112) << 23) | (m << 13)) };
    if s == 1 { -v } else { v }
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let ep = util::load_ep(std::path::Path::new(&a[2]));
    let step: usize = a[3].parse().unwrap();
    let key = util::rgb_path(&ep, step).to_string_lossy().into_owned();
    let mut f = std::fs::File::open(util::home(&a[1])).unwrap();
    let mut head = [0u8; 12];
    f.read_exact(&mut head).unwrap();
    let n = u32::from_le_bytes(head[8..12].try_into().unwrap());
    let mut pos = 12u64;
    let mut found = None;
    for _ in 0..n {
        let mut b4 = [0u8; 4];
        f.read_exact(&mut b4).unwrap();
        let nl = u32::from_le_bytes(b4) as usize;
        let mut name = vec![0u8; nl];
        f.read_exact(&mut name).unwrap();
        let mut hw = [0u8; 4];
        f.read_exact(&mut hw).unwrap();
        let (h, w) = (u16::from_le_bytes([hw[0], hw[1]]) as usize, u16::from_le_bytes([hw[2], hw[3]]) as usize);
        pos += 8 + nl as u64;
        if String::from_utf8_lossy(&name) == key {
            found = Some((pos, h, w));
            break;
        }
        pos += (h * w * 3) as u64;
        f.seek(SeekFrom::Start(pos)).unwrap();
    }
    let (off, h, w) = found.expect("frame not in file");
    let mut b = vec![0u8; h * w * 2];
    f.seek(SeekFrom::Start(off)).unwrap();
    f.read_exact(&mut b).unwrap();
    let d: Vec<f32> = b.chunks_exact(2).map(|c| half(u16::from_le_bytes([c[0], c[1]]))).collect();
    let r = util::robot();
    let cam = util::cam_at(&r, &ep, step, kin::CAM_LAG_S);
    let intr = r.intrinsics(640, 480);
    let mut img = vec![0u8; 640 * 480];
    let mut near = vec![];
    for v in 0..480 {
        for u in 0..640 {
            let z = d[(v * h / 480) * w + u * w / 640] as f64;
            let (uf, vf) = (u as f64 + 0.5, v as f64 + 0.5);
            let pc = [(uf - intr.cx) / intr.f * z, -(vf - intr.cy) / intr.f * z, -z];
            let p = kin::add(cam.p, kin::mv(&cam.r, pc));
            let hh = p[2] - kin::DESK_Z;
            img[v * 640 + u] = ((hh * 1000.0 * 8.0) + 64.0).clamp(0.0, 255.0) as u8; // 1 mm = 8 단계, 책상 = 64
            if ((p[0] - ep.eraser_ctr[0]).powi(2) + (p[1] - ep.eraser_ctr[1]).powi(2)).sqrt() < 0.05 {
                near.push(hh * 1000.0);
            }
        }
    }
    near.sort_by(|a, b| a.total_cmp(b));
    let q = |p: f64| near[((near.len() - 1) as f64 * p) as usize];
    println!("cam z {:.3} | {} pts within 5 cm of GT: height mm p10 {:.1} p50 {:.1} p90 {:.1} p98 {:.1}", cam.p[2], near.len(), q(0.1), q(0.5), q(0.9), q(0.98));
    let mut o = std::fs::File::create(&a[4]).unwrap();
    write!(o, "P5\n640 480\n255\n").unwrap();
    o.write_all(&img).unwrap();
}
