//! 완성 평가(21 개 시뮬 물체): `ada-cases <safetensors> <케이스 폴더> [--yaws N] [--scales a,b,..] [--no-icp] [--small] [--out 결과.tsv]`
//! 케이스 파일(<이름>.bin): u32 n_obs, u32 n_gt, obs f32 [n][3], gt f32 [m][3], gt_vis u8 [m], cam_f f64 [4](f fy cx cy),
//! cam_p f64 [3], cam_R f64 [3][3](MuJoCo 카메라: x 오른쪽, y 위, z 뒤; 세계 = p + R x), depth u16 [480][640] mm.
//! 지표(mm, shape-complete eval 과 같은 식): 전체 CD, 가려진 부분 CD = (가려진 정답 → 완성 점, 관측 점에서 5 mm 넘게 떨어진 완성 점 → 정답) 평균.
//! 기준선(관측 점만)도 같이 낸다. --small 은 깊이를 160 × 120 으로 줄여 채점(ondevice 와 같은 크기).
use infer::complete::{Completer, View};
use infer::nn::Grid;
use std::sync::Arc;

struct Case {
    name: String,
    obs: Vec<[f32; 3]>,
    gt: Vec<[f32; 3]>,
    vis: Vec<bool>,
    view: View,
}

fn rd<T: Copy>(b: &[u8], at: &mut usize, n: usize, f: impl Fn(&[u8]) -> T, sz: usize) -> Vec<T> {
    let v = b[*at..*at + n * sz].chunks_exact(sz).map(f).collect();
    *at += n * sz;
    v
}

fn load(path: &std::path::Path, small: bool) -> Result<Case, String> {
    let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut at = 0;
    let u32s = rd(&b, &mut at, 2, |c| u32::from_le_bytes(c.try_into().unwrap()), 4);
    let (no, ng) = (u32s[0] as usize, u32s[1] as usize);
    let f32s = |at: &mut usize, n| rd(&b, at, n, |c| f32::from_le_bytes(c.try_into().unwrap()), 4);
    let obs: Vec<[f32; 3]> = f32s(&mut at, no * 3).chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
    let gt: Vec<[f32; 3]> = f32s(&mut at, ng * 3).chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
    let vis: Vec<bool> = b[at..at + ng].iter().map(|&x| x != 0).collect();
    at += ng;
    let f64s = |at: &mut usize, n| rd(&b, at, n, |c| f64::from_le_bytes(c.try_into().unwrap()), 8);
    let k = f64s(&mut at, 4);
    let p = f64s(&mut at, 3);
    let r = f64s(&mut at, 9);
    let d: Vec<u16> = rd(&b, &mut at, 640 * 480, |c| u16::from_le_bytes(c.try_into().unwrap()), 2);
    // OpenCV 카메라: 행 = (R 열 0, −R 열 1, −R 열 2), 화소 중심 −0.5
    let rr = |row: usize, sign: f64| [(sign * r[row]) as f32, (sign * r[3 + row]) as f32, (sign * r[6 + row]) as f32];
    let rcv = [rr(0, 1.0), rr(1, -1.0), rr(2, -1.0)];
    let (dw, dh, s) = if small { (160, 120, 4) } else { (640, 480, 1) };
    // 줄일 때는 칸마다 가장 가까운(작은) 깊이: 빈 곳 판정이 물체 가장자리에서 넉넉하게
    let mut depth = vec![0f32; dw * dh];
    for v in 0..dh {
        for u in 0..dw {
            let mut m = 0u16;
            for y in v * s..(v + 1) * s {
                for x in u * s..(u + 1) * s {
                    let z = d[y * 640 + x];
                    if z > 0 && (m == 0 || z < m) {
                        m = z;
                    }
                }
            }
            depth[v * dw + u] = m as f32 / 1000.0;
        }
    }
    let sc = 1.0 / s as f32;
    let kk = [k[0] as f32 * sc, k[1] as f32 * sc, (k[2] as f32 - 0.5 + 0.5) * sc - 0.5, (k[3] as f32 - 0.5 + 0.5) * sc - 0.5];
    let view = View { r: rcv, c: [p[0] as f32, p[1] as f32, p[2] as f32], k: kk, depth: Arc::new(depth) };
    Ok(Case { name: path.file_stem().unwrap().to_string_lossy().into_owned(), obs, gt, vis, view })
}

/// (전체 CD, 가려진 CD) mm
fn metrics(pred: &[[f32; 3]], c: &Case) -> (f64, f64) {
    let tg = Grid::new(&c.gt, 0.005);
    let tp = Grid::new(pred, 0.005);
    let to = Grid::new(&c.obs, 0.005);
    let d_pg: Vec<f64> = pred.iter().map(|p| tg.nearest(p).unwrap().1 as f64).collect();
    let d_gp: Vec<f64> = c.gt.iter().map(|p| tp.nearest(p).unwrap().1 as f64).collect();
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    let cd = 500.0 * (mean(&d_pg) + mean(&d_gp));
    let hid: Vec<f64> = d_gp.iter().zip(&c.vis).filter(|(_, v)| !**v).map(|(d, _)| *d).collect();
    let newp: Vec<f64> = pred.iter().zip(&d_pg).filter(|(p, _)| to.nearest(p).unwrap().1 > 0.005).map(|(_, d)| *d).collect();
    let comp = 1000.0 * mean(&hid);
    let acc = if newp.is_empty() { comp } else { 1000.0 * mean(&newp) };
    (cd, 0.5 * (comp + acc))
}

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    let get = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let (model, dir) = (a.get(1).ok_or("사용: ada-cases <safetensors> <케이스 폴더>")?, a.get(2).ok_or("케이스 폴더")?);
    let small = a.iter().any(|x| x == "--small");
    let mut files: Vec<_> = std::fs::read_dir(dir).map_err(|e| e.to_string())?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|x| x == "bin")).collect();
    files.sort();
    let (dw, dh) = if small { (160, 120) } else { (640, 480) };
    let mut m = Completer::open(std::path::Path::new(model), 8, dw, dh)?;
    if let Some(y) = get("--yaws") {
        m.opts.yaws = y.parse().map_err(|_| "--yaws")?;
    }
    if let Some(s) = get("--scales") {
        m.opts.scales = s.split(',').map(|x| x.parse().unwrap()).collect();
    }
    m.opts.icp = !a.iter().any(|x| x == "--no-icp");
    let mut rows = vec![];
    let (mut s_base, mut s_cd, mut s_hid, mut s_ms) = (0.0, 0.0, 0.0, vec![]);
    // 예열(그래프 잡기)
    if let Some(f) = files.first() {
        let c = load(f, small)?;
        m.complete(&c.obs, std::slice::from_ref(&c.view), -0.015)?;
    }
    for f in &files {
        let c = load(f, small)?;
        let sh = m.complete(&c.obs, std::slice::from_ref(&c.view), -0.015)?;
        let (_, base_hid) = metrics(&c.obs, &c);
        let (cd, hid) = metrics(&sh.pts, &c);
        println!("{:62} 기준 {:5.1} → 완성 {:5.1} mm(전체 CD {:4.1}) · {:5.1} ms · 방향 {:3.0}° · 크기 {:3.0} mm · fit {:.1} mm · 빈 곳 {:.3}{}",
                 c.name, base_hid, hid, cd, sh.ms, sh.yaw_deg, sh.size_m * 1000.0, sh.fit_mm, sh.viol, if sh.refined { " · ICP" } else { "" });
        rows.push(format!("{}\t{base_hid:.3}\t{hid:.3}\t{cd:.3}\t{:.2}", c.name, sh.ms));
        s_base += base_hid;
        s_hid += hid;
        s_cd += cd;
        s_ms.push(sh.ms);
    }
    let n = files.len().max(1) as f64;
    s_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("\n{} 개: 가려진 부분 CD 기준 {:.1} mm → 완성 {:.1} mm, 전체 CD {:.1} mm, 물체당 중앙 {:.1} ms(최대 {:.1})", files.len(), s_base / n, s_hid / n, s_cd / n,
             s_ms.get(s_ms.len() / 2).copied().unwrap_or(0.0), s_ms.last().copied().unwrap_or(0.0));
    if let Some(p) = get("--out") {
        std::fs::write(p, rows.join("\n") + "\n").map_err(|e| e.to_string())?;
    }
    Ok(())
}
