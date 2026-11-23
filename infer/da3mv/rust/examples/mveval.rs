//! 깊이 정확도(실물 데모): 책상 평면 AbsRel(0.10–0.35 m) · 지우개 윗면 높이(정답 12 mm) · 지우개 크기(정답 72 × 27 × 12 mm).
//! 지우개 자리는 meta.json 의 eraser_ctr · eraser_short(정답)에서 상자를 만들어 화면에 투영한다(분할에 기대지 않음).
//! 깊이 파일은 DA3L0001(PAM Da3File 형식). 방법마다 "raw"(그대로) 또는 "fit"(책상 화소 선형 맞춤, PAM align 과 같은 식).
//! usage: mveval <demo root> <name=path.dl:raw|fit> ...
#[path = "util/mod.rs"]
mod util;
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};

const L: f64 = 0.072;
const W: f64 = 0.027;
const HGT: f64 = 0.012;

struct Dl {
    f: std::fs::File,
    idx: HashMap<String, (u64, usize, usize)>,
}
impl Dl {
    fn open(p: &str) -> Dl {
        let mut f = std::fs::File::open(p).unwrap_or_else(|e| panic!("{p}: {e}"));
        let mut head = [0u8; 12];
        f.read_exact(&mut head).unwrap();
        assert_eq!(&head[..8], b"DA3L0001");
        let n = u32::from_le_bytes(head[8..12].try_into().unwrap()) as usize;
        let mut idx = HashMap::new();
        let mut pos = 12u64;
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
            idx.insert(String::from_utf8_lossy(&name).into_owned(), (pos, h, w));
            pos += (h * w * 3) as u64;
            f.seek(SeekFrom::Start(pos)).unwrap();
        }
        Dl { f, idx }
    }
    fn get(&mut self, k: &str) -> Option<(Vec<f32>, usize, usize)> {
        let &(off, h, w) = self.idx.get(k)?;
        let mut b = vec![0u8; h * w * 2];
        self.f.seek(SeekFrom::Start(off)).ok()?;
        self.f.read_exact(&mut b).ok()?;
        Some((b.chunks_exact(2).map(|c| half(u16::from_le_bytes([c[0], c[1]]))).collect(), w, h))
    }
}
fn half(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as u32, (h & 0x3ff) as u32);
    let v = if e == 0 { (m as f32) * 2f32.powi(-24) } else if e == 31 { f32::INFINITY } else { f32::from_bits(((e + 112) << 23) | (m << 13)) };
    if s == 1 { -v } else { v }
}

fn med(v: &mut Vec<f64>) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}
fn pct(v: &[f64], p: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    s[((s.len() - 1) as f64 * p).round() as usize]
}

/// 평면 광축 거리(책상 z = DESK_Z), 없으면 0
fn plane_z(cam: &kin::Pose, intr: &kin::Intr, u: f64, v: f64) -> f64 {
    let d = intr.ray(cam, u, v);
    if d[2] > -0.02 {
        return 0.0;
    }
    let t = (kin::DESK_Z - cam.p[2]) / d[2];
    -kin::mtv(&cam.r, kin::scale(d, t))[2]
}
fn point(cam: &kin::Pose, intr: &kin::Intr, u: f64, v: f64, z: f64) -> kin::V3 {
    let pc = [(u - intr.cx) / intr.f * z, -(v - intr.cy) / intr.f * z, -z];
    kin::add(cam.p, kin::mv(&cam.r, pc))
}

#[derive(Default)]
struct Acc {
    desk: Vec<f64>,
    ratio: Vec<f64>,
    h_err: Vec<f64>,
    size: Vec<[f64; 3]>,
    ep_h: HashMap<String, Vec<f64>>,
    ep_size: HashMap<String, Vec<[f64; 3]>>,
    n: usize,
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let root = util::home(&a[1]);
    let mut methods: Vec<(String, Dl, bool, Acc)> = a[2..]
        .iter()
        .map(|s| {
            let (name, rest) = s.split_once('=').unwrap();
            let (p, mode) = rest.rsplit_once(':').unwrap();
            (name.to_string(), Dl::open(&util::home(p).to_string_lossy()), mode == "fit", Acc::default())
        })
        .collect();
    let r = util::robot();
    let sm = kin::SelfMask::new(&r, &util::home("~/skillarm/models/so101/assets"), &["gripper", "moving_jaw_so101_v1"], 4).unwrap();
    let mut eps: Vec<_> = std::fs::read_dir(&root).unwrap().flatten().map(|d| d.path()).filter(|p| p.join("meta.json").exists()).collect();
    eps.sort();
    let mut frames = 0;
    for e in &eps {
        let ep = util::load_ep(e);
        let m: serde_json::Value = serde_json::from_slice(&std::fs::read(e.join("meta.json")).unwrap()).unwrap();
        let sh = [m["eraser_short"][0].as_f64().unwrap(), m["eraser_short"][1].as_f64().unwrap()];
        let lo = [-sh[1], sh[0]];
        let c = ep.eraser_ctr;
        // 지우개 틀 좌표(긴 축 a, 짧은 축 b)
        let to_local = |p: kin::V3| -> (f64, f64) {
            let (dx, dy) = (p[0] - c[0], p[1] - c[1]);
            (dx * lo[0] + dy * lo[1], dx * sh[0] + dy * sh[1])
        };
        for step in (0..ep.state.len()).step_by(6) {
            let p = util::rgb_path(&ep, step);
            let key = p.to_string_lossy().into_owned();
            if ep.phase[step] > 1 || !p.exists() {
                continue;
            }
            let cam = util::cam_at(&r, &ep, step, kin::CAM_LAG_S);
            if cam.p[2] - kin::DESK_Z < 0.06 || -cam.r[2][2] > -0.34 {
                continue;
            }
            let q = kin::rec_to_rad(&ep.state[step.saturating_sub((kin::CAM_LAG_S * 30.0).round() as usize)]);
            let intr = r.intrinsics(640, 480);
            let selfm = sm.mask(&r, q[5], &intr);
            let mw = 640 / sm.scale;
            let is_self = |u: usize, v: usize| selfm[(v / sm.scale) * mw + u / sm.scale] == 1;
            // 정답 윗면 화소(투영 상자 윗면 안, 가장자리 3 mm 안쪽) · 책상 화소(지우개에서 6 cm 밖)
            let mut top = vec![];
            let mut desk = vec![];
            let mut near = vec![];
            for v in (2..480).step_by(4) {
                for u in (2..640).step_by(4) {
                    if is_self(u, v) {
                        continue;
                    }
                    let (uf, vf) = (u as f64 + 0.5, v as f64 + 0.5);
                    // 윗면 평면 z = DESK_Z + 12 mm 와 광선 교점
                    let d = intr.ray(&cam, uf, vf);
                    if d[2] > -0.02 {
                        continue;
                    }
                    let t = (kin::DESK_Z + HGT - cam.p[2]) / d[2];
                    let pt = kin::add(cam.p, kin::scale(d, t));
                    let (la, lb) = to_local(pt);
                    if la.abs() < L / 2.0 - 0.004 && lb.abs() < W / 2.0 - 0.004 {
                        top.push((u, v));
                    }
                    let pz = plane_z(&cam, &intr, uf, vf);
                    if pz <= 0.0 {
                        continue;
                    }
                    let pd = point(&cam, &intr, uf, vf, pz);
                    let (la, lb) = to_local(pd);
                    if la.abs() < L / 2.0 + 0.02 && lb.abs() < W / 2.0 + 0.02 {
                        near.push((u, v));
                    }
                    if (0.10..0.35).contains(&pz) && kin::norm([pd[0] - c[0], pd[1] - c[1], 0.0]) > 0.06 {
                        desk.push((u, v, pz));
                    }
                }
            }
            if top.len() < 20 || desk.len() < 60 {
                continue;
            }
            frames += 1;
            for (_, dl, fit, acc) in methods.iter_mut() {
                let Some((raw, ow, oh)) = dl.get(&key) else { continue };
                let samp = |u: usize, v: usize| raw[((v * oh / 480).min(oh - 1)) * ow + (u * ow / 640).min(ow - 1)] as f64;
                // 맞춤: 짝수 칸 책상 화소로 a·m + b ≈ 평면 깊이(두 번째는 잔차 상위 20 % 뺌)
                let (mut aa, mut bb) = (1.0, 0.0);
                if *fit {
                    let pts: Vec<(f64, f64)> = desk.iter().filter(|(u, v, _)| ((u / 8) + (v / 8)) % 2 == 0).map(|&(u, v, pz)| (samp(u, v), pz)).collect();
                    let lsq = |ps: &Vec<(f64, f64)>| {
                        let n = ps.len() as f64;
                        let (sm_, st, smm, smt) = ps.iter().fold((0.0, 0.0, 0.0, 0.0), |a, p| (a.0 + p.0, a.1 + p.1, a.2 + p.0 * p.0, a.3 + p.0 * p.1));
                        let a = (n * smt - sm_ * st) / (n * smm - sm_ * sm_).max(1e-12);
                        (a, (st - a * sm_) / n)
                    };
                    let (a0, b0) = lsq(&pts);
                    let res: Vec<f64> = pts.iter().map(|p| (a0 * p.0 + b0 - p.1).abs()).collect();
                    let cut = pct(&res, 0.8);
                    let keep: Vec<(f64, f64)> = pts.iter().zip(&res).filter(|(_, r)| **r <= cut).map(|(p, _)| *p).collect();
                    (aa, bb) = lsq(&keep);
                }
                let z = |u: usize, v: usize| aa * samp(u, v) + bb;
                acc.n += 1;
                let mut rs = vec![];
                for &(u, v, pz) in desk.iter().filter(|(u, v, _)| !*fit || ((u / 8) + (v / 8)) % 2 == 1) {
                    acc.desk.push((z(u, v) - pz).abs() / pz);
                    rs.push(z(u, v) / pz);
                }
                acc.ratio.push(med(&mut rs));
                let mut hs: Vec<f64> = top.iter().map(|&(u, v)| point(&cam, &intr, u as f64 + 0.5, v as f64 + 0.5, z(u, v))[2] - kin::DESK_Z).collect();
                let h = med(&mut hs);
                acc.h_err.push((h - HGT).abs() * 1000.0);
                acc.ep_h.entry(key[..key.rfind('/').unwrap()].to_string()).or_default().push(h);
                // 크기: 지우개 둘레 화소의 3D 점 중 책상 위 5 mm 넘는 것 → 정답 축에 대한 범위(2–98 %) · 높이 95 %
                let pts: Vec<kin::V3> = near
                    .iter()
                    .map(|&(u, v)| point(&cam, &intr, u as f64 + 0.5, v as f64 + 0.5, z(u, v)))
                    .filter(|p| p[2] - kin::DESK_Z > 0.005 && p[2] - kin::DESK_Z < 0.05)
                    .collect();
                if pts.len() >= 20 {
                    let la: Vec<f64> = pts.iter().map(|p| to_local(*p).0).collect();
                    let lb: Vec<f64> = pts.iter().map(|p| to_local(*p).1).collect();
                    let hz: Vec<f64> = pts.iter().map(|p| p[2] - kin::DESK_Z).collect();
                    let s = [(pct(&la, 0.98) - pct(&la, 0.02)) * 1000.0, (pct(&lb, 0.98) - pct(&lb, 0.02)) * 1000.0, pct(&hz, 0.95) * 1000.0];
                    acc.size.push(s);
                    acc.ep_size.entry(key[..key.rfind('/').unwrap()].to_string()).or_default().push(s);
                }
            }
        }
    }
    println!("장면 {frames}");
    for (name, _, _, acc) in methods.iter() {
        if !acc.ratio.is_empty() {
            eprintln!("{name}: 장면별 책상 깊이 비(모델/FK) p10 {:.3} p50 {:.3} p90 {:.3}", pct(&acc.ratio, 0.1), pct(&acc.ratio, 0.5), pct(&acc.ratio, 0.9));
        }
    }
    println!("| 방법 | 책상 AbsRel(0.10–0.35 m) | 윗면 높이 오차 mm(장면) | 윗면 높이 오차 mm(에피소드 중앙) | 크기 mm 길이 × 폭 × 높이(장면 중앙) | 크기 오차 mm(장면 중앙, L · W · H) | 장면 |");
    println!("|---|---|---|---|---|---|---|");
    for (name, _, _, acc) in methods.iter_mut() {
        let mut ep_err: Vec<f64> = acc.ep_h.values().filter(|v| v.len() >= 3).map(|v| (med(&mut v.clone()) - HGT).abs() * 1000.0).collect();
        let col = |k: usize| acc.size.iter().map(|s| s[k]).collect::<Vec<f64>>();
        let errs = |k: usize, gt: f64| acc.size.iter().map(|s| (s[k] - gt).abs()).collect::<Vec<f64>>();
        println!(
            "| {name} | {:.3} | {:.1} | {:.1} | {:.0} × {:.0} × {:.0} | {:.0} · {:.0} · {:.0} | {} |",
            med(&mut acc.desk),
            med(&mut acc.h_err),
            med(&mut ep_err),
            med(&mut col(0)),
            med(&mut col(1)),
            med(&mut col(2)),
            med(&mut errs(0, 72.0)),
            med(&mut errs(1, 27.0)),
            med(&mut errs(2, 12.0)),
            acc.n
        );
    }
}
