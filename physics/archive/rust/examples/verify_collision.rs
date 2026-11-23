//! 충돌 검출을 MuJoCo C (refdump/collide_dump) 와 비교한다.
//!   verify_collision mkstl <dir>                 시험용 볼록 메시 STL 을 만든다
//!   verify_collision scen <xml> <out> <n> <seed> 무작위 자세 시나리오
//!   verify_collision cmp <xml> <scen> <ref>      Rust 결과와 기준 덤프 비교 (도형 쌍별 표)

use pam_physics::collision::collision;
use pam_physics::smooth::kinematics;
use pam_physics::{Data, Model};
use std::collections::BTreeMap;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
    fn u(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.next()
    }
    fn quat(&mut self) -> [f64; 4] {
        let (u1, u2, u3) = (self.next(), self.next(), self.next());
        let a = (1.0 - u1).sqrt();
        let b = u1.sqrt();
        let t2 = 2.0 * std::f64::consts::PI;
        [a * (t2 * u2).sin(), a * (t2 * u2).cos(), b * (t2 * u3).sin(), b * (t2 * u3).cos()]
    }
}

fn write_stl(path: &str, tris: &[[[f32; 3]; 3]]) {
    let mut b = vec![0u8; 80];
    b.extend((tris.len() as u32).to_le_bytes());
    for t in tris {
        b.extend([0u8; 12]);
        for v in t {
            for c in v {
                b.extend(c.to_le_bytes());
            }
        }
        b.extend([0u8; 2]);
    }
    std::fs::write(path, b).unwrap();
}

/// 점 집합의 볼록 껍질 삼각형 (crate 의 quickhull 사용)
fn hull_tris(pts: &[f64]) -> Vec<[[f32; 3]; 3]> {
    let g = pam_physics::mesh::make_graph(pts, pts.len() / 3, -1).unwrap();
    let (nv, nf) = (g[0] as usize, g[1] as usize);
    let fo = 2 + 3 * nv + 3 * nf;
    (0..nf)
        .map(|i| {
            let mut t = [[0f32; 3]; 3];
            for k in 0..3 {
                let p = g[fo + 3 * i + k] as usize;
                t[k] = [pts[3 * p] as f32, pts[3 * p + 1] as f32, pts[3 * p + 2] as f32];
            }
            t
        })
        .collect()
}

fn mkstl(dir: &str) {
    // 불규칙 8각 기둥 (윗면 · 아랫면이 다각형)
    let mut p = Vec::new();
    for k in 0..8 {
        let a = 2.0 * std::f64::consts::PI * k as f64 / 8.0 + 0.07 * (k % 3) as f64;
        let r = 0.022 + 0.003 * ((k * 7) % 5) as f64 / 5.0;
        for z in [-0.03, 0.03] {
            p.extend([r * a.cos(), 0.8 * r * a.sin(), z]);
        }
    }
    write_stl(&format!("{dir}/prism.stl"), &hull_tris(&p));
    // 불규칙 8면체
    let o = [0.03, 0.0, 0.0, -0.025, 0.002, 0.0, 0.0, 0.02, 0.001, 0.003, -0.022, 0.0, 0.0, 0.0, 0.018, 0.002, -0.001, -0.026];
    write_stl(&format!("{dir}/octa.stl"), &hull_tris(&o));
    // 타원체 위 무작위 점 40 개
    let mut r = Rng(7);
    let mut b = Vec::new();
    for _ in 0..40 {
        let q = r.quat();
        let v = [q[1], q[2], q[3]];
        let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        b.extend([0.03 * v[0] / n, 0.02 * v[1] / n, 0.015 * v[2] / n]);
    }
    write_stl(&format!("{dir}/blob.stl"), &hull_tris(&b));
}

fn scen(xml: &str, out: &str, n: usize, seed: u64) {
    let m = Model::from_mjcf(xml).unwrap();
    let mut d = Data::new(&m);
    let mut r = Rng(seed);
    let mut s = String::new();
    // 자유 관절 qpos 주소와 대략 크기 (geom rbound 최대)
    let mut free: Vec<(usize, f64)> = Vec::new();
    for j in 0..m.njnt {
        if m.jnt_type[j] == 0 {
            let b = m.jnt_bodyid[j] as usize;
            let a = m.body_geomadr[b] as usize;
            let rb = (a..a + m.body_geomnum[b] as usize).map(|g| m.geom_rbound[g]).fold(0.0, f64::max);
            free.push((m.jnt_qposadr[j] as usize, rb));
        }
    }
    let grip = m.site_id("gripperframe").unwrap();
    for c in 0..n {
        let kind = c % 3;
        // 팔 관절
        for j in 0..m.njnt {
            if m.jnt_type[j] == 3 {
                let q = if kind == 2 { r.u(m.jnt_range[2 * j] * 0.8, m.jnt_range[2 * j + 1] * 0.8) } else { 0.0 };
                d.qpos[m.jnt_qposadr[j] as usize] = q;
            }
        }
        kinematics(&m, &mut d);
        let gp = [d.site_xpos[3 * grip], d.site_xpos[3 * grip + 1], d.site_xpos[3 * grip + 2]];
        let center = match kind {
            0 => [r.u(0.15, 0.3), r.u(-0.1, 0.1), 0.0],
            1 => [r.u(0.15, 0.3), r.u(-0.1, 0.1), r.u(0.02, 0.05)],
            _ => gp,
        };
        for (i, &(qa, rb)) in free.iter().enumerate() {
            let (pos, quat) = match kind {
                0 => {
                    let ang = 2.0 * std::f64::consts::PI * i as f64 / free.len() as f64;
                    let q = if i % 2 == 0 { r.quat() } else { [1.0, 0.0, 0.0, 0.0] };
                    ([center[0] + 0.12 * ang.cos(), center[1] + 0.12 * ang.sin(), r.u(0.3, 1.0) * rb], q)
                }
                _ => ([center[0] + r.u(-0.04, 0.04), center[1] + r.u(-0.04, 0.04), center[2] + r.u(-0.03, 0.03)], r.quat()),
            };
            for k in 0..3 {
                d.qpos[qa + k] = pos[k];
            }
            for k in 0..4 {
                d.qpos[qa + 3 + k] = quat[k];
            }
        }
        for i in 0..m.nq {
            s += &format!("qpos {i} {:.17e}\n", d.qpos[i]);
        }
        s += "kin\ndump\n";
    }
    std::fs::write(out, s).unwrap();
}

fn tname(t: i32) -> &'static str {
    match t {
        0 => "plane",
        2 => "sphere",
        3 => "capsule",
        4 => "ellipsoid",
        5 => "cylinder",
        6 => "box",
        7 => "mesh",
        _ => "?",
    }
}

#[derive(Default)]
struct Stat {
    pairs: usize,
    pairs_ok: usize,
    con: usize,
    dist: f64,
    pos: f64,
    frame: f64,
    param: f64,
}

fn cmp(xml: &str, scen_p: &str, refp: &str) {
    let m = Model::from_mjcf(xml).unwrap();
    let mut d = Data::new(&m);
    let reft = std::fs::read_to_string(refp).unwrap();
    let mut rl = reft.lines();
    let mut stats: BTreeMap<String, Stat> = BTreeMap::new();
    let mut ndump = 0;
    let mut nbad = 0;
    let (mut tot_r, mut tot_c) = (0, 0);
    for line in std::fs::read_to_string(scen_p).unwrap().lines() {
        let t: Vec<&str> = line.split_whitespace().collect();
        match t.first().copied() {
            Some("qpos") => d.qpos[t[1].parse::<usize>().unwrap()] = t[2].parse().unwrap(),
            Some("kin") => {
                kinematics(&m, &mut d);
                collision(&m, &mut d);
            }
            Some("dump") => {
                ndump += 1;
                let n: usize = rl.next().unwrap().split_whitespace().nth(1).unwrap().parse().unwrap();
                let refc: Vec<Vec<f64>> = (0..n).map(|_| rl.next().unwrap().split_whitespace().map(|x| x.parse().unwrap()).collect()).collect();
                tot_r += d.contact.len();
                tot_c += n;
                // geom 쌍별로 묶어 비교 (쌍 순서 확인 포함)
                let key = |g1: i32, g2: i32| format!("{}-{}", tname(m.geom_type[g1 as usize]), tname(m.geom_type[g2 as usize]));
                let mut cg: Vec<(i32, i32)> = refc.iter().map(|c| (c[0] as i32, c[1] as i32)).collect();
                cg.dedup();
                let mut rg: Vec<(i32, i32)> = d.contact.iter().map(|c| (c.geom[0], c.geom[1])).collect();
                rg.dedup();
                if cg != rg {
                    nbad += 1;
                    if nbad <= 5 {
                        println!("dump {ndump}: 쌍 목록 다름\n  C   {cg:?}\n  Rust {rg:?}");
                    }
                }
                for &(g1, g2) in &cg {
                    let st = stats.entry(key(g1, g2)).or_default();
                    st.pairs += 1;
                    let a: Vec<&Vec<f64>> = refc.iter().filter(|c| c[0] as i32 == g1 && c[1] as i32 == g2).collect();
                    let b: Vec<&pam_physics::Contact> = d.contact.iter().filter(|c| c.geom == [g1, g2]).collect();
                    st.con += a.len();
                    if a.len() != b.len() {
                        if nbad < 20 {
                            println!("dump {ndump}: {} g{g1}-g{g2} 접촉 수 C={} Rust={}", key(g1, g2), a.len(), b.len());
                        }
                        nbad += 1;
                        continue;
                    }
                    st.pairs_ok += 1;
                    for (c, r) in a.iter().zip(&b) {
                        st.dist = st.dist.max((c[4] - r.dist).abs());
                        for k in 0..3 {
                            st.pos = st.pos.max((c[5 + k] - r.pos[k]).abs());
                        }
                        for k in 0..9 {
                            st.frame = st.frame.max((c[8 + k] - r.frame[k]).abs());
                        }
                        let mut pv = vec![c[2] - r.dim as f64, c[3] - r.exclude as f64, c[17] - r.includemargin];
                        for k in 0..5 {
                            pv.push(c[18 + k] - r.friction[k]);
                            pv.push(c[27 + k] - r.solimp[k]);
                        }
                        for k in 0..2 {
                            pv.push(c[23 + k] - r.solref[k]);
                            pv.push(c[25 + k] - r.solreffriction[k]);
                        }
                        for x in pv {
                            st.param = st.param.max(x.abs());
                        }
                    }
                }
            }
            _ => {}
        }
    }
    println!("자세 {ndump}개, 접촉 C={tot_c} Rust={tot_r}, 불일치 {nbad}");
    println!("| 쌍 | geom 쌍 수 | 수 일치 | 접촉 수 | max|Δdist| | max|Δpos| | max|Δframe| | max|Δparam| |");
    println!("|---|---|---|---|---|---|---|---|");
    for (k, s) in &stats {
        println!("| {k} | {} | {} | {} | {:.1e} | {:.1e} | {:.1e} | {:.1e} |", s.pairs, s.pairs_ok, s.con, s.dist, s.pos, s.frame, s.param);
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(|s| s.as_str()) {
        Some("mkstl") => mkstl(&a[2]),
        Some("scen") => scen(&a[2], &a[3], a[4].parse().unwrap(), a[5].parse().unwrap()),
        Some("cmp") => cmp(&a[2], &a[3], &a[4]),
        _ => eprintln!("verify_collision mkstl <dir> | scen <xml> <out> <n> <seed> | cmp <xml> <scen> <ref>"),
    }
}
