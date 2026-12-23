//! 집기 · 놓기 정책(`rl/pick.bin`, `rl/place.bin`)의 관측과 신경망. 시뮬(`desk.h` 의 observe_desk, `desk.cu` 의 near_k · encode_k)과 같은 값을 낸다.
//!
//! 관측 613 개: 관절, 손끝, 지시문 유사도, 쥐었나, 고른 물체와 둘 곳의 메시 점(집게 틀), 가까운 물체 셋, 손끝에서 가까운 메시 점 32 개.
//! 메시 점은 점 인코더(7 → 48 → 64, 묶음마다 최댓값)를 거쳐 본체에 들어간다.
use kin::{M3, Robot, V3, add, col, dot, mtv, mv, norm, scale, sub};

pub const DIM: usize = 613;
const RAW: usize = 421;
const PT: usize = 32;
const PLACE_PT: usize = 16;
const OTHER_PT: usize = 8;
const FAR: usize = 256;
const F: usize = 64;
const FH: usize = 48;
/// 점 묶음: 관측에서 시작하는 칸, 점 수 (고른 물체, 둘 곳, 손끝에서 가까운 점)
const SETS: [(usize, usize); 3] = [(40, PT), (241, PLACE_PT), (RAW, PT)];
const SIZES: [usize; 5] = [DIM + 3 * F, 512, 256, 128, 6];

/// 표면 점 하나: 물체 가운데에서 본 자리와 바깥 법선
pub type Pt = [f64; 6];

/// 정책이 보는 물체. 점은 물체 틀(가운데가 원점)에 있고 p · r 이 지금 자세다: 쥔 물체는 집게를 따라 옮긴다
#[derive(Clone)]
pub struct Shape {
    pub id: u64,
    pub p: V3,
    pub r: M3,
    /// 고르게 떨어진 점 32 개, 앞의 것부터 성기게 덮는다
    pub pts: Vec<Pt>,
    /// 촘촘한 점 256 개
    pub far: Vec<Pt>,
    /// 지시문과의 유사도
    pub cos: f64,
}

const EYE: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

impl Shape {
    /// 팔 틀의 메시 면에서. 면이 없거나 넓이가 0 이면 None
    pub fn from_tris(id: u64, tris: &[[V3; 3]], cos: f64) -> Option<Shape> {
        let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
        for p in tris.iter().flatten() {
            for k in 0..3 {
                (lo[k], hi[k]) = (lo[k].min(p[k]), hi[k].max(p[k]));
            }
        }
        let p = scale(add(lo, hi), 0.5);
        let far = spread(&sample(tris, p, 4096)?, FAR);
        // 가장 먼 점 고르기는 앞부분이 곧 더 성긴 고르기다
        Some(Shape { id, p, r: EYE, pts: far[..PT].to_vec(), far, cos })
    }
}

/// 넓이에 비례하게 고른 표면 점 n 개. 늘 같은 점이 나오게 난수 대신 황금비 수열을 쓴다
fn sample(tris: &[[V3; 3]], c: V3, n: usize) -> Option<Vec<Pt>> {
    let mut sum = 0.0;
    let faces: Vec<(f64, V3, &[V3; 3])> = tris
        .iter()
        .filter_map(|t| {
            let x = kin::cross(sub(t[1], t[0]), sub(t[2], t[0]));
            let a = norm(x);
            (a > 1e-14).then(|| {
                sum += a;
                (sum, scale(x, 1.0 / a), t)
            })
        })
        .collect();
    if faces.is_empty() {
        return None;
    }
    Some(
        (0..n)
            .map(|i| {
                let at = (i as f64 + 0.5) / n as f64 * sum;
                let (_, m, t) = faces[faces.partition_point(|f| f.0 < at).min(faces.len() - 1)];
                let (mut u, mut v) = ((i as f64 * 0.754_877_666_246_693).fract(), (i as f64 * 0.569_840_290_998_053).fract());
                if u + v > 1.0 {
                    (u, v) = (1.0 - u, 1.0 - v);
                }
                let p = sub(add(t[0], add(scale(sub(t[1], t[0]), u), scale(sub(t[2], t[0]), v))), c);
                [p[0], p[1], p[2], m[0], m[1], m[2]]
            })
            .collect(),
    )
}

fn xyz(p: &Pt) -> V3 {
    [p[0], p[1], p[2]]
}
fn out(p: &Pt) -> V3 {
    [p[3], p[4], p[5]]
}

/// 서로 가장 먼 점부터 k 개
fn spread(v: &[Pt], k: usize) -> Vec<Pt> {
    let mut d = vec![f64::MAX; v.len()];
    let mut o = vec![v[0]];
    while o.len() < k {
        let last = xyz(o.last().unwrap());
        d.iter_mut().zip(v).for_each(|(d, p)| *d = d.min(norm(sub(xyz(p), last))));
        o.push(v[(0..v.len()).max_by(|&a, &b| d[a].total_cmp(&d[b])).unwrap()]);
    }
    o
}

/// 물체 말고 정책이 보는 것
pub struct Body {
    pub q: [f64; 6],
    pub qd: [f64; 6],
    pub goal: [f64; 6],
    /// 집게 본체의 방향과 손끝 자리
    pub grip: M3,
    pub tip: V3,
    pub held: bool,
    /// 지시문이 집기인가 · 놓기인가의 유사도
    pub act: [f64; 2],
}

/// 집게 본체의 방향과 손끝(시뮬 `tcp`: 집게 틀의 점, 두 손가락 끝 사이) 자리
pub fn grip_frame(robot: &Robot, q: &[f64; 6]) -> (M3, V3) {
    let w = robot.frames(q)[robot.body_index("gripper").expect("no gripper body")];
    (w.r, add(w.p, mv(&w.r, [0.0046, -0.0002, -0.0920])))
}

/// 관측 613 개. place = 둘 곳과 그 유사도(집기면 None), others = 나머지 물체
pub fn observe(b: &Body, t: &Shape, place: Option<(&Shape, f64)>, others: &[&Shape]) -> Vec<f64> {
    let mut o: Vec<f64> = Vec::with_capacity(DIM);
    let see = |p: V3| mtv(&b.grip, sub(p, b.tip));
    let by = |v: V3, s: f64| v.map(|x| x * s);
    o.extend(b.q);
    o.extend((0..6).map(|i| (b.goal[i] - b.q[i]) * 5.0));
    o.extend(b.qd.map(|v| v * 0.2));
    o.extend(by([b.tip[0] - 0.2, b.tip[1], b.tip[2]], 5.0));
    o.extend(col(&b.grip, 0));
    o.extend(col(&b.grip, 2));
    let s = 1.0 / (1.0 + ((b.act[1] - b.act[0]) / 0.03).exp());
    o.extend([b.act[0], b.act[1], s, 1.0 - s, f64::from(u8::from(b.held))]);
    let thing = |o: &mut Vec<f64>, w: &Shape, cos: f64, n: usize| {
        let r = see(w.p);
        o.push(cos * 10.0);
        o.extend(by(r, 8.0));
        o.extend([r[0].hypot(r[1]) * 8.0, norm(r) * 8.0, (w.p[0] - 0.2) * 5.0, w.p[1] * 5.0]);
        for p in &w.pts[..n] {
            o.extend(by(see(add(w.p, mv(&w.r, xyz(p)))), 10.0));
            o.extend(mtv(&b.grip, mv(&w.r, out(p))));
        }
    };
    thing(&mut o, t, t.cos, PT);
    o.push(f64::from(u8::from(place.is_some())));
    match place {
        Some((w, cos)) => thing(&mut o, w, cos, PLACE_PT),
        None => o.resize(o.len() + 8 + 6 * PLACE_PT, 0.0),
    }
    // 손끝에서 35 cm 안의 가까운 물체 셋
    let mut near: Vec<(f64, &&Shape)> = others.iter().map(|w| (norm(sub(w.p, b.tip)), w)).filter(|w| w.0 < 0.35).collect();
    near.sort_by(|a, b| a.0.total_cmp(&b.0));
    for k in 0..3 {
        match near.get(k) {
            Some((_, w)) => {
                o.push(w.cos * 10.0);
                o.extend(by(see(w.p), 8.0));
                w.pts[..OTHER_PT].iter().for_each(|p| o.extend(by(see(add(w.p, mv(&w.r, xyz(p)))), 8.0)));
            }
            None => o.resize(o.len() + 4 + 3 * OTHER_PT, 0.0),
        }
    }
    debug_assert_eq!(o.len(), RAW);
    // 고른 물체의 촘촘한 점 가운데 손끝에서 가까운 것부터
    let mut far: Vec<(f64, V3, V3)> = t.far.iter().map(|p| (see(add(t.p, mv(&t.r, xyz(p)))), p)).map(|(a, p)| (dot(a, a), a, mtv(&b.grip, mv(&t.r, out(p))))).collect();
    far.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (_, a, m) in &far[..PT] {
        o.extend(by(*a, 10.0));
        o.extend(m);
    }
    o.iter_mut().for_each(|v| *v = if v.is_finite() { v.clamp(-5.0, 5.0) } else { 0.0 });
    o
}

/// 정책 하나: 입력 정규화, 본체(ELU 층, 열 우선, 끝 입력은 치우침 1), 점 인코더
pub struct Net {
    mu: Vec<f32>,
    sd: Vec<f32>,
    layers: Vec<Vec<f32>>,
    enc: Vec<f32>,
}

impl Net {
    pub fn read(b: &[u8]) -> Result<Net, String> {
        let int = |i: usize| b.get(4 * i..4 * i + 4).map(|x| i32::from_le_bytes(x.try_into().unwrap()));
        let (Some(0x4b53_4544), Some(dim), Some(np), Some(nv)) = (int(0), int(1), int(2), int(3)) else { return Err("정책 파일이 아님".into()) };
        let enc = 7 * FH + (FH + 1) * F;
        let want = SIZES.windows(2).map(|w| (w[0] + 1) * w[1]).sum::<usize>() + enc;
        if dim != DIM as i32 || np != want as i32 || nv < 0 || b.len() != 16 + 4 * (2 * DIM + 6 + want + nv as usize) {
            return Err(format!("정책 크기가 다름: 입력 {dim} · 가중치 {np} (맞는 값 {DIM} · {want})"));
        }
        let f: Vec<f32> = b[16..].chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect();
        if f.iter().any(|x| !x.is_finite()) {
            return Err("정책에 유한하지 않은 값".into());
        }
        let mut at = 2 * DIM + 6;
        let mut take = |n: usize| {
            at += n;
            f[at - n..at].to_vec()
        };
        let layers = SIZES.windows(2).map(|w| take((w[0] + 1) * w[1])).collect();
        Ok(Net { mu: f[..DIM].to_vec(), sd: f[DIM..2 * DIM].to_vec(), layers, enc: take(enc) })
    }

    /// 점 묶음 하나의 특징 64 개
    fn encode(&self, x: &[f64], o: &mut Vec<f32>) {
        let (a, b) = self.enc.split_at(7 * FH);
        let mut top = [f32::MIN; F];
        for p in x.chunks_exact(6) {
            let h: [f32; FH] = std::array::from_fn(|k| {
                let v = a[k + 6 * FH] + (0..6).map(|c| a[k + c * FH] * p[c] as f32).sum::<f32>();
                if v < 0.0 { v.exp() - 1.0 } else { v }
            });
            for (f, t) in top.iter_mut().enumerate() {
                *t = t.max(b[f + FH * F] + (0..FH).map(|k| b[f + k * F] * h[k]).sum::<f32>());
            }
        }
        o.extend(top);
    }

    /// 관측 → 행동 6 개(자르기 전)
    pub fn run(&self, x: &[f64]) -> [f64; 6] {
        // 가까운 점은 순서가 바뀌므로 인코더로만 들어간다
        let mut a: Vec<f32> = (0..DIM).map(|i| if i < RAW { ((x[i] as f32 - self.mu[i]) / self.sd[i]).clamp(-6.0, 6.0) } else { 0.0 }).collect();
        SETS.iter().for_each(|&(at, n)| self.encode(&x[at..at + 6 * n], &mut a));
        for (l, w) in self.layers.iter().enumerate() {
            let m = SIZES[l + 1];
            a.push(1.0);
            let mut y = vec![0f32; m];
            for (v, c) in a.iter().zip(w.chunks_exact(m)) {
                y.iter_mut().zip(c).for_each(|(y, w)| *y += w * v);
            }
            if l + 1 < self.layers.len() {
                y.iter_mut().for_each(|v| if *v < 0.0 { *v = v.exp() - 1.0 });
            }
            a = y;
        }
        std::array::from_fn(|i| f64::from(a[i]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Cut<'a>(&'a [u8]);
    impl Cut<'_> {
        fn int(&mut self) -> usize {
            let (a, b) = self.0.split_at(4);
            self.0 = b;
            i32::from_le_bytes(a.try_into().unwrap()) as usize
        }
        fn f<const N: usize>(&mut self) -> [f64; N] {
            std::array::from_fn(|_| f64::from(f32::from_bits(self.int() as u32)))
        }
        fn pts(&mut self, n: usize) -> Vec<Pt> {
            (0..n).map(|_| self.f::<6>()).collect()
        }
    }

    /// 시뮬이 뽑은 여덟 판(집기 넷, 놓기 넷; 쥔 것과 안 쥔 것)의 관측과 행동이 같다
    #[test]
    fn same_as_the_simulator() {
        let robot = kin::load(&kin::robot_xml()).unwrap();
        let net = Net::read(&std::fs::read(kin::find_data("rl/pick.bin").unwrap()).unwrap()).unwrap();
        let mut c = Cut(include_bytes!("../testdata/grasp_obs.bin"));
        let (n, dim) = (c.int(), c.int());
        assert_eq!((n, dim), (8, DIM));
        for case in 0..n {
            let (no, tgt, plc, act, held) = (c.int(), c.int(), c.int(), c.int(), c.int());
            let (q, qd, goal, cos_act, [cos_p], cos) = (c.f::<6>(), c.f::<6>(), c.f::<6>(), c.f::<2>(), c.f::<1>(), c.f::<8>());
            let mut all: Vec<Shape> = (0..no)
                .map(|i| {
                    let w = c.f::<7>();
                    Shape { id: i as u64, p: [w[0], w[1], w[2]], r: kin::quat_mat([w[3], w[4], w[5], w[6]]), pts: c.pts(PT), far: vec![], cos: cos[i] }
                })
                .collect();
            all[tgt].far = c.pts(FAR);
            let (x, a) = (c.f::<DIM>(), c.f::<6>());
            let b = Body { q, qd, goal, grip: grip_frame(&robot, &q).0, tip: grip_frame(&robot, &q).1, held: held == 1, act: cos_act };
            let others: Vec<&Shape> = all.iter().filter(|o| o.id != tgt as u64 && (act == 0 || o.id != plc as u64)).collect();
            let y = observe(&b, &all[tgt], (act == 1).then(|| (&all[plc], cos_p)), &others);
            for i in 0..DIM {
                assert!((x[i] - y[i]).abs() < 2e-3, "판 {case} 관측 {i}: 시뮬 {} 여기 {}", x[i], y[i]);
            }
            let r = net.run(&y);
            for i in 0..6 {
                assert!((a[i] - r[i]).abs() < 0.02, "판 {case} 행동 {i}: 시뮬 {} 여기 {}", a[i], r[i]);
            }
        }
        assert!(c.0.is_empty());
    }

    #[test]
    fn points_of_a_box_cover_it_and_face_out() {
        let v = |i: usize| [0.1 + 0.05 * (i & 1) as f64, 0.02 * (i >> 1 & 1) as f64, 0.03 * (i >> 2) as f64];
        let faces = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
        let tris: Vec<[V3; 3]> = faces.iter().flat_map(|f| [[v(f[0]), v(f[1]), v(f[2])], [v(f[0]), v(f[2]), v(f[3])]]).collect();
        let s = Shape::from_tris(1, &tris, 0.0).unwrap();
        assert!(norm(sub(s.p, [0.125, 0.01, 0.015])) < 1e-9);
        assert_eq!((s.pts.len(), s.far.len()), (PT, FAR));
        let half = [0.025, 0.01, 0.015];
        for p in &s.far {
            assert!((0..3).any(|k| (p[k].abs() - half[k]).abs() < 1e-9 && p[3 + k] * p[k] > 0.0), "{p:?}");
        }
        for k in 0..3 {
            assert!(s.pts.iter().any(|p| p[k] > 0.8 * half[k]) && s.pts.iter().any(|p| p[k] < -0.8 * half[k]));
        }
        assert!(Shape::from_tris(1, &[], 0.0).is_none());
    }
}
