//! 집기 · 놓기 정책(`rl/pick.bin`, `rl/place.bin`)의 관측과 신경망. 시뮬(`desk.h` 의 observe_desk · pack_point, `desk.cu` 의 build_mesh_geo · near_k · encode_k)과 같은 값을 낸다.
//!
//! 관측 = 수 78 개(관절, 직전 행동, 손끝과 두 턱, 지시문 유사도, 쥐었나, 고른 물체 · 둘 곳 · 가까운 물체 셋의 자리)와
//! 메시 점 128 개(고른 물체 32, 그중 얇은 곳 24, 손끝에서 가까운 곳 32, 둘 곳 16, 가까운 물체 셋 8 씩).
//! 점마다 9 개: 집게 틀에서 본 자리와 법선, 두께, 벌림 여유, 쥐기 좋은 정도. 점은 점 인코더(10 → 48 → 64, 묶음마다 최댓값)를 거쳐 본체에 들어간다.
use kin::{M3, Robot, V3, add, col, dot, mtv, mv, norm, scale, sub};

pub const RAW: usize = 78;
const PT: usize = 32;
const THIN: usize = 24;
const PLACE_PT: usize = 16;
const OTHER_PT: usize = 8;
const FAR: usize = 256;
const F: usize = 64;
const FH: usize = 48;
const P: usize = 9;
const SIZES: [usize; 5] = [RAW + 5 * F, 512, 256, 128, 6];
/// 가중치 파일: 표시, 관측 수, 가치망만 쓰는 관측 수, 가중치 수 둘
const MAGIC: i32 = 0x324b_5344;
const PRIV: usize = 36;

/// 표면 점 하나: 물체 가운데에서 본 자리와 바깥 법선
pub type Pt = [f64; 6];

/// 점과 그 자리의 두께(m), 쥐기 좋은 정도(0–1)
pub type Geo = (Pt, f64, f64);

/// 정책이 보는 물체. 점은 물체 틀(가운데가 원점)에 있고 p · r 이 지금 자세다: 쥔 물체는 집게를 따라 옮긴다
#[derive(Clone)]
pub struct Shape {
    pub p: V3,
    pub r: M3,
    /// 고르게 떨어진 점 32 개, 앞의 것부터 성기게 덮는다
    pub pts: Vec<Geo>,
    /// 촘촘한 점 256 개
    pub far: Vec<Geo>,
    /// 얇고 옆에서 쥘 만한 점 24 개
    pub thin: Vec<Geo>,
    /// 물체 틀에서 가장 낮은 점의 높이
    pub zlo: f64,
    /// 고정된 틀이면 윗면의 높이(물체 틀)
    pub top: Option<f64>,
    /// 지시문과의 유사도
    pub cos: f64,
}

const EYE: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

impl Shape {
    /// 팔 틀의 메시 면에서. 면이 없거나 넓이가 0 이면 None
    pub fn from_tris(tris: &[[V3; 3]], cos: f64) -> Option<Shape> {
        let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
        for p in tris.iter().flatten() {
            for k in 0..3 {
                (lo[k], hi[k]) = (lo[k].min(p[k]), hi[k].max(p[k]));
            }
        }
        let p = scale(add(lo, hi), 0.5);
        let far = spread(&sample(tris, p, 4096)?, FAR);
        // 가장 먼 점 고르기는 앞부분이 곧 더 성긴 고르기다
        Some(Shape::new(p, EYE, &far[..PT], &far, 0.5 * (hi[0] - lo[0]).hypot(hi[1] - lo[1]), lo[2] - p[2], None, cos))
    }

    #[allow(clippy::too_many_arguments)]
    fn new(p: V3, r: M3, pts: &[Pt], far: &[Pt], rad: f64, zlo: f64, top: Option<f64>, cos: f64) -> Shape {
        let far = thickness(far, rad);
        let nearest = |q: &Pt| far.iter().min_by(|a, b| norm(sub(xyz(&a.0), xyz(q))).total_cmp(&norm(sub(xyz(&b.0), xyz(q))))).unwrap();
        let pts = pts.iter().map(|q| (*q, nearest(q).1, nearest(q).2)).collect();
        Shape { p, r, pts, thin: thin(&far), far, zlo, top, cos }
    }
}

/// 점마다 마주 보는 면까지의 두께와, 두 손가락이 들어가 물 수 있는 정도
fn thickness(v: &[Pt], rad: f64) -> Vec<Geo> {
    let v: Vec<Pt> = v
        .iter()
        .map(|p| {
            let l = norm(out(p));
            let n = if l > 1e-6 { scale(out(p), 1.0 / l) } else { [0.0, 0.0, 1.0] };
            [p[0], p[1], p[2], n[0], n[1], n[2]]
        })
        .collect();
    let lat = (0.18 * rad.max(0.02)).clamp(0.012, 0.024);
    v.iter()
        .enumerate()
        .map(|(i, a)| {
            let (p, n) = (xyz(a), out(a));
            let (mut w, mut face, mut far) = (0.12, 0.0, None);
            for (j, b) in v.iter().enumerate() {
                let opp = -dot(n, out(b));
                let d = sub(p, xyz(b));
                let along = dot(d, n);
                if j == i || opp < 0.55 || along <= 0.002 || along >= w {
                    continue;
                }
                if dot(d, d) - along * along < lat.max(0.25 * along).powi(2) {
                    (w, face, far) = (along, opp, Some(xyz(b)));
                }
            }
            let good = far.map_or(0.0, |q| {
                // 손가락이 설 자리(양쪽 바깥 4–18 mm)를 물체의 다른 곳이 막는가
                let hit = |d: V3| {
                    let x = dot(d, n);
                    x > 0.004 && x < 0.018 && dot(d, d) - x * x < 0.0001
                };
                let blocked = v.iter().any(|k| hit(sub(xyz(k), p)) || hit(sub(q, xyz(k))));
                ((0.065 - w) / 0.025).clamp(0.0, 1.0) * ((face - 0.55) / 0.35).clamp(0.0, 1.0) * if blocked { 0.35 } else { 1.0 }
            });
            (*a, w, good)
        })
        .collect()
}

/// 얇고 옆에서 쥘 만한 곳을 먼저, 서로 떨어지게 24 개
fn thin(v: &[Geo]) -> Vec<Geo> {
    let side = |g: &Geo| g.2 * (1.0 - 0.8 * g.0[5].abs());
    let slim = |g: &Geo| (0.12 - g.1).max(0.01);
    let best = |it: &mut dyn Iterator<Item = (usize, f64)>| it.fold((0, -1.0), |a, b| if b.1 > a.1 { b } else { a }).0;
    let mut cur = best(&mut v.iter().map(|g| side(g) + 0.05 * slim(g)).enumerate());
    let mut d = vec![f64::MAX; v.len()];
    let mut used = vec![false; v.len()];
    (0..THIN)
        .map(|_| {
            let g = v[cur];
            used[cur] = true;
            d.iter_mut().zip(v).for_each(|(d, q)| *d = d.min(norm(sub(xyz(&q.0), xyz(&g.0)))));
            cur = best(&mut (0..v.len()).filter(|&i| !used[i]).map(|i| (i, d[i] * (0.08 + side(&v[i]) + 0.2 * slim(&v[i])))));
            g
        })
        .collect()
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
    /// 직전 행동(-1 과 1 사이로 자른 것)
    pub last: [f64; 6],
    pub hand: Hand,
    /// 책상 면의 높이
    pub desk: f64,
    pub held: bool,
    /// 지시문이 집기인가 · 놓기인가의 유사도
    pub act: [f64; 2],
}

/// 집게: 본체의 방향, 손끝(두 손가락 끝 사이), 두 손가락 안쪽 면의 가운데, 벌림
#[derive(Clone, Copy)]
pub struct Hand {
    pub grip: M3,
    pub tip: V3,
    pub fixed: V3,
    pub moving: V3,
    pub gap: f64,
}

impl Hand {
    pub fn of(robot: &Robot, q: &[f64; 6]) -> Hand {
        let w = robot.frames(q);
        let at = |name: &str, p: V3| {
            let b = w[robot.body_index(name).unwrap_or_else(|| panic!("no {name} body"))];
            (b.r, add(b.p, mv(&b.r, p)))
        };
        let (grip, tip) = at("gripper", [0.0046, -0.0002, -0.0920]);
        let fixed = at("gripper", [-0.0079, -0.0002, -0.0842]).1;
        let moving = at("moving_jaw_so101_v1", [-0.0123, -0.0609, 0.0192]).1;
        Hand { grip, tip, fixed, moving, gap: dot(sub(moving, fixed), col(&grip, 0)).clamp(0.0, 0.12) }
    }
}

/// 신경망에 넣는 것
pub struct Seen {
    pub raw: Vec<f64>,
    /// 점 묶음 다섯, 점마다 9 개. 빈 묶음은 0 으로 찬다
    pub sets: [Vec<[f64; P]>; 5],
}

enum Role {
    Target,
    Place,
    Other,
}

/// place = 둘 곳과 그 유사도(집기면 None), others = 나머지 물체
pub fn observe(b: &Body, t: &Shape, place: Option<(&Shape, f64)>, others: &[&Shape]) -> Seen {
    let h = &b.hand;
    let mut o: Vec<f64> = Vec::with_capacity(RAW);
    let see = |p: V3| mtv(&h.grip, sub(p, h.tip));
    let by = |v: V3, s: f64| v.map(|x| x * s);
    let clip = |v: f64| if v.is_finite() { v.clamp(-5.0, 5.0) } else { 0.0 };
    o.extend(b.q);
    o.extend((0..6).map(|i| (b.goal[i] - b.q[i]) * 5.0));
    o.extend(b.qd.map(|v| v * 0.2));
    o.extend(b.last);
    o.extend(by([h.tip[0] - 0.2, h.tip[1], h.tip[2] - b.desk], 5.0));
    o.extend(col(&h.grip, 0));
    o.extend(col(&h.grip, 2));
    o.push(h.gap * 10.0);
    o.extend(by(see(h.moving), 10.0));
    o.extend([(h.fixed[2] - b.desk) * 10.0, (h.moving[2] - b.desk) * 10.0]);
    let s = 1.0 / (1.0 + ((b.act[1] - b.act[0]) / 0.03).exp());
    o.extend([b.act[0], b.act[1], s, 1.0 - s, f64::from(u8::from(b.held))]);
    // 물체 하나: 유사도, 집게 틀에서 본 자리와 거리, 팔 틀 자리, 높이
    let thing = |o: &mut Vec<f64>, w: &Shape, cos: f64, z: f64| {
        let r = see(w.p);
        o.push(cos * 10.0);
        o.extend(by(r, 8.0));
        o.extend([r[0].hypot(r[1]) * 8.0, norm(r) * 8.0, (w.p[0] - 0.2) * 5.0, w.p[1] * 5.0, z * 5.0]);
    };
    thing(&mut o, t, t.cos, t.p[2] - b.desk);
    o.push(f64::from(u8::from(place.is_some())));
    match place {
        Some((w, cos)) => {
            let high = w.pts.iter().map(|p| mv(&w.r, xyz(&p.0))[2]).fold(f64::MIN, f64::max);
            let top = w.p[2] + w.top.unwrap_or(high) - b.desk;
            thing(&mut o, w, cos, top);
            o.extend([(w.p[0] - t.p[0]) * 8.0, (w.p[1] - t.p[1]) * 8.0, (t.p[2] + t.zlo - b.desk - top) * 8.0]);
        }
        None => o.resize(o.len() + 12, 0.0),
    }
    // 손끝에서 35 cm 안의 가까운 물체 셋
    let mut near: Vec<(f64, &&Shape)> = others.iter().map(|w| (norm(sub(w.p, h.tip)), w)).filter(|w| w.0 < 0.35).collect();
    near.sort_by(|a, b| a.0.total_cmp(&b.0));
    near.truncate(3);
    for k in 0..3 {
        match near.get(k) {
            Some((_, w)) => {
                o.push(w.cos * 10.0);
                o.extend(by(see(w.p), 8.0));
            }
            None => o.resize(o.len() + 4, 0.0),
        }
    }
    debug_assert_eq!(o.len(), RAW);

    let point = |w: &Shape, g: &Geo, role: &Role| -> [f64; P] {
        let (at, n) = (add(w.p, mv(&w.r, xyz(&g.0))), mv(&w.r, out(&g.0)));
        let (a, m) = (see(at), mtv(&h.grip, n));
        let high = ((at[2] - b.desk) * 5.0).clamp(-1.0, 3.0);
        let (x, y) = match role {
            Role::Target => (((h.gap - g.1) / 0.05).clamp(-1.0, 1.0), g.2 * (1.0 - 0.8 * n[2].abs())),
            Role::Place => (high, n[2].max(0.0)),
            Role::Other => (high, (1.0 - norm(a) / 0.15).clamp(0.0, 1.0)),
        };
        [a[0] * 10.0, a[1] * 10.0, a[2] * 10.0, m[0], m[1], m[2], (g.1 / 0.062).clamp(0.0, 2.0), x, y].map(clip)
    };
    let all = |w: &Shape, v: &[Geo], role: Role| v.iter().map(|g| point(w, g, &role)).collect::<Vec<_>>();
    let mut far: Vec<(f64, &Geo)> = t.far.iter().map(|g| (norm(see(add(t.p, mv(&t.r, xyz(&g.0))))), g)).collect();
    far.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut rest: Vec<[f64; P]> = near.iter().flat_map(|(_, w)| all(w, &w.pts[..OTHER_PT], Role::Other)).collect();
    rest.resize(3 * OTHER_PT, [0.0; P]);
    let sets = [
        all(t, &t.pts, Role::Target),
        all(t, &t.thin, Role::Target),
        far[..PT].iter().map(|(_, g)| point(t, g, &Role::Target)).collect(),
        place.map_or(vec![[0.0; P]; PLACE_PT], |(w, _)| all(w, &w.pts[..PLACE_PT], Role::Place)),
        rest,
    ];
    Seen { raw: o.into_iter().map(clip).collect(), sets }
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
        let (Some(MAGIC), Some(raw), Some(prv), Some(np), Some(nv)) = (int(0), int(1), int(2), int(3), int(4)) else { return Err("정책 파일이 아님".into()) };
        let enc = (P + 1) * FH + (FH + 1) * F;
        let want = SIZES.windows(2).map(|w| (w[0] + 1) * w[1]).sum::<usize>() + enc;
        let skip = 2 * (RAW + PRIV) + 6;
        if raw != RAW as i32 || prv != PRIV as i32 || np != want as i32 || nv < 0 || b.len() != 20 + 4 * (skip + want + nv as usize) {
            return Err(format!("정책 크기가 다름: 입력 {raw} · 가중치 {np} (맞는 값 {RAW} · {want})"));
        }
        let f: Vec<f32> = b[20..].chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect();
        if f.iter().any(|x| !x.is_finite()) {
            return Err("정책에 유한하지 않은 값".into());
        }
        let mut at = skip;
        let mut take = |n: usize| {
            at += n;
            f[at - n..at].to_vec()
        };
        let layers = SIZES.windows(2).map(|w| take((w[0] + 1) * w[1])).collect();
        Ok(Net { mu: f[..RAW].to_vec(), sd: f[RAW..2 * RAW].to_vec(), layers, enc: take(enc) })
    }

    /// 점 묶음 하나의 특징 64 개
    #[inline(always)]
    fn encode(&self, x: &[[f64; P]], o: &mut Vec<f32>) {
        let (a, b) = self.enc.split_at((P + 1) * FH);
        let mut top = [f32::MIN; F];
        let mut last = None;
        for p in x {
            // 빈 묶음은 같은 점(0)의 되풀이다: 최댓값이라 한 번이면 된다
            let bits = p.map(f64::to_bits);
            if last == Some(bits) {
                continue;
            }
            last = Some(bits);
            let mut h = [-0.0f32; FH];
            layer(&mut h, a, &p.map(|v| v as f32));
            h.iter_mut().zip(&a[P * FH..]).for_each(|(h, c)| *h = elu(c + *h));
            let mut y = [-0.0f32; F];
            layer(&mut y, b, &h);
            top.iter_mut().zip(&y).zip(&b[FH * F..]).for_each(|((t, y), c)| *t = t.max(c + y));
        }
        o.extend(top);
    }

    #[inline(always)]
    fn eval(&self, x: &Seen) -> [f64; 6] {
        let mut a: Vec<f32> = (0..RAW).map(|i| ((x.raw[i] as f32 - self.mu[i]) / self.sd[i]).clamp(-6.0, 6.0)).collect();
        x.sets.iter().for_each(|s| self.encode(s, &mut a));
        for (l, w) in self.layers.iter().enumerate() {
            a.push(1.0);
            let mut y = vec![0f32; SIZES[l + 1]];
            layer(&mut y, w, &a);
            if l + 1 < self.layers.len() {
                y.iter_mut().for_each(|v| *v = elu(*v));
            }
            a = y;
        }
        std::array::from_fn(|i| f64::from(a[i]))
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn eval_avx2(&self, x: &Seen) -> [f64; 6] {
        self.eval(x)
    }

    /// 관측 → 행동 6 개(자르기 전). 넓은 레지스터를 써도 더하는 차례가 같고 곱셈과 덧셈을 합치지 않아 값은 비트까지 같다
    pub fn run(&self, x: &Seen) -> [f64; 6] {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            // SAFETY: 바로 위에서 AVX2 를 확인했다
            return unsafe { self.eval_avx2(x) };
        }
        self.eval(x)
    }
}

#[inline(always)]
fn elu(v: f32) -> f32 {
    if v < 0.0 { v.exp() - 1.0 } else { v }
}

/// y += w · x (w 는 열 우선). 열을 넷씩 묶어 y 를 덜 오가되 더하는 차례는 열 차례 그대로다
#[inline(always)]
fn layer(y: &mut [f32], w: &[f32], x: &[f32]) {
    let m = y.len();
    let four = x.len() / 4 * 4;
    for (x, w) in x[..four].chunks_exact(4).zip(w.chunks_exact(4 * m)) {
        let (w0, w) = w.split_at(m);
        let (w1, w) = w.split_at(m);
        let (w2, w3) = w.split_at(m);
        for ((((y, a), b), c), d) in y.iter_mut().zip(w0).zip(w1).zip(w2).zip(w3) {
            *y = *y + a * x[0] + b * x[1] + c * x[2] + d * x[3];
        }
    }
    for (x, w) in x[four..].iter().zip(w[four * m..].chunks_exact(m)) {
        y.iter_mut().zip(w).for_each(|(y, w)| *y += w * x);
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

    /// 시뮬이 뽑은 네 판(쥔 것과 안 쥔 것)의 관측과 행동이 같다
    #[test]
    fn same_as_the_simulator() {
        let robot = kin::load(&kin::robot_xml()).unwrap();
        let net = Net::read(&std::fs::read(kin::find_data("rl/pick.bin").unwrap()).unwrap()).unwrap();
        let mut c = Cut(include_bytes!("../testdata/grasp_obs.bin"));
        assert_eq!((c.int(), c.int()), (4, RAW));
        for case in 0..4 {
            let (no, tgt, plc, act, held, [desk]) = (c.int(), c.int(), c.int(), c.int(), c.int(), c.f::<1>());
            let (q, qd, goal, last, cos_act, [cos_p], cos) = (c.f::<6>(), c.f::<6>(), c.f::<6>(), c.f::<6>(), c.f::<2>(), c.f::<1>(), c.f::<8>());
            let all: Vec<Shape> = (0..no)
                .map(|i| {
                    let (w, pts, [rad, zlo, top], far) = (c.f::<7>(), c.pts(PT), c.f::<3>(), c.pts(FAR));
                    Shape::new([w[0], w[1], w[2]], kin::quat_mat([w[3], w[4], w[5], w[6]]), &pts, &far, rad, zlo, (top >= 0.0).then_some(top), cos[i])
                })
                .collect();
            let (x, a) = (c.f::<RAW>(), c.f::<6>());
            let b = Body { q, qd, goal, last, hand: Hand::of(&robot, &q), desk, held: held == 1, act: cos_act };
            let others: Vec<&Shape> = (0..no).filter(|&i| i != tgt && (act == 0 || i != plc)).map(|i| &all[i]).collect();
            let y = observe(&b, &all[tgt], (act == 1).then(|| (&all[plc], cos_p)), &others);
            for i in 0..RAW {
                assert!((x[i] - y.raw[i]).abs() < 2e-3, "판 {case} 관측 {i}: 시뮬 {} 여기 {}", x[i], y.raw[i]);
            }
            let r = net.run(&y);
            // 넓은 레지스터를 쓰든 안 쓰든 비트까지 같다
            assert_eq!(r, net.eval(&y));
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
        let s = Shape::from_tris(&tris, 0.0).unwrap();
        assert!(norm(sub(s.p, [0.125, 0.01, 0.015])) < 1e-9);
        assert_eq!((s.pts.len(), s.thin.len(), s.far.len()), (PT, THIN, FAR));
        let half = [0.025, 0.01, 0.015];
        for (p, w, _) in &s.far {
            assert!(*w > 0.019 && *w < 0.0501, "두께 {w}");
            assert!((0..3).any(|k| (p[k].abs() - half[k]).abs() < 1e-9 && p[3 + k] * p[k] > 0.0), "{p:?}");
        }
        for k in 0..3 {
            assert!(s.pts.iter().any(|p| p.0[k] > 0.8 * half[k]) && s.pts.iter().any(|p| p.0[k] < -0.8 * half[k]));
        }
        assert!(Shape::from_tris(&[], 0.0).is_none());
    }
}
