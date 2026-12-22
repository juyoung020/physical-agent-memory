//! 자리를 떠난 물체와 다른 자리에서 본 물체가 같은 것일 확률. 같은 사진 · 같은 마스크에서 나온 DINOv3 · SigLIP2 벡터 짝마다
//! 센서가 각각 확률을 내고 둘을 하나로 합친다.
//!
//! 센서마다 배운 잡음 모델(두 공분산 모델, PLDA): 한 물체가 보는 방향 · 마스크에 따라 흩어지는 만큼과 물체끼리 다른 만큼을 견준
//! 로그 우도비 → 로그 오즈(a · LLR + b). 맞춘 자료와 정한 방법은 docs/identity.md. 두 센서의 틀림은 함께 일어나므로(상관 0.7–0.9)
//! 로그 오즈를 더하지 않고 평균한다. 배운 차원과 다른 등뼈(시험 · 보드 모델)는 코사인으로 맞춘 곡선을 쓴다.
use std::sync::OnceLock;

struct Net {
    mean: Vec<f32>,
    /// r × dim, 줄마다 scale 을 곱하면 잡음이 1 인 축
    axes: Vec<f32>,
    /// 짝의 로그 우도비 = k + Σ (c1 (x² + y²) + c2 x y)
    c1: Vec<f32>,
    c2: Vec<f32>,
    k: f32,
    a: f32,
    b: f32,
}

fn f16(h: u16) -> f32 {
    let (s, e, m) = ((h as u32 >> 15) << 31, (h >> 10) as u32 & 31, h as u32 & 1023);
    match e {
        0 => f32::from_bits(s | 0x3F80_0000) * m as f32 / 16_777_216.0,
        _ => f32::from_bits(s | ((e + 112) << 23) | (m << 13)),
    }
}

/// [DINOv3, SigLIP2]
fn nets() -> &'static [Net; 2] {
    static N: OnceLock<[Net; 2]> = OnceLock::new();
    N.get_or_init(|| {
        let b: &[u8] = include_bytes!("../../vocab/identity/same.bin");
        assert_eq!(&b[..4], b"SAM1");
        let mut i = 4;
        let mut word = |n: usize| {
            let v: Vec<[u8; 4]> = b[i..i + 4 * n].chunks_exact(4).map(|c| c.try_into().unwrap()).collect();
            i += 4 * n;
            v
        };
        let mut net = || {
            let h = word(4);
            let (d, r) = (u32::from_le_bytes(h[0]) as usize, u32::from_le_bytes(h[1]) as usize);
            let mut f = |n: usize| -> Vec<f32> { word(n).into_iter().map(f32::from_le_bytes).collect() };
            let (mean, scale, p) = (f(d), f(r), f(r));
            let half: Vec<f32> = word(r * d / 2).into_iter().flat_map(|w| [f16(u16::from_le_bytes([w[0], w[1]])), f16(u16::from_le_bytes([w[2], w[3]]))]).collect();
            let axes = half.chunks_exact(d).zip(&scale).flat_map(|(row, s)| row.iter().map(move |x| x * s)).collect();
            let (one, two): (Vec<f32>, Vec<f32>) = p.iter().map(|p| (0.5 * p / (1.0 + p), 0.5 * p / (1.0 + 2.0 * p))).unzip();
            Net {
                mean,
                axes,
                c1: two.iter().zip(&one).map(|(t, o)| t - o).collect(),
                c2: two.iter().map(|t| 2.0 * t).collect(),
                k: p.iter().map(|p| p.ln_1p() - 0.5 * (2.0 * p).ln_1p()).sum(),
                a: f32::from_le_bytes(h[2]),
                b: f32::from_le_bytes(h[3]),
            }
        };
        [net(), net()]
    })
}

/// 벡터를 센서 s(0 DINOv3, 1 SigLIP2)의 잡음 축으로. 배운 차원이 아니면 그대로(코사인으로 견줌)
pub fn project(s: usize, v: &[f32]) -> Vec<f32> {
    let n = &nets()[s];
    if v.len() != n.mean.len() {
        return v.to_vec();
    }
    n.axes.chunks_exact(v.len()).map(|a| a.iter().zip(v).zip(&n.mean).map(|((a, x), m)| a * (x - m)).sum()).collect()
}

/// 센서 s 가 본 두 시점([`project`] 한 것)이 같은 물체일 로그 오즈
pub fn log_odds(s: usize, x: &[f32], y: &[f32]) -> f32 {
    let n = &nets()[s];
    if x.len() != n.c1.len() || y.len() != x.len() {
        // 코사인 곡선: 같은 자료에서 맞춘 것
        let (a, b) = [(19.31, -16.28), (37.10, -35.33)][s];
        return a * crate::ident::dot(x, y) + b;
    }
    let llr = n.k + x.iter().zip(y).zip(n.c1.iter().zip(&n.c2)).map(|((x, y), (c1, c2))| c1 * (x * x + y * y) + c2 * x * y).sum::<f32>();
    n.a * llr + n.b
}

/// 한 기록에 대한 관측 하나의 증거
pub struct AttachEv {
    /// 관측 점 가운데 그 기록의 면에 놓인 수 · 견준 수
    pub hit: u32,
    pub n: u32,
    /// 거꿀: 기록의 면(굵은 칸) 가운데 이 관측이 덮은 수 · 견준 수
    pub cover: u32,
    pub cells: u32,
    /// 센서마다 가장 잘 맞는 저장된 시점과의 로그 오즈([`log_odds`]), 견줄 생김새가 없으면 None
    pub look: Option<[f32; 2]>,
    /// 이 장면에서 그 기록을 이미 받은 다른 검출과 마스크가 겹친 화소(작은 쪽에서 고른 것 가운데 수 · 고른 수), 아직 아무도 받지 않았으면 None
    pub beside: Option<(u32, u32)>,
}

/// 배운 두 분포: 같은 물체일 때 · 다른 물체일 때
type Two = [[f64; 2]; 2];

struct AttachFit {
    surf: Two,
    cover: Two,
    inside: Two,
    /// [아직 아무도, 이미 받음] 의 로그비
    taken: [f64; 2],
    /// 면 · DINOv3 · SigLIP2 · 덮음 · 받음 · 겹침 · 사전
    w: [f64; 7],
}

fn fit() -> &'static AttachFit {
    static F: OnceLock<AttachFit> = OnceLock::new();
    F.get_or_init(|| {
        let j: serde_json::Value = serde_json::from_str(include_str!("../../vocab/identity/attach.json")).expect("attach.json");
        let num = |v: &serde_json::Value| v.as_f64().expect("attach.json");
        let two = |k: &str| ["same", "other"].map(|c| [0, 1].map(|i| num(&j[k][c][i])));
        AttachFit {
            surf: two("on_surface"),
            cover: two("covered"),
            inside: two("inside"),
            taken: [0, 1].map(|i| num(&j["taken"][i])),
            w: ["on_surface", "dinov3", "siglip2", "covered", "taken", "inside", "prior"].map(|k| num(&j["weights"][k])),
        }
    })
}

/// 몫(면에 놓인 점 · 덮은 칸 · 겹친 화소)을 몇 번 본 것으로 세나
pub const SHARE_N: u32 = 64;

/// 관측이 그 기록의 것일 로그 확률비. 면 · 마스크 겹침의 몫은 베타-이항(같은 물체 대 다른 물체), 증거마다의 무게는 함께 틀리는 만큼을 셈해
/// 맞춘 것. 값과 맞춘 자료는 vocab/identity/attach.json
pub fn attach(e: &AttachEv) -> f64 {
    let p = fit();
    // 이웃한 점 · 칸은 함께 맞고 함께 틀리므로 몫 하나를 SHARE_N 번 본 것으로 셈(맞출 때와 같은 수)
    let ratio = |q: &Two, h: u32, n: u32| {
        let m = n.min(SHARE_N) as f64;
        let h = m * h as f64 / n.max(1) as f64;
        beta_binomial(h, m, q[0]) - beta_binomial(h, m, q[1])
    };
    // 맞춘 곡선은 사전 1:9 를 품고 있어 빼고 씀(생김새가 없으면 0)
    let look = e.look.map_or([0.0; 2], |l| l.map(|x| x as f64 + 9f64.ln()));
    let x = [
        ratio(&p.surf, e.hit, e.n),
        look[0],
        look[1],
        ratio(&p.cover, e.cover, e.cells),
        p.taken[e.beside.is_some() as usize],
        e.beside.map_or(0.0, |(h, n)| ratio(&p.inside, h, n)),
        1.0,
    ];
    x.iter().zip(&p.w).map(|(x, w)| x * w).sum()
}

/// n 가운데 h 의 로그 확률(조합 수는 뺀 것): 물체마다 제 비율이 Beta(a, b) 에서 나옴
fn beta_binomial(h: f64, n: f64, [a, b]: [f64; 2]) -> f64 {
    let ln_beta = |x: f64, y: f64| ln_gamma(x) + ln_gamma(y) - ln_gamma(x + y);
    ln_beta(h + a, n - h + b) - ln_beta(a, b)
}

/// 로그 감마(란초스 근사, x > 0)
fn ln_gamma(x: f64) -> f64 {
    const G: [f64; 8] = [676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
    if x < 0.5 {
        return (std::f64::consts::PI / (std::f64::consts::PI * x).sin()).ln() - ln_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let t = x + 7.5;
    let a = G.iter().enumerate().fold(0.99999999999980993, |a, (i, g)| a + g / (x + i as f64 + 1.0));
    0.5 * std::f64::consts::TAU.ln() + (x + 0.5) * t.ln() - t + a.ln()
}

#[cfg(test)]
mod tests {
    use super::*;
    /// 파이썬에서 맞춘 모델과 같은 값: e0 · (e0 + e1)/√2 두 시점의 로그 오즈
    #[test]
    fn matches_the_fitted_model() {
        for (s, d, want) in [(0, 4096, WANT[0]), (1, 1536, WANT[1])] {
            let e = |k: &[usize]| { let mut v = vec![0f32; d]; k.iter().for_each(|&i| v[i] = 1.0 / (k.len() as f32).sqrt()); v };
            let (x, y) = (project(s, &e(&[0])), project(s, &e(&[0, 1])));
            for (got, want) in [(log_odds(s, &x, &x), want[0]), (log_odds(s, &x, &y), want[1])] {
                assert!((got - want).abs() < 0.02 * want.abs().max(1.0), "센서 {s}: {got} 기대 {want}");
            }
        }
    }
    #[test]
    fn attach_weighs_both_surfaces_and_the_look() {
        let ev = |hit, cover, look| AttachEv { hit, n: 64, cover, cells: 64, look: Some([look; 2]), beside: None };
        // 로그 감마: 5! · Γ(1/2)
        assert!((ln_gamma(6.0) - 120f64.ln()).abs() < 1e-9 && (ln_gamma(0.5) - std::f64::consts::PI.sqrt().ln()).abs() < 1e-9);
        // 다시 본 물체는 붙고, 큰 기록 귀퉁이에 닿은 다르게 생긴 것은 새 물체
        assert!(attach(&ev(64, 60, 3.0)) > 0.0 && attach(&ev(8, 2, -6.0)) < 0.0);
        assert!(attach(&ev(64, 60, 3.0)) > attach(&ev(64, 3, 3.0)) && attach(&ev(64, 60, 3.0)) > attach(&ev(20, 60, 3.0)));
    }
    const WANT: [[f32; 2]; 2] = [[12.0312, 11.2559], [14.9467, 6.7864]];
}
