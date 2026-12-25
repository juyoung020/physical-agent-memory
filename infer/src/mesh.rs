//! 물체 메시: 완성 점 + 믿을 만한 관측 점 → 닫힌 면(CPU, 물체 하나 수 ms – 수십 ms).
//!
//! 1. 칸 채움 속: 완성 점과 그 6 mm 안의 관측 점(밖은 모델 깊이 번짐)을 칸(물체 가장 긴 변 / 50, 2.5–8 mm)에 찍고, 위에서 본 발자국(구멍 메움)을
//!    밑(책상이 가까우면 책상)부터 맨 아래 점 층까지 깐다. 두 칸 부풀려 바깥에서 채워 들어가 닿지 않은 칸 = 속, 부풀린 만큼 깎는다.
//! 2. 기본 모양 맞춤: 완성 점 + 가로로 가까운 관측 점에 회전체(축 · 높이별 반지름)를 맞추고, 윗면 높이와
//!    위가 열린 속(안쪽 칸 꼭대기가 테두리보다 낮음)을 잰다. 열린 속이 있고 둥글며 점 몫(면에서 4 mm 안)이 충분하면
//!    회전체(관측 점에서 밖으로 좁게 뻗은 손잡이 · 주둥이는 칸 채움 면으로 더함). 물체마다 앞 판들의 점 몫을 이어 쌓아
//!    고른다([`Hist`], 판마다 뒤집히지 않게). 회전체는 쌍대 등고(QEF)로 날카로운 모서리 그대로 뽑는다.
//! 3. 회전체가 아니면 칸 채움 속에서 열린 속을 파내고(관측 꼭대기가 낮은 안쪽 덩어리), 1-2-1 로 두 번 흐려 0.6 등면을 surface nets 로
//!    뽑아 Taubin 으로 다듬는다(줄지 않게).
//! 4. 꺾인 모서리(40° 넘게)의 꼭짓점은 면마다 따로(뷰어의 꼭짓점 법선이 모서리를 뭉개지 않게).
//! 5. 꼭짓점 색 = 가까운 관측 점 색(거리 가중), 관측이 없는 곳(못 본 뒷면 · 밑면)은 물체 평균 색을 회색 쪽으로 옅게.
//! 6. 손잡이 · 주둥이를 뺀 몸통 원이 잘 맞는(둥근) 열린 그릇은 회전체 면.
//! 7. 관측 점이 둥근 벽 한 띠에 모여 있으면([`ring`]) 가운데 · 반지름 · 벽 두께 · 열린 속을 관측 점만으로 정한다. 완성 점은 얇은 벽을 번지게 하고 속을 메운다.
use std::collections::{HashMap, HashSet};

#[derive(Clone)]
pub struct Mesh {
    pub v: Vec<[f32; 3]>,
    pub c: Vec<[u8; 3]>,
    pub t: Vec<[u32; 3]>,
}

/// 짜는 방법. 기본값이 기억에 쓰는 것
#[derive(Clone, Debug)]
pub struct Opts {
    /// 칸 크기 = 물체 가장 긴 변 / div, [vmin, vmax] 안
    pub div: f32,
    pub vmin: f32,
    pub vmax: f32,
    /// 껍질 부풀림(칸): 점 사이 틈을 막는다. 속을 채운 뒤 같은 만큼 깎는다
    pub dilate: i32,
    /// 완성 점에서 이만큼(m) 안의 관측 점만 함께 쓴다(그 밖은 모델 깊이 번짐). 음수 = 관측 점 모두, 0 = 완성 점만
    pub obs_near: f32,
    /// 속 칸 흐림 횟수 · Taubin 횟수
    pub blur: usize,
    pub taubin: usize,
    /// 부호 거리(점 법선 평균 면, Hoppe): 점 구름 잡음의 가운데를 지나는 면. 아니면 칸 채움 껍질(점 바깥 둘레)
    pub sdf: bool,
    /// 부호 거리를 잴 이웃 반경(칸 배수) · 법선 이웃 수
    pub sdf_r: f32,
    pub knn: usize,
    /// 점에서 이만큼(칸 배수) 넘게 떨어진 면은 지움(그릇 · 컵 입구처럼 점이 없는 곳을 덮지 않게). 0 = 다 둠
    pub trim: f32,
    /// 부호 거리 전에 점을 칸 크기 × ds 칸마다 평균 하나로
    pub ds: f32,
    /// 부호 거리 무게 exp(−d² / (sigma × 칸)²)
    pub sigma: f32,
    /// 칸 채움: 흐린 속 값의 등면(0.5 = 칸 경계, 클수록 안쪽)
    pub iso: f32,
    /// 관측 점을 완성 점에서 가로로 이만큼(m) 안이면 기본 모양 맞춤 · 윗면 높이 · 열린 속 재기에 씀
    pub near_xy: f32,
    /// 회전체 맞춤과 열린 속 파내기. 윗면 높이 백분위
    pub prim: bool,
    pub ztop: f32,
    /// 열린 속: 벽에서 cav_m(m) 안쪽 칸의 cav_frac 넘게 윗면보다 cav_d(m, 높이 20 % 와 큰 쪽) 낮으면. 벽 두께 하한 wall(m)
    pub cav_m: f32,
    pub cav_d: f32,
    pub cav_frac: f32,
    pub wall: f32,
    /// 열린 속의 테두리가 높아야 할 방향 수(여덟 가운데): 맞춘 모양 · 칸 채움 파내기
    pub rim_fit: usize,
    pub rim_carve: usize,
    /// 맞음 잣대: 면에서 tau(m, 칸 크기와 큰 쪽) 안 점 몫이 rev_s 를 넘어야 회전체
    pub tau: f32,
    pub rev_s: f32,
    /// 꺾인 모서리 각(도): 이보다 꺾이면 꼭짓점을 나눔. 0 = 안 나눔
    pub crease: f32,
}

impl Default for Opts {
    fn default() -> Self {
        Opts { div: 50.0, vmin: 0.0025, vmax: 0.008, dilate: 2, obs_near: 0.006, blur: 2, taubin: 4, sdf: false, sdf_r: 2.5, knn: 12, trim: 0.0, ds: 1.0, sigma: 1.0, iso: 0.6, near_xy: 0.008, prim: true, ztop: 0.98, cav_m: 0.008, cav_d: 0.015, cav_frac: 0.6, wall: 0.005, rim_fit: 5, rim_carve: 6, tau: 0.004, rev_s: 0.4, crease: 40.0 }
    }
}
/// 꼭짓점 색을 가져올 관측 점 반경(m, 칸 크기의 배수와 큰 쪽)
const COL_R: f32 = 0.008;
/// 못 본 쪽 색: 물체 평균 색과 이 회색을 반씩
const UNSEEN: [f32; 3] = [175.0, 180.0, 190.0];


/// 고른 면 종류: 아직 없음 · 회전체 · 칸 채움 면
pub const KIND_NONE: u8 = 0;
pub const KIND_REV: u8 = 1;
pub const KIND_CELLS: u8 = 2;

/// 물체 하나의 메시 이력: 앞 판이 고른 면 종류와 그 면 위 점(앞 판과의 바뀜을 잼). 같은 물체의 다음 판은 앞 종류를 이어 간다
/// (점 몫이 문턱 근처인 물체가 판마다 회전체 · 칸 채움으로 뒤집히지 않게)
#[derive(Default, Clone)]
pub struct Hist {
    pub kind: u8,
    pub pts: Vec<[f32; 3]>,
    /// 지금까지 낸 판 수 · 종류가 바뀐 수
    pub n: u32,
    pub flips: u32,
    /// 종류 고르기 증거: 판마다 회전체 점 몫 · 열린 속(0/1)을 맞춘 관측 점 수로 무게 매겨 앞 판들 무게를 VOTE_DECAY 배로 줄여
    /// 쌓은 평균과 그 무게 합(sr, cav, w). 한 판의 문턱 근처 흔들림이 아니라 여러 판에 걸친 증거로 고름
    pub vote: [f32; 3],
    /// 둥근 정도(방위별 바깥 반지름의 표준 편차 ÷ 평균, vote 와 같은 무게 평균). ROUND_DEV 이하면 열린 그릇은 회전체
    pub round: f32,
    /// 종류가 굳었나(LOCK_W 넘게 본 뒤 회전체로 골랐음)
    pub locked: bool,
    /// 여러 번 본 물체라 관측 점이 SHOW_W 보다 적어도 첫 면을 냄(펜은 다 보여도 100 점 남짓)
    pub sure: bool,
    /// 앞 판에 쓴 회전체(물체 틀)
    fit: Option<Fit>,
    /// 마지막으로 짠 면(물체 틀): 자세만 바뀌면 다시 짜지 않고 이것을 옮긴다
    pub last: Option<Mesh>,
}

/// 종류 증거에서 앞 판들 무게를 판마다 줄이는 배
const VOTE_DECAY: f32 = 0.5;

/// 종류를 굳히는 증거 무게: 이만큼 본 뒤 고른 회전체는 바꾸지 않는다
const LOCK_W: f32 = 2000.0;

/// 처음 면을 내는 종류 증거 무게(맞춘 관측 점 수, 앞 판들은 VOTE_DECAY 배로 줄여 더함)
const SHOW_W: f32 = 300.0;

/// 앞 판과 견주는 면 위 점 수
const HIST_N: usize = 2000;

/// 한 판의 결과: 면 · 고른 종류 · 앞 판과의 평균 면 거리(mm, 대칭 Chamfer, 첫 판은 None)
pub struct Built {
    pub mesh: Mesh,
    pub kind: u8,
    pub churn_mm: Option<f32>,
}

/// 다음 판: hist 의 앞 종류를 이어 가며 짜고 hist 를 새 판으로. shape: 완성 점(없으면 관측 점만), obs: 관측 점과 색,
/// desk: 책상 높이(놓인 물체, 같은 좌표). held: 쥔 물체(쥔 순간 모습으로 짜고 부른 쪽이 옮김)
pub fn build_next(shape: Option<&[[f32; 3]]>, obs: &[([f32; 3], [u8; 3])], desk: Option<f32>, held: bool, hist: &mut Hist) -> Option<Built> {
    static OP: std::sync::OnceLock<Opts> = std::sync::OnceLock::new();
    let (mesh, kind) = build_core(shape, obs, desk, OP.get_or_init(Opts::default), Some(&mut *hist))?;
    let pts = sample(&mesh, HIST_N);
    // 놓은 뒤 첫 판: 앞 판 점을 놓은 자리로(바뀜이 옮긴 거리가 아니라 모양 바뀜만 되게)
    if !held {
    }
    hist.last = Some(mesh.clone());
    let churn_mm = (!hist.pts.is_empty() && !pts.is_empty()).then(|| 500.0 * (mean_nn(&pts, &hist.pts) + mean_nn(&hist.pts, &pts)));
    if hist.kind != KIND_NONE && hist.kind != kind {
        hist.flips += 1;
    }
    (hist.kind, hist.pts) = (kind, pts);
    hist.n += 1;
    Some(Built { mesh, kind, churn_mm })
}

/// a 의 점마다 b 의 가장 가까운 점까지 거리 평균(m)
fn mean_nn(a: &[[f32; 3]], b: &[[f32; 3]]) -> f32 {
    let g = crate::nn::Grid::new(b, 0.01);
    a.iter().map(|p| g.nearest(p).map_or(0.0, |x| x.1)).sum::<f32>() / a.len().max(1) as f32
}

/// 앞 판 없이 한 번 짜기(평가 · 실험)
pub fn build_with(shape: Option<&[[f32; 3]]>, obs: &[([f32; 3], [u8; 3])], desk: Option<f32>, op: &Opts) -> Option<Mesh> {
    build_core(shape, obs, desk, op, None).map(|x| x.0)
}

/// memo: 종류 증거(Hist::vote, 고치며 씀)와 앞 판의 종류(KIND_NONE = 처음). 반환: 면과 고른 종류
fn build_core(shape: Option<&[[f32; 3]]>, obs: &[([f32; 3], [u8; 3])], desk: Option<f32>, op: &Opts, memo: Option<&mut Hist>) -> Option<(Mesh, u8)> {
    // 높이 · 열린 속을 잴 점(점, 관측 점인가): 완성 점 + 완성 점에서 가로로 가까운 관측 점(윗면이 완성보다 높아도 씀)
    let hp: Vec<([f32; 3], bool)> = match shape {
        Some(s) if s.len() >= 32 => {
            let flat = |p: &[f32; 3]| [p[0], p[1], 0.0];
            let near = Hash::new(s.iter().map(flat), op.near_xy.max(1e-3));
            s.iter().map(|p| (*p, false)).chain(obs.iter().map(|o| o.0).filter(|p| near.any_within(&flat(p), op.near_xy)).map(|p| (p, true))).collect()
        }
        _ => obs.iter().map(|o| (o.0, true)).collect(),
    };
    let pts: Vec<[f32; 3]> = match shape {
        Some(s) if s.len() >= 32 => {
            let near = Hash::new(s.iter().copied(), op.obs_near.max(1e-3));
            let keep = |p: &[f32; 3]| op.obs_near < 0.0 || (op.obs_near > 0.0 && near.any_within(p, op.obs_near));
            s.iter().copied().chain(obs.iter().map(|o| o.0).filter(|p| keep(p))).collect()
        }
        _ => obs.iter().map(|o| o.0).collect(),
    };
    let (dil, pad) = (op.dilate, op.dilate + 3);
    if pts.len() < 32 {
        return None;
    }
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for p in &pts {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    // 밑: 책상이 가까우면 책상(책상 가까운 점은 책상으로 지워져 맨 아래 점이 1 cm 남짓 뜬다)
    let zb = match desk {
        Some(d) if lo[2] - d < 0.03 => d.min(lo[2]),
        _ => lo[2],
    };
    let plo = lo[2];
    lo[2] = zb;
    let ext = (0..3).map(|k| hi[k] - lo[k]).fold(0f32, f32::max);
    let h = (ext / op.div).clamp(op.vmin, op.vmax);
    let o = [0, 1, 2].map(|k| lo[k] - pad as f32 * h);
    let n = [0, 1, 2].map(|k| ((hi[k] - lo[k]) / h).ceil() as i32 + 1 + 2 * pad);
    if n.iter().any(|&x| x > 400) {
        return None;
    }
    let g = Grid { n };
    let mut occ = vec![false; g.len()];
    for p in &pts {
        let c = [0, 1, 2].map(|k| ((p[k] - o[k]) / h).round() as i32);
        occ[g.at(c)] = true;
    }
    // 바닥 발자국: 위에서 본 점 칸(구멍 메움)을 밑(zb) 층부터 맨 아래 점 층까지
    let z0 = pad;
    let z1 = pad + ((plo - zb) / h).round() as i32;
    let mut foot = vec![false; (n[0] * n[1]) as usize];
    for x in 0..n[0] {
        for y in 0..n[1] {
            foot[(x * n[1] + y) as usize] = (0..n[2]).any(|z| occ[g.at([x, y, z])]);
        }
    }
    let foot = fill_holes_2d(&foot, n[0], n[1]);
    for x in 0..n[0] {
        for y in 0..n[1] {
            if foot[(x * n[1] + y) as usize] {
                for z in z0..=z1 {
                    occ[g.at([x, y, z])] = true;
                }
            }
        }
    }
    let shell = dilate(&g, &occ, dil);
    let mut solid = inside(&g, &shell);
    for _ in 0..dil {
        solid = erode(&g, &solid);
    }
    // 처음 면은 관측 점이 SHOW_W 만큼 받칠 때부터(종류 증거는 그 전에도 쌓음): 한두 장 스친 조각의 구겨진 면을 내지 않는다. 여러 번 본 물체(sure)는 점이 적어도 낸다
    let pending = memo.as_ref().is_some_and(|m| m.kind == KIND_NONE && !m.sure && VOTE_DECAY * m.vote[2] + (hp.iter().filter(|q| q.1).count() as f32) < SHOW_W);
    // 회전체 원은 물체의 관측 점 전부로(완성에서 먼 관측 점도: 완성이 옆에 그려지면 그쪽 관측 점이 hp 에서 빠진다)
    let obs_body: Vec<[f32; 3]> = obs.iter().map(|q| q.0).filter(|p| p[2] > zb).collect();
    let fit = if op.prim { fit_prim(&hp, &obs_body, zb, h, op, memo) } else { None };
    if pending {
        return None;
    }
    if let Some(fit) = fit {
        let extra = outgrowth(obs, h, &fit, plo + h, op);
        let (mut v, mut t) = match &extra {
            Some((f, eo, en, a, b)) => {
                let eg = Grid { n: *en };
                let e = |p: [f32; 3]| trilinear(&eg, *eo, h, f, p);
                fit.mesh(Some((&e, *a, *b)))
            }
            None => fit.mesh(None),
        };
        if !t.is_empty() {
            if op.crease > 0.0 {
                split_creases(&mut v, &mut t, op.crease);
            }
            return Some((paint(v, t, obs, h), KIND_REV));
        }
    }
    if op.prim {
        carve(&g, o, h, &mut solid, &hp, zb, op);
    }
    let (f, iso) = if op.sdf {
        // 바닥 발자국 점(법선 아래)을 더해 밑을 닫는다
        let mut bp = vec![];
        for x in 0..n[0] {
            for y in 0..n[1] {
                if foot[(x * n[1] + y) as usize] {
                    bp.push([o[0] + x as f32 * h, o[1] + y as f32 * h, lo[2]]);
                }
            }
        }
        let sp = if op.ds > 0.0 { thin(&pts, op.ds * h) } else { pts.clone() };
        let mut f = signed(&g, o, h, &sp, &bp, &solid, op);
        for _ in 0..op.blur {
            for ax in 0..3 {
                f = blur(&g, &f, ax);
            }
        }
        (f, 0.0)
    } else {
        let mut f: Vec<f32> = solid.iter().map(|&b| b as u8 as f32).collect();
        for _ in 0..op.blur {
            for ax in 0..3 {
                f = blur(&g, &f, ax);
            }
        }
        (f, op.iso)
    };
    let (mut v, t) = surface_nets(&g, &f, iso);
    if t.is_empty() {
        return None;
    }
    taubin(&mut v, &t, op.taubin);
    let v: Vec<[f32; 3]> = v.iter().map(|q| [o[0] + q[0] * h, o[1] + q[1] * h, o[2] + q[2] * h]).collect();
    let (v, t) = if op.trim > 0.0 {
        // 점에서 먼 면(입구 덮개)을 지움. 바닥 층은 둠
        let d = op.trim * h;
        let hp = Hash::new(pts.iter().copied(), d);
        let keep: Vec<bool> = v.iter().map(|p| p[2] < lo[2] + 1.5 * h || hp.any_within(p, d)).collect();
        let t: Vec<[u32; 3]> = t.into_iter().filter(|f| f.iter().all(|&i| keep[i as usize])).collect();
        (v, t)
    } else {
        (v, t)
    };
    Some((paint(v, t, obs, h), KIND_CELLS))
}

/// 꼭짓점 색 = 가까운 관측 점 색(거리 가중), 관측이 없는 곳은 물체 평균 색을 회색 쪽으로
fn paint(v: Vec<[f32; 3]>, t: Vec<[u32; 3]>, obs: &[([f32; 3], [u8; 3])], h: f32) -> Mesh {
    let r = COL_R.max(1.5 * h);
    let oh = Hash::new(obs.iter().map(|x| x.0), r);
    let mean = {
        let mut s = [0f32; 3];
        for x in obs {
            for k in 0..3 {
                s[k] += x.1[k] as f32;
            }
        }
        let m = obs.len().max(1) as f32;
        s.map(|x| x / m)
    };
    let unseen = [0, 1, 2].map(|k| (0.5 * mean[k] + 0.5 * UNSEEN[k]) as u8);
    let c = v
        .iter()
        .map(|p| {
            let (mut s, mut w) = ([0f32; 3], 0f32);
            oh.each_within(p, r, |i, d| {
                let wi = 1.0 - d / r;
                for k in 0..3 {
                    s[k] += wi * obs[i].1[k] as f32;
                }
                w += wi;
            });
            if w > 0.0 {
                let a = (w / 2.0).min(1.0);
                [0, 1, 2].map(|k| (a * s[k] / w + (1.0 - a) * unseen[k] as f32) as u8)
            } else {
                unseen
            }
        })
        .collect();
    Mesh { v, c, t }
}

/// 면 위 점(넓이에 고르게, 정해진 씨앗): 평가용
pub fn sample(m: &Mesh, n: usize) -> Vec<[f32; 3]> {
    let area = |t: &[u32; 3]| {
        let (a, b, c) = (m.v[t[0] as usize], m.v[t[1] as usize], m.v[t[2] as usize]);
        let (u, w) = ([0, 1, 2].map(|k| b[k] - a[k]), [0, 1, 2].map(|k| c[k] - a[k]));
        let x = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
        0.5 * (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt()
    };
    let mut cum = Vec::with_capacity(m.t.len());
    let mut s = 0f64;
    for t in &m.t {
        s += area(t) as f64;
        cum.push(s);
    }
    let mut r = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = || {
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        (r >> 11) as f64 / (1u64 << 53) as f64
    };
    if m.t.is_empty() || s <= 0.0 {
        return vec![];
    }
    (0..n)
        .map(|_| {
            // 난수는 표본마다 하나: 비교마다 새로 뽑으면 목록 가운데 면으로 몰린다
            let u = rnd() * s;
            let t = m.t[cum.partition_point(|&c| c < u).min(m.t.len() - 1)];
            let (r1, r2) = (rnd().sqrt() as f32, rnd() as f32);
            let (a, b, c) = (m.v[t[0] as usize], m.v[t[1] as usize], m.v[t[2] as usize]);
            [0, 1, 2].map(|k| a[k] * (1.0 - r1) + b[k] * (r1 * (1.0 - r2)) + c[k] * (r1 * r2))
        })
        .collect()
}

/// 이진 PLY(꼭짓점 xyz f32 + rgb u8, 면 uchar 3 + i32 3) 읽기
pub fn read_ply(b: &[u8]) -> Option<Mesh> {
    let h = b.windows(11).position(|w| w == b"end_header\n").map(|i| i + 11)?;
    let head = String::from_utf8_lossy(&b[..h]);
    let num = |k: &str| head.lines().find_map(|l| l.strip_prefix(k).and_then(|x| x.trim().parse::<usize>().ok())).unwrap_or(0);
    let (nv, nf) = (num("element vertex "), num("element face "));
    if b.len() < h + nv * 15 + nf * 13 {
        return None;
    }
    let f = |o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let v = (0..nv).map(|i| [f(h + 15 * i), f(h + 15 * i + 4), f(h + 15 * i + 8)]).collect();
    let c = (0..nv).map(|i| [b[h + 15 * i + 12], b[h + 15 * i + 13], b[h + 15 * i + 14]]).collect();
    let o = h + 15 * nv;
    let iu = |p: usize| i32::from_le_bytes(b[p..p + 4].try_into().unwrap()) as u32;
    let t = (0..nf).map(|i| [iu(o + 13 * i + 1), iu(o + 13 * i + 5), iu(o + 13 * i + 9)]).collect();
    Some(Mesh { v, c, t })
}

/// 이진 PLY(꼭짓점 xyz f32 + rgb u8, 면 uchar 3 + i32 3)
pub fn ply(m: &Mesh) -> Vec<u8> {
    let mut b = format!(
        "ply\nformat binary_little_endian 1.0\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement face {}\nproperty list uchar int vertex_indices\nend_header\n",
        m.v.len(),
        m.t.len()
    )
    .into_bytes();
    b.reserve(m.v.len() * 15 + m.t.len() * 13);
    for (p, c) in m.v.iter().zip(&m.c) {
        for x in p {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b.extend_from_slice(c);
    }
    for t in &m.t {
        b.push(3);
        for i in t {
            b.extend_from_slice(&(*i as i32).to_le_bytes());
        }
    }
    b
}

#[derive(Clone, Copy)]
struct Grid {
    n: [i32; 3],
}

impl Grid {
    fn coord(&self, i: usize) -> [i32; 3] {
        let i = i as i32;
        [i / (self.n[1] * self.n[2]), (i / self.n[2]) % self.n[1], i % self.n[2]]
    }
    fn len(&self) -> usize {
        (self.n[0] * self.n[1] * self.n[2]) as usize
    }
    fn at(&self, c: [i32; 3]) -> usize {
        ((c[0] * self.n[1] + c[1]) * self.n[2] + c[2]) as usize
    }
    fn inb(&self, c: [i32; 3]) -> bool {
        (0..3).all(|k| c[k] >= 0 && c[k] < self.n[k])
    }
}

/// 점을 크기 c 칸마다 평균 하나로
fn thin(p: &[[f32; 3]], c: f32) -> Vec<[f32; 3]> {
    let mut m: HashMap<[i32; 3], ([f32; 3], f32)> = HashMap::new();
    for q in p {
        let e = m.entry(q.map(|a| (a / c).floor() as i32)).or_insert(([0.0; 3], 0.0));
        e.0 = [e.0[0] + q[0], e.0[1] + q[1], e.0[2] + q[2]];
        e.1 += 1.0;
    }
    m.into_values().map(|(s, n)| s.map(|a| a / n)).collect()
}

/// 3×3 대칭 행렬의 가장 작은 고유값 쪽 벡터(야코비 회전)
fn smallest_eig(mut a: [[f32; 3]; 3]) -> [f32; 3] {
    let mut v = [[1.0f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..8 {
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            if a[p][q].abs() < 1e-12 {
                continue;
            }
            let th = 0.5 * (2.0 * a[p][q]).atan2(a[q][q] - a[p][p]);
            let (s, c) = th.sin_cos();
            for k in 0..3 {
                let (akp, akq) = (a[k][p], a[k][q]);
                a[k][p] = c * akp - s * akq;
                a[k][q] = s * akp + c * akq;
            }
            for k in 0..3 {
                let (apk, aqk) = (a[p][k], a[q][k]);
                a[p][k] = c * apk - s * aqk;
                a[q][k] = s * apk + c * aqk;
            }
            for k in 0..3 {
                let (vkp, vkq) = (v[k][p], v[k][q]);
                v[k][p] = c * vkp - s * vkq;
                v[k][q] = s * vkp + c * vkq;
            }
        }
    }
    let i = (0..3).min_by(|&x, &y| a[x][x].partial_cmp(&a[y][y]).unwrap()).unwrap();
    [v[0][i], v[1][i], v[2][i]]
}

/// 부호 거리 칸(속 음수 → 부호를 바꿔 속 양수로 돌려줌): 칸 둘레 r 안 점들의 n·(x − p) 가중 평균(Hoppe).
/// 법선 = 이웃 knn 점 PCA, 칸 채움 속(solid)의 무게 중심 축에서 바깥쪽으로. 바닥 발자국 점은 법선 아래.
/// 점이 r 안에 없는 칸은 칸 채움 속이면 속, 아니면 밖
fn signed(g: &Grid, o: [f32; 3], h: f32, pts: &[[f32; 3]], bottom: &[[f32; 3]], solid: &[bool], op: &Opts) -> Vec<f32> {
    // 속 무게 중심(가로) · 높이 가운데
    let (mut c, mut m) = ([0f32; 3], 0f32);
    for x in 0..g.n[0] {
        for y in 0..g.n[1] {
            for z in 0..g.n[2] {
                if solid[g.at([x, y, z])] {
                    c = [c[0] + x as f32, c[1] + y as f32, c[2] + z as f32];
                    m += 1.0;
                }
            }
        }
    }
    let c = if m > 0.0 { [o[0] + c[0] / m * h, o[1] + c[1] / m * h, o[2] + c[2] / m * h] } else { [o[0], o[1], o[2]] };
    let rn = 2.0 * h;
    let hp = Hash::new(pts.iter().copied(), rn);
    let mut nrm: Vec<[f32; 3]> = Vec::with_capacity(pts.len() + bottom.len());
    let mut near: Vec<(f32, usize)> = vec![];
    for p in pts {
        near.clear();
        hp.each_within(p, rn, |i, d| near.push((d, i)));
        if near.len() > op.knn {
            near.select_nth_unstable_by(op.knn, |a, b| a.0.partial_cmp(&b.0).unwrap());
            near.truncate(op.knn);
        }
        let mut n = if near.len() >= 4 {
            let k = near.len() as f32;
            let mu = near.iter().fold([0f32; 3], |s, &(_, i)| [s[0] + pts[i][0] / k, s[1] + pts[i][1] / k, s[2] + pts[i][2] / k]);
            let mut cv = [[0f32; 3]; 3];
            for &(_, i) in &near {
                let d = [pts[i][0] - mu[0], pts[i][1] - mu[1], pts[i][2] - mu[2]];
                for a in 0..3 {
                    for b in 0..3 {
                        cv[a][b] += d[a] * d[b];
                    }
                }
            }
            smallest_eig(cv)
        } else {
            [p[0] - c[0], p[1] - c[1], p[2] - c[2]]
        };
        let out = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
        if n[0] * out[0] + n[1] * out[1] + n[2] * out[2] < 0.0 {
            n = n.map(|x| -x);
        }
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-9);
        nrm.push(n.map(|x| x / l));
    }
    nrm.extend(bottom.iter().map(|_| [0.0, 0.0, -1.0]));
    let all: Vec<[f32; 3]> = pts.iter().chain(bottom).copied().collect();
    let r = op.sdf_r * h;
    let s2 = (op.sigma * h).powi(2);
    // 점마다 둘레 r 안 칸에 뿌림(모으기보다 빠름): 무게 합 · 무게 × 부호 거리 합
    let (mut sw, mut sd) = (vec![0f32; g.len()], vec![0f32; g.len()]);
    let rc = op.sdf_r.ceil() as i32;
    for (p, n) in all.iter().zip(&nrm) {
        let c = [0, 1, 2].map(|k| ((p[k] - o[k]) / h).round() as i32);
        for dx in -rc..=rc {
            for dy in -rc..=rc {
                for dz in -rc..=rc {
                    let q = [c[0] + dx, c[1] + dy, c[2] + dz];
                    if !g.inb(q) {
                        continue;
                    }
                    let x = [o[0] + q[0] as f32 * h - p[0], o[1] + q[1] as f32 * h - p[1], o[2] + q[2] as f32 * h - p[2]];
                    let d2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
                    if d2 > r * r {
                        continue;
                    }
                    let w = (-d2 / s2).exp();
                    let k = g.at(q);
                    sw[k] += w;
                    sd[k] += w * (n[0] * x[0] + n[1] * x[1] + n[2] * x[2]);
                }
            }
        }
    }
    let f: Vec<f32> = (0..g.len()).map(|k| if sw[k] > 1e-6 { -sd[k] / sw[k] } else if solid[k] { r } else { -r }).collect();
    let mut f = f;
    // 바닥 아래는 밖
    for x in 0..g.n[0] {
        for y in 0..g.n[1] {
            for z in 0..g.n[2] {
                let k = g.at([x, y, z]);
                if o[2] + z as f32 * h < bottom.first().map_or(f32::MIN, |b| b[2]) - 0.5 * h {
                    f[k] = f[k].min(-0.5 * h);
                }
            }
        }
    }
    f
}

/// 상자 모양 부풀림(축마다 따로: r 칸)
fn dilate(g: &Grid, a: &[bool], r: i32) -> Vec<bool> {
    let mut cur = a.to_vec();
    for ax in 0..3 {
        let mut nxt = vec![false; cur.len()];
        for x in 0..g.n[0] {
            for y in 0..g.n[1] {
                for z in 0..g.n[2] {
                    let c = [x, y, z];
                    if !cur[g.at(c)] {
                        continue;
                    }
                    for d in -r..=r {
                        let mut q = c;
                        q[ax] += d;
                        if g.inb(q) {
                            nxt[g.at(q)] = true;
                        }
                    }
                }
            }
        }
        cur = nxt;
    }
    cur
}

/// 26 이웃 깎기(한 칸)
fn erode(g: &Grid, a: &[bool]) -> Vec<bool> {
    let mut out = a.to_vec();
    for x in 0..g.n[0] {
        for y in 0..g.n[1] {
            for z in 0..g.n[2] {
                if !a[g.at([x, y, z])] {
                    continue;
                }
                let keep = (-1..=1).all(|dx| (-1..=1).all(|dy| (-1..=1).all(|dz| {
                    let q = [x + dx, y + dy, z + dz];
                    g.inb(q) && a[g.at(q)]
                })));
                if !keep {
                    out[g.at([x, y, z])] = false;
                }
            }
        }
    }
    out
}

/// 바깥에서 6 이웃으로 껍질 아닌 칸을 따라 들어가 닿지 않은 칸 = 속(껍질 포함)
fn inside(g: &Grid, shell: &[bool]) -> Vec<bool> {
    let mut out = vec![false; shell.len()];
    let mut st = vec![];
    for x in 0..g.n[0] {
        for y in 0..g.n[1] {
            for z in 0..g.n[2] {
                let c = [x, y, z];
                if (0..3).any(|k| c[k] == 0 || c[k] == g.n[k] - 1) && !shell[g.at(c)] && !out[g.at(c)] {
                    out[g.at(c)] = true;
                    st.push(c);
                }
            }
        }
    }
    while let Some(c) = st.pop() {
        for (ax, d) in [(0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1)] {
            let mut q = c;
            q[ax] += d;
            if g.inb(q) && !shell[g.at(q)] && !out[g.at(q)] {
                out[g.at(q)] = true;
                st.push(q);
            }
        }
    }
    out.iter().map(|&e| !e).collect()
}

/// 2D 구멍 메움: 가장자리에서 4 이웃으로 닿지 않는 빈칸을 채움
fn fill_holes_2d(a: &[bool], w: i32, h: i32) -> Vec<bool> {
    let mut ext = vec![false; a.len()];
    let mut st = vec![];
    let id = |x: i32, y: i32| (x * h + y) as usize;
    for x in 0..w {
        for y in 0..h {
            if (x == 0 || y == 0 || x == w - 1 || y == h - 1) && !a[id(x, y)] {
                ext[id(x, y)] = true;
                st.push((x, y));
            }
        }
    }
    while let Some((x, y)) = st.pop() {
        for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
            let (u, v) = (x + dx, y + dy);
            if u >= 0 && v >= 0 && u < w && v < h && !a[id(u, v)] && !ext[id(u, v)] {
                ext[id(u, v)] = true;
                st.push((u, v));
            }
        }
    }
    ext.iter().map(|&e| !e).collect()
}

/// 축 하나 1-2-1 흐림
fn blur(g: &Grid, f: &[f32], ax: usize) -> Vec<f32> {
    let mut out = vec![0f32; f.len()];
    for x in 0..g.n[0] {
        for y in 0..g.n[1] {
            for z in 0..g.n[2] {
                let c = [x, y, z];
                let get = |d: i32| {
                    let mut q = c;
                    q[ax] += d;
                    if g.inb(q) { f[g.at(q)] } else { 0.0 }
                };
                out[g.at(c)] = 0.25 * get(-1) + 0.5 * get(0) + 0.25 * get(1);
            }
        }
    }
    out
}

/// surface nets: 등면이 지나는 칸마다 꼭짓점 하나(칸 모서리 교차점 평균), 부호가 바뀌는 격자 모서리마다 둘레 네 칸의 사각형(삼각형 둘).
/// 좌표는 칸 단위(격자점 i 의 자리 = i)
fn surface_nets(g: &Grid, f: &[f32], iso: f32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let cn = [g.n[0] - 1, g.n[1] - 1, g.n[2] - 1];
    let cid = |c: [i32; 3]| ((c[0] * cn[1] + c[1]) * cn[2] + c[2]) as usize;
    let mut vid = vec![u32::MAX; (cn[0] * cn[1] * cn[2]).max(0) as usize];
    let mut v = vec![];
    const E: [[usize; 2]; 12] = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
    for x in 0..cn[0] {
        for y in 0..cn[1] {
            for z in 0..cn[2] {
                let corner = |i: usize| [x + (i & 1) as i32, y + ((i >> 1) & 1) as i32, z + ((i >> 2) & 1) as i32];
                let val: [f32; 8] = std::array::from_fn(|i| f[g.at(corner(i))] - iso);
                let pos = val.iter().filter(|&&a| a > 0.0).count();
                if pos == 0 || pos == 8 {
                    continue;
                }
                let (mut s, mut m) = ([0f32; 3], 0f32);
                for [a, b] in E {
                    if (val[a] > 0.0) != (val[b] > 0.0) {
                        let t = val[a] / (val[a] - val[b]);
                        let (pa, pb) = (corner(a), corner(b));
                        for k in 0..3 {
                            s[k] += pa[k] as f32 + t * (pb[k] - pa[k]) as f32;
                        }
                        m += 1.0;
                    }
                }
                vid[cid([x, y, z])] = v.len() as u32;
                v.push(s.map(|a| a / m));
            }
        }
    }
    let mut t = vec![];
    for ax in 0..3 {
        let (u, w) = ((ax + 1) % 3, (ax + 2) % 3);
        for x in 0..g.n[0] {
            for y in 0..g.n[1] {
                for z in 0..g.n[2] {
                    let p = [x, y, z];
                    let mut q = p;
                    q[ax] += 1;
                    if q[ax] >= g.n[ax] || p[u] < 1 || p[w] < 1 || p[u] >= cn[u] || p[w] >= cn[w] {
                        continue;
                    }
                    let (a, b) = (f[g.at(p)] > iso, f[g.at(q)] > iso);
                    if a == b {
                        continue;
                    }
                    let cell = |du: i32, dw: i32| {
                        let mut c = p;
                        c[u] += du;
                        c[w] += dw;
                        vid[cid(c)]
                    };
                    let (c00, c10, c11, c01) = (cell(-1, -1), cell(0, -1), cell(0, 0), cell(-1, 0));
                    if [c00, c10, c11, c01].contains(&u32::MAX) {
                        continue;
                    }
                    // 속(a)에서 밖으로 ax 양의 방향: (u, w) 오른손 차례가 바깥을 보게
                    if a {
                        t.push([c00, c10, c11]);
                        t.push([c00, c11, c01]);
                    } else {
                        t.push([c00, c11, c10]);
                        t.push([c00, c01, c11]);
                    }
                }
            }
        }
    }
    (v, t)
}

/// Taubin 다듬기(λ 0.5 · μ −0.53): 줄지 않게 매끈히
fn taubin(v: &mut [[f32; 3]], t: &[[u32; 3]], iters: usize) {
    // 이웃(모서리) CSR
    let mut e: Vec<(u32, u32)> = Vec::with_capacity(t.len() * 6);
    for tri in t {
        for k in 0..3 {
            let (a, b) = (tri[k], tri[(k + 1) % 3]);
            e.push((a, b));
            e.push((b, a));
        }
    }
    e.sort_unstable();
    e.dedup();
    let mut start = vec![0usize; v.len() + 1];
    for &(a, _) in &e {
        start[a as usize + 1] += 1;
    }
    for i in 0..v.len() {
        start[i + 1] += start[i];
    }
    let mut old = v.to_vec();
    for _ in 0..iters {
        for lam in [0.5f32, -0.53] {
            old.copy_from_slice(v);
            for i in 0..v.len() {
                let ns = &e[start[i]..start[i + 1]];
                if ns.is_empty() {
                    continue;
                }
                let mut m = [0f32; 3];
                for &(_, j) in ns {
                    for k in 0..3 {
                        m[k] += old[j as usize][k];
                    }
                }
                let c = ns.len() as f32;
                for k in 0..3 {
                    v[i][k] = old[i][k] + lam * (m[k] / c - old[i][k]);
                }
            }
        }
    }
}

/// 점 찾기 칸(크기 r, 조밀 CSR): 반경 r 안 점은 둘레 27 칸에
struct Hash {
    r: f32,
    pts: Vec<[f32; 3]>,
    start: Vec<u32>,
    idx: Vec<u32>,
    lo: [i32; 3],
    n: [i32; 3],
}

impl Hash {
    fn new(p: impl Iterator<Item = [f32; 3]>, r: f32) -> Hash {
        let pts: Vec<[f32; 3]> = p.collect();
        let cell = |q: &[f32; 3]| q.map(|a| (a / r).floor() as i32);
        let (mut lo, mut hi) = ([i32::MAX; 3], [i32::MIN; 3]);
        for q in &pts {
            let c = cell(q);
            for k in 0..3 {
                lo[k] = lo[k].min(c[k]);
                hi[k] = hi[k].max(c[k]);
            }
        }
        if pts.is_empty() {
            return Hash { r, pts, start: vec![0], idx: vec![], lo: [0; 3], n: [0; 3] };
        }
        let n = [0, 1, 2].map(|k| hi[k] - lo[k] + 1);
        let lin = |c: [i32; 3]| (((c[0] - lo[0]) * n[1] + (c[1] - lo[1])) * n[2] + (c[2] - lo[2])) as usize;
        let nc = (n[0] * n[1] * n[2]) as usize;
        let mut start = vec![0u32; nc + 1];
        let cs: Vec<usize> = pts.iter().map(|q| lin(cell(q))).collect();
        for &c in &cs {
            start[c + 1] += 1;
        }
        for c in 0..nc {
            start[c + 1] += start[c];
        }
        let mut fill = start.clone();
        let mut idx = vec![0u32; pts.len()];
        for (i, &c) in cs.iter().enumerate() {
            idx[fill[c] as usize] = i as u32;
            fill[c] += 1;
        }
        Hash { r, pts, start, idx, lo, n }
    }
    fn each_within(&self, p: &[f32; 3], d: f32, mut f: impl FnMut(usize, f32)) {
        let c = p.map(|a| (a / self.r).floor() as i32);
        let d2 = d * d;
        for x in (c[0] - 1).max(self.lo[0])..=(c[0] + 1).min(self.lo[0] + self.n[0] - 1) {
            for y in (c[1] - 1).max(self.lo[1])..=(c[1] + 1).min(self.lo[1] + self.n[1] - 1) {
                let base = (((x - self.lo[0]) * self.n[1] + (y - self.lo[1])) * self.n[2]) as usize;
                let (z0, z1) = ((c[2] - 1).max(self.lo[2]), (c[2] + 1).min(self.lo[2] + self.n[2] - 1));
                if z0 > z1 {
                    continue;
                }
                let (a, b) = (self.start[base + (z0 - self.lo[2]) as usize], self.start[base + (z1 - self.lo[2]) as usize + 1]);
                for &i in &self.idx[a as usize..b as usize] {
                    let q = &self.pts[i as usize];
                    let e2 = (q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2) + (q[2] - p[2]).powi(2);
                    if e2 <= d2 {
                        f(i as usize, e2.sqrt());
                    }
                }
            }
        }
    }
    fn any_within(&self, p: &[f32; 3], d: f32) -> bool {
        let mut hit = false;
        self.each_within(p, d, |_, _| hit = true);
        hit
    }
}

// ---------------- 기본 모양 맞춤(회전체) + 쌍대 등고 ----------------

/// 3×3 대칭 행렬 고유 분해(야코비): (고유값, 열 = 고유 벡터)
fn eig3(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..12 {
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            if a[p][q].abs() < 1e-18 {
                continue;
            }
            let th = 0.5 * (2.0 * a[p][q]).atan2(a[q][q] - a[p][p]);
            let (s, c) = th.sin_cos();
            for k in 0..3 {
                let (akp, akq) = (a[k][p], a[k][q]);
                a[k][p] = c * akp - s * akq;
                a[k][q] = s * akp + c * akq;
            }
            for k in 0..3 {
                let (apk, aqk) = (a[p][k], a[q][k]);
                a[p][k] = c * apk - s * aqk;
                a[q][k] = s * apk + c * aqk;
            }
            for k in 0..3 {
                let (vkp, vkq) = (v[k][p], v[k][q]);
                v[k][p] = c * vkp - s * vkq;
                v[k][q] = s * vkp + c * vkq;
            }
        }
    }
    ([a[0][0], a[1][1], a[2][2]], v)
}

/// 맞춘 모양 면 뽑기 격자 칸 수 상한(넘으면 칸을 키움)
const DC_CELLS: f32 = 300_000.0;
/// 회전체 원 맞춤에서 몸통 밖으로 보는 반지름 배수(바깥 껍질 가운데 반지름의 이만큼 넘는 점은 손잡이 · 주둥이)
const SHELL_OUT: f32 = 1.12;
/// 열린 그릇 벽 두께 상한(m)
const WALL_MAX: f32 = 0.007;
/// 둥근 정도 문턱: 방위별 바깥 반지름의 표준 편차 ÷ 평균이 이 아래인 열린 그릇은 회전체(방위 ROUND_SEC 칸 가운데 ROUND_MIN_SEC 칸 이상 잴 때)
const ROUND_DEV: f32 = 0.06;
const ROUND_SEC: usize = 16;
const ROUND_MIN_SEC: usize = 12;
/// 회전체 원 · 반지름을 관측 점으로만 재는 조건: 관측 점 수, 관측 점이 든 방위 칸 수(ROUND_SEC 가운데)
const REV_OBS_N: usize = 64;
const REV_OBS_SEC: usize = 10;

/// 맞춘 회전체(세운 것: 밑 zb · 윗면 zt)
#[derive(Clone)]
struct Fit {
    /// 축
    c: [f32; 2],
    /// 높이 칸(zb 부터 h 마다)별 반지름
    r: Vec<f32>,
    zb: f32,
    zt: f32,
    h: f32,
    /// 위가 열린 속: (벽 두께, 속 바닥 높이)
    cav: Option<(f32, f32)>,
}

impl Fit {
    /// 쌍대 등고로 면(모양 둘레 두 칸 여유 격자). extra: 더할 덩어리(장, 범위 lo · hi) — 합집합
    fn mesh(&self, extra: Option<(&(dyn Fn([f32; 3]) -> f32 + Sync), [f32; 3], [f32; 3])>) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        // 칸: 맞춤 칸, 열린 속이면 벽 두께의 절반 이하(벽이 칸 사이로 빠지지 않게). 칸 수는 DC_CELLS 안
        let mut h = match self.cav {
            Some((w, _)) => self.h.min(0.5 * w),
            None => self.h,
        };
        let (c, rr) = (self.c, self.wide());
        let (mut lo, mut hi) = ([c[0] - rr, c[1] - rr, self.zb.min(self.cav.map_or(self.zb, |x| x.1))], [c[0] + rr, c[1] + rr, self.zt]);
        if let Some((_, a, b)) = extra {
            for k in 0..3 {
                lo[k] = lo[k].min(a[k]);
                hi[k] = hi[k].max(b[k]);
            }
        }
        let vol = (0..3).map(|k| hi[k] - lo[k] + 5.0 * h).product::<f32>();
        h = h.max((vol / DC_CELLS).cbrt());
        let o = lo.map(|x| x - 2.0 * h);
        let n = [0, 1, 2].map(|k| ((hi[k] - lo[k]) / h).ceil() as i32 + 5);
        let g = Grid { n };
        let pos = |q: [i32; 3]| [o[0] + q[0] as f32 * h, o[1] + q[1] as f32 * h, o[2] + q[2] as f32 * h];
        let field = |p: [f32; 3]| match extra {
            Some((e, _, _)) => self.field(p).max(e(p)),
            None => self.field(p),
        };
        // 장 값: x 판을 스레드에 나눠
        let mut f = vec![0f32; g.len()];
        let slab = (n[1] * n[2]) as usize;
        let nt = std::thread::available_parallelism().map_or(1, |x| x.get()).min(8);
        let per = (n[0] as usize).div_ceil(nt);
        std::thread::scope(|sc| {
            for (ti, chunk) in f.chunks_mut(per * slab).enumerate() {
                let field = &field;
                sc.spawn(move || {
                    for (j, v) in chunk.iter_mut().enumerate() {
                        let i = ti * per * slab + j;
                        *v = field(pos(g.coord(i)));
                    }
                });
            }
        });
        dual_contour(&g, &f, pos, field, h)
    }
    /// 가로 부호 거리(속 양수, m): 높이 z 에서 바깥 면까지
    fn dxy(&self, x: f32, y: f32, z: f32) -> f32 {
        let (c, r) = (&self.c, &self.r);
        let f = ((z - self.zb) / self.h).clamp(0.0, (r.len() - 1) as f32);
        let i = (f.floor() as usize).min(r.len() - 1);
        let j = (i + 1).min(r.len() - 1);
        let rz = r[i] + (f - i as f32) * (r[j] - r[i]);
        rz - (x - c[0]).hypot(y - c[1])
    }
    /// 가장 큰 반지름
    fn wide(&self) -> f32 {
        self.r.iter().fold(0f32, |a, &b| a.max(b))
    }
    /// 위에서 본 발자국 부호 거리(가장 큰 반지름)
    fn foot(&self, x: f32, y: f32) -> f32 {
        self.wide() - (x - self.c[0]).hypot(y - self.c[1])
    }
    /// 장(속 양수): 바깥 기둥에서 열린 속을 뺀 것
    fn field(&self, p: [f32; 3]) -> f32 {
        let d = self.dxy(p[0], p[1], p[2]);
        let f = d.min(self.zt - p[2]).min(p[2] - self.zb);
        match self.cav {
            Some((w, zf)) => f.min(-(d - w).min(p[2] - zf)),
            None => f,
        }
    }
}

/// 회전체를 높이 점 hp(점, 관측 점인가: 완성 점 + 가로로 가까운 관측 점)에 맞춘다. 윗면 높이 · 열린 속도 hp 로 재고, 회전체가 아니면([`choose`]) 없음
fn fit_prim(hp: &[([f32; 3], bool)], obs: &[[f32; 3]], zb: f32, h: f32, op: &Opts, memo: Option<&mut Hist>) -> Option<Fit> {
    let pts: Vec<[f32; 3]> = hp.iter().map(|q| q.0).collect();
    let pts = &pts[..];
    if pts.len() < 32 {
        return None;
    }
    let pct = |v: &mut Vec<f32>, f: f32| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[((v.len() - 1) as f32 * f).round() as usize]
    };
    let tau = op.tau.max(h);
    let score = |f: &Fit| pts.iter().filter(|p| f.field(**p).abs() < tau).count() as f32 / pts.len() as f32;
    let zt0 = pct(&mut pts.iter().map(|p| p[2]).collect(), 0.99);
    // 회전체: 가로 원(Kasa), 안쪽 점(반지름 하위 30 %)과 몸통 밖 점(바깥 껍질 가운데 반지름의 SHELL_OUT 배 넘게: 손잡이 · 주둥이)을
    // 빼며 세 번 → 높이 칸별 반지름. 관측 점이 몸통을 둘러싸면(REV_OBS_N 점 이상, 방위 REV_OBS_SEC / ROUND_SEC 칸 이상) 관측 점으로만 잰다:
    // 완성 모양은 모델 깊이 머그를 8–9 mm 옆에 그리고, 관측 점은 1–2 mm 안에 있다
    let circle = |set: &[[f32; 3]]| -> Option<([f32; 2], Vec<bool>)> {
        let mut keep = vec![true; set.len()];
        let mut cr = [0f32; 2];
        let p0 = set[0];
        for _ in 0..3 {
            let (mut m, mut r) = ([[0f64; 3]; 3], [0f64; 3]);
            for (p, _) in set.iter().zip(&keep).filter(|x| *x.1) {
                let (x, y) = ((p[0] - p0[0]) as f64, (p[1] - p0[1]) as f64);
                let row = [x, y, 1.0];
                for i in 0..3 {
                    for j in 0..3 {
                        m[i][j] += row[i] * row[j];
                    }
                    r[i] += row[i] * (x * x + y * y);
                }
            }
            let s = solve3(m, r)?;
            cr = [(s[0] / 2.0 + p0[0] as f64) as f32, (s[1] / 2.0 + p0[1] as f64) as f32];
            let rs: Vec<f32> = set.iter().map(|p| (p[0] - cr[0]).hypot(p[1] - cr[1])).collect();
            let r30 = pct(&mut rs.clone(), 0.3);
            let mut outer: Vec<f32> = rs.iter().copied().filter(|&x| x > r30).collect();
            let rmed = pct(&mut outer, 0.5);
            keep = rs.iter().map(|&x| x > r30 && x < SHELL_OUT * rmed).collect();
        }
        Some((cr, keep))
    };
    let sector = |c: [f32; 2], p: &[f32; 3]| (((p[1] - c[1]).atan2(p[0] - c[0]) + std::f32::consts::PI) / std::f32::consts::TAU * ROUND_SEC as f32) as usize % ROUND_SEC;
    let (c_all, _) = circle(pts)?;
    let mut seen = [false; ROUND_SEC];
    obs.iter().for_each(|p| seen[sector(c_all, p)] = true);
    let rpts: &[[f32; 3]] = if obs.len() >= REV_OBS_N && seen.iter().filter(|&&x| x).count() >= REV_OBS_SEC { obs } else { pts };
    let (cr, keep) = circle(rpts)?;
    // 둥근 정도: 방위 ROUND_SEC 칸마다 바깥 껍질(몸통 안 점, 책상 1 cm 위) 반지름의 80 % 분위를 재 그 표준 편차 ÷ 평균.
    // 원기둥은 잡음만큼(0.01–0.05), 네모 기둥은 모서리만큼(0.07–0.14) 크다. 열린 그릇의 안쪽 벽 점은 80 % 분위에 끌리지 않는다
    let mut circ = f32::INFINITY;
    {
        let mut sec: Vec<Vec<f32>> = vec![vec![]; ROUND_SEC];
        for (p, _) in rpts.iter().zip(&keep).filter(|x| *x.1 && x.0[2] > zb + 0.01) {
            sec[sector(cr, p)].push((p[0] - cr[0]).hypot(p[1] - cr[1]));
        }
        let r: Vec<f32> = sec.iter_mut().filter(|v| v.len() >= 5).map(|v| pct(v, 0.8)).collect();
        if r.len() >= ROUND_MIN_SEC {
            let m = r.iter().sum::<f32>() / r.len() as f32;
            circ = (r.iter().map(|x| (x - m) * (x - m)).sum::<f32>() / r.len() as f32).sqrt() / m.max(1e-4);
        }
    }
    let ring = ring(obs, zb).filter(|r| r.circ <= ROUND_DEV);
    let nb = (((zt0 - zb) / h).ceil() as usize + 1).max(2);
    let mut bins: Vec<Vec<f32>> = vec![vec![]; nb];
    for p in rpts {
        let i = (((p[2] - zb) / h).floor().max(0.0) as usize).min(nb - 1);
        bins[i].push((p[0] - cr[0]).hypot(p[1] - cr[1]));
    }
    // 칸 반지름 = 바깥 껍질 점(95 % 의 0.6 배 넘는) 반지름의 가운데 값, 그 곡선을 높이의 1 차식 하나로([`crate::complete::smooth_profile`])
    let rb: Vec<(f32, f32)> = bins
        .iter_mut()
        .map(|b| {
            if b.len() < 5 {
                return (f32::NAN, 0.0);
            }
            let r95 = pct(b, 0.95);
            let mut sh: Vec<f32> = b.iter().copied().filter(|&r| r > 0.6 * r95).collect();
            (pct(&mut sh, 0.5), b.len() as f32)
        })
        .collect();
    let rz = crate::complete::smooth_profile(&rb)?;
    let mut f = Fit { c: cr, r: rz, zb, zt: zt0, h, cav: None };
    // 윗면 · 열린 속을 정한 뒤 점 몫을 잼(열린 그릇은 안쪽 벽 점도 면에 붙음)
    let tops = col_tops(hp, [0.0, 0.0], h);
    // 윗면: 발자국 안 완성 점 · 관측 점 각각의 op.ztop 백분위 가운데 높은 쪽(완성이 짧게 나와도 본 윗면까지)
    for ob in [false, true] {
        let mut z: Vec<f32> = hp.iter().filter(|q| q.1 == ob && f.foot(q.0[0], q.0[1]) > -h).map(|q| q.0[2]).collect();
        if z.len() >= 8 {
            let zq = pct(&mut z, op.ztop);
            f.zt = if ob { f.zt.max(zq) } else { zq };
        }
    }
    // 열린 속: 벽에서 cav_m 안쪽 칸의 꼭대기(관측 점이 있으면 관측 점만)가 윗면보다 충분히 낮으면
    let dmin = op.cav_d.max(0.2 * (f.zt - zb));
    let (lo, hi) = hp.iter().fold(([f32::MAX; 2], [f32::MIN; 2]), |a, q| ([a.0[0].min(q.0[0]), a.0[1].min(q.0[1])], [a.1[0].max(q.0[0]), a.1[1].max(q.0[1])]));
    let (mut low, mut n, mut zs) = (0usize, 0usize, vec![]);
    for x in (lo[0] / h).floor() as i32..=(hi[0] / h).ceil() as i32 {
        for y in (lo[1] / h).floor() as i32..=(hi[1] / h).ceil() as i32 {
            if f.dxy(x as f32 * h, y as f32 * h, f.zt) < op.cav_m.max(2.0 * h) {
                continue;
            }
            n += 1;
            let t = tops.get(&(x, y)).copied().unwrap_or(zb);
            if t < f.zt - dmin {
                low += 1;
                zs.push(t);
            }
        }
    }
    // 테두리(벽 띠)가 둘레 여러 방향(op.rim_fit 이상)에서 높아야 열린 그릇
    let band = (lo[0] / h).floor() as i32..=(hi[0] / h).ceil() as i32;
    let rim = band.flat_map(|x| ((lo[1] / h).floor() as i32..=(hi[1] / h).ceil() as i32).map(move |y| (x, y))).filter_map(|(x, y)| {
        let d = f.dxy(x as f32 * h, y as f32 * h, f.zt);
        (d > -h && d < op.cav_m.max(2.0 * h)).then(|| tops.get(&(x, y)).map(|&t| ([x as f32 * h, y as f32 * h], t))).flatten()
    });
    // 관측 점이 속이 빈 것을 보여 줌: 안쪽 관측 점(벽에서 cav_m 안쪽)의 가운데 높이가 윗면보다 충분히 낮음. 완성이 속을 채워
    // 칸 꼭대기가 높아도(모델 깊이 머그: 안쪽 점은 36 mm 까지 내려가는데 테두리 95 mm, 메시는 25 mm 차 붓기 대상에서 빠짐) 열린 속
    let mut zi: Vec<f32> = hp.iter().filter(|q| q.1 && f.dxy(q.0[0], q.0[1], f.zt) >= op.cav_m.max(2.0 * h)).map(|q| q.0[2]).collect();
    let hollow = zi.len() >= 8 && pct(&mut zi, 0.5) < f.zt - dmin;
    let lows = n >= 6 && low as f32 >= op.cav_frac * n as f32;
    if (lows || hollow) && rim_round(rim, f.c, f.zt - 0.5 * dmin) >= op.rim_fit {
        let zf = if lows { pct(&mut zs, 0.5) } else { pct(&mut zi, 0.5) };
        let zf = if zf < zb + 1.5 * h { zb - 2.0 * h } else { zf };
        let mut ds: Vec<f32> = hp.iter().filter(|q| q.0[2] > f.zt - 3.0 * h).map(|q| f.dxy(q.0[0], q.0[1], q.0[2])).filter(|&d| d > 0.0).collect();
        // 벽 두께: 테두리 고리 점이 바깥 면에서 안으로 들어온 폭(75 % 분위), WALL_MAX 까지(잡음 띠가 벽을 10 mm 로 부풀리던 것)
        let w = if ds.len() < 8 { op.wall } else { pct(&mut ds, 0.75) };
        f.cav = Some((w.clamp(op.wall, WALL_MAX), zf));
    }
    let (mut sr, mut circ) = (score(&f), circ);
    if let Some(r) = &ring {
        // 관측 점에서 벽을 찾았으면 그 벽이 모양이다: 완성 점은 벽을 번지게 하고 속을 채운다
        (sr, circ) = (r.share, r.circ);
        f = r.fit(obs, zb, h, op);
    }
    let Some(m) = memo else {
        return choose(sr, f.cav.is_some(), circ, op).then_some(f);
    };
    // 종류는 물체마다 한 번: 앞 판들 증거의 무게 평균(무게 = 맞춘 관측 점 수, 앞 판들은 VOTE_DECAY 배)으로 고르고, 증거 무게가
    // LOCK_W 를 넘은 뒤 고른 것이 회전체면 그 뒤로는 그대로 둔다
    let v = &mut m.vote;
    let (w0, w) = (VOTE_DECAY * v[2], hp.iter().filter(|q| q.1).count().max(1) as f32);
    let avg = |a: f32, b: f32| (w0 * a + w * b) / (w0 + w);
    let circ = circ.min(1.0);
    m.round = avg(if w0 > 0.0 { m.round } else { circ }, circ);
    *v = [avg(v[0], sr), avg(v[1], f.cav.is_some() as u8 as f32), w0 + w];
    if !m.locked {
        if !choose(v[0], v[1] > 0.5, m.round, op) {
            m.fit = None;
            return None;
        }
        m.locked = v[2] >= LOCK_W;
    }
    // 굳은 모양은 다시 짜지 않고 다듬기만: 앞 판 모양이 지금 관측 점을 새 모양만큼(면에서 tau 안 관측 점 수) 받치면 앞 판 모양 그대로
    // (완성이 한 번 크게 틀어져도 컵이 그 틀린 완성을 따라 바뀌지 않게)
    let meas = |f: &Fit| hp.iter().filter(|q| q.1 && f.field(q.0).abs() < tau).count();
    let fit = match m.fit.take() {
        Some(old) if m.locked && meas(&old) >= meas(&f) => old,
        _ => f,
    };
    m.fit = Some(fit.clone());
    Some(fit)
}

/// 둥근 벽 찾기: 벽 점으로 볼 높이(밑에서, m) · 있어야 할 점 수 · 곡면에서 벽 점으로 치는 거리(m)
const RING_FOOT: f32 = 0.008;
const RING_N: usize = 50;
const RING_NEAR: f32 = 0.006;
/// 벽 지름이 점들의 긴 폭의 이 배를 넘지 않는다
const RING_FIT: f32 = 1.1;
/// 벽이 기울었다고 볼 위아래 반지름 차(m)
const RING_SLANT: f32 = 0.004;
/// 이보다 낮은 두루마리는 윗면의 띠로 두께를 잰다: 높이 · 띠의 너비(m)
const ROLL_LOW: (f32, f32) = (0.035, 0.014);
/// 벽 점의 몫(곧은 벽 · 기운 벽: 기운 원뿔은 상자 귀퉁이에도 반쯤 걸친다) · 벽 점이 있는 방위 수(ROUND_SEC 가운데)
const RING_SHARE: (f32, f32) = (0.5, 0.62);
const RING_SEC: usize = 9;
/// 벽 두께의 범위(m). 아래는 메시 칸과 집게가 가리는 얇기
const RING_WALL: (f32, f32) = (0.002, 0.03);

/// 관측 점만으로 찾은 둥근 벽: 높이 z(밑에서)의 가운데 반지름 a + b z, 거기서 바깥 · 안쪽 면까지(out > inn)
struct Ring {
    c: [f32; 2],
    a: f32,
    b: f32,
    out: f32,
    inn: f32,
    share: f32,
    circ: f32,
}

/// 관측 점은 벽 두께만 한 띠에 모여 있고, 그 밖의 것(모델 깊이 · 물체 가장자리의 번짐, 붙은 이웃 점)은 흩어져 있다: 띠에 가장 많은 점이 드는
/// 곡면을 여러 자리에서 시작해 찾는다. 가운데 값 · 최소 제곱은 번진 점에 끌려 벽이 번진 만큼 두꺼워진다
fn ring(obs: &[[f32; 3]], zb: f32) -> Option<Ring> {
    let side: Vec<[f32; 3]> = obs.iter().filter(|p| p[2] > zb + RING_FOOT).map(|p| [p[0], p[1], p[2] - zb]).collect();
    if side.len() < RING_N {
        return None;
    }
    let (lo, hi) = side.iter().fold(([f32::MAX; 3], [f32::MIN; 3]), |a, p| ([0, 1, 2].map(|k| a.0[k].min(p[k])), [0, 1, 2].map(|k| a.1[k].max(p[k]))));
    let mid = [0, 1].map(|k| side.iter().map(|p| p[k]).sum::<f32>() / side.len() as f32);
    let half = [0, 1].map(|k| 0.5 * (lo[k] + hi[k]));
    let slant = hi[2] - lo[2] > 0.02;
    let e = |q: &[f32; 4], p: &[f32; 3]| (p[0] - q[0]).hypot(p[1] - q[1]) - q[2] - q[3] * p[2];
    let mut best: Option<(f32, [f32; 4])> = None;
    for s in [mid, half] {
        for (dx, dy) in [(0.0, 0.0), (0.01, 0.0), (-0.01, 0.0), (0.0, 0.01), (0.0, -0.01)] {
            let c = [s[0] + dx, s[1] + dy];
            let mut r: Vec<f32> = side.iter().map(|p| (p[0] - c[0]).hypot(p[1] - c[1])).collect();
            r.sort_by(f32::total_cmp);
            let mut q = [c[0], c[1], r[r.len() * 6 / 10], 0.0];
            for scale in [0.012f32, 0.012, 0.009, 0.007, 0.005, 0.004, 0.003, 0.003, 0.003, 0.003] {
                let (mut m, mut v) = ([[0f64; 4]; 4], [0f64; 4]);
                for p in &side {
                    let (d, x) = ((p[0] - q[0]).hypot(p[1] - q[1]).max(1e-4), e(&q, p));
                    let w = 1.0 / (1.0 + (x / scale).powi(2)).powi(2);
                    let j = [-(p[0] - q[0]) / d, -(p[1] - q[1]) / d, -1.0, -p[2]];
                    for i in 0..4 {
                        for k in 0..4 {
                            m[i][k] += (w * j[i] * j[k]) as f64;
                        }
                        v[i] -= (w * j[i] * x) as f64;
                    }
                }
                if !slant {
                    m[3] = [0.0, 0.0, 0.0, 1.0];
                    v[3] = 0.0;
                }
                let Some(d) = solve4(m, v) else { break };
                (0..4).for_each(|i| q[i] += d[i] as f32);
            }
            let score = side.iter().map(|p| (-(e(&q, p) / 0.003).powi(2)).exp()).sum::<f32>();
            if q.iter().all(|x| x.is_finite()) && (0.01..0.15).contains(&q[2]) && q[3].abs() < 1.2 && best.is_none_or(|b| score > b.0) {
                best = Some((score, q));
            }
        }
    }
    let mut q = best?.1;
    // 위아래로 이만큼 못 미치게 벌어진 것은 깊이가 높이에 따라 어긋난 것이다: 곧은 벽
    if (q[3] * (hi[2] - lo[2])).abs() < RING_SLANT {
        (q[2], q[3]) = (q[2] + 0.5 * q[3] * (lo[2] + hi[2]), 0.0);
    }
    let q = q;
    // 둘레의 반 넘게 보인 원은 점들의 폭보다 크지 않다: 납작하거나 각진 것에 걸친 큰 원뿔을 거른다
    let widest = q[2] + (q[3] * lo[2]).max(q[3] * hi[2]);
    if q[2] + (q[3] * lo[2]).min(q[3] * hi[2]) < 0.01 || 2.0 * widest > RING_FIT * (hi[0] - lo[0]).max(hi[1] - lo[1]) {
        return None;
    }
    let sector = |p: &[f32; 3]| (((p[1] - q[1]).atan2(p[0] - q[0]) + std::f32::consts::PI) / std::f32::consts::TAU * ROUND_SEC as f32) as usize % ROUND_SEC;
    let near: Vec<(f32, usize)> = side.iter().map(|p| (e(&q, p), sector(p))).filter(|x| x.0.abs() < RING_NEAR).collect();
    let mut by: Vec<Vec<f32>> = vec![vec![]; ROUND_SEC];
    near.iter().for_each(|x| by[x.1].push(x.0));
    let r: Vec<f32> = by.iter_mut().filter(|v| v.len() >= 2).map(|v| { v.sort_by(f32::total_cmp); v[v.len() / 2] }).collect();
    let share = near.len() as f32 / side.len() as f32;
    // 테두리도 둘레를 돌아야 한다(높이의 위 3분의 1)
    let mut rim = [false; ROUND_SEC];
    side.iter().filter(|p| p[2] > hi[2] - (hi[2] - lo[2]) / 3.0 && e(&q, p).abs() < RING_NEAR).for_each(|p| rim[sector(p)] = true);
    if share < if q[3] == 0.0 { RING_SHARE.0 } else { RING_SHARE.1 } || r.len() < RING_SEC || rim.iter().filter(|&&x| x).count() < RING_SEC {
        return None;
    }
    let m = r.iter().sum::<f32>() / r.len() as f32;
    let wide = q[2] + q[3] * 0.5 * (lo[2] + hi[2]);
    let circ = (r.iter().map(|x| (x - m) * (x - m)).sum::<f32>() / r.len() as f32).sqrt() / wide.max(1e-3);
    // 벽 두께: 옆면 점만으로(윗면 가장자리의 점은 번져 흩어진다). 지도의 점은 칸마다 모은 평균이라 안팎 면 사이에 고르게 놓인다
    let top = hi[2] - 0.01;
    let edge = |mut x: Vec<f32>| {
        x.sort_by(f32::total_cmp);
        let at = |f: f32| x[((x.len() - 1) as f32 * f) as usize];
        (at(0.1), at(0.9))
    };
    let low: Vec<f32> = side.iter().filter(|p| p[2] < top).map(|p| e(&q, p)).filter(|x| x.abs() < RING_NEAR).collect();
    let (mut inn, mut out) = edge(if low.len() >= 20 { low } else { near.iter().map(|x| x.0).collect() });
    let mut flat = false;
    if hi[2] < ROLL_LOW.0 {
        // 납작한 두루마리는 거의 윗면만 보인다: 윗면 점이 이어진 띠가 벽이다(점은 칸 하나 안에서 흩어져 띠 양쪽이 2 mm 씩 넓다)
        let bin = |i: i32| side.iter().filter(|p| ((e(&q, p) / 0.002).floor() as i32) == i).count();
        let peak = (-3..3).map(bin).max().unwrap_or(0);
        let run = |d: i32| (1..=(RING_WALL.1 / 0.002) as i32).take_while(|i| bin(d * i) * 5 >= peak).count() as f32 * 0.002;
        let (a, b) = (run(-1), run(1));
        if a + b >= ROLL_LOW.1 {
            (inn, out, flat) = (0.002 - a, b, true);
        }
    }
    // 두꺼운 두루마리: 안쪽 면이나 바깥 면이 따로 한 띠를 이룬다. 띠 사이 옆면이 비어 있어야 한다: 자리가 어긋나 쌓인 점은 사이도 차 있다
    let slab = |a: f32| {
        let k: Vec<usize> = side.iter().filter(|p| p[2] < top && (a - 0.002..a + 0.002).contains(&e(&q, p))).map(sector).collect();
        let mut s = [false; ROUND_SEC];
        k.iter().for_each(|&i| s[i] = true);
        (k.len(), s.iter().filter(|&&x| x).count())
    };
    let main = slab(0.0).0;
    for d in (8..=(RING_WALL.1 * 1e3) as i32).map(|d| d as f32 * 1e-3) {
        for d in [-d, d] {
            let (n, s) = slab(d);
            if n * 4 >= main && s * 2 >= r.len() && slab(0.5 * d).0 * 2 < n.min(main) {
                (inn, out) = (inn.min(d), out.max(d));
            }
        }
    }
    // 한 띠뿐이면 얇은 벽이다: 이보다 넓은 띠는 자리가 어긋나 쌓인 점
    if !flat && inn > -0.008 && out < 0.008 && out - inn > WALL_MAX {
        let mid = 0.5 * (inn + out);
        (inn, out) = (mid - 0.5 * WALL_MAX, mid + 0.5 * WALL_MAX);
    }
    Some(Ring { c: [q[0], q[1]], a: q[2], b: q[3], out, inn, share, circ })
}

/// 위에서 본 관측 점의 칸(m): 지도 물체 점의 성긴 쪽 간격
const LID_CELL: f32 = 0.006;
/// 안쪽 원의 이 몫보다 적은 칸에서만 윗면 높이의 점이 보이면 열린 것이고, 이 몫 넘게 낮은 점이 보이면 속 바닥이 있다
const LID_MAX: f32 = 0.3;
const FLOOR_MIN: f32 = 0.15;

impl Ring {
    fn off(&self, p: &[f32; 3], zb: f32) -> f32 {
        (p[0] - self.c[0]).hypot(p[1] - self.c[1]) - self.a - self.b * (p[2] - zb)
    }
    /// 이 벽의 회전체. 카메라는 위에서 보므로 뚜껑이 있으면 안쪽에 윗면 높이의 점이 있다: 없으면 열려 있다
    fn fit(&self, obs: &[[f32; 3]], zb: f32, h: f32, op: &Opts) -> Fit {
        // 윗면: 벽 점이 이어지는 데까지. 가장자리에서 번진 점은 그 위에 성기게 흩어진다
        let mut z: Vec<f32> = obs.iter().filter(|p| (self.inn - 0.002..self.out + 0.002).contains(&self.off(p, zb))).map(|p| p[2]).collect();
        z.sort_by(f32::total_cmp);
        let zt = z[((z.len() - 1) as f32 * op.ztop).round() as usize];
        let thick = |a: f32, b: f32| z.iter().filter(|&&x| x > a && x <= b).count() as f32 / (b - a);
        let zt = (0..).map(|i| zt - i as f32 * 0.001).take_while(|&t| t > zb + 0.5 * (zt - zb)).find(|&t| thick(t - 0.004, t) >= 0.4 * thick(zb + RING_FOOT, t)).unwrap_or(zt);
        let n = (((zt - zb) / h).ceil() as usize + 1).max(2);
        let r = (0..n).map(|i| self.a + self.out + self.b * i as f32 * h).collect();
        let (dmin, inner) = (op.cav_d.max(0.2 * (zt - zb)), self.inn - op.cav_m);
        let (mut lid, mut cols, mut low) = (HashSet::new(), HashSet::new(), vec![]);
        for p in obs.iter().filter(|p| self.off(p, zb) < inner) {
            let k = ((p[0] / LID_CELL).floor() as i32, (p[1] / LID_CELL).floor() as i32);
            if p[2] > zt - dmin {
                lid.insert(k);
            } else {
                cols.insert(k);
                low.push(p[2]);
            }
        }
        let cells = std::f32::consts::PI * ((self.a + inner).max(0.0) / LID_CELL).powi(2);
        let cav = ((lid.len() as f32) < LID_MAX * cells).then(|| {
            // 바닥 아래는 보일 수 없다: 낮은 점들의 아래쪽 5분의 1. 번진 점이 높이마다 차 있으면 거의 밑까지 뚫린 것
            low.sort_by(f32::total_cmp);
            let zf = if cols.len() as f32 >= FLOOR_MIN * cells { low[low.len() / 5] } else { zb };
            ((self.out - self.inn).clamp(RING_WALL.0, RING_WALL.1), if zf < zb + 1.5 * h { zb - 2.0 * h } else { zf })
        });
        Fit { c: self.c, r, zb, zt, h, cav }
    }
}

/// 4×4 연립(가우스 소거, 부분 피벗)
fn solve4(mut a: [[f64; 4]; 4], mut b: [f64; 4]) -> Option<[f64; 4]> {
    for c in 0..4 {
        let p = (c..4).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
        if a[p][c].abs() < 1e-12 {
            return None;
        }
        a.swap(c, p);
        b.swap(c, p);
        for r in (0..4).filter(|&r| r != c) {
            let f = a[r][c] / a[c][c];
            for k in c..4 {
                a[r][k] -= f * a[c][k];
            }
            b[r] -= f * b[c];
        }
    }
    Some([0, 1, 2, 3].map(|i| b[i] / a[i][i]))
}

/// 회전체인가(점 몫 sr · 열린 속 · 둥근 정도 circ). 닫힌 둥근 물체와 네모난 그릇은 칸 채움 면이 더 닮음
fn choose(sr: f32, cav: bool, circ: f32, op: &Opts) -> bool {
    cav && sr >= op.rev_s && circ <= ROUND_DEV
}

/// 칸마다 꼭대기 높이: 관측 점이 있는 칸은 관측 점만(완성 점이 입구를 덮어도 본 속 바닥을 믿음). 키 = 칸 (x, y)
fn col_tops(hp: &[([f32; 3], bool)], o: [f32; 2], h: f32) -> HashMap<(i32, i32), f32> {
    let mut tops: HashMap<(i32, i32), (f32, bool)> = HashMap::new();
    for (p, ob) in hp {
        let k = (((p[0] - o[0]) / h).round() as i32, ((p[1] - o[1]) / h).round() as i32);
        let e = tops.entry(k).or_insert((f32::MIN, false));
        if *ob && !e.1 {
            *e = (p[2], true);
        } else if *ob == e.1 {
            e.0 = e.0.max(p[2]);
        }
    }
    tops.into_iter().map(|(k, v)| (k, v.0)).collect()
}

/// 둘러싼 테두리: 가운데 c 둘레 여덟 방향 가운데 꼭대기가 zr 이상인 칸이 있는 방향 수(앞면만 높은 상자는 서넛,
/// 잡음 · 손잡이로 테두리 한두 방향이 빠진 그릇은 예닐곱 이상)
fn rim_round(cells: impl Iterator<Item = ([f32; 2], f32)>, c: [f32; 2], zr: f32) -> usize {
    let mut sec = [false; 8];
    for (p, _) in cells.filter(|x| x.1 >= zr) {
        let a = (p[1] - c[1]).atan2(p[0] - c[0]) + std::f32::consts::PI;
        sec[((a / std::f32::consts::TAU * 8.0) as usize).min(7)] = true;
    }
    sec.iter().filter(|&&s| s).count()
}

/// 위가 열린 속 파내기(맞춘 모양이 없을 때): 발자국에서 cav_m 안쪽 칸 가운데 꼭대기가 둘레 윗면(꼭대기 90 %)보다
/// 충분히 낮은 칸을 고르고(닫기 · 열기로 잡음 칸을 정리, 가장 큰 덩어리 하나), 그 덩어리가 안쪽의 cav_frac 넘으면
/// 덩어리 칸들을 꼭대기 가운데 값 위로 비운다(점 없는 칸이 많으면 끝까지 = 뚫린 구멍)
fn carve(g: &Grid, o: [f32; 3], h: f32, solid: &mut [bool], hp: &[([f32; 3], bool)], zb: f32, op: &Opts) {
    let (nx, ny) = (g.n[0], g.n[1]);
    let at2 = |x: i32, y: i32| (x * ny + y) as usize;
    let inb = |x: i32, y: i32| x >= 0 && y >= 0 && x < nx && y < ny;
    let mut foot = vec![false; (nx * ny) as usize];
    for x in 0..nx {
        for y in 0..ny {
            foot[at2(x, y)] = (0..g.n[2]).any(|z| solid[g.at([x, y, z])]);
        }
    }
    let full = fill_holes_2d(&foot, nx, ny);
    // 원판 r 칸 키우기(true 쪽)
    let grow = |m: &[bool], r: i32| -> Vec<bool> {
        (0..nx * ny)
            .map(|i| {
                let (x, y) = (i / ny, i % ny);
                (-r..=r).any(|dx| (-r..=r).any(|dy| dx * dx + dy * dy <= r * r && inb(x + dx, y + dy) && m[at2(x + dx, y + dy)]))
            })
            .collect()
    };
    let not = |m: &[bool]| m.iter().map(|&a| !a).collect::<Vec<bool>>();
    let r = (op.cav_m.max(2.0 * h) / h).ceil() as i32;
    let inner = not(&grow(&not(&full), r));
    let tops = col_tops(hp, [o[0], o[1]], h);
    let mut zs: Vec<f32> = (0..nx).flat_map(|x| (0..ny).map(move |y| (x, y))).filter(|&(x, y)| full[at2(x, y)]).filter_map(|k| tops.get(&k).copied()).collect();
    if zs.len() < 8 {
        return;
    }
    zs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let zr = zs[(zs.len() as f32 * 0.9) as usize];
    let dmin = op.cav_d.max(0.2 * (zr - zb));
    let n_in = inner.iter().filter(|&&a| a).count();
    let low: Vec<bool> = (0..nx * ny).map(|i| inner[i as usize] && tops.get(&(i / ny, i % ny)).is_none_or(|&t| t < zr - dmin)).collect();
    // 닫기 · 열기(한 칸) → 가장 큰 4 이웃 덩어리
    let low = not(&grow(&not(&grow(&low, 1)), 1));
    let low: Vec<bool> = grow(&not(&grow(&not(&low), 1)), 1).iter().zip(&inner).map(|(&a, &b)| a && b).collect();
    let mut lab = vec![usize::MAX; low.len()];
    let mut best: Vec<usize> = vec![];
    for s in 0..low.len() {
        if !low[s] || lab[s] != usize::MAX {
            continue;
        }
        let mut st = vec![s];
        let mut comp = vec![];
        lab[s] = s;
        while let Some(i) = st.pop() {
            comp.push(i);
            let (x, y) = (i as i32 / ny, i as i32 % ny);
            for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                if inb(x + dx, y + dy) {
                    let j = at2(x + dx, y + dy);
                    if low[j] && lab[j] == usize::MAX {
                        lab[j] = s;
                        st.push(j);
                    }
                }
            }
        }
        if comp.len() > best.len() {
            best = comp;
        }
    }
    if n_in < 6 || (best.len() as f32) < op.cav_frac * n_in as f32 {
        return;
    }
    let c = best.iter().fold([0f32; 2], |a, &i| [a[0] + (i as i32 / ny) as f32, a[1] + (i as i32 % ny) as f32]).map(|x| x / best.len() as f32);
    let rim = (0..nx * ny).filter(|&i| full[i as usize] && !inner[i as usize]).filter_map(|i| tops.get(&(i / ny, i % ny)).map(|&t| ([(i / ny) as f32, (i % ny) as f32], t)));
    if rim_round(rim, c, zr - 0.5 * dmin) < op.rim_carve {
        return;
    }
    let mut ts: Vec<f32> = best.iter().filter_map(|&i| tops.get(&(i as i32 / ny, i as i32 % ny)).copied()).collect();
    let zf = if ts.len() * 2 < best.len() {
        zb - h
    } else {
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        ts[ts.len() / 2]
    };
    let z0 = (((zf.max(zb) + h) - o[2]) / h).ceil() as i32;
    let z0 = if zf < zb { 0 } else { z0 };
    // 덩어리 속 섬(잡음 기둥)도 함께
    let mut m = vec![false; low.len()];
    for &i in &best {
        m[i] = true;
    }
    let m = fill_holes_2d(&m, nx, ny);
    let best: Vec<usize> = (0..m.len()).filter(|&i| m[i] && inner[i]).collect();
    // 벽 띠(발자국에서 안쪽을 뺀 둘레)는 바닥부터 테두리 높이 zr 까지 채우고, zr 한 칸 위로는 비운다: 그릇 벽은 이어져 있다
    // (C270 사진의 모델 깊이는 벽 점이 성겨 칸 채움 벽에 구멍이 나고 테두리가 들쭉날쭉해, 팔이 열린 그릇 · 테두리 쥐기를 못 찾던 것)
    let (zlo, zhi) = ((((zb - o[2]) / h).floor() as i32).max(0), (((zr - o[2]) / h).round() as i32).min(g.n[2] - 1));
    for i in 0..(nx * ny) as usize {
        let (x, y) = (i as i32 / ny, i as i32 % ny);
        if full[i] && !inner[i] {
            for z in zlo..=zhi {
                solid[g.at([x, y, z])] = true;
            }
        }
        for z in (zhi + 2).max(0)..g.n[2] {
            solid[g.at([x, y, z])] = false;
        }
    }
    for i in best {
        let (x, y) = (i as i32 / ny, i as i32 % ny);
        for z in z0.max(0)..g.n[2] {
            solid[g.at([x, y, z])] = false;
        }
    }
}

/// 회전체 밖 덩어리(손잡이 · 주둥이): 관측 점만으로 칸(크기 h)을 찍어 부풀려 채우고 깎은 속에서, 맞춘 모양보다 두 칸 넘게 밖인(zmin 위) 칸의
/// 6 이웃 덩어리 가운데 손잡이 꼴(좁은 둘레 각, 반지름의 절반 넘게 뻗음)을 속 안으로 세 칸 키우고 그 칸들만 흐린 속 값 − iso(나머지 −1)로. 돌려줌: (칸 장, 칸 원점, 칸 수, 범위 lo, hi).
/// 손잡이는 관측 점에 있고, AdaPoinTr 가 컵을 잘못 채운 혹은 관측에 없다: 관측 점만 보면 혹이 회전체에 붙지 않는다
fn outgrowth(obs: &[([f32; 3], [u8; 3])], h: f32, fit: &Fit, zmin: f32, op: &Opts) -> Option<(Vec<f32>, [f32; 3], [i32; 3], [f32; 3], [f32; 3])> {
    if obs.len() < 32 {
        return None;
    }
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for (p, _) in obs {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let pad = op.dilate + 3;
    let o = [0, 1, 2].map(|k| lo[k] - pad as f32 * h);
    let n = [0, 1, 2].map(|k| ((hi[k] - lo[k]) / h).ceil() as i32 + 1 + 2 * pad);
    if n.iter().any(|&x| x > 400) {
        return None;
    }
    let g = &Grid { n };
    let mut occ = vec![false; g.len()];
    for (p, _) in obs {
        occ[g.at([0, 1, 2].map(|k| ((p[k] - o[k]) / h).round() as i32))] = true;
    }
    let mut solid = inside(g, &dilate(g, &occ, op.dilate));
    for _ in 0..op.dilate {
        solid = erode(g, &solid);
    }
    let solid = &solid[..];
    let pos = |c: [i32; 3]| [o[0] + c[0] as f32 * h, o[1] + c[1] as f32 * h, o[2] + c[2] as f32 * h];
    // 밑 발자국 판(맨 아래 점 아래)은 빼고
    let out: Vec<bool> = (0..g.len()).map(|i| solid[i] && pos(g.coord(i))[2] > zmin && fit.field(pos(g.coord(i))) < -2.0 * h).collect();
    let (c0, r0) = (fit.c, fit.wide());
    let mut lab = vec![false; g.len()];
    let mut keep = vec![false; g.len()];
    let nb = [(0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1)];
    for s in 0..g.len() {
        if !out[s] || lab[s] {
            continue;
        }
        let mut st = vec![s];
        let mut comp = vec![];
        lab[s] = true;
        while let Some(i) = st.pop() {
            comp.push(i);
            let c = g.coord(i);
            for (ax, d) in nb {
                let mut q = c;
                q[ax] += d;
                if g.inb(q) && out[g.at(q)] && !lab[g.at(q)] {
                    lab[g.at(q)] = true;
                    st.push(g.at(q));
                }
            }
        }
        // 손잡이 · 주둥이: 둘레 좁은 각(OG_ARC 안)에서 벽 밖으로 회전체 반지름의 OG_REACH 배만큼 뻗은 덩어리. 벽을 넓게 감싼 얕은 덩어리는
        // 모델 깊이 번짐 · 붙은 이웃 조각(혹), 반지름보다 멀리 떨어진 것은 이웃 물체
        if comp.len() >= 20 {
            let mut ang: Vec<f32> = comp.iter().map(|&i| { let p = pos(g.coord(i)); (p[1] - c0[1]).atan2(p[0] - c0[0]) }).collect();
            ang.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let gap = ang.windows(2).map(|w| w[1] - w[0]).fold(ang[0] + std::f32::consts::TAU - ang[ang.len() - 1], f32::max);
            let reach = comp.iter().map(|&i| { let p = pos(g.coord(i)); -fit.dxy(p[0], p[1], p[2]) }).fold(0f32, f32::max);
            if std::f32::consts::TAU - gap <= OG_ARC.to_radians() && reach >= OG_REACH.0 * r0 && reach <= OG_REACH.1 * r0 {
                for i in comp {
                    keep[i] = true;
                }
            }
        }
    }
    if !keep.iter().any(|&a| a) {
        return None;
    }
    for _ in 0..3 {
        let prev = keep.clone();
        for i in 0..g.len() {
            if prev[i] || !solid[i] {
                continue;
            }
            let c = g.coord(i);
            keep[i] = nb.iter().any(|&(ax, d)| {
                let mut q = c;
                q[ax] += d;
                g.inb(q) && prev[g.at(q)]
            });
        }
    }
    let grown = dilate(g, &keep, 1);
    let mut f: Vec<f32> = solid.iter().map(|&b| b as u8 as f32).collect();
    for _ in 0..op.blur {
        for ax in 0..3 {
            f = blur(g, &f, ax);
        }
    }
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for i in 0..g.len() {
        if grown[i] {
            let p = pos(g.coord(i));
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
            f[i] -= op.iso;
        } else {
            f[i] = -1.0;
        }
    }
    Some((f, o, n, lo, hi))
}

/// 회전체 밖 덩어리로 붙일 둘레 각 상한(도) · 벽 밖으로 뻗은 길이의 범위(회전체 반지름 배)
const OG_ARC: f32 = 60.0;
const OG_REACH: (f32, f32) = (0.5, 1.2);

/// 칸 값 세 방향 선형(칸 밖 = −1)
fn trilinear(g: &Grid, o: [f32; 3], h: f32, f: &[f32], p: [f32; 3]) -> f32 {
    let q = [0, 1, 2].map(|k| (p[k] - o[k]) / h);
    let c = q.map(|x| x.floor() as i32);
    let t = [0, 1, 2].map(|k| q[k] - c[k] as f32);
    let mut s = 0.0;
    for i in 0..8 {
        let d = [i & 1, (i >> 1) & 1, (i >> 2) & 1];
        let cc = [c[0] + d[0] as i32, c[1] + d[1] as i32, c[2] + d[2] as i32];
        let w = (0..3).map(|k| if d[k] == 1 { t[k] } else { 1.0 - t[k] }).product::<f32>();
        s += w * if g.inb(cc) { f[g.at(cc)] } else { -1.0 };
    }
    s
}

/// 3×3 연립(가우스 소거, 부분 피벗)
fn solve3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for c in 0..3 {
        let p = (c..3).max_by(|&i, &j| a[i][c].abs().partial_cmp(&a[j][c].abs()).unwrap())?;
        if a[p][c].abs() < 1e-12 {
            return None;
        }
        a.swap(c, p);
        b.swap(c, p);
        for r in 0..3 {
            if r != c {
                let k = a[r][c] / a[c][c];
                for j in 0..3 {
                    a[r][j] -= k * a[c][j];
                }
                b[r] -= k * b[c];
            }
        }
    }
    Some([b[0] / a[0][0], b[1] / a[1][1], b[2] / a[2][2]])
}

/// 쌍대 등고(dual contouring): 칸마다 모서리 교차점 · 법선의 QEF 최소점 하나, 사각형 짜기는 surface nets 와 같다
fn dual_contour(g: &Grid, f: &[f32], pos: impl Fn([i32; 3]) -> [f32; 3] + Sync, field: impl Fn([f32; 3]) -> f32 + Sync, h: f32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    // 기울기: 가운데 차분(꺾인 곳에서 한쪽 면만 보도록 작은 걸음)
    let e = 0.02 * h;
    let grad = |p: [f32; 3]| [0, 1, 2].map(|k| {
        let (mut a, mut b) = (p, p);
        a[k] += e;
        b[k] -= e;
        (field(a) - field(b)) / (2.0 * e)
    });
    let cn = [g.n[0] - 1, g.n[1] - 1, g.n[2] - 1];
    let cid = |c: [i32; 3]| ((c[0] * cn[1] + c[1]) * cn[2] + c[2]) as usize;
    let mut vid = vec![u32::MAX; (cn[0] * cn[1] * cn[2]).max(0) as usize];
    let mut v = vec![];
    const E: [[usize; 2]; 12] = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
    // 칸마다 꼭짓점(x 판을 스레드에 나눠 구하고 x 차례로 이어 붙임: 결과가 늘 같다)
    let vert = |x: i32, y: i32, z: i32| -> Option<[f32; 3]> {
        let corner = |i: usize| [x + (i & 1) as i32, y + ((i >> 1) & 1) as i32, z + ((i >> 2) & 1) as i32];
        let val: [f32; 8] = std::array::from_fn(|i| f[g.at(corner(i))]);
        let np = val.iter().filter(|&&a| a > 0.0).count();
        if np == 0 || np == 8 {
            return None;
        }
        let (mut a, mut b, mut ms, mut m) = ([[0f64; 3]; 3], [0f64; 3], [0f64; 3], 0f64);
        for [ia, ib] in E {
            if (val[ia] > 0.0) == (val[ib] > 0.0) {
                continue;
            }
            // 교차점: 장을 이분법으로
            let (pa, pb) = (pos(corner(ia)), pos(corner(ib)));
            let (mut t0, mut t1) = (0f32, 1f32);
            let ina = val[ia] > 0.0;
            for _ in 0..8 {
                let tm = 0.5 * (t0 + t1);
                let q = [0, 1, 2].map(|k| pa[k] + tm * (pb[k] - pa[k]));
                if (field(q) > 0.0) == ina {
                    t0 = tm;
                } else {
                    t1 = tm;
                }
            }
            let tm = 0.5 * (t0 + t1);
            let q = [0, 1, 2].map(|k| pa[k] + tm * (pb[k] - pa[k]));
            let gr = grad(q).map(|c| -c);
            let l = (gr[0] * gr[0] + gr[1] * gr[1] + gr[2] * gr[2]).sqrt().max(1e-9);
            let nv = gr.map(|c| (c / l) as f64);
            let qd = q.map(|c| c as f64);
            let d = nv[0] * qd[0] + nv[1] * qd[1] + nv[2] * qd[2];
            for i in 0..3 {
                for j in 0..3 {
                    a[i][j] += nv[i] * nv[j];
                }
                b[i] += nv[i] * d;
                ms[i] += qd[i];
            }
            m += 1.0;
        }
        let c = ms.map(|s| s / m);
        // x = c + A⁺ (b − A c), 작은 고유값(평면 방향)은 버림
        let r = [0, 1, 2].map(|i| b[i] - (a[i][0] * c[0] + a[i][1] * c[1] + a[i][2] * c[2]));
        let (lam, ev) = eig3(a);
        let lmax = lam.iter().fold(0f64, |x, &y| x.max(y.abs()));
        let mut xq = c;
        for k in 0..3 {
            if lam[k].abs() > 0.1 * lmax.max(1e-12) {
                let e = [ev[0][k], ev[1][k], ev[2][k]];
                let s = (e[0] * r[0] + e[1] * r[1] + e[2] * r[2]) / lam[k];
                for i in 0..3 {
                    xq[i] += s * e[i];
                }
            }
        }
        let (lo, hi) = (pos([x, y, z]), pos([x + 1, y + 1, z + 1]));
        Some([0, 1, 2].map(|k| (xq[k] as f32).clamp(lo[k], hi[k])))
    };
    let nt = std::thread::available_parallelism().map_or(1, |x| x.get()).min(8) as i32;
    let per = (cn[0] + nt - 1) / nt.max(1);
    let parts: Vec<Vec<(usize, [f32; 3])>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..nt)
            .map(|ti| {
                let vert = &vert;
                sc.spawn(move || {
                    let mut out = vec![];
                    for x in ti * per..((ti + 1) * per).min(cn[0]) {
                        for y in 0..cn[1] {
                            for z in 0..cn[2] {
                                if let Some(p) = vert(x, y, z) {
                                    out.push((cid([x, y, z]), p));
                                }
                            }
                        }
                    }
                    out
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (c, p) in parts.into_iter().flatten() {
        vid[c] = v.len() as u32;
        v.push(p);
    }
    let mut t = vec![];
    for ax in 0..3 {
        let (u, w) = ((ax + 1) % 3, (ax + 2) % 3);
        for x in 0..g.n[0] {
            for y in 0..g.n[1] {
                for z in 0..g.n[2] {
                    let p = [x, y, z];
                    let mut q = p;
                    q[ax] += 1;
                    if q[ax] >= g.n[ax] || p[u] < 1 || p[w] < 1 || p[u] >= cn[u] || p[w] >= cn[w] {
                        continue;
                    }
                    let (a, b) = (f[g.at(p)] > 0.0, f[g.at(q)] > 0.0);
                    if a == b {
                        continue;
                    }
                    let cell = |du: i32, dw: i32| {
                        let mut c = p;
                        c[u] += du;
                        c[w] += dw;
                        vid[cid(c)]
                    };
                    let (c00, c10, c11, c01) = (cell(-1, -1), cell(0, -1), cell(0, 0), cell(-1, 0));
                    if [c00, c10, c11, c01].contains(&u32::MAX) {
                        continue;
                    }
                    if a {
                        t.push([c00, c10, c11]);
                        t.push([c00, c11, c01]);
                    } else {
                        t.push([c00, c11, c10]);
                        t.push([c00, c01, c11]);
                    }
                }
            }
        }
    }
    (v, t)
}

/// 꺾인 모서리에서 꼭짓점을 면 무리마다 따로(뷰어의 꼭짓점 법선 평균이 모서리를 뭉개지 않게)
fn split_creases(v: &mut Vec<[f32; 3]>, t: &mut [[u32; 3]], deg: f32) {
    let nrm: Vec<[f32; 3]> = t
        .iter()
        .map(|f| {
            let (a, b, c) = (v[f[0] as usize], v[f[1] as usize], v[f[2] as usize]);
            let (u, w) = ([0, 1, 2].map(|k| b[k] - a[k]), [0, 1, 2].map(|k| c[k] - a[k]));
            let x = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
            let l = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt().max(1e-12);
            x.map(|q| q / l)
        })
        .collect();
    let mut inc: Vec<Vec<(u32, u8)>> = vec![vec![]; v.len()];
    for (i, f) in t.iter().enumerate() {
        for k in 0..3 {
            inc[f[k] as usize].push((i as u32, k as u8));
        }
    }
    let cmax = deg.to_radians().cos();
    for vi in 0..inc.len() {
        let fs = &inc[vi];
        if fs.len() < 2 {
            continue;
        }
        // 무리: 첫 면 법선 평균에서 각 안
        let mut groups: Vec<([f32; 3], u32)> = vec![];
        for &(fi, k) in fs {
            let n = nrm[fi as usize];
            let gi = groups.iter().position(|(m, _)| {
                let l = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt().max(1e-12);
                (m[0] * n[0] + m[1] * n[1] + m[2] * n[2]) / l >= cmax
            });
            let id = match gi {
                Some(g) => {
                    let m = &mut groups[g].0;
                    for q in 0..3 {
                        m[q] += n[q];
                    }
                    groups[g].1
                }
                None => {
                    let id = if groups.is_empty() { vi as u32 } else {
                        v.push(v[vi]);
                        (v.len() - 1) as u32
                    };
                    groups.push((n, id));
                    id
                }
            };
            t[fi as usize][k as usize] = id;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 면 위 점은 넓이에 고르다: 200 × 100 mm 판의 네 쪽에 넷씩, 가로 1–99 % 폭은 판의 98 %
    #[test]
    fn samples_are_even_over_the_area() {
        let (nx, ny) = (40u32, 20u32);
        let v: Vec<[f32; 3]> = (0..=nx).flat_map(|x| (0..=ny).map(move |y| [x as f32 * 0.005, y as f32 * 0.005, 0.0])).collect();
        let at = |x: u32, y: u32| x * (ny + 1) + y;
        let t = (0..nx).flat_map(|x| (0..ny).flat_map(move |y| [[at(x, y), at(x + 1, y), at(x, y + 1)], [at(x + 1, y), at(x + 1, y + 1), at(x, y + 1)]])).collect();
        let p = sample(&Mesh { c: vec![], v, t }, 20_000);
        for q in 0..4 {
            let n = p.iter().filter(|p| (p[0] / 0.05) as usize == q).count();
            assert!((4700..5300).contains(&n), "{q} 번째 쪽에 {n} 점");
        }
        let mut x: Vec<f32> = p.iter().map(|p| p[0]).collect();
        x.sort_by(f32::total_cmp);
        assert!((x[19_800] - x[200] - 0.196).abs() < 0.002, "{}", x[19_800] - x[200]);
    }

    /// 지도의 테이프처럼 성긴 점(6 mm 간격, 몸통에서 멀리 번진 점 20 %): 벽 두께 · 속 · 바깥 지름이 그대로
    #[test]
    fn a_sparse_thin_ring_keeps_its_wall_and_hole() {
        let (r, w, hgt) = (0.042f32, 0.003f32, 0.048f32);
        let mut obs = vec![];
        for i in 0..44 {
            for j in 1..8 {
                let (a, z) = (i as f32 / 44.0 * std::f32::consts::TAU, 0.003 + 0.006 * j as f32);
                let q = r + w * (((i * 7 + j * 3) % 11) as f32 / 10.0 - 0.5);
                obs.push(([q * a.cos(), q * a.sin(), z], [200; 3]));
                if (i + 2 * j) % 5 == 0 {
                    let q = r + 0.018 * ((i * 5 + j) % 7) as f32 / 6.0;
                    obs.push(([q * a.cos(), q * a.sin(), hgt], [200; 3]));
                }
            }
        }
        // 완성 점은 속을 메운다
        let fill: Vec<[f32; 3]> = (0..3000).map(|i| { let (a, q) = (i as f32 * 2.4, r * (i as f32 / 3000.0).sqrt()); [q * a.cos(), q * a.sin(), hgt * ((i * 37) % 100) as f32 / 100.0] }).collect();
        let g = crate::gauge::gauge(&build_with(Some(&fill), &obs, Some(0.0), &Opts::default()).expect("면"));
        assert!((0.002..0.0045).contains(&(g.wall * 1e-3)), "{g:?}");
        assert!((g.hole - 2e3 * (r - 0.5 * w)).abs() < 3.0, "{g:?}");
    }

    /// 네모난 것은 둥근 벽이 아니다
    #[test]
    fn a_box_is_not_a_ring() {
        for (a, b) in [(0.025f32, 0.025f32), (0.04, 0.03), (0.09, 0.03)] {
            let mut p = vec![];
            for i in 0..=20 {
                let t = i as f32 / 10.0 - 1.0;
                for j in 1..10 {
                    let z = j as f32 * 0.006;
                    p.extend([[t * a, b, z], [t * a, -b, z], [a, t * b, z], [-a, t * b, z]]);
                }
            }
            assert!(ring(&p, 0.0).is_none_or(|r| r.circ > ROUND_DEV), "{a} × {b}");
        }
    }

    #[test]
    fn only_round_open_vessels_are_revolved() {
        let op = Opts::default();
        assert!(choose(0.55, true, 0.03, &op));
        // 네모난 것 · 속이 막힌 것 · 점이 면에 덜 붙는 것
        assert!(!choose(0.55, true, 0.10, &op) && !choose(0.55, false, 0.03, &op) && !choose(0.38, true, 0.03, &op));
    }

    #[test]
    fn revolve_profile_is_smooth() {
        // 높이 칸마다 ±3 mm 로 흔들린 반지름(모델 깊이 잡음) → 골 없는 매끈한 곡선(이웃 칸 차이 1 mm 아래)
        let bins: Vec<(f32, f32)> = (0..30).map(|i| (0.04 + 0.0005 * i as f32 + if i % 2 == 0 { 0.003 } else { -0.003 }, 50.0)).collect();
        let r = crate::complete::smooth_profile(&bins).unwrap();
        assert!(r.windows(2).all(|w| (w[1] - w[0]).abs() < 0.001), "{r:?}");
        assert!((r[15] - (0.04 + 0.0005 * 15.0)).abs() < 0.002, "{}", r[15]);
    }

    #[test]
    fn hist_counts_churn_and_flips() {
        // 같은 점으로 두 번 짜면 두 번째 판의 바뀜은 0, 종류도 그대로
        let obs: Vec<([f32; 3], [u8; 3])> = (0..4000)
            .map(|i| {
                let (a, z) = ((i % 80) as f32 / 80.0 * std::f32::consts::TAU, (i / 80) as f32 * 0.002);
                ([0.3 + 0.04 * a.cos(), 0.1 + 0.04 * a.sin(), z], [200, 200, 200])
            })
            .collect();
        let mut h = Hist::default();
        let a = build_next(None, &obs, Some(0.0), false, &mut h).expect("면");
        assert!(a.churn_mm.is_none());
        let b = build_next(None, &obs, Some(0.0), false, &mut h).expect("면");
        assert_eq!((b.kind, h.flips, h.n), (a.kind, 0, 2));
        assert!(b.churn_mm.unwrap() < 0.5, "{:?}", b.churn_mm);
        // 쥔 동안(물체 틀로 짬)은 바뀜 0
        let c = build_next(None, &obs, Some(0.0), true, &mut h).expect("면");
        assert!(c.churn_mm.unwrap() < 0.5, "{:?}", c.churn_mm);
    }

    /// 상자 겉면 점(한쪽 면만 본 관측 + 완성 점) → 닫힌 메시, 상자 크기 그대로
    #[test]
    fn box_surface_makes_closed_mesh() {
        let (a, b, c) = (0.06f32, 0.10f32, 0.12f32);
        let mut s = vec![];
        let st = 0.004;
        let mut i = 0.0;
        while i <= 1.0 {
            let mut j = 0.0;
            while j <= 1.0 {
                s.push([i * a, j * b, 0.0]);
                s.push([i * a, j * b, c]);
                s.push([i * a, 0.0, j * c]);
                s.push([i * a, b, j * c]);
                s.push([0.0, i * b, j * c]);
                s.push([a, i * b, j * c]);
                j += st / c;
            }
            i += st / b;
        }
        let obs: Vec<([f32; 3], [u8; 3])> = s.iter().filter(|p| p[0] == 0.0).map(|p| (*p, [200, 30, 30])).collect();
        let t0 = std::time::Instant::now();
        let m = build_with(Some(&s), &obs, None, &Opts::default()).expect("메시");
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        // 닫힘: 모든 모서리를 삼각형 둘이 나눔(꺾인 모서리에서 나눈 꼭짓점은 자리로 묶음)
        let key = |i: u32| m.v[i as usize].map(|x| (x * 1e5).round() as i64);
        let mut e: HashMap<([i64; 3], [i64; 3]), u32> = HashMap::new();
        for t in &m.t {
            for k in 0..3 {
                let (x, y) = (key(t[k]), key(t[(k + 1) % 3]));
                *e.entry((x.min(y), x.max(y))).or_default() += 1;
            }
        }
        assert!(e.values().all(|&n| n == 2), "열린 모서리");
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for p in &m.v {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        for (k, want) in [a, b, c].iter().enumerate() {
            assert!(((hi[k] - lo[k]) - want).abs() < 0.008, "축 {k}: {} vs {want}", hi[k] - lo[k]);
        }
        // 본 면(x = 0)은 빨강, 못 본 면은 옅은 색
        let red = m.v.iter().zip(&m.c).filter(|(p, _)| p[0] < 0.005).all(|(_, c)| c[0] > c[1]);
        assert!(red);
        // 면 점 → 상자 겉면 거리
        let d = |p: &[f32; 3]| {
            let q = [p[0].clamp(0.0, a), p[1].clamp(0.0, b), p[2].clamp(0.0, c)];
            let inside = q == *p;
            if inside { [p[0], a - p[0], p[1], b - p[1], p[2], c - p[2]].into_iter().fold(f32::MAX, f32::min) } else { ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt() }
        };
        let smp = sample(&m, 5000);
        let md = smp.iter().map(d).sum::<f32>() / smp.len() as f32;
        eprintln!("꼭짓점 {} · 삼각형 {} · {ms:.1} ms · 겉면 거리 평균 {:.2} mm", m.v.len(), m.t.len(), md * 1e3);
        assert!(md < 0.002, "겉면 거리 {md}");
    }

    /// 위가 열린 컵(관측 점만: 바깥 벽 · 안쪽 벽 · 안 바닥 · 테두리) → 입구가 뚫린 회전체, 크기 그대로
    #[test]
    fn open_cup_keeps_its_mouth() {
        let (r, w, hgt, fl) = (0.04f32, 0.005f32, 0.09f32, 0.008f32);
        let mut obs = vec![];
        let n = 120;
        for i in 0..n {
            let a = i as f32 / n as f32 * std::f32::consts::TAU;
            let (s, c) = a.sin_cos();
            let mut z = 0.01;
            while z <= hgt {
                obs.push(([r * c, r * s, z], [40, 90, 200]));
                if z > fl {
                    obs.push(([(r - w) * c, (r - w) * s, z], [40, 90, 200]));
                }
                z += 0.004;
            }
            let mut q = 0.0;
            while q < r - w {
                obs.push(([q * c, q * s, fl], [40, 90, 200]));
                q += 0.004;
            }
            obs.push(([(r - 0.5 * w) * c, (r - 0.5 * w) * s, hgt], [40, 90, 200]));
        }
        let m = build_with(None, &obs, Some(0.0), &Opts::default()).expect("메시");
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for p in &m.v {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        for (k, want) in [2.0 * r, 2.0 * r, hgt].iter().enumerate() {
            assert!(((hi[k] - lo[k]) - want).abs() < 0.008, "축 {k}: {} vs {want}", hi[k] - lo[k]);
        }
        // 입구: 가운데 2 cm 안, 바닥 위 1.5 cm 넘는 높이에 면이 없다
        let cap = m.v.iter().filter(|p| p[0].hypot(p[1]) < 0.02 && p[2] > fl + 0.015).count();
        assert_eq!(cap, 0, "입구를 덮은 꼭짓점 {cap}");
        assert!(lo[2].abs() < 0.003, "밑이 책상에: {}", lo[2]);
    }
}
