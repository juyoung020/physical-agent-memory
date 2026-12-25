//! 누적 지도들. 키프레임마다 새로 들어온 점만 해시 칸에 더하고(같은 키프레임은 칸당 한 번),
//! 파일로 쓸 때는 칸을 한 번 훑기만 한다 — 지금까지 쌓인 점을 다시 정렬하지 않는다.
use crate::geom::V3;
use crate::geom::{FastMap, FastSet};

/// 칸 좌표 → 키(축마다 21 비트, ±1 백만 칸)
#[inline]
pub fn key(p: &V3, vox: f64) -> u64 {
    let f = |v: f64| (((v / vox).floor() as i64 + (1 << 20)) as u64) & 0x1F_FFFF;
    (f(p[0]) << 42) | (f(p[1]) << 21) | f(p[2])
}

// ------------------------------------------------------------------ 2D 점유 격자

/// 격자 조각 한 변(칸): 칸 값을 조각마다 한 덩어리로(칸마다 해시를 찾지 않음)
const GT: i32 = 64;
/// 칸 값: (막힘으로 본 키프레임 수, 빔으로 본 키프레임 수, 그중 가구보다 높은 막힘을 본 수). 셋 다 0 = 아직 안 본 칸
type GCell = (u32, u32, u32);

#[derive(Clone)]
pub struct Grid {
    pub res: f64,
    tiles: FastMap<(i32, i32), Box<[GCell]>>, // 조각 (x>>6, y>>6) → 64×64 칸(줄 = y)
}

pub struct GridImg {
    pub w: usize,
    pub h: usize,
    pub x0: i32,
    pub y0: i32,
    /// PGM 파일 바이트 그대로(머리 + 화소): 기록할 때 복사 없이 넘김. 화소는 [`GridImg::px`]
    pub pgm: Vec<u8>,
    hdr: usize,
    pub wall: Vec<bool>, // 막힌 칸 중 가구보다 높은 것(벽·문틀·키 큰 장) — 방은 이것으로만 나뉜다
}

impl GridImg {
    /// 화소(254 빔, 0 막힘, 205 모름; 위가 +y)
    pub fn px(&self) -> &[u8] {
        &self.pgm[self.hdr..]
    }
}

impl Grid {
    pub fn new(res: f64) -> Grid {
        Grid { res, tiles: FastMap::default() }
    }
    #[inline]
    fn cell_mut(&mut self, x: i32, y: i32) -> &mut GCell {
        let t = self.tiles.entry((x >> 6, y >> 6)).or_insert_with(|| vec![(0, 0, 0); (GT * GT) as usize].into_boxed_slice());
        &mut t[((y & (GT - 1)) * GT + (x & (GT - 1))) as usize]
    }
    /// occ: (x, y, 가구보다 높은 점인지). 이 장면이 닿는 칸을 작은 판(장면 범위)에 표시한 뒤 표시한 칸만 더한다 —
    /// 칸 집합(해시) 셋과 시선 칸마다의 해시 넣기를 배열 표시로(더하는 값은 칸 집합 때와 같음)
    pub fn add(&mut self, cam: (f64, f64), occ: &[(f64, f64, bool)], floor: &[(f64, f64)]) {
        let c = |x: f64, y: f64| ((x / self.res).floor() as i32, (y / self.res).floor() as i32);
        let (cx, cy) = c(cam.0, cam.1);
        // 칸 번호·표시 판은 스레드에 하나 두고 다시 씀(장면마다 할당 없음)
        thread_local! { static GS: std::cell::Cell<(Vec<(i32, i32, bool)>, Vec<(i32, i32)>, Vec<u8>)> = const { std::cell::Cell::new((Vec::new(), Vec::new(), Vec::new())) }; }
        let (mut oc, mut fc, mut fl) = GS.with(|g| g.take());
        oc.clear();
        oc.extend(occ.iter().map(|p| { let (x, y) = c(p.0, p.1); (x, y, p.2) }));
        fc.clear();
        fc.extend(floor.iter().map(|p| c(p.0, p.1)));
        let (mut x0, mut y0, mut x1, mut y1) = (cx, cy, cx, cy);
        for (x, y) in oc.iter().map(|p| (p.0, p.1)).chain(fc.iter().copied()) {
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
        }
        let (bw, bh) = ((x1 as i64 - x0 as i64 + 1) as usize, (y1 as i64 - y0 as i64 + 1) as usize);
        if bw * bh > 1 << 24 {
            GS.with(|g| g.set((oc, fc, fl)));
            return self.add_sets(cam, occ, floor); // 장면 범위가 터무니없이 크면(위치가 튐) 칸 집합으로
        }
        const O: u8 = 1;
        const T: u8 = 2;
        const F: u8 = 4;
        fl.clear();
        fl.resize(bw * bh, 0);
        let at = |x: i32, y: i32| (y - y0) as usize * bw + (x - x0) as usize;
        for &(x, y, t) in &oc {
            fl[at(x, y)] |= O | if t { T } else { 0 };
        }
        for &(x, y) in &fc {
            fl[at(x, y)] |= F;
        }
        // 막힌 칸까지의 시선(같은 칸은 한 번만)
        for &(x, y, _) in &oc {
            let i = at(x, y);
            if fl[i] & 8 != 0 {
                continue;
            }
            fl[i] |= 8;
            let n = (x - cx).abs().max((y - cy).abs());
            for k in 0..(n - 1).max(0) {
                fl[at(cx + (x - cx) * k / n, cy + (y - cy) * k / n)] |= F;
            }
        }
        // 줄마다 타일 경계로 나눈 구간: 표시가 하나도 없으면 건너뛰고(비교 고리는 NEON 으로 묶임), 있으면 타일을 한 번만 찾는다
        for yy in 0..bh {
            let y = y0 + yy as i32;
            let row = &fl[yy * bw..(yy + 1) * bw];
            let mut xx = 0usize;
            while xx < bw {
                let x = x0 + xx as i32;
                let end = (bw).min(xx + (GT - (x & (GT - 1))) as usize);
                let seg = &row[xx..end];
                if seg.iter().any(|&f| f & (O | F) != 0) {
                    let t = self.tiles.entry((x >> 6, y >> 6)).or_insert_with(|| vec![(0, 0, 0); (GT * GT) as usize].into_boxed_slice());
                    let base = ((y & (GT - 1)) * GT + (x & (GT - 1))) as usize;
                    for (j, &f) in seg.iter().enumerate() {
                        if f & (O | F) == 0 {
                            continue;
                        }
                        let e = &mut t[base + j];
                        if f & O != 0 {
                            e.0 += 1;
                            if f & T != 0 {
                                e.2 += 1;
                            }
                        } else {
                            e.1 += 1;
                        }
                    }
                }
                xx = end;
            }
        }
        GS.with(|g| g.set((oc, fc, fl)));
    }
    /// add 와 같은 값을 칸 집합으로(장면 범위가 너무 클 때만)
    fn add_sets(&mut self, cam: (f64, f64), occ: &[(f64, f64, bool)], floor: &[(f64, f64)]) {
        let c = |x: f64, y: f64| ((x / self.res).floor() as i32, (y / self.res).floor() as i32);
        let o: FastSet<(i32, i32)> = occ.iter().map(|p| c(p.0, p.1)).collect();
        let tall: FastSet<(i32, i32)> = occ.iter().filter(|p| p.2).map(|p| c(p.0, p.1)).collect();
        let mut f: FastSet<(i32, i32)> = floor.iter().map(|p| c(p.0, p.1)).collect();
        let (cx, cy) = c(cam.0, cam.1);
        for &(x, y) in &o {
            let n = (x - cx).abs().max((y - cy).abs());
            for k in 0..(n - 1).max(0) {
                f.insert((cx + (x - cx) * k / n, cy + (y - cy) * k / n));
            }
        }
        for k in &o {
            self.cell_mut(k.0, k.1).0 += 1;
        }
        for k in &tall {
            self.cell_mut(k.0, k.1).2 += 1;
        }
        for k in f.difference(&o) {
            self.cell_mut(k.0, k.1).1 += 1;
        }
    }
    /// 본 칸 모두: ((x, y), 값)
    fn cells(&self) -> impl Iterator<Item = ((i32, i32), GCell)> + '_ {
        self.tiles.iter().flat_map(|(&(tx, ty), t)| {
            t.iter().enumerate().filter(|(_, v)| **v != (0, 0, 0)).map(move |(i, &v)| ((tx * GT + i as i32 % GT, ty * GT + i as i32 / GT), v))
        })
    }
    pub fn image(&self) -> Option<GridImg> {
        if self.tiles.is_empty() {
            return None;
        }
        let (mut x0, mut y0, mut x1, mut y1) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
        for ((x, y), _) in self.cells() {
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
        }
        let (x0, y0, x1, y1) = (x0 - 5, y0 - 5, x1 + 5, y1 + 5);
        let (w, h) = ((x1 - x0 + 1) as usize, (y1 - y0 + 1) as usize);
        let mut pgm = Vec::with_capacity(24 + w * h);
        std::io::Write::write_fmt(&mut pgm, format_args!("P5\n{w} {h}\n255\n")).unwrap();
        let hdr = pgm.len();
        pgm.resize(hdr + w * h, 205);
        let px = &mut pgm[hdr..];
        let mut wall = vec![false; w * h];
        for ((x, y), (hit, free, tall)) in self.cells() {
            let i = (h - 1 - (y - y0) as usize) * w + (x - x0) as usize;
            if hit >= 2 && hit >= free {
                px[i] = 0;
                wall[i] = tall >= 2;
            } else if free > 0 {
                px[i] = 254;
            }
        }
        Some(GridImg { w, h, x0, y0, pgm, hdr, wall })
    }
}

// ------------------------------------------------------------------ 물체 기억(트래커)

#[derive(Clone)]
pub struct OV {
    pub sum: [f32; 3],
    pub n: u32,
    pub col: [u8; 3],
    pub best: f32,
}

/// 썸네일: w×h RGB, 마스크(0/255), 깊이(mm)
/// 사진 벡터로 합치는 문턱(fr1_room 실측, docs/performance_log.md): 같은 물체의 두 이름 0.92, 의자와 그 위 인형 0.85, 겹친 다른 물체 0.74–0.82
/// 약한 물체: 이보다 적게 보였고 분할 점수가 이보다 낮으면 3 초 안 보일 때 지움
pub const WEAK_OBS: u32 = 6;
pub const WEAK_SCORE: f32 = 0.6;
/// 이름 몫이 이 이상이면 확실한 이름(약한 물체여도 지우지 않음)
pub const NAME_SURE: f32 = 0.5;
/// 이보다 칸이 적은 물체는 아주 작은 조각(2 mm 칸 40 개 ≈ 1.6 cm²)
pub const TINY_CELLS: usize = 40;
/// 빈 자리 증거로 사라짐이 되는 문턱(빈 장면 수에서 닿은 장면을 뺀 값)과 두 카메라 자리 사이 최소 거리(m)
/// 물체 크기(축마다) 하한: 점 몇 개뿐인 물체도 크기가 0 이 되지 않게(책상 물체는 3–15 cm 라 실제 크기를 그대로)
const MIN_EXT: f64 = 0.01;
pub const ABSENT_NEED: f32 = 3.0;
/// 깊이 모델로 본 빈 자리는 ABSENT_NEED 의 이 배 장이 쌓여야 사라짐 · 들고 감
const MODEL_NEED_X: f32 = 2.0;
pub const ABSENT_SPREAD: f64 = 0.03;
/// 빈 자리 판정에 쓰는 물체 점 수(최소 · 최대)와 판정을 받는 물체의 최소 관측 수(서너 번 스친 조각은 깊이 오차로 엉뚱한 자리에 있기도 함)
const ABSENT_PTS: usize = 8;
/// 한 물체에서 한 장면에 견주는 칸 수 상한, 칸을 지우는 빔 장면 수
const CELL_MAX: usize = 2000;
const CELL_CARVE_N: u8 = 3;
const ABSENT_MIN_OBS: u32 = 4;
/// 낮은 물체를 같은 카메라 자리에서 이만큼 잇달아 못 보면 사라짐(손이 덮은 것을 봤으면 ABSENT_NEED)
const LOW_NEED: u32 = 5;
/// 낮은 물체를 있다고 본 자리가 아닌 곳에서 볼 때(재시작 뒤 · 안 보는 사이 옮김): 책상까지 남은 깊이의 평균이 이만큼(m)은 되어야 하고
/// 그 몫 LOW_AWAY 넘게 더 깊이 보인 장면만 센다(팔 자세 · 깊이 오차 몇 mm 로 얇은 물체를 지우지 않게)
const LOW_MIN_GAP: f64 = 0.006;
const LOW_AWAY: f64 = 0.7;
/// 물체가 없다고 하려면 그 자리를 이 몫은 봤어야 한다(이어진 빈 자리 장면들이 본 칸을 모아서). 화면 밖 · 가린 칸은 못 본 것
const LOOKED: f64 = 0.5;
/// 집게가 건드렸거나 막 놓은 물체는 옛 자리에서 이만큼(m) 안에 있을 수 있다: 둘레를 AROUND_SEEN 몫은 보고서야 없다고 한다(1 cm 칸)
const AROUND: f64 = 0.05;
const AROUND_SEEN: f64 = 0.7;
const AROUND_CELL: f64 = 0.01;
/// 비어 보여 지운 칸을 뺀 나머지가 이 몫 아래면 물체가 없는 것: 남은 칸은 판정할 수(ABSENT_PTS)가 모자라 헛것으로 영영 남았다
/// (실물 2026-12-25: 5 cm 틀리게 놓였다고 안 테이프가 9 칸만 남긴 채 온전한 메시로 그려짐)
const HOLLOW: f64 = 0.1;
/// 덮였던 때(covered_t)에서 이 시간(초) 안에 빈 자리가 되면 사람이 들고 간 것(carried)
const COVER_S: f64 = 10.0;
/// 막 놓았거나 집게가 건드린 물체(둘 다 얼마나 어긋났는지 모른다): 제대로 본 장면이 자세를 확인할 때까지([`Memory::settle`]). 그동안 관측은 세계 칸에만 더하고 몸은 쥔 순간 그대로 둔다
#[derive(Clone)]
pub struct Settle {
    /// 이때까지 기다린다. 처음 가까이서 본 것이 있을 때부터 세고 그 전에는 무한대(팔이 아직 비키지 않았거나 다른 곳을 본다)
    until: f64,
    /// 아주 닮은 물체를 잘 보았는데도 모양이 맞지 않은 이어진 횟수
    miss: u32,
    /// 이 장면에서 그 물체로 보이지만 모습이 다 맞지는 않은 마스크 가운데 가장 잘 놓이는 것
    cand: Option<Box<Cand>>,
    /// 모습이 맞은 마지막 분할 장면
    fit_seg: u32,
}
/// [`crate::settle::lean`] 의 답과 그 마스크
#[derive(Clone)]
struct Cand {
    lean: crate::settle::Lean,
    pts: Vec<(V3, [u8; 3])>,
    note: String,
}
impl Settle {
    fn new() -> Settle {
        Settle { until: f64::INFINITY, miss: 0, cand: None, fit_seg: 0 }
    }
}
/// 본 장면에 맞추는 기간(초)
const SETTLE_S: f64 = 60.0;
/// 어긋났을 수 있는 거리(m; 실물에서 헛집기 한 번이 테이프를 6 cm 밀었고, 옮겨 놓은 테이프가 추정보다 4 cm 옆에 있었다) · 집게 끝이 물체 상자에 든 것으로 보는 여유(m) ·
/// 가로가 이보다 큰 것(책상 덮은 종이 · 화면)은 밀리지 않는 것으로 본다(m)
const TOUCH_REACH: f64 = 0.08;
const TOUCH_M: f64 = 0.012;
/// 어긋난 물체를 찾는 거리(m): 닮은 정도 TOUCH_COS 가 함께 맞아야 한다
const TOUCH_FAR: f64 = 0.15;
const TOUCH_MAX: f64 = 0.25;
/// 이만큼 닮으면 그 물체 자신으로 보고, 옛 자리에서 찾지 못할 때 본 자리에서 맞춘다
const TOUCH_COS: f32 = 0.85;
/// 그만큼 닮은 물체를 잘 본 장면에서 이만큼 이어서 모양이 맞지 않으면, 틀린 것은 기억한 모양이다(일부만 본 채 옮긴 것): 지금 본 것으로 새로 쌓는다
const REBUILD_N: u32 = 3;
/// 건드렸거나 놓은 물체의 자리에서 본 것을 그 물체로 치는 생김새 하한(실물: 테이프 자신 0.76–0.99, 옆 치약 0.60–0.69)
const TOUCH_SAME: f32 = 0.72;
/// 이보다(m) 적게 어긋난 것은 옮기지 않음: 일부만 본 장면은 몇 mm 를 말해 주지 못한다
const LEAN_MIN: f64 = 0.010;
/// 높이는 이보다(m) 다를 때만: 놓을 때 이미 제 면 위에 세웠고, 윗면은 일부만 보면 1–2 cm 낮게 보인다
const LEAN_UP: f64 = 0.02;
/// 옮긴 자리에서 마스크와 물체의 보일 곳이 이 몫은 서로 맞아야 함(둘레까지 함께 덮은 큰 마스크 · 고리 구멍의 책상은 아님)
const LEAN_HIT: f64 = 0.6;
/// 옮긴 자리에서 이만큼 보이는데도 맞지 않으면 기억한 모양이 틀린 것
const LEAN_VIS: f64 = 0.8;
/// 옮긴 자리에서도 이만큼은 보여야 견준 것
const LEAN_SEEN: f64 = 0.2;
/// 기다리는 물체의 한쪽으로 볼 거리(물체 반지름에 더해, m) · 생김새([`Memory::piece_of_waiting`])
const PIECE_BY: f64 = 0.03;
const PIECE_COS: f32 = 0.8;
/// 놓은 물체로 볼 생김새 코사인 하한
const SETTLE_COS: f32 = 0.4;
/// 맞추기를 기다리는 물체에 합쳐져도 되는 조각의 점 수(쥔 순간 모습의 점 수에 대한 몫)
const SETTLE_JOIN: f64 = 0.25;

/// 화소를 가린 것(빈 자리 판정): 없음 · 침입체(손 · 손에 든 것) · 로봇 자기 몸(집게 · 팔)
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Hide {
    No,
    Hand,
    Own,
}
/// 들고 간 물체가 이 시간(초) 안에 다른 자리에 다시 보이지 않으면 사라짐(gone)
pub const CARRY_S: f64 = 60.0;
/// 물체 전체 빈 자리 판정에 쓰는 칸의 화면 가장자리 여유(화면 폭 · 높이 몫)
const ABSENT_EDGE: f64 = 0.12;
/// 검출 상자가 물체 상자에 이만큼(m) 안으로 닿으면 그 장면에 물체가 보인 것으로 본다(사라짐 판정)
const DET_TOUCH: f64 = 0.01;
/// 놓은 물체가 딛는 면 찾기([`Memory::ground`]): 물체 둘레로 보는 폭(m, 밑은 가려 못 봤을 수 있음) · 칸 한 변 · 바닥에서 위로 볼 폭(잰 관절값 · 점 잡음) ·
/// 면으로 볼 칸의 몫 · 최소 칸 수 · 가운데를 지나는 금의 양쪽에 있어야 할 몫과 그 금의 방향 수([`holds_up`])
const UNDER_M: f64 = 0.012;
const UNDER_CELL: f64 = 0.006;
const UNDER_UP: f64 = 0.012;
const UNDER_SHARE: f64 = 0.15;
const UNDER_MIN: usize = 10;
const UNDER_SIDE: f64 = 0.05;
const UNDER_DIRS: usize = 16;
/// 한 면으로 볼 높이 폭(m): 깊이 잡음
const UNDER_FLAT: f64 = 0.004;
/// 놓을 때 옮긴 모양의 밑을 책상까지 내리는 높이 상한(m)
const SET_DOWN_DZ: f64 = 0.06;
/// 맨바닥 칸 크기(m)
const BARE_CELL: f64 = 0.03;

#[derive(Clone)]
pub struct Crop {
    pub w: u32,
    pub h: u32,
    pub rgb: std::sync::Arc<Vec<u8>>, // 기록 스레드·사진 벡터와 복사 없이 나눠 씀
    pub mask: std::sync::Arc<Vec<u8>>, // 기록 스레드·사진 벡터와 복사 없이 나눠 씀
    pub depth: std::sync::Arc<Vec<u16>>, // 기록 스레드·사진 벡터와 복사 없이 나눠 씀
}

/// 쥔 순간: 그때 물체 자세 · 자리
#[derive(Clone)]
pub struct Grip0 {
    pub at: (crate::geom::M3, V3),
    pub pos: V3,
    /// 쥐기 전 가장 낮은 점이 딛고 있던 면에서 떨어진 높이(위에서만 봐 바닥까지는 못 본 몫): 놓을 때 새 면에서 같은 높이로 세움
    pub gap: Option<f64>,
    /// 턱이 앉히기 전 자세: 물리의 "시작 자리"([`crate::ride`])
    pub start: (crate::geom::M3, V3),
    /// 굳은 몸으로 옮길 기준(집게 틀 자세, 그때 물체 자세): 쥔 순간 것, 물리가 옮긴 뒤에는 그 마지막 것
    pub link: ((crate::geom::M3, V3), (crate::geom::M3, V3)),
}

/// 물체의 몸: 물체 틀의 칸 · 굵은 칸(본 횟수) · 완성 모양. 세계의 것은 모두 몸 × 자세([`Obj::pose`])에서 낸다.
/// 물체 틀 = 처음 움직이기 전의 세계 틀이고, 옮기고 놓고 맞추는 동안 바뀌는 것은 자세뿐이다
#[derive(Clone)]
pub struct Body {
    pub cells: std::sync::Arc<FastMap<u64, OV>>,
    pub support: FastMap<u64, u32>,
    pub shape: Option<Shape>,
}
/// 움직인 적 없는 물체의 자세: 물체 틀 = 세계 틀
pub const HERE: (crate::geom::M3, V3) = ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.0; 3]);

/// 물체 칸(6 mm)의 키
pub fn cell_key(p: &V3) -> u64 {
    key(p, 0.006)
}

/// 물체를 받칠 수 있는 가장 높은 면의 높이: 본 칸들(물체 가운데에서의 자리, 높이) 가운데 그 높이까지 솟은 것이 UNDER_SHARE 이상이고, 가운데를 지나는 어느 금의
/// 양쪽에도 UNDER_SIDE 이상 있다(그 면에서 UNDER_FLAT 안인 칸들의 가운뎃값을 냄. 무게 가운데가 딛는 칸들 안이라야 선다). 한쪽에만 닿은 옆 물건은 받침이 아니다: 테이프 옆에 붙은 1 cm 종이띠를 딛고
/// 책상에서 12 mm 떠 있었다(실물 2026-12-25)
fn holds_up(mut z: Vec<([f64; 2], f64)>) -> Option<f64> {
    z.sort_by(|a, b| b.1.total_cmp(&a.1));
    let n = z.len() as f64;
    let mut side = [0usize; UNDER_DIRS];
    for (i, (p, h)) in z.iter().enumerate() {
        for (k, s) in side.iter_mut().enumerate() {
            let (y, x) = (k as f64 * std::f64::consts::TAU / UNDER_DIRS as f64).sin_cos();
            *s += (x * p[0] + y * p[1] > 0.0) as usize;
        }
        if (i + 1) as f64 > n * UNDER_SHARE && side.iter().all(|&s| s as f64 >= n * UNDER_SIDE) {
            return middle(z.iter().map(|x| x.1).filter(|x| *x >= h - UNDER_FLAT).collect());
        }
    }
    middle(z.iter().map(|x| x.1).collect())
}
/// 가운뎃값
fn middle(mut v: Vec<f64>) -> Option<f64> {
    let k = v.len() / 2;
    (!v.is_empty()).then(|| *v.select_nth_unstable_by(k, f64::total_cmp).1)
}

/// 놓은 물체가 책상에 선 자세. at: 쥐기 전(책상에 서 있던) 자세. 이미 바로 서 있거나, 넘어갈 만큼 기울었거나, 책상에서 멀면 그 몫은 그대로
fn resting(o: &Obj, at: &(crate::geom::M3, V3), low_to: Option<f64>) -> Option<(crate::geom::M3, V3)> {
    use crate::geom::{add, mm, mv, sub, transpose};
    let body = &o.body.as_ref()?.cells;
    let pts: Vec<V3> = body.values().filter(|v| v.n > 0).map(mean).collect();
    let low = |pose: &(crate::geom::M3, V3)| pts.iter().map(|p| apply(pose, p)).enumerate().min_by(|a, b| a.1[2].total_cmp(&b.1[2]));
    let (k, foot) = low(&o.pose)?;
    let mid = pts.iter().fold([0.0; 3], |a, p| add(&a, p)).map(|x| x / pts.len() as f64);
    // 쥐기 전 → 지금의 돎에서 기운 몫만 되돌림(가장 낮은 점 둘레)
    let turn = mm(&o.pose.0, &transpose(&at.0));
    let up = crate::geom::rot_between(&[turn[0][2], turn[1][2], turn[2][2]], &[0.0, 0.0, 1.0]);
    let level = (mm(&up, &o.pose.0), add(&mv(&up, &sub(&o.pose.1, &foot)), &foot));
    // 딛는 점에서 무게 가운데로의 쪽이 바로 섰을 때와 같으면 같은 면으로 내려앉음
    let side = |pose: &(crate::geom::M3, V3)| { let d = sub(&apply(pose, &mid), &apply(pose, &pts[k])); [d[0], d[1]] };
    let (a, b) = (side(&o.pose), side(&level));
    let mut to = if a[0] * b[0] + a[1] * b[1] > 0.0 { level } else { o.pose };
    // 놓은 자리의 면 위(모르면 쥐기 전에 선 높이)
    let dz = low_to.or(low(at).map(|p| p.1[2]))? - low(&to)?.1[2];
    // 면 밑으로 들어간 것은 얼마든 올린다: 물체는 책상 속에 있을 수 없다
    if dz > -SET_DOWN_DZ {
        to.1[2] += dz;
    }
    Some(to)
}

/// 자세의 역: 세계 → 물체 틀
pub(crate) fn inverse(p: &(crate::geom::M3, V3)) -> (crate::geom::M3, V3) {
    let r = crate::geom::transpose(&p.0);
    let t = crate::geom::mv(&r, &p.1).map(|x| -x);
    (r, t)
}
/// 자세 잇기: a × b
pub(crate) fn compose(a: &(crate::geom::M3, V3), b: &(crate::geom::M3, V3)) -> (crate::geom::M3, V3) {
    (crate::geom::mm(&a.0, &b.0), crate::geom::add(&crate::geom::mv(&a.0, &b.1), &a.1))
}
fn apply(p: &(crate::geom::M3, V3), v: &V3) -> V3 {
    crate::geom::add(&crate::geom::mv(&p.0, v), &p.1)
}
/// joined(없어진 번호 → 남은 번호)를 끝까지 따라감
pub fn survivor(joined: &std::collections::HashMap<u32, u32>, id: u32) -> u32 {
    (0..joined.len()).try_fold(id, |id, _| joined.get(&id).copied().ok_or(id)).unwrap_or_else(|id| id)
}
/// 칸의 평균 점
fn mean(v: &OV) -> V3 {
    v.sum.map(|x| x as f64 / v.n as f64)
}
/// 칸들과 굵은 칸을 자세 p 로 옮겨 그 틀의 칸 · 굵은 칸으로 다시 나눔(굵은 칸은 거기 든 칸들의 가장 큰 횟수)
fn regrid(cells: &FastMap<u64, OV>, support: &FastMap<u64, u32>, p: &(crate::geom::M3, V3), vox: f64, sup: f64) -> (FastMap<u64, OV>, FastMap<u64, u32>) {
    let (mut out, mut coarse) = (FastMap::<u64, OV>::default(), FastMap::<u64, u32>::default());
    for v in cells.values().filter(|v| v.n > 0) {
        let m = mean(v);
        let q = apply(p, &m);
        let e = coarse.entry(key(&q, sup)).or_insert(0);
        *e = (*e).max(support.get(&key(&m, sup)).copied().unwrap_or(0));
        put_cell(&mut out, key(&q, vox), &OV { sum: q.map(|x| (x * v.n as f64) as f32), ..v.clone() });
    }
    (out, coarse)
}
/// 칸 k 에 v 를 더함(색은 더 가까이서 본 것)
fn put_cell(cells: &mut FastMap<u64, OV>, k: u64, v: &OV) {
    let c = cells.entry(k).or_insert(OV { sum: [0.0; 3], n: 0, col: v.col, best: v.best });
    for j in 0..3 {
        c.sum[j] += v.sum[j];
    }
    c.n += v.n;
    if v.best < c.best {
        (c.best, c.col) = (v.best, v.col);
    }
}

/// 물체를 본 시점 하나(완성 모양의 빈 곳 채점용): 지도 → 카메라(OpenCV) 회전 r(행 우선, 카메라 = r (p − c)), 카메라 중심 c,
/// 줄인 깊이 칸 기준 fx fy cx cy, 줄인 깊이(SHAPE_DW × SHAPE_DH, m, 0 = 없음), 그 장면의 바닥 높이 · 카메라 → 물체 방향(같은 쪽 시점은 하나만)
#[derive(Clone)]
pub struct ObjView {
    pub r: [[f32; 3]; 3],
    pub c: [f32; 3],
    pub k: [f32; 4],
    pub depth: std::sync::Arc<Vec<f32>>,
    pub floor_z: f64,
    pub dir: V3,
}

/// 시점 깊이 크기(장면 깊이를 칸마다 가장 가까운 값으로 줄임)
pub const SHAPE_DW: usize = 160;
pub const SHAPE_DH: usize = 120;
/// 물체마다 들고 있는 시점 수 상한 · 새 시점으로 넣는 방향 차(cos)
pub const SHAPE_VIEWS: usize = 4;
const SHAPE_VIEW_COS: f64 = 0.9;
/// 완성 부피 칸(m): 완성 점이 든 칸과 그 칸들의 세로 사이(밑면 ~ 윗면)를 채운 칸
pub const SHAPE_VOX: f64 = 0.01;
/// 사라진 물체를 되살리는 붙는 조각의 칸 몫(사라진 물체 칸 대비)
const GONE_REVIVE: f32 = 0.3;
/// 완성을 맡긴 뒤 점 꼭대기가 이만큼(m) 넘게 바뀌면 다시 완성
const SHAPE_TOP_DZ: f32 = 0.02;

/// 완성 모양(지도 좌표): AdaPoinTr 로 채운 점(관측 점과 겹치게 정합한 것)과 그 부피 칸
#[derive(Clone)]
pub struct Shape {
    pub pts: std::sync::Arc<Vec<[f32; 3]>>,
    pub vol: std::sync::Arc<FastSet<u64>>,
    /// 관측 점 → 완성 점 평균 거리(mm) · 완성에 걸린 시간(ms)
    pub fit_mm: f32,
    pub ms: f32,
    /// 완성으로 채운 모양인가(false = 완성이 본 것과 어긋나 관측 점만 둔 모양: 부피는 병합 판단에 그대로 씀)
    pub filled: bool,
}

impl Shape {
    pub fn new(pts: Vec<[f32; 3]>, fit_mm: f32, ms: f32) -> Shape {
        let vol = shape_volume(&pts);
        Shape { pts: std::sync::Arc::new(pts), vol: std::sync::Arc::new(vol), fit_mm, ms, filled: true }
    }
    /// 관측 점만으로 된 모양(완성을 버린 물체): 병합 판단용 부피만, 내보내지 않음
    pub fn measured(pts: Vec<[f32; 3]>, ms: f32) -> Shape {
        Shape { filled: false, ..Shape::new(pts, 0.0, ms) }
    }
    /// 강체 변환 p → R p + t 를 한 모양(쥔 물체를 옮길 때)
    fn moved(&self, r: &crate::geom::M3, t: &V3) -> Shape {
        Shape { filled: self.filled, ..Shape::new(self.moved_pts(r, t), self.fit_mm, self.ms) }
    }
    fn moved_pts(&self, r: &crate::geom::M3, t: &V3) -> Vec<[f32; 3]> {
        self.pts
            .iter()
            .map(|p| {
                let q = crate::geom::add(&crate::geom::mv(r, &[p[0] as f64, p[1] as f64, p[2] as f64]), t);
                [q[0] as f32, q[1] as f32, q[2] as f32]
            })
            .collect()
    }
    /// 점 p 가 부피 안(칸 하나 여유)인가
    fn holds(&self, p: &V3) -> bool {
        let c = [0, 1, 2].map(|k| (p[k] / SHAPE_VOX).floor());
        (-1..=1).any(|dx| (-1..=1).any(|dy| (-1..=1).any(|dz| self.vol.contains(&key(&[(c[0] + dx as f64 + 0.5) * SHAPE_VOX, (c[1] + dy as f64 + 0.5) * SHAPE_VOX, (c[2] + dz as f64 + 0.5) * SHAPE_VOX], SHAPE_VOX)))))
    }
}

/// 카메라 c → 물체 p 방향(길이 1)
fn view_dir(c: &V3, p: &V3) -> V3 {
    let d = crate::geom::sub(p, c);
    let n = crate::geom::norm(&d).max(1e-9);
    d.map(|x| x / n)
}

/// 쥔 순간 자세 → 지금 자세 변환(R = Rn R0ᵀ, t = pn − R p0)
fn carry_delta(p0: &(crate::geom::M3, V3), pn: &(crate::geom::M3, V3)) -> (crate::geom::M3, V3) {
    let r = crate::geom::mm(&pn.0, &crate::geom::transpose(&p0.0));
    let t = crate::geom::sub(&pn.1, &crate::geom::mv(&r, &p0.1));
    (r, t)
}

/// 완성 점 → 부피 칸: 점이 든 칸, 그리고 가로 칸마다 가장 낮은 칸부터 가장 높은 칸까지(속이 찬 물체로 봄)
fn shape_volume(pts: &[[f32; 3]]) -> FastSet<u64> {
    let mut cols: FastMap<(i64, i64), (i64, i64)> = FastMap::default();
    for p in pts {
        let c = [0, 1, 2].map(|k| (p[k] as f64 / SHAPE_VOX).floor() as i64);
        let e = cols.entry((c[0], c[1])).or_insert((c[2], c[2]));
        e.0 = e.0.min(c[2]);
        e.1 = e.1.max(c[2]);
    }
    let mut v = FastSet::default();
    for ((x, y), (z0, z1)) in cols {
        for z in z0..=z1 {
            v.insert(key(&[(x as f64 + 0.5) * SHAPE_VOX, (y as f64 + 0.5) * SHAPE_VOX, (z as f64 + 0.5) * SHAPE_VOX], SHAPE_VOX));
        }
    }
    v
}

/// 생김새 기록 하나(한 장면 · 한 마스크): 등뼈(RADIO) 프로토타입(길이 1), 같은 물체의 SigLIP2 벡터(사진 벡터 스레드가 늦게 채움),
/// 카메라 → 물체 방향(길이 1), 마스크의 집게 화소 몫 · 마스크 화소 수
#[derive(Clone)]
pub struct Rec {
    pub proto: std::sync::Arc<[f32]>,
    pub sig: Option<std::sync::Arc<[f32]>>,
    pub dir: V3,
    pub jaw: f32,
    pub px: u32,
    /// 잡음 축으로 옮긴 두 벡터([`crate::same::project`]): 처음 견줄 때 한 번
    pub z: [std::sync::OnceLock<Vec<f32>>; 2],
}

impl Rec {
    /// 센서 s(0 DINOv3, 1 SigLIP2)의 옮긴 벡터(SigLIP2 가 아직 없으면 None)
    fn z(&self, s: usize) -> Option<&[f32]> {
        let v = if s == 0 { &self.proto } else { self.sig.as_ref()? };
        Some(self.z[s].get_or_init(|| crate::same::project(s, v)))
    }
}

/// 생김새 기록 → 바이트(기억 폴더 objects/O<id>_gallery.bin): 기록 수 u32, 기록마다 등뼈 차원 u32 · f32 들, SigLIP2 차원 u32(0 = 없음) · f32 들,
/// 본 방향 f64 × 3, 집게 몫 f32, 화소 u32 (리틀 엔디언)
pub fn gallery_bytes(g: &[Rec]) -> Vec<u8> {
    let mut b = (g.len() as u32).to_le_bytes().to_vec();
    for r in g {
        let sig: &[f32] = r.sig.as_deref().unwrap_or(&[]);
        for v in [&r.proto[..], sig] {
            b.extend((v.len() as u32).to_le_bytes());
            b.extend(v.iter().flat_map(|x| x.to_le_bytes()));
        }
        b.extend(r.dir.iter().flat_map(|x| x.to_le_bytes()));
        b.extend(r.jaw.to_le_bytes());
        b.extend(r.px.to_le_bytes());
    }
    b
}

/// [`gallery_bytes`] 의 거꿀(모자라거나 깨진 파일이면 읽은 데까지)
pub fn gallery_from(b: &[u8]) -> Vec<Rec> {
    struct Cur<'a>(&'a [u8], usize);
    impl Cur<'_> {
        fn take(&mut self, n: usize) -> Option<&[u8]> {
            let s = self.0.get(self.1..self.1 + n)?;
            self.1 += n;
            Some(s)
        }
        fn u32(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn f32s(&mut self) -> Option<Vec<f32>> {
            let d = self.u32()? as usize;
            Some(self.take(4 * d)?.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
        }
    }
    let mut c = Cur(b, 0);
    let mut out = vec![];
    let n = c.u32().unwrap_or(0);
    for _ in 0..n.min(GALLERY_MAX as u32) {
        let rec = (|| {
            let (proto, sig) = (c.f32s()?, c.f32s()?);
            let d = c.take(24)?;
            let dir: V3 = std::array::from_fn(|k| f64::from_le_bytes(d[8 * k..8 * k + 8].try_into().unwrap()));
            let jaw = f32::from_le_bytes(c.take(4)?.try_into().ok()?);
            let px = c.u32()?;
            Some(Rec { proto: proto.into(), sig: (!sig.is_empty()).then(|| sig.into()), dir, jaw, px, z: Default::default() })
        })();
        match rec {
            Some(r) if !r.proto.is_empty() => out.push(r),
            _ => break,
        }
    }
    out
}

/// 물체마다 생김새 기록 상한 · 새 기록으로 넣는 문턱(모든 기록과의 코사인이 이보다 낮을 때) · 기록으로 쓰는 마스크 최소 화소
pub const GALLERY_MAX: usize = 6;
pub const GALLERY_NEW_COS: f32 = 0.85;
const GALLERY_MIN_PX: u32 = 400;
/// 병합: 작은 쪽 굳은 칸이 큰 쪽 칸과 겹친 몫(공유 표면) · 그때의 생김새 코사인
pub const SURF_OVL: f32 = 0.5;
pub const SAME_COS: f32 = 0.6;
/// 생김새가 없을 때(등뼈 모델 꺼짐) 공유 표면만으로 같은 물체: 칸 IoU
pub const SURF_IOU: f32 = 0.5;
/// 맞닿은 표면(칸 하나 = 2 cm 안 이웃)이 작은 쪽 굳은 칸의 이 몫 이상이고 생김새가 아주 닮으면 같은 물체(한 물체를 보는 방향마다 다른 조각으로 잡음)
pub const ADJ_OVL: f32 = 0.45;
pub const ADJ_COS: f32 = 0.8;
/// 맞닿은 짝이 둘 다 ADJ_OLD 번 이상 따로 본 물체면 생김새가 더 닮아야(ADJ_OLD_COS): 따로 자리 잡은 두 물체를 맞닿음만으로 잇지 않게
/// (clutter model: 그릇(35 회) + 파란 머그(13 회) 맞닿음 0.63 · 생김새 0.81 로 합쳐 머그를 잃었다)
pub const ADJ_OLD: u32 = 10;
pub const ADJ_OLD_COS: f32 = 0.85;
/// 부피: 작은 쪽 점이 큰 쪽 완성 부피(뒷면 · 가려진 면까지 채운 것) 안에 이 몫 이상이고 생김새 코사인 VOL_COS 이상이며 합친 상자가 책상 물체 하나 안
pub const VOL_IN: f32 = 0.8;
pub const VOL_COS: f32 = 0.6;
/// 안에 든 조각(함께 보였어도 합침): 작은 쪽 굳은 칸이 큰 쪽 칸과 같은 몫 · 생김새 코사인
pub const NEST_OVL: f32 = 0.8;
/// 납작한 판: 높이 < 가로 짧은 변 × SHEET_RATIO 인 물체에 안에 든 조각으로 합치려면 생김새 SHEET_COS 이상
pub const SHEET_RATIO: f64 = 0.25;
pub const SHEET_COS: f32 = 0.95;
/// 옆으로 자라는 안에 든 조각: 합친 가로 긴 변 / 큰 쪽 가로 긴 변이 이 배를 넘으면 생김새 GROW_COS 이상이어야
pub const GROW_MAX: f64 = 1.3;
pub const GROW_COS: f32 = 0.9;
/// 솟은 물체: 다른 쪽 윗면 위로 솟은 높이(m) · 그 윗면 아래로 내려와도 되는 바닥(m) · 이 생김새 코사인 미만이면 합치지 않음
pub const RIM_OUT: f64 = 0.015;
pub const RIM_COS: f32 = 0.9;
pub const RIM_LOW: f64 = 0.02;
/// 책상 판: 마스크가 평균으로 책상 생김새와 DESK_COS 이상 닮고, 마스크 DESK_FRAC 이상이 DESK_COS 를 넘고, 높이가 DESK_H 이하인 물체.
/// 잰 값: 시뮬 진짜 물체 평균 ≤ 0.69, 책상 · 그림자 판 0.77–0.96(넘는 마스크 86–100 %, desk · clutter · mix1 model · desk_calib gt),
/// cap260 실물 가장 높은 0.733(넘는 마스크 52 %), 평평한 전선 0.723(9 %). 나무 상자처럼 책상을 닮은 진짜 물체는 높이로 남는다
pub const DESK_COS: f32 = 0.75;
pub const DESK_H: f64 = 0.015;
pub const DESK_FRAC: f32 = 0.8;
/// 책상 판으로 지우기 전에 볼 마스크 수
const DESK_N: u32 = 3;
/// 책상 · 매트로 볼 윗면 높이 상한(책상에서, m). 실물 기록 20 개에서 지운 51 번: 매트 13–18 mm, 흰 종이 26–30 mm
const DESK_TOP: f64 = 0.021;
/// 그릇 안 바닥 · 구멍: 납작한 조각(높이 DESK_H 이하, 또는 그 물체 높이의 ⅓ 이하)의 날 점 칸 FLOOR_IN 이상이 더 높은 물체(높이 3 배 이상)의
/// 가로 상자 안(1 cm 여유)에 있고, 그 윗면 아래이며, 그 물체 가로 넓이의 FLOOR_AREA 이상이면 머그 · 그릇 안 바닥이나 테이프 롤 구멍으로 보인 책상
/// (clutter gt 파란 머그 안 '그릇' 두 개 · 22 mm 머그 바닥, cover_white 실물 테이프 롤 구멍 48 × 58 × 10 mm '전선'). 바닥 높이는 보지 않는다:
/// 구멍 속 책상은 롤 바닥과 같은 높이. 동전처럼 작은 물건 · 머그 밖으로 삐져나온 받침은 남음
const FLOOR_AREA: f64 = 0.25;
const FLOOR_IN: f64 = 0.8;
fn container_floor(o: &Obj, objs: &[Obj]) -> bool {
    if o.n_obs < DESK_N || o.carry.is_some() || o.cells.is_empty() {
        return false;
    }
    objs.iter().any(|c| {
        c.id != o.id
            && !c.off_desk()
            && c.extent[2] >= 3.0 * o.extent[2]
            && o.extent[2] <= DESK_H.max(c.extent[2] / 3.0)
            && o.pos[2] + o.extent[2] / 2.0 <= c.pos[2] + c.extent[2] / 2.0
            && o.extent[0] * o.extent[1] >= FLOOR_AREA * c.extent[0] * c.extent[1]
            && {
                let inside = o.cells.values().filter(|v| (0..2).all(|k| (v.sum[k] as f64 / v.n.max(1) as f64 - c.pos[k]).abs() <= c.extent[k] / 2.0 + 0.01)).count();
                inside as f64 >= FLOOR_IN * o.cells.len() as f64
            }
    })
}

fn desk_patch(o: &Obj, floor: f64) -> bool {
    o.pos[2] + o.extent[2] / 2.0 <= floor + DESK_TOP && o.desk_n >= DESK_N && o.desk_sum >= DESK_COS * o.desk_n as f32 && o.desk_hi as f32 >= DESK_FRAC * o.desk_n as f32 && o.extent[2] <= DESK_H
}
/// 한 장면의 두 마스크가 겹쳤다고 치는 몫(작은 쪽 화소 가운데 큰 쪽과 겹친 몫)
pub const MASK_NEST: f32 = 0.5;
/// 병합 틈 상한: 상자 틈이 GAP_ANY 를 넘으면 어느 규칙이든 두 물체, 표면 · 맞닿음 · 맞댄 부분 규칙은 GAP_TOUCH 안일 때만
pub const GAP_ANY: f64 = 0.03;
pub const GAP_TOUCH: f64 = 0.01;
pub const NEST_COS: f32 = 0.85;
/// 병합하려면 두 물체 모두 이만큼 이상 본 것
pub const MERGE_OBS: u32 = 3;
/// 옮겨짐 잇기: 새 물체 생김새와 옛 물체 기록의 가장 높은 코사인
pub const MOVE_COS: f32 = 0.7;
/// 들고 간 물체의 새 자리 물체: 덮이기 시작한 때보다 이만큼(초) 먼저 처음 보인 것까지(손이 들어오는 장면 사이 여유)
const COVER_LEAD: f64 = 0.5;
/// 옮김 잇기에서 일부만 보인 조각(어느 축이 옛 물체의 1/3 아래)이 받는 생김새 문턱: 손이 들고 간 물체가 집게 뒤로 가려진 채 놓인 것,
/// 방 크기에서 새 자리를 한쪽만 본 것(Office 쓰레기통 24 × 24 → 17 × 6 cm 가 DINOv3 0.875 · SigLIP2 0.986)
pub const MOVE_PIECE_COS: f32 = 0.8;
/// 옮겨짐 잇기: 이 코사인 아래 짝은 새 물체를 MOVE_WAIT_OBS 번 본 뒤에만(DINOv3 은 다른 물체끼리도 0.6–0.8)
pub const MOVE_SURE_COS: f32 = 0.85;
pub const MOVE_WAIT_OBS: u32 = 8;
/// 빠른 사라짐에 드는 빈 자리 장 수(센서 깊이): 다른 자리에 이을 새 물체가 있을 때
pub const FAST_GONE_N: f32 = 2.0;
/// 새 물체가 옛 물체를 다른 살아 있는 물체보다 이만큼 더 닮아야(옮겨짐 잇기)
pub const MOVE_MARGIN: f32 = 0.03;
/// 관측 생김새가 물체 기록과 맞았다고 보는 코사인(look_seg)
pub const LOOK_SAME_COS: f32 = MOVE_COS;
/// 옮긴 물체의 새 자리 조각들을 합친 상자가 옛 물체 크기의 몇 배까지(축마다)
const PIECE_GROW: f64 = 1.3;

#[derive(Clone)]
pub struct Obj {
    pub id: u32,
    pub score: f32,
    pub n_obs: u32,
    pub first_pos: V3,
    pub pos: V3,
    pub extent: V3,
    pub last_seen: f64,
    /// 처음 본 장면 시각
    pub first_t: f64,
    /// 마지막으로 집게가 쥔 차례(Memory::hold_seq, 0 = 쥔 적 없음): 두 물체를 합칠 때 가장 최근에 쥔 물체의 id 가 남는다
    pub held_seq: u64,
    /// 빈 자리 증거(로그 오즈 몫): 그 자리를 가리지 않고 봤는데 깊이가 물체 점 너머(책상 · 뒤)까지 닿은 장면마다 +1,
    /// 깊이가 물체 점에 닿은 장면마다 −1(0 아래로는 안 감), 검출되면 0. [`ABSENT_NEED`] 이상이고 두 카메라 자리에서 봤거나
    /// 같은 자리에서 있음 → 빔으로 바뀐 것을 봤으면 사라짐
    pub absent: f32,
    /// 이번 빈 자리 증거를 처음 낸 카메라 자리, 그 뒤 다른 자리(ABSENT_SPREAD 넘게 떨어짐)에서도 냈나
    pub absent_cam: Option<V3>,
    pub absent_spread: bool,
    /// 이번 빈 자리 증거가 지금까지 비었다고 본 칸
    void: FastSet<u64>,
    /// 그동안 본 둘레 칸([`AROUND`])
    around: FastSet<(i32, i32)>,
    /// 집게 끝이 마지막으로 이 물체 자리에 들어온 장면 시각
    pub nudge_t: f64,
    /// 칸을 지우기 시작한 뒤로 가장 많았던 칸 수([`HOLLOW`])
    peak: usize,
    /// 이 물체가 그 자리에 있다고 마지막으로 본 카메라 자리(검출 · 검출 상자 닿음 · 칸 절반 이상 닿음)
    pub present_cam: Option<V3>,
    /// 검출되지 않은 채 빔으로 판정한 장면이 잇달아 몇 장(닿음 · 검출이면 0)
    pub absent_run: u32,
    /// 화면 안 칸 절반 이상이 침입체(손 · 팔 · 쥔 것) 화소에 덮인 마지막 장면 시각: 그 뒤 곧 비면 누가 들고 간 것(carried)
    pub covered_t: f64,
    /// 이번 덮임이 처음 시작된 시각(COVER_S 넘게 덮이지 않다가 덮인 장면): 들고 간 물체의 새 자리 물체는 이 뒤에 처음 보였어야
    pub cover_from: f64,
    /// carried · gone 이 된 장면 시각
    pub off_t: f64,
    /// 화면 안에서 판정한 사진 수(쌓임): 칸 대부분이 빈 곳으로 보임(검출됐으면 깊이가 닿았던 카메라 자리에서만) · 검출됐거나 칸 대부분에 닿음
    pub vis_free: u32,
    pub vis_hit: u32,
    /// 지난 실행에서 본 관측 수(이어받은 물체): 헛것 · 잠깐 본 것인지 가릴 때 함께 센다
    past: u32,
    /// 깊이가 칸 대부분에 닿은 마지막 카메라 자리
    pub hit_cam: Option<V3>,
    pub state: &'static str,
    /// 옮겨짐 잇기: 사람이 들고 간(carried) · 사라진(gone) 물체가 다른 자리에 다시 보이면 같은 id 로 그 자리에 둔다. 옛 자리
    pub moved_from: Option<V3>,
    /// 옮겨짐 잇기 때 옛 물체의 상태(carried = 손이 들고 감 · gone = 안 보는 새 사라짐), 잇지 않았으면 ""
    pub moved_by: &'static str,
    /// 지금 움직이는 자리(사람이 옮기는 중, motion.rs), 가만히 있으면 None
    pub moving: Option<V3>,
    /// 앞 자리들에서 잰 크기([`size_of`] 차례, 축마다 가장 큰 값): 새 자리에서 일부만 보여도 줄지 않는다. 옮긴 적이 없으면 0
    pub known: [f64; 3],
    /// 물체 틀 → 세계. 움직인 적이 없으면 [`HERE`]
    pub pose: (crate::geom::M3, V3),
    /// 몸(물체 틀). None = 움직인 적이 없어 세계 칸(cells · support · shape)이 곧 몸
    pub body: Option<Box<Body>>,
    /// 자세 판 번호(자세가 바뀔 때마다 +1) · 메시 파일을 쓴 자세 판
    pub pose_ver: u32,
    /// 자세가 마지막으로 바뀐 장면 시각
    pub pose_t: f64,
    /// 지금 자세를 누가 말했나([`crate::ride::BY_PHYSICS`] · BY_CAMERA · STILL, 0 = 움직인 적 없음 · 카메라를 기다림)
    pub pose_by: u32,
    /// 몸을 새로 쌓은 횟수: 바뀌면 물체 틀도 새것이라 옛 자세를 쓸 수 없다
    remade: u32,
    /// 물체 틀 번호(처음 난 때의 물체 번호): 옮김 잇기로 번호를 이어받아도 그대로
    pub frame: u32,
    /// 물체 틀의 상자: 가운데 · 크기(점의 5–95 %)
    pub ctr: V3,
    pub size: V3,
    pub pose_saved: u32,
    /// 완성 모양을 맡긴 때의 자세(결과는 그 자세의 세계 좌표로 옴)
    pub shape_pose: (crate::geom::M3, V3),
    /// 집게가 쥐고 있음(상태 held): 지금 집게 틀 자세(세계). 놓으면 None
    pub carry: Option<(crate::geom::M3, V3)>,
    pub carry0: Option<Box<Grip0>>,
    /// 놓은 뒤 처음 제대로 본 장면에 맞추기를 기다림
    pub settle: Option<Settle>,
    /// 딛는 면의 높이(물체 틀 z): 본 자리에서 처음 쥘 때 잰 것. 다시 볼 때까지 그대로 쓴다: 쥘 때마다 다시 재면 잘못 뜬 만큼이 제 높이가 된다
    foot: Option<f64>,
    /// 칸(점 칸 키) → 잇달아 빈 곳으로 보인 장면 수(닿으면 지움): CELL_CARVE_N 이면 그 칸을 뺌
    pub free: FastMap<u64, u8>,
    /// 칸 빔을 마지막으로 센 카메라 자리: 1 cm 넘게 움직여야 다시 셈(가만히 선 카메라의 같은 깊이 오차를 여러 번 세지 않게)
    pub free_cam: Option<V3>,
    /// 점 칸(OBJ_VOX). 다시 쌓기 중간 상태(Memory 복사)와 나눠 쓰고, 바꿀 때 나눠 쓰는 중이면 그때 복사(Arc::make_mut)
    pub cells: std::sync::Arc<FastMap<u64, OV>>,
    pub support: FastMap<u64, u32>, // 굵은 칸 → 본 관측 수
    pub crop: Option<Crop>, // 가장 크게 본 장면
    pub crop_area: u32,
    pub crop_ver: u32, // 사진이 바뀔 때마다 +1(뷰어는 이게 바뀔 때만 다시 받음)
    pub dirty: bool,
    pub stamp: u32,
    pub n_pts: usize, // 마지막으로 내보낸 점 수
    pub crop_saved: u32, // 파일로 쓴 사진의 crop_ver(같으면 다시 안 씀)
    pub cells_saved: usize, // 점 파일을 쓸 때의 칸 수(5 % 넘게 늘어야 다시 씀)
    pub saved_t: f64,       // 점 파일을 쓴 장면 시각(다시 쓰기는 OBJ_PLY_GAP 뒤에)
    pub last_seg: u32, // 마지막으로 본 때의 Memory::n_seg
    /// 생김새가 이 물체 기록과 맞은(LOOK_SAME_COS 이상, 생김새가 없으면 늘) 마지막 관측의 Memory::n_seg: 옮겨짐 잇기의 "옛 물체를 마지막으로 본 때".
    /// 자리를 맞바꾼 다른 물체가 옛 자리에서 이 물체로 붙은 관측은 세지 않는다
    pub look_seg: u32,
    /// 마지막 관측의 마스크 점 중심과 그 장면 시각: 움직이는 물체의 지금 자리(쌓인 칸 중심은 지나온 길만큼 뒤처짐)
    pub seen_c: V3,
    pub seen_t: f64,
    /// 이 물체로 검출이 붙은 장면(Memory::n_seg, 오름차순 · 겹침 없음): 한 장면에서 따로 검출된 두 물체는 합치지 않는다([`seen_together`])
    segs: Vec<u32>,
    /// (장면, 다른 물체 id), 오름차순: 그 장면에서 이 물체 마스크와 다른 물체 마스크가 겹쳤다(분할이 낸 물체 전체와 그 부분). 그 장면은 따로 보인 장면으로 세지 않는다
    nested: Vec<(u32, u32)>,
    /// 마스크 생김새와 책상 생김새(Memory::desk) 코사인의 합 · 수 · DESK_COS 이상이던 수
    desk_sum: f32,
    desk_n: u32,
    desk_hi: u32,
    /// 병합 검사가 필요함: 점 · 상태 · 사진 벡터 · 위치 · 이름이 바뀐 물체. 병합 단계는 이 물체와 그 이웃만 본다
    mdirty: bool,
    /// 굳은 칸(여러 관측이 지지한 굵은 칸): 처음 쓸 때 만들고 점이 바뀌면 비운다
    solid: std::sync::OnceLock<FastSet<u64>>,
    /// 날 점 칸이 축마다 어느 번호에 몇 개인지: 처음 쓸 때 만들고, 관측이 더한 칸은 이어 세고, 다른 까닭으로 칸이 바뀌면 비운다
    span: std::sync::OnceLock<Span>,
    /// 생김새 기록(시점마다 하나, 최대 GALLERY_MAX): 등뼈 프로토타입 + 같은 때의 SigLIP2 벡터 + 본 방향. 병합 · 옮겨짐 잇기의 생김새
    pub gallery: Vec<Rec>,
    /// 중심 칸(Memory::centers 의 키)
    gcell: (i32, i32, i32),
    /// 이 물체를 본 시점(방향이 서로 다른 것, 최대 SHAPE_VIEWS 개): 완성 모양의 빈 곳 채점에
    pub views: Vec<ObjView>,
    /// 완성 모양(뒷면 · 가려진 면까지 채운 점과 부피). 점이 크게 늘면 다시 완성
    pub shape: Option<Shape>,
    /// 마지막으로 완성을 맡길 때의 칸 수(0 = 아직) · 점 꼭대기 높이(m)
    pub shape_asked: usize,
    pub shape_top: f32,
    /// 완성 모양 판 번호(바뀔 때마다 +1, 뷰어가 파일을 다시 받음) · 파일로 쓴 판
    pub shape_stamp: u32,
    pub shape_saved: u32,
    /// 메시 파일을 쓴 모양 판(shape_stamp) · 메시 판 번호(쓸 때마다 +1, 뷰어가 다시 받음)
    pub mesh_saved: u32,
    pub mesh_ver: u32,
    /// 메시 이력(앞 판의 면 종류 · 면 위 점): 다음 판이 앞 종류를 이어 가고 앞 판과의 바뀜을 잼. 짜기는 기록 줄에서
    pub mesh_hist: std::sync::Arc<std::sync::Mutex<infer::mesh::Hist>>,
    /// 지난 실행 기억에서 읽어 온 물체: 다시 볼 때까지 확인 전(unconfirmed). 사진 · 모양 · 메시 파일은 새로 낼 때까지 옛 것(view.json 항목)을 그대로 씀
    pub restored: Option<std::sync::Arc<serde_json::Value>>,
    /// 최근 마스크들(칸 · 생김새, 최대 [`crate::cut::MARK_MAX`]): 두 물체가 한 기록이 됐는지 봄. 움직인 물체에는 두지 않는다
    marks: Vec<crate::cut::Mark>,
    /// 지난 검사 뒤 마스크가 더해짐
    marked: bool,
}

impl Obj {
    /// 지금 이름과 몫([`crate::embed::name`])
    pub fn name(&self) -> Option<(String, f32)> {
        crate::embed::name(self.id, &self.extent, self.pos[2] + 0.5 * self.extent[2])
    }
    /// 장면 stamp(분할 장면 seg)에 카메라 cam 에서 자리 c · 크기 ext 로 처음 본 빈 물체
    fn new(id: u32, c: V3, ext: V3, stamp: f64, seg: u32, cam: Option<V3>) -> Obj {
        Obj {
            id, score: 0.0, n_obs: 0, first_pos: c, pos: c,
            extent: ext, last_seen: stamp, first_t: stamp, held_seq: 0, absent: 0.0, absent_cam: None, absent_spread: false, void: FastSet::default(), around: FastSet::default(), nudge_t: f64::NEG_INFINITY, peak: 0, past: 0, present_cam: cam, absent_run: 0, covered_t: f64::NEG_INFINITY, cover_from: f64::NEG_INFINITY, off_t: 0.0, vis_free: 0, vis_hit: 0, hit_cam: None, state: "seen", moved_from: None, moved_by: "", moving: None, known: [0.0; 3], pose: HERE, body: None, pose_ver: 0, pose_t: 0.0, pose_by: 0, remade: 0, frame: id, ctr: [0.0; 3], size: [0.0; 3], pose_saved: 0, shape_pose: HERE, carry: None, carry0: None, settle: None, foot: None, free: FastMap::default(), free_cam: None, cells: Default::default(), support: FastMap::default(),
            crop: None, crop_area: 0, crop_ver: 0, dirty: true, stamp: 0, n_pts: 0, crop_saved: 0, cells_saved: 0, saved_t: 0.0, last_seg: seg, segs: vec![], nested: vec![], desk_sum: 0.0, desk_n: 0, desk_hi: 0,
            mdirty: true, solid: Default::default(), span: Default::default(), gallery: vec![], gcell: gcell(&c), look_seg: 0, seen_c: c, seen_t: stamp,
            views: vec![], shape: None, shape_asked: 0, shape_top: 0.0, shape_stamp: 0, shape_saved: 0, mesh_saved: 0, mesh_ver: 0, mesh_hist: Default::default(), restored: None,
            marks: vec![], marked: false,
        }
    }

    /// 물체 틀의 이름표: 같으면 옛 자세를 지금 몸에 쓸 수 있다
    pub fn mold(&self) -> (u32, u32) {
        (self.frame, self.remade)
    }
    /// 책상 위에 없음: 사라짐(gone) 또는 사람이 들고 감(carried). 짝짓기 · 병합 · 빈 자리 판정 · 잡기 후보에서 빠진다
    pub fn off_desk(&self) -> bool {
        self.state == "gone" || self.state == "carried"
    }
    /// 굳은 칸 문턱(refresh 가 보여 주는 점과 같은 문턱): 가장자리 번짐 · 한두 장면 오검출 칸을 뺀 물체 몸통
    fn solid_thr(&self) -> u32 {
        if self.n_obs < 3 { 1 } else { (0.15 * self.n_obs as f64).ceil().clamp(2.0, 10.0) as u32 }
    }
    fn solid(&self) -> &FastSet<u64> {
        self.solid.get_or_init(|| {
            let t = self.solid_thr();
            self.support.iter().filter(|(_, n)| **n >= t).map(|(k, _)| *k).collect()
        })
    }
    /// 점 · 관측 수가 바뀜: 캐시를 비우고 병합 검사 대상으로
    fn changed(&mut self) {
        self.solid = std::sync::OnceLock::new();
        self.span = std::sync::OnceLock::new();
        self.mdirty = true;
    }
    fn span(&self) -> &Span {
        self.span.get_or_init(|| {
            let mut s = Span::default();
            self.cells.keys().for_each(|k| s.add(*k));
            s
        })
    }
}

/// 굵은 칸 → 그 칸을 지지하는 물체 id. 값 하나 = id 하나(위 비트 0) 또는 여러 id 목록 자리(위 비트 1):
/// 칸 대부분은 물체 하나만 지지하므로 목록 할당 없이 u32 하나. 표는 칸 좌표 아래 비트로 64 개로 나눔:
/// 표가 두 배로 커질 때 옮기는 칸이 1/64 라 관측 한 번이 오래 멈추지 않는다(한 표일 때 물체 1,000 개에서 최대 8 ms)
#[derive(Clone)]
struct KeyIndex {
    one: Vec<FastMap<u64, u32>>,
    many: Vec<Vec<u32>>,
    free: Vec<u32>,
}

const MANY: u32 = 1 << 31;

/// 칸 키 → 표 번호(x · y · z 아래 2 비트씩)
#[inline]
fn shard(k: u64) -> usize {
    ((k & 3) | ((k >> 21) & 3) << 2 | ((k >> 42) & 3) << 4) as usize
}

impl Default for KeyIndex {
    fn default() -> Self {
        KeyIndex { one: (0..64).map(|_| FastMap::default()).collect(), many: vec![], free: vec![] }
    }
}

impl KeyIndex {
    /// id 가 아직 이 칸에 없을 때만 부른다
    fn add(&mut self, k: u64, id: u32) {
        use std::collections::hash_map::Entry;
        match self.one[shard(k)].entry(k) {
            Entry::Vacant(e) => {
                e.insert(id);
            }
            Entry::Occupied(mut e) => {
                let v = *e.get();
                if v & MANY != 0 {
                    self.many[(v & !MANY) as usize].push(id);
                } else {
                    let l = vec![v, id];
                    let s = match self.free.pop() {
                        Some(s) => {
                            self.many[s as usize] = l;
                            s
                        }
                        None => {
                            self.many.push(l);
                            (self.many.len() - 1) as u32
                        }
                    };
                    e.insert(s | MANY);
                }
            }
        }
    }
    fn remove(&mut self, k: u64, id: u32) {
        let Some(v) = self.one[shard(k)].get_mut(&k) else { return };
        if *v & MANY == 0 {
            if *v == id {
                self.one[shard(k)].remove(&k);
            }
            return;
        }
        let s = (*v & !MANY) as usize;
        let l = &mut self.many[s];
        if let Some(p) = l.iter().position(|&x| x == id) {
            l.swap_remove(p);
        }
        if l.len() == 1 {
            *v = l[0];
            l.clear();
            self.free.push(s as u32);
        }
    }
    #[inline]
    fn each(&self, k: u64, mut f: impl FnMut(u32)) {
        if let Some(&v) = self.one[shard(k)].get(&k) {
            if v & MANY == 0 {
                f(v)
            } else {
                self.many[(v & !MANY) as usize].iter().for_each(|&x| f(x))
            }
        }
    }
}

/// 중심 칸 한 변(m)
const CG: f64 = 0.5;
fn gcell(p: &V3) -> (i32, i32, i32) {
    ((p[0] / CG).floor() as i32, (p[1] / CG).floor() as i32, (p[2] / CG).floor() as i32)
}

/// 중심 0.5 m 칸 → 그 칸에 중심이 있는 물체 id
#[derive(Clone, Default)]
struct CenterGrid(FastMap<(i32, i32, i32), Vec<u32>>);

impl CenterGrid {
    fn add(&mut self, c: (i32, i32, i32), id: u32) {
        self.0.entry(c).or_default().push(id);
    }
    fn remove(&mut self, c: (i32, i32, i32), id: u32) {
        if let Some(v) = self.0.get_mut(&c) {
            if let Some(p) = v.iter().position(|&x| x == id) {
                v.swap_remove(p);
            }
            if v.is_empty() {
                self.0.remove(&c);
            }
        }
    }
    /// 중심이 p 에서 r 안일 수 있는 물체(칸 단위로 넉넉하게). 볼 칸이 칸 표보다 많으면 표를 통째로
    fn near(&self, p: &V3, r: f64, mut f: impl FnMut(u32)) {
        let lo = [0, 1, 2].map(|k| ((p[k] - r) / CG).floor() as i64);
        let hi = [0, 1, 2].map(|k| ((p[k] + r) / CG).floor() as i64);
        let n: i64 = (0..3).map(|k| hi[k] - lo[k] + 1).product();
        if n as usize > self.0.len() {
            for (c, v) in &self.0 {
                if (0..3).all(|k| { let x = [c.0, c.1, c.2][k] as i64; lo[k] <= x && x <= hi[k] }) {
                    v.iter().for_each(|&id| f(id));
                }
            }
            return;
        }
        for x in lo[0]..=hi[0] {
            for y in lo[1]..=hi[1] {
                for z in lo[2]..=hi[2] {
                    if let Some(v) = self.0.get(&(x as i32, y as i32, z as i32)) {
                        v.iter().for_each(|&id| f(id));
                    }
                }
            }
        }
    }
}

#[derive(Clone)]
pub struct Memory {
    pub objs: Vec<Obj>,
    pub next: u32, // 다음 물체 id(다시 쌓을 때 이어서 써 뷰어가 옛 물체 파일과 헷갈리지 않게)
    pub vox: f64,
    pub sup: f64,
    pub merged: u32, // 병합 후처리로 합친 수(누적)
    pub n_seg: u32, // 분할을 돌린 장면 수(분할을 건너뛴 장면은 세지 않음)
    /// 굵은 칸 → 그 칸을 지지하는 물체(관측 · 병합이 겹치는 물체를 칸 수만큼만 찾아 셈)
    index: KeyIndex,
    /// 중심 칸 → 물체(중심 거리 규칙의 후보)
    centers: CenterGrid,
    /// 물체 id → objs 자리
    at: FastMap<u32, u32>,
    /// 바닥(책상) 칸(BARE_CELL, 가로) → 그 칸을 처음 맨바닥으로 본 장면(n_seg): 새 물체가 전에 비어 있던 자리에 나타났는지(옮겨짐 잇기)
    bare: FastMap<(i32, i32), u32>,
    /// 빠른 사라짐(옛 자리가 센서 깊이로 한두 장 비고, 다른 자리에 생김새가 맞는 새 물체가 있어 바로 gone 으로 둔 물체 id): 잇기에서 관측을 더 기다리지 않음
    fast_gone: FastSet<u32>,
    /// 마지막 장면의 책상 높이(세계 z)
    floor: f64,
    /// 물체가 떠난 자리(시각, 중심, 크기): 옮겨짐 잇기의 옛 자리 · 집게가 쥐어 든 자리. 그 뒤 그 자리에 처음 보인 납작한 조각은 드러난 받침 면([`exposed_support`])
    vacated: Vec<(f64, V3, V3)>,
    /// 지금 처리하는 장면의 시각(자세가 바뀐 때)
    pub clock: f64,
    /// 놓은 물체를 본 자리에 맞춘 일이 있었나(뷰어 판을 바로 내게)
    pub settled: bool,
    /// 점의 임자가 바뀐 일(합침 · 옮김 잇기 · 잊음, 일어난 차례): 점 지도 줄이 따른다
    pub owns: Vec<crate::owned::Own>,
    /// 다른 기록에 합쳐지거나 옛 번호를 이어받아 없어진 번호 → 남은 번호([`Memory::survivor`])
    pub joined: std::collections::HashMap<u32, u32>,
    /// 마지막 빈 자리 판정 장면 시각(들고 간 물체의 CARRY_S 재기)
    pub now: f64,
    /// 지금 장면을 팔이 움직이며 찍었나: 이런 장면은 물체가 없다는 증거로 쓰지 않는다
    pub moving: bool,
    /// 침입체 판정의 배경 깊이(가만히 선 카메라, [`crate::Bg`])
    pub intr_bg: Option<crate::Bg>,
    /// 책상 생김새(길이 1): 점이 다 책상 높이인 큰 마스크의 프로토타입을 지수 평균
    pub desk: Option<Vec<f32>>,
    /// 집게가 물체를 쥔 횟수(쥘 때마다 하나씩, Obj::held_seq)
    pub hold_seq: u64,
    /// 납작한 받침에 올라선 짝: (위 id, 받침 id, 가르는 자리)
    stacks: Vec<(u32, u32, crate::cut::Step)>,
    /// 받침과 그 위의 물체를 높이로 가르나: 센서 깊이만. 깊이 모델은 장마다 높이가 1–2 cm 씩 달라 받침의 윗면이 한 높이로 모이지 않는다
    pub steps: bool,
}

impl Memory {
    pub fn new(vox: f64, sup: f64) -> Memory {
        Memory { objs: vec![], next: 0, moving: false, vox, sup, merged: 0, n_seg: 0, index: KeyIndex::default(), centers: CenterGrid::default(), at: FastMap::default(), bare: FastMap::default(), fast_gone: FastSet::default(), floor: 0.0, vacated: vec![], clock: 0.0, settled: false, owns: vec![], joined: Default::default(), now: 0.0, intr_bg: None, desk: None, hold_seq: 0, stacks: vec![], steps: true }
    }

    /// objs 자리가 바뀐 뒤(지우기) id → 자리 표를 다시
    fn reseat(&mut self) {
        self.at.clear();
        for (i, o) in self.objs.iter().enumerate() {
            self.at.insert(o.id, i as u32);
        }
    }

    /// 칸 색인 · 중심 칸 · 자리 표를 처음부터(물체 id 가 바뀐 뒤)
    fn reindex(&mut self) {
        let Memory { objs, index, centers, .. } = self;
        *index = KeyIndex::default();
        *centers = CenterGrid::default();
        for o in objs.iter_mut() {
            for k in o.support.keys() {
                index.add(*k, o.id);
            }
            o.gcell = gcell(&o.pos);
            centers.add(o.gcell, o.id);
        }
        self.reseat();
    }

    /// 관측 칸과 겹친 물체 → 겹친 칸 수: 칸 색인으로 관측 칸 수만큼만 찾음
    fn overlaps(&self, keys: &FastSet<u64>) -> FastMap<u32, u32> {
        let mut cnt: FastMap<u32, u32> = FastMap::default();
        for k in keys {
            self.index.each(*k, |id| *cnt.entry(id).or_insert(0) += 1);
        }
        cnt
    }

    /// 굵은 칸들(겹침 없음)과 겹친 물체와 겹친 칸 수(사라짐 · 쥔 물체는 빼고)
    pub fn owners(&self, keys: &[u64]) -> Vec<(u32, u32)> {
        let mut cnt: Vec<(u32, u32)> = vec![];
        for k in keys {
            self.index.each(*k, |id| match cnt.iter_mut().find(|c| c.0 == id) {
                Some(c) => c.1 += 1,
                None => cnt.push((id, 1)),
            });
        }
        cnt.retain(|(id, _)| self.at.get(id).is_some_and(|&i| !self.objs[i as usize].off_desk() && self.objs[i as usize].carry.is_none()));
        cnt
    }

    /// 물체 i 의 중심이 바뀜: 중심 칸 옮김
    fn moved(&mut self, i: usize) {
        let o = &mut self.objs[i];
        let c = gcell(&o.pos);
        if c != o.gcell {
            self.centers.remove(o.gcell, o.id);
            o.gcell = c;
            self.centers.add(c, o.id);
        }
    }

    /// 이 검출이 어느 기록의 것일 수 있나: 면이 닿는 기록마다 (자리, 증거). `beside`(기록 id) = 이 장면에서 그 기록을 이미 받은 다른 검출과
    /// 마스크가 겹친 몫(작은 쪽 화소 가운데 큰 쪽 안, [`mask_share`])
    fn attach_evidence(&self, d: &Det, beside: &dyn Fn(u32) -> Option<(u32, u32)>) -> Vec<(usize, crate::same::AttachEv)> {
        let tol = SURF_TOL.0 + SURF_TOL.1 * d.dist;
        // 허용 거리 안의 칸(가운데까지 tol + 칸 반)
        let m = (tol / self.sup).ceil() as i64;
        let lim = (tol / self.sup + 0.5).powi(2);
        let mut near: Vec<[i64; 3]> = (-m..=m).flat_map(|x| (-m..=m).flat_map(move |y| (-m..=m).map(move |z| [x, y, z]))).filter(|d| ((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) as f64) <= lim).collect();
        near.sort_by_key(|d| d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        let q = d.look.and_then(|l| Some(Rec { proto: l.proto.clone()?, sig: l.sig.clone(), dir: [0.0; 3], jaw: l.jaw, px: l.px, z: Default::default() }));
        // 기록마다 (그 면에 놓인 점의 수, 이 검출이 덮은 면 칸 수): 칸 색인으로 모든 점 · 모든 칸을 셈. 점이 닿는 기록은 점이 든 칸이 정하므로 칸마다 한 번
        let mut in_cell: FastMap<u64, u32> = FastMap::default();
        d.pts.iter().for_each(|p| *in_cell.entry(key(&p.0, self.sup)).or_insert(0) += 1);
        let mut hits: FastMap<u32, (u32, u32)> = FastMap::default();
        let mut on: Vec<u32> = vec![];
        let mut seen: FastSet<u64> = FastSet::default();
        for (&k, &n) in &in_cell {
            on.clear();
            for q in near.iter().map(|d| nbr(k, *d)) {
                let fresh = seen.insert(q);
                self.index.each(q, |id| {
                    if !on.contains(&id) {
                        on.push(id);
                    }
                    hits.entry(id).or_insert((0, 0)).1 += fresh as u32;
                });
            }
            on.iter().for_each(|id| hits.get_mut(id).unwrap().0 += n);
        }
        let mut hits: Vec<(usize, (u32, u32))> = hits.into_iter().map(|(id, n)| (self.at[&id] as usize, n)).collect();
        hits.sort_unstable();
        let mut out = vec![];
        for (i, (hit, cover)) in hits {
            let o = &self.objs[i];
            if o.off_desk() || o.carry.is_some() {
                continue;
            }
            // 집게가 건드렸거나 막 놓은 물체는 그 자리에 없을 수 있다: 거기 보이는 것이 닮지 않았으면 다른 물체다(실물: 끌어간 테이프의 옛 자리에 보인 치약을
            // 테이프로 쳐서 지도가 옛 자리를 계속 '봤다'고 했다)
            if o.settle.is_some() && d.look.and_then(|l| l.proto.as_deref()).and_then(|p| gallery_cos(o, p)).is_some_and(|c| c < TOUCH_SAME) {
                continue;
            }
            // 가장 잘 맞는 저장된 시점(둘 중 하나라도 생김새가 없으면 그 증거는 없음)
            let look = q.as_ref().and_then(|q| {
                o.gallery.iter().filter_map(|r| {
                    let d = crate::same::log_odds(0, r.z(0)?, q.z(0)?);
                    Some([d, r.z(1).zip(q.z(1)).map_or(d, |(x, y)| crate::same::log_odds(1, x, y))])
                }).max_by(|x, y| (x[0] + x[1]).total_cmp(&(y[0] + y[1])))
            });
            out.push((i, crate::same::AttachEv { hit, n: d.pts.len() as u32, cover, cells: o.support.len() as u32, look, beside: beside(o.id) }));
        }
        out
    }

    /// 한 장면의 검출 가운데 기록마다 그 기록을 받는 검출 하나: 검출마다 제게 가장 맞는 기록을 고르고, 같은 기록을 고른 검출끼리는 로그 확률비가
    /// 가장 큰 것이 받는다. 돌려줌: 검출마다 받은 기록 id. 나머지 검출은 [`Memory::record_of`] 로 넣는다(그 물체의 조각 · 다른 기록 · 새 물체)
    pub fn assign(&self, dets: &[Option<Det>]) -> Vec<Option<u32>> {
        let best: Vec<Option<(u32, f64)>> = common::rt::each(dets.len(), 1, |i| self.best_record(dets[i].as_ref()?, &|_| None));
        (0..dets.len()).map(|j| {
            let (id, s) = best[j]?;
            let first = (0..dets.len()).filter(|&e| best[e].is_some_and(|b| b.0 == id)).max_by(|&a, &b| best[a].unwrap().1.total_cmp(&best[b].unwrap().1).then(b.cmp(&a)));
            (first == Some(j) && s > 0.0).then_some(id)
        }).collect()
    }

    /// 로그 확률비가 가장 크고 0 을 넘는 기록과 그 값
    fn best_record(&self, d: &Det, beside: &dyn Fn(u32) -> Option<(u32, u32)>) -> Option<(u32, f64)> {
        self.attach_evidence(d, beside).into_iter().map(|(i, e)| (self.objs[i].id, crate::same::attach(&e))).filter(|x| x.1 > 0.0).max_by(|x, y| x.1.total_cmp(&y.1))
    }

    /// 검출 하나의 기록: 로그 확률비가 가장 크고 0 을 넘는 것(없으면 새 물체)
    pub fn record_of(&self, d: &Det, beside: &dyn Fn(u32) -> Option<(u32, u32)>) -> Option<u32> {
        self.best_record(d, beside).map(|x| x.0)
    }

    /// 검출 하나를 제 기록을 찾아 더함: 이 장면에 먼저 넣은 검출들과는 마스크가 겹치지 않는 것으로 봄. 반환: 물체 번호
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub fn update(&mut self, score: f32, pts: &[(V3, [u8; 3])], dist: f32, stamp: f64,
                  crop_area: u32, crop: impl FnOnce() -> Crop, cam: Option<V3>, look: Option<&crate::ident::Look>) -> u32 {
        let obs = Obs::new(pts, self.sup);
        let to = self.record_of(&Det { pts, dist: dist as f64, look }, &|id| (self.objs[self.at[&id] as usize].segs.last() == Some(&self.n_seg)).then_some((0, crate::same::SHARE_N)));
        self.update_obs(to, score, pts, &obs, dist, stamp, crop_area, crop, cam, look)
    }

    /// 앞서 받은 번호의 물체가 지금 지닌 번호: 그 사이 다른 물체에 합쳐졌거나 옛 번호를 이어받았으면 그 번호
    pub fn id_now(&self, mut id: u32) -> u32 {
        while let Some(&n) = self.joined.get(&id).filter(|_| !self.at.contains_key(&id)) {
            id = n;
        }
        id
    }

    /// 한 관측(마스크 안 세계 점·색, 카메라 거리)을 기록 `to`(없으면 새 물체)에 더한다. 사진(crop)은 넓이(crop_area)가 지금 사진보다 클 때만 만든다. 반환: 물체 번호
    #[allow(clippy::too_many_arguments)]
    pub fn update_obs(&mut self, to: Option<u32>, score: f32, pts: &[(V3, [u8; 3])], obs: &Obs, dist: f32, stamp: f64,
                      crop_area: u32, crop: impl FnOnce() -> Crop, cam: Option<V3>, look: Option<&crate::ident::Look>) -> u32 {
        let Obs { c, ext, keys: ckeys } = obs;
        let (c, ext) = (*c, *ext);
        let cnt = self.overlaps(ckeys);
        // 장면 처음에 고른 기록이 앞 검출 때 다른 기록에 합쳐졌을 수 있다
        let i = match to.and_then(|id| self.at.get(&self.id_now(id))).map(|&i| i as usize) {
            Some(i) => i,
            None => {
                let id = self.next;
                let g = gcell(&c);
                self.objs.push(Obj::new(id, c, ext, stamp, self.n_seg, cam));
                self.centers.add(g, id);
                self.at.insert(id, (self.objs.len() - 1) as u32);
                self.next += 1;
                self.objs.len() - 1
            }
        };
        // 확인용(PAM_PAIRDBG): 이 관측의 SigLIP2-g 벡터가 붙는 물체 기록 · 30 cm 안 다른 물체 기록과 닮은 정도(같은 물체 · 다른 물체 문턱 재기)
        if std::env::var_os("PAM_PAIRDBG").is_some()
            && let Some(sg) = look.and_then(|l| l.sig.as_deref())
        {
            let best = |o: &Obj| o.gallery.iter().filter_map(|r| r.sig.as_deref()).map(|r| crate::ident::dot(r, sg)).fold(f32::NAN, f32::max);
            let own = best(&self.objs[i]);
            let others: Vec<String> = self.objs.iter().filter(|o| o.id != self.objs[i].id && crate::geom::norm(&crate::geom::sub(&o.pos, &c)) < 0.3).map(|o| (o.id, best(o))).filter(|x| x.1.is_finite()).map(|(id, v)| format!("#{id} {v:.3}")).collect();
            if own.is_finite() || !others.is_empty() {
                common::info!("sigdbg #{} {:?} 자기 {own:.3} | {}", self.objs[i].id, c.map(|x| (x * 1000.0).round()), others.join(" "));
            }
        }
        // 옮긴 적 있는 물체: 몸을 본 면에 맞춘 뒤, 같은 면이거나 몸에 없던 면의 점만 더한다. 맞지 않으면 자세를 모르는 것이라 더하지 않음
        let mut new: Option<Vec<(V3, [u8; 3])>> = None;
        if self.objs[i].held_seq > 0 && self.objs[i].settle.is_none() && self.objs[i].carry.is_none() && self.objs[i].body.is_some() {
            let o = &self.objs[i];
            let body: Vec<V3> = o.body.iter().flat_map(|b| b.cells.values()).filter(|v| v.n > 0).map(|v| apply(&o.pose, &mean(v))).collect();
            let j = crate::align::join(&body, &pts.iter().map(|p| p.0).collect::<Vec<_>>(), self.vox).ok();
            if let Some(j) = j.as_ref().filter(|j| j.moved) {
                let to = compose(&(j.r, j.t), &o.pose);
                self.place(i, to);
            }
            new = Some(j.map_or(vec![], |j| pts.iter().zip(&j.add).filter(|x| *x.1).map(|x| *x.0).collect()));
        }
        let pts: &[(V3, [u8; 3])] = new.as_deref().unwrap_or(pts);
        let fresh_keys: Option<FastSet<u64>> = new.as_ref().map(|n| n.iter().map(|p| key(&p.0, self.sup)).collect());
        let ckeys = fresh_keys.as_ref().unwrap_or(ckeys);
        let (ns, vox, sup) = (self.n_seg, self.vox, self.sup);
        let Memory { objs, index, .. } = self;
        let o = &mut objs[i];
        let oid = o.id;
        // 날 점 칸 범위 · 수([`Span`])는 새 칸만 더해 이어 씀
        let mut span = o.span.take();
        for k in ckeys {
            match o.support.entry(*k) {
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(1);
                    index.add(*k, oid);
                }
                std::collections::hash_map::Entry::Occupied(mut e) => *e.get_mut() += 1,
            }
        }
        // 바로 앞 점과 같은 칸이면 표를 다시 찾지 않고 그 칸에 더함
        let mut cur: Option<(u64, &mut OV)> = None;
        for (p, col) in pts {
            let k = key(p, vox);
            if !matches!(&cur, Some((ck, _)) if *ck == k) {
                cur = Some((k, std::sync::Arc::make_mut(&mut o.cells).entry(k).or_insert_with(|| {
                    if let Some(s) = &mut span {
                        s.add(k);
                    }
                    OV { sum: [0.0; 3], n: 0, col: *col, best: f32::MAX }
                })));
            }
            let e = &mut *cur.as_mut().unwrap().1;
            e.sum[0] += p[0] as f32;
            e.sum[1] += p[1] as f32;
            e.sum[2] += p[2] as f32;
            e.n += 1;
            if dist < e.best {
                e.best = dist;
                e.col = *col;
            }
        }
        // 움직인 적 있는 물체: 몸에도 물체 틀로 더함(맞추기를 기다리는 동안은 자세가 확인되지 않아 세계 칸에만)
        if o.settle.is_none()
            && let Some(b) = &mut o.body
        {
            let inv = inverse(&o.pose);
            let cells = std::sync::Arc::make_mut(&mut b.cells);
            let mut coarse: FastSet<u64> = FastSet::default();
            for (p, col) in pts {
                let q = apply(&inv, p);
                coarse.insert(key(&q, sup));
                put_cell(cells, key(&q, vox), &OV { sum: q.map(|x| x as f32), n: 1, col: *col, best: dist });
            }
            for k in coarse {
                *b.support.entry(k).or_insert(0) += 1;
            }
        }
        o.n_obs += 1;
        o.score = o.score.max(score);
        o.last_seen = stamp;
        (o.seen_c, o.seen_t) = (c, stamp);
        o.last_seg = ns;
        if look.and_then(|l| l.proto.as_deref()).is_none_or(|p| gallery_cos(o, p).is_none_or(|c| c >= LOOK_SAME_COS)) {
            o.look_seg = ns;
        }
        if o.segs.last() != Some(&ns) {
            o.segs.push(ns);
        }
        (o.absent, o.absent_cam, o.absent_spread, o.absent_run) = (0.0, None, false, 0);
        (o.void, o.around) = Default::default();
        if cam.is_some() {
            o.present_cam = cam;
        }
        o.state = "seen";
        o.restored = None;
        o.dirty = true;
        o.changed();
        if let Some(s) = span {
            let _ = o.span.set(s);
        }
        // 마스크 남기기: 한 기록이 된 두 물체를 가르는 증거([`crate::cut`])
        if o.body.is_none() {
            let dir = cam.map_or([0.0; 3], |cp| view_dir(&cp, &c));
            let rec = look.and_then(|l| Some(Rec { proto: l.proto.clone()?, sig: l.sig.clone(), dir, jaw: l.jaw, px: l.px, z: Default::default() }));
            add_marks(o, vec![crate::cut::Mark::new(ns, pts, rec)]);
        } else {
            o.marks.clear();
        }
        // 생김새 기록: 집게가 많이 가리지 않은 넉넉한 마스크이고, 지금 기록들과 다른 시점(모든 코사인 < GALLERY_NEW_COS)일 때만.
        // 기록이 하나도 없으면 작은 마스크라도 하나는 둔다(작게만 보인 물체 · 조각도 옮김 잇기 · 병합에 생김새가 있게; 나중에 나은 기록이 바꿈)
        if let Some(l) = look
            && let Some(p) = &l.proto
            && l.jaw < crate::ident::JAW_MAX
            && (l.px >= GALLERY_MIN_PX || o.gallery.is_empty())
        {
            let dir = cam.map_or([0.0; 3], |cp| view_dir(&cp, &c));
            add_recs(&mut o.gallery, vec![Rec { proto: p.clone(), sig: l.sig.clone(), dir, jaw: l.jaw, px: l.px, z: Default::default() }]);
        }
        // 이름 · 검색 벡터(`--embed radio`): 집게가 많이 가리지 않은 마스크마다 그 SigLIP2-g 벡터를 화소 수 무게로 물체 평균에
        if let Some(l) = look
            && let Some(v) = &l.sig
            && l.jaw < crate::ident::JAW_MAX
        {
            crate::embed::add(o.id, v, l.px as f32 * (1.0 - l.jaw));
        }
        let first = o.n_obs <= 2;
        if first {
            o.pos = c;
            o.extent = ext;
        }
        // 사진: 가장 크게 본 것
        if o.crop.is_none() || crop_area > o.crop_area {
            o.crop_area = crop_area;
            o.crop = Some(crop());
            o.crop_ver += 1;
        }
        if first {
            self.moved(i);
        }
        let i = self.merge_at_obs(i, &cnt, ckeys.len());
        self.objs[i].id
    }

    /// 관측 때 바로 합치기: 이 관측이 다른 물체와도 크게 겹치면(관측 칸의 25 % 이상 = find 가 같은 물체로 보는 겹침) 같은 물체를
    /// 둘로 잡았다는 직접 증거 — 주기 병합과 같은 규칙([`same_thing`])을 그 자리에서 보고 맞으면 합친다. 반환: 관측이 든 물체의 자리
    fn merge_at_obs(&mut self, mut i: usize, cnt: &FastMap<u32, u32>, nkeys: usize) -> usize {
        let me = self.objs[i].id;
        let mut cand: Vec<usize> = cnt.iter().filter(|&(&id, &n)| id != me && n as usize * 4 >= nkeys).map(|(id, _)| self.at[id] as usize).collect();
        if cand.is_empty() {
            return i;
        }
        cand.sort_unstable();
        let ids: Vec<u32> = cand.iter().map(|&j| self.objs[j].id).collect();
        for jid in ids {
            let Some(&j) = self.at.get(&jid) else { continue };
            let j = j as usize;
            if j == i {
                continue;
            }
            let (a, b) = (&self.objs[i], &self.objs[j]);
            if !near_enough(a, b) {
                continue;
            }
            if self.stacked(a.id, b.id) || !same_thing(a, b, self.vox) {
                continue;
            }
            common::info!("merge(obs): #{}({} 회) + #{}({} 회) 칸 {} · {}, 생김새 {}", a.id, a.n_obs, b.id, b.n_obs, a.support.len(), b.support.len(),
                look_cos(a, b).map_or("-".into(), |c| format!("{c:.2}")));
            let (lo, hi) = (i.min(j), i.max(j));
            let (keep, drop) = if keeps_id(&self.objs[lo], &self.objs[hi]) { (lo, hi) } else { (hi, lo) };
            self.absorb(keep, drop);
            self.objs.remove(drop);
            self.reseat();
            self.merged += 1;
            i = if drop < keep { keep - 1 } else { keep };
        }
        i
    }

    /// 잠깐 잡혔다 사라진 검출 지우기: 두 번 이하로 보였고 3 초 넘게 다시 안 보인 물체(한두 장면의 잘못된 검출이 화면을 어지럽힘)
    /// 다시 쌓은 물체에 옛 물체의 id 를 물려준다(크기 절반 + 15 cm 안에서 가장 가까운 것, 한 번씩만).
    /// 뷰어는 같은 물체를 계속 같은 것으로 보고(선택 유지), 사진이 그대로면 PNG 세 장을 다시 짜지·받지 않는다.
    /// 판 번호(stamp·crop_ver)는 옛 값에서 이어 가 뷰어가 바뀐 파일을 다시 받는다. 짝이 없는 물체는 받은 id 그대로.
    pub fn adopt_ids(&mut self, old: &Memory) -> usize {
        let mut taken = vec![false; old.objs.len()];
        let mut adopted = vec![false; self.objs.len()];
        let mut n = 0;
        for (oi, o) in self.objs.iter_mut().enumerate() {
            let reach = 0.5 * o.extent.iter().cloned().fold(0.0, f64::max) + 0.15;
            let best = old
                .objs
                .iter()
                .enumerate()
                .filter(|(j, _)| !taken[*j])
                .map(|(j, p)| (j, crate::geom::norm(&crate::geom::sub(&p.pos, &o.pos))))
                .filter(|&(_, d)| d < reach)
                .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
            let Some((j, _)) = best else { continue };
            taken[j] = true;
            adopted[oi] = true;
            let p = &old.objs[j];
            o.id = p.id;
            o.stamp = p.stamp;
            // 사진은 실시간에 본 것을 이어받는다: 보관 장면은 마스크 안 컬러만 남아(배경 검정) 그 사진으로 사진 벡터 · 이름을 다시 내면 틀린다
            // (fr1_desk: mouse · teddy bear → glove · pillow). 실시간 사진은 보관 장면을 포함한 모든 장면 가운데 가장 크게 본 것이라 더 작지 않다
            if p.crop.is_some() {
                (o.crop, o.crop_area, o.crop_ver, o.crop_saved) = (p.crop.clone(), p.crop_area, p.crop_ver, p.crop_saved);
            } else {
                (o.crop_ver, o.crop_saved) = (p.crop_ver + 1, p.crop_saved);
            }
            // 완성 모양: 다시 쌓은 물체에 아직 없으면 옛 것을 이어받음(점이 늘면 다시 완성). 판 번호는 이어 감
            if o.shape.is_none() && p.shape.is_some() {
                o.shape = p.shape.clone();
                o.shape_asked = p.shape_asked;
                o.shape_top = p.shape_top;
                o.mdirty = true;
            }
            (o.shape_stamp, o.shape_saved) = (o.shape_stamp.max(p.shape_stamp + 1), p.shape_saved);
            o.mesh_ver = o.mesh_ver.max(p.mesh_ver);
            o.mesh_hist = p.mesh_hist.clone();
            n += 1;
        }
        // 짝이 없어 받은 id 를 그대로 쓴 물체가 다른 물체가 이어받은 id 와 같을 수 있다(중간 상태에서 이어 쌓은 물체는 지난번 번호대):
        // 같은 id 둘은 점 · 사진 파일 하나를 나눠 쓰고 id → 자리 표가 한쪽만 가리킴 → 새 id 를 주고 점 · 사진을 다시 쓰게
        let Memory { objs, next, .. } = self;
        *next = (*next).max(old.next);
        let held: FastSet<u32> = objs.iter().zip(&adopted).filter(|(_, a)| **a).map(|(o, _)| o.id).collect();
        for (o, _) in objs.iter_mut().zip(&adopted).filter(|(o, a)| !**a && held.contains(&o.id)) {
            common::info!("id 겹침: #{} → #{}", o.id, *next);
            o.id = *next;
            *next += 1;
            (o.dirty, o.cells_saved, o.crop_saved) = (true, 0, o.crop_ver.wrapping_add(1));
        }
        self.reindex();
        n
    }

    /// 지난 실행 기억의 물체 하나를 그대로 들인다(재시작 뒤 기억 이어받기): 칸은 저장한 점(물체 점 파일)으로, 굵은 칸은 그 관측 수만큼 굳게.
    /// 읽어 온 물체끼리는 한 장면에 따로 검출된 것으로 적어(장면 RESTORED_SEGS) 다시 합치지 않는다(지난 실행에서 따로 남은 물체).
    /// 새 실행의 장면 번호는 그 뒤부터([`Memory::restored_done`])
    #[allow(clippy::too_many_arguments)]
    pub fn restore(&mut self, id: u32, state: &str, pos: V3, extent: V3, n_obs: u32, score: f32, moved_from: Option<V3>, pts: &[([f32; 3], [u8; 3])], gallery: Vec<Rec>, saved: serde_json::Value) {
        let (seen_before, n_obs) = (n_obs, n_obs.max(WEAK_OBS));
        let mut cells: FastMap<u64, OV> = FastMap::default();
        let mut support: FastMap<u64, u32> = FastMap::default();
        for (p, col) in pts {
            let q = [p[0] as f64, p[1] as f64, p[2] as f64];
            cells.insert(key(&q, self.vox), OV { sum: *p, n: 1, col: *col, best: 0.0 });
            support.insert(key(&q, self.sup), n_obs);
        }
        let g = gcell(&pos);
        let state = if state == "seen" { "seen" } else { "gone" };
        self.objs.push(Obj {
            id, score, n_obs, first_pos: pos, pos, extent, last_seen: 0.0, first_t: 0.0, held_seq: 0, absent: 0.0, absent_cam: None, absent_spread: false, void: FastSet::default(), around: FastSet::default(), nudge_t: f64::NEG_INFINITY, peak: 0, past: seen_before, present_cam: None, absent_run: 0, covered_t: f64::NEG_INFINITY, cover_from: f64::NEG_INFINITY, off_t: 0.0, vis_free: 0, vis_hit: 0, hit_cam: None, state, moved_from, moved_by: "", moving: None, known: [0.0; 3], pose: HERE, body: None, pose_ver: 0, pose_t: 0.0, pose_by: 0, remade: 0, frame: id, ctr: [0.0; 3], size: [0.0; 3], pose_saved: 0, shape_pose: HERE, carry: None, carry0: None, settle: None, foot: None, free: FastMap::default(), free_cam: None, cells: std::sync::Arc::new(cells), support: support.clone(),
            crop: None, crop_area: 0, crop_ver: 0, dirty: true, stamp: 1, n_pts: pts.len(), crop_saved: 0, cells_saved: pts.len(), saved_t: 0.0, last_seg: RESTORED_SEGS[APART_N - 1], segs: RESTORED_SEGS.to_vec(), nested: vec![], desk_sum: 0.0, desk_n: 0, desk_hi: 0,
            mdirty: true, solid: Default::default(), span: Default::default(), gallery, gcell: g, look_seg: RESTORED_SEGS[APART_N - 1], seen_c: pos, seen_t: 0.0,
            views: vec![], shape: None, shape_asked: 0, shape_top: 0.0, shape_stamp: 0, shape_saved: 0, mesh_saved: 0, mesh_ver: 0, mesh_hist: Default::default(), restored: Some(std::sync::Arc::new(saved)), marks: vec![], marked: false,
        });
        for k in support.keys() {
            self.index.add(*k, id);
        }
        self.centers.add(g, id);
        self.at.insert(id, (self.objs.len() - 1) as u32);
        self.next = self.next.max(id + 1);
    }

    /// 맨바닥으로 본 칸(옮겨짐 잇기의 '전에 비어 있던 자리'): 기억 폴더 bare.bin 으로 저장 · 이어받기
    pub fn bare_bytes(&self) -> Vec<u8> {
        let mut c: Vec<&(i32, i32)> = self.bare.keys().collect();
        c.sort();
        c.into_iter().flat_map(|&(x, y)| x.to_le_bytes().into_iter().chain(y.to_le_bytes())).collect()
    }
    pub fn bare_len(&self) -> usize {
        self.bare.len()
    }
    /// 지난 실행에서 맨바닥으로 본 칸: 이 실행의 어느 장면보다 먼저 본 것으로(장면 0)
    pub fn restore_bare(&mut self, b: &[u8]) -> usize {
        for c in b.chunks_exact(8) {
            let x = i32::from_le_bytes(c[0..4].try_into().unwrap());
            let y = i32::from_le_bytes(c[4..8].try_into().unwrap());
            self.bare.entry((x, y)).or_insert(0);
        }
        b.len() / 8
    }

    /// 읽어 온 물체를 다 들인 뒤: 새 실행의 장면 번호를 읽어 온 물체의 장면(RESTORED_SEGS) 뒤부터 센다
    pub fn restored_done(&mut self) {
        self.n_seg = self.n_seg.max(*RESTORED_SEGS.last().unwrap());
    }

    pub fn prune(&mut self, now: f64) -> usize {
        let n0 = self.objs.len();
        // 두 번 이하로 본 물체는 3 초가 지나고 분할한 장면 8 장에서도 안 보였을 때 지움(분할을 건너뛴 장면은 못 본 것으로 세지 않음)
        let ns = self.n_seg;
        // 몇 번 안 보였고 분할 점수도 낮은 물체(책상 모서리 · 뭉개진 조각: 이름을 붙여도 대개 틀림)도 같은 때 지움
        // 이름이 붙은 물체(사진으로 확실한 이름)는 지우지 않음: 몇 번만 본 진짜 물체(로봇 등)를 기억에서 잃지 않게
        // 이름은 늘 붙으므로(가장 닮은 이름) 확실한 이름(몫 NAME_SURE 이상)만 지키고, 아주 작은 조각(굳은 칸 TINY_CELLS 미만)도 몇 번 안 보였으면 지움
        let sure = |o: &Obj| o.name().is_some_and(|n| n.1 >= NAME_SURE);
        let weak = |o: &Obj| {
            o.n_obs <= 2 || (o.n_obs < WEAK_OBS && ((o.score < WEAK_SCORE && (!sure(o) || o.n_obs <= 3)) || o.cells.len() < TINY_CELLS))
        };
        // 시각이 거꾸로 감(스트림을 이어 붓는 pam-arm view: 훑기 뒤 집기 스트림이 0 초부터)도 지난 것으로
        let old = |o: &Obj| now - o.last_seen > 3.0 || now < o.last_seen - 1.0;
        // 헛것([`ghost`]: 카메라가 대개 꿰뚫어 본 조각 · 잠깐 보이고 깎여 사라진 물체)은 언제든 지움
        // 떠난 자리: 기록한 옛 자리 · 쥔 자리 + 지금 사라진(gone · carried) 물체 자리
        let now_t = self.now;
        self.vacated.retain(|v| now_t - v.0 <= VACATE_S);
        let left: Vec<(f64, V3, V3)> = self.vacated.iter().copied().chain(self.objs.iter().filter(|o| o.off_desk()).map(|o| (o.off_t, o.pos, o.extent))).collect();
        let bare_top = |o: &Obj| exposed_support(o, &left);
        let (objs, floor) = (&self.objs, self.floor);
        // 값싼 것부터 보고, 물체끼리 나란히(그릇 바닥 판정은 칸을 다 훑는다)
        let del: Vec<bool> = common::rt::each(objs.len(), 1, |i| {
            let o = &objs[i];
            o.carry.is_none() && (ghost(o) || desk_patch(o, floor) || (old(o) && ns.saturating_sub(o.last_seg) >= 8 && weak(o)) || bare_top(o) || container_floor(o, objs))
        });
        if !del.contains(&true) {
            return 0;
        }
        for (o, _) in self.objs.iter().zip(&del).filter(|(_, d)| **d) {
            if container_floor(o, &self.objs) {
                common::info!("floor: #{} 관측 {} 높이 {:.0} mm 자리 {:?}: 더 높은 물체 안 바닥", o.id, o.n_obs, o.extent[2] * 1000.0, o.pos.map(|x| (x * 1000.0).round()));
            }
            if desk_patch(o, floor) {
                common::info!("desk: #{} 관측 {} 책상 생김새 {:.2} 높이 {:.0} mm 자리 {:?}", o.id, o.n_obs, o.desk_sum / o.desk_n as f32, o.extent[2] * 1000.0, o.pos.map(|x| (x * 1000.0).round()));
            }
            if bare_top(o) && !container_floor(o, &self.objs) {
                common::info!("bare: #{} 떠난 물체 자리에 드러난 받침 면 높이 {:.0} mm 자리 {:?}", o.id, o.extent[2] * 1000.0, o.pos.map(|x| (x * 1000.0).round()));
            }
            if ghost(o) {
                common::info!("ghost: #{} {} 관측 {} 장면 {} 빈 {} 닿음 {} 자리 {:?}", o.id, o.state, o.n_obs, o.segs.len(), o.vis_free, o.vis_hit, o.pos.map(|x| (x * 1000.0).round()));
            }
            // 책상 · 받침 면 조각이었으면 점은 점 지도로 돌아가고, 헛것 · 스친 것이면 버린다
            let back = (container_floor(o, &self.objs) || desk_patch(o, floor) || bare_top(o)).then_some(o.pose);
            self.owns.push(crate::owned::Own::Forget { id: o.id, back });
            for k in o.support.keys() {
                self.index.remove(*k, o.id);
            }
            self.centers.remove(o.gcell, o.id);
        }
        let mut it = del.iter();
        self.objs.retain(|_| !*it.next().unwrap());
        self.reseat();
        n0 - self.objs.len()
    }

    /// 닫는 턱이 물체를 앉힌 만큼 물체를 돌리고 옮김([`crate::link::seat`]): (돈 각 도, 옮긴 거리 m)
    pub fn seat(&mut self, id: u32, link: &(crate::geom::M3, V3)) -> Option<(f64, f64)> {
        let i = *self.at.get(&id)? as usize;
        let o = &self.objs[i];
        let mut pts: Vec<(V3, f64)> = o.cells.values().filter(|v| v.n > 0).map(|v| (mean(v), v.n as f64)).collect();
        if let Some(s) = o.shape.as_ref().filter(|s| s.filled) {
            let w = pts.iter().map(|p| p.1).sum::<f64>() / pts.len().max(1) as f64;
            pts.extend(s.pts.iter().map(|p| (p.map(|x| x as f64), w)));
        }
        let t = crate::link::seat(link, &pts)?;
        let (from, to) = (o.pos, compose(&t, &o.pose));
        self.place(i, to);
        Some((t.0[1][0].atan2(t.0[0][0]).to_degrees(), crate::geom::norm(&crate::geom::sub(&self.objs[i].pos, &from))))
    }

    /// 집게가 물체 id 를 쥠: 상태 held, 물체 틀 자세 pose(지금 기억한 점이 이 자세에 있다고 봄). 쥔 동안 관측 · 빈 자리 · 병합 · 지우기에서 빠진다
    pub fn hold(&mut self, id: u32, pose: (crate::geom::M3, V3)) -> bool {
        let Some(&i) = self.at.get(&id) else { return false };
        let i = i as usize;
        // 맞추지 못한 채 다시 쥠: 그동안 본 것은 어긋난 자리에 쌓인 것이라 버리고 몸 그대로
        if self.objs[i].settle.take().is_some() {
            let at = self.objs[i].pose;
            self.place(i, at);
        }
        self.own_frame(i);
        self.hold_seq += 1;
        let seq = self.hold_seq;
        let o = &mut self.objs[i];
        self.vacated.push((self.now, o.pos, o.extent));
        o.state = "held";
        o.held_seq = seq;
        o.pose_by = 0;
        o.carry = Some(pose);
        o.carry0 = Some(Box::new(Grip0 { at: o.pose, pos: o.pos, gap: None, start: o.pose, link: (pose, o.pose) }));
        (o.absent, o.absent_cam, o.absent_spread, o.free_cam) = (0.0, None, false, None);
        o.free.clear();
        o.dirty = true;
        true
    }

    /// 물체 i 가 제 틀을 가짐: 처음 움직이기 직전의 세계 칸이 몸이 된다
    fn own_frame(&mut self, i: usize) {
        let o = &mut self.objs[i];
        if o.body.is_none() {
            o.body = Some(Box::new(Body { cells: o.cells.clone(), support: o.support.clone(), shape: o.shape.clone() }));
        }
    }

    /// 물체 i 의 몸을 이번에 본 점만으로 바꾼다(세계 자리 그대로). 완성 모양은 다시 짜게 한다
    fn rebuild(&mut self, i: usize, pts: &[(V3, [u8; 3])]) {
        let (vox, sup) = (self.vox, self.sup);
        let mut cells: FastMap<u64, OV> = FastMap::default();
        let mut support: FastMap<u64, u32> = FastMap::default();
        for (p, col) in pts {
            put_cell(&mut cells, key(p, vox), &OV { sum: p.map(|x| x as f32), n: 1, col: *col, best: f32::MAX });
            support.insert(key(p, sup), 3);
        }
        self.own_frame(i);
        // 새 몸은 세계 틀이다: 옛 틀로 모은 촘촘한 점을 남기면 옛 자리에 물체가 하나 더 그려진다(실물 테이프, 2026-12-24)
        self.owns.push(crate::owned::Own::Forget { id: self.objs[i].id, back: None });
        let o = &mut self.objs[i];
        o.body = Some(Box::new(Body { cells: std::sync::Arc::new(cells), support, shape: None }));
        (o.shape_asked, o.shape_top) = (0, 0.0);
        o.foot = None;
        o.remade += 1;
        o.views.clear();
        self.place(i, ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.0; 3]));
    }

    /// 세계 칸을 지금 자세의 몸으로 받아들임(맞추기를 끝내지 못한 물체)
    fn adopt(&mut self, i: usize) {
        let (vox, sup) = (self.vox, self.sup);
        let o = &mut self.objs[i];
        if let Some(b) = &mut o.body {
            let (cells, support) = regrid(&o.cells, &o.support, &inverse(&o.pose), vox, sup);
            (b.cells, b.support) = (std::sync::Arc::new(cells), support);
        }
    }

    /// 물체 i 를 자세 pose 에 둔다: 세계 칸 · 굵은 칸 · 완성 모양 · 자리 · 크기를 몸에서 다시 낸다
    fn place(&mut self, i: usize, pose: (crate::geom::M3, V3)) {
        self.own_frame(i);
        let (vox, sup) = (self.vox, self.sup);
        let Memory { objs, index, clock, .. } = self;
        let o = &mut objs[i];
        for k in o.support.keys() {
            index.remove(*k, o.id);
        }
        let b = o.body.as_ref().unwrap();
        let (cells, support) = regrid(&b.cells, &b.support, &pose, vox, sup);
        for k in support.keys() {
            index.add(*k, o.id);
        }
        o.shape = b.shape.as_ref().map(|s| s.moved(&pose.0, &pose.1));
        (o.cells, o.support) = (std::sync::Arc::new(cells), support);
        o.pose = pose;
        o.pose_ver += 1;
        o.pose_t = *clock;
        // 칸마다 센 빔은 옛 자리의 것
        o.free.clear();
        o.free_cam = None;
        o.dirty = true;
        o.changed();
        self.refresh(i);
        self.moved(i);
    }

    /// 같은 물건의 조각 drop 을 keep 에 합친다(쥔 자리가 둘 다의 상자 안 등 부르는 쪽이 같은 물건이라 판단): 칸 · 이름 투표 · 관측 · 사진을 합치고
    /// drop 은 지운다. 자리 · 크기 · 이름은 합친 칸으로 다시 잰다(이름 = 합친 투표 1 위)
    pub fn join(&mut self, keep: u32, drop: u32) -> bool {
        let (Some(&i), Some(&j)) = (self.at.get(&keep), self.at.get(&drop)) else { return false };
        if i == j || self.objs[j as usize].carry.is_some() {
            return false;
        }
        let st = self.objs[i as usize].state;
        self.absorb(i as usize, j as usize);
        // 상태는 남는 쪽 그대로(사라진 조각을 합쳐도 남는 물체는 사라지지 않음)
        self.objs[i as usize].state = st;
        self.objs.remove(j as usize);
        self.reseat();
        let i = self.at[&keep] as usize;
        self.refresh(i);
        self.merged += 1;
        true
    }
    /// 쥔 물체 keep 에 같은 물건의 조각 drop(아직 놓인 자리, 세계)을 합친다: 쥔 순간 모습(칸 · 자리)에 합쳐 쥔 순간 모습을 다시 만들고
    /// 지금 집게 자세로 옮긴다. 쥔 뒤 그 자리가 빈 것으로 보인 조각(집게와 함께 들린 같은 물건의 나머지)에 쓴다
    pub fn join_held(&mut self, keep: u32, drop: u32) -> bool {
        let Some(&i) = self.at.get(&keep) else { return false };
        let i = i as usize;
        let (Some(g0), Some(now)) = (self.objs[i].carry0.clone(), self.objs[i].carry) else { return false };
        // 쥔 순간 자리로 되돌려 합침(조각은 그 옛 자리에 있다)
        self.place(i, g0.at);
        let ok = self.join(keep, drop);
        self.objs[self.at[&keep] as usize].state = "held";
        self.carry_to(keep, now);
        ok
    }
    /// 쥔 물체를 새 물체 틀 자세로: 칸 · 굵은 칸 · 자리 · 크기를 (새 자세 × 옛 자세⁻¹) 만큼 옮긴다
    pub fn carry_to(&mut self, id: u32, pose: (crate::geom::M3, V3)) {
        let Some(&i) = self.at.get(&id) else { return };
        let i = i as usize;
        let Some(g0) = &self.objs[i].carry0 else { return };
        let to = compose(&carry_delta(&g0.link.0, &pose), &g0.link.1);
        self.objs[i].carry = Some(pose);
        self.place(i, to);
    }

    /// 물리가 물체 id 를 움직이기 시작함(쥔 물체든 밀려난 물체든): 놓을 때까지 관측 · 빈 자리 · 병합에서 뺀다. 상태는 그대로(쥔 것만 held)
    pub fn ride(&mut self, id: u32) {
        let Some(&i) = self.at.get(&id) else { return };
        let i = i as usize;
        // 맞추기를 기다리던 물체: 그동안 본 것은 어긋난 자리에 쌓인 것이라 버림
        if self.objs[i].settle.take().is_some() {
            let at = self.objs[i].pose;
            self.place(i, at);
        }
        self.own_frame(i);
        let o = &mut self.objs[i];
        if o.carry.is_none() {
            self.vacated.push((self.now, o.pos, o.extent));
            o.carry = Some(o.pose);
        }
        o.pose_by = crate::ride::BY_PHYSICS;
        (o.absent, o.absent_cam, o.absent_spread, o.free_cam) = (0.0, None, false, None);
        (o.void, o.around) = Default::default();
        o.free.clear();
        o.dirty = true;
    }
    /// 물리가 낸 자세로
    pub fn ride_to(&mut self, id: u32, pose: (crate::geom::M3, V3)) {
        let Some(&i) = self.at.get(&id) else { return };
        if self.objs[i as usize].pose != pose {
            self.place(i as usize, pose);
        }
        self.objs[i as usize].pose_by = crate::ride::BY_PHYSICS;
    }
    /// 물리가 옮긴 쥔 물체: 집게 틀이 pose 인 지금 자세를 굳은 몸으로 옮기는 새 기준으로
    pub fn relink(&mut self, id: u32, pose: (crate::geom::M3, V3)) {
        let Some(&i) = self.at.get(&id) else { return };
        let o = &mut self.objs[i as usize];
        if let Some(g) = o.carry0.as_mut() {
            g.link = (pose, o.pose);
            o.carry = Some(pose);
        }
    }
    /// 물리가 멈춘(still) · 끊긴 자리에 놓인 물체로: 자세는 그대로(넘어지거나 기운 것도), 다음에 제대로 본 장면이 확인한다
    pub fn alight(&mut self, id: u32, still: bool) {
        let Some(&i) = self.at.get(&id) else { return };
        let o = &mut self.objs[i as usize];
        o.state = "seen";
        o.pose_by |= if still { crate::ride::STILL } else { 0 };
        (o.carry, o.carry0) = (None, None);
        o.settle = Some(Settle::new());
        (o.absent, o.absent_cam, o.absent_spread) = (0.0, None, false);
        (o.void, o.around) = Default::default();
        o.views.clear();
        o.dirty = true;
    }
    /// 물리가 움직이는 물체(밀리는 것 · 놓여 떨어지는 것)도 쥘 수 있게 잠깐 놓았다가 되돌림: f 가 쥔 물체를 고른다. 쥔 것이 없을 때만 부른다
    pub fn with_riders<T>(&mut self, f: impl FnOnce(&mut Memory) -> T) -> T {
        let up: Vec<_> = self.objs.iter_mut().filter_map(|o| Some((o.id, o.carry.take()?))).collect();
        let r = f(self);
        for (id, was) in up {
            if let Some(&i) = self.at.get(&id) {
                let o = &mut self.objs[i as usize];
                o.carry = o.carry.or(Some(was));
            }
        }
        r
    }

    /// 물체 id 가 지금 자리에서 딛는 면의 높이: 물체 밑(본 칸이 반이 안 되면 둘레 UNDER_M 까지)에 있는 장면 점(scene, 이름 없는 책 · 상자 윗면 포함)과
    /// 다른 물체의 칸 가운데, 물체를 받칠 수 있는 가장 높은 면([`holds_up`]). 물체 바닥 높이 low 에서 UNDER_UP 넘게 솟은 칸은 받침이 아니라 서 있는
    /// 것의 옆면이다(집었다 제자리에 놓은 물체가 제 옛 벽을 딛고 놓을 때마다 1 cm 넘게 떠올랐다). 본 면이 없으면 None
    fn surface(&self, id: u32, low: f64, scene: &[V3]) -> Option<f64> {
        let &i = self.at.get(&id)?;
        let cell = |p: &V3| [(p[0] / UNDER_CELL).floor() as i32, (p[1] / UNDER_CELL).floor() as i32];
        let r = (UNDER_M / UNDER_CELL).ceil() as i32;
        // 칸 → (점들의 높이, 물체 바로 밑인가)
        let mut foot: FastMap<[i32; 2], (Vec<f64>, bool)> = FastMap::default();
        for v in self.objs[i as usize].cells.values().filter(|v| v.n > 0) {
            let c = cell(&mean(v));
            (-r..=r).for_each(|x| (-r..=r).for_each(|y| { foot.entry([c[0] + x, c[1] + y]).or_default().1 |= x == 0 && y == 0; }));
        }
        let others = self.objs.iter().filter(|o| o.id != id && o.carry.is_none() && !o.off_desk()).flat_map(|o| o.cells.values()).filter(|v| v.n > 0).map(mean);
        for p in scene.iter().copied().chain(others) {
            if let Some(z) = foot.get_mut(&cell(&p)) {
                z.0.push(p[2]);
            }
        }
        // 칸의 높이 = 맨 위 면(가장 높은 점에서 UNDER_FLAT 안)의 가운뎃값: 가장 높은 점은 잡음만큼 떠 있다
        let foot: Vec<([i32; 2], f64, f64, bool)> = foot.into_iter().filter(|(_, z)| z.1 || !z.0.is_empty()).map(|(c, (z, own))| {
            let top = z.iter().copied().fold(f64::MIN, f64::max);
            (c, top, middle(z.into_iter().filter(|h| *h >= top - UNDER_FLAT).collect()).unwrap_or(f64::MIN), own)
        }).collect();
        // 물체의 가운데(칸): 바로 밑 칸들의 상자 가운데
        let own = || foot.iter().filter(|x| x.3).map(|x| x.0);
        let mid = [0, 1].map(|k| 0.5 * (own().map(|c| c[k]).min().unwrap_or(0) + own().map(|c| c[k]).max().unwrap_or(0)) as f64);
        let seen = |under: bool| -> Vec<([f64; 2], f64)> {
            foot.iter().filter(|x| (x.3 || !under) && x.1 > f64::MIN && x.1 <= low + UNDER_UP).map(|x| ([x.0[0] as f64 - mid[0], x.0[1] as f64 - mid[1]], x.2)).collect()
        };
        // 바로 밑을 본 적이 있으면(놓기 전에 빈 자리로) 그것만: 옆에 붙어 있는 것은 받침이 아니다
        let under = seen(true);
        let z = if under.len() >= UNDER_MIN.max(own().count() / 2) { under } else { seen(false) };
        if z.len() < UNDER_MIN { None } else { holds_up(z) }
    }

    fn ground(&self, id: u32, low: f64, scene: &[V3], floor: f64) -> f64 {
        self.surface(id, low, scene).map_or(floor, |z| z.max(floor))
    }

    /// 물체 id 가 지금 딛고 선 면의 높이(세계 z): 밑에 있는 다른 물체의 윗면, 없으면 책상 floor. 메시와 완성 모양은 여기까지만 내려온다
    /// (책상까지 내리면 책 위 5 cm 테이프가 8 cm 로 기억돼, 옮긴 뒤 본 것과 맞지 않는다)
    pub fn stands_at(&self, id: u32, floor: f64) -> f64 {
        self.low(id).map_or(floor, |low| self.ground(id, low, &[], floor))
    }

    /// 물체의 가장 낮은 점(세계 z)
    fn low(&self, id: u32) -> Option<f64> {
        self.objs[*self.at.get(&id)? as usize].cells.values().filter(|v| v.n > 0).map(|v| mean(v)[2]).reduce(f64::min)
    }

    /// 쥔 물체가 쥐기 전에 딛고 있던 면을 재 둠(아직 옮기기 전에 부름): 놓을 때 새 면에 같은 높이로 섬
    pub fn stood(&mut self, id: u32, scene: &[V3], floor: f64) {
        let Some(low) = self.low(id) else { return };
        let g = self.ground(id, low, scene, floor);
        let Some(&i) = self.at.get(&id) else { return };
        let o = &mut self.objs[i as usize];
        let foot = *o.foot.get_or_insert(g - o.pose.1[2]);
        if let Some(c) = o.carry0.as_mut() {
            c.gap = Some((low - foot - o.pose.1[2]).max(0.0));
        }
    }

    /// [`Memory::release`] 와 같고, 놓은 자리 밑에 있는 면(책 위 · 책상) 위에 세움. 면이 안 보이면 거의 제자리일 때 쥐기 전 면, 아니면 책상
    pub fn release_on(&mut self, id: u32, scene: &[V3], floor: f64) -> Option<(crate::geom::M3, V3)> {
        let o = &self.objs[*self.at.get(&id)? as usize];
        let g0 = o.carry0.as_ref()?;
        let back = (o.pos[0] - g0.pos[0]).hypot(o.pos[1] - g0.pos[1]) < 0.5 * o.size[0].min(o.size[1]);
        let before = o.foot.filter(|_| back).map_or(floor, |f| (f + g0.at.1[2]).max(floor));
        let to = g0.gap.zip(self.low(id)).map(|(gap, low)| self.surface(id, low - gap, scene).map_or(before, |z| z.max(floor)) + gap);
        self.set_down(id, to)
    }

    /// 놓음: 지금 자리에 다시 놓인 보통 물체로(상태 seen, 빈 자리 증거는 새로 셈)
    /// 답: 쥔 순간 → 놓은 자리 변환(R, t). 든 적이 없으면 None
    pub fn release(&mut self, id: u32) -> Option<(crate::geom::M3, V3)> {
        self.set_down(id, None)
    }

    fn set_down(&mut self, id: u32, low_to: Option<f64>) -> Option<(crate::geom::M3, V3)> {
        let &i = self.at.get(&id)?;
        let i = i as usize;
        let g0 = self.objs[i].carry0.take()?;
        // 놓은 물체는 쥐기 전에 서 있던 면으로 다시 선다: 집게가 기울인 만큼 가장 낮은 점을 딛고 바로 서고, 책상 가까이면 그 높이로 내려앉는다
        if let Some(to) = resting(&self.objs[i], &g0.at, low_to) {
            self.place(i, to);
        }
        let o = &mut self.objs[i];
        o.state = "seen";
        o.pose_by = 0;
        o.carry = None;
        o.settle = Some(Settle::new());
        (o.absent, o.absent_cam, o.absent_spread) = (0.0, None, false);
        (o.void, o.around) = Default::default();
        // 옛 자리에서 본 시점은 새 자리와 맞지 않음: 버리고 다시 모음
        o.views.clear();
        Some(carry_delta(&g0.at, &o.pose))
    }

    /// 집게 끝 자리들 tips(세계)가 물체 상자에 들어왔다: 밀렸을 수 있으니 닿기 전 모습을 몸으로 굳히고, 다음에 제대로 본 자리에 다시 맞춘다.
    /// 그대로 두면 밀린 자리의 점이 옛 자리에 덧쌓여 두 개가 겹친 물체가 되고, 다음 집기가 빈 자리로 간다(실물 2026-12-24 테이프)
    pub fn touched(&mut self, tips: &[V3]) {
        let t = self.now.max(self.clock);
        for i in 0..self.objs.len() {
            let o = &mut self.objs[i];
            if o.carry.is_some() || o.off_desk() || o.n_obs < MERGE_OBS || o.extent[0].max(o.extent[1]) > TOUCH_MAX {
                continue;
            }
            let inside = |p: &V3| (0..2).all(|k| (p[k] - o.pos[k]).abs() < o.extent[k] / 2.0 + TOUCH_M) && p[2] < o.pos[2] + o.extent[2] / 2.0 + TOUCH_M;
            if tips.iter().any(inside) {
                o.nudge_t = t;
                if o.settle.is_some() {
                    continue;
                }
                common::info!("집게가 물체 O{} 자리에 들어옴: 다음에 본 자리로 다시 맞춤", o.id);
                self.own_frame(i);
                self.objs[i].settle = Some(Settle::new());
                self.objs[i].pose_by = 0;
            }
        }
    }

    /// 번호 id 의 지금 번호(합쳐졌으면 남은 쪽)
    pub fn survivor(&self, id: u32) -> u32 {
        survivor(&self.joined, id)
    }

    /// 어느 기록에도 안 드는 검출이 자리를 아직 모르는 물체의 한쪽으로 보이나: 그 둘레에 있고, 그 물체를 닮았고, 그보다 크지 않음. 집게 옆으로 일부만 보인
    /// 놓은 물체가 새 물체로 하나 더 생겼다가 다음 장면에 합쳐지지 않게(실물 2026-12-25 테이프). 답: 그 물체
    pub fn piece_of_waiting(&self, ext: &V3, c: &V3, look: Option<&crate::ident::Look>) -> Option<u32> {
        let p = look?.proto.as_deref()?;
        self.objs.iter().find(|o| {
            let half = 0.5 * o.extent[0].hypot(o.extent[1]);
            o.settle.is_some() && !o.off_desk() && (c[0] - o.pos[0]).hypot(c[1] - o.pos[1]) < half + PIECE_BY
                && ext[0].hypot(ext[1]) <= PIECE_GROW * 2.0 * half && gallery_cos(o, p).is_some_and(|x| x >= PIECE_COS)
        }).map(|o| o.id)
    }

    /// 맞추기를 기다리는 놓은 물체가 있나
    pub fn settling(&self) -> bool {
        self.objs.iter().any(|o| o.settle.is_some())
    }

    /// 이번 관측(마스크 점)이 막 놓은 물체를 제대로 본 것이면 옮긴 모습(칸 · 완성 모양 · 메시)을 그 자리에 맞춘다([`crate::settle::fit`]).
    /// 집게에 물린 물체는 턱 사이에서 돌거나 밀려 집게 자세만으로는 어긋난다. 늘 쥔 순간 모습에서 다시 옮기므로 놓은 뒤 덜 본 장면이 쌓은 점은 새로 받는다.
    /// 점 지도가 따라 옮길 몫은 [`Memory::settled`] 에. vis: 그 자리가 이 장면에서 보일 자리인가
    pub fn settle(&mut self, pts: &[(V3, [u8; 3])], look: Option<&crate::ident::Look>, t: f64, vis: impl Fn(&V3) -> crate::settle::See) {
        use crate::geom::*;
        self.now = t;
        let vox = self.vox;
        let obs: Vec<V3> = pts.iter().map(|p| p.0).collect();
        let n = obs.len().max(1) as f64;
        let c: V3 = [0, 1, 2].map(|k| obs.iter().map(|p| p[k]).sum::<f64>() / n);
        // 이 관측이 다른 물체로 이미 설명되나: 그 물체의 칸 위에 놓이고, 맞추기를 기다리는 물체를 마지막으로 제자리에서 보기 전부터 있던 것
        let keys: FastSet<u64> = obs.iter().map(|p| key(p, self.sup)).collect();
        let on = self.overlaps(&keys);
        let owned: Vec<bool> = self.objs.iter().map(|o| o.settle.is_some() && self.objs.iter().any(|b| b.id != o.id && !b.off_desk() && b.carry.is_none() && b.n_obs >= MERGE_OBS
            && b.segs.first().is_some_and(|&s| s <= o.look_seg) && on.get(&b.id).is_some_and(|&n| n as usize * 2 >= keys.len()))).collect();
        for i in 0..self.objs.len() {
            let o = &mut self.objs[i];
            if o.settle.is_some() && (o.settle.as_ref().is_some_and(|s| s.until < self.now) || o.off_desk()) {
                common::info!("놓은 물체 O{} 맞춤 그만: {}", o.id, if o.off_desk() { "책상 위에 없음" } else { "제대로 본 장면 없이 60 초 지남" });
                o.settle = None;
                if !o.off_desk() {
                    // 자리를 모르는 물체는 그동안 본 것을 받아들이지 않는다: 옛 자리와 새 자리가 한 물체로 겹친다(실물 테이프 548 → 991 점)
                    let at = o.pose;
                    self.place(i, at);
                } else {
                    self.adopt(i);
                }
                continue;
            }
            if o.settle.is_none() {
                continue;
            }
            // 다른 물체의 관측: 멀거나 생김새가 어긋남
            let away = (c[0] - o.pos[0]).hypot(c[1] - o.pos[1]);
            if away > (0.5 * o.extent[0].hypot(o.extent[1])).max(TOUCH_FAR) {
                continue;
            }
            // 팔이 비켜 다시 볼 때부터 시간을 센다
            if let Some(s) = o.settle.as_mut().filter(|s| s.until.is_infinite()) {
                s.until = t + SETTLE_S;
            }
            let cos = look.and_then(|l| l.proto.as_deref()).and_then(|p| gallery_cos(o, p));
            // 맞춰 볼 때마다 한 줄: 끝내 못 맞춘 물체의 까닭을 기록만으로 알 수 있게
            let head = format!("놓은 물체 O{} 맞춤 시도(t {:.1}, 관측 가운데 {:.0} mm 떨어짐, 생김새 {}, 집게 몫 {}):", o.id, self.now, away * 1e3, cos.map_or("-".into(), |c| format!("{c:.2}")), look.map_or("-".into(), |l| format!("{:.2}", l.jaw)));
            if cos.is_some_and(|c| c < SETTLE_COS) {
                common::info!("{head} 거절, 다른 물체로 보임(생김새 < {SETTLE_COS})");
                continue;
            }
            // 몸의 칸을 지금 자세로, 받은 점 수와 함께
            let car: Vec<(V3, f64)> = o.body.iter().flat_map(|b| b.cells.values()).filter(|v| v.n > 0).map(|v| (apply(&o.pose, &mean(v)), v.n as f64)).collect();
            // 멀리까지 찾는 것은 그 물체로 보일 때만: 점이 적은 물체는 옆의 큰 것 안에 잘 들어맞는다(실물 펜을 7.5 cm 옆 치약에 맞춤, 생김새 0.58)
            let reach = if cos.is_none_or(|c| c >= TOUCH_SAME) { TOUCH_REACH } else { crate::settle::SHIFT };
            let (fit, tried) = crate::settle::fit_in(&car, &obs, &vis, reach);
            let empty = tried.gone();
            // 닮지 않은 것(옆 물체) 위에 모습이 들어맞는다고 그리로 옮기지 않는다: 제자리 확인에만 씀
            if matches!(fit, crate::settle::Fit::Move { .. }) && cos.is_some_and(|c| c < TOUCH_SAME) {
                common::info!("{head} 거절, 다른 물체로 보임(생김새 < {TOUCH_SAME}) | {tried}");
                continue;
            }
            let (r, t, yaw) = match fit {
                // 그 물체인 것이 뚜렷하거나(생김새), 닮았는데 있던 자리가 비어 보임: 다 보이지 않아도 본 자리로 옮길 후보([`Memory::settle_lean`])
                crate::settle::Fit::Poor if (cos.is_some_and(|c| c >= TOUCH_COS) || cos.is_some_and(|c| c >= TOUCH_SAME) && empty) && !owned[i] && look.is_none_or(|l| l.jaw < crate::ident::JAW_MAX) => {
                    let (Some(l), Some(s)) = (crate::settle::lean(&car, &obs, &vis), o.settle.as_mut()) else { continue };
                    // 생김새가 뚜렷하지 않으면 키라도 같아야: 놓은 물체는 제 면 위에 서 있으니 윗면 높이가 다르면 다른 물체다
                    if cos.is_none_or(|c| c < TOUCH_COS) && l.d[2].abs() > LEAN_MIN {
                        continue;
                    }
                    if s.cand.as_ref().is_none_or(|c| l.cost < c.lean.cost) {
                        s.cand = Some(Box::new(Cand { lean: l, pts: pts.to_vec(), note: format!("{head} {} | {tried}", tried.why) }));
                    }
                    continue;
                }
                crate::settle::Fit::Poor => {
                    common::info!("{head} 거절, {} | {tried}", tried.why);
                    continue;
                }
                crate::settle::Fit::Stay => {
                    // 거칠게 맞은 몸을 본 면에 붙인 뒤에야 새로 본 점을 받는다. 잡음보다 어긋나면 자세를 모르는 것: 더 기다림
                    let j = match crate::align::join(&car.iter().map(|x| x.0).collect::<Vec<_>>(), &obs, vox) {
                        Ok(j) => j,
                        Err((off, max, chi)) => {
                            common::info!("{head} 거의 맞지만 면이 어긋남({:.1} mm > {:.1}, χ² {chi:.1}), 더 기다림 | {tried}", off * 1e3, max * 1e3);
                            continue;
                        }
                    };
                    common::info!("{head} 이미 맞음, 끝냄(면에 {:.1} mm 붙임) | {tried}", j.shift * 1e3);
                    o.settle = None;
                    // 본 자리가 확인됐다: 다음에 쥘 때 딛는 면을 새로 잼
                    o.foot = None;
                    let to = compose(&(j.r, j.t), &o.pose);
                    self.place(i, to);
                    self.settled = true;
                    self.objs[i].pose_by = crate::ride::BY_CAMERA;
                    continue;
                }
                crate::settle::Fit::Move { r, t, yaw } => (r, t, yaw),
            };
            let mid = o.pos;
            if let Some(s) = o.settle.as_mut() {
                (s.fit_seg, s.miss) = (self.n_seg, 0);
            }
            // 자세만 고침: 어긋나 있던 동안 세계 칸에 더한 관측은 몸에 없어 함께 빠지고 새로 받는다
            let to = compose(&(r, t), &o.pose);
            self.place(i, to);
            let q = add(&mv(&r, &mid), &t);
            common::info!("{head} 맞춤 {:.0}° · {:.0} mm · 높이 {:+.0} mm | {tried}", yaw, (q[0] - mid[0]).hypot(q[1] - mid[1]) * 1e3, t[2] * 1e3);
            self.settled = true;
            self.objs[i].pose_by = crate::ride::BY_CAMERA;
        }
    }

    /// 한 장면의 마스크를 다 견준 뒤([`Memory::settle`]): 모습이 맞은 마스크가 없던 물체를 가장 그럴듯한 마스크의 자리로 옮긴다. 기다림은 이어져 더 잘 본
    /// 장면이 다듬고, 잘 본 장면에서 거듭 맞지 않으면 본 것으로 새로 쌓는다
    pub fn settle_lean(&mut self) {
        for i in 0..self.objs.len() {
            let (ns, o) = (self.n_seg, &mut self.objs[i]);
            let Some(s) = o.settle.as_mut() else { continue };
            let Some(c) = s.cand.take().filter(|_| s.fit_seg != ns) else { continue };
            let l = c.lean;
            let fits = l.hit[0] >= LEAN_HIT && l.hit[1] >= LEAN_HIT && l.vis >= LEAN_SEEN;
            s.miss = if fits { 0 } else { s.miss + (l.vis >= LEAN_VIS) as u32 };
            if s.miss >= REBUILD_N {
                common::info!("물체 O{}: 기억한 모양이 {REBUILD_N} 번 이어 맞지 않아 지금 본 것으로 새로 쌓음", o.id);
                o.settle = None;
                self.rebuild(i, &c.pts);
                self.settled = true;
                self.objs[i].pose_by = crate::ride::BY_CAMERA;
                continue;
            }
            let (far, up) = (l.d[0].hypot(l.d[1]), l.d[2].abs());
            if !fits || far < LEAN_MIN && up < LEAN_UP {
                continue;
            }
            common::info!("{} → 본 자리로 옮김 {:.0} mm · 높이 {:+.0} mm(보임 {:.2}, 마스크의 {:.2} · 모습의 {:.2} 가 맞음)", c.note, far * 1e3, l.d[2] * 1e3, l.vis, l.hit[0], l.hit[1]);
            let d = [l.d[0], l.d[1], if up < LEAN_UP { 0.0 } else { l.d[2] }];
            let to = (o.pose.0, crate::geom::add(&o.pose.1, &d));
            self.place(i, to);
            self.settled = true;
            self.objs[i].pose_by = crate::ride::BY_CAMERA;
        }
    }

    /// 지금 자세의 완성 점(쥔 물체는 쥔 순간 모양을 지금 집게 자세로 옮긴 것)
    pub fn shape_now(&self, i: usize) -> Option<std::sync::Arc<Vec<[f32; 3]>>> {
        self.objs[i].shape.as_ref().filter(|s| s.filled).map(|s| s.pts.clone())
    }

    /// 메시 재료(물체 틀): 완성 점(채운 것만) · 굳은 칸 점과 색 · 물체 틀 → 세계 자세
    #[allow(clippy::type_complexity)]
    pub fn mesh_src(&self, i: usize) -> (Option<std::sync::Arc<Vec<[f32; 3]>>>, Vec<([f32; 3], [u8; 3])>, (crate::geom::M3, V3)) {
        let o = &self.objs[i];
        let shape = o.body.as_ref().map_or(o.shape.as_ref(), |b| b.shape.as_ref());
        (shape.filter(|s| s.filled).map(|s| s.pts.clone()), self.solid_cells(i).into_iter().map(|(p, c)| (p.map(|x| x as f32), c)).collect(), o.pose)
    }

    /// 굳은 칸의 점(물체 틀, 적으면 모두)과 색
    fn solid_cells(&self, i: usize) -> Vec<(V3, [u8; 3])> {
        let o = &self.objs[i];
        // 맞추기를 기다리는 동안도 몸은 쥔 순간 그대로: 자리 · 점 · 메시가 늘 같은 것에서 나온다
        let (cells, support) = o.body.as_ref().map_or((&o.cells, &o.support), |b| (&b.cells, &b.support));
        let (thr, sup) = (o.solid_thr(), self.sup);
        let all = || cells.values().filter(|v| v.n > 0).map(|v| (v.sum.map(|x| (x / v.n as f32) as f64), v.col));
        let pts: Vec<_> = all().filter(|(p, _)| support.get(&key(p, sup)).copied().unwrap_or(0) >= thr).collect();
        if pts.len() < 20 { all().collect() } else { pts }
    }
    /// 물체 id 의 이번 마스크가 책상 생김새와 닮은 정도(코사인)를 더함
    pub fn add_desk(&mut self, id: u32, cos: f32) {
        if let Some(&i) = self.at.get(&id) {
            let o = &mut self.objs[i as usize];
            (o.desk_sum, o.desk_n, o.desk_hi) = (o.desk_sum + cos, o.desk_n + 1, o.desk_hi + (cos >= DESK_COS) as u32);
        }
    }
    /// 지금 장면(n_seg)에서 물체 a · b 의 마스크가 겹쳤다(분할이 낸 물체 전체와 그 부분): 이 장면은 둘이 따로 보인 장면이 아님
    pub fn mark_nested(&mut self, a: u32, b: u32) {
        let ns = self.n_seg;
        for (x, y) in [(a, b), (b, a)] {
            if let Some(&i) = self.at.get(&x)
                && let Err(k) = self.objs[i as usize].nested.binary_search(&(ns, y))
            {
                self.objs[i as usize].nested.insert(k, (ns, y));
            }
        }
    }
    /// 물체 id 가 카메라 c 에서 본 시점을 새로 둘 만한가: 시점이 비었거나, 가진 시점들과 보는 방향이 SHAPE_VIEW_COS 보다 많이 다를 때(쥔 물체 · 사라진 물체는 아님)
    pub fn wants_view(&self, id: u32, c: &V3) -> bool {
        let Some(&i) = self.at.get(&id) else { return false };
        let o = &self.objs[i as usize];
        if o.carry.is_some() || o.off_desk() {
            return false;
        }
        let d = view_dir(c, &o.pos);
        o.views.len() < SHAPE_VIEWS && o.views.iter().all(|v| crate::geom::dot(&v.dir, &d) < SHAPE_VIEW_COS)
    }

    /// 시점을 물체에 둔다(wants_view 로 거른 뒤)
    pub fn add_view(&mut self, id: u32, mut v: ObjView) {
        let Some(&i) = self.at.get(&id) else { return };
        let o = &mut self.objs[i as usize];
        v.dir = view_dir(&[v.c[0] as f64, v.c[1] as f64, v.c[2] as f64], &o.pos);
        o.views.push(v);
    }

    /// 완성 모양을 물체에 둔다(완성 작업 스레드가 낸 결과, None = 모양을 지움): 판 번호를 올리고 병합 검사 대상으로. 그새 쥔 물체는 버림
    pub fn set_shape(&mut self, id: u32, s: Option<Shape>) -> bool {
        let Some(&i) = self.at.get(&id) else { return false };
        let o = &mut self.objs[i as usize];
        if o.carry.is_some() || (s.is_none() && o.shape.is_none()) {
            return false;
        }
        // 손목 카메라는 물체를 위에서 봐 꼭대기는 늘 관측된다: 완성 점은 맡길 때 관측 꼭대기(shape_top, 높이 95 % 분위) + SHAPE_CAP 까지만
        // (납작한 고리 · 테이프가 컵처럼 위로 부풀어 완성되던 것)
        let lim = o.shape_top + SHAPE_CAP;
        let s = s.map(|s| match s.pts.iter().any(|p| p[2] > lim) {
            true => Shape { filled: s.filled, ..Shape::new(s.pts.iter().filter(|p| p[2] <= lim).copied().collect(), s.fit_mm, s.ms) },
            false => s,
        });
        // 맡긴 때의 자세로 온 세계 좌표 → 몸 → 지금 자세
        if let Some(b) = &mut o.body {
            let inv = inverse(&o.shape_pose);
            b.shape = s.map(|s| s.moved(&inv.0, &inv.1));
            o.shape = b.shape.as_ref().map(|s| s.moved(&o.pose.0, &o.pose.1));
        } else {
            o.shape = s;
        }
        o.shape_stamp += 1;
        o.mdirty = true;
        true
    }

    /// 완성을 맡길 물체인가(점 파일을 다시 쓴 물체 i, 점 n 개 · 꼭대기 top): 세 번 넘게 봤고, 시점이 있고, 쥐지 않았고,
    /// 맡긴 뒤 칸이 20 % 넘게 늘었거나 꼭대기가 SHAPE_TOP_DZ 넘게 바뀜(위에 뜬 번짐 점이 칸 지우기로 빠지면 그 점을 따라 솟은 모양을 다시)
    pub fn shape_due(&self, i: usize, n: usize, top: f32) -> bool {
        let o = &self.objs[i];
        o.n_obs >= 3
            && n >= 64
            && !o.views.is_empty()
            && o.carry.is_none()
            && !o.off_desk()
            && (o.shape_asked == 0 || o.cells.len() * 5 > o.shape_asked * 6 || (top - o.shape_top).abs() > SHAPE_TOP_DZ)
    }

    /// 병합(HOV-SG·ConceptGraphs 방식): 따로 생긴 두 물체가 같은 것이면 합친다. 규칙은 [`same_thing`].
    /// 바뀐 물체(mdirty: 점 추가 · 사진 벡터 도착 · 상태 · 위치 변화)와 그 이웃만 본다 — 안 바뀐 두 물체는 지난번에 안 맞았으면 지금도 안 맞는다.
    /// 합친 뒤 사라진 물체와 새로 생긴 닮은 물체를 옮겨짐으로 잇는다([`Memory::link_moved`]). 반환: 합친 수
    pub fn merge_pass(&mut self) -> usize {
        self.cut_pass();
        let n = self.merge_dirty();
        self.link_moved();
        n
    }

    /// 받침과 그 위의 물체가 한 기록이 된 것을 가르고([`crate::cut::find`]), 올라선 짝(위 id, 받침 id, 가르는 자리)을 다시 적음: 마스크가 더해진
    /// 가만히 있는 물체마다. 반환: 새로 난 물체 수
    fn cut_pass(&mut self) -> usize {
        if !self.steps {
            return 0;
        }
        let still = |o: &Obj| !o.off_desk() && o.body.is_none() && o.carry.is_none() && o.settle.is_none();
        let due: Vec<usize> = (0..self.objs.len()).filter(|&i| std::mem::take(&mut self.objs[i].marked) && still(&self.objs[i])).collect();
        if due.is_empty() {
            return 0;
        }
        let this = &*self;
        let cuts = common::rt::each(due.len(), 1, |q| crate::cut::find(&this.objs[due[q]].marks, &this.points(due[q])));
        let mut n = 0;
        for (i, c) in due.into_iter().zip(cuts) {
            if let Some((step, of)) = c {
                self.cut(i, step, &of);
                n += 1;
            }
        }
        self.stacks = self.find_stacks();
        for (t, u, s) in self.stacks.clone() {
            self.tidy(t, u, &s);
        }
        while self.join_supports() {
            self.stacks = self.find_stacks();
        }
        n
    }

    /// 올라선 짝의 섞인 점을 제 기록으로: 받침 기록에 든 위의 것 점은 위로, 위 기록에 든 받침 면 아래 점은 받침으로
    fn tidy(&mut self, t: u32, u: u32, s: &crate::cut::Step) {
        for (from, to, up) in [(u, t, true), (t, u, false)] {
            let (Some(&i), Some(&j)) = (self.at.get(&from), self.at.get(&to)) else { return };
            let (i, j) = (i as usize, j as usize);
            if self.objs[i].body.is_some() || self.objs[j].body.is_some() {
                return;
            }
            let go: Vec<(u64, OV)> = self.objs[i].cells.iter().filter(|(_, v)| { let p = mean(v); if up { s.above(&p) } else { p[2] <= s.z } }).map(|(k, v)| (*k, v.clone())).collect();
            // 몇 칸 안 되는 잡음은 그대로, 거의 다 옮기게 되면 짝을 잘못 본 것
            if go.len() < TIDY_MIN || go.len() * 2 > self.objs[i].cells.len() {
                continue;
            }
            let sup = self.sup;
            let seen: FastMap<u64, u32> = go.iter().map(|(_, v)| key(&mean(v), sup)).map(|k| (k, self.objs[i].support.get(&k).copied().unwrap_or(1))).collect();
            let from = &mut self.objs[i];
            let cells = std::sync::Arc::make_mut(&mut from.cells);
            go.iter().for_each(|(k, _)| { cells.remove(k); });
            let left: FastSet<u64> = cells.values().map(|v| key(&mean(v), sup)).collect();
            for k in seen.keys().filter(|k| !left.contains(k)) {
                if from.support.remove(k).is_some() {
                    self.index.remove(*k, from.id);
                }
            }
            (from.dirty, from.cells_saved, from.shape_asked) = (true, 0, 0);
            from.changed();
            let to = &mut self.objs[j];
            let cells = std::sync::Arc::make_mut(&mut to.cells);
            go.iter().for_each(|(k, v)| put_cell(cells, *k, v));
            for (k, n) in seen {
                if to.support.insert(k, n.max(to.support.get(&k).copied().unwrap_or(0))).is_none() {
                    self.index.add(k, to.id);
                }
            }
            to.dirty = true;
            to.changed();
            self.refresh(i);
            self.refresh(j);
        }
    }

    /// 받침의 다른 조각을 받침에: 위의 물체가 가려 따로 잡힌 책의 윗면 조각 · 옆면. 받침에 닿고, 윗면보다 높지 않으며, 점이 윗면 높이에 있거나
    /// 받침의 가로 상자 안에 든다. 합쳤으면 참
    fn join_supports(&mut self) -> bool {
        let pair = self.stacks.iter().find_map(|(t, u, s)| {
            let a = &self.objs[*self.at.get(u)? as usize];
            self.objs.iter().find(|x| {
                if x.id == *t || x.id == *u || x.off_desk() || x.carry.is_some() || x.body.is_some() || a.body.is_some() || self.stacks.iter().any(|q| q.1 == *u && q.0 == x.id) || raw_gap(a, x, self.vox) > GAP_TOUCH {
                    return false;
                }
                let share = |f: &dyn Fn(&V3) -> bool| x.cells.values().filter(|v| f(&mean(v))).count() as f64 / x.cells.len().max(1) as f64;
                let inside = |p: &V3| (0..2).all(|k| (p[k] - a.pos[k]).abs() <= a.extent[k] / 2.0 + self.vox);
                let look = look_cos(a, x);
                // 다른 물체를 받치고 있는 것은 제 받침
                self.stacks.iter().all(|q| q.1 != x.id || self.stacks.iter().any(|r| (r.0, r.1) == (q.0, *u)))
                    && share(&|p| p[2] <= s.z + crate::cut::BAND) >= FACE_IN
                    && (share(&inside) >= FACE_IN && look.is_none_or(|c| c >= SAME_COS) || share(&|p| (p[2] - s.z).abs() <= crate::cut::BAND) >= FACE_IN && (look.is_some_and(|c| c >= RIM_COS) || self.stacks.iter().any(|q| (q.0, q.1) == (*t, x.id))))
                    && cells_within(a, x, self.vox, GAP_TOUCH)
                    && within(&union_ext(a, x), PIECE_MAX)
            }).map(|x| (*u, x.id))
        });
        let Some((a, b)) = pair else { return false };
        let (i, j) = (self.at[&a] as usize, self.at[&b] as usize);
        let (keep, drop) = if keeps_id(&self.objs[i], &self.objs[j]) { (i, j) } else { (j, i) };
        common::info!("merge(support): #{} + #{}", self.objs[keep].id, self.objs[drop].id);
        self.absorb(keep, drop);
        self.objs.remove(drop);
        self.reseat();
        self.merged += 1;
        true
    }

    /// 물체 i 의 점(칸 평균)
    fn points(&self, i: usize) -> Vec<V3> {
        self.objs[i].cells.values().map(mean).collect()
    }

    /// 받침이 될 만큼 넓은 물체마다 그 위에 올라선 물체
    fn find_stacks(&self) -> Vec<(u32, u32, crate::cut::Step)> {
        let live = |o: &Obj| !o.off_desk() && o.carry.is_none();
        let mut out = vec![];
        for (u, a) in self.objs.iter().enumerate().filter(|(_, o)| live(o) && o.extent[0].min(o.extent[1]) >= STACK_WIDE) {
            for (t, b) in self.objs.iter().enumerate().filter(|(t, o)| *t != u && live(o)) {
                let over = (0..2).all(|k| (a.pos[k] - b.pos[k]).abs() <= a.extent[k] / 2.0) && b.pos[2] + b.extent[2] / 2.0 > a.pos[2] + a.extent[2] / 2.0;
                if over && let Some(s) = crate::cut::stands(&self.points(t), &self.points(u)) {
                    out.push((b.id, a.id, s));
                }
            }
        }
        out
    }

    /// 하나가 다른 하나 위에 올라선 짝인가
    fn stacked(&self, a: u32, b: u32) -> bool {
        self.stacks.iter().any(|s| (s.0, s.1) == (a, b) || (s.0, s.1) == (b, a))
    }

    /// 마스크 하나가 받침과 그 위의 물체를 함께 덮었으면 가르는 자리: 이미 따로 아는 짝의 두 기록을 다 덮을 때만. 돌려줌: (위 id, 받침 id, 자리)
    pub fn spans(&self, pts: &[(V3, [u8; 3])]) -> Option<(u32, u32, crate::cut::Step)> {
        // 쥐었거나 떠난 물체는 이제 그 자리에 없다
        let here = |id: &u32| self.at.get(id).map(|&i| &self.objs[i as usize]).is_some_and(|o| !o.off_desk() && o.carry.is_none());
        self.stacks.iter().filter(|(t, u, _)| here(t) && here(u)).find(|(t, u, s)| {
            let up = pts.iter().filter(|p| s.above(&p.0)).count();
            let on = |id: &u32| self.at.get(id).map_or(0, |&i| pts.iter().filter(|p| self.objs[i as usize].support.contains_key(&key(&p.0, self.sup))).count());
            let part = STACK_PART * pts.len() as f64;
            up as f64 >= part && (pts.len() - up) as f64 >= part && on(t) as f64 >= part && on(u) as f64 >= part
        }).copied()
    }

    /// 물체 i 를 둘로: 혼자 덮인 마스크가 많은 쪽이 번호를 지니고, 다른 쪽은 새 물체. 칸 · 관측 수 · 생김새 · 이름 벡터를 저마다의 마스크에서 다시 낸다
    fn cut(&mut self, i: usize, step: crate::cut::Step, of: &[Option<bool>]) {
        let (sup, id, t) = (self.sup, self.next, self.objs[i].last_seen);
        self.next += 1;
        let stay = of.iter().filter(|m| **m == Some(true)).count() >= of.iter().filter(|m| **m == Some(false)).count();
        let o = &mut self.objs[i];
        let mut b = Obj::new(id, o.pos, o.extent, o.first_t, self.n_seg, o.present_cam);
        let old = std::mem::take(&mut o.cells);
        let support = std::mem::take(&mut o.support);
        let marks = std::mem::take(&mut o.marks);
        for k in support.keys() {
            self.index.remove(*k, o.id);
        }
        let n_obs = o.n_obs;
        crate::embed::reset(o.id);
        for (x, s) in [(&mut *o, stay), (&mut b, !stay)] {
            let cells: FastMap<u64, OV> = old.iter().filter(|v| step.above(&mean(v.1)) == s).map(|(k, v)| (*k, v.clone())).collect();
            for v in cells.values() {
                let k = key(&mean(v), sup);
                x.support.entry(k).or_insert_with(|| support.get(&k).copied().unwrap_or(1));
            }
            x.cells = std::sync::Arc::new(cells);
            x.marks = marks.iter().zip(of).filter(|m| *m.1 == Some(s)).map(|m| m.0.clone()).collect();
            // 혼자 덮인 마스크가 없는 쪽은 함께 덮은 마스크의 생김새로
            let alone = x.marks.iter().any(|m| m.look.is_some());
            let looks = marks.iter().zip(of).filter(|m| if alone { *m.1 == Some(s) } else { m.1.is_none() }).filter_map(|m| m.0.look.as_ref());
            x.gallery.clear();
            for r in looks.filter(|r| r.jaw < crate::ident::JAW_MAX) {
                if r.px >= GALLERY_MIN_PX || x.gallery.is_empty() {
                    add_recs(&mut x.gallery, vec![r.clone()]);
                }
                if let Some(v) = &r.sig {
                    crate::embed::add(x.id, v, r.px as f32 * (1.0 - r.jaw));
                }
            }
            // 관측 수: 이쪽을 덮은 마스크(함께 덮은 것까지)의 몫만큼
            x.n_obs = ((n_obs as f64 * of.iter().filter(|m| **m != Some(!s)).count() as f64 / marks.len().max(1) as f64).round() as u32).max(1);
            x.segs = x.marks.iter().map(|m| m.seg).collect();
            x.segs.dedup();
            x.nested.clear();
            (x.desk_sum, x.desk_n, x.desk_hi) = (0.0, 0, 0);
            // 사진 · 완성 모양은 둘이 함께 든 것: 다음 관측에서 새로
            x.crop_area = 0;
            (x.shape, x.shape_asked, x.shape_top) = (None, 0, 0.0);
            x.shape_stamp += 1;
            x.free.clear();
            x.dirty = true;
            x.cells_saved = 0;
            x.changed();
        }
        (b.score, b.state, b.last_seen, b.seen_t, b.crop) = (o.score, "seen", t, t, o.crop.clone());
        (b.last_seg, b.look_seg) = (b.segs.last().copied().unwrap_or(0), b.segs.last().copied().unwrap_or(0));
        b.crop_ver = 1;
        for x in [&*o, &b] {
            x.support.keys().for_each(|k| self.index.add(*k, x.id));
        }
        // 몸(촘촘한 점)은 점 지도에 돌려주고 두 물체가 저마다 다시 넘겨받음
        self.owns.push(crate::owned::Own::Forget { id: o.id, back: Some(o.pose) });
        self.centers.add(b.gcell, id);
        self.objs.push(b);
        self.at.insert(id, (self.objs.len() - 1) as u32);
        let j = self.objs.len() - 1;
        self.refresh(i);
        self.refresh(j);
        let (a, b) = (&self.objs[i], &self.objs[j]);
        crate::detlog::cut(self.n_seg, a.id, b.id, b.cells.values().map(mean));
        common::info!("cut: #{} {:?} {:?} 에서 #{} {:?} {:?} 를 가름", a.id, a.pos.map(|x| (x * 1000.0).round()), a.extent.map(|x| (x * 1000.0).round()), b.id, b.pos.map(|x| (x * 1000.0).round()), b.extent.map(|x| (x * 1000.0).round()));
    }

    /// 시험용 merge_pass: look 이 물체 번호 → 생김새(등뼈 프로토타입, 길이 1). 지금 기록 하나뿐인 생김새와 다르면 바꾸고 병합 검사 대상으로
    #[cfg(test)]
    pub fn merge_pass_with(&mut self, look: &dyn Fn(u32) -> Option<Vec<f32>>) -> usize {
        for o in self.objs.iter_mut() {
            let v = look(o.id);
            if v.as_deref() != o.gallery.first().map(|r| &r.proto[..]) {
                o.gallery = v.map(|v| vec![Rec { proto: v.into(), sig: None, dir: [0.0; 3], jaw: 0.0, px: GALLERY_MIN_PX, z: Default::default() }]).unwrap_or_default();
                o.mdirty = true;
            }
        }
        self.merge_dirty()
    }

    /// 바뀐 물체마다 칸 색인으로 칸을 함께 지지하는 물체(겹친 칸 수까지)를, 사진 벡터나 맞닿음 규칙이 있으면 중심 칸으로 가까운 물체를
    /// 후보로 모아 규칙을 본다. 맞는 짝을 모두 모은 뒤 앞 자리 짝부터 서로 겹치지 않는 것을 한꺼번에 합치고, 합친 물체만 다음 판에 다시 본다
    /// (사슬 a–b–c 를 한 번에 묶지 않고 합친 물체로 다시 견줌 = 하나씩 합치던 때와 같은 판정). 지운 물체는 끝에 한 번에 빼며 차례는 그대로
    fn merge_dirty(&mut self) -> usize {
        let n = self.objs.len();
        let mut dead = vec![false; n];
        let mut merged = 0;
        // 중심 거리 미리 거르기의 가장 큰 반경용: 물체 크기(대각선) 최댓값
        let max_en = self.objs.iter().map(|o| crate::geom::norm(&o.extent)).fold(0.0, f64::max);
        let mut round = vec![false; n];
        loop {
            let dirty: Vec<usize> = (0..n).filter(|&i| !dead[i] && self.objs[i].mdirty).collect();
            if dirty.is_empty() {
                break;
            }
            round.iter_mut().for_each(|r| *r = false);
            for &i in &dirty {
                self.objs[i].mdirty = false;
                round[i] = true;
            }
            // 짝마다의 판정은 서로 상관없어 나란히
            let this = &*self;
            let mut pairs: Vec<(usize, usize)> = common::rt::each(dirty.len(), 1, |q| {
                    let i = dirty[q];
                    let a = &this.objs[i];
                    let mut near: FastSet<u32> = FastSet::default();
                    for k in a.support.keys() {
                        this.index.each(*k, |id| {
                            if id != a.id {
                                near.insert(id);
                            }
                        });
                    }
                    // 칸이 안 겹친 짝은 맞닿은 표면 + 생김새로만 합친다(생김새가 있을 때 가까운 물체도 후보)
                    if !a.gallery.is_empty() {
                        let r = crate::geom::norm(&a.extent) / 2.0 + max_en / 2.0 + 0.1;
                        this.centers.near(&a.pos, r, |id| {
                            if id != a.id {
                                near.insert(id);
                            }
                        });
                    }
                    let mut out = vec![];
                    for &id in &near {
                        let j = this.at[&id] as usize;
                        // 둘 다 바뀐 짝은 앞 자리 쪽에서 한 번만
                        if dead[j] || (round[j] && j < i) {
                            continue;
                        }
                        let b = &this.objs[j];
                        if near_enough(a, b) && !this.stacked(a.id, b.id) && same_thing(a, b, this.vox) {
                            out.push((i.min(j), i.max(j)));
                        }
                    }
                    out
                })
                .into_iter()
                .flatten()
                .collect();
            if pairs.is_empty() {
                break;
            }
            pairs.sort_unstable();
            let mut used = vec![false; n];
            for (i, j) in pairs {
                if used[i] || used[j] {
                    continue; // 합친 물체가 다음 판에 다시 견줌
                }
                (used[i], used[j]) = (true, true);
                // 관측이 많은 쪽으로 합침
                let (keep, drop) = if keeps_id(&self.objs[i], &self.objs[j]) { (i, j) } else { (j, i) };
                self.absorb(keep, drop);
                dead[drop] = true;
                merged += 1;
            }
        }
        if merged > 0 {
            let mut it = dead.iter();
            self.objs.retain(|_| !*it.next().unwrap());
            self.reseat();
        }
        self.merged += merged as u32;
        merged
    }

    /// 물체 drop 을 keep 에 합친다(칸 · 지지 · 이름 투표 · 관측 수 · 상태 · 사진). drop 은 비고 색인 · 중심 칸에서 빠진다(자리는 부르는 쪽이 지움)
    fn absorb(&mut self, keep: usize, drop: usize) {
        crate::detlog::merge(self.n_seg, self.objs[keep].id, self.objs[drop].id);
        // 살아 있는 번호에서는 이어지지 않는다(돌고 도는 일이 없게)
        self.joined.remove(&self.objs[keep].id);
        let (vox, sup) = (self.vox, self.sup);
        let Memory { objs, index, centers, owns, joined, .. } = self;
        let (a, b) = if keep < drop {
            let (l, r) = objs.split_at_mut(drop);
            (&mut l[keep], &mut r[0])
        } else {
            let (l, r) = objs.split_at_mut(keep);
            (&mut r[0], &mut l[drop])
        };
        // 맞추기를 기다리는 물체에 큰 물체가 합쳐지면 그만두고 세계 칸을 몸으로 받아들인다. 작은 조각(놓은 물체 자신의 옛 조각 · 새 조각)이면 이어 간다
        let pts = |c: &FastMap<u64, OV>| c.values().map(|v| v.n as f64).sum::<f64>();
        if a.settle.is_some()
            && let Some(body) = &mut a.body
            && pts(&b.cells) > SETTLE_JOIN * pts(&body.cells)
        {
            common::info!("놓은 물체 O{} 맞춤 그만: 큰 물체 O{} 와 합침", a.id, b.id);
            a.settle = None;
            let (cells, support) = regrid(&a.cells, &a.support, &inverse(&a.pose), vox, sup);
            (body.cells, body.support) = (std::sync::Arc::new(cells), support);
        }
        // 남는 물체의 틀로 옮겨 몸에 더함(b 는 세계 칸에서)
        if a.settle.is_none()
            && let Some(body) = &mut a.body
        {
            let (cells, support) = regrid(&b.cells, &b.support, &inverse(&a.pose), vox, sup);
            let to = std::sync::Arc::make_mut(&mut body.cells);
            for (k, v) in &cells {
                put_cell(to, *k, v);
            }
            for (k, n) in support {
                *body.support.entry(k).or_insert(0) += n;
            }
        }
        joined.insert(b.id, a.id);
        owns.push(crate::owned::Own::Merge { from: b.id, to: a.id, from_pose: b.pose, to_pose: a.pose });
        centers.remove(b.gcell, b.id);
        // 사라진 물체에 작은 조각(칸 GONE_REVIVE 몫 아래)이 붙으면 되살리지 않는다: 옛 자리에 다시 잡힌 번짐 조각
        let revive = !a.off_desk() || b.support.len() as f32 >= GONE_REVIVE * a.support.len() as f32;
        let (b_cells, a_cells) = (std::mem::take(&mut b.cells), std::sync::Arc::make_mut(&mut a.cells));
        for (&k, v) in b_cells.iter() {
            let e = a_cells.entry(k).or_insert(OV { sum: [0.0; 3], n: 0, col: v.col, best: f32::MAX });
            for c in 0..3 {
                e.sum[c] += v.sum[c];
            }
            e.n += v.n;
            if v.best < e.best {
                e.best = v.best;
                e.col = v.col;
            }
        }
        for (k, v) in std::mem::take(&mut b.support) {
            index.remove(k, b.id);
            match a.support.entry(k) {
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(v);
                    index.add(k, a.id);
                }
                std::collections::hash_map::Entry::Occupied(mut e) => *e.get_mut() += v,
            }
        }
        a.n_obs += b.n_obs;
        (a.vis_free, a.vis_hit, a.past) = (a.vis_free.max(b.vis_free), a.vis_hit.max(b.vis_hit), a.past.max(b.past));
        a.hit_cam = a.hit_cam.or(b.hit_cam);
        a.nudge_t = a.nudge_t.max(b.nudge_t);
        a.segs.extend(std::mem::take(&mut b.segs));
        a.segs.sort_unstable();
        a.segs.dedup();
        a.nested.extend(std::mem::take(&mut b.nested));
        (a.desk_sum, a.desk_n, a.desk_hi) = (a.desk_sum + b.desk_sum, a.desk_n + b.desk_n, a.desk_hi + b.desk_hi);
        a.nested.sort_unstable();
        a.nested.dedup();
        a.score = a.score.max(b.score);
        if b.last_seen > a.last_seen && revive {
            a.last_seen = b.last_seen;
            a.last_seg = a.last_seg.max(b.last_seg);
            a.look_seg = a.look_seg.max(b.look_seg);
            (a.seen_c, a.seen_t) = (b.seen_c, b.seen_t);
            (a.absent, a.absent_cam, a.absent_spread, a.absent_run, a.present_cam) = (b.absent, b.absent_cam, b.absent_spread, b.absent_run, b.present_cam.or(a.present_cam));
            (a.void, a.around) = (std::mem::take(&mut b.void), std::mem::take(&mut b.around));
            (a.covered_t, a.off_t) = (a.covered_t.max(b.covered_t), b.off_t);
            a.state = b.state;
        }
        if a.moved_from.is_none() {
            (a.moved_from, a.moved_by) = (b.moved_from, b.moved_by);
        }
        // 사진: 더 크게 본 것
        if b.crop.is_some() && (a.crop.is_none() || b.crop_area > a.crop_area) {
            a.crop_area = b.crop_area;
            a.crop = b.crop.take();
            a.crop_ver = a.crop_ver.max(b.crop_ver) + 1;
        } else if a.crop.is_some() {
            a.crop_ver += 1; // 병합 뒤 합친 물체의 가장 큰 사진으로 사진 벡터를 한 번 더(이름을 합친 물체로 다시 고름)
        }
        // 흡수된 물체를 본 사진 벡터도 남는 물체의 이름에(따로 잡혔던 반쪽 몫까지)
        crate::embed::merge_ids(a.id, b.id);
        add_recs(&mut a.gallery, std::mem::take(&mut b.gallery));
        if a.body.is_none() && b.body.is_none() {
            let more = std::mem::take(&mut b.marks);
            add_marks(a, more);
        }
        // 시점: 방향이 다른 것만 더하고, 완성 모양은 합친 점으로 다시(그때까지는 남는 쪽 모양)
        for v in std::mem::take(&mut b.views) {
            if a.views.len() < SHAPE_VIEWS && a.views.iter().all(|w| crate::geom::dot(&w.dir, &v.dir) < SHAPE_VIEW_COS) {
                a.views.push(v);
            }
        }
        if a.shape.is_none() {
            a.shape = b.shape.take();
            if let (Some(body), Some(sh)) = (&mut a.body, &a.shape) {
                let inv = inverse(&a.pose);
                body.shape = Some(sh.moved(&inv.0, &inv.1));
            }
            a.shape_stamp += 1;
        }
        a.shape_asked = 0;
        a.dirty = true;
        a.cells_saved = 0; // 합쳤으면 점 파일을 다시
        a.changed();
    }

    /// 보여 줄 점: 여러 관측에서 지지받은 칸만, 중심에서 크게 벗어난 점 제외. pos·extent 도 다시 잰다.
    /// 물체 i 의 굳은 칸 점(관측 수가 문턱 이상인 칸, 적으면 모든 칸)과 색: 메시 색 · 믿을 만한 관측 점
    pub fn solid_points(&self, i: usize) -> Vec<([f32; 3], [u8; 3])> {
        let pose = self.objs[i].pose;
        self.solid_cells(i).into_iter().map(|(p, c)| (if pose == HERE { p } else { apply(&pose, &p) }.map(|x| x as f32), c)).collect()
    }

    pub fn refresh(&mut self, i: usize) -> Vec<([f32; 3], [u8; 3])> {
        let pts = self.solid_points(i);
        let o = &mut self.objs[i];
        if pts.is_empty() {
            return pts;
        }
        // 중앙값·분위수는 정렬 대신 선택(같은 값, 큰 물체에서 수십 ms 걸리던 것)
        let nth = |mut v: Vec<f32>, i: usize| *v.select_nth_unstable_by(i, |a, b| a.partial_cmp(b).unwrap()).1;
        let med = |k: usize| {
            let v: Vec<f32> = pts.iter().map(|p| p.0[k]).collect();
            let i = v.len() / 2;
            nth(v, i)
        };
        let m = [med(0), med(1), med(2)];
        let mut ds: Vec<f32> = pts.iter().map(|p| ((p.0[0] - m[0]).powi(2) + (p.0[1] - m[1]).powi(2) + (p.0[2] - m[2]).powi(2)).sqrt()).collect();
        let lim = 3.0 * nth(ds.clone(), ds.len() / 2) + 0.05;
        let mut keep = vec![];
        for (p, d) in pts.into_iter().zip(ds.drain(..)) {
            if d <= lim {
                keep.push(p);
            }
        }
        let pct = |keep: &[([f32; 3], [u8; 3])], k: usize, q: f64| {
            let v: Vec<f32> = keep.iter().map(|p| p.0[k]).collect();
            let i = ((v.len() - 1) as f64 * q) as usize;
            nth(v, i) as f64
        };
        let before = (o.pos, o.extent);
        if !keep.is_empty() {
            // 자리 = 상자(축마다 5–95 %) 가운데: 상자가 점에 맞게 놓이고, 손잡이 · 한쪽 면에 점이 몰린 물체도 몸 전체 가운데를 가리킴
            o.extent = [0, 1, 2].map(|k| (pct(&keep, k, 0.95) - pct(&keep, k, 0.05)).max(MIN_EXT));
            let mid = |keep: &[([f32; 3], [u8; 3])]| [0, 1, 2].map(|k| 0.5 * (pct(keep, k, 0.95) + pct(keep, k, 0.05)));
            // 물체 틀의 상자. 움직인 물체의 자리 = 그 가운데 × 자세: 돌아도 몸의 같은 자리를 가리킴
            if o.body.is_some() {
                let inv = inverse(&o.pose);
                let own: Vec<_> = keep.iter().map(|(p, c)| (apply(&inv, &p.map(|x| x as f64)).map(|x| x as f32), *c)).collect();
                (o.ctr, o.size) = (mid(&own), [0, 1, 2].map(|k| (pct(&own, k, 0.95) - pct(&own, k, 0.05)).max(MIN_EXT)));
                o.pos = apply(&o.pose, &o.ctr);
            } else {
                o.pos = mid(&keep);
                (o.ctr, o.size) = (o.pos, o.extent);
            }
        }
        // 위치 · 크기는 병합 규칙이 보는 값: 바뀌면 다음 병합에서 이웃과 다시 견줌
        if before != (o.pos, o.extent) {
            o.mdirty = true;
            self.moved(i);
        }
        keep
    }

    /// 빈 자리 증거(가시성을 따진 자유 공간): 화면에 드는 물체마다 그 물체 칸(평균 점, 약 CELL_MAX 개)을 사진에 비춰 그 화소 깊이와 견준다.
    /// 칸마다 셋 중 하나:
    /// - 가림: 깊이가 점보다 앞(다른 물체 · 팔 · 그 물체 자신의 앞면) → 세지 않음(안 보인 것은 없어진 증거가 아님)
    /// - 닿음: 깊이가 점 둘레 → 물체(또는 무언가)가 아직 그 자리에 있음
    /// - 빔: 깊이가 점 너머, 점과 그 시선의 바닥(책상) 사이 절반보다 멀리 → 시선이 옛 물체 자리를 지나감
    /// 바닥에서 2 × 깊이 오차 안의 칸은 빠져도 깊이가 거의 같아 세지 않는다.
    /// 물체 전체(이번에 검출되지 않은 물체, 상자 안 칸이 ABSENT_PTS 개 이상인 장면만): 빔이 70 % 이상이면 빈 자리 +1, 닿음이 절반 이상이면 −1.
    /// ABSENT_NEED 이상이고 처음 자리에서 ABSENT_SPREAD 넘게 떨어진 카메라에서도 빔을 봤으면 사라짐(gone).
    /// 칸 하나(검출된 물체도): 1 cm 넘게 옮긴 카메라 자리마다 빔을 세어 CELL_CARVE_N 이면 그 칸을 뺀다([`carve_cells`]).
    /// 맨바닥으로 보인 칸도 여기서 적는다(옮겨짐 잇기). floor_z: 바닥(책상) 높이(세계 z)
    #[allow(clippy::too_many_arguments)]
    /// hide: 가린 화소([`Hide`]): 그 화소에 비친 칸은 가림으로 센다. 물체가 덮였다고(covered_t) 적는 것은 침입체 화소뿐. t: 장면 시각
    pub fn check_missing(&mut self, seen: &std::collections::HashSet<u32>, k: [f64; 4], rwc: &crate::geom::M3, pwc: &V3, depth: &crate::depth::Depth, w: usize, h: usize, floor_z: f64,
                         hide: Option<&[Hide]>, t: f64) {
        (self.now, self.floor) = (t, floor_z);
        let (wf, hf) = (w as f64, h as f64);
        let to_cam = |p: &V3| {
            let d = crate::geom::sub(p, pwc);
            [0, 1, 2].map(|j| rwc[0][j] * d[0] + rwc[1][j] * d[1] + rwc[2][j] * d[2]) // Rᵀ·d
        };
        let px = |pc: &V3| (k[0] * pc[0] / pc[2] + k[2], k[1] * pc[1] / pc[2] + k[3]);
        let inside = |u: f64, v: f64, m: f64| u >= m * wf && u < (1.0 - m) * wf && v >= m * hf && v < (1.0 - m) * hf;
        // 맨바닥으로 보인 칸(8 화소 간격 표본, 바닥에서 깊이 오차 안): 처음 본 장면만 남김
        let ns = self.n_seg;
        for v in (4..h).step_by(8) {
            for u in (4..w).step_by(8) {
                let z = depth.at(v * w + u) as f64;
                if !(crate::depth::NEAR..4.0).contains(&z) {
                    continue;
                }
                let pc = [(u as f64 - k[2]) / k[0] * z, (v as f64 - k[3]) / k[1] * z, z];
                let q = crate::geom::add(&crate::geom::mv(rwc, &pc), pwc);
                if (q[2] - floor_z).abs() < 0.004 + 0.01 * z {
                    self.bare.entry(((q[0] / BARE_CELL).floor() as i32, (q[1] / BARE_CELL).floor() as i32)).or_insert(ns);
                }
            }
        }
        let (vox, sup) = (self.vox, self.sup);
        // 센서 깊이(RGB-D): 깊이 모델과 달리 있는 물체를 통째로 책상 깊이로 메우며 깜빡이지 않음
        let sensor = depth.sensor();
        let moving = self.moving;
        let Memory { objs, index, .. } = self;
        // 이 장면에 검출된 물체 상자(중심 · 크기): 검출이 닿은 자리의 물체는 사라지지 않는다(모델 깊이가 가까이서 물체를 몇 cm 밀어
        // 놓아 검출이 옆 조각에 붙어도, 그 자리에 물체가 보였다)
        let det: Vec<(V3, V3)> = objs.iter().filter(|o| seen.contains(&o.id)).map(|o| (o.pos, o.extent)).collect();
        // 재기는 물체끼리 상관없어 나란히, 판정 · 칸 지우기는 아래에서 차례대로.
        // cls: 칸마다 판정(칸 키, 상자 안, 빔이면 true · 닿음이면 false)
        struct Gaze {
            cls: Vec<(u64, bool, bool, bool)>,
            /// 상자 안에서 이 장면에 바닥 가까이라 못 가린 칸 · 상자 안 칸 수(못 본 것도)
            near: Vec<u64>,
            all: usize,
            nv: usize,
            nc: usize,
            low: usize,
            low_past: f64,
            low_gap: f64,
        }
        let gaze = |o: &Obj| -> Option<Gaze> {
            if o.off_desk() || o.carry.is_some() || o.n_obs < ABSENT_MIN_OBS {
                return None;
            }
            // 중심이 카메라 앞 범위 밖이거나 상자 반지름만큼 넓힌 화면 밖이면 볼 것도 없다
            let c = to_cam(&o.pos);
            if c[2] < crate::depth::NEAR || c[2] > 4.0 {
                return None;
            }
            let (cu, cv) = px(&c);
            let rad = 0.5 * crate::geom::norm(&o.extent) * k[0] / c[2];
            if cu < -rad || cu > wf + rad || cv < -rad || cv > hf + rad {
                return None;
            }
            // 물체 칸(평균 점)마다 가림 · 닿음 · 빔. 상자(10–90 % 폭 + 1 cm) 안의 칸만 물체 전체 판정에 쓴다(마스크 번짐 · 튄 깊이 점 빼기)
            let mut cls: Vec<(u64, bool, bool, bool)> = Vec::new();
            let half = o.extent.map(|e| 0.5 * e + 0.01);
            // 화면 안 칸 수 · 그 가운데 침입체 화소에 덮인 칸 수
            let (mut nv, mut nc) = (0usize, 0usize);
            // 책상 가까운 칸(깊이 오차 2 배 안): 칸 하나로는 못 가려 모아서 본다. 가리지 않은 칸 수 · 칸 너머로 더 본 깊이 합 · 책상까지 남은 깊이 합
            let (mut low, mut past_um, mut gap_um) = (0usize, 0i64, 0i64);
            let (mut near, mut all) = (vec![], 0usize);
            // 칸이 많으면 키로 솎음(표에 든 차례와 무관)
            let step = o.cells.len().div_ceil(CELL_MAX).max(1) as u64;
            for (&ck, cv) in o.cells.iter() {
                if cv.n == 0 || step > 1 && crate::geom::mix(ck) % step != 0 {
                    continue;
                }
                let p = [0, 1, 2].map(|j| cv.sum[j] as f64 / cv.n as f64);
                let boxed = (0..3).all(|j| (p[j] - o.pos[j]).abs() <= half[j]);
                all += boxed as usize;
                let pc = to_cam(&p);
                if pc[2] < crate::depth::NEAR || pc[2] > 4.0 {
                    continue;
                }
                let (u, v) = px(&pc);
                if !inside(u, v, 0.03) {
                    continue;
                }
                let pix = v as usize * w + u as usize;
                // 침입체 · 로봇 자기 화소에 비친 칸: 가림. 손목 카메라의 집게는 훑는 동안 물체마다 위를 지나가므로 덮임(누가 가져감)으로 세지 않는다
                match hide.map_or(Hide::No, |m| m[pix]) {
                    Hide::No => {}
                    by => {
                        (nv, nc) = (nv + 1, nc + (by == Hide::Hand) as usize);
                        continue;
                    }
                }
                let dz = depth.at(pix) as f64;
                if dz <= 0.0 {
                    continue;
                }
                // 깊이 오차(거리에 비례): 0.3 m 에서 7 mm
                let tol = 0.004 + 0.01 * pc[2];
                // 이 시선이 바닥에 닿는 깊이까지 남은 거리(카메라가 점보다 위일 때만, 아니면 뒤가 멂)
                let gap = if p[2] - pwc[2] < -0.01 { pc[2] * (floor_z - pwc[2]) / (p[2] - pwc[2]) - pc[2] } else { f64::INFINITY };
                if gap < 2.0 * tol {
                    if gap > 0.0 && dz >= pc[2] - (2.0 * tol).max(0.015) && inside(u, v, ABSENT_EDGE) {
                        // 마이크로미터 정수로 더함: 더하는 차례와 무관
                        near.extend(boxed.then_some(ck));
                        (low, past_um, gap_um) = (low + 1, past_um + ((dz - pc[2]) * 1e6).round() as i64, gap_um + (gap * 1e6).round() as i64);
                    }
                    continue;
                }
                nv += 1;
                if dz < pc[2] - (2.0 * tol).max(0.015) {
                    continue; // 가림
                }
                // 물체 전체 판정은 화면 가장자리(ABSENT_EDGE)에서 먼 칸만: 가장자리에 걸친 물체는 검출이 안 되기 쉽고,
                // 모델 깊이는 가장자리에 잘린 물체를 뒤(책상) 깊이로 메워 빈 자리로 보였다(Triceratops 가 사라짐 처리됨)
                let inbox = boxed && inside(u, v, ABSENT_EDGE);
                // 물체 전체 판정의 빔: 시선이 옛 자리를 지나 바닥 쪽 절반 넘게 닿음. 칸 하나의 빔: 잰 면이 칸보다 뚜렷이(가림과 같은 여유) 뒤
                // — 책상이 통째로 밀린 물체의 옛 앞면 칸은 새 면이 2–3 cm 뒤에 보여 바닥까지의 절반에 못 미쳐도 지운다
                let past = dz > pc[2] + (0.5 * gap).min(0.15);
                let behind = dz > pc[2] + (2.0 * tol).max(0.015);
                cls.push((ck, inbox, past, behind));
            }
            let (low_past, low_gap) = (past_um as f64 * 1e-6, gap_um as f64 * 1e-6);
            Some(Gaze { cls, near, all, nv, nc, low, low_past, low_gap })
        };
        let gazes: Vec<Option<Gaze>> = common::rt::each(objs.len(), 1, |i| gaze(&objs[i]));
        // 이 장면에 빈 자리 증거가 늘어난 물체(빠른 사라짐 후보)
        let mut emptied: Vec<usize> = vec![];
        for (oi, (o, g)) in objs.iter_mut().zip(gazes).enumerate() {
            let Some(Gaze { cls, near, all, nv, nc, low, low_past, low_gap }) = g else { continue };
            let free = cls.iter().filter(|c| c.1 && c.2).count();
            let n = cls.iter().filter(|c| c.1).count();
            // 센서 깊이로 빈 자리가 뚜렷하면 옆 물체 상자가 귀퉁이만 닿은 것은 그 물체를 본 것이 아니다(조금 옮긴 물체의 새 상자가 옛 상자와 겹침):
            // 중심이 검출 상자 안일 때만 닿음
            let clear = sensor && n >= ABSENT_PTS && free * 10 >= n * 7;
            let touched = det.iter().any(|d| (0..3).all(|j| (d.0[j] - o.pos[j]).abs() <= 0.5 * (d.1[j] + if clear { 0.0 } else { o.extent[j] }) + DET_TOUCH));
            let unseen = !seen.contains(&o.id) && !touched;
            let hit = n - free;
            // 이 사진에서 검출된 물체는 있는 것: 낮게 옆에서 본 첫 사진 때문에 칸이 2–3 cm 어긋났거나 속이 빈 물체(테이프 롤)는 위에서 보면
            // 칸 너머로 책상이 보여, 볼 때마다 검출되면서도 헛것으로 지워졌다. 납작한 물체는 판정할 칸이 모자라도 검출이면 셈.
            // 깊이가 닿았던 바로 그 카메라 자리에서 이제 꿰뚫어 보이면 검출돼도 빈 것: 그 자리에 다른 물체를 놓았고 검출은 새 물체의 것
            let through = n >= ABSENT_PTS && free * 10 >= n * 7;
            let here = |c: &Option<V3>| c.is_some_and(|c| crate::geom::norm(&crate::geom::sub(&c, pwc)) <= ABSENT_SPREAD);
            if n >= ABSENT_PTS && hit * 2 >= n {
                (o.vis_hit, o.hit_cam) = (o.vis_hit + 1, Some(*pwc));
            } else if through && (!seen.contains(&o.id) || here(&o.hit_cam)) {
                o.vis_free += 1;
            } else if seen.contains(&o.id) {
                o.vis_hit += 1;
            }
            if nv >= ABSENT_PTS && nc * 2 >= nv {
                if t - o.covered_t > COVER_S {
                    o.cover_from = t;
                }
                o.covered_t = t;
            }
            // 팔이 움직이며 찍은 장면은 자리가 몇 mm – 1 cm 어긋나, 폭 1 cm 인 면도기 자루는 있는데도 세 장 만에 비어 보였다(실물 2026-12-25).
            // 보였다는 증거로만 쓴다
            if moving && hit * 2 < n.max(1) {
                continue;
            }
            let is_low = sensor && n < ABSENT_PTS && low >= ABSENT_PTS;
            if touched {
                // 검출 상자가 닿음: 그 자리에 있다고 본 카메라 자리. 낮은 물체는 제 검출만(옆 물체의 상자가 닿은 것으로 그 자리에서 펜을 봤다고 하지 않는다)
                (o.present_cam, o.absent_run) = (if is_low && !seen.contains(&o.id) { o.present_cam } else { Some(*pwc) }, 0);
            }
            if is_low && (!unseen || low_past < 0.3 * low_gap) {
                // 낮은 물체가 보였거나 깊이가 그 높이에 닿음: 다른 자리에서 모은 빈 자리 증거를 버림
                (o.absent, o.absent_cam, o.absent_spread) = (0.0, None, false);
                (o.void, o.around) = Default::default();
            }
            // 이 장면이 비었다고 본 칸을 모아, 지금까지 물체 자리를 얼마나 봤나: 화면 끝에 걸린 물체의 끝 칸 몇 개로 없다고 하지 않는다
            // 자리를 모르는 물체(집게가 건드린 뒤로 본 적이 없거나 놓은 뒤 맞추는 중)는 옛 자리가 비어도 바로 곁에 있을 수 있다: 둘레까지 봐야 한다
            let lost = o.settle.is_some() || o.nudge_t > o.last_seen;
            let looked = |o: &mut Obj| {
                if lost {
                    let n = [0, 1].map(|k| ((0.5 * o.extent[k] + AROUND) / AROUND_CELL).ceil() as i32);
                    for x in -n[0]..=n[0] {
                        for y in -n[1]..=n[1] {
                            let pc = to_cam(&[o.pos[0] + x as f64 * AROUND_CELL, o.pos[1] + y as f64 * AROUND_CELL, floor_z]);
                            let (u, v) = px(&pc);
                            let at = || v as usize * w + u as usize;
                            if pc[2] > crate::depth::NEAR && inside(u, v, 0.03) && hide.is_none_or(|m| m[at()] == Hide::No) && depth.at(at()) > 0.0 {
                                o.around.insert((x, y));
                            }
                        }
                    }
                    if (o.around.len() as f64) < AROUND_SEEN * ((2 * n[0] + 1) * (2 * n[1] + 1)) as f64 {
                        return false;
                    }
                }
                o.void.extend(cls.iter().filter(|c| c.1 && c.2).map(|c| c.0).chain(near.iter().copied()));
                o.void.len() as f64 >= LOOKED * all as f64
            };
            if is_low && unseen {
                // 낮은 물체(볼트 · 젓가락): 책상과 깊이 차가 오차 안이라 칸으로는 못 가린다. 있다고 본 바로 그 카메라 자리에서 잇달아 검출이 없고,
                // 칸 너머로 더 본 깊이의 평균이 책상까지의 절반을 넘을 때만 센다(가만히 있는 물체의 평균은 0 둘레)
                if o.present_cam.is_some_and(|c| crate::geom::norm(&crate::geom::sub(&c, pwc)) <= ABSENT_SPREAD) && low_past > 0.5 * low_gap {
                    o.absent_run += 1;
                    let covered = o.covered_t > o.last_seen;
                    if (looked(o) || covered) && o.absent_run >= if covered { ABSENT_NEED as u32 } else { LOW_NEED } {
                        o.state = "carried"; // 가만히 선 카메라 앞에서 없어짐: 누가 옮김(CARRY_S 뒤 gone)
                        o.off_t = t;
                        common::info!("{}: #{} 낮은 물체 빈 자리 {} 장(칸 {low}, 깊이 +{:.1} / {:.1} mm)", o.state, o.id, o.absent_run, low_past / low as f64 * 1e3, low_gap / low as f64 * 1e3);
                        o.mdirty = true;
                    }
                }
                // 있다고 본 자리가 아니어도, 떨어진 두 자리를 넣어 LOW_NEED 장에서 검출 없이 책상이 드러나 보이면 없는 것
                if !o.off_desk() && low_gap > LOW_MIN_GAP * low as f64 && low_past > LOW_AWAY * low_gap {
                    o.absent += 1.0;
                    emptied.push(oi);
                    match o.absent_cam {
                        None => o.absent_cam = Some(*pwc),
                        Some(c0) => o.absent_spread |= crate::geom::norm(&crate::geom::sub(&c0, pwc)) > ABSENT_SPREAD,
                    }
                    if looked(o) && o.absent >= LOW_NEED as f32 && o.absent_spread {
                        (o.state, o.off_t, o.mdirty) = ("gone", t, true);
                        common::info!("gone: #{} 낮은 물체 빈 자리 {} 장(칸 {low}, 깊이 +{:.1} / {:.1} mm, 두 자리)", o.id, o.absent, low_past / low as f64 * 1e3, low_gap / low as f64 * 1e3);
                    }
                }
            } else if !unseen || n < ABSENT_PTS {
                // 검출된 물체 · 판정 칸이 모자란 장면: 물체 전체 판정 없이 칸 지우기만
            } else if free * 10 >= n * 7 {
                o.absent += 1.0;
                o.absent_run += 1;
                if sensor {
                    emptied.push(oi);
                }
                match o.absent_cam {
                    None => o.absent_cam = Some(*pwc),
                    Some(c0) => o.absent_spread |= crate::geom::norm(&crate::geom::sub(&c0, pwc)) > ABSENT_SPREAD,
                }
                // 같은 자리 바뀜: 이 카메라 자리(ABSENT_SPREAD 안)에서 있다고 본 물체가 COVER_S 안에 위가 덮였다가(손이 지나감) 검출 없이 잇달아 ABSENT_NEED 장 빔으로 보임.
                // 가만히 선 카메라에서 물체는 무언가 덮지 않고는 없어지지 않는다: 덮임 없는 깜빡임(깊이 모델 흔들림)으로는 지우지 않음
                // 센서 깊이면 덮임을 못 봤어도(손이 분할 장면 사이에 지나감) LOW_NEED 장 잇달아 비면 옮겨진 것
                let taken = t - o.covered_t <= COVER_S;
                // 깊이 모델은 보이는 물체를 가끔 책상 깊이로 메워(물체 칸 너머가 보임) 가만히 둔 물체가 3–5 장 빈 자리로 보였다(시뮬 모델 깊이:
                // clutter 7 · desk 4 개가 사라짐 · 들고 감): 센서 깊이가 아니고 덮이지도 않았으면 빈 자리 장 수를 MODEL_NEED_X 배로
                // 침입체(손)가 곧 전에 덮은 물체(taken)는 그대로: 덮였다가 비는 것이 옮김의 증거
                let need = if sensor || taken { ABSENT_NEED } else { ABSENT_NEED * MODEL_NEED_X };
                let here = (o.absent_run as f32 >= ABSENT_NEED && taken || sensor && o.absent_run >= LOW_NEED) && o.present_cam.is_some_and(|c| crate::geom::norm(&crate::geom::sub(&c, pwc)) <= ABSENT_SPREAD);
                if (looked(o) || taken) && o.absent >= need && (o.absent_spread || here) {
                    // 곧 전에 위가 덮였던 물체(손이 가져감)는 carried: 다른 자리에 다시 보이면 같은 id 로 잇고, CARRY_S 뒤 gone
                    // 가만히 선 카메라 앞에서 없어진 것(here)도 누가 옮긴 것이므로 carried
                    o.state = if taken || here { "carried" } else { "gone" };
                    o.off_t = t;
                    common::info!("{}: #{} 빈 자리 {} 장(빔 {free} / {n} 칸, {})", o.state, o.id, o.absent, if here { "같은 자리 바뀜" } else { "두 자리" });
                    o.mdirty = true; // 사라진 물체가 낀 짝은 규칙이 다름
                }
            } else if hit * 2 >= n {
                o.absent = (o.absent - 1.0).max(0.0);
                (o.present_cam, o.absent_run) = (Some(*pwc), 0);
                if o.absent == 0.0 {
                    (o.absent_cam, o.absent_spread) = (None, false);
                    (o.void, o.around) = Default::default();
                }
            }
            if o.off_desk() {
                continue;
            }
            // 칸 지우기: 빔이 CELL_CARVE_N 장 쌓인 칸(그 사이 닿으면 0 부터)은 물체에서 뺀다. 이웃과 한 물체로 합쳐진 것 · 일부만 옮겨진 것도 빈 쪽만 줄어듦
            if o.settle.is_none() && !seen.contains(&o.id) && (o.cells.len() as f64) < HOLLOW * o.peak as f64 {
                (o.state, o.off_t, o.mdirty) = ("gone", t, true);
                common::info!("gone: #{} 칸 {} 가운데 {} 만 남음", o.id, o.peak, o.cells.len());
                continue;
            }
            let vote = o.free_cam.is_none_or(|c0| crate::geom::norm(&crate::geom::sub(&c0, pwc)) > 0.008);
            if vote && cls.iter().any(|c| c.3) {
                o.free_cam = Some(*pwc);
            }
            let mut del = vec![];
            for &(ck, _, _, f) in &cls {
                if f {
                    if !vote {
                        continue;
                    }
                    let e = o.free.entry(ck).or_insert(0);
                    *e += 1;
                    if *e >= CELL_CARVE_N {
                        del.push(ck);
                    }
                } else {
                    o.free.remove(&ck);
                }
            }
            if !del.is_empty() {
                carve_cells(o, &del, index, vox, sup, floor_z);
                if o.off_desk() {
                    o.off_t = t;
                    common::info!("gone: #{} 바닥 위 칸이 모두 빈 곳으로 보임", o.id);
                }
            }
        }
        // 빠른 사라짐: 센서 깊이로 옛 자리가 FAST_GONE_N 장 비어 보였고, 다른 자리에 그 물체로 이을 새 물체가 이미 있으면 바로 gone
        // (그 자리가 빈 것 + 생김새 · 크기가 맞는 새 물체 = 옮겨짐. 두 자리 · 같은 자리 다섯 장을 기다리면 손이 옮긴 물체가 30 초 가까이 두 곳에 남았다)
        for i in emptied {
            if self.objs[i].off_desk() || self.objs[i].absent < FAST_GONE_N || !(0..self.objs.len()).any(|j| self.move_pair(i, j, true).is_some()) {
                continue;
            }
            let o = &mut self.objs[i];
            (o.state, o.off_t, o.mdirty) = ("gone", t, true);
            self.fast_gone.insert(o.id);
            common::info!("gone: #{} 빈 자리 {} 장 + 다른 자리에 같은 물체(빠른 사라짐)", o.id, o.absent);
        }
        // 책상 위에 없는 물체가 있으면 장면마다 옮겨짐 잇기(들고 간 물체가 놓이자마자 같은 id 로)
        if self.objs.iter().any(|o| o.off_desk()) {
            self.link_moved();
        }
    }

    /// 옛 물체 i → 새 물체 j 옮겨짐 잇기 짝이면 생김새 점수. fast: 옛 자리가 센서 깊이로 막 비어 보인 물체(아직 gone 전이거나 빠른 길로 gone):
    /// gone 규칙(새 자리가 전에 빈 곳)을 쓰고, 관측을 더 기다리지 않는다
    fn move_pair(&self, i: usize, j: usize, fast: bool) -> Option<f32> {
        let (a, b) = (&self.objs[i], &self.objs[j]);
        if i == j {
            return None;
        }
        // 새 물체는 옛 물체를 마지막으로 본 뒤에 처음 보였어야. 손이 들고 간 물체(carried: 덮인 뒤 빈 자리)는 옛 물체보다 나중에 처음 보였으면 된다:
        // 손이 옮기는 동안 옛 물체가 손 안 검출을 받아 새 자리 조각보다 늦게까지 보인다(모델 깊이). 옛 자리에 그대로 있는 쌍둥이는 carried 가 되지 않는다.
        // 들고 간 물체의 새 자리 물체는 손이 옛 물체를 덮기 시작한 뒤에 처음 보였어야(moved_swap: 처음부터 있던 흰 머그를 파란 머그의 새 자리
        // 물체로 이어 흰 머그 id 가 사라졌다). 덮임을 못 봤으면(센서 깊이의 같은 자리 바뀜) 옛 물체보다 나중에 처음 보인 물체
        let carried = a.state == "carried" && !fast;
        let after = if carried {
            if a.cover_from.is_finite() { b.first_t >= a.cover_from - COVER_LEAD } else { b.segs.first() > a.segs.first() }
        } else {
            b.segs.first().is_some_and(|&s| s > a.look_seg)
        };
        let why = |r: &str| move_dbg(a, b, r);
        // 한 장면에 둘 다 따로 검출된 적이 있으면 서로 다른 물체(옛 자리와 새 자리에 동시에 있었음). 손이 들고 간 물체는 손 안 검출이 겹치므로 빼고
        if !carried && together_n(a, b) > 0 {
            why("같은 장면에 함께 보인 적 있음");
            return None;
        }
        if b.off_desk() || b.carry.is_some() || b.moved_from.is_some() {
            return None;
        }
        if b.n_obs < ABSENT_MIN_OBS || !after {
            // 생김새가 닮은 짝만 남김(나머지는 너무 많음)
            if best_rec(a, b).is_some_and(|x| x.0 >= MOVE_DBG_COS) {
                why(if after { "관측 부족" } else { "옛 물체보다 먼저 보임" });
            }
            return None;
        }
        // SigLIP2 이름이 둘 다 확실하면(몫 NAME_SURE 이상) 같아야. 집게 뒤로 일부만 보인 조각의 이름(머그 → 판지 · 장난감)은 확실하지 않아 막지 않는다
        if let (Some(na), Some(nb)) = (a.name(), b.name())
            && na.1 >= NAME_SURE
            && nb.1 >= NAME_SURE
            && na.0 != nb.0
        {
            why(&format!("이름 {} ≠ {}", na.0, nb.0));
            return None;
        }
        let (sa, sb) = (size_of(a), size_of(b));
        // 새 물체가 옛 물체보다 3 배 넘게 작은 축이 있으면 일부만 보인 조각(집게 뒤로 가려진 채 놓인 물체 · 방에서 한쪽만 본 새 자리): 생김새는 더 엄격히
        let piece = (0..3).all(|q| sb[q] <= 3.0 * sa[q]) && (0..3).any(|q| sb[q] * 3.0 < sa[q]);
        if !piece && (0..3).any(|q| { let r = sa[q] / sb[q].max(1e-3); !(1.0 / 3.0..=3.0).contains(&r) }) {
            why(&format!("크기 {:?} 대 {:?}", sa.map(|x| (x * 100.0).round()), sb.map(|x| (x * 100.0).round())));
            return None;
        }
        // 집게가 쥐었던 물체는 옮겨진 것을 안다: 놓은 자리 둘레에 생긴 것은 그 자리가 전에 비어 보였는지 묻지 않음(몇 cm 옮긴 물체의 새 자리는 옛 자리와 겹친다)
        let away = (a.pos[0] - b.pos[0]).hypot(a.pos[1] - b.pos[1]);
        let handled = a.held_seq > 0 && away < TOUCH_FAR;
        // 바로 옆(SLIP_FAR 안)에 생긴 닮은 것: 물체는 그대로인데 화면 귀퉁이에 걸쳐 본 첫 자리가 틀렸던 것(실물 sweep_1225: 펜치 37 mm)
        if !carried && !handled && away >= SLIP_FAR && !arrived(&self.bare, b) {
            why("새 자리가 전에 빈 곳으로 안 보임");
            return None;
        }
        // 생김새: 새 물체 기록과 옛 물체 기록의 가장 높은 코사인. 둘 다 있을 때만
        let Some((s, _)) = best_rec(a, b) else {
            why(&format!("기록 없음 {} · {}", a.gallery.len(), b.gallery.len()));
            return None;
        };
        if s < if piece { MOVE_PIECE_COS } else { MOVE_COS } {
            why(&format!("생김새 {s:.2}"));
            return None;
        }
        // 생김새가 아주 닮지 않으면(MOVE_SURE_COS 아래) 새 물체를 MOVE_WAIT_OBS 번 볼 때까지 기다림: 몇 번 본 첫 후보에 바로 잇지 않고
        // 기록 · 크기가 쌓인 뒤 가장 닮은 후보가 이기게(Office: 4–7 번 본 같은 종류 의자 · 조각에 0.74–0.81 로 잘못 이음)
        if s < MOVE_SURE_COS && b.n_obs < MOVE_WAIT_OBS && !fast {
            why("관측을 더 기다림");
            return None;
        }
        // 새 물체가 옛 물체를 다른 살아 있는 물체보다 뚜렷이 닮아야(같은 종류가 여럿인 방: 의자 · 모니터 · 노트북은 DINOv3 0.9 끼리도): 아니면 그 종류의 다른 하나일 수 있음.
        // 손이 들고 간 뒤 빈 것으로 보였던 자리에 생긴 물체는 늦게 눈에 든 다른 하나가 아니라 놓인 것이고, 제자리에 살아 있는 물체일 수도 없다: 닮은 물체가
        // 곁에 있어도 바로 잇는다(moved_swap: 흰 머그가 파란 머그와 닮아 3 초 못 이어지고, 그 사이 파란 머그가 흰 머그 새 자리로 이어질 후보가 됨)
        if !(carried && arrived(&self.bare, b))
            && let Some((k, c)) = self.objs.iter().enumerate().filter(|(k, c)| *k != j && *k != i && !c.off_desk() && c.n_obs >= ABSENT_MIN_OBS).filter_map(|(k, c)| Some((k, best_rec(c, b)?.0))).max_by(|x, y| x.1.total_cmp(&y.1))
            && c > s - MOVE_MARGIN
        {
            why(&format!("다른 물체 #{} 도 닮음 {c:.3}", self.objs[k].id));
            return None;
        }
        why("후보");
        Some(s)
    }

    /// 옮겨짐 잇기: 책상 위에 없는 물체(carried · gone)와, 그 물체를 마지막으로 본 뒤에 처음 생긴 살아 있는 물체 가운데
    /// 이름이 맞고 크기가 비슷하며(축마다 1/3–3 배: 작은 물체는 마스크가 이웃까지 번져 크기가 크게 흔들림) 사진 벡터가 닮은(cos ≥ SEM_COS) 것을 하나씩 잇는다.
    /// 사라진(gone) 물체의 짝은 처음 보이기 전에 그 자리(가운데 칸들)의 절반 이상이 맨바닥으로 보였어야 한다(전에 비어 있던 자리에 나타남):
    /// 훑는 동안 늦게 눈에 든 다른 닮은 물체(줄곧 그 자리에 있던 두 번째 머그)는 잇지 않는다. 사람이 들고 간(carried) 물체는 이 조건 없이 잇는다
    /// (들고 간 뒤에 나타난 닮은 물체가 곧 그 물체). 이으면 새 물체가 옛 id 를 받고 옛 물체 기록은 없어진다(moved_from = 옛 자리).
    /// 들고 간 지 CARRY_S 가 지나도 못 이은 물체는 gone. 반환: 이은 수
    fn link_moved(&mut self) -> usize {
        let now = self.now;
        for o in self.objs.iter_mut().filter(|o| o.state == "carried" && now - o.off_t > CARRY_S) {
            common::info!("gone: #{} 들고 간 지 {:.0} 초", o.id, now - o.off_t);
            o.state = "gone";
        }
        let mut pairs: Vec<(f32, usize, usize)> = vec![];
        // 후보 옛 물체 = 자리가 빈 것으로 보인 물체(carried · gone: 시선이 책상까지 꿰뚫음). 그 자리에 아직 물체가 보이면 off_desk 가 되지 않으므로
        // 똑같이 생긴 두 물체(쌍둥이 뚜껑)는 둘로 남는다
        for (i, a) in self.objs.iter().enumerate().filter(|(_, o)| o.off_desk() && o.n_obs >= ABSENT_MIN_OBS) {
            let fast = self.fast_gone.contains(&a.id);
            for j in 0..self.objs.len() {
                if let Some(s) = self.move_pair(i, j, fast) {
                    pairs.push((s, i, j));
                }
            }
        }
        if pairs.is_empty() {
            return 0;
        }
        pairs.sort_by(|x, y| y.0.total_cmp(&x.0).then((x.1, x.2).cmp(&(y.1, y.2))));
        // 짝 고르기: 옛 물체 하나에 새 물체 하나, 생김새 합이 가장 큰 묶음(먼저 온 짝이 다른 옛 물체의 더 맞는 새 물체를 가로채지 않게)
        let take = best_matching(&pairs);
        let used_b: FastSet<usize> = take.iter().map(|t| t.2).collect();
        // 옮긴 물체의 다른 조각: 가만히 선 카메라 앞에 집게 · 손이 놓인 물체 일부를 가리면 새 자리 물체가 둘로 갈려 보인다(moved_carry: 머그 양쪽 조각).
        // 이은 새 물체 말고도, 옛 물체 뒤에 처음 보였고(이은 짝과 같은 규칙) 옛 물체 기록과 생김새가 MOVE_PIECE_COS 이상이며 이은 물체와 합친
        // 상자가 옛 물체 크기(축마다 PIECE_GROW 배) 안인 조각은 같은 물체로 합친다
        let mut pieces: Vec<(u32, u32)> = vec![];
        for &(_, i, j) in &take {
            let (a, b) = (&self.objs[i], &self.objs[j]);
            let sa = size_of(a);
            for (k, c) in self.objs.iter().enumerate() {
                if k == i || k == j || used_b.contains(&k) || c.off_desk() || c.carry.is_some() || c.moved_from.is_some() || c.n_obs < ABSENT_MIN_OBS {
                    continue;
                }
                let after = if a.state == "carried" {
                    if a.cover_from.is_finite() { c.first_t >= a.cover_from - COVER_LEAD } else { c.segs.first() > a.segs.first() }
                } else {
                    c.segs.first().is_some_and(|&x| x > a.look_seg)
                };
                if !after || best_rec(a, c).is_none_or(|(sc, _)| sc < MOVE_PIECE_COS) {
                    continue;
                }
                let lo: V3 = std::array::from_fn(|q| (b.pos[q] - b.extent[q] / 2.0).min(c.pos[q] - c.extent[q] / 2.0));
                let hi: V3 = std::array::from_fn(|q| (b.pos[q] + b.extent[q] / 2.0).max(c.pos[q] + c.extent[q] / 2.0));
                let mut u = [hi[0] - lo[0], hi[1] - lo[1]];
                u.sort_by(|x, y| y.total_cmp(x));
                if u[0] <= PIECE_GROW * sa[0] && u[1] <= PIECE_GROW * sa[1] && hi[2] - lo[2] <= PIECE_GROW * sa[2] {
                    pieces.push((a.id, c.id));
                }
            }
        }
        // 옛 물체를 지우고 새 물체가 그 id 를 받는다: 뒤 자리부터 지워 앞 자리 번호가 밀리지 않게
        let mut drop: Vec<usize> = vec![];
        for &(s, i, j) in &take {
            let (old, new) = (&self.objs[i], &self.objs[j]);
            common::info!("moved: #{} ← #{} 생김새 {s:.2}, {:.2} m ({})", old.id, new.id, crate::geom::norm(&crate::geom::sub(&old.pos, &new.pos)), old.state);
            let (aid, apos, a_first, old_state) = (old.id, old.pos, old.first_pos, old.state);
            let (first_t, held_seq, known) = (old.first_t, old.held_seq, size_of(old));
            self.vacated.push((self.now, apos, old.extent));
            let vers = (old.stamp, old.crop_ver, old.shape_stamp, old.mesh_ver, old.n_obs);
            let (old_segs, old_hit, old_past, old_gal) = (old.segs.clone(), old.vis_hit, old.past, old.gallery.clone());
            crate::embed::merge_ids(aid, new.id);
            self.joined.insert(self.objs[j].id, aid);
            self.owns.push(crate::owned::Own::Link { new: self.objs[j].id, old: aid });
            self.joined.remove(&aid);
            let b = &mut self.objs[j];
            b.id = aid;
            // 새 자리에서 본 기록(새 시점)은 이은 물체의 기록에 더함
            let mine = std::mem::replace(&mut b.gallery, old_gal);
            add_recs(&mut b.gallery, mine);
            b.moved_from = Some(apos);
            b.moved_by = old_state;
            b.first_pos = a_first;
            // 처음 본 때 · 쥔 차례도 옛 물체 것: 새 자리에 남은 조각과 합칠 때 이 id 가 남게(keeps_id)
            (b.first_t, b.held_seq) = (first_t, held_seq);
            b.known = known;
            b.n_obs += vers.4;
            // 같은 물체의 지난 기록(본 장면 · 닿음 장면 수)도 이어 받음: 막 이은 물체가 잠깐만 보인 헛것으로 지워지지 않게.
            // 빈 장면 수는 옛 자리가 비었다는 증거(그래서 옮겨짐)라 새 자리 물체에는 넘기지 않음: 넘기면 새 자리 물체가 헛것(ghost)으로 지워짐
            // (실물 tape_forget_1222: 공중에 놓인 테이프의 빈 5 장을 받은 새 자리 테이프가 24 초 뒤 지워짐)
            b.segs.extend(old_segs);
            b.segs.sort_unstable();
            b.segs.dedup();
            b.vis_hit += old_hit;
            b.past = b.past.max(old_past);
            // 뷰어 · 파일: 같은 id 의 판 번호는 옛 것보다 크게(바뀐 파일을 다시 받음), 점 · 사진 · 모양 파일을 새로 씀
            b.stamp = b.stamp.max(vers.0) + 1;
            b.crop_ver = b.crop_ver.max(vers.1) + 1;
            b.shape_stamp = b.shape_stamp.max(vers.2) + 1;
            b.mesh_ver = b.mesh_ver.max(vers.3);
            (b.cells_saved, b.crop_saved, b.shape_saved, b.mesh_saved) = (0, b.crop_ver.wrapping_add(1), 0, 0);
            b.dirty = true;
            b.changed();
            drop.push(i);
        }
        drop.sort_unstable();
        for i in drop.into_iter().rev() {
            self.objs.remove(i);
        }
        self.reindex();
        for (aid, cid) in pieces {
            if self.join(aid, cid) {
                common::info!("moved: #{aid} 에 새 자리 조각 #{cid} 합침");
            }
        }
        take.len()
    }
}

/// 옮겨짐 잇기에서 견주는 크기: 가로 긴 변 · 짧은 변 · 높이. 앞 자리에서 더 크게 쟀으면 그 크기(집게에 가려 한쪽만 보인 자리를 거쳐도 온 크기로)
fn size_of(o: &Obj) -> [f64; 3] {
    let (x, y) = (o.extent[0], o.extent[1]);
    let e = [x.max(y), x.min(y), o.extent[2]];
    [0, 1, 2].map(|k| e[k].max(o.known[k]))
}

/// 헛것: 화면 안에서 판정한 장면 가운데 칸 대부분이 빈 곳으로 보인 장면(vis_free)이 GHOST_FREE 이상이고 검출됐거나 닿은 장면(vis_hit) 이상(깊이 번짐 조각),
/// 또는 사라짐이 된 물체 가운데 잠깐만 보인 것(검출 장면 GONE_BRIEF 아래이거나, 닿은 장면 + 검출 장면보다 빈 장면이 많음).
/// 검출 장면도 세는 까닭: 납작한 물체(젓가락 봉지 · 종이)는 칸이 책상 깊이 오차 안이라 닿음이 거의 세어지지 않아, 오래 본 물체도 치우자마자 헛것으로 잊혀
/// 새 자리와 잇지 못했다
/// 지난 실행에서 이어받은 물체는 그때 본 것(past)도 센다: 재시작하면 옮긴 물체가 새 자리와 이어지기 전에 잊혔다
fn ghost(o: &Obj) -> bool {
    let (hit, segs) = (o.vis_hit + o.past, o.segs.len() + o.past as usize);
    (o.vis_free >= GHOST_FREE && o.vis_free >= hit) || (o.off_desk() && (segs < GONE_BRIEF || o.vis_free as usize >= hit as usize + segs))
}
const GHOST_FREE: u32 = 4;
/// 자리가 비어 보인 물체의 첫 자리가 이만큼까지 틀렸을 수 있음(m)
const SLIP_FAR: f64 = 0.05;
const GONE_BRIEF: usize = 8;

/// 물체 칸 지우기: 칸을 빼고, 남은 칸이 하나도 없는 굵은 칸 지지(병합 · 짝짓기가 보는 자리)도 뺀다. 바닥 위 칸이 다 없어지면 사라짐
fn carve_cells(o: &mut Obj, del: &[u64], index: &mut KeyIndex, vox: f64, sup: f64, floor_z: f64) {
    // 몸에서도: 세계 자리가 지운 칸에 드는 몸 칸(맞추기를 기다리는 동안은 자세가 틀릴 수 있어 몸은 그대로)
    if o.settle.is_none()
        && let Some(b) = &mut o.body
    {
        let gone: FastSet<u64> = del.iter().copied().collect();
        let pose = o.pose;
        std::sync::Arc::make_mut(&mut b.cells).retain(|_, v| v.n > 0 && !gone.contains(&key(&apply(&pose, &mean(v)), vox)));
        let keep: FastSet<u64> = b.cells.values().map(|v| key(&mean(v), sup)).collect();
        b.support.retain(|k, _| keep.contains(k));
    }
    o.peak = o.peak.max(o.cells.len());
    let cells = std::sync::Arc::make_mut(&mut o.cells);
    for k in del {
        cells.remove(k);
        o.free.remove(k);
    }
    let keep: FastSet<u64> = cells.values().filter(|v| v.n > 0).map(|v| key(&[0, 1, 2].map(|j| v.sum[j] as f64 / v.n as f64), sup)).collect();
    let drop: Vec<u64> = o.support.keys().filter(|k| !keep.contains(k)).copied().collect();
    for k in drop {
        o.support.remove(&k);
        index.remove(k, o.id);
    }
    // 바닥(책상)에서 min(2 cm, 물체 높이의 3/4) 넘게 위인 칸이 하나도 안 남으면 물체가 없는 것(남은 것은 책상에 번진 마스크 칸).
    // 높이 몫: 2 cm 보다 낮은 납작한 물체(폰 · 종이 · 납작한 테이프)는 칸 하나만 깎여도 사라지던 것을 막음. 3/4 인 까닭: 바닥 가까운
    // 띠(깊이 오차 2 배 안)의 칸은 빈 곳 판정을 받지 않아, 절반이면 3 cm 마우스처럼 치운 물체가 그 띠 칸에 걸려 사라지지 않음
    let lift = GONE_LIFT.min(0.75 * o.extent[2]);
    if !cells.values().any(|v| v.n > 0 && v.sum[2] as f64 / v.n as f64 > floor_z + lift) {
        o.state = "gone";
        o.mdirty = true;
    }
    o.dirty = true;
    o.cells_saved = 0; // 점 파일을 다시
    o.changed();
}

/// 받침으로 보는 물체의 가장 짧은 가로 폭(m) · 함께 덮은 마스크에서 두 쪽 저마다의 점 몫 하한
const STACK_WIDE: f64 = 0.05;
const STACK_PART: f64 = 0.1;
/// 올라선 짝 사이에서 옮길 섞인 칸 수 하한 · 받침의 조각으로 볼 때 윗면 높이 · 가로 상자에 든 점의 몫 하한
const TIDY_MIN: usize = 8;
const FACE_IN: f64 = 0.8;

/// 읽어 온 물체가 함께 가진 장면 번호(APART_N 개): 지난 실행에서 따로 남은 물체끼리는 다시 합치지 않는다
const RESTORED_SEGS: [u32; APART_N] = [1, 2];

/// 완성 점이 관측 꼭대기 위로 나갈 수 있는 높이(m)
const SHAPE_CAP: f32 = 0.005;

/// 사라짐 판정에서 바닥 위로 칸이 남아야 하는 높이 상한(m)
const GONE_LIFT: f64 = 0.02;

/// 물체가 처음 보이기 전에 그 자리(중심 ± 크기 × 0.3 안의 맨바닥 칸들)의 절반 이상이 맨바닥으로 보였나
fn arrived(bare: &FastMap<(i32, i32), u32>, o: &Obj) -> bool {
    let Some(&first) = o.segs.first() else { return false };
    let r = |k: usize| (o.pos[k] - 0.3 * o.extent[k], o.pos[k] + 0.3 * o.extent[k]);
    let c = |x: f64| (x / BARE_CELL).floor() as i32;
    let ((x0, x1), (y0, y1)) = (r(0), r(1));
    let (mut n, mut was) = (0, 0);
    for cx in c(x0)..=c(x1) {
        for cy in c(y0)..=c(y1) {
            n += 1;
            was += bare.get(&(cx, cy)).is_some_and(|&s| s < first) as usize;
        }
    }
    was * 2 >= n
}

/// 관측 하나의 모양(지도와 무관해 관측끼리 나란히 셀 수 있음): 중심, 크기(축마다 MIN_EXT 이상), 굵은 칸 키. 중심은 축마다 중앙값, 크기는 10–90 % 폭(Fusion++ 방식):
/// 마스크 가장자리 번짐 · 깊이 튀는 점 몇 개가 중심 · 크기(같은 물체 찾기 문턱)를 끌고 가지 않게
pub struct Obs {
    pub c: V3,
    pub ext: V3,
    pub keys: FastSet<u64>,
}

impl Obs {
    pub fn new(pts: &[(V3, [u8; 3])], sup: f64) -> Obs {
    let (mut c, mut ext) = ([0.0; 3], [MIN_EXT; 3]);
    let mut v: Vec<f64> = Vec::with_capacity(pts.len());
    let at = |v: &mut Vec<f64>, q: f64| {
        let i = ((v.len() - 1) as f64 * q) as usize;
        *v.select_nth_unstable_by(i, |a, b| a.total_cmp(b)).1
    };
    for k in 0..3 {
        v.clear();
        v.extend(pts.iter().map(|(p, _)| p[k]));
        c[k] = at(&mut v, 0.5);
        ext[k] = (at(&mut v, 0.9) - at(&mut v, 0.1)).max(MIN_EXT);
    }
    // 이웃 점은 대개 같은 굵은 칸: 바로 앞과 같은 키는 다시 넣지 않음(이미 든 키 넣기는 표를 바꾸지 않으니 같은 집합·같은 차례)
    let mut ckeys: FastSet<u64> = FastSet::default();
    let mut last = None;
    for (p, _) in pts {
        let k = key(p, sup);
        if last != Some(k) {
            ckeys.insert(k);
            last = Some(k);
        }
    }
    Obs { c, ext, keys: ckeys }
    }
}

/// 물체 날 점 칸의 축마다 번호 → 칸 수: 범위와 5–95 % 자리를 칸을 다 훑지 않고
#[derive(Clone, Default)]
struct Span {
    len: usize,
    /// 축마다 첫 번호와, 거기서부터 번호마다의 칸 수(양 끝은 0 이 아님)
    lo: [i64; 3],
    n: [Vec<u32>; 3],
}

impl Span {
    fn add(&mut self, k: u64) {
        self.len += 1;
        for (j, v) in cell_no(k).into_iter().enumerate() {
            let n = &mut self.n[j];
            if n.is_empty() {
                self.lo[j] = v;
            }
            if v < self.lo[j] {
                n.splice(0..0, std::iter::repeat_n(0, (self.lo[j] - v) as usize));
                self.lo[j] = v;
            }
            let i = (v - self.lo[j]) as usize;
            if i >= n.len() {
                n.resize(i + 1, 0);
            }
            n[i] += 1;
        }
    }
    fn bounds(&self) -> Option<([i64; 3], [i64; 3])> {
        (self.len > 0).then(|| (self.lo, [0, 1, 2].map(|j| self.lo[j] + self.n[j].len() as i64 - 1)))
    }
}

/// 칸 키 → 축마다 칸 번호
fn cell_no(k: u64) -> [i64; 3] {
    [(k >> 42) & 0x1F_FFFF, (k >> 21) & 0x1F_FFFF, k & 0x1F_FFFF].map(|v| v as i64)
}

// ------------------------------------------------------------------ 병합 규칙(두 물체가 같은 것인가)

/// 중심이 크기에 비해 아주 멀면 같은 물체가 아니다(pos·extent 는 점 파일을 쓸 때만 다시 재므로 넉넉하게)
fn near_enough(a: &Obj, b: &Obj) -> bool {
    crate::geom::norm(&crate::geom::sub(&a.pos, &b.pos)) <= (crate::geom::norm(&a.extent) + crate::geom::norm(&b.extent)) / 2.0 + 0.5
}

/// 한 장면에서 따로 검출된 장면이 이만큼 있는 두 물체는 작은 조각 규칙으로만 합친다(맞닿은 같은 머그 둘 · 컵 속 펜 · 2 cm 옆 상자는 따로)
const APART_N: usize = 2;
/// 몫을 셀 때 쓰는 점 수 상한(고르게 건너뜀)
const SHAPE_SAMPLE: usize = 256;

/// 점(표본) 가운데 완성 부피 안(칸 하나 여유)인 몫
fn shape_frac<'a>(s: &Shape, pts: impl Iterator<Item = &'a V3>, n: usize) -> f32 {
    let step = n.div_ceil(SHAPE_SAMPLE).max(1);
    let (mut k, mut hit) = (0usize, 0usize);
    for p in pts.step_by(step) {
        k += 1;
        hit += s.holds(p) as usize;
    }
    if k == 0 { 1.0 } else { hit as f32 / k as f32 }
}

/// 병합용 생김새 코사인: 두 물체 기록 평균 방향끼리(둘 중 하나라도 기록이 없으면 None). 가장 높은 짝(옮김 잇기의 [`best_rec`])은
/// 기록이 여럿이면 다른 물체끼리도 높게 나와(DINOv3 선생 공간에서 다른 물체 0.7–0.9) 병합에는 평균을 쓴다
pub fn look_cos(a: &Obj, b: &Obj) -> Option<f32> {
    let mean = |o: &Obj| -> Option<Vec<f32>> {
        let r0 = o.gallery.first()?;
        let mut m = vec![0f32; r0.proto.len()];
        for r in &o.gallery {
            for (x, y) in m.iter_mut().zip(r.proto.iter()) {
                *x += y;
            }
        }
        let n = crate::ident::dot(&m, &m).sqrt().max(1e-12);
        Some(m.into_iter().map(|x| x / n).collect())
    };
    let (ma, mb) = (mean(a)?, mean(b)?);
    (ma.len() == mb.len()).then(|| crate::ident::dot(&ma, &mb))
}

/// 물체 기록과 프로토타입 p 의 가장 높은 코사인(기록이 없으면 None)
fn gallery_cos(o: &Obj, p: &[f32]) -> Option<f32> {
    o.gallery.iter().map(|r| crate::ident::dot(&r.proto, p)).reduce(f32::max)
}

/// 받침 조각으로 보는 두께(m) · 떠난 물체 상자에 더하는 둘레(m)
const SUPPORT_Z: f64 = 0.02;
const SUPPORT_PAD: f64 = 0.05;
/// 드러난 받침의 윗면은 떠난 물체의 바닥에서 이만큼(m)까지. 실물 기록에서 지운 30 번: 드러난 책상 · 매트는 테이프 바닥 + 10 mm 안, 충전기 · 상자 위는 + 22 mm 넘음
const SUPPORT_UP: f64 = 0.010;
/// 떠난 자리를 기억하는 시간(s): 그 뒤에 처음 보인 납작한 것은 새로 놓인 물체일 수 있음
const VACATE_S: f64 = 30.0;

/// 물체가 떠난 뒤 그 자리(상자 + SUPPORT_PAD)에 처음 보인 납작한 조각(두께 SUPPORT_Z 아래, 화면에 낸 물체가 아님): 물체가 가리던 받침 면
/// (책상 · 탁자 면, 테이프 구멍으로 보이던 책상)이 드러난 것이라 기억에서 지움
fn exposed_support(o: &Obj, left: &[(f64, V3, V3)]) -> bool {
    o.extent[2] < SUPPORT_Z
        && o.moved_from.is_none()
        && left.iter().any(|(t, p, e)| o.pos[2] + o.extent[2] / 2.0 <= p[2] - e[2] / 2.0 + SUPPORT_UP && *t <= o.first_t && o.first_t - t <= VACATE_S && (0..2).all(|k| (o.pos[k] - p[k]).abs() <= 0.5 * e[k] + SUPPORT_PAD))
}

/// 옮겨짐 잇기 확인 기록(PAM_PAIRDBG)에 남길 최소 생김새 코사인(관측 부족 · 순서로 거른 짝)
const MOVE_DBG_COS: f32 = 0.5;

/// 옮겨짐 잇기 확인 기록(PAM_PAIRDBG): 옛 물체 a → 새 물체 b 짝마다 거리 · DINOv3 기록 코사인 · SigLIP2 코사인 · 크기 · 이유. 같은 짝 · 같은 이유는 한 번만
fn move_dbg(a: &Obj, b: &Obj, why: &str) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static SEEN: std::sync::Mutex<Option<FastSet<(u32, u32, String)>>> = std::sync::Mutex::new(None);
    if !*ON.get_or_init(|| std::env::var_os("PAM_PAIRDBG").is_some()) {
        return;
    }
    let br = best_rec(a, b);
    // 생김새가 먼 짝(옛 물체 × 모든 새 물체)은 남기지 않음: 후보가 된 짝은 늘
    if why != "후보" && br.is_none_or(|x| x.0 < MOVE_DBG_COS) {
        return;
    }
    let kind: String = why.split(|c: char| c.is_ascii_digit() || c == '[').next().unwrap_or("").trim().to_string();
    if !SEEN.lock().unwrap().get_or_insert_with(FastSet::default).insert((a.id, b.id, kind)) {
        return;
    }
    let sig = br.and_then(|(_, ra)| Some(crate::ident::dot(a.gallery[ra].sig.as_ref()?, b.gallery.last()?.sig.as_ref()?)));
    let d = (a.pos[0] - b.pos[0]).hypot(a.pos[1] - b.pos[1]);
    let r2 = |x: f64| (x * 100.0).round() / 100.0;
    common::info!("movedbg #{} {} → #{} 거리 {:.2} m · dino {} · sig {} · 기록 {}/{} · 크기 {:?}/{:?} · 관측 {}/{}: {why}", a.id, a.state, b.id, d,
        br.map_or("-".into(), |x| format!("{:.3}", x.0)), sig.map_or("-".into(), |x| format!("{x:.3}")), a.gallery.len(), b.gallery.len(), a.extent.map(r2), b.extent.map(r2), a.n_obs, b.n_obs);
}

/// 옮겨짐 잇기의 생김새 점수: 옛 물체 a 의 기록 × 새 물체 b 의 기록 가장 높은 코사인 → (점수, a 의 기록 번호)
fn best_rec(a: &Obj, b: &Obj) -> Option<(f32, usize)> {
    let mut best: Option<(f32, usize)> = None;
    for (i, r) in a.gallery.iter().enumerate() {
        for q in &b.gallery {
            let s = crate::ident::dot(&r.proto, &q.proto);
            if best.is_none_or(|(bs, _)| s > bs) {
                best = Some((s, i));
            }
        }
    }
    best
}

/// 마스크 more 를 물체에 더함(장면 차례, 최근 것만 남김)
fn add_marks(o: &mut Obj, more: Vec<crate::cut::Mark>) {
    o.marked |= !more.is_empty();
    o.marks.extend(more);
    o.marks.sort_by_key(|m| m.seg);
    let n = o.marks.len();
    o.marks.drain(..n.saturating_sub(crate::cut::MARK_MAX));
}

/// 기록 more 를 dst 에 더함: 지금 기록들과 다른 시점(모든 코사인 < GALLERY_NEW_COS)이면 새 기록, 같은 시점이면 질이 나을 때 그 기록과 바꿈. 가득 차면 질이 가장 낮은 기록
/// (집게에 가린 몫이 크고 마스크가 작은 것)보다 나을 때 그것과 바꿈
fn add_recs(dst: &mut Vec<Rec>, more: Vec<Rec>) {
    let q = |r: &Rec| r.px as f32 * (1.0 - r.jaw);
    for r in more {
        // 같은 시점 기록이 있으면 더 나은 쪽만 남김(처음 작게 본 기록을 크게 본 기록이 바꿈)
        if let Some(i) = (0..dst.len()).find(|&i| crate::ident::dot(&dst[i].proto, &r.proto) >= GALLERY_NEW_COS) {
            if q(&dst[i]) < q(&r) {
                dst[i] = r;
            }
            continue;
        }
        if dst.len() < GALLERY_MAX {
            dst.push(r);
        } else if let Some(w) = (0..dst.len()).min_by(|&a, &b| q(&dst[a]).total_cmp(&q(&dst[b])))
            && q(&dst[w]) < q(&r)
        {
            dst[w] = r;
        }
    }
}

/// 확인용(PAM_PAIRDBG): 사라지지 않은 물체 가운데 상자가 10 cm 안인 짝마다 병합 판단에 쓰는 값
pub fn debug_pairs(m: &Memory) {
    for o in &m.objs {
        common::info!("objdbg #{} {} 관측 {} 장면 {} 첫 {} 끝 {} 빈 {} 닿음 {} 칸 {} 지지 {} 기록 {} 자리 {:?} 크기 {:?} 책상 {:.3}", o.id, o.state, o.n_obs, o.segs.len(), o.segs.first().copied().unwrap_or(0), o.last_seg,
            o.vis_free, o.vis_hit, o.cells.len(), o.support.len(), o.gallery.len(), o.pos.map(|x| (x * 1000.0).round()), o.extent.map(|x| (x * 1000.0).round()), o.desk_sum / o.desk_n.max(1) as f32);
    }
    let objs: Vec<&Obj> = m.objs.iter().filter(|o| !o.off_desk()).collect();
    for (i, a) in objs.iter().enumerate() {
        for b in &objs[i + 1..] {
            let gap = box_gap(a, b);
            if gap > 0.1 {
                continue;
            }
            let (ovl, adj, iou) = surface(a, b);
            common::info!("pair #{}({} 회 칸 {}) #{}({} 회 칸 {}): 틈 {:.0} mm · 표면 겹침 {ovl:.2} 맞닿음 {adj:.2} IoU {iou:.2} · 함께 {} · 생김새 {}",
                a.id, a.n_obs, a.support.len(), b.id, b.n_obs, b.support.len(), gap * 1000.0, together_n(a, b), look_cos(a, b).map_or("-".to_string(), |v| format!("{v:.2}")));
        }
    }
}

/// 공유 표면: 작은 쪽(지지 칸 수) 굳은 칸 가운데 큰 쪽 칸과 같은 몫 · 같거나 이웃(26)인 몫, 두 지지 칸의 IoU
fn surface(a: &Obj, b: &Obj) -> (f32, f32, f32) {
    let (s, l) = if a.support.len() <= b.support.len() { (a, b) } else { (b, a) };
    let sc = s.solid();
    if sc.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let same = sc.iter().filter(|k| l.support.contains_key(k)).count();
    let adj = sc.iter().filter(|&&k| (0..27).any(|d| l.support.contains_key(&nbr(k, [d % 3 - 1, d / 3 % 3 - 1, d / 9 - 1])))).count();
    let inter = s.support.keys().filter(|k| l.support.contains_key(k)).count();
    let iou = inter as f32 / (s.support.len() + l.support.len() - inter).max(1) as f32;
    (same as f32 / sc.len() as f32, adj as f32 / sc.len() as f32, iou)
}

/// 두 물체를 합칠 때 a 의 id 가 남는가: 가장 최근에 집게가 쥔 물체, 그다음 먼저 생긴 물체(first_t), 같으면 많이 본 물체.
/// 동적 씬그래프에서 옮긴 물체 id 가 합치기로 바뀌지 않게(실물 pam-arm move: 나른 테이프 O23 이 놓은 자리 조각 O29 에 합쳐져 O29 가 됨)
fn keeps_id(a: &Obj, b: &Obj) -> bool {
    if a.held_seq != b.held_seq {
        return a.held_seq > b.held_seq;
    }
    if a.first_t != b.first_t {
        return a.first_t < b.first_t;
    }
    a.n_obs >= b.n_obs
}

/// 두 물체가 같은 것인가(TrackGraph 식, 신호 둘: 공유 3D 표면 + 등뼈 생김새).
/// - 한 장면에 따로 검출된 장면이 APART_N 이상인 짝은 다른 물체(분할이 둘로 본 것을 트랙이 둘로 이었다).
/// - 공유 표면: 작은 쪽 굳은 칸의 SURF_OVL 이상이 큰 쪽 칸과 같고 생김새 코사인 SAME_COS 이상(생김새가 없으면 지지 칸 IoU SURF_IOU 이상).
/// - 맞닿은 표면: 작은 쪽 굳은 칸의 ADJ_OVL 이상이 큰 쪽 칸 이웃(2 cm 안)이고 생김새 코사인 ADJ_COS 이상이며 합친 상자가 책상 물체 하나(PIECE_MAX) 안.
/// 쥔 물체는 놓을 때까지 합치지 않는다
fn same_thing(a: &Obj, b: &Obj, vox: f64) -> bool {
    if a.carry.is_some() || b.carry.is_some() {
        return false;
    }
    // 들고 간 · 사라진 물체는 병합으로 되살리지 않는다: 그 자리에 놓인 다른 물체(바꿔 놓은 닮은 머그)를 옛 물체로 삼았다(moved_swap).
    // 되살림은 생김새 기록을 견주는 옮김 잇기(link_moved)로만
    if a.off_desk() || b.off_desk() {
        return false;
    }
    // 두 물체 상자 사이 틈(축마다 떨어진 거리의 최댓값): 굵은 칸(지지 칸)의 이웃은 칸 하나 너머까지 닿아 45 mm 떨어진 두 물체도 '맞닿음 1.00' 이었다
    // (sim twin: 파란 병뚜껑과 45 mm 옆 파란 상자가 한 물체 147 mm 로). 어느 규칙이든 틈이 GAP_ANY 를 넘으면 두 물체
    let gap = raw_gap(a, b, vox);
    if gap > GAP_ANY {
        return false;
    }
    // 맞닿음: 날 점 칸(vox) 사이 거리가 GAP_TOUCH 안인 칸 짝이 있음
    let touching = gap <= GAP_TOUCH && cells_within(a, b, vox, GAP_TOUCH);
    let (ovl, adj, iou) = surface(a, b);
    let cos = look_cos(a, b);
    // 솟은 물체: 한쪽이 다른 쪽 윗면 언저리(RIM_LOW 아래까지)에서 시작해 그 윗면보다 RIM_OUT 넘게 솟았고 생김새가 아주 닮지는 않으면(RIM_COS 미만) 두 물체
    // (clutter gt: 흰 머그 안에 세운 크레용 상자의 테 위 부분 조각들이 머그 옆면 조각에 붙었다). 손잡이 · 바퀴 같은 부분은 그 물체 윗면 위로 솟지 않는다
    for (lo, hi) in [(a, b), (b, a)] {
        let top = |o: &Obj| o.pos[2] + o.extent[2] / 2.0;
        let bottom = |o: &Obj| o.pos[2] - o.extent[2] / 2.0;
        if bottom(hi) >= top(lo) - RIM_LOW && top(hi) > top(lo) + RIM_OUT && cos.is_none_or(|c| c < RIM_COS) {
            return false;
        }
    }
    // 안에 든 조각: 작은 쪽 굳은 칸 거의 다(NEST_OVL)가 큰 쪽 칸이고 생김새가 아주 닮음(NEST_COS) — 분할이 한 장면에 물체 전체와 그 일부(손잡이 ·
    // 안쪽 · 뚜껑)를 함께 내 '함께 보인 짝'이 되어도 한 물체. 함께 보인 다른 물체는 생김새가 이만큼 닮지 않는다(mix2: 같은 물체 0.85–0.94, 다른 물체 ≤ 0.78)
    // 작은 쪽 중심이 큰 쪽 가로 상자 안이어야 하고, 큰 쪽이 납작한 판(높이가 가로 짧은 변의 SHEET_RATIO 미만)이면 생김새가 아주 닮아야(SHEET_COS):
    // 책상 위 종이 · 봉지는 위에서 보면 옆 물체와 칸을 많이 나눠 종이가 면도기 · 종이 · 상자를 사슬로 먹었다(실물 책상 354 × 174 mm)
    let (big, small) = if a.support.len() >= b.support.len() { (a, b) } else { (b, a) };
    let within_big = (0..2).all(|k| (small.pos[k] - big.pos[k]).abs() <= big.extent[k] / 2.0);
    let sheet = big.extent[2] < SHEET_RATIO * big.extent[0].min(big.extent[1]);
    // 옆으로 자라는 안에 든 조각: 합친 가로 상자의 긴 변이 큰 쪽 긴 변의 GROW_MAX 배를 넘으면 생김새가 아주 닮아야(GROW_COS). 이 규칙은 함께 보인 짝도
    // 합치므로, 하얀 책상 위 종이 · 봉지 · 면도기가 이 규칙을 타고 한 물체(354 × 174 mm)로 사슬처럼 자랐다(실물 merge_nest_1221)
    let grow = {
        let u = [0, 1].map(|k| (a.pos[k] + a.extent[k] / 2.0).max(b.pos[k] + b.extent[k] / 2.0) - (a.pos[k] - a.extent[k] / 2.0).min(b.pos[k] - b.extent[k] / 2.0));
        u[0].max(u[1]) > GROW_MAX * big.extent[0].max(big.extent[1])
    };
    if let Some(c) = cos
        && ovl >= NEST_OVL
        && c >= if sheet { SHEET_COS } else if grow { GROW_COS } else { NEST_COS }
        && within_big
        && a.n_obs.min(b.n_obs) >= MERGE_OBS
    {
        common::info!("merge(nest): #{}({} 회) {:?} + #{}({} 회) {:?} 표면 겹침 {ovl:.2} 생김새 {c:.2} · 크기 {:?} · {:?}", a.id, a.n_obs, a.pos.map(|x| (x * 1000.0).round()), b.id, b.n_obs, b.pos.map(|x| (x * 1000.0).round()), a.extent.map(|x| (x * 1000.0).round()), b.extent.map(|x| (x * 1000.0).round()));
        return true;
    }
    // 같은 표면: 작은 쪽 점이 거의 다 큰 쪽 점 위에 있으면 생김새 · 따로 잡힌 횟수와 상관없이 한 물체(두 물체가 같은 자리를 차지할 수 없다).
    // 납작한 판 위의 얇은 물체(종이 위 봉지 · 케이블)도 판의 점 가까이에 있으므로 판은 거꾸로도 겹쳐야 한다
    if a.n_obs.min(b.n_obs) >= MERGE_OBS {
        let on = on_surface(small, big, vox);
        if on >= SAME_ON && (!sheet || on_surface(big, small, vox) >= SAME_BACK) {
            common::info!("merge(same place): #{}({} 회) + #{}({} 회) 표면 위 {on:.2} · 크기 {:?} · {:?}", a.id, a.n_obs, b.id, b.n_obs, a.extent.map(|x| (x * 1000.0).round()), b.extent.map(|x| (x * 1000.0).round()));
            return true;
        }
    }
    if together_n(a, b) >= APART_N {
        return false;
    }
    // 납작한 판(종이 · 봉지 · 눕힌 볼트)에는 어느 규칙으로든 아주 닮은 것만 합침(SHEET_COS): 위에서 보면 판은 옆 · 위의 물체와 칸을 많이 나눠
    // 실물 책상에서 종이(209 × 237 mm)가 옆 테이프 롤을, 볼트가 옆 조각을 먹었다(desk_1222)
    if sheet && cos.is_some_and(|c| c < SHEET_COS) {
        return false;
    }
    // 생김새로 합치는 짝은 둘 다 MERGE_OBS 번 이상 본 뒤에만(TrackGraph: 새 물체는 몇 장 본 뒤 병합): 한 장 본 새 조각이 옆 물체에 바로 붙어
    // 물체가 사슬로 커지던 것(mix2 머그 + 필통 34 cm)
    if cos.is_some() && a.n_obs.min(b.n_obs) < MERGE_OBS {
        return false;
    }
    let (big, small) = if a.support.len() >= b.support.len() { (a, b) } else { (b, a) };
    let vol = shape_cover(big, small).unwrap_or(0.0);
    let ok = match cos {
        Some(c) => (touching && ovl >= SURF_OVL && c >= SAME_COS) || (touching && adj >= ADJ_OVL && c >= if a.n_obs.min(b.n_obs) >= ADJ_OLD { ADJ_OLD_COS } else { ADJ_COS } && small.solid().len() >= 3 && within(&union_ext(a, b), PIECE_MAX)) || (vol >= VOL_IN && c >= VOL_COS && within(&union_ext(a, b), PIECE_MAX)),
        None => iou >= SURF_IOU || (vol >= VOL_IN && within(&union_ext(a, b), PIECE_MAX)),
    };
    if ok {
        common::info!("merge: #{}({} 회) {:?} + #{}({} 회) {:?} 표면 겹침 {ovl:.2} 맞닿음 {adj:.2} IoU {iou:.2} 생김새 {} · 크기 {:?} · {:?}", a.id, a.n_obs, a.pos.map(|x| (x * 1000.0).round()), b.id, b.n_obs, b.pos.map(|x| (x * 1000.0).round()), cos.map_or("-".to_string(), |c| format!("{c:.2}")), a.extent.map(|x| (x * 1000.0).round()), b.extent.map(|x| (x * 1000.0).round()));
    }
    ok
}

/// 같은 표면으로 보는 거리(m, 깊이 잡음)와 작은 쪽 점이 큰 쪽 위에 있는 몫, 큰 쪽이 납작할 때 거꾸로의 몫.
/// 기억 폴더 123 개: 한 물체의 두 기록(테이프 · 컵)은 0.93–1.00 · 0.49–0.55, 종이 위 건전지는 0.90 · 0.03
const SAME_D: f64 = 0.005;
const SAME_ON: f64 = 0.92;
const SAME_BACK: f64 = 0.5;

/// a 의 점(칸 평균) 가운데 b 의 점이 SAME_D 안에 있는 몫
fn on_surface(a: &Obj, b: &Obj, vox: f64) -> f64 {
    let mean = |v: &OV| -> V3 { let n = v.n.max(1) as f64; [0, 1, 2].map(|k| v.sum[k] as f64 / n) };
    let n = (SAME_D / vox).ceil() as i64;
    let near = |k: u64, p: V3| {
        (-n..=n).any(|x| (-n..=n).any(|y| (-n..=n).any(|z| b.cells.get(&nbr(k, [x, y, z])).is_some_and(|v| {
            let q = mean(v);
            (0..3).map(|i| (p[i] - q[i]).powi(2)).sum::<f64>() < SAME_D * SAME_D
        }))))
    };
    a.cells.iter().filter(|(k, v)| near(**k, mean(v))).count() as f64 / a.cells.len().max(1) as f64
}

/// b 의 점(칸 평균) 가운데 a 의 완성 부피 안(칸 하나 여유)인 몫. a 에 완성 모양이 없으면 None
fn shape_cover(a: &Obj, b: &Obj) -> Option<f32> {
    let s = a.shape.as_ref()?;
    let pts: Vec<V3> = b.cells.values().map(|v| { let n = v.n.max(1) as f64; [v.sum[0] as f64 / n, v.sum[1] as f64 / n, v.sum[2] as f64 / n] }).collect();
    Some(shape_frac(s, pts.iter(), pts.len()))
}

/// 굵은 칸 키의 이웃(칸 d 만큼 옮긴 키)
pub fn nbr(k: u64, d: [i64; 3]) -> u64 {
    let f = |s: u32, dv: i64| ((((k >> s) & 0x1F_FFFF) as i64 + dv) as u64) & 0x1F_FFFF;
    (f(42, d[0]) << 42) | (f(21, d[1]) << 21) | f(0, d[2])
}

/// 두 물체 상자를 합친 크기(큰 순서)
fn union_ext(a: &Obj, b: &Obj) -> [f64; 3] {
    let mut e = [0, 1, 2].map(|k| (a.pos[k] + a.extent[k] / 2.0).max(b.pos[k] + b.extent[k] / 2.0) - (a.pos[k] - a.extent[k] / 2.0).min(b.pos[k] - b.extent[k] / 2.0));
    e.sort_by(|x, y| y.total_cmp(x));
    e
}

/// 큰 순서 크기 e 가 상한 lim(큰 순서) 안
fn within(e: &[f64; 3], lim: [f64; 3]) -> bool {
    (0..3).all(|k| e[k] <= lim[k])
}

/// 기록의 면에 놓였다고 보는 거리 = 깊이 오차(m, 카메라 거리에 비례하는 몫; 빈 자리 판정과 같은 값)
const SURF_TOL: (f64, f64) = (0.004, 0.01);

/// 한 장면에서 기억에 넣을 검출 하나: 마스크 안 점 · 색, 카메라 거리(m), 생김새
pub struct Det<'a> {
    pub pts: &'a [(V3, [u8; 3])],
    pub dist: f64,
    pub look: Option<&'a crate::ident::Look>,
}


/// 맞닿은 조각을 한 물체로 합칠 때 합친 상자 상한(m, 큰 순서): 책상 물체(프라이팬 손잡이까지 · 시리얼 상자 높이)
pub const PIECE_MAX: [f64; 3] = [0.40, 0.30, 0.30];

/// 날 점 칸(크기 vox) 범위: 축마다 칸 번호 최소 · 최대
fn cell_bounds(o: &Obj) -> Option<([i64; 3], [i64; 3])> {
    o.span().bounds()
}

/// 두 물체 날 점 칸 범위 사이 틈(m, 축마다 떨어진 거리의 최댓값). 칸이 없으면 상자 틈
fn raw_gap(a: &Obj, b: &Obj, vox: f64) -> f64 {
    match (cell_bounds(a), cell_bounds(b)) {
        (Some((al, ah)), Some((bl, bh))) => (0..3).map(|j| ((bl[j] - ah[j]).max(al[j] - bh[j]) - 1).max(0) as f64 * vox).fold(0.0, f64::max),
        _ => box_gap(a, b),
    }
}

/// 작은 쪽 날 점 칸 가운데 하나라도 큰 쪽 칸에서 dist 안인가(칸 vox 단위 이웃을 찾아봄)
fn cells_within(a: &Obj, b: &Obj, vox: f64, dist: f64) -> bool {
    let (s, l) = if a.cells.len() <= b.cells.len() { (a, b) } else { (b, a) };
    let r = (dist / vox).ceil().max(1.0) as i64;
    let sh = |k: u64, d: [i64; 3]| {
        let f = |o: u32, dv: i64| ((((k >> o) & 0x1F_FFFF) as i64 + dv) as u64) & 0x1F_FFFF;
        (f(42, d[0]) << 42) | (f(21, d[1]) << 21) | f(0, d[2])
    };
    s.cells.keys().any(|&k| (-r..=r).any(|x| (-r..=r).any(|y| (-r..=r).any(|z| l.cells.contains_key(&sh(k, [x, y, z]))))))
}

/// 짝 묶음: (점수 > 0, 옛 물체 자리, 새 물체 자리) 가운데 옛 · 새가 겹치지 않고 점수 합이 가장 큰 묶음(할당 문제, 헝가리안)
fn best_matching(pairs: &[(f32, usize, usize)]) -> Vec<(f32, usize, usize)> {
    let uniq = |f: fn(&(f32, usize, usize)) -> usize| { let mut v: Vec<usize> = pairs.iter().map(f).collect(); v.sort_unstable(); v.dedup(); v };
    let (rows, cols) = (uniq(|p| p.1), uniq(|p| p.2));
    // 옛 물체마다 "짝 없음" 열 하나(점수 0)
    let (n, m) = (rows.len(), cols.len() + rows.len());
    let mut cost = vec![vec![0.0f64; m + 1]; n + 1];
    for &(s, i, j) in pairs {
        cost[rows.binary_search(&i).unwrap() + 1][cols.binary_search(&j).unwrap() + 1] = -(s as f64);
    }
    let (mut u, mut v, mut p, mut way) = (vec![0.0f64; n + 1], vec![0.0f64; m + 1], vec![0usize; m + 1], vec![0usize; m + 1]);
    for i in 1..=n {
        p[0] = i;
        let (mut j0, mut minv, mut used) = (0, vec![f64::INFINITY; m + 1], vec![false; m + 1]);
        loop {
            used[j0] = true;
            let (i0, mut delta, mut j1) = (p[j0], f64::INFINITY, 0);
            for j in 1..=m {
                if !used[j] {
                    let c = cost[i0][j] - u[i0] - v[j];
                    if c < minv[j] {
                        (minv[j], way[j]) = (c, j0);
                    }
                    if minv[j] < delta {
                        (delta, j1) = (minv[j], j);
                    }
                }
            }
            for j in 0..=m {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        while j0 != 0 {
            p[j0] = p[way[j0]];
            j0 = way[j0];
        }
    }
    let mut out: Vec<(f32, usize, usize)> = (1..=cols.len()).filter(|&j| p[j] > 0 && cost[p[j]][j] < 0.0).map(|j| (-cost[p[j]][j] as f32, rows[p[j] - 1], cols[j - 1])).collect();
    out.sort_by_key(|t| (t.1, t.2));
    out
}

/// 두 물체 상자 사이 틈(m): 축마다 떨어진 거리(겹치면 0)의 최댓값
fn box_gap(a: &Obj, b: &Obj) -> f64 {
    (0..3).map(|k| ((a.pos[k] - b.pos[k]).abs() - 0.5 * (a.extent[k] + b.extent[k])).max(0.0)).fold(0.0, f64::max)
}

/// 두 물체가 한 장면에 따로 검출된 장면 수(두 장면 목록에 같은 번호, 두 마스크가 겹친 장면은 뺌)
fn together_n(a: &Obj, b: &Obj) -> usize {
    let (x, y) = (&a.segs, &b.segs);
    let (mut i, mut j, mut n) = (0, 0, 0);
    while i < x.len() && j < y.len() {
        match x[i].cmp(&y[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                if a.nested.binary_search(&(x[i], b.id)).is_err() && b.nested.binary_search(&(x[i], a.id)).is_err() {
                    n += 1;
                }
                i += 1;
                j += 1;
            }
        }
    }
    n
}

#[cfg(test)]
#[path = "maps_bench.rs"]
mod bench;

#[cfg(test)]
mod tests {
    use super::*;

    /// x0 부터 nx 칸 × 5 × 5 칸(4 cm) 덩어리 한 번 관측(장면 하나)
    fn block(m: &mut Memory, x0: i32, nx: i32) -> u32 {
        m.n_seg += 1;
        obs(m, x0, nx)
    }

    /// block 과 같은 덩어리 관측을 지금 장면에 하나 더(장면 번호를 올리지 않음 = 같은 장면의 다른 검출)
    fn obs(m: &mut Memory, x0: i32, nx: i32) -> u32 {
        let mut pts = vec![];
        for x in x0..x0 + nx {
            for y in 0..5 {
                for z in 0..5 {
                    // x 로는 1 cm 간격 넷(맞붙은 덩어리의 날 점이 1 cm 안): 칸 가운데 하나만 두면 맞붙은 덩어리도 4 cm 떨어져 보임
                    for dx in [0.005, 0.015, 0.025, 0.035] {
                        pts.push(([x as f64 * 0.04 + dx, y as f64 * 0.04 + 0.02, z as f64 * 0.04 + 0.02], [128u8, 128, 128]));
                    }
                }
            }
        }
        m.update(0.9, &pts, 1.0, 0.0, 1, || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, None, None)
    }

    /// obs 와 같고 생김새(프로토타입) v 를 함께 넣음(장면 번호를 올림)
    fn seen_as(m: &mut Memory, x0: i32, nx: i32, v: &[f32]) -> u32 {
        m.n_seg += 1;
        let mut pts = vec![];
        for x in x0..x0 + nx {
            for y in 0..5 {
                for z in 0..5 {
                    // x 로는 1 cm 간격 넷(맞붙은 덩어리의 날 점이 1 cm 안): 칸 가운데 하나만 두면 맞붙은 덩어리도 4 cm 떨어져 보임
                    for dx in [0.005, 0.015, 0.025, 0.035] {
                        pts.push(([x as f64 * 0.04 + dx, y as f64 * 0.04 + 0.02, z as f64 * 0.04 + 0.02], [128u8, 128, 128]));
                    }
                }
            }
        }
        let l = crate::ident::Look { track: 0, proto: Some(v.to_vec().into()), jaw: 0.0, px: 5000, sig: None };
        m.update(0.9, &pts, 1.0, 0.0, 1, || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, None, Some(&l))
    }

    /// 길이 1 인 2 차원 생김새: 첫 축과의 코사인이 c
    fn at_cos(c: f32) -> Vec<f32> {
        vec![c, (1.0 - c * c).max(0.0).sqrt()]
    }


    #[test]
    fn held_object_moves_rigidly_and_is_released() {
        // 쥔 물체: 칸 · 자리가 쥔 자세의 바뀜(돌림 포함)만큼 통째로 옮겨지고, 그동안 관측 맞추기에서 빠지며, 놓으면 보통 물체로
        let mut m = Memory::new(0.012, 0.04);
        let id = block(&mut m, 0, 5);
        let i = m.at[&id] as usize;
        let (p0, e0, n0) = (m.objs[i].pos, m.objs[i].extent, m.objs[i].cells.len());
        let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(m.hold(id, (eye, p0)));
        assert_eq!(m.objs[i].state, "held");
        // z 축으로 90° 돌리며 0.2 m 들어 올림
        let rz = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        let up = [p0[0], p0[1], p0[2] + 0.2];
        for _ in 0..3 {
            m.carry_to(id, (rz, up));
        }
        let o = &m.objs[i];
        assert!((o.pos[2] - up[2]).abs() < 1e-6 && (o.pos[0] - up[0]).abs() < 1e-6, "{:?}", o.pos);
        // 크기는 돌린 점으로 다시 잼: 점 간격(3 cm) 하나 안
        assert!((o.extent[0] - e0[1]).abs() < 0.031 && (o.extent[1] - e0[0]).abs() < 0.031, "{:?} {:?}", o.extent, e0);
        // 돌리면 칸이 다시 나뉘어 몇 개 합쳐질 수 있음
        assert!(o.cells.len() * 10 >= n0 * 8, "{} / {n0}", o.cells.len());
        assert!(o.cells.values().all(|v| v.sum[2] / v.n as f32 > up[2] as f32 - 0.2));
        // 쥔 동안 같은 자리 관측은 쥔 물체에 붙지 않는다
        let n = m.objs.len();
        block(&mut m, 0, 5);
        assert_eq!(m.objs.len(), n + 1);
        m.release(id);
        let o = &m.objs[m.at[&id] as usize];
        assert_eq!(o.state, "seen");
        assert!(o.carry.is_none());
    }

    #[test]
    fn held_object_takes_its_other_piece() {
        // 한 물건이 두 물체(몸통 cup · 옆 조각 sponge)로 기억됨: 조각을 쥔 물체에 합치면 칸이 쥔 순간 틀에서 합쳐져 함께 옮겨지고, 조각은 지워진다
        let mut m = Memory::new(0.012, 0.04);
        let body = block(&mut m, 0, 3);
        block(&mut m, 0, 3);
        block(&mut m, 0, 3);
        let piece = block(&mut m, 4, 2);
        let n_body = m.objs[m.at[&body] as usize].cells.len();
        let n_piece = m.objs[m.at[&piece] as usize].cells.len();
        let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let p0 = m.objs[m.at[&body] as usize].pos;
        assert!(m.hold(body, (eye, p0)));
        let up = [p0[0], p0[1], p0[2] + 0.3];
        m.carry_to(body, (eye, up));
        // 조각은 아직 옛 자리: 쥔 순간 틀로 합쳐 지금 자세(0.3 m 위)로 옮겨져야 함
        assert!(m.join_held(body, piece));
        assert!(!m.at.contains_key(&piece));
        let o = &m.objs[m.at[&body] as usize];
        assert_eq!(o.state, "held");
        assert!(o.cells.len() + 2 >= n_body + n_piece, "{} {} {}", o.cells.len(), n_body, n_piece);
        assert!(o.cells.values().all(|v| v.sum[2] / v.n as f32 > 0.25), "조각도 들려야 함");
        m.release(body);
        let o = &m.objs[m.at[&body] as usize];
        assert_eq!(o.state, "seen");
        // 쥐기 전 합치기: 맞닿았지만 생김새가 달라 따로 잡힌 조각도 부르는 쪽이 같은 물건이라 하면 하나로, 상태 그대로
        let mut m = Memory::new(0.012, 0.04);
        let a = seen_as(&mut m, 0, 3, &at_cos(1.0));
        seen_as(&mut m, 0, 3, &at_cos(1.0));
        let b = seen_as(&mut m, 3, 2, &at_cos(0.0));
        assert_ne!(a, b);
        assert!(m.join(a, b));
        assert_eq!(m.objs.len(), 1);
        assert_eq!(m.objs[0].state, "seen");
    }







    #[test]
    fn same_frame_detections_stay_apart() {
        // 한 장면의 두 검출은 굵은 칸이 조금 겹쳐도(40 %) 다른 물체: 앞 검출이 만든 물체에 뒤 검출을 붙이지 않는다(테이프 옆 그릇)
        let mut m = Memory::new(0.012, 0.04);
        let a = block(&mut m, 0, 5);
        let b = obs(&mut m, 3, 5);
        assert_ne!(a, b);
        // 다음 장면의 같은 관측은 앞 물체에 붙는다
        assert_eq!(block(&mut m, 0, 5), a);
    }

    #[test]
    fn ghost_and_brief_gone_objects_are_forgotten() {
        let fresh = |n: usize| {
            let mut m = Memory::new(0.012, 0.04);
            for _ in 0..n {
                block(&mut m, 0, 5);
            }
            m
        };
        // 화면 안에서 빈 곳으로 보인 장면이 닿은 장면 이상(깊이 번짐 조각): 지움
        let mut m = fresh(12);
        (m.objs[0].vis_free, m.objs[0].vis_hit) = (5, 4);
        assert_eq!(m.prune(0.0), 1);
        // 빈 장면이 적으면 남김
        let mut m = fresh(12);
        (m.objs[0].vis_free, m.objs[0].vis_hit) = (3, 1);
        assert_eq!(m.prune(0.0), 0);
        // 사라짐이 된 물체: 잠깐(GONE_BRIEF 장면 아래) 본 것은 지우고, 오래 본 것은 사라짐으로 남김(옮겨짐 잇기)
        let mut m = fresh(5);
        (m.objs[0].state, m.objs[0].vis_free, m.objs[0].vis_hit) = ("gone", 3, 20);
        assert_eq!(m.prune(0.0), 1);
        let mut m = fresh(12);
        (m.objs[0].state, m.objs[0].vis_free, m.objs[0].vis_hit) = ("gone", 3, 20);
        assert_eq!(m.prune(0.0), 0);
        // 납작한 물체: 닿음이 거의 없어도 오래 검출했으면 남김(실물 젓가락 봉지: 검출 132 장면, 빈 3, 닿음 2)
        let mut m = fresh(12);
        (m.objs[0].state, m.objs[0].vis_free, m.objs[0].vis_hit) = ("gone", 3, 2);
        assert_eq!(m.prune(0.0), 0);
    }





    #[test]
    fn adopt_ids_keeps_ids_unique() {
        // 다시 쌓은 기억: 짝 없는 물체가 받은 id(5)를 다른 물체가 옛 기억에서 이어받으면, 짝 없는 쪽이 새 id 를 받는다
        let mut old = Memory::new(0.012, 0.04);
        old.next = 5;
        block(&mut old, 0, 3);
        let mut m = Memory::new(0.012, 0.04);
        m.next = 5;
        block(&mut m, 20, 3);
        block(&mut m, 0, 3);
        assert_eq!(m.adopt_ids(&old), 1);
        let ids: FastSet<u32> = m.objs.iter().map(|o| o.id).collect();
        assert_eq!(ids.len(), 2);
        assert!(m.next > *ids.iter().max().unwrap());
    }



    struct Rng(u64);
    impl Rng {
        fn f(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// 상자(중심 c, 변 s) 겉면의 점 n 개, 색은 상자마다 하나
    fn box_pts(r: &mut Rng, c: V3, s: V3, n: usize, col: [u8; 3]) -> Vec<(V3, [u8; 3])> {
        (0..n)
            .map(|_| {
                let ax = (r.f() * 3.0) as usize % 3;
                let mut p = [0.0; 3];
                for k in 0..3 {
                    p[k] = c[k] + s[k] * if k == ax { if r.f() < 0.5 { -0.5 } else { 0.5 } } else { r.f() - 0.5 };
                }
                (p, col)
            })
            .collect()
    }

    /// 색인 · 중심 칸 · 자리 표가 물체와 맞는지(처음부터 다시 만든 것과 같은지)
    fn check_index(m: &Memory) {
        let mut want: FastMap<u64, Vec<u32>> = FastMap::default();
        for o in &m.objs {
            for k in o.support.keys() {
                want.entry(*k).or_default().push(o.id);
            }
            assert_eq!(m.at[&o.id] as usize, m.objs.iter().position(|p| p.id == o.id).unwrap());
            assert_eq!(o.gcell, gcell(&o.pos), "O{} 중심 칸", o.id);
            assert!(m.centers.0[&o.gcell].contains(&o.id));
        }
        assert_eq!(m.at.len(), m.objs.len());
        assert_eq!(m.centers.0.values().map(|v| v.len()).sum::<usize>(), m.objs.len());
        assert_eq!(m.index.one.iter().map(|s| s.len()).sum::<usize>(), want.len());
        for (k, v) in &mut want {
            let mut got = vec![];
            m.index.each(*k, |id| got.push(id));
            got.sort_unstable();
            v.sort_unstable();
            assert_eq!(&got, v, "칸 {k:x}");
        }
    }

    /// 흩어진 물체 여럿을 여러 번 보고(일부는 같은 물체를 어긋나게 둘로 잡음 · 일부는 이름이 다름) 사라짐 표시도 섞은 기억
    fn scene(seed: u64, n: usize) -> (Memory, Rng) {
        let mut r = Rng(seed);
        let mut m = Memory::new(0.012, 0.04);
        let side = (n as f64).sqrt().ceil() as usize;
        let objs: Vec<(V3, V3, [u8; 3])> = (0..n)
            .map(|i| {
                let c = [(i % side) as f64 * 0.7 + r.f() * 0.2, (i / side) as f64 * 0.7 + r.f() * 0.2, 0.5 + r.f() * 0.3];
                let s = [0.1 + r.f() * 0.4, 0.1 + r.f() * 0.4, 0.1 + r.f() * 0.4];
                (c, s, [(r.f() * 255.0) as u8, (r.f() * 255.0) as u8, (r.f() * 255.0) as u8])
            })
            .collect();
        for t in 0..4 * n {
            let (c, s, col) = objs[(r.f() * n as f64) as usize % n];
            // 가끔 크게 어긋난 관측(같은 물체를 따로 잡음)
            let j = if r.f() < 0.15 { 0.12 } else { 0.02 };
            let c = [c[0] + (r.f() - 0.5) * j, c[1] + (r.f() - 0.5) * j, c[2] + (r.f() - 0.5) * j];
            let pts = box_pts(&mut r, c, s, 600, col);
            m.n_seg += 1;
            m.update(0.5 + r.f() as f32 * 0.5, &pts, 1.0, t as f64 * 0.1, 1, || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, None, None);
            if r.f() < 0.02 {
                let i = (r.f() * m.objs.len() as f64) as usize % m.objs.len();
                m.objs[i].state = "gone";
                m.objs[i].mdirty = true;
            }
        }
        (m, r)
    }

    #[test]
    fn cell_span_counts_like_the_cells() {
        // 관측 · 병합 · 칸 지우기를 섞은 뒤에도 이어 센 [`Span`] 이 칸을 처음부터 센 것과 같음
        let (m, _) = scene(9, 20);
        for o in &m.objs {
            let mut fresh = Span::default();
            o.cells.keys().for_each(|k| fresh.add(*k));
            assert_eq!((o.span().len, o.span().lo, &o.span().n), (fresh.len, fresh.lo, &fresh.n));
        }
    }

    #[test]
    fn index_follows_the_objects() {
        for seed in [1u64, 2] {
            let (mut m, _) = scene(seed, 40);
            check_index(&m);
            // 물체를 바꾼 뒤(병합 · 지우기 · 위치 다시 재기)에도 색인이 맞음
            m.merge_pass_with(&|_| None);
            check_index(&m);
            for i in 0..m.objs.len() {
                m.refresh(i);
            }
            m.prune(1e9);
            check_index(&m);
        }
    }

    #[test]
    fn merge_reaches_fixpoint() {
        // 바뀐 물체만 본 병합이 끝난 뒤 모든 짝을 다 봐도 더 합칠 짝이 없음(사진 벡터 · 사라짐 · 여러 이름 섞음)
        for seed in 3..6u64 {
            let (mut m, _) = scene(seed, 60);
            let emb = |id: u32| Some((0..8).map(|k| if k == (id as usize * 7) % 3 { 1.0 } else { 0.05 }).collect::<Vec<f32>>()).map(|mut v: Vec<f32>| {
                crate::embed::normalize(&mut v);
                v
            });
            m.merge_pass_with(&emb);
            check_index(&m);
            for i in 0..m.objs.len() {
                for j in i + 1..m.objs.len() {
                    let (a, b) = (&m.objs[i], &m.objs[j]);
                    assert!(!(near_enough(a, b) && same_thing(a, b, m.vox)), "seed {seed}: O{} O{} 남음", a.id, b.id);
                }
            }
            // 바뀐 것이 없으면 다시 돌려도 0
            assert_eq!(m.merge_pass_with(&emb), 0);
        }
    }

    #[test]
    fn observation_at_a_gone_objects_place_is_not_merged_into_it() {
        // 사라진 물체 자리에 다시 잡힌 관측은 병합으로 되살리지 않는다(그 자리에 놓인 다른 물체일 수 있음: 바꿔 놓은 머그).
        // 되살림은 생김새 기록을 견주는 옮김 잇기로만
        let mut m = Memory::new(0.012, 0.04);
        block(&mut m, 0, 10);
        (m.objs[0].state, m.objs[0].last_seen) = ("gone", -1.0);
        block(&mut m, 0, 10);
        assert_eq!(m.objs.len(), 2);
        assert_eq!(m.objs.iter().filter(|o| o.state == "gone").count(), 1);
        check_index(&m);
    }

    // ---------------------------------------------------------------- 빈 자리 증거(check_missing) · 옮겨짐 잇기

    /// 시험 카메라: 160×120, 초점 120 화소, 아래를 봄(OpenCV 축: x → 세계 x, y → 세계 −y, z → 세계 −z)
    const TK: [f64; 4] = [120.0, 120.0, 80.0, 60.0];
    const TW: usize = 160;
    const TH: usize = 120;
    const DOWN: crate::geom::M3 = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];

    /// 바닥(z = 0)과 축 정렬 상자들(중심, 크기)을 광선으로 그린 깊이(m, z 깊이). noise: 화소마다 ± 이만큼 고른 흔들림
    fn ray_depth(cam: &V3, boxes: &[(V3, V3)], noise: f64, seed: u64) -> crate::depth::Depth {
        let mut r = Rng(seed);
        let mut d = vec![0f32; TW * TH];
        for v in 0..TH {
            for u in 0..TW {
                let dc = [(u as f64 - TK[2]) / TK[0], (v as f64 - TK[3]) / TK[1], 1.0];
                let dw = crate::geom::mv(&DOWN, &dc);
                let mut t = if dw[2] < 0.0 { -cam[2] / dw[2] } else { f64::INFINITY };
                for (c, s) in boxes {
                    let (mut t0, mut t1) = (0.0f64, f64::INFINITY);
                    for k in 0..3 {
                        let (lo, hi) = (c[k] - s[k] / 2.0, c[k] + s[k] / 2.0);
                        if dw[k].abs() < 1e-12 {
                            if cam[k] < lo || cam[k] > hi {
                                t0 = f64::INFINITY;
                            }
                        } else {
                            let (a, b) = ((lo - cam[k]) / dw[k], (hi - cam[k]) / dw[k]);
                            t0 = t0.max(a.min(b));
                            t1 = t1.min(a.max(b));
                        }
                    }
                    if t0 <= t1 && t0 < t {
                        t = t0;
                    }
                }
                d[v * TW + u] = if t.is_finite() { (t + noise * (2.0 * r.f() - 1.0)) as f32 } else { 0.0 };
            }
        }
        crate::depth::Depth::M(d)
    }

    /// 상자 겉면(위 · 네 옆) 점, 4 mm 간격
    fn box_surface(c: V3, s: V3) -> Vec<(V3, [u8; 3])> {
        let mut pts = vec![];
        let n = |l: f64| (l / 0.004).round() as i32;
        for i in 0..=n(s[0]) {
            for j in 0..=n(s[1]) {
                pts.push(([c[0] - s[0] / 2.0 + i as f64 * 0.004, c[1] - s[1] / 2.0 + j as f64 * 0.004, c[2] + s[2] / 2.0], [200, 40, 40]));
            }
            for kz in 0..=n(s[2]) {
                for sy in [-0.5, 0.5] {
                    pts.push(([c[0] - s[0] / 2.0 + i as f64 * 0.004, c[1] + sy * s[1], c[2] - s[2] / 2.0 + kz as f64 * 0.004], [200, 40, 40]));
                }
            }
        }
        pts
    }

    /// 물체 하나를 5 번 본 기억(상자 c, s)
    fn mem_with(c: V3, s: V3) -> Memory {
        let mut m = Memory::new(0.006, 0.04);
        let pts = box_surface(c, s);
        for i in 0..5 {
            m.n_seg += 1;
            m.update(0.9, &pts, 0.3, i as f64, 1, || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, None, None);
        }
        assert_eq!(m.objs.len(), 1);
        m
    }

    /// 카메라를 x 로 1 cm 씩 옮기며 n 장 다시 봄(검출 없음): 장면마다 사라졌는지
    fn relook(m: &mut Memory, start: V3, boxes: &[(V3, V3)], noise: f64, n: usize) -> Vec<bool> {
        (0..n)
            .map(|i| {
                let cam = [start[0] + 0.01 * i as f64, start[1], start[2]];
                let d = ray_depth(&cam, boxes, noise, i as u64 + 1);
                m.n_seg += 1;
                m.check_missing(&HashSet::new(), TK, &DOWN, &cam, &d, TW, TH, 0.0, None, i as f64);
                m.objs[0].state == "gone"
            })
            .collect()
    }
    use std::collections::HashSet;

    const MUG: (V3, V3) = ([0.3, 0.0, 0.05], [0.08, 0.08, 0.1]);
    const MOUSE: (V3, V3) = ([0.3, 0.0, 0.016], [0.12, 0.06, 0.032]);

    #[test]
    fn floor_patch_inside_a_mug_is_dropped_but_a_coaster_stays() {
        // 머그(10 × 10 × 9 cm) 안 바닥 판(6 × 6 × 1 cm, 바닥 5 mm 위)은 지우고, 머그 밖으로 삐져나온 받침(14 × 14 cm)과 동전(2 cm)은 남김
        let obj = |id: u32, c: V3, e: V3| {
            let mut m = Memory::new(0.012, 0.04);
            let pts = box_surface(c, e);
            for _ in 0..4 {
                m.n_seg += 1;
                m.update(0.9, &pts, 0.3, 0.0, 1, || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, None, None);
            }
            let mut o = m.objs.remove(0);
            (o.id, o.pos, o.extent) = (id, c, e);
            o
        };
        let mug = obj(1, [0.3, 0.0, 0.053], [0.1, 0.1, 0.09]);
        let floor = obj(2, [0.3, 0.0, 0.018], [0.06, 0.06, 0.01]);
        let coaster = obj(3, [0.3, 0.0, 0.004], [0.14, 0.14, 0.008]);
        let coin = obj(4, [0.3, 0.0, 0.018], [0.02, 0.02, 0.01]);
        let all = vec![mug.clone(), floor.clone(), coaster.clone(), coin.clone()];
        assert!(container_floor(&floor, &all));
        assert!(!container_floor(&coaster, &[mug.clone(), coaster.clone()]));
        assert!(!container_floor(&coin, &all));
        assert!(!container_floor(&mug, &all));
        // 머그 바닥 판 22 mm(높이 ⅓ 이하: 머그 9 cm)도 바닥
        let thick = obj(5, [0.3, 0.0, 0.03], [0.06, 0.06, 0.022]);
        assert!(container_floor(&thick, &[mug.clone(), thick.clone()]));
    }

    #[test]
    fn desk_seen_through_a_tape_roll_hole_is_dropped() {
        // cover_white 실물: 테이프 롤 79 × 78 × 49 mm (367, 155) 안 구멍으로 본 책상 48 × 58 × 10 mm (348, 164),
        // 바닥이 롤 바닥과 같은 높이(책상)라 바닥 높이 규칙에 걸리지 않았다
        let obj = |id: u32, c: V3, e: V3| {
            let mut m = Memory::new(0.012, 0.04);
            let pts = box_surface(c, e);
            for _ in 0..4 {
                m.n_seg += 1;
                m.update(0.9, &pts, 0.3, 0.0, 1, || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, None, None);
            }
            let mut o = m.objs.remove(0);
            (o.id, o.pos, o.extent) = (id, c, e);
            o
        };
        let tape = obj(1, [0.367, 0.155, 0.0095], [0.079, 0.078, 0.049]);
        let hole = obj(2, [0.348, 0.164, 0.008], [0.048, 0.058, 0.01]);
        let hole3 = obj(3, [0.356, 0.162, 0.008], [0.034, 0.054, 0.01]);
        assert!(container_floor(&hole, &[tape.clone(), hole.clone()]));
        assert!(container_floor(&hole3, &[tape.clone(), hole3.clone()]));
    }

    #[test]
    fn model_depth_needs_twice_the_empty_views_without_a_hand() {
        // 깊이 모델(덮임 없음): 두 자리에서 빈 자리를 이미 4 장 본 물체가 한 장 더 비어 보여도 남고(5 < 6), 6 장째에 사라짐
        let mut m = mem_with(MUG.0, MUG.1);
        (m.objs[0].absent, m.objs[0].absent_spread, m.objs[0].absent_cam) = (4.0, true, Some([0.2, 0.0, 0.35]));
        let d = ray_depth(&[0.28, 0.0, 0.35], &[], 0.0, 1);
        m.n_seg += 1;
        m.check_missing(&HashSet::new(), TK, &DOWN, &[0.28, 0.0, 0.35], &d, TW, TH, 0.0, None, 10.0);
        assert_eq!(m.objs[0].state, "seen");
        m.n_seg += 1;
        m.check_missing(&HashSet::new(), TK, &DOWN, &[0.28, 0.0, 0.35], &d, TW, TH, 0.0, None, 10.1);
        assert_eq!(m.objs[0].state, "gone");
    }

    #[test]
    fn set_down_tube_that_turned_in_the_jaws_keeps_one_layer() {
        // 실물 desk_tube_smear: 튜브(158 × 35 mm)가 집게와 함께 옮긴 모습에서 18° · 14 mm 어긋나 놓임 → 옛 모습 위에 둘째 겹이 쌓였다
        let turn = |d: f64| {
            let (s, k) = d.to_radians().sin_cos();
            [[k, -s, 0.0], [s, k, 0.0], [0.0, 0.0, 1.0]]
        };
        let at = |yaw: f64, c: V3, step: f64| -> Vec<(V3, [u8; 3])> {
            let (nx, ny) = ((0.158 / step) as i32, (0.035 / step) as i32);
            (0..=nx).flat_map(|i| (0..=ny).map(move |j| [-0.079 + i as f64 * step, -0.0175 + j as f64 * step, 0.0])).map(|p| (crate::geom::add(&crate::geom::mv(&turn(yaw), &p), &c), [200; 3])).collect()
        };
        let crop = || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() };
        let (c0, truth) = ([0.226, 0.0645, 0.012], [0.269, 0.066, 0.015]);
        let mut m = Memory::new(0.006, 0.02);
        for i in 0..6 {
            m.n_seg += 1;
            m.update(0.9, &at(2.5, c0, 0.003), 0.3, i as f64, 1, crop, None, None);
        }
        m.refresh(0);
        let id = m.objs[0].id;
        let carried = |m: &mut Memory| {
            m.hold(id, (turn(0.0), c0));
            m.carry_to(id, (turn(29.5), [0.281, 0.059, 0.012]));
            m.release(id).unwrap()
        };
        let off = |m: &Memory| {
            // 놓인 튜브 상자(50°) 밖 1 cm 넘게 나간 칸 수
            let r = crate::geom::transpose(&turn(50.0));
            m.objs[0].cells.values().filter(|v| {
                let q = crate::geom::mv(&r, &crate::geom::sub(&[0, 1, 2].map(|k| v.sum[k] as f64 / v.n as f64), &truth));
                q[0].abs() > 0.089 || q[1].abs() > 0.0275
            }).count()
        };
        carried(&mut m);
        let obs = at(50.0, truth, 0.003);
        assert!(m.settling() && off(&m) > 20, "{}", off(&m));
        // 집게가 절반을 가린 장면: 옮긴 모습 그대로
        let before = m.objs[0].pos;
        let half: Vec<_> = obs.iter().filter(|p| p.0[0] < 0.27).copied().collect();
        m.settle(&half, None, 8.0, |p| (p[0] < 0.27).into());
        assert!(!m.settled && m.settling() && m.objs[0].pos == before);
        let was = m.objs[0].pose;
        // 다 보인 장면: 칸과 점 지도 몫이 함께 옮겨지고, 다음 장면에서 맞음을 확인해 끝냄
        m.settle(&obs, None, 9.0, |_| true.into());
        assert!(m.settled);
        let (r, t) = compose(&m.objs[0].pose, &inverse(&was));
        let tip = crate::geom::add(&crate::geom::mv(&r, &crate::geom::add(&crate::geom::mv(&turn(32.0), &[0.079, 0.0, 0.0]), &[0.281, 0.059, 0.012])), &t);
        let want = crate::geom::add(&crate::geom::mv(&turn(50.0), &[0.079, 0.0, 0.0]), &truth);
        assert!(crate::geom::norm(&crate::geom::sub(&tip, &want)) < 0.005, "튜브 끝 {tip:?} 기대 {want:?}");
        for i in 0..3 {
            m.n_seg += 1;
            m.settle(&obs, None, 10.0 + i as f64, |_| true.into());
            assert_eq!(m.update(0.9, &obs, 0.3, 10.0 + i as f64, 1, crop, None, None), id);
        }
        assert_eq!((off(&m), m.settling(), m.objs[0].state), (0, false, "seen"));
        // 놓은 뒤 작은 조각이 합쳐져도 맞춤은 이어지고, 큰 물체가 합쳐지면 그만둠
        for (n, goes_on) in [(1, true), (6, false)] {
            let mut m = m.clone();
            carried(&mut m);
            let c = m.objs[0].pos;
            for i in 0..n {
                m.n_seg += 1;
                let part: Vec<_> = at(29.5, [c[0], c[1] + 0.2, c[2]], 0.003).into_iter().filter(|p| !goes_on || p.0[0] < c[0] - 0.05).collect();
                m.update(0.9, &part, 0.3, 20.0 + i as f64, 1, crop, None, None);
            }
            assert_eq!(m.objs.len(), 2);
            let other = m.objs.iter().find(|o| o.id != id).unwrap().id;
            assert!(m.join(id, other));
            assert_eq!(m.settling(), goes_on, "조각 {n} 회");
        }
        // 다시 쥐면 새로 시작
        m.hold(id, (turn(0.0), truth));
        assert!(!m.settling());
    }

    /// 집게가 놓은 튜브를(놓은 자리에 맞춘 뒤 · 맞추기를 기다리는 중) 사람이 들고 가 집게 뒤로 조각만 보이는 곳에 놓음: 제 id 로 이어지고, 옛 자리에
    /// 맞추기는 끝나며, 놓은 자리에서 맞춘 온 크기 · 처음 본 때 · 쥔 차례를 이어 받는다
    #[test]
    fn released_object_taken_by_a_person_links_and_drops_the_old_fit() {
        let turn = |d: f64| {
            let (s, k) = d.to_radians().sin_cos();
            [[k, -s, 0.0], [s, k, 0.0], [0.0, 0.0, 1.0]]
        };
        let at = |yaw: f64, c: V3, len: f64| -> Vec<(V3, [u8; 3])> {
            let (nx, ny) = ((len / 0.003) as i32, (0.035 / 0.003) as i32);
            (0..=nx).flat_map(|i| (0..=ny).map(move |j| [-0.5 * len + i as f64 * 0.003, -0.0175 + j as f64 * 0.003, 0.0])).map(|p| (crate::geom::add(&crate::geom::mv(&turn(yaw), &p), &c), [200; 3])).collect()
        };
        let crop = || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() };
        let l = crate::ident::Look { track: 9, proto: Some(at_cos(0.95).into()), jaw: 0.0, px: 4000, sig: None };
        let (c0, truth, new) = ([0.226, 0.0645, 0.012], [0.269, 0.066, 0.015], [0.1, -0.35, 0.015]);
        for fitted in [true, false] {
            let mut m = Memory::new(0.006, 0.02);
            for i in 0..6 {
                m.n_seg += 1;
                m.update(0.9, &at(2.5, c0, 0.158), 0.3, i as f64, 1, crop, None, None);
            }
            m.refresh(0);
            let id = m.objs[0].id;
            m.objs[0].gallery = vec![Rec { proto: at_cos(1.0).into(), sig: None, dir: [1.0, 0.0, 0.0], jaw: 0.0, px: 4000, z: Default::default() }];
            m.hold(id, (turn(0.0), c0));
            m.carry_to(id, (turn(29.5), [0.281, 0.059, 0.012]));
            m.release(id).unwrap();
            if fitted {
                m.settle(&at(50.0, truth, 0.158), None, 9.0, |_| true.into());
                assert!(std::mem::take(&mut m.settled));
            }
            m.refresh(0);
            assert!(m.settling());
            let (full, seq) = (size_of(&m.objs[0]), m.objs[0].held_seq);
            // 사람이 들고 감 → 새 자리에 3 cm 조각만 보임
            (m.objs[0].state, m.objs[0].off_t, m.objs[0].cover_from) = ("carried", 12.0, 11.0);
            for i in 0..5 {
                m.n_seg += 1;
                let (t, pts) = (13.0 + i as f64, at(0.0, new, 0.036));
                m.settle(&pts, Some(&l), t, |_| true.into());
                m.update(0.9, &pts, 0.3, t, 1, crop, None, Some(&l));
            }
            m.now = 18.0;
            m.merge_pass();
            assert_eq!(m.objs.len(), 1, "맞춤 {fitted}");
            let o = &m.objs[0];
            assert_eq!((o.id, o.state, o.moved_by), (id, "seen", "carried"));
            assert!(!m.settling() && !m.settled, "옛 자리에 맞추기는 끝남");
            assert_eq!((size_of(o), o.first_t, o.held_seq), (full, 0.0, seq), "온 크기 · 처음 본 때 · 쥔 차례");
            // 옛 자리에 놓인 다른 것을 봐도 새 자리에서 움직이지 않음
            let pos = o.pos;
            m.settle(&at(50.0, truth, 0.158), None, 19.0, |_| true.into());
            assert!(!m.settled && m.objs[0].pos == pos && (pos[1] - new[1]).abs() < 0.01);
        }
    }

    #[test]
    fn a_big_object_is_judged_the_same_whatever_the_cell_order() {
        // 칸이 CELL_MAX 를 넘는 물체: 칸을 넣은 차례가 달라도 빈 자리 판정 수가 같음
        let pts: Vec<(V3, [u8; 3])> = (0..6400).map(|i| ([0.2 + 0.0065 * (i % 80) as f64 * 0.5, -0.13 + 0.0065 * (i / 80) as f64 * 0.5, 0.03 + 0.0065 * (i % 5) as f64], [200; 3])).collect();
        let run = |rev: bool| {
            let mut m = Memory::new(0.003, 0.04);
            for k in 0..5 {
                let mut p = pts.clone();
                if rev {
                    p.reverse();
                }
                m.n_seg += 1;
                m.update(0.9, &p, 0.3, k as f64, 1, || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, None, None);
            }
            assert!(m.objs[0].cells.len() > CELL_MAX);
            m.refresh(0);
            // 절반만 남은 장면: 솎은 칸에 따라 빔 · 닿음 수가 갈린다
            let d = ray_depth(&[0.3, 0.0, 0.35], &[([0.25, 0.0, 0.03], [0.1, 0.3, 0.06])], 0.0, 1);
            m.n_seg += 1;
            m.check_missing(&HashSet::new(), TK, &DOWN, &[0.3, 0.0, 0.35], &d, TW, TH, 0.0, None, 9.0);
            let o = &m.objs[0];
            let mut f: Vec<u64> = o.free.keys().copied().collect();
            f.sort_unstable();
            (o.vis_free, o.vis_hit, o.absent, f)
        };
        assert_eq!(run(false), run(true));
        assert!(!run(false).3.is_empty());
    }

    #[test]
    fn a_released_object_stands_on_the_face_it_stood_on() {
        // 6 × 4 × 5 cm 상자를 들어 옮기며 30° 돌고 8° 기운 채 책상에서 1 cm 위에 놓음
        let pts: Vec<(V3, [u8; 3])> = (0..11 * 8 * 10).map(|i| ([0.27 + 0.006 * (i % 11) as f64, -0.02 + 0.0057 * (i / 11 % 8) as f64, 0.0055 * (i / 88) as f64], [200; 3])).collect();
        let mut m = Memory::new(0.006, 0.02);
        for k in 0..6 {
            m.n_seg += 1;
            m.update(0.9, &pts, 0.3, k as f64, 1, || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, None, None);
        }
        m.refresh(0);
        let was = m.objs[0].extent[2];
        let (s, c) = 30f64.to_radians().sin_cos();
        let (st, ct) = 8f64.to_radians().sin_cos();
        let yaw = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]];
        let tilt = [[1.0, 0.0, 0.0], [0.0, ct, -st], [0.0, st, ct]];
        m.hold(0, HERE);
        m.carry_to(0, (crate::geom::mm(&tilt, &yaw), [0.05, 0.1, 0.02]));
        m.release(0);
        let o = &m.objs[0];
        let r = o.pose.0;
        assert!((r[2][2] - 1.0).abs() < 1e-9 && (r[0][0] - c).abs() < 0.01, "바로 서고 돎은 남음: {r:?}");
        let low = o.cells.values().filter(|v| v.n > 0).map(|v| mean(v)[2]).fold(f64::MAX, f64::min);
        assert!(low.abs() < 0.003 && (o.extent[2] - was).abs() < 0.006, "{low} {:?}", o.extent);
    }

    #[test]
    fn a_moved_object_is_one_body_and_a_pose() {
        let rz = |d: f64| {
            let (s, k) = d.to_radians().sin_cos();
            [[k, -s, 0.0], [s, k, 0.0], [0.0, 0.0, 1.0]]
        };
        let crop = || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() };
        // 한쪽 끝이 두꺼운 막대(돌린 것을 알아봄)
        let bar = |pose: &(crate::geom::M3, V3)| -> Vec<(V3, [u8; 3])> {
            (0..60).flat_map(|i| (0..12).map(move |j| (i, j))).filter(|(i, j)| *i > 40 || *j < 6).map(|(i, j)| (apply(pose, &[0.3 + 0.003 * i as f64, 0.003 * j as f64, 0.02]), [(i * 4) as u8, 0, 0])).collect()
        };
        let mut m = Memory::new(0.006, 0.02);
        for i in 0..6 {
            m.n_seg += 1;
            m.update(0.9, &bar(&HERE), 0.3, i as f64, 1, crop, None, None);
        }
        m.refresh(0);
        let id = m.objs[0].id;
        assert!(m.objs[0].body.is_none() && m.objs[0].pose == HERE, "움직인 적 없는 물체는 세계 칸이 곧 몸");
        let tip = |m: &Memory| {
            // 가장 붉은(i 가 큰) 칸들의 가운데 = 두꺼운 끝
            let o = &m.objs[0];
            let v: Vec<V3> = o.cells.values().filter(|v| v.col[0] > 220).map(mean).collect();
            [0, 1].map(|k| v.iter().map(|p| p[k]).sum::<f64>() / v.len() as f64)
        };
        let (pos0, tip0) = (m.objs[0].pos, tip(&m));
        // 쥐고 여러 번 옮기고 놓기를 되풀이해도 몸은 그대로, 자세만 쌓인다
        let mut total = HERE;
        for step in 0..5 {
            let g = (rz(20.0 * step as f64), [0.3, 0.0, 0.1]);
            m.hold(id, g);
            let body = m.objs[0].body.as_ref().unwrap().cells.clone();
            for k in 1..=30 {
                m.carry_to(id, (rz(20.0 * step as f64 + k as f64), [0.3 + 0.002 * k as f64, 0.001 * k as f64, 0.1]));
            }
            let d = carry_delta(&g, &m.objs[0].carry.unwrap());
            total = compose(&d, &total);
            m.release(id);
            m.objs[0].settle = None;
            assert!(std::sync::Arc::ptr_eq(&body, &m.objs[0].body.as_ref().unwrap().cells));
        }
        let close = |a: [f64; 2], b: V3, e: f64| (a[0] - b[0]).hypot(a[1] - b[1]) < e;
        let want = apply(&total, &pos0);
        assert!(close([m.objs[0].pos[0], m.objs[0].pos[1]], want, 0.001), "자리 {:?} 기대 {want:?}", m.objs[0].pos);
        assert!(close(tip(&m), apply(&total, &[tip0[0], tip0[1], 0.0]), 0.002));
        // 메시 재료 × 자세의 가운데가 자리와 같음
        let (_, pts, pose) = m.mesh_src(0);
        assert_eq!(pose, m.objs[0].pose);
        assert!(pts.iter().all(|(p, _)| p[0] > 0.29 && p[0] < 0.49), "메시 재료는 물체 틀");
        // 옮긴 뒤의 관측도 몸에 물체 틀로 쌓임: 칸이 거의 늘지 않음
        let n = m.objs[0].body.as_ref().unwrap().cells.len();
        for i in 0..4 {
            m.n_seg += 1;
            assert_eq!(m.update(0.9, &bar(&total), 0.3, 20.0 + i as f64, 1, crop, None, None), id);
        }
        let after = m.objs[0].body.as_ref().unwrap().cells.len();
        assert!(after as f64 <= 1.35 * n as f64, "{n} → {after}");
        m.refresh(0);
        assert!(close([m.objs[0].pos[0], m.objs[0].pos[1]], want, 0.003));
    }

    #[test]
    fn own_gripper_passing_over_is_not_a_hand() {
        // 손목 카메라의 집게가 물체 위를 지나간 뒤 깊이 모델이 물체를 책상 깊이로 메운 5 장:
        // 로봇 자기 화소는 가림일 뿐이라 물체가 남고, 같은 화소가 침입체(손)면 빈 자리 3 장에 carried.
        // 센서 깊이도 같음: 집게가 지나간 것으로 LOW_NEED(5) 장이 3 장으로 줄지 않는다
        let run = |by: Hide, sensor: bool| {
            let mut m = mem_with(MUG.0, MUG.1);
            still(&mut m, &[MUG], 0.0, 3, 0.0);
            let hide = vec![by; TW * TH];
            let empty = match ray_depth(&[0.3, 0.0, 0.35], &[], 0.0, 1) {
                crate::depth::Depth::M(d) if sensor => crate::depth::Depth::Raw { d: d.iter().map(|z| (z * 10000.0) as u16).collect::<Vec<_>>().into(), per_m: 10000.0, model: false },
                d => d,
            };
            (0..7)
                .map(|i| {
                    m.n_seg += 1;
                    m.check_missing(&HashSet::new(), TK, &DOWN, &[0.3, 0.0, 0.35], &empty, TW, TH, 0.0, (i < 2).then_some(&hide[..]), 3.0 + i as f64);
                    m.objs[0].state
                })
                .collect::<Vec<_>>()
        };
        let at = |by, sensor| run(by, sensor).iter().position(|&s| s == "carried");
        assert_eq!(at(Hide::Own, false), None, "집게가 지나간 물체는 남음");
        assert_eq!(at(Hide::Own, true), Some(1 + LOW_NEED as usize), "센서 깊이: 치운 물체는 덮임 없이 LOW_NEED 장");
        for sensor in [false, true] {
            assert_eq!(at(Hide::Hand, sensor), Some(4), "손이 덮은 뒤 빈 자리 3 장");
        }
    }

    #[test]
    fn removed_object_goes_after_a_few_views() {
        for (what, ob) in [("머그", MUG), ("마우스", MOUSE)] {
            let mut m = mem_with(ob.0, ob.1);
            let g = relook(&mut m, [0.28, 0.0, 0.35], &[], 0.0, 8);
            // 1 cm 씩 옮기며 봄: 칸 빔이 세 자리에서 쌓인 셋째 장이나, 첫 자리에서 3 cm 넘게 떨어진 넷째 장에서
            assert!(matches!(g.iter().position(|&x| x), Some(2..=3)), "{what}: 빈 자리를 여러 자리에서 보면 사라짐 {g:?}");
        }
    }

    #[test]
    fn present_but_undetected_object_stays() {
        // 검출만 빠지고 물체는 그대로: 깊이가 물체 점에 닿음(깊이 흔들림 ±8 mm 까지)
        for (what, ob) in [("머그", MUG), ("마우스", MOUSE)] {
            for noise in [0.0, 0.008] {
                let mut m = mem_with(ob.0, ob.1);
                let g = relook(&mut m, [0.28, 0.0, 0.35], &[ob], noise, 30);
                assert!(!g.iter().any(|&x| x), "{what} 흔들림 {noise}: 있는 물체를 지움");
            }
        }
    }

    /// 낮은 물체 ob 를 한 번 본 뒤, 카메라를 장면마다 step 씩 옮기며 검출 없이 boxes 를 봄: 장면마다 상태
    fn low_run(ob: (V3, V3), boxes: &[(V3, V3)], step: f64, sensor: bool) -> Vec<&'static str> {
        let cam = [0.3, 0.0, 0.28];
        let see = |c: &V3, b: &[(V3, V3)], i: u64| match ray_depth(c, b, 0.002, i) {
            crate::depth::Depth::M(d) if sensor => crate::depth::Depth::Raw { d: d.iter().map(|z| (z * 10000.0) as u16).collect::<Vec<_>>().into(), per_m: 10000.0, model: false },
            d => d,
        };
        let mut m = mem_with(ob.0, ob.1);
        let id = m.objs[0].id;
        // 있는 것을 한 번 본 자리
        m.n_seg += 1;
        m.check_missing(&HashSet::from([id]), TK, &DOWN, &cam, &see(&cam, &[ob], 1), TW, TH, 0.0, None, 5.0);
        (0..8)
            .map(|i| {
                let c = [cam[0] + step * (i + 1) as f64, cam[1], cam[2]];
                m.n_seg += 1;
                m.check_missing(&HashSet::new(), TK, &DOWN, &c, &see(&c, boxes, i as u64 + 2), TW, TH, 0.0, None, 6.0 + i as f64);
                m.objs[0].state
            })
            .collect::<Vec<_>>()
    }

    /// 병뚜껑(높이 13 mm): 있다고 본 자리가 아니어도 떨어진 두 자리에서 책상이 드러나면 사라짐
    #[test]
    fn low_object_goes_when_the_desk_shows_from_other_views() {
        const CAP: (V3, V3) = ([0.3, 0.0, 0.0065], [0.034, 0.034, 0.013]);
        let g = low_run(CAP, &[], 0.02, true);
        assert_eq!(g.iter().position(|&s| s != "seen"), Some(LOW_NEED as usize - 1), "치운 병뚜껑 {g:?}");
        assert!(low_run(CAP, &[CAP], 0.02, true).iter().all(|&s| s == "seen"), "검출만 빠진 병뚜껑은 남음");
        // 팔 자세 · 깊이 오차로 4 mm 낮게 보여도 남음
        let sunk = ([0.3, 0.0, 0.0045], [0.034, 0.034, 0.009]);
        assert!(low_run(CAP, &[sunk], 0.02, true).iter().all(|&s| s == "seen"), "오차만큼 낮게 보인 물체는 남음");
        assert!(low_run(CAP, &[], 0.02, false).iter().all(|&s| s == "seen"), "깊이 모델은 못 가림");
    }

    /// 책상과 깊이 차가 오차 안인 낮은 물체(볼트 · 젓가락)
    #[test]
    fn low_object_goes_when_missed_from_the_same_view() {
        const BOLT: (V3, V3) = ([0.3, 0.0, 0.005], [0.05, 0.03, 0.010]);
        let run = |boxes: &[(V3, V3)], step: f64, sensor: bool| low_run(BOLT, boxes, step, sensor);
        let g = run(&[], 0.0, true);
        assert_eq!(g.iter().position(|&s| s == "carried"), Some(LOW_NEED as usize - 1), "치운 낮은 물체 {g:?}");
        assert!(run(&[BOLT], 0.0, true).iter().all(|&s| s == "seen"), "검출만 빠진 낮은 물체는 남음");
        assert!(run(&[], 0.04, true).iter().all(|&s| s == "seen"), "얇은 물체는 다른 자리에서 못 본 것이 증거가 아님");
        assert!(run(&[], 0.0, false).iter().all(|&s| s == "seen"), "깊이 모델은 낮은 물체를 책상과 못 가림");
    }

    /// 낮은 물체(펜) 하나와 카메라 자리마다의 빈 자리 판정. near: 옆 물체(번호는 뒤) 검출 상자가 펜 상자에 닿은 장면을 먼저 봄
    fn pen_run(cam: V3, boxes: &[(V3, V3)], hide: Option<&[Hide]>, own_seen: bool, nudge: bool) -> Vec<&'static str> {
        const PEN: (V3, V3) = ([0.3, 0.0, 0.006], [0.13, 0.012, 0.012]);
        let see = |b: &[(V3, V3)], i: u64| match ray_depth(&cam, b, 0.001, i) {
            crate::depth::Depth::M(d) => crate::depth::Depth::Raw { d: d.iter().map(|z| (z * 10000.0) as u16).collect::<Vec<_>>().into(), per_m: 10000.0, model: false },
            d => d,
        };
        let mut m = mem_with(PEN.0, PEN.1);
        m.objs[0].present_cam = None;
        let id = m.objs[0].id;
        let mut shown = vec![PEN];
        if !own_seen {
            // 펜은 검출되지 않고 바로 옆 물체만 검출됨: 상자가 닿음
            let side: (V3, V3) = ([PEN.0[0], 0.03, 0.02], [0.05, 0.04, 0.04]);
            m.n_seg += 1;
            let look = at_cos(0.0);
            m.update(0.9, &box_surface(side.0, side.1), 0.3, 5.0, 1, || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, None, Some(&crate::ident::Look { proto: Some(look.into()), ..Default::default() }));
            assert_eq!(m.objs.len(), 2);
            shown.push(side);
        }
        let seen = if own_seen { HashSet::from([id]) } else { HashSet::from([m.objs[1].id]) };
        m.n_seg += 1;
        m.check_missing(&seen, TK, &DOWN, &cam, &see(&shown, 1), TW, TH, 0.0, None, 5.0);
        if nudge {
            m.touched(&[PEN.0]);
        }
        (0..10).map(|i| {
            m.n_seg += 1;
            m.check_missing(&HashSet::new(), TK, &DOWN, &cam, &see(boxes, i + 2), TW, TH, 0.0, hide, 6.0 + i as f64);
            m.objs[0].state
        }).collect()
    }

    /// 실물(2026-12-25): 화면 끝에 걸친 펜이 3 cm 밀려 화면 밖으로 나가자, 화면에 든 끝의 칸 몇 개가 비어 보인 다섯 장으로 지워졌다.
    /// 반 넘게 보고서야 비었다고 한다. 집게가 가린 것도 못 본 것이다
    #[test]
    fn an_object_is_not_gone_when_only_its_end_was_looked_at() {
        let gone = |g: &[&str]| g.iter().position(|&s| s != "seen");
        assert_eq!(gone(&pen_run([0.3, 0.0, 0.28], &[], None, true, false)), Some(LOW_NEED as usize - 1), "다 보인 자리에서 치운 펜은 그대로 빨리");
        // 펜의 오른쪽 1/3 만 화면에 듦
        let half = 0.38 * TW as f64 / TK[0] * 0.28;
        assert_eq!(gone(&pen_run([0.3 + 0.022 + half, 0.0, 0.28], &[], None, true, false)), None, "끝만 봄");
        // 집게가 왼쪽 2/3 를 가림
        let hide: Vec<Hide> = (0..TW * TH).map(|i| if ((i % TW) as f64) < TK[2] + TK[0] * 0.022 / 0.28 { Hide::Own } else { Hide::No }).collect();
        assert_eq!(gone(&pen_run([0.3, 0.0, 0.28], &[], Some(&hide), true, false)), None, "집게가 가림");
    }

    /// 집게가 건드린 물체는 조금 밀렸을 뿐이다(실물: 펜 3 cm). 옛 자리가 비어도 둘레 5 cm 를 보기 전에는 없다고 하지 않는다. 둘레까지 보이면 그대로 빨리
    #[test]
    fn a_touched_object_is_gone_only_after_its_surroundings_were_looked_at() {
        let gone = |g: &[&str]| g.iter().position(|&s| s != "seen");
        assert_eq!(gone(&pen_run([0.3, 0.0, 0.28], &[], None, true, true)), Some(LOW_NEED as usize - 1), "둘레까지 다 보임");
        // 옛 자리는 다 보이지만 그 왼쪽 · 아래위를 집게가 가림
        let hide: Vec<Hide> = (0..TW * TH).map(|i| {
            let (x, y) = (((i % TW) as f64 - TK[2]) / TK[0] * 0.28, ((i / TW) as f64 - TK[3]) / TK[1] * 0.28);
            if x < -0.07 || y.abs() > 0.012 { Hide::Own } else { Hide::No }
        }).collect();
        assert_eq!(gone(&pen_run([0.3, 0.0, 0.28], &[], Some(&hide), true, true)), None, "둘레를 못 봄");
        assert_eq!(gone(&pen_run([0.3, 0.0, 0.28], &[], Some(&hide), true, false)), Some(LOW_NEED as usize - 1), "건드린 적이 없으면 그 자리만");
    }

    /// 팔이 움직이며 찍은 장면만으로는 지우지 않는다. 서서 보면 바로
    #[test]
    fn a_moving_arm_gives_no_evidence_of_absence() {
        let run = |moving: bool| {
            let mut m = mem_with(MUG.0, MUG.1);
            m.moving = moving;
            relook(&mut m, [0.27, 0.0, 0.45], &[], 0.001, 12).last().copied().unwrap()
        };
        assert_eq!((run(true), run(false)), (false, true));
    }

    /// 칸이 거의 다 비어 보여 지워진 물체는 없는 것이다: 옆 물체의 상자가 닿아 있어도, 남은 칸이 판정하기에 모자라도
    #[test]
    fn a_hollow_record_goes() {
        let run = |left: usize| {
            let mut m = mem_with(MUG.0, MUG.1);
            let o = &mut m.objs[0];
            o.peak = o.cells.len();
            let cut: Vec<u64> = o.cells.keys().copied().skip(left).collect();
            cut.iter().for_each(|k| drop(std::sync::Arc::make_mut(&mut o.cells).remove(k)));
            m.n_seg += 1;
            let cam = [0.3, 0.0, 0.45];
            m.check_missing(&HashSet::new(), TK, &DOWN, &cam, &ray_depth(&cam, &[MUG], 0.001, 2), TW, TH, 0.0, None, 6.0);
            m.objs[0].state
        };
        assert_eq!((run(7), run(usize::MAX)), ("gone", "seen"));
    }

    /// 옆 물체의 검출 상자가 닿은 것은 낮은 물체를 본 것이 아니다: 그 카메라 자리에서 펜을 본 적이 없으면 '있다가 없어짐'이 아님
    #[test]
    fn a_neighbours_box_is_not_a_sighting_of_a_low_object() {
        assert!(pen_run([0.3, 0.0, 0.28], &[], None, false, false).iter().all(|&s| s == "seen"));
    }

    /// 한 장면의 검출 셋: 기록 둘을 골라 둔 뒤 앞 검출이 그 둘을 한 물체로 합침. 없어진 번호를 고른 검출은 남은 물체에 든다(새 물체를 만들지 않음)
    #[test]
    fn a_detection_that_chose_a_record_merged_in_the_same_frame_goes_to_the_kept_one() {
        let crop = || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() };
        let mut m = Memory::new(0.012, 0.04);
        // 한 물체의 두 반쪽이 따로 난 기록
        let (l, r): (Vec<_>, Vec<_>) = box_surface([0.3, 0.0, 0.03], [0.12, 0.06, 0.06]).into_iter().partition(|p| p.0[0] < 0.3);
        let all: Vec<_> = l.iter().chain(&r).copied().collect();
        let look = |c: f32| crate::ident::Look { proto: Some(at_cos(c).into()), px: GALLERY_MIN_PX, ..Default::default() };
        let put = |m: &mut Memory, to: Option<u32>, p: &[(V3, [u8; 3])]| m.update_obs(to, 0.9, p, &Obs::new(p, 0.04), 0.3, 0.0, 1, crop, None, Some(&look(1.0)));
        m.n_seg += 1;
        let a = put(&mut m, None, &l);
        for _ in 0..3 {
            m.n_seg += 1;
            put(&mut m, Some(a), &l);
        }
        m.objs[0].gallery = vec![Rec { proto: at_cos(0.0).into(), sig: None, dir: [0.0; 3], jaw: 0.0, px: GALLERY_MIN_PX, z: Default::default() }];
        let b = put(&mut m, None, &r);
        for _ in 0..3 {
            m.n_seg += 1;
            put(&mut m, Some(b), &r);
        }
        assert_eq!(m.objs.len(), 2);
        m.objs.iter_mut().for_each(|o| o.gallery = vec![Rec { proto: at_cos(1.0).into(), sig: None, dir: [0.0; 3], jaw: 0.0, px: GALLERY_MIN_PX, z: Default::default() }]);
        // 이 장면: 앞 검출은 온 물체(합쳐짐), 뒤 검출은 장면 처음에 없어질 쪽을 골라 둠
        m.n_seg += 1;
        let keep = put(&mut m, Some(a), &all);
        assert_eq!(m.objs.len(), 1, "온 마스크가 두 반쪽을 합침");
        let dead = if keep == a { b } else { a };
        assert_eq!(put(&mut m, Some(dead), &r), keep);
        assert_eq!(m.objs.len(), 1);
    }

    /// 재시작으로 이어받은 물체: 지난 실행에서 본 것도 본 것이다. 사라짐으로 저장된 것도, 꺼진 사이 옮겨 옛 자리가 빈 것도 잊지 않아 새 자리와 이어진다
    #[test]
    fn a_restored_object_is_not_forgotten_when_its_place_is_empty() {
        let pts: Vec<_> = box_surface(MUG.0, MUG.1).iter().map(|p| (p.0.map(|x| x as f32), p.1)).collect();
        let back = |state: &str, n: u32| {
            let mut m = Memory::new(0.006, 0.04);
            m.restore(7, state, MUG.0, MUG.1, n, 0.9, None, &pts, vec![], serde_json::Value::Null);
            m.restored_done();
            m
        };
        for state in ["gone", "carried", "held"] {
            let mut m = back(state, 40);
            m.prune(5.0);
            assert_eq!(m.objs.len(), 1, "{state} 로 저장됨");
        }
        let mut m = back("seen", 40);
        let g = relook(&mut m, [0.28, 0.0, 0.35], &[], 0.0, 8);
        assert!(g[7]);
        m.prune(8.0);
        assert_eq!((m.objs.len(), m.objs[0].id), (1, 7), "옮긴 물체");
        // 지난 실행에서도 잠깐 본 것은 그대로 잊음
        let mut m = back("gone", 3);
        assert_eq!(m.prune(5.0), 1);
    }

    /// 책상 생김새를 닮은 납작한 것: 책상 높이면 책상 판, 그보다 떠 있으면 물건(실물 2026-12-25: 윗면 28 mm 인 흰 종이를 다시 날 때마다 지움)
    #[test]
    fn a_flat_thing_above_the_desk_is_not_a_desk_patch() {
        for (z, drop) in [(0.009, true), (0.013, true), (0.022, false)] {
            let mut m = mem_with([0.3, 0.0, z], [0.16, 0.19, 0.010]);
            (m.objs[0].pos, m.objs[0].extent) = ([0.3, 0.0, z], [0.16, 0.19, 0.010]);
            (0..5).for_each(|_| m.add_desk(0, 0.79));
            assert_eq!(m.prune(0.0) == 1, drop, "가운데 높이 {z}");
        }
    }

    /// 떠난 물체의 바닥보다 높이 있는 것은 드러난 받침일 수 없다(실물: 충전기 둘레 32 mm, 상자 위 59 mm 가 지워짐)
    #[test]
    fn what_stands_above_the_foot_of_the_thing_that_left_is_not_its_support() {
        let left = [(1.0, [0.40, 0.05, 0.033], [0.08, 0.08, 0.045])];
        for (z, bare) in [(-0.003, true), (0.013, true), (0.026, false), (0.054, false)] {
            let mut o = mem_with([0.41, 0.02, z], [0.05, 0.04, 0.010]).objs.remove(0);
            (o.first_t, o.pos, o.extent) = (2.0, [0.41, 0.02, z], [0.05, 0.04, 0.010]);
            assert_eq!(exposed_support(&o, &left), bare, "가운데 높이 {z}");
        }
    }

    #[test]
    fn noisy_depth_still_finds_removed_object() {
        let mut m = mem_with(MUG.0, MUG.1);
        let g = relook(&mut m, [0.28, 0.0, 0.35], &[], 0.008, 10);
        assert!(g[9], "흔들리는 깊이로도 빈 자리를 봄 {g:?}");
    }

    #[test]
    fn covered_object_is_kept() {
        // 물체 위를 큰 상자(토스터)가 덮음: 깊이가 물체보다 앞 → 가림, 지우지 않음
        let mut m = mem_with(MOUSE.0, MOUSE.1);
        let g = relook(&mut m, [0.28, 0.0, 0.40], &[MOUSE, ([0.3, 0.0, 0.09], [0.28, 0.28, 0.18])], 0.0, 30);
        assert!(!g.iter().any(|&x| x), "가려진 물체를 지움");
        // 물체가 빠졌어도 가려 있으면 알 수 없음 → 남김
        let mut m = mem_with(MOUSE.0, MOUSE.1);
        let g = relook(&mut m, [0.28, 0.0, 0.40], &[([0.3, 0.0, 0.09], [0.28, 0.28, 0.18])], 0.0, 30);
        assert!(!g.iter().any(|&x| x), "가린 자리의 물체를 지움");
    }

    #[test]
    fn out_of_view_object_is_kept() {
        // 카메라가 물체에서 0.5 m 옆을 봄: 화면 밖이라 증거 없음
        let mut m = mem_with(MUG.0, MUG.1);
        let g = relook(&mut m, [0.3, 0.5, 0.35], &[], 0.0, 30);
        assert!(!g.iter().any(|&x| x), "안 본 물체를 지움");
    }

    /// 카메라가 한 자리(0.3, 0, 0.35)에 머묾: 장면마다 boxes 를 그려 빈 자리 판정(검출 없음), 시각은 t0 부터 1 초씩. 장면마다 상태
    fn still(m: &mut Memory, boxes: &[(V3, V3)], noise: f64, n: usize, t0: f64) -> Vec<&'static str> {
        (0..n)
            .map(|i| {
                let d = ray_depth(&[0.3, 0.0, 0.35], boxes, noise, i as u64 + 7);
                m.n_seg += 1;
                m.check_missing(&HashSet::new(), TK, &DOWN, &[0.3, 0.0, 0.35], &d, TW, TH, 0.0, hand_px(boxes).as_deref(), t0 + i as f64);
                m.objs[0].state
            })
            .collect()
    }
    /// 머그 위를 지나는 손(머그 윗면보다 높은 넓적한 상자)
    const HAND: (V3, V3) = ([0.3, 0.0, 0.2], [0.14, 0.14, 0.04]);
    /// 장면에 손이 있으면 침입체 화소: 손 상자를 그린 화면(손 깊이가 물체보다 앞인 화소)
    fn hand_px(boxes: &[(V3, V3)]) -> Option<Vec<Hide>> {
        boxes.contains(&HAND).then(|| {
            let (crate::depth::Depth::M(a), crate::depth::Depth::M(b)) = (ray_depth(&[0.3, 0.0, 0.35], &[HAND], 0.0, 1), ray_depth(&[0.3, 0.0, 0.35], &[], 0.0, 1)) else { unreachable!() };
            a.iter().zip(&b).map(|(h, d)| if h < d { Hide::Hand } else { Hide::No }).collect()
        })
    }

    #[test]
    fn still_camera_that_never_saw_it_here_keeps_it() {
        // 이 자리에서 물체가 있다고 본 적 없이 처음부터 빈 자리(깊이 모델의 같은 자리 고정 오차일 수 있음): 두 자리에서 봐야 사라짐
        let mut m = mem_with(MUG.0, MUG.1);
        assert!(still(&mut m, &[], 0.0, 10, 0.0).iter().all(|&s| s == "seen"));
    }

    #[test]
    fn still_camera_removes_only_after_a_cover() {
        // 같은 자리에서 있음을 본 뒤 덮임 없이 빈 자리(깊이 모델 깜빡임과 구별 못 함): 남김. 덮임 뒤 빈 자리는 hand_takes_object_… 시험
        let mut m = mem_with(MUG.0, MUG.1);
        assert!(still(&mut m, &[MUG], 0.0, 3, 0.0).iter().all(|&s| s == "seen"));
        assert!(still(&mut m, &[], 0.0, 6, 3.0).iter().all(|&s| s == "seen"));
    }

    #[test]
    fn still_sensor_camera_removes_moved_object_without_a_cover() {
        // 센서 깊이(Raw), 손을 못 본 채 옮겨짐. 새 자리 물체의 상자가 옛 상자 귀퉁이와 겹쳐도 옛 자리는 LOW_NEED 장 뒤 carried
        let cam = [0.3, 0.0, 0.35];
        let new: (V3, V3) = ([0.3, 0.075, 0.05], MUG.1);
        let run = |boxes: &[(V3, V3)]| {
            let mut m = mem_with(MUG.0, MUG.1);
            let old = m.objs[0].id;
            for i in 0..5 {
                m.n_seg += 1;
                m.update(0.9, &box_surface(new.0, new.1), 0.3, i as f64, 1, || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, None, None);
            }
            assert_eq!(m.objs.len(), 2);
            let other = m.objs.iter().find(|o| o.id != old).unwrap().id;
            let mut look = |b: &[(V3, V3)], seen: &[u32], i: usize| {
                let crate::depth::Depth::M(d) = ray_depth(&cam, b, 0.002, i as u64 + 1) else { unreachable!() };
                let d = crate::depth::Depth::Raw { d: d.iter().map(|z| (z * 1000.0) as u16).collect::<Vec<_>>().into(), per_m: 1000.0, model: false };
                m.n_seg += 1;
                m.check_missing(&seen.iter().copied().collect(), TK, &DOWN, &cam, &d, TW, TH, 0.0, None, 60.0 + i as f64);
                m.objs.iter().find(|o| o.id == old).map(|o| o.state)
            };
            look(&[MUG], &[old], 0);
            (1..9).map(|i| look(boxes, &[other], i)).collect::<Vec<_>>()
        };
        let g = run(&[new]);
        assert_eq!(g.iter().position(|&s| s == Some("carried")), Some(LOW_NEED as usize - 1), "{g:?}");
        assert!(run(&[MUG, new]).iter().all(|&s| s == Some("seen")), "검출만 빠진 물체는 남음");
    }

    #[test]
    fn moved_object_relinks_as_soon_as_its_old_place_is_seen_empty() {
        // 센서 깊이, 가만히 선 카메라: 머그를 손이 옮김(덮임 못 봄) → 새 자리에 생김새가 같은 물체 → 옛 자리 빔 FAST_GONE_N 장에 같은 id 로 이음
        // (전에는 LOW_NEED 장 빔 + CARRY 를 기다림)
        let cam = [0.3, 0.0, 0.35];
        let new: (V3, V3) = ([0.3, 0.16, 0.05], MUG.1);
        let mut m = mem_with(MUG.0, MUG.1);
        let old = m.objs[0].id;
        m.objs[0].gallery = vec![Rec { proto: at_cos(1.0).into(), sig: None, dir: [1.0, 0.0, 0.0], jaw: 0.0, px: 4000, z: Default::default() }];
        let look = |m: &mut Memory, b: &[(V3, V3)], seen: &[u32], i: usize| {
            let crate::depth::Depth::M(d) = ray_depth(&cam, b, 0.002, i as u64 + 1) else { unreachable!() };
            let d = crate::depth::Depth::Raw { d: d.iter().map(|z| (z * 1000.0) as u16).collect::<Vec<_>>().into(), per_m: 1000.0, model: false };
            m.n_seg += 1;
            m.check_missing(&seen.iter().copied().collect(), TK, &DOWN, &cam, &d, TW, TH, 0.0, None, 60.0 + i as f64);
        };
        look(&mut m, &[MUG], &[old], 0);
        let l = crate::ident::Look { track: 9, proto: Some(at_cos(0.95).into()), jaw: 0.0, px: 4000, sig: None };
        for i in 0..ABSENT_MIN_OBS {
            m.n_seg += 1;
            m.update(0.9, &box_surface(new.0, new.1), 0.3, 61.0 + i as f64, 1, || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, Some(cam), Some(&l));
        }
        let fresh = m.objs.iter().find(|o| o.id != old).unwrap().id;
        let mut n = 0;
        while m.objs.iter().any(|o| o.id == fresh) && n < 8 {
            n += 1;
            look(&mut m, &[new], &[fresh], n);
        }
        assert_eq!(n, FAST_GONE_N as usize, "옛 자리 빔 두 장에 이음");
        let live: Vec<&Obj> = m.objs.iter().filter(|o| !o.off_desk()).collect();
        assert_eq!(live.len(), 1);
        assert_eq!(live[0].id, old);
        assert!((live[0].pos[1] - 0.16).abs() < 0.02, "새 자리");
    }

    #[test]
    fn still_camera_and_unchanged_object_stays() {
        // 검출만 빠지고 물체는 그대로(깊이 흔들림 ±8 mm): 같은 자리 카메라로 30 장 봐도 남음
        for (what, ob) in [("머그", MUG), ("마우스", MOUSE)] {
            for noise in [0.0, 0.008] {
                let mut m = mem_with(ob.0, ob.1);
                assert!(still(&mut m, &[ob], noise, 30, 0.0).iter().all(|&s| s == "seen"), "{what} 흔들림 {noise}: 있는 물체를 지움");
            }
        }
    }

    #[test]
    fn hand_takes_object_then_it_is_carried_and_relinked_with_same_id() {
        // 있음 → 손이 위를 덮음 → 빈 자리: carried. 그 뒤 한 번도 비어 있는 걸 못 본 자리에 나타난 같은 물체도 같은 id 로 이음
        let mut m = mem_with(MUG.0, MUG.1);
        let old = m.objs[0].id;
        still(&mut m, &[MUG], 0.0, 3, 0.0);
        assert!(still(&mut m, &[MUG, HAND], 0.0, 2, 3.0).iter().all(|&s| s == "seen"), "손에 덮인 동안은 그대로");
        assert_eq!(still(&mut m, &[], 0.0, 3, 5.0), vec!["seen", "seen", "carried"]);
        let at = [0.1, 0.45, 0.05];
        let pts = box_surface(at, MUG.1);
        for i in 0..5 {
            m.n_seg += 1;
            m.update(0.9, &pts, 0.3, 10.0 + i as f64, 1, || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, None, None);
        }
        same_look(&mut m);
        m.merge_pass();
        assert_eq!(m.objs.len(), 1, "옛 기록은 새 자리로 합쳐짐");
        let o = &m.objs[0];
        assert_eq!((o.id, o.state), (old, "seen"));
        assert!(o.moved_from.is_some_and(|p| (p[0] - MUG.0[0]).abs() < 0.01) && (o.pos[1] - 0.45).abs() < 0.01);
    }

    #[test]
    fn relink_pairs_are_chosen_jointly_not_first_come() {
        // 옛 A · B, 새 X · Y: A–X 0.90 이 가장 높지만 그걸 고르면 B 는 X 밖에 없어 못 이음. 합이 큰 묶음(A–Y 0.85, B–X 0.88)을 고름
        let pairs = vec![(0.90, 0, 10), (0.88, 1, 10), (0.85, 0, 11)];
        let mut got = best_matching(&pairs);
        got.sort_by_key(|t| t.1);
        assert_eq!(got.iter().map(|t| (t.1, t.2)).collect::<Vec<_>>(), vec![(0, 11), (1, 10)]);
    }

    #[test]
    fn object_already_there_before_the_hand_came_is_not_the_carried_ones_successor() {
        // moved_swap: 손이 머그 A 를 들고 가는 동안, 처음부터 다른 자리에 있던 닮은 머그 B 가 A 의 새 자리 물체로 이어져 B 의 id 가 사라졌다.
        // 손이 A 를 덮기 전부터 있던 물체는 A 를 잇지 않는다(A 는 carried 로 남고 B 는 제 id 그대로)
        let mut m = mem_with(MUG.0, MUG.1);
        let a = m.objs[0].id;
        let pts = box_surface([0.1, 0.45, 0.05], MUG.1);
        for i in 0..5 {
            m.n_seg += 1;
            m.update(0.9, &pts, 0.3, 0.5 + 0.1 * i as f64, 1, || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, None, None);
        }
        let b = m.objs.iter().find(|o| o.id != a).unwrap().id;
        still(&mut m, &[MUG], 0.0, 3, 1.0);
        still(&mut m, &[MUG, HAND], 0.0, 2, 3.0);
        still(&mut m, &[], 0.0, 3, 5.0);
        assert_eq!(m.objs.iter().find(|o| o.id == a).unwrap().state, "carried");
        same_look(&mut m);
        m.merge_pass();
        let ob = m.objs.iter().find(|o| o.id == b).expect("B 는 제 id 그대로");
        assert!(ob.moved_from.is_none());
        assert_eq!(m.objs.iter().find(|o| o.id == a).map(|o| o.state), Some("carried"));
    }

    #[test]
    fn carried_object_not_seen_again_becomes_gone() {
        let mut m = mem_with(MUG.0, MUG.1);
        still(&mut m, &[MUG], 0.0, 3, 0.0);
        still(&mut m, &[MUG, HAND], 0.0, 2, 3.0);
        still(&mut m, &[], 0.0, 3, 5.0);
        assert_eq!(m.objs[0].state, "carried");
        // CARRY_S 안: 그대로, 지나면 gone(화면 밖을 보는 장면에서도)
        relook(&mut m, [0.3, 0.6, 0.35], &[], 0.0, 1);
        assert_eq!(m.objs[0].state, "carried");
        let d = ray_depth(&[0.3, 0.6, 0.35], &[], 0.0, 1);
        m.check_missing(&HashSet::new(), TK, &DOWN, &[0.3, 0.6, 0.35], &d, TW, TH, 0.0, None, 7.0 + CARRY_S + 1.0);
        assert_eq!(m.objs[0].state, "gone");
    }

    #[test]
    fn merged_neighbour_loses_only_the_removed_part() {
        // 머그와 옆 상자가 한 물체로 합쳐진 기억: 머그만 치우면 물체는 남고 머그 자리 칸만 빠짐(옛 머그 자리에 낡은 점이 남지 않음)
        let side = ([0.3, 0.1, 0.04], [0.08, 0.1, 0.08]);
        let mut m = Memory::new(0.006, 0.04);
        let mut pts = box_surface(MUG.0, MUG.1);
        pts.extend(box_surface(side.0, side.1));
        for i in 0..5 {
            m.n_seg += 1;
            m.update(0.9, &pts, 0.3, i as f64, 1, || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, None, None);
        }
        assert_eq!(m.objs.len(), 1);
        // 옆 상자는 계속 검출됨(seen), 머그 자리는 빔
        for i in 0..6 {
            let cam = [0.28 + 0.01 * i as f64, 0.05, 0.35];
            let d = ray_depth(&cam, &[side], 0.0, i as u64 + 1);
            m.n_seg += 1;
            let seen: HashSet<u32> = [m.objs[0].id].into();
            m.check_missing(&seen, TK, &DOWN, &cam, &d, TW, TH, 0.0, None, i as f64);
        }
        let o = &m.objs[0];
        assert_eq!(o.state, "seen");
        let mean = |v: &OV| [0, 1, 2].map(|j| v.sum[j] as f64 / v.n as f64);
        let in_mug = o.cells.values().filter(|v| { let p = mean(v); p[2] > 0.02 && (p[0] - 0.3).abs() < 0.035 && p[1].abs() < 0.035 }).count();
        let in_side = o.cells.values().filter(|v| { let p = mean(v); p[2] > 0.02 && p[1] > 0.06 }).count();
        assert_eq!(in_mug, 0, "치운 머그 자리 칸이 남음");
        assert!(in_side > 50, "옆 상자 칸은 남음({in_side})");
    }

    /// 머그를 지운 기억에 at 자리의 같은 모양 물체를 5 번 보고 병합 단계를 돎: (옛 id, 옛 자리를 든 물체의 id, 책상 위 물체 수)
    /// 모든 물체에 같은 생김새 기록
    fn same_look(m: &mut Memory) {
        look_as(m, &|_| vec![1.0, 0.0]);
    }

    /// 물체마다 생김새 기록 하나(옮겨짐 잇기는 생김새 기록으로)
    fn look_as(m: &mut Memory, v: &dyn Fn(u32) -> Vec<f32>) {
        for o in m.objs.iter_mut() {
            o.gallery = vec![Rec { proto: v(o.id).into(), sig: None, dir: [0.0; 3], jaw: 0.0, px: GALLERY_MIN_PX, z: Default::default() }];
        }
    }

    fn moved_to(at: V3) -> (u32, Option<u32>, usize) {
        let mut m = mem_with(MUG.0, MUG.1);
        relook(&mut m, [0.28, 0.0, 0.35], &[], 0.0, 4);
        assert_eq!(m.objs[0].state, "gone");
        let old = m.objs[0].id;
        let pts = box_surface(at, MUG.1);
        for i in 0..5 {
            m.n_seg += 1;
            m.update(0.9, &pts, 0.3, 10.0 + i as f64, 1, || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, None, None);
        }
        same_look(&mut m);
        m.merge_pass();
        let linked = m.objs.iter().find(|o| o.moved_from.is_some()).map(|o| o.id);
        (old, linked, m.objs.iter().filter(|o| !o.off_desk()).count())
    }

    #[test]
    fn surface_merge_needs_same_look() {
        // 칸이 절반 겹친 두 물체(앞 관측의 생김새와 다르면 찾기에서 따로): 생김새가 다르면 둘로, 같으면 하나로
        let mut m = Memory::new(0.012, 0.04);
        let a = seen_as(&mut m, 0, 10, &at_cos(1.0));
        let b = seen_as(&mut m, 5, 10, &at_cos(0.0));
        assert_ne!(a, b, "생김새가 다른 관측은 칸이 반만 겹치면 새 물체");
        for _ in 0..2 {
            assert_eq!(seen_as(&mut m, 0, 10, &at_cos(1.0)), a);
            assert_eq!(seen_as(&mut m, 5, 10, &at_cos(0.0)), b);
        }
        assert_eq!(m.merge_pass_with(&|id| Some(if id == a { at_cos(1.0) } else { at_cos(0.3) })), 0);
        assert_eq!(m.merge_pass_with(&|id| Some(if id == a { at_cos(1.0) } else { at_cos(0.9) })), 1);
        assert_eq!(m.objs.len(), 1);
        // 생김새가 없으면 칸 IoU 만으로(반 겹침 = IoU 1/3: 둘로)
        let mut m = Memory::new(0.012, 0.04);
        block(&mut m, 0, 10);
        (m.objs[0].state, m.objs[0].last_seen) = ("gone", -1.0);
        block(&mut m, 5, 10);
        m.objs[0].state = "seen";
        m.objs[0].mdirty = true;
        assert_eq!(m.merge_pass_with(&|_| None), 0);
    }

    #[test]
    fn touching_piece_merges_only_when_it_looks_the_same() {
        // 몸통(5 칸) 옆에 맞닿아 따로 잡힌 2 칸 조각: 생김새가 아주 닮으면 한 물체, 종류만 닮으면 둘
        for (c, want) in [(0.95, 1), (0.7, 0)] {
            let mut m = Memory::new(0.012, 0.04);
            let a = seen_as(&mut m, 0, 5, &at_cos(1.0));
            let b = seen_as(&mut m, 5, 2, &at_cos(c));
            assert_ne!(a, b);
            for _ in 0..2 {
                assert_eq!(seen_as(&mut m, 0, 5, &at_cos(1.0)), a);
                assert_eq!(seen_as(&mut m, 5, 2, &at_cos(c)), b);
            }
            assert_eq!(m.merge_pass_with(&|id| Some(if id == a { at_cos(1.0) } else { at_cos(c) })), want, "cos {c}");
        }
    }

    #[test]
    fn neighbours_45_mm_apart_do_not_merge_through_coarse_cells() {
        // sim twin: 파란 병뚜껑과 45 mm 옆 파란 상자(생김새 0.84)가 굵은 칸(4 cm) 이웃이라 '맞닿음 1.00' 으로 합쳐졌다.
        // 날 점 틈 45 mm 는 생김새가 닮아도(0.95) 두 물체(맞붙은 조각이 합쳐지는 것은 touching_piece_merges_only_when_it_looks_the_same)
        for (gap, want) in [(0.045, 0)] {
            let mut m = Memory::new(0.006, 0.04);
            let pts = |x0: f64, x1: f64| -> Vec<(V3, [u8; 3])> {
                let mut p = vec![];
                let mut x = x0;
                while x <= x1 + 1e-9 {
                    for y in 0..6 {
                        for z in 0..6 {
                            p.push(([x, 0.005 + y as f64 * 0.005, 0.005 + z as f64 * 0.005], [128u8, 128, 128]));
                        }
                    }
                    x += 0.005;
                }
                p
            };
            let up = |m: &mut Memory, p: &[(V3, [u8; 3])], c: f32| {
                m.n_seg += 1;
                let l = crate::ident::Look { track: 0, proto: Some(at_cos(c).into()), jaw: 0.0, px: 5000, sig: None };
                m.update(0.9, p, 1.0, 0.0, 1, || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, None, Some(&l))
            };
            let (pa, pb) = (pts(0.0, 0.045), pts(0.045 + gap, 0.045 + gap + 0.04));
            let a = up(&mut m, &pa, 1.0);
            let b = up(&mut m, &pb, 0.95);
            assert_ne!(a, b);
            for _ in 0..4 {
                assert_eq!(up(&mut m, &pa, 1.0), a);
                assert_eq!(up(&mut m, &pb, 0.95), b);
            }
            assert_eq!(m.merge_pass_with(&|id| Some(if id == a { at_cos(1.0) } else { at_cos(0.95) })), want, "틈 {gap}");
        }
    }

    /// 집게가 들어간 고리(테이프)가 6 cm 밀리거나, 놓은 고리가 추정보다 6 cm 옆에 있음: 그 뒤 제대로 본 장면에서 통째로 옮겨 가고 고리는 하나로 남는다. 닿지 않은 물체는 그대로
    #[test]
    fn an_object_pushed_or_put_down_elsewhere_moves_as_a_whole() {
        let ring = |c: [f64; 2]| -> Vec<(V3, [u8; 3])> {
            (0..120).flat_map(|i| (0..4).flat_map(move |r| (0..6).map(move |z| {
                let (s, k) = (i as f64 * std::f64::consts::TAU / 120.0).sin_cos();
                let r = 0.038 + 0.003 * r as f64;
                ([c[0] + r * k, c[1] + r * s, -0.012 + 0.009 * z as f64], [200u8; 3])
            }))).collect()
        };
        let crop = || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() };
        let (a, b) = ([0.244, 0.049], [0.305, 0.060]);
        for (touch, put) in [(true, false), (false, true), (false, false)] {
            let mut m = Memory::new(0.006, 0.02);
            let seen = |m: &mut Memory, c: [f64; 2], t: f64| {
                m.n_seg += 1;
                m.settle(&ring(c), None, t, |_| true.into());
                m.update(0.9, &ring(c), 0.3, t, 1, crop, None, None)
            };
            let id = seen(&mut m, a, 1.0);
            for i in 0..4 {
                assert_eq!(seen(&mut m, a, 2.0 + i as f64), id);
            }
            m.touched(&[[if touch { 0.20 } else { 0.40 }, 0.049, 0.0]]);
            if put {
                let at = m.objs[m.at[&id] as usize].pose;
                m.hold(id, at);
                m.carry_to(id, at);
                m.release(id).unwrap();
            }
            assert_eq!(m.settling(), touch || put);
            for i in 0..3 {
                seen(&mut m, b, 100.0 + i as f64);
            }
            let o = &m.objs[m.at[&id] as usize];
            if touch || put {
                assert!((o.pos[0] - b[0]).hypot(o.pos[1] - b[1]) < 0.004 && o.extent[0] < 0.10, "{:?} {:?}", o.pos, o.extent);
                assert!(!m.settling() && m.objs.len() == 1);
            }
        }
    }

    /// 두 고리가 겹쳐 굳은 기억: 건드린 뒤 같은 테이프를 세 번 잘 보면 옛 모양을 버리고 지금 본 고리 하나로. 못 본 채 시간이 지나도 섞이지 않는다
    #[test]
    fn a_wrong_remembered_shape_is_rebuilt_from_what_is_seen() {
        let ring = |c: [f64; 2]| -> Vec<(V3, [u8; 3])> {
            (0..120).flat_map(|i| (0..4).flat_map(move |r| (0..6).map(move |z| {
                let (s, k) = (i as f64 * std::f64::consts::TAU / 120.0).sin_cos();
                let r = 0.038 + 0.003 * r as f64;
                ([c[0] + r * k, c[1] + r * s, -0.012 + 0.009 * z as f64], [200u8; 3])
            }))).collect()
        };
        let both: Vec<_> = ring([0.244, 0.049]).into_iter().chain(ring([0.290, 0.049])).collect();
        let crop = || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() };
        let mut m = Memory::new(0.006, 0.02);
        for i in 0..4 {
            m.n_seg += 1;
            m.update(0.9, &both, 0.3, i as f64, 1, crop, None, None);
        }
        m.objs[0].gallery = vec![Rec { proto: at_cos(1.0).into(), sig: None, dir: [0.0; 3], jaw: 0.0, px: GALLERY_MIN_PX, z: Default::default() }];
        m.touched(&[[0.244, 0.049, 0.0]]);
        let look = crate::ident::Look { proto: Some(at_cos(0.98).into()), ..Default::default() };
        for i in 0..3 {
            assert!(m.objs[0].extent[0] > 0.11 && m.settling(), "{i}: {:?} {}", m.objs[0].extent, m.settling());
            m.settle(&ring([0.300, 0.060]), Some(&look), 10.0 + i as f64, |_| true.into());
            m.settle_lean();
        }
        let o = &m.objs[0];
        assert!(!m.settling() && o.extent[0] < 0.10 && (o.pos[0] - 0.300).abs() < 0.004 && (o.pos[1] - 0.060).abs() < 0.004, "{:?} {:?}", o.pos, o.extent);
        // 화면의 촘촘한 점도 함께 버린다
        assert_eq!(m.owns, vec![crate::owned::Own::Forget { id: o.id, back: None }]);
    }

    /// 놓은 뒤 아직 자리를 모르는 고리 곁에 같은 테이프의 한쪽이 보임: 새 물체가 아니다. 닮지 않았거나, 멀거나, 기다리는 물체가 없으면 새 물체
    #[test]
    fn a_piece_beside_an_object_waiting_for_a_view_is_not_new() {
        let ring = |c: [f64; 2], part: usize| -> Vec<(V3, [u8; 3])> {
            (0..part).flat_map(|i| (0..6).map(move |z| { let (s, k) = (i as f64 * std::f64::consts::TAU / 120.0).sin_cos(); ([c[0] + 0.041 * k, c[1] + 0.041 * s, 0.008 * z as f64], [200u8; 3]) })).collect()
        };
        let mut m = Memory::new(0.006, 0.02);
        for i in 0..4 {
            m.n_seg += 1;
            m.update(0.9, &ring([0.258, 0.062], 120), 0.3, i as f64, 1, || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, None, None);
        }
        m.objs[0].gallery = vec![Rec { proto: at_cos(1.0).into(), sig: None, dir: [0.0; 3], jaw: 0.0, px: GALLERY_MIN_PX, z: Default::default() }];
        let ask = |m: &Memory, c: [f64; 2], cos: f32| {
            let o = Obs::new(&ring(c, 40), 0.02);
            m.piece_of_waiting(&o.ext, &o.c, Some(&crate::ident::Look { proto: Some(at_cos(cos).into()), ..Default::default() }))
        };
        assert_eq!(ask(&m, [0.282, 0.062], 0.9), None, "기다리지 않음");
        m.touched(&[[0.258, 0.062, 0.0]]);
        assert_eq!(ask(&m, [0.282, 0.062], 0.9), Some(m.objs[0].id));
        assert_eq!((ask(&m, [0.282, 0.062], 0.6), ask(&m, [0.40, 0.062], 0.9)), (None, None));
    }

    /// 닿은 뒤 옛 자리가 화면 밖이어도, 아주 닮은 물체가 11 cm 옆에 보이면 그리로 옮긴다. 덜 닮으면(다른 테이프) 그대로 둔다
    #[test]
    fn a_pushed_object_is_found_where_only_the_new_place_is_seen() {
        let ring = |c: [f64; 2]| -> Vec<(V3, [u8; 3])> {
            (0..120).flat_map(|i| (0..4).flat_map(move |r| (0..6).map(move |z| {
                let (s, k) = (i as f64 * std::f64::consts::TAU / 120.0).sin_cos();
                let r = 0.038 + 0.003 * r as f64;
                ([c[0] + r * k, c[1] + r * s, -0.012 + 0.009 * z as f64], [200u8; 3])
            }))).collect()
        };
        for (cos, moves) in [(0.95, true), (0.6, false)] {
            let mut m = Memory::new(0.006, 0.02);
            let crop = || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() };
            for i in 0..4 {
                m.n_seg += 1;
                m.update(0.9, &ring([0.194, 0.042]), 0.3, i as f64, 1, crop, None, None);
            }
            m.objs[0].gallery = vec![Rec { proto: at_cos(1.0).into(), sig: None, dir: [0.0; 3], jaw: 0.0, px: GALLERY_MIN_PX, z: Default::default() }];
            let look = crate::ident::Look { proto: Some(at_cos(cos).into()), ..Default::default() };
            // 건드린 뒤에는 옛 자리에서 본 것도 닮아야 그 물체다
            let old = ring([0.194, 0.042]);
            let at_old = |m: &Memory| m.record_of(&Det { pts: &old, dist: 0.3, look: Some(&look) }, &|_| None).is_some();
            assert!(at_old(&m));
            m.touched(&[[0.194, 0.042, 0.0]]);
            assert_eq!(at_old(&m), moves);
            m.settle(&ring([0.304, 0.042]), Some(&look), 9.0, |p| (p[0] > 0.25).into());
            m.settle_lean();
            assert_eq!((m.objs[0].pos[0] - 0.304).abs() < 0.004, moves, "cos {cos}: {:?}", m.objs[0].pos);
        }
    }

    #[test]
    fn seen_apart_never_merges() {
        // 한 장면에서 따로 검출된 적이 APART_N 번 넘는 두 물체는 칸이 겹치고 생김새가 같아도 둘(맞닿은 똑같은 머그 둘)
        let mut m = Memory::new(0.012, 0.04);
        let a = seen_as(&mut m, 0, 5, &at_cos(1.0));
        let b = seen_as(&mut m, 5, 2, &at_cos(1.0));
        for _ in 0..APART_N {
            m.n_seg += 1;
            assert_eq!((obs(&mut m, 0, 5), obs(&mut m, 5, 2)), (a, b));
        }
        assert_eq!(m.merge_pass_with(&|_| Some(at_cos(1.0))), 0);
        assert_eq!(m.objs.len(), 2);
    }

    #[test]
    fn pieces_from_overlapping_masks_are_not_seen_apart() {
        // 같은 장면들에 함께 검출됐어도 그 장면마다 두 마스크가 겹쳤으면(물체 전체와 그 부분) 따로 보인 것이 아님: 맞닿고 닮으면 한 물체
        let mut m = Memory::new(0.012, 0.04);
        let a = seen_as(&mut m, 0, 5, &at_cos(1.0));
        let b = seen_as(&mut m, 5, 2, &at_cos(1.0));
        for _ in 0..APART_N {
            m.n_seg += 1;
            assert_eq!((obs(&mut m, 0, 5), obs(&mut m, 5, 2)), (a, b));
            m.mark_nested(a, b);
        }
        let (oa, ob) = (&m.objs[m.at[&a] as usize], &m.objs[m.at[&b] as usize]);
        assert_eq!(together_n(oa, ob), 0);
        assert_eq!(m.merge_pass_with(&|_| Some(at_cos(1.0))), 1);
    }

    #[test]
    fn object_rising_above_anothers_top_stays_apart_unless_it_looks_the_same() {
        // 아래 물체(높이 3 칸) 윗면 위에 맞닿아 한 칸 솟은 물체(그릇에 세운 상자): 덜 닮으면(0.82) 둘, 아주 닮으면(0.95, 한 물체의 위 · 아래 조각) 하나
        let obs = |m: &mut Memory, xs: std::ops::Range<i32>, zs: std::ops::Range<i32>, v: &[f32]| {
            m.n_seg += 1;
            let mut pts = vec![];
            for x in xs.clone() {
                for y in 0..4 {
                    for z in zs.clone() {
                        // z 로 1 cm 간격 넷(위아래로 맞붙은 덩어리의 날 점이 1 cm 안)
                        for dz in [0.005, 0.015, 0.025, 0.035] {
                            pts.push(([x as f64 * 0.04 + 0.02, y as f64 * 0.04 + 0.02, z as f64 * 0.04 + dz], [128u8, 128, 128]));
                        }
                    }
                }
            }
            let l = crate::ident::Look { track: 0, proto: Some(v.to_vec().into()), jaw: 0.0, px: 5000, sig: None };
            m.update(0.9, &pts, 1.0, 0.0, 1, || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, None, Some(&l))
        };
        for (c, want) in [(0.82, 0), (0.95, 1)] {
            let mut m = Memory::new(0.012, 0.04);
            let a = obs(&mut m, 0..5, 0..3, &at_cos(1.0));
            let b = obs(&mut m, 1..4, 3..4, &at_cos(c));
            assert_ne!(a, b);
            for _ in 0..3 {
                obs(&mut m, 0..5, 0..3, &at_cos(1.0));
                obs(&mut m, 1..4, 3..4, &at_cos(c));
            }
            assert_eq!(m.merge_pass_with(&|id| Some(if id == a { at_cos(1.0) } else { at_cos(c) })), want, "cos {c}");
        }
    }

    #[test]
    fn carried_object_keeps_its_id_when_a_new_piece_at_its_place_merges() {
        // 집게가 몸통(x 0–4)을 쥐고 놓음(같은 자리) → 그 자리에 새로 잡힌 같은 생김새 조각(x 3–4)과 합쳐도 남는 id 는 쥐었던 물체
        let mut m = Memory::new(0.012, 0.04);
        let a = seen_as(&mut m, 0, 5, &at_cos(1.0));
        for _ in 0..3 {
            assert_eq!(seen_as(&mut m, 0, 5, &at_cos(1.0)), a);
        }
        let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(m.hold(a, (eye, [0.0; 3])));
        // 쥔 동안 같은 자리 관측은 새 물체가 받는다
        let b = seen_as(&mut m, 3, 2, &at_cos(1.0));
        assert_ne!(a, b);
        m.release(a);
        for _ in 0..8 {
            seen_as(&mut m, 3, 2, &at_cos(1.0));
        }
        m.merge_pass_with(&|_| Some(at_cos(1.0)));
        assert!(m.objs.iter().any(|o| o.id == a), "쥐었던 물체 id 가 남아야");
        assert!(!m.objs.iter().any(|o| o.id == b));
    }

    #[test]
    fn detection_beside_a_flat_sheet_does_not_join_it() {
        // 납작한 종이(16 × 16 × 1 cm)와 같은 생김새의 관측: 종이 위면 종이에, 종이 가로 상자에서 12 cm 밖이면 새 물체
        let up = |m: &mut Memory, x0: f64, y0: f64, w: f64, h: f64| {
            m.n_seg += 1;
            let mut pts = vec![];
            let n = (w / 0.01) as i32;
            let nz = (h / 0.005).max(1.0) as i32;
            for i in 0..n {
                for j in 0..n {
                    for k in 0..nz {
                        pts.push(([x0 + i as f64 * 0.01, y0 + j as f64 * 0.01, k as f64 * 0.005], [128u8, 128, 128]));
                    }
                }
            }
            let l = crate::ident::Look { track: 0, proto: Some(at_cos(1.0).into()), jaw: 0.0, px: 5000, sig: None };
            m.update(0.9, &pts, 1.0, 0.0, 1, || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, None, Some(&l))
        };
        let mut m = Memory::new(0.012, 0.04);
        let paper = up(&mut m, 0.0, 0.0, 0.16, 0.01);
        for _ in 0..3 {
            assert_eq!(up(&mut m, 0.0, 0.0, 0.16, 0.01), paper);
        }
        assert_eq!(up(&mut m, 0.04, 0.04, 0.06, 0.01), paper);
        assert_ne!(up(&mut m, 0.30, 0.0, 0.06, 0.03), paper);
    }

    #[test]
    fn flat_desk_like_patch_is_dropped_but_a_desk_like_box_stays() {
        // 책상과 닮은(코사인 0.9) 마스크로 세 번 본 물체: 평평하면(높이 1 cm) 책상 판으로 지우고, 높으면(20 cm) 남김. 덜 닮으면(0.6) 평평해도 남김
        for (h, c, gone) in [(0.01, 0.9, true), (0.2, 0.9, false), (0.01, 0.6, false)] {
            let mut m = Memory::new(0.012, 0.04);
            let a = block(&mut m, 0, 2);
            for _ in 0..3 {
                m.add_desk(a, c);
            }
            (m.objs[0].extent[2], m.objs[0].pos[2]) = (h, h / 2.0);
            m.prune(0.0);
            assert_eq!(m.objs.is_empty(), gone, "h {h} cos {c}");
        }
    }

    #[test]
    fn small_object_is_not_taken_by_stray_cells_of_a_far_object() {
        // 몸통(x 0–4)을 네 번 봄, 한 장면은 마스크가 옆 9 칸까지 덮어 옅은 칸(지지 1)을 남김 → 9 칸에 놓인 작은 물체는 새 물체
        let pts = |xs: &[i32], n: i32| -> Vec<(V3, [u8; 3])> {
            let mut p = vec![];
            for &x in xs {
                for y in 0..n {
                    for z in 0..n {
                        // x 로는 1 cm 간격 넷(맞붙은 덩어리의 날 점이 1 cm 안): 칸 가운데 하나만 두면 맞붙은 덩어리도 4 cm 떨어져 보임
                        for dx in [0.005, 0.015, 0.025, 0.035] {
                            p.push(([x as f64 * 0.04 + dx, y as f64 * 0.04 + 0.02, z as f64 * 0.04 + 0.02], [128u8, 128, 128]));
                        }
                    }
                }
            }
            p
        };
        let up = |m: &mut Memory, p: &[(V3, [u8; 3])]| {
            m.n_seg += 1;
            m.update(0.9, p, 1.0, 0.0, 1, || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, None, None)
        };
        let mut m = Memory::new(0.012, 0.04);
        let a = up(&mut m, &pts(&[0, 1, 2, 3, 4], 5));
        for _ in 0..3 {
            assert_eq!(up(&mut m, &pts(&[0, 1, 2, 3, 4], 5)), a);
        }
        assert_eq!(up(&mut m, &pts(&[0, 1, 2, 3, 4, 9], 5)), a);
        assert_ne!(up(&mut m, &pts(&[9], 1)), a);
    }

    #[test]
    fn nested_piece_seen_together_merges_when_it_looks_the_same() {
        // 분할이 한 장면에 물체 전체(10 칸)와 그 안 조각(2 칸)을 함께 냄: 생김새가 아주 닮으면 한 물체. 덜 닮으면 면이 다를 때(컵 속 상자, 8 mm 안쪽) 둘,
        // 같은 면 위에 있으면 한 물체의 두 기록
        for (c, inside, want) in [(0.9, 0.008, 1), (0.7, 0.008, 0), (0.7, 0.0, 1)] {
            let mut m = Memory::new(0.012, 0.04);
            let a = block(&mut m, 0, 10);
            (m.objs[0].state, m.objs[0].last_seen) = ("gone", -1.0);
            let b = block(&mut m, 4, 2);
            m.objs[0].state = "seen";
            // 둘 다 세 장면에서 함께 따로 검출됨
            for o in m.objs.iter_mut() {
                o.n_obs = 3;
                o.segs = vec![1, 2, 3];
                o.support.values_mut().for_each(|v| *v = 3);
                o.changed();
            }
            std::sync::Arc::make_mut(&mut m.objs[1].cells).values_mut().for_each(|v| v.sum[2] += inside * v.n as f32);
            assert_ne!(a, b);
            assert_eq!(m.merge_pass_with(&|id| Some(if id == a { at_cos(1.0) } else { at_cos(c) })), want, "cos {c}");
        }
    }

    #[test]
    fn moved_out_of_view_reappears_from_another_angle() {
        // 사람이 머그를 화면 밖으로 들고 감(옛 자리 빈 것으로 봄 = gone) → 다른 자리에 다른 방향에서 보인 머그(생김새 cos 0.8 = 다른 시점)
        let mut m = mem_with(MUG.0, MUG.1);
        relook(&mut m, [0.28, 0.0, 0.35], &[], 0.0, 4);
        assert_eq!(m.objs[0].state, "gone");
        let old = m.objs[0].id;
        // 옛 물체의 기록: 앞에서 본 것 둘(서로 다른 시점)
        m.objs[0].gallery = vec![
            Rec { proto: at_cos(1.0).into(), sig: None, dir: [1.0, 0.0, 0.0], jaw: 0.0, px: 4000, z: Default::default() },
            Rec { proto: vec![0.0, 1.0].into(), sig: None, dir: [0.0, 1.0, 0.0], jaw: 0.0, px: 4000, z: Default::default() },
        ];
        let at = [0.15, 0.12, 0.05];
        let pts = box_surface(at, MUG.1);
        let l = crate::ident::Look { track: 9, proto: Some(at_cos(0.8).into()), jaw: 0.0, px: 4000, sig: None };
        // 생김새 0.8(MOVE_SURE_COS 아래)은 새 물체를 MOVE_WAIT_OBS 번 볼 때까지 기다렸다 잇는다
        for i in 0..MOVE_WAIT_OBS {
            m.n_seg += 1;
            m.update(0.9, &pts, 0.3, 10.0 + i as f64, 1, || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, Some([0.0, 0.5, 0.4]), Some(&l));
            m.merge_pass();
            if i + 1 == ABSENT_MIN_OBS + 1 {
                assert!(m.objs.iter().any(|o| o.id == old && o.off_desk()), "몇 번 본 새 물체에는 아직 잇지 않음");
            }
        }
        let live: Vec<&Obj> = m.objs.iter().filter(|o| !o.off_desk()).collect();
        assert_eq!(live.len(), 1);
        assert_eq!(live[0].id, old, "옛 id 를 새 자리에서 이어받음");
        assert!(live[0].moved_from.is_some_and(|p| (p[0] - MUG.0[0]).abs() < 0.01));
        assert!(live[0].gallery.len() >= 2, "새 시점 기록도 더해짐");
        assert_eq!(m.objs.len(), 1, "옛 자리 물체는 지워짐");
    }

    /// 사라진 머그(기록 cos 1.0)와 새 자리에 한쪽만 보인 조각(8 × 2 cm): 생김새가 MOVE_PIECE_COS 넘으면 잇고 아니면 잇지 않음
    /// moved_swap: 들고 간 머그 · 곁에 살아 있는 닮은 머그. 전에 빈 것으로 보인 자리에 놓이면 바로 잇고(아니면 다른 하나일 수 있어 안 이음),
    /// 이은 물체는 새 자리에 남은 먼저 생긴 조각과 합쳐져도 제 id 를 지킨다
    #[test]
    fn carried_object_put_on_a_bare_place_links_beside_a_look_alike_and_keeps_its_id() {
        for bare in [true, false] {
            let mut m = mem_with(MUG.0, MUG.1);
            let a = m.objs[0].id;
            m.objs[0].gallery = vec![Rec { proto: at_cos(1.0).into(), sig: None, dir: [1.0, 0.0, 0.0], jaw: 0.0, px: 4000, z: Default::default() }];
            let l = crate::ident::Look { track: 9, proto: Some(at_cos(0.9).into()), jaw: 0.0, px: 4000, sig: None };
            let see = |m: &mut Memory, at: V3, t: f64| {
                m.n_seg += 1;
                m.update(0.9, &box_surface(at, MUG.1), 0.3, t, 1, || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, None, Some(&l))
            };
            let other = (0..5).map(|i| see(&mut m, [0.1, -0.45, 0.05], 0.5 + 0.1 * i as f64)).last().unwrap();
            assert_ne!(other, a);
            still(&mut m, &[MUG], 0.0, 3, 1.0);
            still(&mut m, &[MUG, HAND], 0.0, 2, 4.0);
            still(&mut m, &[], 0.0, 3, 6.0);
            assert_eq!(m.objs.iter().find(|o| o.id == a).unwrap().state, "carried");
            m.bare.retain(|_, _| false);
            if bare {
                for x in 0..8 {
                    for y in 10..20 {
                        m.bare.insert((x, y), 1);
                    }
                }
            }
            for i in 0..5 {
                see(&mut m, [0.1, 0.45, 0.05], 10.0 + i as f64);
            }
            let mut piece = m.objs.last().unwrap().clone();
            piece.first_t = 9.5;
            m.merge_pass();
            let new = m.objs.iter().find(|o| !o.off_desk() && o.pos[1] > 0.3).unwrap();
            assert_eq!(new.id == a, bare, "빈 자리 {bare}");
            assert!(m.objs.iter().any(|o| o.id == other && o.moved_from.is_none()), "닮은 물체는 제 id 그대로");
            if bare {
                assert!(keeps_id(new, &piece) && !keeps_id(&piece, new), "먼저 생긴 조각과 합쳐도 옮긴 물체 id");
            }
        }
    }
    /// moved_swap: 온 모습을 본 머그가 집게에 가려 조각만 보이는 자리를 거쳐 다시 온전히 보이는 자리로 옮겨지면, 조각 크기와 3 배 넘게 다르다고
    /// 막혀 끝까지 새 물체로 남았다. 앞 자리에서 잰 크기를 기억해 두 번 다 제 id 로 이음
    #[test]
    fn object_seen_only_in_part_at_one_place_keeps_its_known_size_for_the_next_link() {
        let mut m = mem_with(MUG.0, MUG.1);
        let id = m.objs[0].id;
        m.objs[0].gallery = vec![Rec { proto: at_cos(1.0).into(), sig: None, dir: [1.0, 0.0, 0.0], jaw: 0.0, px: 4000, z: Default::default() }];
        let l = crate::ident::Look { track: 9, proto: Some(at_cos(0.95).into()), jaw: 0.0, px: 4000, sig: None };
        for (n, (at, size)) in [([0.1, 0.45, 0.05], [0.02, 0.025, 0.1]), ([0.1, -0.45, 0.05], MUG.1)].into_iter().enumerate() {
            let t = 10.0 * (n + 1) as f64;
            let o = m.objs.iter_mut().find(|o| o.id == id).unwrap();
            (o.state, o.off_t, o.cover_from) = ("carried", t, t - 1.0);
            for i in 0..5 {
                m.n_seg += 1;
                m.update(0.9, &box_surface(at, size), 0.3, t + 0.1 * i as f64, 1, || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, None, Some(&l));
            }
            m.now = t + 1.0;
            m.merge_pass();
            assert_eq!(m.objs.len(), 1, "자리 {n}");
            assert_eq!((m.objs[0].id, m.objs[0].state), (id, "seen"), "자리 {n}");
            assert!((m.objs[0].pos[1] - at[1]).abs() < 0.01);
        }
    }
    /// 생김새 문턱: 온전히 보인 새 물체는 MOVE_COS, 집게 뒤로 조각만 보인 것은 더 엄격한 MOVE_PIECE_COS 아래면 들고 간 물체를 잇지 않는다
    #[test]
    fn carried_object_does_not_link_to_something_that_looks_different() {
        for (size, cos, linked) in [(MUG.1, 0.6, false), (MUG.1, 0.75, true), ([0.02, 0.025, 0.1], 0.75, false), ([0.02, 0.025, 0.1], 0.85, true)] {
            let mut m = mem_with(MUG.0, MUG.1);
            let id = m.objs[0].id;
            m.objs[0].gallery = vec![Rec { proto: at_cos(1.0).into(), sig: None, dir: [1.0, 0.0, 0.0], jaw: 0.0, px: 4000, z: Default::default() }];
            (m.objs[0].state, m.objs[0].off_t, m.objs[0].cover_from) = ("carried", 10.0, 9.0);
            let l = crate::ident::Look { track: 9, proto: Some(at_cos(cos).into()), jaw: 0.0, px: 4000, sig: None };
            for i in 0..MOVE_WAIT_OBS {
                m.n_seg += 1;
                m.update(0.9, &box_surface([0.1, 0.45, 0.05], size), 0.3, 10.1 + 0.1 * i as f64, 1, || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, None, Some(&l));
            }
            m.now = 11.0;
            m.merge_pass();
            assert_eq!(m.objs.iter().any(|o| o.id == id && o.moved_from.is_some()), linked, "크기 {size:?} 생김새 {cos}");
        }
    }
    #[test]
    fn object_detected_in_every_photo_is_not_a_ghost() {
        // 실물 sweep_1225: 첫 자리가 어긋난 흰 테이프가 볼 때마다 검출되는데도 칸 너머로 책상이 보여 헛것으로 지워지던 것.
        // 깊이가 닿았던 바로 그 카메라 자리에서 꿰뚫어 보이면(그 자리에 다른 물체를 놓음) 검출돼도 빈 것으로 셈
        for (detected, stood, gone) in [(true, false, false), (false, false, true), (true, true, true)] {
            let mut m = mem_with(MUG.0, MUG.1);
            let id = m.objs[0].id;
            let (cam, look) = ([0.3, 0.0, 0.35], |b: &[(V3, V3)]| ray_depth(&[0.3, 0.0, 0.35], b, 0.0, 7));
            if stood {
                m.check_missing(&HashSet::from([id]), TK, &DOWN, &cam, &look(&[MUG]), TW, TH, 0.0, None, 9.0);
                assert_eq!(m.objs[0].hit_cam, Some(cam));
            }
            let seen: HashSet<u32> = detected.then_some(id).into_iter().collect();
            for i in 0..GHOST_FREE {
                m.check_missing(&seen, TK, &DOWN, &cam, &look(&[]), TW, TH, 0.0, None, 10.0 + i as f64);
            }
            assert_eq!(ghost(&m.objs[0]), gone, "빈 {} 닿음 {}", m.objs[0].vis_free, m.objs[0].vis_hit);
        }
    }
    #[test]
    fn first_place_off_by_a_few_cm_keeps_its_id() {
        // 실물 sweep_1225: 화면 귀퉁이에 걸쳐 본 펜치의 첫 자리가 37 mm 틀려, 제자리에 새로 생긴 기록과 따로 지워지던 것. 멀리 생긴 것은 전에 빈 자리였어야 이음
        for (dx, linked) in [(0.04, true), (0.2, false)] {
            let mut m = mem_with(MUG.0, MUG.1);
            let id = m.objs[0].id;
            m.objs[0].gallery = vec![Rec { proto: at_cos(1.0).into(), sig: None, dir: [1.0, 0.0, 0.0], jaw: 0.0, px: 4000, z: Default::default() }];
            (m.objs[0].state, m.objs[0].off_t) = ("gone", 10.0);
            let mut b = Obj::new(m.next, [MUG.0[0] + dx, MUG.0[1], MUG.0[2]], MUG.1, 11.0, m.objs[0].look_seg + 1, None);
            (b.n_obs, b.segs, b.gallery) = (MOVE_WAIT_OBS, vec![m.objs[0].look_seg + 1], vec![Rec { proto: at_cos(0.95).into(), sig: None, dir: [1.0, 0.0, 0.0], jaw: 0.0, px: 4000, z: Default::default() }]);
            m.objs.push(b);
            m.next += 1;
            m.reseat();
            m.now = 12.0;
            assert_eq!(m.link_moved(), linked as usize, "{dx}");
            assert_eq!(m.objs.iter().any(|o| o.id == id && !o.off_desk()), linked);
        }
    }
    #[test]
    fn relinked_object_does_not_inherit_the_empty_old_place() {
        // 실물 tape_forget_1222: 옛 자리 빈 장면 수(옮겨짐의 증거)를 새 자리 물체가 받아 헛것(ghost)으로 지워지던 것
        let mut m = mem_with(MUG.0, MUG.1);
        relook(&mut m, [0.28, 0.0, 0.35], &[], 0.0, 4);
        m.objs[0].vis_free = 6;
        let old = m.objs[0].id;
        m.objs[0].gallery = vec![Rec { proto: at_cos(1.0).into(), sig: None, dir: [1.0, 0.0, 0.0], jaw: 0.0, px: 4000, z: Default::default() }];
        let l = crate::ident::Look { track: 9, proto: Some(at_cos(0.95).into()), jaw: 0.0, px: 4000, sig: None };
        for i in 0..5 {
            m.n_seg += 1;
            m.update(0.9, &box_surface([0.15, 0.12, 0.05], MUG.1), 0.3, 10.0 + i as f64, 1, || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, Some([0.0, 0.5, 0.4]), Some(&l));
        }
        m.merge_pass();
        let o = m.objs.iter().find(|o| o.id == old && !o.off_desk()).expect("이음");
        assert!(o.vis_free < GHOST_FREE && !ghost(o));
        m.prune(20.0);
        assert!(m.objs.iter().any(|o| o.id == old), "지우지 않음");
    }

    fn gone_then_piece(cos: f32) -> (u32, Vec<u32>) {
        let mut m = mem_with(MUG.0, MUG.1);
        relook(&mut m, [0.28, 0.0, 0.35], &[], 0.0, 4);
        assert_eq!(m.objs[0].state, "gone");
        let old = m.objs[0].id;
        m.objs[0].gallery = vec![Rec { proto: at_cos(1.0).into(), sig: None, dir: [1.0, 0.0, 0.0], jaw: 0.0, px: 4000, z: Default::default() }];
        let pts = box_surface([0.15, 0.12, 0.05], [0.08, 0.02, 0.1]);
        let l = crate::ident::Look { track: 9, proto: Some(at_cos(cos).into()), jaw: 0.0, px: 4000, sig: None };
        for i in 0..5 {
            m.n_seg += 1;
            m.update(0.9, &pts, 0.3, 10.0 + i as f64, 1, || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, Some([0.0, 0.5, 0.4]), Some(&l));
        }
        m.merge_pass();
        (old, m.objs.iter().filter(|o| !o.off_desk()).map(|o| o.id).collect())
    }

    #[test]
    fn gone_object_links_to_a_partial_view_only_when_it_looks_the_same() {
        let (old, live) = gone_then_piece(0.95);
        assert_eq!(live, vec![old], "한쪽만 보인 새 자리 조각이 옛 id 를 받음");
        let (old, live) = gone_then_piece(0.75);
        assert_eq!(live.len(), 1);
        assert_ne!(live[0], old, "조각은 생김새가 MOVE_PIECE_COS 아래면 잇지 않음");
    }

    #[test]
    fn other_object_at_the_old_place_does_not_count_as_seeing_it() {
        // 옛 자리에 놓인 전혀 다르게 생긴 물체는 새 물체. 조금 다르게 보인 관측은 붙어도 look_seg 는 그대로, 같은 생김새 관측은 올림
        let mut m = mem_with(MUG.0, MUG.1);
        m.objs[0].gallery = vec![Rec { proto: at_cos(1.0).into(), sig: None, dir: [1.0, 0.0, 0.0], jaw: 0.0, px: 4000, z: Default::default() }];
        let pts = box_surface(MUG.0, MUG.1);
        let other = crate::ident::Look { track: 3, proto: Some(vec![0.0, 1.0].into()), jaw: 0.0, px: 4000, sig: None };
        let before = m.objs[0].look_seg;
        let id = m.objs[0].id;
        m.n_seg += 1;
        let b = m.update(0.9, &pts, 0.3, 20.0, 0, || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, None, Some(&other));
        assert_ne!(b, id);
        assert_eq!(m.objs[0].look_seg, before);
        m.objs.pop();
        m.reindex();
        let other = crate::ident::Look { proto: Some(at_cos(0.65).into()), ..other };
        m.n_seg += 1;
        m.update(0.9, &pts, 0.3, 20.0, 0, || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, None, Some(&other));
        assert_eq!(m.objs[0].last_seg, m.n_seg);
        assert_eq!(m.objs[0].look_seg, before);
        let same = crate::ident::Look { proto: Some(at_cos(0.9).into()), ..other };
        m.n_seg += 1;
        m.update(0.9, &pts, 0.3, 21.0, 0, || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, None, Some(&same));
        assert_eq!(m.objs[0].look_seg, m.n_seg);
    }

    #[test]
    fn object_seen_together_with_the_old_one_is_not_it() {
        // 실물 move_1222: 케이블 둘(굵은 다발 #26 · 가는 선 #33)이 같은 장면에 함께 보였는데, #26 이 빈 것으로 보이자 0.20 m 옆 #33 으로 잇던 것.
        // 옛 물체의 최근 관측 생김새가 기록과 달라(굵은 다발) look_seg 가 앞에 머물러도, 같은 장면에 함께 검출된 물체는 그 물체가 아님
        let mut m = Memory::new(0.006, 0.04);
        let crop = || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() };
        let lk = |p: Vec<f32>| crate::ident::Look { track: 1, proto: Some(p.into()), jaw: 0.0, px: 4000, sig: None };
        let (pa, pb) = (box_surface(MUG.0, MUG.1), box_surface([0.15, 0.16, 0.05], MUG.1));
        let c = |x: f64| (x / BARE_CELL).floor() as i32;
        let bare: Vec<u8> = (c(0.10)..=c(0.20)).flat_map(|x| (c(0.11)..=c(0.21)).map(move |y| (x, y))).flat_map(|(x, y): (i32, i32)| x.to_le_bytes().into_iter().chain(y.to_le_bytes())).collect();
        m.restore_bare(&bare);
        for i in 0..5 {
            m.n_seg += 1;
            m.update(0.9, &pa, 0.3, i as f64, 1, crop, None, Some(&lk(at_cos(1.0))));
        }
        let a = m.objs[0].id;
        for i in 0..8 {
            m.n_seg += 1;
            m.update(0.9, &pb, 0.3, 10.0 + i as f64, 1, crop, None, Some(&lk(at_cos(0.95))));
            m.update(0.9, &pa, 0.3, 10.0 + i as f64, 1, crop, None, Some(&lk(at_cos(0.65))));
        }
        let (ia, ib) = (m.objs.iter().position(|o| o.id == a).unwrap(), m.objs.iter().position(|o| o.id != a).unwrap());
        assert!(together_n(&m.objs[ia], &m.objs[ib]) >= 8);
        // 굵은 다발의 관측이 기록과 달랐던 것: 생김새가 맞은 마지막 관측은 처음 다섯 장
        m.objs[ia].look_seg = 5;
        m.objs[ia].state = "gone";
        assert!(m.move_pair(ia, ib, false).is_none() && m.move_pair(ia, ib, true).is_none());
    }

    #[test]
    fn exposed_support_is_removed_from_the_memory() {
        // 테이프 · 책을 치운(쥔 · 옮긴 · 사라진) 자리에 처음 보인 납작한 조각(테이프 구멍으로 보이던 책상 · 책 아래 탁자 면)은 지움.
        // 떠나기 전부터 있던 조각 · 다른 자리 조각 · VACATE_S 넘게 뒤에 놓인 납작한 것은 남김
        let mut m = Memory::new(0.006, 0.04);
        let crop = || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() };
        let flat = |c: [f64; 2]| -> Vec<(V3, [u8; 3])> { (0..12).flat_map(|i| (0..12).map(move |j| ([c[0] - 0.03 + 0.005 * i as f64, c[1] - 0.03 + 0.005 * j as f64, 0.005], [90, 60, 30]))).collect() };
        let before = m.update(0.9, &flat([0.5, 0.5]), 0.3, 0.0, 1, crop, None, None);
        m.vacated.push((10.0, [0.5, 0.5, 0.02], [0.06, 0.06, 0.04]));
        m.vacated.push((10.0, [0.0, 0.0, 0.02], [0.06, 0.06, 0.04]));
        m.vacated.push((10.0, [-0.5, -0.5, 0.02], [0.06, 0.06, 0.04]));
        m.n_seg += 1;
        let hole = m.update(0.9, &flat([0.01, 0.0]), 0.3, 11.0, 1, crop, None, None);
        m.n_seg += 1;
        let away = m.update(0.9, &flat([1.0, 1.0]), 0.3, 11.0, 1, crop, None, None);
        m.n_seg += 1;
        let late = m.update(0.9, &flat([-0.5, -0.5]), 0.3, 10.0 + VACATE_S + 1.0, 1, crop, None, None);
        let left = m.vacated.clone();
        let get = |id: u32| m.objs.iter().find(|o| o.id == id).unwrap();
        assert!(exposed_support(get(hole), &left));
        assert!(!exposed_support(get(before), &left) && !exposed_support(get(away), &left) && !exposed_support(get(late), &left));
        m.now = 12.0;
        m.prune(12.0);
        assert!(m.objs.iter().all(|o| o.id != hole), "기억에서 지움");
    }

    #[test]
    fn restored_objects_do_not_relink_to_each_other() {
        // 지도를 끈 사이 옮긴 물체: 이어받은 물체끼리는 서로의 '나중에 처음 보인 새 물체'가 아님(늦게 본 다른 물체로 id 가 옮겨 가던 것)
        let mut m = Memory::new(0.006, 0.04);
        let rec = || vec![Rec { proto: at_cos(1.0).into(), sig: None, dir: [1.0, 0.0, 0.0], jaw: 0.0, px: 4000, z: Default::default() }];
        let pts = |c: V3| box_surface(c, MUG.1).iter().map(|(p, col)| ([p[0] as f32, p[1] as f32, p[2] as f32], *col)).collect::<Vec<_>>();
        m.restore(1, "seen", MUG.0, MUG.1, 20, 0.9, None, &pts(MUG.0), rec(), serde_json::json!({}));
        m.restore(3, "seen", [0.15, 0.12, 0.05], MUG.1, 20, 0.9, None, &pts([0.15, 0.12, 0.05]), rec(), serde_json::json!({}));
        m.restored_done();
        // 두 번째 물체 자리는 전에 맨바닥으로 본 곳(지난 실행)
        let c = |x: f64| (x / BARE_CELL).floor() as i32;
        let b: Vec<u8> = (c(0.10)..=c(0.20)).flat_map(|x| (c(0.07)..=c(0.17)).map(move |y| (x, y))).flat_map(|(x, y): (i32, i32)| x.to_le_bytes().into_iter().chain(y.to_le_bytes())).collect();
        m.restore_bare(&b);
        assert!(m.objs.iter().all(|o| o.look_seg == RESTORED_SEGS[APART_N - 1]));
        m.objs[0].state = "gone";
        assert!(m.move_pair(0, 1, true).is_none(), "이어받은 다른 물체로 잇지 않음");
    }

    #[test]
    fn gallery_and_bare_survive_a_restart() {
        let g = vec![
            Rec { proto: vec![0.6, 0.8].into(), sig: Some(vec![1.0, 0.0, 0.0].into()), dir: [0.0, 1.0, 0.0], jaw: 0.1, px: 900, z: Default::default() },
            Rec { proto: vec![1.0, 0.0].into(), sig: None, dir: [1.0, 0.0, 0.0], jaw: 0.0, px: 4000, z: Default::default() },
        ];
        let back = gallery_from(&gallery_bytes(&g));
        assert_eq!(back.len(), 2);
        assert_eq!(&back[0].proto[..], &[0.6, 0.8]);
        assert_eq!(back[0].sig.as_deref(), Some(&[1.0f32, 0.0, 0.0][..]));
        assert!(back[1].sig.is_none() && back[1].px == 4000 && back[0].dir == [0.0, 1.0, 0.0]);
        assert!(gallery_from(&gallery_bytes(&g)[..20]).len() <= 1, "잘린 파일은 읽은 데까지");
        // 맨바닥 칸: 이어받은 칸은 이 실행의 어느 장면보다 먼저 본 것
        let mut m = mem_with(MUG.0, MUG.1);
        relook(&mut m, [0.28, 0.0, 0.35], &[], 0.0, 4);
        let b = m.bare_bytes();
        assert!(m.bare_len() > 0 && b.len() == 8 * m.bare_len());
        let mut m2 = Memory::new(0.006, 0.04);
        assert_eq!(m2.restore_bare(&b), m.bare_len());
        assert!(m2.bare.values().all(|&s| s == 0));
    }

    #[test]
    fn weak_match_does_not_link_when_another_object_looks_the_same() {
        // 사라진 머그(cos 1.0) · 새 자리 물체(0.8, MOVE_SURE_COS 아래) · 그 새 물체와 똑같이 생긴 다른 살아 있는 물체 → 같은 종류의 다른 하나일 수 있어 잇지 않음
        let mut m = mem_with(MUG.0, MUG.1);
        relook(&mut m, [0.28, 0.0, 0.35], &[], 0.0, 4);
        let old = m.objs[0].id;
        m.objs[0].gallery = vec![Rec { proto: at_cos(1.0).into(), sig: None, dir: [1.0, 0.0, 0.0], jaw: 0.0, px: 4000, z: Default::default() }];
        let l = crate::ident::Look { track: 9, proto: Some(at_cos(0.8).into()), jaw: 0.0, px: 4000, sig: None };
        let crop = || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() };
        let other = box_surface([0.1, -0.4, 0.05], MUG.1);
        for i in 0..MOVE_WAIT_OBS {
            m.n_seg += 1;
            m.update(0.9, &other, 0.3, 5.0 + i as f64, 1, crop, Some([0.0, -0.5, 0.4]), Some(&l));
        }
        let pts = box_surface([0.15, 0.12, 0.05], MUG.1);
        for i in 0..MOVE_WAIT_OBS {
            m.n_seg += 1;
            m.update(0.9, &pts, 0.3, 10.0 + i as f64, 1, crop, Some([0.0, 0.5, 0.4]), Some(&l));
            m.merge_pass();
        }
        assert!(m.objs.iter().any(|o| o.id == old && o.off_desk()), "옛 머그는 사라진 채");
        assert_eq!(m.objs.iter().filter(|o| !o.off_desk()).count(), 2);
    }

    #[test]
    fn twin_stays_two_while_old_place_still_shows_it() {
        // 똑같은 뚜껑 둘: 하나가 그대로 보이는 동안 다른 자리에 나타난 같은 생김새 물체에 그 id 를 옮기지 않음
        let mut m = mem_with(MUG.0, MUG.1);
        let old = m.objs[0].id;
        still(&mut m, &[MUG], 0.0, 3, 0.0);
        let at = [0.15, 0.12, 0.05];
        let pts = box_surface(at, MUG.1);
        for i in 0..5 {
            m.n_seg += 1;
            m.update(0.9, &pts, 0.3, 10.0 + i as f64, 1, || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, None, None);
        }
        same_look(&mut m);
        m.merge_pass();
        let live: Vec<u32> = m.objs.iter().filter(|o| !o.off_desk()).map(|o| o.id).collect();
        assert_eq!(live.len(), 2);
        assert!(live.contains(&old));
        assert!(m.objs.iter().all(|o| o.moved_from.is_none()));
    }

    #[test]
    fn moved_object_links_to_its_new_place() {
        // 사라진 머그 → 그 뒤 전에 맨바닥으로 본 자리에 처음 나타난 같은 색 · 크기 물체는 옮겨진 것: 새 자리 물체가 옛 id 를 받음
        let (old, linked, live) = moved_to([0.15, 0.12, 0.05]);
        assert_eq!(linked, Some(old));
        assert_eq!(live, 1, "살아 있는 머그는 하나");
        // 한 번도 비어 있는 걸 못 본 자리(화면 밖)에 나타난 닮은 물체는 원래 거기 있던 다른 물체일 수 있음 → 잇지 않음
        let (_, linked, _) = moved_to([0.1, 0.45, 0.05]);
        assert_eq!(linked, None);
    }

    /// 병뚜껑 모양(지름 d, 높이 h) 윗면 · 옆면 점, 색 col
    fn cap_pts(c: V3, d: f64, h: f64, col: [u8; 3]) -> Vec<(V3, [u8; 3])> {
        let mut pts = vec![];
        for i in -10..=10 {
            for j in -10..=10 {
                let (x, y) = (i as f64 * 0.002, j as f64 * 0.002);
                if x.hypot(y) <= d / 2.0 {
                    pts.push(([c[0] + x, c[1] + y, c[2] + h / 2.0], col));
                }
            }
        }
        for a in 0..48 {
            let t = a as f64 / 48.0 * std::f64::consts::TAU;
            for k in 0..4 {
                pts.push(([c[0] + d / 2.0 * t.cos(), c[1] + d / 2.0 * t.sin(), c[2] - h / 2.0 + k as f64 * h / 3.0], col));
            }
        }
        pts
    }

    #[test]
    fn a_box_45mm_away_does_not_attach_to_the_cap() {
        // 쌍둥이 movebench_sg: 파란 병뚜껑(30, 120, 220, 34 × 13 mm, (258, −10)) 옆 45 mm 에 파란 상자(40, 80, 200, 60 × 80 × 30, (258, 92)).
        // 상자 검출에 병뚜껑 트랙 힌트가 붙어 와도(2D 트랙이 옆 마스크로 옮겨 감) 병뚜껑 물체에 붙지 않는다
        let mut m = Memory::new(0.006, 0.02);
        let crop = || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() };
        let cap = cap_pts([0.258, -0.010, 0.0065], 0.034, 0.013, [30, 120, 220]);
        let a = m.update(0.9, &cap, 0.3, 0.0, 1, crop, None, None);
        let hint = crate::ident::Look { track: 1, proto: None, jaw: 0.0, px: 5000, sig: None };
        let bx: Vec<(V3, [u8; 3])> = box_surface([0.258, 0.092, 0.015], [0.060, 0.080, 0.030]).into_iter().map(|p| (p.0, [40, 80, 200])).collect();
        let b = m.update(0.9, &bx, 0.3, 1.0, 1, crop, None, Some(&hint));
        assert_ne!(a, b, "상자가 병뚜껑 물체에 붙음");
        // 병뚜껑을 5 mm 옆에서 다시 본 검출은 같은 물체
        let cap2 = cap_pts([0.258, -0.005, 0.0065], 0.034, 0.013, [30, 120, 220]);
        assert_eq!(m.update(0.9, &cap2, 0.3, 2.0, 1, crop, None, Some(&hint)), a);
    }

    /// 흰 책 위의 흰 테이프: 함께 덮은 마스크로 한 기록이 됐어도, 테이프만 덮은 마스크가 몇 장 나오면 둘로 갈리고 그 뒤의 함께 덮은 마스크도 저마다의 기록에
    fn book_and_roll() -> (Vec<(V3, [u8; 3])>, Vec<(V3, [u8; 3])>) {
        let book: Vec<_> = box_surface([0.30, 0.10, 0.014], [0.19, 0.18, 0.028]).into_iter().filter(|p| (p.0[0] - 0.30).hypot(p.0[1] - 0.10) > 0.046).collect();
        let roll = (0..180).flat_map(|i| (0..26).map(move |z| { let a = i as f64 * 0.0349; ([0.30 + 0.045 * a.cos(), 0.10 + 0.045 * a.sin(), 0.028 + z as f64 * 0.002], [230u8; 3]) })).collect();
        (book, roll)
    }

    #[test]
    fn a_roll_and_the_book_under_it_become_two_records() {
        let (book, roll) = book_and_roll();
        let both: Vec<_> = book.iter().chain(&roll).copied().collect();
        let crop = || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() };
        for sensor in [true, false] {
            let mut m = Memory::new(0.006, 0.02);
            m.steps = sensor;
            let mut id = None;
            for (i, p) in [&both, &both, &both, &roll, &roll, &roll, &roll].into_iter().enumerate() {
                m.n_seg += 1;
                id = Some(m.update_obs(id, 0.9, p, &Obs::new(p, m.sup), 0.3, i as f64, 1, crop, None, None));
            }
            assert_eq!(m.objs.len(), 1);
            m.merge_pass();
            if !sensor {
                assert_eq!(m.objs.len(), 1, "모델 깊이에서는 가르지 않음");
                continue;
            }
            assert_eq!(m.objs.len(), 2);
            check_index(&m);
            let wide = |o: &Obj| o.extent[0].max(o.extent[1]);
            assert!(m.objs[0].id == id.unwrap() && (0.07..0.10).contains(&wide(&m.objs[0])) && wide(&m.objs[1]) > 0.15, "{:?} {:?}", m.objs[0].extent, m.objs[1].extent);
            let (t, u, s) = m.spans(&both).expect("함께 덮은 마스크를 알아봄");
            assert_eq!((t, u), (m.objs[0].id, m.objs[1].id));
            assert!(m.spans(&roll).is_none() && m.spans(&book).is_none());
            for (to, up) in [(u, false), (t, true)] {
                let part: Vec<_> = both.iter().filter(|p| s.above(&p.0) == up).copied().collect();
                m.update_obs(Some(to), 0.9, &part, &Obs::new(&part, m.sup), 0.3, 9.0, 0, crop, None, None);
            }
            m.merge_pass();
            assert_eq!(m.objs.len(), 2, "다시 합쳐지지 않음");
            check_index(&m);
            m.hold(t, HERE);
            assert!(m.spans(&both).is_none(), "집게가 든 테이프는 그 자리에 없음");
        }
    }

    #[test]
    fn a_frame_gives_each_record_one_detection() {
        // 실물 책상(tape_brush_1222) · Office 의 나란한 물체: 옆 물체의 검출이 먼저 와도 기록은 제 물체의 검출이 받고, 옆 물체는 새 기록.
        // 같은 장면의 다른 검출이 받은 기록에는 마스크가 그 안에 든 조각만 더 붙음
        let mut m = Memory::new(0.006, 0.02);
        let crop = || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() };
        let brush = box_surface([0.293, 0.117, 0.010], [0.020, 0.150, 0.015]);
        let tape = box_surface([0.348, 0.150, 0.015], [0.090, 0.090, 0.030]);
        let a = m.update(0.9, &brush, 0.3, 0.0, 1, crop, None, None);
        m.n_seg += 1;
        let (ob, ot) = (Obs::new(&brush, m.sup), Obs::new(&tape, m.sup));
        let (db, dt) = (|| Det { pts: &brush, dist: 0.3, look: None }, || Det { pts: &tape, dist: 0.3, look: None });
        assert_eq!(m.assign(&[Some(dt()), None, Some(db())]), vec![None, None, Some(a)]);
        assert_eq!(m.record_of(&dt(), &|_| Some((0, 64))), None, "마스크가 안 겹치는 옆 물체는 새 물체");
        // 칫솔의 한쪽 끝만 덮은 마스크
        let end: Vec<_> = brush.iter().filter(|p| p.0[1] > 0.14).copied().collect();
        assert_eq!(m.record_of(&Det { pts: &end, dist: 0.3, look: None }, &|_| Some((64, 64))), Some(a), "조각은 같은 기록");
        let b = m.update_obs(None, 0.9, &tape, &ot, 0.3, 1.0, 1, crop, None, None);
        for i in 0..5 {
            m.n_seg += 1;
            assert_eq!(m.assign(&[Some(dt()), Some(db())]), vec![Some(b), Some(a)]);
            m.update_obs(Some(b), 0.9, &tape, &ot, 0.3, 2.0 + i as f64, 1, crop, None, None);
            m.update_obs(Some(a), 0.9, &brush, &ob, 0.3, 2.0 + i as f64, 1, crop, None, None);
            m.merge_pass();
        }
        assert_eq!(m.objs.len(), 2, "기록끼리도 합쳐지지 않음");
    }

    #[test]
    fn one_detection_does_not_jump_the_toothpaste() {
        // 실물 toothpaste_jump_1222: 치약 O0 (327, −57) 이 관측 하나로 59 mm 옮겨져 (325, 2), 치약과 드라이버(327, 32) 사이 빈 곳에 놓임.
        // 치약 끝(3 cm 안)부터 드라이버 쪽으로 걸친 큰 검출은 치약 물체에 붙지 않고(가운데가 크기 절반 넘게 옮겨짐), 치약을 다시 본 검출은 붙음
        let mut m = Memory::new(0.006, 0.02);
        let crop = || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() };
        let tube = |y: f64| box_surface([0.327, y, 0.012], [0.150, 0.040, 0.024]).into_iter().map(|p| (p.0, [230, 235, 235])).collect::<Vec<_>>();
        let a = m.update(0.9, &tube(-0.057), 0.3, 0.0, 1, crop, None, None);
        let hint = crate::ident::Look { track: 1, proto: None, jaw: 0.0, px: 5000, sig: None };
        let span: Vec<(V3, [u8; 3])> = box_surface([0.327, 0.002, 0.012], [0.150, 0.080, 0.024]).into_iter().map(|p| (p.0, [200, 210, 220])).collect();
        let b = m.update(0.9, &span, 0.3, 1.0, 1, crop, None, Some(&hint));
        assert_ne!(a, b, "치약 물체가 검출 하나로 옮겨짐");
        let o = &m.objs[m.at[&a] as usize];
        assert!((o.pos[1] + 0.057).abs() < 0.01, "치약 자리 {:?}", o.pos);
        assert_eq!(m.update(0.9, &tube(-0.052), 0.3, 2.0, 1, crop, None, Some(&hint)), a);
    }

    #[test]
    fn an_object_nearer_than_the_sensor_measures_is_not_taken_away() {
        // 집으러 내려가는 손목 카메라: 0.13 m 앞의 물체가 깊이에서 사라지고 책상만 보임(cover_white2_grasp 의 테이프 고리)
        let pts: Vec<(V3, [u8; 3])> = (0..400).map(|i| ([0.27 + 0.003 * (i % 20) as f64, -0.03 + 0.003 * (i / 20) as f64, 0.03], [200; 3])).collect();
        let run = |z: f64| {
            let mut m = Memory::new(0.006, 0.02);
            for k in 0..6 {
                m.n_seg += 1;
                m.update(0.9, &pts, 0.3, k as f64, 1, || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, None, None);
            }
            m.refresh(0);
            let cells = m.objs[0].cells.len();
            for i in 0..12 {
                let cam = [0.27 + 0.02 * (i % 4) as f64, 0.0, z];
                let crate::depth::Depth::M(d) = ray_depth(&cam, &[], 0.0, 1) else { unreachable!() };
                let d = crate::depth::Depth::Raw { d: d.iter().map(|z| (z * 1000.0) as u16).collect::<Vec<_>>().into(), per_m: 1000.0, model: false };
                m.n_seg += 1;
                m.check_missing(&HashSet::new(), TK, &DOWN, &cam, &d, TW, TH, 0.0, None, 10.0 + i as f64);
            }
            (m.objs[0].off_desk(), m.objs[0].absent, m.objs[0].cells.len() == cells)
        };
        assert_eq!(run(0.16), (false, 0.0, true));
        assert!(run(0.35).0, "잴 수 있는 거리에서 비어 보이면 치운 것");
    }
}
