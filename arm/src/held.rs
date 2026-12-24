//! 쥔 물체: 집게가 물체를 쥐고 있으면 그 물체 번호와 쥔 자리(물체 틀 → 카메라)를 장면 머리에 싣고(`slam::stream::Grasp`),
//! 그 물체 화소를 보내는 깊이에서 지운다(집게 화소처럼): 들린 물체가 점 지도에 책상에서 집게까지 세로 기둥으로 남지 않게.
//!
//! 물체 틀: 원점 = 놓여 있던 물체 중심, 축 = 놓여 있던 때의 세계 축. 받는 쪽(ondevice)은 기억한 물체 점(놓인 자리, 세계)을
//! 카메라 자세 × 쥔 자리 × (쥔 순간의 그 값)⁻¹ 로 옮겨 그린다.
//! - 시뮬: 물리가 낸 물체 자세(놓인 자리 → 지금 자리 변환)와 두 턱 패드가 물체에 닿았나(쥠).
//! - 실물 팔: 물체 자세를 모르니 집게가 닫히다 물체에 막혀 멈춘 순간 쥔 자리를 고정한다(물체 중심 = 그때 집게 끝, 축 = 세계 축).
//!   그 뒤 물체 자세 = 카메라 FK × 쥔 자리. 집게가 더 닫히면(놓침) · 다시 열리면(놓음) 쥠 끝.
use kin::{M3, Pose, V3};
use crate::source::Jaw;
use slam::stream::{GRASP_ANY, Grasp};

/// 지울 상자 여유(m): 물체 상자보다 이만큼 넓게(깊이 모델의 물체 가장자리 번짐 · 물리 접촉 파고듦)
const CLEAR_MARGIN: f64 = 0.01;
/// 실물 팔: 물체 크기를 모르니 집게 끝 둘레 이 상자(반 크기, m)를 쥔 물체로 본다
const REAL_HALF: V3 = [0.04, 0.04, 0.05];
/// 실물 쥠 판정(턱 틈, m): 닫다가 두 패드 틈이 빈손 닫힘 틈보다 이만큼 넘게 넓은 채 멈추면 물체에 막힌 것(머그 테 8–10 mm 도 잡힘).
/// 실물 집게는 패드 테이프 때문에 빈손으로도 끝까지 닫히지 않고 kin::GRIP_EMPTY_TICK 에서 멈춘다: 그 틈을 쥠으로 보면
/// 허공에서 닫을 때마다 쥠이 되어, 지도가 집게 둘레 기억 물체를 떼어 들고 간다
const REAL_OVER_EMPTY: f64 = 0.0025;
/// 부하를 알면 틈 대신 이것으로 쥠을 본다: 닫다가 멈춘 집게의 부하(0–1000)가 이만큼이면 물체를 누르는 것. 틈만 보면 허공에서 반쯤 오므린 것
/// (위에서 출발할 때 2064 → 1861 틱, 부하 56)도 쥠이 되고, 얇은 것(테이프 테두리 · 종이)은 틈이 빈손과 1 mm 도 다르지 않다.
/// 실물(2026-12-22, 닫기 24 번): 빈손 56–80, 쥠 184–408. 옮기는 동안에는 0 까지 떨어지므로 쥐는 순간에만 쓴다
const REAL_HOLD_LOAD: f64 = 150.0;
/// 서보 서버가 물었다고 하면 팔이 움직이는 중이어도 이 부하로 쥠을 본다(배운 정책은 멈추지 않고 집는다). 물고 0.2 초 뒤의 부하는 두 무리로 갈린다:
/// 실물 기록 150 번 가운데 19 번은 100 까지, 131 번은 112–192 (2026-12-24)
const BITE_LOAD: f64 = 105.0;
/// 그보다 REAL_HOLD_LOAD 아래에서는 빈손 닫힘에서 이만큼(틱) 넘게 벌어져 있어야 한다: 빈손도 끝에서 더 조이면 1349 틱(빈손 1340)에 부하 136 이 된다.
/// 정책이 문 테이프 벽은 1367–1371 틱에 부하 112–144
const BITE_OVER_EMPTY: f64 = 14.0;
/// 문 순간: 집게가 지금 각에서 이만큼(rad, 7 틱) 안에 처음 든 때. 신호와 부하는 그 뒤 0.2 초쯤에 오고 그 사이 팔은 이미 든다
const BITE_NEAR: f64 = 0.0107;
/// 쥐기 전 닫는 움직임: 최근 REAL_WINDOW_S 초 안에 이만큼 넘게 닫혔어야 함
const REAL_CLOSING: f64 = 0.2;
const REAL_WINDOW_S: f64 = 1.5;
/// 멈춤: 장면 사이 각 변화가 이보다 작음
const REAL_STILL: f64 = 0.01;
/// 쥐는 동안 팔이 서 있음: 닫는 창(REAL_WINDOW_S) 안 팔 관절 5 개가 지금 값에서 이만큼(rad) 안.
/// 팔이 움직이며 집게를 닫는 것(쉬는 자세로 돌아가며 집게를 쉬는 틱까지 닫음)은 물체에 막힌 것이 아니다
/// 물체를 물며 팔이 눌리는 만큼은 넘어야 함(실물 2026-12-22, 치약: 팔꿈치 0.025 rad. 0.02 였을 때 이 쥠을 놓쳐 지도가 옛 자리를 내줌)
const REAL_ARM_STILL: f64 = 0.06;
/// 쥔 뒤(턱 틈, m): 쥔 틈보다 이만큼 더 좁아지면 놓침(조임 2.5 mm + 1.5 mm), 이만큼 더 넓어지면 놓음
const REAL_DROP: f64 = 0.004;
const REAL_OPEN: f64 = 0.008;
/// 얇은 것을 쥔 틈은 끝까지 닫힌 틈과 REAL_DROP 도 차이 나지 않는다: 그 차이의 이 몫만큼 좁아지면 놓침
const REAL_DROP_FRAC: f64 = 0.5;
/// 놓침 · 미끄러짐: 빈손 닫힘(grip_empty_tick) + 이만큼(틱) 안까지 닫힘. 빈손 닫힘 흩어짐 1339–1342(2026-12-22)
pub const DROP_OVER_EMPTY: f64 = 4.0;
/// 끝까지 닫으라는 목표(kin::GRIP_TICK0)에서 집게가 이만큼(틱) 안에 섰으면 빈손이고, 물체를 물면 그보다 멀리 선다.
/// 실물 기록 전체에서 읽은 틱 − 목표는 빈손 6–11(36 번), 쥠 13 위였다(2026-12-24). 가상 팔의 빈손은 1–9.
/// 절대 틱이 아니라 목표와의 차이다: 목표를 1353 까지만 내리면 빈손도 1359 에 선다
pub const SHUT_EMPTY: f64 = 12.0;
/// 끝까지 닫으라고 한 집게가 이 틱에 서 있으면 빈손인가
pub fn shut_empty(tick: f64) -> bool {
    tick < kin::GRIP_TICK0 + SHUT_EMPTY
}
/// 쥔 각에서 이만큼(rad, 98 틱) 넘게 더 닫히면 다른 쥠. 실물 2026-12-22: 무른 튜브가 눌린 것 33 틱, 허공에서 오므린 뒤 테이프를 쥔 것 491 틱
const RECLOSE: f64 = 0.15;

/// kin 카메라 자세(MuJoCo 틀: x 오른쪽, y 위, z 뒤) → OpenCV 틀(x 오른쪽, y 아래, z 앞) 회전
pub fn cv_rot(c: &Pose) -> M3 {
    let r = &c.r;
    [[r[0][0], -r[0][1], -r[0][2]], [r[1][0], -r[1][1], -r[1][2]], [r[2][0], -r[2][1], -r[2][2]]]
}

/// 세계 자세(r, p)인 물체 틀 → 카메라(OpenCV) 틀: Rcᵀ R, Rcᵀ (p − pc)
fn in_camera(cam: &Pose, r: &M3, p: V3) -> Grasp {
    let rc = cv_rot(cam);
    let rr = kin::mm(&transpose(&rc), r);
    let t = kin::mtv(&rc, kin::sub(p, cam.p));
    Grasp { id: 0, t: [rr[0][0], rr[0][1], rr[0][2], t[0], rr[1][0], rr[1][1], rr[1][2], t[1], rr[2][0], rr[2][1], rr[2][2], t[2]].map(|v| v as f32) }
}

fn transpose(m: &M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| m[j][i]))
}

/// 시뮬 물체 틀의 세계 자세: 놓인 중심 c 를 물리 변환 d(놓인 자리 → 지금, R 9 + t 3, None = 그대로)로 옮긴 것
pub fn sim_pose(c: V3, d: Option<&[f64; 12]>) -> (M3, V3) {
    match d {
        Some(d) => {
            let r: M3 = [[d[0], d[1], d[2]], [d[3], d[4], d[5]], [d[6], d[7], d[8]]];
            (r, kin::add(kin::mv(&r, c), [d[9], d[10], d[11]]))
        }
        None => ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], c),
    }
}

/// 쥔 물체 하나: 머리에 실을 값과 깊이에서 지울 상자(물체 틀, 반 크기 m)
pub struct Held {
    pub grasp: Grasp,
    pub half: V3,
}

impl Held {
    /// 시뮬: 물체 id 의 놓인 중심 c 와 물리 변환 d(놓인 자리 → 지금, R 9 + t 3)
    pub fn sim(id: usize, cam: &Pose, c: V3, extent: V3, d: Option<&[f64; 12]>) -> Held {
        let (r, p) = sim_pose(c, d);
        let mut g = in_camera(cam, &r, p);
        g.id = id as u32;
        Held { grasp: g, half: extent.map(|e| e / 2.0) }
    }

    /// 깊이(mm, OpenCV 카메라 z)에서 쥔 물체 상자(+ CLEAR_MARGIN) 안 화소를 0 으로. 지운 화소 수
    pub fn clear(&self, intr: &kin::Intr, depth: &mut [u16]) -> usize {
        let t = self.grasp.t.map(|v| v as f64);
        // 카메라 점 pc → 물체 틀: Rᵀ (pc − t)
        let (r, o) = ([[t[0], t[1], t[2]], [t[4], t[5], t[6]], [t[8], t[9], t[10]]], [t[3], t[7], t[11]]);
        let h = self.half.map(|x| x + CLEAR_MARGIN);
        // kin::Intr 는 화소 중심이 u + 0.5
        let (fx, fy, cx, cy) = (intr.f, intr.fy, intr.cx - 0.5, intr.cy - 0.5);
        let w = intr.w;
        let mut n = 0;
        for (i, d) in depth.iter_mut().enumerate() {
            if *d == 0 {
                continue;
            }
            let z = *d as f64 * 1e-3;
            let pc = [(((i % w) as f64) - cx) / fx * z, (((i / w) as f64) - cy) / fy * z, z];
            let q = kin::mtv(&r, kin::sub(pc, o));
            if (0..3).all(|k| q[k].abs() <= h[k]) {
                *d = 0;
                n += 1;
            }
        }
        n
    }
}

/// 실물 집게 빈손 닫힘 틱을 잰 값을 두는 파일(날마다 1339–1354 로 움직인다: 패드 테이프 · 서보). 저장소 밖(data/)
pub const GRIP_EMPTY_FILE: &str = "data/cache/grip_empty.json";

/// 실물 집게 빈손 닫힘 틱: 잰 값(GRIP_EMPTY_FILE), 없거나 이상하면 kin::GRIP_EMPTY_TICK(시뮬 기준)
pub fn grip_empty_tick() -> f64 {
    std::fs::read_to_string(GRIP_EMPTY_FILE)
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .and_then(|v| v["tick"].as_f64())
        .filter(|t| (1300.0..=1400.0).contains(t))
        .unwrap_or(kin::GRIP_EMPTY_TICK)
}

/// 빈손으로 닫혀 선 틱을 저장(how: 잰 방법). 범위 밖이면 버림
pub fn save_grip_empty(tick: f64, how: &str) -> bool {
    if !(1300.0..=1400.0).contains(&tick) {
        return false;
    }
    let _ = std::fs::create_dir_all(std::path::Path::new(GRIP_EMPTY_FILE).parent().unwrap());
    let ok = std::fs::write(GRIP_EMPTY_FILE, serde_json::json!({"tick": tick, "unix": crate::source::now(), "how": how}).to_string()).is_ok();
    if ok {
        eprintln!("grip: empty close at {tick:.0} ticks ({how}) → {GRIP_EMPTY_FILE}");
    }
    ok
}

/// 실물 팔 쥠 판정(집게 관절각 → 턱 틈). 쥔 동안 쥔 자리(물체 틀 → 집게 몸체 = 카메라)는 고정
pub struct RealTracker {
    /// 최근 집게 각 · 팔 관절(시각, rad) · 그때 카메라와 집게 끝
    hist: std::collections::VecDeque<(f64, f64, [f64; 5], Pose, Pose)>,
    /// 쥔 자리(물체 → 카메라), 쥔 때 턱 틈(m)과 집게 각(rad)
    held: Option<(Grasp, f64, f64)>,
    /// 집게 각(rad) → 두 패드 틈(m) 표(drive::pad_gaps, 팔 메쉬에서 잰 것), 각 오름차순
    pads: Vec<(f64, f64)>,
    /// 빈손 닫힘 틱(grip_empty_tick, 부르는 쪽이 갱신)
    pub empty_tick: f64,
}

impl RealTracker {
    pub fn new(pads: Vec<(f64, f64)>) -> RealTracker {
        RealTracker { hist: Default::default(), held: None, pads, empty_tick: kin::GRIP_EMPTY_TICK }
    }

    /// 집게 각 → 턱 틈(m), 표 사이는 곧게
    fn gap(&self, g: f64) -> f64 {
        let t = &self.pads;
        if t.len() < 2 {
            return 0.0;
        }
        let k = t.partition_point(|x| x.0 <= g).clamp(1, t.len() - 1);
        let (a, b) = (t[k - 1], t[k]);
        a.1 + (b.1 - a.1) * ((g - a.0) / (b.0 - a.0).max(1e-9)).clamp(0.0, 1.0)
    }

    /// 장면 하나: 시각 t, 관절값 q(rad), 그때 카메라 · 집게 끝 자세. 쥐고 있으면 쥔 물체
    /// jaw: 서보 서버가 말한 집게. 쥐는 순간 번호가 있으면 Grasp.id 로(받는 쪽은 GRASP_MEM_ID 비트로 안다)
    pub fn update(&mut self, t: f64, q: &[f64; 6], jaw: &Jaw, cam: &Pose, tcp: &Pose) -> Option<Held> {
        let g = q[5];
        let prev = self.hist.back().map(|x| x.1);
        let arm = [q[0], q[1], q[2], q[3], q[4]];
        self.hist.push_back((t, g, arm, *cam, *tcp));
        while self.hist.front().is_some_and(|x| t - x.0 > REAL_WINDOW_S) {
            self.hist.pop_front();
        }
        let gap = self.gap(g);
        let at = |tick: f64| kin::GRIP_RAD0 + (tick - kin::GRIP_TICK0) * 2.0 * std::f64::consts::PI / 4096.0;
        // 놓침: 틈이 쥔 때보다 줄고, 빈손 닫힘 자리까지 닫혔을 때만. 무른 물체는 쥔 채 눌려 틈이 준다(튜브 1383 → 1350 틱, 빈손 1341)
        // 쥔 각보다 RECLOSE 넘게 더 닫힌 것은 눌린 것이 아니라 새로 닫는 것(허공에서 오므린 것을 쥠으로 본 뒤 진짜로 쥠): 풀고 다시 본다
        let dropped = |w0: f64, g0: f64| g < g0 - RECLOSE || gap < w0 - REAL_DROP.min((w0 - self.gap(kin::GRIP_RAD0)) * REAL_DROP_FRAC) && g <= at(self.empty_tick + DROP_OVER_EMPTY);
        match self.held {
            Some((_, w0, g0)) if jaw.bites == Some(false) || dropped(w0, g0) || gap > w0 + REAL_OPEN => self.held = None,
            Some(_) => {}
            None => {
                let top = self.hist.iter().map(|x| x.1).fold(f64::NEG_INFINITY, f64::max);
                let still = prev.is_some_and(|p| (g - p).abs() < REAL_STILL);
                let arm_still = self.hist.iter().all(|x| (0..5).all(|k| (x.2[k] - arm[k]).abs() < REAL_ARM_STILL));
                let empty = self.gap(kin::GRIP_RAD0 + (self.empty_tick - kin::GRIP_TICK0) * 2.0 * std::f64::consts::PI / 4096.0);
                let closed = still && arm_still && top - g > REAL_CLOSING && jaw.load.map_or(gap > empty + REAL_OVER_EMPTY, |l| l >= REAL_HOLD_LOAD);
                if jaw.bites.map_or(closed, |b| b && jaw.load.is_none_or(|l| l >= REAL_HOLD_LOAD || l >= BITE_LOAD && g > at(self.empty_tick + BITE_OVER_EMPTY))) {
                    // 물체 틀: 원점 = 문 순간의 집게 끝, 축 = 세계 축
                    let (.., cam, tcp) = self.hist.iter().rev().take_while(|x| (x.1 - g).abs() <= BITE_NEAR).last().unwrap();
                    let i3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
                    let mut gr = in_camera(cam, &i3, tcp.p);
                    gr.id = jaw.id.and_then(|x| u32::try_from(x).ok()).filter(|&x| x != GRASP_ANY).unwrap_or(GRASP_ANY);
                    self.held = Some((gr, gap, g));
                }
            }
        }
        self.held.map(|(grasp, ..)| Held { grasp, half: REAL_HALF })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 실물에서 끝까지 닫은 빈손은 1339–1344 틱에 섰다. 얇은 벽은 거기 닿기 전에 선다
    #[test]
    fn a_thin_wall_is_not_an_empty_close() {
        assert!(shut_empty(1339.0) && shut_empty(1344.0) && !shut_empty(1346.0) && !shut_empty(1359.0));
    }

    fn cam() -> Pose {
        // 세계 (0.1, 0, 0.3) 에서 아래(−z)를 보는 카메라: MuJoCo 틀 z 축(뒤) = 세계 +z
        Pose { r: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], p: [0.1, 0.0, 0.3] }
    }

    #[test]
    fn sim_grasp_and_clear() {
        // 놓인 중심 (0.1, 0, 0.02), 들려서 z + 0.05
        let d = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.05];
        let h = Held::sim(3, &cam(), [0.1, 0.0, 0.02], [0.04, 0.04, 0.04], Some(&d));
        assert_eq!(h.grasp.id, 3);
        // 카메라 앞 0.23 m(OpenCV z)
        assert!((h.grasp.t[11] - 0.23).abs() < 1e-6 && h.grasp.t[3].abs() < 1e-6);
        let intr = kin::Intr::new(64, 48, 60.0);
        // 가운데 화소: 물체 윗면(0.21 m) → 지움, 책상(0.315 m) → 둠
        let mut dep = vec![210u16; 64 * 48];
        dep[0] = 315;
        let mut far = vec![315u16; 64 * 48];
        assert!(h.clear(&intr, &mut dep) > 0);
        assert_eq!(dep[24 * 64 + 32], 0);
        assert_eq!(h.clear(&intr, &mut far), 0);
    }

    #[test]
    fn real_tracker_ignores_empty_close() {
        // 허공에서 끝까지 닫아 테이프 패드가 빈손 닫힘 자리(kin::GRIP_EMPTY_TICK)에 멈춘 것은 쥠이 아니다
        let (c, tcp) = (cam(), Pose { r: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], p: [0.1, 0.0, 0.05] });
        let pads: Vec<(f64, f64)> = (0..=40).map(|k| -0.20 + 0.05 * k as f64).map(|a| (a, ((a + 0.20).to_degrees() * 0.0012).max(0.0))).collect();
        let mut tr = RealTracker::new(pads);
        let q = |g: f64| [0.0, 0.0, 0.0, 0.0, 0.0, g];
        let empty = kin::GRIP_RAD0 + (kin::GRIP_EMPTY_TICK - kin::GRIP_TICK0) * 2.0 * std::f64::consts::PI / 4096.0;
        for (k, g) in [1.0, 0.5, empty, empty, empty].iter().enumerate() {
            assert!(tr.update(k as f64 * 0.1, &q(*g), &Jaw::default(), &c, &tcp).is_none());
        }
    }

    #[test]
    fn thin_rim_is_held_by_load() {
        // 흰 테이프 테두리(실물 2026-12-22): 1360 틱에 멈춤 = 빈손(1341–1354)과 거의 같은 틈, 부하로만 갈린다
        let (c, tcp) = (cam(), Pose { r: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], p: [0.1, 0.0, 0.05] });
        let pads: Vec<(f64, f64)> = (0..=40).map(|k| kin::GRIP_RAD0 + 0.05 * k as f64).map(|a| (a, (a - kin::GRIP_RAD0).to_degrees() * 0.0012)).collect();
        let rad = |tick: f64| kin::GRIP_RAD0 + (tick - kin::GRIP_TICK0) * 2.0 * std::f64::consts::PI / 4096.0;
        let run = |ticks: &[f64], load: f64| {
            let mut tr = RealTracker::new(pads.clone());
            ticks.iter().enumerate().map(|(k, t)| tr.update(k as f64 * 0.1, &[0.0, 0.0, 0.0, 0.0, 0.0, rad(*t)], &Jaw { load: Some(load), ..Default::default() }, &c, &tcp).is_some()).collect::<Vec<_>>()
        };
        // 쥠 → 들고 가는 동안 유지 → 미끄러져 빈손 틈(1341)이 되면 끝
        assert_eq!(run(&[1855.0, 1600.0, 1360.0, 1360.0, 1359.0, 1361.0, 1341.0], 216.0), [false, false, false, true, true, true, false]);
        assert!(run(&[1855.0, 1600.0, 1341.0, 1341.0, 1341.0], 72.0).iter().all(|h| !h));
    }

    /// 치약(실물 2026-12-22): 물며 팔꿈치가 16 틱 눌려도 쥠, 팔이 크게 움직이며 닫는 것은 쥠이 아님
    #[test]
    fn arm_pressed_by_the_grasp_still_holds() {
        let (c, tcp) = (cam(), Pose { r: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], p: [0.1, 0.0, 0.05] });
        let rad = |t: f64| kin::GRIP_RAD0 + (t - kin::GRIP_TICK0) * 2.0 * std::f64::consts::PI / 4096.0;
        let pads: Vec<(f64, f64)> = (0..=40).map(|k| kin::GRIP_RAD0 + 0.05 * k as f64).map(|a| (a, (a - kin::GRIP_RAD0).to_degrees() * 0.0012)).collect();
        let run = |elbow: f64| {
            let mut tr = RealTracker::new(pads.clone());
            [2482.0, 2122.0, 1591.0, 1360.0, 1359.0, 1359.0].iter().enumerate().any(|(k, t)| tr.update(k as f64 * 0.2, &[0.0, 0.0, elbow * k as f64 / 5.0, 0.0, 0.0, rad(*t)], &Jaw { load: Some(192.0), ..Default::default() }, &c, &tcp).is_some())
        };
        assert!(run(0.025));
        assert!(!run(0.5));
    }

    /// 무른 튜브(실물 2026-12-22): 1383 틱에 쥐고 들리며 1350 까지 눌려도 쥔 것, 빈손 자리 1341 까지 닫히면 놓침
    #[test]
    fn squeezed_soft_object_stays_held() {
        let (c, tcp) = (cam(), Pose { r: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], p: [0.1, 0.0, 0.05] });
        let rad = |t: f64| kin::GRIP_RAD0 + (t - kin::GRIP_TICK0) * 2.0 * std::f64::consts::PI / 4096.0;
        let pads: Vec<(f64, f64)> = (0..=40).map(|k| -0.1745 + 0.05 * k as f64).map(|a| (a, ((a + 0.1745).to_degrees() * 0.0012).max(0.0))).collect();
        let mut tr = RealTracker::new(pads);
        tr.empty_tick = 1341.0;
        let mut t = 0.0;
        let mut step = |tick: f64, load: f64| {
            t += 0.1;
            tr.update(t, &[0.0, 0.0, 0.0, 0.0, 0.0, rad(tick)], &Jaw { load: Some(load), ..Default::default() }, &c, &tcp).is_some()
        };
        for k in [2212.0, 1939.0, 1581.0, 1383.0, 1383.0] {
            step(k, 400.0);
        }
        assert!(step(1383.0, 408.0));
        for k in [1387.0, 1365.0, 1351.0, 1350.0, 1350.0] {
            assert!(step(k, 144.0), "{k}");
        }
        assert!(!step(1341.0, 60.0));
    }

    /// 배운 정책은 팔을 멈추지 않고 집는다(실물 rl on pick 2026-12-24: 90 초 들고 있어도 지도는 몰랐다): 서버가 물었다고 하고 부하가 있으면 쥠,
    /// 쥔 자리는 문 순간의 것. 빈손으로 닫힌 것은 부하가 작고, 서버가 놓았다고 하면 끝난다
    #[test]
    fn a_grasp_on_the_move_is_held_when_the_server_says_so() {
        let rad = |t: f64| kin::GRIP_RAD0 + (t - kin::GRIP_TICK0) * 2.0 * std::f64::consts::PI / 4096.0;
        let pads: Vec<(f64, f64)> = (0..=40).map(|k| kin::GRIP_RAD0 + 0.05 * k as f64).map(|a| (a, (a - kin::GRIP_RAD0).to_degrees() * 0.0012)).collect();
        // (집게 틱, 물었나): 닫는 동안에도 문 뒤에도 팔이 돌고, 문 뒤 한 장면에 1 cm 씩 든다
        let rows = [(2100.0, false), (1700.0, false), (1371.0, false), (1368.0, true), (1368.0, true), (1368.0, true), (1500.0, false)];
        let run = |load: f64| {
            let mut tr = RealTracker::new(pads.clone());
            tr.empty_tick = 1340.0;
            rows.iter().enumerate().map(|(k, (tick, bites))| {
                let up = 0.01 * k.saturating_sub(2) as f64;
                let (mut c, mut tcp) = (cam(), Pose { r: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], p: [0.1, 0.0, 0.05] });
                (c.p[2], tcp.p[2]) = (c.p[2] + up, tcp.p[2] + up);
                let a = 0.1 * k as f64;
                tr.update(a, &[a, a, a, 0.0, 0.0, rad(*tick)], &Jaw { load: Some(load), bites: Some(*bites), id: Some(2) }, &c, &tcp).map(|h| (h.grasp.id, (h.grasp.t[11] * 1e3).round()))
            }).collect::<Vec<_>>()
        };
        let on = Some((2, 250.0));
        assert_eq!(run(128.0), [None, None, None, on, on, on, None]);
        assert!(run(80.0).iter().all(|h| h.is_none()));
        // 빈손으로 끝까지 닫혀 더 조인 것(실물 1349 틱, 부하 136)
        let mut tr = RealTracker::new(pads.clone());
        tr.empty_tick = 1340.0;
        let (c, tcp) = (cam(), Pose { r: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], p: [0.1, 0.0, 0.05] });
        for (k, (tick, bites)) in [(1846.0, false), (1500.0, false), (1350.0, true), (1349.0, true)].iter().enumerate() {
            assert!(tr.update(0.1 * k as f64, &[0.0, 0.0, 0.0, 0.0, 0.0, rad(*tick)], &Jaw { load: Some(136.0), bites: Some(*bites), id: Some(2) }, &c, &tcp).is_none());
        }
    }

    /// 위에서 출발하며 허공에서 집게를 오므린 것(2064 → 1849)을 쥠으로 보았어도, 그 뒤 진짜로 쥔 테이프(1358)는 그 번호로 새로 쥠
    #[test]
    fn real_grasp_replaces_a_partial_close_in_the_air() {
        let (c, tcp) = (cam(), Pose { r: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], p: [0.1, 0.0, 0.05] });
        let rad = |t: f64| kin::GRIP_RAD0 + (t - kin::GRIP_TICK0) * 2.0 * std::f64::consts::PI / 4096.0;
        let pads: Vec<(f64, f64)> = (0..=40).map(|k| -0.1745 + 0.05 * k as f64).map(|a| (a, ((a + 0.1745).to_degrees() * 0.0012).max(0.0))).collect();
        let mut tr = RealTracker::new(pads);
        tr.empty_tick = 1341.0;
        let mut t = 0.0;
        let mut feed = |id: Option<u64>, tick: f64, load: f64| {
            t += 0.1;
            tr.update(t, &[0.0, 0.0, 0.0, 0.0, 0.0, rad(tick)], &Jaw { load: Some(load), id, bites: None }, &c, &tcp).map(|h| h.grasp.id)
        };
        for k in [2064.0, 1950.0, 1861.0, 1861.0, 1861.0] {
            assert_eq!(feed(None, k, 56.0), None, "허공에서 오므린 것은 쥠이 아님");
        }
        let mut last = None;
        for k in [1849.0, 1700.0, 1500.0, 1358.0, 1358.0, 1358.0] {
            last = feed(Some(19), k, 208.0);
        }
        assert_eq!(last, Some(19));
    }

    #[test]
    fn real_tracker_holds_and_releases() {
        let (c, tcp) = (cam(), Pose { r: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], p: [0.1, 0.0, 0.05] });
        // 각 → 틈: −0.17 rad 에서 닫힘(0), 1° 에 1.2 mm 꼴
        let pads: Vec<(f64, f64)> = (0..=40).map(|k| -0.1745 + 0.05 * k as f64).map(|a| (a, ((a + 0.1745).to_degrees() * 0.0012).max(0.0))).collect();
        let mut tr = RealTracker::new(pads.clone());
        let q = |g: f64| [0.0, 0.0, 0.0, 0.0, 0.0, g];
        // 열림 → 닫힘(물체에 막혀 0.3 rad 에서 멈춤) → 쥠
        let mut got = vec![];
        for (k, g) in [1.0, 0.8, 0.5, 0.3, 0.3, 0.3].iter().enumerate() {
            got.push(tr.update(k as f64 * 0.1, &q(*g), &Jaw::default(), &c, &tcp).is_some());
        }
        assert_eq!(got, [false, false, false, false, true, true]);
        let h = tr.update(0.6, &q(0.3), &Jaw::default(), &c, &tcp).unwrap();
        assert_eq!(h.grasp.id, GRASP_ANY);
        assert!((h.grasp.t[11] - 0.25).abs() < 1e-6);
        // 다시 열면 놓음
        assert!(tr.update(0.7, &q(0.6), &Jaw::default(), &c, &tcp).is_none());
        // 서보 서버가 번호를 실었으면 쥐는 순간 그 번호
        let six = Jaw { id: Some(6), ..Default::default() };
        let h = (0..6).zip([1.0, 0.8, 0.5, 0.3, 0.3, 0.3]).filter_map(|(k, g)| tr.update(1.0 + k as f64 * 0.1, &q(g), &six, &c, &tcp)).last().unwrap();
        assert_eq!(h.grasp.id, 6);
        assert_eq!(tr.update(1.6, &q(0.3), &Jaw::default(), &c, &tcp).unwrap().grasp.id, 6, "쥔 동안은 쥔 순간 번호 그대로");
        assert!(tr.update(1.7, &q(0.6), &Jaw::default(), &c, &tcp).is_none());
        // 머그 테(조인 틈 6 mm: 예전 0.1 rad 문턱 안쪽)도 쥠으로 잡는다
        let mut tr = RealTracker::new(pads.clone());
        let rim = -0.1745 + (0.006f64 / 0.0012).to_radians();
        let mut got = false;
        for (k, g) in [1.0, 0.5, rim, rim, rim].iter().enumerate() {
            got = tr.update(k as f64 * 0.1, &q(*g), &Jaw::default(), &c, &tcp).is_some();
        }
        assert!(got && rim < -0.1745 + 0.10);
        // 쉬는 자세로 돌아가며(팔이 움직이는 동안) 집게를 쉬는 틱까지 닫음 → 쥐지 않음(쌍둥이 팔: 들었다 놓친 뒤 집으로 가며 다시 쥠으로 봄)
        let mut tr = RealTracker::new(pads.clone());
        for (k, g) in [1.0, 0.8, 0.5, 0.3, 0.3, 0.3, 0.3].iter().enumerate() {
            let q = [0.05 * k.min(4) as f64, -0.04 * k.min(4) as f64, 0.0, 0.0, 0.0, *g];
            assert!(tr.update(k as f64 * 0.1, &q, &Jaw::default(), &c, &tcp).is_none());
        }
        // 빈손으로 끝까지 닫음 → 쥐지 않음
        let mut tr = RealTracker::new(pads);
        for (k, g) in [1.0, 0.5, -0.17, -0.17, -0.17].iter().enumerate() {
            assert!(tr.update(k as f64 * 0.1, &q(*g), &Jaw::default(), &c, &tcp).is_none());
        }
    }
}
