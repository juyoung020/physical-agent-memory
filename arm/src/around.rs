//! 팔 전체가 물체에서 떨어진 훑기 경로(`safe_path`, grid · ring · around 모두)와 받침 둘레 한 바퀴(360°) 훑기(장면 `path around`).
//!
//! 어깨 회전은 ±110° 라 앞으로 뻗는 자세("front")만으로는 뒤쪽 약 140° 를 못 본다.
//! around 는 앞쪽을 앞으로 뻗어, 뒤쪽을 어깨 들기 · 팔꿈치를 뒤로 젖혀 받침 위로 넘겨("over") 바라본다(`kin::Robot::reach_seeds`).
//! 둘 다 반지름 0.18 · 0.28 · 0.38 m 원 위 책상 점을 15° 간격으로 지그재그로 바라본다.
//! 팔 전체(위팔 · 아래팔 · 손목 · 집게 턱 · 카메라)가 물체에서 떨어진 채로 움직인다: 이웃 보기 자세를 곧게 이은 길이 물체에 가까우면
//! 높이 올라 내려다보는 자세 둘을 거쳐 돌아가고, 그것도 안 되면 그 보기 자세를 건너뛴다. 그래서 물리 훑기에서 물체가 밀리지 않는다.
use crate::sim::{self, Scene};
use kin::{Robot, V3};

/// 앞 구간(받침 기준 방향, 도)과 뒤 구간: 둘이 75–105° 에서 겹친다
const FRONT: (f64, f64) = (-105.0, 105.0);
const REAR: (f64, f64) = (75.0, 285.0);
const RADII: [f64; 3] = [0.18, 0.28, 0.38];

/// 팔이 제 받침 위를 지날 때 아래팔부터 끝 몸체 원점이 받침 둘레(반지름 m) 안이면 이 높이(m) 위여야 한다
const BASE_R: f64 = 0.09;
const BASE_TOP: f64 = 0.10;
/// 팔 뼈대(몸체 원점을 이은 선분)가 물체 상자에서 떨어져야 하는 거리(m): 부품 반폭 약 2.5 cm + 여유
const ARM_CLEAR: f64 = 0.035;
/// 보기 (높이, 물러섬) 후보 덧붙임(m)
const EXTRA_VIEW: [(f64, f64); 8] = [(0.50, 0.20), (0.50, 0.28), (0.44, 0.30), (0.38, 0.30), (0.30, 0.26), (0.26, 0.22), (0.54, 0.12), (0.22, 0.14)];
/// 보기 자세는 물체에서 이만큼(m) 더
const KEY_EXTRA: f64 = 0.01;
/// 팔 뼈대가 책상 위로 떠야 하는 높이(m)
const DESK_CLEAR: f64 = 0.03;
/// 돌아가는 자세 격자: 어깨 들기 · 팔꿈치 · 손목 굽힘 범위를 이 칸 수로, 높은 차례로 이만큼 후보
const TRANSIT_GRID: usize = 13;
const TRANSIT_TRY: usize = 12;
/// 길 검사: 관절이 이만큼(rad) 움직일 때마다 한 번
const CHECK_STEP: f64 = 0.02;
/// 그릴 장 사이 관절 움직임 상한(rad)
const SEG_STEP: f64 = 0.08;
/// 시작 자세에서 떠나는 길이 시작 자세의 여유보다 더 다가가도 되는 거리(m)
const START_SLACK: f64 = 0.01;

/// 아래팔부터 끝 몸체 원점이 받침에 파묻히지 않는가
fn off_base(robot: &Robot, q: &[f64; 6]) -> bool {
    let from = robot.body_index("lower_arm").unwrap_or(usize::MAX);
    robot.frames(q).iter().skip(from).all(|p| p.p[0].hypot(p.p[1]) > BASE_R || p.p[2] > BASE_TOP)
}

/// 팔 전체의 여유(m, 0 이상이면 떨어짐): 위팔 → 아래팔 → 손목 → 집게 → 집게 기준점, 집게 → 움직이는 턱, 집게 → 카메라를 잇는
/// 선분 위 점마다 (물체 상자까지 거리 − ARM_CLEAR) 와 (책상 위 높이 − DESK_CLEAR) 가운데 가장 작은 것
fn arm_gap(robot: &Robot, scene: &Scene, q: &[f64; 6]) -> f64 {
    let w = robot.frames(q);
    let at = |n: &str| robot.body_index(n).map(|i| w[i].p);
    let (Some(ua), Some(la), Some(wr), Some(gr), Some(jw)) = (at("upper_arm"), at("lower_arm"), at("wrist"), at("gripper"), at("moving_jaw_so101_v1")) else { return f64::NEG_INFINITY };
    let tcp = robot.tcp_in(&w).p;
    let cam = robot.camera(q).p;
    let mut gap = f64::INFINITY;
    for (a, b) in [(ua, la), (la, wr), (wr, gr), (gr, tcp), (gr, jw), (gr, cam)] {
        for k in 0..=6 {
            let p = kin::add(a, kin::scale(kin::sub(b, a), k as f64 / 6.0));
            gap = gap.min(p[2] - kin::DESK_Z - DESK_CLEAR);
            for o in &scene.objs {
                let d = (0..3).map(|i| ((p[i] - o.center[i]).abs() - 0.5 * o.extent[i]).max(0.0).powi(2)).sum::<f64>().sqrt();
                gap = gap.min(d - ARM_CLEAR);
            }
        }
    }
    gap
}

/// 받침 둘레 360° 훑기 경로
pub fn path(robot: &Robot, scene: &Scene, steps: usize) -> Vec<[f64; 6]> {
    // (팔 자세, 바라볼 책상 점) 차례: 앞 구간 원마다 지그재그, 이어서 뒤 구간을 바깥 원부터 지그재그
    let mut targets: Vec<(&str, V3)> = vec![];
    for (cfg, (a0, a1), radii) in [("front", FRONT, RADII), ("over", REAR, [RADII[2], RADII[1], RADII[0]])] {
        let n = ((a1 - a0) / 15.0).round() as usize + 1;
        for (r, rad) in radii.iter().enumerate() {
            let mut angs: Vec<f64> = (0..n).map(|k| (a0 + 15.0 * k as f64).to_radians()).collect();
            if (r + if cfg == "over" { 1 } else { 0 }) % 2 == 1 {
                angs.reverse();
            }
            targets.extend(angs.into_iter().map(|a| (cfg, [rad * a.cos(), rad * a.sin(), kin::DESK_Z])));
        }
    }
    safe_path(robot, scene, &targets, &sim::RING_VIEW, steps)
}

/// 책상 점들을 차례로 바라보는 훑기 경로(모든 훑기가 쓴다). 점마다 (팔 자세, 점), 보기 (높이, 물러섬) 후보 views 다음 EXTRA_VIEW 가운데 앞 것부터.
/// 보기 자세는 팔 전체가 물체에서 ARM_CLEAR + KEY_EXTRA, 사이 길은 ARM_CLEAR 넘게 떨어진다. 곧게 못 이으면 높이 올라 돌아가고,
/// 그것도 안 되면 그 점은 건너뛴다. 이웃 자세 사이는 steps 장 이상(장 사이 관절 SEG_STEP rad 이하)
pub fn safe_path(robot: &Robot, scene: &Scene, targets: &[(&'static str, V3)], views: &[(f64, f64)], steps: usize) -> Vec<[f64; 6]> {
    let q0 = scene.q0;
    let full = |j: &[f64; 5]| [j[0], j[1], j[2], j[3], j[4], q0[5]];
    let move_ok = |q: &[f64; 6]| off_base(robot, q) && arm_gap(robot, scene, q) >= 0.0;
    // 보기 자세는 길보다 더 떨어지게(KEY_EXTRA): 거기서 어느 쪽으로든 움직일 여유
    let view_ok = |q: &[f64; 6]| sim::clear(robot, scene, q) && off_base(robot, q) && arm_gap(robot, scene, q) >= KEY_EXTRA;
    // 책상 점 t 를 팔 자세 cfg 로 hb 후보 가운데 ok 인 첫 해로 바라보는 자세(앞 해 prev 를 먼저 씨앗으로)
    let solve = |cfg: &str, t: V3, hb: &[(f64, f64)], prev: Option<[f64; 5]>, ok: &dyn Fn(&[f64; 6]) -> bool| -> Option<[f64; 5]> {
        let homes: Vec<[f64; 5]> = robot.reach_seeds(t, sim::IK_SEED).into_iter().filter(|s| s.0 == cfg).map(|s| s.1).collect();
        let pan = homes.first()?[0];
        let mut seeds: Vec<[f64; 5]> = prev.map(|mut p| { p[0] = pan; p }).into_iter().collect();
        seeds.extend(homes);
        seeds.iter().find_map(|sd| hb.iter().find_map(|c| robot.view_ik_at(t, sd, std::slice::from_ref(c)).filter(|s| s.pos_err_m < 0.01 && ok(&full(&s.joints))).map(|s| s.joints)))
    };
    // a → b 를 곧게 잇는 길이 내내 팔이 떨어졌나. a 가 이미 여유 안이면(책상 가까운 쉬는 자세) 그보다 더 다가가지만 않으면 된다.
    // 시작 자세(q0)에서 떠날 때는 START_SLACK 만큼 더 봐줌: 손목 카메라 몸체까지 재면 쉬는 자세가 이미 앞 물체 여유 안이라
    // 어느 쪽으로 움직이든 처음 몇 cm 는 그보다 조금 다가가, 첫 보기 자세부터 모두 막혀 장면 0 장이 되던 것(mix1)
    let seg_ok = |a: &[f64; 6], b: &[f64; 6]| {
        let need = (arm_gap(robot, scene, a) - 0.002).min(0.0) - if *a == q0 { START_SLACK } else { 0.0 };
        let n = ((0..5).map(|j| (b[j] - a[j]).abs()).fold(0.0, f64::max) / CHECK_STEP).ceil().max(1.0) as usize;
        (1..=n).all(|i| {
            let q: [f64; 6] = std::array::from_fn(|j| a[j] + (b[j] - a[j]) * i as f64 / n as f64);
            off_base(robot, &q) && arm_gap(robot, scene, &q) >= need
        })
    };
    // 돌아가는 자세 후보: 어깨 회전 · 손목 돌림은 끝 자세 q 그대로, 어깨 들기 · 팔꿈치 · 손목 굽힘 격자 가운데 팔이 떨어진 자세를
    // 아래팔부터 끝이 높이 뜬 차례로 TRANSIT_TRY 개
    let transit = |q: &[f64; 6]| -> Vec<[f64; 6]> {
        use rayon::prelude::*;
        let lo = robot.body_index("lower_arm").unwrap_or(0);
        let g = |k: usize, j: usize| robot.limits[j].0 + (robot.limits[j].1 - robot.limits[j].0) * k as f64 / (TRANSIT_GRID - 1) as f64;
        let mut c: Vec<(f64, usize, [f64; 6])> = (0..TRANSIT_GRID.pow(3))
            .into_par_iter()
            .filter_map(|n| {
                let t = [q[0], g(n % TRANSIT_GRID, 1), g(n / TRANSIT_GRID % TRANSIT_GRID, 2), g(n / TRANSIT_GRID / TRANSIT_GRID, 3), q[4], q0[5]];
                let low = robot.frames(&t).iter().skip(lo).map(|p| p.p[2]).fold(f64::INFINITY, f64::min).min(robot.tcp(&t).p[2]);
                move_ok(&t).then_some((low, n, t))
            })
            .collect();
        c.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        c.into_iter().take(TRANSIT_TRY).map(|x| x.2).collect()
    };
    // 보기 (높이, 물러섬) 후보: 주어진 것 다음, 팔이 물체에서 떨어지게 더 높이 · 더 물러선 것
    let views: Vec<(f64, f64)> = views.iter().chain(EXTRA_VIEW.iter()).copied().collect();
    let mut out: Vec<[f64; 6]> = vec![];
    // 지금 자세(물리 훑기는 scene.q0 에서 시작)
    let mut cur = q0;
    let mut prev: Option<(&str, [f64; 5])> = None;
    // 센 것: 보기 자세를 못 푼 점 · 길이 막혀 건너뛴 점 · 돌아간 횟수 · 팔 자세별 쓴 보기 자세
    let (mut no_view, mut blocked, mut detours) = (vec![], vec![], 0);
    let mut used = [0usize; 2];
    // 구간마다 steps 장 이상, 관절이 장마다 SEG_STEP rad 넘게 움직이지 않게(물리 훑기는 장 사이 0.1 s)
    let push_seg = |out: &mut Vec<[f64; 6]>, a: &[f64; 6], b: &[f64; 6]| {
        let n = ((0..5).map(|j| (b[j] - a[j]).abs()).fold(0.0, f64::max) / SEG_STEP).ceil().max(steps as f64) as usize;
        for i in 1..=n {
            out.push(std::array::from_fn(|j| if j < 5 { a[j] + (b[j] - a[j]) * i as f64 / n as f64 } else { q0[5] }));
        }
    };
    for &(cfg, t) in targets {
        let deg = t[1].atan2(t[0]).to_degrees().round() as i32;
        let Some(k) = solve(cfg, t, &views, prev.filter(|p| p.0 == cfg).map(|p| p.1), &view_ok) else {
            no_view.push((cfg, deg, (kin::norm([t[0], t[1], 0.0]) * 100.0).round() as i32));
            continue;
        };
        let key = full(&k);
        if seg_ok(&cur, &key) {
            push_seg(&mut out, &cur, &key);
        } else {
            // 높이 올라 돌아가기: 지금 자리 위 → 다음 자리 위 → 다음 보기 자세
            let ups: Vec<[f64; 6]> = transit(&cur).into_iter().filter(|ta| seg_ok(&cur, ta)).collect();
            let downs: Vec<[f64; 6]> = transit(&key).into_iter().filter(|tb| seg_ok(tb, &key)).collect();
            let path_ok = ups.iter().find_map(|ta| downs.iter().find(|tb| seg_ok(ta, tb)).map(|tb| (*ta, *tb)));
            let Some((ta, tb)) = path_ok else {
                blocked.push((cfg, deg, (kin::norm([t[0], t[1], 0.0]) * 100.0).round() as i32));
                continue;
            };
            detours += 1;
            for (a, b) in [(cur, ta), (ta, tb), (tb, key)] {
                push_seg(&mut out, &a, &b);
            }
        }
        cur = key;
        used[if cfg == "over" { 1 } else { 0 }] += 1;
        prev = Some((cfg, k));
    }
    eprintln!("훑기: 보기 자세 앞 {} · 뒤(넘겨) {} / 점 {} · 돌아가기 {detours} · 못 푼 점(자세, 방향°, 반지름 cm) {no_view:?} · 길이 막힌 점 {blocked:?}", used[0], used[1], targets.len());
    out
}
