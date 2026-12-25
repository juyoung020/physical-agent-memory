//! `pam-arm move <물체> --to <x mm> <y mm> [--go]`: 지도의 물체 하나를 다른 자리로 옮긴다(에이전트용 한 번 호출).
//!
//! 1. 기억 폴더 view.json 에서 물체를 찾는다: `23` · `O23` · 이름(하나뿐일 때) · `<x> <y>`(그 자리에서 가장 가까운 것).
//! 2. 그 물체(고리 · 상자 · 원기둥)와 둘레 물체로 장면을 만들고, `drive grasps` 와 같은 잡는 자세 후보(기울기 35° · 15°)를 이 프로세스에서 받는다
//!    (집게 모델은 data/cache 에 둔 것). 후보마다 가기 → 내리기 → 닫기 → 들기 → 옮기기 → 놓기 → 물러나기 경유점을 푼다(집게 방향은 잡은 그대로, 회전만 더함).
//! 3. 검사(물리 시뮬 없음, 밀리초): 시작 자세 → 잡기 → 놓기 → 쉬는 자세까지 관절 경로를 팔 충돌 모양으로 쓸어 책상 · 물체와의 간격을 잰다
//!    (pam-physics `pp_sweep`, 든 물체도 함께), 놓인 물체가 다른 물체와 겹치지 않는지 보고, 물체 자리를 ±JITTER 옮긴 네 번에서 세 번 넘게 되는가를 본다.
//!    짧은 계획부터(같은 집기는 돌아가며) 처음 통과하는 것을 쓴다.
//! 4. `--go` 면 실물로: 닫은 뒤 집게 부하 · 틈으로 쥠을 확인하고(빈손이면 벌리고 물러남), 옮긴 뒤 새 자리를 내려다보고 쉬는 자세로 간다(토크 끔).
//! 5. 지도에서 그 물체가 새 자리에 있는지 읽어 답에 싣는다.
//!
//! 답은 JSON 한 줄. 안 되면 `ok: false`, `stage`(find · plan · approach · grasp · carry · home), `why`, 다음에 할 일 `next`.
//! `pam-arm sweep [--go]`: 책상을 한 번 훑어보고 쉬는 자세로(지도 만들기 · 새로 보기).
//! `pam-arm rest`: 어느 자세에서든 쉬는 자세로 가서 토크를 끈다.
pub(crate) mod pp;
pub(crate) mod solid;

use crate::act::Obj;
use crate::sim::MeshObj;
use crate::source::{ArmAddr, REST, model_q, ticks};
use kin::{M3, Robot, V3};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub const USAGE: &str = "pam-arm move <O<id>|name|x y> --to <x mm> <y mm> [--yaw <deg>] [--grip <x mm> <y mm>] [--mem <memory folder>] [--arm host:port] [--tries n] [--then <object> --to <x> <y> …] [--go]
pam-arm sweep [--mem <memory folder>] [--arm host:port] [--go]
pam-arm rest [--mem <memory folder>] [--arm host:port]
pam-arm touch <x mm> <y mm> [--mem <memory folder>] [--arm host:port] [--go]";

pub const HELP: &str = "pam-arm move <O<id>|name|x y> --to <x mm> <y mm> [--yaw <deg>] [--grip <x mm> <y mm>] [--mem <memory folder>] [--arm host:port] [--tries n] [--then <object> --to <x> <y> …] [--go]
  move one object of the live map to another place on the desk. Without --go: plan and collision check only, the arm stays still.
  --yaw: the direction its long side ends up in (0 = away from the base, 90 = to the left); without it any turn will do.
  --grip: hold the object near this place on it (its end, away from a neighbour) instead of near its middle.
  --then adds another move: the arm goes from one to the next without resting. When the jaws close on nothing the arm looks again and
  tries once more (--tries, default 2 in all).
  One line of JSON; ok: false comes with stage, why and next (what to do then). Exit code 0 only when ok.
pam-arm sweep [--mem <memory folder>] [--arm host:port] [--go]
  the arm looks over the desk from four places and rests again; answers with the objects on the map. Without --go: collision check only.
pam-arm rest [--mem <memory folder>] [--arm host:port]
  MOVES THE ARM to the rest pose and turns the torque off. The jaws open on the way: a held object falls.
pam-arm touch <x mm> <y mm> [--mem <memory folder>] [--arm host:port] [--go]
  the closed fingertips touch the bare desk there once, in one motion from where the arm is and back to rest; answers with the height
  of the desk by the joints (desk_mm). Without --go: collision check only.
pam-arm grip-cal [--mem <memory folder>] [--arm host:port]
  MOVES THE ARM up from rest, closes the empty gripper once to measure its empty stop, and goes back to rest.
All need the live map (pam-arm live) or the servo server (pam-arm servo); docs/agent-cli.md, Move an object.";

/// 도움말을 달라고 했거나(찍고 0 으로 끝냄) 모르는 인자가 있으면 팔을 움직이지 않는다. valued: 값을 받는 인자, plain: 값 없는 인자
pub(crate) fn check_args(v: &[String], valued: &[&str], plain: &[&str]) -> Result<(), String> {
    if v.iter().any(|a| a == "--help" || a == "-h") {
        println!("{HELP}");
        std::process::exit(0);
    }
    match v.iter().find(|a| a.starts_with("--") && !valued.contains(&a.as_str()) && !plain.contains(&a.as_str())) {
        Some(a) => Err(format!("unknown option {a}")),
        None => Ok(()),
    }
}

/// 모든 키 동작(move · seq · sweep · rest · look)의 빠르기 배율: 아래 속도에 곱하고 구간의 가장 짧은 시간을 나눈다. 환경 변수 PAM_PACE(0.3–1.5)로 바꿔
/// 단계마다 올려 볼 수 있다. 0.5 면 2026-12-25 앞(가속이 묶여 있을 때)의 빠르기쯤
const PACE: f64 = 1.0;
fn pace() -> f64 {
    static P: std::sync::LazyLock<f64> = std::sync::LazyLock::new(|| std::env::var("PAM_PACE").ok().and_then(|x| x.parse().ok()).filter(|x| (0.3..=1.5).contains(x)).unwrap_or(PACE));
    *P
}
/// 관절 속도(틱/s, 회전 · 어깨 · 팔꿈치 · 손목 굽힘 · 손목 돌림). 키 사이에서 이보다 빨라지지 않는다(motion::goal_at).
/// 서보는 명령에 속도 × 0.07–0.1 s 만큼 뒤처지고, 부하는 뒤처진 틱에 비례한다. 쌍둥이의 옮기기 62 번에서 이 속도로 뒤처짐 113 틱(충돌 정지 250), 부하 784(900),
/// 여섯 부하의 합 1727 까지. 1.3 배면 합이 2176 으로 서버가 목표를 당기는 1800(motion::POWER)을 넘는다
const SPEED: [f64; 5] = [900.0; 5];
/// 어깨 · 팔꿈치가 틱이 줄어드는 쪽(중력을 거슬러 들거나 뻗음)으로 갈 때. 실물의 배운 정책은 어깨를 이쪽으로 600–800 틱/s 로 들며 부하 462 안이었다
const SPEED_UP: [f64; 2] = [600.0, 650.0];
/// 물체를 문 채(턱을 다문 채) 갈 때의 배율. 미끄러지기 쉬운 16 장면 세 번씩(쌍둥이): 다 빠르게 하면 놓친 것이 14 번, 놓은 것이 48 번 가운데 19 번이고,
/// 이 배율이면 8 번 · 28 번이다(2026-12-25 앞의 빠르기에서는 15 번 · 23 번)
pub(crate) const HELD: f64 = 0.6;
/// 구간 가장 짧은 시간(s): 옮기기 · 내리기(down · lower) · 집게 닫기/벌리기 · 쥐고 머묾 · 새 자리 내려다보기
const MIN_S: f64 = 0.2;
const DOWN_S: f64 = 0.25;
const GRIP_S: f64 = 0.7;
const OPEN_S: f64 = 0.2;
/// 곧은 길(seq.rs)의 2 cm 토막 하나: 빈 곳 · 쥔 채 옮기기는 330 mm/s 까지, 물체에 닿는 동안은 100 mm/s 까지
pub(crate) const GLIDE: &str = "glide";
const GLIDE_S: f64 = 0.06;
const CONTACT_S: f64 = 0.2;
const HOLD_S: f64 = 0.4;
const LOOK_S: f64 = 1.0;
/// 처짐 바로잡기(unsag): 시간(s)과 한 관절에 더하는 틱의 한계
const UNSAG_S: f64 = 0.3;
const UNSAG_MAX: f64 = 40.0;
/// 회전 관절에 거는 목표가 지금 자리에서 벗어나도 되는 틱(부하 = 틱 × 8.9: 20 틱이면 178, 실물에서 28 틱에 244 로 멈춤)
const UNSAG_PAN: f64 = 20.0;
/// 바라볼 물체 높이(m), 바라보는 자세의 집게 끝이 HOVER 보다 낮아도 되는 만큼(m), 관절이 갈 수 있는 틱
const LOOK_H: f64 = 0.05;
const LOOK_LOWER: f64 = 0.03;
/// 바라보는 방향이 똑바로 아래에서 이만큼(코사인, 25°) 안: 눕혀 보면 물체 가장자리 깊이가 책상 위로 길게 끌려 지도에 번진다
const LOOK_DOWN: f64 = 0.906;
const LOOK_TICKS: (f64, f64) = (900.0, 3195.0);
/// 바라보는 자세에서 팔 무게가 어깨를 앞으로 돌리는 힘(N·m)의 하한: 이보다 작으면 어깨 유격(약 1.9°)이 뒤로 넘어가고 관절값은 그것을 못 봐
/// 책상이 8 mm 낮게 재인다. 실물 2026-12-22(wood_fold 녹화 8 자세): 0.010 · 0.033 에서 −8 mm, 0.094 부터 −1–+2 mm
const LOOK_AHEAD: f64 = 0.09;
/// 쉬는 집게 끝 둘레(m): 가장자리(가운데 − 긴 변 절반)가 그 안인 지도 물체는 쉬는 자세를 떠나고 돌아오는 구간에서 뺀다(sweep_path).
/// 지도 상자는 실제보다 크다(튜브 30 mm 폭이 84 × 99 mm): 가운데만 보면 쉬는 턱에 걸친 큰 상자를 놓친다
pub(crate) const REST_NEAR: f64 = 0.03;
/// 회전 관절 부하 상한(0–1000): 보통 40–130, 천천히 돌 때(44 틱/s) 마찰로 붙어 있다 풀리는 순간 244 까지, 받침대가 돌아간 사고 때 340 넘음
const PAN_LOAD: u64 = 800;
const PAN_STILL: f64 = 100.0;
const PAN_SETTLE: f64 = 0.15;
/// 쥠: 닫고 멈춘 집게 부하(held.rs 와 같은 값) 또는 빈손 닫힘보다 벌어진 틱
pub(crate) const HOLD_LOAD: f64 = 150.0;
/// 둘레 물체와 먼저 두려는 여유(m): 지도의 자리는 10 mm 쯤 틀린다. 실물 2026-12-22: 벌린 턱이 지도 속 치약에서 몇 mm 옆을 지났고,
/// 치약은 80 mm 밀려나 있었다. 이 여유로 되는 길이 없으면 여유 없이 다시 찾는다
const ROOM: f64 = 0.010;
/// 차례로 해 볼 (여유 m, 가운데 토막만): 끝보다 가운데, 좁아도 가운데
const LEVELS: [(f64, bool); 4] = [(ROOM, true), (ROOM / 2.0, true), (ROOM / 2.0, false), (0.0, false)];
/// `--grip` 으로 준 자리에서 집게 끝이 이만큼(m) 안
const GRIP_NEAR: f64 = 0.025;
/// 물체 자리 오차 검사(m): 지도와 실제의 차이(실물 흰 테이프 5 mm)
const JITTER: f64 = 0.007;
/// 들어 올리는 높이 · 놓을 때 띄우는 높이(mm)
pub(crate) const LIFT: f64 = 55.0;
const SET: f64 = 3.0;
/// 지도가 옮긴 물체를 싣기를 기다리는 시간(s). view.json 은 1 초마다 쓴다
const MAP_WAIT: f64 = 14.0;
/// 놓친 물체를 다시 집기 전에, 지도가 바라본 장면을 처리하기를 기다리는 가장 긴 시간(s)
const FRESH_WAIT: f64 = 6.0;
/// 바라본 동작이 끝난 때부터 거꾸로 이만큼(s) 안에 찍힌 장면이면 다시 본 것: 머문 1 초 + 정착 + 자세에 거의 다 온 마지막 1 초. 지도는 2 초에 한 장을
/// 처리하므로 머문 동안만 세면 한 장을 더 기다린다(실물: 물체가 다 보인 장면을 0.7 초 차이로 버리고 6 초를 섰다)
const LOOK_SEEN: f64 = LOOK_S + 0.25 + 1.0;
/// 쉬는 자세 앞 경유점, 책상 위로 든 보기 자세(틱)
pub(crate) const UP: [f64; 6] = [2048.0, 1300.0, 2800.0, 2810.0, 2072.0, 1503.0];
/// 쉬는 자세에서 일어난 자세. 앞자리에 물체가 있어 옆을 보고 쉬었으면([`homes`]) 돌지 않고 제자리에서 일어난다: 돌며 일어나면 그 물체를 쓸고 간다
pub(crate) fn up_from(s: &[f64; 6]) -> [f64; 6] {
    let mut u = UP;
    if (s[0] - UP[0]).abs() > 60.0 {
        u[0] = s[0];
    }
    u
}
/// 쉬는 자세인가(옆을 보고 쉬는 것도)
fn resting(s: &[f64; 6]) -> bool {
    (1..5).all(|k| (s[k] - REST[k]).abs() < 60.0)
}
/// 집게는 GRIP_CLEAR: 이보다 오므리면 움직이는 턱이 깊이 카메라 한쪽 눈을 가려 화면 가운데 깊이가 빈다
/// (실물 2026-12-22, 이 자세에서 깊이가 나온 화소: 1450 틱 73 %, 1800 60 %, 2072 78 %, 2500 95 %, 2900 95 %)
pub(crate) const GRIP_CLEAR: f64 = 2500.0;
pub(crate) const HOVER: [f64; 6] = [1871.0, 1507.0, 2053.0, 3109.0, 1004.0, GRIP_CLEAR];
/// 집게를 벌리고 오므리는 속도(틱/s)
const GRIP_SPEED: f64 = 1200.0;
/// 쥐기 · 놓기 구간에서 두 턱 패드가 책상에 들어가도 되는 깊이(m): 턱은 책상 2 mm 위에서 닫고, 닫는 턱이 원호로 책상을 스친다
pub(crate) const PAD_DESK: f64 = 0.003;
/// 후보: 기울기(도), 기울기마다 수. 관절이 5 개라 기울일수록 집게를 돌릴 수 있는 방향이 줄어든다(닫는 축이 팔 방향에 묶임):
/// 비스듬히 놓인 납작한 것(치약, 48°)은 곧게 내려가야만 짧은 쪽을 쥔다
const TILTS: [f64; 5] = [35.0, 25.0, 15.0, 7.0, 0.0];
const N_CAND: usize = 40;
/// 놓을 때 물체를 돌려 보는 각(도, 작은 것이 먼저: 30° 에 1 초로 침). ±30° 까지만 보면 긴 물체는 이웃에 걸려 못 놓거나,
/// 놓을 수 있는 방향에 맞추려 비스듬히 쥐어 물체가 손 안에서 돈다
const TURNS: [f64; 7] = [0.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0];

/// 같은 이름의 두 물체 중심이 이보다 가까우면(m) 한 물건
const TWIN: f64 = 0.03;

/// 경유점: (이름, 틱)
pub(crate) type Way = (&'static str, [f64; 6]);

/// FNV-1a 64 해시(캐시 열쇠)
pub(crate) struct Fnv(pub u64);
impl Fnv {
    pub fn new() -> Fnv {
        Fnv(0xcbf29ce484222325)
    }
    pub fn eat(&mut self, b: &[u8]) {
        for x in b {
            self.0 = (self.0 ^ *x as u64).wrapping_mul(0x100000001b3);
        }
    }
}

fn fail(stage: &str, why: impl Into<String>, next: &str) -> Value {
    json!({"ok": false, "stage": stage, "why": why.into(), "next": next})
}

/// 앞뒤가 같은 긴 변을 d(도) 만큼 돌리는 가장 작은 회전(−90–90, 정수)
fn short_turn(d: f64) -> f64 {
    ((d + 90.0).rem_euclid(180.0) - 90.0).round()
}

/// 물체 찾기: 번호 · 자리 · 이름
pub fn find<'a>(objs: &'a [Obj], what: &[&str]) -> Result<&'a Obj, String> {
    let list = |v: &mut dyn Iterator<Item = &Obj>| v.map(|o| format!("O{} {} ({:.0}, {:.0})", o.id, o.name, o.c[0] * 1e3, o.c[1] * 1e3)).collect::<Vec<_>>().join(", ");
    if let [x, y] = what {
        let (Ok(x), Ok(y)) = (x.parse::<f64>(), y.parse::<f64>()) else { return Err(format!("not a place in mm: {x} {y}")) };
        let d = |o: &Obj| (o.c[0] * 1e3 - x).hypot(o.c[1] * 1e3 - y);
        return objs.iter().filter(|o| d(o) < 50.0).min_by(|a, b| d(a).total_cmp(&d(b))).ok_or(format!("no object within 50 mm of ({x}, {y}); on the map: {}", list(&mut objs.iter())));
    }
    let w = what.first().ok_or("which object?")?;
    if let Ok(id) = w.trim_start_matches(['O', 'o', '#']).parse::<u64>() {
        return objs.iter().find(|o| o.id == id).ok_or(format!("no O{id}; on the map: {}", list(&mut objs.iter())));
    }
    let hit: Vec<&Obj> = objs.iter().filter(|o| o.name.eq_ignore_ascii_case(w)).collect();
    // 같은 이름이 한자리에 겹친 것은 지도가 한 물건을 둘로 기억한 것: 가장 많이 본 것
    if let Some(m) = hit.iter().max_by_key(|o| o.n_obs) {
        if hit.iter().all(|o| (o.c[0] - m.c[0]).hypot(o.c[1] - m.c[1]) < TWIN) {
            return Ok(m);
        }
    }
    match hit[..] {
        [] => Err(format!("no \"{w}\"; on the map: {}", list(&mut objs.iter()))),
        _ => Err(format!("{} objects named \"{w}\", give one id: {}", hit.len(), list(&mut hit.into_iter()))),
    }
}

/// 검사할 것들: 대상, 둘레 물체와 그 번호, 뺀 둘레 물체의 이름. 둘레 물체는 대상과 겹친 쪽만 잘리고, 반 넘게 잘리는 것(밑에 깔린 종이 ·
/// 잘못 합쳐진 물체)은 뺀다. pad(m) 만큼 부풀린다
fn scene<'a>(o: &Obj, objs: &'a [Obj], pad: f64) -> Option<(MeshObj, Vec<(&'a Obj, Vec<Vec<V3>>)>, Vec<String>)> {
    let name = |b: &Obj| format!("O{} {}", b.id, b.name);
    let near: Vec<&Obj> = objs.iter().filter(|b| b.id != o.id).collect();
    let (me, them) = rayon::join(|| solid::solid(o, "target"), || near.par_iter().map(|b| solid::solid(b, "other")).collect::<Vec<_>>());
    let me = me?;
    let (mut keep, mut skipped) = (vec![], vec![]);
    for (b, m) in near.into_iter().zip(them) {
        let Some(m) = m else { continue };
        let (p, share) = solid::trimmed(&m.parts, &me.parts, JITTER + 0.002);
        if share < 0.5 {
            skipped.push(name(b));
            continue;
        }
        let p = if pad > 0.0 { solid::trimmed(&p.iter().map(|q| solid::grown(q, pad)).collect::<Vec<_>>(), &me.parts, JITTER + 0.002).0 } else { p };
        keep.push((b, p));
    }
    Some((me, keep, skipped))
}

/// 집게 끝이 자리 p, 방향 r 이 되는 팔 관절(감쇠 최소제곱, 방향은 KEEP m/rad 만큼 약하게): (틱, 자리 오차 m)
fn ik(robot: &Robot, p: V3, r: &M3, from: &[f64; 6]) -> ([f64; 6], f64) {
    const KEEP: f64 = 0.015;
    let err = |q: &[f64; 6]| -> [f64; 12] {
        let t = robot.tcp(q);
        std::array::from_fn(|i| if i < 3 { t.p[i] - p[i] } else { KEEP * (t.r[(i - 3) / 3][(i - 3) % 3] - r[(i - 3) / 3][(i - 3) % 3]) })
    };
    let cost = |e: &[f64; 12]| e.iter().map(|x| x * x).sum::<f64>();
    let start = model_q(robot, from);
    let mut best = (start, f64::MAX);
    for seed in [start, model_q(robot, &[from[0], 1700.0, 2300.0, 2700.0, from[4], from[5]]), model_q(robot, &[from[0], 1500.0, 2600.0, 2600.0, from[4], from[5]])] {
        let (mut q, mut lam) = (seed, 1e-4);
        let mut e = err(&q);
        for _ in 0..80 {
            let mut a = [[0.0; 6]; 5];
            let mut j = [[0.0; 5]; 12];
            for k in 0..5 {
                let mut q2 = q;
                q2[k] += 1e-5;
                let e2 = err(&q2);
                for i in 0..12 {
                    j[i][k] = (e2[i] - e[i]) / 1e-5;
                }
            }
            for x in 0..5 {
                for y in 0..5 {
                    a[x][y] = (0..12).map(|i| j[i][x] * j[i][y]).sum::<f64>() + if x == y { lam } else { 0.0 };
                }
                a[x][5] = -(0..12).map(|i| j[i][x] * e[i]).sum::<f64>();
            }
            let d = solve(a);
            let mut q2 = q;
            for k in 0..5 {
                q2[k] = (q[k] + d[k].clamp(-0.2, 0.2)).clamp(robot.limits[k].0, robot.limits[k].1);
            }
            let e2 = err(&q2);
            if cost(&e2) < cost(&e) {
                let small = cost(&e) - cost(&e2) < 1e-14;
                (q, e, lam) = (q2, e2, (lam * 0.3).max(1e-9));
                if small {
                    break;
                }
            } else {
                lam *= 10.0;
                if lam > 1e3 {
                    break;
                }
            }
        }
        if cost(&e) < best.1 {
            best = (q, cost(&e));
        }
    }
    let mut t = ticks(robot, &best.0);
    t[5] = from[5];
    (t, kin::norm(kin::sub(robot.tcp(&best.0).p, p)))
}

/// 5 × 5 대칭 양의 정부호 연립방정식(가우스 소거)
fn solve(mut a: [[f64; 6]; 5]) -> [f64; 5] {
    for i in 0..5 {
        let p = (i..5).max_by(|x, y| a[*x][i].abs().total_cmp(&a[*y][i].abs())).unwrap();
        a.swap(i, p);
        for r in 0..5 {
            if r != i {
                let f = a[r][i] / a[i][i];
                for c in i..6 {
                    a[r][c] -= f * a[i][c];
                }
            }
        }
    }
    std::array::from_fn(|i| a[i][5] / a[i][i])
}

/// 잡는 후보 하나와 놓을 때 회전(도) → 경유점. IK 가 5 mm 넘게 어긋나면 None
pub(crate) fn ways(robot: &Robot, cand: &Value, from: [f64; 2], to: [f64; 2], turn: f64) -> Option<Vec<Way>> {
    let q = |v: &Value| -> Option<[f64; 6]> {
        let a = v.as_array().filter(|a| a.len() == 6)?;
        Some(ticks(robot, &std::array::from_fn(|i| a[i].as_f64().unwrap_or(0.0).to_radians())))
    };
    let (pre, g0) = (q(&cand["pre"]["q_deg"])?, q(&cand["q_deg"])?);
    let shut = ticks(robot, &[0.0, 0.0, 0.0, 0.0, 0.0, cand["grip_close_deg"].as_f64()?.to_radians()])[5];
    let open = g0[5];
    let base = robot.tcp(&model_q(robot, &g0));
    let up = |p: V3, h: f64| [p[0], p[1], p[2] + h / 1e3];
    let (s, c) = turn.to_radians().sin_cos();
    let rz: M3 = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]];
    let r2 = kin::mm(&rz, &base.r);
    let rel = kin::mv(&rz, [base.p[0] - from[0], base.p[1] - from[1], 0.0]);
    // 닫는 턱은 물체를 고정 턱에 닿을 때까지 민다: 쥔 물체는 계획한 자리보다 닫는 축(고정 → 움직이는 턱) 반대로 턱 여유만큼 가 있다.
    // 그만큼 더 가서 놓는다(실물 2026-12-22, 33 번: 놓인 자리가 닫는 축으로 10–20 mm 치우치고 옆으로는 몇 mm)
    let slid = slide(cand).map_or([0.0; 3], |d| kin::mv(&rz, d));
    let at = [to[0] + rel[0] + slid[0], to[1] + rel[1] + slid[1], base.p[2]];
    // 턱이 책상을 긁지 않게 2 mm 위에서 닫는다
    let (down, e0) = ik(robot, up(base.p, 2.0), &base.r, &g0);
    let (lift, e1) = ik(robot, up(base.p, 2.0 + LIFT), &base.r, &down);
    let mut near = lift;
    near[0] -= ((to[1].atan2(to[0] - 0.0388) - from[1].atan2(from[0] - 0.0388)).to_degrees() * 4096.0 / 360.0).round();
    let (above, e2) = ik(robot, up(at, 2.0 + LIFT), &r2, &near);
    let (lower, e3) = ik(robot, up(at, 2.0 + SET), &r2, &above);
    let (back, e4) = ik(robot, up(at, 2.0 + LIFT + 5.0), &r2, &lower);
    if [e0, e1, e2, e3, e4].iter().any(|e| *e > 0.005) {
        return None;
    }
    let g = |q: [f64; 6], x: f64| [q[0], q[1], q[2], q[3], q[4], x];
    Some(vec![("pre", g(pre, open)), ("down", g(down, open)), ("close", g(down, shut)), ("hold", g(down, shut)), ("lift", g(lift, shut)), ("above", g(above, shut)), ("lower", g(lower, shut)), ("open", g(lower, open)), ("back", g(back, open))])
}

/// 구간의 시각을 셈하는 값들(틱/s, s)
struct Pace {
    joint: [f64; 5],
    up: [f64; 2],
    grip: f64,
    /// 턱을 다문 채 가는 구간의 배율
    shut: f64,
    min: f64,
    down: f64,
    glide: f64,
}
/// 길의 좋고 나쁨을 재는 잣대([`effort`]): 2026-12-25 앞의 빠르기
const JUDGE: Pace = Pace { joint: [533.0; 5], up: [240.0, 320.0], grip: 600.0, shut: 1.0, min: 0.4, down: 0.4, glide: 0.1 };

/// 경유점마다 시각(s): 가장 많이 도는 관절이 SPEED × [`pace`] 를 넘지 않게. 빨라지고 느려지는 것은 motion::goal_at 이 BLEND 동안 고르게 한다
pub(crate) fn timed(from: &[f64; 6], w: &[Way]) -> Vec<(f64, [f64; 6])> {
    timed_held(from, w, HELD)
}

/// [`timed`] 와 같고, 턱을 다문 채 가는 구간의 배율을 held 로
pub(crate) fn timed_held(from: &[f64; 6], w: &[Way], held: f64) -> Vec<(f64, [f64; 6])> {
    let k = pace();
    times(from, w, &Pace { joint: SPEED.map(|v| v * k), up: SPEED_UP.map(|v| v * k), grip: GRIP_SPEED * k, shut: held, min: MIN_S / k, down: DOWN_S / k, glide: GLIDE_S / k })
}

/// 길을 견주는 값(s): 집는 방법의 점수는 이것에 비뚤어짐 · 치우침을 더한 것이라, 팔의 빠르기로 재면 빠르기를 바꿀 때마다 다른 데를 문다
/// (쌍둥이: 1.6 배 빨라지자 그릇 · 컵 · 상자를 덜 기울여 물었고, 놓을 때 서지 못했다). 그래서 빠르기와 상관없이 늘 [`JUDGE`] 로 잰다
pub(crate) fn effort(from: &[f64; 6], w: &[Way]) -> f64 {
    times(from, w, &JUDGE).last().map_or(0.0, |k| k.0)
}

fn times(from: &[f64; 6], w: &[Way], v: &Pace) -> Vec<(f64, [f64; 6])> {
    let (mut t, mut p) = (0.0, *from);
    w.iter()
        .map(|(n, q)| {
            let far = (0..5).map(|k| (q[k] - p[k]).abs() / if (k == 1 || k == 2) && q[k] < p[k] { v.up[k - 1] } else { v.joint[k] }).fold((q[5] - p[5]).abs() / v.grip, f64::max) / if q[5] < crate::motion::SHUT { v.shut } else { 1.0 };
            t += match *n {
                "hold" => HOLD_S,
                "close" => GRIP_S,
                // 조금만 벌리는 것은 그만큼만
                "open" => far.clamp(OPEN_S, GRIP_S),
                "down" | "lower" => far.max(v.down),
                "look" => far.max(LOOK_S),
                "unsag" => far.max(UNSAG_S),
                "touch" => far.max(TOUCH_S),
                GLIDE => far.max(v.glide),
                crate::rl::POLICY => far.max(CONTACT_S),
                _ => far.max(v.min),
            };
            p = *q;
            (t, *q)
        })
        .collect()
}

/// 여러 일을 n 개씩 동시에
fn many<T: Sync, R: Send>(v: &[T], n: usize, f: impl Fn(usize, &T) -> R + Sync) -> Vec<R> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out = std::sync::Mutex::new(Vec::with_capacity(v.len()));
    std::thread::scope(|s| {
        for _ in 0..n.min(v.len()) {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(x) = v.get(i) else { break };
                    let r = f(i, x);
                    out.lock().unwrap().push((i, r));
                }
            });
        }
    });
    let mut o = out.into_inner().unwrap();
    o.sort_by_key(|x| x.0);
    o.into_iter().map(|x| x.1).collect()
}

/// 동작 기록(jsonl)에서 회전 관절이 거의 서 있는 동안(PAN_STILL 틱/s 안)의 가장 큰 부하: 무엇을 밀거나 케이블이 당기는 것.
/// 빨리 도는 동안의 부하는 도는 데 드는 것이라 뺀다(실물 2026-12-22: 592 틱/s 로 돌 때 224, 걸렸을 때는 거의 선 채 316)
fn pan_push(trace: &str) -> u64 {
    let r: Vec<(f64, f64, u64)> = trace
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter_map(|r| Some((r["tr"].as_f64()?, r["read"][0].as_f64()?, r["load"][0].as_u64()?)))
        .collect();
    (0..r.len())
        // 처음 PAN_SETTLE 초는 앞 동작이 남긴 부하
        .filter(|&i| r[i].0 >= PAN_SETTLE)
        .filter(|&i| {
            let (a, b) = (r[i.saturating_sub(3)], r[(i + 3).min(r.len() - 1)]);
            (b.1 - a.1).abs() <= PAN_STILL * (b.0 - a.0)
        })
        .map(|i| r[i].2)
        .max()
        .unwrap_or(0)
}

/// 실물로 한 구간. hold: 이 구간에 쥐거나 들고 있는 기억 물체 번호(서보 서버가 상태에 실어 지도가 그 물체를 든 것으로 잡게).
/// 서보가 서거나 회전 관절 부하가 넘으면 Err
pub(crate) fn send(arm: &ArmAddr, w: &[Way], off: bool, hold: Option<u64>) -> Result<[f64; 6], String> {
    send_as(arm, None, w, &json!({"torque_off_end": off}), hold).map(|x| x.pos)
}

/// [`send`] 와 같고, from = 이 길을 계획할 때 팔이 있던 자세(틱). 팔이 그사이 다른 데로 갔으면 서보 서버가 움직이지 않고 거절한다
pub(crate) fn send_from(arm: &ArmAddr, from: &[f64; 6], w: &[Way], off: bool, hold: Option<u64>) -> Result<[f64; 6], String> {
    send_as(arm, Some(from), w, &json!({"torque_off_end": off}), hold).map(|x| x.pos)
}

/// 보낸 동작이 끝난 뒤: 관절, 동작 기록(jsonl 글), 경유점마다의 시각(s), 보낸 시각(Unix s)
pub(crate) struct Sent {
    pub(crate) pos: [f64; 6],
    pub(crate) text: String,
    pub(crate) times: Vec<f64>,
    pub(crate) at: f64,
}

/// [`send`] · [`send_from`] 과 같고, 끝나는 방법(motion::End)을 how 로 준다. how 의 held = 턱을 다문 채 갈 때의 배율(기본 [`HELD`])
pub(crate) fn send_as(arm: &ArmAddr, from: Option<&[f64; 6]>, w: &[Way], how: &Value, hold: Option<u64>) -> Result<Sent, String> {
    let s = arm.state()?;
    let keys = timed_held(&s, w, how["held"].as_f64().unwrap_or(HELD));
    let mut req = how.clone();
    req["keys"] = json!(keys);
    let at = crate::source::now();
    if let Some(id) = hold {
        req["hold_id"] = json!(id);
    }
    if let Some(q) = from {
        req["from"] = json!(q);
    }
    let v = arm.request(&req)?;
    if v["ok"] != true {
        return Err(format!("the servo server stopped the arm: {}", v["why"]));
    }
    let text = v["trace"].as_str().and_then(|p| std::fs::read_to_string(p).ok()).unwrap_or_default();
    let top = pan_push(&text);
    if top > PAN_LOAD {
        return Err(format!("the pan joint load reached {top} (limit {PAN_LOAD}): the arm pushed something or the cable is taut"));
    }
    Ok(Sent { pos: arm.state()?, text, times: keys.iter().map(|k| k.0).collect(), at })
}

/// 처짐 바로잡기: 서보는 중력에 눌려 명령보다 몇 틱 덜 간 채 선다(실물 2026-12-22, 옮기기 30 번: 팔꿈치 10–26 · 손목 7–12 틱,
/// 집게 끝으로 5–16 mm 낮고 가깝게). 물기 전에 모자란 만큼 더한 명령을 한 번 더 건다(12–15 → 5 mm).
/// 답: 건 명령, 바로잡기 전 · 뒤 실제 틱
fn unsag(arm: &ArmAddr, goal: &[f64; 6], act: &[f64; 6]) -> Result<([f64; 6], [[f64; 6]; 2]), String> {
    let mut cmd = *goal;
    (0..5).for_each(|k| cmd[k] += (goal[k] - act[k]).clamp(-UNSAG_MAX, UNSAG_MAX));
    // 회전 관절은 중력에 처지지 않는다: 덜 간 것은 턱이 책상 · 물체에 닿은 것일 수 있어, 미는 힘이 PAN_LOAD 아래에 머물게 조금만
    cmd[0] = cmd[0].clamp(act[0] - UNSAG_PAN, act[0] + UNSAG_PAN);
    let now = send(arm, &[("unsag", cmd)], false, None)?;
    Ok((cmd, [*act, now]))
}

/// 놓은 자리(가운데 c, 반지름 r)가 손목 화면에 다 들어오는 자세: HOVER 둘레에서 보이는 점이 가장 많고 가장 가까운 것.
/// 늘 같은 HOVER 로 보면 먼 쪽에 놓은 물체는 화면 밖이라(실물 2026-12-22: 테이프 (308, 209) mm 는 50–66 % 가 화면 밖)
/// 지도가 놓은 물체를 본 자리에 맞추지 못하고, 다음에 그 어긋난 자리로 집으러 간다
fn look_at(robot: &Robot, c: [f64; 2], r: f64) -> [f64; 6] {
    let (w, h) = (640, 480);
    let intr = robot.intrinsics(w, h);
    let pts: Vec<V3> = [0.0, LOOK_H]
        .iter()
        .flat_map(|&z| (0..8).map(move |k| (k as f64 * std::f64::consts::FRAC_PI_4, z)))
        .map(|(a, z)| [c[0] + r * a.cos(), c[1] + r * a.sin(), kin::DESK_Z + z])
        .chain([[c[0], c[1], kin::DESK_Z]])
        .collect();
    let low = robot.tcp(&model_q(robot, &HOVER)).p[2] - LOOK_LOWER;
    // 카메라가 아래를 보는 정도(1 = 똑바로 아래): 카메라 틀 −z 가 앞
    let down = |cam: &kin::Pose| kin::col(&cam.r, 2)[2];
    let mut best = (0usize, f64::INFINITY, HOVER);
    for pan in (-14..=14).map(|k| k as f64 * 50.0) {
        for lift in [-200.0, -100.0, 0.0, 100.0, 200.0] {
            for elbow in [-200.0, -100.0, 0.0, 100.0, 200.0] {
                for flex in [-300.0, -200.0, -100.0, 0.0, 100.0] {
                    let d = [pan, lift, elbow, flex];
                    let far = (0..4).map(|k| d[k].abs() / SPEED[k]).fold(0.0, f64::max);
                    let mut q = HOVER;
                    (0..4).for_each(|k| q[k] += d[k]);
                    let rad = model_q(robot, &q);
                    if q[..5].iter().any(|t| !(LOOK_TICKS.0..=LOOK_TICKS.1).contains(t)) || robot.tcp(&rad).p[2] < low || robot.gravity_signed(&rad, &[])[1] < LOOK_AHEAD {
                        continue;
                    }
                    let cam = robot.camera(&rad);
                    if down(&cam) < LOOK_DOWN {
                        continue;
                    }
                    let n = pts
                        .iter()
                        .filter(|p| {
                            intr.project(&cam, **p).is_some_and(|(u, v, z)| {
                                // 화면 왼쪽 아래는 벌린 고정 턱이 가린다
                                (20.0..=620.0).contains(&u) && (15.0..=465.0).contains(&v) && !(u < 190.0 && v > 130.0) && (0.2..0.45).contains(&z)
                            })
                        })
                        .count();
                    if n > best.0 || (n == best.0 && far < best.1) {
                        best = (n, far, q);
                    }
                }
            }
        }
    }
    best.2
}

/// 놓은 뒤: 놓은 자리를 바라보며 LOOK_S 머물고 쉬러 감
fn after_ways(look: [f64; 6]) -> Vec<Way> {
    let mut w = vec![("look", look), ("look", look)];
    w.extend(home_ways().split_off(1));
    w
}

/// 자세 pre 에서 볼 자세 q 로 가서 머무는 길: 곧장, 막히면 HOVER 를 거쳐. 둘 다 닿으면 None
fn look_ways(robot: &Robot, check: &mut crate::rl::Check, pre: &[f64; 6], q: [f64; 6]) -> Option<Vec<Way>> {
    let mut high = HOVER;
    (high[4], high[5]) = (pre[4], pre[5]);
    [vec![], vec![("hover", high)]].into_iter().map(|w| w.into_iter().chain([("look", q), ("look", q)]).collect::<Vec<Way>>()).find(|w| {
        let full: Vec<Way> = std::iter::once(("start", *pre)).chain(w.iter().copied()).collect();
        check.path(robot, &full, json!({"ok": true}))["ok"] == true
    })
}

/// 쉬러 가는 길. HOVER 의 자리를 지나되 손목 돌림은 쉴 때 것으로(돌렸다 되돌리지 않음)
fn home_ways() -> Vec<Way> {
    vec![("hover", { let mut h = HOVER; h[4] = UP[4]; h }), ("up", UP), ("rest", { let mut r = REST; r[5] = UP[5]; r })]
}

/// 옮긴 물체로 볼 것: 새 자리 NEAR 안의 같은 번호, 없으면 같은 이름(지도가 한 물건을 둘로 기억하다 하나로 합치면 다른 번호가 남는다).
/// 옛 자리(was)에 그대로인 것은 아니다: 45 mm 안으로 옮기면 놓친 물체도, 지도가 아직 새로 보지 못한 것도 새 자리 NEAR 안에 있다
fn arrived<'a>(objs: &'a [Obj], id: u64, name: &str, was: [f64; 2], to: [f64; 2]) -> Option<&'a Obj> {
    const NEAR: f64 = 0.045;
    /// 지도의 자리가 틀리는 만큼(ROOM 과 같은 까닭)
    const SAME: f64 = 0.010;
    let left = |o: &Obj| (o.c[0] - was[0]).hypot(o.c[1] - was[1]);
    let d = |o: &Obj| (o.c[0] - to[0]).hypot(o.c[1] - to[1]);
    objs.iter().filter(|o| d(o) < NEAR && d(o) < left(o) + SAME && (o.id == id || o.name == name)).min_by(|a, b| (a.id != id).cmp(&(b.id != id)).then(d(a).total_cmp(&d(b))))
}

/// 옮긴 뒤 지도: 새 자리의 그 물체, 옛 자리에 남은 같은 이름
fn on_map(mem: &Path, o: &Obj, to: [f64; 2]) -> Value {
    let t0 = Instant::now();
    loop {
        let objs = live(mem).unwrap_or_default();
        let now = arrived(&objs, o.id, &o.name, o.c, to);
        if now.is_some() || t0.elapsed().as_secs_f64() > MAP_WAIT {
            let mm = |c: [f64; 2]| c.map(|x| (x * 1e3).round());
            let left: Vec<String> = objs.iter().filter(|b| (b.id == o.id || b.name == o.name) && (b.c[0] - o.c[0]).hypot(b.c[1] - o.c[1]) < TWIN).map(|b| format!("O{} {}", b.id, b.name)).collect();
            return json!({"seen_at_goal": now.is_some(), "object": now.map(|b| format!("O{} {}", b.id, b.name)), "place_mm": now.map(|b| mm(b.c)), "off_goal_mm": now.map(|b| ((b.c[0] - to[0]).hypot(b.c[1] - to[1]) * 1e3).round()), "left_at_old_place": left});
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// 지도의 살아 있는 물체
pub fn live(mem: &Path) -> Result<Vec<Obj>, String> {
    let (objs, _) = crate::act::source(mem, kin::DESK_Z)?;
    Ok(objs.into_iter().filter(|o| !matches!(o.state.as_str(), "gone" | "carried" | "held")).collect())
}

/// 단계별 걸린 시간(ms)
struct Laps {
    t: Instant,
    ms: serde_json::Map<String, Value>,
}
impl Laps {
    fn lap(&mut self, name: &str) {
        self.ms.insert(name.into(), json!((self.t.elapsed().as_secs_f64() * 1e4).round() / 10.0));
        self.t = Instant::now();
    }
}

/// 구간(끝 경유점 이름 · 단계)마다 검사 설정: (뺄 물체 둘, 턱 패드 책상 여유, 든 물체). 물체 0 = 지금 자리의 대상, 1 = 놓인 대상
fn segment(dest: &str, phase: u8) -> ([i32; 2], f64, i32) {
    match (phase, dest) {
        (0, "down" | "touch" | "hold" | "back") => ([1, -1], PAD_DESK, -1),
        (0, _) => ([1, -1], 0.0, -1),
        (1, "lift" | "lower") => ([0, 1], PAD_DESK, 0),
        (1, "above") => ([0, 1], 0.0, 0),
        (1, _) => ([0, 1], PAD_DESK, -1),
        // 놓은 물체에는 고정 턱이 붙어 있다: 곧게 위로 물러나는 동안은 뺀다
        (_, "back") => ([0, 1], PAD_DESK, -1),
        _ => ([0, -1], 0.0, -1),
    }
}

/// 계획의 순서: 비스듬한 각(도) · 가운데에서 벗어난 거리(mm)가 이만큼이면 1 초 늦는 길과 같게 본다.
/// 실물(2026-12-22, 치약 · 튜브 15 번): 짧은 쪽에서 40–58° 비스듬히, 가운데에서 30 mm 벗어나 쥔 넷은 16–36 mm 어긋나 놓이고 물체가 돌았다
const ASKEW_PER_S: f64 = 5.0;
/// 길쭉한 물체를 이보다 비스듬히(도) 물면 닫힐 때 돌아간다
const ASKEW_MAX: f64 = 45.0;
/// 가운데에서 이보다(m) 먼 끝은 `--grip` 으로 시킬 때만: 무른 튜브를 75 mm 떨어진 끝에서 물었더니 빠졌다(실물 2026-12-23)
const OFF_MAX: f64 = 0.03;
/// 토막 하나에서 검사할 계획 수(하나에 약 1 ms)
const SLICE_PLANS: usize = 60;
const OFF_PER_S: f64 = 10.0;
/// 모든 계획이 막혔을 때 물리에서 해 볼 계획 수
const PHYSICS_PLANS: usize = 6;

/// 길쭉한 물체를 얼마나 비스듬히(닫는 축과 짧은 쪽 사이 각, 도), 가운데에서 얼마나 떨어져(긴 쪽으로, m) 쥐는가
pub(crate) fn askew(cand: &Value, o: &Obj) -> (f64, f64) {
    let v = |k: &str| cand[k].as_array().and_then(|a| Some([a.first()?.as_f64()?, a.get(1)?.as_f64()?]));
    let (Some(u), Some(tip)) = (v("close_dir"), v("tip_mm")) else { return (0.0, 0.0) };
    let (s, c) = if o.len >= o.wid { o.yaw.sin_cos() } else { (o.yaw + std::f64::consts::FRAC_PI_2).sin_cos() };
    // 폭과 길이가 비슷하면 어느 쪽이든 짧은 쪽
    let slim = 1.0 - o.len.min(o.wid) / o.len.max(o.wid).max(1e-6);
    let along = (u[0] * c + u[1] * s).abs() / u[0].hypot(u[1]).max(1e-9);
    (along.min(1.0).asin().to_degrees() * slim, ((tip[0] / 1e3 - o.c[0]) * c + (tip[1] / 1e3 - o.c[1]) * s).abs() * slim)
}

/// 닫을 때 물체가 고정 턱 쪽으로 밀리는 만큼을 되돌리는 옮김(m, 책상 위 방향): 닫는 축 × 턱 여유
pub(crate) fn slide(cand: &Value) -> Option<V3> {
    let u = cand["close_dir"].as_array().filter(|a| a.len() == 3)?;
    let m = cand["margin_mm"].as_f64()? / 1e3;
    Some([u[0].as_f64()? * m, u[1].as_f64()? * m, 0.0])
}

/// 경유점 목록 → 스윕 경로(모델 관절각)와 구간 이름
/// rest_near: 쉬는 집게 옆 지도 물체(검사 장면 번호): 쉬는 자세를 떠나는 첫 구간과 돌아오는 끝 구간에서만 뺀다.
/// 쉬는 턱은 책상에 얹혀 있어 그 옆 상자(지도 오차만큼 큼)를 늘 스친다; 이 두 구간은 언제나 같은 길이다
pub(crate) fn sweep_path(robot: &Robot, w: &[Way], rest_near: i32) -> (pp::Path6, Vec<String>) {
    let mut p = pp::Path6 { q: w.iter().map(|x| model_q(robot, &x.1)).collect(), ..Default::default() };
    let mut phase = 0u8;
    let mut names = vec![];
    for k in 1..w.len() {
        if w[k].0 == "close" {
            phase = 1;
        }
        let (mut skip, mut pad, carry) = segment(w[k].0, phase);
        // 쉬는 자세의 집게 턱은 책상에 얹혀 있다: 거기서 떠나는 첫 구간 · 거기로 가는 구간
        if k == 1 || w[k].0 == "rest" {
            pad = PAD_DESK;
            if (w[k - 1].0 == "start" && w[k].0 == "up") || w[k].0 == "rest" {
                skip[1] = rest_near;
            }
        }
        if w[k].0 == "open" {
            phase = 2;
        }
        p.skip.push(skip);
        p.pad_desk.push(pad);
        p.carry.push(carry);
        names.push(format!("{} → {}", w[k - 1].0, w[k].0));
    }
    (p, names)
}

/// 옮기기 한 번의 상태와 동작을 폴더에 남긴다(학습 데이터): 물체마다 지도가 준 메시(팔 틀, m)와 자리, 시작 관절, 목표, 시각을 단 경유점.
/// 한 일의 결과는 같은 폴더의 result.json
fn record(dir: &Path, start: &[f64; 6], objs: &[Obj], o: &Obj, to: [f64; 2], turn: f64, w: &[Way]) {
    let mesh = |b: &Obj| -> Value {
        let (f, t) = (format!("O{}.ply", b.id), solid::faces(b));
        let ok = !t.is_empty() && std::fs::write(dir.join(&f), solid::ply(&t)).is_ok();
        json!({"id": b.id, "name": b.name, "mesh": ok.then_some(f), "shape_from": if b.tris.is_empty() { "points" } else { "mesh" }, "center_m": b.c, "photos": b.n_obs})
    };
    let v = json!({"format": "pam-move-1", "unix": crate::source::now(), "frame": "arm base, m; desk top at desk_z", "desk_z": kin::DESK_Z,
        "objects": objs.iter().map(mesh).collect::<Vec<_>>(), "start_ticks": start, "target": o.id, "goal_m": to, "goal_turn_deg": turn,
        "waypoints": timed(start, w).iter().zip(w).map(|((t, q), x)| json!({"name": x.0, "t": t, "ticks": q})).collect::<Vec<_>>()});
    let _ = std::fs::write(dir.join("state.json"), v.to_string());
}

/// 한 번 옮기기가 끝나고 팔이 할 일
#[derive(Clone, Copy, Default)]
struct After {
    /// 다음 작업이 있음: 놓고 곧게 물러난 자리에서 토크를 켠 채 바로 다음으로
    stay: bool,
    /// 빈 곳을 쥐면 다시 해 볼 것임: 쉬러 가지 않고 집으려던 자리를 바라본 채 선다(답에 "looking")
    again: bool,
    /// `rl bench --move`: 계획만 하고 답에 길("ways")을 싣는다. 거절해도 가장 덜 부딪히는 것을
    ways: bool,
}

/// 쉬는 자세에서 지도 mem 의 물체 id 를 to(m) 로 옮기는 계획: 거절하면 까닭, 그리고 (거절했어도) 가장 나은 길
pub(crate) fn try_plan(mem: &Path, id: u64, to: [f64; 2], robot_xml: &Path) -> (Option<String>, Option<Vec<Way>>) {
    let s = |x: f64| format!("{:.1}", x * 1e3);
    // 듣는 팔이 없는 주소: 쉬는 자세에서 시작한다
    let v: Vec<String> = ["move", &format!("O{id}"), "--to", &s(to[0]), &s(to[1]), "--mem", &mem.to_string_lossy(), "--arm", "127.0.0.1:1"].map(String::from).into();
    let (why, r) = match job(&v, robot_xml, Path::new("."), After { ways: true, ..Default::default() }, &mut vec![], false, 0) {
        Ok(r) => (None, r),
        Err(e) => (Some(e["why"].as_str().unwrap_or("").to_string()), e),
    };
    let name = |n: &str| ["up", "hover", "pre", "down", "close", "hold", "lift", "above", "lower", "open", "back"].into_iter().find(|x| *x == n).unwrap_or("go");
    let ways = r["ways"].as_array().map(|a| a.iter().map(|w| (name(w[0].as_str().unwrap_or("")), std::array::from_fn(|k| w[1][k].as_f64().unwrap_or(0.0)))).collect());
    (why, ways)
}

/// 이 명령이 옮긴 물체. 지도는 놓은 장면을 2–4 초 뒤에 싣는다: 그 전에는 놓은 자리의 이것으로 계획한다(기다리지 않게)
struct Put {
    /// 옮기기 전 · 놓은 자리(놓은 방향)
    was: Obj,
    now: Obj,
    /// 놓은 시각
    t: f64,
    /// 그 자리를 바라보는 자세: 물러난 자리에서 쉬러 가는 길(놓을 때 함께 검사함)의 첫 경유점
    look: [f64; 6],
}

/// 지도의 물체들, 놓은 뒤 지도가 아직 다시 보지 못한 것은 놓은 자리로
fn with_puts(mut objs: Vec<Obj>, puts: &[Put]) -> Vec<Obj> {
    for p in puts {
        if !objs.iter().any(|o| o.id == p.now.id && o.last_seen > p.t) {
            objs.retain(|o| o.id != p.now.id);
            objs.push(p.now.clone());
        }
    }
    objs
}

/// via_hover: HOVER 를 거쳐 감(바로 가는 길이 모두 막혔을 때)
/// level: LEVELS 의 몇째로 검사하나(0 부터, 모두 막히면 다음)
fn job(v: &[String], robot_xml: &Path, dir: &Path, after: After, puts: &mut Vec<Put>, via_hover: bool, level: usize) -> Result<Value, Value> {
    let (pad, middle) = LEVELS[level];
    let t0 = Instant::now();
    let mut laps = Laps { t: t0, ms: Default::default() };
    let opt = |k: &str| v.iter().position(|a| a == k).map(|i| i + 1);
    let usage = |e: String| fail("find", e, USAGE);
    check_args(v, &["--to", "--yaw", "--grip", "--mem", "--arm", "--tries"], &["--go"]).map_err(usage)?;
    let num = |i: usize| v.get(i).and_then(|x| x.parse::<f64>().ok()).map(|x| x / 1e3);
    let to = opt("--to").and_then(|i| Some([num(i)?, num(i + 1)?])).ok_or_else(|| usage("--to <x mm> <y mm> is missing".into()))?;
    let grip = opt("--grip").and_then(|i| Some([num(i)?, num(i + 1)?]));
    if grip.is_none() && opt("--grip").is_some() {
        return Err(usage("--grip <x mm> <y mm>: a place on the object".into()));
    }
    let yaw = opt("--yaw").map(|i| v.get(i).and_then(|x| x.parse::<f64>().ok()).filter(|x| x.is_finite()));
    if yaw == Some(None) {
        return Err(usage("--yaw <degrees>".into()));
    }
    let what: Vec<&str> = v[1..].iter().take_while(|a| !a.starts_with("--")).map(String::as_str).collect();
    let mem = opt("--mem").and_then(|i| v.get(i)).map_or_else(|| PathBuf::from("data/memory/desk"), PathBuf::from);
    let go = v.iter().any(|a| a == "--go");
    let objs = with_puts(live(&mem).map_err(|e| fail("find", e, "start the live map (pam-arm live) or give --mem <folder>"))?, puts);
    let o = find(&objs, &what).map_err(usage)?;
    let from = [o.c[0], o.c[1]];
    let arm = ArmAddr::from_args(v, crate::source::REAL_ARM).map_err(usage)?;
    let mut robot = kin::load(robot_xml).map_err(usage)?;
    robot.limits[4] = kin::ROLL;
    robot.apply_calib(&crate::calib::default_path()).map_err(usage)?;
    let robot = robot.in_model();
    // 계획만 할 때 서보 서버가 없으면 쉬는 자세에서 시작하는 것으로 본다
    let (start, start_from) = match arm.state() {
        Ok(s) => (s, "arm".to_string()),
        Err(e) if !go => (REST, format!("rest (servo server not reached: {e})")),
        Err(e) => return Err(fail("find", e, "start the servo server: pam-arm servo <port>")),
    };
    // 집으러 가며 집게를 벌린다: 든 물체가 있으면 떨어진다
    if go && crate::rl::in_jaws(&arm).map_err(usage)? {
        return Err(fail("find", HOLDS, "pam-arm rl back after a pick, or put the object down"));
    }
    laps.lap("load");

    let (me, others, skipped) = scene(o, &objs, pad).ok_or_else(|| fail("find", format!("O{} {} has no shape on the map yet", o.id, o.name), "let the camera see it from more places (pam-arm sweep --go), then retry"))?;
    let q_hover = model_q(&robot, &HOVER);
    laps.lap("scene");
    let cache = PathBuf::from("data/cache");
    let (jm, fresh) = crate::drive::jaw_cached(robot_xml, &crate::calib::default_path(), &cache).map_err(|e| fail("plan", e, "check the robot model (kin/so101)"))?;
    laps.lap(if fresh { "jaw_measured" } else { "jaw_cache" });

    // 후보: drive grasps 와 같은 모델(관절 영점 보정 없음) · 같은 씨앗(장면 q = 책상 위 자세)
    let near = |m: &MeshObj| grip.is_none_or(|g| (m.center[0] - g[0]).hypot(m.center[1] - g[1]) < GRIP_NEAR + 0.02);
    // 먼저 가운데 토막만(대개 여기서 끝난다), 막히면 모든 토막
    let mut cuts = solid::slices(o, &me);
    if grip.is_none() && middle {
        cuts = cuts.split_off(cuts.len() / 2);
        cuts.truncate(1);
    }
    let got: Vec<_> = cuts.par_iter().filter(|m| near(m)).map(|m| crate::drive::grasps_of(m, &robot, &jm, &q_hover, N_CAND, &TILTS)).collect();
    let mut rejected: std::collections::BTreeMap<String, usize> = Default::default();
    got.iter().flat_map(|g| &g.1).for_each(|(w, n)| *rejected.entry(w.clone()).or_default() += n);
    let all: Vec<Value> = got.into_iter().enumerate().flat_map(|(k, g)| g.0.into_iter().map(move |mut c| { c["slice"] = json!(k); c })).collect();
    let unreached = all.len();
    let cands: Vec<Value> = all.into_iter().filter(|c| c["pre"]["q_deg"].is_array() && c["q_deg"].is_array()).collect();
    let unreached = unreached - cands.len();
    laps.lap("candidates");
    let ncpu = std::thread::available_parallelism().map_or(4, |n| n.get());
    // 놓을 방향을 정해 주면 그리로 덜 도는 쪽만(긴 변은 앞뒤가 같다): 손목 카메라의 선이 손목을 따라 감긴다.
    // 정수 도: 회전마다 놓을 자리를 한 번만 검사한다
    let turns: Vec<f64> = yaw.flatten().map_or(TURNS.to_vec(), |y| vec![short_turn(y - o.yaw.to_degrees())]);
    let jobs: Vec<(&Value, f64)> = cands.iter().flat_map(|c| turns.iter().map(move |&t| (c, t))).collect();
    let got = many(&jobs, ncpu, |_, (c, turn)| ways(&robot, c, from, to, *turn));
    let mut plans: Vec<(f64, Value, Vec<Way>)> = vec![];
    for ((c, turn), w) in jobs.iter().zip(got) {
        if let Some(w) = w {
            let t = effort(&HOVER, &w);
            let (askew, mut off) = askew(c, o);
            if askew > ASKEW_MAX || (grip.is_none() && off > OFF_MAX) {
                continue;
            }
            if let (Some(g), Some(tip)) = (grip, c["tip_mm"].as_array()) {
                // 집을 자리를 정해 주면 그 둘레만(GRIP_NEAR), 가까울수록 좋게
                off = (tip[0].as_f64().unwrap_or(f64::NAN) / 1e3 - g[0]).hypot(tip[1].as_f64().unwrap_or(f64::NAN) / 1e3 - g[1]);
                if !(off < GRIP_NEAR) {
                    continue;
                }
            }
            plans.push((t + turn.abs() / 30.0 + askew / ASKEW_PER_S + off * 1e3 / OFF_PER_S, json!({"id": c["id"], "kind": c["kind"], "tilt_deg": c["tilt_deg"], "turn_deg": turn, "slice": c["slice"], "askew_deg": askew.round(), "off_center_mm": (off * 1e3).round(), "close_dir": c["close_dir"], "margin_mm": c["margin_mm"]}), w));
        }
    }
    if plans.is_empty() {
        return Err(fail("plan", format!(
                "no grasp reaches both places ({} candidates, {unreached} out of reach, rejected: {}): O{} is {:.0} × {:.0} mm, {:.0} mm from the arm",
                cands.len(),
                if rejected.is_empty() { "none".into() } else { rejected.iter().take(4).map(|(w, n)| format!("{w} ×{n}")).collect::<Vec<_>>().join(", ") },
                o.id,
                o.len * 1e3,
                o.wid * 1e3,
                (from[0] - 0.0388).hypot(from[1]) * 1e3
            ), "another --to, or let the camera see the object from more places (pam-arm sweep --go)"));
    }
    plans.sort_by(|a, b| a.0.total_cmp(&b.0));
    // 토막마다 좋은 것부터 SLICE_PLANS 개: 가운데가 막혔을 때 끝의 것이 검사에 남게
    let mut left = std::collections::HashMap::new();
    plans.retain(|p| { let n = left.entry(p.1["slice"].as_u64()).or_insert(SLICE_PLANS); *n -= (*n > 0) as usize; *n > 0 });
    laps.lap("ways");

    // 검사 장면: 0 = 대상(지금 자리), 1 = 놓인 대상(회전마다 옮김), 2.. = 둘레 물체
    let model = pp::model_file(robot_xml, &cache).map_err(|e| fail("plan", e, "check the robot model (kin/so101)"))?;
    let mut pl = pp::Planner::open(&model, ncpu, kin::DESK_Z).map_err(|e| fail("plan", e, "rebuild pam-arm"))?;
    let (c0, tp) = crate::phys::hull_pieces(&me);
    let bad = |e: String| fail("plan", e, "check the memory objects");
    pl.add(&format!("O{} {}", o.id, o.name), &tp, c0, 0.0).map_err(bad)?;
    pl.add(&format!("O{} {} (placed)", o.id, o.name), &tp, c0, 0.0).map_err(bad)?;
    // 쉬는 집게 끝에서 가장자리가 REST_NEAR 안인 물체 하나(가장 가까운 것, 옮길 대상 = 0 도 포함: 쉬는 집게 옆 물체를 옮길 때)
    let rest_tip = robot.tcp(&model_q(&robot, &REST)).p;
    let rest_near = std::iter::once((0, o))
        .chain(others.iter().enumerate().map(|(k, b)| (k as i32 + 2, b.0)))
        .map(|(k, b)| (k, (b.c[0] - rest_tip[0]).hypot(b.c[1] - rest_tip[1]) - b.len.max(b.wid) / 2.0))
        .filter(|x| x.1 < REST_NEAR)
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map_or(-1, |x| x.0);
    for (b, p) in &others {
        pl.add(&format!("O{} {}", b.id, b.name), p, [0.0; 3], 0.0).map_err(bad)?;
    }
    let placed = |turn: f64| -> V3 {
        let (s, c) = turn.to_radians().sin_cos();
        let d = [c0[0] - from[0], c0[1] - from[1]];
        [to[0] + c * d[0] - s * d[1], to[1] + s * d[0] + c * d[1], c0[2]]
    };
    laps.lap("planner");
    // 시작 자세에서 책상 위 자세를 거쳐 잡으러 가는 길
    // 앞 작업을 마치고 놓은 자리에서 물러나 있거나 위에서 바라보던 자세면 HOVER 로 돌아가지 않고 바로 간다(길은 똑같이 검사)
    let z = |t: &[f64; 6]| robot.tcp(&model_q(&robot, t)).p[2];
    let direct = !via_hover && z(&start) > kin::DESK_Z + LIFT / 1e3;
    let full = |w: &[Way]| -> Vec<Way> {
        if direct {
            return w.to_vec();
        }
        let mut p = match (resting(&start), via_hover) {
            (true, false) => vec![("up", up_from(&start))],
            (true, true) => vec![("up", up_from(&start)), ("hover", HOVER)],
            (false, _) => vec![("hover", HOVER)],
        };
        // 가는 동안 집게는 잡을 때의 벌림 그대로(도중에 조금이라도 닫으면 집게 실행기가 집기로 본다).
        // 다만 쉬는 자세에서 올라가는 동안은 쉴 때 벌림 그대로: 책상에 붙은 턱을 그 자리에서 벌리면 옆 물체를 친다(벌리기만 하므로 집기로 보이지 않음)
        p.iter_mut().for_each(|x| x.1[5] = w[0].1[5]);
        if p[0].0 == "up" {
            p[0].1[5] = start[5].min(w[0].1[5]);
        }
        p.extend_from_slice(w);
        p
    };
    // 놓고 물러난 자세에서 손목을 돌리지 않고 볼 자세(없으면 HOVER 둘레). 집게는 깊이를 가리지 않게 벌린다
    let things: Vec<crate::rl::Thing> = others.iter().map(|b| crate::rl::thing(b.0)).collect();
    let looks: Vec<[f64; 6]> = plans
        .par_iter()
        .map(|p| {
            let put = o.moved(to, p.1["turn_deg"].as_f64().unwrap_or(0.0).to_radians());
            let mut q = crate::look::from_here(&robot, &p.2.last().unwrap().1, &put, &things).unwrap_or_else(|| look_at(&robot, to, o.len.max(o.wid) / 2.0));
            q[5] = GRIP_CLEAR;
            q
        })
        .collect();
    laps.lap("look");
    let paths: Vec<(pp::Path6, Vec<String>)> = plans
        .iter()
        .zip(&looks)
        .map(|(p, look)| {
            let mut f = vec![("start", start)];
            f.extend(full(&p.2));
            f.extend(after_ways(*look));
            sweep_path(&robot, &f, rest_near)
        })
        .collect();
    // 길 전체: 놓인 대상의 자리가 회전마다 달라 회전끼리 묶어 쓴다
    let mut res: Vec<Option<pp::Sweep>> = vec![None; plans.len()];
    let mut place_ok = std::collections::HashMap::new();
    for turn in turns {
        let idx: Vec<usize> = (0..plans.len()).filter(|&i| plans[i].1["turn_deg"].as_f64() == Some(turn)).collect();
        if idx.is_empty() {
            continue;
        }
        // 놓을 자리: 대상의 옛 자리는 비우고 본다(처음 자리에서 이미 겹친 물체는 pp 가 뺀다)
        pl.set_pose(0, [10.0, 10.0, 0.0], 0.0);
        pl.set_pose(1, c0, 0.0);
        let blk = pl.place_blocked(1, placed(turn), turn.to_radians());
        place_ok.insert(turn as i64, blk.map(|b| pl.name(b)));
        pl.set_pose(0, c0, 0.0);
        pl.set_pose(1, placed(turn), turn.to_radians());
        let ps: Vec<pp::Path6> = idx.iter().map(|&i| paths[i].0.clone()).collect();
        for (i, r) in idx.iter().zip(pl.sweep(&ps)) {
            res[*i] = Some(r);
        }
    }
    laps.lap("sweep");
    // 자리 오차: 대상을 ±JITTER 옮겨 내리기까지 다시(그 뒤는 대상을 쥔 채라 뺀다), 닫는 축으로 옮긴 만큼이 턱 여유 안인가
    let pass: Vec<usize> = (0..plans.len()).filter(|&i| res[i].as_ref().is_some_and(|r| r.ok) && place_ok[&(plans[i].1["turn_deg"].as_f64().unwrap_or(0.0) as i64)].is_none()).collect();
    let shake = [[JITTER, 0.0], [-JITTER, 0.0], [0.0, JITTER], [0.0, -JITTER]];
    let mut shaken = vec![0usize; plans.len()];
    if !pass.is_empty() {
        let approach: Vec<pp::Path6> = pass
            .iter()
            .map(|&i| {
                let (p, names) = &paths[i];
                let n = names.iter().position(|s| s.ends_with("→ down")).map_or(p.q.len(), |k| k + 2);
                pp::Path6 { q: p.q[..n].to_vec(), skip: p.skip[..n - 1].to_vec(), pad_desk: p.pad_desk[..n - 1].to_vec(), carry: p.carry[..n - 1].to_vec(), margin: p.margin }
            })
            .collect();
        for d in shake {
            pl.set_pose(0, [c0[0] + d[0], c0[1] + d[1], c0[2]], 0.0);
            for (&i, r) in pass.iter().zip(pl.sweep(&approach)) {
                let u = &plans[i].1["close_dir"];
                let along = (d[0] * u[0].as_f64().unwrap_or(0.0) + d[1] * u[1].as_f64().unwrap_or(0.0)).abs();
                if r.ok && along * 1e3 < plans[i].1["margin_mm"].as_f64().unwrap_or(0.0) {
                    shaken[i] += 1;
                }
            }
        }
        pl.set_pose(0, c0, 0.0);
    }
    laps.lap("shake");
    // 모두 검사했으니 통과한 것 중 가장 좋은 것(plans 는 좋은 차례)
    let chosen = pass.iter().copied().find(|&i| shaken[i] >= 3);
    let mut physics = None;
    let chosen = chosen.or_else(|| {
        // 끝까지 모두 막혔으면 막히기 전까지 가장 멀리 간 것들을 물리에서 해 본다: 지도의 물체는 실제보다 크고 서로 겹쳐,
        // 닿는다고 나와도 아무것도 밀지 않고 되는 길이 있다
        if !via_hover || level + 1 < LEVELS.len() {
            return None;
        }
        let far = |i: usize| res[i].as_ref().map_or(-1, |r| if r.ok { i32::MAX } else { r.segment });
        let mut by: Vec<usize> = (0..plans.len()).collect();
        by.sort_by_key(|&i| std::cmp::Reverse(far(i)));
        let mut few: Vec<usize> = vec![];
        for i in by {
            // 비슷한 손 자세는 하나만
            let near = |j: usize| (0..5).all(|a| (1..8).step_by(5).all(|n| (plans[i].2[n].1[a] - plans[j].2[n].1[a]).abs() < 90.0));
            if few.len() < PHYSICS_PLANS && !few.iter().any(|&j| near(j)) {
                few.push(i);
            }
        }
        let ways: Vec<Vec<Way>> = few.iter().map(|&i| full(&plans[i].2)).collect();
        match crate::trial::first_that_carries(&ways, &objs, o.id, &start, to, robot_xml) {
            Ok(k) => {
                physics = Some("moved without pushing anything else in at least 3 of 4 tries".to_string());
                Some(few[k])
            }
            Err(e) => {
                physics = Some(format!("the best {} plans fail there too: {e}", few.len()));
                None
            }
        }
    });
    laps.lap("physics");
    let Some(i) = chosen else {
        if !via_hover {
            return job(v, robot_xml, dir, after, puts, true, level);
        }
        if level + 1 < LEVELS.len() {
            return job(v, robot_xml, dir, after, puts, false, level + 1);
        }
        // 앞 계획부터 처음 걸린 까닭
        let why = (0..plans.len())
            .find_map(|i| {
                let r = res[i].as_ref()?;
                if !r.ok {
                    let seg = paths[i].1.get(r.segment.max(0) as usize).cloned().unwrap_or_default();
                    return Some(format!("{} hits {} on {seg} ({:.1} mm)", r.arm_part, pl.name(r.who), r.min_clearance * 1e3));
                }
                let turn = plans[i].1["turn_deg"].as_f64().unwrap_or(0.0);
                if let Some(Some(b)) = place_ok.get(&(turn as i64)) {
                    return Some(format!("the object set down at the goal (turned {turn:.0}°) overlaps {b}"));
                }
                Some(format!("clear at the mapped place but only {} of 4 times with the object {:.0} mm off", shaken[i], JITTER * 1e3))
            })
            .unwrap_or_default();
        let mut e = fail("plan", format!("none of {} plans passed the collision check: {why}", plans.len()), "another --to, or look at the object again so that its place on the map is better");
        laps.lap("why");
        e["plan_ms"] = json!((t0.elapsed().as_secs_f64() * 1e4).round() / 10.0);
        e["stages_ms"] = Value::Object(laps.ms);
        e["physics"] = json!(physics);
        if after.ways {
            // 놓을 자리가 빈 것 가운데 가장 덜 부딪히는 것
            let bad = |i: usize| place_ok.get(&(plans[i].1["turn_deg"].as_f64().unwrap_or(0.0) as i64)).is_some_and(Option::is_some);
            let room = |i: usize| res[i].as_ref().map_or(f64::MIN, |r| if r.ok { 0.0 } else { r.min_clearance.min(0.0) - 1e-6 }) - if bad(i) { 1.0 } else { 0.0 };
            if let Some(i) = (0..plans.len()).max_by(|&a, &b| room(a).total_cmp(&room(b)).then(b.cmp(&a))) {
                e["ways"] = json!(full(&plans[i].2));
            }
        }
        return Err(e);
    };
    let (_, grasp, w) = &plans[i];
    let look = looks[i];
    let r = res[i].as_ref().unwrap();
    let mut grasp = grasp.clone();
    for k in ["close_dir", "margin_mm", "slice"] {
        grasp.as_object_mut().unwrap().remove(k);
    }
    let plan_ms = (t0.elapsed().as_secs_f64() * 1e4).round() / 10.0;
    let total = timed(&start, &{
        let mut f = full(w);
        f.extend(after_ways(look));
        f
    })
    .last()
    .map_or(0.0, |x| x.0);
    let mut out = json!({"ok": true, "object": format!("O{} {}", o.id, o.name), "shape_from": if o.tris.is_empty() { "points" } else { "mesh" }, "from_mm": from.map(|x| (x * 1e3).round()), "to_mm": to.map(|x| (x * 1e3).round()), "grasp": grasp,
        "clearance_mm": (r.min_clearance * 1e4).round() / 10.0, "closest": format!("{} / {} on {}", r.arm_part, pl.name(r.who), paths[i].1.get(r.segment.max(0) as usize).map_or("", |s| s.as_str())), "shaken_ok": format!("{}/4 (geometric)", shaken[i]), "plans_checked": plans.len(), "start_touching": r.start_overlap, "ignored_neighbours": skipped, "room_mm": pad * 1e3,
        "start": start_from, "motion_s": (total * 10.0).round() / 10.0, "plan_s": (plan_ms / 100.0).round() / 10.0, "plan_ms": plan_ms, "stages_ms": Value::Object(laps.ms)});
    if let Some(p) = physics {
        out["physics"] = json!(p);
    }
    if after.ways {
        out["ways"] = json!(full(w));
    }
    if !go {
        out["note"] = json!("planned only; add --go to move the real arm");
        return Ok(out);
    }

    let held = || -> Result<(bool, f64, f64), String> {
        let load = crate::source::StateReader::connect(&arm.state).and_then(|mut r| r.state_load()).map_err(|e| e.to_string())?.1.unwrap_or(0.0);
        let g = arm.state()?[5];
        Ok((load >= HOLD_LOAD || g > crate::held::grip_empty_tick() + kin::GRIP_HELD_MARGIN, g, load))
    };
    let stop = |s: &str, e: String| fail(s, e, "the arm stands where it stopped with torque on; look at the photo, then pam-arm rest");
    let k = |n: &str| w.iter().position(|x| x.0 == n).unwrap();
    let f = full(w);
    record(dir, &start, &objs, o, to, plans[i].1["turn_deg"].as_f64().unwrap_or(0.0), &f);
    let act = send_from(&arm, &start, &f[..f.len() - w.len() + k("down") + 1], false, None).map_err(|e| stop("approach", e))?;
    // 처짐을 바로잡은 명령을 닫고 머무는 동안에도 그대로 건다(원래 명령으로 돌아가면 다시 처진다)
    let (down, sag_down) = unsag(&arm, &w[k("down")].1, &act).map_err(|e| stop("approach", e))?;
    let held_at = |n: &'static str, x: &[f64; 6]| -> Way { (n, [x[0], x[1], x[2], x[3], x[4], w[k(n)].1[5]]) };
    let at = send_from(&arm, &sag_down[1], &[held_at("close", &down), held_at("hold", &down)], false, Some(o.id)).map_err(|e| stop("grasp", e))?;
    let (ok, g0, load) = held().map_err(|e| stop("grasp", e))?;
    // 놓침(빈 곳을 쥠 · 들다 미끄러짐): 벌리고 물러나, 더 해 볼 수 있으면 그 자리를 바라보고 아니면 쉬러 간다
    let missed = |at: &str, why: String| -> Value {
        let mut open = w[k(at)].1;
        open[5] = w[k("pre")].1[5];
        let pre = w[k("pre")].1;
        // 볼 자세까지의 길은 계획에 없었다: 지도의 물체들과 견주어 본다. 막히면 보지 않고 쉬러 간다
        let see = after.again.then(|| {
            // 밀렸을 수 있으니 둘레까지 보이게
            let q = crate::look::from_here(&robot, &pre, o, &things).unwrap_or_else(|| look_at(&robot, from, o.len.max(o.wid) / 2.0 + 0.02));
            crate::rl::Check::new(&robot, robot_xml, &objs).ok().and_then(|mut c| look_ways(&robot, &mut c, &pre, q))
        }).flatten();
        let again = see.is_some();
        let b: Vec<Way> = [("open", open), ("pre", pre)].into_iter().chain(see.into_iter().flatten()).collect();
        if let Err(e) = send(&arm, &b, false, None).and_then(|_| if again { Ok(()) } else { rest_arm(v).map(drop) }) {
            return stop("home", e);
        }
        if again {
            let mut e = fail("grasp", why, "");
            e["looking"] = json!({"id": o.id, "name": o.name, "from": from, "since": crate::source::now() - LOOK_SEEN});
            return e;
        }
        fail("grasp", format!("{why}; the arm is back at rest"), "let the camera see the object again (its place on the map may be off), then retry")
    };
    if !ok {
        return Err(missed("down", format!("the jaws closed on nothing (tick {g0:.0}, load {load:.0})")));
    }
    let at = send_from(&arm, &at, &w[k("lift")..=k("lift")], false, Some(o.id)).map_err(|e| stop("carry", e))?;
    // 든 뒤 집게가 빈손 닫힘까지 닫혔으면 미끄러져 놓친 것. 조금 더 닫힌 것은 무른 물체가 눌린 것(튜브: 1358 → 1349 로 쥔 채 들림, 손목 사진)
    let g1 = arm.state().map_err(|e| stop("carry", e))?[5];
    if g1 < g0 - 8.0 && g1 <= crate::held::grip_empty_tick() + crate::held::DROP_OVER_EMPTY {
        return Err(missed("lift", format!("the object slipped while lifting (gripper tick {g0:.0} → {g1:.0})")));
    }
    // 놓을 때는 처짐을 바로잡지 않는다: 물체가 책상에 닿아 있어 나아지지 않았다(실물: 6 → 6, 8 → 11 mm)
    let at = send_from(&arm, &at, &w[k("above")..], false, Some(o.id)).map_err(|e| stop("carry", e))?;
    out["put_down_unix"] = json!(crate::source::now());
    let turn = plans[i].1["turn_deg"].as_f64().unwrap_or(0.0);
    puts.push(Put { was: o.clone(), now: o.moved(to, turn.to_radians()), t: crate::source::now(), look });
    // 새 자리를 바라보며 머문 뒤 쉬러 감. 다음 작업이 있으면 물러난 그 자리에서 바로 이어 간다
    if !after.stay {
        send_from(&arm, &at, &after_ways(look), true, None).map_err(|e| stop("home", e))?;
    }
    out["held"] = json!({"tick": g0, "load": load});
    let tip = |t: &[f64; 6]| robot.tcp(&model_q(&robot, t)).p;
    out["tip_off_mm"] = json!(sag_down.map(|a| (kin::norm(kin::sub(tip(&a), tip(&w[k("down")].1))) * 1e4).round() / 10.0));
    out["total_s"] = json!((t0.elapsed().as_secs_f64() * 10.0).round() / 10.0);
    Ok(out)
}

/// `move A --to … --then B --to … --go` → 작업마다 인자(move 부터). --go · --mem · --arm · --tries 는 어디에 있든 모두에
fn tasks(v: &[String]) -> Vec<Vec<String>> {
    let (mut shared, mut parts) = (vec![], vec![vec![]]);
    let mut i = 1;
    while i < v.len() {
        match v[i].as_str() {
            "--then" => parts.push(vec![]),
            "--go" => shared.push(v[i].clone()),
            "--mem" | "--arm" | "--tries" => {
                shared.extend(v[i..(i + 2).min(v.len())].iter().cloned());
                i += 1;
            }
            _ => parts.last_mut().unwrap().push(v[i].clone()),
        }
        i += 1;
    }
    parts.into_iter().map(|p| std::iter::once("move".to_string()).chain(p).chain(shared.iter().cloned()).collect()).collect()
}

/// 놓친 물체를 다시 본 지도에서 찾음: 같은 번호, 없으면 같은 이름 가운데 가장 가까운 것(AGAIN_NEAR 안). 바라본 뒤 처리한 장면을 기다린다
fn seen_again(mem: &Path, look: &Value) -> Option<Obj> {
    const AGAIN_NEAR: f64 = 0.10;
    let (id, name, since) = (look["id"].as_u64()?, look["name"].as_str()?, look["since"].as_f64()?);
    let at = [look["from"][0].as_f64()?, look["from"][1].as_f64()?];
    let t0 = Instant::now();
    loop {
        let objs = live(mem).unwrap_or_default();
        let d = |o: &Obj| (o.c[0] - at[0]).hypot(o.c[1] - at[1]);
        let late = t0.elapsed().as_secs_f64() > FRESH_WAIT;
        let o = objs.into_iter().filter(|o| d(o) < AGAIN_NEAR && (o.id == id || o.name == name) && (o.last_seen >= since || late)).min_by(|a, b| (a.id != id).cmp(&(b.id != id)).then(d(a).total_cmp(&d(b))));
        if o.is_some() || late {
            return o;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// 여러 작업에서 번호로 준 물체들: 번호 → 마지막으로 안 (지금 번호, 이름, 자리). 지도는 한 물건을 둘로 기억하다 합치기도 하므로
/// (실물: 작업 도중 테이프 O17 이 O9 로) 처음에 준 번호가 사라져도 그 자리의 물체로 이어 간다
type Known = std::collections::HashMap<u64, (u64, String, [f64; 2])>;

fn id_word(w: &str) -> Option<u64> {
    w.trim_start_matches(['O', 'o', '#']).parse().ok()
}

/// 번호 `id` 로 준 물체의 지금 번호. 번호가 남아 있으면 그대로, 없으면 알던 자리에서 가장 가까운 것(같은 이름 먼저)
fn now_id(known: &Known, objs: &[Obj], id: u64) -> u64 {
    let Some((cur, name, at)) = known.get(&id) else { return id };
    if objs.iter().any(|o| o.id == *cur) {
        return *cur;
    }
    let d = |o: &Obj| (o.c[0] - at[0]).hypot(o.c[1] - at[1]);
    objs.iter().filter(|o| d(o) < TWIN).min_by(|a, b| (a.name != *name).cmp(&(b.name != *name)).then(d(a).total_cmp(&d(b)))).map_or(id, |o| o.id)
}

pub fn run(v: &[String], robot_xml: PathBuf) -> i32 {
    let t0 = Instant::now();
    if v.iter().any(|a| a == "--help" || a == "-h") {
        println!("{HELP}");
        return 0;
    }
    let opt = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1));
    let tries = opt("--tries").and_then(|x| x.parse::<usize>().ok()).unwrap_or(2).max(1);
    let mem = opt("--mem").map_or_else(|| PathBuf::from("data/memory/desk"), PathBuf::from);
    let go = v.iter().any(|a| a == "--go");
    let list = tasks(v);
    let mut done: Vec<Value> = vec![];
    let mut puts: Vec<Put> = vec![];
    let mut put_of: Vec<Option<usize>> = vec![]; // 작업마다 옮긴 것(puts 번호)
    let mut known: Known = if list.len() > 1 { live(&mem).unwrap_or_default().into_iter().map(|o| (o.id, (o.id, o.name, o.c))).collect() } else { Known::new() };
    let mut raised = false; // 팔이 토크를 켠 채 서 있음
    for (n, task) in list.iter().enumerate() {
        let next = list.get(n + 1);
        let mut task = task.clone();
        // 번호 하나로 준 물체(자리 `x y` 는 두 낱말)
        let given = task.get(1).filter(|_| task.get(2).is_some_and(|a| a.starts_with("--"))).and_then(|w| id_word(w));
        if let Some(id) = given.filter(|_| n > 0 && go) {
            task[1] = format!("O{}", now_id(&known, &with_puts(live(&mem).unwrap_or_default(), &puts), id));
        }
        let mut missed = 0;
        let r = loop {
            let t1 = Instant::now();
            let dir = PathBuf::from("data/real").join(format!("move_{}_{}", (crate::source::now() * 1e3) as u64, std::process::id()));
            if let Err(e) = std::fs::create_dir_all(&dir) {
                break fail("find", format!("{}: {e}", dir.display()), "run it from the repository folder");
            }
            let after = After { stay: go && next.is_some(), again: missed + 1 < tries, ways: false };
            let mut r = job(&task, &robot_xml, &dir, after, &mut puts, false, 0).unwrap_or_else(|e| e);
            // 계획까지의 실패는 계획 시간, 팔을 움직인 뒤의 실패는 걸린 시간
            if r.get("plan_ms").is_none() {
                let s = t1.elapsed().as_secs_f64();
                match r["stage"].as_str() {
                    Some("find" | "plan") => r["plan_ms"] = json!((s * 1e4).round() / 10.0),
                    _ => r["total_s"] = json!((s * 10.0).round() / 10.0),
                }
            }
            r["dir"] = json!(dir);
            let _ = std::fs::write(dir.join("result.json"), r.to_string());
            let look = r["looking"].take();
            if look.is_null() {
                r.as_object_mut().unwrap().remove("looking");
                r["tries"] = json!(missed + 1);
                raised = go && if r["ok"] == true { after.stay } else { raised && matches!(r["stage"].as_str(), Some("find" | "plan")) };
                break r;
            }
            // 놓침: 팔은 그 자리를 바라보고 있다. 다시 본 자리로 한 번 더
            raised = true;
            missed += 1;
            match seen_again(&mem, &look) {
                Some(o) => {
                    let to = task.iter().position(|a| a == "--to").unwrap_or(1);
                    task.splice(1..to, [format!("O{}", o.id)]);
                }
                None => {
                    r.as_object_mut().unwrap().remove("looking");
                    r["tries"] = json!(missed);
                    r["next"] = json!("the object is no longer seen where it was: sweep the desk (or look at it) and try again");
                    break r;
                }
            }
        };
        let ok = r["ok"] == true;
        // 옮긴 물체의 새 자리와 번호
        let put = (ok && go).then(|| puts.len() - 1);
        if let (Some(id), Some(p)) = (given, put.map(|i| &puts[i].now)) {
            known.insert(id, (p.id, p.name.clone(), p.c));
        }
        put_of.push(put);
        done.push(r);
        if !ok && go {
            break;
        }
    }
    // 선 채 끝났으면(다음 작업을 계획하지 못함 · 놓친 물체가 안 보임) 쉬러 간다. 서보가 멈춘 실패는 그대로 둔다
    if raised && done.last().is_some_and(|r| r["ok"] != true) {
        // 계획하지 못한 것이면 앞 작업이 놓은 자리에서 물러나 있다: 그때 검사한 길(그 자리를 바라보고 쉬러 감)로
        let from_put = done.last().is_some_and(|r| r["tries"] == 1 && matches!(r["stage"].as_str(), Some("find" | "plan")));
        let e = match puts.last().filter(|_| from_put) {
            Some(p) => ArmAddr::from_args(v, crate::source::REAL_ARM).and_then(|a| send(&a, &after_ways(p.look), true, None)).err(),
            None => rest_arm(v).err(),
        };
        if let Some(r) = done.last_mut() {
            r["arm"] = json!(e.map_or("back at rest, torque off".into(), |e| format!("could not go to rest: {e}")));
        }
    }
    // 지도에서 확인: 물체마다 마지막으로 놓은 자리
    for (r, i) in done.iter_mut().zip(&put_of) {
        if let Some(i) = i.filter(|&i| !puts[i + 1..].iter().any(|q| q.now.id == puts[i].now.id)) {
            r["map"] = on_map(&mem, &puts[i].was, puts[i].now.c);
            // 집게는 무른 물체를 놓친 것과 눌린 것을 가리지 못한다: 지도가 새 자리에서 못 보면 된 것이 아니다
            if r["map"]["seen_at_goal"] != true {
                r["ok"] = json!(false);
                r["stage"] = json!("check");
                r["why"] = json!("the arm did the whole motion, but the map does not see the object at the goal: it may have slipped out on the way");
                r["next"] = json!("pam-arm sweep --go, then look where the object is");
            }
        }
    }
    let ok = done.len() == list.len() && done.iter().all(|r| r["ok"] == true);
    let r = if list.len() == 1 {
        done.remove(0)
    } else {
        let mut r = json!({"ok": ok, "tasks": done, "of": list.len(), "total_s": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0});
        if !go {
            r["note"] = json!("planned only, each against the map as it is now; add --go to move the real arm");
        }
        r
    };
    println!("{r}");
    !ok as i32
}

/// rest · grip-cal 의 인자: --mem <폴더> · --arm <host:port> 뿐(그 밖의 것이 있으면 움직이지 않음)
fn only_arm(v: &[String]) -> Result<(), String> {
    check_args(v, &["--mem", "--arm"], &[]).and_then(|_| match v.iter().skip(1).filter(|a| !a.starts_with("--")).count() > v.iter().filter(|a| a.starts_with("--")).count() {
        true => Err("unexpected argument".into()),
        false => Ok(()),
    }).map_err(|e| format!("{e}; the arm did not move\n{USAGE}"))
}

/// `pam-arm rest`
pub fn rest(v: &[String]) -> Result<(), String> {
    only_arm(v)?;
    let (p, mut way) = rest_arm(v)?;
    (way["ok"], way["ticks"], way["torque"]) = (json!(true), json!(p), json!("off"));
    println!("{way}");
    Ok(())
}

/// 훑기와 쉬기는 집게를 벌리거나 접는다: 든 물체가 있으면 떨어진다
pub(crate) const HOLDS: &str = "the jaws hold an object: put it down first (pam-arm rl back after a pick)";

/// 다른 명령의 한 단계로 쉬러 가는 길(seq.rs): 관절 s 에서 objs 를 HOME_ROOM 만큼 비켜 가는 길 가운데 가장 빨리 닿는 것, 없으면 가장 멀리 비켜 가는 것. 모든 길이 닿으면 GRAZE 만큼 줄인 물체로 다시 보아,
/// 스치는 길이면 그것을 주고 그래도 닿으면 어느 물체인지 답한다
pub(crate) fn way_home(robot: &Robot, xml: &Path, check: &mut crate::rl::Check, objs: &[Obj], s: &[f64; 6]) -> Result<Vec<Way>, String> {
    let took = |w: &[Way]| timed(s, w).last().map_or(0.0, |k| k.0);
    let mut all = homes(s);
    // 위를 거치지 않고 곧장. 쉬는 자리 옆 물체는 마지막 구간에서만 빼고 본다(sweep_path)
    let rest = home_ways()[2].1;
    for grip in [rest[5], s[5].min(kin::GRIP_EMPTY_TICK)] {
        let end: [f64; 6] = std::array::from_fn(|i| if i < 5 { rest[i] } else { grip });
        let left = (MIN_S / pace() / took(&[("rest", end)])).min(1.0);
        let near = ("near", std::array::from_fn(|i| end[i] + left * (s[i] - end[i])));
        all.push(vec![near, ("rest", end)]);
        // 접고 나서 돌거나, 돌고 나서 접는 것: 가장 느린 어깨가 가는 동안 회전은 남는 시간에 하므로 곧장 가는 것만큼 빠르다
        for f in [0.3, 0.6] {
            for first in [0.0, 1.0] {
                all.push(vec![("near", std::array::from_fn(|i| s[i] + if i == 0 { first * (1.0 - left) } else { f * (1.0 - left) } * (end[i] - s[i]))), near, ("rest", end)]);
            }
        }
    }
    all.sort_by(|a, b| took(a).total_cmp(&took(b)));
    // 사이(mm)는 마지막 구간 앞까지만 잰다: 거기서는 책상과 쉬는 자리로 내려앉는다
    let mut far: Option<(f64, &Vec<Way>)> = None;
    for w in &all {
        let full: Vec<Way> = std::iter::once(("start", *s)).chain(w.iter().copied()).collect();
        let room = check.path(robot, &full[..w.len()], json!({"ok": true}))["clearance_mm"].as_f64().unwrap_or(0.0);
        if far.is_none_or(|f| room > f.0) && check.path(robot, &full, json!({"ok": true}))["ok"] == true {
            far = Some((room, w));
            if room > 1e3 * HOME_ROOM {
                break;
            }
        }
    }
    if let Some((_, w)) = far {
        return Ok(w.clone());
    }
    let (mut w, mut say) = first_clear(robot, check, s, all.clone());
    if say["touches"].is_string() {
        let less: Vec<Obj> = objs.iter().map(|o| shrunk(o, GRAZE)).collect();
        (w, say) = first_clear(robot, &mut crate::rl::Check::new(robot, xml, &less)?, s, all);
    }
    match say["touches"].as_str() {
        Some(why) => Err(format!("every way to rest pushes something: {why}. The arm stays up with the torque on: move that object, or pam-arm rest to go all the same")),
        None => Ok(w),
    }
}

/// 이만큼(m) 파고드는 것까지는 스치는 것으로 친다: 지도의 물체는 실제보다 몇 mm 크다
const GRAZE: f64 = 0.008;
/// 쉬러 가며 물체에서 이만큼(m) 떨어져 간다: 뻗은 팔은 무게로 처져 계획보다 15 mm 쯤 낮게 지난다. 딱 닿지 않는 길로 접던 턱이 방금 놓은 컵을 넘어뜨렸다(가상 팔 8 판에 6 판)
const HOME_ROOM: f64 = 0.015;

/// 옆면과 윗면을 d(m)만큼 안으로 줄인 물체
fn shrunk(o: &Obj, d: f64) -> Obj {
    let k = |half: f64| (1.0 - d / half.max(1e-6)).max(0.05);
    let r = k(0.5 * o.len.min(o.wid));
    let tall = o.top - o.bottom;
    let z = k(tall);
    let at = |p: V3| [o.c[0] + r * (p[0] - o.c[0]), o.c[1] + r * (p[1] - o.c[1]), o.bottom + z * (p[2] - o.bottom)];
    Obj { len: r * o.len, wid: r * o.wid, top: o.bottom + z * tall, outline: o.outline.iter().map(|q| [r * q[0], r * q[1]]).collect(), tris: o.tris.iter().map(|t| t.map(at)).collect(), ..o.clone() }
}

/// 인자의 `--mem <폴더>`, 없으면 늘 쓰는 지도
fn memory(v: &[String]) -> PathBuf {
    v.iter().position(|a| a == "--mem").and_then(|i| v.get(i + 1)).map_or_else(|| PathBuf::from("data/memory/desk"), PathBuf::from)
}

/// 쉬는 자세로 가서 토크를 끔
fn rest_arm(v: &[String]) -> Result<([f64; 6], Value), String> {
    let arm = ArmAddr::from_args(v, crate::source::REAL_ARM)?;
    // 든 채로 쉬러 가면 물체를 받침 앞에 떨어뜨리고 집게가 그 안에 내려앉는다(실물 테이프, 2026-12-24)
    if crate::rl::in_jaws(&arm)? {
        return Err(HOLDS.into());
    }
    let s = arm.state()?;
    // 이미 쉬는 자세 둘레면 위로 돌아가지 않고 바로
    let w = if (0..5).all(|k| (s[k] - REST[k]).abs() < 60.0) { (home_ways()[2..].to_vec(), json!({})) } else { clear_home(&s, &memory(v)) };
    Ok((send_from(&arm, &s, &w.0, true, None)?, w.1))
}

/// 쉬러 가는 길 후보: 늘 가던 길, 바로 위로, 먼저 곧게 든 뒤, 지금 벌림 그대로 가는 것
fn homes(s: &[f64; 6]) -> Vec<Vec<Way>> {
    let with = |p: [f64; 6], roll: f64, grip: f64| [p[0], p[1], p[2], p[3], roll, grip];
    let rest = home_ways()[2];
    let keep = |w: Vec<Way>| -> Vec<Way> { w.into_iter().map(|(n, q)| (n, with(q, q[4], if n == "rest" { q[5] } else { s[5].min(q[5]) }))).collect() };
    // 제자리에서 어깨 · 팔꿈치를 접어 든다
    let lift = ("lift", with([s[0], UP[1], UP[2], s[3], 0.0, 0.0], s[4], s[5]));
    let straight = vec![("up", UP), rest];
    let first: Vec<Way> = std::iter::once(lift).chain(straight.clone()).collect();
    // 턱을 오므리고: 쉬는 자리 옆에 물체가 있어도 좁게 내려앉는다
    let shut = |w: &[Way]| -> Vec<Way> { w.iter().map(|&(n, q)| (n, with(q, q[4], s[5].min(kin::GRIP_EMPTY_TICK)))).collect() };
    let mut all = vec![home_ways(), straight.clone(), first.clone(), keep(home_ways()), keep(straight.clone()), keep(first.clone()), shut(&home_ways()), shut(&straight), shut(&first)];
    // 앞자리에 물체가 있으면(쉬는 손의 카메라가 그 위에 내려앉는다) 옆을 보고 쉰다
    for pan in [350.0, -350.0, 700.0, -700.0] {
        for w in [&home_ways(), &first] {
            all.push(w.iter().map(|&(n, q)| (n, if matches!(n, "lift" | "hover") { q } else { [q[0] + pan, q[1], q[2], q[3], q[4], q[5]] })).collect());
        }
    }
    all
}

/// 지도의 물체 · 책상에 닿지 않는 첫 길. 다 닿으면 가장 덜 닿는 길(쉬러 가는 것은 거절하지 않는다), 지도가 없으면 늘 가던 길
/// 답: 길과, 고른 후보 번호(0 = 늘 가던 길) · 가장 좁은 사이 · 닿는 것
fn clear_home(s: &[f64; 6], mem: &Path) -> (Vec<Way>, Value) {
    let Ok((robot, mut check)) = desk_check(mem) else { return (home_ways(), json!({"way": 0, "checked": false})) };
    pick_home(&robot, &mut check, s)
}

/// 지도(mem)와 책상에 닿는지 보는 검사
fn desk_check(mem: &Path) -> Result<(Robot, crate::rl::Check), String> {
    let xml = crate::calib::real_xml();
    let mut robot = kin::load(&xml)?;
    robot.apply_calib(&crate::calib::default_path())?;
    let robot = robot.in_model();
    let c = crate::rl::Check::new(&robot, &xml, &live(mem)?)?;
    Ok((robot, c))
}

fn pick_home(robot: &Robot, check: &mut crate::rl::Check, s: &[f64; 6]) -> (Vec<Way>, Value) {
    first_clear(robot, check, s, homes(s))
}

fn first_clear(robot: &Robot, check: &mut crate::rl::Check, s: &[f64; 6], ways: Vec<Vec<Way>>) -> (Vec<Way>, Value) {
    let mut best: Option<(f64, (Vec<Way>, Value))> = None;
    for (k, w) in ways.into_iter().enumerate() {
        let full: Vec<Way> = std::iter::once(("start", *s)).chain(w.iter().copied()).collect();
        let r = check.path(robot, &full, json!({"ok": true}));
        let say = json!({"way": k, "checked": true, "clearance_mm": r["clearance_mm"], "closest": r["closest"], "touches": r["why"]});
        if r["ok"] == true {
            return (w, say);
        }
        let c = r["clearance_mm"].as_f64().unwrap_or(f64::MIN);
        if best.as_ref().is_none_or(|b| c > b.0) {
            best = Some((c, (w, say)));
        }
    }
    best.map_or_else(|| (home_ways(), json!({})), |b| b.1)
}

/// 책상 훑기의 머무는 자세(틱)와 거기서 볼 사진 수: 팔 밑동 쪽 · 앞쪽 나무 · 가운데 · 왼쪽 앞 · 왼쪽 끝. 2026-12-22 실물에서 고른 자리.
/// 시간으로 정하면 GPU 를 나눠 쓸 때(한 장 3.2 초, 혼자면 1.8 초) 한 장씩만 보아 물체를 빠뜨린다(실물 2026-12-23: 8 개 가운데 3 개만). 모두 손목 돌림이 같고 팔 무게가 어깨 앞에 있다(LOOK_AHEAD).
/// 팔 밑동 쪽(x 90–150 mm)은 다른 자리에서 안 보이고 쉬는 자세에서는 깊이가 나오기에 너무 가깝다(실물 2026-12-25: 거기 놓인 펜이 지도에 없었다).
/// 이 자리에서만 보이므로 지도가 물체를 화면에 내는 사진 수(ondevice SHOW_OBS)를 여기서 다 채운다
const SWEEP: [([f64; 5], usize); 5] = [
    ([2000.0, 1500.0, 2300.0, 3050.0, 1004.0], 5),
    ([2150.0, 1550.0, 2100.0, 3000.0, 1004.0], 2),
    ([1783.0, 1703.0, 1921.0, 3108.0, 1004.0], 2),
    ([1565.0, 1982.0, 1706.0, 3002.0, 1004.0], 3),
    ([1417.0, 2043.0, 1755.0, 2752.0, 1004.0], 3),
];

/// 한 자리에서 지도의 사진을 기다리는 한계(s): 방금 켠 지도는 첫 사진에 10 초가 걸린다
const PHOTO_WAIT: f64 = 20.0;
/// 지도가 돌고 있지 않을 때(녹화만) 사진 한 장으로 치는 시간(s)
const PHOTO_S: f64 = 1.8;

/// 지금 자리에서 지도가 사진 n 장을 찍을 때까지: 한 장을 다 보면 곧바로 다음 장을 찍으므로, 여기 와서 찍은 n − 1 장을 다 보았으면 n 째는 찍힌 뒤다
pub(crate) fn wait_photos(mem: &Path, n: usize) {
    // 답이 온 때는 팔이 선 지 STILL_S 뒤다: 그사이 찍은 사진도 여기서 선 채 찍은 것이다
    let (t, here) = (Instant::now(), crate::source::now() - crate::motion::STILL_S);
    let (mut last, mut seen) = (0.0, 0);
    while t.elapsed().as_secs_f64() < PHOTO_WAIT {
        match crate::act::last_photo(mem) {
            None => return std::thread::sleep(Duration::from_secs_f64(PHOTO_S * n as f64)),
            Some(s) if s > here && s != last => (last, seen) = (s, seen + 1),
            _ => {}
        }
        if seen + 1 >= n {
            return std::thread::sleep(Duration::from_millis(300));
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// 지도의 물체들. 아직 지도가 없으면 빈 것(책상하고만 견준다), 있는데 못 읽으면(뷰어가 바빠 답이 없음 · 쓰다 만 파일) 까닭: 빈 책상으로 보면 검사가 헛것이 된다
fn desk_map(mem: &Path) -> Result<Vec<Obj>, String> {
    let none = !mem.join("view.json").exists() && !mem.is_file() && !crate::act::live_file(mem).exists();
    if none { Ok(vec![]) } else { live(mem) }
}

fn sweep_ways(start: &[f64; 6]) -> Vec<Way> {
    let mut w = vec![];
    if resting(start) {
        // 책상에 붙은 턱을 그 자리에서 벌리면 옆 물체를 친다
        w.push(("up", { let mut u = up_from(start); u[5] = start[5].min(UP[5]); u }));
    }
    w.extend(SWEEP.map(|(p, _)| ("stop", [p[0], p[1], p[2], p[3], p[4], GRIP_CLEAR])));
    w
}

/// `pam-arm sweep [--go]`: 책상을 훑어보고 쉬는 자세로(토크 끔). 종료 코드 0 = 됨
pub fn sweep(v: &[String], robot_xml: &Path) -> i32 {
    let t0 = Instant::now();
    let r = sweep_job(v, robot_xml, t0).unwrap_or_else(|e| e);
    println!("{r}");
    (r["ok"] != true) as i32
}

fn sweep_job(v: &[String], robot_xml: &Path, t0: Instant) -> Result<Value, Value> {
    let usage = |e: String| fail("find", e, USAGE);
    check_args(v, &["--mem", "--arm"], &["--go"]).map_err(usage)?;
    let mem = v.iter().position(|a| a == "--mem").and_then(|i| v.get(i + 1)).map_or_else(|| PathBuf::from("data/memory/desk"), PathBuf::from);
    let go = v.iter().any(|a| a == "--go");
    let arm = ArmAddr::from_args(v, crate::source::REAL_ARM).map_err(usage)?;
    if go && crate::rl::in_jaws(&arm).map_err(usage)? {
        return Err(usage(HOLDS.into()));
    }
    let mut robot = kin::load(robot_xml).map_err(usage)?;
    robot.apply_calib(&crate::calib::default_path()).map_err(usage)?;
    let robot = robot.in_model();
    let start = match arm.state() {
        Ok(s) => s,
        Err(_) if !go => REST,
        Err(e) => return Err(fail("find", e, "start the servo server: pam-arm servo <port>")),
    };
    let objs = desk_map(&mem).map_err(|e| fail("find", format!("the map is there but could not be read: {e}"), "try again; without it the way would be checked against the desk only"))?;
    let mut w = sweep_ways(&start);
    let bad = |e: String| fail("plan", e, "rebuild pam-arm, or check the robot model (kin/so101)");
    let model = pp::model_file(robot_xml, Path::new("data/cache")).map_err(bad)?;
    let mut pl = pp::Planner::open(&model, 1, kin::DESK_Z).map_err(bad)?;
    let tip = robot.tcp(&model_q(&robot, &REST)).p;
    let mut near = (-1, REST_NEAR);
    for o in &objs {
        let Some(m) = solid::solid(o, "other") else { continue };
        let k = pl.add(&format!("O{} {}", o.id, o.name), &m.parts, [0.0; 3], 0.0).map_err(bad)?;
        let d = (o.c[0] - tip[0]).hypot(o.c[1] - tip[1]) - o.len.max(o.wid) / 2.0;
        if d < near.1 {
            near = (k, d);
        }
    }
    let mut full = vec![("start", start)];
    full.extend(w.iter().copied());
    // 쉬는 자리에 물체가 있으면 옆에서 쉰다: 그것 때문에 훑기를 거절하지 않는다
    w.extend(clear_home(&full[full.len() - 1].1, &mem).0);
    let (p, names) = sweep_path(&robot, &full, near.0);
    let s = pl.sweep(&[p]).remove(0);
    if !s.ok {
        let seg = names.get(s.segment.max(0) as usize).cloned().unwrap_or_default();
        return Err(fail("plan", format!("{} hits {} on {seg} ({:.1} mm)", s.arm_part, pl.name(s.who), s.min_clearance * 1e3), "move that object with pam-arm move, or take it away"));
    }
    let r1 = |x: f64| (x * 10.0).round() / 10.0;
    let mut r = json!({"ok": true, "plan_ms": r1(t0.elapsed().as_secs_f64() * 1e3), "motion_s": r1(timed(&start, &w).last().unwrap().0), "clearance_mm": r1(s.min_clearance * 1e3), "closest": pl.name(s.who)});
    if go {
        let stopped = |e: String| fail("home", e, "look at the wrist picture in the viewer, then pam-arm rest");
        let (mut from, mut at) = (0, start);
        for (k, (_, n)) in w.iter().enumerate().filter(|x| x.1.0 == "stop").map(|x| x.0).zip(SWEEP) {
            at = send_from(&arm, &at, &w[from..=k], false, None).map_err(stopped)?;
            wait_photos(&mem, n);
            from = k + 1;
        }
        send_from(&arm, &at, &w[from..], true, None).map_err(stopped)?;
        let objs = live(&mem).unwrap_or_default();
        // 메시를 미리 나눠 둔다: 바로 이어질 옮기기의 계획이 기다리지 않게
        objs.par_iter().for_each(|o| drop(solid::solid(o, "")));
        let list: Vec<Value> = objs.iter().map(|o| json!({"object": format!("O{} {}", o.id, o.name), "place_mm": [(o.c[0] * 1e3).round(), (o.c[1] * 1e3).round()]})).collect();
        r["objects"] = json!(list);
        r["total_s"] = json!(r1(t0.elapsed().as_secs_f64()));
    }
    Ok(r)
}

/// `pam-arm grip-cal`: 위 자세에서 빈손으로 집게를 닫아 선 틱을 재고(held::GRIP_EMPTY_FILE) 쉬는 자세로(토크 끔)
pub fn grip_cal(v: &[String]) -> Result<(), String> {
    only_arm(v)?;
    let arm = ArmAddr::from_args(v, crate::source::REAL_ARM)?;
    if crate::rl::in_jaws(&arm)? {
        return Err(HOLDS.into());
    }
    let mut shut = UP;
    shut[5] = kin::GRIP_TICK0;
    let (robot, mut check) = desk_check(&memory(v))?;
    let r = check.path(&robot, &[("start", arm.state()?), ("up", UP), ("close", shut)], json!({"ok": true}));
    if r["ok"] != true {
        return Err(format!("the way up is not clear: {}", r["why"].as_str().unwrap_or("?")));
    }
    send(&arm, &[("up", UP), ("close", shut), ("hold", shut)], false, None)?;
    let g = arm.state()?[5];
    // 잰 값은 실물의 것이다: 가상 팔에서 잰 것이 덮으면 실물의 쥠 판정이 틀어진다
    let real = arm == ArmAddr::new(crate::source::REAL_ARM)?;
    let (ok, saved) = empty_stop(g, real, |g| crate::held::save_grip_empty(g, "pam-arm grip-cal"));
    let mut b = vec![("open", UP)];
    b.extend(home_ways()[2..].to_vec());
    let p = send(&arm, &b, true, None)?;
    println!("{}", json!({"ok": ok, "empty_close_tick": g, "file": saved.then_some(crate::held::GRIP_EMPTY_FILE), "ticks": p, "torque": "off"}));
    Ok(())
}

/// 빈손 닫힘을 잰 것: (쓸 만한 값인가, 파일에 적었나)
fn empty_stop(g: f64, real: bool, save: impl FnOnce(f64) -> bool) -> (bool, bool) {
    let saved = real && save(g);
    (saved || !real && (1300.0..=1400.0).contains(&g), saved)
}

/// 책상에 닿기: 손끝(집게 기준점에서 접근 축으로 TIP)이 책상 위 TOUCH_OVER 에서 아래 TOUCH_IN 까지 TOUCH_S 에 걸쳐(18 mm/s) 내려간다.
/// 실물에서는 6 mm 로는 네 곳 모두 닿지 않았다(2026-12-24). 처음부터 막혀도 남는 15 mm 는 관절 40 틱 안팎이라 부하 350 쯤이다(충돌 정지는 900)
const TIP: f64 = 0.006;
const TOUCH_UP: f64 = 0.06;
const TOUCH_OVER: f64 = 0.012;
const TOUCH_IN: f64 = 0.015;
const TOUCH_S: f64 = 1.5;
/// 손끝이 명령보다 이만큼(mm) 위에 머물면 닿은 것이다. 닿지 않은 네 번은 −1.2 – +0.9 mm 였다
const TOUCHED: f64 = 3.0;

/// 책상에 닿는 길. 앞 것은 실제로 보낼 길, 뒤 것은 검사할 길(책상 면까지만 내려감)
fn touch_ways(robot: &Robot, at: [f64; 2], start: &[f64; 6]) -> Option<[Vec<Way>; 2]> {
    let mut up = UP;
    up[5] = kin::GRIP_TICK0;
    let mut seed: [f64; 5] = model_q(robot, &home_ways()[0].1)[..5].try_into().unwrap();
    let roll = seed[4];
    seed[0] = at[1].atan2(at[0]);
    let mut key = |h: f64| {
        // 되도록 곧게, 먼 자리는 손이 비스듬한 채로: 손끝이 at 에 오게 기준점을 접근 축만큼 뒤로. 손목은 돌리지 않는다(카메라 줄)
        let tip = [at[0], at[1], kin::DESK_Z + h];
        let (mut q, mut ax) = (seed, [0.0, 0.0, -1.0]);
        for _ in 0..4 {
            q = robot.tcp_ik_free(std::array::from_fn(|k| tip[k] - TIP * ax[k]), &[q[0], q[1], q[2], q[3], roll])?.0;
            let r = robot.tcp(&[q[0], q[1], q[2], q[3], q[4], 0.0]).r;
            ax = [r[0][0], r[1][0], r[2][0]];
        }
        if (q[4] - roll).abs() > 0.1 {
            return None;
        }
        seed = q;
        let mut t = crate::source::ticks(robot, &[q[0], q[1], q[2], q[3], q[4], 0.0]);
        t[5] = kin::GRIP_TICK0;
        Some(t)
    };
    let (above, over, desk, deep) = (key(TOUCH_UP)?, key(TOUCH_OVER)?, key(0.0)?, key(-TOUCH_IN)?);
    let mut hover = home_ways()[0].1;
    hover[5] = up[5];
    let way = |low: [f64; 6]| {
        let mut w: Vec<Way> = vec![("start", *start), ("up", up), ("above", above), ("down", over), ("touch", low), ("hold", low), ("back", above), ("hover", hover)];
        w.extend(home_ways()[1..].iter().copied());
        w
    };
    Some([way(deep), way(desk)])
}

/// 동작 기록에서 손끝이 멈춰 선 높이(책상 z = 0 으로 본 mm)와 그때의 명령 높이 · 틱 · 부하: 명령이 가장 낮은 동안의 마지막 읽기
fn touched(robot: &Robot, trace: &str) -> Option<Value> {
    let tip = |t: &[f64; 6]| {
        let p = robot.tcp(&model_q(robot, t));
        (p.p[2] + TIP * p.r[2][0] - kin::DESK_Z) * 1e3
    };
    let six = |v: &Value| -> Option<[f64; 6]> { v.as_array()?.iter().filter_map(Value::as_f64).collect::<Vec<_>>().try_into().ok() };
    let rows: Vec<([f64; 6], [f64; 6], Value)> = trace
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter_map(|r| Some((six(&r["cmd"])?, six(&r["read"])?, r["load"].clone())))
        .collect();
    let low = rows.iter().map(|r| tip(&r.0)).min_by(f64::total_cmp)?;
    let (c, r, load) = rows.iter().rfind(|r| tip(&r.0) < low + 0.3)?;
    let r1 = |x: f64| (x * 10.0).round() / 10.0;
    Some(json!({"touched": tip(r) - tip(c) > TOUCHED, "desk_mm": r1(tip(r)), "asked_mm": r1(tip(c)), "ticks": r, "load": load}))
}

/// `pam-arm touch <x mm> <y mm> [--go]`: 빈 책상에 손끝을 한 번 대고 돌아와 쉰다(멈춰 서는 데 없는 한 동작)
pub fn touch(v: &[String]) -> Result<(), String> {
    let usage = |e: String| format!("{e}; the arm did not move\n{USAGE}");
    check_args(v, &["--mem", "--arm"], &["--go"]).map_err(usage)?;
    let at: Vec<f64> = v.iter().skip(1).take(2).filter_map(|a| a.parse::<f64>().ok()).map(|x| x / 1e3).collect();
    let at: [f64; 2] = at.try_into().map_err(|_| usage("touch needs a place: <x mm> <y mm>".into()))?;
    let mem = v.iter().position(|a| a == "--mem").and_then(|i| v.get(i + 1)).map_or("data/memory/desk", String::as_str);
    let arm = ArmAddr::from_args(v, crate::source::REAL_ARM)?;
    if crate::rl::in_jaws(&arm)? {
        return Err(HOLDS.into());
    }
    let (robot, mut check) = desk_check(Path::new(mem))?;
    let start = arm.state()?;
    let [w, flat] = touch_ways(&robot, at, &start).ok_or("the fingertips do not reach the desk there")?;
    let mut r = check.path(&robot, &flat, json!({"ok": true}));
    if r["ok"] != true {
        return Err(format!("the way is not clear: {}", r["why"].as_str().unwrap_or("?")));
    }
    if v.iter().any(|a| a == "--go") {
        let keys: Vec<Value> = timed(&start, &w[1..]).iter().map(|(t, q)| json!([t, q])).collect();
        let a = arm.request(&json!({"keys": keys, "from": start, "torque_off_end": true}))?;
        if a["ok"] != true {
            return Err(format!("the servo server stopped the arm: {}", a["why"]));
        }
        r["trace"] = a["trace"].clone();
        let t = a["trace"].as_str().and_then(|p| std::fs::read_to_string(p).ok()).ok_or("no trace of the motion")?;
        r["touch"] = touched(&robot, &t).ok_or("the trace is empty")?;
    }
    println!("{r}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 닿는 길은 손끝을 곧게 책상 위에서 아래로 내리고, 기록에서 막힌 높이를 되찾는다
    #[test]
    fn touch_goes_straight_down_and_reads_the_desk() {
        let mut robot = kin::load(&crate::calib::real_xml()).unwrap();
        robot.apply_calib(&crate::calib::default_path()).unwrap();
        let robot = robot.in_model();
        for at in [[0.18, 0.0], [0.25, 0.12], [0.25, -0.12], [0.25, 0.0], [0.32, 0.0], [0.32, 0.08], [0.3, -0.1]] {
            let [w, flat] = touch_ways(&robot, at, &REST).unwrap();
            let tip = |t: &[f64; 6]| { let p = robot.tcp(&model_q(&robot, t)); [0, 1, 2].map(|k| p.p[k] + TIP * p.r[k][0]) };
            let (low, desk) = (tip(&w[4].1), tip(&flat[4].1));
            assert!((desk[2] - kin::DESK_Z).abs() < 1e-3 && (low[2] - kin::DESK_Z + TOUCH_IN).abs() < 1e-3, "{at:?} {low:?}");
            assert!((low[0] - at[0]).hypot(low[1] - at[1]) < 2e-3, "{at:?} {low:?}");
            assert!(w.iter().all(|x| (x.1[4] - UP[4]).abs() < 80.0), "손목이 돌아간다: {at:?} {w:?}");
            // 책상에 막힌 기록: 명령은 아래로, 읽기는 책상 면에서 멈춤
            let row = |c: &[f64; 6], r: &[f64; 6]| json!({"cmd": c, "read": r, "load": [0, 0, 0, 0, 0, 0]}).to_string();
            let t = [row(&w[3].1, &w[3].1), row(&w[4].1, &flat[4].1), row(&w[6].1, &w[6].1)].join("\n");
            assert_eq!(touched(&robot, &t).unwrap()["touched"], true);
            assert!(touched(&robot, &t).unwrap()["desk_mm"].as_f64().unwrap().abs() < 1.0);
        }
    }

    fn obj(id: u64, name: &str, c: [f64; 2], len: f64, wid: f64) -> Obj {
        Obj { id, name: name.into(), c, yaw: 0.0, len, wid, top: kin::DESK_Z + 0.05, bottom: kin::DESK_Z, state: "seen".into(), ..Default::default() }
    }

    /// 놓은 컵 바로 위에서 쉬러 갈 때, 닿지만 않는 길이 아니라 비켜 가는 길을 고른다(곧장 가는 길은 접던 턱이 컵을 친다)
    #[test]
    fn the_way_home_keeps_clear_of_a_cup() {
        let xml = crate::calib::real_xml();
        let mut r = kin::load(&xml).unwrap();
        r.apply_calib(&crate::calib::default_path()).unwrap();
        let r = r.in_model();
        let ring: Vec<[f64; 2]> = (0..16).map(|k| { let (s, c) = (k as f64 * 0.3927).sin_cos(); [0.045 * c, 0.045 * s] }).collect();
        let cup = Obj { outline: ring, top: kin::DESK_Z + 0.136, ..obj(1, "cup", [0.237, 0.143], 0.09, 0.09) };
        let s = [1591.0, 1946.0, 1785.0, 3117.0, 1730.0, 1725.0];
        let objs = [cup];
        let mut check = crate::rl::Check::new(&r, &xml, &objs).unwrap();
        let w = way_home(&r, &xml, &mut check, &objs, &s).unwrap();
        let room = |w: &[Way], check: &mut crate::rl::Check| { let f: Vec<Way> = std::iter::once(("start", s)).chain(w[..w.len() - 1].iter().copied()).collect(); check.path(&r, &f, json!({"ok": true}))["clearance_mm"].as_f64().unwrap() };
        let straight = [("rest", REST), ("rest", REST)];
        let (kept, direct) = (room(&w, &mut check), room(&straight, &mut check));
        assert!(kept > 1e3 * HOME_ROOM - 0.5 && direct < kept, "{kept} {direct}");
    }

    /// 계획 여럿을 물리에서 해 보면 되는 첫 것이 뽑히고, 옆 물체를 미는 것과 놓을 자리가 틀린 것은 까닭과 함께 떨어진다
    #[test]
    fn physics_picks_the_first_plan_that_carries_cleanly() {
        let xml = crate::calib::real_xml();
        let dir = std::env::temp_dir().join(format!("pam_carries_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let scene = |n: &str, more: &str| {
            let f = dir.join(n);
            std::fs::write(&f, format!("box 0.24 0.0 0.0 0.04 0.03 0.05 200 40 40\n{more}")).unwrap();
            (crate::rl::map(&f).unwrap(), f)
        };
        let (alone, file) = scene("alone.txt", "");
        let id = alone[0].id;
        let (to, wrong) = ([0.24, 0.12], [0.24, -0.12]);
        let plan = |to| { let (why, w) = try_plan(&file, id, to, &xml); assert!(why.is_none(), "{why:?}"); w.unwrap() };
        let (good, bad) = (plan(to), plan(wrong));
        let ask = |ways: &[Vec<Way>], objs: &[Obj]| crate::trial::first_that_carries(ways, objs, id, &REST, to, &xml);
        assert_eq!(ask(&[bad.clone(), good.clone(), good.clone()], &alone), Ok(1));
        let e = ask(&[bad], &alone).unwrap_err();
        assert!(e.contains("beside the goal"), "{e}");
        // 놓을 자리에 다른 물체가 서 있다: 계획은 모르지만 물리는 밀린 것을 본다
        let (two, _) = scene("two.txt", "box 0.24 0.12 0.0 0.04 0.04 0.05 40 40 200\n");
        let e = ask(&[good], &two).unwrap_err();
        assert!(e.contains("it pushes O"), "{e}");
        // 양옆에 10 mm 떨어져 선 낮은 판자: 모든 계획이 팔 모형으로는 닿지만 물리에서는 아무것도 밀지 않는 길이 있다. `move` 가 그것을 고른다
        let (_, tight) = scene("tight.txt", "box 0.24 0.04 0 0.20 0.03 0.03 40 40 200\nbox 0.24 -0.04 0 0.20 0.03 0.03 40 200 40\n");
        let v: Vec<String> = ["move", &format!("O{id}"), "--to", "240", "120", "--mem", &tight.to_string_lossy(), "--arm", "127.0.0.1:1"].map(String::from).into();
        let r = job(&v, &xml, Path::new("."), After { ways: true, ..Default::default() }, &mut vec![], false, 0).unwrap_or_else(|e| panic!("{e}"));
        assert!(r["physics"].as_str().is_some_and(|p| p.contains("without pushing")), "{r}");
        let _ = std::fs::remove_dir_all(dir);
    }

    /// 놓은 자리가 화면에 다 들어온다: HOVER 로는 반이 화면 밖이던 테이프 자리도
    #[test]
    fn looks_at_the_place_it_put_the_object() {
        let mut robot = kin::load(&crate::calib::real_xml()).unwrap();
        robot.apply_calib(&crate::calib::default_path()).unwrap();
        let robot = robot.in_model();
        let seen = |q: &[f64; 6], c: [f64; 2], r: f64| {
            let (cam, intr) = (robot.camera(&model_q(&robot, q)), robot.intrinsics(640, 480));
            (0..16).filter(|k| { let a = *k as f64 * std::f64::consts::FRAC_PI_8; intr.project(&cam, [c[0] + r * a.cos(), c[1] + r * a.sin(), kin::DESK_Z]).is_some_and(|(u, v, _)| (0.0..640.0).contains(&u) && (0.0..480.0).contains(&v)) }).count()
        };
        println!("HOVER 기울기 {:.0}°", kin::col(&robot.camera(&model_q(&robot, &HOVER)).r, 2)[2].acos().to_degrees());
        assert!(seen(&HOVER, [0.308, 0.209], 0.05) < 10);
        for (c, r) in [([0.308, 0.209], 0.05), ([0.337, 0.139], 0.05), ([0.26, 0.08], 0.085), ([0.225, 0.06], 0.085), ([0.3, -0.04], 0.05)] {
            let q = look_at(&robot, c, r);
            let down = kin::col(&robot.camera(&model_q(&robot, &q)).r, 2)[2];
            println!("{c:?} {q:?} 보임 {} 기울기 {:.0}°", seen(&q, c, r), down.acos().to_degrees());
            assert!(seen(&q, c, r) >= 14 && down >= LOOK_DOWN, "{c:?} {q:?}");
        }
        // 어깨 유격이 넘어가 책상이 8 mm 낮게 재인 두 자세는 고르지 않는다
        let g = |q: &[f64; 6]| robot.gravity_signed(&model_q(&robot, q), &[])[1];
        assert!(g(&[2150.0, 1300.0, 2150.0, 3020.0, 1004.0, 2500.0]) < LOOK_AHEAD && g(&[2200.0, 1400.0, 2000.0, 3080.0, 1004.0, 2500.0]) < LOOK_AHEAD);
        assert!((0..40).all(|i| g(&look_at(&robot, [0.2 + 0.004 * i as f64, -0.08 + 0.007 * i as f64], 0.08)) >= LOOK_AHEAD));
    }

    /// 놓을 방향이 어떻든 손목은 90° 넘게 더 돌지 않는다(카메라 선)
    #[test]
    fn a_goal_direction_never_turns_the_wrist_far() {
        assert_eq!([0.0, 35.0, 135.0, -145.0, 180.0, 355.0].map(short_turn), [0.0, 35.0, -45.0, 35.0, 0.0, -5.0]);
        assert!((-720..720).all(|d| short_turn(d as f64).abs() <= 90.0));
    }

    /// 옆을 보고 쉬던 팔은 제자리에서 일어난다
    #[test]
    fn an_arm_resting_aside_gets_up_where_it_is() {
        let aside = [REST[0] + 700.0, REST[1], REST[2], REST[3], REST[4], REST[5]];
        assert!(resting(&aside) && up_from(&aside)[0] == aside[0] && up_from(&aside)[1..] == UP[1..] && up_from(&REST) == UP);
        let w = sweep_ways(&aside);
        assert!(w[0].0 == "up" && w[0].1[0] == aside[0]);
    }

    /// 훑기: 쉬는 자세에서 떠나 쉬는 자세로 끝나고, 머무는 자세마다 어깨 유격이 넘어가지 않으며, 움직임만 15 초를 넘지 않는다
    #[test]
    fn the_sweep_ends_at_rest_and_looks_from_good_poses() {
        let mut robot = kin::load(&crate::calib::real_xml()).unwrap();
        robot.apply_calib(&crate::calib::default_path()).unwrap();
        let robot = robot.in_model();
        let w: Vec<Way> = sweep_ways(&REST).into_iter().chain(home_ways()).collect();
        assert!(w[0].0 == "up" && w[0].1[5] <= REST[5] && w.last().unwrap().1[..5] == REST[..5]);
        for (n, q) in w.iter().filter(|x| x.0 == "stop") {
            assert!(robot.gravity_signed(&model_q(&robot, q), &[])[1] >= LOOK_AHEAD, "{n} {q:?}");
        }
        // 손목을 더 굽히거나 돌리면 카메라 선이 걸린다
        assert!(w.iter().all(|(_, q)| q[3] <= 3300.0 && q[4] <= 3300.0));
        let t = timed(&REST, &w).last().unwrap().0;
        assert!(t < 15.0, "{t}");
    }

    /// 쉬는 집게 밑(실물 2026-12-25 의 펜 자리)이 깊이가 나오는 거리에서 화면 안에 온다. 쉬는 자세에서는 너무 가깝다
    #[test]
    fn the_sweep_sees_the_desk_under_the_resting_hand() {
        let mut robot = kin::load(&crate::calib::real_xml()).unwrap();
        robot.apply_calib(&crate::calib::default_path()).unwrap();
        let robot = robot.in_model();
        let intr = robot.intrinsics(640, 480);
        let far = |q: &[f64; 6], x: f64, y: f64| {
            let p = intr.project(&robot.camera(&model_q(&robot, q)), [x, y, kin::DESK_Z + 0.01]);
            p.filter(|(u, v, _)| (15.0..625.0).contains(u) && (15.0..465.0).contains(v)).map_or(0.0, |p| p.2)
        };
        for (x, y) in [(0.122, 0.020), (0.127, -0.015), (0.132, -0.053), (0.10, 0.0), (0.16, 0.0)] {
            let d = sweep_ways(&REST).iter().filter(|w| w.0 == "stop").map(|w| far(&w.1, x, y)).fold(0.0, f64::max);
            assert!((0.2..0.45).contains(&d), "({x}, {y}): {d}");
            assert!(far(&REST, x, y) < 0.18);
        }
    }

    #[test]
    fn an_unreadable_map_is_not_an_empty_desk() {
        let d = std::env::temp_dir().join(format!("pam_known_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        assert!(desk_map(&d).unwrap().is_empty());
        std::fs::write(d.join("view.json"), r#"{"objects": [{"id": 3, "#).unwrap();
        assert!(desk_map(&d).is_err());
        let _ = std::fs::remove_dir_all(d);
    }

    /// 가상 팔에서 잰 빈손 닫힘은 실물이 쓰는 파일에 적지 않는다
    #[test]
    fn the_twin_does_not_overwrite_the_measured_empty_stop() {
        assert_eq!(empty_stop(1345.0, false, |_| panic!("적었다")), (true, false));
        assert_eq!((empty_stop(1345.0, true, |_| true), empty_stop(1500.0, true, |_| false)), ((true, true), (false, false)));
    }

    /// 모르는 인자 · 남는 인자가 있으면 팔을 움직이기 전에 거절
    #[test]
    fn stray_arguments_do_not_move_the_arm() {
        let v = |s: &str| s.split_whitespace().map(String::from).collect::<Vec<_>>();
        assert!(only_arm(&v("rest")).is_ok() && only_arm(&v("rest --arm 127.0.0.1:17755")).is_ok() && only_arm(&v("rest --mem d --arm 127.0.0.1:17755")).is_ok());
        assert!(only_arm(&v("rest d --mem")).is_ok() && only_arm(&v("rest d e --mem")).is_err());
        assert_eq!((memory(&v("rest --mem d")), memory(&v("rest"))), (PathBuf::from("d"), PathBuf::from("data/memory/desk")));
        assert!(only_arm(&v("rest --hlep")).is_err() && only_arm(&v("rest help")).is_err() && only_arm(&v("grip-cal --dry")).is_err());
        assert!(check_args(&v("move O1 --to 300 100 --shpae ring --go"), &["--to", "--mem", "--arm"], &["--go"]).is_err());
        assert!(check_args(&v("move O1 --to 300 -100 --go"), &["--to", "--mem", "--arm"], &["--go"]).is_ok());
    }

    /// --then 으로 나눈 작업마다 제 인자와 함께 쓰는 인자를 받는다
    #[test]
    fn then_splits_tasks_and_shares_options() {
        let v = |s: &str| s.split_whitespace().map(String::from).collect::<Vec<_>>();
        let j = |t: &[String]| t.join(" ");
        let t = tasks(&v("move O3 --to 225 50 --then tape --to 340 -14 --go --mem d --then 300 200 --to 1 2"));
        assert_eq!(t.iter().map(|t| j(t)).collect::<Vec<_>>(), ["move O3 --to 225 50 --go --mem d", "move tape --to 340 -14 --go --mem d", "move 300 200 --to 1 2 --go --mem d"]);
        assert_eq!(tasks(&v("move O1 --to 3 4")).len(), 1);
    }

    /// 빨리 도는 부하는 빼고, 선 채 미는 부하는 본다
    #[test]
    fn pan_push_ignores_the_load_of_turning() {
        let row = |k: usize, pan: f64, load: u64| json!({"tc": k as f64 * 0.02, "cmd": [0], "tr": k as f64 * 0.02, "read": [pan, 0, 0, 0, 0, 0], "load": [load, 0, 0, 0, 0, 0]}).to_string();
        let turning: Vec<String> = (0..40).map(|k| row(k, 1400.0 + 11.8 * k as f64, 224)).collect();
        assert_eq!(pan_push(&turning.join("\n")), 0);
        let stuck: Vec<String> = (0..40).map(|k| row(k, 1400.0 + 0.1 * k as f64, 316)).collect();
        assert_eq!(pan_push(&stuck.join("\n")), 316);
        // 앞 동작이 남긴 부하는 곧 풀린다
        let left: Vec<String> = (0..40).map(|k| row(k, 1476.0, if k < 6 { 232 } else { 60 })).collect();
        assert_eq!(pan_push(&left.join("\n")), 60);
    }

    /// 늘 가던 길의 가운데(HOVER 의 집게 끝 둘레)에 키 큰 물체가 서면 다른 길로, 치우면 늘 가던 길로
    #[test]
    fn rest_goes_round_a_tall_object() {
        let xml = kin::robot_xml();
        let robot = kin::load(&xml).unwrap();
        let from = [2250.0, 1500.0, 2300.0, 3000.0, 2072.0, 1509.0];
        let run = |objs: &[Obj]| pick_home(&robot, &mut crate::rl::Check::new(&robot, &xml, objs).unwrap(), &from).1;
        assert_eq!(run(&[])["way"], 0);
        let mut h = HOVER;
        h[4] = UP[4];
        // 쉬는 자리에서는 떨어진 바깥쪽
        let tip = kin::add(robot.tcp(&model_q(&robot, &h)).p, [0.03, 0.05, 0.0]);
        let mut o = obj(1, "bottle", [tip[0], tip[1]], 0.03, 0.03);
        let v = |i: usize| [tip[0] + 0.03 * (i & 1) as f64 - 0.015, tip[1] + 0.03 * (i >> 1 & 1) as f64 - 0.015, kin::DESK_Z + (tip[2] - kin::DESK_Z + 0.02) * (i >> 2) as f64];
        let faces = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
        o.tris = faces.iter().flat_map(|f| [[v(f[0]), v(f[1]), v(f[2])], [v(f[0]), v(f[2]), v(f[3])]]).collect();
        o.top = tip[2] + 0.02;
        let r = run(&[o]);
        assert!(r["way"] != 0 && r["touches"].is_null(), "{r}");
    }

    /// 헛집은 뒤 볼 자세로 가는 길에 물체가 서 있으면 돌아가거나(HOVER) 가지 않는다
    #[test]
    fn a_look_after_a_miss_does_not_go_through_things() {
        let xml = kin::robot_xml();
        let robot = kin::load(&xml).unwrap();
        // 받침대에서 같은 높이로 옆으로 돈다
        let (pre, q) = ([1700.0, 1900.0, 2100.0, 3000.0, 2072.0, 2100.0], [2400.0, 1900.0, 2100.0, 3000.0, 2072.0, 2100.0]);
        let mid = robot.tcp(&model_q(&robot, &std::array::from_fn(|i| 0.5 * (pre[i] + q[i])))).p;
        let post = |tall: f64| {
            let v = |i: usize| [mid[0] + 0.03 * (i & 1) as f64 - 0.015, mid[1] + 0.03 * (i >> 1 & 1) as f64 - 0.015, kin::DESK_Z + tall * (i >> 2) as f64];
            let faces = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
            Obj { top: kin::DESK_Z + tall, tris: faces.iter().flat_map(|f| [[v(f[0]), v(f[1]), v(f[2])], [v(f[0]), v(f[2]), v(f[3])]]).collect(), ..obj(1, "post", [mid[0], mid[1]], 0.03, 0.03) }
        };
        let go = |objs: &[Obj]| look_ways(&robot, &mut crate::rl::Check::new(&robot, &xml, objs).unwrap(), &pre, q).map(|w| w.len());
        let level = mid[2] - kin::DESK_Z;
        assert_eq!((go(&[]), go(&[post(level + 0.01)]), go(&[post(0.40)])), (Some(2), Some(3), None));
    }

    #[test]
    fn finds_by_id_name_and_place() {
        let o = [obj(23, "tape", [0.37, 0.16], 0.08, 0.08), obj(9, "paper", [0.18, 0.2], 0.1, 0.1), obj(10, "paper", [0.27, 0.2], 0.1, 0.1)];
        assert_eq!(find(&o, &["O23"]).unwrap().id, o[0].id);
        assert_eq!(find(&o, &["Tape"]).unwrap().id, o[0].id);
        assert_eq!(find(&o, &["180", "210"]).unwrap().id, o[1].id);
        // 이름이 둘이면 번호를 달라고 하며 후보를 보여 준다
        let e = find(&o, &["paper"]).err().unwrap();
        assert!(e.contains("O9") && e.contains("O10"), "{e}");
        let twin = [o[0].clone(), Obj { n_obs: 9, ..obj(29, "tape", [0.375, 0.16], 0.08, 0.08) }];
        assert_eq!(find(&twin, &["tape"]).unwrap().id, 29);
        assert!(find(&o, &["cup"]).err().unwrap().contains("O23 tape"));
    }

    #[test]
    fn arrived_takes_the_same_name_when_the_id_was_merged() {
        let o = [obj(29, "tape", [0.373, 0.163], 0.08, 0.08), obj(5, "tube", [0.36, 0.16], 0.08, 0.08)];
        assert_eq!(arrived(&o, 23, "tape", [0.2, 0.0], [0.364, 0.160]).unwrap().id, 29);
        assert!(arrived(&o, 23, "tape", [0.2, 0.0], [0.24, 0.063]).is_none());
        assert!(arrived(&o[1..], 23, "tape", [0.2, 0.0], [0.364, 0.160]).is_none());
        // 30 mm 옮기기: 옛 자리에 그대로면 간 것이 아니고, 새 자리 둘레면 간 것이다. 제자리에서 돌리기는 자리가 같다
        let at = |x: f64, to: f64| arrived(&[obj(23, "tape", [x, 0.0], 0.08, 0.08)], 23, "tape", [0.25, 0.0], [to, 0.0]).is_some();
        assert!(!at(0.25, 0.28) && !at(0.255, 0.28) && at(0.272, 0.28) && at(0.29, 0.28) && at(0.253, 0.25));
    }

    #[test]
    fn a_later_task_follows_an_object_whose_id_was_merged() {
        let known: Known = [(17, (17, "tape".to_string(), [0.297, 0.228]))].into();
        let near = [obj(9, "tape", [0.297, 0.225], 0.08, 0.08), obj(3, "paper", [0.297, 0.228], 0.08, 0.08)];
        assert_eq!(now_id(&known, &near, 17), 9);
        assert_eq!(now_id(&known, &[obj(17, "tape", [0.1, 0.1], 0.08, 0.08), obj(9, "tape", [0.297, 0.225], 0.08, 0.08)], 17), 17);
        assert_eq!(now_id(&known, &[obj(9, "tape", [0.1, 0.1], 0.08, 0.08)], 17), 17, "멀면 잇지 않음");
    }

    #[test]
    fn ik_returns_the_asked_place() {
        let Ok(robot) = kin::load(&crate::calib::real_xml()) else { return };
        let q = [1655.0, 2300.0, 1800.0, 2750.0, 1115.0, 1855.0];
        let t = robot.tcp(&model_q(&robot, &q));
        let (p, e) = ik(&robot, [t.p[0], t.p[1], t.p[2] + 0.02], &t.r, &q);
        assert!(e < 0.002, "{e}");
        assert!((robot.tcp(&model_q(&robot, &p)).p[2] - t.p[2] - 0.02).abs() < 0.002);
    }

    #[test]
    fn askew_grasps_of_a_long_object_cost_more() {
        let o = obj(0, "toothpaste", [0.28, -0.03], 0.15, 0.015);
        let c = |u: [f64; 3], x: f64| json!({"close_dir": u, "tip_mm": [x, -30.0, 0.0]});
        let (a, d) = askew(&c([0.0, 1.0, 0.0], 280.0), &o);
        assert!(a < 1e-6 && d < 1e-9);
        let (a, d) = askew(&c([0.7071, 0.7071, 0.0], 310.0), &o);
        assert!((a - 40.5).abs() < 0.1 && (d - 0.027).abs() < 1e-6, "{a} {d}");
    }

    #[test]
    fn slide_is_the_jaw_margin_along_the_closing_axis() {
        let d = slide(&json!({"close_dir": [0.0, -1.0, 0.0], "margin_mm": 15.0})).unwrap();
        assert!((d[1] + 0.015).abs() < 1e-9 && d[0] == 0.0 && d[2] == 0.0);
        assert!(slide(&json!({"margin_mm": 15.0})).is_none());
    }

    #[test]
    fn times_keep_the_joint_speed() {
        let w: Vec<Way> = vec![("pre", [2387.0, 1300.0, 2800.0, 2810.0, 2072.0, 1503.0]), ("close", [2387.0, 1300.0, 2800.0, 2810.0, 2072.0, 1333.0])];
        let t = timed(&[2047.0, 1300.0, 2800.0, 2810.0, 2072.0, 1503.0], &w);
        // 회전 관절 340 틱을 그 SPEED 로, 집게 닫기는 GRIP_S
        assert!((t[0].0 - 340.0 / SPEED[0]).abs() < 1e-9 && (t[1].0 - t[0].0 - GRIP_S).abs() < 1e-9, "{t:?}");
        // 짧은 구간은 MIN_S
        let t = timed(&w[1].1, &[("lift", w[1].1)]);
        assert!((t[0].0 - MIN_S).abs() < 1e-9);
        // 문 채로는 HELD 배로, 길을 견주는 값은 빠르기와 상관없이
        let (a, mut b) = (w[1].1, w[1].1);
        b[0] -= 340.0;
        assert!((timed(&a, &[("over", b)])[0].0 - 340.0 / SPEED[0] / HELD).abs() < 1e-9 && (effort(&a, &[("over", b)]) - 340.0 / 533.0).abs() < 1e-9);
    }

    #[test]
    fn sweep_segments_skip_and_carry_the_target_while_held() {
        let Ok(robot) = kin::load(&crate::calib::real_xml()) else { return };
        let names = ["start", "up", "hover", "pre", "down", "close", "hold", "lift", "above", "lower", "open", "back", "hover", "up", "rest"];
        let w: Vec<Way> = names.iter().map(|n| (*n, UP)).collect();
        let (p, seg) = sweep_path(&robot, &w, -1);
        assert_eq!(seg[3], "pre → down");
        // 잡기 전: 놓인 대상(1)만 뺌, 쥔 동안: 둘 다 빼고 들 때 대상(0)을 집게에 매닮, 놓고 곧게 물러나는 동안 둘 다, 그 뒤: 옛 자리 대상(0)만 뺌
        assert_eq!((p.skip[3], p.carry[3], p.pad_desk[3]), ([1, -1], -1, PAD_DESK));
        assert_eq!((p.skip[6], p.carry[6]), ([0, 1], 0));
        assert_eq!((p.skip[7], p.carry[7], p.pad_desk[7]), ([0, 1], 0, 0.0));
        assert_eq!((p.skip[9], p.carry[9]), ([0, 1], -1));
        assert_eq!((p.skip[10], p.skip[13]), ([0, 1], [0, -1]));
        // 쉬는 자세를 떠나고 돌아오는 구간은 턱이 책상에 얹혀도 된다
        assert_eq!((p.pad_desk[0], p.pad_desk[1], p.pad_desk[13]), (PAD_DESK, 0.0, PAD_DESK));
    }
}
