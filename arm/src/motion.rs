//! 서보 쪽 동작 실행기 한 곳: 실물 서보 서버(`servo.rs`, 직렬 STS3215)와 쌍둥이 팔(`twin.rs`, 물리)이 같은 코드를 탄다.
//! 둘이 다른 것은 서보 줄([`Bus`]) 하나뿐이다.
//!
//! - 상태 포트(읽기): 요청 한 줄마다 `{"pos":[틱 6], "load":[부하 6], "hold":집게가 무엇에 막혀 물었나, "age":그 값을 읽은 지(s)}`(부하 0–1000, 빈손으로 끝까지 닫힌 것도 hold). `{"cmd":"state","t":<초>}` 면 그 시각의 보간 틱(카메라가 사진 찍은 시각의 자세). 그때의 age 는 마지막 읽기가 t 보다 얼마나 앞선 것인가(뒤에 읽은 것이 있으면 0).
//!   서보가 답하지 않는 동안(전원이 꺼짐) 자세는 마지막 값 그대로이고 age 만 커진다.
//!   동작 요청이 `"hold_id"`(쥐려는 · 들고 있는 기억 물체 번호, `pam-arm move`)를 실었으면 그 요청이 도는 동안과 그 뒤 물고 있는 동안 `"hold_id"` 를 함께 준다
//!   (`--live` 가 쥠 신호에 실어 지도가 그 물체를 든 것으로 잡게).
//! - 동작 포트: `{"keys":[[t 초, [틱 6]], ...], "torque_off_end": bool}` 한 줄 → 끝나면 `{"ok":..., "pos":[...]}` 한 줄.
//!   키를 멈추지 않고 이어 지나는 길([`goal_at`])을 50 Hz 마다 목표로 건다. 목표–실제 차이 · 부하가 STOP_ERR · STOP_LOAD(손목 돌림 ROLL_LOAD) 를 STOP_N 번 이어 넘거나 세게 미는데 안 움직이면(JAM_LOAD) 그 자리에 서고 남은 키를 버린다.
//!   줄이 달린 팔의 회전 관절이 당겨지면(SNAG_LOAD) 그보다 일찍 서서 온 길을 거꾸로 물러나고, 답에 `"pan_limit"`(걸린 틱)을 단다([`Arm::back_off`]).
//!   집게 실행기는 `pam-arm drive` 와 같은 차례: 닫는 키에서 집게가 막혀 멈추면 23 틱 더 조이고 0.3 s 뒤 토크 상한 70 % 로 쥔다.
//!   끝에 팔 관절이 0.2 s 동안 3 틱 안으로 멈출 때까지(1.5 s 까지) 기다린다. 마지막 키에 SHORT 넘게 모자란 채 섰으면 그 자리에 서고 `ok: false`.
//!   torque_off_end 면 그 뒤 토크를 끈다(쉬는 자세에서는 끈다).
//!   `"settle": false`(키 · 스트림의 `end`) 면 길이 끝나는 대로 답한다. FLOW_S 안에 오는 다음 키 요청은 마지막 목표에서 이어 간다(뒤처진 자리로 당겼다 다시 가지 않게).
//!   `"from": [틱 6]`(없어도 됨) = 이 길을 검사할 때 팔이 있던 자세. 지금 어느 팔 관절이든 SHORT 넘게 다르면 움직이지 않고 거절한다([`Arm::elsewhere`]).
//!   `"until_hold": true` 면 집게가 무엇을 물어 쥔 순간(빈손으로 끝까지 닫힌 것도, 들고 시작한 것은 빼고) 남은 시간을 기다리지 않고 답한다.
//!   스트림: `{"stream": true}` → `{"ok":true,"stream":true}`, 이어서 줄마다 `{"goal":[틱 6]}` → `{"ok":true,"pos":[...],"load":[...],"hold":물었나}`(정책이 50 Hz 로 보낸다, `rl.rs`).
//!   `{"read": true}` → 지금 관절값만. `{"end": true}` · 연결 끊김 · 0.3 s 동안 목표 없음이면 그 자리에 서고 끝난다. 한 번에 STREAM_STEP 틱보다 멀리 가지 않고 충돌 정지는 키 실행과 같다.
//!   멈춤: `{"stop": true}`(다른 연결에서) → `{"ok":true,"running":도는 동작이 있었나}`. 도는 키 동작은 길 위에서 HALT_S 에 걸쳐 서고 `ok: false` 로 끝난다(스트림은 그 자리에).
//!   도는 것이 없으면 HALT_NEXT 안에 오는 다음 동작을 시작하지 않는다. 키를 부른 쪽이 답 전에 떠나도(Ctrl-C) 같게 선다([`Caller`]).
//!   torque_off_end 인 동작(쉬러 가기)은 부른 쪽이 떠나도 끝까지 가서 토크를 끄고, 앞서 온 멈춤에도 시작한다. 도는 중에 온 stop 에는 선다.
//! - 동작 기록([`Arm::trace_to`] 폴더가 있으면, `pam-arm sysid` 가 읽는다): 요청마다 `<유닉스 ms>.jsonl`, 답의 "trace". 첫 줄 = 요청(시작 틱 · keys · 레지스터),
//!   그다음 목표를 걸 때마다 {tc 건 시각 s, cmd 건 틱 6, tr 읽은 시각 s(읽기 가운데), read 틱 6, load 부하 6(0–1000), grip 집게 실행기 상태, volt 집게 서보의 전압 V(실물)}, 정착도 같이, 끝 줄 = 답.
use serde_json::{Value, json};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// 충돌 정지: 목표–실제 틱 차이(22°) · 부하(0–1000) 문턱, 이어진 횟수. 80 · 600 · 3 일 때 실물에서 멈춘 20 번 가운데 18 번이 부하 200–460 의
/// 뒤처짐뿐이었다(가볍게 스침 · 빠른 손목 돌림). 막힌 채 버티는 것은 서보의 과부하 보호가 막는다
const STOP_ERR: f64 = 250.0;
const STOP_LOAD: u16 = 900;
const STOP_N: u32 = 10;
/// 손목 돌림의 부하 문턱: 손목 카메라의 줄이 당기면 서서히 커진다. 기록 3,400 여 개에서 평소에는 이어서 304 까지(한 번 432)였고, 줄이 턱 사이에 끼기
/// 직전에 644, 낀 뒤 1000 이었다(실물 2026-12-24)
const ROLL_LOAD: u16 = 450;
/// 막힘: 이만큼 미는데 STOP_N 번 읽는 동안 JAM_MOVE 틱도 안 움직인 팔 관절. 줄 · 물건에 걸려 힘으로만 버티는 것이다. 기록 3,429 개 가운데 16 개가
/// 이 문턱을 넘고, 15 개는 목표에 80 틱 넘게 못 미친 채 끝났다(실물 2026-12-24: 줄에 걸린 팔꿈치를 부하 1000 으로 몇 초 밀었다)
const JAM_LOAD: u16 = 650;
const JAM_MOVE: u16 = 12;
/// 전선 걸림(줄이 달린 팔의 회전 관절): 이만큼 밀면서 이만큼(틱) 넘게 뒤처진 것이 SNAG_N 번 이어지면 선다. 고무줄처럼 당기는 줄은 조금씩 따라오게 해서
/// 위의 문턱으로는 전원이 7 V 로 주저앉은 뒤에야 섰다. 기록 4,498 개(2026-12-25)에서 걸림 둘을 0.27 · 0.30 초 먼저(11.5 V) 세우고, 그 밖에 걸리는 다섯은
/// 위의 막힘 규칙이 이미 세우는 것이다. 다른 관절에 쓰면 된 동작이 6–12 개씩 선다
const SNAG_LOAD: u16 = 500;
const SNAG_ERR: u16 = 50;
const SNAG_N: usize = 5;
/// 걸린 뒤 물러나기: 회전 부하가 마지막으로 LOOSE 아래였던 데까지, 많아야 BACK 틱, BACK_SPEED 틱/s 로. 거침없이 도는 데 드는 부하는 900 틱/s 에서 332 까지(95 %)다
const LOOSE: u16 = 350;
const BACK: f64 = 200.0;
const BACK_SPEED: f64 = 300.0;
/// 다 간 키 동작에서 팔 관절이 마지막 목표에 이만큼(틱) 넘게 모자란 채 서 있으면 막혀 못 간 것. 실물 기록 3,703 개에서 막히지 않은 처짐은 43 까지였고,
/// 넘은 18 개는 모두 부하 450–1000 으로 밀며 서 있었거나(17) 전원이 꺼졌다(1). 되고 있던 것 가운데 새로 실패가 되는 것은 없다
pub(crate) const SHORT: f64 = 60.0;
/// 그때 답의 까닭 머리말(seq.rs 가 어느 단계인지 가릴 때 본다)
pub(crate) const SHORT_WHY: &str = "stopped short of the goal";
/// 집게 실행기(틱): 닫기 키 = 실제 각보다 CLOSE_KEY 넘게 닫는 키, 이 키에서 MOVED 넘게 닫힌 뒤에만 막힘을 본다(출발 지연을 닿음으로 보지 않게),
/// STILL(폴링 수, 틱) 안에 멈춰 있고 명령이 LAG 넘게 아래면 닿음 → SQUEEZE 더 조이고 0.3 s 뒤 HOLD_FRAC 토크로 쥔다(명령 = 지금 − HOLD_STEP).
/// 쥔 각보다 RELEASE 넘게 여는 키면 놓음
pub(crate) const CLOSE_KEY: f64 = 100.0;
/// 쥐려는 키는 끝까지 닫는다(1333). 이보다 덜 닫는 키는 미리 오므리는 것이라 물었는지 보지 않는다: 천천히 오므리는 집게는 명령보다 늘 13 틱 넘게
/// 뒤처져 막힌 것처럼 보인다(실물 기록에서 잘못 물었다고 한 18 번이 모두 목표 1477 이상이었고, 그중 하나는 70 % 힘으로 쥐다 펜을 놓쳤다, 2026-12-24)
pub(crate) const SHUT: f64 = 1400.0;
pub(crate) const MOVED: f64 = 20.0;
pub(crate) const STILL: (usize, u16) = (5, 7);
/// 스트림(정책)의 멈춤: 3 번 동안 7 틱 안. 5 번을 기다리면 테이프 벽을 물고 드는 중인데도 정책이 빈손으로 보고 0.02 초 먼저 벌렸다(실물 2026-12-24, 다섯 판).
/// 천천히 닫는 키 동작은 물지 않고도 이만큼 느려지므로 거기서는 쓰지 않는다
const STILL_STREAM: (usize, u16) = (3, 7);
/// 스트림: 집게 목표가 이만큼(칸) 이어서 LAG 넘게 아래일 때만 막힘을 본다. 서보는 명령 뒤 0.08 초를 서 있어서, 막 닫기 시작한 집게(1800 틱)를
/// 막힌 것으로 보고 도로 벌어진 판이 있었다(실물 2026-12-24)
const PRESS_N: u32 = 6;
const LAG: f64 = 13.0;
const SQUEEZE: f64 = 23.0;
pub(crate) const HOLD_STEP: f64 = 61.0;
pub const HOLD_FRAC: f64 = 0.7;
pub(crate) const RELEASE: f64 = 37.0;
/// 켜질 때, 읽은 집게 − 목표(서보는 GRIP_TICK0 아래의 목표를 거기로 자른다)가 이만큼(틱)을 넘으면 물체를 문 것. 이 차이 × 8 이 부하다.
/// 실물 기록: 빈손 6–11, 쥠은 하나 빼고 모두 14 위(2026-12-24 의 897 개)
const ADOPT: f64 = crate::held::SHUT_EMPTY;
/// 스트림: 목표 하나가 앞 목표에서 갈 수 있는 틱, 목표 없이 기다리는 시간
const STREAM_STEP: f64 = 60.0;
const STREAM_WAIT: Duration = Duration::from_millis(300);
/// 서보가 이만큼(s) 답이 없었으면 전원이 꺼졌던 것이라 그 자리에 다시 선다. 실물에서 세 번 1.6 초 꺼졌고, 그사이 목표는 앞서 가고 팔은 떨어졌는데
/// 답은 셋 다 됨이었다(한 번은 팔꿈치가 193 틱 모자란 채 토크가 풀려 있었다). 평소 읽기 사이는 0.045 초까지다
const SILENT: f64 = 0.5;
/// 이만큼(s) 기다려도 답이 없으면 그만둔다
const GONE: f64 = 3.0;
/// 정착하지 않고 끝난 동작을 다음 키 요청이 이어받는 시간(s)
const FLOW_S: f64 = 0.5;
/// 팔이 이만큼(s) 3 틱 안에 머물면 선 것
pub(crate) const STILL_S: f64 = 0.2;
/// 이어받은 동작 없이 이만큼(s) 지났는데 마지막 목표에 SHORT 넘게 모자란 채 서 있으면 막힌 것이다([`Arm::idle`])
const IDLE_S: f64 = 1.0;
/// 멈추라고 하면 가던 길 위에서 이만큼(s)에 걸쳐 고르게 느려져 선다: 900 틱/s 면 90 틱을 더 간다. 선 자리도 검사한 길 위다
const HALT_S: f64 = 0.2;
/// 도는 동작이 없을 때 온 멈춤은 이만큼(s) 안에 시작하려는 다음 동작을 세운다: 동작 사이에 셈하고 있던 프로그램이 멈춤을 놓치지 않게
const HALT_NEXT: f64 = 1.0;
/// 폴링 · 목표 갱신 주기(50 Hz)
const POLL: Duration = Duration::from_millis(20);

/// 서보 줄: 여섯 서보(ID 1–6, 6 = 집게)를 읽고 쓰는 방법. 실물 = 직렬 STS3215, 쌍둥이 = 물리 세계
pub trait Bus: Send {
    /// 여섯 서보의 위치(틱) · 부하(0–1000, 최대 토크의 천분율)
    fn read_all(&mut self) -> Option<([u16; 6], [u16; 6])>;
    /// 목표 위치(틱) 여섯을 한 번에
    fn sync_goal(&mut self, g: &[u16; 6]);
    /// 동작 시작: 속도 상한 없음, 목표 = at, 토크 켬
    fn enable(&mut self, at: &[u16; 6]);
    /// 모든 서보 토크 끔. 답: 꺼진 것을 확인하지 못한 서보(ID)
    fn disable(&mut self) -> Vec<u8>;
    /// 집게(6 번) 토크 상한(최대 토크의 몫)
    fn grip_limit(&mut self, frac: f64);
    /// 토크가 켜져 있으면 집게 서보에 지금 걸려 있는 목표(틱). 못 읽으면 Err
    fn grip_goal(&mut self) -> Result<Option<u16>, String> {
        Ok(None)
    }
    /// 집게 서보의 전압(V), 모르면 None
    fn volt(&self) -> Option<f64> {
        None
    }
    /// 손목 카메라의 줄이 달린 팔인가: 손목 돌림의 부하 문턱(ROLL_LOAD)은 실물에서 잰 값이라 거기서만 본다(쌍둥이 팔은 같은 동작에서 두 배쯤 나온다)
    fn has_cable(&self) -> bool {
        false
    }
}

/// 충돌 정지를 재는 셈: 문턱을 이어 넘은 횟수, 최근 STOP_N 번의 (틱, 부하)
#[derive(Default)]
pub(crate) struct Watch {
    cable: bool,
    bad: u32,
    /// 마지막으로 읽힌 때([`clock`])
    seen: Option<f64>,
    last: VecDeque<([u16; 6], [u16; 6])>,
    /// 줄이 달린 팔: 이 동작에서 지나온 (건 틱, 읽은 틱, 부하). 걸리면 이것을 거꾸로 밟는다
    path: Vec<Step>,
}
type Step = ([u16; 6], [u16; 6], [u16; 6]);

/// 회전 관절이 줄에 당겨지고 있나(SNAG_*)
fn snagged(path: &[Step]) -> bool {
    path.len() >= SNAG_N && path[path.len() - SNAG_N..].iter().all(|(c, p, l)| l[0] > SNAG_LOAD && c[0].abs_diff(p[0]) > SNAG_ERR)
}

/// 걸린 데서 물러나는 길(틱, 첫 것이 지금 자리): 걸었던 목표를 거꾸로. 읽은 자리가 아니라 목표를 밟는 까닭: 읽은 자리를 목표로 걸면 처진 만큼 더 낮게 지난다
fn way_out(path: &[Step]) -> Vec<[f64; 6]> {
    let Some((c, p, _)) = path.last() else { return vec![] };
    let pan = |x: &Step| x.0[0] as f64 - p[0] as f64;
    let side = (c[0] as f64 - p[0] as f64).signum();
    // 목표가 지금 자리를 아직 지나지 않았던 마지막 때
    let now = path.iter().rposition(|x| side * pan(x) <= 0.0).unwrap_or(0);
    let loose = path.iter().rposition(|x| x.2[0] < LOOSE).unwrap_or(0);
    let far = path[..=now].iter().rposition(|x| pan(x).abs() > BACK).map_or(0, |i| i + 1);
    // 서보는 목표를 0.08 초(4 칸) 늦게 따른다: 그때 읽은 자리는 네 칸 앞의 목표다
    let to = loose.saturating_sub(4).max(far).min(now);
    path[to..=now].iter().rev().map(|x| x.0.map(|t| t as f64)).collect()
}

impl Watch {
    /// 읽은 값 하나를 더하고, 서야 하면 까닭
    pub(crate) fn stop(&mut self, g: &[f64; 6], p: [u16; 6], l: [u16; 6]) -> Option<&'static str> {
        let err = (0..5).any(|i| (g[i] - p[i] as f64).abs() > STOP_ERR);
        self.bad = if err || l[..5].iter().any(|x| *x > STOP_LOAD) || self.cable && l[4] > ROLL_LOAD { self.bad + 1 } else { 0 };
        self.last.push_back((p, l));
        if self.last.len() > STOP_N as usize {
            self.last.pop_front();
        }
        let jam = self.last.len() == STOP_N as usize && (0..5).any(|i| {
            let at = || self.last.iter().map(|x| x.0[i]);
            self.last.iter().all(|x| x.1[i] > JAM_LOAD) && at().max() <= at().min().map(|m| m + JAM_MOVE)
        });
        if self.bad >= STOP_N { Some("collision stop") } else if jam { Some("collision stop (jammed)") } else { None }
    }
}

/// 스트림이 이어 가는 것: 지금 목표, 닫기 시작한 집게 자리, 세게 닫으라고 한 칸 수
pub(crate) struct Flow {
    pub(crate) g: [f64; 6],
    open: f64,
    press: u32,
}
impl Flow {
    pub(crate) fn new(p: &[u16; 6]) -> Flow {
        Flow { g: p.map(|x| x as f64), open: p[5] as f64, press: 0 }
    }
}

/// 집게 실행기 상태
#[derive(Clone, Copy, PartialEq, Debug)]
enum Phase {
    Free,
    /// 닿은 각과 그 시각([`clock`])
    Squeeze(f64, f64),
    Hold(f64),
}

thread_local! {
    /// 이 스레드의 가상 시계(s): 기다림 없이 물리와 맞물려 돌릴 때(rlbench.rs)만 Some
    pub static CLOCK: std::cell::Cell<Option<f64>> = const { std::cell::Cell::new(None) };
}
/// 흐른 시간을 재는 시계(s): 가상 시계가 있으면 그것, 없으면 벽시계
pub fn clock() -> f64 {
    static T0: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    CLOCK.get().unwrap_or_else(|| T0.get_or_init(Instant::now).elapsed().as_secs_f64())
}

pub fn now() -> f64 {
    crate::source::now()
}

/// 서보 서버 하나: 서보 줄 + 마지막 읽은 값 · 최근 자세 고리 · 집게 실행기 · 기록 파일
pub struct Arm<B: Bus> {
    bus: Mutex<B>,
    /// 마지막 읽은 (위치, 부하)와 최근 4 s 자세(시각, 틱)
    cur: Mutex<Option<([u16; 6], [u16; 6])>>,
    ring: Mutex<VecDeque<(f64, [u16; 6])>>,
    log: Mutex<std::fs::File>,
    grip: Mutex<(Phase, VecDeque<u16>)>,
    /// 동작 기록 폴더(없으면 기록하지 않음)와 기록 첫 줄에 넣을 서보 레지스터
    trace: Mutex<(Option<std::path::PathBuf>, Value)>,
    /// 지금 도는 동작 요청이나 아직 문 채 끝난 요청이 실은 hold_id(쥐려는 · 들고 있는 기억 물체 번호)
    hold_id: Mutex<Option<u64>>,
    /// 요청이 `"grasps": false`(손끝을 다물어 밀기만 함): 지금 요청 · 지금의 쥠이 시작된 요청. 다물던 턱이 물체 모서리에 걸려도 문 것이 아니다
    pushes: [AtomicBool; 2],
    /// 지금 미는 세기 · 지난 부하 합(ease_off)
    push: Mutex<(f64, f64)>,
    /// 동작 요청 하나가 도는 동안 잠긴다: 둘이 함께 돌면 목표가 두 길 사이를 오간다
    busy: Mutex<()>,
    /// 정착하지 않고 끝난 동작의 (끝난 시각, 마지막 목표)
    flow: Mutex<Option<(f64, [f64; 6])>>,
    /// 정착하지 않고 끝난 마지막 동작이 답한 (자리, 목표): 답한 뒤에도 팔은 그 목표까지 마저 간다
    went: Mutex<Option<([u16; 6], [f64; 6])>>,
    /// (동작이 도는 중인가, `{"stop": true}` 가 온 시각([`clock`]). 도는 동작이 보면 지운다)
    halt: Mutex<(bool, Option<f64>)>,
}

/// 키 요청이 끝나는 방법
#[derive(Clone, Copy)]
pub struct End {
    pub torque_off: bool,
    /// 팔이 멈추기를 기다린다
    pub settle: bool,
    /// 집게가 쥐면 바로 끝난다
    pub until_hold: bool,
}
impl End {
    pub fn of(req: &Value) -> End {
        End { torque_off: req["torque_off_end"] == true, settle: req["settle"] != false, until_hold: req["until_hold"] == true }
    }
}

/// 키 사이를 곧게 잇는 길을 이만큼(s)의 창으로 고르게 섞는다: 키에서 서지 않고 지나가고, 처음과 끝에서만 부드럽게 출발하고 선다.
/// 빠르기는 키 사이 평균을 넘지 않는다. 방향이 바뀌는 키는 BLEND × 속도 변화 × 0.074 만큼 안쪽으로 돈다(900 틱/s 가 멈출 때 8 틱, 되돌아갈 때 16 틱). 가속은 속도 변화 × 2 / BLEND 까지:
/// 900 틱/s 로 15000 틱/s² 이라 서보의 25400 안이다.
pub const BLEND: f64 = 0.12;
/// 마지막 키의 시각 뒤로 길이 끝날 때까지(s). 집게는 팔보다 BLEND / 2 늦게: 팔이 거의 선 뒤에 닫거나 벌리기 시작한다
pub const TAIL: f64 = 1.5 * BLEND;

/// 시작 틱 p0 에서 키를 곧게 이은 길의 시각 t 자리
fn line(p0: &[f64; 6], keys: &[(f64, [f64; 6])], t: f64) -> [f64; 6] {
    let (mut start, mut t_prev) = (*p0, 0.0);
    for (tk, tgt) in keys {
        if t < *tk {
            let a = ((t - t_prev) / (tk - t_prev)).clamp(0.0, 1.0);
            return std::array::from_fn(|i| start[i] + a * (tgt[i] - start[i]));
        }
        start = *tgt;
        t_prev = *tk;
    }
    start
}

/// 키 요청의 시각 t 목표(틱): 곧은 길을 창(1 − cos)으로 섞은 것([`Arm::run_from`] 이 거는 값)
pub fn goal_at(p0: &[f64; 6], keys: &[(f64, [f64; 6])], t: f64) -> [f64; 6] {
    const N: usize = 16;
    let (mut g, mut all) = ([0.0; 6], 0.0);
    for i in 0..N {
        let a = (i as f64 + 0.5) / N as f64;
        let w = 1.0 - (std::f64::consts::TAU * a).cos();
        let (arm, jaw) = (line(p0, keys, t - a * BLEND), line(p0, keys, t - (a + 0.5) * BLEND));
        (0..6).for_each(|k| g[k] += w * if k < 5 { arm[k] } else { jaw[k] });
        all += w;
    }
    g.map(|x| x / all)
}

/// 쉬러 가는 동작의 마지막 이만큼(틱)은 고르게 줄여 멈추며 내려앉는다. 가속을 푼 뒤 책상까지 다 빠르게 가서 내려찍었다
/// (끝 60 틱에 드는 속도: 2026-12-24 초당 428 틱, 12-25 816 틱)
const LAND: f64 = 400.0;

/// 쉬러 가는 키의 끝을 부드럽게: 마지막 구간의 끝 [`LAND`] 틱에서 속도를 0 까지 줄인다. 목표는 그대로이고 LAND ÷ 속도만큼 늦게 닿는다
fn land(p0: &[f64; 6], keys: &[(f64, [f64; 6])]) -> Vec<(f64, [f64; 6])> {
    let mut out = keys.to_vec();
    let Some((t1, end)) = out.pop() else { return out };
    let (t0, from) = out.last().copied().unwrap_or((0.0, *p0));
    let far = (0..5).map(|j| (end[j] - from[j]).abs()).fold(0.0, f64::max);
    if far < 1.0 || t1 <= t0 {
        return keys.to_vec();
    }
    // 마지막 구간에서 그대로 가는 몫, 줄이는 데 걸리는 시간
    let part = 1.0 - LAND.min(far) / far;
    let (cut, slow) = (t0 + (t1 - t0) * part, 2.0 * (t1 - t0) * (1.0 - part));
    const N: usize = 8;
    out.extend((0..=N).filter(|&i| i > 0 || part > 0.0).map(|i| {
        let u = i as f64 / N as f64;
        let k = part + (1.0 - part) * (1.0 - (1.0 - u).powi(2));
        (cut + u * slow, std::array::from_fn(|j| from[j] + k * (end[j] - from[j])))
    }));
    out
}

/// 여섯 서보의 부하 합이 이만큼 되면 덜 세게 민다. 합이 2400 을 넘은 세 번 모두 전원이 주저앉아 여섯 서보가 함께 1.6 초 꺼지고 팔이 떨어졌고,
/// 2000 까지는 기록 2297 개에서 한 번도 없었다(실물 2026-12-24)
const POWER: f64 = 1800.0;

/// (세기 0–1, 지난 부하 합) → 다음에 밀 세기. 서보가 0.08 초(4 칸) 늦게 답하므로 지금처럼 커지면 될 합을 보고 POWER 를 넘을 만큼 미리 줄이고,
/// 아래면 천천히(0.4 초에 처음까지) 되돌린다
fn ease_off((k, was): (f64, f64), load: &[u16; 6]) -> (f64, f64) {
    let sum: f64 = load.iter().map(|&l| l as f64).sum();
    let soon = sum + 4.0 * (sum - was).clamp(0.0, 200.0);
    let next = if sum > POWER * 0.7 && soon > POWER { (k * POWER / soon).max(0.2) } else { (k + 0.05).min(1.0) };
    (next, sum)
}

/// 목표(틱, 소수) → 서보가 받는 정수 틱(0–4095)
fn goal_ticks(g: &[f64; 6]) -> [u16; 6] {
    g.map(|t| t.round().clamp(0.0, 4095.0) as u16)
}

/// 동작 하나의 기록 파일(모듈 설명)
struct Trace {
    path: std::path::PathBuf,
    w: Option<std::io::BufWriter<std::fs::File>>,
    t0: Instant,
}

impl Trace {
    fn open(dir: Option<&std::path::Path>, head: Value) -> Trace {
        let path = dir.map_or_else(Default::default, |d| d.join(format!("{}.jsonl", (now() * 1000.0) as u64)));
        let w = dir.and_then(|d| std::fs::create_dir_all(d).ok()).and_then(|_| std::fs::File::create(&path).ok()).map(std::io::BufWriter::new);
        let mut t = Trace { path, w, t0: Instant::now() };
        t.line(&head);
        t
    }
    fn line(&mut self, v: &Value) {
        if let Some(w) = &mut self.w {
            let _ = writeln!(w, "{v}");
        }
    }
    fn t(&self) -> f64 {
        self.t0.elapsed().as_secs_f64()
    }
    /// 목표 한 번: 건 시각 · 틱, 읽은 시각(읽기 가운데) · 틱 · 부하, 집게 실행기 상태
    fn row(&mut self, tc: f64, cmd: &[u16; 6], tr: f64, read: &([u16; 6], [u16; 6]), grip: Phase, volt: Option<f64>) {
        if self.w.is_none() {
            return;
        }
        let g = match grip {
            Phase::Free => "free",
            Phase::Squeeze(..) => "squeeze",
            Phase::Hold(_) => "hold",
        };
        self.line(&json!({"tc": (tc * 1e4).round() / 1e4, "cmd": cmd, "tr": (tr * 1e4).round() / 1e4, "read": read.0, "load": read.1, "grip": g, "volt": volt}));
    }
    /// 끝 줄(답)을 쓰고 닫아 답에 경로를 단다
    fn close(mut self, mut answer: Value) -> Value {
        self.line(&json!({"end": answer}));
        if let Some(w) = self.w.take() {
            if w.into_inner().ok().and_then(|f| f.sync_all().ok()).is_some() {
                answer["trace"] = json!(self.path.to_string_lossy());
            }
        }
        answer
    }
}

/// 답 한 줄을 한 번에 보낸다: 조각내 쓰면 다음 조각이 상대의 확인을 40 ms 까지 기다린다(실물 정책이 50 Hz 대신 22 Hz 로 돌던 까닭)
fn say(w: &mut TcpStream, v: &Value) -> std::io::Result<()> {
    w.write_all(format!("{v}\n").as_bytes())
}

/// 키를 부른 쪽의 연결: 답을 기다리는 동안 떠났나
struct Caller<'a> {
    s: &'a TcpStream,
    /// 상대가 보내기를 닫은 뒤로 본 횟수
    shut: u32,
}
impl Caller<'_> {
    /// 보내기만 닫고 답을 기다리는 것(`nc -N`)과 아주 떠난 것(Ctrl-C)은 읽어서는 같다. 빈칸 하나를 보내 보면 떠난 쪽만 오류로 답한다
    /// (답 앞의 빈칸은 JSON 이 건너뛴다)
    fn left(&mut self) -> bool {
        let s = self.s;
        if s.set_nonblocking(true).is_err() {
            return false;
        }
        let gone = match s.peek(&mut [0]) {
            Ok(0) => {
                self.shut += 1;
                let sent = if self.shut % 10 == 1 { { s }.write(b" ").map(drop) } else { Ok(()) };
                sent.is_err_and(|e| e.kind() != std::io::ErrorKind::WouldBlock) || s.take_error().is_ok_and(|e| e.is_some())
            }
            Ok(_) => false,
            Err(e) => !matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted),
        };
        let _ = s.set_nonblocking(false);
        gone
    }
}

/// 카메라 줄이 걸리지 않는 손목 돌림(kin::ROLL)의 양 끝(틱). 도구와 같은 관절 영점(calib::default_path)을 거친다: 영점이 38 틱이라 그것 없이는
/// 도구가 계획한 아래 끝을 거절하고 위 끝을 38 틱 넘겨 준다
fn roll_ends() -> (f64, f64) {
    static ENDS: std::sync::OnceLock<(f64, f64)> = std::sync::OnceLock::new();
    *ENDS.get_or_init(|| {
        let zero = std::fs::read(crate::calib::default_path()).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()).and_then(|v| v["joint_offset_rad"][4].as_f64()).unwrap_or(0.0);
        let k = |r: f64| kin::ticks_from_model(&[0.0, 0.0, 0.0, 0.0, zero, 0.0], &[0.0, 0.0, 0.0, 0.0, r, 0.0])[4];
        (k(kin::ROLL.0), k(kin::ROLL.1))
    })
}
/// 손목 돌림 목표(틱)가 그 안인가. 반올림 · 처짐 바로잡기 몫으로 20 틱 너그럽게
fn roll_ok(t: f64) -> bool {
    (roll_ends().0 - 20.0..=roll_ends().1 + 20.0).contains(&t)
}

impl<B: Bus + 'static> Arm<B> {
    pub fn new(bus: B, log: std::fs::File) -> Arc<Arm<B>> {
        Arc::new(Arm {
            bus: Mutex::new(bus),
            cur: Mutex::new(None),
            ring: Mutex::new(VecDeque::new()),
            log: Mutex::new(log),
            grip: Mutex::new((Phase::Free, VecDeque::new())),
            trace: Mutex::new((None, Value::Null)),
            hold_id: Mutex::new(None),
            pushes: Default::default(),
            push: Mutex::new((1.0, 0.0)),
            busy: Mutex::new(()),
            flow: Mutex::new(None),
            went: Mutex::new(None),
            halt: Mutex::new((false, None)),
        })
    }

    /// 동작 요청마다 dir 에 기록(모듈 설명), 첫 줄에 서보 레지스터 regs
    pub fn trace_to(&self, dir: std::path::PathBuf, regs: Value) {
        *self.trace.lock().unwrap() = (Some(dir), regs);
    }

    fn open_trace(&self, mut head: Value) -> Trace {
        let t = self.trace.lock().unwrap();
        head["registers"] = t.1.clone();
        head["unix"] = json!(now());
        Trace::open(t.0.as_deref(), head)
    }

    /// 서보 줄을 직접 쓸 때(실물 서버가 시작할 때 레지스터를 읽는 것)
    pub fn bus(&self) -> MutexGuard<'_, B> {
        self.bus.lock().unwrap()
    }

    pub fn log(&self, s: &str) {
        let _ = writeln!(self.log.lock().unwrap(), "{:.3} {s}", now());
    }

    /// 여섯 서보를 읽어 마지막 값 · 자세 고리에 넣는다
    pub fn read(&self) -> Option<([u16; 6], [u16; 6])> {
        let r = self.bus.lock().unwrap().read_all();
        if let Some((p, _)) = r {
            *self.cur.lock().unwrap() = r;
            let mut g = self.ring.lock().unwrap();
            g.push_back((now(), p));
            while g.len() > 200 {
                g.pop_front();
            }
        }
        r
    }

    /// 시각 t 의 자세(앞뒤 읽기 사이 보간)
    fn state_at(&self, t: f64) -> Option<[f64; 6]> {
        let g = self.ring.lock().unwrap();
        let mut prev: Option<&(f64, [u16; 6])> = None;
        for e in g.iter() {
            if e.0 >= t {
                return Some(match prev {
                    Some(p) if e.0 > p.0 => {
                        let a = (t - p.0) / (e.0 - p.0);
                        std::array::from_fn(|k| p.1[k] as f64 + a * (e.1[k] as f64 - p.1[k] as f64))
                    }
                    _ => e.1.map(|x| x as f64),
                });
            }
            prev = Some(e);
        }
        prev.map(|p| p.1.map(|x| x as f64))
    }

    /// 집게 명령 g5(틱)를 실행기에 거쳐 낸다. p5 = 지금 집게, closing = 닫기 키, a5 = 이 키 시작 때 실제 집게
    pub(crate) fn grip_exec(&self, g5: f64, p5: u16, closing: bool, a5: f64, (n, still_in): (usize, u16)) -> f64 {
        let mut st = self.grip.lock().unwrap();
        let p = p5 as f64;
        match st.0 {
            Phase::Free => {
                st.1.push_back(p5);
                while st.1.len() > n {
                    st.1.pop_front();
                }
                let still = st.1.len() == n && st.1.iter().max().unwrap() - st.1.iter().min().unwrap() < still_in;
                if closing && a5 - p > MOVED && still && g5 < p - LAG {
                    st.0 = Phase::Squeeze(p, clock());
                    st.1.clear();
                    self.pushes[1].store(self.pushes[0].load(Relaxed), Relaxed);
                    drop(st);
                    self.log(&format!("gripper_contact {p5}"));
                }
                g5
            }
            Phase::Squeeze(ac, _) | Phase::Hold(ac) if g5 > ac + RELEASE => {
                let was_hold = matches!(st.0, Phase::Hold(_));
                st.0 = Phase::Free;
                st.1.clear();
                drop(st);
                if was_hold {
                    self.bus.lock().unwrap().grip_limit(1.0);
                }
                self.log("gripper_release");
                g5
            }
            Phase::Squeeze(ac, t0) => {
                if clock() - t0 >= 0.3 {
                    st.0 = Phase::Hold(ac);
                    drop(st);
                    self.bus.lock().unwrap().grip_limit(HOLD_FRAC);
                    self.log(&format!("gripper_hold {p5}"));
                }
                g5.max(ac - SQUEEZE)
            }
            Phase::Hold(_) => g5.max(p - HOLD_STEP),
        }
    }

    /// 지금 자리 p 에 서는 목표. 물고 있으면 집게는 계속 조인다: 지금 자리를 목표로 걸면 쥐는 힘이 0 이 되어 물체가 빠진다
    fn stay(&self, p: &[u16; 6]) -> [u16; 6] {
        let mut g = *p;
        if self.holds() {
            g[5] = p[5].saturating_sub(HOLD_STEP as u16);
        }
        g
    }

    /// 집게가 물체를 물고 있나
    pub(crate) fn holds(&self) -> bool {
        matches!(self.grip.lock().unwrap().0, Phase::Squeeze(..) | Phase::Hold(_))
    }

    /// 서버가 켜질 때 한 번(읽은 뒤): 앞의 서버가 쥔 채 끝났으면 서보는 아직 그 목표로 조이고 있다. 그 쥠을 이어받지 않으면 빈손으로 알고
    /// 쉬러 가며 벌려 떨어뜨린다
    pub fn adopt(&self) -> Result<bool, String> {
        let Some(goal) = self.bus.lock().unwrap().grip_goal()? else { return Ok(false) };
        let (p, load) = self.cur.lock().unwrap().ok_or("no joint reading yet")?;
        if p[5] as f64 - (goal as f64).max(kin::GRIP_TICK0) > ADOPT {
            self.grip.lock().unwrap().0 = Phase::Hold(p[5] as f64);
            self.bus.lock().unwrap().grip_limit(HOLD_FRAC);
            self.log(&format!("gripper_hold {} taken over (goal {goal}, load {})", p[5], load[5]));
            return Ok(true);
        }
        Ok(false)
    }

    /// 조이기를 마치고 쥔 채인가
    pub(crate) fn gripped(&self) -> bool {
        matches!(self.grip.lock().unwrap().0, Phase::Hold(_))
    }

    /// 답: 정말 보낸 틱(부하에 따라 당긴 것)
    pub(crate) fn set_goal(&self, g: &[f64; 6]) -> [u16; 6] {
        // 서보의 힘은 남은 차이에 비례한다: 모든 관절의 차이를 같은 비율로 줄이면 멈추지 않고 덜 세게 민다.
        // 물고 있는 집게는 그대로 둔다: 줄이면 쥔 물체가 빠지고(실물 2026-12-25: 전선에 걸린 팔에서 쥐는 부하 312 → 196), 선 뒤에는 그 힘이 다음 동작까지 남는다
        let c = *self.cur.lock().unwrap();
        let k = {
            let mut k = self.push.lock().unwrap();
            *k = c.map_or((1.0, 0.0), |c| ease_off(*k, &c.1));
            k.0
        };
        let soft = if self.holds() { 5 } else { 6 };
        let g = c.map_or(*g, |c| std::array::from_fn(|i| c.0[i] as f64 + if i < soft { k } else { 1.0 } * (g[i] - c.0[i] as f64)));
        let g = goal_ticks(&g);
        self.bus.lock().unwrap().sync_goal(&g);
        g
    }

    /// 읽고 기록에 한 줄(목표 cmd 를 tc 에 건 뒤)
    fn read_traced(&self, tr: &mut Trace, tc: f64, cmd: &[u16; 6]) -> Option<([u16; 6], [u16; 6])> {
        let r0 = tr.t();
        let r = self.read()?;
        tr.row(tc, cmd, 0.5 * (r0 + tr.t()), &r, self.grip.lock().unwrap().0, self.bus.lock().unwrap().volt());
        Some(r)
    }

    pub(crate) fn watch(&self) -> Watch {
        Watch { cable: self.bus.lock().unwrap().has_cable(), ..Default::default() }
    }

    /// 목표 g 를 걸고 읽어 충돌 정지를 본다([`Watch`]). 멈췄으면 답 JSON
    fn guard(&self, g: &[f64; 6], watch: &mut Watch, at: &str, tr: &mut Trace) -> Option<Value> {
        let tc = tr.t();
        // 답이 없는 동안에는 목표를 더 밀고 가지 않는다
        let sent = if watch.seen.is_none_or(|t| clock() - t < SILENT) { self.set_goal(g) } else { goal_ticks(g) };
        let r = self.read_traced(tr, tc, &sent);
        if let Some(why) = self.silence(&mut watch.seen, r.map(|r| r.0)) {
            return Some(json!({"ok": false, "why": format!("{why} ({at})"), "pos": self.cur.lock().unwrap().map(|c| c.0)}));
        }
        let (p, l) = r?;
        if watch.cable {
            watch.path.push((sent, p, l));
            if snagged(&watch.path) {
                return Some(self.back_off(&watch.path, at, tr));
            }
        }
        let stop = watch.stop(g, p, l)?;
        self.set_goal(&self.stay(&p).map(|x| x as f64));
        let err: [i32; 6] = std::array::from_fn(|i| (g[i] - p[i] as f64).round() as i32);
        let why = format!("{stop} {at} err {} load {} per-joint err {err:?} load {l:?}", err[..5].iter().map(|e| e.abs()).max().unwrap_or(0), l[..5].iter().max().unwrap_or(&0));
        self.log(&why);
        Some(json!({"ok": false, "why": why, "pos": p}))
    }

    /// 회전 관절이 줄에 걸렸다: 온 길을 거꾸로 밟아 힘이 풀리는 데로 물러나 선다. 방금 지나온 길이라 다시 검사하지 않는다. 쥔 것은 계속 조인다. 답 JSON
    fn back_off(&self, path: &[Step], at: &str, tr: &mut Trace) -> Value {
        let (_, p, l) = path[path.len() - 1];
        let way = way_out(path);
        self.log(&format!("pan held back {at} at {} (load {}): backing off over {} goals", p[0], l[0], way.len()));
        let mut t = 0.0;
        let keys: Vec<(f64, [f64; 6])> = way.windows(2).map(|w| { t += (0..5).map(|i| (w[1][i] - w[0][i]).abs()).fold(1.0, f64::max) / BACK_SPEED; (t, w[1]) }).collect();
        let jaw = if self.holds() { kin::GRIP_TICK0 } else { p[5] as f64 };
        let (mut watch, mut caught) = (self.watch(), "");
        let t0 = Instant::now();
        loop {
            let el = t0.elapsed().as_secs_f64();
            let mut g = goal_at(&way[0], &keys, el);
            let p5 = self.cur.lock().unwrap().map_or(p[5], |c| c.0[5]);
            g[5] = self.grip_exec(jaw, p5, false, p5 as f64, STILL);
            let tc = tr.t();
            let sent = self.set_goal(&g);
            let r = self.read_traced(tr, tc, &sent);
            if let Some(why) = self.silence(&mut watch.seen, r.map(|r| r.0)) {
                return json!({"ok": false, "why": format!("{why} (backing off from the camera cable)"), "pos": self.cur.lock().unwrap().map(|c| c.0), "pan_limit": p[0]});
            }
            if let Some((p, l)) = r {
                watch.path.push((sent, p, l));
                if snagged(&watch.path) || watch.stop(&g, p, l).is_some() {
                    self.set_goal(&self.stay(&p).map(|x| x as f64));
                    caught = ", where it was caught again";
                    break;
                }
            }
            if el >= t + TAIL {
                break;
            }
            std::thread::sleep(POLL);
        }
        let end = self.cur.lock().unwrap().map_or(p, |c| c.0);
        let why = format!("the pan was held back {at} at tick {} (load {}), most likely by the camera cable; the arm backed off the way it came to {}{caught}, with the torque on. Go there another way, or free the cable", p[0], l[0], end[0]);
        self.log(&why);
        json!({"ok": false, "why": why, "pos": end, "pan_limit": p[0]})
    }

    /// 서보의 침묵을 잰다. 오래 답이 없다가 읽혔으면 그 자리에 토크를 켜고(전원이 꺼지면 토크도 풀린다) 까닭, 아주 답이 없어도 까닭
    fn silence(&self, seen: &mut Option<f64>, p: Option<[u16; 6]>) -> Option<String> {
        let now = clock();
        let quiet = now - *seen.get_or_insert(now);
        let why = match p {
            Some(p) => {
                *seen = Some(now);
                if quiet < SILENT {
                    return None;
                }
                self.bus.lock().unwrap().enable(&self.stay(&p));
                format!("the servos did not answer for {quiet:.1} s (the power dipped?); the arm holds where it is now")
            }
            None if quiet < GONE => return None,
            None => format!("the servos have not answered for {quiet:.1} s: check their power and cable"),
        };
        self.log(&why);
        Some(why)
    }

    /// 계획이 시작한다고 본 자세 from 과 지금 자세 p 가 SHORT 넘게 다르면 까닭. 앞 동작이 정착하지 않고 끝났으면 그 답의 자리에서 목표까지 마저
    /// 간 것은 다른 것이 아니다(실물: 정책이 끝난 뒤 334 틱까지 더 갔다). 집게는 보지 않는다: 문 물체 · 미리 오므림에 따라 다르다
    fn elsewhere(&self, from: &[f64; 6], p: &[u16; 6]) -> Option<String> {
        let went = *self.went.lock().unwrap();
        let (j, d) = (0..5)
            .filter(|&j| {
                !went.is_some_and(|(q, g)| {
                    let q = q[j] as f64;
                    let on_way = |x: f64| (q.min(g[j]) - SHORT..=q.max(g[j]) + SHORT).contains(&x);
                    on_way(from[j]) && on_way(p[j] as f64)
                })
            })
            .map(|j| (j, (from[j] - p[j] as f64).abs()))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .filter(|x| x.1 > SHORT)?;
        let why = format!("the arm is not where this motion was planned from: joint {} is {d:.0} ticks away (something else moved it, or it sagged without power); the arm did not move, plan again", j + 1);
        self.log(&why);
        Some(why)
    }

    /// 부른 쪽 연결도 시작 자세도 없는 키 실행(시험)
    #[cfg(test)]
    pub fn run_keys(&self, keys: &[(f64, [f64; 6])], how: End) -> Value {
        self.run_from(keys, how, None, &mut || false)
    }

    /// 멈추라고 했나(한 번 보면 지운다)
    fn asked(&self) -> bool {
        self.halt.lock().unwrap().1.take().is_some()
    }

    /// 도는 동작에 멈춤을 건다. 답: 도는 것이 있었나
    fn stop(&self) -> bool {
        let mut h = self.halt.lock().unwrap();
        h.1 = Some(clock());
        h.0
    }

    /// 동작 하나를 시작해도 되나: 방금(HALT_NEXT) 멈추라고 했으면 아니다. 토크를 끄며 끝나는 것(home, 쉬러 가기)은 된다: 멈춘 팔을 내려놓는 길이다
    fn begin(&self, home: bool) -> bool {
        let mut h = self.halt.lock().unwrap();
        h.0 = !h.1.take().is_some_and(|t| clock() - t < HALT_NEXT) || home;
        h.0
    }

    /// 키 실행(모듈 설명). from 을 주면 팔이 거기 있을 때만 움직이고, left(부른 쪽이 떠났나)가 참이 되면 멈춘다.
    /// 토크를 끄며 끝나는 동작은 부른 쪽이 떠나도 끝까지 간다: 도중에 서면 팔이 토크를 켠 채 공중에 남는다
    fn run_from(&self, keys: &[(f64, [f64; 6])], how: End, from: Option<[f64; 6]>, left: &mut dyn FnMut() -> bool) -> Value {
        // 카메라 줄이 걸리는 데까지 손목을 돌리는 명령은 움직이기 전에 거절한다(어느 도구가 보내든)
        if self.bus.lock().unwrap().has_cable() {
            if let Some((_, q)) = keys.iter().find(|(_, q)| !roll_ok(q[4])) {
                return json!({"ok": false, "why": format!("wrist roll {} would catch the camera cable; the arm did not move", q[4])});
            }
        }
        let Some((p0, _)) = self.read() else { return json!({"ok": false, "why": "read fail"}) };
        if let Some(why) = from.and_then(|f| self.elsewhere(&f, &p0)) {
            return json!({"ok": false, "why": why, "pos": p0});
        }
        *self.went.lock().unwrap() = None;
        let mut at = self.stay(&p0);
        // 움직이던 팔은 가던 목표에서 이어 간다
        let mut from = p0.map(|x| x as f64);
        if let Some((_, g)) = self.flow.lock().unwrap().take().filter(|f| clock() - f.0 < FLOW_S) {
            for i in 0..5 {
                from[i] = g[i].clamp(from[i] - STOP_ERR / 2.0, from[i] + STOP_ERR / 2.0);
                at[i] = goal_ticks(&from)[i];
            }
        }
        let soft = if how.torque_off { land(&from, keys) } else { keys.to_vec() };
        let keys = &soft[..];
        self.bus.lock().unwrap().enable(&at);
        let mut tr = self.open_trace(json!({"start": p0, "keys": keys, "torque_off_end": how.torque_off, "settle": how.settle, "until_hold": how.until_hold}));
        let mut watch = self.watch();
        let t0 = tr.t0;
        let (mut a5, mut closing) = (from[5], false);
        // 든 채 시작했으면 그것을 놓은 뒤에 문 것만 센다(until_hold)
        let mut free = false;
        // 멈추기 시작한 시각과 까닭
        let mut halt: Option<(f64, &str)> = None;
        for (k, (tk, tgt)) in keys.iter().enumerate() {
            // 집게 목표가 앞 키와 같으면 같은 닫기가 이어지는 것: 집게는 키보다 0.1 초쯤 늦게 닿는다(실물 펜, 2026-12-24)
            if !(closing && k > 0 && tgt[5] == keys[k - 1].1[5]) {
                a5 = self.cur.lock().unwrap().map_or(from[5], |c| c.0[5] as f64);
                closing = tgt[5] < a5 - CLOSE_KEY && tgt[5] < SHUT;
            }
            // 이 키의 몫은 집게가 닿을 때까지(마지막 키는 길이 끝날 때까지)
            let end = tk + if k + 1 == keys.len() && how.settle { TAIL } else { BLEND };
            loop {
                let t = t0.elapsed().as_secs_f64();
                let asked = self.asked();
                if halt.is_none() {
                    halt = if asked { Some((t, "stopped by request")) } else if !how.torque_off && left() { Some((t, "the program that asked for this motion is gone")) } else { None };
                }
                // 멈추는 동안 길의 시계가 고르게 느려져 선다
                let el = halt.map_or(t, |(h, _)| { let d = (t - h).min(HALT_S); h + d - d * d / (2.0 * HALT_S) });
                let mut g = goal_at(&from, keys, el);
                if let Some(c) = *self.cur.lock().unwrap() {
                    // 든 물체는 여는 키가 올 때까지 같은 힘으로: 키의 집게 목표는 지금 자리에서 천천히 내려오므로 그것을 따르면 옮기는 처음에 힘이 빠진다(실물 270 번: 부하 192 → 20, 되돌아오기까지 0.7 초)
                    if tgt[5] < SHUT && matches!(self.grip.lock().unwrap().0, Phase::Hold(_)) {
                        g[5] = tgt[5];
                    }
                    g[5] = self.grip_exec(g[5], c.0[5], closing, a5, STILL);
                }
                if let Some(stop) = self.guard(&g, &mut watch, &format!("key {k}"), &mut tr) {
                    return tr.close(stop);
                }
                let grip = self.grip.lock().unwrap().0;
                free |= grip == Phase::Free;
                if how.until_hold && free && matches!(grip, Phase::Hold(_)) {
                    return self.finish(Some(tgt.to_owned()), End { settle: false, ..how }, false, tr, watch.seen, None);
                }
                if let Some((h, why)) = halt.filter(|x| t - x.0 >= HALT_S) {
                    let why = format!("{why} at {h:.1} s; the arm holds on its way, with the torque on");
                    self.log(&why);
                    return self.finish(Some(g), End { torque_off: false, settle: true, until_hold: false }, false, tr, watch.seen, Some(why));
                }
                if el >= end {
                    break;
                }
                std::thread::sleep(POLL);
            }
            self.log(&format!("key {k} reached {:?}", self.cur.lock().unwrap().map(|c| c.0)));
        }
        self.finish(keys.last().map(|k| k.1), how, true, tr, watch.seen, None)
    }

    /// 스트림 실행(모듈 설명): 줄마다 목표 하나. 답은 정착한 뒤의 것
    /// 스트림의 목표 하나 → 서보에 걸 목표: 한 칸의 크기를 묶고 집게를 실행기에 거친다
    pub(crate) fn flow_goal(&self, f: &mut Flow, t: &[f64; 6]) -> [f64; 6] {
        let mut t = *t;
        // 키와 같은 돌림 범위. 정책의 목표는 거절하지 않고 끝에 세운다
        if self.bus.lock().unwrap().has_cable() {
            t[4] = t[4].clamp(roll_ends().0, roll_ends().1);
        }
        f.g = std::array::from_fn(|i| f.g[i] + (t[i] - f.g[i]).clamp(-STREAM_STEP, STREAM_STEP));
        let mut cmd = f.g;
        if let Some(c) = *self.cur.lock().unwrap() {
            // 여는 중 = 목표가 지금 집게보다 위. 닫힌 채 막힌 정책의 목표는 읽은 자리를 따라 몇 틱씩 오르내린다
            if cmd[5] > c.0[5] as f64 {
                f.open = c.0[5] as f64;
            }
            f.press = if cmd[5] < c.0[5] as f64 - LAG { f.press + 1 } else { 0 };
            cmd[5] = self.grip_exec(cmd[5], c.0[5], cmd[5] < f.open - CLOSE_KEY && f.press >= PRESS_N, f.open, STILL_STREAM);
        }
        cmd
    }

    fn run_stream(&self, r: &mut BufReader<TcpStream>, w: &mut TcpStream) -> Value {
        let Some((p0, _)) = self.read() else { return json!({"ok": false, "why": "read fail"}) };
        *self.flow.lock().unwrap() = None;
        *self.went.lock().unwrap() = None;
        self.bus.lock().unwrap().enable(&self.stay(&p0));
        let mut tr = self.open_trace(json!({"start": p0, "stream": true}));
        let mut how = End { torque_off: false, settle: true, until_hold: false };
        let (mut flow, mut watch) = (Flow::new(&p0), self.watch());
        if say(w, &json!({"ok": true, "stream": true, "pos": p0})).is_err() {
            return self.finish(Some(flow.g), how, false, tr, watch.seen, Some("stream lost".into()));
        }
        let mut lost = Some("stream lost");
        for line in r.lines() {
            let Ok(line) = line else { break };
            if self.asked() {
                lost = Some("stopped by request");
                break;
            }
            let req: Value = serde_json::from_str(&line).unwrap_or(Value::Null);
            if req["end"] == true {
                (lost, how) = (None, End::of(&req));
                break;
            }
            if req["read"] == true {
                // 한 번 못 읽은 것은 마지막 값으로 답한다
                let r = self.read();
                if let Some(why) = self.silence(&mut watch.seen, r.map(|r| r.0)) {
                    return tr.close(json!({"ok": false, "why": why, "pos": self.cur.lock().unwrap().map(|c| c.0)}));
                }
                let Some((p, l)) = r.or(*self.cur.lock().unwrap()) else { break };
                if say(w, &json!({"ok": true, "pos": p, "load": l, "hold": self.holds()})).is_err() {
                    break;
                }
                continue;
            }
            let t: Option<Vec<f64>> = req["goal"].as_array().filter(|a| a.len() == 6).and_then(|a| a.iter().map(Value::as_f64).collect());
            let Some(t) = t.and_then(|t| t.try_into().ok()) else { break };
            let cmd = self.flow_goal(&mut flow, &t);
            if let Some(stop) = self.guard(&cmd, &mut watch, "stream", &mut tr) {
                return tr.close(stop);
            }
            let (p, l) = self.cur.lock().unwrap().unwrap_or((p0, [0; 6]));
            if say(w, &json!({"ok": true, "pos": p, "load": l, "hold": self.holds()})).is_err() {
                break;
            }
        }
        // 끊긴 것: 목표를 지금 자리로 당겨 바로 선다
        if let Some(why) = lost {
            if let Some((p, _)) = self.read() {
                flow.g = self.stay(&p).map(|x| x as f64);
                self.set_goal(&flow.g);
            }
            self.log(&format!("{why}: hold here"));
        }
        self.finish(Some(flow.g), End { torque_off: false, ..how }, false, tr, watch.seen, lost.map(String::from))
    }

    /// 끝: 정착(팔 관절이 0.2 s 동안 3 틱 안, 1.5 s 까지, 답이 없던 서보는 더; 쥐고 있으면 실행기가 계속 쥔다) · torque_off 면 토크 끔 · 답
    /// settle 이 아니면 기다리지 않고 마지막 목표를 다음 요청에 남긴다
    /// arrive = 정착한 뒤 goal 에 가 있어야 하는 동작(키). 정책의 마지막 목표는 읽은 자리보다 늘 앞에 있어 견주지 않는다
    /// cut = 끝까지 가지 않고 선 까닭(됨이 아니다)
    fn finish(&self, goal: Option<[f64; 6]>, how: End, arrive: bool, mut tr: Trace, mut seen: Option<f64>, cut: Option<String>) -> Value {
        let mut out = json!({"ok": true});
        let t1 = Instant::now();
        let (mut last, mut still0): (Option<[u16; 6]>, Option<(Instant, [u16; 6])>) = (None, None);
        // 가장 많이 모자란 팔 관절과 그 틱, SHORT 를 넘을 때만
        let short = |p: &[u16; 6]| {
            let g = goal.filter(|_| arrive && how.settle)?;
            (0..5).map(|j| (j, g[j] - p[j] as f64)).max_by(|a, b| a.1.abs().total_cmp(&b.1.abs())).filter(|x| x.1.abs() > SHORT)
        };
        // 기록용: 지금 걸린 목표(쥐고 있으면 실행기가 바꾼 것)
        let mut sent = goal_ticks(&goal.unwrap_or_default());
        if !how.settle {
            *self.flow.lock().unwrap() = goal.map(|g| (clock(), g));
        }
        while how.settle && t1.elapsed() < Duration::from_millis(1500) || seen.is_some_and(|t| clock() - t >= SILENT) {
            if matches!(self.grip.lock().unwrap().0, Phase::Hold(_)) {
                // 잠금을 놓고 들어간다: set_goal 이 다시 잠근다
                let c = *self.cur.lock().unwrap();
                if let (Some(c), Some(mut g)) = (c, goal) {
                    g[5] = self.grip_exec(g[5], c.0[5], false, c.0[5] as f64, STILL);
                    sent = self.set_goal(&g);
                }
            }
            let tc = tr.t();
            let r = self.read_traced(&mut tr, tc, &sent);
            if let Some(why) = self.silence(&mut seen, r.map(|r| r.0)) {
                (out["ok"], out["why"]) = (json!(false), json!(why));
                break;
            }
            if let Some((p, _)) = r {
                if last.is_some_and(|l| (0..5).all(|i| (p[i] as i32 - l[i] as i32).abs() <= 3)) {
                    let (s0, p0) = *still0.get_or_insert((Instant::now(), p));
                    if s0.elapsed().as_secs_f64() >= STILL_S {
                        // 아직 멀었는데 천천히 가고 있으면 더 기다린다
                        if short(&p).is_none_or(|(j, _)| p[j].abs_diff(p0[j]) <= 3) {
                            break;
                        }
                        still0 = None;
                    }
                } else {
                    still0 = None;
                }
                last = Some(p);
            }
            std::thread::sleep(POLL);
        }
        let c = *self.cur.lock().unwrap();
        if let Some((p, l, (j, d))) = c.filter(|_| out["ok"] == true).and_then(|(p, l)| Some((p, l, short(&p)?))) {
            // 충돌 정지와 같이 그 자리에 선다: 목표를 그대로 두면 막은 것을 끝없이 민다
            self.set_goal(&self.stay(&p).map(|x| x as f64));
            let why = format!("{SHORT_WHY}: joint {} is {:.0} ticks from it (load {}), something is in the way", j + 1, d.abs(), l[j]);
            self.log(&why);
            (out["ok"], out["why"]) = (json!(false), json!(why));
        }
        if let Some(why) = cut.filter(|_| out["ok"] == true) {
            (out["ok"], out["why"]) = (json!(false), json!(why));
            // 서는 동안 되풀이해 온 멈춤은 이것으로 된 것이다
            self.asked();
        }
        if how.torque_off && out["ok"] == true {
            let left = self.bus.lock().unwrap().disable();
            if left.is_empty() {
                self.bus.lock().unwrap().grip_limit(1.0);
                let mut g = self.grip.lock().unwrap();
                g.0 = Phase::Free;
                g.1.clear();
            } else {
                let why = format!("the arm is there, but the torque of servo {left:?} could not be confirmed off; send the motion again");
                self.log(&why);
                (out["ok"], out["why"]) = (json!(false), json!(why));
            }
        }
        let pos = self.cur.lock().unwrap().map(|c| c.0);
        if !how.settle {
            *self.went.lock().unwrap() = pos.zip(goal);
        }
        out["pos"] = json!(pos);
        tr.close(out)
    }

    /// 상태 · 동작 포트를 연다(주소 = host:port, 이 컴퓨터 안에서만 받도록 127.0.0.1 을 쓴다)
    pub fn serve(self: &Arc<Self>, state: &str, motion: &str) -> Result<(), String> {
        let sh = self.clone();
        listen(state, move |c| sh.h_state(c))?;
        let sh = self.clone();
        listen(motion, move |c| sh.h_move(c))
    }

    /// 정착하지 않고 끝난 동작의 뒤: 이어 오는 동작이 없으면 충돌 정지를 보는 이가 없어, 막힌 팔은 마지막 목표로 끝없이 민다. 막혀 섰으면 그 자리에 선다
    fn idle(&self) {
        // 새 동작은 시작하며 이 잠금을 거쳐 flow 를 비운다: 그 목표를 여기서 덮어쓰지 않는다
        let mut flow = self.flow.lock().unwrap();
        let Some((t, g)) = flow.filter(|f| clock() - f.0 > IDLE_S) else { return };
        let (Some((p, l)), Some(was)) = (*self.cur.lock().unwrap(), self.state_at(now() - STILL_S)) else { return };
        if (0..5).any(|i| (p[i] as f64 - was[i]).abs() > 3.0) && clock() - t < 3.0 * IDLE_S {
            return;
        }
        *flow = None;
        if let Some(j) = (0..5).find(|&j| (g[j] - p[j] as f64).abs() > SHORT) {
            self.set_goal(&self.stay(&p).map(|x| x as f64));
            self.log(&format!("{SHORT_WHY} after the motion ended: joint {} is {:.0} ticks from it (load {}); the arm holds here", j + 1, (g[j] - p[j] as f64).abs(), l[j]));
        }
    }

    /// 50 Hz 폴링(동작 중에는 run_keys 가 읽는다: 잠금으로 줄 하나를 나눠 씀)
    pub fn poll_forever(&self) -> ! {
        loop {
            self.read();
            self.idle();
            std::thread::sleep(POLL);
        }
    }

    /// 이제 쥐는 물체의 번호. 번호 없는 요청과 요청이 끝난 뒤에도 물고 있으면 문 것의 번호가 남는다
    fn carry(&self, id: Option<u64>) {
        let keep = self.holds();
        let mut h = self.hold_id.lock().unwrap();
        *h = id.or(h.filter(|_| keep));
    }

    fn h_state(&self, c: TcpStream) {
        let Ok(mut w) = c.try_clone() else { return };
        for line in BufReader::new(c).lines().map_while(Result::ok) {
            let req: Value = serde_json::from_str(&line).unwrap_or(Value::Null);
            if say(&mut w, &self.state_answer(&req)).is_err() {
                return;
            }
        }
    }

    /// 마지막 읽기가 시각 t(없으면 지금)보다 얼마나 오래됐나(s, 1 ms 로 반올림). t 뒤에 읽은 것이 있으면 0, 읽은 적이 없으면 None
    fn age(&self, t: Option<f64>) -> Option<f64> {
        let last = self.ring.lock().unwrap().back()?.0;
        Some(((t.unwrap_or_else(now) - last).max(0.0) * 1e3).round() / 1e3)
    }

    /// 상태 포트 답 하나
    fn state_answer(&self, req: &Value) -> Value {
        let t = req["t"].as_f64();
        // 자세보다 먼저 잰다: 그사이 새로 읽혀도 자세를 실제보다 새것이라고 하지 않는다
        let age = self.age(t);
        let mut ans = match t {
            Some(t) => json!({"pos": self.state_at(t)}),
            None => {
                let (p, load) = self.cur.lock().unwrap().unwrap_or(([2047; 6], [0; 6]));
                json!({"pos": p, "load": load, "hold": self.holds() && !self.pushes[1].load(Relaxed)})
            }
        };
        ans["age"] = json!(age);
        if let Some(id) = *self.hold_id.lock().unwrap() {
            ans["hold_id"] = json!(id);
        }
        ans
    }

    fn h_move(&self, c: TcpStream) {
        let Ok(mut w) = c.try_clone() else { return };
        let mut r = BufReader::new(c);
        let mut line = String::new();
        while matches!({ line.clear(); r.read_line(&mut line) }, Ok(n) if n > 0) {
            let req: Value = match serde_json::from_str(&line) {
                Ok(v) => v,
                // 뒤의 줄은 읽지 않고 끊는다: 이 컴퓨터의 브라우저가 연 웹 페이지가 이 포트로 POST 하면 머리글은 틀린 줄이고 본문은 동작 명령이다
                Err(e) => {
                    self.log(&format!("not json, connection closed: {:?}", line.chars().take(80).collect::<String>()));
                    let _ = say(&mut w, &json!({"ok": false, "why": format!("json: {e}; the connection is closed")}));
                    return;
                }
            };
            if req["stop"] == true {
                let running = self.stop();
                self.log(&format!("stop asked, running: {running}"));
                if say(&mut w, &json!({"ok": true, "running": running})).is_err() {
                    return;
                }
                continue;
            }
            // 기다렸다 하지 않는다: 이 요청은 지금 자세에서 계획한 것이다
            let Ok(turn) = self.busy.try_lock() else {
                if say(&mut w, &json!({"ok": false, "why": "another motion is running; this one was not started"})).is_err() {
                    return;
                }
                continue;
            };
            if !self.begin(req["torque_off_end"] == true) {
                drop(turn);
                if say(&mut w, &json!({"ok": false, "why": "stopped by request just before this motion; it was not started"})).is_err() {
                    return;
                }
                continue;
            }
            self.pushes[0].store(req["grasps"] == false, Relaxed);
            if req["stream"] == true {
                let _ = w.set_nodelay(true);
                // 시간 제한은 읽는 소켓에 건다: Windows 에서는 try_clone 한 쪽에 걸면 듣지 않는다
                let _ = r.get_ref().set_read_timeout(Some(STREAM_WAIT));
                self.carry(req["hold_id"].as_u64());
                let res = self.run_stream(&mut r, &mut w);
                self.carry(None);
                let _ = r.get_ref().set_read_timeout(None);
                self.log(&format!("stream {res}"));
                self.halt.lock().unwrap().0 = false;
                drop(turn);
                if say(&mut w, &res).is_err() {
                    return;
                }
                continue;
            }
            let six = |v: &Value| -> Option<[f64; 6]> { v.as_array()?.iter().map(Value::as_f64).collect::<Option<Vec<_>>>()?.try_into().ok() };
            let keys: Option<Vec<(f64, [f64; 6])>> = req["keys"].as_array().map(|ks| {
                // 하나라도 틀리면 통째로 거절한다: 건너뛰거나 채운 키의 길은 아무도 검사하지 않았다(유한하지 않은 수는 JSON 에서 null 이 된다)
                ks.iter()
                    .map(|k| Some((k.get(0)?.as_f64()?, six(k.get(1)?)?)))
                    .collect::<Option<_>>()
                    .unwrap_or_default()
            });
            let from = six(&req["from"]);
            self.carry(req["hold_id"].as_u64());
            let mut caller = Caller { s: r.get_ref(), shut: 0 };
            let res = match keys {
                _ if from.is_none() && !req["from"].is_null() => json!({"ok": false, "why": "\"from\" is not six ticks; the arm did not move"}),
                Some(k) if !k.is_empty() => self.run_from(&k, End::of(&req), from, &mut || caller.left()),
                _ => json!({"ok": false, "why": "no keys, or a key that is not [seconds, [6 ticks]]; the arm did not move"}),
            };
            self.carry(None);
            self.log(&format!("move {res}"));
            self.halt.lock().unwrap().0 = false;
            drop(turn);
            if say(&mut w, &res).is_err() {
                return;
            }
        }
    }
}

/// 기록 파일(이어 쓰기, 폴더가 없으면 만든다)
pub fn open_log(path: &str) -> Result<std::fs::File, String> {
    if let Some(d) = std::path::Path::new(path).parent() {
        let _ = std::fs::create_dir_all(d);
    }
    std::fs::OpenOptions::new().create(true).append(true).open(path).map_err(|e| format!("{path}: {e}"))
}

/// 주소 하나에서 연결마다 스레드 하나로 h 를 부른다
pub fn listen(addr: &str, h: impl Fn(TcpStream) + Send + Sync + 'static) -> Result<(), String> {
    let l = TcpListener::bind(addr).map_err(|e| format!("{addr}: {e}"))?;
    let h = Arc::new(h);
    std::thread::spawn(move || {
        for c in l.incoming().flatten() {
            let h = h.clone();
            std::thread::spawn(move || h(c));
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const STAY: End = End { torque_off: false, settle: true, until_hold: false };
    const OFF: End = End { torque_off: true, ..STAY };

    /// 시험용 서보 줄: 읽을 때마다 목표 쪽으로 한 번에 STEP 틱까지 간다. stuck 관절은 서 있고, 집게는 block 아래로 못 닫힌다
    struct Fake {
        pos: [f64; 6],
        goal: [f64; 6],
        on: bool,
        stuck: Option<usize>,
        block: f64,
        /// 손목 돌림이 이 틱을 넘으면 줄이 당긴다(부하 600)
        cable: f64,
        /// 회전 관절이 이 틱 아래로 가면 줄이 고무줄처럼 당긴다: 부하가 1 틱에 6 씩 커지고, 한 번에 6 틱까지만 끌려간다
        pull: f64,
        /// 이 사이(만든 뒤 s)에는 전원이 꺼져 답이 없고, 토크도 풀린다
        dark: (f64, f64),
        t0: Instant,
        limits: Arc<Mutex<Vec<f64>>>,
    }
    const STEP: f64 = 60.0;
    impl Bus for Fake {
        fn read_all(&mut self) -> Option<([u16; 6], [u16; 6])> {
            if (self.dark.0..self.dark.1).contains(&self.t0.elapsed().as_secs_f64()) {
                self.on = false;
                return None;
            }
            if self.on {
                for i in 0..6 {
                    if Some(i) == self.stuck {
                        continue;
                    }
                    let least = if i == 0 && self.pos[0] < self.pull { -6.0 } else { -STEP };
                    self.pos[i] += (self.goal[i] - self.pos[i]).clamp(least, STEP);
                }
                self.pos[5] = self.pos[5].max(self.block);
            }
            Some((self.pos.map(|x| x.round() as u16), [(100.0 + 6.0 * (self.pull - self.pos[0]).max(0.0)).min(1000.0) as u16 * self.on as u16, 0, 0, 0, if self.pos[4] > self.cable { 600 } else { 0 }, 0]))
        }
        fn sync_goal(&mut self, g: &[u16; 6]) {
            self.goal = g.map(|x| x as f64);
        }
        fn enable(&mut self, at: &[u16; 6]) {
            self.goal = at.map(|x| x as f64);
            self.on = true;
        }
        fn disable(&mut self) -> Vec<u8> {
            self.on = false;
            vec![]
        }
        fn grip_limit(&mut self, frac: f64) {
            self.limits.lock().unwrap().push(frac);
        }
        fn has_cable(&self) -> bool {
            true
        }
    }

    fn arm(stuck: Option<usize>, block: f64) -> (Arc<Arm<Fake>>, Arc<Mutex<Vec<f64>>>, std::path::PathBuf) {
        let limits = Arc::new(Mutex::new(vec![]));
        let path = std::env::temp_dir().join(format!("pam_motion_{}_{:?}.log", std::process::id(), std::thread::current().id()));
        let log = std::fs::File::create(&path).unwrap();
        let fake = Fake { pos: [2047.0, 2047.0, 2047.0, 2047.0, 2047.0, 2400.0], goal: [0.0; 6], on: false, stuck, block, cable: 2600.0, pull: 0.0, dark: (0.0, 0.0), t0: Instant::now(), limits: limits.clone() };
        (Arm::new(fake, log), limits, path)
    }

    #[test]
    fn state_carries_hold_id_while_set() {
        let (a, ..) = arm(None, 0.0);
        assert!(a.state_answer(&Value::Null).get("hold_id").is_none());
        *a.hold_id.lock().unwrap() = Some(6);
        assert_eq!(a.state_answer(&Value::Null)["hold_id"], 6);
        assert_eq!(a.state_answer(&json!({"cmd": "state", "t": 0.0}))["hold_id"], 6);
        // 요청이 끝나도 물고 있으면 남고, 놓으면 없어진다
        a.grip.lock().unwrap().0 = Phase::Hold(1400.0);
        a.carry(None);
        assert_eq!(a.state_answer(&Value::Null), json!({"pos": vec![2047; 6], "load": vec![0; 6], "hold": true, "hold_id": 6, "age": null}));
        a.grip.lock().unwrap().0 = Phase::Free;
        a.carry(None);
        assert_eq!(a.state_answer(&Value::Null), json!({"pos": vec![2047; 6], "load": vec![0; 6], "hold": false, "age": null}));
    }

    /// 밀려고 다물다 걸린 턱은 물었다고 하지 않고, 벌렸다가 다시 다물면 물었다고 한다
    #[test]
    fn jaws_that_only_push_hold_nothing() {
        let (a, ..) = arm(None, 0.0);
        let close = || (0..20).for_each(|_| { a.grip_exec(1333.0, 1450, true, 2000.0, STILL); });
        a.pushes[0].store(true, Relaxed);
        close();
        assert!(a.holds() && a.state_answer(&Value::Null)["hold"] == false);
        // 다음 요청에서도 그 턱 그대로면 같다
        a.pushes[0].store(false, Relaxed);
        a.grip_exec(1333.0, 1450, true, 1450.0, STILL);
        assert!(a.holds() && a.state_answer(&Value::Null)["hold"] == false);
        a.grip_exec(2000.0, 1450, false, 1450.0, STILL);
        close();
        assert_eq!(a.state_answer(&Value::Null)["hold"], true);
    }

    /// 서보가 답하지 않는 동안 자세는 옛것이고, 답의 age 가 그것을 말한다. 지나간 시각을 물으면 0
    #[test]
    fn the_state_tells_how_old_it_is() {
        let (a, ..) = arm(None, 0.0);
        a.bus().dark = (0.1, 9.0);
        let t0 = now();
        while now() - t0 < 0.5 {
            a.read();
            std::thread::sleep(POLL);
        }
        let last = a.ring.lock().unwrap().back().unwrap().0;
        let age = |req: Value| a.state_answer(&req)["age"].as_f64().unwrap();
        assert!((age(json!({"cmd": "state"})) - (now() - last)).abs() < 0.05 && now() - last > 0.3);
        assert!((age(json!({"t": last + 0.25})) - 0.25).abs() < 0.002 && age(json!({"t": last - 0.01})) == 0.0);
        a.bus().dark = (0.0, 0.0);
        a.read();
        assert!(age(Value::Null) < 0.1);
    }

    #[test]
    fn keys_reach_target_and_torque_off() {
        let (a, limits, _) = arm(None, 0.0);
        let tgt = [2147.0, 1947.0, 2100.0, 2000.0, 2047.0, 2300.0];
        let r = a.run_keys(&[(0.1, [2047.0, 2047.0, 2047.0, 2047.0, 2047.0, 2400.0]), (0.5, tgt)], OFF);
        assert_eq!(r["ok"], true, "{r}");
        let p: Vec<f64> = r["pos"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
        for i in 0..6 {
            assert!((p[i] - tgt[i]).abs() <= 1.0, "{i}: {} vs {}", p[i], tgt[i]);
        }
        assert!(!a.bus().on, "torque_off_end 면 토크를 끈다");
        assert_eq!(*limits.lock().unwrap(), vec![1.0]);
    }

    #[test]
    fn collision_stop_when_joint_does_not_follow() {
        let (a, _, _) = arm(Some(1), 0.0);
        let r = a.run_keys(&[(1.0, [2047.0, 1647.0, 2047.0, 2047.0, 2047.0, 2400.0])], STAY);
        assert_eq!(r["ok"], false, "{r}");
        assert!(r["why"].as_str().unwrap().starts_with("collision stop key 0"), "{r}");
    }

    /// 충돌 정지의 문턱 아래로 막혀 못 간 것도 됨이 아니다: 그 자리에 서고 토크를 켜 둔다. 처짐만큼 모자란 것과, 도중에 막혔다 돌아온 것은 됨이다
    #[test]
    fn a_blocked_joint_is_not_a_success() {
        let k = |x: f64| [2047.0, x, 2047.0, 2047.0, 2047.0, 2400.0];
        for (goal, ok) in [(1947.0, false), (2107.0, true), (2004.0, true)] {
            let (a, ..) = arm(Some(1), 0.0);
            let r = a.run_keys(&[(0.4, k(goal))], OFF);
            assert!(r["ok"] == ok && a.bus().on != ok, "{goal} {r}");
            assert!(ok || r["why"].as_str().unwrap().starts_with(SHORT_WHY) && a.bus().goal[1] == 2047.0, "{r}");
        }
        let (a, ..) = arm(Some(1), 0.0);
        assert_eq!(a.run_keys(&[(0.4, k(1947.0)), (0.8, k(2047.0))], STAY)["ok"], true);
        // 멈추기를 기다리지 않는 동작은 아직 가는 중이다
        assert_eq!(a.run_keys(&[(0.4, k(1947.0))], End { settle: false, ..STAY })["ok"], true);
    }

    /// 정착을 기다리지 않는 동작이 막힌 채 끝나고 이어 오는 동작이 없으면 끝없이 밀지 않고 그 자리에 선다. 이어 오면 건드리지 않는다
    #[test]
    fn a_blocked_arm_does_not_push_after_an_unsettled_motion() {
        let k = |x: f64| [2047.0, x, 2047.0, 2047.0, 2047.0, 2400.0];
        let flow = End { settle: false, ..STAY };
        let wait = |a: &Arc<Arm<Fake>>, s: f64| {
            let t = Instant::now();
            while t.elapsed().as_secs_f64() < s {
                a.read();
                a.idle();
                std::thread::sleep(POLL);
            }
        };
        for (stuck, end) in [(Some(1), 2047.0), (None, 1897.0)] {
            let (a, ..) = arm(stuck, 0.0);
            assert_eq!(a.run_keys(&[(0.4, k(1897.0))], flow)["ok"], true);
            wait(&a, 0.6);
            assert_eq!(a.bus().goal[1], 1897.0);
            wait(&a, 0.8);
            assert!(a.bus().goal[1] == end && a.bus().on, "{stuck:?} {}", a.bus().goal[1]);
        }
    }

    /// 전원이 꺼졌다 돌아오면(동작 중 · 끝나고 정착하는 중) 됨이라고 하지 않고, 돌아온 자리에 토크를 켜고 선다. 한두 번 못 읽은 것은 그대로 간다
    #[test]
    fn a_power_dip_is_not_a_success() {
        let k = |x: f64| [2047.0, x, 2047.0, 2047.0, 2047.0, 2400.0];
        let run = |dark: (f64, f64)| {
            let (a, ..) = arm(None, 0.0);
            a.bus().dark = dark;
            let r = a.run_keys(&[(1.0, k(1647.0))], STAY);
            let b = a.bus();
            (r, b.on, (b.goal[1] - b.pos[1]).abs())
        };
        for dark in [(0.5, 1.4), (1.35, 2.2)] {
            let (r, on, off) = run(dark);
            assert!(r["ok"] == false && r["why"].as_str().unwrap().contains("did not answer") && on && off < 1.0, "{dark:?} {r} {on} {off}");
        }
        let (r, ..) = run((0.5, 9.0));
        assert!(r["ok"] == false && r["why"].as_str().unwrap().contains("have not answered"), "{r}");
    }

    /// 세게 미는데 안 움직이면 선다. 세게 밀며 가고 있거나, 가볍게 버티는 것은 막힌 것이 아니다
    #[test]
    fn a_jammed_joint_is_told_from_a_working_one() {
        let run = |load: u16, step: u16| {
            let mut w = Watch::default();
            (0..40u16).find_map(|k| w.stop(&[2100.0, 2000.0, 2000.0, 2000.0, 2047.0, 2400.0], [2000 + step * k, 2000, 2000, 2000, 2047, 2400], [load, 0, 0, 0, 0, 0]))
        };
        assert_eq!((run(800, 0), run(800, 3), run(600, 0)), (Some("collision stop (jammed)"), None, None));
    }

    /// 실물에서 줄에 걸린 두 동작(2026-12-25, 회전 관절의 건 틱 · 읽은 틱 · 부하): 7 V 로 주저앉아 서던 때보다 먼저 서고, 물러날 데는 당겨지기 전이다
    #[test]
    fn the_two_real_snags_stop_early() {
        #[rustfmt::skip]
        let first = [(2180, 2234, 336), (2168, 2223, 352), (2156, 2211, 336), (2144, 2198, 324), (2131, 2185, 324), (2119, 2172, 312), (2107, 2161, 332), (2095, 2152, 364), (2083, 2142, 376), (2071, 2131, 380), (2059, 2119, 376), (2047, 2107, 376), (2034, 2096, 388), (2022, 2085, 392), (2010, 2075, 420), (1998, 2064, 432), (1986, 2056, 468), (1974, 2049, 512), (1962, 2043, 576), (1949, 2038, 632), (1937, 2031, 668), (1925, 2023, 700), (1913, 2017, 748), (1901, 2010, 784), (1889, 2003, 820), (1877, 1998, 888), (1865, 1997, 988), (1865, 1997, 1000), (1846, 1997, 1000), (1828, 1997, 1000), (1816, 1997, 1000), (1804, 1997, 1000), (1792, 1997, 1000), (1780, 1997, 1000)];
        #[rustfmt::skip]
        let second = [(2013, 2013, 136), (2013, 2013, 0), (2013, 2015, 28), (2013, 2021, 96), (2013, 2023, 100), (2013, 2024, 96), (2013, 2024, 100), (2013, 2024, 96), (2013, 2024, 96), (2013, 2024, 96), (2013, 2024, 96), (2013, 2024, 96), (2013, 2024, 96), (2013, 2024, 96), (2013, 2024, 96), (2013, 2024, 96), (2013, 2024, 96), (2013, 2024, 96), (2012, 2024, 96), (2007, 2024, 108), (1998, 2024, 156), (1986, 2024, 216), (1974, 2024, 332), (1972, 2023, 332), (1960, 2023, 448), (1948, 2020, 508), (1936, 2014, 540), (1924, 2006, 568), (1912, 1998, 608), (1910, 1996, 608), (1897, 1990, 652), (1885, 1981, 672), (1873, 1973, 716), (1861, 1964, 732), (1859, 1963, 732), (1847, 1952, 740), (1835, 1944, 772), (1824, 1939, 848), (1829, 1934, 896), (1813, 1934, 880), (1805, 1934, 872), (1789, 1934, 892), (1826, 1934, 1000), (1826, 1934, 1000), (1812, 1934, 1000), (1802, 1934, 1000)];
        let run = |rows: &[(u16, u16, u16)]| {
            let path: Vec<Step> = rows.iter().map(|&(c, p, l)| ([c, 0, 0, 0, 0, 0], [p, 0, 0, 0, 0, 0], [l, 0, 0, 0, 0, 0])).collect();
            let n = (1..=path.len()).find(|&n| snagged(&path[..n])).unwrap();
            let way = way_out(&path[..n]);
            (path[n - 1].1[0], path[n - 1].2[0], way[0][0], way[way.len() - 1][0], path.len() - n)
        };
        let (a, b) = (run(&first), run(&second));
        println!("{a:?} {b:?}");
        assert_eq!((a.0, a.1, b.0, b.1), (2023, 700, 1996, 608));
        // 물러날 데: 첫째는 부하 332 이던 2161 둘레, 둘째는 이미 당겨진 채 시작한 2013
        assert!((a.2 - 2023.0).abs() < 13.0 && (2140.0..2170.0).contains(&a.3) && a.4 >= 10, "{a:?}");
        assert!((b.2 - 1996.0).abs() < 13.0 && (1998.0..=2013.0).contains(&b.3) && b.4 >= 12, "{b:?}");
    }

    /// 줄이 당기면 부하 900 전에 서고, 온 길로 물러나 힘이 풀린다. 든 물체는 놓지 않고, 토크는 켜 둔다. 줄이 없는 데서는 그대로 간다
    #[test]
    fn a_pulling_cable_sends_the_pan_back() {
        for block in [0.0, 1600.0] {
            let k = |x: f64, y: f64, g: f64| [x, y, 2047.0, 2047.0, 2047.0, g];
            let (a, limits, _) = arm(None, block);
            let g = if block > 0.0 { 1333.0 } else { 2400.0 };
            if block > 0.0 {
                assert!(a.run_keys(&[(0.6, k(2047.0, 2047.0, g)), (1.2, k(2047.0, 2047.0, g))], STAY)["ok"] == true && a.holds());
            }
            assert_eq!(a.run_keys(&[(0.5, k(1847.0, 2000.0, g))], STAY)["ok"], true);
            a.bus().pull = 1750.0;
            let r = a.run_keys(&[(1.6, k(1047.0, 1800.0, g))], OFF);
            let (at, end) = (r["pan_limit"].as_f64().unwrap(), r["pos"][0].as_f64().unwrap());
            println!("{r}");
            assert!(r["ok"] == false && r["why"].as_str().unwrap().contains("camera cable") && !r["why"].as_str().unwrap().contains("again"), "{r}");
            assert!(at > 1750.0 - 800.0 / 6.0 && end > 1700.0 && end < 1850.0 && a.bus().on, "{r}");
            assert!((a.bus().goal[0] - end).abs() < 5.0 && a.read().unwrap().1[0] < LOOSE);
            if block > 0.0 {
                assert!(a.holds() && a.bus().goal[5] == 1600.0 - HOLD_STEP && *limits.lock().unwrap() == vec![HOLD_FRAC], "{}", a.bus().goal[5]);
            }
            // 물러난 데서 다른 쪽으로 간다
            assert_eq!(a.run_keys(&[(0.4, k(2047.0, 2000.0, g))], STAY)["ok"], true);
        }
    }

    /// 실물 기록 전체에서 줄 걸림 규칙이 무엇을 세우나: `PAM_TRACES=<servo_trace 폴더> cargo test … snags_in_the_traces -- --ignored --nocapture`
    #[test]
    #[ignore = "실물 기록(data/servo_trace)이 있어야 한다"]
    fn snags_in_the_traces() {
        let six = |v: &Value| -> [u16; 6] { std::array::from_fn(|i| v[i].as_u64().unwrap_or(0) as u16) };
        let mut files: Vec<_> = std::fs::read_dir(std::env::var("PAM_TRACES").expect("PAM_TRACES")).unwrap().flatten().map(|d| d.path()).filter(|p| p.extension().is_some_and(|e| e == "jsonl")).collect();
        files.sort();
        let (mut n, mut new_only) = ([0; 2], vec![]);
        for f in &files {
            let (mut path, mut old, mut new, mut ok, mut w) = (Vec::<Step>::new(), None, None, false, Watch { cable: true, ..Default::default() });
            for v in std::fs::read_to_string(f).unwrap().lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()) {
                ok |= v["end"]["ok"] == true;
                if v["tc"].is_null() {
                    continue;
                }
                let s = (six(&v["cmd"]), six(&v["read"]), six(&v["load"]));
                path.push(s);
                let t = v["tr"].as_f64().unwrap();
                new = new.or(snagged(&path).then(|| (t, s.1[0], s.2[0], way_out(&path).last().map(|q| q[0]))));
                old = old.or(w.stop(&s.0.map(|x| x as f64), s.1, s.2).map(|_| t));
            }
            n[ok as usize] += 1;
            if let Some(x) = new {
                println!("{} 됨 {ok} 줄 걸림 {x:?} 앞선 규칙 {old:?}", f.file_stem().unwrap().to_string_lossy());
                if ok && old.is_none_or(|o| o < x.0) {
                    new_only.push(f.clone());
                }
            }
        }
        println!("된 것 {} · 선 것 {}, 새 규칙만 세우는 된 동작 {}", n[1], n[0], new_only.len());
        assert!(new_only.is_empty(), "{new_only:?}");
    }

    /// 줄이 당기기 시작하면 목표를 따라가고 있어도 선다
    #[test]
    fn a_pulling_cable_stops_the_wrist() {
        let k = |r: f64| [2047.0, 2047.0, 2047.0, 2047.0, r, 2400.0];
        let (a, ..) = arm(None, 0.0);
        assert_eq!(a.run_keys(&[(1.0, k(2500.0))], STAY)["ok"], true);
        let r = a.run_keys(&[(1.5, k(2950.0))], STAY);
        assert!(r["ok"] == false && r["pos"][4].as_f64().unwrap() < 2940.0, "{r}");
        // 줄이 걸리는 데까지 돌리라는 명령은 아예 움직이지 않는다
        let r = a.run_keys(&[(1.5, k(3800.0))], STAY);
        assert!(r["ok"] == false && r["why"].as_str().unwrap().contains("did not move"), "{r}");
    }

    #[test]
    fn gripper_contact_squeeze_hold_release() {
        // 집게가 1600 틱에서 막힘(물체): 닿음 → 0.3 s 뒤 70 % 로 쥠 → 여는 키에서 놓고 100 % 로
        let (a, limits, path) = arm(None, 1600.0);
        let arm5 = [2047.0; 5];
        let k = |g: f64| [arm5[0], arm5[1], arm5[2], arm5[3], arm5[4], g];
        let r = a.run_keys(&[(0.6, k(1350.0)), (1.4, k(1350.0))], STAY);
        assert_eq!(r["ok"], true, "{r}");
        assert_eq!(*limits.lock().unwrap(), vec![HOLD_FRAC]);
        // 쥔 동안 명령은 지금 집게 − HOLD_STEP 아래로 내려가지 않는다
        assert!(a.bus().goal[5] >= 1600.0 - HOLD_STEP - 1.0, "{}", a.bus().goal[5]);
        let r = a.run_keys(&[(0.4, k(2000.0))], STAY);
        assert_eq!(r["ok"], true, "{r}");
        assert_eq!(*limits.lock().unwrap(), vec![HOLD_FRAC, 1.0]);
        let log = std::fs::read_to_string(&path).unwrap();
        for ev in ["gripper_contact", "gripper_hold", "gripper_release"] {
            assert!(log.contains(ev), "{ev} 없음:\n{log}");
        }
    }

    #[test]
    fn roll_stays_where_the_camera_cable_is_free() {
        assert!([1004.0, 2072.0, 2960.0].iter().all(|t| roll_ok(*t)) && [221.0, 900.0, 3200.0].iter().all(|t| !roll_ok(*t)));
    }

    /// 도구가 계획할 수 있는 양 끝은 받는다(도구의 틱은 관절 영점을 뺀 것). 스트림의 목표는 그 끝에서 선다
    #[test]
    fn the_server_and_the_tools_agree_on_the_roll_ends() {
        let mut robot = kin::load(&crate::calib::real_xml()).unwrap();
        robot.apply_calib(&crate::calib::default_path()).unwrap();
        let robot = robot.in_model();
        for r in [kin::ROLL.0, kin::ROLL.1] {
            let t = crate::source::ticks(&robot, &[0.0, 0.0, 0.0, 0.0, r, 0.0])[4];
            assert!(roll_ok(t) && (t - roll_ends().0).abs().min((t - roll_ends().1).abs()) < 1.0, "{t}");
        }
        let (a, ..) = arm(None, 0.0);
        let mut f = Flow::new(&[2047, 2047, 2047, 2047, 2047, 2400]);
        let g = (0..60).map(|_| a.flow_goal(&mut f, &[2047.0, 2047.0, 2047.0, 2047.0, 3800.0, 2400.0])[4]).fold(0.0, f64::max);
        assert!((g - roll_ends().1).abs() < 1.0, "{g}");
    }

    /// 든 채 다음 요청으로 옮기는 동안 집게 목표는 처음부터 끝까지 물체 안쪽에 있다
    #[test]
    fn a_held_object_is_squeezed_through_the_next_request() {
        let (a, _, path) = arm(None, 1600.0);
        let k = |x: f64, g: f64| [x, 2047.0, 2047.0, 2047.0, 2047.0, g];
        assert_eq!(a.run_keys(&[(0.6, k(2047.0, 1333.0)), (1.2, k(2047.0, 1333.0))], STAY)["ok"], true);
        let dir = path.with_extension("held");
        a.trace_to(dir.clone(), Value::Null);
        let r = a.run_keys(&[(0.6, k(2247.0, 1333.0))], STAY);
        let t = std::fs::read_to_string(r["trace"].as_str().unwrap()).unwrap();
        let g: Vec<f64> = t.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()?["cmd"][5].as_f64()).collect();
        assert!(a.holds() && g.len() > 20 && g.iter().all(|x| (x - 1600.0 + HOLD_STEP).abs() < 2.0), "{g:?}");
        let _ = std::fs::remove_dir_all(dir);
    }

    /// 든 채 충돌로 서거나 스트림이 끊겨도 집게는 계속 조인다(실물: 든 채 선 다섯 번 모두 집게 부하가 0–48 로 빠졌다)
    #[test]
    fn a_stop_does_not_let_go_of_the_object() {
        let k = |x: f64, g: f64| [2047.0, x, 2047.0, 2047.0, 2047.0, g];
        let grab = |a: &Arc<Arm<Fake>>| assert!(a.run_keys(&[(0.6, k(2047.0, 1333.0)), (1.2, k(2047.0, 1333.0))], STAY)["ok"] == true && a.holds());
        let (a, ..) = arm(Some(1), 1600.0);
        grab(&a);
        let r = a.run_keys(&[(1.0, k(1547.0, 1333.0))], STAY);
        assert!(r["ok"] == false && a.holds() && a.bus().goal[5] == 1600.0 - HOLD_STEP, "{r} {}", a.bus().goal[5]);

        let (a, ..) = arm(None, 1600.0);
        grab(&a);
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut c = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let (b, s) = (a.clone(), l.accept().unwrap().0);
        let t = std::thread::spawn(move || b.h_move(s));
        writeln!(c, "{}", json!({"stream": true})).unwrap();
        BufReader::new(c.try_clone().unwrap()).read_line(&mut String::new()).unwrap();
        assert_eq!(a.bus().goal[5], 1600.0 - HOLD_STEP);
        drop(c);
        t.join().unwrap();
        assert!(a.holds() && a.bus().goal[5] == 1600.0 - HOLD_STEP, "{}", a.bus().goal[5]);
    }

    /// 정착하지 않고 끝난 동작은 다음 요청이 가던 목표에서 잇는다. 쥐면 바로 끝나는 요청은 남은 키를 기다리지 않는다
    #[test]
    fn unsettled_motion_goes_on_from_its_goal() {
        let (a, _, path) = arm(None, 1600.0);
        let k = |x: f64, g: f64| [x, 2047.0, 2047.0, 2047.0, 2047.0, g];
        let t = Instant::now();
        assert_eq!(a.run_keys(&[(0.4, k(2247.0, 2400.0))], End { settle: false, ..STAY })["ok"], true);
        assert!(t.elapsed().as_secs_f64() < 0.4 + BLEND + 0.1);
        // 서보가 목표에 못 미친 채여도 거기서 잇는다
        a.bus().pos[0] = 2200.0;
        let dir = path.with_extension("flow");
        a.trace_to(dir.clone(), Value::Null);
        let t = Instant::now();
        let r = a.run_keys(&[(0.6, k(2247.0, 1333.0)), (3.0, k(2247.0, 1333.0))], End { until_hold: true, ..STAY });
        assert!(r["ok"] == true && a.holds() && t.elapsed().as_secs_f64() < 1.5, "{r} {:?}", t.elapsed());
        let text = std::fs::read_to_string(r["trace"].as_str().unwrap()).unwrap();
        assert!(text.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()?["cmd"][0].as_f64()).all(|x| x > 2240.0));
        // 든 것을 놓고 다시 무는 요청은 놓기 전에 끝나지 않는다
        let r = a.run_keys(&[(0.5, k(2047.0, 1333.0)), (0.9, k(2047.0, 2100.0)), (1.8, k(2147.0, 1333.0)), (4.0, k(2147.0, 1333.0))], End { until_hold: true, ..STAY });
        assert!(r["ok"] == true && a.holds() && r["pos"][0] == 2147, "{r}");
        let _ = std::fs::remove_dir_all(dir);
    }

    /// 계획한 자세에 있지 않으면 움직이지 않는다. 정착하지 않고 끝난 동작의 답에서 계획한 것은 팔이 그 목표까지 마저 간 뒤에도 받고, 그 길을 벗어났으면 거절한다
    #[test]
    fn a_plan_from_elsewhere_does_not_move_the_arm() {
        let k = |x: f64| [x, 2047.0, 2047.0, 2047.0, 2047.0, 2400.0];
        let said = |r: &Value| r["why"].as_str().is_some_and(|w| w.contains("planned from: joint 1 "));
        let (a, ..) = arm(None, 0.0);
        let r = a.run_from(&[(0.2, k(2200.0))], STAY, Some(k(1980.0)), &mut || false);
        assert!(said(&r) && !a.bus().on, "{r}");
        // 처짐만큼 다른 것과 집게가 다른 것은 같은 자리다
        assert_eq!(a.run_from(&[(0.2, k(2200.0))], STAY, Some([2100.0, 2047.0, 2047.0, 2047.0, 2047.0, 1400.0]), &mut || false)["ok"], true);

        // 뒤처진 채 끝난 동작: 답은 2247 쯤, 목표는 2600
        let flow = End { settle: false, ..STAY };
        for (moved, ok) in [(None, true), (Some(2500.0), true), (Some(2047.0), false)] {
            let (a, ..) = arm(None, 0.0);
            *a.went.lock().unwrap() = Some(([2247, 2047, 2047, 2047, 2047, 2400], k(2600.0)));
            a.bus().pos[0] = moved.unwrap_or(2600.0);
            let r = a.run_from(&[(0.2, k(2650.0))], flow, Some(k(2247.0)), &mut || false);
            assert!(r["ok"] == ok && said(&r) != ok, "{moved:?} {r}");
        }
        // 바로 이어지는 요청들
        let (a, ..) = arm(None, 0.0);
        let mut at = k(2047.0);
        for i in 1..=5 {
            let r = a.run_from(&[(0.15, k(2047.0 + 150.0 * i as f64))], flow, Some(at), &mut || false);
            assert_eq!(r["ok"], true, "{i} {r}");
            at = std::array::from_fn(|i| r["pos"][i].as_f64().unwrap());
        }
    }

    /// 끝까지 닫지 않는 키는 미리 오므리는 것: 집게가 목표에 못 미쳐 서도 문 것이 아니다
    #[test]
    fn a_preshape_is_not_a_grasp() {
        let (a, limits, _) = arm(None, 1960.0);
        let k = |g: f64| [2047.0, 2047.0, 2047.0, 2047.0, 2047.0, g];
        let r = a.run_keys(&[(0.4, k(1940.0)), (0.8, k(1940.0))], STAY);
        assert!(r["ok"] == true && !a.holds() && limits.lock().unwrap().is_empty(), "{r}");
    }

    /// 닫는 키가 끝난 뒤에야 물체에 닿아도(집게가 늦음) 같은 목표를 지키는 다음 키에서 물었다고 본다
    #[test]
    fn a_late_jaw_is_caught_in_the_next_key() {
        let (a, ..) = arm(None, 1420.0);
        let k = |g: f64| [2047.0, 2047.0, 2047.0, 2047.0, 2047.0, g];
        let r = a.run_keys(&[(0.32, k(1350.0)), (1.0, k(1350.0))], STAY);
        assert!(r["ok"] == true && a.holds(), "{r}");
    }

    /// 스트림에 목표 다섯 개를 보내고 `after` 를 한 뒤 끝 답을 읽는다
    fn stream(after: impl FnOnce(&mut TcpStream)) -> (Value, Duration, [f64; 6]) {
        let (a, ..) = arm(None, 0.0);
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut c = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let (b, s) = (a.clone(), l.accept().unwrap().0);
        std::thread::spawn(move || b.h_move(s));
        c.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut lines = BufReader::new(c.try_clone().unwrap()).lines();
        let mut say = |c: &mut TcpStream, v: Value| -> Value {
            writeln!(c, "{v}").unwrap();
            serde_json::from_str(&lines.next().unwrap().unwrap()).unwrap()
        };
        assert_eq!(say(&mut c, json!({"stream": true}))["stream"], true);
        for i in 1..=5 {
            assert_eq!(say(&mut c, json!({"goal": [2047 + 10 * i, 2047, 2047, 2047, 2047, 2400]}))["ok"], true);
        }
        let t = Instant::now();
        after(&mut c);
        let end = serde_json::from_str(&lines.next().unwrap().unwrap()).unwrap();
        let goal = a.bus().goal;
        (end, t.elapsed(), goal)
    }

    #[test]
    fn total_push_stays_within_the_power_supply() {
        // 무엇에 막혀 세 · 네 관절이 끝까지 미는 팔. 부하는 4 칸(0.08 초) 전 세기를 따르고, 실물 기록에서 가장 빨랐던 만큼 한 칸에 170 씩 커진다
        for full in [2500.0, 3000.0, 4000.0] {
            let (mut k, mut past, mut top, mut end) = ((1.0, 0.0), std::collections::VecDeque::from([1.0; 4]), 0f64, vec![]);
            for i in 0..200 {
                let sum = (170.0 * i as f64).min(full) * past.pop_back().unwrap();
                (top, end) = (top.max(sum), if i > 100 { [end, vec![sum]].concat() } else { end });
                k = ease_off(k, &[(sum / 6.0) as u16; 6]);
                past.push_front(k.0);
            }
            println!("막힌 힘 {full}: 가장 큰 합 {top:.0}, 뒤 평균 {:.0}", end.iter().sum::<f64>() / end.len() as f64);
            assert!(top < 2300.0, "{full}: {top}");
            assert!(end.iter().all(|&s| s < 2200.0), "{full}: {end:?}");
        }
        // 한도 아래의 평소 움직임은 줄이지 않는다
        assert_eq!(ease_off((1.0, 1690.0), &[500, 500, 300, 200, 100, 100]).0, 1.0);
    }

    #[test]
    fn stream_grips_like_keys() {
        // 1600 틱에서 막히는 물체를 스트림으로 닫음: 0.3 s 뒤 70 % 로 쥐고 답에 hold, 열면 놓음
        let (a, limits, _) = arm(None, 1600.0);
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut c = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let (b, s) = (a.clone(), l.accept().unwrap().0);
        std::thread::spawn(move || b.h_move(s));
        c.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut r = BufReader::new(c.try_clone().unwrap());
        let mut say = |v: Value| -> Value {
            c.write_all(format!("{v}\n").as_bytes()).unwrap();
            let mut l = String::new();
            r.read_line(&mut l).unwrap();
            serde_json::from_str(&l).unwrap()
        };
        assert_eq!(say(json!({"stream": true}))["stream"], true);
        let mut to = |g0: f64, g1: f64, n: i32| {
            let mut v = Value::Null;
            for i in 0..n {
                v = say(json!({"goal": [2047, 2047, 2047, 2047, 2047, g0 + (g1 - g0) * (i as f64 / 20.0).min(1.0)]}));
                std::thread::sleep(POLL);
            }
            v
        };
        let v = to(2400.0, 1350.0, 60);
        assert!(v["hold"] == true && v["ok"] == true, "{v}");
        assert_eq!(*limits.lock().unwrap(), vec![HOLD_FRAC]);
        let v = to(1350.0, 2300.0, 30);
        assert!(v["hold"] == false, "{v}");
        assert_eq!(*limits.lock().unwrap(), vec![HOLD_FRAC, 1.0]);
        // 정책은 목표를 읽은 자리 130 틱 앞에 두어 막힌 뒤에는 목표가 몇 틱씩 오르내린다: 그래도 쥔 것이다
        let mut p = 2300.0;
        let mut v = Value::Null;
        for i in 0..90 {
            v = say(json!({"goal": [2047, 2047, 2047, 2047, 2047, p - 130.0 + (i % 3) as f64 * 3.0]}));
            p = v["pos"][5].as_f64().unwrap();
            std::thread::sleep(POLL);
        }
        assert!(v["hold"] == true && v["ok"] == true, "{v}");
    }

    /// 한 동작이 도는 동안 온 다른 연결의 요청은 시작하지 않는다. 끝난 뒤에는 받는다
    #[test]
    fn one_motion_at_a_time() {
        let (a, ..) = arm(None, 0.0);
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let at = l.local_addr().unwrap();
        let b = a.clone();
        std::thread::spawn(move || l.incoming().flatten().for_each(|c| { let b = b.clone(); std::thread::spawn(move || b.h_move(c)); }));
        let go = move |pan: f64| -> Value {
            let mut c = TcpStream::connect(at).unwrap();
            writeln!(c, "{}", json!({"keys": [[0.6, [pan, 2047, 2047, 2047, 2047, 2400]]]})).unwrap();
            let mut l = String::new();
            BufReader::new(c).read_line(&mut l).unwrap();
            serde_json::from_str(&l).unwrap()
        };
        let first = std::thread::spawn(move || go(2147.0));
        std::thread::sleep(Duration::from_millis(200));
        let second = go(1947.0);
        assert!(second["ok"] == false && second["why"].as_str().unwrap().contains("another motion"), "{second}");
        let first = first.join().unwrap();
        assert!(first["ok"] == true && first["pos"][0] == 2147, "{first}");
        assert_eq!(go(2047.0)["ok"], true);
    }

    /// 동작 포트를 연 가짜 팔: (팔, 주소)
    fn served(block: f64) -> (Arc<Arm<Fake>>, std::net::SocketAddr) {
        let (a, ..) = arm(None, block);
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let (at, b) = (l.local_addr().unwrap(), a.clone());
        std::thread::spawn(move || l.incoming().flatten().for_each(|c| { let b = b.clone(); std::thread::spawn(move || b.h_move(c)); }));
        (a, at)
    }
    /// 한 줄 보내고 답 한 줄
    fn tell(at: std::net::SocketAddr, v: Value) -> Value {
        let mut c = TcpStream::connect(at).unwrap();
        writeln!(c, "{v}").unwrap();
        let mut l = String::new();
        BufReader::new(c).read_line(&mut l).unwrap();
        serde_json::from_str(&l).unwrap()
    }
    /// 회전 관절이 3 초에 1600 틱을 가는 동작(533 틱/s), 끝나면 토크 끔
    fn long(g: f64) -> Value {
        json!({"keys": [[3.0, [3647, 2047, 2047, 2047, 2047, g]]], "torque_off_end": true})
    }

    /// 멈추라고 하면 길 위에서 부드럽게 서고 토크는 켜 둔다. 쥔 것은 놓지 않는다. 다음 동작은 바로 받는다
    #[test]
    fn a_stop_request_ends_the_running_motion() {
        for block in [0.0, 1600.0] {
            let (a, at) = served(block);
            if block > 0.0 {
                assert_eq!(tell(at, json!({"keys": [[0.6, [2047, 2047, 2047, 2047, 2047, 1333]], [1.2, [2047, 2047, 2047, 2047, 2047, 1333]]]}))["ok"], true);
            }
            let run = std::thread::spawn(move || tell(at, long(if block > 0.0 { 1333.0 } else { 2400.0 })));
            std::thread::sleep(Duration::from_millis(800));
            let mut seen = vec![];
            let t = Instant::now();
            assert_eq!(tell(at, json!({"stop": true})), json!({"ok": true, "running": true}));
            while !run.is_finished() {
                seen.push((t.elapsed().as_secs_f64(), a.bus().goal[0]));
                std::thread::sleep(Duration::from_millis(5));
            }
            let r = run.join().unwrap();
            assert!(r["ok"] == false && r["why"].as_str().unwrap().starts_with("stopped by request") && a.bus().on, "{r}");
            assert!(t.elapsed().as_secs_f64() < 1.2, "{:?}", t.elapsed());
            // 되돌아가거나 튀지 않고 선다: 533 틱/s 에서 0.2 초에 멈추면 53 틱
            let (first, last) = (seen[0].1, a.bus().goal[0]);
            assert!(seen.windows(2).all(|w| w[1].1 >= w[0].1) && last - first < 53.0 + 40.0 && last < 2700.0, "{seen:?}");
            assert!(a.holds() == (block > 0.0) && (block == 0.0 || a.bus().goal[5] == 1600.0 - HOLD_STEP));
            assert_eq!(tell(at, json!({"keys": [[0.3, [last, 2047, 2047, 2047, 2047, 2400]]]}))["ok"], true);
        }
    }

    /// 도는 것이 없을 때 온 멈춤은 곧 오는 동작 하나를 세우고, 그 뒤와 한참 뒤의 것은 그대로 간다
    #[test]
    fn a_stop_between_two_motions_catches_the_next() {
        let (a, at) = served(0.0);
        let go = || tell(at, json!({"keys": [[0.2, [2100, 2047, 2047, 2047, 2047, 2400]]]}));
        assert_eq!(tell(at, json!({"stop": true}))["running"], false);
        assert!(go()["why"].as_str().unwrap().contains("not started") && !a.bus().on);
        assert_eq!(go()["ok"], true);
        // 쉬러 가는 것은 멈춤 바로 뒤에도 된다
        assert_eq!(tell(at, json!({"stop": true}))["running"], false);
        let r = tell(at, json!({"keys": [[0.3, [2047, 2047, 2047, 2047, 2047, 2400]]], "torque_off_end": true}));
        assert!(r["ok"] == true && r["pos"][0] == 2047 && !a.bus().on, "{r}");
        assert_eq!(tell(at, json!({"stop": true}))["running"], false);
        std::thread::sleep(Duration::from_secs_f64(HALT_NEXT + 0.1));
        assert_eq!(go()["ok"], true);
    }

    #[test]
    fn a_stop_request_ends_a_stream() {
        let (a, at) = served(0.0);
        let mut c = TcpStream::connect(at).unwrap();
        c.set_nodelay(true).unwrap();
        let mut r = BufReader::new(c.try_clone().unwrap());
        let mut say = |v: Value| -> Value {
            c.write_all(format!("{v}\n").as_bytes()).unwrap();
            let mut l = String::new();
            r.read_line(&mut l).unwrap();
            serde_json::from_str(&l).unwrap()
        };
        say(json!({"stream": true}));
        assert_eq!(say(json!({"goal": [2060, 2047, 2047, 2047, 2047, 2400]}))["ok"], true);
        assert_eq!(tell(at, json!({"stop": true}))["running"], true);
        let end = say(json!({"goal": [2070, 2047, 2047, 2047, 2047, 2400]}));
        assert!(end["ok"] == false && end["why"] == "stopped by request" && a.bus().on, "{end}");
    }

    /// 부른 쪽이 답 전에 떠나면 선다. 보내기만 닫고 기다리는 쪽에는 끝까지 가서 답한다
    #[test]
    fn a_motion_ends_when_its_caller_is_gone() {
        let (a, at) = served(0.0);
        let mut c = TcpStream::connect(at).unwrap();
        writeln!(c, "{}", json!({"keys": long(2400.0)["keys"]})).unwrap();
        std::thread::sleep(Duration::from_millis(600));
        assert!(a.halt.lock().unwrap().0);
        drop(c);
        let t = Instant::now();
        while a.halt.lock().unwrap().0 {
            assert!(t.elapsed().as_secs_f64() < 1.5, "아직 돈다");
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(a.bus().goal[0] < 2700.0 && a.bus().on, "{}", a.bus().goal[0]);

        let mut c = TcpStream::connect(at).unwrap();
        writeln!(c, "{}", json!({"keys": [[1.0, [2047, 2047, 2047, 2047, 2047, 2400]]]})).unwrap();
        c.shutdown(std::net::Shutdown::Write).unwrap();
        let mut l = String::new();
        BufReader::new(c).read_line(&mut l).unwrap();
        let r: Value = serde_json::from_str(&l).unwrap();
        assert!(r["ok"] == true && r["pos"][0] == 2047, "{l}");
    }

    /// 쉬러 가는 동작은 부른 쪽이 떠나도 끝까지 가서 토크를 끈다
    #[test]
    fn going_to_rest_outlives_its_caller() {
        let (a, at) = served(0.0);
        let mut c = TcpStream::connect(at).unwrap();
        writeln!(c, "{}", json!({"keys": [[1.2, [2447, 2047, 2047, 2047, 2047, 2400]]], "torque_off_end": true})).unwrap();
        std::thread::sleep(Duration::from_millis(400));
        assert!(a.halt.lock().unwrap().0 && a.bus().on);
        drop(c);
        let t = Instant::now();
        while a.halt.lock().unwrap().0 {
            assert!(t.elapsed().as_secs_f64() < 5.0, "아직 돈다");
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(a.bus().pos[0] == 2447.0 && !a.bus().on, "{}", a.bus().pos[0]);
    }

    /// 틱 하나가 수가 아니면 그 관절을 가운데로 보내지 않고 거절한다
    #[test]
    fn a_key_with_a_hole_does_not_move_the_arm() {
        let (a, ..) = arm(None, 0.0);
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut c = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let (b, s) = (a.clone(), l.accept().unwrap().0);
        std::thread::spawn(move || b.h_move(s));
        let mut r = BufReader::new(c.try_clone().unwrap());
        for bad in [json!([[0.1, [f64::NAN, 2047, 2047, 2047, 2047, 2400]]]), json!([[0.1, [2100, 2047, 2047, 2047, 2047, 2400]], [0.2, [2100, 2047]]])] {
            writeln!(c, "{}", json!({"keys": bad})).unwrap();
            let mut l = String::new();
            r.read_line(&mut l).unwrap();
            assert!(l.contains("did not move") && !a.bus().on, "{l}");
        }
    }

    /// 웹 페이지가 보낸 HTTP 요청의 본문은 동작 명령으로 읽히지 않는다: 첫 줄에서 끊긴다. 도중의 틀린 줄도 같다
    #[test]
    fn a_web_page_cannot_move_the_arm() {
        let keys = r#"{"keys": [[0.1, [2300, 2047, 2047, 2047, 2047, 2400]]]}"#;
        let head = |m: &str| format!("{m} / HTTP/1.1\r\nHost: 127.0.0.1:7757\r\nContent-Type: text/plain;charset=UTF-8\r\nContent-Length: {}\r\n\r\n", keys.len());
        for text in [format!("{}{keys}", head("POST")), format!("{}{keys}\n", head("POST")), format!("{}{keys}\n{keys}\n", head("PUT")), format!("\r\n{keys}\n"), format!("{{\"keys\": 1}}\nhello\n{keys}\n")] {
            let (a, ..) = arm(None, 0.0);
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            let mut c = TcpStream::connect(l.local_addr().unwrap()).unwrap();
            let (b, s) = (a.clone(), l.accept().unwrap().0);
            c.write_all(text.as_bytes()).unwrap();
            // 보내기를 닫지 않아도 서버가 스스로 끊는다
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || tx.send(b.h_move(s)));
            rx.recv_timeout(Duration::from_secs(5)).expect("연결을 끊지 않음");
            assert!(!a.bus().on && a.bus().pos[0] == 2047.0, "{text}");
        }
    }

    #[test]
    fn stream_ends_when_told() {
        let (end, _, goal) = stream(|c| writeln!(c, "{}", json!({"end": true})).unwrap());
        assert_eq!(end["ok"], true, "{end}");
        assert_eq!(goal[0], 2097.0);
    }

    #[test]
    fn stream_stops_on_silence_while_connected() {
        let (end, took, _) = stream(|_| {});
        assert_eq!(end["why"], "stream lost", "{end}");
        assert!(took >= STREAM_WAIT && took < STREAM_WAIT + Duration::from_secs(2), "{took:?}");
    }

    /// 전원 한도에 걸려 목표를 당겼으면 기록에도 당긴 틱이 남는다(sysid 가 이것으로 서보를 맞춘다)
    #[test]
    fn the_trace_has_the_ticks_that_were_sent() {
        let (a, _, path) = arm(None, 0.0);
        let dir = path.with_extension("eased");
        let mut tr = Trace::open(Some(&dir), json!({}));
        let file = tr.path.clone();
        *a.cur.lock().unwrap() = Some(([2047, 2047, 2047, 2047, 2047, 2400], [500; 6]));
        *a.push.lock().unwrap() = (1.0, 3000.0);
        a.guard(&[2147.0, 2047.0, 2047.0, 2047.0, 2047.0, 2400.0], &mut Watch::default(), "", &mut tr);
        tr.close(json!({}));
        let sent = a.bus().goal[0];
        let row: Value = std::fs::read_to_string(file).unwrap().lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()).find(|r| r["cmd"].is_array()).unwrap();
        assert!(sent < 2147.0 && row["cmd"][0] == sent as u16, "{sent} {row}");
        let _ = std::fs::remove_dir_all(dir);
    }

    /// 전원이 약해 팔의 힘을 빼도 쥔 물체는 같은 힘으로 조인다. 그대로 선 뒤에도
    #[test]
    fn a_weak_supply_does_not_loosen_the_grip() {
        let (a, ..) = arm(None, 1600.0);
        *a.cur.lock().unwrap() = Some(([2047, 2047, 2047, 2047, 2047, 1600], [1000, 1000, 1000, 0, 0, 300]));
        a.grip.lock().unwrap().0 = Phase::Hold(1600.0);
        for _ in 0..20 {
            a.set_goal(&[2247.0, 2047.0, 2047.0, 2047.0, 2047.0, 1600.0 - HOLD_STEP]);
        }
        let g = a.bus().goal;
        assert!(g[0] < 2147.0 && g[5] == 1600.0 - HOLD_STEP, "{g:?}");
        a.set_goal(&a.stay(&[2047, 2047, 2047, 2047, 2047, 1600]).map(|x| x as f64));
        assert_eq!(a.bus().goal[5], 1600.0 - HOLD_STEP);
        // 아직 물지 않은 집게는 팔과 함께 줄인다
        a.grip.lock().unwrap().0 = Phase::Free;
        (0..5).for_each(|_| drop(a.set_goal(&[2047.0, 2047.0, 2047.0, 2047.0, 2047.0, 1333.0])));
        assert!(a.bus().goal[5] > 1400.0, "{}", a.bus().goal[5]);
    }

    #[test]
    fn trace_records_every_goal() {
        let (a, _, path) = arm(None, 0.0);
        let dir = path.with_extension("trace");
        a.trace_to(dir.clone(), json!([{"id": 1, "cw_dead": 1}]));
        let r = a.run_keys(&[(0.2, [2100.0, 2047.0, 2047.0, 2047.0, 2047.0, 2400.0])], STAY);
        let f = r["trace"].as_str().expect("trace 경로");
        let lines: Vec<Value> = std::fs::read_to_string(f).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        assert_eq!(lines[0]["start"][0], 2047);
        assert_eq!(lines[0]["registers"][0]["cw_dead"], 1);
        let rows: Vec<&Value> = lines.iter().filter(|l| l.get("tc").is_some()).collect();
        assert!(rows.len() >= 10, "{}", rows.len());
        assert!(rows.windows(2).all(|w| w[0]["tc"].as_f64() <= w[1]["tc"].as_f64() && w[0]["tc"].as_f64() <= w[0]["tr"].as_f64()));
        assert_eq!(rows.last().unwrap()["cmd"][0], 2100);
        assert!(lines.last().unwrap()["end"]["ok"] == true);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// 같은 방향의 키 셋은 한 번에 지나가고, 처음과 끝에서만 선다. 꺾이는 키는 조금만 안쪽으로 돈다
    #[test]
    fn keys_on_the_way_are_passed_without_stopping() {
        let q = |x: f64, y: f64| [x, y, 0.0, 0.0, 0.0, 0.0];
        let v = |k: &[(f64, [f64; 6])], t: f64| (goal_at(&[0.0; 6], k, t + 1e-4)[0] - goal_at(&[0.0; 6], k, t - 1e-4)[0]) / 2e-4;
        let k = [(0.5, q(200.0, 0.0)), (1.0, q(400.0, 0.0)), (1.5, q(600.0, 0.0))];
        assert!((25..=150).all(|i| (v(&k, i as f64 / 100.0) - 400.0).abs() < 1.0));
        assert!(v(&k, 0.001) < 5.0 && v(&k, 1.5 + BLEND - 0.001) < 5.0 && (0..200).all(|i| v(&k, i as f64 / 100.0) < 400.1));
        // 직각으로 꺾임: 모서리에서 가장 가까운 때의 거리
        let k = [(1.0, q(400.0, 0.0)), (2.0, q(400.0, 400.0))];
        let near = (80..150).map(|i| { let g = goal_at(&[0.0; 6], &k, i as f64 / 100.0); (g[0] - 400.0).hypot(g[1]) }).fold(f64::MAX, f64::min);
        assert!(near > 4.0 && near < 10.0, "{near}");
    }

    /// 쉬러 가는 동작은 같은 자리에 속도 0 으로 내려앉고, 그 앞은 그대로다
    #[test]
    fn a_motion_to_rest_lands_softly() {
        let (p0, keys) = ([2000.0; 6], [(0.5, [1600.0; 6]), (1.5, [2400.0; 6])]);
        let soft = land(&p0, &keys);
        let end = soft.last().unwrap();
        assert!((end.0 - 2.0).abs() < 1e-9 && end.1 == [2400.0; 6], "{end:?}");
        assert!((0..=10).all(|i| goal_at(&p0, &keys, 0.1 * i as f64) == goal_at(&p0, &soft, 0.1 * i as f64)));
        let v = |k: &[(f64, [f64; 6])], left: f64| {
            let t = (0..4000).map(|i| i as f64 * 1e-3).find(|t| goal_at(&p0, k, *t)[1] > 2400.0 - left).unwrap();
            (goal_at(&p0, k, t + 0.005)[1] - goal_at(&p0, k, t - 0.005)[1]) / 0.01
        };
        assert!(v(&keys, 20.0) > 500.0 && v(&soft, 20.0) < 300.0 && v(&soft, 5.0) < 160.0, "{} {} {}", v(&keys, 20.0), v(&soft, 20.0), v(&soft, 5.0));
        assert_eq!(land(&p0, &[(1.0, p0)]), [(1.0, p0)]);
    }

    #[test]
    fn goal_at_follows_keys() {
        let keys = [(1.0, [100.0; 6]), (2.0, [50.0; 6])];
        assert_eq!(goal_at(&[0.0; 6], &keys, 0.0), [0.0; 6]);
        let g = goal_at(&[0.0; 6], &keys, 0.5 + BLEND / 2.0);
        assert!((0..5).all(|i| (g[i] - 50.0).abs() < 1e-6) && (g[5] - 50.0 + 100.0 * BLEND / 2.0).abs() < 1e-6, "{g:?}");
        assert!(goal_at(&[0.0; 6], &keys, 2.0 + TAIL).iter().all(|x| (x - 50.0).abs() < 1e-9));
    }

    #[test]
    fn state_at_interpolates_ring() {
        let (a, _, _) = arm(None, 0.0);
        {
            let mut g = a.ring.lock().unwrap();
            g.push_back((10.0, [100; 6]));
            g.push_back((10.1, [200; 6]));
        }
        assert!((a.state_at(10.05).unwrap()[0] - 150.0).abs() < 1e-6);
        assert_eq!(a.state_at(9.0).unwrap()[0], 100.0);
        assert_eq!(a.state_at(11.0).unwrap()[0], 200.0);
    }
}
