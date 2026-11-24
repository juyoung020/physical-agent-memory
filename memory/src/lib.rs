//! 책상 물체 장기 기억.
//!
//! 장면마다 받는 것: 시각, 카메라 자세(FK), 집게 열림, 물체 관측(마스크 → 책상 평면 발자국, 사진 벡터, 색 분포).
//! 하는 일:
//! - 같은 물체 잇기: 사진 벡터(대표 사진 여러 장) · 색 · 크기 · 자리로 점수를 매겨 기억 속 물체와 짝짓는다.
//!   자리가 멀어도 생김새가 충분히 같으면 "옮겨진 같은 물체"로 잇는다(다음 날 다른 곳에 둔 지우개도 같은 번호).
//! - 안 보임 증거: 기억 속 자리가 화면 안 · 가려지지 않음 · 그런데 안 보임 → 확신도를 낮추고 몇 번 쌓이면 "옮겨짐".
//!   다른 물체 마스크가 그 자리를 덮으면 "가려짐 추정"으로 자리를 그대로 둔다.
//! - 시간 감쇠: 확신도는 마지막으로 본 뒤 반감기(기본 3 일)로 천천히 줄고, 알려진 물체는 지우지 않는다.
//! - 자주 있던 곳: 머문 자리(방문) 기록을 4 cm 로 묶어 머문 시간 비율로.
//!
//! 좌표: 로봇 베이스(x 앞, y 왼쪽, z 위), m · rad. 책상 평면 z = kin::DESK_Z.

pub mod geom;
pub mod query;
pub mod store;

use kin::V3;
use serde::{Deserialize, Serialize};

/// 사진 · 글 벡터 차원(PE-Core L14-336)
pub const DIM: usize = 1024;

/// 조절 값(시작할 때 한 번)
#[derive(Clone, Debug)]
pub struct Params {
    /// 확신도 반감기(마지막으로 본 뒤, 초)
    pub half_life_s: f64,
    /// 같은 자리로 보는 거리(m, 물체 길이의 절반과 큰 쪽)
    pub near_m: f64,
    /// 자리가 달라도 같은 물체로 잇는 사진 벡터 코사인
    pub reid_cos: f32,
    /// 같은 자리에서 같은 물체로 보는 사진 벡터 코사인
    pub local_cos: f32,
    /// "옮겨짐"으로 바꾸는 안 보임 증거 수
    pub miss_to_moved: u32,
    /// 새 물체를 굳히는 관측 수(그 전엔 잠정, 잠정 물체는 오래 안 보이면 지움)
    pub confirm_obs: u32,
    pub tentative_ttl_s: f64,
}
impl Default for Params {
    fn default() -> Self {
        Params {
            half_life_s: 3.0 * 86400.0,
            near_m: 0.035,
            reid_cos: 0.86,
            local_cos: 0.62,
            miss_to_moved: 3,
            confirm_obs: 3,
            tentative_ttl_s: 20.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum State {
    /// 마지막으로 본 자리에 있다고 봄
    Seen,
    /// 그 자리가 다른 물체에 가려 안 보였음(자리 그대로)
    Occluded,
    /// 그 자리를 봤는데 없었음(어디로 옮겨졌는지 모름)
    Moved,
    /// 집게에 쥐어져 있음
    Held,
}

/// 한 자리에 머문 기록
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Visit {
    pub t0: f64,
    pub t1: f64,
    pub x: f64,
    pub y: f64,
    pub yaw: f64,
    pub n: u32,
}

/// 확인용 카메라 자세
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ViewPose {
    /// 팔 관절 5 개(rad)
    pub joints_rad: [f64; 5],
    /// 서보 틱(관절 5 개 + 집게 열림)
    pub ticks: [i32; 6],
    pub cam_pos: V3,
    /// "ik"(물체 위에서 내려다보는 자세를 풂) · "seen_from"(실제로 그 물체를 잘 본 자세)
    pub source: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Object {
    pub id: u32,
    /// 사진이 가장 닮은 이름(이름 표)과 그 몫
    pub name: String,
    pub name_p: f32,
    /// 이름 표 투표(관측마다 사진이 가장 닮은 이름의 몫을 더함, 이름 = 최다 득표)
    #[serde(default)]
    pub name_votes: std::collections::BTreeMap<String, f32>,
    /// 사람·에이전트가 붙인 이름(있으면 이것을 먼저)
    #[serde(default)]
    pub label: Option<String>,
    pub state: State,
    pub confirmed: bool,
    /// 발자국 중심(책상 위, z = 책상 + 높이/2)
    pub pos: V3,
    /// 긴 축 방향(rad, x 축에서, −π/2..π/2]
    pub yaw: f64,
    /// 긴 변 · 짧은 변 · 높이(m)
    pub size: [f64; 3],
    pub first_seen: f64,
    pub last_seen: f64,
    /// 마지막으로 자리·자세를 고친 시각
    pub last_pose: f64,
    pub n_obs: u32,
    /// 확신도(마지막으로 본 시각 기준, 0..1). 지금 값은 `conf_now`
    pub conf: f32,
    pub misses: u32,
    #[serde(default)]
    pub last_miss: f64,
    /// 색 분포(RGB 4×4×4, 합 1)
    pub color: Vec<f32>,
    pub visits: Vec<Visit>,
    /// 잘 본 자세(관절 5 개 rad)와 그때 화면 중심에서 떨어진 정도(작을수록 좋음)
    #[serde(default)]
    pub best_view: Option<([f64; 5], f64)>,
    /// 높이 추정용 광선(카메라 위치, 마스크 중심 방향) 최근 것
    #[serde(default)]
    pub rays: Vec<(V3, V3)>,
    /// 위에서 본 외곽선(가장 화면 가운데에서 본 온전한 관측, 꼭짓점 16 개 이하, 책상 좌표)
    #[serde(default)]
    pub shape: Vec<[f64; 2]>,
    /// 물체 원시 점(여러 관측)에서 구한 잡기 후보(접촉점 · 접근 · 폭 · 점수), 1 위가 앞
    #[serde(default)]
    pub grasps3: Vec<geom::Grasp3>,
    #[serde(default)]
    pub shape_q: f64,
    /// 닫힌 메쉬(SAM 3D Objects): 파일 · 물체 자세(pos, yaw) 틀에서 메쉬 틀로의 변환 · 측정 면 비율. 물체가 옮겨지면 함께 따라감
    #[serde(default)]
    pub mesh: Option<MeshInfo>,
    /// 서로 다른 카메라 자리(2 cm 넘게 떨어진)에서 본 횟수와 마지막 카메라 자리: 굳히기는 여러 자세에서 보여야
    #[serde(default)]
    pub views: u32,
    #[serde(default)]
    pub last_cam: V3,
    /// 관측 중심이 기억 자리에서 흩어진 정도(제곱 m 이동 평균, 진단용)
    #[serde(default)]
    pub spread: f64,
    /// 사진 벡터: 평균(길이 1) + 서로 다른 대표 사진들(최대 8). 파일 `emb/O<id>.bin`
    #[serde(skip)]
    pub emb: Vec<f32>,
    #[serde(skip)]
    pub exemplars: Vec<Vec<f32>>,
    /// DINOv3 개체 특징(CLS 768, 길이 1, 이동 평균) — 같은 종류 안에서 개체 구분용. 파일 `emb/O<id>_dino.bin`
    #[serde(skip)]
    pub dino: Vec<f32>,
}

/// 물체 메쉬 정보(파일 `objects/O<id>_mesh.ply`: 메쉬 틀 미터, 면마다 measured 표지)
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MeshInfo {
    pub file: String,
    /// 물체 자세 틀(pos, yaw 로 놓은 틀) ← 메쉬 틀, 3×4 행 우선
    pub t_obj_mesh: [[f64; 4]; 3],
    pub n_faces: usize,
    /// 관측으로 확인된 면 비율(나머지는 생성 모델이 추정한 면)
    pub measured_frac: f64,
    /// 주축 크기(m, 내림차순)
    pub extent: [f64; 3],
    pub made: f64,
    pub model: String,
}

impl Object {
    /// 사람이 붙인 이름 > 이름 표 최다 득표(몫 0.4 이상) > "?후보1/후보2"
    pub fn display_name(&self) -> String {
        if let Some(l) = &self.label {
            return l.clone();
        }
        if self.name_p >= 0.4 || self.name_votes.len() < 2 {
            return self.name.clone();
        }
        let mut v: Vec<(&String, &f32)> = self.name_votes.iter().collect();
        v.sort_by(|a, b| b.1.total_cmp(a.1));
        format!("?{}/{}", v[0].0, v[1].0)
    }
    /// 지금 확신도: 마지막으로 본 뒤 반감기로 줄되, 굳은 물체는 0.05 아래로 내려가지 않음
    pub fn conf_now(&self, t: f64, p: &Params) -> f32 {
        let age = (t - self.last_seen).max(0.0);
        let c = self.conf as f64 * 0.5f64.powf(age / p.half_life_s);
        (if self.confirmed { c.max(0.05) } else { c }) as f32
    }
    /// 사진 벡터 닮음: 평균과 대표 사진 중 가장 큰 코사인
    /// DINOv3 특징 닮음(없으면 None)
    pub fn dino_sim(&self, d: &[f32]) -> Option<f32> {
        (!self.dino.is_empty() && self.dino.len() == d.len()).then(|| cos(&self.dino, d))
    }
    pub fn look_sim(&self, e: &[f32]) -> f32 {
        let mut s = cos(&self.emb, e);
        for x in &self.exemplars {
            s = s.max(cos(x, e));
        }
        s
    }
    /// 자주 있던 곳: 방문을 4 cm 로 묶어 (중심, 몫, 방문 수, 마지막 시각), 몫 큰 순
    pub fn habits(&self) -> Vec<Habit> {
        let mut cl: Vec<Habit> = Vec::new();
        for v in &self.visits {
            let w = (v.t1 - v.t0).max(60.0); // 한 번 본 것도 1 분 머문 것으로
            if let Some(c) = cl.iter_mut().find(|c| ((c.x - v.x).powi(2) + (c.y - v.y).powi(2)).sqrt() < 0.04) {
                let s = c.weight + w;
                c.x = (c.x * c.weight + v.x * w) / s;
                c.y = (c.y * c.weight + v.y * w) / s;
                c.weight = s;
                c.visits += 1;
                c.last = c.last.max(v.t1);
            } else {
                cl.push(Habit { x: v.x, y: v.y, weight: w, share: 0.0, visits: 1, last: v.t1 });
            }
        }
        let tot: f64 = cl.iter().map(|c| c.weight).sum();
        for c in &mut cl {
            c.share = if tot > 0.0 { c.weight / tot } else { 0.0 };
        }
        cl.sort_by(|a, b| b.share.total_cmp(&a.share));
        cl
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Habit {
    pub x: f64,
    pub y: f64,
    #[serde(skip)]
    pub weight: f64,
    pub share: f64,
    pub visits: u32,
    pub last: f64,
}

pub fn cos(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
pub fn hist_sim(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }
    a.iter().zip(b).map(|(x, y)| x.min(*y)).sum()
}
fn ang_diff(a: f64, b: f64) -> f64 {
    // 긴 축은 π 주기
    let mut d = (a - b) % std::f64::consts::PI;
    if d > std::f64::consts::FRAC_PI_2 {
        d -= std::f64::consts::PI;
    }
    if d < -std::f64::consts::FRAC_PI_2 {
        d += std::f64::consts::PI;
    }
    d
}
pub fn wrap_yaw(a: f64) -> f64 {
    ang_diff(a, 0.0)
}

/// 장면 하나의 물체 관측 하나
#[derive(Clone, Debug)]
pub struct Obs {
    /// 화면 상자 x0 y0 x1 y1
    pub bbox: [usize; 4],
    pub score: f32,
    /// 발자국 중심(책상 평면 + 높이)
    pub ctr: V3,
    pub yaw: f64,
    pub len: f64,
    pub wid: f64,
    /// 위에서 본 외곽선(책상 좌표)
    pub hull: Vec<[f64; 2]>,
    /// 마스크가 화면 가장자리에 닿음(일부만 보임: 크기·자리는 덜 믿음)
    pub partial: bool,
    pub emb: Vec<f32>,
    /// DINOv3 특징(빈 벡터 = 없음)
    pub dino: Vec<f32>,
    pub color: Vec<f32>,
    /// 마스크 중심 광선(높이 추정용)
    pub ray: (V3, V3),
    /// 화면 중심에서 떨어진 정도(0 = 가운데, 1 = 가장자리)
    pub off_center: f64,
    /// 사진(잘라낸 jpg)을 새로 저장할 만큼 좋은지(store 가 씀)
    pub crop_jpg: Option<Vec<u8>>,
    /// 글로 찾은 검출의 이름(SAM 3 프롬프트가 이름 표에 있을 때, 예: "eraser"). 옮겨진 물체를 이름 · 크기로 다시 찾는 데 씀
    pub label: Option<String>,
}

/// 장면 하나
pub struct Frame<'a> {
    pub t: f64,
    pub cam: kin::Pose,
    pub intr: kin::Intr,
    /// 팔 관절 5 개(rad)
    pub joints: [f64; 5],
    /// 집게 0 닫힘 .. 1 열림
    pub grip: f64,
    pub tcp: V3,
    /// 집게 닫는 축(세계 단위 벡터, gripperframe z: 고정 턱 → 움직이는 턱). 쥠은 두 턱 사이 띠 안 물체에만
    pub jaw_axis: V3,
    /// 팔이 빨리 움직이는 중(흐림 · 시간 맞춤 오차가 큼): 자리 · 자세는 고치지 않고, 새 물체 · 안 보임 증거도 만들지 않음
    pub moving: bool,
    /// 카메라 자세가 확실한지(지도 쪽 게이트: SLAM 추적 성공 · SLAM↔FK 차 ≤ 3 mm · 0.5° · 관절 느림 · DA3 배율 일관).
    /// 거짓이면 `moving` 과 같이: 짝짓기 · 마지막 본 시각만, 자리 · 자세 · 새 물체 · 안 보임 증거 · 재식별 합치기는 하지 않음
    pub pose_ok: bool,
    pub obs: Vec<Obs>,
    /// 화면의 다른 물체 마스크(가림 판정): 화소 (u, v) 가 어떤 관측 마스크 안인지
    pub covered: &'a dyn Fn(f64, f64) -> Option<usize>,
    /// 화면에서 쓰지 않는 곳(집게가 보이는 곳)
    pub excluded: &'a dyn Fn(f64, f64) -> bool,
}

impl Memory {
    /// 읽기 전용 사본(물체 · 시각 · 로봇): 잠금 밖에서 오래 읽을 때(에이전트 등) — 원본 잠금을 잡은 채 다른 잠금을 기다리지 않게
    pub fn snapshot(&self) -> Memory {
        let mut m = Memory::new(self.robot.clone(), self.p.clone());
        m.objects = self.objects.clone();
        m.next_id = self.next_id;
        m.now = self.now;
        m
    }
}

impl Frame<'_> {
    /// 이 장면으로 자리 · 증거를 고치지 않음(팔이 빠름 또는 자세가 불확실)
    pub fn hold(&self) -> bool {
        self.moving || !self.pose_ok
    }
}

/// 기억 사건(history.jsonl 한 줄)
#[derive(Clone, Debug, Serialize)]
pub struct Event {
    pub t: f64,
    pub id: u32,
    pub ev: &'static str,
    pub name: String,
    pub x: f64,
    pub y: f64,
    pub yaw: f64,
    pub conf: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// 장면 처리 결과(뷰어·검증용)
#[derive(Clone, Debug, Default, Serialize)]
pub struct FrameReport {
    /// 관측마다 짝지은 물체 번호
    pub matched: Vec<Option<u32>>,
    pub new_ids: Vec<u32>,
    pub negative: Vec<u32>,
    pub occluded: Vec<u32>,
    /// 화면 안에 있어야 하는데 짝이 없어 사진으로 다시 확인할 물체(번호, 투영 상자)
    pub recheck: Vec<(u32, [usize; 4])>,
}

pub struct Memory {
    pub p: Params,
    pub objects: Vec<Object>,
    pub next_id: u32,
    pub events: Vec<Event>,
    /// 바뀐 것이 있어 저장할 것
    pub dirty: bool,
    pub robot: kin::Robot,
    /// 지금 처리 중인 장면 시각
    pub now: f64,
    ev_last: std::collections::HashMap<(u32, &'static str), f64>,
    last_grip: f64,
    prev_grip: f64,
    /// 가장자리 관측으로 만든 후보 물체(크기가 보인 만큼만이라 합치기 크기 판정이 다름). 저장하지 않음
    edge_born: std::collections::HashSet<u32>,
}

/// 일부만 보인 관측(화면 가장자리)의 보인 크기가 기억 크기와 맞나: 보인 변 하나가 기억 변 하나와 맞고(±25 % + 5 mm),
/// 다른 변은 남은 기억 변보다 크지 않음(가려진 쪽은 짧게 보임)
pub fn partial_size_ok(mem: &[f64; 3], len: f64, wid: f64) -> bool {
    let fit = |a: f64, b: f64| (a - b).abs() <= 0.25 * a.max(b) + 0.005;
    let le = |a: f64, b: f64| a <= 1.25 * b + 0.005;
    (fit(len, mem[0]) && le(wid, mem[1])) || (fit(wid, mem[1]) && le(len, mem[0])) || (fit(len, mem[1]) && le(wid, mem[0])) || (fit(wid, mem[0]) && le(len, mem[1]))
}

impl Memory {
    /// 옮겨진(또는 30 초 넘게 못 본) 굳은 물체 o 의 이름(확신 ≥ 0.5)이 이 관측의 글 검출 이름과 같고 크기가 맞는가.
    /// 짝을 정하지는 않음: 새 잠정 물체(후보)를 만들 근거만 — 확정은 사진 벡터(PE · DINOv3)가 온 뒤 merge_pass 에서
    fn name_candidate(&self, o: &Object, ob: &Obs) -> bool {
        let may_move = o.state == State::Moved || self.now - o.last_seen > 30.0;
        let size = if ob.partial {
            partial_size_ok(&o.size, ob.len, ob.wid)
        } else {
            (o.size[0] - ob.len).abs() < 0.35 * o.size[0].max(ob.len) + 0.01 && (o.size[1] - ob.wid).abs() < 0.35 * o.size[1].max(ob.wid) + 0.01
        };
        may_move && o.confirmed && o.name_p >= 0.5 && ob.label.as_deref().is_some_and(|l| query::same_word(l, &o.name)) && size
    }

    pub fn new(robot: kin::Robot, p: Params) -> Memory {
        Memory { p, objects: vec![], next_id: 1, events: vec![], dirty: false, robot, now: 0.0, ev_last: Default::default(), last_grip: 0.0, prev_grip: 0.0, edge_born: Default::default() }
    }

    fn ev(&mut self, t: f64, i: usize, ev: &'static str, note: Option<String>) {
        let o = &self.objects[i];
        // 같은 물체 · 같은 사건은 10 초에 한 번만 기록(가림 깜빡임 등)
        let k = (o.id, ev);
        if self.ev_last.get(&k).is_some_and(|&t0| t - t0 < 10.0) {
            return;
        }
        self.ev_last.insert(k, t);
        let c = o.conf_now(t, &self.p);
        self.events.push(Event { t, id: o.id, ev, name: o.display_name(), x: o.pos[0], y: o.pos[1], yaw: o.yaw, conf: c, note });
    }

    /// 관측 하나와 물체 하나의 짝 점수(클수록 좋음), 짝이 될 수 없으면 None. 두 번째 값: 자리가 다른 짝(옮겨짐)
    fn pair_score(&self, o: &Object, ob: &Obs) -> Option<(f32, bool)> {
        let d = ((o.pos[0] - ob.ctr[0]).powi(2) + (o.pos[1] - ob.ctr[1]).powi(2)).sqrt();
        let look = o.look_sim(&ob.emb);
        let col = hist_sim(&o.color, &ob.color);
        let size_ok = ob.partial || {
            let (dl, dw) = ((o.size[0] - ob.len).abs(), (o.size[1] - ob.wid).abs());
            dl < 0.35 * o.size[0].max(ob.len) + 0.01 && dw < 0.35 * o.size[1].max(ob.wid) + 0.01
        };
        let near = self.p.near_m.max(0.4 * o.size[0].min(0.15));
        let may_move = o.state == State::Moved || self.now - o.last_seen > 30.0;
        // 사진 벡터 없는 관측(벡터는 따로 비동기로 계산): 같은 자리 · 색 · 크기로만
        // 옮겨진 물체는 같은 자리라도 바로 짝짓지 않음(그 자리의 닮은 다른 물체 — 7 차 실팔: 흰 종이 → 지우개): 새 잠정 물체로 두고
        // 사진 벡터가 온 뒤 merge_pass 가 개체 특징 · 이름으로 확인
        if ob.emb.is_empty() {
            if d < near && col > 0.3 && size_ok && o.state != State::Moved {
                return Some((2.0 + 0.5 * col - (d / near) as f32, false));
            }
            return None;
        }
        if d < near && look >= self.p.local_cos && col > 0.25 {
            let s = 2.0 + look + 0.5 * col - (d / near) as f32;
            return Some((s, false));
        }
        // 자리가 다름: 옮겨졌다고 볼 근거(그 자리에서 없음 확인 · 놓음 · 30 초 넘게 못 봄)가 있고
        // 생김새(평균 벡터) · 색 · 크기가 모두 맞아야 같은 물체(옮겨짐). 대표 사진 최대값은 다른 물체와도 잘 맞아 쓰지 않음
        // 생김새: PE(종류 · 이름 쪽) 평균 코사인 ≥ reid_cos, 그리고 DINOv3(개체 쪽)가 있으면 ≥ 0.55 — 또는 DINOv3 가 아주 닮음(≥ 0.8) 이고 PE ≥ 0.78
        let pe = cos(&o.emb, &ob.emb);
        let dn = o.dino_sim(&ob.dino);
        let looks = (pe >= self.p.reid_cos && dn.is_none_or(|d| d >= 0.55)) || (dn.is_some_and(|d| d >= 0.8) && pe >= 0.78);
        if may_move && looks && col >= 0.5 && size_ok && o.confirmed && !ob.partial {
            let s = look + 0.5 * col - (d as f32).min(0.5);
            return Some((s, true));
        }
        None
    }

    /// 장면 하나를 기억에 넣는다. `recheck_look` 은 화면 안에 있어야 하는데 짝이 없는 물체를 그 자리 사진으로 다시 보고
    /// 사진 벡터 코사인을 돌려준다(검출기가 놓친 경우를 안 보임으로 세지 않기 위해, 장면마다 몇 개만)
    /// `recheck_color` 은 화면 안에 있어야 하는데 짝이 없는 물체 자리의 색 분포(RGB 4×4×4)를 돌려준다(검출기가 놓친 경우를 안 보임으로 세지 않기 위해)
    pub fn observe(&mut self, f: &Frame, recheck_color: &mut dyn FnMut(&[usize; 4]) -> Option<Vec<f32>>) -> FrameReport {
        let t = f.t;
        self.now = t;
        let mut rep = FrameReport { matched: vec![None; f.obs.len()], ..Default::default() };
        // 1) 짝짓기: 모든 (관측, 물체) 점수 → 큰 것부터 하나씩
        let mut pairs: Vec<(f32, usize, usize, bool)> = Vec::new();
        for (j, ob) in f.obs.iter().enumerate() {
            for (i, o) in self.objects.iter().enumerate() {
                if let Some((s, moved)) = self.pair_score(o, ob) {
                    pairs.push((s, j, i, moved));
                }
            }
        }
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut used_o = vec![false; self.objects.len()];
        for &(_, j, i, moved) in &pairs {
            if rep.matched[j].is_some() || used_o[i] || (moved && f.hold()) {
                continue;
            }
            // 옮겨짐 짝은 옛 자리 근처에 다른 관측이 같은 물체로 짝지어질 수 있으면 미룬다 — 큰 점수 순이라 이미 처리됨
            used_o[i] = true;
            rep.matched[j] = Some(self.objects[i].id);
            self.update(i, &f.obs[j], f, moved);
        }
        // 2) 짝 없는 관측 → 새 물체(잠정)
        for (j, ob) in f.obs.iter().enumerate() {
            if rep.matched[j].is_some() || f.hold() {
                continue;
            }
            // 가장자리에 걸친 관측은 보통 새 물체로 만들지 않음(조각). 글 검출 이름 · 크기가 옮겨진 물체와 맞을 때만 후보로 만듦
            let edge = ob.partial;
            if edge && !self.objects.iter().any(|o| self.name_candidate(o, ob)) {
                continue;
            }
            // 이미 있는 물체 발자국(돌린 직사각형 + 1 cm) 안이면 같은 물체의 다른 모습 · 조각으로 보고 새로 만들지 않음
            if self.objects.iter().any(|o| {
                let (dx, dy) = (ob.ctr[0] - o.pos[0], ob.ctr[1] - o.pos[1]);
                let (c, s) = (o.yaw.cos(), o.yaw.sin());
                let (a, b) = ((c * dx + s * dy).abs(), (-s * dx + c * dy).abs());
                o.state != State::Moved && a < o.size[0] / 2.0 + 0.01 && b < o.size[1] / 2.0 + 0.01
            }) {
                continue;
            }
            let id = self.next_id;
            self.next_id += 1;
            let mut o = Object {
                id,
                name: String::new(),
                name_p: 0.0,
                name_votes: Default::default(),
                label: None,
                state: State::Seen,
                confirmed: false,
                pos: ob.ctr,
                yaw: ob.yaw,
                size: [ob.len, ob.wid, 0.015],
                first_seen: t,
                last_seen: t,
                last_pose: t,
                n_obs: 0,
                conf: 0.3,
                misses: 0,
                last_miss: 0.0,
                color: ob.color.clone(),
                visits: vec![],
                best_view: None,
                rays: vec![],
                shape: ob.hull.clone(),
                grasps3: vec![],
                shape_q: ob.off_center,
                mesh: None,
                views: 1,
                last_cam: f.cam.p,
                spread: 0.0,
                emb: ob.emb.clone(),
                dino: ob.dino.clone(),
                exemplars: if ob.emb.is_empty() { vec![] } else { vec![ob.emb.clone()] },
            };
            o.visits.push(Visit { t0: t, t1: t, x: ob.ctr[0], y: ob.ctr[1], yaw: ob.yaw, n: 1 });
            o.n_obs = 1;
            o.best_view = (!edge).then_some((f.joints, ob.off_center));
            o.rays.push(ob.ray);
            self.objects.push(o);
            if edge {
                self.edge_born.insert(id);
            }
            used_o.push(true);
            rep.matched[j] = Some(id);
            rep.new_ids.push(id);
        }
        // 3) 짝 없는 굳은 물체: 화면 안 · 안 가려짐이면 안 보임 증거
        let cam_h = f.cam.p[2] - kin::DESK_Z;
        let mut rechecks = 0;
        for i in 0..self.objects.len() {
            if used_o[i] || !self.objects[i].confirmed || cam_h < 0.06 || f.hold() {
                continue;
            }
            let o = &self.objects[i];
            if o.state == State::Held || o.state == State::Moved {
                continue;
            }
            // 발자국 네 모서리 + 중심이 모두 화면 안(가장자리 25 px 여유)이어야 "보였어야 함"
            let (c, s) = (o.yaw.cos(), o.yaw.sin());
            let (hl, hw) = (o.size[0] / 2.0, o.size[1] / 2.0);
            let pts = [[0.0, 0.0], [hl, hw], [hl, -hw], [-hl, hw], [-hl, -hw]];
            let mut uv = Vec::with_capacity(5);
            let mut inside = true;
            for p in pts {
                let w = [o.pos[0] + c * p[0] - s * p[1], o.pos[1] + s * p[0] + c * p[1], o.pos[2]];
                match f.intr.project(&f.cam, w) {
                    Some((u, v, z)) if u > 25.0 && v > 25.0 && u < f.intr.w as f64 - 25.0 && v < f.intr.h as f64 - 25.0 && z < 0.7 => {
                        uv.push((u, v))
                    }
                    _ => inside = false,
                }
            }
            if !inside || uv.iter().any(|&(u, v)| (f.excluded)(u, v)) {
                continue;
            }
            let (u0, v0) = uv[0];
            // 가림: 중심 화소가 다른 물체 마스크 안 → 그 물체가 위에 있다고 봄(깊이 없이: 덮은 것이 짝지은 다른 물체 또는 새 물체)
            if let Some(j) = (f.covered)(u0, v0) {
                let by_id = rep.matched.get(j).copied().flatten();
                if by_id != Some(o.id) {
                    let id = o.id;
                    if self.objects[i].state != State::Occluded {
                        self.objects[i].state = State::Occluded;
                        self.dirty = true;
                        let by = by_id.map(|k| format!("가린 것 O{k}"));
                        self.ev(t, i, "occluded", by);
                    }
                    rep.occluded.push(id);
                    continue;
                }
            }
            // 사진으로 다시 보기(검출기가 놓쳤을 수 있음): 장면마다 2 개까지
            let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, 0f64, 0f64);
            for &(u, v) in &uv {
                x0 = x0.min(u);
                y0 = y0.min(v);
                x1 = x1.max(u);
                y1 = y1.max(v);
            }
            let bb = [x0.max(0.0) as usize, y0.max(0.0) as usize, (x1 as usize).min(f.intr.w), (y1 as usize).min(f.intr.h)];
            if rechecks < 2 {
                rechecks += 1;
                rep.recheck.push((o.id, bb));
                if let Some(c) = recheck_color(&bb) {
                    if hist_sim(&self.objects[i].color, &c) >= 0.65 {
                        // 거기 있음: 본 것으로(자리는 그대로)
                        let o = &mut self.objects[i];
                        o.last_seen = t;
                        o.misses = 0;
                        o.state = State::Seen;
                        o.conf = (o.conf + 0.1 * (1.0 - o.conf)).min(1.0);
                        self.dirty = true;
                        continue;
                    }
                }
            } else {
                continue; // 다시 보지 못한 것은 이번 장면에서 증거로 쓰지 않음
            }
            // 안 보임 증거(0.3 s 에 한 번까지)
            let o = &mut self.objects[i];
            if t - o.last_miss < 0.3 {
                continue;
            }
            o.last_miss = t;
            o.misses += 1;
            o.conf *= 0.75;
            rep.negative.push(o.id);
            self.dirty = true;
            if o.misses >= self.p.miss_to_moved {
                o.state = State::Moved;
                if let Some(v) = o.visits.last_mut() {
                    v.t1 = v.t1.max(o.last_seen);
                }
                self.ev(t, i, "moved", Some("그 자리를 봤는데 없음".into()));
            }
        }
        // 4) 쥠: 집게가 닫혔고 집게 끝이 책상 가까이(6 cm 안)일 때, 두 턱 사이 띠(고정 턱 끝에서 닫는 축으로 벌림 폭까지,
        //    옆으로 물체 짧은 변 절반 + 1 cm) 안에 중심이 있는 굳은 물체 중 띠 가운데에 가장 가까운 것 — 집게 끝 근처 아무 물체가 아니라
        let closing = self.last_grip >= 0.45 && f.grip < 0.45; // 열려 있던 집게가 지금 닫힘(쉬는 자세의 닫힌 집게는 쥠이 아님)
        self.prev_grip = self.last_grip;
        self.last_grip = f.grip;
        if f.grip < 0.45 {
            if closing && !self.objects.iter().any(|o| o.state == State::Held) && f.tcp[2] - kin::DESK_Z < 0.06 {
                // 닫기 직전 벌림(지난 장면의 집게 값)만큼의 띠: 위에서 본 2D
                let open = (0.012 + 0.078 * self.prev_grip.clamp(0.0, 1.0)).max(0.02);
                let ax = { let n = (f.jaw_axis[0].powi(2) + f.jaw_axis[1].powi(2)).sqrt().max(1e-6); [f.jaw_axis[0] / n, f.jaw_axis[1] / n] };
                let best = (0..self.objects.len())
                    .filter(|&i| self.objects[i].confirmed && self.objects[i].state != State::Moved)
                    .filter_map(|i| {
                        let o = &self.objects[i];
                        let d = [o.pos[0] - f.tcp[0], o.pos[1] - f.tcp[1]];
                        let along = d[0] * ax[0] + d[1] * ax[1];
                        let side = (d[0] * ax[1] - d[1] * ax[0]).abs();
                        let ok = along > -0.01 && along < open + 0.01 && side < o.size[1] / 2.0 + 0.01;
                        ok.then_some((i, (along - open / 2.0).abs() + side))
                    })
                    .min_by(|a, b| a.1.total_cmp(&b.1));
                if let Some((i, _)) = best {
                    self.objects[i].state = State::Held;
                    self.dirty = true;
                    self.ev(t, i, "held", None);
                }
            }
        } else {
            for i in 0..self.objects.len() {
                if self.objects[i].state == State::Held {
                    // 놓음: 어디에 놓였는지는 다음에 볼 때 정함
                    self.objects[i].state = State::Moved;
                    self.objects[i].misses = self.p.miss_to_moved;
                    self.dirty = true;
                    self.ev(t, i, "released", None);
                }
            }
        }
        // 5) 잠정 물체 정리: 오래 안 보이면 지움(굳은 물체는 지우지 않음)
        let ttl = self.p.tentative_ttl_s;
        self.objects.retain(|o| o.confirmed || t - o.last_seen < ttl);
        if !self.edge_born.is_empty() {
            let live: std::collections::HashSet<u32> = self.objects.iter().map(|o| o.id).collect();
            self.edge_born.retain(|id| live.contains(id));
        }
        rep
    }

    /// 짝지은 관측으로 물체 갱신
    fn update(&mut self, i: usize, ob: &Obs, f: &Frame, moved: bool) {
        let t = f.t;
        let p = self.p.clone();
        let was = self.objects[i].state;
        if was == State::Held {
            // 들어 올린 뒤(집게 끝이 책상 8 cm 위)에도 제자리에 그대로 보이면 쥔 것이 아니었음
            if !moved && f.tcp[2] - kin::DESK_Z > 0.08 && !ob.partial {
                self.objects[i].state = State::Seen;
                self.objects[i].last_seen = t;
                self.dirty = true;
                self.ev(t, i, "not_held", Some("들어 올린 뒤에도 제자리에 보임".into()));
            }
            return; // 쥔 동안은 자리를 고치지 않음(놓으면 다시 찾음)
        }
        let o = &mut self.objects[i];
        o.n_obs += 1;
        o.last_seen = t;
        o.misses = 0;
        o.conf = (o.conf + 0.25 * (1.0 - o.conf) + 0.05).min(1.0);
        o.state = State::Seen;
        // 사진 벡터: 평균(이동 평균) + 대표 사진(가장 닮은 것과 코사인 0.95 미만이면 더함, 8 장까지 — 넘치면 서로 가장 닮은 것을 뺌)
        if !ob.emb.is_empty() && o.emb.len() == ob.emb.len() {
            for (a, b) in o.emb.iter_mut().zip(&ob.emb) {
                *a = 0.9 * *a + 0.1 * b;
            }
            let n = o.emb.iter().map(|x| x * x).sum::<f32>().sqrt();
            o.emb.iter_mut().for_each(|x| *x /= n);
        }
        let mx = o.exemplars.iter().map(|x| cos(x, &ob.emb)).fold(0.0, f32::max);
        if !ob.emb.is_empty() && mx < 0.95 {
            o.exemplars.push(ob.emb.clone());
            if o.exemplars.len() > 8 {
                let mut worst = (0, -1.0f32);
                for a in 0..o.exemplars.len() {
                    let s = (0..o.exemplars.len()).filter(|&b| b != a).map(|b| cos(&o.exemplars[a], &o.exemplars[b])).fold(0.0, f32::max);
                    if s > worst.1 {
                        worst = (a, s);
                    }
                }
                o.exemplars.remove(worst.0);
            }
        }
        if !ob.dino.is_empty() {
            if o.dino.len() != ob.dino.len() {
                o.dino = ob.dino.clone();
            } else {
                for (a, b) in o.dino.iter_mut().zip(&ob.dino) {
                    *a = 0.9 * *a + 0.1 * b;
                }
                let n = o.dino.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
                o.dino.iter_mut().for_each(|x| *x /= n);
            }
        }
        for (a, b) in o.color.iter_mut().zip(&ob.color) {
            *a = 0.9 * *a + 0.1 * b;
        }
        // 높이: 서로 다른 방향에서 본 마스크 중심 광선들의 가장 가까운 점(옮겨졌으면 처음부터)
        if moved {
            o.rays.clear();
        }
        o.rays.push(ob.ray);
        if o.rays.len() > 24 {
            o.rays.remove(0);
        }
        // 높이는 물체 점(단안 깊이)에서 pam 이 채움. 광선 삼각측량은 자세 · 마스크 흔들림에 약해 쓰지 않음
        // 자리 · 자세: 일부만 보인 관측은 처음 자리 외엔 쓰지 않음
        let gain = if moved { 1.0 } else if o.n_obs < 5 { 0.5 } else { 0.25 };
        // 시간 맞춤 진단: 같은 방문 안에서 관측 중심이 흩어진 정도(정지 물체면 자세 오차)
        if !ob.partial && !f.hold() && !moved {
            let d = ((o.pos[0] - ob.ctr[0]).powi(2) + (o.pos[1] - ob.ctr[1]).powi(2)).sqrt();
            o.spread = 0.95 * o.spread + 0.05 * d * d;
        }
        if (!ob.partial || moved) && !f.hold() {
            let jump = ((o.pos[0] - ob.ctr[0]).powi(2) + (o.pos[1] - ob.ctr[1]).powi(2)).sqrt();
            o.pos[0] += gain * (ob.ctr[0] - o.pos[0]);
            o.pos[1] += gain * (ob.ctr[1] - o.pos[1]);
            o.pos[2] = kin::DESK_Z + o.size[2] / 2.0;
            o.yaw = wrap_yaw(o.yaw + gain * ang_diff(ob.yaw, o.yaw));
            if !ob.partial {
                o.size[0] += gain * (ob.len - o.size[0]);
                o.size[1] += gain * (ob.wid - o.size[1]);
            }
            o.last_pose = t;
            // 방문 기록: 지금 방문 자리에서 3 cm 안이면 이어 붙이고, 아니면 새 방문
            let new_visit = match o.visits.last() {
                Some(v) => ((v.x - o.pos[0]).powi(2) + (v.y - o.pos[1]).powi(2)).sqrt() > 0.03 || moved,
                None => true,
            };
            if new_visit {
                o.visits.push(Visit { t0: t, t1: t, x: o.pos[0], y: o.pos[1], yaw: o.yaw, n: 1 });
                if o.visits.len() > 2000 {
                    o.visits.remove(0);
                }
            } else if let Some(v) = o.visits.last_mut() {
                v.t1 = t;
                v.n += 1;
                let k = 1.0 / v.n as f64;
                v.x += k * (o.pos[0] - v.x);
                v.y += k * (o.pos[1] - v.y);
                v.yaw = o.yaw;
            }
            let _ = jump;
        } else if let Some(v) = o.visits.last_mut() {
            v.t1 = t;
        }
        // 외곽선: 화면 가운데에서 본 온전한 관측(옮겨졌으면 새로)
        if !ob.partial && !f.hold() && ob.hull.len() >= 3 && (moved || ob.off_center <= o.shape_q + 0.05 || t - o.last_pose < 1e-9 && o.shape.is_empty()) {
            o.shape = ob.hull.clone();
            o.shape_q = ob.off_center;
        }
        // 옮겨졌으면 옛 자리에서 잡은 보는 자세는 버림(view_pose 가 새 자리로 IK). 일부만 보인 관측은 새 보는 자세가 되지 않음
        if moved {
            o.best_view = None;
        }
        if o.best_view.as_ref().is_none_or(|b| ob.off_center < b.1 || t - o.last_pose > 600.0) && !ob.partial {
            o.best_view = Some((f.joints, ob.off_center));
        }
        if kin::norm(kin::sub(f.cam.p, o.last_cam)) > 0.02 {
            o.views += 1;
            o.last_cam = f.cam.p;
        }
        let confirmed_now = !o.confirmed && o.n_obs >= p.confirm_obs && o.views >= 2;
        if confirmed_now {
            o.confirmed = true;
        }
        self.dirty = true;
        if confirmed_now {
            self.ev(t, i, "new", None);
        } else if self.objects[i].confirmed && (moved || was == State::Moved) {
            self.ev(t, i, "moved_here", Some(if moved { "생김새로 다시 찾음".into() } else { "옮겨진 뒤 다시 봄".into() }));
        } else if was == State::Occluded {
            self.ev(t, i, "visible_again", None);
        }
    }

    /// 옮겨진 물체 A 가 나중에 처음 보인 B 자리로 갔나(합치기): 맞으면 개체 특징(DINOv3) 닮음(없으면 1)
    /// - 한 번도 함께 보인 적 없음(A 를 마지막으로 본 뒤 B 가 처음 보임), 생김새 PE ≥ reid_cos, 크기 맞음
    /// - 이름이 둘 다 확실한데 다르면 다른 물체. 10 cm 넘는 이동은 개체 특징이 꼭 있어야 함(비동기라 오기 전엔 보류)
    /// - 가장자리 후보(edge_born): 굳지 않아도(보는 자세에서 멈춰 있으면 시점이 하나) 3 번 넘게 보였고 이름이 같고,
    ///   보인 변이 기억 변과 맞고, 개체 특징 ≥ 0.6. 색은 보지 않음(어두운 방 · 일부만 보인 자르기에서 색 분포가 크게 달라짐)
    fn moved_here(&self, oa: &Object, ob: &Object) -> Option<f32> {
        let d = ((oa.pos[0] - ob.pos[0]).powi(2) + (oa.pos[1] - ob.pos[1]).powi(2)).sqrt();
        let size_ok = (oa.size[0] - ob.size[0]).abs() < 0.35 * oa.size[0].max(ob.size[0]) + 0.01
            && (oa.size[1] - ob.size[1]).abs() < 0.35 * oa.size[1].max(ob.size[1]) + 0.01;
        let col = hist_sim(&oa.color, &ob.color);
        let dn = oa.dino_sim(&ob.dino);
        let named = |o: &Object| o.name_p >= 0.5 && !o.name.is_empty();
        let names_ok = !(named(oa) && named(ob)) || query::same_word(&oa.name, &ob.name);
        let edge = self.edge_born.contains(&ob.id);
        let ok = if edge {
            oa.confirmed && ob.n_obs >= 3 && named(oa) && named(ob) && names_ok && partial_size_ok(&oa.size, ob.size[0], ob.size[1]) && dn.is_some_and(|x| x >= 0.6)
        } else {
            let dn_ok = if d > 0.10 { dn.is_some_and(|x| x >= 0.55) } else { dn.is_none_or(|x| x >= 0.55) };
            oa.confirmed && ob.confirmed && dn_ok && col >= 0.5 && size_ok && names_ok
        };
        (ok && ob.first_seen > oa.last_seen && cos(&oa.emb, &ob.emb) >= self.p.reid_cos).then(|| dn.unwrap_or(1.0))
    }

    /// 중복 합치기(주기적으로): 같은 물체가 두 번호로 남은 것을 오래된 번호 하나로.
    /// - 같은 자리(짧은 변 절반 + 1 cm 안) · 생김새 코사인 ≥ local_cos + 0.1
    /// - 옮겨짐 물체 A 와 그 뒤 새로 생긴 B: 생김새 ≥ reid_cos · 크기 맞음 → B 가 A 의 새 자리(옛 자리는 A 의 방문 기록에만)
    pub fn merge_pass(&mut self, t: f64) -> usize {
        let mut merged = 0;
        loop {
            let mut pair = None;
            'outer: for a in 0..self.objects.len() {
                for b in 0..self.objects.len() {
                    if a == b {
                        continue;
                    }
                    let (oa, ob) = (&self.objects[a], &self.objects[b]);
                    if !ob.confirmed && !oa.confirmed {
                        continue;
                    }
                    if oa.first_seen > ob.first_seen || (oa.first_seen == ob.first_seen && oa.id > ob.id) {
                        continue; // a 가 더 오래된 쪽
                    }
                    let d = ((oa.pos[0] - ob.pos[0]).powi(2) + (oa.pos[1] - ob.pos[1]).powi(2)).sqrt();
                    let size_ok = (oa.size[0] - ob.size[0]).abs() < 0.35 * oa.size[0].max(ob.size[0]) + 0.01
                        && (oa.size[1] - ob.size[1]).abs() < 0.35 * oa.size[1].max(ob.size[1]) + 0.01;
                    // 옮겨진 A 의 옛 자리에 나타난 B: 개체 특징(DINOv3 ≥ 0.6) · 이름까지 맞아야 '돌아옴'
                    let back_ok = oa.state != State::Moved || {
                        let named = |o: &Object| o.name_p >= 0.5 && !o.name.is_empty();
                        oa.dino_sim(&ob.dino).is_some_and(|x| x >= 0.6) && ob.n_obs >= 3 && (!(named(oa) && named(ob)) || query::same_word(&oa.name, &ob.name))
                    };
                    let same_place = d < 0.5 * oa.size[1].max(ob.size[1]) + 0.015 && cos(&oa.emb, &ob.emb) >= 0.74 && size_ok && !self.edge_born.contains(&ob.id) && back_ok;
                    let mut moved_here = self.moved_here(oa, ob).is_some();
                    // 가장자리 후보는 맞는 옮겨진 물체가 둘 이상이면(개체 특징 차 0.05 안) 정하지 않음(다음 장면 · 다음 벡터까지 보류)
                    if moved_here && self.edge_born.contains(&ob.id) {
                        let mine = self.moved_here(oa, ob).unwrap_or(0.0);
                        let rival = (0..self.objects.len()).filter(|&k| k != a && k != b).filter_map(|k| self.moved_here(&self.objects[k], ob)).fold(f32::MIN, f32::max);
                        moved_here = mine >= rival + 0.05;
                    }
                    if same_place || moved_here {
                        pair = Some((a, b, moved_here && !same_place));
                        break 'outer;
                    }
                }
            }
            let Some((a, b, moved)) = pair else { break };
            let ob = self.objects.remove(b);
            let edge = self.edge_born.remove(&ob.id);
            let a = if b < a { a - 1 } else { a };
            let oa = &mut self.objects[a];
            if ob.last_seen >= oa.last_seen {
                oa.pos = ob.pos;
                oa.yaw = ob.yaw;
                // 가장자리 후보의 크기는 보인 만큼이라 기억 크기를 둠
                if !edge {
                    oa.size = ob.size;
                }
                oa.state = ob.state;
                oa.last_seen = ob.last_seen;
                oa.last_pose = ob.last_pose;
                oa.misses = ob.misses;
                oa.conf = oa.conf.max(ob.conf);
                // 옮겨진 자리면 옛 자리의 보는 자세는 버림(view_pose 가 새 자리로 IK)
                oa.best_view = if moved { ob.best_view } else { ob.best_view.or(oa.best_view) };
                oa.rays = ob.rays.clone();
            }
            oa.n_obs += ob.n_obs;
            for (k, v) in &ob.name_votes {
                *oa.name_votes.entry(k.clone()).or_insert(0.0) += v;
            }
            oa.views += ob.views;
            oa.confirmed = oa.confirmed || ob.confirmed;
            oa.visits.extend(ob.visits.iter().cloned());
            oa.visits.sort_by(|x, y| x.t0.total_cmp(&y.t0));
            for e in ob.exemplars {
                if oa.exemplars.iter().map(|x| cos(x, &e)).fold(0.0, f32::max) < 0.95 && oa.exemplars.len() < 8 {
                    oa.exemplars.push(e);
                }
            }
            let ida = oa.id;
            self.dirty = true;
            merged += 1;
            self.ev(t, a, if moved { "moved_here" } else { "merged" }, Some(format!("O{} 를 O{ida} 로 합침", ob.id)));
        }
        merged
    }

    /// 비동기로 계산한 사진 벡터(PE) · 개체 특징(DINOv3)을 물체에 넣음(처음이면 그대로, 아니면 이동 평균 + 대표 사진)
    pub fn apply_embedding(&mut self, id: u32, pe: &[f32], dino: &[f32]) {
        let Some(o) = self.objects.iter_mut().find(|o| o.id == id) else { return };
        if !pe.is_empty() {
            if o.emb.len() != pe.len() {
                o.emb = pe.to_vec();
            } else {
                for (a, b) in o.emb.iter_mut().zip(pe) {
                    *a = 0.7 * *a + 0.3 * b;
                }
                let n = o.emb.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
                o.emb.iter_mut().for_each(|x| *x /= n);
            }
            let mx = o.exemplars.iter().map(|x| cos(x, pe)).fold(0.0, f32::max);
            if mx < 0.95 {
                o.exemplars.push(pe.to_vec());
                if o.exemplars.len() > 8 {
                    o.exemplars.remove(0);
                }
            }
        }
        if !dino.is_empty() {
            if o.dino.len() != dino.len() {
                o.dino = dino.to_vec();
            } else {
                for (a, b) in o.dino.iter_mut().zip(dino) {
                    *a = 0.7 * *a + 0.3 * b;
                }
                let n = o.dino.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
                o.dino.iter_mut().for_each(|x| *x /= n);
            }
        }
        self.dirty = true;
    }

    /// 잘못된 짝으로 생긴 자리 기록을 되돌림: t_cut 이후 방문을 지우고 그 전 마지막 자리 · 시각으로, 상태는 옮겨짐(지금 자리 모름),
    /// 보는 자세는 버림. 사건 "reverted"(이유 note)
    pub fn revert_since(&mut self, id: u32, t_cut: f64, t: f64, note: &str) -> bool {
        let miss = self.p.miss_to_moved;
        let Some(i) = self.objects.iter().position(|o| o.id == id) else { return false };
        let o = &mut self.objects[i];
        o.visits.retain(|v| v.t0 < t_cut);
        if let Some(v) = o.visits.last_mut() {
            v.t1 = v.t1.min(t_cut);
            o.pos[0] = v.x;
            o.pos[1] = v.y;
            o.yaw = v.yaw;
            o.last_seen = o.last_seen.min(v.t1);
            o.last_pose = o.last_pose.min(v.t1);
        }
        o.state = State::Moved;
        o.misses = miss;
        o.best_view = None;
        o.rays.clear();
        self.dirty = true;
        self.ev(t, i, "reverted", Some(note.to_string()));
        true
    }

    /// 사람·에이전트가 이름을 붙임
    pub fn set_label(&mut self, id: u32, label: &str, t: f64) -> bool {
        if let Some(i) = self.objects.iter().position(|o| o.id == id) {
            self.objects[i].label = Some(label.to_string());
            self.dirty = true;
            self.ev(t, i, "label", Some(label.to_string()));
            true
        } else {
            false
        }
    }

    /// 확인용 보기 자세: 그 자리를 실제로 잘 본 자세가 있고 그 뒤 자리가 그대로면 그것, 아니면 IK
    pub fn view_pose(&self, o: &Object, at: V3) -> Option<ViewPose> {
        let grip_open = 2280;
        if let Some((j, _)) = o.best_view {
            let near = ((at[0] - o.pos[0]).powi(2) + (at[1] - o.pos[1]).powi(2)).sqrt() < 0.02;
            if near {
                let cam = self.robot.camera(&[j[0], j[1], j[2], j[3], j[4], 0.0]);
                let t = kin::rad_to_ticks(&j);
                return Some(ViewPose { joints_rad: j, ticks: [t[0], t[1], t[2], t[3], t[4], grip_open], cam_pos: cam.p, source: "seen_from".into() });
            }
        }
        let seed = o.best_view.map(|b| b.0).unwrap_or([0.0, -0.1, 0.3, 1.2, 0.0]);
        let s = self.robot.view_ik(at, &seed)?;
        if s.pos_err_m > 0.02 {
            return None;
        }
        let t = kin::rad_to_ticks(&s.joints);
        Some(ViewPose { joints_rad: s.joints, ticks: [t[0], t[1], t[2], t[3], t[4], grip_open], cam_pos: s.cam_pos, source: "ik".into() })
    }
}
