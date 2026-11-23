//! SLAM 으로 지도 자세 정하기: 원본 ondevice 의 위치 루프(`slam` 크레이트 — 광류/특징 위치 추적 → 키프레임 → 루프 클로저 →
//! 그래프 최적화 → 장면 스트림)를 그대로 돌리고, 입력만 손목 C270 RGB + DA3 미터 깊이로 바꾼다(`io::ChannelSource`).
//! 장면 스트림의 자세(OpenCV 카메라 → SLAM 세계)를 첫 장면의 FK 자세로 로봇 받침 좌표에 맞춰 지도에 넣는다.
//! 그래프 블록(노드가 움직임)은 노드 자세를 갱신하고, 루프 클로저 · 지도 보정이 크면 다시 쌓기가 필요하다고 알린다.

use crate::fkslam::{Pose, from_optical, optical};
use std::collections::{HashMap, VecDeque};

/// 넣은 장면(스트림 결과가 돌아오면 지도에 넣을 재료)
pub struct Pending {
    pub t: f64,
    pub rgb: Vec<u8>,
    pub w: usize,
    pub h: usize,
    pub z: Vec<f32>,
    pub conf: Vec<f32>,
    pub intr: kin::Intr,
    pub q: [f64; 6],
    /// FK 카메라 자세(로봇 받침 좌표, MuJoCo 틀)
    pub fk: kin::Pose,
    /// 깊이 배율을 믿을 수 있음(FK 기선 배율이나 책상 맞춤이 됨)
    pub depth_ok: bool,
}

/// 보류한 장면: 기준 노드와 그 노드 기준 상대 자세(그래프가 고쳐지면 다시 계산해 확신이 생기면 넣음)
struct Held {
    p: Pending,
    anchor: u32,
    rel: Pose,
    twc: Pose,
}

/// 스트림에서 나온 지도에 넣을 장면: SLAM 자세(로봇 받침 좌표)
pub struct Placed {
    pub p: Pending,
    pub cam: kin::Pose,
    /// FK 와의 차(mm, °)
    pub d_mm: f64,
    pub d_deg: f64,
}

pub struct SlamRun {
    tx: Option<std::sync::mpsc::Sender<slam::Frame>>,
    rx: slam::stream::Receiver,
    _th: std::thread::JoinHandle<i32>,
    pending: VecDeque<Pending>,
    /// 로봇 받침 ← SLAM 세계(첫 장면의 FK 로)
    align: Option<Pose>,
    /// 그래프 노드(OpenCV 카메라 → SLAM 세계)
    pub nodes: HashMap<u32, [f64; 12]>,
    /// 지금까지: 보낸 장면 · 받은 장면 · 놓침 · 지도 보정 · 새 지도 · 그래프 블록
    pub n_in: u64,
    pub n_out: u64,
    pub n_lost: u64,
    pub n_corrected: u64,
    /// 받아들인 루프 클로저 · 검증에서 버린 루프 후보
    pub n_loop: u64,
    pub n_loop_rejected: u64,
    pub n_prox: u64,
    pub n_new_map: u64,
    pub n_graph: u64,
    /// 다시 쌓기가 필요함(루프 클로저 · 보정)
    pub rebuild: bool,
    /// 최근 FK ↔ SLAM 차(mm)
    pub diffs: VecDeque<(f64, f64)>,
    /// 카메라 궤적(로봇 받침 좌표, SLAM 자세)
    pub traj: VecDeque<[f64; 3]>,
    held: VecDeque<Held>,
    /// 마지막 장면 자세 확신(SLAM 추적 · SLAM↔FK ≤ 3 mm · 0.5° · 깊이 배율), 넣은 · 보류 · 나중에 넣은 · 버린 수
    pub pose_ok: bool,
    pub n_ok: u64,
    pub n_held: u64,
    pub n_released: u64,
    /// 사진 시각 → 확신 자세가 나온 때까지(ms, 최근 300 장)
    pub lat_ms: VecDeque<f64>,
    /// 보류 이유별 수: 추적 직후 · 임시 위치 · 깊이 배율 · SLAM↔FK
    pub held_why: [u64; 4],
    pub n_dropped: u64,
    since_reset: u64,
}

fn pose12(p: &[f64; 12]) -> Pose {
    let m = nalgebra::Matrix3::new(p[0], p[1], p[2], p[4], p[5], p[6], p[8], p[9], p[10]);
    Pose::from_parts(
        nalgebra::Translation3::new(p[3], p[7], p[11]),
        nalgebra::UnitQuaternion::from_rotation_matrix(&nalgebra::Rotation3::from_matrix_unchecked(m)),
    )
}

impl SlamRun {
    /// 설정: 원본 보드 설정(`slam/rtabmap_pi.ini`, 광류 위치 추적)에 손목 카메라 근거리 깊이 범위만 더함
    pub fn start() -> Result<SlamRun, String> {
        let (tx, rx) = std::sync::mpsc::channel::<slam::Frame>();
        let src = Box::new(slam::io::ChannelSource::new(rx));
        let ini = crate::home("~/pam/slam/rtabmap_pi.ini");
        let mut argv: Vec<String> = ["slam", "--realsense", "--no-boost", "--config", &ini.to_string_lossy(), "--queue", "8", "--Vis/MinDepth", "0.08", "--Vis/MaxDepth", "1.2", "--Rtabmap/DetectionRate", "5"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        // 실험용 덧붙임 인자(PAM_SLAM_ARGS="--Mem/STMSize 3 ...")
        if let Ok(x) = std::env::var("PAM_SLAM_ARGS") {
            argv.extend(x.split_whitespace().map(|s| s.to_string()));
        }
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).thread_name(|i| format!("slam{i}")).build().map_err(|e| e.to_string())?;
        let (srx, th) = slam::app::spawn_source(&argv, src, pool)?;
        Ok(SlamRun {
            tx: Some(tx),
            rx: srx,
            _th: th,
            pending: VecDeque::new(),
            align: None,
            nodes: HashMap::new(),
            n_in: 0,
            n_out: 0,
            n_lost: 0,
            n_corrected: 0,
            n_loop: 0,
            n_loop_rejected: 0,
            n_prox: 0,
            n_new_map: 0,
            n_graph: 0,
            rebuild: false,
            diffs: VecDeque::new(),
            traj: VecDeque::new(),
            held: VecDeque::new(),
            pose_ok: true,
            n_ok: 0,
            n_held: 0,
            n_released: 0,
            lat_ms: VecDeque::new(),
            held_why: [0; 4],
            n_dropped: 0,
            since_reset: 0,
        })
    }

    /// 장면 하나 넣기(RGB + 미터 깊이 + FK 자세). 시각 t 가 장면 열쇠
    pub fn push(&mut self, p: Pending) {
        let (w, h) = (p.w, p.h);
        let mut gray = vec![0u8; w * h];
        let mut dmm = vec![0u16; w * h];
        for i in 0..w * h {
            let (r, g, b) = (p.rgb[i * 3] as u32, p.rgb[i * 3 + 1] as u32, p.rgb[i * 3 + 2] as u32);
            gray[i] = ((b * 3735 + g * 19235 + r * 9798 + (1 << 14)) >> 15) as u8;
            let z = p.z[i];
            if z > 0.05 && z < 60.0 {
                dmm[i] = (z * 1000.0).round() as u16;
            }
        }
        let cam = slam::Camera { fx: p.intr.f, fy: p.intr.fy, cx: p.intr.cx - 0.5, cy: p.intr.cy - 0.5, width: w as u32, height: h as u32, local: slam::io::optical_rotation() };
        let f = slam::Frame {
            id: self.n_in as i64,
            t: p.t,
            gray,
            color: p.rgb.clone(),
            color_is_rgb: true,
            depth_mm: std::sync::Arc::new(dmm),
            depth_raw: std::sync::Arc::new(vec![]),
            depth_per_m: 1000.0,
            cam,
        };
        // 팔 FK 자세 사전(몸체 축): 위치 추적의 예측 시작점 · 놓쳤을 때 이어 가기
        let body = optical(&p.fk) * slam::io::optical_rotation().inverse();
        slam::prior::set(p.t, slam::register::Tf::from_pose(&body));
        if let Some(tx) = &self.tx {
            if tx.send(f).is_ok() {
                self.n_in += 1;
                self.pending.push_back(p);
                while self.pending.len() > 64 {
                    self.pending.pop_front();
                }
            }
        }
    }

    /// 나온 장면들: SLAM 자세(로봇 받침 좌표)를 붙여 돌려줌. 그래프 블록은 노드 갱신(보정이 크면 rebuild 표시)
    pub fn poll(&mut self) -> Vec<Placed> {
        let mut out = vec![];
        while let Some(of) = self.rx.try_recv() {
            if of.reset {
                self.nodes.clear();
                self.align = None;
                self.rebuild = true;
                continue;
            }
            if of.is_graph() {
                self.n_graph += 1;
                let mut moved = 0f64;
                for n in &of.graph {
                    if let Some(old) = self.nodes.get(&n.id) {
                        moved = moved.max(((old[3] - n.t[3]).powi(2) + (old[7] - n.t[7]).powi(2) + (old[11] - n.t[11]).powi(2)).sqrt());
                    }
                    self.nodes.insert(n.id, n.t);
                }
                // 노드가 조금이라도 움직였으면(루프 · 근접 · 사전 최적화) 보류 장면을 다시 봄
                if moved > 0.0005 {
                    self.rebuild = true;
                }
                continue;
            }
            self.n_out += 1;
            if of.flags & slam::stream::NEW_MAP != 0 {
                self.n_new_map += 1;
                self.align = None;
                self.since_reset = 0;
            }
            if of.flags & slam::stream::MAP_CORRECTED != 0 {
                self.n_corrected += 1;
            }
            if of.flags & slam::stream::LOOP != 0 {
                self.n_loop += 1;
            }
            if of.flags & slam::stream::LOOP_REJECTED != 0 {
                self.n_loop_rejected += 1;
            }
            if of.flags & slam::stream::PROXIMITY != 0 {
                self.n_prox += 1;
            }
            // 넣은 장면 찾기(시각)
            let Some(k) = self.pending.iter().position(|p| (p.t - of.t).abs() < 1e-6) else { continue };
            let p = self.pending.remove(k).unwrap();
            if of.flags & slam::stream::LOST != 0 {
                self.n_lost += 1;
                self.since_reset = 0;
                self.pose_ok = false;
                continue;
            }
            self.since_reset += 1;
            let twc = pose12(&of.pose);
            let fk = optical(&p.fk);
            let align = *self.align.get_or_insert_with(|| fk * twc.inverse());
            let world = align * twc;
            let (d_mm, d_deg) = crate::fkslam::diff(&fk, &world);
            self.diffs.push_back((d_mm, d_deg));
            while self.diffs.len() > 300 {
                self.diffs.pop_front();
            }
            let cam = from_optical(&world);
            self.traj.push_back(cam.p);
            while self.traj.len() > 2000 {
                self.traj.pop_front();
            }
            // 자세 확신 게이트: 놓침 · 새 지도 뒤 5 장 넘게 이어 추적, SLAM↔FK ≤ 3 mm · 0.5°, 깊이 배율 믿음, 임시 위치 아님
            let ok = self.since_reset > 5 && d_mm <= gate().0 && d_deg <= gate().1 && p.depth_ok && of.flags & slam::stream::PROVISIONAL == 0;
            self.pose_ok = ok;
            if ok {
                self.n_ok += 1;
                // 사진 시각 → 지도에 넣을 자세가 나온 때(깊이 일꾼 + SLAM 큐 + 위치 루프)
                let lat = (crate::source::now() - p.t) * 1e3;
                if (0.0..10_000.0).contains(&lat) {
                    self.lat_ms.push_back(lat);
                    while self.lat_ms.len() > 300 {
                        self.lat_ms.pop_front();
                    }
                }
                out.push(Placed { p, cam, d_mm, d_deg });
            } else {
                self.n_held += 1;
                // 보류 이유(하나만, 앞에서부터): 추적 직후 · 임시 위치 · 깊이 배율 · SLAM↔FK
                let why = if self.since_reset <= 5 {
                    0
                } else if of.flags & slam::stream::PROVISIONAL != 0 {
                    1
                } else if !p.depth_ok {
                    2
                } else {
                    3
                };
                self.held_why[why] += 1;
                // 기준 노드: 스트림이 준 것(맡긴 장면) 없으면 가장 최근 노드 — 그래프가 고쳐지면 이 노드를 따라 자세를 다시 계산
                let anchor = if of.anchor != 0 && self.nodes.contains_key(&of.anchor) { of.anchor } else { self.nodes.keys().copied().max().unwrap_or(0) };
                let rel = self.nodes.get(&anchor).map(|n| pose12(n).inverse() * twc).unwrap_or(Pose::identity());
                self.held.push_back(Held { p, anchor, rel, twc });
                if self.held.len() > 200 {
                    // 넘치면 가장 겹치는 장면(다른 보류 장면과 카메라 자리 · 방향이 가장 가까운 것)을 뺌 — 공간 · 시점 다양성 유지
                    let pos: Vec<(kin::V3, kin::V3)> = self.held.iter().map(|h| (h.p.fk.p, kin::col(&h.p.fk.r, 2))).collect();
                    let mut worst = (0usize, f64::MAX);
                    for i in 0..pos.len() {
                        let mut nn = f64::MAX;
                        for j in 0..pos.len() {
                            if i != j {
                                let d = kin::norm(kin::sub(pos[i].0, pos[j].0)) + 0.05 * kin::norm(kin::sub(pos[i].1, pos[j].1));
                                nn = nn.min(d);
                            }
                        }
                        if nn < worst.1 {
                            worst = (i, nn);
                        }
                    }
                    self.held.remove(worst.0);
                    self.n_dropped += 1;
                }
            }
        }
        // 그래프가 고쳐졌으면 보류한 장면을 고친 노드 자세로 다시 계산해 확신이 생긴 것을 넣음
        if self.rebuild && !self.held.is_empty() {
            if let Some(align) = self.align {
                let mut keep = VecDeque::new();
                for hd in std::mem::take(&mut self.held) {
                    let twc = match self.nodes.get(&hd.anchor) {
                        Some(n) if hd.anchor != 0 => pose12(n) * hd.rel,
                        _ => hd.twc,
                    };
                    let fk = optical(&hd.p.fk);
                    let world = align * twc;
                    let (d_mm, d_deg) = crate::fkslam::diff(&fk, &world);
                    if d_mm <= gate().0 && d_deg <= gate().1 && hd.p.depth_ok {
                        self.n_released += 1;
                        out.push(Placed { cam: from_optical(&world), p: hd.p, d_mm, d_deg });
                    } else {
                        keep.push_back(hd);
                    }
                }
                self.held = keep;
            }
            self.rebuild = false;
        }
        out
    }

    /// 측정(JSON)
    pub fn json(&self) -> serde_json::Value {
        let mut a: Vec<f64> = self.diffs.iter().map(|d| d.0).collect();
        let mut b: Vec<f64> = self.diffs.iter().map(|d| d.1).collect();
        a.sort_by(|x, y| x.total_cmp(y));
        b.sort_by(|x, y| x.total_cmp(y));
        let m = |v: &Vec<f64>| if v.is_empty() { f64::NAN } else { v[v.len() / 2] };
        let mut l: Vec<f64> = self.lat_ms.iter().copied().collect();
        l.sort_by(|x, y| x.total_cmp(y));
        let q = |v: &Vec<f64>, f: f64| if v.is_empty() { f64::NAN } else { v[((v.len() - 1) as f64 * f) as usize] };
        serde_json::json!({"in": self.n_in, "out": self.n_out, "lost": self.n_lost, "corrected": self.n_corrected, "loops": self.n_loop, "loops_rejected": self.n_loop_rejected, "proximity": self.n_prox, "new_map": self.n_new_map,
            "graph_blocks": self.n_graph, "nodes": self.nodes.len(), "pose_ok": self.pose_ok, "frames_ok": self.n_ok, "frames_held": self.n_held, "held_now": self.held.len(), "released": self.n_released, "dropped": self.n_dropped, "fk_vs_slam_mm_p50": m(&a), "fk_vs_slam_deg_p50": m(&b), "frame_to_pose_ms_p50": q(&l, 0.5), "frame_to_pose_ms_p95": q(&l, 0.95), "held_why": {"tracking": self.held_why[0], "provisional": self.held_why[1], "depth": self.held_why[2], "pose": self.held_why[3]}})
    }
}

impl SlamRun {
    /// 뷰어용(view.json `slam`): 카메라 궤적(로봇 받침 좌표, 최대 600 점) · 그래프 노드 · 측정
    pub fn view_json(&self) -> serde_json::Value {
        let step = (self.traj.len() / 600).max(1);
        let traj: Vec<[f64; 3]> = self.traj.iter().step_by(step).map(|p| p.map(|x| (x * 1000.0).round() / 1000.0)).collect();
        let nodes: Vec<[f64; 3]> = match &self.align {
            Some(a) => self
                .nodes
                .values()
                .map(|t| {
                    let p = a * pose12(t);
                    [p.translation.x, p.translation.y, p.translation.z].map(|x| (x * 1000.0).round() / 1000.0)
                })
                .collect(),
            None => vec![],
        };
        let mut j = self.json();
        j["traj"] = serde_json::json!(traj);
        j["node_pos"] = serde_json::json!(nodes);
        j
    }
}

/// 자세 확신 문턱: SLAM 과 FK 가 이만큼 안에서 맞아야 확실(PAM_GATE_MM · PAM_GATE_DEG, 기본 6 mm · 1°)
fn gate() -> (f64, f64) {
    let m = std::env::var("PAM_GATE_MM").ok().and_then(|s| s.parse().ok()).unwrap_or(6.0);
    let d = std::env::var("PAM_GATE_DEG").ok().and_then(|s| s.parse().ok()).unwrap_or(1.0);
    (m, d)
}
