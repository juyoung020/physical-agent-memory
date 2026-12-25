//! 장면 스트림 쓰기(형식: 이 파일의 [`Reader`]). 쓰기는 따로 스레드가 맡아 위치 추적이 memmap 을 기다리지 않는다.
//! 원본: RTAB-Map 연결 프로그램(C++) stream_writer.cpp. 바이트까지 같게 쓴다(리틀 엔디언).
use std::collections::VecDeque;
use std::io::Write;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

/// 점 지도가 받는 면: 깊이 영상 5×5 창의 가로 · 세로 차(±2 화소)로 낸 법선과 시선(카메라 → 점)의 |cos| 이 이 이상.
/// 비스듬히 본 면은 깊이가 두껍게 퍼져 뺀다. ondevice 점 지도와 pam-arm quality 진짜 표면이 이 한 규칙을 쓴다
pub const FACING_MIN_COS: f64 = 0.3;

/// 점 c(카메라 틀) 자리 면이 시선을 마주 보나: b(du, dv) = 가운데에서 화소만큼 옮긴 자리의 3D 점(카메라 틀)
pub fn facing(c: [f64; 3], b: impl Fn(i32, i32) -> [f64; 3]) -> bool {
    let (xp, xm, yp, ym) = (b(2, 0), b(-2, 0), b(0, 2), b(0, -2));
    let du = [xp[0] - xm[0], xp[1] - xm[1], xp[2] - xm[2]];
    let dv = [yp[0] - ym[0], yp[1] - ym[1], yp[2] - ym[2]];
    let n = [du[1] * dv[2] - du[2] * dv[1], du[2] * dv[0] - du[0] * dv[2], du[0] * dv[1] - du[1] * dv[0]];
    let len = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let nn = len(n) * len(c);
    nn > 0.0 && (n[0] * c[0] + n[1] * c[1] + n[2] * c[2]).abs() / nn >= FACING_MIN_COS
}

/// 고정 머리 바이트. 관절값이 있으면 그 뒤에 덧붙임(u32 개수 + f32 rad 마다), 쥔 물체가 있으면 그 뒤에 또(GRASP_BYTES). 머리 크기 칸이 전체 길이
pub const HEADER_BYTES: usize = 176;
/// 덧붙일 수 있는 관절값 수(팔 관절 5 + 집게)
pub const MAX_JOINTS: usize = 8;
/// 쥔 물체 덧붙임: u32 물체 번호 + f32 × 12(물체 → 카메라, 3×4 행 우선, m)
pub const GRASP_BYTES: usize = 4 + 48;
/// 물체 번호를 모름(실물 팔: 받는 쪽이 쥔 자리에서 가장 가까운 물체로 정함)
pub const GRASP_ANY: u32 = u32::MAX;

/// 집게가 쥔 물체: 번호(시뮬 = 장면 물체 차례, 실물 = GRASP_ANY)와 물체 자세(물체 틀 → 이 장면 카메라 OpenCV 틀).
/// 카메라는 집게 몸체에 고정이라 이 자세가 곧 집게에 대한 쥔 자리. 물체 틀: 원점 = 놓여 있던 물체 중심, 축 = 놓여 있던 때의 세계 축
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grasp {
    pub id: u32,
    pub t: [f32; 12],
}
/// 물리가 움직인 물체 하나: 기억 물체 번호와, 그림자 물리가 지도를 읽은 때(base_t, 유닉스 초)의 자리에서 이 장면 시각까지의 강체 변환
/// (세계, p' = r p + t, r 은 행 우선). 세계를 새로 지으면 base_t 가 바뀌고 변환은 새 자리에서 다시 센다.
/// 쥔 물체와 밀려난 옆 물체를 같은 꼴로 싣는다. still = 멈춰 섰다. 목록에서 빠지면 그 물체의 움직임은 끝난 것으로 본다
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moved {
    pub id: u32,
    pub r: [f64; 9],
    pub t: [f64; 3],
    pub still: bool,
    pub base_t: f64,
}
/// 움직인 물체 하나의 바이트: 번호 u32 + 멈춤 u32 + f64 × 13(r, t, base_t)
pub const MOVED_BYTES: usize = 8 + 104;
/// 한 장면에 싣는 움직인 물체 수의 상한
pub const MAX_MOVED: usize = 64;
/// 위치 놓침: 위치 칸은 의미 없음
pub const LOST: u32 = 1;
/// 이 장면에서 새 지도를 시작함
pub const NEW_MAP: u32 = 2;
/// 이 장면에서 지도 보정(루프 클로저·최적화)이 바뀌어 위치가 뛸 수 있음
pub const MAP_CORRECTED: u32 = 4;
/// 맡아 둘 장면: 믿는 지도와 아직 안 이어진 새 지도의 위치·기준 노드가 들어 있음(LOST 와 함께 켬)
pub const HELD: u32 = 8;
/// 임시 위치: 아직 믿는 지도와 이어지지 않은 새 지도의 장면을, 마지막 위치에서 이어 붙인 표시 좌표로 보냄(이어지면 고친 위치로 다시 쌓임)
pub const PROVISIONAL: u32 = 16;
/// 위치가 불확실함(깊이 ICP · 확인 안 된 이어 붙이기 · 이어지지 않은 새 지도 · 다시 시작한 첫 장면): 뷰어가 카메라를 다른 색으로
pub const UNCERTAIN: u32 = 32;
/// 지도 z 가 중력 위(IMU, 카메라만이면 위치 쪽 수평면 수평 맞춤): 받는 쪽은 바닥 합의·첫 장면 똑바름 가정·바닥 기울기 고침 없이 그대로 수평으로 씀
pub const GRAVITY: u32 = 64;
/// 위치만: IMU 로 이어 붙인 장면 · 영상이 IMU 회전과 어긋난 장면과 그 뒤 몇 장. 받는 쪽은 카메라 위치만 옮기고 지도(점유 격자 · 점 지도 · 물체 기억 · 보관)에 넣지 않는다
pub const NO_MAP: u32 = 128;
/// 로봇 자기 화소: 깊이 뒤에 [`self_mask_bytes`] 바이트(화소 i = 바이트 i / 8 의 비트 i % 8, 1 = 그 화소에 로봇 자신(손목 카메라에 늘 보이는 집게)).
/// 받는 쪽은 그 화소에 그려진 분할 마스크를 물체가 아니라 로봇으로 본다. 쓰기는 self_mask 가 있으면 이 표시를 켠다
pub const SELF_MASK: u32 = 256;
/// 깊이가 센서가 잰 값이 아니라 모델이 추정한 값: 받는 쪽은 센서 깊이에만 맞는 규칙(책상과 1 cm 안쪽으로 다른 낮은 물체 · 가는 빈 곳 지우기)을 끈다
pub const MODEL_DEPTH: u32 = 512;
/// 쥔 물체 번호(Grasp.id)가 기억 물체 id: 실물 팔이 옮기라고 받은 물체(pam-arm move 의 hold_id). 없으면 받는 쪽은 번호를 쓰지 않고
/// 집게 끝에서 가장 가까운 물체를 쥔 것으로 본다(시뮬 번호는 장면 물체 차례라 기억 id 가 아님)
pub const GRASP_MEM_ID: u32 = 1024;
/// 물리가 움직인 물체가 실려 있음: 머리 맨 뒤에 MOVED_BYTES 마다 + 그 수 u32. 쓰기는 moved 가 있으면 이 표시를 켠다
pub const MOVED: u32 = 2048;
/// 자기 화소 비트 바이트 수(w × h 화소)
pub fn self_mask_bytes(w: usize, h: usize) -> usize {
    (w * h).div_ceil(8)
}
/// 자기 화소 비트에서 화소 i 가 로봇인가
pub fn self_px(bits: &[u8], i: usize) -> bool {
    bits.get(i / 8).is_some_and(|b| (b >> (i % 8)) & 1 != 0)
}
/// 그래프 블록 MMG1 머리: 표시 4 + 머리 크기 4 + 노드 수 4 + 예약 4
pub const GRAPH_HEADER_BYTES: usize = 16;
pub const IDENTITY: [f64; 12] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];

/// 지도 노드 위치(OpenCV 카메라 → 세계, 장면 위치와 같은 좌표)
#[derive(Clone, Debug, PartialEq)]
pub struct GraphNode {
    pub id: u32,
    /// 1 = 믿는 지도와 아직 안 이어진 새 지도의 노드
    pub held: u32,
    pub t: [f64; 12],
}

#[derive(Clone)]
pub struct OutFrame {
    pub flags: u32,
    pub map_id: u32,
    pub seq: u64,
    pub t: f64,
    /// 3×4 행 우선: OpenCV 카메라 → 세계
    pub pose: [f64; 12],
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub depth_per_m: f32,
    pub width: u32,
    pub height: u32,
    /// 컬러 3 채널: color_is_rgb 이면 그대로, 아니면(BGR) 쓸 때 RGB 로 바꿈
    pub color: Vec<u8>,
    pub color_is_rgb: bool,
    pub depth: crate::DepthBuf,
    /// 기준 지도 노드 id(0 = 없음): 장면 위치 = 노드 위치 × 상대 위치
    pub anchor: u32,
    /// 비어 있지 않으면 장면이 아니라 그래프 블록(MMG1): 새로 생기거나 움직인 노드. 큐가 차도 버리지 않음
    pub graph: Vec<GraphNode>,
    /// 리셋 블록(노드 0 개 MMG1, 예약 칸 1): 받는 쪽이 지도를 비우고 처음부터 다시 쌓는다
    pub reset: bool,
    /// 이 장면을 찍을 때 팔 관절값(rad, kin::JOINTS 차례, 관절 영점 보정을 더한 값): 뷰어가 팔 모델을 이 자세로. 비면 머리 176 바이트 그대로
    pub joints: Vec<f32>,
    /// 집게가 쥔 물체(없으면 머리에 덧붙이지 않음)
    pub grasp: Option<Grasp>,
    /// 물리가 움직인 물체, 시각 t 의 것(비면 덧붙이지 않음). 장면에 싣고, 관절 블록에도 실으면 뷰어가 관절 블록 주기로 그린다
    pub moved: Vec<Moved>,
    /// 로봇 자기 화소 비트(비면 없음, [`SELF_MASK`]): 깊이 뒤에 붙여 씀
    pub self_mask: Vec<u8>,
    /// 관절 블록(MMJ1): 장면 없이 시각 t 의 팔 관절값만(장면 사이 팔을 실시간으로 그림). 큐가 차도 버리거나 기다리지 않음
    pub arm_only: bool,
}

impl Default for OutFrame {
    fn default() -> Self {
        OutFrame {
            flags: 0,
            map_id: 0,
            seq: 0,
            t: 0.0,
            pose: IDENTITY,
            fx: 0.0,
            fy: 0.0,
            cx: 0.0,
            cy: 0.0,
            depth_per_m: 1000.0,
            width: 0,
            height: 0,
            color: vec![],
            color_is_rgb: false,
            depth: Default::default(),
            anchor: 0,
            graph: vec![],
            reset: false,
            joints: vec![],
            grasp: None,
            moved: vec![],
            self_mask: vec![],
            arm_only: false,
        }
    }
}

impl OutFrame {
    pub fn is_graph(&self) -> bool {
        self.reset || !self.graph.is_empty()
    }
    /// 관절 블록: 시각 t 의 관절값만 실은 작은 블록
    pub fn arm(t: f64, joints: Vec<f32>) -> OutFrame {
        OutFrame { t, joints, arm_only: true, ..Default::default() }
    }
}

/// 관절 블록(MMJ1) 바이트: 표시 4 + 블록 크기 4 + 시각 f64 + 관절 수 u32 + f32 rad 마다(장면 머리의 관절값과 같은 차례)
/// + (움직인 물체가 있으면) 장면 머리와 같은 MOVED_BYTES 마다 + u32 개수
pub fn encode_arm(t: f64, joints: &[f32], moved: &[Moved]) -> Vec<u8> {
    let n = joints.len().min(MAX_JOINTS);
    let moved = encode_moved(moved);
    let len = ARM_HEADER_BYTES + 4 * n + moved.len();
    let mut b = Vec::with_capacity(len);
    b.extend_from_slice(ARM_MAGIC);
    b.extend_from_slice(&(len as u32).to_le_bytes());
    b.extend_from_slice(&t.to_le_bytes());
    b.extend_from_slice(&(n as u32).to_le_bytes());
    for q in &joints[..n] {
        b.extend_from_slice(&q.to_le_bytes());
    }
    b.extend(moved);
    b
}

/// 움직인 물체들(MAX_MOVED 까지) 바이트. 없으면 빔
fn encode_moved(moved: &[Moved]) -> Vec<u8> {
    let moved = &moved[..moved.len().min(MAX_MOVED)];
    let mut b = Vec::with_capacity(moved.len() * MOVED_BYTES + 4);
    for m in moved {
        b.extend(m.id.to_le_bytes());
        b.extend((m.still as u32).to_le_bytes());
        m.r.iter().chain(&m.t).chain([&m.base_t]).for_each(|v| b.extend(v.to_le_bytes()));
    }
    if !moved.is_empty() {
        b.extend((moved.len() as u32).to_le_bytes());
    }
    b
}

/// 그래프 블록(MMG1) 바이트: 머리 16 + 노드마다 id u32 + 맡아 둠 u32 + 3×4 f64
pub fn encode_graph(nodes: &[GraphNode], reset: bool) -> Vec<u8> {
    let mut b = Vec::with_capacity(GRAPH_HEADER_BYTES + nodes.len() * 104);
    b.extend_from_slice(b"MMG1");
    b.extend_from_slice(&(GRAPH_HEADER_BYTES as u32).to_le_bytes());
    b.extend_from_slice(&(nodes.len() as u32).to_le_bytes());
    b.extend_from_slice(&(reset as u32).to_le_bytes());
    for n in nodes {
        b.extend_from_slice(&n.id.to_le_bytes());
        b.extend_from_slice(&n.held.to_le_bytes());
        for v in n.t {
            b.extend_from_slice(&v.to_le_bytes());
        }
    }
    b
}

/// 머리: 고정 176 바이트 + (관절값이나 쥔 물체가 있으면) u32 개수 + f32 마다 + (쥔 물체가 있으면) GRASP_BYTES
/// + (움직인 물체가 있으면) MOVED_BYTES 마다 + u32 개수
pub fn encode_header(f: &OutFrame) -> Vec<u8> {
    let nj = f.joints.len().min(MAX_JOINTS);
    let ext = nj > 0 || f.grasp.is_some();
    let len = HEADER_BYTES + if ext { 4 + 4 * nj } else { 0 } + if f.grasp.is_some() { GRASP_BYTES } else { 0 };
    let moved = encode_moved(&f.moved);
    let mut o = vec![0u8; len];
    let mut put = |off: usize, b: &[u8]| o[off..off + b.len()].copy_from_slice(b);
    put(0, b"MMF1");
    put(4, &((len + moved.len()) as u32).to_le_bytes());
    put(8, &(f.flags | if f.self_mask.is_empty() { 0 } else { SELF_MASK } | if moved.is_empty() { 0 } else { MOVED }).to_le_bytes());
    put(12, &f.map_id.to_le_bytes());
    put(16, &f.seq.to_le_bytes());
    put(24, &f.t.to_le_bytes());
    for i in 0..12 {
        put(32 + 8 * i, &f.pose[i].to_le_bytes());
    }
    put(128, &f.fx.to_le_bytes());
    put(136, &f.fy.to_le_bytes());
    put(144, &f.cx.to_le_bytes());
    put(152, &f.cy.to_le_bytes());
    put(160, &f.width.to_le_bytes());
    put(164, &f.height.to_le_bytes());
    put(168, &f.depth_per_m.to_le_bytes());
    put(172, &f.anchor.to_le_bytes());
    if ext {
        put(176, &(nj as u32).to_le_bytes());
        for (i, q) in f.joints.iter().take(nj).enumerate() {
            put(180 + 4 * i, &q.to_le_bytes());
        }
    }
    if let Some(g) = &f.grasp {
        let off = 180 + 4 * nj;
        put(off, &g.id.to_le_bytes());
        for (i, v) in g.t.iter().enumerate() {
            put(off + 4 + 4 * i, &v.to_le_bytes());
        }
    }
    o.extend(moved);
    o
}

/// 머리 뒤 덧붙인 바이트 → 움직인 물체들과 그 앞(관절값 · 쥔 물체)의 길이. 머리에 [`MOVED`] 표시가 있을 때만 부른다
pub fn decode_moved(ext: &[u8]) -> Option<(Vec<Moved>, usize)> {
    let end = ext.len().checked_sub(4)?;
    let n = u32::from_le_bytes(ext[end..].try_into().unwrap()) as usize;
    let at = end.checked_sub(n.checked_mul(MOVED_BYTES)?)?;
    let f = |b: &[u8], i: usize| f64::from_le_bytes(b[8 + 8 * i..16 + 8 * i].try_into().unwrap());
    let u = |b: &[u8], o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    Some((ext[at..end].chunks_exact(MOVED_BYTES).map(|b| Moved { id: u(b, 0), still: u(b, 4) != 0, r: std::array::from_fn(|i| f(b, i)), t: std::array::from_fn(|i| f(b, 9 + i)), base_t: f(b, 12) }).collect(), at))
}

/// 머리 뒤 덧붙인 바이트(머리 크기 − 176) → 관절값
pub fn decode_joints(ext: &[u8]) -> Vec<f32> {
    if ext.len() < 4 {
        return vec![];
    }
    let n = (u32::from_le_bytes(ext[0..4].try_into().unwrap()) as usize).min(MAX_JOINTS).min((ext.len() - 4) / 4);
    (0..n).map(|i| f32::from_le_bytes(ext[4 + 4 * i..8 + 4 * i].try_into().unwrap())).collect()
}

/// 머리 뒤 덧붙인 바이트 → 쥔 물체(관절값 뒤에 GRASP_BYTES 가 있을 때만)
pub fn decode_grasp(ext: &[u8]) -> Option<Grasp> {
    let nj = u32::from_le_bytes(ext.get(0..4)?.try_into().unwrap()) as usize;
    let b = ext.get(4 + 4 * nj..4 + 4 * nj + GRASP_BYTES)?;
    let f = |o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    Some(Grasp { id: u32::from_le_bytes(b[0..4].try_into().unwrap()), t: std::array::from_fn(|i| f(4 + 4 * i)) })
}

struct Q {
    q: VecDeque<OutFrame>,
    done: bool,
    broken: bool,
    written: usize,
    dropped: usize,
    write_ms: Vec<f64>,
}

pub struct Writer {
    sh: Arc<(Mutex<Q>, Condvar)>,
    cap: usize,
    block: bool,
    th: Option<std::thread::JoinHandle<()>>,
}

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
}

impl Writer {
    /// out: 파일·이름 있는 파이프(FIFO) 경로. fd 가 있으면 경로 대신 그것(표준출력을 떼어 둔 것)에 씀
    /// block = true: 큐가 차면 기다림(재생 검증용, 장면을 빠짐없이). false: 가장 오래된 장면을 버림(카메라용)
    pub fn new(path: &str, fd: Option<std::fs::File>, queue: usize, block: bool) -> Result<Writer, String> {
        let file = match fd {
            Some(f) => f,
            None => std::fs::File::create(path).map_err(|e| format!("스트림 열기 실패: {path}: {e}"))?,
        };
        // 파이프면 버퍼를 1 MB 로(기본 64 kB): 장면 하나(약 1.5 MB)의 시스템 호출·스레드 전환이 준다. 파일이면 실패하고 넘어감
        #[cfg(target_os = "linux")]
        unsafe {
            use std::os::fd::AsRawFd;
            fcntl(file.as_raw_fd(), 1031 /* F_SETPIPE_SZ */, 1i32 << 20);
        }
        let sh = Arc::new((Mutex::new(Q { q: VecDeque::new(), done: false, broken: false, written: 0, dropped: 0, write_ms: vec![] }), Condvar::new()));
        let sh2 = sh.clone();
        let th = std::thread::spawn(move || run(sh2, file));
        Ok(Writer { sh, cap: queue.max(1), block, th: Some(th) })
    }

    /// 받는 쪽이 닫혔으면 false
    pub fn push(&self, f: OutFrame) -> bool {
        let (m, cv) = &*self.sh;
        let mut s = m.lock().unwrap();
        if s.broken {
            return false;
        }
        // 그래프 블록은 큐 길이와 상관없이 넣는다(노드 위치를 잃으면 memmap 이 장면을 고칠 수 없음). 관절 블록도(작고, 늦으면 팔이 늦게 그려짐)
        if !f.is_graph() && !f.arm_only && s.q.len() >= self.cap {
            if self.block {
                s = cv.wait_while(s, |s| s.q.len() >= self.cap && !s.broken).unwrap();
                if s.broken {
                    return false;
                }
            } else if let Some(i) = s.q.iter().position(|x| !x.is_graph() && !x.arm_only) {
                // 가장 오래된 장면을 버림(그래프 블록은 남김)
                if let Some(mut old) = s.q.remove(i) {
                    crate::bufpool::give_rgb(std::mem::take(&mut old.color));
                    crate::bufpool::give_depth_buf(std::mem::take(&mut old.depth));
                }
                s.dropped += 1;
            }
        }
        s.q.push_back(f);
        cv.notify_all();
        true
    }

    pub fn close(&mut self) {
        {
            let (m, cv) = &*self.sh;
            m.lock().unwrap().done = true;
            cv.notify_all();
        }
        if let Some(th) = self.th.take() {
            let _ = th.join();
        }
    }
    pub fn written(&self) -> usize {
        self.sh.0.lock().unwrap().written
    }
    pub fn dropped(&self) -> usize {
        self.sh.0.lock().unwrap().dropped
    }
    /// 장면마다 쓰기 시간(ms): RGB 바꾸기 + 파이프 쓰기(받는 쪽이 늦으면 기다린 시간 포함)
    pub fn write_ms(&self) -> Vec<f64> {
        self.sh.0.lock().unwrap().write_ms.clone()
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        self.close();
    }
}

fn as_bytes(d: &[u16]) -> &[u8] {
    // 리틀 엔디언 기계에서 u16 배열은 스트림 바이트 그대로
    #[cfg(not(target_endian = "little"))]
    compile_error!("스트림은 리틀 엔디언 기계 기준");
    unsafe { std::slice::from_raw_parts(d.as_ptr() as *const u8, d.len() * 2) }
}

fn run(sh: Arc<(Mutex<Q>, Condvar)>, mut file: std::fs::File) {
    let (m, cv) = &*sh;
    loop {
        let mut f = {
            let s = cv.wait_while(m.lock().unwrap(), |s| s.q.is_empty() && !s.done).unwrap();
            let mut s = s;
            let Some(f) = s.q.pop_front() else { return }; // 끝났고 다 썼음
            cv.notify_all();
            f
        };
        if f.is_graph() || f.arm_only {
            let b = if f.arm_only { encode_arm(f.t, &f.joints, &f.moved) } else { encode_graph(&f.graph, f.reset) };
            if file.write_all(&b).is_err() {
                m.lock().unwrap().broken = true;
                cv.notify_all();
                return;
            }
            continue;
        }
        let c0 = Instant::now();
        // BGR 이면 받은 버퍼 안에서 바로 RGB 로(복사 없음)
        if !f.color_is_rgb {
            for p in f.color.chunks_exact_mut(3) {
                p.swap(0, 2);
            }
        }
        // 깊이가 없는 장면도 형식대로 깊이 칸(0 = 없음)을 채운다: 읽는 쪽은 늘 w × h 개를 읽음
        let n = f.width as usize * f.height as usize;
        let ok = file.write_all(&encode_header(&f)).is_ok()
            && file.write_all(&f.color).is_ok()
            && if f.depth.is_empty() { file.write_all(&vec![0u8; n * 2]).is_ok() } else { file.write_all(as_bytes(&f.depth)).is_ok() }
            && (f.self_mask.is_empty() || file.write_all(&f.self_mask).is_ok());
        let ms = c0.elapsed().as_secs_f64() * 1e3;
        let mut s = m.lock().unwrap();
        if !ok {
            s.broken = true;
            cv.notify_all();
            return;
        }
        s.written += 1;
        s.write_ms.push(ms);
    }
}

/// 시험용 스트림 읽기(pipeline/src/stream.rs 의 읽기와 같은 해석): 장면 머리 + 그래프 블록을 차례대로
#[cfg(test)]
pub(crate) mod parse {
    pub enum Item {
        Frame { head: Vec<u8>, rgb_off: usize, depth_off: usize, w: usize, h: usize },
        Graph { nodes: Vec<super::GraphNode>, reset: bool },
        Arm { t: f64, n: usize },
    }
    pub fn items(b: &[u8]) -> Vec<Item> {
        let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let (mut o, mut out) = (0usize, vec![]);
        while o < b.len() {
            match &b[o..o + 4] {
                b"MMF1" => {
                    let hl = u32_at(o + 4) as usize;
                    assert!(hl >= 176);
                    let (w, h) = (u32_at(o + 160) as usize, u32_at(o + 164) as usize);
                    out.push(Item::Frame { head: b[o..o + hl].to_vec(), rgb_off: o + hl, depth_off: o + hl + w * h * 3, w, h });
                    o += hl + w * h * 5 + if u32_at(o + 8) & super::SELF_MASK != 0 { super::self_mask_bytes(w, h) } else { 0 };
                }
                b"MMG1" => {
                    assert_eq!(u32_at(o + 4), 16);
                    let n = u32_at(o + 8) as usize;
                    let reset = u32_at(o + 12) == 1;
                    let mut nodes = vec![];
                    for k in 0..n {
                        let c = o + 16 + 104 * k;
                        let t: Vec<f64> = (0..12).map(|i| f64::from_le_bytes(b[c + 8 + 8 * i..c + 16 + 8 * i].try_into().unwrap())).collect();
                        nodes.push(super::GraphNode { id: u32_at(c), held: u32_at(c + 4), t: t.try_into().unwrap() });
                    }
                    out.push(Item::Graph { nodes, reset });
                    o += 16 + 104 * n;
                }
                b"MMJ1" => {
                    let len = u32_at(o + 4) as usize;
                    out.push(Item::Arm { t: f64::from_le_bytes(b[o + 8..o + 16].try_into().unwrap()), n: u32_at(o + 16) as usize });
                    o += len;
                }
                m => panic!("스트림 형식이 아님 {m:?}"),
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::parse::*;
    use super::*;

    fn tmp(name: &str) -> String {
        std::env::temp_dir().join(format!("slam_stream_{}_{name}", std::process::id())).to_string_lossy().into()
    }

    #[test]
    fn round_trip() {
        let p = tmp("rt");
        let mut w = Writer::new(&p, None, 2, true).unwrap();
        w.push(OutFrame { reset: true, ..Default::default() });
        w.push(OutFrame { graph: vec![GraphNode { id: 7, held: 1, t: IDENTITY }], ..Default::default() });
        let f = OutFrame { flags: LOST | HELD, map_id: 3, seq: 9, t: 1.5, width: 2, height: 1, color: vec![1, 2, 3, 4, 5, 6], depth: vec![10, 20].into(), depth_per_m: 5000.0, anchor: 7, ..Default::default() };
        w.push(f.clone());
        w.push(OutFrame::arm(1.75, vec![0.5; 6]));
        w.close();
        let b = std::fs::read(&p).unwrap();
        let it = items(&b);
        assert!(matches!(&it[3], Item::Arm { t, n: 6 } if *t == 1.75));
        assert!(matches!(&it[0], Item::Graph { nodes, reset: true } if nodes.is_empty()));
        assert!(matches!(&it[1], Item::Graph { nodes, reset: false } if nodes[0].id == 7 && nodes[0].held == 1));
        let Item::Frame { head, rgb_off, depth_off, .. } = &it[2] else { panic!() };
        assert_eq!(head, &encode_header(&f));
        assert_eq!(head.len(), HEADER_BYTES); // 관절값이 없으면 예전 머리와 같은 바이트
        assert_eq!(&b[*rgb_off..*rgb_off + 6], &[3, 2, 1, 6, 5, 4]); // BGR → RGB
        assert_eq!(&b[*depth_off..*depth_off + 4], &[10, 0, 20, 0]);
        let _ = std::fs::remove_file(p);
    }

    /// C++ rtab_bridge 스트림과 바이트 비교: SLAM_CPP_STREAM=<C++ --out 파일> SLAM_IO_TUM=<같은 TUM 폴더>(--rate 0, --send-every 1).
    /// C++ 스트림의 위치·표시·그래프 블록에 TumSource 장면을 붙여 이 Writer 로 다시 쓰고 파일 전체를 비교
    #[test]
    #[ignore]
    fn match_cpp_stream() {
        use crate::io::FrameSource;
        let (Ok(cs), Ok(dir)) = (std::env::var("SLAM_CPP_STREAM"), std::env::var("SLAM_IO_TUM")) else { return };
        let cpp = std::fs::read(&cs).unwrap();
        let mut src = crate::io::TumSource::new(&dir, 0.0).unwrap();
        let p = tmp("cpp");
        let mut w = Writer::new(&p, None, 4, true).unwrap();
        let (mut nf, mut ng, mut next_seq) = (0usize, 0usize, 0u64);
        let c0 = Instant::now();
        for it in items(&cpp) {
            match it {
                Item::Graph { nodes, reset } => {
                    ng += 1;
                    w.push(OutFrame { graph: nodes, reset, ..Default::default() });
                }
                Item::Arm { .. } => {}
                Item::Frame { head, w: fw, h: fh, .. } => {
                    let u32_at = |o: usize| u32::from_le_bytes(head[o..o + 4].try_into().unwrap());
                    let f64_at = |o: usize| f64::from_le_bytes(head[o..o + 8].try_into().unwrap());
                    let seq = u64::from_le_bytes(head[16..24].try_into().unwrap());
                    let mut fr = src.next().unwrap().unwrap();
                    // 리셋 뒤에도 seq 는 장면 순번 그대로
                    while next_seq < seq {
                        fr = src.next().unwrap().unwrap();
                        next_seq += 1;
                    }
                    next_seq += 1;
                    assert_eq!((fr.cam.width as usize, fr.cam.height as usize), (fw, fh));
                    let mut pose = [0.0; 12];
                    for i in 0..12 {
                        pose[i] = f64_at(32 + 8 * i);
                    }
                    w.push(OutFrame {
                        flags: u32_at(8),
                        map_id: u32_at(12),
                        seq,
                        t: fr.t,
                        pose,
                        fx: fr.cam.fx,
                        fy: fr.cam.fy,
                        cx: fr.cam.cx,
                        cy: fr.cam.cy,
                        depth_per_m: fr.depth_per_m,
                        width: fr.cam.width,
                        height: fr.cam.height,
                        color: std::mem::take(&mut fr.color),
                        color_is_rgb: fr.color_is_rgb,
                        depth: std::mem::take(&mut fr.depth_raw),
                        anchor: u32_at(172),
                        graph: vec![],
                        reset: false,
                        joints: vec![],
                        grasp: None,
                        moved: vec![],
                        self_mask: vec![],
                        arm_only: false,
                    });
                    nf += 1;
                }
            }
        }
        w.close();
        let mine = std::fs::read(&p).unwrap();
        let _ = std::fs::remove_file(&p);
        common::info!("장면 {nf} 개, 그래프 블록 {ng} 개, {} 바이트, {:.1} 초", cpp.len(), c0.elapsed().as_secs_f64());
        assert_eq!(mine.len(), cpp.len());
        if let Some(i) = mine.iter().zip(&cpp).position(|(a, b)| a != b) {
            panic!("바이트 {i} 에서 다름");
        }
    }
}

/// 장면 표시(머리 첫 4 바이트)
pub const FRAME_MAGIC: &[u8; 4] = b"MMF1";
/// 그래프 블록 표시
pub const GRAPH_MAGIC: &[u8; 4] = b"MMG1";
/// 관절 블록 표시
pub const ARM_MAGIC: &[u8; 4] = b"MMJ1";
/// 관절 블록 머리: 표시 4 + 블록 크기 4 + 시각 8 + 관절 수 4
pub const ARM_HEADER_BYTES: usize = 20;
/// 그래프 블록의 노드 하나: id u32 + 맡아 둠 u32 + 3×4 f64
pub const GRAPH_NODE_BYTES: usize = 8 + 96;

/// 머리 176 바이트 → 장면(컬러·깊이 버퍼는 비어 있음). `encode_header` 의 반대
pub fn decode_header(h: &[u8; HEADER_BYTES]) -> OutFrame {
    let u32_at = |o: usize| u32::from_le_bytes(h[o..o + 4].try_into().unwrap());
    let f64_at = |o: usize| f64::from_le_bytes(h[o..o + 8].try_into().unwrap());
    OutFrame {
        flags: u32_at(8),
        map_id: u32_at(12),
        seq: u64::from_le_bytes(h[16..24].try_into().unwrap()),
        t: f64_at(24),
        pose: std::array::from_fn(|i| f64_at(32 + 8 * i)),
        fx: f64_at(128),
        fy: f64_at(136),
        cx: f64_at(144),
        cy: f64_at(152),
        width: u32_at(160),
        height: u32_at(164),
        depth_per_m: f32::from_le_bytes(h[168..172].try_into().unwrap()),
        anchor: u32_at(172),
        // 스트림의 컬러는 늘 RGB(쓰기 쪽이 바꿔 씀)
        color_is_rgb: true,
        ..Default::default()
    }
}

/// 노드 하나(GRAPH_NODE_BYTES 바이트) → 그래프 노드
pub fn decode_graph_node(c: &[u8]) -> GraphNode {
    GraphNode {
        id: u32::from_le_bytes(c[0..4].try_into().unwrap()),
        held: u32::from_le_bytes(c[4..8].try_into().unwrap()),
        t: std::array::from_fn(|i| f64::from_le_bytes(c[8 + 8 * i..16 + 8 * i].try_into().unwrap())),
    }
}

/// 바이트 스트림(파이프·파일) 읽기: `Receiver::recv` 와 같은 모양으로 장면·그래프 블록·리셋 블록·관절 블록(arm_only)을 차례로 꺼낸다.
/// 노드 0 개인 보통 그래프 블록은 건너뛴다. 장면 중간에 끊기면 None
pub struct Reader<R: std::io::Read> {
    r: R,
}

impl<R: std::io::Read> Reader<R> {
    pub fn new(r: R) -> Reader<R> {
        Reader { r }
    }

    pub fn recv(&mut self) -> Option<OutFrame> {
        loop {
            let mut m = [0u8; 4];
            self.r.read_exact(&mut m).ok()?;
            match &m {
                FRAME_MAGIC => return self.frame(),
                GRAPH_MAGIC => {
                    let mut h = [0u8; GRAPH_HEADER_BYTES - 4];
                    self.r.read_exact(&mut h).ok()?;
                    let u32_at = |o: usize| u32::from_le_bytes(h[o..o + 4].try_into().unwrap());
                    assert_eq!(u32_at(0) as usize, GRAPH_HEADER_BYTES, "모르는 그래프 블록 머리 크기");
                    if u32_at(8) == 1 {
                        return Some(OutFrame { reset: true, ..Default::default() });
                    }
                    let mut b = vec![0u8; u32_at(4) as usize * GRAPH_NODE_BYTES];
                    self.r.read_exact(&mut b).ok()?;
                    let graph: Vec<GraphNode> = b.chunks_exact(GRAPH_NODE_BYTES).map(decode_graph_node).collect();
                    if !graph.is_empty() {
                        return Some(OutFrame { graph, ..Default::default() });
                    }
                }
                ARM_MAGIC => {
                    let mut h = [0u8; ARM_HEADER_BYTES - 4];
                    self.r.read_exact(&mut h).ok()?;
                    let len = u32::from_le_bytes(h[0..4].try_into().unwrap()) as usize;
                    let n = u32::from_le_bytes(h[12..16].try_into().unwrap()) as usize;
                    let more = len.checked_sub(ARM_HEADER_BYTES + 4 * n).filter(|m| n <= MAX_JOINTS && *m <= MAX_MOVED * MOVED_BYTES + 4).unwrap_or_else(|| panic!("모르는 관절 블록 크기 {len}"));
                    let mut b = vec![0u8; 4 * n + more];
                    self.r.read_exact(&mut b).ok()?;
                    let t = f64::from_le_bytes(h[4..12].try_into().unwrap());
                    let moved = if more > 0 { decode_moved(&b).expect("움직인 물체 칸이 관절 블록보다 큼").0 } else { vec![] };
                    return Some(OutFrame { moved, ..OutFrame::arm(t, b[..4 * n].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()) });
                }
                _ => panic!("스트림 형식이 아님(머리 {m:?})"),
            }
        }
    }

    fn frame(&mut self) -> Option<OutFrame> {
        let mut h = [0u8; HEADER_BYTES];
        h[0..4].copy_from_slice(FRAME_MAGIC);
        self.r.read_exact(&mut h[4..]).ok()?;
        let hl = u32::from_le_bytes(h[4..8].try_into().unwrap()) as usize;
        assert!((HEADER_BYTES..=HEADER_BYTES + 4 + 4 * MAX_JOINTS + GRASP_BYTES + MAX_MOVED * MOVED_BYTES + 4).contains(&hl), "모르는 머리 크기 {hl}");
        let mut f = decode_header(&h);
        if hl > HEADER_BYTES {
            let mut ext = vec![0u8; hl - HEADER_BYTES];
            self.r.read_exact(&mut ext).ok()?;
            if f.flags & MOVED != 0 {
                let (moved, at) = decode_moved(&ext).expect("움직인 물체 칸이 머리보다 큼");
                (f.moved, f.flags) = (moved, f.flags & !MOVED);
                ext.truncate(at);
            }
            f.joints = decode_joints(&ext);
            f.grasp = decode_grasp(&ext);
        }
        let n = f.width as usize * f.height as usize;
        f.color = vec![0u8; n * 3];
        // 깊이는 리틀 엔디언 u16 이라 받을 자리에 바로 읽는다
        #[cfg(not(target_endian = "little"))]
        compile_error!("스트림 깊이를 바로 읽는 것은 리틀 엔디언 기계 기준");
        let mut d = vec![0u16; n];
        let db = unsafe { std::slice::from_raw_parts_mut(d.as_mut_ptr() as *mut u8, n * 2) };
        if self.r.read_exact(&mut f.color).is_err() || self.r.read_exact(db).is_err() {
            return None;
        }
        f.depth = d.into();
        if f.flags & SELF_MASK != 0 {
            f.self_mask = vec![0u8; self_mask_bytes(n, 1)];
            self.r.read_exact(&mut f.self_mask).ok()?;
        }
        Some(f)
    }
}

#[cfg(test)]
mod reader_tests {
    use super::*;
    #[test]
    fn header_and_graph_round_trip() {
        let f = OutFrame { flags: 9, map_id: 2, seq: 77, t: 1.25, pose: std::array::from_fn(|i| i as f64 * 0.5), fx: 1.0, fy: 2.0, cx: 3.0, cy: 4.0,
                           depth_per_m: 5000.0, width: 2, height: 1, anchor: 6, ..Default::default() };
        let g = decode_header(&encode_header(&f)[..HEADER_BYTES].try_into().unwrap());
        assert_eq!((g.flags, g.map_id, g.seq, g.t, g.pose, g.fx, g.cy, g.width, g.height, g.depth_per_m, g.anchor), (9, 2, 77, 1.25, f.pose, 1.0, 4.0, 2, 1, 5000.0, 6));
        let nodes = vec![GraphNode { id: 3, held: 1, t: std::array::from_fn(|i| i as f64) }];
        let mut bytes = encode_graph(&[], false);
        bytes.extend(encode_graph(&nodes, false));
        bytes.extend(encode_header(&f));
        bytes.extend([1u8, 2, 3, 4, 5, 6, 7, 0, 8, 0]);
        let fj = OutFrame { joints: vec![0.5, -1.25, 0.0, 2.0, 0.1, 0.3], ..f.clone() };
        bytes.extend(encode_header(&fj));
        bytes.extend([1u8, 2, 3, 4, 5, 6, 7, 0, 8, 0]);
        // 쥔 물체: 관절값 뒤, 관절값 없이도
        let fg = OutFrame { grasp: Some(Grasp { id: 2, t: std::array::from_fn(|i| i as f32 * 0.25 - 1.0) }), ..fj.clone() };
        bytes.extend(encode_header(&fg));
        bytes.extend([1u8, 2, 3, 4, 5, 6, 7, 0, 8, 0]);
        let fg0 = OutFrame { grasp: Some(Grasp { id: GRASP_ANY, t: [0.5; 12] }), ..f.clone() };
        bytes.extend(encode_header(&fg0));
        bytes.extend([1u8, 2, 3, 4, 5, 6, 7, 0, 8, 0]);
        // 로봇 자기 화소: 깊이 뒤 비트(2 화소 → 1 바이트), 머리 표시가 켜짐
        let fs = OutFrame { self_mask: vec![0b10], ..fj.clone() };
        bytes.extend(encode_header(&fs));
        bytes.extend([1u8, 2, 3, 4, 5, 6, 7, 0, 8, 0, 0b10]);
        bytes.extend(encode_arm(2.5, &[0.25, -0.5, 1.0], &[]));
        bytes.extend(encode_graph(&[], true));
        let mut r = Reader::new(&bytes[..]);
        assert_eq!(r.recv().unwrap().graph, nodes);
        let fr = r.recv().unwrap();
        assert_eq!((fr.color, (*fr.depth).clone(), fr.joints.len()), (vec![1, 2, 3, 4, 5, 6], vec![7, 8], 0));
        let fr = r.recv().unwrap();
        assert_eq!((fr.color, fr.joints, fr.grasp), (vec![1, 2, 3, 4, 5, 6], vec![0.5, -1.25, 0.0, 2.0, 0.1, 0.3], None));
        let fr = r.recv().unwrap();
        assert_eq!((fr.joints, fr.grasp), (fj.joints.clone(), fg.grasp));
        let fr = r.recv().unwrap();
        assert_eq!((fr.joints.len(), fr.grasp, fr.color), (0, fg0.grasp, vec![1, 2, 3, 4, 5, 6]));
        let fr = r.recv().unwrap();
        assert_eq!((fr.flags & SELF_MASK, fr.joints, (*fr.depth).clone()), (SELF_MASK, fj.joints.clone(), vec![7, 8]));
        assert!(!self_px(&fr.self_mask, 0) && self_px(&fr.self_mask, 1));
        let fa = r.recv().unwrap();
        assert_eq!((fa.arm_only, fa.t, fa.joints, fa.width), (true, 2.5, vec![0.25, -0.5, 1.0], 0));
        assert!(r.recv().unwrap().reset);
        assert!(r.recv().is_none());
    }

    /// 움직인 물체를 싣는 새 머리와, 싣지 않던 때의 바이트(그때 쓴 것을 그대로 적어 둠)
    #[test]
    fn moved_objects_ride_in_the_header_and_old_streams_still_read() {
        let base = OutFrame { seq: 5, t: 2.0, width: 1, height: 1, fx: 1.0, fy: 1.0, joints: vec![0.5, -0.5], ..Default::default() };
        let px = [1u8, 2, 3, 9, 0];
        let grasp = Some(Grasp { id: 7, t: [0.25; 12] });
        let moved = vec![
            Moved { id: 7, r: std::array::from_fn(|i| i as f64 * 0.1), t: [1e-7, -0.2, 0.3], still: false, base_t: 1798179395.648 },
            Moved { id: 2, r: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], t: [0.0, 0.003, 0.0], still: true, base_t: 1.5 },
        ];
        // 관절값 · 쥔 물체가 있거나 없거나 섞여도 저마다 제 것만 나온다
        let mut bytes = vec![];
        let mut want = vec![];
        for (j, g, m) in [(true, true, true), (false, false, true), (false, true, true), (true, false, true), (true, true, false)] {
            let f = OutFrame { joints: if j { base.joints.clone() } else { vec![] }, grasp: grasp.filter(|_| g), moved: if m { moved.clone() } else { vec![] }, ..base.clone() };
            bytes.extend(encode_header(&f));
            bytes.extend(px);
            want.push((f.joints, f.grasp, f.moved));
        }
        // 관절 블록에도: 있는 것과 없는 것이 섞여도 다음 블록 자리가 맞는다
        bytes.extend(encode_arm(2.5, &[0.25, -0.5], &moved));
        bytes.extend(encode_arm(2.6, &[0.5], &[]));
        assert_eq!(encode_arm(2.6, &[0.5], &[]).len(), ARM_HEADER_BYTES + 4);
        let mut r = Reader::new(&bytes[..]);
        for w in want {
            let f = r.recv().unwrap();
            assert_eq!((f.flags, &f.color, (*f.depth).clone()), (0, &vec![1, 2, 3], vec![9]));
            assert_eq!((f.joints, f.grasp, f.moved), w);
        }
        let f = r.recv().unwrap();
        assert_eq!((f.arm_only, f.t, f.joints, f.moved), (true, 2.5, vec![0.25, -0.5], moved.clone()));
        let f = r.recv().unwrap();
        assert_eq!((f.arm_only, f.t, f.joints, f.moved), (true, 2.6, vec![0.5], vec![]));
        assert!(r.recv().is_none());
        // 옛 머리(관절 2 + 쥔 물체): 필드 자리를 손으로 채운 것. 지금 쓰기와 바이트까지 같고, 읽으면 moved 가 빈다
        let mut old = vec![0u8; 176 + 4 + 8 + 52];
        let n = old.len() as u32;
        let mut put = |o: usize, b: &[u8]| old[o..o + b.len()].copy_from_slice(b);
        put(0, b"MMF1");
        put(4, &n.to_le_bytes());
        put(16, &5u64.to_le_bytes());
        put(24, &2f64.to_le_bytes());
        [0, 5, 10].iter().for_each(|i| put(32 + 8 * i, &1f64.to_le_bytes()));
        put(128, &1f64.to_le_bytes());
        put(136, &1f64.to_le_bytes());
        put(160, &1u32.to_le_bytes());
        put(164, &1u32.to_le_bytes());
        put(168, &1000f32.to_le_bytes());
        put(176, &2u32.to_le_bytes());
        put(180, &0.5f32.to_le_bytes());
        put(184, &(-0.5f32).to_le_bytes());
        put(188, &7u32.to_le_bytes());
        (0..12).for_each(|i| put(192 + 4 * i, &0.25f32.to_le_bytes()));
        assert_eq!(encode_header(&OutFrame { grasp, ..base.clone() }), old);
        old.extend(px);
        let f = Reader::new(&old[..]).recv().unwrap();
        assert_eq!((f.joints, f.grasp, f.moved), (vec![0.5, -0.5], grasp, vec![]));
    }
}
