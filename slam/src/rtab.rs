//! 원본 RTAB-Map 0.24.2(C++)을 위치 추적 백엔드로. RTAB-Map 객체(위치 추적 · 지도 · ICP · 특징 서명 · 깊이 점구름)는 cpp/rtab.cc 가 들고
//! 함수만 내보내고, 장면마다의 판단은 여기서 한다:
//! - 위치 추적(Odometry) 매 장 + 지도 갱신(Rtabmap::process) DetectionRate 마다(RTAB-Map rtabmap-rgbd_dataset 도구와 같은 순서)
//! - 손에 든 카메라로 낼 수 없는 속도로 튄 위치 = 놓침
//! - 놓친 동안: 깊이 다리(깊이 점구름 ICP 로 위치를 이어 감) · 기준 장면으로 다시 잡기 → 못 하면 새 지도(믿는 지도와 이어질 때까지 맡아 둠).
//!   `reset_now` 면 놓친 장면에서 바로 새 지도(RTAB-Map Odom/ResetCountdown=1)
//! - 루프 클로저: RTAB-Map 이 받은 대로(`rtab_loops`). 끄면 루프 문턱(옮김 크기 · 같은 옮김 합의 · 깊이 확인)으로 고르고 아니면 그래프를 갱신 전으로 되돌림
//! - 그래프 블록(새로 생기거나 움직인 노드)을 받는 쪽(물체 기억 줄)에 보냄
//!
//! IMU(있으면): 표본마다 원본 IMUFilter(상보 필터)로 자세를 만들어 Odometry 에 넣는다 → 첫 장면 자세 = 중력 수평, 장면 사이 회전 추측 = IMU.
//! 설정 = docs/rtabmap_orig.ini(빌드에 넣음) ← 명령줄 `--Group/Name 값`.
use crate::app::{Args, LocalQ, Sink};
use crate::backend::SlamBackend;
use crate::io::{FrameSource, Prep, TumSource};
use crate::stream::{GRAVITY, GraphNode, HELD, LOST, MAP_CORRECTED, NEW_MAP, OutFrame, UNCERTAIN};
use crate::{Features, Frame};
use nalgebra::{Matrix3, Matrix6, Rotation3, SymmetricEigen, Unit, UnitQuaternion, Vector3, Vector6};
use std::collections::{BTreeMap, VecDeque};
use std::ffi::{CString, c_char, c_int, c_void};
use std::time::Instant;

const INI: &str = include_str!("../../docs/rtabmap_orig.ini");

/// cpp/rtab.cc OdomRes 와 같은 배치
#[repr(C)]
struct OdomRes {
    ok: i32,
    lost: i32,
    features: i32,
    inliers: i32,
    has_cov: i32,
    t: [f64; 12],
    cov: [f64; 36],
}

unsafe extern "C" {
    fn rs_new(n: c_int, keys: *const *const c_char, vals: *const *const c_char, intermediate: *mut c_int, det_rate: *mut f32) -> *mut c_void;
    fn rs_free(h: *mut c_void);
    fn rs_failed(h: *mut c_void) -> c_int;
    fn rs_reset(h: *mut c_void);
    fn rs_thread_cpu_ms() -> f64;
    fn rs_frame(h: *mut c_void, color: *const u8, is_rgb: c_int, depth_mm: *const u16, w: c_int, hh: c_int, fx: f64, fy: f64, cx: f64, cy: f64, local: *const f64, t: f64, id: c_int);
    fn rs_odom(h: *mut c_void, o: *mut OdomRes);
    fn rs_odom_accept(h: *mut c_void);
    fn rs_odom_reset(h: *mut c_void, t: *const f64);
    fn rs_odom_pose(h: *mut c_void, t: *mut f64);
    fn rs_keep_good(h: *mut c_void);
    fn rs_drop_good(h: *mut c_void);
    fn rs_scan(h: *mut c_void, good: c_int) -> c_int;
    fn rs_scan_free(h: *mut c_void, id: c_int);
    fn rs_scan_points(h: *mut c_void, id: c_int, buf: *mut f32, cap: c_int) -> c_int;
    fn rs_icp(h: *mut c_void, from: c_int, to: c_int, g: *const f64, t: *mut f64, inl: *mut f32, cplx: *mut f32, msg: *mut c_char, cap: c_int) -> c_int;
    fn rs_ref_add(h: *mut c_void, key: c_int);
    fn rs_ref_drop(h: *mut c_void, key: c_int);
    fn rs_reloc(h: *mut c_void, key: c_int, t: *mut f64, inliers: *mut c_int, cov: *mut f64, msg: *mut c_char, cap: c_int) -> c_int;
    fn rs_snapshot(h: *mut c_void);
    fn rs_process(h: *mut c_void, has_pose: c_int, pose: *const f64, cov: *const f64, node: c_int);
    fn rs_last_id(h: *mut c_void) -> c_int;
    fn rs_loop_id(h: *mut c_void) -> c_int;
    fn rs_stats(h: *mut c_void, prox: *mut f32, loop_inl: *mut f32);
    fn rs_map_corr(h: *mut c_void, t: *mut f64) -> c_int;
    fn rs_new_map(h: *mut c_void) -> c_int;
    fn rs_poses(h: *mut c_void, ids: *mut c_int, t: *mut f64, cap: c_int) -> c_int;
    fn rs_stamp(h: *mut c_void, id: c_int, t: *mut f64) -> c_int;
    fn rs_link(h: *mut c_void, from: c_int, to: c_int, t: *mut f64) -> c_int;
    fn rs_working_id(h: *mut c_void) -> c_int;
    fn rs_revert(h: *mut c_void, cur: c_int, c0: *const f64);
    fn rs_set_imu(h: *mut c_void, r_ci: *const f64);
    fn rs_imu(h: *mut c_void, t: f64, gx: f64, gy: f64, gz: f64, ax: f64, ay: f64, az: f64) -> c_int;
    fn rs_imu_body(h: *mut c_void, t: *mut f64);
    fn rs_gravity(h: *mut c_void, q: *const f64);
    fn rs_tf_mul(a: *const f64, b: *const f64, o: *mut f64);
    fn rs_tf_inv(a: *const f64, o: *mut f64);
    fn rs_tf_interp(a: *const f64, t: f32, b: *const f64, o: *mut f64);
}

/// 3×4 강체 변환(행 우선, RTAB-Map Transform 과 같은 배치). 모두 0 = 없음(null)
#[derive(Clone, Copy, Debug, PartialEq)]
struct Tf([f64; 12]);

impl Tf {
    const NULL: Tf = Tf([0.0; 12]);
    const ID: Tf = Tf(crate::stream::IDENTITY);
    fn is_null(&self) -> bool {
        self.0.iter().all(|v| *v == 0.0)
    }
    fn r(&self, i: usize, j: usize) -> f64 {
        self.0[i * 4 + j]
    }
    fn tv(&self) -> Vector3<f64> {
        Vector3::new(self.0[3], self.0[7], self.0[11])
    }
    fn rm(&self) -> Matrix3<f64> {
        Matrix3::from_fn(|i, j| self.r(i, j))
    }
    /// 원소는 float 로(RTAB-Map Transform::fromEigen3d)
    fn from_rt(r: &Matrix3<f64>, t: &Vector3<f64>) -> Tf {
        let mut o = [0.0; 12];
        for i in 0..3 {
            for j in 0..3 {
                o[i * 4 + j] = r[(i, j)] as f32 as f64;
            }
            o[i * 4 + 3] = t[i] as f32 as f64;
        }
        Tf(o)
    }
    /// 곱 · 역 · 보간은 RTAB-Map Transform 으로(float, 곱할 때 회전 정규화): 깊이 다리 ICP 결과가 추측의 작은 차이에도 바뀌어 원본 계산과 맞춤. null 이 끼면 null
    fn mul(&self, b: &Tf) -> Tf {
        let mut o = Tf::NULL;
        // SAFETY: 12 칸 배열 셋
        unsafe { rs_tf_mul(self.0.as_ptr(), b.0.as_ptr(), o.0.as_mut_ptr()) };
        o
    }
    fn inv(&self) -> Tf {
        let mut o = Tf::NULL;
        // SAFETY: 12 칸 배열 둘
        unsafe { rs_tf_inv(self.0.as_ptr(), o.0.as_mut_ptr()) };
        o
    }
    fn rot(&self) -> Tf {
        Tf::from_rt(&self.rm(), &Vector3::zeros())
    }
    /// 이동 길이(Transform::getNorm, float)
    fn norm(&self) -> f64 {
        let [x, y, z] = [self.0[3] as f32, self.0[7] as f32, self.0[11] as f32];
        (x * x + y * y + z * z).sqrt() as f64
    }
    /// 두 위치 거리(Transform::getDistance, float)
    fn dist(&self, b: &Tf) -> f64 {
        let [x, y, z] = [(self.0[3] - b.0[3]) as f32, (self.0[7] - b.0[7]) as f32, (self.0[11] - b.0[11]) as f32];
        (x * x + y * y + z * z).sqrt() as f64
    }
    /// 회전 각(°). null 은 120°(RTAB-Map 식 그대로)
    fn rot_deg(&self) -> f64 {
        ((self.r(0, 0) + self.r(1, 1) + self.r(2, 2) - 1.0) / 2.0).clamp(-1.0, 1.0).acos().to_degrees()
    }
    /// self 에서 b 쪽으로 t 만큼(회전 slerp · 이동 선형, Transform::interpolate)
    fn interpolate(&self, t: f64, b: &Tf) -> Tf {
        let mut o = Tf::NULL;
        // SAFETY: 12 칸 배열 셋
        unsafe { rs_tf_interp(self.0.as_ptr(), t as f32, b.0.as_ptr(), o.0.as_mut_ptr()) };
        o
    }
    /// roll · pitch · yaw(°, pcl::getTranslationAndEulerAngles)
    fn rpy_deg(&self) -> [f64; 3] {
        [self.r(2, 1).atan2(self.r(2, 2)).to_degrees(), (-self.r(2, 0)).asin().to_degrees(), self.r(1, 0).atan2(self.r(0, 0)).to_degrees()]
    }
}

impl std::ops::Mul for Tf {
    type Output = Tf;
    fn mul(self, b: Tf) -> Tf {
        Tf::mul(&self, &b)
    }
}

/// 3×3 대칭 행렬 고윳값(오름차순)과 그 고유벡터(열)
/// 깊이 점구름(몸체 축, 점마다 x y z nx ny nz)에서 가장 큰 수평면의 위쪽 법선. up = 지금 자세가 보는 위(몸체 축).
/// 후보 = 법선이 up 과 40° 안이고 카메라보다 0.25 m 넘게 아래인 점(바닥 · 책상 윗면), 3 점 RANSAC(3 cm, 80 번) 뒤 맞은 점 PCA.
/// 맞은 점 80 개 · 후보의 40 % 넘고 up 과 35° 안일 때만(손에 든 카메라는 20° 넘게 숙인 채 시작하기도 함: 실시간 D435 에서 20.3°, 벽은 90° 가까이 다름)
fn level_plane(pts: &[f32], up: &Vector3<f64>) -> Option<Vector3<f64>> {
    let cos40 = 40f64.to_radians().cos();
    let mut c: Vec<Vector3<f64>> = Vec::new();
    for p in pts.chunks_exact(6) {
        let (x, n) = (Vector3::new(p[0] as f64, p[1] as f64, p[2] as f64), Vector3::new(p[3] as f64, p[4] as f64, p[5] as f64));
        if n.iter().all(|v| v.is_finite()) && n.dot(up).abs() > cos40 && x.dot(up) < -0.25 {
            c.push(x);
        }
    }
    if c.len() < 80 {
        return None;
    }
    let mut seed: u64 = 0x9e37_79b9_7f4a_7c15 ^ c.len() as u64;
    let mut rnd = |m: usize| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) as usize) % m
    };
    let (mut best, mut best_n) = (0usize, Vector3::zeros());
    let mut best_d = 0.0;
    for _ in 0..80 {
        let (a, b, d) = (c[rnd(c.len())], c[rnd(c.len())], c[rnd(c.len())]);
        let Some(n) = (b - a).cross(&(d - a)).try_normalize(1e-9) else { continue };
        if n.dot(up).abs() < cos40 {
            continue;
        }
        let k = c.iter().filter(|x| (n.dot(x) - n.dot(&a)).abs() < 0.03).count();
        if k > best {
            (best, best_n, best_d) = (k, n, n.dot(&a));
        }
    }
    if best < 80 || (best as f64) < 0.4 * c.len() as f64 {
        return None;
    }
    let inl: Vec<&Vector3<f64>> = c.iter().filter(|x| (best_n.dot(x) - best_d).abs() < 0.03).collect();
    let m = inl.iter().fold(Vector3::zeros(), |s, x| s + **x) / inl.len() as f64;
    let cov = inl.iter().fold(Matrix3::zeros(), |s, x| s + (**x - m) * (**x - m).transpose());
    let e = SymmetricEigen::new(cov);
    let i = (0..3).min_by(|&a, &b| e.eigenvalues[a].total_cmp(&e.eigenvalues[b])).unwrap();
    let mut n: Vector3<f64> = e.eigenvectors.column(i).into_owned();
    if n.dot(up) < 0.0 {
        n = -n;
    }
    (n.angle(up) < 35f64.to_radians()).then_some(n)
}

fn sym_eig(m: &Matrix3<f64>) -> ([f64; 3], [Vector3<f64>; 3]) {
    let e = SymmetricEigen::new(*m);
    let mut idx = [0usize, 1, 2];
    idx.sort_by(|&a, &b| e.eigenvalues[a].total_cmp(&e.eigenvalues[b]));
    (idx.map(|i| e.eigenvalues[i]), idx.map(|i| e.eigenvectors.column(i).into_owned()))
}

/// 점-면 ICP 정보 행렬(점구름 자기 좌표, 점당)
struct IcpInfo {
    /// 회전 블록에서 이동을 지운(Schur) 행렬 · 이동 블록: 고윳값(m² · 합 1)이 작은 축은 ICP 가 잡지 못함(벽 하나 + 바닥 = 벽을 따라가는 방향)
    s: Matrix3<f64>,
    htt: Matrix3<f64>,
}

fn icp_info(pts: &[f32]) -> IcpInfo {
    let mut h = Matrix6::<f64>::zeros();
    let mut m = 0usize;
    for p in pts.chunks_exact(6) {
        let x = Vector3::new(p[0] as f64, p[1] as f64, p[2] as f64);
        let n = Vector3::new(p[3] as f64, p[4] as f64, p[5] as f64);
        if !n.iter().all(|v| v.is_finite()) || n.norm_squared() < 0.5 {
            continue;
        }
        let c = x.cross(&n);
        let j = Vector6::new(c[0], c[1], c[2], n[0], n[1], n[2]);
        h += j * j.transpose();
        m += 1;
    }
    if m < 10 {
        return IcpInfo { s: Matrix3::zeros(), htt: Matrix3::zeros() };
    }
    h /= m as f64;
    let htt: Matrix3<f64> = h.fixed_view::<3, 3>(3, 3).into_owned();
    let hrr: Matrix3<f64> = h.fixed_view::<3, 3>(0, 0).into_owned();
    let hrt: Matrix3<f64> = h.fixed_view::<3, 3>(0, 3).into_owned();
    let htr: Matrix3<f64> = h.fixed_view::<3, 3>(3, 0).into_owned();
    let inv = (htt + Matrix3::identity() * 1e-3).try_inverse().unwrap_or_else(Matrix3::zeros);
    IcpInfo { s: hrr - hrt * inv * htr, htt }
}

struct Ref {
    key: i32,
    /// 위치 추적 좌표
    pose: Tf,
    t: f64,
}

/// 되돌린 루프 하나가 말하는 지도 보정 바뀜 X = C1·C0⁻¹(same = 같은 조각 안 루프, 아니면 맡은 조각 → 믿는 지도)
struct JoinHyp {
    t: f64,
    same: bool,
    x: Tf,
    inl: f32,
}

/// 깊이 다리: 위치 추적을 놓친 동안 깊이 점구름 ICP(점-면)로 놓치기 직전 장면부터 위치를 이어 감(위치 추적 좌표)
struct Bridge {
    /// on = 이어 가는 중, ok = 지금까지 모든 단계가 믿을 만함
    on: bool,
    ok: bool,
    /// 기준 장면 점구름(연결부 번호, 0 = 없음)과 그 위치
    key: i32,
    key_pose: Tf,
    /// 마지막으로 이은 위치, 마지막 단계 움직임과 그 시간(초, 등속 추측은 시간에 비례)
    pose: Tf,
    vel: Tf,
    vel_dt: f64,
    /// 놓치기 직전 0.5 초 평균 움직임 · 그 장면 간격(깊이가 못 맞춘 단계의 추측: 흔들린 ICP 단계 속도보다 고름)
    vel0: Tf,
    vel0_dt: f64,
    /// 마지막 믿는 장면 시각, 마지막으로 이은 장면 시각
    t0: f64,
    t_last: f64,
    steps: i32,
    keys: i32,
    inl_min: f32,
    rot_min: f32,
    cplx_min: f32,
    /// 깊이가 못 맞춘 단계를 등속 추측으로 넘긴 수 · 시간(초)
    n_extrap: i32,
    extrap: f64,
    /// 믿지 못하게 된 까닭
    why: String,
}

impl Default for Bridge {
    fn default() -> Self {
        Bridge { on: false, ok: false, key: 0, key_pose: Tf::NULL, pose: Tf::NULL, vel: Tf::NULL, vel_dt: 1.0 / 30.0, vel0: Tf::NULL, vel0_dt: 1.0 / 30.0, t0: -1.0, t_last: -1.0, steps: 0, keys: 0, inl_min: 1.0, rot_min: 1e9, cplx_min: 1.0, n_extrap: 0, extrap: 0.0, why: String::new() }
    }
}

/// 위치 추적 정보(받아들인 것): 놓침 · 특징점 · 맞은 점 · 공분산(6×6, 없으면 None)
#[derive(Clone)]
struct Info {
    lost: bool,
    features: i32,
    inliers: i32,
    cov: Option<[f64; 36]>,
}

impl Info {
    /// 위치 추적이 다시 시작한 장면(공분산 9999)
    fn restarted(&self) -> bool {
        self.cov.is_some_and(|c| c[0] >= 9999.0)
    }
}

/// 10 초 통계 창
#[derive(Default)]
struct Win {
    t0: Option<f64>,
    odom: f64,
    odom_max: f64,
    slam: f64,
    slam_max: f64,
    n: i64,
    n_slam: i64,
    feat: i64,
    inl: i64,
    lost: i64,
}

/// 장면 하나의 결과
#[derive(Default)]
struct Out {
    flags: u32,
    map_id: u32,
    anchor: u32,
    looped: bool,
    features: i32,
    inliers: i32,
    t: [f64; 12],
    odom_ms: f64,
    slam_ms: f64,
}

/// 원본 RTAB-Map 을 부르며 놓침 · 깊이 다리 · 루프 문턱 · 맡아 둠을 정함
struct Logic {
    h: *mut c_void,
    intermediate: bool,
    detection_rate: f32,
    /// true: 놓치면 그 장면에서 바로 위치 추적을 다시 시작해 새 지도 조각을 엶(RTAB-Map Odom/ResetCountdown=1 과 같음, 깊이 다리 · 다시 잡기 없음).
    /// false: 깊이 다리 · 다시 잡기(아래 값들). 연구실 트롤리 재생(카메라만, 15 Hz): true 는 새 지도 11–16 번에 출발점으로 돌아온 400 초에야
    /// 한 번 다시 이어짐(그동안 지도가 끊김), false 는 새 지도 0 번(놓침 7 번 모두 깊이 다리로 같은 지도). 끝 지도 오차는 0.87–1.04 m 로 비슷
    reset_now: bool,
    /// IMU 없이(카메라만) 지도에 넘기는 위치를 바닥 · 책상 같은 가장 큰 수평면으로 수평 맞춤: 지도 노드마다 깊이 점구름에서 수평면 법선(= 위)을 재
    /// 지금 자세의 위와 어긋난 만큼 lvl_gain(한 번에 lvl_max_deg° 까지, 첫 측정은 다)씩 카메라 위치를 중심으로 돌리고, 같은 위를 노드의 중력 링크로
    /// 붙여 루프 클로저 최적화(GTSAM attitude)가 지난 노드 기울기도 고치게 함. 연구실 트롤리 재생(카메라만): 수평 맞춤 없이는 두 번째 방에서
    /// 카메라 높이가 0.9 m → 1.5–3.7 m 로 올라감(지도가 20° 넘게 기욺, 앞뒤 기울기 표류가 쌓이고 루프는 돌아와야 고침).
    /// 켜져 있으면 장면에 GRAVITY 를 붙여 받는 쪽이 그대로 수평으로 씀(받는 쪽 첫 장면 똑바름 가정 · 바닥 기울기 고침을 겹쳐 하면
    /// 같은 재생에서 지도 속 카메라가 22–29° 기울고 카메라 높이 평면이 4° 기욺)
    level_on: bool,
    lvl_gain: f64,
    lvl_max_deg: f64,
    /// 위치 추적 좌표 → 수평 맞춘 좌표(지도에 넘기는 위치 = level × 위치 추적 위치), 잰 수 · 어긋남 최대(°) · 고친 합(°)
    level: Tf,
    n_level: i64,
    lvl_err_max: f64,
    lvl_fix_sum: f64,
    /// 루프 클로저 · 조각 붙이기를 RTAB-Map 이 받은 대로 받음(그래프 최적화 오차 RGBD/OptimizeMaxError 로만 거름). false 면 아래 루프 문턱.
    /// 연구실 트롤리 재생: 루프 문턱은 루프 17 개를 되돌렸고, 받은 대로 받아도 끝 지도 오차는 같음(1.07 → 1.04 m)
    rtab_loops: bool,
    /// 놓친 뒤 이 시간(초) 동안은 같은 지도에서 다시 잡기만 시도(맡아 둔 지도에서도 이만큼 기다린 뒤 새 지도)
    reloc_wait: f64,
    /// 맡은 지도를 루프 하나로 믿는 지도에 붙이는 것은 마지막 믿는 장면에서 이 시간(초) 안에 새 지도를 연 것만(오래 놓치면 그동안 돈 각도를 몰라 임시 위치가 틀림)
    gap_join: f64,
    /// 맞은 점 join_inl_lo 개 · join_n_lo 개 합의로 맡은 조각을 붙이는 것은 이 시간(초) 안에 놓친 조각만(보드 실시간 놓침은 1.3–2.7 초.
    /// 트롤리 196 초 놓친 조각이 맞은 점 183 인 반복 구조 루프 6 개로 틀리게 붙어 가짜 지도 9.1 %)
    gap_agree: f64,
    /// 여러 루프가 같은 옮김을 말하면 받음(옮김 크기 · 놓친 시간과 상관없이, 같은 조각 안 루프 · 맡은 조각 붙이기 각각): join_win 초 안에 맞은 점 join_inl 개 넘는
    /// 루프가 연이어 join_n 개, 지금 위치에서 서로 join_m m · join_deg° 안. 반복 구조(트롤리 선반)의 틀린 루프도 서로 맞지만 맞은 점이 적음(트롤리 되돌린 루프 최대 232, 실시간 진짜 297–587).
    /// 맞은 점이 join_inl_lo 개 넘는 루프는 연이어 join_n_lo 개 같으면 받음(보드 실시간: 바닥을 보다 놓친 조각이 맞은 점 230–244 인 루프 15 개가 0.42 m · 51.8° 로 같은 옮김을 말했으나 되돌려 노란색으로 남음)
    join_win: f64,
    join_m: f64,
    join_deg: f64,
    join_inl: f32,
    join_inl_lo: f32,
    join_n: i32,
    join_n_lo: i32,
    /// 깊이 확인: 다른 조각을 잇는 루프(맡은 조각 붙이기 · 맡은 조각끼리) · 같은 조각 안에서 지금 위치를 0.1 m · 5° 넘게 옮기는 루프는, 두 노드 깊이 점구름을 루프 옮김에서 시작해
    /// ICP 로 맞춘 결과가 루프 옮김과 geo_m · geo_deg 안이고 ICP 맞은 비율이 geo_inl 넘을 때만 받음(확인 못 하면 받지 않음).
    /// demo1205(손으로 흔든 책상, 4 번씩 재생): 확인 없이 2 번이 이중 지도(다시 본 쌍 24–29 % 가 20 cm 넘게 어긋남), 확인하면 4 번 모두 0 %.
    /// 맡은 조각끼리도 확인 없이 받으면 0.4 m · 17° 어긋난 루프가 들어가 나중에 붙을 때 지도를 끌어감(ir_off2). 트롤리 · 강의실 녹화는 결과 같음(docs/pose_issues.md "깊이로 루프 확인")
    geo_m: f64,
    geo_deg: f64,
    geo_inl: f32,
    /// 깊이 확인을 통과하고 ICP 복잡도가 이 값 넘는(점구름이 회전 · 이동을 다 정함) 같은 조각 안 루프는 지금 위치 옮김 크기 문턱(0.3 m · 10° + 지나온 길)을 넘어도 받음.
    /// desk1207a: 문 쪽을 보다 빠르게 돌린 뒤 다시 본 78.2 초 루프가 깊이로 2 cm · 0.5° 안(복잡도 0.71)인데 14° 를 옮겨야 해 되돌려져, 65–80 초 장면이 10–16 cm 어긋난 채 남음
    geo_cx: f32,
    /// 맞은 점이 이 수 아래인 루프는 옮김이 작아도 깊이 확인을 거침(desk1207a: 맞은 점 30 · ICP 실패 루프, 36 · 깊이 9 cm 어긋난 루프가 옮김이 작다는 까닭으로 들어감)
    geo_need_inl: f32,
    /// 평평한 장면(ICP 복잡도 jv_cx 아래)은 깊이 확인을 이동만으로: 면 안쪽 회전을 ICP 가 정하지 못함. 맞은 점 이 수 넘는 루프만
    /// (desk1207b: 시작 자리 모니터 앞으로 돌아와 맞은 점 310 루프가 깊이로 이동 4 cm 안인데 회전 5.9° 어긋남으로 5 초 동안 되돌려져, 받는 순간 z 가 16 cm 뚝 떨어짐)
    geo_flat_inl: f32,
    /// 맡은 조각 붙이기 느슨한 확인: 깊이 확인이 jl_m · jl_deg 안(맞은 비율 geo_inl 넘음)이고 맞은 점 jl_inl 넘는 루프가 연이어 jl_n 개 같은 옮김이면 받음.
    /// 놓친 뒤 시작 자리에 다시 올려 둘 때 처음과 조금 다른 자리 · 방향이면 두 점구름이 덜 겹쳐 ICP 회전이 13–17° 어긋남(desk1206b: 맞은 점 70 루프 10 개가 0.74 m · 62.6° 로 같은 옮김)
    jl_m: f64,
    jl_deg: f64,
    jl_inl: f32,
    jl_n: i32,
    /// 놓친 지 이 시간(초) 안인 조각만(demo1205: 38 초 맡은 조각은 깊이로도 맞는 루프 3 개로 붙여도 조각 안이 틀어져 있어 18–62 % 가 이중 지도)
    jl_gap: f64,
    /// 깊이로 확인할 수 없는 장면(ICP 복잡도 jv_cx 아래: 책상 면처럼 평평해 회전이 70–160° 로 튐)의 맡은 조각 붙이기: 맞은 점 jl_inl 넘는 루프가
    /// 연이어 jv_n 개 jv_m m · jv_deg° 안의 같은 옮김이면 받음(jl_gap 안에 놓친 조각만. 보드 실시간: 시작 자리로 돌아와 맞은 점 80–155 루프 12 개가 0.22 m · 35.6° 로 같은 옮김).
    /// 같은 조각 안 루프도 ICP 가 된 장면이면 같게(desk1207b: 시작 자리 책상으로 돌아와 맞은 점 300 넘는 루프 20 개가 0.37 m · 5° 로 같은 옮김인데 깊이 확인이 회전 5.9° 어긋남으로 모두 되돌려 두 겹)
    jv_cx: f32,
    /// 같은 조각 안 루프는 맞은 점 jv_inl_same 넘고 ICP 복잡도 jv_cx_same 아래면 평평한 장면 합의에 셈(desk1206c 270–285 초: 다시 붙은 뒤 맞은 점 48–54 ·
    /// 복잡도 0.13 · 0.25 루프가 두 기준 노드에서 0.06 m · 16.5° 로 같은 옮김인데 받지 못해 끝 장면이 두 겹)
    jv_inl_same: f32,
    jv_cx_same: f32,
    jv_n: i32,
    /// 같은 조각 안 루프 · 근처 링크가 깊이 확인을 지나고(geo) 맞은 점 geo_agree_inl 넘는 것이 연이어 geo_n 개(join_m · join_deg 안) 같은 옮김이면
    /// 옮김이 커도 받음(보드 실시간: 위를 보다 놓친 뒤 1.4 초 전 장면에 맞은 점 50 으로 45° 틀리게 다시 잡고, 깊이 확인 1–2 cm 로 맞은
    /// 근처 링크 3 개가 0.83–0.89 m · 47° 로 같은 옮김을 말했으나 맞은 점이 적어 모두 되돌려 지도가 두 겹)
    geo_agree_inl: f32,
    geo_n: i32,
    /// 위 합의에 세는 깊이 확인 문턱(m, °): 시작 자리로 돌아와 맞은 점 53–69 루프 7 개가 0.08 m · 8–12° 고침을 말하고 깊이 확인이
    /// 0.06 m · 3.3–3.8° 로 geo_m · geo_deg 를 조금 넘어 모두 되돌려 위치가 흔들렸음(보드 실시간 rec1208c)
    geo_agree_m: f64,
    geo_agree_deg: f64,
    /// 위 합의에 세는 ICP 맞은 비율 문턱: 평평한 시작 자리(모니터 앞, 복잡도 0.17)로 돌아와 맞은 점 79–92 루프 8 개가 0.45 m · 13–15° 고침을 말하고
    /// 깊이 확인이 1–2 cm · 2.6–3.5° 로 맞았는데 두 점구름이 덜 겹쳐 맞은 비율 0.27 이라 8 초 동안 되돌려 지도가 두 겹(보드 실시간, IMU 없음)
    geo_agree_vinl: f32,
    jv_m: f64,
    jv_deg: f64,
    /// 깊이 다리 한 단계가 이 속도(m/s · °/s)를 넘게 옮기면 잘못 맞춘 것으로 보고 잇지 않음
    br_v: f64,
    br_w: f64,
    /// 장면 사이가 이 시간(초)을 넘게 빈 뒤(녹화 빈틈) 놓치면 기다리지 않고 바로 새 지도(지도 전체 루프 클로저로 찾음)
    gap_wait: f64,
    /// 장면 사이 위치가 이 속도(m/s)를 넘게 옮겨지면 잘못 맞춘 것으로 보고 놓침 처리(손에 든 카메라)
    max_speed: f64,
    /// 위치 추적 맞은 점이 이 수 아래인 장면은 위치만(지도 · 물체에 넣지 않음): 빠르게 돌려 번진 장면은 맞은 점 20–60 으로 위치가 틀린 채 지나가
    /// 그 깊이가 같은 면을 두 겹으로 남김(desk1206: 51 · 59.7 초 장면이 1.5 m 어긋나게 쌓임, 맞은 점 80 아래는 전체의 5 %)
    unc_inl: i32,
    /// 그런 장면 뒤 이 시간(초)까지도 위치만: 놓치기 전 맞은 점 30–70 · 100 넘는 장면이 번갈아 나오는 동안 100 넘는 장면도 틀린 위치(desk1206c 253 초)
    unc_hold: f64,
    /// 이 시각까지 위치만
    unc_until: f64,
    /// 흔들리는 구간: 최근 unc_win 초 안에 맞은 점 unc_inl 아래 장면이 unc_n 개 이상이면 그 동안 장면도 위치만. 놓치기 전 맞은 점 80 아래 장면이
    /// 1 초 넘게 띄엄띄엄 나오고 그 사이 장면은 틀린 위치(desk1207a: 19 · 20 · 21 · 22 초에 하나씩, 22 초 장면이 1.2 m 어긋나게 쌓인 뒤 25 초에 놓침)
    unc_win: f64,
    unc_n: usize,
    /// 맞은 점 unc_inl 아래 장면 시각(최근 unc_win 초)
    unc_low: VecDeque<f64>,
    /// 깊이 다리: br_max 초 안에 위치 추적이 다시 시작하고, 모든 단계에서 ICP 맞은 비율 ≥ br_inl · 방향(위 축 회전) 정보 ≥ br_rot(m², 점당) · 구조 복잡도 ≥ br_cplx 이면 그 위치에서 같은 지도로 이어 감.
    /// 정보 행렬 고윳값이 br_weak_rot(회전, m²) · br_weak_t(이동, 합 1 비율)보다 작은 축은 추측에 묶음. 추측 = 회전 등속 · 이동은 등속 × br_tv(0 = 멈춤:
    /// 놓치기 직전 흔들린 장면의 이동 속도가 틀려 등속이면 1.1 초 다리 이동 오차 0.64 m, 멈춤이면 0.26 m)
    br_max: f64,
    /// 다리 기준이 되는 마지막 위치 장면이 이보다 오래되면(초) 다리를 열지 않음. 실시간 재생 · 바쁜 보드에서 장면이 0.5 초 넘게 밀린 뒤 놓치면
    /// 다리 없이 바로 새 지도를 열었음(트롤리 재생 장면 5710)
    br_age: f64,
    br_inl: f32,
    br_rot: f32,
    /// 트롤리 복도(한 방향 벽뿐)에서 복잡도 0.007–0.010 인 다리는 이동을 0.57 m 틀림, 0.047 은 0.27 m, 실시간 방 0.30–0.73
    br_cplx: f32,
    br_weak_rot: f64,
    br_weak_t: f64,
    br_tv: f64,
    /// 깊이가 못 맞춘 단계(ICP 실패 · 맞은 비율 · 구조 · 속도 문턱: 맨 벽 · 빈 복도)는 등속 추측으로 넘기고 다리를 이어 감(br_max 초 안이면 새 지도를 열지 않음).
    /// 그렇게 넘긴 시간만큼 이어 붙인 자리의 불확실성을 br_ex_m(m/초) · br_ex_deg(°/초) 더 키워 루프 클로저가 고칠 수 있게 함.
    /// 트롤리 재생(카메라만): 맨 벽 앞에서 40°/s 로 돌며 놓친 1.5 초 다리가 0.9 초까지 정답 회전과 5° 안으로 따라가다 한 장면 ICP 가 벽을 따라
    /// 0.42 m 미끄러져 다리 전체를 버리고 새 지도를 열었고, 그 지도는 230 초 뒤에야 처음 다시 본 자리에서 이어질 수 있었음
    br_ex_m: f64,
    br_ex_deg: f64,
    optical: Tf,
    // 아래는 리셋 때 처음으로
    refs: VecDeque<Ref>,
    ref_key: i32,
    ref_next: usize,
    lost_since: f64,
    good_t0: f64,
    good_t1: f64,
    prev_stamp: f64,
    last_t: f64,
    held_gap: f64,
    /// 첫 장면 시각(로그의 초)
    t_first: f64,
    restart: bool,
    fresh: bool,
    anchored: bool,
    lost_gap: bool,
    good_id: i32,
    held_last: i32,
    /// 직전에 믿은 위치 추적 위치와 시각(속도 검사)
    prev_pose: Tf,
    prev_t: f64,
    /// 깊이 다리 기준: 마지막으로 위치가 나온 장면의 깊이(연결부에 남김) · 위치 · 장면당 움직임 · 최근 0.6 초 위치(등속 추측)
    has_good_depth: bool,
    good_pose: Tf,
    good_vel: Tf,
    good_hist: VecDeque<(f64, Tf)>,
    good_t: f64,
    br: Bridge,
    /// 놓친 뒤 위치 추적을 이은 위치에서(지도 보정 없이) 다시 시작해 둠
    br_reset: bool,
    n_br: i64,
    n_br_join: i64,
    n_br_step: i64,
    /// 깊이 다리 한 장면 시간(벽시계 · 이 스레드 CPU)
    br_ms: f64,
    br_ms_max: f64,
    br_cpu: f64,
    br_cpu_max: f64,
    n_fast: i64,
    map_id: u32,
    prev_corr: Tf,
    /// 지난 노드 뒤 가장 큰 위치 추적 공분산
    cov_acc: Option<[f64; 36]>,
    /// 지난 노드 뒤 가장 적은 위치 추적 맞은 점. unc_inl 아래면 노드 링크 공분산을 (unc_inl / 이 수)² 배(최대 cov_weak_max): 빠르게 돌려 번진 구간의 위치 추적을
    /// 덜 믿어 루프가 그 구간에서 어긋남을 고침(desk1207a: 74–77 초 맞은 점 27–56 구간이 30–50 cm 틀렸는데 루프 고침이 고르게 나뉘어 문 쪽 지도가 두 겹)
    inl_min: i32,
    cov_weak_max: f64,
    /// 보낸 노드 위치(지도 몸체 축)
    sent_nodes: BTreeMap<i32, Tf>,
    /// 맡아 둔 노드 id → 그 노드를 기준으로 맡긴 장면 수
    held_nodes: BTreeMap<i32, i64>,
    /// 맡은 조각 → 믿는 지도 가설(맡은 좌표가 지도 보정으로 바뀌면 같이 옮김)
    hyps: VecDeque<JoinHyp>,
    /// 맡은 조각 붙이기 가설 중 깊이 확인이 느슨하게 맞은 것(jl_m · jl_deg 안)
    loose: VecDeque<JoinHyp>,
    /// 맡은 조각 붙이기 가설 중 깊이로 확인할 수 없는 것(jv_cx)
    flat: VecDeque<JoinHyp>,
    /// 같은 조각 안 깊이 확인을 지난 루프 · 근처 링크(geo_n)
    geos: VecDeque<JoinHyp>,
    /// 깊이 다리 뒤 첫 노드 id → 다리 불확실성(m, °): 루프 문턱이 그만큼 더 받아 줌
    br_nodes: BTreeMap<i32, (f64, f64)>,
    /// 지도 노드 id → 깊이 점구름(연결부 번호): 루프를 깊이로 확인
    node_scans: BTreeMap<i32, i32>,
    br_sig: (f64, f64),
    br_sig_pending: bool,
    /// 이번 장면의 그래프 블록(새로 생기거나 움직인 노드)
    upd: Vec<GraphNode>,
    /// IMU: 켬 · 위치 추적 방향 × IMU 몸체 방향⁻¹(믿는 장면마다 갱신, 놓친 뒤 다시 시작할 때 방향을 IMU 로 이어 받음) · 넣은 표본 수
    imu_on: bool,
    imu_off: Tf,
    n_imu: i64,
    win: Win,
    n_reloc_try: i64,
    n: i64,
    n_lost: i64,
    n_newmap: i64,
    n_loop: i64,
    n_corr: i64,
    n_reloc: i64,
    n_held: i64,
    n_joined: i64,
    n_gated: i64,
}

impl Logic {
    fn new(h: *mut c_void, intermediate: bool, detection_rate: f32) -> Logic {
        Logic {
            h,
            intermediate,
            detection_rate,
            reset_now: false,
            level_on: true,
            lvl_gain: 0.3,
            lvl_max_deg: 2.0,
            level: Tf::ID,
            n_level: 0,
            lvl_err_max: 0.0,
            lvl_fix_sum: 0.0,
            rtab_loops: true,
            reloc_wait: 1.0,
            gap_join: 2.0,
            gap_agree: 3.0,
            join_win: 30.0,
            join_m: 0.2,
            join_deg: 5.0,
            join_inl: 250.0,
            join_inl_lo: 180.0,
            join_n: 3,
            join_n_lo: 6,
            geo_m: 0.05,
            geo_deg: 3.0,
            geo_inl: 0.4,
            geo_cx: 0.5,
            geo_need_inl: 60.0,
            geo_flat_inl: 150.0,
            jl_m: 0.1,
            jl_deg: 20.0,
            jl_inl: 60.0,
            jl_n: 3,
            jl_gap: 10.0,
            jv_cx: 0.2,
            jv_inl_same: 40.0,
            jv_cx_same: 0.3,
            jv_n: 6,
            geo_agree_inl: 50.0,
            geo_n: 3,
            geo_agree_m: 0.1,
            geo_agree_deg: 5.0,
            geo_agree_vinl: 0.25,
            jv_m: 0.05,
            jv_deg: 2.0,
            br_v: 1.5,
            br_w: 180.0,
            gap_wait: 0.3,
            max_speed: 5.0,
            unc_inl: 80,
            unc_hold: 1.0,
            unc_until: f64::NEG_INFINITY,
            unc_win: 3.0,
            unc_n: 3,
            unc_low: VecDeque::new(),
            br_max: 3.0,
            br_age: 1.0,
            br_inl: 0.3,
            br_rot: 0.02,
            br_cplx: 0.03,
            br_weak_rot: 0.02,
            br_weak_t: 0.1,
            br_tv: 0.0,
            br_ex_m: 0.5,
            br_ex_deg: 30.0,
            // OpenCV 카메라 축 → 몸체 축(CameraModel::opticalRotation)
            optical: Tf([0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0]),
            refs: VecDeque::new(),
            ref_key: 0,
            ref_next: 0,
            lost_since: -1.0,
            good_t0: -1.0,
            good_t1: -1.0,
            prev_stamp: 0.0,
            last_t: -1.0,
            held_gap: 0.0,
            t_first: -1.0,
            restart: false,
            fresh: true,
            anchored: true,
            lost_gap: false,
            good_id: -1,
            held_last: -1,
            prev_pose: Tf::NULL,
            prev_t: -1.0,
            has_good_depth: false,
            good_pose: Tf::NULL,
            good_vel: Tf::NULL,
            good_hist: VecDeque::new(),
            good_t: -1.0,
            br: Bridge::default(),
            br_reset: false,
            n_br: 0,
            n_br_join: 0,
            n_br_step: 0,
            br_ms: 0.0,
            br_ms_max: 0.0,
            br_cpu: 0.0,
            br_cpu_max: 0.0,
            n_fast: 0,
            map_id: 0,
            prev_corr: Tf::ID,
            cov_acc: None,
            inl_min: i32::MAX,
            cov_weak_max: 100.0,
            sent_nodes: BTreeMap::new(),
            held_nodes: BTreeMap::new(),
            hyps: VecDeque::new(),
            loose: VecDeque::new(),
            flat: VecDeque::new(),
            geos: VecDeque::new(),
            br_nodes: BTreeMap::new(),
            node_scans: BTreeMap::new(),
            br_sig: (0.0, 0.0),
            br_sig_pending: false,
            upd: Vec::new(),
            imu_on: false,
            imu_off: Tf::NULL,
            n_imu: 0,
            win: Win::default(),
            n_reloc_try: 0,
            n: 0,
            n_lost: 0,
            n_newmap: 0,
            n_loop: 0,
            n_corr: 0,
            n_reloc: 0,
            n_held: 0,
            n_joined: 0,
            n_gated: 0,
        }
    }

    /// 위치 추적과 지도를 처음부터(뷰어 리셋 · 지도가 작을 때 놓침)
    fn clear(&mut self) {
        // SAFETY: 살아 있는 핸들(아래 rs_* 모두 같음, 처리 루프 한 스레드)
        unsafe { rs_reset(self.h) };
        self.refs.clear();
        self.ref_next = 0;
        self.lost_since = -1.0;
        self.good_t0 = -1.0;
        self.good_t1 = -1.0;
        self.last_t = -1.0;
        self.prev_stamp = 0.0;
        self.restart = false;
        self.lost_gap = false;
        self.fresh = true;
        self.anchored = true;
        self.good_id = -1;
        self.held_last = -1;
        self.map_id = 0;
        self.prev_corr = Tf::ID;
        self.cov_acc = None;
        self.inl_min = i32::MAX;
        self.prev_pose = Tf::NULL;
        self.prev_t = -1.0;
        self.has_good_depth = false;
        self.good_pose = Tf::NULL;
        self.good_vel = Tf::NULL;
        self.good_hist.clear();
        self.good_t = -1.0;
        self.br = Bridge::default();
        self.br_reset = false;
        self.sent_nodes.clear();
        self.hyps.clear();
        self.loose.clear();
        self.flat.clear();
        self.br_nodes.clear();
        self.node_scans.clear();
        self.br_sig_pending = false;
        self.held_nodes.clear();
        self.upd.clear();
    }

    fn odom(&self) -> (Tf, Info) {
        let mut o = OdomRes { ok: 0, lost: 0, features: 0, inliers: 0, has_cov: 0, t: [0.0; 12], cov: [0.0; 36] };
        unsafe { rs_odom(self.h, &mut o) };
        (if o.ok != 0 { Tf(o.t) } else { Tf::NULL }, Info { lost: o.lost != 0, features: o.features, inliers: o.inliers, cov: (o.has_cov != 0).then_some(o.cov) })
    }

    fn odom_reset(&self, p: &Tf) {
        unsafe { rs_odom_reset(self.h, p.0.as_ptr()) };
    }

    fn map_corr(&self) -> Option<Tf> {
        let mut c = [0.0; 12];
        (unsafe { rs_map_corr(self.h, c.as_mut_ptr()) } != 0).then_some(Tf(c))
    }

    fn poses(&self) -> BTreeMap<i32, Tf> {
        let mut cap = 256usize;
        loop {
            let (mut ids, mut t) = (vec![0i32; cap], vec![0f64; cap * 12]);
            let k = unsafe { rs_poses(self.h, ids.as_mut_ptr(), t.as_mut_ptr(), cap as c_int) } as usize;
            if k <= cap {
                return (0..k).map(|i| (ids[i], Tf(t[i * 12..i * 12 + 12].try_into().unwrap()))).collect();
            }
            cap = k;
        }
    }

    fn last_id(&self) -> i32 {
        unsafe { rs_last_id(self.h) }
    }

    fn scan_points(&self, id: i32) -> Vec<f32> {
        let n = unsafe { rs_scan_points(self.h, id, std::ptr::null_mut(), 0) } as usize;
        let mut buf = vec![0f32; n * 6];
        unsafe { rs_scan_points(self.h, id, buf.as_mut_ptr(), n as c_int) };
        buf
    }

    /// 점구름 ICP: (맞은 옮김, ICP 맞은 비율, 구조 복잡도, 못 맞춘 까닭)
    fn icp(&self, from: i32, to: i32, g: &Tf) -> (Option<Tf>, f32, f32, String) {
        let (mut t, mut inl, mut cplx, mut msg) = ([0.0; 12], 0f32, 0f32, [0 as c_char; 256]);
        let ok = unsafe { rs_icp(self.h, from, to, g.0.as_ptr(), t.as_mut_ptr(), &mut inl, &mut cplx, msg.as_mut_ptr(), msg.len() as c_int) } != 0;
        (ok.then_some(Tf(t)), inl, cplx, cstr(&msg))
    }

    fn imu_body(&self) -> Tf {
        let mut t = [0.0; 12];
        unsafe { rs_imu_body(self.h, t.as_mut_ptr()) };
        Tf(t)
    }

    /// 놓친 뒤 새 지도를 여는 위치: 놓치기 전 위치 + (IMU 가 있으면) 놓친 동안 돈 만큼 돌린 방향. IMU 가 없으면 놓치기 전 방향 그대로
    fn restart_pose(&self) -> Tf {
        let mut p = [0.0; 12];
        unsafe { rs_odom_pose(self.h, p.as_mut_ptr()) };
        let p = Tf(p);
        if !self.imu_on || self.n_imu == 0 || self.imu_off.is_null() {
            return p;
        }
        let r = self.imu_off * self.imu_body();
        eprintln!("slam: 놓친 동안 IMU 로 {:.0}° 돎 → 그 방향으로 다시 시작", (p.rot().inv() * r).rot_deg());
        Tf::from_rt(&r.rm(), &p.tv())
    }

    /// 위치 추적을 p(위치 추적 좌표)에서 다시 시작. 다시 시작한 첫 장면이 새 지도를 열고 새 지도의 지도 보정은 단위 행렬로 시작하므로
    /// 지금 지도 보정 C 를 곱한 지도 좌표에서 시작해야 보내는 위치가 이어진다(C 를 빼면 새 지도가 C 만큼 어긋나 쌓임)
    fn restart_odom(&mut self, p: &Tf) {
        let c = self.map_corr().unwrap_or(Tf::ID);
        if c.norm() > 0.01 || c.rot_deg() > 0.5 {
            eprintln!("slam: 지도 보정 {:.2} m · {:.1}° 를 넣어 지도 좌표에서 다시 시작", c.norm(), c.rot_deg());
        }
        // 수평 맞춤 level 도 넣어 지도 좌표에서 시작하고 level 은 단위로(새 위치 추적 좌표 = 지도 좌표)
        let c = c * self.level;
        self.level = Tf::ID;
        self.odom_reset(&(c * *p));
        // 위치 추적 좌표가 C 만큼 바뀜: 그 좌표로 적어 둔 기준 장면 · IMU 방향도 옮김
        for r in self.refs.iter_mut() {
            r.pose = c * r.pose;
        }
        if !self.imu_off.is_null() {
            self.imu_off = c.rot() * self.imu_off;
        }
        self.prev_pose = Tf::NULL; // 속도 검사가 이 옮김을 튄 것으로 보지 않게
        // 새 지도로 가므로 깊이 다리는 여기서 끝(다리는 같은 위치 추적 좌표 안에서만 이음)
        unsafe { rs_drop_good(self.h) };
        self.has_good_depth = false;
        self.good_hist.clear();
        self.br.on = false;
        self.br_reset = false;
    }

    /// 깊이 다리를 새로(기준 = 남긴 기준 장면 깊이)
    fn bridge_start(&mut self) {
        if self.br.key > 0 {
            unsafe { rs_scan_free(self.h, self.br.key) };
        }
        self.br = Bridge { on: true, ok: true, ..Default::default() };
        self.br.key = unsafe { rs_scan(self.h, 1) };
        self.br.key_pose = self.good_pose;
        self.br.pose = self.good_pose;
        self.br.vel = if self.good_vel.is_null() { Tf::ID } else { self.good_vel };
        // good_vel = 최근 장면 사이 평균 움직임: 그 장면 간격(장면이 밀려 건너뛰면 30 장/초보다 김)
        if self.good_hist.len() >= 3 {
            self.br.vel_dt = (self.good_hist.back().unwrap().0 - self.good_hist.front().unwrap().0) / (self.good_hist.len() - 1) as f64;
        }
        self.br.vel0 = self.br.vel;
        self.br.vel0_dt = self.br.vel_dt;
        self.br.t0 = self.good_t;
        self.br.t_last = self.good_t;
        self.br_reset = false;
        self.n_br += 1;
    }

    /// 놓친 장면 하나를 깊이로 잇기: 기준 장면 → 지금 장면 ICP(추측 = 시간에 비례한 등속). 깊이가 못 맞춘 단계는 추측 위치로 넘기고, br_max 초를 넘으면 ok = false
    fn bridge_step(&mut self, t: f64) {
        if !self.br.on || !self.br.ok {
            return;
        }
        if t - self.br.t0 > self.br_max {
            self.br.ok = false;
            self.br.why = "놓침이 길어짐".into();
            return;
        }
        let c = Instant::now();
        let cpu0 = unsafe { rs_thread_cpu_ms() };
        let cur = unsafe { rs_scan(self.h, 0) };
        let pts = self.scan_points(cur);
        let ms_scan = c.elapsed().as_secs_f64() * 1e3;
        // 추측: 회전은 등속, 이동은 등속 × br_tv(0 = 멈춤). 마지막 단계 움직임을 지난 시간에 비례해 늘림(장면이 밀려 건너뛴 만큼)
        let k = (t - self.br.t_last) / self.br.vel_dt.max(1e-3);
        let v = self.br.vel;
        let w = Rotation3::from_matrix_unchecked(v.rm()).scaled_axis() * k;
        let m = Tf::from_rt(&if w.norm() > 1e-9 { Rotation3::new(w).into_inner() } else { Matrix3::identity() }, &(v.tv() * k * self.br_tv));
        let cur_g = self.br.pose * m;
        let g = self.br.key_pose.inv() * cur_g;
        let (mut tr_opt, inl, cplx, mut msg) = self.icp(self.br.key, cur, &g);
        let ms_icp = c.elapsed().as_secs_f64() * 1e3 - ms_scan;
        let info = icp_info(&pts);
        let (rev, rvec) = sym_eig(&info.s);
        let (tev, tvec) = sym_eig(&info.htt);
        // 위(위치 추적 좌표 z, 첫 장면이 수평이라 봄) 축 회전 = 방향(yaw) 이 얼마나 잡히는지
        let rb = self.br.pose.rot().inv();
        let up = Vector3::new(rb.r(0, 2), rb.r(1, 2), rb.r(2, 2));
        let rot = (up.transpose() * info.s * up)[0] as f32;
        // 구조가 모자란 방향(정보 행렬 고윳값이 작은 회전 · 이동 축)은 ICP 가 고친 만큼을 버리고 추측에 묶음(벽 하나: 벽 따라 이동 · 벽 법선 축 회전)
        let mut n_weak = 0;
        if let Some(tr) = tr_opt {
            let cm = g.inv() * tr;
            let mut w = Rotation3::from_matrix_unchecked(cm.rm()).scaled_axis();
            let mut tt = cm.tv();
            for i in 0..3 {
                if rev[i] < self.br_weak_rot {
                    w -= rvec[i] * w.dot(&rvec[i]);
                    n_weak += 1;
                }
                if tev[i] < self.br_weak_t {
                    tt -= tvec[i] * tt.dot(&tvec[i]);
                    n_weak += 10;
                }
            }
            let r2 = if w.norm() > 1e-9 { Rotation3::new(w).into_inner() } else { Matrix3::identity() };
            tr_opt = Some(g * Tf::from_rt(&r2, &tt));
            if tt.norm() > 0.3 || w.norm() > 20f64.to_radians() {
                msg = format!("추측에서 고친 양이 큼({:.2} m · {:.1}°)", tt.norm(), w.norm().to_degrees());
                tr_opt = None;
            }
        }
        let mut kept = false;
        let (old_key, old_key_pose, old_vel, old_vel_dt, old_t_last) = (self.br.key, self.br.key_pose, self.br.vel, self.br.vel_dt, self.br.t_last);
        match tr_opt {
            None => {
                self.br.ok = false;
                self.br.why = format!("ICP 실패: {msg}");
            }
            Some(tr) => {
                let b = &mut self.br;
                let p = b.key_pose * tr;
                let step = b.pose.inv() * p;
                let dt = (t - b.t_last).max(1.0 / 15.0);
                b.t_last = t;
                b.vel = step;
                b.vel_dt = t - old_t_last;
                b.pose = p;
                b.steps += 1;
                b.inl_min = b.inl_min.min(inl);
                b.rot_min = b.rot_min.min(rot);
                b.cplx_min = b.cplx_min.min(cplx);
                if step.norm() / dt > self.br_v || step.rot_deg() / dt > self.br_w {
                    b.ok = false;
                    b.why = format!("한 단계 움직임이 너무 빠름({:.2} m · {:.1}° / {:.2} 초)", step.norm(), step.rot_deg(), dt);
                } else if inl < self.br_inl {
                    b.ok = false;
                    b.why = "맞은 비율 모자람".into();
                } else if rot < self.br_rot {
                    b.ok = false;
                    b.why = "방향이 덜 잡힘".into();
                } else if cplx < self.br_cplx {
                    b.ok = false;
                    b.why = format!("구조가 모자람(복잡도 {cplx:.3})");
                }
                // 겹침이 줄거나 많이 돌았으면 지금 장면을 기준으로
                if inl < 0.7 || tr.rot_deg() > 15.0 {
                    b.key = cur;
                    b.key_pose = p;
                    b.keys += 1;
                    kept = true;
                }
            }
        }
        // 깊이가 못 맞춘 단계는 추측 위치로 넘김(기준 장면 · 속도는 그대로, 이번 장면 점구름은 버림).
        // 추측 = 놓치기 직전 평균 움직임의 위 축(위치 추적 좌표 z) 회전만 지난 시간에 비례해, 이동은 멈춤.
        // 마지막 ICP 단계 속도는 맨 벽 앞에서 흔들려(트롤리 재생: 35°/s 로 돌 때 74°/s · 옆으로 기욺) 1 초 넘기면 50° 넘게 더 돌았음
        if !self.br.ok {
            let k0 = (t - old_t_last) / self.br.vel0_dt.max(1e-3);
            let w0 = if self.br.vel0.is_null() { Vector3::zeros() } else { Rotation3::from_matrix_unchecked(self.br.vel0.rm()).scaled_axis() };
            let rb = self.br.pose.rot().inv();
            let up = Vector3::new(rb.r(0, 2), rb.r(1, 2), rb.r(2, 2));
            let wy = up * w0.dot(&up) * k0;
            let rx = if wy.norm() > 1e-9 { Rotation3::new(wy).into_inner() } else { Matrix3::identity() };
            let cur_x = self.br.pose * Tf::from_rt(&rx, &Vector3::zeros());
            let b = &mut self.br;
            b.ok = true;
            b.n_extrap += 1;
            b.extrap += t - old_t_last;
            if kept {
                b.key = old_key;
                b.key_pose = old_key_pose;
                kept = false;
            }
            b.pose = cur_x;
            b.vel = old_vel;
            b.vel_dt = old_vel_dt;
            b.t_last = t;
        }
        if kept {
            unsafe { rs_scan_free(self.h, old_key) };
        } else {
            unsafe { rs_scan_free(self.h, cur) };
        }
        let ms = c.elapsed().as_secs_f64() * 1e3;
        self.br_ms += ms;
        self.br_ms_max = self.br_ms_max.max(ms);
        let cpu = unsafe { rs_thread_cpu_ms() } - cpu0;
        self.br_cpu += cpu;
        self.br_cpu_max = self.br_cpu_max.max(cpu);
        self.n_br_step += 1;
        if self.n_br <= 3 {
            let b = &self.br;
            let rpy = b.pose.rpy_deg();
            let weak = rvec[0];
            eprintln!(
                "slam: 깊이 다리 {:.2} 초: 점 {}, 맞은 비율 {:.2}, 복잡도 {:.3}, 방향 정보 {:.4}, 회전 고윳값 {:.4}/{:.4}/{:.4}(약한 축 {:.2} {:.2} {:.2}), 이동 고윳값 {:.2}/{:.2}/{:.2}, 기준에서 {:.2} m · {:.1}°, 지금 {:.2} {:.2} {:.2} m rpy {:.1} {:.1} {:.1}°, 묶은 축 회전 {} · 이동 {}, {:.1} ms(점구름 {:.1}, ICP {:.1}){}{}",
                t - b.t0,
                pts.len() / 6,
                inl,
                cplx,
                rot,
                rev[0],
                rev[1],
                rev[2],
                weak[0],
                weak[1],
                weak[2],
                tev[0],
                tev[1],
                tev[2],
                tr_opt.map_or(0.0, |t| t.norm()),
                tr_opt.map_or(0.0, |t| t.rot_deg()),
                b.pose.r(0, 3),
                b.pose.r(1, 3),
                b.pose.r(2, 3),
                rpy[0],
                rpy[1],
                rpy[2],
                n_weak % 10,
                n_weak / 10,
                ms,
                ms_scan,
                ms_icp,
                if b.ok { "" } else { " → 못 믿음: " },
                if b.ok { "" } else { b.why.as_str() }
            );
        }
    }

    /// 장면 하나. send = 이 장면을 받는 쪽에 보냄(맡긴 장면 수 셈). C++ 예외가 났으면 Err
    fn step(&mut self, f: &Frame, send: bool) -> Result<Out, ()> {
        let h = self.h;
        self.upd.clear();
        let t = f.t;
        let mut out = Out::default();
        // 위치 추적 영상(왼쪽 적외선 + 정렬 전 깊이)이 있으면 그것으로, 아니면 컬러 + 정렬 깊이
        match &f.track {
            Some(tr) => {
                let m = tr.cam.local.to_homogeneous();
                let local: [f64; 12] = std::array::from_fn(|i| m[(i / 4, i % 4)]);
                let c = &tr.cam;
                unsafe { rs_frame(h, tr.gray.as_ptr(), 2, tr.depth_mm.as_ptr(), c.width as c_int, c.height as c_int, c.fx, c.fy, c.cx, c.cy, local.as_ptr(), t, (self.n + 1) as c_int) };
            }
            None => unsafe {
                rs_frame(h, f.color.as_ptr(), f.color_is_rgb as c_int, f.depth_mm.as_ptr(), f.cam.width as c_int, f.cam.height as c_int, f.cam.fx, f.cam.fy, f.cam.cx, f.cam.cy, std::ptr::null(), t, (self.n + 1) as c_int)
            },
        }
        let c1 = Instant::now();
        let (mut pose, mut info) = self.odom();
        unsafe { rs_odom_accept(h) };
        let (mut restarted, mut fast_reset) = (false, false);
        if self.t_first < 0.0 {
            self.t_first = t;
        }
        let gap = self.last_t > 0.0 && t - self.last_t > self.gap_wait;
        self.last_t = t;
        // 흔들린 장면에서 잘못 맞추면 위치가 한 번에 멀리 옮겨진다: 손에 든 카메라로 낼 수 없는 속도면 놓친 것으로 보고 직전 위치에서 다시 시작
        if !pose.is_null() && !info.lost && !self.prev_pose.is_null() {
            let d = pose.dist(&self.prev_pose);
            let v = d / (t - self.prev_t).clamp(1.0 / 15.0, 0.5);
            if v > self.max_speed {
                self.n_fast += 1;
                if self.n_fast <= 5 {
                    eprintln!("slam: 장면 {} 위치가 한 번에 {d:.2} m({v:.1} m/s) 옮겨짐 → 잘못 맞춘 것으로 보고 놓침 처리", self.n);
                }
                if self.has_good_depth && t - self.good_t < 0.5 {
                    self.odom_reset(&self.prev_pose);
                    fast_reset = true;
                } else {
                    let p = self.prev_pose;
                    self.restart_odom(&p);
                }
                restarted = true;
                pose = Tf::NULL;
                info.lost = true;
            }
        }
        let mut relocalized = false;
        if pose.is_null() || info.lost {
            pose = Tf::NULL;
            if self.lost_since < 0.0 {
                self.lost_since = t;
                self.lost_gap = gap;
            }
            // 깊이 다리 시작: 마지막으로 위치가 나온 장면(0.5 초 안)을 기준으로
            if !self.reset_now && !self.br.on && self.has_good_depth && t - self.good_t < self.br_age {
                self.bridge_start();
            }
            if fast_reset && self.br.on {
                self.br_reset = true;
            }
            self.bridge_step(t);
            // 기준 장면을 최근 것부터 한 장면에 둘씩 돌아가며 맞춰 봄(지금 사진에서 특징을 새로 뽑음)
            let mut k = 0;
            while !self.reset_now && self.anchored && k < 2 && k < self.refs.len() {
                k += 1;
                let i = self.refs.len() - 1 - (self.ref_next % self.refs.len());
                self.ref_next += 1;
                let (key, ref_pose, ref_t) = (self.refs[i].key, self.refs[i].pose, self.refs[i].t);
                let (mut tr, mut inl, mut cov, mut msg) = ([0.0; 12], 0 as c_int, [0.0; 36], [0 as c_char; 256]);
                let ok = unsafe { rs_reloc(h, key, tr.as_mut_ptr(), &mut inl, cov.as_mut_ptr(), msg.as_mut_ptr(), msg.len() as c_int) } != 0;
                self.n_reloc_try += 1;
                if !ok {
                    if self.n_reloc_try <= 3 {
                        eprintln!("slam: 다시 잡기 실패({:.2} 초 전 장면): {}", t - ref_t, cstr(&msg));
                    }
                    continue;
                }
                self.odom_reset(&(ref_pose * Tf(tr)));
                let (p2, mut i2) = self.odom();
                if p2.is_null() {
                    if self.n_reloc_try <= 3 {
                        eprintln!("slam: 다시 잡기는 맞았으나(맞은 점 {inl}) 위치 추적이 이어 받지 못함");
                    }
                    continue;
                }
                unsafe { rs_odom_accept(h) };
                i2.cov = Some(cov);
                i2.inliers = inl;
                pose = p2;
                info = i2;
                relocalized = true;
                self.n_reloc += 1;
                eprintln!("slam: 장면 {} 같은 지도에서 다시 잡음({:.2} 초 전 장면, 맞은 점 {inl})", self.n, t - ref_t);
                break;
            }
            // 기다려도 못 잡으면(빈틈 뒤면 바로) 마지막 위치에서 다시 시작 → 새 지도(이전 지도와 이어질 때까지 맡아 둠)
            if !relocalized && !restarted && (self.reset_now || self.lost_gap || t - self.lost_since > self.reloc_wait) {
                if self.anchored && self.good_t1 - self.good_t0 < 3.0 {
                    // 믿는 지도가 3 초 몫도 안 되면 붙들 것이 없다: 처음부터 다시
                    self.restart = true;
                } else if self.br.on && self.br.ok {
                    // 깊이로 잇는 중이면 이은 위치에서(같은 위치 추적 좌표) 다시 시작해 두고, 다시 시작한 장면에서 이을지 정함(아래)
                    self.odom_reset(&self.br.pose);
                    self.prev_pose = Tf::NULL;
                    self.br_reset = true;
                } else {
                    let p = if self.br.on { self.br.pose } else { self.restart_pose() };
                    if !self.reset_now {
                        eprintln!(
                            "slam: 장면 {} 깊이 다리 없이 다시 시작(다리 {}, 입력 빈틈 {}, 마지막 위치 {:.2} 초 전, 놓친 지 {:.2} 초)",
                            self.n,
                            if !self.br.on { "안 열림" } else { "못 믿음" },
                            self.lost_gap,
                            t - self.good_t,
                            t - self.lost_since
                        );
                    }
                    self.restart_odom(&p);
                }
                self.lost_since = -1.0;
            }
        }
        // 위치 추적이 다시 시작한 장면: 놓친 동안을 깊이로 믿을 만하게 이었으면 이은 위치에서 같은 지도로 이어 감(새 지도 없음),
        // 아니면 지도 좌표에서 다시 시작 → 아래에서 새 지도(이어질 때까지 맡아 둠)
        let mut bridged = false;
        if !relocalized && self.br_reset && self.br.on && !pose.is_null() && info.restarted() {
            self.bridge_step(t);
            if self.br.ok {
                self.odom_reset(&self.br.pose);
                let (p2, mut i2) = self.odom();
                if !p2.is_null() {
                    unsafe { rs_odom_accept(h) };
                    // 이은 구간의 불확실성: 놓친 시간에 비례(1 초에 30 cm · 3°, 트롤리 재생에서 1.1 초 다리 오차 0.3–0.6 m · 4–6°)
                    let gap_s = t - self.br.t0;
                    // 등속 추측으로 넘긴 시간만큼 더(br_ex_m · br_ex_deg)
                    let ex = self.br.extrap;
                    let (sl, sa) = (0.1 + 0.3 * gap_s + self.br_ex_m * ex, (1.0 + 3.0 * gap_s + self.br_ex_deg * ex).to_radians());
                    let mut cov = [0.0; 36];
                    for i in 0..6 {
                        cov[i * 7] = if i < 3 { sl * sl } else { sa * sa };
                    }
                    i2.cov = Some(cov);
                    pose = p2;
                    info = i2;
                    bridged = true;
                    self.n_br_join += 1;
                    self.br_sig = (sl, sa.to_degrees());
                    self.br_sig_pending = true;
                    let b = &self.br;
                    let d = if self.good_pose.is_null() { Tf::NULL } else { self.good_pose.inv() * b.pose };
                    eprintln!(
                        "slam: 장면 {} 깊이로 이어 같은 지도에서 다시 시작(놓침 {gap_s:.1} 초, ICP {} 단계(등속 추측 {} 단계 {:.1} 초) · 기준 장면 {} 번 바꿈, 맞은 비율 최소 {:.2}, 방향 정보 최소 {:.4}, 복잡도 최소 {:.3}, 놓친 동안 {:.2} m · {:.1}°)",
                        self.n,
                        b.steps,
                        b.n_extrap,
                        b.extrap,
                        b.keys,
                        b.inl_min,
                        b.rot_min,
                        b.cplx_min,
                        d.norm(),
                        d.rot_deg()
                    );
                }
            }
            if !bridged {
                let why = if self.br.why.is_empty() { "위치 추적이 이어 받지 못함".to_string() } else { self.br.why.clone() };
                eprintln!("slam: 장면 {} 깊이로 잇지 못함({why}, {:.1} 초) → 새 지도", self.n, t - self.br.t0);
                let p = self.br.pose;
                self.restart_odom(&p);
                let (p2, i2) = self.odom();
                unsafe { rs_odom_accept(h) };
                pose = p2;
                info = i2;
            }
            self.br_reset = false;
        }
        if !pose.is_null() {
            self.lost_since = -1.0;
            self.br.on = false;
            self.br_reset = false;
        }
        if !pose.is_null() && !info.lost {
            self.prev_pose = pose;
            self.prev_t = t;
            // 깊이 다리 기준: 위치가 나온 마지막 장면
            if t - self.good_t > 0.2 || bridged || relocalized {
                self.good_hist.clear();
            }
            self.good_hist.push_back((t, pose));
            while t - self.good_hist.front().unwrap().0 > 0.6 {
                self.good_hist.pop_front();
            }
            // 장면당 움직임 = 최근 0.5 초 남짓 동안의 움직임을 장면 수로 나눔(놓치기 직전 흔들린 장면 한둘에 끌리지 않게)
            self.good_vel = Tf::NULL;
            if self.good_hist.len() >= 3 {
                let p0 = self.good_hist.front().unwrap().1;
                let k = (self.good_hist.len() - 1) as f64;
                self.good_vel = Tf::ID.interpolate(1.0 / k, &(p0.inv() * pose));
            }
            unsafe { rs_keep_good(h) };
            self.has_good_depth = true;
            self.good_pose = pose;
            self.good_t = t;
        }
        out.odom_ms = c1.elapsed().as_secs_f64() * 1e3;
        // 여기부터 지도 쪽은 수평 맞춘 위치(위치 추적 · 깊이 다리 · 다시 잡기는 위치 추적 좌표 pose_raw)
        let pose_raw = pose;
        let mut pose = if pose.is_null() { pose } else { self.level * pose };

        // 새 지도는 위치 추적이 실제로 다시 시작한 장면(위치가 채워져 옴)에서만 연다
        let mut new_map = false;
        if !self.fresh && !relocalized && !bridged && !pose.is_null() && info.restarted() {
            self.held_gap = if self.good_t1 >= 0.0 { t - self.good_t1 } else { 1e9 };
            eprintln!("slam: 장면 {} 위치 추적 다시 시작 → 새 지도(마지막 믿는 장면 {:.1} 초 뒤)", self.n, self.held_gap);
            let id = unsafe { rs_new_map(h) };
            self.map_id = if id >= 0 { id as u32 } else { self.map_id + 1 };
            new_map = true;
            self.held_last = -1;
            if self.good_id > 0 {
                self.anchored = false;
            }
            self.n_newmap += 1;
        }
        self.fresh = false;
        // 노드 사이(1 Hz) 장면들의 가장 큰 위치 추적 공분산을 노드 링크에 씀(RtabmapThread 와 같게). 이번 장면 것만 넘기면 링크를 지나치게 믿어
        // 맞는 루프가 RGBD/OptimizeMaxError 로 거부되고 틀린 루프는 그래프를 끌어당김
        if new_map {
            self.cov_acc = None;
            self.inl_min = i32::MAX;
        }
        if !pose.is_null() {
            self.inl_min = self.inl_min.min(info.inliers);
        }
        if let Some(c) = info.cov {
            let c0 = c[0];
            if !pose.is_null() && c0.is_finite() && c0 > 0.0 && c0 != 1.0 && c0 < 9999.0 && self.cov_acc.is_none_or(|a| c0 > a[0]) {
                self.cov_acc = Some(c);
            }
        }
        let det_rate = self.detection_rate;
        let node = !(det_rate > 0.0 && self.prev_stamp > 0.0 && t > self.prev_stamp && t - self.prev_stamp < 1.0 / det_rate as f64);
        if node {
            self.prev_stamp = t;
        }
        // 중간 장면(지도 노드 아님)은 Rtabmap/CreateIntermediateNodes 일 때만 넣음
        let process = node || self.intermediate;
        out.slam_ms = -1.0;
        let mut looped = false;
        if process {
            let c2 = Instant::now();
            // 지도 노드: 깊이 점구름의 가장 큰 수평면으로 수평 맞춤 + 중력 링크(IMU 가 없을 때)
            let mut node_scan = None;
            if node && !pose.is_null() && !self.imu_on && self.level_on {
                let sc = unsafe { rs_scan(h, 0) };
                node_scan = Some(sc);
                let z = Vector3::z();
                let r = pose.rm();
                if let Some(n) = level_plane(&self.scan_points(sc), &(r.transpose() * z)) {
                    let a = r * n; // 잰 위 방향(수평 맞춘 좌표)
                    let err = a.angle(&z);
                    let first = self.n_level == 0;
                    let ang = if first { err } else { (err * self.lvl_gain).min(self.lvl_max_deg.to_radians()) };
                    if let Some(axis) = Unit::try_new(a.cross(&z), 1e-9) {
                        let q = Rotation3::from_axis_angle(&axis, ang).into_inner();
                        let p = pose.tv();
                        let qt = Tf::from_rt(&q, &(p - q * p)); // 지금 카메라 위치를 중심으로 돌림
                        self.level = qt * self.level;
                        pose = qt * pose;
                    }
                    if self.n_level < 3 || err.to_degrees() > 5.0 && self.n_level % 20 == 0 {
                        eprintln!("slam: 수평 맞춤 {}: 수평면과 {:.1}° 어긋남 → {:.1}° 돌림", self.n_level + 1, err.to_degrees(), ang.to_degrees());
                    }
                    self.n_level += 1;
                    self.lvl_err_max = self.lvl_err_max.max(err.to_degrees());
                    self.lvl_fix_sum += ang.to_degrees();
                    // 중력 링크: 몸체 → 세계 회전 중 위 방향만 의미 있음(R^T z = n)
                    let g = Rotation3::rotation_between(&n, &z).unwrap_or_else(Rotation3::identity);
                    let uq = UnitQuaternion::from_rotation_matrix(&g);
                    let q = [uq.i, uq.j, uq.k, uq.w];
                    unsafe { rs_gravity(h, q.as_ptr()) };
                }
            }
            // 루프 문턱(아래)에서 되돌릴 수 있게 지도 갱신 전 그래프 · 지도 보정을 적어 둠
            unsafe { rs_snapshot(h) };
            let lp0 = self.poses();
            let c0 = self.map_corr().unwrap_or(Tf::ID);
            let mut cov = if self.cov_acc.is_none() || new_map { info.cov } else { self.cov_acc };
            if let Some(c) = cov.as_mut().filter(|_| !new_map && self.inl_min < self.unc_inl) {
                let k = (self.unc_inl as f64 / self.inl_min.max(1) as f64).powi(2).min(self.cov_weak_max);
                c.iter_mut().for_each(|v| *v *= k);
            }
            unsafe { rs_process(h, !pose.is_null() as c_int, pose.0.as_ptr(), cov.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()), node as c_int) };
            if node {
                self.cov_acc = None;
                self.inl_min = i32::MAX;
            }
            let cur = self.last_id();
            // 남은 지도 노드(가만히 있어 새 노드가 앞 노드에 합쳐졌으면 앞 노드, 점구름도 그 노드 것을 그대로 둠)
            let kept = unsafe { rs_working_id(h) };
            if node && cur > 0 && kept == cur {
                let sc = node_scan.take().unwrap_or_else(|| unsafe { rs_scan(h, 0) });
                if let Some(old) = self.node_scans.insert(cur, sc) {
                    unsafe { rs_scan_free(h, old) };
                }
                if self.br_sig_pending {
                    self.br_nodes.insert(cur, self.br_sig);
                    self.br_sig_pending = false;
                }
            }
            if let Some(sc) = node_scan {
                unsafe { rs_scan_free(h, sc) };
            }
            out.slam_ms = c2.elapsed().as_secs_f64() * 1e3;
            let loop_id = unsafe { rs_loop_id(h) };
            looped = loop_id > 0;
            // 받은 루프 · 근처 링크마다 한 줄(어느 노드 · 시각끼리, 맞은 점, 지금 위치가 옮겨진 양)
            let (mut prox, mut inl) = (0f32, 0f32);
            unsafe { rs_stats(h, &mut prox, &mut inl) };
            let to = if looped { loop_id } else { prox as i32 };
            if to > 0 && !pose.is_null() {
                let c1m = self.map_corr().unwrap_or(Tf::ID);
                let d = (c0 * pose).inv() * c1m * pose;
                let (dm, dd) = (d.norm(), d.rot_deg());
                // 루프 문턱(반복 구조 = 같아 보이는 다른 곳을 잇는 루프는 맞은 점이 많고 서로 맞아 그래프 오차로는 못 거르므로 옮김 크기로 거름):
                //  같은 지도 조각 안(맞은 노드가 갱신 전 그래프에 있음): 맞은 노드부터 지나온 길 L 에 견줘 옮김이 0.3 m + 5 %·L, 10° + 0.5°/m 안
                //  맡은 조각을 믿는 지도에 붙임: 짧게(gap_join 초 안) 놓친 조각이고 옮김이 0.5 m · 15° 안일 때만(오래 놓쳤으면 임시 위치를 몰라 맞는지 알 수 없음)
                //  믿는 지도에 다른 맡은 조각을 끌어옴: 그 조각을 연 놓침을 모르므로 받지 않음
                //  맡은 조각끼리: 받음(둘 다 계속 맡아 둠)
                //  조각 사이 루프와 같은 조각 안에서 0.1 m · 5° 넘게 옮기는 루프는 깊이 확인(geo_*)도 맞아야 받음
                let same = lp0.contains_key(&to);
                let join = !self.anchored && self.poses().contains_key(&self.good_id);
                let mut path = 0.0;
                if same {
                    let mut prev: Option<&Tf> = None;
                    for p in lp0.range(to..).map(|(_, p)| p) {
                        if let Some(q) = prev {
                            path += q.dist(p);
                        }
                        prev = Some(p);
                    }
                    path += prev.unwrap().dist(&(c0 * pose));
                }
                // 맞은 노드 뒤에 깊이 다리가 있으면 다리마다 그 불확실성(2σ m, 3σ °)만큼 더 받아 줌(다리에서 생긴 방향 오차는 지나온 길로 갚지 못함)
                let (mut em, mut ed, mut nb) = (0.0, 0.0, 0);
                if same && cur > to {
                    for (_, &(sm, sd)) in self.br_nodes.range(to + 1..=cur) {
                        em += 2.0 * sm;
                        ed += 3.0 * sd;
                        nb += 1;
                    }
                }
                // 깊이 확인: 루프 옮김에서 시작해 두 노드 깊이 점구름을 ICP 로 맞춰, 사진 특징이 말한 옮김과 얼마나 다른지
                let (mut vm, mut vd, mut vinl, mut vcx) = (-1.0, -1.0, 0f32, 0f32);
                // 못 한 까닭(로그)
                let mut why = String::new();
                // 루프 링크를 가진 노드 = 남은 지도 노드(이번 노드, 또는 이번 노드를 합친 앞 노드): 그 노드의 점구름 · 링크로 맞춤
                let mut from = None;
                if let Some(&sk) = self.node_scans.get(&kept) {
                    let mut g = [0.0; 12];
                    if unsafe { rs_link(h, kept, to, g.as_mut_ptr()) } != 0 {
                        from = Some((kept, sk, Tf(g)));
                    }
                }
                if let Some(&b) = self.node_scans.get(&to) {
                    if let Some((k, a, g)) = from {
                        if k != cur {
                            why = format!("합친 노드 {k}");
                        }
                        match self.icp(a, b, &g) {
                            (Some(tr), ri, cx, _) => {
                                let dd2 = g.inv() * tr;
                                (vm, vd, vinl, vcx) = (dd2.norm(), dd2.rot_deg(), ri, cx);
                            }
                            (None, ri, _, m) => why = format!("ICP 실패 {ri:.2}: {m}"),
                        }
                    } else {
                        why = "링크 없음".into();
                    }
                } else {
                    why = "맞은 노드 점구름 없음".into();
                }
                let flat_rot = vcx < self.jv_cx && inl >= self.geo_flat_inl;
                let geo = vm >= 0.0 && vm <= self.geo_m && (vd <= self.geo_deg || flat_rot) && vinl >= self.geo_inl;
                let need_geo = !same || dm > 0.1 || dd > 5.0 || inl < self.geo_need_inl;
                // 같은 옮김 가설: 맞은 점이 많은 루프마다 지도 보정 바뀜 X 를 모아 두고, 같은 종류의 최근 것부터 지금 위치에서 견줘 연이어 맞는 수를 셈
                let hyp = same || join;
                let (mut n_agree, mut n_hi) = (0, 0);
                if hyp && inl >= self.join_inl_lo {
                    while self.hyps.front().is_some_and(|x| t - x.t > self.join_win) {
                        self.hyps.pop_front();
                    }
                    let (x, w) = (c1m * c0.inv(), c0 * pose);
                    self.hyps.push_back(JoinHyp { t, same, x, inl });
                    for it in self.hyps.iter().rev() {
                        if it.same != same {
                            continue;
                        }
                        let dx = (it.x * w).inv() * (x * w);
                        if dx.norm() > self.join_m || dx.rot_deg() > self.join_deg {
                            break;
                        }
                        n_agree += 1;
                        n_hi += (it.inl >= self.join_inl) as i32;
                    }
                }
                let mut n_loose = 0;
                if join && self.held_gap <= self.jl_gap && inl >= self.jl_inl && vm >= 0.0 && vm <= self.jl_m && vd <= self.jl_deg && vinl >= self.geo_inl {
                    while self.loose.front().is_some_and(|x| t - x.t > self.join_win) {
                        self.loose.pop_front();
                    }
                    let (x, w) = (c1m * c0.inv(), c0 * pose);
                    self.loose.push_back(JoinHyp { t, same, x, inl });
                    for it in self.loose.iter().rev() {
                        let dx = (it.x * w).inv() * (x * w);
                        if dx.norm() > self.join_m || dx.rot_deg() > self.join_deg {
                            break;
                        }
                        n_loose += 1;
                    }
                }
                let mut n_flat = 0;
                if join && self.held_gap <= self.jl_gap && inl >= self.jl_inl && vcx < self.jv_cx || same && vm >= 0.0 && inl >= self.jv_inl_same && vcx < self.jv_cx_same {
                    while self.flat.front().is_some_and(|x| t - x.t > self.join_win) {
                        self.flat.pop_front();
                    }
                    let (x, w) = (c1m * c0.inv(), c0 * pose);
                    self.flat.push_back(JoinHyp { t, same, x, inl });
                    for it in self.flat.iter().rev().filter(|it| it.same == same) {
                        let dx = (it.x * w).inv() * (x * w);
                        if dx.norm() > self.jv_m || dx.rot_deg() > self.jv_deg {
                            break;
                        }
                        n_flat += 1;
                    }
                }
                let mut n_geo = 0;
                if same && vm >= 0.0 && vm <= self.geo_agree_m && vd <= self.geo_agree_deg && vinl >= self.geo_agree_vinl && inl >= self.geo_agree_inl {
                    while self.geos.front().is_some_and(|x| t - x.t > self.join_win) {
                        self.geos.pop_front();
                    }
                    let (x, w) = (c1m * c0.inv(), c0 * pose);
                    self.geos.push_back(JoinHyp { t, same, x, inl });
                    for it in self.geos.iter().rev() {
                        let dx = (it.x * w).inv() * (x * w);
                        if dx.norm() > self.join_m || dx.rot_deg() > self.join_deg {
                            break;
                        }
                        n_geo += 1;
                    }
                }
                let loose_ok = n_loose >= self.jl_n || n_flat >= self.jv_n || n_geo >= self.geo_n;
                let consensus = n_hi >= self.join_n || (n_agree >= self.join_n_lo && (same || self.held_gap <= self.gap_agree));
                let ok = self.rtab_loops || loose_ok || (!need_geo || geo)
                    && if same {
                        (dm <= 0.3 + 0.05 * path + em && dd <= 10.0 + 0.5 * path + ed) || consensus || (geo && vcx > self.geo_cx)
                    } else if join {
                        (self.held_gap <= self.gap_join && dm <= 0.5 && dd <= 15.0) || consensus
                    } else {
                        !self.anchored
                    };
                if n_geo >= self.geo_n {
                    self.geos.clear();
                }
                if consensus {
                    self.hyps.clear();
                    self.loose.clear();
                    if ok {
                        self.flat.clear(); // 깊이 확인에 막혀 못 받은 합의는 평평한 장면 수를 이어 셈
                    }
                }
                let mut ts = 0.0;
                let to_t = if unsafe { rs_stamp(h, to, &mut ts) } != 0 { ts - self.t_first } else { 0.0 };
                eprintln!(
                    "slam: {} {to}({to_t:.1} s) → {cur}({:.1} s), 맞은 점 {inl:.0}, 지금 위치 옮김 {dm:.2} m · {dd:.1}°, {} {:.1}{}{}{} → {}",
                    if looped { "루프" } else { "근처 링크" },
                    t - self.t_first,
                    if same {
                        "같은 조각, 지나온 길(m)"
                    } else if join {
                        "맡은 조각 붙이기, 놓침(초)"
                    } else if self.anchored {
                        "믿는 지도에 맡은 조각 끌어오기"
                    } else {
                        "맡은 조각끼리"
                    },
                    if same {
                        path
                    } else if join {
                        self.held_gap
                    } else {
                        0.0
                    },
                    if nb > 0 { format!(", 깊이 다리 {nb} 번(+{em:.2} m · {ed:.0}°)") } else { String::new() },
                    if hyp { format!(", 같은 옮김 연이어 {n_agree} 개 · 느슨히 맞은 {n_loose} 개 · 깊이 확인 못 할 장면 {n_flat} 개 · 깊이로 맞은 {n_geo} 개{}", if consensus { "(여럿이 같은 옮김 → 받음)" } else { "" }) } else { String::new() },
                    if vm >= 0.0 { format!(", 깊이 확인 {vm:.2} m · {vd:.1}° · 맞은 비율 {vinl:.2} · 복잡도 {vcx:.3}{}{}", if geo { "" } else { "(어긋남)" }, if why.is_empty() { String::new() } else { format!("({why})") }) } else { format!(", 깊이 확인 못 함({why})") },
                    if ok { "받음" } else { "되돌림" }
                );
                if !ok {
                    // 링크를 가진 노드(이번 노드, 또는 이번 노드를 합친 앞 노드)에 이번 갱신이 붙인 루프 · 근처 링크를 지우고 그래프 · 지도 보정을 갱신 전으로
                    unsafe { rs_revert(h, kept, c0.0.as_ptr()) };
                    looped = false;
                    self.n_gated += 1;
                }
            }
            self.n_loop += looped as i64;
            let lp = self.poses();
            let last = self.last_id();
            // 새 지도는 RTAB-Map 루프 클로저로 믿는 지도에 링크될 때만 믿음(맡아 둔 노드는 아래 그래프 블록에서 믿는 노드로 다시 나감). 안 이어지면 끝까지 맡아 둠
            if !self.anchored && lp.contains_key(&self.good_id) {
                self.anchored = true;
                self.hyps.clear();
                self.loose.clear();
                self.flat.clear();
                eprintln!("slam: 장면 {} 이전 지도와 다시 이어짐", self.n);
            }
            if self.anchored && lp.contains_key(&last) {
                self.good_id = last;
            }
            if !self.anchored && node && lp.contains_key(&last) {
                self.held_last = last;
            }
        }
        // 기준 장면: 믿는 위치의 장면을 0.4 초마다 하나씩, 최근 6 개
        if self.anchored && !pose_raw.is_null() && !new_map {
            if self.good_t0 < 0.0 {
                self.good_t0 = t;
            }
            if self.imu_on && self.n_imu > 0 {
                self.imu_off = pose_raw.rot() * self.imu_body().inv();
            }
            self.good_t1 = t;
            if self.refs.back().is_none_or(|r| t - r.t >= 0.4) {
                self.ref_key += 1;
                unsafe { rs_ref_add(h, self.ref_key) };
                self.refs.push_back(Ref { key: self.ref_key, pose: pose_raw, t });
                if self.refs.len() > 6 {
                    let r = self.refs.pop_front().unwrap();
                    unsafe { rs_ref_drop(h, r.key) };
                }
            }
        }
        // 이번 장면의 지도 위치 = 지도 보정 × 위치 추적 위치 × 광학 축
        let corr = self.map_corr();
        let corrected = corr.is_some_and(|c| c.0.iter().zip(self.prev_corr.0.iter()).any(|(a, b)| (a - b).abs() > 1e-6));
        if corrected {
            let c = corr.unwrap();
            // 지도 좌표 W = C · 위치 추적: 같은 지도에서 C → C' 이면 W' = C'·C⁻¹·W 이므로 가설 X' = X·C·C'⁻¹
            if !new_map && !self.prev_corr.is_null() {
                for hy in self.hyps.iter_mut() {
                    hy.x = hy.x * self.prev_corr * c.inv();
                }
            }
            self.prev_corr = c;
            self.n_corr += 1;
        }
        if new_map {
            self.hyps.clear();
            self.loose.clear();
            self.flat.clear();
        }
        let lost = pose.is_null() || info.lost || new_map || !self.anchored;
        self.n_lost += (pose.is_null() || info.lost) as i64; // 위치 추적이 위치를 못 낸 장면만(맡아 둔 지도에서 위치가 나온 장면은 놓침 아님)

        // 그래프 블록: 지도 갱신 뒤 새로 생기거나 움직인(행렬 원소 1e-3 넘게) 노드. 이어지지 않은 동안의 노드는 맡아 둠 표시로
        if process {
            for (id, p) in self.poses() {
                if id <= 0 || p.is_null() {
                    continue;
                }
                let sent = self.sent_nodes.get(&id).copied();
                let was_held = self.held_nodes.contains_key(&id);
                if !self.anchored && sent.is_some() && !was_held {
                    continue; // 믿는 노드는 이어지지 않은 지도의 값으로 덮지 않음
                }
                if let Some(s) = sent {
                    if was_held == !self.anchored && s.0.iter().zip(p.0.iter()).all(|(a, b)| ((a - b).abs() as f32) < 1e-3) {
                        continue;
                    }
                }
                self.sent_nodes.insert(id, p);
                if !self.anchored && !was_held {
                    self.held_nodes.insert(id, 0);
                }
                if self.anchored && was_held {
                    self.n_joined += self.held_nodes.remove(&id).unwrap_or(0);
                }
                self.upd.push(GraphNode { id: id as u32, held: (!self.anchored) as u32, t: (p * self.optical).0 });
            }
        }

        if lost || info.inliers < self.unc_inl {
            self.unc_until = t + self.unc_hold;
            self.unc_low.push_back(t);
        }
        while self.unc_low.front().is_some_and(|&x| t - x > self.unc_win) {
            self.unc_low.pop_front();
        }
        if self.unc_low.len() >= self.unc_n {
            self.unc_until = self.unc_until.max(t + self.unc_hold);
        }
        let held = !self.anchored && !pose.is_null() && !info.lost && !new_map && self.held_nodes.contains_key(&self.held_last);
        out.flags = if lost { LOST } else { 0 } | if new_map { NEW_MAP } else { 0 } | if corrected { MAP_CORRECTED } else { 0 } | if held { HELD } else { 0 } | if self.n_imu > 0 || !self.imu_on && self.level_on { GRAVITY } else { 0 }
            | if !lost && t < self.unc_until { UNCERTAIN } else { 0 };
        out.map_id = self.map_id;
        out.looped = looped;
        out.features = info.features;
        out.inliers = info.inliers;
        let c = corr.unwrap_or(Tf::ID);
        if !lost {
            out.t = (c * pose * self.optical).0;
            let last = self.last_id();
            out.anchor = if self.sent_nodes.contains_key(&last) { last as u32 } else { 0 };
        } else if held {
            out.t = (c * pose * self.optical).0;
            out.anchor = self.held_last as u32;
            if send {
                *self.held_nodes.get_mut(&self.held_last).unwrap() += 1;
            }
            self.n_held += 1;
        }
        self.n += 1;
        // 10 초마다 한 줄: 장면 수 · 위치 추적 시간(평균 · 최대) · 지도 갱신 시간 · 특징점 · 맞은 점 · 놓친 장면
        let w = &mut self.win;
        let t0 = *w.t0.get_or_insert(t);
        w.n += 1;
        w.odom += out.odom_ms;
        w.odom_max = w.odom_max.max(out.odom_ms);
        if out.slam_ms >= 0.0 {
            w.slam += out.slam_ms;
            w.slam_max = w.slam_max.max(out.slam_ms);
            w.n_slam += 1;
        }
        w.feat += info.features.max(0) as i64;
        w.inl += info.inliers.max(0) as i64;
        w.lost += (lost && !held) as i64;
        if t - t0 >= 10.0 {
            eprintln!(
                "slam 10초: {:.1} 장/초, 위치 추적 {:.1} ms(최대 {:.0}), 지도 갱신 {:.0} ms × {} 회(최대 {:.0}), 특징점 {:.0}, 맞은 점 {:.0}, 놓친 장면 {}",
                w.n as f64 / (t - t0),
                w.odom / w.n as f64,
                w.odom_max,
                if w.n_slam > 0 { w.slam / w.n_slam as f64 } else { 0.0 },
                w.n_slam,
                w.slam_max,
                w.feat as f64 / w.n as f64,
                w.inl as f64 / w.n as f64,
                w.lost
            );
            *w = Win::default();
        }
        if unsafe { rs_failed(h) } != 0 { Err(()) } else { Ok(out) }
    }
}

impl Drop for Logic {
    fn drop(&mut self) {
        eprintln!(
            "slam: 원본 RTAB-Map 장면 {}, 놓침 {}, 새 지도 {}, 루프 클로저 {}(옮김이 커 되돌림 {}), 지도 보정 바뀜 {}, 다시 잡음 {} / {} 번, 너무 빨라 버림 {}, 맡긴 장면 {}(링크로 이어져 들어감 {}), IMU 표본 {}",
            self.n, self.n_lost, self.n_newmap, self.n_loop, self.n_gated, self.n_corr, self.n_reloc, self.n_reloc_try, self.n_fast, self.n_held, self.n_joined, self.n_imu
        );
        let k = self.n_br_step.max(1) as f64;
        eprintln!(
            "slam: 깊이 다리 {} 번 시작 · {} 번 같은 지도로 이음, ICP {} 장면 평균 {:.1} ms(최대 {:.1}), 스레드 CPU 평균 {:.1} ms(최대 {:.1})",
            self.n_br,
            self.n_br_join,
            self.n_br_step,
            self.br_ms / k,
            self.br_ms_max,
            self.br_cpu / k,
            self.br_cpu_max
        );
        if self.n_level > 0 {
            eprintln!("slam: 수평 맞춤 {} 노드(수평면 잰 노드), 어긋남 최대 {:.1}°, 돌린 합 {:.1}°", self.n_level, self.lvl_err_max, self.lvl_fix_sum);
        }
        // SAFETY: 한 번만 놓음
        unsafe { rs_free(self.h) };
    }
}

fn cstr(b: &[c_char]) -> String {
    let n = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    String::from_utf8_lossy(&b[..n].iter().map(|&c| c as u8).collect::<Vec<u8>>()).into_owned()
}

pub struct Rtab {
    logic: Logic,
    sink: Sink,
    n: i64,
    send_every: i64,
    reset_file: String,
    reset_at: i64,
    odom_ms: f64,
    slam_ms: (f64, i64),
    /// IMU 읽기 링 · 시각 보정(t_imu = t_cam + shift)
    imu: Option<(std::sync::Arc<crate::imu::Ring>, f64)>,
    /// 녹화 IMU 재생(--imu-csv)
    replay: Option<crate::imu::CsvReplay>,
    /// --stats: 장면마다 시각 · 상태(놓침 · 맡아 둠 · 새 지도 · 루프) · 특징 · 맞은 점
    stats: Option<std::io::BufWriter<std::fs::File>>,
}

// SAFETY: 한 스레드(처리 루프)만 부른다
unsafe impl Send for Rtab {}

impl SlamBackend for Rtab {
    fn step(&mut self, mut f: Frame, _read_ms: f64, _prepped: Option<Features>) -> bool {
        let n = self.n;
        // 리셋 요청(뷰어 Reset) · 지도가 작을 때 놓쳐 처음부터: 위치 추적과 지도를 비우고 받는 쪽에 리셋 블록
        let reset_req = n == self.reset_at || common::control::take_reset() || (!self.reset_file.is_empty() && std::path::Path::new(&self.reset_file).exists());
        if reset_req {
            let _ = std::fs::remove_file(&self.reset_file);
        }
        if reset_req || self.logic.restart {
            common::info!("장면 {n}: {} → 위치 추적·지도를 처음부터", if reset_req { "리셋" } else { "지도가 작을 때 놓침" });
            self.logic.clear();
            if !self.sink.push(OutFrame { reset: true, ..Default::default() }) {
                return false;
            }
        }
        // 지금까지 들어온 IMU 표본을 장면보다 먼저(위치 추적이 장면 시각의 IMU 자세를 앞뒤 표본으로 끼워 구함)
        if let Some((ring, shift)) = &self.imu {
            if let Some(r) = self.replay.as_mut() {
                r.feed(ring, f.t + shift + crate::imu::REPLAY_LEAD);
            }
            let lg = &mut self.logic;
            // SAFETY: 살아 있는 핸들, 처리 루프 한 스레드
            ring.drain(|s| lg.n_imu += unsafe { rs_imu(lg.h, s.t - shift, s.w[0] as f64, s.w[1] as f64, s.w[2] as f64, s.a[0] as f64, s.a[1] as f64, s.a[2] as f64) } as i64);
        }
        let (w, h) = (f.cam.width as usize, f.cam.height as usize);
        if f.color.len() < w * h * 3 || f.depth_mm.len() < w * h {
            common::info!("장면 {n}: 컬러 · 깊이 크기가 {w}x{h} 와 다름 → 건너뜀");
            return true;
        }
        let send = n % self.send_every == 0;
        let Ok(o) = self.logic.step(&f, send) else { return false };
        self.odom_ms += o.odom_ms;
        if let Some(w) = self.stats.as_mut() {
            let st = if o.flags & HELD != 0 { "held" } else if o.flags & LOST != 0 { "lost" } else { "ok" };
            // 끝 12 칸: 보낸 위치(지도 ← 카메라 광학, 3×4 행 순서). 놓친 장면은 0
            let tm: Vec<String> = o.t.iter().map(|v| format!("{v:.5}")).collect();
            let _ = std::io::Write::write_fmt(w, format_args!("{n},{:.6},{st},{},{},{},{},{},{:.1},{}\n", f.t, (o.flags & NEW_MAP != 0) as u8, o.looped as u8, o.features, o.inliers, o.map_id, o.odom_ms, tm.join(",")));
        }
        if o.slam_ms >= 0.0 {
            self.slam_ms.0 += o.slam_ms;
            self.slam_ms.1 += 1;
        }
        let g = std::mem::take(&mut self.logic.upd);
        if !g.is_empty() && !self.sink.push(OutFrame { graph: g, ..Default::default() }) {
            return false;
        }
        self.n += 1;
        if !send {
            return true;
        }
        let posed = o.flags & LOST == 0 || o.flags & HELD != 0;
        let mut of = OutFrame {
            flags: o.flags,
            map_id: o.map_id,
            seq: n as u64,
            t: f.t,
            pose: if posed { o.t } else { crate::stream::IDENTITY },
            fx: f.cam.fx,
            fy: f.cam.fy,
            cx: f.cam.cx,
            cy: f.cam.cy,
            depth_per_m: f.depth_per_m,
            width: w as u32,
            height: h as u32,
            anchor: o.anchor,
            color_is_rgb: f.color_is_rgb,
            ..Default::default()
        };
        of.color = std::mem::take(&mut f.color);
        of.depth = f.take_stream_depth();
        self.sink.push(of)
    }

    fn pop(&mut self) -> Option<OutFrame> {
        match &mut self.sink {
            Sink::Local(l) => l.q.pop_front(),
            Sink::Pipe(_) => None,
        }
    }

    fn frames(&self) -> i64 {
        self.n
    }

    fn finish(self: Box<Self>) -> Result<i32, String> {
        let n = self.n.max(1) as f64;
        common::info!("원본 RTAB-Map: 위치 추적 평균 {:.1} ms/장, 지도 갱신 평균 {:.1} ms/회({} 회)", self.odom_ms / n, self.slam_ms.0 / self.slam_ms.1.max(1) as f64, self.slam_ms.1);
        Ok(0)
    }
}

/// 원본 RTAB-Map 백엔드와 장면 입력(카메라 · 녹화 재생)을 연다. `--imu <I2C 장치>` · `--imu-csv <녹화 imu0.csv>` 면 IMU 를 위치 추적에 넣고(지도 = 중력 수평),
/// 없으면 카메라만(바닥 수평은 받는 쪽이 시작 장면으로 맞춤)
pub fn open(a: Args) -> Result<(Box<dyn SlamBackend>, Box<dyn FrameSource>, Option<Prep>), String> {
    if a.realsense || a.rate > 0.0 {
        common::info!("위치 추적 스레드 우선: {}", common::threads::boost_tracking());
    }
    // IMU 읽기 스레드를 카메라보다 먼저 띄워 첫 장면 전에 중력을 잡는다(장치가 응답하지 않으면 카메라만으로 계속)
    // 녹화 재생(--imu-csv): 녹화한 표본을 장면마다 그 시각까지 같은 링에 넣는다
    let mut replay = None;
    let imu = if a.imu.is_empty() && a.imu_csv.is_empty() {
        None
    } else {
        let calib = crate::imu::Calib::parse(&if a.imu_calib.is_empty() { crate::imu::DEFAULT_CALIB.to_string() } else { std::fs::read_to_string(&a.imu_calib).map_err(|e| format!("{}: {e}", a.imu_calib))? })?;
        let ring = crate::imu::Ring::new();
        let started = if a.imu_csv.is_empty() {
            crate::imu::spawn_reader(&a.imu, ring.clone()).map(|_| ())
        } else {
            crate::imu::CsvReplay::load(&a.imu_csv, calib.shift).map(|r| {
                common::info!("IMU 재생: {} 표본 {} 개", a.imu_csv, r.len());
                replay = Some(r);
            })
        };
        match started {
            Ok(_) => {
                common::info!("모드: IMU + 원본 RTAB-Map(시각 보정 {:+.4} 초)", calib.shift);
                Some((ring, calib))
            }
            Err(e) => {
                common::info!("IMU 없음: {e} → 카메라 전용으로 계속(IMU 배선 · I2C 를 확인)");
                None
            }
        }
    };
    let src: Box<dyn FrameSource> = if !a.tum.is_empty() { Box::new(TumSource::with_stride(&a.tum, a.rate, a.stride)?) } else { crate::app::open_camera(&a)? };
    common::info!("입력: {}", src.describe());
    let mut p = crate::params::Params::parse_ini(INI);
    for (k, v) in &a.overrides {
        p.set(k, v);
    }
    let cs: Vec<(CString, CString)> = p.0.iter().map(|(k, v)| (CString::new(k.as_str()).unwrap(), CString::new(v.as_str()).unwrap())).collect();
    let (keys, vals): (Vec<*const c_char>, Vec<*const c_char>) = cs.iter().map(|(k, v)| (k.as_ptr(), v.as_ptr())).unzip();
    let (mut intermediate, mut det_rate) = (0 as c_int, 0f32);
    // SAFETY: 문자열들은 이 호출 동안 cs 가 쥐고 있음
    let h = unsafe { rs_new(keys.len() as c_int, keys.as_ptr(), vals.as_ptr(), &mut intermediate, &mut det_rate) };
    if h.is_null() {
        return Err("원본 RTAB-Map 을 만들지 못함".into());
    }
    let mut logic = Logic::new(h, intermediate != 0, det_rate);
    let imu = imu.map(|(ring, calib)| {
        let m = calib.r_ci;
        let r_ci: [f64; 9] = [0, 1, 2].map(|i| [0, 1, 2].map(|j| m[i][j] as f64)).concat().try_into().unwrap();
        // SAFETY: 살아 있는 핸들, r_ci 9 칸
        unsafe { rs_set_imu(h, r_ci.as_ptr()) };
        logic.imu_on = true;
        (ring, calib.shift)
    });
    let block = a.block_mode();
    let sink = Sink::Local(LocalQ { q: Default::default(), cap: a.queue.max(1), block, written: 0, dropped: 0 });
    let stats = if a.stats.is_empty() {
        None
    } else {
        let mut w = std::io::BufWriter::new(std::fs::File::create(&a.stats).map_err(|e| format!("{}: {e}", a.stats))?);
        std::io::Write::write_all(&mut w, b"seq,t,state,new_map,loop,features,inliers,map_id,odom_ms,t00,t01,t02,t03,t10,t11,t12,t13,t20,t21,t22,t23\n").map_err(|e| e.to_string())?;
        Some(w)
    };
    let r = Rtab { logic, sink, n: 0, send_every: a.send_every.max(1), reset_file: a.reset_file.clone(), reset_at: a.reset_at, odom_ms: 0.0, slam_ms: (0.0, 0), imu, replay, stats };
    Ok((Box::new(r), src, None))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tf_inverse_and_interpolate() {
        let r = Rotation3::from_euler_angles(0.1, -0.2, 0.3).into_inner();
        let a = Tf::from_rt(&r, &Vector3::new(1.0, 2.0, 3.0));
        let i = a * a.inv();
        assert!(i.0.iter().zip(Tf::ID.0.iter()).all(|(x, y)| (x - y).abs() < 1e-5));
        let h = Tf::ID.interpolate(0.5, &a);
        assert!(((h * h).rot_deg() - a.rot_deg()).abs() < 1e-2);
        assert!((h.tv() - a.tv() * 0.5).norm() < 1e-6);
        assert!((Tf::NULL.rot_deg() - 120.0).abs() < 1e-9);
    }

    #[test]
    fn icp_info_wall_has_weak_axis() {
        // 벽 하나(x = 1, 법선 -x): 벽을 따라가는 y · z 이동은 잡지 못함
        let mut pts = Vec::new();
        for i in 0..20 {
            for j in 0..20 {
                pts.extend_from_slice(&[1.0, i as f32 * 0.1 - 1.0, j as f32 * 0.1 - 1.0, -1.0, 0.0, 0.0]);
            }
        }
        let (tev, _) = sym_eig(&icp_info(&pts).htt);
        assert!(tev[0] < 1e-9 && tev[1] < 1e-9 && (tev[2] - 1.0).abs() < 1e-9);
    }
}
