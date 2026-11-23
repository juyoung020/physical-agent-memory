//! DA3 여러 시점 · 자세 조건 미터 깊이(`da3mv.h`) 바인딩.
//!
//! ```no_run
//! let mut m = da3mv::Da3mv::open("~/pam/models/da3/DA3-LARGE", 640, 480, &da3mv::Opts::default()).unwrap();
//! # let (rgb, k, t): (Vec<u8>, [f32; 9], [f32; 16]) = (vec![], [0.0; 9], [0.0; 16]);
//! m.put(0, &rgb).unwrap();
//! let info = m.run(&[0], &[k], &[t]).unwrap();
//! let depth = m.depth_host(1); // [1][480][640] m
//! ```
use std::ffi::{CStr, CString, c_char, c_int};

#[repr(C)]
struct Raw {
    _p: [u8; 0],
}

/// 열기 설정
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Opts {
    /// 한 번에 넣을 최대 장 수
    pub max_views: c_int,
    /// 키프레임 링버퍼 칸 수
    pub slots: c_int,
    /// 0 = 신경망 카메라 ↔ 입력 자세 Umeyama 크기, 1 = 입력 자세 중앙 거리
    pub scale_mode: c_int,
    /// 1 이면 CUDA 그래프 끔
    pub no_graph: c_int,
    /// 처리 긴 변(기본 504 = 공식)
    pub proc_res: c_int,
    /// 1 이면 자세 조건 없이(크기는 입력 자세에 맞춤)
    pub no_pose: c_int,
}
impl Default for Opts {
    fn default() -> Self {
        Opts { max_views: 8, slots: 16, scale_mode: 0, no_graph: 0, proc_res: 504, no_pose: 0 }
    }
}

/// 한 번 추론의 정보
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Info {
    pub scale: f32,
    pub scale_umeyama: f32,
    pub scale_median: f32,
    pub gpu_ms: f32,
    pub wall_ms: f32,
    pub launches: c_int,
}

/// 키프레임 고르기 설정(`select_views`)
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SelectOpts {
    /// 고른 것끼리 최소 기선(m)
    pub min_baseline: f32,
    /// 대상과 최대 거리(m)
    pub max_dist: f32,
    /// 광축 최대 각(도)
    pub max_angle_deg: f32,
    /// 최대 관절 속도(rad/s, 0 이하 = 제한 없음)
    pub max_speed: f32,
}
impl Default for SelectOpts {
    fn default() -> Self {
        SelectOpts { min_baseline: 0.05, max_dist: 0.25, max_angle_deg: 40.0, max_speed: 0.0 }
    }
}

/// 후보 자세들(T_wc)에서 대상 target 을 첫째로 넣고 최대 k 장을 고른다(카메라 중심 최원점 표집). 후보 번호를 돌려줌.
pub fn select_views(t_wc: &[[f32; 16]], speed: Option<&[f32]>, target: usize, k: usize, o: &SelectOpts) -> Vec<usize> {
    let mut out = vec![0 as c_int; k.max(1)];
    let sp = speed.map(|s| s.as_ptr()).unwrap_or(std::ptr::null());
    let m = unsafe { da3mv_select_views(t_wc.len() as c_int, t_wc.as_ptr() as *const f32, sp, target as c_int, k as c_int, o, out.as_mut_ptr()) };
    out.truncate(m.max(0) as usize);
    out.into_iter().map(|x| x as usize).collect()
}

/// 스트리밍 설정(`Da3mv::stream_config`)
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct StreamOpts {
    /// 새 키프레임 최소 거리(m)
    pub kf_min_dist: f32,
    /// 새 키프레임 최소 광축 각(도)
    pub kf_min_angle_deg: f32,
    /// 키프레임 고르기
    pub sel: SelectOpts,
}
impl Default for StreamOpts {
    fn default() -> Self {
        StreamOpts { kf_min_dist: 0.02, kf_min_angle_deg: 8.0, sel: SelectOpts { min_baseline: 0.01, ..Default::default() } }
    }
}

/// 스트리밍 한 걸음 정보
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StepInfo {
    pub run: Info,
    /// 쓴 시점 수(현재 포함)
    pub views: c_int,
    /// 새 키프레임으로 넣은 칸(-1 = 아님)
    pub keyframe: c_int,
    /// 링의 키프레임 수(이번 것 넣기 전)
    pub ring: c_int,
}

unsafe extern "C" {
    fn da3mv_stream_config(m: *mut Raw, o: *const StreamOpts) -> c_int;
    fn da3mv_stream_reset(m: *mut Raw) -> c_int;
    fn da3mv_step(m: *mut Raw, rgb: *const u8, rgb_dev: *const u8, pitch: usize, k: *const f32, t: *const f32, kmax: c_int, od: *mut f32, oc: *mut f32, info: *mut StepInfo) -> c_int;
    fn da3mv_select_views(n: c_int, t: *const f32, speed: *const f32, target: c_int, k: c_int, o: *const SelectOpts, out: *mut c_int) -> c_int;
    fn da3mv_weight_bytes(m: *mut Raw) -> usize;
    fn da3mv_open(dir: *const c_char, w: c_int, h: c_int, o: *const Opts, err: *mut c_char, n: usize) -> *mut Raw;
    fn da3mv_close(m: *mut Raw);
    fn da3mv_last_error(m: *mut Raw) -> *const c_char;
    fn da3mv_device_bytes(m: *mut Raw) -> usize;
    fn da3mv_put(m: *mut Raw, slot: c_int, rgb: *const u8) -> c_int;
    fn da3mv_put_device(m: *mut Raw, slot: c_int, rgb: *const u8, pitch: usize) -> c_int;
    fn da3mv_run(m: *mut Raw, n: c_int, slots: *const c_int, k: *const f32, t: *const f32, od: *mut f32, oc: *mut f32, info: *mut Info) -> c_int;
    fn da3mv_depth_dev(m: *mut Raw) -> *const f32;
    fn da3mv_conf_dev(m: *mut Raw) -> *const f32;
    fn da3mv_points(m: *mut Raw, n: c_int, out: *mut f32) -> *const f32;
}

/// 모델 하나(CUDA 스트림 하나). 여러 스레드가 동시에 부르지 않는다.
pub struct Da3mv {
    raw: *mut Raw,
    w: usize,
    h: usize,
    last_n: usize,
}
unsafe impl Send for Da3mv {}

impl Da3mv {
    /// dir: DA3-LARGE 또는 DA3-GIANT 폴더(config.json + model.safetensors, `~` 허용). w × h: 입력 사진 크기
    pub fn open(dir: &str, w: usize, h: usize, o: &Opts) -> Result<Da3mv, String> {
        let dir = dir.replacen('~', &std::env::var("HOME").unwrap_or_default(), 1);
        let c = CString::new(dir).map_err(|e| e.to_string())?;
        let mut err = vec![0 as c_char; 1024];
        let raw = unsafe { da3mv_open(c.as_ptr(), w as c_int, h as c_int, o, err.as_mut_ptr(), err.len()) };
        if raw.is_null() {
            return Err(unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy().into_owned());
        }
        Ok(Da3mv { raw, w, h, last_n: 0 })
    }
    fn err(&self) -> String {
        unsafe { CStr::from_ptr(da3mv_last_error(self.raw)) }.to_string_lossy().into_owned()
    }
    /// 장치 메모리(가중치 + 작업 버퍼) 바이트
    pub fn device_bytes(&self) -> usize {
        unsafe { da3mv_device_bytes(self.raw) }
    }
    /// 그중 상주 가중치 바이트
    pub fn weight_bytes(&self) -> usize {
        unsafe { da3mv_weight_bytes(self.raw) }
    }
    /// 호스트 RGB u8 [h][w][3] → 링버퍼 칸 slot
    pub fn put(&mut self, slot: usize, rgb: &[u8]) -> Result<(), String> {
        if rgb.len() != self.w * self.h * 3 {
            return Err(format!("rgb {} bytes, want {}", rgb.len(), self.w * self.h * 3));
        }
        if unsafe { da3mv_put(self.raw, slot as c_int, rgb.as_ptr()) } != 0 { Err(self.err()) } else { Ok(()) }
    }
    /// 장치 RGB u8(행 간격 pitch 바이트) → 링버퍼 칸 slot
    ///
    /// # Safety
    /// `rgb_dev` 는 이 크기의 유효한 장치 포인터여야 한다.
    pub unsafe fn put_device(&mut self, slot: usize, rgb_dev: *const u8, pitch: usize) -> Result<(), String> {
        if unsafe { da3mv_put_device(self.raw, slot as c_int, rgb_dev, pitch) } != 0 { Err(self.err()) } else { Ok(()) }
    }
    /// 칸들로 추론. k: 내부 파라미터(행 우선 3×3, 입력 화소), t_wc: OpenCV 카메라 → 세계(행 우선 4×4, m).
    /// 깊이 · 신뢰도는 장치에 남는다(`depth_dev`, `depth_host`).
    pub fn run(&mut self, slots: &[usize], k: &[[f32; 9]], t_wc: &[[f32; 16]]) -> Result<Info, String> {
        let n = slots.len();
        if k.len() != n || t_wc.len() != n {
            return Err("slots/k/t_wc length".into());
        }
        let s: Vec<c_int> = slots.iter().map(|&x| x as c_int).collect();
        let mut info = Info::default();
        let r = unsafe {
            da3mv_run(self.raw, n as c_int, s.as_ptr(), k.as_ptr() as *const f32, t_wc.as_ptr() as *const f32, std::ptr::null_mut(), std::ptr::null_mut(), &mut info)
        };
        if r != 0 {
            return Err(self.err());
        }
        self.last_n = n;
        Ok(info)
    }
    /// 스트리밍 설정(키프레임 링 · 고르기)
    pub fn stream_config(&mut self, o: &StreamOpts) -> Result<(), String> {
        if unsafe { da3mv_stream_config(self.raw, o) } != 0 { Err(self.err()) } else { Ok(()) }
    }
    /// 키프레임 링 비우기
    pub fn stream_reset(&mut self) -> Result<(), String> {
        if unsafe { da3mv_stream_reset(self.raw) } != 0 { Err(self.err()) } else { Ok(()) }
    }
    /// 스트리밍 한 걸음(호스트 사진): 현재 사진 + 링 키프레임 k-1 장 → 현재 사진 깊이(장치 `depth_dev`, 호스트는 `depth_host(1)`)
    pub fn step(&mut self, rgb: &[u8], k_intr: &[f32; 9], t_wc: &[f32; 16], k: usize) -> Result<StepInfo, String> {
        if rgb.len() != self.w * self.h * 3 {
            return Err(format!("rgb {} bytes, want {}", rgb.len(), self.w * self.h * 3));
        }
        let mut info = StepInfo::default();
        let r = unsafe { da3mv_step(self.raw, rgb.as_ptr(), std::ptr::null(), 0, k_intr.as_ptr(), t_wc.as_ptr(), k as c_int, std::ptr::null_mut(), std::ptr::null_mut(), &mut info) };
        if r != 0 {
            return Err(self.err());
        }
        self.last_n = 1;
        Ok(info)
    }
    /// 스트리밍 한 걸음(장치 사진, 행 간격 pitch 바이트)
    ///
    /// # Safety
    /// `rgb_dev` 는 입력 크기의 유효한 장치 포인터여야 한다.
    pub unsafe fn step_device(&mut self, rgb_dev: *const u8, pitch: usize, k_intr: &[f32; 9], t_wc: &[f32; 16], k: usize) -> Result<StepInfo, String> {
        let mut info = StepInfo::default();
        let r = unsafe { da3mv_step(self.raw, std::ptr::null(), rgb_dev, pitch, k_intr.as_ptr(), t_wc.as_ptr(), k as c_int, std::ptr::null_mut(), std::ptr::null_mut(), &mut info) };
        if r != 0 {
            return Err(self.err());
        }
        self.last_n = 1;
        Ok(info)
    }
    /// 마지막 run 의 깊이 [n][h][w](장치 포인터)
    pub fn depth_dev(&self) -> *const f32 {
        unsafe { da3mv_depth_dev(self.raw) }
    }
    /// 마지막 run 의 신뢰도 [n][h][w](장치 포인터)
    pub fn conf_dev(&self) -> *const f32 {
        unsafe { da3mv_conf_dev(self.raw) }
    }
    /// 마지막 run 의 깊이 · 신뢰도를 호스트로(각 [n][h][w])
    pub fn depth_host(&mut self, n: usize) -> Result<(Vec<f32>, Vec<f32>), String> {
        let px = n * self.w * self.h;
        let (mut d, mut c) = (vec![0f32; px], vec![0f32; px]);
        // run 결과를 다시 계산하지 않고 내리기만: 0 장 run 대신 points 처럼 장치 → 호스트 복사를 쓴다
        unsafe extern "C" {
            fn cudaMemcpy(dst: *mut std::ffi::c_void, src: *const std::ffi::c_void, n: usize, kind: c_int) -> c_int;
        }
        let r1 = unsafe { cudaMemcpy(d.as_mut_ptr() as _, self.depth_dev() as _, px * 4, 2) };
        let r2 = unsafe { cudaMemcpy(c.as_mut_ptr() as _, self.conf_dev() as _, px * 4, 2) };
        if r1 != 0 || r2 != 0 {
            return Err(format!("cudaMemcpy {r1} {r2}"));
        }
        Ok((d, c))
    }
    /// 마지막 run 의 세계 점 [n][h][w][3](호스트)
    pub fn points_host(&mut self, n: usize) -> Result<Vec<f32>, String> {
        let mut p = vec![0f32; n * self.w * self.h * 3];
        if unsafe { da3mv_points(self.raw, n as c_int, p.as_mut_ptr()) }.is_null() { Err(self.err()) } else { Ok(p) }
    }
}

impl Drop for Da3mv {
    fn drop(&mut self) {
        unsafe { da3mv_close(self.raw) }
    }
}
