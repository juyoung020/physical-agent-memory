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

unsafe extern "C" {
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
