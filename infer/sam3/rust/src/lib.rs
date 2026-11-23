//! SAM 3 C ABI(`infer/sam3/include/sam3.h`) 얇은 감싸개. 라이브러리(libpam_sam3.a)는 pam-infer-sys 의 build.rs 가 빌드 · 링크한다.

use std::ffi::{CStr, CString, c_char, c_int};

// pam-infer-sys 를 링크에 끌어들임(정적 라이브러리 · CUDA 런타임)
use pam_infer as _;

#[repr(C)]
struct RawCtx {
    _p: [u8; 0],
}
#[repr(C)]
pub struct Opts {
    /// 검출기 한 번에 도는 프롬프트 수(0 = 기본 4)
    pub max_prompts: c_int,
    /// 추적기 한 번에 도는 물체 수(0 = 기본 6)
    pub max_objs: c_int,
    /// 1 = 검출 결과로 추적기 씨앗
    pub tracker: c_int,
    /// 동시에 추적하는 물체 수 상한(0 = 기본 16)
    pub max_tracks: c_int,
    /// 추적 메모리 프레임 수(0 = 기본 7, 3 이면 추적이 약 2배 빠름)
    pub mem_frames: c_int,
    /// 입력 크기(0 · 1008 = 공식, 672 = 빠른 검출 전용 · 추적기 꺼짐)
    pub img: c_int,
    /// 1 = GEMM F16 누산(빠름, 공식과 차이 커짐)
    pub f16_accum: c_int,
    /// 신경망 작업 판 MB(0 = 자동)
    pub work_mb: usize,
}
impl Default for Opts {
    fn default() -> Self {
        Opts { max_prompts: 4, max_objs: 6, tracker: 1, max_tracks: 16, mem_frames: 7, img: 1008, f16_accum: 0, work_mb: 0 }
    }
}
#[repr(C)]
struct RawInstance {
    prompt: c_int,
    score: f32,
    bx: [f32; 4],
    x0: c_int,
    y0: c_int,
    x1: c_int,
    y1: c_int,
    track_id: c_int,
    mask: *mut u8,
}

unsafe extern "C" {
    fn sam3_open(dir: *const c_char, o: *const Opts, err: *mut c_char, errlen: usize) -> *mut RawCtx;
    fn sam3_close(c: *mut RawCtx);
    fn sam3_error(c: *mut RawCtx) -> *const c_char;
    fn sam3_segment(
        c: *mut RawCtx, rgb: *const u8, w: c_int, h: c_int, np: c_int, p: *const *const c_char, thr: f32, out: *mut *mut RawInstance,
        n: *mut c_int,
    ) -> c_int;
    fn sam3_track(c: *mut RawCtx, rgb: *const u8, w: c_int, h: c_int, out: *mut *mut RawInstance, n: *mut c_int) -> c_int;
    fn sam3_segment_dev(
        c: *mut RawCtx, rgb: *const u8, w: c_int, h: c_int, np: c_int, p: *const *const c_char, thr: f32, track: c_int,
        out: *mut *mut RawInstance, n: *mut c_int,
    ) -> c_int;
    fn sam3_free(a: *mut RawInstance, n: c_int);
    fn sam3_reset_tracks(c: *mut RawCtx) -> c_int;
    fn sam3_timing(c: *mut RawCtx, ms: *mut f32) -> c_int;
    fn sam3_gpu_bytes(c: *mut RawCtx) -> usize;
}

/// 인스턴스 하나. `mask` 는 상자 (x0,y0)-(x1,y1) 안만, 행 우선 0/1
#[derive(Clone, Debug)]
pub struct Instance {
    pub prompt: usize,
    pub score: f32,
    /// 모델 상자 xyxy(화소, 검출일 때)
    pub model_box: [f32; 4],
    pub x0: i32,
    pub y0: i32,
    pub x1: i32,
    pub y1: i32,
    /// 추적기 물체 번호(추적기 끄면 -1)
    pub track_id: i32,
    pub mask: Vec<u8>,
}

/// 마지막 호출 시간(ms)
#[derive(Clone, Copy, Debug, Default)]
pub struct Timing {
    pub vision: f32,
    pub text: f32,
    pub detect: f32,
    pub track: f32,
    pub seed: f32,
    pub total: f32,
}

pub struct Sam3 {
    c: *mut RawCtx,
}
unsafe impl Send for Sam3 {}

impl Sam3 {
    /// dir = 모델 폴더(`models/sam3`)
    pub fn open(dir: &str, o: &Opts) -> Result<Sam3, String> {
        let d = CString::new(dir).map_err(|e| e.to_string())?;
        let mut err = vec![0 as c_char; 1024];
        let c = unsafe { sam3_open(d.as_ptr(), o, err.as_mut_ptr(), err.len()) };
        if c.is_null() {
            return Err(unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy().into_owned());
        }
        Ok(Sam3 { c })
    }
    fn err(&self) -> String {
        unsafe { CStr::from_ptr(sam3_error(self.c)) }.to_string_lossy().into_owned()
    }
    fn collect(&self, r: c_int, out: *mut RawInstance, n: c_int) -> Result<Vec<Instance>, String> {
        if r != 0 {
            return Err(self.err());
        }
        let mut v = Vec::with_capacity(n as usize);
        for i in 0..n as usize {
            let a = unsafe { &*out.add(i) };
            let len = ((a.x1 - a.x0).max(0) * (a.y1 - a.y0).max(0)) as usize;
            let mask = if len > 0 { unsafe { std::slice::from_raw_parts(a.mask, len) }.to_vec() } else { vec![] };
            v.push(Instance {
                prompt: a.prompt as usize,
                score: a.score,
                model_box: a.bx,
                x0: a.x0,
                y0: a.y0,
                x1: a.x1,
                y1: a.y1,
                track_id: a.track_id,
                mask,
            });
        }
        unsafe { sam3_free(out, n) };
        Ok(v)
    }
    /// 키프레임: 전체 검출(+ 추적기 짝 · 씨앗). rgb = RGB u8 HWC(호스트)
    pub fn segment(&mut self, rgb: &[u8], w: usize, h: usize, prompts: &[&str], thr: f32) -> Result<Vec<Instance>, String> {
        assert_eq!(rgb.len(), w * h * 3);
        let cs: Vec<CString> = prompts.iter().map(|p| CString::new(*p).unwrap()).collect();
        let ps: Vec<*const c_char> = cs.iter().map(|c| c.as_ptr()).collect();
        let mut out = std::ptr::null_mut();
        let mut n = 0;
        let r = unsafe { sam3_segment(self.c, rgb.as_ptr(), w as c_int, h as c_int, ps.len() as c_int, ps.as_ptr(), thr, &mut out, &mut n) };
        self.collect(r, out, n)
    }
    /// 키프레임 사이: 추적만(보이는 물체만)
    pub fn track(&mut self, rgb: &[u8], w: usize, h: usize) -> Result<Vec<Instance>, String> {
        assert_eq!(rgb.len(), w * h * 3);
        let mut out = std::ptr::null_mut();
        let mut n = 0;
        let r = unsafe { sam3_track(self.c, rgb.as_ptr(), w as c_int, h as c_int, &mut out, &mut n) };
        self.collect(r, out, n)
    }
    /// 장치 RGB(HWC u8) 판. 안전하지 않음: rgb_dev 는 유효한 CUDA 장치 포인터여야 함
    pub unsafe fn segment_dev(
        &mut self, rgb_dev: *const u8, w: usize, h: usize, prompts: &[&str], thr: f32, track: bool,
    ) -> Result<Vec<Instance>, String> {
        let cs: Vec<CString> = prompts.iter().map(|p| CString::new(*p).unwrap()).collect();
        let ps: Vec<*const c_char> = cs.iter().map(|c| c.as_ptr()).collect();
        let mut out = std::ptr::null_mut();
        let mut n = 0;
        let r = unsafe {
            sam3_segment_dev(self.c, rgb_dev, w as c_int, h as c_int, ps.len() as c_int, ps.as_ptr(), thr, track as c_int, &mut out, &mut n)
        };
        self.collect(r, out, n)
    }
    pub fn reset_tracks(&mut self) -> Result<(), String> {
        if unsafe { sam3_reset_tracks(self.c) } != 0 { Err(self.err()) } else { Ok(()) }
    }
    pub fn timing(&self) -> Timing {
        let mut m = [0f32; 6];
        unsafe { sam3_timing(self.c, m.as_mut_ptr()) };
        Timing { vision: m[0], text: m[1], detect: m[2], track: m[3], seed: m[4], total: m[5] }
    }
    pub fn gpu_bytes(&self) -> usize {
        unsafe { sam3_gpu_bytes(self.c) }
    }
}
impl Drop for Sam3 {
    fn drop(&mut self) {
        unsafe { sam3_close(self.c) }
    }
}
