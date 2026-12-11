//! PAM CUDA 커널(cuda/*.cu)의 Rust 쪽. 지금은 다시점 스테레오 보정([`Stereo`]).
//!
//! 지난 사진(회색 반 · 1/4 해상도)은 GPU 링 버퍼 [`HIST`] 칸에 머문다. 한 프레임은 CUDA 그래프 하나(인자 · RGB · 깊이 올리기 → 커널 → 깊이 내리기)를
//! 재생하고, 올리고 내리는 버퍼는 고정(pinned) 메모리라 호스트 쪽 복사가 한 번뿐이다.
use std::ffi::{CStr, c_char};

/// GPU 링 칸 수(지난 사진)
pub const HIST: usize = 60;
/// 한 번에 쓰는 이웃 사진 수
pub const NB: usize = 4;

#[repr(C)]
struct Raw {
    _p: [u8; 0],
}

unsafe extern "C" {
    fn pam_stereo_create(w: i32, h: i32) -> *mut Raw;
    fn pam_stereo_rgb(c: *mut Raw) -> *mut u8;
    fn pam_stereo_depth(c: *mut Raw) -> *mut f32;
    fn pam_stereo_observe(c: *mut Raw, slot: i32) -> i32;
    fn pam_stereo_refine(c: *mut Raw, slot: i32, nb: i32, slots: *const i32, rel: *const f32, r: *const f64, p: *const f64, kh: *const f32, kq: *const f32, kf: *const f32) -> i32;
    fn pam_stereo_error() -> *const c_char;
    fn pam_stereo_destroy(c: *mut Raw);
}

fn err(what: &str) -> String {
    let e = unsafe { CStr::from_ptr(pam_stereo_error()) };
    format!("CUDA 스테레오 {what}: {}", e.to_string_lossy())
}

/// 이웃 하나: 링 칸 번호 + 상대 자세(이웃 카메라 좌표 = A x + b, A 행 우선 9 개 · b 3 개)
pub struct Neighbor {
    pub slot: usize,
    pub rel: [f32; 12],
}

/// 현재 카메라 · 내부 값
pub struct Frame<'a> {
    /// 세계 ← 카메라 회전(행 우선) · 위치
    pub r: [f64; 9],
    pub p: [f64; 3],
    /// (f, fy, cx, cy): 반 · 1/4 · 원 해상도
    pub kh: [f32; 4],
    pub kq: [f32; 4],
    pub kf: [f32; 4],
    pub nb: &'a [Neighbor],
}

pub struct Stereo {
    raw: *mut Raw,
    w: usize,
    h: usize,
}

unsafe impl Send for Stereo {}

impl Stereo {
    pub fn new(w: usize, h: usize) -> Result<Stereo, String> {
        let raw = unsafe { pam_stereo_create(w as i32, h as i32) };
        if raw.is_null() {
            return Err(err("시작 실패"));
        }
        Ok(Stereo { raw, w, h })
    }

    pub fn size(&self) -> (usize, usize) {
        (self.w, self.h)
    }

    fn put_rgb(&mut self, rgb: &[u8]) {
        let dst = unsafe { std::slice::from_raw_parts_mut(pam_stereo_rgb(self.raw), self.w * self.h * 3) };
        dst.copy_from_slice(&rgb[..self.w * self.h * 3]);
    }

    /// 사진을 링 slot 칸에 기록(깊이 없이)
    pub fn observe(&mut self, rgb: &[u8], slot: usize) -> Result<(), String> {
        self.put_rgb(rgb);
        if unsafe { pam_stereo_observe(self.raw, slot as i32) } != 0 {
            return Err(err("기록 실패"));
        }
        Ok(())
    }

    /// 깊이 d(m, w × h)를 이웃들과 스테레오로 고치고, 사진을 링 slot 칸에 기록
    pub fn refine(&mut self, d: &mut [f32], rgb: &[u8], slot: usize, fr: &Frame) -> Result<(), String> {
        let n = self.w * self.h;
        self.put_rgb(rgb);
        let hd = unsafe { std::slice::from_raw_parts_mut(pam_stereo_depth(self.raw), n) };
        hd.copy_from_slice(&d[..n]);
        let nb = fr.nb.len().min(NB);
        let slots: Vec<i32> = fr.nb[..nb].iter().map(|x| x.slot as i32).collect();
        let rel: Vec<f32> = fr.nb[..nb].iter().flat_map(|x| x.rel).collect();
        let rc = unsafe {
            pam_stereo_refine(self.raw, slot as i32, nb as i32, slots.as_ptr(), rel.as_ptr(), fr.r.as_ptr(), fr.p.as_ptr(), fr.kh.as_ptr(), fr.kq.as_ptr(), fr.kf.as_ptr())
        };
        if rc != 0 {
            return Err(err("보정 실패"));
        }
        d[..n].copy_from_slice(hd);
        Ok(())
    }
}

impl Drop for Stereo {
    fn drop(&mut self) {
        unsafe { pam_stereo_destroy(self.raw) }
    }
}
