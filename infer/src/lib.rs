//! pam-infer: safetensors 가중치를 읽어 직접 짠 CUDA 커널(FP32)로 모델을 돌린다.
//!
//! - [`Ada`]: AdaPoinTr(PCN) 점 구름 완성. 입력 [B][2048][3] → 출력 [B][16384][3], 버퍼는 최대 배치로 한 번 잡고 배치 크기마다 CUDA 그래프 하나.
//! - [`Score`]: 완성 가설 채점(관측 맞음 · 본 빈 곳 침범)을 장치에서.
//! - [`Pinned`]: 고정 호스트 메모리(올리고 내리기를 한 번 복사로).
//! - [`complete::Completer`]: 물체 하나의 관측 점 → 가설 채점 · 정합까지 마친 완성 점(세계 좌표).
//! - [`sam3::Sam3`]: SAM 3 글 프롬프트 분할(지도의 물체 마스크).
//! - [`mesh`]: 완성 점 + 믿을 만한 관측 점 → 매끈한 닫힌 면(칸 채움 · surface nets · Taubin, CPU).
//! - [`gauge`]: 면의 벽 두께 · 속 지름 · 높이.
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::Path;

pub mod complete;
pub mod gauge;
pub mod mesh;
pub mod nn;
pub mod sam3;

pub const ADA_IN: usize = 2048;
pub const ADA_OUT: usize = 16384;

#[repr(C)]
struct Raw {
    _p: [u8; 0],
}

unsafe extern "C" {
    fn pi_ada_create(maxb: i32) -> *mut Raw;
    fn pi_ada_weight(m: *mut Raw, name: *const c_char, n: i64, data: *const f32);
    fn pi_ada_ready(m: *mut Raw) -> i32;
    fn pi_ada_error(m: *mut Raw) -> *const c_char;
    fn pi_ada_input(m: *mut Raw) -> *mut f32;
    fn pi_ada_output(m: *mut Raw) -> *mut f32;
    fn pi_ada_stream(m: *mut Raw) -> *mut c_void;
    fn pi_ada_forward(m: *mut Raw, b: i32) -> i32;
    fn pi_ada_forward_eager(m: *mut Raw, b: i32) -> i32;
    fn pi_ada_destroy(m: *mut Raw);
    fn pi_ada_debug_rank(m: *mut Raw, idx: *const i32, b: i32);
    fn pi_ada_debug_get(m: *mut Raw, which: i32, b: i32, dst: *mut f32);
    fn pi_score_create(max_h: i32, max_o: i32, max_obs: i32, max_v: i32, dw: i32, dh: i32) -> *mut Raw;
    fn pi_score_views(s: *mut Raw, st: *mut c_void, at: i32, n: i32, vp: *const f32, depth: *const f32);
    fn pi_score_run(
        s: *mut Raw, st: *mut c_void, y: *const f32, h: i32, xf: *const f32, hobj: *const i32, o: i32, obs: *const f32, nobs: *const i32, ov: *const i32,
        desk_z: f32, margin: f32, mrel: f32, out: *mut f32,
    );
    fn pi_score_take(s: *mut Raw, st: *mut c_void, h: i32, pts: *mut f32, bad: *mut u8);
    fn pi_score_destroy(s: *mut Raw);
    fn pi_host_alloc(bytes: usize) -> *mut c_void;
    fn pi_host_free(p: *mut c_void);
    fn pi_h2d(dst: *mut c_void, src: *const c_void, bytes: usize, st: *mut c_void) -> i32;
    fn pi_sync(st: *mut c_void) -> i32;
    fn pi_last_error() -> *const c_char;
    fn pi_mem(used: *mut f64, total: *mut f64);
}

fn last_err() -> String {
    unsafe { CStr::from_ptr(pi_last_error()) }.to_string_lossy().into_owned()
}

/// 장치 메모리 사용(MB, 장치 전체) · 전체
pub fn mem_mb() -> (f64, f64) {
    let (mut u, mut t) = (0.0, 0.0);
    unsafe { pi_mem(&mut u, &mut t) };
    (u, t)
}

/// 고정 호스트 메모리 T 배열(0 으로 채움)
pub struct Pinned<T: Copy> {
    p: *mut T,
    n: usize,
}
unsafe impl<T: Copy> Send for Pinned<T> {}

impl<T: Copy> Pinned<T> {
    pub fn new(n: usize) -> Result<Pinned<T>, String> {
        let p = unsafe { pi_host_alloc(n.max(1) * std::mem::size_of::<T>()) } as *mut T;
        if p.is_null() {
            return Err(format!("고정 메모리 {} B 실패: {}", n * std::mem::size_of::<T>(), last_err()));
        }
        unsafe { std::ptr::write_bytes(p, 0, n.max(1)) };
        Ok(Pinned { p, n })
    }
    pub fn as_ptr(&self) -> *const T {
        self.p
    }
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.p
    }
}
impl<T: Copy> std::ops::Deref for Pinned<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.p, self.n) }
    }
}
impl<T: Copy> std::ops::DerefMut for Pinned<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.p, self.n) }
    }
}
impl<T: Copy> Drop for Pinned<T> {
    fn drop(&mut self) {
        unsafe { pi_host_free(self.p as *mut c_void) };
    }
}

/// safetensors(F32) 읽기: (이름, 값) 차례로 f 에
pub fn read_safetensors(path: &Path, mut f: impl FnMut(&str, &[f32])) -> Result<usize, String> {
    let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if b.len() < 8 {
        return Err("safetensors 머리 없음".into());
    }
    let hl = u64::from_le_bytes(b[..8].try_into().unwrap()) as usize;
    let hdr: serde_json::Value = serde_json::from_slice(&b[8..8 + hl]).map_err(|e| format!("safetensors 머리: {e}"))?;
    let data = &b[8 + hl..];
    let mut n = 0;
    let mut buf: Vec<f32> = vec![];
    for (name, v) in hdr.as_object().ok_or("safetensors 머리 형식")? {
        if name == "__metadata__" {
            continue;
        }
        if v["dtype"] != "F32" {
            return Err(format!("{name}: F32 만 읽음({})", v["dtype"]));
        }
        let (s, e) = (v["data_offsets"][0].as_u64().unwrap_or(0) as usize, v["data_offsets"][1].as_u64().unwrap_or(0) as usize);
        buf.clear();
        buf.extend(data[s..e].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())));
        f(name, &buf);
        n += 1;
    }
    Ok(n)
}

/// AdaPoinTr(PCN) 모델: 장치 입력 · 출력 버퍼와 자기 스트림을 든다
pub struct Ada {
    m: *mut Raw,
    pub maxb: usize,
}
unsafe impl Send for Ada {}

impl Ada {
    pub fn open(path: &Path, maxb: usize) -> Result<Ada, String> {
        let m = unsafe { pi_ada_create(maxb as i32) };
        if m.is_null() {
            return Err(format!("AdaPoinTr 만들기 실패: {}", last_err()));
        }
        let a = Ada { m, maxb };
        read_safetensors(path, |name, v| {
            let c = CString::new(name).unwrap();
            unsafe { pi_ada_weight(m, c.as_ptr(), v.len() as i64, v.as_ptr()) };
        })?;
        if unsafe { pi_ada_ready(m) } == 0 {
            return Err(format!("AdaPoinTr 준비 실패: {}", a.error()));
        }
        Ok(a)
    }
    fn error(&self) -> String {
        unsafe { CStr::from_ptr(pi_ada_error(self.m)) }.to_string_lossy().into_owned()
    }
    pub fn stream(&self) -> *mut c_void {
        unsafe { pi_ada_stream(self.m) }
    }
    pub fn input_dev(&self) -> *mut f32 {
        unsafe { pi_ada_input(self.m) }
    }
    pub fn output_dev(&self) -> *const f32 {
        unsafe { pi_ada_output(self.m) }
    }
    /// 고정 메모리의 입력 b 개([b][2048][3])를 올림(비동기)
    pub fn upload(&mut self, x: &Pinned<f32>, b: usize) -> Result<(), String> {
        let n = b * ADA_IN * 3;
        assert!(x.len() >= n && b <= self.maxb);
        let ok = unsafe { pi_h2d(self.input_dev() as *mut c_void, x.as_ptr() as *const c_void, n * 4, self.stream()) };
        if ok == 0 { Err(last_err()) } else { Ok(()) }
    }
    /// 한 번 돌림(비동기, CUDA 그래프). eager = 그래프 없이
    pub fn forward(&mut self, b: usize, eager: bool) -> Result<(), String> {
        let ok = unsafe { if eager { pi_ada_forward_eager(self.m, b as i32) } else { pi_ada_forward(self.m, b as i32) } };
        if ok == 0 { Err(format!("AdaPoinTr 실행: {} {}", self.error(), last_err())) } else { Ok(()) }
    }
    /// 확인용: 질의 순위를 정해 줌(그래프 없이 돌릴 때)
    pub fn debug_rank(&mut self, idx: Option<&[i32]>, b: usize) {
        unsafe { pi_ada_debug_rank(self.m, idx.map_or(std::ptr::null(), |v| v.as_ptr()), b as i32) };
    }
    /// 확인용: 중간 값(0 거친 점 [b][768][3], 1 순위 점수 [b][768], 2 전역 특징 [b][1024])
    pub fn debug_get(&self, which: i32, b: usize) -> Vec<f32> {
        let n = [768 * 3, 768, 1024, 512, 2048 * 16][which as usize] * b;
        let mut v = vec![0f32; n];
        unsafe { pi_ada_debug_get(self.m, which, b as i32, v.as_mut_ptr()) };
        v
    }
    pub fn sync(&self) -> Result<(), String> {
        if unsafe { pi_sync(self.stream()) } == 0 { Err(last_err()) } else { Ok(()) }
    }
    /// 출력 b 개를 고정 메모리로 내림(비동기)
    pub fn download(&self, y: &mut Pinned<f32>, b: usize) -> Result<(), String> {
        let n = b * ADA_OUT * 3;
        assert!(y.len() >= n);
        unsafe extern "C" {
            fn pi_d2h(dst: *mut c_void, src: *const c_void, bytes: usize, st: *mut c_void) -> i32;
        }
        let ok = unsafe { pi_d2h(y.as_mut_ptr() as *mut c_void, self.output_dev() as *const c_void, n * 4, self.stream()) };
        if ok == 0 { Err(last_err()) } else { Ok(()) }
    }
}

impl Drop for Ada {
    fn drop(&mut self) {
        unsafe { pi_ada_destroy(self.m) };
    }
}

/// 가설 채점 장치 버퍼(모델 스트림에서 돈다)
pub struct Score {
    s: *mut Raw,
    pub max_h: usize,
    pub max_o: usize,
    pub max_obs: usize,
    pub max_v: usize,
    pub dw: usize,
    pub dh: usize,
}
unsafe impl Send for Score {}

impl Score {
    pub fn new(max_h: usize, max_o: usize, max_obs: usize, max_v: usize, dw: usize, dh: usize) -> Result<Score, String> {
        let s = unsafe { pi_score_create(max_h as i32, max_o as i32, max_obs as i32, max_v as i32, dw as i32, dh as i32) };
        if s.is_null() {
            return Err(format!("채점 버퍼 실패: {}", last_err()));
        }
        Ok(Score { s, max_h, max_o, max_obs, max_v, dw, dh })
    }
    /// 시점 at..at+n 의 자세(16 개씩) · 깊이([n][dh][dw])를 올림
    pub fn views(&mut self, st: *mut c_void, at: usize, n: usize, vp: &[f32], depth: &[f32]) {
        assert!(at + n <= self.max_v && vp.len() >= n * 16 && depth.len() >= n * self.dw * self.dh);
        unsafe { pi_score_views(self.s, st, at as i32, n as i32, vp.as_ptr(), depth.as_ptr()) };
    }
    #[allow(clippy::too_many_arguments)]
    pub fn run(&mut self, st: *mut c_void, y: *const f32, h: usize, xf: &[f32], hobj: &[i32], o: usize, obs: &[f32], nobs: &[i32], ov: &[i32], desk_z: f32,
               margin: f32, mrel: f32, out: &mut [f32]) {
        assert!(h <= self.max_h && o <= self.max_o && xf.len() >= h * 12 && obs.len() >= o * self.max_obs * 3 && out.len() >= h * 2);
        unsafe {
            pi_score_run(self.s, st, y, h as i32, xf.as_ptr(), hobj.as_ptr(), o as i32, obs.as_ptr(), nobs.as_ptr(), ov.as_ptr(), desk_z, margin, mrel, out.as_mut_ptr())
        };
    }
    /// 가설 h 의 세계 점([16384][3])과 빈 곳 표시를 내림
    pub fn take(&mut self, st: *mut c_void, h: usize, pts: &mut [f32], bad: &mut [u8]) {
        assert!(pts.len() >= ADA_OUT * 3 && bad.len() >= ADA_OUT);
        unsafe { pi_score_take(self.s, st, h as i32, pts.as_mut_ptr(), bad.as_mut_ptr()) };
    }
}

impl Drop for Score {
    fn drop(&mut self) {
        unsafe { pi_score_destroy(self.s) };
    }
}
