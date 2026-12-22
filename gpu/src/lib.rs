//! PAM CUDA 커널(cuda/*.cu)의 Rust 쪽: DA3 깊이([`Da3`]), 책상 평면 맞춤([`Depth`]), C-RADIOv4([`vit`]), 시뮬 렌더러([`Raster`]).
//! 올리고 내리는 버퍼는 고정(pinned) 메모리라 호스트 쪽 복사가 한 번뿐이다.
use std::ffi::{CStr, c_char};

pub mod da3;
pub mod vit;
pub mod sigpool;
pub use da3::Da3;

#[repr(C)]
struct Raw {
    _p: [u8; 0],
}

unsafe extern "C" {
    fn pam_depth_create(w: i32, h: i32) -> *mut Raw;
    fn pam_depth_model(c: *mut Raw) -> *mut f32;
    fn pam_depth_out(c: *mut Raw) -> *mut u16;
    fn pam_depth_run(c: *mut Raw, mode: i32, r: *const f64, p: *const f64, k: *const f64, desk_z: f64) -> i32;
    fn pam_depth_aligned(c: *mut Raw) -> i32;
    fn pam_depth_error() -> *const c_char;
    fn pam_depth_destroy(c: *mut Raw);
}

fn err(what: &str) -> String {
    let e = unsafe { CStr::from_ptr(pam_depth_error()) };
    format!("CUDA {what}: {}", e.to_string_lossy())
}

/// 책상 평면 맞춤 방식
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Align {
    /// 모델 깊이 그대로
    Raw = 0,
    /// 배율 하나: 평면 깊이 / 모델 깊이 가 촘촘히 모인 가장 작은 구간의 중앙값
    Scale = 1,
}

/// 모델 깊이 한 장의 책상 평면 맞춤(gpu/cuda/chain.cu): 올린 모델 깊이 → 배율 → mm. 한 장에 한 번만 기다린다
pub struct Depth {
    raw: *mut Raw,
    w: usize,
    h: usize,
}

unsafe impl Send for Depth {}

impl Depth {
    pub fn new(w: usize, h: usize) -> Result<Depth, String> {
        let raw = unsafe { pam_depth_create(w as i32, h as i32) };
        if raw.is_null() {
            return Err(err("깊이 시작 실패"));
        }
        Ok(Depth { raw, w, h })
    }

    pub fn size(&self) -> (usize, usize) {
        (self.w, self.h)
    }

    /// 모델 미터 깊이(w × h) → 맞춘 깊이(mm, 0 = 없음). cam = 세계 ← 카메라 회전(행 우선) · 위치, k = (f, fy, cx, cy)
    pub fn run(&mut self, model: &[f32], align: Align, cam_r: &[f64; 9], cam_p: &[f64; 3], k: &[f64; 4], desk_z: f64) -> Result<Vec<u16>, String> {
        let n = self.w * self.h;
        unsafe { std::slice::from_raw_parts_mut(pam_depth_model(self.raw), n) }.copy_from_slice(&model[..n]);
        if unsafe { pam_depth_run(self.raw, align as i32, cam_r.as_ptr(), cam_p.as_ptr(), k.as_ptr(), desk_z) } != 0 {
            return Err(err("깊이 실행 실패"));
        }
        Ok(unsafe { std::slice::from_raw_parts(pam_depth_out(self.raw), n) }.to_vec())
    }

    /// 마지막 [`Depth::run`] 이 책상 평면에 맞췄는지. 못 맞춘 장(맞춤 방식이 raw 가 아닐 때)은 깊이가 모두 0
    pub fn aligned(&self) -> bool {
        unsafe { pam_depth_aligned(self.raw) != 0 }
    }
}

impl Drop for Depth {
    fn drop(&mut self) {
        unsafe { pam_depth_destroy(self.raw) }
    }
}

unsafe extern "C" {
    fn pam_cuda_init() -> i32;
    fn pam_raster_create(w: i32, h: i32, tris: *const Tri, n: i32, ntex: i32) -> *mut Raw;
    fn pam_raster_tex(r: *mut Raw, i: i32, w: i32, h: i32, rgb: *const u8) -> i32;
    fn pam_raster_submit(r: *mut Raw, b: i32, cam_r: *const f64, cam_p: *const f64, k: *const f64, ns: i32, poses: *const f64, cols: *const f32) -> i32;
    fn pam_raster_submit_objs(r: *mut Raw, b: i32, cam_r: *const f64, cam_p: *const f64, k: *const f64, ns: i32, poses: *const f64, cols: *const f32, no: i32, opose: *const f64, omov: *const i32) -> i32;
    fn pam_raster_wait(r: *mut Raw, b: i32) -> i32;
    fn pam_raster_rgb(r: *mut Raw, b: i32) -> *mut u8;
    fn pam_raster_depth(r: *mut Raw, b: i32) -> *mut u16;
    fn pam_raster_tri_size() -> i32;
    fn pam_raster_destroy(r: *mut Raw);
}

/// 렌더러 삼각형: 꼭짓점(세계, 팔은 메쉬 틀) · UV · 재질(0 = 책상, 1 + t = 텍스처 t, -1 - s = 팔 자세 칸 s)
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Tri {
    pub v: [[f64; 3]; 3],
    pub uv: [[f32; 2]; 3],
    pub mat: i32,
    pub pad: i32,
}

/// 텍스처 하나: RGB8
pub struct Texture<'a> {
    pub w: usize,
    pub h: usize,
    pub rgb: &'a [u8],
}

/// CUDA 문맥을 다른 스레드에서 미리 만든다(첫 GPU 호출의 문맥 만들기를 다른 준비와 겹친다)
pub fn warm_up() {
    std::thread::spawn(|| unsafe {
        pam_cuda_init();
    });
}

/// 시뮬 손목 카메라 렌더러(GPU, gpu/cuda/raster.cu): 삼각형 · 텍스처는 한 번 올리고, 프레임마다 카메라 · 팔 자세만 바꾼다
pub struct Raster {
    raw: *mut Raw,
    w: usize,
    h: usize,
}

unsafe impl Send for Raster {}
// 장치 상태를 바꾸는 메서드는 모두 &mut self 라 & 로 나눠 가져도 안전하다
unsafe impl Sync for Raster {}

impl Raster {
    /// 삼각형과 텍스처 칸 수로 만든다. 텍스처는 [`Raster::texture`] 로 칸마다 올린다(그리기 전에 모두)
    pub fn new(w: usize, h: usize, tris: &[Tri], ntex: usize) -> Result<Raster, String> {
        assert_eq!(unsafe { pam_raster_tri_size() } as usize, std::mem::size_of::<Tri>());
        let raw = unsafe { pam_raster_create(w as i32, h as i32, tris.as_ptr(), tris.len() as i32, ntex as i32) };
        if raw.is_null() {
            return Err(err("렌더러 시작 실패"));
        }
        Ok(Raster { raw, w, h })
    }

    /// 텍스처 칸 i 를 올린다
    pub fn texture(&mut self, i: usize, t: &Texture) -> Result<(), String> {
        assert!(t.rgb.len() >= t.w * t.h * 3);
        if unsafe { pam_raster_tex(self.raw, i as i32, t.w as i32, t.h as i32, t.rgb.as_ptr()) } != 0 {
            return Err(err("텍스처 올리기 실패"));
        }
        Ok(())
    }

    /// 카메라(세계 ← 카메라 회전 행 우선 · 위치), 내부 값 (f, fy, cx, cy), 팔 자세(R 9 · p 3) · 색 → (RGB8, 깊이 mm)
    pub fn render(&mut self, cam_r: &[f64; 9], cam_p: &[f64; 3], k: &[f64; 4], poses: &[[f64; 12]], cols: &[[f32; 3]]) -> Result<(Vec<u8>, Vec<u16>), String> {
        self.submit(0, cam_r, cam_p, k, poses, cols)?;
        self.wait(0)
    }

    /// 칸 b(0 · 1)로 한 장을 GPU 에 올린다(기다리지 않음). 인자는 render 와 같다
    pub fn submit(&mut self, b: usize, cam_r: &[f64; 9], cam_p: &[f64; 3], k: &[f64; 4], poses: &[[f64; 12]], cols: &[[f32; 3]]) -> Result<(), String> {
        let rc = unsafe { pam_raster_submit(self.raw, b as i32, cam_r.as_ptr(), cam_p.as_ptr(), k.as_ptr(), poses.len() as i32, poses.as_ptr() as *const f64, cols.as_ptr() as *const f32) };
        if rc != 0 {
            return Err(err("렌더 실패"));
        }
        Ok(())
    }

    /// submit 과 같고, 물체 i(텍스처 칸 i)를 놓인 자리에서 objs[i] 변환(R 9 · p 3, 세계 → 세계)만큼 옮겨 그린다. None = 그대로
    pub fn submit_objs(&mut self, b: usize, cam_r: &[f64; 9], cam_p: &[f64; 3], k: &[f64; 4], poses: &[[f64; 12]], cols: &[[f32; 3]], objs: &[Option<[f64; 12]>]) -> Result<(), String> {
        let op: Vec<[f64; 12]> = objs.iter().map(|o| o.unwrap_or([0.0; 12])).collect();
        let om: Vec<i32> = objs.iter().map(|o| o.is_some() as i32).collect();
        let rc = unsafe {
            pam_raster_submit_objs(self.raw, b as i32, cam_r.as_ptr(), cam_p.as_ptr(), k.as_ptr(), poses.len() as i32, poses.as_ptr() as *const f64, cols.as_ptr() as *const f32,
                objs.len() as i32, op.as_ptr() as *const f64, om.as_ptr())
        };
        if rc != 0 {
            return Err(err("렌더 실패"));
        }
        Ok(())
    }

    /// 칸 b 의 장이 끝나길 기다려 (RGB8, 깊이 mm)
    pub fn wait(&mut self, b: usize) -> Result<(Vec<u8>, Vec<u16>), String> {
        if unsafe { pam_raster_wait(self.raw, b as i32) } != 0 {
            return Err(err("렌더 실패"));
        }
        let n = self.w * self.h;
        let rgb = unsafe { std::slice::from_raw_parts(pam_raster_rgb(self.raw, b as i32), n * 3) }.to_vec();
        let d = unsafe { std::slice::from_raw_parts(pam_raster_depth(self.raw, b as i32), n) }.to_vec();
        Ok((rgb, d))
    }
}

impl Drop for Raster {
    fn drop(&mut self) {
        unsafe { pam_raster_destroy(self.raw) }
    }
}
