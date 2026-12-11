//! PAM CUDA 커널(cuda/*.cu)의 Rust 쪽: MoGe-2 깊이 추론([`Moge`])과 다시점 스테레오 보정([`Stereo`]).
//!
//! 지난 사진(회색 반 · 1/4 해상도)은 GPU 링 버퍼 [`HIST`] 칸에 머문다. 한 프레임은 CUDA 그래프 하나(인자 · RGB · 깊이 올리기 → 커널 → 깊이 내리기)를
//! 재생하고, 올리고 내리는 버퍼는 고정(pinned) 메모리라 호스트 쪽 복사가 한 번뿐이다.
use std::ffi::{CStr, CString, c_char};

pub mod onnx;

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
    fn pam_moge_create(w: i32, h: i32, tokens: i32) -> *mut Raw;
    fn pam_moge_weight(m: *mut Raw, name: *const c_char, nd: i32, dims: *const i64, data: *const f32);
    fn pam_moge_ready(m: *mut Raw) -> i32;
    fn pam_moge_error(m: *mut Raw) -> *const c_char;
    fn pam_moge_rgb(m: *mut Raw) -> *mut u8;
    fn pam_moge_depth(m: *mut Raw) -> *mut f32;
    fn pam_moge_run(m: *mut Raw) -> i32;
    fn pam_moge_destroy(m: *mut Raw);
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

/// MoGe-2 깊이(직접 짠 CUDA, gpu/cuda/moge.cu). 사진 크기 · 토큰 수는 만들 때 고정, 한 장 = CUDA 그래프 하나
pub struct Moge {
    raw: *mut Raw,
    w: usize,
    h: usize,
}

unsafe impl Send for Moge {}

impl Moge {
    /// ONNX 파일(MoGe-2 내보내기)의 가중치로 만든다. 법선 · 마스크 머리는 싣지 않는다
    pub fn open(path: &str, w: usize, h: usize, tokens: usize) -> Result<Moge, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        let m = onnx::parse(&bytes)?;
        // 이름 없는 initializer(MatMul · 위치 임베딩)는 쓰는 노드 이름으로 이름을 붙인다
        let mut alias: std::collections::HashMap<&str, String> = std::collections::HashMap::new();
        for n in &m.nodes {
            let nm = n.name.as_str();
            if n.op == "MatMul" && nm.starts_with("/encoder/blocks.") && n.inputs.len() == 2 && m.inits.contains_key(&n.inputs[1]) {
                let i: String = nm["/encoder/blocks.".len()..].chars().take_while(|c| c.is_ascii_digit()).collect();
                let part = ["attn/qkv", "attn/proj", "mlp/fc1", "mlp/fc2"].into_iter().find(|p| nm.contains(&format!("/{p}/")));
                if let Some(p) = part {
                    alias.insert(n.inputs[1].as_str(), format!("encoder.backbone.blocks.{i}.{}.weightT", p.replace('/', ".")));
                }
            }
            if nm == "/encoder/Reshape_1" {
                alias.insert(n.inputs[0].as_str(), "pos_patch".into());
            }
            if nm == "/encoder/Expand_1" {
                alias.insert(n.inputs[0].as_str(), "pos_cls".into());
            }
        }
        let raw = unsafe { pam_moge_create(w as i32, h as i32, tokens as i32) };
        if raw.is_null() {
            return Err("MoGe: CUDA 시작 실패".into());
        }
        let me = Moge { raw, w, h };
        for (k, t) in &m.inits {
            let name = alias.get(k.as_str()).cloned().unwrap_or_else(|| k.clone());
            if name.starts_with("normal_head") || name.starts_with("mask_head") || name.starts_with("onnx::") {
                continue;
            }
            let v = t.to_f32();
            let c = CString::new(name).unwrap();
            unsafe { pam_moge_weight(me.raw, c.as_ptr(), t.dims.len() as i32, t.dims.as_ptr(), v.as_ptr()) };
        }
        drop(m);
        drop(bytes);
        if unsafe { pam_moge_ready(me.raw) } != 0 {
            let e = unsafe { CStr::from_ptr(pam_moge_error(me.raw)) };
            return Err(format!("MoGe: {}", e.to_string_lossy()));
        }
        Ok(me)
    }

    pub fn size(&self) -> (usize, usize) {
        (self.w, self.h)
    }

    /// RGB(w × h × 3) → 모델 미터 깊이(w × h)
    pub fn run(&mut self, rgb: &[u8]) -> Result<Vec<f32>, String> {
        let n = self.w * self.h;
        unsafe { std::slice::from_raw_parts_mut(pam_moge_rgb(self.raw), n * 3) }.copy_from_slice(&rgb[..n * 3]);
        if unsafe { pam_moge_run(self.raw) } != 0 {
            return Err(err("MoGe 실행 실패"));
        }
        Ok(unsafe { std::slice::from_raw_parts(pam_moge_depth(self.raw), n) }.to_vec())
    }
}

impl Drop for Moge {
    fn drop(&mut self) {
        unsafe { pam_moge_destroy(self.raw) }
    }
}

unsafe extern "C" {
    fn pam_raster_create(w: i32, h: i32, tris: *const Tri, n: i32, tex: *const u8, tex_bytes: i64, tex_info: *const i64, ntex: i32) -> *mut Raw;
    fn pam_raster_render(r: *mut Raw, cam_r: *const f64, cam_p: *const f64, k: *const f64, ns: i32, poses: *const f64, cols: *const f32) -> i32;
    fn pam_raster_rgb(r: *mut Raw) -> *mut u8;
    fn pam_raster_depth(r: *mut Raw) -> *mut u16;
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

/// 시뮬 손목 카메라 렌더러(GPU, gpu/cuda/raster.cu): 삼각형 · 텍스처는 한 번 올리고, 프레임마다 카메라 · 팔 자세만 바꾼다
pub struct Raster {
    raw: *mut Raw,
    w: usize,
    h: usize,
}

unsafe impl Send for Raster {}

impl Raster {
    pub fn new(w: usize, h: usize, tris: &[Tri], tex: &[Texture]) -> Result<Raster, String> {
        assert_eq!(unsafe { pam_raster_tri_size() } as usize, std::mem::size_of::<Tri>());
        let mut data = vec![];
        let mut info = vec![];
        for t in tex {
            info.extend([data.len() as i64, t.w as i64, t.h as i64]);
            data.extend_from_slice(&t.rgb[..t.w * t.h * 3]);
        }
        let raw = unsafe { pam_raster_create(w as i32, h as i32, tris.as_ptr(), tris.len() as i32, data.as_ptr(), data.len() as i64, info.as_ptr(), tex.len() as i32) };
        if raw.is_null() {
            return Err(err("렌더러 시작 실패"));
        }
        Ok(Raster { raw, w, h })
    }

    /// 카메라(세계 ← 카메라 회전 행 우선 · 위치), 내부 값 (f, fy, cx, cy), 팔 자세(R 9 · p 3) · 색 → (RGB8, 깊이 mm)
    pub fn render(&mut self, cam_r: &[f64; 9], cam_p: &[f64; 3], k: &[f64; 4], poses: &[[f64; 12]], cols: &[[f32; 3]]) -> Result<(Vec<u8>, Vec<u16>), String> {
        let rc = unsafe { pam_raster_render(self.raw, cam_r.as_ptr(), cam_p.as_ptr(), k.as_ptr(), poses.len() as i32, poses.as_ptr() as *const f64, cols.as_ptr() as *const f32) };
        if rc != 0 {
            return Err(err("렌더 실패"));
        }
        let n = self.w * self.h;
        let rgb = unsafe { std::slice::from_raw_parts(pam_raster_rgb(self.raw), n * 3) }.to_vec();
        let d = unsafe { std::slice::from_raw_parts(pam_raster_depth(self.raw), n) }.to_vec();
        Ok((rgb, d))
    }
}

impl Drop for Raster {
    fn drop(&mut self) {
        unsafe { pam_raster_destroy(self.raw) }
    }
}
