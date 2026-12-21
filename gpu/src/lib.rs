//! PAM CUDA 커널(cuda/*.cu)의 Rust 쪽: 깊이 한 장([`Depth`] = MoGe-2 [`Moge`] → 책상 평면 맞춤 → 다시점 스테레오)과 시뮬 렌더러([`Raster`]).
//!
//! 지난 사진(회색 반 · 1/4 해상도)은 GPU 링 버퍼 [`HIST`] 칸에 머문다. 단계마다 CUDA 그래프 하나를 한 스트림에 차례로 올리고 한 장에 한 번만 기다린다.
//! 올리고 내리는 버퍼는 고정(pinned) 메모리라 호스트 쪽 복사가 한 번뿐이다.
use std::ffi::{CStr, CString, c_char};

pub mod da3;
pub mod vit;
pub mod sigpool;
pub mod fastsam;
pub mod onnx;
pub mod seg;
pub use da3::Da3;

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
    fn pam_stereo_error() -> *const c_char;
    fn pam_stereo_destroy(c: *mut Raw);
    fn pam_moge_create(w: i32, h: i32, tokens: i32) -> *mut Raw;
    fn pam_moge_weight(m: *mut Raw, name: *const c_char, nd: i32, dims: *const i64, data: *const f32);
    fn pam_moge_ready(m: *mut Raw) -> i32;
    fn pam_moge_error(m: *mut Raw) -> *const c_char;
    fn pam_moge_destroy(m: *mut Raw);
    fn pam_depth_create(w: i32, h: i32, m: *mut Raw, s: *mut Raw) -> *mut Raw;
    fn pam_depth_rgb(c: *mut Raw) -> *mut u8;
    fn pam_depth_model(c: *mut Raw) -> *mut f32;
    fn pam_depth_out(c: *mut Raw) -> *mut u16;
    fn pam_depth_run(
        c: *mut Raw, mode: i32, r: *const f64, p: *const f64, k: *const f64, desk_z: f64, slot: i32, nb: i32, slots: *const i32, rel: *const f32, kh: *const f32,
        kq: *const f32, kf: *const f32,
    ) -> i32;
    fn pam_depth_observe(c: *mut Raw, slot: i32) -> i32;
    fn pam_depth_aligned(c: *mut Raw) -> i32;
    fn pam_depth_error() -> *const c_char;
    fn pam_depth_destroy(c: *mut Raw);
}

fn err(what: &str) -> String {
    let e = unsafe { CStr::from_ptr(pam_stereo_error()) };
    format!("CUDA {what}: {}", e.to_string_lossy())
}

/// 이웃 하나: 링 칸 번호 + 상대 자세(이웃 카메라 좌표 = A x + b, A 행 우선 9 개 · b 3 개)
pub struct Neighbor {
    pub slot: usize,
    pub rel: [f32; 12],
}

/// 다시점 보정 한 장: 이 사진을 기록할 링 칸, 이웃들, 내부 값 (f, fy, cx, cy) 반 · 1/4 · 원 해상도
pub struct Mvs<'a> {
    pub slot: usize,
    pub nb: &'a [Neighbor],
    pub kh: [f32; 4],
    pub kq: [f32; 4],
    pub kf: [f32; 4],
}

/// 책상 평면 맞춤 방식
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Align {
    /// 모델 깊이 그대로
    Raw = 0,
    /// 배율 하나: 평면 깊이 / 모델 깊이 가 촘촘히 모인 가장 작은 구간의 중앙값
    Scale = 1,
    /// 배율 + 이동(깊이 공간, 평면 화소로 반복 최소제곱)
    Affine = 2,
    /// 배율 + 이동(역깊이 공간)
    AffineInv = 3,
}

/// 깊이 한 장을 GPU 안에서 끝까지(gpu/cuda/chain.cu): (MoGe-2 | 올린 모델 깊이) → 책상 평면 맞춤 → (다시점 스테레오) → mm.
/// 단계 사이 깊이는 장치에 머물고, 한 장에 한 번만 기다린다
pub struct Depth {
    raw: *mut Raw,
    w: usize,
    h: usize,
    moge: Option<Moge>,
    stereo: *mut Raw,
}

unsafe impl Send for Depth {}

impl Depth {
    /// moge 가 없으면 모델 깊이를 [`Depth::run`] 에 넘긴다. mvs = 다시점 보정(지난 사진 링 [`HIST`] 칸)
    pub fn new(w: usize, h: usize, moge: Option<Moge>, mvs: bool) -> Result<Depth, String> {
        if moge.as_ref().is_some_and(|m| m.size() != (w, h)) {
            return Err("MoGe 크기가 다름".into());
        }
        let stereo = if mvs { unsafe { pam_stereo_create(w as i32, h as i32) } } else { std::ptr::null_mut() };
        if mvs && stereo.is_null() {
            return Err(err("스테레오 시작 실패"));
        }
        let mr = moge.as_ref().map_or(std::ptr::null_mut(), |m| m.raw);
        let raw = unsafe { pam_depth_create(w as i32, h as i32, mr, stereo) };
        if raw.is_null() {
            if !stereo.is_null() {
                unsafe { pam_stereo_destroy(stereo) };
            }
            return Err(Self::fail("시작 실패"));
        }
        Ok(Depth { raw, w, h, moge, stereo })
    }

    fn fail(what: &str) -> String {
        let e = unsafe { CStr::from_ptr(pam_depth_error()) };
        format!("CUDA 깊이 {what}: {}", e.to_string_lossy())
    }

    pub fn size(&self) -> (usize, usize) {
        (self.w, self.h)
    }

    fn put_rgb(&mut self, rgb: &[u8]) {
        let n = self.w * self.h * 3;
        unsafe { std::slice::from_raw_parts_mut(pam_depth_rgb(self.raw), n) }.copy_from_slice(&rgb[..n]);
    }

    /// 사진 한 장 → 깊이(mm, 0 = 없음). model = MoGe 가 없을 때 모델 미터 깊이(w × h).
    /// cam = 세계 ← 카메라 회전(행 우선) · 위치, k = (f, fy, cx, cy). mvs 는 다시점 보정이 켜졌을 때만
    #[allow(clippy::too_many_arguments)]
    pub fn run(&mut self, rgb: &[u8], model: Option<&[f32]>, align: Align, cam_r: &[f64; 9], cam_p: &[f64; 3], k: &[f64; 4], desk_z: f64, mvs: Option<&Mvs>) -> Result<Vec<u16>, String> {
        let n = self.w * self.h;
        self.put_rgb(rgb);
        if self.moge.is_none() {
            let m = model.ok_or("모델 깊이가 없음")?;
            unsafe { std::slice::from_raw_parts_mut(pam_depth_model(self.raw), n) }.copy_from_slice(&m[..n]);
        }
        let (slot, nb) = mvs.map_or((0, 0), |v| (v.slot, v.nb.len().min(NB)));
        let slots: Vec<i32> = mvs.map_or(vec![], |v| v.nb[..nb].iter().map(|x| x.slot as i32).collect());
        let rel: Vec<f32> = mvs.map_or(vec![], |v| v.nb[..nb].iter().flat_map(|x| x.rel).collect());
        let z4 = [0f32; 4];
        let (kh, kq, kf) = mvs.map_or((z4, z4, z4), |v| (v.kh, v.kq, v.kf));
        let rc = unsafe {
            pam_depth_run(self.raw, align as i32, cam_r.as_ptr(), cam_p.as_ptr(), k.as_ptr(), desk_z, slot as i32, nb as i32, slots.as_ptr(), rel.as_ptr(), kh.as_ptr(), kq.as_ptr(), kf.as_ptr())
        };
        if rc != 0 {
            return Err(Self::fail("실행 실패"));
        }
        Ok(unsafe { std::slice::from_raw_parts(pam_depth_out(self.raw), n) }.to_vec())
    }

    /// 마지막 [`Depth::run`] 이 책상 평면에 맞췄는지. 못 맞춘 장(맞춤 방식이 raw 가 아닐 때)은 깊이가 모두 0
    pub fn aligned(&self) -> bool {
        unsafe { pam_depth_aligned(self.raw) != 0 }
    }

    /// 깊이 없이 사진만 다시점 링 slot 칸에 기록(다음 사진의 이웃이 된다)
    pub fn observe(&mut self, rgb: &[u8], slot: usize) -> Result<(), String> {
        self.put_rgb(rgb);
        if unsafe { pam_depth_observe(self.raw, slot as i32) } != 0 {
            return Err(Self::fail("기록 실패"));
        }
        Ok(())
    }
}

impl Drop for Depth {
    fn drop(&mut self) {
        unsafe {
            pam_depth_destroy(self.raw);
            if !self.stereo.is_null() {
                pam_stereo_destroy(self.stereo);
            }
        }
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
}

impl Drop for Moge {
    fn drop(&mut self) {
        unsafe { pam_moge_destroy(self.raw) }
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
