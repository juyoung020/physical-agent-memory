//! pam-infer C ABI(`infer/core/include/pam/pam_infer.h`) 바인딩과 안전한 감싸개.

use std::ffi::{CStr, CString, c_char, c_int};

#[repr(C)]
pub struct RawModel {
    _p: [u8; 0],
}
#[repr(C)]
pub struct Opts {
    pub device: c_int,
    pub mem_limit_mb: usize,
    pub fp16: c_int,
    pub cache_dir: *const c_char,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RawInstance {
    pub prompt: c_int,
    pub score: f32,
    pub x0: c_int,
    pub y0: c_int,
    pub x1: c_int,
    pub y1: c_int,
    pub track_id: c_int,
    pub mask: *mut u8,
}

#[repr(C)]
pub struct RawMesh {
    pub nv: c_int,
    pub nf: c_int,
    pub verts: *mut f32,
    pub faces: *mut c_int,
    pub vert_conf: *mut f32,
    pub vert_rgb: *mut f32,
    pub t_cam_obj: [f32; 16],
    pub scale: f32,
    pub face_label: *mut u8,
}

/// 닫힌 물체 메쉬(sam3d): 물체 틀 꼭짓점 · 면 · 꼭짓점 신뢰도(보이는 면 높음) · 색, 카메라 틀 자세, 크기
#[derive(Clone, Debug, Default)]
pub struct Mesh {
    pub verts: Vec<[f32; 3]>,
    pub faces: Vec<[u32; 3]>,
    pub conf: Vec<f32>,
    pub rgb: Vec<[f32; 3]>,
    pub t_cam_obj: [f32; 16],
    pub scale: f32,
    /// 면마다 1 = 관측, 0 = 추정(모르면 빈 것)
    pub face_label: Vec<u8>,
}

/// 스트리밍 깊이 한 걸음의 정보(pam_depth_step_info)
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DepthStepInfo {
    pub scale: f32,
    pub gpu_ms: f32,
    pub wall_ms: f32,
    pub views: c_int,
    pub keyframe: c_int,
    pub ring: c_int,
}

/// 스트리밍 깊이 설정(pam_depth_stream_opts, 0 이하 = 모델 기본)
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DepthStreamOpts {
    pub kf_min_dist: f32,
    pub kf_min_angle_deg: f32,
    pub min_baseline: f32,
    pub max_dist: f32,
    pub max_angle_deg: f32,
}

unsafe extern "C" {
    fn pam_device_ok() -> c_int;
    fn pam_depth_step(m: *mut RawModel, rgb: *const u8, w: c_int, h: c_int, k: *const f32, t_wc: *const f32, kv: c_int, d: *mut f32, c: *mut f32, info: *mut DepthStepInfo) -> c_int;
    fn pam_depth_reset(m: *mut RawModel) -> c_int;
    fn pam_depth_config(m: *mut RawModel, o: *const DepthStreamOpts) -> c_int;
    fn pam_object_mesh(m: *mut RawModel, rgb: *const u8, w: c_int, h: c_int, mask: *const u8, depth: *const f32, k: *const f32, out: *mut RawMesh) -> c_int;
    fn pam_free_mesh(x: *mut RawMesh);
    fn pam_open(kind: *const c_char, dir: *const c_char, opts: *const Opts, err: *mut c_char, errlen: usize) -> *mut RawModel;
    fn pam_close(m: *mut RawModel);
    fn pam_last_error(m: *mut RawModel) -> *const c_char;
    fn pam_dim(m: *mut RawModel) -> c_int;
    fn pam_embed_images(m: *mut RawModel, n: c_int, rgb: *const *const u8, w: *const c_int, h: *const c_int, out: *mut f32, dim: c_int) -> c_int;
    fn pam_embed_texts(m: *mut RawModel, n: c_int, texts: *const *const c_char, out: *mut f32, dim: c_int) -> c_int;
    fn pam_embed_token_ids(m: *mut RawModel, n: c_int, ids: *const i32, ctx: c_int, out: *mut f32, dim: c_int) -> c_int;
    fn pam_segment(
        m: *mut RawModel, rgb: *const u8, w: c_int, h: c_int, np: c_int, prompts: *const *const c_char, thr: f32, track: c_int,
        out: *mut *mut RawInstance, n_out: *mut c_int,
    ) -> c_int;
    fn pam_free_masks(a: *mut RawInstance, n: c_int);
    fn pam_depth_mv(
        m: *mut RawModel, n: c_int, rgb: *const *const u8, w: c_int, h: c_int, k: *const f32, t_wc: *const f32, depth: *mut f32, conf: *mut f32,
    ) -> c_int;
}

/// 모델 하나(한 스레드에서 부름, 다른 모델과는 동시에 불러도 됨)
pub struct Model {
    m: *mut RawModel,
}
unsafe impl Send for Model {}

/// 분할 인스턴스(마스크는 상자 안, 행 우선, 1 = 물체)
#[derive(Clone, Debug)]
pub struct Instance {
    pub prompt: usize,
    pub score: f32,
    pub bbox: [usize; 4],
    pub track_id: i32,
    pub mask: Vec<u8>,
}

impl Model {
    /// kind: "pe-core" · "dinov3" · "sam3" · "da3mv", dir: 모델 폴더(safetensors · 토크나이저)
    pub fn open(kind: &str, dir: &str, mem_limit_mb: usize, cache_dir: &str) -> Result<Model, String> {
        let (k, d, c) = (CString::new(kind).unwrap(), CString::new(dir).unwrap(), CString::new(cache_dir).unwrap());
        let o = Opts { device: 0, mem_limit_mb, fp16: 1, cache_dir: c.as_ptr() };
        let mut err = vec![0 as c_char; 1024];
        let m = unsafe { pam_open(k.as_ptr(), d.as_ptr(), &o, err.as_mut_ptr(), err.len()) };
        if m.is_null() {
            return Err(unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy().into_owned());
        }
        Ok(Model { m })
    }
    fn err(&self) -> String {
        unsafe { CStr::from_ptr(pam_last_error(self.m)) }.to_string_lossy().into_owned()
    }
    fn ok(&self, r: c_int) -> Result<(), String> {
        if r == 0 { Ok(()) } else if r == -2 { Err("not supported by this model".into()) } else { Err(self.err()) }
    }
    pub fn dim(&self) -> usize {
        unsafe { pam_dim(self.m) }.max(0) as usize
    }
    /// 사진 여럿(RGB u8, 크기 제각각) → 길이 1 벡터들
    pub fn embed_images(&mut self, ims: &[(&[u8], usize, usize)]) -> Result<Vec<Vec<f32>>, String> {
        let d = self.dim();
        let ptrs: Vec<*const u8> = ims.iter().map(|x| x.0.as_ptr()).collect();
        let w: Vec<c_int> = ims.iter().map(|x| x.1 as c_int).collect();
        let h: Vec<c_int> = ims.iter().map(|x| x.2 as c_int).collect();
        let mut out = vec![0f32; ims.len() * d];
        self.ok(unsafe { pam_embed_images(self.m, ims.len() as c_int, ptrs.as_ptr(), w.as_ptr(), h.as_ptr(), out.as_mut_ptr(), d as c_int) })?;
        Ok(out.chunks(d.max(1)).map(|c| c.to_vec()).collect())
    }
    pub fn embed_texts(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>, String> {
        let d = self.dim();
        let cs: Vec<CString> = texts.iter().map(|t| CString::new(*t).unwrap()).collect();
        let ptrs: Vec<*const c_char> = cs.iter().map(|c| c.as_ptr()).collect();
        let mut out = vec![0f32; texts.len() * d];
        self.ok(unsafe { pam_embed_texts(self.m, texts.len() as c_int, ptrs.as_ptr(), out.as_mut_ptr(), d as c_int) })?;
        Ok(out.chunks(d.max(1)).map(|c| c.to_vec()).collect())
    }
    /// 토큰 id 묶음(n × ctx) → 길이 1 벡터들
    pub fn embed_token_ids(&mut self, ids: &[i32], ctx: usize) -> Result<Vec<Vec<f32>>, String> {
        let d = self.dim();
        let n = ids.len() / ctx;
        let mut out = vec![0f32; n * d];
        self.ok(unsafe { pam_embed_token_ids(self.m, n as c_int, ids.as_ptr(), ctx as c_int, out.as_mut_ptr(), d as c_int) })?;
        Ok(out.chunks(d.max(1)).map(|c| c.to_vec()).collect())
    }
    pub fn segment(&mut self, rgb: &[u8], w: usize, h: usize, prompts: &[&str], thr: f32, track: bool) -> Result<Vec<Instance>, String> {
        let cs: Vec<CString> = prompts.iter().map(|t| CString::new(*t).unwrap()).collect();
        let ptrs: Vec<*const c_char> = cs.iter().map(|c| c.as_ptr()).collect();
        let (mut out, mut n): (*mut RawInstance, c_int) = (std::ptr::null_mut(), 0);
        self.ok(unsafe {
            pam_segment(self.m, rgb.as_ptr(), w as c_int, h as c_int, ptrs.len() as c_int, ptrs.as_ptr(), thr, track as c_int, &mut out, &mut n)
        })?;
        let raw = unsafe { std::slice::from_raw_parts(out, n.max(0) as usize) };
        let v = raw
            .iter()
            .map(|r| {
                let (bw, bh) = ((r.x1 - r.x0).max(0) as usize, (r.y1 - r.y0).max(0) as usize);
                Instance {
                    prompt: r.prompt as usize,
                    score: r.score,
                    bbox: [r.x0 as usize, r.y0 as usize, r.x1 as usize, r.y1 as usize],
                    track_id: r.track_id,
                    mask: if r.mask.is_null() { vec![] } else { unsafe { std::slice::from_raw_parts(r.mask, bw * bh) }.to_vec() },
                }
            })
            .collect();
        unsafe { pam_free_masks(out, n) };
        Ok(v)
    }
    /// 여러 시점 깊이: rgb n 장(같은 크기), K[n][9], T_wc[n][16](OpenCV 카메라 → 세계) → 깊이 n 장(m)
    pub fn depth_mv(&mut self, rgb: &[&[u8]], w: usize, h: usize, k: &[[f32; 9]], t_wc: &[[f32; 16]]) -> Result<Vec<Vec<f32>>, String> {
        let n = rgb.len();
        let ptrs: Vec<*const u8> = rgb.iter().map(|x| x.as_ptr()).collect();
        let mut d = vec![0f32; n * w * h];
        self.ok(unsafe {
            pam_depth_mv(self.m, n as c_int, ptrs.as_ptr(), w as c_int, h as c_int, k.as_ptr() as *const f32, t_wc.as_ptr() as *const f32, d.as_mut_ptr(), std::ptr::null_mut())
        })?;
        Ok(d.chunks(w * h).map(|c| c.to_vec()).collect())
    }
}
impl Model {
    /// 사진 + 물체 마스크(사진 크기) + 깊이(사진 크기 미터, 없으면 None) + K → 닫힌 메쉬(sam3d)
    pub fn object_mesh(&mut self, rgb: &[u8], w: usize, h: usize, mask: &[u8], depth: Option<&[f32]>, k: &[f32; 9]) -> Result<Mesh, String> {
        let mut r = RawMesh {
            nv: 0, nf: 0, verts: std::ptr::null_mut(), faces: std::ptr::null_mut(), vert_conf: std::ptr::null_mut(), vert_rgb: std::ptr::null_mut(),
            t_cam_obj: [0.0; 16], scale: 1.0, face_label: std::ptr::null_mut(),
        };
        let dp = depth.map(|d| d.as_ptr()).unwrap_or(std::ptr::null());
        self.ok(unsafe { pam_object_mesh(self.m, rgb.as_ptr(), w as c_int, h as c_int, mask.as_ptr(), dp, k.as_ptr(), &mut r) })?;
        let (nv, nf) = (r.nv.max(0) as usize, r.nf.max(0) as usize);
        let v = unsafe { std::slice::from_raw_parts(r.verts, nv * 3) };
        let f = unsafe { std::slice::from_raw_parts(r.faces, nf * 3) };
        let mesh = Mesh {
            verts: v.chunks(3).map(|c| [c[0], c[1], c[2]]).collect(),
            faces: f.chunks(3).map(|c| [c[0] as u32, c[1] as u32, c[2] as u32]).collect(),
            conf: if r.vert_conf.is_null() { vec![] } else { unsafe { std::slice::from_raw_parts(r.vert_conf, nv) }.to_vec() },
            rgb: if r.vert_rgb.is_null() { vec![] } else { unsafe { std::slice::from_raw_parts(r.vert_rgb, nv * 3) }.chunks(3).map(|c| [c[0], c[1], c[2]]).collect() },
            t_cam_obj: r.t_cam_obj,
            scale: r.scale,
            face_label: if r.face_label.is_null() { vec![] } else { unsafe { std::slice::from_raw_parts(r.face_label, nf) }.to_vec() },
        };
        unsafe { pam_free_mesh(&mut r) };
        Ok(mesh)
    }
}
impl Model {
    /// 스트리밍 깊이(da3mv): 현재 사진 + 모델 안 키프레임 링 → 현재 사진 깊이(미터, w*h) · 확신도
    pub fn depth_step(&mut self, rgb: &[u8], w: usize, h: usize, k: &[f32; 9], t_wc: &[f32; 16], views: usize) -> Result<(Vec<f32>, Vec<f32>, DepthStepInfo), String> {
        let (mut d, mut c, mut info) = (vec![0f32; w * h], vec![0f32; w * h], DepthStepInfo::default());
        self.ok(unsafe { pam_depth_step(self.m, rgb.as_ptr(), w as c_int, h as c_int, k.as_ptr(), t_wc.as_ptr(), views as c_int, d.as_mut_ptr(), c.as_mut_ptr(), &mut info) })?;
        Ok((d, c, info))
    }
    pub fn depth_config(&mut self, o: &DepthStreamOpts) -> Result<(), String> {
        self.ok(unsafe { pam_depth_config(self.m, o) })
    }
    pub fn depth_reset(&mut self) -> Result<(), String> {
        self.ok(unsafe { pam_depth_reset(self.m) })
    }
}
impl Drop for Model {
    fn drop(&mut self) {
        unsafe { pam_close(self.m) };
    }
}

/// 장치 문맥이 멀쩡한지(sticky CUDA 오류 뒤에는 false: 프로세스를 다시 띄워야 함)
pub fn device_ok() -> bool {
    unsafe { pam_device_ok() != 0 }
}
