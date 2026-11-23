//! pam-sam3d: 닫힌 물체 메쉬의 기하 단계(`infer/sam3d/include/pam/sam3d.h`) 바인딩.
//! 메쉬 생성(사진 + 마스크 → 메쉬)은 `pam_infer` 의 `object_mesh`(kind "sam3d").
//! 좌표: 물체 틀(미터). 카메라 틀은 OpenCV. 행렬은 4×4 행 우선. `x_cam = R·(scale·x_obj) + t`.
#![allow(clippy::missing_safety_doc)]
use std::ffi::{CStr, c_char, c_int};

// libpam_sam3d.a 를 링크하는 쪽(pam-infer-sys)을 끌어옴
#[cfg(feature = "link")]
pub use pam_infer as _link;

/// 꼭짓점 표지
pub const INFERRED: u8 = 0;
pub const MEASURED: u8 = 1;
pub const CONTACT: u8 = 2;

#[repr(C)]
struct Raw {
    nv: c_int,
    nf: c_int,
    verts: *mut f32,
    faces: *mut c_int,
    vlabel: *mut u8,
    flabel: *mut u8,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Fit {
    /// 짝 지은 점 거리 rms(m, 먼 10% 뺌)
    pub rms: f32,
    /// 중앙값(m)
    pub median: f32,
    /// 짝 지은 비율
    pub inlier: f32,
    pub iters: c_int,
}
#[repr(C)]
struct RawView {
    depth: *const f32,
    mask: *const u8,
    w: c_int,
    h: c_int,
    k: [f32; 9],
    t_cam_obj: [f32; 16],
}
#[repr(C)]
#[derive(Default)]
struct ViewReport {
    n_measured: c_int,
    nv: c_int,
}
#[repr(C)]
struct RawContact {
    p1: [f32; 3],
    p2: [f32; 3],
    width: f32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ContactReport {
    /// 축을 따라 잰 두께(m), 첫 접촉 전 · 후
    pub before: f32,
    pub after: f32,
    /// 축 크기 비(마지막 접촉)
    pub s: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GenOpts {
    /// 희소 구조 shortcut 단계(0 = 4)
    pub ss_steps: c_int,
    /// 구조 잠재 단계(0 = 12)
    pub slat_steps: c_int,
    pub ss_cfg: f32,
    pub slat_cfg: f32,
    /// 1 = 가중치 장치 상주
    pub resident: c_int,
    pub mem_limit_mb: usize,
    pub seed: u64,
}
#[repr(C)]
struct RawGen {
    _p: [u8; 0],
}

unsafe extern "C" {
    fn pam_s3d_open(w: *const c_char, o: *const GenOpts, err: *mut c_char, errlen: usize) -> *mut RawGen;
    fn pam_s3d_close(g: *mut RawGen);
    fn pam_s3d_generate(g: *mut RawGen, rgb: *const u8, mask: *const u8, depth: *const f32, k: *const f32, w: c_int, h: c_int, out: *mut Raw, t: *mut f32, scale: *mut f32, ms: *mut f32) -> c_int;
    fn pam_s3d_last_error() -> *const c_char;
    fn pam_s3d_free_mesh(m: *mut Raw);
    fn pam_s3d_free_meshes(m: *mut Raw, n: c_int);
    fn pam_s3d_depth_points(depth: *const f32, mask: *const u8, w: c_int, h: c_int, k: *const f32, stride: c_int, out: *mut *mut f32, n: *mut c_int) -> c_int;
    fn pam_s3d_watertight(i: *const Raw, res: c_int, o: *mut Raw) -> c_int;
    fn pam_s3d_simplify(i: *const Raw, target: c_int, o: *mut Raw) -> c_int;
    fn pam_s3d_convex_decomp(i: *const Raw, res: c_int, max_hulls: c_int, max_verts: c_int, conc: f32, o: *mut *mut Raw, n: *mut c_int) -> c_int;
    fn pam_s3d_align(m: *const Raw, pts: *const f32, n: c_int, k: *const f32, w: c_int, h: c_int, fix_scale: c_int, t: *mut f32, scale: *mut f32, fit: *mut Fit) -> c_int;
    fn pam_s3d_refine_views(i: *const Raw, n: c_int, v: *const RawView, res: c_int, trunc: f32, o: *mut Raw, rep: *mut ViewReport) -> c_int;
    fn pam_s3d_refine_contact(m: *mut Raw, n: c_int, c: *const RawContact, rep: *mut ContactReport) -> c_int;
    fn pam_s3d_volume(m: *const Raw) -> f64;
    fn pam_s3d_is_watertight(m: *const Raw) -> c_int;
    fn pam_s3d_extents(m: *const Raw, ext: *mut f32) -> c_int;
    fn free(p: *mut std::ffi::c_void);
}

fn err() -> String {
    unsafe { CStr::from_ptr(pam_s3d_last_error()).to_string_lossy().into_owned() }
}
fn ok(rc: c_int) -> Result<(), String> {
    if rc == 0 { Ok(()) } else { Err(err()) }
}

/// 메쉬(물체 틀). labels 는 꼭짓점마다 INFERRED · MEASURED · CONTACT(비면 전부 INFERRED)
#[derive(Clone, Debug, Default)]
pub struct Mesh {
    pub verts: Vec<[f32; 3]>,
    pub faces: Vec<[u32; 3]>,
    pub labels: Vec<u8>,
}

impl Mesh {
    fn raw(&mut self) -> Raw {
        if self.labels.len() != self.verts.len() {
            self.labels = vec![INFERRED; self.verts.len()];
        }
        Raw {
            nv: self.verts.len() as c_int,
            nf: self.faces.len() as c_int,
            verts: self.verts.as_mut_ptr() as *mut f32,
            faces: self.faces.as_mut_ptr() as *mut c_int,
            vlabel: self.labels.as_mut_ptr(),
            flabel: std::ptr::null_mut(),
        }
    }
    /// C 가 malloc 한 메쉬를 옮겨 담고 푼다
    unsafe fn take(r: &mut Raw) -> Mesh {
        let nv = r.nv.max(0) as usize;
        let nf = r.nf.max(0) as usize;
        let m = unsafe {
            Mesh {
                verts: std::slice::from_raw_parts(r.verts as *const [f32; 3], nv).to_vec(),
                faces: std::slice::from_raw_parts(r.faces as *const [u32; 3], nf).to_vec(),
                labels: if r.vlabel.is_null() { vec![INFERRED; nv] } else { std::slice::from_raw_parts(r.vlabel, nv).to_vec() },
            }
        };
        unsafe { pam_s3d_free_mesh(r) };
        m
    }
    fn empty_raw() -> Raw {
        Raw { nv: 0, nf: 0, verts: std::ptr::null_mut(), faces: std::ptr::null_mut(), vlabel: std::ptr::null_mut(), flabel: std::ptr::null_mut() }
    }

    /// 닫힌(물 새지 않는) 메쉬로 다시 짬(res³ 격자, 기본 64)
    pub fn watertight(&mut self, res: i32) -> Result<Mesh, String> {
        let r = self.raw();
        let mut o = Self::empty_raw();
        ok(unsafe { pam_s3d_watertight(&r, res, &mut o) })?;
        Ok(unsafe { Self::take(&mut o) })
    }
    /// QEM 간소화(닫힘 유지), 면 target 개 이하
    pub fn simplify(&mut self, target: i32) -> Result<Mesh, String> {
        let r = self.raw();
        let mut o = Self::empty_raw();
        ok(unsafe { pam_s3d_simplify(&r, target, &mut o) })?;
        Ok(unsafe { Self::take(&mut o) })
    }
    /// 볼록 분해: 물리 엔진용 볼록 껍질들(각 max_verts 꼭짓점 이하). 입력은 간소화한 닫힌 메쉬
    pub fn convex_decomp(&mut self, res: i32, max_hulls: i32, max_verts: i32, concavity: f32) -> Result<Vec<Mesh>, String> {
        let r = self.raw();
        let mut o: *mut Raw = std::ptr::null_mut();
        let mut n: c_int = 0;
        ok(unsafe { pam_s3d_convex_decomp(&r, res, max_hulls, max_verts, concavity, &mut o, &mut n) })?;
        let mut out = vec![];
        for i in 0..n as usize {
            let h = unsafe { &mut *o.add(i) };
            let nv = h.nv as usize;
            let nf = h.nf as usize;
            out.push(Mesh {
                verts: unsafe { std::slice::from_raw_parts(h.verts as *const [f32; 3], nv).to_vec() },
                faces: unsafe { std::slice::from_raw_parts(h.faces as *const [u32; 3], nf).to_vec() },
                labels: vec![INFERRED; nv],
            });
        }
        unsafe { pam_s3d_free_meshes(o, n) };
        Ok(out)
    }
    /// 미터 맞춤: 보이는 부분을 관측 점(카메라 틀)에 강체 + 크기로. t_cam_obj · scale 은 초기값 → 결과
    pub fn align(&mut self, pts_cam: &[[f32; 3]], k: &[f32; 9], w: i32, h: i32, fix_scale: bool, t_cam_obj: &mut [f32; 16], scale: &mut f32) -> Result<Fit, String> {
        let r = self.raw();
        let mut fit = Fit::default();
        ok(unsafe { pam_s3d_align(&r, pts_cam.as_ptr() as *const f32, pts_cam.len() as c_int, k.as_ptr(), w, h, fix_scale as c_int, t_cam_obj.as_mut_ptr(), scale, &mut fit) })?;
        Ok(fit)
    }
    /// 꼭짓점에 크기를 곱해 미터 물체 틀로
    pub fn bake_scale(&mut self, s: f32) {
        for v in &mut self.verts {
            for x in v.iter_mut() {
                *x *= s;
            }
        }
    }
    /// 여러 시점 다듬기: 관측이 닿은 곳은 관측 표면(MEASURED), 나머지는 생성(INFERRED). 결과는 새 닫힌 메쉬(촘촘, simplify 로 줄임)
    pub fn refine_with_views(&mut self, views: &[View], res: i32, trunc: f32) -> Result<(Mesh, usize), String> {
        let r = self.raw();
        let rv: Vec<RawView> = views
            .iter()
            .map(|v| {
                assert_eq!(v.depth.len(), (v.w * v.h) as usize);
                RawView { depth: v.depth.as_ptr(), mask: v.mask.map_or(std::ptr::null(), |m| m.as_ptr()), w: v.w, h: v.h, k: v.k, t_cam_obj: v.t_cam_obj }
            })
            .collect();
        let mut o = Self::empty_raw();
        let mut rep = ViewReport::default();
        ok(unsafe { pam_s3d_refine_views(&r, rv.len() as c_int, rv.as_ptr(), res, trunc, &mut o, &mut rep) })?;
        Ok((unsafe { Self::take(&mut o) }, rep.n_measured as usize))
    }
    /// 집게 접촉: 두 턱 접촉점(물체 틀) + 잰 폭으로 닫는 축 두께를 맞춤. 제자리
    pub fn refine_with_contact(&mut self, contacts: &[Contact]) -> Result<ContactReport, String> {
        let mut r = self.raw();
        let rc: Vec<RawContact> = contacts.iter().map(|c| RawContact { p1: c.p1, p2: c.p2, width: c.width }).collect();
        let mut rep = ContactReport::default();
        ok(unsafe { pam_s3d_refine_contact(&mut r, rc.len() as c_int, rc.as_ptr(), &mut rep) })?;
        // C 가 flabel 을 만들었으면 풂(verts · vlabel 은 우리 것)
        if !r.flabel.is_null() {
            unsafe { free(r.flabel as *mut _) };
        }
        Ok(rep)
    }
    pub fn volume(&mut self) -> f64 {
        let r = self.raw();
        unsafe { pam_s3d_volume(&r) }
    }
    pub fn is_watertight(&mut self) -> bool {
        let r = self.raw();
        unsafe { pam_s3d_is_watertight(&r) == 1 }
    }
    /// 주축(PCA) 크기(내림차순, m)
    pub fn extents(&mut self) -> [f32; 3] {
        let r = self.raw();
        let mut e = [0f32; 3];
        unsafe { pam_s3d_extents(&r, e.as_mut_ptr()) };
        e
    }
}

/// 한 시점 관측: 깊이(미터, h*w), 마스크(선택), K, T_cam_obj(물체 틀 미터 → 카메라, 강체)
pub struct View<'a> {
    pub depth: &'a [f32],
    pub mask: Option<&'a [u8]>,
    pub w: i32,
    pub h: i32,
    pub k: [f32; 9],
    pub t_cam_obj: [f32; 16],
}

/// 집게 접촉 한 번: 두 턱 접촉점(물체 틀, m) + 잰 벌림 폭(m)
#[derive(Clone, Copy, Debug)]
pub struct Contact {
    pub p1: [f32; 3],
    pub p2: [f32; 3],
    pub width: f32,
}

/// 깊이 + 마스크 + K → 카메라 틀 점(stride 로 솎음)
pub fn depth_points(depth: &[f32], mask: Option<&[u8]>, w: i32, h: i32, k: &[f32; 9], stride: i32) -> Result<Vec<[f32; 3]>, String> {
    let mut p: *mut f32 = std::ptr::null_mut();
    let mut n: c_int = 0;
    ok(unsafe { pam_s3d_depth_points(depth.as_ptr(), mask.map_or(std::ptr::null(), |m| m.as_ptr()), w, h, k.as_ptr(), stride, &mut p, &mut n) })?;
    let v = unsafe { std::slice::from_raw_parts(p as *const [f32; 3], n as usize).to_vec() };
    unsafe { free(p as *mut _) };
    Ok(v)
}

/// SAM 3D Objects 생성기(직접 CUDA)
pub struct Generator(*mut RawGen);
unsafe impl Send for Generator {}

/// 생성 결과: 물체 틀 메쉬 + OpenCV 카메라 ← 물체 자세(x_cam = R·(scale·x) + t) + 단계 시간(ms)
pub struct Generated {
    pub mesh: Mesh,
    pub t_cam_obj: [f32; 16],
    pub scale: f32,
    pub ms: [f32; 6],
}

impl Generator {
    /// weights = models/sam3d/sam3d.safetensors
    pub fn open(weights: &str, o: &GenOpts) -> Result<Self, String> {
        let w = std::ffi::CString::new(weights).unwrap();
        let mut err = vec![0 as c_char; 512];
        let g = unsafe { pam_s3d_open(w.as_ptr(), o, err.as_mut_ptr(), err.len()) };
        if g.is_null() {
            return Err(unsafe { CStr::from_ptr(err.as_ptr()).to_string_lossy().into_owned() });
        }
        Ok(Generator(g))
    }
    /// rgb h*w*3, mask h*w(0/1), depth h*w 미터(0 = 무효), K 행 우선
    pub fn generate(&mut self, rgb: &[u8], mask: &[u8], depth: &[f32], k: &[f32; 9], w: i32, h: i32) -> Result<Generated, String> {
        let n = (w * h) as usize;
        assert!(rgb.len() == n * 3 && mask.len() == n && depth.len() == n);
        let mut o = Mesh::empty_raw();
        let mut t = [0f32; 16];
        let mut s = 0f32;
        let mut ms = [0f32; 6];
        ok(unsafe { pam_s3d_generate(self.0, rgb.as_ptr(), mask.as_ptr(), depth.as_ptr(), k.as_ptr(), w, h, &mut o, t.as_mut_ptr(), &mut s, ms.as_mut_ptr()) })?;
        Ok(Generated { mesh: unsafe { Mesh::take(&mut o) }, t_cam_obj: t, scale: s, ms })
    }
}
impl Drop for Generator {
    fn drop(&mut self) {
        unsafe { pam_s3d_close(self.0) };
    }
}
