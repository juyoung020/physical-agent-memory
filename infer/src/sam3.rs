//! SAM 3 글 프롬프트 분할(직접 짠 CUDA, `sam3/include/sam3.h` C ABI 감싸개): 사진 + 개념 글 여럿 → 인스턴스 마스크(상자 안).
//! 가중치는 모델 폴더(model.safetensors · vocab.json · merges.txt)를 파일 사상으로 빌려 읽는다.
use std::ffi::{CStr, CString, c_char, c_int};

/// 등뼈 특징 원소 수: 72 × 72 격자 × 1024 채널
pub const FEAT: usize = 72 * 72 * 1024;

#[repr(C)]
struct RawCtx {
    _p: [u8; 0],
}
#[repr(C)]
pub struct Opts {
    /// 검출기 한 번에 도는 프롬프트 수(0 = 글 프롬프트 없음: 점 격자만, SAM 3 비전 등뼈 · 글 · 검출 가중치를 안 올림)
    pub max_prompts: c_int,
    /// 추적기 한 번에 도는 물체 수(0 = 기본 6)
    pub max_objs: c_int,
    /// 1 = 검출 결과로 추적기 씨앗, 0 = 검출만
    pub tracker: c_int,
    /// 동시에 추적하는 물체 수 상한(0 = 기본 16)
    pub max_tracks: c_int,
    /// 추적 메모리 프레임 수(0 = 기본 7)
    pub mem_frames: c_int,
    /// 입력 크기(0 · 1008 = 공식)
    pub img: c_int,
    /// 1 = GEMM F16 누산
    pub f16_accum: c_int,
    /// 신경망 작업 판 MB(0 = 자동)
    pub work_mb: usize,
}
impl Default for Opts {
    /// 지도용: 키 사진마다 검출만(추적기 없음, GPU 메모리 절약)
    fn default() -> Self {
        Opts { max_prompts: 4, max_objs: 6, tracker: 0, max_tracks: 16, mem_frames: 7, img: 1008, f16_accum: 0, work_mb: 0 }
    }
}
impl Opts {
    /// 글 없이 모두 분할(`Sam3::everything`)용: 마스크 디코더를 점 batch 개씩 묶어 돌림. 작업 판은 40 MB(사진 특징) + 묶음 점 하나당 약 8 MB, 목을 돌리는 데 200 MB
    pub fn everything(batch: usize) -> Opts {
        // 글 프롬프트 없음(max_prompts 0): SAM 3 비전 등뼈 · 글 인코더 · 검출기 가중치를 GPU 에 올리지 않음
        Opts { max_prompts: 0, max_objs: batch as c_int, work_mb: (40 + 8 * batch).max(200), ..Opts::default() }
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
    fn sam3_free(a: *mut RawInstance, n: c_int);
    fn sam3_timing(c: *mut RawCtx, ms: *mut f32) -> c_int;
    fn sam3_gpu_bytes(c: *mut RawCtx) -> usize;
    fn sam3_memory_limit(bytes: usize);
    fn sam3_segment_feat(
        c: *mut RawCtx, feat: *const f32, w: c_int, h: c_int, np: c_int, p: *const *const c_char, thr: f32, out: *mut *mut RawInstance, n: *mut c_int,
    ) -> c_int;
    fn sam3_trunk(c: *mut RawCtx, rgb: *const u8, w: c_int, h: c_int, feat: *mut f32) -> c_int;
    fn sam3_everything(
        c: *mut RawCtx, feat: *const f32, w: c_int, h: c_int, pps: c_int, iou: f32, stab: f32, nms: f32, stop: *const u8, out: *mut *mut RawInstance, n: *mut c_int,
    ) -> c_int;
}

/// 인스턴스 하나. `mask` 는 상자 [x0,x1)×[y0,y1) 안만, 행 우선 0/1
#[derive(Clone, Debug)]
pub struct Instance {
    /// 프롬프트 번호(`segment` 에 준 순서)
    pub prompt: usize,
    /// sigmoid(로짓) · sigmoid(존재)
    pub score: f32,
    /// 모델 상자 xyxy(사진 화소)
    pub bbox: [f32; 4],
    pub x0: i32,
    pub y0: i32,
    pub x1: i32,
    pub y1: i32,
    pub mask: Vec<u8>,
}

/// 마지막 호출 시간(ms)
#[derive(Clone, Copy, Debug, Default)]
pub struct Timing {
    pub vision: f32,
    pub text: f32,
    pub detect: f32,
    pub total: f32,
    /// 점 격자: 점 디코드(판정 포함) · NMS + 남은 마스크 · 사진 크기 마스크
    pub decode: f32,
    pub nms: f32,
}

pub struct Sam3 {
    c: *mut RawCtx,
}
// 한 스레드가 차례로만 부른다(&mut self)
unsafe impl Send for Sam3 {}

impl Sam3 {
    /// dir = 모델 폴더(`models/sam3`), mem_mb = 프로세스 GPU 메모리 풀 상한(MB)
    pub fn open(dir: &str, o: &Opts, mem_mb: usize) -> Result<Sam3, String> {
        let d = CString::new(dir).map_err(|e| e.to_string())?;
        let mut err = vec![0 as c_char; 1024];
        unsafe { sam3_memory_limit(mem_mb << 20) };
        let c = unsafe { sam3_open(d.as_ptr(), o, err.as_mut_ptr(), err.len()) };
        if c.is_null() {
            return Err(unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy().into_owned());
        }
        Ok(Sam3 { c })
    }
    /// 사진 한 장(RGB u8 HWC, 호스트) · 프롬프트들 → 점수 thr 이상 인스턴스
    pub fn segment(&mut self, rgb: &[u8], w: usize, h: usize, prompts: &[&str], thr: f32) -> Result<Vec<Instance>, String> {
        assert_eq!(rgb.len(), w * h * 3);
        let cs: Vec<CString> = prompts.iter().map(|p| CString::new(*p).unwrap()).collect();
        let ps: Vec<*const c_char> = cs.iter().map(|c| c.as_ptr()).collect();
        let (mut out, mut n) = (std::ptr::null_mut(), 0);
        let r = unsafe { sam3_segment(self.c, rgb.as_ptr(), w as c_int, h as c_int, ps.len() as c_int, ps.as_ptr(), thr, &mut out, &mut n) };
        self.collect(r, out, n)
    }
    /// 등뼈 특징([`FEAT`] = 72 · 72 격자 래스터 × 1024, 사진을 정사각으로 늘린 판) → 검출만. w · h = 마스크를 낼 사진 크기
    pub fn segment_feat(&mut self, feat: &[f32], w: usize, h: usize, prompts: &[&str], thr: f32) -> Result<Vec<Instance>, String> {
        assert_eq!(feat.len(), FEAT);
        let cs: Vec<CString> = prompts.iter().map(|p| CString::new(*p).unwrap()).collect();
        let ps: Vec<*const c_char> = cs.iter().map(|c| c.as_ptr()).collect();
        let (mut out, mut n) = (std::ptr::null_mut(), 0);
        let r = unsafe { sam3_segment_feat(self.c, feat.as_ptr(), w as c_int, h as c_int, ps.len() as c_int, ps.as_ptr(), thr, &mut out, &mut n) };
        self.collect(r, out, n)
    }
    /// SAM 3 자기 등뼈 출력([`FEAT`] 개): `segment_feat` 에 넣으면 `segment` 와 같은 결과
    pub fn trunk(&mut self, rgb: &[u8], w: usize, h: usize) -> Result<Vec<f32>, String> {
        assert_eq!(rgb.len(), w * h * 3);
        let mut f = vec![0f32; FEAT];
        if unsafe { sam3_trunk(self.c, rgb.as_ptr(), w as c_int, h as c_int, f.as_mut_ptr()) } != 0 {
            return Err(self.err());
        }
        Ok(f)
    }
    /// 글 없이 모두 분할(공식 SAM1 과제 + SAM 2 자동 마스크 생성기의 점 격자): 등뼈 특징([`FEAT`] 개) → 마스크(`score` = 예측 IoU, `prompt` = 0)
    pub fn everything(&mut self, feat: &[f32], w: usize, h: usize, a: &Amg) -> Result<Vec<Instance>, String> {
        assert_eq!(feat.len(), FEAT);
        Ok(self.everything_dev(feat.as_ptr(), w, h, a, None)?.unwrap_or_default())
    }
    /// [`Sam3::everything`] 과 같고 특징이 GPU 에 있음(`gpu::vit::Vit::head_dev("sam3")`, [`FEAT`] 개): 호스트를 거치지 않음.
    /// stop 이 도는 동안 참이 되면 점 묶음 사이에서 멈추고 None
    pub fn everything_dev(&mut self, feat: *const f32, w: usize, h: usize, a: &Amg, stop: Option<&std::sync::atomic::AtomicBool>) -> Result<Option<Vec<Instance>>, String> {
        let (mut out, mut n) = (std::ptr::null_mut(), 0);
        let r = unsafe {
            sam3_everything(self.c, feat, w as c_int, h as c_int, a.points_per_side as c_int, a.pred_iou_thresh, a.stability_thresh, a.box_nms_thresh,
                stop.map_or(std::ptr::null(), |s| s.as_ptr() as *const u8), &mut out, &mut n)
        };
        if r == 1 {
            return Ok(None);
        }
        self.collect(r, out, n).map(Some)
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
            v.push(Instance { prompt: a.prompt as usize, score: a.score, bbox: a.bx, x0: a.x0, y0: a.y0, x1: a.x1, y1: a.y1, mask });
        }
        unsafe { sam3_free(out, n) };
        Ok(v)
    }
    pub fn timing(&self) -> Timing {
        let mut m = [0f32; 8];
        unsafe { sam3_timing(self.c, m.as_mut_ptr()) };
        Timing { vision: m[0], text: m[1], detect: m[2], total: m[5], decode: m[6], nms: m[7] }
    }
    /// 이 모델이 잡은 GPU 메모리(바이트)
    pub fn gpu_bytes(&self) -> usize {
        unsafe { sam3_gpu_bytes(self.c) }
    }
}
impl Drop for Sam3 {
    fn drop(&mut self) {
        unsafe { sam3_close(self.c) }
    }
}


/// 점 격자 자동 마스크 설정(SAM 2 `SAM2AutomaticMaskGenerator` 기본값)
#[derive(Clone, Copy, Debug)]
pub struct Amg {
    /// 사진 위 점 격자 한 변
    pub points_per_side: usize,
    /// 예측 IoU(시그모이드 뒤) 문턱
    pub pred_iou_thresh: f32,
    /// 안정성(로짓 > +1 화소 / 로짓 > −1 화소) 문턱
    pub stability_thresh: f32,
    /// 상자 NMS IoU(이보다 크면 뺌)
    pub box_nms_thresh: f32,
}
impl Default for Amg {
    fn default() -> Self {
        Amg { points_per_side: 32, pred_iou_thresh: 0.8, stability_thresh: 0.95, box_nms_thresh: 0.7 }
    }
}

/// RADIO → SAM 3 의 RADIO 입력 한 변(공식 DEFAULT_RADIO_RESOLUTION = 1008 · 16 / 14)
pub const RADIO_IN: usize = 1152;
/// RADIO → SAM 3 의 점 격자 마스크 디코더 묶음(점 수)
pub const RADIO_BATCH: usize = 64;
/// RADIO → SAM 3 의 점 격자 설정: SAM 2 자동 마스크 생성기 기본값에서 안정성 문턱 0.95 → 0.9(손목 사진 10 장 · 표시한 책상 물체 24 개에서 찾음 14 → 20)
pub const RADIO_AMG: Amg = Amg { points_per_side: 32, pred_iou_thresh: 0.8, stability_thresh: 0.9, box_nms_thresh: 0.7 };
