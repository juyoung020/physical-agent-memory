//! Depth Anything 3(any-view ViT-L) 깊이: 직접 짠 CUDA(gpu/cuda/da3.cu), 가중치는 safetensors(F32)에서.
//!
//! 지난 사진은 GPU 링 칸에 패치 행으로 머문다([`Da3::put`]). 깊이 한 번은 칸 번호 목록(0 번 = 깊이를 낼 장)과
//! 장마다 자세 부호(DA3 카메라 인코더 입력: 이동 3 · 사원수 4 · 시야각 2, [`pose_encoding`])만 넘긴다.
//! 장마다 앞 8 층 출력은 칸에 남아 그 칸이 다시 쓰일 때 계산을 건너뛴다(새 사진이 들어오면 지움).
use std::ffi::{CStr, CString, c_char};

#[repr(C)]
struct Raw {
    _p: [u8; 0],
}

unsafe extern "C" {
    fn pam_da3_create(w: i32, h: i32, slots: i32) -> *mut Raw;
    fn pam_da3_weight(m: *mut Raw, name: *const c_char, nd: i32, dims: *const i64, data: *const f32);
    fn pam_da3_ready(m: *mut Raw) -> i32;
    fn pam_da3_error(m: *mut Raw) -> *const c_char;
    fn pam_da3_put(m: *mut Raw, slot: i32, rgb: *const u8) -> i32;
    fn pam_da3_run(m: *mut Raw, slots: *const i32, v: i32, pose: *const f32, th: f32) -> i32;
    fn pam_da3_out(m: *mut Raw) -> *mut f32;
    fn pam_da3_edge(m: *mut Raw) -> *mut u8;
    fn pam_da3_conf(m: *mut Raw) -> *mut f32;
    fn pam_da3_destroy(m: *mut Raw);
}

/// 한 번에 넣는 장 수 상한
pub const MAXV: usize = 8;
/// 처리 크기(DA3 기본: 긴 변 504)
pub const IW: usize = 504;
pub const IH: usize = 378;

/// 깊이 한 번의 결과(사진 크기 w × h)
pub struct Out {
    /// 모델 깊이(배율 임의)
    pub depth: Vec<f32>,
    /// 불연속 화소 1
    pub edge: Vec<u8>,
    /// 믿음 로짓 c(DA3 믿음 = 1 + exp(c)). 장마다 수준이 달라 같은 장 안에서 견준다
    pub conf: Vec<f32>,
}

pub struct Da3 {
    raw: *mut Raw,
    w: usize,
    h: usize,
    slots: usize,
}

unsafe impl Send for Da3 {}

/// safetensors 텐서 하나: 이름, 모양, F32 값
fn tensors(bytes: &[u8]) -> Result<Vec<(String, Vec<i64>, std::ops::Range<usize>)>, String> {
    if bytes.len() < 8 {
        return Err("safetensors: 짧음".into());
    }
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let head: serde_json::Value = serde_json::from_slice(bytes.get(8..8 + n).ok_or("safetensors: 머리말")?).map_err(|e| format!("safetensors: {e}"))?;
    let base = 8 + n;
    let mut out = vec![];
    for (k, v) in head.as_object().ok_or("safetensors: 머리말")? {
        if k == "__metadata__" {
            continue;
        }
        if v["dtype"] != "F32" {
            return Err(format!("safetensors: {k} 는 F32 가 아님"));
        }
        let shape: Vec<i64> = v["shape"].as_array().ok_or("모양")?.iter().filter_map(|x| x.as_i64()).collect();
        let off: Vec<usize> = v["data_offsets"].as_array().ok_or("자리")?.iter().filter_map(|x| x.as_u64().map(|y| y as usize)).collect();
        if off.len() != 2 || base + off[1] > bytes.len() {
            return Err(format!("safetensors: {k} 자리"));
        }
        out.push((k.clone(), shape, base + off[0]..base + off[1]));
    }
    Ok(out)
}

impl Da3 {
    /// 사진 w × h, 링 칸 slots 개. 보조(광선) 머리 · 카메라 디코더 · 3DGS 가중치는 싣지 않는다
    pub fn open(path: &str, w: usize, h: usize, slots: usize) -> Result<Da3, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        let ts = tensors(&bytes)?;
        let raw = unsafe { pam_da3_create(w as i32, h as i32, slots as i32) };
        if raw.is_null() {
            return Err("DA3: CUDA 시작 실패".into());
        }
        let me = Da3 { raw, w, h, slots };
        for (k, dims, r) in ts {
            let skip = ["_aux", "cam_dec", "gs_", "camera_token"].iter().any(|s| k.contains(s));
            if skip || !k.starts_with("model.") {
                continue;
            }
            let v: Vec<f32> = bytes[r].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let c = CString::new(k).unwrap();
            unsafe { pam_da3_weight(me.raw, c.as_ptr(), dims.len() as i32, dims.as_ptr(), v.as_ptr()) };
        }
        drop(bytes);
        if unsafe { pam_da3_ready(me.raw) } != 0 {
            return Err(me.error());
        }
        Ok(me)
    }

    fn error(&self) -> String {
        let e = unsafe { CStr::from_ptr(pam_da3_error(self.raw)) };
        format!("DA3: {}", e.to_string_lossy())
    }

    pub fn size(&self) -> (usize, usize) {
        (self.w, self.h)
    }

    pub fn slots(&self) -> usize {
        self.slots
    }

    /// 사진(RGB8 w × h)을 링 slot 칸에 기록
    pub fn put(&mut self, slot: usize, rgb: &[u8]) -> Result<(), String> {
        assert!(rgb.len() >= self.w * self.h * 3);
        if unsafe { pam_da3_put(self.raw, slot as i32, rgb.as_ptr()) } != 0 {
            return Err(self.error());
        }
        Ok(())
    }

    /// 칸 slots[0..](0 번 = 깊이를 낼 장)과 장마다 자세 부호 → [`Out`].
    /// 깊이 배율은 임의(파이프라인이 책상 평면에 맞춘다). th: 처리 크기 3×3 최대/최소 비가 1 + th 를 넘으면 불연속(0 = 표시 안 함)
    pub fn run(&mut self, slots: &[usize], pose: &[[f32; 9]], th: f32) -> Result<Out, String> {
        assert_eq!(slots.len(), pose.len());
        let sl: Vec<i32> = slots.iter().map(|&s| s as i32).collect();
        let pf: Vec<f32> = pose.iter().flatten().copied().collect();
        if unsafe { pam_da3_run(self.raw, sl.as_ptr(), sl.len() as i32, pf.as_ptr(), th) } != 0 {
            return Err(self.error());
        }
        Ok(self.out())
    }

    fn out(&self) -> Out {
        let n = self.w * self.h;
        let d = unsafe { std::slice::from_raw_parts(pam_da3_out(self.raw), n) }.to_vec();
        let edge = unsafe { std::slice::from_raw_parts(pam_da3_edge(self.raw), n) }.to_vec();
        let conf = unsafe { std::slice::from_raw_parts(pam_da3_conf(self.raw), n) }.to_vec();
        Out { depth: d, edge, conf }
    }
}

impl Drop for Da3 {
    fn drop(&mut self) {
        unsafe { pam_da3_destroy(self.raw) }
    }
}

type M4 = [[f64; 4]; 4];

fn mul(a: &M4, b: &M4) -> M4 {
    let mut c = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            c[i][j] = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    c
}

/// 강체 변환의 역
fn inv(a: &M4) -> M4 {
    let mut c = [[0.0; 4]; 4];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[j][i];
        }
        c[i][3] = -(0..3).map(|k| a[k][i] * a[k][3]).sum::<f64>();
    }
    c[3][3] = 1.0;
    c
}

/// 회전 → 사원수(x, y, z, w; w ≥ 0), DA3 mat_to_quat 와 같은 가지 고르기
fn quat(m: &M4) -> [f64; 4] {
    let (m00, m01, m02, m10, m11, m12, m20, m21, m22) = (m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2], m[2][0], m[2][1], m[2][2]);
    let sq = |x: f64| if x > 0.0 { x.sqrt() } else { 0.0 };
    let qa = [sq(1.0 + m00 + m11 + m22), sq(1.0 + m00 - m11 - m22), sq(1.0 - m00 + m11 - m22), sq(1.0 - m00 - m11 + m22)];
    // 후보(r, i, j, k 순)
    let cand = [
        [qa[0] * qa[0], m21 - m12, m02 - m20, m10 - m01],
        [m21 - m12, qa[1] * qa[1], m10 + m01, m02 + m20],
        [m02 - m20, m10 + m01, qa[2] * qa[2], m12 + m21],
        [m10 - m01, m20 + m02, m21 + m12, qa[3] * qa[3]],
    ];
    let mut best = 0;
    for i in 1..4 {
        if qa[i] > qa[best] {
            best = i;
        }
    }
    let d = 2.0 * qa[best].max(0.1);
    let r = cand[best].map(|v| v / d);
    let q = [r[1], r[2], r[3], r[0]];
    if q[3] < 0.0 { q.map(|v| -v) } else { q }
}

/// 장마다 카메라(OpenCV 틀 세계 ← 카메라 4×4) → DA3 자세 부호. 0 번이 기준.
/// DA3 api 와 같이: 외부 값(w2c)을 0 번 기준으로 옮기고, 카메라 위치 거리의 중앙값(최소 0.1)으로 나눈 뒤
/// c2w 의 이동 · 사원수 · 시야각(fov_h, fov_w = 2 atan(크기 / 2 / 초점))
pub fn pose_encoding(c2w: &[M4], f: f64, fy: f64, w: f64, h: f64) -> Vec<[f32; 9]> {
    let w2c: Vec<M4> = c2w.iter().map(inv).collect();
    let t0 = c2w[0];
    let mut norm: Vec<M4> = w2c.iter().map(|e| mul(e, &t0)).collect();
    let c2: Vec<M4> = norm.iter().map(inv).collect();
    let mut d: Vec<f64> = c2.iter().map(|c| (c[0][3].powi(2) + c[1][3].powi(2) + c[2][3].powi(2)).sqrt()).collect();
    d.sort_by(|a, b| a.partial_cmp(b).unwrap());
    // torch.median: 짝수 개면 아래 가운데
    let med = d[(d.len() - 1) / 2].max(0.1);
    for e in norm.iter_mut() {
        for r in e.iter_mut().take(3) {
            r[3] /= med;
        }
    }
    let fov_h = 2.0 * (h / 2.0 / fy).atan();
    let fov_w = 2.0 * (w / 2.0 / f).atan();
    norm.iter()
        .map(|e| {
            let c = inv(e);
            let q = quat(&c);
            [c[0][3] as f32, c[1][3] as f32, c[2][3] as f32, q[0] as f32, q[1] as f32, q[2] as f32, q[3] as f32, fov_h as f32, fov_w as f32]
        })
        .collect()
}
