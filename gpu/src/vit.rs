//! ViT 패치 특징(물체 생김새 · 마스크 번호 잇기): C-RADIOv4-SO400M 등뼈(gpu/cuda/radio.cu, 1152 차원), 직접 짠 CUDA,
//! 가중치는 HF safetensors(F32)에서. `<등뼈>+<적응 머리>` 로 두 파일을 주면 적응 머리(`adaptor.*`, 체크포인트
//! `_feature_projections.<선생>` 을 옮긴 것)의 패치 출력(DINOv3-7B 머리는 4096 차원)을 특징으로 쓴다
//!
//! [`Vit::run`] = 사진 한 장 → 패치마다 길이 1 특징([ph · pw][dim]). [`Vit::keep`] 은 그 특징을 기준 칸(0 · 1)에 남기고,
//! [`Vit::prop`] 은 지금 특징 패치마다 기준 칸들의 반경 안 패치 가운데 코사인 위 [`TOPK`] 개를 낸다(번호 잇기).
use std::ffi::{CStr, CString, c_char};

#[repr(C)]
struct Raw {
    _p: [u8; 0],
}

unsafe extern "C" {
    fn pam_radio_create2(w: i32, h: i32, nw: i32, nh: i32) -> *mut Raw;
    fn pam_radio_weight(m: *mut Raw, name: *const c_char, nd: i32, dims: *const i64, data: *const f32);
    fn pam_radio_ready(m: *mut Raw) -> i32;
    fn pam_radio_error(m: *mut Raw) -> *const c_char;
    fn pam_radio_run(m: *mut Raw, rgb: *const u8, stop: *const u8) -> i32;
    fn pam_radio_timing(m: *mut Raw, ms2: *mut f32);
    fn pam_radio_feat(m: *mut Raw) -> *const f32;
    fn pam_radio_feat_pool(m: *mut Raw) -> *const f32;
    fn pam_radio_dim(m: *mut Raw) -> i32;
    fn pam_radio_select(m: *mut Raw, name: *const c_char);
    fn pam_radio_raw(m: *mut Raw) -> *mut f32;
    fn pam_radio_adaptors(m: *mut Raw) -> i32;
    fn pam_radio_adaptor_name(m: *mut Raw, i: i32) -> *const c_char;
    fn pam_radio_adaptor_fdim(m: *mut Raw, i: i32) -> i32;
    fn pam_radio_adaptor_sdim(m: *mut Raw, i: i32) -> i32;
    fn pam_radio_adaptor_feat(m: *mut Raw, i: i32) -> *const f32;
    fn pam_radio_adaptor_feat_dev(m: *mut Raw, i: i32) -> *mut f32;
    fn pam_radio_adaptor_summary(m: *mut Raw, i: i32) -> *mut f32;
    fn pam_radio_keep(m: *mut Raw, slot: i32) -> i32;
    fn pam_radio_prop(m: *mut Raw, nref: i32, r: i32) -> i32;
    fn pam_radio_top_i(m: *mut Raw) -> *mut i32;
    fn pam_radio_top_s(m: *mut Raw) -> *mut f32;
    fn pam_radio_destroy(m: *mut Raw);
}

/// safetensors 텐서: (이름, 모양, 값 f32). F32 · F16 만(정수 버퍼 summary_idxs 등은 뺌)
fn tensors(bytes: &[u8]) -> Result<Vec<(String, Vec<i64>, Vec<f32>)>, String> {
    if bytes.len() < 8 {
        return Err("safetensors: 짧음".into());
    }
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let head: serde_json::Value = serde_json::from_slice(bytes.get(8..8 + n).ok_or("safetensors: 머리말")?).map_err(|e| format!("safetensors: {e}"))?;
    let base = 8 + n;
    let mut out = vec![];
    for (k, v) in head.as_object().ok_or("safetensors: 머리말")? {
        let dt = v["dtype"].as_str().unwrap_or("");
        if k == "__metadata__" || !(dt == "F32" || dt == "F16") {
            continue;
        }
        let shape: Vec<i64> = v["shape"].as_array().ok_or("모양")?.iter().filter_map(|x| x.as_i64()).collect();
        let off: Vec<usize> = v["data_offsets"].as_array().ok_or("자리")?.iter().filter_map(|x| x.as_u64().map(|y| y as usize)).collect();
        if off.len() != 2 || base + off[1] > bytes.len() {
            return Err(format!("safetensors: {k} 자리"));
        }
        let b = &bytes[base + off[0]..base + off[1]];
        let vals: Vec<f32> = if dt == "F32" {
            b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
        } else {
            b.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()
        };
        out.push((k.clone(), shape, vals));
    }
    Ok(out)
}

/// IEEE 반정밀도 → f32
fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = match e {
        0 if m == 0 => s,
        0 => {
            // 비정규 수: 정규화
            let mut e = 127 - 15 + 1;
            let mut m = m;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            s | (e << 23) | ((m & 0x3ff) << 13)
        }
        31 => s | 0x7f80_0000 | (m << 13),
        _ => s | ((e + 127 - 15) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

/// 선생 하나의 적응 머리(마지막 run): 패치 출력 차원 fdim(값은 [`Vit::head_feat`] · [`Vit::head_dev`]) · 요약 raw [sdim]
pub struct Head<'a> {
    pub name: String,
    pub fdim: usize,
    pub summary: Option<&'a [f32]>,
    pub sdim: usize,
}

/// 패치 한 변(화소)
pub const PATCH: usize = 16;
/// 기준 칸 수
pub const REF: usize = 2;
/// 번호 잇기에서 패치마다 내는 이웃 수
pub const TOPK: usize = 5;

struct Api {
    weight: unsafe extern "C" fn(*mut Raw, *const c_char, i32, *const i64, *const f32),
    ready: unsafe extern "C" fn(*mut Raw) -> i32,
    error: unsafe extern "C" fn(*mut Raw) -> *const c_char,
    run: unsafe extern "C" fn(*mut Raw, *const u8, *const u8) -> i32,
    feat: unsafe extern "C" fn(*mut Raw) -> *const f32,
    keep: unsafe extern "C" fn(*mut Raw, i32) -> i32,
    prop: unsafe extern "C" fn(*mut Raw, i32, i32) -> i32,
    top_i: unsafe extern "C" fn(*mut Raw) -> *mut i32,
    top_s: unsafe extern "C" fn(*mut Raw) -> *mut f32,
    destroy: unsafe extern "C" fn(*mut Raw),
}

const RADIO: Api = Api {
    weight: pam_radio_weight, ready: pam_radio_ready, error: pam_radio_error, run: pam_radio_run, feat: pam_radio_feat,
    keep: pam_radio_keep, prop: pam_radio_prop, top_i: pam_radio_top_i, top_s: pam_radio_top_s, destroy: pam_radio_destroy,
};

pub struct Vit {
    raw: *mut Raw,
    api: &'static Api,
    /// 특징 차원
    pub dim: usize,
    pub w: usize,
    pub h: usize,
    /// 패치 격자(열 · 행)
    pub pw: usize,
    pub ph: usize,
}

unsafe impl Send for Vit {}

impl Vit {
    /// 사진 w × h(16 의 배수가 아니면 나머지 오른쪽 · 아래는 버림). path = `<등뼈>[+<적응 머리>][@<선생>,…][#<선생>]`:
    /// `@` 이면 그 선생들의 적응 머리만 싣는다(나머지 머리는 돌리지 않음).
    /// 적응 머리 파일(adaptor.<선생>.feat · head, F16 가능)을 주면 run 마다 모든 선생 출력도 낸다([`Vit::heads`]).
    /// `#<선생>` 이면 번호 잇기 · 생김새 특징이 그 선생 패치 머리 출력(길이 1), 없으면 등뼈 패치 토큰
    pub fn open(path: &str, w: usize, h: usize) -> Result<Vit, String> {
        Self::open_at(path, w, h, w, h)
    }

    /// [`Vit::open`] 과 같고, 사진 w × h 를 처리 크기 nw × nh 로 늘려(u8 양선형, SAM3 공식 처리기와 같음) 돌린다: 패치 격자 = nw / 16 × nh / 16.
    /// SAM3 마스크 디코더 입력은 nw = nh = 1152(72 × 72 패치)의 `sam3` 패치 머리 출력(raw)
    pub fn open_at(path: &str, w: usize, h: usize, nw: usize, nh: usize) -> Result<Vit, String> {
        let (files_s, sel) = match path.split_once('#') {
            Some((a, b)) => (a, Some(b)),
            None => (path, None),
        };
        let (files_s, only) = match files_s.split_once('@') {
            Some((a, b)) => (a, Some(b.split(',').map(|t| format!("adaptor.{t}.")).collect::<Vec<_>>())),
            None => (files_s, None),
        };
        let mut ts = vec![];
        for p in files_s.split('+') {
            let b = std::fs::read(p).map_err(|e| format!("{p}: {e}"))?;
            ts.extend(tensors(&b)?.into_iter().filter(|t| !t.0.starts_with("adaptor.") || only.as_ref().is_none_or(|o| o.iter().any(|p| t.0.starts_with(p.as_str())))));
        }
        let api = &RADIO;
        let raw = unsafe { pam_radio_create2(w as i32, h as i32, nw as i32, nh as i32) };
        if raw.is_null() {
            return Err("RADIO: CUDA 시작 실패".into());
        }
        let mut me = Vit { raw, api, dim: 0, w, h, pw: nw / PATCH, ph: nh / PATCH };
        if let Some(s) = sel {
            let c = CString::new(s).unwrap();
            unsafe { pam_radio_select(me.raw, c.as_ptr()) };
        }
        for (k, dims, v) in ts {

            let c = CString::new(k).unwrap();
            unsafe { (api.weight)(me.raw, c.as_ptr(), dims.len() as i32, dims.as_ptr(), v.as_ptr()) };
        }
        if unsafe { (api.ready)(me.raw) } != 0 {
            return Err(me.error());
        }
        me.dim = unsafe { pam_radio_dim(me.raw) } as usize;
        Ok(me)
    }

    fn error(&self) -> String {
        format!("RADIO: {}", unsafe { CStr::from_ptr((self.api.error)(self.raw)) }.to_string_lossy())
    }

    pub fn patches(&self) -> usize {
        self.pw * self.ph
    }

    /// 사진(RGB8 w × h) 한 장을 돌린다. 결과는 GPU 에 남고 [`Vit::last`] · [`Vit::pooled`] · [`Vit::head_feat`] 가 부를 때 내려받는다
    pub fn run(&mut self, rgb: &[u8]) -> Result<(), String> {
        assert!(rgb.len() >= self.w * self.h * 3);
        if unsafe { (self.api.run)(self.raw, rgb.as_ptr(), std::ptr::null()) } != 0 {
            return Err(self.error());
        }
        Ok(())
    }

    /// [`Vit::run`] 과 같고, 도는 동안 stop 이 참이 되면 층 사이에서 멈춤(false, 결과는 쓸 수 없음)
    pub fn run_until(&mut self, rgb: &[u8], stop: &std::sync::atomic::AtomicBool) -> Result<bool, String> {
        assert!(rgb.len() >= self.w * self.h * 3);
        match unsafe { (self.api.run)(self.raw, rgb.as_ptr(), stop.as_ptr() as *const u8) } {
            0 => Ok(true),
            1 => Ok(false),
            _ => Err(self.error()),
        }
    }

    /// 마지막 run 의 번호 잇기 · 생김새 특징을 2 × 2 패치로 모아 길이 1 로 한 것 [ph / 2 · pw / 2][dim](GPU 가 모음, 격자 한 변이 홀수면 None)
    pub fn pooled(&self) -> Option<&[f32]> {
        let p = unsafe { pam_radio_feat_pool(self.raw) };
        (!p.is_null()).then(|| unsafe { std::slice::from_raw_parts(p, self.patches() / 4 * self.dim) })
    }

    /// 마지막 run 의 번호 잇기 · 생김새 특징(길이 1, 행 우선 [ph · pw][dim])
    pub fn last(&self) -> &[f32] {
        unsafe { std::slice::from_raw_parts((self.api.feat)(self.raw), self.patches() * self.dim) }
    }

    /// 마지막 run 의 등뼈 패치 토큰(raw, [ph · pw][1152]). 부를 때 GPU 에서 내려받는다
    pub fn raw(&self) -> &[f32] {
        unsafe { std::slice::from_raw_parts(pam_radio_raw(self.raw), self.patches() * 1152) }
    }

    /// 마지막 run 의 적응 머리(선생마다 이름 · 차원 · 요약 출력). 적응 머리 파일을 안 줬으면 비어 있음
    pub fn heads(&self) -> Vec<Head<'_>> {
        let n = unsafe { pam_radio_adaptors(self.raw) };
        (0..n)
            .map(|i| unsafe {
                let (fd, sd) = (pam_radio_adaptor_fdim(self.raw, i) as usize, pam_radio_adaptor_sdim(self.raw, i) as usize);
                let sp = pam_radio_adaptor_summary(self.raw, i);
                Head {
                    name: CStr::from_ptr(pam_radio_adaptor_name(self.raw, i)).to_string_lossy().into_owned(),
                    fdim: fd,
                    summary: (!sp.is_null() && sd > 0).then(|| std::slice::from_raw_parts(sp, sd)),
                    sdim: sd,
                }
            })
            .collect()
    }

    /// 마지막 run 의 선생 name 패치 머리 출력(raw [ph · pw][fdim])을 내려받은 것
    pub fn head_feat(&self, name: &str) -> Option<&[f32]> {
        let i = self.heads().iter().position(|h| h.name == name && h.fdim > 0)? as i32;
        let (p, d) = unsafe { (pam_radio_adaptor_feat(self.raw, i), pam_radio_adaptor_fdim(self.raw, i) as usize) };
        (!p.is_null()).then(|| unsafe { std::slice::from_raw_parts(p, self.patches() * d) })
    }

    /// 마지막 run 의 선생 name 패치 머리 출력의 장치 주소([ph · pw][fdim], 다음 run 까지 유효): 장치에서 바로 읽는 연산(gpu::sigpool)에 넘김
    pub fn head_dev(&self, name: &str) -> Option<(*const f32, usize)> {
        let n = unsafe { pam_radio_adaptors(self.raw) };
        (0..n).find_map(|i| unsafe {
            let nm = CStr::from_ptr(pam_radio_adaptor_name(self.raw, i)).to_string_lossy();
            let p = pam_radio_adaptor_feat_dev(self.raw, i);
            (nm == name && !p.is_null()).then(|| (p as *const f32, pam_radio_adaptor_fdim(self.raw, i) as usize))
        })
    }

    /// 마지막 run 의 단계 GPU 시간(ms): (사진 늘리기 · 패치 · 등뼈 27 층, 적응 머리)
    pub fn timing(&self) -> (f32, f32) {
        let mut m = [0f32; 2];
        unsafe { pam_radio_timing(self.raw, m.as_mut_ptr()) };
        (m[0], m[1])
    }

    /// 마지막 run 의 특징을 기준 칸 slot 에
    pub fn keep(&mut self, slot: usize) -> Result<(), String> {
        if unsafe { (self.api.keep)(self.raw, slot as i32) } != 0 {
            return Err(self.error());
        }
        Ok(())
    }

    /// 마지막 run 의 패치마다 기준 칸 0 ..< nref 의 반경 r(패치) 원 안 위 TOPK: (칸 · 패치 수 + 패치 번호(없으면 −1), 코사인)
    pub fn prop(&mut self, nref: usize, r: usize) -> Result<(&[i32], &[f32]), String> {
        if unsafe { (self.api.prop)(self.raw, nref as i32, r as i32) } != 0 {
            return Err(self.error());
        }
        let n = self.patches() * TOPK;
        Ok(unsafe { (std::slice::from_raw_parts((self.api.top_i)(self.raw), n), std::slice::from_raw_parts((self.api.top_s)(self.raw), n)) })
    }
}

impl Drop for Vit {
    fn drop(&mut self) {
        unsafe { (self.api.destroy)(self.raw) }
    }
}

#[repr(C)]
struct PropRaw {
    _p: [u8; 0],
}

unsafe extern "C" {
    fn pam_prop_create(pw: i32, ph: i32, dim: i32) -> *mut PropRaw;
    fn pam_prop_step(m: *mut PropRaw, feat: *const f32, nref: i32, r: i32, key: i32) -> i32;
    fn pam_prop_top_i(m: *mut PropRaw) -> *mut i32;
    fn pam_prop_top_s(m: *mut PropRaw) -> *mut f32;
    fn pam_prop_destroy(m: *mut PropRaw);
}

/// 번호 잇기만 따로: 호스트가 준 패치 특징(길이 1, [ph · pw][dim])을 기준 칸 둘(마지막 키프레임 · 앞 장면)과 견줌(gpu/cuda/prop.cu).
/// 분할기 RADIO 의 72 × 72 특징을 2 × 2 로 모은 격자에 쓴다
pub struct Prop {
    raw: *mut PropRaw,
    pub pw: usize,
    pub ph: usize,
    pub dim: usize,
}

unsafe impl Send for Prop {}

impl Prop {
    pub fn new(pw: usize, ph: usize, dim: usize) -> Result<Prop, String> {
        let raw = unsafe { pam_prop_create(pw as i32, ph as i32, dim as i32) };
        if raw.is_null() {
            return Err(format!("번호 잇기 {pw}x{ph}x{dim}: CUDA 시작 실패"));
        }
        Ok(Prop { raw, pw, ph, dim })
    }

    /// feat 올리기 → 기준 칸 0 ..< nref 의 반경 r 안 위 TOPK(nref = 0 이면 빈) → 기준 칸 갱신(key 면 두 칸, 아니면 앞 장면 칸)
    pub fn step(&mut self, feat: &[f32], nref: usize, r: usize, key: bool) -> Result<(Vec<i32>, Vec<f32>), String> {
        assert_eq!(feat.len(), self.pw * self.ph * self.dim);
        if unsafe { pam_prop_step(self.raw, feat.as_ptr(), nref as i32, r as i32, key as i32) } != 0 {
            return Err("번호 잇기: CUDA 실패".into());
        }
        if nref == 0 {
            return Ok((vec![], vec![]));
        }
        let n = self.pw * self.ph * TOPK;
        Ok(unsafe { (std::slice::from_raw_parts(pam_prop_top_i(self.raw), n).to_vec(), std::slice::from_raw_parts(pam_prop_top_s(self.raw), n).to_vec()) })
    }
}

impl Drop for Prop {
    fn drop(&mut self) {
        unsafe { pam_prop_destroy(self.raw) }
    }
}
