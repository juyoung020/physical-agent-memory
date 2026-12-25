//! 마스크 풀링을 GPU 로(cuda/sigpool.cu): RADIO siglip2-g 패치 머리 출력(장치) → 마스크마다 SigLIP2 MAP 머리 출력(fp32, 길이 1 전).
//! 가중치(접힌 키 · 값 · 출력 투영 · LN · MLP)는 처음에 한 번 올린다
use std::ffi::{CStr, c_char};

#[repr(C)]
struct Raw {
    _p: [u8; 0],
}

unsafe extern "C" {
    fn pam_sig_create(kq: *const f32, wv: *const f32, bv: *const f32, wo: *const f32, bo: *const f32, lnw: *const f32, lnb: *const f32,
                      w1: *const f32, b1: *const f32, w2: *const f32, b2: *const f32) -> *mut Raw;
    fn pam_sig_error(s: *mut Raw) -> *const c_char;
    fn pam_sig_run(s: *mut Raw, x: *const f32, np: i32, m: i32, off: *const i32, idx: *const i32, cw: *const f32, out: *mut f32) -> i32;
    fn pam_sig_destroy(s: *mut Raw);
}

/// 폭 · 머리 수 · MLP 폭(sigpool.cu 와 같음)
pub const D: usize = 1536;
pub const NH: usize = 16;
pub const FF: usize = 6144;

pub struct SigPool {
    raw: *mut Raw,
}

unsafe impl Send for SigPool {}

/// 풀링 머리 가중치(호스트 f32, 행 우선): kq [NH][D] · wv [D][D] · bv [D] · wo [D][D] · bo · lnw · lnb [D] · w1 [FF][D] · b1 [FF] · w2 [D][FF] · b2 [D]
pub struct Weights<'a> {
    pub kq: &'a [f32],
    pub wv: &'a [f32],
    pub bv: &'a [f32],
    pub wo: &'a [f32],
    pub bo: &'a [f32],
    pub lnw: &'a [f32],
    pub lnb: &'a [f32],
    pub w1: &'a [f32],
    pub b1: &'a [f32],
    pub w2: &'a [f32],
    pub b2: &'a [f32],
}

impl SigPool {
    pub fn new(w: &Weights) -> Result<SigPool, String> {
        let ok = w.kq.len() == NH * D && w.wv.len() == D * D && w.bv.len() == D && w.wo.len() == D * D && w.bo.len() == D && w.lnw.len() == D
            && w.lnb.len() == D && w.w1.len() == FF * D && w.b1.len() == FF && w.w2.len() == D * FF && w.b2.len() == D;
        if !ok {
            return Err("마스크 풀링 가중치 크기가 다름".into());
        }
        let raw = unsafe {
            pam_sig_create(w.kq.as_ptr(), w.wv.as_ptr(), w.bv.as_ptr(), w.wo.as_ptr(), w.bo.as_ptr(), w.lnw.as_ptr(), w.lnb.as_ptr(), w.w1.as_ptr(),
                w.b1.as_ptr(), w.w2.as_ptr(), w.b2.as_ptr())
        };
        if raw.is_null() {
            return Err("마스크 풀링: GPU 메모리를 잡지 못함".into());
        }
        Ok(SigPool { raw })
    }

    /// x = 장치 패치 특징 [np][D](`Vit::head_dev`), covers = 마스크마다 (패치 번호, 덮인 몫)(빈 것은 None). 돌려줌: 마스크마다 [D](길이 1 전)
    pub fn run(&mut self, x: *const f32, np: usize, covers: &[Vec<(usize, f32)>]) -> Result<Vec<Option<Vec<f32>>>, String> {
        let live: Vec<usize> = (0..covers.len()).filter(|&i| !covers[i].is_empty()).collect();
        let mut out = vec![None; covers.len()];
        if live.is_empty() {
            return Ok(out);
        }
        let (mut off, mut idx, mut cw) = (vec![0i32], vec![], vec![]);
        for &i in &live {
            for &(p, w) in &covers[i] {
                idx.push(p as i32);
                cw.push(w);
            }
            off.push(idx.len() as i32);
        }
        let mut y = vec![0f32; live.len() * D];
        if unsafe { pam_sig_run(self.raw, x, np as i32, live.len() as i32, off.as_ptr(), idx.as_ptr(), cw.as_ptr(), y.as_mut_ptr()) } != 0 {
            return Err(format!("마스크 풀링: {}", unsafe { CStr::from_ptr(pam_sig_error(self.raw)) }.to_string_lossy()));
        }
        for (k, &i) in live.iter().enumerate() {
            out[i] = Some(y[k * D..(k + 1) * D].to_vec());
        }
        Ok(out)
    }
}

impl Drop for SigPool {
    fn drop(&mut self) {
        unsafe { pam_sig_destroy(self.raw) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" {
        fn cudaMalloc(p: *mut *mut f32, n: usize) -> i32;
        fn cudaMemset(p: *mut f32, v: i32, n: usize) -> i32;
        fn cudaFree(p: *mut f32) -> i32;
    }

    /// GPU 메모리가 모자란 장면은 오류로 끝나고 다음 장면은 다시 된다: cargo test -p pam-gpu -- --ignored sigpool
    #[test]
    #[ignore]
    fn a_scene_that_does_not_fit_fails_alone() {
        let z = |n: usize| vec![0f32; n];
        let (kq, dd, d, fd, ff) = (z(NH * D), z(D * D), vec![1f32; D], z(FF * D), z(FF));
        let mut p = SigPool::new(&Weights { kq: &kq, wv: &dd, bv: &d, wo: &dd, bo: &d, lnw: &d, lnb: &d, w1: &fd, b1: &ff, w2: &fd, b2: &d }).unwrap();
        let mut x = std::ptr::null_mut();
        unsafe {
            assert_eq!((cudaMalloc(&mut x, 4 * D * 4), cudaMemset(x, 0, 4 * D * 4)), (0, 0));
        }
        let two = vec![vec![(0, 1.0)], vec![(3, 0.5)]];
        let first = p.run(x, 4, &two).unwrap();
        // 마스크 30 만 개의 가중 평균은 29 GB
        assert!(p.run(x, 4, &vec![vec![(1, 1.0)]; 300_000]).unwrap_err().contains("memory"));
        assert_eq!(p.run(x, 4, &two).unwrap(), first);
        assert_eq!(first[0].as_ref().unwrap()[0], 2.0);
        unsafe { cudaFree(x) };
    }
}
