//! 인식(모두 pam-infer 직접 CUDA): SAM 3 분할, PE-Core 사진 · 글 벡터, DINOv3 개체 특징.

pub mod dino;
pub mod embed;
pub mod pe;
pub mod sam3;
pub mod seg;
pub mod text;

pub const DIM: usize = 1024;
/// PE-Core: 로짓 = SCALE · 코사인 (CLIP 계열 logit_scale 상한 e^4.605 = 100)
pub const SCALE: f32 = 100.0;

pub fn cos(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
pub fn normalize(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        v.iter_mut().for_each(|x| *x /= n);
    }
}

/// pam-infer 프로세스 메모리 풀 상한 기본값(MB): 모델 한 벌(SAM 3 2.6 GB · PE 1.6 · DINO 0.3 · DA3mv 1.7 · SAM 3D 2.3 + 작업) 10 GB.
/// `PAM_GPU_MEM_MB` 로 바꿈
pub const GPU_MEM_MB: usize = 10240;
