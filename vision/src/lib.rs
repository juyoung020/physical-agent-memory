//! 인식: PE-Core 사진 · 글 벡터(pam-infer, 직접 CUDA) · ObjectSAM 분할(SAM 3 가 올 때까지 ONNX Runtime, `--ep cpu|cuda`).

pub mod dino;
pub mod embed;
pub mod pe;
pub mod sam3;
pub mod seg;
pub mod text;

use std::sync::OnceLock;

pub const DIM: usize = 1024;
/// PE-Core: 로짓 = SCALE · 코사인 (CLIP 계열 logit_scale 상한 e^4.605 = 100)
pub const SCALE: f32 = 100.0;

static EP: OnceLock<String> = OnceLock::new();

/// 실행기를 정한다(`cpu` · `cuda`). 처음 한 번만 효과가 있다
pub fn set_ep(ep: &str) {
    let _ = EP.set(ep.to_string());
}
pub fn ep() -> &'static str {
    EP.get().map(|s| s.as_str()).unwrap_or("cpu")
}

/// 프로세스에 하나인 ONNX Runtime 환경(common::ort — 뷰어 sgview 글 검색과 같은 것)
fn env() -> &'static ort::environment::Environment {
    common::ort::env()
}

/// 세션: CPU 스레드 `threads`, `cuda` 면 GPU(메모리는 필요한 만큼만 늘림, 한도 `gpu_mem_mb`)
pub fn session(path: &std::path::Path, threads: usize) -> Result<ort::session::Session, String> {
    let e = |x: &dyn std::fmt::Display| format!("{}: {x}", path.display());
    #[allow(unused_mut)]
    let mut b = ort::session::Session::builder(env()).map_err(|x| e(&x))?.with_intra_threads(threads).map_err(|x| e(&x))?;
    if ep() == "cuda" {
        #[cfg(feature = "cuda")]
        {
            let mb: usize = std::env::var("SKMEM_GPU_MEM_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(1024);
            b = b
                .with_execution_providers([ort::ep::CUDA::default()
                    .with_memory_limit(mb << 20)
                    .with_arena_extend_strategy(ort::ep::ArenaExtendStrategy::SameAsRequested)
                    .build()
                    .error_on_failure()])
                .map_err(|x| e(&x))?;
        }
        #[cfg(not(feature = "cuda"))]
        return Err("--ep cuda: 이 빌드에는 CUDA 실행기가 없다(--features cuda 로 빌드)".into());
    }
    b.commit_from_file(path).map_err(|x| e(&x))
}

pub fn cos(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
pub fn normalize(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        v.iter_mut().for_each(|x| *x /= n);
    }
}

/// pam-infer 프로세스 메모리 풀 상한 기본값(MB): 모델 한 벌(SAM 3 ≤ 2.6 GB · PE 1.6 · DINO 0.3 · DA3mv ≤ 2.5 + 여유) 예산 8 GB.
/// `PAM_GPU_MEM_MB` 로 바꿈
pub const GPU_MEM_MB: usize = 8192;
