//! 인식: ObjectSAM(이름 없는 물체 분할) · SigLIP2 사진 벡터 · SigLIP2 글 벡터. ONNX Runtime 환경은 프로세스에 하나이고,
//! 실행기는 `--ep cpu|cuda` 로 고른다(CUDA 는 `cuda` 기능으로 빌드했을 때).

pub mod embed;
pub mod seg;
pub mod text;

use std::sync::OnceLock;

pub const DIM: usize = 768;
/// SigLIP2 base patch32-256: 로짓 = SCALE · 코사인 (체크포인트 logit_scale = e^4.717)
pub const SCALE: f32 = 111.83;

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
