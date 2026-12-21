//! cuda/*.cu 를 nvcc 로 정적 라이브러리로 묶고 cudart(정적)를 링크한다.
//! CUDA 위치: PAM_CUDA(없으면 CUDA_PATH), GPU 세대: PAM_CUDA_ARCH(기본 120 = RTX 50).
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=cuda");
    println!("cargo:rerun-if-env-changed=PAM_CUDA");
    println!("cargo:rerun-if-env-changed=PAM_CUDA_ARCH");
    let cuda = std::env::var("PAM_CUDA").or_else(|_| std::env::var("CUDA_PATH")).expect("CUDA Toolkit not found: install CUDA 12.8 or newer (sets CUDA_PATH) or set PAM_CUDA (docs/setup.md)");
    let arch = std::env::var("PAM_CUDA_ARCH").unwrap_or_else(|_| "120".into());
    let srcs: Vec<PathBuf> = std::fs::read_dir("cuda")
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "cu"))
        .collect();
    for s in &srcs {
        println!("cargo:rerun-if-changed={}", s.display());
    }
    let mut b = cc::Build::new();
    // MSVC 호스트 컴파일러 옵션은 윈도우에서만
    if cfg!(windows) {
        b.flag("-Xcompiler=/O2,/Zc:preprocessor,/utf-8");
    }
    b.cuda(true)
        .cudart("static")
        .flag(format!("-gencode=arch=compute_{arch},code=sm_{arch}"))
        .flag("-O3")
        .flag("--std=c++17")
        // 수치는 CPU 와 같은 식 · 같은 순서: FMA 로 묶지 않는다
        .flag("--fmad=false")
        .files(&srcs)
        .compile("pamgpu");
    let lib = PathBuf::from(&cuda).join(if cfg!(windows) { "lib/x64" } else { "lib64" });
    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-lib=static=cudart_static");
    if !cfg!(windows) {
        println!("cargo:rustc-link-lib=dylib=rt");
        println!("cargo:rustc-link-lib=dylib=dl");
    }
}
