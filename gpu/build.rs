//! cuda/*.cu 를 nvcc 로 정적 라이브러리로 묶고 cudart(정적)를 링크한다.
//! CUDA 위치 · GPU 세대는 cuda_env.rs 가 찾는다(PAM_CUDA · PAM_CUDA_ARCH 로 바꿀 수 있음).
use std::path::PathBuf;

#[allow(dead_code)]
mod cuda_env {
    include!("cuda_env.rs");
}

fn main() {
    println!("cargo:rerun-if-changed=cuda");
    println!("cargo:rerun-if-changed=cuda_env.rs");
    let cuda = cuda_env::find();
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
    for g in cuda.gencode() {
        b.flag(g);
    }
    b.cuda(true)
        .cudart("static")
        .flag("-O3")
        .flag("--std=c++17")
        // 수치는 CPU 와 같은 식 · 같은 순서: FMA 로 묶지 않는다
        .flag("--fmad=false")
        .files(&srcs)
        .compile("pamgpu");
    println!("cargo:rustc-link-search=native={}", cuda.lib_dir().display());
    println!("cargo:rustc-link-lib=static=cudart_static");
    if !cfg!(windows) {
        println!("cargo:rustc-link-lib=dylib=rt");
        println!("cargo:rustc-link-lib=dylib=dl");
    }
}
