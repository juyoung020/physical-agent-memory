//! core/*.cu 와 모델 폴더(adapointr/*.cu)를 nvcc 로 정적 라이브러리 하나로 묶고 cudart(정적)를 링크한다.
//! CUDA 위치: PAM_CUDA(없으면 CUDA_PATH), GPU 세대: PAM_CUDA_ARCH(기본 120 = RTX 50).
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=PAM_CUDA");
    println!("cargo:rerun-if-env-changed=PAM_CUDA_ARCH");
    let cuda = std::env::var("PAM_CUDA").or_else(|_| std::env::var("CUDA_PATH")).expect("CUDA 를 찾지 못함: PAM_CUDA 또는 CUDA_PATH");
    let arch = std::env::var("PAM_CUDA_ARCH").unwrap_or_else(|_| "120".into());
    let mut srcs: Vec<PathBuf> = vec![];
    for dir in ["core", "adapointr"] {
        println!("cargo:rerun-if-changed={dir}");
        for e in std::fs::read_dir(dir).unwrap().filter_map(|e| e.ok()) {
            let p = e.path();
            if p.extension().is_some_and(|x| x == "cu" || x == "cuh") {
                println!("cargo:rerun-if-changed={}", p.display());
            }
            if p.extension().is_some_and(|x| x == "cu") {
                srcs.push(p);
            }
        }
    }
    let mut b = cc::Build::new();
    if cfg!(windows) {
        b.flag("-Xcompiler=/O2,/Zc:preprocessor,/utf-8");
    }
    b.cuda(true)
        .cudart("static")
        .flag(format!("-gencode=arch=compute_{arch},code=sm_{arch}"))
        .flag("-O3")
        .flag("--std=c++17")
        .flag("-lineinfo")
        .files(&srcs)
        .compile("paminfer");
    let lib = PathBuf::from(&cuda).join(if cfg!(windows) { "lib/x64" } else { "lib64" });
    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-lib=static=cudart_static");
    if !cfg!(windows) {
        println!("cargo:rustc-link-lib=dylib=rt");
        println!("cargo:rustc-link-lib=dylib=dl");
    }
}
