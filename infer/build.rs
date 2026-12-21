//! core/*.cu 와 모델 폴더(adapointr/*.cu)를 nvcc 로 정적 라이브러리 하나로 묶고, SAM 3(sam3/: 바탕 base/ + 모델 src/)를 또 하나로 묶어
//! cudart(정적)를 링크한다. CUDA 위치: PAM_CUDA(없으면 CUDA_PATH), GPU 세대: PAM_CUDA_ARCH(기본 120 = RTX 50).
use std::path::PathBuf;

/// 폴더들의 소스(확장자 exts) 목록. 고치면 다시 빌드하도록 헤더까지 알린다
fn sources(dirs: &[&str], exts: &[&str]) -> Vec<PathBuf> {
    let mut srcs = vec![];
    for dir in dirs {
        println!("cargo:rerun-if-changed={dir}");
        for e in std::fs::read_dir(dir).unwrap().filter_map(|e| e.ok()) {
            let p = e.path();
            let ext = p.extension().and_then(|x| x.to_str()).unwrap_or("");
            if ["cu", "cuh", "cpp", "hpp", "h"].contains(&ext) {
                println!("cargo:rerun-if-changed={}", p.display());
            }
            if exts.contains(&ext) {
                srcs.push(p);
            }
        }
    }
    srcs.sort();
    srcs
}

fn nvcc(arch: &str) -> cc::Build {
    let mut b = cc::Build::new();
    if cfg!(windows) {
        b.flag("-Xcompiler=/O2,/Zc:preprocessor,/Zc:__cplusplus,/utf-8,/EHsc");
    }
    b.cuda(true).cudart("static").flag(format!("-gencode=arch=compute_{arch},code=sm_{arch}")).flag("-O3").flag("--std=c++17").flag("-lineinfo");
    b
}

fn main() {
    println!("cargo:rerun-if-env-changed=PAM_CUDA");
    println!("cargo:rerun-if-env-changed=PAM_CUDA_ARCH");
    let cuda = std::env::var("PAM_CUDA").or_else(|_| std::env::var("CUDA_PATH")).expect("CUDA Toolkit not found: install CUDA 12.8 or newer (sets CUDA_PATH) or set PAM_CUDA (docs/setup.md)");
    let arch = std::env::var("PAM_CUDA_ARCH").unwrap_or_else(|_| "120".into());
    nvcc(&arch).files(sources(&["core", "adapointr"], &["cu"])).compile("paminfer");
    // SAM 3: 바탕(base/: 텐서 · safetensors · 공용 연산) + 모델(src/). C ABI = sam3/include/sam3.h
    println!("cargo:rerun-if-changed=sam3/include");
    nvcc(&arch)
        .flag("--expt-relaxed-constexpr")
        .include("sam3/base")
        .include("sam3/src")
        .include("sam3/include")
        .files(sources(&["sam3/base", "sam3/src"], &["cu", "cpp"]))
        .compile("pamsam3");
    let lib = PathBuf::from(&cuda).join(if cfg!(windows) { "lib/x64" } else { "lib64" });
    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-lib=static=cudart_static");
    if !cfg!(windows) {
        println!("cargo:rustc-link-lib=dylib=rt");
        println!("cargo:rustc-link-lib=dylib=dl");
    }
}
