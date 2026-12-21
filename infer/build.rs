//! core/*.cu 와 모델 폴더(adapointr/*.cu)를 nvcc 로 정적 라이브러리 하나로 묶고, SAM 3(sam3/: 바탕 base/ + 모델 src/)를 또 하나로 묶어
//! cudart(정적)를 링크한다. CUDA 위치 · GPU 세대는 ../gpu/cuda_env.rs 가 찾는다(PAM_CUDA · PAM_CUDA_ARCH 로 바꿀 수 있음).
use std::path::PathBuf;

#[allow(dead_code)]
mod cuda_env {
    include!("../gpu/cuda_env.rs");
}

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

fn nvcc(cuda: &cuda_env::Cuda) -> cc::Build {
    let mut b = cc::Build::new();
    if cfg!(windows) {
        b.flag("-Xcompiler=/O2,/Zc:preprocessor,/Zc:__cplusplus,/utf-8,/EHsc");
    }
    for g in cuda.gencode() {
        b.flag(g);
    }
    b.cuda(true).cudart("static").flag("-O3").flag("--std=c++17").flag("-lineinfo");
    b
}

fn main() {
    println!("cargo:rerun-if-changed=../gpu/cuda_env.rs");
    let cuda = cuda_env::find();
    nvcc(&cuda).files(sources(&["core", "adapointr"], &["cu"])).compile("paminfer");
    // SAM 3: 바탕(base/: 텐서 · safetensors · 공용 연산) + 모델(src/). C ABI = sam3/include/sam3.h
    println!("cargo:rerun-if-changed=sam3/include");
    nvcc(&cuda)
        .flag("--expt-relaxed-constexpr")
        .include("sam3/base")
        .include("sam3/src")
        .include("sam3/include")
        .files(sources(&["sam3/base", "sam3/src"], &["cu", "cpp"]))
        .compile("pamsam3");
    println!("cargo:rustc-link-search=native={}", cuda.lib_dir().display());
    println!("cargo:rustc-link-lib=static=cudart_static");
    if !cfg!(windows) {
        println!("cargo:rustc-link-lib=dylib=rt");
        println!("cargo:rustc-link-lib=dylib=dl");
    }
}
