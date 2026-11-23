// infer 를 sam3 + sam3d 만 CMake 로 빌드(OUT_DIR)하고 정적 링크(등록 코드 때문에 whole-archive)
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let infer = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../..");
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("infer");
    let cuda = std::env::var("PAM_CUDA").unwrap_or_else(|_| "/usr/local/cuda-12.8".into());
    let st = Command::new("cmake")
        .args(["-S", infer.to_str().unwrap(), "-B", out.to_str().unwrap(), "-DCMAKE_BUILD_TYPE=Release", "-DPAM_MODELS=sam3;sam3d"])
        .arg(format!("-DCMAKE_CUDA_COMPILER={cuda}/bin/nvcc"))
        .arg(format!("-DCUDAToolkit_ROOT={cuda}"))
        .status()
        .expect("cmake");
    assert!(st.success());
    let st = Command::new("cmake").args(["--build", out.to_str().unwrap(), "-j", "16", "--target", "pam_sam3d", "pam_sam3"]).status().expect("cmake build");
    assert!(st.success());
    for m in ["sam3d", "sam3"] {
        println!("cargo:rustc-link-search=native={}", out.join(m).display());
        println!("cargo:rustc-link-lib=static:+whole-archive=pam_{m}");
    }
    println!("cargo:rustc-link-search=native={}", out.join("core").display());
    println!("cargo:rustc-link-lib=static=pam_infer_core");
    println!("cargo:rustc-link-search=native={cuda}/lib64");
    for l in ["cudart", "nvjpeg", "cuda", "stdc++"] {
        println!("cargo:rustc-link-lib=dylib={l}");
    }
    println!("cargo:rerun-if-changed=../src");
    println!("cargo:rerun-if-changed=../include");
}
