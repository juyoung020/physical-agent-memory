// infer/da3mv 를 CMake 로 빌드(산출물 OUT_DIR)하고 엔진 정적 라이브러리를 링크한다.
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let src = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("..");
    let build = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("cmake");
    let cuda = std::env::var("PAM_CUDA").unwrap_or_else(|_| "/usr/local/cuda-12.8".into());
    let ok = Command::new("cmake")
        .args(["-S", src.to_str().unwrap(), "-B", build.to_str().unwrap(), "-DCMAKE_BUILD_TYPE=Release"])
        .arg(format!("-DCMAKE_CUDA_COMPILER={cuda}/bin/nvcc"))
        .arg(format!("-DCUDAToolkit_ROOT={cuda}"))
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    assert!(ok, "cmake configure failed");
    let ok = Command::new("cmake")
        .args(["--build", build.to_str().unwrap(), "-j", "16", "--target", "da3mv_engine"])
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    assert!(ok, "cmake build failed");
    println!("cargo:rustc-link-search=native={}", build.display());
    println!("cargo:rustc-link-lib=static=da3mv_engine");
    println!("cargo:rustc-link-search=native={cuda}/lib64");
    println!("cargo:rustc-link-search=native=/usr/lib/x86_64-linux-gnu");
    for l in ["cudart", "stdc++"] {
        println!("cargo:rustc-link-lib=dylib={l}");
    }
    for d in ["../src", "../include", "../CMakeLists.txt"] {
        println!("cargo:rerun-if-changed={d}");
    }
}
