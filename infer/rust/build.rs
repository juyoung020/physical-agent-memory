// infer/ 를 CMake 로 빌드(산출물 infer/build)하고 정적 라이브러리를 링크한다. 모델 라이브러리(libpam_*.a)는 등록 코드가
// 정적 초기화에 있어 --whole-archive 로 묶는다.
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("..");
    let build = root.join("build");
    let cuda = std::env::var("PAM_CUDA").unwrap_or_else(|_| "/usr/local/cuda-12.8".into());
    let ok = Command::new("cmake")
        .args(["-S", root.to_str().unwrap(), "-B", build.to_str().unwrap(), "-DCMAKE_BUILD_TYPE=Release"])
        .arg(format!("-DCMAKE_CUDA_COMPILER={cuda}/bin/nvcc"))
        .arg(format!("-DCUDAToolkit_ROOT={cuda}"))
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    assert!(ok, "cmake configure failed");
    let ok = Command::new("cmake").args(["--build", build.to_str().unwrap(), "-j", "16"]).status().map(|s| s.success()).unwrap_or(false);
    assert!(ok, "cmake build failed");
    // 모델 라이브러리: build/<모델>/libpam_<모델>.a
    let mut whole = vec![];
    for m in ["pe", "dino", "sam3", "da3mv", "sam3d"] {
        let d = build.join(m);
        if d.join(format!("libpam_{m}.a")).exists() {
            println!("cargo:rustc-link-search=native={}", d.display());
            whole.push(format!("pam_{m}"));
        }
    }
    println!("cargo:rustc-link-search=native={}", build.join("core").display());
    for w in &whole {
        println!("cargo:rustc-link-lib=static:+whole-archive={w}");
    }
    println!("cargo:rustc-link-lib=static=pam_infer_core");
    println!("cargo:rustc-link-search=native={cuda}/lib64");
    println!("cargo:rustc-link-search=native=/usr/lib/x86_64-linux-gnu");
    for l in ["nvinfer", "cudart", "cublas", "nvjpeg", "stdc++"] {
        println!("cargo:rustc-link-lib=dylib={l}");
    }
    println!("cargo:rerun-if-changed=../core");
    for m in ["pe", "dino", "sam3", "da3mv", "sam3d"] {
        println!("cargo:rerun-if-changed=../{m}");
    }
}
