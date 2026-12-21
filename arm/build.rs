//! 물리 엔진(physics/ 의 CPU 코드: host · plan · sim · liquid · decomp)을 정적으로 묶고 MuJoCo(공유 라이브러리)를 링크한다.
//! MuJoCo 위치: PAM_MUJOCO(없으면 윈도우 %USERPROFILE%\mujoco-4.0.1, 리눅스 ~/skillarm/third_party/mujoco).
//! 윈도우는 mujoco.dll 을 실행 파일 옆(target/<profile>)에 복사한다.
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=PAM_MUJOCO");
    let src = PathBuf::from("../physics/src");
    let inc = PathBuf::from("../physics/include");
    for f in ["host.cpp", "plan.cpp", "sim.cpp", "liquid.cpp", "decomp.cpp"] {
        println!("cargo:rerun-if-changed={}", src.join(f).display());
    }
    println!("cargo:rerun-if-changed=../physics/include");
    println!("cargo:rerun-if-changed=../physics/src");
    let win = std::env::var("CARGO_CFG_WINDOWS").is_ok();
    let home = std::env::var(if win { "USERPROFILE" } else { "HOME" }).unwrap_or_default();
    let mj = std::env::var("PAM_MUJOCO").map(PathBuf::from).unwrap_or_else(|_| {
        if win { PathBuf::from(&home).join("mujoco-4.0.1") } else { PathBuf::from(&home).join("skillarm/third_party/mujoco") }
    });
    // 없으면 빌드 오류 한 줄: 어느 폴더를 찾았는지와 받는 곳
    if !mj.join("include").join("mujoco").join("mujoco.h").is_file() {
        panic!(
            "MuJoCo 4.0.1 not found at {} : unpack mujoco-4.0.1-windows-x86_64.zip from https://github.com/google-deepmind/mujoco/releases/tag/4.0.1 there, or set PAM_MUJOCO (docs/setup.md)",
            mj.display()
        );
    }
    let mut b = cc::Build::new();
    b.cpp(true).include(&inc).include(mj.join("include")).include(&src).files(["host.cpp", "plan.cpp", "sim.cpp", "liquid.cpp", "decomp.cpp"].map(|f| src.join(f)));
    if win {
        // CMake Release 와 같은 옵션(/MD 런타임은 cc 기본)
        b.flag("/std:c++17").flag("/utf-8").flag("/fp:precise").flag("/O2").flag("/Ob2").define("_USE_MATH_DEFINES", None).define("NDEBUG", None);
    } else {
        b.flag("-std=c++17").flag("-O2").flag("-ffp-contract=off").define("NDEBUG", None);
    }
    b.warnings(false).compile("pamcpu");
    println!("cargo:rustc-link-search=native={}", mj.join("lib").display());
    println!("cargo:rustc-link-lib=dylib=mujoco");
    if win {
        // OUT_DIR = target/<profile>/build/<crate>/out → 실행 파일 폴더는 세 단계 위
        let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
        if let Some(exe_dir) = out.ancestors().nth(3) {
            let _ = std::fs::copy(mj.join("bin/mujoco.dll"), exe_dir.join("mujoco.dll"));
        }
    } else {
        println!("cargo:rustc-link-lib=dylib=stdc++");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", mj.join("lib").display());
    }
}
