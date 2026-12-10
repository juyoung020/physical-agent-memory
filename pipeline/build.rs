//! `rtabmap` 기능: 실행 파일에 원본 RTAB-Map · 그 OpenCV 폴더를 찾는 길(rpath)을 단다(slam/build.rs 와 같은 기본 폴더).
//! 시스템 OpenCV 와 이름(soname)이 같아, 길을 달지 않으면 실행 때 시스템 것이 먼저 잡힌다.
fn main() {
    println!("cargo:rerun-if-env-changed=RTABMAP_DIR");
    println!("cargo:rerun-if-env-changed=OPENCV_DIR");
    if std::env::var_os("CARGO_FEATURE_RTABMAP").is_none() {
        return;
    }
    let home = std::env::var("HOME").unwrap_or_default();
    let dir = std::env::var("RTABMAP_DIR").unwrap_or_else(|_| format!("{home}/opt/rtabmap_a76"));
    let cv = std::env::var("OPENCV_DIR").unwrap_or_else(|_| format!("{home}/opt/opencv"));
    println!("cargo:rustc-link-arg-bins=-Wl,-rpath,{dir}/lib:{cv}/lib");
}
