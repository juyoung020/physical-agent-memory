//! `rtabmap` 기능: cpp/rtab.cc(원본 RTAB-Map C 함수 래퍼)를 빌드하고 보드에 설치된 원본 라이브러리에 링크한다.
//! RTABMAP_DIR(기본 ~/opt/rtabmap_a76) = RTAB-Map 0.24.2 설치 폴더, OPENCV_DIR(기본 ~/opt/opencv) = 그 RTAB-Map 이 쓰는 OpenCV(contrib 포함).
//! 실행 파일이 두 라이브러리 폴더를 찾는 길(rpath)은 pipeline/build.rs 가 단다.
fn main() {
    println!("cargo:rerun-if-changed=cpp/rtab.cc");
    println!("cargo:rerun-if-env-changed=RTABMAP_DIR");
    println!("cargo:rerun-if-env-changed=OPENCV_DIR");
    if std::env::var_os("CARGO_FEATURE_RTABMAP").is_none() {
        return;
    }
    let home = std::env::var("HOME").unwrap_or_default();
    let dir = std::env::var("RTABMAP_DIR").unwrap_or_else(|_| format!("{home}/opt/rtabmap_a76"));
    let cv = std::env::var("OPENCV_DIR").unwrap_or_else(|_| format!("{home}/opt/opencv"));
    for f in [format!("{dir}/lib/librtabmap_core.so"), format!("{cv}/lib/libopencv_core.so")] {
        if !std::path::Path::new(&f).exists() {
            panic!("원본 RTAB-Map 빌드에 필요한 것을 찾지 못함: {f} (RTABMAP_DIR · OPENCV_DIR 로 설치 폴더를 알려 주기)");
        }
    }
    let mut b = cc::Build::new();
    b.cpp(true).file("cpp/rtab.cc").flag("-std=c++17").flag_if_supported("-Wno-deprecated-declarations").flag_if_supported("-Wno-unused-parameter");
    // RTAB-Map 이 내보낸 include 경로(RTABMap_coreTargets.cmake)와 같게
    b.include(format!("{dir}/include/rtabmap-0.24")).include(format!("{cv}/include/opencv4")).include("/usr/include/eigen3");
    if let Some(p) = std::fs::read_dir("/usr/include").ok().and_then(|d| d.flatten().map(|e| e.path()).find(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("pcl-")))) {
        b.include(p);
    }
    b.compile("rtabshim");
    println!("cargo:rustc-link-search=native={dir}/lib");
    println!("cargo:rustc-link-search=native={cv}/lib");
    for l in ["rtabmap_core", "rtabmap_utilite", "opencv_core", "opencv_imgproc", "stdc++"] {
        println!("cargo:rustc-link-lib=dylib={l}");
    }
}
