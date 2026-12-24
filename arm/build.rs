//! 물리 엔진(physics/ 의 CPU 코드: host · plan · sim · liquid · decomp)을 정적으로 묶고 MuJoCo(공유 라이브러리)를 링크한다.
//! MuJoCo 위치: PAM_MUJOCO, 저장소 models/mujoco-4.0.1, ~/mujoco-4.0.1, 리눅스는 ~/skillarm/third_party/mujoco · ~/.mujoco/mujoco-4.0.1 ·
//! /opt/mujoco-4.0.1 · /usr/local 차례. 어디에도 없으면 공식 릴리스(4.0.1)를 models/mujoco-4.0.1 에 받아 푼다(curl · tar).
//! 윈도우는 mujoco.dll 을 실행 파일 옆(target/<profile>)에 복사한다.
use std::path::{Path, PathBuf};

const MJ_VER: &str = "4.0.1";

fn has_mj(d: &Path) -> bool {
    d.join("include").join("mujoco").join("mujoco.h").is_file()
}

/// 찾는 차례
fn mj_candidates(win: bool, home: &Path, repo: &Path) -> Vec<PathBuf> {
    let mut c = vec![repo.join("models").join(format!("mujoco-{MJ_VER}")), home.join(format!("mujoco-{MJ_VER}"))];
    if !win {
        c.extend([home.join("skillarm/third_party/mujoco"), home.join(format!(".mujoco/mujoco-{MJ_VER}")), PathBuf::from(format!("/opt/mujoco-{MJ_VER}")), PathBuf::from("/usr/local")]);
    }
    c
}

/// 공식 릴리스를 dest 에 받아 풂(dest/include/mujoco/mujoco.h 가 생기게)
fn fetch_mj(win: bool, dest: &Path) -> Result<(), String> {
    let file = if win { format!("mujoco-{MJ_VER}-windows-x86_64.zip") } else { format!("mujoco-{MJ_VER}-linux-x86_64.tar.gz") };
    let url = format!("https://github.com/google-deepmind/mujoco/releases/download/{MJ_VER}/{file}");
    let parent = dest.parent().ok_or("no parent folder")?;
    let part = parent.join(format!("mujoco-{MJ_VER}.part"));
    let _ = std::fs::remove_dir_all(&part);
    std::fs::create_dir_all(&part).map_err(|e| format!("{}: {e}", part.display()))?;
    let arc = part.join(&file);
    println!("cargo:warning=MuJoCo {MJ_VER} not found: downloading {url}");
    let ok = std::process::Command::new("curl").args(["-fL", "--retry", "3", "-o"]).arg(&arc).arg(&url).status().map_err(|e| format!("curl: {e}"))?;
    if !ok.success() {
        return Err(format!("curl {url} failed ({ok})"));
    }
    // 윈도우 tar(bsdtar)는 zip 도 푼다. Git Bash 의 GNU tar 는 zip 을 못 풀어 시스템 것을 먼저
    let sys_tar = PathBuf::from("C:/Windows/System32/tar.exe");
    let tar = if win && sys_tar.is_file() { sys_tar } else { PathBuf::from("tar") };
    let ok = std::process::Command::new(&tar).arg("-xf").arg(&arc).arg("-C").arg(&part).status().map_err(|e| format!("tar: {e}"))?;
    if !ok.success() {
        return Err(format!("unpacking {} failed ({ok})", arc.display()));
    }
    let _ = std::fs::remove_file(&arc);
    // 묶음 맨 위에 폴더가 하나 있으면 그 폴더가 MuJoCo
    let top = if has_mj(&part) {
        part.clone()
    } else {
        std::fs::read_dir(&part).map_err(|e| e.to_string())?.filter_map(|e| e.ok().map(|e| e.path())).find(|p| has_mj(p)).ok_or("no include/mujoco/mujoco.h in the archive")?
    };
    std::fs::rename(&top, dest).map_err(|e| format!("{} → {}: {e}", top.display(), dest.display()))?;
    let _ = std::fs::remove_dir_all(&part);
    Ok(())
}

fn find_mj(win: bool) -> PathBuf {
    let home = PathBuf::from(std::env::var(if win { "USERPROFILE" } else { "HOME" }).unwrap_or_default());
    let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    if let Ok(p) = std::env::var("PAM_MUJOCO") {
        let p = PathBuf::from(p);
        if !has_mj(&p) {
            panic!("PAM_MUJOCO={} has no include/mujoco/mujoco.h: point it at the unpacked MuJoCo {MJ_VER} folder, or unset it to use the one the build downloads (docs/setup.md)", p.display());
        }
        return p;
    }
    let cands = mj_candidates(win, &home, &repo);
    if let Some(p) = cands.iter().find(|p| has_mj(p)) {
        return p.clone();
    }
    let dest = repo.join("models").join(format!("mujoco-{MJ_VER}"));
    match fetch_mj(win, &dest) {
        Ok(()) => dest,
        Err(e) => panic!(
            "MuJoCo {MJ_VER} not found (looked in: {}) and the download failed: {e}. Unpack the MuJoCo {MJ_VER} release from https://github.com/google-deepmind/mujoco/releases/tag/{MJ_VER} into {} or set PAM_MUJOCO (docs/setup.md)",
            cands.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", "),
            dest.display()
        ),
    }
}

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
    let mj = find_mj(win);
    let mut b = cc::Build::new();
    b.cpp(true).include(&inc).include(mj.join("include")).include(&src).files(["host.cpp", "plan.cpp", "sim.cpp", "liquid.cpp", "decomp.cpp"].map(|f| src.join(f)));
    if win {
        // CMake Release 와 같은 옵션(/MD 런타임은 cc 기본)
        b.flag("/std:c++17").flag("/utf-8").flag("/fp:precise").flag("/O2").flag("/Ob2").define("_USE_MATH_DEFINES", None).define("NDEBUG", None);
    } else {
        // -O3 의 벡터화도 셈의 차례를 바꾸지 않고 -ffp-contract=off 는 곱셈과 덧셈을 합치지 않아 결과는 비트까지 같다
        b.flag("-std=c++17").flag("-O3").flag("-ffp-contract=off").define("NDEBUG", None);
        // x86-64 의 MuJoCo 가 이미 AVX 를 쓴다
        if std::env::var("CARGO_CFG_TARGET_ARCH").is_ok_and(|a| a == "x86_64") {
            b.flag("-mavx");
        }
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
