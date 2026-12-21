// 빌드 스크립트 공용(gpu/build.rs · infer/build.rs 가 include!): CUDA Toolkit 위치와 GPU 세대를 찾는다.
// 위치: PAM_CUDA · CUDA_PATH · CUDA_HOME · PATH 의 nvcc · /usr/local/cuda(-*) · /opt/cuda · 윈도우 기본 설치 폴더(가장 새 판).
// 세대: PAM_CUDA_ARCH(쉼표로 여럿), 없으면 nvidia-smi 의 compute_cap(이 PC 의 GPU 들), 그것도 없으면 120(RTX 50).
use std::path::{Path, PathBuf};

pub struct Cuda {
    pub root: PathBuf,
    pub nvcc: PathBuf,
    pub archs: Vec<String>,
}

fn nvcc_in(root: &Path) -> PathBuf {
    root.join("bin").join(if cfg!(windows) { "nvcc.exe" } else { "nvcc" })
}

/// 폴더 dir 안에서 이름이 prefix 로 시작하는 것 중 판 번호가 가장 큰 것부터
fn newest(dir: &Path, prefix: &str) -> Vec<PathBuf> {
    let mut v: Vec<(Vec<u32>, PathBuf)> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter_map(|p| {
            let n = p.file_name()?.to_str()?.strip_prefix(prefix)?.to_string();
            Some((n.split('.').map(|x| x.parse().unwrap_or(0)).collect(), p))
        })
        .collect();
    v.sort();
    v.into_iter().rev().map(|x| x.1).collect()
}

fn candidates() -> Vec<(String, PathBuf)> {
    let mut c: Vec<(String, PathBuf)> = vec![];
    for k in ["PAM_CUDA", "CUDA_PATH", "CUDA_HOME"] {
        if let Some(v) = std::env::var_os(k) {
            c.push((k.into(), v.into()));
        }
    }
    if let Some(path) = std::env::var_os("PATH") {
        for d in std::env::split_paths(&path) {
            if let Some(root) = d.parent().filter(|r| d.ends_with("bin") && nvcc_in(r).is_file()) {
                c.push(("nvcc on PATH".into(), root.to_path_buf()));
            }
        }
    }
    if cfg!(windows) {
        for p in newest(Path::new("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA"), "v") {
            c.push(("default install".into(), p));
        }
    } else {
        c.push(("default install".into(), "/usr/local/cuda".into()));
        for p in newest(Path::new("/usr/local"), "cuda-") {
            c.push(("default install".into(), p));
        }
        c.push(("default install".into(), "/opt/cuda".into()));
    }
    c
}

/// 이 PC 의 GPU 세대들(nvidia-smi compute_cap "8.6" → "86")
fn detect_archs() -> Vec<String> {
    let Ok(o) = std::process::Command::new("nvidia-smi").args(["--query-gpu=compute_cap", "--format=csv,noheader"]).output() else { return vec![] };
    let mut v: Vec<String> = String::from_utf8_lossy(&o.stdout).lines().map(|l| l.trim().replace('.', "")).filter(|s| !s.is_empty() && s.chars().all(|c| c.is_ascii_digit())).collect();
    v.sort();
    v.dedup();
    v
}

pub fn find() -> Cuda {
    for k in ["PAM_CUDA", "CUDA_PATH", "CUDA_HOME", "PAM_CUDA_ARCH"] {
        println!("cargo:rerun-if-env-changed={k}");
    }
    let cands = candidates();
    let Some((_, root)) = cands.iter().find(|(_, r)| nvcc_in(r).is_file()) else {
        let looked: Vec<String> = cands.iter().map(|(k, p)| format!("{} ({k})", p.display())).collect();
        panic!(
            "CUDA Toolkit not found (looked in: {}): install CUDA 12.8 or newer, or set PAM_CUDA to its folder (docs/setup.md)",
            if looked.is_empty() { "nothing".into() } else { looked.join(", ") }
        );
    };
    let nvcc = nvcc_in(root);
    let archs: Vec<String> = match std::env::var("PAM_CUDA_ARCH") {
        Ok(a) => a.split(',').map(|s| s.trim().replace('.', "")).filter(|s| !s.is_empty()).collect(),
        Err(_) => {
            let d = detect_archs();
            if d.is_empty() {
                println!("cargo:warning=no GPU found by nvidia-smi: building CUDA kernels for sm_120 (RTX 50); set PAM_CUDA_ARCH for another GPU");
                vec!["120".into()]
            } else {
                d
            }
        }
    };
    // 이 nvcc 가 그 세대를 만들 수 있는지(못 하면 nvcc 오류가 길어 먼저 한 줄로)
    if let Ok(o) = std::process::Command::new(&nvcc).arg("--list-gpu-arch").output() {
        let known = String::from_utf8_lossy(&o.stdout).to_string();
        if !known.trim().is_empty() {
            for a in &archs {
                if !known.lines().any(|l| l.trim() == format!("compute_{a}")) {
                    panic!("{} cannot build for sm_{a}: install a newer CUDA Toolkit (sm_120 needs 12.8 or newer) or set PAM_CUDA_ARCH (docs/setup.md)", nvcc.display());
                }
            }
        }
    }
    // cc 는 NVCC 의 nvcc 를 쓴다(PATH 에 없어도)
    unsafe { std::env::set_var("NVCC", &nvcc) };
    Cuda { root: root.clone(), nvcc, archs }
}

impl Cuda {
    /// nvcc 세대 인자(세대마다 하나)
    pub fn gencode(&self) -> Vec<String> {
        self.archs.iter().map(|a| format!("-gencode=arch=compute_{a},code=sm_{a}")).collect()
    }
    /// cudart_static 이 있는 폴더
    pub fn lib_dir(&self) -> PathBuf {
        if cfg!(windows) {
            return self.root.join("lib/x64");
        }
        ["lib64", "lib", "targets/x86_64-linux/lib"].iter().map(|d| self.root.join(d)).find(|p| p.is_dir()).unwrap_or_else(|| self.root.join("lib64"))
    }
}
