//! 프로세스에 ONNX Runtime 환경 하나: 분할·깊이·특징점·사진 벡터(pipeline)와 글 검색(sgview)이 같은 환경에서 세션을 만든다.
//! 세션마다 스레드 수(`with_intra_threads`)는 부르는 쪽이 정한다.
//!
//! 윈도우는 ONNX Runtime 이 실행 파일에 정적으로 들어 있다. 리눅스는 실행 때 libonnxruntime.so 를 읽는다([`find_dylib`]:
//! `ORT_DYLIB_PATH`, 실행 파일 옆, 모델 폴더의 onnxruntime/, ~/opt · /opt 의 onnxruntime*, /usr/local/lib · /usr/lib, ROS /opt/ros/*/lib 차례로
//! 판이 [`MIN_MINOR`] 이상인 것 중 가장 새 것). 없거나 낡았으면 할 일을 한 줄로 알린다.

/// 필요한 ONNX Runtime 판: 1.MIN_MINOR 이상(ort 크레이트의 API 판)
pub const MIN_MINOR: u32 = ort::MINOR_VERSION;

/// 환경을 만들거나(처음 한 번) 만든 것을 돌려준다. 못 만들면 할 일을 적은 한 줄
pub fn try_env() -> Result<&'static ort::environment::Environment, String> {
    static ENV: std::sync::OnceLock<Result<&'static ort::environment::Environment, String>> = std::sync::OnceLock::new();
    ENV.get_or_init(|| {
        let b = builder()?;
        b.build().map(|e| &*Box::leak(Box::new(e))).map_err(|e| format!("ONNX Runtime: {e}"))
    })
    .clone()
}

/// [`try_env`], 못 만들면 그 한 줄을 알리고 끝냄
pub fn env() -> &'static ort::environment::Environment {
    try_env().unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1)
    })
}

#[cfg(windows)]
fn builder() -> Result<ort::environment::EnvironmentBuilder, String> {
    Ok(ort::init())
}

#[cfg(not(windows))]
fn builder() -> Result<ort::environment::EnvironmentBuilder, String> {
    let p = find_dylib()?;
    ort::init_from(&p).map_err(|e| format!("ONNX Runtime {}: {e}", p.display()))
}

/// 할 일(못 찾았거나 낡았을 때)
pub const NEXT: &str = "run `pam-arm models fetch --only onnxruntime`, or set ORT_DYLIB_PATH to a libonnxruntime.so of that version or newer (docs/setup.md)";

/// 파일 이름의 판(libonnxruntime.so.1.31.0 → (1, 31, 0)). 이름에 판이 없으면 링크를 따라가 본다
pub fn version_of(p: &std::path::Path) -> Option<(u32, u32, u32)> {
    let parse = |p: &std::path::Path| -> Option<(u32, u32, u32)> {
        let n = p.file_name()?.to_str()?;
        let v: Vec<u32> = n.split_once(".so.").map(|x| x.1)?.split('.').map(|x| x.parse().ok()).collect::<Option<_>>()?;
        (v.len() >= 2).then(|| (v[0], v[1], v.get(2).copied().unwrap_or(0)))
    };
    parse(p).or_else(|| p.canonicalize().ok().and_then(|c| parse(&c)))
}

/// 찾을 폴더들(차례)
pub fn dylib_dirs() -> Vec<std::path::PathBuf> {
    use std::path::PathBuf;
    let mut d: Vec<PathBuf> = vec![];
    if let Some(e) = std::env::current_exe().ok().and_then(|e| e.parent().map(PathBuf::from)) {
        d.push(e);
    }
    for m in crate::models::dirs() {
        d.push(m.join("onnxruntime"));
        d.push(m.join("onnxruntime").join("lib"));
    }
    // 이름이 onnxruntime 으로 시작하는 폴더들(공식 tgz 를 푼 onnxruntime-linux-x64-1.31.0 등)
    let mut glob = |root: PathBuf| {
        let mut v: Vec<PathBuf> = std::fs::read_dir(&root).into_iter().flatten().filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("onnxruntime"))).collect();
        v.sort();
        for p in v.into_iter().rev() {
            d.push(p.join("lib"));
            d.push(p);
        }
    };
    if let Some(h) = std::env::var_os("HOME") {
        glob(PathBuf::from(&h).join("opt"));
        glob(PathBuf::from(&h).join(".local"));
    }
    glob(PathBuf::from("/opt"));
    for s in ["/usr/local/lib", "/usr/lib", "/usr/lib/x86_64-linux-gnu", "/usr/lib/aarch64-linux-gnu"] {
        d.push(s.into());
    }
    let mut ros: Vec<PathBuf> = std::fs::read_dir("/opt/ros").into_iter().flatten().filter_map(|e| e.ok().map(|e| e.path().join("lib"))).collect();
    ros.sort();
    d.extend(ros);
    d
}

/// 쓸 libonnxruntime.so: `ORT_DYLIB_PATH` 가 있으면 그것, 없으면 [`dylib_dirs`] 에서 판이 맞는 가장 새 것
pub fn find_dylib() -> Result<std::path::PathBuf, String> {
    if let Some(p) = std::env::var_os("ORT_DYLIB_PATH") {
        let p = std::path::PathBuf::from(p);
        return if p.is_file() { Ok(p) } else { Err(format!("ORT_DYLIB_PATH={} is not a file: {NEXT}", p.display())) };
    }
    let dirs = dylib_dirs();
    let mut found: Vec<((u32, u32, u32), std::path::PathBuf)> = vec![];
    for d in &dirs {
        for e in std::fs::read_dir(d).into_iter().flatten().flatten() {
            let p = e.path();
            let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if (n == "libonnxruntime.so" || n.starts_with("libonnxruntime.so.")) && p.is_file() {
                if let Some(v) = version_of(&p) {
                    found.push((v, p));
                }
            }
        }
    }
    found.sort_by(|a, b| b.0.cmp(&a.0));
    match found.first() {
        Some((v, p)) if *v >= (1, MIN_MINOR, 0) => Ok(p.clone()),
        Some((v, p)) => Err(format!("ONNX Runtime {}.{}.{} at {} is older than 1.{MIN_MINOR}: {NEXT}", v.0, v.1, v.2, p.display())),
        None => Err(format!(
            "ONNX Runtime 1.{MIN_MINOR} or newer not found (looked in: {}): {NEXT}",
            dirs.iter().filter(|d| d.is_dir()).map(|d| d.display().to_string()).collect::<Vec<_>>().join(", ")
        )),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn version_from_name() {
        use std::path::Path;
        assert_eq!(super::version_of(Path::new("/x/libonnxruntime.so.1.31.0")), Some((1, 31, 0)));
        assert_eq!(super::version_of(Path::new("/x/libonnxruntime.so.1.28")), Some((1, 28, 0)));
        assert_eq!(super::version_of(Path::new("/nonexistent/libonnxruntime.so")), None);
    }
}
