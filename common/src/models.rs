//! 모델 폴더: $ONDEVICE_MODELS, 보드(dxrt) ~/models, 저장소 models/(작업 폴더 · 실행 파일 위 저장소), C:/ondevice/models
//! (WSL 은 /mnt/c/ondevice/models) 차례. 모델 파일은 [`find`] 로 이 차례대로 그 파일이 있는 첫 폴더에서 찾는다
//! (깊이 모델은 저장소 models/, 분할 · 사진 벡터는 C:/ondevice/models 처럼 나뉘어 있어도 된다).
//! 분할 · 사진 벡터 · 루프 클로저 신경망 · 깊이 모델이 모두 이 규칙으로 찾는다
use std::path::{Path, PathBuf};

/// 찾는 차례대로 있는 폴더들
pub fn dirs() -> Vec<PathBuf> {
    let mut c: Vec<PathBuf> = vec![];
    if let Some(d) = std::env::var_os("ONDEVICE_MODELS") {
        c.push(d.into());
    }
    if cfg!(feature = "dxrt") {
        if let Some(h) = std::env::var_os("HOME") {
            c.push(PathBuf::from(h).join("models"));
        }
    }
    c.push(PathBuf::from("models"));
    // 실행 파일 위 저장소(Cargo.toml 이 있는 가장 가까운 위 폴더)의 models/: 다른 폴더에서 띄워도 찾음. 그 저장소가 git worktree 면 본 저장소의 models/ 도
    if let Some(r) = std::env::current_exe().ok().and_then(|e| e.ancestors().skip(1).find(|p| p.join("Cargo.toml").is_file()).map(Path::to_path_buf)) {
        c.push(r.join("models"));
        c.extend(main_checkout(&r).map(|m| m.join("models")));
    }
    if let Some(r) = std::env::current_dir().ok().and_then(|d| d.ancestors().find(|p| p.join("Cargo.toml").is_file()).map(Path::to_path_buf)) {
        c.extend(main_checkout(&r).map(|m| m.join("models")));
    }
    c.push(PathBuf::from(if cfg!(windows) { "C:/ondevice/models" } else { "/mnt/c/ondevice/models" }));
    let mut out: Vec<PathBuf> = vec![];
    for d in c {
        if d.is_dir() && !out.iter().any(|o| same(o, &d)) {
            out.push(d);
        }
    }
    out
}

/// git worktree 뿌리면 그 본 저장소 뿌리: `.git` 파일의 `gitdir:` → 그 안 `commondir`(없으면 `../..`) → 그 부모(kin::main_checkout 과 같은 규칙)
pub fn main_checkout(root: &Path) -> Option<PathBuf> {
    let g = std::fs::read_to_string(root.join(".git")).ok()?;
    let gitdir = PathBuf::from(g.lines().find_map(|l| l.strip_prefix("gitdir:"))?.trim());
    let gitdir = if gitdir.is_absolute() { gitdir } else { root.join(gitdir) };
    let common = std::fs::read_to_string(gitdir.join("commondir")).map(|c| c.trim().to_string()).unwrap_or_else(|_| "../..".into());
    let common = gitdir.join(common);
    // canonicalize 는 Windows 에서 \\?\ 접두 경로를 내고, MuJoCo 는 그 경로의 메쉬를 못 연다: 접두를 뗀다
    let c = common.canonicalize().unwrap_or(common);
    let c = c.to_string_lossy().strip_prefix(r"\\?\").map(PathBuf::from).unwrap_or(c);
    let main = c.parent()?.to_path_buf();
    main.join("Cargo.toml").is_file().then_some(main)
}

fn same(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(x), Ok(y)) => x == y,
        _ => a == b,
    }
}

/// 첫 모델 폴더(없으면 작업 폴더의 models/)
pub fn dir() -> PathBuf {
    dirs().into_iter().next().unwrap_or_else(|| PathBuf::from("models"))
}

/// 모델 폴더 안 상대 경로 rel 이 있는 첫 폴더의 그 경로. 어디에도 없으면 첫 폴더 기준 경로(여는 곳에서 경로째 알림)
pub fn find(rel: impl AsRef<Path>) -> PathBuf {
    let rel = rel.as_ref();
    let ds = dirs();
    ds.iter().map(|d| d.join(rel)).find(|p| p.exists()).unwrap_or_else(|| ds.first().cloned().unwrap_or_else(|| PathBuf::from("models")).join(rel))
}

/// 꼭 있어야 할 모델 파일 rel 이 어느 모델 폴더에도 없을 때: 찾은 폴더들과 받는 명령을 한 줄로 알리고 끝낸다
pub fn missing(rel: &str) -> ! {
    let ds: Vec<String> = dirs().iter().map(|d| d.display().to_string()).collect();
    eprintln!("model file {rel} not found (looked in: {}); run `pam-arm models fetch` (docs/setup.md)", if ds.is_empty() { "no model folder".into() } else { ds.join(", ") });
    std::process::exit(2)
}

/// 모델 파일 경로 인자: 그대로 있으면 그것, 없고 `models/` 로 시작하면 [`find`] 로 모델 폴더들에서 찾음
pub fn resolve(path: &str) -> String {
    if Path::new(path).exists() {
        return path.into();
    }
    match path.strip_prefix("models/").or_else(|| path.strip_prefix("models\\")) {
        Some(rest) => find(rest).to_string_lossy().into_owned(),
        None => path.into(),
    }
}
