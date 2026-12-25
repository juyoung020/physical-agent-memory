//! 기억 폴더의 자물쇠와 옆으로 옮겨 둔 판.
//! 자물쇠: 두 지도가 같은 폴더에 쓰면 서로의 물체 파일을 지운다.
//! 자물쇠는 폴더 옆 `<폴더>.lock` 에 거는 운영체제의 파일 잠금이라 쥔 프로세스가 죽으면(강제 종료도) 저절로 풀린다. 파일은 남아도 막지 않는다.
use std::fs::{File, OpenOptions, TryLockError};
use std::io::{Seek, Write};
use std::path::{Path, PathBuf};

/// 폴더 이름 뒤에 글을 붙인 옆 자리(`desk` → `desk.lock`)
fn beside(dir: &Path, tail: &str) -> Result<PathBuf, String> {
    let name = dir.file_name().ok_or_else(|| format!("{}: not a folder name", dir.display()))?;
    let mut name = name.to_os_string();
    name.push(tail);
    Ok(dir.with_file_name(name))
}

/// 자물쇠 파일: 다른 길(심볼릭 링크)로 적은 같은 폴더는 같은 파일
fn lock_file(dir: &Path) -> Result<PathBuf, String> {
    beside(&dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf()), ".lock")
}

/// 쥐고 있는 동안 그 폴더는 이 프로세스의 것
#[derive(Debug)]
pub struct Lock(#[allow(dead_code)] File);

fn in_use(dir: &Path, file: &Path) -> String {
    let who = std::fs::read_to_string(file).unwrap_or_default();
    let who = who.trim();
    format!("{} is in use by another map ({}): stop it, or give another --out", dir.display(), if who.is_empty() { "unknown process" } else { who })
}

/// 폴더를 이 프로세스의 것으로. 다른 프로세스가 쓰고 있으면 누구인지 적은 오류
pub fn lock(dir: &Path) -> Result<Lock, String> {
    let file = lock_file(dir)?;
    if let Some(p) = file.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(p).map_err(|e| format!("{}: {e}", p.display()))?;
    }
    let mut f = OpenOptions::new().create(true).truncate(false).read(true).write(true).open(&file).map_err(|e| format!("{}: {e}", file.display()))?;
    // [`user`] 가 살피느라 잠깐 쥔 것은 기다림
    for k in 0.. {
        match f.try_lock() {
            Ok(()) => break,
            Err(TryLockError::WouldBlock) if k < 10 => std::thread::sleep(std::time::Duration::from_millis(20)),
            Err(TryLockError::WouldBlock) => return Err(in_use(dir, &file)),
            // 잠금이 없는 파일 시스템: 못 막는다고 알리고 그대로
            Err(TryLockError::Error(e)) => {
                crate::info!("{}: this file system has no locks ({e}); do not run two maps on this folder", file.display());
                break;
            }
        }
    }
    let _ = f.set_len(0).and_then(|_| f.rewind()).and_then(|_| write!(f, "PID {}", std::process::id()));
    Ok(Lock(f))
}

/// 지금 그 폴더를 쓰는 지도가 있으면 설명 한 줄
pub fn user(dir: &Path) -> Option<String> {
    let file = lock_file(dir).ok()?;
    let f = File::open(&file).ok()?;
    matches!(f.try_lock_shared(), Err(TryLockError::WouldBlock)).then(|| in_use(dir, &file))
}

/// 리셋 앞의 기억 · 읽지 못한 기억을 옮겨 두는 이름과 남기는 수
pub const BEFORE_RESET: &str = "before_reset";
pub const UNREADABLE: &str = "unreadable";
pub const KEEP: usize = 5;

/// 옮겨 둔 폴더들 `<폴더>_<tag>_<유닉스 ms>`: (ms, 자리), 오래된 것부터
fn kept(dir: &Path, tag: &str) -> Result<Vec<(u64, PathBuf)>, String> {
    let head = beside(dir, &format!("_{tag}_"))?;
    let head = head.file_name().unwrap().to_string_lossy().into_owned();
    let parent = dir.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let mut v: Vec<(u64, PathBuf)> = std::fs::read_dir(parent)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| Some((e.file_name().to_str()?.strip_prefix(&head)?.parse().ok()?, dir.with_file_name(e.file_name()))))
        .collect();
    v.sort();
    Ok(v)
}

/// 폴더를 통째로 `<폴더>_<tag>_<유닉스 ms>` 로 옮겨 두고 그 자리를 돌려줌. 같은 tag 의 옛것은 새것 [`KEEP`] 개만 남긴다
pub fn set_aside(dir: &Path, tag: &str) -> Result<PathBuf, String> {
    let ms = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64);
    // 시계가 뒤로 가도 새로 옮긴 것이 늘 가장 새 번호
    let ms = kept(dir, tag)?.last().map_or(ms, |x| ms.max(x.0 + 1));
    let to = beside(dir, &format!("_{tag}_{ms}"))?;
    std::fs::rename(dir, &to).map_err(|e| format!("{} → {}: {e}", dir.display(), to.display()))?;
    let v = kept(dir, tag)?;
    for (_, old) in &v[..v.len().saturating_sub(KEEP)] {
        let _ = std::fs::remove_dir_all(old);
    }
    Ok(to)
}

/// 마지막 리셋을 되돌린다: 지금 폴더는 (리셋 앞의 것처럼) 옆으로 옮기고, 가장 새로 옮겨 둔 것을 제자리로. 두 번 하면 처음대로. 지도가 꺼져 있을 때만
pub fn undo_reset(dir: &Path) -> Result<PathBuf, String> {
    let _lock = lock(dir)?;
    let (_, from) = kept(dir, BEFORE_RESET)?.pop().ok_or_else(|| format!("{}: no memory kept from a reset", dir.display()))?;
    if dir.exists() {
        set_aside(dir, BEFORE_RESET)?;
    }
    std::fs::rename(&from, dir).map_err(|e| format!("{} → {}: {e}", from.display(), dir.display()))?;
    Ok(from)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("pam_memdir_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn one_map_per_folder() {
        let d = tmp("lock");
        let mem = d.join("desk");
        assert!(user(&mem).is_none());
        let a = lock(&mem).unwrap();
        let e = lock(&mem).unwrap_err();
        // 윈도우는 잠긴 파일을 다른 손잡이로 읽지 못한다: 막기는 하지만 누구인지는 모른다
        assert!((cfg!(windows) || e.contains(&format!("PID {}", std::process::id()))) && user(&mem).is_some(), "{e}");
        // 폴더가 생긴 뒤 다른 길로 적어도 같은 자물쇠, 다른 폴더는 따로
        std::fs::create_dir_all(&mem).unwrap();
        assert!(lock(&d.join("./desk/")).is_err());
        assert!(lock(&d.join("desk2")).is_ok());
        // 놓으면(프로세스가 끝난 것과 같음) 파일이 남아 있어도 막지 않음
        drop(a);
        assert!(d.join("desk.lock").exists() && user(&mem).is_none());
        lock(&mem).unwrap();
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_reset_can_be_undone_and_old_ones_go() {
        let d = tmp("aside");
        let mem = d.join("desk");
        let write = |s: &str| {
            std::fs::create_dir_all(&mem).unwrap();
            std::fs::write(mem.join("view.json"), s).unwrap();
        };
        let read = || std::fs::read_to_string(mem.join("view.json")).unwrap();
        assert!(undo_reset(&mem).is_err());
        // 이름이 비슷한 남의 폴더는 건드리지 않음
        for n in ["desk_before_reset_old", "desk_old_1225", "desk2_before_reset_1"] {
            std::fs::create_dir_all(d.join(n)).unwrap();
        }
        for i in 0..KEEP + 2 {
            write(&format!("m{i}"));
            set_aside(&mem, BEFORE_RESET).unwrap();
            assert!(!mem.exists());
        }
        assert_eq!(kept(&mem, BEFORE_RESET).unwrap().len(), KEEP);
        assert!(["desk_before_reset_old", "desk_old_1225", "desk2_before_reset_1"].iter().all(|n| d.join(n).exists()));
        write("after");
        undo_reset(&mem).unwrap();
        assert_eq!(read(), format!("m{}", KEEP + 1));
        undo_reset(&mem).unwrap();
        assert_eq!(read(), "after");
        let _held = lock(&mem).unwrap();
        assert!(undo_reset(&mem).is_err(), "도는 지도의 폴더는 바꾸지 않음");
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// 쥔 프로세스를 강제로 죽이면 풀린다
    #[cfg(target_os = "linux")]
    #[test]
    fn a_killed_owner_does_not_block() {
        let d = tmp("killed");
        let mem = d.join("desk");
        // -o: 자식(sleep)은 잠금을 나눠 쥐지 않음
        let mut c = std::process::Command::new("flock").arg("-o").arg(d.join("desk.lock")).args(["sleep", "20"]).spawn().unwrap();
        let t = std::time::Instant::now();
        while user(&mem).is_none() && t.elapsed().as_secs() < 5 {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(lock(&mem).is_err());
        c.kill().unwrap();
        c.wait().unwrap();
        let t = std::time::Instant::now();
        while lock(&mem).is_err() {
            assert!(t.elapsed().as_secs() < 5);
        }
        std::fs::remove_dir_all(&d).unwrap();
    }
}
