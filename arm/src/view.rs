//! `pam-arm view <장면> [--pick <id>]`: 시뮬 장면을 뷰어에 바로 띄우는 한 명령.
//!
//! `ondevice` 를 팔 스트림 값(`--stream - --scene-vox 0.002 --no-drop --max-depth 1.2 --min-depth 0.1
//! --floor-z -0.015 --serve <포트>`)으로 띄우고, 이 실행 파일의 `--sim <장면>`(훑기) · `--sim <장면> --pick <id>`(집기) 스트림을
//! 차례로 그 표준 입력에 붓는다. 깊이 기본은 모델 깊이(`depth::DEFAULT`), `--depth gt` 면 정답 깊이.
//! 입력이 끝나도 뷰어는 떠 있다(Ctrl-C 로 끝냄). 로그는 `<기억 폴더>.log`.
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};

pub struct Opt {
    pub scene: PathBuf,
    pub pick: Option<String>,
    pub pick_at: Option<String>,
    pub depth: String,
    pub port: u16,
    pub out: PathBuf,
    pub robot: PathBuf,
}

pub fn parse(v: &[String], robot: PathBuf) -> Option<Opt> {
    let scene = PathBuf::from(v.get(1)?);
    let get = |k: &str| v.iter().position(|x| x == k).and_then(|i| v.get(i + 1)).cloned();
    let stem = scene.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or("sim".into());
    Some(Opt {
        pick: get("--pick"),
        pick_at: get("--pick-at"),
        depth: get("--depth").unwrap_or(crate::depth::DEFAULT.into()),
        port: match get("--port") {
            Some(p) => p.parse().ok()?,
            None => 8092,
        },
        out: get("--out").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("data/memory").join(format!("view_{stem}"))),
        robot: get("--robot").map(PathBuf::from).unwrap_or(robot),
        scene,
    })
}

/// 이 명령이 만든 기억 폴더라는 표시
const MADE: &str = ".pam_view";

/// 기억 폴더를 비운다. 지우는 것은 이 명령이 만든 것(표시가 있거나, 기본 자리 data/memory/view_* · drive_*)과 빈 폴더뿐:
/// `--out data/memory/desk` 나 `--out .` 이 실물 지도나 저장소를 지우지 않게
fn clear(out: &Path) -> Result<(), String> {
    if let Some(e) = common::memdir::user(out) {
        return Err(e);
    }
    let name = out.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let default = out.parent() == Some(Path::new("data/memory")) && (name.starts_with("view_") || name.starts_with("drive_"));
    let empty = std::fs::read_dir(out).map_or(!out.exists(), |mut d| d.next().is_none());
    if !(empty || default || out.join(MADE).is_file()) {
        return Err(format!("{} was not made by this command and would be erased: give a new --out", out.display()));
    }
    if out.exists() {
        std::fs::remove_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    }
    std::fs::create_dir_all(out).and_then(|_| std::fs::write(out.join(MADE), "")).map_err(|e| format!("{}: {e}", out.display()))
}

/// 뷰어(ondevice)를 팔 스트림 값으로 띄운다: (프로세스, 표준 입력, 로그 파일, 로그 경로). 기억 폴더 out 은 비우고 시작([`clear`])
pub fn viewer(port: u16, out: &Path) -> Result<(Child, ChildStdin, File, PathBuf), String> {
    if let Some(e) = common::port::busy("127.0.0.1", port) {
        return Err(e);
    }
    clear(out)?;
    let log_path = PathBuf::from(format!("{}.log", out.to_string_lossy()));
    let log = File::create(&log_path).map_err(|e| format!("{}: {e}", log_path.display()))?;
    let mut od = Command::new(crate::scan::ondevice_exe());
    // 시뮬 스트림은 보내는 쪽이 시뮬 시각에 맞춰 보낸다(받는 쪽이 따로 맞추면 두 시계가 어긋나 보내는 쪽이 막힘)
    od.args(["--stream", "-", "--scene-vox", &crate::scan::VOX.to_string(), "--no-drop", "--max-depth", "1.2", "--min-depth", "0.1"])
        .args(["--floor-z", &kin::DESK_Z.to_string(), "--out", &out.to_string_lossy(), "--serve", &port.to_string()]);
    let mut od = od
        .stdin(Stdio::piped())
        .stdout(log.try_clone().map_err(|e| e.to_string())?)
        .stderr(log.try_clone().map_err(|e| e.to_string())?)
        .spawn()
        .map_err(|e| format!("ondevice 실행 실패({}): {e}", crate::scan::ondevice_exe().display()))?;
    let sink = od.stdin.take().ok_or("ondevice 표준 입력 없음")?;
    Ok((od, sink, log, log_path))
}

/// 이 실행 파일의 `--sim <장면> --depth <깊이> --out -` 스트림(extra = `--pick <id>` 등)을 sink 로 붓는다
pub fn pour(scene: &Path, depth: &str, robot: &Path, extra: &[String], sink: &mut impl Write, log: &File) -> Result<(), String> {
    let me = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut c = Command::new(&me)
        .arg("--sim")
        .arg(scene)
        .args(["--depth", depth, "--out", "-", "--robot"])
        .arg(robot)
        .args(extra)
        .stdout(Stdio::piped())
        .stderr(log.try_clone().map_err(|e| e.to_string())?)
        .spawn()
        .map_err(|e| format!("pam-arm --sim 실행 실패: {e}"))?;
    let mut src = c.stdout.take().ok_or("--sim 표준 출력 없음")?;
    std::io::copy(&mut src, sink).map_err(|e| format!("스트림 → ondevice: {e}"))?;
    let st = c.wait().map_err(|e| e.to_string())?;
    if st.success() { Ok(()) } else { Err(format!("--sim 스트림이 실패({st})")) }
}

pub fn run(o: &Opt) -> Result<(), String> {
    crate::models::require_default()?;
    let (mut od, mut sink, log, log_path) = viewer(o.port, &o.out)?;
    eprintln!("뷰어: http://127.0.0.1:{}/  (기억 {} · 로그 {} · 깊이 {})", o.port, o.out.display(), log_path.display(), o.depth);
    // 훑기(지도 · 물체), 그다음 --pick 이면 집기
    let mut runs: Vec<(&str, Vec<String>)> = vec![("훑기", vec![])];
    if let Some(id) = &o.pick {
        let mut a = vec!["--pick".to_string(), id.clone()];
        if let Some(at) = &o.pick_at {
            a.extend(["--pick-at".to_string(), at.clone()]);
        }
        runs.push(("집기", a));
    }
    for (what, extra) in runs {
        eprintln!("{what} 스트림 보내는 중 …");
        if let Err(e) = pour(&o.scene, &o.depth, &o.robot, &extra, &mut sink, &log) {
            let _ = od.kill();
            return Err(format!("{what}: {e}, 로그 {}", log_path.display()));
        }
    }
    let _ = sink.flush();
    drop(sink);
    eprintln!("입력 끝: 뷰어 http://127.0.0.1:{}/ 는 떠 있음(Ctrl-C 로 끝냄)", o.port);
    let st = od.wait().map_err(|e| e.to_string())?;
    if st.success() { Ok(()) } else { Err(format!("ondevice 가 끝남({st}), 로그 {}", log_path.display())) }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_its_own_folder_is_erased() {
        let d = std::env::temp_dir().join(format!("pam_view_out_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let map = d.join("desk");
        std::fs::create_dir_all(&map).unwrap();
        std::fs::write(map.join("view.json"), "{}").unwrap();
        assert!(clear(&map).is_err());
        assert!(map.join("view.json").exists());
        // 새 폴더 · 빈 폴더 · 앞서 이 명령이 만든 폴더는 비운다
        let own = d.join("sim");
        clear(&own).unwrap();
        std::fs::write(own.join("view.json"), "{}").unwrap();
        clear(&own).unwrap();
        assert!(own.is_dir() && !own.join("view.json").exists());
        std::fs::create_dir_all(d.join("empty")).unwrap();
        clear(&d.join("empty")).unwrap();
        // 도는 지도의 폴더는 제 것이라도
        let _held = common::memdir::lock(&own).unwrap();
        assert!(clear(&own).is_err());
        std::fs::remove_dir_all(&d).unwrap();
    }
}
