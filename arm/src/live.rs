//! `pam-arm live`: 실물 팔의 실시간 책상 지도를 한 명령으로.
//!
//! 이 실행 파일의 `--live --arm <주소> --depth cam --out -`(서보 · 카메라 서버를 읽기만) 표준 출력을 `ondevice` 의 표준 입력에
//! 바로 잇고(셸 파이프 없음: cmd · PowerShell · bash 어디서나 같음), ondevice 는 책상 값
//! (`--stream - --scene-vox 0.001 --floor-z −0.015 --min-depth 0.1 --max-depth 1.2 --serve <포트>`)으로 띄운다.
//! ondevice 의 출력(표준 출력 · 오류)은 화면에 그대로 내면서 `data/logs/live_ondevice_<unix ms>.log` 에도 적는다(누가 어떻게 띄워도
//! 남게, 가장 최근 KEEP_LOGS 개만 둔다).
//! 둘 중 하나가 끝나면 다른 쪽도 끝낸다. 끝내기 신호는 ondevice 에 넘겨 기억 폴더를 저장하게 한다. `--` 뒤 인자는 ondevice 에 그대로 붙인다.
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

pub const HELP: &str = "pam-arm live [--arm host:port] [--port 8092] [--bind <addr>] [--out <memory dir>] [--depth cam] [--calib <json>] [--undo-reset] [--shadow] [-- <ondevice options>]
  live desk map from the real arm: reads the servo server (default 127.0.0.1:7755) and the camera server (port + 1),
  builds the memory in data/memory/desk and serves the viewer on http://127.0.0.1:8092/ (docs/setup.md, step 5);
  --undo-reset: put back the memory from before the last Reset, then start (the current one is kept the same way; the last 5 stay);
  the map's output is also written to data/logs/live_ondevice_<unix ms>.log (the newest 20 kept);
  --shadow: also follow the arm in the physics of the map (off by default)";

/// 점 지도 칸(m): 책상 0.3 m 위 D435 의 화소 간격이 0.5 mm 라 2 mm 칸(시뮬 훑기 scan::VOX)은 본 것을 버린다. 점이 3 배쯤 늘고 결이 산다
const VOX: f64 = 0.001;

/// 남길 ondevice 로그 수
const KEEP_LOGS: usize = 20;
const LOG_DIR: &str = "data/logs";

/// 도는 동안만 있는 `<기억 폴더>.live`
struct LiveFile(PathBuf);
impl Drop for LiveFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// 새 로그 파일을 만들고 오래된 것(가장 최근 keep 개 밖)을 지운다
fn open_log(dir: &Path, unix_ms: u64, keep: usize) -> std::io::Result<(PathBuf, std::fs::File)> {
    std::fs::create_dir_all(dir)?;
    let path = dir.join(format!("live_ondevice_{unix_ms}.log"));
    let file = std::fs::File::create(&path)?;
    let mut old: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("live_ondevice_") && n.ends_with(".log")))
        .collect();
    // 이름의 시각(같은 자릿수) 순 = 만든 순
    old.sort_by_key(|p| (p.as_os_str().len(), p.clone()));
    let n = old.len().saturating_sub(keep);
    for p in &old[..n] {
        let _ = std::fs::remove_file(p);
    }
    Ok((path, file))
}

/// 읽은 것을 화면(to)과 로그 파일에 함께 적는 스레드
fn tee(mut from: impl Read + Send + 'static, mut to: impl Write + Send + 'static, log: std::sync::Arc<std::sync::Mutex<std::fs::File>>) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let mut buf = [0u8; 8192];
        while let Ok(n) = from.read(&mut buf) {
            if n == 0 {
                break;
            }
            let _ = to.write_all(&buf[..n]);
            let _ = to.flush();
            if let Ok(mut f) = log.lock() {
                let _ = f.write_all(&buf[..n]);
            }
        }
    })
}

pub struct Opt {
    pub arm: String,
    pub port: u16,
    /// --port 로 줌(쓰이면 오류). 안 줬으면 기본 포트가 쓰일 때 위로 빈 포트
    pub port_set: bool,
    pub bind: Option<String>,
    pub out: PathBuf,
    pub depth: String,
    pub calib: Option<String>,
    /// 마지막 리셋 앞의 기억을 되돌리고 시작
    pub undo_reset: bool,
    /// 그림자 물리를 켬(shadow.rs)
    pub shadow: bool,
    /// `--` 뒤: ondevice 에 더 붙일 인자
    pub extra: Vec<String>,
}

pub fn parse(v: &[String]) -> Result<Opt, String> {
    let (own, extra) = match v.iter().position(|x| x == "--") {
        Some(i) => (&v[1..i], v[i + 1..].to_vec()),
        None => (&v[1..], vec![]),
    };
    let mut o = Opt { arm: crate::source::REAL_ARM.into(), port: 8092, port_set: false, bind: None, out: PathBuf::from("data/memory/desk"), depth: "cam".into(), calib: None, undo_reset: false, shadow: false, extra };
    let mut i = 0;
    while i < own.len() {
        if own[i] == "--shadow" {
            o.shadow = true;
            i += 1;
            continue;
        }
        let val = || own.get(i + 1).cloned().ok_or_else(|| format!("{} needs a value\n{HELP}", own[i]));
        match own[i].as_str() {
            "--arm" => o.arm = val()?,
            "--port" => {
                o.port = val()?.parse().map_err(|_| format!("--port: a number\n{HELP}"))?;
                o.port_set = true;
            }
            "--bind" => o.bind = Some(val()?),
            "--out" => o.out = val()?.into(),
            "--depth" => o.depth = val()?,
            "--calib" => o.calib = Some(val()?),
            "--undo-reset" => {
                o.undo_reset = true;
                i += 1;
                continue;
            }
            "-h" | "--help" => return Err(HELP.into()),
            x => return Err(format!("unknown option {x}\n{HELP}")),
        }
        i += 2;
    }
    crate::source::ArmAddr::new(&o.arm)?;
    Ok(o)
}

/// ondevice 인자: 책상 값 + 기억 폴더 + 뷰어 + 덧붙인 인자
pub fn ondevice_args(o: &Opt, base_z: f64) -> Vec<String> {
    let serve = match &o.bind {
        Some(b) => format!("{} --bind {b}", o.port),
        None => o.port.to_string(),
    };
    let mut a: Vec<String> = ["--stream", "-", "--scene-vox", &VOX.to_string(), "--floor-z", &kin::DESK_Z.to_string(), "--min-depth", "0.1", "--max-depth", "1.2"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    a.extend(["--out".into(), o.out.to_string_lossy().into_owned(), "--serve".into(), serve]);
    // 뷰어의 팔도 보정한 받침 높이에
    if base_z != 0.0 {
        a.extend(["--arm-z".into(), base_z.to_string()]);
    }
    a.extend(o.extra.iter().cloned());
    a
}

pub fn run(v: &[String]) -> Result<(), String> {
    let mut o = parse(v)?;
    crate::models::require_default()?;
    let calib = o.calib.clone().map(PathBuf::from).unwrap_or_else(crate::calib::default_path);
    if !calib.is_file() {
        return Err(format!("calibration file missing: {}\nnext: {}", calib.display(), crate::calib::NEXT));
    }
    o.port = common::port::pick(o.bind.as_deref().unwrap_or("127.0.0.1"), o.port, o.port_set, &[]).map_err(|m| format!("viewer {m} (--port)"))?;
    // 다른 지도가 쓰는 폴더면 그 지도의 주소 파일(`.live`)을 덮기 전에 끝낸다
    if let Some(e) = common::memdir::user(&o.out) {
        return Err(format!("--out: {e}"));
    }
    let od_exe = crate::scan::ondevice_exe();
    if !od_exe.is_file() {
        return Err(format!("{} not found: build both programs with `cargo build --release -p pam-arm -p ondevice`", od_exe.display()));
    }
    if o.undo_reset {
        let from = common::memdir::undo_reset(&o.out)?;
        eprintln!("pam-arm live: {} is back in {}", from.display(), o.out.display());
    }
    if let Some(p) = o.out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(p).map_err(|e| format!("{}: {e}", p.display()))?;
    }
    let me = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut src = Command::new(&me);
    src.args(["--live", "--arm", &o.arm, "--depth", &o.depth, "--out", "-", "--calib"]).arg(&calib);
    if o.shadow {
        src.arg("--memory").arg(&o.out);
    }
    let mut src = src.stdout(Stdio::piped()).spawn().map_err(|e| format!("pam-arm --live: {e}"))?;
    let pipe = src.stdout.take().ok_or("pam-arm --live: no standard output")?;
    let base_z = {
        let mut r = kin::load(&kin::robot_xml())?;
        r.apply_calib(&calib)?;
        r.base_z
    };
    let args = ondevice_args(&o, base_z);
    let unix_ms = (crate::source::now() * 1e3) as u64;
    let (log_path, log) = open_log(Path::new(LOG_DIR), unix_ms, KEEP_LOGS).map_err(|e| format!("{LOG_DIR}: {e}"))?;
    let log = std::sync::Arc::new(std::sync::Mutex::new(log));
    let mut od = match Command::new(&od_exe).args(&args).stdin(Stdio::from(pipe)).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn() {
        Ok(c) => c,
        Err(e) => {
            let _ = src.kill();
            return Err(format!("{}: {e}", od_exe.display()));
        }
    };
    let _out = tee(od.stdout.take().ok_or("ondevice: no standard output")?, std::io::stdout(), log.clone());
    let _err = tee(od.stderr.take().ok_or("ondevice: no standard error")?, std::io::stderr(), log.clone());
    let host = o.bind.as_deref().unwrap_or("127.0.0.1");
    // 옮기기 도구가 디스크가 아니라 지금 지도를 읽게 뷰어 주소를 알림(act::Source). 끝나면 지움
    let near = if host == "0.0.0.0" { "127.0.0.1" } else { host };
    let live = LiveFile(crate::act::live_file(&o.out));
    let _ = std::fs::write(&live.0, serde_json::json!({"viewer": format!("{near}:{}", o.port), "pid": od.id()}).to_string());
    eprintln!("pam-arm live: arm {} · memory {} · viewer http://{host}:{}/ (Ctrl-C stops both)", o.arm, o.out.display(), o.port);
    eprintln!("pam-arm live: ondevice {}", args.join(" "));
    eprintln!("pam-arm live: log {}", log_path.display());
    if let Ok(mut f) = log.lock() {
        let _ = writeln!(f, "pam-arm live: unix_ms {unix_ms} · ondevice {}", args.join(" "));
    }
    // 둘 중 하나가 끝나면 다른 쪽도 끝냄. 끝내기 신호(Ctrl-C · SIGINT · SIGTERM)는 ondevice 에 넘겨 기억 폴더를 저장하게 하고 기다림
    common::sig::install();
    let mut stop_at: Option<std::time::Instant> = None;
    loop {
        if common::sig::stopped() && stop_at.is_none() {
            stop_at = Some(std::time::Instant::now());
            let _ = src.kill();
            common::sig::interrupt(od.id());
        }
        if stop_at.is_some_and(|t| t.elapsed().as_secs() > 60) {
            let _ = od.kill();
        }
        if let Some(st) = od.try_wait().map_err(|e| e.to_string())? {
            let _ = src.kill();
            let _ = src.wait();
            return if st.success() || stop_at.is_some() { Ok(()) } else { Err(format!("ondevice ended ({st})")) };
        }
        if let Some(st) = src.try_wait().map_err(|e| e.to_string())?.filter(|_| stop_at.is_none()) {
            // 입력이 끝나도 ondevice 는 뷰어를 띄운 채 남는다: 기억을 저장하고 끝내게 한 뒤 팔 쪽 오류를 알림
            common::sig::interrupt(od.id());
            let t = std::time::Instant::now();
            while t.elapsed().as_secs() < 60 && matches!(od.try_wait(), Ok(None)) {
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
            let _ = od.kill();
            let _ = od.wait();
            return Err(format!("pam-arm --live ended ({st}); check that `pam-arm servo` and `pam-arm camera` are running"));
        }
        std::thread::sleep(std::time::Duration::from_millis(200));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn v(s: &str) -> Vec<String> {
        s.split_whitespace().map(String::from).collect()
    }
    #[test]
    fn desk_defaults_and_passthrough() {
        let o = parse(&v("live")).unwrap();
        assert_eq!((o.arm.as_str(), o.port, o.depth.as_str()), ("127.0.0.1:7755", 8092, "cam"));
        let a = ondevice_args(&o, 0.0).join(" ");
        assert!(a.starts_with("--stream - --scene-vox 0.001 --floor-z -0.015 --min-depth 0.1 --max-depth 1.2 --out "), "{a}");
        assert!(a.ends_with("--serve 8092"), "{a}");
        let o = parse(&v("live --port 8095 --bind 0.0.0.0 -- --embed none")).unwrap();
        assert!(ondevice_args(&o, 0.0).join(" ").ends_with("--serve 8095 --bind 0.0.0.0 --embed none"));
        assert!(!o.shadow && parse(&v("live --shadow --port 8095")).unwrap().shadow);
        assert!(parse(&v("live --nope")).is_err());
        let o = parse(&v("live --undo-reset --port 8095")).unwrap();
        assert!(o.undo_reset && o.port == 8095);
    }
    #[test]
    fn logs_keep_the_newest() {
        let d = std::env::temp_dir().join(format!("pam_live_logs_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("other.txt"), "x").unwrap();
        for t in [1797000000001u64, 1797000000002, 1797000000003] {
            open_log(&d, t, 2).unwrap();
        }
        let mut names: Vec<String> = std::fs::read_dir(&d).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        names.sort();
        assert_eq!(names, ["live_ondevice_1797000000002.log", "live_ondevice_1797000000003.log", "other.txt"]);
        let _ = std::fs::remove_dir_all(&d);
    }
}
