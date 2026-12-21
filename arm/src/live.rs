//! `pam-arm live`: 실물 팔의 실시간 책상 지도를 한 명령으로.
//!
//! 이 실행 파일의 `--live --arm <주소> --depth cam --out -`(서보 · 카메라 서버를 읽기만) 표준 출력을 `ondevice` 의 표준 입력에
//! 바로 잇고(셸 파이프 없음: cmd · PowerShell · bash 어디서나 같음), ondevice 는 책상 값
//! (`--stream - --scene-vox 0.002 --floor-z −0.015 --min-depth 0.1 --max-depth 1.2 --serve <포트>`)으로 띄운다.
//! 둘 중 하나가 끝나면 다른 쪽도 끝낸다. 끝내기 신호는 ondevice 에 넘겨 기억 폴더를 저장하게 한다. `--` 뒤 인자는 ondevice 에 그대로 붙인다.
use std::path::PathBuf;
use std::process::{Command, Stdio};

pub const HELP: &str = "pam-arm live [--arm host:port] [--port 8092] [--bind <addr>] [--out <memory dir>] [--depth cam] [--calib <json>] [-- <ondevice options>]
  live desk map from the real arm: reads the servo server (default 127.0.0.1:7755) and the camera server (port + 1),
  builds the memory in data/memory/desk and serves the viewer on http://127.0.0.1:8092/ (docs/setup.md, step 5)";

pub struct Opt {
    pub arm: String,
    pub port: u16,
    /// --port 로 줌(쓰이면 오류). 안 줬으면 기본 포트가 쓰일 때 위로 빈 포트
    pub port_set: bool,
    pub bind: Option<String>,
    pub out: PathBuf,
    pub depth: String,
    pub calib: Option<String>,
    /// `--` 뒤: ondevice 에 더 붙일 인자
    pub extra: Vec<String>,
}

pub fn parse(v: &[String]) -> Result<Opt, String> {
    let (own, extra) = match v.iter().position(|x| x == "--") {
        Some(i) => (&v[1..i], v[i + 1..].to_vec()),
        None => (&v[1..], vec![]),
    };
    let mut o = Opt { arm: crate::source::REAL_ARM.into(), port: 8092, port_set: false, bind: None, out: PathBuf::from("data/memory/desk"), depth: "cam".into(), calib: None, extra };
    let mut i = 0;
    while i < own.len() {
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
            "-h" | "--help" => return Err(HELP.into()),
            x => return Err(format!("unknown option {x}\n{HELP}")),
        }
        i += 2;
    }
    crate::source::ArmAddr::new(&o.arm)?;
    Ok(o)
}

/// ondevice 인자: 책상 값 + 기억 폴더 + 뷰어 + 덧붙인 인자
pub fn ondevice_args(o: &Opt) -> Vec<String> {
    let serve = match &o.bind {
        Some(b) => format!("{} --bind {b}", o.port),
        None => o.port.to_string(),
    };
    let mut a: Vec<String> = ["--stream", "-", "--scene-vox", &crate::scan::VOX.to_string(), "--floor-z", &kin::DESK_Z.to_string(), "--min-depth", "0.1", "--max-depth", "1.2"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    a.extend(["--out".into(), o.out.to_string_lossy().into_owned(), "--serve".into(), serve]);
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
    let od_exe = crate::scan::ondevice_exe();
    if !od_exe.is_file() {
        return Err(format!("{} not found: build both programs with `cargo build --release -p pam-arm -p ondevice`", od_exe.display()));
    }
    if let Some(p) = o.out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(p).map_err(|e| format!("{}: {e}", p.display()))?;
    }
    let me = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut src = Command::new(&me);
    src.args(["--live", "--arm", &o.arm, "--depth", &o.depth, "--out", "-", "--calib"]).arg(&calib);
    let mut src = src.stdout(Stdio::piped()).spawn().map_err(|e| format!("pam-arm --live: {e}"))?;
    let pipe = src.stdout.take().ok_or("pam-arm --live: no standard output")?;
    let args = ondevice_args(&o);
    let mut od = match Command::new(&od_exe).args(&args).stdin(Stdio::from(pipe)).spawn() {
        Ok(c) => c,
        Err(e) => {
            let _ = src.kill();
            return Err(format!("{}: {e}", od_exe.display()));
        }
    };
    let host = o.bind.as_deref().unwrap_or("127.0.0.1");
    eprintln!("pam-arm live: arm {} · memory {} · viewer http://{host}:{}/ (Ctrl-C stops both)", o.arm, o.out.display(), o.port);
    eprintln!("pam-arm live: ondevice {}", args.join(" "));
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
            // 입력이 끝나도 ondevice 는 뷰어를 띄운 채 남는다: 팔 쪽 오류를 알리고 끝냄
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
        let a = ondevice_args(&o).join(" ");
        assert!(a.starts_with("--stream - --scene-vox 0.002 --floor-z -0.015 --min-depth 0.1 --max-depth 1.2 --out "), "{a}");
        assert!(a.ends_with("--serve 8092"), "{a}");
        let o = parse(&v("live --port 8095 --bind 0.0.0.0 -- --embed none")).unwrap();
        assert!(ondevice_args(&o).join(" ").ends_with("--serve 8095 --bind 0.0.0.0 --embed none"));
        assert!(parse(&v("live --nope")).is_err());
    }
}
