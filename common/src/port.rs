//! TCP 포트를 듣고 있는 다른 프로그램 찾기: 뷰어 포트가 이미 쓰이면 어느 프로그램인지 한 줄로 알린다.
//! 윈도우는 `netstat -ano` · `tasklist`, 리눅스는 /proc/net/tcp(6) 의 LISTEN 칸 inode → /proc/<pid>/fd 의 socket:[inode].

/// port 를 듣는 이 프로세스 밖의 프로그램(설명 한 줄). 아무도 안 들으면 None
pub fn holder(port: u16) -> Option<String> {
    let me = std::process::id();
    holders(port).into_iter().find(|(pid, _)| *pid != Some(me)).map(|(pid, what)| match pid {
        Some(p) => format!("PID {p} ({what})"),
        None => what,
    })
}

/// 같은 장비에서 포트를 이미 다른 프로그램이 들으면 무엇을 할지 적은 한 줄
pub fn busy(port: u16) -> Option<String> {
    let h = holder(port)?;
    let stop = if cfg!(windows) { "taskkill /PID <pid>" } else { "kill <pid>" };
    Some(format!("port {port} is already in use by {h}: stop it ({stop}) or pick another port"))
}

#[cfg(windows)]
fn holders(port: u16) -> Vec<(Option<u32>, String)> {
    let Ok(o) = std::process::Command::new("netstat").args(["-ano", "-p", "TCP"]).output() else { return vec![] };
    let txt = String::from_utf8_lossy(&o.stdout).to_string();
    let mut v = vec![];
    for l in txt.lines() {
        let w: Vec<&str> = l.split_whitespace().collect();
        // TCP  0.0.0.0:8092  0.0.0.0:0  LISTENING  1234 (상태 글은 언어에 따라 다를 수 있어 원격 주소가 :0 인 줄로 본다)
        if w.len() == 5 && w[0] == "TCP" && w[1].rsplit(':').next() == Some(&port.to_string()) && w[2].ends_with(":0") {
            if let Ok(pid) = w[4].parse::<u32>() {
                v.push((Some(pid), image_name(pid).unwrap_or_else(|| "unknown program".into())));
            }
        }
    }
    v
}

#[cfg(windows)]
fn image_name(pid: u32) -> Option<String> {
    let o = std::process::Command::new("tasklist").args(["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"]).output().ok()?;
    let t = String::from_utf8_lossy(&o.stdout).to_string();
    let name = t.lines().next()?.split(',').next()?.trim_matches('"').to_string();
    (!name.is_empty() && !name.starts_with("INFO")).then_some(name)
}

#[cfg(unix)]
fn holders(port: u16) -> Vec<(Option<u32>, String)> {
    let mut inodes: Vec<String> = vec![];
    for f in ["/proc/net/tcp", "/proc/net/tcp6"] {
        let Ok(t) = std::fs::read_to_string(f) else { continue };
        for l in t.lines().skip(1) {
            let w: Vec<&str> = l.split_whitespace().collect();
            // local_address(16 진 주소:포트) · st 0A = LISTEN · inode 는 10 번째
            if w.len() > 9 && w[3] == "0A" && w[1].rsplit(':').next().and_then(|p| u16::from_str_radix(p, 16).ok()) == Some(port) {
                inodes.push(w[9].to_string());
            }
        }
    }
    if inodes.is_empty() {
        return vec![];
    }
    let mut v = vec![];
    for e in std::fs::read_dir("/proc").into_iter().flatten().flatten() {
        let Some(pid) = e.file_name().to_str().and_then(|s| s.parse::<u32>().ok()) else { continue };
        for fd in std::fs::read_dir(e.path().join("fd")).into_iter().flatten().flatten() {
            let Ok(l) = std::fs::read_link(fd.path()) else { continue };
            let l = l.to_string_lossy().to_string();
            if inodes.iter().any(|i| l == format!("socket:[{i}]")) {
                let cmd = std::fs::read(e.path().join("cmdline")).map(|b| String::from_utf8_lossy(&b).replace('\0', " ").trim().to_string()).unwrap_or_default();
                v.push((Some(pid), if cmd.is_empty() { "unknown program".into() } else { cmd }));
                break;
            }
        }
    }
    if v.is_empty() {
        // 다른 사용자의 프로그램(/proc/<pid>/fd 를 못 읽음)
        v.push((None, format!("another user's program (see `ss -ltnp 'sport = :{port}'`)")));
    }
    v
}

#[cfg(test)]
mod tests {
    #[test]
    fn finds_a_listener_in_another_thread_but_not_itself() {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        // 이 프로세스가 듣는 포트는 다른 프로그램이 아님
        assert!(super::holder(port).is_none());
        drop(l);
        assert!(super::holders(port).is_empty());
    }
}
