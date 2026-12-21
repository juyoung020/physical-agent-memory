//! TCP 포트를 듣고 있는 다른 프로그램 찾기: 뷰어 포트가 이미 쓰이면 어느 프로그램인지 한 줄로 알린다.
//! 윈도우는 `netstat -ano` · `tasklist`, 리눅스는 /proc/net/tcp(6) 의 LISTEN 칸(주소 · inode) → /proc/<pid>/fd 의 socket:[inode].
//! 겹침은 우리가 들을 주소로만 본다: 다른 주소(예: `tailscale serve` 가 테일넷 주소:8092)만 쥔 것은 127.0.0.1:8092 를 막지 않는다.
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, ToSocketAddrs};

/// 들을 주소 bind 와 남이 듣는 주소 held 가 겹치나: 같은 주소, 또는 어느 한쪽이 모든 주소(0.0.0.0 · ::)
pub fn conflicts(bind: IpAddr, held: IpAddr) -> bool {
    let norm = |a: IpAddr| match a {
        IpAddr::V6(v) => v.to_ipv4_mapped().map_or(a, IpAddr::V4),
        _ => a,
    };
    let (b, h) = (norm(bind), norm(held));
    b.is_unspecified() || h.is_unspecified() || b == h
}

/// 주소 글(IP 또는 이름) → IP. 못 풀면 모든 주소(무엇과도 겹친다고 봄)
fn resolve(bind: &str) -> IpAddr {
    bind.parse::<IpAddr>().ok().or_else(|| (bind, 0).to_socket_addrs().ok()?.next().map(|s| s.ip())).unwrap_or(IpAddr::V4(Ipv4Addr::UNSPECIFIED))
}

/// bind:port 를 듣는 이 프로세스 밖의 프로그램(설명 한 줄). 겹치는 것이 없으면 None
pub fn holder(bind: &str, port: u16) -> Option<String> {
    let me = std::process::id();
    let b = resolve(bind);
    holders(port).into_iter().find(|(addr, pid, _)| *pid != Some(me) && conflicts(b, *addr)).map(|(addr, pid, what)| match pid {
        Some(p) => format!("PID {p} ({what}) on {addr}"),
        None => format!("{what} on {addr}"),
    })
}

/// bind:port 를 이미 다른 프로그램이 들으면 무엇을 할지 적은 한 줄
pub fn busy(bind: &str, port: u16) -> Option<String> {
    let h = holder(bind, port)?;
    let stop = if cfg!(windows) { "taskkill /PID <pid>" } else { "kill <pid>" };
    Some(format!("{bind}:{port} is already in use by {h}: stop it ({stop}) or pick another port"))
}

/// 기본 뷰어 포트(--port 를 안 줌)가 쓰이면 위로 비어 있는 포트를 골라 한 줄 알리고 그 포트를, --port 로 준 포트가 쓰이면 오류를 낸다
pub fn pick(bind: &str, port: u16, explicit: bool, skip: &[u16]) -> Result<u16, String> {
    next_free(port, explicit, |p| if skip.contains(&p) { Some("this run".into()) } else { holder(bind, p) }).map(|(p, note)| {
        if let Some(n) = note {
            eprintln!("{n}");
        }
        p
    }).map_err(|h| format!("{bind}:{port} is already in use by {h}: stop it ({}) or pick another port", if cfg!(windows) { "taskkill /PID <pid>" } else { "kill <pid>" }))
}

/// 고르기만(쓰임 확인은 held): (고른 포트, 알릴 줄) 또는 쓰는 프로그램 설명. 기본 포트에서 20 개 위까지 찾음
fn next_free(port: u16, explicit: bool, held: impl Fn(u16) -> Option<String>) -> Result<(u16, Option<String>), String> {
    let Some(h) = held(port) else { return Ok((port, None)) };
    if explicit {
        return Err(h);
    }
    (port.saturating_add(1)..=port.saturating_add(20)).find(|&p| held(p).is_none()).map(|p| (p, Some(format!("{port} in use by {h}, using {p}")))).ok_or(h)
}

/// "주소:포트" · "[v6]:포트" → (주소, 포트)
#[cfg_attr(not(windows), allow(dead_code))]
fn split_addr(s: &str) -> Option<(IpAddr, u16)> {
    let (a, p) = s.rsplit_once(':')?;
    Some((a.trim_start_matches('[').trim_end_matches(']').split('%').next()?.parse().ok()?, p.parse().ok()?))
}

#[cfg(windows)]
fn holders(port: u16) -> Vec<(IpAddr, Option<u32>, String)> {
    let Ok(o) = std::process::Command::new("netstat").args(["-ano", "-p", "TCP"]).output() else { return vec![] };
    let Ok(o6) = std::process::Command::new("netstat").args(["-ano", "-p", "TCPv6"]).output() else { return vec![] };
    let txt = String::from_utf8_lossy(&o.stdout).to_string() + &String::from_utf8_lossy(&o6.stdout);
    let mut v = vec![];
    for l in txt.lines() {
        let w: Vec<&str> = l.split_whitespace().collect();
        // TCP  0.0.0.0:8092  0.0.0.0:0  LISTENING  1234 (상태 글은 언어에 따라 다를 수 있어 원격 주소가 :0 인 줄로 본다)
        if w.len() == 5 && w[0] == "TCP" && w[2].ends_with(":0") {
            if let (Some((addr, p)), Ok(pid)) = (split_addr(w[1]), w[4].parse::<u32>()) {
                if p == port {
                    v.push((addr, Some(pid), image_name(pid).unwrap_or_else(|| "unknown program".into())));
                }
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

/// /proc/net/tcp(6) 의 16 진 주소(32 비트 낱말마다 이 장비 바이트 차례) → IP
#[cfg_attr(windows, allow(dead_code))]
fn proc_addr(hex: &str) -> Option<IpAddr> {
    let word = |i: usize| u32::from_str_radix(hex.get(i * 8..i * 8 + 8)?, 16).ok().map(u32::to_ne_bytes);
    match hex.len() {
        8 => Some(IpAddr::V4(Ipv4Addr::from(word(0)?))),
        32 => {
            let mut b = [0u8; 16];
            for i in 0..4 {
                b[i * 4..i * 4 + 4].copy_from_slice(&word(i)?);
            }
            Some(IpAddr::V6(Ipv6Addr::from(b)))
        }
        _ => None,
    }
}

#[cfg(unix)]
fn holders(port: u16) -> Vec<(IpAddr, Option<u32>, String)> {
    // (inode, 듣는 주소)
    let mut socks: Vec<(String, IpAddr)> = vec![];
    for f in ["/proc/net/tcp", "/proc/net/tcp6"] {
        let Ok(t) = std::fs::read_to_string(f) else { continue };
        for l in t.lines().skip(1) {
            let w: Vec<&str> = l.split_whitespace().collect();
            // local_address(16 진 주소:포트) · st 0A = LISTEN · inode 는 10 번째
            let Some((a, p)) = w.get(1).and_then(|x| x.split_once(':')) else { continue };
            if w.len() > 9 && w[3] == "0A" && u16::from_str_radix(p, 16).ok() == Some(port) {
                if let Some(addr) = proc_addr(a) {
                    socks.push((w[9].to_string(), addr));
                }
            }
        }
    }
    let mut v = vec![];
    let mut found = vec![false; socks.len()];
    for e in std::fs::read_dir("/proc").into_iter().flatten().flatten() {
        if socks.is_empty() {
            break;
        }
        let Some(pid) = e.file_name().to_str().and_then(|s| s.parse::<u32>().ok()) else { continue };
        for fd in std::fs::read_dir(e.path().join("fd")).into_iter().flatten().flatten() {
            let Ok(l) = std::fs::read_link(fd.path()) else { continue };
            let l = l.to_string_lossy().to_string();
            if let Some(k) = socks.iter().position(|(i, _)| l == format!("socket:[{i}]")) {
                let cmd = std::fs::read(e.path().join("cmdline")).map(|b| String::from_utf8_lossy(&b).replace('\0', " ").trim().to_string()).unwrap_or_default();
                v.push((socks[k].1, Some(pid), if cmd.is_empty() { "unknown program".into() } else { cmd }));
                found[k] = true;
            }
        }
    }
    // 다른 사용자의 프로그램(/proc/<pid>/fd 를 못 읽음)
    for (k, (_, addr)) in socks.iter().enumerate().filter(|(k, _)| !found[*k]) {
        let _ = k;
        v.push((*addr, None, format!("another user's program (see `ss -ltnp 'sport = :{port}'`)")));
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_a_listener_in_another_thread_but_not_itself() {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        // 이 프로세스가 듣는 포트는 다른 프로그램이 아님
        assert!(holder("127.0.0.1", port).is_none());
        assert!(holders(port).iter().any(|h| h.0 == IpAddr::V4(Ipv4Addr::LOCALHOST)), "the listener is seen with its address");
        drop(l);
        assert!(holders(port).is_empty());
    }

    #[test]
    fn default_port_moves_up_explicit_fails() {
        let held = |p: u16| (p == 8095 || p == 8096).then(|| format!("PID 1 (svchost.exe) on 0.0.0.0:{p}"));
        assert_eq!(next_free(8092, false, held).unwrap(), (8092, None));
        let (p, note) = next_free(8095, false, held).unwrap();
        assert_eq!(p, 8097);
        assert!(note.unwrap().starts_with("8095 in use by PID 1 (svchost.exe)"));
        assert!(next_free(8095, true, held).unwrap_err().contains("svchost"));
    }

    #[test]
    fn only_the_bound_address_conflicts() {
        let ip = |s: &str| s.parse::<IpAddr>().unwrap();
        // tailscale serve 가 테일넷 주소:8092 를 쥐어도 127.0.0.1:8092 는 비어 있음
        assert!(!conflicts(ip("127.0.0.1"), ip("100.101.102.103")));
        assert!(conflicts(ip("127.0.0.1"), ip("127.0.0.1")));
        assert!(conflicts(ip("127.0.0.1"), ip("0.0.0.0")) && conflicts(ip("127.0.0.1"), ip("::")));
        assert!(conflicts(ip("0.0.0.0"), ip("100.101.102.103")));
        assert!(conflicts(ip("127.0.0.1"), ip("::ffff:127.0.0.1")));
        assert!(!conflicts(ip("127.0.0.1"), ip("::1")));
    }

    #[test]
    fn reads_proc_and_netstat_addresses() {
        if cfg!(target_endian = "little") {
            assert_eq!(proc_addr("0100007F"), Some(IpAddr::V4(Ipv4Addr::LOCALHOST)));
            assert_eq!(proc_addr("00000000000000000000000001000000"), Some("::1".parse().unwrap()));
        }
        assert_eq!(split_addr("100.64.1.2:8092"), Some(("100.64.1.2".parse().unwrap(), 8092)));
        assert_eq!(split_addr("[::]:8092"), Some(("::".parse().unwrap(), 8092)));
    }
}
