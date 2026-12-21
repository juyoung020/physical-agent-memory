//! HTTPS 받기: 통째 받기(이어 받기 · sha256 확인), 바이트 구간 읽기(Range), 크기 묻기.
//! Hugging Face 주소(huggingface.co)에만 사용자의 토큰을 붙인다: `HF_TOKEN` · `HUGGING_FACE_HUB_TOKEN`, 없으면 `hf auth login` 이 쓴 토큰 파일.
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use ureq::tls::{RootCerts, TlsConfig, TlsProvider};

pub struct Net {
    agent: ureq::Agent,
    token: Option<String>,
    /// 토큰을 거절당해 토큰 없이 다시 받은 것을 알렸음(한 번만)
    told: std::sync::atomic::AtomicBool,
}

/// 사용자의 Hugging Face 토큰(환경 변수 · `hf auth login` 토큰 파일). 저장소에는 두지 않는다
fn hf_token() -> Option<String> {
    for k in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        if let Ok(t) = std::env::var(k) {
            if !t.trim().is_empty() {
                return Some(t.trim().into());
            }
        }
    }
    let home = std::env::var_os("HF_HOME").map(PathBuf::from).or_else(|| {
        std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(|h| PathBuf::from(h).join(".cache").join("huggingface"))
    })?;
    std::fs::read_to_string(home.join("token")).ok().map(|t| t.trim().to_string()).filter(|t| !t.is_empty())
}

fn is_hf(url: &str) -> bool {
    url.starts_with("https://huggingface.co/")
}

/// 받은 바이트 수를 몇 초마다 한 줄에 덮어 쓴다
struct Progress {
    what: String,
    total: u64,
    t0: Instant,
    last: Instant,
}

impl Progress {
    fn new(what: &str, total: u64) -> Progress {
        Progress { what: what.into(), total, t0: Instant::now(), last: Instant::now() - Duration::from_secs(10) }
    }
    fn show(&mut self, done: u64, force: bool) {
        if !force && self.last.elapsed() < Duration::from_secs(2) {
            return;
        }
        self.last = Instant::now();
        let mb = done as f64 / 1e6;
        let rate = mb / self.t0.elapsed().as_secs_f64().max(1e-3);
        if self.total > 0 {
            eprint!("\r  {} {:.1}/{:.1} MB ({:.0} %, {:.1} MB/s)   ", self.what, mb, self.total as f64 / 1e6, 100.0 * done as f64 / self.total as f64, rate);
        } else {
            eprint!("\r  {} {:.1} MB ({:.1} MB/s)   ", self.what, mb, rate);
        }
        if force {
            eprintln!();
        }
    }
}

impl Net {
    pub fn new() -> Net {
        let cfg = ureq::Agent::config_builder()
            .tls_config(TlsConfig::builder().provider(TlsProvider::NativeTls).root_certs(RootCerts::PlatformVerifier).build())
            .user_agent("pam-arm-models")
            .http_status_as_error(false)
            .timeout_connect(Some(Duration::from_secs(30)))
            .timeout_per_read(Some(Duration::from_secs(120)))
            .build();
        Net { agent: ureq::Agent::new_with_config(cfg), token: hf_token(), told: Default::default() }
    }

    pub fn has_token(&self) -> bool {
        self.token.is_some()
    }

    /// 받기. Hugging Face 가 토큰을 거절하면(401 · 403: 만료 · 잘못된 토큰) 토큰 없이 한 번 더 묻는다(공개 파일은 그대로 받힘)
    fn get(&self, url: &str, range: Option<(u64, Option<u64>)>) -> Result<ureq::http::Response<ureq::Body>, String> {
        let with = is_hf(url) && self.token.is_some();
        match self.get_with(url, range, with) {
            Err((st, _)) if with && (st == 401 || st == 403) => match self.get_with(url, range, false) {
                Ok(r) => {
                    if !self.told.swap(true, std::sync::atomic::Ordering::Relaxed) {
                        eprintln!("  note: Hugging Face refused your token (HTTP {st}: expired or revoked?); public files are downloaded without it. Gated files (facebook/sam3) need a new read token: https://huggingface.co/settings/tokens");
                    }
                    Ok(r)
                }
                Err((st2, _)) if st2 == 401 || st2 == 403 => {
                    let repo = url.trim_start_matches("https://huggingface.co/").split("/resolve/").next().unwrap_or("");
                    Err(format!("{url}: HTTP {st} with your Hugging Face token and HTTP {st2} without it: make a new read token at https://huggingface.co/settings/tokens with the account that accepted the license at https://huggingface.co/{repo}, and set HF_TOKEN to it (docs/setup.md)"))
                }
                Err((_, e)) => Err(e),
            },
            r => r.map_err(|e| e.1),
        }
    }

    /// 한 번 묻기(토큰을 붙일지 with). 실패는 (HTTP 상태, 0 = 연결 실패, 알림)
    fn get_with(&self, url: &str, range: Option<(u64, Option<u64>)>, with: bool) -> Result<ureq::http::Response<ureq::Body>, (u16, String)> {
        let mut r = self.agent.get(url);
        if with {
            if let Some(t) = &self.token {
                r = r.header("Authorization", &format!("Bearer {t}"));
            }
        }
        if let Some((a, b)) = range {
            r = r.header("Range", &match b {
                Some(b) => format!("bytes={a}-{b}"),
                None => format!("bytes={a}-"),
            });
        }
        let resp = r.call().map_err(|e| (0, format!("{url}: {e}")))?;
        let st = resp.status().as_u16();
        if st == 401 || st == 403 {
            return Err((st, if is_hf(url) {
                let repo = url.trim_start_matches("https://huggingface.co/").split("/resolve/").next().unwrap_or("");
                if with {
                    format!("{url}: HTTP {st}: your Hugging Face token has no access; accept the license at https://huggingface.co/{repo} with the same account")
                } else {
                    format!("{url}: HTTP {st}: gated; accept the license at https://huggingface.co/{repo}, then set HF_TOKEN to a read token (docs/setup.md)")
                }
            } else {
                format!("{url}: HTTP {st}")
            }));
        }
        if !(200..300).contains(&st) {
            return Err((st, format!("{url}: HTTP {st}")));
        }
        Ok(resp)
    }

    /// 파일 크기(첫 바이트만 구간으로 받아 Content-Range 의 전체 길이, 없으면 Content-Length)
    pub fn size(&self, url: &str) -> Result<u64, String> {
        let resp = self.get(url, Some((0, Some(0))))?;
        let h = resp.headers();
        if let Some(cr) = h.get("content-range").and_then(|v| v.to_str().ok()) {
            if let Some(n) = cr.rsplit('/').next().and_then(|n| n.trim().parse().ok()) {
                return Ok(n);
            }
        }
        h.get("content-length").and_then(|v| v.to_str().ok()).and_then(|n| n.parse().ok()).ok_or(format!("{url}: no size in the answer"))
    }

    /// 바이트 [off, off + len) 를 구간 요청으로. 한 요청은 8 MB 까지, 서버가 구간을 무시하면(Google Drive 의 받기 한도) 조금 쉬고 두 번 더
    pub fn range(&self, url: &str, off: u64, len: u64) -> Result<Vec<u8>, String> {
        const PIECE: u64 = 8 << 20;
        if len > PIECE {
            let mut v = Vec::with_capacity(len as usize);
            let mut a = 0;
            while a < len {
                v.extend(self.range(url, off + a, PIECE.min(len - a))?);
                a += PIECE;
            }
            return Ok(v);
        }
        if len == 0 {
            return Ok(vec![]);
        }
        let mut tries = 0;
        let resp = loop {
            let resp = self.get(url, Some((off, Some(off + len - 1))))?;
            if resp.status().as_u16() == 206 {
                break resp;
            }
            tries += 1;
            if tries == 3 {
                return Err(format!("{url}: the server ignored the byte range (HTTP {})", resp.status().as_u16()));
            }
            std::thread::sleep(Duration::from_secs(5 * tries));
        };
        let mut v = Vec::with_capacity(len as usize);
        resp.into_body().into_with_config().limit(len + 1).reader().read_to_end(&mut v).map_err(|e| format!("{url}: {e}"))?;
        if v.len() as u64 != len {
            return Err(format!("{url}: asked {len} bytes at {off}, got {}", v.len()));
        }
        Ok(v)
    }

    /// 통째 받기: `<dest>.part` 에 받다가(끊기면 다음에 이어 받음) 크기 · sha256 이 맞으면 dest 로 옮긴다
    pub fn download(&self, url: &str, dest: &Path, size: u64, sha256: &str) -> Result<(), String> {
        if let Some(d) = dest.parent() {
            std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
        }
        let part = PathBuf::from(format!("{}.part", dest.display()));
        let mut have = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
        if size > 0 && have > size {
            have = 0;
        }
        let mut hash = hmac_sha256::Hash::new();
        if have > 0 {
            // 이어 받기: 받아 둔 앞부분을 해시에 먼저 넣는다
            let mut f = std::fs::File::open(&part).map_err(|e| format!("{}: {e}", part.display()))?;
            let mut buf = vec![0u8; 1 << 20];
            loop {
                let n = f.read(&mut buf).map_err(|e| e.to_string())?;
                if n == 0 {
                    break;
                }
                hash.update(&buf[..n]);
            }
        }
        let mut file = std::fs::OpenOptions::new().create(true).append(true).open(&part).map_err(|e| format!("{}: {e}", part.display()))?;
        if size == 0 || have < size {
            let resp = self.get(url, if have > 0 { Some((have, None)) } else { None })?;
            if have > 0 && resp.status().as_u16() != 206 {
                // 서버가 이어 받기를 안 받음: 처음부터
                drop(file);
                std::fs::remove_file(&part).ok();
                return self.download(url, dest, size, sha256);
            }
            let mut rd = resp.into_body().into_with_config().limit(u64::MAX).reader();
            let name = dest.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            let mut pg = Progress::new(&name, size);
            let mut buf = vec![0u8; 1 << 20];
            loop {
                let n = rd.read(&mut buf).map_err(|e| format!("{url}: {e} (run the command again to resume)"))?;
                if n == 0 {
                    break;
                }
                file.write_all(&buf[..n]).map_err(|e| format!("{}: {e}", part.display()))?;
                hash.update(&buf[..n]);
                have += n as u64;
                pg.show(have, false);
            }
            pg.show(have, true);
        }
        file.flush().map_err(|e| e.to_string())?;
        drop(file);
        if size > 0 && have != size {
            return Err(format!("{url}: got {have} bytes, expected {size} (run the command again to resume)"));
        }
        let got = hex(&hash.finalize());
        if !sha256.is_empty() && got != sha256 {
            std::fs::remove_file(&part).ok();
            return Err(format!("{}: sha256 {got} does not match {sha256}; the partial file was removed", dest.display()));
        }
        std::fs::rename(&part, dest).map_err(|e| format!("{} → {}: {e}", part.display(), dest.display()))
    }
}

pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// 파일의 sha256(16 진)
pub fn sha256_file(p: &Path) -> Result<String, String> {
    let mut f = std::fs::File::open(p).map_err(|e| format!("{}: {e}", p.display()))?;
    let mut h = hmac_sha256::Hash::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex(&h.finalize()))
}

/// 바이트 구간을 읽을 수 있는 원본: 내려받을 주소, 또는 이미 받아 둔 파일
pub enum Src<'a> {
    Url(&'a Net, String),
    File(PathBuf),
}

impl Src<'_> {
    pub fn name(&self) -> String {
        match self {
            Src::Url(_, u) => u.clone(),
            Src::File(p) => p.display().to_string(),
        }
    }
    pub fn len(&self) -> Result<u64, String> {
        match self {
            Src::Url(n, u) => n.size(u),
            Src::File(p) => std::fs::metadata(p).map(|m| m.len()).map_err(|e| format!("{}: {e}", p.display())),
        }
    }
    pub fn read_at(&self, off: u64, len: u64) -> Result<Vec<u8>, String> {
        match self {
            Src::Url(n, u) => n.range(u, off, len),
            Src::File(p) => {
                use std::io::{Seek, SeekFrom};
                let mut f = std::fs::File::open(p).map_err(|e| format!("{}: {e}", p.display()))?;
                f.seek(SeekFrom::Start(off)).map_err(|e| e.to_string())?;
                let mut v = vec![0u8; len as usize];
                f.read_exact(&mut v).map_err(|e| format!("{}: {e}", p.display()))?;
                Ok(v)
            }
        }
    }
    /// 여러 구간을 한꺼번에: 가까운 구간(사이 8 MB 미만)은 한 요청으로 묶어 읽고 나눈다
    pub fn read_many(&self, want: &[(u64, u64)]) -> Result<Vec<Vec<u8>>, String> {
        let mut ix: Vec<usize> = (0..want.len()).collect();
        ix.sort_by_key(|&i| want[i].0);
        let mut out: Vec<Vec<u8>> = vec![vec![]; want.len()];
        let mut i = 0;
        let total: u64 = want.iter().map(|w| w.1).sum();
        let mut pg = Progress::new("tensors", total);
        let mut done = 0u64;
        while i < ix.len() {
            let (start, mut end) = (want[ix[i]].0, want[ix[i]].0 + want[ix[i]].1);
            let mut j = i + 1;
            while j < ix.len() && want[ix[j]].0 < end + (8 << 20) && want[ix[j]].0 + want[ix[j]].1 - start < (256 << 20) {
                end = end.max(want[ix[j]].0 + want[ix[j]].1);
                j += 1;
            }
            let buf = self.read_at(start, end - start)?;
            for &k in &ix[i..j] {
                let a = (want[k].0 - start) as usize;
                out[k] = buf[a..a + want[k].1 as usize].to_vec();
                done += want[k].1;
            }
            pg.show(done, false);
            i = j;
        }
        pg.show(done, true);
        Ok(out)
    }
}
