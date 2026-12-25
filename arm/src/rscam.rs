//! `pam-arm camera [--lib <realsense2 라이브러리>] [--check]`: 손목 D435 카메라 서버(127.0.0.1:7756). librealsense 2 의 C API 를 실행 때 불러 쓴다.
//! 라이브러리 찾는 차례: `--lib`, `$PAM_REALSENSE`, (윈도) RealSense SDK 2.0 설치 폴더의 bin/x64/realsense2.dll · 소스 빌드 C:/tools/librealsense,
//! (리눅스) ~/opt 의 소스 빌드 · /usr/local/lib · /usr/lib · ROS /opt/ros/*/lib, 그다음 PATH. 판(rs2_get_api_version)이 2.59 이상인 첫 것을 쓴다.
//! `--check`: 카메라 하나를 열어 이름 · 일련번호 · 펌웨어 · USB 종류와 한 장의 컬러 · 깊이 크기를 찍고 끝낸다(서버는 띄우지 않음).
//!
//! 컬러 · 깊이 640 × 480 초당 15 장(USB 2 에서도 되는 설정), 깊이는 librealsense 의 align 으로 컬러 화소에 맞춘다.
//! 요청 한 줄(`frame`)마다 요청 뒤에 찍힌 다음 장을 보낸다: 머리 한 줄 `{"bytes": JPEG 길이, "depth_bytes": 640·480·2, "t": 찍은 시각, "pos_at_frame": [틱 6]}`
//! + JPEG(품질 90) + 깊이(u16 mm, 0 = 모름). 찍은 시각 = [`captured`](드라이버의 촬영 시각, 없으면 내놓은 시각 − [`CAM_LAG_S`]), `pos_at_frame` 은 서보 서버(7755)에 그 시각을 물어
//! 받은 관절 틱이다. 한 장 보내고 연결을 닫는다.
//! 사진 서버([`Frames`])는 쌍둥이 팔(`pam-arm twin`, 시뮬 렌더)도 같이 쓴다.
use serde_json::{Value, json};
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

pub const W: usize = 640;
pub const H: usize = 480;
pub const FPS: c_int = 15;
const STREAM_DEPTH: c_int = 1;
const STREAM_COLOR: c_int = 2;
const FORMAT_Z16: c_int = 1;
const FORMAT_RGB8: c_int = 5;
/// librealsense 2.59 (RS2_API_VERSION)
const API_VERSION: c_int = 2 * 10000 + 59 * 100 + 2;

type Err = *mut c_void;
type P = *mut c_void;

/// 실행 때 읽은 librealsense 함수들
struct Rs {
    create_context: unsafe extern "C" fn(c_int, *mut Err) -> P,
    create_pipeline: unsafe extern "C" fn(P, *mut Err) -> P,
    create_config: unsafe extern "C" fn(*mut Err) -> P,
    config_enable_stream: unsafe extern "C" fn(P, c_int, c_int, c_int, c_int, c_int, c_int, *mut Err),
    pipeline_start_with_config: unsafe extern "C" fn(P, P, *mut Err) -> P,
    pipeline_wait_for_frames: unsafe extern "C" fn(P, c_uint, *mut Err) -> P,
    create_align: unsafe extern "C" fn(c_int, *mut Err) -> P,
    create_frame_queue: unsafe extern "C" fn(c_int, *mut Err) -> P,
    start_processing_queue: unsafe extern "C" fn(P, P, *mut Err),
    process_frame: unsafe extern "C" fn(P, P, *mut Err),
    wait_for_frame: unsafe extern "C" fn(P, c_uint, *mut Err) -> P,
    embedded_frames_count: unsafe extern "C" fn(P, *mut Err) -> c_int,
    extract_frame: unsafe extern "C" fn(P, c_int, *mut Err) -> P,
    get_frame_stream_profile: unsafe extern "C" fn(P, *mut Err) -> P,
    get_stream_profile_data: unsafe extern "C" fn(P, *mut c_int, *mut c_int, *mut c_int, *mut c_int, *mut c_int, *mut Err),
    get_frame_data: unsafe extern "C" fn(P, *mut Err) -> *const c_void,
    get_frame_width: unsafe extern "C" fn(P, *mut Err) -> c_int,
    get_frame_height: unsafe extern "C" fn(P, *mut Err) -> c_int,
    get_frame_stride_in_bytes: unsafe extern "C" fn(P, *mut Err) -> c_int,
    release_frame: unsafe extern "C" fn(P),
    get_frame_timestamp: unsafe extern "C" fn(P, *mut Err) -> f64,
    get_frame_timestamp_domain: unsafe extern "C" fn(P, *mut Err) -> c_int,
    query_devices: unsafe extern "C" fn(P, *mut Err) -> P,
    get_device_count: unsafe extern "C" fn(P, *mut Err) -> c_int,
    create_device: unsafe extern "C" fn(P, c_int, *mut Err) -> P,
    supports_device_info: unsafe extern "C" fn(P, c_int, *mut Err) -> c_int,
    get_device_info: unsafe extern "C" fn(P, c_int, *mut Err) -> *const c_char,
    pipeline_stop: unsafe extern "C" fn(P, *mut Err),
    delete_context: unsafe extern "C" fn(P),
    delete_pipeline: unsafe extern "C" fn(P),
    delete_config: unsafe extern "C" fn(P),
    delete_pipeline_profile: unsafe extern "C" fn(P),
    delete_processing_block: unsafe extern "C" fn(P),
    delete_frame_queue: unsafe extern "C" fn(P),
    get_error_message: unsafe extern "C" fn(Err) -> *const c_char,
    free_error: unsafe extern "C" fn(Err),
}

#[cfg(windows)]
mod dl {
    use std::ffi::c_void;
    unsafe extern "system" {
        fn LoadLibraryW(name: *const u16) -> *mut c_void;
        fn GetProcAddress(m: *mut c_void, name: *const u8) -> *mut c_void;
    }
    pub fn open(path: &str) -> *mut c_void {
        let w: Vec<u16> = path.encode_utf16().chain(Some(0)).collect();
        unsafe { LoadLibraryW(w.as_ptr()) }
    }
    pub fn sym(m: *mut c_void, name: &str) -> *mut c_void {
        let n: Vec<u8> = name.bytes().chain(Some(0)).collect();
        unsafe { GetProcAddress(m, n.as_ptr()) }
    }
}
#[cfg(not(windows))]
mod dl {
    use std::ffi::{c_char, c_int, c_void};
    unsafe extern "C" {
        fn dlopen(name: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(m: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    pub fn open(path: &str) -> *mut c_void {
        let n: Vec<u8> = path.bytes().chain(Some(0)).collect();
        unsafe { dlopen(n.as_ptr() as *const c_char, 2) }
    }
    pub fn sym(m: *mut c_void, name: &str) -> *mut c_void {
        let n: Vec<u8> = name.bytes().chain(Some(0)).collect();
        unsafe { dlsym(m, n.as_ptr() as *const c_char) }
    }
}

impl Rs {
    fn load(path: &str) -> Result<Rs, String> {
        let m = dl::open(path);
        if m.is_null() {
            return Err(format!("cannot load librealsense: {path} (install the RealSense SDK 2.0 v2.59, or pass --lib / set PAM_REALSENSE; docs/setup.md)"));
        }
        macro_rules! f {
            ($n:literal) => {{
                let p = dl::sym(m, $n);
                if p.is_null() {
                    return Err(format!("librealsense 에 {} 없음", $n));
                }
                unsafe { std::mem::transmute(p) }
            }};
        }
        Ok(Rs {
            create_context: f!("rs2_create_context"),
            create_pipeline: f!("rs2_create_pipeline"),
            create_config: f!("rs2_create_config"),
            config_enable_stream: f!("rs2_config_enable_stream"),
            pipeline_start_with_config: f!("rs2_pipeline_start_with_config"),
            pipeline_wait_for_frames: f!("rs2_pipeline_wait_for_frames"),
            create_align: f!("rs2_create_align"),
            create_frame_queue: f!("rs2_create_frame_queue"),
            start_processing_queue: f!("rs2_start_processing_queue"),
            process_frame: f!("rs2_process_frame"),
            wait_for_frame: f!("rs2_wait_for_frame"),
            embedded_frames_count: f!("rs2_embedded_frames_count"),
            extract_frame: f!("rs2_extract_frame"),
            get_frame_stream_profile: f!("rs2_get_frame_stream_profile"),
            get_stream_profile_data: f!("rs2_get_stream_profile_data"),
            get_frame_data: f!("rs2_get_frame_data"),
            get_frame_width: f!("rs2_get_frame_width"),
            get_frame_height: f!("rs2_get_frame_height"),
            get_frame_stride_in_bytes: f!("rs2_get_frame_stride_in_bytes"),
            release_frame: f!("rs2_release_frame"),
            get_frame_timestamp: f!("rs2_get_frame_timestamp"),
            get_frame_timestamp_domain: f!("rs2_get_frame_timestamp_domain"),
            query_devices: f!("rs2_query_devices"),
            get_device_count: f!("rs2_get_device_count"),
            create_device: f!("rs2_create_device"),
            supports_device_info: f!("rs2_supports_device_info"),
            get_device_info: f!("rs2_get_device_info"),
            pipeline_stop: f!("rs2_pipeline_stop"),
            delete_context: f!("rs2_delete_context"),
            delete_pipeline: f!("rs2_delete_pipeline"),
            delete_config: f!("rs2_delete_config"),
            delete_pipeline_profile: f!("rs2_delete_pipeline_profile"),
            delete_processing_block: f!("rs2_delete_processing_block"),
            delete_frame_queue: f!("rs2_delete_frame_queue"),
            get_error_message: f!("rs2_get_error_message"),
            free_error: f!("rs2_free_error"),
        })
    }
    /// 오류가 있으면 글로(그리고 풀어 줌)
    fn check(&self, e: Err, what: &str) -> Result<(), String> {
        if e.is_null() {
            return Ok(());
        }
        let m = unsafe { CStr::from_ptr((self.get_error_message)(e)) }.to_string_lossy().into_owned();
        unsafe { (self.free_error)(e) };
        match udev_hint(&m).filter(|_| cfg!(target_os = "linux")) {
            Some(h) => Err(format!("{what}: {m}; {h}")),
            None => Err(format!("{what}: {m}")),
        }
    }
}

/// 리눅스에서 udev 규칙 없이 D435 를 열 때 librealsense 가 내는 오류(장치 권한 없음)면 할 일
fn udev_hint(m: &str) -> Option<&'static str> {
    let l = m.to_ascii_lowercase();
    (l.contains("failed to set power state") || l.contains("permission denied")).then_some(
        "your user cannot open the D435: install the RealSense udev rules (`sudo ./scripts/setup_udev_rules.sh` in the librealsense source folder, \
         which writes /etc/udev/rules.d/99-realsense-libusb.rules), then unplug and replug the camera (docs/setup.md, section 5)",
    )
}

/// 사진 서버(카메라 쪽 프로토콜 한 곳): 실물 D435(`run`)와 쌍둥이 팔(`crate::twin`)이 같이 쓴다.
/// 사진은 publish 로 넣고, 요청마다 요청 뒤에 받은 다음 장을 보낸다(모듈 설명).
pub struct Frames {
    /// 마지막 사진: (찍은 시각 unix s, 받은 시각, JPEG, 깊이 mm)
    last: Mutex<Option<Shot>>,
    cv: Condvar,
    /// 찍은 시각의 관절 틱을 물을 서보 상태 주소
    state: String,
    /// 카메라가 끊긴 동안의 까닭: 사진 대신 이것을 답한다
    down: Mutex<Option<String>>,
}

/// 마지막 사진: (찍은 시각 unix s, 받은 시각, JPEG, 깊이 mm)
type Shot = (f64, f64, Arc<Vec<u8>>, Arc<Vec<u16>>, Option<Stamp>);

/// 드라이버가 단 장면 시각(s)과 그 시계(0 = 카메라 시계, 1 = 호스트 시계(받은 때), 2 = 호스트 시계로 옮긴 카메라 시계)
#[derive(Clone, Copy, Debug)]
pub struct Stamp {
    pub color: f64,
    pub depth: f64,
    pub domain: c_int,
}

/// 사진을 찍은 순간에서 이 서버가 그 장을 내놓기(JPEG 로 줄인 뒤)까지(s): 찍은 시각 = 내놓은 시각 − 이것. 쌍둥이 카메라도 이만큼 늦게 내놓는다.
/// 실측(2026-12-21, 손목 D435 USB 2 · 15 fps, 166 s 훑기 2582 장): 움직이는 장면의 깊이 점이 멈춘 장면 점과 가장 잘 겹치는 지연 0.12–0.14 s,
/// 관절마다(어깨 회전 · 팔꿈치 · 손목 굽힘 · 손목 돌림) + 방향 · − 방향 장면의 책상 높이가 같아지는 지연 0.12–0.14 s.
/// librealsense 의 사진 시각(윈도, UVC 메타데이터 없음)은 내놓는 순간 쪽 시각이라(그 시각으로 물은 관절값 = 내놓을 때의 관절값) 찍은 시각은 이 상수로 정한다.
/// 드라이버가 촬영 시각을 주는 PC 에서는 쓰지 않는다([`captured`])
pub const CAM_LAG_S: f64 = 0.13;

/// 드라이버 시각이 호스트 시계로 옮긴 카메라 시계(RS2_TIMESTAMP_DOMAIN_GLOBAL_TIME)
const GLOBAL_TIME: c_int = 2;

/// 찍은 시각: 드라이버가 카메라 시계를 호스트 시계로 옮겨 주면 그 시각 그대로, 아니면 내놓은 시각 − [`CAM_LAG_S`].
/// 실측(2026-12-22, 리눅스 · librealsense 2.59.2, 팔을 흔들며 멈춘 테이프를 본 257 장): 드라이버 시각의 관절로 놓으면 테이프 중심이
/// 1.3 mm 로 모여 멈춘 장(1.3 mm)과 같고, 내놓은 시각 − 0.13 s 로는 5.8 mm. 드라이버 시각은 내놓은 시각보다 77–82 ms 앞이었다
fn captured(hand: f64, s: Option<Stamp>) -> f64 {
    match s {
        Some(s) if s.domain == GLOBAL_TIME && (0.0..0.5).contains(&(hand - s.color)) => s.color,
        _ => hand - CAM_LAG_S,
    }
}

impl Frames {
    /// addr 에서 요청을 받기 시작한다. state = 서보 상태 주소(pos_at_frame)
    pub fn serve(addr: &str, state: &str) -> Result<Arc<Frames>, String> {
        let sh = Arc::new(Frames { last: Mutex::new(None), cv: Condvar::new(), state: state.into(), down: Mutex::new(None) });
        let s = sh.clone();
        crate::motion::listen(addr, move |c| s.h_frame(c))?;
        Ok(sh)
    }

    /// 새 사진: RGB8 W × H, 컬러에 맞춘 깊이(mm). JPEG(품질 90)으로 줄여 두고 기다리는 요청을 깨운다.
    /// t = 찍은 시각(쌍둥이: 그린 순간), None 이면 [`captured`]
    pub fn publish(&self, t: Option<f64>, rgb: &[u8], depth: Vec<u16>, stamp: Option<Stamp>) -> Result<(), String> {
        let mut jpg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpg, 90).encode(rgb, W as u32, H as u32, image::ExtendedColorType::Rgb8).map_err(|e| e.to_string())?;
        let now = crate::source::now();
        *self.last.lock().unwrap() = Some((t.unwrap_or_else(|| captured(now, stamp)), now, Arc::new(jpg), Arc::new(depth), stamp));
        self.cv.notify_all();
        Ok(())
    }

    /// 카메라가 끊김(까닭) · 다시 붙음(None). 기다리던 요청에도 바로 알린다
    fn set_down(&self, why: Option<&str>) {
        let _g = self.last.lock().unwrap();
        *self.down.lock().unwrap() = why.map(String::from);
        self.cv.notify_all();
    }

    /// 서보 서버에 시각 t 의 관절 틱을 묻는다
    fn pos_at(&self, t: f64) -> Value {
        let ask = || -> Option<Value> {
            let mut s = TcpStream::connect(&self.state).ok()?;
            s.set_read_timeout(Some(Duration::from_secs(1))).ok()?;
            writeln!(s, "{}", json!({"cmd": "state", "t": t})).ok()?;
            let mut l = String::new();
            BufReader::new(s).read_line(&mut l).ok()?;
            let v: Value = serde_json::from_str(&l).ok()?;
            // 서보가 답하지 않는 동안의 자세는 이 사진의 것이 아니다
            v["age"].as_f64().is_none_or(|s| s <= crate::source::OLD_S).then(|| v["pos"].clone())
        };
        ask().unwrap_or(Value::Null)
    }

    fn h_frame(&self, c: TcpStream) {
        let Ok(mut w) = c.try_clone() else { return };
        let mut l = String::new();
        if BufReader::new(c).read_line(&mut l).unwrap_or(0) == 0 {
            return;
        }
        // 요청 뒤에 받은 다음 장(가장 최근 장을 바로 주면 클라이언트가 같은 장을 되풀이해 받음)
        let t_req = crate::source::now();
        let mut g = self.last.lock().unwrap();
        while g.as_ref().is_none_or(|s| s.1 <= t_req) {
            if let Some(why) = self.down.lock().unwrap().clone() {
                let _ = writeln!(w, "{}", json!({"error": why}));
                return;
            }
            let (ng, to) = self.cv.wait_timeout(g, Duration::from_secs(2)).unwrap();
            g = ng;
            if to.timed_out() {
                return;
            }
        }
        let (t, hand, jpg, depth, stamp) = g.clone().unwrap();
        drop(g);
        let mut head = json!({"bytes": jpg.len(), "depth_bytes": depth.len() * 2, "t": t, "pos_at_frame": self.pos_at(t), "t_hand": hand});
        if let Some(s) = stamp {
            head["stamp"] = json!({"color": s.color, "depth": s.depth, "domain": s.domain});
        }
        let mut buf = format!("{head}\n").into_bytes();
        buf.extend_from_slice(&jpg);
        for d in depth.iter() {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        let _ = w.write_all(&buf);
        let _ = w.shutdown(std::net::Shutdown::Both);
    }
}

/// 라이브러리 판(rs2_get_api_version: 주 × 10000 + 부 × 100 + 고침). 못 읽으면 None
fn api_version(path: &str) -> Option<c_int> {
    let m = dl::open(path);
    if m.is_null() {
        return None;
    }
    let f = dl::sym(m, "rs2_get_api_version");
    if f.is_null() {
        return None;
    }
    let f: unsafe extern "C" fn(*mut Err) -> c_int = unsafe { std::mem::transmute(f) };
    let mut e: Err = std::ptr::null_mut();
    let v = unsafe { f(&mut e) };
    e.is_null().then_some(v)
}

fn ver(v: c_int) -> String {
    format!("{}.{}.{}", v / 10000, v / 100 % 100, v % 100)
}

/// 판이 맞음: 주 판이 같고 부 판이 API_VERSION 이상
fn compatible(v: c_int) -> bool {
    v / 10000 == API_VERSION / 10000 && v / 100 >= API_VERSION / 100
}

/// 설치 · 소스 빌드 자리들(있는 파일만). 리눅스: ~/opt 아래 소스 빌드(librealsense*/build*), /usr/local/lib, /usr/lib, ROS /opt/ros/*/lib
fn lib_candidates() -> Vec<String> {
    let mut c: Vec<std::path::PathBuf> = vec![];
    if cfg!(windows) {
        for p in [
            "C:/Program Files (x86)/Intel RealSense SDK 2.0/bin/x64/realsense2.dll",
            "C:/Program Files (x86)/RealSense SDK 2.0/bin/x64/realsense2.dll",
            "C:/Program Files/RealSense SDK 2.0/bin/x64/realsense2.dll",
            "C:/tools/librealsense/build/Release/realsense2.dll",
        ] {
            c.push(p.into());
        }
    } else {
        let mut dirs: Vec<std::path::PathBuf> = vec![];
        // 소스 빌드: ~/opt/<librealsense*>/{build*, build*/Release, lib, install/lib}
        if let Some(h) = std::env::var_os("HOME") {
            let opt = std::path::PathBuf::from(h).join("opt");
            for e in std::fs::read_dir(&opt).into_iter().flatten().flatten() {
                let d = e.path();
                if !d.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.contains("realsense")) {
                    continue;
                }
                dirs.extend([d.join("lib"), d.join("install/lib"), d.join("lib/x86_64-linux-gnu")]);
                for b in std::fs::read_dir(&d).into_iter().flatten().flatten() {
                    if b.file_name().to_str().is_some_and(|n| n.starts_with("build")) {
                        dirs.extend([b.path(), b.path().join("Release")]);
                    }
                }
            }
            dirs.push(opt.join("lib"));
        }
        dirs.extend(["/usr/local/lib", "/usr/local/lib/x86_64-linux-gnu", "/usr/lib", "/usr/lib/x86_64-linux-gnu", "/usr/lib/aarch64-linux-gnu"].map(std::path::PathBuf::from));
        let mut ros: Vec<_> = std::fs::read_dir("/opt/ros").into_iter().flatten().flatten().map(|e| e.path().join("lib")).collect();
        ros.sort();
        dirs.extend(ros);
        for d in dirs {
            let mut v: Vec<_> = std::fs::read_dir(&d).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n == "librealsense2.so" || n.starts_with("librealsense2.so."))).collect();
            v.sort();
            c.extend(v);
        }
    }
    let mut out: Vec<String> = vec![];
    for p in c.into_iter().filter(|p| p.is_file()) {
        let s = p.to_string_lossy().into_owned();
        if !out.contains(&s) {
            out.push(s);
        }
    }
    out
}

/// 쓸 librealsense: `--lib` · `$PAM_REALSENSE` 가 있으면 그것, 없으면 후보 중 판이 맞는 첫 것(없으면 PATH 의 이름).
/// 판이 맞는 것이 없고 낡은 것만 있으면 무엇을 할지 한 줄로
fn lib_path(v: &[String]) -> Result<String, String> {
    if let Some(p) = v.iter().position(|x| x == "--lib").and_then(|i| v.get(i + 1)).cloned().or_else(|| std::env::var("PAM_REALSENSE").ok()) {
        return Ok(p);
    }
    let cands = lib_candidates();
    let mut old: Vec<String> = vec![];
    for p in &cands {
        match api_version(p) {
            Some(x) if compatible(x) => return Ok(p.clone()),
            Some(x) => old.push(format!("{} at {p}", ver(x))),
            None => {}
        }
    }
    let name = if cfg!(windows) { "realsense2.dll" } else { "librealsense2.so" };
    match api_version(name) {
        Some(x) if compatible(x) => return Ok(name.into()),
        Some(x) => old.push(format!("{} on the library path", ver(x))),
        None => {}
    }
    let need = ver(API_VERSION);
    Err(if !old.is_empty() {
        format!(
            "librealsense {need} or a newer 2.x is needed, found only {}: {} (docs/setup.md, section 5), or pass --lib <library>",
            old.join(", "),
            if cfg!(windows) { "install the RealSense SDK 2.0 v2.59.2" } else { "build v2.59.2 from source with the V4L2 backend into ~/opt" }
        )
    } else {
        format!(
            "librealsense {need} not found (looked in: {}): {} (docs/setup.md, section 5), or pass --lib <library> / set PAM_REALSENSE",
            if cands.is_empty() { "the standard folders".into() } else { cands.join(", ") },
            if cfg!(windows) { "install the RealSense SDK 2.0 v2.59.2" } else { "build v2.59.2 from source with the V4L2 backend into ~/opt" }
        )
    })
}

/// 켠 카메라 하나. 놓으면 멈추고 다 돌려준다(다시 붙을 때마다 새로 만들므로 남기지 않게)
struct Cam<'a> {
    rs: &'a Rs,
    ctx: P,
    pipe: P,
    cfg: P,
    prof: P,
    align: P,
    queue: P,
}

impl Drop for Cam<'_> {
    fn drop(&mut self) {
        let mut e: Err = std::ptr::null_mut();
        let free = |p: P, f: unsafe extern "C" fn(P)| if !p.is_null() { unsafe { f(p) } };
        if !self.prof.is_null() {
            unsafe { (self.rs.pipeline_stop)(self.pipe, &mut e) };
            let _ = self.rs.check(e, "rs2_pipeline_stop"); // 이미 끊긴 카메라면 오류가 난다: 풀어 주기만
        }
        free(self.align, self.rs.delete_processing_block);
        free(self.queue, self.rs.delete_frame_queue);
        free(self.prof, self.rs.delete_pipeline_profile);
        free(self.cfg, self.rs.delete_config);
        free(self.pipe, self.rs.delete_pipeline);
        free(self.ctx, self.rs.delete_context);
    }
}

/// 카메라 시작: 컬러 · 깊이 W × H · FPS, 깊이를 컬러에 맞추는 처리 줄
fn start(rs: &Rs) -> Result<Cam<'_>, String> {
    let mut e: Err = std::ptr::null_mut();
    let no: P = std::ptr::null_mut();
    let mut c = Cam { rs, ctx: no, pipe: no, cfg: no, prof: no, align: no, queue: no };
    unsafe {
        c.ctx = (rs.create_context)(API_VERSION, &mut e);
        rs.check(e, "rs2_create_context")?;
        c.pipe = (rs.create_pipeline)(c.ctx, &mut e);
        rs.check(e, "rs2_create_pipeline")?;
        c.cfg = (rs.create_config)(&mut e);
        rs.check(e, "rs2_create_config")?;
        let (pipe, cfg) = (c.pipe, c.cfg);
        (rs.config_enable_stream)(cfg, STREAM_DEPTH, -1, W as c_int, H as c_int, FORMAT_Z16, FPS, &mut e);
        rs.check(e, "깊이 스트림")?;
        (rs.config_enable_stream)(cfg, STREAM_COLOR, -1, W as c_int, H as c_int, FORMAT_RGB8, FPS, &mut e);
        rs.check(e, "컬러 스트림")?;
        c.prof = (rs.pipeline_start_with_config)(pipe, cfg, &mut e);
        rs.check(e, "camera start (is the D435 plugged in and not used by another program?)")?;
        c.align = (rs.create_align)(STREAM_COLOR, &mut e);
        rs.check(e, "rs2_create_align")?;
        c.queue = (rs.create_frame_queue)(1, &mut e);
        rs.check(e, "rs2_create_frame_queue")?;
        (rs.start_processing_queue)(c.align, c.queue, &mut e);
        rs.check(e, "rs2_start_processing_queue")?;
        Ok(c)
    }
}

/// 끊긴 뒤 다시 붙기까지 쉬는 시간, 맞춘 사진이 이만큼 안 오면 끊긴 것으로 봄
const RETRY: Duration = Duration::from_secs(2);
const STALL: Duration = Duration::from_secs(5);

/// 사진을 끝없이 받아 got 에 넘긴다. 받기가 실패하면 카메라를 놓고 pause 마다 다시 켠다(붙을 때까지).
/// 끊김 · 다시 붙음은 status 로 알린다. got 의 오류만 끝낸다
fn keep<C, F>(first: C, open: impl Fn() -> Result<C, String>, mut grab: impl FnMut(&C) -> Result<Option<F>, String>, mut got: impl FnMut(F) -> Result<(), String>, status: impl Fn(Option<&str>), pause: Duration) -> Result<(), String> {
    let mut cam = Some(first);
    let mut last = std::time::Instant::now();
    let mut down = false;
    loop {
        let r = match &cam {
            Some(c) => grab(c).and_then(|f| if f.is_none() && last.elapsed() > STALL { Err(format!("no colour + depth pair for {} s", STALL.as_secs())) } else { Ok(f) }),
            None => open().map(|c| {
                cam = Some(c);
                last = std::time::Instant::now();
                None
            }),
        };
        match r {
            Ok(None) => {}
            Ok(Some(f)) => {
                last = std::time::Instant::now();
                if std::mem::take(&mut down) {
                    status(None);
                }
                got(f)?;
            }
            Err(e) => {
                cam = None;
                down = true;
                status(Some(&e));
                std::thread::sleep(pause);
            }
        }
    }
}

/// 맞춘 한 장: (컬러 RGB8, 깊이 mm). 둘 중 하나라도 없으면 None
fn grab(cam: &Cam) -> Result<Option<(Vec<u8>, Vec<u16>, Stamp)>, String> {
    let (rs, pipe, queue) = (cam.rs, cam.pipe, (cam.align, cam.queue));
    let mut e: Err = std::ptr::null_mut();
    unsafe {
        let fs = (rs.pipeline_wait_for_frames)(pipe, 5000, &mut e);
        rs.check(e, "사진 기다리기")?;
        (rs.process_frame)(queue.0, fs, &mut e);
        rs.check(e, "깊이 맞추기")?;
        let al = (rs.wait_for_frame)(queue.1, 5000, &mut e);
        rs.check(e, "맞춘 사진")?;
        let n = (rs.embedded_frames_count)(al, &mut e);
        let (mut rgb, mut depth) = (None, None);
        let mut stamp = Stamp { color: 0.0, depth: 0.0, domain: 0 };
        for i in 0..n {
            let f = (rs.extract_frame)(al, i, &mut e);
            if f.is_null() {
                continue;
            }
            let prof = (rs.get_frame_stream_profile)(f, &mut e);
            let (mut st, mut fm, mut ix, mut uid, mut fps) = (0, 0, 0, 0, 0);
            (rs.get_stream_profile_data)(prof, &mut st, &mut fm, &mut ix, &mut uid, &mut fps, &mut e);
            let (fw, fh, stride) = ((rs.get_frame_width)(f, &mut e) as usize, (rs.get_frame_height)(f, &mut e) as usize, (rs.get_frame_stride_in_bytes)(f, &mut e) as usize);
            let data = (rs.get_frame_data)(f, &mut e) as *const u8;
            let ts = (rs.get_frame_timestamp)(f, &mut e) / 1e3;
            if st == STREAM_COLOR {
                (stamp.color, stamp.domain) = (ts, (rs.get_frame_timestamp_domain)(f, &mut e));
            } else if st == STREAM_DEPTH {
                stamp.depth = ts;
            }
            if fw == W && fh == H && !data.is_null() {
                if st == STREAM_COLOR {
                    let mut v = Vec::with_capacity(W * H * 3);
                    for y in 0..H {
                        v.extend_from_slice(std::slice::from_raw_parts(data.add(y * stride), W * 3));
                    }
                    rgb = Some(v);
                } else if st == STREAM_DEPTH {
                    let mut v = Vec::with_capacity(W * H);
                    for y in 0..H {
                        let row = std::slice::from_raw_parts(data.add(y * stride), W * 2);
                        v.extend(row.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])));
                    }
                    depth = Some(v);
                }
            }
            (rs.release_frame)(f);
        }
        (rs.release_frame)(al);
        Ok(rgb.zip(depth).map(|(c, d)| (c, d, stamp)))
    }
}

/// `--check`: 장치 정보(이름 0 · 일련번호 1 · 펌웨어 2 · USB 종류 9)와 한 장의 크기
fn check(rs: &Rs, lib: &str) -> Result<(), String> {
    let mut e: Err = std::ptr::null_mut();
    println!("librealsense: {lib}");
    unsafe {
        let ctx = (rs.create_context)(API_VERSION, &mut e);
        rs.check(e, "rs2_create_context")?;
        let list = (rs.query_devices)(ctx, &mut e);
        rs.check(e, "rs2_query_devices")?;
        let n = (rs.get_device_count)(list, &mut e);
        rs.check(e, "rs2_get_device_count")?;
        if n < 1 {
            return Err("no RealSense camera found (USB cable, or another program has it open)".into());
        }
        let dev = (rs.create_device)(list, 0, &mut e);
        rs.check(e, "rs2_create_device")?;
        let info = |k: c_int| -> String {
            let mut e: Err = std::ptr::null_mut();
            if (rs.supports_device_info)(dev, k, &mut e) == 0 || !e.is_null() {
                return "?".into();
            }
            let p = (rs.get_device_info)(dev, k, &mut e);
            if p.is_null() || !e.is_null() { "?".into() } else { CStr::from_ptr(p).to_string_lossy().into_owned() }
        };
        let usb = info(9);
        println!("camera: {} · serial {} · firmware {} · USB {usb}", info(0), info(1), info(2));
    }
    let cam = start(rs)?;
    let mut got = None;
    for _ in 0..30 {
        if let Some(f) = grab(&cam)? {
            got = Some(f);
            break;
        }
    }
    drop(cam);
    let (rgb, depth, _) = got.ok_or("no aligned colour + depth frame in 30 tries")?;
    let valid = depth.iter().filter(|&&d| d > 0).count();
    println!("frame: colour {W}x{H} RGB8 ({} bytes), depth {W}x{H} Z16 aligned to colour ({:.0} % pixels with depth), {FPS} fps", rgb.len(), 100.0 * valid as f64 / depth.len() as f64);
    println!("ok: this is the supported setup (640x480 at 15 fps works on USB 2 and USB 3)");
    Ok(())
}

pub fn run(v: &[String]) -> Result<(), String> {
    let lib = lib_path(v)?;
    let rs = Rs::load(&lib)?;
    if v.iter().any(|x| x == "--check") {
        return check(&rs, &lib);
    }
    let cam = start(&rs)?;
    let a = crate::source::ArmAddr::new(crate::source::REAL_ARM)?;
    let frames = Frames::serve(&a.camera, &a.state)?;
    eprintln!("카메라 서버: D435 컬러 · 깊이 {W}×{H} {FPS} fps · {} · {lib}", a.camera);
    let mut told = false;
    let since = std::cell::Cell::new(None::<(std::time::Instant, u64)>);
    let status = |why: Option<&str>| match why {
        Some(e) => {
            let (t, n) = since.get().unwrap_or((std::time::Instant::now(), 0));
            since.set(Some((t, n + 1)));
            // 처음과 그 뒤 30 초마다만 적는다
            if n % 15 == 0 {
                eprintln!("camera lost for {:.0} s, trying again every {} s: {e}", t.elapsed().as_secs_f64(), RETRY.as_secs());
            }
            frames.set_down(Some(&format!("the camera is disconnected, the camera server is trying again: {e}")));
        }
        None => {
            frames.set_down(None);
            if let Some((t, _)) = since.take() {
                eprintln!("camera back after {:.0} s", t.elapsed().as_secs_f64());
            }
        }
    };
    keep(cam, || start(&rs), grab, |(rgb, depth, stamp)| {
        if !std::mem::replace(&mut told, true) {
            let now = crate::source::now();
            eprintln!("capture time: {}", if captured(now, Some(stamp)) == stamp.color { format!("from the driver (global time, {:.0} ms before hand-over)", (now - stamp.color) * 1e3) } else { format!("hand-over − {CAM_LAG_S} s (the driver gives no global time, domain {}); check it on this PC", stamp.domain) });
        }
        frames.publish(None, &rgb, depth, Some(stamp))
    }, status, RETRY)
}

#[cfg(test)]
mod udev_tests {
    /// 사진이 끊기면 카메라를 놓고 붙을 때까지 다시 켠다. 그동안 묻는 쪽은 까닭을 받는다
    #[test]
    fn the_server_reconnects_and_says_why_it_has_no_photo() {
        use super::{Frames, H, W, keep};
        use std::cell::RefCell;
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap().to_string();
        drop(l);
        let frames = Frames::serve(&addr, "127.0.0.1:1").unwrap();
        let log = RefCell::new(vec![]);
        // 켠 차례: 0 은 두 장 뒤 끊김, 1 · 2 는 못 켬, 3 은 한 장 뒤 끝(got 의 오류)
        let (opened, shots) = (std::cell::Cell::new(0), std::cell::Cell::new(0));
        let open = || {
            opened.set(opened.get() + 1);
            if opened.get() < 3 { Err("No device connected".to_string()) } else { Ok(opened.get()) }
        };
        let grab = |c: &i32| {
            shots.set(shots.get() + 1);
            if *c == 0 && shots.get() > 2 { Err("Frame didn't arrive".to_string()) } else { Ok(Some(*c)) }
        };
        let status = |w: Option<&str>| {
            frames.set_down(w);
            log.borrow_mut().push(w.map(String::from));
            if w == Some("No device connected") {
                let e = crate::source::grab_frame(&addr).unwrap_err().to_string();
                assert!(e.contains("No device connected"), "{e}");
            }
        };
        let end = keep(0, open, grab, |c| if c == 3 { Err("end".into()) } else { Ok(()) }, status, std::time::Duration::from_millis(1));
        assert_eq!(end, Err("end".into()));
        assert_eq!((opened.get(), shots.get()), (3, 4));
        let want = [Some("Frame didn't arrive"), Some("No device connected"), Some("No device connected"), None].map(|x| x.map(String::from));
        assert_eq!(*log.borrow(), want);
        // 다시 붙으면 사진이 나간다
        let done = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|s| {
            // 느린 PC 에서도 받을 때까지 내보낸다
            s.spawn(|| while !done.load(std::sync::atomic::Ordering::Relaxed) {
                frames.publish(None, &vec![90; W * H * 3], vec![300; W * H], None).unwrap();
                std::thread::sleep(std::time::Duration::from_millis(20));
            });
            let got = (0..5).find_map(|_| crate::source::grab_frame(&addr).ok()).map(|f| f.2.unwrap().len());
            done.store(true, std::sync::atomic::Ordering::Relaxed);
            assert_eq!(got, Some(W * H));
        });
    }

    /// 호스트 시계로 옮긴 촬영 시각만 그대로 쓰고, 다른 시계 · 말이 안 되는 차이는 상수로
    #[test]
    fn capture_time_comes_from_the_driver_when_it_can() {
        use super::{CAM_LAG_S, Stamp, captured};
        let s = |color: f64, domain| Some(Stamp { color, depth: color, domain });
        assert_eq!(captured(100.0, s(99.919, 2)), 99.919);
        for x in [s(99.919, 1), s(99.919, 0), s(101.0, 2), s(3.0, 2), None] {
            assert_eq!(captured(100.0, x), 100.0 - CAM_LAG_S, "{x:?}");
        }
    }

    #[test]
    fn names_the_udev_fix_for_permission_errors() {
        let h = super::udev_hint("xioctl(VIDIOC_S_FMT) failed, errno=13 Last Error: Permission denied").unwrap();
        assert!(h.contains("setup_udev_rules.sh") && h.contains("99-realsense-libusb.rules"));
        assert!(super::udev_hint("failed to set power state").is_some());
        assert!(super::udev_hint("No device connected").is_none());
    }
}
