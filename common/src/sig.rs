//! 끝내기 신호(Ctrl-C, 리눅스 SIGINT · SIGTERM, 윈도우 콘솔 Ctrl-C · Ctrl-Break · 창 닫기)를 받아 원자 값 하나를 켠다.
//! [`on_stop`] 으로 단 함수가 감시 스레드에서 한 번 불린다(저장하고 끝내기). 두 번째 신호는 바로 끝낸다.
//! 셸 스크립트가 `&` 로 띄운 프로그램은 SIGINT 를 무시하도록 물려받는데, 여기서 다시 받도록 건다.
//! 윈도우에서 다른 프로그램이 보내는 끝내기([`interrupt`])는 임시 폴더의 `pam_stop_<pid>_<생긴 시각>` 파일이다(콘솔 없이 띄운 자식도 받게,
//! 번호를 다시 받은 다른 프로세스와는 이름이 다름). 받은 쪽이 읽고 지운다.
use std::sync::atomic::{AtomicBool, Ordering};

static STOP: AtomicBool = AtomicBool::new(false);
static INSTALLED: AtomicBool = AtomicBool::new(false);

/// 신호를 받았나
pub fn stopped() -> bool {
    STOP.load(Ordering::Acquire)
}

#[cfg(unix)]
mod os {
    use std::ffi::c_int;
    unsafe extern "C" {
        fn signal(sig: c_int, handler: usize) -> usize;
        fn kill(pid: c_int, sig: c_int) -> c_int;
        fn _exit(code: c_int) -> !;
    }
    pub const SIGINT: c_int = 2;
    pub const SIGTERM: c_int = 15;
    extern "C" fn on_sig(_: c_int) {
        if super::STOP.swap(true, std::sync::atomic::Ordering::AcqRel) {
            unsafe { _exit(130) };
        }
    }
    pub fn install() {
        unsafe {
            signal(SIGINT, on_sig as extern "C" fn(c_int) as usize);
            signal(SIGTERM, on_sig as extern "C" fn(c_int) as usize);
        }
    }
    pub fn interrupt(pid: u32) {
        unsafe { kill(pid as c_int, SIGINT) };
    }
}

#[cfg(windows)]
mod os {
    unsafe extern "system" {
        fn SetConsoleCtrlHandler(handler: Option<unsafe extern "system" fn(u32) -> i32>, add: i32) -> i32;
    }
    /// CTRL_C · CTRL_BREAK · CLOSE: 처음은 받음(TRUE), 두 번째는 기본 처리(끝냄)
    unsafe extern "system" fn on_ctrl(kind: u32) -> i32 {
        if kind > 2 {
            return 0;
        }
        if super::STOP.swap(true, std::sync::atomic::Ordering::AcqRel) { 0 } else { 1 }
    }
    unsafe extern "system" {
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> isize;
        fn GetProcessTimes(h: isize, create: *mut u64, exit: *mut u64, kernel: *mut u64, user: *mut u64) -> i32;
        fn CloseHandle(h: isize) -> i32;
    }
    /// 프로세스가 생긴 시각(FILETIME): 같은 번호를 다시 받은 다른 프로세스와 가름. 못 읽으면 None
    fn started(pid: u32) -> Option<u64> {
        const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
        unsafe {
            let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if h == 0 {
                return None;
            }
            let (mut c, mut e, mut k, mut u) = (0u64, 0u64, 0u64, 0u64);
            let ok = GetProcessTimes(h, &mut c, &mut e, &mut k, &mut u) != 0;
            CloseHandle(h);
            ok.then_some(c)
        }
    }
    /// 다른 프로그램이 보낸 끝내기(콘솔 없이 띄운 자식은 Ctrl-C 를 못 받음): 임시 폴더의 `pam_stop_<pid>_<생긴 시각>` 파일
    fn stop_file(pid: u32) -> Option<std::path::PathBuf> {
        Some(std::env::temp_dir().join(format!("pam_stop_{pid}_{}", started(pid)?)))
    }
    pub fn install() {
        unsafe { SetConsoleCtrlHandler(Some(on_ctrl), 1) };
        // 끝내기 파일을 0.1 초마다 봄: 있으면 지우고 신호를 받은 것으로(끝날 때까지 계속 지워 남기지 않음. 끝난 프로세스에는 보내지 않는다: 생긴 시각을 못 읽음)
        let Some(f) = stop_file(std::process::id()) else { return };
        let _ = std::fs::remove_file(&f);
        let _ = std::thread::Builder::new().name("stop-file".into()).spawn(move || {
            loop {
                if f.exists() {
                    let _ = std::fs::remove_file(&f);
                    super::STOP.store(true, std::sync::atomic::Ordering::Release);
                }
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
        });
    }
    /// 자식에게 끝내기: 같은 콘솔이면 Ctrl-C 를 함께 받지만, 콘솔 없이 띄운 경우를 위해 끝내기 파일도 둔다
    pub fn interrupt(pid: u32) {
        if let Some(f) = stop_file(pid) {
            let _ = std::fs::write(f, b"");
        }
    }
}

/// 신호 받기를 건다(여러 번 불러도 한 번)
pub fn install() {
    if !INSTALLED.swap(true, Ordering::AcqRel) {
        os::install();
    }
}

/// 신호가 오면 f 를 한 번 부르는 감시 스레드를 띄운다
pub fn on_stop(f: impl FnOnce() + Send + 'static) {
    install();
    let _ = std::thread::Builder::new().name("stop".into()).spawn(move || {
        while !stopped() {
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        f();
    });
}

/// 자식 프로그램 pid 에 끝내기 신호(리눅스 SIGINT, 윈도우는 끝내기 파일: 그 프로그램이 [`install`] 했을 때)
pub fn interrupt(pid: u32) {
    os::interrupt(pid);
}

#[cfg(all(test, windows))]
mod tests {
    /// 끝내기 파일을 두면 신호를 받은 것으로 바뀜
    #[test]
    fn stop_file_sets_stopped() {
        super::install();
        assert!(!super::stopped());
        super::interrupt(std::process::id());
        let t = std::time::Instant::now();
        while !super::stopped() && t.elapsed().as_secs() < 3 {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(super::stopped());
    }
}
