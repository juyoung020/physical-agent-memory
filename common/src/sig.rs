//! 끝내기 신호(Ctrl-C, 리눅스 SIGINT · SIGTERM, 윈도우 콘솔 Ctrl-C · Ctrl-Break · 창 닫기)를 받아 원자 값 하나를 켠다.
//! [`on_stop`] 으로 단 함수가 감시 스레드에서 한 번 불린다(저장하고 끝내기). 두 번째 신호는 바로 끝낸다.
//! 셸 스크립트가 `&` 로 띄운 프로그램은 SIGINT 를 무시하도록 물려받는데, 여기서 다시 받도록 건다.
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
    pub fn install() {
        unsafe { SetConsoleCtrlHandler(Some(on_ctrl), 1) };
    }
    /// 같은 콘솔의 프로그램은 Ctrl-C 를 함께 받는다: 따로 보낼 것 없음
    pub fn interrupt(_pid: u32) {}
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

/// 자식 프로그램 pid 에 끝내기 신호(리눅스 SIGINT, 윈도우는 콘솔이 같이 보냄)
pub fn interrupt(pid: u32) {
    os::interrupt(pid);
}
