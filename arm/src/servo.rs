//! `pam-arm servo <포트> [--log <파일>] [--acc <0-254>]`: 실물 SO-101 서보 서버(STS3215 6 개, 1 Mbps). 팔을 움직이는 명령은 이 서버 하나에서만 낸다.
//!
//! 상태(7755) · 동작(7757) 프로토콜과 키 실행 · 집게 실행기 · 충돌 정지 · 정착 · 토크 끔은 [`crate::motion`] 에 있다(쌍둥이 팔 `pam-arm twin` 과 같은 코드).
//! 이 파일은 서보 줄(직렬 Feetech SCS 꾸러미)만 맡는다.
use crate::motion;
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::time::{Duration, Instant};

/// 서보 주소(STS3215 표): 토크 켬, 목표 위치, 속도 상한, 토크 상한, 현재 위치(위치 · 속도 · 부하 6 바이트)
const ADDR_TORQUE: u8 = 40;
/// 가속(100 틱/s² 씩, 0 = 끝까지), 이어서 목표 위치 · 목표 시간 · 속도 상한(2 바이트씩)
const ADDR_ACC: u8 = 41;
const ADDR_GOAL: u8 = 42;
const ADDR_TORQUE_LIMIT: u8 = 48;
const ADDR_POS: u8 = 56;
const ADDR_LOCK: u8 = 55;
const ADDR_ACC_MAX: u8 = 85;
/// 가장 큰 가속(100 틱/s² 씩, 254 = 끝까지). 나올 때 값 50 은 관절을 5000 틱/s² 로 묶고, 바꾼 값은 41 을 쓴 뒤에야 적용된다(실물 2026-12-25). LeRobot 도 둘 다 254 로 쓴다
const ACC_MAX: u8 = 254;

/// 토크 끄기를 되읽어 확인하며 쓰는 횟수
const OFF_TRIES: u32 = 3;

/// 직렬 포트(1 Mbps 8N1, 읽기 제한 20 ms)
struct Port {
    f: std::fs::File,
    /// 답 하나를 기다리는 한계
    wait: Duration,
}
/// 실물 서보는 1 ms 안에 답한다
const WAIT: Duration = Duration::from_millis(30);

#[cfg(windows)]
mod win {
    use std::os::windows::io::AsRawHandle;
    #[repr(C)]
    #[derive(Default)]
    pub struct Dcb {
        pub len: u32,
        pub baud: u32,
        pub flags: u32,
        pub res: u16,
        pub xon_lim: u16,
        pub xoff_lim: u16,
        pub byte_size: u8,
        pub parity: u8,
        pub stop: u8,
        pub xon: i8,
        pub xoff: i8,
        pub err: i8,
        pub eof: i8,
        pub evt: i8,
        pub res1: u16,
    }
    #[repr(C)]
    pub struct Timeouts {
        pub interval: u32,
        pub total_mul: u32,
        pub total_const: u32,
        pub w_mul: u32,
        pub w_const: u32,
    }
    unsafe extern "system" {
        fn GetCommState(h: *mut core::ffi::c_void, d: *mut Dcb) -> i32;
        fn SetCommState(h: *mut core::ffi::c_void, d: *const Dcb) -> i32;
        fn BuildCommDCBA(s: *const u8, d: *mut Dcb) -> i32;
        fn SetCommTimeouts(h: *mut core::ffi::c_void, t: *const Timeouts) -> i32;
        fn PurgeComm(h: *mut core::ffi::c_void, f: u32) -> i32;
    }
    pub fn setup(f: &std::fs::File) -> Result<(), String> {
        let h = f.as_raw_handle();
        let mut d = Dcb { len: std::mem::size_of::<Dcb>() as u32, ..Default::default() };
        unsafe {
            if GetCommState(h, &mut d) == 0 || BuildCommDCBA(c"baud=1000000 parity=N data=8 stop=1".as_ptr() as *const u8, &mut d) == 0 || SetCommState(h, &d) == 0 {
                return Err("직렬 포트 설정 실패(SetCommState)".into());
            }
            let t = Timeouts { interval: 0, total_mul: 0, total_const: 20, w_mul: 0, w_const: 50 };
            if SetCommTimeouts(h, &t) == 0 {
                return Err("직렬 포트 시간 제한 설정 실패".into());
            }
        }
        Ok(())
    }
    /// 받기 버퍼 비우기
    pub fn purge(f: &std::fs::File) {
        unsafe {
            PurgeComm(f.as_raw_handle(), 0x0008);
        }
    }
}

impl Port {
    #[cfg(windows)]
    fn open(name: &str) -> Result<Port, String> {
        let path = if name.starts_with(r"\\.\") { name.to_string() } else { format!(r"\\.\{name}") };
        let f = std::fs::OpenOptions::new().read(true).write(true).open(&path).map_err(|e| format!("{name}: {e}"))?;
        win::setup(&f)?;
        Ok(Port { f, wait: WAIT })
    }
    #[cfg(not(windows))]
    fn open(name: &str) -> Result<Port, String> {
        // 리눅스: stty 로 1 Mbps raw 를 맞춘 뒤 연다(읽기 제한 VTIME 0.1 s)
        let ok = std::process::Command::new("stty").args(["-F", name, "1000000", "raw", "-echo", "min", "0", "time", "1"]).status().map_err(|e| format!("stty: {e}"))?;
        if !ok.success() {
            return Err(format!("{name}: stty 실패"));
        }
        let f = std::fs::OpenOptions::new().read(true).write(true).open(name).map_err(|e| format!("{name}: {e}"))?;
        Ok(Port { f, wait: WAIT })
    }
    /// 받기 버퍼 비우기: 늦게 온 답의 나머지가 남으면 그 뒤 모든 답이 밀려 읽힌다
    fn purge(&mut self) {
        #[cfg(windows)]
        win::purge(&self.f);
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            unsafe extern "C" {
                fn tcflush(fd: i32, queue: i32) -> i32;
            }
            // 0 = TCIFLUSH(받은 것)
            unsafe { tcflush(self.f.as_raw_fd(), 0) };
        }
    }
    fn read_n(&mut self, n: usize) -> Vec<u8> {
        let mut out = vec![0u8; n];
        let mut got = 0;
        let t0 = Instant::now();
        while got < n && t0.elapsed() < self.wait {
            match self.f.read(&mut out[got..]) {
                Ok(0) => {}
                Ok(k) => got += k,
                Err(_) => break,
            }
        }
        out.truncate(got);
        out
    }
}

/// 서보 줄(Feetech SCS 꾸러미: FF FF id 길이 명령 인자 체크섬)
struct Bus {
    p: Port,
    /// 마지막으로 읽은 집게 서보의 전압(V)
    volt: Option<f64>,
    /// 가속 레지스터(41)에 쓰는 값(`--acc`)
    acc: u8,
}

impl Bus {
    fn pkt(id: u8, inst: u8, params: &[u8]) -> Vec<u8> {
        let mut p = vec![0xFF, 0xFF, id, params.len() as u8 + 2, inst];
        p.extend_from_slice(params);
        let sum: u32 = p[2..].iter().map(|&x| x as u32).sum();
        p.push(!(sum as u8));
        p
    }
    fn read(&mut self, id: u8, addr: u8, n: u8) -> Option<Vec<u8>> {
        self.p.purge();
        self.p.f.write_all(&Self::pkt(id, 0x02, &[addr, n])).ok()?;
        Self::data(id, n, &self.p.read_n(6 + n as usize))
    }
    /// 답 꾸러미(FF FF id 길이 상태 값… 체크섬)의 값. 앞머리 · 길이 · 체크섬까지 맞아야 한다: 밀린 답을 관절값으로 읽지 않게
    fn data(id: u8, n: u8, r: &[u8]) -> Option<Vec<u8>> {
        let ok = r.len() == 6 + n as usize && r[..4] == [0xFF, 0xFF, id, n + 2] && r[2..].iter().fold(0u8, |a, x| a.wrapping_add(*x)) == 0xFF;
        ok.then(|| r[5..5 + n as usize].to_vec())
    }
    fn write(&mut self, id: u8, addr: u8, data: &[u8]) {
        self.p.purge();
        let mut a = vec![addr];
        a.extend_from_slice(data);
        let _ = self.p.f.write_all(&Self::pkt(id, 0x03, &a));
        let _ = self.p.read_n(6);
    }
}

impl motion::Bus for Bus {
    /// 여섯 서보의 위치 · 부하(0–1000)
    fn read_all(&mut self) -> Option<([u16; 6], [u16; 6])> {
        let (mut pos, mut load) = ([0u16; 6], [0u16; 6]);
        for id in 1..=6u8 {
            // 집게는 바로 뒤의 전압(62)까지: 쥐는 힘은 전압에 비례한다
            let r = self.read(id, ADDR_POS, if id == 6 { 7 } else { 6 })?;
            self.volt = r.get(6).map(|v| *v as f64 / 10.0).or(self.volt);
            pos[id as usize - 1] = r[0] as u16 | (r[1] as u16) << 8;
            load[id as usize - 1] = (r[4] as u16 | (r[5] as u16) << 8) & 0x3FF;
        }
        Some((pos, load))
    }
    /// 동기 쓰기 한 꾸러미로 여섯 목표
    fn sync_goal(&mut self, g: &[u16; 6]) {
        let mut a = vec![ADDR_GOAL, 2];
        for (i, &t) in g.iter().enumerate() {
            a.extend_from_slice(&[i as u8 + 1, (t & 0xFF) as u8, (t >> 8) as u8]);
        }
        let _ = self.p.f.write_all(&Self::pkt(0xFE, 0x83, &a));
    }
    fn enable(&mut self, at: &[u16; 6]) {
        for id in 1..=6u8 {
            // 가속은 전원이 꺼지면 0 으로 돌아가므로 목표와 함께 다시 쓴다(가속 · 목표 · 시간 0 · 속도 상한 없음)
            let t = at[id as usize - 1];
            self.write(id, ADDR_ACC, &[self.acc, (t & 0xFF) as u8, (t >> 8) as u8, 0, 0, 0, 0]);
            self.write(id, ADDR_TORQUE, &[1]);
        }
    }
    fn disable(&mut self) -> Vec<u8> {
        // 쓰기 꾸러미 하나가 깨지면 그 관절만 켜진 채 남는다: 되읽어 꺼진 것을 보고, 아니면 다시 쓴다
        (1..=6u8)
            .filter(|&id| {
                !(0..OFF_TRIES).any(|_| {
                    self.write(id, ADDR_TORQUE, &[0]);
                    self.read(id, ADDR_TORQUE, 1).is_some_and(|v| v[0] == 0)
                })
            })
            .collect()
    }
    fn grip_goal(&mut self) -> Result<Option<u16>, String> {
        // 토크 켬 · 가속 · 목표
        let r = (0..20).find_map(|_| self.read(6, ADDR_TORQUE, 4)).ok_or("집게 서보의 토크와 목표를 읽지 못함")?;
        Ok((r[0] == 1).then(|| r[2] as u16 | (r[3] as u16) << 8))
    }
    fn volt(&self) -> Option<f64> {
        self.volt
    }
    fn has_cable(&self) -> bool {
        true
    }
    fn grip_limit(&mut self, frac: f64) {
        let v = (1000.0 * frac) as u16;
        self.write(6, ADDR_TORQUE_LIMIT, &[(v & 0xFF) as u8, (v >> 8) as u8]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 상태 답 하나(값 앞뒤 꾸러미)
    fn answer(id: u8, v: &[u8]) -> Vec<u8> {
        Bus::pkt(id, 0, v)
    }

    #[test]
    fn a_shifted_answer_is_not_a_position() {
        let a = answer(3, &[0x10, 0x08, 0, 0, 0, 0]);
        assert_eq!(Bus::data(3, 6, &a).unwrap()[..2], [0x10, 0x08]);
        // 앞선 쓰기의 늦은 답(6 바이트) 뒤에 붙어 온 것: 번호 자리는 맞는다
        let late = [answer(3, &[]), a.clone()].concat();
        assert!(late[2] == 3 && Bus::data(3, 6, &late[..12]).is_none());
        let mut bad = a;
        bad[5] ^= 0x40;
        assert!(Bus::data(3, 6, &bad).is_none());
    }

    #[cfg(target_os = "linux")]
    unsafe extern "C" {
        fn openpty(m: *mut i32, s: *mut i32, name: *mut u8, t: *const u8, w: *const u8) -> i32;
        fn ttyname_r(fd: i32, name: *mut std::ffi::c_char, len: usize) -> i32;
    }
    /// 가짜 터미널: 서보 쪽 끝과, 다른 끝을 연 서보 줄. 바쁜 기계에서는 답하는 스레드가 늦게 깨므로 오래 기다린다
    #[cfg(target_os = "linux")]
    fn pty() -> (std::fs::File, Bus) {
        use std::os::fd::FromRawFd;
        let (mut m, mut s) = (0, 0);
        assert_eq!(unsafe { openpty(&mut m, &mut s, std::ptr::null_mut(), std::ptr::null(), std::ptr::null()) }, 0);
        // ttyname 은 이름을 한 자리에 두고 함께 써서, 나란히 도는 시험이 서로의 터미널을 열곤 했다
        let mut name = [0; 64];
        assert_eq!(unsafe { ttyname_r(s, name.as_mut_ptr(), name.len()) }, 0);
        let name = unsafe { std::ffi::CStr::from_ptr(name.as_ptr()) }.to_str().unwrap().to_string();
        assert!(std::process::Command::new("stty").args(["-F", &name, "raw", "-echo", "min", "0", "time", "1"]).status().unwrap().success());
        let f = std::fs::OpenOptions::new().read(true).write(true).open(&name).unwrap();
        (unsafe { std::fs::File::from_raw_fd(m) }, Bus { p: Port { f, wait: Duration::from_secs(10) }, volt: None, acc: 0 })
    }

    /// 가짜 서보에서 앞으로 잃을 토크 쓰기의 수를 두는 레지스터
    #[cfg(target_os = "linux")]
    const LOSE: usize = 90;
    /// 레지스터를 읽고 쓰는 가짜 서보 여섯. 토크가 켜진 관절은 목표에 바로 가 있고, 집게는 물체(block 틱)에 막힌다
    #[cfg(target_os = "linux")]
    type Regs = std::sync::Arc<std::sync::Mutex<[[u8; 96]; 7]>>;
    #[cfg(target_os = "linux")]
    fn servos(block: u16, torque: u8, jaw_goal: u16) -> (Regs, Bus) {
        let (mut m, bus) = pty();
        let mut r = [[0u8; 96]; 7];
        for id in 1..=6 {
            r[id][40] = torque;
            r[id][11..13].copy_from_slice(&4095u16.to_le_bytes());
            r[id][42..44].copy_from_slice(&(if id == 6 { jaw_goal } else { 2047 }).to_le_bytes());
            r[id][56..58].copy_from_slice(&2047u16.to_le_bytes());
        }
        r[6][56..58].copy_from_slice(&jaw_goal.max(block).to_le_bytes());
        let regs = Regs::new(std::sync::Mutex::new(r));
        let all = regs.clone();
        std::thread::spawn(move || loop {
            let mut h = [0u8; 4];
            if m.read_exact(&mut h).is_err() {
                return;
            }
            let mut b = vec![0u8; h[3] as usize];
            m.read_exact(&mut b).unwrap();
            let mut r = all.lock().unwrap();
            let (id, a) = (h[2] as usize, b[1] as usize);
            match b[0] {
                2 => { let v = r[id][a..a + b[2] as usize].to_vec(); m.write_all(&answer(id as u8, &v)).unwrap() }
                3 if a == 40 && r[id][LOSE] > 0 => { r[id][LOSE] -= 1; m.write_all(&answer(id as u8, &[])).unwrap() }
                3 => { r[id][a..a + b.len() - 3].copy_from_slice(&b[2..b.len() - 1]); m.write_all(&answer(id as u8, &[])).unwrap() }
                _ => b[3..b.len() - 1].chunks(b[2] as usize + 1).for_each(|c| r[c[0] as usize][a..a + c.len() - 1].copy_from_slice(&c[1..])),
            }
            for (id, s) in r.iter_mut().enumerate().filter(|(_, s)| s[40] == 1) {
                let g = u16::from_le_bytes([s[42], s[43]]).max(if id == 6 { block } else { 0 });
                s[56..58].copy_from_slice(&g.to_le_bytes());
            }
        });
        (regs, bus)
    }
    #[cfg(target_os = "linux")]
    fn server(bus: Bus, name: &str) -> std::sync::Arc<motion::Arm<Bus>> {
        let log = std::env::temp_dir().join(format!("pam_servo_{}_{name}.log", std::process::id()));
        let arm = motion::Arm::new(bus, std::fs::File::create(log).unwrap());
        arm.read().unwrap();
        arm
    }

    /// 물체를 든 팔 옆에서 서버를 다시 켜면 쥠을 이어받아, 다음 동작 내내 조이고 있다. 토크가 꺼졌거나 막힌 데가 없으면 빈손이다
    #[cfg(target_os = "linux")]
    #[test]
    fn a_restarted_server_knows_what_it_holds() {
        for (name, block, torque, goal, held) in [("held", 1600, 1, 1539, true), ("thin", 1362, 1, 1333, true), ("off", 1600, 0, 1539, false), ("open", 0, 1, 1900, false), ("empty", 1343, 1, 1230, false)] {
            let (regs, bus) = servos(block, torque, goal);
            let arm = server(bus, name);
            assert!(!arm.holds());
            assert_eq!((arm.adopt(), arm.holds()), (Ok(held), held), "{name}");
            if held {
                let r = arm.run_keys(&[(0.2, [2147.0, 2047.0, 2047.0, 2047.0, 2047.0, 1333.0])], motion::End { torque_off: false, settle: true, until_hold: false });
                let g = regs.lock().unwrap()[6];
                // 답이 0.5 초 늦은 바쁜 기계에서는 동작이 전원 탓으로 끝날 수 있다. 그래도 놓지 않는다
                assert!(arm.holds() && u16::from_le_bytes([g[42], g[43]]) < block - 20 && u16::from_le_bytes([g[48], g[49]]) == 700, "{name} {r}");
            }
        }
    }

    /// 토크 끄는 꾸러미가 한두 번 깨져도 여섯 다 꺼지고, 끝내 안 꺼지면 됨이라고 하지 않는다
    #[cfg(target_os = "linux")]
    #[test]
    fn torque_off_is_read_back() {
        for (lose, off) in [(0, true), (2, true), (200, false)] {
            let (regs, bus) = servos(0, 1, 1900);
            regs.lock().unwrap()[3][LOSE] = lose;
            let left = motion::Bus::disable(&mut { bus });
            let on: Vec<u8> = (1..=6).filter(|&id| regs.lock().unwrap()[id as usize][40] == 1).collect();
            assert!(left == on && left.is_empty() == off, "{lose} {left:?} {on:?}");
        }
        let (regs, bus) = servos(0, 1, 1900);
        let arm = server(bus, "off");
        regs.lock().unwrap()[3][LOSE] = 200;
        let r = arm.run_keys(&[(0.2, [2047.0, 2047.0, 2047.0, 2047.0, 2047.0, 1900.0])], motion::End { torque_off: true, settle: true, until_hold: false });
        assert!(r["ok"] == false && r["why"].as_str().unwrap().contains("servo [3]"), "{r}");
    }

    /// 집게 서보가 답하지 않으면 빈손이라고 하지 않는다
    #[cfg(target_os = "linux")]
    #[test]
    fn a_silent_gripper_is_not_an_empty_one() {
        let (regs, bus) = servos(1600, 1, 1539);
        let arm = server(bus, "silent");
        arm.bus().p.wait = Duration::from_millis(1);
        // 가짜 서보는 레지스터를 잡고 있는 동안 답하지 못한다
        let hold = regs.lock().unwrap();
        assert!(arm.adopt().is_err() && !arm.holds());
        drop(hold);
    }

    /// `--acc` 는 여섯 서보의 레지스터 41 에 가고 기록 첫 줄에 읽힌다. 전원이 꺼졌다 돌아온 뒤에도 다시 쓴다. 주지 않으면 254
    #[cfg(target_os = "linux")]
    #[test]
    fn acc_reaches_the_servos() {
        let args = |s: &str| s.split(' ').map(String::from).collect::<Vec<_>>();
        assert_eq!((acc_of(&args("servo X")), acc_of(&args("servo X --acc 100"))), (Ok(254), Ok(100)));
        assert!(["servo X --acc", "servo X --acc 255", "servo X --acc fast"].iter().all(|a| acc_of(&args(a)).is_err()));
        let (regs, mut bus) = servos(0, 0, 1900);
        bus.acc = 200;
        let said = start(&mut bus);
        assert!(said.len() == 6 && said.iter().all(|s| s["acc"] == 200 && s["acc_max"] == 254 && s["pos_max"] == 4095), "{said:?}");
        (1..=6).for_each(|id| regs.lock().unwrap()[id][41] = 0);
        motion::Bus::enable(&mut bus, &[2100, 2047, 2047, 2047, 2047, 1900]);
        let r = *regs.lock().unwrap();
        assert!((1..=6).all(|id| r[id][40] == 1 && r[id][41] == 200) && u16::from_le_bytes([r[1][42], r[1][43]]) == 2100);
        bus.acc = 0;
        assert!(start(&mut bus).iter().all(|s| s["acc"] == 0));
    }

    /// 늦은 답의 나머지가 버퍼에 있어도 다음 읽기는 제 답을 받는다(가짜 터미널)
    #[cfg(target_os = "linux")]
    #[test]
    fn a_late_answer_does_not_shift_the_next_ones() {
        let (mut servo, mut bus) = pty();
        servo.write_all(&answer(1, &[])).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        let t = std::thread::spawn(move || {
            for id in 1..=3u8 {
                let mut q = [0; 8];
                servo.read_exact(&mut q).unwrap();
                servo.write_all(&answer(id, &[id, 8, 0, 0, 0, 0])).unwrap();
            }
            servo
        });
        let got: Vec<_> = (1..=3u8).map(|id| bus.read(id, ADDR_POS, 6).map(|v| v[0])).collect();
        assert_eq!(got, [Some(1), Some(2), Some(3)]);
        drop(t.join());
    }
}

/// 켤 때 서보에 쓰는 것(가장 큰 가속 85, 가속 41). 답: 서보마다 제어 레지스터: 최대 토크 16, P 21, D 22, I 23, 데드밴드 26 · 27, 가속 41 · 85(가장 큰 값) · 86(배수),
/// 목표 속도 46, 모델 번호 3, 갈 수 있는 가장 작은 각 9 · 큰 각 11(틱, 서보가 목표를 이 안으로 자른다), 전압 한계 14 · 15 와 지금 전압 62(0.1 V), 온도 63(°C). 시뮬 서보 모델을 맞출 때 쓴다
fn start(b: &mut Bus) -> Vec<Value> {
    (1..=6u8)
        .map(|id| {
            if b.read(id, ADDR_ACC_MAX, 1).is_some_and(|v| v[0] != ACC_MAX) {
                b.write(id, ADDR_LOCK, &[0]);
                b.write(id, ADDR_ACC_MAX, &[ACC_MAX]);
                b.write(id, ADDR_LOCK, &[1]);
            }
            b.write(id, ADDR_ACC, &[b.acc]);
            let mut r = |a: u8, n: u8| b.read(id, a, n).map(|v| if n == 2 { v[0] as u32 | (v[1] as u32) << 8 } else { v[0] as u32 });
            json!({"id": id, "max_torque": r(16, 2), "p": r(21, 1), "d": r(22, 1), "i": r(23, 1), "cw_dead": r(26, 1), "ccw_dead": r(27, 1), "acc": r(ADDR_ACC, 1), "acc_max": r(ADDR_ACC_MAX, 1), "acc_unit": r(86, 1), "goal_speed": r(46, 2),
                "model": r(3, 2), "pos_min": r(9, 2), "pos_max": r(11, 2), "volt_max": r(14, 1), "volt_min": r(15, 1), "volt": r(62, 1), "temp": r(63, 1)})
        })
        .collect()
}

/// `--acc` 의 값. 없으면 끝까지 푼 것
fn acc_of(v: &[String]) -> Result<u8, String> {
    let Some(i) = v.iter().position(|x| x == "--acc") else { return Ok(ACC_MAX) };
    v.get(i + 1).and_then(|x| x.parse().ok()).filter(|x| *x <= ACC_MAX).ok_or_else(|| "--acc: 0–254 의 수(100 틱/s² 씩, 0 과 254 = 끝까지)".into())
}

pub fn run(v: &[String]) -> Result<(), String> {
    let port = v.get(1).ok_or("pam-arm servo <직렬 포트(예: COM12)> [--log <파일>] [--acc <0-254>]")?;
    let acc = acc_of(v)?;
    let log_path = v.iter().position(|x| x == "--log").and_then(|i| v.get(i + 1)).cloned().unwrap_or_else(|| "data/servo.log".into());
    let log = motion::open_log(&log_path)?;
    let arm = motion::Arm::new(Bus { p: Port::open(port)?, volt: None, acc }, log);
    arm.read().ok_or("서보 6 개를 읽지 못함(전원 · 포트 · ID 1–6 확인)")?;
    // 쥐고 있는지 모르는 채로는 켜지 않는다: 빈손으로 알면 다음 동작에서 물체를 떨어뜨린다
    if arm.adopt()? {
        eprintln!("집게가 물체를 쥔 채다: 쥠을 이어받음");
    }
    {
        let regs = start(&mut arm.bus());
        arm.log(&format!("registers {}", json!(regs)));
        eprintln!("서보 레지스터: {}", json!(regs));
        // 동작마다 기록: 로그 옆 servo_trace/(docs/real-arm.md, pam-arm sysid)
        arm.trace_to(std::path::Path::new(&log_path).parent().unwrap_or(std::path::Path::new(".")).join("servo_trace"), json!(regs));
    }
    let a = crate::source::ArmAddr::new(crate::source::REAL_ARM)?;
    arm.serve(&a.state, &a.motion)?;
    arm.log("servo ready");
    eprintln!("서보 서버: {port} · 상태 {} · 동작 {} · 로그 {log_path}", a.state, a.motion);
    arm.poll_forever()
}
