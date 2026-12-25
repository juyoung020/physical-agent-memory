//! 기억 폴더 쓰기: 임시 파일에 쓴 뒤 바꾸기(윈도우에서 뷰어가 읽는 중이면 잠깐 기다렸다 다시).
use std::path::Path;
use std::sync::Arc;

pub fn replace(tmp: &Path, dst: &Path) -> std::io::Result<()> {
    for _ in 0..if cfg!(windows) { 100 } else { 0 } {
        if std::fs::rename(tmp, dst).is_ok() {
            return Ok(());
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    std::fs::rename(tmp, dst)
}

/// 기록할 내용: 바로 쓸 바이트, 또는 기록 줄에서 만들 바이트(PLY 짜기·PNG 압축 등 무거운 것)
pub type Job = Box<dyn FnOnce() -> Vec<u8> + Send>;

/// 비동기 기록: 켜 두면 파일 쓰기(와 PNG 압축)를 기록 줄(작업 풀에서 차례대로 도는 일, 스레드 없음)이 맡는다(보낸 순서대로 → view.json 은 그 앞 파일들 뒤에 바뀜).
/// 줄에 이어 온 파일(물체 사진 3 장 + 점, 점 지도 노드 수십 개)은 걸기만 하고, 줄이 빌 때 뷰어(/stream)를 한 번만 깨움
static IO: std::sync::OnceLock<common::rt::SharedLane<()>> = std::sync::OnceLock::new();
static OWE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn start_writer() {
    IO.get_or_init(|| {
        common::rt::SharedLane::new("io", (), 5, Some(Box::new(|| {
            if OWE.swap(false, std::sync::atomic::Ordering::AcqRel) {
                sgview::memfs::bump();
            }
        })))
    });
}

/// 기록 줄(저장처럼 긴 일도 이 줄에서 차례대로)
pub fn io_lane() -> Option<&'static common::rt::SharedLane<()>> {
    IO.get()
}

/// 이미 만든 바이트를 그대로 넘겨 쓴다(복사 없이)
pub fn write_owned(dst: &Path, bytes: Vec<u8>) {
    write_lazy(dst, Box::new(move || bytes));
}

/// 무거운 파일(메시 짜기 등)을 기록 줄에서 만들어 쓴다
pub fn lazy(dst: &Path, job: Job) {
    write_lazy(dst, job);
}

/// 바이트를 기록 줄에서 만들어 쓴다(기록 줄이 없으면 바로)
fn write_lazy(dst: &Path, job: Job) {
    if score() {
        return;
    }
    match IO.get() {
        Some(l) => {
            let p = dst.to_path_buf();
            l.push(move |_| {
                run_job(&p, job, true);
                OWE.store(true, std::sync::atomic::Ordering::Release);
            })
        }
        None => run_job(dst, job, false),
    }
}

/// 낼 것이 없으면(빈 바이트) 있던 파일을 그대로 둠. quiet: 걸기만 하고 뷰어는 깨우지 않음(기록 스레드가 줄이 빌 때 한 번 깨움)
fn run_job(dst: &Path, job: Job, quiet: bool) {
    let c0 = std::time::Instant::now();
    let b = job();
    if b.is_empty() {
        return;
    }
    if !memory_only() {
        if let Err(e) = write_now(dst, &b) {
            common::info!("{} 쓰지 못함: {e}", dst.display());
        }
    }
    let n = b.len();
    if quiet {
        if sgview::memfs::enabled() {
            sgview::memfs::publish_quiet(dst, Arc::new(b));
        }
    } else {
        publish(dst, b);
    }
    stats::add(stats::kind(dst), n, c0.elapsed().as_nanos() as u64);
}

/// --serve: 다 쓴 파일의 같은 바이트를 서버에도 걸어 둠(복사 없이 넘김, 파일을 다 쓴 뒤라 디스크와 같은 차례).
/// 서버는 이 프로세스가 만든 파일을 디스크에서 다시 읽지 않는다
pub fn publish(dst: &Path, bytes: Vec<u8>) {
    if sgview::memfs::enabled() {
        sgview::memfs::publish(dst, Arc::new(bytes));
    }
}

/// 기록 스레드를 거치지 않고 바로 씀(그 자리에서 읽힐 작은 파일) + 서버에 걸어 둠
pub fn write_direct(dst: &Path, bytes: Vec<u8>) {
    if score() {
        return;
    }
    if memory_only() || std::fs::write(dst, &bytes).is_ok() {
        publish(dst, bytes);
    }
}

/// 파일 지우기(서버에 걸어 둔 것도 함께)
pub fn remove_file(p: &Path) {
    if !memory_only() {
        let _ = std::fs::remove_file(p);
    }
    sgview::memfs::remove(p);
}

/// 폴더 지우기(서버에 걸어 둔 그 아래 파일도 함께)
pub fn remove_dir_all(p: &Path) {
    if !memory_only() {
        let _ = std::fs::remove_dir_all(p);
    }
    sgview::memfs::remove_dir(p);
}

/// `--serve`: 기억 폴더를 메모리(memfs)에만 둔다. 장면마다 디스크에 쓰지 않고, 끝에
/// (또는 `--save-every` 초마다 · 뷰어 저장 버튼) [`save`] 로 한 번에 쓴다
static MEMORY_ONLY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_memory_only() {
    MEMORY_ONLY.store(true, std::sync::atomic::Ordering::Release);
}

pub fn memory_only() -> bool {
    MEMORY_ONLY.load(std::sync::atomic::Ordering::Acquire)
}

/// `--score`: 채점이 읽는 것(map_timeline.csv · 장면 표 · 끝의 events.jsonl)만 남기고 뷰어 · 이어받기용 파일은 만들지도 쓰지도 않는다
static SCORE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_score() {
    SCORE.store(true, std::sync::atomic::Ordering::Release);
}

pub fn score() -> bool {
    SCORE.load(std::sync::atomic::Ordering::Acquire)
}

fn norm_path(p: &Path) -> std::path::PathBuf {
    p.components().collect()
}

/// 폴더 바로 아래 항목(이름, 폴더인지): 메모리 기억 폴더면 걸린 파일 경로에서, 아니면 디스크에서
pub fn list_dir(p: &Path) -> Vec<(String, bool)> {
    if memory_only() {
        let base = norm_path(p);
        let mut v: Vec<(String, bool)> = vec![];
        for f in sgview::memfs::list(p) {
            let Ok(rest) = f.strip_prefix(&base) else { continue };
            let mut c = rest.components();
            let Some(first) = c.next() else { continue };
            let (name, is_dir) = (first.as_os_str().to_string_lossy().into_owned(), c.next().is_some());
            if !v.iter().any(|e| e.0 == name) {
                v.push((name, is_dir));
            }
        }
        return v;
    }
    std::fs::read_dir(p).map_or_else(|_| vec![], |rd| rd.flatten().map(|e| (e.file_name().to_string_lossy().into_owned(), e.path().is_dir())).collect())
}

/// 저장은 한 번에 하나. 담긴 것: 디스크에 마지막으로 쓴 파일마다 내용의 해시
static SAVING: std::sync::Mutex<Option<Saved>> = std::sync::Mutex::new(None);
type Saved = std::collections::HashMap<std::path::PathBuf, u64>;

/// 리셋한 때의 앞 지도 판: 새 지도가 첫 판을 내기 전에 앞 판이 새 폴더에 저장되지 않게
static BEFORE_RESET: std::sync::Mutex<Option<Arc<sgview::live::View>>> = std::sync::Mutex::new(None);

/// 저장할 지금 판. 저장을 **맡길 때** 부른다: 이 판이 가리키는 파일은 모두 그 앞에 기록 줄에 들어가 있어, 줄에서 저장할 차례면 다 걸려 있다
pub fn view_now() -> Option<Arc<sgview::live::View>> {
    let v = sgview::live::current()?;
    BEFORE_RESET.lock().unwrap().as_ref().is_none_or(|b| !Arc::ptr_eq(b, &v)).then_some(v)
}

/// 리셋: 메모리에 걸린 앞 지도의 파일을 내린다
pub fn forget(dir: &Path) {
    *BEFORE_RESET.lock().unwrap() = sgview::live::current();
    sgview::memfs::remove_dir(dir);
}

/// 메모리 기억 폴더를 디스크에: 마지막 저장 뒤 바뀐 파일과 view.json(view = [`view_now`])을 쓰고, scene/ · objects/ 의 메모리에 없는 파일(지운 판 · 사라진 물체)은 지운다.
/// 한 판이 통째로 바뀐다: 새 파일을 `.save.tmp/` 에 다 쓴 뒤 그 폴더를 `.save/` 로 이름 바꾸고(여기서 정해짐) 제자리로 옮긴다.
/// 앞에서 죽으면 옛 판, 뒤에서 죽으면 다음에 켤 때 [`finish_save`] 가 마저 옮겨 새 판이다. 못 쓰면(디스크가 참) 알리고 다음 저장에서 다시. 돌려줌: 쓴 파일 수
pub fn save(dir: &Path, view: Option<Arc<sgview::live::View>>) -> usize {
    let mut g = SAVING.lock().unwrap();
    let old = g.take().unwrap_or_default();
    let r = stage(dir, view, &old).and_then(|(n, now)| finish_save(dir).map(|_| (n, now)));
    match r {
        Ok((n, now)) => {
            *g = Some(now);
            n
        }
        Err(e) => {
            common::info!("기억 폴더 {} 저장 실패, 다음 저장에서 다시: {e}", dir.display());
            let _ = std::fs::remove_dir_all(dir.join(STAGE));
            0
        }
    }
}

/// 쓰는 중인 판 · 다 쓴 판(그 안의 files/ = 새 파일, gone = 지울 파일 줄)
const STAGE: &str = ".save.tmp";
const READY: &str = ".save";

/// 새 판을 옆에 다 써 두고 정한다: (바뀐 파일 수, 파일마다 해시)
fn stage(dir: &Path, view: Option<Arc<sgview::live::View>>, old: &Saved) -> std::io::Result<(usize, Saved)> {
    let base = norm_path(dir);
    // cam.jpg 는 실행 중 카메라 카드용: 저장하면 저장 폴더를 다시 열 때 멈춘 옛 장면이 카드에 뜸
    let mut files: Vec<_> = sgview::memfs::all().into_iter().filter(|(p, _)| p.starts_with(&base) && !p.ends_with("cam.jpg")).collect();
    let view_file = base.join("view.json");
    match view {
        Some(v) => {
            files.retain(|(p, _)| *p != view_file);
            files.push((view_file, v.bytes()));
        }
        // 아직 낸 판이 없음(막 켬): 디스크의 앞 판을 그대로 둔다
        None if view_file.exists() && !files.iter().any(|(p, _)| *p == view_file) => return Ok((0, old.clone())),
        None => {}
    }
    // 앞서 정한 판이 남아 있으면(제자리로 못 옮김) 그것부터
    finish_save(dir)?;
    let mut now = Saved::new();
    let mut changed = vec![];
    for (p, b) in &files {
        let h = {
            use std::hash::{Hash, Hasher};
            let mut h = std::hash::DefaultHasher::new();
            b[..].hash(&mut h);
            h.finish()
        };
        if old.get(p) != Some(&h) || !p.exists() {
            changed.push((p.strip_prefix(&base).unwrap(), b));
        }
        now.insert(p.clone(), h);
    }
    let mut gone = vec![];
    for sub in ["scene", "objects"] {
        stale(&base.join(sub), &now, &mut gone);
    }
    if changed.is_empty() && gone.is_empty() {
        return Ok((0, now));
    }
    let tmp = dir.join(STAGE);
    if tmp.exists() {
        std::fs::remove_dir_all(&tmp)?;
    }
    std::fs::create_dir_all(tmp.join("files"))?;
    for (rel, b) in &changed {
        let to = tmp.join("files").join(rel);
        std::fs::create_dir_all(to.parent().unwrap())?;
        std::fs::write(to, &b[..])?;
    }
    let gone: Vec<String> = gone.iter().filter_map(|p| p.strip_prefix(&base).ok()).map(|p| p.to_string_lossy().into_owned()).collect();
    std::fs::write(tmp.join("gone"), gone.join("\n"))?;
    std::fs::rename(&tmp, dir.join(READY))?;
    Ok((changed.len(), now))
}

/// 정해진 판(`.save/`)을 제자리로 옮긴다. 몇 번 하다 끊겨도 다시 하면 같은 끝. 켤 때 기억을 읽기 전에도 부른다
pub fn finish_save(dir: &Path) -> std::io::Result<()> {
    let ready = dir.join(READY);
    if !ready.exists() {
        return Ok(());
    }
    fn put(from: &Path, to: &Path) -> std::io::Result<()> {
        std::fs::create_dir_all(to)?;
        for e in std::fs::read_dir(from)?.flatten() {
            let (a, b) = (e.path(), to.join(e.file_name()));
            if a.is_dir() { put(&a, &b)? } else { replace(&a, &b)? }
        }
        Ok(())
    }
    if ready.join("files").exists() {
        put(&ready.join("files"), dir)?;
    }
    for rel in std::fs::read_to_string(ready.join("gone")).unwrap_or_default().lines() {
        let p = dir.join(rel);
        let _ = std::fs::remove_file(&p);
        let _ = std::fs::remove_dir(p.parent().unwrap()); // 빈 폴더만 지워짐
    }
    std::fs::remove_dir_all(&ready)
}

/// d 아래 keep 에 없는 파일들
fn stale(d: &Path, keep: &Saved, out: &mut Vec<std::path::PathBuf>) {
    for e in std::fs::read_dir(d).into_iter().flatten().flatten() {
        let p = e.path();
        if p.is_dir() {
            stale(&p, keep, out);
        } else if !keep.contains_key(&norm_path(&p)) {
            out.push(p);
        }
    }
}

fn write_now(dst: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = dst.with_extension("tmp");
    if std::fs::write(&tmp, bytes).is_err() {
        // 폴더가 지워졌으면(지도를 새로 쌓아 옛 판 폴더를 지움) 다시 만들어 씀
        let _ = std::fs::create_dir_all(dst.parent().unwrap());
        std::fs::write(&tmp, bytes)?;
    }
    replace(&tmp, dst)
}

/// 점 PLY: 바이트는 쓰는 쪽(실시간이면 기록 스레드)에서 짠다
pub fn ply(dst: &Path, pts: Vec<([f32; 3], [u8; 3])>) {
    write_lazy(dst, Box::new(move || common::img::ply(&pts)));
}

/// 물체 대표 사진: JPEG(품질 75, 한 장 몇 KB)
pub fn jpg_rgb(dst: &Path, w: u32, h: u32, px: Arc<Vec<u8>>) {
    write_lazy(dst, Box::new(move || {
        let mut b = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut b, 75).encode(&px, w, h, image::ExtendedColorType::Rgb8).unwrap();
        b
    }));
}
// PNG 압축은 기록 스레드에서(물체 사진이 바뀔 때 본 스레드가 장당 수십 ms 멈추던 것). 화소는 Arc 로 나눠 받아 복사 없이 압축
pub fn png_gray(dst: &Path, w: u32, h: u32, px: Arc<Vec<u8>>) {
    write_lazy(dst, Box::new(move || common::img::png_gray(w, h, &px)));
}
pub fn png_u16(dst: &Path, w: u32, h: u32, px: Arc<Vec<u16>>) {
    write_lazy(dst, Box::new(move || common::img::png_u16(w, h, &px)));
}

/// 기록 통계(종류별 파일 수·바이트·짜기+쓰기 시간): 끝에 한 줄로 출력해 어느 파일이 디스크·기록 스레드를 먹는지 본다
pub mod stats {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    pub const KINDS: [&str; 6] = ["view.json", "pose.json", "map.pgm", "obj ply", "obj png", "기타"];
    static N: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
    static B: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
    static NS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
    pub fn kind(p: &std::path::Path) -> usize {
        let s = p.to_string_lossy();
        let f = p.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
        if f == "view.json" { 0 } else if f == "pose.json" { 1 } else if f == "map.pgm" { 2 }
        else if s.contains("objects") && f.ends_with(".ply") { 3 } else if s.contains("objects") && f.ends_with(".png") { 4 } else { 5 }
    }
    pub fn add(k: usize, bytes: usize, ns: u64) {
        N[k].fetch_add(1, Relaxed);
        B[k].fetch_add(bytes as u64, Relaxed);
        NS[k].fetch_add(ns, Relaxed);
    }
    pub fn report() -> String {
        let mut s = String::from("기록:");
        let (mut tb, mut tt) = (0u64, 0u64);
        for k in 0..KINDS.len() {
            let (n, b, ns) = (N[k].load(Relaxed), B[k].load(Relaxed), NS[k].load(Relaxed));
            if n > 0 {
                s += &format!(" {} {}개 {:.1} MB {:.2} s |", KINDS[k], n, b as f64 / 1048576.0, ns as f64 * 1e-9);
            }
            tb += b;
            tt += ns;
        }
        s + &format!(" 합 {:.1} MB {:.2} s", tb as f64 / 1048576.0, tt as f64 * 1e-9)
    }
}


/// 기록 줄에 밀린 파일을 모두 쓸 때까지 기다림(끝낼 때)
pub fn flush_writer() {
    if let Some(l) = IO.get() {
        l.wait_idle();
    }
}

/// 스레드 역할: 우선순위(nice)·코어 묶기를 역할마다 정한다.
/// 한 프로세스의 풀 배치: 전역 rayon 풀(본 스레드 역할), 뒤쪽 풀(점 역할),
/// ONNX Runtime 세션 스레드(추론 역할의 스레드에서 만들어 그 묶음을 물려받음)
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Role { Main, Points, Infer }
pub const ROLES: usize = 3;
pub const ROLE_NAMES: [&str; ROLES] = ["main", "pts", "infer"];
/// 역할별 기본 nice(묶지 않음: 본 스레드와 같은 코어를 나눠 쓰므로 작업 스레드를 크게 낮춤)
const NICE: [(i32, u64); ROLES] = [(0, 0), (10, 0), (0, 0)];

/// 역할별 (nice, 코어 묶음 비트). 묶음 0 = 프로세스가 받은 코어 전부
static LAYOUT: std::sync::OnceLock<[(i32, u64); ROLES]> = std::sync::OnceLock::new();

pub use common::threads::allowed_cpus;

/// 역할의 (nice, 코어 묶음)
pub fn layout(r: Role) -> (i32, u64) {
    LAYOUT.get().copied().unwrap_or(NICE)[r as usize]
}

/// 배치를 정함: 코어 4 개 이상이면 처리 루프(main)는 마지막 코어 혼자(인터럽트 기본 자리 코어 0 을 피함), 작업 풀(pts 역할) · IMU · 추론은 나머지 코어(nice 0).
/// IMU 읽기 스레드는 따로 SCHED_FIFO 50.
/// 코어 3 개 이하는 묶지 않는다(nice 로만 나눔: 점 +10)
pub fn set_layout() {
    use common::threads::bits;
    let cpus = allowed_cpus();
    let mut l = NICE;
    if cpus.len() >= 4 {
        let n = cpus.len();
        let (fg, bg) = (bits(&cpus[n - 1..]), bits(&cpus[..n - 1]));
        l = [(0, fg), (0, bg), (0, bg)];
    }
    let _ = LAYOUT.set(l);
    common::info!("스레드 배치(코어 {:?}): {}", cpus, ROLE_NAMES.iter().zip(&l).map(|(n, (ni, m))| format!("{n} nice {ni}{}", if *m == 0 { String::new() } else { format!(" 코어 {m:#x}") })).collect::<Vec<_>>().join(", "));
}

/// 지금 스레드를 역할에 맞게(우선순위·코어). 리눅스만, 실패해도 그대로 진행
pub fn thread_role(r: Role) {
    let (nice, mask) = layout(r);
    #[cfg(target_os = "linux")]
    cpu::enter(common::threads::tid(), r as usize);
    common::threads::apply(nice, mask);
    common::threads::rt(ROLE_NAMES[r as usize]);
    common::threads::name_if_unnamed(ROLE_NAMES[r as usize]);
    common::prof::track_thread();
}

/// 작업 풀(rayon 전역 풀 하나, `--pool N` 일꾼, 기본 3 · --tum 은 8): 펼치기(par_iter)와 줄 일(점 · 뷰 · 기록 · 사진 벡터 · 다시 쌓기)이 모두 여기서.
/// 코어는 점 역할 묶음(기본: 처리 루프 코어를 뺀 나머지), nice 0(긴 줄 일은 그 일 동안만 낮춤). `set_layout` 뒤에 한 번 부른다
pub fn start_pools(n: usize) {
    let (_, mask) = layout(Role::Points);
    common::rt::start_pool(n, 0, mask);
}

/// 나눠 돌리는 일(rayon): 작업 풀에서
pub fn par<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    f()
}

/// 역할별 CPU 시간: 스레드가 역할을 맡은 동안 쓴 CPU 를 역할마다 더한다(끝 요약의 `cpu_s`). 리눅스만
pub mod cpu {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static DONE: [AtomicU64; super::ROLES] = [const { AtomicU64::new(0) }; super::ROLES]; // 역할을 내려놓았거나 끝난 스레드 몫(ns)
    static LIVE: std::sync::Mutex<Vec<(i32, usize, u64)>> = std::sync::Mutex::new(Vec::new()); // (스레드 id, 역할, 역할을 맡을 때의 CPU ns)

    /// 시계 id: 2 = 프로세스 전체, 3 = 지금 스레드, `of_thread(tid)` = 다른 스레드
    fn clock_ns(id: i32) -> u64 {
        #[cfg(target_os = "linux")]
        unsafe {
            unsafe extern "C" {
                fn clock_gettime(id: i32, ts: *mut [i64; 2]) -> i32;
            }
            let mut ts = [0i64; 2];
            if clock_gettime(id, &mut ts) == 0 {
                return ts[0] as u64 * 1_000_000_000 + ts[1] as u64;
            }
        }
        let _ = id;
        0
    }
    fn of_thread(tid: i32) -> i32 {
        (!tid << 3) | 6
    }

    /// 스레드가 끝날 때 남은 몫을 역할에 넘김
    struct Guard(std::cell::Cell<i32>);
    impl Drop for Guard {
        fn drop(&mut self) {
            let mut l = LIVE.lock().unwrap();
            if let Some(i) = l.iter().position(|e| e.0 == self.0.get()) {
                let (_, role, base) = l.swap_remove(i);
                DONE[role].fetch_add(clock_ns(3).saturating_sub(base), Relaxed);
            }
        }
    }
    thread_local! { static GUARD: Guard = const { Guard(std::cell::Cell::new(0)) }; }

    /// 지금 스레드(tid)가 이 역할을 맡음: 앞 역할 몫은 닫는다
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub fn enter(tid: i32, role: usize) {
        GUARD.with(|g| g.0.set(tid));
        let now = clock_ns(3);
        let mut l = LIVE.lock().unwrap();
        match l.iter_mut().find(|e| e.0 == tid) {
            Some(e) => {
                DONE[e.1].fetch_add(now.saturating_sub(e.2), Relaxed);
                *e = (tid, role, now);
            }
            None => l.push((tid, role, now)),
        }
    }

    /// (역할별 CPU 초, 프로세스 전체 CPU 초). 전체 − 역할 합 = 역할 없는 스레드(rayon 풀·분할 추론 스레드)
    pub fn report() -> ([f64; super::ROLES], f64) {
        let mut ns: [u64; super::ROLES] = std::array::from_fn(|k| DONE[k].load(Relaxed));
        for &(tid, role, base) in LIVE.lock().unwrap().iter() {
            ns[role] += clock_ns(of_thread(tid)).saturating_sub(base);
        }
        (ns.map(|v| v as f64 * 1e-9), clock_ns(2) as f64 * 1e-9)
    }
}

/// JSON → 바이트(문자열과 같은 바이트). 버퍼를 알맞은 크기로 한 번 잡아 늘림 복사 없이
pub fn json_bytes(v: &serde_json::Value) -> Vec<u8> {
    let mut b = Vec::with_capacity(512);
    serde_json::to_writer(&mut b, v).expect("json");
    b
}

#[cfg(test)]
mod tests {
    /// 두 번째 저장은 바뀐 파일만 쓴다. 디스크에서 지워진 것은 다시 쓴다
    #[test]
    fn save_writes_only_what_changed() {
        let d = std::env::temp_dir().join(format!("pam_save_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        sgview::memfs::enable();
        let put = |n: &str, b: &[u8]| sgview::memfs::publish(&super::norm_path(&d.join(n)), std::sync::Arc::new(b.to_vec()));
        put("a", b"1");
        put("b", b"2");
        assert_eq!(super::save(&d, None), 2);
        assert_eq!(super::save(&d, None), 0);
        put("a", b"3");
        std::fs::remove_file(d.join("b")).unwrap();
        assert_eq!(super::save(&d, None), 2);
        assert_eq!((std::fs::read(d.join("a")).unwrap(), std::fs::read(d.join("b")).unwrap()), (b"3".to_vec(), b"2".to_vec()));
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// 저장 중에 죽어도 디스크는 옛 판이거나 새 판이다: 새 파일을 쓰다 죽으면 옛 판 그대로, 제자리로 옮기다 죽으면 다음에 켤 때 새 판으로 마침
    #[test]
    fn a_save_cut_short_leaves_one_version() {
        let d = std::env::temp_dir().join(format!("pam_save_cut_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        sgview::memfs::enable();
        let put = |n: &str, b: &str| sgview::memfs::publish(&super::norm_path(&d.join(n)), std::sync::Arc::new(b.as_bytes().to_vec()));
        let disk = || ["view.json", "objects/O1", "objects/O2", "objects/O3"].map(|n| std::fs::read_to_string(d.join(n)).unwrap_or_default());
        for (n, b) in [("view.json", "v1"), ("objects/O1", "a1"), ("objects/O2", "b1")] {
            put(n, b);
        }
        super::stage(&d, None, &Default::default()).unwrap();
        super::finish_save(&d).unwrap();
        assert_eq!(disk(), ["v1", "a1", "b1", ""]);
        // 둘째 판: 1 이 바뀌고 2 가 사라지고 3 이 생김
        put("view.json", "v2");
        put("objects/O1", "a2");
        put("objects/O3", "c2");
        sgview::memfs::remove(&d.join("objects/O2"));
        super::stage(&d, None, &Default::default()).unwrap();
        assert_eq!(disk(), ["v1", "a1", "b1", ""], "정하기만 하고 아직 옮기지 않음");
        // 옮기다 죽음: 하나만 옮겨진 채
        std::fs::rename(d.join(".save/files/objects/O1"), d.join("objects/O1")).unwrap();
        super::finish_save(&d).unwrap();
        assert_eq!(disk(), ["v2", "a2", "", "c2"]);
        // 쓰다 죽음: 남은 .save.tmp 는 판이 아니다
        std::fs::create_dir_all(d.join(".save.tmp/files/objects")).unwrap();
        std::fs::write(d.join(".save.tmp/files/objects/O1"), "반").unwrap();
        super::finish_save(&d).unwrap();
        assert_eq!(disk(), ["v2", "a2", "", "c2"]);
        put("objects/O1", "a3");
        super::stage(&d, None, &Default::default()).unwrap();
        super::finish_save(&d).unwrap();
        assert_eq!(disk(), ["v2", "a3", "", "c2"]);
        assert!(!d.join(".save").exists() && !d.join(".save.tmp").exists());
        sgview::memfs::remove_dir(&d);
        std::fs::remove_dir_all(&d).unwrap();
    }
}
