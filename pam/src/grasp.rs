//! 집게 기준 잡기(상대 좌표): 물체 자세 · 두 턱 접촉점 · 접근 · 폭 · 닫는 축을 집게 틀(MJCF `gripperframe` 사이트)로.
//!
//! - live: 이번 키 사진의 물체 마스크 점(카메라 자세 = FK(q_key))에서 잡기를 구하고 같은 q_key 의 집게 자세로 되돌림 →
//!   카메라 → 집게 고정 변환(MJCF + 손목 받침)만 남아 관절 오프셋 · 받침대 보정 오차가 상쇄됨(eye-in-hand). 그 뒤 집게가 움직인
//!   만큼은 FK(q_now)⁻¹ · FK(q_key) 로 옮김(짧은 상대 움직임의 오차만).
//! - memory: 안 보이는 물체는 기억 속 월드 자세 · 잡기를 지금 FK 로 집게 틀로(확신도 낮춤).
//!
//! 집게 틀 축: +x = 접근(손끝 밖으로), z = 턱 닫는 축(고정 턱 → 움직이는 턱 방향 ±), y = 턱 경첩 축. 단위 m.
//! 결과는 `/api/grasp` 와 공유 메모리 `/dev/shm/pam_grasp`(include/pam_grasp.h)로 장면마다.

use kin::{M3, Pose, V3};
use std::collections::HashMap;

/// 이번 키 사진에서 잰 것(월드, 그 사진의 q 로)
#[derive(Clone, Debug)]
pub struct Live {
    pub t: f64,
    pub tcp: Pose,
    pub obj: Pose,
    pub g: memory::geom::Grasp3,
    pub n_pts: usize,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct Rel {
    pub id: u32,
    pub name: String,
    pub frame: &'static str,
    /// 집게 ← 물체 3×4(행 우선, 회전 | 위치 m)
    #[serde(rename = "T_gripper_object")]
    pub t_go: [[f64; 4]; 3],
    pub contacts: [[f64; 3]; 2],
    pub approach: [f64; 3],
    pub closing_axis: [f64; 3],
    pub width: f64,
    pub open: f64,
    /// 집게 기준점(gripperframe, 고정 턱 끝)을 둘 자리(지금 집게 틀): 두 접촉점 가운데에서 닫는 축(z) 으로 폭의 절반만큼 고정 턱 쪽.
    /// 집게 기준점은 고정 턱이라 물체 가운데가 아니라 이 자리로 가야 두 턱 가운데에 물체가 옴(검증: 차이 z 18 mm ≈ 폭/2)
    pub tcp_target: [f64; 3],
    pub source: &'static str,
    pub age_ms: f64,
    pub conf: f64,
}

fn inv(p: &Pose) -> Pose {
    let rt = tr(&p.r);
    Pose { p: kin::scale(kin::mv(&rt, p.p), -1.0), r: rt }
}
fn mul(a: &Pose, b: &Pose) -> Pose {
    Pose { p: kin::add(kin::mv(&a.r, b.p), a.p), r: kin::mm(&a.r, &b.r) }
}
fn pt(a: &Pose, v: V3) -> V3 {
    kin::add(kin::mv(&a.r, v), a.p)
}
fn rz(yaw: f64) -> M3 {
    let (s, c) = yaw.sin_cos();
    [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
}
fn r3(x: f64) -> f64 {
    (x * 1e4).round() / 1e4
}

/// 물체 월드 자세: 잡기 중심(없으면 물체 중심), 긴 축 yaw 로 z 둘레 회전
pub fn obj_pose(center: V3, yaw: f64) -> Pose {
    Pose { p: center, r: rz(yaw) }
}

fn rel_of(id: u32, name: &str, g_now: &Pose, obj_w: &Pose, g: Option<&memory::geom::Grasp3>, source: &'static str, age_ms: f64, conf: f64) -> Rel {
    let gi = inv(g_now);
    let t = mul(&gi, obj_w);
    let mut tm = [[0.0; 4]; 3];
    for i in 0..3 {
        for j in 0..3 {
            tm[i][j] = r3(t.r[i][j]);
        }
        tm[i][3] = r3(t.p[i]);
    }
    let (contacts, approach, closing, width, open) = match g {
        Some(g) => {
            let c0 = pt(&gi, g.contacts[0]);
            let c1 = pt(&gi, g.contacts[1]);
            (
                [c0.map(r3), c1.map(r3)],
                kin::mv(&gi.r, g.approach).map(r3),
                kin::unit(kin::sub(c1, c0)).map(r3),
                r3(g.width),
                r3(g.open),
            )
        }
        None => ([[0.0; 3]; 2], [0.0; 3], [0.0; 3], 0.0, 0.0),
    };
    // 기준점 자리: 접촉점 가운데 − 닫는 축 · 폭/2 (닫는 축은 고정 턱 → 움직이는 턱 방향으로 맞춤: 집게 틀 +z 와 같은 쪽)
    let mid = [(contacts[0][0] + contacts[1][0]) / 2.0, (contacts[0][1] + contacts[1][1]) / 2.0, (contacts[0][2] + contacts[1][2]) / 2.0];
    let ax = if closing[2] < 0.0 { [-closing[0], -closing[1], -closing[2]] } else { closing };
    let tcp_target = [r3(mid[0] - ax[0] * width / 2.0), r3(mid[1] - ax[1] * width / 2.0), r3(mid[2] - ax[2] * width / 2.0)];
    Rel { id, name: name.to_string(), frame: "gripper", t_go: tm, contacts, approach, closing_axis: closing, width, open, tcp_target, source, age_ms: age_ms.round(), conf: r3(conf) }
}

/// 장면마다: 기억의 굳은 물체 모두를 지금 집게 틀로. 최근(1 s 안) live 측정이 있으면 그것, 아니면 기억
pub fn relative(mem: &memory::Memory, live: &HashMap<u32, Live>, q_now: &[f64; 6], t_now: f64) -> Vec<Rel> {
    let g_now = mem.robot.tcp(&kin::rec_to_rad(q_now));
    let mut out = vec![];
    for o in mem.objects.iter().filter(|o| o.confirmed) {
        let c = o.conf_now(t_now, &mem.p) as f64;
        if let Some(l) = live.get(&o.id).filter(|l| t_now - l.t < 1.0) {
            out.push(rel_of(o.id, &o.name, &g_now, &l.obj, Some(&l.g), "live", (t_now - l.t) * 1e3, c));
        } else {
            let g = o.grasps3.first();
            let ctr = g.map(|g| g.center).unwrap_or(o.pos);
            // 기억은 관절 오프셋 · 받침대 보정 오차가 그대로 → 확신도 절반
            out.push(rel_of(o.id, &o.name, &g_now, &obj_pose(ctr, o.yaw), g, "memory", (t_now - o.last_seen) * 1e3, c * 0.5));
        }
    }
    out
}

// ---- 공유 메모리 /dev/shm/pam_grasp (include/pam_grasp.h 와 같은 배치) ----

pub const MAGIC: u32 = 0x3147_4150; // "PAG1"
pub const VERSION: u32 = 2;
pub const SLOTS: usize = 16;
pub const MAX_OBJ: usize = 32;
pub const OBJ_BYTES: usize = 160;
pub const HEAD_BYTES: usize = 64;
pub const SLOT_HEAD: usize = 64;
pub const SLOT_BYTES: usize = SLOT_HEAD + MAX_OBJ * OBJ_BYTES;
pub const REGION_BYTES: usize = HEAD_BYTES + SLOTS * SLOT_BYTES;

pub struct Shm {
    base: *mut u8,
    n: u64,
}
unsafe impl Send for Shm {}

fn mono_ns() -> i64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec * 1_000_000_000 + ts.tv_nsec
}

impl Shm {
    pub fn open(name: &str) -> Option<Shm> {
        let cname = std::ffi::CString::new(name).ok()?;
        unsafe {
            let fd = libc::shm_open(cname.as_ptr(), libc::O_RDWR | libc::O_CREAT, 0o660);
            if fd < 0 {
                return None;
            }
            if libc::ftruncate(fd, REGION_BYTES as libc::off_t) != 0 {
                libc::close(fd);
                return None;
            }
            let p = libc::mmap(std::ptr::null_mut(), REGION_BYTES, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0);
            libc::close(fd);
            if p == libc::MAP_FAILED {
                return None;
            }
            let base = p as *mut u8;
            let h = base as *mut u32;
            // 머리: magic, version, slot_count, slot_bytes, max_obj, obj_bytes, (u64 count @24), (u32 futex @32), pid @36, heartbeat @40, epoch @48
            let fresh = *h != MAGIC || *h.add(1) != VERSION;
            if fresh {
                std::ptr::write_bytes(base, 0, REGION_BYTES);
            }
            *h = MAGIC;
            *h.add(1) = VERSION;
            *h.add(2) = SLOTS as u32;
            *h.add(3) = SLOT_BYTES as u32;
            *h.add(4) = MAX_OBJ as u32;
            *h.add(5) = OBJ_BYTES as u32;
            *(base.add(36) as *mut u32) = std::process::id();
            let ep = &*(base.add(48) as *const std::sync::atomic::AtomicU32);
            ep.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let n = (*(base.add(24) as *const std::sync::atomic::AtomicU64)).load(std::sync::atomic::Ordering::SeqCst);
            Some(Shm { base, n })
        }
    }

    /// 한 장면의 결과를 다음 칸에 씀(seqlock: 쓰는 동안 홀수), count · futex 올리고 깨움
    pub fn publish(&mut self, t_frame: f64, q: &[f64; 6], rels: &[Rel]) {
        use std::sync::atomic::{AtomicI64, AtomicU32, AtomicU64, Ordering::*};
        self.n += 1;
        let n = self.n;
        unsafe {
            let s = self.base.add(HEAD_BYTES + ((n as usize) % SLOTS) * SLOT_BYTES);
            let seq = &*(s as *const AtomicU64);
            seq.store(2 * n - 1, SeqCst);
            std::sync::atomic::fence(SeqCst);
            // 칸 머리: seq u64 @0, t_ns i64 @8, t_frame f64 @16, n_obj u32 @24, pad, q f32[6] @32 (rad, 집게 0..1)
            *(s.add(8) as *mut i64) = mono_ns();
            *(s.add(16) as *mut f64) = t_frame;
            let k = rels.len().min(MAX_OBJ);
            *(s.add(24) as *mut u32) = k as u32;
            let qr = kin::rec_to_rad(q);
            for (i, v) in qr.iter().enumerate() {
                *(s.add(32 + 4 * i) as *mut f32) = *v as f32;
            }
            for (j, r) in rels.iter().take(k).enumerate() {
                let o = s.add(SLOT_HEAD + j * OBJ_BYTES);
                std::ptr::write_bytes(o, 0, OBJ_BYTES);
                // 물체: id u32 @0, source u8 @4(1 live, 2 memory), conf f32 @8, age_ms f32 @12, T f32[12] @16,
                // contacts f32[6] @64, approach f32[3] @88, closing f32[3] @100, width f32 @112, open f32 @116, name char[28] @120, tcp_target f32[3] @148
                *(o as *mut u32) = r.id;
                *o.add(4) = if r.source == "live" { 1 } else { 2 };
                *(o.add(8) as *mut f32) = r.conf as f32;
                *(o.add(12) as *mut f32) = r.age_ms as f32;
                let f = o.add(16) as *mut f32;
                for a in 0..3 {
                    for b in 0..4 {
                        *f.add(a * 4 + b) = r.t_go[a][b] as f32;
                    }
                }
                let f = o.add(64) as *mut f32;
                for a in 0..2 {
                    for b in 0..3 {
                        *f.add(a * 3 + b) = r.contacts[a][b] as f32;
                    }
                }
                for b in 0..3 {
                    *(o.add(88 + 4 * b) as *mut f32) = r.approach[b] as f32;
                    *(o.add(100 + 4 * b) as *mut f32) = r.closing_axis[b] as f32;
                }
                *(o.add(112) as *mut f32) = r.width as f32;
                *(o.add(116) as *mut f32) = r.open as f32;
                let nb = r.name.as_bytes();
                std::ptr::copy_nonoverlapping(nb.as_ptr(), o.add(120), nb.len().min(27));
                for b in 0..3 {
                    *(o.add(148 + 4 * b) as *mut f32) = r.tcp_target[b] as f32;
                }
            }
            std::sync::atomic::fence(SeqCst);
            seq.store(2 * n, SeqCst);
            (*(self.base.add(24) as *const AtomicU64)).store(n, SeqCst);
            (*(self.base.add(40) as *const AtomicI64)).store(mono_ns(), SeqCst);
            let fx = &*(self.base.add(32) as *const AtomicU32);
            fx.fetch_add(1, SeqCst);
            libc::syscall(libc::SYS_futex, self.base.add(32) as *const u32, libc::FUTEX_WAKE, i32::MAX, 0usize, 0usize, 0);
        }
    }
}

fn tr(m: &M3) -> M3 {
    [[m[0][0], m[1][0], m[2][0]], [m[0][1], m[1][1], m[2][1]], [m[0][2], m[1][2], m[2][2]]]
}

// ---- 검증: 집기 직전 장면들의 상대 좌표 vs 실제로 집은 자리(데모 집게가 닫힌 순간의 FK) ----

struct EvFrame {
    t: f64,
    q: [f64; 6],
    grip: f64,
    rel: Option<Rel>,
}

#[derive(Default)]
pub struct GraspEval {
    ep: Option<usize>,
    frames: Vec<EvFrame>,
    /// (출처, 에피소드, 집기 전 초, 위치 오차 mm, 닫는 축 오차 °)
    rows: Vec<(&'static str, usize, f64, f64, f64)>,
    /// 출처별 위치 차이 벡터 합(집게 틀, 예측 − 실제)과 개수: 일정한 기준점 차이 확인용
    dsum: std::collections::HashMap<&'static str, ([f64; 3], usize)>,
}

impl GraspEval {
    pub fn frame(&mut self, it: &crate::source::Item, t: f64, mem: &memory::Memory, rels: &[Rel]) {
        let Some((ep, ctr, _, _)) = it.gt else { return };
        if self.ep != Some(ep) {
            self.flush(mem);
            self.ep = Some(ep);
        }
        // 지우개 = 정답 중심에 가장 가까운 굳은 물체(4 cm 안)
        let id = mem
            .objects
            .iter()
            .filter(|o| o.confirmed)
            .map(|o| (o.id, ((o.pos[0] - ctr[0]).powi(2) + (o.pos[1] - ctr[1]).powi(2)).sqrt()))
            .filter(|x| x.1 < 0.04)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|x| x.0);
        let rel = id.and_then(|id| rels.iter().find(|r| r.id == id).cloned());
        self.frames.push(EvFrame { t, q: it.state, grip: it.state[5], rel });
    }

    fn flush(&mut self, mem: &memory::Memory) {
        let f = std::mem::take(&mut self.frames);
        let Some(ep) = self.ep else { return };
        // 집은 순간: 열려 있다가(≥ 0.6) 처음 0.45 아래로
        let mut open = false;
        let mut kg = None;
        for (k, x) in f.iter().enumerate() {
            if x.grip >= 0.6 {
                open = true;
            } else if open && x.grip < 0.45 {
                kg = Some(k);
                break;
            }
        }
        let Some(kg) = kg else { return };
        let g_grasp = mem.robot.tcp(&kin::rec_to_rad(&f[kg].q));
        for x in &f[..kg] {
            let dt = f[kg].t - x.t;
            if !(0.05..=1.5).contains(&dt) {
                continue;
            }
            let Some(r) = &x.rel else { continue };
            if r.width <= 0.0 {
                continue;
            }
            let g = mem.robot.tcp(&kin::rec_to_rad(&x.q));
            let a = mul(&inv(&g), &g_grasp);
            let mid = r.tcp_target;
            // 위치: 위에서 본 오차(접근 축 x 를 뺀 y · z 면) — 집는 높이는 사람 데모마다 달라 따로 보지 않음
            let d = kin::sub(mid, a.p);
            let e = self.dsum.entry(r.source).or_insert(([0.0; 3], 0));
            e.0 = kin::add(e.0, d);
            e.1 += 1;
            let pos_mm = (d[1] * d[1] + d[2] * d[2]).sqrt() * 1e3;
            let act_close = [a.r[0][2], a.r[1][2], a.r[2][2]];
            let c = kin::dot(kin::unit(r.closing_axis), act_close).abs().min(1.0);
            self.rows.push((r.source, ep, dt, pos_mm, c.acos().to_degrees()));
        }
    }

    pub fn report(&mut self, mem: &memory::Memory) -> serde_json::Value {
        self.flush(mem);
        let mut out = serde_json::Map::new();
        for src in ["live", "memory"] {
            let mut p: Vec<f64> = self.rows.iter().filter(|r| r.0 == src).map(|r| r.3).collect();
            let mut a: Vec<f64> = self.rows.iter().filter(|r| r.0 == src).map(|r| r.4).collect();
            let eps: std::collections::BTreeSet<usize> = self.rows.iter().filter(|r| r.0 == src).map(|r| r.1).collect();
            p.sort_by(|x, y| x.total_cmp(y));
            a.sort_by(|x, y| x.total_cmp(y));
            let q = |v: &[f64], f: f64| if v.is_empty() { f64::NAN } else { (v[((v.len() - 1) as f64 * f) as usize] * 10.0).round() / 10.0 };
            let mean = self.dsum.get(src).map(|(v, n)| v.map(|x| (x / *n as f64 * 1e4).round() / 10.0)).unwrap_or([f64::NAN; 3]);
            out.insert(
                src.into(),
                serde_json::json!({"mean_offset_mm_xyz": mean, "frames": p.len(), "episodes": eps.len(), "pos_mm_p50": q(&p, 0.5), "pos_mm_p90": q(&p, 0.9), "axis_deg_p50": q(&a, 0.5), "axis_deg_p90": q(&a, 0.9)}),
            );
        }
        serde_json::Value::Object(out)
    }
}
