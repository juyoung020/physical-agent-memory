//! 물: 장면 줄 `liquid <물체 번호> <알갱이 수> [반지름 mm]` 이 그 그릇 속을 작은 공 알갱이로 채운다.
//! 알갱이는 물리(physics/src/liquid.cpp, PBD)가 물리 한 단계(2 ms)마다 함께 돌린다: 알갱이끼리 · 물체 진짜 메쉬(컵 속 · 벽 · 입구) · 책상에 부딪힌다.
//! 물체는 자세만 넘긴다. 물은 그릇을 옆으로 밀지 않고, 그릇 속 알갱이 무게만 명령마다 그 가운데에 아래로 건다(drive Rig::water_weight).
//! 상태 = 알갱이마다 위치 3 + 속도 3(세계 m, m/s).
use super::geom::Shape;
use kin::V3;
use std::ffi::{c_int, c_void};
use std::path::Path;

unsafe extern "C" {
    fn pp_liquid_new(r: f64, desk_z: f64, desk: *const f64, floor_z: f64) -> *mut c_void;
    fn pp_liquid_destroy(l: *mut c_void);
    fn pp_liquid_add_body(l: *mut c_void, tris: *const f64, ntri: c_int) -> c_int;
    fn pp_liquid_step(l: *const c_void, n: c_int, st: *mut f64, tf: *const f64, dt: f64) -> c_int;
}

/// 기본 알갱이 반지름(m): 지름 5 mm
pub const R_DEFAULT: f64 = 0.0025;
/// 책상 밖으로 떨어진 알갱이가 멈추는 바닥 높이(m)
const FLOOR_Z: f64 = -0.75;

pub struct Liquid {
    raw: *mut c_void,
    /// 알갱이 반지름(m) · 수 · 처음 담긴 그릇
    pub r: f64,
    pub n: usize,
    pub src: usize,
}

// 모델(메쉬 격자)은 만든 뒤 읽기만 한다: 스레드마다 자기 상태로 같이 돌린다
unsafe impl Send for Liquid {}
unsafe impl Sync for Liquid {}

impl Drop for Liquid {
    fn drop(&mut self) {
        unsafe { pp_liquid_destroy(self.raw) };
    }
}

/// 장면 파일의 `liquid` 줄: (그릇 번호, 알갱이 수, 반지름 m)
pub fn spec(scene: &Path) -> Result<Option<(usize, usize, f64)>, String> {
    let t = std::fs::read_to_string(scene).map_err(|e| format!("{}: {e}", scene.display()))?;
    for line in t.lines() {
        let w: Vec<&str> = line.split_whitespace().collect();
        if w.first() == Some(&"liquid") {
            let num = |i: usize| w.get(i).and_then(|x| x.parse::<f64>().ok());
            let (Some(id), Some(n)) = (num(1), num(2)) else {
                return Err(format!("{}: liquid <object> <particles> [radius_mm]: {line}", scene.display()));
            };
            return Ok(Some((id as usize, n as usize, num(3).map_or(R_DEFAULT, |r| r / 1000.0))));
        }
    }
    Ok(None)
}

impl Liquid {
    /// meshes: 물체마다 삼각형(물체 틀 = 놓인 자리 세계)
    pub fn new(src: usize, n: usize, r: f64, desk_z: f64, desk: [f64; 4], meshes: &[Vec<[V3; 3]>]) -> Liquid {
        let raw = unsafe { pp_liquid_new(r, desk_z, desk.as_ptr(), FLOOR_Z) };
        for m in meshes {
            let flat: Vec<f64> = m.iter().flat_map(|t| t.iter().flatten().copied()).collect();
            unsafe { pp_liquid_add_body(raw, flat.as_ptr(), m.len() as c_int) };
        }
        Liquid { raw, r, n, src }
    }

    /// 한 단계: tf = 물체마다 12 칸(회전 행 우선 9 + 이동 3, 물체 틀 → 세계)
    pub fn step(&self, st: &mut [f64], tf: &[f64], dt: f64) {
        unsafe { pp_liquid_step(self.raw, self.n as c_int, st.as_mut_ptr(), tf.as_ptr(), dt) };
    }

    /// 그릇 속을 채운 처음 상태: 속 바닥부터 지름 간격 격자로 쌓고, 놓인 자리에서 0.6 s 가라앉힌다
    pub fn fill(&self, sh: &Shape, n_obj: usize) -> Result<Vec<f64>, String> {
        let h = sh.hollow.as_ref().ok_or(format!("liquid: object {} is not an open vessel", self.src))?;
        let (r, d) = (self.r, 2.0 * self.r);
        let k = (h.r_in / d).ceil() as i64;
        let mut st = Vec::with_capacity(self.n * 6);
        let mut z = h.floor_z + r + 0.0005;
        'fill: while st.len() < self.n * 6 {
            if z > h.rim_z - r {
                return Err(format!("liquid: {} particles of {:.1} mm do not fit in object {} (inner radius {:.0} mm, depth {:.0} mm)", self.n, r * 2000.0, self.src, h.r_in * 1000.0, (h.rim_z - h.floor_z) * 1000.0));
            }
            let rr = r_in_at(sh, z - r).unwrap_or(h.r_in) - r - 0.0008;
            for i in -k..=k {
                for j in -k..=k {
                    let (x, y) = (i as f64 * d, j as f64 * d);
                    if x * x + y * y <= rr * rr {
                        st.extend_from_slice(&[sh.c[0] + x, sh.c[1] + y, z, 0.0, 0.0, 0.0]);
                        if st.len() == self.n * 6 {
                            break 'fill;
                        }
                    }
                }
            }
            z += d;
        }
        let tf: Vec<f64> = (0..n_obj).flat_map(|_| [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]).collect();
        for _ in 0..300 {
            self.step(&mut st, &tf, 0.002);
        }
        st.chunks_mut(6).for_each(|p| p[3..].fill(0.0));
        Ok(st)
    }
}

/// 높이 z 의 안쪽 반지름: 단면(10 mm 마다) 사이를 잇고, 끝 밖이면 끝 값
fn r_in_at(sh: &Shape, z: f64) -> Option<f64> {
    let v: Vec<(f64, f64)> = sh.prof.iter().filter_map(|p| p.r_in.map(|r| (p.z, r))).collect();
    let k = v.partition_point(|x| x.0 <= z);
    match (k.checked_sub(1).and_then(|i| v.get(i)), v.get(k)) {
        (Some(a), Some(b)) => Some(a.1 + (b.1 - a.1) * (z - a.0) / (b.0 - a.0).max(1e-9)),
        (Some(a), None) => Some(a.1),
        (None, Some(b)) => Some(b.1),
        (None, None) => None,
    }
}

/// 물체 틀의 점 p(알갱이 가운데)가 그릇 속인가: 몸통 가운데에서 그 높이 안쪽 반지름 안, 속 바닥 ~ 테 높이
pub fn inside(sh: &Shape, p: V3) -> bool {
    let Some(h) = &sh.hollow else { return false };
    let (dx, dy) = (p[0] - sh.c[0], p[1] - sh.c[1]);
    let ri = r_in_at(sh, p[2]).unwrap_or(h.r_in) + 0.001;
    dx * dx + dy * dy <= ri * ri && p[2] >= h.floor_z - 0.003 && p[2] <= h.rim_z + 0.002
}
