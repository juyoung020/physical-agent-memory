//! 속도 측정: SO-101 + 책상 + 자유 물체 N 개(상자 · 볼록 메시 반반).
//!   bench <real_desk.xml> [N=30] [steps=2000]
//! 물체를 책상 위에 격자로 놓고 팔은 목표 관절값을 따라간다. 단계당 µs 와 재컴파일 시간을 찍는다.

use pam_physics::api::{FreeBody, Shape};
use pam_physics::{Data, Model};
use std::time::Instant;

/// 결정적 의사난수 (xorshift)
struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

pub fn objects(n: usize) -> Vec<FreeBody> {
    let mut r = Rng(0x9e3779b97f4a7c15);
    let mut out = Vec::new();
    for i in 0..n {
        let (gx, gy) = ((i % 6) as f64, (i / 6) as f64);
        let pos = [0.12 + 0.06 * gx, -0.15 + 0.06 * gy, 0.03];
        let shape = if i % 2 == 0 {
            Shape::Box([0.01 + 0.01 * r.f(), 0.01 + 0.01 * r.f(), 0.008 + 0.01 * r.f()])
        } else {
            // 불규칙한 볼록 점 집합 (24점, 지름 약 3 cm)
            let mut p = Vec::new();
            for k in 0..24 {
                let a = 2.0 * std::f64::consts::PI * k as f64 / 12.0;
                let z = if k < 12 { -0.01 } else { 0.012 };
                let rr = 0.012 + 0.005 * r.f();
                p.extend([(rr * a.cos()) as f32, (rr * a.sin()) as f32, (z + 0.002 * r.f()) as f32]);
            }
            Shape::Convex(p)
        };
        let mut fb = FreeBody::new(&format!("obj{i}"), shape, pos, 0.02 + 0.03 * r.f());
        fb.condim = 4;
        out.push(fb);
    }
    out
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let xml = a.get(1).map(|s| s.as_str()).unwrap_or("/home/juyoung/skillarm/models/so101/real_desk.xml");
    let n: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(30);
    let steps: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(2000);
    let t0 = Instant::now();
    let base = Model::from_mjcf(xml).unwrap();
    let t_load = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let m = base.with_free_bodies(&objects(n)).unwrap();
    let t_rebuild = t1.elapsed().as_secs_f64();
    let t2 = Instant::now();
    let m2 = m.with_free_body(&FreeBody::new("extra", Shape::Box([0.01, 0.01, 0.01]), [0.3, 0.2, 0.03], 0.02)).unwrap();
    let t_add1 = t2.elapsed().as_secs_f64();
    drop(m2);
    let mut d = Data::new(&m);
    let ctrl = [0.3, -0.6, 0.8, 0.9, 0.2, 0.6];
    d.ctrl.copy_from_slice(&ctrl);
    // 물체가 내려앉게
    for _ in 0..200 {
        d.step(&m);
    }
    let t = Instant::now();
    let mut ncon = 0;
    for _ in 0..steps {
        d.step(&m);
        ncon += d.ncon();
    }
    let us = t.elapsed().as_secs_f64() * 1e6 / steps as f64;
    let h: f64 = d.qpos.iter().map(|x| x.abs()).sum();
    println!("nbody={} nv={} ngeom={} | 읽기 {:.0} ms, {n}개 재컴파일 {:.1} ms, 1개 추가 {:.1} ms", m.nbody, m.nv, m.ngeom, t_load * 1e3, t_rebuild * 1e3, t_add1 * 1e3);
    println!("{steps} 단계: {us:.1} µs/step, 평균 접촉 {:.1}, |qpos| 합 {h:.12}", ncon as f64 / steps as f64);
}
