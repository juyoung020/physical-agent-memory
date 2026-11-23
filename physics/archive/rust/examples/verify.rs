//! MuJoCo C 기준 덤프(refdump)와 비교한다.
//!   verify model <xml> <ref.txt>               컴파일된 모델 배열
//!   verify sim <xml> <scenario> <ref.txt> [csv] 시나리오의 dump 마다 상태 배열; csv 에 단계별 오차
//! 시나리오 명령은 refdump 와 같다: qpos i v | qvel i v | ctrl i v | step n | forward | dump

use pam_physics::{Data, Model};
use std::collections::HashMap;

type Rec = HashMap<String, Vec<f64>>;

fn read_ref(path: &str) -> Vec<(String, Rec)> {
    let txt = std::fs::read_to_string(path).expect("ref 파일");
    let mut out: Vec<(String, Rec)> = Vec::new();
    for line in txt.lines() {
        if let Some(t) = line.strip_prefix('#') {
            out.push((t.to_string(), HashMap::new()));
            continue;
        }
        let mut it = line.split(' ');
        let name = it.next().unwrap().to_string();
        let n: usize = it.next().unwrap().parse().unwrap();
        let v: Vec<f64> = it.take(n).map(|x| x.parse().unwrap()).collect();
        out.last_mut().unwrap().1.insert(name, v);
    }
    out
}

/// 상대 오차: |a-b| / max(|b|, scale)
fn cmp(name: &str, a: &[f64], b: &[f64], scale: f64) -> (f64, f64) {
    if a.len() != b.len() {
        println!("  {name:<22} 길이 다름 rust={} ref={}", a.len(), b.len());
        return (f64::INFINITY, f64::INFINITY);
    }
    let mut amax: f64 = 0.0;
    let mut rmax: f64 = 0.0;
    for (x, y) in a.iter().zip(b) {
        let e = (x - y).abs();
        amax = amax.max(e);
        rmax = rmax.max(e / y.abs().max(scale));
    }
    (amax, rmax)
}

fn model_cmp(xml: &str, refp: &str) {
    let m = Model::from_mjcf(xml).unwrap_or_else(|e| panic!("{e}"));
    let r = read_ref(refp);
    let rec = &r[0].1;
    println!("model {xml}: nq={} nv={} nbody={} ngeom={} nmesh={}", m.nq, m.nv, m.nbody, m.ngeom, m.nmesh);
    for (name, v) in m.fields() {
        match rec.get(name) {
            Some(b) => {
                let (a, rel) = cmp(name, &v, b, 1e-12);
                let mark = if a == 0.0 { "같음" } else if rel < 1e-12 { "≈" } else { "다름" };
                println!("  {name:<22} {mark}  n={} abs {a:.3e} rel {rel:.3e}", v.len());
            }
            None => println!("  {name:<22} 기준 없음"),
        }
    }
    for (k, v) in [("stat.meaninertia", m.stat.meaninertia)] {
        let _ = (k, v);
    }
}

fn sim_cmp(xml: &str, scen: &str, refp: &str, csv: Option<&str>) {
    let m = Model::from_mjcf(xml).unwrap_or_else(|e| panic!("{e}"));
    let mut d = Data::new(&m);
    let r = read_ref(refp);
    let dumps: Vec<&Rec> = r.iter().filter(|(t, _)| t == "data").map(|(_, x)| x).collect();
    let mut k = 0;
    let mut out = String::from("step,qpos_abs,qpos_rel,qvel_abs,qvel_rel\n");
    let mut nstep = 0;
    for line in std::fs::read_to_string(scen).unwrap().lines() {
        let t: Vec<&str> = line.split_whitespace().collect();
        if t.is_empty() || t[0].starts_with('#') {
            continue;
        }
        match t[0] {
            "qpos" => d.qpos[t[1].parse::<usize>().unwrap()] = t[2].parse().unwrap(),
            "qvel" => d.qvel[t[1].parse::<usize>().unwrap()] = t[2].parse().unwrap(),
            "ctrl" => d.ctrl[t[1].parse::<usize>().unwrap()] = t[2].parse().unwrap(),
            "step" => {
                for _ in 0..t[1].parse::<usize>().unwrap() {
                    d.step(&m);
                    nstep += 1;
                }
            }
            "forward" => d.forward(&m),
            "dump" => {
                let rec = dumps[k];
                k += 1;
                println!("dump {k} (t={:.4}, step {nstep}) ncon rust={} ref={} nefc rust={} ref={}", d.time, d.ncon(), rec["counts"][0], d.nefc, rec["counts"][4]);
                let mut row = vec![nstep as f64];
                for (name, v) in d.fields() {
                    if let Some(b) = rec.get(name) {
                        let (a, rel) = cmp(name, &v, b, 1e-9);
                        if name == "qpos" || name == "qvel" {
                            row.push(a);
                            row.push(rel);
                        }
                        if a != 0.0 {
                            println!("  {name:<20} abs {a:.3e} rel {rel:.3e}");
                        }
                    }
                }
                out += &row.iter().map(|x| format!("{x:e}")).collect::<Vec<_>>().join(",");
                out += "\n";
            }
            _ => panic!("명령 {}", t[0]),
        }
    }
    if let Some(p) = csv {
        std::fs::write(p, out).unwrap();
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(|s| s.as_str()) {
        Some("model") => model_cmp(&a[2], &a[3]),
        Some("sim") => sim_cmp(&a[2], &a[3], &a[4], a.get(5).map(|s| s.as_str())),
        _ => eprintln!("verify model <xml> <ref> | verify sim <xml> <scenario> <ref> [csv]"),
    }
}
