//! 기억 폴더의 물체 메시 치수: `mesh-gauge <기억 폴더>... [--rebuild] [--write]`
//! 물체마다 벽 두께 · 둘러싸인 빈 곳 지름 · 자른 넓이 · 가로세로 · 높이(mm)를 낸다.
//! --rebuild: 폴더의 완성 점 · 관측 점으로 지금 코드가 짠 메시를 잰다. --write: 그 메시를 폴더에 다시 쓴다(베낀 폴더에만: 뒤이어 `pam-arm check` 로 채점).
use infer::{gauge::gauge, mesh};
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (write, dirs) = (a.iter().any(|x| x == "--write"), a.iter().filter(|x| !x.starts_with("--")));
    let rebuild = write || a.iter().any(|x| x == "--rebuild");
    println!("map\tobject\tname\tpoints\twall\twall25\thole\tarea_cm2\tx\ty\tz\tkind\tround_share\topen\troundness\tms");
    for d in dirs {
        let dir = Path::new(d);
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("view.json"))?)?;
        for o in v["objects"].as_array().into_iter().flatten() {
            let read = |k: &str| o[k]["path"].as_str().and_then(|p| std::fs::read(dir.join(p)).ok()).and_then(|b| mesh::read_ply(&b));
            let (Some(old), Some(p)) = (read("mesh"), read("points")) else { continue };
            let (mut kind, mut ms, mut why) = ("-", 0.0, "-\t-\t-".to_string());
            let m = if rebuild {
                let shape = read("shape").map(|s| s.v).filter(|_| o["mesh"]["filled"] == true);
                // 밑: 폴더의 메시가 딛고 선 높이(지도의 책상은 원점에서 몇 mm 떨어져 있다)
                let desk = old.v.iter().fold(f32::MAX, |a, p| a.min(p[2]));
                let obs: Vec<_> = p.v.iter().copied().zip(p.c.iter().copied()).collect();
                let (mut h, t) = (mesh::Hist::default(), std::time::Instant::now());
                h.sure = true;
                let b = mesh::build_next(shape.as_deref(), &obs, Some(desk), false, &mut h);
                why = format!("{:.2}\t{:.2}\t{:.3}", h.vote[0], h.vote[1], h.round);
                match b {
                    Some(b) => {
                        (kind, ms) = (["", "revolution", "cells"][b.kind as usize], t.elapsed().as_secs_f64() * 1e3);
                        b.mesh
                    }
                    None => old,
                }
            } else {
                old
            };
            if write {
                std::fs::write(dir.join(o["mesh"]["path"].as_str().unwrap()), mesh::ply(&m))?;
            }
            let g = gauge(&m);
            let e = m.v.iter().fold(([f32::MAX; 3], [f32::MIN; 3]), |a, p| ([0, 1, 2].map(|k| a.0[k].min(p[k])), [0, 1, 2].map(|k| a.1[k].max(p[k]))));
            let e = [0, 1, 2].map(|k| (e.1[k] - e.0[k]) * 1e3);
            println!(
                "{}\tO{}\t{}\t{}\t{:.1}\t{:.1}\t{:.0}\t{:.1}\t{:.0}\t{:.0}\t{:.0}\t{kind}\t{}\t{ms:.0}",
                dir.file_name().unwrap_or_default().to_string_lossy(), o["id"], o["name"].as_str().unwrap_or("-"), p.v.len(), g.wall, g.wall_lo, g.hole, g.area, e[0], e[1], e[2], why
            );
        }
    }
    Ok(())
}
