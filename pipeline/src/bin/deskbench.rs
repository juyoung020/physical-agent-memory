//! `deskbench <gt.txt> <기억 폴더> <스트림.mmf> <시퀀스 폴더>`: 실물 책상 변화 벤치(docs/dynamic_bench.md)의 손으로 쓴 정답을
//! Dynamic Object Mapping Benchmark 도구가 읽는 정답 폴더로 바꾼다.
//!
//! - 스트림: 기록한 팔 스트림(MMF1, `pam-arm --live --out`): 장면마다 컬러 · 깊이를 rgb/ · depth/ PNG 로 쓴다(장면 시각으로 맞춤).
//! - 기억 폴더: 그 스트림을 재생한 `ondevice` 결과. 장면 표 `frames.csv`(frame,stamp_ns,t) · `poses.txt`(TUM, 광학 카메라 → 팔 틀)
//!   · `intrinsics.json` · `map_timeline.csv`(제출).
//! - 정답(gt.txt, mm · 도 · 유닉스 초): `desk_z` · `lap1_end` · `object` · `move` · `swap` · `remove` · `add` 줄(문서에 형식).
//! - 쓰는 것: metadata.json · objects.csv · object_poses.csv · changes.csv · frames.csv · poses.txt · intrinsics.json ·
//!   instance/<장면>.png(정답 상자를 장면 카메라로 그린 물체 번호 그림: 채점기의 "잘 본 물체" 판정용).
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

type V3 = [f64; 3];

#[derive(Clone)]
struct Obj {
    class: String,
    size: V3,
    /// 처음(바퀴 1) 자리 · 방향(rad) · 있음
    xy: [f64; 2],
    yaw: f64,
    present: bool,
}

/// 바뀜 하나: (종류, 물체들, 시작 · 끝 시각 s, 옮길 자리 · 방향)
struct Change {
    kind: &'static str,
    ids: Vec<u32>,
    t0: f64,
    t1: f64,
    to: Vec<([f64; 2], f64)>,
}

fn fail(e: &str) -> ! {
    eprintln!("deskbench: {e}");
    std::process::exit(2)
}

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let [gt, mem, mmf, out] = [0, 1, 2, 3].map(|i| v.get(i).cloned().unwrap_or_else(|| fail("deskbench <gt.txt> <기억 폴더> <스트림.mmf> <시퀀스 폴더>")));
    let (mem, out) = (Path::new(&mem), Path::new(&out));
    // 장면 표(기억 폴더): 장면 번호, 상대 시각 ns, 유닉스 시각 s
    let ft = std::fs::read_to_string(mem.join("frames.csv")).unwrap_or_else(|e| fail(&format!("frames.csv: {e}")));
    let frames: Vec<(usize, i64, f64)> = ft.lines().skip(1).filter_map(|l| {
        let c: Vec<&str> = l.split(',').collect();
        Some((c.first()?.parse().ok()?, c.get(1)?.parse().ok()?, c.get(2)?.parse().ok()?))
    }).collect();
    if frames.is_empty() {
        fail("frames.csv 가 비었다");
    }
    let t0 = frames[0].2 - frames[0].1 as f64 * 1e-9;
    let ns = |t: f64| ((t - t0) * 1e9).round() as i64;
    let poses: Vec<Vec<f64>> = std::fs::read_to_string(mem.join("poses.txt")).unwrap_or_else(|e| fail(&format!("poses.txt: {e}")))
        .lines().filter(|l| !l.starts_with('#')).map(|l| l.split_whitespace().filter_map(|x| x.parse().ok()).collect()).filter(|x: &Vec<f64>| x.len() == 8).collect();
    let intr: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(mem.join("intrinsics.json")).unwrap_or_else(|e| fail(&format!("intrinsics.json: {e}")))).unwrap();
    let k = ["fx", "fy", "cx", "cy", "width", "height"].map(|n| intr[n].as_f64().unwrap_or_else(|| fail(&format!("intrinsics.json: {n}"))));

    // 정답 읽기
    let text = std::fs::read_to_string(&gt).unwrap_or_else(|e| fail(&format!("{gt}: {e}")));
    let (mut objs, mut changes, mut desk_z, mut lap1) = (BTreeMap::<u32, Obj>::new(), vec![], None, None);
    for (n, l) in text.lines().enumerate() {
        let w: Vec<&str> = l.split('#').next().unwrap().split_whitespace().collect();
        if w.is_empty() {
            continue;
        }
        let bad = || -> ! { fail(&format!("{gt}:{}: {l}", n + 1)) };
        let f = |i: usize| -> f64 { w.get(i).and_then(|x| x.parse().ok()).unwrap_or_else(|| bad()) };
        let id = |i: usize| -> u32 { w.get(i).and_then(|x| x.parse().ok()).unwrap_or_else(|| bad()) };
        let obj = |i: usize, present: bool| Obj { class: w.get(i).unwrap_or_else(|| bad()).to_string(), size: [f(i + 1), f(i + 2), f(i + 3)].map(|x| x / 1000.0), xy: [f(i + 4) / 1000.0, f(i + 5) / 1000.0], yaw: f(i + 6).to_radians(), present };
        match w[0] {
            "desk_z" => desk_z = Some(f(1) / 1000.0),
            "lap1_end" => lap1 = Some(f(1)),
            "object" => {
                objs.insert(id(1), obj(2, true));
            }
            "add" => {
                objs.insert(id(1), obj(2, false));
                changes.push(Change { kind: "added", ids: vec![id(1)], t0: f(9), t1: f(9), to: vec![([f(6) / 1000.0, f(7) / 1000.0], f(8).to_radians())] });
            }
            "move" => changes.push(Change { kind: "moved", ids: vec![id(1)], t0: f(5), t1: f(6), to: vec![([f(2) / 1000.0, f(3) / 1000.0], f(4).to_radians())] }),
            "swap" => changes.push(Change { kind: "swapped", ids: vec![id(1), id(2)], t0: f(3), t1: f(4), to: vec![] }),
            "remove" => changes.push(Change { kind: "removed", ids: vec![id(1)], t0: f(2), t1: f(2), to: vec![] }),
            _ => bad(),
        }
    }
    let desk_z = desk_z.unwrap_or_else(|| fail("desk_z 줄이 없다(책상 높이 mm)"));
    let lap1 = lap1.unwrap_or_else(|| fail("lap1_end 줄이 없다"));
    let lap1_frame = frames.iter().rev().find(|f| f.2 <= lap1).map_or(0, |f| f.0);
    changes.sort_by(|a, b| a.t0.total_cmp(&b.t0));

    // 물체 자세 흐름: 처음 상태 + 바뀜마다(손으로 옮김은 t0 → t1 곧게, 장면마다 한 줄)
    let pose = |o: &Obj, xy: [f64; 2], yaw: f64| -> [f64; 7] { [xy[0], xy[1], desk_z + o.size[2] / 2.0, 0.0, 0.0, (yaw / 2.0).sin(), (yaw / 2.0).cos()] };
    let mut cur: BTreeMap<u32, ([f64; 2], f64, bool)> = objs.iter().map(|(&i, o)| (i, (o.xy, o.yaw, o.present))).collect();
    let mut rows: Vec<(i64, u32, bool, [f64; 7])> = objs.iter().map(|(&i, o)| (0, i, o.present, pose(o, o.xy, o.yaw))).collect();
    let mut ch_csv = String::from("change_id,type,instance_ids,t_start_ns,t_end_ns,from_pose,to_pose,in_view,first_observable_ns\n");
    let cell = |p: &[f64; 7]| p.iter().map(|x| format!("{x:.6}")).collect::<Vec<_>>().join(" ");
    for (ci, c) in changes.iter().enumerate() {
        let targets: Vec<(u32, [f64; 2], f64)> = match c.kind {
            "swapped" => {
                let (a, b) = (c.ids[0], c.ids[1]);
                vec![(a, cur[&b].0, cur[&a].1), (b, cur[&a].0, cur[&b].1)]
            }
            "removed" => vec![(c.ids[0], cur[&c.ids[0]].0, cur[&c.ids[0]].1)],
            _ => vec![(c.ids[0], c.to[0].0, c.to[0].1)],
        };
        let from: Vec<[f64; 7]> = c.ids.iter().map(|i| pose(&objs[i], cur[i].0, cur[i].1)).collect();
        let to: Vec<[f64; 7]> = targets.iter().map(|(i, xy, yaw)| pose(&objs[i], *xy, *yaw)).collect();
        let in_view = c.t1 > c.t0;
        if in_view {
            // 옮기는 동안 장면마다 한 줄(곧게 · 고르게)
            for f in frames.iter().filter(|f| f.2 > c.t0 && f.2 < c.t1) {
                let s = (f.2 - c.t0) / (c.t1 - c.t0);
                for (j, (i, _, _)) in targets.iter().enumerate() {
                    let p: [f64; 7] = std::array::from_fn(|q| if q < 3 { from[j][q] + (to[j][q] - from[j][q]) * s } else { to[j][q] });
                    rows.push((ns(f.2), *i, true, p));
                }
            }
        }
        for (j, (i, xy, yaw)) in targets.iter().enumerate() {
            let present = c.kind != "removed";
            rows.push((ns(c.t1), *i, present, to[j]));
            cur.insert(*i, (*xy, *yaw, present));
        }
        let ids = c.ids.iter().map(u32::to_string).collect::<Vec<_>>().join(";");
        let fp = if c.kind == "added" { String::new() } else { from.iter().map(cell).collect::<Vec<_>>().join(";") };
        let tp = if c.kind == "removed" { String::new() } else { to.iter().map(cell).collect::<Vec<_>>().join(";") };
        writeln!(ch_csv, "{},{},{ids},{},{},{fp},{tp},{},", ci + 1, c.kind, ns(c.t0), ns(c.t1), in_view as u8).unwrap();
    }
    rows.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));

    for d in ["instance", "rgb", "depth"] {
        std::fs::create_dir_all(out.join(d)).unwrap_or_else(|e| fail(&e.to_string()));
    }
    write_images(Path::new(&mmf), &frames, out);
    let mut oc = String::from("instance_id,class,prim_path,movable,size_x,size_y,size_z\n");
    for (i, o) in &objs {
        writeln!(oc, "{i},{},/desk/{i},1,{:.4},{:.4},{:.4}", o.class, o.size[0], o.size[1], o.size[2]).unwrap();
    }
    let mut pc = String::from("stamp_ns,instance_id,present,tx,ty,tz,qx,qy,qz,qw\n");
    for (t, i, pr, p) in &rows {
        writeln!(pc, "{t},{i},{},{}", *pr as u8, p.iter().map(|x| format!("{x:.6}")).collect::<Vec<_>>().join(",")).unwrap();
    }
    let mut fc = String::from("frame,stamp_ns,rgb,depth,instance\n");
    let mut pt = String::from("# timestamp_s tx ty tz qx qy qz qw (arm frame <- camera optical frame)\n");
    for (f, p) in frames.iter().zip(&poses) {
        writeln!(fc, "{0},{1},rgb/{0:06}.png,depth/{0:06}.png,instance/{0:06}.png", f.0, f.1).unwrap();
        writeln!(pt, "{:.9} {}", f.1 as f64 * 1e-9, p[1..].iter().map(|x| format!("{x:.9}")).collect::<Vec<_>>().join(" ")).unwrap();
    }
    let meta = serde_json::json!({
        "format_version": "0", "scene": "pam-desk", "scenario_sha1": format!("{:040x}", fnv(text.as_bytes())), "generator_version": "deskbench 1",
        "coordinate_frames": {"world": "SO-101 arm base frame, Z up, metres", "camera_pose": "poses.txt: TUM, camera optical frame (x right, y down, z forward) in the arm frame"},
        "lap1_end_frame": lap1_frame, "min_visible_px": 400, "t0_unix_s": t0,
    });
    let w = |n: &str, s: &str| std::fs::write(out.join(n), s).unwrap_or_else(|e| fail(&format!("{n}: {e}")));
    w("metadata.json", &serde_json::to_string_pretty(&meta).unwrap());
    w("objects.csv", &oc);
    w("object_poses.csv", &pc);
    w("changes.csv", &ch_csv);
    w("frames.csv", &fc);
    w("poses.txt", &pt);
    w("intrinsics.json", &serde_json::to_string_pretty(&intr).unwrap());

    // 물체 번호 그림: 장면 시각의 물체 상자(자세 흐름의 마지막 줄 ≤ t)를 장면 카메라로 그림(가장 가까운 상자)
    let (wd, ht) = (k[4] as usize, k[5] as usize);
    frames.par_iter().zip(poses.par_iter()).for_each(|(f, p)| {
        let mut st: BTreeMap<u32, (bool, [f64; 7])> = BTreeMap::new();
        for r in rows.iter().take_while(|r| r.0 <= f.1) {
            st.insert(r.1, (r.2, r.3));
        }
        let (c, rw) = ([p[1], p[2], p[3]], quat_m([p[4], p[5], p[6], p[7]]));
        let mut img = vec![0u16; wd * ht];
        let mut zb = vec![f64::INFINITY; wd * ht];
        for (&i, &(pr, b)) in &st {
            if !pr {
                continue;
            }
            draw_box(&mut img, &mut zb, wd, ht, &k, c, &rw, &b, objs[&i].size, i as u16);
        }
        let png = image::ImageBuffer::<image::Luma<u16>, _>::from_raw(wd as u32, ht as u32, img).unwrap();
        png.save(out.join(format!("instance/{:06}.png", f.0))).unwrap_or_else(|e| fail(&e.to_string()));
    });
    eprintln!("deskbench: 장면 {} · 물체 {} · 바뀜 {} · 바퀴 1 끝 장면 {lap1_frame} → {}", frames.len(), objs.len(), changes.len(), out.display());
}

/// 스트림의 장면마다 컬러(rgb/<장면>.png) · 깊이(depth/<장면>.png, u16 mm): 장면 표의 시각(t)과 같은 장면만
fn write_images(mmf: &Path, frames: &[(usize, i64, f64)], out: &Path) {
    let f = std::fs::File::open(mmf).unwrap_or_else(|e| fail(&format!("{}: {e}", mmf.display())));
    let mut rd = slam::stream::Reader::new(std::io::BufReader::with_capacity(1 << 22, f));
    let mut n = 0usize;
    while let Some(fr) = rd.recv() {
        if fr.arm_only || fr.reset || !fr.graph.is_empty() || fr.width == 0 {
            continue;
        }
        let i = frames.partition_point(|x| x.2 < fr.t - 5e-7);
        let Some(&(idx, _, _)) = frames.get(i).filter(|x| (x.2 - fr.t).abs() < 5e-6) else { continue };
        let (w, h) = (fr.width, fr.height);
        let mut rgb = fr.color;
        if !fr.color_is_rgb {
            rgb.chunks_exact_mut(3).for_each(|p| p.swap(0, 2));
        }
        let mm: Vec<u16> = fr.depth.iter().map(|&d| (d as f64 * 1000.0 / fr.depth_per_m as f64).round().min(65535.0) as u16).collect();
        image::RgbImage::from_raw(w, h, rgb).unwrap().save(out.join(format!("rgb/{idx:06}.png"))).unwrap_or_else(|e| fail(&e.to_string()));
        image::ImageBuffer::<image::Luma<u16>, _>::from_raw(w, h, mm).unwrap().save(out.join(format!("depth/{idx:06}.png"))).unwrap_or_else(|e| fail(&e.to_string()));
        n += 1;
    }
    if n != frames.len() {
        eprintln!("deskbench: 스트림 장면 {n} 개만 장면 표({})와 맞음", frames.len());
    }
}

/// 사원수 [x y z w] → 회전 행렬
fn quat_m(q: [f64; 4]) -> [[f64; 3]; 3] {
    let [x, y, z, w] = q;
    [[1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)], [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)], [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)]]
}

/// 물체 상자(자세 b = 중심 + z 축 방향, 크기 s)를 카메라(자리 c, 광학 → 세계 회전 rw)로 그림: 화소마다 광선 · 상자 교차(slab), 가까운 것만
#[allow(clippy::too_many_arguments)]
fn draw_box(img: &mut [u16], zb: &mut [f64], w: usize, h: usize, k: &[f64; 6], c: V3, rw: &[[f64; 3]; 3], b: &[f64; 7], s: V3, id: u16) {
    let ro = quat_m([b[3], b[4], b[5], b[6]]);
    // 세계 → 상자 틀: p_box = roᵀ (p − 중심)
    let to_box = |v: V3| -> V3 { std::array::from_fn(|j| (0..3).map(|i| ro[i][j] * v[i]).sum()) };
    let oc = to_box([c[0] - b[0], c[1] - b[1], c[2] - b[2]]);
    let half = s.map(|x| x / 2.0);
    // 그릴 화소 범위: 모서리 8 개를 투영한 사각형(카메라 뒤 모서리가 있으면 화면 전체)
    let (mut u0, mut u1, mut v0, mut v1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for n in 0..8 {
        let lc: V3 = std::array::from_fn(|j| if n >> j & 1 == 1 { half[j] } else { -half[j] });
        let pw: V3 = std::array::from_fn(|i| b[i] + (0..3).map(|j| ro[i][j] * lc[j]).sum::<f64>());
        let d = [pw[0] - c[0], pw[1] - c[1], pw[2] - c[2]];
        let pc: V3 = std::array::from_fn(|j| (0..3).map(|i| rw[i][j] * d[i]).sum());
        if pc[2] <= 0.01 {
            (u0, u1, v0, v1) = (0.0, w as f64, 0.0, h as f64);
            break;
        }
        let (u, v) = (k[0] * pc[0] / pc[2] + k[2], k[1] * pc[1] / pc[2] + k[3]);
        (u0, u1, v0, v1) = (u0.min(u), u1.max(u), v0.min(v), v1.max(v));
    }
    let (ua, ub) = (u0.floor().max(0.0) as usize, (u1.ceil().max(0.0) as usize).min(w));
    let (va, vb) = (v0.floor().max(0.0) as usize, (v1.ceil().max(0.0) as usize).min(h));
    for y in va..vb {
        for x in ua..ub {
            let dc = [(x as f64 - k[2]) / k[0], (y as f64 - k[3]) / k[1], 1.0];
            let dw: V3 = std::array::from_fn(|i| (0..3).map(|j| rw[i][j] * dc[j]).sum());
            let d = to_box(dw);
            let (mut tn, mut tf) = (0.0f64, f64::INFINITY);
            for j in 0..3 {
                if d[j].abs() < 1e-12 {
                    if oc[j].abs() > half[j] {
                        tf = -1.0;
                    }
                    continue;
                }
                let (a, bb) = ((-half[j] - oc[j]) / d[j], (half[j] - oc[j]) / d[j]);
                tn = tn.max(a.min(bb));
                tf = tf.min(a.max(bb));
            }
            // 광선 매개변수 = 광축 깊이(방향의 z 성분이 1)
            if tf >= tn && tn > 0.0 && tn < zb[y * w + x] {
                zb[y * w + x] = tn;
                img[y * w + x] = id;
            }
        }
    }
}

/// 정답 파일 지문(64 비트 FNV-1a, 40 자리 16 진으로 채움)
fn fnv(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf29ce484222325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100000001b3))
}
