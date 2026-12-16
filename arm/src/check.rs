//! `pam-arm check <장면> <기억 폴더 | view.json> [--floor-z m]`: 물체 기억을 시뮬 장면의 진짜 물체와 맞춰 본다.
//! 진짜 물체마다 가로 거리 0.08 m 안에서 가장 가까운 기억 물체를 짝짓고(한 기억 물체는 한 번만), 위치 · 크기 오차와 붙은 이름을 낸다.
//! 기억 좌표는 바닥 높이 원점(ondevice `--floor-z`)만큼 z 가 옮겨져 있어 되돌린다.
use crate::sim;
use std::path::Path;

const MATCH_M: f64 = 0.08;

pub fn run(scene: &Path, mem: &Path, floor_z: f64) -> Result<serde_json::Value, String> {
    let sc = sim::load_scene(scene)?;
    let vp = if mem.is_dir() { mem.join("view.json") } else { mem.to_path_buf() };
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&vp).map_err(|e| format!("{}: {e}", vp.display()))?).map_err(|e| e.to_string())?;
    let objs: Vec<(u64, String, [f64; 3], [f64; 3], serde_json::Value)> = v["objects"]
        .as_array()
        .ok_or("view.json 에 objects 없음")?
        .iter()
        .filter(|o| o["state"].as_str() != Some("gone"))
        .filter_map(|o| {
            let a = |k: &str| -> Option<[f64; 3]> { let x = o[k].as_array()?; Some([x[0].as_f64()?, x[1].as_f64()?, x[2].as_f64()?]) };
            let p = a("pos")?;
            Some((o["id"].as_u64()?, o["name"].as_str().unwrap_or("").to_string(), [p[0], p[1], p[2] + floor_z], a("extent")?, o.clone()))
        })
        .collect();
    // 가까운 쌍부터 짝짓기
    let mut pairs: Vec<(f64, usize, usize)> = vec![];
    for (i, t) in sc.objs.iter().enumerate() {
        for (j, o) in objs.iter().enumerate() {
            let d = ((t.center[0] - o.2[0]).powi(2) + (t.center[1] - o.2[1]).powi(2)).sqrt();
            if d < MATCH_M {
                pairs.push((d, i, j));
            }
        }
    }
    pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let (mut ti, mut oj) = (vec![None; sc.objs.len()], vec![false; objs.len()]);
    for (_, i, j) in pairs {
        if ti[i].is_none() && !oj[j] {
            ti[i] = Some(j);
            oj[j] = true;
        }
    }
    let mut rows = vec![];
    let (mut sxy, mut sz, mut n) = (0.0, 0.0, 0);
    // 가려진 부분 CD(짝지은 물체): 관측 점만 · 완성 모양
    let (mut h_obs, mut h_shape, mut n_shape, mut ms) = (vec![], vec![], 0usize, vec![]);
    let mem_dir = if mem.is_dir() { mem.to_path_buf() } else { mem.parent().unwrap_or(Path::new(".")).to_path_buf() };
    for (i, t) in sc.objs.iter().enumerate() {
        let row = match ti[i] {
            Some(j) => {
                let o = &objs[j];
                let exy = ((t.center[0] - o.2[0]).powi(2) + (t.center[1] - o.2[1]).powi(2)).sqrt();
                let ez = o.2[2] - t.center[2];
                (sxy, sz, n) = (sxy + exy, sz + ez.abs(), n + 1);
                let mut r = serde_json::json!({"truth": t.name, "id": o.0, "name": o.1, "xy_err_mm": exy * 1000.0, "z_err_mm": ez * 1000.0,
                    "extent_truth_mm": t.extent.map(|x| (x * 1000.0).round()), "extent_mem_mm": o.3.map(|x| (x * 1000.0).round())});
                if let Some(s) = crate::shapecheck::eval(t, &mem_dir, &o.4, floor_z) {
                    if let Some(x) = s["hid_obs_mm"].as_f64() {
                        h_obs.push(x);
                    }
                    if let Some(x) = s["hid_shape_mm"].as_f64() {
                        h_shape.push(x);
                        n_shape += 1;
                    } else if let Some(x) = s["hid_obs_mm"].as_f64() {
                        // 모양 없는 물체는 기억이 가진 관측 점 그대로(평균이 모양 있는 물체만 고르지 않게)
                        h_shape.push(x);
                    }
                    if let Some(x) = s["shape_ms"].as_f64() {
                        ms.push(x);
                    }
                    r["shape"] = s;
                }
                r
            }
            None => serde_json::json!({"truth": t.name, "id": null}),
        };
        rows.push(row);
    }
    let mean = |v: &[f64]| if v.is_empty() { serde_json::Value::Null } else { serde_json::json!(v.iter().sum::<f64>() / v.len() as f64) };
    ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let extra: Vec<serde_json::Value> = objs.iter().zip(&oj).filter(|(_, m)| !**m).map(|(o, _)| serde_json::json!({"id": o.0, "name": o.1, "pos": o.2})).collect();
    Ok(serde_json::json!({
        "found": n, "truth": sc.objs.len(), "extra": extra.len(),
        "mean_xy_err_mm": if n > 0 { sxy / n as f64 * 1000.0 } else { 0.0 },
        "mean_abs_z_err_mm": if n > 0 { sz / n as f64 * 1000.0 } else { 0.0 },
        "hidden_cd_obs_mm": mean(&h_obs), "hidden_cd_shape_mm": mean(&h_shape), "shaped": n_shape,
        "shape_ms_median": ms.get(ms.len() / 2).copied(), "shape_ms_max": ms.last().copied(),
        "objects": rows, "extra_objects": extra,
    }))
}

/// 사람이 읽는 표
pub fn print(j: &serde_json::Value) {
    println!("찾음 {}/{} · 남는 물체 {} · 가로 오차 평균 {:.0} mm · 높이 오차 평균 {:.0} mm",
        j["found"], j["truth"], j["extra"], j["mean_xy_err_mm"].as_f64().unwrap_or(0.0), j["mean_abs_z_err_mm"].as_f64().unwrap_or(0.0));
    let f1 = |v: &serde_json::Value| v.as_f64().map_or("-".into(), |x| format!("{x:.1}"));
    println!("가려진 부분 CD: 관측 점만 {} mm · 완성 모양 {} mm(모양 있는 물체 {}) · 완성 시간 중앙 {} ms(최대 {})",
        f1(&j["hidden_cd_obs_mm"]), f1(&j["hidden_cd_shape_mm"]), j["shaped"], f1(&j["shape_ms_median"]), f1(&j["shape_ms_max"]));
    for r in j["objects"].as_array().unwrap() {
        match r["id"].as_u64() {
            Some(id) => println!("  {:42} → #{id:<3} {:12} 가로 {:4.0} mm  높이 {:+5.0} mm  크기 {} / 진짜 {}  가려진 CD {} → {} mm",
                r["truth"].as_str().unwrap(), r["name"].as_str().unwrap(), r["xy_err_mm"].as_f64().unwrap(), r["z_err_mm"].as_f64().unwrap(),
                r["extent_mem_mm"], r["extent_truth_mm"], f1(&r["shape"]["hid_obs_mm"]), f1(&r["shape"]["hid_shape_mm"])),
            None => println!("  {:42} → 못 찾음", r["truth"].as_str().unwrap()),
        }
    }
    for e in j["extra_objects"].as_array().unwrap() {
        println!("  (남음) #{} {}", e["id"], e["name"].as_str().unwrap_or(""));
    }
}
