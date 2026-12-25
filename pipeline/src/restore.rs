//! 재시작 뒤 기억 이어받기: `--out` 기억 폴더에 지난 실행이 남긴 view.json 이 있으면 물체(점 · 몸 · 사진 벡터 · 생김새 기록 · 사진 · 모양 · 메시 파일) · 맨바닥 칸 ·
//! 점 지도 청크 · 사건 기록을 읽어 들여 그 위에 이어 쌓는다. 팔 자세는 관절값(FK)이라 받침이 그대로면 옛 지도 좌표가 그대로 맞는다.
//! 읽어 온 물체는 다시 볼 때까지 확인 전(view.json `unconfirmed`), 그 물체 파일은 새로 낼 때까지 그대로 둔다.
use crate::{chunks, embed, maps, out, owned};
use std::path::Path;

/// 읽어 온 것: 물체 수 · 사건 기록(이어 쓸 바이트)
pub struct Restored {
    pub objects: usize,
    pub events: Vec<u8>,
}

/// 사건 기록에 나온 가장 큰 물체 번호 + 1
fn next_id(events: &[u8]) -> u32 {
    let ids = events.split(|&c| c == b'\n').filter_map(|l| serde_json::from_slice::<serde_json::Value>(l).ok()?["id"].as_u64());
    ids.max().map_or(0, |i| i as u32 + 1)
}

fn view(dir: &Path) -> Option<serde_json::Value> {
    serde_json::from_slice(&std::fs::read(dir.join("view.json")).ok()?).ok()
}

/// 기억을 읽기 전에: 물체 파일이나 view.json 이 있는데 view.json 을 못 읽으면(깨짐 · 없음) 폴더를 옆으로 옮기고 그 자리를 돌려줌.
/// 그대로 두면 빈 기억에서 시작한 첫 저장이 물체 파일을 모두 지운다
pub fn set_aside_unreadable(dir: &Path) -> Result<Option<std::path::PathBuf>, String> {
    let points = std::fs::read_dir(dir.join("objects")).into_iter().flatten().flatten().any(|e| e.file_name().to_string_lossy().ends_with("_points.ply"));
    if view(dir).is_some_and(|v| v["objects"].is_array()) || !(points || dir.join("view.json").exists()) {
        return Ok(None);
    }
    common::memdir::set_aside(dir, common::memdir::UNREADABLE).map(Some)
}

/// 리셋: 물체가 든 기억이면 폴더를 옆으로 옮겨 두고 그 자리를 돌려줌(빈 지도를 거듭 지운 것이 앞의 기억을 밀어내지 않게)
pub fn set_aside_reset(dir: &Path) -> Result<Option<std::path::PathBuf>, String> {
    if !view(dir).is_some_and(|v| v["objects"].as_array().is_some_and(|o| !o.is_empty())) {
        return Ok(None);
    }
    common::memdir::set_aside(dir, common::memdir::BEFORE_RESET).map(Some)
}

fn v3(v: &serde_json::Value) -> Option<[f64; 3]> {
    let a = v.as_array()?;
    Some([a.first()?.as_f64()?, a.get(1)?.as_f64()?, a.get(2)?.as_f64()?])
}

/// 점 PLY(common::img::ply 가 쓴 꼴: 머리 뒤 f32 × 3 + u8 × 3)
fn read_ply(b: &[u8]) -> Vec<([f32; 3], [u8; 3])> {
    let Some(end) = b.windows(11).position(|w| w == b"end_header\n") else { return vec![] };
    b[end + 11..].chunks_exact(15).map(|c| ([0, 1, 2].map(|k| f32::from_le_bytes(c[4 * k..4 * k + 4].try_into().unwrap())), [c[12], c[13], c[14]])).collect()
}

/// 물체들을 기억에 들이고, 그 물체 파일을 메모리 기억 폴더에도 올림(저장 때 지워지지 않고 뷰어가 바로 받게)
pub fn objects(dir: &Path, mem: &mut maps::Memory) -> Restored {
    let mut r = Restored { objects: 0, events: std::fs::read(dir.join("events.jsonl")).unwrap_or_default() };
    let Some(v) = view(dir) else { return r };
    let files: Vec<String> = std::fs::read_dir(dir.join("objects")).map_or_else(|_| vec![], |d| d.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect());
    for o in v["objects"].as_array().into_iter().flatten() {
        let (Some(id), Some(pos), Some(ext)) = (o["id"].as_u64(), v3(&o["pos"]), v3(&o["extent"])) else { continue };
        let id = id as u32;
        let pts = std::fs::read(dir.join(format!("objects/O{id}_points.ply"))).map(|b| read_ply(&b)).unwrap_or_default();
        if pts.is_empty() {
            continue;
        }
        let emb: Option<std::sync::Arc<[f32]>> = std::fs::read(dir.join(embed::rel_path(id)))
            .ok()
            .filter(|b| !b.is_empty() && b.len() % 4 == 0)
            .map(|b| b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<f32>>().into());
        if let Some(e) = &emb {
            embed::restore(id, e, o["emb_w"].as_f64().unwrap_or(1.0) as f32);
        }
        // 생김새 기록(DINOv3 프로토타입 · SigLIP2 · 본 방향): 옮겨짐 잇기 · 병합이 재시작 뒤에도 생김새로
        let gallery = std::fs::read(dir.join(format!("objects/O{id}_gallery.bin"))).map(|b| maps::gallery_from(&b)).unwrap_or_default();
        let mut saved = serde_json::Map::new();
        for k in ["rgbd", "shape", "mesh", "emb"] {
            if !o[k].is_null() {
                saved.insert(k.into(), o[k].clone());
            }
        }
        mem.restore(id, o["state"].as_str().unwrap_or("seen"), pos, ext, o["n_obs"].as_u64().unwrap_or(0) as u32, o["score"].as_f64().unwrap_or(0.0) as f32,
            v3(&o["moved_from"]["pos"]), &pts, gallery, serde_json::Value::Object(saved));
        // 앞 실행의 면: 새 면을 짤 만큼 다시 볼 때까지 이 물체의 면
        if let Some(m) = std::fs::read(dir.join(format!("objects/O{id}_mesh.ply"))).ok().and_then(|b| infer::mesh::read_ply(&b)).filter(|m| !m.t.is_empty()) {
            mem.objs.last().unwrap().mesh_hist.lock().unwrap().last = Some(m);
        }
        if out::memory_only() {
            let pre = format!("O{id}_");
            for f in files.iter().filter(|f| f.starts_with(&pre)) {
                if let Ok(b) = std::fs::read(dir.join("objects").join(f)) {
                    out::write_direct(&dir.join("objects").join(f), b);
                }
            }
        }
        r.objects += 1;
    }
    mem.restored_done();
    // 맨바닥으로 본 칸: 재시작 뒤 새 자리에 나타난 물체도 '전에 비어 있던 자리'를 알게
    if let Ok(b) = std::fs::read(dir.join("bare.bin")) {
        mem.restore_bare(&b);
        if out::memory_only() {
            out::write_direct(&dir.join("bare.bin"), b);
        }
    }
    // 지난 기록에 나온 번호는 지워진 물체의 것도 다시 쓰지 않는다(사건 기록 · 이름이 다른 물체로 이어지지 않게)
    mem.next = mem.next.max(next_id(&r.events));
    r
}

/// 점 지도 청크(view.json scene_points.submap: 조각마다 [id, 판, 점 수, R 9 개, p 3 개], 조각 파일 c<id>.bin)를 지도에 들임. 들인 청크 수.
/// 옛 판 폴더는 들인 뒤 지운다(청크는 새 판 폴더에 다시 씀)
pub fn chunks(dir: &Path, cm: &mut chunks::ChunkMap) -> usize {
    let Some(v) = view(dir) else { return 0 };
    let sub = &v["scene_points"]["submap"];
    let (Some(d), Some(list)) = (sub["dir"].as_str(), sub["list"].as_array()) else { return 0 };
    let mut by: std::collections::BTreeMap<u32, ([[f64; 3]; 3], [f64; 3], Vec<[i16; 3]>, Vec<[u8; 3]>)> = Default::default();
    for e in list {
        let Some(a) = e.as_array().filter(|a| a.len() == 15) else { continue };
        let f: Vec<f64> = a.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect();
        let pid = f[0] as usize;
        let Ok(b) = std::fs::read(dir.join(d).join(format!("c{pid}.bin"))) else { continue };
        if b.len() < 4 {
            continue;
        }
        let n = u32::from_le_bytes(b[..4].try_into().unwrap()) as usize;
        if b.len() < 4 + 9 * n {
            continue;
        }
        let c = by.entry((pid / 256) as u32).or_insert_with(|| ([[f[3], f[4], f[5]], [f[6], f[7], f[8]], [f[9], f[10], f[11]]], [f[12], f[13], f[14]], vec![], vec![]));
        c.2.extend(b[4..4 + 6 * n].chunks_exact(6).map(|q| [0, 1, 2].map(|k| i16::from_le_bytes([q[2 * k], q[2 * k + 1]]))));
        c.3.extend(b[4 + 6 * n..4 + 9 * n].chunks_exact(3).map(|q| [q[0], q[1], q[2]]));
    }
    let n = by.len();
    for (id, (r, p, pts, col)) in by {
        cm.restore(id, r, p, pts, col);
    }
    out::remove_dir_all(&dir.join(d));
    n
}

/// 물체의 몸(점 지도 목록의 bodies: 물체가 가진 촘촘한 점, 물체 틀)을 들임: (몸 수, 점 수). [`chunks`] 처럼 옛 판 폴더는 들인 뒤 지운다
pub fn bodies(dir: &Path, b: &mut owned::Bodies) -> (usize, usize) {
    let Some(v) = view(dir) else { return (0, 0) };
    let sub = &v["scene_points"]["submap"]["bodies"];
    let Some(d) = sub["dir"].as_str() else { return (0, 0) };
    let mut n = (0, 0);
    for o in v["objects"].as_array().into_iter().flatten() {
        let (Some(id), Some(p)) = (o["id"].as_u64(), v3(&o["pose"]["p"])) else { continue };
        let Some(r) = o["pose"]["R"].as_array().filter(|a| a.len() == 3).and_then(|a| Some([v3(&a[0])?, v3(&a[1])?, v3(&a[2])?])) else { continue };
        let Some(pts) = std::fs::read(dir.join(d).join(format!("b{id}.bin"))).ok().and_then(|f| owned::decode(&f)) else { continue };
        b.restore(id as u32, &(r, p), &pts);
        n = (n.0 + 1, n.1 + pts.len());
    }
    out::remove_dir_all(&dir.join(d));
    n
}

#[cfg(test)]
mod tests {
    use super::*;
    /// 이어받은 물체의 새 모양이 면을 짤 만큼 본 점(300)이 되기 전: 앞 실행의 면이 그대로. 면이 없던 물체는 파일을 쓰지 않아 있던 파일이 남음
    #[test]
    fn the_saved_mesh_stays_until_a_new_one_can_be_built() {
        let dir = std::env::temp_dir().join(format!("pam_mesh_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("objects")).unwrap();
        let few: Vec<([f32; 3], [u8; 3])> = (0..80).map(|i| ([0.3 + 0.004 * (i % 10) as f32, 0.004 * (i / 10) as f32, 0.02], [200, 9, 9])).collect();
        let old = infer::mesh::ply(&infer::mesh::Mesh { v: vec![[0.3, 0.0, 0.0], [0.34, 0.0, 0.0], [0.3, 0.03, 0.0], [0.3, 0.0, 0.02]], c: vec![[1; 3]; 4], t: vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]] });
        let file = dir.join("objects/O3_mesh.ply");
        std::fs::write(dir.join("objects/O3_points.ply"), common::img::ply(&few)).unwrap();
        std::fs::write(&file, &old).unwrap();
        std::fs::write(dir.join("view.json"), r#"{"objects": [{"id": 3, "pos": [0.32, 0.015, 0.02], "extent": [0.04, 0.03, 0.01], "state": "seen", "n_obs": 9}]}"#).unwrap();
        let mut mem = maps::Memory::new(0.006, 0.02);
        assert_eq!(objects(&dir, &mut mem).objects, 1);
        let build = |h: &std::sync::Mutex<infer::mesh::Hist>| crate::mesh_file(3, None, &few, Some(0.0), &maps::HERE, true, h);
        assert_eq!(build(&mem.objs[0].mesh_hist), old);
        let none = build(&Default::default());
        assert!(none.is_empty());
        out::lazy(&file, Box::new(move || none));
        assert_eq!(std::fs::read(&file).unwrap(), old);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// 저장 → 이어받기 → 저장 → 이어받기: 몸의 점은 세계에서 그 자리 · 그 수 · 그 색 그대로(물체가 옮겨져 틀이 세계와 달라도)
    #[test]
    fn bodies_come_back_with_all_their_points_after_a_restart() {
        let dir = std::env::temp_dir().join(format!("pam_resume_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (c, s) = (0.8f64, 0.6f64);
        let moved: owned::Pose = ([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], [0.21, -0.07, 0.004]);
        let pts: Vec<_> = (0..4000).map(|i| ([0.001 * (i % 80) as f64, 0.001 * (i / 80) as f64, 0.0003 * (i % 7) as f64], [i as u8, 7, 9])).collect();
        let world = |pose: &owned::Pose, v: &[([f64; 3], [u8; 3])]| -> Vec<([f64; 3], [u8; 3])> {
            v.iter().map(|(p, k)| (std::array::from_fn(|i| (0..3).map(|j| pose.0[i][j] * p[j]).sum::<f64>() + pose.1[i]), *k)).collect()
        };
        let want = world(&moved, &pts);
        let (mut b, mut pose) = (owned::Bodies::new(0.001, 1), moved);
        b.restore(3, &maps::HERE, &pts);
        for run in 1..=2u64 {
            let part = owned::Part { id: 3, shape: None, shape_ver: 0, cells: Default::default(), ctr: [0.0; 3], size: [0.1; 3] };
            let list = b.write(&dir, run, &[part]);
            out::flush_writer();
            let v = serde_json::json!({"objects": [{"id": 3, "pose": {"R": pose.0, "p": pose.1}}, {"id": 4}], "scene_points": {"submap": {"bodies": list}}});
            std::fs::write(dir.join("view.json"), v.to_string()).unwrap();
            b = owned::Bodies::new(0.001, 1);
            assert_eq!(bodies(&dir, &mut b), (1, pts.len()));
            assert!(!dir.join(format!("bodies/{run}")).exists());
            pose = maps::HERE;
            let got = b.points(3);
            assert_eq!(got.len(), want.len());
            for (g, w) in got.iter().zip(&want) {
                assert!(g.1 == w.1 && (0..3).all(|k| (g.0[k] - w.0[k]).abs() < 0.0012), "{run}: {g:?} {w:?}");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// 깨진 view.json: 폴더를 그대로 옮겨 둔다. 멀쩡한 기억 · 빈 폴더는 그대로
    #[test]
    fn an_unreadable_memory_is_moved_not_overwritten() {
        let top = std::env::temp_dir().join(format!("pam_unreadable_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&top);
        let dir = top.join("desk");
        let fill = |view: Option<&str>| {
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(dir.join("objects")).unwrap();
            std::fs::write(dir.join("objects/O3_points.ply"), "점").unwrap();
            if let Some(v) = view {
                std::fs::write(dir.join("view.json"), v).unwrap();
            }
        };
        for bad in [Some("{\"objects\": [{\"id\": 3, "), Some(""), Some("{}"), None] {
            fill(bad);
            let to = set_aside_unreadable(&dir).unwrap().expect("옮겨 둠");
            assert!(!dir.exists());
            assert_eq!(std::fs::read_to_string(to.join("objects/O3_points.ply")).unwrap(), "점");
            assert_eq!(std::fs::read_to_string(to.join("view.json")).ok().as_deref(), bad);
        }
        fill(Some("{\"objects\": []}"));
        assert!(set_aside_unreadable(&dir).unwrap().is_none() && set_aside_reset(&dir).unwrap().is_none());
        fill(Some("{\"objects\": [{\"id\": 3}]}"));
        assert!(set_aside_unreadable(&dir).unwrap().is_none());
        let to = set_aside_reset(&dir).unwrap().expect("리셋 앞의 기억을 옮겨 둠");
        assert!(!dir.exists() && to.join("objects/O3_points.ply").exists());
        std::fs::create_dir_all(dir.join("objects")).unwrap();
        assert!(set_aside_unreadable(&dir).unwrap().is_none());
        std::fs::remove_dir_all(&top).unwrap();
    }

    #[test]
    fn ids_in_the_record_are_not_given_again() {
        assert_eq!(super::next_id(b""), 0);
        assert_eq!(super::next_id(b"{\"ev\":\"new\",\"id\":4,\"t\":1}\n{\"ev\":\"forget\",\"id\":4,\"t\":2}\n{\"ev\":\"new\",\"id\":2,\"t\":3}\n"), 5);
    }
}
