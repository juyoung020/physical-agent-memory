//! 원본 뷰어(sgview)가 읽는 형식으로 기억 폴더에 view.json 과 물체 사진 벡터(objects/O<id>_emb.bin)를 쓴다.
//! 지도 · 방 · 점 지도는 비어 있고(grid null), 물체는 굳은 것만. 상태 이름: seen · occluded · gone(옮겨짐: 그 자리에 없음) · held.

use memory::{Memory, State};
use serde_json::json;
use std::path::Path;

fn write_atomic(p: &Path, b: &[u8]) -> std::io::Result<()> {
    let tmp = p.with_extension("tmp");
    std::fs::write(&tmp, b)?;
    std::fs::rename(&tmp, p)
}

/// MuJoCo 카메라 회전(x 오른쪽, y 위, −z 앞) → OpenCV 카메라 → 세계(뷰어 view.cam.R)
pub fn cam_json(cam: &kin::Pose) -> serde_json::Value {
    let r = cam.r;
    let rr: Vec<Vec<f64>> = (0..3).map(|i| vec![r[i][0], -r[i][1], -r[i][2]]).collect();
    json!({"pos": cam.p, "R": rr})
}

/// 점 지도 PLY 판
#[derive(Default)]
pub struct Pts {
    /// 점 지도: (판, 조각 수, 점 수)
    pub scene: (u64, u32, usize),
    /// 옥트리 출력(view.json scene_points.octree)
    pub octree: Option<serde_json::Value>,
    /// 표면 지도(view.json scene_points.surface)
    pub surface: Option<serde_json::Value>,
    /// SLAM 궤적 · 그래프 노드(view.json `slam`)
    pub slam: Option<serde_json::Value>,
    pub objs: std::collections::HashMap<u32, (u64, usize)>,
    /// 물체 메쉬 파일 판(바뀔 때마다 +1)
    pub meshes: std::collections::HashMap<u32, u64>,
}
impl Pts {
    pub fn sig(&self) -> u64 {
        ((self.scene.0 << 8) ^ self.scene.1 as u64).wrapping_mul(0x9E37_79B9) ^ self.objs.values().map(|v| v.0).sum::<u64>().wrapping_mul(0x85EB_CA6B) ^ self.meshes.values().sum::<u64>().wrapping_mul(0xC2B2_AE35)
    }
}

/// 뷰어에 보이는 내용의 지문(시각 · 카메라 빼고): 같으면 view.json 을 다시 쓰지 않음
pub fn signature(m: &Memory, tcp: Option<kin::V3>) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for o in m.objects.iter().filter(|o| o.confirmed) {
        o.id.hash(&mut h);
        (o.state as u8).hash(&mut h);
        o.display_name().hash(&mut h);
        for x in o.pos.iter().chain(o.size.iter()) {
            ((x * 1000.0).round() as i64).hash(&mut h);
        }
        ((o.conf * 50.0).round() as i64).hash(&mut h);
        if o.state == State::Held {
            if let Some(p) = tcp {
                for x in p {
                    ((x * 200.0).round() as i64).hash(&mut h);
                }
            }
        }
    }
    h.finish()
}

/// 쥔 물체는 집게 끝(tcp)을 따라 그림
pub fn write(m: &Memory, dir: &Path, t: f64, cam: Option<&kin::Pose>, tcp: Option<kin::V3>, pts: &Pts) -> std::io::Result<()> {
    std::fs::create_dir_all(dir.join("objects"))?;
    let mut objs = vec![];
    for o in m.objects.iter().filter(|o| o.confirmed) {
        let st = match o.state {
            State::Seen => "seen",
            State::Occluded => "occluded",
            State::Moved => "gone",
            State::Held => "held",
        };
        let (c, s) = (o.yaw.cos().abs(), o.yaw.sin().abs());
        let ext = [o.size[0] * c + o.size[1] * s, o.size[0] * s + o.size[1] * c, o.size[2]];
        let first = o.visits.first().map(|v| [v.x, v.y, o.pos[2]]).unwrap_or(o.pos);
        let emb = format!("objects/O{}_emb.bin", o.id);
        let b: Vec<u8> = o.emb.iter().flat_map(|x| x.to_le_bytes()).collect();
        if b.len() == memory::DIM * 4 && std::fs::read(dir.join(&emb)).ok().as_deref() != Some(&b[..]) {
            write_atomic(&dir.join(&emb), &b)?;
        }
        let pos = match (o.state, tcp) {
            (State::Held, Some(p)) => [p[0], p[1], p[2] - o.size[2] / 2.0],
            _ => o.pos,
        };
        let mut e = json!({"id": o.id, "name": o.display_name(), "seg_name": "object", "state": st, "pos": pos, "first_pos": first,
            "extent": ext, "n_obs": o.n_obs, "score": o.conf_now(t, &m.p), "last_seen": o.last_seen, "structural": false,
            "name_p": (o.name_p as f64 * 100.0).round() / 100.0, "emb": emb, "yaw": o.yaw, "size": o.size});
        if let Some((st, n)) = pts.objs.get(&o.id) {
            e["points"] = json!({"path": format!("objects/O{}_points.ply", o.id), "stamp": st, "voxel": 0.004, "n": n});
        }
        // 메쉬(SAM 3D): 관측 면 · 추정 면 파일(메쉬 틀)과 세계 ← 메쉬 4×4(행 우선). 쥔 물체는 집게를 따라
        if let (Some(mi), Some(st)) = (&o.mesh, pts.meshes.get(&o.id).copied().or_else(|| dir.join(format!("objects/O{}_mesh_m.ply", o.id)).exists().then_some(0))) {
            let (sy, cy) = o.yaw.sin_cos();
            let r = [[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]];
            let t = &mi.t_obj_mesh;
            let mut m4 = [0.0f64; 16];
            for i in 0..3 {
                for j in 0..3 {
                    m4[i * 4 + j] = (0..3).map(|k| r[i][k] * t[k][j]).sum();
                }
                m4[i * 4 + 3] = pos[i] + (0..3).map(|k| r[i][k] * t[k][3]).sum::<f64>();
            }
            m4[15] = 1.0;
            e["mesh"] = json!({"measured": format!("objects/O{}_mesh_m.ply", o.id), "estimated": format!("objects/O{}_mesh_e.ply", o.id),
                "file": mi.file, "stamp": st, "T": m4, "measured_frac": mi.measured_frac, "faces": mi.n_faces});
        }
        // 물리 계획 결과(마지막으로 계획한 물체만): 닿지 않음이면 뷰어가 표시
        if let Some((ok, unreach, mm)) = crate::twin::REACH.lock().unwrap().get(&o.id).copied() {
            e["plan"] = json!({"ok": ok, "unreachable": unreach, "reach_mm": mm.round()});
        }
        if dir.join(format!("crops/O{}.jpg", o.id)).exists() {
            e["rgbd"] = json!({"rgb": format!("crops/O{}.jpg", o.id), "v": (o.last_pose * 10.0).round()});
        }
        objs.push(e);
    }
    let mut v = json!({"stamp": t, "pose": [0.0, 0.0, 0.0], "grid": null, "objects": objs, "rooms": [], "doors": [],
        "graph": {"edges": [], "nodes": []}, "robot": "so101"});
    if let Some(c) = cam {
        v["cam"] = cam_json(c);
    }
    if pts.scene.0 > 0 {
        // 옥트리 지도(원본 ondevice 형식): 뷰어는 화면 크기 순으로 노드를 받아 Potree 식 LOD 로 그림
        v["scene_points"] = json!({"voxel": crate::pointmap::CELL, "n": pts.scene.2, "octree": pts.octree.clone(), "surface": pts.surface.clone()});
        if let Some(s) = &pts.slam {
            v["slam"] = s.clone();
        }
    }
    write_atomic(&dir.join("view.json"), &serde_json::to_vec(&v)?)
}

/// 뷰어 '카메라 시점': 손목 카메라 자세(위치, 회전 열 = OpenCV 축 x 오른쪽 · y 아래 · z 앞)와 세로 화각 · 주점(640 × 480 기준 비율)
pub fn cam_view(cam: &kin::Pose, robot: &kin::Robot) -> serde_json::Value {
    let i = robot.intrinsics(640, 480);
    let fovy = 2.0 * (240.0 / i.fy).atan().to_degrees();
    let mut j = cam_json(cam);
    j["fovy"] = json!((fovy * 100.0).round() / 100.0);
    j["aspect"] = json!(640.0 / 480.0);
    j["cxy"] = json!([i.cx / 640.0, i.cy / 480.0]);
    j
}
