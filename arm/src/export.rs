//! `pam-arm sim-export <장면> <폴더>`: 장면의 훑기를 사실적 렌더러(Blender Cycles)로 다시 그릴 수 있게 내보내고, 정답을 함께 쓴다.
//!
//! - `scene.json`: 사진 크기 · 내부 값, 책상 사각형, 물체(OBJ 경로 · 텍스처 · 놓기 변환), 팔 STL 폴더,
//!   장면마다 카메라 자세(MuJoCo 틀 = Blender 카메라 틀: x 오른쪽, y 위, −z 앞)와 팔 메쉬 자세.
//! - `d_<k>.u16`: 정답 깊이(광축 거리 mm, 640 × 480 u16) — 같은 기하를 우리 래스터라이저로 그린 값.
//! - `r_<k>.png`: 래스터라이저 사진(비교용). `poses.txt`: 장면마다 `k f fy cx cy px py pz r00 … r22`.
//!
//! Blender 가 같은 폴더에 `f_<k>.png`(사실적 사진)를 쓴다(docs/sim.md).
use crate::sim;
use serde_json::json;
use std::io::Write;
use std::path::Path;

pub fn run(scene_p: &Path, out: &Path, robot_xml: &Path) -> Result<usize, String> {
    let robot = kin::load(robot_xml)?;
    let scene = sim::load_scene(scene_p)?;
    let (w, h) = (640usize, 480usize);
    let mut rd = sim::Renderer::new(robot_xml, w, h)?;
    let intr = robot.intrinsics(w, h);
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let abs = |p: &Path| std::fs::canonicalize(p).map(|x| x.to_string_lossy().trim_start_matches(r"\\?\").replace('\\', "/")).unwrap_or_else(|_| p.display().to_string());
    let objs: Vec<_> = scene
        .objs
        .iter()
        .map(|o| json!({"name": o.name, "dir": abs(&o.dir), "scale": o.scale, "yaw": o.yaw, "off": o.off}))
        .collect();
    let mut poses = std::fs::File::create(out.join("poses.txt")).map_err(|e| e.to_string())?;
    let mut frames = vec![];
    let path = sim::path(&robot, &scene);
    for (k, q) in path.iter().enumerate() {
        let shot = rd.render(&robot, &scene, q);
        let cam = robot.camera(q);
        let d: Vec<u8> = shot.depth_mm.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(out.join(format!("d_{k:04}.u16")), d).map_err(|e| e.to_string())?;
        let _ = image::save_buffer(out.join(format!("r_{k:04}.png")), &shot.rgb, w as u32, h as u32, image::ExtendedColorType::Rgb8);
        let r = &cam.r;
        writeln!(poses, "{k} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {}", intr.f, intr.fy, intr.cx, intr.cy, cam.p[0], cam.p[1], cam.p[2],
            r[0][0], r[0][1], r[0][2], r[1][0], r[1][1], r[1][2], r[2][0], r[2][1], r[2][2]).map_err(|e| e.to_string())?;
        let arm: Vec<_> = robot.visual_meshes(q).into_iter().map(|(m, p)| json!({"mesh": m, "p": p.p, "r": p.r})).collect();
        frames.push(json!({"k": k, "q": q, "cam": {"p": cam.p, "r": cam.r}, "arm": arm}));
    }
    let j = json!({
        "w": w, "h": h, "f": intr.f, "fy": intr.fy, "cx": intr.cx, "cy": intr.cy,
        "desk": {"z": kin::DESK_Z, "rect": sim::DESK_RECT},
        "stl_dir": abs(&robot_xml.parent().unwrap_or(Path::new(".")).join("assets")),
        "objects": objs, "frames": frames,
    });
    std::fs::write(out.join("scene.json"), serde_json::to_string(&j).unwrap()).map_err(|e| e.to_string())?;
    Ok(path.len())
}
