//! sgview 뷰어의 팔 모델(robot.json + 메쉬마다 GLB)을 MJCF 에서 만든다: 손목 D435 와 고정대(kin/assets/d435_wrist_mount.stl, 집게 틀 mm)를 붙여 export_viewer_assets.
//! 사용: cargo run -p pam-kin --example viewer_assets -- [MJCF] [출력 폴더]
//! 기본 ~/skillarm/models/so101/so101_task_robot.xml → viewer/sgview/assets/robot
fn main() {
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(std::path::PathBuf::from).unwrap_or_default();
    let mut a = std::env::args().skip(1);
    let xml = a.next().map(std::path::PathBuf::from).unwrap_or_else(|| home.join("skillarm/models/so101/so101_task_robot.xml"));
    let out = a.next().map(std::path::PathBuf::from).unwrap_or_else(|| "viewer/sgview/assets/robot".into());
    let mut r = kin::load(&xml).unwrap_or_else(|e| panic!("{}: {e}", xml.display()));
    // 고정대 + D435 본체: 3d모델링/LeRobot/mount/d435_wrist 의 고정대 STL 과 카메라 상자(데이터시트 90 × 25 × 25 mm)를 합친 것
    let mount = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/d435_wrist_mount");
    r.attach_mesh_mm("gripper", &mount.to_string_lossy()).unwrap();
    let meshdir = xml.parent().unwrap().join("assets");
    let n = r.export_viewer_assets(&meshdir, &out).unwrap_or_else(|e| panic!("{e}"));
    println!("{}: 메쉬 {n} 개 + robot.json", out.display());
}
