//! sgview 뷰어의 팔 모델(robot.json + 메쉬마다 GLB)을 MJCF 에서 만든다: 손목 카메라 고정대(C270)를 붙여 export_viewer_assets.
//! 사용: cargo run -p pam-kin --example viewer_assets -- [MJCF] [출력 폴더]
//! 기본 ~/skillarm/models/so101/so101_task_robot.xml → viewer/sgview/assets/robot
fn main() {
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(std::path::PathBuf::from).unwrap_or_default();
    let mut a = std::env::args().skip(1);
    let xml = a.next().map(std::path::PathBuf::from).unwrap_or_else(|| home.join("skillarm/models/so101/so101_task_robot.xml"));
    let out = a.next().map(std::path::PathBuf::from).unwrap_or_else(|| "viewer/sgview/assets/robot".into());
    let mut r = kin::load(&xml).unwrap_or_else(|e| panic!("{}: {e}", xml.display()));
    r.attach_mesh_mm("gripper", "../accessories/c270_wrist_mount").unwrap();
    let meshdir = xml.parent().unwrap().join("assets");
    let n = r.export_viewer_assets(&meshdir, &out).unwrap_or_else(|e| panic!("{e}"));
    println!("{}: 메쉬 {n} 개 + robot.json", out.display());
}
