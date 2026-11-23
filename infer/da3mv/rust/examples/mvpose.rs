//! 비교용: 에피소드의 장면들 → 사진 경로 · K · T_wc 를 JSON 으로(stdout).
//! usage: mvpose <episode dir> <target step> [k=6] [lag=0.23]
#[path = "util/mod.rs"]
mod util;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let ep = util::load_ep(std::path::Path::new(&a[1]));
    let target: usize = a[2].parse().unwrap();
    let k: usize = a.get(3).map(|x| x.parse().unwrap()).unwrap_or(6);
    let lag: f64 = a.get(4).map(|x| x.parse().unwrap()).unwrap_or(kin::CAM_LAG_S);
    let r = util::robot();
    let views = util::pick_views(&r, &ep, target, k, lag, true);
    let intr = r.intrinsics(640, 480);
    let items: Vec<serde_json::Value> = views
        .iter()
        .map(|&s| {
            let c = util::cam_at(&r, &ep, s, lag);
            serde_json::json!({"step": s, "image": util::rgb_path(&ep, s), "K": util::kmat(&intr), "T_wc": util::twc(&c)})
        })
        .collect();
    println!("{}", serde_json::to_string_pretty(&items).unwrap());
}
