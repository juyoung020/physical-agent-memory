//! 스트리밍 확인: 데모 에피소드 사진을 차례로 da3mv_step 에 넣고(K 시점), 걸음마다 시간 · 시점 수 · 키프레임을 재고,
//! 같은 시점으로 묶음 run 을 다시 돌려 현재 사진 깊이가 같은지 본다(캐시 경로 = 전체 경로).
//! usage: mvstream <model dir> <episode dir> [K=4] [check every N=10]
#[path = "util/mod.rs"]
mod util;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let ep = util::load_ep(std::path::Path::new(&a[2]));
    let k: usize = a.get(3).map(|x| x.parse().unwrap()).unwrap_or(4);
    let every: usize = a.get(4).map(|x| x.parse().unwrap()).unwrap_or(10);
    let r = util::robot();
    let intr = r.intrinsics(640, 480);
    let kk = util::kmat(&intr);
    let mut m = da3mv::Da3mv::open(&a[1], 640, 480, &da3mv::Opts { max_views: k as i32, slots: 16, ..Default::default() }).unwrap();
    let mut slot_step = vec![usize::MAX; 16];
    let (mut ms, mut n_kf) = (vec![], 0);
    let mut worst: f64 = 0.0;
    let mut i = 0;
    for step in 0..ep.state.len() {
        let p = util::rgb_path(&ep, step);
        if !p.exists() {
            continue;
        }
        let (rgb, _, _) = util::load_rgb(&p);
        let t = util::twc(&util::cam_at(&r, &ep, step, kin::CAM_LAG_S));
        let info = m.step(&rgb, &kk, &t, k).unwrap();
        if i > 0 {
            ms.push(info.run.gpu_ms);
        }
        let (d, _) = m.depth_host(1).unwrap();
        // 같은 시점으로 묶음 실행(링 칸 → 사진)
        if every > 0 && i % every == 0 && info.views > 1 {
            let used: Vec<usize> = {
                // 쓴 칸을 알려면 키프레임 기록과 맞춰야 한다: 묶음은 현재 + 링 전부 중 같은 고르기를 다시 한다
                let mut cands = vec![(step, t)];
                for (s, &st) in slot_step.iter().enumerate() {
                    if st != usize::MAX && !(info.keyframe == s as i32) {
                        cands.push((st, util::twc(&util::cam_at(&r, &ep, st, kin::CAM_LAG_S))));
                    }
                }
                let ts: Vec<[f32; 16]> = cands.iter().map(|c| c.1).collect();
                let o = da3mv::StreamOpts::default().sel;
                da3mv::select_views(&ts, None, 0, k, &o).into_iter().map(|j| cands[j].0).collect()
            };
            let mut ks = vec![];
            let mut ts = vec![];
            for (j, &s) in used.iter().enumerate() {
                let (img, _, _) = util::load_rgb(&util::rgb_path(&ep, s));
                m.put(j, &img).unwrap();
                ks.push(kk);
                ts.push(util::twc(&util::cam_at(&r, &ep, s, kin::CAM_LAG_S)));
            }
            let slots: Vec<usize> = (0..used.len()).collect();
            m.run(&slots, &ks, &ts).unwrap();
            let (db, _) = m.depth_host(1).unwrap();
            let mut rel: Vec<f64> = d.iter().zip(&db).map(|(x, y)| ((x / y) as f64 - 1.0).abs()).collect();
            rel.sort_by(|a, b| a.total_cmp(b));
            let p99 = rel[rel.len() * 99 / 100];
            worst = worst.max(p99);
            println!("step {step}: views {} (batch {}), stream vs batch |rel| median {:.2e} p99 {:.2e}", info.views, used.len(), rel[rel.len() / 2], p99);
        }
        if info.keyframe >= 0 {
            slot_step[info.keyframe as usize] = step;
            n_kf += 1;
        }
        i += 1;
    }
    ms.sort_by(|a, b| a.total_cmp(b));
    println!(
        "{} steps, {} keyframes, K={k}: gpu p50 {:.1} ms, p90 {:.1} ms, min {:.1} ms; worst p99 rel {:.2e}",
        i,
        n_kf,
        ms[ms.len() / 2],
        ms[ms.len() * 9 / 10],
        ms[0],
        worst
    );
}
