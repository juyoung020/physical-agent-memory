//! 데모 에피소드의 평가 장면마다(PAM depthcmp 와 같은 장면: 6 칸마다, 단계 0·1, 카메라 높이 · 기울기 조건) 같은 에피소드에서
//! 키프레임 K 장을 골라 여러 시점 깊이를 내고, 대상 장면의 깊이를 DA3L0001 파일(PAM `Da3File` 형식)로 쓴다.
//! 크기 맞춤 두 가지(Umeyama · 입력 자세 중앙 거리)를 각각 파일로.
//! usage: mvdump <model dir> <demo root> <out prefix> [K=8] [causal=0]
#[path = "util/mod.rs"]
mod util;
use std::io::Write;

fn f16(x: f32) -> u16 {
    let b = x.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let m = b & 0x7fffff;
    if e <= 0 {
        return s;
    }
    if e >= 31 {
        return s | 0x7c00;
    }
    let r = (m >> 13) + ((m >> 12) & 1); // 반올림
    s | (((e as u32) << 10) + r) as u16
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let model = &a[1];
    let root = util::home(&a[2]);
    let out = &a[3];
    let k: usize = a.get(4).map(|x| x.parse().unwrap()).unwrap_or(8);
    let causal = a.get(5).map(|x| x == "1").unwrap_or(false);
    let lag = kin::CAM_LAG_S;
    let r = util::robot();
    let intr = r.intrinsics(640, 480);
    let mut m = da3mv::Da3mv::open(model, 640, 480, &da3mv::Opts {
            max_views: k as i32,
            slots: k as i32,
            proc_res: std::env::var("DA3MV_RES").ok().and_then(|x| x.parse().ok()).unwrap_or(504),
            no_pose: std::env::var("DA3MV_NO_POSE").map(|x| (x == "1") as i32).unwrap_or(0),
            ..Default::default()
        }).unwrap();
    eprintln!("model {} MB", m.device_bytes() >> 20);
    let mut eps: Vec<_> = std::fs::read_dir(&root).unwrap().flatten().map(|d| d.path()).filter(|p| p.join("meta.json").exists()).collect();
    eps.sort();
    let mut recs: Vec<(String, Vec<f32>, Vec<f32>)> = vec![];
    let (mut ms, mut log) = (vec![], std::fs::File::create(format!("{out}.log")).unwrap());
    for e in &eps {
        let ep = util::load_ep(e);
        for step in (0..ep.state.len()).step_by(6) {
            let p = util::rgb_path(&ep, step);
            if ep.phase[step] > 1 || !p.exists() {
                continue;
            }
            let cam = util::cam_at(&r, &ep, step, lag);
            if cam.p[2] - kin::DESK_Z < 0.06 || -cam.r[2][2] > -0.34 {
                continue;
            }
            let views = util::pick_views(&r, &ep, step, k, lag, causal);
            let mut kk = vec![];
            let mut tt = vec![];
            for (i, &s) in views.iter().enumerate() {
                let (rgb, w, h) = util::load_rgb(&util::rgb_path(&ep, s));
                assert!(w == 640 && h == 480);
                m.put(i, &rgb).unwrap();
                kk.push(util::kmat(&intr));
                tt.push(util::twc(&util::cam_at(&r, &ep, s, lag)));
            }
            let slots: Vec<usize> = (0..views.len()).collect();
            let info = m.run(&slots, &kk, &tt).unwrap();
            ms.push(info.gpu_ms);
            let (d, _) = m.depth_host(1).unwrap();
            let raw: Vec<f32> = d.iter().map(|x| x / info.scale).collect();
            let su = if info.scale_umeyama > 0.0 { info.scale_umeyama } else { info.scale_median };
            writeln!(log, "{} n={} scale_u={:.4} scale_med={:.4} gpu={:.1}ms", p.display(), views.len(), info.scale_umeyama, info.scale_median, info.gpu_ms).unwrap();
            recs.push((p.to_string_lossy().into_owned(), raw.iter().map(|x| x * su).collect(), raw.iter().map(|x| x * info.scale_median).collect()));
        }
        eprintln!("{} done ({} frames)", e.display(), recs.len());
    }
    for (suffix, idx) in [("umeyama", 0), ("median", 1)] {
        let mut f = std::io::BufWriter::new(std::fs::File::create(format!("{out}_{suffix}.dl")).unwrap());
        f.write_all(b"DA3L0001").unwrap();
        f.write_all(&(recs.len() as u32).to_le_bytes()).unwrap();
        for (name, du, dm) in &recs {
            let d = if idx == 0 { du } else { dm };
            f.write_all(&(name.len() as u32).to_le_bytes()).unwrap();
            f.write_all(name.as_bytes()).unwrap();
            f.write_all(&480u16.to_le_bytes()).unwrap();
            f.write_all(&640u16.to_le_bytes()).unwrap();
            for x in d {
                f.write_all(&f16(*x).to_le_bytes()).unwrap();
            }
            f.write_all(&vec![0u8; 640 * 480]).unwrap(); // 하늘 지도(없음)
        }
    }
    ms.sort_by(|a, b| a.total_cmp(b));
    eprintln!("{} frames, gpu p50 {:.1} ms", recs.len(), ms.get(ms.len() / 2).copied().unwrap_or(0.0));
}
