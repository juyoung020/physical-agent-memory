//! SAM 3 를 사진들(PNG · JPG)에 돌려 마스크를 파일로 남긴다(수치 맞춤 확인용).
//! own = SAM 3 자기 등뼈(사진 1008), radio = 특징 폴더의 등뼈 특징(<이름>.f32 = [72·72][1024] f32, C-RADIOv4 sam3 머리 출력, 사진 1152).
//! 출력 <출력 폴더>/<이름>_{own,radio}.bin: 수 u32, 마스크마다 프롬프트 i32 · 점수 f32 · 상자 xyxy f32×4 · x0 y0 x1 y1 i32×4 · 마스크 u8((x1-x0)·(y1-y0))
//! 프롬프트 파일 대신 `-` 면 글 없이 모두 분할(점 격자 자동 마스크, 격자 한 변 = SAM3_PPS, 기본 32). 점수 문턱 SAM3_THR(기본 0.5).
//!   cargo run --release -p pam-infer --example sam3_run -- <모델 폴더> <프롬프트 파일 | -> <사진 폴더> <출력 폴더> [특징 폴더]
use infer::sam3::{Amg, Instance, Opts, Sam3};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 5 {
        eprintln!("usage: sam3_run <model dir> <prompts | -> <image dir> <out dir> [feature dir]");
        std::process::exit(2);
    }
    let every = a[2] == "-";
    // 점 격자 설정: SAM3_PPS(격자 한 변) · SAM3_IOU(예측 IoU 문턱) · SAM3_STAB(안정성 문턱), 없으면 SAM 2 기본값
    let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<f32>().ok());
    let d = Amg::default();
    let amg = Amg {
        points_per_side: env("SAM3_PPS").map_or(d.points_per_side, |v| v as usize),
        pred_iou_thresh: env("SAM3_IOU").unwrap_or(d.pred_iou_thresh),
        stability_thresh: env("SAM3_STAB").unwrap_or(d.stability_thresh),
        ..d
    };
    let prompts: Vec<String> = if every { String::new() } else { std::fs::read_to_string(&a[2]).unwrap() }
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(String::from)
        .collect();
    let names: Vec<&str> = prompts.iter().map(String::as_str).collect();
    let out = std::path::Path::new(&a[4]);
    std::fs::create_dir_all(out).unwrap();
    let feat_dir = a.get(5).filter(|s| !s.is_empty()).map(std::path::PathBuf::from);
    // 점수 문턱(기준 Sam3Processor 의 confidence_threshold, 기본 0.5)
    let thr: f32 = std::env::var("SAM3_THR").ok().and_then(|v| v.parse().ok()).unwrap_or(0.5);
    let mb = std::env::var("PAM_GPU_MEM_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(3072);
    // 점 격자는 마스크 디코더를 점 SAM3_BATCH 개(기본 32)씩 묶어 돌림
    let batch: usize = std::env::var("SAM3_BATCH").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
    let opts = if every { Opts::everything(batch) } else { Opts::default() };
    let mut m = Sam3::open(&a[1], &opts, mb).unwrap_or_else(|e| panic!("{e}"));
    let mut files: Vec<_> = std::fs::read_dir(&a[3]).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "jpg" || x == "png")).collect();
    files.sort();
    let (mut ms_own, mut ms_feat) = (vec![], vec![]);
    for f in &files {
        let img = image::open(f).unwrap().to_rgb8();
        let (w, h) = (img.width() as usize, img.height() as usize);
        let rgb = img.into_raw();
        let stem = f.file_stem().unwrap().to_string_lossy().into_owned();
        let c = std::time::Instant::now();
        // SAM3_FEAT_ONLY 면 SAM 3 자기 등뼈 길은 건너뜀(특징 폴더만)
        let own = std::env::var_os("SAM3_FEAT_ONLY").is_none();
        let v = if !own {
            Ok(vec![])
        } else if every {
            m.trunk(&rgb, w, h).and_then(|f| m.everything(&f, w, h, &amg))
        } else {
            m.segment(&rgb, w, h, &names, thr)
        };
        let v = v.unwrap_or_else(|e| panic!("{e}"));
        ms_own.push(c.elapsed().as_secs_f64() * 1e3);
        dump(&v, &out.join(format!("{stem}_own.bin")));
        if std::env::var_os("SAM3_DUMP").is_some() {
            // 자기 등뼈 출력도 남김(기준과 층별 비교)
            let f = m.trunk(&rgb, w, h).unwrap_or_else(|e| panic!("{e}"));
            std::fs::write(out.join(format!("{stem}_own.f32")), f.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        }
        let mut line = format!("{stem}: own {} ({:.0} ms)", v.len(), ms_own.last().unwrap());
        if let Some(p) = feat_dir.as_ref().map(|d| d.join(format!("{stem}.f32"))).filter(|p| p.exists()) {
            let fv: Vec<f32> = std::fs::read(p).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let c = std::time::Instant::now();
            let v = if every { m.everything(&fv, w, h, &amg) } else { m.segment_feat(&fv, w, h, &names, thr) };
            let v = v.unwrap_or_else(|e| panic!("{e}"));
            ms_feat.push(c.elapsed().as_secs_f64() * 1e3);
            dump(&v, &out.join(format!("{stem}_radio.bin")));
            let t = m.timing();
            line += &format!(", radio features {} ({:.0} ms: image side {:.0}, points {:.0}, NMS and masks {:.0})", v.len(), ms_feat.last().unwrap(), t.vision, t.decode, t.nms);
        }
        println!("{line}");
    }
    let med = |v: &mut Vec<f64>| if v.is_empty() { f64::NAN } else { v.sort_by(f64::total_cmp); v[v.len() / 2] };
    println!("median own {:.0} ms, from features {:.0} ms, gpu {:.0} MB", med(&mut ms_own), med(&mut ms_feat), m.gpu_bytes() as f64 / 1048576.0);
}

fn dump(v: &[Instance], path: &std::path::Path) {
    let mut b = (v.len() as u32).to_le_bytes().to_vec();
    for i in v {
        b.extend((i.prompt as i32).to_le_bytes());
        b.extend(i.score.to_le_bytes());
        i.bbox.iter().for_each(|x| b.extend(x.to_le_bytes()));
        [i.x0, i.y0, i.x1, i.y1].iter().for_each(|x| b.extend(x.to_le_bytes()));
        b.extend(i.mask.iter().copied());
    }
    std::fs::write(path, b).unwrap();
}
