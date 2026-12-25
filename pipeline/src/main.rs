//! 손카메라 영상 + 포즈 → 점유 지도·3D 점 지도·물체 기억·씬그래프(방·엣지) → 기억 폴더(view.json, sgview 가 읽음).
//!
//!   ondevice --tum data/tum/<seq> --out data/memory/<name> [--seg <SAM 3 모델 폴더>] [--embed radio|off] [--vocab <이름 표>] [--every 5] [--live 1] [--loop]
//!   ondevice --slam "<위치 인자>" --out <dir> [--serve "<포트> [뷰어 인자]" [--save-every S]] ...   (위치 프로그램을 같은 프로세스에서)
//!   ondevice --stream <파일|-> --out <dir> ...   (녹화한 장면 스트림)
//!   ondevice slam <위치 인자> · ondevice view <기억 폴더> [뷰어 인자]
//!
//! 지도·트래커는 누적식(maps.rs): 키프레임마다 새 점만 해시 칸에 더하고, 기록은 칸을 한 번 훑기만 한다.
//! 깊이는 센서 실측(스트림 · TUM Kinect)을 쓴다.
mod depth;
mod detlog;
mod desk;
mod dyngraph;
mod embed;
mod geom;
mod graph;
mod help;
mod ident;
mod align;
mod chunks;
mod delay;
mod cut;
mod kfstore;
mod laps;
mod link;
mod maps;
mod motion;
mod out;
mod owned;
mod restore;
mod ride;
mod same;
mod rooms;
mod seg;
mod segsim;
mod settle;
mod shape;
mod still;
mod stream;
mod thermal;
mod timeline;
mod tum;

use depth::Depth;
use dyngraph::Events;
use geom::*;
use maps::*;
use serde_json::json;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Clone)]
struct Args {
    tum: PathBuf,
    /// 앞부분이 같은 시퀀스 여럿을 함께 재생할 때 갈라지는 자리(laps.rs)
    fork: Option<std::sync::Arc<laps::Fork<LapState>>>,
    out: PathBuf,
    seg: String,
    every: usize, // --every N: N 장마다 한 장을 지도 · 물체에(0 = 정하지 않음: [`Args::every_for`])
    live: f64,
    looping: bool,
    seg_cache: Option<PathBuf>, // --seg-cache DIR: 장면별 분할 결과를 폴더에 남기고 있으면 읽어 씀(추론이 코어를 쓰지 않음)
    stream_rate: f64,   // --stream-rate R: 스트림을 찍은 시각대로 R 배속으로 내보냄(0 = 최대 속도), 밀림(지연) 기록
    serve: Option<sgview::Config>, // --serve "<포트> [뷰어 인자...]": 뷰어 서버를 같은 프로세스에서(기억 폴더에 쓴 파일은 메모리로)
    save_every: f64,       // --save-every S: --serve 의 메모리 기억 폴더를 S 초마다 디스크에(바뀐 파일만, 기본 1, 0 = 끝에만, 뷰어 저장 버튼은 언제나): 강제 종료해도 기억이 남음
    serve_exit: bool,      // --serve-exit: 입력이 끝나면 뷰어도 끝냄(측정·검증용)
    same_map: bool,     // --same-map: 녹화에 적힌 물체 번호(쥔 물체 · 물리의 움직임)가 --out 의 기억 것
    no_drop: bool,      // --no-drop: 스트림이 밀려도 장면을 버리지 않음(재생 결과가 늘 같게)
    scene_vox: f64,
    max_depth: f64,
    /// --min-depth m: 점 지도에 쓰는 가장 가까운 깊이(기본 0.2 m: 손에 든 카메라 · 깊이 카메라 최소 거리. 손목 카메라는 물체 윗면이 0.1 m 안팎)
    min_depth: f64,
    /// 바닥(책상) 높이를 받은 세계 z 로 고정(팔 받침 세계처럼 위치 쪽이 이미 아는 경우). 없으면 화면 아래 점으로 잰다
    floor_z: Option<f64>,
    stream: Option<String>, // --stream <파일|->: 녹화·파이프로 받는 장면 스트림(위치·컬러·깊이). --slam 이면 "--slam"
    slam: Option<slam::app::Args>, // --slam "<위치 인자>": 같은 프로세스에서 위치 프로그램을 돌림(장면은 메모리 큐로)
    embed: bool,            // --embed radio | off: 물체마다 이름 · 검색용 벡터를 남김
    vocab: Option<String>,  // --vocab <글 벡터 파일>: 물체 사진이 가장 닮은 이름을 물체 이름으로 씀(--embed 와 함께, 파일은 sgview --encode-vocab 이 만듦)
    structural: Option<String>, // --structural <글 벡터 파일>: 벽 · 바닥 · 천장 판정 표(기본 vocab/siglip2-g/structural.voc, 사진 벡터가 있어야)
    pool: usize,            // --pool N: 작업 풀 일꾼 수(기본 3, --tum 은 8, 펼치기 · 줄 일이 모두 여기서)
    complete: Option<String>, // --complete <safetensors>: 물체 모양 완성(AdaPoinTr, 기본 models/complete/adapointr_pcn.safetensors, off 로 끔, 파일이 없으면 끔)
    vit: bool,                // --vit off: 물체 생김새 · 트랙 없이
}

impl Args {
    /// 지도 · 물체에 넣을 장면 간격: --every 가 있으면 그 값, 없으면 팔 카메라 스트림(장면에 관절값이 실림, 10–15 장/초)은 모든 장면,
    /// 그 밖(30 장/초 손 카메라 · TUM)은 5 장마다
    fn every_for(&self, arm: bool) -> usize {
        match self.every {
            0 if arm => 1,
            0 => 5,
            n => n,
        }
    }
}

/// 명령줄을 처음에 한 번 읽는다: 물체 기억 설정 + 묶음 인자(--slam · --serve)는 각 프로그램의 설정으로 바로 읽어 둔다(잘못된 인자는 스레드를 띄우기 전에 멈춤)
fn args(v: &common::cli::Argv) -> Args {
    let get = |k: &str| v.get(k);
    let seg = get("--seg").unwrap_or_else(models::seg);
    // 이름 · 검색 벡터: 분할 RADIO 의 siglip2-g 머리에서. 분할이 없으면(--seg none) 끔
    let embed = match get("--embed").as_deref() {
        None => models::radio_names(&seg),
        Some("radio") => true,
        Some("off" | "none") => false,
        Some(e) => {
            eprintln!("ondevice: --embed {e}: radio or off");
            std::process::exit(2)
        }
    };
    Args {
        tum: get("--tum").unwrap_or_default().into(),
        fork: None,
        out: get("--out").unwrap_or_else(|| {
            eprintln!("ondevice: --out <dir> is required (ondevice --help lists every option)");
            std::process::exit(2)
        }).into(),
        seg,
        vocab: models::opt(get("--vocab"), models::vocab).filter(|_| embed), // 이름은 사진 벡터가 있어야
        structural: models::opt(get("--structural"), models::structural).filter(|_| embed),
        embed,
        every: get("--every").map_or(0, |s| s.parse::<usize>().unwrap().max(1)),
        live: get("--live").map_or(0.0, |s| s.parse().unwrap()),
        looping: v.flag("--loop"),
        stream_rate: get("--stream-rate").map_or(0.0, |s| s.parse().unwrap()),
        seg_cache: get("--seg-cache").map(Into::into),
        serve: v.group("--serve").map(|g| {
            let mut it = g.into_iter();
            let port = it.next().expect("--serve <포트>");
            let out = get("--out").unwrap_or_default();
            let mut c = sgview::Config::parse([out, "--port".into(), port].into_iter().chain(it).collect());
            // 위치 추적(--slam) 재생은 방 · 건물 기억: 뷰어를 책상 보기로 시작하지 않음
            c.room |= v.group("--slam").is_some();
            // 글 검색: 따로 주지 않으면 물체 벡터와 같은 공간의 글 벡터(미리 만든 SigLIP2-giant 이름 · 구절 표, 글 탑 없이)
            if embed && c.search_model.is_none() && c.vocab.is_none() {
                c.vocab = Some(format!("{},{}", models::vocab(), models::phrases()));
            }
            c
        }),
        save_every: get("--save-every").map_or(1.0, |s| s.parse().unwrap()),
        serve_exit: v.flag("--serve-exit"),
        no_drop: v.flag("--no-drop"),
        same_map: v.flag("--same-map"),
        scene_vox: get("--scene-vox").map_or(0.01, |s| s.parse().unwrap()),
        max_depth: get("--max-depth").map_or(4.0, |s| s.parse().unwrap()),
        min_depth: get("--min-depth").map_or(0.2, |s| s.parse().unwrap()),
        floor_z: get("--floor-z").map(|s| s.parse().unwrap()),
        // --slam "<slam_bridge 인자>": 위치 프로그램을 이 프로세스 안에서 돌려 장면을 메모리로 받음(스트림 입력과 같은 경로, 이름만 "--slam")
        stream: get("--stream").or_else(|| get("--slam").map(|_| "--slam".into())),
        slam: v.group("--slam").map(|g| {
            let argv: Vec<String> = std::iter::once("slam".to_string()).chain(g).collect();
            slam::app::parse(&argv).unwrap_or_else(|c| std::process::exit(c))
        }),
        // 시퀀스 재생(--tum)은 실시간 몫을 남길 일이 없어 넓게(장면 안을 나눠 도는 일이 여덟 줄까지 빨라짐)
        pool: get("--pool").map_or(if get("--tum").is_some() { 8 } else { 3 }, |s| s.parse().unwrap()),
        complete: models::opt(get("--complete"), models::complete),
        vit: !matches!(get("--vit").as_deref(), Some("off" | "none")),
    }
}

/// 깊이 경계 화소(flying pixel): 위 · 아래 · 왼 · 오른쪽 FLY_PX 화소 깊이와 FLY_REL × z + FLY_ABS 넘게 다르면 앞 물체와 뒤 배경이 섞인 화소.
/// 그 깊이로 만든 점은 시선을 따라 물체 뒤로 꼬리처럼 퍼진다(마스크 침식 뒤 안쪽에 남은 깊이 끊김 포함). 깊이가 없는 이웃은 보지 않음
fn flying(depth: &Depth, w: usize, h: usize, u: usize, v: usize, z: f64) -> bool {
    let th = FLY_REL * z + FLY_ABS;
    [(u.wrapping_sub(FLY_PX), v), (u + FLY_PX, v), (u, v.wrapping_sub(FLY_PX)), (u, v + FLY_PX)]
        .iter()
        .any(|&(x, y)| x < w && y < h && { let d = depth.at(y * w + x) as f64; d > 0.0 && (d - z).abs() > th })
}
/// 화면(view.json)에 내는 물체의 최소 관측 수
const SHOW_OBS: u32 = 5;
/// 메시에 쓰는 완성 점 수(objects/O<id>_shape.ply 와 같은 수)
const MESH_SHAPE_N: usize = 4096;
const FLY_PX: usize = 2;
const FLY_REL: f64 = 0.03;
const FLY_ABS: f64 = 0.02;

/// 스트림 입력이 첫 장면 카메라를 똑바로 선 것으로 보고 시작하는지: 실시간(--live) 또는 우리 깊이 카메라 녹화(calib.json) 재생.
/// 그 밖의 재생은 바닥 합의만으로 수평을 정한다(합의 전 장면은 지도 · 물체에 넣지 않음)
fn starts_upright(a: &Args) -> bool {
    a.stream.is_some() && (a.live > 0.0 || a.slam.as_ref().is_some_and(|s| s.is_own_recording()))
}

/// 장면 그래프 받침면(S0) 이름: 팔 스트림의 --floor-z 는 책상 면, 위치 추적(--slam) 재생의 --floor-z 는 바닥(카메라 높이를 아는 수레 · 삼각대),
/// 높이를 모르면 바닥
fn surface_name(floor_z: Option<f64>, slam: bool) -> &'static str {
    if floor_z.is_some() && !slam { "desk" } else { "floor" }
}

/// 아는 바닥(--floor-z) 아래로 이만큼(m, 음수) 넘은 지도 점은 버림: 책상(팔, 깊이 0.1–1.2 m)은 2 cm,
/// 방(--slam: 바닥을 2.5–3.5 m 에서 비스듬히 봐 깊이 잡음 · 남은 기울기로 바닥 띠가 수 cm 퍼짐)은 10 cm. 바닥을 모르면 없음
fn below_floor(floor_z: Option<f64>, slam: bool) -> Option<f64> {
    floor_z.map(|_| if slam { -0.10 } else { -0.02 })
}

/// 뷰어로 바로 내보내는 실행: 실시간 입력(--live) 또는 같은 프로세스 뷰어(--serve). 위치는 장면마다, 지도 · 물체 판은 키프레임마다(빈 지도부터)
fn viewer_live(a: &Args) -> bool {
    a.live > 0.0 || a.serve.is_some()
}

/// 장면 깊이(m) → 완성 모양 시점 깊이(SHAPE_DW × SHAPE_DH): 칸마다 가장 가까운 깊이(빈 곳 판정이 물체 가장자리에서 넉넉하게), 0 = 없음
fn shrink_depth(depth: &Depth, w: usize, h: usize) -> std::sync::Arc<Vec<f32>> {
    let mut out = vec![0f32; SHAPE_DW * SHAPE_DH];
    for v in 0..SHAPE_DH {
        let (y0, y1) = (v * h / SHAPE_DH, ((v + 1) * h / SHAPE_DH).max(v * h / SHAPE_DH + 1).min(h));
        for u in 0..SHAPE_DW {
            let (x0, x1) = (u * w / SHAPE_DW, ((u + 1) * w / SHAPE_DW).max(u * w / SHAPE_DW + 1).min(w));
            let mut m = f32::INFINITY;
            for y in y0..y1 {
                for x in x0..x1 {
                    let z = depth.at(y * w + x);
                    if z > 0.0 && z < m {
                        m = z;
                    }
                }
            }
            out[v * SHAPE_DW + u] = if m.is_finite() { m } else { 0.0 };
        }
    }
    std::sync::Arc::new(out)
}

/// 깊이가 빈 책상 위 물체를 놓는 높이(책상 문턱 위, m)
const LOW_H: f64 = 0.003;

/// 마스크 둘레(RING 화소 안, 마스크에서 2 화소 넘게 떨어진 곳) 책상 높이 위의 문턱: 둘레 높이의 중앙값 + max(3 mm, 3 × 1.4826 × MAD).
/// 둘레에 책상(바닥에서 2 cm 안)이 60 화소가 안 되거나 깊이가 거칠면(MAD 2 mm 넘음) None: 낮은 물체를 책상과 가를 수 없음
fn desk_around(mask: &[bool], [x1, y1, x2, y2]: [usize; 4], w: usize, h: usize, height: impl Fn(usize, usize) -> Option<f64>, floor_z: f64) -> Option<f64> {
    const RING: usize = 12;
    let (bw, bh) = (x2 - x1, y2 - y1);
    let near = |u: usize, v: usize| {
        (v.saturating_sub(2).max(y1)..(v + 3).min(y1 + bh)).any(|b| (u.saturating_sub(2).max(x1)..(u + 3).min(x1 + bw)).any(|a| mask[(b - y1) * bw + a - x1]))
    };
    let mut z = vec![];
    for v in y1.saturating_sub(RING)..(y2 + RING).min(h) {
        for u in x1.saturating_sub(RING)..(x2 + RING).min(w) {
            if let Some(q) = height(u, v)
                && (q - floor_z).abs() < 0.02
                && !near(u, v)
            {
                z.push(q);
            }
        }
    }
    if z.len() < 60 {
        return None;
    }
    let mid = z.len() / 2;
    let med = *z.select_nth_unstable_by(mid, f64::total_cmp).1;
    z.iter_mut().for_each(|q| *q = (*q - med).abs());
    let mad = *z.select_nth_unstable_by(mid, f64::total_cmp).1;
    (mad <= 0.002).then_some(med + (3.0 * 1.4826 * mad).max(0.003))
}

/// 마스크 침식(정사각 k×k): 가장자리 깊이 번짐 제거
#[cfg(test)]
fn erode(m: &[bool], w: usize, h: usize, r: usize) -> Vec<bool> {
    let mut s = ErodeBuf::default();
    erode_into(m, w, h, r, &mut s);
    s.b
}

/// 침식 작업 칸(장면·검출마다 다시 씀: 할당 없음)
#[derive(Default)]
struct ErodeBuf {
    a: Vec<bool>,
    b: Vec<bool>,
    run: Vec<u32>,
}

/// 마스크 침식 결과를 s.b 에(가로 → 세로 두 번, 분리 가능)
fn erode_into(m: &[bool], w: usize, h: usize, r: usize, s: &mut ErodeBuf) {
    let n = w * h;
    s.a.clear();
    s.a.resize(n, false);
    s.b.clear();
    s.b.resize(n, false);
    let (a, b) = (&mut s.a, &mut s.b);
    let lim = 2 * r;
    for y in 0..h {
        let (mr, ar) = (&m[y * w..(y + 1) * w], &mut a[y * w..(y + 1) * w]);
        let mut run = 0usize;
        for x in 0..w {
            run = if mr[x] { run + 1 } else { 0 };
            if run > lim {
                ar[x - r] = true;
            }
        }
    }
    // 세로는 열마다 이어진 길이를 들고 줄 순서로 훑음(메모리를 차례로 읽게)
    s.run.clear();
    s.run.resize(w, 0);
    let run = &mut s.run;
    for y in 0..h {
        let ar = &a[y * w..(y + 1) * w];
        for x in 0..w {
            // 분기 없이: 칸이 켜졌으면 +1, 아니면 0
            run[x] = (run[x] + 1) * ar[x] as u32;
        }
        if y >= lim {
            let br = &mut b[(y - r) * w..(y - r + 1) * w];
            for x in 0..w {
                br[x] = run[x] as usize > lim;
            }
        }
    }
}

/// 얇고 넓은 수직면(두께 < 8 cm, 폭 > 0.8 m, 법선 수평)이면 벽 — 물체에서 뺀다
fn is_wall(p: &[(V3, [u8; 3])]) -> bool {
    if p.len() < 100 {
        return false;
    }
    let n = p.len() as f64;
    let m = [0, 1, 2].map(|k| p.iter().map(|q| q.0[k]).sum::<f64>() / n);
    let mut c = [[0.0; 3]; 3];
    for q in p {
        let d = sub(&q.0, &m);
        for i in 0..3 {
            for j in 0..3 {
                c[i][j] += d[i] * d[j] / n;
            }
        }
    }
    let (w, v) = eig_sym(&c);
    let sd = w.map(|x| x.max(0.0).sqrt());
    sd[0] * 2.0 < 0.08 && sd[1] * 4.0 > 0.8 && v[2][0].abs() < 0.35
}

/// 마스크 점을 1 cm 칸 26 이웃으로 이은 덩어리들(둘 이상일 때만 만듦)
struct Blobs {
    /// 점마다 덩어리 번호
    comp: Vec<u32>,
    /// 덩어리마다 굵은 칸(겹침 없음) · 점이 가장 많은 덩어리
    keys: Vec<Vec<u64>>,
    best: usize,
}

fn blobs(p: &[(V3, [u8; 3])]) -> Option<Blobs> {
    const BLOB_CELL: f64 = 0.01;
    if p.len() < 2 {
        return None;
    }
    let mut cells: FastMap<[i32; 3], (u32, u32)> = FastMap::default(); // 칸 → (점 수, 덩어리 번호)
    let at: Vec<[i32; 3]> = p.iter().map(|q| [0, 1, 2].map(|k| (q.0[k] / BLOB_CELL).floor() as i32)).collect();
    const NEW: u32 = u32::MAX;
    for c in &at {
        cells.entry(*c).or_insert((0, NEW)).0 += 1;
    }
    // 칸 단위 BFS: 칸마다 덩어리 번호
    let mut sizes: Vec<usize> = vec![];
    let mut stack = vec![];
    // 점 차례로 시작(칸 표의 차례는 실행마다 달라, 크기가 같은 덩어리 가운데 무엇을 가장 큰 것으로 고를지 바뀜)
    for c in &at {
        let e = cells.get_mut(c).unwrap();
        if e.1 != NEW {
            continue;
        }
        let id = sizes.len() as u32;
        e.1 = id;
        let mut size = e.0 as usize;
        stack.push(*c);
        while let Some(c) = stack.pop() {
            for i in 0..27 {
                let q = [c[0] + i % 3 - 1, c[1] + i / 3 % 3 - 1, c[2] + i / 9 - 1];
                if let Some(e) = cells.get_mut(&q)
                    && e.1 == NEW
                {
                    e.1 = id;
                    size += e.0 as usize;
                    stack.push(q);
                }
            }
        }
        sizes.push(size);
    }
    if sizes.len() < 2 {
        return None;
    }
    let best = (0..sizes.len()).max_by_key(|&i| sizes[i]).unwrap();
    let comp: Vec<u32> = at.iter().map(|c| cells[c].1).collect();
    let mut keys: Vec<Vec<u64>> = vec![vec![]; sizes.len()];
    for (q, &c) in p.iter().zip(&comp) {
        keys[c as usize].push(maps::key(&q.0, OBJ_SUP));
    }
    for k in &mut keys {
        k.sort_unstable();
        k.dedup();
    }
    Some(Blobs { comp, keys, best })
}

/// 옆 물체로 번진 마스크 덜어내기: 가장 큰 덩어리 말고 다른 덩어리가 이미 기억한 다른 물체의 칸에 대부분(SPILL_OWN) 들고
/// 그 물체가 가장 큰 덩어리와는 거의(SPILL_BIG) 안 겹치면 뺀다. (머그 마스크가 3 cm 옆 크레용 상자 옆면을 함께 덮어 두 물체가 한 물체가
/// 되던 것.) 한 물체가 깊이 표본 틈으로 여러 덩어리로 끊긴 경우(모델 깊이의 큰 물체)는 덩어리들이 같은 물체에 들거나 아직 아무 물체에도
/// 안 들어 그대로 남는다. 돌려줌: 뺀 점이 있나
fn drop_spill(p: &mut Vec<(V3, [u8; 3])>, b: &Blobs, mem: &maps::Memory) -> bool {
    const SPILL_OWN: f64 = 0.5;
    const SPILL_BIG: f64 = 0.2;
    let big = mem.owners(&b.keys[b.best]);
    let n_big = b.keys[b.best].len().max(1) as f64;
    let drop: Vec<bool> = b
        .keys
        .iter()
        .enumerate()
        .map(|(i, k)| {
            i != b.best
                && mem.owners(k).iter().any(|&(oid, c)| {
                    c as f64 >= SPILL_OWN * k.len() as f64 && (big.iter().find(|x| x.0 == oid).map_or(0, |x| x.1) as f64) < SPILL_BIG * n_big
                })
        })
        .collect();
    if !drop.contains(&true) {
        return false;
    }
    let mut it = b.comp.iter();
    p.retain(|_| !drop[*it.next().unwrap() as usize]);
    true
}

/// 검출 하나를 지도와 무관하게 끝까지 셈한 것
enum Lifted {
    /// 침식한 마스크 안 깊이 있는 화소가 모자람(수)
    Few(usize),
    /// 점이 거의 다 책상 높이(깊이 있는 화소 수, 책상 위 화소 수)
    Desk(usize, usize),
    /// 깊이 중앙값이 MAX_DEPTH_M 너머
    Far,
    Points(Box<LiftPts>),
}
struct LiftPts {
    /// 침식한 마스크
    mask: Vec<bool>,
    /// 깊이 중앙값(m)
    med: f64,
    pts: Vec<(V3, [u8; 3])>,
    blobs: Option<Blobs>,
    /// 물체에 넣을 모양(물체가 아니면 None) · 물체가 아닌 까닭. 둘 다 덩어리를 빼지 않았을 때의 것
    obs: Option<maps::Obs>,
    bad: Option<&'static str>,
}

/// 마스크 → 지도 틀의 점: 한 장면의 검출이 함께 쓰는 값
struct Lift<'a> {
    k: [f64; 4],
    r: M3,
    p: V3,
    floor_z: f64,
    min_depth: f64,
    depth: &'a Depth,
    own: &'a [u8],
    cover: Option<&'a [bool]>,
    w: usize,
    h: usize,
}

impl Lift<'_> {
    /// 점들이 물체가 아니면 까닭: 점이 모자람 · 벽 · 조각([`fragment`])
    fn not_object(&self, d: &seg::Det, pts: &[(V3, [u8; 3])]) -> Option<&'static str> {
        if pts.len() < 50 {
            return Some("few");
        }
        if is_wall(pts) {
            return Some("wall");
        }
        let [x1, y1, x2, y2] = d.box_.map(|v| v as usize);
        let border = [x1 <= 1, y1 <= 1, x2 + 1 >= self.w, y2 + 1 >= self.h].iter().filter(|b| **b).count();
        fragment(pts, self.floor_z, self.p[2], border)
    }

    fn run(&self, d: &seg::Det, rgb: &[u8]) -> Lifted {
        let Lift { k: [fx, fy, cx, cy], r, p: pwc, floor_z, min_depth, depth, own, cover, w, h } = *self;
        let [x1, y1, x2, y2] = d.box_.map(|v| v as usize);
        let (bw, bh) = (x2 - x1, y2 - y1);
        // 작업 칸(침식 · 유효 화소 · 표본 · 깊이)은 스레드에 하나 두고 다시 씀
        #[derive(Default)]
        struct Buf(ErodeBuf, Vec<u32>, Vec<(usize, usize, f64)>, Vec<f64>);
        thread_local! { static BUF: std::cell::RefCell<Buf> = Default::default(); }
        BUF.with_borrow_mut(|Buf(eb, valid, pix, zs)| {
        erode_into(&d.mask, bw, bh, 3, eb);
        let m = &eb.b;
        // 깊이 > --min-depth 판정(점 지도와 같은 문턱: 손목 카메라는 물체 윗면이 0.1 m 안팎): 원래 값이면 문턱 값 하나와 비교(나눗셈 없이 같은 판정)
        let raw_th = depth.raw().zip(depth.raw_above(min_depth));
        // 마스크 안 깊이 있는 화소 자리를 한 번 훑어 모아 두고(마스크·깊이를 두 번 읽지 않게) 수에 맞춘 간격으로 최대 약 OBJ_PIX 개를 고름
        valid.clear();
        for yy in 0..bh {
            let (mr, o0) = (&m[yy * bw..(yy + 1) * bw], (y1 + yy) * w + x1);
            match raw_th {
                Some((dr, th)) => {
                    let dr = &dr[o0..o0 + bw];
                    for xx in 0..bw {
                        if mr[xx] && dr[xx] as u32 >= th {
                            valid.push((o0 + xx) as u32);
                        }
                    }
                }
                None => {
                    for xx in 0..bw {
                        if mr[xx] && depth.at(o0 + xx) as f64 > min_depth {
                            valid.push((o0 + xx) as u32);
                        }
                    }
                }
            }
        }
        let cnt = valid.len();
        // 화소의 지도 높이(깊이가 없으면 None)
        let height = |u: usize, v: usize| {
            let z = depth.at(v * w + u) as f64;
            (z > min_depth).then(|| r[2][0] * (u as f64 - cx) / fx * z + r[2][1] * (v as f64 - cy) / fy * z + r[2][2] * z + pwc[2])
        };
        // 책상 위 물체인데 센서 깊이가 거의 빈 마스크(검은 볼트 · 광택: 적외선이 안 돌아옴): 둘레 책상 높이에 놓인 낮은 물체로 자리를 잡는다
        let on_desk = if depth.sensor() && [x1 > 1, y1 > 1, x2 + 1 < w, y2 + 1 < h] == [true; 4] {
            let n = m.iter().filter(|b| **b).count();
            let own_px = |o: usize| !own.is_empty() && slam::stream::self_px(own, o);
            let clean = || !(0..bw * bh).any(|i| m[i] && (own_px((y1 + i / bw) * w + x1 + i % bw) || cover.is_some_and(|c| c[(y1 + i / bw) * w + x1 + i % bw])));
            if n >= 80 && cnt * 2 < n && clean() { desk_around(&d.mask, [x1, y1, x2, y2], w, h, height, floor_z) } else { None }
        } else {
            None
        };
        if cnt < 80 && on_desk.is_none() {
            return Lifted::Few(cnt);
        }
        let step = (cnt / OBJ_PIX).max(1);
        pix.clear();
        // 책상(바닥)에 번진 마스크 화소는 뺀다: 바닥에서 깊이 오차(5 mm + 거리의 1 %) 안이거나 아래인 점(물체 몸통 깊이 · 크기가 책상으로 끌려가지 않게)
        let sample = |o: &u32| {
            let o = *o as usize;
            (o % w, o / w, depth.at(o) as f64)
        };
        let up = |u: usize, v: usize, z: f64| r[2][0] * (u as f64 - cx) / fx * z + r[2][1] * (v as f64 - cy) / fy * z + r[2][2] * z + pwc[2];
        if let Some(top) = on_desk {
            // 깊이는 모르고 자리만 안다: 책상 위 LOW_H 높이 면에 마스크를 내려놓음
            let inside: Vec<usize> = (0..bw * bh).filter(|&i| m[i]).collect();
            pix.extend(inside.iter().step_by((inside.len() / OBJ_PIX).max(1)).filter_map(|&i| {
                let (u, v) = (x1 + i % bw, y1 + i / bw);
                let down = r[2][0] * (u as f64 - cx) / fx + r[2][1] * (v as f64 - cy) / fy + r[2][2];
                let z = (top + LOW_H - pwc[2]) / down;
                (down < -0.2 && z > min_depth).then_some((u, v, z))
            }));
        } else {
            pix.extend(valid.iter().step_by(step).map(sample).filter(|&(u, v, z)| up(u, v, z) > floor_z + 0.005 + 0.01 * z));
        }
        // 센서 깊이에서만(깊이 모델은 책상 면이 고르지 않아 없는 낮은 물체가 생긴다):
        // 낮은 물체(볼트 · 젓가락)는 그 띠 안에 다 들어 버려진다: 둘레 책상의 실제 높이를 재서 그보다 솟은 점이면 둔다
        if pix.len() < 50
            && depth.sensor()
            && let Some(top) = desk_around(&d.mask, [x1, y1, x2, y2], w, h, height, floor_z)
        {
            pix.clear();
            pix.extend(valid.iter().step_by(step).map(sample).filter(|&(u, v, z)| up(u, v, z) > top));
        }
        if pix.len() < 50 {
            return Lifted::Desk(cnt, pix.len());
        }
        zs.clear();
        zs.extend(pix.iter().map(|q| q.2));
        let mid = zs.len() / 2;
        let med = *zs.select_nth_unstable_by(mid, |x, y| x.partial_cmp(y).unwrap()).1; // 정렬 대신 선택(같은 값)
        if med > MAX_DEPTH_M {
            return Lifted::Far;
        }
        // 깊이 허용 폭: 중앙값 둘레 3 × 1.4826 × MAD(물체가 마스크 대부분이면 몸통 깊이 폭), 아래는 D435 잡음(5 cm + 거리의 2 %),
        // 위는 거리의 25 % + 10 cm(이 폭만 쓰면 2 m 에서 ±0.6 m 라 모니터 마스크가 뒤 벽까지 끌고 왔다)
        for z in zs.iter_mut() {
            *z = (*z - med).abs();
        }
        let mad = *zs.select_nth_unstable_by(mid, |x, y| x.partial_cmp(y).unwrap()).1;
        let band = (3.0 * 1.4826 * mad).max(0.05 + 0.02 * med).min(0.25 * med + 0.1);
        let pts: Vec<(V3, [u8; 3])> = pix
            .iter()
            .filter(|q| (q.2 - med).abs() < band && !flying(depth, w, h, q.0, q.1, q.2))
            .map(|&(u, v, z)| {
                let o = (v * w + u) * 3;
                (add(&mv(&r, &[(u as f64 - cx) / fx * z, (v as f64 - cy) / fy * z, z]), &pwc), [rgb[o], rgb[o + 1], rgb[o + 2]])
            })
            .collect();
        let blobs = blobs(&pts);
        let bad = self.not_object(d, &pts);
        let obs = bad.is_none().then(|| maps::Obs::new(&pts, OBJ_SUP));
        Lifted::Points(Box::new(LiftPts { mask: m.clone(), med, pts, blobs, obs, bad }))
        })
    }
}

/// 책상 위에 놓인 납작한 것으로 보는 윗면 높이(m, 책상에서): 아래는 책상 자신과 종이, 위는 가구
const SLAB_Z: [f64; 2] = [0.015, 0.10];

/// 물체가 아닌 조각(이름을 붙여도 틀리는 검출): 바닥·천장 면(넓고 평평한 수평 면이 바닥 근처 또는 2 m 위), 공중의 얇은 수평 면(크기 상관없이),
/// 선처럼 가는 조각(책상 모서리 · 문틀: 한 축만 길고 나머지 두 축이 3 cm 안), 아주 작은 조각(가장 긴 축 2 cm 안: 책 위 테이프 · 지우개는 남김),
/// 화면 가장자리 셋 이상에 잘린 마스크(장면 대부분을 덮는 배경 조각). 다만 책상 위에 놓인 납작한 것(책 · 상자 뚜껑: 손목 카메라에는 늘 이렇게 잘린다)은 남김.
/// 그러면 Some(까닭)
fn fragment(p: &[(V3, [u8; 3])], floor_z: f64, cam_z: f64, border_sides: usize) -> Option<&'static str> {
    let n = p.len() as f64;
    let m = [0, 1, 2].map(|k| p.iter().map(|q| q.0[k]).sum::<f64>() / n);
    let mut c = [[0.0; 3]; 3];
    for q in p {
        let d = sub(&q.0, &m);
        for i in 0..3 {
            for j in 0..3 {
                c[i][j] += d[i] * d[j] / n;
            }
        }
    }
    let (w, v) = eig_sym(&c);
    // 표준편차 × 4 ≈ 고르게 퍼진 점의 폭
    let span = w.map(|x| x.max(0.0).sqrt() * 4.0);
    let slab = span[0] < 0.03 && v[2][0].abs() > 0.95 && (SLAB_Z[0]..SLAB_Z[1]).contains(&(m[2] - floor_z));
    if border_sides >= 3 && !slab {
        return Some("border");
    }
    if span[2] < 0.02 {
        return Some("tiny");
    }
    if span[1] < 0.03 && span[2] > 0.3 {
        return Some("sliver");
    }
    let flat = span[0] < 0.04 && span[1] > 1.0;
    let horizontal = v[2][0].abs() > 0.9;
    if flat && horizontal && (m[2] < floor_z + 0.15 || m[2] > floor_z + 2.0) {
        return Some("floor/ceiling");
    }
    // 공중의 평면은 물체가 아님: 카메라보다 30 cm 넘게 위(또는 바닥에서 2 m 넘게 위)의 얇고 수평에 가까운 면(천장 · 천장 조명 판 · 환풍구), 크기 상관없이
    if span[0] < 0.05 && v[2][0].abs() > 0.8 && (m[2] > cam_z + 0.3 || m[2] > floor_z + 2.0) {
        return Some("ceiling");
    }
    None
}

#[derive(Default)]
struct Clock {
    load: f64,
    seg: f64,
    vo: f64,
    map: f64,
    obj: f64,
    write: f64,
    n: u32,
    frame: Vec<f32>, // 장면마다 본 스레드가 쓴 시간(ms): 멈춤 최대·95 % 보기
    part: [f64; NPART], // 이번 장면 단계별 시간(초)
    part_max: [f32; NPART],
    part_sum: [f64; NPART],
    worst: Vec<(f32, u32, [f32; NPART])>, // 가장 긴 장면 몇 개: (ms, 장면 번호, 단계별 ms)
    lag: Vec<f32>, // 밀림: 장면을 끝낸 시각 − 나올 시각(초)
    t_span: (f64, f64), // 지도에 넣은 장면의 첫·끝 찍은 시각
}

/// 본 스레드 장면 단계(가장 긴 장면이 어디서 오는지 보기)
const PART_NAMES: [&str; 12] = ["graph", "install", "rb_start", "vo", "map", "obj", "motion", "pts", "scene_write", "view_write", "merge", "prune"];
const NPART: usize = PART_NAMES.len();
#[derive(Clone, Copy)]
enum P { Graph, Install, RbStart, Vo, Map, Obj, Motion, Pts, Scene, View, Merge, Prune }

impl Clock {
    fn add(&mut self, p: P, c: Instant) {
        self.part[p as usize] += c.elapsed().as_secs_f64();
    }
    fn end_frame(&mut self, ms: f32, kf: u32) {
        self.frame.push(ms);
        let pm: [f32; NPART] = self.part.map(|x| (x * 1e3) as f32);
        for i in 0..NPART {
            self.part_max[i] = self.part_max[i].max(pm[i]);
            self.part_sum[i] += self.part[i];
        }
        self.part = [0.0; NPART];
        self.worst.push((ms, kf, pm));
        if self.worst.len() > 16 {
            self.worst.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
            self.worst.truncate(8);
        }
    }
    fn parts_json(&mut self) -> serde_json::Value {
        self.worst.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        self.worst.truncate(8);
        let n = self.frame.len().max(1) as f64;
        let named = |v: &[f32; NPART]| -> serde_json::Map<String, serde_json::Value> {
            PART_NAMES.iter().zip(v).filter(|(_, x)| **x >= 0.5).map(|(k, x)| (k.to_string(), json!((*x * 10.0).round() / 10.0))).collect()
        };
        json!({
            "max": named(&self.part_max),
            "mean": named(&self.part_sum.map(|x| (x / n * 1e3) as f32)),
            "worst": self.worst.iter().map(|(ms, kf, p)| json!({"kf": kf, "ms": ms.round(), "parts": named(p)})).collect::<Vec<_>>(),
        })
    }
}

/// 한 장면의 '대략 수평'인 가장 큰 면(바닥·책상)을 RANSAC 으로 찾아 그 위쪽 법선을 세계 좌표로(IMU 없이 중력 방향 단서).
/// 여러 장면의 법선을 모아 다수결로 수평을 정한다(gravity 합의).
/// floor_only: 카메라보다 0.3 m 넘게 아래인 면만(실시간: 천장 · 책상 위를 바닥으로 잡지 않게)
fn up_normal(depth: &Depth, w: usize, h: usize, k: [f64; 4], r: &M3, floor_only: bool, max_deg: f64, near: f64) -> Option<V3> {
    let [fx, fy, cx, cy] = k;
    let mut pts: Vec<V3> = vec![];
    for v in (0..h).step_by(8) {
        for u in (0..w).step_by(8) {
            let z = depth.at(v * w + u) as f64;
            if z > near && z < 4.0 {
                pts.push([(u as f64 - cx) / fx * z, (v as f64 - cy) / fy * z, z]);
            }
        }
    }
    if pts.len() < 200 {
        return None;
    }
    let up_c = [r[2][0], r[2][1], r[2][2]]; // 지금 가정한 세계 위(z)를 카메라 좌표로(Rᵀ·ẑ)
    let mut seed = 0x2545F4914F6CDD1Du64;
    let mut rnd = |m: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % m as u64) as usize
    };
    let (mut best_n, mut best_c) = ([0.0; 3], 0usize);
    for _ in 0..300 {
        let (a, b, c) = (pts[rnd(pts.len())], pts[rnd(pts.len())], pts[rnd(pts.len())]);
        let mut n = cross(&sub(&b, &a), &sub(&c, &a));
        let l = norm(&n);
        if l < 1e-6 {
            continue;
        }
        n = n.map(|x| x / l);
        if dot(&n, &up_c) < 0.0 {
            n = n.map(|x| -x);
        }
        if dot(&n, &up_c) < max_deg.to_radians().cos() {
            continue; // 가정한 위에서 max_deg 넘게 기운 면(벽)은 제외
        }
        let d = dot(&n, &a);
        if floor_only && d > -0.3 {
            continue; // 위쪽(가정한 위 기준) 면 = 천장 · 높은 면
        }
        let cnt = pts.iter().filter(|q| (dot(&n, q) - d).abs() < 0.02 + 0.01 * q[2]).count();
        if cnt > best_c {
            (best_n, best_c) = (n, cnt);
        }
    }
    if best_c < pts.len() / 5 {
        return None;
    }
    Some(mv(r, &best_n))
}

/// 기본 모델: 분할(C-RADIOv4 → SAM 3 점 격자 자동 마스크 models/sam3 + models/radio/C-RADIOv4-SO400M, 물체만 · 이름 없음)과 실내 이름 표.
/// 모델 파일 = common::models::find(모델 폴더들 차례). `--embed off` · `--vocab off` 로 끔.
mod models {
    use common::models::find;
    use std::path::PathBuf;
    /// 처음 있는 파일(없으면 첫 후보: 여는 곳에서 경로째 알림)
    fn first(c: Vec<PathBuf>) -> String {
        c.iter().find(|p| p.exists()).unwrap_or(&c[0]).to_string_lossy().into_owned()
    }
    /// SAM 3 모델 폴더 + C-RADIOv4 등뼈 · 적응 머리. 빠진 파일이 있으면 첫 파일과 받는 명령을 한 줄로 알리고 끝낸다
    pub fn seg() -> String {
        let need = ["sam3/model.safetensors", "sam3/vocab.json", "sam3/merges.txt", "radio/C-RADIOv4-SO400M/model.safetensors", "radio/C-RADIOv4-SO400M/adaptors.safetensors"];
        if let Some(r) = need.iter().find(|r| !find(r).exists()) {
            common::models::missing(r);
        }
        find("sam3/model.safetensors").parent().unwrap().to_string_lossy().into_owned()
    }
    /// 분할이 RADIO → SAM 3 이면 이름 · 검색 벡터를 그 RADIO 의 siglip2-g 머리에서(풀링 머리가 없으면 받는 명령을 알리고 끝낸다)
    pub fn radio_names(seg: &str) -> bool {
        if !std::path::Path::new(seg).join("vocab.json").exists() {
            return false;
        }
        if !radio_head().exists() {
            common::models::missing("siglip2-g/vision_head.safetensors");
        }
        true
    }
    /// SigLIP2-giant 글 벡터(저장소 vocab/siglip2-g/, 없으면 모델 폴더의 siglip2-g/)
    pub fn vocab() -> String {
        voc("siglip2-g/indoor.voc")
    }
    /// 뷰어 글 검색용 SigLIP2-giant 구절 벡터(vocab/phrases.txt 를 글 탑으로 한 번 만든 것)
    pub fn phrases() -> String {
        voc("siglip2-g/phrases.voc")
    }
    pub fn structural() -> String {
        voc("siglip2-g/structural.voc")
    }
    /// `--embed radio` 의 풀링 머리 파일
    pub fn radio_head() -> PathBuf {
        find("siglip2-g/vision_head.safetensors")
    }
    /// 저장소 vocab/ 의 글 벡터 파일(작업 폴더 · 모델 폴더 · 실행 파일 옆 · 실행 파일 위 저장소 순)
    fn voc(file: &str) -> String {
        let mut c = vec![PathBuf::from("vocab").join(file), find(file)];
        if let Some(e) = std::env::current_exe().ok().and_then(|e| e.parent().map(|p| p.to_path_buf())) {
            c.push(e.join("vocab").join(file));
            c.push(e.join("../../vocab").join(file));
        }
        first(c)
    }
    /// 이름마다 흔한 크기(vocab/sizes.txt)
    pub fn sizes() -> String {
        voc("sizes.txt")
    }
    /// 모양 완성 가중치(모델 폴더들 차례)
    pub fn complete() -> String {
        first(vec![find("complete/adapointr_pcn.safetensors")])
    }
    /// 인자를 안 주면 기본, "off" 면 끔
    pub fn opt(v: Option<String>, def: fn() -> String) -> Option<String> {
        match v {
            Some(s) if s == "off" || s == "none" => None,
            Some(s) => Some(s),
            None => Some(def()),
        }
    }
}

/// 물체 점 꼭대기: 높이의 95 % 분위(위로 뜬 번짐 점 몇 개에 끌리지 않게). 완성 모양은 이 위 5 mm 까지만(maps::SHAPE_CAP)
fn top_p95(p: &[([f32; 3], [u8; 3])]) -> f32 {
    let mut z: Vec<f32> = p.iter().map(|q| q.0[2]).collect();
    if z.is_empty() {
        return f32::MIN;
    }
    let i = (z.len().saturating_sub(1) * 95) / 100;
    *z.select_nth_unstable_by(i, f32::total_cmp).1
}

/// 보이는 이름: 물체 벡터로 고른 실내 낱말(아직 없으면 None)
fn shown_name(o: &maps::Obj) -> Option<(String, f32)> {
    o.name()
}

/// 이름이 아직 없는 물체
const NAMELESS: &str = "object";

fn make_seg(path: &str, whole: bool) -> Box<dyn seg::Segmenter + Send> {
    if let Some(x) = path.strip_prefix("sim:") {
        return Box::new(segsim::Timed::new(x, whole));
    }
    if path == "none" {
        return Box::<segsim::NoSeg>::default();
    }
    Box::new(seg::PcSeg::new(path))
}

/// 장면 하나를 분할: 검출과, 분할기가 함께 낸 물체 정체 특징(RADIO → SAM 3 은 같은 RADIO 의 dino_v3_7b · siglip2-g 머리).
/// TUM · 장면 표 입력이 쓴다(스트림 입력은 분할 단계 스레드가 같은 일을 함). 특징을 버리면 정체 쪽이 공유 특징만 기다려 생김새 기록이 비고
/// 옮겨짐 잇기 · 병합이 생김새 없이 돈다
fn seg_frame(seg: &mut dyn seg::Segmenter, rgb: &[u8], w: usize, h: usize) -> (Option<Vec<seg::Det>>, Option<ident::Feat>) {
    // 분할 대역(--seg-cache)은 남겨 둔 결과를 바로
    let mut look = None;
    if let Some(dets) = seg.direct(rgb, w, h, &mut look) {
        return (Some(dets), look);
    }
    let (mut inp, mut raw) = std::mem::take(seg.scratch());
    seg::seg_pre(rgb, w, h, &mut inp);
    seg.infer(&inp, &mut raw);
    // 실패한 분할(stopped)은 분할하지 않은 장면
    let (dets, look) = ((!std::mem::take(&mut raw.stopped)).then(|| std::mem::take(&mut raw.dets)), raw.look.take());
    *seg.scratch() = (inp, raw);
    (dets, look)
}

/// 앞 분할 장면과 같은 자리에서 바뀐 것 없이 찍어 분할하지 않은 사진: 빈 자리 판정만 새로 잰 깊이로 한 번 더 한다
#[derive(Clone, Copy, PartialEq)]
enum Again {
    No,
    /// 그 분할이 도는 동안 온 사진
    Twin,
    /// 팔이 쉬어 분할을 쉬는 동안의 사진: 그 장면에서 본 물체를 지금도 본 것으로(last_seen)
    Rest,
}

struct Frame {
    t: f64,
    /// 팔이 움직이며 찍음(팔 카메라 실시간 입력만)
    moving: bool,
    p: V3,
    r: M3,
    rgb: Vec<u8>,
    w: usize,
    h: usize,
    depth: Depth,
    dets: Option<Vec<seg::Det>>, // 이번 장면에 분할을 안 돌렸으면 None(--every 사이 · 밀릴 때 가까운 장면 건너뜀)
    load: f64,
    seg: f64,
    lost: bool,       // 스트림 입력에서 위치를 놓친 장면(지도·물체에 넣지 않음)
    held: bool,       // 스트림: 맡아 둘 장면(믿는 지도와 이어지면 다시 쌓기 때 지도에 들어감)
    held_live: bool,  // 맡아 둘 장면이지만 위치는 화면에 바로(IMU 모드 임시 위치)
    gravity: bool,    // 스트림: 지도 z 가 중력 위(IMU)
    no_map: bool,     // 스트림: 위치만(IMU 로 이어 붙인 구간 · 영상이 IMU 와 어긋난 뒤), 지도 · 물체 · 보관에 넣지 않음
    anchor: u32,      // 스트림: 기준 지도 노드 id(0 = 없음)
    graph: Vec<stream::Node>, // 스트림: 이 장면 앞에 온 그래프 블록 노드
    t_in: Option<Instant>,    // 스트림: 루프가 받은 때
    t_ready: Option<Instant>, // 스트림: 분할 단계를 마친 때
    rides: Vec<ride::Ride>, // 스트림(팔 입력): 이 장면까지 물리가 움직인 물체들
    grasp: Option<slam::stream::Grasp>, // 스트림(팔 입력): 집게가 쥔 물체(물체 틀 → 카메라)
    own: Vec<u8>, // 스트림(팔 입력): 로봇 자기 화소 비트(slam::stream::SELF_MASK, 비면 없음)
    look: Option<ident::Feat>, // 스트림: 물체 정체 특징(분할 단계가 냄, 분할하지 않은 장면은 None)
    again: Again,
}

/// 스트림 분할 단계별 걸린 시간 합(초)과 분할 횟수, 분할한 구간의 벽시계 길이(초).
/// infer = 올린 때부터 결과까지(비동기면 분할 스레드에 있던 시간), sub = 올리기 호출, take = 끝 알림을 받고 결과를 맞추는 데 쓴 시간
#[derive(Default, Clone, Copy)]
struct SegStages {
    pre: f64,
    infer: f64,
    post: f64,
    sub: f64,
    take: f64,
    n: u32,
    wall: f64,
    /// 로봇(집게)으로 뺀 검출 수
    own: usize,
}

/// 스트림 장면 하나가 분할 단계(전처리 → 추론 → 후처리)를 지나며 들고 다니는 것. 분할을 안 하는 장면(위치 놓침·생략)도 순서를 지키려 같은 길로 지나간다.
struct SegJob {
    sf: stream::StreamFrame,
    depth: Depth, // 받은 u16 그대로(쓸 때 미터로)
    do_seg: bool, // 이 장면에 분할을 돌림(위치를 놓친 장면은 늘 false)
    load: f64,
    graph: Vec<stream::Node>,
    bufs: (seg::SegIn, seg::SegRaw), // 전처리 결과, 추론 결과(다시 쓰는 버퍼)
    dets: Option<Vec<seg::Det>>, // 실행기가 단계를 거치지 않고 바로 준 결과(--seg-cache)
    t_front: f64, // 고른 뒤 전처리 끝까지(깊이 변환 + 전처리)
    t: [f64; 3],  // 전처리, 추론, 후처리
    t_sub: f64,   // 올리기 호출
    t_take: f64,   // 끝 알림 뒤 결과 맞추기
    t_in: Instant, // 루프가 장면을 받은 때(장면 지연 재기)
    eye: Eye,
}

/// 실시간 팔 입력에서 이 사진을 언제 분할할지 고르는 데 쓰는 것
#[derive(Default)]
struct Eye {
    /// 줄인 사진(팔 카메라 실시간 입력만)
    look: Option<still::Look>,
    /// 팔이 움직이며 찍음
    moving: bool,
    /// 바로 앞에 올린 사진과 같은 자리에서 바뀐 것 없이 찍음
    same: bool,
    /// 그런 사진을 충분히 분할해 분할을 쉼(REST_N)
    rest: bool,
}

/// 분할 단계 3 — 후처리: 집게에 그려진 검출 빼기, 본 스레드에 넘길 장면으로 묶음. 버퍼는 돌려준다.
fn seg_stage_post(mut j: SegJob, s: &mut SegStages) -> (Frame, (seg::SegIn, seg::SegRaw)) {
    if j.do_seg {
        delay::mark("seg_end", j.sf.t);
    }
    let (w, h, lost, held, gravity, no_map) = (j.sf.w, j.sf.h, j.sf.lost(), j.sf.held(), j.sf.gravity(), j.sf.no_map());
    let held_live = j.sf.held_live();
    let dets = j.do_seg.then(|| {
        let c = Instant::now();
        let mut d = j.dets.take().unwrap_or_else(|| std::mem::take(&mut j.bufs.1.dets));
        // 집게(로봇 자기 화소)에 그려진 검출은 물체가 아님
        s.own += seg::drop_self(&mut d, &j.sf.self_mask, w, h);
        j.t[2] = c.elapsed().as_secs_f64();
        SEG_DONE.lock().unwrap().push_back(Instant::now());
        (s.pre, s.infer, s.post, s.sub, s.take, s.n) = (s.pre + j.t[0], s.infer + j.t[1], s.post + j.t[2], s.sub + j.t_sub, s.take + j.t_take, s.n + 1);
        d
    });
    let mut sf = j.sf;
    let f = Frame { t: sf.t, moving: j.eye.moving, p: sf.p, r: sf.r, rgb: std::mem::take(&mut sf.rgb), w, h, depth: j.depth, dets, load: j.load, seg: j.t_front + j.t[1] + j.t[2], lost, held, held_live, gravity, no_map, anchor: sf.anchor, graph: j.graph,
        t_in: Some(j.t_in), t_ready: Some(Instant::now()), rides: std::mem::take(&mut sf.rides), grasp: sf.grasp.map(|g| mem_grasp(g, sf.flags)), own: std::mem::take(&mut sf.self_mask), look: j.bufs.1.look.take().filter(|_| j.do_seg), again: if j.eye.rest { Again::Rest } else { Again::No } };
    (f, j.bufs)
}

/// 처리 루프가 잠드는 곳 · 깨우개 · 분할 끝 줄 · 저장 시각(실행마다 같은 것: 리셋으로 run 을 다시 불러도 그대로)
struct LoopIo {
    poll: common::rt::Poll,
    /// 장면 입력(같은 프로세스 위치 프로그램의 큐)이 깨움
    w_in: std::sync::Arc<common::rt::Waker>,
    /// 뷰어 버튼 · 뷰 줄이 깨움
    w_misc: std::sync::Arc<common::rt::Waker>,
    /// IMU 표본이 깨움(뷰어가 있는 IMU 모드 실시간)
    w_imu: std::sync::Arc<common::rt::Waker>,
    /// 장면 사이 위치를 낼 pose.json
    fast_out: Option<PathBuf>,
    /// 뷰어 서버(--serve): 듣는 소켓 · 연결이 이 루프 epoll 에
    /// 비상 열 보호(선택 일만 줄임)
    thermal: thermal::Thermal,
    seg_tx: common::rt::DoneTx<u64>,
    seg_rx: common::rt::DoneRx<u64>,
    /// 분할 실행기가 비동기(올리고 끝 알림을 받음)인지
    seg_async: bool,
    toks: Vec<u64>,
    out: PathBuf,
    save_every: f64,
    last_save: Instant,
    /// 계측: 루프 한 바퀴(깬 뒤 다시 잠들 때까지) 시간
    turns: u64,
    turn_max: f32,
    turn_sum: f64,
    turn_t0: Option<Instant>,
    /// 루프 단계별 시간 합(초): 입력 · 위치 추적, 분할 올리기, 분할 받기 · 후처리, 뷰어 · 기타, 물체 기억(풀)
    stage: [f64; 5],
}

const STAGE_NAMES: [&str; 5] = ["track", "submit", "post", "misc", "memory_pool"];

const T_IN: u64 = 1;
const T_SEG: u64 = 2;
const T_MISC: u64 = 3;
const T_IMU: u64 = 4;

impl LoopIo {
    fn new(a: &Args, argv: &common::cli::Argv) -> LoopIo {
        let mut poll = common::rt::Poll::new();
        let w_in = poll.waker(T_IN);
        let w_seg = poll.waker(T_SEG);
        let w_misc = poll.waker(T_MISC);
        let w_imu = poll.waker(T_IMU);
        let (seg_tx, seg_rx) = common::rt::done(w_seg);
        let wm = w_misc.clone();
        common::control::on_signal(move || wm.wake());
        LoopIo { poll, w_in, w_misc, w_imu, fast_out: None, thermal: thermal::Thermal::from_args(argv), seg_tx, seg_rx, seg_async: false, toks: vec![], out: a.out.clone(), save_every: if a.serve.is_some() { a.save_every } else { 0.0 },
                 last_save: Instant::now(), turns: 0, turn_max: 0.0, turn_sum: 0.0, turn_t0: None, stage: [0.0; 5] }
    }
    fn waker(&self) -> std::sync::Arc<common::rt::Waker> {
        self.w_misc.clone()
    }
    /// 할 일이 생길 때까지 잠듦(timeout: 다음 마감). 저장 마감도 함께
    fn sleep(&mut self, timeout: Option<std::time::Duration>) {
        if let Some(c) = self.turn_t0.take() {
            let ms = c.elapsed().as_secs_f32() * 1e3;
            (self.turns, self.turn_sum, self.turn_max) = (self.turns + 1, self.turn_sum + ms as f64, self.turn_max.max(ms));
        }
        let save = (self.save_every > 0.0).then(|| std::time::Duration::from_secs_f64((self.save_every - self.last_save.elapsed().as_secs_f64()).max(0.0)));
        let t = match (timeout, save) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let min = |a: Option<std::time::Duration>, b: Option<std::time::Duration>| match (a, b) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let t = min(t, self.thermal.timeout());
        #[cfg(target_os = "linux")]
        for fd in std::mem::take(&mut *stream::NEW_FDS.lock().unwrap()) {
            self.poll.add_fd(fd, T_IN, false);
        }
        let mut toks = std::mem::take(&mut self.toks);
        self.poll.wait(&mut toks, t);
        self.toks = toks;
        self.turn_t0 = Some(Instant::now());
    }
    /// 뷰어 저장 버튼 · --save-every: 메모리 기억 폴더를 디스크에(기록 줄에서, 루프는 기다리지 않음)
    fn misc(&mut self) {
        // 비상 열 보호: 1 단 = 신경망 루프(MegaLoc)를 노드 3 개에 하나로. 분할 · 위치 추적은 그대로
        if let Some(l) = self.thermal.check() {
            slam::lcnet::throttle(l >= 1);
            common::info!("열 보호 {l} 단: {}", self.thermal.json());
        }
        let due = self.save_every > 0.0 && self.last_save.elapsed().as_secs_f64() >= self.save_every;
        if common::control::take_save() || due {
            self.last_save = Instant::now();
            let (dir, view) = (self.out.clone(), out::view_now());
            let job = move || {
                let c = Instant::now();
                let n = out::save(&dir, view);
                if c.elapsed().as_secs_f64() > 0.5 {
                    common::info!("기억 폴더 저장이 늦음: 바뀐 파일 {n} 개, {:.2} 초", c.elapsed().as_secs_f64());
                }
            };
            match out::io_lane() {
                Some(l) => l.push(move |_| job()),
                None => job(),
            }
        }
    }
    fn json(&self) -> serde_json::Value {
        json!({"turns": self.turns, "turn_ms_mean": self.turn_sum / self.turns.max(1) as f64, "turn_ms_max": self.turn_max, "sleeps": self.poll.sleeps, "thermal": self.thermal.json(),
               "stage_s": STAGE_NAMES.iter().zip(self.stage).map(|(n, v)| (n.to_string(), json!((v * 1e3).round() / 1e3))).collect::<serde_json::Map<_, _>>()})
    }
}

/// 줄에 맡긴 일 하나의 결과(끝났는지 보기 · 기다려 받기)
struct Pending<T> {
    rx: std::sync::mpsc::Receiver<T>,
    got: Option<T>,
}
impl<T: Send + 'static> Pending<T> {
    fn on(lane: &mut common::rt::Lane<()>, f: impl FnOnce() -> T + Send + 'static) -> Pending<T> {
        let (tx, rx) = std::sync::mpsc::channel();
        lane.push(move |_| {
            let _ = tx.send(f());
        });
        Pending { rx, got: None }
    }
    fn is_finished(&mut self) -> bool {
        if self.got.is_none() {
            self.got = self.rx.try_recv().ok();
        }
        self.got.is_some()
    }
    fn join(mut self) -> T {
        if self.got.is_none() && rayon::current_thread_index().is_some() {
            // 풀 일꾼에서 기다림: 그 일(다시 쌓기)을 이 일꾼이 대신 돌 수도 있게
            common::rt::wait_until(|| self.is_finished());
        }
        self.got.take().unwrap_or_else(|| self.rx.recv().expect("줄 일"))
    }
}

/// 분할 길에 들어간 장면의 자리
enum FlSt {
    /// 분할 결과까지 다 있음(분할 안 함 · 동기 실행기)
    Ready,
    /// 분할 자리를 기다림
    Wait,
    /// 분할 스레드에 올림: (작업 번호, 표, 올린 때)
    Run(i32, u64, Instant),
    /// 분할 끝 알림을 받음
    Done(i32, Instant),
}

/// 장면 입력 · 분할 올리기 · 받기를 처리 루프 안에서: 장면마다 (분할 차례면) 복사해 분할 자리가 나면 올리고, 끝 알림이 오면
/// 올린 차례대로 후처리해 본 처리(물체 기억)에 넘긴다. 분할을 기다리는 동안 루프는 잠들고(끝 알림 · 새 장면이 깨움) 다른 장면 일을 한다
struct Driver {
    seg: Box<dyn seg::Segmenter + Send>,
    seg_async: bool,
    rd: Option<stream::StreamReader>,
    first: Option<stream::StreamFrame>,
    /// --stream-rate: 아직 때가 안 된 장면
    held: Option<stream::StreamFrame>,
    ended: bool,
    pace0: Instant,
    pace_t0: f64,
    /// 마지막으로 받은 장면의 밀림(초): 입력을 따라잡으면 밀림 기준을 여기로 옮김
    last_late: Option<f64>,
    /// 방금 받은 장면을 읽기가 ARRIVED_WAIT 넘게 기다려 받음(입력을 따라잡음)
    arrived: bool,
    rate: f64,
    lag_on: bool,
    drop_late: bool,
    k0: [f64; 4],
    pose_out: Option<PathBuf>,
    cam_t: Instant, // 마지막으로 카메라 화면(cam.jpg)을 건 때
    n: usize,
    n_corr: u32,
    dropped: u32,
    graph: Vec<stream::Node>,
    last_seg: Option<([f64; 3], [[f64; 3]; 3], usize)>,
    bufs: Vec<(seg::SegIn, seg::SegRaw)>,
    q: std::collections::VecDeque<(SegJob, FlSt)>,
    jobs: usize,
    busy: usize,
    tag: u64,
    stats: SegStages,
    c_seg0: Option<Instant>,
    t_got: Instant,
    want: Option<Instant>,
    read_s: f64,
    /// 팔 카메라 실시간 입력: 사진을 골라 분할([`Eye`])
    pick: bool,
    /// 마지막으로 올린 사진과, 그 자리에서 바뀐 것 없이 잇달아 분할한 수 · 올린 때
    sent: Option<(still::Look, u32, Instant)>,
    /// 도는 분할이 버려도 되는 것(움직이며 찍었거나 이미 분할한 장면을 다시 봄). 하나를 버렸으면 다음 것은 끝까지 돌림
    cheap: bool,
    gave_up: bool,
    /// 도는 사진 뒤에 온, 그 사진과 같은 사진들(처음 · 마지막): 끝나면 함께 넣음
    twins: Vec<SegJob>,
    /// 쉬는 동안 분할 없이 넘긴 마지막 때 · 앞 장면의 카메라 자세
    idle_t: Option<Instant>,
    last_cam: Option<(M3, V3)>,
    /// 물리가 움직이는 물체들: 받은 장면마다 이어 본 것
    rides: ride::Track,
    /// 지도를 지울 때부터 쥐고 있음
    stale: bool,
}

/// 팔이 쉬어 사진이 그대로면 이만큼 분할한 뒤 쉰다. 물체를 화면에 내거나(SHOW_OBS) 없어진 것으로 보는 장 수(maps::LOW_NEED)의 두 배 남짓
const REST_N: u32 = 12;
/// 쉬는 동안에도 이 초마다 한 장은 분할하고(견주기가 놓친 작은 바뀜), 분할 없는 장면은 IDLE_S 초마다 하나만 넘김(기억의 시계 · 뒤처리)
const REST_S: f64 = 10.0;
const IDLE_S: f64 = 1.0;
/// 분할 하나에 함께 넣는 같은 사진 수의 상한: 치운 물체는 다섯 장(maps::LOW_NEED) 비어 보여야 지우므로 분할 두 번이면 찬다
const TWINS: usize = 2;

impl Driver {
    #[allow(clippy::too_many_arguments)]
    fn new(a: &Args, seg: Box<dyn seg::Segmenter + Send>, rd: Option<stream::StreamReader>, first: Option<stream::StreamFrame>, pace0: Instant, pace_t0: f64, lag_on: bool, io: &LoopIo) -> Driver {
        // 함께 올려 둘 수: 실시간은 한 장(더 올리면 장면 지연만 늚). 결과를 늘 같게 하는 재생(--no-drop)은 모든 분할 장면을 어차피 차례대로 하므로
        // 다음 장면도 미리 올려 둬 앞 장면이 끝나는 즉시 이어 돌게 한다(루프가 위치 추적 중이어도 실행기가 쉬지 않음)
        let jobs = if io.seg_async && a.no_drop { 2 } else { 1 };
        let arm = first.as_ref().is_some_and(|f| !f.joints.is_empty());
        Driver {
            seg_async: io.seg_async,
            seg,
            k0: first.as_ref().map_or([0.0; 4], |f| f.k),
            rd,
            first,
            held: None,
            ended: false,
            pace0,
            pace_t0,
            last_late: None,
            arrived: false,
            rate: a.stream_rate,
            lag_on,
            drop_late: !a.no_drop,
            pose_out: viewer_live(a).then(|| a.out.join("pose.json")),
            cam_t: Instant::now(),
            n: 0,
            n_corr: 0,
            dropped: 0,
            graph: vec![],
            last_seg: None,
            bufs: vec![],
            q: Default::default(),
            jobs,
            busy: 0,
            tag: 0,
            stats: SegStages::default(),
            c_seg0: None,
            t_got: Instant::now(),
            want: None,
            read_s: 0.0,
            pick: io.seg_async && !a.no_drop && arm,
            sent: None,
            cheap: false,
            gave_up: false,
            twins: vec![],
            idle_t: None,
            last_cam: None,
            rides: Default::default(),
            stale: BASE_FROM.lock().unwrap().is_finite(),
        }
    }

    /// 루프: 입력이 끝나고 분할 길이 빌 때까지. 돌려줌: 분할 실행기(다음 실행 · 리셋이 이어 씀)
    fn run(mut self, a: &Args, seq: &tum::Tum, io: &mut LoopIo, body: &mut (dyn FnMut(Option<Frame>) + Send)) -> Box<dyn seg::Segmenter + Send> {
        if self.rd.is_none() {
            self.run_tum(a, seq, body);
            return self.seg;
        }
        // 물체 기억(마스크 → 점 · 병합 · 지도)은 물체 기억 스레드 하나에서 한 장씩 차례로: 루프는 그동안 다음 장면 위치 추적 · 분할 올리기를 겹쳐 한다.
        // 상태는 물체 기억 일이 쥐고(뮤텍스, 한 번에 하나라 다툼 없음) 장면 순서는 그대로 → 결과 같음.
        // 작업 풀 일로 두면 안 된다: 물체 기억은 점 줄(압축 · 점 격자)을 기다리는데, 점 줄 일꾼이 펼치기(par_iter) 중에 이 일을 훔쳐 돌면
        // 점 줄이 그 밑에 깔린 채 서로 기다려 멈춘다(fr3 long_office --every 2 에서 475 장째 멈춤, gdb: pts_grid → join → settle → wait_ready)
        let mem = std::sync::Mutex::new(body);
        let busy = std::sync::atomic::AtomicBool::new(false);
        let mem_ns = std::sync::atomic::AtomicU64::new(0);
        let mut mq: std::collections::VecDeque<Frame> = Default::default();
        let wk = io.waker();
        let seg = std::thread::scope(|sc| {
        let (mtx, mrx) = std::sync::mpsc::channel::<Frame>();
        {
            let (mem, busy, wk, mem_ns) = (&mem, &busy, wk.clone(), &mem_ns);
            std::thread::Builder::new().name("memory".into()).spawn_scoped(sc, move || {
                let (_, mask) = out::layout(out::Role::Points);
                common::threads::apply(0, mask);
                common::prof::track_thread();
                for f in mrx {
                    let c = Instant::now();
                    (mem.lock().unwrap())(Some(f));
                    mem_ns.fetch_add(c.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    busy.store(false, std::sync::atomic::Ordering::Release);
                    wk.wake();
                }
            }).expect("물체 기억 스레드");
        }
        loop {
            // 물체 기억 일이 비었으면 다음 장면을 넘김
            if !busy.load(std::sync::atomic::Ordering::Acquire) {
                if let Some(f) = mq.pop_front() {
                    busy.store(true, std::sync::atomic::Ordering::Release);
                    let _ = mtx.send(f);
                }
            }
            let mut progress = false;
            // 분할 끝 알림
            for tag in io.seg_rx.try_iter() {
                if let Some(f) = self.q.iter_mut().find(|f| matches!(f.1, FlSt::Run(_, t, _) if t == tag)) {
                    if let FlSt::Run(id, _, c) = f.1 {
                        f.1 = FlSt::Done(id, c);
                    }
                }
            }
            // 앞 장면부터 차례로 본 처리(물체 기억)로
            let c_st = Instant::now();
            while mq.len() < 2 && self.q.front().is_some_and(|f| matches!(f.1, FlSt::Ready | FlSt::Done(..))) {
                let (job, st) = self.q.pop_front().unwrap();
                progress = true;
                let Some(f) = self.finish(job, st) else { continue };
                let twins = self.twins_of(&f);
                mq.push_back(f);
                mq.extend(twins);
            }
            io.stage[2] += c_st.elapsed().as_secs_f64();
            if !mq.is_empty() && !busy.load(std::sync::atomic::Ordering::Acquire) {
                continue;
            }
            let c_st = Instant::now();
            self.submit_waiting();
            io.stage[1] += c_st.elapsed().as_secs_f64();
            let c_st = Instant::now();
            if let Some(rd) = self.rd.as_mut() {
                rd.service(); // 실시간: 준비된 카메라 장면은 모두 위치 추적에
            }
            if !self.ended {
                progress |= self.pull(a);
            }
            io.stage[0] += c_st.elapsed().as_secs_f64();
            let c_st = Instant::now();
            io.misc();
            if let (Some(pp), Some(rd)) = (io.fast_out.as_ref(), self.rd.as_ref()) {
                if let Some((t, ts, twc)) = rd.fast_pose() {
                    fast_pose(pp, t, ts, &twc);
                }
            }
            if !busy.load(std::sync::atomic::Ordering::Acquire) {
                if let Ok(mut b) = mem.try_lock() {
                    (b)(None);
                }
            }
            io.stage[3] += c_st.elapsed().as_secs_f64();
            if self.ended && self.q.is_empty() && mq.is_empty() && !busy.load(std::sync::atomic::Ordering::Acquire) {
                break;
            }
            if progress {
                continue;
            }
            let timeout = self.held.as_ref().map(|sf| std::time::Duration::from_secs_f64(((sf.t - self.pace_t0) / self.rate - self.pace0.elapsed().as_secs_f64()).max(0.0)))
                .or_else(|| self.rd.as_ref().and_then(|r| r.due()));
            io.sleep(timeout);
        }
        });
        let _ = seg;
        io.stage[4] += mem_ns.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9;
        let body = mem.into_inner().unwrap();
        // 마지막 장면 뒤에 온 노드(끝난 뒤 최적화): 위치 없는 장면 하나로 넘김
        if let Some(rd) = self.rd.as_mut() {
            self.graph.append(&mut rd.take_graph());
        }
        if !self.graph.is_empty() {
            let graph = std::mem::take(&mut self.graph);
            body(Some(Frame { t: 0.0, moving: false, p: [0.0; 3], r: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], rgb: vec![], w: 0, h: 0, depth: Depth::default(), dets: None, load: 0.0, seg: 0.0, lost: true, held: false, held_live: false, gravity: false, no_map: false, anchor: 0, graph, t_in: None, t_ready: None, rides: vec![], grasp: None, own: vec![], look: None, again: Again::No }));
        }
        let (n, n_corr, n_seg) = (self.n, self.n_corr, self.stats.n); // 분할 수 = 끝난 것(밀려서 버린 장면은 세지 않음)
        common::info!("스트림 끝: 장면 {n} 개 받음, 지도 보정 바뀜 {n_corr} 번, 분할 {n_seg} 번, 집게로 뺀 검출 {}", self.stats.own);
        let st = &mut self.stats;
        st.wall = self.c_seg0.map_or(0.0, |c| c.elapsed().as_secs_f64());
        if st.n > 0 {
            let m = 1e3 / st.n as f64;
            common::info!("분할 단계({}) 평균 ms: 전처리 {:.2}, 추론 {:.1}(올리기 {:.2} · 결과 맞추기 {:.2}), 후처리 {:.2} · 분할 {:.2} 번/초", if self.seg_async { "비동기" } else { "동기" }, st.pre * m, st.infer * m, st.sub * m, st.take * m, st.post * m,
                          st.n as f64 / st.wall.max(1e-9));
        }
        DRV_STATS.with(|d| d.set((self.dropped, self.stats.n as u32, self.stats)));
        self.seg
    }

    /// 분할 차례가 끝난 장면: 결과를 맞추고 후처리해 본 처리에 넘길 장면으로. 도중에 버린 분할이면 None
    fn finish(&mut self, mut job: SegJob, st: FlSt) -> Option<Frame> {
        if let FlSt::Done(id, c) = st {
            let c2 = Instant::now();
            self.seg.take(id, &mut job.bufs.1);
            job.t_take = c2.elapsed().as_secs_f64();
            job.t[1] = c.elapsed().as_secs_f64();
            self.busy -= 1;
            if std::mem::take(&mut job.bufs.1.stopped) {
                // 이 장면 앞에 온 노드는 다음 장면에 붙임
                let mut graph = std::mem::take(&mut job.graph);
                match self.q.front_mut() {
                    Some((j, _)) => {
                        graph.append(&mut j.graph);
                        j.graph = graph;
                    }
                    None => {
                        graph.append(&mut self.graph);
                        self.graph = graph;
                    }
                }
                self.bufs.push(std::mem::take(&mut job.bufs));
                self.twins.clear();
                (self.sent, self.gave_up) = (None, true);
                self.dropped += 1;
                return None;
            }
            self.gave_up = false;
        }
        let (f, b) = seg_stage_post(job, &mut self.stats);
        self.bufs.push(b);
        Some(f)
    }

    /// 방금 분할한 장면과 같은 자리에서 그 뒤에 찍은, 바뀐 것 없는 사진들: 다시 분할하지 않고 새로 잰 깊이만 빈 자리 판정에 넣음([`Frame::again`]).
    /// 치운 물체를 지우는 데 드는 장 수가 분할 시간에 묶이지 않는다. 물체 관측(SHOW_OBS)에는 세지 않는다: 같은 사진의 마스크는 새 증거가 아니다
    fn twins_of(&mut self, f: &Frame) -> Vec<Frame> {
        let twins = std::mem::take(&mut self.twins);
        if f.dets.is_none() {
            return vec![];
        }
        twins.into_iter().map(|mut j| {
            j.do_seg = false;
            let (mut g, b) = seg_stage_post(j, &mut self.stats);
            self.bufs.push(b);
            g.again = Again::Twin;
            g
        }).collect()
    }

    /// 분할 자리가 나는 대로 기다리던 장면을 차례대로 올림
    fn submit_waiting(&mut self) {
        for i in 0..self.q.len() {
            if self.busy >= self.jobs {
                return;
            }
            if !matches!(self.q[i].1, FlSt::Wait) {
                continue;
            }
            self.tag += 1;
            let tag = self.tag;
            let job = &mut self.q[i].0;
            let c = Instant::now();
            match self.seg.submit(&job.bufs.0, &mut job.bufs.1, tag) {
                Some(id) => {
                    delay::mark("seg", job.sf.t);
                    if let Some(l) = job.eye.look.take() {
                        let n = match &self.sent {
                            Some((_, n, _)) if job.eye.same => n + 1,
                            _ => 0,
                        };
                        self.cheap = job.eye.moving || n > 0;
                        self.sent = Some((l, n, Instant::now()));
                    }
                    job.t_sub = c.elapsed().as_secs_f64();
                    self.q[i].1 = FlSt::Run(id, tag, c);
                    self.busy += 1;
                }
                None => {
                    Self::run_sync(self.seg.as_mut(), job);
                    self.q[i].1 = FlSt::Ready;
                }
            }
        }
    }

    /// 동기 실행기(--seg-cache 분할 대역 · 올리기가 없는 실행기): 그 자리에서
    fn run_sync(seg: &mut (dyn seg::Segmenter + Send), j: &mut SegJob) {
        let c = Instant::now();
        j.dets = seg.direct(&j.sf.rgb, j.sf.w, j.sf.h, &mut j.bufs.1.look);
        if j.dets.is_none() {
            seg.infer(&j.bufs.0, &mut j.bufs.1);
            // 실패한 분할은 "아무것도 없음"이 아니라 분할하지 않은 장면
            j.do_seg = !std::mem::take(&mut j.bufs.1.stopped);
        }
        j.t[1] = c.elapsed().as_secs_f64();
    }

    /// 입력 장면 받기: 결과를 늘 같게(--no-drop)면 분할 자리를 기다리는 장면이 있는 동안 다음 장면을 읽지 않고(위치 쪽 큐가 막음),
    /// 실시간이면 늘 받되 자리를 기다리던 분할 장면은 새 장면이 이긴다(가장 새로 추적된 장면을 올림). 돌려줌: 받은 장면이 있었는지
    fn pull(&mut self, a: &Args) -> bool {
        let mut got = false;
        // 받기도 위치 추적을 그 자리에서 돌린다(try_next): 위치 추적이 밀려 늦은 장면이 버려지는 동안은 줄이 차지 않아
        // 따라잡을 때까지 1.1–1.7 초 루프를 쥐고 있었다(HTTP · 물체 기억 멈춤). service() 와 같은 시간 제한으로 루프에 돌려줌
        let t0 = Instant::now();
        loop {
            if got && t0.elapsed() >= stream::SERVICE_BUDGET {
                return got;
            }
            let waiting = self.q.iter().any(|f| matches!(f.1, FlSt::Wait));
            if (!self.drop_late && waiting) || self.q.len() >= self.jobs + if self.drop_late { 4 } else { 2 } {
                return got;
            }
            let sf = match self.held.take().or_else(|| self.first.take()) {
                Some(sf) => sf,
                None => match { let c = Instant::now(); let n = self.rd.as_mut().unwrap().try_next(); self.arrived = c.elapsed() >= ARRIVED_WAIT; n } {
                    stream::Next::Frame(sf) => {
                        self.t_got = Instant::now();
                        self.read_s = self.want.take().map_or(0.0, |c| c.elapsed().as_secs_f64());
                        sf
                    }
                    stream::Next::Wait => {
                        self.want.get_or_insert_with(Instant::now);
                        // 받은 장면을 다 받음 = 입력을 따라잡음: 실시간 입력(--stream-rate 없음)은 마지막 장면을 '늦지 않음'으로 다시 잼.
                        // 입력 쪽이 찍은 시각보다 느리게 내보내면(모델 깊이로 장면당 140 ms) 찍은 시각과의 차이가 장면마다 쌓여
                        // 0.5 초 뒤부터 모든 장면이 늦은 것으로 버려져 지도 · 물체가 멈췄다
                        if self.rate <= 0.0 {
                            if let Some(l) = self.last_late.take() {
                                lag_shift(l);
                            }
                        }
                        return got;
                    }
                    stream::Next::End => {
                        self.ended = true;
                        return got;
                    }
                },
            };
            // --stream-rate: 찍은 시각(배속 R)보다 이르면 그때까지 둠(루프는 다른 일을 하거나 잠듦)
            if self.rate > 0.0 && self.n % a.every == 0 {
                let due = (sf.t - self.pace_t0) / self.rate - self.pace0.elapsed().as_secs_f64();
                if due > 0.0 {
                    self.held = Some(sf);
                    return got;
                }
            }
            got = true;
            if let Some(job) = self.take(a, sf) {
                self.push(job);
            }
        }
    }

    /// 분할 길에 넣기: 분할 장면은 분할 자리를 기다림(실시간이면 기다리던 장면을 이 장면이 대신함), 나머지는 바로 준비됨
    fn push(&mut self, mut job: SegJob) {
        if !(job.do_seg && !job.sf.lost()) {
            self.q.push_back((job, FlSt::Ready));
            return;
        }
        if !self.seg_async {
            Self::run_sync(self.seg.as_mut(), &mut job);
            self.q.push_back((job, FlSt::Ready));
            return;
        }
        if self.drop_late && self.q.back().is_some_and(|f| matches!(f.1, FlSt::Wait)) {
            let (mut old, _) = self.q.pop_back().unwrap();
            old.graph.append(&mut job.graph); // 버린 장면 앞 노드는 이 장면에 붙임(차례 그대로)
            job.graph = std::mem::take(&mut old.graph);
            if old.eye.same {
                // 도는 사진과 같은 사진: 끝나면 함께 넣게 처음 것과 마지막 것을 둠
                if self.twins.len() == TWINS && let Some(mut j) = self.twins.pop() {
                    self.bufs.push(std::mem::take(&mut j.bufs));
                }
                self.twins.push(old);
            } else {
                self.bufs.push(std::mem::take(&mut old.bufs));
            }
            self.dropped += 1;
        }
        // 팔이 막 멈췄거나 멈춘 채 장면이 바뀜: 움직이며 찍은 사진 · 이미 분할한 장면을 돌리고 있으면 버리고 이 사진부터
        if job.eye.look.is_some() && !job.eye.moving && !job.eye.same && self.cheap && !self.gave_up
            && let Some(FlSt::Run(_, tag, _)) = self.q.iter().map(|f| &f.1).find(|s| matches!(s, FlSt::Run(..)))
        {
            self.seg.stop(*tag);
        }
        self.q.push_back((job, FlSt::Wait));
    }

    /// 장면 하나를 받아 분할 길 일감으로(실시간이면 위치를 바로 뷰어로). --every 차례가 아니거나 늦어 버리면 None
    fn take(&mut self, a: &Args, mut sf: stream::StreamFrame) -> Option<SegJob> {
        let every = a.every;
        // 지도를 지울 때 이미 쥐고 있던 것: 실려 오는 번호는 옛 지도의 것이다(놓을 때까지)
        self.stale &= sf.grasp.is_some();
        if self.stale {
            sf.flags &= !slam::stream::GRASP_MEM_ID;
        }
        track_tip(&sf);
        track_hold(&sf);
        // 녹화에 적힌 번호는 찍을 때 켜져 있던 지도의 것이다(mem_grasp 와 같음)
        if OTHER_MAP.load(std::sync::atomic::Ordering::Relaxed) {
            sf.moved.clear();
        }
        sf.rides = self.rides.see(sf.t, &sf.moved, grip_pose(&sf), *BASE_FROM.lock().unwrap());
        // 실시간: 받은 장면의 카메라 위치를 분할 · 지도 일을 기다리지 않고 바로 뷰어로(건너뛰는 장면도)
        if let Some(pp) = &self.pose_out {
            let wall = wall_ms();
            let cam = early_pose(pp, &sf);
            // 뷰어 카메라 카드: 받은 컬러를 CAM_EVERY 초마다 약 320 폭 JPEG 로 메모리에 건다.
            // 실시간 층(/lstream 을 보는 페이지가 있을 때): 같은 JPEG + 줄인 깊이 + 위치를 장면마다 바로(분할 · 지도를 기다리지 않음)
            let card = sgview::memfs::enabled() && self.cam_t.elapsed().as_secs_f64() >= CAM_EVERY;
            let live = cam.filter(|_| sgview::livecam::watching());
            if (card || live.is_some()) && sf.rgb.len() >= sf.w * sf.h * 3 {
                let t0 = Instant::now();
                let f = (sf.w / LIVE_W).max(1);
                let jpg = std::sync::Arc::new(cam_jpg(&sf.rgb, sf.w, sf.h, f));
                if card {
                    self.cam_t = Instant::now();
                    sgview::memfs::publish_quiet(&pp.with_file_name("cam.jpg"), jpg.clone());
                }
                if let Some((r, p)) = live {
                    let c = sgview::livecam::Cam { t: sf.t, wall, r, p, k: sf.k, w: sf.w, h: sf.h, depth: &sf.depth, per_m: sf.depth_per_m, jpg: &jpg, f };
                    sgview::livecam::publish(&c, t0);
                }
            }
        }
        delay::mark("in", sf.t);
        // 지도 보정이 바뀐 장면(루프 클로저): 이후 장면은 새 보정으로 오고, 지난 장면은 그래프 블록의 노드 위치로 다시 쌓는다
        self.n_corr += (sf.flags & stream::MAP_CORRECTED != 0) as u32;
        self.graph.append(&mut sf.graph);
        // 밀림: 찍은 시각(배속 R, 기본 1) 기준 DROP_LATE 초 넘게 늦은 장면은 버리고 다음(더 새) 장면으로. 그래프 노드는 위에서 이미 모아 다음 장면에 붙음
        let mut late = lag_of(self.pace0, self.pace_t0, sf.t, if self.rate > 0.0 { self.rate } else { 1.0 });
        // 읽기가 이 장면을 기다려 받음(파이프 입력) = 입력을 따라잡음: 실시간 입력은 이 장면을 '늦지 않음'으로 다시 잼
        if std::mem::take(&mut self.arrived) && self.rate <= 0.0 {
            lag_shift(late);
            late = 0.0;
        }
        self.last_late = Some(late);
        let n = self.n;
        self.n += 1;
        let skip = self.drop_late && n % every == 0 && n > 0 && late > DROP_LATE && !sf.lost();
        if skip {
            self.dropped += 1;
        }
        if n % every != 0 || skip {
            return None;
        }
        if sf.k != self.k0 {
            common::info!("스트림 장면 {}: 보정값이 바뀜 {:?} → {:?}(처음 값으로 계속)", sf.seq, self.k0, sf.k);
        }
        let c1 = Instant::now();
        let lost = sf.lost();
        let mut eye = Eye::default();
        if self.pick && !lost && sf.rgb.len() >= sf.w * sf.h * 3 {
            let l = still::Look::new(&sf.rgb, &sf.depth, sf.w, sf.h, &sf.r, &sf.p);
            eye.moving = !self.last_cam.replace((sf.r, sf.p)).is_some_and(|(r, p)| still::halted((&r, &p), (&sf.r, &sf.p)));
            if let Some((s, n, c)) = &self.sent {
                eye.same = s.unchanged(&l);
                eye.rest = eye.same && n + 1 >= REST_N && c.elapsed().as_secs_f64() < REST_S;
            }
            eye.look = Some(l);
            if eye.rest {
                if self.idle_t.is_some_and(|c| c.elapsed().as_secs_f64() < IDLE_S) {
                    return None;
                }
                self.idle_t = Some(Instant::now());
            }
        }
        if sf.flags & stream::NEW_MAP != 0 {
            common::info!("스트림 장면 {}: RTAB-Map 새 지도 {}", sf.seq, sf.map_id);
        }
        // 깊이는 u16 그대로 넘김(미터 값은 쓰는 곳에서 같은 식으로)
        let depth = Depth::Raw { d: std::mem::take(&mut sf.depth), per_m: sf.depth_per_m, model: sf.flags & slam::stream::MODEL_DEPTH != 0 };
        // --no-drop(재생 · 시험)은 늘 분할(결과가 GPU 부하에 따라 바뀌지 않게). 실시간은 스트림이 SEG_SKIP_LAG 초 넘게 밀렸을 때만: 직전 분할 키프레임에서 조금만 움직였으면 화면이 거의 같으니 분할을 건너뜀(물체 기억은 그 장면을 안 본 것으로).
        // 밀리지 않았으면 늘 분할(안 밀려도 건너뛰면 물체 관측만 줄어 물체를 잃음)
        let want_seg = match &self.last_seg {
            Some(_) if !self.lag_on || !self.drop_late || late <= SEG_SKIP_LAG => true,
            Some((lp, lr, ns)) => {
                let dp = ((sf.p[0] - lp[0]).powi(2) + (sf.p[1] - lp[1]).powi(2) + (sf.p[2] - lp[2]).powi(2)).sqrt();
                let tr: f64 = (0..3).map(|i| (0..3).map(|j| lr[j][i] * sf.r[j][i]).sum::<f64>()).sum();
                let ang = ((tr - 1.0) / 2.0).clamp(-1.0, 1.0).acos().to_degrees();
                dp > SEG_SKIP_M || ang > SEG_SKIP_DEG || ns + 1 >= SEG_SKIP_N
            }
            None => true,
        };
        let do_seg = want_seg && !lost && !sf.no_map() && !eye.rest;
        if !lost {
            if do_seg {
                self.last_seg = Some((sf.p, sf.r, 0));
            } else if let Some(l) = self.last_seg.as_mut() {
                l.2 += 1;
            }
        }
        // 분할 전처리
        let mut bufs = self.bufs.pop().unwrap_or_default();
        let mut t = [0.0; 3];
        if do_seg {
            let c = Instant::now();
            seg::seg_pre(&sf.rgb, sf.w, sf.h, &mut bufs.0);
            t[0] = c.elapsed().as_secs_f64();
            self.c_seg0.get_or_insert(c);
        }
        Some(SegJob { sf, depth, do_seg, load: self.read_s, graph: std::mem::take(&mut self.graph), bufs, dets: None, t_front: c1.elapsed().as_secs_f64(), t, t_sub: 0.0, t_take: 0.0, t_in: self.t_got, eye })
    }

    /// TUM 입력(--tum, 위치 = 정답): 영상 · 깊이 읽기와 분할을 루프에서 차례로(--live 면 찍은 속도에 맞춤)
    fn run_tum(&mut self, a: &Args, seq: &tum::Tum, body: &mut (dyn FnMut(Option<Frame>) + Send)) {
        // 앞부분을 다른 갈래가 넣는 시퀀스는 그 마지막 장면부터(그 장면은 풀기만: 저장된 정체 특징이 앞 장면과 짝지어 있음)
        let from = a.fork.as_ref().filter(|f| !f.first).map(|f| f.hub.at);
        let every = seq.rgb.iter().enumerate().filter(|(i, x)| i % a.every == 0 && from.is_none_or(|f| x.0 >= f)).filter_map(|(_, (t, rel))| Some((*t, rel, seq.pose(*t)?)));
        let seg_ = self.seg.as_mut();
        // 장면 하나: 사진 · 깊이 풀기와 분할(또는 저장해 둔 분할)
        let mut load = |(t, rel, (p, r)): (f64, &String, (V3, M3))| -> Option<Frame> {
            let c0 = Instant::now();
            let img = image::open(seq.dir.join(rel)).expect("rgb").into_rgb8();
            let (w, h) = (img.width() as usize, img.height() as usize);
            let rgb = img.into_raw();
            let (dw, dh, depth) = seq.sensor_depth(t)?;
            assert_eq!((dw as usize, dh as usize), (w, h));
            let c1 = Instant::now();
            let (dets, look) = seg_frame(seg_, &rgb, w, h);
            let c2 = Instant::now();
            Some(Frame { t, moving: false, p, r, rgb, w, h, depth, dets, load: (c1 - c0).as_secs_f64(), seg: (c2 - c1).as_secs_f64(), lost: false, held: false, held_live: false, gravity: false, no_map: false, anchor: 0, graph: vec![], t_in: None, t_ready: None, rides: vec![], grasp: None, own: vec![], look, again: Again::No })
        };
        if a.live > 0.0 {
            let (mut t_start, mut w_start) = (None::<f64>, Instant::now());
            for f in every {
                let t = f.0;
                match t_start {
                    None => {
                        t_start = Some(t);
                        w_start = Instant::now();
                    }
                    Some(ts) => {
                        let ahead = (t - ts) / a.live - w_start.elapsed().as_secs_f64();
                        if ahead < -0.1 {
                            continue; // 처리가 밀렸으면 건너뛰어 실제 시간에 맞춤
                        }
                        if ahead > 0.0 {
                            std::thread::sleep(std::time::Duration::from_secs_f64(ahead));
                        }
                    }
                }
                if let Some(f) = load(f) {
                    body(Some(f));
                }
            }
            return;
        }
        // 시각에 맞추지 않는 재생: 읽기 스레드가 몇 장 앞서 풀어 둠(차례는 그대로)
        std::thread::scope(|s| {
            let (tx, rx) = std::sync::mpsc::sync_channel(TUM_AHEAD);
            s.spawn(move || every.filter_map(load).skip(from.is_some() as usize).all(|f| tx.send(f).is_ok()));
            rx.into_iter().for_each(|f| body(Some(f)));
        });
    }
}

thread_local! {
    /// 끝난 실행의 입력 통계(버린 장면, 분할 수, 분할 단계 시간): 끝 요약용
    static DRV_STATS: std::cell::Cell<(u32, u32, SegStages)> = std::cell::Cell::new((0, 0, SegStages { pre: 0.0, infer: 0.0, post: 0.0, sub: 0.0, take: 0.0, n: 0, wall: 0.0, own: 0 }));
}


/// 채점 재생([`run`])이 장면 사이에 들고 가는 것 전부: 갈라지는 자리에서 다른 갈래가 받아 이어 감
#[derive(Clone)]
struct LapState {
    mem: Memory,
    grid: Grid,
    traj: Vec<(f64, [f64; 3])>,
    map_traj: Vec<(f64, V3, M3)>,
    hist_h: Vec<f64>,
    z0: Option<f64>,
    z0_wait: usize,
    events: Events,
    timeline: timeline::Past,
    motion: motion::Motion,
    ident: ident::Ident,
    names: embed::Kept,
    intr_last: (f64, Vec<bool>),
    counts: (u32, u32, usize),
    due: (bool, bool, bool),
}

/// `--tum A,B,C --score`: 앞부분이 같은 시퀀스들을 한 번에(laps.rs). 결과는 시퀀스마다 `--out` 아래 제 이름 폴더에
fn run_laps(a: &Args, argv: &common::cli::Argv, make: &(dyn Fn() -> Box<dyn seg::Segmenter + Send> + Sync)) {
    let dirs: Vec<PathBuf> = a.tum.to_string_lossy().split(',').map(PathBuf::from).collect();
    assert!(out::score() && a.live <= 0.0 && dirs.len() <= laps::LANES, "--tum 여럿은 --score 재생에서 {} 개까지(--live 없이)", laps::LANES);
    let seqs: Vec<tum::Tum> = dirs.iter().map(|d| tum::Tum::open(d)).collect();
    let hub = laps::shared(&seqs, a.every_for(false)).map(|t| std::sync::Arc::new(laps::Hub::new(t, dirs.len() - 1)));
    common::info!("시퀀스 {} 개: {}", dirs.len(), hub.as_ref().map_or("같은 앞부분 없음".into(), |h| format!("시각 {:.3} 까지 한 번만", h.at)));
    std::thread::scope(|s| {
        for (lane, d) in dirs.iter().enumerate() {
            let hub = hub.clone();
            s.spawn(move || {
                laps::enter(lane);
                let fork = hub.map(|hub| std::sync::Arc::new(laps::Fork { hub, first: lane == 0 }));
                let a = Args { tum: d.clone(), out: a.out.join(d.file_name().expect("--tum 폴더 이름")), fork, ..a.clone() };
                let pool = rayon::ThreadPoolBuilder::new().num_threads(a.pool).thread_name(move |i| format!("lane{lane}-{i}")).start_handler(move |_| laps::enter(lane)).build().expect("작업 풀");
                pool.install(|| drop(run(&a, make(), &mut LoopIo::new(&a, argv))));
            });
        }
    });
}

fn run(a: &Args, seg: Box<dyn seg::Segmenter + Send>, io: &mut LoopIo) -> Box<dyn seg::Segmenter + Send> {
    // 새 실행(리셋): 받는 스레드가 위치를 바로 낼 회전 · 원점과 마지막 위치를 비움(본 스레드가 첫 장면에서 다시 정함)
    (*POSE_FIX.lock().unwrap(), *POSE_LAST.lock().unwrap(), *POSE_OUT.lock().unwrap()) = (None, None, None);
    HOLD_SEEN.lock().unwrap().clear();
    *QUICK.lock().unwrap() = None;
    *SHOWN.lock().unwrap() = None;
    *ride::SEEN.lock().unwrap() = None;
    *ride::FAST.lock().unwrap() = Default::default();
    ARM_BLOCKS.store(false, std::sync::atomic::Ordering::Relaxed);
    // 스트림 입력이면 첫 장면의 보정값, 카메라 입력이면 빈 시퀀스(보정값만), 아니면 TUM
    OTHER_MAP.store(a.stream.as_deref().is_some_and(|s| !s.starts_with('-') && !a.same_map), std::sync::atomic::Ordering::Relaxed);
    let mut stream_rd = a.stream.as_deref().map(stream::StreamReader::open);
    // 리셋을 연달아 누르면 첫 장면보다 리셋 블록이 먼저 올 수 있음 → 이어 읽기로 다시 열어 첫 장면을 기다림
    let stream_first = stream_rd.as_mut().map(|r| loop {
        match r.next() {
            Some(f) => break f,
            None if stream::reset_pending() => *r = stream::StreamReader::open(a.stream.as_deref().unwrap()),
            None => panic!("--stream: 장면이 하나도 오지 않음"),
        }
    });
    // 지도를 지우고 다시 시작함(이 프로세스의 첫 실행이 아님): 옛 지도에서 센 물리의 움직임은 받지 않음
    static RAN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let again = RAN.swap(true, std::sync::atomic::Ordering::AcqRel);
    *BASE_FROM.lock().unwrap() = stream_first.as_ref().filter(|_| again).map_or(f64::NEG_INFINITY, |f| f.t);
    // 팔 카메라 스트림(첫 장면에 관절값이 실려 옴): 모든 장면을 쓰고, 자세가 관절값(FK)이라 고칠 일이 없어 다시 쌓기용 장면 보관도 하지 않는다
    let arm = stream_first.as_ref().is_some_and(|f| !f.joints.is_empty());
    let a = &Args { every: a.every_for(arm), ..a.clone() };
    let seq = if let Some(f) = &stream_first {
        tum::Tum::empty(f.k)
    } else {
        tum::Tum::open(&a.tum)
    };
    std::fs::create_dir_all(a.out.join("objects")).unwrap();
    let [fx, fy, cx, cy] = seq.k;
    let mut grid = Grid::new(0.05);
    // 점 지도는 점 줄이(스트림은 밀리면 건너뛰고, TUM 입력·--no-drop 은 기다려 결과가 늘 같게)
    // 재시작 뒤 이어받기: 이 프로세스의 첫 실행만 기억 폴더의 지난 기억을 읽어 그 위에 쌓는다(리셋 · --loop 다시 실행은 빈 기억에서)
    let resume = RESUME.swap(false, std::sync::atomic::Ordering::AcqRel);
    // 채점 재생은 점 지도를 쌓지 않음(물체 기억은 점 지도를 읽지 않는다)
    let mut pw = (!out::score()).then(|| PtsWorker::new(std::sync::Arc::new(a.clone()), seq.k, a.stream.is_none() || a.no_drop, resume)); // --no-drop: 스트림도 기다림
    let mut mem = Memory::new(OBJ_VOX, OBJ_SUP);
    let restored = resume.then(|| restore::objects(&a.out, &mut mem));
    let mut view = ViewWorker::new(a.out.clone(), viewer_live(a), io.waker()); // 방 · 엣지 · view.json(방 번호를 실행 내내 잇는다)
    let mut traj: Vec<(f64, [f64; 3])> = vec![];
    let mut hist_h: Vec<f64> = vec![];
    let mut intr_last: (f64, Vec<bool>) = (f64::NEG_INFINITY, vec![]); // 마지막으로 분할을 돌린 장면 시각과 침입체 화소(분할을 건너뛴 장면의 점 지도에서 뺌)
    let mut events = Events::new(surface_name(a.floor_z, a.slam.is_some())); // 물체 사건 · 관계 기록(events.jsonl, dyngraph.rs): 이어받으면 지난 기록 뒤에 이어 씀
    // 지도 시간표(map_timeline.csv, timeline.rs): 장면 표 · TUM 입력은 장면 시각으로, 스트림은 받은 장면 차례로 장면 번호
    let mut bare_saved = 0usize; // 마지막으로 쓴 맨바닥 칸 수
    let mut timeline = timeline::Timeline::new(&a.out, if a.stream.is_some() { vec![] } else { seq.rgb.iter().map(|x| x.0).collect() }, seq.k, stream_first.as_ref().map_or((0, 0), |f| (f.w, f.h)));
    if let Some(r) = restored {
        if r.objects > 0 {
            common::info!("기억 이어받음: 물체 {} 개(확인 전) · 사건 {} 줄", r.objects, r.events.iter().filter(|&&c| c == b'\n').count());
        }
        events.resume(&mem, r.events);
    }
    let mut z0: Option<f64> = a.floor_z;
    // --floor-z: 책상 면은 깊이에서 잰다(desk.rs), 받은 값은 처음 값
    let mut desk = desk::Desk::new(a.floor_z.unwrap_or(0.0));
    let mut h_hold: Option<f64> = None; // 바닥 높이 원점을 다시 정하는 동안 쓰는 카메라 높이(수평 맞춤 직전 값)
    let mut z0_wait: usize = 0; // 바닥 높이 원점을 기다린 장면 수
    let mut clock = Clock::default();
    let mut nkf: u32 = 0;
    let mut cam_json = json!(null);
    let mut last_view = Instant::now();
    let (view_gap, scene_gap) = if out::memory_only() { (0.0, 0.0) } else { (0.4, 1.0) };
    // 점 지도 쓰기: 메모리 기억 폴더(실시간)는 장면마다(쓰기 일은 점 줄에서 그 장면 점을 넣은 바로 뒤에 돈다 → 카메라 장면마다 지도에).
    // 디스크 기록은 점 줄이 한가할 때, 밀려 있어도 이만큼 지나면 쓴다
    let scene_max = if out::memory_only() { 0.0 } else { 2.0 };
    let mut last_scene = Instant::now();
    let mut last_merge = 0u32;
    let mut scene_json = json!(null);
    // 3D 지도 조각: 이번 실행 번호(뷰어가 새 실행이면 받은 조각을 비움), 조각 수, 보낸 점 수
    let mut run_id = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64);
    out::remove_dir_all(&a.out.join("scene")); // 예전 판(옥트리)이 남긴 폴더
    // 물체가 가질 수 있는 이름 전체(object + --vocab 의 이름): 검색이 "기억에 없는 이름"(고양이 → cat)을 가려내는 데 쓴다
    let mut names: Vec<String> = vec!["object".into()];
    if let Some(f) = &a.vocab {
        names.extend(embed::load_vocab(f));
        // 이름표 옆 sizes.txt, 없으면 저장소 vocab/sizes.txt(SigLIP2-giant 이름표 models/siglip2-g/indoor.voc 도 같은 이름 목록)
        let near = Path::new(f).with_file_name("sizes.txt");
        embed::load_sizes(&if near.exists() { near } else { PathBuf::from(models::sizes()) });
        names.sort();
        names.dedup();
    }
    match &a.structural {
        Some(f) if Path::new(f).exists() => embed::load_structural(f),
        Some(f) => common::info!("--structural {f} 없음: 벽 · 바닥 · 천장 판정 없이"),
        None => {}
    }
    out::write_direct(&a.out.join("vocab.json"), serde_json::to_string(&names).unwrap().into_bytes());
    let mut last_pose = [0.0; 3];
    let t0 = Instant::now();
    let seq = std::sync::Arc::new(seq);
    // 장면 i 가 나올 시각 = pace0 + (t_i − t_첫) / R(R = 밀림 기준 배속). 장면을 끝낸 시각과의 차이 = 밀림
    let (pace0, pace_t0, rate) = (Instant::now(), stream_first.as_ref().map_or(0.0, |f| f.t), a.stream_rate);
    let drop_late = !a.no_drop;
    // 밀림 기준 배속: --stream-rate 없이 받는 스트림(연결 프로그램에서 바로 오는 실시간 입력)은 찍은 시각 그대로(1 배속). --stream-rate 없는 --no-drop 재생은 밀림을 재지 않고 늘 분할(결과가 늘 같게)
    let lag_rate = if rate > 0.0 { rate } else { 1.0 };
    let lag_on = rate > 0.0 || (a.stream.is_some() && drop_late);
    LAG_OFF.store(0f64.to_bits(), std::sync::atomic::Ordering::Relaxed);
    delay::mark("start", pace_t0);
    let mut est_traj: Vec<(f64, V3, M3)> = vec![]; // 추정 위치(시각, 위치, 자세) → poses_est.txt(TUM 형식)
    // 수평 합의(웹캠·녹화): 처음 장면들의 수평면 법선(세계 좌표)을 모아 다수결로 '위'를 정하면 세계를 한 번 바로 세운다
    let mut grav_obs: Vec<V3> = vec![];
    // 바닥으로 기울기 고침(장면마다): 위치 그래프의 좌표가 지도 조각마다 기울어 있어도(새 지도 · 임시 위치 · 루프 클로저) 바닥이 수평이 되게
    let mut tilt_c: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut big_tilt: Vec<V3> = vec![]; // 25° 넘게 기운 바닥 법선(합의되면 한 번에 고침)
    let mut big_t = f64::NEG_INFINITY; // 마지막으로 25° 넘게 기운 바닥을 잰 시각
    // 스트림: RTAB-Map 지도의 z 는 첫 장면 카메라 몸체의 위(IMU 없음)라 처음 든 각도만큼 기울 수 있다 → 바닥 합의로 한 번 바로 세운다
    let mut leveled = a.stream.is_none();
    // 실시간 스트림: 위치는 받는 스레드가 바로 냄(early_pose)
    let early_pose_on = a.stream.is_some() && viewer_live(a);
    // 실시간 · 우리 녹화 재생: 첫 장면 카메라가 똑바로 서 있다고 보고(위 = 첫 장면 카메라의 −y) 처음부터 수평으로 보여 주고, 바닥 합의가 나오면 한 번 고쳐 다시 쌓는다
    let (mut upright, mut refine) = (starts_upright(a), false);
    let mut level_rejected = false; // 바닥 합의를 버렸다는 알림을 한 번만
    let mut force_rb = false; // 수평 버튼: 기다리지 않고 바로 다시 쌓기
    let mut stream_fix: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]; // 스트림 위치에 곱할 수평 맞춤 회전
    let mut stream_held = 0u32; // 맡아 둘 장면으로 받은 수
    let (mut stream_lost, mut map_traj) = (0u32, Vec::<(f64, V3, M3)>::new()); // map_traj: 지도에 넣은 장면의 카메라 위치(지도 좌표) → poses_map.txt
    // 루프 클로저 뒤 다시 쌓기: 지도에 넣은 장면을 기준 노드와 함께 보관, 노드가 움직이면 작업 스레드가 고친 위치로 지도·물체를 처음부터 다시 쌓고
    // 끝나면 본 스레드가 갈아 끼운다(그동안 실시간 장면은 계속 들어옴)
    let mut kfs = kfstore::KfStore::new(kf_store_mb());
    let mut last_rebuild = Instant::now();
    // 재생(밀림을 재지 않음: TUM, --stream-rate 없는 --no-drop 스트림)은 다시 쌓기 시작과 갈아 끼우기를 장면 시각으로 정한다:
    // 시작 = 앞 시작에서 장면 시각 REBUILD_EVERY_S 초 뒤, 갈아 끼우기 = 시작한 장면 시각 + REBUILD_EVERY_S 초가 된 장면(덜 끝났으면 기다림).
    // 벽시계로 정하면 시작 때의 물체 id · 갈아 끼우는 장면이 실행마다 달라 같은 입력에서 결과가 달랐다. 실시간 입력은 지연이 늘지 않게 벽시계 그대로
    let det_rb = !lag_on;
    let (mut rb_t0, mut rb_due) = (f64::NAN, f64::INFINITY);
    let mut n_rebuild = 0u32;
    let mut prune_objs = false;
    let mut view_due = false; // 다음 장면에서 view.json 쓰기
    let mut n_behind = 0u32; // 밀려서 가볍게 처리한 장면 수
    let mut lag_rb = (0u32, 0f32); // 다시 쌓기가 도는 동안 끝낸 장면 수·그중 밀림 최대
    let (mut write_due, mut scene_due) = (false, false); // 미룬 정기 기록·점 지도 쓰기
    let a_rb = std::sync::Arc::new(a.clone());
    // 다시 쌓기 · 이어 넣기(긴 일: 도는 동안 nice 10). 점 줄을 기다리는 일이라 풀이 아닌 전용 스레드에서(Lane::thread 설명)
    let mut rb_lane = common::rt::Lane::thread("rebuild", (), 10, || {
        let (_, mask) = out::layout(out::Role::Points);
        common::threads::apply(0, mask);
        common::prof::track_thread();
    });
    let mut rb_job: Option<Pending<Rebuilt>> = None;
    let mut rb_cache: Option<std::sync::Arc<RbCache>> = None; // 지난 다시 쌓기의 중간 상태
    let mut lat: Vec<[f32; 4]> = vec![]; // 장면 지연(ms): 받음→분할 끝, 분할 끝→본 스레드가 받음, 본 스레드 처리, 받음→본 스레드 끝
    let mut motion = motion::Motion::default(); // 움직이는 것(사람이 옮기는 물체)
    let mut carry: Option<Carry> = None; // 집게가 쥔 물체(팔 입력)
    let mut owners: Option<std::sync::Arc<owned::Owners>> = None; // 점의 임자(고운 지도)
    let mut grip: Option<Unmatched> = None; // 쥐었는데 아직 기억에 없는 물체
    let mut riders = ride::Riders::default(); // 물리가 움직이는 물체
    let mut hold_n = 0; // 마지막으로 다룬 쥠 번호([`HoldSeen::n`])
    // 물체 정체(분할기의 RADIO 특징 · 트랙)
    let mut ident = ident::Ident::new(a.vit);
    let mut last_seen: HashSet<u32> = HashSet::new(); // 마지막 분할 장면에서 검출이 들어간 물체
    *HELD_VIEW.lock().unwrap() = None;
    // 장면 하나를 지도 · 물체 기억에(None = 장면 없이 뒤처리만: 뷰 판 밀어 넣기)
    let mut body = |f: Option<Frame>| {
            let Some(Frame { t, mut p, mut r, rgb, w, h, depth, dets, load, seg: seg_s, lost, held, held_live, gravity, no_map, anchor, graph, t_in, t_ready, rides, grasp, own, look, again, moving }) = f else {
                view.tick();
                return;
            };
            // 앞부분을 다른 갈래가 넣었으면 첫 장면 앞에서 그 상태를 받음
            if nkf == 0 && let Some(f) = a.fork.as_ref().filter(|f| !f.first) {
                let l = f.hub.take();
                (mem, grid, traj, map_traj, hist_h, z0, z0_wait) = (l.mem, l.grid, l.traj, l.map_traj, l.hist_h, l.z0, l.z0_wait);
                (events, motion, ident, intr_last) = (l.events, l.motion, l.ident, l.intr_last);
                ((nkf, last_merge, bare_saved), (view_due, write_due, scene_due)) = (l.counts, l.due);
                timeline.resume(l.timeline);
                embed::hold(l.names);
            }
            timeline.frame_in(t, &p, &r);
            if dets.is_some() {
                delay::mark("map", t);
            }
            // 이 장면의 컬러·깊이: 어느 길로 끝나든(놓침·맡김·지도 밖) 다 쓰면 카메라 입력에 돌려줌
            let (mut rgb, mut depth) = (Recycle(rgb), Recycle(depth));
            let c_top = Instant::now();
            clock.part = [0.0; NPART];
            let view_late = std::mem::take(&mut view_due); // 앞 장면에서 미룬 view.json
            // 밀림: 장면이 나올 시각보다 LAG_DEGRADE 초 넘게 늦으면 가볍게 — 점 격자 일부만, 새 다시 쌓기 미룸, view.json 15 장마다
            let behind = lag_on && lag_of(pace0, pace_t0, t, lag_rate) > LAG_DEGRADE;
            n_behind += behind as u32;
            let (mut write_late, mut scene_late) = (std::mem::take(&mut write_due), std::mem::take(&mut scene_due));
            let mut busy = false; // 이 장면에서 갈아 끼우기 일을 했으면 정기 기록은 다음 장면으로
            kfs.settle(false); // 앞 장면 압축이 끝났으면 예산 맞추기(덜 끝났어도 예산 안이면 기다리지 않음)
            let c_g = Instant::now();
            if !graph.is_empty() {
                kfs.apply_graph(&graph);
            }
            clock.add(P::Graph, c_g);
            let c_in = Instant::now();
            if rb_t0.is_nan() && w > 0 {
                rb_t0 = t;
            }
            // 바닥 높이 원점을 다시 정하는 동안(수평 맞춤 직후)은 갈아 끼우지 않음: 원점이 정해지면 다시 쌓은 것으로
            if let Some(job) = rb_job.take_if(|j| z0.is_some() && if det_rb { w > 0 && t >= rb_due } else { j.is_finished() }) {
                let mut rb = job.join();
                let newer = newer_than(&kfs, &stream_fix, z0.unwrap_or(0.0), rb.last_seq);
                if newer.len() > CATCH_UP_MAX {
                    // 쌓는 동안 들어온 장면이 많으면 작업 스레드가 먼저 이어 넣고 다시 옴(그사이 들어온 몇 장만 본 스레드가)
                    rb_due = t + REBUILD_EVERY_S;
                    let (ar, k) = (a_rb.clone(), seq.k);
                    rb_job = Some(Pending::on(&mut rb_lane, move || {
                        catch_up(&ar, k, &mut rb, newer);
                        rb
                    }));
                } else {
                rb_cache = Some(rb.cache.clone());
                install(a, seq.k, rb, &kfs, &stream_fix, z0.unwrap_or(0.0), &mut grid, pw.as_mut(), &mut mem, &mut traj, &mut map_traj);
                // 다시 쌓은 기억에서는 쥔 물체가 쥐기 전 자리에 있다: 쥔 순간 자세로 다시 쥐고 지금 자세로 옮김
                if let Some(c) = carry.as_mut() {
                    match grab_for(&mut mem, &c.o0.1, c.want) {
                        Some((id, parts)) => {
                            mem.hold(id, c.o0);
                            mem.carry_to(id, c.now);
                            (c.id, c.parts) = (id, parts);
                            *HELD_VIEW.lock().unwrap() = Some(id);
                        }
                        None => carry = None,
                    }
                }
                view.traj_replaced();
                (n_rebuild, last_merge) = (n_rebuild + 1, nkf);
                // view.json 은 다음 장면(한 장면에 몰리지 않게)
                scene_json = fresh_outputs(&mut run_id, a.scene_vox, pw.as_ref());
                view_due = true;
                mem.prune(t);
                mem.merge_pass();
                busy = true;
                prune_objs = true; // 옛 id 파일은 다음 기록 때 지움(뷰어가 지금 view.json 을 받기 전 옛 것을 읽는 동안은 남겨 둠)
                }
            }
            clock.add(P::Install, c_in);
            let c_rs = Instant::now();
            if rb_job.is_none() && !behind && kfs.stale() && z0.is_some() && (force_rb || if det_rb { t - rb_t0 >= REBUILD_EVERY_S } else { last_rebuild.elapsed().as_secs_f64() >= REBUILD_EVERY_S }) {
                force_rb = false;
                UPS.lock().unwrap().retain(|s, _| kfs.kfs().iter().any(|k| k.seq == *s));
                let snap = snapshot(&kfs, &stream_fix, z0.unwrap_or(0.0));
                // 점 지도는 다시 쌓기를 기다리지 않고 지금 바로 청크 자세만 고침(점유 격자 · 물체만 작업 스레드가 다시 쌓음)
                if let Some(p) = pw.as_mut() {
                    p.repose(&snap);
                }
                let (ar, k, next, moved) = (a_rb.clone(), seq.k, mem.next + 100_000, kfs.moved); // 물체 id: 쌓는 동안 실시간에서 생긴 id 와 겹치지 않게
                kfs.clear_dirty();
                // 지난 중간 상태는 새 작업에 넘기고 여기서는 놓는다: 이어 받지 않는 것(처음 달라진 장면 뒤)이 다시 쌓는 동안 남지 않게
                let cache = rb_cache.take();
                rb_job = Some(Pending::on(&mut rb_lane, move || rebuild_maps(&ar, k, &snap, next, moved, cache)));
                last_rebuild = Instant::now();
                (rb_t0, rb_due) = (t, t + REBUILD_EVERY_S);
            }
            clock.add(P::RbStart, c_rs);
            let raw = (r, p); // 받은 위치(수평 맞춤 전): 다시 쌓기용 보관
            if lost {
                stream_lost += (w > 0) as u32; // w = 0: 끝에 남은 그래프 노드만 담은 장면
                if w == 0 {
                    return;
                }
                if viewer_live(a) && POSE_FIX.lock().unwrap().is_none() {
                    // 뷰어: 마지막 위치 그대로, 놓침 표시(손카메라 빨간색)
                    out::write_direct(&a.out.join("pose.json"), out::json_bytes(&json!({"t": t, "cam": cam_json, "pose": last_pose, "ok": false, "wall": wall_ms()})));
                }
                return;
            }
            if held && no_map {
                return; // 위치만 장면은 맡아 두지도 않음
            }
            if held {
                // 맡아 둘 장면: 믿는 지도와 이어지지 않은 새 지도의 위치라 지금 지도에는 넣지 않고 보관만 한다.
                // 기준 노드가 믿는 노드로 바뀌면(루프 클로저로 이어짐) 다시 쌓기가 고친 위치로 넣는다
                stream_held += 1;
                if leveled && kfs.holds(anchor) {
                    let keep = kfs.push_lazy(t, anchor, raw.0, raw.1, cam_height(&hist_h), w, h, dets, true);
                    match (pw.as_mut(), keep) {
                        (Some(pw), Some(kf)) => pw.hold(std::mem::take(&mut *depth), std::mem::take(&mut *rgb), w, h, kf), // 이 장면은 여기서 끝: 복사 없이 넘김(압축은 점 작업 스레드)
                        (None, Some(kf)) => { kf.fill(&rgb, &depth); let _ = kf.pts.set(None); }
                        _ => {}
                    }
                }
                if viewer_live(a) && !held_live && POSE_FIX.lock().unwrap().is_none() {
                    out::write_direct(&a.out.join("pose.json"), out::json_bytes(&json!({"t": t, "cam": cam_json, "pose": last_pose, "ok": false, "wall": wall_ms()})));
                }
                return;
            }
            // 깊이는 받은 u16 그대로: 읽는 자리마다 같은 식(v × (1 / per_m))으로 미터(장면마다 1.2 MB 미터 칸을 만들지 않음, 같은 비트)
            // 뷰어의 수평 버튼(한 프로그램이면 공유 신호, 따로 띄운 뷰어면 level.req): 지금 카메라 자세를 수평으로 삼는다. 받은 위치에 곱하는 회전을 '카메라의 위 = 세계의 위'가 되게 바꾸고,
            // 보관한 장면을 그 회전으로 다시 쌓아 이미 만든 지도·물체도 함께 바로 세운다(쌓는 중이면 끝난 뒤에)
            if a.stream.is_some() && a.live > 0.0 && rb_job.is_none() && level_requested(a) {
                let up_raw = [-raw.0[0][1], -raw.0[1][1], -raw.0[2][1]]; // 카메라 좌표의 위(−y)를 받은 좌표로
                let fix = rot_between(&up_raw, &[0.0, 0.0, 1.0]);
                let old_t: M3 = [[stream_fix[0][0], stream_fix[1][0], stream_fix[2][0]], [stream_fix[0][1], stream_fix[1][1], stream_fix[2][1]], [stream_fix[0][2], stream_fix[1][2], stream_fix[2][2]]];
                let delta = mm(&fix, &old_t); // 지금까지의 좌표 → 새 좌표
                for e in est_traj.iter_mut() {
                    (e.1, e.2) = (mv(&delta, &e.1), mm(&delta, &e.2));
                }
                let tilt = delta[2][2].clamp(-1.0, 1.0).acos().to_degrees();
                // 바닥 높이 원점도 새 좌표로: 지금 보이는 카메라 높이가 이어지게(아직 안 정했으면 잰 높이로)
                let h_cur = z0.map_or(cam_height(&hist_h), |z| mv(&stream_fix, &raw.1)[2] - z);
                stream_fix = fix;
                leveled = true;
                UPS.lock().unwrap().clear(); // 장면별 '위'는 옛 좌표의 위
                tilt_c = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
                big_tilt.clear();
                z0 = Some(mv(&stream_fix, &raw.1)[2] - h_cur);
                kfs.dirty = true;
                force_rb = true;
                common::info!("수평 버튼: 지금 카메라 자세를 수평으로 삼음(지도를 {tilt:.1}° 돌려 다시 쌓음)");
            }
            // 위치 쪽이 IMU 중력 · 수평면으로 지도를 수평으로 맞춰 보냄: 받은 그대로 수평(첫 장면 가정 · 바닥 합의 없음, 수평 버튼은 그대로 됨)
            if gravity && !leveled && a.stream.is_some() {
                (leveled, upright, refine) = (true, false, false);
                common::info!("수평: 위치 추적이 중력(IMU) · 수평면으로 맞춘 지도를 그대로 씀");
            }
            if std::mem::take(&mut upright) && !leveled {
                stream_fix = rot_between(&[-raw.0[0][1], -raw.0[1][1], -raw.0[2][1]], &[0.0, 0.0, 1.0]);
                (leveled, refine) = (true, true);
                common::info!("수평: 첫 장면 카메라를 똑바로 선 것으로 보고 시작(바닥 합의가 나오면 고침)");
            }
            if a.stream.is_some() {
                r = mm(&stream_fix, &r);
                p = mv(&stream_fix, &p);
            }
            let c_vo = Instant::now();
            // 수평 합의: 위치가 확인된 장면마다 수평면 법선(세계)을 모으고, 15 장 이상이 10° 안에서 합의하면 세계를 한 번 바로 세운다
            if (!leveled || refine) && a.stream.is_some() {
                if let Some(n) = up_normal(&depth, w, h, seq.k, &r, refine, if refine && starts_upright(&a) { UPRIGHT_PLANE_MAX_DEG } else { 50.0 }, a.min_depth) {
                    grav_obs.push(n);
                }
                if grav_obs.len() >= 15 {
                    let mean = |v: &[V3]| {
                        let s = v.iter().fold([0.0; 3], |a, b| add(&a, b));
                        let l = norm(&s).max(1e-9);
                        s.map(|x| x / l)
                    };
                    let m0 = mean(&grav_obs);
                    let inl: Vec<V3> = grav_obs.iter().copied().filter(|n| dot(n, &m0) > 10f64.to_radians().cos()).collect();
                    if inl.len() * 10 >= grav_obs.len() * 6 {
                        'lv: {
                        let up = mean(&inl);
                        let fix = rot_between(&up, &[0.0, 0.0, 1.0]);
                        let tilt = up[2].clamp(-1.0, 1.0).acos().to_degrees();
                        // 실시간 카메라 · 우리 녹화는 시작 장면을 수평으로 든다: 바닥 합의는 작은 기울기만 고침(비스듬히 보인 벽 · 책상 위 물건 면을 바닥으로 잡지 않게).
                        // 다른 녹화(TUM)는 첫 장면이 46° 숙여 있기도 해서 70° 까지
                        let max_tilt = if starts_upright(&a) { LIVE_LEVEL_MAX_DEG } else { 70.0 };
                        if refine && tilt > max_tilt {
                            // 첫 장면이 똑바르다는 가정과 크게 다르면 믿지 않음(세계를 뒤집지 않음, 천장은 floor_only 로 이미 빠짐): 모은 것을 버리고 계속
                            if !level_rejected {
                                common::info!("수평 맞춤: 바닥 합의가 처음 가정과 {tilt:.1}° 달라 버림(이후 같은 알림 생략)");
                                level_rejected = true;
                            }
                            grav_obs.clear();
                            break 'lv;
                        }
                        if std::mem::take(&mut refine) {
                            // 처음 가정(첫 장면이 똑바름)을 바닥 합의로 고침: 지난 위치 · 바닥 높이 원점도 새 좌표로, 지도는 다시 쌓음
                            for e in est_traj.iter_mut() {
                                (e.1, e.2) = (mv(&fix, &e.1), mm(&fix, &e.2));
                            }
                            // 바닥 높이 원점은 지금 보이는 카메라 높이가 새 좌표에서도 이어지게(실시간: 다시 재면 1.40 → 0.52 m 로 바뀌어 지도 전체가 0.88 m 내려감).
                            // 아직 안 정했으면 기울어진 채 잰 표본은 버리고 다시 모음
                            match z0 {
                                Some(z) => z0 = Some(mv(&fix, &p)[2] - (p[2] - z)),
                                None => h_hold = Some(cam_height(&hist_h)),
                            }
                            hist_h.clear();
                            // 장면별로 바닥에 맞춰 둔 '위'는 기울어진 처음 가정 좌표의 위라 버림(남기면 다시 쌓을 때 그 장면들을 다시 기울여
                            // 처음 구간의 책상 · 모니터가 0.7 ~ 0.9 m 떠 카메라가 그 사이를 지나감)
                            UPS.lock().unwrap().clear();
                            tilt_c = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]; // 바닥 기울기 고침도 옛 좌표 몫
                            big_tilt.clear();
                            (kfs.dirty, force_rb) = (true, true);
                        }
                        r = mm(&fix, &r);
                        p = mv(&fix, &p);
                        stream_fix = mm(&fix, &stream_fix);
                        leveled = true;
                        common::info!("수평 맞춤: 처음 가정이 {:.1}° 기울어져 있었음({} / {} 장 합의)", up[2].clamp(-1.0, 1.0).acos().to_degrees(), inl.len(), grav_obs.len());
                        }
                    } else if grav_obs.len() > 60 {
                        grav_obs.drain(..30); // 합의가 안 되면 오래된 것부터 버리고 계속
                    }
                }
            }
            if a.stream.is_some() && leveled {
                est_traj.push((t, p, r));
                // 바닥으로 기울기 고침: 세 장마다 바닥 면 법선을 재 고침 회전을 반씩 다가가게(잡음은 누름), 자세에 곱함
                r = mm(&tilt_c, &r);
                // 위치 쪽이 수평으로 맞춘 지도(GRAVITY: IMU 중력 · 수평면)는 위치 쪽이 수평을 지키므로 바닥으로 고치지 않음: 비스듬한 면을 바닥으로 잡으면 고칠수록 더 숙여져
                // 가만히 있어도 지도가 계단처럼 기울며 겹겹이 쌓였다(위치 쪽 지도 기울기 0.0° 인데 받은 쪽 −30°)
                if !gravity && nkf % 3 == 0 && !no_map {
                    if let Some(n) = up_normal(&depth, w, h, seq.k, &r, true, 50.0, a.min_depth) {
                        let n = { let l = norm(&n).max(1e-9); n.map(|x| x / l) };
                        if n[2] > 25f64.to_radians().cos() {
                            let half = { let m = add(&n, &[0.0, 0.0, 1.0]); let l = norm(&m).max(1e-9); m.map(|x| x / l) };
                            let step = rot_between(&n, &half);
                            tilt_c = orthonormal(&mm(&step, &tilt_c)); // 곱이 쌓여도 회전으로 남게
                            r = mm(&step, &r);
                            big_tilt.clear();
                        } else if !starts_upright(a) {
                            // 실시간 카메라 · 우리 녹화는 시작 장면을 수평으로 들고(수평 맞춤 상한과 같은 가정) 놓친 조각은 루프로 처음 지도에 다시 붙으므로 한 번에 크게 돌리지 않음:
                            // 손에 든 카메라가 책상을 내려다볼 때 비스듬한 면 합의로 지도를 41 ~ 47° 씩 두 번 돌려 지도가 기울었다.
                            // 25° 넘게 기운 바닥: 위치 추적이 놓친 뒤 새 지도 조각이 통째로 기운 경우(빈 녹화 구간 뒤 31 ~ 45°).
                            // 한 장으로는 믿지 않고, 바닥 법선 BIG_TILT_N 개가 10° 안에서 60 % 넘게 모이면 그 평균으로 한 번에 맞춤
                            big_tilt.push(n);
                            big_t = t;
                            if big_tilt.len() >= BIG_TILT_N {
                                let s = big_tilt.iter().fold([0.0; 3], |a, b| add(&a, b));
                                let m0 = { let l = norm(&s).max(1e-9); s.map(|x| x / l) };
                                let inl: Vec<V3> = big_tilt.iter().copied().filter(|q| dot(q, &m0) > 10f64.to_radians().cos()).collect();
                                if inl.len() * 10 >= big_tilt.len() * 6 {
                                    let s = inl.iter().fold([0.0; 3], |a, b| add(&a, b));
                                    let m = { let l = norm(&s).max(1e-9); s.map(|x| x / l) };
                                    let step = rot_between(&m, &[0.0, 0.0, 1.0]);
                                    tilt_c = orthonormal(&mm(&step, &tilt_c));
                                    r = mm(&step, &r);
                                    common::info!("기울기 고침: 지도가 {:.0}° 기울어 있어 바닥 합의({} / {} 장)로 맞춤", m[2].clamp(-1.0, 1.0).acos().to_degrees(), inl.len(), big_tilt.len());
                                    big_tilt.clear();
                                } else if big_tilt.len() > 3 * BIG_TILT_N {
                                    big_tilt.drain(..BIG_TILT_N);
                                }
                            }
                        }
                    }
                }
            }
            let c2 = Instant::now();
            clock.load += load;        clock.seg += seg_s;

            // 바닥 높이: 화면 아래쪽 점이 카메라 아래로 얼마나 떨어졌나(95 %) → 카메라 높이, 짧게 평활
            let back = |u: usize, v: usize| -> Option<V3> {
                let z = depth.at(v * w + u) as f64;
                (z > a.min_depth && z < MAX_DEPTH_M).then(|| [(u as f64 - cx) / fx * z, (v as f64 - cy) / fy * z, z])
            };
            let mut below = vec![];
            let up_c = [r[2][0], r[2][1], r[2][2]]; // 세계 z 를 카메라 좌표로(Rᵀ·ẑ)
            for v in (h / 2..h).step_by(16) {
                for u in (8..w).step_by(16) {
                    if let Some(pc) = back(u, v) {
                        below.push(-dot(&pc, &up_c));
                    }
                }
            }
            if below.len() > 50 {
                let ch = floor_drop(&below);
                if (0.5..2.5).contains(&ch) && !no_map {
                    hist_h.push(ch);
                }
            }
            // 바닥 높이를 받았으면 카메라 높이는 재지 않고 그 차이
            let h_now = match (a.floor_z, z0) { (Some(_), Some(z)) => p[2] - z, _ => cam_height(&hist_h) };
            // 바닥 높이 원점: 수평이 정해진 뒤 카메라 높이 표본이 Z0_SAMPLES 장 모이면 그 중앙값으로, 바닥이 덜 보였어도 Z0_SAMPLES 장(약 1 초)이
            // 지나면 그때 쓰던 높이(수평 맞춤 직전 값, 처음에는 모인 표본의 중앙값 · 없으면 1.4 m)로 한 번 정하고 지도를 다시 쌓음.
            // 한 장면 값은 화면 아래쪽에 책상이 보였나 바닥이 보였나로 0.5 ~ 2.2 m 오간다: 정한 뒤에는 그대로 둔다
            // (책상 앞 시작에서 바닥을 못 본 채 높이를 장면마다 따라가면, 아래를 본 몇 장으로 지도 높이가 0.88 m 바뀌어 두 겹이 됨)
            if leveled && z0.is_none() {
                z0_wait += 1;
                if hist_h.len() >= Z0_SAMPLES || z0_wait >= Z0_SAMPLES {
                    let h = if hist_h.len() >= Z0_SAMPLES { h_now } else { h_hold.unwrap_or(h_now) };
                    z0 = Some(p[2] - h);
                    (h_hold, z0_wait) = (None, 0);
                    (kfs.dirty, force_rb) = (true, true);
                    common::info!("바닥 높이 정함: 카메라가 바닥 위 {h:.2} m(바닥 표본 {} 장)", hist_h.len());
                }
            }
            let z0v = z0.unwrap_or(p[2] - h_hold.unwrap_or(h_now));
            // 실시간 스트림: 받는 스레드가 다음 장면부터 이 회전 · 원점으로 위치를 바로 냄(이 장면은 아직 아무도 안 냈으면 아래에서)
            let pose_first = early_pose_on && POSE_FIX.lock().unwrap().replace((stream_fix, z0v)).is_none();
            let pwc = [p[0], p[1], p[2] - z0v];
            // 위치가 확인된 장면만 지도·물체에 넣는다(실패해 예측 위치뿐인 장면은 지도를 어긋나게 함).
            // 위를 보는 장면(수평 맞춘 지도에서 카메라 시선이 수평보다 LOOK_UP_DEG 넘게 위 = 천장을 보는 중)도 넣지 않는다: 점 · 물체 · 보관 모두 빼고 위치만
            let looking_up = r[2][2] > LOOK_UP_DEG.to_radians().sin();
            // 바닥이 25° 넘게 기울어 보이는 동안(합의를 기다리는 중, 마지막으로 잰 지 1 초 안)은 지도 · 보관에 넣지 않음:
            // 기운 채 넣은 장면은 고친 뒤에도 남아 바닥 아래로 비탈을 만든다
            let tilt_wait = !big_tilt.is_empty() && t - big_t < 1.0;
            let map_ok = leveled && !no_map && !looking_up && !tilt_wait;
            // 이 장면의 바닥(책상) 높이: 팔 스트림 + --floor-z 면 깊이로 잰 책상 면(못 재면 앞 값), --floor-z 만이면 그 높이, 아니면 카메라 높이에서
            let floor_z = if a.floor_z.is_some() && arm {
                if map_ok {
                    desk.frame(&depth, w, h, seq.k, &r, &pwc, a.min_depth, a.max_depth);
                }
                embed::set_desk(desk.z());
                desk.z()
            } else {
                pwc[2] - h_now
            };
            // 막 놓았으면 이 장면의 판에 놓은 자리 점까지 담아 바로 낸다(뷰어는 이 판부터 쥔 물체를 따로 그리지 않음)
            let holds = holds_at(t, hold_n, &stream_fix, z0v);
            (mem.clock, mem.moving) = (t, moving);
            let tips = std::mem::take(&mut *TIPS.lock().unwrap());
            if carry.is_none() && grip.is_none() {
                mem.touched(&tips);
            }
            // 쥔 것이 없는 장면이면 그 사이 끝난 쥠을 하나씩 차례로, 쥔 장면이면 지금 쥠만
            let mut under = Under { pts: pw.as_mut(), floor: floor_z };
            let mut put = false;
            for i in if grasp.is_some() { holds.len().saturating_sub(1) } else { 0 }..holds.len().max(1) {
                put |= hold_frame(&mut carry, &mut grip, &mut hold_n, grasp.as_ref(), holds.get(i).copied(), &r, &pwc, &mut mem, &mut *depth, seq.k, w, &mut under, &rides);
            }
            // 물리가 움직인 물체: 굳은 몸으로 옮긴 것을 물리가 낸 자세로 고치고, 있던 자리 · 지나는 자리의 깊이를 지움
            put |= ride_frame(&mut riders, &rides, carry.as_ref(), (&stream_fix, z0v), (&r, &pwc), &mut mem, &mut *depth, seq.k, w, &mut under);
            (write_late, scene_late) = (write_late || put, scene_late || put);
            let had_dets = dets.is_some();
            // 물체 정체: 분할 장면은 마스크마다 트랙 · 생김새
            let idn = &mut ident;
            // 특징이 있는 장면은 지도에 안 넣는 장면도 넘김(기준 칸 번호를 같은 규칙으로 이어 가게)
            let looks = if map_ok || look.is_some() { idn.frame(look, &rgb, w, h, &own, dets.as_deref().filter(|_| map_ok)) } else { vec![] };
            let (c3, c4, cover, ids) = map_frame(a, seq.k, t, &r, &pwc, floor_z, &depth, &rgb, &own, w, h, &dets, &looks, map_ok, &mut grid, &mut mem, &mut traj, &mut map_traj);
            // 앞 분할 장면과 같은 사진: 물체 관측은 새 증거가 아니라 더하지 않고, 물체가 있던 자리가 비었는지만 새로 잰 깊이로 본다.
            // 손 · 손에 든 것이 보이던 장면은 뺀다
            if again != Again::No && map_ok && intr_last.1.is_empty() {
                let hide: Option<Vec<maps::Hide>> = (!own.is_empty()).then(|| (0..w * h).map(|i| if slam::stream::self_px(&own, i) { maps::Hide::Own } else { maps::Hide::No }).collect());
                // 그 뒤 합쳐지거나 옛 번호를 이어받은 물체는 지금 번호로
                last_seen = last_seen.iter().map(|&id| mem.id_now(id)).collect();
                mem.check_missing(&last_seen, seq.k, &r, &pwc, &depth, w, h, floor_z, hide.as_deref(), t);
                if again == Again::Rest {
                    mem.objs.iter_mut().filter(|o| last_seen.contains(&o.id) && o.carry.is_none() && !o.off_desk()).for_each(|o| o.last_seen = t);
                }
            }
            if had_dets {
                last_seen = ids.iter().flatten().copied().collect();
            }
            if std::mem::take(&mut mem.settled) {
                (write_late, scene_late) = (true, true);
            }
            // 점의 임자: 고운 지도(손목 카메라 책상)에서 화면에 낸 물체. 쥔 물체는 그 둘레 깊이를 이미 지웠으니 놓을 때까지 빠진다
            if a.scene_vox <= FINE_VOX && map_ok && (had_dets || put || owners.is_none()) {
                owners = Some(std::sync::Arc::new(owned::Owners::new(
                    mem.objs.iter().filter(|o| !o.off_desk() && o.carry.is_none() && o.n_obs >= SHOW_OBS).map(|o| (o.id, o.pose, o.frame, o.settle.is_none(), o.cells.values().filter(|v| v.n > 0).map(|v| v.sum.map(|x| x as f64 / v.n as f64)))),
                    floor_z,
                )));
            }
            *SHOWN.lock().unwrap() = Some(std::sync::Arc::new(mem.objs.iter().filter(|o| !o.off_desk() && o.n_obs >= SHOW_OBS).map(|o| (o.id, (o.pose, o.frame))).collect()));
            riders.note(&mem, t);
            *ride::SEEN.lock().unwrap() = Some(std::sync::Arc::new(ride::Seen::of(&mem, &riders, t)));
            idn.overlay(&ids, t);
            // 움직이는 것: 조금 전 빈 곳으로 본 자리에 온 표면(집게 · 손 화소는 빼고)
            let c_m = Instant::now();
            if map_ok && w > 0 {
                motion.frame(t, seq.k, &pwc, &r, (w, h), |i| depth.at(i), |i| cover.as_ref().is_some_and(|c| c[i]) || (!own.is_empty() && slam::stream::self_px(&own, i)),
                             dets.as_deref().unwrap_or(&[]), &ids);
            } else {
                motion.reset();
            }
            for o in mem.objs.iter_mut() {
                o.moving = motion.movers().iter().find(|m| m.id == o.id).map(|m| m.c);
            }
            clock.add(P::Motion, c_m);
            let person = hold_intruders(&mut intr_last, t, had_dets, cover);
            clock.part[P::Vo as usize] += (c2 - c_vo).as_secs_f64();
            clock.part[P::Map as usize] += (c3 - c2).as_secs_f64();
            clock.part[P::Obj as usize] += (c4 - c3).as_secs_f64();
            let c_pt = Instant::now();
            // 보관(줄인 보관이어도 점 지도는 점 작업 스레드가 붙이는 점 격자로 다시 쌓음)
            let keep = (map_ok && a.stream.is_some() && !arm)
                .then(|| kfs.push_lazy(t, anchor, raw.0, raw.1, h_now, w, h, dets, true))
                .flatten();
            // 보관 장면에 이때 고친 카메라 자세의 위(카메라 좌표)를 붙여 둠: 다시 쌓을 때 노드가 움직여도 같은 기울기 고침을 다시 함
            if let Some(kf) = &keep {
                UPS.lock().unwrap().insert(kf.seq, [r[2][0], r[2][1], r[2][2]]); // Rᵀ·ẑ
            }
            // 같은 사진(again)은 점 지도에 새로 넣을 것이 없다: 점 줄이 밀리면 여기서 기다리게 되므로 넣지 않음
            if let (Some(p), true) = (pw.as_mut(), map_ok && again == Again::No) {
                // 깊이·사진은 이 뒤 본 스레드가 쓰지 않으므로 복사 없이 넘김
                let rgb_pts = std::mem::take(&mut *rgb);
                p.frame(r, pwc, drop_px(std::mem::take(&mut *depth), person), rgb_pts, w, h, keep, behind, owners.clone(), std::mem::take(&mut mem.owns));
            } else if let Some(kf) = keep {
                kf.fill(&rgb, &depth);
            }
            clock.add(P::Pts, c_pt);
            last_pose = [pwc[0], pwc[1], (r[1][2]).atan2(r[0][2])];
            cam_json = json!({"pos": pwc, "R": r});
            // 팔 스트림: 책상이 안 보이는 장면(쉬는 자세는 받침 옆 매트만 봄)이면 뷰어가 알림 띠를 띄움
            if arm && a.floor_z.is_some() && !desk.in_view() {
                cam_json["desk"] = json!(false);
            }
            nkf += 1;
            // 실시간: 카메라 위치만 담은 작은 pose.json 은 장면마다(스트림은 받는 스레드가 받자마자 냄, 여기서는 첫 장면과 TUM · 카메라 입력만),
            // 지도·물체·그래프(view.json)는 0.4 초마다
            if viewer_live(a) && (!early_pose_on || pose_first) {
                out::write_direct(&a.out.join("pose.json"), out::json_bytes(&json!({"t": t, "cam": cam_json, "pose": last_pose, "ok": true, "wall": wall_ms()})));
            }
            // 메모리 기억 폴더(--serve): 받은 장면마다 바로 뷰어에(view 판은 뷰 스레드가 짜고 밀리면 마지막 것만, 점 노드는 점 작업 스레드가 한가할 때마다). 디스크 기록이면 0.4 · 1 초 간격
            let write_now = write_late || if viewer_live(a) { last_view.elapsed().as_secs_f64() >= view_gap || nkf == 1 } else { nkf % (if behind { 15 } else { 5 }) == 0 || nkf == 1 };
            // 3D 점 지도: 실시간은 1 초마다(전에는 장면 번호가 기록 시점과 우연히 맞을 때만 나가 몇 초씩 비었다), 아니면 장면 수로
            let scene_now = write_now && (scene_late || if viewer_live(a) { let e = last_scene.elapsed().as_secs_f64(); (e >= scene_gap && pw.as_ref().is_none_or(|p| p.idle())) || e >= scene_max } else { nkf % 50 == 0 || nkf % SCENE_EVERY == 1 });
            // 갈아 끼우기 일을 한 장면이면 정기 기록을 다음 장면으로
            let write_now = if busy && write_now {
                (write_due, scene_due) = (true, scene_now);
                false
            } else {
                write_now
            };
            if !write_now && nkf >= last_merge + 15 {
                let c_m = Instant::now();
                last_merge = nkf;
                mem.prune(t);
                mem.merge_pass();
                clock.add(P::Merge, c_m);
            }
            if write_now || view_late {
                let c_sc = Instant::now();
                let mut scene_done = false;
                if write_now {
                last_view = Instant::now();
                if scene_now || nkf == 1 {
                    last_scene = Instant::now();
                    scene_done = true;
                    // 새로 확정된 칸만 조각 파일로: 뷰어는 아직 안 받은 조각만 받는다(원격 접속에서 지도 전체를 매번 받지 않게)
                    scene_json = json!({"run": run_id, "voxel": a.scene_vox});
                    if let Some(p) = pw.as_mut() {
                        p.write(body_parts(a, &mem));
                        if put {
                            p.lane.wait_idle();
                        }
                        scene_json["submap"] = p.json();
                    }
                }
                }
                // 병합 후처리는 키프레임 15 장마다(물체 쌍을 매번 다 보지 않게, 중복이 자라기 전에 합침)
                let merge = write_now && nkf >= last_merge + 15;
                if merge {
                    last_merge = nkf;
                }
                clock.add(P::Scene, c_sc);
                let c_v = Instant::now();
                // 점 노드를 쓴 장면은 view.json 을 다음 장면으로 미룸(한 장면에 몰리지 않게). 병합은 제때(결과가 같게)
                if scene_done && nkf > 1 && !(out::memory_only() && viewer_live(a)) { // 메모리 기억 폴더는 같은 장면에서(미루면 실시간에선 장면마다 다시 미뤄져 판이 안 나감)
                    if merge {
                        mem.prune(t);
                        mem.merge_pass();
                    }
                    view_due = true;
                } else {
                    write_view(&a.out, &grid, &mut mem, &mut view, &traj, t, last_pose, &cam_json, &scene_json, &events, merge, VIEW_REFRESH);
                }
                clock.add(if merge { P::Merge } else { P::View }, c_v);
                let c_p = Instant::now();
                if !view_late && !view_due && std::mem::take(&mut prune_objs) {
                    prune_object_files(&a.out, &mem, false);
                }
                clock.add(P::Prune, c_p);
            }
            events.step(&mem, t, &a.out);
            // 맨바닥 칸(bare.bin): 2 % 넘게 늘었을 때만 다시 씀
            if mem.bare_len() > bare_saved + bare_saved / 50 {
                bare_saved = mem.bare_len();
                out::write_owned(&a.out.join("bare.bin"), mem.bare_bytes());
            }
            timeline.step(&mem, motion.movers(), t);
            if let Some(f) = a.fork.as_ref().filter(|f| f.first && f.hub.at == t) {
                f.hub.publish(LapState {
                    mem: mem.clone(), grid: grid.clone(), traj: traj.clone(), map_traj: map_traj.clone(), hist_h: hist_h.clone(), z0, z0_wait,
                    events: events.clone(), timeline: timeline.past(), motion: motion.clone(), ident: ident.clone(), names: embed::keep(), intr_last: intr_last.clone(),
                    counts: (nkf, last_merge, bare_saved), due: (view_due, write_due, scene_due),
                });
            }
            let c5 = Instant::now();
            clock.vo += (c2 - c_vo).as_secs_f64();
            clock.map += (c3 - c2).as_secs_f64();
            clock.obj += (c4 - c3).as_secs_f64();
            clock.write += (c5 - c4).as_secs_f64();
            clock.n += 1;
            clock.end_frame(c_top.elapsed().as_secs_f32() * 1e3, nkf);
            if let (Some(ti), Some(tr)) = (t_in, t_ready) {
                let ms = |a: Instant, b: Instant| b.saturating_duration_since(a).as_secs_f32() * 1e3;
                let now = Instant::now();
                lat.push([ms(ti, tr), ms(tr, c_top), ms(c_top, now), ms(ti, now)]);
            }
            if clock.t_span.0 == 0.0 { clock.t_span.0 = t; }
            clock.t_span.1 = t;
            if lag_on {
                let l = lag_of(pace0, pace_t0, t, lag_rate) as f32;
                clock.lag.push(l);
                if rb_job.is_some() {
                    lag_rb = (lag_rb.0 + 1, lag_rb.1.max(l));
                }
            }
            if nkf % 25 == 0 {
                let n = clock.n as f64;
                println!("kf {nkf} objects {} ({} gone) | ms/kf wait {:.0} seg {:.0} vo {:.0} map {:.0} obj {:.0} write {:.0} | {:.1} kf/s | pos ({:.2},{:.2},{:.2})",
                         mem.objs.len(), mem.objs.iter().filter(|o| o.off_desk()).count(),
                         clock.load / n * 1e3, clock.seg / n * 1e3, clock.vo / n * 1e3, clock.map / n * 1e3, clock.obj / n * 1e3, clock.write / n * 1e3,
                         n / t0.elapsed().as_secs_f64(), p[0], p[1], p[2]);
                // 메모리: 프로세스 RSS · 메모리 기억 폴더(파일 수 · MB) · 보관 장면(MB)
                let rss = std::fs::read_to_string("/proc/self/status").ok().and_then(|s| s.lines().find_map(|l| l.strip_prefix("VmRSS:")).and_then(|v| v.trim().trim_end_matches(" kB").trim().parse::<f64>().ok())).unwrap_or(0.0) / 1024.0;
                let (mf, mb) = sgview::memfs::usage();
                println!("mem kf {nkf} t {:.1} rss_mb {rss:.0} memfs_files {mf} memfs_mb {:.1} kfstore_mb {:.1}", t, mb as f64 / 1048576.0, kfs.bytes() as f64 / 1048576.0);
            }
        };
    // ---------------------------------------------------------------- 처리 루프
    // 입력(스트림 · TUM) → 분할(비동기 · 동기) → 장면 차례대로 물체 기억. 스레드 넘김 없이 한 루프에서, 무거운 뒤 일은 줄(점 · 뷰 · 기록 · 사진 벡터 · 다시 쌓기)이 작업 풀에서
    let drv = Driver::new(a, seg, stream_rd, stream_first, pace0, pace_t0, lag_on, io);
    let seg = drv.run(a, &seq, io, &mut body);
    drop(body);
    let (drv_dropped, drv_seg, drv_stats) = DRV_STATS.with(|d| d.get());
    // 끝: 마지막 다시 쌓기 뒤에 노드가 또 움직였으면 끝난 그래프로 한 번 더(결과 지도·물체·poses_map.txt 가 최종 위치를 따름)
    let mut installed = false;
    if let Some(job) = rb_job.take() {
        let rb = job.join();
        rb_cache = Some(rb.cache.clone());
        install(a, seq.k, rb, &kfs, &stream_fix, z0.unwrap_or(0.0), &mut grid, pw.as_mut(), &mut mem, &mut traj, &mut map_traj);
        view.traj_replaced();
        (n_rebuild, installed) = (n_rebuild + 1, true);
    }
    kfs.settle(true);
    if kfs.stale() {
        let snap = snapshot(&kfs, &stream_fix, z0.unwrap_or(0.0));
        let rb = rebuild_maps(a, seq.k, &snap, mem.next + 100_000, kfs.moved, rb_cache.clone());
        kfs.clear_dirty();
        install(a, seq.k, rb, &kfs, &stream_fix, z0.unwrap_or(0.0), &mut grid, pw.as_mut(), &mut mem, &mut traj, &mut map_traj);
        view.traj_replaced();
        (n_rebuild, installed) = (n_rebuild + 1, true);
    }
    if installed {
        fresh_outputs(&mut run_id, a.scene_vox, None); // scene_json 은 아래 마지막 기록에서 다시 만듦
    }
    if a.stream.is_some() {
        common::info!("다시 쌓기 {n_rebuild} 번, 보관 장면 {} 개({:.0} MB)", kfs.len(), kfs.bytes() as f64 / 1048576.0);
    }
    common::info!("{}", out::stats::report());
    if !est_traj.is_empty() {
        let mut s = String::from("# timestamp x y z qx qy qz qw (OpenCV 카메라 → 세계)\n");
        for (t, p, r) in &est_traj {
            let q = quat_of(r);
            s += &format!("{t:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6}\n", p[0], p[1], p[2], q[0], q[1], q[2], q[3]);
        }
        let _ = std::fs::write(a.out.join("poses_est.txt"), s);
    }
    // 지도에 넣은 장면의 카메라 위치(view.json 좌표, 바닥 높이 맞춘 뒤)
    if !map_traj.is_empty() {
        let mut s = String::from("# timestamp x y z qx qy qz qw (OpenCV 카메라 → 지도)\n");
        for (t, p, r) in &map_traj {
            let q = quat_of(r);
            s += &format!("{t:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6}\n", p[0], p[1], p[2], q[0], q[1], q[2], q[3]);
        }
        let _ = std::fs::write(a.out.join("poses_map.txt"), s);
    }
    scene_json = json!({"run": run_id, "voxel": a.scene_vox});
    // 점 지도: 남은 노드를 모두 쓰고 점 작업 스레드를 끝냄
    let (n_pts, scene_mb, pts_dropped) = match pw.as_mut() {
        Some(p) => {
            let (n, mb, j) = p.finish(body_parts(a, &mem));
            scene_json["submap"] = j;
            (n, mb, (p.dropped, p.skipped))
        }
        None => (0, 0.0, (0, 0)),
    };
    let t_end = traj.last().map_or(0.0, |x| x.0);
    for o in mem.objs.iter_mut().filter(|o| o.dirty) {
        o.cells_saved = 0; // 마지막 기록은 바뀐 물체를 모두 내보냄
    }
    shape::drain(); // 맡긴 완성 모양도
    write_view(&a.out, &grid, &mut mem, &mut view, &traj, t_end, last_pose, &cam_json, &scene_json, &events, true, usize::MAX);
    if a.vocab.is_some() {
        // 방금 병합으로 바뀐 이름까지 view.json 에 넣음
        write_view(&a.out, &grid, &mut mem, &mut view, &traj, t_end, last_pose, &cam_json, &scene_json, &events, true, usize::MAX);
    }
    if shape::on() {
        // 마지막 기록이 맡긴 완성 모양을 넣고 한 번 더(병합도 새 모양으로)
        shape::drain();
        write_view(&a.out, &grid, &mut mem, &mut view, &traj, t_end, last_pose, &cam_json, &scene_json, &events, true, usize::MAX);
        let (n, avg, max) = shape::stats();
        common::info!("모양 완성 {n} 번: 물체당 평균 {avg:.1} ms · 최대 {max:.1} ms, 모양 있는 물체 {} / {}", mem.objs.iter().filter(|o| o.shape.is_some()).count(), mem.objs.len());
    }
    // 지우기는 마지막 판을 내보낸 뒤: 앞 판을 그리는 페이지가 그 판의 사진을 받을 수 있게
    view.flush();
    if n_rebuild > 0 {
        prune_object_files(&a.out, &mem, true);
    }
    out::flush_writer();
    if out::score() {
        events.save(&a.out);
    }
    if std::env::var("PAM_PAIRDBG").is_ok() {
        maps::debug_pairs(&mem);
    }
    if std::env::var("ONDEVICE_NAME_DEBUG").is_ok() {
        for (id, n, back, secs) in embed::shown_changes() {
            eprintln!("namechg O{id} {n} 번 · {secs:.1} s · 되돌아감 {back}");
        }
        for o in mem.objs.iter().filter(|o| !o.off_desk()) {
            embed::debug_name(o.id);
        }
    }
    // 리셋으로 끝난 실행: 물체 id 가 처음부터 다시 쓰이므로 id 별 이름·벡터 합을 비움
    if stream::reset_pending() {
        embed::clear();
    }
    let n = clock.n.max(1) as f64;
    // 물체 이름별 수: 화면에 쓰는 이름
    let mut by: std::collections::BTreeMap<String, u32> = Default::default();
    for o in &mem.objs {
        let n = shown_name(o).map_or_else(|| NAMELESS.into(), |l| l.0);
        if embed::structure(o.id) != Some("ceiling") {
            *by.entry(n).or_default() += 1;
        }
    }
    let mut summary = json!({"keyframes": nkf, "objects": mem.objs.len(), "gone": mem.objs.iter().filter(|o| o.off_desk()).count(),
        "scene_points": n_pts, "scene_mb": scene_mb, "pts_dropped": pts_dropped.0, "pts_near_skipped": pts_dropped.1, "ms_per_kf": {"load": clock.load / n * 1e3, "seg": clock.seg / n * 1e3, "vo": clock.vo / n * 1e3, "map": clock.map / n * 1e3,
        "obj": clock.obj / n * 1e3, "write": clock.write / n * 1e3}, "kf_per_s": n / t0.elapsed().as_secs_f64(), "by_name": by, "merged": mem.merged});
    if !clock.frame.is_empty() {
        let mut f = clock.frame.clone();
        f.sort_by(|x, y| x.partial_cmp(y).unwrap());
        let q = |p: f64| f[((f.len() - 1) as f64 * p) as usize];
        summary["frame_ms"] = json!({"p50": q(0.5), "p95": q(0.95), "p99": q(0.99), "max": q(1.0)});
    }
    if a.stream.is_some() {
        summary["stream_lost"] = json!(stream_lost);
        let (joined, waiting) = kfs.held_counts();
        summary["stream_held"] = json!({"frames": stream_held, "joined": joined, "waiting": waiting});
    }
    summary["frame_parts"] = clock.parts_json();
    summary["degraded_frames"] = json!(n_behind);
    summary["dropped_late"] = json!(drv_dropped);
    summary["seg_runs"] = json!(drv_seg);
    {
        let s = drv_stats;
        if s.n > 0 {
            let m = 1e3 / s.n as f64;
            summary["seg_stage_ms"] = json!({ "pre": s.pre * m, "infer": s.infer * m, "post": s.post * m, "submit": s.sub * m, "take": s.take * m });
            summary["seg_per_s"] = json!(s.n as f64 / s.wall.max(1e-9));
        }
    }
    summary["loop"] = io.json();
    let span = (clock.t_span.1 - clock.t_span.0).max(1e-6);
    summary["stream_kf_per_s"] = json!(clock.n as f64 / span);
    if !clock.lag.is_empty() {
        let l = &clock.lag;
        let mut s = l.clone();
        s.sort_by(|x, y| x.partial_cmp(y).unwrap());
        summary["lag_s"] = json!({"p50": s[s.len() / 2], "p95": s[(s.len() - 1) * 95 / 100], "max": s[s.len() - 1], "end": l[l.len() - 1], "rebuild_frames": lag_rb.0, "rebuild_max": lag_rb.1,
            "every_10pct": (1..=10).map(|i| l[(l.len() - 1) * i / 10]).collect::<Vec<_>>()});
    }
    let (cpu, cpu_all) = out::cpu::report();
    if cpu_all > 0.0 {
        summary["cpu_s"] = json!({"main": cpu[0], "pts": cpu[1], "infer": cpu[2], "other": cpu_all - cpu.iter().sum::<f64>(), "total": cpu_all});
    }
    if !lat.is_empty() {
        let col = |k: usize| { let mut v: Vec<f32> = lat.iter().map(|x| x[k]).collect(); common::prof::pct(&mut v) };
        summary["scene_ms"] = json!({"n": lat.len(), "seg": col(0), "queue": col(1), "main": col(2), "total": col(3)});
    }
    summary["copies"] = common::prof::copies().into_iter().filter(|c| c.1 > 0).map(|(n, k, b)| (n.to_string(), json!({"n": k, "mb": b as f64 / 1048576.0}))).collect::<serde_json::Map<_, _>>().into();
    summary["work"] = common::prof::times().into_iter().filter(|c| c.1 > 0).map(|(n, k, s)| (n.to_string(), json!({"n": k, "s": s}))).collect::<serde_json::Map<_, _>>().into();
    summary["waits"] = common::prof::waits().into_iter().filter(|c| c.1 > 0).map(|(n, k, s)| (n.to_string(), json!({"n": k, "s": s}))).collect::<serde_json::Map<_, _>>().into();
    summary["viewer_wakes"] = json!(sgview::memfs::bumps()); // 뷰어 /stream 을 깨운 횟수(파일 걸기 · view 판)
    let (ths, live) = common::prof::threads();
    summary["threads"] = json!({"live": live, "by_name": ths.iter().map(|t| json!({"name": t.name, "n": t.n, "cpu_s": t.cpu_s, "wakeups": t.wakeups, "preempted": t.preempted})).collect::<Vec<_>>()});
    println!("{summary}");
    seg
}



/// 다시 쌓은 지도 한 벌(작업 스레드에서 만들어 본 스레드가 갈아 끼움)
struct Rebuilt {
    grid: Grid,
    mem: Memory,
    traj: Vec<(f64, [f64; 3])>,
    map_traj: Vec<(f64, V3, M3)>,
    last_seq: u64, // 이 장면까지 넣음(그 뒤 보관한 장면은 갈아 끼울 때 이어서 넣음)
    extra: Snap, // 작업 스레드에서 이미 이어 넣은 장면(쌓는 동안 새로 보관한 것): 점 지도에는 갈아 끼울 때 보냄
    n: usize,
    secs: f64,
    moved: (f64, f64),
    /// 이번에 쌓을 때 쓴 장면·위치와 중간 상태: 다음 다시 쌓기가 바뀌지 않은 앞부분을 건너뜀
    cache: std::sync::Arc<RbCache>,
    /// 이번에 처음부터 다시 넣은 첫 장면 번호(0 = 처음부터)
    start: usize,
}

/// 다시 쌓기 중간 상태: i 번째 장면을 넣기 직전의 지도·물체·길(장면 순서·위치가 같으면 그대로 이어 쌓아도 처음부터 쌓은 것과 같다)
struct Ckpt {
    i: usize,
    grid: Grid,
    mem: Memory,
    traj: Vec<(f64, [f64; 3])>,
    map_traj: Vec<(f64, V3, M3)>,
}

/// 지난 다시 쌓기: 장면마다 (순번, 회전, 위치)와 중간 상태(CKPT_EVERY 장마다, 최근 CKPT_KEEP 개)
#[derive(Default)]
struct RbCache {
    keys: Vec<(u64, M3, V3)>,
    ckpts: Vec<std::sync::Arc<Ckpt>>,
}
/// 중간 상태 간격(물체 정리 주기 15 의 배수라 그 자리에서 이어도 같은 결과)
const CKPT_EVERY: usize = 120;
const CKPT_KEEP: usize = 6;

type Snap = Vec<(std::sync::Arc<kfstore::Kf>, M3, V3)>;

/// 보관한 장면과 지금 노드 위치로 만든 위치(수평 맞춤·바닥 높이 원점 적용, 지도 좌표)
/// 카메라 높이(바닥 위): 최근 15 번 잰 값의 가운데 값
/// 한 장면의 카메라 높이(m): below = 화면 아래쪽 점이 카메라보다 낮은 거리들. 바닥 = 점이 FLOOR_MIN_FRAC 넘게 모인 높이 칸(4 cm, 3 칸 창) 중
/// 가장 낮은 자리. 그 창에서 점이 가장 많은 칸 ± 2 cm 의 중앙값을 낸다(창 가장자리 칸 가운데를 쓰면 바닥보다 한 칸 낮게: Office 1.44 대 1.40 m).
/// 못 찾으면 0. 먼 깊이 잡음처럼 드문 점은 칸을 못 채워 끌려가지 않음
fn floor_drop(below: &[f64]) -> f64 {
    let mut bins = [0usize; 64];
    for &b in below {
        if (0.3..2.86).contains(&b) {
            bins[((b - 0.3) / 0.04) as usize] += 1;
        }
    }
    let need = ((below.len() as f64 * FLOOR_MIN_FRAC) as usize).max(10);
    (1..63).rev().find(|&i| bins[i - 1] + bins[i] + bins[i + 1] >= need).map_or(0.0, |i| {
        let j = (i - 1..=i + 1).max_by_key(|&j| (bins[j], j)).unwrap();
        let (lo, hi) = (0.3 + j as f64 * 0.04 - 0.02, 0.3 + (j + 1) as f64 * 0.04 + 0.02);
        let mut s: Vec<f64> = below.iter().copied().filter(|b| (lo..hi).contains(b)).collect();
        let m = s.len() / 2;
        *s.select_nth_unstable_by(m, f64::total_cmp).1
    })
}

fn cam_height(hist: &[f64]) -> f64 {
    if hist.is_empty() {
        return 1.4;
    }
    let mut s: Vec<f64> = hist.iter().rev().take(15).copied().collect();
    let mid = s.len() / 2;
    *s.select_nth_unstable_by(mid, |x, y| x.partial_cmp(y).unwrap()).1
}

/// 거의 회전인 행렬을 회전으로(그람-슈미트: 행 셋을 서로 수직인 길이 1 로)
fn orthonormal(m: &M3) -> M3 {
    let unit = |v: V3| { let l = norm(&v).max(1e-12); v.map(|x| x / l) };
    let a = unit(m[0]);
    let b = unit(sub(&m[1], &a.map(|x| x * dot(&a, &m[1]))));
    [a, b, cross(&a, &b)]
}

/// 보관 장면별 '그때 고친 카메라 자세의 위'(카메라 좌표, Rᵀ·ẑ): 키 = 보관 순번
/// 실시간 위치 바로 내기(스트림): 본 스레드가 정한 받은 좌표 → 화면 좌표(수평 회전 · 바닥 높이 원점). 정해지기 전(첫 장면)과 TUM · 카메라 입력은 본 스레드가 씀
static POSE_FIX: std::sync::Mutex<Option<(M3, f64)>> = std::sync::Mutex::new(None);
/// 받는 스레드가 마지막으로 낸 위치(놓친 장면 · 맡아 둔 장면은 그 자리에 놓침 표시로)
static POSE_LAST: std::sync::Mutex<Option<(serde_json::Value, [f64; 3])>> = std::sync::Mutex::new(None);
/// 마지막으로 낸 pose.json(경로, 값): 관절 블록이 팔만 바꿔 다시 낸다
static POSE_OUT: std::sync::Mutex<Option<(PathBuf, serde_json::Value)>> = std::sync::Mutex::new(None);
/// 이 실행에서 관절 블록(MMJ1)을 받음: 팔은 관절 블록으로만 그림(장면 머리의 관절값은 사진 시각 것이라 늦음)
static ARM_BLOCKS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// 팔 받침이 모델 자리보다 위로 간 만큼(m, `--arm-z`: 팔 보정의 base_z_m). 카메라 자세에는 이미 들어 있고 뷰어의 팔 그림에만 더한다
fn arm_z() -> f64 {
    static Z: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *Z.get_or_init(|| {
        let a: Vec<String> = std::env::args().collect();
        a.iter().position(|x| x == "--arm-z").and_then(|i| a.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(0.0)
    })
}

/// 지도를 지운 때(지운 적 없으면 −∞): 그보다 앞서 읽은 지도에서 센 물리의 움직임은 버린다. 팔 쪽은 지운 것을 모르고 옛 번호 · 옛 변환을 계속 싣는다
static BASE_FROM: std::sync::Mutex<f64> = std::sync::Mutex::new(f64::NEG_INFINITY);
/// 물리가 움직이는 물체들의 지금 자세(pose.json 의 "oposes", 움직인 것이 없으면 Some(None)): 관절값 q 의 시각 t 에 moved. block: 관절 블록인가.
/// None = 이 입력은 뷰어 자세를 맡지 않음
fn fast_rides(block: bool, t: f64, q: &[f32], moved: &[slam::stream::Moved], fix: &M3, z0v: f64) -> Option<Option<serde_json::Value>> {
    let mut f = ride::FAST.lock().unwrap();
    if !f.takes(block, moved) {
        return None;
    }
    let hold = HOLD_SEEN.lock().unwrap().back().copied();
    let held = hold.filter(|h| h.open).map(|h| HELD_VIEW.lock().unwrap().unwrap_or(h.want));
    let link = link::gripper(q).map(|(r, p)| (mm(fix, &r), sub(&mv(fix, &add(&p, &[0.0, 0.0, arm_z()])), &[0.0, 0.0, z0v])));
    let list = f.step(t, moved, *BASE_FROM.lock().unwrap(), fix, z0v, link.as_ref(), held, hold.map_or(f64::NEG_INFINITY, |h| h.t0));
    if !moved.is_empty() || !list.is_empty() { eprintln!("DBG {block} {t:.3} held {held:?} hold {:?} mv {:?} out {:?}", hold.map(|h| (h.n, h.t0, h.open)), moved.iter().map(|m| (m.id, m.base_t, m.still, m.t, m.r)).collect::<Vec<_>>(), list.iter().map(|q| (q.id, q.flags, q.pose.1, match link.as_ref().filter(|_| q.flags & 1 == 1) { Some(l) => add(&mv(&l.0, &q.pose.1), &l.1), None => q.pose.1 })).collect::<Vec<_>>()); }
    Some((!list.is_empty()).then(|| list.iter().map(|q| json!({"id": q.id, "frame": q.frame, "flags": q.flags, "t": q.t, "R": q.pose.0, "p": q.pose.1})).collect()))
}

/// 관절 블록: 마지막 pose.json 에 팔(관절값 · 시각)만 바꿔 바로 냄(장면 · 깊이를 기다리지 않음). 첫 장면 전(받침 자세를 모름)은 버림.
/// 물리가 움직인 물체도 실려 오면 같은 시각의 자세로 함께
pub fn early_arm(t: f64, q: &[f32], moved: &[slam::stream::Moved]) {
    ARM_BLOCKS.store(true, std::sync::atomic::Ordering::Relaxed);
    let Some((fix, z0v)) = *POSE_FIX.lock().unwrap() else { return };
    let rides = fast_rides(true, t, q, if OTHER_MAP.load(std::sync::atomic::Ordering::Relaxed) { &[] } else { moved }, &fix, z0v);
    let mut po = POSE_OUT.lock().unwrap();
    let Some((pp, j)) = po.as_mut() else { return };
    match rides {
        Some(Some(q)) => j["oposes"] = q,
        Some(None) => drop(j.as_object_mut().map(|j| j.remove("oposes"))),
        None => {}
    }
    j["arm"] = json!({"q": q, "R": fix, "pos": [0.0, 0.0, arm_z() - z0v], "t": t});
    out::write_direct(pp, out::json_bytes(j));
}

/// 받은 장면의 카메라 위치를 pose.json 으로 바로(분할 · 점 지도 · 물체 일을 기다리지 않음, 기록 스레드 줄도 거치지 않음).
/// 본 스레드가 쓰던 값과 같은 식: 위치 = 수평 회전 · 받은 위치 − 바닥 높이 원점, 방향 = 수평 회전 · 받은 회전
/// 뷰어 카메라 카드를 거는 최소 간격(초): 15 Hz 장면을 빠짐없이(장면 간격 66 ms 보다 짧게)
const CAM_EVERY: f64 = 0.05;
/// 실시간 층 · 카메라 카드 폭(정수 배로 줄임: 640 → 320)
const LIVE_W: usize = 320;

/// 컬러(RGB) w×h 를 2×2 평균으로 절반 크기 JPEG(품질 70)로
fn cam_jpg(rgb: &[u8], w: usize, h: usize, f: usize) -> Vec<u8> {
    let (w2, h2) = (w / f, h / f);
    let mut px = vec![0u8; w2 * h2 * 3];
    let n = (f * f) as u32;
    for y in 0..h2 {
        for x in 0..w2 {
            for c in 0..3 {
                let mut s = n / 2;
                for yy in y * f..y * f + f {
                    for xx in x * f..x * f + f {
                        s += rgb[(yy * w + xx) * 3 + c] as u32;
                    }
                }
                px[(y * w2 + x) * 3 + c] = (s / n) as u8;
            }
        }
    }
    let mut b = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut b, 70).encode(&px, w2 as u32, h2 as u32, image::ExtendedColorType::Rgb8).unwrap();
    b
}

/// 뷰어 위쪽에 보이는 처리 속도: 최근 SEG_WINDOW_S 초 안에 분할이 끝난 때들(밀려서 버린 장면은 끝나지 않으니 세지 않음)
static SEG_DONE: std::sync::Mutex<std::collections::VecDeque<Instant>> = std::sync::Mutex::new(std::collections::VecDeque::new());
/// 분할 속도를 재는 창(초): 장면당 2 초 안팎인 PC 에서 1 초 창이면 0 과 1 사이를 오간다
const SEG_WINDOW_S: f64 = 10.0;
/// 1 초마다 다시 잰 (잰 때, 장면 수, 장면/초)
static RATE: std::sync::Mutex<Option<(Instant, u64, f64)>> = std::sync::Mutex::new(None);
static N_CAM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// 분할이 끝난 때들 → 최근 창 안 분할/초(창보다 오래된 것은 지움)
fn seg_rate(done: &mut std::collections::VecDeque<Instant>, now: Instant) -> f64 {
    while done.front().is_some_and(|t| now.duration_since(*t).as_secs_f64() > SEG_WINDOW_S) {
        done.pop_front();
    }
    done.len() as f64 / SEG_WINDOW_S
}

/// 받은 장면 하나를 세고 지금 처리 속도(받은 장면/초, 분할이 끝난 장면/초)
fn rate_tick() -> (f64, f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let nc = N_CAM.fetch_add(1, Relaxed) + 1;
    let mut r = RATE.lock().unwrap();
    let now = Instant::now();
    let (t0, c0, rc) = r.get_or_insert((now, nc, 0.0));
    let dt = now.duration_since(*t0).as_secs_f64();
    if dt >= 1.0 {
        *rc = (nc - *c0) as f64 / dt;
        (*t0, *c0) = (now, nc);
    }
    (*rc, seg_rate(&mut SEG_DONE.lock().unwrap(), now))
}

/// 뷰어가 옮겨 그릴 쥔 물체(기억 id): 본 스레드가 쥘 때 정하고 놓을 때 비움, 받는 스레드(early_pose)가 장면마다 지금 자세와 함께 냄
static HELD_VIEW: std::sync::Mutex<Option<u32>> = std::sync::Mutex::new(None);

/// 집게가 쥔 물체: 기억 id, 쥔 순간과 지금의 물체 틀 자세(세계)
struct Carry {
    id: u32,
    /// 받은 장면에서 센 쥠 번호([`HoldSeen::n`], 0 = 모름): 놓을 때 같은 쥠의 마지막 자세를 씀
    n: u64,
    /// 옮기라고 받은 물체(GRASP_ANY = 모름): 기억을 다시 쌓은 뒤 다시 쥘 때
    want: u32,
    o0: (M3, V3),
    now: (M3, V3),
    /// 쥔 자리 GRAB_M 안에 있던 다른 물체: 쥔 뒤 그 자리가 빈 것으로 보이면(사라짐) 같은 물건의 나머지라 쥔 물체에 합친다
    parts: Vec<u32>,
}

/// 쥐었지만 그 자리 물체가 아직 기억에 없음: 분할은 몇 초 늦게 들어오므로 쥔 첫 자리와 마지막 자리를 들고 기다렸다가,
/// 물체가 들어오면(놓은 뒤 LATE_FRAMES 장면까지) 첫 자리에서 찾아 마지막 자리로 옮긴다
struct Unmatched {
    want: u32,
    /// 받은 장면에서 센 쥠 번호([`HoldSeen::n`], 0 = 모름)
    n: u64,
    o0: (M3, V3),
    now: (M3, V3),
    left: u32,
    /// 쥔 첫 장면의 집게 링크(세계)
    link: Option<(M3, V3)>,
}
/// 놓은 뒤 늦게 들어오는 물체를 기다리는 장면 수(15 fps 에서 10 초: 분할 지연 2–5 초의 두 배)
const LATE_FRAMES: u32 = 150;

/// 녹화 파일을 다시 붓는 중: 거기 적힌 물체 번호는 찍을 때 켜져 있던 지도의 것이라 쓰지 않는다(`--same-map` 이면 --out 의 기억이 그 지도다)
static OTHER_MAP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// 스트림이 GRASP_MEM_ID 를 켰을 때만 쥔 물체 번호를 기억 id 로 씀: 아니면 GRASP_ANY(집게 끝에서 가장 가까운 물체)
fn mem_grasp(g: slam::stream::Grasp, flags: u32) -> slam::stream::Grasp {
    if flags & slam::stream::GRASP_MEM_ID != 0 && !OTHER_MAP.load(std::sync::atomic::Ordering::Relaxed) { g } else { slam::stream::Grasp { id: slam::stream::GRASP_ANY, ..g } }
}

/// 옮기라고 받은 물체(기억 id)를 쥔 것으로 볼 집게 끝 → 그 물체 상자 거리 상한(m). 넘으면 집게 끝 둘레에서 고름(grab)
const GRAB_WANT_M: f64 = 0.10;

/// 쥔 물체 정하기: want(옮기라고 받은 기억 id, GRASP_ANY = 모름)가 책상 위에 있고 집게 끝 c 에서 GRAB_WANT_M 안이면 그 물체, 아니면 [`grab`]
fn grab_for(mem: &mut Memory, c: &V3, want: u32) -> Option<(u32, Vec<u32>)> {
    let want = mem.survivor(want);
    if want != slam::stream::GRASP_ANY {
        match mem.objs.iter().find(|o| o.id == want) {
            Some(o) if !o.off_desk() && o.carry.is_none() => {
                let d: f64 = (0..3).map(|k| ((c[k] - o.pos[k]).abs() - o.extent[k] / 2.0).max(0.0).powi(2)).sum::<f64>().sqrt();
                if d <= GRAB_WANT_M {
                    return Some((want, vec![]));
                }
                common::info!("쥠: 옮기라고 받은 O{want} 가 집게 끝에서 {:.0} mm(한도 {:.0} mm): 집게 끝 둘레에서 고름", d * 1e3, GRAB_WANT_M * 1e3);
            }
            _ => common::info!("쥠: 옮기라고 받은 O{want} 가 책상 위 기억에 없음: 집게 끝 둘레에서 고름"),
        }
    }
    grab(mem, c)
}

/// 쥔 자리에서 쥔 물체로 볼 기억 물체까지의 거리 상한(m, 물체 틀 원점 → 물체 상자)
const GRAB_M: f64 = 0.05;
/// 쥘 수 있는 물체의 가로 짧은 변 한도(m): SO-101 집게 패드가 가장 크게 벌어진 틈(약 68 mm) + 기억 상자 번짐
const GRAB_MAX_W: f64 = 0.09;
/// 쥔 자리가 이만큼(m) 안으로 상자 안에 든 물체는 모두 쥔 물건의 조각(한 물건이 둘로 나뉘어 기억된 것)
const GRAB_IN: f64 = 0.005;
/// 쥔 자리(집게 끝)에서 위로 패드가 물건을 덮는 높이(m)
const GRAB_PAD: f64 = 0.015;
/// 쥔 물건의 전체와 조각이 이만큼 닮으면 함께 듦: 실물 흰 테이프의 전체–조각 0.77 · 0.78, 둘레의 다른 물체 0.51–0.64(재생 두 번)
const GRAB_COS: f32 = 0.7;
/// 쥔 물체 둘레 여유(m): 점 지도에서 떼어 낼 상자 · 넣지 않을 화소
const HOLD_MARGIN: f64 = 0.01;

/// 물체 틀 → 세계: 카메라(OpenCV → 세계) × 쥔 자리(물체 틀 → 카메라)
fn grasp_pose(r: &M3, p: &V3, g: &slam::stream::Grasp) -> (M3, V3) {
    let t = g.t.map(|v| v as f64);
    let gr: M3 = [[t[0], t[1], t[2]], [t[4], t[5], t[6]], [t[8], t[9], t[10]]];
    (mm(r, &gr), add(p, &mv(r, &[t[3], t[7], t[11]])))
}

/// 이 장면의 집게 틀 자세(쥐고 있으면, 받은 좌표)
fn grip_pose(sf: &stream::StreamFrame) -> Option<(M3, V3)> {
    sf.grasp.as_ref().filter(|_| !sf.lost()).map(|g| grasp_pose(&sf.r, &sf.p, g))
}

/// 물체의 점이 쥔 자리에서 이 안에(가로, m) 있어야 상자 안에 든 것으로 침
const GRAB_NEAR: f64 = 0.02;

/// 위에서 본 가장 좁은 폭(m, 5–95 % 점): 비스듬히 놓인 긴 물체의 상자는 두 변이 다 길다(실물 16 cm 튜브가 45° 로 놓이자 못 쥐는 것으로 봐 곁의 조각을 듦)
fn width(o: &maps::Obj) -> f64 {
    let p: Vec<[f64; 2]> = o.cells.values().filter(|v| v.n > 0).map(|v| [0, 1].map(|k| v.sum[k] as f64 / v.n as f64)).collect();
    if p.is_empty() {
        return o.extent[0].min(o.extent[1]);
    }
    (0..12).map(|i| {
        let (s, k) = (i as f64 * std::f64::consts::PI / 12.0).sin_cos();
        let mut x: Vec<f64> = p.iter().map(|q| k * q[0] + s * q[1]).collect();
        let n = x.len() - 1;
        let hi = *x.select_nth_unstable_by(n * 95 / 100, f64::total_cmp).1;
        hi - *x.select_nth_unstable_by(n * 5 / 100, f64::total_cmp).1
    }).fold(o.extent[0].min(o.extent[1]), f64::min)
}

/// 쥔 자리 c 둘레의 기억 물체(사라지지 않은 것, 상자까지 GRAB_M 안)를 쥔다. 시뮬 머리의 물체 번호는 장면 차례라 기억 id 와 달라 자리로 짝짓는다.
/// 한 물건이 여러 물체(몸통 · 손잡이 조각 등)로 기억돼 있을 수 있다: 쥔 자리가 상자 안(GRAB_IN)에 든 물체는 모두 같은 물건이라
/// 관측이 가장 많은 것에 합쳐 그것을 쥔다(이름은 합친 투표로). 그런 물체가 없으면 가장 가까운 것.
/// 나머지 후보는 (쥔 물체 id, 후보)로 돌려주어 쥔 뒤 그 자리가 비면 합친다([`Carry::parts`])
fn grab(mem: &mut Memory, c: &V3) -> Option<(u32, Vec<u32>)> {
    let mut near: Vec<(f64, u32, u32)> = mem
        .objs
        .iter()
        // 집게가 쥘 수 있는 것만: 가로 짧은 변이 GRAB_MAX_W 를 넘는 물체(책상 위 더미가 한 물체로 묶인 것 등)는 쥔 물체가 될 수 없다
        .filter(|o| !o.off_desk() && o.carry.is_none() && width(o) <= GRAB_MAX_W)
        // 윗면이 쥔 높이보다 낮은 것(밑 · 옆에 깔린 종이)은 집게 사이에 있을 수 없다
        .filter(|o| o.pos[2] + o.extent[2] / 2.0 >= c[2] - HOLD_MARGIN)
        .map(|o| {
            let d: f64 = (0..3).map(|k| ((c[k] - o.pos[k]).abs() - o.extent[k] / 2.0).max(0.0).powi(2)).sum::<f64>().sqrt();
            // 비스듬히 놓인 긴 물체의 상자는 거의 빈 곳이다: 상자 안이어도 물체의 점이 GRAB_NEAR 안에 없으면 그만큼 먼 것
            let near = o.cells.values().filter(|v| v.n > 0).map(|v| (v.sum[0] as f64 / v.n as f64 - c[0]).hypot(v.sum[1] as f64 / v.n as f64 - c[1])).fold(f64::MAX, f64::min);
            (if near < f64::MAX && d <= GRAB_M { d.max((near - GRAB_NEAR).min(GRAB_M)) } else { d }, o.id, o.n_obs)
        })
        // 쥔 자리를 품은 물체는 한 번만 봤어도, 곁의 물체는 세 번 넘게 본 것만
        .filter(|x| x.0 <= if x.2 > 2 { GRAB_M } else { GRAB_IN })
        .collect();
    near.sort_by(|a, b| a.0.total_cmp(&b.0).then(b.2.cmp(&a.2)));
    // 쥔 자리를 품은 것(없으면 가장 가까운 것) + 그것과 닮았고(GRAB_COS) 한쪽 가운데가 다른 쪽 상자 안인 것: 한 물건을 전체와 조각으로 따로 기억한 것.
    // 상자는 5–95 % 점이라 얇은 테두리를 물면 전체의 상자는 몇 mm 빗나가고 조각의 상자만 쥔 자리를 품는다
    let mut same: Vec<u32> = near.iter().filter(|x| x.0 <= GRAB_IN).map(|x| x.1).collect();
    let of = |id: u32| mem.objs.iter().find(|o| o.id == id);
    if same.is_empty() {
        // 가장 가까운 것: 패드 높이만큼 솟지 못한 물체는 모자란 만큼 먼 것으로 침(곁에 깔린 공책 < 물린 테이프)
        let short = |id: u32| of(id).map_or(0.0, |o| (c[2] + GRAB_PAD - o.pos[2] - o.extent[2] / 2.0).max(0.0));
        same.extend(near.iter().min_by(|a, b| (a.0 + short(a.1)).total_cmp(&(b.0 + short(b.1)))).map(|x| x.1));
    }
    let holds = |a: &maps::Obj, b: &maps::Obj| (0..3).all(|k| (a.pos[k] - b.pos[k]).abs() <= a.extent[k] / 2.0 + HOLD_MARGIN);
    // 아직 몇 번 못 본 조각(SHOW_OBS 미만)은 생김새도 못 믿는다: 그 가운데를 품은, 더 많이 본 물체 중 가장 가까운 것이 쥔 물건이다
    if same.iter().all(|&s| of(s).is_some_and(|o| o.n_obs < SHOW_OBS)) {
        let whole = near.iter().map(|x| x.1).find(|&id| same.iter().any(|&s| of(id).zip(of(s)).is_some_and(|(a, b)| a.n_obs > b.n_obs && holds(a, b))));
        same.extend(whole);
    }
    // 쥔 자리를 함께 품었어도 닮지 않은 것(펜 밑의 종이 0.51)은 지금 합치지 않는다: 정말 한 물건이면 든 뒤 그 자리가 비어 합쳐진다([`Carry::parts`])
    if let Some(main) = same.iter().copied().max_by_key(|&id| (of(id).map_or(0, |o| o.n_obs), std::cmp::Reverse(id))) {
        same.retain(|&id| id == main || of(main).zip(of(id)).and_then(|(a, b)| maps::look_cos(a, b)).is_none_or(|c| c >= GRAB_COS));
    }
    let more: Vec<u32> = near
        .iter()
        .map(|x| x.1)
        .filter(|id| !same.contains(id))
        .filter(|&id| same.iter().any(|&s| of(s).zip(of(id)).is_some_and(|(a, b)| (holds(a, b) || holds(b, a)) && maps::look_cos(a, b).is_some_and(|c| c >= GRAB_COS))))
        .collect();
    same.extend(more);
    let list: Vec<String> = near.iter().map(|x| format!("O{} {:.0} mm {} 회 생김새 {:.2}", x.1, x.0 * 1e3, x.2, same.first().and_then(|&s| of(s)).zip(of(x.1)).and_then(|(a, b)| maps::look_cos(a, b)).unwrap_or(0.0))).collect();
    let inside: Vec<(u32, u32)> = near.iter().filter(|x| same.contains(&x.1)).map(|x| (x.1, x.2)).collect();
    if !list.is_empty() {
        common::info!("쥠 후보: {} → 같은 물건 {same:?}", list.join(" · "));
    }
    let keep = match inside.iter().max_by_key(|x| x.1) {
        Some(&(id, _)) => {
            for &(other, _) in inside.iter().filter(|x| x.0 != id) {
                if mem.join(id, other) {
                    common::info!("쥠: 물체 O{other} 도 쥔 자리를 품어 같은 물건으로 O{id} 에 합침");
                }
            }
            id
        }
        None => near.first()?.1,
    };
    let parts = near.iter().map(|x| x.1).filter(|&id| id != keep && !inside.iter().any(|x| x.0 == id)).collect();
    Some((keep, parts))
}

/// 물체 밑의 장면 점(이름 없는 책 · 상자 윗면까지)을 점 지도에서 꺼내는 길과 책상 높이
struct Under<'a> {
    pts: Option<&'a mut PtsWorker>,
    floor: f64,
}
impl Under<'_> {
    fn points(&mut self, mem: &Memory, id: u32) -> Vec<V3> {
        let (Some(pw), Some(o)) = (self.pts.as_mut(), mem.objs.iter().find(|o| o.id == id)) else { return vec![] };
        let zone = [([0, 1, 2].map(|k| o.pos[k] - o.extent[k] / 2.0 - 0.03), [0, 1, 2].map(|k| o.pos[k] + o.extent[k] / 2.0 + 0.03))];
        let zone = [([zone[0].0[0], zone[0].0[1], -1.0], zone[0].1)];
        pw.lane.with(|s| s.chunks.points_in(Some(&zone)).into_iter().map(|p| p.0).filter(|p| (0..2).all(|k| p[k] >= zone[0].0[k] && p[k] <= zone[0].1[k])).collect())
    }
}

/// 쥔 첫 자리의 물체를 쥐어 지금 자리로 옮긴다: (쥔 물체 id, 나머지 후보). 그 자리에 물체가 없으면 None
fn take_up(mem: &mut Memory, w: &Unmatched, under: &mut Under, rides: &[ride::Ride]) -> Option<(u32, Vec<u32>)> {
    let (id, parts) = mem.with_riders(|m| grab_for(m, &w.o0.1, w.want))?;
    let start = mem.objs.iter().find(|o| o.id == id)?.pose;
    // 닫는 턱이 앉힌 자리에서 듦: 그 몫을 빼놓으면 놓은 자리와 방향이 그만큼 어긋난다(물리가 이미 움직인 물체는 물리가 앉힌다)
    match w.link.as_ref().filter(|_| !rides.iter().any(|r| r.id == id && r.open && !r.still)).map(|l| mem.seat(id, l)) {
        Some(Some((deg, by))) => common::info!("쥠: 턱이 물체 O{id} 를 앉힘 {deg:.0}° · {:.0} mm", by * 1e3),
        Some(None) => common::info!("쥠: 물체 O{id} 의 점이 턱 사이에 없어 그 자리에서 듦"),
        None => {} // 관절값이 없는 입력
    }
    mem.hold(id, w.o0);
    if let Some(g) = mem.objs.iter_mut().find(|o| o.id == id).and_then(|o| o.carry0.as_mut()) {
        g.start = start;
    }
    let pts = under.points(mem, id);
    mem.stood(id, &pts, under.floor);
    let i = mem.objs.iter().position(|o| o.id == id)?;
    // 집게가 문 것은 확실히 있는 물체: 몇 번 못 봤어도 바로 화면에 내어 손과 함께 그린다(안 그러면 놓고 나서야 새 물체처럼 뜸)
    mem.objs[i].n_obs = mem.objs[i].n_obs.max(SHOW_OBS);
    mem.carry_to(id, w.now);
    Some((id, parts))
}

/// 몸을 가진 물체(고운 점 지도에서 화면에 낸 것)의 몸 재료
fn body_parts(a: &Args, mem: &Memory) -> Vec<owned::Part> {
    if a.scene_vox > FINE_VOX {
        return vec![];
    }
    mem.objs.iter().filter(|o| !o.off_desk() && o.n_obs >= SHOW_OBS).map(|o| owned::Part {
        id: o.id,
        shape: o.body.as_ref().map_or(o.shape.as_ref(), |b| b.shape.as_ref()).filter(|s| s.filled).map(|s| s.pts.clone()),
        shape_ver: o.shape_stamp,
        cells: o.body.as_ref().map_or(&o.cells, |b| &b.cells).clone(),
        ctr: o.ctr,
        size: o.size,
    }).collect()
}

/// 이보다 고운 점 지도(m)는 가까이서 보는 책상: 센서 깊이면 빈 곳 문턱을 좁게(chunks::CARVE_FINE)
const FINE_VOX: f64 = 0.005;

/// 받은 장면마다(분할 · 지도가 건너뛰는 장면도) 본 쥔 물체 틀 자세(세계): 쥠 번호와 처음 · 마지막 자세. 처리하는 장면은 0.5 장/초라
/// 빠른 옮김(실물 2 초)은 쥔 장면과 놓은 장면 사이에 끝난다: 쥔 장면 자세만 알면 놓은 물체가 옛 자리에 그대로였다
#[derive(Clone, Copy)]
struct HoldSeen {
    n: u64,
    /// 시작한 · 마지막으로 본 장면 시각
    t0: f64,
    t1: f64,
    open: bool,
    /// 옮기라고 받은 물체(GRASP_ANY = 모름)
    want: u32,
    first: (M3, V3),
    last: (M3, V3),
    /// 쥔 첫 · 마지막 장면의 집게 링크 자세(세계)
    link: Option<((M3, V3), (M3, V3))>,
}
/// 최근 쥠들(시작한 차례). 처리 루프는 제 장면 시각까지 시작한 쥠만 본다([`holds_at`]): 받는 쪽이 앞서 가 있어도(재생) 뒤 쥠과 섞이지 않게
static HOLD_SEEN: std::sync::Mutex<std::collections::VecDeque<HoldSeen>> = std::sync::Mutex::new(std::collections::VecDeque::new());
const HOLDS: usize = 64;
/// 시각 t 까지 시작한 쥠 가운데 번호 from 부터(차례대로)
fn holds_at(t: f64, from: u64, fix: &M3, z0v: f64) -> Vec<HoldSeen> {
    HOLD_SEEN.lock().unwrap().iter().filter(|h| h.t0 <= t && h.n >= from).map(|h| h.fixed(fix, z0v)).collect()
}
impl HoldSeen {
    /// 받은 좌표 → 처리 루프 좌표(수평 맞춤 회전, 바닥 높이)
    fn fixed(&self, fix: &M3, z0v: f64) -> HoldSeen {
        let to = |q: &(M3, V3)| (mm(fix, &q.0), sub(&mv(fix, &q.1), &[0.0, 0.0, z0v]));
        HoldSeen { first: to(&self.first), last: to(&self.last), link: self.link.map(|(a, b)| (to(&a), to(&b))), ..*self }
    }
}
/// 화면에 낸 물체의 자세와 틀 번호(처리한 장면마다)
type Shown = HashMap<u32, ((M3, V3), u32)>;
static SHOWN: std::sync::Mutex<Option<std::sync::Arc<Shown>>> = std::sync::Mutex::new(None);
/// 뷰어에 바로 보내는 물체 자세 하나: 쥐는 순간 집게 링크에 대한 자세(flags 1), 놓는 순간 세계 자세(0)
#[derive(Clone, Copy)]
struct Quick {
    n: u64,
    id: u32,
    frame: u32,
    flags: u32,
    t: f64,
    pose: (M3, V3),
}
static QUICK: std::sync::Mutex<Option<Quick>> = std::sync::Mutex::new(None);

/// 쥠이 실린 장면을 받자마자(분할 · 처리를 기다리지 않고) 쥔 물체의 자세를 정한다. id: 처리한 쥠의 물체, 없으면 장면에 실려 온 기억 번호.
/// 쥔 물체는 쥔 첫 장면까지 제자리에 있었으니 상대 자세 = 그 장면의 링크⁻¹ × 기억의 자세
fn quick_pose(h: &HoldSeen, shown: &Shown, id: Option<u32>, t: f64, last: Option<Quick>) -> Option<Quick> {
    let (first, now) = h.link?;
    let back = |l: &(M3, V3), p: &(M3, V3)| (mm(&transpose(&l.0), &p.0), mv(&transpose(&l.0), &sub(&p.1, &l.1)));
    if h.open {
        let id = id?;
        if last.is_some_and(|q| q.n == h.n && q.id == id) {
            return last;
        }
        let (pose, frame) = shown.get(&id)?;
        return Some(Quick { n: h.n, id, frame: *frame, flags: 1, t, pose: back(&first, pose) });
    }
    let q = last.filter(|q| q.n == h.n)?;
    if q.flags == 0 {
        return Some(q);
    }
    Some(Quick { flags: 0, t, pose: (mm(&now.0, &q.pose.0), add(&mv(&now.0, &q.pose.1), &now.1)), ..q })
}

/// 지난 처리 장면 뒤로 빈 집게 끝이 지난 자리(세계). 처리하지 않는 장면의 것도 모은다
static TIPS: std::sync::Mutex<Vec<V3>> = std::sync::Mutex::new(vec![]);

/// 받은 장면 하나의 집게 끝(gripperframe, 집게 링크 틀)을 [`TIPS`] 에
fn track_tip(sf: &stream::StreamFrame) {
    const TIP: V3 = [-0.0079, -0.0002, -0.0981];
    if sf.grasp.is_none() && !sf.lost()
        && let Some((r, p)) = link::gripper(&sf.joints)
    {
        let mut t = TIPS.lock().unwrap();
        // 멈춰 있는 팔의 같은 자리는 한 번만
        let q = add(&add(&mv(&r, &TIP), &p), &[0.0, 0.0, arm_z()]);
        if t.last().is_none_or(|l| norm(&sub(l, &q)) > 0.002) && t.len() < 10_000 {
            t.push(q);
        }
    }
}

/// 쥠이 실리기 전의 받은 장면들(시각, 집게 각, 카메라 자세, 집게 링크): 실물의 쥠 신호는 문 지 0.2 초쯤 뒤에 오고 그 사이 팔은 이미 든다
type Before = (f64, f32, (M3, V3), Option<(M3, V3)>);
static BEFORE: std::sync::Mutex<std::collections::VecDeque<Before>> = std::sync::Mutex::new(std::collections::VecDeque::new());
/// 되돌아볼 시간(초) · 문 뒤 집게 각이 머무는 폭(rad, 7 틱)
const BITE_S: f64 = 1.5;
const BITE_NEAR: f32 = 0.0107;

/// 받은 장면 하나의 쥔 물체(없으면 그 쥠을 닫음)를 [`HOLD_SEEN`] 에, 받은 좌표 그대로
fn track_hold(sf: &stream::StreamFrame) {
    let mut h = HOLD_SEEN.lock().unwrap();
    let mut before = BEFORE.lock().unwrap();
    if sf.grasp.is_none() && !sf.lost()
        && let Some(&jaw) = sf.joints.get(5)
    {
        before.push_back((sf.t, jaw, (sf.r, sf.p), link::gripper(&sf.joints).map(|(r, p)| (r, add(&p, &[0.0, 0.0, arm_z()])))));
        // 시각이 거꾸로 가면(이어 부은 스트림) 앞 것은 버림
        while before.front().is_some_and(|b| !(0.0..=BITE_S).contains(&(sf.t - b.0))) {
            before.pop_front();
        }
    }
    match &sf.grasp {
        Some(g) if !sf.lost() => {
            let gp = grasp_pose(&sf.r, &sf.p, g);
            // 페이지가 그리는 팔과 같은 받침 높이에서
            let link = link::gripper(&sf.joints).map(|(r, p)| (r, add(&p, &[0.0, 0.0, arm_z()])));
            match h.back_mut() {
                Some(t) if t.open => {
                    (t.last, t.t1) = (gp, sf.t);
                    t.link = t.link.zip(link).map(|(a, b)| (a.0, b));
                }
                _ => {
                    let n = h.back().map_or(0, |t| t.n) + 1;
                    // 물체는 턱이 문 순간까지 제자리에 있었다: 쥠의 첫 자세는 그 장면의 것(시뮬의 쥠은 물리가 낸 자세라 그대로)
                    let real = g.id == slam::stream::GRASP_ANY || sf.flags & slam::stream::GRASP_MEM_ID != 0;
                    let bite = sf.joints.get(5).filter(|_| real).and_then(|q| before.iter().rev().take_while(|b| (b.1 - q).abs() <= BITE_NEAR && sf.t - b.0 <= BITE_S).last());
                    let (first, link0) = bite.map_or((gp, link), |b| (grasp_pose(&b.2.0, &b.2.1, g), b.3));
                    if norm(&sub(&first.1, &gp.1)) > 0.005 {
                        common::info!("쥠: 문 뒤 알기까지 집게가 {:.0} mm 움직임, 문 자리부터 셈", norm(&sub(&first.1, &gp.1)) * 1e3);
                    }
                    before.clear();
                    if h.len() == HOLDS {
                        h.pop_front();
                    }
                    h.push_back(HoldSeen { n, t0: sf.t, t1: sf.t, open: true, want: mem_grasp(*g, sf.flags).id, first, last: gp, link: link0.zip(link) });
                }
            }
        }
        None => {
            if let Some(t) = h.back_mut() {
                t.open = false;
            }
        }
        _ => {}
    }
}

/// 쥔 물체 한 장면: 쥐기 시작(기억 물체와 짝짓고 held, 점 지도에서 그 자리 점을 떼어 냄) · 쥔 동안 물체를 집게와 함께 옮김 · 놓음(그 자리에 다시 놓인 물체로).
/// 쥔 물체 상자 안 화소는 깊이에서 지워 지도 · 물체에 넣지 않는다. r, pwc: 이 장면 카메라 → 세계. 답: 이 장면에 놓았는가
#[allow(clippy::too_many_arguments)]
fn hold_frame(carry: &mut Option<Carry>, grip: &mut Option<Unmatched>, done: &mut u64, grasp: Option<&slam::stream::Grasp>, seen: Option<HoldSeen>, r: &M3, pwc: &V3, mem: &mut Memory, depth: &mut Depth, k: [f64; 4], w: usize, under: &mut Under, rides: &[ride::Ride]) -> bool {
    let mut put = false;
    match (grasp, carry.as_mut()) {
        (Some(g), None) => {
            let now = grasp_pose(r, pwc, g);
            // 쥔 첫 자세: 받은 장면에서 이 쥠을 처음 본 자세(처리한 첫 장면은 이미 옮기는 중일 수 있음). 받는 쪽이 처리보다 앞서므로
            // 가장 최근 쥠이 이 쥠(이미 놓아 닫혔어도)
            let (n, o0) = seen.map_or((0, now), |s| (s.n, s.first));
            let link = seen.and_then(|s| s.link).map(|l| l.0);
            *done = n.max(*done);
            // 다시 쥠(놓고 기다리던 것이 있었음)이면 새 첫 자리부터
            let w = match grip.take() {
                Some(w) if w.left == LATE_FRAMES => Unmatched { now, want: g.id, n, link, ..w },
                _ => Unmatched { want: g.id, n, o0, now, left: LATE_FRAMES, link },
            };
            let Some((id, parts)) = take_up(mem, &w, under, rides) else {
                *grip = Some(w);
                return false;
            };
            common::info!("쥠: 물체 O{id} (장면 물체 {}) 를 집게와 함께 옮김", g.id as i64);
            *carry = Some(Carry { id, n: w.n, want: w.want, o0: w.o0, now, parts });
            *HELD_VIEW.lock().unwrap() = Some(id);
        }
        (Some(g), Some(c)) => {
            c.now = grasp_pose(r, pwc, g);
            if !ride::drives(rides, c.id, seen.map_or(f64::INFINITY, |s| s.t0), None) {
                mem.carry_to(c.id, c.now);
            }
            // 쥔 뒤 자리가 빈 후보 = 집게와 함께 들린 같은 물건의 나머지: 옛 자리 점을 떼고 쥔 물체에 합침
            c.parts.retain(|&p| mem.objs.iter().any(|o| o.id == p));
            let gone: Vec<u32> = c.parts.iter().copied().filter(|&p| mem.objs.iter().any(|o| o.id == p && o.off_desk())).collect();
            for p in gone {
                if mem.join_held(c.id, p) {
                    common::info!("쥠: 물체 O{p} 자리가 비어 쥔 물체 O{} 에 합침", c.id);
                }
                c.parts.retain(|&q| q != p);
            }
        }
        (None, Some(c)) => {
            // 물리가 맡은 물체는 멈춰 설 때까지 물리를 따라간다([`ride::Riders`])
            if ride::drives(rides, c.id, seen.map_or(f64::INFINITY, |s| s.t0), seen.map(|s| s.t1)) {
                common::info!("놓음: 물체 O{} 를 물리가 이어서 옮김", c.id);
                *carry = None;
                *HELD_VIEW.lock().unwrap() = None;
                return false;
            }
            // 놓기 전 마지막 자세: 처리한 장면 사이에 옮겨졌으면 받은 장면에서 본 이 쥠의 마지막 자세로 옮김
            if let Some(s) = seen.filter(|s| s.n != 0 && s.n == c.n) {
                c.now = s.last;
                mem.carry_to(c.id, c.now);
            }
            let pts = under.points(mem, c.id);
            mem.release_on(c.id, &pts, under.floor);
            put = true;
            common::info!("놓음: 물체 O{} 를 지금 자리에 다시 놓음", c.id);
            *carry = None;
            *HELD_VIEW.lock().unwrap() = None;
        }
        (None, None) => {
            // 처리한 장면 사이에 시작하고 끝난 쥠(실물 `rl on place`: 집어서 놓기까지 3 초, 처리는 2 초에 한 장): 받은 장면에서 본 자세로 이제 옮긴다
            if let Some(s) = seen.filter(|s| s.n > *done && !s.open) {
                *done = s.n;
                *grip = Some(Unmatched { want: s.want, n: s.n, o0: s.first, now: s.last, left: LATE_FRAMES, link: s.link.map(|l| l.0) });
            }
            if let Some(mut w) = grip.take() {
                w.left -= 1;
                if let Some(s) = seen.filter(|s| s.n != 0 && s.n == w.n) {
                    w.now = s.last;
                }
                if let Some((id, _)) = take_up(mem, &w, under, rides) {
                    if seen.is_some_and(|s| ride::drives(rides, id, s.t0, Some(s.t1))) {
                        return false;
                    }
                    let pts = under.points(mem, id);
                    mem.release_on(id, &pts, under.floor);
                    put = true;
                    common::info!("놓음: 물체 O{id} 를 뒤늦게 집게가 놓은 자리로 옮김");
                } else if w.left > 0 {
                    *grip = Some(w);
                }
            }
        }
    }
    let Some(c) = carry.as_ref() else { return put };
    let Some(o) = mem.objs.iter().find(|o| o.id == c.id) else { return put };
    let (lo, hi): (V3, V3) = (std::array::from_fn(|i| o.pos[i] - o.extent[i] / 2.0 - HOLD_MARGIN), std::array::from_fn(|i| o.pos[i] + o.extent[i] / 2.0 + HOLD_MARGIN));
    let [fx, fy, cx, cy] = k;
    depth.clear_where(|i, z| {
        let z = z as f64;
        let pc = [((i % w) as f64 - cx) / fx * z, ((i / w) as f64 - cy) / fy * z, z];
        let q = add(&mv(r, &pc), pwc);
        (0..3).all(|j| q[j] >= lo[j] && q[j] <= hi[j])
    });
    put
}

/// 물리가 움직인 물체 한 장면: 물리가 낸 자세로 옮기고, 있던 자리 · 지나는 자리의 깊이를 지움. fix: 받은 좌표 → 지도(수평 맞춤 회전, 바닥 높이),
/// cam: 이 장면 카메라 → 세계. 답: 이 장면에 자리에 놓인 물체가 있는가
#[allow(clippy::too_many_arguments)]
fn ride_frame(riders: &mut ride::Riders, rides: &[ride::Ride], carry: Option<&Carry>, fix: (&M3, f64), cam: (&M3, &V3), mem: &mut Memory, depth: &mut Depth, k: [f64; 4], w: usize, under: &mut Under) -> bool {
    let step = riders.step(mem, rides, carry.map(|c| (c.id, c.now)), fix.0, fix.1);
    for id in step.cut {
        let pts = under.points(mem, id);
        mem.release_on(id, &pts, under.floor);
    }
    let [fx, fy, cx, cy] = k;
    if !step.zones.is_empty() {
        depth.clear_where(|i, z| {
            let z = z as f64;
            let q = add(&mv(cam.0, &[((i % w) as f64 - cx) / fx * z, ((i / w) as f64 - cy) / fy * z, z]), cam.1);
            step.zones.iter().any(|b| b.has(&q))
        });
    }
    step.put
}

fn early_pose(pp: &Path, sf: &stream::StreamFrame) -> Option<(M3, [f64; 3])> {
    let (rc, rs) = rate_tick();
    let (fix, z0v) = (*POSE_FIX.lock().unwrap())?;
    let mut last = POSE_LAST.lock().unwrap();
    let ok = !sf.lost() && (!sf.held() || sf.held_live());
    // 맡아 둔 장면(아직 이어지지 않은 새 지도): 위치는 있으니 카메라는 그 임시 위치로 움직여 보이고(held), 마지막 믿는 위치는 그대로 둔다
    let held = !sf.lost() && !ok;
    let rp = (ok || held).then(|| {
        let (r, p) = (mm(&fix, &sf.r), mv(&fix, &sf.p));
        (r, [p[0], p[1], p[2] - z0v])
    });
    let now = rp.map(|(r, pwc)| (json!({"pos": pwc, "R": r}), [pwc[0], pwc[1], (r[1][2]).atan2(r[0][2])]));
    if ok {
        *last = now.clone();
    }
    let (cam, pose) = now.as_ref().or(last.as_ref())?;
    let mut j = json!({"t": sf.t, "cam": cam, "pose": pose, "ok": ok, "held": held, "wall": wall_ms(), "rate": {"cam": rc, "seg": rs}});
    // 팔 카메라 입력(관절값이 실려 옴): 팔 받침 자세(받침 틀 = 받은 위치의 세계)와 관절값 — 뷰어가 팔 모델을 그림.
    // 관절 블록이 오는 스트림은 마지막 블록의 팔을 그대로 둠(장면 머리 관절값은 사진 시각이라 늦음)
    let prev_arm = POSE_OUT.lock().unwrap().as_ref().and_then(|(_, v)| v.get("arm").cloned());
    if ARM_BLOCKS.load(std::sync::atomic::Ordering::Relaxed) {
        if let Some(a) = prev_arm {
            j["arm"] = a;
        }
    } else if !sf.joints.is_empty() {
        j["arm"] = json!({"q": sf.joints, "R": fix, "pos": [0.0, 0.0, arm_z() - z0v], "t": sf.t});
    }
    // 쥔 물체의 자세: 칸 11 로 나감(놓은 뒤에는 처리한 자세가 더 새로우면 그것이 이긴다)
    let hold = HOLD_SEEN.lock().unwrap().back().copied();
    if let Some(h) = hold.map(|h| h.fixed(&fix, z0v)) {
        let id = HELD_VIEW.lock().unwrap().or_else(|| sf.grasp.map(|g| mem_grasp(g, sf.flags).id).filter(|&w| w != slam::stream::GRASP_ANY));
        let mut q = QUICK.lock().unwrap();
        if let Some(shown) = SHOWN.lock().unwrap().clone() {
            *q = quick_pose(&h, &shown, id, sf.t, *q);
        }
        if let Some(q) = &*q {
            j["opose"] = json!({"id": q.id, "frame": q.frame, "flags": q.flags, "t": q.t, "R": q.pose.0, "p": q.pose.1});
        }
    }
    // 물리가 움직이는 물체들: 굳은 몸으로 본 것보다 앞선다. 관절 블록이 맡았으면 마지막 블록의 것 그대로
    match fast_rides(false, sf.t, &sf.joints, &sf.moved, &fix, z0v) {
        Some(q) => drop(q.map(|q| j["oposes"] = q)),
        None => drop(POSE_OUT.lock().unwrap().as_ref().and_then(|(_, v)| v.get("oposes").cloned()).map(|q| j["oposes"] = q)),
    }
    out::write_direct(pp, out::json_bytes(&j));
    *POSE_OUT.lock().unwrap() = Some((pp.to_path_buf(), j));
    rp
}

/// 장면 사이 위치(IMU 회전, 200 Hz)를 pose.json 으로: early_pose 와 같은 좌표 바꾸기. 같은 프로세스 뷰어가 메모리에서 읽으므로 디스크에는 쓰지 않음
fn fast_pose(pp: &Path, t: f64, ts: f64, twc: &slam::register::Tf) {
    let Some((fix, z0v)) = *POSE_FIX.lock().unwrap() else { return };
    if !sgview::memfs::enabled() {
        return;
    }
    let a = twc.0.map(|v| v as f64);
    let r0: M3 = [[a[0], a[1], a[2]], [a[4], a[5], a[6]], [a[8], a[9], a[10]]];
    let (r, p) = (mm(&fix, &r0), mv(&fix, &[a[3], a[7], a[11]]));
    let pwc = [p[0], p[1], p[2] - z0v];
    let pose = [pwc[0], pwc[1], (r[1][2]).atan2(r[0][2])];
    sgview::memfs::publish(pp, std::sync::Arc::new(out::json_bytes(&json!({"t": t, "cam": {"pos": pwc, "R": r}, "pose": pose, "ok": true, "ts": ts, "wall": wall_ms()}))));
}

static UPS: std::sync::Mutex<std::collections::BTreeMap<u64, V3>> = std::sync::Mutex::new(std::collections::BTreeMap::new());

fn snapshot(kfs: &kfstore::KfStore, fix: &M3, z0: f64) -> Snap {
    let ups = UPS.lock().unwrap();
    let snap = kfs.kfs()
        .iter()
        .filter(|kf| kfs.usable(kf))
        .map(|kf| {
            let (r0, p0) = kfs.pose(kf);
            let p = mv(fix, &p0);
            let r = mm(fix, &r0);
            // 그 장면에서 바닥으로 고친 기울기를 지금 노드 자세에 다시: 카메라의 '위'가 세계 위가 되게
            match ups.get(&kf.seq) {
                Some(uc) => {
                    let u = mv(&r, uc);
                    let u = { let l = norm(&u).max(1e-9); u.map(|x| x / l) };
                    let c = if u[2] > 50f64.to_radians().cos() { rot_between(&u, &[0.0, 0.0, 1.0]) } else { [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] };
                    (kf.clone(), mm(&c, &r), [p[0], p[1], p[2] - z0])
                }
                None => (kf.clone(), r, [p[0], p[1], p[2] - z0]),
            }
        })
        .collect::<Snap>();
    drop(ups);
    snap
}

/// 보관한 장면을 주어진 위치로 빈 지도·물체·지나온 길에 처음부터 쌓는다. 물체 id 는 next_id 부터.
/// 지난번(cache)과 앞부분 장면·위치가 같으면 그 끝 가까운 중간 상태에서 이어 쌓는다(루프 클로저로 뒤쪽 새 지도만 움직였을 때 그 부분만)
fn rebuild_maps(a: &Args, k: [f64; 4], snap: &Snap, next_id: u32, moved: (f64, f64), cache: Option<std::sync::Arc<RbCache>>) -> Rebuilt {
    let c0 = Instant::now();
    let mut grid = Grid::new(0.05);
    let mut mem = Memory::new(OBJ_VOX, OBJ_SUP);
    mem.next = next_id;
    let (mut traj, mut map_traj) = (vec![], vec![]);
    let mut ckpts: Vec<std::sync::Arc<Ckpt>> = vec![];
    let mut start = 0usize;
    let mut old_keys: Vec<(u64, M3, V3)> = vec![];
    if let Some(c) = cache {
        // 처음 달라진 장면: 순번이나 위치가 다름(같은 위치만 이어 쌓음: 처음부터 쌓은 것과 같다)
        let d = snap
            .iter()
            .zip(c.keys.iter())
            .position(|((kf, r, p), (s, r0, p0))| kf.seq != *s || r != r0 || p != p0)
            .unwrap_or(snap.len().min(c.keys.len()));
        if let Some(ck) = c.ckpts.iter().rev().find(|ck| ck.i <= d && ck.i > 0) {
            (grid, mem, traj, map_traj) = (ck.grid.clone(), ck.mem.clone(), ck.traj.clone(), ck.map_traj.clone());
            mem.next = mem.next.max(next_id); // 중간 상태의 다음 id 는 지난번 번호대: 그대로 쓰면 새 물체가 이미 있는 id 를 또 받음
            start = ck.i;
            ckpts = c.ckpts.iter().filter(|x| x.i <= start).cloned().collect();
            old_keys = c.keys[..start].to_vec(); // 이어 받은 앞부분은 그때 위치로 쌓은 것
        }
    }
    let (mut t_dec, mut t_map, mut t_obj) = (0.0f64, 0.0f64, 0.0f64);
    // 보관 장면 풀기(깊이·컬러·검출)는 장면끼리 상관없어 몇 장씩 여러 코어로 미리 풀고, 쌓기는 차례대로(결과 같음).
    // 한 번에 푸는 장 수 = 풀의 스레드 수(최대 8): 푼 장면 하나가 약 2.1 MB(깊이 f32 + 컬러)라 32 장씩이면 최대 메모리가 67 MB 늘었다.
    // 쌓기가 차례대로라 8 장 넘게 미리 풀어도 빨라지지 않는다
    let dec_chunk = rayon::current_num_threads().clamp(1, 8);
    let mut dec: std::collections::VecDeque<(Depth, Vec<u8>, Option<Vec<seg::Det>>)> = Default::default();
    // 점 지도는 다시 쌓지 않는다(점 줄이 청크 자세만 고침): 점유 격자 · 물체만
    for (i, (kf, r, pwc)) in snap.iter().enumerate().skip(start) {
        if i > start && i % CKPT_EVERY == 0 {
            ckpts.push(std::sync::Arc::new(Ckpt { i, grid: grid.clone(), mem: mem.clone(), traj: traj.clone(), map_traj: map_traj.clone() }));
            // 쌓는 동안에도 최근 CKPT_KEEP 개만 둔다(물체 기억 복사 하나가 보관 장면 1,300 개쯤에서 330 MB)
            if ckpts.len() > CKPT_KEEP {
                ckpts.remove(0);
            }
        }
        let cd = Instant::now();
        if dec.is_empty() {
            use rayon::prelude::*;
            let end = (i + dec_chunk).min(snap.len());
            // 압축이 다 채워진 뒤 풀에 들어감(점 작업 스레드와 풀을 서로 기다리는 교착 막기, unpack_all 과 같음)
            for (kf, _, _) in &snap[i..end] {
                kf.wait_ready();
            }
            dec = snap[i..end].par_iter().map(|(kf, _, _)| (Depth::M(kf.depth()), kf.rgb(), kf.dets())).collect::<Vec<_>>().into();
        }
        let (kd, kr, kdets) = dec.pop_front().unwrap();
        t_dec += cd.elapsed().as_secs_f64();
        let (c3, c4, _, _) = map_frame(a, k, kf.t, r, pwc, pwc[2] - kf.h_cam, &kd, &kr, &[], kf.w, kf.h, &kdets, &[], true, &mut grid, &mut mem, &mut traj, &mut map_traj);
        t_map += (c3 - cd).as_secs_f64();
        t_obj += (c4 - c3).as_secs_f64();
        if (i + 1) % 15 == 0 {
            mem.prune(kf.t);
            mem.merge_pass();
        }
    }
    let last_seq = snap.last().map_or(0, |s| s.0.seq);
    let secs = c0.elapsed().as_secs_f64();
    common::info!("다시 쌓기 나눔: 장면 {start} 번부터 {} 개(앞은 저장해 둔 상태) · 보관 장면 풀기 {t_dec:.2} 초 + 점유 격자 {:.2} 초 + 물체 {t_obj:.2} 초, 합 {secs:.2} 초(병합 포함)", snap.len() - start, t_map);
    old_keys.extend(snap[start..].iter().map(|(kf, r, p)| (kf.seq, *r, *p)));
    let cache = std::sync::Arc::new(RbCache { keys: old_keys, ckpts });
    Rebuilt { grid, mem, traj, map_traj, last_seq, extra: vec![], n: snap.len(), secs, moved, cache, start }
}

/// 다시 쌓은 지도로 갈아 끼우고, 쌓는 동안 새로 보관한 장면을 지금 위치로 이어서 넣는다
#[allow(clippy::too_many_arguments)]
fn install(a: &Args, k: [f64; 4], rb: Rebuilt, kfs: &kfstore::KfStore, fix: &M3, z0: f64, grid: &mut Grid, pw: Option<&mut PtsWorker>,
           mem: &mut Memory, traj: &mut Vec<(f64, [f64; 3])>, map_traj: &mut Vec<(f64, V3, M3)>) {
    let next = mem.next.max(rb.mem.next);
    let mut rmem = rb.mem;
    let kept = rmem.adopt_ids(mem);
    (*grid, *mem, *traj, *map_traj) = (rb.grid, rmem, rb.traj, rb.map_traj);
    mem.next = next.max(mem.next); // adopt_ids 가 겹친 id 를 바꾸며 새로 준 번호까지
    let newer = newer_than(kfs, fix, z0, rb.last_seq);
    let n_extra = rb.extra.len();
    if let Some(pw) = pw {
        pw.repose(&snapshot(kfs, fix, z0)); // 지금 보관 장면 위치로 청크 자세만(다시 쌓기 시작 때 한 번 고쳤고 그 뒤 움직임까지)
    }
    for ((kf, r, pwc), (d, rgb, dets)) in newer.iter().zip(unpack_all(&newer)) {
        map_frame(a, k, kf.t, r, pwc, pwc[2] - kf.h_cam, &d, &rgb, &[], kf.w, kf.h, &dets, &[], true, grid, mem, traj, map_traj);
    }
    common::info!("다시 쌓기: 노드 최대 {:.1} cm·{:.1}° 움직임 → 장면 {} 개(그중 {} 번부터 다시) {:.2} 초(작업 스레드), 그동안 들어온 장면 {} 개 이어 넣음(작업 스레드 + 본 스레드), 물체 {} 개(id 이어받음 {kept})",
              rb.moved.0 * 100.0, rb.moved.1, rb.n, rb.start, rb.secs, format!("{n_extra} + {}", newer.len()), mem.objs.len());
}

/// 밀릴 때 분할 생략: 스트림이 SEG_SKIP_LAG 초 넘게 밀렸고 직전 분할 키프레임에서 SEG_SKIP_M 미터 · SEG_SKIP_DEG 도 안쪽이면 생략(SEG_SKIP_N 장째는 꼭 분할)
/// 물체 점 칸(m): 보여 줄 점 · 색만 이 칸으로(병합 판정은 굵은 지지 칸 OBJ_SUP)
const OBJ_VOX: f64 = 0.006;
/// 물체 지지 칸(m): 같은 물체 찾기 · 병합의 겹침 칸. 책상 물체는 10–15 cm 떨어져 있어 4 cm 칸이면 이웃 물체가 칸을 같이 써 한 물체로 붙었다
const OBJ_SUP: f64 = 0.02;
/// 물체 관측 한 번에 쓰는 마스크 화소 상한(넘으면 고르게 솎음)
const OBJ_PIX: usize = 6000;
/// 책상 프로토타입을 갱신하는 마스크의 최소 깊이 화소 수 · 지수 평균 몫
const DESK_MASK_PX: usize = 3000;
const DESK_EMA: f32 = 0.1;
/// 같은 물체 점 파일을 다시 쓰는 최소 간격(장면 시각 초)
const OBJ_PLY_GAP: f64 = 0.5;
const SEG_SKIP_M: f64 = 0.10;
const SEG_SKIP_DEG: f64 = 10.0;
const SEG_SKIP_N: usize = 4;
const SEG_SKIP_LAG: f64 = 0.1;
/// 스트림이 이만큼(초) 밀리면 가볍게 처리
const LAG_DEGRADE: f64 = 0.5;
/// 스트림 장면이 찍은 시각보다 이만큼(초) 늦으면 버림(--no-drop 이 아니면)
const DROP_LATE: f64 = 0.2;

/// 밀림 기준 옮김(초): 실시간 입력을 따라잡을 때마다 마지막 장면이 0 이 되게 더함(입력이 찍은 시각보다 느리게 와도 밀림이 쌓이지 않음)
static LAG_OFF: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// 읽기가 이만큼 넘게 기다려 받은 장면은 막 나온 장면(입력을 따라잡음)
const ARRIVED_WAIT: std::time::Duration = std::time::Duration::from_millis(5);

fn lag_shift(l: f64) {
    LAG_OFF.store((f64::from_bits(LAG_OFF.load(std::sync::atomic::Ordering::Relaxed)) + l).to_bits(), std::sync::atomic::Ordering::Relaxed);
}

/// 장면 t 의 밀림(초): 나올 시각(pace0 + (t − pace_t0) / rate)보다 지금 얼마나 늦었나, 따라잡을 때 옮긴 기준을 뺌
fn lag_of(pace0: Instant, pace_t0: f64, t: f64, rate: f64) -> f64 {
    pace0.elapsed().as_secs_f64() - (t - pace_t0) / rate - f64::from_bits(LAG_OFF.load(std::sync::atomic::Ordering::Relaxed))
}
/// view.json 한 번에 점 파일을 다시 만들 물체 수 상한(다시 쌓은 뒤 물체가 모두 바뀌어도 한 장면에 몰리지 않게, 나머지는 다음 기록에)
/// --tum 재생이 미리 풀어 두는 장면 수
const TUM_AHEAD: usize = 4;
const VIEW_REFRESH: usize = 8;
/// 점 작업 스레드에 밀린 장면이 이만큼이면 스트림 장면은 점 지도를 건너뜀(본 스레드는 기다리지 않음)
const PTS_QUEUE: usize = 6;
/// 이만큼(거리 m, 각도 °) 안 움직인 장면은 점 격자 일부(1/PTS_SUB²)만 넣음
const PTS_GAP_M: f64 = 0.04;
const PTS_GAP_DEG: f64 = 4.0;
/// 가까운 자리 장면은 점 격자 간격을 이만큼 곱해(점 1/PTS_SUB²) 어긋남을 돌려 가며 넣음
const PTS_SUB: usize = 2;


/// 점 격자: 장면 화소 (off + step 간격), 거른 뒤 남은 점의 깊이(m, 0 = 점 없음)·색
struct PtsGrid {
    step: usize,
    off: [usize; 2],
    gw: usize,
    gh: usize,
    d: Vec<f32>,
    rgb: Vec<u8>,
    /// 거르기 전 잰 깊이(같은 격자): 점 지도 빈 곳 지우기. 보관 장면에서 푼 격자는 비움
    free: Vec<f32>,
}

impl PtsGrid {
    fn from_z(z: &kfstore::PtsZ) -> PtsGrid {
        let (d, rgb) = z.unpack();
        PtsGrid { step: z.step, off: z.off, gw: z.gw, gh: z.gh, d, rgb, free: vec![] }
    }
    fn pack(&self) -> kfstore::PtsZ {
        kfstore::PtsZ::pack(self.step, self.off, self.gw, self.gh, &self.d, &self.rgb)
    }
}

/// 장면에서 점 지도에 넣을 점을 고른다(SCENE_STEP 간격): 깊이 경계·비스듬히 본 면을 빼고 MAX_DEPTH_M 안만.
/// 깊이는 5×5 이웃 중 같은 면(Kinect 잡음 폭 안)의 평균으로 — 평면에서는 가운데 값과 같고
/// 잡음은 이웃 수의 제곱근만큼 줄어 면이 얇아짐.
/// part: Some(p) = 간격 PTS_SUB 배 격자의 p 번째 어긋남(점 1/PTS_SUB²) — 가까운 자리 장면이 돌아가며 모든 칸을 채움
fn pts_grid(a: &Args, k: [f64; 4], depth: &Depth, rgb: &[u8], w: usize, h: usize, part: Option<usize>) -> PtsGrid {
    use rayon::prelude::*;
    let [fx, fy, cx, cy] = k;
    let maxd = a.max_depth.min(MAX_DEPTH_M);
    let (step, off) = match part {
        Some(p) => (SCENE_STEP * PTS_SUB, [(p % PTS_SUB) * SCENE_STEP, (p / PTS_SUB % PTS_SUB) * SCENE_STEP]),
        None => (SCENE_STEP, [0, 0]),
    };
    let (gw, gh) = ((w - off[0]).div_ceil(step), (h - off[1]).div_ceil(step));
    let mut d = vec![0f32; gw * gh];
    let mut c = vec![0u8; gw * gh * 3];
    let mut fr = vec![0f32; gw * gh];
    let ax: Vec<f64> = (0..w).map(|x| (x as f64 - cx) / fx).collect();
    let ay: Vec<f64> = (0..h).map(|y| (y as f64 - cy) / fy).collect();
    // 격자 줄 G 개씩 한 일감. 깊이는 쓰는 줄만 미터로: 스트림 u16 은 일감마다 필요한 줄을 한 번 바꿔 담고(창이 겹치는 간격 < 5 면 줄 묶음 통째,
    // 아니면 격자 줄마다 v−2 … v+2 다섯 줄), f32 면 그 자리 조각(복사 없음). 창 안에서 가운데 줄 = 2
    const G: usize = 8;
    out::par(|| d.par_chunks_mut(gw * G).zip(c.par_chunks_mut(gw * 3 * G)).zip(fr.par_chunks_mut(gw * G)).enumerate().for_each_init(|| (Vec::new(), Vec::new()), |(b1, b2), (ci, ((dc, cc), fc))| {
        // 가장자리 2 화소 안은 facing 이 늘 거짓 → 창(5×5)이 온전한 줄(2 ≤ v < h−2)만, 이웃 창을 범위 검사 없이 읽는 안쪽 판만 부름
        let (mut lo, mut hi) = (ci * G, ci * G + dc.len() / gw);
        while lo < hi && off[1] + lo * step < 2 {
            lo += 1;
        }
        while hi > lo && off[1] + (hi - 1) * step + 2 >= h {
            hi -= 1;
        }
        if lo == hi {
            return;
        }
        let span = step < 5;
        let ylo = off[1] + lo * step - 2;
        let blk: &[f32] = if span { depth.rows(ylo, off[1] + (hi - 1) * step + 3 - ylo, w, b1) } else { &[] };
        for gy in lo..hi {
            let v = off[1] + gy * step;
            let win: &[f32] = if span { &blk[(v - 2 - ylo) * w..(v + 3 - ylo) * w] } else { depth.rows(v - 2, 5, w, b2) };
            let (dr, cr) = (&mut dc[(gy - ci * G) * gw..][..gw], &mut cc[(gy - ci * G) * gw * 3..][..gw * 3]);
            let fw = &mut fc[(gy - ci * G) * gw..][..gw];
            let ayw = &ay[v - 2..v + 3];
            for gx in 0..gw {
                let u = off[0] + gx * step;
                let z = win[2 * w + u] as f64;
                if !(z > a.min_depth && z < MAX_DEPTH_M) {
                    continue;
                }
                fw[gx] = z as f32;
                if u < 2 || u + 2 >= w {
                    continue;
                }
                let pc = [ax[u] * z, ay[v] * z, z];
                if pc[2] < maxd && !depth_edge_in(win, w, u, 2) && facing(win, w, 5, &ax, ayw, u, 2, &pc) {
                    dr[gx] = smooth_depth(win, w, u, 2);
                    let o = (v * w + u) * 3;
                    cr[gx * 3..gx * 3 + 3].copy_from_slice(&rgb[o..o + 3]);
                }
            }
        }
    }));
    PtsGrid { step, off, gw, gh, d, rgb: c, free: fr }
}

/// 5×5 이웃 중 가운데와 Kinect 잡음 폭(3 mm + 0.4 %·z²) 안인 깊이의 평균(가장자리 2 화소 안쪽만 불림: facing 이 보장)
fn smooth_depth(d: &[f32], w: usize, u: usize, v: usize) -> f32 {
    let z0 = d[v * w + u];
    let tol = 0.003 + 0.004 * z0 * z0;
    // 분기 없이: 빠지는 이웃은 +0 을 더함(s 는 늘 +0 이상이라 s + 0 = s, 더하는 차례 그대로 → 같은 값)
    let (mut s, mut n) = (0f32, 0u32);
    for y in v - 2..=v + 2 {
        let r: &[f32; 5] = d[y * w + u - 2..y * w + u + 3].try_into().unwrap();
        for &z in r {
            let ok = (z - z0).abs() < tol;
            s += if ok { z } else { 0.0 };
            n += ok as u32;
        }
    }
    s / n as f32
}

/// 지도 노드가 움직이면(루프 클로저) 이만큼(초)에 한 번까지 보관한 장면을 고친 위치로 다시 쌓음
const REBUILD_EVERY_S: f64 = 5.0;
/// 디스크 기록에서 점 지도를 쓰는 간격(장면 수)
const SCENE_EVERY: u32 = 10;
/// 점 지도에 쓰는 화소 간격
const SCENE_STEP: usize = 4;
/// TSDF 칸이 표면 점이 되려면 표면 띠 안에서 이만큼의 장면에 보여야(한 번 맞은 잡음 점을 거름: demo1205 모니터 앞 흰 방울)
const PTS_OBS: u8 = 2;
/// 카메라 깊이를 이 거리(m)까지만 씀(D435 깊이 오차 약 6.7 cm @ 4 m)
const MAX_DEPTH_M: f64 = 4.0;
/// 바닥 높이 칸이 바닥으로 인정받는 데 필요한 점 몫(화면 아래쪽 점 중)
const FLOOR_MIN_FRAC: f64 = 0.08;
/// 카메라 시선이 수평보다 이만큼(°) 넘게 위면 그 장면은 지도 · 물체에 넣지 않음(천장)
const LOOK_UP_DEG: f64 = 20.0;
/// 바닥 높이 원점을 정하는 데 모으는 카메라 높이 표본 수(장면마다 화면 아래쪽 점으로 잰 값, 중앙값을 씀)
const Z0_SAMPLES: usize = 15;
/// 실시간 카메라(IMU 없음): 시작 장면을 수평으로 보고, 바닥 합의는 이 각도(°) 이하의 기울기만 고침
const LIVE_LEVEL_MAX_DEG: f64 = 10.0;
/// 시작 장면을 수평으로 볼 때 바닥 후보 면은 가정한 위에서 이 각도(°) 안만: 50° 까지 받으면 숙여 든 카메라에 비스듬히 보인 벽(45° 안팎)이
/// 바닥보다 점이 많아 바닥으로 뽑혀 지도를 46 ~ 47° 돌렸다(walk1 · 방 시험, 돌린 뒤 천장이 45° 기욺)
const UPRIGHT_PLANE_MAX_DEG: f64 = 30.0;
/// 25° 넘게 기운 바닥 법선을 한 번에 고치기 전에 모으는 수(세 장마다 하나: 15 Hz 에서 약 3 초)
const BIG_TILT_N: usize = 15;

/// 점 격자 → 청크 점 지도(격자를 그대로 넘기면 청크가 자기 기준 자세 좌표의 TSDF 에 녹임)
fn chunk_points(k: [f64; 4], g: &PtsGrid, r: &M3, pwc: &V3, cm: &mut chunks::ChunkMap, seq: Option<u64>) {
    let n0 = cm.n_carved;
    cm.add(seq, r, pwc, &chunks::Frame { k, step: g.step, off: g.off, gw: g.gw, gh: g.gh, d: &g.d, rgb: &g.rgb, free: &g.free });
    if cm.n_carved > n0 {
        common::info!("점 지도: 빈 곳으로 보인 점 {} 개 지움(지금까지 {} 개, 지우기 합 {:.0} ms)", cm.n_carved - n0, cm.n_carved, cm.t_carve * 1e3);
    }
}

/// 장면 버퍼를 쥔 채 쓰다가 버려질 때 카메라 입력에 돌려줌(Deref 로 안의 값을 그대로 씀)
struct Recycle<T: Give + Default>(T);
trait Give {
    fn give(self);
}
impl Give for Vec<u8> {
    fn give(self) {
        if slam::bufpool::enabled() {
            slam::bufpool::give_rgb(self);
        }
    }
}
impl Give for Depth {
    fn give(self) {
        // 미터 칸은 늘 버퍼 줄로, 원래 값은 카메라 입력이면 돌려줌
        if let (Some(d), true) = (self.into_raw(), slam::bufpool::enabled()) {
            slam::bufpool::give_depth_buf(d);
        }
    }
}
impl<T: Give + Default> Drop for Recycle<T> {
    fn drop(&mut self) {
        std::mem::take(&mut self.0).give();
    }
}
impl<T: Give + Default> std::ops::Deref for Recycle<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}
impl<T: Give + Default> std::ops::DerefMut for Recycle<T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

/// 다 쓴 장면 컬러·깊이 버퍼를 카메라 입력(rsdriver)에 돌려줌(카메라 입력이 아니면 그냥 버림)
fn give_back(rgb: Vec<u8>, depth: Depth) {
    let d = depth.into_raw(); // 미터 칸은 버퍼 줄로
    if slam::bufpool::enabled() {
        slam::bufpool::give_rgb(rgb);
        if let Some(d) = d {
            slam::bufpool::give_depth_buf(d);
        }
    }
}

/// 이 프로세스의 첫 실행이 기억 폴더의 지난 기억을 이어받음
static RESUME: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// 침입체(손 · 팔 · 손에 쥔 것) 화소 둘레(화소): 가장자리 밖 손 · 팔 테두리까지 지움
const INTR_PAD: usize = 8;
/// 분할을 건너뛴 장면은 이 시간(초) 안에 돌린 장면의 침입체 화소를 씀(점 지도)
const INTR_HOLD_S: f64 = 0.3;
/// 새로 들어온 화소: 배경 깊이보다 INTR_NEW(m) 넘게 앞이고 책상 위 INTR_DZ(m)보다 높음
const INTR_NEW: f32 = 0.03;
const INTR_DZ: f64 = 0.03;
/// 침입체로 보는 가장 작은 덩어리(화소)
const INTR_MIN_PX: usize = 300;
/// 놓인 물체: 화면 가장자리에 걸친 덩어리라도 이 시간(초) 동안 화소의 INTR_REST_FRAC 넘게 깊이가 그대로(INTR_NEW 안)이고 책상에서 이어져 솟았으면
/// (둘레의 INTR_STAND 이상에서 깊이가 INTR_JOIN(m) 안으로 바깥과 이어짐) 손이 아니라 놓인 물체. 떠 있는 손은 멈춰 있어도 둘레 깊이가 끊긴다
const INTR_REST_S: f64 = 1.0;
const INTR_REST_FRAC: f32 = 0.9;
const INTR_STAND: f32 = 0.1;
const INTR_JOIN: f32 = 0.01;
/// 배경 깊이를 이어 쓰는 카메라 움직임 한계(m, 회전 행렬 성분): 넘으면 그 장면 깊이로 배경을 새로 잡음(그 장면엔 침입체 없음)
const BG_MOVE_M: f64 = 0.005;
const BG_TURN: f64 = 0.01;

/// 가만히 선 카메라의 배경 깊이(카메라 자리 · 자세 · 화소마다 m). 침입체 화소는 배경으로 들이지 않는다
#[derive(Clone)]
pub struct Bg {
    p: V3,
    r: M3,
    d: Vec<f32>,
    /// 화소마다 멈춘 깊이(m)와 그 깊이가 시작된 시각: INTR_NEW 넘게 바뀌면 새로 셈
    rest: Vec<(f32, f64)>,
}

/// 이 장면의 침입체(손 · 팔 · 손에 쥔 것): 검출마다 침입체인가, 침입체 화소(둘레 INTR_PAD 포함, 없으면 None).
/// 카메라가 가만히 있는 동안 배경 깊이보다 앞에 새로 나타나 책상 위에 뜬 화소 가운데 화면 가장자리와 이어진 덩어리(화면 밖에서 들어온 손 · 팔과
/// 그것이 든 것). 분할 마스크가 없어도 깊이만으로 잡는다. 그 덩어리 둘레에 닿은 분할 마스크(쥔 것 · 쥐려는 것)도 침입체: 물체로 넣지 않고,
/// 그 화소 깊이는 물체 · 점 지도에서 뺀다. 그 마스크 안이라도 책상이 보이는 화소는 가린 것이 아니다(책상 전체 마스크가 손에 닿으면 손이 들고 간
/// 물체의 드러난 옛 자리까지 가림이 되어 빈 자리로 세지 못함). 멈춰서 책상에 서 있는 덩어리는 놓인 물체라 배경이 된다(INTR_REST_S). t: 장면 시각. 배경은 침입체 밖 화소를 이 장면 깊이로 고치고, 카메라가 움직이면 새로 잡는다
#[allow(clippy::too_many_arguments)]
fn intruders(dets: &[seg::Det], depth: &Depth, k: [f64; 4], r: &M3, pwc: &V3, floor_z: f64, w: usize, h: usize, min_depth: f64, t: f64, bg: &mut Option<Bg>) -> (Vec<bool>, Option<Vec<bool>>) {
    let [fx, fy, cx, cy] = k;
    let still = bg.as_ref().is_some_and(|b| {
        b.d.len() == w * h && norm(&sub(&b.p, pwc)) <= BG_MOVE_M && (0..3).all(|i| (0..3).all(|j| (b.r[i][j] - r[i][j]).abs() <= BG_TURN))
    });
    let mut intr = vec![false; dets.len()];
    let mut mask = None;
    // 화소 o(깊이 z)의 책상 위 높이
    let height = |o: usize, z: f64| {
        let (x, y) = ((o % w) as f64, (o / w) as f64);
        r[2][0] * (x - cx) / fx * z + r[2][1] * (y - cy) / fy * z + r[2][2] * z + pwc[2] - floor_z
    };
    // 책상이 보이는 화소: 물체 점에서 책상 번짐을 빼는 것과 같은 깊이 오차 띠
    let desk = |o: usize| {
        let z = depth.at(o) as f64;
        z > min_depth && height(o, z) <= 0.005 + 0.01 * z
    };
    if still {
        let b = bg.as_mut().unwrap();
        for (o, v) in b.rest.iter_mut().enumerate() {
            let z = depth.at(o);
            if z > 0.0 && (z - v.0).abs() > INTR_NEW {
                *v = (z, t);
            }
        }
        let (bd, rest) = (&b.d, &b.rest);
        // 새로 들어와 뜬 화소
        let novel: Vec<bool> = (0..w * h)
            .map(|o| {
                let z = depth.at(o);
                if (z as f64) <= min_depth || bd[o] <= 0.0 || z >= bd[o] - INTR_NEW {
                    return false;
                }
                height(o, z as f64) > INTR_DZ
            })
            .collect();
        // 화면 가장자리에서 이어진 덩어리(4 이웃)
        let mut comp = vec![false; w * h];
        // D435 는 화면 가장자리 깊이가 자주 빈다: 가장자리에서 안쪽으로 깊이 없는 화소만 지나(가로 1/40 까지) 처음 만나는 뜬 화소부터
        let edge = (w / 40).max(1);
        let inward = |o0: usize, step: isize| {
            let mut o = o0 as isize;
            for _ in 0..=edge {
                if novel[o as usize] {
                    return Some(o as usize);
                }
                if depth.at(o as usize) as f64 > min_depth {
                    return None;
                }
                o += step;
            }
            None
        };
        let seeds: Vec<usize> = (0..w)
            .flat_map(|x| [(x, w as isize), ((h - 1) * w + x, -(w as isize))])
            .chain((0..h).flat_map(|y| [(y * w, 1), (y * w + w - 1, -1)]))
            .filter_map(|(o, step)| inward(o, step))
            .collect();
        let mut n = 0;
        let mut seen = vec![false; w * h];
        for s in seeds {
            if seen[s] {
                continue;
            }
            // 덩어리 하나: 화소 · 멈춰 있던 화소 수 · 둘레(뜨지 않은 이웃) 수 · 그 가운데 깊이가 이어진 수
            let (mut px, mut stack) = (vec![], vec![s]);
            let (mut calm, mut rim, mut join) = (0usize, 0usize, 0usize);
            seen[s] = true;
            while let Some(o) = stack.pop() {
                px.push(o);
                calm += (t - rest[o].1 >= INTR_REST_S) as usize;
                let (x, y) = (o % w, o / w);
                for (nx, ny) in [(x.wrapping_sub(1), y), (x + 1, y), (x, y.wrapping_sub(1)), (x, y + 1)] {
                    if nx >= w || ny >= h {
                        continue;
                    }
                    let q = ny * w + nx;
                    if !novel[q] {
                        rim += 1;
                        join += (depth.at(q) as f64 > min_depth && (depth.at(q) - depth.at(o)).abs() < INTR_JOIN) as usize;
                    } else if !seen[q] {
                        seen[q] = true;
                        stack.push(q);
                    }
                }
            }
            let placed = calm as f32 > INTR_REST_FRAC * px.len() as f32 && join as f32 >= INTR_STAND * rim.max(1) as f32;
            if !placed {
                n += px.len();
                px.iter().for_each(|&o| comp[o] = true);
            }
        }
        if n >= INTR_MIN_PX {
            // 덩어리 둘레에 닿은 분할 마스크도 침입체
            let near = dilate(&comp, w, h, INTR_PAD);
            for (i, d) in dets.iter().enumerate() {
                let [x1, y1, x2, _] = d.box_.map(|v| v.max(0) as usize);
                let bw = x2.saturating_sub(x1).max(1);
                intr[i] = d.mask.iter().enumerate().any(|(j, b)| *b && { let (x, y) = (x1 + j % bw, y1 + j / bw); x < w && y < h && near[y * w + x] });
                if intr[i] {
                    for (j, _) in d.mask.iter().enumerate().filter(|(_, b)| **b) {
                        let (x, y) = (x1 + j % bw, y1 + j / bw);
                        if x < w && y < h && !desk(y * w + x) {
                            comp[y * w + x] = true;
                        }
                    }
                }
            }
            mask = Some(dilate(&comp, w, h, INTR_PAD));
        }
    }
    // 배경: 가만히 있으면 침입체 밖 화소를 이 장면 깊이로, 움직였으면 새로
    match (still, bg.as_mut()) {
        (true, Some(b)) => {
            for (o, v) in b.d.iter_mut().enumerate() {
                // 깊이가 빈 화소(손이 빨리 지나간 장면)는 그대로: 0 을 들이면 다음 장면의 손을 새로 들어온 것으로 못 본다
                let z = depth.at(o);
                if z > 0.0 && mask.as_ref().is_none_or(|m: &Vec<bool>| !m[o]) {
                    *v = z;
                }
            }
        }
        _ => *bg = Some(Bg { p: *pwc, r: *r, d: (0..w * h).map(|o| depth.at(o)).collect(), rest: (0..w * h).map(|o| (depth.at(o), t)).collect() }),
    }
    (intr, mask)
}

/// 침입체 화소: 분할을 돌린 장면이면 새 화소를 last 에 두고, 아니면 INTR_HOLD_S 안의 last. 없으면 None
fn hold_intruders(last: &mut (f64, Vec<bool>), t: f64, dets: bool, now: Option<Vec<bool>>) -> Option<&[bool]> {
    if dets {
        *last = (t, now.unwrap_or_default());
    }
    (t - last.0 <= INTR_HOLD_S && !last.1.is_empty()).then_some(&last.1[..])
}

/// 참 화소를 가로 · 세로로 r 만큼 넓힘(정사각형 둘레)
fn dilate(m: &[bool], w: usize, h: usize, r: usize) -> Vec<bool> {
    let mut a = vec![false; w * h];
    for y in 0..h {
        let row = &m[y * w..(y + 1) * w];
        let mut last = None;
        for x in 0..w {
            if row[x] {
                last = Some(x);
            }
            a[y * w + x] = last.is_some_and(|l| x - l <= r);
        }
        let mut next = None;
        for x in (0..w).rev() {
            if row[x] {
                next = Some(x);
            }
            a[y * w + x] |= next.is_some_and(|n| n - x <= r);
        }
    }
    let mut b = vec![false; w * h];
    for x in 0..w {
        let (mut last, mut next) = (None, None);
        for y in 0..h {
            if a[y * w + x] {
                last = Some(y);
            }
            b[y * w + x] = last.is_some_and(|l| y - l <= r);
        }
        for y in (0..h).rev() {
            if a[y * w + x] {
                next = Some(y);
            }
            b[y * w + x] |= next.is_some_and(|n| n - y <= r);
        }
    }
    b
}

/// 침입체 화소의 깊이를 0 으로(물체 · 점 지도 · 보관 장면 점 격자에 들지 않게)
fn drop_px(mut depth: Depth, mask: Option<&[bool]>) -> Depth {
    let Some(m) = mask else { return depth };
    match &mut depth {
        Depth::M(v) => v.iter_mut().zip(m).filter(|(_, p)| **p).for_each(|(d, _)| *d = 0.0),
        Depth::Raw { d, .. } => std::sync::Arc::make_mut(d).iter_mut().zip(m).filter(|(_, p)| **p).for_each(|(d, _)| *d = 0),
    }
    depth
}

/// 깊이 사본(원래 값은 나눠 쥐고 고칠 때 복사)
fn depth_copy(depth: &Depth) -> Depth {
    match depth {
        Depth::M(v) => Depth::M(v.clone()),
        Depth::Raw { d, per_m, model } => Depth::Raw { d: d.clone(), per_m: *per_m, model: *model },
    }
}

/// 점 줄의 상태: 점 지도와 그 시간 계측
struct PtsSt {
    a: std::sync::Arc<Args>,
    k: [f64; 4],
    chunks: chunks::ChunkMap,
    json_tx: std::sync::mpsc::Sender<serde_json::Value>,
    t_write: f64,
    /// 물체들의 점(물체 틀)
    bodies: owned::Bodies,
}

/// 점 줄: 점 고르기·청크 넣기·청크 파일 쓰기를 작업 풀에서 차례대로(스레드 없음). 루프는 장면을 넘기기만 한다.
/// 청크 목록 JSON 은 쓰기가 끝난 뒤에야 바뀌므로(완료 줄로 돌아옴) view.json 은 늘 다 쓴 판만 가리킨다
struct PtsWorker {
    lane: common::rt::Lane<PtsSt>,
    json_rx: std::sync::mpsc::Receiver<serde_json::Value>,
    json: std::cell::RefCell<serde_json::Value>,
    wait: bool, // 밀려도 기다림(TUM 입력: 결과가 늘 같게)
    gap: (f64, f64), // 이만큼(m, 라디안) 안 움직인 장면은 점 격자 일부만
    last: Option<(M3, V3)>, // 마지막으로 다 넣은 장면 위치
    skipped: u32, // 점 격자 일부만 넣은 가까운 자리 장면 수
    dropped: u32,
}

impl PtsWorker {
    fn new(a: std::sync::Arc<Args>, k: [f64; 4], wait: bool, resume: bool) -> PtsWorker {
        let (json_tx, json_rx) = std::sync::mpsc::channel();
        let mut chunks = chunks::ChunkMap::new(a.scene_vox, PTS_OBS);
        // 지도 높이는 책상 · 바닥이 0(위치 z − z0): 아는 바닥(--floor-z) 아래 점은 버림
        if let Some(b) = below_floor(a.floor_z, a.slam.is_some()) {
            chunks.below = b;
        }
        if resume {
            let n = restore::chunks(&a.out, &mut chunks);
            if n > 0 {
                common::info!("기억 이어받음: 점 지도 청크 {n} 개 · 점 {}", chunks.n_points());
            }
        }
        let mut bodies = owned::Bodies::new(a.scene_vox, PTS_OBS);
        if resume {
            let (n, m) = restore::bodies(&a.out, &mut bodies);
            if n > 0 {
                common::info!("기억 이어받음: 물체의 몸 {n} 개 · 점 {m}");
            }
        }
        let st = PtsSt { a, k, chunks, json_tx, t_write: 0.0, bodies };
        PtsWorker { lane: common::rt::Lane::new("pts", st, 0), json_rx, json: std::cell::RefCell::new(serde_json::Value::Null), wait,
                    dropped: 0, gap: (PTS_GAP_M, PTS_GAP_DEG.to_radians()), last: None, skipped: 0 }
    }
    /// 실시간 장면 넘기기: 지도에 넣는 장면은 버리지 않는다(물체가 들어간 장면이면 점도 들어가게). 줄이 밀리면(스트림) 점 격자 일부만 넣고,
    /// 많이 밀리면 줄이 줄 때까지 기다린다. 직전에 다 넣은 장면과 거의 같은 자리에서 본 장면도 점 격자 일부만(어긋남을 돌려 가며):
    /// 칸마다 본 횟수는 쌓이고 넣기는 1/PTS_SUB²
    #[allow(clippy::too_many_arguments)]
    fn frame(&mut self, r: M3, pwc: V3, depth: Depth, rgb: Vec<u8>, w: usize, h: usize, keep: Option<std::sync::Arc<kfstore::Kf>>, thin: bool,
             own: Option<std::sync::Arc<owned::Owners>>, log: Vec<owned::Own>) {
        let late = !self.wait && self.lane.pending() as usize >= PTS_QUEUE;
        if late {
            self.dropped += 1; // 밀려 일부만 넣은 장면 수
            if self.lane.pending() as usize >= PTS_QUEUE * 3 {
                common::rt::wait_until(|| (self.lane.pending() as usize) < PTS_QUEUE * 2);
            }
        }
        let near = thin || late || self.last.as_ref().is_some_and(|(lr, lp)| norm(&sub(&pwc, lp)) < self.gap.0 && rot_angle(&r, lr) < self.gap.1);
        let part = if near {
            self.skipped += 1;
            Some(self.skipped as usize % (PTS_SUB * PTS_SUB))
        } else {
            self.last = Some((r, pwc));
            None
        };
        self.lane.push(move |s: &mut PtsSt| {
            if let Some(z) = &keep {
                z.fill(&rgb, &depth); // 보관 장면 압축(루프 대신)
            }
            if depth.sensor() && s.a.scene_vox <= FINE_VOX {
                s.chunks.carve_at = chunks::CARVE_FINE;
            }
            let mut g = pts_grid(&s.a, s.k, &depth, &rgb, w, h, part);
            give_back(rgb, depth);
            let seq = keep.as_ref().map(|z| z.seq);
            if let Some(z) = keep {
                let _ = z.pts.set(Some(g.pack()));
            }
            // 물체의 점은 물체로: 물체 기억에서 일어난 일을 따르고, 새 물체의 점을 넘겨받고, 이 장면의 물체 점을 떼어 녹인다
            s.bodies.follow(&log, &mut s.chunks);
            if let Some(own) = &own {
                s.bodies.claim(own, &mut s.chunks);
                let mut d = std::mem::take(&mut g.d);
                let f = chunks::Frame { k: s.k, step: g.step, off: g.off, gw: g.gw, gh: g.gh, d: &[], rgb: &g.rgb, free: &g.free };
                s.bodies.route(own, &f, &mut d, &r, &pwc, s.chunks.carve_at);
                g.d = d;
            }
            chunk_points(s.k, &g, &r, &pwc, &mut s.chunks, seq);
        });
    }
    /// 맡아 둘 장면: 점 격자만 만들어 붙이게 넘김
    fn hold(&mut self, depth: Depth, rgb: Vec<u8>, w: usize, h: usize, keep: std::sync::Arc<kfstore::Kf>) {
        // 맡아 둔 장면도 이어지면 점이 들어가야 하니 버리지 않음(많이 밀렸으면 줄이 줄 때까지 기다림)
        if !self.wait && self.lane.pending() as usize >= PTS_QUEUE * 3 {
            common::rt::wait_until(|| (self.lane.pending() as usize) < PTS_QUEUE * 2);
        }
        self.lane.push(move |s: &mut PtsSt| {
            keep.fill(&rgb, &depth);
            let _ = keep.pts.set(Some(pts_grid(&s.a, s.k, &depth, &rgb, w, h, None).pack()));
            give_back(rgb, depth);
        });
    }
    /// 고친 보관 장면 위치로 청크 기준 자세만 고치고, 이제 지도에 들어갈 보관 장면(맡아 둔 것이 이어짐)을 넣는다
    fn repose(&mut self, snap: &Snap) {
        let poses: HashMap<u64, (M3, V3)> = snap.iter().map(|(kf, r, p)| (kf.seq, (*r, *p))).collect();
        let snap: Vec<_> = snap.iter().map(|(kf, r, p)| (kf.clone(), *r, *p)).collect();
        self.lane.push(move |s: &mut PtsSt| {
            let cm = &mut s.chunks;
            cm.repose(&poses);
            for (kf, r, p) in &snap {
                if cm.has(kf.seq) {
                    continue;
                }
                if let Some(g) = kf.pts_wait().as_ref().map(PtsGrid::from_z) {
                    chunk_points(s.k, &g, r, p, cm, Some(kf.seq));
                }
            }
        });
    }
    /// 밀린 장면 없음(실시간 점 노드 쓰기를 장면마다 해도 줄이 늘지 않을 때)
    fn idle(&self) -> bool {
        self.lane.pending() <= 1
    }
    /// 청크 파일 쓰기 요청(기다리는 모드면 다 쓸 때까지 기다려 바로 뒤 json() 이 이번 판)
    fn write(&mut self, parts: Vec<owned::Part>) {
        self.lane.push(move |s: &mut PtsSt| {
            let c0 = Instant::now();
            let mut j = s.chunks.write(&s.a.out);
            // 물체의 몸도 같은 목록에: 점 지도에서 빠진 점과 물체의 몸이 한 판으로 나감
            if !parts.is_empty() {
                j["bodies"] = s.bodies.write(&s.a.out, s.chunks.run, &parts);
            }
            s.t_write += c0.elapsed().as_secs_f64();
            let _ = s.json_tx.send(j);
        });
        if self.wait {
            self.lane.wait_idle();
        }
    }
    /// 다 쓴 마지막 청크 목록(view.json 용)
    fn json(&self) -> serde_json::Value {
        let mut cur = self.json.borrow_mut();
        while let Ok(j) = self.json_rx.try_recv() {
            *cur = j;
        }
        cur.clone()
    }
    /// 남은 청크를 모두 쓰고 끝냄: (점 수, 지도 MB, 청크 목록)
    fn finish(&mut self, parts: Vec<owned::Part>) -> (usize, f64, serde_json::Value) {
        self.write(parts);
        let (n, mb) = self.lane.with(|s| {
            let cm = &s.chunks;
            common::info!("점 지도: 청크 {} 개 · 점 {} · {:.1} MB(쌓는 청크 TSDF 가장 클 때 {:.1} MB), 앞 청크 점과 겹쳐 뺀 표면 점 {}, 자세 고침 {} 번 합 {:.1} ms, 녹인 장면 {} 개 장면당 {:.1} ms, 빈 곳으로 보여 지운 점 {} 개(지우기 합 {:.1} ms)", cm.write_count(), cm.n_points(), cm.bytes() as f64 / 1048576.0, cm.tsdf_peak as f64 / 1048576.0, cm.n_dup(), cm.n_repose, cm.t_repose * 1e3, cm.n_add, cm.t_add * 1e3 / cm.n_add.max(1) as f64, cm.n_carved, cm.t_carve * 1e3);
            (cm.n_points(), cm.bytes() as f64 / 1048576.0)
        });
        (n, mb, self.json())
    }
}

/// 다시 쌓은 뒤 출력 새로: 실행 번호를 바꿔 뷰어가 받은 지도를 비우고 지금 지도를 처음부터 받게 함
fn fresh_outputs(run_id: &mut u64, vox: f64, pw: Option<&PtsWorker>) -> serde_json::Value {
    *run_id += 1;
    let mut sj = json!({"run": *run_id, "voxel": vox});
    if let Some(pw) = pw {
        sj["submap"] = pw.json();
    }
    sj
}

/// 두 마스크가 겹친 화소 수 · 작은 쪽 화소 수
fn mask_share(p: &seg::Det, q: &seg::Det) -> (usize, usize) {
    let area = |d: &seg::Det| d.mask.iter().filter(|&&b| b).count();
    let (x0, y0, x1, y1) = (p.box_[0].max(q.box_[0]), p.box_[1].max(q.box_[1]), p.box_[2].min(q.box_[2]), p.box_[3].min(q.box_[3]));
    let at = |d: &seg::Det, x: i32, y: i32| d.mask[((y - d.box_[1]) * (d.box_[2] - d.box_[0]) + x - d.box_[0]) as usize];
    let inter = (y0..y1).map(|y| (x0..x1).filter(|&x| at(p, x, y) && at(q, x, y)).count()).sum();
    (inter, area(p).min(area(q)))
}

/// 한 장면을 지도(점유 격자)·물체·지나온 길에 넣는다. 실시간 장면과 루프 클로저 뒤 다시 쌓기가 같이 쓴다.
/// r, pwc: 카메라 → 지도(바닥 높이 맞춘 뒤), floor_z: 이 장면의 바닥 높이. 돌려줌: (지도 끝, 물체 끝) 시각
#[allow(clippy::too_many_arguments)]
fn map_frame(a: &Args, k: [f64; 4], t: f64, r_: &M3, pwc_: &V3, floor_z: f64, depth: &Depth, rgb: &[u8], own: &[u8], w: usize, h: usize, dets: &Option<Vec<seg::Det>>,
             looks: &[ident::Look], map_ok: bool, grid: &mut Grid, mem: &mut Memory,
             traj: &mut Vec<(f64, [f64; 3])>, map_traj: &mut Vec<(f64, V3, M3)>) -> (Instant, Instant, Option<Vec<bool>>, Vec<Option<u32>>) {
    let (r, pwc) = (*r_, *pwc_);
    let [fx, fy, cx, cy] = k;
    // 침입체(손 · 팔 · 손에 든 것): 그 화소 깊이를 지운 사본으로 격자 · 물체 · 빈 자리 판정을 한다(침입체 검출은 물체로 넣지 않음)
    let (intr, cover) = match dets {
        Some(ds) if map_ok => intruders(ds, depth, k, &r, &pwc, floor_z, w, h, a.min_depth, t, &mut mem.intr_bg),
        _ => (vec![], None),
    };
    let dropped;
    let depth = match &cover {
        Some(m) => {
            dropped = drop_px(depth_copy(depth), Some(m));
            &dropped
        }
        None => depth,
    };
    let back = |u: usize, v: usize| -> Option<V3> {
        let z = depth.at(v * w + u) as f64;
        (z > a.min_depth && z < MAX_DEPTH_M).then(|| [(u as f64 - cx) / fx * z, (v as f64 - cy) / fy * z, z])
    };
    let to_w = |pc: &V3| add(&mv(&r, pc), &pwc);

    // 점유 지도(16 화소 간격) + 3D 점 지도(3 화소 간격)
    let (mut occ, mut flo) = (vec![], vec![]);
    for v in (8..h).step_by(16) {
        for u in (8..w).step_by(16) {
            if let Some(pc) = back(u, v) {
                let q = to_w(&pc);
                let hg = q[2] - floor_z;
                if hg > 0.15 && hg < 1.8 {
                    occ.push((q[0], q[1], hg > WALL_H));
                } else if hg < 0.08 {
                    flo.push((q[0], q[1]));
                }
            }
        }
    }
    // 위치가 확인된 장면만 지도·물체에 넣는다(실패해 예측 위치뿐인 장면은 지도를 어긋나게 함)
    if map_ok {
        grid.add((pwc[0], pwc[1]), &occ, &flo);
        map_traj.push((t, pwc, r));
    }
    // 점 지도는 점 작업 스레드가 맡음(PtsWorker) — 여기서는 점유 격자·물체만
    let c3 = Instant::now();

    // 물체
    let mut seen = HashSet::new();
    // 검출마다 관측이 들어간 물체(트랙 → 물체 묶기 · 오버레이)
    let mut ids: Vec<Option<u32>> = vec![None; dets.as_ref().map_or(0, |d| d.len())];
    if dets.is_some() && map_ok {
        mem.n_seg += 1;
    }
    mem.steps = depth.sensor();
    // 이 장면의 줄인 깊이(완성 모양 시점용, 처음 필요할 때 한 번)
    let mut view_depth: Option<std::sync::Arc<Vec<f32>>> = None;
    // 진단: PAM_WATCH="x,y"(mm, 책상 위 점)이 마스크 안에 든 검출이 어느 단계에서 빠지는지 찍는다
    let watch = std::env::var("PAM_WATCH").ok().and_then(|s| {
        let v: Vec<f64> = s.split(',').filter_map(|x| x.parse().ok()).collect();
        let q = [v.first()? / 1000.0 - pwc[0], v.get(1)? / 1000.0 - pwc[1], floor_z + 0.006 - pwc[2]];
        let pc = [0, 1, 2].map(|k| r[0][k] * q[0] + r[1][k] * q[1] + r[2][k] * q[2]);
        (pc[2] > 0.05).then(|| ((fx * pc[0] / pc[2] + cx) as i32, (fy * pc[1] / pc[2] + cy) as i32))
    });
    if let (Some((u, v)), Some(ds)) = (watch, dets)
        && u >= 0 && v >= 0 && (u as usize) < w && (v as usize) < h
    {
        let hit: Vec<usize> = ds.iter().enumerate().filter(|(_, d)| u >= d.box_[0] && u < d.box_[2] && v >= d.box_[1] && v < d.box_[3] && d.mask[((v - d.box_[1]) * (d.box_[2] - d.box_[0]) + u - d.box_[0]) as usize]).map(|(i, _)| i).collect();
        common::info!("watch: 장면 {} 화소 ({u},{v}) 검출 {} 개 중 든 것 {:?} 상자 {:?}", mem.n_seg, ds.len(), hit, hit.iter().map(|&i| ds[i].box_).collect::<Vec<_>>());
    }
    let watched = |d: &seg::Det| watch.is_some_and(|(u, v)| u >= d.box_[0] && u < d.box_[2] && v >= d.box_[1] && v < d.box_[3] && d.mask[((v - d.box_[1]) * (d.box_[2] - d.box_[0]) + u - d.box_[0]) as usize]);
    // 지도와 무관한 셈(마스크 → 점 · 칸 · 덩어리)은 검출끼리 나란히, 물체에 넣기는 검출 차례대로
    let lift = Lift { k, r, p: pwc, floor_z, min_depth: a.min_depth, depth, own, cover: cover.as_deref(), w, h };
    let ds = dets.as_deref().unwrap_or(&[]);
    let mut lifted: Vec<Option<Lifted>> = common::rt::each(ds.len(), 1, |i| (map_ok && !intr.get(i).copied().unwrap_or(false)).then(|| lift.run(&ds[i], rgb)));
    // 물체에 넣을 검출만 남김
    let mut ready: Vec<Option<(Vec<bool>, f64, Vec<(V3, [u8; 3])>, maps::Obs)>> = (0..ids.len()).map(|_| None).collect();
    for (di, d) in dets.iter().flatten().enumerate() {
        let wt = watched(d);
        let Some(l) = lifted[di].take() else {
            if wt {
                common::info!("watch: 검출 {di} 빠짐(map_ok {map_ok} · 침입체 {:?})", intr.get(di));
            }
            continue;
        };
        let LiftPts { mask: m, med, mut pts, blobs, mut obs, mut bad } = match l {
            Lifted::Few(cnt) => {
                if wt {
                    common::info!("watch: 검출 {di} 깊이 화소 {cnt} < 80");
                }
                continue;
            }
            Lifted::Desk(cnt, n) => {
                // 점이 거의 다 책상 높이인 큰 마스크 = 책상: 그 생김새로 책상 프로토타입을 갱신
                if cnt >= DESK_MASK_PX
                    && let Some(p) = looks.get(di).and_then(|l| l.proto.as_deref())
                {
                    mem.desk = Some(match mem.desk.take() {
                        Some(o) => ident::unit(o.iter().zip(p).map(|(a, b)| (1.0 - DESK_EMA) * a + DESK_EMA * b).collect()),
                        None => p.to_vec(),
                    });
                }
                if wt {
                    common::info!("watch: 검출 {di} 책상 위 화소 {n} < 50 (깊이 화소 {cnt})");
                }
                continue;
            }
            Lifted::Far => continue,
            Lifted::Points(p) => *p,
        };
        // 번진 덩어리를 뺐으면(드묾) 남은 점으로 다시
        if let Some(b) = &blobs
            && drop_spill(&mut pts, b, mem)
        {
            bad = lift.not_object(d, &pts);
            obs = bad.is_none().then(|| maps::Obs::new(&pts, OBJ_SUP));
        }
        if let Some(why) = bad {
            if wt {
                common::info!("watch: 검출 {di} 점 {} 조각 {why}", pts.len());
            }
            if !matches!(why, "few" | "wall") && std::env::var("ONDEVICE_NAME_DEBUG").is_ok() {
                println!("fragdbg {why}");
            }
            continue;
        }
        let obs = obs.unwrap();
        // 막 놓은 물체를 제대로 본 장면이면 옮긴 모습을 먼저 맞춘 뒤 관측을 더함. 보일 자리: 화면 안, 집게 · 손 화소에서 8 화소 넘게, 앞에 다른 것이 없음
        if mem.settling() {
            let hid = |u: i64, v: i64| {
                let o = v.clamp(0, h as i64 - 1) as usize * w + u.clamp(0, w as i64 - 1) as usize;
                slam::stream::self_px(own, o) || cover.as_ref().is_some_and(|c| c[o])
            };
            mem.settle(&pts, looks.get(di), t, |p| {
                use settle::See;
                let q = sub(p, &pwc);
                let pc = [0, 1, 2].map(|k| r[0][k] * q[0] + r[1][k] * q[1] + r[2][k] * q[2]);
                let (u, v) = ((fx * pc[0] / pc[2] + cx) as i64, (fy * pc[1] / pc[2] + cy) as i64);
                if pc[2] < a.min_depth || u < 3 || v < 3 || u + 3 >= w as i64 || v + 3 >= h as i64 {
                    return See::Out;
                }
                let z = depth.at(v as usize * w + u as usize) as f64;
                match () {
                    _ if [(0, 0), (-8, 0), (8, 0), (0, -8), (0, 8)].iter().any(|d| hid(u + d.0, v + d.1)) => See::Grip,
                    _ if z <= 0.0 => See::Blank,
                    _ if z <= pc[2] - 0.02 => See::Behind,
                    // 옛 자리를 지나 책상 쪽 절반보다 깊이 보임: 그 자리는 비었다(책상과 깊이 오차 안인 낮은 자리는 모름)
                    _ if p[2] < pwc[2] - 0.01 && {
                        let gap = pc[2] * (floor_z - pwc[2]) / (p[2] - pwc[2]) - pc[2];
                        gap > 2.0 * (0.004 + 0.01 * pc[2]) && z > pc[2] + 0.5 * gap
                    } => See::Through,
                    _ => See::Yes,
                }
            });
        }
        ready[di] = Some((m, med, pts, obs));
    }
    if mem.settling() {
        mem.settle_lean();
    }
    // 어느 기록에 넣을지: 검출마다 제게 가장 맞는 기록, 여럿이 고른 기록은 그중 가장 맞는 검출이 받음. 나머지는 차례에서 다시 찾음
    let item = |di: usize| ready[di].as_ref().map(|(_, med, pts, _)| maps::Det { pts, dist: *med, look: looks.get(di) });
    let kept = mem.assign(&(0..ds.len()).map(item).collect::<Vec<_>>());
    for (di, d) in ds.iter().enumerate() {
        let Some((m, med, pts, obs)) = &ready[di] else { continue };
        let wt = watched(d);
        let [x1, y1, x2, y2] = d.box_.map(|v| v as usize);
        let (bw, bh) = (x2 - x1, y2 - y1);
        // 사진은 그 물체의 지금 사진보다 클 때만 만든다(장면마다 모든 검출을 복사하지 않게)
        let crop = || {
            let mut crgb = Vec::with_capacity(bw * bh * 3);
            let mut cdep = Vec::with_capacity(bw * bh);
            for yy in 0..bh {
                let o = ((y1 + yy) * w + x1) * 3;
                crgb.extend_from_slice(&rgb[o..o + bw * 3]);
                // 로봇(집게) 화소는 물체 사진에서 회색으로(사진 벡터 · 이름이 늘 보이는 턱을 보지 않게)
                if !own.is_empty() {
                    let row = crgb.len() - bw * 3;
                    for xx in 0..bw {
                        if slam::stream::self_px(own, (y1 + yy) * w + x1 + xx) {
                            crgb[row + xx * 3..row + xx * 3 + 3].copy_from_slice(&[114, 114, 114]);
                        }
                    }
                }
                depth.extend_mm_trunc((y1 + yy) * w + x1, bw, &mut cdep);
            }
            common::prof::copy(common::prof::C::Crop, bw * bh * (3 + 2 + 1));
            Crop { w: bw as u32, h: bh as u32, rgb: crgb.into(), mask: std::sync::Arc::new(m.iter().map(|&b| if b { 255 } else { 0 }).collect()), depth: cdep.into() }
        };
        let on_main = std::thread::current().name() == Some("main"); // 다시 쌓기 스레드가 같은 함수를 부를 때는 빼고
        let c_up = Instant::now();
        // 받침과 그 위의 물체를 함께 덮은 마스크: 높이로 갈라 저마다의 기록에(생김새 · 사진은 둘이 섞인 것이라 넣지 않음)
        if let Some((top, under, step)) = mem.spans(pts) {
            for (id, up) in [(under, false), (top, true)] {
                let part: Vec<_> = pts.iter().filter(|p| step.above(&p.0) == up).copied().collect();
                let id = mem.update_obs(Some(id), d.score, &part, &maps::Obs::new(&part, OBJ_SUP), *med as f32, t, 0, crop, Some(pwc), None);
                detlog::det(mem.n_seg, id, &part);
                ids[di] = Some(id);
                seen.insert(id);
            }
            continue;
        }
        // 이미 받은 기록이면 그 검출(가장 많이 겹친 것)과 마스크가 겹친 몫을 함께 봄
        let to = kept[di].or_else(|| {
            mem.record_of(&item(di)?, &|id| {
                (0..ds.len()).filter(|&e| e != di && (ids[e].map(|x| mem.id_now(x)) == Some(id) || (e > di && kept[e].map(|x| mem.id_now(x)) == Some(id)))).map(|e| mask_share(d, &ds[e])).max_by(|a, b| (a.0 * b.1).cmp(&(b.0 * a.1))).map(|(h, n)| (h as u32, n as u32))
            })
        });
        if to.is_none()
            && let Some(id) = mem.piece_of_waiting(&obs.ext, &obs.c, looks.get(di))
        {
            if wt {
                common::info!("watch: 검출 {di} 는 자리를 기다리는 O{id} 의 한쪽으로 봄");
            }
            continue;
        }
        let id = mem.update_obs(to, d.score, pts, obs, *med as f32, t, crop_score(rgb, w, h, x1, y1, bw, bh, m), crop, Some(pwc), looks.get(di));
        ids[di] = Some(id);
        detlog::det(mem.n_seg, id, pts);
        if wt {
            let n = pts.len().max(1) as f64;
            let c = [0, 1, 2].map(|k| pts.iter().map(|p| p.0[k]).sum::<f64>() / n * 1000.0);
            let (lo, hi) = ([0, 1, 2].map(|k| pts.iter().map(|p| p.0[k]).fold(f64::MAX, f64::min)), [0, 1, 2].map(|k| pts.iter().map(|p| p.0[k]).fold(f64::MIN, f64::max)));
            let l = looks.get(di);
            common::info!("watch: 검출 {di} 점 {} 중심 {:?} 크기 {:?} mm · 트랙 {:?} → 물체 #{id}", pts.len(), c.map(|x| x.round()), [0, 1, 2].map(|k| ((hi[k] - lo[k]) * 1000.0).round()),
                l.map(|l| l.track));
        }
        // 책상을 닮은 정도: 평평하고 책상을 닮은 물체는 책상 판(maps::desk_patch)으로 지운다
        if let (Some(dk), Some(p)) = (&mem.desk, looks.get(di).and_then(|l| l.proto.as_deref())) {
            let c = ident::dot(dk, p);
            mem.add_desk(id, c);
        }
        if on_main {
            common::prof::time(common::prof::T::ObjUpdate, c_up);
        }
        // 완성 모양의 빈 곳 채점용 시점: 이 물체를 아직 안 본 방향에서 본 장면이면 줄인 깊이(장면마다 한 번 만들어 물체끼리 나눔)와 자세를 둔다
        if shape::on() && mem.wants_view(id, &pwc) {
            let dep = view_depth.get_or_insert_with(|| shrink_depth(depth, w, h)).clone();
            let (sx, sy) = (w as f64 / SHAPE_DW as f64, h as f64 / SHAPE_DH as f64);
            let rt = transpose(&r);
            mem.add_view(id, ObjView {
                r: rt.map(|row| row.map(|x| x as f32)),
                c: pwc.map(|x| x as f32),
                k: [(fx / sx) as f32, (fy / sy) as f32, ((cx + 0.5) / sx - 0.5) as f32, ((cy + 0.5) / sy - 0.5) as f32],
                depth: dep,
                floor_z,
                dir: [0.0; 3],
            });
        }
        seen.insert(id);
    }
    // 한 장면에서 서로 겹친 마스크 짝(작은 쪽 화소의 MASK_NEST 이상이 큰 쪽): 점 격자 분할이 물체 전체와 그 부분(장난감 차의 바퀴 · 지붕)을 함께 낸 것.
    // 그 장면은 두 물체가 '따로 보인' 장면으로 세지 않는다(나란히 놓인 같은 머그 셋의 마스크는 서로 겹치지 않음)
    // 넣는 동안 합쳐진 물체는 남은 번호로
    ids.iter_mut().flatten().for_each(|id| *id = mem.id_now(*id));
    seen = seen.into_iter().map(|id| mem.id_now(id)).collect();
    if let Some(ds) = dets {
        for i in 0..ds.len() {
            for j in i + 1..ds.len() {
                let (Some(a), Some(b)) = (ids[i], ids[j]) else { continue };
                if a == b {
                    continue;
                }
                let (inter, small) = mask_share(&ds[i], &ds[j]);
                if inter > 0 && inter as f32 >= maps::MASK_NEST * small.max(1) as f32 {
                    mem.mark_nested(a, b);
                }
            }
        }
    }
    if dets.is_some() && map_ok {
        // 빈 자리 판정의 가림: 침입체(손 · 쥔 것) 화소와 로봇 자기 화소(집게 · 팔). 둘 다 가린 칸을 빈 곳으로 세지 않게 하고, 누가 옮긴 증거는 침입체 쪽만
        let hide: Option<Vec<maps::Hide>> = (cover.is_some() || !own.is_empty()).then(|| {
            (0..w * h)
                .map(|i| match () {
                    _ if cover.as_ref().is_some_and(|c| c[i]) => maps::Hide::Hand,
                    _ if slam::stream::self_px(own, i) => maps::Hide::Own,
                    _ => maps::Hide::No,
                })
                .collect()
        });
        mem.check_missing(&seen, k, &r, &pwc, depth, w, h, floor_z, hide.as_deref(), t);
    }
    let c4 = Instant::now();
    // 지나온 길: 5 cm 이상 움직였을 때만 점 하나(가만히 있어도 장면마다 쌓이면 view.json 이 커져 원격 뷰어가 느려짐)
    if traj.last().is_none_or(|(_, q)| (q[0] - pwc[0]).hypot(q[1] - pwc[1]) >= 0.05) {
        traj.push((t, [pwc[0], pwc[1], floor_z]));
    }
    (c3, c4, cover, ids)
}
#[allow(clippy::too_many_arguments)]
/// 지금 기억에 없는 물체의 파일(objects/O<id>_*)을 지운다: 다시 쌓기·병합으로 사라진 id 의 점·사진이 쌓여
/// 사무실 스트림 끝에 objects/ 가 1,292 개 파일·64 MB 가 되던 것.
/// 실행 중(now = false)에는 두 번 잇달아 없을 때 지운다: 방금 빠진 id 를 아직 옛 view 로 그리는 페이지가 사진을 받게(바로 지우면 404).
/// 다시 쌓기마다 부르므로 유예는 다시 쌓기 한 번(5 초 안팎). 끝낼 때(now = true)는 바로
/// 메모리 기억 폴더(--serve)는 실행 중 지우기를 뷰 줄이 내보낸 판 기준으로 한다([`prune_published`]): 여기서는 끝낼 때만
fn prune_object_files(dir: &Path, mem: &Memory, now: bool) {
    if out::memory_only() && !now {
        return;
    }
    static MARKED: std::sync::Mutex<Option<HashSet<String>>> = std::sync::Mutex::new(None);
    let live: HashSet<u32> = mem.objs.iter().map(|o| o.id).collect();
    let mut marked = MARKED.lock().unwrap();
    let prev = marked.take().unwrap_or_default();
    let mut next = HashSet::new();
    for (name, _) in out::list_dir(&dir.join("objects")) {
        let Some(id) = Some(name.as_str()).and_then(|s| s.strip_prefix('O')).and_then(|s| s.split('_').next()).and_then(|s| s.parse::<u32>().ok()) else { continue };
        if !live.contains(&id) {
            if now || prev.contains(&name) {
                out::remove_file(&dir.join("objects").join(&name));
            } else {
                next.insert(name);
            }
        }
    }
    *marked = Some(next);
}

/// 이 높이(m) 넘는 막힘은 가구가 아니라 벽으로 본다(책상 0.75, 의자 등받이·모니터 1.2 안팎) — 방 나누기에 씀
const WALL_H: f64 = 1.3;

/// 완성 점 파일은 점을 이만큼 건너뛰어(16,384 → 4,096): AdaPoinTr 는 질의마다 이웃 점 32 개를 내므로 건너뛰어도 고르게 남음
const SHAPE_PLY_STEP: usize = 4;

/// 완성 점 파일의 점 · 색: 어느 시점에서 보인 겉면(views, 없으면 관측 점 칸 6 mm · 이웃 칸과 겹침)은 회색, 채운 점(가려진 면 · 뒷면)은 하늘색
fn shape_ply(pts: &[[f32; 3]], cells: &FastMap<u64, OV>, views: &[maps::ObjView]) -> Vec<([f32; 3], [u8; 3])> {
    const C: f64 = 0.006;
    let cell = |p: [f64; 3]| [0, 1, 2].map(|k| (p[k] / C).floor() as i64);
    let seen: HashSet<[i64; 3]> = if views.is_empty() {
        cells.values().map(|v| { let n = v.n.max(1) as f64; cell([v.sum[0] as f64 / n, v.sum[1] as f64 / n, v.sum[2] as f64 / n]) }).collect()
    } else {
        HashSet::new()
    };
    pts.iter()
        .step_by(SHAPE_PLY_STEP)
        .map(|p| {
            let near = if views.is_empty() {
                let c = cell([p[0] as f64, p[1] as f64, p[2] as f64]);
                (-1..=1).any(|x| (-1..=1).any(|y| (-1..=1).any(|z| seen.contains(&[c[0] + x, c[1] + y, c[2] + z]))))
            } else {
                views.iter().any(|v| seen_surface(p, v))
            };
            (*p, if near { [150, 150, 150] } else { [64, 200, 255] })
        })
        .collect()
}

/// 완성 점 p 가 시점 v 에서 보인 겉면인가: 화면 안이고 그 칸의 잰 깊이(칸 안 가장 가까운 값) 뒤로 SHAPE_SEEN_M + 깊이의 SHAPE_SEEN_REL 안.
/// 모델 깊이는 물체 가장자리를 뒤로 번지게 해 관측 점 칸이 물체 부피를 채우므로, 칸 겹침 대신 시점의 깊이로 '본 겉면'과 '가려진 뒷면'을 가른다
fn seen_surface(p: &[f32; 3], v: &maps::ObjView) -> bool {
    let d = [p[0] - v.c[0], p[1] - v.c[1], p[2] - v.c[2]];
    let cz = v.r[2][0] * d[0] + v.r[2][1] * d[1] + v.r[2][2] * d[2];
    if cz <= 0.01 {
        return false;
    }
    let u = (v.k[0] * (v.r[0][0] * d[0] + v.r[0][1] * d[1] + v.r[0][2] * d[2]) / cz + v.k[2]).round();
    let w = (v.k[1] * (v.r[1][0] * d[0] + v.r[1][1] * d[1] + v.r[1][2] * d[2]) / cz + v.k[3]).round();
    if u < 0.0 || w < 0.0 || u >= maps::SHAPE_DW as f32 || w >= maps::SHAPE_DH as f32 {
        return false;
    }
    let z = v.depth[w as usize * maps::SHAPE_DW + u as usize];
    z > 0.0 && cz <= z + SHAPE_SEEN_M + SHAPE_SEEN_REL * z
}

/// 물체의 메시 파일: 새 모양(fresh)이면 짜고, 아직 짤 수 없으면(본 점이 모자라거나 면이 안 나옴) 앞 면을 지금 자세로. 면이 한 번도 없었으면 빈 바이트(파일을 쓰지 않음)
fn mesh_file(id: u32, sp: Option<std::sync::Arc<Vec<[f32; 3]>>>, obs: &[([f32; 3], [u8; 3])], desk: Option<f32>, pose: &(M3, V3), fresh: bool, hist: &std::sync::Mutex<infer::mesh::Hist>) -> Vec<u8> {
    let t0 = Instant::now();
    // 완성 점은 MESH_SHAPE_N 개로 솎음(메시 칸보다 촘촘해 더 써도 면이 같고 짜기만 느려짐)
    let sp = sp.map(|v| if v.len() > MESH_SHAPE_N { infer::nn::subsample(&v, MESH_SHAPE_N, id as u64) } else { v.to_vec() });
    // 앞 판의 면 종류를 이어 가며 짬
    let mut m = {
        let mut h = hist.lock().unwrap();
        let kept = if fresh { None } else { h.last.clone() };
        kept.or_else(|| infer::mesh::build_next(sp.as_deref(), obs, desk, !fresh, &mut h).map(|b| {
            let kind = ["", "회전체", "칸 채움"][b.kind as usize];
            let churn = b.churn_mm.map_or(String::new(), |c| format!(" · 앞 판과 {c:.1} mm"));
            common::info!("메시 #{id} 판 {}: {kind}{churn} · 종류 바뀜 {} · 증거 회전체 {:.2} 열린 속 {:.2} 둥긂 {:.3} 무게 {:.0}", h.n, h.flips, h.vote[0], h.vote[1], h.round, h.vote[2]);
            b.mesh
        })).or_else(|| h.last.clone())
    };
    if let Some(m) = m.as_mut().filter(|_| *pose != maps::HERE) {
        for v in m.v.iter_mut() {
            let q = add(&mv(&pose.0, &[v[0] as f64, v[1] as f64, v[2] as f64]), &pose.1);
            *v = [q[0] as f32, q[1] as f32, q[2] as f32];
        }
    }
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    match m {
        Some(m) => {
            common::info!("메시 #{id}: 꼭짓점 {} · 삼각형 {} · {ms:.1} ms{}", m.v.len(), m.t.len(), if sp.is_some() { "" } else { " · 관측 점만" });
            infer::mesh::ply(&m)
        }
        None => vec![],
    }
}

/// 보인 겉면으로 치는 잰 깊이 뒤 여유(m) · 깊이 비율
const SHAPE_SEEN_M: f32 = 0.01;
const SHAPE_SEEN_REL: f32 = 0.03;

/// 이만큼 본 물체는 점이 적어도 메시를 낸다(가는 물체: 펜 · 케이블)
const MESH_SURE: u32 = 8;

fn write_view(dir: &Path, grid: &Grid, mem: &mut Memory, view: &mut ViewWorker, traj: &[(f64, [f64; 3])], stamp: f64, pose: [f64; 3],
              cam: &serde_json::Value, scene: &serde_json::Value, sg: &Events, merge: bool, refresh: usize) {
    // 완성 모양: 작업 스레드가 낸 결과를 병합 앞에 넣음(병합 규칙이 새 부피를 봄)
    for (id, s) in shape::take() {
        mem.set_shape(id, s);
    }
    let mut left = refresh;
    if merge {
        mem.prune(stamp);
        mem.merge_pass();
    }
    let gi = if out::score() { None } else { grid.image() };
    let mut objs = vec![];
    for i in 0..mem.objs.len() {
        // 점 파일: 처음 잡힌 물체는 바로(분할 마스크 + 깊이로 만든 RGB 점이 그 장면에 지도로), 그 뒤는 점(칸)이 5 % 넘게 늘었고 그 물체를
        // 쓴 지 OBJ_PLY_GAP 이 지났을 때만 다시 쓴다(고운 칸은 금방 늘어 장면마다 통째로 다시 쓰고 뷰어도 장면마다 다시 받던 것). 그 사이 바뀐 것은 다음 기록 때 함께.
        let grown = {
            let o = &mem.objs[i];
            // 자세가 바뀌면 바로(쥔 물체는 옮길 때마다)
            o.dirty && (o.pose_ver != o.pose_saved || (o.cells_saved == 0 || (o.cells.len() * 20 > o.cells_saved * 21 && (stamp - o.saved_t).abs() >= OBJ_PLY_GAP)) && left > 0)
        };
        left -= grown as usize;
        let pts = if grown { Some(mem.refresh(i)) } else { None };
        // 점을 다시 쓴 물체: 점이 충분히 늘었으면 완성을 맡김(관측 점 · 본 시점 · 마지막 시점의 바닥 높이)
        if let Some(p) = &pts
            && shape::on()
            && let top = top_p95(p)
            && mem.shape_due(i, p.len(), top)
        {
            let floor_z = mem.stands_at(mem.objs[i].id, mem.objs[i].views.last().map_or(0.0, |v| v.floor_z));
            let o = &mut mem.objs[i];
            o.shape_asked = o.cells.len();
            o.shape_pose = o.pose;
            o.shape_top = top;
            let prev = o.shape.as_ref().filter(|s| s.filled).map(|s| s.pts.clone());
            shape::submit(shape::Job { id: o.id, pts: p.iter().map(|q| q.0).collect(), views: o.views.clone(), floor_z, prev });
        }
        // 완성 점 파일: 모양이 바뀌었거나 쥔 물체의 점 파일을 다시 쓸 때(뷰어가 점과 같은 carry 자세로 옮겨 그림)
        let shape_pts = {
            let o = &mem.objs[i];
            if o.shape_stamp != o.shape_saved || o.pose_ver != o.pose_saved { mem.shape_now(i) } else { None }
        };
        // 메시: 모양(채운 완성 또는 관측 점만 둔 모양)이 바뀌면 물체 틀에서 다시 짜고, 자세만 바뀌면 마지막 면을 새 자세로. 짜기는 기록 줄에서
        let mesh_src = {
            let o = &mem.objs[i];
            // 점이 적어 면을 미뤄 온 물체는 MESH_SURE 번 본 때 한 번 짠다
            let sure = o.n_obs >= MESH_SURE && o.carry.is_none() && {
                let mut h = o.mesh_hist.lock().unwrap();
                !std::mem::replace(&mut h.sure, true) && h.last.is_none()
            };
            let fresh = sure || o.shape_stamp != o.mesh_saved;
            // 면 밑을 딛고 선 높이에(물체 틀: 놓인 물체는 세로축으로만 돌아 높이 차만)
            let desk = o.views.last().map(|v| (mem.stands_at(o.id, v.floor_z) - o.pose.1[2]) as f32);
            (o.shape.is_some() && (fresh || o.pose_ver != o.pose_saved)).then(|| (mem.mesh_src(i), desk, fresh && o.carry.is_none()))
        };
        let o = &mut mem.objs[i];
        let base = format!("objects/O{}", o.id);
        let mesh_wrote = mesh_src.is_some();
        if let Some(((sp, obs, pose), desk, fresh)) = mesh_src {
            let id = o.id;
            let hist = o.mesh_hist.clone();
            out::lazy(&dir.join(format!("{base}_mesh.ply")), Box::new(move || mesh_file(id, sp, &obs, desk, &pose, fresh, &hist)));
            o.mesh_saved = o.shape_stamp;
            o.mesh_ver += 1;
        }
        if let Some(sp) = shape_pts {
            // 쥔 물체의 모양은 옮긴 점이라 시점(옛 자리)과 견줄 수 없다: 칸 겹침으로
            let vs: &[maps::ObjView] = if o.carry.is_some() { &[] } else { &o.views };
            out::ply(&dir.join(format!("{base}_shape.ply")), shape_ply(&sp, &o.cells, vs));
            o.shape_saved = o.shape_stamp;
        }
        if pts.is_some() || mesh_wrote {
            o.pose_saved = o.pose_ver;
        }
        if let Some(pts) = pts {
            o.n_pts = pts.len();
            out::ply(&dir.join(format!("{base}_points.ply")), pts);
            // 생김새 기록: 재시작 뒤 이어받기(restore.rs)가 옮겨짐 잇기 · 병합에 쓰게
            if !o.gallery.is_empty() {
                out::write_owned(&dir.join(format!("{base}_gallery.bin")), maps::gallery_bytes(&o.gallery));
            }
            o.cells_saved = o.cells.len();
            o.saved_t = stamp;
            o.dirty = false;
            o.stamp += 1;
        }
        // 채점 재생: 기억을 바꾸는 일(위의 refresh)만 하고 뷰는 짜지 않음
        if out::score() {
            continue;
        }
        // 사진은 더 크게 본 장면으로 바뀌었을 때만
        if o.crop_ver != o.crop_saved {
            if let Some(c) = &o.crop {
                out::jpg_rgb(&dir.join(format!("{base}_rgb.jpg")), c.w, c.h, c.rgb.clone());
                out::png_gray(&dir.join(format!("{base}_mask.png")), c.w, c.h, c.mask.clone());
                out::png_u16(&dir.join(format!("{base}_depth.png")), c.w, c.h, c.depth.clone());
                common::prof::copy(common::prof::C::CropShare, 0);
            }
            o.crop_saved = o.crop_ver;
        }
        // 이름: 물체 벡터가 닮은 이름(--vocab), 아직 없으면 NAMELESS
        let look = shown_name(o);
        // 천장 면은 기억에 넣지 않음(위에서 볼 때 지도를 가림): 구조물 판정 표(--structural)로
        if embed::structure(o.id) == Some("ceiling") {
            continue;
        }
        // 몇 번 안 본 물체는 기억에만 두고 화면에는 SHOW_OBS 번째로 볼 때부터(한 번 스친 잘못된 검출 · 마스크가 갈려 잠깐 생긴 조각이 이름표로 뜨지 않게:
        // DA3 재생 9 개에서 남는 물체 가운데 관측 3–4 번짜리가 넷, 짝지은 진짜 물체는 모두 14 번 넘게 봄).
        // 사라짐도 같음: 화면에 뜬 적 없는 조각이 처음부터 사라짐(회색)으로 뜨지 않게
        if o.n_obs < SHOW_OBS {
            continue;
        }
        embed::note_shown(o.id, look.as_ref().map_or(NAMELESS, |l| &l.0), stamp);
        // 분할이 자른 벽 · 바닥 · 천장 면: 구조물 판정 표가 구조물로 본 물체(뷰어가 따로 끄고 켬)
        let structural = embed::structure(o.id).is_some();
        let mut e = json!({"id": o.id, "name": look.as_ref().map_or(NAMELESS, |l| &l.0), "seg_name": NAMELESS, "state": o.state, "pos": o.pos, "first_pos": o.first_pos, "extent": o.extent,
            "n_obs": o.n_obs, "score": o.score, "last_seen": o.last_seen, "structural": structural,
            "points": {"path": format!("{base}_points.ply"), "stamp": o.stamp, "voxel": mem.vox, "n": o.n_pts}});
        if let Some((_, p)) = &look {
            e["name_p"] = json!((*p as f64 * 100.0).round() / 100.0);
        }
        // 옮겨짐: 들고 간 · 사라진 물체가 다른 자리에 다시 보여 같은 id 로 이어진 물체의 옛 자리
        if let Some(p) = o.moved_from {
            e["moved_from"] = json!({"pos": p});
        }
        // 사람이 옮기는 중: 지금 자리
        if let Some(p) = o.moving {
            e["moving"] = json!(p);
        }
        // 쥔 물체: 이 점 파일 · 자리를 쓴 때의 물체 틀 자세(뷰어가 pose.json 의 지금 자세와 견줘 옮겨 그림)
        // 물체 틀 → 세계(칸 11 로 나감). 쥔 물체는 집게에 대한 자세가 pose.json 으로 감
        if o.state != "held" {
            e["pose"] = json!({"R": o.pose.0, "p": o.pose.1, "t": o.pose_t, "frame": o.frame});
            if o.pose_by != 0 {
                e["pose"]["flags"] = json!(o.pose_by);
            }
        }
        // 완성 모양: 뒷면 · 가려진 면까지 채운 점(관측 점과 겹치는 점은 회색, 채운 점은 하늘색)
        if let Some(s) = o.shape.as_ref().filter(|s| s.filled) {
            e["shape"] = json!({"path": format!("{base}_shape.ply"), "stamp": o.shape_saved, "n": s.pts.len().div_ceil(SHAPE_PLY_STEP), "fit_mm": (s.fit_mm as f64 * 10.0).round() / 10.0, "ms": (s.ms as f64 * 10.0).round() / 10.0});
        }
        // 메시: 완성 점 + 믿을 만한 관측 점으로 짠 닫힌 면(관측 색, 못 본 쪽은 옅은 색). 뷰어 기본 그림 · 계획기 물체 모양
        if o.mesh_hist.lock().unwrap().last.is_some() {
            e["mesh"] = json!({"path": format!("{base}_mesh.ply"), "stamp": o.mesh_ver, "filled": o.shape.as_ref().is_some_and(|s| s.filled)});
        }
        if o.crop.is_some() {
            e["rgbd"] = json!({"rgb": format!("{base}_rgb.jpg"), "mask": format!("{base}_mask.png"), "depth": format!("{base}_depth.png"), "v": o.crop_ver});
            if embed::on() {
                e["emb"] = json!(embed::rel_path(o.id));
            }
        }
        if let Some(w) = embed::weight(o.id) {
            e["emb_w"] = json!(w);
        }
        // 지난 실행에서 읽어 온 물체: 다시 볼 때까지 확인 전, 아직 새로 내지 않은 사진 · 모양 · 메시는 옛 파일 그대로
        if let Some(sv) = &o.restored {
            e["unconfirmed"] = json!(true);
            for (k, v) in sv.as_object().into_iter().flatten() {
                if e.get(k).is_none() {
                    e[k] = v.clone();
                }
            }
        }
        objs.push(e);
    }
    if out::score() {
        return;
    }
    if embed::on() {
        embed::write_fresh(dir);
    }
    // 방 · 엣지 · map.pgm · view.json 짜기는 뷰 스레드가(본 스레드는 물체 JSON 과 격자 그림만 넘김)
    let ol: Vec<_> = mem.objs.iter().map(|o| (o.id, o.pos, o.extent, o.off_desk(), shown_name(o).map_or_else(|| NAMELESS.into(), |l| l.0))).filter(|o| embed::structure(o.0) != Some("ceiling")).collect();
    let traj = view.traj_update(traj);
    let wall = if view.live { wall_ms() } else { 0.0 };
    let (sg_nodes, sg_events) = sg.extra();
    view.send(ViewJob { gi, res: grid.res, objs, ol, traj, stamp, pose, cam: cam.clone(), scene: scene.clone(), wall, rels: sg.edges(), sg_nodes, sg_events, kept: mem.objs.iter().map(|o| o.id).collect() });
}

/// 지나온 길 바뀐 몫: 덧붙인 점, 또는 다시 쌓기로 새로 만든 길 전체
enum TrajUpd {
    Append(Vec<(f64, [f64; 3])>),
    Reset(Vec<(f64, [f64; 3])>),
}

/// 뷰 한 판의 재료(본 스레드가 만든 것)
struct ViewJob {
    gi: Option<GridImg>,
    res: f64,
    objs: Vec<serde_json::Value>,
    ol: Vec<(u32, [f64; 3], [f64; 3], bool, String)>, // 방 이름 근거: (id, 위치, 크기, 사라짐, 보이는 이름)
    traj: TrajUpd,
    stamp: f64,
    pose: [f64; 3],
    cam: serde_json::Value,
    scene: serde_json::Value,
    wall: f64, // 실시간: 이 판을 낸 장면의 벽시계(ms) — 뷰어(?metrics=1)가 지도 → 화면 지연을 잼. 재생은 0(view.json 에 안 실음)
    /// 책상 씬그래프(dyngraph.rs): 물체 관계 엣지 · 받침면과 집게 노드 · 최근 사건
    rels: Vec<serde_json::Value>,
    sg_nodes: serde_json::Value,
    sg_events: serde_json::Value,
    /// 기억에 있는 물체 전부의 id(아직 화면에 안 낸 것도): 이 물체들의 파일은 지우지 않는다
    kept: HashSet<u32>,
}

/// 빈 카메라 자리 상자
const SPAN0: [f64; 4] = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];

/// 뷰 줄의 상태: 방 번호 잇기 · 지나온 길 기록
struct ViewSt {
    dir: PathBuf,
    tr: rooms::Tracker,
    log: std::sync::Arc<sgview::live::TrajLog>,
    n: u64,
    /// 내보낸 판에 없는 물체 파일 → 처음 빠진 때(PHOTO_GRACE_S 지나도 계속 없으면 지움), 마지막으로 살핀 때
    dead: HashMap<String, Instant>,
    prune_t: Option<Instant>,
    /// 지나온 카메라 자리의 가로 상자(최소 x · y, 최대 x · y): 방 하나로 볼지
    span: [f64; 4],
}

/// 내보낸 판에서 빠진 물체의 파일을 지우기까지 기다리는 시간(초): 앞 판을 그리는 페이지가 받을 틈
const PHOTO_GRACE_S: f64 = 5.0;

/// 방금 내보낸 판에도 기억에도 없는(ids 밖) 물체 파일(objects/O<id>_*)을 PHOTO_GRACE_S 넘게 계속 없을 때 지움(1 초에 한 번 살핌).
/// 내보낸 판에 있는 물체의 파일은 지우지 않는다(지우기가 내보내기 뒤에, 같은 줄에서)
fn prune_published(st: &mut ViewSt, ids: &HashSet<u32>) {
    if st.prune_t.is_some_and(|t| t.elapsed().as_secs_f64() < 1.0) {
        return;
    }
    let now = Instant::now();
    st.prune_t = Some(now);
    let mut seen = HashSet::new();
    for (name, _) in out::list_dir(&st.dir.join("objects")) {
        let Some(id) = Some(name.as_str()).and_then(|s| s.strip_prefix('O')).and_then(|s| s.split('_').next()).and_then(|s| s.parse::<u32>().ok()) else { continue };
        if ids.contains(&id) {
            continue;
        }
        let since = *st.dead.entry(name.clone()).or_insert(now);
        if since.elapsed().as_secs_f64() >= PHOTO_GRACE_S {
            out::remove_file(&st.dir.join("objects").join(&name));
            st.dead.remove(&name);
        } else {
            seen.insert(name);
        }
    }
    st.dead.retain(|k, _| seen.contains(k));
}

/// 뷰 한 판 짜기: 방 나누기 · 엣지(graph::build), map.pgm, view.json(디스크) 또는 같은 프로세스 뷰어에 구조 그대로 건 판(--serve)
fn view_job(st: &mut ViewSt, j: ViewJob) {
    match &j.traj {
        TrajUpd::Append(v) => st.log.extend(v),
        TrajUpd::Reset(v) => {
            st.log = sgview::live::TrajLog::new();
            st.log.extend(v);
            st.span = SPAN0;
        }
    }
    for (_, p) in match &j.traj { TrajUpd::Append(v) | TrajUpd::Reset(v) => v.iter() } {
        st.span = [st.span[0].min(p[0]), st.span[1].min(p[1]), st.span[2].max(p[0]), st.span[3].max(p[1])];
    }
    st.tr.one_room = st.span[2] - st.span[0] <= rooms::ONE_ROOM_SPAN && st.span[3] - st.span[1] <= rooms::ONE_ROOM_SPAN;
    let dir = &st.dir;
    let (grid_j, rooms, doors, edges) = match j.gi {
        Some(mut g) => {
            let ol: Vec<_> = j.ol.iter().map(|o| (o.0, o.1, o.2, o.3, o.4.as_str())).collect();
            let (rj, dj, ej) = graph::build(&mut st.tr, &g, j.res, &ol, j.stamp);
            let pgm = std::mem::take(&mut g.pgm); // 머리까지 짜 둔 바이트 그대로(복사 없음)
            if out::memory_only() {
                out::write_direct(&dir.join("map.pgm"), pgm); // 메모리: 판보다 먼저 걸림
            } else {
                out::write_owned(&dir.join("map.pgm"), pgm);
            }
            (json!({"width": g.w, "height": g.h, "resolution": j.res, "origin": [g.x0 as f64 * j.res, g.y0 as f64 * j.res]}), rj, dj, ej)
        }
        None => (json!(null), json!([]), json!([]), vec![]),
    };
    let mut edges = edges;
    edges.extend(j.rels);
    // view.json 에서 graph.nodes(지나온 길)만 뺀 값: 길은 로그에서 짤 때 끼움(같은 바이트)
    let mut head = json!({"stamp": j.stamp, "pose": j.pose, "grid": grid_j, "objects": j.objs, "rooms": rooms, "doors": doors,
        "graph": {"edges": edges, "places": j.sg_nodes, "events": j.sg_events}, "robot": "handheld camera", "cam": j.cam});
    if !j.scene.is_null() {
        head["scene_points"] = j.scene;
    }
    if j.wall > 0.0 {
        head["wall"] = json!(j.wall);
    }
    st.n += 1;
    let len = st.log.len();
    if out::memory_only() {
        // 사진(JPEG · 마스크 PNG)은 기록 줄이 나중에 쓰므로 view 가 먼저 나가면 목록에는 있는데 파일이 없다(다시 쌓기 뒤 최대 7 초 404):
        // 아직 걸리지 않은 사진은 이 판에서 빼고 다음 판에 붙임
        if let Some(objs) = head["objects"].as_array_mut() {
            for o in objs.iter_mut() {
                let ready = ["rgb", "mask"].iter().all(|k| o["rgbd"][k].as_str().is_none_or(|p| sgview::memfs::get(&dir.join(p)).is_some()));
                if !ready {
                    o.as_object_mut().unwrap().remove("rgbd");
                }
            }
        }
        // 화면에 내기 전(SHOW_OBS)의 물체도 지킨다: 점 · 사진은 바뀔 때만 다시 쓰므로 한 번 지우면 화면에 낸 뒤에도 없고, 다시 켤 때 물체를 잃는다
        let mut ids = j.kept;
        ids.extend(head["objects"].as_array().into_iter().flatten().filter_map(|o| o["id"].as_u64()).map(|x| x as u32));
        delay::objects(&head["objects"], j.stamp);
        sgview::live::publish(sgview::live::View::live(st.n, head, st.log.clone(), len));
        delay::mark("view", j.stamp);
        prune_published(st, &ids);
    } else {
        out::write_owned(&dir.join("view.json"), st.log.view_bytes(&head, len));
    }
}

/// 뷰 줄: 받은 차례대로 하므로 방 번호 잇기 · 파일 차례는 루프에서 하던 것과 같다.
/// 실시간(메모리 기억 폴더)은 줄이 바쁘면 가장 새 판 하나만 맡아 두었다가(덮어쓴 판의 길 점은 새 판 앞에 이어 붙여 하나도 잃지 않음)
/// 줄이 비면 넘긴다(루프는 기다리지 않음). 디스크 기록 · 재생은 하나도 건너뛰지 않음(결과가 늘 같게)
struct ViewWorker {
    lane: common::rt::Lane<ViewSt>,
    stash: Option<ViewJob>,
    sent: usize,   // 넘긴 길 점 수
    fresh: bool,   // 길이 새로 만들어짐(다시 쌓기 갈아 끼우기)
    live: bool,    // 실시간 입력(판에 벽시계를 실음)
}

impl ViewWorker {
    /// waker: 줄이 비면 깨울 루프(맡아 둔 판을 넘기게)
    fn new(dir: PathBuf, live: bool, waker: std::sync::Arc<common::rt::Waker>) -> ViewWorker {
        let st = ViewSt { dir, tr: rooms::Tracker::default(), log: sgview::live::TrajLog::new(), n: 0, dead: HashMap::new(), prune_t: None, span: SPAN0 };
        ViewWorker { lane: common::rt::Lane::with_idle("view", st, 0, move || waker.wake()), stash: None, sent: 0, fresh: true, live }
    }
    fn traj_update(&mut self, traj: &[(f64, [f64; 3])]) -> TrajUpd {
        let u = if std::mem::take(&mut self.fresh) || traj.len() < self.sent { TrajUpd::Reset(traj.to_vec()) } else { TrajUpd::Append(traj[self.sent..].to_vec()) };
        common::prof::copy(common::prof::C::ViewTraj, match &u { TrajUpd::Reset(v) | TrajUpd::Append(v) => v.len() * 32 });
        self.sent = traj.len();
        u
    }
    /// 길이 새로 만들어짐(갈아 끼운 뒤): 다음 판은 길 전체를 넘김
    fn traj_replaced(&mut self) {
        self.fresh = true;
    }
    fn send(&mut self, mut j: ViewJob) {
        if !out::memory_only() {
            self.lane.push(move |s: &mut ViewSt| view_job(s, j));
            return;
        }
        // 실시간: 아직 안 넘긴 판은 이 판으로 바꾸되 그 판의 길 점을 앞에 붙임
        if let Some(old) = self.stash.take() {
            j.traj = match (old.traj, j.traj) {
                (_, TrajUpd::Reset(v)) => TrajUpd::Reset(v),
                (TrajUpd::Reset(mut a), TrajUpd::Append(b)) => {
                    a.extend(b);
                    TrajUpd::Reset(a)
                }
                (TrajUpd::Append(mut a), TrajUpd::Append(b)) => {
                    a.extend(b);
                    TrajUpd::Append(a)
                }
            };
        }
        self.stash = Some(j);
        self.tick();
    }
    /// 줄이 비었으면 맡아 둔 판을 넘김(루프가 깰 때마다)
    fn tick(&mut self) {
        if self.lane.idle() {
            if let Some(j) = self.stash.take() {
                self.lane.push(move |s: &mut ViewSt| view_job(s, j));
            }
        }
    }
    /// 넘긴 판을 모두 짤 때까지 기다림
    fn flush(&mut self) {
        if let Some(j) = self.stash.take() {
            self.lane.push(move |s: &mut ViewSt| view_job(s, j));
        }
        self.lane.wait_idle();
    }
}

/// 표면이 시선과 이루는 각: 이웃 화소(±2)로 만든 법선과 시선의 코사인이 0.3(약 73°) 이상인 점만 — 비스듬히 본 면은 깊이 잡음이
/// 시선 방향으로 길게 번져 줄무늬 껍질이 됨
/// 물체 사진 점수(클수록 이름 붙이기에 좋은 사진): 넓이 × 밝기 × 선명함 × 잘림. 마스크 안 화소를 4 칸마다 본다.
/// 어두운 사진(밝기 평균 60 아래), 흐린 사진(이웃 밝기 차 평균이 작음), 영상 가장자리에 닿아 잘린 사진은 깎는다
#[allow(clippy::too_many_arguments)]
fn crop_score(rgb: &[u8], w: usize, h: usize, x1: usize, y1: usize, bw: usize, bh: usize, m: &[bool]) -> u32 {
    let luma = |o: usize| (rgb[o * 3] as u32 * 77 + rgb[o * 3 + 1] as u32 * 150 + rgb[o * 3 + 2] as u32 * 29) >> 8;
    let (mut n, mut sum, mut grad) = (0u32, 0u32, 0u32);
    for yy in (0..bh).step_by(4) {
        for xx in (0..bw.saturating_sub(1)).step_by(4) {
            if !m[yy * bw + xx] {
                continue;
            }
            let o = (y1 + yy) * w + x1 + xx;
            let (a, b) = (luma(o), luma(o + 1));
            n += 1;
            sum += a;
            grad += a.abs_diff(b);
        }
    }
    if n == 0 {
        return 0;
    }
    let (mean, sharp) = (sum as f32 / n as f32, grad as f32 / n as f32);
    let bright = (mean / 60.0).clamp(0.2, 1.0);
    let crisp = (sharp / 6.0).clamp(0.3, 1.0);
    let edge = if x1 == 0 || y1 == 0 || x1 + bw >= w || y1 + bh >= h { 0.6 } else { 1.0 };
    ((bw * bh) as f32 * bright * crisp * edge) as u32
}

/// 장면 보관 예산: 시작할 때 쓸 수 있는 메모리(MemAvailable)의 15 %(리눅스), 그 밖은 3000 MB.
/// 메모리 8 GB 에서 3000 MB 는 다른 실행과 겹치면 OOM 이 났다. 예산 안이면 보관·다시 쌓기 결과는 같다
fn kf_store_mb() -> usize {
    std::fs::read_to_string("/proc/meminfo").ok()
        .and_then(|m| m.lines().find(|l| l.starts_with("MemAvailable:"))?.split_whitespace().nth(1)?.parse::<usize>().ok())
        .map_or(3000, |kb| (kb / 1024 * 15 / 100).max(256))
}

/// ax[x] = (x − cx)/fx, ay[y] = (y − cy)/fy: 화소마다 나누지 않게 미리(곱하는 차례는 그대로 → 같은 값)
fn facing(d: &[f32], w: usize, h: usize, ax: &[f64], ay: &[f64], u: usize, v: usize, pc: &V3) -> bool {
    if u < 2 || v < 2 || u + 2 >= w || v + 2 >= h {
        return false;
    }
    // 면 규칙은 slam::stream::facing 한 곳(pam-arm quality 진짜 표면과 같은 규칙)
    slam::stream::facing(*pc, |du, dv| {
        let (x, y) = ((u as i32 + du) as usize, (v as i32 + dv) as usize);
        let z = d[y * w + x] as f64;
        [ax[x] * z, ay[y] * z, z]
    })
}

/// 점 주변 5×5 깊이가 8 % 넘게 들쭉날쭉하면 경계(안쪽 판: 2 ≤ u < w−2, 2 ≤ v < h−2)(2 ≤ u < w−2, 2 ≤ v < h−2): 줄마다 5 칸 조각을 한 번에(같은 최솟값·최댓값)
#[inline]
fn depth_edge_in(d: &[f32], w: usize, u: usize, v: usize) -> bool {
    let (mut lo, mut hi) = (f32::MAX, 0f32);
    for y in v - 2..=v + 2 {
        let r: &[f32; 5] = d[y * w + u - 2..y * w + u + 3].try_into().unwrap();
        for &z in r {
            // f32::min/max 와 같은 결과(NaN 은 건너뜀)를 비교 한 번으로
            lo = if z < lo { z } else { lo };
            hi = if z > hi { z } else { hi };
        }
    }
    lo <= 0.0 || hi / lo > 1.08
}

/// 두 회전 사이 각(aᵀb 의 회전각, 라디안)
fn rot_angle(a: &M3, b: &M3) -> f64 {
    let mut tr = 0.0;
    for i in 0..3 {
        for k in 0..3 {
            tr += a[k][i] * b[k][i];
        }
    }
    ((tr - 1.0) / 2.0).clamp(-1.0, 1.0).acos()
}

/// glibc 는 스레드마다 malloc 구역(arena)을 새로 만들어(최대 코어 수 × 8) 작업 스레드(다시 쌓기·기록·rayon)가
/// 잠깐 쓴 큰 버퍼가 구역마다 남는다 → 구역 2 개로 묶는다(사무실 스트림 최대 메모리 1.54 → 1.35 GB, 속도 같음).
/// MALLOC_ARENA_MAX 를 직접 주면 그 값을 따른다.
fn limit_malloc_arenas() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    if std::env::var_os("MALLOC_ARENA_MAX").is_none() {
        unsafe extern "C" {
            fn mallopt(param: i32, value: i32) -> i32;
        }
        const M_ARENA_MAX: i32 = -8;
        unsafe {
            mallopt(M_ARENA_MAX, 2);
        }
    }
}

#[cfg(feature = "mimalloc")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() {
    // 한 프로그램(ondevice): 첫 인자가 slam · view 면 위치 프로그램만 · 뷰어 서버만, 그 밖(run 또는 없음)은 물체 기억(+ --slam · --serve)
    let argv = common::cli::Argv::env();
    // --help · -h · 인자 없음: 명령 · 인자 전부(help.rs)
    if argv.0.len() == 1 || argv.flag("--help") || argv.flag("-h") {
        print!("{}", help::HELP);
        std::process::exit(if argv.0.len() == 1 { 2 } else { 0 });
    }
    // --rt: 역할별 SCHED_FIFO(카메라 받기·추론 등). 권한이 없으면 조용히 그대로
    common::threads::set_rt(&argv.get("--rt").unwrap_or_default());
    common::log::set_quiet(argv.flag("--quiet"));
    match argv.0.get(1).map(String::as_str) {
        Some("slam") => {
            let code = slam::app::run(&argv.0[1..]).unwrap_or_else(|e| {
                eprintln!("slam 오류: {e}");
                1
            });
            std::process::exit(code);
        }
        Some("view") => return sgview::run(argv.0[2..].to_vec()),
        _ => {}
    }
    limit_malloc_arenas();
    let a = args(&argv);
    if let Some(p) = argv.get("--delay-log") {
        delay::open(&p);
    }
    // --serve 포트를 다른 프로그램이 쓰면 모델을 읽기 전에 알리고 끝냄
    if let Some(m) = a.serve.as_ref().and_then(|c| common::port::busy(&c.bind, c.port)) {
        eprintln!("ondevice: --serve: {m}");
        std::process::exit(1);
    }
    // 기억 폴더는 한 번에 한 프로세스만(끝날 때까지 쥠)
    let _lock = common::memdir::lock(&a.out).unwrap_or_else(|e| {
        eprintln!("ondevice: --out: {e}");
        std::process::exit(1)
    });
    // 지난 실행이 저장하다 끊겼으면 마저 옮긴다
    if let Err(e) = out::finish_save(&a.out) {
        eprintln!("ondevice: --out {}: cannot finish the last save: {e}", a.out.display());
        std::process::exit(1);
    }
    match restore::set_aside_unreadable(&a.out) {
        Ok(None) => {}
        Ok(Some(to)) => eprintln!("ondevice: the memory in {} could not be read (view.json is broken or missing). It was moved to {} and the map starts empty", a.out.display(), to.display()),
        Err(e) => {
            eprintln!("ondevice: --out: the memory could not be read and could not be moved aside: {e}");
            std::process::exit(1);
        }
    }
    // Ctrl-C · SIGINT · SIGTERM(백그라운드로 띄운 경우 포함): 기억 폴더를 저장하고 끝냄(두 번째 신호는 바로 끝냄)
    {
        let (out, mem) = (a.out.clone(), a.serve.is_some());
        common::sig::on_stop(move || {
            common::info!("stop signal: saving the memory folder {}", out.display());
            let view = out::view_now();
            out::flush_writer();
            if mem {
                let n = out::save(&out, view);
                common::info!("기억 폴더 저장: 파일 {n} 개");
            }
            std::process::exit(0);
        });
    }
    // 결과를 늘 같게 하는 입력(밀림을 재지 않음: TUM, --stream-rate 없는 --no-drop 스트림): 완성 모양은 기록 회차 앞에서 차례대로 반영
    let det = !(a.stream_rate > 0.0 || (a.stream.is_some() && !a.no_drop));
    out::set_layout();
    out::start_pools(a.pool);
    if a.embed {
        embed::region::load(&models::radio_head()).unwrap_or_else(|e| panic!("--embed radio: {e}"));
    }
    if let Some(m) = &a.complete {
        if Path::new(m).exists() {
            shape::start(Path::new(m), det);
        } else {
            common::info!("모양 완성 끔: {m} 없음 (pam-arm models fetch 로 받음, docs/setup.md)");
        }
    }
    out::thread_role(out::Role::Main);
    if a.live > 0.0 || a.stream.is_some() {
        out::start_writer(); // 실시간·스트림: 파일 쓰기(PLY·PNG 짜기 포함)는 기록 줄이
    }
    if argv.flag("--score") {
        out::set_score();
    }
    let new_seg = || match &a.seg_cache {
        Some(dir) => { let (path, whole) = (a.seg.clone(), a.no_drop); Box::new(segsim::CachedSeg::new(dir, a.stream.is_some(), Box::new(move || make_seg(&path, whole)))) as Box<dyn seg::Segmenter + Send> }
        None => make_seg(&a.seg, a.no_drop),
    };
    if a.tum.to_string_lossy().contains(',') {
        run_laps(&a, &argv, &new_seg);
        return;
    }
    let mut io = LoopIo::new(&a, &argv);
    // 분할 모델은 추론 스레드 역할의 코어에서 만든다(실행 스레드가 만든 스레드의 코어 묶음을 물려받음)
    out::thread_role(out::Role::Infer);
    let mut seg = new_seg();
    // 분할 실행 스레드의 작업 끝 → 루프 깨움
    let done = io.seg_tx.clone();
    io.seg_async = seg.set_notify(std::sync::Arc::new(move |tag| done.send(tag)));
    out::thread_role(out::Role::Main);
    // --serve: 뷰어 서버(sgview)는 제 스레드에서(처리 루프가 분할 · 지도 일로 바빠도 요청 · 스트림이 멈추지 않음).
    // 기억 폴더에 쓰는 파일은 쓴 바이트를 메모리로 넘겨받는다(디스크에서 다시 읽지 않음)
    let serving = a.serve.clone().map(|cfg| {
        // 기억 폴더는 메모리에만(끝에 · --save-every 초마다 · 뷰어 저장 버튼으로 디스크에, 저장은 루프가 기록 줄에 맡김), 뷰어 버튼은 공유 신호로
        sgview::memfs::enable();
        out::set_memory_only();
        common::control::wire();
        let _ = std::thread::Builder::new().name("viewer".into()).spawn(move || {
            out::thread_role(out::Role::Main);
            sgview::serve(cfg)
        });
    });
    // --slam: 위치 프로그램을 같은 처리 루프에서(장면은 줄로 넘어와 --stream 과 같은 경로를 탄다, 스레드 없음).
    // 카메라 장치 fd 는 루프 epoll 에, 녹화 재생은 작업 풀이 한 장 앞서 풂
    if let Some(sa) = a.slam.clone() {
        let side = stream::SlamSide::new(sa, io.w_in.clone()).unwrap_or_else(|e| panic!("--slam: {e}"));
        // IMU 모드 실시간 + 뷰어: 표본이 올 때마다(200 Hz) 루프가 장면 사이 위치를 pose.json(메모리)으로
        if a.live > 0.0 && a.serve.is_some() && side.set_imu_waker(io.w_imu.clone()) {
            io.fast_out = Some(a.out.join("pose.json"));
        }
        #[cfg(target_os = "linux")]
        for fd in side.fds() {
            io.poll.add_fd(fd, T_IN, false);
        }
        stream::hand_slam(side);
    }
    // --mlock: 모델·스레드를 다 띄운 뒤 그때 있는 메모리만 묶는다(뒤에 늘어나는 장면 보관·지도는 묶지 않음)
    if argv.flag("--mlock") && !common::threads::mlock_all() {
        common::info!("--mlock: 권한이 없어 메모리를 묶지 못함(그대로 진행)");
    }
    loop {
        seg = run(&a, seg, &mut io);
        // 리셋 블록으로 끝났으면 같은 스트림을 이어 읽어 빈 지도에서 다시 시작
        if stream::reset_pending() {
            keep_before_reset(&a);
            common::info!("리셋: 지도를 비우고 다시 시작");
            continue;
        }
        if !a.looping {
            break;
        }
        std::thread::sleep(std::time::Duration::from_secs(3));
    }
    // 입력이 끝나도 뷰어는 계속 띄워 둠(Ctrl-C 로 끝냄, 저장 버튼 · --save-every 는 루프가 받음). --serve-exit 이면 바로 끝냄(측정·검증용)
    if serving.is_some() {
        let view = out::view_now();
        out::flush_writer();
        let c = Instant::now();
        let n = out::save(&a.out, view);
        common::info!("기억 폴더 저장: 파일 {n} 개, {:.2} 초", c.elapsed().as_secs_f64());
        if !a.serve_exit {
            common::info!("입력 끝: 뷰어는 계속 띄워 둠(Ctrl-C 로 끝냄)");
            loop {
                io.sleep(None);
                io.misc();
            }
        }
    }
}

/// 리셋으로 지우기 전에: 지금 기억을 디스크에 쓰고 폴더를 옆으로 옮겨 둔다(`pam-arm live --undo-reset` 으로 되돌림)
fn keep_before_reset(a: &Args) {
    if out::score() {
        return;
    }
    let view = out::view_now();
    out::flush_writer();
    if out::memory_only() {
        out::save(&a.out, view);
    }
    match restore::set_aside_reset(&a.out) {
        Ok(Some(to)) => common::info!("리셋: 지우기 전의 기억을 {} 에 옮겨 둠(되돌리기: 지도를 끄고 pam-arm live --undo-reset)", to.display()),
        Ok(None) => {}
        Err(e) => common::info!("리셋: 지우기 전의 기억을 옮겨 두지 못함: {e}"),
    }
    out::forget(&a.out);
}

/// 뷰어 수평 버튼: 한 프로그램(--serve)이면 공유 신호, 따로 띄운 뷰어면 기억 폴더의 level.req
fn level_requested(a: &Args) -> bool {
    common::control::take_level() || (a.serve.is_none() && std::fs::remove_file(a.out.join("level.req")).is_ok())
}

/// 보관 장면 중 seq 뒤의 것(지금 노드 위치로)
fn newer_than(kfs: &kfstore::KfStore, fix: &M3, z0: f64, seq: u64) -> Snap {
    snapshot(kfs, fix, z0).into_iter().filter(|s| s.0.seq > seq).collect()
}

/// 다시 쌓기가 끝난 뒤 그동안 들어온 장면이 이만큼 넘으면 작업 스레드에서 먼저 이어 넣음(갈아 끼우는 장면에서 본 스레드가 멈추지 않게)
const CATCH_UP_MAX: usize = 3;

/// 보관 장면 여럿을 코어마다 나눠 풂(깊이 · 컬러 · 검출). 쌓기는 부른 쪽이 차례대로(같은 결과)
fn unpack_all(snap: &[(std::sync::Arc<kfstore::Kf>, M3, V3)]) -> Vec<(Depth, Vec<u8>, Option<Vec<seg::Det>>)> {
    use rayon::prelude::*;
    // 압축은 점 작업 스레드가 채우는데 그 스레드도 같은 뒤쪽 풀을 쓴다: 풀에 들어가기 전에 여기서 다 기다려야
    // 풀 일꾼이 아직 안 채운 장면을 기다리며 풀을 막는 교착이 없다(--block 재생에서 멈춤)
    for (kf, _, _) in snap {
        kf.wait_ready();
    }
    out::par(|| snap.par_iter().map(|(kf, _, _)| (Depth::M(kf.depth()), kf.rgb(), kf.dets())).collect())
}

/// 다시 쌓은 지도에 쌓는 동안 새로 보관한 장면을 이어 넣음(작업 스레드). 본 스레드에서 넣는 것과 같은 순서·같은 함수
fn catch_up(a: &Args, k: [f64; 4], rb: &mut Rebuilt, newer: Snap) {
    let c0 = Instant::now();
    for ((kf, r, pwc), (d, rgb, dets)) in newer.iter().zip(unpack_all(&newer)) {
        map_frame(a, k, kf.t, r, pwc, pwc[2] - kf.h_cam, &d, &rgb, &[], kf.w, kf.h, &dets, &[], true, &mut rb.grid, &mut rb.mem, &mut rb.traj, &mut rb.map_traj);
        rb.last_seq = kf.seq;
    }
    rb.secs += c0.elapsed().as_secs_f64();
    rb.extra.extend(newer);
}

#[cfg(test)]
mod surface_tests {
    use super::{Instant, seg_rate};

    #[test]
    fn seg_rate_counts_finished_in_the_window() {
        let t0 = Instant::now();
        let at = |s: f64| t0 + std::time::Duration::from_secs_f64(s);
        // 2 초마다 하나씩 끝남 = 0.5 장/초, 멈추면 창이 지난 뒤 0
        let mut q: std::collections::VecDeque<Instant> = (0..20).map(|i| at(2.0 * i as f64 + 1.0)).collect();
        assert_eq!(seg_rate(&mut q, at(40.0)), 0.5);
        assert_eq!(seg_rate(&mut q, at(60.0)), 0.0);
        assert!(q.is_empty());
    }

    /// 화면을 거의 채운 납작한 면: 책상보다 솟았으면(책) 물체, 책상 높이거나 가구 높이면 배경. 서 있는 것도 배경
    #[test]
    fn a_book_that_fills_the_view_is_kept() {
        use super::{V3, fragment};
        let plane = |z: f64, up: bool| -> Vec<(V3, [u8; 3])> {
            (0..40).flat_map(|i| (0..40).map(move |j| {
                let (a, b) = (0.005 * i as f64, 0.005 * j as f64);
                (if up { [a, b, z] } else { [a, 0.2, z + b] }, [255; 3])
            })).collect()
        };
        let floor = -0.015;
        assert_eq!(fragment(&plane(floor + 0.028, true), floor, 0.3, 4), None);
        assert_eq!(fragment(&plane(floor + 0.003, true), floor, 0.3, 3), Some("border"));
        assert_eq!(fragment(&plane(floor + 0.4, true), floor, 0.6, 3), Some("border"));
        assert_eq!(fragment(&plane(floor, false), floor, 0.3, 3), Some("border"));
    }

    #[test]
    fn floor_z_names_desk_for_arm_and_floor_for_slam() {
        assert_eq!(super::surface_name(Some(-0.015), false), "desk");
        assert_eq!(super::surface_name(Some(-0.91), true), "floor");
        assert_eq!(super::surface_name(None, false), "floor");
        assert_eq!(super::surface_name(None, true), "floor");
    }

    #[test]
    fn floor_cut_desk_2cm_room_10cm() {
        assert_eq!(super::below_floor(Some(-0.015), false), Some(-0.02));
        assert_eq!(super::below_floor(Some(-0.91), true), Some(-0.10));
        assert_eq!(super::below_floor(None, true), None);
    }
}

#[cfg(test)]
mod prune_tests {
    use super::*;

    /// 5 초 넘게 화면에 없어도 기억에 있는 물체(ids)의 파일은 남고, 기억에서 빠진 물체의 파일만 지워진다
    #[test]
    fn files_of_remembered_objects_stay() {
        let dir = std::env::temp_dir().join(format!("pam_prune_{}", std::process::id()));
        std::fs::create_dir_all(dir.join("objects")).unwrap();
        for f in ["O1_points.ply", "O2_points.ply"] {
            std::fs::write(dir.join("objects").join(f), b"x").unwrap();
        }
        let mut st = ViewSt { dir: dir.clone(), tr: rooms::Tracker::default(), log: sgview::live::TrajLog::new(), n: 0, dead: HashMap::new(), prune_t: None, span: SPAN0 };
        let ids: HashSet<u32> = [1].into();
        prune_published(&mut st, &ids);
        let old = Instant::now().checked_sub(std::time::Duration::from_secs(PHOTO_GRACE_S as u64 + 1)).unwrap();
        st.dead.values_mut().for_each(|t| *t = old);
        st.prune_t = Some(old);
        prune_published(&mut st, &ids);
        let left = |f: &str| dir.join("objects").join(f).exists();
        let r = (left("O1_points.ply"), left("O2_points.ply"));
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(r, (true, false));
    }
}

#[cfg(test)]
mod erode_tests {
    /// 바꾸기 전 식(새 버퍼 둘)
    fn erode_ref(m: &[bool], w: usize, h: usize, r: usize) -> Vec<bool> {
        let mut a = vec![false; w * h];
        for y in 0..h {
            let mut run = 0usize;
            for x in 0..w {
                run = if m[y * w + x] { run + 1 } else { 0 };
                if run > 2 * r {
                    a[y * w + x - r] = true;
                }
            }
        }
        let mut b = vec![false; w * h];
        let mut run = vec![0usize; w];
        for y in 0..h {
            for x in 0..w {
                run[x] = if a[y * w + x] { run[x] + 1 } else { 0 };
                if run[x] > 2 * r {
                    b[(y - r) * w + x] = true;
                }
            }
        }
        b
    }

    #[test]
    fn low_object_stands_out_from_the_desk_around_it() {
        // 책상이 바닥 설정보다 2 mm 높고, 그 위 40 × 20 화소 물체(높이 7 mm). 잡음 ±1 mm
        let (w, h) = (100, 80);
        let bx = [30, 30, 70, 50];
        let mask = vec![true; 40 * 20];
        let noise = |u: usize, v: usize| ((u * 7 + v * 13) % 5) as f64 * 0.0005 - 0.001;
        let desk = |u: usize, v: usize| Some(0.002 + noise(u, v) + if (30..70).contains(&u) && (30..50).contains(&v) { 0.007 } else { 0.0 });
        let top = super::desk_around(&mask, bx, w, h, desk, 0.0).unwrap();
        assert!(top > 0.004 && top < 0.008, "문턱 {top}");
        // 거친 깊이 · 둘레에 책상이 없음: 가르지 않음
        assert!(super::desk_around(&mask, bx, w, h, |u, v| Some(((u * 7 + v * 13) % 9) as f64 * 0.002 - 0.008), 0.0).is_none());
        assert!(super::desk_around(&mask, bx, w, h, |_, _| None, 0.0).is_none());
    }

    #[test]
    fn erode_same_as_before() {
        let mut s = 99u64;
        let mut eb = super::ErodeBuf::default();
        for (w, h) in [(1, 1), (7, 3), (40, 31), (64, 64), (5, 90)] {
            for r in 0..4 {
                let m: Vec<bool> = (0..w * h).map(|_| { s = s.wrapping_mul(6364136223846793005).wrapping_add(1); (s >> 61) != 0 }).collect();
                super::erode_into(&m, w, h, r, &mut eb);
                assert_eq!(eb.b, erode_ref(&m, w, h, r), "{w}x{h} r{r}");
                assert_eq!(super::erode(&m, w, h, r), eb.b);
            }
        }
    }
}

#[cfg(test)]
mod intruder_tests {
    use super::*;

    /// 40×30 영상, 0.3 m 위에서 똑바로 내려다봄(책상 z = 0). 깊이 0.2 m = 책상 위 0.1 m(떠 있음), 0.29 m = 1 cm(책상에 놓임)
    fn frame(boxes: &[([i32; 4], f32)]) -> (Vec<seg::Det>, Depth) {
        let (w, h) = (40usize, 30usize);
        let mut d = vec![0.3f32; w * h];
        let dets = boxes
            .iter()
            .map(|&(b, z)| {
                for y in b[1]..b[3] {
                    for x in b[0]..b[2] {
                        d[y as usize * w + x as usize] = z;
                    }
                }
                seg::Det { cls: 0, score: 0.9, box_: b, mask: vec![true; ((b[2] - b[0]) * (b[3] - b[1])) as usize], id: 0 }
            })
            .collect();
        (dets, Depth::M(d))
    }
    const K: [f64; 4] = [30.0, 30.0, 20.0, 15.0];
    const DOWN: M3 = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];
    const CAM: V3 = [0.0, 0.0, 0.3];
    /// 왼쪽 가장자리에서 들어온 손 · 팔(책상 위 0.1 m, 400 화소)
    const HAND: ([i32; 4], f32) = ([0, 5, 20, 25], 0.2);
    fn run(boxes: &[([i32; 4], f32)], cam: &V3, bg: &mut Option<Bg>) -> (Vec<bool>, Option<Vec<bool>>) {
        let (dets, depth) = frame(boxes);
        intruders(&dets, &depth, K, &DOWN, cam, 0.0, 40, 30, 0.1, 0.0, bg)
    }

    /// 화면 가장자리에 걸치게 놓인 머그(moved_swap 의 B)가 손이 떠난 뒤에도 끝까지 침입체로 남아 물체로 잡히지 않던 것: 멈춰서 책상에 서 있으면
    /// 놓인 물체. 같은 자리에 떠서 멈춘 손은 계속 침입체(moved_hover)
    #[test]
    fn object_set_down_at_the_border_is_not_a_hand_but_a_hovering_hand_is() {
        let (w, h) = (40usize, 30usize);
        // 오른쪽 가장자리의 윗면(0.2 m) + standing 이면 앞 옆면이 책상까지 이어짐
        let scene = |standing: bool| {
            let mut d = vec![0.3f32; w * h];
            for y in 2..26 {
                for x in 12..w {
                    d[y * w + x] = if y < 15 { 0.2 } else if standing { 0.2 + 0.1 * (y - 14) as f32 / 12.0 } else { 0.3 };
                }
            }
            Depth::M(d)
        };
        for standing in [true, false] {
            let mut bg = None;
            let mut run = |d: &Depth, t: f64| intruders(&[], d, K, &DOWN, &CAM, 0.0, w, h, 0.1, t, &mut bg).1.is_some_and(|m| m[8 * w + 34]);
            run(&frame(&[]).1, 0.0);
            assert!(run(&scene(standing), 0.1), "막 들어온 것은 침입체");
            assert!(run(&scene(standing), 0.6));
            assert_eq!(run(&scene(standing), 1.2), !standing, "서 있음 {standing}");
            assert_eq!(run(&scene(standing), 5.0), !standing);
        }
    }

    /// 책상에 얹어 1 초 넘게 멈춘 손(왼쪽 가장자리)은 놓인 물체로 보여 기억에 들어온다. 그동안 옆 머그는 제 id · 자리 그대로이고,
    /// 손이 떠나면 손 자리가 빈 것으로 보여 책상 위 물체에서 빠지며 머그는 그대로 남는다(센서 깊이)
    #[test]
    fn hand_resting_on_the_desk_becomes_an_object_and_clears_when_it_leaves() {
        // 머그 옆에 얹음 · 머그를 쥔 채 얹음(맞닿음), 센서 깊이 · 모델 깊이
        for (reach, model) in [(28usize, false), (44, false), (28, true), (44, true)] {
            let (w, h) = (80usize, 60usize);
            let k = [60.0, 60.0, 40.0, 30.0];
            // 0.1 m 솟은 윗면 + 앞 옆면이 책상까지 이어진 덩어리
            let block = |d: &mut Vec<f32>, x: std::ops::Range<usize>, y: std::ops::Range<usize>| {
                let top = y.end - 12;
                for yy in y {
                    for xx in x.clone() {
                        d[yy * w + xx] = if yy < top { 0.2 } else { 0.2 + 0.1 * (yy + 1 - top) as f32 / 13.0 };
                    }
                }
            };
            let mx = 44..64usize;
            let (mut bg, mut mem) = (None, Memory::new(OBJ_VOX, OBJ_SUP));
            let mut step = |hand: bool, t: f64| -> Vec<(u32, &'static str, bool)> {
                let mut d = vec![0.3f32; w * h];
                block(&mut d, mx.clone(), 14..44);
                let mut dets = vec![seg::Det { cls: 0, score: 0.9, box_: [44, 14, 64, 44], mask: vec![true; 20 * 30], id: 0 }];
                if hand {
                    block(&mut d, 0..reach, 14..44);
                    dets.push(seg::Det { cls: 0, score: 0.9, box_: [0, 14, reach as i32, 44], mask: vec![true; reach * 30], id: 0 });
                }
                let depth = Depth::Raw { d: d.iter().map(|z| (z * 10000.0).round() as u16).collect::<Vec<_>>().into(), per_m: 10000.0, model };
                let (intr, cover) = intruders(&dets, &depth, k, &DOWN, &CAM, 0.0, w, h, 0.1, t, &mut bg);
                mem.n_seg += 1;
                let mut seen = HashSet::new();
                for (det, _) in dets.iter().zip(&intr).filter(|(_, i)| !**i) {
                    let [x1, y1, x2, y2] = det.box_.map(|v| v as usize);
                    let pts: Vec<_> = (y1..y2).flat_map(|y| (x1..x2).map(move |x| (x, y))).filter_map(|(x, y)| {
                        let z = depth.at(y * w + x) as f64;
                        let q = add(&mv(&DOWN, &[(x as f64 - k[2]) / k[0] * z, (y as f64 - k[3]) / k[1] * z, z]), &CAM);
                        (q[2] > 0.01).then_some((q, [200u8; 3]))
                    }).collect();
                    let crop = || maps::Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() };
                    seen.insert(mem.update(0.9, &pts, 0.25, t, 1, crop, Some(CAM), None));
                }
                let hide: Vec<maps::Hide> = (0..w * h).map(|i| if cover.as_ref().is_some_and(|c| c[i]) { maps::Hide::Hand } else { maps::Hide::No }).collect();
                mem.check_missing(&seen, k, &DOWN, &CAM, &depth, w, h, 0.0, Some(&hide), t);
                mem.merge_pass();
                mem.prune(t);
                mem.objs.iter().map(|o| (o.id, o.state, o.pos[0] < -0.02)).collect()
            };
            let mug = (0..5).map(|i| step(false, i as f64 * 0.1)).last().unwrap();
            assert_eq!(mug.len(), 1);
            let mug = (mug[0].0, "seen", false);
            // 막 얹은 손은 침입체: 물체가 아님
            for i in 5..14 {
                assert_eq!(step(true, i as f64 * 0.1), vec![mug], "장면 {i}");
            }
            // 1 초 넘게 멈춤: 손이 물체로 들어옴, 머그는 그대로
            let mut on = vec![];
            for i in 14..40 {
                on = step(true, i as f64 * 0.1);
                assert!(on.contains(&mug));
            }
            assert_eq!(on.iter().filter(|o| o.2 && o.1 == "seen").count(), 1);
            // 손이 떠남: 센서 깊이는 1 초 안에, 모델 깊이(가만한 카메라의 빈 자리를 덜 믿음)는 얹어 둔 만큼의 시간 안에 책상 위 물체에서 빠지고 머그는 그대로
            let clear = (40..100).find(|&i| {
                let off = step(false, i as f64 * 0.1);
                assert!(off.contains(&mug));
                off.iter().all(|o| !o.2 || o.1 == "carried" || o.1 == "gone")
            });
            println!("손({reach} 화소, 모델 {model}) 떠난 뒤 빠짐: {clear:?}");
            assert!(clear.is_some_and(|i| i < if model { 70 } else { 50 }), "{clear:?}");
        }
    }

    /// 손에 닿은 책상 마스크(moved_swap: 분할이 책상 전체를 한 물체로 냄)가 화면의 책상을 다 가린 것으로 만들어, 손이 물체를 들고 간 뒤에도
    /// 드러난 옛 자리가 끝까지 가림으로 세어졌다. 책상이 보이는 화소는 가린 것이 아니다: 손이 떠나지 않아도 옛 자리가 비어 들고 간 물체가 된다
    #[test]
    fn desk_mask_touching_the_hand_does_not_hide_the_place_an_object_left() {
        let (w, h) = (40usize, 30usize);
        let mug = ([28, 11, 36, 19], 0.22f32);
        // 책상 마스크: 손 · 머그가 아닌 모든 화소
        let scene = |boxes: &[([i32; 4], f32)]| {
            let (mut dets, depth) = frame(boxes);
            let mask = (0..w * h).map(|o| depth.at(o) == 0.3).collect();
            dets.push(seg::Det { cls: 0, score: 0.9, box_: [0, 0, w as i32, h as i32], mask, id: 0 });
            (dets, depth)
        };
        let (mut bg, mut mem) = (None, Memory::new(OBJ_VOX, OBJ_SUP));
        let mut step = |boxes: &[([i32; 4], f32)], see: bool, t: f64| {
            let (dets, depth) = scene(boxes);
            let (_, cover) = intruders(&dets, &depth, K, &DOWN, &CAM, 0.0, w, h, 0.1, t, &mut bg);
            mem.n_seg += 1;
            let mut seen = HashSet::new();
            if see {
                // 머그 윗면을 촘촘히
                let pts: Vec<_> = (0..256).map(|i| (add(&mv(&DOWN, &[(28.0 + (i % 16) as f64 / 2.0 - K[2]) / K[0] * 0.22, (11.0 + (i / 16) as f64 / 2.0 - K[3]) / K[1] * 0.22, 0.22]), &CAM), [200u8; 3])).collect();
                let crop = || maps::Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() };
                seen.insert(mem.update(0.9, &pts, 0.22, t, 1, crop, Some(CAM), None));
            }
            let hide: Vec<maps::Hide> = (0..w * h).map(|i| if cover.as_ref().is_some_and(|c| c[i]) { maps::Hide::Hand } else { maps::Hide::No }).collect();
            mem.check_missing(&seen, K, &DOWN, &CAM, &depth, w, h, 0.0, Some(&hide), t);
            (cover, mem.objs[0].state)
        };
        for i in 0..6 {
            step(&[mug], true, i as f64 * 0.1);
        }
        // 손이 화면에 들어와 머물고 머그는 그대로: 사라지지 않음
        for i in 6..12 {
            assert_eq!(step(&[HAND, mug], false, i as f64 * 0.1).1, "seen");
        }
        // 손이 머그 위를 덮어 쥠: 가려진 것은 없어진 것이 아님
        for i in 12..16 {
            assert_eq!(step(&[([0, 5, 38, 25], 0.2)], false, i as f64 * 0.1).1, "seen");
        }
        // 손이 머그를 들고 물러남(손은 아직 화면 안): 드러난 책상은 가림이 아니고, 옛 자리가 비어 들고 간 물체
        let mut last = (None, "");
        for i in 16..24 {
            last = step(&[HAND], false, i as f64 * 0.1);
        }
        let m = last.0.unwrap();
        assert!(m[15 * w + 10] && !m[15 * w + 32], "손은 가림, 드러난 옛 자리는 가림 아님");
        assert_eq!(last.1, "carried");
    }

    #[test]
    fn hand_entering_a_still_view_and_what_it_holds_are_intruders() {
        // 책상만 보던 가만한 카메라에 손: 왼쪽 가장자리에서 들어와 떠 있음 · 나: 손 둘레에 닿고 떠 있음(쥔 것) · 다: 손 둘레에 닿고 책상에 놓임(쥐려는 것) · 라: 떠 있지만 손과 떨어짐
        let mut bg = None;
        assert_eq!(run(&[], &CAM, &mut bg).0, Vec::<bool>::new());
        let (intr, m) = run(&[HAND, ([21, 10, 26, 16], 0.2), ([21, 20, 27, 26], 0.29), ([30, 10, 36, 16], 0.2)], &CAM, &mut bg);
        assert_eq!(intr, vec![true, true, true, false]);
        let m = m.unwrap();
        // 둘레 INTR_PAD 화소까지, 깊이는 지움
        assert!(m[11 * 40] && m[11 * 40 + 25 + INTR_PAD] && !m[11 * 40 + 25 + INTR_PAD + 2]);
        let (_, depth) = frame(&[HAND]);
        let Depth::M(v) = drop_px(depth_copy(&depth), Some(&m)) else { panic!() };
        assert!(v.iter().zip(&m).all(|(&z, &p)| !p || z == 0.0));
        // 손이 그대로 머물러도 침입체(침입체 화소는 배경으로 들이지 않음)
        assert_eq!(run(&[HAND], &CAM, &mut bg).0, vec![true]);
        // 손이 빨리 지나 깊이가 통째로 빈 장면 뒤에도, 가장자리 한 줄의 깊이가 비어도 침입체
        let holes = |boxes: &[([i32; 4], f32)], all: bool, bg: &mut Option<Bg>| {
            let (d, depth) = frame(boxes);
            let Depth::M(mut v) = depth_copy(&depth) else { panic!() };
            let (w, h) = (40, v.len() / 40);
            for (o, z) in v.iter_mut().enumerate() {
                if all || o % w == 0 || o % w == w - 1 || o / w == 0 || o / w == h - 1 {
                    *z = 0.0;
                }
            }
            intruders(&d, &Depth::M(v), K, &DOWN, &CAM, 0.0, w, h, 0.1, 0.0, bg).0
        };
        let mut bg = None;
        run(&[], &CAM, &mut bg);
        holes(&[], true, &mut bg);
        assert_eq!(run(&[HAND], &CAM, &mut bg).0, vec![true], "빈 장면 뒤의 손");
        assert_eq!(holes(&[HAND], false, &mut bg), vec![true], "가장자리 깊이가 빈 손");
    }

    #[test]
    fn objects_already_there_or_a_moving_camera_give_no_intruder() {
        // 처음부터 가장자리에 걸쳐 있던 떠 있는 물체(키 큰 물체): 배경과 깊이가 같음
        let mut bg = None;
        run(&[HAND], &CAM, &mut bg);
        assert_eq!(run(&[HAND], &CAM, &mut bg).0, vec![false]);
        // 카메라가 움직인 장면: 배경을 새로 잡고 침입체 없음(훑는 동안 화면 가장자리에 처음 들어오는 물체)
        let mut bg = None;
        run(&[], &CAM, &mut bg);
        assert_eq!(run(&[HAND], &[0.02, 0.0, 0.3], &mut bg).0, vec![false]);
    }

    #[test]
    fn intruder_pixels_held_briefly_for_frames_without_segmentation() {
        let mut last = (f64::NEG_INFINITY, vec![]);
        assert!(hold_intruders(&mut last, 1.0, true, Some(vec![true; 4])).is_some());
        assert!(hold_intruders(&mut last, 1.2, false, None).is_some());
        assert!(hold_intruders(&mut last, 1.5, false, None).is_none());
        assert!(hold_intruders(&mut last, 1.6, true, None).is_none());
    }
}

#[cfg(test)]
mod seg_frame_tests {
    use crate::seg::{Det, SegIn, SegRaw, Segmenter};

    /// 검출 하나와 정체 특징을 함께 내는 분할기(RADIO → SAM 3 처럼)
    struct WithLook((SegIn, SegRaw));
    impl Segmenter for WithLook {
        fn infer(&mut self, _inp: &SegIn, raw: &mut SegRaw) {
            raw.dets = vec![Det { cls: 0, score: 0.9, box_: [0, 0, 2, 2], mask: vec![true; 4], id: 0 }];
            raw.look = Some(crate::ident::Feat::test(4, 4));
        }
        fn scratch(&mut self) -> &mut (SegIn, SegRaw) {
            &mut self.0
        }
    }

    /// TUM · 장면 표 입력의 분할이 분할기의 정체 특징을 장면에 넘김(버리면 생김새 기록이 빈다)
    #[test]
    fn seg_frame_keeps_the_segmenter_features() {
        let mut s = WithLook(Default::default());
        let (dets, look) = super::seg_frame(&mut s, &[0u8; 4 * 4 * 3], 4, 4);
        assert_eq!(dets.map(|d| d.len()), Some(1));
        assert!(look.is_some());
        assert!(s.0.1.look.is_none(), "다시 쓰는 버퍼에 특징을 남기지 않음");
    }

    /// 분할이 실패한 장면은 물체가 없는 장면이 아니라 분할하지 않은 장면이고, 다음 장면은 그대로 된다
    #[test]
    fn a_failed_segmentation_is_not_an_empty_scene() {
        struct Fails(WithLook, bool);
        impl Segmenter for Fails {
            fn infer(&mut self, inp: &SegIn, raw: &mut SegRaw) {
                if std::mem::take(&mut self.1) { raw.stopped = true } else { self.0.infer(inp, raw) }
            }
            fn scratch(&mut self) -> &mut (SegIn, SegRaw) {
                self.0.scratch()
            }
        }
        let mut s = Fails(WithLook(Default::default()), true);
        let mut run = || super::seg_frame(&mut s, &[0u8; 4 * 4 * 3], 4, 4).0.map(|d| d.len());
        assert_eq!((run(), run()), (None, Some(1)));
    }
}

#[cfg(test)]
mod spill_tests {
    use super::*;

    /// 덩어리마다 모든 점을 훑는 느린 셈: drop_spill 이 같은 점을 남기는지 견주는 기준
    fn slow(p: &mut Vec<(V3, [u8; 3])>, mem: &Memory) {
        let key = |q: &V3| [0, 1, 2].map(|k| (q[k] / 0.01).floor() as i32);
        let n = p.len();
        let mut comp: Vec<usize> = (0..n).collect();
        loop {
            let mut changed = false;
            for i in 0..n {
                for j in 0..n {
                    let (a, b) = (key(&p[i].0), key(&p[j].0));
                    if comp[j] < comp[i] && (0..3).all(|k| (a[k] - b[k]).abs() <= 1) {
                        comp[i] = comp[j];
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        let size = |c: usize| comp.iter().filter(|&&x| x == c).count();
        let best = (0..n).filter(|&i| comp[i] == i).max_by_key(|&c| size(c)).unwrap();
        let part = |c: usize| -> Vec<u64> {
            let k: std::collections::BTreeSet<u64> = (0..n).filter(|&i| comp[i] == c).map(|i| maps::key(&p[i].0, OBJ_SUP)).collect();
            k.into_iter().collect()
        };
        let own = |k: &[u64]| -> HashMap<u32, u32> { mem.owners(k).into_iter().collect() };
        let (big, nb) = (own(&part(best)), part(best).len());
        let drop: Vec<bool> = (0..n)
            .map(|c| {
                comp[c] == c && c != best && {
                    let (own, k) = (own(&part(c)), part(c).len());
                    own.iter().any(|(o, &x)| x as f64 >= 0.5 * k as f64 && (big.get(o).copied().unwrap_or(0) as f64) < 0.2 * nb as f64)
                }
            })
            .collect();
        let mut i = 0;
        p.retain(|_| {
            i += 1;
            !drop[comp[i - 1]]
        });
    }

    #[test]
    fn spilled_blobs_are_dropped_like_the_plain_way() {
        let mut seed = 7u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as f64 / (1u64 << 31) as f64
        };
        let (mut cut, mut kept) = (0, 0);
        for round in 0..30 {
            // 기억한 물체 넷, 그 둘레에 흩어진 덩어리 여럿을 한 마스크로
            let mut m = Memory::new(OBJ_VOX, OBJ_SUP);
            for o in 0..4 {
                m.n_seg += 1;
                let pts: Vec<_> = (0..300).map(|_| ([o as f64 * 0.12 + rnd() * 0.06, rnd() * 0.06, rnd() * 0.06], [9u8; 3])).collect();
                m.update(0.9, &pts, 0.3, 0.0, 1, || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, None, None);
            }
            let mut p = vec![];
            for _ in 0..3 + round % 5 {
                let (c, n) = ([rnd() * 0.45, rnd() * 0.08, rnd() * 0.06], 5 + (rnd() * 60.0) as usize);
                p.extend((0..n).map(|_| (c.map(|x| x + rnd() * 0.03), [1u8; 3])));
            }
            let (mut a, mut b) = (p.clone(), p.clone());
            if let Some(x) = blobs(&a) {
                drop_spill(&mut a, &x, &m);
            }
            slow(&mut b, &m);
            assert!(a == b, "{round}: {} 대 {}", a.len(), b.len());
            if a.len() < p.len() { cut += 1 } else { kept += 1 }
        }
        assert!(cut > 3 && kept > 3, "{cut} · {kept}");
    }
}

#[cfg(test)]
mod grab_tests {
    use super::*;

    /// 상자(가운데 c, 크기 s)의 겉면을 n 번 본 물체를 넣음: id
    fn seen(m: &mut Memory, c: V3, s: V3, n: usize) -> u32 {
        let old: Vec<u32> = m.objs.iter().map(|o| o.id).collect();
        let k = |x: f64| (x / 0.004).round().max(1.0) as i32;
        let mut pts = vec![];
        for i in 0..=k(s[0]) {
            for j in 0..=k(s[1]) {
                for l in 0..=k(s[2]) {
                    if i == 0 || i == k(s[0]) || j == 0 || j == k(s[1]) || l == 0 || l == k(s[2]) {
                        let u = [i as f64 / k(s[0]) as f64, j as f64 / k(s[1]) as f64, l as f64 / k(s[2]) as f64];
                        pts.push((std::array::from_fn(|a| c[a] + (u[a] - 0.5) * s[a]), [200u8; 3]));
                    }
                }
            }
        }
        for i in 0..n {
            m.n_seg += 1;
            m.update(0.9, &pts, 0.3, i as f64, 1, || maps::Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, None, None);
        }
        m.objs.iter().map(|o| o.id).find(|id| !old.contains(id)).expect("새 물체")
    }

    /// 받은 쥠을 적는 곳(HOLD_SEEN · BEFORE)은 하나다: 그것을 쓰는 시험은 차례로
    static HOLD_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// 실물 흰 테이프 자리: 쥔 자리는 테이프 테두리(상자 6 mm 밖), 곁에 깔린 공책의 상자가 더 가까움
    const GRIP: V3 = [0.321, 0.202, 0.028];

    #[test]
    fn the_notebook_beside_the_tape_is_not_grabbed() {
        let mut m = Memory::new(0.006, 0.04);
        let book = seen(&mut m, [0.264, 0.235, 0.020], [0.085, 0.085, 0.020], 14);
        let tape = seen(&mut m, [0.369, 0.166, 0.037], [0.080, 0.080, 0.049], 6);
        let (id, _) = grab(&mut m, &GRIP).unwrap();
        assert_eq!(id, tape);
        assert!(m.objs.iter().any(|o| o.id == book));
    }

    /// 생김새 v 로 상자를 n 번 본 물체
    fn looks_like(m: &mut Memory, c: V3, s: V3, n: usize, v: [f32; 2]) -> u32 {
        // 겹친 자리에 두면 한 기록으로 들어가므로 떨어진 곳에서 본 뒤 자리만 옮김(grab 은 상자만 봄)
        let id = seen(m, [c[0] + 0.5 * m.objs.len() as f64, c[1], c[2]], s, n);
        let o = m.objs.iter_mut().find(|o| o.id == id).unwrap();
        o.pos = c;
        o.gallery = vec![maps::Rec { proto: vec![v[0], v[1]].into(), sig: None, dir: [0.0; 3], jaw: 0.0, px: 1000, z: Default::default() }];
        id
    }

    #[test]
    fn the_paper_under_the_pen_is_not_lifted_with_it() {
        // 실물 1223: 펜 O16(118 회)을 쥐자 밑의 종이 조각 O10(5 회, 생김새 0.51)까지 합쳐 함께 들렸고, 놓은 자리가 책상 9 cm 아래로 나옴
        let mut m = Memory::new(0.006, 0.04);
        let pen = looks_like(&mut m, [0.2, 0.2, 0.020], [0.120, 0.012, 0.012], 14, [1.0, 0.0]);
        let paper = looks_like(&mut m, [0.2, 0.2, 0.012], [0.060, 0.060, 0.016], 5, [0.51, 0.86]);
        let (id, parts) = grab(&mut m, &[0.2, 0.2, 0.018]).unwrap();
        assert_eq!((id, parts), (pen, vec![paper]));
        assert!(m.objs.iter().any(|o| o.id == paper), "종이는 제자리에 남음");
        // 닮은 조각(한 물건이 둘로 기억된 것)은 그대로 함께 듦
        let mut m = Memory::new(0.006, 0.04);
        let mug = looks_like(&mut m, [0.2, 0.2, 0.030], [0.060, 0.060, 0.060], 14, [1.0, 0.0]);
        looks_like(&mut m, [0.225, 0.2, 0.032], [0.030, 0.012, 0.030], 5, [0.9, 0.43]);
        assert_eq!(grab(&mut m, &[0.225, 0.2, 0.032]).unwrap(), (mug, vec![]));
        assert_eq!(m.objs.len(), 1);
    }

    #[test]
    fn a_long_thing_lying_at_an_angle_is_grabbed() {
        // 실물 tube_settle: 45° 로 놓인 16 cm 튜브의 상자는 두 변이 다 11 cm 라 못 쥐는 것으로 보고, 11 mm 옆 종이 조각을 들었다
        let mut m = Memory::new(0.006, 0.04);
        let pts: Vec<(V3, [u8; 3])> = (0..81 * 11 * 3).map(|i| {
            let (a, b, z) = (-0.08 + 0.002 * (i % 81) as f64, -0.010 + 0.002 * (i / 81 % 11) as f64, 0.004 * (i / 891) as f64);
            let k = std::f64::consts::FRAC_1_SQRT_2;
            ([0.25 + k * (a - b), 0.10 + k * (a + b), z], [200u8; 3])
        }).collect();
        for t in 0..6 {
            m.n_seg += 1;
            m.update(0.9, &pts, 0.3, t as f64, 1, || maps::Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, None, None);
        }
        let tube = m.objs[0].id;
        assert!(m.objs[0].extent[0] > GRAB_MAX_W && m.objs[0].extent[1] > GRAB_MAX_W);
        assert_eq!(grab(&mut m, &[0.27, 0.12, 0.003]).unwrap().0, tube);
    }

    /// 넓이 s 의 면(높이 z) 점
    fn plane(c: [f64; 2], s: [f64; 2], z: f64) -> Vec<V3> {
        let k = |x: f64| (x / 0.003) as i32;
        (0..k(s[0])).flat_map(|i| (0..k(s[1])).map(move |j| [c[0] - s[0] / 2.0 + i as f64 * 0.003, c[1] - s[1] / 2.0 + j as f64 * 0.003, z])).collect()
    }

    #[test]
    fn a_thing_put_on_a_book_stands_on_the_book() {
        // 실물 1223: 책상의 면도기를 책(이름 없는 점, 높이 20 mm) 위에 놓자 지도는 책상 높이에 놓아 책에 파묻힘. 책 → 책상, 고리 안도
        let i3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let scene: Vec<V3> = plane([0.2, 0.0], [0.5, 0.2], 0.0).into_iter().chain(plane([0.2, 0.2], [0.2, 0.16], 0.020)).collect();
        let put = |from: [f64; 2], z: f64, to: [f64; 2], up: f64| {
            let mut m = Memory::new(0.006, 0.04);
            let id = seen(&mut m, [from[0], from[1], z + 0.010], [0.120, 0.024, 0.012], 14);
            assert!(m.hold(id, (i3, [from[0], from[1], z])));
            m.stood(id, &scene, 0.0);
            // 집게는 팔이 처지거나 덜 내려가 up 만큼 다른 높이에서 놓음
            m.carry_to(id, (i3, [to[0], to[1], up]));
            m.release_on(id, &scene, 0.0);
            let o = m.objs.iter().find(|o| o.id == id).unwrap();
            (o.pos, o.pos[2] - 0.010)
        };
        for up in [0.012, 0.020, 0.040] {
            let (p, z) = put([0.2, 0.0], 0.0, [0.2, 0.2], up);
            assert!((z - 0.020).abs() < 0.003 && (p[1] - 0.2).abs() < 0.003, "책상 → 책(놓은 높이 {up}): {z}");
        }
        // -0.077: 실물 moved_1225, 쥔 자리를 68 mm 높게 알아 놓은 물체가 책상 속에 들어감
        for up in [-0.077, -0.008, 0.004, 0.030] {
            let (_, z) = put([0.2, 0.2], 0.020, [0.2, 0.0], up);
            assert!(z.abs() < 0.003, "책 → 책상(놓은 높이 {up}): {z}");
        }
        let (_, z) = put([0.1, 0.0], 0.0, [0.3, 0.02], 0.006);
        assert!(z.abs() < 0.003, "책상 → 책상: {z}");
        // 집었다 제자리에 놓기를 되풀이해도 떠오르지 않는다: 점 지도에 제 옛 벽이 남아 있어도(실물 2026-12-25, 놓을 때마다 11–17 mm 떠오름)
        for (base, at) in [(0.0, [0.2, 0.0]), (0.020, [0.2, 0.2])] {
            let mut m = Memory::new(0.006, 0.04);
            let id = seen(&mut m, [at[0], at[1], base + 0.022], [0.080, 0.080, 0.044], 14);
            let own: Vec<V3> = m.objs[0].cells.values().map(|v| v.sum.map(|x| x as f64 / v.n as f64)).chain(scene.iter().copied()).collect();
            let z0 = m.objs[0].pos[2];
            for k in 0..4 {
                assert!(m.hold(id, (i3, [at[0], at[1], base])));
                m.stood(id, &own, 0.0);
                m.carry_to(id, (i3, [at[0], at[1], base + 0.1]));
                m.carry_to(id, (i3, [at[0] - 0.002, at[1], base + 0.006]));
                m.release_on(id, &own, 0.0);
                assert!((m.objs[0].pos[2] - z0).abs() < 0.003, "{base} {k}: {} {z0}", m.objs[0].pos[2]);
            }
        }
        // 고리 옆에 붙은 1 cm 높이 종이띠(실물 name_1225: 테이프가 이것을 딛고 12 mm 떠 있었음): 한쪽에만 닿은 것은 받침이 아님. 테이프보다 좁은 판이라도
        // 가운데 밑까지 들어간 것은 받침
        for (edge, want) in [(0.040, 0.0), (0.030, 0.0), (-0.012, 0.010)] {
            let scene: Vec<V3> = plane([0.2, 0.0], [0.5, 0.4], 0.0).into_iter().chain(plane([0.2 + edge + 0.05, 0.0], [0.1, 0.3], 0.010)).collect();
            let mut m = Memory::new(0.006, 0.02);
            let ring: Vec<(V3, [u8; 3])> = (0..160).flat_map(|i| (0..12).map(move |z| { let (s, k) = (i as f64 * std::f64::consts::TAU / 160.0).sin_cos(); ([0.1 + 0.044 * k, 0.1 + 0.044 * s, 0.002 + 0.004 * z as f64], [200u8; 3]) })).collect();
            for t in 0..6 {
                m.n_seg += 1;
                m.update(0.9, &ring, 0.3, t as f64, 1, || maps::Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, None, None);
            }
            let (id, z0) = (m.objs[0].id, m.objs[0].pos[2]);
            assert!(m.hold(id, (i3, [0.1, 0.1, 0.0])));
            m.stood(id, &scene, 0.0);
            m.carry_to(id, (i3, [0.2, 0.0, 0.006]));
            m.release_on(id, &scene, 0.0);
            let z = m.objs[0].pos[2] - z0;
            assert!((z - want).abs() < 0.003, "띠가 가운데에서 {edge}: {z}");
        }
        // 책 옆에 붙여 놓아도 책 높이로 튀어 오르지 않음
        let (_, z) = put([0.2, 0.0], 0.0, [0.2, 0.105], 0.002);
        assert!(z.abs() < 0.003, "책 옆: {z}");
    }

    #[test]
    fn the_move_target_is_held_not_the_nearest() {
        // 실물 wrong_held_1222: move 는 치약 O6 (319, 68) 을 옮겼는데 쥔 자리 둘레에서 테이프 O8 (335, 185) 을 쥔 것으로 봄.
        // 옮기라고 받은 id 가 오면(GRASP_MEM_ID) 그 물체(집게 끝 10 cm 안)를 쥐고, 너무 멀면 가장 가까운 것으로
        let mut m = Memory::new(0.006, 0.04);
        let tube = seen(&mut m, [0.319, 0.068, 0.009], [0.075, 0.030, 0.018], 14);
        let tape = seen(&mut m, [0.335, 0.185, 0.033], [0.080, 0.080, 0.049], 14);
        let tip = [0.300, 0.120, 0.030];
        assert_eq!(grab_for(&mut m, &tip, tube).unwrap().0, tube);
        assert_eq!(grab_for(&mut m, &tip, slam::stream::GRASP_ANY).unwrap().0, tape);
        assert_eq!(grab_for(&mut m, &[0.33, 0.24, 0.03], tube).unwrap().0, tape, "10 cm 넘게 먼 지정 물체는 쓰지 않음");
        // 표시 없는 스트림의 번호(시뮬 장면 차례)는 기억 id 로 쓰지 않음
        let g = slam::stream::Grasp { id: 3, t: [0.0; 12] };
        assert_eq!(mem_grasp(g, 0).id, slam::stream::GRASP_ANY);
        assert_eq!(mem_grasp(g, slam::stream::GRASP_MEM_ID).id, 3);
    }

    #[test]
    #[allow(clippy::field_reassign_with_default)]
    fn a_grasp_is_found_by_time_and_without_a_viewer() {
        let _g = HOLD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // 받는 쪽이 두 쥠을 다 지나간 뒤에 첫 쥠의 장면을 처리(빠른 재생), 자세를 내보내는 뷰어는 없음
        use slam::stream::{GRASP_ANY, Grasp};
        let i3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        HOLD_SEEN.lock().unwrap().clear();
        let mut sf = stream::StreamFrame::default();
        sf.r = i3;
        for (t, x) in [(1.0, None), (2.0, Some(0.1)), (3.0, Some(0.2)), (4.0, None), (5.0, Some(0.5)), (6.0, None)] {
            sf.t = t;
            sf.grasp = x.map(|x: f32| Grasp { id: GRASP_ANY, t: [1.0, 0.0, 0.0, x, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.3] });
            track_hold(&sf);
        }
        let at = |t: f64| holds_at(t, 0, &i3, 0.1).last().map(|h| (h.n, (h.first.1[0] * 10.0).round(), (h.last.1[0] * 10.0).round(), (h.last.1[2] * 10.0).round()));
        assert_eq!((at(1.5), at(2.5), at(4.5), at(9.0)), (None, Some((1, 1.0, 2.0, 2.0)), Some((1, 1.0, 2.0, 2.0)), Some((2, 5.0, 5.0, 2.0))));
        // 실물 moved_1225(서보 기록 1798146562586): 턱은 1.15 초에 물었고 쥠은 0.24 초 뒤, 집게가 68 mm 들린 다음에야 실린다
        let up = [(1.09, 1402, 3.8), (1.15, 1353, 6.7), (1.21, 1353, 12.8), (1.27, 1352, 30.6), (1.33, 1352, 53.3), (1.39, 1352, 75.0), (1.45, 1352, 91.5)];
        for (mem_id, first) in [(true, 6.7), (false, 75.0)] {
            HOLD_SEEN.lock().unwrap().clear();
            BEFORE.lock().unwrap().clear();
            for (t, tick, z) in up {
                (sf.t, sf.p[2]) = (t, z * 1e-3 + 0.3);
                sf.joints = vec![0.0, 0.0, 0.0, 0.0, 0.0, tick as f32 * std::f32::consts::TAU / 4096.0];
                sf.flags = if mem_id { slam::stream::GRASP_MEM_ID } else { 0 };
                sf.grasp = (t > 1.38).then_some(Grasp { id: 3, t: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, -0.3] });
                track_hold(&sf);
            }
            let h = *HOLD_SEEN.lock().unwrap().back().unwrap();
            assert!((h.first.1[2] * 1e3 - first).abs() < 0.1 && (h.last.1[2] * 1e3 - 91.5).abs() < 0.1, "{:?} {:?}", h.first.1, h.last.1);
        }
        HOLD_SEEN.lock().unwrap().clear();
    }

    #[test]
    fn held_object_follows_a_carry_between_processed_frames() {
        // 실물 held_no_follow_1222: 테이프 O6 (292, 220) → (350, 170). 처리한 장면은 쥔 장면(627.12)과 놓은 장면(629.19)뿐이라 옮기는 동안의
        // 장면이 없음: 놓을 때 받은 장면에서 본 이 쥠의 마지막 자세로 옮겨야 함
        let mut m = Memory::new(0.006, 0.04);
        let tape = seen(&mut m, [0.292, 0.220, 0.024], [0.080, 0.080, 0.049], 14);
        let i3: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let o = m.objs.iter().find(|o| o.id == tape).unwrap().pos;
        // 물체 틀 → 카메라: 물체가 카메라 앞 10 cm
        let g = slam::stream::Grasp { id: tape, t: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.1] };
        let cam0 = [o[0], o[1], o[2] - 0.1];
        let to = [o[0] + 0.058, o[1] - 0.050, o[2]];
        let s0 = HoldSeen { n: 1, t0: 0.0, t1: 0.0, open: true, want: tape, first: (i3, o), last: (i3, [o[0] + 0.01, o[1], o[2]]), link: None };
        let (mut carry, mut grip, mut done, mut depth) = (None, None, 0, Depth::default());
        hold_frame(&mut carry, &mut grip, &mut done, Some(&g), Some(s0), &i3, &cam0, &mut m, &mut depth, [1.0, 1.0, 0.0, 0.0], 1, &mut Under { pts: None, floor: 0.0 }, &[]);
        assert_eq!(carry.as_ref().map(|c| c.id), Some(tape));
        // 다음 처리 장면: 집게가 벌어져 쥔 물체 없음, 받은 장면은 그 사이 옮긴 끝 자세까지 봄
        let s1 = HoldSeen { open: false, last: (i3, to), ..s0 };
        assert!(hold_frame(&mut carry, &mut grip, &mut done, None, Some(s1), &i3, &[0.0, 0.0, 0.3], &mut m, &mut depth, [1.0, 1.0, 0.0, 0.0], 1, &mut Under { pts: None, floor: 0.0 }, &[]));
        let p = m.objs.iter().find(|o| o.id == tape).unwrap().pos;
        assert!((p[0] - to[0]).abs() < 0.005 && (p[1] - to[1]).abs() < 0.005, "놓은 자리 {p:?}, 기대 {to:?}");
        // 다음 쥠은 처리한 장면 사이에 시작하고 끝남(실물 rl on place 2026-12-24): 쥔 장면을 하나도 처리하지 않아도 옮긴다, 한 번만
        let back = HoldSeen { n: 2, open: false, first: (i3, to), last: (i3, o), ..s0 };
        for moves in [true, false] {
            let put = hold_frame(&mut carry, &mut grip, &mut done, None, Some(back), &i3, &[0.0, 0.0, 0.3], &mut m, &mut depth, [1.0, 1.0, 0.0, 0.0], 1, &mut Under { pts: None, floor: 0.0 }, &[]);
            let p = m.objs.iter().find(|o| o.id == tape).unwrap().pos;
            assert!(put == moves && (p[0] - o[0]).abs() < 0.005 && (p[1] - o[1]).abs() < 0.005, "{put} {p:?}, 기대 {o:?}");
        }
    }

    /// 정해진 moved 를 실은 스트림(바이트로 쓰고 읽음)을 쥠 · 물리 · 깊이 지우기 · 뷰어에 낼 자세까지 장면 차례대로 넣는다
    struct Desk {
        m: Memory,
        track: ride::Track,
        riders: ride::Riders,
        carry: Option<Carry>,
        grip: Option<Unmatched>,
        done: u64,
        quicks: ride::Quicks,
        /// 물리가 지도를 읽은 때 · 지도를 지운 때
        base: f64,
        from: f64,
        seen: Option<ride::Seen>,
    }
    const I3: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    /// 책상 위 1 m 에서 내려다보는 카메라(64 × 64, 화소 = 책상 10 mm): 깊이는 모두 책상(z = 0)
    const LOOK_R: M3 = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];
    const LOOK_P: V3 = [0.32, 0.0, 1.0];
    impl Desk {
        fn new(m: Memory) -> Desk {
            HOLD_SEEN.lock().unwrap().clear();
            BEFORE.lock().unwrap().clear();
            Desk { m, track: Default::default(), riders: Default::default(), carry: None, grip: None, done: 0, quicks: Default::default(), base: 0.5, from: f64::NEG_INFINITY, seen: None }
        }
        fn at(&self, id: u32) -> &maps::Obj {
            self.m.objs.iter().find(|o| o.id == id).unwrap()
        }
        /// 처음에 c 에 있던(물체 틀 = 그때 세계) 점이 지금 있는 자리
        fn spot(&self, id: u32, c: V3) -> V3 {
            let p = self.at(id).pose;
            add(&mv(&p.0, &c), &p.1)
        }
        fn moved(&self, moved: &[(u32, ride::Pose, bool)]) -> Vec<slam::stream::Moved> {
            moved.iter().map(|(id, p, still)| slam::stream::Moved { id: *id, r: std::array::from_fn(|i| p.0[i / 3][i % 3]), t: p.1, still: *still, base_t: self.base }).collect()
        }
        /// 집게 틀(축은 세계 축, 자리 p) → 카메라
        fn grasp((id, p): (u32, V3)) -> slam::stream::Grasp {
            let (r, c) = (transpose(&LOOK_R), mv(&transpose(&LOOK_R), &sub(&p, &LOOK_P)));
            slam::stream::Grasp { id, t: std::array::from_fn(|i| if i % 4 == 3 { c[i / 4] } else { r[i / 4][i % 4] } as f32) }
        }
        /// 받는 스레드의 몫(쥠 · 물리의 움직임)
        fn receive(&mut self, sf: &mut stream::StreamFrame) {
            track_hold(sf);
            sf.rides = self.track.see(sf.t, &sf.moved, grip_pose(sf), self.from);
        }
        /// 받기만 하고 처리하지 않은 장면
        fn skipped(&mut self, t: f64, hand: Option<(u32, V3)>, moved: &[(u32, ride::Pose, bool)]) {
            let mut sf = stream::StreamFrame::default();
            (sf.t, sf.r, sf.p, sf.flags) = (t, LOOK_R, LOOK_P, slam::stream::GRASP_MEM_ID);
            (sf.grasp, sf.moved) = (hand.map(Self::grasp), self.moved(moved));
            self.receive(&mut sf);
        }
        /// 장면 하나. 답: (남은 깊이, 뷰어에 바로 낸 자세들)
        fn frame(&mut self, t: f64, hand: Option<(u32, V3)>, moved: &[(u32, ride::Pose, bool)]) -> (Depth, Vec<ride::Quick>) {
            use slam::stream::{GRASP_MEM_ID, OutFrame};
            let grasp = hand.map(Self::grasp);
            let f = OutFrame {
                t, width: 64, height: 64, fx: 100.0, fy: 100.0, cx: 32.0, cy: 32.0, color: vec![0; 64 * 64 * 3], color_is_rgb: true, depth: vec![1000u16; 64 * 64].into(),
                pose: std::array::from_fn(|i| if i % 4 == 3 { LOOK_P[i / 4] } else { LOOK_R[i / 4][i % 4] }), flags: GRASP_MEM_ID, grasp, moved: self.moved(moved), ..Default::default()
            };
            let mut b = slam::stream::encode_header(&f);
            b.extend(&f.color);
            b.extend(f.depth.iter().flat_map(|d| d.to_le_bytes()));
            let path = std::env::temp_dir().join(format!("pam_ride_{}.mmf", std::process::id()));
            std::fs::write(&path, b).unwrap();
            let mut sf = stream::StreamReader::open(path.to_str().unwrap()).next().unwrap();
            let _ = std::fs::remove_file(&path);
            self.receive(&mut sf);
            // 뷰어 길은 앞 장면까지 처리한 지도를 본다. 집게 링크는 쥔 자리(축은 세계 축)
            let seen = self.seen.take().unwrap_or_else(|| ride::Seen::of(&self.m, &self.riders, t - 1.0));
            let since = HOLD_SEEN.lock().unwrap().back().map_or(f64::MIN, |h| h.t0);
            let q = self.quicks.step(&sf.rides, &seen, &I3, 0.0, hand.map(|h| (I3, h.1)).as_ref(), hand.map(|h| h.0), since, t).to_vec();
            let mut depth = Depth::Raw { d: std::mem::take(&mut sf.depth), per_m: 1000.0, model: false };
            let k = [100.0, 100.0, 32.0, 32.0];
            self.m.clock = t;
            let holds = holds_at(t, self.done, &I3, 0.0);
            hold_frame(&mut self.carry, &mut self.grip, &mut self.done, sf.grasp.as_ref(), holds.last().copied(), &sf.r, &sf.p, &mut self.m, &mut depth, k, 64, &mut Under { pts: None, floor: 0.0 }, &sf.rides);
            ride_frame(&mut self.riders, &sf.rides, self.carry.as_ref(), (&I3, 0.0), (&sf.r, &sf.p), &mut self.m, &mut depth, k, 64, &mut Under { pts: None, floor: 0.0 });
            self.riders.note(&self.m, t);
            self.seen = Some(ride::Seen::of(&self.m, &self.riders, t));
            (depth, q)
        }
        /// 뷰어에 낸 자세로 본, 처음에 c 에 있던 점의 자리(쥔 것은 집게 자리 hand 에 얹음)
        fn drawn(q: &[ride::Quick], id: u32, c: V3, hand: V3) -> Option<(u32, V3)> {
            let q = q.iter().find(|q| q.id == id)?;
            let p = add(&mv(&q.pose.0, &c), &q.pose.1);
            Some((q.flags, if q.flags & ride::IN_GRIP != 0 { add(&p, &hand) } else { p }))
        }
    }
    /// 점 c 둘레로 축 a 를 따라 deg 돌리고 d 만큼 옮김(축: 0 = x, 1 = y)
    fn tip(c: V3, a: usize, deg: f64, d: V3) -> ride::Pose {
        let (s, k) = deg.to_radians().sin_cos();
        let r = if a == 1 { [[k, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, k]] } else { [[1.0, 0.0, 0.0], [0.0, k, -s], [0.0, s, k]] };
        (r, add(&sub(&c, &mv(&r, &c)), &d))
    }
    fn slide(x: f64) -> ride::Pose {
        (I3, [x, 0.0, 0.0])
    }
    fn close(a: &V3, b: &V3, tol: f64) -> bool {
        norm(&sub(a, b)) < tol
    }
    /// 책상 자리 (x, y) 의 깊이가 남아 있나
    fn desk_seen(d: &Depth, x: f64, y: f64) -> bool {
        let (u, v) = (((x - LOOK_P[0]) * 100.0 + 32.0).round() as usize, (32.0 - (y - LOOK_P[1]) * 100.0).round() as usize);
        d.at(v * 64 + u) > 0.0
    }
    fn block(m: &mut Memory, x: f64, y: f64) -> u32 {
        seen(m, [x, y, 0.015], [0.040, 0.040, 0.030], 14)
    }

    #[test]
    fn carried_dropped_and_toppled() {
        let _g = HOLD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use ride::{BY_PHYSICS, IN_GRIP, STILL};
        let mut m = Memory::new(0.006, 0.04);
        // 키 10 cm 상자와 멀리 있는 상자
        let c = [0.20, 0.0, 0.050];
        let tall = seen(&mut m, c, [0.030, 0.030, 0.100], 14);
        let far = block(&mut m, 0.50, -0.20);
        let mut d = Desk::new(m);
        let hand = |x: f64, y: f64, z: f64| [0.20 + x, y, 0.050 + z];
        d.frame(1.0, None, &[]);
        // 쥐기 직전 턱에 밀린 몫부터 물리가 냄
        d.frame(2.0, None, &[(tall, slide(0.004), false)]);
        assert!(close(&d.spot(tall, c), &[0.204, 0.0, 0.050], 1e-9) && d.at(tall).state == "seen" && d.at(tall).carry.is_some());
        d.frame(3.0, Some((tall, hand(0.0, 0.0, 0.0))), &[(tall, slide(0.004), false)]);
        assert!(d.at(tall).state == "held" && close(&d.spot(tall, c), &[0.204, 0.0, 0.050], 1e-9), "쥐는 순간 턱이 앉히는 몫은 물리가 이미 냈다");
        // 듦: 손 안에서 5° 기울고 집게(굳은 몸)보다 6 mm 처짐
        let h = hand(0.10, 0.05, 0.086);
        let (dep, q) = d.frame(4.0, Some((tall, h)), &[(tall, tip(c, 1, 5.0, [0.10, 0.05, 0.080]), false)]);
        assert!(close(&d.spot(tall, c), &[0.30, 0.05, 0.130], 1e-9) && (d.at(tall).pose.0[0][0] - 5f64.to_radians().cos()).abs() < 1e-9);
        let (flags, p) = Desk::drawn(&q, tall, c, h).unwrap();
        assert!(flags == IN_GRIP | BY_PHYSICS && close(&p, &[0.30, 0.05, 0.130], 1e-9), "{flags} {p:?}");
        // 있던 자리의 책상 깊이는 지워지고, 먼 자리는 그대로
        assert!(!desk_seen(&dep, 0.20, 0.0) && desk_seen(&dep, 0.50, 0.20));
        // 놓음: 떨어지며 넘어진다. 멈출 때까지 따라가고 관측에서 빠져 있음
        let (_, q) = d.frame(5.0, None, &[(tall, tip(c, 1, 50.0, [0.12, 0.05, 0.0]), false)]);
        assert!(d.carry.is_none() && d.at(tall).carry.is_some() && d.at(tall).settle.is_none() && close(&d.spot(tall, c), &[0.32, 0.05, 0.050], 1e-9));
        assert_eq!(Desk::drawn(&q, tall, c, h).unwrap().0, BY_PHYSICS);
        let (dep, q) = d.frame(6.0, None, &[(tall, tip(c, 1, 90.0, [0.13, 0.05, -0.035]), true)]);
        let o = d.at(tall);
        assert!(o.state == "seen" && o.carry.is_none() && o.settle.is_some() && o.pose_by == BY_PHYSICS | STILL, "카메라 확인을 기다림");
        assert_eq!(Desk::drawn(&q, tall, c, h).unwrap().0, BY_PHYSICS | STILL);
        // 누운 그대로: 똑바로 세우지 않는다
        assert!((o.pose.0[0][2] - 1.0).abs() < 1e-9 && close(&d.spot(tall, c), &[0.33, 0.05, 0.015], 1e-9), "{:?}", o.pose);
        assert!(o.extent[0] > 0.08 && o.extent[2] < 0.04, "{:?}", o.extent);
        assert!(desk_seen(&dep, 0.20, 0.0), "멈춘 뒤에는 다시 봄");
        assert!(d.at(far).pose == maps::HERE && d.at(far).pose_ver == 0 && d.m.objs.len() == 2);
    }

    #[test]
    fn a_roll_let_go_rolls_until_it_stops() {
        let _g = HOLD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // 옆으로 누운 원기둥(지름 40 mm, y 축으로 누움)이 x 쪽으로 구름: 굴러간 거리 = 반지름 × 돈 각
        let mut m = Memory::new(0.006, 0.02);
        let c = [0.20, 0.0, 0.020];
        let pts: Vec<(V3, [u8; 3])> = (0..60).flat_map(|i| (0..20).map(move |j| { let (s, k) = (i as f64 * std::f64::consts::TAU / 60.0).sin_cos(); ([c[0] + 0.020 * k, -0.030 + 0.003 * j as f64, c[2] + 0.020 * s], [200u8; 3]) })).collect();
        for t in 0..14 {
            m.n_seg += 1;
            m.update(0.9, &pts, 0.3, t as f64, 1, || maps::Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, None, None);
        }
        let id = m.objs[0].id;
        let mut d = Desk::new(m);
        let roll = |deg: f64| tip(c, 1, deg, [0.020 * deg.to_radians(), 0.0, 0.0]);
        let mut last = c[0];
        for i in 1..=12 {
            // 한 장면에 60°: 반 바퀴 넘게 돌아도 돈 차례대로 이어짐
            let (dep, q) = d.frame(i as f64, None, &[(id, roll(60.0 * i as f64), i == 12)]);
            let x = d.spot(id, c)[0];
            assert!((x - last - 0.020 * 60f64.to_radians()).abs() < 1e-9, "{i}");
            last = x;
            let (_, p) = Desk::drawn(&q, id, c, [0.0; 3]).unwrap();
            assert!(close(&p, &d.spot(id, c), 1e-9));
            let low = d.at(id).cells.values().map(|v| v.sum[2] as f64 / v.n as f64).fold(f64::MAX, f64::min);
            assert!(low.abs() < 0.004, "{i}: 책상에서 뜨거나 박힘 {low}");
            assert_eq!(desk_seen(&dep, 0.20, 0.0), i == 12);
        }
        let o = d.at(id);
        assert!(o.carry.is_none() && o.settle.is_some() && (last - 0.20 - 0.2513).abs() < 1e-3, "두 바퀴 = 251 mm: {last}");
        let (now, body) = (o.cells.len() as f64, o.body.as_ref().unwrap().cells.len() as f64);
        assert!((now / body - 1.0).abs() < 0.3, "돌아도 칸이 새지 않음: {body} → {now}");
    }

    #[test]
    fn a_pushed_neighbour_moves_and_keeps_what_the_camera_says() {
        let _g = HOLD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut m = Memory::new(0.006, 0.04);
        let (a, b, far) = (block(&mut m, 0.20, 0.0), block(&mut m, 0.40, 0.10), block(&mut m, 0.50, -0.20));
        let (ca, cb) = ([0.20, 0.0, 0.015], [0.40, 0.10, 0.015]);
        let mut d = Desk::new(m);
        let hand = |x: f64| Some((a, [0.20 + x, 0.10, 0.015]));
        d.frame(1.0, Some((a, [0.20, 0.0, 0.015])), &[]);
        let at = |x: f64| (I3, [x, 0.10, 0.0]);
        // 쥔 것이 옆 물체를 밂: 둘 다 한 장면에
        for (t, x) in [(2.0, 0.14), (3.0, 0.16), (4.0, 0.18)] {
            let (_, q) = d.frame(t, hand(x), &[(a, at(x), false), (b, slide(x - 0.15), false)]);
            assert!(close(&d.spot(a, ca), &[0.20 + x, 0.10, 0.015], 1e-9) && close(&d.spot(b, cb), &[0.25 + x, 0.10, 0.015], 1e-9));
            assert!(d.at(b).state == "seen" && d.at(b).carry.is_some());
            assert!(close(&Desk::drawn(&q, b, cb, [0.0; 3]).unwrap().1, &d.spot(b, cb), 1e-9), "뷰어도 함께");
        }
        d.frame(5.0, None, &[(a, at(0.18), true), (b, slide(0.03), true)]);
        assert!([a, b].iter().all(|&i| d.at(i).carry.is_none() && d.at(i).settle.is_some() && d.at(i).state == "seen"));
        // 멈춘 채 계속 실려 와도(조금씩 흘러도), 그 사이 카메라가 고친 자리와 맞추기를 건드리지 않는다
        let fixed = maps::compose(&slide(0.01), &d.at(b).pose);
        d.m.ride_to(b, fixed);
        for i in 0..20 {
            d.frame(6.0 + 0.5 * i as f64, None, &[(a, at(0.18), true), (b, slide(0.03 + 0.00025 * i as f64), true)]);
            assert!(d.at(b).pose == fixed && d.at(b).carry.is_none() && d.at(b).settle.is_some(), "{i}");
        }
        // 다시 밀리면 고친 자리에서 그만큼만
        d.frame(20.0, None, &[(a, at(0.18), true), (b, slide(0.06), false)]);
        assert!((d.at(b).pose.1[0] - fixed.1[0] - 0.02525).abs() < 0.006 && d.at(b).carry.is_some(), "{:?}", d.at(b).pose);
        // 목록에서 빠지면(물리가 끊김) 그 자리에
        d.frame(21.0, None, &[]);
        assert!(d.at(b).carry.is_none() && d.at(b).settle.is_some() && d.at(far).pose_ver == 0 && d.m.objs.len() == 3);
    }

    #[test]
    fn moves_between_processed_frames_and_a_lost_physics_still_end_on_the_desk() {
        let _g = HOLD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let c = [0.20, 0.0, 0.015];
        // 처리하지 않은 장면들에서 밀리고 멈춤: 다음 처리 장면이 마지막 자세를 받는다
        let mut m = Memory::new(0.006, 0.04);
        let id = block(&mut m, 0.20, 0.0);
        let mut d = Desk::new(m);
        for (t, x, still) in [(1.0, 0.05, false), (1.1, 0.10, false), (1.2, 0.12, true)] {
            d.skipped(t, None, &[(id, slide(x), still)]);
        }
        d.frame(1.3, None, &[]);
        assert!(close(&d.spot(id, c), &[0.32, 0.0, 0.015], 1e-9) && d.at(id).carry.is_none() && d.m.settling());
        // 들고 가다 물리가 끊김: 마지막 자세에서 집게에 굳은 몸으로 이어지고, 놓으면 물리 없을 때처럼 책상에 선다
        let mut m = Memory::new(0.006, 0.04);
        let id = block(&mut m, 0.20, 0.0);
        let mut d = Desk::new(m);
        let hand = |x: f64, z: f64| [0.20 + x, 0.0, 0.015 + z];
        d.frame(1.0, Some((id, hand(0.0, 0.0))), &[]);
        d.frame(2.0, Some((id, hand(0.0, 0.05))), &[(id, (I3, [0.01, 0.0, 0.05]), false)]);
        for (t, x, z) in [(3.0, 0.0, 0.05), (4.0, 0.10, 0.02)] {
            let (_, q) = d.frame(t, Some((id, hand(x, z))), &[]);
            let want = [0.21 + x, 0.0, 0.015 + z];
            assert!(close(&d.spot(id, c), &want, 1e-6), "{:?}", d.spot(id, c));
            let (flags, p) = Desk::drawn(&q, id, c, hand(x, z)).unwrap();
            assert!(flags == ride::IN_GRIP && close(&p, &want, 1e-6), "뷰어도 손 안의 마지막 자세에서: {flags} {p:?}");
        }
        d.frame(5.0, None, &[]);
        assert!(close(&d.spot(id, c), &[0.31, 0.0, 0.015], 3e-3) && d.at(id).state == "seen" && d.at(id).carry.is_none(), "{:?}", d.spot(id, c));
        // 놓은 뒤 멈추기 전에 끊겨도 책상 위에
        let p = d.spot(id, c);
        d.frame(6.0, Some((id, p)), &[(id, (I3, [0.0, 0.0, 0.03]), false)]);
        d.frame(7.0, None, &[(id, (I3, [0.0, 0.0, 0.02]), false)]);
        assert!(d.at(id).state == "held");
        d.frame(8.0, None, &[]);
        assert!(d.at(id).state == "seen" && d.at(id).carry.is_none() && (d.spot(id, c)[2] - 0.015).abs() < 3e-3, "{:?}", d.spot(id, c));
    }

    /// 카메라가 아직 못 본 물체를 또 밀면 물리는 옛 기준에서 이어 센다: 앞서 옮긴 만큼을 두 번 더하지 않는다
    #[test]
    fn a_second_push_before_the_camera_looks_is_not_added_twice() {
        let _g = HOLD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let c = [0.20, 0.0, 0.015];
        let mut m = Memory::new(0.006, 0.04);
        let id = block(&mut m, 0.20, 0.0);
        let mut d = Desk::new(m);
        d.frame(1.0, None, &[(id, slide(0.12), true)]);
        // 앞 움직임이 잊힌(KEEP_S) 뒤여도
        for (t, x) in [(3.0, 0.15), (60.0, 0.18)] {
            d.frame(t - 1.0, None, &[]);
            let (_, q) = d.frame(t, None, &[(id, slide(x), true)]);
            assert!(close(&d.spot(id, c), &[0.20 + x, 0.0, 0.015], 1e-9), "{t}: {:?}", d.spot(id, c));
            assert!(close(&Desk::drawn(&q, id, c, [0.0; 3]).unwrap().1, &d.spot(id, c), 1e-9), "뷰어도");
        }
    }

    #[test]
    fn a_new_physics_world_counts_from_where_the_object_is() {
        let _g = HOLD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let c = [0.20, 0.0, 0.015];
        // 앞 세계가 멈춘 바로 다음 장면에 새 세계(기준 시각이 바뀜)의 3 mm: 3 mm 만 간다. 앞 세계가 멈추기 전이어도
        for still in [true, false] {
            let mut m = Memory::new(0.006, 0.04);
            let id = block(&mut m, 0.20, 0.0);
            let mut d = Desk::new(m);
            d.frame(1.0, None, &[(id, slide(0.12), still)]);
            d.base = 1.5;
            let (_, q) = d.frame(2.0, None, &[(id, slide(0.003), false)]);
            assert!(close(&d.spot(id, c), &[0.323, 0.0, 0.015], 1e-9) && d.at(id).carry.is_some(), "{still}: {:?}", d.spot(id, c));
            assert!(close(&Desk::drawn(&q, id, c, [0.0; 3]).unwrap().1, &d.spot(id, c), 1e-9));
            // 멈춘 채 다시 쥐고 옮김: 굳은 몸으로 간 몫과 물리가 낸 몫을 겹쳐 세지 않는다
            d.frame(3.0, None, &[(id, slide(0.003), true)]);
            let p = d.spot(id, c);
            d.frame(4.0, Some((id, p)), &[(id, slide(0.003), true)]);
            d.frame(5.0, Some((id, add(&p, &[0.03, 0.0, 0.0]))), &[(id, slide(0.003), true)]);
            assert!(close(&d.spot(id, c), &[0.353, 0.0, 0.015], 1e-6), "물리가 아직 모르는 쥠: 굳은 몸으로 {:?}", d.spot(id, c));
            d.frame(6.0, Some((id, add(&p, &[0.05, 0.0, 0.0]))), &[(id, slide(0.053), false)]);
            assert!(close(&d.spot(id, c), &[0.373, 0.0, 0.015], 1e-6), "{:?}", d.spot(id, c));
        }
        // 물리가 지도를 읽은 뒤 카메라가 물체를 9 mm 고침: 쥔 물체는 물리가 읽은 자리에서 센다(넘어지면 옆 9 mm 가 높이 9 mm 가 된다)
        let mut m = Memory::new(0.006, 0.04);
        let id = block(&mut m, 0.20, 0.0);
        let mut d = Desk::new(m);
        d.frame(1.0, None, &[]);
        d.base = 1.0;
        d.m.clock = 2.0;
        d.m.ride_to(id, (I3, [0.0, 0.009, 0.0]));
        d.frame(2.0, None, &[]);
        d.frame(3.0, Some((id, [0.20, 0.009, 0.015])), &[]);
        d.frame(4.0, Some((id, [0.20, 0.009, 0.115])), &[(id, tip(c, 0, 90.0, [0.0, 0.0, 0.10]), false)]);
        assert!(close(&d.spot(id, c), &[0.20, 0.0, 0.115], 1e-9), "{:?}", d.spot(id, c));
    }

    #[test]
    fn a_cleared_map_and_joined_records_take_only_their_own_moves() {
        let _g = HOLD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // 지도를 지운 뒤에도 팔 쪽은 옛 변환을 싣는다: 같은 번호의 새 물체는 움직이지 않는다. 지운 뒤 읽은 지도의 것은 받는다
        let mut m = Memory::new(0.006, 0.04);
        let id = block(&mut m, 0.20, 0.0);
        let mut d = Desk::new(m);
        d.from = 10.0;
        let (_, q) = d.frame(11.0, None, &[(id, tip([0.2, 0.0, 0.0], 1, 90.0, [0.1, 0.0, 0.1]), true)]);
        assert!(d.at(id).pose_ver == 0 && d.at(id).carry.is_none() && q.is_empty());
        d.base = 10.5;
        d.frame(12.0, None, &[(id, slide(0.02), false)]);
        assert!((d.at(id).pose.1[0] - 0.02).abs() < 1e-9);
        // 물리가 지도를 읽은 뒤 두 기록이 하나로: 없어진 번호로 온 움직임은 남은 물체의 것
        let mut m = Memory::new(0.006, 0.04);
        let (keep, gone) = (block(&mut m, 0.20, 0.0), block(&mut m, 0.225, 0.0));
        assert!(m.join(keep, gone));
        let mut d = Desk::new(m);
        d.frame(1.0, None, &[]);
        let (_, q) = d.frame(2.0, None, &[(gone, slide(0.03), false)]);
        assert!((d.at(keep).pose.1[0] - 0.03).abs() < 1e-9 && q.iter().any(|q| q.id == keep));
    }

    #[test]
    fn a_forgotten_move_is_set_down_first() {
        let _g = HOLD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // 시각이 거꾸로 감(이어 부은 스트림) · 처리가 30 초 넘게 밀려 끝을 못 봄
        for late in [false, true] {
            let mut m = Memory::new(0.006, 0.04);
            let id = block(&mut m, 0.20, 0.0);
            let mut d = Desk::new(m);
            d.frame(100.0, None, &[(id, slide(0.05), false)]);
            assert!(d.at(id).carry.is_some());
            if late {
                d.skipped(100.1, None, &[]);
                d.frame(140.0, None, &[]);
            } else {
                d.frame(1.0, None, &[]);
            }
            let o = d.at(id);
            assert!(o.carry.is_none() && o.state == "seen" && o.settle.is_some() && close(&d.spot(id, [0.20, 0.0, 0.015]), &[0.25, 0.0, 0.015], 1e-9), "{late}");
        }
    }

    #[test]
    fn physics_cut_between_processed_frames_leaves_the_object_in_the_hand() {
        let _g = HOLD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let c = [0.20, 0.0, 0.015];
        let hand = |x: f64| [0.20 + x, 0.0, 0.065];
        let up = |x: f64| (I3, [x, 0.0, 0.05]);
        // 물리가 손 안에서 10 mm 미끄러졌다고 한 뒤 끊기고, 집게는 처리 장면까지 12 cm 를 더 감
        let start = || {
            let mut m = Memory::new(0.006, 0.04);
            let id = block(&mut m, 0.20, 0.0);
            let mut d = Desk::new(m);
            d.frame(1.0, Some((id, c)), &[]);
            (d, id)
        };
        let (mut d, id) = start();
        d.frame(2.0, Some((id, hand(0.05))), &[(id, up(0.06), false)]);
        d.skipped(2.1, Some((id, hand(0.06))), &[(id, up(0.07), false)]);
        d.skipped(2.2, Some((id, hand(0.12))), &[]);
        let (_, q) = d.frame(2.6, Some((id, hand(0.18))), &[]);
        assert!(close(&d.spot(id, c), &[0.39, 0.0, 0.065], 1e-6), "{:?}", d.spot(id, c));
        assert!(close(&Desk::drawn(&q, id, c, hand(0.18)).unwrap().1, &d.spot(id, c), 1e-6), "뷰어도 같은 자리");
        d.frame(3.0, None, &[]);
        assert!(close(&d.spot(id, c), &[0.39, 0.0, 0.015], 3e-3) && d.at(id).pose_by == 0, "{:?}", d.spot(id, c));
        // 생겼다 끊기고 놓기까지 모두 한 틈에: 물리의 변환을 한 번 더 곱하지 않는다
        for after in [false, true] {
            let (mut d, id) = start();
            d.skipped(1.1, Some((id, hand(0.05))), &[(id, up(0.05), false)]);
            if after {
                d.skipped(1.2, Some((id, hand(0.10))), &[(id, up(0.10), false)]);
                d.skipped(1.3, None, &[(id, (I3, [0.10, 0.0, 0.02]), false)]);
            } else {
                d.skipped(1.2, Some((id, hand(0.10))), &[]);
            }
            d.skipped(1.4, None, &[]);
            d.frame(1.5, None, &[]);
            assert!(close(&d.spot(id, c), &[0.30, 0.0, 0.015], 3e-3) && d.at(id).state == "seen" && d.at(id).carry.is_none(), "{after}: {:?}", d.spot(id, c));
        }
    }

    #[test]
    fn a_falling_object_caught_again_is_the_one_in_the_hand() {
        let _g = HOLD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut m = Memory::new(0.006, 0.04);
        // 바로 옆(5 cm 안)에 다른 물체
        let (a, b) = (block(&mut m, 0.20, 0.0), block(&mut m, 0.245, 0.0));
        let c = [0.20, 0.0, 0.015];
        let mut d = Desk::new(m);
        let up = |z: f64| (I3, [0.0, 0.0, z]);
        d.frame(1.0, Some((a, c)), &[]);
        d.frame(2.0, Some((a, [0.20, 0.0, 0.055])), &[(a, up(0.04), false)]);
        d.frame(3.0, None, &[(a, up(0.02), false)]);
        d.frame(4.0, Some((a, [0.20, 0.0, 0.035])), &[(a, up(0.02), false)]);
        assert!(d.carry.as_ref().is_some_and(|c| c.id == a) && d.at(b).pose_ver == 0);
        d.frame(5.0, Some((a, [0.20, 0.0, 0.085])), &[(a, up(0.07), false)]);
        assert!(close(&d.spot(a, c), &[0.20, 0.0, 0.085], 1e-9) && d.at(b).pose_ver == 0, "{:?}", d.spot(a, c));
    }

    #[test]
    fn held_event_names_the_place_it_was_grasped_at() {
        // 실물 desk_tube_smear: 튜브가 놓인 높이는 10 mm 인데 held 와 moved 의 from 이 처리한 첫 장면의 들린 자리(56 mm)였다
        let mut m = Memory::new(0.006, 0.04);
        let id = seen(&mut m, [0.223, 0.063, 0.011], [0.075, 0.030, 0.018], 14);
        let i3: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let at = |m: &Memory| m.objs.iter().find(|o| o.id == id).unwrap().pos;
        let p0 = at(&m);
        let dir = std::env::temp_dir().join(format!("pam_held_event_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut ev = Events::new("desk");
        ev.step(&m, 1.0, &dir);
        m.hold(id, (i3, p0));
        m.carry_to(id, (i3, [p0[0] - 0.018, p0[1], p0[2] + 0.046]));
        ev.step(&m, 3.0, &dir);
        m.carry_to(id, (i3, [p0[0] + 0.058, p0[1], p0[2]]));
        m.release(id);
        ev.step(&m, 5.0, &dir);
        let _ = std::fs::remove_dir_all(&dir);
        let evs = ev.extra().1;
        let find = |k: &str| evs.as_array().unwrap().iter().find(|e| e["ev"] == k).unwrap_or_else(|| panic!("{k} 없음: {evs}")).clone();
        let near = |v: &serde_json::Value, p: &V3| (0..3).all(|k| (v[k].as_f64().unwrap() - p[k]).abs() < 0.002);
        assert!(near(&find("held")["pos"], &p0) && near(&find("moved")["from"], &p0), "{evs}");
    }

    #[test]
    fn paper_under_the_jaws_is_never_grabbed() {
        let mut m = Memory::new(0.006, 0.04);
        seen(&mut m, [0.300, 0.193, 0.008], [0.085, 0.080, 0.010], 6);
        assert!(grab(&mut m, &GRIP).is_none());
    }
}

#[cfg(test)]
mod floor_tests {
    /// 카메라 1.40 m: 바닥 점(1.40 ± 5 mm) 70 % + 의자 · 책상 윗면(0.4–0.9 m) 30 % → 1.40 m(칸 가장자리 1.44 가 아님)
    #[test]
    fn floor_drop_is_the_floor_not_the_bin_below() {
        let mut b: Vec<f64> = (0..700).map(|k| 1.395 + 0.01 * (k % 11) as f64 / 10.0).collect();
        b.extend((0..300).map(|k| 0.4 + 0.5 * (k as f64 / 300.0)));
        let h = super::floor_drop(&b);
        assert!((h - 1.40).abs() < 0.006, "{h}");
        // 바닥이 칸 경계(1.38 · 1.42)에 걸쳐도
        let b2: Vec<f64> = (0..500).map(|k| 1.415 + 0.01 * (k % 7) as f64 / 6.0).collect();
        assert!((super::floor_drop(&b2) - 1.42).abs() < 0.006);
        assert_eq!(super::floor_drop(&[0.1; 20]), 0.0);
    }
}

#[cfg(test)]
mod run_tests {
    use super::*;

    /// 물체(가운데 y 2 m, 바닥 위 0.3 m 상자)가 비친 화소를 마스크 하나로 주는 분할기
    struct OneBox;
    const W: usize = 320;
    const H: usize = 240;
    const FL: f64 = 240.0;
    /// 카메라: 바닥 위 1.4 m 에서 +y 를 보며 30° 숙임(열 = 카메라 x · y · z 의 세계 방향)
    fn cam() -> M3 {
        let (s, c) = 30f64.to_radians().sin_cos();
        [[1.0, 0.0, 0.0], [0.0, -s, c], [0.0, -c, -s]]
    }
    /// 화소 (u, v) 시선이 닿는 깊이와 물체인지. x: 카메라 x 자리
    fn hit(x: f64, u: usize, v: usize) -> (f64, bool) {
        let d = mv(&cam(), &[(u as f64 - W as f64 / 2.0) / FL, (v as f64 - H as f64 / 2.0) / FL, 1.0]);
        let o = [x, 0.0, 1.4];
        let (lo, hi) = ([-0.15, 1.85, 0.0], [0.15, 2.15, 0.3]);
        let (mut t0, mut t1) = (0.0f64, f64::INFINITY);
        for k in 0..3 {
            let (a, b) = ((lo[k] - o[k]) / d[k], (hi[k] - o[k]) / d[k]);
            (t0, t1) = (t0.max(a.min(b)), t1.min(a.max(b)));
        }
        if t0 < t1 { (t0, true) } else if d[2] < 0.0 { ((-1.4 / d[2]).min(8.0), false) } else { (8.0, false) }
    }
    impl seg::Segmenter for OneBox {
        fn infer(&mut self, _: &seg::SegIn, _: &mut seg::SegRaw) {}
        fn scratch(&mut self) -> &mut (seg::SegIn, seg::SegRaw) {
            unreachable!()
        }
        fn direct(&mut self, rgb: &[u8], w: usize, h: usize, _: &mut Option<ident::Feat>) -> Option<Vec<seg::Det>> {
            // 물체 화소는 빨강으로 칠해 둠
            let on: Vec<(usize, usize)> = (0..w * h).filter(|i| rgb[3 * i] == 200).map(|i| (i % w, i / w)).collect();
            let (x0, y0) = (on.iter().map(|p| p.0).min().unwrap(), on.iter().map(|p| p.1).min().unwrap());
            let (x1, y1) = (on.iter().map(|p| p.0).max().unwrap() + 1, on.iter().map(|p| p.1).max().unwrap() + 1);
            let mask = (y0..y1).flat_map(|y| (x0..x1).map(move |x| rgb[3 * (y * w + x)] == 200)).collect();
            Some(vec![seg::Det { cls: 0, score: 0.9, box_: [x0, y0, x1, y1].map(|v| v as i32), mask, id: 0 }])
        }
    }

    /// 카메라가 장면마다 x_at(번호) 자리에 있는 n 장 시퀀스를 폴더 d 에
    fn sequence(d: &Path, n: usize, x_at: impl Fn(usize) -> f64) {
        std::fs::create_dir_all(d.join("rgb")).unwrap();
        std::fs::create_dir_all(d.join("depth")).unwrap();
        let q = quat_of(&cam());
        let (mut frames, mut poses) = (String::from("frame,stamp_ns,rgb,depth,instance\n"), String::new());
        for i in 0..n {
            let x = x_at(i);
            let (mut rgb, mut dep) = (vec![90u8; W * H * 3], vec![0u16; W * H]);
            for v in 0..H {
                for u in 0..W {
                    let (z, on) = hit(x, u, v);
                    dep[v * W + u] = (z * 1000.0).round() as u16;
                    rgb[3 * (v * W + u)] = if on { 200 } else { 90 };
                }
            }
            image::save_buffer(d.join(format!("rgb/{i:06}.png")), &rgb, W as u32, H as u32, image::ColorType::Rgb8).unwrap();
            image::ImageBuffer::<image::Luma<u16>, _>::from_raw(W as u32, H as u32, dep).unwrap().save(d.join(format!("depth/{i:06}.png"))).unwrap();
            frames += &format!("{i},{},rgb/{i:06}.png,depth/{i:06}.png,\n", i as u64 * 500_000_000);
            poses += &format!("{} {x} 0 1.4 {} {} {} {}\n", 0.5 * i as f64, q[0], q[1], q[2], q[3]);
        }
        std::fs::write(d.join("frames.csv"), frames).unwrap();
        std::fs::write(d.join("poses.txt"), poses).unwrap();
        std::fs::write(d.join("intrinsics.json"), format!(r#"{{"width":{W},"height":{H},"fx":{FL},"fy":{FL},"cx":{},"cy":{}}}"#, W / 2, H / 2)).unwrap();
    }

    #[test]
    fn a_run_without_kept_frames_keeps_its_objects_when_the_floor_is_fixed() {
        // 장면 표 입력은 장면을 보관하지 않는다: 15 장 뒤 바닥 높이가 정해지고 다시 쌓기 때(REBUILD_EVERY_S)가 와도 물체는 같은 id 로 남아야 한다
        let d = std::env::temp_dir().join(format!("pam_run_floor_{}", std::process::id()));
        let out = d.join("out");
        sequence(&d, 40, |i| 0.01 * i as f64);
        let v = ["ondevice", "--tum", d.to_str().unwrap(), "--out", out.to_str().unwrap(), "--every", "1", "--no-drop", "--seg", "none", "--embed", "none", "--complete", "none", "--vit", "none"];
        let argv = common::cli::Argv::new(v.iter().map(|s| s.to_string()).collect());
        let a = args(&argv);
        run(&a, Box::new(OneBox), &mut LoopIo::new(&a, &argv));
        let csv = std::fs::read_to_string(out.join("map_timeline.csv")).unwrap();
        let rows: Vec<Vec<&str>> = csv.lines().skip(1).map(|l| l.split(',').collect()).collect();
        assert!(rows.iter().any(|r| r[1] == "0"), "물체가 지도에: {csv}");
        assert!(rows.iter().all(|r| r[1] == "0"), "지도가 비거나 id 가 바뀜: {csv}");
        assert!(rows.last().unwrap()[0].parse::<u32>().unwrap() < 40);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn sequences_replayed_together_match_each_alone() {
        // 앞 20 장이 같고 뒤가 다른 세 시퀀스: 함께 재생한 것(앞부분은 한 번만)과 하나씩 재생한 것의 시간표 · 사건 · 점이 바이트까지 같음
        let d = std::env::temp_dir().join(format!("pam_run_laps_{}", std::process::id()));
        let names = ["a", "b", "c"];
        for (s, n) in names.iter().enumerate() {
            sequence(&d.join(n), 36, |i| 0.01 * i as f64 + if i < 20 { 0.0 } else { 0.03 * s as f64 });
        }
        out::set_score();
        let replay = |tum: &str, out: &Path, laps: bool| {
            let v = ["ondevice", "--tum", tum, "--out", out.to_str().unwrap(), "--every", "1", "--no-drop", "--seg", "none", "--embed", "none", "--complete", "none", "--vit", "none", "--pool", "2"];
            let argv = common::cli::Argv::new(v.iter().map(|s| s.to_string()).collect());
            let a = args(&argv);
            if laps {
                run_laps(&a, &argv, &|| Box::new(OneBox));
            } else {
                run(&a, Box::new(OneBox), &mut LoopIo::new(&a, &argv));
            }
        };
        let dirs: Vec<String> = names.iter().map(|n| d.join(n).to_str().unwrap().to_string()).collect();
        let seqs: Vec<tum::Tum> = dirs.iter().map(|p| tum::Tum::open(Path::new(p))).collect();
        assert_eq!(laps::shared(&seqs, 1), Some(9.5), "20 번째 장면(0.5 초 간격)까지 같음");
        replay(&dirs.join(","), &d.join("together"), true);
        for (n, p) in names.iter().zip(&dirs) {
            replay(p, &d.join("alone").join(n), false);
            for f in ["map_timeline.csv", "events.jsonl", "map_points.npz"] {
                let read = |w: &str| std::fs::read(d.join(w).join(n).join(f)).unwrap();
                assert!(!read("alone").is_empty() && read("alone") == read("together"), "{n}/{f}");
            }
        }
        let _ = std::fs::remove_dir_all(&d);
    }
}

#[cfg(test)]
mod upright_tests {
    fn args(extra: &[&str]) -> super::Args {
        let v = ["ondevice", "--out", "x", "--seg", "none", "--embed", "none"].iter().chain(extra).map(|s| s.to_string()).collect();
        super::args(&common::cli::Argv::new(v))
    }

    /// 우리 녹화(calib.json) 재생은 --live 없이도 똑바로 선 첫 장면으로 시작(바닥 합의만 기다리면 강의실 녹화는 44° 틀린 면을 바닥으로 잡아
    /// 모든 장면이 위를 보는 장면으로 빠져 점 · 물체가 0 이었다), 다른 재생(TUM)은 --live 일 때만
    #[test]
    fn own_recording_starts_upright() {
        let d = std::env::temp_dir().join(format!("upright_{}", std::process::id()));
        let (own, tum) = (d.join("own"), d.join("tum"));
        std::fs::create_dir_all(&own).unwrap();
        std::fs::create_dir_all(&tum).unwrap();
        std::fs::write(own.join("calib.json"), "{}").unwrap();
        let slam = |p: &std::path::Path| format!("--rsdrec {} --rate 0", p.display());
        assert!(super::starts_upright(&args(&["--slam", &slam(&own)])));
        assert!(!super::starts_upright(&args(&["--slam", &slam(&tum)])));
        assert!(super::starts_upright(&args(&["--slam", &slam(&tum), "--live", "1"])));
        assert!(!super::starts_upright(&args(&[])));
        std::fs::remove_dir_all(&d).unwrap();
    }
}

/// 지금 벽시계(유닉스 ms): 실시간 pose.json 의 wall — 뷰어(?metrics=1)가 화면에 그린 시각과 견줘 위치 → 화면 지연을 잰다
fn wall_ms() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64() * 1e3)
}
