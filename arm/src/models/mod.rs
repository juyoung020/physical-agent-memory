//! `pam-arm models`: 기본 파이프라인 · 시뮬이 쓰는 파일(모델 가중치, 팔 메쉬, 시뮬 물체)의 목록 · 확인 · 받기.
//!
//! - `pam-arm models` · `models check [--remote]`: 파일마다 있는지 · 어디서 찾았는지(모델은 common::models 차례), `--remote` 면 원본 주소의 크기도 묻는다.
//! - `pam-arm models fetch [--optional] [--only <글,…>] [--to <폴더>] [--src <체크포인트>]`: 없는 것만 받는다(`--only`: 경로에 그 글이 든 것만,
//!   `--src`: 손으로 받아 둔 원본 체크포인트에서 바꾸거나 받아 둔 파일을 넣음. Hugging Face 캐시에 같은 파일이 있으면 그것을 씀). 모델은 `--to`, 없으면 `$ONDEVICE_MODELS`, 없으면 저장소 `models/` 에.
//!   받은 파일은 크기와 sha256 을 맞춰 본다. 바꿔야 하는 것(체크포인트 안 일부 텐서)은 바이트 구간으로 필요한 텐서만 받아 safetensors 로 쓴다.
//! - `pam-arm models ls <체크포인트 파일 | 주소>`: torch zip 체크포인트 · safetensors 의 텐서 목록(이름 · 자료형 · 모양).
//!
//! 가려진(gated) Hugging Face 저장소(SAM 3)는 사용자가 사이트에서 사용 조건에 동의한 계정의 토큰(`HF_TOKEN`)으로만 받힌다.
mod net;
mod st;
mod torch;

use net::{Net, Src};
use std::path::{Path, PathBuf};

/// 저장소 뿌리(이 크레이트 arm/ 의 위)
fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf()
}

#[derive(Clone, Copy, PartialEq)]
enum Base {
    /// 모델 폴더(common::models 차례로 찾고, 받을 때는 받는 폴더에)
    Models,
    /// 저장소 안(팔 메쉬 · 시뮬 물체 · 글 벡터)
    Repo,
}

#[derive(Clone, Copy, PartialEq)]
enum Group {
    /// 기본 파이프라인(RADIO → SAM 3 마스크 · RADIO DINOv3 정체 · RADIO SigLIP2-g 이름 · DA3 깊이 · AdaPoinTr 모양) + 팔 + 시뮬
    Default,
    /// 기본이 아닌 길(`--seg` FastSAM, SigLIP2-base 사진 인코더 · 뷰어 글 검색)
    Optional,
}

/// 받는 방법
enum How {
    /// 주소에서 통째로
    Url(String),
    /// safetensors 원본(여러 조각)에서 고른 텐서만 구간으로 받아 새 safetensors 로
    Tensors(Vec<String>, Conv),
    /// torch.save zip 체크포인트에서 고른 텐서만 구간으로 받아 safetensors 로
    Torch(String, Conv),
    /// zip 을 받아 폴더로 풀기(시뮬 물체: 폴더 안 `meshes/model.obj` 로 있는지 봄)
    Zip(String),
    /// tar.gz(주소, 크기, sha256)를 받아 그 안의 파일 하나만 꺼냄
    TarMember(String, u64, &'static str, &'static str),
    /// 저장소에 들어 있음(받을 것 없음)
    InRepo,
}

/// 바꾸는 법: 원본 텐서 이름 → 새 이름(None 이면 버림), 자료형 바꾸기, 머리 `__metadata__`
#[derive(Clone, Copy)]
struct Conv {
    pick: fn(&str) -> Option<String>,
    cast: Option<&'static str>,
    meta: &'static [(&'static str, &'static str)],
}

struct Item {
    rel: String,
    base: Base,
    group: Group,
    size: u64,
    sha256: &'static str,
    how: How,
    what: &'static str,
}

fn hf(repo: &str, rev: &str, file: &str) -> String {
    format!("https://huggingface.co/{repo}/resolve/{rev}/{file}")
}

// 원본 판(고정): 바뀌면 크기 · sha256 도 함께 고친다
const SAM3: (&str, &str) = ("facebook/sam3", "3c879f39826c281e95690f02c7821c4de09afae7");
const RADIO: (&str, &str) = ("nvidia/C-RADIOv4-SO400M", "c0457f5dc26ca145f954cd4fc5bb6114e5705ad8");
const SIGLIP2G: (&str, &str) = ("google/siglip2-giant-opt-patch16-384", "a713301b217d38485fb2204c808367d10bc3cc40");
const DA3: (&str, &str) = ("depth-anything/DA3-LARGE-1.1", "0e109ae307c5982f319a67cf6f9f99ccdc0ec97c");
const SIGLIP2B: (&str, &str) = ("onnx-community/siglip2-base-patch32-256-ONNX", "7efccb86b5b6601bfe9e14326e1c11b40b68d44c");
/// SO-101 팔 메쉬: TheRobotStudio/SO-ARM100 (Apache-2.0) 의 고정 커밋
const SO_ARM100: &str = "141aea7bcac2744d92998e30268c413202a56f96";
/// AdaPoinTr PCN 가중치(PoinTr README 의 Google Drive 공개 링크, MIT)
const ADAPOINTR_URL: &str = "https://drive.usercontent.google.com/download?id=17pE2U2T2k4w1KfmDbL6U-GkEwD-duTaF&export=download&confirm=t";
const FASTSAM_URL: &str = "https://github.com/ultralytics/assets/releases/download/v8.3.0/FastSAM-x.pt";
/// 리눅스 ONNX Runtime(공식 릴리스, MIT): ort 크레이트가 실행 때 읽는 판(common::ort::MIN_MINOR 이상)
const ORT_TGZ: (&str, u64, &str) = ("https://github.com/microsoft/onnxruntime/releases/download/v1.31.0/onnxruntime-linux-x64-1.31.0.tgz", 11408003, "cc5c72baf5ae5c8238a6841f0897227be2d02826b9cf98eaf02fdefaeeb03a57");

/// C-RADIOv4 학습 체크포인트(.pth.tar, F32) → 선생마다 적응 머리, F16 (docs/identity.md 'Backbone'):
/// `state_dict._feature_projections.<선생>.*` → `adaptor.<선생>.feat.*`, `state_dict._heads.<선생>.*` → `adaptor.<선생>.head.*`
const RADIO_ADAPTORS: Conv = Conv {
    pick: |n| {
        if let Some(r) = n.strip_prefix("state_dict._feature_projections.") {
            let (t, rest) = r.split_once('.')?;
            Some(format!("adaptor.{t}.feat.{rest}"))
        } else if let Some(r) = n.strip_prefix("state_dict._heads.") {
            let (t, rest) = r.split_once('.')?;
            Some(format!("adaptor.{t}.head.{rest}"))
        } else {
            None
        }
    },
    cast: Some("F16"),
    meta: &[],
};
/// SigLIP2-giant → 사진 풀링 머리 · 로짓 배율 · 치우침(이름 · F32 그대로)
const SIGLIP2G_HEAD: Conv = Conv { pick: |n| (n.starts_with("vision_model.head.") || n == "logit_scale" || n == "logit_bias").then(|| n.to_string()), cast: None, meta: &[] };
/// AdaPoinTr 학습 체크포인트 → 모델 가중치: `base_model.*` 의 앞 `base_model.` 를 떼고, 배치 정규화 횟수(num_batches_tracked)는 버림. F32 그대로
const ADAPOINTR: Conv = Conv { pick: |n| n.strip_prefix("base_model.").filter(|r| !r.ends_with("num_batches_tracked")).map(str::to_string), cast: None, meta: &[] };
/// Ultralytics FastSAM-x.pt(모듈째 저장, F16) → `model.*` 가중치 F32. 학습 횟수(num_batches_tracked)와 검출 머리의 고정 값
/// (격자 anchors · strides · stride, DFL 의 0..15 고정 합성곱)은 버림(추론 코드가 스스로 만듦)
const FASTSAM: Conv = Conv {
    pick: |n| {
        let r = n.strip_prefix("model.")?;
        let fixed = ["num_batches_tracked", "anchors", "strides", "stride", "dfl.conv.weight"];
        (r.starts_with("model.") && !fixed.iter().any(|f| r.ends_with(f))).then(|| r.to_string())
    },
    cast: Some("F32"),
    meta: &[("source", "FastSAM-x.pt (Ultralytics v8.3.0 release)"), ("bn_eps", "0.001")],
};

const STL: [(&str, u64, &str); 13] = [
    ("base_motor_holder_so101_v1.stl", 1877084, "8cd2f241037ea377af1191fffe0dd9d9006beea6dcc48543660ed41647072424"),
    ("base_so101_v2.stl", 471584, "bb12b7026575e1f70ccc7240051f9d943553bf34e5128537de6cd86fae33924d"),
    ("motor_holder_so101_base_v1.stl", 1129384, "31242ae6fb59d8b15c66617b88ad8e9bded62d57c35d11c0c43a70d2f4caa95b"),
    ("motor_holder_so101_wrist_v1.stl", 1052184, "887f92e6013cb64ea3a1ab8675e92da1e0beacfd5e001f972523540545e08011"),
    ("moving_jaw_so101_v1.stl", 1413584, "785a9dded2f474bc1d869e0d3dae398a3dcd9c0c345640040472210d2861fa9d"),
    ("rotation_pitch_so101_v1.stl", 883684, "9be900cc2a2bf718102841ef82ef8d2873842427648092c8ed2ca1e2ef4ffa34"),
    ("sts3215_03a_no_horn_v1.stl", 865884, "75ef3781b752e4065891aea855e34dc161a38a549549cd0970cedd07eae6f887"),
    ("sts3215_03a_v1.stl", 954084, "a37c871fb502483ab96c256baf457d36f2e97afc9205313d9c5ab275ef941cd0"),
    ("under_arm_so101_v1.stl", 1975884, "d01d1f2de365651dcad9d6669e94ff87ff7652b5bb2d10752a66a456a86dbc71"),
    ("upper_arm_so101_v1.stl", 1303484, "475056e03a17e71919b82fd88ab9a0b898ab50164f2a7943652a6b2941bb2d4f"),
    ("waveshare_mounting_plate_so101_v2.stl", 62784, "e197e24005a07d01bbc06a8c42311664eaeda415bf859f68fa247884d0f1a6e9"),
    ("wrist_roll_follower_so101_v1.stl", 1439884, "4b17b410a12d64ec39554abc3e8054d8a97384b2dc4a8d95a5ecb2a93670f5f4"),
    ("wrist_roll_pitch_so101_v2.stl", 2699784, "6c7ec5525b4d8b9e397a30ab4bb0037156a5d5f38a4adf2c7d943d6c56eda5ae"),
];

/// `..` · `.` 를 글자로만 풀어 쓴 경로(파일이 없어도 됨)
fn lexical(p: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            c => out.push(c),
        }
    }
    out
}

/// 시뮬 장면들(arm/scenes, 하위 폴더 포함)이 쓰는 Google Scanned Objects 이름과 물체 폴더(장면의 `assets` 줄)
fn gso_objects() -> Vec<(String, PathBuf)> {
    fn walk(d: &Path, out: &mut Vec<PathBuf>) {
        if let Ok(rd) = std::fs::read_dir(d) {
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() {
                    walk(&p, out);
                } else if p.extension().is_some_and(|x| x == "txt") {
                    out.push(p);
                }
            }
        }
    }
    let mut files = vec![];
    walk(&repo().join("arm").join("scenes"), &mut files);
    let mut out: Vec<(String, PathBuf)> = vec![];
    for f in files {
        let Ok(txt) = std::fs::read_to_string(&f) else { continue };
        let mut assets = None;
        for l in txt.lines() {
            let mut w = l.split_whitespace();
            match w.next() {
                Some("assets") => assets = w.next().map(|a| lexical(&f.parent().unwrap().join(a))),
                Some("mesh") => {
                    if let (Some(n), Some(a)) = (w.next(), &assets) {
                        if !out.iter().any(|(m, _)| m == n) {
                            out.push((n.to_string(), a.clone()));
                        }
                    }
                }
                _ => {}
            }
        }
    }
    out.sort();
    out
}

fn items() -> Vec<Item> {
    use Base::*;
    use Group::*;
    let mut v = vec![
        Item { rel: "sam3/model.safetensors".into(), base: Models, group: Default, size: 3439938512, sha256: "6d06f0a5f84e435071fe6603e61d0b4cc7b40e0d39d487cfd4d67d8cc11cc14a", how: How::Url(hf(SAM3.0, SAM3.1, "model.safetensors")), what: "SAM 3 mask decoder (gated: accept the license on Hugging Face, set HF_TOKEN)" },
        Item { rel: "sam3/vocab.json".into(), base: Models, group: Default, size: 862328, sha256: "5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363", how: How::Url(hf(SAM3.0, SAM3.1, "vocab.json")), what: "SAM 3 tokenizer" },
        Item { rel: "sam3/merges.txt".into(), base: Models, group: Default, size: 524619, sha256: "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a", how: How::Url(hf(SAM3.0, SAM3.1, "merges.txt")), what: "SAM 3 tokenizer" },
        Item { rel: "sam3/LICENSE".into(), base: Models, group: Default, size: 7352, sha256: "bec48f70bd37bf8280a9d1ebf01642d26086f6122ba735baa08fe03c5a6e7448", how: How::Url(hf(SAM3.0, SAM3.1, "LICENSE")), what: "SAM 3 license" },
        Item { rel: "radio/C-RADIOv4-SO400M/model.safetensors".into(), base: Models, group: Default, size: 1724986512, sha256: "23e0c117de49d4ce909150fe6658d470829e6639647c7a5b035ce82e0d5b763c", how: How::Url(hf(RADIO.0, RADIO.1, "model.safetensors")), what: "C-RADIOv4 backbone" },
        Item { rel: "radio/C-RADIOv4-SO400M/adaptors.safetensors".into(), base: Models, group: Default, size: 171628896, sha256: "c454c70716805a242180a25be755195df34cddab6f9c65b49bcc6ac644b4ddaf", how: How::Torch(hf(RADIO.0, RADIO.1, "c-radio_v4-so400m_half.pth.tar"), RADIO_ADAPTORS), what: "C-RADIOv4 adaptor heads sam3 · dino_v3_7b · siglip2-g (from the .pth.tar)" },
        Item { rel: "siglip2-g/vision_head.safetensors".into(), base: Models, group: Default, size: 113321232, sha256: "a5facb057331fb82ed841424952a135d14d5c664dacada9cfc23f0dded3a950a", how: How::Tensors(vec![hf(SIGLIP2G.0, SIGLIP2G.1, "model-00001-of-00002.safetensors"), hf(SIGLIP2G.0, SIGLIP2G.1, "model-00002-of-00002.safetensors")], SIGLIP2G_HEAD), what: "SigLIP2-giant pooling head + logit scale/bias (names)" },
        Item { rel: "vocab/siglip2-g/indoor.voc".into(), base: Repo, group: Default, size: 867452, sha256: "56dbf4080e13eb2912bd26e396dec0fbe78ef1adfbd4f4f8d43edd76c63e99b3", how: How::InRepo, what: "object names encoded by the SigLIP2-giant text tower" },
        Item { rel: "vocab/siglip2-g/structural.voc".into(), base: Repo, group: Default, size: 49225, sha256: "504ec5098fa9eabf0ed32499a555cd51a925312b1a7b3cb11d7efff1dc7acc7d", how: How::InRepo, what: "structure names encoded by the SigLIP2-giant text tower" },
        Item { rel: "depth/da3_large.safetensors".into(), base: Models, group: Default, size: 1643843860, sha256: "739905c423cf0d6ccaf9e61a8401d82ba1ac32d7f4d3ee6dca8f92b377633f64", how: How::Url(hf(DA3.0, DA3.1, "model.safetensors")), what: "Depth Anything 3 (sim depth; the real arm uses the D435 depth)" },
        Item { rel: "complete/adapointr_pcn.safetensors".into(), base: Models, group: Default, size: 130025908, sha256: "e37d5319052b0efbf7c3f2a04e2cb4bd667164a63fe444d1007d9dac466efc19", how: How::Torch(ADAPOINTR_URL.into(), ADAPOINTR), what: "AdaPoinTr PCN shape completion (from AdaPoinTr_PCN.pth)" },
        Item { rel: "fastsam/FastSAM-x.safetensors".into(), base: Models, group: Optional, size: 289232636, sha256: "fa75949e2a4d201d2c63991d1c9f1cd847664b5705180a6229c1ad09263336c9", how: How::Torch(FASTSAM_URL.into(), FASTSAM), what: "FastSAM-x segmenter (--seg)" },
        Item { rel: "siglip2-base-patch32-256/vision_model.onnx".into(), base: Models, group: Optional, size: 378478689, sha256: "0ddb7507cfcb54c2cd503029949add9dc6586de67164bb69c2c09588cdcc9719", how: How::Url(hf(SIGLIP2B.0, SIGLIP2B.1, "onnx/vision_model.onnx")), what: "SigLIP2-base photo encoder (names with --seg FastSAM)" },
        Item { rel: "siglip2-base-patch32-256/text_model_fp16.onnx".into(), base: Models, group: Optional, size: 564862230, sha256: "3f8149272095410332433ca84f2c99611ed4679429eff43fbf3983ea15664ef3", how: How::Url(hf(SIGLIP2B.0, SIGLIP2B.1, "onnx/text_model_fp16.onnx")), what: "SigLIP2-base text tower (viewer text search)" },
        Item { rel: "siglip2-base-patch32-256/tokenizer.json".into(), base: Models, group: Optional, size: 34363039, sha256: "cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322", how: How::Url(hf(SIGLIP2B.0, SIGLIP2B.1, "tokenizer.json")), what: "SigLIP2 tokenizer (viewer text search)" },
    ];
    // 리눅스만: 윈도우는 ONNX Runtime 이 실행 파일에 들어 있다
    if cfg!(not(windows)) {
        v.push(Item {
            rel: "onnxruntime/libonnxruntime.so.1.31.0".into(),
            base: Models,
            group: Optional,
            size: 29345384,
            sha256: "469849977cb60744ea160927e1a3a0643fd4c55c0aff743251c6d293402e334e",
            how: How::TarMember(ORT_TGZ.0.into(), ORT_TGZ.1, ORT_TGZ.2, "onnxruntime-linux-x64-1.31.0/lib/libonnxruntime.so.1.31.0"),
            what: "ONNX Runtime 1.31.0 for Linux (ONNX models: viewer text search, --seg FastSAM photo vectors)",
        });
    }
    for (f, size, sha) in STL {
        v.push(Item {
            rel: format!("kin/so101/assets/{f}"),
            base: Repo,
            group: Default,
            size,
            sha256: sha,
            how: How::Url(format!("https://raw.githubusercontent.com/TheRobotStudio/SO-ARM100/{SO_ARM100}/Simulation/SO101/assets/{f}")),
            what: "SO-101 arm mesh",
        });
    }
    let root = repo();
    for (name, dir) in gso_objects() {
        let rel = dir.join(&name).strip_prefix(&root).map(|p| p.to_path_buf()).unwrap_or_else(|_| dir.join(&name));
        v.push(Item { rel: rel.to_string_lossy().replace('\\', "/"), base: Repo, group: Default, size: 0, sha256: "", how: How::Zip(format!("https://fuel.gazebosim.org/1.0/GoogleResearch/models/{name}.zip")), what: "Google Scanned Objects sim object (CC BY 4.0)" });
    }
    v
}

/// 있는 자리(없으면 None). 시뮬 물체는 폴더 안 meshes/model.obj 로 본다
fn present(it: &Item) -> Option<PathBuf> {
    let p = match it.base {
        Base::Models => common::models::find(&it.rel),
        // 저장소 데이터: 실행 파일 · 작업 폴더의 저장소, git worktree 면 본 저장소까지([`kin::data_roots`])
        Base::Repo => kin::find_data(&it.rel).unwrap_or_else(|_| repo().join(&it.rel)),
    };
    let ok = match it.how {
        How::Zip(_) => p.join("meshes").join("model.obj").is_file(),
        _ => p.is_file() && (it.size == 0 || std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0) == it.size),
    };
    ok.then_some(p)
}

/// 시뮬 데모(`view` · `scan`)가 뷰어를 띄우기 전에: 기본 파일이 하나라도 없으면 처음 빠진 것과 받는 명령을 한 줄로
pub fn require_default() -> Result<(), String> {
    let miss: Vec<Item> = items().into_iter().filter(|it| it.group == Group::Default && present(it).is_none()).collect();
    match miss.first() {
        None => Ok(()),
        Some(it) => Err(format!("{} missing ({}){}; run `pam-arm models fetch` (docs/setup.md)", it.rel, it.what, if miss.len() > 1 { format!(" and {} more", miss.len() - 1) } else { String::new() })),
    }
}

/// 받을 모델 폴더: --to, $ONDEVICE_MODELS, 저장소 models/
fn target(to: Option<&str>) -> PathBuf {
    to.map(PathBuf::from).or_else(|| std::env::var_os("ONDEVICE_MODELS").map(PathBuf::from)).unwrap_or_else(|| repo().join("models"))
}

fn mb(n: u64) -> String {
    if n == 0 { "-".into() } else if n >= 1 << 30 { format!("{:.2} GB", n as f64 / 1e9) } else { format!("{:.1} MB", n as f64 / 1e6) }
}

fn source(it: &Item) -> String {
    match &it.how {
        How::Url(u) | How::Torch(u, _) | How::Zip(u) | How::TarMember(u, ..) => u.clone(),
        How::Tensors(us, _) => us.join(" + "),
        How::InRepo => "in the repository".into(),
    }
}

fn check(v: &[String]) -> Result<(), String> {
    let remote = v.iter().any(|x| x == "--remote");
    let net = remote.then(Net::new);
    let ds: Vec<String> = common::models::dirs().iter().map(|d| d.display().to_string()).collect();
    println!("model folders (in order): {}", if ds.is_empty() { "none yet".into() } else { ds.join(", ") });
    println!("Hugging Face token: {}", if Net::new().has_token() { "found (HF_TOKEN or hf auth login)" } else { "none (needed for facebook/sam3, docs/setup.md)" });
    let mut missing = 0usize;
    let mut need = 0u64;
    for g in [Group::Default, Group::Optional] {
        println!("{}", if g == Group::Default { "-- default pipeline, arm and sim --" } else { "-- optional (other segmenter, viewer text search) --" });
        for it in items().iter().filter(|it| it.group == g) {
            let p = present(it);
            if p.is_none() && g == Group::Default {
                missing += 1;
                need += it.size;
            }
            let at = match &p {
                Some(p) => format!("ok  {}", p.display()),
                None => "MISSING".into(),
            };
            let mut line = format!("{:<62} {:>9}  {at}", it.rel, mb(it.size));
            if let (Some(n), None) = (&net, &p) {
                // 원본에 크기를 물어 받을 수 있는지 본다(통째 받기만: 구간 받기 · zip 은 원본 크기)
                let first = match &it.how {
                    How::Url(u) | How::Torch(u, _) | How::Zip(u) | How::TarMember(u, ..) => Some(u.clone()),
                    How::Tensors(us, _) => us.first().cloned(),
                    How::InRepo => None,
                };
                if let Some(u) = first {
                    line += &match n.size(&u) {
                        Ok(s) => format!("  (source {} reachable)", mb(s)),
                        Err(e) => format!("  (source: {e})"),
                    };
                }
            }
            println!("{line}");
            if p.is_none() {
                println!("      {} — {}", it.what, source(it));
            }
        }
    }
    if missing > 0 {
        println!("{missing} default file(s) missing ({} known size): run `pam-arm models fetch` (docs/setup.md)", mb(need));
        std::process::exit(1);
    }
    println!("all default files present");
    Ok(())
}

/// 한 항목 받기. local = 사용자가 손으로 받아 둔 원본 체크포인트(`--src`, 바꾸는 항목 하나에만)
fn fetch_one(net: &Net, it: &Item, to: &Path, local: Option<&Path>) -> Result<PathBuf, String> {
    let dest = match it.base {
        Base::Models => to.join(&it.rel),
        Base::Repo => repo().join(&it.rel),
    };
    match &it.how {
        How::InRepo => Err(format!("{}: missing from the repository; restore it with `git checkout -- {}`", dest.display(), it.rel)),
        How::Url(u) => match local.map(Path::to_path_buf).or_else(|| hf_cached(u, it.size)) {
            // 손으로 받아 둔 파일(--src) · Hugging Face 캐시(다른 프로그램이 받아 둔 것)가 있으면 그것을 넣고 확인
            Some(src) => copy_in(&src, &dest, it).map(|_| dest),
            None => net.download(u, &dest, it.size, it.sha256).map(|_| dest),
        },
        How::TarMember(u, size, sha, member) => {
            let tmp = PathBuf::from(format!("{}.tgz.part", dest.display()));
            net.download(u, &tmp, *size, sha)?;
            let f = std::fs::File::open(&tmp).map_err(|e| e.to_string())?;
            let bytes = untar_member(flate2::read::GzDecoder::new(f), member)?.ok_or_else(|| format!("{u}: no {member} in the archive"))?;
            if let Some(p) = dest.parent() {
                std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
            }
            std::fs::write(&dest, &bytes).map_err(|e| format!("{}: {e}", dest.display()))?;
            std::fs::remove_file(&tmp).ok();
            let got = net::sha256_file(&dest)?;
            if bytes.len() as u64 != it.size || got != it.sha256 {
                return Err(format!("{}: unpacked file differs ({} bytes, sha256 {got})", dest.display(), bytes.len()));
            }
            Ok(dest)
        }
        How::Zip(u) => {
            let tmp = PathBuf::from(format!("{}.zip.part", dest.display()));
            net.download(u, &tmp, 0, "")?;
            let bytes = std::fs::read(&tmp).map_err(|e| e.to_string())?;
            let n = torch::unzip(&bytes, &dest)?;
            std::fs::remove_file(&tmp).ok();
            if !dest.join("meshes").join("model.obj").is_file() {
                return Err(format!("{}: no meshes/model.obj in {u} ({n} files)", dest.display()));
            }
            Ok(dest)
        }
        How::Tensors(urls, c) => {
            let mut out = vec![];
            for u in urls {
                let src = Src::Url(net, u.clone());
                let es: Vec<st::Entry> = st::header(&src)?.into_iter().filter(|e| (c.pick)(&e.name).is_some()).collect();
                let bufs = src.read_many(&es.iter().map(|e| (e.off, e.len)).collect::<Vec<_>>())?;
                for (e, d) in es.into_iter().zip(bufs) {
                    out.push(st::Tensor { name: (c.pick)(&e.name).unwrap(), dtype: e.dtype, shape: e.shape, data: d });
                }
            }
            finish(&dest, out, c, it)
        }
        How::Torch(u, c) => {
            // 바이트 구간으로 필요한 텐서만. 서버가 구간 요청을 안 받으면(Google Drive 가 가끔) 통째로 받아 두고 읽은 뒤 지운다
            let convert = |src: &Src| -> Result<Vec<st::Tensor>, String> {
                let ck = torch::Ckpt::open(src)?;
                let sel: Vec<(String, torch::TRef)> = ck.tensors.iter().filter_map(|(n, t)| (c.pick)(n).map(|m| (m, t.clone()))).collect();
                if sel.is_empty() {
                    return Err(format!("{u}: no tensor matched (see `pam-arm models ls {u}`)"));
                }
                ck.read(&sel)
            };
            let first = match local {
                Some(p) => convert(&Src::File(p.to_path_buf())),
                None => convert(&Src::Url(net, u.clone())),
            };
            let out = match first {
                Ok(o) => o,
                Err(e) if e.contains("ignored the byte range") => {
                    println!("  the server ignored byte ranges; downloading the whole checkpoint once");
                    let whole = PathBuf::from(format!("{}.src", dest.display()));
                    net.download(u, &whole, 0, "")?;
                    let r = convert(&Src::File(whole.clone()));
                    std::fs::remove_file(&whole).ok();
                    r.map_err(|e| hint(u, e))?
                }
                Err(e) => return Err(hint(u, e)),
            };
            finish(&dest, out, c, it)
        }
    }
}

/// Hugging Face 캐시(`$HF_HUB_CACHE`, `$HF_HOME/hub`, ~/.cache/huggingface/hub)에 같은 저장소 · 같은 크기의 그 파일이 있으면 그 경로
fn hf_cached(u: &str, size: u64) -> Option<PathBuf> {
    let rest = u.strip_prefix("https://huggingface.co/")?;
    let (repo, file) = rest.split_once("/resolve/")?;
    let file = file.split_once('/')?.1;
    let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(PathBuf::from)?;
    let hub = std::env::var_os("HF_HUB_CACHE").map(PathBuf::from).or_else(|| std::env::var_os("HF_HOME").map(|h| PathBuf::from(h).join("hub"))).unwrap_or_else(|| home.join(".cache").join("huggingface").join("hub"));
    let snaps = hub.join(format!("models--{}", repo.replace('/', "--"))).join("snapshots");
    std::fs::read_dir(snaps).ok()?.flatten().map(|e| e.path().join(file)).find(|p| std::fs::metadata(p).is_ok_and(|m| m.len() == size || size == 0))
}

/// 있는 파일 src 를 dest 에(같은 디스크면 하드 링크, 아니면 복사) 넣고 크기 · sha256 확인
fn copy_in(src: &Path, dest: &Path, it: &Item) -> Result<(), String> {
    println!("  from {}", src.display());
    if let Some(p) = dest.parent() {
        std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
    }
    let _ = std::fs::remove_file(dest);
    let real = src.canonicalize().unwrap_or_else(|_| src.to_path_buf());
    if std::fs::hard_link(&real, dest).is_err() {
        std::fs::copy(&real, dest).map_err(|e| format!("{} → {}: {e}", src.display(), dest.display()))?;
    }
    let size = std::fs::metadata(dest).map(|m| m.len()).unwrap_or(0);
    let sha = if it.sha256.is_empty() { String::new() } else { net::sha256_file(dest)? };
    if (it.size > 0 && size != it.size) || sha != it.sha256 {
        let _ = std::fs::remove_file(dest);
        return Err(format!("{}: not the expected file ({size} bytes, sha256 {sha}; expected {} bytes, {})", src.display(), it.size, it.sha256));
    }
    Ok(())
}

/// Google Drive 가 파일 대신 안내 쪽(받기 한도 초과 등)을 줄 때: 브라우저로 받아 `--src` 로 넘기는 길을 알림
fn hint(u: &str, e: String) -> String {
    if u.contains("drive.usercontent.google.com") && (e.contains("not a zip") || e.contains("byte range")) {
        let id = u.split("id=").nth(1).and_then(|r| r.split('&').next()).unwrap_or("");
        format!("{e}: Google Drive refused the download (its per-file quota); try again later, or open https://drive.google.com/file/d/{id}/view in a browser, download it, and run `pam-arm models fetch --only adapointr --src <downloaded .pth>`")
    } else {
        e
    }
}

/// 바꾼 텐서들을 쓰고(자료형 바꾸기 · 머리 메타) 크기 · sha256 확인
fn finish(dest: &Path, mut ts: Vec<st::Tensor>, c: &Conv, it: &Item) -> Result<PathBuf, String> {
    if let Some(to) = c.cast {
        for t in &mut ts {
            st::cast(t, to)?;
        }
    }
    st::write(dest, ts, c.meta)?;
    let size = std::fs::metadata(dest).map(|m| m.len()).unwrap_or(0);
    let sha = net::sha256_file(dest)?;
    if (it.size > 0 && size != it.size) || (!it.sha256.is_empty() && sha != it.sha256) {
        return Err(format!("{}: converted file differs from the reference ({size} bytes, sha256 {sha}; expected {} bytes, {})", dest.display(), it.size, it.sha256));
    }
    Ok(dest.to_path_buf())
}

fn fetch(v: &[String]) -> Result<(), String> {
    let optional = v.iter().any(|x| x == "--optional");
    let only: Vec<&str> = v.iter().position(|x| x == "--only").and_then(|i| v.get(i + 1)).map(|s| s.split(',').collect()).unwrap_or_default();
    let to = target(v.iter().position(|x| x == "--to").and_then(|i| v.get(i + 1)).map(String::as_str));
    let local = v.iter().position(|x| x == "--src").and_then(|i| v.get(i + 1)).map(PathBuf::from);
    let net = Net::new();
    let todo: Vec<Item> = items()
        .into_iter()
        .filter(|it| if only.is_empty() { it.group == Group::Default || optional } else { only.iter().any(|o| it.rel.contains(o)) })
        .filter(|it| present(it).is_none())
        .collect();
    if local.is_some() && (todo.len() != 1 || !matches!(todo[0].how, How::Torch(..) | How::Url(_))) {
        return Err("--src <file> needs --only selecting exactly one missing file (e.g. --only adapointr, --only sam3/model.safetensors)".into());
    }
    if todo.is_empty() {
        println!("nothing to fetch: all {} files present", if optional { "default and optional" } else { "default" });
        return Ok(());
    }
    let total: u64 = todo.iter().map(|it| it.size).sum();
    println!("fetching {} file(s), {} known size; models go to {}", todo.len(), mb(total), to.display());
    let mut failed = vec![];
    for it in &todo {
        println!("{} ({})", it.rel, it.what);
        match fetch_one(&net, it, &to, local.as_deref()) {
            Ok(p) => println!("  ok {}", p.display()),
            Err(e) => {
                println!("  FAILED: {e}");
                failed.push(it.rel.clone());
            }
        }
    }
    if !failed.is_empty() {
        return Err(format!("{} file(s) failed: {} (run `pam-arm models fetch` again; finished files are kept)", failed.len(), failed.join(", ")));
    }
    if std::env::var_os("ONDEVICE_MODELS").is_none() && to != repo().join("models") {
        println!("models were written to {}: set ONDEVICE_MODELS={} so pam-arm and ondevice find them", to.display(), to.display());
    }
    println!("done");
    Ok(())
}

/// tar 묶음에서 이름이 name 인 보통 파일 하나의 내용(ustar 머리: 이름 0..100 + 앞 이름 345..500, 크기 8 진수 124..136, 종류 156)
fn untar_member(mut r: impl std::io::Read, name: &str) -> Result<Option<Vec<u8>>, String> {
    let mut h = [0u8; 512];
    loop {
        if r.read_exact(&mut h).is_err() || h.iter().all(|&b| b == 0) {
            return Ok(None);
        }
        let s = |a: usize, b: usize| String::from_utf8_lossy(&h[a..b]).trim_end_matches('\0').to_string();
        let full = match s(345, 500) {
            p if p.is_empty() => s(0, 100),
            p => format!("{p}/{}", s(0, 100)),
        };
        let size = u64::from_str_radix(s(124, 136).trim(), 8).map_err(|_| format!("bad tar header for {full}"))?;
        let mut body = vec![0u8; size.div_ceil(512) as usize * 512];
        r.read_exact(&mut body).map_err(|e| format!("tar {full}: {e}"))?;
        if full == name && matches!(h[156], b'0' | 0) {
            body.truncate(size as usize);
            return Ok(Some(body));
        }
    }
}

/// 체크포인트 · safetensors 의 텐서 목록
fn ls(v: &[String]) -> Result<(), String> {
    let what = v.get(1).ok_or("pam-arm models ls <checkpoint file | URL>")?;
    let net = Net::new();
    let src = if what.starts_with("https://") { Src::Url(&net, what.clone()) } else { Src::File(PathBuf::from(what)) };
    if what.contains(".safetensors") {
        for e in st::header(&src)? {
            println!("{} {} {:?}", e.name, e.dtype, e.shape);
        }
    } else {
        let ck = torch::Ckpt::open(&src)?;
        for (n, t) in &ck.tensors {
            println!("{n} {} {:?}", t.dtype, t.shape);
        }
    }
    Ok(())
}

pub fn run(v: &[String]) -> Result<(), String> {
    match v.get(1).map(String::as_str) {
        None | Some("check") | Some("--remote") => check(v),
        Some("fetch") => fetch(v),
        Some("ls") => ls(&v[1..]),
        Some(x) => Err(format!("pam-arm models: unknown '{x}' (check [--remote] | fetch [--optional] [--only <text,...>] [--to <dir>] [--src <checkpoint>] | ls <checkpoint>)")),
    }
}

#[cfg(test)]
mod tests {
    /// ustar 머리 하나 + 내용
    fn entry(name: &str, body: &[u8], kind: u8) -> Vec<u8> {
        let mut h = [0u8; 512];
        h[..name.len()].copy_from_slice(name.as_bytes());
        let size = format!("{:011o}\0", body.len());
        h[124..136].copy_from_slice(size.as_bytes());
        h[156] = kind;
        let mut v = h.to_vec();
        v.extend_from_slice(body);
        v.resize(512 + body.len().div_ceil(512) * 512, 0);
        v
    }
    #[test]
    fn untar_member_picks_the_named_file() {
        let mut t = entry("ort/lib/libonnxruntime.so.1", b"", b'2');
        t.extend(entry("ort/lib/other", &[7u8; 700], b'0'));
        t.extend(entry("ort/lib/libonnxruntime.so.1.31.0", b"hello", b'0'));
        t.extend([0u8; 1024]);
        assert_eq!(super::untar_member(&t[..], "ort/lib/libonnxruntime.so.1.31.0").unwrap().as_deref(), Some(&b"hello"[..]));
        assert_eq!(super::untar_member(&t[..], "ort/lib/nope").unwrap(), None);
    }
}
