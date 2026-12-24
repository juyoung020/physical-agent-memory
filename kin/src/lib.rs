//! SO-101 순기구학(FK). MJCF(`so101_task_robot.xml`)의 몸체 사슬(pos · quat · 경첩 축)과 손목 카메라(pos · xyaxes · fovy)를
//! 읽어 관절값 → 카메라 자세를 MuJoCo 와 같은 규칙으로 구한다. 팔 받침은 고정이라 이것이 SLAM 위치를 대신한다.
//!
//! 좌표계: 로봇 베이스(MJCF world) — x 앞, y 왼쪽, z 위, 단위 m. 책상 평면 z = `DESK_Z`.
//! 카메라 틀(MuJoCo): x 오른쪽, y 위, −z 앞. 화소: u 오른쪽, v 아래, 중심 (W/2, H/2), f = (H/2)/tan(fovy/2).

use std::path::Path;

pub type V3 = [f64; 3];
/// 3×3 회전(행 우선). 열 = 자식 틀의 축을 부모 틀로 나타낸 것
pub type M3 = [[f64; 3]; 3];

/// 실제 책상 평면 높이(모델 틀, m). `~/skillarm/vla/data/real_depth/*/plane.json` 과 같음
pub const DESK_Z: f64 = -0.015;

/// 받침이 z(m)에 서고 손(집게 + 카메라)이 손목 돌림 축에서 tilt(회전 벡터 rad, 집게 몸체 틀)만큼 기운 모델 파일: 원본 옆에 한 번 만들어 둔다
/// (메시 경로가 그대로 맞게). 물리 · 충돌 검사 · 자기 화소 · 그림이 보정한 값을 같이 쓰게 한다
pub fn xml_at_base(xml: &Path, z: f64, tilt: V3) -> Result<std::path::PathBuf, String> {
    let ang = norm(tilt);
    if z == 0.0 && ang == 0.0 {
        return Ok(xml.to_path_buf());
    }
    const AT: &str = r#"<body name="base" pos="0 0 0""#;
    let t = std::fs::read_to_string(xml).map_err(|e| format!("{}: {e}", xml.display()))?;
    if !t.contains(AT) {
        return Err(format!("{}: base body at the origin not found", xml.display()));
    }
    let mut t = t.replacen(AT, &format!(r#"<body name="base" pos="0 0 {z}""#), 1);
    let mut name = xml.file_stem().unwrap_or_default().to_string_lossy().into_owned();
    if ang > 0.0 {
        // 돌린 뒤에 기운다: 몸체 회전 뒤에 기울기를 곱하고, 돌림 축은 새 몸체 틀로 옮겨 제자리에 둔다
        const HAND: &str = r#"quat="0.0172091 -0.0172091 0.706897 0.706897">"#;
        const ROLL: &str = r#"<joint axis="0 0 1" name="wrist_roll""#;
        if t.matches(HAND).count() != 1 || t.matches(ROLL).count() != 1 {
            return Err(format!("{}: gripper body or wrist_roll joint not found", xml.display()));
        }
        let (a, b) = ([0.0172091, -0.0172091, 0.706897, 0.706897], (ang / 2.0).sin() / ang);
        let (w, v) = ((ang / 2.0).cos(), scale(tilt, b));
        let av = [a[1], a[2], a[3]];
        let q = add(add(scale(v, a[0]), scale(av, w)), cross(av, v));
        let axis = mv(&axis_angle(scale(tilt, -1.0 / ang), ang), [0.0, 0.0, 1.0]);
        t = t.replacen(HAND, &format!(r#"quat="{} {} {} {}">"#, a[0] * w - dot(av, v), q[0], q[1], q[2]), 1);
        t = t.replacen(ROLL, &format!(r#"<joint axis="{} {} {}" name="wrist_roll""#, axis[0], axis[1], axis[2]), 1);
        name += &format!(".tilt{:+.2}{:+.2}{:+.2}", tilt[0].to_degrees(), tilt[1].to_degrees(), tilt[2].to_degrees());
    }
    let out = xml.with_file_name(format!("{name}.base{:+.1}mm.xml", z * 1e3));
    if std::fs::read_to_string(&out).is_ok_and(|o| o == t) {
        return Ok(out);
    }
    let tmp = out.with_extension(format!("{}.{:?}.tmp", std::process::id(), std::thread::current().id()));
    std::fs::write(&tmp, t).and_then(|_| std::fs::rename(&tmp, &out)).map_err(|e| format!("{}: {e}", out.display()))?;
    Ok(out)
}

/// 기본 팔 모델(MJCF): 저장소의 `kin/so101/so101_task_robot.xml`. STL 메쉬(`kin/so101/assets/`)는 git 밖이라 `pam-arm models fetch` 가 받는다.
/// MJCF 가 부르는 메쉬가 모두 있는 첫 저장소([`data_roots`])의 것을 쓴다(git worktree 에서 띄워도 본 저장소의 메쉬).
/// 물리 장면(MuJoCo)은 이 파일이 든 폴더를 메쉬 경로의 기준으로 읽는다
pub fn robot_xml() -> std::path::PathBuf {
    robot_xml_in(&data_roots()).unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("so101").join("so101_task_robot.xml"))
}

/// 뿌리들 가운데 `kin/so101/so101_task_robot.xml` 이 있고 그 메쉬가 모두 있는 첫 것
pub fn robot_xml_in(roots: &[std::path::PathBuf]) -> Option<std::path::PathBuf> {
    roots.iter().map(|r| r.join("kin").join("so101").join("so101_task_robot.xml")).find(|x| {
        std::fs::read_to_string(x).is_ok_and(|t| check_meshes(x, &t).is_ok())
    })
}

/// git 밖 데이터(팔 메쉬 `kin/so101/assets` · 시뮬 물체 `data/sim/gso`)를 찾는 저장소 뿌리, 찾는 차례:
/// (1) 실행 파일이 든 저장소, (2) 작업 폴더의 저장소, (3) 빌드한 저장소, (4) 앞 뿌리가 git worktree 면 그 본 저장소
pub fn data_roots() -> Vec<std::path::PathBuf> {
    let up = |p: &Path| p.ancestors().find(|a| a.join("Cargo.toml").is_file() && a.join("kin").is_dir()).map(Path::to_path_buf);
    let mut c: Vec<std::path::PathBuf> = vec![];
    c.extend(std::env::current_exe().ok().and_then(|e| up(&e)));
    c.extend(std::env::current_dir().ok().and_then(|d| up(&d)));
    c.extend(Path::new(env!("CARGO_MANIFEST_DIR")).parent().map(Path::to_path_buf));
    let mains: Vec<_> = c.iter().filter_map(|r| main_checkout(r)).collect();
    c.extend(mains);
    let mut out: Vec<std::path::PathBuf> = vec![];
    for r in c {
        let k = r.canonicalize().unwrap_or_else(|_| r.clone());
        if !out.iter().any(|o| o.canonicalize().unwrap_or_else(|_| o.clone()) == k) {
            out.push(r);
        }
    }
    out
}

/// git worktree 뿌리면 그 본 저장소 뿌리: `.git` 파일의 `gitdir:` → 그 안 `commondir`(없으면 `../..`) → 그 부모
pub fn main_checkout(root: &Path) -> Option<std::path::PathBuf> {
    let g = std::fs::read_to_string(root.join(".git")).ok()?;
    let gitdir = std::path::PathBuf::from(g.lines().find_map(|l| l.strip_prefix("gitdir:"))?.trim());
    let gitdir = if gitdir.is_absolute() { gitdir } else { root.join(gitdir) };
    let common = std::fs::read_to_string(gitdir.join("commondir")).map(|c| c.trim().to_string()).unwrap_or_else(|_| "../..".into());
    let common = gitdir.join(common);
    // canonicalize 는 Windows 에서 \\?\ 접두 경로를 내고, MuJoCo 는 그 경로의 메쉬를 못 연다: 접두를 뗀다
    let c = common.canonicalize().unwrap_or(common);
    let c = c.to_string_lossy().strip_prefix(r"\\?\").map(std::path::PathBuf::from).unwrap_or(c);
    let main = c.parent()?.to_path_buf();
    main.join("Cargo.toml").is_file().then_some(main)
}

/// git 밖 데이터 rel 이 있는 첫 뿌리의 경로([`data_roots`] 차례). 없으면 찾아본 경로 모두와 받는 명령
pub fn find_data(rel: impl AsRef<Path>) -> Result<std::path::PathBuf, String> {
    find_data_in(&data_roots(), rel.as_ref())
}

pub fn find_data_in(roots: &[std::path::PathBuf], rel: &Path) -> Result<std::path::PathBuf, String> {
    roots.iter().map(|r| r.join(rel)).find(|p| p.exists()).ok_or_else(|| {
        let tried: Vec<String> = roots.iter().map(|r| r.join(rel).display().to_string()).collect();
        format!("{} not found (looked in: {}); run `pam-arm models fetch` (docs/setup.md)", rel.display(), tried.join(", "))
    })
}

/// MJCF 가 부르는 메쉬 파일(`<compiler meshdir>` 기준)이 모두 있는지: 없으면 첫 파일과 받는 명령을 한 줄로
pub fn check_meshes(xml: &Path, txt: &str) -> Result<(), String> {
    let doc = roxmltree::Document::parse(txt).map_err(|e| format!("{}: {e}", xml.display()))?;
    let dir = doc.descendants().find(|n| n.has_tag_name("compiler")).and_then(|n| n.attribute("meshdir")).unwrap_or("");
    let base = xml.parent().unwrap_or(Path::new(".")).join(dir);
    for m in doc.descendants().filter(|n| n.has_tag_name("mesh")) {
        if let Some(f) = m.attribute("file") {
            let p = base.join(f);
            if !p.is_file() {
                return Err(format!("{}: robot mesh missing; run `pam-arm models fetch` (docs/setup.md)", p.display()));
            }
        }
    }
    Ok(())
}
/// 뒤로 넘겨 뻗는 자세 씨앗(어깨 들기 · 팔꿈치 · 손목 굽힘, rad): 어깨 회전 0 에서 집게 기준점이 책상 위 3 cm,
/// 받침 뒤 약 0.20 · 0.26 · 0.30 · 0.32 m(바깥으로 약 10 · 30 · 45 · 60° 기울어 아래를 향함)
pub const OVER_ARMS: [[f64; 3]; 4] = [[-1.37, -1.56, -1.63], [-1.63, -1.24, -1.34], [-1.59, -1.56, -0.75], [-1.68, -1.61, -0.38]];

/// 손목 돌림을 두는 범위(모델 각 rad, 관절 보정을 거쳐 실물 966–2961 틱): 그 위에서는 손목 카메라의 USB 줄이 걸린다. 실물 기록(2026-12-24 까지)에서 관절이 세게 밀고도 못 움직인 일은
/// 3200 틱 위에서 잦고(3327 · 3377 에서 손목 굽힘 · 팔꿈치가 막힘, 3862 까지 돈 뒤에는 3590 에서 못 돌아옴) 그 아래에서는 드물었다.
/// 집게를 반 바퀴 돌려 문 것이 같은 집기라 move 는 잃는 것이 없었다(계획 136 개)
pub const ROLL: (f64, f64) = (-1.60, 1.46);

pub const JOINTS: [&str; 6] = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"];

// ------------------------------------------------------------------ 작은 선형대수
pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
pub fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
pub fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}
pub fn unit(a: V3) -> V3 {
    let n = norm(a);
    if n > 0.0 { scale(a, 1.0 / n) } else { a }
}
pub fn mv(m: &M3, v: V3) -> V3 {
    [dot(m[0], v), dot(m[1], v), dot(m[2], v)]
}
/// mᵀ v
pub fn mtv(m: &M3, v: V3) -> V3 {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}
pub fn mm(a: &M3, b: &M3) -> M3 {
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    r
}
pub fn col(m: &M3, j: usize) -> V3 {
    [m[0][j], m[1][j], m[2][j]]
}
/// 사원수(w, x, y, z) → 회전. MuJoCo 처럼 길이를 1 로 맞춘 뒤
pub fn quat_mat(q: [f64; 4]) -> M3 {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    let (w, x, y, z) = (q[0] / n, q[1] / n, q[2] / n, q[3] / n);
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ]
}
/// 회전 → 사원수(w, x, y, z)
pub fn mat_quat(m: &M3) -> [f64; 4] {
    let tr = m[0][0] + m[1][1] + m[2][2];
    if tr > 0.0 {
        let s = (tr + 1.0).sqrt() * 2.0;
        [0.25 * s, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s]
    } else if m[0][0] > m[1][1] && m[0][0] > m[2][2] {
        let s = (1.0 + m[0][0] - m[1][1] - m[2][2]).sqrt() * 2.0;
        [(m[2][1] - m[1][2]) / s, 0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s]
    } else if m[1][1] > m[2][2] {
        let s = (1.0 + m[1][1] - m[0][0] - m[2][2]).sqrt() * 2.0;
        [(m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s]
    } else {
        let s = (1.0 + m[2][2] - m[0][0] - m[1][1]).sqrt() * 2.0;
        [(m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s]
    }
}

/// 축(단위) 둘레 각 a 회전(로드리게스)
pub fn axis_angle(k: V3, a: f64) -> M3 {
    let k = unit(k);
    let (s, c) = a.sin_cos();
    let t = 1.0 - c;
    [
        [c + k[0] * k[0] * t, k[0] * k[1] * t - k[2] * s, k[0] * k[2] * t + k[1] * s],
        [k[1] * k[0] * t + k[2] * s, c + k[1] * k[1] * t, k[1] * k[2] * t - k[0] * s],
        [k[2] * k[0] * t - k[1] * s, k[2] * k[1] * t + k[0] * s, c + k[2] * k[2] * t],
    ]
}
/// MuJoCo xyaxes → 회전(열 x, y, z = x × y, y 는 x 에 직교화)
pub fn xyaxes_mat(a: [f64; 6]) -> M3 {
    let x = unit([a[0], a[1], a[2]]);
    let y0 = [a[3], a[4], a[5]];
    let y = unit(sub(y0, scale(x, dot(x, y0))));
    let z = cross(x, y);
    [[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]]
}

// ------------------------------------------------------------------ 관절값 변환
/// 집게 서보는 턱에 1:1 로 붙어 다른 관절처럼 4096 틱 = 한 바퀴. GRIP_TICK0 틱이 GRIP_RAD0 rad
/// (손목 카메라 사진의 턱 윤곽에 맞춘 값, 2026-12-20: 1333 틱 = −10.94°, 빈손으로 끝까지 닫으면 1354 틱 = −9.1°)
pub const GRIP_TICK0: f64 = 1333.0;
pub const GRIP_RAD0: f64 = -0.19094;
/// 서보 틱 → 관절각(rad). 팔 관절 5 개: (t − 2047)·2π/4096, 집게: GRIP_RAD0 + (t − GRIP_TICK0)·2π/4096
pub fn ticks_to_rad(t: &[f64]) -> [f64; 6] {
    let k = 2.0 * std::f64::consts::PI / 4096.0;
    let mut q = [0.0; 6];
    for i in 0..5 {
        q[i] = (t[i] - 2047.0) * k;
    }
    q[5] = GRIP_RAD0 + (t[5] - GRIP_TICK0) * k;
    q
}
/// 집게 각(rad) → 서보 틱
pub fn grip_rad_to_ticks(q: f64) -> f64 {
    GRIP_TICK0 + (q - GRIP_RAD0) * 4096.0 / (2.0 * std::f64::consts::PI)
}
/// 실물 집게가 빈손으로 끝까지 닫혀 멈추는 틱(테이프 감은 패드, 2026-12-20 측정 1351–1354)
pub const GRIP_EMPTY_TICK: f64 = 1354.0;
/// 쥠 판정: 닫은 집게가 빈손 닫힘보다 이만큼(틱) 넘게 벌어진 채 멈춰야 쥠. 실물 옮기기와 섭동 관문(물리 판정)이 같은 문턱을 쓴다.
/// 빈손 닫힘 흩어짐(1351–1354)의 5 배. 무른 스펀지는 세게 눌려 빈손 닫힘 27–30 틱 위에서도 멈추므로 30 이면 쥔 것을 빈손으로 본다
pub const GRIP_HELD_MARGIN: f64 = 15.0;
/// 닫은 집게 각(모델 rad, 집게 영점 보정 0)이 쥠인가: 빈손 닫힘 + GRIP_HELD_MARGIN 틱보다 벌어짐
pub fn grip_holds(q: f64) -> bool {
    grip_rad_to_ticks(q) > GRIP_EMPTY_TICK + GRIP_HELD_MARGIN
}
/// 모델 관절각(rad, 물리 · 계획의 참값) → 서보 틱(소수): 관절 영점 보정(offset)을 뺀 각을 틱으로. FK 는 ticks_to_rad 에 offset 을 더하므로 그 거꿀
pub fn ticks_from_model(offset: &[f64; 6], q: &[f64; 6]) -> [f64; 6] {
    let k = 4096.0 / (2.0 * std::f64::consts::PI);
    let mut t = [0.0; 6];
    for i in 0..5 {
        t[i] = 2047.0 + (q[i] - offset[i]) * k;
    }
    t[5] = grip_rad_to_ticks(q[5] - offset[5]);
    t
}
/// 서보 틱 → 모델 관절각(rad): ticks_to_rad + 관절 영점 보정(ticks_from_model 의 거꿀)
pub fn model_from_ticks(offset: &[f64; 6], t: &[f64]) -> [f64; 6] {
    let q = ticks_to_rad(t);
    std::array::from_fn(|i| q[i] + offset[i])
}
pub fn rad_to_ticks(q: &[f64; 5]) -> [i32; 5] {
    let k = 4096.0 / (2.0 * std::f64::consts::PI);
    let mut t = [0; 5];
    for i in 0..5 {
        t[i] = (q[i] * k + 2047.0).round() as i32;
    }
    t
}
/// 집게 틱 → 0(닫힘)..1(열림)
pub fn grip_norm_from_ticks(t: f64) -> f64 {
    ((t - 1333.0) / 1435.0).clamp(0.0, 1.0)
}
/// 기록 형식(관절 5 개 rad + 집게 0..1) → 관절각 6 개
pub fn rec_to_rad(s: &[f64]) -> [f64; 6] {
    let mut q = [0.0; 6];
    q[..5].copy_from_slice(&s[..5]);
    // 기록의 집게 0..1 = (틱 − 1333) / 1435
    q[5] = GRIP_RAD0 + s.get(5).copied().unwrap_or(0.66) * 1435.0 * 2.0 * std::f64::consts::PI / 4096.0;
    q
}

// ------------------------------------------------------------------ MJCF
#[derive(Clone, Debug)]
struct Body {
    name: String,
    parent: Option<usize>,
    pos: V3,
    rot: M3,
    /// (관절 번호 JOINTS 안, 축, 관절 위치)
    joint: Option<(usize, V3, V3)>,
    /// 보이는 메쉬 geom(메쉬 이름, 위치, 회전)
    meshes: Vec<(String, V3, M3)>,
    /// 질량(kg)과 무게 가운데(몸체 틀, MJCF inertial)
    mass: f64,
    com: V3,
}

#[derive(Clone, Debug)]
pub struct CamDef {
    pub body: usize,
    pub pos: V3,
    pub rot: M3,
    pub fovy_deg: f64,
}

#[derive(Clone, Debug)]
pub struct SiteDef {
    pub body: usize,
    pub pos: V3,
    pub rot: M3,
}

/// 몸체 사슬 + 손목 카메라 + 집게 기준점(gripperframe)
#[derive(Clone, Debug)]
pub struct Robot {
    bodies: Vec<Body>,
    pub cam: CamDef,
    pub tcp: SiteDef,
    /// 팔 관절 5 개 범위(rad)
    pub limits: [(f64, f64); 5],
    /// 보정(기본 없음): 관절 오프셋(rad, 관절값에 더함)과 손목 카메라 외부 파라미터 덧곱(집게 몸체 틀에서 위치 · 회전).
    /// ChArUco 보정이 확정되면 `apply_calib` 으로 넣는다
    pub joint_offset: [f64; 6],
    /// 모델 각을 받는 사본([`Robot::in_model`])이 틱으로 바꿀 때 쓰는 관절 영점. FK 에는 더하지 않는다
    pub zero: [f64; 6],
    pub cam_delta: Option<(V3, M3)>,
    /// 보정한 내부 파라미터(있으면 fovy 대신)
    pub cam_k: Option<CamK>,
    /// 사진이 관절값보다 늦는 시간(s, 보정 파일 `cam_lag_s`): 카메라 서버가 사진 시각의 관절값을 함께 주지 않을 때 사진 시각 − 이만큼의 관절값을 쓴다
    pub cam_lag_s: f64,
    /// 받침이 읽은 모델(MJCF) 자리보다 위로 간 만큼(m, 보정 파일 `base_z_m`): 세계는 책상 윗면이 DESK_Z 인 틀이고, 실제 책상이 받침 기준으로 더 높으면 음수
    pub base_z: f64,
    /// 손 전체가 손목 돌림 축에서 기운 만큼(회전 벡터 rad, 집게 몸체 틀; 보정의 hand_tilt_rad)
    pub hand_tilt: V3,
}

/// 보정한 손목 카메라 내부 파라미터(OpenCV 화소 규칙: 첫 화소 중심 = 0, 너비 `w` 기준) + 왜곡 k1 k2 p1 p2 k3
#[derive(Clone, Copy, Debug)]
pub struct CamK {
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    /// 보정한 사진 크기(이 가로세로비와 다른 사진은 이 K 로 쓸 수 없다)
    pub w: usize,
    pub h: usize,
    pub dist: [f64; 5],
}

fn nums<const N: usize>(s: &str) -> [f64; N] {
    let v: Vec<f64> = s.split_whitespace().map(|x| x.parse().unwrap()).collect();
    let mut a = [0.0; N];
    a.copy_from_slice(&v[..N]);
    a
}

/// 경로의 MJCF 를 읽는다. `<include>` 는 따라가지 않는다(로봇 파일 `so101_task_robot.xml` 을 직접 준다).
pub fn load(path: &Path) -> Result<Robot, String> {
    let txt = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    check_meshes(path, &txt)?;
    let doc = roxmltree::Document::parse(&txt).map_err(|e| e.to_string())?;
    let wb = doc.descendants().find(|n| n.has_tag_name("worldbody")).ok_or("no worldbody")?;
    let mut bodies: Vec<Body> = Vec::new();
    let (mut cam, mut tcp) = (None, None);
    let mut limits = [(-3.14, 3.14); 5];
    fn walk(
        n: roxmltree::Node, parent: Option<usize>, bodies: &mut Vec<Body>, cam: &mut Option<CamDef>, tcp: &mut Option<SiteDef>,
        limits: &mut [(f64, f64); 5],
    ) {
        for c in n.children().filter(|c| c.is_element()) {
            if c.has_tag_name("body") {
                let pos = c.attribute("pos").map(nums::<3>).unwrap_or([0.0; 3]);
                let rot = c.attribute("quat").map(|q| quat_mat(nums::<4>(q))).unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
                let mut joint = None;
                for j in c.children().filter(|j| j.has_tag_name("joint")) {
                    let name = j.attribute("name").unwrap_or("");
                    if let Some(k) = JOINTS.iter().position(|&n| n == name) {
                        let axis = j.attribute("axis").map(nums::<3>).unwrap_or([0.0, 0.0, 1.0]);
                        let jp = j.attribute("pos").map(nums::<3>).unwrap_or([0.0; 3]);
                        joint = Some((k, axis, jp));
                        if k < 5 {
                            if let Some(r) = j.attribute("range") {
                                let r = nums::<2>(r);
                                limits[k] = (r[0], r[1]);
                            }
                        }
                    }
                }
                let meshes = c
                    .children()
                    .filter(|g| g.has_tag_name("geom") && g.attribute("type") == Some("mesh") && g.attribute("class") == Some("visual"))
                    .map(|g| {
                        (
                            g.attribute("mesh").unwrap_or("").to_string(),
                            g.attribute("pos").map(nums::<3>).unwrap_or([0.0; 3]),
                            g.attribute("quat").map(|q| quat_mat(nums::<4>(q))).unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
                        )
                    })
                    .collect();
                let inertial = c.children().find(|x| x.has_tag_name("inertial"));
                let mass = inertial.and_then(|x| x.attribute("mass")).and_then(|m| m.parse().ok()).unwrap_or(0.0);
                let com = inertial.and_then(|x| x.attribute("pos")).map(nums::<3>).unwrap_or([0.0; 3]);
                bodies.push(Body { name: c.attribute("name").unwrap_or("").to_string(), parent, pos, rot, joint, meshes, mass, com });
                let me = bodies.len() - 1;
                for x in c.children().filter(|x| x.is_element()) {
                    if x.has_tag_name("camera") && x.attribute("name") == Some("wrist") {
                        let rot = if let Some(a) = x.attribute("xyaxes") {
                            xyaxes_mat(nums::<6>(a))
                        } else {
                            x.attribute("quat").map(|q| quat_mat(nums::<4>(q))).unwrap()
                        };
                        *cam = Some(CamDef {
                            body: me,
                            pos: x.attribute("pos").map(nums::<3>).unwrap_or([0.0; 3]),
                            rot,
                            fovy_deg: x.attribute("fovy").map(|f| f.parse().unwrap()).unwrap_or(45.0),
                        });
                    }
                    if x.has_tag_name("site") && x.attribute("name") == Some("gripperframe") {
                        *tcp = Some(SiteDef {
                            body: me,
                            pos: x.attribute("pos").map(nums::<3>).unwrap_or([0.0; 3]),
                            rot: x.attribute("quat").map(|q| quat_mat(nums::<4>(q))).unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
                        });
                    }
                }
                walk(c, Some(me), bodies, cam, tcp, limits);
            }
        }
    }
    walk(wb, None, &mut bodies, &mut cam, &mut tcp, &mut limits);
    Ok(Robot { bodies, cam: cam.ok_or("no wrist camera")?, tcp: tcp.ok_or("no gripperframe site")?, limits, joint_offset: [0.0; 6], zero: [0.0; 6], cam_delta: None, cam_k: None, cam_lag_s: 0.0, base_z: 0.0, hand_tilt: [0.0; 3] })
}

/// 세계 틀 자세(위치, 회전)
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct Pose {
    pub p: V3,
    pub r: M3,
}

impl Robot {
    /// 모든 몸체의 세계 자세
    /// 보정 파일을 읽어 넣음. 두 형식:
    /// - ChArUco 풀이(`calib_1124/solution.json`): "K" 3×3(640×480, OpenCV 화소), "dist" [k1 k2 p1 p2 (k3)], "joint_offsets_rad" [5],
    ///   "cam_rotvec_delta" [3] · "cam_pos_delta_m" [3](집게 몸체 틀: R = exp(δ)·R_cam, p = p_cam + δp)
    /// - 직접 값: "joint_offset_rad" [6], "cam_pos" [3], "cam_xyaxes" [6], "K" 3×3 + "size" [w, h](OpenCV 화소), "cam_lag_s"(`pam-arm calib` 이 쓰는 형식)
    pub fn apply_calib(&mut self, path: &Path) -> Result<(), String> {
        let t = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let j: serde_json::Value = serde_json::from_str(&t).map_err(|e| format!("{}: {e}", path.display()))?;
        let arr = |key: &str| -> Option<Vec<f64>> {
            let v = j.get(key)?;
            let mut out = vec![];
            fn flat(v: &serde_json::Value, out: &mut Vec<f64>) {
                match v {
                    serde_json::Value::Array(a) => a.iter().for_each(|x| flat(x, out)),
                    serde_json::Value::Number(n) => out.push(n.as_f64().unwrap_or(0.0)),
                    _ => {}
                }
            }
            flat(v, &mut out);
            Some(out)
        };
        for key in ["joint_offset_rad", "joint_offsets_rad"] {
            if let Some(v) = arr(key).filter(|v| v.len() >= 5) {
                for (i, x) in v.iter().take(6).enumerate() {
                    self.joint_offset[i] = *x;
                }
            }
        }
        if let (Some(p), Some(a)) = (arr("cam_pos"), arr("cam_xyaxes")) {
            if p.len() == 3 && a.len() == 6 {
                self.cam.pos = [p[0], p[1], p[2]];
                self.cam.rot = xyaxes_mat([a[0], a[1], a[2], a[3], a[4], a[5]]);
            }
        }
        if let (Some(r), Some(p)) = (arr("cam_rotvec_delta"), arr("cam_pos_delta_m")) {
            if r.len() == 3 && p.len() == 3 {
                let ang = norm([r[0], r[1], r[2]]);
                let rd = if ang > 1e-12 { axis_angle(scale([r[0], r[1], r[2]], 1.0 / ang), ang) } else { axis_angle([0.0, 0.0, 1.0], 0.0) };
                self.cam.rot = mm(&rd, &self.cam.rot);
                self.cam.pos = add(self.cam.pos, [p[0], p[1], p[2]]);
                self.cam_delta = Some(([p[0], p[1], p[2]], rd));
            }
        }
        if let Some(k) = arr("K").filter(|k| k.len() == 9) {
            let d = arr("dist").unwrap_or_default();
            let g = |i: usize| d.get(i).copied().unwrap_or(0.0);
            let sz = arr("size").filter(|v| v.len() == 2).unwrap_or(vec![640.0, 480.0]);
            self.cam_k = Some(CamK { fx: k[0], fy: k[4], cx: k[2], cy: k[5], w: sz[0] as usize, h: sz[1] as usize, dist: [g(0), g(1), g(2), g(3), g(4)] });
        }
        if let Some(z) = j.get("base_z_m").and_then(|v| v.as_f64()) {
            // 모델 파일이 이미 그 높이에 서 있으면([`xml_at_base`]) 더하지 않는다
            self.base_z = z - self.bodies.iter().find(|b| b.parent.is_none()).map_or(0.0, |b| b.pos[2]);
        }
        if let Some(t) = arr("hand_tilt_rad").filter(|t| t.len() == 3) {
            self.hand_tilt = [t[0], t[1], t[2]];
            // 돌린 뒤에 기운다: 몸체를 기울이고 돌림 축은 제자리에 둔다. 모델 파일이 이미 기울어 있으면([`xml_at_base`]) 그대로
            let ang = norm(self.hand_tilt);
            if let Some(b) = self.bodies.iter_mut().find(|b| ang > 0.0 && b.joint.is_some_and(|(k, a, _)| k == 4 && a == [0.0, 0.0, 1.0])) {
                let u = scale(self.hand_tilt, 1.0 / ang);
                b.rot = mm(&b.rot, &axis_angle(u, ang));
                b.joint = b.joint.map(|(k, a, p)| (k, mv(&axis_angle(u, -ang), a), p));
            }
        }
        if let Some(l) = j.get("cam_lag_s").and_then(|v| v.as_f64()) {
            self.cam_lag_s = l;
        }
        Ok(())
    }
    /// FK 가 모델 각(영점을 이미 더한 참각: 물리 · 계획 · 배운 정책)을 받는 사본. 보정한 로봇은 서보 각(ticks_to_rad)을 받아 안에서 영점을 더하므로,
    /// 거기에 모델 각을 주면 영점이 두 번 들어간다(정책이 손을 14 mm 높게 알고 있었다, 2026-12-24)
    pub fn in_model(&self) -> Robot {
        let mut r = self.clone();
        r.zero = std::array::from_fn(|i| self.zero[i] + self.joint_offset[i]);
        r.joint_offset = [0.0; 6];
        r
    }
    fn bodies_world(&self, q: &[f64; 6]) -> Vec<Pose> {
        let q = &{
            let mut x = *q;
            for i in 0..6 {
                x[i] += self.joint_offset[i];
            }
            x
        };
        let mut out: Vec<Pose> = Vec::with_capacity(self.bodies.len());
        for b in &self.bodies {
            let (pp, pr) = match b.parent {
                Some(i) => (out[i].p, out[i].r),
                None => ([0.0, 0.0, self.base_z], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            };
            let mut p = add(pp, mv(&pr, b.pos));
            let mut r = mm(&pr, &b.rot);
            if let Some((k, axis, jp)) = b.joint {
                // 관절 위치 jp 를 지나는 축 둘레 회전: 몸체 원점이 jp − R·jp 만큼 옮겨짐
                let rj = axis_angle(axis, q[k]);
                let shift = sub(jp, mv(&rj, jp));
                p = add(p, mv(&r, shift));
                r = mm(&r, &rj);
            }
            out.push(Pose { p, r });
        }
        out
    }
    /// 관절각 6 개(rad) → 손목 카메라 세계 자세(MuJoCo cam_xpos · cam_xmat 와 같은 값)
    pub fn camera(&self, q: &[f64; 6]) -> Pose {
        let w = self.bodies_world(q);
        let b = w[self.cam.body];
        Pose { p: add(b.p, mv(&b.r, self.cam.pos)), r: mm(&b.r, &self.cam.rot) }
    }
    /// 집게 기준점(gripperframe) 세계 자세
    pub fn tcp(&self, q: &[f64; 6]) -> Pose {
        let w = self.bodies_world(q);
        let b = w[self.tcp.body];
        Pose { p: add(b.p, mv(&b.r, self.tcp.pos)), r: mm(&b.r, &self.tcp.rot) }
    }
    /// 모든 몸체의 세계 자세(몸체 순서) — 한 번 푼 FK 를 여러 값에 나눠 쓸 때(tcp_in · mesh_pose)
    pub fn frames(&self, q: &[f64; 6]) -> Vec<Pose> {
        self.bodies_world(q)
    }
    /// 가만히 선 자세 q 에서 팔 관절 5 개가 중력을 버티는 토크(N·m, 크기): 링크 질량(MJCF inertial)과 집게에 실린 짐(질량 kg, 세계 무게 가운데 m).
    /// 서보 과부하 판정 · 붓기 자세 고르기가 같은 값을 쓴다
    pub fn gravity_torque(&self, q: &[f64; 6], loads: &[(f64, V3)]) -> [f64; 5] {
        self.gravity_signed(q, loads).map(f64::abs)
    }
    /// gravity_torque 의 부호 있는 값: 중력이 관절 축(MJCF 축 방향)으로 돌리는 토크(N·m). 위치 서보는 이만큼 처진다(÷ kp)
    pub fn gravity_signed(&self, q: &[f64; 6], loads: &[(f64, V3)]) -> [f64; 5] {
        const G: f64 = 9.81;
        let w = self.bodies_world(q);
        let mut out = [0.0; 5];
        for (bi, b) in self.bodies.iter().enumerate() {
            let Some((k, axis, jp)) = b.joint.filter(|j| j.0 < 5) else { continue };
            let a = mv(&w[bi].r, axis);
            let o = add(w[bi].p, mv(&w[bi].r, jp));
            // 이 관절 아래(자식 사슬) 몸체들 + 짐: 중력 모멘트를 관절 축에 내린 것
            let below = |mut i: usize| loop {
                if i == bi {
                    break true;
                }
                match self.bodies[i].parent {
                    Some(p) => i = p,
                    None => break false,
                }
            };
            let mut tq = 0.0;
            for (i, c) in self.bodies.iter().enumerate().filter(|(i, _)| below(*i)) {
                let cw = add(w[i].p, mv(&w[i].r, c.com));
                tq += dot(cross(sub(cw, o), [0.0, 0.0, -c.mass * G]), a);
            }
            for (m, cw) in loads {
                tq += dot(cross(sub(*cw, o), [0.0, 0.0, -m * G]), a);
            }
            out[k] = tq;
        }
        out
    }
    /// frames 에서 집게 기준점 자세(tcp 와 같은 값)
    pub fn tcp_in(&self, w: &[Pose]) -> Pose {
        let b = w[self.tcp.body];
        Pose { p: add(b.p, mv(&b.r, self.tcp.pos)), r: mm(&b.r, &self.tcp.rot) }
    }
    /// 이름이 같은 첫 몸체 번호
    pub fn body_index(&self, name: &str) -> Option<usize> {
        self.bodies.iter().position(|b| b.name == name)
    }
    /// 보이는 메쉬 geom 마다 (몸체 번호, 몸체 안 순번, 메쉬 이름) — visual_meshes 와 같은 순서
    pub fn mesh_geoms(&self) -> Vec<(usize, usize, &str)> {
        self.bodies.iter().enumerate().flat_map(|(i, b)| b.meshes.iter().enumerate().map(move |(k, m)| (i, k, m.0.as_str()))).collect()
    }
    /// frames 에서 메쉬 geom 하나의 세계 자세(visual_meshes 와 같은 값)
    pub fn mesh_pose(&self, w: &[Pose], body: usize, k: usize) -> Pose {
        let (p, (_, gp, gr)) = (&w[body], &self.bodies[body].meshes[k]);
        Pose { p: add(p.p, mv(&p.r, *gp)), r: mm(&p.r, gr) }
    }
    pub fn body_names(&self) -> Vec<String> {
        self.bodies.iter().map(|b| b.name.clone()).collect()
    }
    /// 몸체마다 세계 자세(위치, 사원수 w x y z) — 뷰어가 메쉬를 이 변환 그대로 그림(MuJoCo xpos · xquat 와 같은 값)
    pub fn body_poses(&self, q: &[f64; 6]) -> Vec<(String, V3, [f64; 4])> {
        self.bodies_world(q).iter().zip(&self.bodies).map(|(p, b)| (b.name.clone(), p.p, mat_quat(&p.r))).collect()
    }
    /// 보이는 메쉬 geom 마다 (메쉬 이름, 세계 자세) — 시뮬 렌더러가 팔을 그린다
    pub fn visual_meshes(&self, q: &[f64; 6]) -> Vec<(String, Pose)> {
        let w = self.bodies_world(q);
        let mut out = Vec::new();
        for (b, p) in self.bodies.iter().zip(&w) {
            for (m, gp, gr) in &b.meshes {
                out.push((m.clone(), Pose { p: add(p.p, mv(&p.r, *gp)), r: mm(&p.r, gr) }));
            }
        }
        out
    }
    /// 몸체 원점들의 세계 위치(뷰어에 팔 그리기: 받침 → 어깨 → … → 집게)
    pub fn body_points(&self, q: &[f64; 6]) -> Vec<(String, V3)> {
        self.bodies_world(q).iter().zip(&self.bodies).map(|(p, b)| (b.name.clone(), p.p)).collect()
    }
    pub fn intrinsics(&self, w: usize, h: usize) -> Intr {
        match &self.cam_k {
            Some(k) => Intr::from_k(k, w, h),
            None => Intr::new(w, h, self.cam.fovy_deg),
        }
    }

    /// 세계 점 p 쪽으로 팔을 돌리는 IK 씨앗(팔 자세 이름, 관절 5 개). 어깨 회전 범위(±110°) 안인 것만, 앞 자세부터.
    /// - "front": 어깨 회전으로 p 쪽을 보고 팔을 앞으로 뻗는 자세(front_arm = 어깨 들기 · 팔꿈치 · 손목 굽힘 씨앗).
    /// - "over": 어깨 회전으로 p 반대쪽을 보고 어깨 들기 · 팔꿈치를 뒤로 젖혀 받침 위로 넘겨 뻗는 자세(뒤쪽 물체), 씨앗 OVER_ARMS 마다 하나.
    /// 어깨 회전 축은 받침 원점이 아니라 shoulder 몸체 자리를 지나고, 회전 부호는 FK 로 잰다(이 MJCF 는 + 회전이 오른쪽)
    pub fn reach_seeds(&self, p: V3, front_arm: [f64; 3]) -> Vec<(&'static str, [f64; 5])> {
        let q = [0.0; 6];
        let s = self.body_index("shoulder").map_or([0.0; 3], |i| self.bodies_world(&q)[i].p);
        let t0 = self.tcp(&q).p;
        let t1 = self.tcp(&[0.1, 0.0, 0.0, 0.0, 0.0, 0.0]).p;
        let base_ang = (t0[1] - s[1]).atan2(t0[0] - s[0]);
        let sign = if (t1[1] - s[1]).atan2(t1[0] - s[0]) > base_ang { 1.0 } else { -1.0 };
        let ang = (p[1] - s[1]).atan2(p[0] - s[0]);
        let wrap = |a: f64| (a + std::f64::consts::PI).rem_euclid(2.0 * std::f64::consts::PI) - std::f64::consts::PI;
        let (lo, hi) = self.limits[0];
        let mut out = vec![];
        let pf = sign * wrap(ang - base_ang);
        if (lo..=hi).contains(&pf) {
            out.push(("front", [pf, front_arm[0], front_arm[1], front_arm[2], 0.0]));
        }
        let pr = sign * wrap(ang - base_ang - std::f64::consts::PI);
        if (lo..=hi).contains(&pr) {
            out.extend(OVER_ARMS.iter().map(|o| ("over", [pr, o[0], o[1], o[2], 0.0])));
        }
        out
    }

    /// 집게 기준점(gripperframe) 자리 IK: tcp 를 target 에, 접근 축(gripperframe x)을 approach 쪽으로(위에서 누르기 · 밀기).
    /// view_ik 와 같은 감쇠 최소제곱. 관절 5 개(rad)와 위치 오차(m)
    pub fn tcp_ik(&self, target: V3, approach: V3, seed: &[f64; 5]) -> Option<([f64; 5], f64)> {
        let want = unit(approach);
        let f = |q: &[f64; 5]| -> [f64; 6] {
            let t = self.tcp(&[q[0], q[1], q[2], q[3], q[4], 0.0]);
            let ep = sub(target, t.p);
            let ax = col(&t.r, 0);
            let er = cross(ax, want);
            [ep[0], ep[1], ep[2], 0.05 * er[0], 0.05 * er[1], 0.05 * er[2]]
        };
        let q = self.dls(seed, f);
        let e = f(&q);
        let pe = (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt();
        (pe < 0.004).then_some((q, pe))
    }

    /// 접근 축 방향을 풀이에 맡기는 집게 기준점 IK(가능하면 아래로 곧게: 약한 무게로 끌어당김). 받침 위로 넘겨 뒤로 뻗는 자세는
    /// 손목 굽힘이 범위 끝이라 닿는 점마다 기울기가 하나로 정해지고, 접근 축은 팔 평면(어깨 회전 축과 점을 지나는 세로 평면) 안에 놓인다.
    /// 손목 돌림은 씨앗 값에 묶는다(돌림이 기준점을 옮겨 버리지 않게). 접근 축이 아래(z 성분 −0.3 아래)를 향한 해만. 관절 5 개와 위치 오차(m)
    pub fn tcp_ik_free(&self, target: V3, seed: &[f64; 5]) -> Option<([f64; 5], f64)> {
        let f = |q: &[f64; 5]| -> [f64; 6] {
            let t = self.tcp(&[q[0], q[1], q[2], q[3], q[4], 0.0]);
            let ep = sub(target, t.p);
            [ep[0], ep[1], ep[2], -0.002 * (col(&t.r, 0)[2] + 1.0), 0.1 * (seed[4] - q[4]), 0.0]
        };
        let q = self.dls(seed, f);
        let t = self.tcp(&[q[0], q[1], q[2], q[3], q[4], 0.0]);
        let pe = norm(sub(target, t.p));
        (pe < 0.004 && col(&t.r, 0)[2] < -0.3).then_some((q, pe))
    }

    /// 감쇠 최소제곱(수치 자코비안, 관절 범위 안, 걸음 0.2 rad 상한)으로 오차 f 를 0 으로
    fn dls(&self, seed: &[f64; 5], f: impl Fn(&[f64; 5]) -> [f64; 6]) -> [f64; 5] {
        let mut q = *seed;
        for _ in 0..300 {
            let e = f(&q);
            let mut jac = [[0.0; 5]; 6];
            for j in 0..5 {
                let mut q2 = q;
                q2[j] += 1e-5;
                let e2 = f(&q2);
                for i in 0..6 {
                    jac[i][j] = -(e2[i] - e[i]) / 1e-5;
                }
            }
            let mut a = [[0.0; 6]; 6];
            for i in 0..6 {
                for k in 0..6 {
                    a[i][k] = (0..5).map(|j| jac[i][j] * jac[k][j]).sum::<f64>() + if i == k { 1e-5 } else { 0.0 };
                }
            }
            let y = solve6(a, e);
            let mut small = true;
            for j in 0..5 {
                let d: f64 = (0..6).map(|i| jac[i][j] * y[i]).sum();
                q[j] = (q[j] + d.clamp(-0.2, 0.2)).clamp(self.limits[j].0, self.limits[j].1);
                if d.abs() > 1e-7 {
                    small = false;
                }
            }
            if small {
                break;
            }
        }
        q
    }

    /// 확인용 보기 자세: 물체 o 를 카메라 광축 가운데에 두고, 물체 위 h 높이 · 베이스 쪽으로 back 만큼 물러선 카메라 위치.
    /// 여러 (h, back) 조합을 감쇠 최소제곱(수치 자코비안)으로 풀어 오차가 가장 작은 것. 관절 5 개(rad), 오차(m, rad)
    pub fn view_ik(&self, o: V3, seed: &[f64; 5]) -> Option<ViewSol> {
        self.view_ik_at(o, seed, &[(0.20, 0.08), (0.18, 0.06), (0.22, 0.10), (0.16, 0.05), (0.24, 0.12), (0.20, 0.0)])
    }

    /// view_ik 를 주어진 (높이 h, 물러섬 back) 후보로(앞 것부터 시도)
    pub fn view_ik_at(&self, o: V3, seed: &[f64; 5], hb: &[(f64, f64)]) -> Option<ViewSol> {
        let mut best: Option<ViewSol> = None;
        let horiz = unit([-o[0], -o[1], 0.0]);
        for &(h, back) in hb {
            let target = add(add(o, [0.0, 0.0, h]), scale(horiz, back));
            let fwd_want = unit(sub(o, target));
            let mut q = *seed;
            let f = |q: &[f64; 5]| -> [f64; 6] {
                let c = self.camera(&[q[0], q[1], q[2], q[3], q[4], 0.0]);
                let ep = sub(target, c.p);
                let fwd = scale(col(&c.r, 2), -1.0);
                let er = cross(fwd, fwd_want);
                [ep[0], ep[1], ep[2], 0.1 * er[0], 0.1 * er[1], 0.1 * er[2]]
            };
            for _ in 0..200 {
                let e = f(&q);
                let mut jac = [[0.0; 5]; 6];
                for j in 0..5 {
                    let mut q2 = q;
                    q2[j] += 1e-5;
                    let e2 = f(&q2);
                    for i in 0..6 {
                        jac[i][j] = -(e2[i] - e[i]) / 1e-5;
                    }
                }
                // dq = Jᵀ (J Jᵀ + λI)⁻¹ e
                let mut a = [[0.0; 6]; 6];
                for i in 0..6 {
                    for k in 0..6 {
                        a[i][k] = (0..5).map(|j| jac[i][j] * jac[k][j]).sum::<f64>() + if i == k { 1e-5 } else { 0.0 };
                    }
                }
                let y = solve6(a, e);
                let mut small = true;
                for j in 0..5 {
                    let d: f64 = (0..6).map(|i| jac[i][j] * y[i]).sum();
                    q[j] = (q[j] + d.clamp(-0.2, 0.2)).clamp(self.limits[j].0, self.limits[j].1);
                    if d.abs() > 1e-7 {
                        small = false;
                    }
                }
                if small {
                    break;
                }
            }
            let c = self.camera(&[q[0], q[1], q[2], q[3], q[4], 0.0]);
            let pe = norm(sub(target, c.p));
            let fwd = scale(col(&c.r, 2), -1.0);
            let ae = dot(fwd, fwd_want).clamp(-1.0, 1.0).acos();
            // 카메라가 책상 위 5 cm 이상
            if c.p[2] < DESK_Z + 0.05 {
                continue;
            }
            let cost = pe + 0.05 * ae;
            if best.as_ref().is_none_or(|b| cost < b.pos_err_m + 0.05 * b.ang_err_rad) {
                best = Some(ViewSol { joints: q, cam_pos: c.p, pos_err_m: pe, ang_err_rad: ae });
            }
            if pe < 0.002 && ae < 0.02 {
                break;
            }
        }
        best
    }
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct ViewSol {
    pub joints: [f64; 5],
    pub cam_pos: V3,
    pub pos_err_m: f64,
    pub ang_err_rad: f64,
}

fn solve6(mut a: [[f64; 6]; 6], mut b: [f64; 6]) -> [f64; 6] {
    for i in 0..6 {
        let p = (i..6).max_by(|&x, &y| a[x][i].abs().total_cmp(&a[y][i].abs())).unwrap();
        a.swap(i, p);
        b.swap(i, p);
        let d = a[i][i];
        if d.abs() < 1e-15 {
            continue;
        }
        for r in 0..6 {
            if r != i {
                let f = a[r][i] / d;
                for c in i..6 {
                    a[r][c] -= f * a[i][c];
                }
                b[r] -= f * b[i];
            }
        }
    }
    let mut x = [0.0; 6];
    for i in 0..6 {
        x[i] = if a[i][i].abs() < 1e-15 { 0.0 } else { b[i] / a[i][i] };
    }
    x
}

// ------------------------------------------------------------------ 카메라 내부 + 투영
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct Intr {
    pub w: usize,
    pub h: usize,
    /// 가로 초점 거리(화소)
    pub f: f64,
    pub cx: f64,
    pub cy: f64,
    /// 세로 초점 거리(화소)
    pub fy: f64,
    /// 왜곡 k1 k2 p1 p2 k3(OpenCV, 0 이면 바늘구멍)
    pub dist: [f64; 5],
}
impl Intr {
    pub fn new(w: usize, h: usize, fovy_deg: f64) -> Intr {
        let f = (h as f64 / 2.0) / (fovy_deg.to_radians() / 2.0).tan();
        Intr { w, h, f, cx: w as f64 / 2.0, cy: h as f64 / 2.0, fy: f, dist: [0.0; 5] }
    }
    /// 보정한 내부 파라미터를 사진 크기 w×h 에 맞춤(화소 중심 규칙: 이 모듈은 화소 (u, v) 의 중심이 u + 0.5)
    pub fn from_k(k: &CamK, w: usize, h: usize) -> Intr {
        let s = w as f64 / k.w as f64;
        Intr { w, h, f: k.fx * s, fy: k.fy * s, cx: (k.cx + 0.5) * s, cy: (k.cy + 0.5) * s, dist: k.dist }
    }
    /// 크기만 바꾼 것(왜곡 같음)
    pub fn scaled(&self, s: f64) -> Intr {
        Intr { w: (self.w as f64 * s) as usize, h: (self.h as f64 * s) as usize, f: self.f * s, fy: self.fy * s, cx: self.cx * s, cy: self.cy * s, dist: self.dist }
    }
    fn distorted(&self) -> bool {
        self.dist.iter().any(|d| *d != 0.0)
    }
    /// 바늘구멍 정규 좌표(x 오른쪽, y 아래) → 왜곡된 정규 좌표. 사진 대각 반지름의 1.5 배 밖(다항식이 꺾이는 곳)은
    /// 그 반지름에서의 값을 비례로 늘림(화면 밖 점 · 카메라 바로 앞 집게 꼭짓점도 단조롭게)
    fn distort(&self, x: f64, y: f64) -> (f64, f64) {
        let rmax2 = 2.25 * ((self.w as f64 / 2.0 / self.f).powi(2) + (self.h as f64 / 2.0 / self.fy).powi(2));
        let r2 = x * x + y * y;
        if r2 > rmax2 {
            let s = (rmax2 / r2).sqrt();
            let (a, b) = self.distort_raw(x * s, y * s);
            return (a / s, b / s);
        }
        self.distort_raw(x, y)
    }
    fn distort_raw(&self, x: f64, y: f64) -> (f64, f64) {
        let [k1, k2, p1, p2, k3] = self.dist;
        let r2 = x * x + y * y;
        let rad = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
        (x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x), y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y)
    }
    /// 카메라 틀 점(x 오른쪽, y 위, −z 앞) → 화소(앞 거리 0.02 m 안쪽은 None)
    pub fn project_cam(&self, pc: V3) -> Option<(f64, f64)> {
        if pc[2] >= -0.003 {
            return None;
        }
        let (x, y) = (pc[0] / -pc[2], -pc[1] / -pc[2]);
        let (x, y) = if self.distorted() { self.distort(x, y) } else { (x, y) };
        Some((self.cx + self.f * x, self.cy + self.fy * y))
    }
    /// 화소 → 카메라 틀 광선(z = −1 로 맞춘 방향: [x, y, −1], x 오른쪽 · y 위). 왜곡은 되풀이로 풂
    pub fn cam_dir(&self, u: f64, v: f64) -> V3 {
        let (xd, yd) = ((u - self.cx) / self.f, (v - self.cy) / self.fy);
        let (mut x, mut y) = (xd, yd);
        if self.distorted() {
            for _ in 0..8 {
                let (dx, dy) = self.distort(x, y);
                x -= dx - xd;
                y -= dy - yd;
            }
        }
        [x, -y, -1.0]
    }
    /// 세계 점 → 화소(카메라 앞이 아니면 None), 카메라까지 앞 거리(m)
    pub fn project(&self, cam: &Pose, pw: V3) -> Option<(f64, f64, f64)> {
        let pc = mtv(&cam.r, sub(pw, cam.p));
        if pc[2] >= -0.02 {
            return None;
        }
        let (u, v) = self.project_cam(pc)?;
        Some((u, v, -pc[2]))
    }
    /// 화소 → 세계 광선 방향(단위)
    pub fn ray(&self, cam: &Pose, u: f64, v: f64) -> V3 {
        unit(mv(&cam.r, self.cam_dir(u, v)))
    }
}

/// 깊이 공급자: 화소 광선이 장면과 만나는 세계 점. 지금은 책상 평면(+ 물체 높이), 나중에 학습한 깊이망으로 갈아 끼운다.
pub trait DepthSource: Send + Sync {
    /// 화소 (u, v) 의 세계 점. `h` = 그 화소가 놓인 면의 책상 위 높이 추정(m, 모르면 0)
    fn point(&self, cam: &Pose, intr: &Intr, u: f64, v: f64, h: f64) -> Option<V3>;
    fn name(&self) -> &'static str;
}

/// 책상 평면 z = DESK_Z + h 와 광선의 교점
pub struct DeskPlane {
    pub desk_z: f64,
}
impl DepthSource for DeskPlane {
    fn point(&self, cam: &Pose, intr: &Intr, u: f64, v: f64, h: f64) -> Option<V3> {
        let d = intr.ray(cam, u, v);
        if d[2] > -0.05 {
            return None; // 수평에 가깝거나 위를 봄
        }
        let t = (self.desk_z + h - cam.p[2]) / d[2];
        if !(0.02..=1.5).contains(&t) {
            return None;
        }
        Some(add(cam.p, scale(d, t)))
    }
    fn name(&self) -> &'static str {
        "desk-plane"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// 손 기울기: 모델 파일에 넣은 것과 보정으로 넣은 것이 같고, 어느 돌림에서나 손이 돌림 축 끝에서 같은 만큼 기운다
    #[test]
    fn hand_tilt_leans_the_whole_hand_after_the_roll() {
        let Some(xml) = robot_xml_in(&data_roots()) else { return };
        let tilt = [-0.0229, 0.0308, 0.0069];
        let j = std::env::temp_dir().join(format!("tilt{}.json", std::process::id()));
        std::fs::write(&j, format!(r#"{{"hand_tilt_rad": {tilt:?}}}"#)).unwrap();
        let (r0, mut r1) = (load(&xml).unwrap(), load(&xml).unwrap());
        r1.apply_calib(&j).unwrap();
        let file = xml_at_base(&xml, 0.0, tilt).unwrap();
        let mut r2 = load(&file).unwrap();
        r2.apply_calib(&j).unwrap(); // 두 번 기울이지 않는다
        let _ = (std::fs::remove_file(&j), std::fs::remove_file(&file));
        let g = r0.body_index("gripper").unwrap();
        let lean = axis_angle(scale(tilt, 1.0 / norm(tilt)), norm(tilt));
        for roll in [-1.6, -0.5, 0.0, 1.2] {
            let q = [0.2, -0.6, 0.9, 0.8, roll, 0.3];
            let (a, b, c) = (r0.bodies_world(&q)[g], r1.bodies_world(&q)[g], r2.bodies_world(&q)[g]);
            let want = mm(&a.r, &lean);
            for i in 0..3 {
                assert!((a.p[i] - b.p[i]).abs() < 1e-9 && (a.p[i] - c.p[i]).abs() < 1e-9);
                (0..3).for_each(|k| assert!((want[i][k] - b.r[i][k]).abs() < 1e-9 && (b.r[i][k] - c.r[i][k]).abs() < 1e-5));
            }
        }
    }
    #[test]
    fn grip_holds_past_empty_stop() {
        // 빈손 닫힘(1354 틱) 둘레는 빈손, 15 틱 넘게 벌어져 멈춰야 쥠(벽 두께 1.5 mm 병뚜껑 벽을 거의 닫힌 턱으로 문 1355–1356 틱은 빈손)
        let q = |t: f64| ticks_to_rad(&[2047.0, 2047.0, 2047.0, 2047.0, 2047.0, t])[5];
        assert!(!grip_holds(q(1333.0)) && !grip_holds(q(1356.0)) && !grip_holds(q(1369.0)));
        assert!(grip_holds(q(1370.0)) && grip_holds(q(1603.0)));
    }

    #[test]
    fn ticks_model_round_trip() {
        // 틱 ↔ 모델 각은 서로 거꿀이고, 영점 보정은 FK 가 ticks_to_rad 에 더하는 값과 같다
        let off = [0.0, 0.042, -0.013, -0.088, 0.050, 0.0];
        let q = [0.3, -1.2, 1.4, 0.9, -0.2, 0.4];
        let t = ticks_from_model(&off, &q);
        let back = model_from_ticks(&off, &t);
        for i in 0..6 {
            assert!((back[i] - q[i]).abs() < 1e-12, "{i}: {} != {}", back[i], q[i]);
        }
        let r = ticks_to_rad(&t);
        for i in 0..6 {
            assert!((r[i] + off[i] - q[i]).abs() < 1e-12);
        }
        assert!((ticks_from_model(&[0.0; 6], &[0.0, 0.0, 0.0, 0.0, 0.0, GRIP_RAD0])[5] - GRIP_TICK0).abs() < 1e-9);
    }
    #[test]
    fn project_backproject_round_trip() {
        let xml = robot_xml();
        let r = load(&xml).unwrap_or_else(|e| panic!("{}: {e}", xml.display()));
        let q = [0.1, -0.2, 0.3, 1.2, -0.4, 0.5];
        let cam = r.camera(&q);
        let intr = r.intrinsics(640, 480);
        let dp = DeskPlane { desk_z: DESK_Z };
        let p = dp.point(&cam, &intr, 300.0, 200.0, 0.0).unwrap();
        let (u, v, _) = intr.project(&cam, p).unwrap();
        assert!((u - 300.0).abs() < 1e-6 && (v - 200.0).abs() < 1e-6);
        assert!((p[2] - DESK_Z).abs() < 1e-9);
    }
}


// ------------------------------------------------------------------ 자기 마스크(손목 카메라에 보이는 집게)
/// 손목 카메라에 보이는 집게 몸체(고정 턱 포함)와 움직이는 턱의 메쉬를 지금 집게 열림으로 카메라에 그려 만든 마스크.
/// 카메라가 집게 몸체에 붙어 있어 마스크는 집게 열림에만 달려 있다(열림 0.02 칸마다 기억해 둠).
pub struct SelfMask {
    /// (몸체 번호, 몸체 틀 삼각형들)
    parts: Vec<(usize, Vec<[V3; 3]>)>,
    cache: std::sync::Mutex<std::collections::HashMap<(i32, usize, usize), std::sync::Arc<Vec<u8>>>>,
    /// 마스크 축소 배율(화소 SCALE 개 = 마스크 칸 하나)
    pub scale: usize,
}

fn read_stl(p: &Path) -> Result<Vec<[V3; 3]>, String> {
    let b = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
    if b.len() < 84 {
        return Err(format!("{}: short stl", p.display()));
    }
    let n = u32::from_le_bytes([b[80], b[81], b[82], b[83]]) as usize;
    if b.len() < 84 + n * 50 {
        return Err(format!("{}: ascii stl unsupported", p.display()));
    }
    let f = |o: usize| f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]) as f64;
    Ok((0..n)
        .map(|i| {
            let o = 84 + i * 50 + 12;
            [[f(o), f(o + 4), f(o + 8)], [f(o + 12), f(o + 16), f(o + 20)], [f(o + 24), f(o + 28), f(o + 32)]]
        })
        .collect())
}

/// 메쉬 읽기: 이름이 `mm:` 로 시작하면 mm 단위 STL(× 0.001), 아니면 MJCF meshdir 의 `<이름>.stl`(m)
fn load_mesh(meshdir: &Path, name: &str) -> Result<Vec<[V3; 3]>, String> {
    match name.strip_prefix("mm:") {
        Some(rel) => Ok(read_stl(&meshdir.join(format!("{rel}.stl")))?.into_iter().map(|t| t.map(|v| scale(v, 0.001))).collect()),
        None => read_stl(&meshdir.join(format!("{name}.stl"))),
    }
}

impl Robot {
    /// mm 단위 STL 을 몸체에 변환 없이 붙임(손목 카메라 고정대: skillarm So101Model::attach_mesh_mm 과 같은 규칙).
    /// `rel` 은 meshdir 기준 경로(확장자 뺌). 원본 MJCF 는 고치지 않음
    pub fn attach_mesh_mm(&mut self, body: &str, rel: &str) -> Result<(), String> {
        let b = self.bodies.iter_mut().find(|b| b.name == body).ok_or_else(|| format!("no body {body}"))?;
        b.meshes.push((format!("mm:{rel}"), [0.0; 3], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]));
        Ok(())
    }
}

impl SelfMask {
    /// `meshdir` = MJCF 의 assets 폴더, `bodies` = 그릴 몸체 이름들
    pub fn new(robot: &Robot, meshdir: &Path, bodies: &[&str], scale: usize) -> Result<SelfMask, String> {
        let mut parts = vec![];
        for (bi, b) in robot.bodies.iter().enumerate() {
            if !bodies.contains(&b.name.as_str()) {
                continue;
            }
            let mut tris = vec![];
            for (mesh, pos, rot) in &b.meshes {
                for t in load_mesh(meshdir, mesh)? {
                    tris.push(t.map(|v| add(*pos, mv(rot, v))));
                }
            }
            parts.push((bi, tris));
        }
        Ok(SelfMask { parts, cache: Default::default(), scale })
    }
    /// 집게 각(rad)에서의 마스크((w/scale)×(h/scale), 1 = 집게). 화면 밖 · 카메라 뒤 삼각형은 건너뜀, 1 칸 넓힘
    pub fn mask(&self, robot: &Robot, grip_q: f64, intr: &Intr) -> std::sync::Arc<Vec<u8>> {
        let key = ((grip_q / 0.02).round() as i32, intr.w, intr.h);
        if let Some(m) = self.cache.lock().unwrap().get(&key) {
            return m.clone();
        }
        let q = [0.0, 0.0, 0.0, 0.0, 0.0, key.0 as f64 * 0.02];
        let m = std::sync::Arc::new(self.render(robot, &q, intr));
        self.cache.lock().unwrap().insert(key, m.clone());
        m
    }
    /// 관절값 q 그대로 그린 마스크(기억 안 함): 집게 몸체 밖의 팔 부분(손목 · 팔뚝 · 받침)처럼 자세마다 다른 것
    pub fn render(&self, robot: &Robot, q: &[f64; 6], intr: &Intr) -> Vec<u8> {
        let w = robot.bodies_world(q);
        let cam = robot.camera(q);
        let (mw, mh) = (intr.w / self.scale, intr.h / self.scale);
        let mut m = vec![0u8; mw * mh];
        let s = self.scale as f64;
        for (bi, tris) in &self.parts {
            let bp = w[*bi];
            for t in tris {
                let mut p2 = [[0.0f64; 2]; 3];
                let mut ok = true;
                for k in 0..3 {
                    let pw = add(bp.p, mv(&bp.r, t[k]));
                    let pc = mtv(&cam.r, sub(pw, cam.p));
                    let Some((pu, pv)) = intr.project_cam(pc) else {
                        ok = false;
                        break;
                    };
                    p2[k] = [pu / s, pv / s];
                }
                if !ok {
                    continue;
                }
                let x0 = p2.iter().map(|p| p[0]).fold(f64::MAX, f64::min).floor().max(0.0) as i64;
                let x1 = p2.iter().map(|p| p[0]).fold(f64::MIN, f64::max).ceil().min(mw as f64 - 1.0) as i64;
                let y0 = p2.iter().map(|p| p[1]).fold(f64::MAX, f64::min).floor().max(0.0) as i64;
                let y1 = p2.iter().map(|p| p[1]).fold(f64::MIN, f64::max).ceil().min(mh as f64 - 1.0) as i64;
                if x1 < x0 || y1 < y0 {
                    continue;
                }
                let e = |a: [f64; 2], b: [f64; 2], p: [f64; 2]| (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
                let area = e(p2[0], p2[1], p2[2]);
                if area.abs() < 1e-9 {
                    continue;
                }
                for y in y0..=y1 {
                    for x in x0..=x1 {
                        let p = [x as f64 + 0.5, y as f64 + 0.5];
                        let (a, b, c) = (e(p2[1], p2[2], p), e(p2[2], p2[0], p), e(p2[0], p2[1], p));
                        if (a >= 0.0 && b >= 0.0 && c >= 0.0) || (a <= 0.0 && b <= 0.0 && c <= 0.0) {
                            m[y as usize * mw + x as usize] = 1;
                        }
                    }
                }
            }
        }
        // 1 칸 넓힘(보정 · 메쉬 오차 여유)
        let src = m.clone();
        for y in 0..mh {
            for x in 0..mw {
                if src[y * mw + x] == 1 {
                    for dy in -1i64..=1 {
                        for dx in -1i64..=1 {
                            let (xx, yy) = (x as i64 + dx, y as i64 + dy);
                            if xx >= 0 && yy >= 0 && (xx as usize) < mw && (yy as usize) < mh {
                                m[yy as usize * mw + xx as usize] = 1;
                            }
                        }
                    }
                }
            }
        }
        m
    }
}

// ------------------------------------------------------------------ 뷰어용 로봇 모델(sgview robot.json + GLB)
fn rpy(r: &M3) -> [f64; 3] {
    // URDF rpy: R = Rz(yaw) Ry(pitch) Rx(roll)
    let p = (-r[2][0]).clamp(-1.0, 1.0).asin();
    if r[2][0].abs() > 1.0 - 1e-9 {
        // 숙임 ±90°(짐벌 잠김): 돌림 · 방향이 한 축으로 겹침 → 방향 0, R = Ry(p) Rx(r) 에서 돌림(뷰어 팔의 팔꿈치 아래가 어긋났다)
        return [(-r[1][2]).atan2(r[1][1]), p, 0.0];
    }
    [r[2][1].atan2(r[2][2]), p, r[1][0].atan2(r[0][0])]
}

#[cfg(test)]
mod rpy_tests {
    use super::*;
    /// rpy → 행렬이 원래 행렬로 돌아옴(짐벌 잠김 포함: SO-101 upper_arm 의 쿼터니언 0.5 −0.5 −0.5 −0.5)
    #[test]
    fn rpy_round_trip() {
        let back = |e: [f64; 3]| mm(&axis_angle([0.0, 0.0, 1.0], e[2]), &mm(&axis_angle([0.0, 1.0, 0.0], e[1]), &axis_angle([1.0, 0.0, 0.0], e[0])));
        for q in [[0.5, -0.5, -0.5, -0.5], [0.707107, 0.0, 0.707107, 0.0], [0.9, 0.1, -0.3, 0.2], [0.0172091, -0.0172091, 0.706897, 0.706897]] {
            let n = q.iter().map(|x| x * x).sum::<f64>().sqrt();
            let m = quat_mat(q.map(|x| x / n));
            let b = back(rpy(&m));
            for i in 0..3 {
                for j in 0..3 {
                    assert!((m[i][j] - b[i][j]).abs() < 1e-5, "{q:?}: {m:?} vs {b:?}");
                }
            }
        }
    }
}

/// 삼각형들 → GLB(위치 + 면 법선, 재질 색 하나). `grid` m 칸으로 꼭짓점을 모아 작은 삼각형을 줄인다
fn glb(tris: &[[V3; 3]], grid: f64, color: [f32; 3]) -> Vec<u8> {
    let q = |v: V3| [(v[0] / grid).round() as i64, (v[1] / grid).round() as i64, (v[2] / grid).round() as i64];
    let mut seen = std::collections::HashSet::new();
    let (mut pos, mut nrm) = (Vec::<f32>::new(), Vec::<f32>::new());
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for t in tris {
        let k = [q(t[0]), q(t[1]), q(t[2])];
        if k[0] == k[1] || k[1] == k[2] || k[0] == k[2] {
            continue;
        }
        let mut ks = k;
        ks.sort();
        if !seen.insert(ks) {
            continue;
        }
        let v: Vec<V3> = k.iter().map(|a| [a[0] as f64 * grid, a[1] as f64 * grid, a[2] as f64 * grid]).collect();
        let n = unit(cross(sub(v[1], v[0]), sub(v[2], v[0])));
        for p in &v {
            for c in 0..3 {
                let x = p[c] as f32;
                pos.push(x);
                nrm.push(n[c] as f32);
                lo[c] = lo[c].min(x);
                hi[c] = hi[c].max(x);
            }
        }
    }
    let n = pos.len() / 3;
    let mut bin: Vec<u8> = pos.iter().chain(nrm.iter()).flat_map(|x| x.to_le_bytes()).collect();
    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1}},"material":0}}]}}],"materials":[{{"pbrMetallicRoughness":{{"baseColorFactor":[{},{},{},1],"metallicFactor":0.1,"roughnessFactor":0.7}}}}],"buffers":[{{"byteLength":{}}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":{}}},{{"buffer":0,"byteOffset":{},"byteLength":{}}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":{n},"type":"VEC3","min":[{},{},{}],"max":[{},{},{}]}},{{"bufferView":1,"componentType":5126,"count":{n},"type":"VEC3"}}]}}"#,
        color[0], color[1], color[2], bin.len(), n * 12, n * 12, n * 12, lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]
    );
    let mut jb = json.into_bytes();
    while jb.len() % 4 != 0 {
        jb.push(b' ');
    }
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    let total = 12 + 8 + jb.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total);
    out.extend(b"glTF");
    out.extend(2u32.to_le_bytes());
    out.extend((total as u32).to_le_bytes());
    out.extend((jb.len() as u32).to_le_bytes());
    out.extend(b"JSON");
    out.extend(jb);
    out.extend((bin.len() as u32).to_le_bytes());
    out.extend(b"BIN\0");
    out.extend(bin);
    out
}

impl Robot {
    /// sgview 뷰어가 읽는 로봇 모델(robot.json: 링크 · 관절 트리, 메쉬마다 GLB)을 out 폴더에 쓴다. 관절 이름은 MJCF 그대로.
    /// "mount": "fixed" = 받침이 세계에 고정된 팔(뷰어는 장면마다 받은 받침 자세 · 관절값으로 그림)
    pub fn export_viewer_assets(&self, meshdir: &Path, out: &Path) -> Result<usize, String> {
        std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
        let mut links = vec![];
        let mut joints = vec![];
        let mut written = std::collections::HashSet::new();
        let r3 = |x: f64| (x * 1e6).round() / 1e6;
        for b in &self.bodies {
            let mut vis = vec![];
            for (mesh, pos, rot) in &b.meshes {
                let base = mesh.rsplit('/').next().unwrap_or(mesh).trim_start_matches("mm:");
                let f = format!("{base}.glb");
                if written.insert(f.clone()) {
                    let tris = load_mesh(meshdir, mesh)?;
                    let color = if mesh.starts_with("sts3215") { [0.12, 0.12, 0.14] } else if mesh.starts_with("mm:") { [0.2, 0.22, 0.26] } else { [0.55, 0.57, 0.6] };
                    std::fs::write(out.join(&f), glb(&tris, 0.0015, color)).map_err(|e| e.to_string())?;
                }
                let e = rpy(rot);
                vis.push(format!(r#"{{"mesh":"{f}","xyz":[{},{},{}],"rpy":[{},{},{}]}}"#, r3(pos[0]), r3(pos[1]), r3(pos[2]), r3(e[0]), r3(e[1]), r3(e[2])));
            }
            links.push(format!(r#"{{"name":"{}","visuals":[{}]}}"#, b.name, vis.join(",")));
            if let Some(p) = b.parent {
                let e = rpy(&b.rot);
                let (name, ty, axis, lim) = match b.joint {
                    Some((k, ax, _)) => {
                        let l = if k < 5 { self.limits[k] } else { (GRIP_RAD0, 2.0) };
                        (JOINTS[k].to_string(), "revolute", ax, format!("[{},{}]", l.0, l.1))
                    }
                    None => (format!("{}_fixed", b.name), "fixed", [0.0, 0.0, 1.0], "null".into()),
                };
                joints.push(format!(
                    r#"{{"name":"{name}","type":"{ty}","parent":"{}","child":"{}","xyz":[{},{},{}],"rpy":[{},{},{}],"axis":[{},{},{}],"limit":{lim}}}"#,
                    self.bodies[p].name, b.name, r3(b.pos[0]), r3(b.pos[1]), r3(b.pos[2]), r3(e[0]), r3(e[1]), r3(e[2]), axis[0], axis[1], axis[2]
                ));
            }
        }
        let order: Vec<String> = JOINTS.iter().map(|j| format!("\"{j}\"")).collect();
        let json = format!(
            r#"{{"root":"{}","mount":"fixed","links":[{}],"joints":[{}],"movable":[{}],"joint_order":[{}],"home":{{}}}}"#,
            self.bodies[0].name,
            links.join(","),
            joints.join(","),
            order.join(","),
            order.join(",")
        );
        std::fs::write(out.join("robot.json"), json).map_err(|e| e.to_string())?;
        Ok(written.len())
    }
}

#[cfg(test)]
mod data_root_tests {
    use super::*;

    #[test]
    fn worktree_finds_data_in_its_main_checkout() {
        // 본 저장소 main(Cargo.toml · kin · 데이터) 과 그 worktree wt(Cargo.toml · kin, 데이터 없음, `.git` 파일이 main/.git/worktrees/wt 를 가리킴)
        let t = std::env::temp_dir().join(format!("pam_roots_{}", std::process::id()));
        let (main, wt) = (t.join("main"), t.join("wt"));
        let gd = main.join(".git").join("worktrees").join("wt");
        for d in [main.join("kin"), main.join("data").join("sim").join("gso").join("Mug"), wt.join("kin"), gd.clone()] {
            std::fs::create_dir_all(d).unwrap();
        }
        std::fs::write(main.join("Cargo.toml"), "").unwrap();
        std::fs::write(wt.join("Cargo.toml"), "").unwrap();
        std::fs::write(wt.join(".git"), format!("gitdir: {}\n", gd.display())).unwrap();
        std::fs::write(gd.join("commondir"), "../..\n").unwrap();
        let m = main_checkout(&wt).expect("worktree 의 본 저장소");
        assert_eq!(m.canonicalize().unwrap(), main.canonicalize().unwrap());
        assert!(main_checkout(&main).is_none());
        let rel = Path::new("data/sim/gso/Mug");
        let got = find_data_in(&[wt.clone(), m], rel).unwrap();
        assert!(got.is_dir());
        let e = find_data_in(&[wt.clone()], Path::new("data/sim/gso/None")).unwrap_err();
        assert!(e.contains("looked in") && e.contains("pam-arm models fetch"));
        let _ = std::fs::remove_dir_all(&t);
    }
}

#[cfg(test)]
mod dist_tests {
    use super::*;
    #[test]
    fn distorted_round_trip() {
        let k = CamK { fx: 746.2, fy: 747.9, cx: 313.4, cy: 297.8, w: 640, h: 480, dist: [0.1457, -0.1972, 0.0263, -0.0128, 0.0] };
        let i = Intr::from_k(&k, 512, 384);
        let cam = Pose { p: [0.0; 3], r: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] };
        for (u, v) in [(5.0, 5.0), (256.0, 192.0), (500.0, 380.0), (100.0, 300.0)] {
            let d = i.ray(&cam, u, v);
            let (u2, v2, _) = i.project(&cam, scale(d, 0.3)).unwrap();
            assert!((u - u2).abs() < 1e-3 && (v - v2).abs() < 1e-3, "{u} {v} -> {u2} {v2}");
        }
    }
}

impl Robot {
    /// 메쉬 경계 상자(세계, m): 관절값 q 에서 모든 몸체의 보이는 메쉬 꼭짓점(뷰어 크기 확인용)
    pub fn mesh_bbox(&self, meshdir: &Path, q: &[f64; 6]) -> Result<(V3, V3), String> {
        let w = self.bodies_world(q);
        let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
        for (bi, b) in self.bodies.iter().enumerate() {
            for (mesh, pos, rot) in &b.meshes {
                for t in load_mesh(meshdir, mesh)? {
                    for v in t {
                        let p = add(w[bi].p, mv(&w[bi].r, add(*pos, mv(rot, v))));
                        for k in 0..3 {
                            lo[k] = lo[k].min(p[k]);
                            hi[k] = hi[k].max(p[k]);
                        }
                    }
                }
            }
        }
        Ok((lo, hi))
    }
}

/// 팔 자기 몸 부피: 몸체마다 메쉬 꼭짓점의 몸체 틀 AABB(+ 여유). 점 지도에서 그 장면 관절값의 팔 부피 안 점을 빼는 데 씀
/// (자기 가면이 놓친 집게 · 고정대 · 카메라 둘레). 카메라는 메쉬가 없어 둘레 3 cm 상자를 더함
#[derive(Clone, Debug)]
pub struct ArmVolume {
    boxes: Vec<(usize, V3, V3)>,
    margin: f64,
}

/// 한 관절값에서의 팔 부피(몸체 틀 자세 + AABB)
pub struct ArmPose {
    boxes: Vec<(Pose, V3, V3)>,
    margin: f64,
}

impl Robot {
    /// `skip`: 뺄 몸체 이름(예: 받침 "base" — 책상 위 받침 둘레 점까지 지우지 않게)
    pub fn arm_volume(&self, meshdir: &Path, margin: f64, skip: &[&str]) -> Result<ArmVolume, String> {
        let mut boxes = vec![];
        for (bi, b) in self.bodies.iter().enumerate() {
            if skip.contains(&b.name.as_str()) || b.meshes.is_empty() {
                continue;
            }
            let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
            for (mesh, pos, rot) in &b.meshes {
                for t in load_mesh(meshdir, mesh)? {
                    for v in t {
                        let p = add(*pos, mv(rot, v));
                        for k in 0..3 {
                            lo[k] = lo[k].min(p[k]);
                            hi[k] = hi[k].max(p[k]);
                        }
                    }
                }
            }
            if lo[0] <= hi[0] {
                boxes.push((bi, lo, hi));
            }
        }
        Ok(ArmVolume { boxes, margin })
    }
}

impl ArmVolume {
    pub fn at(&self, robot: &Robot, q: &[f64; 6]) -> ArmPose {
        let w = robot.bodies_world(q);
        let mut boxes: Vec<(Pose, V3, V3)> = self.boxes.iter().map(|(bi, lo, hi)| (w[*bi], *lo, *hi)).collect();
        // 카메라(메쉬 없음): 카메라 자리 둘레 3 cm
        let c = robot.camera(q);
        boxes.push((Pose { p: c.p, r: c.r }, [-0.015; 3], [0.015; 3]));
        ArmPose { boxes, margin: self.margin }
    }
}

impl ArmPose {
    /// 세계 점이 팔 부피(+ 여유) 안인지
    pub fn contains(&self, p: V3) -> bool {
        let m = self.margin;
        self.boxes.iter().any(|(ps, lo, hi)| {
            let l = mtv(&ps.r, sub(p, ps.p));
            (0..3).all(|k| l[k] >= lo[k] - m && l[k] <= hi[k] + m)
        })
    }
    /// 부피를 덮는 세계 AABB(빠른 거르기용)
    pub fn world_aabb(&self) -> (V3, V3) {
        let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
        for (ps, a, b) in &self.boxes {
            for i in 0..8 {
                let c = [if i & 1 == 0 { a[0] } else { b[0] }, if i & 2 == 0 { a[1] } else { b[1] }, if i & 4 == 0 { a[2] } else { b[2] }];
                let w = add(ps.p, mv(&ps.r, c));
                for k in 0..3 {
                    lo[k] = lo[k].min(w[k] - self.margin);
                    hi[k] = hi[k].max(w[k] + self.margin);
                }
            }
        }
        (lo, hi)
    }
}
