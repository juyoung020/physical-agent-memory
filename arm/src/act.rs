//! 에이전트(Claude Code 등)가 쓰는 JSON 명령. stdout 에 JSON 하나, 좌표는 팔 받침 세계(x 앞, y 왼쪽, z 위) mm.
//!
//! - `pam-arm objects <기억 | 장면>`: 장면 파일(.txt)이면 시뮬 진짜 물체. 기억 속 물체마다 이름 · 상태 · 마지막 본 때 · 바닥 자리 · 크기 · 윗면 높이 · 집는 폭 · 받침에서 거리 · 집을 수 있나.
//! - `pam-arm plan pick <기억 | 장면> <id> [--scene <장면>] [--shots <폴더>]`: 위에서(안 닿으면 바깥으로 15 … 60° 기울여) 집기 계획. 접근 → 접근 축을 따라 곧게 내리기 → 닫기 → 곧게 들기 관절 경로를 IK 로 풀고,
//!   걸음마다 팔 메쉬가 책상 · 다른 물체(기억 상자, `--scene` 이면 시뮬 진짜 물체 상자도)에 닿는지 본다. 팔은 움직이지 않는다.
//!
//! 물체 모양은 기억의 물체 점(`objects/O<id>_points.ply`)에서 잰다: 바닥 위 점의 가로 주축(PCA) · 3–97 % 폭 · 95 % 높이.
//! 집게 벌림은 팔 메쉬에서 잰다: 집게 기준점 둘레 두 턱 꼭짓점의 닫는 축 방향 틈.
use crate::drive::{GRIP_MARGIN, margin_for};
use crate::phys;
use crate::sim::{self, Renderer};
use kin::{V3, Robot};
use serde_json::{Value, json};
use std::path::Path;

/// 집게 턱 메쉬(고정 턱은 손목 끝 부품)
const JAW_MOVING: &str = "moving_jaw_so101_v1";
const JAW_FIXED: &str = "wrist_roll_follower_so101_v1";
/// 집게 관절 범위(rad, MJCF)
const GRIP_RANGE: (f64, f64) = (kin::GRIP_RAD0, 2.0);
/// 다른 물체 상자를 이만큼 키워 본다(m)
const MARGIN: f64 = 0.01;
/// 집는 자리에서 접근 축을 거슬러 물러선 접근 자세 후보(m)
const PRE_BACK: [f64; 3] = [0.10, 0.07, 0.05];
/// 시작 자세에서 먼저 똑바로 올라서는 높이(m)
const RISE: f64 = 0.08;
/// 들기 높이 후보(집는 자리 위, m): 앞 것부터 IK 가 풀리는 첫 높이
const LIFT_UP: [f64; 3] = [0.12, 0.09, 0.07];
/// 집는 자세 · 닫힌 자세에서 두 턱 가장 낮은 꼭짓점이 책상 위 이만큼(m) 이상
const JAW_FLOOR: f64 = 0.003;
/// 충돌 검사: 구간마다 관절 보간 걸음 수 = 가장 크게 도는 관절 ÷ STEP_RAD(1 … STEPS)
const STEPS: usize = 15;
const STEP_RAD: f64 = 0.05;
/// 곧은 선 경유점 간격(m): 내리기(준비 → 집는 자리, 접근 축을 따라)는 DESCEND_STEP, 올라서기 · 들기는 RAISE_STEP.
/// 경유점 사이는 관절 선형이라 집게 기준점이 선에서 벗어나는 거리는 간격² ÷ 8 × 굽음(0.1 mm 아래)
const DESCEND_STEP: f64 = 0.005;
const RAISE_STEP: f64 = 0.01;
/// 곧은 선 IK: 경유점마다 위치 오차 상한(m) · 이웃 경유점 사이 관절 최대 변화(rad, 넘으면 IK 가 다른 갈래로 뛴 것)
const LINE_IK_ERR: f64 = 0.001;
const LINE_JUMP: f64 = 0.25;

/// 집게 기준점을 p0 → p1 곧은 선으로(접근 축 a 를 지키며) 옮기는 관절 5 개 경유점: p0 다음부터 p1 까지 step 간격(마지막 = p1).
/// IK 씨앗은 앞 해(손목 돌림이 이어진다). 선 위 어느 점이라도 못 풀거나 관절이 뛰면 None
fn line(robot: &Robot, p0: V3, p1: V3, a: V3, seed: &[f64; 5], step: f64) -> Option<Vec<[f64; 5]>> {
    line_with(p0, p1, seed, step, |p, s| robot.tcp_ik(p, a, s))
}

/// line 과 같고 IK 를 ik(점, 씨앗)로
fn line_with(p0: V3, p1: V3, seed: &[f64; 5], step: f64, ik: impl Fn(V3, &[f64; 5]) -> Option<([f64; 5], f64)>) -> Option<Vec<[f64; 5]>> {
    let n = ((kin::norm(kin::sub(p1, p0)) / step).ceil() as usize).max(1);
    let mut prev = *seed;
    let mut out = Vec::with_capacity(n);
    for k in 1..=n {
        let p = kin::add(p0, kin::scale(kin::sub(p1, p0), k as f64 / n as f64));
        let (q, err) = ik(p, &prev)?;
        if err > LINE_IK_ERR || (0..5).any(|j| (q[j] - prev[j]).abs() > LINE_JUMP) {
            return None;
        }
        out.push(q);
        prev = q;
    }
    Some(out)
}

/// 다시 보기 자리: 두 턱 가장 낮은 꼭짓점이 물체 윗면보다 이만큼(m) 위
const LOOK_CLEAR: f64 = 0.005;

/// 내리기 선 경유점 가운데 다시 보기 자리(번호): 두 턱이 윗면보다 LOOK_CLEAR 위인 점 가운데 손목 사진에서 물체 상자가 가장자리에서
/// 가장 멀리 떨어진(물체가 어긋나 있어도 사진 안에 남는) 점. 손목 카메라는 집게 축에서 비켜 앞을 36° 숙여 보므로, 물체 바로 위 높은
/// 준비 자세에서는 물체가 사진 위 가장자리에 걸리고 내려갈수록 두 턱 사이로 들어온다. (번호, 여유: 사진 크기 몫, 음수 = 물체 상자 일부가 사진 밖).
/// 두 턱이 윗면 위인 점이 없으면 None(준비 자세에서 본다)
fn look_index(robot: &Robot, g: &Gripper, t: &Obj, down: &[[f64; 5]], open: f64) -> Option<(usize, f64)> {
    let intr = robot.intrinsics(640, 480);
    let (s, c) = t.yaw.sin_cos();
    let corners: Vec<V3> = (0..8)
        .map(|i| {
            let (u, v) = (if i & 1 == 0 { -0.5 } else { 0.5 } * t.len, if i & 2 == 0 { -0.5 } else { 0.5 } * t.wid);
            [t.c[0] + c * u - s * v, t.c[1] + s * u + c * v, if i & 4 == 0 { kin::DESK_Z } else { t.top }]
        })
        .collect();
    // 점마다 가장자리 여유(사진 크기 몫, 가로 · 세로 가운데 작은 것)
    let margin = |k: usize| -> f64 {
        let q = [down[k][0], down[k][1], down[k][2], down[k][3], down[k][4], open];
        if g.lowest(&q) < t.top + LOOK_CLEAR {
            return f64::NEG_INFINITY;
        }
        let cam = robot.camera(&q);
        corners
            .iter()
            .map(|&p| intr.project(&cam, p).map_or(f64::NEG_INFINITY, |(u, v, _)| (u / 640.0).min(1.0 - u / 640.0).min(v / 480.0).min(1.0 - v / 480.0)))
            .fold(f64::INFINITY, f64::min)
    };
    // 같은 여유면 앞(높은) 점
    let (k, m) = (0..down.len()).map(|k| (k, margin(k))).fold((0, f64::NEG_INFINITY), |b, x| if x.1 > b.1 + 1e-9 { x } else { b });
    m.is_finite().then_some((k, m))
}

/// 집기 경유점: start → (올라서기 선) → pre → open → 내리기 선(descend …, look, descend …, grasp) → close → 들기 선(raise …, lift).
/// 내리기는 접근 축을 따라 곧게(벌린 턱이 물체 옆을 그대로 내려간다), 들기는 곧게 위로. look = 다시 보기 자리([`look_index`], 없으면
/// open 이 그 자리를 겸한다). 선을 못 풀면 None
#[allow(clippy::too_many_arguments)]
fn pick_wps(robot: &Robot, g: &Gripper, t: &Obj, start: [f64; 6], rise: &[[f64; 6]], qp: &[f64; 5], tgt: V3, a: V3, pre: f64, gr: &Grasp, lift: V3, g0: f64) -> Option<(Vec<(&'static str, [f64; 6])>, f64)> {
    let full = |j: &[f64; 5], g: f64| [j[0], j[1], j[2], j[3], j[4], g];
    // 선의 IK 는 정한 접근 축으로(받침 위로 넘겨 뻗기도 풀린 축 그대로). 집는 자세는 앞에서 푼 해(턱 바닥 검사를 거친 것) 그대로,
    // 선의 끝 해가 그와 STEP 안으로 같아야 한다(다른 갈래면 버림)
    let down = line(robot, kin::sub(tgt, kin::scale(a, pre)), tgt, a, qp, DESCEND_STEP)?;
    if (0..5).any(|j| (down[down.len() - 1][j] - gr.qg[j]).abs() > STEP_RAD) {
        return None;
    }
    // 들기 선: 들기 자세(lift_ik 가 끝점만 푼 높이)까지 곧은 선이 안 풀리면(팔이 닿는 끝: 끝점 IK 오차가 선 문턱 1 mm 를 넘음) 더 낮은 LIFT_UP 높이로
    let h0 = lift[2] - tgt[2];
    let up = std::iter::once(lift)
        .chain(LIFT_UP.iter().filter(|&&h| h < h0 - 1e-9).map(|&h| [tgt[0], tgt[1], tgt[2] + h]))
        .find_map(|p| line(robot, tgt, p, a, &gr.qg, RAISE_STEP))?;
    let mut w = vec![("start", start)];
    w.extend(rise.iter().map(|q| ("rise", *q)));
    w.extend([("pre", full(qp, g0)), ("open", full(qp, gr.open))]);
    let nd = down.len();
    let look = look_index(robot, g, t, &down[..nd - 1], gr.open);
    w.extend(down[..nd - 1].iter().enumerate().map(|(k, q)| (if look.is_some_and(|l| l.0 == k) { "look" } else { "descend" }, full(q, gr.open))));
    w.extend([("grasp", full(&gr.qg, gr.open)), ("close", full(&gr.qg, gr.close))]);
    let nu = up.len();
    w.extend(up[..nu - 1].iter().map(|q| ("raise", full(q, gr.close))));
    w.push(("lift", full(&up[nu - 1], gr.close)));
    Some((w, look.map_or(f64::NEG_INFINITY, |l| l.1)))
}

/// 시작 자세에서 똑바로 RISE 올라서는 선(경유점마다 집게는 시작 그대로). 접근 축을 지킨 채 못 풀면(쉬는 자세는 손목 굽힘이 끝 가까이)
/// 축을 풀이에 맡긴 IK(tcp_ik_free)로. 그래도 못 풀면 빈 목록(올라서지 않고 바로 간다)
fn rise_line(robot: &Robot, start: &[f64; 6]) -> Vec<[f64; 6]> {
    let st = robot.tcp(start);
    let s5 = [start[0], start[1], start[2], start[3], start[4]];
    let top = kin::add(st.p, [0.0, 0.0, RISE]);
    line(robot, st.p, top, kin::col(&st.r, 0), &s5, RAISE_STEP)
        .or_else(|| line_with(st.p, top, &s5, RAISE_STEP, |p, s| robot.tcp_ik_free(p, s)))
        .map(|l| l.iter().map(|q| [q[0], q[1], q[2], q[3], q[4], start[5]]).collect())
        .unwrap_or_default()
}

/// 기억 물체 하나(세계 m)
#[derive(Clone, Debug, Default)]
pub struct Obj {
    pub id: u64,
    pub name: String,
    pub state: String,
    pub last_seen: f64,
    pub n_obs: u64,
    /// 옮겨짐 잇기로 이어진 물체의 옛 자리(x, y): 사람이 옮긴 물체가 같은 id 로 새 자리에 있음
    pub moved_from: Option<[f64; 2]>,
    /// 바닥 자리 가운데(x, y), 주축 방향(rad), 주축 · 부축 폭, 윗면 · 밑면 z(밑면: 놓인 물체는 책상, 집게가 쥔 물체는 들린 높이)
    pub c: [f64; 2],
    pub yaw: f64,
    pub len: f64,
    pub wid: f64,
    pub top: f64,
    pub bottom: f64,
    pub n_pts: usize,
    /// 모양을 물체 메시에서 잼(아니면 관측 점)
    pub from_mesh: bool,
    /// 가로 점(가운데 c 에서, m): 닫는 축 방향 폭을 점 투영으로 잰다(둥근 물체를 상자 대각선 폭으로 키우지 않게)
    pub outline: Vec<[f64; 2]>,
}

impl Obj {
    /// 가로 방향 d(단위, 세계 xy) 로 잰 폭(m): 가로 점 투영의 3–97 % 범위, 점이 없으면 상자 폭
    fn width_along(&self, d: [f64; 2]) -> f64 {
        if self.outline.len() < 4 {
            let (s, c) = self.yaw.sin_cos();
            return self.len * (d[0] * c + d[1] * s).abs() + self.wid * (-d[0] * s + d[1] * c).abs();
        }
        let mut v: Vec<f64> = self.outline.iter().map(|p| p[0] * d[0] + p[1] * d[1]).collect();
        pct(&mut v, 0.97) - pct(&mut v, 0.03)
    }
    /// 세계 점이 (MARGIN 만큼 키운) 상자 안인가. (s, c) = yaw 의 sin · cos
    fn inside_sc(&self, p: &V3, m: f64, s: f64, c: f64) -> bool {
        let (dx, dy) = (p[0] - self.c[0], p[1] - self.c[1]);
        let (u, v) = (c * dx + s * dy, -s * dx + c * dy);
        u.abs() < self.len / 2.0 + m && v.abs() < self.wid / 2.0 + m && p[2] < self.top + m && p[2] > kin::DESK_Z - m
    }
    /// 부축(집게가 닫히는 방향) 단위 벡터
    fn minor(&self) -> V3 {
        [-self.yaw.sin(), self.yaw.cos(), 0.0]
    }
}

fn ply_points(b: &[u8]) -> Vec<V3> {
    let Some(h) = b.windows(11).position(|w| w == b"end_header\n").map(|i| i + 11) else { return vec![] };
    let n = String::from_utf8_lossy(&b[..h]).lines().find_map(|l| l.strip_prefix("element vertex ").and_then(|x| x.trim().parse::<usize>().ok())).unwrap_or(0);
    (0..n)
        .map(|i| h + 15 * i)
        .take_while(|o| o + 15 <= b.len())
        .map(|o| std::array::from_fn(|k| f32::from_le_bytes(b[o + 4 * k..o + 4 * k + 4].try_into().unwrap()) as f64))
        .collect()
}

/// 정렬했을 때 f 자리 값. 통째 정렬 대신 그 자리만 고른다(같은 값)
fn pct(v: &mut [f64], f: f64) -> f64 {
    let k = ((v.len() - 1) as f64 * f).round() as usize;
    *v.select_nth_unstable_by(k, |a, b| a.partial_cmp(b).unwrap()).1
}

/// 실시간 지도(`pam-arm live`)가 도는 기억 폴더인가: 뷰어 주소. `live.rs` 가 폴더 옆 `<폴더>.live` 에 적고 끝날 때 지운다
pub fn live_file(mem: &Path) -> std::path::PathBuf {
    let mut p = mem.as_os_str().to_owned();
    p.push(".live");
    p.into()
}

/// 기억 폴더의 파일 하나. 실시간 지도가 돌고 있으면 그 뷰어에서(메모리의 지금 판, 0.5 ms), 아니면 디스크에서.
/// 디스크에는 몇 초에 한 번만 저장되므로(실물: 놓은 물체가 파일에 나타나기까지 6 초), 도는 동안 파일을 읽으면 늘 늦은 지도를 본다
struct Source<'a> {
    mem: &'a Path,
    addr: Option<String>,
}

impl<'a> Source<'a> {
    fn new(mem: &'a Path) -> Source<'a> {
        let addr = std::fs::read_to_string(live_file(mem)).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok()).and_then(|v| v["viewer"].as_str().map(String::from));
        let mut s = Source { mem, addr };
        // 지도가 죽으며 파일이 남았으면 디스크로
        if s.addr.is_some() && s.http("view.json").is_none() {
            s.addr = None;
        }
        s
    }

    fn http(&self, rel: &str) -> Option<Vec<u8>> {
        use std::io::{Read, Write};
        let t = std::time::Duration::from_secs(2);
        let mut c = std::net::TcpStream::connect_timeout(&self.addr.as_ref()?.parse().ok()?, t).ok()?;
        c.set_read_timeout(Some(t)).ok()?;
        c.write_all(format!("GET /file/{rel} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n", self.addr.as_ref()?).as_bytes()).ok()?;
        let mut b = vec![];
        c.read_to_end(&mut b).ok()?;
        http_body(&b)
    }

    fn read(&self, rel: &str) -> Option<Vec<u8>> {
        match self.addr {
            Some(_) => self.http(rel),
            None => std::fs::read(self.mem.join(rel)).ok(),
        }
    }
}

/// HTTP 답에서 200 의 몸(Content-Length 만큼 다 온 것만)
fn http_body(b: &[u8]) -> Option<Vec<u8>> {
    let h = b.windows(4).position(|w| w == b"\r\n\r\n")?;
    let head = std::str::from_utf8(&b[..h]).ok()?;
    if head.split_whitespace().nth(1)? != "200" {
        return None;
    }
    let n = head.lines().find_map(|l| l.split_once(':').filter(|(k, _)| k.eq_ignore_ascii_case("content-length")).and_then(|(_, v)| v.trim().parse::<usize>().ok()))?;
    let body = &b[h + 4..];
    (body.len() >= n).then(|| body[..n].to_vec())
}

/// 기억 폴더의 물체들(사라진 것 빼고). floor_z = ondevice `--floor-z`. 실시간 지도가 도는 폴더면 지금 판([`Source`])
pub fn load(mem: &Path, floor_z: f64) -> Result<Vec<Obj>, String> {
    use rayon::prelude::*;
    let src = Source::new(mem);
    let v: Value = match src.addr {
        Some(_) => serde_json::from_slice(&src.read("view.json").ok_or("the live map's viewer did not answer")?),
        None => {
            let vp = mem.join("view.json");
            serde_json::from_str(&std::fs::read_to_string(&vp).map_err(|e| format!("{}: {e}", vp.display()))?)
        }
    }
    .map_err(|e| e.to_string())?;
    // 물체마다 모양 파일을 읽으므로 함께
    let got: Vec<Option<Obj>> = v["objects"].as_array().ok_or("view.json 에 objects 없음")?.par_iter().map(|o| {
        let state = o["state"].as_str().unwrap_or("").to_string();
        // 책상 위에 없는 물체(사라짐 · 사람이 들고 감)는 잡기 후보가 아님
        if state == "gone" || state == "carried" {
            return None;
        }
        let f3 = |k: &str| -> Option<[f64; 3]> { let x = o[k].as_array()?; Some([x[0].as_f64()?, x[1].as_f64()?, x[2].as_f64()?]) };
        let (Some(id), Some(pos), Some(ext)) = (o["id"].as_u64(), f3("pos"), f3("extent")) else { return None };
        // 모양: 물체 메시(완성 + 믿을 만한 관측으로 짠 닫힌 면)의 꼭짓점, 없으면 관측 점(모델 깊이 번짐 포함)
        let read = |k: &str| -> Vec<V3> {
            o[k]["path"]
                .as_str()
                .and_then(|r| src.read(r))
                .map(|b| ply_points(&b).into_iter().map(|p| [p[0], p[1], p[2] + floor_z]).filter(|p| p[2] > kin::DESK_Z + 0.004).collect())
                .unwrap_or_default()
        };
        let mesh = read("mesh");
        let from_mesh = mesh.len() >= 30;
        let pts = if from_mesh { mesh } else { read("points") };
        let base = Obj {
            id,
            name: o["name"].as_str().unwrap_or("").to_string(),
            state,
            last_seen: o["last_seen"].as_f64().unwrap_or(0.0),
            n_obs: o["n_obs"].as_u64().unwrap_or(0),
            moved_from: o["moved_from"]["pos"].as_array().and_then(|p| Some([p.first()?.as_f64()?, p.get(1)?.as_f64()?])),
            c: [pos[0], pos[1]],
            yaw: 0.0,
            len: ext[0].max(ext[1]),
            wid: ext[0].min(ext[1]),
            top: kin::DESK_Z + ext[2],
            bottom: kin::DESK_Z,
            n_pts: pts.len(),
            from_mesh,
            outline: vec![],
        };
        Some(shape(base, &pts, 30))
    }).collect();
    Ok(got.into_iter().flatten().collect())
}

/// 시뮬 장면의 진짜 물체(메쉬 꼭짓점으로 모양을 잰다). id = 장면 파일의 물체 순서
pub fn load_scene(scene: &sim::Scene) -> Vec<Obj> {
    scene
        .objs
        .iter()
        .enumerate()
        .map(|(i, m)| {
            // 삼각형마다 되풀이된 꼭짓점은 한 번만(겹친 수만큼 주축이 기운다)
            let mut pts: Vec<V3> = m.vertices().filter(|p| p[2] > kin::DESK_Z + 0.004).collect();
            pts.sort_by(|a, b| a.partial_cmp(b).unwrap());
            pts.dedup();
            let base = Obj {
                id: i as u64,
                name: m.name.clone(),
                state: "truth".into(),
                last_seen: 0.0,
                n_obs: 0,
                moved_from: None,
                c: [m.center[0], m.center[1]],
                yaw: 0.0,
                len: m.extent[0].max(m.extent[1]),
                wid: m.extent[0].min(m.extent[1]),
                top: m.center[2] + m.extent[2] / 2.0,
                bottom: m.center[2] - m.extent[2] / 2.0,
                n_pts: pts.len(),
                from_mesh: false,
                outline: vec![],
            };
            // 장면 메쉬 꼭짓점은 잡음이 없다: 상자 윗면 꼭짓점 4 개로도 주축 · 폭을 잰다
            shape(base, &pts, 4)
        })
        .collect()
}

/// 점으로 바닥 자리 · 주축 · 폭 · 윗면을 잰다(점이 min_pts 개 미만이면 그대로)
fn shape(base: Obj, pts: &[V3], min_pts: usize) -> Obj {
    if pts.len() < min_pts {
        return base;
    }
    {
        // 가로 주축(PCA)
        let n = pts.len() as f64;
        let (mx, my) = (pts.iter().map(|p| p[0]).sum::<f64>() / n, pts.iter().map(|p| p[1]).sum::<f64>() / n);
        let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
        for p in pts {
            let (dx, dy) = (p[0] - mx, p[1] - my);
            (sxx, syy, sxy) = (sxx + dx * dx, syy + dy * dy, sxy + dx * dy);
        }
        let yaw = 0.5 * (2.0 * sxy).atan2(sxx - syy);
        let (s, c) = yaw.sin_cos();
        let mut us: Vec<f64> = pts.iter().map(|p| c * p[0] + s * p[1]).collect();
        let mut vs: Vec<f64> = pts.iter().map(|p| -s * p[0] + c * p[1]).collect();
        let mut zs: Vec<f64> = pts.iter().map(|p| p[2]).collect();
        let (u0, u1, v0, v1) = (pct(&mut us, 0.03), pct(&mut us, 0.97), pct(&mut vs, 0.03), pct(&mut vs, 0.97));
        let (uc, vc) = ((u0 + u1) / 2.0, (v0 + v1) / 2.0);
        // 밑면: 집게가 쥔 물체만 점으로(놓인 물체는 책상)
        let bottom = if base.state == "held" { pct(&mut zs, 0.05) } else { base.bottom };
        let cx = [c * uc - s * vc, s * uc + c * vc];
        let step = (pts.len() / 512).max(1);
        let outline = pts.iter().step_by(step).map(|p| [p[0] - cx[0], p[1] - cx[1]]).collect();
        Obj { c: cx, yaw, len: u1 - u0, wid: v1 - v0, top: pct(&mut zs, 0.95), bottom, outline, ..base }
    }
}

/// 물체 출처: 기억 폴더 또는 시뮬 장면 파일(.txt, 진짜 물체)
pub fn source(src: &Path, floor_z: f64) -> Result<(Vec<Obj>, Option<sim::Scene>), String> {
    if src.is_file() && src.extension().is_some_and(|e| e == "txt") {
        let sc = sim::load_scene(src)?;
        Ok((load_scene(&sc), Some(sc)))
    } else {
        Ok((load(src, floor_z)?, None))
    }
}

/// 집게 턱 메쉬 geom 하나: 같은 꼭짓점을 한 번만(겹친 횟수를 무게로)
struct JawGeom {
    body: usize,
    k: usize,
    moving: bool,
    verts: Vec<V3>,
    mult: Vec<f64>,
}

/// 집게: 팔 메쉬에서 잰 벌림
struct Gripper<'a> {
    rd: &'a Renderer,
    robot: &'a Robot,
    /// 움직이는 턱 몸체 번호(close_axis)
    jaw_body: usize,
    /// arm_points 와 같은 순서의 턱 메쉬 geom
    jaws: Vec<JawGeom>,
    /// 물리 패드 틈 표(집게 각 rad, 두 패드 사이 m): 물체에 닿는 것은 패드다(drive::pad_gaps, 팔 자세와 무관)
    pads: Vec<(f64, f64)>,
}

impl<'a> Gripper<'a> {
    fn new(rd: &'a Renderer, robot: &'a Robot) -> Gripper<'a> {
        let jaw_body = robot.body_index(JAW_MOVING).unwrap();
        let mut jaws = vec![];
        for (body, k, name) in robot.mesh_geoms() {
            if name != JAW_MOVING && name != JAW_FIXED {
                continue;
            }
            let Some(tris) = rd.mesh(name) else { continue };
            // f32 비트가 같은 꼭짓점은 세계 점도 비트까지 같다 → 한 번만 옮기고 겹친 횟수를 센다
            let mut idx: std::collections::HashMap<[u32; 3], usize> = std::collections::HashMap::new();
            let (mut verts, mut mult) = (vec![], vec![]);
            for t in tris {
                for v in t {
                    let key = [v[0].to_bits(), v[1].to_bits(), v[2].to_bits()];
                    let i = *idx.entry(key).or_insert_with(|| {
                        verts.push([v[0] as f64, v[1] as f64, v[2] as f64]);
                        mult.push(0.0);
                        verts.len() - 1
                    });
                    mult[i] += 1.0;
                }
            }
            jaws.push(JawGeom { body, k, moving: name == JAW_MOVING, verts, mult });
        }
        Gripper { rd, robot, jaw_body, jaws, pads: vec![] }
    }

    /// frames 에서 닫는 축(close_axis 와 같은 값)
    fn close_axis_in(&self, w: &[kin::Pose], a: V3) -> V3 {
        let jaw = kin::quat_mat(kin::mat_quat(&w[self.jaw_body].r));
        kin::unit(kin::cross(kin::col(&jaw, 2), a))
    }

    /// 닫는 축(세계 단위 벡터): 움직이는 턱 경첩 축 × 접근 축
    fn close_axis(&self, q: &[f64; 6]) -> V3 {
        let w = self.robot.frames(q);
        let a = kin::col(&self.robot.tcp_in(&w).r, 0);
        self.close_axis_in(&w, a)
    }

    /// 집게 기준점 둘레(접근 축 −3 … +1 cm, 경첩 축 ±2 cm) 두 턱 사이 틈(m)과 틈 가운데의 닫는 축 위치(기준점에서 m).
    /// 최솟값 · 최댓값은 순서 · 겹침과 무관하므로 겹치지 않은 꼭짓점만 본다. 어느 턱이 + 쪽인지(평균 비교)는
    /// 겹친 횟수 무게 평균으로 정하고, 두 평균이 1e-9 m 안으로 붙으면 원래 순서 그대로 다시 잰다(gap_exact)
    fn gap(&self, q: &[f64; 6]) -> (f64, f64) {
        let w = self.robot.frames(q);
        let t = self.robot.tcp_in(&w);
        let a = kin::col(&t.r, 0);
        let c = self.close_axis_in(&w, a);
        let h = kin::cross(a, c);
        // [움직이는 턱, 고정 턱]: (최소, 최대, 무게 합, 무게)
        let mut acc = [(f64::INFINITY, f64::NEG_INFINITY, 0.0f64, 0.0f64); 2];
        for j in &self.jaws {
            let pose = self.robot.mesh_pose(&w, j.body, j.k);
            let s = &mut acc[if j.moving { 0 } else { 1 }];
            for (v, m) in j.verts.iter().zip(&j.mult) {
                let p = kin::add(pose.p, kin::mv(&pose.r, *v));
                let d = kin::sub(p, t.p);
                if !(-0.03..0.01).contains(&kin::dot(d, a)) || kin::dot(d, h).abs() > 0.02 {
                    continue;
                }
                let x = kin::dot(d, c);
                s.0 = s.0.min(x);
                s.1 = s.1.max(x);
                s.2 += m * x;
                s.3 += m;
            }
        }
        let [(mn_m, mx_m, sum_m, n_m), (mn_f, mx_f, sum_f, n_f)] = acc;
        if n_m == 0.0 || n_f == 0.0 {
            return (0.0, 0.0);
        }
        let diff = sum_m / n_m - sum_f / n_f;
        if !(diff.abs() > 1e-9) {
            return self.gap_exact(q);
        }
        if diff > 0.0 {
            (mn_m - mx_f, (mn_m + mx_f) / 2.0)
        } else {
            (mn_f - mx_m, (mn_f + mx_m) / 2.0)
        }
    }

    /// gap 의 원래 계산(모든 삼각형 꼭짓점을 순서대로) — 두 턱 평균이 거의 같을 때만
    fn gap_exact(&self, q: &[f64; 6]) -> (f64, f64) {
        let t = self.robot.tcp(q);
        let a = kin::col(&t.r, 0);
        let c = self.close_axis(q);
        let h = kin::cross(a, c);
        let (mut sm, mut sf) = (vec![], vec![]);
        self.rd.arm_points(self.robot, q, 1, Some(&[JAW_MOVING, JAW_FIXED]), |name, p| {
            let d = kin::sub(p, t.p);
            if !(-0.03..0.01).contains(&kin::dot(d, a)) || kin::dot(d, h).abs() > 0.02 {
                return;
            }
            match name {
                JAW_MOVING => sm.push(kin::dot(d, c)),
                JAW_FIXED => sf.push(kin::dot(d, c)),
                _ => {}
            }
        });
        if sm.is_empty() || sf.is_empty() {
            return (0.0, 0.0);
        }
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let mn = |v: &[f64]| v.iter().cloned().fold(f64::INFINITY, f64::min);
        let mx = |v: &[f64]| v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        if mean(&sm) > mean(&sf) {
            (mn(&sm) - mx(&sf), (mn(&sm) + mx(&sf)) / 2.0)
        } else {
            (mn(&sf) - mx(&sm), (mn(&sf) + mx(&sm)) / 2.0)
        }
    }

    /// 두 턱 메쉬의 가장 낮은 꼭짓점 z(세계 m)
    fn lowest(&self, q: &[f64; 6]) -> f64 {
        let w = self.robot.frames(q);
        let mut z = f64::INFINITY;
        for j in &self.jaws {
            let pose = self.robot.mesh_pose(&w, j.body, j.k);
            for v in &j.verts {
                z = z.min(kin::add(pose.p, kin::mv(&pose.r, *v))[2]);
            }
        }
        z
    }

    fn with_pads(mut self, pads: Vec<(f64, f64)>) -> Self {
        self.pads = pads;
        self
    }
    /// 패드 틈이 want 이상인 가장 작은 집게 각
    fn pad_open(&self, want: f64) -> Option<f64> {
        self.pads.iter().find(|x| x.1 >= want).map(|x| x.0)
    }
    /// 집게 각(rad)에서 두 패드 사이 틈(m): 표 사이는 직선으로 잇는다
    fn pad_gap(&self, a: f64) -> f64 {
        let p = &self.pads;
        if p.is_empty() {
            return 0.0;
        }
        if a <= p[0].0 {
            return p[0].1;
        }
        for w in p.windows(2) {
            if a <= w[1].0 {
                let t = (a - w[0].0) / (w[1].0 - w[0].0).max(1e-12);
                return w[0].1 + t * (w[1].1 - w[0].1);
            }
        }
        p[p.len() - 1].1
    }
    /// 틈 가운데의 닫는 축 위치(기준점에서 m): 기준점은 고정 턱 패드 면이라 가운데는 패드 틈의 절반,
    /// 방향(움직이는 턱이 닫는 축 + 쪽인지)은 턱이 메쉬 창 안에 드는 조금 벌린 각에서 잰다
    fn pad_mid(&self, q: &[f64; 6]) -> f64 {
        let side = self.gap(&[q[0], q[1], q[2], q[3], q[4], 0.35]).1.signum();
        side * self.pad_gap(q[5]) / 2.0
    }
    /// 패드가 벌어지는 가장 큰 틈(m)
    fn pad_max(&self) -> f64 {
        self.pads.iter().map(|x| x.1).fold(0.0, f64::max)
    }
}

fn r1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}
fn mm3(p: V3) -> [f64; 3] {
    p.map(|x| r1(x * 1000.0))
}

/// 집게 최대 벌림(m): 두 패드 사이(물리에서 물체에 닿는 면)
fn max_open(g: &Gripper) -> f64 {
    g.pad_max()
}

pub fn objects(mem: &Path, floor_z: f64, robot_xml: &Path) -> Result<Value, String> {
    let robot = kin::load(robot_xml)?;
    let rd = Renderer::new(robot_xml, 4, 4)?;
    let g = Gripper::new(&rd, &robot).with_pads(crate::drive::pad_gaps(robot_xml)?);
    let open = max_open(&g);
    let (objs, _) = source(mem, floor_z)?;
    let list: Vec<Value> = objs
        .iter()
        .map(|o| {
            json!({
                "id": o.id, "name": o.name, "state": o.state, "last_seen_s": o.last_seen, "n_obs": o.n_obs,
                "moved_from_mm": o.moved_from.map(|p| [r1(p[0] * 1000.0), r1(p[1] * 1000.0)]),
                "center_mm": [r1(o.c[0] * 1000.0), r1(o.c[1] * 1000.0)],
                "size_mm": {"long": r1(o.len * 1000.0), "short": r1(o.wid * 1000.0), "height": r1((o.top - o.bottom) * 1000.0)},
                "z_range_mm": [r1(o.bottom * 1000.0), r1(o.top * 1000.0)],
                "long_axis_deg": r1(o.yaw.to_degrees()),
                "dist_from_base_mm": r1(o.c[0].hypot(o.c[1]) * 1000.0),
                "graspable_width": margin_for(o.wid, open).is_some(),
                "shape_points": o.n_pts,
                "shape_from": if o.from_mesh { "mesh" } else { "points" },
            })
        })
        .collect();
    Ok(json!({"frame": "arm base: x forward, y left, z up (mm); desk top z = -15", "gripper_max_open_mm": r1(open * 1000.0), "objects": list}))
}

/// 고정 턱 패드 면과 물체 가장자리 사이(m): 실물 병뚜껑(34 mm, 3 g)은 두 턱 한가운데에 두면 움직이는 턱이 16 mm 밀다 놓쳤고 5 mm 에서 잡혔다
const FIX_GAP: f64 = 0.005;

/// 손목 카메라가 위를 보는 손목 돌림 한계(rad): 실물 집기가 성공한 돌림은 +5°
const CAM_UP_ROLL: f64 = 0.5236;

/// 접근 기울기 후보(도, 0 = 바로 위에서)
const TILTS: [f64; 5] = [0.0, 15.0, 30.0, 45.0, 60.0];

/// 앞으로 뻗기의 기울기 차례(도): TILTS 다음 그 사이 5° 간격(75° 까지).
/// 받침 위로 넘겨 뻗기는 손목 굽힘이 끝에 닿아 닿는 점마다 기울기가 하나로 정해지므로 기울기를 풀이에 맡긴다(tcp_ik_free)
fn tilts() -> Vec<f64> {
    TILTS.iter().copied().chain((1..=15).map(|k| 5.0 * k as f64).filter(|t| !TILTS.contains(t))).collect()
}

/// 집게 기준점 IK(목표, 접근 축, 씨앗) → (관절, 오차): 팔 자세마다 tcp_ik 또는 tcp_ik_free
type Ik<'a> = dyn Fn(V3, V3, &[f64; 5]) -> Option<([f64; 5], f64)> + 'a;

/// 집는 자세: IK → 손목 돌림(닫는 축을 물체 부축에) → 턱 틈 가운데를 물체 가운데로 옮겨 다시 IK.
/// (관절, 집게 기준점 목표, IK 오차 m, 벌린 집게 각)
fn grasp_ik(robot: &Robot, ik: &Ik, g: &Gripper, t: &Obj, margin: f64, a: V3, gz: f64, seed: &[f64; 5]) -> Option<([f64; 5], V3, f64, f64)> {
    // 손목 돌림은 닫는 축이 물체 부축에 가장 맞는 각을 먼저, 못 풀면 반 바퀴 돌린 각(두 턱이 바뀌어 기준점이 물체 반대쪽으로 옮겨진다:
    // 팔이 닿는 띠가 좁은 받침 위로 넘겨 뻗기에서 그쪽이 닿기도 한다)
    [false, true].into_iter().find_map(|flip| grasp_ik_roll(robot, ik, g, t, margin, a, gz, seed, flip))
}

fn grasp_ik_roll(robot: &Robot, ik: &Ik, g: &Gripper, t: &Obj, margin: f64, a: V3, gz: f64, seed: &[f64; 5], flip: bool) -> Option<([f64; 5], V3, f64, f64)> {
    let mut tgt = [t.c[0], t.c[1], gz];
    let mut q = *seed;
    let mut grip_open = GRIP_RANGE.1;
    let (lo, hi) = robot.limits[4];
    for _ in 0..3 {
        q = ik(tgt, a, &q)?.0;
        let minor = t.minor();
        // 손목 카메라가 위를 보는 돌림(|wroll| ≤ CAM_UP_ROLL)을 먼저: 옆으로 돌리면 카메라가 두 턱 사이를 못 보고 케이블이 꼬인다.
        // 그 안에서 가장 맞는 돌림으로 잰 물체 폭이 집게에 안 들어갈 때만 온 범위
        let scan = |a: f64, b: f64| {
            let (mut best, mut bq) = (-1.0, q[4]);
            let mut r = a;
            while r <= b {
                let s = kin::dot(g.close_axis(&[q[0], q[1], q[2], q[3], r, 0.0]), minor).abs();
                if s > best {
                    (best, bq) = (s, r);
                }
                r += 0.03;
            }
            (best, bq)
        };
        let qa = q;
        let width_at = |r: f64| {
            let c0 = g.close_axis(&[qa[0], qa[1], qa[2], qa[3], r, 0.0]);
            let n = c0[0].hypot(c0[1]).max(1e-9);
            t.width_along([c0[0] / n, c0[1] / n])
        };
        let mut bq = scan(lo.max(-CAM_UP_ROLL), hi.min(CAM_UP_ROLL)).1;
        // 둥근 · 네모난 물체(주축 · 부축 폭이 15 % 안): 어느 방향이든 폭이 같으니 카메라가 바로 위를 보는 돌림(0) 으로
        if t.len < 1.15 * t.wid && (lo..=hi).contains(&0.0) {
            bq = 0.0;
        }
        if g.pad_open(width_at(bq) + FIX_GAP + margin).is_none() {
            bq = scan(lo, hi).1;
        }
        if flip {
            let pi = std::f64::consts::PI;
            bq = if bq + pi <= hi { bq + pi } else if bq - pi >= lo { bq - pi } else { return None };
        }
        q[4] = bq;
        // 찾은 각이면 open_for 가 이미 잰 틈 가운데를 그대로 쓴다
        // 벌림 · 틈 가운데 모두 패드 틈으로(물체에 닿는 면): 턱 메쉬 창은 크게 벌리면 움직이는 턱을 놓친다
        // 닫는 축 위로 잰 물체 폭: 닫는 축이 부축에서 어긋난 만큼 긴 변이 더해진다
        let w = width_at(bq);
        grip_open = g.pad_open(w + FIX_GAP + margin).unwrap_or(GRIP_RANGE.1);
        let qq = [q[0], q[1], q[2], q[3], q[4], grip_open];
        let side = g.pad_mid(&qq).signum();
        let c = g.close_axis(&qq);
        // 고정 턱 패드 면(기준점)을 물체 가장자리 FIX_GAP 밖에 둔다: 움직이는 턱이 닫히며 가벼운 물체를 밀고 가는 거리가 FIX_GAP 뿐
        let off = side * (w / 2.0 + FIX_GAP);
        tgt = [t.c[0] - c[0] * off, t.c[1] - c[1] * off, gz];
    }
    let (qg, err) = ik(tgt, a, &q)?;
    Some((qg, tgt, err, grip_open))
}


/// 풀린 집는 자세
struct Grasp {
    qg: [f64; 5],
    tgt: V3,
    err: f64,
    open: f64,
    close: f64,
}

/// grasp_ik + 닫힌 각 + 턱 바닥 조건: 벌린 자세 · 닫힌 자세의 두 턱 가장 낮은 꼭짓점이 책상 + JAW_FLOOR 아래면
/// 모자란 만큼(+1 mm) 집는 높이를 올려 다시 푼다(4 번까지, 윗면을 넘으면 그만). Err = 실패 이름(grasp_ik · jaw_floor)
fn grasp_at(robot: &Robot, ik: &Ik, g: &Gripper, t: &Obj, margin: f64, a: V3, gz: f64, seed: &[f64; 5]) -> Result<Grasp, &'static str> {
    let mut z = gz;
    for _ in 0..4 {
        let (qg, tgt, err, open) = grasp_ik(robot, ik, g, t, margin, a, z, seed).ok_or("grasp_ik")?;
        // 닫는 명령은 끝까지(drive 와 같다): 물리는 닿은 데서 막히고, 0.2 s 뒤부터 집게 실행기가 힘을 낮춰 쥔다(기억의 폭이 틀려도 닿는 데서 멈춤)
        let close = GRIP_RANGE.0;
        let full = |gr: f64| [qg[0], qg[1], qg[2], qg[3], qg[4], gr];
        let lack = kin::DESK_Z + JAW_FLOOR - g.lowest(&full(open)).min(g.lowest(&full(close)));
        if lack <= 0.0 {
            return Ok(Grasp { qg, tgt, err, open, close });
        }
        z += lack + 0.001;
        if z > t.top {
            break;
        }
    }
    Err("jaw_floor")
}

/// 들기 자세: LIFT_UP 높이를 앞 것부터, IK 가 풀리는 첫 높이. (관절, 집게 기준점 자리)
fn lift_ik(ik: &Ik, tgt: V3, a: V3, qg: &[f64; 5]) -> Option<([f64; 5], V3)> {
    LIFT_UP.iter().find_map(|&h| {
        let p = [tgt[0], tgt[1], tgt[2] + h];
        ik(p, a, qg).map(|x| (x.0, p))
    })
}

/// 집기 계획의 grasp 항목
fn grasp_json(g: &Gripper, cfg: &str, tilt: f64, a: V3, pre: f64, gr: &Grasp, look: f64) -> Value {
    let gq = [gr.qg[0], gr.qg[1], gr.qg[2], gr.qg[3], gr.qg[4], gr.open];
    let r3 = |x: f64| (x * 1000.0).round() / 1000.0;
    json!({
        "config": cfg, "tilt_deg": tilt, "approach": a.map(r3), "pre_back_mm": pre * 1000.0,
        "tcp_mm": mm3(gr.tgt), "ik_err_mm": r1(gr.err * 1000.0),
        "close_axis": g.close_axis(&gq).map(r3),
        "open_mm": r1(g.pad_gap(gq[5]) * 1000.0), "gripper_open_rad": r3(gr.open), "gripper_close_rad": r3(gr.close),
        "look_margin": look.is_finite().then(|| r3(look)),
    })
}

/// 경유점 JSON(도, pam-arm drive 와 같은 단위)
fn wps_json(robot: &Robot, wps: &[(&str, [f64; 6])]) -> Value {
    json!(wps.iter().map(|(n, q)| json!({"name": n, "q_deg": q.map(|x| (x.to_degrees() * 100.0).round() / 100.0), "tcp_mm": mm3(robot.tcp(q).p)})).collect::<Vec<_>>())
}

/// 경유점을 pam-arm drive 의 run 키 프로그램으로: 구간 시간 = 가장 크게 도는 관절 ÷ 1 rad/s(닫기는 0.5 rad/s, 0.8–4 s). 첫 키 = 시작 자세
fn wps_program(wps: &[(&str, [f64; 6])]) -> Value {
    let mut prev = wps.first().map_or([0.0; 6], |x| x.1);
    let keys: Vec<Value> = wps
        .iter()
        .skip(1)
        .map(|(n, q)| {
            let d = (0..6).map(|j| (q[j] - prev[j]).abs()).fold(0.0, f64::max);
            prev = *q;
            // 닫기는 물리 실행과 같은 속도(phys::GRIP_CLOSE_SPEED)로 천천히
            let d = if *n == "close" { d / phys::GRIP_CLOSE_SPEED } else { d };
            json!({"label": n, "dt": (d.clamp(0.8, 4.0) * 100.0).round() / 100.0, "q": q.map(|x| (x.to_degrees() * 100.0).round() / 100.0)})
        })
        .collect();
    json!({"keys": keys})
}

pub struct PickOpt<'a> {
    pub mem: &'a Path,
    pub id: u64,
    pub floor_z: f64,
    pub robot: &'a Path,
    pub scene: Option<&'a Path>,
    /// 고른 경로의 웨이포인트마다 손목 카메라 사진(시뮬 장면 필요)
    pub shots: Option<&'a Path>,
    /// 물리 실행에서 이 단계마다 그릴 장을 남긴다(0 = 남기지 않음, `--sim --pick`)
    pub record: usize,
    /// 쥘 자리: 물체 가운데에서 긴 축을 따라 이만큼(m, 0 = 가운데). 긴 물체를 한쪽 끝에서 쥘 때
    pub at: f64,
    /// 실물 실행 방식: 섭동 관문의 물체 자리 오차가 이것을 따른다(pick-real = Relook)
    pub exec: phys::Exec,
}

/// 섭동 세계에서 집는 물체를 놓을 자리(후보 번호, 섭동 → x · y m, 세로축 rad). closes = 후보마다 닫는 명령 자세.
/// Relook 은 다시 재어 턱 기준으로 고쳐 닫으므로 관절 영점 어긋남이 닫는 자세에서 집게 기준점을 옮긴 만큼 물체도 따라 놓는다(턱–물체 사이에는 다시 잰 잔차만)
fn placer<'a>(robot: &'a Robot, exec: phys::Exec, closes: Vec<[f64; 6]>) -> impl Fn(usize, &phys::Perturb) -> ([f64; 2], f64) + Sync + 'a {
    move |k: usize, p: &phys::Perturb| {
        if !exec.residual().2 {
            return (p.dxy, p.yaw);
        }
        let q = closes[k];
        let qo: [f64; 6] = std::array::from_fn(|j| q[j] + if j < 5 { p.joint_off[j] } else { 0.0 });
        let d = kin::sub(robot.tcp(&qo).p, robot.tcp(&q).p);
        ([p.dxy[0] + d[0], p.dxy[1] + d[1]], p.yaw)
    }
}

/// 경유점(명령)에서 닫는 자세
fn close_of(w: &[(&str, [f64; 6])]) -> [f64; 6] {
    w.iter().find(|x| x.0 == "close").map_or(w[w.len() - 1].1, |x| x.1)
}

/// 위에서 집기 계획(JSON). status: ok · not_robust · not_found · too_wide · unreachable · collision · physics_fail
pub fn plan_pick(o: &PickOpt) -> Result<Value, String> {
    plan_pick_run(o).map(|x| x.0)
}

/// 물리 후보 하나: 팔 자세 · 기울기 · 방위(바깥쪽에서) · 잡는 높이(윗면 아래) · 접근 거리, 경유점, 계획의 grasp 항목
struct Cand {
    config: &'static str,
    tilt: f64,
    az: f64,
    depth: f64,
    pre: f64,
    wps: Vec<(&'static str, [f64; 6])>,
    /// 다시 보기 자리의 사진 가장자리 여유(look_index, 없으면 −∞)
    look: f64,
    grasp: Value,
}

/// 물리 후보 방위(도, 바깥쪽 기준) · 잡는 높이(윗면에서 m)
const AZIMUTHS: [f64; 3] = [0.0, 30.0, -30.0];
const DEPTHS: [f64; 2] = [0.025, 0.012];
/// 섭동 관문 통과율 문턱: 섭동 세계(phys::perturbations) 가운데 이만큼 이상에서 쥐고 들고 흔들어도 버텨야 실물로 보낸다
pub const ROBUST_PASS: f64 = 0.9;

/// 후보 하나의 섭동 관문 성적: 통과 세계 수 · 돌린 세계 수 · 실패 이유별 수 ·
/// 통과 세계 미끄럼 가운데값(m, 쥠 여유) · 기본 세계와 모든 섭동 세계 가운데 다른 물체 최대 흔들림(m)
struct Gate {
    passed: usize,
    of: usize,
    fails: std::collections::BTreeMap<String, usize>,
    slip_med: f64,
    disturb: f64,
}

impl Gate {
    fn of(nominal: &phys::Run, runs: &[phys::Run]) -> Gate {
        let mut fails = std::collections::BTreeMap::new();
        for r in runs.iter().filter(|r| !r.ok) {
            *fails.entry(r.json["fail"].as_str().unwrap_or("").to_string()).or_insert(0) += 1;
        }
        let mut slips: Vec<f64> = runs.iter().filter(|r| r.ok).filter_map(|r| r.json["slip_mm"].as_f64()).map(|x| x / 1000.0).collect();
        let slip_med = if slips.is_empty() { f64::INFINITY } else { pct(&mut slips, 0.5) };
        Gate { passed: runs.iter().filter(|r| r.ok).count(), of: runs.len(), fails, slip_med, disturb: runs.iter().map(|r| r.disturb).fold(nominal.disturb, f64::max) }
    }
    fn rate(&self) -> f64 {
        if self.of == 0 { 0.0 } else { self.passed as f64 / self.of as f64 }
    }
    /// 통과율이 문턱 이상
    fn accepted(&self) -> bool {
        self.of > 0 && self.rate() >= ROBUST_PASS - 1e-9
    }
    /// 고르는 열쇠(작을수록 앞): 통과율 높은 것, 다시 보기 자리에서 물체 상자가 손목 사진 안에 다 들어오는 것(look_out = 아님; 실물은 그 사진으로
    /// 자리를 고친다), 쥠 여유(미끄럼 가운데값 0.1 mm 단위), 흔들림(0.1 mm 단위), 후보 번호
    fn key(&self, look_out: bool, k: usize) -> (i64, bool, i64, i64, usize) {
        let mm10 = |x: f64| if x.is_finite() { (x * 1e4).round() as i64 } else { i64::MAX };
        (-((self.rate() * 1000.0).round() as i64), look_out, mm10(self.slip_med), mm10(self.disturb), k)
    }
    fn put(&self, e: &mut Value) {
        e["pass_rate"] = json!((self.rate() * 1000.0).round() / 1000.0);
        e["worlds_passed"] = json!(self.passed);
        e["worlds_run"] = json!(self.of);
        e["world_fails"] = json!(self.fails);
        e["slip_median_mm"] = if self.slip_med.is_finite() { json!(r1(self.slip_med * 1000.0)) } else { Value::Null };
        e["disturbed_worst_mm"] = json!(r1(self.disturb * 1000.0));
    }
}

/// 팔 자세 · 기울기에 맞는 집게 기준점 IK. free(기울기 NaN) = 기울기를 풀이에 맡김(tcp_ik_free).
/// 넘겨 뻗기는 어깨 들기 · 팔꿈치가 범위 끝 가까이라 앞 해에서 못 풀면 기본 씨앗들(어깨 회전 · 손목 돌림은 그대로)로 다시
fn ik_for(robot: &Robot, free: bool, over: bool) -> impl Fn(V3, V3, &[f64; 5]) -> Option<([f64; 5], f64)> + '_ {
    move |p: V3, a: V3, s: &[f64; 5]| match (free, over) {
        (false, _) => robot.tcp_ik(p, a, s),
        (true, false) => robot.tcp_ik_free(p, s),
        (true, true) => robot.tcp_ik_free(p, s).or_else(|| kin::OVER_ARMS.iter().find_map(|o| robot.tcp_ik_free(p, &[s[0], o[0], o[1], o[2], s[4]]))),
    }
}

/// 후보 경로를 모두 만든다(IK 가 풀리고 관절 범위 안인 것만). 충돌은 물리가 본다.
/// 앞으로 뻗기는 기울기 × 방위 × 높이, 받침 위로 넘겨 뻗기는 기울기를 풀이에 맡기고 높이만 바꾼다
fn candidates(robot: &Robot, g: &Gripper, t: &Obj, margin: f64, bear: f64, configs: &[(&'static str, [f64; 5])], start: [f64; 6], rise: &[[f64; 6]], g0: f64) -> Vec<Cand> {
    let full = |j: &[f64; 5], gr: f64| [j[0], j[1], j[2], j[3], j[4], gr];
    let in_range = |q: &[f64; 6]| (0..5).all(|k| q[k] >= robot.limits[k].0 && q[k] <= robot.limits[k].1) && q[5] >= GRIP_RANGE.0 && q[5] <= GRIP_RANGE.1;
    let h = t.top - kin::DESK_Z;
    // (팔 자세, 씨앗, 기울기, 방위, 높이) 조합마다 IK 를 따로 푼다(스레드마다 하나), 결과는 조합 순서대로
    let combos: Vec<(&'static str, [f64; 5], f64, f64, f64)> = configs
        .iter()
        .flat_map(|&(cfg, home)| {
            let tl: Vec<f64> = if cfg == "over" { vec![f64::NAN] } else { TILTS.to_vec() };
            tl.into_iter().flat_map(move |tilt| AZIMUTHS.iter().copied().filter(move |&az| tilt > 0.0 || az == 0.0).flat_map(move |az| DEPTHS.map(|d| (cfg, home, tilt, az, d))))
        })
        .collect();
    use rayon::prelude::*;
    let per: Vec<Vec<Cand>> = combos
        .par_iter()
        .map(|&(cfg, home, tilt, az, depth)| {
            let mut out = vec![];
            let free = tilt.is_nan();
            let ik = ik_for(robot, free, cfg == "over");
            let (tl, ph) = (tilt.to_radians(), bear + az.to_radians());
            let a: V3 = [tl.sin() * ph.cos(), tl.sin() * ph.sin(), -tl.cos()];
            {
                let gz = (t.top - depth.min(h / 2.0)).max(kin::DESK_Z + 0.008);
                let Ok(gr) = grasp_at(robot, &ik, g, t, margin, a, gz, &home) else { return out };
                let (qg, tgt) = (gr.qg, gr.tgt);
                let (a, tilt) = if free {
                    let a = kin::col(&robot.tcp(&full(&qg, 0.0)).r, 0);
                    (a, r1((-a[2]).clamp(-1.0, 1.0).acos().to_degrees()))
                } else {
                    (a, tilt)
                };
                let Some((_, lp)) = lift_ik(&ik, tgt, a, &qg) else { return out };
                for pre in PRE_BACK {
                    // 준비 자세는 내리기 선과 같은 접근 축으로(넘겨 뻗기도 풀린 축 그대로)
                    let Some(qp) = robot.tcp_ik(kin::sub(tgt, kin::scale(a, pre)), a, &qg).map(|x| x.0) else { continue };
                    let Some((wps, look)) = pick_wps(robot, g, t, start, rise, &qp, tgt, a, pre, &gr, lp, g0) else { continue };
                    if wps.iter().filter(|(n, _)| *n != "start" && *n != "rise").all(|(_, q)| in_range(q)) {
                        out.push(Cand { config: cfg, tilt, az, depth, pre, wps, look, grasp: grasp_json(g, cfg, tilt, a, pre, &gr, look) });
                    }
                }
            }
            out
        })
        .collect();
    per.into_iter().flatten().collect()
}

/// 집기 계획 + 물리 실행(진짜 장면이 있을 때): (JSON, 물리 실행의 그릴 장)
/// 팔 몸체 둘레 여유(m): 이 안에 드는 물체만 물리에 넣는다. 관절 사이 마디 축에서 잰다(마디 반폭 약 3.5 cm + 물리가 계획 자세에서 벗어나는 몫)
const KEEP_R: f64 = 0.06;
/// 물리에 넣을 장면 물체 번호(차례대로): 집는 물체와, 후보 경로(경유점 사이 8 걸음)마다 팔 관절 사이 마디 위 1 cm 점에서 KEEP_R 안
/// (집게 끝은 KEEP_R + 집는 물체 반 대각선: 든 물체가 쓸고 지나는 곳)에 상자가 드는 물체. 그 밖의 물체에 닿으려면 먼저 넣은 물체를
/// 밀어야 하는데, 그 후보는 이미 흔듦 · 닿음으로 떨어진다(실물 기억 6 곳 · 시뮬 10 곳에서 계획 · 판정이 모든 물체를 넣은 것과 같음)
fn near_paths(robot: &Robot, scene: &sim::Scene, ti: usize, paths: &[Vec<(&'static str, [f64; 6])>]) -> Vec<usize> {
    let objs = &scene.objs;
    let gap = |a: &sim::MeshObj, p: V3| -> f64 {
        let d: V3 = std::array::from_fn(|k| ((p[k] - a.center[k]).abs() - a.extent[k] / 2.0).max(0.0));
        kin::norm(d)
    };
    let held_r = kin::norm(objs[ti].extent) / 2.0;
    let mut near = vec![false; objs.len()];
    near[ti] = true;
    let mut pts: Vec<(V3, f64)> = vec![];
    for w in paths {
        for k in 0..w.len().max(1) {
            let (a, b) = (w[k.saturating_sub(1)].1, w[k].1);
            for s in 0..=8 {
                let f = s as f64 / 8.0;
                let q: [f64; 6] = std::array::from_fn(|j| a[j] + f * (b[j] - a[j]));
                let fr = robot.frames(&q);
                for pair in fr.windows(2) {
                    let (p0, p1) = (pair[0].p, pair[1].p);
                    let n = (kin::norm(kin::sub(p1, p0)) / 0.01).ceil().max(1.0) as usize;
                    for i in 0..=n {
                        pts.push((kin::add(p0, kin::scale(kin::sub(p1, p0), i as f64 / n as f64)), KEEP_R));
                    }
                }
                pts.push((robot.tcp(&q).p, KEEP_R + held_r));
            }
        }
    }
    for (i, o) in objs.iter().enumerate() {
        if !near[i] && pts.iter().any(|(p, r)| gap(o, *p) < *r) {
            near[i] = true;
        }
    }
    (0..objs.len()).filter(|&i| near[i]).collect()
}

pub fn plan_pick_run(o: &PickOpt) -> Result<(Value, Vec<phys::Frame>), String> {
    // 읽기를 겹친다: 물체 출처 · --scene 장면 · 팔 메쉬는 스레드로, 그동안 본 스레드는 로봇을 읽고 집게 최대 벌림을 잰다.
    // 오류는 차례대로 본다(로봇 → 메쉬 → 출처 → not_found → 장면)
    let (robot, rd, src, scene_arg, open) = std::thread::scope(|sc| {
        let h_src = sc.spawn(|| source(o.mem, o.floor_z));
        let h_scene = o.scene.map(|p| sc.spawn(move || sim::load_scene(p)));
        let h_rd = sc.spawn(|| Renderer::new(o.robot, 4, 4));
        let h_pads = sc.spawn(|| crate::drive::pad_gaps(o.robot));
        let robot = kin::load(o.robot);
        let rd = h_rd.join().unwrap();
        let pads = h_pads.join().unwrap();
        (robot, rd, h_src.join().unwrap(), h_scene.map(|h| h.join().unwrap()), pads)
    });
    let (robot, rd) = (robot?, rd?);
    // 서보 처짐 보상(phys::sag_comp): 물리 실행 · 내보내는 프로그램은 목표 자세가 아니라 처짐을 거스른 명령
    let rt = phys::robot_text(o.robot)?;
    let (kp, fric) = (phys::servo_kp(&rt), phys::servo_friction(&rt));
    let comp = |w: &[(&'static str, [f64; 6])]| -> Vec<(&'static str, [f64; 6])> {
        w.iter().enumerate().map(|(i, (n, q))| (*n, if *n == "start" { *q } else { phys::sag_comp(&robot, &kp, &fric, &w[i.saturating_sub(1)].1, q) })).collect()
    };
    let g = Gripper::new(&rd, &robot).with_pads(open?);
    let open = max_open(&g);
    let (objs, src_scene) = src?;
    let Some(t) = objs.iter().find(|x| x.id == o.id) else {
        return Ok((json!({"status": "not_found", "id": o.id, "ids": objs.iter().map(|x| x.id).collect::<Vec<_>>()}), vec![]));
    };
    // 한쪽 끝에서 쥐기: 쥘 자리를 긴 축을 따라 옮긴 물체로 계획한다(닫는 축은 그대로 짧은 축)
    let shifted;
    let t = if o.at != 0.0 {
        let (s, c) = t.yaw.sin_cos();
        shifted = Obj { c: [t.c[0] + c * o.at, t.c[1] + s * o.at], ..t.clone() };
        &shifted
    } else {
        t
    };
    // 출처가 장면이면 그 장면이 곧 진짜(--scene 없이도 진짜 물체 검사)
    let scene = match scene_arg {
        Some(s) => Some(s?),
        None => src_scene,
    };
    let obj = json!({"id": t.id, "name": t.name, "center_mm": [r1(t.c[0] * 1000.0), r1(t.c[1] * 1000.0)],
        "width_mm": r1(t.wid * 1000.0), "height_mm": r1((t.top - kin::DESK_Z) * 1000.0)});
    // 두 턱 바깥 여유(drive 의 grasps · draft 와 같은 값): 기억의 가운데 · 폭 오차를 덮게 벌림 가운데를 물체 가운데에
    let Some(margin) = margin_for(t.wid, open) else {
        return Ok((json!({"status": "too_wide", "object": obj, "gripper_max_open_mm": r1(open * 1000.0), "need_mm": r1((t.wid + GRIP_MARGIN / 2.0) * 1000.0)}), vec![]));
    };
    // 집는 높이: 윗면에서 2.5 cm(낮은 물체는 높이 절반) 아래, 책상 8 mm 위까지
    let h = t.top - kin::DESK_Z;
    let gz = (t.top - (0.025f64).min(h / 2.0)).max(kin::DESK_Z + 0.008);
    // 물체 방향(받침에서, 바깥으로 기울일 쪽)과 팔 자세 씨앗: 앞으로 뻗기, 안 되면 받침 위로 넘겨 뒤로 뻗기(kin::Robot::reach_seeds)
    let bear = t.c[1].atan2(t.c[0]);
    let q0 = scene.as_ref().map(|s| s.q0).unwrap_or(sim::REST_Q);
    let configs = robot.reach_seeds([t.c[0], t.c[1], gz], sim::IK_SEED);
    let full = |j: &[f64; 5], gr: f64| [j[0], j[1], j[2], j[3], j[4], gr];
    let start = full(&[q0[0], q0[1], q0[2], q0[3], q0[4]], q0[5]);
    // 시작 자세에서 먼저 똑바로 RISE 올라선다(책상 가까이 쉬는 자세에서 옆으로 쓸지 않게)
    let rise = rise_line(&robot, &start);
    // 진짜 물체(시뮬 장면) 가운데 집는 물체
    let truth_t = scene.as_ref().and_then(|s| {
        s.objs.iter().enumerate().map(|(i, m)| (i, (m.center[0] - t.c[0]).hypot(m.center[1] - t.c[1]))).filter(|x| x.1 < 0.08).min_by(|a, b| a.1.partial_cmp(&b.1).unwrap()).map(|x| x.0)
    });
    // 기울기(바로 위부터) × 접근 거리 후보마다 경로를 풀고 충돌을 본다. 충돌 없는 첫 경로, 없으면 닿는 점이 가장 적은 경로.
    // 그동안 다른 스레드가 진짜 장면의 물리 모델(물체 껍질 · MJCF)을 만든다
    let mut best: Option<Value> = None;
    let mut best_wps: Option<(Vec<(&'static str, [f64; 6])>, f64)> = None;
    let mut best_hits = usize::MAX;
    let mut tried = vec![];
    let checked = |steps: usize| json!({"steps": steps, "memory_objects": objs.len(), "scene_objects": scene.as_ref().map(|s| s.objs.len()), "scene_target": truth_t.map(|i| scene.as_ref().unwrap().objs[i].name.clone())});
    let t_phys = std::time::Instant::now();
    let hulls = std::thread::scope(|sc| {
        let h_model = scene.as_ref().filter(|_| truth_t.is_some()).map(|s| sc.spawn(move || phys::hulls(s)));
        for &(cfg, home) in &configs {
            // 기울기 NaN = 기울기를 풀이에 맡김(tcp_ik_free): 넘겨 뻗기는 이것만, 앞으로 뻗기는 정한 기울기가 다 안 되면 마지막에
            let over = cfg == "over";
            for tilt_deg in if over { vec![f64::NAN] } else { tilts().into_iter().chain([f64::NAN]).collect() } {
                let free = tilt_deg.is_nan();
                let ik = ik_for(&robot, free, over);
                let tl = tilt_deg.to_radians();
                let a: V3 = [tl.sin() * bear.cos(), tl.sin() * bear.sin(), -tl.cos()];
                let gr = match grasp_at(&robot, &ik, &g, t, margin, a, gz, &home) {
                    Ok(x) => x,
                    Err(f) => {
                        tried.push(json!({"config": cfg, "tilt_deg": tilt_deg, "fail": f}));
                        continue;
                    }
                };
                let (qg, tgt) = (gr.qg, gr.tgt);
                // 넘겨 뻗기는 풀린 접근 축 · 기울기를 쓴다
                let (a, tilt_deg) = if free {
                    let a = kin::col(&robot.tcp(&full(&qg, 0.0)).r, 0);
                    (a, r1((-a[2]).clamp(-1.0, 1.0).acos().to_degrees()))
                } else {
                    (a, tilt_deg)
                };
                let Some((_, lp)) = lift_ik(&ik, tgt, a, &qg) else {
                    tried.push(json!({"config": cfg, "tilt_deg": tilt_deg, "fail": "lift_ik"}));
                    continue;
                };
                for pre in PRE_BACK {
                    // 접근: 접근 축을 거슬러 pre 만큼 물러선 곳(내리기 선과 같은 축)
                    let Some(qp) = robot.tcp_ik(kin::sub(tgt, kin::scale(a, pre)), a, &qg).map(|x| x.0) else {
                        tried.push(json!({"config": cfg, "tilt_deg": tilt_deg, "pre_mm": pre * 1000.0, "fail": "pre_ik"}));
                        continue;
                    };
                    let Some((wps, look)) = pick_wps(&robot, &g, t, start, &rise, &qp, tgt, a, pre, &gr, lp, q0[5]) else {
                        tried.push(json!({"config": cfg, "tilt_deg": tilt_deg, "pre_mm": pre * 1000.0, "fail": "line_ik"}));
                        continue;
                    };
                    let (n_hits, hits, steps) = check_path(&robot, &rd, &wps, &objs, t.id, scene.as_ref(), truth_t);
                    tried.push(json!({"config": cfg, "tilt_deg": tilt_deg, "pre_mm": pre * 1000.0, "collision_points": n_hits}));
                    if n_hits >= best_hits {
                        continue;
                    }
                    best_hits = n_hits;
                    best = Some(json!({
                        "status": if n_hits == 0 { "ok" } else { "collision" },
                        "object": obj,
                        "grasp": grasp_json(&g, cfg, tilt_deg, a, pre, &gr, look),
                        "waypoints": wps_json(&robot, &wps), "program": wps_program(&comp(&wps)),
                        "checked": checked(steps),
                        "collision_points": n_hits,
                        "collisions": hits,
                    }));
                    best_wps = Some((wps.clone(), look));
                    if n_hits == 0 {
                        break;
                    }
                }
                if best_hits == 0 {
                    break;
                }
            }
            if best_hits == 0 {
                break;
            }
        }
        h_model.map(|h| h.join().unwrap())
    });
    let mut out = best.unwrap_or_else(|| json!({"status": "unreachable", "object": obj, "reach_mm": r1(t.c[0].hypot(t.c[1]) * 1000.0)}));
    out["tried"] = json!(tried);
    // 물리로 후보를 모두 돌려 본다: 기울기 × 방위 × 잡는 높이 × 접근 거리. 기본 세계에서 쥐고 들렸고 흔들기 뒤에도 미끄러지지 않았고
    // 다른 물체를 흔들지 않은(5 mm 안) 후보를 섭동 관문(섭동 세계 phys::ROBUST_N 개)에 다시 돌려, 통과율이 ROBUST_PASS 이상인 것 가운데
    // 통과율 · 쥠 여유 · 흔들림 · 앞 후보(맨 앞 = 위 충돌 검사가 고른 경로) 차례로 고르고, 그 명령 궤적(50 Hz)을 낸다.
    // physics.ok = 관문을 넘은 후보가 있음. 기본 세계 성공 후보가 있으면 grasp · waypoints · 충돌 검사를 가장 버티는 후보로 바꾸고
    // status = ok(관문을 넘음) 또는 not_robust(위 계획이 collision · unreachable 이었으면 promoted_from 에 남긴다).
    // 기본 세계 성공 후보가 없으면 위 계획 그대로, 위 계획이 ok 였으면 physics_fail
    let mut frames = vec![];
    if let (Some(hulls), Some(ti_s)) = (hulls, truth_t) {
        let t_batch = std::time::Instant::now();
        let mut rob_ms = 0.0;
        let mut cands: Vec<Cand> = best_wps.iter().map(|(w, look)| Cand { config: if out["grasp"]["config"] == "over" { "over" } else { "front" }, tilt: out["grasp"]["tilt_deg"].as_f64().unwrap_or(0.0), az: 0.0, depth: 0.025, pre: out["grasp"]["pre_back_mm"].as_f64().unwrap_or(0.0) / 1000.0, wps: w.clone(), look: *look, grasp: out["grasp"].clone() }).collect();
        // 같은 경로는 한 번만(낮은 물체는 두 잡는 높이가 같은 높이로 잘리고, 맨 앞 = 충돌 검사가 고른 경로도 후보 하나와 같다)
        for c in candidates(&robot, &g, t, margin, bear, &configs, start, &rise, q0[5]) {
            if !cands.iter().any(|u| u.wps == c.wps) {
                cands.push(c);
            }
        }
        // 물리에 넣는 물체: 후보 경로가 지나는 곳 둘레의 것만(멀리 있는 물체는 결과를 바꾸지 않고 걸음마다 접촉 계산만 늘린다).
        // 그릴 장을 내면(record) 장면 물체 번호 그대로 모두
        let sc_ = scene.as_ref().unwrap();
        let keep = (o.record == 0).then(|| near_paths(&robot, sc_, ti_s, &cands.iter().map(|c| comp(&c.wps)).collect::<Vec<_>>()));
        let ti = keep.as_ref().map_or(ti_s, |k| k.iter().position(|&i| i == ti_s).unwrap_or(0));
        let model = phys::Model::from_hulls(o.robot, sc_, &hulls, keep.as_deref());
        let n_phys = keep.as_ref().map_or(sc_.objs.len(), Vec::len);
        out["physics"] = match model {
            Ok(m) => match phys::batch(&m, &start, &cands.iter().map(|c| comp(&c.wps)).collect::<Vec<_>>(), ti) {
                Ok(runs) => 'phys: {
                    // 섭동 관문: 기본 세계에서 성공한 후보를 섭동 세계(phys::perturbations)에서 다시 돌린다
                    let oks: Vec<usize> = (0..runs.len()).filter(|&k| runs[k].ok).collect();
                    let t_rob = std::time::Instant::now();
                    let set = phys::perturbations(phys::ROBUST_N, bear, o.exec);
                    let sub: Vec<_> = oks.iter().map(|&k| comp(&cands[k].wps)).collect();
                    let place = placer(&robot, o.exec, sub.iter().map(|w| close_of(w)).collect());
                    let rob = match phys::robust(&m, &sub, ti, &set, &place) {
                        Ok(r) => r,
                        Err(e) => break 'phys json!({"ok": false, "error": e}),
                    };
                    let mut gate: Vec<Option<Gate>> = runs.iter().map(|_| None).collect();
                    // 관문에서 돌린 후보만(모든 세계를 통과한 후보가 나오면 뒤 후보는 돌리지 않는다)
                    for (n, &k) in oks.iter().enumerate().filter(|(n, _)| !rob[*n].is_empty()) {
                        gate[k] = Some(Gate::of(&runs[k], &rob[n]));
                    }
                    rob_ms = t_rob.elapsed().as_secs_f64() * 1e3;
                    // 고르기: 통과율 높은 것, 다음 다시 보기 자리에서 물체가 사진 안에 다 들어오는 것, 다음 쥠 여유(통과 세계 미끄럼 가운데값이 작은 것),
                    // 다음 흔들림이 적은 것, 다음 앞 후보.
                    // 받아들이기: 통과율이 ROBUST_PASS 이상
                    let top = (0..runs.len()).filter_map(|k| gate[k].as_ref().map(|g| (k, g))).min_by_key(|(k, g)| g.key(cands[*k].look < 0.0, *k)).map(|x| x.0);
                    let best = top.filter(|&k| gate[k].as_ref().is_some_and(Gate::accepted));
                    let list: Vec<Value> = cands.iter().zip(&runs).zip(&gate).map(|((c, r), g)| {
                        let mut e = json!({"config": c.config, "tilt_deg": c.tilt, "azimuth_deg": c.az, "depth_mm": c.depth * 1000.0, "pre_back_mm": (c.pre * 1000.0).round(),
                               "ok": r.ok, "fail": r.json["fail"], "lift_mm": r.json["lift_mm"], "slip_mm": r.json["slip_mm"], "sag_deg": r.json["sag_deg"],
                               "disturbed_max_mm": r.json["disturbed_max_mm"], "look_margin": c.grasp["look_margin"]});
                        match g {
                            Some(g) => g.put(&mut e),
                            None if r.ok => e["pass_rate"] = Value::Null,
                            None => {}
                        }
                        e
                    }).collect();
                    let (pe, cb, fj) = o.exec.residual();
                    let mut j = json!({"ok": best.is_some(), "exec": {"mode": o.exec.name(), "position_mm": pe * 1000.0, "camera_bias_mm": cb * 1000.0, "follows_jaw": fj},
                        "candidates": cands.len(), "succeeded": oks.len(),
                        "gated": gate.iter().flatten().count(), "robust_passed": gate.iter().flatten().filter(|g| g.accepted()).count(), "target": scene.as_ref().unwrap().objs[ti_s].name, "physics_objects": n_phys,
                        "overlaps_ignored": m.overlaps, "chosen": best, "most_robust": top, "tried": list});
                    if let Some(k) = top {
                        let mut r = json!({});
                        gate[k].as_ref().unwrap().put(&mut r);
                        j["robust"] = r;
                    }
                    let pick = top.unwrap_or(0);
                    if let Some(c) = cands.get(pick) {
                        j["result"] = runs[pick].json.clone();
                        j["waypoints"] = wps_json(&robot, &c.wps);
                        j["program"] = wps_program(&comp(&c.wps));
                        if best.is_some() {
                        let tr = &runs[pick].traj;
                        j["trajectory"] = json!({"rate_hz": phys::CMD_HZ, "joints": kin::JOINTS, "units": "rad",
                            "waypoints": c.wps.iter().map(|w| w.0).collect::<Vec<_>>(), "wp": tr.wp,
                            "q_rad": tr.q.iter().map(|q| q.map(|x| (x * 1e5).round() / 1e5)).collect::<Vec<_>>()});
                        }
                        if o.record > 0 {
                            let mut ps = phys::PhysScene::new(&m, &start)?;
                            frames = ps.execute(&c.wps, ti, o.record).frames;
                        }
                    }
                    // 기본 세계에서 성공한 후보가 있으면 계획은 가장 버티는 후보(top): 관문을 넘었으면 ok, 아니면 not_robust.
                    // 없으면 위 계획 그대로(ok 였으면 physics_fail)
                    if let Some(k) = top {
                        let c = &cands[k];
                        let (n_hits, hits, steps) = check_path(&robot, &rd, &c.wps, &objs, t.id, scene.as_ref(), truth_t);
                        if out["status"] != "ok" {
                            out["promoted_from"] = out["status"].clone();
                        }
                        if let Some(m) = out.as_object_mut() {
                            m.remove("reach_mm");
                        }
                        out["status"] = json!(if best.is_some() { "ok" } else { "not_robust" });
                        out["grasp"] = c.grasp.clone();
                        out["waypoints"] = wps_json(&robot, &c.wps);
                        out["program"] = wps_program(&comp(&c.wps));
                        out["checked"] = checked(steps);
                        out["collision_points"] = json!(n_hits);
                        out["collisions"] = json!(hits);
                    } else if out["status"] == "ok" {
                        out["status"] = json!("physics_fail");
                    }
                    j
                }
                Err(e) => json!({"ok": false, "error": e}),
            },
            Err(e) => json!({"ok": false, "error": e}),
        };
        eprintln!(
            "물리: 후보 {} 개 · 성공 {} · 섭동 관문 통과 {} · {:.0} ms (섭동 관문 {:.0} ms, 모델은 계획과 겹쳐 {:.0} ms 에 준비)",
            cands.len(),
            out["physics"]["succeeded"],
            out["physics"]["robust_passed"],
            t_batch.elapsed().as_secs_f64() * 1e3,
            rob_ms,
            t_phys.elapsed().as_secs_f64() * 1e3 - t_batch.elapsed().as_secs_f64() * 1e3
        );
    }
    if let (Some(dir), Some(sc), Some(wps)) = (o.shots, scene.as_ref(), out["waypoints"].as_array()) {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        let mut rd = Renderer::new(o.robot, 640, 480)?;
        let mut files = vec![];
        for (k, w) in wps.iter().enumerate() {
            let q: Vec<f64> = w["q_deg"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap().to_radians()).collect();
            let shot = rd.render(&robot, sc, &[q[0], q[1], q[2], q[3], q[4], q[5]]);
            let f = dir.join(format!("{k}_{}.png", w["name"].as_str().unwrap_or("")));
            image::save_buffer(&f, &shot.rgb, 640, 480, image::ExtendedColorType::Rgb8).map_err(|e| e.to_string())?;
            files.push(f.to_string_lossy().into_owned());
        }
        out["shots"] = json!(files);
    }
    Ok((out, frames))
}

/// 이미 낸 집기 계획(plan pick 의 physics.program: pick-real 이 실물 팔에 보내는 명령)을 시뮬 장면에서 기본 세계와 섭동 세계 ROBUST_N 개
/// 모두에서 판정한다. 시작 = 장면의 처음 자세, 명령 키는 그대로(처짐 보상을 더하지 않음). 집는 물체 = 계획 object 가운데에
/// 가장 가까운 장면 물체. status: ok(문턱 이상) · not_robust · physics_fail(기본 세계에서 실패)
pub fn score(robot: &Path, scene: &Path, plan: &Path, exec: phys::Exec) -> Result<Value, String> {
    let sc = sim::load_scene(scene)?;
    let p: Value = serde_json::from_str(&std::fs::read_to_string(plan).map_err(|e| format!("{}: {e}", plan.display()))?).map_err(|e| e.to_string())?;
    let keys = p["physics"]["program"]["keys"].as_array().ok_or("계획에 physics.program 이 없음")?;
    let mut wps: Vec<(String, [f64; 6])> = vec![("start".into(), sc.q0)];
    for k in keys {
        let q = k["q"].as_array().filter(|q| q.len() == 6).ok_or("키의 q 는 관절 6 개(도)")?;
        wps.push((k["label"].as_str().unwrap_or("").to_string(), std::array::from_fn(|i| q[i].as_f64().unwrap_or(0.0).to_radians())));
    }
    if !wps.iter().any(|w| w.0 == "close") {
        return Err("프로그램에 close 키가 없음".into());
    }
    let c = p["object"]["center_mm"].as_array().and_then(|c| Some([c.first()?.as_f64()? / 1000.0, c.get(1)?.as_f64()? / 1000.0])).ok_or("계획에 object.center_mm 이 없음")?;
    let d = |i: usize| (sc.objs[i].center[0] - c[0]).hypot(sc.objs[i].center[1] - c[1]);
    let ti = (0..sc.objs.len()).min_by(|&a, &b| d(a).partial_cmp(&d(b)).unwrap()).ok_or("장면에 물체가 없음")?;
    let m = phys::Model::new(robot, &sc)?;
    let w: Vec<(&str, [f64; 6])> = wps.iter().map(|(n, q)| (n.as_str(), *q)).collect();
    let t0 = std::time::Instant::now();
    let nominal = phys::batch(&m, &sc.q0, std::slice::from_ref(&w), ti)?.remove(0);
    let o = &sc.objs[ti];
    let set = phys::perturbations(phys::ROBUST_N, o.center[1].atan2(o.center[0]), exec);
    let kr = kin::load(robot)?;
    let place = placer(&kr, exec, vec![close_of(&w)]);
    let runs = phys::robust(&m, std::slice::from_ref(&w), ti, &set, &place)?.remove(0);
    let g = Gate::of(&nominal, &runs);
    let status = if !nominal.ok { "physics_fail" } else if g.accepted() { "ok" } else { "not_robust" };
    let mut r = json!({"status": status, "exec": exec.name(), "target": o.name, "target_center_mm": [r1(o.center[0] * 1000.0), r1(o.center[1] * 1000.0)], "threshold": ROBUST_PASS,
        "nominal": nominal.json, "ms": (t0.elapsed().as_secs_f64() * 1e3).round(),
        "worlds": runs.iter().zip(&set).map(|(r, p)| json!({"ok": r.ok, "fail": r.json["fail"], "dxy_mm": place(0, p).0.map(|x| r1(x * 1000.0)), "yaw_deg": r1(p.yaw.to_degrees()),
            "mass": (p.mass * 100.0).round() / 100.0, "friction": (p.friction * 100.0).round() / 100.0, "grip_force": (p.grip_force * 100.0).round() / 100.0,
            "joint_off_deg": p.joint_off.map(|x| (x.to_degrees() * 100.0).round() / 100.0)})).collect::<Vec<_>>()});
    g.put(&mut r);
    Ok(r)
}

/// 관절 경로를 구간마다 (가장 크게 도는 관절 ÷ STEP_RAD, 1 … STEPS) 걸음으로 보간하며 팔 메쉬 점이 책상 · 다른 물체(기억 상자 MARGIN 여유, 장면 진짜 상자)에 닿는지.
/// 위팔부터 끝 메쉬는 제 받침 상자에도 닿으면 안 된다. 집는 물체는 open→grasp 부터 턱만 들어가도 된다. (닿은 점 수, 구간 · 메쉬 · 닿은 것별 요약, 걸음 수)
fn check_path(robot: &Robot, rd: &Renderer, wps: &[(&str, [f64; 6])], objs: &[Obj], target: u64, scene: Option<&sim::Scene>, truth_t: Option<usize>) -> (usize, Vec<Value>, usize) {
    let open_k = wps.iter().position(|w| w.0 == "open").unwrap_or(usize::MAX);
    // 걸음(구간 k, 걸음 s, 관절) 목록: 걸음마다 따로 검사하고, 닿은 점은 걸음 순서대로 합친다
    let jobs: Vec<(usize, usize, [f64; 6])> = (1..wps.len())
        .flat_map(|k| {
            let (a, b) = (wps[k - 1].1, wps[k].1);
            let big = (0..6).map(|j| (b[j] - a[j]).abs()).fold(0.0, f64::max);
            let n = ((big / STEP_RAD).ceil() as usize).clamp(1, STEPS);
            (1..=n).map(move |s| {
                let f = s as f64 / n as f64;
                (k, s, std::array::from_fn(|j| a[j] + f * (b[j] - a[j])))
            })
        })
        .collect();
    let trig: Vec<(f64, f64)> = objs.iter().map(|o| o.yaw.sin_cos()).collect();
    // 빠른 거르기: 장애물마다 세계 축 상자(점이 닿을 수 있는 곳을 다 담게 조금 키움). 메쉬 상자와 겹치지 않으면 그 메쉬 점은 볼 것 없다
    const SLACK: f64 = 1e-6;
    let mem_box: Vec<[V3; 2]> = objs
        .iter()
        .zip(&trig)
        .map(|(o, &(s, c))| {
            let (a, b) = (o.len / 2.0 + MARGIN, o.wid / 2.0 + MARGIN);
            let (hx, hy) = (c.abs() * a + s.abs() * b + SLACK, s.abs() * a + c.abs() * b + SLACK);
            [[o.c[0] - hx, o.c[1] - hy, kin::DESK_Z - MARGIN - SLACK], [o.c[0] + hx, o.c[1] + hy, o.top + MARGIN + SLACK]]
        })
        .collect();
    let scene_box: Vec<[V3; 2]> = scene.map_or(vec![], |sc| {
        sc.objs.iter().map(|m| [std::array::from_fn(|a| m.center[a] - 0.5 * m.extent[a] - SLACK), std::array::from_fn(|a| m.center[a] + 0.5 * m.extent[a] + SLACK)]).collect()
    });
    let overlap = |a: &[V3; 2], b: &[V3; 2]| (0..3).all(|k| a[0][k] <= b[1][k] && b[0][k] <= a[1][k]);
    // 제 받침: 받침 몸체 메쉬(움직이지 않음)의 세계 상자. 위팔부터 끝까지의 메쉬 점이 그 안에 들면 닿음(뒤로 넘겨 뻗을 때 받침을 긁지 않게)
    let geoms = robot.mesh_geoms();
    let (b_base, b_upper) = (robot.body_index("base").unwrap_or(0), robot.body_index("upper_arm").unwrap_or(usize::MAX));
    let base_box = rd.arm_parts(robot, &wps[0].1).iter().zip(&geoms).filter(|(_, g)| g.0 == b_base).fold(
        [[f64::INFINITY; 3], [f64::NEG_INFINITY; 3]],
        |mut b, ((_, pose, _, [lo, hi]), _)| {
            for c in 0..8 {
                let v = [if c & 1 == 0 { lo[0] } else { hi[0] }, if c & 2 == 0 { lo[1] } else { hi[1] }, if c & 4 == 0 { lo[2] } else { hi[2] }];
                let p = kin::add(pose.p, kin::mv(&pose.r, v));
                for k in 0..3 {
                    b[0][k] = b[0][k].min(p[k]);
                    b[1][k] = b[1][k].max(p[k]);
                }
            }
            b
        },
    );
    // 닿은 것 번호: 0 = 책상, 1 + i = 기억 물체 i, 1 + objs.len() + i = 장면 물체 i
    let n_mem = objs.len() as u32;
    const SELF_BASE: u32 = u32::MAX;
    // 한 걸음에서 닿은 점: (메쉬, 닿은 것 번호, 점)
    let one = |&(k, _, qs): &(usize, usize, [f64; 6])| -> Vec<(&str, u32, V3)> {
        let near_target = k > open_k;
        let mut out = vec![];
        let (mut mc, mut scc) = (vec![], vec![]);
        for ((mesh, pose, tris, [lo, hi]), g) in rd.arm_parts(robot, &qs).into_iter().zip(&geoms) {
            // 메쉬 세계 상자: 제 틀 상자 가운데를 옮기고, 반너비는 |R| 로
            let cl: V3 = std::array::from_fn(|j| 0.5 * (lo[j] + hi[j]));
            let hl: V3 = std::array::from_fn(|j| 0.5 * (hi[j] - lo[j]));
            let cw = kin::add(pose.p, kin::mv(&pose.r, cl));
            let hw: V3 = std::array::from_fn(|i| (0..3).map(|j| pose.r[i][j].abs() * hl[j]).sum::<f64>() + SLACK);
            let wb = [kin::sub(cw, hw), kin::add(cw, hw)];
            let desk_ok = wb[0][2] < kin::DESK_Z + 0.002 + SLACK && !mesh.starts_with("base");
            mc.clear();
            mc.extend((0..objs.len()).filter(|&i| overlap(&wb, &mem_box[i])));
            scc.clear();
            scc.extend((0..scene_box.len()).filter(|&i| overlap(&wb, &scene_box[i])));
            let self_ok = g.0 >= b_upper && overlap(&wb, &base_box);
            if !desk_ok && !self_ok && mc.is_empty() && scc.is_empty() {
                continue;
            }
            let jaw = mesh == JAW_MOVING || mesh == JAW_FIXED;
            for t in tris.iter().step_by(3) {
                for v in t {
                    let p = kin::add(pose.p, kin::mv(&pose.r, [v[0] as f64, v[1] as f64, v[2] as f64]));
                    let mut with = None;
                    if desk_ok && p[2] < kin::DESK_Z + 0.002 {
                        with = Some(0);
                    }
                    if self_ok && (0..3).all(|k| p[k] > base_box[0][k] && p[k] < base_box[1][k]) {
                        with = Some(SELF_BASE);
                    }
                    for &i in &mc {
                        let x = &objs[i];
                        let me = x.id == target;
                        if me && jaw && near_target {
                            continue;
                        }
                        let (sn, cs) = trig[i];
                        if x.inside_sc(&p, if me { 0.0 } else { MARGIN }, sn, cs) {
                            with = Some(1 + i as u32);
                        }
                    }
                    if let Some(sc) = scene {
                        for &i in &scc {
                            if Some(i) == truth_t && jaw && near_target {
                                continue;
                            }
                            let m = &sc.objs[i];
                            if (0..3).all(|a| (p[a] - m.center[a]).abs() < 0.5 * m.extent[a]) {
                                with = Some(1 + n_mem + i as u32);
                            }
                        }
                    }
                    if let Some(w) = with {
                        out.push((mesh, w, p));
                    }
                }
            }
        }
        out
    };
    let label = |w: u32| -> String {
        if w == 0 {
            "desk".to_string()
        } else if w == SELF_BASE {
            "self:base".to_string()
        } else if w <= n_mem {
            let x = &objs[w as usize - 1];
            format!("memory:O{}:{}", x.id, x.name)
        } else {
            format!("scene:{}", scene.unwrap().objs[(w - 1 - n_mem) as usize].name)
        }
    };
    let nt = std::thread::available_parallelism().map_or(4, |n| n.get()).min(jobs.len().max(1));
    let mut per: Vec<Vec<(&str, u32, V3)>> = vec![vec![]; jobs.len()];
    let (jr, one) = (&jobs, &one);
    std::thread::scope(|sc| {
        let hs: Vec<_> = (0..nt).map(|t| sc.spawn(move || (t..jr.len()).step_by(nt).map(|j| (j, one(&jr[j]))).collect::<Vec<_>>())).collect();
        for h in hs {
            for (j, v) in h.join().unwrap() {
                per[j] = v;
            }
        }
    });
    // (구간, 메쉬, 닿은 것 번호) → (점 수, 첫 걸음, 첫 점, 첫 차례). 이름이 같은 번호(같은 이름 물체)는 글자 열쇠에서 합친다
    let mut by_code: std::collections::HashMap<(usize, &str, u32), (usize, usize, V3, usize)> = Default::default();
    let mut n_hits = 0usize;
    for ((k, s, _), v) in jobs.iter().zip(per) {
        for (mesh, w, p) in v {
            by_code.entry((*k, mesh, w)).or_insert((0, *s, p, n_hits)).0 += 1;
            n_hits += 1;
        }
    }
    let mut hits: std::collections::BTreeMap<(usize, &str, String), (usize, usize, V3, usize)> = Default::default();
    for ((k, mesh, w), (n, s, p, seq)) in by_code {
        let e = hits.entry((k, mesh, label(w))).or_insert((0, s, p, seq));
        e.0 += n;
        if seq < e.3 {
            (e.1, e.2, e.3) = (s, p, seq);
        }
    }
    let steps = jobs.len();
    let list = hits
        .iter()
        .map(|((k, mesh, w), (n, s, p, _))| json!({"segment": format!("{}->{}", wps[k - 1].0, wps[*k].0), "mesh": mesh, "with": w, "points": n, "first_step": s, "first_at_mm": mm3(*p)}))
        .collect();
    (n_hits, list, steps)
}

/// 옮기기를 올려 지나는 높이(m): 두 끝 가운데 높은 집게 끝 높이에서 이만큼 위까지 두 끝을 곧게 올리고 그 사이를 관절 선으로
const CARRY_UP: [f64; 4] = [0.0, 0.03, 0.06, 0.09];
/// 든 물체가 책상 위로 지나야 하는 틈(m)
const CARRY_DESK: f64 = 0.005;

/// 든 물체(집게 끝 둘레 상자: 가로 반너비 half_xy, 집게 끝 아래 below · 위 above m)와 팔 메쉬가 경로(관절 rad, 경유점 사이는 관절 직선)에서
/// 책상 · 물체(objs, MARGIN 여유)에 닿는 점 수와 첫 닿음
pub fn carry_hits(robot: &Robot, rd: &Renderer, wps: &[[f64; 6]], objs: &[Obj], held: (f64, f64, f64)) -> (usize, Option<Value>) {
    let named: Vec<(&str, [f64; 6])> = wps.iter().map(|q| ("carry", *q)).collect();
    let (n_arm, hits, _) = check_path(robot, rd, &named, objs, u64::MAX, None, None);
    if n_arm > 0 {
        return (n_arm, hits.first().cloned());
    }
    // 든 물체 상자: 경유점 사이를 STEP_RAD 걸음으로
    let (hxy, below, above) = held;
    let trig: Vec<(f64, f64)> = objs.iter().map(|o| o.yaw.sin_cos()).collect();
    for k in 1..wps.len() {
        let (a, b) = (wps[k - 1], wps[k]);
        let n = (((0..6).map(|j| (b[j] - a[j]).abs()).fold(0.0, f64::max) / STEP_RAD).ceil() as usize).max(1);
        for s in 0..=n {
            let q: [f64; 6] = std::array::from_fn(|j| a[j] + (b[j] - a[j]) * s as f64 / n as f64);
            let p = robot.tcp(&q).p;
            if p[2] - below < kin::DESK_Z + CARRY_DESK {
                return (1, Some(json!({"held_object": "desk", "tcp_mm": mm3(p)})));
            }
            // 상자 꼭짓점 · 가운데 아래 위 점이 물체 상자(여유 MARGIN) 안이면 닿음
            for (i, o) in objs.iter().enumerate() {
                let (sn, cs) = trig[i];
                for dx in [-hxy, 0.0, hxy] {
                    for dy in [-hxy, 0.0, hxy] {
                        for dz in [-below, 0.0, above] {
                            if o.inside_sc(&[p[0] + dx, p[1] + dy, p[2] + dz], MARGIN, sn, cs) {
                                return (1, Some(json!({"held_object": format!("O{}:{}", o.id, o.name), "tcp_mm": mm3(p)})));
                            }
                        }
                    }
                }
            }
        }
    }
    (0, None)
}

/// 든 자세 a → b 옮기기 길(관절 rad 경유점): 곧은 관절 선이 책상 · 물체에 안 닿으면 [a, b], 닿으면 두 끝을 같은 높이(높은 끝 + CARRY_UP)까지
/// 곧게(접근 축을 지키고, 안 되면 축을 풀어) 올려 그 사이를 관절 선으로 [a, a 위 …, b 위 …, b](낮은 높이부터, 처음 안 닿는 것). 다 닿으면 Err(닿은 곳)
pub fn carry_path(robot: &Robot, rd: &Renderer, a: [f64; 6], b: [f64; 6], objs: &[Obj], held: (f64, f64, f64)) -> Result<(Vec<[f64; 6]>, Value), String> {
    let (n, first) = carry_hits(robot, rd, &[a, b], objs, held);
    if n == 0 {
        return Ok((vec![a, b], json!({"via_z_mm": null})));
    }
    let up = |q: [f64; 6], h: f64| -> Option<Vec<[f64; 6]>> {
        if h < 0.002 {
            return Some(vec![]);
        }
        let t = robot.tcp(&q);
        let ax = kin::col(&t.r, 0);
        let s5 = [q[0], q[1], q[2], q[3], q[4]];
        // 접근 축을 지켜 못 오르면(팔이 닿는 끝) 축을 풀이에 맡긴 IK 로(rise_line 과 같음)
        let top = kin::add(t.p, [0.0, 0.0, h]);
        line(robot, t.p, top, ax, &s5, RAISE_STEP)
            .or_else(|| line_with(t.p, top, &s5, RAISE_STEP, |p, s| robot.tcp_ik_free(p, s)))
            .map(|l| l.iter().map(|x| [x[0], x[1], x[2], x[3], x[4], q[5]]).collect())
    };
    let (za, zb) = (robot.tcp(&a).p[2], robot.tcp(&b).p[2]);
    for h in CARRY_UP {
        let z = za.max(zb) + h;
        let (Some(ua), Some(ub)) = (up(a, z - za), up(b, z - zb)) else { continue };
        let mut w = vec![a];
        w.extend(&ua);
        w.extend(ub.iter().rev());
        w.push(b);
        if carry_hits(robot, rd, &w, objs, held).0 == 0 {
            return Ok((w, json!({"via_z_mm": r1(z * 1000.0), "rise_a_mm": r1((z - za) * 1000.0), "rise_b_mm": r1((z - zb) * 1000.0), "direct_hit": first})));
        }
    }
    Err(format!("옮기기 길이 높은 끝 위 {} mm 까지 올려도 닿음(또는 못 오름): {}", CARRY_UP[CARRY_UP.len() - 1] * 1000.0, first.unwrap_or(Value::Null)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 뷰어 답: 200 이고 다 온 것만
    #[test]
    fn http_answers_are_taken_whole() {
        let b = |t: &str| http_body(t.as_bytes()).map(|x| String::from_utf8(x).unwrap());
        assert_eq!(b("HTTP/1.1 200 OK\r\ncontent-length: 5\r\n\r\nhello"), Some("hello".into()));
        assert_eq!(b("HTTP/1.1 200 OK\r\nContent-Length: 9\r\n\r\nhello"), None);
        assert_eq!(b("HTTP/1.1 404 Not Found\r\nContent-Length: 1\r\n\r\nx"), None);
        assert_eq!(live_file(Path::new("data/memory/desk")), Path::new("data/memory/desk.live"));
    }
}
