//! 기억 폴더 저장 · 읽기. 바뀐 것이 있을 때만, 임시 파일에 쓴 뒤 이름 바꾸기(원자적 교체)로.
//!
//! ```text
//! <기억 폴더>/
//!   objects.json    기계용(스키마 고정, "schema"·"version"): 물체마다 자리·자세·크기·잡기·확신도·자주 있던 곳·확인 자세
//!   desk.md         사람·LLM 용 요약(같은 내용, 물체마다 한 블록)
//!   history.jsonl   사건 기록(덧붙이기만): new · moved · moved_here · occluded · visible_again · held · released · label
//!   emb/O<id>.bin   사진 벡터 f32(little endian): 평균 1 개 + 대표 사진 k 개, 768 개씩
//!   crops/O<id>.jpg 가장 잘 본 사진
//! ```

use crate::{Memory, Object, State};
use serde_json::{Value, json};
use std::io::Write;
use std::path::Path;

pub const SCHEMA: &str = "pam/objects";
pub const VERSION: u32 = 1;
/// 사진 벡터를 만든 모델(다르면 다시 읽을 때 벡터를 버리고 새로 계산)
pub const EMB_MODEL: &str = "pe-core-l14-336+dinov3-vitb16";
pub const FRAME_NOTE: &str = "robot_base = MJCF world of ~/skillarm/models/so101/so101_task_robot.xml: x forward, y left, z up; metres, radians; desk plane z = -0.015";

fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = path.with_extension(format!("{}.tmp", path.extension().and_then(|e| e.to_str()).unwrap_or("")));
    {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_data()?;
    }
    std::fs::rename(&tmp, path)
}

/// 집게 최대 개도(m): SO-101 턱 사이
pub const MAX_OPEN: f64 = 0.09;

/// 모양(외곽선)에서 계산한 잡기 후보 상위 3 개: 중심 · 닫는 각 · 그 방향 폭 · 추천 개도(폭 + 1.5 cm) · 점수
pub fn grasps(o: &Object) -> Vec<Value> {
    let z = kin::DESK_Z + (o.size[2] / 2.0).max(0.004);
    crate::geom::grasp_candidates(&o.shape, MAX_OPEN - 0.015)
        .into_iter()
        .map(|(c, a, w, sc)| {
            json!({"center": [r4(c[0]), r4(c[1]), r4(z)], "closing_yaw": r4(a), "closing_axis": [r4(a.cos()), r4(a.sin())],
                "width_m": r4(w), "open_m": r4((w + 0.015).min(MAX_OPEN)), "score": (sc * 100.0).round() / 100.0, "approach": "top_down"})
        })
        .collect()
}

/// 점에서 구한 잡기 후보 → JSON("잡는 부분": 두 접촉점 · 법선 · 접근 벡터 · 폭 · 개도 · 점수)
pub fn grasp3_json(g: &crate::geom::Grasp3) -> Value {
    let v3 = |p: &[f64; 3]| [r4(p[0]), r4(p[1]), r4(p[2])];
    json!({"center": v3(&g.center), "contacts": [v3(&g.contacts[0]), v3(&g.contacts[1])], "normals": [v3(&g.normals[0]), v3(&g.normals[1])],
        "approach": v3(&g.approach), "closing_yaw": r4(g.closing_yaw), "closing_axis": [r4(g.closing_yaw.cos()), r4(g.closing_yaw.sin())],
        "object_width_m": r4(g.width), "width_m": r4(g.open), "score": (g.score * 100.0).round() / 100.0, "approach_kind": "top_down", "source": "points"})
}

/// 잡기 정보(1 위 후보): 물체 점에서 구한 것 > 외곽선에서 구한 것 > 상자 근사(짧은 축, 짧은 변 + 1.5 cm)
pub fn grasp(o: &Object) -> Value {
    if let Some(g) = o.grasps3.first() {
        return grasp3_json(g);
    }
    if let Some(g) = grasps(o).into_iter().next() {
        let mut g = g;
        g["object_width_m"] = g["width_m"].clone();
        g["width_m"] = g["open_m"].clone();
        return g;
    }
    let short = [-(o.yaw.sin()), o.yaw.cos()];
    let z = kin::DESK_Z + (o.size[2] / 2.0).max(0.004);
    json!({
        "center": [r4(o.pos[0]), r4(o.pos[1]), r4(z)],
        "closing_axis": [r4(short[0]), r4(short[1])],
        "closing_yaw": r4(crate::wrap_yaw(o.yaw + std::f64::consts::FRAC_PI_2)),
        "width_m": r4((o.size[1] + 0.015).min(0.09)),
        "approach": "top_down",
    })
}
fn r4(x: f64) -> f64 {
    (x * 1e4).round() / 1e4
}

/// 물체 하나 → objects.json 항목(저장된 필드 + 계산 필드)
pub fn object_json(m: &Memory, o: &Object, t: f64) -> Value {
    let mut v = serde_json::to_value(o).unwrap();
    let habits = o.habits();
    v["display_name"] = json!(o.display_name());
    v["confidence"] = json!(((o.conf_now(t, &m.p) * 1000.0).round() / 1000.0) as f64);
    v["grasp"] = grasp(o);
    v["grasp_candidates"] = if o.grasps3.is_empty() { json!(grasps(o)) } else { json!(o.grasps3.iter().map(grasp3_json).collect::<Vec<_>>()) };
    v["outline"] = json!(o.shape.iter().map(|p| [r4(p[0]), r4(p[1])]).collect::<Vec<_>>());
    v["habits"] = json!(habits.iter().take(5).map(|h| json!({"x": r4(h.x), "y": r4(h.y), "share": (h.share * 100.0).round() / 100.0, "visits": h.visits, "last": h.last})).collect::<Vec<_>>());
    v["view_pose"] = json!(m.view_pose(o, o.pos));
    v["emb_file"] = json!(format!("emb/O{}.bin", o.id));
    v["crop_file"] = json!(format!("crops/O{}.jpg", o.id));
    v
}

pub fn objects_json(m: &Memory, t: f64) -> Value {
    json!({
        "schema": SCHEMA,
        "version": VERSION,
        "frame": FRAME_NOTE,
        "time": "unix seconds (UTC)",
        "fields": {
            "pos": "footprint centre [x, y, z] (z = desk + height/2)",
            "yaw": "long-axis angle from +x, (-pi/2, pi/2]",
            "size": "[long side, short side, height] m",
            "grasp": "top-down grasp: centre, closing_axis (unit xy, = short axis), closing_yaw, width_m (suggested jaw opening)",
            "state": "seen | occluded (location kept, something covers it) | moved (looked at the place, not there) | held (in the gripper)",
            "confidence": "0..1 now (decays with half-life since last_seen, never below 0.05 for confirmed objects)",
            "habits": "places the object stayed, share of dwell time",
            "view_pose": "arm pose to look at the object: joints_rad (5), ticks (5 joints + gripper open), source seen_from | ik"
        },
        "updated": t,
        "emb_model": EMB_MODEL,
        "next_id": m.next_id,
        "objects": m.objects.iter().filter(|o| o.confirmed).map(|o| object_json(m, o, t)).collect::<Vec<_>>(),
    })
}

fn fmt_time(t: f64) -> String {
    // 한국 시각(UTC+9), 외부 시간 라이브러리 없이
    let s = t as i64 + 9 * 3600;
    let (days, rem) = (s.div_euclid(86400), s.rem_euclid(86400));
    let (y, mo, d) = civil(days);
    format!("{y:04}-{mo:02}-{d:02} {:02}:{:02}:{:02} KST", rem / 3600, rem % 3600 / 60, rem % 60)
}
fn civil(z: i64) -> (i64, u32, u32) {
    let z = z + 719468;
    let era = z.div_euclid(146097);
    let doe = z.rem_euclid(146097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (yoe + era * 400 + if m <= 2 { 1 } else { 0 }, m, d)
}

fn state_ko(st: State) -> &'static str {
    match st {
        State::Seen => "보임",
        State::Occluded => "가려짐?",
        State::Moved => "옮겨짐",
        State::Held => "쥠",
    }
}

/// 물체 한 줄 요약(LLM 토큰 절약): 번호 | 이름 | x,y,z cm | yaw° | 크기 mm | 잡기폭 mm | 상태 | 확신도 | 마지막 본 시각 | 자주 있던 곳
pub fn line(m: &Memory, o: &Object, t: f64) -> String {
    let g = grasp(o);
    let hs = o.habits();
    let hab = hs
        .iter()
        .find(|h| ((h.x - o.pos[0]).powi(2) + (h.y - o.pos[1]).powi(2)).sqrt() > 0.04 && h.share >= 0.1)
        .map(|h| format!("{:.0},{:.0} {:.0}%", h.x * 100.0, h.y * 100.0, h.share * 100.0))
        .unwrap_or_default();
    format!(
        "| O{} | {} | {:.1},{:.1},{:.1} | {:.0} | {:.0}×{:.0}×{:.0} | {:.0}@{:.0}{} | {} | {:.2} | {} | {} |",
        o.id,
        o.display_name(),
        o.pos[0] * 100.0,
        o.pos[1] * 100.0,
        o.pos[2] * 100.0,
        o.yaw.to_degrees(),
        o.size[0] * 1000.0,
        o.size[1] * 1000.0,
        o.size[2] * 1000.0,
        g["width_m"].as_f64().unwrap_or(0.0) * 1000.0,
        g["closing_yaw"].as_f64().unwrap_or(0.0).to_degrees(),
        match g["contacts"].as_array() {
            Some(c) if c.len() == 2 => format!(
                " 접촉 ({:.1},{:.1})·({:.1},{:.1}) z{:.1}",
                c[0][0].as_f64().unwrap_or(0.0) * 100.0, c[0][1].as_f64().unwrap_or(0.0) * 100.0,
                c[1][0].as_f64().unwrap_or(0.0) * 100.0, c[1][1].as_f64().unwrap_or(0.0) * 100.0, c[0][2].as_f64().unwrap_or(0.0) * 100.0
            ),
            _ => String::new(),
        },
        state_ko(o.state),
        o.conf_now(t, &m.p),
        &fmt_time(o.last_seen)[5..16],
        hab
    )
}

/// 사람·LLM 용 desk.md: 머리 몇 줄 + 물체당 한 줄(확신도 큰 순). 상세(잡기 축 · 확인 자세 · 이력)는 objects.json, /api/object/<id>
pub fn desk_md(m: &Memory, t: f64) -> String {
    let mut s = String::new();
    s += &format!("# 책상 물체 기억 {}
", fmt_time(t));
    s += "로봇 베이스 기준(x 앞, y 왼쪽, z 위), 책상 z=-1.5 cm. yaw = 긴 축이 +x 에서 돈 각. 잡기 = 외곽선에서 구한 1 위(위에서, 닫는 각은 +x 기준). 확신도는 반감기 3 일. 상세: objects.json · /api/object/<id>

";
    s += "| id | 이름 | x,y,z cm | yaw° | 크기 mm | 잡기: 개도mm@닫는각° 접촉점 cm(위에서) | 상태 | 확신도 | 마지막 | 자주 있던 곳 |
|---|---|---|---|---|---|---|---|---|---|
";
    let mut objs: Vec<&Object> = m.objects.iter().filter(|o| o.confirmed).collect();
    objs.sort_by(|a, b| b.conf_now(t, &m.p).total_cmp(&a.conf_now(t, &m.p)));
    for o in objs {
        s += &line(m, o, t);
        s += "\n";
    }
    s
}

/// 토큰 예산 요약: desk.md 와 같은 줄을 확신도 큰 순으로 budget 토큰(글자 수 / 2.5 로 어림)까지
pub fn brief(m: &Memory, t: f64, budget: usize) -> String {
    let full = desk_md(m, t);
    let mut out = String::new();
    let mut lines = full.lines();
    let mut n = 0;
    for l in lines.by_ref() {
        let cost = (l.chars().count() as f64 / 2.5).ceil() as usize + 1;
        if n + cost > budget && l.starts_with("| O") {
            out += "…(생략: 확신도 낮은 물체)\n";
            break;
        }
        n += cost;
        out += l;
        out += "\n";
    }
    out
}

/// 바뀐 것이 있으면 기억 폴더에 쓴다. 사건은 history.jsonl 에 덧붙임. 쓴 파일 수
pub fn save(m: &mut Memory, dir: &Path, t: f64) -> std::io::Result<usize> {
    if !m.dirty && m.events.is_empty() {
        return Ok(0);
    }
    std::fs::create_dir_all(dir.join("emb"))?;
    std::fs::create_dir_all(dir.join("crops"))?;
    let mut n = 0;
    if !m.events.is_empty() {
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("history.jsonl"))?;
        let mut b = Vec::new();
        for e in m.events.drain(..) {
            serde_json::to_writer(&mut b, &e)?;
            b.push(b'\n');
        }
        f.write_all(&b)?;
        n += 1;
    }
    if m.dirty {
        for o in m.objects.iter().filter(|o| o.confirmed) {
            let mut b = Vec::with_capacity((1 + o.exemplars.len()) * crate::DIM * 4);
            for v in std::iter::once(&o.emb).chain(o.exemplars.iter()) {
                b.extend(v.iter().flat_map(|x| x.to_le_bytes()));
            }
            let p = dir.join(format!("emb/O{}.bin", o.id));
            if std::fs::read(&p).ok().as_deref() != Some(&b[..]) {
                write_atomic(&p, &b)?;
                n += 1;
            }
            if !o.dino.is_empty() {
                let bd: Vec<u8> = o.dino.iter().flat_map(|x| x.to_le_bytes()).collect();
                let pd = dir.join(format!("emb/O{}_dino.bin", o.id));
                if std::fs::read(&pd).ok().as_deref() != Some(&bd[..]) {
                    write_atomic(&pd, &bd)?;
                }
            }
        }
        let j = serde_json::to_vec_pretty(&objects_json(m, t))?;
        write_atomic(&dir.join("objects.json"), &j)?;
        write_atomic(&dir.join("desk.md"), desk_md(m, t).as_bytes())?;
        n += 2;
        m.dirty = false;
    }
    Ok(n)
}

/// 기억 폴더를 읽어 이어 간다(없으면 빈 기억)
pub fn load(m: &mut Memory, dir: &Path) -> Result<usize, String> {
    let p = dir.join("objects.json");
    let Ok(b) = std::fs::read(&p) else { return Ok(0) };
    let v: Value = serde_json::from_slice(&b).map_err(|e| format!("{}: {e}", p.display()))?;
    // 옛 이름(skillarm-memory/objects)으로 쓴 기억도 같은 형식
    if (v["schema"] != SCHEMA && v["schema"] != "skillarm-memory/objects") || v["version"].as_u64() != Some(VERSION as u64) {
        return Err(format!("{}: schema/version 이 다름", p.display()));
    }
    m.objects.clear();
    for o in v["objects"].as_array().cloned().unwrap_or_default() {
        let mut o: Object = serde_json::from_value(o).map_err(|e| format!("{}: {e}", p.display()))?;
        // 꺼졌다 켜지는 동안 쥔 것이 어디 놓였는지 모름: 옮겨짐으로
        if o.state == crate::State::Held {
            o.state = crate::State::Moved;
        }
        let same_model = v["emb_model"].as_str() == Some(EMB_MODEL);
        if !same_model {
            // 다른 모델의 벡터: 버림(물체는 그대로, 벡터는 다음에 볼 때 비동기로)
        } else if let Ok(b) = std::fs::read(dir.join(format!("emb/O{}.bin", o.id))) {
            let f: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let mut it = f.chunks(crate::DIM).map(|c| c.to_vec());
            o.emb = it.next().unwrap_or_default();
            o.exemplars = it.collect();
        }
        if !same_model {
        } else if let Ok(b) = std::fs::read(dir.join(format!("emb/O{}_dino.bin", o.id))) {
            o.dino = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        }
        m.objects.push(o);
    }
    m.next_id = v["next_id"].as_u64().unwrap_or(1) as u32;
    m.next_id = m.next_id.max(m.objects.iter().map(|o| o.id + 1).max().unwrap_or(1));
    m.dirty = false;
    Ok(m.objects.len())
}
