//! 놓인 자세의 채점: 집기 전 지도 + 동작 기록만으로 말한 놓인 자세를, 놓은 뒤 카메라로 다시 맞춘 자세와 견준다.
//!
//! `--find` 는 기록들에서 한 번 집고 놓은 것을 찾아, 앞뒤 지도에서 자리를 모두 아는 것만 한 줄씩 낸다.
//! `--puts` 는 그 목록을 여러 방법으로 푼다: rigid = 문 순간부터 집게에 굳은 몸으로 옮겨 똑바로 세움(지도가 하는 것), replay = 물리로 되풀이([`crate::seq::stand`]),
//! `--with 이름=파일` = 다른 데서 낸 답([{"put", "id", "r": 9, "t": 3}], 집기 전 지도의 자리 → 놓인 자리, 세계 좌표).
use crate::act::Obj;
use crate::seq::stand::{self, Lab, Row};
use kin::{M3, Robot, V3, add, mm, mtv, mv, norm, sub};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

type Rigid = (M3, V3);
const SAME: Rigid = ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.0; 3]);
/// 문 순간: 집게가 다 문 틱에서 이만큼 안에 든 채 머문 첫 때
const CAUGHT: f64 = 14.0;
/// 문 자리에서 이만큼(틱) 벌어지면 놓은 것
const OPENED: f64 = 30.0;
/// 손끝이 이만큼(m) 오르면 다 집은 것
const LIFTED: f64 = 0.03;
/// 문 순간 물체의 면이 손끝에서 이보다(m) 멀면 그 물체가 아니다: 지도는 1 cm 쯤 틀리고 정책은 몇 cm 밀며 문다
const NEAR: f64 = 0.05;
/// 폭이 방향마다 이만큼 안에서 같으면 둥근 것: 세로축으로 돈 각은 재지 않는다
const ROUND: f64 = 1.25;
/// 놓은 뒤 이만큼(s) 지나 고쳐진 자세만 카메라로 맞춘 것으로 본다
const LATER: f64 = 0.3;

fn inv(a: &Rigid) -> Rigid {
    (std::array::from_fn(|i| std::array::from_fn(|j| a.0[j][i])), mtv(&a.0, a.1).map(|x| -x))
}
fn then(a: &Rigid, b: &Rigid) -> Rigid {
    (mm(&b.0, &a.0), add(mv(&b.0, a.1), b.1))
}
fn at(a: &Rigid, p: V3) -> V3 {
    add(mv(&a.0, p), a.1)
}
fn flat(a: &Rigid) -> Value {
    json!({"r": a.0.as_flattened(), "t": a.1})
}
fn unflat(v: &Value) -> Option<Rigid> {
    let f = |k: &str| v[k].as_array().map(|a| a.iter().filter_map(Value::as_f64).collect::<Vec<_>>());
    let (r, t) = (f("r").filter(|r| r.len() == 9)?, f("t").filter(|t| t.len() == 3)?);
    Some((std::array::from_fn(|i| std::array::from_fn(|j| r[3 * i + j])), [t[0], t[1], t[2]]))
}

/// 저장된 지도 하나: 그 지도를 쌓은 동안의 물체 자리(시각마다)까지
struct Map {
    dir: PathBuf,
    t: f64,
    view: Value,
    snaps: Vec<super::Snap>,
    /// 지도의 시간표(5 mm 넘게 바뀐 때만)와 사건 기록에 적힌 자리를 함께, 시각 차례로: (시각, 번호, 자리, 들린 채인가)
    past: Vec<(f64, u64, V3, bool)>,
}

impl Map {
    fn open(dir: &str) -> Option<Map> {
        let dir = PathBuf::from(dir);
        let view: Value = serde_json::from_slice(&std::fs::read(dir.join("view.json")).ok()?).ok()?;
        let snaps = super::timeline(&dir).ok()?;
        let mut past: Vec<(f64, u64, V3, bool)> = snaps.iter().flat_map(|s| s.1.iter().map(|r| (s.0, r.id as u64, r.p, r.moving))).collect();
        let events = std::fs::read_to_string(dir.join("events.jsonl")).unwrap_or_default();
        for e in events.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()) {
            let p: Option<V3> = serde_json::from_value(e["pos"].clone()).ok();
            // "held" 의 자리는 쥐기 전에 있던 곳이다
            if let (Some(id), Some(p), Some(t), Some(ev)) = (e["id"].as_u64(), p, e["t"].as_f64(), e["ev"].as_str().filter(|e| ["new", "seen", "moved", "pos", "still", "gone"].contains(e))) {
                let up = past.iter().rev().find(|x| x.0 <= t && x.1 == id).is_some_and(|x| x.3);
                past.push((t, id, [p[0], p[1], p[2] + kin::DESK_Z], up && ev == "pos"));
            }
        }
        past.sort_by(|a, b| a.0.total_cmp(&b.0));
        let t = view["wall"].as_f64()? / 1e3;
        // 저장할 때의 자리는 끝까지 자세하다
        for o in view["objects"].as_array().into_iter().flatten() {
            if let (Some(id), Ok(p)) = (o["id"].as_u64(), serde_json::from_value::<V3>(o["pos"].clone())) {
                past.push((t, id, [p[0], p[1], p[2] + kin::DESK_Z], o["state"] == "held"));
            }
        }
        Some(Map { t, dir, view, snaps, past })
    }
    fn obj(&self, id: u64) -> Option<&Value> {
        self.view["objects"].as_array()?.iter().find(|o| o["id"].as_u64() == Some(id))
    }
    /// 물체 틀 → 세계(팔 틀)
    fn pose(&self, id: u64) -> Option<Rigid> {
        let p = &self.obj(id)?["pose"];
        let v3 = |v: &Value| -> Option<V3> { v.as_array()?.iter().filter_map(Value::as_f64).collect::<Vec<_>>().try_into().ok() };
        let r = p["R"].as_array()?.iter().filter_map(v3).collect::<Vec<_>>().try_into().ok()?;
        // 지도의 높이는 책상이 0
        let up: V3 = [0.0, 0.0, kin::DESK_Z];
        Some((r, sub(add(v3(&p["p"])?, up), mv(&r, up))))
    }
    /// 시각 t 까지 마지막으로 적힌 자리와, 그때 들려 있었나
    fn place(&self, id: u64, t: f64) -> Option<(V3, bool)> {
        self.past.iter().rev().find(|x| x.0 <= t && x.1 == id).map(|x| (x.2, x.3))
    }
    /// 이 시각들을 지켜본 지도인가
    fn saw(&self, a: f64, b: f64) -> bool {
        self.snaps.first().is_some_and(|s| s.0 < a) && self.t > b
    }
}

/// 어느 때 물체들이 있던 곳: 지도 폴더이거나 `pam-arm move` 가 남긴 것
struct State {
    dir: PathBuf,
    t: f64,
}

/// `pam-arm move` 가 계획할 때 본 물체들(state.json 과 그 PLY). 한 번에 여럿을 옮긴 것은 첫 번째만 지도의 것이다
fn moved_state(dir: &Path) -> Option<State> {
    let name = dir.file_name()?.to_str()?.strip_prefix("move_")?;
    dir.join("state.json").exists().then_some(())?;
    Some(State { dir: dir.into(), t: name.split('_').next()?.parse::<f64>().ok()? / 1e3 })
}

/// 물체들(세계 = 팔 틀)
fn objs(dir: &Path) -> Result<Vec<Obj>, String> {
    let Ok(text) = std::fs::read(dir.join("state.json")) else { return crate::act::load(dir, kin::DESK_Z) };
    let v: Value = serde_json::from_slice(&text).map_err(|e| e.to_string())?;
    let mut out = vec![];
    for o in v["objects"].as_array().into_iter().flatten() {
        let Some(tris) = o["mesh"].as_str().and_then(|m| std::fs::read(dir.join(m)).ok()).and_then(|b| crate::drive::geom::read_ply_mesh(&b, 0.0).ok()).filter(|t| t.len() > 3) else { continue };
        out.push(shaped(o["id"].as_u64().unwrap_or(0), o["name"].as_str().unwrap_or(""), tris));
    }
    Ok(out)
}

/// 면에서 물체의 상자와 둘레
fn shaped(id: u64, name: &str, tris: Vec<[V3; 3]>) -> Obj {
    let p: Vec<V3> = tris.iter().flatten().copied().collect();
    let side = |k: usize| p.iter().fold((f64::MAX, f64::MIN), |a, p| (a.0.min(p[k]), a.1.max(p[k])));
    let (x, y, z) = (side(0), side(1), side(2));
    let c = [0.5 * (x.0 + x.1), 0.5 * (y.0 + y.1)];
    let (a, b) = (x.1 - x.0, y.1 - y.0);
    Obj { id, name: name.into(), state: "seen".into(), c, len: a.max(b), wid: a.min(b), top: z.1, bottom: kin::DESK_Z.max(z.0), n_pts: p.len(), from_mesh: true, outline: p.iter().map(|q| [q[0] - c[0], q[1] - c[1]]).collect(), tris, ..Default::default() }
}

/// 기록 하나
struct Trace {
    path: PathBuf,
    unix: f64,
    rows: Vec<Row>,
}

fn read(p: &Path) -> Option<Trace> {
    let text = std::fs::read_to_string(p).ok()?;
    let unix = serde_json::from_str::<Value>(text.lines().next()?).ok()?["unix"].as_f64()?;
    let (_, rows) = stand::rows(&[text])?;
    (rows.len() > 2).then(|| Trace { path: p.into(), unix, rows })
}

/// 문 채로 끝난 기록인가: 조이는 목표보다 벌어져 서 있다
fn full(r: &Row) -> bool {
    r.read[5] - r.cmd[5] as f64 > crate::held::SHUT_EMPTY
}

/// 한 번 집어서 놓기까지의 기록들: [집은 동작의 처음, 놓은 동작]
struct Carry {
    from: usize,
    to: usize,
    /// 놓은 때(Unix s)
    open: f64,
}

/// 기록들에서 집고 놓은 것
fn carries(tr: &[Trace]) -> Vec<Carry> {
    let mut out = vec![];
    let mut held: Option<(usize, f64)> = None;
    for (i, t) in tr.iter().enumerate() {
        if let Some((from, jaw)) = held {
            if let Some(r) = t.rows.iter().find(|r| r.read[5] > jaw + OPENED) {
                out.push(Carry { from, to: i, open: t.unix + r.t });
                held = None;
            } else if !full(t.rows.last().unwrap()) {
                held = None;
            }
        }
        let l = t.rows.last().unwrap();
        // 닫으며 문 것
        if held.is_none() && full(l) && t.rows[0].read[5] > l.read[5] + OPENED {
            held = Some((i, l.read[5]));
        }
    }
    out
}

fn robot() -> Result<Robot, String> {
    let mut r = kin::load(&crate::calib::real_xml())?;
    r.apply_calib(&crate::calib::default_path())?;
    Ok(r.in_model())
}

/// 이어 붙인 줄들에서 문 순간과, 다 든 순간(그 뒤부터 나르기)
fn bite(robot: &Robot, rows: &[Row], pick: usize) -> Option<(usize, usize)> {
    let tcp = |r: &Row| robot.tcp(&crate::source::model_q(robot, &r.read)).p;
    let jaw = rows.get(pick.checked_sub(1)?)?.read[5];
    let k = rows[..pick].iter().rposition(|r| r.read[5] > jaw + CAUGHT)? + 1;
    let z = tcp(&rows[k.min(pick - 1)])[2];
    let up = rows.iter().skip(k).position(|r| tcp(r)[2] > z + LIFTED)? + k;
    Some((k.min(pick - 1), up.max(pick)))
}

/// 위에서 본 폭이 어느 쪽이나 비슷한가
fn round(o: &Obj) -> bool {
    let w: Vec<f64> = (0..12).map(|k| { let (s, c) = (k as f64 * 0.2618).sin_cos(); let p = o.outline.iter().map(|p| p[0] * c + p[1] * s); p.clone().fold(f64::MIN, f64::max) - p.fold(f64::MAX, f64::min) }).collect();
    let (a, b) = (w.iter().fold(f64::MAX, |a, b| a.min(*b)), w.iter().fold(0.0f64, |a, b| a.max(*b)));
    a > 0.0 && b / a < ROUND
}

fn texts(v: &Value) -> Vec<String> {
    v.as_array().into_iter().flatten().filter_map(|p| std::fs::read_to_string(p.as_str()?).ok()).collect()
}

fn mid(o: &Obj) -> V3 {
    [o.c[0], o.c[1], 0.5 * (o.top + o.bottom)]
}

/// 두 자리의 메시가 같은 것을 옮긴 것이면(꼭짓점마다 짝) 그 변환
fn same_mesh(a: &Obj, b: &Obj) -> Option<Rigid> {
    let (p, q): (Vec<V3>, Vec<V3>) = (a.tris.iter().flatten().copied().collect(), b.tris.iter().flatten().copied().collect());
    if p.len() != q.len() || p.is_empty() {
        return None;
    }
    let g = rigid_fit(&p, &q);
    p.iter().zip(&q).all(|(x, y)| norm(sub(at(&g, *x), *y)) < 5e-4).then_some(g)
}

/// 세 점씩의 틀에서 바로: 멀리 떨어진 꼭짓점 셋으로 푼 변환
fn rigid_fit(p: &[V3], q: &[V3]) -> Rigid {
    let far = |f: &dyn Fn(&V3) -> f64| (0..p.len()).max_by(|a, b| f(&p[*a]).total_cmp(&f(&p[*b]))).unwrap();
    let a = 0;
    let b = far(&|x| norm(sub(*x, p[a])));
    let c = far(&|x| norm(kin::cross(sub(*x, p[a]), sub(p[b], p[a]))));
    let frame = |s: &[V3]| -> M3 {
        let u = kin::scale(sub(s[b], s[a]), 1.0 / norm(sub(s[b], s[a])).max(1e-9));
        let w = kin::cross(u, sub(s[c], s[a]));
        let w = kin::scale(w, 1.0 / norm(w).max(1e-9));
        let v = kin::cross(w, u);
        std::array::from_fn(|i| [u[i], v[i], w[i]])
    };
    let (f, g) = (frame(p), frame(q));
    let r = mm(&g, &inv(&(f, [0.0; 3])).0);
    (r, sub(q[a], mv(&r, p[a])))
}

fn find(v: &[String]) -> Result<(), String> {
    let robot = robot()?;
    let mut maps: Vec<Map> = v[1..].par_iter().filter_map(|d| Map::open(d)).collect();
    maps.sort_by(|a, b| a.t.total_cmp(&b.t));
    maps.dedup_by(|a, b| a.t == b.t);
    let mut states: Vec<State> = maps.iter().map(|m| State { dir: m.dir.clone(), t: m.t }).chain(v[1..].iter().filter_map(|d| moved_state(Path::new(d)))).collect();
    states.sort_by(|a, b| a.t.total_cmp(&b.t));
    let first = |s: &State| -> bool {
        // 한 번에 여럿을 옮긴 move 의 둘째부터는 옮긴 쪽이 아는 자리다
        let pid = |d: &Path| d.file_name().and_then(|n| n.to_str()?.strip_prefix("move_")?.split('_').nth(1).map(String::from));
        pid(&s.dir).is_none_or(|p| states.iter().find(|x| pid(&x.dir).as_ref() == Some(&p)).is_some_and(|x| x.dir == s.dir))
    };
    let (Some(a), Some(b)) = (states.first().map(|m| m.t), maps.last().map(|m| m.t)) else { return Err("no saved map".into()) };
    let mut files: Vec<PathBuf> = std::fs::read_dir(&v[0]).map_err(|e| format!("{}: {e}", v[0]))?.flatten().map(|e| e.path()).collect();
    files.retain(|p| p.file_stem().and_then(|s| s.to_str()?.parse::<f64>().ok()).is_some_and(|t| t / 1e3 > a - 60.0 && t / 1e3 < b));
    files.sort();
    let mut tr: Vec<Trace> = files.par_iter().filter_map(|p| read(p)).collect();
    tr.sort_by(|a, b| a.unix.total_cmp(&b.unix));
    let all = carries(&tr);
    let rows: Vec<Result<Value, String>> = (0..all.len()).into_par_iter().map(|i| known(&robot, &maps, &states, &first, &tr, &all, i)).collect();
    let mut why: std::collections::BTreeMap<&str, usize> = Default::default();
    let mut got: std::collections::BTreeMap<String, usize> = Default::default();
    for (c, r) in all.iter().zip(&rows) {
        match r {
            Ok(l) => {
                *got.entry(format!("{} ({})", l["name"].as_str().unwrap_or(""), l["knows"].as_str().unwrap_or(""))).or_default() += 1;
                println!("{l}");
            }
            Err(e) => {
                eprintln!("{} {e}", tr[c.from].path.file_stem().unwrap_or_default().to_string_lossy());
                *why.entry(e).or_default() += 1;
            }
        }
    }
    eprintln!("{} carries. Places before and after known: {got:?}. Not used: {why:?}", all.len());
    Ok(())
}

/// i 번째 옮김의 앞뒤 자리
fn known(robot: &Robot, maps: &[Map], states: &[State], first: &(dyn Fn(&State) -> bool + Sync), tr: &[Trace], all: &[Carry], i: usize) -> Result<Value, String> {
    let c = &all[i];
    let t0 = tr[c.from].unix;
    let prev = i.checked_sub(1).map_or(f64::MIN, |k| all[k].open);
    let next = all.get(i + 1).map_or(f64::MAX, |x| tr[x.from].unix);
    let part = &tr[c.from..=c.to];
    let texts: Vec<String> = part.iter().filter_map(|t| std::fs::read_to_string(&t.path).ok()).collect();
    let (_, rows) = stand::rows(&texts).ok_or("the record is broken")?;
    let (k, up) = bite(robot, &rows, part[0].rows.len()).ok_or("it was not lifted")?;
    let tip = robot.tcp(&crate::source::model_q(robot, &rows[k].read)).p;
    let watch = maps.iter().find(|m| m.saw(t0, c.open)).ok_or("no map was running")?;
    // 지도가 들었다고 한 것
    let id = watch.past.iter().filter(|x| x.0 > t0 && x.0 < c.open + 1.0).find(|x| x.3).map(|x| x.1).ok_or("the map did not take it as held")?;
    let was = watch.place(id, t0 + 0.5).filter(|r| !r.1).ok_or("the map does not say where it was")?.0;
    let end = (next + 0.5).min(watch.t);
    let mut after = watch.past.iter().filter(|x| x.1 == id && x.0 > c.open && x.0 <= end && !x.3);
    let put = after.next().map(|x| (x.0, x.2)).ok_or("lost: the object is not on the map after it")?;
    let last = after.next_back().map_or(put.1, |x| x.2);
    if watch.snaps.iter().rev().find(|s| s.0 <= end).is_some_and(|s| s.1.iter().all(|r| r.id as u64 != id)) {
        return Err("lost: the object is not on the map after it".into());
    }
    // 시간표는 5 mm 안의 바뀜을 적지 않는다: 바뀜이 없으면 카메라가 확인했는지 여기서는 모른다
    let fixed = watch.past.iter().any(|x| x.1 == id && x.0 > put.0 + LATER && x.0 < next && norm(sub(x.2, put.1)) > 1.5e-3);
    // 앞의 모양: 집기 바로 전 지도. 없으면 같은 지도의 다른 때 모양을 그 자리로(둥근 것만: 돌았는지 모른다)
    let near = states.iter().rev().filter(|s| s.t < t0 + 0.5 && s.t > prev && first(s)).find_map(|s| {
        let o = objs(&s.dir).ok()?.into_iter().find(|o| o.id == id && !o.tris.is_empty())?;
        // 같은 때 돌던 시뮬의 폴더도 섞여 있다
        ((o.c[0] - was[0]).hypot(o.c[1] - was[1]) < 0.03).then_some((s, o))
    });
    let (s, o, shift) = match near {
        Some((s, o)) => (s, o, None),
        None => {
            let s = states.iter().filter(|s| s.dir == watch.dir || s.t > watch.snaps[0].0 && s.t < watch.t).filter(|s| watch.place(id, s.t + 0.1).is_some_and(|r| !r.1)).min_by(|a, b| (a.t - t0).abs().total_cmp(&(b.t - t0).abs())).ok_or("no shape of it was saved")?;
            let o = objs(&s.dir)?.into_iter().find(|o| o.id == id && !o.tris.is_empty()).ok_or("no shape of it was saved")?;
            if !round(&o) {
                return Err("it was moved before, and which way it faced was not saved".into());
            }
            // 지도에 적힌 자리는 모양의 가운데와 조금 다르다: 그 모양이 저장된 때 적힌 자리에서 옮긴다
            let then = watch.place(id, s.t + 0.1).filter(|r| !r.1).ok_or("no shape of it was saved")?.0;
            (s, o, Some(sub(was, then)))
        }
    };
    let o = shift.map_or(o.clone(), |d| slide(&o, d));
    let d = o.tris.iter().flatten().map(|p| norm(sub(*p, tip))).fold(f64::MAX, f64::min);
    if d > NEAR {
        return Err("the held object was not at the jaws on the map".into());
    }
    // 뒤: 자세를 아는 지도가 있으면 그것, 같은 메시가 옮겨져 있으면 그것, 아니면 자리만
    let after = maps.iter().find(|m| m.t > put.0 + LATER && m.t < next);
    let by_pose = || -> Option<(Rigid, PathBuf)> {
        let (m, b) = (after?, maps.iter().find(|m| m.dir == s.dir).filter(|_| shift.is_none())?);
        if m.obj(id)?["pose"]["t"].as_f64()? < put.0 + LATER {
            return None;
        }
        let g = then(&inv(&b.pose(id)?), &m.pose(id)?);
        let new = objs(&m.dir).ok()?.into_iter().find(|x| x.id == id)?;
        // 처음부터 다시 쌓은 몸은 자세가 처음 값으로 돌아간다
        (norm(sub(mid(&new), at(&g, mid(&o)))) < 0.015).then_some((g, m.dir.clone()))
    };
    let by_mesh = || -> Option<(Rigid, PathBuf)> {
        let s = states.iter().rfind(|s| s.t > put.0 + LATER && s.t < next + 0.5 && first(s))?;
        Some((same_mesh(&o, &objs(&s.dir).ok()?.into_iter().find(|x| x.id == id)?)?, s.dir.clone()))
    };
    let (truth, knows, by) = match by_pose().or_else(by_mesh) {
        Some((g, d)) => (g, "pose", d),
        None if fixed => ((SAME.0, sub(last, was)), "place", watch.dir.clone()),
        None => return Err("the camera did not settle it again, or by less than the 5 mm the map writes down".into()),
    };
    // 집은 동작 = 물체가 다 들릴 때까지의 요청들
    let mut len = 0;
    let split = (part.iter().position(|t| { len += t.rows.len(); len >= up }).unwrap_or(0) + 1).min(part.len() - 1).max(1);
    let paths = |t: &[Trace]| t.iter().map(|t| t.path.to_string_lossy().into_owned()).collect::<Vec<_>>();
    let mut l = json!({"put": part[0].path.file_stem().unwrap_or_default().to_string_lossy(), "map": s.dir, "shift": shift, "after": by, "id": id, "name": o.name, "round": round(&o), "knows": knows,
        "pick": paths(&part[..split]), "carry": paths(&part[split..]), "t0": t0, "open": c.open, "jaw_off_mm": (d * 1e3).round(),
        "map_jump_mm": (norm([put.1[0] - last[0], put.1[1] - last[1], 0.0]) * 1e4).round() / 10.0, "map_jump_z_mm": ((put.1[2] - last[2]) * 1e4).round() / 10.0});
    l["truth"] = flat(&truth);
    Ok(l)
}

fn slide(o: &Obj, d: V3) -> Obj {
    let mut o = o.moved([o.c[0] + d[0], o.c[1] + d[1]], 0.0);
    // 모두 책상 위에 서 있다: 높이는 그대로
    o.bottom = o.bottom.max(kin::DESK_Z);
    o
}

/// 지도가 하는 것: 문 순간부터 놓을 때까지 집게에 굳은 몸으로, 놓으면 똑바로 세워 처음 높이로
fn rigid(robot: &Robot, o: &Obj, rows: &[Row], pick: usize) -> Option<Rigid> {
    let (k, _) = bite(robot, rows, pick)?;
    let jaw = rows[pick - 1].read[5];
    let end = rows.iter().skip(pick).position(|r| r.read[5] > jaw + OPENED).map_or(rows.len() - 1, |i| i + pick);
    let hand = |i: usize| { let h = robot.tcp(&crate::source::model_q(robot, &rows[i].read)); (h.r, h.p) };
    let g = then(&inv(&hand(k)), &hand(end));
    let foot = [o.c[0], o.c[1], o.bottom];
    let up = kin::col(&g.0, 2);
    let axis = kin::cross(up, [0.0, 0.0, 1.0]);
    let l = norm(axis);
    let right = if l < 1e-6 { SAME.0 } else { kin::axis_angle(kin::scale(axis, 1.0 / l), up[2].clamp(-1.0, 1.0).acos()) };
    let r = mm(&right, &g.0);
    let mut to = at(&g, foot);
    to[2] = o.bottom;
    Some((r, sub(to, mv(&r, foot))))
}

/// 답과 카메라의 차이: 가로 · 높이(mm), 기운 각의 차이 · 돌림의 차이(도)
fn miss(o: &Obj, round: bool, place: bool, said: &Rigid, truth: &Rigid) -> Value {
    let mid = mid(o);
    let d = sub(at(said, mid), at(truth, mid));
    let (a, b) = (kin::col(&said.0, 2), kin::col(&truth.0, 2));
    let d1 = |x: f64| (x * 10.0).round() / 10.0;
    // 카메라 자세에서 답으로 도는 것의 세로축 몫
    let r = mm(&said.0, &inv(truth).0);
    let turn = (r[1][0] - r[0][1]).atan2(r[0][0] + r[1][1]).to_degrees();
    json!({"xy_mm": d1(d[0].hypot(d[1]) * 1e3), "z_mm": d1(d[2] * 1e3), "lean_deg": if place { Value::Null } else { json!(d1(kin::dot(a, b).clamp(-1.0, 1.0).acos().to_degrees())) }, "turn_deg": if round || place { Value::Null } else { json!(d1(turn)) }})
}

fn score(v: &[String]) -> Result<(), String> {
    let robot = robot()?;
    let xml = crate::calib::real_xml();
    let list: Vec<Value> = std::fs::read_to_string(&v[0]).map_err(|e| format!("{}: {e}", v[0]))?.lines().filter_map(|l| serde_json::from_str(l).ok()).collect();
    let mut other: Vec<(String, Vec<Value>)> = vec![];
    for w in v.windows(2).filter(|w| w[0] == "--with") {
        let (name, file) = w[1].split_once('=').ok_or("--with <name>=<json>")?;
        let text = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
        // 배열이든 한 줄에 하나든
        let all: Vec<Value> = serde_json::from_str(&text).unwrap_or_else(|_| text.lines().filter_map(|l| serde_json::from_str(l).ok()).collect());
        other.push((name.into(), all));
    }
    let mut out = vec![];
    let mut skipped = 0;
    for p in &list {
        let Some(truth) = unflat(&p["truth"]) else { continue };
        let objs = objs(Path::new(p["map"].as_str().unwrap_or("")))?;
        let id = p["id"].as_u64().unwrap_or(u64::MAX);
        let shift: Option<V3> = serde_json::from_value(p["shift"].clone()).ok();
        let objs: Vec<Obj> = objs.into_iter().map(|o| match shift { Some(d) if o.id == id => slide(&o, d), _ => o }).filter(|o| shift.is_none() || o.id == id).collect();
        let Some(o) = objs.iter().find(|o| o.id == id) else { continue };
        let (pick, mut all) = (texts(&p["pick"]), texts(&p["pick"]));
        all.extend(texts(&p["carry"]));
        let (Some((start, a)), Some((_, rows))) = (stand::rows(&pick), stand::rows(&all)) else { skipped += 1; continue };
        let n = stand::rows(&pick[..1]).map_or(0, |r| r.1.len());
        let (round, place) = (p["round"] == true, p["knows"] == "place");
        let mut l = json!({"put": p["put"], "id": id, "name": o.name, "knows": p["knows"], "map_jump_mm": p["map_jump_mm"]});
        let still = at(&truth, [o.c[0], o.c[1], o.bottom]);
        l["went_mm"] = json!((norm(sub(still, [o.c[0], o.c[1], o.bottom])) * 1e3).round());
        if let Some(g) = rigid(&robot, o, &rows, n) {
            l["rigid"] = miss(o, round, place, &g, &truth);
        }
        let t = std::time::Instant::now();
        let hand = Lab::new(&robot, &xml, &objs, id, &start).and_then(|lab| lab.replay(&pick));
        let ms = t.elapsed().as_millis();
        l["replay"] = match hand.as_ref().and_then(|h| Some((h, h.ride(&rows[a.len()..])?))) {
            Some((h, g)) => {
                let mut m = miss(o, round, place, &g, &truth);
                m["how"] = h.how();
                m
            }
            None => Value::Null,
        };
        l["ms"] = json!(ms);
        for (name, all) in &other {
            l[name] = all.iter().find(|x| x["put"] == p["put"] && x["id"].as_u64() == Some(id)).and_then(unflat).map_or(Value::Null, |g| miss(o, round, place, &g, &truth));
        }
        let say = |k: &str| l[k]["xy_mm"].as_f64().map_or(format!("{k}      -"), |x| format!("{k} {x:5.1} {:+5.1} {:4.1}° {:>6}", l[k]["z_mm"].as_f64().unwrap_or(0.0), l[k]["lean_deg"].as_f64().unwrap_or(0.0), l[k]["turn_deg"].as_f64().map_or("-".into(), |t| format!("{t:+.0}°"))));
        println!("{} O{id} {:<11} {:3} mm | {} | {ms} ms {}", l["put"].as_str().unwrap_or(""), o.name, l["went_mm"], ["rigid", "replay"].into_iter().chain(other.iter().map(|x| x.0.as_str())).map(say).collect::<Vec<_>>().join(" | "), l["replay"]["how"]);
        out.push(l);
    }
    let mut names: Vec<String> = out.iter().filter_map(|l| l["name"].as_str().map(String::from)).collect();
    names.sort();
    names.dedup();
    names.push(String::new());
    for name in &names {
        let of: Vec<&Value> = out.iter().filter(|l| name.is_empty() || l["name"] == **name).collect();
        for k in ["rigid", "replay"].into_iter().chain(other.iter().map(|x| x.0.as_str())) {
            let col = |f: &str| { let mut x: Vec<f64> = of.iter().filter_map(|l| l[k][f].as_f64().map(f64::abs)).collect(); x.sort_by(f64::total_cmp); x };
            let q = |x: &[f64], q: f64| if x.is_empty() { "-".into() } else { format!("{:.1}", x[((x.len() - 1) as f64 * q).round() as usize]) };
            let (xy, z, lean, turn) = (col("xy_mm"), col("z_mm"), col("lean_deg"), col("turn_deg"));
            println!("{:<12} {k:<8} {:2}/{} | xy {} (90 % {}) mm | z {} mm | lean {}° | turn {}° ({})", if name.is_empty() { "all" } else { name }, xy.len(), of.len(), q(&xy, 0.5), q(&xy, 0.9), q(&z, 0.5), q(&lean, 0.5), q(&turn, 0.5), turn.len());
        }
    }
    // 자리만 아는 판은 기울기 · 돌림이 없고, 답이 없는 판은 가운데값에서 빠진다: 그 수를 늘 함께
    println!("{} put-downs in the list, {} with the whole pose, {} with the place only, {skipped} unreadable; no answer: {}", list.len(), out.iter().filter(|l| l["knows"] == "pose").count(), out.iter().filter(|l| l["knows"] == "place").count(),
        ["rigid", "replay"].into_iter().chain(other.iter().map(|x| x.0.as_str())).map(|k| format!("{k} {}", out.iter().filter(|l| l[k]["xy_mm"].is_null()).count())).collect::<Vec<_>>().join(", "));
    if let Some(f) = v.windows(2).find(|w| w[0] == "--json").map(|w| &w[1]) {
        std::fs::write(f, serde_json::to_string_pretty(&out).unwrap()).map_err(|e| format!("{f}: {e}"))?;
    }
    Ok(())
}

/// `carried` 의 인자가 이 채점이면 하고, 아니면 None
pub(super) fn run(v: &[String]) -> Option<Result<(), String>> {
    match v.first()?.as_str() {
        "--find" if v.len() > 2 => Some(find(&v[1..])),
        "--puts" if v.len() > 1 => Some(score(&v[1..])),
        _ => None,
    }
}
