//! 관절 프로그램: JSON 의 키프레임 · 50 Hz 배열을 읽어 명령 줄로 펴고, 빠르기를 확인하고, 목표 · 실행 옵션을 읽는다.
use super::*;

/// 키프레임 구간 하나: 라벨, 시작 · 끝 시각(실행 시작부터 s), 끝에서 닿을 관절값
#[derive(Clone)]
pub(super) struct Seg {
    pub(super) label: String,
    pub(super) t0: f64,
    pub(super) t1: f64,
    pub(super) q: [f64; 6],
}

#[derive(Clone)]
pub(super) struct Prog {
    pub(super) cmds: Vec<[f64; 6]>,
    pub(super) segs: Vec<Seg>,
    pub(super) speed: Value,
}

#[derive(Clone, Default)]
pub(super) struct Goal {
    pub(super) target: Option<usize>,
    pub(super) lift: Option<f64>,
    pub(super) place: Option<[f64; 2]>,
    pub(super) place_yaw: Option<f64>,
    /// 놓은 뒤 바라는 기울기(°, 처음 자세의 위 축에서): 0 = 그대로 눕힘 · 세움, 90 = 누운 긴 물체를 세움(`place_tilt_deg`)
    pub(super) place_tilt: f64,
    pub(super) tol: f64,
    /// 에이전트가 정한 쥘 자리(`goal.grasp`): 고침 힌트 · 키프레임 표가 물체 가운데가 아니라 이 자리를 기준으로 잰다
    pub(super) grasp: Option<Decl>,
    /// 물을 부을 그릇(`goal.pour_into`)과 끝에 그 속에 있어야 할 몫(`pour_min`, 기본 0.8)
    pub(super) pour_into: Option<usize>,
    pub(super) pour_min: f64,
}

/// 정한 쥘 자리(세계 m): 이름, 집게 기준점, 닫는 축(고정 → 움직이는 턱), 접근 축
#[derive(Clone)]
pub(super) struct Decl {
    pub(super) id: String,
    pub(super) tip: V3,
    pub(super) u: V3,
    pub(super) approach: Option<V3>,
    /// 쥘 자리 폭(m): 닫은 뒤 쥠 확인이 턱 틈과 견준다
    pub(super) width: Option<f64>,
}

#[derive(Clone, Default)]
pub(super) struct RunOpt {
    pub(super) level: u8,
    /// 촘촘한 기록: 시작 · 끝(s), 간격(명령 수)
    pub(super) trace: Option<(f64, f64, usize)>,
    /// 접촉이 생기면 멈춤: 종류("object" · "desk" · "self" · "any" · 물체 번호)와 법선 힘 문턱
    pub(super) until: Option<(Vec<String>, f64)>,
    /// 첫 실패 뒤에도 끝까지 돌림(`"full": true`, 세션 상태를 바꾸는 실행). 기본은 첫 실패에서 멈춤
    pub(super) full: bool,
}

/// 명령마다 받는 필드(cmd · units 는 모두). 모르는 필드는 오류: 오타가 조용히 무시되지 않게
pub(super) const RUN_F: &[&str] = &["keys", "q50", "labels", "rel", "interp", "goal", "level", "trace", "until", "full", "from", "commit", "variants", "sweep", "detail", "export"];
const LIVE_F: &[&str] = &["goal", "level", "trace", "until", "duration", "speed", "joint_duration", "joint_delay", "profile", "hold_s"];
const STATE_F: &[&str] = &["contacts", "objects", "fk"];
const CAM_F: &[&str] = &["cam", "eye_mm", "at_mm", "fov_deg", "depth", "name"];
pub(super) const CMDS: &[(&str, &[&[&str]])] = &[
    ("info", &[]),
    ("state", &[STATE_F]),
    ("run", &[RUN_F]),
    ("traj", &[RUN_F]),
    ("solve", &[&["program", "goal", "free", "max_deg"]]),
    ("robust", &[&["program"]]),
    ("draft", &[&["target", "place_mm", "lift_mm", "place_yaw_deg", "place_tilt_deg", "place_z_mm", "place_tol_mm", "grasp", "tilt_deg", "pour_into", "pour_min"]]),
    ("move", &[LIVE_F, &["q", "dq"]]),
    ("grip", &[LIVE_F, &["to"]]),
    ("wait", &[LIVE_F, &["s"]]),
    ("moveto", &[LIVE_F, &["xyz_mm", "approach", "dry"]]),
    ("shape", &[&["id", "mem"]]),
    ("grasps", &[&["id", "mem", "n", "tilt_deg"]]),
    ("probe", &[&["from_mm", "dir", "to_mm"]]),
    ("reach", &[&["xyz_mm", "close_dir", "tilt_deg"]]),
    ("fk", &[&["q"]]),
    ("look", &[CAM_F]),
    ("replay", &[CAM_F, &["at_s", "every_s", "stream", "cols", "scale"]]),
    ("sheet", &[&["images", "out", "cols", "scale"]]),
    ("reset", &[STATE_F]),
    ("undo", &[STATE_F, &["n"]]),
    ("mark", &[&["name"]]),
    ("restore", &[STATE_F, &["name"]]),
    ("export", &[&["path", "run", "from"]]),
    ("config", &[&["vmax", "amax"]]),
    ("quit", &[]),
];

pub(super) fn fields_of(c: &str) -> Option<Vec<&'static str>> {
    CMDS.iter().find(|x| x.0 == c).map(|x| x.1.iter().flat_map(|f| f.iter().copied()).collect())
}

/// 객체의 필드가 모두 아는 것인가(cmd · units 는 늘 받음)
pub(super) fn known(v: &Value, what: &str, ok: &[&str]) -> Result<(), String> {
    let Some(m) = v.as_object() else { return Err(format!("{what}: expected a JSON object")) };
    for k in m.keys() {
        if k != "cmd" && k != "units" && !ok.contains(&k.as_str()) {
            return Err(format!("{what}: unknown field {k:?}; fields: {}", ok.join(" ")));
        }
    }
    Ok(())
}

pub(super) fn joint_index(n: &str) -> Option<usize> {
    SHORT.iter().position(|s| *s == n).or_else(|| kin::JOINTS.iter().position(|s| *s == n))
}

/// 관절값 읽기: 배열 6 칸(null = base 그대로) 또는 {이름: 값}. rel 이면 base 에 더함
pub(super) fn joints(v: &Value, base: &[f64; 6], rel: bool, deg: bool) -> Result<[f64; 6], String> {
    let conv = |x: f64| if deg { x.to_radians() } else { x };
    let mut q = *base;
    let mut set = |k: usize, x: f64| q[k] = if rel { base[k] + conv(x) } else { conv(x) };
    match v {
        Value::Array(a) => {
            if a.len() != 6 {
                return Err(format!("joints: exactly 6 values [pan, lift, elbow, wflex, wroll, grip] (null keeps the previous value), got {}; or an object {{\"pan\": 10}} for some joints", a.len()));
            }
            for (k, x) in a.iter().enumerate() {
                match x {
                    Value::Null => {}
                    _ => set(k, x.as_f64().ok_or(format!("joints: {} = {x} is not a number", SHORT[k]))?),
                }
            }
        }
        Value::Object(m) => {
            for (n, x) in m {
                let k = joint_index(n).ok_or(format!("joints: unknown joint {n:?}; names {SHORT:?}"))?;
                set(k, x.as_f64().ok_or(format!("joints: {n} = {x} is not a number"))?);
            }
        }
        _ => return Err("joints: an array of 6 values or an object {joint: value}".into()),
    }
    Ok(q)
}

/// 키프레임 보간: minjerk(키마다 멈춤) · spline(C2, 끝 속도 0) · pchip(넘침 없음) · hermite(이웃 기울기, 키의 v 우선) · linear
#[allow(clippy::type_complexity)]
fn curve(kind: &str, ts: &[f64], ys: &[[f64; 6]], vs: &[Option<[Option<f64>; 6]>]) -> Result<Box<dyn Fn(f64) -> [f64; 6] + Send + Sync>, String> {
    let n = ts.len();
    let h: Vec<f64> = (0..n - 1).map(|i| ts[i + 1] - ts[i]).collect();
    let mut m = vec![[0.0f64; 6]; n];
    for j in 0..6 {
        let d: Vec<f64> = (0..n - 1).map(|i| (ys[i + 1][j] - ys[i][j]) / h[i]).collect();
        match kind {
            "spline" if n > 2 => {
                // 끝 기울기 0 으로 묶은 3 차 스플라인: 안쪽 기울기의 삼중 대각 방정식(토마스 풀이)
                let k = n - 2;
                let (mut aa, mut bb, mut cc, mut rr) = (vec![0.0; k], vec![0.0; k], vec![0.0; k], vec![0.0; k]);
                for i in 1..n - 1 {
                    let r = i - 1;
                    aa[r] = h[i];
                    bb[r] = 2.0 * (h[i - 1] + h[i]);
                    cc[r] = h[i - 1];
                    rr[r] = 3.0 * (h[i] * d[i - 1] + h[i - 1] * d[i]);
                }
                for r in 1..k {
                    let w = aa[r] / bb[r - 1];
                    bb[r] -= w * cc[r - 1];
                    rr[r] -= w * rr[r - 1];
                }
                let mut x = vec![0.0; k];
                x[k - 1] = rr[k - 1] / bb[k - 1];
                for r in (0..k - 1).rev() {
                    x[r] = (rr[r] - cc[r] * x[r + 1]) / bb[r];
                }
                for i in 1..n - 1 {
                    m[i][j] = x[i - 1];
                }
            }
            "spline" | "pchip" => {
                for i in 1..n - 1 {
                    if d[i - 1] * d[i] > 0.0 {
                        let (w1, w2) = (2.0 * h[i] + h[i - 1], h[i] + 2.0 * h[i - 1]);
                        m[i][j] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i]);
                    }
                }
            }
            "hermite" => {
                for i in 1..n - 1 {
                    m[i][j] = (ys[i + 1][j] - ys[i - 1][j]) / (ts[i + 1] - ts[i - 1]);
                }
                for i in 0..n {
                    if let Some(Some(v)) = vs[i].map(|v| v[j]) {
                        m[i][j] = v;
                    }
                }
            }
            "linear" | "minjerk" => {}
            _ => return Err(format!("interp {kind}: minjerk · spline · pchip · hermite · linear")),
        }
    }
    let (ts, ys, kind) = (ts.to_vec(), ys.to_vec(), kind.to_string());
    Ok(Box::new(move |t: f64| {
        let i = ts.partition_point(|&x| x <= t).clamp(1, ts.len() - 1) - 1;
        let hh = ts[i + 1] - ts[i];
        let s = ((t - ts[i]) / hh).clamp(0.0, 1.0);
        std::array::from_fn(|j| {
            let (y0, y1) = (ys[i][j], ys[i + 1][j]);
            match kind.as_str() {
                "linear" => y0 + (y1 - y0) * s,
                "minjerk" => y0 + (y1 - y0) * s * s * s * (10.0 - 15.0 * s + 6.0 * s * s),
                _ => {
                    let (s2, s3) = (s * s, s * s * s);
                    (2.0 * s3 - 3.0 * s2 + 1.0) * y0 + (s3 - 2.0 * s2 + s) * hh * m[i][j] + (-2.0 * s3 + 3.0 * s2) * y1 + (s3 - s2) * hh * m[i + 1][j]
                }
            }
        })
    }))
}

/// 50 Hz 목표 열의 관절마다 가장 큰 속도 · 가속, 한계 넘음, 맞추려면 늘릴 시간 배율
pub(super) fn speed_check(from: &[f64; 6], cmds: &[[f64; 6]], vmax: &[f64; 6], amax: &[f64; 6]) -> (Value, f64) {
    let (mut v, mut acc) = ([0.0f64; 6], [0.0f64; 6]);
    let (mut prev, mut pv) = (*from, [0.0; 6]);
    for c in cmds {
        for j in 0..6 {
            let vel = (c[j] - prev[j]) / DT;
            v[j] = v[j].max(vel.abs());
            acc[j] = acc[j].max(((vel - pv[j]) / DT).abs());
            pv[j] = vel;
        }
        prev = *c;
    }
    let k = (0..6).map(|j| (v[j] / vmax[j]).max((acc[j] / amax[j]).sqrt())).fold(0.0, f64::max);
    let over: Vec<&str> = (0..6).filter(|&j| v[j] > vmax[j] * 1.001 || acc[j] > amax[j] * 1.001).map(|j| SHORT[j]).collect();
    (json!({"vmax_deg_s": degs(&v), "amax_deg_s2": acc.map(|x| r1(x.to_degrees()).round()), "over_limit": over, "time_scale_to_fit": r2(k.max(1.0))}), k)
}

/// 프로그램 JSON → 50 Hz 명령과 구간. keys = [{label?, t | dt, q | dq, v?}] (보간 interp, 기본 minjerk), 또는 q50 = 50 Hz 배열 + labels [{t, label}]
pub(super) fn compile(a: &Value, from: &[f64; 6], deg: bool, vmax: &[f64; 6], amax: &[f64; 6]) -> Result<Prog, String> {
    if let Some(Value::Array(rows)) = a.get("q50") {
        let rel = a.get("rel").and_then(Value::as_bool) == Some(true);
        let mut prev = *from;
        let mut cmds = vec![];
        for r in rows {
            let q = joints(r, &prev, rel, deg)?;
            cmds.push(q);
            prev = q;
        }
        if cmds.is_empty() {
            return Err("q50: empty".into());
        }
        let dur = cmds.len() as f64 * DT;
        let mut marks: Vec<(f64, String)> = a.get("labels").and_then(Value::as_array).map(|v| v.iter().filter_map(|x| Some((x.get("t")?.as_f64()?, x.get("label")?.as_str()?.to_string()))).collect()).unwrap_or_default();
        marks.retain(|m| m.0 > 0.0 && m.0 <= dur + 1e-9);
        marks.sort_by(|x, y| x.0.total_cmp(&y.0));
        if marks.last().is_none_or(|m| m.0 < dur - 1e-9) {
            marks.push((dur, "end".into()));
        }
        let mut segs = vec![];
        let mut t0 = 0.0;
        for (t, l) in marks {
            let k = ((t / DT).round() as usize).clamp(1, cmds.len()) - 1;
            segs.push(Seg { label: l, t0, t1: t, q: cmds[k] });
            t0 = t;
        }
        let (speed, k) = speed_check(from, &cmds, vmax, amax);
        // 날 50 Hz 열은 시간을 늘려 줄 수 없다: 한계를 넘으면 받지 않는다(실물 재생 형식이라)
        if k > 1.001 {
            return Err(format!("q50 rows exceed the speed limits ({}; {:.1}x too fast): spread the rows {:.1}x longer, or send keys, which are timed to the limits automatically",
                over_text(&speed), k, k));
        }
        return Ok(Prog { cmds, segs, speed });
    }
    let keys = a.get("keys").and_then(Value::as_array).ok_or("program: keys or q50")?;
    let interp = a.get("interp").and_then(Value::as_str).unwrap_or("minjerk");
    let mut ts = vec![0.0];
    let mut ys = vec![*from];
    let mut vs: Vec<Option<[Option<f64>; 6]>> = vec![Some([Some(0.0); 6])];
    let mut labels = vec![];
    for (i, k) in keys.iter().enumerate() {
        known(k, &format!("keys[{i}]"), &["label", "t", "dt", "q", "dq", "v"])?;
        let last = *ts.last().unwrap();
        let t = match (k.get("t").and_then(Value::as_f64), k.get("dt").and_then(Value::as_f64)) {
            (Some(t), _) => t,
            (None, Some(d)) => last + d,
            _ => return Err(format!("keys[{i}]: t (s from start) or dt (s after previous key)")),
        };
        if t <= last + 1e-9 {
            return Err(format!("keys[{i}]: time must increase ({t} <= {last})"));
        }
        let base = *ys.last().unwrap();
        let q = match (k.get("q"), k.get("dq")) {
            (Some(v), _) => joints(v, &base, false, deg)?,
            (None, Some(v)) => joints(v, &base, true, deg)?,
            _ => base,
        };
        let v = match k.get("v") {
            Some(v) => Some(joints(v, &[f64::NAN; 6], false, deg)?.map(|x| (!x.is_nan()).then_some(x))),
            None => None,
        };
        labels.push(k.get("label").and_then(Value::as_str).map(String::from).unwrap_or_else(|| format!("k{i}")));
        ts.push(t);
        ys.push(q);
        vs.push(v);
    }
    // 라디안을 도 자리에 쓴 실수: 모든 키 q 값이 ±π 안, 0 아닌 값이 있고, 키끼리 4° 도 안 움직이면 거절
    if deg {
        let raw: Vec<Vec<Option<f64>>> = keys.iter().filter_map(|k| k.get("q")?.as_array().map(|a| a.iter().map(Value::as_f64).collect())).collect();
        let vals = raw.iter().flatten().flatten();
        if raw.len() == keys.len() && vals.clone().all(|x| x.abs() <= std::f64::consts::PI) && vals.clone().any(|x| *x != 0.0)
            && (0..6).all(|j| {
                let c: Vec<f64> = raw.iter().filter_map(|r| r.get(j).copied().flatten()).collect();
                c.iter().cloned().fold(f64::NEG_INFINITY, f64::max) - c.iter().cloned().fold(f64::INFINITY, f64::min) < 4.0
            })
        {
            return Err("keys: the q values look like radians; q is in degrees (or send {\"cmd\":\"config\",\"units\":\"rad\"} first)".into());
        }
    }
    if vs.last().unwrap().is_none() {
        *vs.last_mut().unwrap() = Some([Some(0.0); 6]);
    }
    // 속도 · 가속 한계: 넘는 구간만 그 구간 배율만큼 늘린다(늘 켜짐). 이웃 구간이 엮이는 보간(spline 등)은 몇 번 되풀이하고,
    // 그래도 남으면 전체를 한 번 늘린다. 늘린 구간과 늘어난 시간은 speed.retimed 에 적는다
    let ts0 = ts.clone();
    let mut tsc = ts.clone();
    let build = |tsc: &[f64]| -> Result<Vec<[f64; 6]>, String> {
        let f = curve(interp, tsc, &ys, &vs)?;
        let dur = *tsc.last().unwrap();
        let n = (dur / DT).round().max(1.0) as usize;
        Ok((1..=n).map(|i| f((i as f64 * DT).min(dur))).collect())
    };
    let mut cmds = build(&tsc)?;
    for round in 0..5 {
        let (_, k) = speed_check(from, &cmds, vmax, amax);
        if k <= 1.0 {
            break;
        }
        if round == 4 {
            let s = k * 1.02;
            tsc = tsc.iter().map(|t| t * s).collect();
            cmds = build(&tsc)?;
            break;
        }
        // 구간마다 배율: 그 구간 명령만 본다(앞 구간 끝 명령에서 시작)
        let mut d: Vec<f64> = tsc.windows(2).map(|w| w[1] - w[0]).collect();
        for (i, di) in d.iter_mut().enumerate() {
            let a0 = ((tsc[i] / DT).round() as usize).min(cmds.len());
            let a1 = ((tsc[i + 1] / DT).round() as usize).min(cmds.len());
            if a1 <= a0 {
                continue;
            }
            let prev = if a0 == 0 { *from } else { cmds[a0 - 1] };
            let (_, ks) = speed_check(&prev, &cmds[a0..a1], vmax, amax);
            if ks > 1.0 {
                *di *= ks * 1.02;
            }
        }
        let mut acc = 0.0;
        tsc = std::iter::once(0.0).chain(d.iter().map(|x| {
            acc += x;
            acc
        })).collect();
        cmds = build(&tsc)?;
    }
    let (mut speed, _) = speed_check(from, &cmds, vmax, amax);
    let added = tsc.last().unwrap() - ts0.last().unwrap();
    if added > 1e-6 {
        let segs_x: serde_json::Map<String, Value> = (1..ts.len())
            .filter_map(|i| {
                let f = (tsc[i] - tsc[i - 1]) / (ts0[i] - ts0[i - 1]);
                (f > 1.001).then(|| (labels[i - 1].clone(), json!(r2(f))))
            })
            .collect();
        speed["retimed"] = json!({"added_s": r2(added), "stretched": segs_x, "note": "segments too fast for the speed limits were slowed down; key times after them moved by the same amount"});
    }
    let segs = (1..ts.len()).map(|i| Seg { label: labels[i - 1].clone(), t0: tsc[i - 1], t1: tsc[i], q: ys[i] }).collect();
    Ok(Prog { cmds, segs, speed })
}

/// 한계를 넘은 관절 글: "pan 1653°/s > 172°/s, lift …"
pub(super) fn over_text(speed: &Value) -> String {
    let names = speed["over_limit"].as_array().cloned().unwrap_or_default();
    names
        .iter()
        .filter_map(|n| {
            let j = SHORT.iter().position(|s| Some(*s) == n.as_str())?;
            Some(format!("{} {:.0}°/s, {:.0}°/s²", SHORT[j], speed["vmax_deg_s"][j].as_f64().unwrap_or(0.0), speed["amax_deg_s2"][j].as_f64().unwrap_or(0.0)))
        })
        .collect::<Vec<_>>()
        .join(", ")
}

pub(super) fn goal_of(a: &Value) -> Goal {
    let g = a.get("goal").unwrap_or(&Value::Null);
    let num = |k: &str| g.get(k).and_then(Value::as_f64);
    Goal {
        target: g.get("target").and_then(Value::as_u64).map(|x| x as usize),
        lift: num("lift_mm").map(|x| x / 1000.0),
        place: g.get("place_mm").and_then(|x| serde_json::from_value::<[f64; 2]>(x.clone()).ok()).map(|p| p.map(|x| x / 1000.0)),
        place_yaw: num("place_yaw_deg").map(f64::to_radians),
        place_tilt: num("place_tilt_deg").unwrap_or(0.0),
        tol: num("place_tol_mm").unwrap_or(20.0) / 1000.0,
        grasp: g.get("grasp").and_then(|x| {
            let v3 = |k: &str| serde_json::from_value::<[f64; 3]>(x.get(k)?.clone()).ok();
            Some(Decl { id: "given".into(), tip: v3("tip_mm")?.map(|c| c / 1000.0), u: kin::unit(v3("close_dir")?), approach: v3("approach").map(kin::unit), width: x.get("width_mm").and_then(Value::as_f64).map(|w| w / 1000.0) })
        }),
        pour_into: g.get("pour_into").and_then(Value::as_u64).map(|x| x as usize),
        pour_min: num("pour_min").unwrap_or(0.8),
    }
}

pub(super) fn runopt_of(a: &Value) -> RunOpt {
    let tr = a.get("trace").filter(|x| !x.is_null()).map(|t| {
        let n = |k: &str, d: f64| t.get(k).and_then(Value::as_f64).unwrap_or(d);
        (n("from_s", 0.0), n("to_s", 1e9), ((1.0 / n("rate_hz", 50.0)) / DT).round().max(1.0) as usize)
    });
    let until = a.get("until").filter(|x| !x.is_null()).map(|u| {
        let what = match u.get("contact") {
            Some(Value::String(s)) => vec![s.clone()],
            Some(Value::Array(v)) => v.iter().map(|x| x.as_str().map(String::from).unwrap_or_else(|| x.to_string())).collect(),
            Some(Value::Number(n)) => vec![n.to_string()],
            _ => vec!["any".into()],
        };
        (what, u.get("force_n").and_then(Value::as_f64).unwrap_or(0.3))
    });
    let level = a.get("level").and_then(Value::as_u64).unwrap_or(if tr.is_some() { 6 } else { 4 }) as u8;
    RunOpt { level, trace: tr, until, full: a.get("full").and_then(Value::as_bool) == Some(true) }
}
