//! 프로그램을 물리로 돌리고 보고(판정 · 사건 · 키 표 · 고침 힌트)를 짓는다.
use super::*;

/// 실행 결과: 보고, 끝 상태, 돌린 명령 수, 한 줄 판정, 표 한 줄
pub(super) struct Out {
    pub(super) report: Value,
    pub(super) end: Snap,
    pub(super) done: usize,
    pub(super) ok: bool,
    pub(super) row: Value,
    /// 재웠는데 팔 · 움직인 물체가 다가온 물체: 깨워서 다시 돌려야 함
    pub(super) wake: Vec<usize>,
}

struct Fail {
    pub(super) t: f64,
    seg: usize,
    pub(super) why: String,
    /// 고칠 집게 끝 이동(세계 m): 자코비안 힌트용
    pub(super) fix: Option<V3>,
}

/// 쓰는 쪽(보기 · 생중계): 명령마다 (세계, 명령 번호)
type Hook<'a> = &'a mut dyn FnMut(&Rig, usize);

/// 프로그램 하나를 물리로 돌리며 사건 · 키프레임 · 물체 결과를 잰다(한 스레드, 그리기 없음)
#[allow(clippy::too_many_arguments)]
pub(super) fn simulate(rig: &mut Rig, robot: &Robot, start: &Snap, rest: &[(V3, M3)], p: &Prog, goal: &Goal, o: &RunOpt, park: &[usize], hook: Option<Hook>) -> Out {
    let wall = Instant::now();
    let info = rig.info;
    let mut hook = hook;
    rig.load(start);
    rig.park(park);
    // 재운 물체 상자: 팔 · 움직인 물체가 30 mm 안으로 오면 깨워 다시 돌린다(Out.wake)
    let pboxes: Vec<(usize, (V3, V3))> = park.iter().map(|&i| (i, rig.obj_box(i))).collect();
    let mut wake: Vec<usize> = vec![];
    let n_obj = info.obj_body.len();
    let tg = goal.target.filter(|&i| i < n_obj);
    let start_pose: Vec<(V3, M3)> = (0..n_obj).map(|i| rig.obj_pose(i)).collect();
    let mut events: Vec<(f64, usize, Value)> = vec![];
    let mut fails: Vec<Fail> = vec![];
    // 접촉 쌍: (시작 시각, 마지막 명령, 최대 법선 힘, 최대 파고듦, 종류, 시작 구간)
    let mut active: BTreeMap<(usize, usize), (f64, usize, f64, f64, &'static str, usize, V3)> = BTreeMap::new();
    // 시작 때 이미 닿아 있던 쌍(쉬는 자세의 집게 – 책상 등)은 떨어졌다 다시 닿기 전까지 실패로 치지 않는다
    let mut pre: Vec<(usize, usize)> = rig.contacts().iter().map(|c| (c.a.min(c.b), c.a.max(c.b))).collect();
    let mut failed_pair: Vec<(usize, usize)> = vec![];
    let mut sat = [0usize; 6];
    // 포화 구간: (시작 시각, 시작 구간, 그동안 가장 큰 뒤처짐 rad). 위치 서보 kp 가 커서 움직일 때마다 잠깐 포화하므로 뒤처짐이 LAG 넘는 구간만 사건
    let mut sat_run: [Option<(f64, usize, f64)>; 6] = [None; 6];
    let mut prev_sat = [0usize; 6];
    let mut sat_failed = [false; 6];
    // 서보 과부하: 관절마다 힘 한계의 OVERLOAD_FRAC 이상이 이어진 시간(s)
    let mut over_s = [0.0f64; 6];
    let mut over_failed = [false; 6];
    // 집게 실행기: 닿음 전(None) · 조임(닿은 각, 시작 시각, None) · 쥐고 있기(…, Some(쥐기 시작한 각)). 프로그램 명령이 쥔 각보다 열리면 놓음
    let mut grip_phase: Option<(f64, f64, Option<f64>)> = None;
    let mut grip_hist: std::collections::VecDeque<f64> = Default::default();
    // 닫기 시작한 때의 집게 각(여는 명령이 오면 지운다)
    let mut close_from: Option<f64> = None;
    let mut grip_checked = false;
    let prog_grip = |k: usize| p.cmds[k.min(p.cmds.len() - 1)][5];
    let mut held = false;
    let mut ever_held: Option<f64> = None;
    let mut grasp_rel: Option<V3> = None;
    let mut grip_at_grasp = 0.0;
    let mut released: Option<f64> = None;
    let mut first_target_touch = false;
    // 쥠 바뀜 후보(이어진 명령 수, 처음 시각) · 쥔 채 공중인가 · 그 바뀜 후보 수
    let mut flip: (usize, Option<f64>) = (0, None);
    let (mut air, mut air_n) = (false, 0usize);
    let mut rest_seen = false;
    let mut still = 0usize;
    let mut last_tp = tg.map(|i| rig.obj_pose(i).0);
    let (mut max_lift, mut max_lift_t) = (0.0f64, 0.0);
    let mut other_max = vec![0.0f64; n_obj];
    let mut knocked = false;
    let mut clipped_seen = [false; 6];
    // 구간마다: 닿은 시각, 책상 · 다른 물체 최소 틈(m, 이름), 막힘(팔 접촉) · 포화
    let ns = p.segs.len();
    let mut reach: Vec<Option<f64>> = vec![None; ns];
    let mut clear_desk = vec![f64::INFINITY; ns];
    let mut clear_obj: Vec<(f64, usize)> = vec![(f64::INFINITY, 0); ns];
    let mut blocked: Vec<Option<String>> = vec![None; ns];
    let mut seg_sat: Vec<[bool; 6]> = vec![[false; 6]; ns];
    let mut rows: Vec<Value> = vec![];
    let mut trace = vec![];
    let ends: Vec<usize> = p.segs.iter().map(|s| ((s.t1 / DT).round() as usize).clamp(1, p.cmds.len()) - 1).collect();
    let mut si = 0usize;
    let mut done = 0usize;
    let mut stopped: Option<Value> = None;
    let mut target = start.target;
    let mut unstable = false;
    let mut phys_s = 0.0;
    // 물: 처음 그릇에 든 수, 붓기 시작(처음 그릇에서 나간 알갱이 2 % 넘음) · 부을 그릇에 첫 알갱이 · 흘림 시작 시각
    let liq_src = info.liq.as_ref().map(|l| l.src);
    let liq_count0 = if info.liq.is_some() { Some(rig.liquid_count()) } else { None };
    let in_of = |c: &(Vec<(usize, usize)>, usize, usize, usize), i: Option<usize>| i.and_then(|i| c.0.iter().find(|x| x.0 == i)).map_or(0, |x| x.1);
    let (mut pour_t, mut in_t, mut spill_t): (Option<f64>, Option<f64>, Option<f64>) = (None, None, None);
    let mut early = false;
    for (k, cmd) in p.cmds.iter().enumerate() {
        let t = (k + 1) as f64 * DT;
        while si + 1 < ns && k > ends[si] {
            si += 1;
        }
        let mut q = *cmd;
        for j in 0..6 {
            let c = q[j].clamp(info.range[j].0, info.range[j].1);
            let (lo, hi) = info.range[j];
            // 0.01° 여유: 도(deg)로 쓴 한계값(−10°)이 MJCF 라디안 한계와 반올림만큼 다른 것
            if (q[j] < lo - 2e-4 || q[j] > hi + 2e-4) && !clipped_seen[j] {
                clipped_seen[j] = true;
                fails.push(Fail { t, seg: si, why: format!("{} commanded {:.1}° beyond its limit [{:.1}, {:.1}]°", SHORT[j], q[j].to_degrees(), info.range[j].0.to_degrees(), info.range[j].1.to_degrees()), fix: None });
            }
            q[j] = c;
        }
        // 프로그램이 낸 집게 명령(쥠 · 놓음 판정은 이것으로: 실행기가 바꾼 명령이 아니라)
        let pq5 = q[5];
        // 집게 실행기(실물 팔도 같은 차례): 닫는 명령이 물체에 막혀 멈추면 그 각에서 SQUEEZE 만큼 더 조이고(SQUEEZE_S),
        // 그 뒤 힘 한계의 HOLD_FRAC 로 쥐고 있는다(명령마다 지금 각 − HOLD_FRAC 힘만큼: 토크 한계를 낮추고 끝까지 닫은 서보와 같다). 프로그램이 쥔 각보다 열면 놓음
        {
            let jm = &info.jaw;
            let qm0 = rig.q();
            let pg = q[5];
            match grip_phase {
                None => {
                    grip_hist.push_back(qm0[5]);
                    if grip_hist.len() > STALL_N {
                        grip_hist.pop_front();
                    }
                    let still = grip_hist.len() == STALL_N && grip_hist.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b)) - grip_hist.iter().fold(f64::INFINITY, |a, &b| a.min(b)) < STALL_MOVE;
                    let was = prog_grip(k.saturating_sub(1));
                    if pg > was + 1e-9 {
                        close_from = None;
                    } else if pg < was - 1e-9 {
                        close_from.get_or_insert(qm0[5]);
                    }
                    if still && pg < qm0[5] - STALL_LAG && close_from.is_some_and(|a| a - qm0[5] > crate::motion::MOVED * std::f64::consts::TAU / 4096.0) {
                        grip_hist.clear();
                        grip_phase = Some((qm0[5], t, None));
                        events.push((t, si, json!({"ev": "gripper_contact", "gap_mm": r1(jm.gap(qm0[5]) * 1000.0)})));
                    }
                }
                Some((ac, t0, None)) => {
                    if pg > ac + 0.05 {
                        grip_phase = None;
                    } else if t - t0 >= SQUEEZE_S {
                        grip_phase = Some((ac, t0, Some(qm0[5])));
                        let gap = jm.gap(qm0[5]);
                        events.push((t, si, json!({"ev": "gripper_hold", "gap_mm": r1(gap * 1000.0)})));
                        // 쥠 확인: 닿은 틈이 쥘 자리 폭과 맞나(실물 팔은 집게 각만 안다)
                        if !grip_checked && tg.is_some() {
                            grip_checked = true;
                            if let Some(w) = goal.grasp.as_ref().and_then(|d| d.width) {
                                if (gap - w).abs() > GRASP_TOL.max(GRASP_TOL_K * w) {
                                    fails.push(Fail { t, seg: si, why: format!("grasp check: the jaws stopped at {:.0} mm but the grasp is {:.0} mm wide (holding something else or the wrong part); open, lift, re-scan and retry", gap * 1000.0, w * 1000.0), fix: None });
                                }
                            }
                        }
                    }
                }
                Some((_, _, Some(h))) => {
                    if pg > qm0[5].max(h) + 0.05 {
                        grip_phase = None;
                    }
                }
            }
            match grip_phase {
                Some((ac, _, None)) => q[5] = q[5].max(jm.angle_for(jm.gap(ac) - SQUEEZE)).max(GRIP_RANGE.0),
                Some((_, _, Some(_))) => q[5] = q[5].max(qm0[5] - HOLD_FRAC * info.frange[5] / info.kp),
                None => {}
            }
            // 빈손 닫힘: 아직 쥔 적 없이 닫는 키가 끝났는데 닿음이 없다(집게가 명령 각까지 닫힘)
            if k == ends[si] && !grip_checked && tg.is_some() && ever_held.is_none() && grip_phase.is_none() && si > 0 && p.segs[si].q[5] < p.segs[si - 1].q[5] - 0.1745 {
                grip_checked = true;
                fails.push(Fail { t, seg: si, why: format!("grasp check: the gripper closed to {:.0} mm without meeting anything (missed the object); open, lift, re-scan and retry", jm.gap(qm0[5]) * 1000.0), fix: None });
            }
        }
        target = q;
        let ts = Instant::now();
        rig.step(&q, &mut sat);
        rig.hold_parked();
        phys_s += ts.elapsed().as_secs_f64();
        done = k + 1;
        if let (Some(l), Some(c0)) = (&info.liq, &liq_count0) {
            if k % 5 == 4 {
                let c = rig.liquid_count();
                let n0 = in_of(c0, liq_src);
                if pour_t.is_none() && in_of(&c, liq_src) + l.n / 50 < n0 {
                    pour_t = Some(t);
                    events.push((t, si, json!({"ev": "pour_start", "left_source": n0 - in_of(&c, liq_src)})));
                }
                if in_t.is_none() && goal.pour_into.is_some() && in_of(&c, goal.pour_into) > in_of(c0, goal.pour_into) {
                    in_t = Some(t);
                    events.push((t, si, json!({"ev": "first_in_target", "into": goal.pour_into})));
                }
                if spill_t.is_none() && c.1 + c.2 > c0.1 + c0.2 {
                    spill_t = Some(t);
                    events.push((t, si, json!({"ev": "spill_start", "on_desk": c.1, "off_desk": c.2})));
                    // 붓기는 한 알갱이도 흘리지 않아야 된다(실물은 책상에 물)
                    if goal.pour_into.is_some() {
                        fails.push(Fail { t, seg: si, why: format!("spilled water ({} on the desk, {} off it)", c.1.saturating_sub(c0.1), c.2.saturating_sub(c0.2)), fix: None });
                    }
                }
            }
        }
        if rig.ps.w.qvel().iter().any(|v| !v.is_finite() || v.abs() > 100.0) {
            unstable = true;
            fails.push(Fail { t, seg: si, why: "physics unstable (velocity blew up)".into(), fix: None });
            break;
        }
        let qm = rig.q();
        // 서보 과부하: 팔 관절은 그 자세에서 중력을 버티는 토크(링크 + 쥔 물체 + 그 속 물, kin::gravity_torque — 위치 서보가 움직이며 잠깐 한계까지 쓰는 힘은 빼고),
        // 집게는 실제 구동기 힘(쥐는 힘)
        let tq = {
            let loads = match tg {
                Some(ti) if held => rig.load_of(ti),
                _ => vec![],
            };
            let g = robot.gravity_torque(&qm, &loads);
            let f = rig.torque();
            [g[0], g[1], g[2], g[3], g[4], f[5]]
        };
        for j in 0..6 {
            over_s[j] = if tq[j].abs() >= OVERLOAD_FRAC * info.frange[j] { over_s[j] + DT } else { 0.0 };
            if over_s[j] > OVERLOAD_S && !over_failed[j] {
                over_failed[j] = true;
                fails.push(Fail { t, seg: si, why: format!("{} overloaded: over {:.0} % of its {:.2} N·m for {OVERLOAD_S:.0} s (the STS3215 protection cuts its torque)", SHORT[j], OVERLOAD_FRAC * 100.0, info.frange[j]), fix: None });
            }
        }
        // 포화 구간(집게 포함: 쥐고 있을 때는 실행기가 힘을 낮춘다)
        for j in 0..6 {
            let now = sat[j] > prev_sat[j];
            let lag = (q[j] - qm[j]).abs();
            if now && lag > LAG {
                seg_sat[si][j] = true;
            }
            match (now, &mut sat_run[j]) {
                (true, None) => sat_run[j] = Some((t, si, lag)),
                (true, Some(r)) => {
                    r.2 = r.2.max(lag);
                    // 힘 한계에서 뒤처진 채 1 s 넘게: 무엇에 막혔거나 너무 무겁다(실물 서보는 과부하로 멈춘다)
                    if !sat_failed[j] && r.2 > LAG && lag > LAG && t - r.0 > SAT_FAIL_S {
                        sat_failed[j] = true;
                        fails.push(Fail { t, seg: si, why: format!("{} held at its torque limit for over {SAT_FAIL_S:.0} s, {:.0}° behind its command (blocked or overloaded)", SHORT[j], lag.to_degrees()), fix: None });
                    }
                }
                (false, Some((t0, s0, l))) => {
                    if *l > LAG {
                        events.push((*t0, *s0, json!({"ev": "saturated", "joint": SHORT[j], "to": r2(t), "max_lag_deg": d1(*l)})));
                    }
                    sat_run[j] = None;
                }
                _ => {}
            }
        }
        prev_sat = sat;
        // 접촉
        let cs = rig.contacts();
        let mut pad_on = [false; 2];
        let mut tg_desk = false;
        let mut seen: Vec<(usize, usize)> = vec![];
        let mut hit: Option<Value> = None;
        for c in &cs {
            let kd = info.kind(c.a, c.b);
            for k2 in 0..2 {
                if c.a == info.pads[k2] || c.b == info.pads[k2] {
                    let other = if c.a == info.pads[k2] { c.b } else { c.a };
                    if tg.is_some() && info.obj(other) == tg {
                        pad_on[k2] = true;
                    }
                }
            }
            if kd == "object-desk" {
                if tg.is_some() && (info.obj(c.a) == tg || info.obj(c.b) == tg) {
                    tg_desk = true;
                }
                continue;
            }
            if kd == "other" {
                continue;
            }
            let key = (c.a.min(c.b), c.a.max(c.b));
            if seen.contains(&key) {
                if let Some(e) = active.get_mut(&key) {
                    if c.n > e.2 {
                        (e.2, e.6) = (c.n, c.pos);
                    }
                    e.3 = e.3.max(c.depth);
                }
                continue;
            }
            seen.push(key);
            let e = active.entry(key).or_insert((t, k, 0.0, 0.0, kd, si, c.pos));
            e.1 = k;
            if c.n > e.2 {
                (e.2, e.6) = (c.n, c.pos);
            }
            e.3 = e.3.max(c.depth);
            let is_tg = tg.is_some() && (info.obj(c.a) == tg || info.obj(c.b) == tg);
            if kd == "arm-object" && is_tg && !first_target_touch {
                first_target_touch = true;
                events.push((t, si, json!({"ev": "first_contact_target", "link": info.pname[if info.obj(c.a).is_some() { c.b } else { c.a }], "pos_mm": mm3(c.pos), "part": rig.part_of(tg.unwrap(), c.pos)})));
            }
            // 실패가 되는 접촉(쌍마다 한 번)
            let bad = match kd {
                "arm-desk" => {
                    let link = &info.pname[if info.parts[c.a] == Part::Desk { c.b } else { c.a }];
                    let lim = if link.starts_with("moving_jaw") { DESK_N_JAW } else { DESK_N };
                    c.n > lim || c.depth > DESK_DEPTH
                }
                .then(|| format!("{} hit the desk ({:.1} N, {:.1} mm deep)", info.pname[if info.parts[c.a] == Part::Desk { c.b } else { c.a }], c.n, c.depth * 1000.0)),
                "arm-object" if !is_tg && c.n > 0.1 => Some(format!("{} hit {} ({:.1} N)", info.pname[if info.obj(c.a).is_some() { c.b } else { c.a }], info.pname[if info.obj(c.a).is_some() { c.a } else { c.b }], c.n)),
                "self" if c.n > 0.1 => Some(format!("self-collision {} / {} ({:.1} N)", info.pname[c.a], info.pname[c.b], c.n)),
                _ => None,
            };
            if let Some(why) = bad {
                if !failed_pair.contains(&key) && !pre.contains(&key) {
                    failed_pair.push(key);
                    let fix = (kd == "arm-desk").then_some([0.0, 0.0, c.depth + 0.005]);
                    fails.push(Fail { t, seg: si, why, fix });
                }
            }
            if kd != "object-object" {
                blocked[si].get_or_insert_with(|| match info.obj(c.a).or(info.obj(c.b)) {
                    Some(i) => format!("{} touching {} ({})", info.pname[c.a], info.pname[c.b], rig.part_of(i, c.pos)),
                    None => format!("{} touching {}", info.pname[c.a], info.pname[c.b]),
                });
            }
            if let Some((what, f)) = &o.until {
                let ok = what.iter().any(|w| match w.as_str() {
                    "any" => kd != "object-object",
                    "object" => kd == "arm-object",
                    "desk" => kd == "arm-desk",
                    "self" => kd == "self",
                    s => kd == "arm-object" && s.trim_start_matches('o').parse::<usize>().ok().is_some_and(|i| info.obj(c.a) == Some(i) || info.obj(c.b) == Some(i)),
                });
                if ok && c.n >= *f && hit.is_none() {
                    hit = Some(json!({"t": r2(t), "a": info.pname[c.a], "b": info.pname[c.b], "kind": kd, "normal_n": r2(c.n)}));
                }
            }
        }
        // 끝난 접촉(5 명령 = 0.1 s 넘게 안 보이면)
        let gone: Vec<(usize, usize)> = active.iter().filter(|(_, e)| k > e.1 + 5).map(|(key, _)| *key).collect();
        for key in gone {
            let e = active.remove(&key).unwrap();
            pre.retain(|x| *x != key);
            events.push((e.0, e.5, contact_ev(rig, key, &e, json!(r2((e.1 + 1) as f64 * DT)))));
        }
        // 쥠 · 미끄러짐 · 놓음 · 떨어뜨림
        if let Some(ti) = tg {
            let (tp, tr) = rig.obj_pose(ti);
            let tcp = robot.tcp(&qm);
            let rel = kin::mtv(&tcp.r, kin::sub(tp, tcp.p));
            // 쥠 · 공중 상태는 DEB 명령(0.1 s) 이어져야 바뀐다: 닫는 동안 · 내려놓는 동안의 깜빡임을 사건으로 치지 않는다
            let both = pad_on[0] && pad_on[1];
            if both != held {
                flip.0 += 1;
                flip.1.get_or_insert(t);
            } else {
                flip = (0, None);
            }
            if flip.0 >= DEB {
                let t0 = flip.1.unwrap_or(t);
                flip = (0, None);
                held = both;
                if held {
                    events.push((t0, si, json!({"ev": "grasp_established", "pad_gap_mm": r1(rig.pad_gap() * 1000.0)})));
                    ever_held.get_or_insert(t0);
                    grasp_rel = Some(rel);
                    grip_at_grasp = pq5;
                    (air, air_n) = (false, 0);
                } else if pq5 > grip_at_grasp + 0.05 {
                    released = Some(t0);
                    events.push((t0, si, json!({"ev": "release", "pos_mm": mm3(tp), "height_mm": r1((tp[2] - rest[ti].0[2]) * 1000.0)})));
                } else if !tg_desk {
                    events.push((t0, si, json!({"ev": "drop", "pos_mm": mm3(tp)})));
                    fails.push(Fail { t: t0, seg: si, why: format!("dropped the target at {:.0} mm height", (tp[2] - rest[ti].0[2]) * 1000.0), fix: None });
                } else {
                    events.push((t0, si, json!({"ev": "grip_lost_on_desk", "pos_mm": mm3(tp)})));
                }
            }
            if held {
                // 미끄러짐은 집게를 여는 동안(놓는 중)은 세지 않는다
                if let Some(r0) = grasp_rel.filter(|_| pq5 <= grip_at_grasp + 0.05) {
                    let d = kin::norm(kin::sub(rel, r0));
                    if d > SLIP {
                        events.push((t, si, json!({"ev": "slip", "mm": r1(d * 1000.0)})));
                        grasp_rel = Some(rel);
                    }
                }
                if !tg_desk != air {
                    air_n += 1;
                } else {
                    air_n = 0;
                }
                if air_n >= DEB {
                    (air, air_n) = (!air, 0);
                    events.push((t, si, if air { json!({"ev": "lifted_off"}) } else { json!({"ev": "set_down", "pos_mm": mm3(tp)}) }));
                }
            }
            let lift = tp[2] - rest[ti].0[2];
            if lift > max_lift {
                (max_lift, max_lift_t) = (lift, t);
            }
            // 닫는 구간에서 턱이 물체를 고정 턱 쪽으로 미는 것은 가운데 맞추기(쥘 자리 여유만큼): 밀림으로 치지 않는다
            let closing = si > 0 && p.segs[si].q[5] < p.segs[si - 1].q[5] - 0.1745;
            if ever_held.is_none() && !knocked && !closing && kin::norm(kin::sub(tp, start_pose[ti].0)) > KNOCK {
                knocked = true;
                fails.push(Fail { t, seg: si, why: format!("pushed the target {:.0} mm before grasping it", kin::norm(kin::sub(tp, start_pose[ti].0)) * 1000.0), fix: None });
            }
            // 놓은 뒤 멈춤
            if (released.is_some() || (ever_held.is_some() && !held)) && !rest_seen {
                let v = last_tp.map_or(1.0, |l| kin::norm(kin::sub(tp, l)) / DT);
                still = if v < 0.005 && tg_desk { still + 1 } else { 0 };
                if still >= 10 {
                    rest_seen = true;
                    let tilt = kin::dot(kin::col(&tr, 2), kin::col(&rest[ti].1, 2)).clamp(-1.0, 1.0).acos().to_degrees();
                    events.push((t - 9.0 * DT, si, json!({"ev": "target_at_rest", "pos_mm": mm3(tp), "tilt_deg": r1(tilt)})));
                    if (tilt - goal.place_tilt).abs() > TOPPLE_DEG {
                        events.push((t, si, json!({"ev": "toppled", "tilt_deg": r1(tilt)})));
                    }
                }
            }
            last_tp = Some(tp);
        }
        // 다른 물체 흔들림
        for i in (0..n_obj).filter(|&i| Some(i) != tg) {
            let d = kin::norm(kin::sub(rig.obj_pose(i).0, start_pose[i].0));
            if d > DISTURB && other_max[i] <= DISTURB {
                fails.push(Fail { t, seg: si, why: format!("o{i}:{} moved {:.0} mm", info.names[i], d * 1000.0), fix: None });
            }
            other_max[i] = other_max[i].max(d);
        }
        // 틈: 팔 geom 상자 ↔ 책상 · 다른 물체 상자
        let boxes: Vec<(usize, (V3, V3))> = (0..n_obj).filter(|&i| Some(i) != tg).map(|i| (i, rig.obj_box(i))).collect();
        for (i, pb) in &pboxes {
            for j in (0..n_obj).filter(|&j| rig.parked[j].is_none() && kin::norm(kin::sub(rig.obj_pose(j).0, start_pose[j].0)) > 0.002) {
                if box_dist(&rig.obj_box(j), pb) < 0.03 && !wake.contains(i) {
                    wake.push(*i);
                }
            }
        }
        for (g, bb) in &info.arm_geoms {
            let ab = rig.arm_box(*g, bb);
            for (i, pb) in &pboxes {
                if box_dist(&ab, pb) < 0.03 && !wake.contains(i) {
                    wake.push(*i);
                }
            }
            clear_desk[si] = clear_desk[si].min(ab.0[2] - kin::DESK_Z);
            for (i, ob) in &boxes {
                let d = box_dist(&ab, ob);
                if d < clear_obj[si].0 {
                    clear_obj[si] = (d, *i);
                }
            }
        }
        // 키프레임 닿음: 팔 관절 5 개가 모두 1° 안
        if reach[si].is_none() && (0..5).all(|j| (qm[j] - p.segs[si].q[j]).abs() < 1f64.to_radians()) {
            reach[si] = Some(t - p.segs[si].t0);
        }
        if o.trace.is_some_and(|(a, b, e)| t >= a - 1e-9 && t <= b + 1e-9 && k % e == 0) {
            let tp = tg.map(|i| mm3(rig.obj_pose(i).0));
            let fsum = |pad: usize| cs.iter().filter(|c| c.a == pad || c.b == pad).map(|c| c.n).sum::<f64>();
            trace.push(json!([r2(t), degs(&qm), degs(&rig.qd()), degs(&q), rig.torque().map(r2), r2(fsum(info.pads[0])), r2(fsum(info.pads[1])), tp]));
        }
        if let Some(h) = hook.as_mut() {
            h(rig, k);
        }
        // 키프레임 끝: 표 한 줄 · 빈손으로 닫힘 판정
        if k == ends[si] {
            rows.push(key_row(rig, robot, p, si, &qm, tg, goal, ever_held.is_some(), reach[si], &blocked[si], &seg_sat[si], clear_desk[si], clear_obj[si], &mut fails, t));
        }
        if let Some(h) = hit {
            stopped = Some(h);
            for j in 0..5 {
                target[j] = qm[j];
            }
            break;
        }
        // 첫 실패에서 멈춤: 그 뒤를 더 돌려도 첫 실패는 그대로다(물리 시간 아낌)
        if !o.full && !fails.is_empty() {
            early = true;
            stopped = Some(json!({"t": r2(t), "at": "first failure (\"full\": true runs to the end)"}));
            for j in 0..5 {
                target[j] = qm[j];
            }
            break;
        }
    }
    let t_end = done as f64 * DT;
    // 끝까지 돌았는데 마지막 키에 못 닿음: 막혔거나 너무 빠르다
    if !early && !unstable && stopped.is_none() && done == p.cmds.len() {
        if let Some(s) = p.segs.last() {
            let qm = rig.q();
            if let Some(j) = (0..5).max_by(|&a, &b| (qm[a] - s.q[a]).abs().total_cmp(&(qm[b] - s.q[b]).abs())).filter(|&j| (qm[j] - s.q[j]).abs() > END_ERR) {
                let why = match &blocked[ns - 1] {
                    Some(b) => format!("blocked: {b}"),
                    None if seg_sat[ns - 1].iter().any(|x| *x) => "at its torque limit".into(),
                    None => "still moving".into(),
                };
                fails.push(Fail { t: t_end, seg: ns - 1, why: format!("ended {:.0}° from the last key ({} {:.1}° vs {:.1}°, {why})", (qm[j] - s.q[j]).abs().to_degrees(), SHORT[j], qm[j].to_degrees(), s.q[j].to_degrees()), fix: None });
            }
        }
    }
    for (key, e) in std::mem::take(&mut active) {
        events.push((e.0, e.5, contact_ev(rig, key, &e, json!("end"))));
    }
    for j in 0..6 {
        if let Some((t0, s0, l)) = sat_run[j] {
            if l > LAG {
                events.push((t0, s0, json!({"ev": "saturated", "joint": SHORT[j], "to": "end", "max_lag_deg": d1(l)})));
            }
        }
    }
    // 물체 결과 · 목표 판정
    let last_seg = ns.saturating_sub(1).min(si);
    let mut tj = Value::Null;
    if let Some(ti) = tg {
        let (tp, tr) = rig.obj_pose(ti);
        let (_, l, ..) = rig.obj_frame(ti);
        let tilt = kin::dot(kin::col(&tr, 2), kin::col(&rest[ti].1, 2)).clamp(-1.0, 1.0).acos().to_degrees();
        let yaw = l[1].atan2(l[0]);
        let gm = &info.geo[ti].ms;
        // 놓은 자리 기준: 눕힌 · 세운 그대로면 몸통 가운데 밑면, 기울여 놓는 목표(place_tilt_deg)면 몸통 가운데(밑면이 옆으로 감)
        let tilted_goal = goal.place_tilt.abs() > TOPPLE_DEG;
        let bc = rig.to_world(ti, [gm.c[0], gm.c[1], if tilted_goal { 0.5 * (gm.lo[2] + gm.hi[2]) } else { gm.lo[2] }]);
        let orient_ok = (tilt - goal.place_tilt).abs() <= TOPPLE_DEG;
        let mut j = json!({"id": ti, "name": info.names[ti], "start_mm": mm3(start_pose[ti].0), "max_lift_mm": r1(max_lift * 1000.0), "max_lift_t": r2(max_lift_t),
            "final_mm": mm3(tp), "body_center_final_mm": mm3(bc), "final_yaw_deg": r1(yaw.to_degrees()), "tilt_deg": r1(tilt), "upright": tilt <= TOPPLE_DEG, "orientation_ok": orient_ok, "held_at_end": held,
            "grasped_at": ever_held.map(r2), "released_at": released.map(r2)});
        if ever_held.is_none() && !unstable && !early {
            fails.push(Fail { t: t_end, seg: last_seg, why: "never grasped the target".into(), fix: None });
        }
        if let Some(need) = goal.lift.filter(|_| !early) {
            if ever_held.is_some() && max_lift < need {
                let s = p.segs.iter().position(|s| s.t1 >= max_lift_t - 1e-9).unwrap_or(last_seg);
                fails.push(Fail { t: max_lift_t, seg: s, why: format!("lifted only {:.0} mm (goal {:.0} mm)", max_lift * 1000.0, need * 1000.0), fix: Some([0.0, 0.0, need - max_lift]) });
            }
        }
        // 쓰러짐을 놓은 자리보다 먼저 적는다(쓰러진 물체의 자리 오차는 옮겨서 고칠 것이 아니다)
        let toppled = ever_held.is_some() && !held && !orient_ok && !early;
        if toppled {
            let why = if tilted_goal {
                format!("target toppled (tilt {tilt:.0}°, goal {:.0}°): turn it by the goal tilt about the closing axis before setting it down, then lower it straight", goal.place_tilt)
            } else {
                format!("target toppled (tilt {tilt:.0}°): set it down lower and slower, upright (place pose = grasp pose turned about the vertical)")
            };
            fails.push(Fail { t: released.unwrap_or(t_end), seg: last_seg, why, fix: None });
        }
        if let Some(pl) = goal.place {
            // 놓은 자리 = 몸통 가운데 밑면(손잡이 · 튀어나온 곳이 끌어당긴 경계 상자 가운데가 아니라)
            let e = [pl[0] - bc[0], pl[1] - bc[1]];
            let d = (e[0] * e[0] + e[1] * e[1]).sqrt();
            j["place_err_mm"] = json!(r1(d * 1000.0));
            j["place_err_xy_mm"] = json!([r1(e[0] * 1000.0), r1(e[1] * 1000.0)]);
            if let Some(gy) = goal.place_yaw {
                let dy = (yaw - gy + std::f64::consts::FRAC_PI_2).rem_euclid(std::f64::consts::PI) - std::f64::consts::FRAC_PI_2;
                j["yaw_err_deg"] = json!(r1(dy.to_degrees()));
            }
            let tr = released.unwrap_or(t_end);
            let s = p.segs.iter().position(|s| s.t1 >= tr - 1e-9).unwrap_or(last_seg);
            if early {
            } else if held {
                fails.push(Fail { t: t_end, seg: last_seg, why: "still holding the target at the end (no release)".into(), fix: None });
            } else if ever_held.is_some() && d > goal.tol {
                fails.push(Fail { t: tr, seg: s, why: format!("placed {:.0} mm from the goal (dx {:+.0}, dy {:+.0} mm)", d * 1000.0, e[0] * 1000.0, e[1] * 1000.0), fix: (!toppled).then_some([e[0], e[1], 0.0]) });
            }
        }
        tj = j;
    }
    // 물 결과: 그릇마다 든 수, 흘린 수(책상 · 바닥), 부을 그릇 몫
    let mut liq_j = Value::Null;
    let mut poured: Option<(usize, usize, usize)> = None;
    if let (Some(l), Some(c0)) = (&info.liq, &liq_count0) {
        let c = rig.liquid_count();
        let v: Vec<Value> = c.0.iter().map(|&(i, k)| json!({"id": i, "name": info.names[i], "start": in_of(c0, Some(i)), "end": k})).collect();
        let out0 = c0.1 + c0.2 + c0.3;
        let spilled = (c.1 + c.2 + c.3).saturating_sub(out0);
        liq_j = json!({"particles": l.n, "radius_mm": r1(l.r * 1000.0), "source": l.src, "vessels": v, "spilled": spilled, "on_desk": c.1, "off_desk": c.2, "elsewhere": c.3,
            "pour_start_t": pour_t.map(r2), "first_in_target_t": in_t.map(r2), "spill_start_t": spill_t.map(r2)});
        if let Some(pi) = goal.pour_into {
            let got = in_of(&c, Some(pi)).saturating_sub(in_of(c0, Some(pi)));
            liq_j["poured"] = json!({"into": pi, "count": got, "share": r3(got as f64 / l.n as f64), "goal_share": goal.pour_min});
            poured = Some((pi, got, spilled));
            if (spilled > 0 || (got as f64) < goal.pour_min * l.n as f64) && !early {
                fails.push(Fail { t: t_end, seg: last_seg, why: format!("poured {got} of {} particles into o{pi} ({:.0} %, goal {:.0} %), {spilled} spilled", l.n, 100.0 * got as f64 / l.n as f64, goal.pour_min * 100.0), fix: None });
            }
        }
    }
    let others: Vec<Value> = (0..n_obj).filter(|&i| Some(i) != tg && other_max[i] > 0.001).map(|i| json!({"id": i, "name": info.names[i], "max_mm": r1(other_max[i] * 1000.0)})).collect();
    fails.sort_by(|a, b| a.t.total_cmp(&b.t));
    events.sort_by(|a, b| a.0.total_cmp(&b.0));
    let wall_ms = wall.elapsed().as_secs_f64() * 1000.0;
    let ok = fails.is_empty();
    let lbl = |s: usize| p.segs.get(s).map(|x| x.label.as_str()).unwrap_or("-");
    let verdict = match fails.first() {
        None => {
            let mut v = format!("OK sim={t_end:.2}s wall={wall_ms:.0}ms");
            if let (Some(ti), Some(g)) = (tg, ever_held) {
                let _ = ti;
                v += &format!(" held@{g:.2}s lift={:.0}mm", max_lift * 1000.0);
                if let Some(e) = tj.get("place_err_mm") {
                    v += &format!(" placed {e}mm from goal");
                }
                if tj.get("upright") == Some(&json!(true)) {
                    v += " upright";
                }
            }
            if let Some((pi, got, sp)) = poured {
                v += &format!(" poured {got}/{} into o{pi} spilled {sp}", info.liq.as_ref().map_or(0, |l| l.n));
            }
            v
        }
        Some(f) => format!("FAIL t={:.2}s kf={}: {}  (sim={t_end:.2}s wall={wall_ms:.0}ms)", f.t, lbl(f.seg), f.why),
    };
    // 속도 한계로 늘린 시간도 판정 줄에(키 시각이 보낸 것과 다르다)
    let verdict = match p.speed.get("retimed").and_then(|r| r["added_s"].as_f64()) {
        Some(s) => format!("{verdict} [slowed to the speed limits: +{s:.2}s]"),
        None => verdict,
    };
    let mut rep = json!({"verdict": verdict, "ok": ok, "parked": park, "sim_s": r2(t_end), "wall_ms": r1(wall_ms), "physics_ms": r1(phys_s * 1000.0), "realtime_x": r1(t_end / (wall_ms / 1000.0).max(1e-9))});
    if !liq_j.is_null() {
        rep["liquid"] = liq_j;
    }
    if let Some(f) = fails.first() {
        rep["first_failure"] = json!({"t": r2(f.t), "kf": lbl(f.seg), "why": f.why, "fix_mm": f.fix.map(mm3)});
    }
    if o.level >= 2 {
        if fails.len() > 1 {
            rep["failures"] = json!(fails.iter().take(6).map(|f| format!("t={:.2}s kf={}: {}", f.t, lbl(f.seg), f.why)).collect::<Vec<_>>());
        }
        let cap = 30;
        rep["events"] = json!(events
            .iter()
            .take(cap)
            .map(|(t, s, e)| {
                let mut e = e.clone();
                let m = e.as_object_mut().unwrap();
                let mut o = serde_json::Map::new();
                o.insert("t".into(), json!(r2(*t)));
                o.insert("kf".into(), json!(lbl(*s)));
                o.append(m);
                Value::Object(o)
            })
            .collect::<Vec<_>>());
        if events.len() > cap {
            rep["events_more"] = json!(events.len() - cap);
        }
        if let Some(s) = stopped {
            rep["stopped"] = s;
        }
    }
    if o.level >= 3 {
        rep["keys"] = json!(rows);
        if p.speed["over_limit"].as_array().is_some_and(|v| !v.is_empty()) || p.speed.get("retimed").is_some() {
            rep["speed"] = p.speed.clone();
        }
    }
    if o.level >= 4 {
        if !tj.is_null() {
            rep["target"] = tj;
        }
        rep["others_moved"] = json!(others);
    }
    if o.level >= 5 {
        if let Some(f) = fails.iter().find(|f| f.fix.is_some()) {
            if let Some(s) = p.segs.get(f.seg) {
                rep["hint"] = hint(robot, &s.q, f.fix.unwrap(), &s.label);
            }
        }
    }
    if o.level >= 6 && !trace.is_empty() {
        rep["trace"] = json!({"columns": ["t", "q_deg", "qd_deg_s", "ctrl_deg", "torque_nm", "fixed_pad_n", "moving_pad_n", "target_mm"], "rows": trace});
    }
    let row = json!({"verdict": rep["verdict"], "ok": ok, "grasped_at": ever_held.map(r2), "max_lift_mm": r1(max_lift * 1000.0),
        "place_err_mm": rep.get("target").and_then(|t| t.get("place_err_mm")).cloned(), "others_max_mm": r1(other_max.iter().copied().fold(0.0, f64::max) * 1000.0), "wall_ms": r1(wall_ms)});
    let mut row = row;
    if let Some((_, got, sp)) = poured {
        row["poured"] = json!(got);
        row["spilled"] = json!(sp);
    }
    Out { report: rep, end: rig.snap(target), done, ok, row, wake }
}

/// 접촉 사건 한 줄: 두 geom, 종류, 끝, 가장 센 법선 힘 · 파고듦, 팔 – 물체면 가장 센 곳의 물체 부위
fn contact_ev(rig: &Rig, key: (usize, usize), e: &(f64, usize, f64, f64, &'static str, usize, V3), to: Value) -> Value {
    let info = rig.info;
    let mut j = json!({"ev": "contact", "a": info.pname[key.0], "b": info.pname[key.1], "kind": e.4, "to": to, "max_n": r2(e.2), "depth_mm": r1(e.3 * 1000.0)});
    if e.4 == "arm-object" {
        if let Some(i) = info.obj(key.0).or(info.obj(key.1)) {
            j["part"] = json!(rig.part_of(i, e.6));
        }
    }
    j
}

/// 키프레임 표 한 줄(구간 끝에서): 명령 · 닿은 관절, 닿은 시각, 집게 끝 자세와 대상 물체 틀에서의 자리, 턱 틈 여유, 구간 최소 틈.
/// 집게를 닫는 구간인데 두 턱이 대상에 없으면 실패(빈손 닫힘)를 넣는다
#[allow(clippy::too_many_arguments)]
fn key_row(rig: &Rig, robot: &Robot, p: &Prog, si: usize, qm: &[f64; 6], tg: Option<usize>, goal: &Goal, holding: bool, reach: Option<f64>, blocked: &Option<String>, sat: &[bool; 6], cd: f64, co: (f64, usize), fails: &mut Vec<Fail>, t: f64) -> Value {
    let info = rig.info;
    let s = &p.segs[si];
    let tcp = robot.tcp(qm);
    let ax = kin::col(&tcp.r, 0);
    let err = (0..5).map(|j| (qm[j] - s.q[j]).abs()).fold(0.0, f64::max);
    let reached = match reach {
        Some(r) => json!(r2(r)),
        None => {
            let why = if let Some(b) = blocked {
                format!("not reached (blocked: {b})")
            } else if let Some(j) = (0..5).find(|&j| sat[j]) {
                format!("not reached (saturated {})", SHORT[j])
            } else {
                "not reached (still moving)".into()
            };
            json!(why)
        }
    };
    let cax = rig.close_axis(robot, qm);
    let mut row = json!({"kf": s.label, "t": r2(s.t1), "cmd": degs(&s.q), "got": degs(qm), "err_deg": d1(err), "grip_err_deg": d1(qm[5] - s.q[5]),
        "reach_s": reached, "tip_mm": mm3(tcp.p), "tilt_deg": r1((-ax[2]).clamp(-1.0, 1.0).acos().to_degrees()), "close_dir": cax.map(r3),
        "clear_desk_mm": r1(cd * 1000.0)});
    if co.0.is_finite() {
        row["clear_obj"] = json!([format!("o{}:{}", co.1, info.names[co.1]), r1(co.0 * 1000.0)]);
    }
    // 정한 쥘 자리와 지금 집게 기준점 · 닫는 축의 차이
    if let Some(d) = goal.grasp.as_ref().filter(|_| !holding) {
        let a = d.approach.unwrap_or(ax);
        let lat = kin::unit(kin::cross(a, d.u));
        let e = kin::sub(tcp.p, d.tip);
        let roll = kin::dot(cax, d.u).clamp(-1.0, 1.0).acos().to_degrees();
        row["tip_vs_grasp"] = json!({"grasp": d.id, "along_close_mm": r1(kin::dot(e, d.u) * 1000.0), "lateral_mm": r1(kin::dot(e, lat) * 1000.0),
            "along_approach_mm": r1(kin::dot(e, a) * 1000.0), "dist_mm": r1(kin::norm(e) * 1000.0), "close_dir_err_deg": r1(roll),
            "approach_err_deg": r1(kin::dot(ax, a).clamp(-1.0, 1.0).acos().to_degrees())});
    }
    let pads = rig.pad_parts();
    if pads.iter().any(|x| x.is_some()) {
        row["pads_on"] = json!({"fixed": pads[0], "moving": pads[1]});
    }
    if let Some(ti) = tg {
        let sh = &info.shape[ti];
        let (o, l, w, z, hh) = rig.obj_frame(ti);
        let d = kin::sub(tcp.p, o);
        let (dl, dw, dz) = (kin::dot(d, l), kin::dot(d, w), kin::dot(d, z));
        let gap = rig.pad_gap();
        let g = &info.geo[ti];
        let tip_o = rig.to_obj(ti, tcp.p);
        let bc = rig.to_world(ti, [g.ms.c[0], g.ms.c[1], tip_o[2]]);
        let db = kin::sub(tcp.p, bc);
        row["tip_in_target"] = json!({"along_long_mm": r1(dl * 1000.0), "along_short_mm": r1(dw * 1000.0), "above_top_mm": r1((dz - hh) * 1000.0), "above_center_mm": r1(dz * 1000.0),
            "from_body_center_xy_mm": [r1(db[0] * 1000.0), r1(db[1] * 1000.0)]});
        row["jaw_gap_mm"] = json!(r1(gap * 1000.0));
        row["pads_mm"] = json!([mm3(rig.geom(info.pads[0]).0), mm3(rig.geom(info.pads[1]).0)]);
        // 두 턱 사이 재료 폭(물리 모양, 기준점 높이): 두 패드 가운데를 지나 닫는 축으로 그 가운데에 가장 가까운 덩어리 하나. 틈 − 폭
        let uo = kin::mtv(&rig.obj_tf(ti).0, cax);
        let un = uo[0].hypot(uo[1]).max(1e-9);
        let u2 = [uo[0] / un, uo[1] / un];
        let mid = rig.to_obj(ti, kin::add(tcp.p, kin::scale(cax, gap / 2.0)));
        let zc = tip_o[2].clamp(g.ps.lo[2], g.ps.hi[2]);
        let wz = g.ps.run_at(zc, [mid[0], mid[1]], u2).map_or(sh.wid, |e| e.1 - e.0);
        row["width_between_jaws_mm"] = json!(r1(wz * 1000.0));
        row["gap_minus_width_mm"] = json!(r1((gap - wz) * 1000.0));
        // 빈손 닫힘: 이 구간에서 집게를 10° 넘게, 20° 아래까지 닫았는데 두 턱이 대상에 없음
        // (벌린 채 벌림만 줄이는 것은 닫기가 아님: 실물 집기는 위에서 89° → 69° 로 줄인 뒤 내려간다)
        let prev_g = if si == 0 { None } else { Some(p.segs[si - 1].q[5]) };
        if s.q[5] < 20f64.to_radians() && prev_g.is_some_and(|g| g - s.q[5] > 10f64.to_radians()) {
            let mut on = [false; 2];
            for c in rig.contacts() {
                for k in 0..2 {
                    if (c.a == info.pads[k] && info.obj(c.b) == Some(ti)) || (c.b == info.pads[k] && info.obj(c.a) == Some(ti)) {
                        on[k] = true;
                    }
                }
            }
            if !(on[0] && on[1]) {
                // 고칠 곳: 정한 쥘 자리가 있으면 그 집게 기준점, 없으면 지금 닫는 축으로 몸통 가운데를 가로지르는 쥠
                // (기준점 = 고정 패드 안쪽 면이므로 몸통 가운데가 아니라 고정 쪽 겉면에서 여유만큼 바깥)
                let fix = match &goal.grasp {
                    Some(d) => kin::sub(d.tip, tcp.p),
                    None => {
                        let ps = &g.ps;
                        let hgt = ps.hi[2] - ps.lo[2];
                        let zt = (ps.hi[2] - (0.025f64).min(0.6 * hgt)).max(ps.lo[2] + info.jaw.jaw.below + 0.003);
                        let (s0, s1) = ps.extent_through(zt, g.ms.c, u2).unwrap_or((-sh.wid / 2.0, sh.wid / 2.0));
                        let cl = geom::margin_for(s1 - s0, info.jaw.jaw.max_open).unwrap_or(geom::GRIP_MARGIN / 4.0);
                        let want = [g.ms.c[0] + u2[0] * (s0 - cl), g.ms.c[1] + u2[1] * (s0 - cl), zt];
                        kin::sub(rig.to_world(ti, want), tcp.p)
                    }
                };
                let what = if !on[0] && !on[1] { "jaws closed on air" } else if on[0] { "only the fixed jaw touches the target" } else { "only the moving jaw touches the target" };
                let mut parts = vec![];
                if dz - hh > 0.0 {
                    parts.push((dz - hh, format!("tip {:.0} mm above the object top", (dz - hh) * 1000.0)));
                }
                if wz > info.jaw.jaw.max_open {
                    parts.push((1.0, format!("the target is {:.0} mm wide along the closing axis here, the jaws open {:.0} mm at most", wz * 1000.0, info.jaw.jaw.max_open * 1000.0)));
                }
                if let Some(d) = &goal.grasp {
                    let e = kin::sub(tcp.p, d.tip);
                    parts.push((kin::norm(e), format!("tip {:.0} mm from grasp {} (along close {:+.0}, approach {:+.0} mm)", kin::norm(e) * 1000.0, d.id, kin::dot(e, d.u) * 1000.0, kin::dot(e, d.approach.unwrap_or(ax)) * 1000.0)));
                }
                parts.sort_by(|a, b| b.0.total_cmp(&a.0));
                let detail = parts.first().map(|x| x.1.clone()).unwrap_or_else(|| format!("jaw gap {:.0} mm vs width {:.0} mm", gap * 1000.0, wz * 1000.0));
                let on_txt = match &pads {
                    [Some(f), Some(m)] => format!(" (fixed pad on {f}, moving pad on {m})"),
                    [Some(f), None] => format!(" (fixed pad on {f})"),
                    [None, Some(m)] => format!(" (moving pad on {m})"),
                    _ => String::new(),
                };
                fails.push(Fail { t, seg: si, why: format!("{what}{on_txt}, {detail}"), fix: Some(fix) });
            }
        }
    }
    row
}

/// 고침 힌트: 키프레임 관절값 q 에서 집게 끝을 c(세계 m)만큼 옮길 관절 변화. 최소 제곱(5 관절) · 기울기 유지 · 관절 하나만
pub(super) fn hint(robot: &Robot, q: &[f64; 6], c: V3, label: &str) -> Value {
    let tip = |q: &[f64; 6]| robot.tcp(q).p;
    let ax = |q: &[f64; 6]| kin::col(&robot.tcp(q).r, 0)[2];
    let (p0, a0) = (tip(q), ax(q));
    let mut jp = [[0.0; 5]; 3];
    let mut ja = [0.0; 5];
    for j in 0..5 {
        let mut q2 = *q;
        q2[j] += 1e-5;
        let (p1, a1) = (tip(&q2), ax(&q2));
        for i in 0..3 {
            jp[i][j] = (p1[i] - p0[i]) / 1e-5;
        }
        ja[j] = (a1 - a0) / 1e-5;
    }
    // 최소 노름 풀이: dq = Jᵀ (J Jᵀ + λI)⁻¹ c
    let solve = |rows: &[[f64; 5]], rhs: &[f64]| -> [f64; 5] {
        let n = rows.len();
        let mut a = vec![vec![0.0; n + 1]; n];
        for i in 0..n {
            for k in 0..n {
                a[i][k] = (0..5).map(|j| rows[i][j] * rows[k][j]).sum::<f64>() + if i == k { 1e-6 } else { 0.0 };
            }
            a[i][n] = rhs[i];
        }
        for i in 0..n {
            let piv = (i..n).max_by(|x, y| a[*x][i].abs().total_cmp(&a[*y][i].abs())).unwrap();
            a.swap(i, piv);
            for r in 0..n {
                if r != i {
                    let f = a[r][i] / a[i][i];
                    for cidx in i..=n {
                        a[r][cidx] -= f * a[i][cidx];
                    }
                }
            }
        }
        let y: Vec<f64> = (0..n).map(|i| a[i][n] / a[i][i]).collect();
        std::array::from_fn(|j| (0..n).map(|i| rows[i][j] * y[i]).sum())
    };
    let fmt = |dq: &[f64; 5]| -> String {
        let mut v: Vec<(usize, f64)> = (0..5).map(|j| (j, dq[j].to_degrees())).filter(|x| x.1.abs() >= 0.1).collect();
        v.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
        v.iter().map(|(j, d)| format!("{} {:+.1}°", SHORT[*j], d)).collect::<Vec<_>>().join(", ")
    };
    // 범위 끝을 넘게 하는 관절은 빼고 다시 푼다(남은 관절로)
    let lim = robot.limits;
    let solve_in = |rows: &[[f64; 5]], rhs: &[f64]| -> [f64; 5] {
        let mut use_j = [true; 5];
        let mut dq = [0.0; 5];
        for _ in 0..5 {
            let masked: Vec<[f64; 5]> = rows.iter().map(|r| std::array::from_fn(|j| if use_j[j] { r[j] } else { 0.0 })).collect();
            dq = solve(&masked, rhs);
            let bad: Vec<usize> = (0..5).filter(|&j| use_j[j] && (q[j] + dq[j] < lim[j].0 - 1e-6 || q[j] + dq[j] > lim[j].1 + 1e-6)).collect();
            if bad.is_empty() {
                break;
            }
            bad.iter().for_each(|&j| use_j[j] = false);
        }
        dq
    };
    let ls = solve_in(&jp, &c);
    let keep = solve_in(&[jp[0], jp[1], jp[2], ja.map(|x| x * 0.3)], &[c[0], c[1], c[2], 0.0]);
    let cn = kin::norm(c);
    let mut alone = vec![];
    for j in 0..5 {
        let col = [jp[0][j], jp[1][j], jp[2][j]];
        let n2 = kin::dot(col, col);
        if n2 < 1e-9 {
            continue;
        }
        let s = kin::dot(col, c) / n2;
        let res = kin::norm(kin::sub(c, kin::scale(col, s)));
        let to = q[j] + s;
        if res < 0.5 * cn && to >= lim[j].0 - 1e-6 && to <= lim[j].1 + 1e-6 {
            alone.push((res, format!("{} {:+.1}° alone (misses by {:.0} mm)", SHORT[j], s.to_degrees(), res * 1000.0)));
        }
    }
    alone.sort_by(|a, b| a.0.total_cmp(&b.0));
    json!({"at_kf": label, "move_tip_mm": mm3(c), "least_squares": fmt(&ls), "keep_tilt": fmt(&keep), "single_joint": alone.into_iter().take(2).map(|x| x.1).collect::<Vec<_>>(),
        "jacobian_mm_per_deg": (0..5).map(|j| format!("{}: [{:.1} {:.1} {:.1}]", SHORT[j], jp[0][j] * 1000.0 * 0.017453, jp[1][j] * 1000.0 * 0.017453, jp[2][j] * 1000.0 * 0.017453)).collect::<Vec<_>>()})
}
