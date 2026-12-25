//! 쥘 자리: 쥘 자세 IK, 후보 점수, 물리 세계 없이 내는 후보(move 가 씀)와 집게 모델 캐시.
use super::*;

/// 쥘 자세 IK: 집게 기준점 p(세계 m), 닫는 축 u(고정 → 움직이는 턱). 접근 축은 u 에 수직이고 기울기는 풀이가 정한다(아래로 곧게를 약하게 당김).
/// 씨앗마다 손목 돌림을 먼저 u 에 맞춘 뒤 감쇠 최소제곱. (관절 5 개, 위치 오차 m) — 위치 3 mm · 닫는 축 10° · 접근 축이 u 와 6° 안으로 수직 · 아래쪽 접근만
pub(super) fn ik_pinch(robot: &Robot, c_tcp: V3, p: V3, u: V3, seeds: &[[f64; 5]], tilt: Option<f64>) -> Option<([f64; 5], f64)> {
    // 기울기: 주면 그 기울기로 세게 당기고(5° 안만 받음), 없으면 아래로 곧게를 약하게
    let (cz, wz) = match tilt {
        Some(t) => (t.to_radians().cos(), 0.05),
        None => (1.0, 0.004),
    };
    let f = |q: &[f64; 5]| -> [f64; 6] {
        let t = robot.tcp(&[q[0], q[1], q[2], q[3], q[4], 0.0]);
        let ax = kin::col(&t.r, 0);
        let c = kin::mv(&t.r, c_tcp);
        let ep = kin::sub(p, t.p);
        [ep[0], ep[1], ep[2], 0.05 * kin::dot(ax, u), 0.05 * kin::dot(c, kin::cross(ax, u)), wz * (ax[2] + cz)]
    };
    let lim = robot.limits;
    let mut best: Option<([f64; 5], f64, f64)> = None;
    for s in seeds {
        let mut q = *s;
        // 손목 돌림: 닫는 축이 u 에 가장 맞는 값
        let (mut bd, mut br) = (-2.0, q[4]);
        let mut r = lim[4].0;
        while r <= lim[4].1 {
            let t = robot.tcp(&[q[0], q[1], q[2], q[3], r, 0.0]);
            let d = kin::dot(kin::mv(&t.r, c_tcp), u);
            if d > bd {
                (bd, br) = (d, r);
            }
            r += 0.05;
        }
        q[4] = br;
        for _ in 0..200 {
            let e = f(&q);
            if e.iter().take(5).map(|x| x * x).sum::<f64>() < 1e-10 {
                break;
            }
            let mut jac = [[0.0; 5]; 6];
            for k in 0..5 {
                let mut q2 = q;
                q2[k] += 1e-5;
                let e2 = f(&q2);
                for i in 0..6 {
                    jac[i][k] = (e2[i] - e[i]) / 1e-5;
                }
            }
            // 감쇠 최소제곱. 범위 끝에 닿아 더 밖으로 밀리는 관절은 기둥을 빼고 다시 푼다(나머지 관절이 대신 움직이게)
            let mut free = [true; 5];
            let mut dq = [0.0f64; 5];
            for _ in 0..3 {
                let mut a = [[0.0f64; 6]; 5];
                for r in 0..5 {
                    for c in 0..5 {
                        a[r][c] = if free[r] && free[c] { (0..6).map(|i| jac[i][r] * jac[i][c]).sum::<f64>() } else { 0.0 } + if r == c { 1e-6 } else { 0.0 };
                    }
                    a[r][5] = if free[r] { -(0..6).map(|i| jac[i][r] * e[i]).sum::<f64>() } else { 0.0 };
                }
                for i in 0..5 {
                    let piv = (i..5).max_by(|x, y| a[*x][i].abs().total_cmp(&a[*y][i].abs())).unwrap();
                    a.swap(i, piv);
                    for r in 0..5 {
                        if r != i {
                            let fct = a[r][i] / a[i][i];
                            for c in i..6 {
                                a[r][c] -= fct * a[i][c];
                            }
                        }
                    }
                }
                dq = std::array::from_fn(|i| a[i][5] / a[i][i]);
                let mut again = false;
                for k in 0..5 {
                    if free[k] && ((q[k] <= lim[k].0 + 1e-9 && dq[k] < 0.0) || (q[k] >= lim[k].1 - 1e-9 && dq[k] > 0.0)) {
                        free[k] = false;
                        again = true;
                    }
                }
                if !again {
                    break;
                }
            }
            let m = dq.iter().map(|x| x.abs()).fold(0.0, f64::max);
            if m > 0.2 {
                dq = dq.map(|x| x * 0.2 / m);
            }
            for k in 0..5 {
                q[k] = (q[k] + dq[k]).clamp(lim[k].0, lim[k].1);
            }
        }
        let t = robot.tcp(&[q[0], q[1], q[2], q[3], q[4], 0.0]);
        let ax = kin::col(&t.r, 0);
        let c = kin::mv(&t.r, c_tcp);
        let pe = kin::norm(kin::sub(p, t.p));
        let ok = pe < 0.003 && kin::dot(ax, u).abs() < 0.1 && kin::dot(c, u) > 10f64.to_radians().cos() && ax[2] < -0.1 && tilt.is_none_or(|t| ((-ax[2]).clamp(-1.0, 1.0).acos().to_degrees() - t).abs() < 5.0);
        // 고르기: 덜 기운 해, 같으면 씨앗에서 덜 도는 해
        let cost = ((-ax[2]).clamp(-1.0, 1.0).acos() - tilt.unwrap_or(0.0).to_radians()).abs() + 0.05 * (0..5).map(|k| (q[k] - seeds[0][k]).abs()).sum::<f64>();
        if ok && best.is_none_or(|b| cost < b.2) {
            best = Some((q, pe, cost));
        }
    }
    best.map(|b| (b.0, b.1))
}


/// 잡기 후보와 순위(grasps 의 몸통, 물리 세계 없이): 진짜 모양 sh(변환 r, t), 물리 모양 ph(있으면 그 모양 · 변환), 질량, 집게, 시작 관절(IK 씨앗).
/// 답: (점수 · 후보 JSON · IK 자세와 선언, 못 쓴 쥠 까닭, 쓴 질량, 무게 가운데)
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub(super) fn score_grasps(sh: &Shape, ph: Option<(&Shape, (M3, V3))>, (r, t): (M3, V3), mass: Option<f64>, jm: &JawModel, robot: &Robot, cur5: [f64; 5], want_tilt: Option<f64>) -> (Vec<(f64, Value, Option<([f64; 6], Decl)>)>, Vec<(String, usize)>, f64, V3) {
        let jm = *jm;
        let jaw = jm.jaw;
        let w = |p: V3| kin::add(kin::mv(&r, p), t);
        let wv = |u: [f64; 2]| kin::mv(&r, [u[0], u[1], 0.0]);
        let (cands, why) = sh.candidates(&jaw);
        let mass_used = mass.unwrap_or(0.2);
        let com_w = match &ph {
            Some((ps, (pr, pt))) => kin::add(kin::mv(pr, ps.com), *pt),
            None => w(sh.com),
        };
        // 물리 모양(시뮬에서 턱이 닿는 면)에서 같은 쥠: 되면 그 쥠(물리 틀)과 세계 변환, 안 되면 까닭
        let phys_pinch = |p: &Pinch| -> Option<Result<(Pinch, (M3, V3)), String>> {
            let (ps, (pr, pt)) = ph.as_ref()?;
            let mo = kin::mtv(pr, kin::sub(w([p.m[0], p.m[1], p.z_tip]), *pt));
            let uo = kin::mtv(pr, wv(p.u));
            Some(ps.pinch(p.kind, mo[2], [mo[0], mo[1]], [uo[0], uo[1]], (p.a - 0.0005, p.b + 0.0005), &jaw).map(|q| (q, (*pr, *pt))))
        };
        let scored: Vec<(f64, Value, Option<([f64; 6], Decl)>)> = cands
            .par_iter()
            .map(|p0| {
                // 시뮬에서는 물리 모양의 쥠으로 기준점 · 벌림 · 닿는 점을 정한다(진짜 모양 값은 real_object 에)
                let phys = phys_pinch(p0);
                let phys_ok = !matches!(phys, Some(Err(_)));
                let (p, (pr, pt)) = match &phys {
                    Some(Ok((q, tf))) => (q.clone(), *tf),
                    _ => (p0.clone(), (r, t)),
                };
                let pw = |x: V3| kin::add(kin::mv(&pr, x), pt);
                let tip = pw(p.tip());
                let u = kin::mv(&pr, [p.u[0], p.u[1], 0.0]);
                let (fw, mw) = (pw(p.fixed_pt), pw(p.moving_pt));
                let width = p.width();
                // 닿는 점의 부위: 진짜 모양 틀로 옮겨 이름
                let part = |x: V3| sh.part(kin::mtv(&r, kin::sub(x, t)), ph.as_ref().map(|q| q.0));
                // 시뮬 충돌 모양이 메운 면(손잡이 구멍 · 오목한 곳)에 턱이 닿는 쥠은 실물에서 빈 곳을 쥔다: 버린다
                let filled = [fw, mw].iter().any(|&x| part(x).contains("filled in physics"));
                let phys_ok = phys_ok && !filled;
                let gopen = p.open.or_else(|| jm.open_for(width + 2.0 * p.clear)).unwrap_or(GRIP_RANGE.1);
                // 닫는 명령은 끝까지: 실행기가 닿은 각에서 SQUEEZE 만큼 조인 뒤 HOLD_FRAC 힘으로 쥔다(기억 폭이 틀려도 닿는 데서 멈춤)
                let gclose = GRIP_RANGE.0;
                // 넓은 물체는 턱 끝쪽에서 닿는다: 경첩에서 닿는 데까지 약 60 mm
                let force = HOLD_FRAC * if width > jaw.max_open { jm.tau / 0.06 } else { jm.force(jm.angle_for(width)) };
                // 미끄러짐 추정: 무게 가운데가 두 닿는 점 가운데에서 떨어진 만큼의 무게 비틀림 ↔ 쥔 힘이 버티는 비틀림
                let midp = kin::scale(kin::add(fw, mw), 0.5);
                let wt = mass_used * 9.81;
                let tau = kin::cross(kin::sub(com_w, midp), [0.0, 0.0, -wt]);
                let tu = kin::dot(tau, u).abs();
                let tp = kin::norm(kin::sub(tau, kin::scale(u, kin::dot(tau, u))));
                let lat = p.patch_f[0].min(p.patch_m[0]);
                let vert = p.patch_f[1].min(p.patch_m[1]);
                let cap_u = 2.0 * force * (jm.mu_t + jm.mu * (lat + vert) / 6.0);
                let cap_p = force * (vert / 2.0 + jm.mu * width);
                let ratio = (tu / cap_u).max(tp / cap_p).max(wt / (2.0 * jm.mu * force));
                let risk = if ratio < 0.25 { "low" } else if ratio < 0.6 { "medium" } else { "high" };
                let mut seeds = vec![cur5];
                seeds.extend(robot.reach_seeds(tip, [-0.3, 0.6, 1.2]).into_iter().map(|x| x.1));
                let ik = ik_pinch(robot, jm.c_tcp, tip, u, &seeds, want_tilt);
                let mut j = json!({"kind": p.kind, "width_mm": r1(width * 1000.0), "open_needed_mm": r1((width + 2.0 * p.clear) * 1000.0), "margin_mm": r1(p.clear * 1000.0), "moving_contact_above_tip_mm": r1(jaw.moving_above_tip(width) * 1000.0),
                    "tip_mm": mm3(tip), "close_dir": u.map(r3),
                    "contacts": {"fixed_mm": mm3(fw), "moving_mm": mm3(mw), "fixed_part": part(fw), "moving_part": part(mw),
                        "patch_mm": {"fixed": [r1(p.patch_f[0] * 1000.0), r1(p.patch_f[1] * 1000.0)], "moving": [r1(p.patch_m[0] * 1000.0), r1(p.patch_m[1] * 1000.0)]}},
                    "grip_open_deg": d1(gopen), "grip_close_deg": d1(gclose),
                    "slip": {"grip_force_n": r1(force), "torque_about_close_axis_nm": r3(tu), "holds_nm": r3(cap_u), "tilt_torque_nm": r3(tp), "holds_tilt_nm": r3(cap_p), "risk": risk, "ratio": r2(ratio)}});
                match &phys {
                    Some(Ok(_)) if filled => j["physics"] = json!({"ok": false, "why": "a jaw would press on a face the sim collision model fills in (open on the real object)"}),
                    Some(Ok(_)) => {
                        j["physics"] = json!({"ok": true, "note": "tip, width and contacts are on the sim collision model"});
                        j["real_object"] = json!({"width_mm": r1(p0.width() * 1000.0), "tip_mm": mm3(w(p0.tip())), "fixed_part": sh.part(p0.fixed_pt, None), "moving_part": sh.part(p0.moving_pt, None)});
                    }
                    Some(Err(e)) => j["physics"] = json!({"ok": false, "why": e}),
                    None => {}
                }
                let mut tilt = 0.0;
                let decl;
                match ik {
                    Some((q5, err)) => {
                        let q = [q5[0], q5[1], q5[2], q5[3], q5[4], gopen];
                        let tcp = robot.tcp(&q);
                        let ax = kin::col(&tcp.r, 0);
                        tilt = (-ax[2]).clamp(-1.0, 1.0).acos().to_degrees();
                        let pre_tip = kin::sub(tip, kin::scale(ax, 0.06));
                        let mut ps = vec![q5];
                        ps.extend(robot.reach_seeds(pre_tip, [-0.3, 0.6, 1.2]).into_iter().map(|x| x.1));
                        // 물러선 자세: 같은 닫는 축으로, 안 되면 접근 축만 맞춘 IK(손목 돌림은 그대로 두고 닫는 축이 얼마나 도는지 적는다)
                        let pre = ik_pinch(robot, jm.c_tcp, pre_tip, u, &ps, want_tilt).or_else(|| ik_pinch(robot, jm.c_tcp, pre_tip, u, &ps, None)).or_else(|| {
                            let (pq, e) = robot.tcp_ik(pre_tip, ax, &q5)?;
                            Some((pq, e))
                        });
                        j["approach"] = json!(ax.map(r3));
                        j["tilt_deg"] = json!(r1(tilt));
                        j["q_deg"] = json!(degs(&q));
                        j["ik_err_mm"] = json!(r1(err * 1000.0));
                        j["pre"] = match pre {
                            Some((pq, _)) => {
                                let pq6 = [pq[0], pq[1], pq[2], pq[3], pq[4], gopen];
                                let cu = kin::mv(&robot.tcp(&pq6).r, jm.c_tcp);
                                json!({"tip_mm": mm3(pre_tip), "q_deg": degs(&pq6), "close_dir_err_deg": r1(kin::dot(cu, u).clamp(-1.0, 1.0).acos().to_degrees())})
                            }
                            None => json!({"tip_mm": mm3(pre_tip), "q_deg": null}),
                        };
                        decl = Some((q, Decl { id: String::new(), tip, u, approach: Some(ax), width: Some(width) }));
                    }
                    None => {
                        let sh0 = robot.body_index("shoulder").map_or([0.0; 3], |i| robot.frames(&[0.0; 6])[i].p);
                        j["reach"] = json!(format!("no IK with this closing axis ({:.0} mm from the shoulder)", kin::norm(kin::sub(tip, sh0)) * 1000.0));
                        decl = None;
                    }
                }
                // 순위: 물리에서 되는가, 닿는가, 미끄러짐, 기울기
                // 여유가 GRIP_MARGIN 보다 1 mm 모자랄 때마다 0.6(기억 · 팔 오차에 견디는 쥠이 먼저)
                let score = (!phys_ok) as u8 as f64 * 100.0 + decl.is_none() as u8 as f64 * 50.0 + ratio.min(5.0) * 4.0 + tilt / 30.0 + (geom::GRIP_MARGIN - p.clear) * 600.0;
                (score, j, decl)
            })
            .collect();
        (scored, why, mass_used, com_w)
}

/// 집게 각마다 두 물리 패드 사이 틈(rad, m): 집게 모델([`jaw_cached`])의 벌림 표. objects · plan pick · 쥠 판정이 쓴다
pub fn pad_gaps(robot_xml: &Path) -> Result<Vec<(f64, f64)>, String> {
    let (jm, _) = jaw_cached(robot_xml, &crate::calib::default_path(), Path::new("data/cache"))?;
    Ok(jm.table[..jm.n].to_vec())
}

/// 집게 모델 캐시 판: 저장 형식이나 jaw_model 이 바뀌면 올린다
const JAW_CACHE_VER: u64 = 3;

impl JawModel {
    pub(super) fn to_vec(&self) -> Vec<f64> {
        let j = &self.jaw;
        let mut v = vec![j.thick_f, j.thick_m, j.half_w, j.below, j.len, j.max_open];
        v.extend(j.mov.iter().flatten());
        v.extend(self.table.iter().flat_map(|x| [x.0, x.1]));
        v.push(self.n as f64);
        v.extend(self.c_tcp);
        v.extend([self.mu, self.mu_t, self.tau]);
        v.extend(j.low.iter().flatten());
        v
    }
    fn from_vec(v: &[f64]) -> Option<JawModel> {
        if v.len() != 6 + 32 + 128 + 1 + 3 + 3 + 64 * geom::LOW_N {
            return None;
        }
        let mut jm = JawModel::default();
        let j = &mut jm.jaw;
        [j.thick_f, j.thick_m, j.half_w, j.below, j.len, j.max_open] = [v[0], v[1], v[2], v[3], v[4], v[5]];
        for k in 0..16 {
            j.mov[k] = [v[6 + 2 * k], v[7 + 2 * k]];
        }
        for k in 0..64 {
            jm.table[k] = (v[38 + 2 * k], v[39 + 2 * k]);
        }
        for (x, y) in j.low.iter_mut().flatten().zip(&v[173..]) {
            *x = *y;
        }
        jm.n = v[166] as usize;
        jm.c_tcp = [v[167], v[168], v[169]];
        [jm.mu, jm.mu_t, jm.tau] = [v[170], v[171], v[172]];
        (jm.n >= 2 && jm.n <= 64).then_some(jm)
    }
}

/// 집게 모델(jaw_model: 물리 장면에서 잰 턱 크기 · 벌림 표 · 닫는 축)을 cache/jaw_<해시>.json 에서. 해시 = 로봇 MJCF · 서보 매개변수를 넣은
/// 시뮬 로봇 글 · 보정 파일. 없거나 입력이 바뀌었으면 물체 없는 물리 장면을 한 번 열어 재고 써 둔다. 답: (집게 모델, 새로 쟀나)
pub(crate) fn jaw_cached(robot_xml: &Path, calib: &Path, cache: &Path) -> Result<(JawModel, bool), String> {
    let mut h = crate::moveto::Fnv::new();
    h.eat(&JAW_CACHE_VER.to_le_bytes());
    h.eat(phys::robot_text(robot_xml)?.as_bytes());
    h.eat(&std::fs::read(calib).unwrap_or_default());
    let h = h.0;
    let file = cache.join(format!("jaw_{h:016x}.json"));
    if let Some(jm) = std::fs::read_to_string(&file).ok().and_then(|t| serde_json::from_str::<Vec<f64>>(&t).ok()).and_then(|v| JawModel::from_vec(&v)) {
        return Ok((jm, false));
    }
    let robot = kin::load(robot_xml)?;
    let scene = sim::Scene { q0: sim::REST_Q, objs: vec![], path: "grid".into(), desk: sim::DESK_RECT, look: None, hold: 1, script: Default::default(), desk_rgb: None, arm_rgb: None };
    let model = phys::Model::new(robot_xml, &scene)?;
    let tmp = phys::PhysScene::new(&model, &scene.q0)?;
    let info = Info::new(&tmp.w, &robot, robot_xml, &scene, &model)?;
    drop(tmp);
    let mut r = Rig::new(&model, &info, &scene.q0)?;
    let jm = jaw_model(&mut r, &robot, &scene.q0, robot_xml);
    // 못 써도(읽기만 되는 폴더) 잰 값은 그대로 쓴다: 다음에 다시 잴 뿐이다
    let part = cache.join(format!("jaw_{h:016x}.{}.part", std::process::id()));
    if let Err(e) = std::fs::create_dir_all(cache).and_then(|_| std::fs::write(&part, json!(jm.to_vec()).to_string())).and_then(|_| std::fs::rename(&part, &file)) {
        eprintln!("{}: {e}", file.display());
    }
    Ok((jm, true))
}

/// 장면 물체 하나(놓인 자리 그대로)의 잡기 후보: 기울기마다 `drive grasps`(id = 그 물체, n, tilt_deg) 의 candidates 와 같은 것을 물리 세계 없이,
/// 기울기 차례로 이어 붙여. robot = drive 와 같은 모델(보정 없음), start = IK 씨앗(장면 q 줄). 모양은 한 번만 만든다
/// 집기 후보(기울기마다 가장 나은 n_out 개)와 모든 기울기를 합친 거절 까닭(까닭, 수)
pub(crate) fn grasps_of(o: &sim::MeshObj, robot: &Robot, jm: &JawModel, start: &[f64; 6], n_out: usize, tilts: &[f64]) -> (Vec<Value>, Vec<(String, usize)>) {
    let id3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mesh = Geo::mesh(o.triangles().copied().collect());
    let (c, pieces) = phys::hull_pieces(o);
    let pg = Geo::pieces(c, &pieces);
    let (ms, ps) = rayon::join(|| Shape::new(&mesh), || Shape::new(&pg));
    let mass = phys::mass_of(&o.name, phys::own_extent(o));
    let cur5 = [start[0], start[1], start[2], start[3], start[4]];
    let per: Vec<(Vec<Value>, Vec<(String, usize)>)> = tilts
        .par_iter()
        .map(|t| {
            let (mut scored, why, ..) = score_grasps(&ms, Some((&ps, (id3, [0.0; 3]))), (id3, [0.0; 3]), Some(mass), jm, robot, cur5, Some(*t));
            scored.sort_by(|a, b| a.0.total_cmp(&b.0));
            let out = scored
                .into_iter()
                .take(n_out)
                .enumerate()
                .map(|(k, (_, mut j, _))| {
                    let mut m = serde_json::Map::new();
                    m.insert("id".into(), json!(format!("g{k}")));
                    m.append(j.as_object_mut().unwrap());
                    Value::Object(m)
                })
                .collect();
            (out, why)
        })
        .collect();
    let mut why: Vec<(String, usize)> = vec![];
    for (w, n) in per.iter().flat_map(|p| p.1.iter()) {
        match why.iter_mut().find(|x| &x.0 == w) {
            Some(x) => x.1 += n,
            None => why.push((w.clone(), *n)),
        }
    }
    why.sort_by(|a, b| b.1.cmp(&a.1));
    (per.into_iter().flat_map(|p| p.0).collect(), why)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 턱은 손끝으로 갈수록 벌어진다: 낮은 물체일수록 좁아지고, 가장 좁은 틈(max_open)보다는 늘 넓으며, 그때의 집게 각은 실물의 한계 안이다
    #[test]
    fn the_jaws_open_wider_for_low_things() {
        let (jm, _) = jaw_cached(&crate::calib::real_xml(), &crate::calib::default_path(), Path::new("data/cache")).unwrap();
        let widest = |mm: f64| {
            let h = (mm / 1e3 / geom::LOW_STEP).round() as usize;
            (0..64).map(|k| (jm.jaw.low[k][h], Jaw::angle(k))).filter(|x| x.0 < geom::NO_JAW).max_by(|a, b| a.0.total_cmp(&b.0)).unwrap()
        };
        let w: Vec<(f64, f64)> = [15.0, 20.0, 25.0, 30.0, 40.0].map(widest).to_vec();
        eprintln!("{:?} max_open {:.4}", w, jm.jaw.max_open);
        // 턱 상자의 모서리를 손으로 셈한 것(78 · 84 · 89 · 93 · 98 mm)에서 메시 몫 3 mm 를 뺀 것
        for (w, want) in w.iter().zip([0.075, 0.081, 0.086, 0.090, 0.095]) {
            assert!((w.0 - want).abs() < 0.004 && w.1 < 1.5, "{w:?} {want}");
        }
    }
}
