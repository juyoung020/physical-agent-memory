//! 세션: 명령(JSON)마다의 처리, 기억 물체, 되돌리기.
use super::*;

/// 다시 돌릴 수 있게 남긴 실행: 시작 상태와 프로그램(같은 시작 → 같은 결과)
#[derive(Clone)]
pub(super) struct Rec {
    pub(super) start: Snap,
    pub(super) start_t: f64,
    pub(super) prog: Prog,
    pub(super) goal: Goal,
    pub(super) park: Vec<usize>,
    /// 판정이 됨(OK)인가: 내보내기는 됨인 실행만
    pub(super) ok: bool,
}

pub(super) struct Sess<'m> {
    pub(super) robot: Robot,
    pub(super) model: &'m phys::Model,
    pub(super) info: &'m Info,
    pub(super) scene: &'m sim::Scene,
    pub(super) rig: Rig<'m>,
    pub(super) view: View<'m>,
    /// 지금 상태(세션 시각 t)
    pub(super) cur: Snap,
    pub(super) t: f64,
    pub(super) rest: Vec<(V3, M3)>,
    pub(super) reset_snap: Snap,
    /// reset 뒤 세션이 실제로 낸 50 Hz 명령(첫 칸 = 시작 목표)
    pub(super) log: Vec<[f64; 6]>,
    pub(super) undo: Vec<(Snap, f64, usize)>,
    pub(super) marks: BTreeMap<String, (Snap, f64, usize)>,
    pub(super) last: Option<Rec>,
    pub(super) deg: bool,
    pub(super) vmax: [f64; 6],
    pub(super) amax: [f64; 6],
    pub(super) n_look: usize,
    pub(super) n_film: usize,
    pub(super) phys_sim: f64,
    pub(super) phys_wall: f64,
    /// `--memory` 기억 폴더의 물체(실물 팔이 가질 모양)
    pub(super) mem: Vec<MemObj>,
    pub(super) mem_dir: Option<PathBuf>,
    /// 기억의 바닥 높이 · 읽은 view.json 의 고친 시각(바뀌면 명령 앞에서 다시 읽음)
    pub(super) mem_floor: f64,
    pub(super) mem_stamp: Option<std::time::SystemTime>,
    /// 마지막 `grasps` 의 후보(`goal.grasp: "g3"`)
    pub(super) grasps: Vec<Decl>,
}

/// shape · grasps 의 대상
pub(super) enum Tg {
    Scene(usize),
    Mem(usize),
}

/// 기억 물체 하나: 이름, 물체 메쉬 모양(세계 m), 가장 가까운 장면 물체
pub(super) struct MemObj {
    pub(super) id: String,
    pub(super) name: String,
    pub(super) shape: Shape,
    pub(super) geo: Geo,
    pub(super) matched: Option<usize>,
}

/// 기억 폴더 view.json 의 고친 시각
pub(super) fn view_stamp(dir: &Path) -> Option<std::time::SystemTime> {
    std::fs::metadata(dir.join("view.json")).and_then(|m| m.modified()).ok()
}

impl Sess<'_> {
    /// `--memory` 의 view.json 이 바뀌었으면 기억 물체를 다시 읽는다(명령마다 앞에서: 나중에 지도에 들어온 물체도 찾음)
    fn refresh_mem(&mut self) {
        let Some(d) = self.mem_dir.clone() else { return };
        let st = view_stamp(&d);
        if st.is_none() || st == self.mem_stamp {
            return;
        }
        match load_memory(&d, self.mem_floor, &self.rest) {
            Ok(m) => {
                eprintln!("drive: memory {} changed, reloaded: {} objects (was {})", d.display(), m.len(), self.mem.len());
                self.mem = m;
                self.mem_stamp = st;
            }
            Err(e) => eprintln!("drive: memory {} changed but could not be read ({e}); keeping the last one", d.display()),
        }
    }
}

/// 기억 폴더의 물체 메쉬(view.json 의 objects, 사라진 것 빼고). floor_z = 기억의 바닥 높이(책상 윗면)
pub(super) fn load_memory(dir: &Path, floor_z: f64, rest: &[(V3, M3)]) -> Result<Vec<MemObj>, String> {
    let vp = dir.join("view.json");
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&vp).map_err(|e| format!("{}: {e}", vp.display()))?).map_err(|e| e.to_string())?;
    let objs = v["objects"].as_array().ok_or("view.json: objects")?;
    let out: Vec<MemObj> = objs
        .par_iter()
        .filter(|o| !matches!(o["state"].as_str(), Some("gone" | "carried")))
        .filter_map(|o| {
            let path = o["mesh"]["path"].as_str()?;
            let tris = geom::read_ply_mesh(&std::fs::read(dir.join(path)).ok()?, floor_z).ok()?;
            if tris.len() < 20 {
                return None;
            }
            let geo = Geo::mesh(tris);
            let shape = Shape::new(&geo);
            let matched = rest.iter().enumerate().map(|(i, r)| (i, (r.0[0] - shape.c[0]).hypot(r.0[1] - shape.c[1]))).filter(|x| x.1 < 0.05).min_by(|a, b| a.1.total_cmp(&b.1)).map(|x| x.0);
            Some(MemObj { id: format!("O{}", o["id"].as_u64()?), name: o["name"].as_str().unwrap_or("").to_string(), shape, geo, matched })
        })
        .collect();
    Ok(out)
}

impl<'m> Sess<'m> {
    pub(super) fn ang(&self, x: f64) -> f64 {
        if self.deg { d1(x) } else { (x * 1e4).round() / 1e4 }
    }
    fn angs(&self, q: &[f64; 6]) -> Vec<f64> {
        q.iter().map(|&x| self.ang(x)).collect()
    }
    pub(super) fn units_deg(&self, a: &Value) -> bool {
        match a.get("units").and_then(Value::as_str) {
            Some("rad") => false,
            Some("deg") => true,
            _ => self.deg,
        }
    }

    pub(super) fn reset(&mut self) {
        self.cur = self.reset_snap.clone();
        self.t = 0.0;
        self.log = vec![self.cur.target];
        self.undo.clear();
        self.rig.load(&self.cur);
    }

    /// 시작 상태 고르기: "reset" · "current" · 표시 이름
    pub(super) fn start_of(&self, a: &Value, default: &str) -> Result<(Snap, f64), String> {
        match a.get("from").and_then(Value::as_str).unwrap_or(default) {
            "reset" => Ok((self.reset_snap.clone(), 0.0)),
            "current" => Ok((self.cur.clone(), self.t)),
            m => self.marks.get(m).map(|x| (x.0.clone(), x.1)).ok_or(format!("mark {m} not found: {:?}", self.marks.keys().collect::<Vec<_>>())),
        }
    }

    /// 목표 읽기 + goal.grasp = "g<k>"(마지막 grasps 의 후보)
    pub(super) fn goal_full(&self, a: &Value) -> Result<Goal, String> {
        if let Some(g) = a.get("goal").filter(|g| !g.is_null()) {
            known(g, "goal", &["target", "lift_mm", "place_mm", "place_yaw_deg", "place_tilt_deg", "place_tol_mm", "grasp", "pour_into", "pour_min"])?;
        }
        let mut goal = goal_of(a);
        if let Some(t) = a.get("goal").and_then(|g| g.get("target")).filter(|t| !t.is_null()) {
            goal.target = Some(self.scene_index(t, "goal.target")?);
        }
        if let Some(t) = a.get("goal").and_then(|g| g.get("pour_into")).filter(|t| !t.is_null()) {
            goal.pour_into = Some(self.scene_index(t, "goal.pour_into")?);
        }
        if let Some(id) = a.get("goal").and_then(|g| g.get("grasp")).and_then(Value::as_str) {
            let d = self.grasps.iter().find(|d| d.id == id).ok_or(format!("goal.grasp {id}: run {{\"cmd\":\"grasps\"}} first (have {})", self.grasps.len()))?;
            if !d.tip[0].is_finite() {
                return Err(format!("goal.grasp {id} has no IK solution"));
            }
            goal.grasp = Some(d.clone());
        }
        Ok(goal)
    }

    /// 물체 번호 읽기: 장면 번호(0, "o3") 또는 기억 물체("O5", 맞춘 시뮬 물체로 물리를 본다)
    pub(super) fn scene_index(&self, v: &Value, what: &str) -> Result<usize, String> {
        let n = self.info.obj_body.len();
        let i = match v {
            Value::Number(x) => x.as_u64().map(|x| x as usize).ok_or(format!("{what}: object id {x} is not a whole number"))?,
            Value::String(s) if s.starts_with('O') => {
                let m = self.mem.iter().find(|m| m.id == *s).ok_or(format!("{what}: memory object {s} not found (memory objects: {:?}; start the session with --memory <dir>)", self.mem.iter().map(|m| &m.id).collect::<Vec<_>>()))?;
                m.matched.ok_or(format!("{what}: memory object {s} has no matching sim object, so physics cannot judge it; use shape, grasps and probe on it"))?
            }
            Value::String(s) => s.trim_start_matches('o').parse::<usize>().map_err(|_| format!("{what}: {s:?} is not an object id (scene: 0..{}, memory: \"O<n>\")", n.saturating_sub(1)))?,
            _ => return Err(format!("{what}: object id (scene number or memory \"O<n>\")")),
        };
        if i >= n {
            return Err(format!("{what}: object {i} does not exist; the scene has objects 0..{} (see info)", n.saturating_sub(1)));
        }
        Ok(i)
    }

    /// 프로그램 하나 돌리기(+ 변형 표). commit 이면 됨일 때만 끝 상태를 세션 상태로(실패하면 첫 실패에서 멈추고 되돌린다)
    pub(super) fn run(&mut self, a: &Value, default_from: &str, commit: bool) -> Result<Value, String> {
        let deg = self.units_deg(a);
        let (start, t0) = self.start_of(a, default_from)?;
        let mut goal = self.goal_full(a)?;
        // 지금 상태에서 잇는 움직임에 대상이 없으면: 쥔 물체, 없으면 두 패드 사이 물체를 대상으로(패드가 그 물체에 닿는 것은 부딪힘이 아니다)
        if commit && goal.target.is_none() {
            goal.target = held_now(&self.rig).or_else(|| between_pads(&self.rig));
        }
        let mut o = runopt_of(a);
        let compact = a.get("level").is_none() && o.trace.is_none();
        if compact {
            o.level = 5;
        }
        // 변형: variants = [{name, keys: {라벨: {q | dq | t | dt}}}], sweep = {kf, joint, set | add: [값]}
        let mut vars: Vec<(String, Value)> = vec![];
        if let Some(Value::Array(vs)) = a.get("variants") {
            for (i, v) in vs.iter().enumerate() {
                vars.push((v.get("name").and_then(Value::as_str).map(String::from).unwrap_or_else(|| format!("v{i}")), patch(a, v.get("keys").unwrap_or(&Value::Null))?));
            }
        }
        if let Some(sw) = a.get("sweep") {
            let kf = sw.get("kf").and_then(Value::as_str).ok_or("sweep: kf")?;
            let jn = sw.get("joint").and_then(Value::as_str).ok_or("sweep: joint")?;
            let (mode, vals) = match (sw.get("set"), sw.get("add")) {
                (Some(Value::Array(v)), _) => ("q", v.clone()),
                (_, Some(Value::Array(v))) => ("dq_key", v.clone()),
                _ => return Err("sweep: set or add = [values]".into()),
            };
            for x in vals {
                let name = format!("{kf}.{jn}{}{}", if mode == "q" { "=" } else { "+" }, x);
                vars.push((name, patch(a, &json!({kf: {mode: {jn: x}}}))?));
            }
        }
        if !vars.is_empty() {
            if commit {
                return Err("variants run from a fixed start and do not change the session; use cmd run".into());
            }
            let progs: Vec<(String, Prog)> = vars.iter().map(|(n, v)| compile(v, &start.target, deg, &self.vmax, &self.amax).map(|p| (n.clone(), p))).collect::<Result<_, _>>()?;
            let wall = Instant::now();
            let (model, info, robot, rest, q0) = (self.model, self.info, &self.robot, &self.rest, self.scene.q0);
            let row_o = RunOpt { level: 4, trace: None, until: o.until.clone(), full: o.full };
            let outs: Vec<Result<(Value, Value), String>> = progs
                .par_iter()
                .map(|(n, p)| {
                    let mut rig = Rig::new(model, info, &q0)?;
                    let (out, _) = simulate_auto(&mut rig, robot, &start, rest, p, &goal, &row_o);
                    let mut r = out.row;
                    r["name"] = json!(n);
                    Ok((r, out.report))
                })
                .collect();
            let mut rows = vec![];
            let mut reps = vec![];
            for x in outs {
                let (r, rep) = x?;
                rows.push(r);
                reps.push(rep);
            }
            let wall_ms = wall.elapsed().as_secs_f64() * 1000.0;
            let mut j = json!({"variants": rows, "n": progs.len(), "threads": rayon::current_num_threads(), "wall_ms_total": r1(wall_ms)});
            if let Some(d) = a.get("detail").and_then(Value::as_u64) {
                j["detail"] = reps.get(d as usize).cloned().unwrap_or(Value::Null);
            }
            return Ok(j);
        }
        let prog = compile(a, &start.target, deg, &self.vmax, &self.amax)?;
        let (out, park) = simulate_auto(&mut self.rig, &self.robot, &start, &self.rest, &prog, &goal, &o);
        self.phys_sim += out.done as f64 * DT;
        self.phys_wall += out.report["wall_ms"].as_f64().unwrap_or(0.0) / 1000.0;
        let mut rep = if compact { self.compact(&out.report, &prog) } else { out.report };
        let mut prog_done = prog.clone();
        prog_done.cmds.truncate(out.done);
        self.last = Some(Rec { start: start.clone(), start_t: t0, prog: prog_done.clone(), goal: goal.clone(), park, ok: out.ok });
        if commit && !out.ok {
            // 실패한 움직임은 세션에 남기지 않는다: 첫 실패에서 멈춘 뒤 움직이기 전 상태 그대로
            self.rig.load(&self.cur);
            rep["rolled_back"] = json!(true);
            rep["state"] = json!(format!("unchanged: the move stopped at its first failure and the session is back at t={:.2}s as before it; change the command and send it again", self.t));
        } else if commit {
            self.undo.push((self.cur.clone(), self.t, self.log.len()));
            if self.undo.len() > 200 {
                self.undo.remove(0);
            }
            self.cur = out.end;
            self.t = t0 + out.done as f64 * DT;
            self.log.extend_from_slice(&prog_done.cmds);
            rep["t_session"] = json!(r2(self.t));
            rep["undo_depth"] = json!(self.undo.len());
            if self.view.stream.is_some() {
                let _ = self.replay(&json!({"stream": true}));
            }
            self.rig.load(&self.cur);
        } else {
            // 세계는 세션 상태로 되돌려 둔다(state · look 이 지금 상태를 본다)
            self.rig.load(&self.cur);
        }
        if a.get("export").is_some() {
            if !out.ok {
                return Err("export: the run failed; only an OK run is exported".into());
            }
            rep["export"] = self.export_rows(&[&[start.target][..], &prog_done.cmds[..]].concat(), a.get("export").and_then(Value::as_str))?;
        }
        Ok(rep)
    }

    /// 마지막 실행을 다시 돌리며 보기 · 생중계: at_s = [시각](그 시각 사진), every_s = 찍기 간격(+ 격자 한 장), stream = 뷰어로
    pub(super) fn replay(&mut self, a: &Value) -> Result<Value, String> {
        let rec = self.last.clone().ok_or("no run to replay yet")?;
        let mut at: Vec<usize> = a.get("at_s").and_then(Value::as_array).map(|v| v.iter().filter_map(Value::as_f64).map(|t| ((t / DT).round() as usize).saturating_sub(1)).collect()).unwrap_or_default();
        let every = a.get("every_s").and_then(Value::as_f64).map(|s| ((s / DT).round() as usize).max(1));
        if let Some(e) = every {
            at.extend((0..rec.prog.cmds.len()).filter(|k| (k + 1) % e == 0));
            at.push(rec.prog.cmds.len() - 1);
        }
        at.sort_unstable();
        at.dedup();
        let stream = a.get("stream").and_then(Value::as_bool) == Some(true) && self.view.stream.is_some();
        if at.is_empty() && !stream {
            return Err("replay: at_s, every_s or stream (session started with --stream)".into());
        }
        let cams = cam_of(a, if every.is_some() { "over" } else { "both" }, every.is_none());
        let tag = a.get("name").and_then(Value::as_str).map(String::from).unwrap_or_else(|| {
            self.n_film += 1;
            format!("replay{:02}", self.n_film)
        });
        let mut shots = vec![];
        let mut err = None;
        let view = &mut self.view;
        let t0 = rec.start_t;
        let mut hook = |rig: &Rig, k: usize| {
            if err.is_some() {
                return;
            }
            let t = (k + 1) as f64 * DT;
            if at.binary_search(&k).is_ok() {
                match view.shoot(rig, &cams, &format!("{tag}_t{:05.2}", t)) {
                    Ok(v) => shots.push(json!({"t": r2(t), "images": v.iter().map(|x| x["png"].clone()).collect::<Vec<_>>()})),
                    Err(e) => err = Some(e),
                }
            }
            if stream {
                view.push_arm(rig, t0 + t);
                if (k + 1) % STREAM_EVERY == 0 {
                    view.push_stream(rig, t0 + t, held_now(rig));
                }
            }
        };
        let o = RunOpt { level: 1, ..Default::default() };
        let out = simulate(&mut self.rig, &self.robot, &rec.start, &self.rest, &rec.prog, &rec.goal, &o, &rec.park, Some(&mut hook));
        self.rig.load(&self.cur);
        if let Some(e) = err {
            return Err(e);
        }
        let mut j = json!({"replayed": out.report["verdict"], "frames": shots.len()});
        if every.is_some() && !shots.is_empty() {
            let files: Vec<PathBuf> = shots.iter().filter_map(|s| s["images"][0].as_str().map(PathBuf::from)).collect();
            let sheet = self.view.out.join(format!("{tag}_sheet.png"));
            let cols = a.get("cols").and_then(Value::as_u64).unwrap_or(6) as usize;
            make_sheet(&files, cols, a.get("scale").and_then(Value::as_f64).unwrap_or(0.5), &sheet)?;
            j["sheet"] = json!(sheet);
            j["first"] = shots[0].clone();
        } else {
            j["shots"] = json!(shots);
        }
        Ok(j)
    }

    pub(super) fn state(&self, a: &Value) -> Value {
        let rig = &self.rig;
        let q = rig.q();
        let info = self.info;
        let tq = rig.torque();
        let tcp = self.robot.tcp(&q);
        let ax = kin::col(&tcp.r, 0);
        let col = |j: usize| [r3(tcp.r[0][j]), r3(tcp.r[1][j]), r3(tcp.r[2][j])];
        let cs = rig.contacts();
        let all = a.get("contacts").and_then(Value::as_str) == Some("all");
        let held = held_now(rig);
        let objs_all = a.get("objects").and_then(Value::as_str) == Some("all");
        let objs: Vec<Value> = (0..info.obj_body.len())
            .filter_map(|i| {
                let (p, r) = rig.obj_pose(i);
                let (p0, r0) = &self.rest[i];
                let disp = kin::norm(kin::sub(p, *p0));
                let tilt = kin::dot(kin::col(&r, 2), kin::col(r0, 2)).clamp(-1.0, 1.0).acos().to_degrees();
                (objs_all || disp > 0.001 || tilt > 1.0).then(|| json!({"id": i, "name": info.names[i], "pos_mm": mm3(p), "moved_mm": r1(disp * 1000.0), "dz_mm": r1((p[2] - p0[2]) * 1000.0), "tilt_deg": r1(tilt)}))
            })
            .collect();
        let mut j = json!({
            "t": r2(self.t), "q": self.angs(&q), "target": self.angs(&self.cur.target), "qd": self.angs(&rig.qd()), "torque_nm": tq.map(r3),
            "torque_frac": (0..6).map(|k| r2(tq[k] / info.frange[k])).collect::<Vec<_>>(),
            "tip": {"pos_mm": mm3(tcp.p), "approach": col(0), "y_axis": col(1), "z_axis": col(2), "tilt_deg": r1((-ax[2]).clamp(-1.0, 1.0).acos().to_degrees())},
            "jaw_gap_mm": r1(rig.pad_gap() * 1000.0), "pads_mm": {"fixed": mm3(rig.geom(info.pads[0]).0), "moving": mm3(rig.geom(info.pads[1]).0)}, "held": held.map(|i| format!("o{i}:{}", info.names[i])),
            "objects": objs,
            "contacts": cs.iter().filter(|c| all || info.kind(c.a, c.b) != "object-desk").map(|c| {
                let mut j = json!({"a": info.pname[c.a], "b": info.pname[c.b], "kind": info.kind(c.a, c.b), "pos_mm": mm3(c.pos), "normal": c.normal.map(r3), "depth_mm": r1(c.depth * 1000.0), "force_n": c.force.map(r3), "normal_n": r3(c.n)});
                if let Some(i) = info.obj(c.a).or(info.obj(c.b)) {
                    j["part"] = json!(rig.part_of(i, c.pos));
                }
                j
            }).collect::<Vec<_>>(),
        });
        if a.get("fk").and_then(Value::as_bool) == Some(true) {
            j["links"] = self.links(&q);
        }
        j
    }

    fn links(&self, q: &[f64; 6]) -> Value {
        let cam = self.robot.camera(q);
        let mut l: Vec<Value> = self.robot.body_poses(q).into_iter().map(|(n, p, qt)| json!({"name": n, "pos_mm": mm3(p), "quat": qt.map(|x| (x * 1e4).round() / 1e4)})).collect();
        let look = [-cam.r[0][2], -cam.r[1][2], -cam.r[2][2]].map(r3);
        l.push(json!({"name": "wrist_camera", "pos_mm": mm3(cam.p), "look": look}));
        json!(l)
    }

    /// 대상: id = 장면 물체 번호, mem(또는 id 가 "O<n>") = 기억 물체
    pub(super) fn target_of(&self, a: &Value) -> Result<Tg, String> {
        let m = a.get("mem").and_then(Value::as_str).or(a.get("id").and_then(Value::as_str));
        if let Some(m) = m {
            return self.mem.iter().position(|x| x.id == m).map(Tg::Mem).ok_or(format!("memory object {m} not found (start with --memory <dir>; have {:?})", self.mem.iter().map(|x| &x.id).collect::<Vec<_>>()));
        }
        let i = a.get("id").and_then(Value::as_u64).ok_or("id: scene object number, or mem: \"O<n>\" (with --memory)")? as usize;
        if i >= self.info.obj_body.len() {
            return Err(format!("object {i}: the scene has {}", self.info.obj_body.len()));
        }
        Ok(Tg::Scene(i))
    }

    /// 대상의 모양 · 변환(세계 = R x + t) · 물리 모양과 그 변환 · 질량 · 이름 · 모양 출처
    #[allow(clippy::type_complexity)]
    pub(super) fn target_geo(&self, tg: &Tg) -> (&Shape, &Geo, (M3, V3), Option<(&Shape, &Geo, (M3, V3), usize)>, Option<f64>, String, String) {
        let id3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        match *tg {
            Tg::Scene(i) => {
                let g = &self.info.geo[i];
                let tf = self.rig.obj_tf(i);
                (&g.ms, &g.mesh, tf, Some((&g.ps, &g.phys, tf, i)), Some(self.info.mass[i]), format!("o{i}:{}", self.info.names[i]), "sim scene mesh (true shape)".into())
            }
            Tg::Mem(k) => {
                // 기억 물체는 기억이 가진 것만: 모양 · 쥘 자리 · 질량(이름 · 크기로 어림)을 기억 메쉬에서. 진짜 모양은 물리 접촉에서만 쓴다
                let m = &self.mem[k];
                let src = format!("memory object mesh {}/objects ({})", self.mem_dir.as_ref().map(|d| d.display().to_string()).unwrap_or_default(), m.id);
                let ext = kin::sub(m.shape.hi, m.shape.lo);
                (&m.shape, &m.geo, (id3, [0.0; 3]), None, Some(phys::mass_of(&m.name, ext)), format!("{}:{}", m.id, m.name), src)
            }
        }
    }

    /// shape: 물체 생김새를 숫자로
    fn shape_cmd(&self, a: &Value) -> Result<Value, String> {
        let tg = self.target_of(a)?;
        let (sh, geo, (r, t), ph, mass, name, src) = self.target_geo(&tg);
        let w = |p: V3| mm3(kin::add(kin::mv(&r, p), t));
        let wdir = |ang: f64| {
            let v = kin::mv(&r, [ang.cos(), ang.sin(), 0.0]);
            r1(v[1].atan2(v[0]).to_degrees())
        };
        let jaw = self.info.jaw.jaw;
        let bbc = [0.5 * (sh.lo[0] + sh.hi[0]), 0.5 * (sh.lo[1] + sh.hi[1]), sh.lo[2]];
        let bc = [sh.c[0], sh.c[1], sh.lo[2]];
        let rb = |z: f64| sh.prof.iter().min_by(|a, b| (a.z - z).abs().total_cmp(&(b.z - z).abs())).map(|p| p.r_body).unwrap_or(0.0);
        let mid = 0.5 * (sh.lo[2] + sh.hi[2]);
        let mut j = json!({
            "target": name, "source": {"shape": src, "physics": ph.as_ref().map(|_| "sim collision model: convex pieces of the mesh (cavities and handle holes stay open; concave parts are covered at most 4 mm deep; the jaws touch this surface in the sim)")},
            "frame": "world mm (arm base: x forward, y left, z up); directions are world bearings in deg (0 = +x, 90 = +y)",
            "base_z_mm": w(sh.lo)[2], "top_z_mm": w([sh.c[0], sh.c[1], sh.hi[2]])[2], "height_mm": r1((sh.hi[2] - sh.lo[2]) * 1000.0),
            "bbox_center_mm": w(bbc), "body_center_mm": w(bc),
            "body_center_minus_bbox_center_mm": [r1((sh.c[0] - bbc[0]) * 1000.0), r1((sh.c[1] - bbc[1]) * 1000.0)],
            "round": sh.round,
        });
        if sh.round {
            j["body_radius_mm"] = json!({"bottom": r1(rb(sh.lo[2] + 0.005) * 1000.0), "middle": r1(rb(mid) * 1000.0), "top": r1(rb(sh.hi[2] - 0.003) * 1000.0), "circle_fit_rms_mm": r2(sh.fit_rms * 1000.0)});
        }
        j["hollow"] = match &sh.hollow {
            Some(h) => json!({"open_top": true, "inner_radius_mm": r1(h.r_in * 1000.0), "opening_mm": r1(2.0 * h.r_in * 1000.0), "wall_mm": r1(h.wall * 1000.0), "rim_z_mm": w([sh.c[0], sh.c[1], h.rim_z])[2], "inside_floor_z_mm": w([sh.c[0], sh.c[1], h.floor_z])[2], "depth_mm": r1((h.rim_z - h.floor_z) * 1000.0),
                "jaw_fits_inside": 2.0 * h.r_in > jaw.thick_f.max(jaw.thick_m) + 2.0 * geom::GRIP_MARGIN / 4.0}),
            None => json!(false),
        };
        j["handle"] = match &sh.handle {
            Some(h) => {
                let d = [h.bearing.cos(), h.bearing.sin(), 0.0];
                let tip = [sh.c[0] + d[0] * h.out_r, sh.c[1] + d[1] * h.out_r, 0.5 * (h.z0 + h.z1)];
                json!({"bearing_deg": wdir(h.bearing), "span_deg": r1(h.span_deg), "z_mm": [w([0.0, 0.0, h.z0])[2], w([0.0, 0.0, h.z1])[2]], "sticks_out_mm": r1(h.reach * 1000.0),
                    "outer_point_mm": w(tip), "bar_thickness_mm": r1(h.bar * 1000.0), "width_mm": r1(h.width * 1000.0),
                    "hole": h.hole.map(|x| json!({"gap_mm": r1(x.0 * 1000.0), "z_mm": [w([0.0, 0.0, x.1])[2], w([0.0, 0.0, x.2])[2]], "jaw_fits_through": x.0 > jaw.thick_f.min(jaw.thick_m) + geom::GRIP_MARGIN / 4.0}))})
            }
            None => json!(false),
        };
        if let Some(m) = mass {
            j["mass_kg"] = json!(r3(m));
        }
        j["com_mm"] = json!(w(ph.as_ref().map_or(sh.com, |p| p.0.com)));
        if ph.is_some() {
            j["mesh_com_mm"] = json!(w(sh.com));
        }
        if let Some((up, dn, side, peaks)) = geo.normals() {
            j["normals"] = json!({"up": r2(up), "down": r2(dn), "side": r2(side), "flat_sides_deg": peaks.iter().map(|p| json!([wdir(p.0.to_radians()), r2(p.1)])).collect::<Vec<_>>()});
        }
        // 단면 표: 10 mm 마다
        let mut rows = vec![];
        let mut hz = 0.005;
        while sh.lo[2] + hz < sh.hi[2] + 0.002 {
            let z = (sh.lo[2] + hz).min(sh.hi[2] - 0.001);
            let p = sh.prof.iter().min_by(|a, b| (a.z - z).abs().total_cmp(&(b.z - z).abs())).unwrap();
            let (mn, ang, mx) = sh.widths(p.z);
            let mut row = json!({"h_mm": r1((p.z - sh.lo[2]) * 1000.0), "z_mm": w([0.0, 0.0, p.z])[2], "area_mm2": (p.area * 1e6).round(), "min_width_mm": r1(mn * 1000.0), "min_width_dir_deg": wdir(ang.to_radians()), "max_width_mm": r1(mx * 1000.0)});
            if sh.round {
                row["body_radius_mm"] = json!(r1(p.r_body * 1000.0));
            }
            if let Some(ri) = p.r_in {
                row["inner_radius_mm"] = json!(r1(ri * 1000.0));
                row["wall_mm"] = json!(p.wall.map(|x| r1(x * 1000.0)));
            }
            if let Some((ps, _, (pr, pt), _)) = &ph {
                // 물리 모양을 같은 세계 높이에서
                let zw = kin::add(kin::mv(&r, [0.0, 0.0, p.z]), t)[2];
                let zo = kin::mtv(pr, kin::sub([0.0, 0.0, zw], *pt))[2];
                if zo >= ps.lo[2] && zo <= ps.hi[2] {
                    let (pmn, pang, _) = ps.widths(zo);
                    row["physics_min_width_mm"] = json!(r1(pmn * 1000.0));
                    row["physics_min_width_dir_deg"] = json!(wdir(pang.to_radians()));
                }
            }
            rows.push(row);
            hz += 0.010;
        }
        j["sections"] = json!(rows);
        let shp = ph.as_ref().map_or(sh, |p| p.0);
        let zg = (shp.hi[2] - (0.025f64).min(0.6 * (shp.hi[2] - shp.lo[2]))).max(shp.lo[2] + jaw.below + 0.003);
        let (mn, ang, _) = shp.widths(zg);
        j["across"] = json!({"at_z_mm": w([0.0, 0.0, zg])[2], "narrowest_mm": r1(mn * 1000.0), "dir_deg": wdir(ang.to_radians()), "max_open_mm": r1(jaw.max_open * 1000.0),
            "fits": geom::margin_for(mn, jaw.max_open).is_some(), "of": if ph.is_some() { "physics shape" } else { "shape" }});
        Ok(j)
    }

    /// grasps: 두 턱이 들어가는 쥘 자리 후보(몸통 가로 · 그릇 벽 · 손잡이), 닿는 점 · 부위, 기준점 자세 · 닫는 축 · 집게 각, IK 관절, 미끄러짐 추정, 이웃과 틈
    pub(super) fn grasps_cmd(&mut self, a: &Value) -> Result<Value, String> {
        let wall = Instant::now();
        let tg = self.target_of(a)?;
        let n_out = a.get("n").and_then(Value::as_u64).unwrap_or(3) as usize;
        let want_tilt = a.get("tilt_deg").and_then(Value::as_f64);
        let jm = self.info.jaw;
        let jaw = jm.jaw;
        let (scored, why, ph_idx, name, src, mass, mass_used, com_w) = {
        let (sh, _, tf, ph, mass, name, src) = self.target_geo(&tg);
        let cur5 = [self.cur.target[0], self.cur.target[1], self.cur.target[2], self.cur.target[3], self.cur.target[4]];
        let (cands, why) = sh.candidates(&jm.jaw);
        let (scored, mass_used, com_w) = score_grasps(sh, &cands, ph.as_ref().map(|p| (p.0, p.2)), tf, mass, &jm, &self.robot, cur5, want_tilt);
        (scored, why, ph.as_ref().map(|p| p.3), name, src, mass, mass_used, com_w)
        };
        let mut scored = scored;
        scored.sort_by(|a, b| a.0.total_cmp(&b.0));
        // 위 후보만 이웃 · 책상 틈(관절만 놓아 봄, 팔 geom 상자)
        let tgt_scene = match &tg {
            Tg::Scene(i) => Some(*i),
            _ => ph_idx,
        };
        let n_obj = self.info.obj_body.len();
        let mut out = vec![];
        self.grasps.clear();
        for (k, (_, mut j, decl)) in scored.into_iter().enumerate() {
            let id = format!("g{k}");
            if let Some((q, mut d)) = decl {
                if k < n_out {
                    self.rig.kin_set(&q);
                    // 집게 쪽 geom(손목 돌림 몸체 · 턱) 상자와 다른 물체 상자의 틈, 그 자세에서 이미 겹친 것(물리 충돌 검사)
                    let mut near = (f64::INFINITY, usize::MAX);
                    let mut desk = f64::INFINITY;
                    for (g, bb) in &self.info.arm_geoms {
                        let ab = self.rig.arm_box(*g, bb);
                        let pn = &self.info.pname[*g];
                        if !(pn.starts_with("gripper") || pn.starts_with("moving_jaw")) {
                            continue;
                        }
                        desk = desk.min(ab.0[2] - kin::DESK_Z);
                        for i in (0..n_obj).filter(|&i| Some(i) != tgt_scene) {
                            let d2 = box_dist(&ab, &self.rig.obj_box(i));
                            if d2 < near.0 {
                                near = (d2, i);
                            }
                        }
                    }
                    // 닿은 것: 같은 쌍 · 부위는 한 줄에 개수로
                    let mut touching: Vec<(String, usize)> = vec![];
                    for c in self.rig.contacts().iter().filter(|c| matches!(self.info.kind(c.a, c.b), "arm-object" | "arm-desk")) {
                        let l = match self.info.obj(c.a).or(self.info.obj(c.b)) {
                            Some(i) => format!("{} / {} ({})", self.info.pname[c.a], self.info.pname[c.b], self.rig.part_of(i, c.pos)),
                            None => format!("{} / {}", self.info.pname[c.a], self.info.pname[c.b]),
                        };
                        match touching.iter_mut().find(|x| x.0 == l) {
                            Some(x) => x.1 += 1,
                            None => touching.push((l, 1)),
                        }
                    }
                    let touching: Vec<String> = touching.into_iter().map(|(l, n)| if n > 1 { format!("{l} x{n}") } else { l }).collect();
                    let near_txt = (near.1 != usize::MAX).then(|| json!([format!("o{}:{}", near.1, self.info.names[near.1]), r1(near.0 * 1000.0)]));
                    j["clearance"] = match &tg {
                        Tg::Scene(_) => json!({"gripper_above_desk_mm": r1(desk * 1000.0), "touching_at_grasp_pose": touching, "nearest_other": near_txt}),
                        // 기억 물체: 이웃은 다른 기억 물체(실물 팔이 아는 것), 시뮬 정답과의 비교는 따로
                        Tg::Mem(k) => {
                            let mut nm = (f64::INFINITY, String::new());
                            for (g, bb) in &self.info.arm_geoms {
                                let pn = &self.info.pname[*g];
                                if !(pn.starts_with("gripper") || pn.starts_with("moving_jaw")) {
                                    continue;
                                }
                                let ab = self.rig.arm_box(*g, bb);
                                for (_, m) in self.mem.iter().enumerate().filter(|x| x.0 != *k) {
                                    let d2 = box_dist(&ab, &(m.shape.lo, m.shape.hi));
                                    if d2 < nm.0 {
                                        nm = (d2, format!("{}:{}", m.id, m.name));
                                    }
                                }
                            }
                            json!({"gripper_above_desk_mm": r1(desk * 1000.0), "nearest_other": nm.0.is_finite().then(|| json!([nm.1, r1(nm.0 * 1000.0)])),
                                "sim_truth": {"note": "checked against the sim's true objects, which the real arm does not have", "touching_at_grasp_pose": touching, "nearest_object": near_txt}})
                        }
                    };
                }
                d.id = id.clone();
                self.grasps.push(d);
            } else {
                self.grasps.push(Decl { id: id.clone(), tip: [f64::NAN; 3], u: [0.0; 3], approach: None, width: None });
            }
            if k < n_out {
                let mut o = serde_json::Map::new();
                o.insert("id".into(), json!(id));
                o.append(j.as_object_mut().unwrap());
                out.push(Value::Object(o));
            }
        }
        self.rig.load(&self.cur);
        let found = self.grasps.len();
        let reachable = self.grasps.iter().filter(|d| d.tip[0].is_finite()).count();
        Ok(json!({"target": name, "source": src, "physics_checked_on": ph_idx.map(|i| format!("o{i}:{} collision model", self.info.names[i])),
            "max_open_mm": r1(jaw.max_open * 1000.0), "jaw": {"fixed_thick_mm": r1(jaw.thick_f * 1000.0), "moving_thick_mm": r1(jaw.thick_m * 1000.0), "pad_width_mm": r1(2.0 * jaw.half_w * 1000.0), "tip_to_fingertip_mm": r1(jaw.below * 1000.0), "pad_above_tip_mm": r1(jaw.len * 1000.0), "margin_mm": r1(geom::GRIP_MARGIN * 1000.0)},
            "mass_kg": r3(mass_used), "mass_known": mass.is_some(), "com_mm": mm3(com_w),
            "tried": found + why.iter().map(|x| x.1).sum::<usize>(), "fit": found, "reachable": reachable,
            "rejected": why.iter().map(|x| json!([x.0, x.1])).collect::<Vec<_>>(),
            "candidates": out,
            "use": "tip_mm = gripperframe (the inner face of the fixed pad); close_dir points from the fixed jaw to the moving jaw; q_deg has the gripper open; put \"goal\":{\"grasp\":\"g<k>\"} in run for reports and hints relative to this grasp",
            "wall_ms": r1(wall.elapsed().as_secs_f64() * 1000.0)}))
    }

    /// probe: 반직선(from_mm + dir 또는 to_mm)이 닿는 물체 면: 메쉬(진짜) · 물리 모양, 부위, 책상
    fn probe_cmd(&self, a: &Value) -> Result<Value, String> {
        let v3 = |k: &str| a.get(k).and_then(|x| serde_json::from_value::<[f64; 3]>(x.clone()).ok());
        let o = v3("from_mm").ok_or("probe: from_mm [x, y, z] and dir [dx, dy, dz] or to_mm")?.map(|x| x / 1000.0);
        let d = match (v3("dir"), v3("to_mm")) {
            (Some(d), _) => kin::unit(d),
            (None, Some(p)) => kin::unit(kin::sub(p.map(|x| x / 1000.0), o)),
            _ => return Err("probe: dir or to_mm".into()),
        };
        let mut hits: Vec<(f64, Value)> = vec![];
        for i in 0..self.info.obj_body.len() {
            let g = &self.info.geo[i];
            let (r, t) = self.rig.obj_tf(i);
            let (oo, dd) = (kin::mtv(&r, kin::sub(o, t)), kin::mtv(&r, d));
            let one = |h: Option<(f64, V3)>, phys: bool| -> Option<(f64, Value)> {
                let (s, n) = h?;
                let po = kin::add(oo, kin::scale(dd, s));
                let part = if phys { g.ms.part(po, Some(&g.ps)) } else { g.ms.part(po, None) };
                Some((s, json!({"dist_mm": r1(s * 1000.0), "pos_mm": mm3(kin::add(o, kin::scale(d, s))), "normal": kin::mv(&r, n).map(r3), "part": part})))
            };
            let (m, p) = (one(g.mesh.ray(oo, dd), false), one(g.phys.ray(oo, dd), true));
            if m.is_some() || p.is_some() {
                let s = m.as_ref().map_or(f64::INFINITY, |x| x.0).min(p.as_ref().map_or(f64::INFINITY, |x| x.0));
                hits.push((s, json!({"object": format!("o{i}:{}", self.info.names[i]), "mesh": m.map(|x| x.1), "physics": p.map(|x| x.1)})));
            }
        }
        for mo in &self.mem {
            if let Some((s, n)) = mo.geo.ray(o, d) {
                let po = kin::add(o, kin::scale(d, s));
                hits.push((s, json!({"object": format!("{}:{}", mo.id, mo.name), "memory_mesh": {"dist_mm": r1(s * 1000.0), "pos_mm": mm3(po), "normal": n.map(r3), "part": mo.shape.part(po, None)}})));
            }
        }
        if d[2] < -1e-9 {
            let s = (kin::DESK_Z - o[2]) / d[2];
            if s > 0.0 {
                hits.push((s, json!({"object": "desk", "dist_mm": r1(s * 1000.0), "pos_mm": mm3(kin::add(o, kin::scale(d, s)))})));
            }
        }
        hits.sort_by(|a, b| a.0.total_cmp(&b.0));
        Ok(json!({"from_mm": mm3(o), "dir": d.map(r3), "hits": hits.into_iter().map(|x| x.1).collect::<Vec<_>>()}))
    }

    /// reach: 집게 기준점을 그 점에 둘 수 있는 닫는 축(가로 30° 마다 또는 close_dir)과 그때 기울기 · 관절
    fn reach_cmd(&self, a: &Value) -> Result<Value, String> {
        let p: V3 = a.get("xyz_mm").and_then(|x| serde_json::from_value::<[f64; 3]>(x.clone()).ok()).ok_or("reach: xyz_mm [x, y, z]")?.map(|x| x / 1000.0);
        let dirs: Vec<V3> = match a.get("close_dir").and_then(|x| serde_json::from_value::<[f64; 3]>(x.clone()).ok()) {
            Some(u) => vec![kin::unit(u)],
            None => (0..12).map(|k| (k as f64 * 30.0).to_radians()).map(|b| [b.cos(), b.sin(), 0.0]).collect(),
        };
        let cur5 = [self.cur.target[0], self.cur.target[1], self.cur.target[2], self.cur.target[3], self.cur.target[4]];
        let mut seeds = vec![cur5];
        seeds.extend(self.robot.reach_seeds(p, [-0.3, 0.6, 1.2]).into_iter().map(|x| x.1));
        let (robot, c_tcp, g5) = (&self.robot, self.info.jaw.c_tcp, self.cur.target[5]);
        let want_tilt = a.get("tilt_deg").and_then(Value::as_f64);
        let rows: Vec<Value> = dirs
            .par_iter()
            .map(|u| {
                let b = r1(u[1].atan2(u[0]).to_degrees());
                match ik_pinch(robot, c_tcp, p, *u, &seeds, want_tilt) {
                    Some((q5, _)) => {
                        let q = [q5[0], q5[1], q5[2], q5[3], q5[4], g5];
                        let ax = kin::col(&robot.tcp(&q).r, 0);
                        json!({"close_dir_deg": b, "tilt_deg": r1((-ax[2]).clamp(-1.0, 1.0).acos().to_degrees()), "approach": ax.map(r3), "q_deg": degs(&q)})
                    }
                    None => {
                        // 왜 안 되나: 같은 x, y 에서 위아래 5 mm 씩 150 mm 까지 풀리는 가장 가까운 높이
                        let near = (1..=30).flat_map(|k| [k as f64 * 0.005, -(k as f64) * 0.005]).find(|dz| p[2] + dz > kin::DESK_Z && ik_pinch(robot, c_tcp, kin::add(p, [0.0, 0.0, *dz]), *u, &seeds, want_tilt).is_some());
                        match near {
                            Some(dz) => json!({"close_dir_deg": b, "reach": false, "why": "joint limits at this height (wrist flex usually)", "nearest_z_mm": r1((p[2] + dz) * 1000.0)}),
                            None => json!({"close_dir_deg": b, "reach": false, "why": "no reachable height within 150 mm at this x, y with this closing direction and tilt; try another close_dir, tilt or point"}),
                        }
                    }
                }
            })
            .collect();
        let sh = self.robot.body_index("shoulder").map_or([0.0; 3], |i| self.robot.frames(&[0.0; 6])[i].p);
        Ok(json!({"xyz_mm": mm3(p), "from_shoulder_mm": r1(kin::norm(kin::sub(p, sh)) * 1000.0), "reachable": rows.iter().filter(|r| r.get("q_deg").is_some()).count(), "by_close_dir": rows}))
    }

    fn info_json(&self) -> Value {
        let info = self.info;
        let jm = info.jaw.jaw;
        let mov_h: Vec<Value> = [20.0, 30.0, 40.0, 50.0, 60.0].iter().map(|w: &f64| json!({"width_mm": w, "above_tip_mm": r1(jm.moving_above_tip(w / 1000.0) * 1000.0)})).collect();
        let objs: Vec<Value> = (0..info.obj_body.len())
            .map(|i| {
                let s = &info.shape[i];
                let p = self.rest[i].0;
                let g = &info.geo[i];
                let jaw = info.jaw.jaw;
                let bc = self.rig.to_world(i, [g.ms.c[0], g.ms.c[1], g.ms.lo[2]]);
                let zg = (g.ps.hi[2] - (0.025f64).min(0.6 * (g.ps.hi[2] - g.ps.lo[2]))).max(g.ps.lo[2] + jaw.below + 0.003);
                let narrow = g.ps.widths(zg).0;
                let mut kind = vec![if g.ms.round { "round" } else { "not round" }];
                if g.ms.hollow.is_some() {
                    kind.push("open hollow");
                }
                if g.ms.handle.is_some() {
                    kind.push("handle");
                }
                json!({"id": i, "name": info.names[i], "center_mm": mm3(p), "long_axis_deg": r1(s.yaw.to_degrees()), "len_wid_h_mm": [r1(s.len * 1000.0), r1(s.wid * 1000.0), r1((s.top - s.bottom) * 1000.0)],
                    "top_z_mm": r1(s.top * 1000.0), "mass_kg": r3(info.mass[i]), "dist_mm": r1((p[0] * p[0] + p[1] * p[1]).sqrt() * 1000.0), "bearing_deg": r1(p[1].atan2(p[0]).to_degrees()),
                    "body_center_mm": [r1(bc[0] * 1000.0), r1(bc[1] * 1000.0)], "form": kind.join(", "), "narrowest_across_mm": r1(narrow * 1000.0), "fits_across_jaws": geom::margin_for(narrow, jaw.max_open).is_some()})
            })
            .collect();
        let liquid = info.liq.as_ref().map(|l| {
            let (v, desk, floor, _) = self.rig.liquid_count();
            json!({"particles": l.n, "radius_mm": r1(l.r * 1000.0), "source": l.src,
                "in_vessels": v.iter().map(|&(i, k)| json!({"id": i, "count": k})).collect::<Vec<_>>(), "on_desk": desk, "off_desk": floor,
                "model": "spheres pushed apart pairwise, colliding with every object's true mesh (vessel insides included) and the desk; objects are not pushed by the water",
                "report": "goal.pour_into <id> (and pour_min, share that must end inside, default 0.8) adds poured/spilled to the verdict and fails below it"})
        });
        json!({
            "liquid": liquid,
            "joints": SHORT, "joint_names": kin::JOINTS, "units": if self.deg { "deg" } else { "rad" },
            "range": info.range.iter().map(|r| [self.ang(r.0), self.ang(r.1)]).collect::<Vec<_>>(),
            "torque_limit_nm": info.frange, "vmax": self.angs(&self.vmax), "amax": self.angs(&self.amax),
            "rate_hz": phys::CMD_HZ, "physics_dt_s": 1.0 / phys::STEPS_PER_S as f64,
            "frame": "arm base: x forward, y left, z up (mm); desk top z = -15; tip = gripperframe site, approach = its x axis",
            "home_q": self.angs(&self.scene.q0), "home_tip_mm": mm3(self.robot.tcp(&self.scene.q0).p),
            "gripper": {"max_open_mm": r1(jm.max_open * 1000.0), "fixed_pad_thick_mm": r1(jm.thick_f * 1000.0), "moving_pad_thick_mm": r1(jm.thick_m * 1000.0), "pad_width_mm": r1(2.0 * jm.half_w * 1000.0),
                "tip_to_fingertip_mm": r1(jm.below * 1000.0), "pad_above_tip_mm": r1(jm.len * 1000.0), "grip_force_n": r1(info.jaw.force(0.3)), "pad_friction": info.jaw.mu,
                "moving_contact_above_tip_mm": mov_h,
                "tip": "gripperframe = the inner face of the fixed pad, 6 mm above the fingertip; the moving jaw closes toward it (close_dir in state and key rows)"},
            "objects": objs,
            "memory_objects": self.mem.iter().map(|m| json!({"id": m.id, "name": m.name, "body_center_mm": [r1(m.shape.c[0] * 1000.0), r1(m.shape.c[1] * 1000.0)], "top_z_mm": r1(m.shape.hi[2] * 1000.0), "scene_match": m.matched})).collect::<Vec<_>>(),
            "geometry": "per-object numbers: {\"cmd\":\"shape\",\"id\":i}; grasp candidates: {\"cmd\":\"grasps\",\"id\":i}; surface along a ray: probe; reachable closing axes at a point: reach",
            "sim_speed": {"physics_sim_s": r2(self.phys_sim), "physics_wall_s": r3(self.phys_wall), "realtime_x": r1(self.phys_sim / self.phys_wall.max(1e-9))},
        })
    }

    fn export_rows(&self, rows: &[[f64; 6]], path: Option<&str>) -> Result<Value, String> {
        let path = path.filter(|p| !p.is_empty() && *p != "true").map(PathBuf::from).unwrap_or_else(|| self.view.out.join("trajectory.json"));
        let (sc, k) = speed_check(&rows[0], &rows[1..], &self.vmax, &self.amax);
        // 실물 재생 형식: 속도 · 가속 한계를 넘는 열은 쓰지 않는다
        if k > 1.001 {
            return Err(format!("export: the commands exceed the speed limits ({}; {:.1}x too fast); nothing written", over_text(&sc), k));
        }
        let j = json!({"rate_hz": phys::CMD_HZ, "joints": kin::JOINTS, "units": "rad", "q_rad": rows.iter().map(|q| q.map(|x| (x * 1e5).round() / 1e5)).collect::<Vec<_>>()});
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
        }
        std::fs::write(&path, serde_json::to_string(&j).unwrap()).map_err(|e| e.to_string())?;
        Ok(json!({"path": path, "commands": rows.len(), "duration_s": r2(rows.len() as f64 * DT), "speed": sc, "note": "written only; running it on the real arm needs the user's confirmation"}))
    }

    /// move 의 시간 짜기: 관절마다 길이(duration · speed · joint_duration)와 늦춤(joint_delay), 모양(profile) → 50 Hz 열
    pub(super) fn timed(&self, a: &Value, from: &[f64; 6], to: &[f64; 6], deg: bool) -> Result<Vec<[f64; 6]>, String> {
        let prof = a.get("profile").and_then(Value::as_str).unwrap_or("minjerk");
        let peak = match prof {
            "minjerk" => 1.875,
            "cubic" => 1.5,
            "linear" => 1.0,
            _ => return Err(format!("profile {prof}: minjerk · cubic · linear")),
        };
        let conv = |x: f64| if deg { x.to_radians() } else { x };
        let speed = a.get("speed").and_then(Value::as_f64).map(conv);
        let dur = a.get("duration").and_then(Value::as_f64);
        let per = |k: &str| -> Result<[Option<f64>; 6], String> {
            let mut o = [None; 6];
            if let Some(Value::Object(m)) = a.get(k) {
                for (n, x) in m {
                    o[joint_index(n).ok_or(format!("{k}: joint {n}"))?] = x.as_f64();
                }
            }
            Ok(o)
        };
        let (pd, pdel) = (per("joint_duration")?, per("joint_delay")?);
        let mut t = [0.0; 6];
        for j in 0..6 {
            let dist = (to[j] - from[j]).abs();
            let auto = peak * dist / speed.unwrap_or(self.vmax[j] * 0.5);
            t[j] = pd[j].or(dur).unwrap_or(auto);
        }
        if pd.iter().all(|x| x.is_none()) && dur.is_none() {
            let m = t.iter().copied().fold(0.0, f64::max).max(0.1);
            t = [m; 6];
        }
        let mut d0 = pdel.map(|x| x.unwrap_or(0.0).max(0.0));
        // 속도 · 가속 한계: 넘으면 시간 전체를 그만큼 늘린다(늘 켜짐)
        let mut rows = self.timed_rows(prof, from, to, &t, &d0);
        for _ in 0..6 {
            let (_, k) = speed_check(from, &rows, &self.vmax, &self.amax);
            if k <= 1.0 {
                break;
            }
            t = t.map(|x| x * k * 1.02);
            d0 = d0.map(|x| x * k * 1.02);
            rows = self.timed_rows(prof, from, to, &t, &d0);
        }
        Ok(rows)
    }

    fn timed_rows(&self, prof: &str, from: &[f64; 6], to: &[f64; 6], t: &[f64; 6], d0: &[f64; 6]) -> Vec<[f64; 6]> {
        let total = (0..6).map(|j| d0[j] + t[j]).fold(0.0, f64::max).max(DT);
        let n = (total / DT).round().max(1.0) as usize;
        (1..=n)
            .map(|i| {
                let x = i as f64 * DT;
                std::array::from_fn(|j| {
                    let s = if t[j] <= 0.0 { 1.0 } else { ((x - d0[j]) / t[j]).clamp(0.0, 1.0) };
                    let e = match prof {
                        "minjerk" => s * s * s * (10.0 - 15.0 * s + 6.0 * s * s),
                        "cubic" => s * s * (3.0 - 2.0 * s),
                        _ => s,
                    };
                    from[j] + (to[j] - from[j]) * e
                })
            })
            .collect()
    }

    /// 한 걸음 움직임(move · grip · wait · moveto): 50 Hz 열을 q50 프로그램으로 지금 상태에서 돌리고 세션 상태로
    fn step_run(&mut self, a: &Value, cmds: Vec<[f64; 6]>, label: &str) -> Result<Value, String> {
        // 명령 열은 라디안 그대로 넘긴다(도 0.1 반올림 없이)
        let mut b = a.clone();
        b["units"] = json!("rad");
        let hold = (a.get("hold_s").and_then(Value::as_f64).unwrap_or(0.0) / DT).round() as usize;
        let last = *cmds.last().unwrap_or(&self.cur.target);
        let mut all = cmds;
        all.extend(std::iter::repeat_n(last, hold));
        let n = all.len();
        b["q50"] = json!(all);
        b["labels"] = json!([{"t": n as f64 * DT, "label": label}]);
        b.as_object_mut().unwrap().remove("keys");
        if b.get("level").is_none() {
            b["level"] = json!(3);
        }
        self.run(&b, "current", true)
    }

    pub(super) fn cmd(&mut self, a: &Value) -> Value {
        let c = a.get("cmd").and_then(Value::as_str).unwrap_or("");
        let r: Result<Value, String> = (|| match fields_of(c) {
            Some(f) => known(a, c, &f),
            None => Err(format!("unknown cmd {c:?}; commands: {}", CMDS.iter().map(|x| x.0).collect::<Vec<_>>().join(" "))),
        })()
        .and_then(|_| match c {
            "info" => Ok(self.info_json()),
            "state" => Ok(self.state(a)),
            "run" => self.run(a, "reset", a.get("commit").and_then(Value::as_bool) == Some(true)),
            "solve" => self.solve_cmd(a),
            "robust" => self.robust_cmd(a),
            "draft" => self.draft_cmd(a),
            "traj" => self.run(a, "current", true),
            "move" => {
                let deg = self.units_deg(a);
                let from = self.cur.target;
                let rel = a.get("dq").is_some();
                let to = joints(a.get("q").or(a.get("dq")).ok_or("move: q or dq")?, &from, rel, deg)?;
                let cmds = self.timed(a, &from, &to, deg)?;
                self.step_run(a, cmds, "move")
            }
            "grip" => {
                let deg = self.units_deg(a);
                let to = match a.get("to") {
                    Some(Value::String(s)) if s == "open" => GRIP_RANGE.1,
                    // 닫기: 끝까지 명령하고, 물체에 막히면 실행기가 닿은 틈 − SQUEEZE 로 조인 뒤 HOLD_FRAC 힘으로 쥔다
                    Some(Value::String(s)) if s == "close" => GRIP_RANGE.0,
                    Some(Value::Number(n)) => n.as_f64().map(|x| if deg { x.to_radians() } else { x }).unwrap(),
                    _ => return Err("grip: to = \"open\", \"close\" (closes until the jaws meet the object, squeezes 2.5 mm, then holds at half the servo torque) or an angle".into()),
                };
                let from = self.cur.target;
                let mut q = from;
                q[5] = to;
                let mut b = a.clone();
                if b.get("duration").is_none() && b.get("speed").is_none() {
                    b["duration"] = json!(0.6);
                }
                if b.get("hold_s").is_none() {
                    b["hold_s"] = json!(0.2);
                }
                let cmds = self.timed(&b, &from, &q, deg)?;
                self.step_run(&b, cmds, "grip")
            }
            "wait" => {
                let n = (a.get("s").and_then(Value::as_f64).unwrap_or(0.5) / DT).round().max(1.0) as usize;
                let t = self.cur.target;
                self.step_run(a, vec![t; n], "wait")
            }
            "moveto" => self.moveto(a),
            "shape" => self.shape_cmd(a),
            "grasps" => self.grasps_cmd(a),
            "probe" => self.probe_cmd(a),
            "reach" => self.reach_cmd(a),
            "fk" => {
                let deg = self.units_deg(a);
                let q = joints(a.get("q").unwrap_or(&Value::Null), &self.rig.q(), false, deg)?;
                let t = self.robot.tcp(&q);
                Ok(json!({"q": self.angs(&q), "tip_mm": mm3(t.p), "approach": kin::col(&t.r, 0).map(r3), "links": self.links(&q)}))
            }
            "look" => {
                self.n_look += 1;
                let name = a.get("name").and_then(Value::as_str).map(String::from).unwrap_or_else(|| format!("look{:03}", self.n_look));
                let cams = cam_of(a, "both", true);
                let v = self.view.shoot(&self.rig, &cams, &name)?;
                Ok(json!({"t": r2(self.t), "images": v}))
            }
            "replay" => self.replay(a),
            "sheet" => {
                let files: Vec<PathBuf> = a.get("images").and_then(Value::as_array).map(|v| v.iter().filter_map(|x| x.as_str().map(PathBuf::from)).collect()).unwrap_or_default();
                let out = a.get("out").and_then(Value::as_str).map(PathBuf::from).unwrap_or_else(|| self.view.out.join("sheet.png"));
                let (w, h) = make_sheet(&files, a.get("cols").and_then(Value::as_u64).unwrap_or(4) as usize, a.get("scale").and_then(Value::as_f64).unwrap_or(0.5), &out)?;
                Ok(json!({"png": out, "size": [w, h]}))
            }
            "reset" => {
                self.reset();
                Ok(self.state(a))
            }
            "undo" => {
                let n = a.get("n").and_then(Value::as_u64).unwrap_or(1) as usize;
                if n == 0 || n > self.undo.len() {
                    return Err(format!("{} moves can be undone", self.undo.len()));
                }
                let (s, t, l) = self.undo[self.undo.len() - n].clone();
                self.undo.truncate(self.undo.len() - n);
                (self.cur, self.t) = (s, t);
                self.log.truncate(l);
                self.rig.load(&self.cur);
                Ok(self.state(a))
            }
            "mark" => {
                let n = a.get("name").and_then(Value::as_str).unwrap_or("m").to_string();
                self.marks.insert(n.clone(), (self.cur.clone(), self.t, self.log.len()));
                Ok(json!({"mark": n, "t": r2(self.t)}))
            }
            "restore" => {
                let n = a.get("name").and_then(Value::as_str).unwrap_or("m");
                let (s, t, l) = self.marks.get(n).cloned().ok_or(format!("mark {n} not found"))?;
                self.undo.push((self.cur.clone(), self.t, self.log.len()));
                (self.cur, self.t) = (s, t);
                self.log.truncate(l);
                self.rig.load(&self.cur);
                Ok(self.state(a))
            }
            "export" => {
                let path = a.get("path").and_then(Value::as_str);
                if a.get("run").and_then(Value::as_str) == Some("last") {
                    let r = self.last.as_ref().ok_or("export: no run yet; send a run first")?;
                    if !r.ok {
                        return Err("export: the last run failed; only an OK run can be exported (fix it with solve, run it again, then export)".into());
                    }
                    let rows = [&[r.start.target][..], &r.prog.cmds[..]].concat();
                    return self.export_rows(&rows, path);
                }
                let from = match a.get("from").and_then(Value::as_str) {
                    None | Some("reset") => 0,
                    Some(m) => self.marks.get(m).map(|x| x.2 - 1).ok_or(format!("mark {m} not found"))?,
                };
                self.export_rows(&self.log[from..], path)
            }
            "config" => {
                if let Some(u) = a.get("units").and_then(Value::as_str) {
                    self.deg = u != "rad";
                }
                let deg = self.deg;
                if let Some(v) = a.get("vmax") {
                    self.vmax = joints(v, &self.vmax, false, deg)?;
                }
                if let Some(v) = a.get("amax") {
                    self.amax = joints(v, &self.amax, false, deg)?;
                }
                Ok(json!({"units": if self.deg { "deg" } else { "rad" }, "vmax": self.angs(&self.vmax), "amax": self.angs(&self.amax)}))
            }
            _ => unreachable!(),
        });
        let mut j = r.unwrap_or_else(|e| json!({"ok": false, "error": e}));
        if j.get("ok").is_none() {
            j["ok"] = json!(true);
        }
        j["cmd"] = json!(c);
        j
    }

    /// 집게 기준점 자리 IK(요청 때만): 지금 자세 · 앞 · 뒤(받침 위로 넘김) 씨앗 가운데 지금 자세에서 가장 덜 도는 해
    pub(super) fn moveto(&mut self, a: &Value) -> Result<Value, String> {
        let p: V3 = a.get("xyz_mm").and_then(|x| serde_json::from_value::<[f64; 3]>(x.clone()).ok()).ok_or("moveto: xyz_mm [x, y, z]")?.map(|x| x / 1000.0);
        let appr = a.get("approach").and_then(|x| serde_json::from_value::<[f64; 3]>(x.clone()).ok());
        let cur = self.cur.target;
        let mut seeds = vec![("current", [cur[0], cur[1], cur[2], cur[3], cur[4]])];
        seeds.extend(self.robot.reach_seeds(p, [-0.3, 0.6, 1.2]));
        let mut best: Option<(&str, [f64; 5], f64, f64)> = None;
        for (n, s) in &seeds {
            let sol = match appr {
                Some(v) => self.robot.tcp_ik(p, v, s),
                None => self.robot.tcp_ik_free(p, s),
            };
            if let Some((q, e)) = sol {
                let cost: f64 = (0..5).map(|j| (q[j] - cur[j]).abs()).sum();
                if best.is_none_or(|b| cost < b.3) {
                    best = Some((n, q, e, cost));
                }
            }
        }
        let Some((seed, q5, err, _)) = best else {
            let sh = self.robot.body_index("shoulder").map_or([0.0; 3], |i| self.robot.frames(&[0.0; 6])[i].p);
            return Err(format!("no IK solution inside the joint limits for that point/approach ({:.0} mm from the shoulder)", kin::norm(kin::sub(p, sh)) * 1000.0));
        };
        let to = [q5[0], q5[1], q5[2], q5[3], q5[4], cur[5]];
        let ik = json!({"q": self.angs(&to), "seed": seed, "err_mm": r1(err * 1000.0), "tip_mm": mm3(self.robot.tcp(&to).p)});
        if a.get("dry").and_then(Value::as_bool) == Some(true) {
            return Ok(json!({"ik": ik}));
        }
        let deg = self.units_deg(a);
        let cmds = self.timed(a, &cur, &to, deg)?;
        let mut j = self.step_run(a, cmds, "moveto")?;
        j["ik"] = ik;
        Ok(j)
    }
}

/// 프로그램 사본에 키 덮어쓰기: {라벨: {q | dq | dq_key | t | dt}}. dq_key = 그 키 값에 더함
pub(super) fn patch(base: &Value, keys: &Value) -> Result<Value, String> {
    let mut b = base.clone();
    b.as_object_mut().map(|m| {
        m.remove("variants");
        m.remove("sweep");
    });
    let Some(over) = keys.as_object() else { return Ok(b) };
    let ks = b.get_mut("keys").and_then(Value::as_array_mut).ok_or("variants need a keys program")?;
    for (label, ch) in over {
        let k = ks.iter_mut().find(|k| k.get("label").and_then(Value::as_str) == Some(label)).ok_or(format!("no key labelled {label}"))?;
        for (f, v) in ch.as_object().ok_or("variant key change must be an object")? {
            match f.as_str() {
                "dq_key" => {
                    let q = k.get_mut("q").ok_or(format!("{label}: dq_key needs q in the key"))?;
                    for (jn, d) in v.as_object().ok_or("dq_key: {joint: delta}")? {
                        let j = joint_index(jn).ok_or(format!("joint {jn}"))?;
                        let d = d.as_f64().unwrap_or(0.0);
                        match q {
                            Value::Array(arr) => {
                                let x = arr.get(j).and_then(Value::as_f64).ok_or(format!("{label}: q[{j}] missing"))?;
                                arr[j] = json!(x + d);
                            }
                            Value::Object(m) => {
                                let key = m.keys().find(|n| joint_index(n) == Some(j)).cloned().ok_or(format!("{label}: q has no {jn}"))?;
                                let x = m[&key].as_f64().unwrap_or(0.0);
                                m.insert(key, json!(x + d));
                            }
                            _ => return Err("q must be array or object".into()),
                        }
                    }
                }
                "q" => {
                    if let (Some(Value::Array(arr)), Some(m)) = (k.get_mut("q"), v.as_object()) {
                        for (jn, x) in m {
                            let j = joint_index(jn).ok_or(format!("joint {jn}"))?;
                            arr[j] = x.clone();
                        }
                    } else {
                        k["q"] = v.clone();
                    }
                }
                _ => k[f] = v.clone(),
            }
        }
    }
    Ok(b)
}

/// 한 줄(객체 또는 배열) → 답 한 줄
pub(super) fn line(s: &mut Sess, l: &str, quit: &mut bool) -> Option<String> {
    let l = l.trim();
    if l.is_empty() || l.starts_with('#') {
        return None;
    }
    let v: Value = match serde_json::from_str(l) {
        Ok(v) => v,
        Err(e) => return Some(json!({"ok": false, "error": format!("JSON: {e}")}).to_string()),
    };
    s.refresh_mem();
    let mut one = |a: &Value| -> Value {
        if a.get("cmd").and_then(Value::as_str) == Some("quit") {
            *quit = true;
            return json!({"ok": true, "cmd": "quit"});
        }
        s.cmd(a)
    };
    let out = match &v {
        Value::Array(cs) => {
            let mut out = vec![];
            for a in cs {
                let r = one(a);
                let stop = r.get("ok") == Some(&json!(false)) && a.get("continue_on_error") != Some(&json!(true));
                out.push(r);
                if stop {
                    break;
                }
            }
            json!(out)
        }
        a => one(a),
    };
    Some(out.to_string())
}
