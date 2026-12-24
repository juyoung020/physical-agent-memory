//! 그리기 · 생중계: 손목 · 둘러보는 카메라 사진, 뷰어 스트림, 사진 모음판.
use super::*;

/// 밖 카메라 자세(MuJoCo 틀: x 오른쪽, y 위, z 뒤): eye 에서 at 을 보고 위쪽은 세계 z
fn look_at(eye: V3, at: V3) -> Pose {
    let f = kin::unit(kin::sub(at, eye));
    let x = kin::unit(kin::cross(f, [0.0, 0.0, 1.0]));
    let y = kin::cross(x, f);
    let z = kin::scale(f, -1.0);
    Pose { p: eye, r: [[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]] }
}

fn jet(t: f64) -> [u8; 3] {
    let c = |x: f64| ((1.5 - x.abs()).clamp(0.0, 1.0) * 255.0) as u8;
    [c(4.0 * t - 3.0), c(4.0 * t - 2.0), c(4.0 * t - 1.0)]
}

/// 그리기 쪽 묶음(렌더러는 처음 쓸 때 만든다)
pub(super) struct View<'m> {
    pub(super) robot: Robot,
    pub(super) robot_xml: PathBuf,
    pub(super) scene: &'m sim::Scene,
    pub(super) rd: Option<sim::Renderer>,
    pub(super) grip_mask: Option<grip::Grip>,
    pub(super) stream: Option<Writer>,
    pub(super) stream_speed: f64,
    pub(super) stream_t0: Option<(Instant, f64)>,
    pub(super) seq: u64,
    pub(super) out: PathBuf,
    /// 뷰어 기억 폴더의 liquid.json(--view 일 때): 생중계 장면마다 물 알갱이 위치를 쓴다, 뷰어가 읽어 그린다
    pub(super) liquid_file: Option<PathBuf>,
}

/// 물 알갱이 위치를 뷰어용 JSON 으로(임시 파일에 쓰고 바꿔 넣어 반쯤 쓴 파일을 읽지 않게): {t, r_mm, p: [x, y, z mm …]}
pub(super) fn write_liquid(path: &Path, t: f64, r: f64, st: &[f64]) {
    let p: Vec<i64> = st.chunks(6).flat_map(|c| [c[0], c[1], c[2]]).map(|x| (x * 10000.0).round() as i64).collect();
    let j = json!({"t": r2(t), "r_mm": r1(r * 1000.0), "scale": 0.1, "p": p});
    if let Some(d) = path.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    let tmp = path.with_extension("json.tmp");
    if std::fs::write(&tmp, j.to_string()).is_ok() {
        let _ = std::fs::rename(&tmp, path);
    }
}

/// 보기 선택: 카메라("wrist" · "over"), 밖 카메라 자리, 깊이 붙이기
#[derive(Clone)]
pub(super) struct Cam {
    pub(super) name: String,
    eye: V3,
    pub(super) at: V3,
    fov: f64,
    pub(super) depth: bool,
}

pub(super) fn cam_of(a: &Value, default: &str, depth: bool) -> Vec<Cam> {
    let v3 = |k: &str, d: V3| -> V3 { a.get(k).and_then(|x| serde_json::from_value::<[f64; 3]>(x.clone()).ok()).unwrap_or(d) };
    let c = a.get("cam").and_then(Value::as_str).unwrap_or(default);
    let names: Vec<&str> = if c == "both" { vec!["wrist", "over"] } else { vec![c] };
    names
        .into_iter()
        .map(|n| Cam {
            name: n.to_string(),
            eye: v3("eye_mm", OVER_EYE).map(|x| x / 1000.0),
            at: v3("at_mm", OVER_AT).map(|x| x / 1000.0),
            fov: a.get("fov_deg").and_then(Value::as_f64).unwrap_or(OVER_FOV),
            depth: a.get("depth").and_then(Value::as_bool).unwrap_or(depth),
        })
        .collect()
}

impl<'m> View<'m> {
    fn render(&mut self, rig: &Rig, c: &Cam) -> Result<(sim::Shot, Pose, kin::Intr), String> {
        if c.name != "wrist" && c.name != "over" {
            return Err(format!("cam {}: wrist · over · both", c.name));
        }
        let q = rig.q();
        let objs = rig.deltas();
        let (pose, intr) = if c.name == "wrist" { (self.robot.camera(&q), self.robot.intrinsics(640, 480)) } else { (look_at(c.eye, c.at), kin::Intr::new(640, 480, c.fov)) };
        if self.rd.is_none() {
            let mut rd = sim::Renderer::new(&self.robot_xml, 640, 480)?;
            rd.prepare(&self.robot, self.scene);
            self.rd = Some(rd);
        }
        let rd = self.rd.as_mut().unwrap();
        rd.submit_from(&self.robot, self.scene, &q, &objs, &pose, &intr);
        Ok((rd.finish(), pose, intr))
    }

    /// 사진 한 장(RGB | 깊이 색) 저장, 보이는 물체 화소 자리
    pub(super) fn shoot(&mut self, rig: &Rig, cams: &[Cam], name: &str) -> Result<Vec<Value>, String> {
        std::fs::create_dir_all(&self.out).map_err(|e| e.to_string())?;
        let mut out = vec![];
        for c in cams {
            let (shot, pose, intr) = self.render(rig, c)?;
            let w = if c.depth { 1280 } else { 640 };
            let mut img = vec![0u8; w * 480 * 3];
            for y in 0..480 {
                img[y * w * 3..y * w * 3 + 640 * 3].copy_from_slice(&shot.rgb[y * 640 * 3..(y + 1) * 640 * 3]);
                if c.depth {
                    for x in 0..640 {
                        let d = shot.depth_mm[y * 640 + x];
                        let col = if d == 0 { [0, 0, 0] } else { jet(1.0 - ((d as f64 - 100.0) / 1100.0).clamp(0.0, 1.0)) };
                        img[(y * w + 640 + x) * 3..(y * w + 641 + x) * 3].copy_from_slice(&col);
                    }
                }
            }
            let path = self.out.join(format!("{name}_{}.png", c.name));
            image::save_buffer(&path, &img, w as u32, 480, image::ExtendedColorType::Rgb8).map_err(|e| e.to_string())?;
            let mut vis = vec![];
            for i in 0..rig.info.obj_body.len() {
                let p = rig.obj_pose(i).0;
                if let Some((u, v, z)) = intr.project(&pose, p) {
                    if (0.0..640.0).contains(&u) && (0.0..480.0).contains(&v) {
                        vis.push(json!({"id": i, "px": [u.round(), v.round()], "dist_mm": r1(z * 1000.0), "depth_at_px_mm": shot.depth_mm[v as usize * 640 + u as usize]}));
                    }
                }
            }
            let mut sorted: Vec<u16> = shot.depth_mm.iter().copied().filter(|&d| d > 0).collect();
            sorted.sort_unstable();
            out.push(json!({"cam": c.name, "png": path, "layout": if c.depth { "rgb | depth (red near, blue far, 0.1-1.2 m)" } else { "rgb" },
                "depth_mm": {"center": shot.depth_mm[240 * 640 + 320], "min": sorted.first(), "median": sorted.get(sorted.len() / 2)}, "objects_in_view": vis}));
        }
        Ok(out)
    }

    /// 시뮬 시각대로(배속 stream_speed) 보내 사람이 제 속도로 본다
    fn pace(&mut self, t: f64) {
        if self.stream_speed > 0.0 {
            let (w0, t0) = *self.stream_t0.get_or_insert((Instant::now(), t));
            let due = (t - t0) / self.stream_speed;
            let now = w0.elapsed().as_secs_f64();
            if due > now {
                std::thread::sleep(std::time::Duration::from_secs_f64((due - now).min(1.0)));
            } else if now - due > 0.5 || t < t0 {
                self.stream_t0 = Some((Instant::now(), t));
            }
        }
    }

    /// 관절 블록(명령마다, 50 Hz): 뷰어 팔이 물리 궤적을 장면 사이에도 따라감
    pub(super) fn push_arm(&mut self, rig: &Rig, t: f64) {
        if self.stream.is_none() {
            return;
        }
        self.pace(t);
        if !self.stream.as_ref().unwrap().push(OutFrame::arm(t, crate::stream_joints(&self.robot, &rig.q()))) {
            self.stream = None;
        }
    }

    pub(super) fn push_stream(&mut self, rig: &Rig, t: f64, held_id: Option<usize>) {
        if self.stream.is_none() {
            return;
        }
        let q = rig.q();
        let wrist = Cam { name: "wrist".into(), eye: OVER_EYE, at: OVER_AT, fov: OVER_FOV, depth: true };
        let Ok((shot, cam, intr)) = self.render(rig, &wrist) else { return };
        let d = rig.deltas();
        let hd = held_id.map(|i| held::Held::sim(i, &cam, self.scene.objs[i].center, self.scene.objs[i].extent, d[i].as_ref()));
        let mut depth = shot.depth_mm;
        if let Some(g) = &self.grip_mask {
            g.clear(&self.robot, &q, &intr, &mut depth);
        }
        if let Some(h) = &hd {
            h.clear(&intr, &mut depth);
        }
        self.seq += 1;
        let f = OutFrame {
            seq: self.seq,
            t,
            pose: crate::opencv_pose(&cam),
            fx: intr.f,
            fy: intr.fy,
            cx: intr.cx - 0.5,
            cy: intr.cy - 0.5,
            width: 640,
            height: 480,
            color: shot.rgb,
            color_is_rgb: true,
            flags: slam::stream::GRAVITY,
            joints: crate::stream_joints(&self.robot, &q),
            grasp: hd.map(|h| h.grasp),
            depth_per_m: 1000.0,
            depth: depth.into(),
            self_mask: self.grip_mask.as_ref().map(|g| g.bits(&self.robot, &q, &intr)).unwrap_or_default(),
            ..Default::default()
        };
        if let (Some(lf), Some(l)) = (&self.liquid_file, &rig.info.liq) {
            write_liquid(lf, t, l.r, &rig.liq);
        }
        if !self.stream.as_ref().unwrap().push(f) {
            eprintln!("drive: 스트림 받는 쪽이 닫힘, 생중계 끔");
            self.stream = None;
        }
    }
}

/// 두 패드가 같은 물체에 닿고 그 물체가 책상에서 떨어져 있으면 그 물체(스트림 머리의 쥔 물체)
pub(super) fn held_now(rig: &Rig) -> Option<usize> {
    let info = rig.info;
    let mut pad = [None, None];
    let mut desk = vec![false; info.obj_body.len()];
    for c in rig.contacts() {
        for k in 0..2 {
            if c.a == info.pads[k] {
                pad[k] = info.obj(c.b).or(pad[k]);
            }
            if c.b == info.pads[k] {
                pad[k] = info.obj(c.a).or(pad[k]);
            }
        }
        if info.kind(c.a, c.b) == "object-desk" {
            if let Some(i) = info.obj(c.a).or(info.obj(c.b)) {
                desk[i] = true;
            }
        }
    }
    pad[0].filter(|&i| pad[1] == Some(i) && !desk[i])
}

/// 두 패드 사이에 든 물체와 그 폭(m): 고정 패드 가운데 → 움직이는 패드 가운데 반직선이 물리 모양에 들어가고 나오는 곳. 가장 가까운 것
fn pads_span(rig: &Rig) -> Option<(usize, f64)> {
    let info = rig.info;
    let (pf, pm) = (rig.geom(info.pads[0]).0, rig.geom(info.pads[1]).0);
    let len = kin::norm(kin::sub(pm, pf));
    if len < 1e-6 {
        return None;
    }
    let d = kin::scale(kin::sub(pm, pf), 1.0 / len);
    let mut best: Option<(usize, f64, f64)> = None;
    for i in 0..info.obj_body.len() {
        let (r, t) = rig.obj_tf(i);
        let g = &info.geo[i];
        let into = g.phys.ray(kin::mtv(&r, kin::sub(pf, t)), kin::mtv(&r, d)).map(|x| x.0);
        let back = g.phys.ray(kin::mtv(&r, kin::sub(pm, t)), kin::mtv(&r, kin::scale(d, -1.0))).map(|x| x.0);
        if let (Some(a), Some(b)) = (into, back) {
            if a < len && b < len && a + b < len && best.is_none_or(|x| a < x.2) {
                best = Some((i, len - a - b, a));
            }
        }
    }
    best.map(|x| (x.0, x.1))
}

pub(super) fn between_pads(rig: &Rig) -> Option<usize> {
    pads_span(rig).map(|x| x.0)
}

/// PNG 여러 장을 cols 칸 격자로(각 장 scale 배). 크기는 첫 장 기준
pub(super) fn make_sheet(files: &[PathBuf], cols: usize, scale: f64, out: &Path) -> Result<(u32, u32), String> {
    let imgs: Vec<image::RgbImage> = files.iter().map(|p| image::open(p).map(|i| i.to_rgb8()).map_err(|e| format!("{}: {e}", p.display()))).collect::<Result<_, _>>()?;
    let first = imgs.first().ok_or("sheet: no images")?;
    let (w, h) = (((first.width() as f64) * scale) as u32, ((first.height() as f64) * scale) as u32);
    let cols = cols.clamp(1, imgs.len()) as u32;
    let rows = (imgs.len() as u32).div_ceil(cols);
    let mut sheet = image::RgbImage::from_pixel(cols * w + (cols - 1) * 4, rows * h + (rows - 1) * 4, image::Rgb([255, 255, 255]));
    for (i, im) in imgs.iter().enumerate() {
        let s = image::imageops::resize(im, w, h, image::imageops::FilterType::Triangle);
        let (c, r) = (i as u32 % cols, i as u32 / cols);
        image::imageops::overlay(&mut sheet, &s, (c * (w + 4)) as i64, (r * (h + 4)) as i64);
    }
    if let Some(d) = out.parent() {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    sheet.save(out).map_err(|e| e.to_string())?;
    Ok((sheet.width(), sheet.height()))
}
