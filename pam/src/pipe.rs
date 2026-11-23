//! 장면 하나 처리: JPEG 풀기 → 자세(FK) → ObjectSAM 마스크 → 거르기 → 책상 발자국 → SigLIP2 사진 벡터 → 물체 기억.

use memory::{Frame, Memory, Obs};
use std::time::Instant;
use vision::embed::crop_box;
use vision::seg::{Det, Seg};

pub struct Perception {
    pub seg: Seg,
    /// 사진 벡터 · 개체 특징 비동기 일꾼(장면 고리 밖)
    pub eq: crate::embedq::Worker,
    pub depth: Box<dyn kin::DepthSource>,
    /// 단안 깊이(선택, `--depth da2-small` 등): 장면마다 책상에 맞춰 depth 대신 씀
    pub mono: Option<crate::depth::Mono>,
    pub depth_ms: f64,
    /// 책상 점 지도(높이 지도)와 물체별 최근 마스크 점
    pub pmap: crate::pointmap::HeightMap,
    /// 물체별 원시 점(여러 관측, 1.5 mm 칸 평균)과 모으기 시작한 자리(2 cm 넘게 옮겨지면 비움)
    pub obj_pts: std::collections::HashMap<u32, (crate::pointmap::ObjPoints, [f64; 2])>,
    pub obj_dirty: std::collections::HashSet<u32>,
    pub pmap_ms: f64,
    /// 여러 자세 스테레오: 최근 키 사진(카메라가 1.5 cm 넘게 옮길 때마다, 최대 24 장)
    pub keys: std::collections::VecDeque<crate::mvs::Key>,
    pub mvs_ms: f64,
    pub mvs_pts: usize,
    /// 지금 사진 파일(재생: 미리 계산한 깊이 파일을 찾을 때)
    pub cur_path: Option<std::path::PathBuf>,
    /// 마스크를 놓는 면의 책상 위 높이(m): 작은 물체 윗면 절반 정도
    pub plane_h: f64,
}

/// 자기 마스크: 손목 카메라에 보이는 집게(고정 턱이 달린 집게 몸체 + 움직이는 턱)를 MJCF 메쉬로 지금 집게 열림에 그린 것.
/// `near` 는 그 둘레 24 px 띠까지 넓힌 것(쥔 물체 거르기)
pub struct Excl {
    pub sm: kin::SelfMask,
    /// 집게 밖 팔(손목 · 팔뚝 · 위팔 · 어깨 · 받침): 자세마다 그림(카메라가 뒤를 보면 팔 자신이 보임)
    pub arm: Option<kin::SelfMask>,
    near: std::sync::Mutex<std::collections::HashMap<usize, std::sync::Arc<Vec<u8>>>>,
}
pub struct ExclNow {
    pub m: std::sync::Arc<Vec<u8>>,
    pub near: std::sync::Arc<Vec<u8>>,
    pub mw: usize,
    pub s: usize,
}
impl ExclNow {
    pub fn contains(&self, u: f64, v: f64) -> bool {
        let (x, y) = ((u.max(0.0) as usize) / self.s, (v.max(0.0) as usize) / self.s);
        x < self.mw && self.m.get(y * self.mw + x).copied().unwrap_or(0) == 1
    }
    pub fn near(&self, u: usize, v: usize) -> bool {
        let (x, y) = (u / self.s, v / self.s);
        x < self.mw && self.near.get(y * self.mw + x).copied().unwrap_or(0) == 1
    }
}
impl Excl {
    pub fn new(robot: &kin::Robot, meshdir: &std::path::Path) -> Excl {
        let sm = kin::SelfMask::new(robot, meshdir, &["gripper", "moving_jaw_so101_v1"], 4).unwrap_or_else(|e| panic!("self mask: {e}"));
        let arm = kin::SelfMask::new(robot, meshdir, &["base", "shoulder", "upper_arm", "lower_arm", "wrist"], 4).ok();
        Excl { sm, arm, near: Default::default() }
    }
    /// 집게 + 지금 자세의 팔 전체 마스크(분할 · 지도에서 로봇 자신을 뺌)
    pub fn now_q(&self, robot: &kin::Robot, q: &[f64; 6], intr: &kin::Intr) -> ExclNow {
        let mut e = self.now(robot, q[5], intr);
        if let Some(arm) = &self.arm {
            let a = arm.render(robot, q, intr);
            if a.iter().any(|x| *x == 1) {
                let m: Vec<u8> = e.m.iter().zip(&a).map(|(x, y)| x | y).collect();
                e.m = std::sync::Arc::new(m);
            }
        }
        e
    }
    pub fn now(&self, robot: &kin::Robot, grip_q: f64, intr: &kin::Intr) -> ExclNow {
        let m = self.sm.mask(robot, grip_q, intr);
        let (mw, mh) = (intr.w / self.sm.scale, intr.h / self.sm.scale);
        let key = std::sync::Arc::as_ptr(&m) as usize;
        let near = self
            .near
            .lock()
            .unwrap()
            .entry(key)
            .or_insert_with(|| {
                let r = 6i64;
                let mut n = vec![0u8; mw * mh];
                for y in 0..mh as i64 {
                    for x in 0..mw as i64 {
                        if m[(y as usize) * mw + x as usize] == 1 {
                            for dy in -r..=r {
                                for dx in -r..=r {
                                    let (xx, yy) = (x + dx, y + dy);
                                    if xx >= 0 && yy >= 0 && (xx as usize) < mw && (yy as usize) < mh {
                                        n[yy as usize * mw + xx as usize] = 1;
                                    }
                                }
                            }
                        }
                    }
                }
                std::sync::Arc::new(n)
            })
            .clone();
        ExclNow { m, near, mw, s: self.sm.scale }
    }
}

#[derive(Default, Clone, Debug, serde::Serialize)]
pub struct Timing {
    pub decode_ms: f64,
    pub seg_ms: f64,
    pub geom_ms: f64,
    pub embed_ms: f64,
    pub memory_ms: f64,
    pub total_ms: f64,
}

/// 뷰어 겹침용: 이번 장면의 검출(상자, 짝지은 물체)
#[derive(Clone, Debug, serde::Serialize)]
pub struct DetView {
    pub bbox: [usize; 4],
    pub id: Option<u32>,
    pub kept: bool,
    /// 책상 발자국 중심(남긴 것만)
    pub ctr: Option<[f64; 2]>,
}

pub struct Out {
    pub report: memory::FrameReport,
    pub dets: Vec<DetView>,
    pub timing: Timing,
    pub cam: kin::Pose,
    pub intr: kin::Intr,
    pub skipped: Option<&'static str>,
}

pub fn decode(jpg: &[u8]) -> Result<(Vec<u8>, usize, usize), String> {
    let im = image::load_from_memory_with_format(jpg, image::ImageFormat::Jpeg).map_err(|e| e.to_string())?.to_rgb8();
    let (w, h) = (im.width() as usize, im.height() as usize);
    Ok((im.into_raw(), w, h))
}

pub fn encode_jpg(rgb: &[u8], w: usize, h: usize, r: [usize; 4]) -> Option<Vec<u8>> {
    let (cw, ch) = (r[2] - r[0], r[3] - r[1]);
    if cw < 4 || ch < 4 {
        return None;
    }
    let mut c = Vec::with_capacity(cw * ch * 3);
    for y in r[1]..r[3] {
        c.extend_from_slice(&rgb[(y * w + r[0]) * 3..(y * w + r[2]) * 3]);
    }
    let _ = h;
    let mut out = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 85).encode(&c, cw as u32, ch as u32, image::ExtendedColorType::Rgb8).ok()?;
    Some(out)
}

impl Perception {
    /// state = 관절 5 개(rad) + 집게(0..1)
    pub fn process_gated(
        &mut self, mem: &mut Memory, jpg: &[u8], state: &[f64; 6], t: f64, excl: &Excl, have_crop: &mut std::collections::HashSet<u32>,
        crops: &mut Vec<(u32, Vec<u8>)>, moving: bool,
    ) -> Result<Out, String> {
        let t0 = Instant::now();
        let mut tm = Timing::default();
        let (rgb, w, h) = decode(jpg)?;
        tm.decode_ms = t0.elapsed().as_secs_f64() * 1e3;
        let q = kin::rec_to_rad(state);
        let cam = mem.robot.camera(&q);
        let tcp = mem.robot.tcp(&q).p;
        let intr = mem.robot.intrinsics(w, h);
        let joints = [q[0], q[1], q[2], q[3], q[4]];
        let mut out = Out { report: Default::default(), dets: vec![], timing: tm.clone(), cam, intr, skipped: None };
        // 책상을 보지 않는 자세(광축이 아래로 20° 미만) · 책상에 너무 가까움 → 물체 처리 없음
        let fwd_z = -cam.r[2][2];
        if fwd_z > -0.34 {
            out.skipped = Some("not looking at the desk");
        } else if cam.p[2] - kin::DESK_Z < 0.06 {
            out.skipped = Some("camera too close to the desk");
        }
        if out.skipped.is_some() {
            out.timing.total_ms = t0.elapsed().as_secs_f64() * 1e3;
            return Ok(out);
        }
        let t1 = Instant::now();
        let dets: Vec<Det> = self.seg.run(&rgb, w, h)?;
        tm.seg_ms = t1.elapsed().as_secs_f64() * 1e3;
        let t2 = Instant::now();
        // 거르기: 화면 30 % 넘는 마스크(책상 면), 집게 자리와 많이 겹침, 발자국 크기
        let ex = excl.now_q(&mem.robot, &q, &intr);
        let holding = state[5] < 0.45;
        // 단안 깊이: 물체 마스크 · 집게 밖 책상 화소로 맞춤
        let mono_src = match self.mono.as_mut() {
            Some(mo) => {
                let td = Instant::now();
                let got = match (&mo.file, &self.cur_path) {
                    (Some(f), Some(p)) => f.get(p),
                    (Some(_), None) => None,
                    (None, _) => {
                        mo.pose = Some((cam, intr));
                        Some(mo.run(&rgb, w, h)?)
                    }
                };
                let desk = |u: usize, v: usize| !ex.contains(u as f64, v as f64) && !dets.iter().any(|d| d.at(u, v));
                // 깊이가 없는 사진(파일에 없음)은 책상 평면으로
                let a = got.and_then(|(raw, ow, oh)| crate::depth::align(&raw, ow, oh, mo.kind, &cam, &intr, &desk, None, mo.gamma));
                // 맞춤 잔차가 큰 장면(책상 상대 오차 중앙값 6 % 넘음)은 깊이를 버림(떠 있는 점 방지)
                let a = a.filter(|x| x.fit_absrel < 0.06);
                self.depth_ms = td.elapsed().as_secs_f64() * 1e3;
                Some(crate::depth::MonoSource { a })
            }
            None => None,
        };
        let depth: &dyn kin::DepthSource = match &mono_src {
            Some(m) => m,
            None => self.depth.as_ref(),
        };
        let mut kept: Vec<(usize, memory::geom::Footprint, bool)> = vec![];
        let mut held_dets = 0;
        for (k, d) in dets.iter().enumerate() {
            let mut keep = d.area < (w * h) * 3 / 10;
            if keep {
                // 집게 겹침: 마스크 화소 표본 중 자기 마스크 비율(30 % 넘으면 집게 자체),
                // 집게가 닫혀 있으면 턱 둘레 띠에 닿은 마스크는 쥔 물체(책상 물체로 넣지 않음)
                let (mut n, mut ex_n, mut near_n) = (0, 0, 0);
                for y in (d.y0..d.y1).step_by(4) {
                    for x in (d.x0..d.x1).step_by(4) {
                        if d.at(x, y) {
                            n += 1;
                            if ex.contains(x as f64, y as f64) {
                                ex_n += 1;
                            }
                            if ex.near(x, y) {
                                near_n += 1;
                            }
                        }
                    }
                }
                keep = n > 0 && ex_n * 10 < n * 3;
                if keep && holding && near_n * 20 > n {
                    keep = false;
                    held_dets += 1;
                }
            }
            if keep {
                // 발자국(자리 · 크기 · 외곽선)은 책상 평면 + 높이로(단안 깊이는 물체 점 · 높이에만): 단안 깊이 xy 는 물체를 줄여 보임
                if let Some(fp) = memory::geom::footprint(&d.mask, [d.x0, d.y0, d.x1, d.y1], &cam, &intr, self.depth.as_ref(), self.plane_h) {
                    if fp.len >= 0.012 && fp.len <= 0.30 && fp.wid >= 0.004 {
                        let partial = d.x0 <= 3 || d.y0 <= 3 || d.x1 + 3 >= w || d.y1 + 3 >= h;
                        kept.push((k, fp, partial));
                    }
                }
            }
        }
        tm.geom_ms = t2.elapsed().as_secs_f64() * 1e3;
        let t3 = Instant::now();
        let boxes: Vec<[usize; 4]> = kept.iter().map(|(k, _, _)| crop_box([dets[*k].x0, dets[*k].y0, dets[*k].x1, dets[*k].y1], w, h, 0.15)).collect();
        // 비동기 결과(지난 요청들)를 기억에 넣음: 사진 벡터 · 개체 특징 · 이름 투표
        for r in self.eq.drain() {
            mem.apply_embedding(r.id, &r.pe, &r.dino);
            if let (Some((n, p)), Some(o)) = (r.name, mem.objects.iter_mut().find(|o| o.id == r.id)) {
                if p >= 0.1 {
                    *o.name_votes.entry(n).or_insert(0.0) += p;
                    let tot: f32 = o.name_votes.values().sum();
                    if let Some((bn, bv)) = o.name_votes.iter().max_by(|a, b| a.1.total_cmp(b.1)) {
                        o.name = bn.clone();
                        o.name_p = bv / tot.max(1e-6);
                    }
                }
            }
        }
        tm.embed_ms = t3.elapsed().as_secs_f64() * 1e3;
        let t4 = Instant::now();
        let obs: Vec<Obs> = kept
            .iter()
            .map(|(k, fp, partial)| {
                let d = &dets[*k];
                Obs {
                    bbox: [d.x0, d.y0, d.x1, d.y1],
                    score: d.score,
                    ctr: fp.ctr,
                    yaw: fp.yaw,
                    len: fp.len,
                    wid: fp.wid,
                    partial: *partial,
                    emb: vec![],
                    dino: vec![],
                    color: memory::geom::color_hist(&rgb, w, &d.mask, [d.x0, d.y0, d.x1, d.y1]),
                    ray: fp.ray,
                    off_center: fp.off_center,
                    hull: fp.hull.clone(),
                    crop_jpg: None,
                }
            })
            .collect();
        // 가림 판정: 화소가 어느 관측 마스크 안인지(관측 번호). 짝지은 물체가 아닌 다른 마스크
        let covered = |u: f64, v: f64| -> Option<usize> {
            let (x, y) = (u as usize, v as usize);
            kept.iter().position(|(k, _, _)| dets[*k].at(x, y))
        };
        // 걸러진 큰 마스크도 덮개가 될 수 있음(돋보기 받침 같은 큰 물체): 남긴 것에 없으면 전체 검출에서
        let covered_any = |u: f64, v: f64| -> Option<usize> {
            covered(u, v).or_else(|| {
                let (x, y) = (u as usize, v as usize);
                dets.iter().any(|d| d.at(x, y) && d.area < (w * h) / 2).then_some(usize::MAX)
            })
        };
        let excluded = |u: f64, v: f64| ex.contains(u, v);
        let _ = held_dets;
        let frame = Frame { t, cam, intr, joints, grip: state[5], tcp, moving, obs, covered: &covered_any, excluded: &excluded };
        let rgb_ref = &rgb;
        let mut recheck = |bb: &[usize; 4]| -> Option<Vec<f32>> {
            let (x0, y0, x1, y1) = (bb[0].min(w), bb[1].min(h), bb[2].min(w), bb[3].min(h));
            if x1 <= x0 + 2 || y1 <= y0 + 2 {
                return None;
            }
            let m = vec![1u8; (x1 - x0) * (y1 - y0)];
            Some(memory::geom::color_hist(rgb_ref, w, &m, [x0, y0, x1, y1]))
        };
        let before: Vec<(u32, Option<[f64; 5]>)> = mem.objects.iter().map(|o| (o.id, o.best_view.map(|b| b.0))).collect();
        let report = mem.observe(&frame, &mut recheck);
        // 점 지도 · 물체 점(팔이 빨리 움직이면 자세 오차가 커서 건너뜀)
        if !moving {
            let tp = Instant::now();
            let skip = |u: usize, v: usize| ex.contains(u as f64, v as f64);
            // 지도: 깊이 지도(책상에 맞춘 단안, 없으면 책상 평면) + 물체 마스크(책상 맞춤에서 물체 화소는 높이 그대로)
            let obj = |u: usize, v: usize| kept.iter().any(|(k, _, _)| dets[*k].at(u, v));
            let zmap = mono_src.as_ref().and_then(|m| m.a.as_ref()).map(|a| &a.z[..]);
            let mf = crate::pointmap::MapFrame { rgb: &rgb, w, h, cam, intr, z: zmap, conf: None, skip: &skip, obj: Some(&obj) };
            self.pmap.integrate(&mf);
            // 여러 자세 스테레오: 새 키 사진이면 이웃 둘과 높이 평면 훑기 → 실제 높이 점
            if self.keys.back().is_none_or(|k| kin::norm(kin::sub(k.cam.p, cam.p)) > 0.015) {
                let tm = Instant::now();
                let key = crate::mvs::Key::new(&rgb, w, h, cam, intr);
                let nb = crate::mvs::pick_neighbors(&key, self.keys.make_contiguous());
                let pts = crate::mvs::sweep(&key, &nb, 2, &skip);
                self.mvs_pts = pts.len();
                self.pmap.add_points(&pts);
                self.keys.push_back(key);
                while self.keys.len() > 24 {
                    self.keys.pop_front();
                }
                self.mvs_ms = tm.elapsed().as_secs_f64() * 1e3;
            }
            for (j, id) in report.matched.iter().enumerate() {
                let (Some(id), Some((k, _, partial))) = (id, kept.get(j)) else { continue };
                if *partial {
                    continue;
                }
                let pts = crate::pointmap::mask_points(&rgb, w, &dets[*k], &cam, &intr, depth, self.plane_h);
                let Some(o) = mem.objects.iter_mut().find(|o| o.id == *id) else { continue };
                if pts.len() > 20 && o.state != memory::State::Held {
                    let e = self.obj_pts.entry(*id).or_insert_with(|| (Default::default(), [o.pos[0], o.pos[1]]));
                    if ((e.1[0] - o.pos[0]).powi(2) + (e.1[1] - o.pos[1]).powi(2)).sqrt() > 0.02 {
                        e.0.clear();
                        e.1 = [o.pos[0], o.pos[1]];
                    }
                    e.0.add(&pts);
                    self.obj_dirty.insert(*id);
                    // 모은 점에서: 잡기 후보(접촉점 · 폭 · 점수), 단안 깊이면 높이(윗면 95 % 높이)
                    let xyz = e.0.xyz();
                    o.grasps3 = memory::geom::grasps_from_points(&xyz, memory::store::MAX_OPEN - 0.015);
                    if self.mono.is_some() && xyz.len() >= 30 {
                        let mut zs: Vec<f64> = xyz.iter().map(|q| q[2]).collect();
                        zs.sort_by(|a, b| a.total_cmp(b));
                        let hz = zs[(zs.len() as f64 * 0.95) as usize] - kin::DESK_Z;
                        if (0.002..0.15).contains(&hz) {
                            o.size[2] = hz;
                            o.pos[2] = kin::DESK_Z + hz / 2.0;
                        }
                    }
                }
            }
            self.pmap_ms = tp.elapsed().as_secs_f64() * 1e3;
        }
        // 사진 벡터 요청: 짝지은 물체마다 새 물체이거나 더 좋은 사진(크기 · 가운데)이면, 마스크 밖 회색으로 잘라 일꾼에게
        for (j, id) in report.matched.iter().enumerate() {
            let (Some(id), Some((k, _, partial))) = (id, kept.get(j)) else { continue };
            let d = &dets[*k];
            let ob = &frame.obs[j];
            let q = (d.area as f64).sqrt() * (1.0 - ob.off_center.min(1.0)) * if *partial { 0.3 } else { 1.0 };
            let has = mem.objects.iter().find(|o| o.id == *id).is_some_and(|o| !o.emb.is_empty());
            if !self.eq.wants(*id, has, q, t) {
                continue;
            }
            let cb = boxes[j];
            let (cw, ch) = (cb[2] - cb[0], cb[3] - cb[1]);
            let mut im = vec![128u8; cw * ch * 3];
            for y in cb[1]..cb[3] {
                for x in cb[0]..cb[2] {
                    if d.at(x, y) {
                        let o = ((y - cb[1]) * cw + (x - cb[0])) * 3;
                        im[o..o + 3].copy_from_slice(&rgb[(y * w + x) * 3..(y * w + x) * 3 + 3]);
                    }
                }
            }
            self.eq.submit(crate::embedq::Req { id: *id, quality: q, im: (im, cw, ch) }, t);
        }
        // 사진: 잘 본 자세가 이번 장면으로 바뀐 물체(또는 사진이 아직 없는 물체)
        for (j, id) in report.matched.iter().enumerate() {
            let Some(id) = id else { continue };
            let Some(o) = mem.objects.iter().find(|o| o.id == *id) else { continue };
            let old = before.iter().find(|b| b.0 == *id).and_then(|b| b.1);
            let fresh = o.best_view.map(|b| b.0) == Some(joints) && old != Some(joints);
            if fresh || !have_crop.contains(id) {
                if let Some(b) = encode_jpg(&rgb, w, h, boxes[j]) {
                    crops.retain(|c| c.0 != *id);
                    crops.push((*id, b));
                    have_crop.insert(*id);
                }
            }
        }
        tm.memory_ms = t4.elapsed().as_secs_f64() * 1e3;
        out.dets = dets
            .iter()
            .enumerate()
            .map(|(k, d)| {
                let j = kept.iter().position(|(kk, _, _)| *kk == k);
                DetView {
                    bbox: [d.x0, d.y0, d.x1, d.y1],
                    id: j.and_then(|j| report.matched[j]),
                    kept: j.is_some(),
                    ctr: j.map(|j| [kept[j].1.ctr[0], kept[j].1.ctr[1]]),
                }
            })
            .collect();
        out.report = report;
        tm.total_ms = t0.elapsed().as_secs_f64() * 1e3;
        out.timing = tm;
        Ok(out)
    }
}
