//! 장면 하나 처리: JPEG 풀기 → 자세(FK) → 마스크(SAM 3 키 사진 비동기, 또는 ObjectSAM) → 거르기 → 책상 발자국 → 물체 기억
//! (사진 벡터 PE · 개체 특징 DINOv3 는 embedq 에서 비동기).

use memory::{Frame, Memory, Obs};
use std::time::Instant;
use vision::embed::crop_box;
use vision::seg::Det;

/// PAM_TRACE=<파일>: 키 사진마다 검출 → 기억 갱신 추적(jsonl). 검출이 어디서 버려지는지(크기 · 집게 · 가장자리 · 짝 · 발자국) 찾기용
static TRACE: std::sync::LazyLock<Option<std::sync::Mutex<std::fs::File>>> = std::sync::LazyLock::new(|| {
    std::env::var("PAM_TRACE").ok().filter(|s| !s.is_empty()).and_then(|p| std::fs::OpenOptions::new().create(true).append(true).open(p).ok()).map(std::sync::Mutex::new)
});
fn trace(v: serde_json::Value) {
    if let Some(f) = TRACE.as_ref() {
        use std::io::Write;
        let _ = writeln!(f.lock().unwrap(), "{v}");
    }
}

/// 마스크 만드는 곳: SAM 3(키 사진만, 장면 고리 밖 일꾼)
pub enum Segmenter {
    Sam3(crate::segq::Worker),
    /// 분할 없음(`--no-seg`: 지도만, GPU 를 아낄 때)
    Off,
}

pub struct Perception {
    pub seg: Segmenter,
    /// 3D 점 지도용 자세 확신(지도 쪽 SLAM↔FK 일치 게이트가 장면마다 넣음, 기본 참) — 지도 넣기에만
    pub pose_ok: bool,
    /// 사진 · 관절 시각 짝이 맞는지(카메라 서버 pos_at_frame 이 있거나 녹화 재생) — 기억용 자세 확신에 씀
    pub frame_synced: bool,
    /// 지난 장면에 팔이 움직이고 있었는지(멈춘 순간 키 사진)
    pub was_moving: bool,
    /// SAM 3 키 사진 간격(초, 2–5 Hz). 일꾼이 바쁘면 다음 장면으로 미룸
    pub key_every: f64,
    /// 재생 검증: 키 사진 결과를 기다림(벽시계와 무관하게 같은 결과)
    pub seg_sync: bool,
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
    /// 물체 메쉬(SAM 3D) 일꾼과 만든 메쉬(메쉬 틀 꼭짓점 · 면 · 면마다 관측), 파일로 쓸 것
    pub mq: Option<crate::meshq::Worker>,
    pub meshes: std::collections::HashMap<u32, (Vec<[f32; 3]>, Vec<[u32; 3]>, Vec<u8>)>,
    pub mesh_dirty: std::collections::HashSet<u32>,
    /// 이름 표 이름들(SAM 3 프롬프트 → 이름 투표)과 이번 키 사진 검출마다의 그 이름
    pub names: std::collections::HashSet<String>,
    pub det_labels: Vec<Option<String>>,
    /// 집게 기준 잡기: 물체마다 가장 최근 키 사진에서 잰 것(grasp.rs)
    pub live: std::collections::HashMap<u32, crate::grasp::Live>,
    /// 지금 사진 파일(재생: 미리 계산한 깊이 파일을 찾을 때)
    pub cur_path: Option<std::path::PathBuf>,
    /// 마지막 키 사진의 기억 게이트(/api/state live_gate): 시각 · 팔 움직임 · 사진↔관절 짝 · 기억 자세 확신 · 검출 · 남김 · 새 물체 · 짝
    pub gate: serde_json::Value,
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
    /// 발자국 긴 변 · 짧은 변(m, 남긴 것만)과 SAM 3 프롬프트 이름(이름 표에 있는 것)
    pub size: Option<[f64; 2]>,
    pub label: Option<String>,
}

pub struct Out {
    pub report: memory::FrameReport,
    pub dets: Vec<DetView>,
    pub timing: Timing,
    pub cam: kin::Pose,
    pub intr: kin::Intr,
    pub skipped: Option<&'static str>,
    /// 이번에 물체 단계를 했는지(SAM 3 사이 장면은 false), 했다면 그 키 사진이 지금보다 얼마나 앞선지
    pub objects: bool,
    pub key_lag_ms: f64,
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
    /// 기억용 자세 확신(사용자 결정 ②): 팔이 멈춰 있고(관절 속도 문턱 아래) 사진 · 관절 시각 짝이 맞으면 FK 자세로 충분.
    /// SLAM↔FK 일치는 3D 점 지도 넣기에만(물체 발자국은 FK 광선 ∩ 책상이라 SLAM 자세를 쓰지 않음)
    pub fn mem_pose_ok(&self, moving: bool) -> bool {
        !moving && self.frame_synced
    }
    /// 비동기 여러 시점 깊이(있으면 참): 지금 장면을 일꾼에 맡기고(비어 있을 때), 끝난 결과를 책상에 맞춰 지도에 넣음
    fn depth_async(pmap: &mut crate::pointmap::HeightMap, mono: &Option<crate::depth::Mono>, ms: &mut (f64, f64), pose_ok: &mut bool, robot: &kin::Robot, rgb: &[u8], w: usize, h: usize, cam: &kin::Pose, intr: &kin::Intr, q: &[f64; 6], t: f64, excl: &Excl) -> bool {
        let Some(wk) = mono.as_ref().and_then(|m| m.worker.as_ref()) else { return false };
        wk.submit(crate::depth::DepthJob { rgb: rgb.to_vec(), w, h, cam: *cam, intr: *intr, q: *q, t });
        let done = wk.drain();
        for d in done {
            let tp = Instant::now();
            let j = &d.job;
            let ex = excl.now_q(robot, &j.q, &j.intr);
            let desk = |u: usize, v: usize| !ex.contains(u as f64, v as f64);
            let z = crate::depth::align_metric_track(&d.z, j.w, j.h, &j.cam, &j.intr, &desk, j.t, d.scale, d.views);
            let skip = |u: usize, v: usize| ex.contains(u as f64, v as f64);
            let conf = (d.conf.len() == z.len()).then_some(&d.conf[..]);
            match mono.as_ref().and_then(|m| m.slam.as_ref()) {
                // SLAM: 깊이 결과를 위치 루프에 넣고, 나온 장면은 SLAM 자세로(아래)
                Some(s) => s.lock().unwrap().push(crate::slamrun::Pending { t: j.t, rgb: j.rgb.clone(), w: j.w, h: j.h, z, conf: d.conf.clone(), intr: j.intr, q: j.q, fk: j.cam, depth_ok: crate::depth::depth_ok(&d) }),
                None => {
                    pmap.integrate(&crate::pointmap::MapFrame { rgb: &j.rgb, w: j.w, h: j.h, cam: j.cam, intr: j.intr, z: Some(&z), conf, skip: &skip, obj: None });
                }
            }
            // 스테레오 기준 점(FK 기선 삼각측량, 맞춤 안쪽)은 높은 무게로 지도에
            if !d.stereo_pts.is_empty() {
                pmap.add_points(&d.stereo_pts);
            }
            *ms = (d.ms, tp.elapsed().as_secs_f64() * 1e3);
        }
        if let Some(s) = mono.as_ref().and_then(|m| m.slam.as_ref()) {
            let mut g = s.lock().unwrap();
            let placed = g.poll();
            // 자세 확신(지도 쪽 게이트): 기억 갱신 · live 잡기도 이것을 따름
            *pose_ok = g.pose_ok;
            drop(g);
            for pl in placed {
                let p = &pl.p;
                let ex = excl.now_q(robot, &p.q, &p.intr);
                let skip = |u: usize, v: usize| ex.contains(u as f64, v as f64);
                let conf = (p.conf.len() == p.z.len()).then_some(&p.conf[..]);
                pmap.integrate(&crate::pointmap::MapFrame { rgb: &p.rgb, w: p.w, h: p.h, cam: pl.cam, intr: p.intr, z: Some(&p.z), conf, skip: &skip, obj: None });
            }
        }
        true
    }
    /// 지도만 쌓기(물체 처리 없이): 책상이 안 보이는 장면. 깊이 = 여러 시점 깊이(미터) 또는 단안 깊이 + 마지막 책상 맞춤 a · b
    fn map_only(&mut self, robot: &kin::Robot, rgb: &[u8], w: usize, h: usize, cam: &kin::Pose, intr: &kin::Intr, q: &[f64; 6], t: f64, excl: &Excl) {
        let mut ms = (self.depth_ms, self.pmap_ms);
        if Self::depth_async(&mut self.pmap, &self.mono, &mut ms, &mut self.pose_ok, robot, rgb, w, h, cam, intr, q, t, excl) {
            (self.depth_ms, self.pmap_ms) = ms;
            return;
        }
        let Some(mo) = self.mono.as_mut() else { return };
        let tp = Instant::now();
        let z = if mo.mv.is_some() {
            mo.pose = Some((*cam, *intr));
            mo.run(rgb, w, h).ok().map(|(raw, ow, oh)| crate::depth::apply_fit(&raw, ow, oh, crate::depth::Kind::Depth, w, h, (1.0, 0.0)))
        } else {
            let Some(ab) = mo.last_fit else { return };
            let got = match (&mo.file, &self.cur_path) {
                (Some(f), Some(p)) => f.get(p),
                (Some(_), None) => None,
                (None, _) => mo.run(rgb, w, h).ok(),
            };
            got.map(|(raw, ow, oh)| crate::depth::apply_fit(&raw, ow, oh, mo.kind, w, h, ab))
        };
        let Some(z) = z else { return };
        let ex = excl.now_q(robot, q, intr);
        let skip = |u: usize, v: usize| ex.contains(u as f64, v as f64);
        self.pmap.integrate(&crate::pointmap::MapFrame { rgb, w, h, cam: *cam, intr: *intr, z: Some(&z.z), conf: None, skip: &skip, obj: None });
        self.pmap_ms = tp.elapsed().as_secs_f64() * 1e3;
    }
    /// state = 관절 5 개(rad) + 집게(0..1)
    /// 마스크를 바로 냄(검증 도구용, SAM 3 는 일꾼에게 맡기고 기다림)
    pub fn seg_now(&mut self, jpg: &[u8]) -> Result<Vec<Det>, String> {
        match &mut self.seg {
            Segmenter::Sam3(q) => {
                q.submit(crate::segq::Key { jpg: std::sync::Arc::new(jpg.to_vec()), state: [0.0; 6], t: 0.0, moving: false, path: None });
                Ok(q.wait().map(|r| r.dets.into_iter().map(|d| d.0).collect()).unwrap_or_default())
            }
            Segmenter::Off => Ok(vec![]),
        }
    }

    pub fn process_gated(
        &mut self, mem: &mut Memory, jpg: &[u8], state: &[f64; 6], t: f64, excl: &Excl, have_crop: &mut std::collections::HashSet<u32>,
        crops: &mut Vec<(u32, Vec<u8>)>, moving: bool,
    ) -> Result<Out, String> {
        let t0 = Instant::now();
        // 키 사진: 책상을 보는 자세이고 간격이 찼고 일꾼이 놀면 넘김(바쁘면 다음 장면에서)
        let q = kin::rec_to_rad(state);
        let cam = mem.robot.camera(&q);
        let looking = -cam.r[2][2] <= -0.34 && cam.p[2] - kin::DESK_Z >= 0.06;
        let mut submitted = false;
        let Segmenter::Sam3(w) = &mut self.seg else {
            return self.process_one(mem, jpg, state, t, excl, have_crop, crops, moving, Some(vec![]), true, false);
        };
        // 팔이 막 멈췄으면(확인 자세) 간격 · 일꾼 상태와 상관없이 바로 키 사진(기다리는 것은 덮어씀)
        let stopped = self.was_moving && !moving;
        self.was_moving = moving;
        if looking && (stopped || (t - w.last_submit >= self.key_every && (self.seg_sync || !w.busy()))) {
            w.submit(crate::segq::Key { jpg: std::sync::Arc::new(jpg.to_vec()), state: *state, t, moving, path: self.cur_path.clone() });
            submitted = true;
        }
        if TRACE.is_some() && (submitted || stopped) {
            trace(serde_json::json!({"ev": "key", "t": t, "submitted": submitted, "looking": looking, "stopped": stopped, "moving": moving, "frame_synced": self.frame_synced}));
        }
        let res = match &mut self.seg {
            Segmenter::Sam3(w) if self.seg_sync && submitted => w.wait().into_iter().collect::<Vec<_>>(),
            Segmenter::Sam3(w) => w.drain(),
            Segmenter::Off => vec![],
        };
        let seg_ms = if let Segmenter::Sam3(sw) = &self.seg { sw.last_ms } else { 0.0 };
        // 나온 키 사진 결과(가장 새 것)로 물체 단계: 그 사진 · 자세 · 시각 기준. 지금 장면은 지도만
        let Some(r) = res.into_iter().last() else {
            let mut o = self.process_one(mem, jpg, state, t, excl, have_crop, crops, moving, Some(vec![]), true, false)?;
            o.timing.seg_ms = 0.0;
            o.objects = false;
            return Ok(o);
        };
        // SAM 3 프롬프트가 이름 표에 있는 이름이면(형용사 떼고: "white eraser" → "eraser") 그 검출의 이름 투표로
        self.det_labels = r
            .dets
            .iter()
            .map(|d| {
                let p = r.prompts.get(d.1).map(|s| s.as_str()).unwrap_or("");
                let w: Vec<&str> = p.split_whitespace().collect();
                // 모양 말(block · box …)은 이름이 아니라 찾기용이라 투표하지 않음
                (0..w.len()).map(|i| w[i..].join(" ")).find(|n| self.names.contains(n) && !["block", "box", "object", "item", "thing"].contains(&n.as_str()))
            })
            .collect();
        let dets: Vec<Det> = r.dets.into_iter().map(|d| d.0).collect();
        if r.key.t == t {
            let mut o = self.process_one(mem, jpg, state, t, excl, have_crop, crops, moving, Some(dets), true, true)?;
            o.timing.seg_ms = seg_ms;
            return Ok(o);
        }
        let cur = std::mem::replace(&mut self.cur_path, r.key.path.clone());
        let ko = self.process_one(mem, &r.key.jpg, &r.key.state, r.key.t, excl, have_crop, crops, r.key.moving, Some(dets), false, true);
        self.cur_path = cur;
        let ko = ko?;
        let mut o = self.process_one(mem, jpg, state, t, excl, have_crop, crops, moving, Some(vec![]), true, false)?;
        o.report = ko.report;
        o.dets = ko.dets;
        o.objects = true;
        o.key_lag_ms = (t - r.key.t) * 1e3;
        o.timing.seg_ms = seg_ms;
        o.timing.memory_ms += ko.timing.total_ms;
        o.timing.total_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok(o)
    }

    /// `dets_in`: None = 여기서 ObjectSAM 으로, `map`: 점 지도에 넣을지, `objects`: 물체 단계(기억 갱신)를 할지(SAM 3 사이 장면은 안 함)
    #[allow(clippy::too_many_arguments)]
    fn process_one(
        &mut self, mem: &mut Memory, jpg: &[u8], state: &[f64; 6], t: f64, excl: &Excl, have_crop: &mut std::collections::HashSet<u32>,
        crops: &mut Vec<(u32, Vec<u8>)>, moving: bool, dets_in: Option<Vec<Det>>, map: bool, objects: bool,
    ) -> Result<Out, String> {
        let t0 = Instant::now();
        let mut tm = Timing::default();
        let (rgb, w, h) = decode(jpg)?;
        tm.decode_ms = t0.elapsed().as_secs_f64() * 1e3;
        let q = kin::rec_to_rad(state);
        let cam = mem.robot.camera(&q);
        let tcp_pose = mem.robot.tcp(&q);
        let tcp = tcp_pose.p;
        // 닫는 축 = gripperframe z(고정 턱 → 움직이는 턱), 쥠 판정 띠
        let jaw_axis = [tcp_pose.r[0][2], tcp_pose.r[1][2], tcp_pose.r[2][2]];
        let intr = mem.robot.intrinsics(w, h);
        let joints = [q[0], q[1], q[2], q[3], q[4]];
        let mut out = Out { report: Default::default(), dets: vec![], timing: tm.clone(), cam, intr, skipped: None, objects, key_lag_ms: 0.0 };
        // 책상을 보지 않는 자세(광축이 아래로 20° 미만) · 책상에 너무 가까움 → 물체 처리 없음
        let fwd_z = -cam.r[2][2];
        if fwd_z > -0.34 {
            out.skipped = Some("not looking at the desk");
        } else if cam.p[2] - kin::DESK_Z < 0.06 {
            out.skipped = Some("camera too close to the desk");
        }
        // 책상을 안 봐도(앞 · 옆: 모니터 · 선반 · 세로 구조) 지도는 쌓음: 깊이는 마지막 책상 맞춤 a · b(여러 시점 깊이는 미터 그대로)
        if out.skipped == Some("not looking at the desk") && !moving {
            self.map_only(&mem.robot, &rgb, w, h, &cam, &intr, &q, t, excl);
        }
        if out.skipped.is_some() {
            out.timing.total_ms = t0.elapsed().as_secs_f64() * 1e3;
            return Ok(out);
        }
        let t1 = Instant::now();
        let dets: Vec<Det> = match (dets_in, &mut self.seg) {
            (Some(d), _) => d,
            (None, _) => vec![],
        };
        tm.seg_ms = t1.elapsed().as_secs_f64() * 1e3;
        let t2 = Instant::now();
        // 거르기: 화면 30 % 넘는 마스크(책상 면), 집게 자리와 많이 겹침, 발자국 크기
        let ex = excl.now_q(&mem.robot, &q, &intr);
        let holding = state[5] < 0.45;
        // 단안 깊이: 물체 마스크 · 집게 밖 책상 화소로 맞춤
        let mono_src = match self.mono.as_mut() {
            Some(mo) if mo.worker.is_some() => None,
            // 지도 없는 키 사진 처리: 미리 계산한 깊이 파일만(모델 깊이는 지금 장면에서만 돎)
            Some(mo) if map || mo.file.is_some() => {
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
                if let Some(x) = &a {
                    mo.last_fit = Some(x.ab);
                }
                self.depth_ms = td.elapsed().as_secs_f64() * 1e3;
                Some(crate::depth::MonoSource { a })
            }
            _ => None,
        };
        let depth: &dyn kin::DepthSource = match &mono_src {
            Some(m) => m,
            None => self.depth.as_ref(),
        };
        let mut kept: Vec<(usize, memory::geom::Footprint, bool)> = vec![];
        let mut held_dets = 0;
        let mut why: Vec<String> = vec![String::new(); dets.len()];
        for (k, d) in dets.iter().enumerate() {
            let mut keep = d.area < (w * h) * 3 / 10;
            if !keep {
                why[k] = "area>30%".into();
            }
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
                if !keep {
                    why[k] = format!("self-mask {ex_n}/{n}");
                }
                if keep && holding && near_n * 20 > n {
                    keep = false;
                    held_dets += 1;
                    why[k] = format!("held-band {near_n}/{n}");
                }
            }
            if keep {
                // 발자국(자리 · 크기 · 외곽선)은 책상 평면 + 높이로(단안 깊이는 물체 점 · 높이에만): 단안 깊이 xy 는 물체를 줄여 보임
                // 투영 평면 높이: 같은 자리(4 cm 안)에 높이를 아는 기억 물체가 있으면 그 높이의 0.6 배(윗면 + 앞 옆면 화소의 절충),
                // 없으면 고정 plane_h. 사선 시점에서 높이를 H 틀리면 중심이 약 H·tanθ 밀림
                let fp0 = memory::geom::footprint(&d.mask, [d.x0, d.y0, d.x1, d.y1], &cam, &intr, self.depth.as_ref(), self.plane_h);
                let h_obj = fp0.as_ref().and_then(|f| {
                    mem.objects
                        .iter()
                        .filter(|o| (0.004..0.10).contains(&o.size[2]) && ((o.pos[0] - f.ctr[0]).powi(2) + (o.pos[1] - f.ctr[1]).powi(2)).sqrt() < 0.04)
                        .min_by(|a, b| ((a.pos[0] - f.ctr[0]).hypot(a.pos[1] - f.ctr[1])).total_cmp(&(b.pos[0] - f.ctr[0]).hypot(b.pos[1] - f.ctr[1])))
                        .map(|o| 0.6 * o.size[2])
                });
                let fpr = match h_obj {
                    Some(hh) if (hh - self.plane_h).abs() > 0.001 => memory::geom::footprint(&d.mask, [d.x0, d.y0, d.x1, d.y1], &cam, &intr, self.depth.as_ref(), hh).or(fp0),
                    _ => fp0,
                };
                if let Some(fp) = fpr {
                    if fp.len >= 0.012 && fp.len <= 0.30 && fp.wid >= 0.004 {
                        let partial = d.x0 <= 3 || d.y0 <= 3 || d.x1 + 3 >= w || d.y1 + 3 >= h;
                        why[k] = format!("kept ctr {:.3},{:.3} len {:.3} wid {:.3}{}", fp.ctr[0], fp.ctr[1], fp.len, fp.wid, if partial { " partial" } else { "" });
                        kept.push((k, fp, partial));
                    } else {
                        why[k] = format!("size len {:.3} wid {:.3}", fp.len, fp.wid);
                    }
                } else {
                    why[k] = "no footprint".into();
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
                    // 이름의 전형 크기(vocab/sizes.txt)와 1.8 배 넘게 다르면 그 이름 투표는 0.3 배(작은 조각이 'eraser' 로 굳지 않게)
                    let fit = memory::query::size_fit(&n, &o.size);
                    *o.name_votes.entry(n).or_insert(0.0) += p * fit;
                    let tot: f32 = o.name_votes.values().sum();
                    // 이름 = 투표 × 크기 맞음(이미 쌓인 투표도 크기가 안 맞으면 뒤로)
                    let sz = o.size;
                    let w = |n: &str, v: f32| v * memory::query::size_fit(n, &sz);
                    if let Some((bn, bv)) = o.name_votes.iter().map(|(n, v)| (n, w(n, *v))).max_by(|a, b| a.1.total_cmp(&b.1)) {
                        o.name = bn.clone();
                        o.name_p = bv / tot.max(1e-6);
                    }
                }
            }
        }
        // 메쉬 결과: 기억에 붙이고(물체 자세 틀 ← 메쉬 틀), 잡기 후보를 메쉬 표면에서 다시
        if let Some(mq) = self.mq.as_mut() {
            for r in mq.drain() {
                if let Some(e) = &r.err {
                    eprintln!("sam3d O{}: {e}", r.id);
                    continue;
                }
                let Some(o) = mem.objects.iter_mut().find(|o| o.id == r.id) else { continue };
                let nm = r.measured.iter().filter(|&&x| x != 0).count();
                let mut tm = [[0.0; 4]; 3];
                for i in 0..3 {
                    for j in 0..3 {
                        tm[i][j] = r.t_obj_mesh.r[i][j];
                    }
                    tm[i][3] = r.t_obj_mesh.p[i];
                }
                o.mesh = Some(memory::MeshInfo {
                    file: format!("objects/O{}_mesh.ply", r.id),
                    t_obj_mesh: tm,
                    n_faces: r.faces.len(),
                    measured_frac: nm as f64 / r.faces.len().max(1) as f64,
                    extent: crate::meshq::extent(&r.verts, &r.faces),
                    made: t,
                    model: "sam3d-objects".into(),
                });
                let w_m = crate::meshq::mul(&crate::meshq::obj_pose(o), &r.t_obj_mesh);
                let pts = crate::meshq::world_points(&r.verts, &r.faces, &w_m);
                o.grasps3 = memory::geom::grasps_from_points(&pts, memory::store::MAX_OPEN - 0.015);
                eprintln!("sam3d O{}: 면 {} (관측 {:.0} %), {:.0} ms", r.id, r.faces.len(), 100.0 * nm as f64 / r.faces.len().max(1) as f64, r.ms);
                self.meshes.insert(r.id, (r.verts, r.faces, r.measured));
                self.mesh_dirty.insert(r.id);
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
                    label: self.det_labels.get(*k).cloned().flatten(),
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
        // 기억용 자세 확신(사용자 결정 2026-11-24): 팔이 멈췄고 사진 · 관절 시각 짝이 맞으면 FK 자세를 믿음. SLAM↔FK 일치(self.pose_ok)는 점 지도 넣기에만
        let frame = Frame { t, cam, intr, joints, grip: state[5], tcp, jaw_axis, moving, pose_ok: self.mem_pose_ok(moving), obs, covered: &covered_any, excluded: &excluded };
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
        // SAM 3 사이 장면: 검출이 없다는 뜻이 아니므로 기억에 넣지 않음(없음 증거 없음)
        // 추적: 관측마다 가까운 기억 물체(거리 · 상태 · 색 닮음 · 크기)를 짝짓기 전에 적어 둠
        let pre: Vec<serde_json::Value> = if TRACE.is_some() && objects {
            frame
                .obs
                .iter()
                .map(|ob| {
                    let mut near: Vec<(f64, &memory::Object)> =
                        mem.objects.iter().map(|o| ((o.pos[0] - ob.ctr[0]).hypot(o.pos[1] - ob.ctr[1]), o)).filter(|x| x.0 < 0.08).collect();
                    near.sort_by(|a, b| a.0.total_cmp(&b.0));
                    serde_json::json!(near.iter().take(3).map(|(d, o)| serde_json::json!({"id": o.id, "name": o.name, "state": format!("{:?}", o.state), "d_mm": (d * 1e3).round(),
                        "col": memory::hist_sim(&o.color, &ob.color), "size": o.size})).collect::<Vec<_>>())
                })
                .collect()
        } else {
            vec![]
        };
        let report = if objects { mem.observe(&frame, &mut recheck) } else { Default::default() };
        if objects {
            self.gate = serde_json::json!({"key_t": t, "moving": moving, "frame_synced": self.frame_synced, "mem_pose_ok": frame.pose_ok, "dets": dets.len(), "kept": kept.len(),
                "partial": kept.iter().filter(|x| x.2).count(), "matched": report.matched.iter().flatten().collect::<Vec<_>>(), "new": report.new_ids});
        }
        if TRACE.is_some() && objects {
            let lab = |k: usize| self.det_labels.get(k).cloned().flatten();
            let ds: Vec<serde_json::Value> = dets
                .iter()
                .enumerate()
                .map(|(k, d)| {
                    let j = kept.iter().position(|x| x.0 == k);
                    serde_json::json!({"label": lab(k), "score": d.score, "bbox": [d.x0, d.y0, d.x1, d.y1], "why": why[k],
                        "matched": j.and_then(|j| report.matched.get(j).copied().flatten()), "near": j.and_then(|j| pre.get(j).cloned())})
                })
                .collect();
            trace(serde_json::json!({"ev": "obj", "t": t, "moving": moving, "frame_synced": self.frame_synced, "pose_ok": frame.pose_ok, "hold": frame.hold(),
                "new": report.new_ids, "neg": report.negative, "dets": ds}));
        }
        // SAM 3 프롬프트 이름 투표(사진 벡터 투표와 같은 표, 키 사진마다 0.2): 글로 찾은 검출이라 강한 증거(모양 말은 위에서 뺌)
        if objects {
            for (j, id) in report.matched.iter().enumerate() {
                let (Some(id), Some((k, _, _))) = (id, kept.get(j)) else { continue };
                let Some(Some(n)) = self.det_labels.get(*k) else { continue };
                if let Some(o) = mem.objects.iter_mut().find(|o| o.id == *id) {
                    *o.name_votes.entry(n.clone()).or_insert(0.0) += 0.2 * memory::query::size_fit(n, &o.size);
                    let tot: f32 = o.name_votes.values().sum();
                    // 이름 = 투표 × 크기 맞음(이미 쌓인 투표도 크기가 안 맞으면 뒤로)
                    let sz = o.size;
                    let w = |n: &str, v: f32| v * memory::query::size_fit(n, &sz);
                    if let Some((bn, bv)) = o.name_votes.iter().map(|(n, v)| (n, w(n, *v))).max_by(|a, b| a.1.total_cmp(&b.1)) {
                        o.name = bn.clone();
                        o.name_p = bv / tot.max(1e-6);
                    }
                }
            }
        }
        // 점 지도 · 물체 점(팔이 빨리 움직이면 자세 오차가 커서 건너뜀)
        if !moving {
            let tp = Instant::now();
            let skip = |u: usize, v: usize| ex.contains(u as f64, v as f64);
            // 지도: 깊이 지도(책상에 맞춘 단안, 없으면 책상 평면) + 물체 마스크(책상 맞춤에서 물체 화소는 높이 그대로)
            let obj = |u: usize, v: usize| kept.iter().any(|(k, _, _)| dets[*k].at(u, v));
            let zmap = mono_src.as_ref().and_then(|m| m.a.as_ref()).map(|a| &a.z[..]);
            let mf = crate::pointmap::MapFrame { rgb: &rgb, w, h, cam, intr, z: zmap, conf: None, skip: &skip, obj: Some(&obj) };
            let mut ms = (self.depth_ms, self.pmap_ms);
            let asy = map && Self::depth_async(&mut self.pmap, &self.mono, &mut ms, &mut self.pose_ok, &mem.robot, &rgb, w, h, &cam, &intr, &q, t, excl);
            if asy {
                (self.depth_ms, self.pmap_ms) = ms;
            } else if map {
                self.pmap.integrate(&mf);
            }
            // 여러 자세 스테레오: 새 키 사진이면 이웃 둘과 높이 평면 훑기 → 실제 높이 점
            if map && self.keys.back().is_none_or(|k| kin::norm(kin::sub(k.cam.p, cam.p)) > 0.015) {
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
                // 집게 기준 잡기(live): 이번 사진의 점만으로, 같은 q 의 집게 자세와 함께(카메라 → 집게 고정 변환만 남음)
                if pts.len() > 20 && self.mem_pose_ok(moving) {
                    let xyz: Vec<[f64; 3]> = pts.iter().map(|(p, _)| [p[0] as f64, p[1] as f64, p[2] as f64]).collect();
                    if let Some(g) = memory::geom::grasps_from_points(&xyz, memory::store::MAX_OPEN - 0.015).into_iter().next() {
                        let yaw = kept[j].1.yaw;
                        self.live.insert(*id, crate::grasp::Live { t, tcp: mem.robot.tcp(&q), obj: crate::grasp::obj_pose(g.center, yaw), g, n_pts: pts.len() });
                    }
                }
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
                    if o.mesh.is_none() {
                        o.grasps3 = memory::geom::grasps_from_points(&xyz, memory::store::MAX_OPEN - 0.015);
                    }
                    // 높이: 여러 장 · 여러 시점이 맞춘 점 지도의 발자국 안 윗면(HeightMap::top_height, 데모 지우개 12 mm → p50 12.5 mm),
                    // 지도 칸이 모자라면 이번 물체 점(단안)의 95 % 값
                    let top = self.pmap.top_height(&kept[j].1.hull, 20);
                    if top.is_some() || (self.mono.is_some() && xyz.len() >= 30) {
                        let hz = top.unwrap_or_else(|| {
                            let mut zs: Vec<f64> = xyz.iter().map(|q| q[2]).collect();
                            zs.sort_by(|a, b| a.total_cmp(b));
                            zs[(zs.len() as f64 * 0.95) as usize] - kin::DESK_Z
                        });
                        if (0.002..0.15).contains(&hz) {
                            o.size[2] = hz;
                            o.pos[2] = kin::DESK_Z + hz / 2.0;
                        }
                    }
                }
            }
            self.pmap_ms = tp.elapsed().as_secs_f64() * 1e3;
        }
        // 메쉬 요청: 굳은 물체에 메쉬가 없으면(가장자리에 걸리지 않은 관측, 팔이 멈췄을 때) 한 번에 하나
        if objects && !moving {
            if let Some(mq) = self.mq.as_mut() {
                for (j, id) in report.matched.iter().enumerate() {
                    let (Some(id), Some((k, _, partial))) = (id, kept.get(j)) else { continue };
                    let Some(o) = mem.objects.iter().find(|o| o.id == *id) else { continue };
                    if *partial || !o.confirmed || o.state == memory::State::Held || !mq.wants(*id, o.mesh.is_some(), t) {
                        continue;
                    }
                    let d = &dets[*k];
                    let mut mask = vec![0u8; w * h];
                    for y in d.y0..d.y1 {
                        for x in d.x0..d.x1 {
                            if d.at(x, y) {
                                mask[y * w + x] = 1;
                            }
                        }
                    }
                    // 깊이(OpenCV z, 미터): 지금 깊이 공급자(단안이면 책상에 맞춘 것, 아니면 책상 평면 + 물체 면 높이)
                    let fwd = [-cam.r[0][2], -cam.r[1][2], -cam.r[2][2]];
                    let mut depth_img = vec![0f32; w * h];
                    for v in 0..h {
                        for u in 0..w {
                            let hh = if mask[v * w + u] != 0 { self.plane_h } else { 0.0 };
                            if let Some(p) = depth.point(&cam, &intr, u as f64, v as f64, hh) {
                                let z = kin::dot(kin::sub(p, cam.p), fwd);
                                if z > 0.0 {
                                    depth_img[v * w + u] = z as f32;
                                }
                            }
                        }
                    }
                    let kk = [intr.f as f32, 0.0, intr.cx as f32, 0.0, intr.fy as f32, intr.cy as f32, 0.0, 0.0, 1.0];
                    let req = crate::meshq::Req {
                        id: *id, rgb: std::sync::Arc::new(rgb.clone()), w, h, mask, depth: depth_img, k: kk,
                        cam_cv: crate::meshq::cam_cv(&cam), obj: crate::meshq::obj_pose(o),
                    };
                    mq.submit(req, t);
                    break;
                }
            }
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
                    size: j.map(|j| [kept[j].1.len, kept[j].1.wid]),
                    label: self.det_labels.get(k).cloned().flatten(),
                }
            })
            .collect();
        out.report = report;
        tm.total_ms = t0.elapsed().as_secs_f64() * 1e3;
        out.timing = tm;
        Ok(out)
    }
}
