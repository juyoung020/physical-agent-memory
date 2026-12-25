//! 물리 세계 하나: 상태 싣고 떠내기, 접촉 · 거리 재기, 닿지 않는 물체 재우기, 집게 재기.
use super::*;

/// 시작 상태: 물리 상태와 팔 목표(ctrl)
#[derive(Clone)]
pub(super) struct Snap {
    pub(super) qpos: Vec<f64>,
    pub(super) qvel: Vec<f64>,
    pub(super) target: [f64; 6],
    /// 물 알갱이 상태(위치 3 + 속도 3 씩, 물이 없으면 빈 것)
    pub(super) liq: Vec<f64>,
    /// 팔 서보 상태(보낸 명령 · 유격)
    pub(super) servo: crate::dynamics::ServoSim,
}

/// 접촉 하나: geom 둘, 파고듦(m), 위치, 법선 힘(N)
pub(super) struct Con {
    pub(super) a: usize,
    pub(super) b: usize,
    pub(super) depth: f64,
    pub(super) pos: V3,
    pub(super) normal: V3,
    pub(super) force: V3,
    pub(super) n: f64,
}

pub(super) struct Rig<'m> {
    pub(super) ps: phys::PhysScene<'m>,
    pub(super) info: &'m Info,
    /// 재운 물체: 이번 실행 동안 팔이 닿을 수 없는 거리라 먼 곳(충돌 없음)에 두고 돌리지 않는다. (원래 자세, 원래 qpos 7 칸)
    pub(super) parked: Vec<Option<(V3, M3, [f64; 7])>>,
    /// 물 알갱이 상태(Snap.liq 와 같은 꼴)
    pub(super) liq: Vec<f64>,
}

impl<'m> Rig<'m> {
    pub(super) fn new(model: &'m phys::Model, info: &'m Info, q0: &[f64; 6]) -> Result<Rig<'m>, String> {
        Ok(Rig { ps: phys::PhysScene::new(model, q0)?, info, parked: vec![None; info.obj_body.len()], liq: info.liq0.clone() })
    }
    pub(super) fn ptr(&self) -> *mut c_void {
        self.ps.w.ptr()
    }
    /// 처음 상태로 비우고(풀이 웜스타트도 0) 상태를 쓴다: 같은 Snap 이면 언제나 같은 결과
    pub(super) fn load(&mut self, s: &Snap) {
        let mut ctrl = vec![0.0; self.info.nu];
        for k in 0..6 {
            ctrl[self.info.ju[k]] = s.target[k];
        }
        self.ps.w.reset();
        self.ps.w.set_state(Some(&s.qpos), Some(&s.qvel), Some(&ctrl));
        self.ps.servo = s.servo.clone();
        self.ps.w.forward();
        self.parked.iter_mut().for_each(|p| *p = None);
        self.liq.clone_from(&s.liq);
    }
    /// 물체를 재운다(load 바로 뒤에): 자세를 적어 두고 먼 곳(물체마다 다른 자리, 높이 1 km)에 둔다
    pub(super) fn park(&mut self, ids: &[usize]) {
        let qp = self.ps.w.qpos();
        for &i in ids {
            let (p, r) = self.obj_pose(i);
            let Some((a, _)) = self.info.obj_adr[i] else { continue };
            self.parked[i] = Some((p, r, std::array::from_fn(|k| qp[a + k])));
        }
        self.hold_parked();
        self.ps.w.forward();
    }
    /// 재운 물체를 먼 자리에 붙잡아 둔다(명령마다: 그 사이 떨어진 2 mm 를 되돌림)
    pub(super) fn hold_parked(&mut self) {
        if self.parked.iter().all(|p| p.is_none()) {
            return;
        }
        let (mut qp, mut qv) = (self.ps.w.qpos(), self.ps.w.qvel());
        for (i, p) in self.parked.iter().enumerate() {
            if let (Some(_), Some((a, v))) = (p, self.info.obj_adr[i]) {
                qp[a..a + 7].copy_from_slice(&[1000.0 + 5.0 * i as f64, 1000.0, 1000.0, 1.0, 0.0, 0.0, 0.0]);
                qv[v..v + 6].fill(0.0);
            }
        }
        self.ps.w.set_state(Some(&qp), Some(&qv), None);
    }
    pub(super) fn snap(&self, target: [f64; 6]) -> Snap {
        let (mut qpos, mut qvel) = (self.ps.w.qpos(), self.ps.w.qvel());
        for (i, p) in self.parked.iter().enumerate() {
            if let (Some((_, _, q7)), Some((a, v))) = (p, self.info.obj_adr[i]) {
                qpos[a..a + 7].copy_from_slice(q7);
                qvel[v..v + 6].fill(0.0);
            }
        }
        // 서보: 마지막 명령이 target 이면 그 상태 그대로(지연 중인 명령 · 유격 포함), 아니면 target 에 멈춰 있는 서보
        let servo = if self.ps.servo.last() == target { self.ps.servo.clone() } else { crate::dynamics::ServoSim::new(&self.ps.servo_params(), &target) };
        Snap { qpos, qvel, target, liq: self.liq.clone(), servo }
    }
    pub(super) fn q(&self) -> [f64; 6] {
        let qp = self.ps.w.qpos();
        std::array::from_fn(|k| qp[self.info.jq[k]])
    }
    pub(super) fn qd(&self) -> [f64; 6] {
        let qv = self.ps.w.qvel();
        std::array::from_fn(|k| qv[self.info.jv[k]])
    }
    pub(super) fn torque(&self) -> [f64; 6] {
        let f = self.ps.w.actuator_force();
        std::array::from_fn(|k| f[self.info.ju[k]])
    }
    /// 명령 하나(20 ms): 서보에 목표 q 를 보내고(dynamics::ServoSim) 물리 단계마다 포화 수
    pub(super) fn step(&mut self, q: &[f64; 6], sat: &mut [usize; 6]) {
        self.ps.servo.command(q);
        self.water_weight();
        for _ in 0..SUB {
            let idx = self.ps.idx;
            self.ps.servo.run(&mut self.ps.w, &idx, 1);
            let f = self.torque();
            for j in 0..6 {
                sat[j] += (f[j].abs() >= SAT * self.info.frange[j]) as usize;
            }
            self.liquid_step();
        }
    }
    /// 물체 i 를 쥐고 있을 때 집게에 실린 짐: (물체 질량, 무게 가운데) + 그 속 물(알갱이 무게, 가운데). 세계 m
    pub(super) fn load_of(&self, i: usize) -> Vec<(f64, V3)> {
        let info = self.info;
        let mut out = vec![(info.mass[i], self.to_world(i, info.geo[i].ps.com))];
        if let Some(l) = &info.liq {
            let m_p = 1000.0 * (2.0 * l.r).powi(3);
            let (mut n, mut c) = (0usize, [0.0; 3]);
            for p in self.liq.chunks(6) {
                let w = [p[0], p[1], p[2]];
                if liquid::inside(&info.geo[i].ms, self.to_obj(i, w)) {
                    n += 1;
                    c = kin::add(c, w);
                }
            }
            if n > 0 {
                out.push((m_p * n as f64, kin::scale(c, 1.0 / n as f64)));
            }
        }
        out
    }
    /// 물의 무게: 그릇마다 속에 든 알갱이 무게(알갱이 하나 = 지름 정육면체만큼의 물)를 그 알갱이들 가운데에 아래로 건다(명령마다)
    fn water_weight(&mut self) {
        let Some(l) = &self.info.liq else { return };
        let m_p = 1000.0 * (2.0 * l.r).powi(3);
        let info = self.info;
        let mut qf = vec![0.0; self.ps.w.qvel().len()];
        for i in (0..info.obj_body.len()).filter(|&i| info.geo[i].ms.hollow.is_some() && self.parked[i].is_none()) {
            let Some((_, v)) = info.obj_adr[i] else { continue };
            let (mut n, mut c) = (0usize, [0.0; 3]);
            for p in self.liq.chunks(6) {
                let w = [p[0], p[1], p[2]];
                if liquid::inside(&info.geo[i].ms, self.to_obj(i, w)) {
                    n += 1;
                    c = kin::add(c, w);
                }
            }
            if n == 0 {
                continue;
            }
            let c = kin::scale(c, 1.0 / n as f64);
            let f = [0.0, 0.0, -m_p * 9.81 * n as f64];
            // 자유 관절: 옮김 3 칸 = 세계 힘, 돌림 3 칸 = 몸체 틀 비틀림(몸체 원점 기준)
            let (o, r) = self.obj_pose(i);
            let tw = kin::cross(kin::sub(c, o), f);
            let tb = kin::mtv(&r, tw);
            qf[v..v + 3].copy_from_slice(&f);
            qf[v + 3..v + 6].copy_from_slice(&tb);
        }
        self.ps.w.set_applied(&qf);
    }
    /// 물 한 단계(물리 한 단계와 같은 길이): 물체 자세를 넘긴다
    fn liquid_step(&mut self) {
        let Some(l) = &self.info.liq else { return };
        let tf: Vec<f64> = (0..self.info.obj_body.len())
            .flat_map(|i| {
                let (r, t) = self.obj_tf(i);
                [r[0][0], r[0][1], r[0][2], r[1][0], r[1][1], r[1][2], r[2][0], r[2][1], r[2][2], t[0], t[1], t[2]]
            })
            .collect();
        l.step(&mut self.liq, &tf, DT / SUB as f64);
    }
    /// 물 알갱이 세기: 그릇마다 속에 든 수(물체 번호, 수), 책상에 떨어진 수, 책상 밖 바닥으로 떨어진 수, 그 밖(공중 · 다른 물체 위)
    pub(super) fn liquid_count(&self) -> (Vec<(usize, usize)>, usize, usize, usize) {
        let info = self.info;
        let vessels: Vec<usize> = (0..info.obj_body.len()).filter(|&i| info.geo[i].ms.hollow.is_some()).collect();
        let mut cnt = vec![0usize; vessels.len()];
        let (mut desk, mut floor, mut air) = (0, 0, 0);
        for p in self.liq.chunks(6) {
            let w = [p[0], p[1], p[2]];
            match vessels.iter().position(|&i| liquid::inside(&info.geo[i].ms, self.to_obj(i, w))) {
                Some(k) => cnt[k] += 1,
                None if w[2] < kin::DESK_Z - 0.05 => floor += 1,
                None if w[2] < kin::DESK_Z + 0.012 => desk += 1,
                None => air += 1,
            }
        }
        (vessels.into_iter().zip(cnt).collect(), desk, floor, air)
    }
    pub(super) fn contacts(&self) -> Vec<Con> {
        self.ps
            .w
            .contacts()
            .into_iter()
            .enumerate()
            .map(|(i, c)| {
                let (mut f, mut n) = ([0.0; 3], 0.0);
                unsafe { pp_world_contact_force(self.ptr(), i as c_int, f.as_mut_ptr(), &mut n) };
                Con { a: c.geom[0], b: c.geom[1], depth: -c.dist, pos: c.pos, normal: c.normal, force: f, n }
            })
            .collect()
    }
    pub(super) fn obj_pose(&self, i: usize) -> (V3, M3) {
        if let Some((p, r, _)) = &self.parked[i] {
            return (*p, *r);
        }
        let (p, q) = self.ps.w.body_pose(self.info.obj_body[i]);
        (p, kin::quat_mat(q))
    }
    /// 물체마다 놓인 자리 → 지금 변환(렌더러 · 스트림)
    pub(super) fn deltas(&self) -> Vec<Option<[f64; 12]>> {
        (0..self.info.obj_body.len())
            .map(|i| {
                let (p, r) = self.obj_pose(i);
                let t = kin::sub(p, kin::mv(&r, self.info.placed[i]));
                Some([r[0][0], r[0][1], r[0][2], r[1][0], r[1][1], r[1][2], r[2][0], r[2][1], r[2][2], t[0], t[1], t[2]])
            })
            .collect()
    }
    pub(super) fn geom(&self, g: usize) -> (V3, [f64; 9]) {
        let (mut p, mut m) = ([0.0; 3], [0.0; 9]);
        unsafe { pp_world_geom(self.ptr(), g as c_int, p.as_mut_ptr(), m.as_mut_ptr(), std::ptr::null_mut(), std::ptr::null_mut()) };
        (p, m)
    }
    /// 팔 geom 의 세계 축 정렬 상자(가장 작은, 가장 큰)
    pub(super) fn arm_box(&self, g: usize, bb: &[f64; 6]) -> (V3, V3) {
        let (p, m) = self.geom(g);
        let c: V3 = std::array::from_fn(|i| p[i] + (0..3).map(|j| m[3 * i + j] * bb[j]).sum::<f64>());
        let h: V3 = std::array::from_fn(|i| (0..3).map(|j| m[3 * i + j].abs() * bb[3 + j]).sum::<f64>());
        (kin::sub(c, h), kin::add(c, h))
    }
    /// 두 패드 사이 틈(m): 고정 패드 x 축(턱이 닫히는 축)을 따라 두 상자 사이
    pub(super) fn pad_gap(&self) -> f64 {
        let i = self.info;
        let bb = |g: usize| i.arm_geoms.iter().find(|x| x.0 == g).map(|x| x.1).unwrap_or([0.0; 6]);
        let (pf, mf) = self.geom(i.pads[0]);
        let (pm, mm) = self.geom(i.pads[1]);
        let ax = [mf[0], mf[3], mf[6]];
        let ext = |m: &[f64; 9], b: &[f64; 6]| (0..3).map(|k| (ax[0] * m[k] + ax[1] * m[3 + k] + ax[2] * m[6 + k]).abs() * b[3 + k]).sum::<f64>();
        kin::dot(kin::sub(pm, pf), ax).abs() - ext(&mf, &bb(i.pads[0])) - ext(&mm, &bb(i.pads[1]))
    }
    /// 물체 i 의 지금 틀: 원점(놓인 바닥 가운데 높이 중간), 주축 · 부축 · 위 축, 반 높이
    pub(super) fn obj_frame(&self, i: usize) -> (V3, V3, V3, V3, f64) {
        let s = &self.info.shape[i];
        let (p, r) = self.obj_pose(i);
        let t = kin::sub(p, kin::mv(&r, self.info.placed[i]));
        let o0 = [s.c[0], s.c[1], 0.5 * (s.top + s.bottom)];
        let (sy, cy) = s.yaw.sin_cos();
        (kin::add(kin::mv(&r, o0), t), kin::mv(&r, [cy, sy, 0.0]), kin::mv(&r, [-sy, cy, 0.0]), kin::col(&r, 2), 0.5 * (s.top - s.bottom))
    }
    /// 물체 i 의 지금 세계 축 정렬 상자(놓인 모양 상자를 돌린 것)
    pub(super) fn obj_box(&self, i: usize) -> (V3, V3) {
        let s = &self.info.shape[i];
        let (o, l, w, z, hh) = self.obj_frame(i);
        let h: V3 = std::array::from_fn(|k| l[k].abs() * s.len / 2.0 + w[k].abs() * s.wid / 2.0 + z[k].abs() * hh);
        (kin::sub(o, h), kin::add(o, h))
    }
    /// 물체 i 의 지금 변환: 세계 = R · (물체 틀 점) + t (물체 틀 = 놓인 자리 세계)
    pub(super) fn obj_tf(&self, i: usize) -> (M3, V3) {
        let (p, r) = self.obj_pose(i);
        (r, kin::sub(p, kin::mv(&r, self.info.placed[i])))
    }
    pub(super) fn to_obj(&self, i: usize, p: V3) -> V3 {
        let (r, t) = self.obj_tf(i);
        kin::mtv(&r, kin::sub(p, t))
    }
    pub(super) fn to_world(&self, i: usize, p: V3) -> V3 {
        let (r, t) = self.obj_tf(i);
        kin::add(kin::mv(&r, p), t)
    }
    /// 세계 점 p 가 물체 i 의 어느 부위인가(진짜 메쉬 모양 기준, 물리 껍질이 메운 곳이면 그렇게 적는다)
    pub(super) fn part_of(&self, i: usize, p: V3) -> String {
        let g = &self.info.geo[i];
        g.ms.part(self.to_obj(i, p), Some(&g.ps))
    }
    /// 관절만 놓아 본다(물리 없이, 물체는 그대로): 운동학 검사용. 끝나면 load 로 되돌릴 것
    pub(super) fn kin_set(&mut self, q: &[f64; 6]) {
        let mut qp = self.ps.w.qpos();
        for k in 0..6 {
            qp[self.info.jq[k]] = q[k];
        }
        self.ps.w.set_state(Some(&qp), None, None);
        self.ps.w.forward();
    }
    /// 지금 닫는 축(세계, 고정 턱 → 움직이는 턱)
    pub(super) fn close_axis(&self, robot: &Robot, q: &[f64; 6]) -> V3 {
        kin::mv(&robot.tcp(q).r, self.info.jaw.c_tcp)
    }
    /// 패드마다 닿은 물체와 부위("o3 rim top")
    pub(super) fn pad_parts(&self) -> [Option<String>; 2] {
        let info = self.info;
        let mut out = [None, None];
        for c in self.contacts() {
            for k in 0..2 {
                let other = if c.a == info.pads[k] { c.b } else if c.b == info.pads[k] { c.a } else { continue };
                if let Some(i) = info.obj(other) {
                    if out[k].is_none() {
                        out[k] = Some(format!("o{i} {}", self.part_of(i, c.pos)));
                    }
                }
            }
        }
        out
    }
}

/// 집게를 잰다(쉬는 자세, 관절만 놓아 봄): 집게 각마다 패드 틈, 패드 상자를 집게 기준점 틀로 옮겨 턱 두께 · 옆 폭 · 기준점 아래 손끝 · 패드 길이, 닫는 축
pub(super) fn jaw_model(rig: &mut Rig, robot: &Robot, q0: &[f64; 6], xml: &Path) -> JawModel {
    let info = rig.info;
    let mut jm = JawModel::default();
    let n = jm.table.len();
    for k in 0..n {
        let g = GRIP_RANGE.0 + (GRIP_RANGE.1 - GRIP_RANGE.0) * k as f64 / (n - 1) as f64;
        let mut q = *q0;
        q[5] = g;
        rig.kin_set(&q);
        jm.table[k] = (g, rig.pad_gap());
    }
    jm.n = n;
    // 움직이는 패드가 닿는 높이: 집게 각마다 패드 상자(9×9×9 격자 점)에서 닫는 축으로 고정 패드에 가장 가까운 점의 (닫는 축 거리, 접근 축 자리).
    // 벌릴수록 움직이는 패드는 경첩 쪽(기준점 위)으로 올라가므로, 넓은 물체는 고정 패드보다 높은 곳에서 닿는다
    let pm_k = info.arm_geoms.iter().find(|x| x.0 == info.pads[1]).map(|x| x.1).unwrap_or([0.0; 6]);
    let pf_k = info.arm_geoms.iter().find(|x| x.0 == info.pads[0]).map(|x| x.1).unwrap_or([0.0; 6]);
    let mut mov = vec![];
    for k in 0..n {
        let mut q = *q0;
        q[5] = jm.table[k].0;
        rig.kin_set(&q);
        let tcp = robot.tcp(&q);
        let (pf, mf) = rig.geom(info.pads[0]);
        let (pm, mm) = rig.geom(info.pads[1]);
        let mut ax = [mf[0], mf[3], mf[6]];
        if kin::dot(kin::sub(pm, pf), ax) < 0.0 {
            ax = kin::scale(ax, -1.0);
        }
        let a = kin::col(&tcp.r, 0);
        // 고정 패드의 안쪽 면(닫는 축)과 손끝(접근 축), 기준점에서
        let hf: V3 = [pf_k[3], pf_k[4], pf_k[5]];
        let cf: V3 = std::array::from_fn(|i| pf[i] + (0..3).map(|j| mf[3 * i + j] * pf_k[j]).sum::<f64>());
        let ext = |d: V3| (0..3).map(|k| (d[0] * mf[k] + d[1] * mf[3 + k] + d[2] * mf[6 + k]).abs() * hf[k]).sum::<f64>();
        let (face, tip_a) = (kin::dot(kin::sub(cf, tcp.p), ax) + ext(ax), kin::dot(kin::sub(cf, tcp.p), a) + ext(a));
        let mut pts = vec![];
        for i in 0..=8 {
            for j in 0..=8 {
                for l in 0..=8 {
                    let loc = [pm_k[0] + pm_k[3] * (i as f64 / 4.0 - 1.0), pm_k[1] + pm_k[4] * (j as f64 / 4.0 - 1.0), pm_k[2] + pm_k[5] * (l as f64 / 4.0 - 1.0)];
                    let w: V3 = std::array::from_fn(|r| pm[r] + (0..3).map(|c| mm[3 * r + c] * loc[c]).sum::<f64>());
                    let d = kin::sub(w, tcp.p);
                    pts.push((kin::dot(d, ax), kin::dot(d, a)));
                }
            }
        }
        // 손끝에서 높이 h 까지의 가장 좁은 틈. 진짜 턱 메시는 상자보다 안쪽으로 1–3 mm 나온 데가 있어 그만큼 뺀다
        const MESH: f64 = 0.003;
        let mut low = [f64::INFINITY; geom::LOW_N];
        for l in 0..=64 {
            for s in [-1.0, 1.0] {
                for t in [-1.0, 1.0] {
                    // 가장 긴 변을 따라 네 모서리
                    let long = (3..6).max_by(|&i, &j| pm_k[i].total_cmp(&pm_k[j])).unwrap_or(4) - 3;
                    let u = [l as f64 / 32.0 - 1.0, s, t];
                    let loc: V3 = std::array::from_fn(|c| pm_k[c] + pm_k[3 + c] * u[(c + 3 - long) % 3]);
                    let w: V3 = std::array::from_fn(|r| pm[r] + (0..3).map(|c| mm[3 * r + c] * loc[c]).sum::<f64>());
                    let d = kin::sub(w, tcp.p);
                    let h = ((tip_a - kin::dot(d, a)).max(0.0) / geom::LOW_STEP).ceil() as usize;
                    if let Some(x) = low.get_mut(h) {
                        *x = x.min(kin::dot(d, ax) - face - MESH);
                    }
                }
            }
        }
        // 손끝에서 위로 쌓는다. 움직이는 턱이 아직 없는 높이는 NO_JAW
        (0..geom::LOW_N).fold(geom::NO_JAW, |m, h| {
            low[h] = low[h].min(m);
            low[h]
        });
        jm.jaw.low[k] = low;
        // 닿는 띠: 가장 가까운 면에서 2 mm 안 점들의 접근 축 자리 평균(거의 나란한 패드는 패드 가운데, 기운 패드는 가까운 끝)
        let cmin = pts.iter().map(|x| x.0).fold(f64::INFINITY, f64::min);
        let band: Vec<f64> = pts.iter().filter(|x| x.0 <= cmin + 0.002).map(|x| x.1).collect();
        mov.push((cmin, band.iter().sum::<f64>() / band.len().max(1) as f64));
    }
    // 틈 → 닿는 높이 표(틈이 커지는 차례로 16 칸)
    for (s, k) in (0..16).map(|s| (s, s * (n - 1) / 15)) {
        jm.jaw.mov[s] = [mov[k].0, mov[k].1];
    }
    let mut q = *q0;
    q[5] = GRIP_RANGE.1;
    rig.kin_set(&q);
    let tcp = robot.tcp(&q);
    let bb = |g: usize| info.arm_geoms.iter().find(|x| x.0 == g).map(|x| x.1).unwrap_or([0.0; 6]);
    // 패드 상자: 집게 기준점 틀(x = 접근, 닫는 축, 옆)의 가운데와 반 길이
    let pad = |g: usize| -> (V3, V3, [f64; 9]) {
        let (p, m) = rig.geom(g);
        let b = bb(g);
        let c: V3 = std::array::from_fn(|i| p[i] + (0..3).map(|j| m[3 * i + j] * b[j]).sum::<f64>());
        (c, [b[3], b[4], b[5]], m)
    };
    let (cf, hf, mf) = pad(info.pads[0]);
    let (cm, hm, mm) = pad(info.pads[1]);
    let mut ax = [mf[0], mf[3], mf[6]];
    if kin::dot(kin::sub(cm, cf), ax) < 0.0 {
        ax = kin::scale(ax, -1.0);
    }
    jm.c_tcp = kin::mtv(&tcp.r, ax);
    let a = kin::col(&tcp.r, 0);
    let h = kin::cross(a, ax);
    let ext = |m: &[f64; 9], hb: V3, d: V3| (0..3).map(|k| (d[0] * m[k] + d[1] * m[3 + k] + d[2] * m[6 + k]).abs() * hb[k]).sum::<f64>();
    jm.jaw.thick_f = 2.0 * ext(&mf, hf, ax);
    // 움직이는 패드 두께: 상자의 가장 얇은 변(벌린 각에서 닫는 축 투영은 비스듬한 상자의 길이라 크게 나온다)
    jm.jaw.thick_m = 2.0 * hm[0].min(hm[1]).min(hm[2]);
    let _ = (&mm, ext(&mm, hm, ax));
    jm.jaw.half_w = ext(&mf, hf, h).max(ext(&mm, hm, h));
    let fa = kin::dot(kin::sub(cf, tcp.p), a);
    jm.jaw.below = (fa + ext(&mf, hf, a)).max(0.0);
    jm.jaw.len = -(fa - ext(&mf, hf, a));
    jm.jaw.max_open = jm.table[..n].iter().map(|x| x.1).fold(0.0, f64::max);
    // 패드 마찰(MJCF fixed_jaw_pad friction: 미끄럼 · 비틀림), 물체 마찰(1, 0.01)과 큰 쪽
    let t = std::fs::read_to_string(xml).unwrap_or_default();
    if let Some(el) = t.split('<').find(|e| e.contains("name=\"fixed_jaw_pad\"")) {
        if let Some(f) = el.split(" friction=\"").nth(1).and_then(|s| s.split('"').next()) {
            let v: Vec<f64> = f.split_whitespace().filter_map(|x| x.parse().ok()).collect();
            jm.mu = v.first().copied().unwrap_or(1.0).max(1.0);
            jm.mu_t = v.get(1).copied().unwrap_or(0.01).max(0.01);
        }
    }
    jm.tau = info.frange[5];
    jm
}

/// 재울 물체 고르기: 명령 자세를 관절만 놓아 보며(물리 없이) 팔 상자가 5 cm, 집게 끝이 5 cm + 목표 물체 대각선(들고 옮기는 몫) 안으로 오는 물체,
/// 목표 물체, 그 물체들과 1 cm 안에 붙어 있는 물체는 깨워 두고 나머지를 재운다. 결과는 프로그램만으로 정해진다(같은 프로그램 = 같은 결과).
fn park_plan(rig: &mut Rig, robot: &Robot, start: &Snap, p: &Prog, goal: &Goal) -> Vec<usize> {
    let info = rig.info;
    let n = info.obj_body.len();
    rig.load(start);
    let boxes: Vec<(V3, V3)> = (0..n).map(|i| rig.obj_box(i)).collect();
    let mut awake = vec![false; n];
    if let Some(t) = goal.target {
        if t < n {
            awake[t] = true;
        }
    }
    if info.liq.is_some() {
        (0..n).filter(|&i| info.geo[i].ms.hollow.is_some()).for_each(|i| awake[i] = true);
    }
    let carry = 0.05 + goal.target.filter(|&t| t < n).map_or(0.05, |t| {
        let s = &info.shape[t];
        (s.len * s.len + s.wid * s.wid + (s.top - s.bottom).powi(2)).sqrt()
    });
    let mut qp = rig.ps.w.qpos();
    let mut check = |q: &[f64; 6], rig: &mut Rig, awake: &mut Vec<bool>| {
        for k in 0..6 {
            qp[info.jq[k]] = q[k];
        }
        rig.ps.w.set_state(Some(&qp), None, None);
        rig.ps.w.forward();
        let tip = robot.tcp(q).p;
        let tb = (tip.map(|x| x - carry), tip.map(|x| x + carry));
        for i in 0..n {
            if awake[i] {
                continue;
            }
            if box_dist(&tb, &boxes[i]) <= 0.0 || info.arm_geoms.iter().any(|(g, bb)| box_dist(&rig.arm_box(*g, bb), &boxes[i]) < 0.05) {
                awake[i] = true;
            }
        }
    };
    check(&start.target, rig, &mut awake);
    for (k, q) in p.cmds.iter().enumerate() {
        if k % 2 == 1 || k + 1 == p.cmds.len() {
            check(q, rig, &mut awake);
        }
    }
    loop {
        let more: Vec<usize> = (0..n).filter(|&i| !awake[i] && (0..n).any(|j| awake[j] && box_dist(&boxes[i], &boxes[j]) < 0.01)).collect();
        if more.is_empty() {
            break;
        }
        more.iter().for_each(|&i| awake[i] = true);
    }
    rig.load(start);
    (0..n).filter(|&i| !awake[i]).collect()
}

/// 재우기를 고르고 돌린다. 재운 물체에 팔 · 움직인 물체가 다가오면 그 물체를 깨워 처음부터 다시(결과는 깨운 채 돌린 것과 같다)
pub(super) fn simulate_auto(rig: &mut Rig, robot: &Robot, start: &Snap, rest: &[(V3, M3)], p: &Prog, goal: &Goal, o: &RunOpt) -> (Out, Vec<usize>) {
    let mut park = park_plan(rig, robot, start, p, goal);
    loop {
        let out = simulate(rig, robot, start, rest, p, goal, o, &park, None);
        if out.wake.is_empty() {
            return (out, park);
        }
        park.retain(|i| !out.wake.contains(i));
    }
}

pub(super) fn box_dist(a: &(V3, V3), b: &(V3, V3)) -> f64 {
    (0..3).map(|k| (a.0[k] - b.1[k]).max(b.0[k] - a.1[k]).max(0.0).powi(2)).sum::<f64>().sqrt()
}
