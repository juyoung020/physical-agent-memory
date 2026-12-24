//! 빠른 고리: 에이전트가 관절값을 쓰고 고칠 수 있는 보고를 받기까지의 왕복을 줄인다.
//!
//! - `compact`: 기본 보고. 판정 한 줄 + 첫 실패와 그 키의 고칠 때 볼 값 + 바로 붙여 넣을 고침(`fix.apply`) — 1 KB 안팎.
//! - `solve`: 에이전트의 프로그램을 돌리고, 첫 실패의 방향 고침(쥠 빗나감 · 덜 듦 · 놓은 자리 · 책상)을 그 국면의 키 묶음에 넣거나
//!   방향이 없는 실패(부딪힘 · 밀림 · 떨어뜨림 · 쓰러짐)는 작은 이동 · 시간 늘이기 변형을 모든 코어에서 한꺼번에 돌려 가장 나아간 것을 고른다.
//!   에이전트가 `free` 로 이름 붙인 키 · 관절만, 처음 값에서 `max_deg` 안으로만 민다. 바꾼 것을 그대로 돌려준다.
//! - `draft`: 대상 · 놓을 자리만으로 키 프로그램 뼈대(pre · down · close · lift · 지나기 · above · lower · open · retreat)를 IK 로 짓고,
//!   쥘 자리 · 놓을 때 돌림 · 지나는 자세 조합을 물리로 한꺼번에 돌려 가장 나은 것을 solve 로 마저 고친다.
use super::*;

/// 고치기 판 수 상한(판 하나 = 변형 여러 개를 한꺼번에)
const ROUNDS: usize = 12;
/// 묶음 판정: 집게 끝이 닫는 · 여는 키에서 이만큼 안이면 같은 국면(m)
const NEAR: f64 = 0.10;

/// 흔들기 사본: 대상 물체를 x · y 로 ±10 mm, 세로축으로 ±10° 옮긴 시작(기억의 가운데 오차 · 팔 오차를 견디나)
const JITTER: [(&str, [f64; 3]); 6] = [
    ("x+10mm", [0.01, 0.0, 0.0]),
    ("x-10mm", [-0.01, 0.0, 0.0]),
    ("y+10mm", [0.0, 0.01, 0.0]),
    ("y-10mm", [0.0, -0.01, 0.0]),
    ("yaw+10", [0.0, 0.0, 0.174_532_925]),
    ("yaw-10", [0.0, 0.0, -0.174_532_925]),
];

/// 평가한 프로그램 하나
#[derive(Clone)]
struct Ev {
    keys: Vec<Seg>,
    rep: Value,
    cost: f64,
    prog: Prog,
    done: usize,
    park: Vec<usize>,
}

impl Ev {
    fn ok(&self) -> bool {
        self.rep["ok"] == json!(true)
    }
}

/// 고칠 키 · 관절: 라벨마다 팔 관절 5 개 가운데 밀어도 되는 것
type Free = Vec<(String, [bool; 5])>;

fn rz(v: V3, a: f64) -> V3 {
    let (s, c) = a.sin_cos();
    [v[0] * c - v[1] * s, v[0] * s + v[1] * c, v[2]]
}

fn v3_of(v: &Value) -> Option<V3> {
    serde_json::from_value::<[f64; 3]>(v.clone()).ok()
}

/// 보고에서 고르기 값: 됨이면 놓은 오차만, 아니면 첫 실패가 늦을수록 · 고칠 거리가 짧을수록 낫다
fn cost(rep: &Value, dur: f64) -> f64 {
    let pe = rep["target"]["place_err_mm"].as_f64().unwrap_or(0.0);
    if rep["ok"] == json!(true) {
        return 0.02 * pe + 0.05 * dur;
    }
    let f = &rep["first_failure"];
    let t = f["t"].as_f64().unwrap_or(0.0);
    let fix = v3_of(&f["fix_mm"]).map_or(0.0, |c| kin::norm(c));
    let nf = rep["failures"].as_array().map_or(1, |v| v.len()) as f64;
    // 붓기: 덜 부은 몫(못 부었으면 1)
    let pour = rep["liquid"]["poured"]["share"].as_f64().map_or(0.0, |s| 300.0 * (1.0 - s));
    1000.0 + 40.0 * (dur - t).max(0.0) + 10.0 * nf + fix.min(300.0) + pour
}

/// 프로그램(라디안 절대값 키) → 컴파일할 JSON(보간 · 시간 맞춤은 처음 프로그램 것)
fn prog_json(keys: &[Seg], base: &Value) -> Value {
    let mut j = json!({"keys": keys.iter().map(|s| json!({"label": s.label, "t": s.t1, "q": s.q})).collect::<Vec<_>>()});
    for k in ["interp"] {
        if let Some(v) = base.get(k) {
            j[k] = v.clone();
        }
    }
    j
}

/// 돌려줄 때와 같은 반올림(0.01°, 0.01 s)을 한 키: 고르기 · 고치기는 이것을 돌려, 돌려준 프로그램이 곧 검증한 프로그램이다
fn rounded(keys: &[Seg]) -> Vec<Seg> {
    keys.iter().map(|s| Seg { label: s.label.clone(), t0: r2(s.t0), t1: r2(s.t1), q: s.q.map(|x| r2(x.to_degrees()).to_radians()) }).collect()
}

/// 에이전트에게 돌려줄 키(도, 0.01)
fn keys_out(keys: &[Seg]) -> Value {
    json!(keys.iter().map(|s| json!({"label": s.label, "t": r2(s.t1), "q": s.q.map(|x| r2(x.to_degrees()))})).collect::<Vec<_>>())
}

/// 처음 키와 비교한 바뀐 값(도 · s)
fn changes(orig: &[Seg], now: &[Seg]) -> Value {
    let mut m = serde_json::Map::new();
    for (i, s) in now.iter().enumerate() {
        let mut c = serde_json::Map::new();
        match orig.iter().find(|o| o.label == s.label) {
            Some(o) => {
                for j in 0..6 {
                    let d = (s.q[j] - o.q[j]).to_degrees();
                    if d.abs() >= 0.05 {
                        c.insert(SHORT[j].into(), json!(r2(d)));
                    }
                }
                if (s.t1 - o.t1).abs() >= 0.01 {
                    c.insert("t".into(), json!(r2(s.t1 - o.t1)));
                }
            }
            None => {
                c.insert("new_key_at".into(), json!(i));
            }
        }
        if !c.is_empty() {
            m.insert(s.label.clone(), Value::Object(c));
        }
    }
    Value::Object(m)
}

/// 작은 감쇠 최소제곱: dq = Jᵀ (J Jᵀ + λI)⁻¹ e, 쓰지 않는 관절 기둥은 0
fn dls(rows: &[[f64; 5]], e: &[f64], mask: [bool; 5]) -> [f64; 5] {
    let n = rows.len();
    let r: Vec<[f64; 5]> = rows.iter().map(|x| std::array::from_fn(|j| if mask[j] { x[j] } else { 0.0 })).collect();
    let mut a = vec![vec![0.0; n + 1]; n];
    for i in 0..n {
        for k in 0..n {
            a[i][k] = (0..5).map(|j| r[i][j] * r[k][j]).sum::<f64>() + if i == k { 1e-6 } else { 0.0 };
        }
        a[i][n] = e[i];
    }
    for i in 0..n {
        let piv = (i..n).max_by(|x, y| a[*x][i].abs().total_cmp(&a[*y][i].abs())).unwrap();
        a.swap(i, piv);
        for k in 0..n {
            if k != i {
                let f = a[k][i] / a[i][i];
                for c in i..=n {
                    a[k][c] -= f * a[i][c];
                }
            }
        }
    }
    let y: Vec<f64> = (0..n).map(|i| a[i][n] / a[i][i]).collect();
    std::array::from_fn(|j| (0..n).map(|i| r[i][j] * y[i]).sum())
}

/// 회전 행렬 → 회전 벡터(축 × 각)
fn rotvec(m: &M3) -> V3 {
    let c = ((m[0][0] + m[1][1] + m[2][2] - 1.0) / 2.0).clamp(-1.0, 1.0);
    let a = c.acos();
    let v = [m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1]];
    let s = a.sin();
    if a < 1e-9 {
        return [0.0; 3];
    }
    if s < 1e-4 {
        // 180° 가까이: 대각에서 축
        let ax = [((m[0][0] + 1.0) / 2.0).max(0.0).sqrt(), ((m[1][1] + 1.0) / 2.0).max(0.0).sqrt(), ((m[2][2] + 1.0) / 2.0).max(0.0).sqrt()];
        return kin::scale(ax, a);
    }
    kin::scale(v, a / (2.0 * s))
}

/// 집게 기준점 자세 IK(위치 + 자세 3 축, 관절 5 개라 최소제곱): (관절, 위치 오차 m, 자세 오차 deg)
fn ik_pose(robot: &Robot, p: V3, r: &M3, seeds: &[[f64; 5]]) -> Option<([f64; 5], f64, f64)> {
    let lim = robot.limits;
    let err = |q: &[f64; 5]| -> [f64; 6] {
        let t = robot.tcp(&[q[0], q[1], q[2], q[3], q[4], 0.0]);
        let ep = kin::sub(p, t.p);
        let rt = [[t.r[0][0], t.r[1][0], t.r[2][0]], [t.r[0][1], t.r[1][1], t.r[2][1]], [t.r[0][2], t.r[1][2], t.r[2][2]]];
        let er = rotvec(&kin::mm(r, &rt));
        [ep[0], ep[1], ep[2], 0.05 * er[0], 0.05 * er[1], 0.05 * er[2]]
    };
    let mut best: Option<([f64; 5], f64, f64)> = None;
    for s in seeds {
        let mut q = *s;
        for _ in 0..120 {
            let e = err(&q);
            let mut jac = [[0.0; 5]; 6];
            for k in 0..5 {
                let mut q2 = q;
                q2[k] += 1e-5;
                let e2 = err(&q2);
                for i in 0..6 {
                    jac[i][k] = -(e2[i] - e[i]) / 1e-5;
                }
            }
            // (JᵀJ + λI) dq = Jᵀ e
            let mut a = [[0.0f64; 6]; 5];
            for i in 0..5 {
                for k in 0..5 {
                    a[i][k] = (0..6).map(|m| jac[m][i] * jac[m][k]).sum::<f64>() + if i == k { 1e-5 } else { 0.0 };
                }
                a[i][5] = (0..6).map(|m| jac[m][i] * e[m]).sum();
            }
            for i in 0..5 {
                let piv = (i..5).max_by(|x, y| a[*x][i].abs().total_cmp(&a[*y][i].abs())).unwrap();
                a.swap(i, piv);
                for k in 0..5 {
                    if k != i {
                        let f = a[k][i] / a[i][i];
                        for c in i..6 {
                            a[k][c] -= f * a[i][c];
                        }
                    }
                }
            }
            let mut dq: [f64; 5] = std::array::from_fn(|i| a[i][5] / a[i][i]);
            let m = dq.iter().map(|x| x.abs()).fold(0.0, f64::max);
            if m > 0.2 {
                dq = dq.map(|x| x * 0.2 / m);
            }
            for k in 0..5 {
                q[k] = (q[k] + dq[k]).clamp(lim[k].0, lim[k].1);
            }
            if m < 1e-6 {
                break;
            }
        }
        let e = err(&q);
        let pe = (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt();
        let ae = (e[3] * e[3] + e[4] * e[4] + e[5] * e[5]).sqrt() / 0.05;
        if best.is_none_or(|b| pe + 0.05 * ae < b.1 + 0.05 * b.2.to_radians()) {
            best = Some((q, pe, ae.to_degrees()));
        }
    }
    best
}

impl<'m> Sess<'m> {
    /// 집게 끝을 c(세계 m)만큼 옮기는 관절값: 기울기 유지(keep_tilt) 또는 위치만, 쓸 관절만, 범위 안. 세 번 고쳐 선형 오차를 없앤다
    fn shift(&self, q: &[f64; 6], c: V3, mask: [bool; 5], keep_tilt: bool) -> [f64; 6] {
        let robot = &self.robot;
        let tip = |q: &[f64; 6]| robot.tcp(q).p;
        let az = |q: &[f64; 6]| kin::col(&robot.tcp(q).r, 0)[2];
        let (want, a0) = (kin::add(tip(q), c), az(q));
        let mut x = *q;
        for _ in 0..3 {
            let (p, a) = (tip(&x), az(&x));
            let mut jp = [[0.0; 5]; 4];
            for j in 0..5 {
                let mut x2 = x;
                x2[j] += 1e-5;
                let (p2, a2) = (tip(&x2), az(&x2));
                for i in 0..3 {
                    jp[i][j] = (p2[i] - p[i]) / 1e-5;
                }
                jp[3][j] = 0.3 * (a2 - a) / 1e-5;
            }
            let e = kin::sub(want, p);
            let dq = if keep_tilt { dls(&jp, &[e[0], e[1], e[2], 0.3 * (a0 - a)], mask) } else { dls(&jp[..3], &e, mask) };
            for j in 0..5 {
                x[j] = (x[j] + dq[j]).clamp(self.info.range[j].0, self.info.range[j].1);
            }
        }
        x
    }

    /// 키 k 가 든 국면 묶음: 쥠(닫는 키와 그 앞 가까운 키) · 놓음(여는 키 앞뒤 가까운 키). 그 밖은 팔 관절이 같은 이웃 키와 함께
    fn group_of(&self, keys: &[Seg], k: usize) -> Vec<usize> {
        let n = keys.len();
        let tip = |i: usize| self.robot.tcp(&keys[i].q).p;
        let g = |i: usize| keys[i].q[5];
        let near = |a: usize, b: usize| kin::norm(kin::sub(tip(a), tip(b))) < NEAR;
        let same = |a: usize, b: usize| (0..5).all(|j| (keys[a].q[j] - keys[b].q[j]).abs() < 0.01);
        let close = (1..n).find(|&i| g(i - 1) - g(i) > 0.1745);
        let open = close.and_then(|c| (c + 1..n).find(|&i| g(i) - g(i - 1) > 0.1745));
        // lo: 뒤로 갈 수 있는 첫 키, back · fwd: 가까우면 묶음(아니면 같은 자세만)
        let around = |c: usize, lo: usize, back: bool, fwd: bool| -> Vec<usize> {
            let mut v = vec![c];
            let mut i = c;
            while i > lo && (if back { near(i - 1, c) } else { same(i - 1, c) }) {
                i -= 1;
                v.push(i);
            }
            let mut i = c;
            while i + 1 < n && (if fwd { near(i + 1, c) } else { same(i + 1, c) }) {
                i += 1;
                v.push(i);
            }
            v.sort();
            v
        };
        if let Some(c) = close {
            let gg = around(c, 0, true, false);
            if gg.contains(&k) {
                return gg;
            }
            if let Some(o) = open {
                let pg = around(o, c + 1, true, true);
                if pg.contains(&k) {
                    return pg;
                }
            }
        }
        around(k, 0, false, false)
    }

    /// 묶음의 키마다 집게 끝을 c 만큼(고칠 수 있는 키 · 관절만, 처음 값에서 max_dev 안)
    fn shift_group(&self, keys: &[Seg], orig: &[Seg], grp: &[usize], free: &Free, c: V3, keep_tilt: bool, max_dev: f64) -> Option<Vec<Seg>> {
        let mut out = keys.to_vec();
        let mut any = false;
        for &i in grp {
            let Some((_, mask)) = free.iter().find(|f| f.0 == keys[i].label) else { continue };
            let mut q = self.shift(&keys[i].q, c, *mask, keep_tilt);
            if let Some(o) = orig.iter().find(|o| o.label == keys[i].label) {
                for j in 0..5 {
                    q[j] = q[j].clamp(o.q[j] - max_dev, o.q[j] + max_dev);
                }
            }
            any |= (0..5).any(|j| (q[j] - keys[i].q[j]).abs() > 1e-4);
            out[i].q = q;
        }
        any.then_some(out)
    }

    /// 키 i 구간을 k 배로(뒤 키들은 그만큼 밀림)
    fn stretch(keys: &[Seg], idx: &[usize], k: f64) -> Vec<Seg> {
        let mut out = keys.to_vec();
        let mut t = 0.0;
        let mut prev = 0.0;
        for (i, s) in out.iter_mut().enumerate() {
            let d = s.t1 - prev;
            prev = s.t1;
            s.t0 = t;
            t += if idx.contains(&i) { d * k } else { d };
            s.t1 = t;
        }
        out
    }

    /// 여러 프로그램을 같은 시작 · 목표로 모든 코어에서 돌린다(물리 세계는 스레드마다 하나)
    fn eval_many(&self, start: &Snap, goal: &Goal, base: &Value, list: Vec<(String, Vec<Seg>)>) -> Vec<(String, Ev)> {
        let (model, info, robot, rest, q0) = (self.model, self.info, &self.robot, &self.rest, self.scene.q0);
        let o = RunOpt { level: 5, trace: None, until: None, full: false };
        let (vmax, amax) = (self.vmax, self.amax);
        list.into_par_iter()
            .map_init(
                || Rig::new(model, info, &q0).ok(),
                |rig, (name, keys)| {
                    let rig = rig.as_mut()?;
                    let keys = rounded(&keys);
                    let prog = compile(&prog_json(&keys, base), &start.target, false, &vmax, &amax).ok()?;
                    let (out, park) = simulate_auto(rig, robot, start, rest, &prog, goal, &o);
                    let dur = prog.segs.last().map_or(0.0, |s| s.t1);
                    Some((name, Ev { cost: cost(&out.report, dur), keys, rep: out.report, prog, done: out.done, park }))
                },
            )
            .flatten()
            .collect()
    }

    /// 다음 판 변형: 첫 실패에 방향 고침이 있으면 그 이동을 국면 묶음에(배율 · 기울기 유지 여부), 없으면 작은 이동 · 시간 늘이기
    fn proposals(&self, ev: &Ev, orig: &[Seg], free: &Free, max_dev: f64, mag: f64) -> Vec<(String, Vec<Seg>)> {
        let keys = &ev.keys;
        let n = keys.len();
        let f = &ev.rep["first_failure"];
        let why = f["why"].as_str().unwrap_or("");
        let kf = f["kf"].as_str().unwrap_or("");
        let k = keys.iter().position(|s| s.label == kf).unwrap_or(n - 1);
        let is_free = |i: usize| free.iter().any(|x| x.0 == keys[i].label);
        // 실패 키가 고칠 수 없는 키면 그 앞에서 가장 가까운 고칠 수 있는 키의 묶음
        let k = (0..=k).rev().find(|&i| is_free(i)).unwrap_or(k);
        let grp = self.group_of(keys, k);
        let mut out = vec![];
        let mut add = |name: String, v: Option<Vec<Seg>>| {
            if let Some(v) = v {
                out.push((name, v));
            }
        };
        let lbls = grp.iter().map(|&i| keys[i].label.as_str()).collect::<Vec<_>>().join("+");
        if why.contains("beyond its limit") {
            let mut v = keys.clone();
            for (i, s) in v.iter_mut().enumerate() {
                if is_free(i) {
                    for j in 0..6 {
                        s.q[j] = s.q[j].clamp(self.info.range[j].0, self.info.range[j].1);
                    }
                }
            }
            add("clamp to joint ranges".into(), Some(v));
        }
        if let Some(c) = v3_of(&f["fix_mm"]).map(|c| c.map(|x| x / 1000.0)) {
            for s in [1.0, 0.6, 1.5] {
                for kt in [true, false] {
                    let cc = kin::scale(c, s * mag);
                    add(format!("{lbls} tip {:?} mm{}", mm3(cc), if kt { "" } else { " (tilt free)" }), self.shift_group(keys, orig, &grp, free, cc, kt, max_dev));
                }
            }
        } else {
            let st = 0.008 * mag;
            for (d, nm) in [([st, 0.0, 0.0], "+x"), ([-st, 0.0, 0.0], "-x"), ([0.0, st, 0.0], "+y"), ([0.0, -st, 0.0], "-y"), ([0.0, 0.0, 1.5 * st], "+z"), ([0.0, 0.0, -st], "-z")] {
                add(format!("{lbls} tip {nm} {:.0} mm", kin::norm(d) * 1000.0), self.shift_group(keys, orig, &grp, free, d, true, max_dev));
            }
            if grp.iter().all(|&i| is_free(i)) {
                add(format!("{lbls} slower x{:.1}", 1.0 + 0.6 * mag), Some(Self::stretch(keys, &grp, 1.0 + 0.6 * mag)));
            }
            // 부딪힘 · 다른 물체 밀림: 실패 키 · 앞 키(지나는 자세) · 둘 다를 들어 올림
            if why.contains(" hit ") || why.contains("self-collision") || why.contains(" moved ") {
                let pg = if grp[0] > 0 { self.group_of(keys, grp[0] - 1) } else { vec![] };
                let both: Vec<usize> = pg.iter().chain(grp.iter()).copied().collect();
                for (g2, dz) in [(&grp, 0.03), (&grp, 0.06), (&pg, 0.03), (&pg, 0.06), (&both, 0.04)] {
                    if g2.is_empty() {
                        continue;
                    }
                    let l2 = g2.iter().map(|&i| keys[i].label.as_str()).collect::<Vec<_>>().join("+");
                    add(format!("{l2} tip +z {:.0} mm", dz * mag * 1000.0), self.shift_group(keys, orig, g2, free, [0.0, 0.0, dz * mag], true, max_dev));
                }
            }
            // 덜 부음: pour 키(같은 자세 hold 함께)의 손목 · 팔꿈치를 더 · 덜 기울임
            if why.starts_with("poured") {
                if let Some(pk) = keys.iter().position(|s| s.label == "pour") {
                    let pg = self.group_of(keys, pk);
                    for (j, dd) in [(3usize, 12.0f64), (3, -12.0), (2, 12.0), (2, -12.0), (4, 20.0), (4, -20.0)] {
                        let mut v = keys.clone();
                        for &i in pg.iter().filter(|&&i| is_free(i)) {
                            v[i].q[j] = (v[i].q[j] + (dd * mag).to_radians()).clamp(self.info.range[j].0, self.info.range[j].1);
                        }
                        add(format!("pour {} {:+.0}°", SHORT[j], dd * mag), Some(v));
                    }
                }
            }
            let c = (1..n).find(|&i| keys[i - 1].q[5] - keys[i].q[5] > 0.1745);
            let o = c.and_then(|c| (c + 1..n).find(|&i| keys[i].q[5] - keys[i - 1].q[5] > 0.1745));
            // 쓰러짐: 더 낮게 · 천천히 놓기
            if let (true, Some(o)) = (why.contains("toppled"), o) {
                let pg = self.group_of(keys, o);
                for dz in [-0.005, -0.010] {
                    add(format!("release {:.0} mm lower", -dz * mag * 1000.0), self.shift_group(keys, orig, &pg, free, [0.0, 0.0, dz * mag], true, max_dev));
                }
                if is_free(o) {
                    add("open slower x2".into(), Some(Self::stretch(keys, &[o], 2.0)));
                }
            }
            // 떨어뜨림 · 미끄러짐: 더 깊이 쥐기, 나르기 천천히
            if why.contains("dropped") || why.contains("slip") {
                if let Some(c) = c {
                    let gg = self.group_of(keys, c);
                    add("grasp 6 mm deeper".into(), self.shift_group(keys, orig, &gg, free, [0.0, 0.0, -0.006 * mag], true, max_dev));
                    let after: Vec<usize> = (c + 1..n).filter(|&i| is_free(i)).collect();
                    add("carry slower x1.5".into(), Some(Self::stretch(keys, &after, 1.5)));
                }
            }
        }
        out
    }

    /// 고치기 고리: 나아지는 동안 판마다 변형을 한꺼번에 돌리고 가장 나은 것을 이어받는다. 안 나아지면 이동을 두 배로 한 번 더
    #[allow(clippy::too_many_arguments)]
    fn refine(&self, start: &Snap, goal: &Goal, base: &Value, mut cur: Ev, orig: &[Seg], free: &Free, max_dev: f64, runs: &mut usize, trail: &mut Vec<Value>) -> Ev {
        let mut mag = 1.0;
        for _ in 0..ROUNDS {
            if cur.ok() {
                break;
            }
            let props = self.proposals(&cur, orig, free, max_dev, mag);
            if props.is_empty() {
                break;
            }
            *runs += props.len();
            let best = self.eval_many(start, goal, base, props).into_iter().min_by(|a, b| a.1.cost.total_cmp(&b.1.cost));
            match best {
                Some((name, ev)) if ev.cost < cur.cost - 0.5 => {
                    trail.push(json!(format!("{name} -> {}", ev.rep["verdict"].as_str().unwrap_or(""))));
                    cur = ev;
                    mag = 1.0;
                }
                _ if mag < 4.0 => mag *= 2.0,
                _ => break,
            }
        }
        cur
    }

    /// free 읽기: ["label" | "label.joint"], 없으면 모든 키의 팔 관절
    fn free_of(a: &Value, keys: &[Seg]) -> Result<Free, String> {
        let Some(v) = a.get("free").and_then(Value::as_array) else {
            return Ok(keys.iter().map(|s| (s.label.clone(), [true; 5])).collect());
        };
        let mut f: Free = vec![];
        for x in v {
            let s = x.as_str().ok_or("free: [\"label\" | \"label.joint\"]")?;
            let (l, j) = match s.split_once('.') {
                Some((l, j)) => (l, Some(joint_index(j).filter(|&j| j < 5).ok_or(format!("free {s}: joint pan · lift · elbow · wflex · wroll"))?)),
                None => (s, None),
            };
            if !keys.iter().any(|k| k.label == l) {
                return Err(format!("free {s}: no key labelled {l}"));
            }
            let e = match f.iter_mut().position(|x| x.0 == l) {
                Some(i) => &mut f[i],
                None => {
                    f.push((l.to_string(), [j.is_none(); 5]));
                    f.last_mut().unwrap()
                }
            };
            match j {
                Some(j) => e.1[j] = true,
                None => e.1 = [true; 5],
            }
        }
        Ok(f)
    }

    /// 정한 쥘 자리에 닫는 키를 맞춘 변형(IK, 같은 관절 변화를 쥠 묶음 전체에)
    fn grasp_aligned(&self, keys: &[Seg], free: &Free, d: &Decl) -> Option<Vec<Seg>> {
        let c = (1..keys.len()).find(|&i| keys[i - 1].q[5] - keys[i].q[5] > 0.1745)?;
        let q = keys[c].q;
        let tcp = self.robot.tcp(&q);
        let cax = kin::mv(&tcp.r, self.info.jaw.c_tcp);
        if kin::norm(kin::sub(tcp.p, d.tip)) < 0.002 && kin::dot(cax, d.u) > 5f64.to_radians().cos() {
            return None;
        }
        let tilt = (-kin::col(&tcp.r, 0)[2]).clamp(-1.0, 1.0).acos().to_degrees();
        let (q5, _) = ik_pinch(&self.robot, self.info.jaw.c_tcp, d.tip, d.u, &[[q[0], q[1], q[2], q[3], q[4]]], Some(tilt)).or_else(|| ik_pinch(&self.robot, self.info.jaw.c_tcp, d.tip, d.u, &[[q[0], q[1], q[2], q[3], q[4]]], None))?;
        let mut out = keys.to_vec();
        for i in self.group_of(keys, c) {
            if let Some((_, m)) = free.iter().find(|f| f.0 == keys[i].label) {
                for j in 0..5 {
                    if m[j] {
                        out[i].q[j] = (out[i].q[j] + q5[j] - q[j]).clamp(self.info.range[j].0, self.info.range[j].1);
                    }
                }
            }
        }
        Some(out)
    }

    /// 쥘 자리를 정하지 않았을 때: 닫는 키의 지금 닫는 축 그대로, 고정 턱을 몸통 가운데를 가로지르는 자리(대상 겉면에서 여유만큼 바깥)에 맞춘 변형.
    /// 빈손 닫힘 힌트와 같은 자리(key_row)
    fn grasp_centred(&self, keys: &[Seg], free: &Free, ti: usize) -> Option<Vec<Seg>> {
        let c = (1..keys.len()).find(|&i| keys[i - 1].q[5] - keys[i].q[5] > 0.1745)?;
        let tcp = self.robot.tcp(&keys[c].q);
        let cax = self.rig.close_axis(&self.robot, &keys[c].q);
        let g = &self.info.geo[ti];
        let ps = &g.ps;
        let uo = kin::mtv(&self.rig.obj_tf(ti).0, cax);
        let un = uo[0].hypot(uo[1]).max(1e-9);
        let u2 = [uo[0] / un, uo[1] / un];
        let hgt = ps.hi[2] - ps.lo[2];
        let zt = (ps.hi[2] - (0.025f64).min(0.6 * hgt)).max(ps.lo[2] + self.info.jaw.jaw.below + 0.003);
        let (s0, s1) = ps.extent_through(zt, g.ms.c, u2)?;
        let cl = geom::margin_for(s1 - s0, self.info.jaw.jaw.max_open).unwrap_or(geom::GRIP_MARGIN / 4.0);
        let want = self.rig.to_world(ti, [g.ms.c[0] + u2[0] * (s0 - cl), g.ms.c[1] + u2[1] * (s0 - cl), zt]);
        let d = kin::sub(want, tcp.p);
        if kin::norm(d) < 0.003 {
            return None;
        }
        self.shift_group(keys, keys, &self.group_of(keys, c), free, d, true, std::f64::consts::PI)
    }

    /// 붓기 자세: 쥔 그릇을 세운 채 입술(부을 쪽 테)이 받는 그릇 입구 위에 오게 나르는 자세(carry)와, 그 입술을 축으로
    /// 부을 쪽으로 θ 만큼 기울인 자세(pour). 부을 방향 8 개 × 세로축 돌림 12 개 × θ 2 개를 IK(위치 + 자세 최소제곱)로 풀어 잔차가 작은 6 개
    /// load: 가득 찬 그릇(질량 kg, 지금 무게 가운데): 나르는 · 붓는 자세에서 팔 관절 중력 토크(kin::gravity_torque)가 과부하 문턱(OVERLOAD_FRAC)을 넘는 자세는 버리고, 낮을수록 낫다
    fn pour_poses(&self, (src, _): (&Shape, (M3, V3)), (dst, (rd, td)): (&Shape, (M3, V3)), bc: V3, grip: &Pose, seed: [f64; 5], load: (f64, V3)) -> Vec<(String, [f64; 5], [f64; 5])> {
        let r_src = src.hollow.as_ref().map_or(0.5 * (src.hi[0] - src.lo[0]).min(src.hi[1] - src.lo[1]), |h| h.r_in + h.wall);
        let h_src = src.hi[2] - src.lo[2];
        let r_dst = dst.hollow.as_ref().map_or(0.03, |h| h.r_in);
        let top = kin::add(kin::mv(&rd, [dst.c[0], dst.c[1], dst.hi[2]]), td);
        let robot = &self.robot;
        let seeds = |p: V3, first: [f64; 5]| {
            let mut s = vec![first];
            s.extend(robot.reach_seeds(p, [-0.3, 0.6, 1.2]).into_iter().map(|x| x.1));
            s
        };
        let mut combos = vec![];
        for b in 0..8 {
            for k in 0..12 {
                for th in [95.0f64, 115.0] {
                    for lh in [0.045, 0.06] {
                        combos.push((b as f64 * 45.0, k as f64 * 30.0, th, lh));
                    }
                }
            }
        }
        let mut out: Vec<(f64, String, [f64; 5], [f64; 5])> = combos
            .par_iter()
            .filter_map(|&(b, k, th, lh)| {
                let d = [b.to_radians().cos(), b.to_radians().sin(), 0.0];
                let rt = kin::axis_angle([0.0, 0.0, 1.0], k.to_radians());
                // 입술: 받는 그릇 입구 안쪽(부을 방향 반대쪽 절반) 45 · 60 mm 위(나르는 그릇이 받는 그릇에 닿지 않게; 60 은 기억의 높이 오차 1–2 cm 를 덮는다)
                let lip = [top[0] - d[0] * 0.5 * r_dst, top[1] - d[1] * 0.5 * r_dst, top[2] + lh];
                let bcc = [lip[0] - d[0] * r_src, lip[1] - d[1] * r_src, lip[2] - h_src];
                let pc = kin::add(kin::mv(&rt, kin::sub(grip.p, bc)), bcc);
                let rc = kin::mm(&rt, &grip.r);
                let ra = kin::axis_angle(kin::cross([0.0, 0.0, 1.0], d), th.to_radians());
                let pp = kin::add(kin::mv(&ra, kin::sub(pc, lip)), lip);
                let rp = kin::mm(&ra, &rc);
                let (qc, ec, ac) = ik_pose(robot, pc, &rc, &seeds(pc, seed))?;
                let (qp, ep, ap) = ik_pose(robot, pp, &rp, &seeds(pp, qc))?;
                if ec > 0.006 || ep > 0.010 || ac > 12.0 || ap > 20.0 {
                    return None;
                }
                // 가득 찬 그릇을 든 채 버티는 토크(한계 몫): 나르는 자세 · 붓는 자세 둘 다
                let frac = |q5: &[f64; 5], tp: &Pose| {
                    let q = [q5[0], q5[1], q5[2], q5[3], q5[4], 0.0];
                    let com = kin::add(kin::mv(&tp.r, kin::mtv(&grip.r, kin::sub(load.1, grip.p))), tp.p);
                    let g = robot.gravity_torque(&q, &[(load.0, com)]);
                    (0..5).map(|j| g[j] / self.info.frange[j]).fold(0.0, f64::max)
                };
                let tf = frac(&qc, &Pose { p: pc, r: rc }).max(frac(&qp, &Pose { p: pp, r: rp }));
                if tf > OVERLOAD_FRAC {
                    return None;
                }
                let travel: f64 = (0..5).map(|j| (qp[j] - qc[j]).abs()).sum();
                Some((ac + ap + 1000.0 * (ec + ep) + 5.0 * travel + 20.0 * tf, format!("pour toward {b:.0}°, turned {k:.0}°, tilt {th:.0}°, lip {:.0} mm above", lh * 1000.0), qc, qp))
            })
            .collect();
        out.sort_by(|a, b| a.0.total_cmp(&b.0));
        out.into_iter().take(6).map(|x| (x.1, x.2, x.3)).collect()
    }

    /// 마지막 실행으로 남김(replay · export 가 쓴다)
    fn keep_last(&mut self, start: &Snap, ev: &Ev, goal: &Goal) {
        let mut p = ev.prog.clone();
        p.cmds.truncate(ev.done);
        self.last = Some(Rec { start: start.clone(), start_t: 0.0, prog: p, goal: goal.clone(), park: ev.park.clone(), ok: ev.ok() });
        self.rig.load(&self.cur);
    }

    /// 짧은 보고: 판정 + 첫 실패와 그 키의 고칠 때 볼 값 + 국면 묶음에 바로 넣을 고침(절대 관절값)
    pub(super) fn compact(&self, rep: &Value, prog: &Prog) -> Value {
        let mut c = json!({"ok": rep["ok"], "verdict": rep["verdict"]});
        if let Some(f) = rep.get("first_failure") {
            if let Some(row) = rep["keys"].as_array().and_then(|v| v.iter().find(|r| r["kf"] == f["kf"])) {
                let mut at = serde_json::Map::new();
                at.insert("kf".into(), row["kf"].clone());
                for k in ["reach_s", "tip_mm", "tilt_deg", "tip_vs_grasp", "pads_on", "gap_minus_width_mm", "clear_desk_mm", "clear_obj"] {
                    if let Some(v) = row.get(k) {
                        at.insert(k.into(), v.clone());
                    }
                }
                c["at"] = Value::Object(at);
            }
            if let (Some(fix), Some(k)) = (v3_of(&f["fix_mm"]), prog.segs.iter().position(|s| Some(s.label.as_str()) == f["kf"].as_str())) {
                let keys = &prog.segs;
                let all: Free = keys.iter().map(|s| (s.label.clone(), [true; 5])).collect();
                let grp = self.group_of(keys, k);
                let moved = self.shift_group(keys, keys, &grp, &all, fix.map(|x| x / 1000.0), true, std::f64::consts::PI);
                let mut ap = serde_json::Map::new();
                if let Some(m) = moved {
                    for &i in &grp {
                        ap.insert(keys[i].label.clone(), json!({"q": m[i].q.map(|x| r1(x.to_degrees()))}));
                    }
                }
                c["fix"] = json!({"move_tip_mm": fix, "apply": ap});
            } else {
                // 방향 없는 실패: 다음에 할 일 한 줄
                let why = f["why"].as_str().unwrap_or("");
                c["next"] = if why.contains("beyond its limit") {
                    json!(format!("set that joint inside its range (info.range) in key {}", f["kf"].as_str().unwrap_or("")))
                } else {
                    json!(format!("no single tip move fixes this; send {{\"cmd\":\"solve\",\"program\":<this program>,\"free\":[\"{}\"]}} to search moves, raises and slower timing, or change the keys of {}", f["kf"].as_str().unwrap_or(""), f["kf"].as_str().unwrap_or("")))
                };
            }
            if let Some(n) = rep["failures"].as_array().map(|v| v.len()).filter(|&n| n > 1) {
                c["more_failures"] = json!(n - 1);
            }
        }
        if let Some(t) = rep.get("target") {
            let mut m = serde_json::Map::new();
            for k in ["place_err_xy_mm", "yaw_err_deg", "tilt_deg", "max_lift_mm", "grasped_at"] {
                if let Some(v) = t.get(k).filter(|v| !v.is_null()) {
                    m.insert(k.into(), v.clone());
                }
            }
            c["target"] = Value::Object(m);
        }
        // 물: 부은 몫 · 흘린 수
        if let Some(l) = rep.get("liquid") {
            let mut m = serde_json::Map::new();
            for k in ["poured", "spilled", "pour_start_t", "spill_start_t"] {
                if let Some(v) = l.get(k).filter(|v| !v.is_null()) {
                    m.insert(k.into(), v.clone());
                }
            }
            c["liquid"] = Value::Object(m);
        }
        if rep["others_moved"].as_array().is_some_and(|v| !v.is_empty()) {
            c["others_moved"] = rep["others_moved"].clone();
        }
        if let Some(s) = rep.get("stopped") {
            c["stopped"] = s.clone();
        }
        if let Some(r) = rep.get("speed").and_then(|s| s.get("retimed")) {
            c["retimed"] = r.clone();
        }
        c["more"] = json!("\"level\": 2-6 for events, key table, target, hint, trace");
        c
    }

    /// 시작 상태에서 물체 ti 를 (dx, dy) 옮기고 몸체 원점 둘레로 yaw 돌린 것(그 그릇의 물도 같이)
    fn jittered(&self, start: &Snap, ti: usize, d: [f64; 3]) -> Snap {
        let mut s = start.clone();
        let Some((a, _)) = self.info.obj_adr[ti] else { return s };
        let o = [s.qpos[a], s.qpos[a + 1], s.qpos[a + 2]];
        let (h, c) = (0.5 * d[2]).sin_cos();
        let q = [s.qpos[a + 3], s.qpos[a + 4], s.qpos[a + 5], s.qpos[a + 6]];
        // (c, 0, 0, h) ⊗ q
        let nq = [c * q[0] - h * q[3], c * q[1] - h * q[2], c * q[2] + h * q[1], c * q[3] + h * q[0]];
        s.qpos[a] += d[0];
        s.qpos[a + 1] += d[1];
        s.qpos[a + 3..a + 7].copy_from_slice(&nq);
        if self.info.liq.as_ref().is_some_and(|l| l.src == ti) {
            for p in s.liq.chunks_mut(6) {
                let r = rz([p[0] - o[0], p[1] - o[1], p[2] - o[2]], d[2]);
                p[0] = o[0] + r[0] + d[0];
                p[1] = o[1] + r[1] + d[1];
            }
        }
        s
    }

    /// 흔들기: 같은 프로그램을 JITTER 시작 6 개에서 모든 코어로 돌려 몇 개가 되나
    fn robust_of(&self, start: &Snap, goal: &Goal, base: &Value, keys: &[Seg]) -> Value {
        let Some(ti) = goal.target.filter(|&i| i < self.info.obj_body.len()) else {
            return json!({"why": "no goal.target"});
        };
        if self.info.obj_adr[ti].is_none() {
            return json!({"why": "goal.target is fixed to the desk or slides: it has no jitter"});
        }
        let (model, info, robot, rest, q0) = (self.model, self.info, &self.robot, &self.rest, self.scene.q0);
        let o = RunOpt { level: 1, trace: None, until: None, full: false };
        let (vmax, amax) = (self.vmax, self.amax);
        let keys = rounded(keys);
        let starts: Vec<(&str, Snap)> = JITTER.iter().map(|(n, d)| (*n, self.jittered(start, ti, *d))).collect();
        let res: Vec<(&str, Value)> = starts
            .into_par_iter()
            .map_init(
                || Rig::new(model, info, &q0).ok(),
                |rig, (name, st)| {
                    let rig = rig.as_mut()?;
                    let prog = compile(&prog_json(&keys, base), &st.target, false, &vmax, &amax).ok()?;
                    let (out, _) = simulate_auto(rig, robot, &st, rest, &prog, goal, &o);
                    Some((name, out.report))
                },
            )
            .flatten()
            .collect();
        let passed = res.iter().filter(|r| r.1["ok"] == json!(true)).count();
        let fails: serde_json::Map<String, Value> = res.iter().filter(|r| r.1["ok"] != json!(true)).map(|(n, r)| (n.to_string(), r["verdict"].clone())).collect();
        json!({"passed": passed, "of": JITTER.len(), "jitter": "target moved ±10 mm in x and y and turned ±10°", "fails": fails})
    }

    /// robust: 프로그램 하나를 대상 물체 흔들기 사본(±10 mm, ±10°)에서 돌린다
    pub(super) fn robust_cmd(&mut self, a: &Value) -> Result<Value, String> {
        let wall = Instant::now();
        let p = a.get("program").ok_or("robust: program (a run program with goal.target)")?;
        known(p, "robust: program", RUN_F)?;
        let deg = self.units_deg(p);
        let (start, _) = self.start_of(p, "reset")?;
        let goal = self.goal_full(p)?;
        let prog = compile(p, &start.target, deg, &self.vmax, &self.amax)?;
        let mut out = self.robust_of(&start, &goal, p, &prog.segs);
        out["ok"] = json!(true);
        out["wall_ms"] = json!(r1(wall.elapsed().as_secs_f64() * 1000.0));
        Ok(out)
    }

    /// 결과 한 꼴(solve · draft 같이)
    fn solved_json(&self, ev: &Ev, orig: &[Seg], goal_v: &Value, runs: usize, rounds: usize, trail: Vec<Value>, wall: Instant) -> Value {
        json!({"ok": ev.ok(), "verdict": ev.rep["verdict"], "runs": runs, "rounds": rounds, "threads": rayon::current_num_threads(),
            "wall_ms": r1(wall.elapsed().as_secs_f64() * 1000.0), "changed": changes(orig, &ev.keys), "trail": trail,
            "program": {"goal": goal_v, "keys": keys_out(&ev.keys)}, "report": self.compact(&ev.rep, &ev.prog)})
    }

    /// solve: 프로그램을 돌리고 고치기 고리를 도구 안에서 돈다
    pub(super) fn solve_cmd(&mut self, a: &Value) -> Result<Value, String> {
        let wall = Instant::now();
        let p = a.get("program").ok_or("solve: program (a run program: keys, goal, …)")?;
        known(p, "solve: program", RUN_F)?;
        let mut p = p.clone();
        if p.get("goal").is_none() {
            if let Some(g) = a.get("goal") {
                p["goal"] = g.clone();
            }
        }
        let deg = self.units_deg(&p);
        let (start, _) = self.start_of(&p, "reset")?;
        let goal = self.goal_full(&p)?;
        let prog0 = compile(&p, &start.target, deg, &self.vmax, &self.amax)?;
        if p.get("q50").is_some() {
            return Err("solve works on a keys program".into());
        }
        let orig = prog0.segs.clone();
        let free = Self::free_of(a, &orig)?;
        let max_dev = a.get("max_deg").and_then(Value::as_f64).unwrap_or(20.0).to_radians();
        let mut first = vec![("as given".to_string(), orig.clone())];
        match (&goal.grasp, goal.target) {
            (Some(d), _) => {
                if let Some(v) = self.grasp_aligned(&orig, &free, d) {
                    first.push((format!("close key on grasp {}", d.id), v));
                }
            }
            (None, Some(ti)) if ti < self.info.obj_body.len() => {
                if let Some(v) = self.grasp_centred(&orig, &free, ti) {
                    first.push(("close key centred across the body".into(), v));
                }
            }
            _ => {}
        }
        let mut runs = first.len();
        let mut evs = self.eval_many(&start, &goal, &p, first);
        // 처음 그대로 되면 그것(에이전트 키를 건드리지 않음), 아니면 가장 나은 것
        if !evs.first().is_some_and(|e| e.0 == "as given" && e.1.ok()) {
            evs.sort_by(|a, b| a.1.cost.total_cmp(&b.1.cost));
        }
        let (name, ev0) = evs.into_iter().next().ok_or("program did not compile")?;
        let mut trail = vec![json!(format!("{name} -> {}", ev0.rep["verdict"].as_str().unwrap_or("")))];
        let ev = self.refine(&start, &goal, &p, ev0, &orig, &free, max_dev, &mut runs, &mut trail);
        let rounds = trail.len();
        let out = self.solved_json(&ev, &orig, &p["goal"], runs, rounds, trail, wall);
        self.keep_last(&start, &ev, &goal);
        Ok(out)
    }

    /// draft: 대상 · 놓을 자리 → 키 프로그램 뼈대 여럿(쥘 자리 × 놓을 때 돌림 × 지나는 자세)을 물리로 고르고 solve 로 마저 고친다
    pub(super) fn draft_cmd(&mut self, a: &Value) -> Result<Value, String> {
        let wall = Instant::now();
        let tv = a.get("target").ok_or("draft: target (scene object id, or memory object \"O<n>\")")?;
        let ti = self.scene_index(tv, "draft: target")?;
        let pour = match a.get("pour_into") {
            Some(v) => Some(self.scene_index(v, "draft: pour_into")?),
            None => None,
        };
        // 계획에 쓰는 모양: 기억 물체면 기억 메쉬(실물 팔이 가진 것), 장면 물체면 장면 메쉬. 물리 판정만 맞춘 시뮬 물체로
        let known = |v: &Value| -> Result<(Shape, (M3, V3), f64), String> {
            let q = match v.as_str().filter(|s| s.starts_with('O')) {
                Some(m) => json!({"mem": m}),
                None => json!({"id": self.scene_index(v, "draft")?}),
            };
            let tg = self.target_of(&q)?;
            let (sh, _, tf, _, mass, ..) = self.target_geo(&tg);
            Ok((sh.clone(), tf, mass.unwrap_or(0.2)))
        };
        let (k_src, tf_src, m_src) = known(tv)?;
        let k_dst = match a.get("pour_into") {
            Some(v) => Some(known(v)?),
            None => None,
        };
        if let Some(pi) = pour {
            if pi >= self.info.obj_body.len() || pi == ti || k_dst.as_ref().is_none_or(|d| d.0.hollow.is_none()) {
                return Err(format!("draft: pour_into {} must be another open vessel (its shape here has no open top)", a["pour_into"]));
            }
        }
        let place_given: Option<[f64; 2]> = a.get("place_mm").and_then(|x| serde_json::from_value::<[f64; 2]>(x.clone()).ok()).map(|p| p.map(|x| x / 1000.0));
        if place_given.is_none() && pour.is_none() {
            return Err("draft: place_mm [x, y] (where the object's body centre should end up, mm), or pour_into".into());
        }
        let lift = a.get("lift_mm").and_then(Value::as_f64).unwrap_or(60.0) / 1000.0;
        let only = a.get("grasp").and_then(Value::as_str);
        // 기억 물체면 그 메쉬로 쥘 자리를 찾고(실물 팔이 가진 것), 물리는 맞춘 시뮬 물체로 본다
        let mut gq = match tv.as_str().filter(|s| s.starts_with('O')) {
            Some(m) => json!({"mem": m, "n": 8}),
            None => json!({"id": ti, "n": 8}),
        };
        if let Some(t) = a.get("tilt_deg") {
            gq["tilt_deg"] = t.clone();
        } else if let Some(pt) = a.get("place_tilt_deg").and_then(Value::as_f64).filter(|t| *t != 0.0) {
            // 기울여 놓기: 놓는 자세의 집게 기울기는 60° 까지(손목이 아래쪽으로 다가가는 자세), 남는 만큼은 쥘 때 반대쪽으로 기울여 쥔다(90° → 30° 쥐고 60° 놓음)
            gq["tilt_deg"] = json!((pt.abs() - 60.0).max(0.0));
        }
        let gr = self.grasps_cmd(&gq)?;
        let cands: Vec<&Value> = gr["candidates"]
            .as_array()
            .map(|v| v.iter().filter(|c| c["q_deg"].is_array() && c["physics"]["ok"] != json!(false) && only.is_none_or(|o| c["id"] == json!(o))).take(if only.is_some() { 1 } else if pour.is_some() { 3 } else { 5 }).collect())
            .unwrap_or_default();
        if cands.is_empty() {
            return Err(format!("draft: no reachable grasp that fits in physics for o{ti} ({})", gr["rejected"]));
        }
        let robot = &self.robot;
        let c_tcp = self.info.jaw.c_tcp;
        let rad = |v: &Value| -> Option<[f64; 6]> { Some(serde_json::from_value::<[f64; 6]>(v.clone()).ok()?.map(f64::to_radians)) };
        let q5 = |q: &[f64; 6]| [q[0], q[1], q[2], q[3], q[4]];
        let with = |q: [f64; 5], g: f64| [q[0], q[1], q[2], q[3], q[4], g];
        let seeds_at = |p: V3, first: [f64; 5]| {
            let mut s = vec![first];
            s.extend(robot.reach_seeds(p, [-0.3, 0.6, 1.2]).into_iter().map(|x| x.1));
            s
        };
        let tilt_of = |q: &[f64; 6]| (-kin::col(&robot.tcp(q).r, 0)[2]).clamp(-1.0, 1.0).acos().to_degrees();
        let ik = |p: V3, u: V3, seed: [f64; 5], tilt: f64| ik_pinch(robot, c_tcp, p, u, &seeds_at(p, seed), Some(tilt)).or_else(|| ik_pinch(robot, c_tcp, p, u, &seeds_at(p, seed), None)).map(|x| x.0);
        // 몸통 가운데 밑면(놓을 자리 기준), 지금 긴 축 방향
        let w_src = |p: V3| kin::add(kin::mv(&tf_src.0, p), tf_src.1);
        let bc = w_src([k_src.c[0], k_src.c[1], k_src.lo[2]]);
        // 긴 축: 가장 좁은 폭 방향에 수직
        let zmid = 0.5 * (k_src.lo[2] + k_src.hi[2]);
        let na = k_src.widths(zmid).1.to_radians() + std::f64::consts::FRAC_PI_2;
        let l = kin::mv(&tf_src.0, [na.cos(), na.sin(), 0.0]);
        let yaw0 = l[1].atan2(l[0]);
        // 가득 찬 그릇의 짐(붓기 자세 고르기): 물체 질량 + 그 속 물 무게, 무게 가운데(지금 자리, 세계)
        let water = self.info.liq.as_ref().filter(|l| l.src == ti).map_or(0.0, |l| 1000.0 * (2.0 * l.r).powi(3) * l.n as f64);
        let load = (m_src + water, w_src(k_src.com));
        // 붓기만 하면 놓을 자리 = 처음 자리
        let place = place_given.unwrap_or([bc[0], bc[1]]);
        // 기울여 놓기(place_tilt_deg, 90 = 누운 긴 물체를 세움): 쥔 채 닫는 축 둘레로 그만큼 돌려, 돌린 물체의 밑이 place_z_mm(기본 지금 밑면 높이,
        // 구멍이면 구멍 바닥)에 닿고 몸통 가운데가 place_mm 위에 오게 내린다
        let place_tilt = a.get("place_tilt_deg").and_then(Value::as_f64).unwrap_or(0.0).to_radians();
        let place_z = a.get("place_z_mm").and_then(Value::as_f64).map_or(bc[2], |z| z / 1000.0);
        let corners: Vec<V3> = (0..8).map(|i| w_src([if i & 1 == 0 { k_src.lo[0] } else { k_src.hi[0] }, if i & 2 == 0 { k_src.lo[1] } else { k_src.hi[1] }, if i & 4 == 0 { k_src.lo[2] } else { k_src.hi[2] }])).collect();
        let turns: Vec<f64> = match a.get("place_yaw_deg").and_then(Value::as_f64) {
            Some(y) => vec![y.to_radians() - yaw0, y.to_radians() - yaw0 + std::f64::consts::PI],
            None => (0..24).map(|k| (k as f64 * 15.0).to_radians()).collect(),
        };
        let mut progs: Vec<(String, Vec<Seg>, String)> = vec![];
        for c in &cands {
            let id = c["id"].as_str().unwrap_or("").to_string();
            let (Some(qg), Some(tip), Some(u), Some(ap)) = (rad(&c["q_deg"]), v3_of(&c["tip_mm"]), v3_of(&c["close_dir"]), v3_of(&c["approach"])) else { continue };
            let tip = tip.map(|x| x / 1000.0);
            let gopen = qg[5];
            // 놓을 때 벌림: 쥔 폭 + 턱마다 GRIP_MARGIN(가장 큰 벌림까지), 쥘 때 벌림보다 좁지 않게. 기억 가운데가 ±10 mm 틀리거나
            // 못 본 손잡이가 턱 옆에 있어도 벌리며 · 물러서며 걸리지 않게
            let grel = c["width_mm"].as_f64().and_then(|w| self.info.jaw.open_for((w / 1000.0 + 2.0 * GRIP_MARGIN).min(self.info.jaw.jaw.max_open))).map_or(gopen, |g| g.max(gopen));
            // 쥐는 각: 쥘 자리 폭 − SQUEEZE(grasps 의 grip_close_deg)
            let gc = c["grip_close_deg"].as_f64().map_or(GRIP_RANGE.0, f64::to_radians);
            let tilt = tilt_of(&qg);
            let pre = rad(&c["pre"]["q_deg"]).unwrap_or(qg);
            // 들기: lift + 20 mm 부터 5 mm 씩 낮춰 lift 까지 IK 가 풀리는 첫 높이, 없으면 물러선 자세(이름에 적는다)
            let up_to = |p0: V3, u: V3, seed: [f64; 5], tl: f64, from: f64, to: f64| -> Option<[f64; 5]> {
                let n = ((from - to) / 0.005).round().max(0.0) as usize;
                (0..=n).find_map(|k| ik(kin::add(p0, [0.0, 0.0, from - 0.005 * k as f64]), u, seed, tl))
            };
            let (ql, lift_note) = match up_to(tip, u, q5(&qg), tilt, lift + 0.02, lift) {
                Some(q) => (with(q, gc), ""),
                None => (with(q5(&pre), gc), ", lift = pre pose"),
            };
            // 놓는 자세: 몸통 가운데를 놓을 자리에, 쥔 자세를 세로축으로 turn 만큼 돌린 것. 접근 축이 어긋난 만큼 물체가 기운다
            let off = kin::sub(tip, bc);
            let mut places: Vec<(f64, f64, [f64; 5])> = turns
                .par_iter()
                .flat_map(|&tn| if place_tilt == 0.0 { vec![(tn, 0.0)] } else { vec![(tn, place_tilt), (tn, -place_tilt)] })
                .filter_map(|(tn, th)| {
                    let ut = rz(u, tn);
                    if th == 0.0 {
                        let o = rz(off, tn);
                        let tp = [place[0] + o[0], place[1] + o[1], tip[2] + 0.003];
                        let q = ik(tp, ut, q5(&ql), tilt)?;
                        let ax = kin::col(&robot.tcp(&with(q, 0.0)).r, 0);
                        let lean = kin::dot(ax, rz(ap, tn)).clamp(-1.0, 1.0).acos().to_degrees();
                        let travel: f64 = (0..5).map(|j| (q[j] - ql[j]).abs()).sum();
                        return Some((lean + 10.0 * travel, tn, q));
                    }
                    // 쥔 기준점 둘레로 세로축 tn, 그다음 닫는 축 둘레 th: 물체 모서리 · 접근 축이 어디로 가나
                    let rq = kin::axis_angle(ut, th);
                    let moved: Vec<V3> = corners.iter().map(|c| kin::mv(&rq, rz(kin::sub(*c, tip), tn))).collect();
                    let zmin = moved.iter().map(|c| c[2]).fold(f64::INFINITY, f64::min);
                    let (cx, cy) = (moved.iter().map(|c| c[0]).sum::<f64>() / 8.0, moved.iter().map(|c| c[1]).sum::<f64>() / 8.0);
                    let tp = [place[0] - cx, place[1] - cy, place_z - zmin + 0.003];
                    let ax_goal = kin::mv(&rq, rz(ap, tn));
                    let tl = (-ax_goal[2]).clamp(-1.0, 1.0).acos().to_degrees();
                    let q = ik_pinch(robot, c_tcp, tp, ut, &seeds_at(tp, q5(&ql)), Some(tl)).map(|x| x.0)?;
                    let ax = kin::col(&robot.tcp(&with(q, 0.0)).r, 0);
                    let lean = kin::dot(ax, ax_goal).clamp(-1.0, 1.0).acos().to_degrees();
                    // 바라는 기울기를 IK 가 못 맞추면(5° 넘게) 버린다
                    if lean > 5.0 {
                        return None;
                    }
                    let travel: f64 = (0..5).map(|j| (q[j] - ql[j]).abs()).sum();
                    Some((lean + 10.0 * travel, tn, q))
                })
                .collect();
            // 놓는 자세에서 벌린 집게(손목 몸체 · 턱 상자)와 다른 물체의 틈: 15 mm 안이면 벌점
            let n_obj = self.info.obj_body.len();
            for pl in places.iter_mut() {
                self.rig.kin_set(&with(pl.2, grel));
                let mut near = f64::INFINITY;
                for (gi, bb) in &self.info.arm_geoms {
                    let pn = &self.info.pname[*gi];
                    if pn.starts_with("gripper") || pn.starts_with("moving_jaw") {
                        let ab = self.rig.arm_box(*gi, bb);
                        for i in (0..n_obj).filter(|&i| i != ti) {
                            near = near.min(box_dist(&ab, &self.rig.obj_box(i)));
                        }
                    }
                }
                if near < 0.015 {
                    pl.0 += 50.0 + (0.015 - near) * 2000.0;
                }
            }
            self.rig.load(&self.cur);
            places.sort_by(|a, b| a.0.total_cmp(&b.0));
            let keep = if pour.is_some() { 1 } else { 3 };
            let mut kept = 0;
            for (_, tn, qp) in places {
                if kept == keep {
                    break;
                }
                let tp = robot.tcp(&with(qp, 0.0)).p;
                let up = rz(u, tn);
                let tl = tilt_of(&with(qp, 0.0));
                // 놓기 위: lift + 20 mm 부터 20 mm 까지 풀리는 첫 높이. 물러서기: 접근 축을 거슬러 60 · 40 · 20 mm, 안 되면 40 mm 위.
                // 둘 중 하나라도 없으면 이 놓는 자세는 버린다(물체를 낮게 끌거나 집게가 물체에 걸친 채 끝나지 않게)
                let Some(qa) = up_to(tp, up, qp, tl, lift + 0.02, 0.02).map(|q| with(q, gc)) else { continue };
                let axp = kin::col(&robot.tcp(&with(qp, 0.0)).r, 0);
                let back = || [0.06, 0.04, 0.02].iter().find_map(|b| ik(kin::sub(tp, kin::scale(axp, *b)), up, qp, tl));
                let rise = || ik(kin::add(tp, [0.0, 0.0, 0.04]), up, qp, tl);
                // 기울여 세워 놓았으면 벌린 턱을 물체를 따라 위로 빼는 것이 먼저(옆으로 물러서는 길은 팔이 크게 돈다)
                let Some(qr) = (if place_tilt != 0.0 { rise().or_else(back) } else { back().or_else(rise) }).map(|q| with(q, grel)) else {
                    continue;
                };
                kept += 1;
                let hi = |q: &[f64; 6]| [q[0], -0.5236, -0.5236, 0.0, q[4], gc];
                let (ul, ua) = (hi(&ql), hi(&qa));
                let mut mid: [f64; 6] = std::array::from_fn(|j| 0.5 * (ul[j] + qa[j]));
                mid[2] -= 0.35;
                mid[5] = gc;
                // 다가가기: 쉬는 자세에서 바로 · 먼저 들어 올림 · 들어 올려 돌린 뒤(받침 뒤 · 물체 사이)
                let rest = self.reset_snap.target;
                let rise = |q: &[f64; 6]| [q[0], -0.5236, -0.5236, 0.0, q[4], rest[5]];
                let approaches: [(&str, Vec<[f64; 6]>); 3] = [("direct", vec![]), ("rise", vec![rise(&rest)]), ("rise, swing", vec![rise(&rest), rise(&pre)])];
                let mut transits: Vec<(String, Vec<[f64; 6]>)> = vec![("direct".into(), vec![]), ("up".into(), vec![ul]), ("up, swing".into(), vec![ul, ua]), ("up, over".into(), vec![ul, mid])];
                // 붓기: 지나기 자리에 carry → pour → hold → untilt(나르는 자세로 되돌림)
                if pour.is_some() {
                    let tip_pose = robot.tcp(&qg);
                    transits = self
                        .pour_poses((&k_src, tf_src), k_dst.as_ref().map(|d| (&d.0, d.1)).ok_or("draft: pour_into")?, bc, &tip_pose, q5(&ql), load)
                        .into_iter()
                        .map(|(nm, qc, qpour)| {
                            let (c, pr) = (with(qc, gc), with(qpour, gc));
                            (nm, vec![c, pr, pr, c])
                        })
                        .collect();
                }
                for ((aname, ar), (tname, tr)) in approaches.iter().flat_map(|a| transits.iter().map(move |t| (a, t))) {
                    let mut ks: Vec<(String, f64, [f64; 6])> = vec![];
                    let mut prev = self.reset_snap.target;
                    let mut t = 0.0;
                    // 가득 찬 그릇을 든 동안(붓기: lift 부터 lower 까지)은 반 빠르기: 무거운 짐을 빨리 돌리면 관절이 한계에서 뒤처진다
                    let full = pour.is_some();
                    let mut push = |label: &str, q: [f64; 6], min: f64, ks: &mut Vec<(String, f64, [f64; 6])>| {
                        let d = (0..5).map(|j| (q[j] - prev[j]).abs()).fold(0.0, f64::max);
                        let carrying = full && matches!(label, "lift" | "carry" | "pour" | "hold" | "untilt" | "above" | "lower");
                        t += (d / if carrying { 0.5 } else { 1.05 }).clamp(min, if carrying { 6.0 } else { 3.0 });
                        ks.push((label.to_string(), t, q));
                        prev = q;
                    };
                    for (i, q) in ar.iter().enumerate() {
                        push(&format!("rise{}", i + 1), *q, 1.0, &mut ks);
                    }
                    push("pre", with(q5(&pre), gopen), 1.5, &mut ks);
                    push("down", qg, 1.2, &mut ks);
                    push("close", with(q5(&qg), gc), 0.8, &mut ks);
                    push("lift", ql, 1.0, &mut ks);
                    if pour.is_some() {
                        // 그릇을 세운 채 나른다(손목을 펴는 들어 올림 자세는 물을 쏟는다)
                        for (lb, q, m) in [("carry", tr[0], 1.2), ("pour", tr[1], 2.5), ("hold", tr[2], 1.5), ("untilt", tr[3], 2.0)] {
                            push(lb, q, m, &mut ks);
                        }
                    } else {
                        for (i, q) in tr.iter().enumerate() {
                            push(&format!("transit{}", i + 1), *q, 1.0, &mut ks);
                        }
                    }
                    push("above", qa, 1.0, &mut ks);
                    push("lower", with(qp, gc), 1.2, &mut ks);
                    push("open", with(qp, grel), 0.7, &mut ks);
                    push("retreat", qr, 1.0, &mut ks);
                    let mut t0 = 0.0;
                    let segs = ks
                        .into_iter()
                        .map(|(label, t1, q)| {
                            let s = Seg { label, t0, t1, q };
                            t0 = t1;
                            s
                        })
                        .collect();
                    progs.push((format!("grasp {id}, approach {aname}, place turned {:.0}°, transit {tname}{lift_note}", tn.to_degrees()), segs, id.clone()));
                }
            }
        }
        if progs.is_empty() {
            return Err("draft: no place pose reachable with any grasp (try another place_mm)".into());
        }
        let mut goal_v = json!({"target": ti, "lift_mm": lift * 1000.0, "place_mm": place.map(|x| x * 1000.0)});
        if let Some(pi) = pour {
            goal_v["pour_into"] = json!(pi);
        }
        for k in ["place_yaw_deg", "place_tilt_deg", "place_tol_mm", "pour_min"] {
            if let Some(v) = a.get(k) {
                goal_v[k] = v.clone();
            }
        }
        let base = json!({});
        let (start, _) = self.start_of(&json!({}), "reset")?;
        let mut runs = progs.len();
        let gid: BTreeMap<String, String> = progs.iter().map(|p| (p.0.clone(), p.2.clone())).collect();
        let evs = self.eval_many(&start, &goal_of(&json!({"goal": goal_v})), &base, progs.into_iter().map(|p| (p.0, p.1)).collect());
        let n_ok = evs.iter().filter(|e| e.1.ok()).count();
        let n_all = runs;
        // 쥘 자리마다 가장 나은 뼈대, 나은 순: 되는 것이 없으면 앞의 셋을 차례로 고쳐 본다
        let mut evs = evs;
        evs.sort_by(|a, b| a.1.cost.total_cmp(&b.1.cost));
        let mut seen: Vec<String> = vec![];
        let mut picks = vec![];
        for e in evs {
            let g = gid[&e.0].clone();
            if !seen.contains(&g) {
                seen.push(g);
                picks.push(e);
            }
        }
        let mut trail = vec![];
        let mut best: Option<(String, Ev, Goal, Value, Vec<Seg>)> = None;
        for (name, ev0) in picks.into_iter().take(3) {
            let mut gv = goal_v.clone();
            gv["grasp"] = json!(gid[&name]);
            let goal = self.goal_full(&json!({"goal": gv}))?;
            trail.push(json!(format!("{name} -> {} ({n_ok} of {n_all} drafts OK)", ev0.rep["verdict"].as_str().unwrap_or(""))));
            let orig = ev0.keys.clone();
            let free: Free = orig.iter().map(|s| (s.label.clone(), [true; 5])).collect();
            // 고르기는 grasp 없이 돌린 보고(같은 물리), 고치기는 grasp 를 기준으로: 다시 잰다
            let mut ev = ev0;
            if !ev.ok() {
                runs += 1;
                ev = self.eval_many(&start, &goal, &base, vec![(name.clone(), orig.clone())]).pop().map_or(ev, |x| x.1);
            }
            ev = self.refine(&start, &goal, &base, ev, &orig, &free, 20f64.to_radians(), &mut runs, &mut trail);
            let done = ev.ok();
            if best.as_ref().is_none_or(|b| ev.cost < b.1.cost) {
                best = Some((name, ev, goal, gv, orig));
            }
            if done {
                break;
            }
        }
        let (name, ev, goal, gv, orig) = best.ok_or("draft: nothing compiled")?;
        let rounds = trail.len();
        let mut out = self.solved_json(&ev, &orig, &gv, runs, rounds, trail, wall);
        out["chosen"] = json!(name);
        if ev.ok() {
            out["robust"] = self.robust_of(&start, &goal, &base, &ev.keys);
            out["wall_ms"] = json!(r1(wall.elapsed().as_secs_f64() * 1000.0));
        }
        out.as_object_mut().map(|m| m.remove("changed"));
        self.keep_last(&start, &ev, &goal);
        Ok(out)
    }
}
