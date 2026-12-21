//! 물체 따라가기: 분할(키프레임, 3060 에서 약 2 초)을 기다리지 않고, 받은 장면마다 물체가 지금 어디 있는지 · 없어졌는지 낸다.
//!
//! ident.rs 의 번호 잇기를 카메라 장면마다 돌리는 것: 분할기 RADIO 의 가중치를 나눠 쓰는 작은 인스턴스(gpu::vit::Vit::share, `--follow <w>x<h>`)로
//! dino_v3_7b 패치 특징을 내고, 마지막 키프레임의 패치 번호(= 물체 id)를 이웃 위 TOPK 로 지금 장면에 옮긴다. 가장 새 장면만 돌리고 밀린 장면은 버린다.
//!
//! - 자리: 그 물체 번호가 붙은 패치마다 (지금 패치 − 짝지은 키프레임 패치)의 평균 = 화면에서 움직인 양, 깊이로 세계 자리.
//! - 카메라가 키프레임 뒤 움직였으면 새 움직임을 내지 않는다(자세 · 패치 자리 오차가 물체의 움직임으로 보임): 앞서 낸 결과만 그대로 두고 다음 키프레임이 맞춘다.
//! - 바뀐 증거: 물체의 키프레임 자리 화소(색 · 깊이)가 그대로인 물체는 움직이지 않은 것으로 둔다.
//! - 믿을 짝만: 옮겨 간 패치들이 함께(SPREAD) 옮겨 갔고, 수가 물체만 하고, 닮음이 SIM 을 넘고, 새 자리가 키프레임과 달라졌을 때. 손이 물체를 가리면
//!   번호가 손으로 흩어져 붙으므로 이 조건이 없으면 상자가 손을 따라간다.
//! - 없어짐: 믿을 짝이 없고, 그 자리가 바뀌었고, 둘레에 앞으로 나온 것(손)이 없는 장면이 GONE_N 장 이어짐.
//! - 기억에는 자리가 SETTLE_N 장 멈춘 뒤에만 넣는다(뷰어에는 바로).
use crate::ident::{dot3, patch_cover};
use crate::seg::Det;
use gpu::vit::{TOPK, Vit};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

type V3 = [f64; 3];
type M3 = [[f64; 3]; 3];

/// 번호를 옮길 때 표의 온도(ident::PROP_TEMP 과 같음)
const TEMP: f32 = 0.2;
/// 패치 번호로 칠 표 몫 · 물체로 칠 남은 패치 몫
const CONF: f32 = 0.5;
const KEEP: f32 = 0.34;
/// 그 자리가 바뀐 것으로 치는 패치 차이: 색(RGB 차 합, 노출 배율 뺀 뒤) · 깊이(m) · 물체 패치 가운데 바뀐 몫
const DCOL: f32 = 45.0;
const DDEP: f32 = 0.006;
const CHG: f32 = 0.34;
/// 화면에서 이보다 적게 움직인 물체는 가만히 있는 것(패치)
const STILL: f32 = 0.35;
const GONE_N: u32 = 3;
/// 옮겨 간 양의 흩어짐(패치, 제곱 평균) · 짝의 코사인 평균 · 번호 붙은 패치 수의 위 한계(키프레임 수의 배) · 새 자리에서 바뀐 패치 몫
const SPREAD: f32 = 1.2;
const SIM: f32 = 0.5;
const MORE: f32 = 2.0;
const NEWCHG: f32 = 0.5;
/// 키프레임보다 이만큼(m) 앞이면 손 같은 것이 들어온 패치, 그 둘레 PAD 패치 안에서는 없어짐을 판단하지 않음
const FRONT: f32 = 0.02;
const PAD: i32 = 2;
/// 멈춤: 이어진 장 수 · 자리 차(m)
const SETTLE_N: u32 = 4;
const SETTLE_M: f64 = 0.008;
/// 카메라가 가만히 있다고 보는 한계(m · 회전 행렬 성분)
const CAM_M: f64 = 0.002;
const CAM_R: f64 = 0.004;
/// 결과를 기억에 넣을 때 장면 시각 차 한계(s)
const NEAR_S: f64 = 0.4;

/// 장면 하나(받은 크기 그대로) + 카메라 → 세계
pub struct Shot {
    pub t: f64,
    pub rgb: Vec<u8>,
    pub depth: Vec<u16>,
    pub per_m: f32,
    pub w: usize,
    pub h: usize,
    pub k: [f64; 4],
    pub r: M3,
    pub p: V3,
}

/// 키프레임의 물체 하나: id · 그 장면 뒤 기억한 자리 · 마스크가 덮은 패치(이번에 검출되지 않았으면 빈 것)
struct Item {
    id: u32,
    pos: V3,
    /// 기억의 자리(pos 는 아직 기억에 넣지 않은 움직임까지)
    mem: V3,
    cover: Vec<(usize, f32)>,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Now {
    /// 이 자리로 움직임(true = 멈춤: 기억에 넣음)
    At(V3, bool),
    Gone,
}

struct Key {
    t: f64,
    items: Vec<Item>,
    lab: Vec<(u32, f32)>,
    obs: Obs,
}

/// 패치마다 깊이(중앙값, m, 없으면 0) · 평균 색
struct Obs {
    dep: Vec<f32>,
    col: Vec<[f32; 3]>,
    k: [f64; 4],
    r: M3,
    p: V3,
    /// 패치 하나의 사진 화소 수(가로 · 세로)
    s: [f64; 2],
}

#[derive(Default)]
struct Inbox {
    key: Option<(Shot, Vec<Item>)>,
    live: Option<Shot>,
    stop: bool,
}

struct Lane {
    inbox: Mutex<Inbox>,
    cv: Condvar,
    /// 장면마다 결과(시각, 움직였거나 없어진 물체). 물체 id 0 = 없음
    out: Mutex<VecDeque<(f64, Arc<Vec<(u32, Now)>>)>>,
    grid: (usize, usize),
}

static SIZE: OnceLock<(usize, usize)> = OnceLock::new();
static LANE: Mutex<Option<(Arc<Lane>, std::thread::JoinHandle<()>)>> = Mutex::new(None);

/// `--follow <w>x<h>`: RADIO 를 돌릴 크기(16 의 배수)
pub fn set_size(s: &str) -> Result<(), String> {
    let v = s.split_once('x').and_then(|(a, b)| Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()?))).filter(|v| v.0 >= 64 && v.1 >= 64 && v.0 % 16 == 0 && v.1 % 16 == 0);
    let _ = SIZE.set(v.ok_or("--follow <w>x<h> (16 의 배수, 예: 320x240)")?);
    Ok(())
}

fn lane() -> Option<Arc<Lane>> {
    LANE.lock().unwrap().as_ref().map(|l| l.0.clone())
}

pub fn on() -> bool {
    LANE.lock().unwrap().is_some()
}

/// 분할기 RADIO 가 실린 뒤 한 번: 가중치를 나눠 쓰는 인스턴스와 스레드를 만든다. [`stop`] 은 그 RADIO 를 없애기 전에
pub fn start(vit: &Vit) {
    let Some(&(nw, nh)) = SIZE.get() else { return };
    stop();
    match vit.share(vit.w, vit.h, nw, nh) {
        Ok(v) => {
            common::info!("물체 따라가기: RADIO {nw}x{nh}(가중치 나눠 씀), 패치 {} × {}", v.pw, v.ph);
            let l = Arc::new(Lane { inbox: Mutex::default(), cv: Condvar::new(), out: Mutex::default(), grid: (v.pw, v.ph) });
            let l2 = l.clone();
            let h = std::thread::Builder::new().name("follow".into()).spawn(move || run(v, &l2)).unwrap();
            *LANE.lock().unwrap() = Some((l, h));
        }
        Err(e) => common::info!("물체 따라가기 끔: {e}"),
    }
}

pub fn stop() {
    let l = LANE.lock().unwrap().take();
    if let Some((l, h)) = l {
        l.inbox.lock().unwrap().stop = true;
        l.cv.notify_all();
        let _ = h.join();
    }
}

/// 받은 장면(가장 새 것만 남음)
pub fn live(s: Shot) {
    if let Some(l) = lane() {
        l.inbox.lock().unwrap().live = Some(s);
        l.cv.notify_all();
    }
}

/// 분할한 장면이 기억에 들어간 뒤: 검출마다 들어간 물체 id 와 기억의 물체 자리. 검출되지 않은 물체는 자리만(옮긴 번호를 이어 감)
pub fn key(s: Shot, dets: &[Det], ids: &[Option<u32>], objs: impl Iterator<Item = (u32, V3)>) {
    let Some(l) = lane() else { return };
    let (pw, ph) = l.grid;
    let items = objs
        .map(|(id, pos)| {
            let mut cover: HashMap<usize, f32> = HashMap::new();
            for (d, _) in dets.iter().zip(ids).filter(|(_, i)| **i == Some(id)) {
                for (p, f) in patch_cover(d, s.w, s.h, pw, ph) {
                    let e = cover.entry(p).or_default();
                    *e = e.max(f);
                }
            }
            let mut cover: Vec<_> = cover.into_iter().collect();
            cover.sort_unstable_by_key(|c| c.0);
            Item { id, pos, mem: pos, cover }
        })
        .collect();
    l.inbox.lock().unwrap().key = Some((s, items));
    l.cv.notify_all();
}

/// 찍은 시각이 t 에 가장 가까운(NEAR_S 안) 결과
pub fn at(t: f64) -> Option<Arc<Vec<(u32, Now)>>> {
    let l = lane()?;
    let o = l.out.lock().unwrap();
    o.iter().min_by(|a, b| (a.0 - t).abs().total_cmp(&(b.0 - t).abs())).filter(|x| (x.0 - t).abs() <= NEAR_S).map(|x| x.1.clone())
}

fn run(mut vit: Vit, l: &Lane) {
    let mut st = State { pw: vit.pw, ph: vit.ph, ..Default::default() };
    let (mut n, mut ms) = (0u32, 0.0);
    let mut t_log = std::time::Instant::now();
    loop {
        let (key, live) = {
            let mut g = l.inbox.lock().unwrap();
            while !g.stop && g.key.is_none() && (g.live.is_none() || st.key.is_none()) {
                g = l.cv.wait(g).unwrap();
            }
            if g.stop {
                return;
            }
            let k = g.key.take();
            (k, g.live.take())
        };
        let c = std::time::Instant::now();
        let mut pass = |s: &Shot, prop: bool| -> Option<(Vec<i32>, Vec<f32>)> {
            vit.run(&s.rgb).map_err(|e| common::info!("{e}")).ok()?;
            if !prop {
                return Some((vec![], vec![]));
            }
            vit.prop(1, st.pw.max(st.ph)).map(|(i, s)| (i.to_vec(), s.to_vec())).ok()
        };
        if let Some((s, items)) = key {
            let Some((ti, ts)) = pass(&s, st.key.is_some()) else { continue };
            let _ = vit.keep(0);
            st.set_key(&s, items, &ti, &ts);
            continue;
        }
        let Some(s) = live else { continue };
        if st.key.as_ref().is_some_and(|k| s.t < k.t) {
            continue;
        }
        let Some((ti, ts)) = pass(&s, true) else { continue };
        let r = Arc::new(st.step(&s, &ti, &ts));
        sgview::livecam::set_objs(&pack(&r));
        let mut o = l.out.lock().unwrap();
        if o.len() >= 120 {
            o.pop_front();
        }
        o.push_back((s.t, r));
        drop(o);
        (n, ms) = (n + 1, ms + c.elapsed().as_secs_f64() * 1e3);
        if t_log.elapsed().as_secs_f64() >= 10.0 {
            common::info!("따라가기: 초당 {:.1} 장, 장면당 {:.0} ms", n as f64 / t_log.elapsed().as_secs_f64(), ms / n as f64);
            (n, ms, t_log) = (0, 0.0, std::time::Instant::now());
        }
    }
}

/// 뷰어로: 물체마다 u32 id · u32 상태(1 움직임, 2 없어짐) · f32 자리 3
fn pack(r: &[(u32, Now)]) -> Vec<u8> {
    let mut b = vec![];
    for (id, n) in r {
        let (s, p) = match n {
            Now::At(p, _) => (1u32, *p),
            Now::Gone => (2, [0.0; 3]),
        };
        b.extend(id.to_le_bytes());
        b.extend(s.to_le_bytes());
        p.iter().for_each(|x| b.extend((*x as f32).to_le_bytes()));
    }
    b
}

#[derive(Clone, Copy)]
struct Last {
    now: Now,
    /// 없어짐으로 본 이어진 장 수 · 자리가 멈춘 이어진 장 수
    miss: u32,
    rest: u32,
}

#[derive(Default)]
struct State {
    pw: usize,
    ph: usize,
    key: Option<Key>,
    last: HashMap<u32, Last>,
}

impl State {
    /// 이웃 위 TOPK 의 표 → 패치마다 (번호, 몫, 짝지은 키프레임 자리). 번호 0 = 배경
    fn vote(&self, ti: &[i32], ts: &[f32]) -> Vec<(u32, f32, [f32; 2])> {
        let k = self.key.as_ref().unwrap();
        (0..self.pw * self.ph)
            .map(|p| {
                let (top, sim) = (&ti[p * TOPK..(p + 1) * TOPK], &ts[p * TOPK..(p + 1) * TOPK]);
                let mut votes: Vec<(u32, f32, [f32; 2])> = vec![];
                let mut tot = 0.0;
                for j in (0..TOPK).filter(|&j| top[j] >= 0) {
                    let g = ((sim[j] - sim[0]) / TEMP).exp();
                    tot += g;
                    let q = top[j] as usize;
                    let (l, cf) = k.lab[q];
                    let v = g * if l == 0 { 1.0 } else { cf };
                    let xy = [(q % self.pw) as f32 * v, (q / self.pw) as f32 * v];
                    match votes.iter_mut().find(|x| x.0 == l) {
                        Some(x) => (x.1, x.2) = (x.1 + v, [x.2[0] + xy[0], x.2[1] + xy[1]]),
                        None => votes.push((l, v, xy)),
                    }
                }
                votes.into_iter().max_by(|a, b| a.1.total_cmp(&b.1)).map_or((0, 0.0, [0.0; 2]), |(l, v, xy)| (l, v / tot.max(1e-9), [xy[0] / v.max(1e-9), xy[1] / v.max(1e-9)]))
            })
            .collect()
    }

    fn set_key(&mut self, s: &Shot, mut items: Vec<Item>, ti: &[i32], ts: &[f32]) {
        let np = self.pw * self.ph;
        let mut lab = vec![(0u32, 1.0f32); np];
        // 검출되지 않은 물체(손에 들린 것 등): 앞 키프레임에서 옮겨 온 번호를 이어 감
        if self.key.is_some() && ti.len() == np * TOPK {
            for (p, (l, c, _)) in self.vote(ti, ts).into_iter().enumerate() {
                if l != 0 && c >= CONF && items.iter().any(|i| i.id == l && i.cover.is_empty()) {
                    lab[p] = (l, c);
                }
            }
        }
        // 아직 기억에 넣지 않은 움직임은 이어 감
        for i in items.iter_mut().filter(|i| i.cover.is_empty()) {
            if let Some(Now::At(p, _)) = self.last.get(&i.id).map(|l| l.now) {
                i.pos = p;
            }
        }
        let mut best = vec![0f32; np];
        for i in &items {
            // 절반 넘게 덮은 패치. 작은 물체는 그런 패치가 없으니 가장 많이 덮은 패치
            let top = i.cover.iter().map(|c| c.1).fold(0.0, f32::max);
            for &(p, f) in i.cover.iter().filter(|c| c.1 >= 0.5f32.min(top)) {
                if f > best[p] {
                    (best[p], lab[p]) = (f, (i.id, 1.0));
                }
            }
        }
        // 이 키프레임에서 다시 검출된 물체는 기억한 자리가 새 기준
        self.last.retain(|id, _| items.iter().any(|i| i.id == *id && i.cover.is_empty()));
        self.key = Some(Key { t: s.t, items, lab, obs: observe(s, self.pw, self.ph) });
    }

    fn step(&mut self, s: &Shot, ti: &[i32], ts: &[f32]) -> Vec<(u32, Now)> {
        let v = self.vote(ti, ts);
        let o = observe(s, self.pw, self.ph);
        let k = self.key.as_ref().unwrap();
        let still = (0..3).all(|i| (o.p[i] - k.obs.p[i]).abs() <= CAM_M && (0..3).all(|j| (o.r[i][j] - k.obs.r[i][j]).abs() <= CAM_R));
        let changed = change(&k.obs, &o);
        let near: Vec<usize> = (0..changed.len()).filter(|&p| o.dep[p] > 0.0 && o.dep[p] < k.obs.dep[p] - FRONT).collect();
        let xy = |p: usize| [(p % self.pw) as i32, (p / self.pw) as i32];
        let hand_by = |ps: &[usize]| {
            ps.iter().any(|&p| {
                let a = xy(p);
                near.iter().any(|&q| (xy(q)[0] - a[0]).abs() <= PAD && (xy(q)[1] - a[1]).abs() <= PAD)
            })
        };
        let med = |o: &Obs, ps: &[usize]| {
            let mut z: Vec<f32> = ps.iter().map(|&p| o.dep[p]).filter(|z| *z > 0.0).collect();
            z.sort_by(f32::total_cmp);
            z.get(z.len() / 2).copied()
        };
        let dbg = std::env::var_os("PAM_FOLLOW_DBG").is_some();
        let mut out = vec![];
        for it in &k.items {
            let at: Vec<usize> = (0..k.lab.len()).filter(|&p| k.lab[p].0 == it.id).collect();
            if at.is_empty() {
                continue;
            }
            let was = self.last.get(&it.id).copied();
            // 새 증거가 없을 때: 앞서 낸 것(기억과 다르면)
            let keep = was.map(|w| w.now).or((it.pos != it.mem).then_some(Now::At(it.pos, false)));
            if !still {
                out.extend(keep.map(|n| (it.id, n)));
                continue;
            }
            let part = |ps: &[usize]| ps.iter().filter(|&&p| changed[p]).count() as f32 / ps.len().max(1) as f32;
            if part(&at) < CHG {
                // 키프레임 자리 그대로
                self.last.remove(&it.id);
                if it.pos != it.mem {
                    out.push((it.id, Now::At(it.pos, true)));
                }
                continue;
            }
            let found: Vec<usize> = (0..v.len()).filter(|&p| v[p].0 == it.id && v[p].1 >= CONF).collect();
            let (mut d, mut n, mut sim) = ([0f32; 2], 1e-9, 0.0);
            let disp = |p: usize| [(p % self.pw) as f32 - v[p].2[0], (p / self.pw) as f32 - v[p].2[1]];
            for &p in &found {
                let (c, e) = (v[p].1, disp(p));
                d = [d[0] + c * e[0], d[1] + c * e[1]];
                (n, sim) = (n + c, sim + ts[p * TOPK] / found.len() as f32);
            }
            let d = d.map(|x| x / n);
            let spread = (found.iter().map(|&p| v[p].1 * ((disp(p)[0] - d[0]).powi(2) + (disp(p)[1] - d[1]).powi(2))).sum::<f32>() / n).sqrt();
            let (nf, na) = (found.len() as f32, at.len() as f32);
            let good = nf >= (KEEP * na).max(1.0) && nf <= MORE * na + 1.0 && spread <= SPREAD && sim >= SIM;
            if dbg {
                common::info!("따라가기 {:.2} #{} 패치 {}→{} 흩어짐 {spread:.2} 닮음 {sim:.2} 옮김 ({:.1}, {:.1}) 바뀜 {:.2} → {:.2} 손 {} {}", s.t, it.id, at.len(), found.len(), d[0], d[1], part(&at), part(&found), hand_by(&at), if good { "O" } else { "x" });
            }
            if good && d[0].hypot(d[1]) < STILL {
                self.last.remove(&it.id);
                if it.pos != it.mem {
                    out.push((it.id, Now::At(it.pos, true)));
                }
                continue;
            }
            if good && part(&found) >= NEWCHG {
                // 키프레임 자리 가운데(마스크가 덮은 몫으로) → 화면에서 d 만큼 → 깊이로 세계 자리
                let (mut c, mut n) = ([0f64; 2], 0.0);
                let cover: Vec<(usize, f32)> = if it.cover.is_empty() { at.iter().map(|&p| (p, 1.0)).collect() } else { it.cover.clone() };
                for (p, f) in cover {
                    c = [c[0] + f as f64 * (p % self.pw) as f64, c[1] + f as f64 * (p / self.pw) as f64];
                    n += f as f64;
                }
                let c = c.map(|x| x / n);
                let w0 = k.obs.world(c, med(&k.obs, &at), it.pos[2]);
                let w1 = o.world([c[0] + d[0] as f64, c[1] + d[1] as f64], med(&o, &found), it.pos[2]);
                if let (Some(a), Some(b)) = (w0, w1) {
                    let p = [0, 1, 2].map(|i| it.pos[i] + b[i] - a[i]);
                    let rest = match was {
                        Some(Last { now: Now::At(q, _), rest, .. }) if crate::geom::norm(&crate::geom::sub(&p, &q)) <= SETTLE_M => rest + 1,
                        _ => 0,
                    };
                    let now = Now::At(p, rest >= SETTLE_N);
                    self.last.insert(it.id, Last { now, miss: 0, rest });
                    out.push((it.id, now));
                    continue;
                }
            }
            // 믿을 짝이 없음: 둘레에 손이 없으면 없어짐, 있으면 앞서 낸 것 그대로
            let seen = at.iter().filter(|&&p| o.dep[p] > 0.0).count() * 3 >= at.len();
            let miss = if seen && !hand_by(&at) { was.map_or(0, |w| w.miss) + 1 } else { 0 };
            let now = if miss >= GONE_N { Some(Now::Gone) } else { keep };
            self.last.insert(it.id, Last { now: now.unwrap_or(Now::At(it.pos, false)), miss, rest: 0 });
            out.extend(now.filter(|n| *n == Now::Gone || !matches!(n, Now::At(p, _) if *p == it.mem)).map(|n| (it.id, n)));
        }
        out
    }
}

fn observe(s: &Shot, pw: usize, ph: usize) -> Obs {
    let (sx, sy) = (s.w as f64 / pw as f64, s.h as f64 / ph as f64);
    let (mut dep, mut col) = (vec![0f32; pw * ph], vec![[0f32; 3]; pw * ph]);
    let mut z = vec![];
    for p in 0..pw * ph {
        let (x0, y0) = (((p % pw) as f64 * sx) as usize, ((p / pw) as f64 * sy) as usize);
        z.clear();
        let mut n = 0.0;
        for y in (y0..(y0 + sy as usize).min(s.h)).step_by(4) {
            for x in (x0..(x0 + sx as usize).min(s.w)).step_by(4) {
                let i = y * s.w + x;
                if s.depth[i] > 0 {
                    z.push(s.depth[i]);
                }
                (0..3).for_each(|c| col[p][c] += s.rgb[3 * i + c] as f32);
                n += 1.0;
            }
        }
        col[p] = col[p].map(|c| c / n);
        if z.len() as f32 >= 0.25 * n {
            let m = z.len() / 2;
            dep[p] = *z.select_nth_unstable(m).1 as f32 / s.per_m;
        }
    }
    Obs { dep, col, k: s.k, r: s.r, p: s.p, s: [sx, sy] }
}

/// 패치마다 두 장면이 다른가(자동 노출은 장면 전체 밝기 비의 중앙값으로 뺌)
fn change(a: &Obs, b: &Obs) -> Vec<bool> {
    let mut g: Vec<f32> = a.col.iter().zip(&b.col).map(|(x, y)| (x[1] + 1.0) / (y[1] + 1.0)).collect();
    let m = g.len() / 2;
    let g = *g.select_nth_unstable_by(m, f32::total_cmp).1;
    (0..a.dep.len())
        .map(|p| {
            let c: f32 = (0..3).map(|i| (a.col[p][i] - (b.col[p][i] * g).min(255.0)).abs()).sum();
            let (x, y) = (a.dep[p], b.dep[p]);
            c > DCOL || (x > 0.0 && y > 0.0 && (x - y).abs() > DDEP + 0.01 * x)
        })
        .collect()
}

impl Obs {
    /// 패치 자리 c(칸, 가운데 기준) + 깊이 → 세계. 깊이가 없으면 높이 z 인 면과 만나는 곳
    fn world(&self, c: [f64; 2], dep: Option<f32>, z: f64) -> Option<V3> {
        let [fx, fy, cx, cy] = self.k;
        let ray = [((c[0] + 0.5) * self.s[0] - cx) / fx, ((c[1] + 0.5) * self.s[1] - cy) / fy, 1.0];
        let d = [0, 1, 2].map(|i| dot3(&self.r[i], &ray));
        let t = match dep {
            Some(v) => v as f64,
            None if d[2].abs() > 0.1 => (z - self.p[2]) / d[2],
            None => return None,
        };
        (t > 0.0).then(|| [0, 1, 2].map(|i| self.p[i] + t * d[i]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const K: [f64; 4] = [600.0, 600.0, 320.0, 240.0];
    const DOWN: M3 = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];

    /// 책상(높이 0)을 0.3 m 위에서 내려다본 640 × 480, 패치 20 × 15. boxes = 패치 자리 [x0, y0, x1, y1] · 깊이(mm) · 밝기
    fn shot(t: f64, boxes: &[([usize; 4], u16, u8)]) -> Shot {
        let (mut rgb, mut depth) = (vec![40u8; 640 * 480 * 3], vec![300u16; 640 * 480]);
        for (b, z, c) in boxes {
            for y in b[1] * 32..b[3] * 32 {
                for x in b[0] * 32..b[2] * 32 {
                    depth[y * 640 + x] = *z;
                    rgb[3 * (y * 640 + x)..][..3].fill(*c);
                }
            }
        }
        Shot { t, rgb, depth, per_m: 1000.0, w: 640, h: 480, k: K, r: DOWN, p: [0.0, 0.0, 0.3] }
    }
    /// 물체 패치가 (dx, dy) 옮긴 장면의 이웃 표(물체가 없으면 None)
    fn top(from: [usize; 4], by: Option<[i32; 2]>) -> (Vec<i32>, Vec<f32>) {
        let (mut ti, mut ts) = (vec![-1; 300 * TOPK], vec![0.0; 300 * TOPK]);
        for p in 0..300usize {
            let (x, y) = ((p % 20) as i32, (p / 20) as i32);
            let q = by.map(|d| [x - d[0], y - d[1]]).filter(|q| (from[0] as i32..from[2] as i32).contains(&q[0]) && (from[1] as i32..from[3] as i32).contains(&q[1]));
            // 물체가 아닌 패치는 배경(0, 0)과 짝
            (ti[p * TOPK], ts[p * TOPK]) = (q.map_or(0, |q| q[1] * 20 + q[0]), 0.9);
        }
        (ti, ts)
    }
    const CUP: [usize; 4] = [5, 5, 8, 8];

    fn keyed() -> State {
        let mut s = State { pw: 20, ph: 15, ..Default::default() };
        let cover = (5..8).flat_map(|y| (5..8).map(move |x| (y * 20 + x, 1.0))).collect();
        s.set_key(&shot(0.0, &[(CUP, 260, 200)]), vec![Item { id: 7, pos: [-0.06, 0.03, 0.02], mem: [-0.06, 0.03, 0.02], cover }], &[], &[]);
        s
    }

    #[test]
    fn follows_a_moving_object_and_leaves_a_still_one() {
        let mut s = keyed();
        let (ti, ts) = top(CUP, Some([0, 0]));
        assert!(s.step(&shot(0.1, &[(CUP, 260, 200)]), &ti, &ts).is_empty(), "가만히 있는 물체");
        // 오른쪽으로 4 패치(128 화소, 깊이 0.26 m 에서 55 mm)
        let (ti, ts) = top(CUP, Some([4, 0]));
        let r = s.step(&shot(0.2, &[([9, 5, 12, 8], 260, 200)]), &ti, &ts);
        let [(7, Now::At(p, false))] = r[..] else { panic!("{r:?}") };
        assert!((p[0] - (-0.06 + 0.0555)).abs() < 0.003 && (p[1] - 0.03).abs() < 0.003 && (p[2] - 0.02).abs() < 0.003, "{p:?}");
    }

    #[test]
    fn hand_that_draws_the_labels_moves_nothing() {
        // 손이 가리는 동안 번호가 손의 패치에 흩어져 붙음(짝지은 자리가 제각각)
        let mut s = keyed();
        let (mut ti, ts) = top(CUP, None);
        for (n, p) in [63usize, 70, 105, 108, 124, 147, 169, 190].into_iter().enumerate() {
            ti[p * TOPK] = ((5 + n / 3) * 20 + 5 + n % 3) as i32;
        }
        for i in 1..9 {
            assert!(s.step(&shot(0.1 * i as f64, &[([3, 3, 12, 12], 150, 120)]), &ti, &ts).is_empty());
        }
    }

    #[test]
    fn rested_object_is_settled() {
        let mut s = keyed();
        let (ti, ts) = top(CUP, Some([4, 0]));
        let mut last = None;
        for i in 0..=SETTLE_N {
            last = s.step(&shot(0.1 * i as f64, &[([9, 5, 12, 8], 260, 200)]), &ti, &ts).pop();
        }
        assert!(matches!(last, Some((7, Now::At(_, true)))), "{last:?}");
    }

    #[test]
    fn moving_camera_moves_no_object() {
        // 팔이 카메라를 옮기는 동안(자세 10 mm · 화면 4 패치) 물체는 그대로, 없어짐도 내지 않음
        for by in [Some([4, 0]), None] {
            let (mut s, (ti, ts)) = (keyed(), top(CUP, by));
            for i in 1..9 {
                let mut f = shot(0.1 * i as f64, &[([9, 5, 12, 8], 260, 200)]);
                f.p[0] = 0.01;
                assert!(s.step(&f, &ti, &ts).is_empty());
            }
        }
    }

    #[test]
    fn taken_object_goes_in_a_few_frames_but_a_covered_one_stays() {
        let none = top(CUP, None);
        let mut s = keyed();
        for _ in 1..GONE_N {
            assert!(s.step(&shot(0.1, &[]), &none.0, &none.1).is_empty());
        }
        assert_eq!(s.step(&shot(0.2, &[]), &none.0, &none.1), vec![(7, Now::Gone)]);
        // 손이 앞을 가림(깊이 0.15 m): 몇 장이 지나도 그대로
        let mut s = keyed();
        for i in 1..9 {
            assert!(s.step(&shot(0.1 * i as f64, &[([3, 3, 12, 12], 150, 120)]), &none.0, &none.1).is_empty());
        }
        // 특징만 못 찾고 그 자리 사진은 그대로: 남김
        let mut s = keyed();
        for i in 1..9 {
            assert!(s.step(&shot(0.1 * i as f64, &[(CUP, 260, 200)]), &none.0, &none.1).is_empty());
        }
    }
}
