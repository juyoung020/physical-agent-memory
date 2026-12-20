//! 분할 모델(ObjectSAM · YOLO26-seg 꼴, end-to-end ONNX) 추론을 직접 짠 CUDA(gpu/cuda/seg.cu)로.
//!
//! ONNX 그래프를 처음 한 번 연산 목록으로 푼다: 모양을 따라가며 텐서마다 장치 메모리 자리를 정하고, 합성곱 → Sigmoid → Mul(SiLU)은 합성곱 하나로 합친다.
//! 돌리는 것은 머리 출력 9 개(보폭 8 · 16 · 32 마다 상자 거리 4 · 점수 로짓 nc · 계수 pc)와 원형까지다.
//! 상위 300 고르기와 상자 계산은 NPU 머리 출력 모델과 같은 CPU 코드(pipeline seg::heads_to_det)가 한다.
use crate::onnx;
use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, c_char};

#[repr(C)]
struct Raw {
    _p: [u8; 0],
}

unsafe extern "C" {
    fn pam_seg_create(n_act: i64, n_w: i64, n_out: i64, n_in: i64) -> *mut Raw;
    fn pam_seg_weights(s: *mut Raw, w: *const f32) -> i32;
    fn pam_seg_ready(s: *mut Raw, ops: *const Op, n: i32) -> i32;
    fn pam_seg_in(s: *mut Raw) -> *mut u8;
    fn pam_seg_out(s: *mut Raw) -> *const f32;
    fn pam_seg_run(s: *mut Raw) -> i32;
    fn pam_seg_error(s: *mut Raw) -> *const c_char;
    fn pam_seg_destroy(s: *mut Raw);
}

/// 연산 하나(seg.cu 의 Op 와 같은 배치)
#[repr(C)]
#[derive(Clone, Copy)]
struct Op {
    kind: i32,
    a: [i32; 15],
    p: [i64; 6],
}

// 연산 종류(seg.cu 의 Kind)
const PREP: i32 = 0;
const CONV: i32 = 1;
const DW: i32 = 2;
const CONVT: i32 = 3;
const MAXPOOL: i32 = 4;
const RESIZE: i32 = 5;
const BIN: i32 = 6;
const SIGMOID: i32 = 7;
const COPY: i32 = 8;
const MATMUL: i32 = 9;
const SOFTMAX: i32 = 10;

// 메모리 판: 활성값 · 가중치 · 출력(호스트) · 입력(호스트)
const ACT: i64 = 0;
const WTS: i64 = 1;
const OUT: i64 = 2;
const INP: i64 = 3;
fn at(base: i64, off: usize) -> i64 {
    (base << 40) | off as i64
}

#[derive(Clone)]
struct T {
    shape: Vec<usize>,
    loc: i64,
}

impl T {
    fn n(&self) -> usize {
        self.shape.iter().product()
    }
    /// 4 차원으로(앞을 1 로 채움)
    fn dims4(&self) -> Option<[usize; 4]> {
        if self.shape.len() > 4 {
            return None;
        }
        let mut d = [1usize; 4];
        d[4 - self.shape.len()..].copy_from_slice(&self.shape);
        Some(d)
    }
}

fn strides(d: &[usize; 4]) -> [usize; 4] {
    [d[1] * d[2] * d[3], d[2] * d[3], d[3], 1]
}

/// 입력 사진 → 모델 입력(GPU 첫 연산): 사진(src) 을 new 크기로 쌍선형으로 줄이거나 늘려(OpenCV INTER_LINEAR 과 같은 좌표, 화소값은 정수로 반올림)
/// dst 판의 (pad_x, pad_y) 에 놓고, 나머지는 회색 114. new == src 이면 그대로 옮김
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prep {
    pub src: (usize, usize),
    pub dst: (usize, usize),
    pub new: (usize, usize),
    pub pad: (usize, usize),
}

impl Prep {
    /// 이미 레터박스한 정사각 s×s 사진을 그대로
    pub fn square(s: usize) -> Prep {
        Prep { src: (s, s), dst: (s, s), new: (s, s), pad: (0, 0) }
    }
    /// Ultralytics LetterBox(auto, 보폭 stride, 가운데): 긴 변을 long 으로 맞춘 뒤 짧은 변은 보폭 배수까지만 채움
    pub fn letterbox(w: usize, h: usize, long: usize, stride: usize) -> Prep {
        let r = (long as f64 / h as f64).min(long as f64 / w as f64);
        let new = ((w as f64 * r).round() as usize, (h as f64 * r).round() as usize);
        let (dw, dh) = (((long - new.0) % stride) as f64 / 2.0, ((long - new.1) % stride) as f64 / 2.0);
        // 파이썬 round(짝수 반올림)와 같음: 0.1 을 빼고 더해 반쪽이 정해짐
        let (l, t) = ((dw - 0.1).round_ties_even() as usize, (dh - 0.1).round_ties_even() as usize);
        let (r_, b) = ((dw + 0.1).round_ties_even() as usize, (dh + 0.1).round_ties_even() as usize);
        Prep { src: (w, h), dst: (new.0 + l + r_, new.1 + t + b), new, pad: (l, t) }
    }
}

/// 분할 모델 하나(입력 크기 고정). 한 장 = CUDA 그래프 하나
pub struct Seg {
    raw: *mut Raw,
    pub prep: Prep,
    n_out: usize,
    /// 출력 버퍼 안 머리 자리: 단계마다 (상자, 점수 nc, 계수 pc) 시작
    pub heads: [[usize; 3]; 3],
    /// 상자 머리: 변마다 거리 칸 수(1 = 거리 바로, 그 위 = DFL 분포 칸 수)
    pub reg: usize,
    pub nc: usize,
    /// 원형: 출력 버퍼 안 (시작, 길이)과 채널 · 높이 · 너비
    pub proto: (usize, usize),
    pub pc: usize,
    pub ph: usize,
    pub pw: usize,
    /// 장치 메모리: 활성값 · 가중치(바이트)
    pub act_bytes: usize,
    pub w_bytes: usize,
}

unsafe impl Send for Seg {}

/// 텐서 자리 정하기(첫 바퀴에서 모양을 안 뒤 두 번째 바퀴에 씀)
#[derive(Default)]
struct Layout {
    /// 출력 판에 둘 텐서 → 시작(원소)
    out_at: HashMap<String, usize>,
    /// Concat(채널) 출력 안에 바로 만들 텐서 → (Concat 출력, 채널 위치): 복사가 없어진다
    place: HashMap<String, (String, usize)>,
    /// 첫 바퀴 모양
    shapes: HashMap<String, Vec<usize>>,
}

struct Plan<'m> {
    m: &'m onnx::Model<'m>,
    t: HashMap<String, T>,
    ops: Vec<Op>,
    n_act: usize,
    w: Vec<f32>,
    wloc: HashMap<String, i64>,
    lay: &'m Layout,
    /// 미리 잡은 Concat 출력 자리
    pre: HashMap<String, i64>,
    /// 새로 잡은 텐서(이름, 자리, 원소 수): 조각(view)의 뿌리 찾기용
    fresh: Vec<(String, i64, usize)>,
}

impl Plan<'_> {
    fn new_act(&mut self, n: usize) -> i64 {
        let o = self.n_act;
        self.n_act += n.div_ceil(64) * 64; // 256 B 정렬
        at(ACT, o)
    }
    /// 텐서 자리: 출력 판 · 들어갈 Concat 출력 안 · 미리 잡은 자리 · 새 활성값 자리 순
    fn slot(&mut self, name: &str, n: usize) -> i64 {
        if let Some(&o) = self.lay.out_at.get(name) {
            return at(OUT, o);
        }
        if let Some(&l) = self.pre.get(name) {
            return l;
        }
        let l = match self.lay.place.get(name) {
            Some((c, ch)) => {
                let cs = &self.lay.shapes[c];
                let base = self.slot(c, cs.iter().product());
                base + (ch * cs[2] * cs[3]) as i64
            }
            None => self.new_act(n),
        };
        self.pre.insert(name.to_string(), l);
        l
    }
    fn alloc(&mut self, name: &str, shape: Vec<usize>) -> i64 {
        let n: usize = shape.iter().product();
        let loc = self.slot(name, n);
        self.fresh.push((name.to_string(), loc, n));
        self.t.insert(name.to_string(), T { shape, loc });
        loc
    }
    /// 입력 텐서: 활성값이면 그대로, 실수 상수면 가중치 판에 올림
    fn get(&mut self, name: &str) -> Result<T, String> {
        if let Some(t) = self.t.get(name) {
            return Ok(t.clone());
        }
        let c = self.m.inits.get(name).ok_or_else(|| format!("분할: 입력 {name} 없음"))?;
        let loc = match self.wloc.get(name) {
            Some(&l) => l,
            None => {
                let v = c.to_f32();
                let l = at(WTS, self.w.len());
                self.w.extend_from_slice(&v);
                self.w.resize(self.w.len().div_ceil(64) * 64, 0.0);
                self.wloc.insert(name.to_string(), l);
                l
            }
        };
        let shape = c.dims.iter().map(|&d| d as usize).collect();
        Ok(T { shape, loc })
    }
    fn op(&mut self, kind: i32, a: &[usize], p: &[i64]) {
        let mut o = Op { kind, a: [0; 15], p: [-1; 6] };
        for (d, &v) in o.a.iter_mut().zip(a) {
            *d = v as i32;
        }
        o.p[..p.len()].copy_from_slice(p);
        self.ops.push(o);
    }
    /// 4 차원 띄엄 복사: 모양 d, 원본(자리 · 간격), 대상(자리 · 간격)
    fn copy(&mut self, d: [usize; 4], src: i64, ss: [usize; 4], dst: i64, ds: [usize; 4]) {
        if src == dst && (0..4).all(|k| d[k] == 1 || ss[k] == ds[k]) {
            return; // 이미 제자리
        }
        let a: Vec<usize> = d.iter().chain(&ss).chain(&ds).copied().collect();
        self.op(COPY, &a, &[src, dst]);
    }
}

fn ints(n: &onnx::Node, k: &str) -> Vec<i64> {
    n.attr(k).map(|a| a.ints.clone()).unwrap_or_default()
}
fn int(n: &onnx::Node, k: &str, def: i64) -> i64 {
    n.attr(k).map_or(def, |a| a.i)
}
fn axis(a: i64, rank: usize) -> usize {
    if a < 0 { (a + rank as i64) as usize } else { a as usize }
}
impl Seg {
    /// ONNX 파일(입력 [1,3,s,s] f32 /255, 레터박스한 s×s 사진)로 만든다. 그래프에 모르는 연산이 있으면 Err(부르는 쪽이 ONNX Runtime 으로)
    pub fn open(path: &str, s: usize) -> Result<Seg, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        let m = onnx::parse(&bytes)?;
        let made: HashMap<&str, usize> = m.nodes.iter().enumerate().flat_map(|(i, n)| n.outputs.iter().map(move |o| (o.as_str(), i))).collect();
        let mut uses: HashMap<&str, Vec<usize>> = HashMap::new();
        for (i, n) in m.nodes.iter().enumerate() {
            for x in &n.inputs {
                uses.entry(x.as_str()).or_default().push(i);
            }
        }
        // 머리 출력 = 합성곱 → Reshape → Concat 의 합성곱 출력
        let heads: Vec<String> = m
            .nodes
            .iter()
            .filter(|n| n.op == "Reshape" && made.get(n.inputs[0].as_str()).is_some_and(|&i| m.nodes[i].op == "Conv"))
            .filter(|n| uses.get(n.outputs[0].as_str()).is_some_and(|u| u.iter().all(|&i| m.nodes[i].op == "Concat")))
            .map(|n| n.inputs[0].clone())
            .collect();
        if heads.len() != 9 {
            return Err(format!("분할: 머리 출력 {} 개(9 개여야 함)", heads.len()));
        }
        // 머리 아래쪽(후처리)에 있지 않은 그래프 출력 = 원형
        let mut below: HashSet<&str> = heads.iter().map(|s| s.as_str()).collect();
        for n in &m.nodes {
            if n.inputs.iter().any(|x| below.contains(x.as_str())) {
                below.extend(n.outputs.iter().map(|s| s.as_str()));
            }
        }
        let protos: Vec<&String> = m.outputs.iter().filter(|o| !below.contains(o.as_str())).collect();
        let [proto] = protos[..] else { return Err(format!("분할: 원형 출력 {} 개(1 개여야 함)", protos.len())) };
        // 역할: 높이로 단계(보폭 8 · 16 · 32), 채널로 상자(4) · 계수(원형 채널) · 점수(나머지)
        let role = |_: &str, d: &[usize], pc: usize| {
            let l = [8, 16, 32].iter().position(|&st| s / st == d[2]).unwrap_or(9);
            (l, if d[1] == 4 { 0 } else if d[1] == pc { 2 } else { 1 })
        };
        Self::from_graph(&m, &heads, proto, Prep::square(s), &role)
    }

    /// 그래프 하나(ONNX 노드 꼴)로 만든다: 머리 출력 9 개 · 원형까지만 돌린다. role(이름, 모양, 원형 채널) = (단계 0..3, 0 상자 · 1 점수 · 2 계수)
    pub fn from_graph(m: &onnx::Model, heads: &[String], proto: &str, prep: Prep, role: &dyn Fn(&str, &[usize], usize) -> (usize, usize)) -> Result<Seg, String> {
        let made: HashMap<&str, usize> = m.nodes.iter().enumerate().flat_map(|(i, n)| n.outputs.iter().map(move |o| (o.as_str(), i))).collect();
        let mut uses: HashMap<&str, Vec<usize>> = HashMap::new();
        for (i, n) in m.nodes.iter().enumerate() {
            for x in &n.inputs {
                uses.entry(x.as_str()).or_default().push(i);
            }
        }
        // 필요한 노드: 머리 · 원형에서 거슬러 올라감
        let mut need: HashSet<&str> = heads.iter().map(|s| s.as_str()).collect();
        need.insert(proto);
        let mut run = vec![false; m.nodes.len()];
        for (i, n) in m.nodes.iter().enumerate().rev() {
            if n.outputs.iter().any(|o| need.contains(o.as_str())) {
                run[i] = true;
                need.extend(n.inputs.iter().map(|s| s.as_str()));
            }
        }
        let input = m
            .nodes
            .iter()
            .enumerate()
            .filter(|(i, _)| run[*i])
            .flat_map(|(_, n)| n.inputs.iter())
            .find(|x| !x.is_empty() && !made.contains_key(x.as_str()) && !m.inits.contains_key(x.as_str()) && !m.ints.contains_key(x.as_str()))
            .ok_or("분할: 입력 없음")?
            .clone();

        // 자리는 모양을 알아야 정해지므로, 먼저 모양만 따라가는 한 바퀴 뒤 다시 짠다
        let first_lay = Layout::default();
        let first = Self::plan(m, &run, &uses, &input, prep, &first_lay)?;
        let shapes = first.t.clone();
        let hs = |n: &str| shapes[n].shape.clone();
        let ps = hs(proto);
        let (pc, ph, pw) = (ps[1], ps[2], ps[3]);
        let mut heads_at = [[usize::MAX; 3]; 3];
        let mut out_at = HashMap::new();
        let (mut nc, mut reg) = (0, 1);
        let mut off = 0;
        let mut lv: Vec<(usize, usize, &String)> = heads
            .iter()
            .map(|h| {
                let (l, k) = role(h, &hs(h), pc);
                (l, k, h)
            })
            .collect();
        lv.sort();
        for &(l, k, h) in &lv {
            if l > 2 || k > 2 || heads_at[l][k] != usize::MAX {
                return Err("분할: 머리 출력 모양이 보폭 8 · 16 · 32 × (상자 · 점수 · 계수)가 아님".into());
            }
            let d = hs(h);
            match k {
                0 => reg = d[1] / 4,
                1 => nc = d[1],
                _ => {}
            }
            heads_at[l][k] = off;
            out_at.insert(h.clone(), off);
            off += d[1] * d[2] * d[3];
        }
        out_at.insert(proto.to_string(), off);
        let proto_at = (off, pc * ph * pw);
        let n_out = off + pc * ph * pw;
        let place = Self::place(m, &run, &first, &out_at, &input);
        let lay = Layout { out_at, place, shapes: shapes.iter().map(|(k, t)| (k.clone(), t.shape.clone())).collect() };
        let p = Self::plan(m, &run, &uses, &input, prep, &lay)?;
        let raw = unsafe { pam_seg_create(p.n_act as i64, p.w.len().max(1) as i64, n_out as i64, (prep.src.0 * prep.src.1 * 3) as i64) };
        if raw.is_null() {
            return Err("분할: CUDA 시작 실패(메모리)".into());
        }
        let me = Seg { raw, prep, n_out, heads: heads_at, reg, nc, proto: proto_at, pc, ph, pw, act_bytes: p.n_act * 4, w_bytes: p.w.len() * 4 };
        let ok = unsafe { pam_seg_weights(raw, p.w.as_ptr()) == 0 && pam_seg_ready(raw, p.ops.as_ptr(), p.ops.len() as i32) == 0 };
        if !ok {
            return Err(format!("분할: CUDA {}", me.error()));
        }
        Ok(me)
    }


    fn error(&self) -> String {
        unsafe { CStr::from_ptr(pam_seg_error(self.raw)) }.to_string_lossy().into_owned()
    }

    /// Concat(채널, 배치 1)의 입력을 Concat 출력 안에 바로 만들 자리. 입력이 Split 조각이면 그 뿌리 텐서를 통째로 넣는다
    /// (뿌리가 덮는 채널의 다른 입력도 같은 뿌리의 맞는 조각일 때만)
    fn place(m: &onnx::Model, run: &[bool], first: &Plan, out_at: &HashMap<String, usize>, input: &str) -> HashMap<String, (String, usize)> {
        let mut place: HashMap<String, (String, usize)> = HashMap::new();
        // 자리 → 뿌리(이름, 시작, 원소 수)
        let root = |loc: i64| first.fresh.iter().find(|f| loc >= f.1 && loc < f.1 + f.2 as i64).cloned();
        for (i, n) in m.nodes.iter().enumerate() {
            if !run[i] || n.op != "Concat" {
                continue;
            }
            let ts: Vec<&T> = n.inputs.iter().filter_map(|k| first.t.get(k)).collect();
            let Some(o) = first.t.get(&n.outputs[0]) else { continue };
            if ts.len() != n.inputs.len() || out_at.contains_key(&n.outputs[0]) || o.shape.len() != 4 || o.shape[0] != 1 || axis(int(n, "axis", 0), 4) != 1 {
                continue;
            }
            let hw = o.shape[2] * o.shape[3];
            // 입력마다 (뿌리, 뿌리 안 채널, Concat 안 채널, 채널 수)
            let mut at_c = 0;
            let mut parts = vec![];
            for t in &ts {
                let r = root(t.loc).filter(|r| (t.loc - r.1) as usize % hw == 0);
                parts.push((r.map(|r| (r.0, (t.loc - r.1) as usize / hw, r.2 / hw)), at_c, t.shape[1]));
                at_c += t.shape[1];
            }
            for (r, c0, _) in &parts {
                let Some((rn, rc, rlen)) = r else { continue };
                if rn == input || rn == &n.outputs[0] || out_at.contains_key(rn) || place.contains_key(rn) || *c0 < *rc {
                    continue;
                }
                let s0 = c0 - rc;
                if s0 + rlen > o.shape[1] || first.t[rn].shape.len() != 4 || first.t[rn].shape[2] * first.t[rn].shape[3] != hw {
                    continue;
                }
                // 뿌리가 덮는 채널 [s0, s0 + rlen) 의 입력은 모두 같은 뿌리의 같은 자리여야
                let ok = parts.iter().all(|(r2, c2, n2)| {
                    let overlap = *c2 < s0 + rlen && c2 + n2 > s0;
                    !overlap || r2.as_ref().is_some_and(|(rn2, rc2, _)| rn2 == rn && c2 - rc2 == s0 && *c2 >= *rc2)
                });
                if ok {
                    place.insert(rn.clone(), (n.outputs[0].clone(), s0));
                }
            }
        }
        place
    }

    /// 노드를 차례로 연산 목록으로
    fn plan<'m>(m: &'m onnx::Model<'m>, run: &[bool], uses: &HashMap<&str, Vec<usize>>, input: &str, prep: Prep, lay: &'m Layout) -> Result<Plan<'m>, String> {
        let out_at = &lay.out_at;
        let mut p = Plan { m, t: HashMap::new(), ops: vec![], n_act: 0, w: vec![], wloc: HashMap::new(), lay, pre: HashMap::new(), fresh: vec![] };
        let x = p.alloc(input, vec![1, 3, prep.dst.1, prep.dst.0]);
        let (s, d, n, pd) = (prep.src, prep.dst, prep.new, prep.pad);
        p.op(PREP, &[s.0, s.1, d.0, d.1, n.0, n.1, pd.0, pd.1], &[at(INP, 0), x]);
        let mut skip = vec![false; m.nodes.len()];
        let one_use = |o: &str| uses.get(o).map_or(0, |u| u.len());
        for (i, n) in m.nodes.iter().enumerate() {
            if !run[i] || skip[i] {
                continue;
            }
            let bad = || format!("분할: 지원하지 않는 {} ({})", n.op, n.name);
            match n.op.as_str() {
                "Conv" | "ConvTranspose" => {
                    let x = p.get(&n.inputs[0])?;
                    let w = p.get(&n.inputs[1])?;
                    let b = match n.inputs.get(2) {
                        Some(b) if !b.is_empty() => p.get(b)?.loc,
                        _ => -1,
                    };
                    let k = w.shape[2];
                    let st = ints(n, "strides").first().copied().unwrap_or(1) as usize;
                    let pd = ints(n, "pads");
                    let pad = pd.first().copied().unwrap_or(0) as usize;
                    if pd.iter().any(|&v| v as usize != pad) || ints(n, "dilations").iter().any(|&v| v != 1) || w.shape[2] != w.shape[3] {
                        return Err(bad());
                    }
                    let g = int(n, "group", 1) as usize;
                    let (ci, h, wd) = (x.shape[1], x.shape[2], x.shape[3]);
                    // SiLU 합치기: 출력을 Sigmoid 하나와 그 결과를 곱하는 Mul 하나만 씀
                    let mut out = n.outputs[0].clone();
                    let mut act = 0;
                    if let Some(u) = uses.get(out.as_str()).filter(|u| u.len() == 2) {
                        let (a, b) = (&m.nodes[u[0]], &m.nodes[u[1]]);
                        let (sg, ml, si, mi) = if a.op == "Sigmoid" { (a, b, u[0], u[1]) } else { (b, a, u[1], u[0]) };
                        if sg.op == "Sigmoid" && ml.op == "Mul" && one_use(&sg.outputs[0]) == 1 && ml.inputs.contains(&out) && ml.inputs.contains(&sg.outputs[0]) {
                            skip[si] = true;
                            skip[mi] = true;
                            out = ml.outputs[0].clone();
                            act = 1;
                        }
                    }
                    // 잔차 합치기: 출력을 Add 하나만 쓰고, 다른 쪽 입력이 이미 계산된 같은 모양 텐서
                    let mut add = -1;
                    if let Some(&[u]) = uses.get(out.as_str()).map(|u| &u[..]) {
                        let a = &m.nodes[u];
                        let other = a.inputs.iter().find(|k| **k != out);
                        if n.op == "Conv" && a.op == "Add" && a.inputs.len() == 2 && run[u] && !skip[u] {
                            if let Some(r) = other.and_then(|k| p.t.get(k)) {
                                if r.shape.len() == 4 && r.shape[1] == w.shape[0] {
                                    add = r.loc;
                                    skip[u] = true;
                                    out = a.outputs[0].clone();
                                }
                            }
                        }
                    }
                    if n.op == "ConvTranspose" {
                        let co = w.shape[1];
                        if k != 2 || st != 2 || pad != 0 || g != 1 {
                            return Err(bad());
                        }
                        let y = p.alloc(&out, vec![1, co, h * 2, wd * 2]);
                        p.op(CONVT, &[ci, h, wd, co, h * 2, wd * 2, k, st, pad, g, act], &[x.loc, w.loc, b, y]);
                    } else {
                        let co = w.shape[0];
                        let (oh, ow) = ((h + 2 * pad - k) / st + 1, (wd + 2 * pad - k) / st + 1);
                        let kind = if g == 1 {
                            CONV
                        } else if g == ci && g == co && w.shape[1] == 1 {
                            DW
                        } else {
                            return Err(bad());
                        };
                        let y = p.alloc(&out, vec![1, co, oh, ow]);
                        p.op(kind, &[ci, h, wd, co, oh, ow, k, st, pad, g, act], &[x.loc, w.loc, b, y, add]);
                    }
                }
                "Sigmoid" => {
                    let x = p.get(&n.inputs[0])?;
                    let y = p.alloc(&n.outputs[0], x.shape.clone());
                    p.op(SIGMOID, &[x.n(), 1], &[x.loc, y]);
                }
                "Add" | "Mul" | "Sub" => {
                    let (mut a, mut b) = (p.get(&n.inputs[0])?, p.get(&n.inputs[1])?);
                    if a.n() < b.n() && n.op != "Sub" {
                        std::mem::swap(&mut a, &mut b);
                    }
                    if b.n() != 1 && b.n() != a.n() {
                        return Err(bad());
                    }
                    let code = match n.op.as_str() {
                        "Add" => 0,
                        "Mul" => 1,
                        _ => 2,
                    };
                    let y = p.alloc(&n.outputs[0], a.shape.clone());
                    p.op(BIN, &[a.n(), 1, b.n(), 1, code], &[a.loc, b.loc, y]);
                }
                "Reshape" => {
                    let x = p.get(&n.inputs[0])?;
                    let want = m.ints.get(&n.inputs[1]).ok_or_else(bad)?;
                    let mut shape: Vec<usize> = want.iter().enumerate().map(|(i, &v)| if v == 0 { x.shape[i] } else { v.max(1) as usize }).collect();
                    if let Some(j) = want.iter().position(|&v| v == -1) {
                        let rest: usize = shape.iter().enumerate().filter(|(i, _)| *i != j).map(|(_, v)| v).product();
                        shape[j] = x.n() / rest;
                    }
                    // 모든 텐서가 이어진 메모리라 모양만 바꿈
                    if out_at.contains_key(&n.outputs[0]) {
                        return Err(bad());
                    }
                    p.t.insert(n.outputs[0].clone(), T { shape, loc: x.loc });
                }
                "Split" => {
                    let x = p.get(&n.inputs[0])?;
                    let ax = axis(int(n, "axis", 0), x.shape.len());
                    let sizes: Vec<usize> = match n.inputs.get(1).and_then(|k| m.ints.get(k)) {
                        Some(v) => v.iter().map(|&v| v as usize).collect(),
                        None => {
                            let v = ints(n, "split");
                            if v.is_empty() { vec![x.shape[ax] / n.outputs.len(); n.outputs.len()] } else { v.iter().map(|&v| v as usize).collect() }
                        }
                    };
                    let d = x.dims4().ok_or_else(bad)?;
                    let ax4 = ax + 4 - x.shape.len();
                    let ss = strides(&d);
                    let mut start = 0;
                    for (o, &sz) in n.outputs.iter().zip(&sizes) {
                        let mut shape = x.shape.clone();
                        shape[ax] = sz;
                        // 앞 차원이 모두 1 이면 조각은 이어진 메모리: 자리만 옮김
                        if d[..ax4].iter().all(|&v| v == 1) && !out_at.contains_key(o) {
                            p.t.insert(o.clone(), T { shape, loc: x.loc + (start * ss[ax4]) as i64 });
                        } else {
                            let mut od = d;
                            od[ax4] = sz;
                            let y = p.alloc(o, shape);
                            p.copy(od, x.loc + (start * ss[ax4]) as i64, ss, y, strides(&od));
                        }
                        start += sz;
                    }
                }
                "Concat" => {
                    let xs: Vec<T> = n.inputs.iter().map(|k| p.get(k)).collect::<Result<_, _>>()?;
                    let rank = xs[0].shape.len();
                    let ax = axis(int(n, "axis", 0), rank);
                    let mut shape = xs[0].shape.clone();
                    shape[ax] = xs.iter().map(|t| t.shape[ax]).sum();
                    let y = p.alloc(&n.outputs[0], shape.clone());
                    let od = T { shape, loc: y }.dims4().ok_or_else(bad)?;
                    let ax4 = ax + 4 - rank;
                    let os = strides(&od);
                    let mut start = 0;
                    for t in &xs {
                        let d = t.dims4().ok_or_else(bad)?;
                        p.copy(d, t.loc, strides(&d), y + (start * os[ax4]) as i64, os);
                        start += d[ax4];
                    }
                }
                "Transpose" => {
                    let x = p.get(&n.inputs[0])?;
                    let perm: Vec<usize> = ints(n, "perm").iter().map(|&v| v as usize).collect();
                    let d = x.dims4().ok_or_else(bad)?;
                    let off = 4 - x.shape.len();
                    let ss = strides(&d);
                    let shape: Vec<usize> = perm.iter().map(|&k| x.shape[k]).collect();
                    let mut od = [1usize; 4];
                    let mut src = [0usize; 4];
                    for (j, &k) in perm.iter().enumerate() {
                        od[off + j] = d[off + k];
                        src[off + j] = ss[off + k];
                    }
                    let y = p.alloc(&n.outputs[0], shape);
                    p.copy(od, x.loc, src, y, strides(&od));
                }
                "MatMul" => {
                    let (a, b) = (p.get(&n.inputs[0])?, p.get(&n.inputs[1])?);
                    let (ra, rb) = (a.shape.len(), b.shape.len());
                    let (mm, kk, nn) = (a.shape[ra - 2], a.shape[ra - 1], b.shape[rb - 1]);
                    let bt: usize = a.shape[..ra - 2].iter().product();
                    if b.shape[rb - 2] != kk || b.shape[..rb - 2].iter().product::<usize>() != bt {
                        return Err(bad());
                    }
                    let mut shape = a.shape.clone();
                    shape[ra - 1] = nn;
                    let y = p.alloc(&n.outputs[0], shape);
                    p.op(MATMUL, &[bt, mm, kk, nn], &[a.loc, b.loc, y]);
                }
                "Softmax" => {
                    let x = p.get(&n.inputs[0])?;
                    if axis(int(n, "axis", -1), x.shape.len()) != x.shape.len() - 1 {
                        return Err(bad());
                    }
                    let cols = *x.shape.last().unwrap();
                    let y = p.alloc(&n.outputs[0], x.shape.clone());
                    p.op(SOFTMAX, &[x.n() / cols, cols], &[x.loc, y]);
                }
                "MaxPool" => {
                    let x = p.get(&n.inputs[0])?;
                    let k = ints(n, "kernel_shape")[0] as usize;
                    let pad = ints(n, "pads").first().copied().unwrap_or(0) as usize;
                    if ints(n, "strides").iter().any(|&v| v != 1) || 2 * pad + 1 != k {
                        return Err(bad());
                    }
                    let y = p.alloc(&n.outputs[0], x.shape.clone());
                    p.op(MAXPOOL, &[x.shape[1], x.shape[2], x.shape[3], k, pad], &[x.loc, y]);
                }
                "Resize" => {
                    let x = p.get(&n.inputs[0])?;
                    let sc = n.inputs.get(2).and_then(|k| m.inits.get(k)).map(|t| t.to_f32()).ok_or_else(bad)?;
                    let f = sc[2] as usize;
                    let mode = |k: &str| n.attr(k).map(|a| a.s.clone()).unwrap_or_default();
                    if sc.len() != 4 || sc[0] != 1.0 || sc[1] != 1.0 || sc[3] != sc[2] || f as f32 != sc[2] || mode("mode") != "nearest" || mode("coordinate_transformation_mode") != "asymmetric" {
                        return Err(bad());
                    }
                    let y = p.alloc(&n.outputs[0], vec![1, x.shape[1], x.shape[2] * f, x.shape[3] * f]);
                    p.op(RESIZE, &[x.shape[1], x.shape[2], x.shape[3], f], &[x.loc, y]);
                }
                _ => return Err(bad()),
            }
        }
        Ok(p)
    }

    /// 한 장: 사진 u8 NHWC(prep.src 크기) → 출력 버퍼(머리 9 개 + 원형, 자리는 `heads` · `proto`)
    pub fn run(&mut self, nhwc: &[u8]) -> Result<&[f32], String> {
        assert_eq!(nhwc.len(), self.prep.src.0 * self.prep.src.1 * 3);
        unsafe {
            std::ptr::copy_nonoverlapping(nhwc.as_ptr(), pam_seg_in(self.raw), nhwc.len());
            if pam_seg_run(self.raw) != 0 {
                return Err(format!("분할: CUDA {}", self.error()));
            }
            Ok(std::slice::from_raw_parts(pam_seg_out(self.raw), self.n_out))
        }
    }
}

impl Drop for Seg {
    fn drop(&mut self) {
        unsafe { pam_seg_destroy(self.raw) }
    }
}
