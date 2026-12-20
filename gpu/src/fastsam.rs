//! FastSAM-x(YOLOv8x-seg 구조, 클래스 1 개 = 이름 없는 물체)를 safetensors 가중치에서 바로 그래프로 짜 직접 짠 CUDA(seg.cu)로 돌린다.
//!
//! 가중치(`models/fastsam/FastSAM-x.safetensors`)는 Ultralytics 체크포인트의 state_dict 그대로(f32, 이름 `model.<층>.…`)다.
//! 층 구성은 YOLOv8-seg 설정 그대로 이 파일에 적고, 채널 · 블록 수 · DFL 칸 수는 가중치 모양에서 읽는다.
//! 합성곱 + BatchNorm(eps 는 파일 머리 `bn_eps`)은 읽을 때 합성곱 하나로 합치고, SiLU · 잔차 더하기는 seg.rs 가 합성곱에 합친다.
//! 돌리는 것은 머리 출력 9 개(단계마다 상자 DFL 4·reg 칸 · 점수 로짓 1 · 마스크 계수 32)와 원형(32 × 입력/4)까지다.
use crate::onnx::{Attr, Model, Node, Tensor};
use crate::seg::{Prep, Seg};
use std::collections::HashMap;

/// FastSAM 입력 긴 변(TrackGraph 설정 output_size 736)
pub const LONG: usize = 736;
/// 단계 보폭
pub const STRIDES: [usize; 3] = [8, 16, 32];

/// safetensors(F32 만): 이름 → (모양, 값) · 머리 metadata
pub fn read(path: &str) -> Result<(HashMap<String, (Vec<usize>, Vec<f32>)>, HashMap<String, String>), String> {
    let b = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let hl = u64::from_le_bytes(b.get(..8).ok_or("safetensors 머리 없음")?.try_into().unwrap()) as usize;
    let hdr: serde_json::Value = serde_json::from_slice(&b[8..8 + hl]).map_err(|e| format!("safetensors 머리: {e}"))?;
    let data = &b[8 + hl..];
    let (mut t, mut meta) = (HashMap::new(), HashMap::new());
    for (name, v) in hdr.as_object().ok_or("safetensors 머리 형식")? {
        if name == "__metadata__" {
            for (k, s) in v.as_object().into_iter().flatten() {
                meta.insert(k.clone(), s.as_str().unwrap_or_default().to_string());
            }
            continue;
        }
        if v["dtype"] != "F32" {
            return Err(format!("{name}: F32 만 읽음({})", v["dtype"]));
        }
        let shape: Vec<usize> = v["shape"].as_array().ok_or("shape")?.iter().map(|d| d.as_u64().unwrap_or(0) as usize).collect();
        let (s, e) = (v["data_offsets"][0].as_u64().unwrap_or(0) as usize, v["data_offsets"][1].as_u64().unwrap_or(0) as usize);
        t.insert(name.clone(), (shape, data[s..e].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()));
    }
    Ok((t, meta))
}

/// 그래프 짜개: ONNX 노드 꼴(seg.rs 가 연산 목록으로 푸는 말)로 노드를 쌓는다
struct G {
    w: HashMap<String, (Vec<usize>, Vec<f32>)>,
    eps: f32,
    m: Model<'static>,
    n: usize,
}

fn attr_i(name: &str, v: &[i64]) -> Attr {
    Attr { name: name.into(), ints: v.to_vec(), ..Default::default() }
}

impl G {
    fn name(&mut self, p: &str) -> String {
        self.n += 1;
        format!("{p}#{}", self.n)
    }
    fn node(&mut self, op: &str, inputs: &[&str], attrs: Vec<Attr>) -> String {
        let out = self.name(op);
        self.m.nodes.push(Node { name: out.clone(), op: op.into(), inputs: inputs.iter().map(|s| s.to_string()).collect(), outputs: vec![out.clone()], attrs });
        out
    }
    fn init(&mut self, name: &str, dims: &[usize], v: Vec<f32>) -> String {
        self.m.inits.insert(name.into(), Tensor { dims: dims.iter().map(|&d| d as i64).collect(), raw: &[], floats: v });
        name.into()
    }
    fn take(&mut self, k: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        self.w.remove(k).ok_or_else(|| format!("FastSAM: 가중치 {k} 없음"))
    }
    /// 합성곱 노드(가중치 [co, ci, k, k], 같은 크기 채움). act 면 Sigmoid · Mul(SiLU)
    fn conv_raw(&mut self, x: &str, pre: &str, w: (Vec<usize>, Vec<f32>), b: Vec<f32>, s: usize, act: bool) -> String {
        let (co, k) = (w.0[0], w.0[2]);
        let wn = self.init(&format!("{pre}.w"), &w.0, w.1);
        let bn = self.init(&format!("{pre}.b"), &[co], b);
        let p = (k / 2) as i64;
        let y = self.node("Conv", &[x, &wn, &bn], vec![attr_i("strides", &[s as i64, s as i64]), attr_i("pads", &[p, p, p, p])]);
        if !act {
            return y;
        }
        let sg = self.node("Sigmoid", &[&y], vec![]);
        self.node("Mul", &[&y, &sg], vec![])
    }
    /// Ultralytics Conv = 합성곱(치우침 없음) + BatchNorm + SiLU → 합친 합성곱 하나
    fn conv(&mut self, x: &str, pre: &str, s: usize) -> Result<String, String> {
        let (shape, mut w) = self.take(&format!("{pre}.conv.weight"))?;
        let g = self.take(&format!("{pre}.bn.weight"))?.1;
        let be = self.take(&format!("{pre}.bn.bias"))?.1;
        let mu = self.take(&format!("{pre}.bn.running_mean"))?.1;
        let var = self.take(&format!("{pre}.bn.running_var"))?.1;
        let per = w.len() / shape[0];
        let mut b = vec![0f32; shape[0]];
        for o in 0..shape[0] {
            let sc = g[o] / (var[o] + self.eps).sqrt();
            w[o * per..(o + 1) * per].iter_mut().for_each(|v| *v *= sc);
            b[o] = be[o] - mu[o] * sc;
        }
        Ok(self.conv_raw(x, pre, (shape, w), b, s, true))
    }
    /// 치우침 있는 맨 합성곱(nn.Conv2d)
    fn conv2d(&mut self, x: &str, pre: &str) -> Result<String, String> {
        let w = self.take(&format!("{pre}.weight"))?;
        let b = self.take(&format!("{pre}.bias"))?.1;
        Ok(self.conv_raw(x, pre, w, b, 1, false))
    }
    fn concat(&mut self, xs: &[&str]) -> String {
        self.node("Concat", xs, vec![Attr { name: "axis".into(), i: 1, ..Default::default() }])
    }
    /// C2f: cv1 → 반으로 나눔 → 병목 n 개(앞 결과에 차례로) → 모두 이어 cv2. shortcut 이면 병목마다 잔차 더하기
    fn c2f(&mut self, x: &str, pre: &str, shortcut: bool) -> Result<String, String> {
        let c = self.w.get(&format!("{pre}.cv1.conv.weight")).ok_or_else(|| format!("FastSAM: {pre}.cv1"))?.0[0] / 2;
        let y = self.conv(x, &format!("{pre}.cv1"), 1)?;
        let (a, b) = (self.name("split"), self.name("split"));
        self.m.ints.insert(format!("{pre}.split"), vec![c as i64, c as i64]);
        self.m.nodes.push(Node {
            name: a.clone(),
            op: "Split".into(),
            inputs: vec![y, format!("{pre}.split")],
            outputs: vec![a.clone(), b.clone()],
            attrs: vec![Attr { name: "axis".into(), i: 1, ..Default::default() }],
        });
        let mut parts = vec![a, b.clone()];
        let mut last = b;
        let n = (0..).take_while(|i| self.w.contains_key(&format!("{pre}.m.{i}.cv1.conv.weight"))).count();
        for i in 0..n {
            let h = self.conv(&last, &format!("{pre}.m.{i}.cv1"), 1)?;
            let h = self.conv(&h, &format!("{pre}.m.{i}.cv2"), 1)?;
            last = if shortcut { self.node("Add", &[&last, &h], vec![]) } else { h };
            parts.push(last.clone());
        }
        let refs: Vec<&str> = parts.iter().map(String::as_str).collect();
        let cat = self.concat(&refs);
        self.conv(&cat, &format!("{pre}.cv2"), 1)
    }
    /// SPPF: cv1 → 최대 풀링(5, 보폭 1) 세 번 → 넷 이어 cv2
    fn sppf(&mut self, x: &str, pre: &str) -> Result<String, String> {
        let y = self.conv(x, &format!("{pre}.cv1"), 1)?;
        let pool = |g: &mut G, x: &str| g.node("MaxPool", &[x], vec![attr_i("kernel_shape", &[5, 5]), attr_i("strides", &[1, 1]), attr_i("pads", &[2, 2, 2, 2])]);
        let p1 = pool(self, &y);
        let p2 = pool(self, &p1);
        let p3 = pool(self, &p2);
        let cat = self.concat(&[&y, &p1, &p2, &p3]);
        self.conv(&cat, &format!("{pre}.cv2"), 1)
    }
    /// 가까운 화소 2 배 키우기
    fn up(&mut self, x: &str) -> String {
        if !self.m.inits.contains_key("up2") {
            self.init("up2", &[4], vec![1.0, 1.0, 2.0, 2.0]);
        }
        let s = |k: &str, v: &str| Attr { name: k.into(), s: v.into(), ..Default::default() };
        self.node("Resize", &[x, "", "up2"], vec![s("mode", "nearest"), s("coordinate_transformation_mode", "asymmetric")])
    }
}

/// FastSAM 모델 하나: 사진 크기(w × h)마다 입력 판(긴 변 736, 짧은 변 보폭 32 배수)이 정해진다
pub fn open(path: &str, w: usize, h: usize) -> Result<Seg, String> {
    let (wts, meta) = read(path)?;
    let eps: f32 = meta.get("bn_eps").and_then(|s| s.parse().ok()).ok_or("FastSAM: 머리 bn_eps 없음")?;
    let mut g = G { w: wts, eps, m: Model { nodes: vec![], inits: HashMap::new(), ints: HashMap::new(), outputs: vec![] }, n: 0 };
    let x = "images".to_string();
    // 등뼈(YOLOv8 설정 층 0–9)
    let l0 = g.conv(&x, "model.0", 2)?;
    let l1 = g.conv(&l0, "model.1", 2)?;
    let l2 = g.c2f(&l1, "model.2", true)?;
    let l3 = g.conv(&l2, "model.3", 2)?;
    let l4 = g.c2f(&l3, "model.4", true)?;
    let l5 = g.conv(&l4, "model.5", 2)?;
    let l6 = g.c2f(&l5, "model.6", true)?;
    let l7 = g.conv(&l6, "model.7", 2)?;
    let l8 = g.c2f(&l7, "model.8", true)?;
    let l9 = g.sppf(&l8, "model.9")?;
    // 목(층 10–21)
    let u10 = g.up(&l9);
    let c11 = g.concat(&[&u10, &l6]);
    let l12 = g.c2f(&c11, "model.12", false)?;
    let u13 = g.up(&l12);
    let c14 = g.concat(&[&u13, &l4]);
    let p3 = g.c2f(&c14, "model.15", false)?;
    let l16 = g.conv(&p3, "model.16", 2)?;
    let c17 = g.concat(&[&l16, &l12]);
    let p4 = g.c2f(&c17, "model.18", false)?;
    let l19 = g.conv(&p4, "model.19", 2)?;
    let c20 = g.concat(&[&l19, &l9]);
    let p5 = g.c2f(&c20, "model.21", false)?;
    // 머리(층 22): 단계마다 상자(cv2) · 점수(cv3) · 계수(cv4), 원형은 P3 에서
    let mut heads = vec![];
    let mut role = HashMap::new();
    for (l, p) in [&p3, &p4, &p5].into_iter().enumerate() {
        for (k, cv) in ["cv2", "cv3", "cv4"].into_iter().enumerate() {
            let pre = format!("model.22.{cv}.{l}");
            let a = g.conv(p, &format!("{pre}.0"), 1)?;
            let b = g.conv(&a, &format!("{pre}.1"), 1)?;
            let o = g.conv2d(&b, &format!("{pre}.2"))?;
            role.insert(o.clone(), (l, k));
            heads.push(o);
        }
    }
    let q = g.conv(&p3, "model.22.proto.cv1", 1)?;
    let uw = g.take("model.22.proto.upsample.weight")?;
    let ub = g.take("model.22.proto.upsample.bias")?;
    let uwn = g.init("model.22.proto.upsample.w", &uw.0, uw.1);
    let ubn = g.init("model.22.proto.upsample.b", &ub.0, ub.1);
    let q = g.node("ConvTranspose", &[&q, &uwn, &ubn], vec![attr_i("strides", &[2, 2])]);
    let q = g.conv(&q, "model.22.proto.cv2", 1)?;
    let proto = g.conv(&q, "model.22.proto.cv3", 1)?;
    g.m.outputs = heads.iter().cloned().chain([proto.clone()]).collect();
    let prep = Prep::letterbox(w, h, LONG, STRIDES[2]);
    Seg::from_graph(&g.m, &heads, &proto, prep, &|n, _, _| role[n])
}

/// TrackGraph 설정: 점수 문턱(이보다 커야 남음) · 상자 NMS IoU(이보다 크면 뺌) · 한 장 최대 수
pub const CONF: f32 = 0.55;
pub const IOU: f32 = 0.85;
pub const MAX_DET: usize = 300;

/// 마스크 하나(원본 사진 좌표). mask 는 [x0,x1)×[y0,y1) 안만, 행 우선
#[derive(Clone, Debug)]
pub struct Inst {
    pub score: f32,
    /// 모델 상자 xyxy(원본 사진 좌표, 사진 안으로 자름)
    pub bbox: [f32; 4],
    pub x0: i32,
    pub y0: i32,
    pub x1: i32,
    pub y1: i32,
    pub mask: Vec<bool>,
}

/// 머리 출력 버퍼 안 자리와 모양(seg::Seg 에서 그대로)
#[derive(Clone, Copy, Debug, Default)]
pub struct Heads {
    pub heads: [[usize; 3]; 3],
    pub reg: usize,
    pub pc: usize,
    pub ph: usize,
    pub pw: usize,
    pub proto: usize,
    /// 모델 입력 판 너비 · 높이
    pub in_w: usize,
    pub in_h: usize,
}

impl Heads {
    pub fn of(s: &Seg) -> Heads {
        Heads { heads: s.heads, reg: s.reg, pc: s.pc, ph: s.ph, pw: s.pw, proto: s.proto.0, in_w: s.prep.dst.0, in_h: s.prep.dst.1 }
    }
}

/// 파이썬 round(짝수 반올림)
fn py_round(v: f64) -> f64 {
    v.round_ties_even()
}

/// 머리 출력 → 마스크(Ultralytics SegmentationPredictor, retina_masks): 점수 > conf → DFL 상자 → NMS(IoU > iou 뺌) → 원본 좌표 →
/// 마스크 = 계수 · 원형을 원본 크기로 쌍선형(align_corners 거짓) 키운 값 > 0, 상자 밖은 0
pub fn post(buf: &[f32], hd: &Heads, w: usize, h: usize, conf: f32, iou: f32) -> Vec<Inst> {
    let (reg, pc) = (hd.reg, hd.pc);
    let thr = (conf / (1.0 - conf)).ln();
    // 후보: (점수, 상자 xyxy 입력 좌표, 단계, 칸)
    let mut cand: Vec<(f32, [f32; 4], usize, usize)> = vec![];
    for (l, &st) in STRIDES.iter().enumerate() {
        let (gw, gh) = (hd.in_w / st, hd.in_h / st);
        let na = gw * gh;
        let hl = &hd.heads[l];
        let mut p = vec![0f32; reg];
        for a in 0..na {
            let v = buf[hl[1] + a];
            if v <= thr {
                continue;
            }
            let sc = 1.0 / (1.0 + (-v).exp());
            if sc <= conf {
                continue;
            }
            // DFL: 변마다 칸 분포의 기댓값
            let mut d = [0f32; 4];
            for (j, dj) in d.iter_mut().enumerate() {
                let base = hl[0] + j * reg * na + a;
                let mx = (0..reg).map(|b| buf[base + b * na]).fold(f32::MIN, f32::max);
                let mut sum = 0.0;
                for (b, pb) in p.iter_mut().enumerate() {
                    *pb = (buf[base + b * na] - mx).exp();
                    sum += *pb;
                }
                *dj = p.iter().enumerate().map(|(b, &pb)| pb / sum * b as f32).sum();
            }
            let (ax, ay) = ((a % gw) as f32 + 0.5, (a / gw) as f32 + 0.5);
            let (x1, y1, x2, y2) = (ax - d[0], ay - d[1], ax + d[2], ay + d[3]);
            let s = st as f32;
            let (cx, cy, bw, bh) = ((x1 + x2) / 2.0 * s, (y1 + y2) / 2.0 * s, (x2 - x1) * s, (y2 - y1) * s);
            cand.push((sc, [cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0], l, a));
        }
    }
    // NMS(torchvision: 점수 큰 순, IoU 가 문턱보다 크면 뺌)
    cand.sort_by(|a, b| b.0.total_cmp(&a.0));
    let area = |b: &[f32; 4]| (b[2] - b[0]) * (b[3] - b[1]);
    let mut keep: Vec<usize> = vec![];
    let mut gone = vec![false; cand.len()];
    for i in 0..cand.len() {
        if gone[i] {
            continue;
        }
        keep.push(i);
        if keep.len() == MAX_DET {
            break;
        }
        let a = &cand[i].1;
        for j in i + 1..cand.len() {
            if gone[j] {
                continue;
            }
            let b = &cand[j].1;
            let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
            let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
            let inter = iw * ih;
            if inter / (area(a) + area(b) - inter) > iou {
                gone[j] = true;
            }
        }
    }
    // 입력 좌표 → 원본 좌표(scale_boxes)
    let gain = (hd.in_h as f64 / h as f64).min(hd.in_w as f64 / w as f64);
    let padx = py_round((hd.in_w as f64 - w as f64 * gain) / 2.0 - 0.1) as f32;
    let pady = py_round((hd.in_h as f64 - h as f64 * gain) / 2.0 - 0.1) as f32;
    // 원형 → 원본(scale_masks): 레터박스 여백을 정수로 잘라 내고 원본 크기로 쌍선형
    let (ph, pw) = (hd.ph, hd.pw);
    let mg = (ph as f64 / h as f64).min(pw as f64 / w as f64);
    let (mpx, mpy) = ((pw as f64 - w as f64 * mg) / 2.0, (ph as f64 - h as f64 * mg) / 2.0);
    let (top, left) = (mpy as usize, mpx as usize);
    let (rh, rw) = ((ph as f64 - mpy) as usize - top, (pw as f64 - mpx) as usize - left);
    // 화소 → (앞 칸, 뒤 칸, 가중): PyTorch 쌍선형(align_corners 거짓, 음수는 0 으로)
    let src = |d: usize, n_in: usize, n_out: usize| -> (usize, usize, f32) {
        let s = ((n_in as f32 / n_out as f32) * (d as f32 + 0.5) - 0.5).max(0.0);
        let i0 = (s as usize).min(n_in - 1);
        (i0, if i0 < n_in - 1 { i0 + 1 } else { i0 }, s - i0 as f32)
    };
    let proto = &buf[hd.proto..hd.proto + pc * ph * pw];
    let mut out = vec![];
    let mut grid: Vec<f32> = vec![];
    for &i in &keep {
        let (sc, b, l, a) = cand[i];
        let mut bb = [(b[0] - padx) / gain as f32, (b[1] - pady) / gain as f32, (b[2] - padx) / gain as f32, (b[3] - pady) / gain as f32];
        bb[0] = bb[0].clamp(0.0, w as f32);
        bb[2] = bb[2].clamp(0.0, w as f32);
        bb[1] = bb[1].clamp(0.0, h as f32);
        bb[3] = bb[3].clamp(0.0, h as f32);
        // 상자 안 화소: x ≥ x1 이고 x < x2
        let (x0, y0) = (bb[0].ceil() as usize, bb[1].ceil() as usize);
        let (x1, y1) = ((bb[2].ceil() as usize).min(w), (bb[3].ceil() as usize).min(h));
        if x1 <= x0 || y1 <= y0 {
            continue;
        }
        let na = (hd.in_w / STRIDES[l]) * (hd.in_h / STRIDES[l]);
        let coef: Vec<f32> = (0..pc).map(|k| buf[hd.heads[l][2] + k * na + a]).collect();
        // 상자가 덮는 원형 칸에서만 계수 · 원형
        let ys: Vec<(usize, usize, f32)> = (y0..y1).map(|y| src(y, rh, h)).collect();
        let xs: Vec<(usize, usize, f32)> = (x0..x1).map(|x| src(x, rw, w)).collect();
        let (gy0, gy1, gx0, gx1) = (ys[0].0, ys[ys.len() - 1].1, xs[0].0, xs[xs.len() - 1].1);
        let gw = gx1 - gx0 + 1;
        grid.clear();
        grid.resize((gy1 - gy0 + 1) * gw, 0.0);
        for gy in gy0..=gy1 {
            for gx in gx0..=gx1 {
                let o = (top + gy) * pw + left + gx;
                let mut v = 0f32;
                for (k, &c) in coef.iter().enumerate() {
                    v += c * proto[k * ph * pw + o];
                }
                grid[(gy - gy0) * gw + gx - gx0] = v;
            }
        }
        let g = |y: usize, x: usize| grid[(y - gy0) * gw + x - gx0];
        let mut mask = Vec::with_capacity(ys.len() * xs.len());
        for &(ya, yb, ly) in &ys {
            for &(xa, xb, lx) in &xs {
                let top_ = g(ya, xa) * (1.0 - lx) + g(ya, xb) * lx;
                let bot = g(yb, xa) * (1.0 - lx) + g(yb, xb) * lx;
                mask.push(top_ * (1.0 - ly) + bot * ly > 0.0);
            }
        }
        out.push(Inst { score: sc, bbox: bb, x0: x0 as i32, y0: y0 as i32, x1: x1 as i32, y1: y1 as i32, mask });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letterbox_like_ultralytics() {
        // 640×480 → 긴 변 736: 736×552 를 보폭 32 배수 576 판 가운데(위아래 12)
        let p = Prep::letterbox(640, 480, LONG, 32);
        assert_eq!((p.dst, p.new, p.pad), ((736, 576), (736, 552), (0, 12)));
        let p = Prep::letterbox(480, 640, LONG, 32);
        assert_eq!((p.dst, p.new, p.pad), ((576, 736), (552, 736), (12, 0)));
    }

    /// 머리 출력 한 벌을 손으로 만든다: 단계 0 의 칸 하나만 점수가 높고 상자는 (gx±2, gy±1) 칸, 원형은 오른쪽 반만 양수
    fn one(reg: usize, gx: usize, gy: usize, score_logit: f32) -> (Vec<f32>, Heads) {
        let (in_w, in_h, pc) = (64usize, 64usize, 2usize);
        let (ph, pw) = (in_h / 4, in_w / 4);
        let mut off = 0;
        let mut heads = [[0; 3]; 3];
        for (l, st) in STRIDES.iter().enumerate() {
            let na = (in_w / st) * (in_h / st);
            for (k, c) in [4 * reg, 1, pc].into_iter().enumerate() {
                heads[l][k] = off;
                off += c * na;
            }
        }
        let proto = off;
        let mut buf = vec![-20f32; proto + pc * ph * pw];
        let na0 = (in_w / 8) * (in_h / 8);
        let a = gy * (in_w / 8) + gx;
        buf[heads[0][1] + a] = score_logit;
        // DFL: 변마다 칸 하나에 몰림(왼 2, 위 1, 오른 2, 아래 1 칸)
        for (j, d) in [2usize, 1, 2, 1].into_iter().enumerate() {
            for b in 0..reg {
                buf[heads[0][0] + (j * reg + b) * na0 + a] = if b == d { 30.0 } else { -30.0 };
            }
        }
        buf[heads[0][2] + a] = 1.0; // 계수 = [1, 0]
        buf[heads[0][2] + na0 + a] = 0.0;
        for y in 0..ph {
            for x in 0..pw {
                buf[proto + y * pw + x] = if x >= pw / 2 { 1.0 } else { -1.0 };
            }
        }
        (buf, Heads { heads, reg, pc, ph, pw, proto, in_w, in_h })
    }

    #[test]
    fn post_box_mask_and_threshold() {
        let (buf, hd) = one(16, 4, 4, 3.0);
        // 원본 = 입력과 같은 64×64(레터박스 없음)
        let v = post(&buf, &hd, 64, 64, CONF, IOU);
        assert_eq!(v.len(), 1);
        let i = &v[0];
        // 칸 가운데 (4.5, 4.5) × 8 = 36 에서 왼 16 · 위 8 · 오른 16 · 아래 8
        assert!((i.bbox[0] - 20.0).abs() < 1e-3 && (i.bbox[1] - 28.0).abs() < 1e-3 && (i.bbox[2] - 52.0).abs() < 1e-3 && (i.bbox[3] - 44.0).abs() < 1e-3, "{:?}", i.bbox);
        assert_eq!((i.x0, i.y0, i.x1, i.y1), (20, 28, 52, 44));
        // 마스크 = 상자 안에서 오른쪽 반(x ≥ 32 근처)만
        let bw = (i.x1 - i.x0) as usize;
        let on: Vec<usize> = (0..bw).filter(|&x| i.mask[x]).map(|x| x + i.x0 as usize).collect();
        assert!(on.first().is_some_and(|&x| (31..=33).contains(&x)) && on.last() == Some(&51), "{on:?}");
        // 점수가 문턱 아래면 없음
        let (buf, hd) = one(16, 4, 4, 0.1);
        assert!(post(&buf, &hd, 64, 64, CONF, IOU).is_empty());
    }
}
