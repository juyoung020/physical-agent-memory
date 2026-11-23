//! ObjectSAM(v21L, YOLOv8s-seg 1 클래스 `object`, 벽·천장·바닥·하늘 뺀 통째 물체) 분할.
//! 입력 `images` f32 [1,3,640,640](레터박스 회색 114, RGB/255), 출력 `output0` [1, 4+1+32, 8400](cx cy w h · 점수 · 마스크 계수),
//! `output1` [1,32,160,160](원형). 점수 문턱 → 클래스 없는 NMS → 계수·원형 → 상자 안 마스크.

use std::path::Path;

pub const S: usize = 640;

/// 물체 하나: 화면 상자(x0,y0 포함 · x1,y1 제외), 점수, 상자 안 마스크(행 우선, 1 = 물체)
#[derive(Clone, Debug)]
pub struct Det {
    pub x0: usize,
    pub y0: usize,
    pub x1: usize,
    pub y1: usize,
    pub score: f32,
    pub mask: Vec<u8>,
    pub area: usize,
}
impl Det {
    pub fn w(&self) -> usize {
        self.x1 - self.x0
    }
    pub fn h(&self) -> usize {
        self.y1 - self.y0
    }
    pub fn at(&self, x: usize, y: usize) -> bool {
        x >= self.x0 && x < self.x1 && y >= self.y0 && y < self.y1 && self.mask[(y - self.y0) * self.w() + (x - self.x0)] != 0
    }
}

pub struct Seg {
    sess: ort::session::Session,
    inp: Vec<f32>,
    pub conf: f32,
    pub iou: f32,
}

#[derive(Clone, Copy)]
struct Lb {
    s: f32,
    px: f32,
    py: f32,
}

impl Seg {
    pub fn new(path: &Path, threads: usize, conf: f32) -> Result<Seg, String> {
        Ok(Seg { sess: crate::session(path, threads)?, inp: vec![0.0; 3 * S * S], conf, iou: 0.5 })
    }

    /// 레터박스 + NCHW/255 (쌍선형)
    fn pre(&mut self, rgb: &[u8], w: usize, h: usize) -> Lb {
        let s = (S as f32 / w as f32).min(S as f32 / h as f32);
        let (nw, nh) = ((w as f32 * s).round() as usize, (h as f32 * s).round() as usize);
        let (px, py) = ((S - nw) / 2, (S - nh) / 2);
        let g = 114.0 / 255.0;
        self.inp.iter_mut().for_each(|v| *v = g);
        let n = S * S;
        for y in 0..nh {
            let fy = ((y as f32 + 0.5) / s - 0.5).clamp(0.0, (h - 1) as f32);
            let (y0, dy) = (fy as usize, fy - fy.floor());
            let y1 = (y0 + 1).min(h - 1);
            for x in 0..nw {
                let fx = ((x as f32 + 0.5) / s - 0.5).clamp(0.0, (w - 1) as f32);
                let (x0, dx) = (fx as usize, fx - fx.floor());
                let x1 = (x0 + 1).min(w - 1);
                let o = (y + py) * S + x + px;
                for c in 0..3 {
                    let p = |xx: usize, yy: usize| rgb[(yy * w + xx) * 3 + c] as f32;
                    let v = (p(x0, y0) * (1.0 - dx) + p(x1, y0) * dx) * (1.0 - dy) + (p(x0, y1) * (1.0 - dx) + p(x1, y1) * dx) * dy;
                    self.inp[c * n + o] = v / 255.0;
                }
            }
        }
        Lb { s, px: px as f32, py: py as f32 }
    }

    pub fn run(&mut self, rgb: &[u8], w: usize, h: usize) -> Result<Vec<Det>, String> {
        let lb = self.pre(rgb, w, h);
        let t = ort::value::TensorRef::from_array_view(([1usize, 3, S, S], &self.inp[..])).map_err(|e| e.to_string())?;
        let out = self.sess.run(ort::inputs![t]).map_err(|e| e.to_string())?;
        let (ds, det) = out[0].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        let (ps, proto) = out[1].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        let (c, a) = (ds[1] as usize, ds[2] as usize);
        let (pc, ph, pw) = (ps[1] as usize, ps[2] as usize, ps[3] as usize);
        let nm = c - 5;
        assert_eq!(nm, pc, "ObjectSAM 출력 모양");
        // 후보: 점수 문턱
        let mut cand: Vec<(f32, [f32; 4], usize)> = (0..a)
            .filter_map(|i| {
                let sc = det[4 * a + i];
                (sc >= self.conf).then(|| {
                    let (cx, cy, bw, bh) = (det[i], det[a + i], det[2 * a + i], det[3 * a + i]);
                    (sc, [cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0], i)
                })
            })
            .collect();
        cand.sort_by(|x, y| y.0.total_cmp(&x.0));
        // 클래스 없는 NMS
        let mut keep: Vec<(f32, [f32; 4], usize)> = Vec::new();
        for c in cand {
            if keep.len() >= 100 {
                break;
            }
            if keep.iter().all(|k| iou(&k.1, &c.1) < self.iou) {
                keep.push(c);
            }
        }
        let mut out_d = Vec::with_capacity(keep.len());
        let mut pm = vec![0f32; ph * pw];
        for (sc, b, i) in keep {
            // 원래 화면 상자
            let to_img = |x: f32, p: f32, lim: usize| (((x - p) / lb.s).max(0.0) as usize).min(lim);
            let (x0, y0, x1, y1) = (to_img(b[0], lb.px, w), to_img(b[1], lb.py, h), to_img(b[2], lb.px, w), to_img(b[3], lb.py, h));
            if x1 <= x0 + 2 || y1 <= y0 + 2 {
                continue;
            }
            // 원형 마스크(160×160, 레터박스 640 의 1/4) = σ(계수 · 원형) — 상자 근처만 계산
            let r = S as f32 / pw as f32;
            let (bx0, by0) = (((b[0] / r).floor().max(0.0)) as usize, ((b[1] / r).floor().max(0.0)) as usize);
            let (bx1, by1) = (((b[2] / r).ceil() as usize + 1).min(pw), ((b[3] / r).ceil() as usize + 1).min(ph));
            for yy in by0..by1 {
                for xx in bx0..bx1 {
                    let mut v = 0.0;
                    for k in 0..pc {
                        v += det[(5 + k) * a + i] * proto[k * ph * pw + yy * pw + xx];
                    }
                    pm[yy * pw + xx] = v;
                }
            }
            let (mw, mh) = (x1 - x0, y1 - y0);
            let mut mask = vec![0u8; mw * mh];
            let mut area = 0;
            for y in y0..y1 {
                // 화면 → 레터박스 → 원형
                let ly = y as f32 * lb.s + lb.py + 0.5 * lb.s;
                let fy = (ly / r - 0.5).clamp(0.0, (ph - 1) as f32);
                let (py0, dy) = (fy as usize, fy.fract());
                let py1 = (py0 + 1).min(ph - 1);
                for x in x0..x1 {
                    let lx = x as f32 * lb.s + lb.px + 0.5 * lb.s;
                    if lx < b[0] || lx > b[2] || ly < b[1] || ly > b[3] {
                        continue;
                    }
                    let fx = (lx / r - 0.5).clamp(0.0, (pw - 1) as f32);
                    let (px0, dx) = (fx as usize, fx.fract());
                    let px1 = (px0 + 1).min(pw - 1);
                    let v = (pm[py0 * pw + px0] * (1.0 - dx) + pm[py0 * pw + px1] * dx) * (1.0 - dy)
                        + (pm[py1 * pw + px0] * (1.0 - dx) + pm[py1 * pw + px1] * dx) * dy;
                    if v > 0.0 {
                        mask[(y - y0) * mw + (x - x0)] = 1;
                        area += 1;
                    }
                }
            }
            if area >= 30 {
                out_d.push(Det { x0, y0, x1, y1, score: sc, mask, area });
            }
        }
        Ok(out_d)
    }
}

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let i = iw * ih;
    let u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i;
    if u > 0.0 { i / u } else { 0.0 }
}
