//! 물체 사진 → SigLIP2 사진 벡터(768, 길이 1). 입력 `pixel_values` [N,3,256,256] 값 −1..1, 출력 `pooler_output`.
//! 한 장면의 물체 사진을 한 번에(배치) 계산한다.

use crate::{DIM, normalize};
use std::path::Path;

pub const SIZE: usize = 256;

pub struct Embed {
    sess: ort::session::Session,
    buf: Vec<f32>,
}

/// 사진 한 장(RGB w×h)의 사각 영역 → 256×256 쌍선형, (x/127.5 − 1), CHW 를 out 에 덧붙임
pub fn preprocess_crop(rgb: &[u8], w: usize, h: usize, r: [usize; 4], out: &mut Vec<f32>) {
    let (x0, y0, x1, y1) = (r[0], r[1], r[2].max(r[0] + 1), r[3].max(r[1] + 1));
    let (cw, ch) = ((x1 - x0) as f32, (y1 - y0) as f32);
    let base = out.len();
    out.resize(base + 3 * SIZE * SIZE, 0.0);
    for y in 0..SIZE {
        let fy = (y0 as f32 + (y as f32 + 0.5) * ch / SIZE as f32 - 0.5).clamp(0.0, (h - 1) as f32);
        let (ya, dy) = (fy as usize, fy.fract());
        let yb = (ya + 1).min(h - 1);
        for x in 0..SIZE {
            let fx = (x0 as f32 + (x as f32 + 0.5) * cw / SIZE as f32 - 0.5).clamp(0.0, (w - 1) as f32);
            let (xa, dx) = (fx as usize, fx.fract());
            let xb = (xa + 1).min(w - 1);
            for c in 0..3 {
                let p = |xx: usize, yy: usize| rgb[(yy * w + xx) * 3 + c] as f32;
                let v = (p(xa, ya) * (1.0 - dx) + p(xb, ya) * dx) * (1.0 - dy) + (p(xa, yb) * (1.0 - dx) + p(xb, yb) * dx) * dy;
                out[base + c * SIZE * SIZE + y * SIZE + x] = v / 127.5 - 1.0;
            }
        }
    }
}

/// 상자를 둘레 pad 비율만큼 넓히고 정사각에 가깝게(긴 변 기준), 화면 안으로 자름
pub fn crop_box(b: [usize; 4], w: usize, h: usize, pad: f32) -> [usize; 4] {
    let (cx, cy) = ((b[0] + b[2]) as f32 / 2.0, (b[1] + b[3]) as f32 / 2.0);
    let side = ((b[2] - b[0]).max(b[3] - b[1]) as f32 * (1.0 + 2.0 * pad)).max(24.0);
    let x0 = (cx - side / 2.0).max(0.0) as usize;
    let y0 = (cy - side / 2.0).max(0.0) as usize;
    let x1 = ((cx + side / 2.0) as usize).min(w);
    let y1 = ((cy + side / 2.0) as usize).min(h);
    [x0, y0, x1, y1]
}

impl Embed {
    pub fn new(path: &Path, threads: usize) -> Result<Embed, String> {
        Ok(Embed { sess: crate::session(path, threads)?, buf: Vec::new() })
    }
    /// 따로 만든 사진 여럿(RGB, w, h) → 벡터 여럿(길이 1)
    pub fn run_images(&mut self, ims: &[(Vec<u8>, usize, usize)]) -> Result<Vec<Vec<f32>>, String> {
        let mut res = Vec::with_capacity(ims.len());
        for chunk in ims.chunks(8) {
            self.buf.clear();
            for (im, w, h) in chunk {
                preprocess_crop(im, *w, *h, [0, 0, *w, *h], &mut self.buf);
            }
            let t = ort::value::TensorRef::from_array_view(([chunk.len(), 3, SIZE, SIZE], &self.buf[..])).map_err(|e| e.to_string())?;
            let out = self.sess.run(ort::inputs![t]).map_err(|e| e.to_string())?;
            let (_, v) = out["pooler_output"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
            for k in 0..chunk.len() {
                let mut e = v[k * DIM..(k + 1) * DIM].to_vec();
                normalize(&mut e);
                res.push(e);
            }
        }
        Ok(res)
    }

    /// 사진 한 장 안의 영역 여럿 → 벡터 여럿(길이 1)
    pub fn run(&mut self, rgb: &[u8], w: usize, h: usize, boxes: &[[usize; 4]]) -> Result<Vec<Vec<f32>>, String> {
        if boxes.is_empty() {
            return Ok(vec![]);
        }
        let mut res = Vec::with_capacity(boxes.len());
        // 배치 8 장씩(GPU 메모리 · 지연을 작게)
        for chunk in boxes.chunks(8) {
            self.buf.clear();
            for b in chunk {
                preprocess_crop(rgb, w, h, *b, &mut self.buf);
            }
            let t = ort::value::TensorRef::from_array_view(([chunk.len(), 3, SIZE, SIZE], &self.buf[..])).map_err(|e| e.to_string())?;
            let out = self.sess.run(ort::inputs![t]).map_err(|e| e.to_string())?;
            let (_, v) = out["pooler_output"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
            for k in 0..chunk.len() {
                let mut e = v[k * DIM..(k + 1) * DIM].to_vec();
                normalize(&mut e);
                res.push(e);
            }
        }
        Ok(res)
    }
}
