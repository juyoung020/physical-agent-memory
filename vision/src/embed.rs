//! 물체 사진 → PE-Core 사진 벡터(1024, 길이 1). pam-infer(직접 CUDA) 의 "pe-core" 모델, 글 인코더와 같은 모델 하나를 나눠 씀.

use crate::pe;
use std::path::Path;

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

pub struct Embed {
    m: std::sync::Arc<std::sync::Mutex<pam_infer::Model>>,
}

impl Embed {
    /// dir = PE-Core 폴더(open_clip_model.safetensors · tokenizer.json)
    pub fn new(dir: &Path) -> Result<Embed, String> {
        Ok(Embed { m: pe::model(dir)? })
    }
    /// 따로 만든 사진 여럿(RGB, w, h) → 벡터 여럿(길이 1)
    pub fn run_images(&mut self, ims: &[(Vec<u8>, usize, usize)]) -> Result<Vec<Vec<f32>>, String> {
        if ims.is_empty() {
            return Ok(vec![]);
        }
        let v: Vec<(&[u8], usize, usize)> = ims.iter().map(|(b, w, h)| (b.as_slice(), *w, *h)).collect();
        self.m.lock().unwrap().embed_images(&v)
    }
}
