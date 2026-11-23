//! DINOv3 ViT-B/16 개체 특징(pam-infer "dinov3", 직접 CUDA): 물체 사진 → CLS 768(길이 1)

use std::path::Path;

pub struct Dino {
    m: pam_infer::Model,
}
impl Dino {
    pub fn new(dir: &Path) -> Result<Dino, String> {
        let mb: usize = std::env::var("PAM_GPU_MEM_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(crate::GPU_MEM_MB);
        Ok(Dino { m: pam_infer::Model::open("dinov3", dir.to_str().unwrap(), mb, "")? })
    }
    pub fn run_images(&mut self, ims: &[(Vec<u8>, usize, usize)]) -> Result<Vec<Vec<f32>>, String> {
        if ims.is_empty() {
            return Ok(vec![]);
        }
        let v: Vec<(&[u8], usize, usize)> = ims.iter().map(|(b, w, h)| (b.as_slice(), *w, *h)).collect();
        self.m.embed_images(&v)
    }
}
