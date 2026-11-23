//! 분할 결과 한 개(SAM 3 인스턴스를 PAM 이 쓰는 꼴로).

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
