//! SAM 3 글 프롬프트 분할(pam-infer "sam3", 직접 CUDA): 사진 + 개념 글 여럿 → 인스턴스 마스크(상자 안). 결과는 ObjectSAM 과 같은 `Det` 꼴
use crate::seg::Det;
use std::path::Path;

pub struct Sam3 {
    m: pam_infer::Model,
    /// 지금 쓰는 프롬프트 = 고정(파일) + 동적(기억 속 이름 · 질의된 이름, 최근 것부터 최대 MAX_EXTRA)
    pub prompts: Vec<String>,
    base: Vec<String>,
    extra: Vec<String>,
    pub thr: f32,
    /// 프롬프트별 문턱(파일에서 `이름 @0.5`), 없으면 thr
    pthr: std::collections::HashMap<String, f32>,
}
pub const MAX_EXTRA: usize = 4;
impl Sam3 {
    pub fn new(dir: &Path, prompts_file: &Path, thr: f32) -> Result<Sam3, String> {
        let mb: usize = std::env::var("PAM_GPU_MEM_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(crate::GPU_MEM_MB);
        let m = pam_infer::Model::open("sam3", dir.to_str().unwrap(), mb, "")?;
        let mut pthr = std::collections::HashMap::new();
        let prompts: Vec<String> = std::fs::read_to_string(prompts_file)
            .map_err(|e| format!("{}: {e}", prompts_file.display()))?
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .map(|l| match l.split_once('@') {
                Some((n, t)) => {
                    let n = n.trim().to_string();
                    if let Ok(t) = t.trim().parse::<f32>() {
                        pthr.insert(n.clone(), t);
                    }
                    n
                }
                None => l.to_string(),
            })
            .collect();
        Ok(Sam3 { m, base: prompts.clone(), prompts, extra: vec![], thr, pthr })
    }
    /// 동적 프롬프트 더하기(이미 있으면 맨 앞으로). 바뀌었으면 true
    pub fn add_prompt(&mut self, name: &str) -> bool {
        let n = name.trim().to_lowercase();
        if n.is_empty() || self.base.contains(&n) || self.extra.first() == Some(&n) {
            return false;
        }
        self.extra.retain(|x| x != &n);
        self.extra.insert(0, n);
        self.extra.truncate(MAX_EXTRA);
        self.prompts = self.base.iter().chain(self.extra.iter()).cloned().collect();
        true
    }
    /// 어두운 사진 밝히기: 밝기 평균이 `dark_mean` 아래면 감마로 평균을 `target_mean` 쯤으로(γ = ln(목표/255) / ln(평균/255)).
    /// SAM 3 입력에만(마스크 좌표는 같음). 밝기 평균과 쓴 γ 를 돌려줌(γ = 1 이면 그대로)
    pub fn brighten(rgb: &[u8], dark_mean: f64, target_mean: f64) -> (Option<Vec<u8>>, f64, f64) {
        let mean = rgb.iter().step_by(7).map(|&x| x as f64).sum::<f64>() / (rgb.len() / 7).max(1) as f64;
        if mean >= dark_mean || mean < 1.0 {
            return (None, mean, 1.0);
        }
        let g = ((target_mean / 255.0).ln() / (mean / 255.0).ln()).clamp(0.3, 1.0);
        let lut: Vec<u8> = (0..256).map(|v| (255.0 * (v as f64 / 255.0).powf(g)).round() as u8).collect();
        (Some(rgb.iter().map(|&v| lut[v as usize]).collect()), mean, g)
    }
    /// RGB(호스트, 디코드 경로는 부르는 쪽이 고정) → 인스턴스(프롬프트 번호 포함).
    /// PAM_SAM3_DARK(밝기 평균 문턱, 기본 0 = 끔) 아래로 어두우면 감마로 밝혀서 넣음 — 어두운 실팔 사진에서 검출 점수 이득이 없어 기본은 끔
    pub fn run(&mut self, rgb: &[u8], w: usize, h: usize) -> Result<Vec<(Det, usize)>, String> {
        let dark: f64 = std::env::var("PAM_SAM3_DARK").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
        let (lit, _, _) = if dark > 0.0 { Self::brighten(rgb, dark, 110.0) } else { (None, 0.0, 1.0) };
        let rgb: &[u8] = lit.as_deref().unwrap_or(rgb);
        let p: Vec<&str> = self.prompts.iter().map(|s| s.as_str()).collect();
        let lo = self.pthr.values().copied().fold(self.thr, f32::min);
        let v = self.m.segment(rgb, w, h, &p, lo, false)?;
        let v: Vec<_> = v.into_iter().filter(|i| i.score >= self.pthr.get(&self.prompts[i.prompt]).copied().unwrap_or(self.thr)).collect();
        let mut d: Vec<(Det, usize)> = v
            .into_iter()
            .filter(|i| i.bbox[2] > i.bbox[0] + 2 && i.bbox[3] > i.bbox[1] + 2 && !i.mask.is_empty())
            .map(|i| {
                let area = i.mask.iter().filter(|&&x| x != 0).count();
                (Det { x0: i.bbox[0], y0: i.bbox[1], x1: i.bbox[2], y1: i.bbox[3], score: i.score, mask: i.mask, area }, i.prompt)
            })
            .filter(|x| x.0.area > 0)
            .collect();
        // 프롬프트 사이 겹침 없애기: 같은 물체가 "eraser" · "object" 로 두 번 나옴 → 마스크 IoU 0.5 넘거나 작은 쪽이 90 % 넘게
        // 들어가고 크기가 비슷하면(0.5 배 넘음) 하나만(구체 이름 프롬프트 우선, 그다음 점수)
        let generic = self.prompts.len().saturating_sub(1);
        let rank = |x: &(Det, usize)| x.0.score - if x.1 == generic && self.prompts[generic] == "object" { 0.2 } else { 0.0 };
        d.sort_by(|a, b| rank(b).total_cmp(&rank(a)));
        let mut keep: Vec<(Det, usize)> = vec![];
        for x in d {
            if keep.iter().all(|k| !same(&k.0, &x.0)) {
                keep.push(x);
            }
        }
        Ok(keep)
    }
}

fn same(a: &Det, b: &Det) -> bool {
    let (x0, y0, x1, y1) = (a.x0.max(b.x0), a.y0.max(b.y0), a.x1.min(b.x1), a.y1.min(b.y1));
    if x1 <= x0 || y1 <= y0 {
        return false;
    }
    let mut inter = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            if a.at(x, y) && b.at(x, y) {
                inter += 1;
            }
        }
    }
    let (sa, sb) = (a.area.min(b.area), a.area.max(b.area));
    let iou = inter as f64 / (a.area + b.area - inter).max(1) as f64;
    iou > 0.5 || (inter as f64 > 0.9 * sa as f64 && sa as f64 > 0.5 * sb as f64)
}
