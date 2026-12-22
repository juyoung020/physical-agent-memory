//! 장면 깊이(미터). 스트림 입력은 받은 u16 을 그대로 들고, 읽는 자리(수평 · 바닥 높이 · 점유 격자 · 물체 · 점 고르기 · 장면 보관)가
//! 같은 식으로 미터를 낸다(장면마다 미터 칸을 따로 만들지 않음).
//! 값 = `v as f32 × (1 / depth_per_m)`(역수 곱: 나눗셈과 끝자리 1 비트까지 다를 수 있고, 지도·물체 품질은 같음).

/// 이보다 가까운 자리는 재지 못한다(m, D435 최소 거리): 있는 물체가 구멍이나 뒤 책상의 깊이로 나온다(집으러 내려가는 손목 카메라, 0.16 m 안쪽
/// 장면 모두). 여기 안쪽의 점은 빈 것도 있는 것도 아닌 모름 — 물체의 빈 자리 판정 · 점 지도의 빈 곳 지우기가 함께 쓴다
pub const NEAR: f64 = 0.18;

pub enum Depth {
    /// 미터 f32(TUM 읽기 · 딥러닝 깊이 · 보관 장면 풀기)
    M(Vec<f32>),
    /// 스트림이 보낸 원래 값과 미터당 값(RealSense 1000, TUM 5000). model = 센서가 아니라 모델이 추정한 깊이(스트림 표시 MODEL_DEPTH)
    Raw { d: slam::DepthBuf, per_m: f32, model: bool },
}

impl Default for Depth {
    fn default() -> Self {
        Depth::M(vec![])
    }
}

impl Depth {
    /// 센서가 잰 깊이인가(깊이 모델 · 미터 칸이면 아님)
    pub fn sensor(&self) -> bool {
        matches!(self, Depth::Raw { model: false, .. })
    }

    #[inline(always)]
    pub fn at(&self, i: usize) -> f32 {
        match self {
            Depth::M(v) => v[i],
            Depth::Raw { d, per_m, .. } => d[i] as f32 * (1.0 / *per_m), // 역수 곱(나눗셈보다 빠름, 값은 끝자리 1 비트까지 다를 수 있음)
        }
    }

    /// 줄 y0 부터 n 줄(폭 w)을 미터로: 미터 칸이면 그 자리 조각(복사 없음), u16 이면 그 줄만 buf 에 바꿔 담음
    #[inline]
    pub fn rows<'a>(&'a self, y0: usize, n: usize, w: usize, buf: &'a mut Vec<f32>) -> &'a [f32] {
        match self {
            Depth::M(v) => &v[y0 * w..(y0 + n) * w],
            Depth::Raw { d, per_m, .. } => {
                buf.clear();
                let inv = 1.0 / *per_m;
                buf.extend(d[y0 * w..(y0 + n) * w].iter().map(|&v| v as f32 * inv));
                buf
            }
        }
    }

    /// mm(u16) 반올림: `(미터 × 1000).round()` 를 0..65535 로(보관 장면 깊이). 1000/m 원래 값은 모든 u16 에서 그 값 그대로라(시험 `mm_identity`) 바꾸지 않고 씀
    #[inline(always)]
    pub fn mm_round(&self, i: usize) -> u16 {
        match self {
            Depth::Raw { d, per_m, .. } if *per_m == 1000.0 => d[i],
            _ => (self.at(i) * 1000.0).round().clamp(0.0, 65535.0) as u16,
        }
    }

    /// 칸 i0..i0+n 의 mm(u16) 버림을 out 뒤에 붙임: `(미터 × 1000)` 을 0..65535 로 자른 뒤 버림(물체 사진 깊이).
    /// 원래 값이면 u16 → 결과 표(65,536 칸, 같은 식으로 한 번 만듦)로 바로(나눗셈·곱셈 없이 같은 값)
    pub fn extend_mm_trunc(&self, i0: usize, n: usize, out: &mut Vec<u16>) {
        match self {
            Depth::Raw { d, per_m, .. } => {
                let t = trunc_lut(*per_m);
                out.extend(d[i0..i0 + n].iter().map(|&v| t[v as usize]));
            }
            Depth::M(v) => out.extend(v[i0..i0 + n].iter().map(|&m| (m * 1000.0).clamp(0.0, 65535.0) as u16)),
        }
    }

    /// 원래 값 v 가 `at(..) as f64 > m` 을 만족하는 가장 작은 값(나눗셈은 v 에 대해 단조라 문턱 하나로 같은 판정). 미터 f32 면 None
    pub fn raw_above(&self, m: f64) -> Option<u32> {
        match self {
            Depth::Raw { per_m, .. } => {
                let (mut lo, mut hi) = (0u32, 65536u32); // 65536 = 없음
                while lo < hi {
                    let mid = (lo + hi) / 2;
                    if (mid as f32 * (1.0 / *per_m)) as f64 > m { hi = mid } else { lo = mid + 1 }
                }
                Some(lo)
            }
            Depth::M(_) => None,
        }
    }

    /// 원래 값 칸(u16)
    /// 센서 값과 1 m 당 값(깊이 모델이면 None)
    pub fn raw_mm(&self) -> Option<(&[u16], f32)> {
        match self {
            Depth::Raw { d, per_m, .. } => Some((d, *per_m)),
            Depth::M(_) => None,
        }
    }

    pub fn raw(&self) -> Option<&[u16]> {
        match self {
            Depth::Raw { d, .. } => Some(d),
            Depth::M(_) => None,
        }
    }

    /// drop(화소 번호, 미터) 이 참인 화소를 깊이 없음(0)으로. 지운 수(나눠 쓰는 버퍼면 그때 복사)
    pub fn clear_where(&mut self, drop: impl Fn(usize, f32) -> bool) -> usize {
        let mut n = 0;
        match self {
            Depth::M(v) => {
                for (i, z) in v.iter_mut().enumerate() {
                    if *z > 0.0 && drop(i, *z) {
                        *z = 0.0;
                        n += 1;
                    }
                }
            }
            Depth::Raw { d, per_m, .. } => {
                let s = 1.0 / *per_m;
                let hit: Vec<usize> = d.iter().enumerate().filter(|&(i, &v)| v != 0 && drop(i, v as f32 * s)).map(|(i, _)| i).collect();
                if !hit.is_empty() {
                    let m = std::sync::Arc::make_mut(d);
                    for &i in &hit {
                        m[i] = 0;
                    }
                }
                n = hit.len();
            }
        }
        n
    }

    /// 다 쓴 원래 깊이 버퍼(u16)를 꺼냄(카메라 버퍼 돌려주기용)
    pub fn into_raw(self) -> Option<slam::DepthBuf> {
        match self {
            Depth::Raw { d, .. } => Some(d),
            Depth::M(_) => None,
        }
    }
}

/// 원래 값 → `(v × (1/per_m) × 1000)` 버림 표. 미터당 값마다 한 번(보통 하나)
fn trunc_lut(per_m: f32) -> &'static [u16] {
    static T: std::sync::Mutex<Vec<(u32, &'static [u16])>> = std::sync::Mutex::new(Vec::new());
    let mut t = T.lock().unwrap();
    if let Some(e) = t.iter().find(|e| e.0 == per_m.to_bits()) {
        return e.1;
    }
    let v: &'static [u16] = Box::leak((0..=65535u32).map(|v| ((v as f32 * (1.0 / per_m)) * 1000.0).clamp(0.0, 65535.0) as u16).collect::<Box<[u16]>>());
    t.push((per_m.to_bits(), v));
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 1000/m 깊이: 미터로 바꿨다 mm 로 반올림해 되돌린 값이 모든 u16 에서 원래 값과 같음
    #[test]
    fn mm_identity() {
        let d: Vec<u16> = (0..=65535u16).collect();
        let raw = Depth::Raw { d: d.clone().into(), per_m: 1000.0, model: false };
        let m = Depth::M(d.iter().map(|&v| v as f32 / 1000.0).collect());
        for i in 0..d.len() {
            assert_eq!(raw.mm_round(i), m.mm_round(i), "반올림 {i}");
        }
    }

    #[test]
    fn same_values() {
        let d: Vec<u16> = (0..=65535u16).step_by(7).collect();
        for per_m in [1000.0f32, 5000.0, 999.87] {
            let full: Vec<f32> = d.iter().map(|&v| v as f32 * (1.0 / per_m)).collect();
            let r = Depth::Raw { d: d.clone().into(), per_m, model: false };
            for (i, &x) in full.iter().enumerate() {
                assert_eq!(r.at(i).to_bits(), x.to_bits());
            }
            let w = 13;
            let mut buf = vec![];
            let rows = r.rows(3, 5, w, &mut buf).to_vec();
            assert_eq!(rows, full[3 * w..8 * w]);
        }
    }
}

#[cfg(test)]
mod raw_tests {
    use super::*;
    /// 원래 값 표·문턱이 미터로 바꾼 식과 모든 u16 에서 같음
    #[test]
    fn trunc_and_threshold_same() {
        let d: Vec<u16> = (0..=65535u16).collect();
        for per_m in [1000.0f32, 5000.0, 999.87] {
            let r = Depth::Raw { d: d.clone().into(), per_m, model: false };
            let mut got = vec![];
            r.extend_mm_trunc(0, d.len(), &mut got);
            let th = r.raw_above(0.2).unwrap();
            for i in 0..d.len() {
                assert_eq!(got[i], (r.at(i) * 1000.0).clamp(0.0, 65535.0) as u16);
                assert_eq!(i as u32 >= th, r.at(i) as f64 > 0.2);
            }
        }
    }
}

#[cfg(test)]
mod recip_tests {
    /// 1000/m 원래 값: 역수 곱으로 미터로 바꿨다 mm 로 반올림해도 모든 u16 에서 원래 값(보관 장면의 빠른 길과 같은 값)
    #[test]
    fn recip_mm_round_identity() {
        for v in 0..=65535u16 {
            assert_eq!(((v as f32 * (1.0 / 1000.0f32)) * 1000.0).round().clamp(0.0, 65535.0) as u16, v);
        }
    }
}

#[cfg(test)]
mod meters_tests {
    use super::*;
    /// 원래 값에서 바로 읽은 미터가 미리 바꾼 미터 칸(`v × (1 / per_m)`)과 모든 u16 에서 같은 비트
    #[test]
    fn raw_same_bits_as_meters() {
        let d: Vec<u16> = (0..=65535u16).collect();
        for per_m in [1000.0f32, 5000.0, 999.87] {
            let r = Depth::Raw { d: d.clone().into(), per_m, model: false };
            let inv = 1.0 / per_m;
            let m = Depth::M(d.iter().map(|&v| v as f32 * inv).collect());
            let mut buf = vec![];
            for i in 0..d.len() {
                assert_eq!(r.at(i).to_bits(), m.at(i).to_bits());
            }
            assert_eq!(r.rows(10, 3, 256, &mut buf).to_vec(), m.rows(10, 3, 256, &mut vec![]));
        }
    }
}
