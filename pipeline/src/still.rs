//! 같은 자리에서 찍은 두 사진에 바뀐 것이 있는지(손목 카메라): 카메라 자세 · 밝기 · 깊이를 8 × 8 화소 칸으로 견준다.
//! 실시간 입력에서 팔이 쉬는 동안 같은 사진을 되풀이 분할하지 않고, 바뀌지 않은 새 사진의 깊이를 분할 없이 쓰는 데 쓴다.
//! 의심스러우면 '바뀜'으로 답한다(다시 분할할 뿐이다).
//!
//! 문턱은 책상 녹화(fastsweep2 · chain5 · wood_fold)의 멈춘 구간에서 정했다: 팔이 쉬는 36 초 동안 바뀐 칸 0 개.
//! 자동 노출은 사진 전체 밝기를 0.8–1.4 배로 바꾸므로 두 사진의 밝기 비(가운데 값)를 맞춘 뒤 견준다.
use crate::geom::{M3, V3};
use slam::DepthBuf;

/// 칸 한 변(화소) · 칸 안에서 읽는 간격
const B: usize = 8;
const STEP: usize = 2;
/// 바뀐 칸: 밝기가 이 몫 넘게 다름(어두운 칸은 LUMA_MIN 밝기로 침) · 깊이가 이만큼(mm) 넘게 다름
const LUMA: f32 = 0.2;
const LUMA_MIN: f32 = 30.0;
const DEEP_MM: f32 = 10.0;
/// 맞닿은 바뀐 칸이 이만큼이면 바뀐 사진(0.3 m 앞에서 약 12 × 12 mm)
const BLOB: usize = 4;
/// 같은 자리: 카메라 이동(m) · 회전(도). 관절 한 눈금(0.088°)이 0.3 m 팔 끝에서 0.5 mm
const POSE_M: f64 = 0.001;
const POSE_DEG: f64 = 0.2;
/// 멈춤: 앞 장(약 0.07 초 전)에서 이만큼도 안 움직임(막 떠나는 느린 움직임을 멈춘 것으로 보지 않게 같은 자리 문턱보다 좁게)
const HALT_M: f64 = 0.0003;
const HALT_DEG: f64 = 0.08;

/// 사진 하나의 줄인 밝기 · 깊이와 카메라 자세
#[derive(Clone)]
pub struct Look {
    r: M3,
    p: V3,
    cols: usize,
    luma: Vec<f32>,
    /// 칸의 평균 깊이(mm, 잰 화소가 3/4 가 안 되면 0)
    deep: Vec<f32>,
}

fn near(a: (&M3, &V3), b: (&M3, &V3), m: f64, deg: f64) -> bool {
    let d = (0..3).map(|i| (a.1[i] - b.1[i]).powi(2)).sum::<f64>().sqrt();
    let tr: f64 = (0..3).map(|i| (0..3).map(|j| a.0[j][i] * b.0[j][i]).sum::<f64>()).sum();
    d <= m && ((tr - 1.0) / 2.0).clamp(-1.0, 1.0).acos().to_degrees() <= deg
}
/// 두 카메라 자세가 같은 자리
fn same_pose(a: (&M3, &V3), b: (&M3, &V3)) -> bool {
    near(a, b, POSE_M, POSE_DEG)
}
/// 앞 장면의 자세 a 에서 멈춰 있음
pub fn halted(a: (&M3, &V3), b: (&M3, &V3)) -> bool {
    near(a, b, HALT_M, HALT_DEG)
}

impl Look {
    pub fn new(rgb: &[u8], depth: &DepthBuf, w: usize, h: usize, r: &M3, p: &V3) -> Look {
        let (cols, rows) = (w / B, h / B);
        let (mut luma, mut deep) = (Vec::with_capacity(cols * rows), Vec::with_capacity(cols * rows));
        let d = &depth[..];
        for by in 0..rows {
            for bx in 0..cols {
                let (mut l, mut s, mut n) = (0u32, 0u32, 0u32);
                for y in (by * B..(by + 1) * B).step_by(STEP) {
                    for x in (bx * B..(bx + 1) * B).step_by(STEP) {
                        let o = y * w + x;
                        l += 77 * rgb[o * 3] as u32 + 150 * rgb[o * 3 + 1] as u32 + 29 * rgb[o * 3 + 2] as u32;
                        let z = d.get(o).copied().unwrap_or(0) as u32;
                        (s, n) = (s + z, n + (z > 0) as u32);
                    }
                }
                let m = ((B / STEP) * (B / STEP)) as u32;
                luma.push(l as f32 / (256 * m) as f32);
                deep.push(if n * 4 >= m * 3 { s as f32 / n as f32 } else { 0.0 });
            }
        }
        Look { r: *r, p: *p, cols, luma, deep }
    }

    /// 앞 사진(self)과 같은 자리에서 바뀐 것 없이 찍은 사진인지
    pub fn unchanged(&self, b: &Look) -> bool {
        if self.luma.len() != b.luma.len() || !same_pose((&self.r, &self.p), (&b.r, &b.p)) {
            return false;
        }
        // 자동 노출: 밝기 비의 가운데 값(아주 어둡거나 날아간 칸은 빼고)
        let mut g: Vec<f32> = self.luma.iter().zip(&b.luma).filter(|(a, b)| (12.0..235.0).contains(*a) && **b < 240.0).map(|(a, b)| b / a).collect();
        let g = if g.len() < 50 { 1.0 } else { { let k = g.len() / 2; *g.select_nth_unstable_by(k, f32::total_cmp).1 } };
        let bad: Vec<bool> = (0..self.luma.len())
            .map(|i| {
                let want = self.luma[i] * g;
                // 둘 다 날아간(흰) 칸은 견줄 수 없음
                let l = (b.luma[i] - want).abs() > LUMA * want.max(LUMA_MIN) && !(want > 235.0 && b.luma[i] > 225.0);
                let d = self.deep[i] > 0.0 && b.deep[i] > 0.0 && (self.deep[i] - b.deep[i]).abs() > DEEP_MM;
                l || d
            })
            .collect();
        !blob(&bad, self.cols, BLOB)
    }
}

/// 맞닿은(4 이웃) 참 칸이 n 개 이상인 덩어리가 있는지
fn blob(m: &[bool], cols: usize, n: usize) -> bool {
    let mut left = m.to_vec();
    let mut st = vec![];
    for s in 0..m.len() {
        if !std::mem::take(&mut left[s]) {
            continue;
        }
        st.push(s);
        let mut c = 0;
        while let Some(i) = st.pop() {
            c += 1;
            if c >= n {
                return true;
            }
            let x = i % cols;
            for j in [(x > 0).then(|| i - 1), (x + 1 < cols).then_some(i + 1), i.checked_sub(cols), Some(i + cols)].into_iter().flatten() {
                if left.get(j).copied().unwrap_or(false) {
                    left[j] = false;
                    st.push(j);
                }
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    const I: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    /// 160 × 120 책상 사진: 밝기 무늬 + 깊이 300 mm. f 가 화소마다 (밝기, 깊이)를 고침
    fn photo(gain: f32, p: V3, f: impl Fn(usize, usize, &mut f32, &mut u16)) -> Look {
        let (w, h) = (160, 120);
        let (mut rgb, mut d) = (vec![], vec![]);
        for y in 0..h {
            for x in 0..w {
                let (mut l, mut z) = (80.0 + ((x / 16 + y / 16) % 2) as f32 * 60.0, 300u16);
                f(x, y, &mut l, &mut z);
                rgb.extend([(l * gain).min(255.0) as u8; 3]);
                d.push(z);
            }
        }
        Look::new(&rgb, &d.into(), w, h, &I, &p)
    }

    #[test]
    fn exposure_and_noise_are_no_change_but_a_small_object_is() {
        let a = photo(1.0, [0.0; 3], |_, _, _, _| {});
        // 자동 노출이 1.4 배, 깊이 잡음 2 mm
        assert!(a.unchanged(&photo(1.4, [0.0; 3], |x, y, _, z| *z += ((x * 7 + y * 13) % 3) as u16)));
        // 16 × 16 화소에 놓인 얇은 것(깊이는 그대로, 밝기만)
        let on = |x: usize, y: usize| (48..64).contains(&x) && (48..64).contains(&y);
        assert!(!a.unchanged(&photo(1.4, [0.0; 3], |x, y, l, _| if on(x, y) { *l *= 0.6 })));
        // 책상과 같은 색이지만 15 mm 높은 것
        assert!(!a.unchanged(&photo(1.0, [0.0; 3], |x, y, _, z| if on(x, y) { *z -= 15 })));
        // 치운 것도 같음(차례를 바꿔서)
        assert!(!photo(1.0, [0.0; 3], |x, y, _, z| if on(x, y) { *z -= 15 }).unchanged(&a));
        // 깊이가 빈 칸은 바뀐 것이 아님(스테레오 구멍은 장면마다 깜박임)
        assert!(a.unchanged(&photo(1.0, [0.0; 3], |x, y, _, z| if on(x, y) { *z = 0 })));
        // 카메라가 2 mm 움직임
        assert!(!a.unchanged(&photo(1.0, [0.002, 0.0, 0.0], |_, _, _, _| {})));
    }
}
