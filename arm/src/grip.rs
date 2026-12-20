//! 손목 카메라에 보이는 집게(몸체 · 고정 턱 · 움직이는 턱): 스트림에 보내는 깊이에서 그 화소를 0(깊이 없음)으로 지운다.
//! 집게는 카메라에 붙어 있어 손목 카메라 사진 아래에 늘 보인다. 깊이가 있으면 점 지도에 카메라를 따라 움직이는 점이,
//! 물체 기억에 책상 위 0.2 m 높이의 물체가 생긴다. 마스크는 kin 의 자기 마스크(STL 을 지금 집게 열림으로 그림, 4 화소 칸, 1 칸 넓힘)
use std::path::Path;

/// 집게 몸체 이름(MJCF): 고정 턱이 붙은 gripper 와 움직이는 턱
const BODIES: [&str; 2] = ["gripper", "moving_jaw_so101_v1"];
/// 마스크 칸(화소)
const SCALE: usize = 4;

pub struct Grip(kin::SelfMask);

impl Grip {
    /// robot_xml 옆 assets 폴더의 STL 로 마스크를 만든다. 못 읽으면 알리고 None(깊이를 그대로 보냄)
    pub fn open(robot: &kin::Robot, robot_xml: &Path) -> Option<Grip> {
        let dir = robot_xml.parent().unwrap_or(Path::new(".")).join("assets");
        match kin::SelfMask::new(robot, &dir, &BODIES, SCALE) {
            Ok(m) => Some(Grip(m)),
            Err(e) => {
                eprintln!("집게 마스크 없음({e}): 깊이를 그대로 보냄");
                None
            }
        }
    }

    /// 집게 마스크((w/칸)×(h/칸), 1 = 집게)와 칸 크기(화소)
    pub fn mask(&self, robot: &kin::Robot, grip_q: f64, intr: &kin::Intr) -> (std::sync::Arc<Vec<u8>>, usize) {
        (self.0.mask(robot, grip_q, intr), self.0.scale)
    }

    /// 집게 화소 비트(w × h 화소, 스트림 자기 화소 형식 slam::stream::SELF_MASK): 받는 쪽이 집게에 그려진 분할 마스크를 물체로 넣지 않게
    pub fn bits(&self, robot: &kin::Robot, q: &[f64; 6], intr: &kin::Intr) -> Vec<u8> {
        let m = self.0.mask(robot, q[5], intr);
        let (w, h, s) = (intr.w, intr.h, self.0.scale);
        let mw = w / s;
        let mut b = vec![0u8; slam::stream::self_mask_bytes(w, h)];
        for i in 0..w * h {
            let (x, y) = (i % w / s, i / w / s);
            if m.get(y * mw + x).is_some_and(|&v| v != 0) {
                b[i / 8] |= 1 << (i % 8);
            }
        }
        b
    }

    /// 깊이(mm, w × h)에서 집게 화소를 0 으로. 지운 화소 수
    pub fn clear(&self, robot: &kin::Robot, q: &[f64; 6], intr: &kin::Intr, depth: &mut [u16]) -> usize {
        let m = self.0.mask(robot, q[5], intr);
        let (w, s) = (intr.w, self.0.scale);
        let mw = w / s;
        let mut n = 0;
        for (i, d) in depth.iter_mut().enumerate() {
            let (x, y) = (i % w / s, i / w / s);
            if m.get(y * mw + x).is_some_and(|&b| b != 0) && *d != 0 {
                *d = 0;
                n += 1;
            }
        }
        n
    }
}
