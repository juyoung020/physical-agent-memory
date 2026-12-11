//! RTAB-Map 0.24.2 에서 우리 설정(docs/rtabmap_pi.ini)이 지나가는 경로를 Rust 로 옮긴 것.
//! 원본: introlab/rtabmap 0.24.2 (BSD-3-Clause), OpenCV 4.10 (Apache-2.0) 의 해당 함수. 모듈마다 원본 파일·함수를 적는다.
//!
//! 흐름(장면마다): 입력(io) → 특징점(features) → 앞 장면과 짝짓기·PnP(register) → 위치 추적(odom)
//!                 1 초에 1 번: 지도 노드 추가 · 루프 클로저(loopclose) · 그래프 최적화(graph) → 스트림(stream)
pub mod features;
pub mod graph;
pub mod io;
pub mod loopclose;
pub mod odom;
pub mod klt;
pub mod params;
pub mod register;
pub mod stream;
pub mod app;
pub mod backend;
#[cfg(feature = "rtabmap")]
pub mod rtab;
pub mod bufpool;
pub mod simd;
pub mod imu;
// 루프 · 재위치 신경망 경로(MegaLoc 후보 · XFeat 검증 · 중력 고정 검증, docs/loop_closure_npu.md), 앱 연결은 lcnet
pub mod lcnet;
pub mod place;
pub mod xfeat;
pub mod lcverify;
pub mod nnrun;

use nalgebra::{Isometry3, Matrix3, Point3, Rotation3, Translation3, UnitQuaternion};

/// 강체 변환(회전 + 이동, 미터). RTAB-Map Transform 과 같은 뜻: 몸체 축(x 앞, y 왼쪽, z 위)
pub type Pose = Isometry3<f64>;

/// 핀홀 카메라(왜곡 없음). local = 몸체 → 광학 축(RTAB-Map CameraModel::localTransform, 보통 opticalRotation)
#[derive(Clone, Debug)]
pub struct Camera {
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub width: u32,
    pub height: u32,
    pub local: Pose,
    /// BRIEF 를 점마다 방향(밝기 무게중심)으로 돌려 뽑음(IMU 모드: 굴려도 같은 설명자, `features::describe_oriented`). false = 원본 그대로
    pub oriented: bool,
}

/// 한 장면: 회색조(특징점용), 컬러(스트림용, BGR 또는 RGB), 깊이(mm, 컬러 격자에 맞춤)
/// 깊이 버퍼(장면 · 기준 장면 · 스트림이 복사 없이 나눠 듦). 마지막으로 놓는 쪽이 카메라 버퍼로 돌려줌
pub type DepthBuf = std::sync::Arc<Vec<u16>>;

#[derive(Clone)]
pub struct Frame {
    pub id: i64,
    pub t: f64,
    pub gray: Vec<u8>,
    pub color: Vec<u8>,
    pub color_is_rgb: bool,
    pub depth_mm: DepthBuf,
    /// 원본 깊이 값 / 미터(스트림에 그대로 씀: RealSense 1000, TUM 5000). 비었고 1000/m 이면 depth_mm 이 곧 원본(`io::split_depth`)
    pub depth_raw: DepthBuf,
    pub depth_per_m: f32,
    pub cam: Camera,
    /// 위치 추적 영상(있으면 원본 RTAB-Map 이 컬러 대신 이것으로 위치를 잡음)
    pub track: Option<Track>,
}

/// 위치 추적 영상: D435 왼쪽 적외선(글로벌 셔터) + 그 격자의 정렬 전 깊이(같은 노출에서 계산).
/// cam.local = 컬러 몸체 → 적외선 광학 축이라 나오는 위치는 컬러 카메라 위치 그대로.
/// 컬러(롤링 셔터, 깊이와 찍는 순간이 다름)보다 빠르게 돌린 녹화에서 위치가 덜 튐(docs/pose_issues.md "적외선 위치 추적")
#[derive(Clone)]
pub struct Track {
    pub gray: Vec<u8>,
    pub depth_mm: Vec<u16>,
    pub cam: Camera,
}

/// 컬러 몸체 → 적외선(깊이) 광학 축: 컬러 광학 축 회전 · depth_to_color(깊이 점 → 컬러 점, 회전은 열 우선)
pub fn ir_local(rot_col_major: &[f64; 9], t: &[f64; 3]) -> Pose {
    let r = Matrix3::new(rot_col_major[0], rot_col_major[3], rot_col_major[6], rot_col_major[1], rot_col_major[4], rot_col_major[7], rot_col_major[2], rot_col_major[5], rot_col_major[8]);
    let cd = Pose::from_parts(Translation3::new(t[0], t[1], t[2]), UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(r)));
    io::optical_rotation() * cd
}

/// 카메라 입력이면 버려지는 장면의 버퍼를 드라이버에 돌려줌(읽기 스레드가 덮어쓴 장면, 보내지 않은 장면, 기준 장면 등 어디서 버려지든)
impl Drop for Frame {
    fn drop(&mut self) {
        if bufpool::enabled() {
            bufpool::give_rgb(std::mem::take(&mut self.color));
            bufpool::give_gray(std::mem::take(&mut self.gray));
            bufpool::give_depth_buf(std::mem::take(&mut self.depth_mm));
            bufpool::give_depth_buf(std::mem::take(&mut self.depth_raw));
        }
    }
}

impl Frame {
    /// 스트림으로 보낼 원본 깊이를 꺼냄(1000/m 이라 원본 칸을 비워 둔 장면은 mm 깊이가 곧 원본)
    pub fn take_stream_depth(&mut self) -> DepthBuf {
        if self.depth_raw.is_empty() && io::is_mm(self.depth_per_m) {
            std::mem::take(&mut self.depth_mm)
        } else {
            std::mem::take(&mut self.depth_raw)
        }
    }
}

/// 특징점(OpenCV KeyPoint 와 같은 칸)
#[derive(Clone, Copy, Debug, Default)]
pub struct KeyPoint {
    pub x: f32,
    pub y: f32,
    pub size: f32,
    pub angle: f32,
    pub response: f32,
    pub octave: i32,
}

/// 한 장면의 특징: 특징점, 그 3D 점(몸체 축, 깊이 없으면 NaN), BRIEF 32 바이트 설명자
#[derive(Clone, Default)]
pub struct Features {
    pub kps: Vec<KeyPoint>,
    pub pts3d: Vec<Point3<f32>>,
    pub desc: Vec<[u8; 32]>,
}
