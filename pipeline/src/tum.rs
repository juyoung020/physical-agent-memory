//! TUM RGB-D 시퀀스: rgb.txt · depth.txt · groundtruth.txt. 정답 포즈는 OpenCV 카메라 → 세계,
//! 손에 들고 한 높이로 돌았다고 보고 걸어간 경로 평면을 수평(z 위)으로 돌린다.
use crate::geom::*;
use std::path::{Path, PathBuf};

pub struct Tum {
    pub dir: PathBuf,
    pub rgb: Vec<(f64, String)>,
    pub depth: Vec<(f64, String)>,
    pub ts: Vec<f64>,
    pub ps: Vec<V3>,
    pub qs: Vec<[f64; 4]>,
    /// 수평 맞춤 회전(세계 → 수평 세계)
    pub level: M3,
    pub k: [f64; 4],
    /// 깊이 PNG 값 ÷ 이 수 = 미터(TUM 5000, calib.json 이 있으면 1 / depth_unit_m)
    pub depth_div: f32,
}

impl Tum {
    /// 카메라 입력용 빈 시퀀스(내부 보정값만)
    pub fn empty(k: [f64; 4]) -> Tum {
        Tum { dir: PathBuf::new(), rgb: vec![], depth: vec![], ts: vec![], ps: vec![], qs: vec![], level: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], k, depth_div: 5000.0 }
    }

    /// gt: 위치 파일(TUM 형식). 없으면 폴더의 groundtruth.txt(다른 SLAM 이 낸 위치를 넣을 때 씀)
    pub fn open(dir: &Path, gt: Option<&Path>) -> Tum {
        if dir.join("frames.csv").is_file() && dir.join("poses.txt").is_file() {
            return Self::open_frames(dir, gt);
        }
        let rgb = common::tum::read_list(dir.join("rgb.txt")).unwrap_or_default();
        let depth = common::tum::read_list(dir.join("depth.txt")).unwrap_or_default();
        let (mut ts, mut ps, mut qs) = (vec![], vec![], vec![]);
        let gt_path = gt.map_or_else(|| dir.join("groundtruth.txt"), |p| p.to_path_buf());
        for v in common::tum::rows(&std::fs::read_to_string(&gt_path).expect("groundtruth.txt")) {
            if v.len() == 8 {
                ts.push(v[0]);
                ps.push([v[1], v[2], v[3]]);
                qs.push([v[4], v[5], v[6], v[7]]);
            }
        }
        // 경로 평면 법선 = 공분산 최소 고유벡터, 부호는 카메라 아래(y)와 반대쪽이 위
        let n = ps.len() as f64;
        let mean = [0, 1, 2].map(|k| ps.iter().map(|p| p[k]).sum::<f64>() / n);
        let mut c = [[0.0; 3]; 3];
        for p in &ps {
            let d = sub(p, &mean);
            for i in 0..3 {
                for j in 0..3 {
                    c[i][j] += d[i] * d[j];
                }
            }
        }
        let (_, v) = eig_sym(&c);
        let mut up = [v[0][0], v[1][0], v[2][0]];
        let mut down = [0.0; 3];
        for q in &qs {
            let r = quat_to_m(*q);
            down = add(&down, &[r[0][1], r[1][1], r[2][1]]);
        }
        if dot(&up, &down) > 0.0 {
            up = up.map(|x| -x);
        }
        let level = rot_between(&up, &[0.0, 0.0, 1.0]);
        // 시퀀스별 카메라 보정(TUM 문서): freiburg1 · freiburg2 · freiburg3
        let mut k = common::tum::camera_k(&dir.to_string_lossy());
        let mut depth_div = 5000.0f32;
        // 우리 녹화(rsdriver): calib.json 의 컬러 내부값 · 깊이 단위를 씀
        if let Some(c) = std::fs::read_to_string(dir.join("calib.json")).ok().and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok()) {
            let ci = &c["color_intrinsics"];
            if let (Some(fx), Some(fy), Some(cx), Some(cy)) = (ci["fx"].as_f64(), ci["fy"].as_f64(), ci["ppx"].as_f64(), ci["ppy"].as_f64()) {
                k = [fx, fy, cx, cy];
            }
            if let Some(u) = c["depth_unit_m"].as_f64() {
                depth_div = (1.0 / u) as f32;
            }
        }
        Tum { dir: dir.to_path_buf(), rgb, depth, ts, ps, qs, level, k, depth_div }
    }

    /// 장면 표 시퀀스(Dynamic Object Mapping Benchmark 형식, docs/dynamic_bench.md): frames.csv(frame,stamp_ns,rgb,depth,…)
    /// · poses.txt(TUM, 광학 카메라 → 세계) · intrinsics.json(fx fy cx cy) · 깊이 u16 mm. 세계가 이미 z 위라 수평 맞춤 없이 그 틀 그대로
    /// (지도 · map_timeline.csv 가 주어진 위치의 세계 틀).
    fn open_frames(dir: &Path, gt: Option<&Path>) -> Tum {
        let text = std::fs::read_to_string(dir.join("frames.csv")).expect("frames.csv");
        let mut lines = text.lines();
        let head: Vec<&str> = lines.next().unwrap_or_default().split(',').map(str::trim).collect();
        let col = |n: &str| head.iter().position(|h| *h == n).unwrap_or_else(|| panic!("frames.csv: {n} 열 없음"));
        let (cs, cr, cd) = (col("stamp_ns"), col("rgb"), col("depth"));
        let (mut rgb, mut depth) = (vec![], vec![]);
        for l in lines.filter(|l| !l.trim().is_empty()) {
            let v: Vec<&str> = l.split(',').map(str::trim).collect();
            let t = v[cs].parse::<i64>().expect("stamp_ns") as f64 * 1e-9;
            rgb.push((t, v[cr].to_string()));
            depth.push((t, v[cd].to_string()));
        }
        let (mut ts, mut ps, mut qs) = (vec![], vec![], vec![]);
        let gt_path = gt.map_or_else(|| dir.join("poses.txt"), |p| p.to_path_buf());
        for v in common::tum::rows(&std::fs::read_to_string(&gt_path).expect("poses.txt")) {
            if v.len() == 8 {
                ts.push(v[0]);
                ps.push([v[1], v[2], v[3]]);
                qs.push([v[4], v[5], v[6], v[7]]);
            }
        }
        let c: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("intrinsics.json")).expect("intrinsics.json")).expect("intrinsics.json");
        let k = ["fx", "fy", "cx", "cy"].map(|n| c[n].as_f64().unwrap_or_else(|| panic!("intrinsics.json: {n}")));
        let level = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        Tum { dir: dir.to_path_buf(), rgb, depth, ts, ps, qs, level, k, depth_div: 1000.0 }
    }

    /// 시각 t 의 카메라 포즈(수평 세계): (위치, OpenCV 카메라 → 세계 회전)
    pub fn pose(&self, t: f64) -> Option<(V3, M3)> {
        if t < self.ts[0] || t > *self.ts.last()? {
            return None;
        }
        let (p, r) = interp_pose(&self.ts, &self.ps, &self.qs, t);
        Some((mv(&self.level, &p), mm(&self.level, &r)))
    }

    /// 시각 t 에 가장 가까운 깊이 파일
    pub fn depth_file(&self, t: f64) -> PathBuf {
        let i = self.depth.partition_point(|d| d.0 < t);
        let j = if i == 0 { 0 } else if i >= self.depth.len() { self.depth.len() - 1 } else if (self.depth[i].0 - t).abs() < (t - self.depth[i - 1].0).abs() { i } else { i - 1 };
        self.dir.join(&self.depth[j].1)
    }

    /// 시각 t 에 가장 가까운 센서 깊이: 파일 값 그대로(0 = 없음)와 미터당 값. 센서로 잰 깊이라 센서 깊이 규칙이 켜진다(Depth::sensor)
    pub fn sensor_depth(&self, t: f64) -> Option<(u32, u32, crate::depth::Depth)> {
        let img = image::open(self.depth_file(t)).ok()?.into_luma16();
        let (w, h) = img.dimensions();
        Some((w, h, crate::depth::Depth::Raw { d: img.into_raw().into(), per_m: self.depth_div, model: false }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 장면 표 시퀀스: 시각 · 파일 · 위치 · 내부 값을 그대로, 수평 맞춤 없이
    #[test]
    fn frames_layout_keeps_world() {
        let d = std::env::temp_dir().join(format!("pam_tum_frames_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("frames.csv"), "frame,stamp_ns,rgb,depth,instance\n0,0,rgb/000000.png,depth/000000.png,i/0.png\n1,100000000,rgb/000001.png,depth/000001.png,i/1.png\n").unwrap();
        std::fs::write(d.join("poses.txt"), "# t x y z qx qy qz qw\n0.0 1 2 1.4 0 0 0 1\n0.1 1.1 2 1.4 0 0 0 1\n").unwrap();
        std::fs::write(d.join("intrinsics.json"), r#"{"width":720,"height":480,"fx":415.692,"fy":415.692,"cx":360.0,"cy":240.0}"#).unwrap();
        let s = Tum::open(&d, None);
        assert_eq!(s.rgb, vec![(0.0, "rgb/000000.png".to_string()), (0.1, "rgb/000001.png".to_string())]);
        assert_eq!(s.depth[1].1, "depth/000001.png");
        assert_eq!(s.k, [415.692, 415.692, 360.0, 240.0]);
        assert_eq!(s.depth_div, 1000.0);
        let (p, r) = s.pose(0.05).unwrap();
        assert!((p[0] - 1.05).abs() < 1e-9 && (p[2] - 1.4).abs() < 1e-9);
        assert!((r[0][0] - 1.0).abs() < 1e-9 && (r[2][2] - 1.0).abs() < 1e-9);
        // 깊이: 센서 깊이로, 파일 값 ÷ 1000 미터
        std::fs::create_dir_all(d.join("depth")).unwrap();
        image::ImageBuffer::<image::Luma<u16>, _>::from_raw(2, 1, vec![0u16, 2500]).unwrap().save(d.join("depth/000001.png")).unwrap();
        let (w, h, z) = s.sensor_depth(0.1).unwrap();
        assert!((w, h) == (2, 1) && z.sensor() && z.at(0) == 0.0 && (z.at(1) - 2.5).abs() < 1e-6);
        std::fs::remove_dir_all(&d).ok();
    }
}
