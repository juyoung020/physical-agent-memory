//! 지도 시간표(기억 폴더 `map_timeline.csv`): Dynamic Object Mapping Benchmark 의 제출 형식 `frame,obj_id,x,y,z,moving`
//! (docs/dynamic_bench.md). 장면마다 지금 지도(책상 · 바닥 위에 있는 물체 전부)를 보고, 바뀐 장면에만 그 지도 전체를 적는다
//! (채점기는 다음 기록까지 그대로 둔다: zero-order hold). 좌표는 지도 세계 틀(장면 표 입력 = 주어진 위치의 세계, 팔 입력 = 팔 틀), m.
use crate::geom::V3;
use crate::maps::Memory;
use std::io::Write;
use std::path::Path;

/// 다시 적는 자리 바뀜(m): 이보다 덜 움직인 물체만 있으면 같은 지도로 본다
const MOVE_EPS: f64 = 0.005;
pub struct Timeline {
    out: std::io::BufWriter<std::fs::File>,
    /// 입력 장면 시각(장면 표 · TUM 입력): 장면 번호 = 이 표에서의 차례. 비면(스트림) 받은 장면 수가 번호
    times: Vec<f64>,
    /// 받은 장면 수(스트림 입력의 장면 번호)
    n_in: usize,
    /// 마지막으로 적은 지도: (id, 자리, 움직임), id 차례
    last: Option<Vec<(u32, V3, bool)>>,
    /// 스트림 입력: 받은 장면마다 장면 표(frames.csv: frame,stamp_ns,t) · 카메라 위치(poses.txt, TUM) — 정답 변환기(deskbench)가 읽음
    frames: Option<(std::io::BufWriter<std::fs::File>, std::io::BufWriter<std::fs::File>)>,
    t0: Option<f64>,
}

impl Timeline {
    /// times: 장면 표 · TUM 입력의 장면 시각(비면 스트림 입력), k · (w, h): 카메라 내부 값(스트림 입력이면 intrinsics.json 으로 씀)
    pub fn new(dir: &Path, times: Vec<f64>, k: [f64; 4], wh: (usize, usize)) -> Timeline {
        let create = |n: &str| std::io::BufWriter::new(std::fs::File::create(dir.join(n)).unwrap_or_else(|e| panic!("{n}: {e}")));
        let mut out = create("map_timeline.csv");
        writeln!(out, "frame,obj_id,x,y,z,moving").unwrap();
        let frames = times.is_empty().then(|| {
            let (mut f, mut p) = (create("frames.csv"), create("poses.txt"));
            writeln!(f, "frame,stamp_ns,t").unwrap();
            writeln!(p, "# timestamp_s tx ty tz qx qy qz qw (map frame <- camera optical frame)").unwrap();
            let j = serde_json::json!({"width": wh.0, "height": wh.1, "fx": k[0], "fy": k[1], "cx": k[2], "cy": k[3]});
            std::fs::write(dir.join("intrinsics.json"), serde_json::to_string_pretty(&j).unwrap()).expect("intrinsics.json");
            (f, p)
        });
        Timeline { out, times, n_in: 0, last: None, frames, t0: None }
    }

    /// 장면 하나를 받음(지도에 넣지 않은 장면도): 스트림 입력이면 장면 번호를 세고 시각 · 카메라 위치(지도 틀)를 적는다
    pub fn frame_in(&mut self, t: f64, p: &V3, r: &crate::geom::M3) {
        if let Some((f, ps)) = &mut self.frames {
            let t0 = *self.t0.get_or_insert(t);
            let s = t - t0;
            let q = crate::geom::quat_of(r);
            writeln!(f, "{},{},{t:.6}", self.n_in, (s * 1e9).round() as i64).unwrap();
            writeln!(ps, "{s:.9} {:.6} {:.6} {:.6} {:.9} {:.9} {:.9} {:.9}", p[0], p[1], p[2], q[0], q[1], q[2], q[3]).unwrap();
            // 실행이 어디서 끝나도(프로세스 끝내기) 받은 장면까지는 파일에
            f.flush().unwrap();
            ps.flush().unwrap();
        }
        self.n_in += 1;
    }

    /// 시각 t 장면을 처리한 뒤의 지도: 바뀌었으면 적는다. moving = 1: 집게가 쥔 물체, 그리고 움직이는 것(motion.rs)을 지금 자리에
    /// (지도에 아직 없거나 안 낸 것도)
    pub fn step(&mut self, mem: &Memory, movers: &[crate::motion::Mover], t: f64) {
        let mut cur: Vec<(u32, V3, bool)> = mem.objs.iter().filter(|o| shown(o) && !movers.iter().any(|m| m.id == o.id)).map(|o| (o.id, o.pos, o.carry.is_some())).collect();
        cur.extend(movers.iter().map(|m| (m.id, m.c, true)));
        cur.sort_by_key(|x| x.0);
        let same = self.last.as_ref().is_some_and(|l| {
            l.len() == cur.len() && l.iter().zip(&cur).all(|(a, b)| a.0 == b.0 && a.2 == b.2 && (0..3).all(|k| (a.1[k] - b.1[k]).abs() < MOVE_EPS))
        });
        if same || (self.last.is_none() && cur.is_empty()) {
            return;
        }
        let frame = if self.times.is_empty() { self.n_in.saturating_sub(1) } else { self.times.partition_point(|&x| x < t - 1e-6) };
        if cur.is_empty() {
            writeln!(self.out, "{frame},,,,,").unwrap();
        }
        for (id, p, mv) in &cur {
            writeln!(self.out, "{frame},{id},{:.4},{:.4},{:.4},{}", p[0], p[1], p[2], *mv as u8).unwrap();
        }
        self.out.flush().unwrap();
        self.last = Some(cur);
    }
}

/// 아는 물체로 치는 관측 수. 화면(SHOW_OBS)보다 이르다: 첫 바퀴에 서너 번 스쳐 본 물체가 다음 바퀴에 화면에 나온다고 "새로 놓인 물체"는 아니다
const KNOWN_OBS: u32 = 3;

/// 지도에 있는 물체: KNOWN_OBS 번 이상 본 것 가운데 사라짐 · 들고 감이 아니고, 벽 · 바닥 · 천장 면이 아닌 것
fn shown(o: &crate::maps::Obj) -> bool {
    o.n_obs >= KNOWN_OBS && !o.off_desk() && crate::embed::structure(o.id).is_none()
}

#[cfg(test)]
mod tests {
    use crate::maps::{Crop, Memory};

    /// 세 번째 관측부터 시간표에 있음: 다음 바퀴에 더 봐도 이미 알던 물체
    #[test]
    fn an_object_is_known_from_its_third_observation() {
        let pts: Vec<_> = (0..1000).map(|i| ([0.01 * (i % 10) as f64, 0.01 * (i / 10 % 10) as f64, 0.01 * (i / 100) as f64], [0u8; 3])).collect();
        let mut m = Memory::new(0.006, 0.04);
        let known: Vec<bool> = (0..4).map(|i| {
            m.update("object", 0.9, &pts, 0.3, i as f64, 1, || Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() }, None, None);
            super::shown(&m.objs[0])
        }).collect();
        assert_eq!(known, [false, false, true, true]);
    }
}
