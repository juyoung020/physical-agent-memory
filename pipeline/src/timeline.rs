//! 지도 시간표(기억 폴더 `map_timeline.csv`): Dynamic Object Mapping Benchmark 의 제출 형식 `frame,obj_id,x,y,z,moving`
//! (docs/dynamic_bench.md). 장면마다 지금 지도(책상 · 바닥 위에 있는 물체 전부)를 보고, 바뀐 장면에만 그 지도 전체를 적는다
//! (채점기는 다음 기록까지 그대로 둔다: zero-order hold). 좌표는 지도 세계 틀(장면 표 입력 = 주어진 위치의 세계, 팔 입력 = 팔 틀), m.
use crate::geom::V3;
use crate::maps::Memory;
use std::io::Write;
use std::path::Path;

/// 다시 적는 자리 바뀜(m): 이보다 덜 움직인 물체만 있으면 같은 지도로 본다
const MOVE_EPS: f64 = 0.005;
/// 움직이는 물체(moving = 1): 집게가 쥔 물체, 그리고 관측(그 장면 마스크 점) 중심이 최근 MOVING_WIN 초 안 마지막 MOVING_STEPS 걸음을
/// 잇달아 같은 쪽으로(이웃 걸음 방향 코사인 MOVING_DIR 이상, 걸음마다 MOVING_SPEED m/s 이상) 모두 제 크기(가로 큰 축)와 MOVING_MIN 넘게 옮겨 간 물체.
/// 쌓인 칸 중심은 지나온 길만큼 뒤처지고, 한쪽만 보인 물체의 관측 중심은 제 크기 안에서만 흔들린다. 움직이는 물체의 자리는 마지막 관측 중심
const MOVING_WIN: f64 = 1.5;
const MOVING_STEPS: usize = 3;
const MOVING_SPEED: f64 = 0.15;
const MOVING_DIR: f64 = 0.5;
const MOVING_MIN: f64 = 0.15;

pub struct Timeline {
    out: std::io::BufWriter<std::fs::File>,
    /// 입력 장면 시각(장면 표 · TUM 입력): 장면 번호 = 이 표에서의 차례. 비면(스트림) 받은 장면 수가 번호
    times: Vec<f64>,
    /// 받은 장면 수(스트림 입력의 장면 번호)
    n_in: usize,
    /// 마지막으로 적은 지도: (id, 자리, 움직임), id 차례
    last: Option<Vec<(u32, V3, bool)>>,
    /// 물체마다 최근 MOVING_WIN 초의 관측 (시각, 마스크 점 중심)
    hist: std::collections::HashMap<u32, std::collections::VecDeque<(f64, V3)>>,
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
        Timeline { out, times, n_in: 0, last: None, hist: Default::default(), frames, t0: None }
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

    /// 시각 t 장면을 처리한 뒤의 지도: 바뀌었으면 적는다
    pub fn step(&mut self, mem: &Memory, t: f64) {
        let mut cur: Vec<(u32, V3, bool)> = vec![];
        // 사라진 물체 자리(가로 상자 + SUPPORT_PAD): 그 뒤에 처음 보인 납작한 조각은 드러난 받침(책상 · 탁자 면)
        let gone: Vec<(f64, V3, V3)> = mem.objs.iter().filter(|o| o.state == "gone").map(|o| (o.off_t, o.pos, o.extent)).collect();
        for o in mem.objs.iter().filter(|o| shown(o) && !exposed_support(o, &gone)) {
            let h = self.hist.entry(o.id).or_default();
            if h.back().is_none_or(|x| x.0 < o.seen_t) {
                h.push_back((o.seen_t, o.seen_c));
            }
            while h.front().is_some_and(|x| t - x.0 > MOVING_WIN) {
                h.pop_front();
            }
            let mv = moving(h, o.extent[0].max(o.extent[1]));
            cur.push((o.id, if mv { o.seen_c } else { o.pos }, o.carry.is_some() || mv));
        }
        let live: std::collections::HashSet<u32> = cur.iter().map(|x| x.0).collect();
        self.hist.retain(|id, _| live.contains(id));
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

/// 관측 중심 표본(시각 차례)의 마지막 MOVING_STEPS 걸음이 잇달아 같은 쪽으로, 걸음마다 MOVING_SPEED 넘게, 모두 size(물체 가로 큰 축) · MOVING_MIN 넘게
fn moving(h: &std::collections::VecDeque<(f64, V3)>, size: f64) -> bool {
    if h.len() < MOVING_STEPS + 1 {
        return false;
    }
    let p: Vec<(f64, [f64; 2])> = h.iter().skip(h.len() - MOVING_STEPS - 1).map(|x| (x.0, [x.1[0], x.1[1]])).collect();
    let d: Vec<(f64, [f64; 2])> = p.windows(2).map(|w| (w[1].0 - w[0].0, [w[1].1[0] - w[0].1[0], w[1].1[1] - w[0].1[1]])).collect();
    let n = |v: &[f64; 2]| v[0].hypot(v[1]);
    let tot = n(&[p[MOVING_STEPS].1[0] - p[0].1[0], p[MOVING_STEPS].1[1] - p[0].1[1]]);
    d.iter().all(|(dt, v)| *dt > 0.0 && n(v) >= MOVING_SPEED * dt)
        && d.windows(2).all(|w| (w[0].1[0] * w[1].1[0] + w[0].1[1] * w[1].1[1]) / (n(&w[0].1) * n(&w[1].1)) >= MOVING_DIR)
        && tot > size.max(MOVING_MIN)
}

#[cfg(test)]
mod tests {
    fn h(v: &[(f64, f64, f64)]) -> std::collections::VecDeque<(f64, crate::geom::V3)> {
        v.iter().map(|&(t, x, y)| (t, [x, y, 0.0])).collect()
    }

    /// 책 · 노트북을 치운 자리에 처음 보인 납작한 탁자 면 조각은 내지 않음, 사라지기 전부터 있던 조각 · 다른 자리 조각은 냄
    #[test]
    fn exposed_support_is_not_a_new_object() {
        let mut m = crate::maps::Memory::new(0.006, 0.04);
        let flat = |c: [f64; 2]| -> Vec<(crate::geom::V3, [u8; 3])> { (0..40).flat_map(|i| (0..40).map(move |j| ([c[0] - 0.1 + 0.005 * i as f64, c[1] - 0.1 + 0.005 * j as f64, 0.7], [90, 60, 30]))).collect() };
        let crop = || crate::maps::Crop { w: 1, h: 1, rgb: vec![0; 3].into(), mask: vec![255].into(), depth: vec![0].into() };
        let book = m.update("object", 0.9, &flat([0.0, 0.0]).iter().map(|(p, c)| ([p[0], p[1], p[2] + 0.1], *c)).collect::<Vec<_>>(), 0.3, 1.0, 1, crop, None, None);
        let a = m.objs.iter().position(|o| o.id == book).unwrap();
        (m.objs[a].state, m.objs[a].off_t) = ("gone", 5.0);
        m.n_seg += 1;
        let piece = m.update("object", 0.9, &flat([0.02, 0.0]), 0.3, 6.0, 1, crop, None, None);
        m.n_seg += 1;
        let away = m.update("object", 0.9, &flat([1.0, 1.0]), 0.3, 6.0, 1, crop, None, None);
        let gone: Vec<(f64, crate::geom::V3, crate::geom::V3)> = m.objs.iter().filter(|o| o.state == "gone").map(|o| (o.off_t, o.pos, o.extent)).collect();
        let get = |id: u32| m.objs.iter().find(|o| o.id == id).unwrap();
        assert!(super::exposed_support(get(piece), &gone));
        assert!(!super::exposed_support(get(away), &gone));
    }

    #[test]
    fn moving_needs_steady_steps_beyond_its_size() {
        let steady = h(&[(0.0, 0.0, 0.0), (0.3, 0.2, 0.0), (0.6, 0.4, 0.02), (0.9, 0.6, 0.0)]);
        assert!(super::moving(&steady, 0.4), "고르게 한쪽으로 제 크기 넘게");
        assert!(!super::moving(&steady, 0.8), "큰 물체: 한쪽만 보인 중심이 제 크기 안에서 흐름");
        assert!(!super::moving(&h(&[(0.0, 0.0, 0.0), (0.3, 0.4, 0.0)]), 0.1), "한 번 튐");
        assert!(!super::moving(&h(&[(0.0, 0.0, 0.0), (0.3, 0.1, 0.0), (0.6, 0.0, 0.0), (0.9, 0.1, 0.0)]), 0.05), "오락가락");
        assert!(!super::moving(&h(&[(0.0, 0.0, 0.0), (1.0, 0.1, 0.0), (2.0, 0.2, 0.0), (3.0, 0.3, 0.0)]), 0.05), "느림(0.1 m/s)");
    }
}

/// 받침 조각으로 보는 두께(m) · 사라진 물체 상자에 더하는 둘레(m)
const SUPPORT_Z: f64 = 0.02;
const SUPPORT_PAD: f64 = 0.05;

/// 사라진 물체가 떠난 뒤 그 자리에 처음 보인 납작한 조각(두께 SUPPORT_Z 아래): 물체가 가리던 받침 면이 드러난 것이라 새 물체로 내지 않음
fn exposed_support(o: &crate::maps::Obj, gone: &[(f64, V3, V3)]) -> bool {
    o.extent[2] < SUPPORT_Z
        && gone.iter().any(|(t, p, e)| *t <= o.first_t && (0..2).all(|k| (o.pos[k] - p[k]).abs() <= 0.5 * e[k] + SUPPORT_PAD))
}

/// 지도에 있는 물체: 화면에 내는 물체(SHOW_OBS 번 이상 봄) 가운데 사라짐 · 들고 감이 아니고, 벽 · 바닥 · 천장 면이 아닌 것
fn shown(o: &crate::maps::Obj) -> bool {
    o.n_obs >= crate::SHOW_OBS && !o.off_desk() && crate::embed::structure(o.id).is_none()
}
