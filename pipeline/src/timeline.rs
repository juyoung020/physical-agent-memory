//! 지도 시간표(기억 폴더 `map_timeline.csv`): Dynamic Object Mapping Benchmark 의 제출 형식 `frame,obj_id,x,y,z,label,moving`
//! (docs/dynamic_bench.md). 장면마다 지금 지도(책상 · 바닥 위에 있는 물체 전부)를 보고, 바뀐 장면에만 그 지도 전체를 적는다
//! (채점기는 다음 기록까지 그대로 둔다: zero-order hold). 그 물체들의 점은 끝날 때 `map_points.npz` 로(열쇠 `번호@장면`, 적은 자리에서 잰 m). 좌표는 지도 세계 틀(장면 표 입력 = 주어진 위치의 세계, 팔 입력 = 팔 틀), m.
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
    /// 물체 점: (번호, 장면, 적은 자리에서 잰 점), 끝날 때 npz 로
    pts: Vec<(u32, usize, Vec<[f32; 3]>)>,
    /// 물체마다 마지막으로 점을 남긴 때의 칸 수
    shaped: std::collections::HashMap<u32, usize>,
    npz: std::path::PathBuf,
}

/// 점을 다시 남기는 칸 수 바뀜(배) · 물체마다 남기는 점 수 상한
const SHAPE_GROW: f64 = 1.25;
const SHAPE_PTS: usize = 2000;

impl Timeline {
    /// times: 장면 표 · TUM 입력의 장면 시각(비면 스트림 입력), k · (w, h): 카메라 내부 값(스트림 입력이면 intrinsics.json 으로 씀)
    pub fn new(dir: &Path, times: Vec<f64>, k: [f64; 4], wh: (usize, usize)) -> Timeline {
        let create = |n: &str| std::io::BufWriter::new(std::fs::File::create(dir.join(n)).unwrap_or_else(|e| panic!("{n}: {e}")));
        let mut out = create("map_timeline.csv");
        writeln!(out, "frame,obj_id,x,y,z,label,moving").unwrap();
        let frames = times.is_empty().then(|| {
            let (mut f, mut p) = (create("frames.csv"), create("poses.txt"));
            writeln!(f, "frame,stamp_ns,t").unwrap();
            writeln!(p, "# timestamp_s tx ty tz qx qy qz qw (map frame <- camera optical frame)").unwrap();
            let j = serde_json::json!({"width": wh.0, "height": wh.1, "fx": k[0], "fy": k[1], "cx": k[2], "cy": k[3]});
            std::fs::write(dir.join("intrinsics.json"), serde_json::to_string_pretty(&j).unwrap()).expect("intrinsics.json");
            (f, p)
        });
        Timeline { out, times, n_in: 0, last: None, frames, t0: None, pts: vec![], shaped: Default::default(), npz: dir.join("map_points.npz") }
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

    /// 시각 t 장면의 번호
    pub fn frame_no(&self, t: f64) -> usize {
        if self.times.is_empty() { self.n_in.saturating_sub(1) } else { self.times.partition_point(|&x| x < t - 1e-6) }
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
        let frame = self.frame_no(t);
        if cur.is_empty() {
            writeln!(self.out, "{frame},,,,,,").unwrap();
        }
        for (id, p, mv) in &cur {
            // 이 장면에서의 이름(없으면 빈칸): 이름만 바뀌면 새로 적지 않고 다음 기록에 실린다
            let name = mem.objs.iter().find(|o| o.id == *id).and_then(|o| if o.name == "object" { crate::shown_name(o).map(|n| n.0) } else { Some(o.name.clone()) }).unwrap_or_default();
            writeln!(self.out, "{frame},{id},{:.4},{:.4},{:.4},{},{}", p[0], p[1], p[2], name.replace(',', " "), *mv as u8).unwrap();
        }
        self.out.flush().unwrap();
        // 새 물체 · 칸 수가 크게 바뀐 물체의 점
        for (id, p, _) in &cur {
            let Some(o) = mem.objs.iter().find(|o| o.id == *id) else { continue };
            let n = o.cells.len();
            if self.shaped.get(id).is_some_and(|&m| (n as f64) < m as f64 * SHAPE_GROW && (n as f64) * SHAPE_GROW > m as f64) {
                continue;
            }
            self.shaped.insert(*id, n);
            let mut c: Vec<[f32; 3]> = o.cells.values().filter(|v| v.n > 0).map(|v| std::array::from_fn(|k| (v.sum[k] as f64 / v.n as f64 - p[k]) as f32)).collect();
            c.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap()); // 칸 표의 차례와 무관하게
            let c: Vec<[f32; 3]> = c.iter().step_by(c.len().div_ceil(SHAPE_PTS).max(1)).copied().collect();
            if !c.is_empty() {
                self.pts.push((*id, frame, c));
            }
        }
        self.last = Some(cur);
    }
}

/// 여기까지 적은 시간표: 시퀀스가 갈라질 때 다른 갈래가 이어 씀(laps.rs)
#[derive(Clone)]
pub struct Past {
    csv: Vec<u8>,
    n_in: usize,
    last: Option<Vec<(u32, V3, bool)>>,
    t0: Option<f64>,
    pts: Vec<(u32, usize, Vec<[f32; 3]>)>,
    shaped: std::collections::HashMap<u32, usize>,
}

impl Timeline {
    pub fn past(&mut self) -> Past {
        self.out.flush().expect("map_timeline.csv");
        let csv = std::fs::read(self.npz.with_file_name("map_timeline.csv")).expect("map_timeline.csv");
        Past { csv, n_in: self.n_in, last: self.last.clone(), t0: self.t0, pts: self.pts.clone(), shaped: self.shaped.clone() }
    }
    /// 다른 갈래가 적은 앞부분을 이 시간표의 앞부분으로
    pub fn resume(&mut self, p: Past) {
        let f = std::fs::File::create(self.npz.with_file_name("map_timeline.csv")).expect("map_timeline.csv");
        self.out = std::io::BufWriter::new(f);
        self.out.write_all(&p.csv).expect("map_timeline.csv");
        (self.n_in, self.last, self.t0, self.pts, self.shaped) = (p.n_in, p.last, p.t0, p.pts, p.shaped);
    }
}

impl Drop for Timeline {
    fn drop(&mut self) {
        if !self.pts.is_empty()
            && let Err(e) = std::fs::write(&self.npz, npz(&self.pts))
        {
            eprintln!("{}: {e}", self.npz.display());
        }
    }
}

/// numpy npz(압축 없는 zip): 항목마다 `번호@장면.npy`, float32 N × 3
fn npz(pts: &[(u32, usize, Vec<[f32; 3]>)]) -> Vec<u8> {
    let table: [u32; 256] = std::array::from_fn(|i| (0..8).fold(i as u32, |c, _| if c & 1 == 1 { 0xEDB88320 ^ (c >> 1) } else { c >> 1 }));
    let (mut out, mut dir) = (vec![], vec![]);
    for (id, frame, p) in pts {
        let name = format!("{id}@{frame}.npy");
        let mut h = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({}, 3), }}", p.len());
        // 머리(10 바이트 + 글)는 64 의 배수
        h.push_str(&" ".repeat(63 - (10 + h.len()) % 64));
        h.push('\n');
        let mut b = b"\x93NUMPY\x01\x00".to_vec();
        b.extend((h.len() as u16).to_le_bytes());
        b.extend(h.as_bytes());
        b.extend(p.iter().flatten().flat_map(|x| x.to_le_bytes()));
        let crc = !b.iter().fold(!0u32, |c, &x| table[((c ^ x as u32) & 255) as usize] ^ (c >> 8));
        // 두 머리에 똑같이 드는 칸: 판 · 깃발 · 압축 없음 · 때(1980-01-01) · 검사값 · 크기 둘 · 이름 길이 · 덧붙임 없음
        let mut f = vec![20, 0, 0, 0, 0, 0, 0, 0, 0x21, 0];
        for v in [crc, b.len() as u32, b.len() as u32] {
            f.extend(v.to_le_bytes());
        }
        f.extend((name.len() as u16).to_le_bytes());
        f.extend([0, 0]);
        dir.extend(b"PK\x01\x02\x14\x00");
        dir.extend(&f);
        dir.extend([0u8; 10]);
        dir.extend((out.len() as u32).to_le_bytes());
        dir.extend(name.as_bytes());
        out.extend(b"PK\x03\x04");
        out.extend(&f);
        out.extend(name.as_bytes());
        out.extend(b);
    }
    let (at, len, n) = (out.len() as u32, dir.len() as u32, pts.len() as u16);
    out.extend(dir);
    out.extend(b"PK\x05\x06\x00\x00\x00\x00");
    out.extend(n.to_le_bytes());
    out.extend(n.to_le_bytes());
    out.extend(len.to_le_bytes());
    out.extend(at.to_le_bytes());
    out.extend([0, 0]);
    out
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

    /// 끝 기록이 가리키는 자리에 디렉터리가, 디렉터리가 가리키는 자리에 항목이 있고, 점은 항목 끝 12 바이트씩
    #[test]
    fn npz_entries_are_where_the_directory_says() {
        let z = super::npz(&[(7, 30, vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), (8, 33, vec![[0.5; 3]])]);
        let u = |i: usize| u32::from_le_bytes(z[i..i + 4].try_into().unwrap()) as usize;
        let e = z.len() - 22;
        assert_eq!((&z[e..e + 4], z[e + 10]), (&b"PK\x05\x06"[..], 2));
        let d = u(e + 16);
        let next = d + 46 + "7@30.npy".len();
        assert_eq!((&z[d..d + 4], &z[next..next + 4], &z[next + 46..e]), (&b"PK\x01\x02"[..], &b"PK\x01\x02"[..], &b"8@33.npy"[..]));
        let at = u(next + 42);
        assert_eq!((&z[at..at + 4], &z[at + 30..at + 38]), (&b"PK\x03\x04"[..], &b"8@33.npy"[..]));
        assert_eq!(&z[at - 4..at], &6.0f32.to_le_bytes(), "첫 항목의 마지막 점");
        assert_eq!((u(at + 18) - 12) % 64, 0, "npy 머리는 64 바이트 단위");
    }
}
